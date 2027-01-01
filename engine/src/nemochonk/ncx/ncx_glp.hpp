#pragma once
// engine/src/nemochonk/ncx/ncx_glp.hpp
// GLP v3 symmetric projective directions loader for NemoChonk wide-residual learned reads.
// Supports rank-1..rank-8 orthonormal per-layer FP32 directions (e.g. nemochonk-read-rank3-v3.gguf).
// Hook point: applied to NemoChonk's learned wide-residual read right BEFORE RMSNorm
//   x <- x - alpha * sum_{r=0}^{rank-1} (x . u_r) * u_r
// Hyperstream writes and MTP draft weights are NEVER steered.

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace ncx {

struct GlpTable {
    static constexpr int kMaxLayers = 64;
    static constexpr int kMaxRank = 8;

    bool loaded = false;
    int dim = 0;
    int rank = 0;
    int n_layers = 0;
    float alpha = 1.0f;
    std::string mode = "project";
    std::string path;

    float* d_buf = nullptr;
    const float* d_layer[kMaxLayers] = {};

    ~GlpTable() { free_gpu(); }

    void free_gpu() {
        if (d_buf) {
            (void)cudaFree(d_buf);
            d_buf = nullptr;
        }
        for (int i = 0; i < kMaxLayers; ++i) d_layer[i] = nullptr;
        loaded = false;
    }

    const float* layer_ptr(int lid) const {
        if (!loaded || lid < 0 || lid >= kMaxLayers) return nullptr;
        return d_layer[lid];
    }

    // Parse "path[:alpha]"
    bool load(const std::string& spec, int expected_dim, std::string& err) {
        free_gpu();
        std::string fpath = spec;
        bool has_alpha_override = false;
        float alpha_override = 1.0f;
        // Handle Windows drive letter "C:\..." carefully: only split on ':' after position 2
        size_t colon = spec.rfind(':');
        if (colon != std::string::npos && colon > 2) {
            std::string tail = spec.substr(colon + 1);
            char* endp = nullptr;
            double av = std::strtod(tail.c_str(), &endp);
            if (endp != tail.c_str() && *endp == '\0' && std::isfinite(av)) {
                fpath = spec.substr(0, colon);
                alpha_override = (float)av;
                has_alpha_override = true;
            }
        }
        std::ifstream ifs(fpath, std::ios::binary | std::ios::ate);
        if (!ifs) {
            err = "cannot open GLP file: " + fpath;
            return false;
        }
        const size_t fsz = (size_t)ifs.tellg();
        ifs.seekg(0, std::ios::beg);
        std::vector<uint8_t> buf(fsz);
        if (!ifs.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)fsz)) {
            err = "cannot read GLP file: " + fpath;
            return false;
        }
        if (fsz < 24 || std::memcmp(buf.data(), "GGUF", 4) != 0) {
            err = "invalid GGUF magic in GLP file: " + fpath;
            return false;
        }
        size_t off = 4;
        auto rd_u32 = [&]() -> uint32_t { uint32_t v = 0; std::memcpy(&v, buf.data() + off, 4); off += 4; return v; };
        auto rd_u64 = [&]() -> uint64_t { uint64_t v = 0; std::memcpy(&v, buf.data() + off, 8); off += 8; return v; };
        auto rd_f32 = [&]() -> float    { float v = 0;    std::memcpy(&v, buf.data() + off, 4); off += 4; return v; };
        auto rd_str = [&]() -> std::string {
            uint64_t n = rd_u64();
            std::string s(reinterpret_cast<const char*>(buf.data() + off), (size_t)n);
            off += (size_t)n;
            return s;
        };
        auto skip_val = [&](uint32_t t, float* f32_out, std::string* s_out, uint64_t* u64_out) {
            if (t == 0 || t == 1 || t == 7) {
                uint8_t v = buf[off++];
                if (u64_out) *u64_out = v;
            } else if (t == 2 || t == 3) {
                uint16_t v = 0; std::memcpy(&v, buf.data() + off, 2); off += 2;
                if (u64_out) *u64_out = v;
            } else if (t == 4 || t == 5) {
                int32_t v = 0; std::memcpy(&v, buf.data() + off, 4); off += 4;
                if (u64_out) *u64_out = (uint64_t)v;
            } else if (t == 6) {
                float v = rd_f32();
                if (f32_out) *f32_out = v;
            } else if (t == 8) {
                std::string s = rd_str();
                if (s_out) *s_out = s;
            } else if (t == 10 || t == 11) {
                uint64_t v = rd_u64();
                if (u64_out) *u64_out = v;
            } else if (t == 12) {
                double v = 0; std::memcpy(&v, buf.data() + off, 8); off += 8;
                if (f32_out) *f32_out = (float)v;
            } else if (t == 9) {
                uint32_t et = rd_u32();
                uint64_t n = rd_u64();
                for (uint64_t i = 0; i < n; ++i) {
                    if (et == 0 || et == 1 || et == 7) off += 1;
                    else if (et == 2 || et == 3) off += 2;
                    else if (et == 4 || et == 5 || et == 6) off += 4;
                    else if (et == 10 || et == 11 || et == 12) off += 8;
                    else if (et == 8) (void)rd_str();
                }
            }
        };

        (void)rd_u32(); // version
        uint64_t n_tensors = rd_u64();
        uint64_t n_kv = rd_u64();
        uint64_t align = 32;
        float alpha_default = 1.0f;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = rd_str();
            uint32_t t = rd_u32();
            float fv = 0.0f; std::string sv; uint64_t uv = 0;
            skip_val(t, &fv, &sv, &uv);
            if (k == "general.alignment" && uv > 0) align = uv;
            else if (k == "glp.alpha_default") alpha_default = fv;
            else if (k == "glp.mode" && !sv.empty()) mode = sv;
        }
        if (mode != "project") {
            err = "unsupported glp.mode=" + mode + " (only 'project' supported)";
            return false;
        }

        struct TInfo { std::string name; uint64_t n0; uint32_t qt; uint64_t toff; };
        std::vector<TInfo> tis;
        tis.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            std::string nm = rd_str();
            uint32_t nd = rd_u32();
            uint64_t n0 = (nd >= 1) ? rd_u64() : 0;
            for (uint32_t d = 1; d < nd; ++d) (void)rd_u64();
            uint32_t qt = rd_u32();
            uint64_t toff = rd_u64();
            tis.push_back({nm, n0, qt, toff});
        }
        const size_t data_off = (off + (size_t)align - 1) & ~((size_t)align - 1);

        // Parse direction.{layer}[.{sub}]
        std::map<int, std::map<int, const TInfo*>> by_layer;
        int max_r = 0;
        for (const auto& ti : tis) {
            if (ti.name.rfind("direction.", 0) != 0) continue;
            if (ti.qt != 0 || (int)ti.n0 != expected_dim) {
                err = "GLP tensor " + ti.name + " must be F32[" + std::to_string(expected_dim) + "]";
                return false;
            }
            std::string rest = ti.name.substr(10);
            int lid = -1, sub = 0;
            size_t dot = rest.find('.');
            if (dot == std::string::npos) {
                lid = std::atoi(rest.c_str());
                sub = 0;
            } else {
                lid = std::atoi(rest.substr(0, dot).c_str());
                sub = std::atoi(rest.substr(dot + 1).c_str());
            }
            if (lid < 0 || lid >= kMaxLayers || sub < 0 || sub >= kMaxRank) continue;
            by_layer[lid][sub] = &ti;
            if (sub + 1 > max_r) max_r = sub + 1;
        }
        if (by_layer.empty() || max_r <= 0) {
            err = "no valid direction.* tensors found in GLP file: " + fpath;
            return false;
        }

        // Pack contiguous [n_layers][max_r][expected_dim] FP32 (re-normalize to guarantee unit norm)
        const int nl = (int)by_layer.size();
        const size_t per_layer = (size_t)max_r * (size_t)expected_dim;
        std::vector<float> host((size_t)nl * per_layer, 0.0f);
        std::vector<int> lids;
        lids.reserve((size_t)nl);
        int idx = 0;
        int lmin = 999, lmax = -1;
        for (const auto& kv : by_layer) {
            const int lid = kv.first;
            lids.push_back(lid);
            lmin = std::min(lmin, lid);
            lmax = std::max(lmax, lid);
            for (const auto& skv : kv.second) {
                const int sub = skv.first;
                const TInfo* ti = skv.second;
                const size_t byte_off = data_off + (size_t)ti->toff;
                const size_t nbytes = (size_t)expected_dim * sizeof(float);
                if (byte_off + nbytes > fsz) {
                    err = "truncated GLP tensor: " + ti->name;
                    return false;
                }
                float* dst = host.data() + (size_t)idx * per_layer + (size_t)sub * (size_t)expected_dim;
                std::memcpy(dst, buf.data() + byte_off, nbytes);
                double n2 = 0.0;
                for (int d = 0; d < expected_dim; ++d) n2 += (double)dst[d] * (double)dst[d];
                if (n2 > 1e-12) {
                    float inv = (float)(1.0 / std::sqrt(n2));
                    for (int d = 0; d < expected_dim; ++d) dst[d] *= inv;
                }
            }
            ++idx;
        }

        cudaError_t ce = cudaMalloc(&d_buf, host.size() * sizeof(float));
        if (ce != cudaSuccess) { err = "cudaMalloc GLP failed"; return false; }
        ce = cudaMemcpy(d_buf, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) { free_gpu(); err = "cudaMemcpy GLP failed"; return false; }
        for (int i = 0; i < nl; ++i) {
            d_layer[lids[(size_t)i]] = d_buf + (size_t)i * per_layer;
        }

        loaded = true;
        dim = expected_dim;
        rank = max_r;
        n_layers = nl;
        alpha = has_alpha_override ? alpha_override : alpha_default;
        path = fpath;
        std::fprintf(stderr, "[ncx] glp loaded: %d layers (L%d..L%d), rank=%d, dim=%d, mode=%s, alpha=%.4f (%s)\n",
                     n_layers, lmin, lmax, rank, dim, mode.c_str(), alpha, fpath.c_str());
        return true;
    }
};

} // namespace ncx
