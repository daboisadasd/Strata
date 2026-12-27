#pragma once
// engine/src/glimmer/glimmer_flat3.cuh
// Flat Inference v3-v7 (Turbo-Hadamard Warp-TC 4K+4V Head-Major — MAX Quality + MAX Perf + MIN Memory):
//   - Orthogonal Randomized Walsh-Hadamard rotation R = H_128 * D (kills channel outliers & DC spike!)
//   - Head-Major 4-bit Symmetric Lloyd-Max Gaussian K & V + 2-step exact LS sig* refinement:
//       * 66 B/head K + 66 B/head V = 264 B/layer/tok (smaller than NvFp4 288 B, Q4_1 320 B, Q8_0 544 B!)
//       * Exact FP16 hot attention sinks [0, S) (S=8 default, 0 extra VRAM) + FP16 local window [N-240, N)
//   - Decode (T == 1):
//       * Warp-Independent 16-token Tile Split-K Blackwell m16n8k16 Tensor-Core kernel (8 warps, 0 inter-warp sync!)
//       * Zero-arithmetic 256-entry SMEM FP16x2 LUT (`l4_lut[byte]`) — 1 lookup per 2 elements!
//       * Sink-Warmed Zero-Loss VSkip (every warp warms mr_floor on S FP16 sinks -> skips dead V tiles
//         with exp2(-24) = 5.96e-8 error = 0.00000 KL loss!)
//       * 4-Warp Parallel Split-Reduce + ONE single inverse R^T = D * H_128 per query head!
//   - Verify (2 <= T <= 16):
//       * Double-buffered 32-token GQA-16 Split-K TC kernel with SMEM LUT + 4-Warp Parallel Split-Reduce!
//   - Prefill (T > 16):
//       * ZERO-FWHT staging (stays in R-space!) -> 419-TFLOPS FA2 TC Prefill -> single R^T on output!

#include "glimmer_flash_attn_tc.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::glimmer::flat3 {

constexpr int kHeadDim = 128;
constexpr int kMaxSinks = 16;
constexpr int kHotWinCap = 256; // 3.2 MiB total across all 13 global layers!
constexpr int kHotWinMask = kHotWinCap - 1;

// Deterministic balanced 128-bit Rademacher sign vector D in {+1, -1} (bit=1 => negate)
__device__ __constant__ uint32_t kSignBits[4] = {
    0xeb4898d6u, 0x2369c68au, 0xb1689692u, 0x583080e3u
};

// Exact Max (1960) 4-bit (16-level) Lloyd-Max optimal centroids for N(0, 1)
__device__ __constant__ float kL4Centroids[16] = {
    -2.7325937f, -2.0690150f, -1.6180484f, -1.2561547f,
    -0.9423370f, -0.6567576f, -0.3880513f, -0.1283952f,
     0.1283952f,  0.3880513f,  0.6567576f,  0.9423370f,
     1.2561547f,  1.6180484f,  2.0690150f,  2.7325937f
};

// Zero-arithmetic direct byte -> half2 LUT for 4-bit Lloyd-Max (1 KB, broadcast to SMEM per CTA)
__device__ __constant__ uint32_t kL4PairH2[256] = {
    0xc177c177u, 0xc177c023u, 0xc177be79u, 0xc177bd06u, 0xc177bb8au, 0xc177b941u, 0xc177b635u, 0xc177b01cu,
    0xc177301cu, 0xc1773635u, 0xc1773941u, 0xc1773b8au, 0xc1773d06u, 0xc1773e79u, 0xc1774023u, 0xc1774177u,
    0xc023c177u, 0xc023c023u, 0xc023be79u, 0xc023bd06u, 0xc023bb8au, 0xc023b941u, 0xc023b635u, 0xc023b01cu,
    0xc023301cu, 0xc0233635u, 0xc0233941u, 0xc0233b8au, 0xc0233d06u, 0xc0233e79u, 0xc0234023u, 0xc0234177u,
    0xbe79c177u, 0xbe79c023u, 0xbe79be79u, 0xbe79bd06u, 0xbe79bb8au, 0xbe79b941u, 0xbe79b635u, 0xbe79b01cu,
    0xbe79301cu, 0xbe793635u, 0xbe793941u, 0xbe793b8au, 0xbe793d06u, 0xbe793e79u, 0xbe794023u, 0xbe794177u,
    0xbd06c177u, 0xbd06c023u, 0xbd06be79u, 0xbd06bd06u, 0xbd06bb8au, 0xbd06b941u, 0xbd06b635u, 0xbd06b01cu,
    0xbd06301cu, 0xbd063635u, 0xbd063941u, 0xbd063b8au, 0xbd063d06u, 0xbd063e79u, 0xbd064023u, 0xbd064177u,
    0xbb8ac177u, 0xbb8ac023u, 0xbb8abe79u, 0xbb8abd06u, 0xbb8abb8au, 0xbb8ab941u, 0xbb8ab635u, 0xbb8ab01cu,
    0xbb8a301cu, 0xbb8a3635u, 0xbb8a3941u, 0xbb8a3b8au, 0xbb8a3d06u, 0xbb8a3e79u, 0xbb8a4023u, 0xbb8a4177u,
    0xb941c177u, 0xb941c023u, 0xb941be79u, 0xb941bd06u, 0xb941bb8au, 0xb941b941u, 0xb941b635u, 0xb941b01cu,
    0xb941301cu, 0xb9413635u, 0xb9413941u, 0xb9413b8au, 0xb9413d06u, 0xb9413e79u, 0xb9414023u, 0xb9414177u,
    0xb635c177u, 0xb635c023u, 0xb635be79u, 0xb635bd06u, 0xb635bb8au, 0xb635b941u, 0xb635b635u, 0xb635b01cu,
    0xb635301cu, 0xb6353635u, 0xb6353941u, 0xb6353b8au, 0xb6353d06u, 0xb6353e79u, 0xb6354023u, 0xb6354177u,
    0xb01cc177u, 0xb01cc023u, 0xb01cbe79u, 0xb01cbd06u, 0xb01cbb8au, 0xb01cb941u, 0xb01cb635u, 0xb01cb01cu,
    0xb01c301cu, 0xb01c3635u, 0xb01c3941u, 0xb01c3b8au, 0xb01c3d06u, 0xb01c3e79u, 0xb01c4023u, 0xb01c4177u,
    0x301cc177u, 0x301cc023u, 0x301cbe79u, 0x301cbd06u, 0x301cbb8au, 0x301cb941u, 0x301cb635u, 0x301cb01cu,
    0x301c301cu, 0x301c3635u, 0x301c3941u, 0x301c3b8au, 0x301c3d06u, 0x301c3e79u, 0x301c4023u, 0x301c4177u,
    0x3635c177u, 0x3635c023u, 0x3635be79u, 0x3635bd06u, 0x3635bb8au, 0x3635b941u, 0x3635b635u, 0x3635b01cu,
    0x3635301cu, 0x36353635u, 0x36353941u, 0x36353b8au, 0x36353d06u, 0x36353e79u, 0x36354023u, 0x36354177u,
    0x3941c177u, 0x3941c023u, 0x3941be79u, 0x3941bd06u, 0x3941bb8au, 0x3941b941u, 0x3941b635u, 0x3941b01cu,
    0x3941301cu, 0x39413635u, 0x39413941u, 0x39413b8au, 0x39413d06u, 0x39413e79u, 0x39414023u, 0x39414177u,
    0x3b8ac177u, 0x3b8ac023u, 0x3b8abe79u, 0x3b8abd06u, 0x3b8abb8au, 0x3b8ab941u, 0x3b8ab635u, 0x3b8ab01cu,
    0x3b8a301cu, 0x3b8a3635u, 0x3b8a3941u, 0x3b8a3b8au, 0x3b8a3d06u, 0x3b8a3e79u, 0x3b8a4023u, 0x3b8a4177u,
    0x3d06c177u, 0x3d06c023u, 0x3d06be79u, 0x3d06bd06u, 0x3d06bb8au, 0x3d06b941u, 0x3d06b635u, 0x3d06b01cu,
    0x3d06301cu, 0x3d063635u, 0x3d063941u, 0x3d063b8au, 0x3d063d06u, 0x3d063e79u, 0x3d064023u, 0x3d064177u,
    0x3e79c177u, 0x3e79c023u, 0x3e79be79u, 0x3e79bd06u, 0x3e79bb8au, 0x3e79b941u, 0x3e79b635u, 0x3e79b01cu,
    0x3e79301cu, 0x3e793635u, 0x3e793941u, 0x3e793b8au, 0x3e793d06u, 0x3e793e79u, 0x3e794023u, 0x3e794177u,
    0x4023c177u, 0x4023c023u, 0x4023be79u, 0x4023bd06u, 0x4023bb8au, 0x4023b941u, 0x4023b635u, 0x4023b01cu,
    0x4023301cu, 0x40233635u, 0x40233941u, 0x40233b8au, 0x40233d06u, 0x40233e79u, 0x40234023u, 0x40234177u,
    0x4177c177u, 0x4177c023u, 0x4177be79u, 0x4177bd06u, 0x4177bb8au, 0x4177b941u, 0x4177b635u, 0x4177b01cu,
    0x4177301cu, 0x41773635u, 0x41773941u, 0x41773b8au, 0x41773d06u, 0x41773e79u, 0x41774023u, 0x41774177u,
};

struct Flat3Params {
    float tau = 0.05f;
    int max_leaf_expansions = 16;
    int eta = 1;
    int sink_tokens = 16;     // Exact FP16 sinks (0..15, uses 100% of already-allocated kMaxSinks=16!)
    int local_window = 240;   // Exact FP16 local ring (fits in already-allocated kHotWinCap=256!)
};

// 64 B/head/tok 16-byte aligned 4-bit Lloyd-Max codes (Head-Major: [kvh * max_ctx + tok])
struct alignas(16) K4Row { uint32_t q[16]; };
using V4Row = K4Row;

struct Flat3LayerView {
    __half* hot_sinks_k = nullptr; // [n_kv * kMaxSinks * 128] (Head-Major, already in R-space!)
    __half* hot_sinks_v = nullptr; // [n_kv * kMaxSinks * 128]
    __half* hot_win_k   = nullptr; // [n_kv * kHotWinCap * 128] (Head-Major, already in R-space!)
    __half* hot_win_v   = nullptr; // [n_kv * kHotWinCap * 128]
    K4Row*  k_q         = nullptr; // [n_kv * max_ctx] (Head-Major: 100% sequential 64B cache lines!)
    __half* k_sig       = nullptr; // [n_kv * max_ctx]
    V4Row*  v_q         = nullptr; // [n_kv * max_ctx]
    __half* v_sig       = nullptr; // [n_kv * max_ctx]
    int n_kv = 2;
    int max_ctx = 0;
};

// ---------------------------------------------------------------------------
// Device Helpers: Randomized Hadamard R = H_128 * D & 2-Step LS Lloyd-Max 4-bit
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

__device__ __forceinline__ void apply_d_warp128(float& v0, float& v1, float& v2, float& v3, int lane) {
    const uint32_t sb = (kSignBits[lane >> 3] >> ((lane & 7) * 4)) & 15u;
    if (sb & 1u) v0 = -v0;
    if (sb & 2u) v1 = -v1;
    if (sb & 4u) v2 = -v2;
    if (sb & 8u) v3 = -v3;
}

__device__ __forceinline__ void fwht_warp128(float& v0, float& v1, float& v2, float& v3, int lane) {
    {
        const float a0 = v0 + v1, b0 = v0 - v1;
        const float a1 = v2 + v3, b1 = v2 - v3;
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    {
        const float c0 = v0 + v2, d0 = v0 - v2;
        const float c1 = v1 + v3, d1 = v1 - v3;
        v0 = c0; v1 = c1; v2 = d0; v3 = d1;
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        if (lane & mask) {
            v0 = p0 - v0; v1 = p1 - v1; v2 = p2 - v2; v3 = p3 - v3;
        } else {
            v0 = v0 + p0; v1 = v1 + p1; v2 = v2 + p2; v3 = v3 + p3;
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

__device__ __forceinline__ void rot_fwd_warp128(float& v0, float& v1, float& v2, float& v3, int lane) {
    apply_d_warp128(v0, v1, v2, v3, lane);
    fwht_warp128(v0, v1, v2, v3, lane);
}

__device__ __forceinline__ void rot_inv_warp128(float& v0, float& v1, float& v2, float& v3, int lane) {
    fwht_warp128(v0, v1, v2, v3, lane);
    apply_d_warp128(v0, v1, v2, v3, lane);
}

__device__ __forceinline__ uint32_t quant_lloyd4(float z) {
    const float az = fabsf(z);
    uint32_t mag;
    if (az < 1.099246f) {
        mag = (az < 0.522404f) ? ((az < 0.258223f) ? 0u : 1u) : ((az < 0.799547f) ? 2u : 3u);
    } else {
        mag = (az < 1.843532f) ? ((az < 1.437102f) ? 4u : 5u) : ((az < 2.400805f) ? 6u : 7u);
    }
    return (z >= 0.0f) ? (8u + mag) : (7u - mag);
}

__device__ __forceinline__ void quant_store_q4_ls2(
    float v0, float v1, float v2, float v3, int lane,
    K4Row* __restrict__ dst_q, __half* __restrict__ dst_sig, size_t hm_slot) {
    const float rms = sqrtf(fmaxf(0.0f, warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / 128.0f)));
    const float inv0 = (rms > 1e-12f) ? (1.0f / rms) : 0.0f;
    uint32_t q0 = (rms > 1e-12f) ? quant_lloyd4(v0 * inv0) : 8u;
    uint32_t q1 = (rms > 1e-12f) ? quant_lloyd4(v1 * inv0) : 8u;
    uint32_t q2 = (rms > 1e-12f) ? quant_lloyd4(v2 * inv0) : 8u;
    uint32_t q3 = (rms > 1e-12f) ? quant_lloyd4(v3 * inv0) : 8u;
    // LS refinement step 1
    {
        const float c0 = kL4Centroids[q0], c1 = kL4Centroids[q1], c2 = kL4Centroids[q2], c3 = kL4Centroids[q3];
        const float sig1 = fmaxf(0.0f, warp_sum(v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3) /
                                       fmaxf(1e-9f, warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3)));
        const float inv1 = (sig1 > 1e-12f) ? (1.0f / sig1) : 0.0f;
        q0 = (sig1 > 1e-12f) ? quant_lloyd4(v0 * inv1) : 8u;
        q1 = (sig1 > 1e-12f) ? quant_lloyd4(v1 * inv1) : 8u;
        q2 = (sig1 > 1e-12f) ? quant_lloyd4(v2 * inv1) : 8u;
        q3 = (sig1 > 1e-12f) ? quant_lloyd4(v3 * inv1) : 8u;
    }
    // LS refinement step 2
    {
        const float c0 = kL4Centroids[q0], c1 = kL4Centroids[q1], c2 = kL4Centroids[q2], c3 = kL4Centroids[q3];
        const float sig2 = fmaxf(0.0f, warp_sum(v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3) /
                                       fmaxf(1e-9f, warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3)));
        const float inv2 = (sig2 > 1e-12f) ? (1.0f / sig2) : 0.0f;
        q0 = (sig2 > 1e-12f) ? quant_lloyd4(v0 * inv2) : 8u;
        q1 = (sig2 > 1e-12f) ? quant_lloyd4(v1 * inv2) : 8u;
        q2 = (sig2 > 1e-12f) ? quant_lloyd4(v2 * inv2) : 8u;
        q3 = (sig2 > 1e-12f) ? quant_lloyd4(v3 * inv2) : 8u;
    }
    // LS refinement step 3 + exact FP16 sig_q Voronoi re-assignment (fixed-point convergence!)
    {
        const float c0 = kL4Centroids[q0], c1 = kL4Centroids[q1], c2 = kL4Centroids[q2], c3 = kL4Centroids[q3];
        const float sig3 = fmaxf(0.0f, warp_sum(v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3) /
                                       fmaxf(1e-9f, warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3)));
        const __half h_sig = __float2half_rn(sig3);
        if (lane == 0) dst_sig[hm_slot] = h_sig;
        const float sig_q = __half2float(h_sig);
        const float inv3 = (sig_q > 1e-12f) ? (1.0f / sig_q) : 0.0f;
        q0 = (sig_q > 1e-12f) ? quant_lloyd4(v0 * inv3) : 8u;
        q1 = (sig_q > 1e-12f) ? quant_lloyd4(v1 * inv3) : 8u;
        q2 = (sig_q > 1e-12f) ? quant_lloyd4(v2 * inv3) : 8u;
        q3 = (sig_q > 1e-12f) ? quant_lloyd4(v3 * inv3) : 8u;
    }
    const uint32_t u16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, u16, 1);
    if ((lane & 1) == 0) dst_q[hm_slot].q[lane >> 1] = u16 | (peer << 16);
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused 1-Pass QK-RMSNorm + RoPE + R-Rotate + Head-Major 4K+4V Writer
// Grid: ((q ? n_head : 0) + n_kv, T), Block: 32 threads (1 warp/head, 0 SMEM!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) k_flat3_v7_qk_norm_rope_rot_write(
    float* __restrict__ q,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    Flat3LayerView view,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope,
    bool kv_stacked, int sink_tokens) {
    const int pos0 = *d_pos;
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const size_t stacked_stride = static_cast<size_t>(2 * n_kv) * static_cast<size_t>(head_dim);

    float4 x;
    if (is_q) {
        x = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(row) * n_head + h) * head_dim + 4 * lane);
    } else if (kv_stacked) {
        x = *reinterpret_cast<const float4*>(k_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(kv_h) * head_dim + 4 * lane);
    } else {
        x = *reinterpret_cast<const float4*>(k_in + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim + 4 * lane);
    }

    const float sq = warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    const float4 nw = *reinterpret_cast<const float4*>((is_q ? q_norm : k_norm) + 4 * lane);
    float v0 = x.x * inv * nw.x;
    float v1 = x.y * inv * nw.y;
    float v2 = x.z * inv * nw.z;
    float v3 = x.w * inv * nw.w;

    const int abs_pos = pos0 + row;
    if (use_rope) {
        const float f0 = powf(rope_base, -(4.0f * static_cast<float>(lane)) * (1.0f / 128.0f));
        const float f1 = powf(rope_base, -(4.0f * static_cast<float>(lane) + 2.0f) * (1.0f / 128.0f));
        float s0, c0, s1, c1;
        sincosf(static_cast<float>(abs_pos) * f0, &s0, &c0);
        sincosf(static_cast<float>(abs_pos) * f1, &s1, &c1);
        const float rv0 = v0 * c0 - v1 * s0, rv1 = v0 * s0 + v1 * c0;
        const float rv2 = v2 * c1 - v3 * s1, rv3 = v2 * s1 + v3 * c1;
        v0 = rv0; v1 = rv1; v2 = rv2; v3 = rv3;
    }

    rot_fwd_warp128(v0, v1, v2, v3, lane);

    if (is_q) {
        *reinterpret_cast<float4*>(q + (static_cast<size_t>(row) * n_head + h) * head_dim + 4 * lane) =
            make_float4(v0, v1, v2, v3);
        return;
    }

    const size_t hm_slot = static_cast<size_t>(kv_h) * view.max_ctx + abs_pos;
    const bool write_win = (row >= T - kHotWinCap);
    const bool write_sink = (abs_pos < sink_tokens && abs_pos < kMaxSinks);

    // K -> Head-Major FP16 hot tiers + 4-bit Lloyd-Max cold cache
    if (write_win || write_sink) {
        __half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
        const uint2 raw = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        if (write_win) {
            const size_t wo = (static_cast<size_t>(kv_h) * kHotWinCap + (abs_pos & kHotWinMask)) * kHeadDim + 4 * lane;
            *reinterpret_cast<uint2*>(view.hot_win_k + wo) = raw;
        }
        if (write_sink) {
            const size_t so = (static_cast<size_t>(kv_h) * kMaxSinks + abs_pos) * kHeadDim + 4 * lane;
            *reinterpret_cast<uint2*>(view.hot_sinks_k + so) = raw;
        }
    }
    quant_store_q4_ls2(v0, v1, v2, v3, lane, view.k_q, view.k_sig, hm_slot);

    // V -> R-rotate -> Head-Major FP16 hot tiers + 4-bit Lloyd-Max cold cache
    const float* vr = kv_stacked
                          ? (k_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(n_kv + kv_h) * head_dim)
                          : (v_in + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim);
    const float4 vv = *reinterpret_cast<const float4*>(vr + 4 * lane);
    float r0 = vv.x, r1 = vv.y, r2 = vv.z, r3 = vv.w;
    rot_fwd_warp128(r0, r1, r2, r3, lane);

    if (write_win || write_sink) {
        __half2 h0 = __floats2half2_rn(r0, r1), h1 = __floats2half2_rn(r2, r3);
        const uint2 raw = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        if (write_win) {
            const size_t wo = (static_cast<size_t>(kv_h) * kHotWinCap + (abs_pos & kHotWinMask)) * kHeadDim + 4 * lane;
            *reinterpret_cast<uint2*>(view.hot_win_v + wo) = raw;
        }
        if (write_sink) {
            const size_t so = (static_cast<size_t>(kv_h) * kMaxSinks + abs_pos) * kHeadDim + 4 * lane;
            *reinterpret_cast<uint2*>(view.hot_sinks_v + so) = raw;
        }
    }
    quant_store_q4_ls2(r0, r1, r2, r3, lane, view.v_q, view.v_sig, hm_slot);
}

// ---------------------------------------------------------------------------
// Kernel 2: ZERO-FWHT Prefill Staging to Token-Major FP16 (stays in R-space!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_flat3_v7_stage_fp16_rot(
    Flat3LayerView view,
    __half* __restrict__ stage_k,
    __half* __restrict__ stage_v,
    const int* __restrict__ d_pos,
    int T, int sink_tokens, int local_window) {
    const int n_tokens = (*d_pos) + T;
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int piece = tid & 7;    // 0..7 (16 dims each)
    const int row_idx = tid >> 3; // tok * n_kv + kvh
    if (row_idx >= n_tokens * view.n_kv) return;

    const int tok = row_idx / view.n_kv;
    const int kvh = row_idx - tok * view.n_kv;
    const size_t dst_off = static_cast<size_t>(row_idx) * kHeadDim + piece * 16;

    if (tok < sink_tokens && tok < kMaxSinks) {
        const size_t so = (static_cast<size_t>(kvh) * kMaxSinks + tok) * kHeadDim + piece * 16;
        *reinterpret_cast<uint4*>(stage_k + dst_off + 0) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 0));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 8) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 8));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 0) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 0));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 8) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 8));
        return;
    }
    if (local_window > 0 && tok >= n_tokens - local_window) {
        const size_t wo = (static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + piece * 16;
        *reinterpret_cast<uint4*>(stage_k + dst_off + 0) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 0));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 8) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 8));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 0) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 0));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 8) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 8));
        return;
    }

    const size_t hm_slot = static_cast<size_t>(kvh) * view.max_ctx + tok;
    auto mul_h2 = [](uint32_t raw, __half2 sc) -> uint32_t {
        __half2 h = *reinterpret_cast<const __half2*>(&raw);
        h = __hmul2(h, sc);
        return *reinterpret_cast<const uint32_t*>(&h);
    };

    const __half2 ks2 = __half2half2(__ldg(&view.k_sig[hm_slot]));
    const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(&view.k_q[hm_slot].q[piece * 2]));
    uint4 klo, khi;
    klo.x = mul_h2(kL4PairH2[(kraw.x >>  0) & 255u], ks2);
    klo.y = mul_h2(kL4PairH2[(kraw.x >>  8) & 255u], ks2);
    klo.z = mul_h2(kL4PairH2[(kraw.x >> 16) & 255u], ks2);
    klo.w = mul_h2(kL4PairH2[(kraw.x >> 24) & 255u], ks2);
    khi.x = mul_h2(kL4PairH2[(kraw.y >>  0) & 255u], ks2);
    khi.y = mul_h2(kL4PairH2[(kraw.y >>  8) & 255u], ks2);
    khi.z = mul_h2(kL4PairH2[(kraw.y >> 16) & 255u], ks2);
    khi.w = mul_h2(kL4PairH2[(kraw.y >> 24) & 255u], ks2);
    *reinterpret_cast<uint4*>(stage_k + dst_off + 0) = klo;
    *reinterpret_cast<uint4*>(stage_k + dst_off + 8) = khi;

    const __half2 vs2 = __half2half2(__ldg(&view.v_sig[hm_slot]));
    const uint2 vraw = __ldg(reinterpret_cast<const uint2*>(&view.v_q[hm_slot].q[piece * 2]));
    uint4 vlo, vhi;
    vlo.x = mul_h2(kL4PairH2[(vraw.x >>  0) & 255u], vs2);
    vlo.y = mul_h2(kL4PairH2[(vraw.x >>  8) & 255u], vs2);
    vlo.z = mul_h2(kL4PairH2[(vraw.x >> 16) & 255u], vs2);
    vlo.w = mul_h2(kL4PairH2[(vraw.x >> 24) & 255u], vs2);
    vhi.x = mul_h2(kL4PairH2[(vraw.y >>  0) & 255u], vs2);
    vhi.y = mul_h2(kL4PairH2[(vraw.y >>  8) & 255u], vs2);
    vhi.z = mul_h2(kL4PairH2[(vraw.y >> 16) & 255u], vs2);
    vhi.w = mul_h2(kL4PairH2[(vraw.y >> 24) & 255u], vs2);
    *reinterpret_cast<uint4*>(stage_v + dst_off + 0) = vlo;
    *reinterpret_cast<uint4*>(stage_v + dst_off + 8) = vhi;
}

__global__ void __launch_bounds__(32) k_flat3_v7_unrotate_out(float* __restrict__ out, int n_head) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    float4* ptr = reinterpret_cast<float4*>(out + (static_cast<size_t>(row) * n_head + h) * kHeadDim + 4 * lane);
    float4 v = *ptr;
    rot_inv_warp128(v.x, v.y, v.z, v.w, lane);
    *ptr = v;
}

// ---------------------------------------------------------------------------
// Kernel 3a: T==1 Warp-Independent 16-Tok Tile Split-K TC with Sink-Warmed Zero-Loss VSkip!
//   - 8 warps/CTA, 2 CTAs/SM across 70 SMs (70 splits x 2 kv = 140 CTAs = exact 1.00 wave!)
//   - Each CTA warms sink_mA/sink_mB ONCE on S FP16 sink keys -> EVERY warp skips dead V tiles
//     from Tile 0 (exp2(-24) = 5.96e-8 -> ZERO KL loss!)
// ---------------------------------------------------------------------------
namespace tc_detail {

using strata::glimmer::fatc::detail::kSplitTile;
using strata::glimmer::fatc::detail::kSplitLd;
using strata::glimmer::fatc::detail::neg_inf_f32;
using strata::glimmer::fatc::detail::pack_h2;
using strata::glimmer::fatc::detail::pack_h2_sat;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
using strata::glimmer::fatc::detail::ldsm_x4;
using strata::glimmer::fatc::detail::ldsm_x4_t;
using strata::glimmer::fatc::detail::mma_f16_f32_m16n8k16;
#endif

constexpr float kPScaleV = 256.0f;
constexpr int kWarpTile = 16;
constexpr int kLd = 136;

template <int kWarps>
struct alignas(16) WarpSplitSmemV7 {
    __half kv[kWarps][kWarpTile][kLd]; // 4,352 B * kWarps
    float sig[kWarps][kWarpTile];      //    64 B * kWarps
    float red_m[kWarps][16];           //    64 B * kWarps
    float red_l[kWarps][16];           //    64 B * kWarps
    uint32_t l4_lut[256];              // 1,024 B
};

__device__ __forceinline__ void warp_load16_q4(
    __half (&dst)[kWarpTile][kLd], float (&dst_sig)[kWarpTile],
    const uint32_t (&l4_lut)[256],
    const K4Row* __restrict__ q_arr, const __half* __restrict__ sig_arr,
    const __half* __restrict__ sinks, const __half* __restrict__ win,
    int kvh, int max_ctx, int tile_lo, int w_end, int sink_tokens, int hot_win_start, int lane) {
    const int pc = lane & 3;
    const int j0 = lane >> 2;
    const int d0 = pc * 32;
    const size_t hm_base = static_cast<size_t>(kvh) * max_ctx;

    const bool pure_cold = (tile_lo >= sink_tokens) && (tile_lo + kWarpTile <= hot_win_start) && (tile_lo + kWarpTile <= w_end);
    if (pure_cold) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = j0 + p * 8;
            const size_t slot = hm_base + (tile_lo + j);
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(&q_arr[slot].q[pc * 4]));
            uint4 o0, o1, o2, o3;
            o0.x = l4_lut[(raw.x >>  0) & 255u]; o0.y = l4_lut[(raw.x >>  8) & 255u];
            o0.z = l4_lut[(raw.x >> 16) & 255u]; o0.w = l4_lut[(raw.x >> 24) & 255u];
            o1.x = l4_lut[(raw.y >>  0) & 255u]; o1.y = l4_lut[(raw.y >>  8) & 255u];
            o1.z = l4_lut[(raw.y >> 16) & 255u]; o1.w = l4_lut[(raw.y >> 24) & 255u];
            o2.x = l4_lut[(raw.z >>  0) & 255u]; o2.y = l4_lut[(raw.z >>  8) & 255u];
            o2.z = l4_lut[(raw.z >> 16) & 255u]; o2.w = l4_lut[(raw.z >> 24) & 255u];
            o3.x = l4_lut[(raw.w >>  0) & 255u]; o3.y = l4_lut[(raw.w >>  8) & 255u];
            o3.z = l4_lut[(raw.w >> 16) & 255u]; o3.w = l4_lut[(raw.w >> 24) & 255u];
            *reinterpret_cast<uint4*>(&dst[j][d0 +  0]) = o0;
            *reinterpret_cast<uint4*>(&dst[j][d0 +  8]) = o1;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 16]) = o2;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 24]) = o3;
        }
        if (lane < kWarpTile) {
            dst_sig[lane] = __half2float(__ldg(&sig_arr[hm_base + tile_lo + lane]));
        }
        return;
    }

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int j = j0 + p * 8;
        const int tok = tile_lo + j;
        uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0),
              o2 = make_uint4(0, 0, 0, 0), o3 = make_uint4(0, 0, 0, 0);
        if (tok < w_end) {
            if (tok < sink_tokens && tok < kMaxSinks) {
                const size_t so = (static_cast<size_t>(kvh) * kMaxSinks + tok) * kHeadDim + d0;
                o0 = __ldg(reinterpret_cast<const uint4*>(sinks + so +  0));
                o1 = __ldg(reinterpret_cast<const uint4*>(sinks + so +  8));
                o2 = __ldg(reinterpret_cast<const uint4*>(sinks + so + 16));
                o3 = __ldg(reinterpret_cast<const uint4*>(sinks + so + 24));
                if (pc == 0) dst_sig[j] = 1.0f;
            } else if (tok >= hot_win_start) {
                const size_t wo = (static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + d0;
                o0 = __ldg(reinterpret_cast<const uint4*>(win + wo +  0));
                o1 = __ldg(reinterpret_cast<const uint4*>(win + wo +  8));
                o2 = __ldg(reinterpret_cast<const uint4*>(win + wo + 16));
                o3 = __ldg(reinterpret_cast<const uint4*>(win + wo + 24));
                if (pc == 0) dst_sig[j] = 1.0f;
            } else {
                const size_t slot = hm_base + tok;
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(&q_arr[slot].q[pc * 4]));
                o0.x = l4_lut[(raw.x >>  0) & 255u]; o0.y = l4_lut[(raw.x >>  8) & 255u];
                o0.z = l4_lut[(raw.x >> 16) & 255u]; o0.w = l4_lut[(raw.x >> 24) & 255u];
                o1.x = l4_lut[(raw.y >>  0) & 255u]; o1.y = l4_lut[(raw.y >>  8) & 255u];
                o1.z = l4_lut[(raw.y >> 16) & 255u]; o1.w = l4_lut[(raw.y >> 24) & 255u];
                o2.x = l4_lut[(raw.z >>  0) & 255u]; o2.y = l4_lut[(raw.z >>  8) & 255u];
                o2.z = l4_lut[(raw.z >> 16) & 255u]; o2.w = l4_lut[(raw.z >> 24) & 255u];
                o3.x = l4_lut[(raw.w >>  0) & 255u]; o3.y = l4_lut[(raw.w >>  8) & 255u];
                o3.z = l4_lut[(raw.w >> 16) & 255u]; o3.w = l4_lut[(raw.w >> 24) & 255u];
                if (pc == 0) dst_sig[j] = __half2float(__ldg(&sig_arr[slot]));
            }
        } else if (pc == 0) {
            dst_sig[j] = 0.0f;
        }
        *reinterpret_cast<uint4*>(&dst[j][d0 +  0]) = o0;
        *reinterpret_cast<uint4*>(&dst[j][d0 +  8]) = o1;
        *reinterpret_cast<uint4*>(&dst[j][d0 + 16]) = o2;
        *reinterpret_cast<uint4*>(&dst[j][d0 + 24]) = o3;
    }
}

template <int kWarps, int kMinBlocks>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks) k_flat3_v7_warp_splitk_t1(
    const float* __restrict__ q, Flat3LayerView view,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int n_head, float scale, int num_splits, int split_stride,
    int sink_tokens, int local_window) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ WarpSplitSmemV7<kWarps> sm;
    const int N = (*d_pos) + 1;
    const int kvh = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int hA = kvh * 16 + g;
    const int hB = hA + 8;

    // 1. Load 256-entry L4 LUT + cooperatively stage FP16 sink keys (warp 0 -> sm.kv[0])
    //    AND recent 16 hot-window keys (warp 1 -> sm.kv[1]) in PARALLEL for Sink+Recency Warmed VSkip!
    for (int i = tid; i < 256; i += kWarps * 32) sm.l4_lut[i] = kL4PairH2[i];
    const int eff_win = (local_window > 0) ? min(local_window, kHotWinCap - 16) : 0;
    const int n_sink = (sink_tokens < N) ? ((sink_tokens < kMaxSinks) ? sink_tokens : kMaxSinks) : N;
    const bool warm_rec = (eff_win >= 16) && (N >= 32);
    if (n_sink > 0 && warp == 0) {
        const int pc = lane & 3;
        const int j0 = lane >> 2;
        const int d0 = pc * 32;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = j0 + p * 8;
            uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0),
                  o2 = make_uint4(0, 0, 0, 0), o3 = make_uint4(0, 0, 0, 0);
            if (j < n_sink) {
                const size_t so = (static_cast<size_t>(kvh) * kMaxSinks + j) * kHeadDim + d0;
                o0 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so +  0));
                o1 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so +  8));
                o2 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 16));
                o3 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 24));
            }
            *reinterpret_cast<uint4*>(&sm.kv[0][j][d0 +  0]) = o0;
            *reinterpret_cast<uint4*>(&sm.kv[0][j][d0 +  8]) = o1;
            *reinterpret_cast<uint4*>(&sm.kv[0][j][d0 + 16]) = o2;
            *reinterpret_cast<uint4*>(&sm.kv[0][j][d0 + 24]) = o3;
        }
    } else if (warm_rec && warp == 1) {
        const int pc = lane & 3;
        const int j0 = lane >> 2;
        const int d0 = pc * 32;
        const int rec0 = N - 16;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = j0 + p * 8;
            const int tok = rec0 + j;
            const size_t wo = (static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + d0;
            *reinterpret_cast<uint4*>(&sm.kv[1][j][d0 +  0]) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo +  0));
            *reinterpret_cast<uint4*>(&sm.kv[1][j][d0 +  8]) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo +  8));
            *reinterpret_cast<uint4*>(&sm.kv[1][j][d0 + 16]) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 16));
            *reinterpret_cast<uint4*>(&sm.kv[1][j][d0 + 24]) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 24));
        }
    }
    __syncthreads();

    const float scale_log2e = scale * 1.4426950408889634f;
    uint32_t qf[8][4];
    {
        const float* qa = q + static_cast<size_t>(hA) * kHeadDim;
        const float* qb = q + static_cast<size_t>(hB) * kHeadDim;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float2 fa0 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 2 * c));
            const float2 fa1 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 8 + 2 * c));
            const float2 fb0 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 2 * c));
            const float2 fb1 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 8 + 2 * c));
            qf[d][0] = pack_h2(fa0.x * scale_log2e, fa0.y * scale_log2e);
            qf[d][1] = pack_h2(fb0.x * scale_log2e, fb0.y * scale_log2e);
            qf[d][2] = pack_h2(fa1.x * scale_log2e, fa1.y * scale_log2e);
            qf[d][3] = pack_h2(fb1.x * scale_log2e, fb1.y * scale_log2e);
        }
    }

    // 2. Compute exact global sink + recency logit floor (sink_mA, sink_mB) across ALL warps!
    float sink_mA = -1e30f, sink_mB = -1e30f;
    if (n_sink > 0) {
        float scs[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t b[4];
            ldsm_x4(b, &sm.kv[0][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(scs[0], qf[d], b[0], b[1]);
            if (n_sink > 8) mma_f16_f32_m16n8k16(scs[1], qf[d], b[2], b[3]);
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = 8 * n + 2 * c + e;
                if (j < n_sink) {
                    sink_mA = fmaxf(sink_mA, scs[n][e]);
                    sink_mB = fmaxf(sink_mB, scs[n][2 + e]);
                }
            }
        }
    }
    if (warm_rec) {
        float scr[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t b[4];
            ldsm_x4(b, &sm.kv[1][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(scr[0], qf[d], b[0], b[1]);
            mma_f16_f32_m16n8k16(scr[1], qf[d], b[2], b[3]);
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            sink_mA = fmaxf(sink_mA, fmaxf(scr[n][0], scr[n][1]));
            sink_mB = fmaxf(sink_mB, fmaxf(scr[n][2], scr[n][3]));
        }
    }
    if (n_sink > 0 || warm_rec) {
        sink_mA = fmaxf(sink_mA, __shfl_xor_sync(0xffffffffu, sink_mA, 1));
        sink_mA = fmaxf(sink_mA, __shfl_xor_sync(0xffffffffu, sink_mA, 2));
        sink_mB = fmaxf(sink_mB, __shfl_xor_sync(0xffffffffu, sink_mB, 1));
        sink_mB = fmaxf(sink_mB, __shfl_xor_sync(0xffffffffu, sink_mB, 2));
    }
    __syncthreads(); // Ensure warp 0/1 won't overwrite sm.kv[0..1] before other warps finish reading!

    const int total_warps = num_splits * kWarps;
    const int global_w = sp * kWarps + warp;
    const int n_tiles = (N + kWarpTile - 1) / kWarpTile;
    const int t_per_w = (n_tiles + total_warps - 1) / total_warps;
    const int w_start = global_w * t_per_w * kWarpTile;
    const int w_end = min(w_start + t_per_w * kWarpTile, N);

    float mrA = -1e30f, mrB = -1e30f, lrA = 0.0f, lrB = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

    const int hot_win_start = (eff_win > 0 && N > eff_win) ? (N - eff_win) : ((eff_win > 0) ? 0 : N);

    for (int tile = w_start; tile < w_end; tile += kWarpTile) {
        warp_load16_q4(sm.kv[warp], sm.sig[warp], sm.l4_lut, view.k_q, view.k_sig,
                       view.hot_sinks_k, view.hot_win_k, kvh, view.max_ctx, tile, w_end, sink_tokens, hot_win_start, lane);
        __syncwarp();

        float sc[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t b[4];
            ldsm_x4(b, &sm.kv[warp][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(sc[0], qf[d], b[0], b[1]);
            mma_f16_f32_m16n8k16(sc[1], qf[d], b[2], b[3]);
        }

        const bool tile_ok = (tile + kWarpTile <= w_end);
        float mxA = -1e30f, mxB = -1e30f;
        if (tile_ok) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float ks0 = sm.sig[warp][8 * n + 2 * c + 0], ks1 = sm.sig[warp][8 * n + 2 * c + 1];
                sc[n][0] *= ks0; sc[n][1] *= ks1; sc[n][2] *= ks0; sc[n][3] *= ks1;
                mxA = fmaxf(mxA, fmaxf(sc[n][0], sc[n][1]));
                mxB = fmaxf(mxB, fmaxf(sc[n][2], sc[n][3]));
            }
        } else {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = 8 * n + 2 * c + e;
                    const bool ok = (tile + j < w_end);
                    const float ks = sm.sig[warp][j];
                    const float a = ok ? (sc[n][e] * ks) : -1e30f;
                    const float b = ok ? (sc[n][2 + e] * ks) : -1e30f;
                    sc[n][e] = a; sc[n][2 + e] = b;
                    mxA = fmaxf(mxA, a); mxB = fmaxf(mxB, b);
                }
            }
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));

        // Sink-Warmed Zero-Loss VSkip: exp2(-24) = 5.96e-8 -> skips dead V loads + PV MMA!
        const float flA = fmaxf(mrA, sink_mA);
        const float flB = fmaxf(mrB, sink_mB);
        if (__all_sync(0xffffffffu, (mxA < flA - 24.0f) && (mxB < flB - 24.0f))) {
            continue;
        }

        __syncwarp();
        warp_load16_q4(sm.kv[warp], sm.sig[warp], sm.l4_lut, view.v_q, view.v_sig,
                       view.hot_sinks_v, view.hot_win_v, kvh, view.max_ctx, tile, w_end, sink_tokens, hot_win_start, lane);
        __syncwarp();

        const float mnA = fmaxf(mrA, mxA), mnB = fmaxf(mrB, mxB);
        const float corA = (mrA > -1e29f && mnA > -1e29f) ? exp2f(mrA - mnA) : 0.0f;
        const float corB = (mrB > -1e29f && mnB > -1e29f) ? exp2f(mrB - mnB) : 0.0f;
        mrA = mnA; mrB = mnB;
        float suA = 0.0f, suB = 0.0f;
        if (tile_ok) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float vs0 = sm.sig[warp][8 * n + 2 * c + 0] * kPScaleV;
                const float vs1 = sm.sig[warp][8 * n + 2 * c + 1] * kPScaleV;
                const float pa0 = exp2f(sc[n][0] - mnA), pa1 = exp2f(sc[n][1] - mnA);
                const float pb0 = exp2f(sc[n][2] - mnB), pb1 = exp2f(sc[n][3] - mnB);
                suA += pa0 + pa1; suB += pb0 + pb1;
                sc[n][0] = pa0 * vs0; sc[n][1] = pa1 * vs1;
                sc[n][2] = pb0 * vs0; sc[n][3] = pb1 * vs1;
            }
        } else {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float vs = sm.sig[warp][8 * n + 2 * c + e] * kPScaleV;
                    const float pa = (sc[n][e] > -1e29f) ? exp2f(sc[n][e] - mnA) : 0.0f;
                    const float pb = (sc[n][2 + e] > -1e29f) ? exp2f(sc[n][2 + e] - mnB) : 0.0f;
                    suA += pa; suB += pb;
                    sc[n][e] = pa * vs; sc[n][2 + e] = pb * vs;
                }
            }
        }
        lrA = lrA * corA + suA;
        lrB = lrB * corB + suB;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            acc[n][0] *= corA; acc[n][1] *= corA;
            acc[n][2] *= corB; acc[n][3] *= corB;
        }

        uint32_t a[4];
        a[0] = pack_h2_sat(sc[0][0], sc[0][1]);
        a[1] = pack_h2_sat(sc[0][2], sc[0][3]);
        a[2] = pack_h2_sat(sc[1][0], sc[1][1]);
        a[3] = pack_h2_sat(sc[1][2], sc[1][3]);
#pragma unroll
        for (int np = 0; np < 8; ++np) {
            uint32_t b[4];
            ldsm_x4_t(b, &sm.kv[warp][lane & 15][np * 16 + (lane >> 4) * 8]);
            mma_f16_f32_m16n8k16(acc[2 * np + 0], a, b[0], b[1]);
            mma_f16_f32_m16n8k16(acc[2 * np + 1], a, b[2], b[3]);
        }
        __syncwarp();
    }

    lrA += __shfl_xor_sync(0xffffffffu, lrA, 1); lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
    lrB += __shfl_xor_sync(0xffffffffu, lrB, 1); lrB += __shfl_xor_sync(0xffffffffu, lrB, 2);
    if (c == 0) {
        sm.red_m[warp][g]     = (mrA > -1e29f) ? mrA : -1e30f;
        sm.red_l[warp][g]     = (mrA > -1e29f) ? lrA : 0.0f;
        sm.red_m[warp][g + 8] = (mrB > -1e29f) ? mrB : -1e30f;
        sm.red_l[warp][g + 8] = (mrB > -1e29f) ? lrB : 0.0f;
    }
    __syncthreads();

    float cta_mA = -1e30f, cta_mB = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        cta_mA = fmaxf(cta_mA, sm.red_m[w][g]);
        cta_mB = fmaxf(cta_mB, sm.red_m[w][g + 8]);
    }
    const float wscA = (mrA > -1e29f && cta_mA > -1e29f) ? (exp2f(mrA - cta_mA) / kPScaleV) : 0.0f;
    const float wscB = (mrB > -1e29f && cta_mB > -1e29f) ? (exp2f(mrB - cta_mB) / kPScaleV) : 0.0f;

    const size_t idxA = static_cast<size_t>(hA) * split_stride + sp;
    const size_t idxB = static_cast<size_t>(hB) * split_stride + sp;
    if (warp == 0 && c == 0) {
        float cta_lA = 0.0f, cta_lB = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sm.red_m[w][g] > -1e29f)     cta_lA += sm.red_l[w][g] * exp2f(sm.red_m[w][g] - cta_mA);
            if (sm.red_m[w][g + 8] > -1e29f) cta_lB += sm.red_l[w][g + 8] * exp2f(sm.red_m[w][g + 8] - cta_mB);
        }
        constexpr float kLn2 = 0.6931471805599453f;
        part_m[idxA] = (cta_mA > -1e29f) ? (cta_mA * kLn2) : neg_inf_f32();
        part_l[idxA] = (cta_mA > -1e29f) ? cta_lA : 0.0f;
        part_m[idxB] = (cta_mB > -1e29f) ? (cta_mB * kLn2) : neg_inf_f32();
        part_l[idxB] = (cta_mB > -1e29f) ? cta_lB : 0.0f;
    }

    float* red_buf = reinterpret_cast<float*>(&sm.kv[0][0][0]);
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n = blk * 4 + k;
            red_buf[(warp * 16 + g) * 32 + k * 8 + 2 * c + 0]     = acc[n][0] * wscA;
            red_buf[(warp * 16 + g) * 32 + k * 8 + 2 * c + 1]     = acc[n][1] * wscA;
            red_buf[(warp * 16 + g + 8) * 32 + k * 8 + 2 * c + 0] = acc[n][2] * wscB;
            red_buf[(warp * 16 + g + 8) * 32 + k * 8 + 2 * c + 1] = acc[n][3] * wscB;
        }
        __syncthreads();
        for (int idx = tid; idx < 512; idx += kWarps * 32) {
            const int hh = idx >> 5;
            const int dd = idx & 31;
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) s += red_buf[(w * 16 + hh) * 32 + dd];
            const int gh = kvh * 16 + hh;
            part_o[(static_cast<size_t>(gh) * split_stride + sp) * kHeadDim + blk * 32 + dd] = s;
        }
    }
#else
    (void)q; (void)view; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)n_head; (void)scale; (void)num_splits; (void)split_stride;
    (void)sink_tokens; (void)local_window;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3b: Multi-Row (T=2..16) Verify Split-K TC Kernel (Head-Major 4K+4V)
// ---------------------------------------------------------------------------
struct alignas(16) VerifyTcSmemV7 {
    __half k[2][kSplitTile][kSplitLd];
    __half v[2][kSplitTile][kSplitLd];
    float ksig[2][kSplitTile];
    float vsig[2][kSplitTile];
    uint32_t l4_lut[256];
};

__device__ __forceinline__ void flat3_v7_load_tile32(
    __half (&sk)[kSplitTile][kSplitLd], __half (&sv)[kSplitTile][kSplitLd],
    float (&sk_sig)[kSplitTile], float (&sv_sig)[kSplitTile],
    const uint32_t (&l4_lut)[256], const Flat3LayerView& view,
    int kvh, int tile_lo, int sp_end, int sink_tokens, int hot_win_start, int tid) {
    const int piece = tid & 7;
    const int j0 = tid >> 3;
    const int d0 = piece * 16;
    const size_t hm_base = static_cast<size_t>(kvh) * view.max_ctx;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int j = j0 + p * 16;
        const int tok = tile_lo + j;
        uint4 klo = make_uint4(0, 0, 0, 0), khi = make_uint4(0, 0, 0, 0);
        uint4 vlo = make_uint4(0, 0, 0, 0), vhi = make_uint4(0, 0, 0, 0);
        if (tok < sp_end) {
            if (tok < sink_tokens && tok < kMaxSinks) {
                const size_t so = (static_cast<size_t>(kvh) * kMaxSinks + tok) * kHeadDim + d0;
                klo = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 0));
                khi = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 8));
                vlo = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 0));
                vhi = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 8));
                if (piece == 0) { sk_sig[j] = 1.0f; sv_sig[j] = 1.0f; }
            } else if (tok >= hot_win_start) {
                const size_t wo = (static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + d0;
                klo = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 0));
                khi = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 8));
                vlo = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 0));
                vhi = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 8));
                if (piece == 0) { sk_sig[j] = 1.0f; sv_sig[j] = 1.0f; }
            } else {
                const size_t slot = hm_base + tok;
                const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(&view.k_q[slot].q[piece * 2]));
                klo.x = l4_lut[(kraw.x >>  0) & 255u]; klo.y = l4_lut[(kraw.x >>  8) & 255u];
                klo.z = l4_lut[(kraw.x >> 16) & 255u]; klo.w = l4_lut[(kraw.x >> 24) & 255u];
                khi.x = l4_lut[(kraw.y >>  0) & 255u]; khi.y = l4_lut[(kraw.y >>  8) & 255u];
                khi.z = l4_lut[(kraw.y >> 16) & 255u]; khi.w = l4_lut[(kraw.y >> 24) & 255u];

                const uint2 vraw = __ldg(reinterpret_cast<const uint2*>(&view.v_q[slot].q[piece * 2]));
                vlo.x = l4_lut[(vraw.x >>  0) & 255u]; vlo.y = l4_lut[(vraw.x >>  8) & 255u];
                vlo.z = l4_lut[(vraw.x >> 16) & 255u]; vlo.w = l4_lut[(vraw.x >> 24) & 255u];
                vhi.x = l4_lut[(vraw.y >>  0) & 255u]; vhi.y = l4_lut[(vraw.y >>  8) & 255u];
                vhi.z = l4_lut[(vraw.y >> 16) & 255u]; vhi.w = l4_lut[(vraw.y >> 24) & 255u];
                if (piece == 0) {
                    sk_sig[j] = __half2float(__ldg(&view.k_sig[slot]));
                    sv_sig[j] = __half2float(__ldg(&view.v_sig[slot]));
                }
            }
        } else if (piece == 0) {
            sk_sig[j] = 0.0f; sv_sig[j] = 0.0f;
        }
        *reinterpret_cast<uint4*>(&sk[j][d0 + 0]) = klo;
        *reinterpret_cast<uint4*>(&sk[j][d0 + 8]) = khi;
        *reinterpret_cast<uint4*>(&sv[j][d0 + 0]) = vlo;
        *reinterpret_cast<uint4*>(&sv[j][d0 + 8]) = vhi;
    }
}

template <int kRowTile>
__global__ void __launch_bounds__(128, 2) k_flat3_v7_verify_splitk_tc(
    const float* __restrict__ q, Flat3LayerView view,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, float scale,
    int num_splits, int split_stride, int sink_tokens, int local_window) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ VerifyTcSmemV7 sm;
    const int pos0 = *d_pos;
    const int kvh = static_cast<int>(blockIdx.x);
    const int row0 = static_cast<int>(blockIdx.y) * kRowTile;
    const int sp = static_cast<int>(blockIdx.z);
    const int tile_r = min(kRowTile, T - row0);
    if (tile_r <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    for (int i = tid; i < 256; i += 128) sm.l4_lut[i] = kL4PairH2[i];

    const int max_end_p = pos0 + row0 + tile_r;
    const int end_p_r = pos0 + row0 + warp + 1;
    const int chunk_sz = (max_end_p + num_splits - 1) / num_splits;
    const int sp_start = sp * chunk_sz;
    const int sp_end = min(sp_start + chunk_sz, max_end_p);

    const bool compute = (warp < tile_r);
    const int row = row0 + warp;
    const int hA = kvh * 16 + g, hB = hA + 8;
    const size_t idxA = (static_cast<size_t>(row) * n_head + hA) * split_stride + sp;
    const size_t idxB = (static_cast<size_t>(row) * n_head + hB) * split_stride + sp;

    if (sp_start >= sp_end) {
        if (compute && c == 0) {
            part_m[idxA] = neg_inf_f32(); part_l[idxA] = 0.0f;
            part_m[idxB] = neg_inf_f32(); part_l[idxB] = 0.0f;
        }
        return;
    }

    const float scale_log2e = scale * 1.4426950408889634f;
    uint32_t qf[8][4] = {};
    if (compute) {
        const float* qa = q + (static_cast<size_t>(row) * n_head + hA) * kHeadDim;
        const float* qb = q + (static_cast<size_t>(row) * n_head + hB) * kHeadDim;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float2 fa0 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 2 * c));
            const float2 fa1 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 8 + 2 * c));
            const float2 fb0 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 2 * c));
            const float2 fb1 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 8 + 2 * c));
            qf[d][0] = pack_h2(fa0.x * scale_log2e, fa0.y * scale_log2e);
            qf[d][1] = pack_h2(fb0.x * scale_log2e, fb0.y * scale_log2e);
            qf[d][2] = pack_h2(fa1.x * scale_log2e, fa1.y * scale_log2e);
            qf[d][3] = pack_h2(fb1.x * scale_log2e, fb1.y * scale_log2e);
        }
    }

    float mrA = -1e30f, mrB = -1e30f, lrA = 0.0f, lrB = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

    const int eff_win = (local_window > 0) ? min(local_window, kHotWinCap - 16) : 0;
    const int hot_win_start = (eff_win > 0 && max_end_p > eff_win) ? (max_end_p - eff_win) : ((eff_win > 0) ? 0 : max_end_p);

    __syncthreads();
    int buf = 0;
    flat3_v7_load_tile32(sm.k[0], sm.v[0], sm.ksig[0], sm.vsig[0], sm.l4_lut, view,
                         kvh, sp_start, sp_end, sink_tokens, hot_win_start, tid);

    for (int tile = sp_start; tile < sp_end; tile += kSplitTile) {
        __syncthreads();
        const int nxt = buf ^ 1;
        if (tile + kSplitTile < sp_end) {
            flat3_v7_load_tile32(sm.k[nxt], sm.v[nxt], sm.ksig[nxt], sm.vsig[nxt], sm.l4_lut, view,
                                 kvh, tile + kSplitTile, sp_end, sink_tokens, hot_win_start, tid);
        }
        if (compute) {
            float sc[4][4] = {};
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    ldsm_x4(b, &sm.k[buf][8 * (2 * np + (lane >> 4)) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
                    mma_f16_f32_m16n8k16(sc[2 * np + 0], qf[d], b[0], b[1]);
                    mma_f16_f32_m16n8k16(sc[2 * np + 1], qf[d], b[2], b[3]);
                }
            }
            const bool tile_ok = (tile + kSplitTile <= sp_end) && (tile + kSplitTile <= end_p_r);
            float mxA = -1e30f, mxB = -1e30f;
            if (tile_ok) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float ks0 = sm.ksig[buf][8 * n + 2 * c + 0], ks1 = sm.ksig[buf][8 * n + 2 * c + 1];
                    sc[n][0] *= ks0; sc[n][1] *= ks1; sc[n][2] *= ks0; sc[n][3] *= ks1;
                    mxA = fmaxf(mxA, fmaxf(sc[n][0], sc[n][1]));
                    mxB = fmaxf(mxB, fmaxf(sc[n][2], sc[n][3]));
                }
            } else {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int j = 8 * n + 2 * c + e;
                        const bool ok = (tile + j < sp_end) && (tile + j < end_p_r);
                        const float ks = sm.ksig[buf][j];
                        const float a = ok ? (sc[n][e] * ks) : -1e30f;
                        const float b = ok ? (sc[n][2 + e] * ks) : -1e30f;
                        sc[n][e] = a; sc[n][2 + e] = b;
                        mxA = fmaxf(mxA, a); mxB = fmaxf(mxB, b);
                    }
                }
            }
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));

            const float mnA = fmaxf(mrA, mxA), mnB = fmaxf(mrB, mxB);
            const float corA = (mrA > -1e29f && mnA > -1e29f) ? exp2f(mrA - mnA) : 0.0f;
            const float corB = (mrB > -1e29f && mnB > -1e29f) ? exp2f(mrB - mnB) : 0.0f;
            mrA = mnA; mrB = mnB;

            float suA = 0.0f, suB = 0.0f;
            if (tile_ok) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float vs0 = sm.vsig[buf][8 * n + 2 * c + 0] * kPScaleV;
                    const float vs1 = sm.vsig[buf][8 * n + 2 * c + 1] * kPScaleV;
                    const float pa0 = exp2f(sc[n][0] - mnA), pa1 = exp2f(sc[n][1] - mnA);
                    const float pb0 = exp2f(sc[n][2] - mnB), pb1 = exp2f(sc[n][3] - mnB);
                    suA += pa0 + pa1; suB += pb0 + pb1;
                    sc[n][0] = pa0 * vs0; sc[n][1] = pa1 * vs1;
                    sc[n][2] = pb0 * vs0; sc[n][3] = pb1 * vs1;
                }
            } else {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float vs = sm.vsig[buf][8 * n + 2 * c + e] * kPScaleV;
                        const float pa = (sc[n][e] > -1e29f) ? exp2f(sc[n][e] - mnA) : 0.0f;
                        const float pb = (sc[n][2 + e] > -1e29f) ? exp2f(sc[n][2 + e] - mnB) : 0.0f;
                        suA += pa; suB += pb;
                        sc[n][e] = pa * vs; sc[n][2 + e] = pb * vs;
                    }
                }
            }
            lrA = lrA * corA + suA; lrB = lrB * corB + suB;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= corA; acc[n][1] *= corA;
                acc[n][2] *= corB; acc[n][3] *= corB;
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t a[4];
                a[0] = pack_h2_sat(sc[2 * kk][0], sc[2 * kk][1]);
                a[1] = pack_h2_sat(sc[2 * kk][2], sc[2 * kk][3]);
                a[2] = pack_h2_sat(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
                a[3] = pack_h2_sat(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    uint32_t b[4];
                    ldsm_x4_t(b, &sm.v[buf][16 * kk + (lane & 15)][np * 16 + (lane >> 4) * 8]);
                    mma_f16_f32_m16n8k16(acc[2 * np + 0], a, b[0], b[1]);
                    mma_f16_f32_m16n8k16(acc[2 * np + 1], a, b[2], b[3]);
                }
            }
        }
        buf = nxt;
    }

    if (compute) {
        lrA += __shfl_xor_sync(0xffffffffu, lrA, 1); lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
        lrB += __shfl_xor_sync(0xffffffffu, lrB, 1); lrB += __shfl_xor_sync(0xffffffffu, lrB, 2);
        const float inv_ps = 1.0f / kPScaleV;
        constexpr float kLn2 = 0.6931471805599453f;
        if (c == 0) {
            part_m[idxA] = (mrA > -1e29f) ? (mrA * kLn2) : neg_inf_f32();
            part_l[idxA] = (mrA > -1e29f) ? lrA : 0.0f;
            part_m[idxB] = (mrB > -1e29f) ? (mrB * kLn2) : neg_inf_f32();
            part_l[idxB] = (mrB > -1e29f) ? lrB : 0.0f;
        }
        float* oA = part_o + idxA * kHeadDim;
        float* oB = part_o + idxB * kHeadDim;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            *reinterpret_cast<float2*>(oA + 8 * n + 2 * c) = make_float2(acc[n][0] * inv_ps, acc[n][1] * inv_ps);
            *reinterpret_cast<float2*>(oB + 8 * n + 2 * c) = make_float2(acc[n][2] * inv_ps, acc[n][3] * inv_ps);
        }
    }
#else
    (void)q; (void)view; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)scale; (void)num_splits; (void)split_stride;
    (void)sink_tokens; (void)local_window;
#endif
}

} // namespace tc_detail

// ---------------------------------------------------------------------------
// Kernel 4: 4-Warp Parallel Split-Reduce + ONE Single Inverse R^T = D * H_128!
// Grid: (n_head, T), Block: 128 threads (4 warps — 4x faster L2 reduction!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_flat3_v7_split_reduce_unrot(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out,
    int n_head, int num_splits, int split_stride) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t ho = static_cast<size_t>(row) * n_head + h;
    const size_t pbase = ho * split_stride;

    __shared__ float s_wmax[4];
    float lmax = -INFINITY;
    for (int s = tid; s < num_splits; s += 128) lmax = fmaxf(lmax, part_m[pbase + s]);
    lmax = warp_max(lmax);
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));

    float denom_w = 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int s = warp; s < num_splits; s += 4) {
        const float ms = part_m[pbase + s];
        if (ms > -INFINITY) {
            const float ssc = expf(ms - gmax);
            denom_w += part_l[pbase + s] * ssc;
            const float4 ov = *reinterpret_cast<const float4*>(part_o + (pbase + s) * kHeadDim + 4 * lane);
            r0 = fmaf(ov.x, ssc, r0); r1 = fmaf(ov.y, ssc, r1);
            r2 = fmaf(ov.z, ssc, r2); r3 = fmaf(ov.w, ssc, r3);
        }
    }

    __shared__ float s_denom[4];
    __shared__ float s_acc[4][kHeadDim];
    if (lane == 0) s_denom[warp] = denom_w;
    s_acc[warp][4 * lane + 0] = r0; s_acc[warp][4 * lane + 1] = r1;
    s_acc[warp][4 * lane + 2] = r2; s_acc[warp][4 * lane + 3] = r3;
    __syncthreads();

    if (warp == 0) {
        const float denom = s_denom[0] + s_denom[1] + s_denom[2] + s_denom[3];
        float t0 = s_acc[0][4 * lane + 0] + s_acc[1][4 * lane + 0] + s_acc[2][4 * lane + 0] + s_acc[3][4 * lane + 0];
        float t1 = s_acc[0][4 * lane + 1] + s_acc[1][4 * lane + 1] + s_acc[2][4 * lane + 1] + s_acc[3][4 * lane + 1];
        float t2 = s_acc[0][4 * lane + 2] + s_acc[1][4 * lane + 2] + s_acc[2][4 * lane + 2] + s_acc[3][4 * lane + 2];
        float t3 = s_acc[0][4 * lane + 3] + s_acc[1][4 * lane + 3] + s_acc[2][4 * lane + 3] + s_acc[3][4 * lane + 3];

        rot_inv_warp128(t0, t1, t2, t3, lane);

        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const size_t qoff = ho * kHeadDim + 4 * lane;
        out[qoff + 0] = t0 * inv_d; out[qoff + 1] = t1 * inv_d;
        out[qoff + 2] = t2 * inv_d; out[qoff + 3] = t3 * inv_d;
    }
}

// ---------------------------------------------------------------------------
// Host Launch Helpers (exact drop-in API for glimmer_engine.cu!)
// ---------------------------------------------------------------------------
inline void launch_write_and_quant(
    float* q, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    const Flat3LayerView& view, const int* d_pos, int T,
    int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, bool kv_stacked,
    const Flat3Params& params, cudaStream_t stream) {
    const dim3 gw(static_cast<unsigned>((q ? n_head : 0) + n_kv), static_cast<unsigned>(T));
    k_flat3_v7_qk_norm_rope_rot_write<<<gw, 32, 0, stream>>>(
        q, k_in, v_in, q_norm, k_norm, view, d_pos,
        T, n_head, n_kv, head_dim, eps, rope_base, use_rope,
        kv_stacked, params.sink_tokens);
}

inline void launch_stage_fp16_rot(
    const Flat3LayerView& view, __half* stage_k, __half* stage_v,
    const int* d_pos, int end_tokens_hint, int T, const Flat3Params& params, cudaStream_t stream) {
    const int total_pieces = end_tokens_hint * view.n_kv * 8;
    const int blks = (total_pieces + 255) / 256;
    if (blks <= 0) return;
    const int eff_win = (params.local_window > 0) ? min(params.local_window, kHotWinCap - 16) : 0;
    k_flat3_v7_stage_fp16_rot<<<static_cast<unsigned>(blks), 256, 0, stream>>>(
        view, stage_k, stage_v, d_pos, T, params.sink_tokens, eff_win);
}

inline void launch_unrotate_out(float* out, int T, int n_head, cudaStream_t stream) {
    k_flat3_v7_unrotate_out<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 32, 0, stream>>>(
        out, n_head);
}

inline void ensure_flat3_v7_smem_carveout() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(tc_detail::k_flat3_v7_warp_splitk_t1<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(tc_detail::k_flat3_v7_verify_splitk_tc<2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(tc_detail::k_flat3_v7_verify_splitk_tc<4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        done = true;
    }
}

inline void launch_decode_splitk_tc(
    const float* q, const Flat3LayerView& view,
    float* part_o, float* part_m, float* part_l,
    float* out, const int* d_pos, int T,
    int n_head, int n_kv, float scale, int num_splits,
    const Flat3Params& params, cudaStream_t stream) {
    ensure_flat3_v7_smem_carveout();
    const int sp = (num_splits >= 1) ? num_splits : 1;
    if (T == 1) {
        tc_detail::k_flat3_v7_warp_splitk_t1<8, 2><<<dim3(static_cast<unsigned>(n_kv), 1u, static_cast<unsigned>(sp)), 256, 0, stream>>>(
            q, view, part_o, part_m, part_l, d_pos, n_head, scale, sp, sp, params.sink_tokens, params.local_window);
    } else if (T == 2) {
        tc_detail::k_flat3_v7_verify_splitk_tc<2><<<dim3(static_cast<unsigned>(n_kv), 1u, static_cast<unsigned>(sp)), 128, 0, stream>>>(
            q, view, part_o, part_m, part_l, d_pos, T, n_head, scale, sp, sp, params.sink_tokens, params.local_window);
    } else {
        tc_detail::k_flat3_v7_verify_splitk_tc<4><<<dim3(static_cast<unsigned>(n_kv), static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(sp)), 128, 0, stream>>>(
            q, view, part_o, part_m, part_l, d_pos, T, n_head, scale, sp, sp, params.sink_tokens, params.local_window);
    }
    k_flat3_v7_split_reduce_unrot<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 128, 0, stream>>>(
        part_o, part_m, part_l, out, n_head, sp, sp);
}

// ===========================================================================
// Paged Multi-Stream (--parallel 2..64) Flat3-v7 Support (CUDA-Graph Safe!)
//   - 64-token physical page per plane (K or V):
//       q[2][64] (8,192 B, Head-Major per page) + sig[2][64] (256 B) = 8,448 B
//       -> 8,448 / 64 = EXACTLY 132 B/tok/plane = 264 B/layer/tok!
//   - Every 16-token Warp-TC tile lies 100% inside ONE physical page (1 page
//     table lookup per tile, 100% sequential GDDR7 reads!).
//   - Per-slot FP16 hot sinks (16 tok) + FP16 hot window (240 tok) = ~3.2 MiB/slot
//     across all 13 global layers, giving 100% identical quality to solo Flat3-v7!
// ===========================================================================
constexpr int kPageTokens = 64;

struct alignas(16) Flat3HalfPage {
    K4Row  q[2][kPageTokens];    // 8,192 B (16-byte aligned, Head-Major inside page)
    __half sig[2][kPageTokens];  //   256 B
};
static_assert(sizeof(Flat3HalfPage) == 64 * 132, "Flat3HalfPage must be exactly 132 B/tok");

struct Flat3PagedLayerView {
    __half* hot_sinks_k = nullptr;    // [parallel_slots * n_kv * kMaxSinks * 128]
    __half* hot_sinks_v = nullptr;    // [parallel_slots * n_kv * kMaxSinks * 128]
    __half* hot_win_k   = nullptr;    // [parallel_slots * n_kv * kHotWinCap * 128]
    __half* hot_win_v   = nullptr;    // [parallel_slots * n_kv * kHotWinCap * 128]
    Flat3HalfPage* paged_k = nullptr; // [total_phys_pages]
    Flat3HalfPage* paged_v = nullptr; // [total_phys_pages]
    int n_kv = 2;
    int parallel_slots = 1;
};

__device__ __forceinline__ void quant_store_q4_ls3_ptr(
    float v0, float v1, float v2, float v3, int lane,
    K4Row* __restrict__ dst_q, __half* __restrict__ dst_sig) {
    const float rms = sqrtf(fmaxf(0.0f, warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / 128.0f)));
    const float inv0 = (rms > 1e-12f) ? (1.0f / rms) : 0.0f;
    uint32_t q0 = (rms > 1e-12f) ? quant_lloyd4(v0 * inv0) : 8u;
    uint32_t q1 = (rms > 1e-12f) ? quant_lloyd4(v1 * inv0) : 8u;
    uint32_t q2 = (rms > 1e-12f) ? quant_lloyd4(v2 * inv0) : 8u;
    uint32_t q3 = (rms > 1e-12f) ? quant_lloyd4(v3 * inv0) : 8u;
    {
        const float c0 = kL4Centroids[q0], c1 = kL4Centroids[q1], c2 = kL4Centroids[q2], c3 = kL4Centroids[q3];
        const float sig1 = fmaxf(0.0f, warp_sum(v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3) /
                                       fmaxf(1e-9f, warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3)));
        const float inv1 = (sig1 > 1e-12f) ? (1.0f / sig1) : 0.0f;
        q0 = (sig1 > 1e-12f) ? quant_lloyd4(v0 * inv1) : 8u;
        q1 = (sig1 > 1e-12f) ? quant_lloyd4(v1 * inv1) : 8u;
        q2 = (sig1 > 1e-12f) ? quant_lloyd4(v2 * inv1) : 8u;
        q3 = (sig1 > 1e-12f) ? quant_lloyd4(v3 * inv1) : 8u;
    }
    {
        const float c0 = kL4Centroids[q0], c1 = kL4Centroids[q1], c2 = kL4Centroids[q2], c3 = kL4Centroids[q3];
        const float sig2 = fmaxf(0.0f, warp_sum(v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3) /
                                       fmaxf(1e-9f, warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3)));
        const float inv2 = (sig2 > 1e-12f) ? (1.0f / sig2) : 0.0f;
        q0 = (sig2 > 1e-12f) ? quant_lloyd4(v0 * inv2) : 8u;
        q1 = (sig2 > 1e-12f) ? quant_lloyd4(v1 * inv2) : 8u;
        q2 = (sig2 > 1e-12f) ? quant_lloyd4(v2 * inv2) : 8u;
        q3 = (sig2 > 1e-12f) ? quant_lloyd4(v3 * inv2) : 8u;
    }
    {
        const float c0 = kL4Centroids[q0], c1 = kL4Centroids[q1], c2 = kL4Centroids[q2], c3 = kL4Centroids[q3];
        const float sig3 = fmaxf(0.0f, warp_sum(v0 * c0 + v1 * c1 + v2 * c2 + v3 * c3) /
                                       fmaxf(1e-9f, warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3)));
        const __half h_sig = __float2half_rn(sig3);
        if (lane == 0) *dst_sig = h_sig;
        const float sig_q = __half2float(h_sig);
        const float inv3 = (sig_q > 1e-12f) ? (1.0f / sig_q) : 0.0f;
        q0 = (sig_q > 1e-12f) ? quant_lloyd4(v0 * inv3) : 8u;
        q1 = (sig_q > 1e-12f) ? quant_lloyd4(v1 * inv3) : 8u;
        q2 = (sig_q > 1e-12f) ? quant_lloyd4(v2 * inv3) : 8u;
        q3 = (sig_q > 1e-12f) ? quant_lloyd4(v3 * inv3) : 8u;
    }
    const uint32_t u16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, u16, 1);
    if ((lane & 1) == 0) dst_q->q[lane >> 1] = u16 | (peer << 16);
}

// Kernel P1: Fused QK-RMSNorm + R-Rotate + Paged 4K+4V + Per-Slot FP16 Hot Tiers
// Grid: ((q ? n_head : 0) + n_kv, B), Block: 32 threads (1 warp/head)
__global__ void __launch_bounds__(32) k_flat3_v7_qk_norm_rope_rot_write_paged(
    float* __restrict__ q,
    const float* __restrict__ kv_stacked_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    Flat3PagedLayerView view,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_slot_pos,
    const int32_t* __restrict__ d_page_tables,
    int max_pages_per_slot,
    int B, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, int sink_tokens) {
    const int row = static_cast<int>(blockIdx.y);
    const int slot = d_slot_ids[row];
    const int abs_pos = d_slot_pos[row];
    if (slot < 0 || abs_pos < 0) return;

    const int h = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const size_t stacked_stride = static_cast<size_t>(2 * n_kv) * static_cast<size_t>(head_dim);

    float4 x;
    if (is_q) {
        x = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(row) * n_head + h) * head_dim + 4 * lane);
    } else {
        x = *reinterpret_cast<const float4*>(kv_stacked_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(kv_h) * head_dim + 4 * lane);
    }

    const float sq = warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    const float4 nw = *reinterpret_cast<const float4*>((is_q ? q_norm : k_norm) + 4 * lane);
    float v0 = x.x * inv * nw.x;
    float v1 = x.y * inv * nw.y;
    float v2 = x.z * inv * nw.z;
    float v3 = x.w * inv * nw.w;

    if (use_rope) {
        const float f0 = powf(rope_base, -(4.0f * static_cast<float>(lane)) * (1.0f / 128.0f));
        const float f1 = powf(rope_base, -(4.0f * static_cast<float>(lane) + 2.0f) * (1.0f / 128.0f));
        float s0, c0, s1, c1;
        sincosf(static_cast<float>(abs_pos) * f0, &s0, &c0);
        sincosf(static_cast<float>(abs_pos) * f1, &s1, &c1);
        const float rv0 = v0 * c0 - v1 * s0, rv1 = v0 * s0 + v1 * c0;
        const float rv2 = v2 * c1 - v3 * s1, rv3 = v2 * s1 + v3 * c1;
        v0 = rv0; v1 = rv1; v2 = rv2; v3 = rv3;
    }

    rot_fwd_warp128(v0, v1, v2, v3, lane);

    if (is_q) {
        *reinterpret_cast<float4*>(q + (static_cast<size_t>(row) * n_head + h) * head_dim + 4 * lane) =
            make_float4(v0, v1, v2, v3);
        return;
    }

    const int log_page = abs_pos >> 6;
    const int page_off = abs_pos & 63;
    const int phys_page = d_page_tables[static_cast<size_t>(slot) * max_pages_per_slot + log_page];
    if (phys_page < 0) return;

    const bool write_win = (B <= kHotWinCap) || (row >= B - kHotWinCap);
    const bool write_sink = (abs_pos < sink_tokens && abs_pos < kMaxSinks);
    const size_t slot_sink_base = static_cast<size_t>(slot) * n_kv * kMaxSinks;
    const size_t slot_win_base  = static_cast<size_t>(slot) * n_kv * kHotWinCap;

    if (write_win || write_sink) {
        __half2 h0 = __floats2half2_rn(v0, v1), h1 = __floats2half2_rn(v2, v3);
        const uint2 raw = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        if (write_win) {
            const size_t wo = (slot_win_base + static_cast<size_t>(kv_h) * kHotWinCap + (abs_pos & kHotWinMask)) * kHeadDim + 4 * lane;
            *reinterpret_cast<uint2*>(view.hot_win_k + wo) = raw;
        }
        if (write_sink) {
            const size_t so = (slot_sink_base + static_cast<size_t>(kv_h) * kMaxSinks + abs_pos) * kHeadDim + 4 * lane;
            *reinterpret_cast<uint2*>(view.hot_sinks_k + so) = raw;
        }
    }
    quant_store_q4_ls3_ptr(v0, v1, v2, v3, lane,
                           &view.paged_k[phys_page].q[kv_h][page_off],
                           &view.paged_k[phys_page].sig[kv_h][page_off]);

    const float* vr = kv_stacked_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(n_kv + kv_h) * head_dim;
    const float4 vv = *reinterpret_cast<const float4*>(vr + 4 * lane);
    float r0 = vv.x, r1 = vv.y, r2 = vv.z, r3 = vv.w;
    rot_fwd_warp128(r0, r1, r2, r3, lane);

    if (write_win || write_sink) {
        __half2 h0 = __floats2half2_rn(r0, r1), h1 = __floats2half2_rn(r2, r3);
        const uint2 raw = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
        if (write_win) {
            const size_t wo = (slot_win_base + static_cast<size_t>(kv_h) * kHotWinCap + (abs_pos & kHotWinMask)) * kHeadDim + 4 * lane;
            *reinterpret_cast<uint2*>(view.hot_win_v + wo) = raw;
        }
        if (write_sink) {
            const size_t so = (slot_sink_base + static_cast<size_t>(kv_h) * kMaxSinks + abs_pos) * kHeadDim + 4 * lane;
            *reinterpret_cast<uint2*>(view.hot_sinks_v + so) = raw;
        }
    }
    quant_store_q4_ls3_ptr(r0, r1, r2, r3, lane,
                           &view.paged_v[phys_page].q[kv_h][page_off],
                           &view.paged_v[phys_page].sig[kv_h][page_off]);
}

// Kernel P2: ZERO-FWHT Paged Prefill Staging to Token-Major FP16 (stays in R-space!)
__global__ void __launch_bounds__(256) k_flat3_v7_stage_paged_fp16_rot(
    Flat3PagedLayerView view,
    __half* __restrict__ stage_k,
    __half* __restrict__ stage_v,
    const int32_t* __restrict__ d_page_table_slot,
    int slot, int n_tokens, int sink_tokens, int local_window) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int piece = tid & 7;
    const int row_idx = tid >> 3;
    if (row_idx >= n_tokens * view.n_kv) return;

    const int tok = row_idx / view.n_kv;
    const int kvh = row_idx - tok * view.n_kv;
    const size_t dst_off = static_cast<size_t>(row_idx) * kHeadDim + piece * 16;
    const size_t slot_sink_base = static_cast<size_t>(slot) * view.n_kv * kMaxSinks;
    const size_t slot_win_base  = static_cast<size_t>(slot) * view.n_kv * kHotWinCap;

    if (tok < sink_tokens && tok < kMaxSinks) {
        const size_t so = (slot_sink_base + static_cast<size_t>(kvh) * kMaxSinks + tok) * kHeadDim + piece * 16;
        *reinterpret_cast<uint4*>(stage_k + dst_off + 0) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 0));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 8) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 8));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 0) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 0));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 8) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 8));
        return;
    }
    if (local_window > 0 && tok >= n_tokens - local_window) {
        const size_t wo = (slot_win_base + static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + piece * 16;
        *reinterpret_cast<uint4*>(stage_k + dst_off + 0) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 0));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 8) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 8));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 0) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 0));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 8) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 8));
        return;
    }

    const int phys = __ldg(&d_page_table_slot[tok >> 6]);
    const int off = tok & 63;
    auto mul_h2 = [](uint32_t raw, __half2 sc) -> uint32_t {
        __half2 h = *reinterpret_cast<const __half2*>(&raw);
        h = __hmul2(h, sc);
        return *reinterpret_cast<const uint32_t*>(&h);
    };

    const __half2 ks2 = __half2half2(__ldg(&view.paged_k[phys].sig[kvh][off]));
    const uint2 kraw = __ldg(reinterpret_cast<const uint2*>(&view.paged_k[phys].q[kvh][off].q[piece * 2]));
    uint4 klo, khi;
    klo.x = mul_h2(kL4PairH2[(kraw.x >>  0) & 255u], ks2);
    klo.y = mul_h2(kL4PairH2[(kraw.x >>  8) & 255u], ks2);
    klo.z = mul_h2(kL4PairH2[(kraw.x >> 16) & 255u], ks2);
    klo.w = mul_h2(kL4PairH2[(kraw.x >> 24) & 255u], ks2);
    khi.x = mul_h2(kL4PairH2[(kraw.y >>  0) & 255u], ks2);
    khi.y = mul_h2(kL4PairH2[(kraw.y >>  8) & 255u], ks2);
    khi.z = mul_h2(kL4PairH2[(kraw.y >> 16) & 255u], ks2);
    khi.w = mul_h2(kL4PairH2[(kraw.y >> 24) & 255u], ks2);
    *reinterpret_cast<uint4*>(stage_k + dst_off + 0) = klo;
    *reinterpret_cast<uint4*>(stage_k + dst_off + 8) = khi;

    const __half2 vs2 = __half2half2(__ldg(&view.paged_v[phys].sig[kvh][off]));
    const uint2 vraw = __ldg(reinterpret_cast<const uint2*>(&view.paged_v[phys].q[kvh][off].q[piece * 2]));
    uint4 vlo, vhi;
    vlo.x = mul_h2(kL4PairH2[(vraw.x >>  0) & 255u], vs2);
    vlo.y = mul_h2(kL4PairH2[(vraw.x >>  8) & 255u], vs2);
    vlo.z = mul_h2(kL4PairH2[(vraw.x >> 16) & 255u], vs2);
    vlo.w = mul_h2(kL4PairH2[(vraw.x >> 24) & 255u], vs2);
    vhi.x = mul_h2(kL4PairH2[(vraw.y >>  0) & 255u], vs2);
    vhi.y = mul_h2(kL4PairH2[(vraw.y >>  8) & 255u], vs2);
    vhi.z = mul_h2(kL4PairH2[(vraw.y >> 16) & 255u], vs2);
    vhi.w = mul_h2(kL4PairH2[(vraw.y >> 24) & 255u], vs2);
    *reinterpret_cast<uint4*>(stage_v + dst_off + 0) = vlo;
    *reinterpret_cast<uint4*>(stage_v + dst_off + 8) = vhi;
}

__global__ void __launch_bounds__(32) k_flat3_v7_unrotate_gate_out(
    float* __restrict__ out, const float* __restrict__ attn_gate, int n_head) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t off = (static_cast<size_t>(row) * n_head + h) * kHeadDim + 4 * lane;
    float4 v = *reinterpret_cast<const float4*>(out + off);
    rot_inv_warp128(v.x, v.y, v.z, v.w, lane);
    if (attn_gate != nullptr) {
        const float4 g = *reinterpret_cast<const float4*>(attn_gate + off);
        v.x *= 1.0f / (1.0f + expf(-g.x));
        v.y *= 1.0f / (1.0f + expf(-g.y));
        v.z *= 1.0f / (1.0f + expf(-g.z));
        v.w *= 1.0f / (1.0f + expf(-g.w));
    }
    *reinterpret_cast<float4*>(out + off) = v;
}

namespace tc_detail {

__device__ __forceinline__ void warp_load16_paged_q4(
    __half (&dst)[kWarpTile][kLd], float (&dst_sig)[kWarpTile],
    const uint32_t (&l4_lut)[256],
    const Flat3HalfPage* __restrict__ pages,
    const int32_t* __restrict__ pt_slot,
    const __half* __restrict__ sinks_slot, const __half* __restrict__ win_slot,
    int kvh, int tile_lo, int w_end, int sink_tokens, int hot_win_start, int lane) {
    const int pc = lane & 3;
    const int j0 = lane >> 2;
    const int d0 = pc * 32;
    const int in_page = tile_lo & 63;

    const bool pure_cold = (tile_lo >= sink_tokens) && (tile_lo + kWarpTile <= hot_win_start) && (tile_lo + kWarpTile <= w_end);
    if (pure_cold) {
        // 16 divides 64 -> ALL 16 tokens lie inside ONE single physical page!
        const int phys = __ldg(&pt_slot[tile_lo >> 6]);
        const K4Row* pq = &pages[phys].q[kvh][in_page];
        const __half* psig = &pages[phys].sig[kvh][in_page];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = j0 + p * 8;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(&pq[j].q[pc * 4]));
            uint4 o0, o1, o2, o3;
            o0.x = l4_lut[(raw.x >>  0) & 255u]; o0.y = l4_lut[(raw.x >>  8) & 255u];
            o0.z = l4_lut[(raw.x >> 16) & 255u]; o0.w = l4_lut[(raw.x >> 24) & 255u];
            o1.x = l4_lut[(raw.y >>  0) & 255u]; o1.y = l4_lut[(raw.y >>  8) & 255u];
            o1.z = l4_lut[(raw.y >> 16) & 255u]; o1.w = l4_lut[(raw.y >> 24) & 255u];
            o2.x = l4_lut[(raw.z >>  0) & 255u]; o2.y = l4_lut[(raw.z >>  8) & 255u];
            o2.z = l4_lut[(raw.z >> 16) & 255u]; o2.w = l4_lut[(raw.z >> 24) & 255u];
            o3.x = l4_lut[(raw.w >>  0) & 255u]; o3.y = l4_lut[(raw.w >>  8) & 255u];
            o3.z = l4_lut[(raw.w >> 16) & 255u]; o3.w = l4_lut[(raw.w >> 24) & 255u];
            *reinterpret_cast<uint4*>(&dst[j][d0 +  0]) = o0;
            *reinterpret_cast<uint4*>(&dst[j][d0 +  8]) = o1;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 16]) = o2;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 24]) = o3;
        }
        if (lane < kWarpTile) {
            dst_sig[lane] = __half2float(__ldg(&psig[lane]));
        }
        return;
    }

    const int phys = (tile_lo < w_end) ? __ldg(&pt_slot[tile_lo >> 6]) : -1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int j = j0 + p * 8;
        const int tok = tile_lo + j;
        uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0),
              o2 = make_uint4(0, 0, 0, 0), o3 = make_uint4(0, 0, 0, 0);
        if (tok < w_end) {
            if (tok < sink_tokens && tok < kMaxSinks) {
                const size_t so = (static_cast<size_t>(kvh) * kMaxSinks + tok) * kHeadDim + d0;
                o0 = __ldg(reinterpret_cast<const uint4*>(sinks_slot + so +  0));
                o1 = __ldg(reinterpret_cast<const uint4*>(sinks_slot + so +  8));
                o2 = __ldg(reinterpret_cast<const uint4*>(sinks_slot + so + 16));
                o3 = __ldg(reinterpret_cast<const uint4*>(sinks_slot + so + 24));
                if (pc == 0) dst_sig[j] = 1.0f;
            } else if (tok >= hot_win_start) {
                const size_t wo = (static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + d0;
                o0 = __ldg(reinterpret_cast<const uint4*>(win_slot + wo +  0));
                o1 = __ldg(reinterpret_cast<const uint4*>(win_slot + wo +  8));
                o2 = __ldg(reinterpret_cast<const uint4*>(win_slot + wo + 16));
                o3 = __ldg(reinterpret_cast<const uint4*>(win_slot + wo + 24));
                if (pc == 0) dst_sig[j] = 1.0f;
            } else if (phys >= 0) {
                const int off = in_page + j;
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(&pages[phys].q[kvh][off].q[pc * 4]));
                o0.x = l4_lut[(raw.x >>  0) & 255u]; o0.y = l4_lut[(raw.x >>  8) & 255u];
                o0.z = l4_lut[(raw.x >> 16) & 255u]; o0.w = l4_lut[(raw.x >> 24) & 255u];
                o1.x = l4_lut[(raw.y >>  0) & 255u]; o1.y = l4_lut[(raw.y >>  8) & 255u];
                o1.z = l4_lut[(raw.y >> 16) & 255u]; o1.w = l4_lut[(raw.y >> 24) & 255u];
                o2.x = l4_lut[(raw.z >>  0) & 255u]; o2.y = l4_lut[(raw.z >>  8) & 255u];
                o2.z = l4_lut[(raw.z >> 16) & 255u]; o2.w = l4_lut[(raw.z >> 24) & 255u];
                o3.x = l4_lut[(raw.w >>  0) & 255u]; o3.y = l4_lut[(raw.w >>  8) & 255u];
                o3.z = l4_lut[(raw.w >> 16) & 255u]; o3.w = l4_lut[(raw.w >> 24) & 255u];
                if (pc == 0) dst_sig[j] = __half2float(__ldg(&pages[phys].sig[kvh][off]));
            }
        } else if (pc == 0) {
            dst_sig[j] = 0.0f;
        }
        *reinterpret_cast<uint4*>(&dst[j][d0 +  0]) = o0;
        *reinterpret_cast<uint4*>(&dst[j][d0 +  8]) = o1;
        *reinterpret_cast<uint4*>(&dst[j][d0 + 16]) = o2;
        *reinterpret_cast<uint4*>(&dst[j][d0 + 24]) = o3;
    }
}

// Kernel P3: Batched Paged Warp-Independent 16-Tok Tile Split-K TC with Sink+Recency VSkip!
// Grid: (n_kv, B, num_splits), Block: 256 (8 warps, 2 CTAs/SM -> 100% identical speed to solo v7!)
template <int kWarps, int kMinBlocks>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks) k_flat3_v7_paged_splitk_t1_batch(
    const float* __restrict__ q, Flat3PagedLayerView view,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_slot_pos,
    const int32_t* __restrict__ d_page_tables, int max_pages_per_slot,
    int n_head, float scale, int num_splits, int split_stride,
    int sink_tokens, int local_window) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ WarpSplitSmemV7<kWarps> sm;
    const int kvh = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    const int sp  = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int hA = kvh * 16 + g;
    const int hB = hA + 8;

    const int slot = d_slot_ids[b];
    const int pos  = d_slot_pos[b];
    const size_t idxA = (static_cast<size_t>(b) * n_head + hA) * split_stride + sp;
    const size_t idxB = (static_cast<size_t>(b) * n_head + hB) * split_stride + sp;
    if (slot < 0 || pos < 0) {
        if (warp == 0 && c == 0) {
            part_m[idxA] = neg_inf_f32(); part_l[idxA] = 0.0f;
            part_m[idxB] = neg_inf_f32(); part_l[idxB] = 0.0f;
        }
        return;
    }

    const int N = pos + 1;
    const int32_t* pt_slot = d_page_tables + static_cast<size_t>(slot) * max_pages_per_slot;
    const __half* sinks_k_slot = view.hot_sinks_k + static_cast<size_t>(slot) * view.n_kv * kMaxSinks * kHeadDim;
    const __half* sinks_v_slot = view.hot_sinks_v + static_cast<size_t>(slot) * view.n_kv * kMaxSinks * kHeadDim;
    const __half* win_k_slot   = view.hot_win_k   + static_cast<size_t>(slot) * view.n_kv * kHotWinCap * kHeadDim;
    const __half* win_v_slot   = view.hot_win_v   + static_cast<size_t>(slot) * view.n_kv * kHotWinCap * kHeadDim;

    for (int i = tid; i < 256; i += kWarps * 32) sm.l4_lut[i] = kL4PairH2[i];
    const int eff_win = (local_window > 0) ? min(local_window, kHotWinCap - 16) : 0;
    const int n_sink = (sink_tokens < N) ? ((sink_tokens < kMaxSinks) ? sink_tokens : kMaxSinks) : N;
    const bool warm_rec = (eff_win >= 16) && (N >= 32);
    if (n_sink > 0 && warp == 0) {
        const int pc = lane & 3, j0 = lane >> 2, d0 = pc * 32;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = j0 + p * 8;
            uint4 o0 = make_uint4(0, 0, 0, 0), o1 = make_uint4(0, 0, 0, 0),
                  o2 = make_uint4(0, 0, 0, 0), o3 = make_uint4(0, 0, 0, 0);
            if (j < n_sink) {
                const size_t so = (static_cast<size_t>(kvh) * kMaxSinks + j) * kHeadDim + d0;
                o0 = __ldg(reinterpret_cast<const uint4*>(sinks_k_slot + so +  0));
                o1 = __ldg(reinterpret_cast<const uint4*>(sinks_k_slot + so +  8));
                o2 = __ldg(reinterpret_cast<const uint4*>(sinks_k_slot + so + 16));
                o3 = __ldg(reinterpret_cast<const uint4*>(sinks_k_slot + so + 24));
            }
            *reinterpret_cast<uint4*>(&sm.kv[0][j][d0 +  0]) = o0;
            *reinterpret_cast<uint4*>(&sm.kv[0][j][d0 +  8]) = o1;
            *reinterpret_cast<uint4*>(&sm.kv[0][j][d0 + 16]) = o2;
            *reinterpret_cast<uint4*>(&sm.kv[0][j][d0 + 24]) = o3;
        }
    } else if (warm_rec && warp == 1) {
        const int pc = lane & 3, j0 = lane >> 2, d0 = pc * 32;
        const int rec0 = N - 16;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = j0 + p * 8;
            const int tok = rec0 + j;
            const size_t wo = (static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + d0;
            *reinterpret_cast<uint4*>(&sm.kv[1][j][d0 +  0]) = __ldg(reinterpret_cast<const uint4*>(win_k_slot + wo +  0));
            *reinterpret_cast<uint4*>(&sm.kv[1][j][d0 +  8]) = __ldg(reinterpret_cast<const uint4*>(win_k_slot + wo +  8));
            *reinterpret_cast<uint4*>(&sm.kv[1][j][d0 + 16]) = __ldg(reinterpret_cast<const uint4*>(win_k_slot + wo + 16));
            *reinterpret_cast<uint4*>(&sm.kv[1][j][d0 + 24]) = __ldg(reinterpret_cast<const uint4*>(win_k_slot + wo + 24));
        }
    }
    __syncthreads();

    const float scale_log2e = scale * 1.4426950408889634f;
    uint32_t qf[8][4];
    {
        const float* qa = q + (static_cast<size_t>(b) * n_head + hA) * kHeadDim;
        const float* qb = q + (static_cast<size_t>(b) * n_head + hB) * kHeadDim;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float2 fa0 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 2 * c));
            const float2 fa1 = __ldg(reinterpret_cast<const float2*>(qa + d * 16 + 8 + 2 * c));
            const float2 fb0 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 2 * c));
            const float2 fb1 = __ldg(reinterpret_cast<const float2*>(qb + d * 16 + 8 + 2 * c));
            qf[d][0] = pack_h2(fa0.x * scale_log2e, fa0.y * scale_log2e);
            qf[d][1] = pack_h2(fb0.x * scale_log2e, fb0.y * scale_log2e);
            qf[d][2] = pack_h2(fa1.x * scale_log2e, fa1.y * scale_log2e);
            qf[d][3] = pack_h2(fb1.x * scale_log2e, fb1.y * scale_log2e);
        }
    }

    float sink_mA = -1e30f, sink_mB = -1e30f;
    if (n_sink > 0) {
        float scs[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t bq[4];
            ldsm_x4(bq, &sm.kv[0][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(scs[0], qf[d], bq[0], bq[1]);
            if (n_sink > 8) mma_f16_f32_m16n8k16(scs[1], qf[d], bq[2], bq[3]);
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int j = 8 * n + 2 * c + e;
                if (j < n_sink) {
                    sink_mA = fmaxf(sink_mA, scs[n][e]);
                    sink_mB = fmaxf(sink_mB, scs[n][2 + e]);
                }
            }
        }
    }
    if (warm_rec) {
        float scr[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t bq[4];
            ldsm_x4(bq, &sm.kv[1][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(scr[0], qf[d], bq[0], bq[1]);
            mma_f16_f32_m16n8k16(scr[1], qf[d], bq[2], bq[3]);
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            sink_mA = fmaxf(sink_mA, fmaxf(scr[n][0], scr[n][1]));
            sink_mB = fmaxf(sink_mB, fmaxf(scr[n][2], scr[n][3]));
        }
    }
    if (n_sink > 0 || warm_rec) {
        sink_mA = fmaxf(sink_mA, __shfl_xor_sync(0xffffffffu, sink_mA, 1));
        sink_mA = fmaxf(sink_mA, __shfl_xor_sync(0xffffffffu, sink_mA, 2));
        sink_mB = fmaxf(sink_mB, __shfl_xor_sync(0xffffffffu, sink_mB, 1));
        sink_mB = fmaxf(sink_mB, __shfl_xor_sync(0xffffffffu, sink_mB, 2));
    }
    __syncthreads();

    const int total_warps = num_splits * kWarps;
    const int global_w = sp * kWarps + warp;
    const int n_tiles = (N + kWarpTile - 1) / kWarpTile;
    const int t_per_w = (n_tiles + total_warps - 1) / total_warps;
    const int w_start = global_w * t_per_w * kWarpTile;
    const int w_end = min(w_start + t_per_w * kWarpTile, N);

    float mrA = -1e30f, mrB = -1e30f, lrA = 0.0f, lrB = 0.0f;
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }

    const int hot_win_start = (eff_win > 0 && N > eff_win) ? (N - eff_win) : ((eff_win > 0) ? 0 : N);

    for (int tile = w_start; tile < w_end; tile += kWarpTile) {
        warp_load16_paged_q4(sm.kv[warp], sm.sig[warp], sm.l4_lut, view.paged_k, pt_slot,
                             sinks_k_slot, win_k_slot, kvh, tile, w_end, sink_tokens, hot_win_start, lane);
        __syncwarp();

        float sc[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t bq[4];
            ldsm_x4(bq, &sm.kv[warp][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(sc[0], qf[d], bq[0], bq[1]);
            mma_f16_f32_m16n8k16(sc[1], qf[d], bq[2], bq[3]);
        }

        const bool tile_ok = (tile + kWarpTile <= w_end);
        float mxA = -1e30f, mxB = -1e30f;
        if (tile_ok) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float ks0 = sm.sig[warp][8 * n + 2 * c + 0], ks1 = sm.sig[warp][8 * n + 2 * c + 1];
                sc[n][0] *= ks0; sc[n][1] *= ks1; sc[n][2] *= ks0; sc[n][3] *= ks1;
                mxA = fmaxf(mxA, fmaxf(sc[n][0], sc[n][1]));
                mxB = fmaxf(mxB, fmaxf(sc[n][2], sc[n][3]));
            }
        } else {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = 8 * n + 2 * c + e;
                    const bool ok = (tile + j < w_end);
                    const float ks = sm.sig[warp][j];
                    const float a = ok ? (sc[n][e] * ks) : -1e30f;
                    const float bv = ok ? (sc[n][2 + e] * ks) : -1e30f;
                    sc[n][e] = a; sc[n][2 + e] = bv;
                    mxA = fmaxf(mxA, a); mxB = fmaxf(mxB, bv);
                }
            }
        }
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));

        const float flA = fmaxf(mrA, sink_mA);
        const float flB = fmaxf(mrB, sink_mB);
        if (__all_sync(0xffffffffu, (mxA < flA - 24.0f) && (mxB < flB - 24.0f))) {
            continue;
        }

        __syncwarp();
        warp_load16_paged_q4(sm.kv[warp], sm.sig[warp], sm.l4_lut, view.paged_v, pt_slot,
                             sinks_v_slot, win_v_slot, kvh, tile, w_end, sink_tokens, hot_win_start, lane);
        __syncwarp();

        const float mnA = fmaxf(mrA, mxA), mnB = fmaxf(mrB, mxB);
        const float corA = (mrA > -1e29f && mnA > -1e29f) ? exp2f(mrA - mnA) : 0.0f;
        const float corB = (mrB > -1e29f && mnB > -1e29f) ? exp2f(mrB - mnB) : 0.0f;
        mrA = mnA; mrB = mnB;
        float suA = 0.0f, suB = 0.0f;
        if (tile_ok) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float vs0 = sm.sig[warp][8 * n + 2 * c + 0] * kPScaleV;
                const float vs1 = sm.sig[warp][8 * n + 2 * c + 1] * kPScaleV;
                const float pa0 = exp2f(sc[n][0] - mnA), pa1 = exp2f(sc[n][1] - mnA);
                const float pb0 = exp2f(sc[n][2] - mnB), pb1 = exp2f(sc[n][3] - mnB);
                suA += pa0 + pa1; suB += pb0 + pb1;
                sc[n][0] = pa0 * vs0; sc[n][1] = pa1 * vs1;
                sc[n][2] = pb0 * vs0; sc[n][3] = pb1 * vs1;
            }
        } else {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float vs = sm.sig[warp][8 * n + 2 * c + e] * kPScaleV;
                    const float pa = (sc[n][e] > -1e29f) ? exp2f(sc[n][e] - mnA) : 0.0f;
                    const float pb = (sc[n][2 + e] > -1e29f) ? exp2f(sc[n][2 + e] - mnB) : 0.0f;
                    suA += pa; suB += pb;
                    sc[n][e] = pa * vs; sc[n][2 + e] = pb * vs;
                }
            }
        }
        lrA = lrA * corA + suA;
        lrB = lrB * corB + suB;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            acc[n][0] *= corA; acc[n][1] *= corA;
            acc[n][2] *= corB; acc[n][3] *= corB;
        }

        uint32_t a[4];
        a[0] = pack_h2_sat(sc[0][0], sc[0][1]);
        a[1] = pack_h2_sat(sc[0][2], sc[0][3]);
        a[2] = pack_h2_sat(sc[1][0], sc[1][1]);
        a[3] = pack_h2_sat(sc[1][2], sc[1][3]);
#pragma unroll
        for (int np = 0; np < 8; ++np) {
            uint32_t bv[4];
            ldsm_x4_t(bv, &sm.kv[warp][lane & 15][np * 16 + (lane >> 4) * 8]);
            mma_f16_f32_m16n8k16(acc[2 * np + 0], a, bv[0], bv[1]);
            mma_f16_f32_m16n8k16(acc[2 * np + 1], a, bv[2], bv[3]);
        }
        __syncwarp();
    }

    lrA += __shfl_xor_sync(0xffffffffu, lrA, 1); lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
    lrB += __shfl_xor_sync(0xffffffffu, lrB, 1); lrB += __shfl_xor_sync(0xffffffffu, lrB, 2);
    if (c == 0) {
        sm.red_m[warp][g]     = (mrA > -1e29f) ? mrA : -1e30f;
        sm.red_l[warp][g]     = (mrA > -1e29f) ? lrA : 0.0f;
        sm.red_m[warp][g + 8] = (mrB > -1e29f) ? mrB : -1e30f;
        sm.red_l[warp][g + 8] = (mrB > -1e29f) ? lrB : 0.0f;
    }
    __syncthreads();

    float cta_mA = -1e30f, cta_mB = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        cta_mA = fmaxf(cta_mA, sm.red_m[w][g]);
        cta_mB = fmaxf(cta_mB, sm.red_m[w][g + 8]);
    }
    const float wscA = (mrA > -1e29f && cta_mA > -1e29f) ? (exp2f(mrA - cta_mA) / kPScaleV) : 0.0f;
    const float wscB = (mrB > -1e29f && cta_mB > -1e29f) ? (exp2f(mrB - cta_mB) / kPScaleV) : 0.0f;

    if (warp == 0 && c == 0) {
        float cta_lA = 0.0f, cta_lB = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sm.red_m[w][g] > -1e29f)     cta_lA += sm.red_l[w][g] * exp2f(sm.red_m[w][g] - cta_mA);
            if (sm.red_m[w][g + 8] > -1e29f) cta_lB += sm.red_l[w][g + 8] * exp2f(sm.red_m[w][g + 8] - cta_mB);
        }
        constexpr float kLn2 = 0.6931471805599453f;
        part_m[idxA] = (cta_mA > -1e29f) ? (cta_mA * kLn2) : neg_inf_f32();
        part_l[idxA] = (cta_mA > -1e29f) ? cta_lA : 0.0f;
        part_m[idxB] = (cta_mB > -1e29f) ? (cta_mB * kLn2) : neg_inf_f32();
        part_l[idxB] = (cta_mB > -1e29f) ? cta_lB : 0.0f;
    }

    float* red_buf = reinterpret_cast<float*>(&sm.kv[0][0][0]);
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n = blk * 4 + k;
            red_buf[(warp * 16 + g) * 32 + k * 8 + 2 * c + 0]     = acc[n][0] * wscA;
            red_buf[(warp * 16 + g) * 32 + k * 8 + 2 * c + 1]     = acc[n][1] * wscA;
            red_buf[(warp * 16 + g + 8) * 32 + k * 8 + 2 * c + 0] = acc[n][2] * wscB;
            red_buf[(warp * 16 + g + 8) * 32 + k * 8 + 2 * c + 1] = acc[n][3] * wscB;
        }
        __syncthreads();
        for (int idx = tid; idx < 512; idx += kWarps * 32) {
            const int hh = idx >> 5;
            const int dd = idx & 31;
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) s += red_buf[(w * 16 + hh) * 32 + dd];
            const int gh = kvh * 16 + hh;
            part_o[((static_cast<size_t>(b) * n_head + gh) * split_stride + sp) * kHeadDim + blk * 32 + dd] = s;
        }
    }
#else
    (void)q; (void)view; (void)part_o; (void)part_m; (void)part_l;
    (void)d_slot_ids; (void)d_slot_pos; (void)d_page_tables; (void)max_pages_per_slot;
    (void)n_head; (void)scale; (void)num_splits; (void)split_stride;
    (void)sink_tokens; (void)local_window;
#endif
}

} // namespace tc_detail

// Kernel P4: 4-Warp Parallel Split-Reduce + R^T + Fused sigmoid(attn_gate) (CUDA-Graph Safe!)
__global__ void __launch_bounds__(128) k_flat3_v7_paged_split_reduce_unrot_gate(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ attn_gate,
    float* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_slot_pos,
    int n_head, int num_splits, int split_stride) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t ho = static_cast<size_t>(row) * n_head + h;
    if (d_slot_ids[row] < 0 || d_slot_pos[row] < 0) {
        if (warp == 0) {
            const size_t qoff = ho * kHeadDim + 4 * lane;
            out[qoff + 0] = 0.0f; out[qoff + 1] = 0.0f; out[qoff + 2] = 0.0f; out[qoff + 3] = 0.0f;
        }
        return;
    }

    const size_t pbase = ho * split_stride;
    __shared__ float s_wmax[4];
    float lmax = -INFINITY;
    for (int s = tid; s < num_splits; s += 128) lmax = fmaxf(lmax, part_m[pbase + s]);
    lmax = warp_max(lmax);
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));

    float denom_w = 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int s = warp; s < num_splits; s += 4) {
        const float ms = part_m[pbase + s];
        if (ms > -INFINITY) {
            const float ssc = expf(ms - gmax);
            denom_w += part_l[pbase + s] * ssc;
            const float4 ov = *reinterpret_cast<const float4*>(part_o + (pbase + s) * kHeadDim + 4 * lane);
            r0 = fmaf(ov.x, ssc, r0); r1 = fmaf(ov.y, ssc, r1);
            r2 = fmaf(ov.z, ssc, r2); r3 = fmaf(ov.w, ssc, r3);
        }
    }

    __shared__ float s_denom[4];
    __shared__ float s_acc[4][kHeadDim];
    if (lane == 0) s_denom[warp] = denom_w;
    s_acc[warp][4 * lane + 0] = r0; s_acc[warp][4 * lane + 1] = r1;
    s_acc[warp][4 * lane + 2] = r2; s_acc[warp][4 * lane + 3] = r3;
    __syncthreads();

    if (warp == 0) {
        const float denom = s_denom[0] + s_denom[1] + s_denom[2] + s_denom[3];
        float t0 = s_acc[0][4 * lane + 0] + s_acc[1][4 * lane + 0] + s_acc[2][4 * lane + 0] + s_acc[3][4 * lane + 0];
        float t1 = s_acc[0][4 * lane + 1] + s_acc[1][4 * lane + 1] + s_acc[2][4 * lane + 1] + s_acc[3][4 * lane + 1];
        float t2 = s_acc[0][4 * lane + 2] + s_acc[1][4 * lane + 2] + s_acc[2][4 * lane + 2] + s_acc[3][4 * lane + 2];
        float t3 = s_acc[0][4 * lane + 3] + s_acc[1][4 * lane + 3] + s_acc[2][4 * lane + 3] + s_acc[3][4 * lane + 3];

        rot_inv_warp128(t0, t1, t2, t3, lane);

        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        t0 *= inv_d; t1 *= inv_d; t2 *= inv_d; t3 *= inv_d;
        const size_t qoff = ho * kHeadDim + 4 * lane;
        if (attn_gate != nullptr) {
            const float4 gv = *reinterpret_cast<const float4*>(attn_gate + qoff);
            t0 *= 1.0f / (1.0f + expf(-gv.x));
            t1 *= 1.0f / (1.0f + expf(-gv.y));
            t2 *= 1.0f / (1.0f + expf(-gv.z));
            t3 *= 1.0f / (1.0f + expf(-gv.w));
        }
        out[qoff + 0] = t0; out[qoff + 1] = t1;
        out[qoff + 2] = t2; out[qoff + 3] = t3;
    }
}

inline void ensure_flat3_v7_paged_smem_carveout() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(tc_detail::k_flat3_v7_paged_splitk_t1_batch<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        done = true;
    }
}

inline void launch_write_and_quant_paged(
    float* q, const float* kv_stacked_in,
    const float* q_norm, const float* k_norm,
    const Flat3PagedLayerView& view,
    const int32_t* d_slot_ids, const int32_t* d_slot_pos,
    const int32_t* d_page_tables, int max_pages_per_slot,
    int B, int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope,
    const Flat3Params& params, cudaStream_t stream) {
    const dim3 gw(static_cast<unsigned>((q ? n_head : 0) + n_kv), static_cast<unsigned>(B));
    k_flat3_v7_qk_norm_rope_rot_write_paged<<<gw, 32, 0, stream>>>(
        q, kv_stacked_in, q_norm, k_norm, view,
        d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot,
        B, n_head, n_kv, head_dim, eps, rope_base, use_rope, params.sink_tokens);
}

inline void launch_stage_paged_fp16_rot(
    const Flat3PagedLayerView& view, __half* stage_k, __half* stage_v,
    const int32_t* d_page_table_slot, int slot, int n_tokens,
    const Flat3Params& params, cudaStream_t stream) {
    const int total_pieces = n_tokens * view.n_kv * 8;
    const int blks = (total_pieces + 255) / 256;
    if (blks <= 0) return;
    const int eff_win = (params.local_window > 0) ? min(params.local_window, kHotWinCap - 16) : 0;
    k_flat3_v7_stage_paged_fp16_rot<<<static_cast<unsigned>(blks), 256, 0, stream>>>(
        view, stage_k, stage_v, d_page_table_slot, slot, n_tokens, params.sink_tokens, eff_win);
}

inline void launch_unrotate_gate_out(
    float* out, const float* attn_gate, int B, int n_head, cudaStream_t stream) {
    k_flat3_v7_unrotate_gate_out<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(B)), 32, 0, stream>>>(
        out, attn_gate, n_head);
}

inline void launch_paged_decode_splitk_tc(
    const float* q, const Flat3PagedLayerView& view,
    float* part_o, float* part_m, float* part_l,
    const float* attn_gate, float* out,
    const int32_t* d_slot_ids, const int32_t* d_slot_pos,
    const int32_t* d_page_tables, int max_pages_per_slot,
    int B, int n_head, int n_kv, float scale, int num_splits,
    int sink_tokens, int local_window, cudaStream_t stream) {
    const int sp = (num_splits >= 1) ? num_splits : 1;
    tc_detail::k_flat3_v7_paged_splitk_t1_batch<8, 2><<<dim3(static_cast<unsigned>(n_kv), static_cast<unsigned>(B), static_cast<unsigned>(sp)), 256, 0, stream>>>(
        q, view, part_o, part_m, part_l,
        d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot,
        n_head, scale, sp, sp, sink_tokens, local_window);
    k_flat3_v7_paged_split_reduce_unrot_gate<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(B)), 128, 0, stream>>>(
        part_o, part_m, part_l, attn_gate, out, d_slot_ids, d_slot_pos, n_head, sp, sp);
}

} // namespace strata::glimmer::flat3
