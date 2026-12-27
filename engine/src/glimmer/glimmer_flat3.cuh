#pragma once
// engine/src/glimmer/glimmer_flat3.cuh
// Flat Inference v3-v8.2 (Centered 4.0-bit Polar-2DVQ K+V TurboHad Zero-Spill cp.async Warp-TC):
//   - Safe Exact NoPE Per-Channel Mean-Centering (0 B/tok, 0 inner-loop decode ops, 0 OOD scale risk!):
//       * K_c = K - mu_K  => exact softmax invariance (q^T mu_K cancels identically!)
//       * V_c = V - mu_V, O = R^T(O_rot) + mu_V => exact linear invariance!
//   - Optimal 4.0-bit (8-bit / 256-centroid) Polar-Ring 2D Vector Quantization (2D-VQ) for BOTH K and V:
//       * 20.69 dB (-10.3% MSE vs v7's 1D 4-bit Lloyd-Max on BOTH K and V!)
//       * Fast 1-ring radial encoder on LS iterations 0..2 + exact 3-ring NN on final pass
//       * 64 B codes + 2 B FP16 sig = 66 B/head -> 264 B/layer/tok KV + ZERO extra 256K staging VRAM
//         (-112 MiB total VRAM saved at 256K vs v7 via segmented BM=128 FA2 -> #1 headroom at 256K!)
//       * Exact FP16 hot sinks (16 tok) + FP16 local window (240 tok)
//   - Decode (T == 1) & Paged Multi-Stream (--parallel 2..64):
//       * Zero-Spill Warp-Independent 16-token Tile m16n8k16 TC Split-K (2 CTAs/SM, 48,384 B SMEM, 0 B spill!)
//       * Shared-Q SMEM tile (`sm.q[16][128]`) + ONE 1 KiB SMEM `l8_lut[256]` (zero bit-unpacking!)
//       * Branchless Double-Overlapped `cp.async.cg.shared.global`: V[t] overlaps softmax, K[t+1] overlaps PV-MMA
//       * Sink+Recency Warmed Zero-Loss VSkip (24.0f = 6e-8) + 4-Warp Parallel Split-Reduce + Un-Centering
//   - Prefill (T > 16):
//       * Full chunk=2048 ZERO-FWHT Segmented FA2 TC Prefill (fits inside 160 MiB at 256K..1M+!)

#include "glimmer_flash_attn_tc.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace strata::glimmer::flat3 {

constexpr int kHeadDim = 128;
constexpr int kMaxSinks = 16;
constexpr int kHotWinCap = 256;
constexpr int kHotWinMask = kHotWinCap - 1;
constexpr int kPageTokens = 64;
constexpr int kAffineFloatsPerHead = 2 * kHeadDim; // [mu_k, mu_v]

__device__ __constant__ uint32_t kSignBits[4] = {
    0xeb4898d6u, 0x2369c68au, 0xb1689692u, 0x583080e3u
};

// Optimal 4.0-bit (8-bit / 256-centroid) Polar-Ring 2D-VQ for N(0, I_2)
// M=11 rings=[1, 6, 13, 19, 26, 32, 36, 37, 34, 28, 24], FP16-rounded, 3-ring exact NN: MSE=0.008524 (20.69 dB)
__device__ __constant__ float kVQ8Thresh[10] = {
    0.097019f, 0.283664f, 0.469996f, 0.671213f, 0.890909f,
    1.136279f, 1.417277f, 1.748816f, 2.155322f, 2.708965f
};
__device__ __constant__ uint8_t kVQ8Base[11] = { 0, 1, 7, 20, 39, 65, 97, 133, 170, 204, 232 };
__device__ __constant__ uint8_t kVQ8Cnt[11]  = { 1, 6, 13, 19, 26, 32, 36, 37, 34, 28, 24 };
__device__ __constant__ uint32_t kVQ8PairH2[256] = {
    0x00000000u, 0x00003236u, 0x31612e36u, 0x3161ae36u, 0x0000b236u, 0xb161ae36u, 0xb1612e36u, 0x000035f9u,
    0x318d354au, 0x34ea32c9u, 0x35ee29c2u, 0x3596b03cu, 0x33ecb478u, 0x2db8b5cdu, 0xadb8b5cdu, 0xb3ecb478u,
    0xb596b03cu, 0xb5ee29c2u, 0xb4ea32c9u, 0xb18d354au, 0x00003889u, 0x31e3384au, 0x35923728u, 0x379734f6u,
    0x38653074u, 0x3885a9fdu, 0x3827b349u, 0x36acb624u, 0x3451b7f9u, 0x2df8b879u, 0xadf8b879u, 0xb451b7f9u,
    0xb6acb624u, 0xb827b349u, 0xb885a9fdu, 0xb8653074u, 0xb79734f6u, 0xb5923728u, 0xb1e3384au, 0x00003a35u,
    0x31f13a07u, 0x35c5397fu, 0x381d38a5u, 0x391b370du, 0x39cd3467u, 0x3a292dfcu, 0x3a29adfcu, 0x39cdb467u,
    0x391bb70du, 0x381db8a5u, 0x35c5b97fu, 0x31f1ba07u, 0x8000ba35u, 0xb1f1ba07u, 0xb5c5b97fu, 0xb81db8a5u,
    0xb91bb70du, 0xb9cdb467u, 0xba29adfcu, 0xba292dfcu, 0xb9cd3467u, 0xb91b370du, 0xb81d38a5u, 0xb5c5397fu,
    0xb1f13a07u, 0x00003c06u, 0x32483be5u, 0x36293b70u, 0x38793ab1u, 0x39b139b1u, 0x3ab13879u, 0x3b703629u,
    0x3be53248u, 0x3c060000u, 0x3be5b248u, 0x3b70b629u, 0x3ab1b879u, 0x39b1b9b1u, 0x3879bab1u, 0x3629bb70u,
    0x3248bbe5u, 0x0000bc06u, 0xb248bbe5u, 0xb629bb70u, 0xb879bab1u, 0xb9b1b9b1u, 0xbab1b879u, 0xbb70b629u,
    0xbbe5b248u, 0xbc068000u, 0xbbe53248u, 0xbb703629u, 0xbab13879u, 0xb9b139b1u, 0xb8793ab1u, 0xb6293b70u,
    0xb2483be5u, 0x00003d11u, 0x330a3cfdu, 0x36ee3cc3u, 0x39113c63u, 0x3a833bc3u, 0x3bc33a83u, 0x3c633911u,
    0x3cc336eeu, 0x3cfd330au, 0x3d110000u, 0x3cfdb30au, 0x3cc3b6eeu, 0x3c63b911u, 0x3bc3ba83u, 0x3a83bbc3u,
    0x3911bc63u, 0x36eebcc3u, 0x330abcfdu, 0x0000bd11u, 0xb30abcfdu, 0xb6eebcc3u, 0xb911bc63u, 0xba83bbc3u,
    0xbbc3ba83u, 0xbc63b911u, 0xbcc3b6eeu, 0xbcfdb30au, 0xbd118000u, 0xbcfd330au, 0xbcc336eeu, 0xbc633911u,
    0xbbc33a83u, 0xba833bc3u, 0xb9113c63u, 0xb6ee3cc3u, 0xb30a3cfdu, 0x00003e46u, 0x343d3e2fu, 0x382e3deau,
    0x3a1e3d7au, 0x3be13ce1u, 0x3cb53c25u, 0x3d573a94u, 0x3dd238adu, 0x3e223549u, 0x3e442c42u, 0x3e39b260u,
    0x3dffb759u, 0x3d9ab9a6u, 0x3d0bbb76u, 0x3c57bc87u, 0x3b06bd32u, 0x392bbdb7u, 0x3652be12u, 0x3041be40u,
    0xb041be40u, 0xb652be12u, 0xb92bbdb7u, 0xbb06bd32u, 0xbc57bc87u, 0xbd0bbb76u, 0xbd9ab9a6u, 0xbdffb759u,
    0xbe39b260u, 0xbe442c42u, 0xbe223549u, 0xbdd238adu, 0xbd573a94u, 0xbcb53c25u, 0xbbe13ce1u, 0xba1e3d7au,
    0xb82e3deau, 0xb43d3e2fu, 0x00003fb8u, 0x35ac3f96u, 0x39943f32u, 0x3c103e90u, 0x3d333db4u, 0x3e293ca7u,
    0x3ee93ae1u, 0x3f6c3839u, 0x3faf31b2u, 0x3fafb1b2u, 0x3f6cb839u, 0x3ee9bae1u, 0x3e29bca7u, 0x3d33bdb4u,
    0x3c10be90u, 0x3994bf32u, 0x35acbf96u, 0x0000bfb8u, 0xb5acbf96u, 0xb994bf32u, 0xbc10be90u, 0xbd33bdb4u,
    0xbe29bca7u, 0xbee9bae1u, 0xbf6cb839u, 0xbfafb1b2u, 0xbfaf31b2u, 0xbf6c3839u, 0xbee93ae1u, 0xbe293ca7u,
    0xbd333db4u, 0xbc103e90u, 0xb9943f32u, 0xb5ac3f96u, 0x000040c3u, 0x383d40a5u, 0x3c22404au, 0x3df03f72u,
    0x3f723df0u, 0x404a3c22u, 0x40a5383du, 0x40c30000u, 0x40a5b83du, 0x404abc22u, 0x3f72bdf0u, 0x3df0bf72u,
    0x3c22c04au, 0x383dc0a5u, 0x0000c0c3u, 0xb83dc0a5u, 0xbc22c04au, 0xbdf0bf72u, 0xbf72bdf0u, 0xc04abc22u,
    0xc0a5b83du, 0xc0c38000u, 0xc0a5383du, 0xc04a3c22u, 0xbf723df0u, 0xbdf03f72u, 0xbc22404au, 0xb83d40a5u,
    0x00004213u, 0x3a4a41deu, 0x3e134143u, 0x404b404bu, 0x41433e13u, 0x41de3a4au, 0x42130000u, 0x41deba4au,
    0x4143be13u, 0x404bc04bu, 0x3e13c143u, 0x3a4ac1deu, 0x0000c213u, 0xba4ac1deu, 0xbe13c143u, 0xc04bc04bu,
    0xc143be13u, 0xc1deba4au, 0xc2138000u, 0xc1de3a4au, 0xc1433e13u, 0xc04b404bu, 0xbe134143u, 0xba4a41deu,
};
__device__ __constant__ float2 kVQ8Cent[256] = {
    {0.000000f,0.000000f}, {0.194092f,0.000000f}, {0.097046f,0.168091f}, {-0.097046f,0.168091f},
    {-0.194092f,0.000000f}, {-0.097046f,-0.168091f}, {0.097046f,-0.168091f}, {0.373291f,0.000000f},
    {0.330566f,0.173462f}, {0.212036f,0.307129f}, {0.044983f,0.370605f}, {-0.132324f,0.349121f},
    {-0.279297f,0.247559f}, {-0.362549f,0.089355f}, {-0.362549f,-0.089355f}, {-0.279297f,-0.247559f},
    {-0.132324f,-0.349121f}, {0.044983f,-0.370605f}, {0.212036f,-0.307129f}, {0.330566f,-0.173462f},
    {0.566895f,0.000000f}, {0.536133f,0.183960f}, {0.447266f,0.348145f}, {0.310059f,0.474365f},
    {0.139160f,0.549316f}, {-0.046783f,0.564941f}, {-0.227661f,0.519043f}, {-0.383789f,0.416992f},
    {-0.498291f,0.269775f}, {-0.559082f,0.093262f}, {-0.559082f,-0.093262f}, {-0.498291f,-0.269775f},
    {-0.383789f,-0.416992f}, {-0.227661f,-0.519043f}, {-0.046783f,-0.564941f}, {0.139160f,-0.549316f},
    {0.310059f,-0.474365f}, {0.447266f,-0.348145f}, {0.536133f,-0.183960f}, {0.775879f,0.000000f},
    {0.753418f,0.185669f}, {0.687012f,0.360596f}, {0.580566f,0.514160f}, {0.440674f,0.638184f},
    {0.275146f,0.725098f}, {0.093506f,0.770020f}, {-0.093506f,0.770020f}, {-0.275146f,0.725098f},
    {-0.440674f,0.638184f}, {-0.580566f,0.514160f}, {-0.687012f,0.360596f}, {-0.753418f,0.185669f},
    {-0.775879f,-0.000000f}, {-0.753418f,-0.185669f}, {-0.687012f,-0.360596f}, {-0.580566f,-0.514160f},
    {-0.440674f,-0.638184f}, {-0.275146f,-0.725098f}, {-0.093506f,-0.770020f}, {0.093506f,-0.770020f},
    {0.275146f,-0.725098f}, {0.440674f,-0.638184f}, {0.580566f,-0.514160f}, {0.687012f,-0.360596f},
    {0.753418f,-0.185669f}, {1.005859f,0.000000f}, {0.986816f,0.196289f}, {0.929688f,0.385010f},
    {0.836426f,0.559082f}, {0.711426f,0.711426f}, {0.559082f,0.836426f}, {0.385010f,0.929688f},
    {0.196289f,0.986816f}, {0.000000f,1.005859f}, {-0.196289f,0.986816f}, {-0.385010f,0.929688f},
    {-0.559082f,0.836426f}, {-0.711426f,0.711426f}, {-0.836426f,0.559082f}, {-0.929688f,0.385010f},
    {-0.986816f,0.196289f}, {-1.005859f,0.000000f}, {-0.986816f,-0.196289f}, {-0.929688f,-0.385010f},
    {-0.836426f,-0.559082f}, {-0.711426f,-0.711426f}, {-0.559082f,-0.836426f}, {-0.385010f,-0.929688f},
    {-0.196289f,-0.986816f}, {-0.000000f,-1.005859f}, {0.196289f,-0.986816f}, {0.385010f,-0.929688f},
    {0.559082f,-0.836426f}, {0.711426f,-0.711426f}, {0.836426f,-0.559082f}, {0.929688f,-0.385010f},
    {0.986816f,-0.196289f}, {1.266602f,0.000000f}, {1.247070f,0.219971f}, {1.190430f,0.433105f},
    {1.096680f,0.633301f}, {0.970215f,0.813965f}, {0.813965f,0.970215f}, {0.633301f,1.096680f},
    {0.433105f,1.190430f}, {0.219971f,1.247070f}, {0.000000f,1.266602f}, {-0.219971f,1.247070f},
    {-0.433105f,1.190430f}, {-0.633301f,1.096680f}, {-0.813965f,0.970215f}, {-0.970215f,0.813965f},
    {-1.096680f,0.633301f}, {-1.190430f,0.433105f}, {-1.247070f,0.219971f}, {-1.266602f,0.000000f},
    {-1.247070f,-0.219971f}, {-1.190430f,-0.433105f}, {-1.096680f,-0.633301f}, {-0.970215f,-0.813965f},
    {-0.813965f,-0.970215f}, {-0.633301f,-1.096680f}, {-0.433105f,-1.190430f}, {-0.219971f,-1.247070f},
    {-0.000000f,-1.266602f}, {0.219971f,-1.247070f}, {0.433105f,-1.190430f}, {0.633301f,-1.096680f},
    {0.813965f,-0.970215f}, {0.970215f,-0.813965f}, {1.096680f,-0.633301f}, {1.190430f,-0.433105f},
    {1.247070f,-0.219971f}, {1.568359f,0.000000f}, {1.545898f,0.264893f}, {1.478516f,0.522461f},
    {1.369141f,0.764648f}, {1.219727f,0.984863f}, {1.036133f,1.176758f}, {0.822266f,1.334961f},
    {0.584473f,1.455078f}, {0.330322f,1.533203f}, {0.066528f,1.566406f}, {-0.199219f,1.555664f},
    {-0.459229f,1.499023f}, {-0.706055f,1.400391f}, {-0.932617f,1.260742f}, {-1.131836f,1.084961f},
    {-1.298828f,0.877930f}, {-1.428711f,0.645996f}, {-1.517578f,0.395020f}, {-1.562500f,0.132935f},
    {-1.562500f,-0.132935f}, {-1.517578f,-0.395020f}, {-1.428711f,-0.645996f}, {-1.298828f,-0.877930f},
    {-1.131836f,-1.084961f}, {-0.932617f,-1.260742f}, {-0.706055f,-1.400391f}, {-0.459229f,-1.499023f},
    {-0.199219f,-1.555664f}, {0.066528f,-1.566406f}, {0.330322f,-1.533203f}, {0.584473f,-1.455078f},
    {0.822266f,-1.334961f}, {1.036133f,-1.176758f}, {1.219727f,-0.984863f}, {1.369141f,-0.764648f},
    {1.478516f,-0.522461f}, {1.545898f,-0.264893f}, {1.929688f,0.000000f}, {1.896484f,0.354492f},
    {1.798828f,0.697266f}, {1.640625f,1.015625f}, {1.425781f,1.299805f}, {1.163086f,1.540039f},
    {0.859863f,1.727539f}, {0.527832f,1.855469f}, {0.177979f,1.920898f}, {-0.177979f,1.920898f},
    {-0.527832f,1.855469f}, {-0.859863f,1.727539f}, {-1.163086f,1.540039f}, {-1.425781f,1.299805f},
    {-1.640625f,1.015625f}, {-1.798828f,0.697266f}, {-1.896484f,0.354492f}, {-1.929688f,0.000000f},
    {-1.896484f,-0.354492f}, {-1.798828f,-0.697266f}, {-1.640625f,-1.015625f}, {-1.425781f,-1.299805f},
    {-1.163086f,-1.540039f}, {-0.859863f,-1.727539f}, {-0.527832f,-1.855469f}, {-0.177979f,-1.920898f},
    {0.177979f,-1.920898f}, {0.527832f,-1.855469f}, {0.859863f,-1.727539f}, {1.163086f,-1.540039f},
    {1.425781f,-1.299805f}, {1.640625f,-1.015625f}, {1.798828f,-0.697266f}, {1.896484f,-0.354492f},
    {2.380859f,0.000000f}, {2.322266f,0.529785f}, {2.144531f,1.033203f}, {1.861328f,1.484375f},
    {1.484375f,1.861328f}, {1.033203f,2.144531f}, {0.529785f,2.322266f}, {0.000000f,2.380859f},
    {-0.529785f,2.322266f}, {-1.033203f,2.144531f}, {-1.484375f,1.861328f}, {-1.861328f,1.484375f},
    {-2.144531f,1.033203f}, {-2.322266f,0.529785f}, {-2.380859f,0.000000f}, {-2.322266f,-0.529785f},
    {-2.144531f,-1.033203f}, {-1.861328f,-1.484375f}, {-1.484375f,-1.861328f}, {-1.033203f,-2.144531f},
    {-0.529785f,-2.322266f}, {-0.000000f,-2.380859f}, {0.529785f,-2.322266f}, {1.033203f,-2.144531f},
    {1.484375f,-1.861328f}, {1.861328f,-1.484375f}, {2.144531f,-1.033203f}, {2.322266f,-0.529785f},
    {3.037109f,0.000000f}, {2.933594f,0.786133f}, {2.630859f,1.518555f}, {2.146484f,2.146484f},
    {1.518555f,2.630859f}, {0.786133f,2.933594f}, {0.000000f,3.037109f}, {-0.786133f,2.933594f},
    {-1.518555f,2.630859f}, {-2.146484f,2.146484f}, {-2.630859f,1.518555f}, {-2.933594f,0.786133f},
    {-3.037109f,0.000000f}, {-2.933594f,-0.786133f}, {-2.630859f,-1.518555f}, {-2.146484f,-2.146484f},
    {-1.518555f,-2.630859f}, {-0.786133f,-2.933594f}, {-0.000000f,-3.037109f}, {0.786133f,-2.933594f},
    {1.518555f,-2.630859f}, {2.146484f,-2.146484f}, {2.630859f,-1.518555f}, {2.933594f,-0.786133f},
};

struct Flat3Params {
    float tau = 0.05f;
    int max_leaf_expansions = 16;
    int eta = 1;
    int sink_tokens = 16;
    int local_window = 240;
};

struct alignas(16) K4Row { uint32_t q[16]; }; // 64 B (64 x 8-bit 2D-VQ codes = 4.0 bpw)
using V4Row = K4Row;
static_assert(sizeof(K4Row) == 64, "K4Row must be 64 bytes");

struct Flat3LayerView {
    __half* hot_sinks_k = nullptr; // [n_kv * kMaxSinks * 128]
    __half* hot_sinks_v = nullptr;
    __half* hot_win_k   = nullptr; // [n_kv * kHotWinCap * 128]
    __half* hot_win_v   = nullptr;
    K4Row*  k_q         = nullptr; // [n_kv * max_ctx]
    __half* k_sig       = nullptr; // [n_kv * max_ctx]
    V4Row*  v_q         = nullptr; // [n_kv * max_ctx]
    __half* v_sig       = nullptr; // [n_kv * max_ctx]
    float*  affine      = nullptr; // [n_kv * 2 * 128] = [mu_k, mu_v]
    int n_kv = 2;
    int max_ctx = 0;
};

struct alignas(16) Flat3HalfPage {
    K4Row  q[2][kPageTokens];   // 8,192 B (16-byte aligned)
    __half sig[2][kPageTokens]; //   256 B
};
using Flat3KPage = Flat3HalfPage;
using Flat3VPage = Flat3HalfPage;
static_assert(sizeof(Flat3HalfPage) == 64 * 132, "Flat3HalfPage must be 132 B/tok");

struct Flat3PagedLayerView {
    __half* hot_sinks_k = nullptr;    // [parallel_slots * n_kv * kMaxSinks * 128]
    __half* hot_sinks_v = nullptr;
    __half* hot_win_k   = nullptr;    // [parallel_slots * n_kv * kHotWinCap * 128]
    __half* hot_win_v   = nullptr;
    Flat3HalfPage* paged_k = nullptr; // [total_phys_pages]
    Flat3HalfPage* paged_v = nullptr; // [total_phys_pages]
    float*  affine      = nullptr;    // [parallel_slots * n_kv * 2 * 128] = [mu_k, mu_v]
    int n_kv = 2;
    int parallel_slots = 1;
};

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

__device__ __forceinline__ int vq8_ring_of(float r) {
    if (r < kVQ8Thresh[4]) {
        if (r < kVQ8Thresh[2]) return (r < kVQ8Thresh[0]) ? 0 : ((r < kVQ8Thresh[1]) ? 1 : 2);
        return (r < kVQ8Thresh[3]) ? 3 : 4;
    }
    if (r < kVQ8Thresh[7]) {
        return (r < kVQ8Thresh[5]) ? 5 : ((r < kVQ8Thresh[6]) ? 6 : 7);
    }
    return (r < kVQ8Thresh[8]) ? 8 : ((r < kVQ8Thresh[9]) ? 9 : 10);
}

// Fast 1-ring O(1) encoder (used for LS scale-refinement iterations 0..2; ang precomputed once!)
__device__ __forceinline__ uint32_t quant_vq8_fast(float r_scaled, float ang_norm) {
    const int m = vq8_ring_of(r_scaled);
    if (m == 0) return 0u;
    const int cnt = static_cast<int>(kVQ8Cnt[m]);
    int k = static_cast<int>(floorf(ang_norm * static_cast<float>(cnt) + 0.5f));
    if (k >= cnt) k = 0;
    return static_cast<uint32_t>(kVQ8Base[m]) + static_cast<uint32_t>(k);
}

// Exact 3-ring nearest-neighbor encoder (used on final pass with FP16-quantized sig!)
__device__ __forceinline__ uint32_t quant_vq8_exact3(float x, float y, float r_scaled, float ang_norm) {
    const int m0 = vq8_ring_of(r_scaled);
    uint32_t best_idx = 0u;
    float best_d2 = 1e30f;
#pragma unroll
    for (int dm = -1; dm <= 1; ++dm) {
        const int m = m0 + dm;
        if (m < 0 || m > 10) continue;
        uint32_t idx;
        if (m == 0) {
            idx = 0u;
        } else {
            const int cnt = static_cast<int>(kVQ8Cnt[m]);
            int k = static_cast<int>(floorf(ang_norm * static_cast<float>(cnt) + 0.5f));
            if (k >= cnt) k = 0;
            idx = static_cast<uint32_t>(kVQ8Base[m]) + static_cast<uint32_t>(k);
        }
        const float2 c = kVQ8Cent[idx];
        const float dx = x - c.x, dy = y - c.y;
        const float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) { best_d2 = d2; best_idx = idx; }
    }
    return best_idx;
}

// Ultra-fast 3-step LS + 3-ring exact NN 4.0-bit 2D-VQ store (computes sqrtf/atan2f ONCE per pair!)
__device__ __forceinline__ void quant_store_k8_ls3(
    float v0, float v1, float v2, float v3, int lane,
    K4Row* __restrict__ dst_q, __half* __restrict__ dst_sig) {
    const float r0 = sqrtf(v0 * v0 + v1 * v1);
    const float r1 = sqrtf(v2 * v2 + v3 * v3);
    constexpr float kInv2Pi = 0.15915494309189535f;
    float a0 = atan2f(v1, v0); if (a0 < 0.0f) a0 += 6.2831853071795865f; a0 *= kInv2Pi;
    float a1 = atan2f(v3, v2); if (a1 < 0.0f) a1 += 6.2831853071795865f; a1 *= kInv2Pi;

    const float rms = sqrtf(fmaxf(0.0f, warp_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) * (1.0f / 128.0f)));
    const float inv0 = (rms > 1e-12f) ? (1.0f / rms) : 0.0f;
    uint32_t c0 = (rms > 1e-12f) ? quant_vq8_fast(r0 * inv0, a0) : 0u;
    uint32_t c1 = (rms > 1e-12f) ? quant_vq8_fast(r1 * inv0, a1) : 0u;
    {
        const float2 p0 = kVQ8Cent[c0], p1 = kVQ8Cent[c1];
        const float sig1 = fmaxf(0.0f, warp_sum(v0 * p0.x + v1 * p0.y + v2 * p1.x + v3 * p1.y) /
                                       fmaxf(1e-9f, warp_sum(p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y)));
        const float inv1 = (sig1 > 1e-12f) ? (1.0f / sig1) : 0.0f;
        c0 = (sig1 > 1e-12f) ? quant_vq8_fast(r0 * inv1, a0) : 0u;
        c1 = (sig1 > 1e-12f) ? quant_vq8_fast(r1 * inv1, a1) : 0u;
    }
    {
        const float2 p0 = kVQ8Cent[c0], p1 = kVQ8Cent[c1];
        const float sig2 = fmaxf(0.0f, warp_sum(v0 * p0.x + v1 * p0.y + v2 * p1.x + v3 * p1.y) /
                                       fmaxf(1e-9f, warp_sum(p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y)));
        const float inv2 = (sig2 > 1e-12f) ? (1.0f / sig2) : 0.0f;
        c0 = (sig2 > 1e-12f) ? quant_vq8_fast(r0 * inv2, a0) : 0u;
        c1 = (sig2 > 1e-12f) ? quant_vq8_fast(r1 * inv2, a1) : 0u;
    }
    {
        const float2 p0 = kVQ8Cent[c0], p1 = kVQ8Cent[c1];
        const float sig3 = fmaxf(0.0f, warp_sum(v0 * p0.x + v1 * p0.y + v2 * p1.x + v3 * p1.y) /
                                       fmaxf(1e-9f, warp_sum(p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y)));
        const __half h_sig = __float2half_rn(sig3);
        if (lane == 0) *dst_sig = h_sig;
        const float sig_q = __half2float(h_sig);
        const float inv3 = (sig_q > 1e-12f) ? (1.0f / sig_q) : 0.0f;
        c0 = (sig_q > 1e-12f) ? quant_vq8_exact3(v0 * inv3, v1 * inv3, r0 * inv3, a0) : 0u;
        c1 = (sig_q > 1e-12f) ? quant_vq8_exact3(v2 * inv3, v3 * inv3, r1 * inv3, a1) : 0u;
    }
    const uint32_t u16 = (c0 & 255u) | ((c1 & 255u) << 8);
    const uint32_t peer = __shfl_xor_sync(0xffffffffu, u16, 1);
    if ((lane & 1) == 0) dst_q->q[lane >> 1] = u16 | (peer << 16);
}

__device__ __forceinline__ void unpack16_u4_vq8_to_u4x4(
    const uint4& raw, const uint32_t* __restrict__ lut256,
    uint4& o0, uint4& o1, uint4& o2, uint4& o3) {
    o0.x = lut256[(raw.x >>  0) & 255u]; o0.y = lut256[(raw.x >>  8) & 255u];
    o0.z = lut256[(raw.x >> 16) & 255u]; o0.w = lut256[(raw.x >> 24) & 255u];
    o1.x = lut256[(raw.y >>  0) & 255u]; o1.y = lut256[(raw.y >>  8) & 255u];
    o1.z = lut256[(raw.y >> 16) & 255u]; o1.w = lut256[(raw.y >> 24) & 255u];
    o2.x = lut256[(raw.z >>  0) & 255u]; o2.y = lut256[(raw.z >>  8) & 255u];
    o2.z = lut256[(raw.z >> 16) & 255u]; o2.w = lut256[(raw.z >> 24) & 255u];
    o3.x = lut256[(raw.w >>  0) & 255u]; o3.y = lut256[(raw.w >>  8) & 255u];
    o3.z = lut256[(raw.w >> 16) & 255u]; o3.w = lut256[(raw.w >> 24) & 255u];
}

__device__ __forceinline__ uint4 scale_u4_h2(const uint4& x, __half2 sc) {
    auto m = [&](uint32_t raw) -> uint32_t {
        __half2 h = *reinterpret_cast<const __half2*>(&raw);
        h = __hmul2(h, sc);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    return make_uint4(m(x.x), m(x.y), m(x.z), m(x.w));
}

// ===========================================================================
// SOLO KERNELS (Safe Pure NoPE Centering + 4.0b 2D-VQ K & V)
// ===========================================================================

__global__ void __launch_bounds__(128) k_flat3_v8_compute_affine(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    float* __restrict__ affine_dst,
    const int* __restrict__ d_pos,
    int T, int n_kv, int head_dim,
    float eps, bool use_rope, bool kv_stacked, int sink_tokens) {
    if (*d_pos != 0) return;

    const int kvh = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);
    float* af = affine_dst + static_cast<size_t>(kvh) * kAffineFloatsPerHead;

    const int r0 = (T >= sink_tokens + 16) ? sink_tokens : 0;
    const int r1 = (T > 2048) ? 2048 : T;
    const int span = r1 - r0;
    if (span < 16) {
        af[0 * kHeadDim + c] = 0.0f;
        af[1 * kHeadDim + c] = 0.0f;
        return;
    }
    const int stride = (span > 256) ? (span / 256) : 1;

    const size_t stacked_stride = static_cast<size_t>(2 * n_kv) * static_cast<size_t>(head_dim);
    const float nw = k_norm[c];
    __shared__ float s_wsum[4];
    const int warp = c >> 5;
    const int lane = c & 31;

    float sum_k = 0.0f, sum_v = 0.0f;
    int cnt = 0;
    for (int row = r0; row < r1; row += stride) {
        ++cnt;
        if (!use_rope) {
            const float* kr = kv_stacked
                                  ? (k_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(kvh) * head_dim)
                                  : (k_in + (static_cast<size_t>(row) * n_kv + kvh) * head_dim);
            const float xk = kr[c];
            float sq = warp_sum(xk * xk);
            if (lane == 0) s_wsum[warp] = sq;
            __syncthreads();
            const float tot_sq = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
            sum_k += xk * rsqrtf(tot_sq * (1.0f / 128.0f) + eps) * nw;
            __syncthreads();
        }
        const float* vr = kv_stacked
                              ? (k_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(n_kv + kvh) * head_dim)
                              : (v_in + (static_cast<size_t>(row) * n_kv + kvh) * head_dim);
        sum_v += vr[c];
    }

    const float inv_n = 1.0f / static_cast<float>(cnt);
    af[0 * kHeadDim + c] = use_rope ? 0.0f : (sum_k * inv_n);
    af[1 * kHeadDim + c] = sum_v * inv_n;
}

__global__ void __launch_bounds__(32) k_flat3_v8_qk_norm_rope_rot_write(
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
    const int kv_h = is_q ? (h / (n_head / n_kv)) : ((q != nullptr) ? (h - n_head) : h);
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

    const float* af = view.affine + static_cast<size_t>(kv_h) * kAffineFloatsPerHead;
    if (!use_rope) {
        if (!is_q) {
            const float4 mk = *reinterpret_cast<const float4*>(af + 0 * kHeadDim + 4 * lane);
            v0 -= mk.x; v1 -= mk.y; v2 -= mk.z; v3 -= mk.w;
        }
    } else {
        const int abs_pos = pos0 + row;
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

    const int abs_pos = pos0 + row;
    const size_t hm_slot = static_cast<size_t>(kv_h) * view.max_ctx + abs_pos;
    const bool write_win = (row >= T - kHotWinCap);
    const bool write_sink = (abs_pos < sink_tokens && abs_pos < kMaxSinks);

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
    quant_store_k8_ls3(v0, v1, v2, v3, lane, &view.k_q[hm_slot], &view.k_sig[hm_slot]);

    const float* vr = kv_stacked
                          ? (k_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(n_kv + kv_h) * head_dim)
                          : (v_in + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim);
    const float4 vv = *reinterpret_cast<const float4*>(vr + 4 * lane);
    const float4 mv = *reinterpret_cast<const float4*>(af + 1 * kHeadDim + 4 * lane);
    float r0 = vv.x - mv.x, r1 = vv.y - mv.y, r2 = vv.z - mv.z, r3 = vv.w - mv.w;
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
    quant_store_k8_ls3(r0, r1, r2, r3, lane, &view.v_q[hm_slot], &view.v_sig[hm_slot]);
}

// Kernel 2: ZERO-FWHT Segmented Prefill Staging to Token-Major FP16
__global__ void __launch_bounds__(256) k_flat3_v8_stage_fp16_rot(
    Flat3LayerView view,
    __half* __restrict__ stage_k,
    __half* __restrict__ stage_v,
    const int* __restrict__ d_pos,
    int T, int start_tok, int seg_len, int sink_tokens, int local_window) {
    const int end_tokens = (*d_pos) + T;
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int pc = tid & 3;
    const int row_idx = tid >> 2;
    if (row_idx >= seg_len * view.n_kv) return;

    const int local_tok = row_idx / view.n_kv;
    const int tok = start_tok + local_tok;
    if (tok >= end_tokens) return;
    const int kvh = row_idx - local_tok * view.n_kv;
    const int d0 = pc * 32;
    const size_t dst_off = static_cast<size_t>(row_idx) * kHeadDim + d0;

    if (tok < sink_tokens && tok < kMaxSinks) {
        const size_t so = (static_cast<size_t>(kvh) * kMaxSinks + tok) * kHeadDim + d0;
        *reinterpret_cast<uint4*>(stage_k + dst_off +  0) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so +  0));
        *reinterpret_cast<uint4*>(stage_k + dst_off +  8) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so +  8));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 16) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 16));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 24) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 24));
        *reinterpret_cast<uint4*>(stage_v + dst_off +  0) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so +  0));
        *reinterpret_cast<uint4*>(stage_v + dst_off +  8) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so +  8));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 16) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 16));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 24) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 24));
        return;
    }
    if (local_window > 0 && tok >= end_tokens - local_window) {
        const size_t wo = (static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + d0;
        *reinterpret_cast<uint4*>(stage_k + dst_off +  0) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo +  0));
        *reinterpret_cast<uint4*>(stage_k + dst_off +  8) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo +  8));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 16) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 16));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 24) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 24));
        *reinterpret_cast<uint4*>(stage_v + dst_off +  0) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo +  0));
        *reinterpret_cast<uint4*>(stage_v + dst_off +  8) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo +  8));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 16) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 16));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 24) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 24));
        return;
    }

    const size_t slot = static_cast<size_t>(kvh) * view.max_ctx + tok;
    const __half2 ks2 = __half2half2(__ldg(&view.k_sig[slot]));
    const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(&view.k_q[slot].q[pc * 4]));
    uint4 o0, o1, o2, o3;
    unpack16_u4_vq8_to_u4x4(kraw, kVQ8PairH2, o0, o1, o2, o3);
    *reinterpret_cast<uint4*>(stage_k + dst_off +  0) = scale_u4_h2(o0, ks2);
    *reinterpret_cast<uint4*>(stage_k + dst_off +  8) = scale_u4_h2(o1, ks2);
    *reinterpret_cast<uint4*>(stage_k + dst_off + 16) = scale_u4_h2(o2, ks2);
    *reinterpret_cast<uint4*>(stage_k + dst_off + 24) = scale_u4_h2(o3, ks2);

    const __half2 vs2 = __half2half2(__ldg(&view.v_sig[slot]));
    const uint4 vraw = __ldg(reinterpret_cast<const uint4*>(&view.v_q[slot].q[pc * 4]));
    unpack16_u4_vq8_to_u4x4(vraw, kVQ8PairH2, o0, o1, o2, o3);
    *reinterpret_cast<uint4*>(stage_v + dst_off +  0) = scale_u4_h2(o0, vs2);
    *reinterpret_cast<uint4*>(stage_v + dst_off +  8) = scale_u4_h2(o1, vs2);
    *reinterpret_cast<uint4*>(stage_v + dst_off + 16) = scale_u4_h2(o2, vs2);
    *reinterpret_cast<uint4*>(stage_v + dst_off + 24) = scale_u4_h2(o3, vs2);
}

// Kernel 2b: In-place Inverse R^T + Exact Mean Un-Centering (R^T(O_rot) + mu_V)
__global__ void __launch_bounds__(32) k_flat3_v8_unrotate_out(
    float* __restrict__ out, const float* __restrict__ affine, int n_head, int n_kv) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t off = (static_cast<size_t>(row) * n_head + h) * kHeadDim + 4 * lane;
    float4 v = *reinterpret_cast<const float4*>(out + off);
    rot_inv_warp128(v.x, v.y, v.z, v.w, lane);
    const int kvh = h / (n_head / n_kv);
    const float4 mv = *reinterpret_cast<const float4*>(affine + static_cast<size_t>(kvh) * kAffineFloatsPerHead + kHeadDim + 4 * lane);
    v.x += mv.x; v.y += mv.y; v.z += mv.z; v.w += mv.w;
    *reinterpret_cast<float4*>(out + off) = v;
}

namespace tc_detail {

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
constexpr int kSplitTile = 32;
constexpr int kSplitLd = 136;

template <int kWarps>
struct alignas(16) WarpSplitSmemV8 {
    __half kv[kWarps][kWarpTile][kLd]; // 34,816 B
    union {
        uint4 raw_u4[kWarps][64];      //  8,192 B (64 uint4 for BOTH K[t+1] and V[t] branchless cp.async!)
        struct {
            float red_m[kWarps][16];   //    512 B (aliased: used ONLY after main loop!)
            float red_l[kWarps][16];   //    512 B
        } red;
    };
    __half q[16][kHeadDim];            //  4,096 B (shared Q -> saves 32 regs/thread -> 0 B spill!)
    float  sig[kWarps][kWarpTile];     //    512 B (32-bit float -> zero __half2float in inner loop!)
    uint32_t l8_lut[256];              //  1,024 B (ONE 1 KiB 4.0-bit 2D-VQ LUT for BOTH K and V!)
}; // 48,640 B (47.50 KiB <= 48 KiB static limit -> 2 CTAs/SM = 95.0 KiB <= 100 KiB!)

__device__ __forceinline__ void warp_unpack16_k8_from_raw(
    __half (&dst)[kWarpTile][kLd],
    const uint4 (&raw_u4)[64],
    const uint32_t (&l8_lut)[256], int lane) {
    const int pc = lane & 3;
    const int j0 = lane >> 2;
    const int d0 = pc * 32;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int j = j0 + p * 8;
        const uint4 raw = raw_u4[j * 4 + pc];
        uint4 o0, o1, o2, o3;
        unpack16_u4_vq8_to_u4x4(raw, l8_lut, o0, o1, o2, o3);
        *reinterpret_cast<uint4*>(&dst[j][d0 +  0]) = o0;
        *reinterpret_cast<uint4*>(&dst[j][d0 +  8]) = o1;
        *reinterpret_cast<uint4*>(&dst[j][d0 + 16]) = o2;
        *reinterpret_cast<uint4*>(&dst[j][d0 + 24]) = o3;
    }
}

__device__ __forceinline__ void warp_load16_k8(
    __half (&dst)[kWarpTile][kLd], float (&dst_sig)[kWarpTile],
    const uint32_t (&l8_lut)[256],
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
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(&q_arr[hm_base + tile_lo + j].q[pc * 4]));
            uint4 o0, o1, o2, o3;
            unpack16_u4_vq8_to_u4x4(raw, l8_lut, o0, o1, o2, o3);
            *reinterpret_cast<uint4*>(&dst[j][d0 +  0]) = o0;
            *reinterpret_cast<uint4*>(&dst[j][d0 +  8]) = o1;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 16]) = o2;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 24]) = o3;
        }
        if (lane < kWarpTile) dst_sig[lane] = __half2float(__ldg(&sig_arr[hm_base + tile_lo + lane]));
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
                unpack16_u4_vq8_to_u4x4(raw, l8_lut, o0, o1, o2, o3);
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

// Kernel 3a: Zero-Spill Branchless Double-Overlapped cp.async Warp-TC Split-K (T == 1)
template <int kWarps, int kMinBlocks>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks) k_flat3_v8_warp_splitk_t1(
    const float* __restrict__ q, Flat3LayerView view,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int n_head, float scale, int num_splits, int split_stride,
    int sink_tokens, int local_window) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ WarpSplitSmemV8<kWarps> sm;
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

    sm.l8_lut[tid] = kVQ8PairH2[tid];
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
        const int pc = lane & 3, j0 = lane >> 2, d0 = pc * 32;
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

    const float scale_log2e = scale * 1.4426950408889634f;
    {
        const int qr = tid >> 4;
        const int qc = (tid & 15) * 8;
        const float* qsrc = q + static_cast<size_t>(kvh * 16 + qr) * kHeadDim + qc;
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(qsrc + 0));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
        *reinterpret_cast<uint4*>(&sm.q[qr][qc]) = make_uint4(
            pack_h2(f0.x * scale_log2e, f0.y * scale_log2e),
            pack_h2(f0.z * scale_log2e, f0.w * scale_log2e),
            pack_h2(f1.x * scale_log2e, f1.y * scale_log2e),
            pack_h2(f1.z * scale_log2e, f1.w * scale_log2e));
    }
    __syncthreads();

    const int q_ld_r = lane & 15;
    const int q_ld_c = ((lane >> 4) & 1) * 8;

    float sink_mA = -1e30f, sink_mB = -1e30f;
    if (n_sink > 0) {
        float scs[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t qf[4], b[4];
            ldsm_x4(qf, &sm.q[q_ld_r][d * 16 + q_ld_c]);
            ldsm_x4(b, &sm.kv[0][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(scs[0], qf, b[0], b[1]);
            if (n_sink > 8) mma_f16_f32_m16n8k16(scs[1], qf, b[2], b[3]);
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
            uint32_t qf[4], b[4];
            ldsm_x4(qf, &sm.q[q_ld_r][d * 16 + q_ld_c]);
            ldsm_x4(b, &sm.kv[1][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(scr[0], qf, b[0], b[1]);
            mma_f16_f32_m16n8k16(scr[1], qf, b[2], b[3]);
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
    const size_t hm_base = static_cast<size_t>(kvh) * view.max_ctx;

    bool has_pf_k = false;
    float pf_ksig = 0.0f;

    for (int tile = w_start; tile < w_end; tile += kWarpTile) {
        if (has_pf_k) {
            asm volatile("cp.async.wait_all;\n" ::: "memory");
            if (lane < kWarpTile) sm.sig[warp][lane] = pf_ksig;
            __syncwarp();
            warp_unpack16_k8_from_raw(sm.kv[warp], sm.raw_u4[warp], sm.l8_lut, lane);
            has_pf_k = false;
        } else {
            warp_load16_k8(sm.kv[warp], sm.sig[warp], sm.l8_lut, view.k_q, view.k_sig,
                           view.hot_sinks_k, view.hot_win_k, kvh, view.max_ctx, tile, w_end, sink_tokens, hot_win_start, lane);
        }
        __syncwarp();

        float sc[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t qf[4], b[4];
            ldsm_x4(qf, &sm.q[q_ld_r][d * 16 + q_ld_c]);
            ldsm_x4(b, &sm.kv[warp][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(sc[0], qf, b[0], b[1]);
            mma_f16_f32_m16n8k16(sc[1], qf, b[2], b[3]);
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

        // Zero-Loss Sink+Recency VSkip: exp2(-24) = 5.96e-8
        const float flA = fmaxf(mrA, sink_mA);
        const float flB = fmaxf(mrB, sink_mB);
        if (__all_sync(0xffffffffu, (mxA < flA - 24.0f) && (mxB < flB - 24.0f))) {
            continue;
        }

        const bool v_pure_cold = (tile >= sink_tokens) && (tile + kWarpTile <= hot_win_start) && (tile + kWarpTile <= w_end);
        if (v_pure_cold) {
            const uint4* vsrc_u4 = reinterpret_cast<const uint4*>(&view.v_q[hm_base + tile]);
            const uint32_t d0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.raw_u4[warp][lane]));
            const uint32_t d1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.raw_u4[warp][32 + lane]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d0), "l"(vsrc_u4 + lane));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d1), "l"(vsrc_u4 + 32 + lane));
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            if (lane < kWarpTile) sm.sig[warp][lane] = __half2float(__ldg(&view.v_sig[hm_base + tile + lane]));
            __syncwarp();
        } else {
            __syncwarp();
            warp_load16_k8(sm.kv[warp], sm.sig[warp], sm.l8_lut, view.v_q, view.v_sig,
                           view.hot_sinks_v, view.hot_win_v, kvh, view.max_ctx, tile, w_end, sink_tokens, hot_win_start, lane);
            __syncwarp();
        }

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

        if (v_pure_cold) {
            asm volatile("cp.async.wait_all;\n" ::: "memory");
            __syncwarp();
            warp_unpack16_k8_from_raw(sm.kv[warp], sm.raw_u4[warp], sm.l8_lut, lane);
            __syncwarp();
        }

        const int nxt_tile = tile + kWarpTile;
        if (nxt_tile >= sink_tokens && nxt_tile + kWarpTile <= hot_win_start && nxt_tile + kWarpTile <= w_end) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(&view.k_q[hm_base + nxt_tile]);
            const uint32_t d0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.raw_u4[warp][lane]));
            const uint32_t d1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.raw_u4[warp][32 + lane]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d0), "l"(src_u4 + lane));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d1), "l"(src_u4 + 32 + lane));
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            if (lane < kWarpTile) pf_ksig = __half2float(__ldg(&view.k_sig[hm_base + nxt_tile + lane]));
            has_pf_k = true;
        }

#pragma unroll
        for (int np = 0; np < 8; ++np) {
            uint32_t b[4];
            ldsm_x4_t(b, &sm.kv[warp][lane & 15][np * 16 + (lane >> 4) * 8]);
            mma_f16_f32_m16n8k16(acc[2 * np + 0], a, b[0], b[1]);
            mma_f16_f32_m16n8k16(acc[2 * np + 1], a, b[2], b[3]);
        }
        __syncwarp();
    }

    if (has_pf_k) {
        asm volatile("cp.async.wait_all;\n" ::: "memory");
    }
    __syncthreads();

    lrA += __shfl_xor_sync(0xffffffffu, lrA, 1); lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
    lrB += __shfl_xor_sync(0xffffffffu, lrB, 1); lrB += __shfl_xor_sync(0xffffffffu, lrB, 2);
    if (c == 0) {
        sm.red.red_m[warp][g]     = (mrA > -1e29f) ? mrA : -1e30f;
        sm.red.red_l[warp][g]     = (mrA > -1e29f) ? lrA : 0.0f;
        sm.red.red_m[warp][g + 8] = (mrB > -1e29f) ? mrB : -1e30f;
        sm.red.red_l[warp][g + 8] = (mrB > -1e29f) ? lrB : 0.0f;
    }
    __syncthreads();

    float cta_mA = -1e30f, cta_mB = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        cta_mA = fmaxf(cta_mA, sm.red.red_m[w][g]);
        cta_mB = fmaxf(cta_mB, sm.red.red_m[w][g + 8]);
    }
    const float wscA = (mrA > -1e29f && cta_mA > -1e29f) ? (exp2f(mrA - cta_mA) / kPScaleV) : 0.0f;
    const float wscB = (mrB > -1e29f && cta_mB > -1e29f) ? (exp2f(mrB - cta_mB) / kPScaleV) : 0.0f;

    const size_t idxA = static_cast<size_t>(hA) * split_stride + sp;
    const size_t idxB = static_cast<size_t>(hB) * split_stride + sp;
    if (warp == 0 && c == 0) {
        float cta_lA = 0.0f, cta_lB = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sm.red.red_m[w][g] > -1e29f)     cta_lA += sm.red.red_l[w][g] * exp2f(sm.red.red_m[w][g] - cta_mA);
            if (sm.red.red_m[w][g + 8] > -1e29f) cta_lB += sm.red.red_l[w][g + 8] * exp2f(sm.red.red_m[w][g + 8] - cta_mB);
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

// Kernel 3b: Multi-Row (T=2..16) Verify Split-K TC Kernel (4.0b 2D-VQ K & V)
struct alignas(16) VerifyTcSmemV8 {
    __half k[2][kSplitTile][kSplitLd];
    __half v[2][kSplitTile][kSplitLd];
    float ksig[2][kSplitTile];
    float vsig[2][kSplitTile];
    uint32_t l8_lut[256];
};

__device__ __forceinline__ void flat3_v8_load_tile32(
    __half (&sk)[kSplitTile][kSplitLd], __half (&sv)[kSplitTile][kSplitLd],
    float (&sk_sig)[kSplitTile], float (&sv_sig)[kSplitTile],
    const uint32_t (&l8_lut)[256], const Flat3LayerView& view,
    int kvh, int tile_lo, int sp_end, int sink_tokens, int hot_win_start, int tid) {
    const int pc = tid & 3;
    const int j  = tid >> 2;
    const int d0 = pc * 32;
    const int tok = tile_lo + j;
    const size_t hm_base = static_cast<size_t>(kvh) * view.max_ctx;

    uint4 k0 = make_uint4(0, 0, 0, 0), k1 = make_uint4(0, 0, 0, 0),
          k2 = make_uint4(0, 0, 0, 0), k3 = make_uint4(0, 0, 0, 0);
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0),
          v2 = make_uint4(0, 0, 0, 0), v3 = make_uint4(0, 0, 0, 0);
    if (tok < sp_end) {
        if (tok < sink_tokens && tok < kMaxSinks) {
            const size_t so = (static_cast<size_t>(kvh) * kMaxSinks + tok) * kHeadDim + d0;
            k0 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so +  0));
            k1 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so +  8));
            k2 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 16));
            k3 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 24));
            v0 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so +  0));
            v1 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so +  8));
            v2 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 16));
            v3 = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 24));
            if (pc == 0) { sk_sig[j] = 1.0f; sv_sig[j] = 1.0f; }
        } else if (tok >= hot_win_start) {
            const size_t wo = (static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + d0;
            k0 = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo +  0));
            k1 = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo +  8));
            k2 = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 16));
            k3 = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 24));
            v0 = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo +  0));
            v1 = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo +  8));
            v2 = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 16));
            v3 = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 24));
            if (pc == 0) { sk_sig[j] = 1.0f; sv_sig[j] = 1.0f; }
        } else {
            const size_t slot = hm_base + tok;
            const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(&view.k_q[slot].q[pc * 4]));
            unpack16_u4_vq8_to_u4x4(kraw, l8_lut, k0, k1, k2, k3);
            const uint4 vraw = __ldg(reinterpret_cast<const uint4*>(&view.v_q[slot].q[pc * 4]));
            unpack16_u4_vq8_to_u4x4(vraw, l8_lut, v0, v1, v2, v3);
            if (pc == 0) {
                sk_sig[j] = __half2float(__ldg(&view.k_sig[slot]));
                sv_sig[j] = __half2float(__ldg(&view.v_sig[slot]));
            }
        }
    } else if (pc == 0) {
        sk_sig[j] = 0.0f; sv_sig[j] = 0.0f;
    }
    *reinterpret_cast<uint4*>(&sk[j][d0 +  0]) = k0;
    *reinterpret_cast<uint4*>(&sk[j][d0 +  8]) = k1;
    *reinterpret_cast<uint4*>(&sk[j][d0 + 16]) = k2;
    *reinterpret_cast<uint4*>(&sk[j][d0 + 24]) = k3;
    *reinterpret_cast<uint4*>(&sv[j][d0 +  0]) = v0;
    *reinterpret_cast<uint4*>(&sv[j][d0 +  8]) = v1;
    *reinterpret_cast<uint4*>(&sv[j][d0 + 16]) = v2;
    *reinterpret_cast<uint4*>(&sv[j][d0 + 24]) = v3;
}

template <int kRowTile>
__global__ void __launch_bounds__(128, 2) k_flat3_v8_verify_splitk_tc(
    const float* __restrict__ q, Flat3LayerView view,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, float scale,
    int num_splits, int split_stride, int sink_tokens, int local_window) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ VerifyTcSmemV8 sm;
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
    sm.l8_lut[tid] = kVQ8PairH2[tid];
    sm.l8_lut[tid + 128] = kVQ8PairH2[tid + 128];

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
    flat3_v8_load_tile32(sm.k[0], sm.v[0], sm.ksig[0], sm.vsig[0], sm.l8_lut, view,
                         kvh, sp_start, sp_end, sink_tokens, hot_win_start, tid);

    for (int tile = sp_start; tile < sp_end; tile += kSplitTile) {
        __syncthreads();
        const int nxt = buf ^ 1;
        if (tile + kSplitTile < sp_end) {
            flat3_v8_load_tile32(sm.k[nxt], sm.v[nxt], sm.ksig[nxt], sm.vsig[nxt], sm.l8_lut, view,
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

// Kernel 4: 4-Warp Parallel Split-Reduce + Inverse R^T + Exact Mean Un-Centering
__global__ void __launch_bounds__(128) k_flat3_v8_split_reduce_unrot(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ affine,
    float* __restrict__ out,
    int n_head, int n_kv, int num_splits, int split_stride) {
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
        const int kvh = h / (n_head / n_kv);
        const float4 mv = *reinterpret_cast<const float4*>(affine + static_cast<size_t>(kvh) * kAffineFloatsPerHead + kHeadDim + 4 * lane);
        const size_t qoff = ho * kHeadDim + 4 * lane;
        out[qoff + 0] = fmaf(t0, inv_d, mv.x);
        out[qoff + 1] = fmaf(t1, inv_d, mv.y);
        out[qoff + 2] = fmaf(t2, inv_d, mv.z);
        out[qoff + 3] = fmaf(t3, inv_d, mv.w);
    }
}

inline void launch_write_and_quant(
    float* q, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    const Flat3LayerView& view, const int* d_pos, int T,
    int n_head, int n_kv, int head_dim,
    float eps, float rope_base, bool use_rope, bool kv_stacked,
    const Flat3Params& params, cudaStream_t stream) {
    k_flat3_v8_compute_affine<<<static_cast<unsigned>(n_kv), 128, 0, stream>>>(
        k_in, v_in, k_norm, view.affine, d_pos, T, n_kv, head_dim, eps, use_rope, kv_stacked, params.sink_tokens);
    const dim3 gw(static_cast<unsigned>((q ? n_head : 0) + n_kv), static_cast<unsigned>(T));
    k_flat3_v8_qk_norm_rope_rot_write<<<gw, 32, 0, stream>>>(
        q, k_in, v_in, q_norm, k_norm, view, d_pos,
        T, n_head, n_kv, head_dim, eps, rope_base, use_rope,
        kv_stacked, params.sink_tokens);
}

inline void launch_stage_fp16_rot(
    const Flat3LayerView& view, __half* stage_k, __half* stage_v,
    const int* d_pos, int seg_len, int T, const Flat3Params& params, cudaStream_t stream,
    int start_tok = 0) {
    const int total_pieces = seg_len * view.n_kv * 4;
    const int blks = (total_pieces + 255) / 256;
    if (blks <= 0) return;
    const int eff_win = (params.local_window > 0) ? min(params.local_window, kHotWinCap - 16) : 0;
    k_flat3_v8_stage_fp16_rot<<<static_cast<unsigned>(blks), 256, 0, stream>>>(
        view, stage_k, stage_v, d_pos, T, start_tok, seg_len, params.sink_tokens, eff_win);
}

inline void launch_unrotate_out(float* out, const float* affine, int T, int n_head, int n_kv, cudaStream_t stream) {
    k_flat3_v8_unrotate_out<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 32, 0, stream>>>(
        out, affine, n_head, n_kv);
}

inline void ensure_flat3_v8_smem_carveout() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(tc_detail::k_flat3_v8_warp_splitk_t1<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(tc_detail::k_flat3_v8_verify_splitk_tc<2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(tc_detail::k_flat3_v8_verify_splitk_tc<4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        done = true;
    }
}

inline void launch_decode_splitk_tc(
    const float* q, const Flat3LayerView& view,
    float* part_o, float* part_m, float* part_l,
    float* out, const int* d_pos, int T,
    int n_head, int n_kv, float scale, int num_splits,
    const Flat3Params& params, cudaStream_t stream) {
    ensure_flat3_v8_smem_carveout();
    const int sp = (num_splits >= 1) ? num_splits : 1;
    if (T == 1) {
        tc_detail::k_flat3_v8_warp_splitk_t1<8, 2><<<dim3(static_cast<unsigned>(n_kv), 1u, static_cast<unsigned>(sp)), 256, 0, stream>>>(
            q, view, part_o, part_m, part_l, d_pos, n_head, scale, sp, sp, params.sink_tokens, params.local_window);
    } else if (T == 2) {
        tc_detail::k_flat3_v8_verify_splitk_tc<2><<<dim3(static_cast<unsigned>(n_kv), 1u, static_cast<unsigned>(sp)), 128, 0, stream>>>(
            q, view, part_o, part_m, part_l, d_pos, T, n_head, scale, sp, sp, params.sink_tokens, params.local_window);
    } else {
        tc_detail::k_flat3_v8_verify_splitk_tc<4><<<dim3(static_cast<unsigned>(n_kv), static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(sp)), 128, 0, stream>>>(
            q, view, part_o, part_m, part_l, d_pos, T, n_head, scale, sp, sp, params.sink_tokens, params.local_window);
    }
    k_flat3_v8_split_reduce_unrot<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 128, 0, stream>>>(
        part_o, part_m, part_l, view.affine, out, n_head, n_kv, sp, sp);
}

// ===========================================================================
// PAGED MULTI-STREAM (--parallel 2..64) FLAT3-V8.2 SUPPORT (CUDA-GRAPH SAFE!)
// ===========================================================================

__global__ void __launch_bounds__(128) k_flat3_v8_compute_affine_paged(
    const float* __restrict__ kv_stacked_in,
    const float* __restrict__ k_norm,
    float* __restrict__ affine_all,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_slot_pos,
    int B, int n_kv, int head_dim,
    float eps, bool use_rope, int sink_tokens) {
    const int kvh = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x);

    const int s0 = d_slot_ids[0];
    const int p0 = d_slot_pos[0];
    const bool single_slot_prefill = (B >= 16) && (s0 >= 0) && (p0 == 0) &&
                                     (d_slot_ids[B - 1] == s0) && (d_slot_pos[B - 1] == B - 1);

    if (!single_slot_prefill) {
        for (int row = 0; row < B; ++row) {
            if (d_slot_pos[row] == 0 && d_slot_ids[row] >= 0) {
                float* af = affine_all + (static_cast<size_t>(d_slot_ids[row]) * n_kv + kvh) * kAffineFloatsPerHead;
                af[0 * kHeadDim + c] = 0.0f;
                af[1 * kHeadDim + c] = 0.0f;
            }
        }
        return;
    }

    float* af = affine_all + (static_cast<size_t>(s0) * n_kv + kvh) * kAffineFloatsPerHead;
    const int r0 = (B >= sink_tokens + 16) ? sink_tokens : 0;
    const int r1 = (B > 2048) ? 2048 : B;
    const int span = r1 - r0;
    if (span < 16) {
        af[0 * kHeadDim + c] = 0.0f;
        af[1 * kHeadDim + c] = 0.0f;
        return;
    }
    const int stride = (span > 256) ? (span / 256) : 1;
    const size_t stacked_stride = static_cast<size_t>(2 * n_kv) * static_cast<size_t>(head_dim);
    const float nw = k_norm[c];
    __shared__ float s_wsum[4];
    const int warp = c >> 5;
    const int lane = c & 31;

    float sum_k = 0.0f, sum_v = 0.0f;
    int cnt = 0;
    for (int row = r0; row < r1; row += stride) {
        ++cnt;
        if (!use_rope) {
            const float* kr = kv_stacked_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(kvh) * head_dim;
            const float xk = kr[c];
            float sq = warp_sum(xk * xk);
            if (lane == 0) s_wsum[warp] = sq;
            __syncthreads();
            const float tot_sq = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
            sum_k += xk * rsqrtf(tot_sq * (1.0f / 128.0f) + eps) * nw;
            __syncthreads();
        }
        const float* vr = kv_stacked_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(n_kv + kvh) * head_dim;
        sum_v += vr[c];
    }

    const float inv_n = 1.0f / static_cast<float>(cnt);
    af[0 * kHeadDim + c] = use_rope ? 0.0f : (sum_k * inv_n);
    af[1 * kHeadDim + c] = sum_v * inv_n;
}

__global__ void __launch_bounds__(32) k_flat3_v8_qk_norm_rope_rot_write_paged(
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
    const int kv_h = is_q ? (h / (n_head / n_kv)) : ((q != nullptr) ? (h - n_head) : h);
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

    const float* af = view.affine + (static_cast<size_t>(slot) * n_kv + kv_h) * kAffineFloatsPerHead;
    if (!use_rope) {
        if (!is_q) {
            const float4 mk = *reinterpret_cast<const float4*>(af + 0 * kHeadDim + 4 * lane);
            v0 -= mk.x; v1 -= mk.y; v2 -= mk.z; v3 -= mk.w;
        }
    } else {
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
    quant_store_k8_ls3(v0, v1, v2, v3, lane,
                       &view.paged_k[phys_page].q[kv_h][page_off],
                       &view.paged_k[phys_page].sig[kv_h][page_off]);

    const float* vr = kv_stacked_in + static_cast<size_t>(row) * stacked_stride + static_cast<size_t>(n_kv + kv_h) * head_dim;
    const float4 vv = *reinterpret_cast<const float4*>(vr + 4 * lane);
    const float4 mv = *reinterpret_cast<const float4*>(af + 1 * kHeadDim + 4 * lane);
    float r0 = vv.x - mv.x, r1 = vv.y - mv.y, r2 = vv.z - mv.z, r3 = vv.w - mv.w;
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
    quant_store_k8_ls3(r0, r1, r2, r3, lane,
                       &view.paged_v[phys_page].q[kv_h][page_off],
                       &view.paged_v[phys_page].sig[kv_h][page_off]);
}

__global__ void __launch_bounds__(256) k_flat3_v8_stage_paged_fp16_rot(
    Flat3PagedLayerView view,
    __half* __restrict__ stage_k,
    __half* __restrict__ stage_v,
    const int32_t* __restrict__ d_page_table_slot,
    int slot, int start_tok, int seg_len, int end_tokens, int sink_tokens, int local_window) {
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int pc = tid & 3;
    const int row_idx = tid >> 2;
    if (row_idx >= seg_len * view.n_kv) return;

    const int local_tok = row_idx / view.n_kv;
    const int tok = start_tok + local_tok;
    if (tok >= end_tokens) return;
    const int kvh = row_idx - local_tok * view.n_kv;
    const int d0 = pc * 32;
    const size_t dst_off = static_cast<size_t>(row_idx) * kHeadDim + d0;
    const size_t slot_sink_base = static_cast<size_t>(slot) * view.n_kv * kMaxSinks;
    const size_t slot_win_base  = static_cast<size_t>(slot) * view.n_kv * kHotWinCap;

    if (tok < sink_tokens && tok < kMaxSinks) {
        const size_t so = (slot_sink_base + static_cast<size_t>(kvh) * kMaxSinks + tok) * kHeadDim + d0;
        *reinterpret_cast<uint4*>(stage_k + dst_off +  0) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so +  0));
        *reinterpret_cast<uint4*>(stage_k + dst_off +  8) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so +  8));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 16) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 16));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 24) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_k + so + 24));
        *reinterpret_cast<uint4*>(stage_v + dst_off +  0) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so +  0));
        *reinterpret_cast<uint4*>(stage_v + dst_off +  8) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so +  8));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 16) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 16));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 24) = __ldg(reinterpret_cast<const uint4*>(view.hot_sinks_v + so + 24));
        return;
    }
    if (local_window > 0 && tok >= end_tokens - local_window) {
        const size_t wo = (slot_win_base + static_cast<size_t>(kvh) * kHotWinCap + (tok & kHotWinMask)) * kHeadDim + d0;
        *reinterpret_cast<uint4*>(stage_k + dst_off +  0) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo +  0));
        *reinterpret_cast<uint4*>(stage_k + dst_off +  8) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo +  8));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 16) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 16));
        *reinterpret_cast<uint4*>(stage_k + dst_off + 24) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_k + wo + 24));
        *reinterpret_cast<uint4*>(stage_v + dst_off +  0) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo +  0));
        *reinterpret_cast<uint4*>(stage_v + dst_off +  8) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo +  8));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 16) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 16));
        *reinterpret_cast<uint4*>(stage_v + dst_off + 24) = __ldg(reinterpret_cast<const uint4*>(view.hot_win_v + wo + 24));
        return;
    }

    const int phys = __ldg(&d_page_table_slot[tok >> 6]);
    const int off = tok & 63;
    const __half2 ks2 = __half2half2(__ldg(&view.paged_k[phys].sig[kvh][off]));
    const uint4 kraw = __ldg(reinterpret_cast<const uint4*>(&view.paged_k[phys].q[kvh][off].q[pc * 4]));
    uint4 o0, o1, o2, o3;
    unpack16_u4_vq8_to_u4x4(kraw, kVQ8PairH2, o0, o1, o2, o3);
    *reinterpret_cast<uint4*>(stage_k + dst_off +  0) = scale_u4_h2(o0, ks2);
    *reinterpret_cast<uint4*>(stage_k + dst_off +  8) = scale_u4_h2(o1, ks2);
    *reinterpret_cast<uint4*>(stage_k + dst_off + 16) = scale_u4_h2(o2, ks2);
    *reinterpret_cast<uint4*>(stage_k + dst_off + 24) = scale_u4_h2(o3, ks2);

    const __half2 vs2 = __half2half2(__ldg(&view.paged_v[phys].sig[kvh][off]));
    const uint4 vraw = __ldg(reinterpret_cast<const uint4*>(&view.paged_v[phys].q[kvh][off].q[pc * 4]));
    unpack16_u4_vq8_to_u4x4(vraw, kVQ8PairH2, o0, o1, o2, o3);
    *reinterpret_cast<uint4*>(stage_v + dst_off +  0) = scale_u4_h2(o0, vs2);
    *reinterpret_cast<uint4*>(stage_v + dst_off +  8) = scale_u4_h2(o1, vs2);
    *reinterpret_cast<uint4*>(stage_v + dst_off + 16) = scale_u4_h2(o2, vs2);
    *reinterpret_cast<uint4*>(stage_v + dst_off + 24) = scale_u4_h2(o3, vs2);
}

__global__ void __launch_bounds__(32) k_flat3_v8_unrotate_gate_out(
    float* __restrict__ out, const float* __restrict__ attn_gate,
    const float* __restrict__ affine_slot, int n_head, int n_kv) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t off = (static_cast<size_t>(row) * n_head + h) * kHeadDim + 4 * lane;
    float4 v = *reinterpret_cast<const float4*>(out + off);
    rot_inv_warp128(v.x, v.y, v.z, v.w, lane);
    const int kvh = h / (n_head / n_kv);
    const float4 mv = *reinterpret_cast<const float4*>(affine_slot + static_cast<size_t>(kvh) * kAffineFloatsPerHead + kHeadDim + 4 * lane);
    v.x += mv.x; v.y += mv.y; v.z += mv.z; v.w += mv.w;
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

__device__ __forceinline__ void warp_load16_paged_k8(
    __half (&dst)[kWarpTile][kLd], float (&dst_sig)[kWarpTile],
    const uint32_t (&l8_lut)[256],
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
        const int phys = __ldg(&pt_slot[tile_lo >> 6]);
        const K4Row* pq = &pages[phys].q[kvh][in_page];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int j = j0 + p * 8;
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(&pq[j].q[pc * 4]));
            uint4 o0, o1, o2, o3;
            unpack16_u4_vq8_to_u4x4(raw, l8_lut, o0, o1, o2, o3);
            *reinterpret_cast<uint4*>(&dst[j][d0 +  0]) = o0;
            *reinterpret_cast<uint4*>(&dst[j][d0 +  8]) = o1;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 16]) = o2;
            *reinterpret_cast<uint4*>(&dst[j][d0 + 24]) = o3;
        }
        if (lane < kWarpTile) dst_sig[lane] = __half2float(__ldg(&pages[phys].sig[kvh][in_page + lane]));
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
                unpack16_u4_vq8_to_u4x4(raw, l8_lut, o0, o1, o2, o3);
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

template <int kWarps, int kMinBlocks>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks) k_flat3_v8_paged_splitk_t1_batch(
    const float* __restrict__ q, Flat3PagedLayerView view,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_slot_pos,
    const int32_t* __restrict__ d_page_tables, int max_pages_per_slot,
    int n_head, float scale, int num_splits, int split_stride,
    int sink_tokens, int local_window) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ WarpSplitSmemV8<kWarps> sm;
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

    sm.l8_lut[tid] = kVQ8PairH2[tid];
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

    const float scale_log2e = scale * 1.4426950408889634f;
    {
        const int qr = tid >> 4;
        const int qc = (tid & 15) * 8;
        const float* qsrc = q + (static_cast<size_t>(b) * n_head + kvh * 16 + qr) * kHeadDim + qc;
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(qsrc + 0));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(qsrc + 4));
        *reinterpret_cast<uint4*>(&sm.q[qr][qc]) = make_uint4(
            pack_h2(f0.x * scale_log2e, f0.y * scale_log2e),
            pack_h2(f0.z * scale_log2e, f0.w * scale_log2e),
            pack_h2(f1.x * scale_log2e, f1.y * scale_log2e),
            pack_h2(f1.z * scale_log2e, f1.w * scale_log2e));
    }
    __syncthreads();

    const int q_ld_r = lane & 15;
    const int q_ld_c = ((lane >> 4) & 1) * 8;

    float sink_mA = -1e30f, sink_mB = -1e30f;
    if (n_sink > 0) {
        float scs[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t qf[4], bq[4];
            ldsm_x4(qf, &sm.q[q_ld_r][d * 16 + q_ld_c]);
            ldsm_x4(bq, &sm.kv[0][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(scs[0], qf, bq[0], bq[1]);
            if (n_sink > 8) mma_f16_f32_m16n8k16(scs[1], qf, bq[2], bq[3]);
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
            uint32_t qf[4], bq[4];
            ldsm_x4(qf, &sm.q[q_ld_r][d * 16 + q_ld_c]);
            ldsm_x4(bq, &sm.kv[1][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(scr[0], qf, bq[0], bq[1]);
            mma_f16_f32_m16n8k16(scr[1], qf, bq[2], bq[3]);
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

    bool has_pf_k = false;
    float pf_ksig = 0.0f;

    for (int tile = w_start; tile < w_end; tile += kWarpTile) {
        if (has_pf_k) {
            asm volatile("cp.async.wait_all;\n" ::: "memory");
            if (lane < kWarpTile) sm.sig[warp][lane] = pf_ksig;
            __syncwarp();
            warp_unpack16_k8_from_raw(sm.kv[warp], sm.raw_u4[warp], sm.l8_lut, lane);
            has_pf_k = false;
        } else {
            warp_load16_paged_k8(sm.kv[warp], sm.sig[warp], sm.l8_lut, view.paged_k, pt_slot,
                                 sinks_k_slot, win_k_slot, kvh, tile, w_end, sink_tokens, hot_win_start, lane);
        }
        __syncwarp();

        float sc[2][4] = {};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t qf[4], bq[4];
            ldsm_x4(qf, &sm.q[q_ld_r][d * 16 + q_ld_c]);
            ldsm_x4(bq, &sm.kv[warp][8 * (lane >> 4) + (lane & 7)][d * 16 + ((lane >> 3) & 1) * 8]);
            mma_f16_f32_m16n8k16(sc[0], qf, bq[0], bq[1]);
            mma_f16_f32_m16n8k16(sc[1], qf, bq[2], bq[3]);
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

        const bool v_pure_cold = (tile >= sink_tokens) && (tile + kWarpTile <= hot_win_start) && (tile + kWarpTile <= w_end);
        if (v_pure_cold) {
            const int phys = __ldg(&pt_slot[tile >> 6]);
            const int in_page = tile & 63;
            const uint4* vsrc_u4 = reinterpret_cast<const uint4*>(&view.paged_v[phys].q[kvh][in_page]);
            const uint32_t d0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.raw_u4[warp][lane]));
            const uint32_t d1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.raw_u4[warp][32 + lane]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d0), "l"(vsrc_u4 + lane));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d1), "l"(vsrc_u4 + 32 + lane));
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            if (lane < kWarpTile) sm.sig[warp][lane] = __half2float(__ldg(&view.paged_v[phys].sig[kvh][in_page + lane]));
            __syncwarp();
        } else {
            __syncwarp();
            warp_load16_paged_k8(sm.kv[warp], sm.sig[warp], sm.l8_lut, view.paged_v, pt_slot,
                                 sinks_v_slot, win_v_slot, kvh, tile, w_end, sink_tokens, hot_win_start, lane);
            __syncwarp();
        }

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

        if (v_pure_cold) {
            asm volatile("cp.async.wait_all;\n" ::: "memory");
            __syncwarp();
            warp_unpack16_k8_from_raw(sm.kv[warp], sm.raw_u4[warp], sm.l8_lut, lane);
            __syncwarp();
        }

        const int nxt_tile = tile + kWarpTile;
        if (nxt_tile >= sink_tokens && nxt_tile + kWarpTile <= hot_win_start && nxt_tile + kWarpTile <= w_end) {
            const int n_phys = __ldg(&pt_slot[nxt_tile >> 6]);
            const int n_off = nxt_tile & 63;
            const uint4* src_u4 = reinterpret_cast<const uint4*>(&view.paged_k[n_phys].q[kvh][n_off]);
            const uint32_t d0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.raw_u4[warp][lane]));
            const uint32_t d1 = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.raw_u4[warp][32 + lane]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d0), "l"(src_u4 + lane));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d1), "l"(src_u4 + 32 + lane));
            asm volatile("cp.async.commit_group;\n" ::: "memory");
            if (lane < kWarpTile) pf_ksig = __half2float(__ldg(&view.paged_k[n_phys].sig[kvh][n_off + lane]));
            has_pf_k = true;
        }

#pragma unroll
        for (int np = 0; np < 8; ++np) {
            uint32_t bv[4];
            ldsm_x4_t(bv, &sm.kv[warp][lane & 15][np * 16 + (lane >> 4) * 8]);
            mma_f16_f32_m16n8k16(acc[2 * np + 0], a, bv[0], bv[1]);
            mma_f16_f32_m16n8k16(acc[2 * np + 1], a, bv[2], bv[3]);
        }
        __syncwarp();
    }

    if (has_pf_k) {
        asm volatile("cp.async.wait_all;\n" ::: "memory");
    }
    __syncthreads();

    lrA += __shfl_xor_sync(0xffffffffu, lrA, 1); lrA += __shfl_xor_sync(0xffffffffu, lrA, 2);
    lrB += __shfl_xor_sync(0xffffffffu, lrB, 1); lrB += __shfl_xor_sync(0xffffffffu, lrB, 2);
    if (c == 0) {
        sm.red.red_m[warp][g]     = (mrA > -1e29f) ? mrA : -1e30f;
        sm.red.red_l[warp][g]     = (mrA > -1e29f) ? lrA : 0.0f;
        sm.red.red_m[warp][g + 8] = (mrB > -1e29f) ? mrB : -1e30f;
        sm.red.red_l[warp][g + 8] = (mrB > -1e29f) ? lrB : 0.0f;
    }
    __syncthreads();

    float cta_mA = -1e30f, cta_mB = -1e30f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        cta_mA = fmaxf(cta_mA, sm.red.red_m[w][g]);
        cta_mB = fmaxf(cta_mB, sm.red.red_m[w][g + 8]);
    }
    const float wscA = (mrA > -1e29f && cta_mA > -1e29f) ? (exp2f(mrA - cta_mA) / kPScaleV) : 0.0f;
    const float wscB = (mrB > -1e29f && cta_mB > -1e29f) ? (exp2f(mrB - cta_mB) / kPScaleV) : 0.0f;

    if (warp == 0 && c == 0) {
        float cta_lA = 0.0f, cta_lB = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sm.red.red_m[w][g] > -1e29f)     cta_lA += sm.red.red_l[w][g] * exp2f(sm.red.red_m[w][g] - cta_mA);
            if (sm.red.red_m[w][g + 8] > -1e29f) cta_lB += sm.red.red_l[w][g + 8] * exp2f(sm.red.red_m[w][g + 8] - cta_mB);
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

__global__ void __launch_bounds__(128) k_flat3_v8_paged_split_reduce_unrot_gate(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ attn_gate,
    const float* __restrict__ affine_all,
    float* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_slot_pos,
    int n_head, int n_kv, int num_splits, int split_stride) {
    const int h = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t ho = static_cast<size_t>(row) * n_head + h;
    const int slot = d_slot_ids[row];
    if (slot < 0 || d_slot_pos[row] < 0) {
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
        const int kvh = h / (n_head / n_kv);
        const float4 mv = *reinterpret_cast<const float4*>(affine_all + (static_cast<size_t>(slot) * n_kv + kvh) * kAffineFloatsPerHead + kHeadDim + 4 * lane);
        t0 = fmaf(t0, inv_d, mv.x);
        t1 = fmaf(t1, inv_d, mv.y);
        t2 = fmaf(t2, inv_d, mv.z);
        t3 = fmaf(t3, inv_d, mv.w);

        const size_t qoff = ho * kHeadDim + 4 * lane;
        if (attn_gate != nullptr) {
            const float4 g = *reinterpret_cast<const float4*>(attn_gate + qoff);
            t0 *= 1.0f / (1.0f + expf(-g.x));
            t1 *= 1.0f / (1.0f + expf(-g.y));
            t2 *= 1.0f / (1.0f + expf(-g.z));
            t3 *= 1.0f / (1.0f + expf(-g.w));
        }
        out[qoff + 0] = t0; out[qoff + 1] = t1; out[qoff + 2] = t2; out[qoff + 3] = t3;
    }
}

inline void ensure_flat3_v8_paged_smem_carveout() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(tc_detail::k_flat3_v8_paged_splitk_t1_batch<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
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
    k_flat3_v8_compute_affine_paged<<<static_cast<unsigned>(n_kv), 128, 0, stream>>>(
        kv_stacked_in, k_norm, view.affine, d_slot_ids, d_slot_pos,
        B, n_kv, head_dim, eps, use_rope, params.sink_tokens);
    const dim3 gw(static_cast<unsigned>((q ? n_head : 0) + n_kv), static_cast<unsigned>(B));
    k_flat3_v8_qk_norm_rope_rot_write_paged<<<gw, 32, 0, stream>>>(
        q, kv_stacked_in, q_norm, k_norm, view,
        d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot,
        B, n_head, n_kv, head_dim, eps, rope_base, use_rope, params.sink_tokens);
}

inline void launch_stage_paged_fp16_rot(
    const Flat3PagedLayerView& view, __half* stage_k, __half* stage_v,
    const int32_t* d_page_table_slot, int slot, int seg_len, int end_tokens,
    const Flat3Params& params, cudaStream_t stream, int start_tok = 0) {
    const int total_pieces = seg_len * view.n_kv * 4;
    const int blks = (total_pieces + 255) / 256;
    if (blks <= 0) return;
    const int eff_win = (params.local_window > 0) ? min(params.local_window, kHotWinCap - 16) : 0;
    k_flat3_v8_stage_paged_fp16_rot<<<static_cast<unsigned>(blks), 256, 0, stream>>>(
        view, stage_k, stage_v, d_page_table_slot, slot, start_tok, seg_len, end_tokens, params.sink_tokens, eff_win);
}

inline void launch_unrotate_gate_out(
    float* out, const float* attn_gate, const float* affine_slot,
    int T, int n_head, int n_kv, cudaStream_t stream) {
    k_flat3_v8_unrotate_gate_out<<<dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(T)), 32, 0, stream>>>(
        out, attn_gate, affine_slot, n_head, n_kv);
}

inline void launch_paged_decode_splitk_tc(
    const float* q, const Flat3PagedLayerView& view,
    float* part_o, float* part_m, float* part_l,
    const float* attn_gate, float* out,
    const int32_t* d_slot_ids, const int32_t* d_slot_pos,
    const int32_t* d_page_tables, int max_pages_per_slot,
    int B, int n_head, int n_kv, float scale, int num_splits,
    int sink_tokens, int local_window, cudaStream_t stream) {
    ensure_flat3_v8_paged_smem_carveout();
    const int sp = (num_splits >= 1) ? num_splits : 1;
    tc_detail::k_flat3_v8_paged_splitk_t1_batch<8, 2><<<
        dim3(static_cast<unsigned>(n_kv), static_cast<unsigned>(B), static_cast<unsigned>(sp)),
        256, 0, stream>>>(
        q, view, part_o, part_m, part_l,
        d_slot_ids, d_slot_pos, d_page_tables, max_pages_per_slot,
        n_head, scale, sp, sp, sink_tokens, local_window);
    k_flat3_v8_paged_split_reduce_unrot_gate<<<
        dim3(static_cast<unsigned>(n_head), static_cast<unsigned>(B)), 128, 0, stream>>>(
        part_o, part_m, part_l, attn_gate, view.affine, out, d_slot_ids, d_slot_pos, n_head, n_kv, sp, sp);
}

} // namespace strata::glimmer::flat3
