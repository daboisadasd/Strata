#pragma once
// engine/src/nemochonk/ncx/ncx_flat3.cuh
// Flat3-v8.2 (Centered 4.0-bit Polar-Ring 2D-VQ + Turbo-Hadamard) for NemoChonk DSA_MQA
// Geometry: NoPE, n_heads=16, n_kv=1, head_dim=256 (two 128-dim Flat3 halves per token).
// Memory: 128 B codes/tok (K) + 128 B codes/tok (V) + 8 B half2 scales = 264 B/layer/tok!
// At 512K (524,288 tok) x 8 DSA layers: 1.031 GiB KV (vs 4.00 GiB BF16, 2.125 GiB Q8_0, 1.125 GiB Q4_0)!
// Hot lossless BF16 buffers: 16 sink tokens + 240 recent-window tokens (~276 KB/layer = 2.15 MiB total).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace ncx::flat3 {

constexpr int kHalfDim = 128;
constexpr int kHeadDim = 256;
constexpr int kMaxSinks = 16;
constexpr int kHotWinCap = 256;
constexpr int kHotWinMask = kHotWinCap - 1;
constexpr int kHotKeepWin = 240;
constexpr int kMuSampleMax = 2048;

struct alignas(16) K4Row { uint32_t q[16]; }; // 64 B = 64 x 8-bit 2D-VQ codes (128 dims)
static_assert(sizeof(K4Row) == 64, "K4Row must be 64 bytes");

#ifdef NCX_FLAT3_IMPL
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

// Exact NemoChonk Flat3 layer state (264 B/tok KV: codes in d.kc/d.vc at 128 B/tok each,
// scales + lossless BF16 hot sinks/window + exact NoPE mean-centering vectors here).
#endif // NCX_FLAT3_IMPL (tables)

struct Flat3LayerState {
    __nv_bfloat16* k_sink   = nullptr; // [16 * 256]
    __nv_bfloat16* v_sink   = nullptr; // [16 * 256]
    __nv_bfloat16* k_win    = nullptr; // [256 * 256] ring indexed by (pos & 255)
    __nv_bfloat16* v_win    = nullptr; // [256 * 256]
    __half2*       k_sig    = nullptr; // [max_ctx] (.x = lo half, .y = hi half)
    __half2*       v_sig    = nullptr; // [max_ctx]
    float*         mu_k     = nullptr; // [256]
    float*         mu_v     = nullptr; // [256]
    int32_t*       mu_lock  = nullptr; // [1] 0=unlocked, 1=locked
    int            max_ctx  = 0;

    bool init(int ctx_max, size_t* bytes_acc = nullptr) {
        max_ctx = ctx_max;
        auto alloc_b = [&](void** p, size_t nbytes) -> bool {
            if (cudaMalloc(p, nbytes) != cudaSuccess) return false;
            if (cudaMemset(*p, 0, nbytes) != cudaSuccess) return false;
            if (bytes_acc) *bytes_acc += nbytes;
            return true;
        };
        const size_t sink_b = (size_t)kMaxSinks * kHeadDim * sizeof(__nv_bfloat16);
        const size_t win_b  = (size_t)kHotWinCap * kHeadDim * sizeof(__nv_bfloat16);
        const size_t sig_b  = (size_t)max_ctx * sizeof(__half2);
        const size_t mu_b   = (size_t)kHeadDim * sizeof(float);
        return alloc_b((void**)&k_sink, sink_b) &&
               alloc_b((void**)&v_sink, sink_b) &&
               alloc_b((void**)&k_win,  win_b)  &&
               alloc_b((void**)&v_win,  win_b)  &&
               alloc_b((void**)&k_sig,  sig_b)  &&
               alloc_b((void**)&v_sig,  sig_b)  &&
               alloc_b((void**)&mu_k,   mu_b)   &&
               alloc_b((void**)&mu_v,   mu_b)   &&
               alloc_b((void**)&mu_lock, sizeof(int32_t));
    }

    void reset_async(cudaStream_t st) {
        if (!mu_lock) return;
        (void)cudaMemsetAsync(mu_k, 0, (size_t)kHeadDim * sizeof(float), st);
        (void)cudaMemsetAsync(mu_v, 0, (size_t)kHeadDim * sizeof(float), st);
        (void)cudaMemsetAsync(mu_lock, 0, sizeof(int32_t), st);
    }

    void free_gpu() {
        if (k_sink)  (void)cudaFree(k_sink);
        if (v_sink)  (void)cudaFree(v_sink);
        if (k_win)   (void)cudaFree(k_win);
        if (v_win)   (void)cudaFree(v_win);
        if (k_sig)   (void)cudaFree(k_sig);
        if (v_sig)   (void)cudaFree(v_sig);
        if (mu_k)    (void)cudaFree(mu_k);
        if (mu_v)    (void)cudaFree(mu_v);
        if (mu_lock) (void)cudaFree(mu_lock);
        k_sink = v_sink = k_win = v_win = nullptr;
        k_sig = v_sig = nullptr;
        mu_k = mu_v = nullptr;
        mu_lock = nullptr;
    }
};

#ifdef NCX_FLAT3_IMPL
static inline __device__ __forceinline__ float b2f(__nv_bfloat16 x) { return __bfloat162float(x); }
static inline __device__ __forceinline__ float2 b2_to_f2(uint32_t b) {
    __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&b);
    return __bfloat1622float2(v);
}
static inline __device__ __forceinline__ uint32_t f2_to_b2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Step 1: Lock exact mean-centering vectors (mu_k, mu_v) on the first append reaching pos >= 256,
//         then encode the buffered [16..min(pos_start, 256)) tokens from lossless k_win/v_win!
// Launched with 1 block of 256 threads (1 thread per dim d=0..255).
__global__ void k_flat3_lock_mu(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ k_win,
    const __nv_bfloat16* __restrict__ v_win,
    float* __restrict__ mu_k,
    float* __restrict__ mu_v,
    int32_t* __restrict__ mu_lock,
    int pos_start, int T) {
    if (*mu_lock != 0) return;
    const int d = threadIdx.x; // 0..255
    const int hi = min(pos_start + T, kMaxSinks + kMuSampleMax);
    const int cnt = hi - kMaxSinks;
    if (cnt <= 0) return;
    float sk = 0.0f, sv = 0.0f;
    for (int p = kMaxSinks; p < hi; ++p) {
        if (p < pos_start) {
            sk += b2f(k_win[(size_t)(p & kHotWinMask) * kHeadDim + d]);
            sv += b2f(v_win[(size_t)(p & kHotWinMask) * kHeadDim + d]);
        } else {
            const int ti = p - pos_start;
            sk += b2f(k_in[(size_t)ti * kHeadDim + d]);
            sv += b2f(v_in[(size_t)ti * kHeadDim + d]);
        }
    }
    const float inv = 1.0f / (float)cnt;
    mu_k[d] = sk * inv;
    mu_v[d] = sv * inv;
    __syncthreads();
    if (d == 0) *mu_lock = 1;
}

// Step 2: Backfill tokens [16..pos_start) from lossless k_win/v_win into Flat3 right after lock.
// Grid: (pos_start - 16) blocks, 64 threads/block (warp 0 = lo[0:128], warp 1 = hi[128:256]).
__global__ void k_flat3_encode_from_win(
    const __nv_bfloat16* __restrict__ k_win,
    const __nv_bfloat16* __restrict__ v_win,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    uint8_t* __restrict__ k_codes,
    uint8_t* __restrict__ v_codes,
    __half2* __restrict__ k_sig,
    __half2* __restrict__ v_sig,
    int p_begin, int p_end) {
    const int p = p_begin + blockIdx.x;
    if (p >= p_end) return;
    const int half = threadIdx.x >> 5;  // 0 or 1
    const int lane = threadIdx.x & 31;  // 0..31
    const int d0 = half * 128 + lane * 4;
    const int win_off = (p & kHotWinMask) * kHeadDim + d0;
    const uint2 kb = *reinterpret_cast<const uint2*>(k_win + win_off);
    const uint2 vb = *reinterpret_cast<const uint2*>(v_win + win_off);
    const float2 k01 = b2_to_f2(kb.x), k23 = b2_to_f2(kb.y);
    const float2 v01 = b2_to_f2(vb.x), v23 = b2_to_f2(vb.y);
    const float4 mk = *reinterpret_cast<const float4*>(mu_k + d0);
    const float4 mv = *reinterpret_cast<const float4*>(mu_v + d0);

    float kx0 = k01.x - mk.x, kx1 = k01.y - mk.y, kx2 = k23.x - mk.z, kx3 = k23.y - mk.w;
    float vx0 = v01.x - mv.x, vx1 = v01.y - mv.y, vx2 = v23.x - mv.z, vx3 = v23.y - mv.w;
    rot_fwd_warp128(kx0, kx1, kx2, kx3, lane);
    rot_fwd_warp128(vx0, vx1, vx2, vx3, lane);

    __half ks_h, vs_h;
    K4Row* dk = reinterpret_cast<K4Row*>(k_codes + (size_t)p * 128 + half * 64);
    K4Row* dv = reinterpret_cast<K4Row*>(v_codes + (size_t)p * 128 + half * 64);
    quant_store_k8_ls3(kx0, kx1, kx2, kx3, lane, dk, &ks_h);
    quant_store_k8_ls3(vx0, vx1, vx2, vx3, lane, dv, &vs_h);
    if (lane == 0) {
        if (half == 0) { k_sig[p].x = ks_h; v_sig[p].x = vs_h; }
        else           { k_sig[p].y = ks_h; v_sig[p].y = vs_h; }
    }
}

// Step 3: Append new tokens [pos_start..pos_start+T) to hot sink/win buffers and Flat3 storage.
// Grid: T blocks, 64 threads/block (warp 0 = lo[0:128], warp 1 = hi[128:256]).
__global__ void k_flat3_append_new(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_sink,
    __nv_bfloat16* __restrict__ v_sink,
    __nv_bfloat16* __restrict__ k_win,
    __nv_bfloat16* __restrict__ v_win,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    const int32_t* __restrict__ mu_lock,
    uint8_t* __restrict__ k_codes,
    uint8_t* __restrict__ v_codes,
    __half2* __restrict__ k_sig,
    __half2* __restrict__ v_sig,
    int pos_start, int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int p = pos_start + t;
    const int half = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = half * 128 + lane * 4;

    const uint2 kb = *reinterpret_cast<const uint2*>(k_in + (size_t)t * kHeadDim + d0);
    const uint2 vb = *reinterpret_cast<const uint2*>(v_in + (size_t)t * kHeadDim + d0);
    if (p < kMaxSinks) {
        *reinterpret_cast<uint2*>(k_sink + (size_t)p * kHeadDim + d0) = kb;
        *reinterpret_cast<uint2*>(v_sink + (size_t)p * kHeadDim + d0) = vb;
    }
    *reinterpret_cast<uint2*>(k_win + (size_t)(p & kHotWinMask) * kHeadDim + d0) = kb;
    *reinterpret_cast<uint2*>(v_win + (size_t)(p & kHotWinMask) * kHeadDim + d0) = vb;

    if (p < kMaxSinks || *mu_lock == 0) return;

    const float2 k01 = b2_to_f2(kb.x), k23 = b2_to_f2(kb.y);
    const float2 v01 = b2_to_f2(vb.x), v23 = b2_to_f2(vb.y);
    const float4 mk = *reinterpret_cast<const float4*>(mu_k + d0);
    const float4 mv = *reinterpret_cast<const float4*>(mu_v + d0);

    float kx0 = k01.x - mk.x, kx1 = k01.y - mk.y, kx2 = k23.x - mk.z, kx3 = k23.y - mk.w;
    float vx0 = v01.x - mv.x, vx1 = v01.y - mv.y, vx2 = v23.x - mv.z, vx3 = v23.y - mv.w;
    rot_fwd_warp128(kx0, kx1, kx2, kx3, lane);
    rot_fwd_warp128(vx0, vx1, vx2, vx3, lane);

    __half ks_h, vs_h;
    K4Row* dk = reinterpret_cast<K4Row*>(k_codes + (size_t)p * 128 + half * 64);
    K4Row* dv = reinterpret_cast<K4Row*>(v_codes + (size_t)p * 128 + half * 64);
    quant_store_k8_ls3(kx0, kx1, kx2, kx3, lane, dk, &ks_h);
    quant_store_k8_ls3(vx0, vx1, vx2, vx3, lane, dv, &vs_h);
    if (lane == 0) {
        if (half == 0) { k_sig[p].x = ks_h; v_sig[p].x = vs_h; }
        else           { k_sig[p].y = ks_h; v_sig[p].y = vs_h; }
    }
}

inline void launch_flat3_append(
    const __nv_bfloat16* k, const __nv_bfloat16* v,
    void* k_codes, void* v_codes,
    Flat3LayerState* f3, int pos_start, int T, cudaStream_t st) {
    if (T <= 0 || !f3) return;
    // When crossing pos == 256 for the first time, compute mu BEFORE overwriting k_win!
    if (pos_start + T >= kHotWinCap && pos_start < kHotWinCap) {
        k_flat3_lock_mu<<<1, 256, 0, st>>>(
            k, v, f3->k_win, f3->v_win, f3->mu_k, f3->mu_v, f3->mu_lock, pos_start, T);
        if (pos_start > kMaxSinks) {
            k_flat3_encode_from_win<<<pos_start - kMaxSinks, 64, 0, st>>>(
                f3->k_win, f3->v_win, f3->mu_k, f3->mu_v,
                static_cast<uint8_t*>(k_codes), static_cast<uint8_t*>(v_codes),
                f3->k_sig, f3->v_sig, kMaxSinks, pos_start);
        }
    }
    k_flat3_append_new<<<T, 64, 0, st>>>(
        k, v, f3->k_sink, f3->v_sink, f3->k_win, f3->v_win,
        f3->mu_k, f3->mu_v, f3->mu_lock,
        static_cast<uint8_t*>(k_codes), static_cast<uint8_t*>(v_codes),
        f3->k_sig, f3->v_sig, pos_start, T);
}

// ============================================================================
// Flat3-v8.2 MQA-16 (head_dim=256) Sparse/Dense Attention Kernel
// Exact mathematical parity:
//   * Hot tokens (sink 0..15 + recent 240): raw BF16 dot(Q, K) - dot(Q, mu_K), O_hot += p * V
//   * Cold tokens (Flat3-v8.2 4.0b 2D-VQ):  dot(R*Q, R*(K-mu_K)), O_rot += p * R*(V-mu_V)
//   * Output: R^T(O_rot) + O_hot + l_rot * mu_V  (split-K merges via stock k_mqa_attn_merge!)
// ============================================================================
__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16_flat3(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_codes,
    const uint8_t* __restrict__ v_codes,
    const __nv_bfloat16* __restrict__ k_sink,
    const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_win,
    const __nv_bfloat16* __restrict__ v_win,
    const __half2* __restrict__ k_sig,
    const __half2* __restrict__ v_sig,
    const float* __restrict__ mu_k,
    const float* __restrict__ mu_v,
    const int32_t* __restrict__ mu_lock,
    const int32_t* __restrict__ sparse_idx,
    int topk,
    __nv_bfloat16* __restrict__ direct_out,
    float* __restrict__ partial_out,
    float* __restrict__ partial_ml,
    int pos_start, int T_total, int n_heads, int n_splits) {
    const int n_hg = n_heads >> 4;
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;  // 0..511
    const int wid  = tid >> 5;     // 0..15 (1 warp per Q head)
    const int lane = tid & 31;     // 0..31 (4 lo dims + 4 hi dims per lane)
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len     = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk      = (kv_len + n_splits - 1) / n_splits;
    const int i0         = sp * chunk;
    const int i1         = min(i0 + chunk, kv_len);
    const int written_hi = pos_start + T_total;
    const int hot_min    = max(kMaxSinks, written_hi - kHotKeepWin);
    const int locked     = *mu_lock;

    // 1 KiB SMEM codebook LUT (zero bank conflicts, reused across all 16 warps!)
    __shared__ uint32_t s_vq8[256];
    // Tile of 8 KV tokens shared across all 16 query heads:
    //   cold: 128 B = 8 x uint4; hot: 512 B = 32 x uint4
    __shared__ uint4   s_k[8][32];
    __shared__ uint4   s_v[8][32];
    __shared__ __half2 s_ksig[8];
    __shared__ __half2 s_vsig[8];
    __shared__ int     s_pos[8];
    __shared__ int     s_hot[8];

    if (tid < 256) s_vq8[tid] = kVQ8PairH2[tid];

    // Load Q (lo[0:128] = lane*4, hi[128:256] = 128 + lane*4)
    const float scale = 1.0f / 16.0f;
    const uint2 qbl = __ldg(reinterpret_cast<const uint2*>(q + (int64_t)th * kHeadDim + lane * 4));
    const uint2 qbh = __ldg(reinterpret_cast<const uint2*>(q + (int64_t)th * kHeadDim + 128 + lane * 4));
    const float2 ql01 = b2_to_f2(qbl.x), ql23 = b2_to_f2(qbl.y);
    const float2 qh01 = b2_to_f2(qbh.x), qh23 = b2_to_f2(qbh.y);
    const float ql0 = ql01.x * scale, ql1 = ql01.y * scale, ql2 = ql23.x * scale, ql3 = ql23.y * scale;
    const float qh0 = qh01.x * scale, qh1 = qh01.y * scale, qh2 = qh23.x * scale, qh3 = qh23.y * scale;

    float qrl0 = ql0, qrl1 = ql1, qrl2 = ql2, qrl3 = ql3;
    float qrh0 = qh0, qrh1 = qh1, qrh2 = qh2, qrh3 = qh3;
    rot_fwd_warp128(qrl0, qrl1, qrl2, qrl3, lane);
    rot_fwd_warp128(qrh0, qrh1, qrh2, qrh3, lane);

    const float4 mkl = __ldg(reinterpret_cast<const float4*>(mu_k + lane * 4));
    const float4 mkh = __ldg(reinterpret_cast<const float4*>(mu_k + 128 + lane * 4));
    const float q_dot_muk = locked ? warp_sum(
        ql0 * mkl.x + ql1 * mkl.y + ql2 * mkl.z + ql3 * mkl.w +
        qh0 * mkh.x + qh1 * mkh.y + qh2 * mkh.z + qh3 * mkh.w) : 0.0f;

    __syncthreads();

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float l_rot = 0.0f;
    float orl0 = 0.0f, orl1 = 0.0f, orl2 = 0.0f, orl3 = 0.0f;
    float orh0 = 0.0f, orh1 = 0.0f, orh2 = 0.0f, orh3 = 0.0f;
    float ohl0 = 0.0f, ohl1 = 0.0f, ohl2 = 0.0f, ohl3 = 0.0f;
    float ohh0 = 0.0f, ohh1 = 0.0f, ohh2 = 0.0f, ohh3 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;        // 0 = K, 1 = V
    const int ld_tk       = (tid >> 5) & 7;  // 0..7
    const int ld_u4       = tid & 31;        // 0..31

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int kp = -1;
        int hot = 0;
        if (ld_tk < cnt) {
            kp = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
            if (kp >= 0) hot = (!locked || kp < kMaxSinks || (kp >= hot_min && kp < written_hi)) ? 1 : 0;
        }
        if (is_v_loader == 0 && ld_u4 == 0 && ld_tk < cnt) {
            s_pos[ld_tk] = kp;
            s_hot[ld_tk] = hot;
            if (kp >= 0 && !hot) {
                s_ksig[ld_tk] = __ldg(k_sig + kp);
                s_vsig[ld_tk] = __ldg(v_sig + kp);
            }
        }
        if (kp >= 0) {
            if (hot) {
                const __nv_bfloat16* src = is_v_loader
                    ? ((kp < kMaxSinks) ? (v_sink + (size_t)kp * kHeadDim) : (v_win + (size_t)(kp & kHotWinMask) * kHeadDim))
                    : ((kp < kMaxSinks) ? (k_sink + (size_t)kp * kHeadDim) : (k_win + (size_t)(kp & kHotWinMask) * kHeadDim));
                const uint4 val = __ldg(reinterpret_cast<const uint4*>(src) + ld_u4);
                if (!is_v_loader) s_k[ld_tk][ld_u4] = val;
                else              s_v[ld_tk][ld_u4] = val;
            } else if (ld_u4 < 8) {
                const uint8_t* src = (is_v_loader ? v_codes : k_codes) + (size_t)kp * 128;
                const uint4 val = __ldg(reinterpret_cast<const uint4*>(src) + ld_u4);
                if (!is_v_loader) s_k[ld_tk][ld_u4] = val;
                else              s_v[ld_tk][ld_u4] = val;
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            if (s_pos[tk] < 0) continue;
            if (s_hot[tk]) {
                const uint2 kbl = reinterpret_cast<const uint2*>(s_k[tk])[lane];
                const uint2 kbh = reinterpret_cast<const uint2*>(s_k[tk])[32 + lane];
                const float2 kl01 = b2_to_f2(kbl.x), kl23 = b2_to_f2(kbl.y);
                const float2 kh01 = b2_to_f2(kbh.x), kh23 = b2_to_f2(kbh.y);
                const float qk = warp_sum(
                    ql0 * kl01.x + ql1 * kl01.y + ql2 * kl23.x + ql3 * kl23.y +
                    qh0 * kh01.x + qh1 * kh01.y + qh2 * kh23.x + qh3 * kh23.y) - q_dot_muk;

                const float new_max = fmaxf(m_max, qk);
                const float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
                const float p       = __expf(qk - new_max);

                const uint2 vbl = reinterpret_cast<const uint2*>(s_v[tk])[lane];
                const uint2 vbh = reinterpret_cast<const uint2*>(s_v[tk])[32 + lane];
                const float2 vl01 = b2_to_f2(vbl.x), vl23 = b2_to_f2(vbl.y);
                const float2 vh01 = b2_to_f2(vbh.x), vh23 = b2_to_f2(vbh.y);

                orl0 *= alpha; orl1 *= alpha; orl2 *= alpha; orl3 *= alpha;
                orh0 *= alpha; orh1 *= alpha; orh2 *= alpha; orh3 *= alpha;
                ohl0 = fmaf(ohl0, alpha, p * vl01.x); ohl1 = fmaf(ohl1, alpha, p * vl01.y);
                ohl2 = fmaf(ohl2, alpha, p * vl23.x); ohl3 = fmaf(ohl3, alpha, p * vl23.y);
                ohh0 = fmaf(ohh0, alpha, p * vh01.x); ohh1 = fmaf(ohh1, alpha, p * vh01.y);
                ohh2 = fmaf(ohh2, alpha, p * vh23.x); ohh3 = fmaf(ohh3, alpha, p * vh23.y);
                l_rot *= alpha;
                l_sum = fmaf(l_sum, alpha, p);
                m_max = new_max;
            } else {
                const uint16_t kcl = reinterpret_cast<const uint16_t*>(s_k[tk])[lane];
                const uint16_t kch = reinterpret_cast<const uint16_t*>(s_k[tk])[32 + lane];
                const float2 ksl = __half22float2(s_ksig[tk]);
                const uint32_t kl_p0 = s_vq8[kcl & 255u], kl_p1 = s_vq8[kcl >> 8];
                const uint32_t kh_p0 = s_vq8[kch & 255u], kh_p1 = s_vq8[kch >> 8];
                const float2 kl01 = __half22float2(*reinterpret_cast<const __half2*>(&kl_p0));
                const float2 kl23 = __half22float2(*reinterpret_cast<const __half2*>(&kl_p1));
                const float2 kh01 = __half22float2(*reinterpret_cast<const __half2*>(&kh_p0));
                const float2 kh23 = __half22float2(*reinterpret_cast<const __half2*>(&kh_p1));
                const float dot_l = qrl0 * kl01.x + qrl1 * kl01.y + qrl2 * kl23.x + qrl3 * kl23.y;
                const float dot_h = qrh0 * kh01.x + qrh1 * kh01.y + qrh2 * kh23.x + qrh3 * kh23.y;
                const float qk = warp_sum(dot_l * ksl.x + dot_h * ksl.y);

                const float new_max = fmaxf(m_max, qk);
                const float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
                const float p       = __expf(qk - new_max);

                const uint16_t vcl = reinterpret_cast<const uint16_t*>(s_v[tk])[lane];
                const uint16_t vch = reinterpret_cast<const uint16_t*>(s_v[tk])[32 + lane];
                const float2 vsl = __half22float2(s_vsig[tk]);
                const float pl = p * vsl.x, ph = p * vsl.y;
                const uint32_t vl_p0 = s_vq8[vcl & 255u], vl_p1 = s_vq8[vcl >> 8];
                const uint32_t vh_p0 = s_vq8[vch & 255u], vh_p1 = s_vq8[vch >> 8];
                const float2 vl01 = __half22float2(*reinterpret_cast<const __half2*>(&vl_p0));
                const float2 vl23 = __half22float2(*reinterpret_cast<const __half2*>(&vl_p1));
                const float2 vh01 = __half22float2(*reinterpret_cast<const __half2*>(&vh_p0));
                const float2 vh23 = __half22float2(*reinterpret_cast<const __half2*>(&vh_p1));

                ohl0 *= alpha; ohl1 *= alpha; ohl2 *= alpha; ohl3 *= alpha;
                ohh0 *= alpha; ohh1 *= alpha; ohh2 *= alpha; ohh3 *= alpha;
                orl0 = fmaf(orl0, alpha, pl * vl01.x); orl1 = fmaf(orl1, alpha, pl * vl01.y);
                orl2 = fmaf(orl2, alpha, pl * vl23.x); orl3 = fmaf(orl3, alpha, pl * vl23.y);
                orh0 = fmaf(orh0, alpha, ph * vh01.x); orh1 = fmaf(orh1, alpha, ph * vh01.y);
                orh2 = fmaf(orh2, alpha, ph * vh23.x); orh3 = fmaf(orh3, alpha, ph * vh23.y);
                l_rot = fmaf(l_rot, alpha, p);
                l_sum = fmaf(l_sum, alpha, p);
                m_max = new_max;
            }
        }
        __syncthreads();
    }

    // Exact inverse Hadamard rotation + sign flip on accumulated cold outputs, then add hot + l_rot * mu_V
    rot_inv_warp128(orl0, orl1, orl2, orl3, lane);
    rot_inv_warp128(orh0, orh1, orh2, orh3, lane);

    const float4 mvl = locked ? __ldg(reinterpret_cast<const float4*>(mu_v + lane * 4)) : make_float4(0,0,0,0);
    const float4 mvh = locked ? __ldg(reinterpret_cast<const float4*>(mu_v + 128 + lane * 4)) : make_float4(0,0,0,0);

    const float ol0 = orl0 + ohl0 + l_rot * mvl.x;
    const float ol1 = orl1 + ohl1 + l_rot * mvl.y;
    const float ol2 = orl2 + ohl2 + l_rot * mvl.z;
    const float ol3 = orl3 + ohl3 + l_rot * mvl.w;
    const float oh0 = orh0 + ohh0 + l_rot * mvh.x;
    const float oh1 = orh1 + ohh1 + l_rot * mvh.y;
    const float oh2 = orh2 + ohh2 + l_rot * mvh.z;
    const float oh3 = orh3 + ohh3 + l_rot * mvh.w;

    if (n_splits == 1) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        *reinterpret_cast<uint2*>(direct_out + (int64_t)th * kHeadDim + lane * 4) =
            make_uint2(f2_to_b2(ol0 * inv_l, ol1 * inv_l), f2_to_b2(ol2 * inv_l, ol3 * inv_l));
        *reinterpret_cast<uint2*>(direct_out + (int64_t)th * kHeadDim + 128 + lane * 4) =
            make_uint2(f2_to_b2(oh0 * inv_l, oh1 * inv_l), f2_to_b2(oh2 * inv_l, oh3 * inv_l));
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * kHeadDim;
        *reinterpret_cast<float4*>(po + lane * 4)       = make_float4(ol0, ol1, ol2, ol3);
        *reinterpret_cast<float4*>(po + 128 + lane * 4) = make_float4(oh0, oh1, oh2, oh3);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

inline void launch_flat3_attn(
    const __nv_bfloat16* q,
    const void* k_codes, const void* v_codes,
    const Flat3LayerState* f3,
    const int32_t* sparse_idx, int topk,
    __nv_bfloat16* out,
    float* split_out_scratch, float* split_ml_scratch,
    int pos_start, int T, int n_heads, int n_splits,
    cudaStream_t st) {
    dim3 grid(T * (n_heads >> 4), n_splits);
    k_mqa_attn_mqa16_flat3<<<grid, 512, 0, st>>>(
        q, static_cast<const uint8_t*>(k_codes), static_cast<const uint8_t*>(v_codes),
        f3->k_sink, f3->v_sink, f3->k_win, f3->v_win,
        f3->k_sig, f3->v_sig, f3->mu_k, f3->mu_v, f3->mu_lock,
        sparse_idx, topk, out, split_out_scratch, split_ml_scratch,
        pos_start, T, n_heads, n_splits);
}

#endif // NCX_FLAT3_IMPL (kernels)

} // namespace ncx::flat3
