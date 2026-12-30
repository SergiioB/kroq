// SPDX-License-Identifier: Apache-2.0
//
// kroq_cuda.cu — High-Performance NVIDIA CUDA Kernels for KroQ (KRQ1 / KRZ1)
//
// Header-style CUDA kernel library (`#pragma once`). Bit-exact (0-ULP) compatible
// with the canonical KroQ v1.0 reference specification (`kroq_ref.h`), using pure
// IEEE-754 binary16/binary32 RNE arithmetic — NO --use_fast_math allowed or required.
//
// Target Architectures:
//   - SM75  (Turing:    Tesla T4, RTX 20xx)        -> dp4a.s32.s32 (IDP.4A)
//   - SM80  (Ampere:    A100)                      -> mma.sync.aligned.m16n8k32.s32.s8.s8.s32
//   - SM86  (Ampere:    RTX 3090 / A10 / A40)      -> mma.sync.aligned.m16n8k32.s32.s8.s8.s32
//   - SM89  (Ada:       L4 / RTX 4090)             -> mma.sync.aligned.m16n8k32.s32.s8.s8.s32
//   - SM90  (Hopper:    H100 / H200)               -> mma.sync.aligned.m16n8k32.s32.s8.s8.s32
//   - SM120 (Blackwell: RTX 5070 / 5090)           -> mma.sync.aligned.m16n8k32.s32.s8.s8.s32
//
// Key Optimizations:
//   1. Compile-time specialized canonical warp-shuffle & tile-loader bit extractors
//      for K={2.0, 3.0, 3.5, 4.0, 5.0} x B={16, 18} using branch-free __funnelshift_{l,r}
//      (eliminates dynamic uint16_t* loads & breaks the 128-reg generic ceiling).
//   2. Decode M=1:
//      - float4 activation reuse across ROWS_PER_WARP in {1, 2, 4} (H_16-safe strided layout)
//      - Software-pipelined weight tile prefetching (2x MLP across tiles)
//      - Dual-accumulator dot product + optional exact 0-ULP 4 KB SMEM bsum LUT (B=16)
//      - Dedicated W8A8 dp4a M=1 decode (0x3600 x A8 0x4B400000)
//   3. Fused device-side `kroq_quantize_a8_0x4b400000` (exact IEEE __fadd_rn / __fdiv_rn parity).
//   4. Dedicated multi-row M=4/8/16 decode kernels (`kroq_decode_mrow_w8a8` & `kroq_decode_mrow_f16`):
//      decode each weight once, reuse across MR rows.
//   5. Prefill throughput:
//      - Specialized K={2.0, 3.0, 3.5, 4.0, 5.0} unpackers wired into tiled loaders
//      - Zero-conflict uint4 (LDS.128) SM75 dp4a micro-kernels + SM89 IMMA.16832.S8.S8
//      - Widened tiles: pft64 (64x64x64), pft128x64 (128x64x64), pft128x128 (128x128x64)
//        for 2x sB unpack reuse with 0 B register spill.

#pragma once

#include "kroq_ref.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// Compile-time rung identifiers: 20=2.0, 30=3.0, 35=3.5, 40=4.0, 50=5.0, 0=generic
template <int RUNG>
__host__ __device__ constexpr int kroq_rung_u32_per_tile() {
    return (RUNG == 20) ? 16 :
           (RUNG == 30) ? 24 :
           (RUNG == 35) ? 28 :
           (RUNG == 40) ? 32 :
           (RUNG == 50) ? 40 : 0;
}

template <int RUNG>
__host__ __device__ constexpr int kroq_rung_ka() {
    return (RUNG == 20) ? 2 :
           (RUNG == 30) ? 3 :
           (RUNG == 35) ? 3 :
           (RUNG == 40) ? 4 :
           (RUNG == 50) ? 5 : 0;
}

template <int RUNG>
__host__ __device__ constexpr int kroq_rung_frac() {
    return (RUNG == 35) ? 1 : 0;
}

// =========================================================================
// Core Device Arithmetic & Codebook Primitives (0-ULP vs kroq_ref.h)
// =========================================================================

__device__ __forceinline__ uint32_t kroq_h2_to_u32(__half2 h2) {
    union { __half2 h; uint32_t u; } v;
    v.h = h2;
    return v.u;
}

__device__ __forceinline__ __half2 kroq_u32_to_h2(uint32_t u) {
    union { __half2 h; uint32_t u; } v;
    v.u = u;
    return v.h;
}

__device__ __forceinline__ uint32_t kroq_be16(uint32_t w_le) {
    return (w_le << 16) | (w_le >> 16);
}

__device__ __forceinline__ uint32_t kroq_bsum_raw(uint32_t s_masked) {
    uint32_t p = s_masked * KROQ_MUL1_MULT;
    uint32_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    asm("dp4a.u32.u32 %0, %1, %2, %3;"
        : "=r"(out)
        : "r"(p), "r"(0x01010101u), "r"(0u));
#else
    out = (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
#endif
    return out;
}

__device__ __forceinline__ uint32_t kroq_bsum_biased(uint32_t s_masked) {
    uint32_t p = s_masked * KROQ_MUL1_MULT;
    uint32_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    asm("dp4a.u32.u32 %0, %1, %2, %3;"
        : "=r"(out)
        : "r"(p), "r"(0x01010101u), "r"(KROQ_BSUM_BIAS_BITS));
#else
    out = KROQ_BSUM_BIAS_BITS
        + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
#endif
    return out;
}

__device__ __forceinline__ int32_t kroq_dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
    int32_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
#else
    int8_t a0 = (int8_t)(a & 0xFFu), a1 = (int8_t)((a >> 8) & 0xFFu);
    int8_t a2 = (int8_t)((a >> 16) & 0xFFu), a3 = (int8_t)((a >> 24) & 0xFFu);
    int8_t b0 = (int8_t)(b & 0xFFu), b1 = (int8_t)((b >> 8) & 0xFFu);
    int8_t b2 = (int8_t)((b >> 16) & 0xFFu), b3 = (int8_t)((b >> 24) & 0xFFu);
    out = c + (int32_t)a0 * b0 + (int32_t)a1 * b1 + (int32_t)a2 * b2 + (int32_t)a3 * b3;
#endif
    return out;
}

__device__ __forceinline__ __half2 kroq_const_h2(uint16_t bits) {
    __half h = __ushort_as_half(bits);
    return __halves2half2(h, h);
}

__device__ __forceinline__ __half2 kroq_pair_3inst_h2(uint32_t s0, uint32_t s1, uint32_t mask) {
    uint32_t b0 = kroq_bsum_biased(s0 & mask);
    uint32_t b1 = kroq_bsum_biased(s1 & mask);
    return __hfma2(kroq_u32_to_h2(b0 | (b1 << 16)),
                   kroq_const_h2(KROQ_C_H_BITS),
                   kroq_const_h2(KROQ_D_H_BITS));
}

__device__ __forceinline__ __half2 kroq_pair_cubic02_h2(uint32_t s0, uint32_t s1, uint32_t mask) {
    __half2 t  = kroq_pair_3inst_h2(s0, s1, mask);
    __half2 t2 = __hmul2(t, t);
    return __hmul2(t, __hfma2(kroq_const_h2(KROQ_CUBIC_C1_BITS), t2,
                              kroq_const_h2(KROQ_CUBIC_C0_BITS)));
}

// Compile-time mask specialization: skips redundant mask if caller already masked
__device__ __forceinline__ __half2 kroq_pair_cubic02_h2_premasked(uint32_t s0, uint32_t s1) {
    uint32_t b0 = kroq_bsum_biased(s0);
    uint32_t b1 = kroq_bsum_biased(s1);
    __half2 t  = __hfma2(kroq_u32_to_h2(b0 | (b1 << 16)),
                         kroq_const_h2(KROQ_C_H_BITS),
                         kroq_const_h2(KROQ_D_H_BITS));
    __half2 t2 = __hmul2(t, t);
    return __hmul2(t, __hfma2(kroq_const_h2(KROQ_CUBIC_C1_BITS), t2,
                              kroq_const_h2(KROQ_CUBIC_C0_BITS)));
}

__device__ __forceinline__ uint32_t kroq_quad_3600_i8x4_premasked(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3
) {
    uint32_t b0 = kroq_bsum_biased(s0);
    uint32_t b1 = kroq_bsum_biased(s1);
    uint32_t b2 = kroq_bsum_biased(s2);
    uint32_t b3 = kroq_bsum_biased(s3);

    __half2 c_h  = kroq_const_h2(KROQ_C_H_BITS);
    __half2 d_h  = kroq_const_h2(KROQ_D_H_BITS);
    __half2 c0_s = kroq_const_h2(KROQ_C0_3600_BITS);
    __half2 c1_s = kroq_const_h2(KROQ_C1_3600_BITS);
    __half2 bias = kroq_const_h2(KROQ_BIAS_3600_BITS);

    __half2 t0 = __hfma2(kroq_u32_to_h2(b0 | (b1 << 16)), c_h, d_h);
    __half2 t1 = __hfma2(kroq_u32_to_h2(b2 | (b3 << 16)), c_h, d_h);
    __half2 y0 = __hfma2(t0, __hfma2(c1_s, __hmul2(t0, t0), c0_s), bias);
    __half2 y1 = __hfma2(t1, __hfma2(c1_s, __hmul2(t1, t1), c0_s), bias);

    uint32_t r0 = kroq_h2_to_u32(y0);
    uint32_t r1 = kroq_h2_to_u32(y1);
    uint32_t packed;
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(packed) : "r"(r0), "r"(r1));
    return packed;
}

__device__ __forceinline__ uint32_t kroq_quad_3600_i8x4(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t mask
) {
    return kroq_quad_3600_i8x4_premasked(s0 & mask, s1 & mask, s2 & mask, s3 & mask);
}

// Populate exact 0-ULP cubic02 FP32 LUT indexed by bsum in [0..1020] (4 KB SMEM)
__device__ __forceinline__ void kroq_init_smem_cubic02_f32_lut(
    float s_lut[1024], int tid, int nthreads
) {
    for (int i = tid; i < 1021; i += nthreads) {
        uint32_t b = (uint32_t)i + KROQ_BSUM_BIAS_BITS;
        __half th = __hfma(__ushort_as_half((uint16_t)b),
                           __ushort_as_half(KROQ_C_H_BITS),
                           __ushort_as_half(KROQ_D_H_BITS));
        __half t2 = __hmul(th, th);
        __half yh = __hmul(th, __hfma(__ushort_as_half(KROQ_CUBIC_C1_BITS), t2,
                                      __ushort_as_half(KROQ_CUBIC_C0_BITS)));
        s_lut[i] = __half2float(yh);
    }
}

__device__ __forceinline__ float kroq_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ int32_t kroq_warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float kroq_warp_fwht16_f32(float x, int lane) {
    float o;
    o = __shfl_xor_sync(0xFFFFFFFFu, x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xFFFFFFFFu, x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xFFFFFFFFu, x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xFFFFFFFFu, x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x * KROQ_INV_SQRT16;
}

// Alignment-safe scalar reconstruct of a little-endian uint32 from uint16 words.
__device__ __forceinline__ uint32_t kroq_load_u32_from_u16(const uint16_t* p, int u32_idx, int aligned4) {
    if (aligned4) {
        return reinterpret_cast<const uint32_t*>(p)[u32_idx];
    }
    const uint32_t lo = (uint32_t)p[u32_idx * 2];
    const uint32_t hi = (uint32_t)p[u32_idx * 2 + 1];
    return lo | (hi << 16);
}

__device__ __forceinline__ int kroq_ptr_aligned(const void* p, unsigned align) {
    return ((reinterpret_cast<uintptr_t>(p) & (uintptr_t)(align - 1u)) == 0u) ? 1 : 0;
}

__device__ __forceinline__ float4 kroq_load_f4_bounded(const float* x, int k, int K, int aligned16) {
    if (aligned16 && (k + 3) < K) {
        return reinterpret_cast<const float4*>(x)[k >> 2];
    }
    float4 v;
    v.x = (k + 0 < K) ? x[k + 0] : 0.0f;
    v.y = (k + 1 < K) ? x[k + 1] : 0.0f;
    v.z = (k + 2 < K) ? x[k + 2] : 0.0f;
    v.w = (k + 3 < K) ? x[k + 3] : 0.0f;
    return v;
}

__device__ __forceinline__ uint2 kroq_load_u2_i8_bounded(const int8_t* x, int k, int K, int aligned8) {
    if (aligned8 && (k + 7) < K) {
        return *reinterpret_cast<const uint2*>(x + k);
    }
    uint2 v = make_uint2(0u, 0u);
    uint8_t* b = reinterpret_cast<uint8_t*>(&v);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        b[i] = (k + i < K) ? (uint8_t)x[k + i] : 0u;
    }
    return v;
}

__device__ __forceinline__ uint4 kroq_load_u4_i8_bounded(const int8_t* x, int k, int K, int aligned16) {
    if (aligned16 && (k + 15) < K) {
        return *reinterpret_cast<const uint4*>(x + k);
    }
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    uint8_t* b = reinterpret_cast<uint8_t*>(&v);
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        b[i] = (k + i < K) ? (uint8_t)x[k + i] : 0u;
    }
    return v;
}

// In-place SMEM FWHT matching kroq_fwht_inplace_f32 (orthonormal scale applied last).
// Must be called by every thread in the block (uses __syncthreads).
__device__ __forceinline__ void kroq_smem_fwht_inplace(float* s, int n, float scale, int tid, int nthreads) {
    for (int len = 1; len < n; len <<= 1) {
        const int step = len << 1;
        const int n_pairs = n >> 1;
        for (int p = tid; p < n_pairs; p += nthreads) {
            const int grp = p / len;
            const int j = p - grp * len;
            const int a = grp * step + j;
            const int b = a + len;
            const float u = s[a];
            const float v = s[b];
            s[a] = u + v;
            s[b] = u - v;
        }
        __syncthreads();
    }
    for (int i = tid; i < n; i += nthreads) {
        s[i] *= scale;
    }
    __syncthreads();
}

// =========================================================================
// Branch-Free Compile-Time Canonical Bit Extractors (MSB-first circular ring)
// =========================================================================

// Extract B_BITS window whose LSB sits at bit R of (hi : lo)
template <int B_BITS, int R>
__device__ __forceinline__ uint32_t kroq_ext_const(uint32_t lo, uint32_t hi) {
    constexpr uint32_t MASK = (B_BITS == 18) ? 0x3FFFFu : 0xFFFFu;
    if constexpr (R == 0) {
        return lo & MASK;
    } else if constexpr (R == 32 - B_BITS) {
        return lo >> R;
    } else if constexpr (R < 32 - B_BITS) {
        return (lo >> R) & MASK;
    } else if constexpr (B_BITS == 16 && R == 24) {
        return __byte_perm(lo, hi, 0x0043u) & 0xFFFFu; // {0, 0, hi[7:0], lo[31:24]}
    } else {
        return __funnelshift_r(lo, hi, (uint32_t)R) & MASK;
    }
}

// Given canonical (p, q[, z]) where bit 0 of p is sb-1 and bit 31 of q is sb:
// extracts 8 consecutive premasked states s[0..7].
template <int RUNG, int B_BITS>
__device__ __forceinline__ void kroq_extract8_canon(
    uint32_t p, uint32_t q, uint32_t z, uint32_t s[8]
) {
    if constexpr (RUNG == 20) {
        // end_rel = {2, 4, 6, 8, 10, 12, 14, 16}
        s[0] = kroq_ext_const<B_BITS, 30>(q, p);
        s[1] = kroq_ext_const<B_BITS, 28>(q, p);
        s[2] = kroq_ext_const<B_BITS, 26>(q, p);
        s[3] = kroq_ext_const<B_BITS, 24>(q, p);
        s[4] = kroq_ext_const<B_BITS, 22>(q, p);
        s[5] = kroq_ext_const<B_BITS, 20>(q, p);
        s[6] = kroq_ext_const<B_BITS, 18>(q, p);
        s[7] = kroq_ext_const<B_BITS, 16>(q, p);
    } else if constexpr (RUNG == 30) {
        // end_rel = {3, 6, 9, 12, 15, 18, 21, 24}
        s[0] = kroq_ext_const<B_BITS, 29>(q, p);
        s[1] = kroq_ext_const<B_BITS, 26>(q, p);
        s[2] = kroq_ext_const<B_BITS, 23>(q, p);
        s[3] = kroq_ext_const<B_BITS, 20>(q, p);
        s[4] = kroq_ext_const<B_BITS, 17>(q, p);
        s[5] = kroq_ext_const<B_BITS, 14>(q, p);
        s[6] = kroq_ext_const<B_BITS, 11>(q, p);
        s[7] = kroq_ext_const<B_BITS,  8>(q, p);
    } else if constexpr (RUNG == 35) {
        // frac mask 0xAAAA -> step bits 3,4,3,4,3,4,3,4
        // end_rel = {3, 7, 10, 14, 17, 21, 24, 28}
        s[0] = kroq_ext_const<B_BITS, 29>(q, p);
        s[1] = kroq_ext_const<B_BITS, 25>(q, p);
        s[2] = kroq_ext_const<B_BITS, 22>(q, p);
        s[3] = kroq_ext_const<B_BITS, 18>(q, p);
        s[4] = kroq_ext_const<B_BITS, 15>(q, p);
        s[5] = kroq_ext_const<B_BITS, 11>(q, p);
        s[6] = kroq_ext_const<B_BITS,  8>(q, p);
        s[7] = kroq_ext_const<B_BITS,  4>(q, p);
    } else if constexpr (RUNG == 40) {
        // end_rel = {4, 8, 12, 16, 20, 24, 28, 32}
        s[0] = kroq_ext_const<B_BITS, 28>(q, p);
        s[1] = kroq_ext_const<B_BITS, 24>(q, p);
        s[2] = kroq_ext_const<B_BITS, 20>(q, p);
        s[3] = kroq_ext_const<B_BITS, 16>(q, p);
        s[4] = kroq_ext_const<B_BITS, 12>(q, p);
        s[5] = kroq_ext_const<B_BITS,  8>(q, p);
        s[6] = kroq_ext_const<B_BITS,  4>(q, p);
        s[7] = kroq_ext_const<B_BITS,  0>(q, p);
    } else if constexpr (RUNG == 50) {
        // end_rel = {5, 10, 15, 20, 25, 30, 35, 40}
        s[0] = kroq_ext_const<B_BITS, 27>(q, p);
        s[1] = kroq_ext_const<B_BITS, 22>(q, p);
        s[2] = kroq_ext_const<B_BITS, 17>(q, p);
        s[3] = kroq_ext_const<B_BITS, 12>(q, p);
        s[4] = kroq_ext_const<B_BITS,  7>(q, p);
        s[5] = kroq_ext_const<B_BITS,  2>(q, p);
        s[6] = kroq_ext_const<B_BITS, 29>(z, q);
        s[7] = kroq_ext_const<B_BITS, 24>(z, q);
    }
    (void)z;
}

// Generic fallback for non-specialized rungs (e.g. K=2.5, K=4.5)
__device__ __forceinline__ int kroq_end_bit_at(int ka, int frac, int t) {
    int end_bit = (t + 1) * ka;
    if (frac) {
        int extra = (t >> 4) * 8;
        uint32_t m = KROQ_FRAC_MASK & ((1u << ((t & 15) + 1)) - 1u);
        extra += __popc(m);
        end_bit += extra;
    }
    return end_bit;
}

__device__ __forceinline__ uint32_t kroq_extract_endbit_generic(
    const uint16_t* __restrict__ tw16,
    int end_bit, int total_bits, int total_u16, int state_bits
) {
    int sb = end_bit - state_bits;
    if (sb < 0) sb += total_bits;
    uint32_t u16_idx = (uint32_t)(sb >> 4);
    uint32_t bit_in  = (uint32_t)(sb & 15);
    uint32_t u16_n1  = (u16_idx + 1u == (uint32_t)total_u16) ? 0u : (u16_idx + 1u);
    if (state_bits == 16) {
        uint32_t pair = ((uint32_t)tw16[u16_idx] << 16) | (uint32_t)tw16[u16_n1];
        return (pair >> (16u - bit_in)) & 0xFFFFu;
    }
    uint32_t u16_n2 = (u16_n1 + 1u == (uint32_t)total_u16) ? 0u : (u16_n1 + 1u);
    uint32_t w0 = (uint32_t)tw16[u16_idx];
    uint32_t w1 = (uint32_t)tw16[u16_n1];
    uint32_t w2 = (uint32_t)tw16[u16_n2];
    uint32_t hi = (w0 << 16) | w1;
    if (bit_in <= 14u) {
        return (hi >> (14u - bit_in)) & 0x3FFFFu;
    }
    uint32_t sh = bit_in - 14u;
    return ((hi << sh) | (w2 >> (16u - sh))) & 0x3FFFFu;
}

// =========================================================================
// Warp-Shuffle Raw Load & Canonicalize (for Decode M=1 & Multi-Row M=4/8/16)
//   Splits load from shuffle so callers can software-pipeline next tile!
// =========================================================================
template <int RUNG>
__device__ __forceinline__ void kroq_warp_fetch_raw(
    const uint32_t* __restrict__ tw32, int lane, uint32_t& w_lo, uint32_t& w_hi
) {
    if constexpr (RUNG == 20) {
        w_lo = (lane < 16) ? kroq_be16(tw32[lane]) : 0u;
        w_hi = 0u;
    } else if constexpr (RUNG == 30) {
        w_lo = (lane < 24) ? kroq_be16(tw32[lane]) : 0u;
        w_hi = 0u;
    } else if constexpr (RUNG == 35) {
        w_lo = (lane < 28) ? kroq_be16(tw32[lane]) : 0u;
        w_hi = 0u;
    } else if constexpr (RUNG == 40) {
        w_lo = kroq_be16(tw32[lane]);
        w_hi = 0u;
    } else if constexpr (RUNG == 50) {
        w_lo = kroq_be16(tw32[lane]);
        w_hi = (lane < 8) ? kroq_be16(tw32[32 + lane]) : 0u;
    }
}

template <int RUNG>
__device__ __forceinline__ void kroq_warp_fetch_raw_u16(
    const uint16_t* __restrict__ tw16, int lane, int aligned4, uint32_t& w_lo, uint32_t& w_hi
) {
    if constexpr (RUNG == 20) {
        w_lo = (lane < 16) ? kroq_be16(kroq_load_u32_from_u16(tw16, lane, aligned4)) : 0u;
        w_hi = 0u;
    } else if constexpr (RUNG == 30) {
        w_lo = (lane < 24) ? kroq_be16(kroq_load_u32_from_u16(tw16, lane, aligned4)) : 0u;
        w_hi = 0u;
    } else if constexpr (RUNG == 35) {
        w_lo = (lane < 28) ? kroq_be16(kroq_load_u32_from_u16(tw16, lane, aligned4)) : 0u;
        w_hi = 0u;
    } else if constexpr (RUNG == 40) {
        w_lo = kroq_be16(kroq_load_u32_from_u16(tw16, lane, aligned4));
        w_hi = 0u;
    } else if constexpr (RUNG == 50) {
        w_lo = kroq_be16(kroq_load_u32_from_u16(tw16, lane, aligned4));
        w_hi = (lane < 8) ? kroq_be16(kroq_load_u32_from_u16(tw16, 32 + lane, aligned4)) : 0u;
    }
}

template <int RUNG, int B_BITS>
__device__ __forceinline__ void kroq_warp_shfl_extract8(
    uint32_t w_lo, uint32_t w_hi, int lane, uint32_t s[8]
) {
    uint32_t p = 0u, q = 0u, z = 0u;
    if constexpr (RUNG == 20) {
        int wi0 = lane >> 1;
        uint32_t off = (uint32_t)((lane & 1) << 4);
        uint32_t wm1 = __shfl_sync(0xFFFFFFFFu, w_lo, (wi0 - 1) & 15);
        uint32_t w0  = __shfl_sync(0xFFFFFFFFu, w_lo, wi0);
        uint32_t w1  = __shfl_sync(0xFFFFFFFFu, w_lo, (wi0 + 1) & 15);
        p = __funnelshift_l(w0, wm1, off);
        q = __funnelshift_l(w1, w0, off);
    } else if constexpr (RUNG == 30) {
        int sb = lane * 24;
        int wi0 = sb >> 5;
        uint32_t off = (uint32_t)(sb & 31);
        int i_m1 = (wi0 == 0)  ? 23 : (wi0 - 1);
        int i_p1 = (wi0 == 23) ?  0 : (wi0 + 1);
        uint32_t wm1 = __shfl_sync(0xFFFFFFFFu, w_lo, i_m1);
        uint32_t w0  = __shfl_sync(0xFFFFFFFFu, w_lo, wi0);
        uint32_t w1  = __shfl_sync(0xFFFFFFFFu, w_lo, i_p1);
        p = __funnelshift_l(w0, wm1, off);
        q = __funnelshift_l(w1, w0, off);
    } else if constexpr (RUNG == 35) {
        int sb = lane * 28;
        int wi0 = sb >> 5;
        uint32_t off = (uint32_t)(sb & 31);
        int i_m1 = (wi0 == 0)  ? 27 : (wi0 - 1);
        int i_p1 = (wi0 == 27) ?  0 : (wi0 + 1);
        uint32_t wm1 = __shfl_sync(0xFFFFFFFFu, w_lo, i_m1);
        uint32_t w0  = __shfl_sync(0xFFFFFFFFu, w_lo, wi0);
        uint32_t w1  = __shfl_sync(0xFFFFFFFFu, w_lo, i_p1);
        p = __funnelshift_l(w0, wm1, off);
        q = __funnelshift_l(w1, w0, off);
    } else if constexpr (RUNG == 40) {
        uint32_t wrap31 = __shfl_sync(0xFFFFFFFFu, w_lo, 31);
        uint32_t prev_u = __shfl_up_sync(0xFFFFFFFFu, w_lo, 1);
        p = (lane == 0) ? wrap31 : prev_u;
        q = w_lo;
    } else if constexpr (RUNG == 50) {
        int sb = lane * 40;
        int wi0 = sb >> 5; // in 0..38
        uint32_t off = (uint32_t)(sb & 31); // in {0, 8, 16, 24}
        int i_m1 = (wi0 == 0) ? 39 : (wi0 - 1);
        int i_p1 = wi0 + 1; // in 1..39
        auto fetch40 = [&](int idx) -> uint32_t {
            uint32_t a = __shfl_sync(0xFFFFFFFFu, w_lo, idx & 31);
            uint32_t b = __shfl_sync(0xFFFFFFFFu, w_hi, idx & 7);
            return (idx >= 32) ? b : a;
        };
        uint32_t wm1 = fetch40(i_m1);
        uint32_t w0  = fetch40(wi0);
        uint32_t w1  = fetch40(i_p1);
        p = __funnelshift_l(w0, wm1, off);
        q = __funnelshift_l(w1, w0, off);
        z = w1 << off;
    }
    kroq_extract8_canon<RUNG, B_BITS>(p, q, z, s);
}

// =========================================================================
// Direct Coalesced uint32_t 16-Weight Tile Extractor (for Tiled Prefill sB)
//   sub_k is a multiple of 16 in {0, 16, 32, ..., 240}.
// =========================================================================
template <int RUNG, int B_BITS>
__device__ __forceinline__ uint4 kroq_load16_3600_i8(
    const uint16_t* __restrict__ packed_w,
    int gn, int ti, int sub_k,
    int n_tiles, int total_bits, int total_u16, int ka, int frac
) {
    if constexpr (RUNG == 0) {
        const uint16_t* tw16 = packed_w + ((size_t)gn * (size_t)n_tiles + (size_t)ti) * (size_t)total_u16;
        constexpr uint32_t MASK = (B_BITS == 18) ? 0x3FFFFu : 0xFFFFu;
        uint32_t q[4];
        #pragma unroll
        for (int qi = 0; qi < 4; qi++) {
            uint32_t s[4];
            #pragma unroll
            for (int r = 0; r < 4; r++) {
                s[r] = kroq_extract_endbit_generic(
                    tw16, kroq_end_bit_at(ka, frac, sub_k + qi * 4 + r),
                    total_bits, total_u16, B_BITS);
            }
            q[qi] = kroq_quad_3600_i8x4_premasked(s[0], s[1], s[2], s[3]);
        }
        (void)MASK;
        return make_uint4(q[0], q[1], q[2], q[3]);
    } else {
        constexpr int U32_T = kroq_rung_u32_per_tile<RUNG>();
        const uint16_t* tw16 = packed_w
                             + ((size_t)gn * (size_t)n_tiles + (size_t)ti) * (size_t)U32_T * 2u;
        const int aligned4 = kroq_ptr_aligned(tw16, 4u);
        uint32_t s0[8], s1[8];
        if constexpr (RUNG == 20) {
            int wi0 = sub_k >> 4; // 0..15
            uint32_t wm1 = kroq_be16(kroq_load_u32_from_u16(tw16, (wi0 - 1) & 15, aligned4));
            uint32_t w0  = kroq_be16(kroq_load_u32_from_u16(tw16, wi0, aligned4));
            kroq_extract8_canon<20, B_BITS>(wm1, w0, 0u, s0);
            kroq_extract8_canon<20, B_BITS>(__funnelshift_l(w0, wm1, 16u), w0 << 16, 0u, s1);
        } else if constexpr (RUNG == 30) {
            int sb = sub_k * 3;
            int wi0 = sb >> 5;
            uint32_t off = (uint32_t)(sb & 31); // 0 or 16
            int i_m1 = (wi0 == 0) ? 23 : (wi0 - 1);
            int i_p1 = (wi0 == 23) ? 0 : (wi0 + 1);
            uint32_t wm1 = kroq_be16(kroq_load_u32_from_u16(tw16, i_m1, aligned4));
            uint32_t w0  = kroq_be16(kroq_load_u32_from_u16(tw16, wi0, aligned4));
            uint32_t w1  = kroq_be16(kroq_load_u32_from_u16(tw16, i_p1, aligned4));
            uint32_t P   = __funnelshift_l(w0, wm1, off);
            uint32_t Q0  = __funnelshift_l(w1, w0, off);
            uint32_t Q1  = w1 << off;
            kroq_extract8_canon<30, B_BITS>(P, Q0, 0u, s0);
            kroq_extract8_canon<30, B_BITS>(__funnelshift_l(Q0, P, 24u), __funnelshift_l(Q1, Q0, 24u), 0u, s1);
        } else if constexpr (RUNG == 35) {
            int sb = (sub_k >> 4) * 56;
            int wi0 = sb >> 5;
            uint32_t off = (uint32_t)(sb & 31); // 0, 24, 16, 8
            int i_m1 = (wi0 == 0) ? 27 : (wi0 - 1);
            int i_p1 = (wi0 + 1 >= 28) ? (wi0 + 1 - 28) : (wi0 + 1);
            int i_p2 = (wi0 + 2 >= 28) ? (wi0 + 2 - 28) : (wi0 + 2);
            uint32_t wm1 = kroq_be16(kroq_load_u32_from_u16(tw16, i_m1, aligned4));
            uint32_t w0  = kroq_be16(kroq_load_u32_from_u16(tw16, wi0, aligned4));
            uint32_t w1  = kroq_be16(kroq_load_u32_from_u16(tw16, i_p1, aligned4));
            uint32_t w2  = kroq_be16(kroq_load_u32_from_u16(tw16, i_p2, aligned4));
            uint32_t P   = __funnelshift_l(w0, wm1, off);
            uint32_t Q0  = __funnelshift_l(w1, w0, off);
            uint32_t Q1  = __funnelshift_l(w2, w1, off);
            kroq_extract8_canon<35, B_BITS>(P, Q0, 0u, s0);
            kroq_extract8_canon<35, B_BITS>(__funnelshift_l(Q0, P, 28u), __funnelshift_l(Q1, Q0, 28u), 0u, s1);
        } else if constexpr (RUNG == 40) {
            int wi0 = sub_k >> 3; // even 0..30
            uint32_t wm1 = kroq_be16(kroq_load_u32_from_u16(tw16, (wi0 - 1) & 31, aligned4));
            uint32_t w0  = kroq_be16(kroq_load_u32_from_u16(tw16, wi0, aligned4));
            uint32_t w1  = kroq_be16(kroq_load_u32_from_u16(tw16, wi0 + 1, aligned4));
            kroq_extract8_canon<40, B_BITS>(wm1, w0, 0u, s0);
            kroq_extract8_canon<40, B_BITS>(w0, w1, 0u, s1);
        } else if constexpr (RUNG == 50) {
            int sb = sub_k * 5;
            int wi0 = sb >> 5;
            uint32_t off = (uint32_t)(sb & 31); // 0 or 16
            int i_m1 = (wi0 == 0) ? 39 : (wi0 - 1);
            uint32_t wm1 = kroq_be16(kroq_load_u32_from_u16(tw16, i_m1, aligned4));
            uint32_t w0  = kroq_be16(kroq_load_u32_from_u16(tw16, wi0, aligned4));
            uint32_t w1  = kroq_be16(kroq_load_u32_from_u16(tw16, wi0 + 1, aligned4));
            uint32_t w2  = kroq_be16(kroq_load_u32_from_u16(tw16, wi0 + 2, aligned4));
            uint32_t P   = __funnelshift_l(w0, wm1, off);
            uint32_t Q0  = __funnelshift_l(w1, w0, off);
            uint32_t Q1  = __funnelshift_l(w2, w1, off);
            uint32_t Q2  = w2 << off;
            kroq_extract8_canon<50, B_BITS>(P, Q0, Q1, s0);
            kroq_extract8_canon<50, B_BITS>(__funnelshift_l(Q1, Q0, 8u), __funnelshift_l(Q2, Q1, 8u), Q2 << 8, s1);
        }
        return make_uint4(
            kroq_quad_3600_i8x4_premasked(s0[0], s0[1], s0[2], s0[3]),
            kroq_quad_3600_i8x4_premasked(s0[4], s0[5], s0[6], s0[7]),
            kroq_quad_3600_i8x4_premasked(s1[0], s1[1], s1[2], s1[3]),
            kroq_quad_3600_i8x4_premasked(s1[4], s1[5], s1[6], s1[7])
        );
    }
}

// =========================================================================
// KERNEL 0: Fused Device-Side 0x4B400000 FP32 -> INT8 A8 Row Quantizer
//   Bit-exact parity vs kroq_quantize_a8_row_f32!
//   Grid: (M), Block: (256)
// =========================================================================
__device__ __forceinline__ int8_t kroq_quant_scalar_0x4b400000(float val, float inv_sc) {
    float scaled = __fmul_rn(val, inv_sc);
    if (scaled > 127.0f)  scaled = 127.0f;
    if (scaled < -127.0f) scaled = -127.0f;
    float biased = __fadd_rn(scaled, KROQ_FP32_MAGIC_BIAS);
    int32_t s = (int32_t)__float_as_uint(biased) - (int32_t)0x4B400000u;
    if (s > 127)  s = 127;
    if (s < -127) s = -127;
    return (int8_t)s;
}

__global__ void kroq_quantize_a8_0x4b400000(
    const float* __restrict__ x_f32,     // [M, K]
    int8_t*      __restrict__ out_a8,    // [M, K]
    float*       __restrict__ out_scale, // [M] (optional, may be nullptr)
    int M,
    int K
) {
    const int row = (int)blockIdx.x;
    if (row >= M) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = (int)blockDim.x >> 5;

    const float* xr = x_f32 + (size_t)row * (size_t)K;
    int8_t* yr = out_a8 + (size_t)row * (size_t)K;

    float local_max = 0.0f;
    const int k4 = K >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    if ((K & 3) == 0 && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u)) {
        for (int i = tid; i < k4; i += (int)blockDim.x) {
            float4 v = xr4[i];
            float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            if (m > local_max) local_max = m;
        }
    } else {
        for (int i = tid; i < K; i += (int)blockDim.x) {
            float ax = fabsf(xr[i]);
            if (ax > local_max) local_max = ax;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFu, local_max, off);
        if (o > local_max) local_max = o;
    }

    __shared__ float s_max[32];
    if (lane == 0) s_max[wid] = local_max;
    __syncthreads();

    float amax = 0.0f;
    if (wid == 0) {
        amax = (lane < nwarps) ? s_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_xor_sync(0xFFFFFFFFu, amax, off);
            if (o > amax) amax = o;
        }
        if (lane == 0) {
            float sc = __fdiv_rn(amax, 127.0f);
            if (sc < 1e-8f) sc = 1e-8f;
            s_max[0] = sc;
            s_max[1] = __fdiv_rn(1.0f, sc);
            if (out_scale) out_scale[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = s_max[1];

    if ((K & 3) == 0 && ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(yr) & 3u) == 0u)) {
        uint32_t* yr4 = reinterpret_cast<uint32_t*>(yr);
        for (int i = tid; i < k4; i += (int)blockDim.x) {
            float4 v = xr4[i];
            uint32_t b0 = (uint8_t)kroq_quant_scalar_0x4b400000(v.x, inv_sc);
            uint32_t b1 = (uint8_t)kroq_quant_scalar_0x4b400000(v.y, inv_sc);
            uint32_t b2 = (uint8_t)kroq_quant_scalar_0x4b400000(v.z, inv_sc);
            uint32_t b3 = (uint8_t)kroq_quant_scalar_0x4b400000(v.w, inv_sc);
            yr4[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    } else {
        for (int i = tid; i < K; i += (int)blockDim.x) {
            yr[i] = kroq_quant_scalar_0x4b400000(xr[i], inv_sc);
        }
    }
}

// =========================================================================
// KERNEL 1: Optimized Unpack Verify Kernel (tests specialized warp extractors)
// =========================================================================
template <int RUNG, int B_BITS>
__global__ void kroq_unpack_verify_specialized_kernel(
    const uint16_t* __restrict__ packed_in,
    int n_tiles,
    uint32_t* __restrict__ states_out,
    uint16_t* __restrict__ f16_out,
    int8_t*   __restrict__ i8_out
) {
    int tile = (int)blockIdx.x;
    if (tile >= n_tiles) return;
    int lane = (int)threadIdx.x;
    if (lane >= 32) return;
    constexpr int U32_T = kroq_rung_u32_per_tile<RUNG>();
    const uint16_t* tw16 = packed_in + (size_t)tile * (size_t)U32_T * 2u;
    uint32_t w_lo, w_hi, st[8];
    kroq_warp_fetch_raw_u16<RUNG>(tw16, lane, kroq_ptr_aligned(tw16, 4u), w_lo, w_hi);
    kroq_warp_shfl_extract8<RUNG, B_BITS>(w_lo, w_hi, lane, st);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        states_out[(size_t)tile * 256u + (size_t)lane * 8u + (size_t)k] = st[k];
    }
    __half2 c01 = kroq_pair_cubic02_h2_premasked(st[0], st[1]);
    __half2 c23 = kroq_pair_cubic02_h2_premasked(st[2], st[3]);
    __half2 c45 = kroq_pair_cubic02_h2_premasked(st[4], st[5]);
    __half2 c67 = kroq_pair_cubic02_h2_premasked(st[6], st[7]);
    uint32_t f_idx = (uint32_t)((size_t)tile * 128u + (size_t)lane * 4u);
    const uint32_t fpack[4] = {
        kroq_h2_to_u32(c01), kroq_h2_to_u32(c23), kroq_h2_to_u32(c45), kroq_h2_to_u32(c67)
    };
    if (kroq_ptr_aligned(f16_out, 4u)) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            reinterpret_cast<uint32_t*>(f16_out)[f_idx + (uint32_t)i] = fpack[i];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            f16_out[(size_t)f_idx * 2u + (size_t)i * 2u + 0u] = (uint16_t)(fpack[i] & 0xFFFFu);
            f16_out[(size_t)f_idx * 2u + (size_t)i * 2u + 1u] = (uint16_t)(fpack[i] >> 16);
        }
    }

    uint32_t q0 = kroq_quad_3600_i8x4_premasked(st[0], st[1], st[2], st[3]);
    uint32_t q1 = kroq_quad_3600_i8x4_premasked(st[4], st[5], st[6], st[7]);
    uint32_t i_idx = (uint32_t)((size_t)tile * 64u + (size_t)lane * 2u);
    if (kroq_ptr_aligned(i8_out, 4u)) {
        reinterpret_cast<uint32_t*>(i8_out)[i_idx + 0u] = q0;
        reinterpret_cast<uint32_t*>(i8_out)[i_idx + 1u] = q1;
    } else {
        i8_out[(size_t)tile * 256u + (size_t)lane * 8u + 0u] = (int8_t)(q0 & 0xFFu);
        i8_out[(size_t)tile * 256u + (size_t)lane * 8u + 1u] = (int8_t)((q0 >> 8) & 0xFFu);
        i8_out[(size_t)tile * 256u + (size_t)lane * 8u + 2u] = (int8_t)((q0 >> 16) & 0xFFu);
        i8_out[(size_t)tile * 256u + (size_t)lane * 8u + 3u] = (int8_t)((q0 >> 24) & 0xFFu);
        i8_out[(size_t)tile * 256u + (size_t)lane * 8u + 4u] = (int8_t)(q1 & 0xFFu);
        i8_out[(size_t)tile * 256u + (size_t)lane * 8u + 5u] = (int8_t)((q1 >> 8) & 0xFFu);
        i8_out[(size_t)tile * 256u + (size_t)lane * 8u + 6u] = (int8_t)((q1 >> 16) & 0xFFu);
        i8_out[(size_t)tile * 256u + (size_t)lane * 8u + 7u] = (int8_t)((q1 >> 24) & 0xFFu);
    }
}

// =========================================================================
// KERNEL 2: High-BW Decode M=1 (Specialized, Software-Pipelined, Multi-Row!)
//   Modes:
//     - USE_3600_I8 == 0: FP16 cubic_warp(0.02) x FP32 x_in
//     - USE_3600_I8 == 1: 0x3600 INT8 x FP32 x_in
//     - USE_SMEM_LUT == 1 (only when B_BITS==16 && USE_3600_I8==0): exact 0-ULP
//       4 KB SMEM LUT indexed by bsum in [0..1020]
//   Launch:
//     blockDim = WARPS_PER_BLOCK * 32
//     gridDim  = ceil(N / (WARPS_PER_BLOCK * ROWS_PER_WARP))  [identity / H_16]
//     H_128:    gridDim  = ceil(N / 128)  (kernel gathers 128 consecutive rows)
// =========================================================================
template <int WARPS_PER_BLOCK, int ROWS_PER_WARP, int RUNG, int B_BITS, int USE_3600_I8, int USE_SMEM_LUT>
__global__ void kroq_decode_m1_opt(
    const uint16_t* __restrict__ packed_w,
    const float*    __restrict__ x_in,
    const uint16_t* __restrict__ svh_f16,
    float*          __restrict__ y_out,
    int N,
    int K,
    int h_out_mode
) {
    static_assert(RUNG != 0, "kroq_decode_m1_opt requires specialized RUNG");
    static_assert(!(USE_SMEM_LUT && (B_BITS != 16 || USE_3600_I8 != 0)),
                  "USE_SMEM_LUT only supported for B=16 FP16 cubic02");
    static_assert(WARPS_PER_BLOCK == 16 || WARPS_PER_BLOCK == 32,
                  "H_16 requires WARPS_PER_BLOCK == 16 or 32");

    constexpr int U32_T = kroq_rung_u32_per_tile<RUNG>();
    constexpr int ROWS_PER_BLOCK = WARPS_PER_BLOCK * ROWS_PER_WARP;
    constexpr int HAD_SMEM = (ROWS_PER_BLOCK > 128) ? ROWS_PER_BLOCK : 128;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int n_tiles = (K > 0) ? (K >> 8) : 0;
    const int aligned_w = kroq_ptr_aligned(packed_w, 4u);
    const int aligned_x = kroq_ptr_aligned(x_in, 16u);
    const int nthreads = WARPS_PER_BLOCK * 32;

    __shared__ float s_lut[USE_SMEM_LUT ? 1024 : 1];
    __shared__ float s_had[HAD_SMEM];
    if constexpr (USE_SMEM_LUT) {
        kroq_init_smem_cubic02_f32_lut(s_lut, tid, WARPS_PER_BLOCK * 32);
        __syncthreads();
    }

    const int h128 = (h_out_mode == KROQ_HMODE_H128);
    const int row_span = h128 ? 128 : ROWS_PER_BLOCK;
    const int n0 = (int)blockIdx.x * row_span;
    if (n0 >= N) return;

    const int store_smem = (h_out_mode == KROQ_HMODE_H16 || h_out_mode == KROQ_HMODE_H128) ? 1 : 0;
    if (store_smem) {
        for (int i = tid; i < HAD_SMEM; i += nthreads) s_had[i] = 0.0f;
        __syncthreads();
    }

    for (int base = 0; base < row_span; base += ROWS_PER_BLOCK) {
        const int base_row = n0 + base;
        int rows[ROWS_PER_WARP];
        const uint16_t* row_ptrs[ROWS_PER_WARP];
        float acc0[ROWS_PER_WARP], acc1[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            rows[r] = base_row + r * WARPS_PER_BLOCK + wid;
            const int live = (rows[r] >= 0 && rows[r] < N && rows[r] < n0 + row_span);
            const int safe_row = live ? rows[r] : 0;
            row_ptrs[r] = packed_w + (size_t)safe_row * (size_t)n_tiles * (size_t)U32_T * 2u;
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }

        uint32_t w_lo[ROWS_PER_WARP], w_hi[ROWS_PER_WARP];
        if (n_tiles > 0) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; r++) {
                const int live = (rows[r] >= 0 && rows[r] < N && rows[r] < n0 + row_span);
                if (live) kroq_warp_fetch_raw_u16<RUNG>(row_ptrs[r], lane, aligned_w, w_lo[r], w_hi[r]);
                else { w_lo[r] = 0u; w_hi[r] = 0u; }
            }
        }

        for (int ti = 0; ti < n_tiles; ti++) {
            const int k0 = ti * 256 + lane * 8;
            float4 xv0 = kroq_load_f4_bounded(x_in, k0 + 0, K, aligned_x);
            float4 xv1 = kroq_load_f4_bounded(x_in, k0 + 4, K, aligned_x);

            uint32_t next_lo[ROWS_PER_WARP], next_hi[ROWS_PER_WARP];
            if (ti + 1 < n_tiles) {
                const size_t w_off = (size_t)(ti + 1) * (size_t)U32_T * 2u;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; r++) {
                    const int live = (rows[r] >= 0 && rows[r] < N && rows[r] < n0 + row_span);
                    if (live) kroq_warp_fetch_raw_u16<RUNG>(row_ptrs[r] + w_off, lane, aligned_w, next_lo[r], next_hi[r]);
                    else { next_lo[r] = 0u; next_hi[r] = 0u; }
                }
            }

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; r++) {
                uint32_t s[8];
                kroq_warp_shfl_extract8<RUNG, B_BITS>(w_lo[r], w_hi[r], lane, s);
                if constexpr (USE_3600_I8) {
                    uint32_t q0 = kroq_quad_3600_i8x4_premasked(s[0], s[1], s[2], s[3]);
                    uint32_t q1 = kroq_quad_3600_i8x4_premasked(s[4], s[5], s[6], s[7]);
                    float t0 = (float)(int8_t)(q0 & 0xFFu)         * xv0.x;
                    t0 = fmaf((float)(int8_t)((q0 >>  8) & 0xFFu), xv0.y, t0);
                    t0 = fmaf((float)(int8_t)((q0 >> 16) & 0xFFu), xv0.z, t0);
                    t0 = fmaf((float)(int8_t)((q0 >> 24) & 0xFFu), xv0.w, t0);
                    float t1 = (float)(int8_t)(q1 & 0xFFu)         * xv1.x;
                    t1 = fmaf((float)(int8_t)((q1 >>  8) & 0xFFu), xv1.y, t1);
                    t1 = fmaf((float)(int8_t)((q1 >> 16) & 0xFFu), xv1.z, t1);
                    t1 = fmaf((float)(int8_t)((q1 >> 24) & 0xFFu), xv1.w, t1);
                    acc0[r] = fmaf(t0, KROQ_SCALE_3600_F32, acc0[r]);
                    acc1[r] = fmaf(t1, KROQ_SCALE_3600_F32, acc1[r]);
                } else if constexpr (USE_SMEM_LUT) {
                    float w0 = s_lut[kroq_bsum_raw(s[0])];
                    float w1 = s_lut[kroq_bsum_raw(s[1])];
                    float w2 = s_lut[kroq_bsum_raw(s[2])];
                    float w3 = s_lut[kroq_bsum_raw(s[3])];
                    float w4 = s_lut[kroq_bsum_raw(s[4])];
                    float w5 = s_lut[kroq_bsum_raw(s[5])];
                    float w6 = s_lut[kroq_bsum_raw(s[6])];
                    float w7 = s_lut[kroq_bsum_raw(s[7])];
                    acc0[r] = fmaf(w0, xv0.x, acc0[r]);
                    acc1[r] = fmaf(w1, xv0.y, acc1[r]);
                    acc0[r] = fmaf(w2, xv0.z, acc0[r]);
                    acc1[r] = fmaf(w3, xv0.w, acc1[r]);
                    acc0[r] = fmaf(w4, xv1.x, acc0[r]);
                    acc1[r] = fmaf(w5, xv1.y, acc1[r]);
                    acc0[r] = fmaf(w6, xv1.z, acc0[r]);
                    acc1[r] = fmaf(w7, xv1.w, acc1[r]);
                } else {
                    float2 f01 = __half22float2(kroq_pair_cubic02_h2_premasked(s[0], s[1]));
                    float2 f23 = __half22float2(kroq_pair_cubic02_h2_premasked(s[2], s[3]));
                    float2 f45 = __half22float2(kroq_pair_cubic02_h2_premasked(s[4], s[5]));
                    float2 f67 = __half22float2(kroq_pair_cubic02_h2_premasked(s[6], s[7]));
                    acc0[r] = fmaf(f01.x, xv0.x, acc0[r]);
                    acc1[r] = fmaf(f01.y, xv0.y, acc1[r]);
                    acc0[r] = fmaf(f23.x, xv0.z, acc0[r]);
                    acc1[r] = fmaf(f23.y, xv0.w, acc1[r]);
                    acc0[r] = fmaf(f45.x, xv1.x, acc0[r]);
                    acc1[r] = fmaf(f45.y, xv1.y, acc1[r]);
                    acc0[r] = fmaf(f67.x, xv1.z, acc0[r]);
                    acc1[r] = fmaf(f67.y, xv1.w, acc1[r]);
                }
            }

            if (ti + 1 < n_tiles) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; r++) {
                    w_lo[r] = next_lo[r];
                    w_hi[r] = next_hi[r];
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            float acc = kroq_warp_sum_f32(acc0[r] + acc1[r]);
            const int live = (rows[r] >= 0 && rows[r] < N && rows[r] < n0 + row_span);
            if (store_smem) {
                if (lane == 0) {
                    const int slot = rows[r] - n0;
                    if (slot >= 0 && slot < HAD_SMEM) s_had[slot] = live ? acc : 0.0f;
                }
            } else if (lane == 0 && live) {
                float sc = svh_f16 ? __half2float(__ushort_as_half(svh_f16[rows[r]])) : 1.0f;
                y_out[rows[r]] = acc * sc;
            }
        }
        if (store_smem) __syncthreads();
        if (!store_smem) break;
    }

    if (store_smem) {
        if (h_out_mode == KROQ_HMODE_H16) {
            for (int g = 0; g < row_span; g += 16) {
                kroq_smem_fwht_inplace(s_had + g, 16, KROQ_INV_SQRT16, tid, nthreads);
            }
        } else {
            kroq_smem_fwht_inplace(s_had, 128, KROQ_INV_SQRT128, tid, nthreads);
        }
        for (int i = tid; i < row_span; i += nthreads) {
            const int out_row = n0 + i;
            if (out_row < N) {
                float sc = svh_f16 ? __half2float(__ushort_as_half(svh_f16[out_row])) : 1.0f;
                y_out[out_row] = s_had[i] * sc;
            }
        }
    }
}

// =========================================================================
// KERNEL 3: Dedicated W8A8 dp4a Decode M=1 (0x3600 x A8 0x4B400000!)
//   Replaces 8x I2F + 8x FFMA with just 2x dp4a.s32.s32 per 8 weights!
// =========================================================================
template <int WARPS_PER_BLOCK, int ROWS_PER_WARP, int RUNG, int B_BITS>
__global__ void kroq_decode_m1_w8a8(
    const uint16_t* __restrict__ packed_w,
    const int8_t*   __restrict__ x_i8,
    float                        x_scale,
    const uint16_t* __restrict__ svh_f16,
    float*          __restrict__ y_out,
    int N,
    int K,
    int h_out_mode
) {
    static_assert(WARPS_PER_BLOCK == 16 || WARPS_PER_BLOCK == 32,
                  "H_16 requires WARPS_PER_BLOCK == 16 or 32");
    constexpr int U32_T = kroq_rung_u32_per_tile<RUNG>();
    constexpr int ROWS_PER_BLOCK = WARPS_PER_BLOCK * ROWS_PER_WARP;
    constexpr int HAD_SMEM = (ROWS_PER_BLOCK > 128) ? ROWS_PER_BLOCK : 128;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int n_tiles = (K > 0) ? (K >> 8) : 0;
    const int aligned_w = kroq_ptr_aligned(packed_w, 4u);
    const int aligned_x = kroq_ptr_aligned(x_i8, 8u);
    const int nthreads = WARPS_PER_BLOCK * 32;
    const float combined_scale = x_scale * KROQ_SCALE_3600_F32;

    __shared__ float s_had[HAD_SMEM];
    const int h128 = (h_out_mode == KROQ_HMODE_H128);
    const int row_span = h128 ? 128 : ROWS_PER_BLOCK;
    const int n0 = (int)blockIdx.x * row_span;
    if (n0 >= N) return;

    const int store_smem = (h_out_mode == KROQ_HMODE_H16 || h_out_mode == KROQ_HMODE_H128) ? 1 : 0;
    if (store_smem) {
        for (int i = tid; i < HAD_SMEM; i += nthreads) s_had[i] = 0.0f;
        __syncthreads();
    }

    for (int base = 0; base < row_span; base += ROWS_PER_BLOCK) {
        const int base_row = n0 + base;
        int rows[ROWS_PER_WARP];
        const uint16_t* row_ptrs[ROWS_PER_WARP];
        int32_t iacc[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            rows[r] = base_row + r * WARPS_PER_BLOCK + wid;
            const int live = (rows[r] >= 0 && rows[r] < N && rows[r] < n0 + row_span);
            const int safe_row = live ? rows[r] : 0;
            row_ptrs[r] = packed_w + (size_t)safe_row * (size_t)n_tiles * (size_t)U32_T * 2u;
            iacc[r] = 0;
        }

        uint32_t w_lo[ROWS_PER_WARP], w_hi[ROWS_PER_WARP];
        if (n_tiles > 0) {
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; r++) {
                const int live = (rows[r] >= 0 && rows[r] < N && rows[r] < n0 + row_span);
                if (live) kroq_warp_fetch_raw_u16<RUNG>(row_ptrs[r], lane, aligned_w, w_lo[r], w_hi[r]);
                else { w_lo[r] = 0u; w_hi[r] = 0u; }
            }
        }

        for (int ti = 0; ti < n_tiles; ti++) {
            const int k0 = ti * 256 + lane * 8;
            uint2 xv = kroq_load_u2_i8_bounded(x_i8, k0, K, aligned_x);
            uint32_t next_lo[ROWS_PER_WARP], next_hi[ROWS_PER_WARP];
            if (ti + 1 < n_tiles) {
                const size_t w_off = (size_t)(ti + 1) * (size_t)U32_T * 2u;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; r++) {
                    const int live = (rows[r] >= 0 && rows[r] < N && rows[r] < n0 + row_span);
                    if (live) kroq_warp_fetch_raw_u16<RUNG>(row_ptrs[r] + w_off, lane, aligned_w, next_lo[r], next_hi[r]);
                    else { next_lo[r] = 0u; next_hi[r] = 0u; }
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; r++) {
                uint32_t s[8];
                kroq_warp_shfl_extract8<RUNG, B_BITS>(w_lo[r], w_hi[r], lane, s);
                uint32_t q0 = kroq_quad_3600_i8x4_premasked(s[0], s[1], s[2], s[3]);
                uint32_t q1 = kroq_quad_3600_i8x4_premasked(s[4], s[5], s[6], s[7]);
                iacc[r] = kroq_dp4a_s8(xv.x, q0, iacc[r]);
                iacc[r] = kroq_dp4a_s8(xv.y, q1, iacc[r]);
            }
            if (ti + 1 < n_tiles) {
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; r++) {
                    w_lo[r] = next_lo[r];
                    w_hi[r] = next_hi[r];
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; r++) {
            float acc = (float)kroq_warp_sum_i32(iacc[r]) * combined_scale;
            const int live = (rows[r] >= 0 && rows[r] < N && rows[r] < n0 + row_span);
            if (store_smem) {
                if (lane == 0) {
                    const int slot = rows[r] - n0;
                    if (slot >= 0 && slot < HAD_SMEM) s_had[slot] = live ? acc : 0.0f;
                }
            } else if (lane == 0 && live) {
                float sc = svh_f16 ? __half2float(__ushort_as_half(svh_f16[rows[r]])) : 1.0f;
                y_out[rows[r]] = acc * sc;
            }
        }
        if (store_smem) __syncthreads();
        if (!store_smem) break;
    }

    if (store_smem) {
        if (h_out_mode == KROQ_HMODE_H16) {
            for (int g = 0; g < row_span; g += 16) {
                kroq_smem_fwht_inplace(s_had + g, 16, KROQ_INV_SQRT16, tid, nthreads);
            }
        } else {
            kroq_smem_fwht_inplace(s_had, 128, KROQ_INV_SQRT128, tid, nthreads);
        }
        for (int i = tid; i < row_span; i += nthreads) {
            const int out_row = n0 + i;
            if (out_row < N) {
                float sc = svh_f16 ? __half2float(__ushort_as_half(svh_f16[out_row])) : 1.0f;
                y_out[out_row] = s_had[i] * sc;
            }
        }
    }
}

// =========================================================================
// KERNEL 4: Dedicated Multi-Row Decode M = 4 / 8 / 16 (W8A8 dp4a & FP16)
//   Decodes each weight ONCE per tile, reuses across all MR input rows!
// =========================================================================
template <int MR, int WARPS_PER_BLOCK, int RUNG, int B_BITS>
__global__ void kroq_decode_mrow_w8a8(
    const int8_t*   __restrict__ A_i8,   // [M, K]
    const uint16_t* __restrict__ packed_w,
    int32_t*        __restrict__ C_i32,  // [M, N]
    int M,
    int N,
    int K
) {
    constexpr int U32_T = kroq_rung_u32_per_tile<RUNG>();
    const int lane = (int)threadIdx.x & 31;
    const int wid  = (int)threadIdx.x >> 5;
    const int row_n = (int)blockIdx.x * WARPS_PER_BLOCK + wid;
    const int m0    = (int)blockIdx.y * MR;
    if (row_n >= N || m0 >= M) return;

    const int n_tiles = (K > 0) ? (K >> 8) : 0;
    const int m_rem   = (M - m0 < MR) ? (M - m0) : MR;
    const uint16_t* row_ptr = packed_w + (size_t)row_n * (size_t)n_tiles * (size_t)U32_T * 2u;
    const int aligned_w = kroq_ptr_aligned(row_ptr, 4u);

    int32_t acc[MR];
    #pragma unroll
    for (int m = 0; m < MR; m++) acc[m] = 0;

    uint32_t w_lo = 0u, w_hi = 0u;
    if (n_tiles > 0) {
        kroq_warp_fetch_raw_u16<RUNG>(row_ptr, lane, aligned_w, w_lo, w_hi);
    }

    for (int ti = 0; ti < n_tiles; ti++) {
        uint32_t next_lo = 0u, next_hi = 0u;
        if (ti + 1 < n_tiles) {
            kroq_warp_fetch_raw_u16<RUNG>(row_ptr + (size_t)(ti + 1) * (size_t)U32_T * 2u, lane, aligned_w, next_lo, next_hi);
        }
        uint32_t s[8];
        kroq_warp_shfl_extract8<RUNG, B_BITS>(w_lo, w_hi, lane, s);
        uint32_t q0 = kroq_quad_3600_i8x4_premasked(s[0], s[1], s[2], s[3]);
        uint32_t q1 = kroq_quad_3600_i8x4_premasked(s[4], s[5], s[6], s[7]);

        const int a_off = ti * 256 + lane * 8;
        #pragma unroll
        for (int m = 0; m < MR; m++) {
            if (m < m_rem) {
                const int8_t* ap = A_i8 + (size_t)(m0 + m) * (size_t)K;
                uint2 av = kroq_load_u2_i8_bounded(ap, a_off, K, kroq_ptr_aligned(ap, 8u));
                acc[m] = kroq_dp4a_s8(av.x, q0, acc[m]);
                acc[m] = kroq_dp4a_s8(av.y, q1, acc[m]);
            }
        }
        w_lo = next_lo;
        w_hi = next_hi;
    }

    #pragma unroll
    for (int m = 0; m < MR; m++) {
        int32_t v = kroq_warp_sum_i32(acc[m]);
        if (lane == 0 && m < m_rem) {
            C_i32[(size_t)(m0 + m) * (size_t)N + (size_t)row_n] = v;
        }
    }
}

template <int MR, int WARPS_PER_BLOCK, int RUNG, int B_BITS>
__global__ void kroq_decode_mrow_f16(
    const float*    __restrict__ X_f32,  // [M, K]
    const uint16_t* __restrict__ packed_w,
    float*          __restrict__ Y_f32,  // [M, N]
    int M,
    int N,
    int K
) {
    constexpr int U32_T = kroq_rung_u32_per_tile<RUNG>();
    const int lane = (int)threadIdx.x & 31;
    const int wid  = (int)threadIdx.x >> 5;
    const int row_n = (int)blockIdx.x * WARPS_PER_BLOCK + wid;
    const int m0    = (int)blockIdx.y * MR;
    if (row_n >= N || m0 >= M) return;

    const int n_tiles = (K > 0) ? (K >> 8) : 0;
    const int m_rem   = (M - m0 < MR) ? (M - m0) : MR;
    const uint16_t* row_ptr = packed_w + (size_t)row_n * (size_t)n_tiles * (size_t)U32_T * 2u;
    const int aligned_w = kroq_ptr_aligned(row_ptr, 4u);

    float acc[MR];
    #pragma unroll
    for (int m = 0; m < MR; m++) acc[m] = 0.0f;

    uint32_t w_lo = 0u, w_hi = 0u;
    if (n_tiles > 0) {
        kroq_warp_fetch_raw_u16<RUNG>(row_ptr, lane, aligned_w, w_lo, w_hi);
    }

    for (int ti = 0; ti < n_tiles; ti++) {
        uint32_t next_lo = 0u, next_hi = 0u;
        if (ti + 1 < n_tiles) {
            kroq_warp_fetch_raw_u16<RUNG>(row_ptr + (size_t)(ti + 1) * (size_t)U32_T * 2u, lane, aligned_w, next_lo, next_hi);
        }
        uint32_t s[8];
        kroq_warp_shfl_extract8<RUNG, B_BITS>(w_lo, w_hi, lane, s);
        float2 f01 = __half22float2(kroq_pair_cubic02_h2_premasked(s[0], s[1]));
        float2 f23 = __half22float2(kroq_pair_cubic02_h2_premasked(s[2], s[3]));
        float2 f45 = __half22float2(kroq_pair_cubic02_h2_premasked(s[4], s[5]));
        float2 f67 = __half22float2(kroq_pair_cubic02_h2_premasked(s[6], s[7]));

        const int k0 = ti * 256 + lane * 8;
        #pragma unroll
        for (int m = 0; m < MR; m++) {
            if (m < m_rem) {
                const float* xr = X_f32 + (size_t)(m0 + m) * (size_t)K;
                const int aligned_x = kroq_ptr_aligned(xr, 16u);
                float4 xv0 = kroq_load_f4_bounded(xr, k0 + 0, K, aligned_x);
                float4 xv1 = kroq_load_f4_bounded(xr, k0 + 4, K, aligned_x);
                float a = acc[m];
                a = fmaf(f01.x, xv0.x, a);
                a = fmaf(f01.y, xv0.y, a);
                a = fmaf(f23.x, xv0.z, a);
                a = fmaf(f23.y, xv0.w, a);
                a = fmaf(f45.x, xv1.x, a);
                a = fmaf(f45.y, xv1.y, a);
                a = fmaf(f67.x, xv1.z, a);
                a = fmaf(f67.y, xv1.w, a);
                acc[m] = a;
            }
        }
        w_lo = next_lo;
        w_hi = next_hi;
    }

    #pragma unroll
    for (int m = 0; m < MR; m++) {
        float v = kroq_warp_sum_f32(acc[m]);
        if (lane == 0 && m < m_rem) {
            Y_f32[(size_t)(m0 + m) * (size_t)N + (size_t)row_n] = v;
        }
    }
}

// =========================================================================
// KERNEL 5: High-Throughput Specialized Tiled Prefill Kernels
//   (A) pft64      : BM=64,  BN=64,  BK=64, 256 threads (20 KB SMEM, 2 blks/SM!)
//   (B) pft128x64  : BM=128, BN=64,  BK=64, 256 threads (30 KB SMEM, 2x sB reuse!)
//   (C) pft128x128 : BM=128, BN=128, BK=64, 512 threads (40 KB SMEM, 2x sA+sB reuse!)
//
//   - SM80+: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (IMMA.16832.S8.S8)
//   - SM75 : zero-bank-conflict LDS.128 (uint4) dp4a.s32.s32 micro-kernels!
//            (up to 10.67 dp4a per LDS.128 vs 2.0 dp4a/LDS baseline)
// =========================================================================

// Helper: SM80+ m16n8k32 MMA wrapper
__device__ __forceinline__ void kroq_mma_m16n8k32_s8(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3])
    );
#else
    (void)d; (void)a; (void)b;
#endif
}

// Helper: cooperative load sA[BM][80] and decode sB[BN][80] for BK=64
template <int BM, int BN, int NTHREADS, int RUNG, int B_BITS>
__device__ __forceinline__ void kroq_tile_load_ab(
    int8_t sA[BM][80],
    int8_t sB[BN][80],
    const int8_t*   __restrict__ A_i8,
    const uint16_t* __restrict__ packed_w,
    int M, int N, int K,
    int tile_m, int tile_n, int k0,
    int n_tiles, int total_bits, int total_u16, int ka, int frac,
    int tid
) {
    const int ti = k0 >> 8;
    const int base_sub_k = k0 & 255;

    // Load A: 4 uint4 chunks per row (BK=64 bytes)
    #pragma unroll
    for (int idx = tid; idx < BM * 4; idx += NTHREADS) {
        const int r = idx >> 2;
        const int c = (idx & 3) * 16;
        const int gm = tile_m + r;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        if (gm < M) {
            const int8_t* ap = A_i8 + (size_t)gm * (size_t)K;
            va = kroq_load_u4_i8_bounded(ap, k0 + c, K, kroq_ptr_aligned(ap, 16u));
        }
        *reinterpret_cast<uint4*>(&sA[r][c]) = va;
    }

    // Load+Decode B: 4 uint4 chunks per row (64 weights/row -> 16 weights/thread!)
    #pragma unroll
    for (int idx = tid; idx < BN * 4; idx += NTHREADS) {
        const int r = idx >> 2;
        const int c = (idx & 3) * 16;
        const int gn = tile_n + r;
        uint4 vb = make_uint4(0u, 0u, 0u, 0u);
        if (gn < N && (k0 + c) < K) {
            vb = kroq_load16_3600_i8<RUNG, B_BITS>(
                packed_w, gn, ti, base_sub_k + c, n_tiles, total_bits, total_u16, ka, frac);
        }
        *reinterpret_cast<uint4*>(&sB[r][c]) = vb;
    }
}

// --- (A) pft64: BM=64, BN=64, BK=64, 256 threads (20 KB SMEM) ---
template <int RUNG, int B_BITS>
__global__ __launch_bounds__(256, 2) void kroq_prefill_pft64(
    const int8_t*   __restrict__ A_i8,
    const uint16_t* __restrict__ packed_w,
    int32_t*        __restrict__ C_i32,
    int M, int N, int K,
    int ka, int frac
) {
    constexpr int BM = 64, BN = 64, BK = 64, BK_STRIDE = 80;
    __shared__ __align__(16) int8_t sA[2][BM][BK_STRIDE];
    __shared__ __align__(16) int8_t sB[2][BN][BK_STRIDE];

    const int tid    = (int)threadIdx.x;
    const int tile_m = (int)blockIdx.y * BM;
    const int tile_n = (int)blockIdx.x * BN;
    const int n_tiles    = K >> 8;
    const int total_bits = ka * 256 + (frac ? 128 : 0);
    const int total_u16  = total_bits >> 4;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 2;  // 0..1 (32 M-rows/warp)
    const int wn   = wid & 3;   // 0..3 (16 N-cols/warp)
    const int g    = lane >> 2; // 0..7
    const int l    = lane & 3;  // 0..3
    int32_t d[2][2][4] = {{{0}}};
#else
    // SM75 LDS.128 dp4a: ty in 0..15 (4 M-rows/thread), tx in 0..15 (4 N-cols/thread)
    const int ty = tid >> 4;
    const int tx = tid & 15;
    int32_t d[4][4] = {{0}};
#endif

    int buf = 0;
    if (K > 0) {
        kroq_tile_load_ab<BM, BN, 256, RUNG, B_BITS>(
            sA[0], sB[0], A_i8, packed_w, M, N, K, tile_m, tile_n, 0,
            n_tiles, total_bits, total_u16, ka, frac, tid);
    }
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next_k   = k0 + BK;
        const int next_buf = buf ^ 1;
        if (next_k < K) {
            kroq_tile_load_ab<BM, BN, 256, RUNG, B_BITS>(
                sA[next_buf], sB[next_buf], A_i8, packed_w, M, N, K, tile_m, tile_n, next_k,
                n_tiles, total_bits, total_u16, ka, frac, tid);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint32_t a_frag[2][4];
            uint32_t b_frag[2][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int mr = wm * 32 + mi * 16;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g][ks + 4 * l]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g + 8][ks + 4 * l]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g][ks + 4 * l + 16]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g + 8][ks + 4 * l + 16]);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                const int nc = wn * 16 + ni * 8;
                b_frag[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[buf][nc + g][ks + 4 * l]);
                b_frag[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[buf][nc + g][ks + 4 * l + 16]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < 2; ni++)
                    kroq_mma_m16n8k32_s8(d[mi][ni], a_frag[mi], b_frag[ni]);
        }
#else
        // 16B (uint4) vectorized SMEM reads: 8 LDS.128 -> 64 dp4a (8.0 dp4a/LDS!)
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint4 bv[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                bv[ni] = *reinterpret_cast<const uint4*>(&sB[buf][tx + 16 * ni][ks]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; mi++) {
                uint4 av = *reinterpret_cast<const uint4*>(&sA[buf][ty * 4 + mi][ks]);
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    int32_t acc = d[mi][ni];
                    acc = kroq_dp4a_s8(av.x, bv[ni].x, acc);
                    acc = kroq_dp4a_s8(av.y, bv[ni].y, acc);
                    acc = kroq_dp4a_s8(av.z, bv[ni].z, acc);
                    acc = kroq_dp4a_s8(av.w, bv[ni].w, acc);
                    d[mi][ni] = acc;
                }
            }
        }
#endif
        __syncthreads();
        buf = next_buf;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        const int r0 = tile_m + wm * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            const int c0 = tile_n + wn * 16 + ni * 8 + 2 * l;
            const int c1 = c0 + 1;
            if (r0 < M && c0 < N) C_i32[(size_t)r0 * (size_t)N + c0] = d[mi][ni][0];
            if (r0 < M && c1 < N) C_i32[(size_t)r0 * (size_t)N + c1] = d[mi][ni][1];
            if (r1 < M && c0 < N) C_i32[(size_t)r1 * (size_t)N + c0] = d[mi][ni][2];
            if (r1 < M && c1 < N) C_i32[(size_t)r1 * (size_t)N + c1] = d[mi][ni][3];
        }
    }
#else
    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        const int r = tile_m + ty * 4 + mi;
        if (r < M) {
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int c = tile_n + tx + 16 * ni;
                if (c < N) C_i32[(size_t)r * (size_t)N + c] = d[mi][ni];
            }
        }
    }
#endif
}

// --- (B) pft128x64: BM=128, BN=64, BK=64, 256 threads (30 KB SMEM, 2x sB reuse!) ---
template <int RUNG, int B_BITS>
__global__ __launch_bounds__(256, 1) void kroq_prefill_pft128x64(
    const int8_t*   __restrict__ A_i8,
    const uint16_t* __restrict__ packed_w,
    int32_t*        __restrict__ C_i32,
    int M, int N, int K,
    int ka, int frac
) {
    constexpr int BM = 128, BN = 64, BK = 64, BK_STRIDE = 80;
    __shared__ __align__(16) int8_t sA[2][BM][BK_STRIDE];
    __shared__ __align__(16) int8_t sB[2][BN][BK_STRIDE];

    const int tid    = (int)threadIdx.x;
    const int tile_m = (int)blockIdx.y * BM;
    const int tile_n = (int)blockIdx.x * BN;
    const int n_tiles    = K >> 8;
    const int total_bits = ka * 256 + (frac ? 128 : 0);
    const int total_u16  = total_bits >> 4;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 8 warps = 4 (M) x 2 (N); each warp computes 32x32 (2x4 m16n8k32 MMAs)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 1;  // 0..3 (32 M-rows/warp)
    const int wn   = wid & 1;   // 0..1 (32 N-cols/warp)
    const int g    = lane >> 2; // 0..7
    const int l    = lane & 3;  // 0..3
    int32_t d[2][4][4] = {{{0}}};
#else
    // SM75 LDS.128 dp4a: ty in 0..15 (8 M-rows/thread), tx in 0..15 (4 N-cols/thread)
    // 12 LDS.128 -> 128 dp4a (10.67 dp4a/LDS!)
    const int ty = tid >> 4;
    const int tx = tid & 15;
    int32_t d[8][4] = {{0}};
#endif

    int buf = 0;
    if (K > 0) {
        kroq_tile_load_ab<BM, BN, 256, RUNG, B_BITS>(
            sA[0], sB[0], A_i8, packed_w, M, N, K, tile_m, tile_n, 0,
            n_tiles, total_bits, total_u16, ka, frac, tid);
    }
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next_k   = k0 + BK;
        const int next_buf = buf ^ 1;
        if (next_k < K) {
            kroq_tile_load_ab<BM, BN, 256, RUNG, B_BITS>(
                sA[next_buf], sB[next_buf], A_i8, packed_w, M, N, K, tile_m, tile_n, next_k,
                n_tiles, total_bits, total_u16, ka, frac, tid);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint32_t a_frag[2][4];
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int mr = wm * 32 + mi * 16;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g][ks + 4 * l]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g + 8][ks + 4 * l]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g][ks + 4 * l + 16]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g + 8][ks + 4 * l + 16]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int nc = wn * 32 + ni * 8;
                b_frag[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[buf][nc + g][ks + 4 * l]);
                b_frag[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[buf][nc + g][ks + 4 * l + 16]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++)
                    kroq_mma_m16n8k32_s8(d[mi][ni], a_frag[mi], b_frag[ni]);
        }
#else
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint4 bv[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                bv[ni] = *reinterpret_cast<const uint4*>(&sB[buf][tx + 16 * ni][ks]);
            }
            #pragma unroll
            for (int mi = 0; mi < 8; mi++) {
                uint4 av = *reinterpret_cast<const uint4*>(&sA[buf][ty * 8 + mi][ks]);
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    int32_t acc = d[mi][ni];
                    acc = kroq_dp4a_s8(av.x, bv[ni].x, acc);
                    acc = kroq_dp4a_s8(av.y, bv[ni].y, acc);
                    acc = kroq_dp4a_s8(av.z, bv[ni].z, acc);
                    acc = kroq_dp4a_s8(av.w, bv[ni].w, acc);
                    d[mi][ni] = acc;
                }
            }
        }
#endif
        __syncthreads();
        buf = next_buf;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        const int r0 = tile_m + wm * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            const int c0 = tile_n + wn * 32 + ni * 8 + 2 * l;
            const int c1 = c0 + 1;
            if (r0 < M && c0 < N) C_i32[(size_t)r0 * (size_t)N + c0] = d[mi][ni][0];
            if (r0 < M && c1 < N) C_i32[(size_t)r0 * (size_t)N + c1] = d[mi][ni][1];
            if (r1 < M && c0 < N) C_i32[(size_t)r1 * (size_t)N + c0] = d[mi][ni][2];
            if (r1 < M && c1 < N) C_i32[(size_t)r1 * (size_t)N + c1] = d[mi][ni][3];
        }
    }
#else
    #pragma unroll
    for (int mi = 0; mi < 8; mi++) {
        const int r = tile_m + ty * 8 + mi;
        if (r < M) {
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int c = tile_n + tx + 16 * ni;
                if (c < N) C_i32[(size_t)r * (size_t)N + c] = d[mi][ni];
            }
        }
    }
#endif
}

// --- (C) pft128x128: BM=128, BN=128, BK=64, 512 threads (40 KB SMEM, 2x sA+sB reuse!) ---
template <int RUNG, int B_BITS>
__global__ __launch_bounds__(512, 1) void kroq_prefill_pft128x128(
    const int8_t*   __restrict__ A_i8,
    const uint16_t* __restrict__ packed_w,
    int32_t*        __restrict__ C_i32,
    int M, int N, int K,
    int ka, int frac
) {
    constexpr int BM = 128, BN = 128, BK = 64, BK_STRIDE = 80;
    __shared__ __align__(16) int8_t sA[2][BM][BK_STRIDE];
    __shared__ __align__(16) int8_t sB[2][BN][BK_STRIDE];

    const int tid    = (int)threadIdx.x;
    const int tile_m = (int)blockIdx.y * BM;
    const int tile_n = (int)blockIdx.x * BN;
    const int n_tiles    = K >> 8;
    const int total_bits = ka * 256 + (frac ? 128 : 0);
    const int total_u16  = total_bits >> 4;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // 16 warps = 4 (M) x 4 (N); each warp computes 32x32 (2x4 m16n8k32 MMAs)
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 2;  // 0..3 (32 M-rows/warp)
    const int wn   = wid & 3;   // 0..3 (32 N-cols/warp)
    const int g    = lane >> 2; // 0..7
    const int l    = lane & 3;  // 0..3
    int32_t d[2][4][4] = {{{0}}};
#else
    // SM75 LDS.128 dp4a: ty in 0..15 (100% uniform 32-way sA broadcast!), tx in 0..31 (128B coalesced C!)
    const int ty = tid >> 5;
    const int tx = tid & 31;
    int32_t d[8][4] = {{0}};
#endif

    int buf = 0;
    if (K > 0) {
        kroq_tile_load_ab<BM, BN, 512, RUNG, B_BITS>(
            sA[0], sB[0], A_i8, packed_w, M, N, K, tile_m, tile_n, 0,
            n_tiles, total_bits, total_u16, ka, frac, tid);
    }
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next_k   = k0 + BK;
        const int next_buf = buf ^ 1;
        if (next_k < K) {
            kroq_tile_load_ab<BM, BN, 512, RUNG, B_BITS>(
                sA[next_buf], sB[next_buf], A_i8, packed_w, M, N, K, tile_m, tile_n, next_k,
                n_tiles, total_bits, total_u16, ka, frac, tid);
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 32) {
            uint32_t a_frag[2][4];
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int mr = wm * 32 + mi * 16;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g][ks + 4 * l]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g + 8][ks + 4 * l]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g][ks + 4 * l + 16]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&sA[buf][mr + g + 8][ks + 4 * l + 16]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int nc = wn * 32 + ni * 8;
                b_frag[ni][0] = *reinterpret_cast<const uint32_t*>(&sB[buf][nc + g][ks + 4 * l]);
                b_frag[ni][1] = *reinterpret_cast<const uint32_t*>(&sB[buf][nc + g][ks + 4 * l + 16]);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++)
                    kroq_mma_m16n8k32_s8(d[mi][ni], a_frag[mi], b_frag[ni]);
        }
#else
        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint4 bv[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                bv[ni] = *reinterpret_cast<const uint4*>(&sB[buf][tx + 32 * ni][ks]);
            }
            #pragma unroll
            for (int mi = 0; mi < 8; mi++) {
                uint4 av = *reinterpret_cast<const uint4*>(&sA[buf][ty * 8 + mi][ks]);
                #pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    int32_t acc = d[mi][ni];
                    acc = kroq_dp4a_s8(av.x, bv[ni].x, acc);
                    acc = kroq_dp4a_s8(av.y, bv[ni].y, acc);
                    acc = kroq_dp4a_s8(av.z, bv[ni].z, acc);
                    acc = kroq_dp4a_s8(av.w, bv[ni].w, acc);
                    d[mi][ni] = acc;
                }
            }
        }
#endif
        __syncthreads();
        buf = next_buf;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        const int r0 = tile_m + wm * 32 + mi * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            const int c0 = tile_n + wn * 32 + ni * 8 + 2 * l;
            const int c1 = c0 + 1;
            if (r0 < M && c0 < N) C_i32[(size_t)r0 * (size_t)N + c0] = d[mi][ni][0];
            if (r0 < M && c1 < N) C_i32[(size_t)r0 * (size_t)N + c1] = d[mi][ni][1];
            if (r1 < M && c0 < N) C_i32[(size_t)r1 * (size_t)N + c0] = d[mi][ni][2];
            if (r1 < M && c1 < N) C_i32[(size_t)r1 * (size_t)N + c1] = d[mi][ni][3];
        }
    }
#else
    #pragma unroll
    for (int mi = 0; mi < 8; mi++) {
        const int r = tile_m + ty * 8 + mi;
        if (r < M) {
            #pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int c = tile_n + tx + 32 * ni;
                if (c < N) C_i32[(size_t)r * (size_t)N + c] = d[mi][ni];
            }
        }
    }
#endif
}
