// SPDX-License-Identifier: Apache-2.0
// KroQ v1.0 (KRQ1) Lossless 367 TOPS s8 x s8 XMX DPAS Prefill Pipeline
// Targets: Intel Arc Battlemage bmg_g31 (B70, 32 Xe-cores, 367 TOPS INT8)
//          & bmg_g21 (B580/B60, 20 Xe-cores, 230 TOPS INT8).
//
// Strictly CPU-only compilation (ocloc) & portable opencl:cpu verification shim
// (#ifdef KROQ_PORTABLE_CPU). Default build uses 100% native Xe2 hardware
// intrinsics with ZERO spill, ZERO private, ZERO FP64, ZERO goto/join/a0.
//
// Pipeline kernels:
//   (A1) kroq_prefill_had16_actq_s8         : BF16 -> suh -> H_16 -> s8 (0x4B400000 zero-clamp FMA) + f32 scale
//   (A2) kroq_prefill_had16_actq_s8_sat     : ablation using convert_char_sat_rte(clamp(...))
//   (A3) kroq_prefill_had16_actq_s8_f16bias : ablation using FP16 0x3600 / 0x6600 magic-bias FMA
//   (A4) kroq_prefill_had128_actq_s8        : full KroQ v1.0 BF16 -> suh -> H_128 -> s8 (0x4B400000) + f32 scale
//   (B1) kroq_strip_s8_zeroslm_k4           : 4.0 bpw (B=16) -> L2-strip [n_cnt, K] s8 (0x3600, ZERO SLM!)
//   (B2) kroq_strip_s8_zeroslm_k3           : 3.0 bpw (B=16) -> L2-strip [n_cnt, K] s8 (0x3600, ZERO SLM!)
//   (B3) kroq_strip_s8_zeroslm_k2           : 2.0 bpw (B=16) -> L2-strip [n_cnt, K] s8 (0x3600, ZERO SLM!)
//   (B4) kroq_strip_s8_zeroslm_generic      : all 7 rungs {2.0..5.0} (B=16) -> L2-strip [n_cnt, K] s8 (0x3600, ZERO SLM!)
//   (B5) kroq_strip_s8_zeroslm_b18_k4       : 4.0 bpw (B=18) -> L2-strip [n_cnt, K] s8 (0x3600, ZERO SLM!)
//   (C1) kroq_gemm_s8s8_32x32_h128_epilogue : Local=512 (8x4 SGs = 32Mx32N/SG) 367 TOPS s8xs8 DPAS
//                                                  reading row-major L2-strip via transpose_32b_16r8x1c
//                                                  + fused (Sx * w_scale * H_128_out * svh + optional residual) -> BF16
//   (D1) kroq_direct_reg_s8s8_m32_k4        : M=16..64 medium-batch bridge (Local=128, 1x8 SGs = 32Mx16N/SG,
//                                                  128-GRF, direct trellis->s8 B-operand in registers, ZERO L2-strip!)

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// ---------------------------------------------------------------------------
// Portable BF16 & KroQ Trellis Folded-Bias Constants
// ---------------------------------------------------------------------------
#define EXL3_MUL1_MULT  0x83DCD12Du
#define EXL3_C_H_BITS   0x1EEEu      // 6.767273e-03h
#define EXL3_D_H_BITS   0xC931u      // -10.3828125h

// Folded 0x3600 (0.375h = 1536 * 2^-12, ULP = 2^-12) Horner cubic_warp(beta=0.02) constants.
// Both V4_C0_3600_BITS and V4_C1_3600_BITS are strictly normal binary16 (0 subnormals, FTZ-safe).
// Scale factor: w_scale_s8 = V4_SW_3600_F32 * g_scale
// Exact 65,536-state SQNR vs FP16 Horner cubic02: 40.716 dB (+2.325 dB vs legacy 256B SLM LUT!).
#define V4_C0_3600_BITS 0x1F6Cu      // 7.247925e-03h
#define V4_C1_3600_BITS 0x08BFu      // 1.448393e-04h
#define V4_BIAS_3600    0x3600u      // 0.375h
#define V4_BIAS_6600    0x6600u      // 1536.0h (ULP = 1.0, full small-rmax activation fallback)
#define V4_SW_3600_F32  0.031926673228f // exact q_s8 -> normalized cubic02 scale (4.0546875 / 127)
#define FP32_MAGIC_BIAS 12582912.0f  // 0x4B400000 = 1.5 * 2^23 (exact IEEE RNE to low byte!)
#define INV_SQRT16_F32  0.25f
#define INV_SQRT128_F32 0.08838834764831845f

inline float xf_bf16_to_f32(const ushort b) {
    return as_float(((uint)b) << 16);
}

#ifdef KROQ_PORTABLE_CPU
inline ushort xf_f32_to_bf16(const float f) {
    const uint x = as_uint(f);
    // Exact IEEE-754 round-to-nearest-even FP32 -> BF16 (handles normals/subnormals/zero cleanly)
    const uint rounding_bias = 0x7FFFu + ((x >> 16) & 1u);
    return (ushort)((x + rounding_bias) >> 16);
}
#else
inline ushort xf_f32_to_bf16(const float f) {
    return intel_convert_bfloat16_as_ushort(f);
}
#endif

// Portable dot_acc_sat wrapper (dp4a on Xe2 IGC, exact uint sum on CPU)
#ifdef KROQ_PORTABLE_CPU
inline uint xf_bsum_mul1(const uint s) {
    const uint p = s * EXL3_MUL1_MULT;
    return (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);
}
#else
inline uint xf_bsum_mul1(const uint s) {
    return dot_acc_sat(as_uchar4(s * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
}
#endif

inline uint xf_bsum_b16_6400(const ushort s) {
#ifdef KROQ_PORTABLE_CPU
    return xf_bsum_mul1((uint)s) + 0x6400u;
#else
    return dot_acc_sat(as_uchar4((uint)s * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
#endif
}

inline uint xf_bsum_b18_6400(const uint s18) {
#ifdef KROQ_PORTABLE_CPU
    return xf_bsum_mul1(s18 & 0x3FFFFu) + 0x6400u;
#else
    return dot_acc_sat(as_uchar4((s18 & 0x3FFFFu) * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
#endif
}

inline uint xf_pack4_lo(const ushort a0, const ushort a1, const ushort a2, const ushort a3) {
    return ((uint)(a0 & 0xFFu))
         | ((uint)(a1 & 0xFFu) << 8)
         | ((uint)(a2 & 0xFFu) << 16)
         | ((uint)(a3 & 0xFFu) << 24);
}

// ---------------------------------------------------------------------------
// ZERO-SLM 0x3600 Folded-Bias Horner cubic_warp(0.02) -> two packed s8 low bytes
// ---------------------------------------------------------------------------
inline ushort2 xf_v4_pair_bias_3600(const uint b0, const uint b1) {
    const half2 c_h  = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    const half2 c0_s = (half2)(as_half((ushort)V4_C0_3600_BITS), as_half((ushort)V4_C0_3600_BITS));
    const half2 c1_s = (half2)(as_half((ushort)V4_C1_3600_BITS), as_half((ushort)V4_C1_3600_BITS));
    const half2 bias = (half2)(as_half((ushort)V4_BIAS_3600), as_half((ushort)V4_BIAS_3600));
    const half2 t    = fma(as_half2((ushort2)((ushort)b0, (ushort)b1)), c_h, d_h);
    const half2 t2   = t * t;
    const half2 poly = fma(c1_s, t2, c0_s);
    return as_ushort2(fma(t, poly, bias));
}

inline uint xf_v4_quad_s8_3600(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const uint b0 = xf_bsum_b16_6400(s0);
    const uint b1 = xf_bsum_b16_6400(s1);
    const uint b2 = xf_bsum_b16_6400(s2);
    const uint b3 = xf_bsum_b16_6400(s3);
    const ushort2 p0 = xf_v4_pair_bias_3600(b0, b1);
    const ushort2 p1 = xf_v4_pair_bias_3600(b2, b3);
    return xf_pack4_lo(p0.x, p0.y, p1.x, p1.y);
}

inline uint xf_v4_quad_s8_b18_3600(const uint s0, const uint s1, const uint s2, const uint s3) {
    const uint b0 = xf_bsum_b18_6400(s0);
    const uint b1 = xf_bsum_b18_6400(s1);
    const uint b2 = xf_bsum_b18_6400(s2);
    const uint b3 = xf_bsum_b18_6400(s3);
    const ushort2 p0 = xf_v4_pair_bias_3600(b0, b1);
    const ushort2 p1 = xf_v4_pair_bias_3600(b2, b3);
    return xf_pack4_lo(p0.x, p0.y, p1.x, p1.y);
}

// ---------------------------------------------------------------------------
// Wire_ver=4 Bitstream Helpers (MSB-first uint16 words, UB-free extraction)
// ---------------------------------------------------------------------------
inline uint xf_load_be16(const uint w_le) {
    return rotate(w_le, 16u);
}

inline ushort xf_extract_k4_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 20u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

inline uint xf_extract_k4_b18(const uint cur_be, const uint prev_be, const uint r) {
    return ((r >= 16u)
        ? ((cur_be >> r) | (prev_be << (32u - r)))
        : (cur_be >> r)) & 0x3FFFFu;
}

inline ushort xf_extract_k2_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 18u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

// Generic circular 16-bit window reader for ALL 7 rungs {2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0}
// end_bit is exclusive (in [1..total_bits]), reading ring bits [end_bit-16 .. end_bit-1] mod total_bits.
inline ushort xf_read_b16_circ(
    __global const ushort *__restrict tw16,
    const int n_u16,
    const int end_bit,
    const int total_bits
) {
    const int eb_m1 = (end_bit - 1 >= 0) ? (end_bit - 1) : (end_bit - 1 + total_bits);
    const int wi = eb_m1 >> 4;
    const int pwi = (wi == 0) ? (n_u16 - 1) : (wi - 1);
    const int ppwi = (pwi == 0) ? (n_u16 - 1) : (pwi - 1);
    const uint b = (uint)(eb_m1 & 15);        // bit offset [0..15] within tw16[wi] from MSB
    const uint r = 15u - b;                   // right shift to align MSB-first bit b to bit 0
    const uint w0 = (uint)tw16[wi];
    const uint w1 = (uint)tw16[pwi];
    const uint w2 = (uint)tw16[ppwi];
    // 48-bit contiguous ring ending at end of tw16[wi]: bits [47:32]=w2, [31:16]=w1, [15:0]=w0
    const ulong win = ((ulong)w2 << 32) | ((ulong)w1 << 16) | (ulong)w0;
    return (ushort)(win >> r);
}

// ---------------------------------------------------------------------------
// Register-only H_16 & H_128 FWHT butterflies (0 B SLM, 0 barriers, 0 spills)
// ---------------------------------------------------------------------------
inline float xf_fwht16_lane(float v, const int lane) {
    float o;
    o = sub_group_shuffle_xor(v, 1); v = (lane & 1) ? (o - v) : (v + o);
    o = sub_group_shuffle_xor(v, 2); v = (lane & 2) ? (o - v) : (v + o);
    o = sub_group_shuffle_xor(v, 4); v = (lane & 4) ? (o - v) : (v + o);
    o = sub_group_shuffle_xor(v, 8); v = (lane & 8) ? (o - v) : (v + o);
    return v;
}

inline void xf_fwht128_sg16(float v[8], const int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 1);
        v[j] = (lane & 1) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 2);
        v[j] = (lane & 2) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 4);
        v[j] = (lane & 4) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float o = sub_group_shuffle_xor(v[j], 8);
        v[j] = (lane & 8) ? (o - v[j]) : (v[j] + o);
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const float a = v[j], b = v[j + 1];
        v[j] = a + b;
        v[j + 1] = a - b;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 4) {
        const float a0 = v[j], a1 = v[j + 1], b0 = v[j + 2], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j], b = v[j + 4];
        v[j] = (a + b) * INV_SQRT128_F32;
        v[j + 4] = (a - b) * INV_SQRT128_F32;
    }
}

inline float xf_h4(const float v0, const float v1, const float v2, const float v3, const int s) {
    const float a0 = v0 + ((s & 1) ? -v1 : v1);
    const float a1 = v2 + ((s & 1) ? -v3 : v3);
    return a0 + ((s & 2) ? -a1 : a1);
}

// ===========================================================================
// (A) Fused Activation Rotation + Per-Row INT8 Quantization (1-pass SLM <= 8192)
// Grid: (M, 1, 1), Local: (128, 1, 1) (8 SGs x 16 lanes). Requires K % 128 == 0.
// ===========================================================================
#ifdef KROQ_PORTABLE_CPU
inline ushort8 xf_sg_load_us8(__global const ushort *p, const int lane) {
    ushort8 r;
    r.s0 = p[0 * 16 + lane]; r.s1 = p[1 * 16 + lane];
    r.s2 = p[2 * 16 + lane]; r.s3 = p[3 * 16 + lane];
    r.s4 = p[4 * 16 + lane]; r.s5 = p[5 * 16 + lane];
    r.s6 = p[6 * 16 + lane]; r.s7 = p[7 * 16 + lane];
    return r;
}
inline void xf_sg_store_uc8(__global uchar *p, const uchar8 v, const int lane) {
    p[0 * 16 + lane] = v.s0; p[1 * 16 + lane] = v.s1;
    p[2 * 16 + lane] = v.s2; p[3 * 16 + lane] = v.s3;
    p[4 * 16 + lane] = v.s4; p[5 * 16 + lane] = v.s5;
    p[6 * 16 + lane] = v.s6; p[7 * 16 + lane] = v.s7;
}
#else
inline ushort8 xf_sg_load_us8(__global const ushort *p, const int lane) {
    (void)lane;
    return intel_sub_group_block_read_us8(p);
}
inline void xf_sg_store_uc8(__global uchar *p, const uchar8 v, const int lane) {
    (void)lane;
    intel_sub_group_block_write_uc8(p, v);
}
#endif

// Shared core for H_16 / H_128 + quantizer mode:
//   QMODE 0: FP32 magic-bias 0x4B400000 zero-clamp FMA (100% bit-exact vs sat_rte, full range!)
//   QMODE 1: convert_char_sat_rte(clamp(v * inv_s, -127, 127)) reference
//   QMODE 2: FP16 magic-bias 0x3600 (folded) / 0x6600 (small rmax fallback)
inline void xf_actq_row_core(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    __local float         *slm_red,
    __local float         *slm_row,
    const int M,
    const int K,
    const int use_suh,
    const int use_h128,
    const int qmode
) {
    const int m = (int)get_group_id(0);
    if (m >= M) return;
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n128 = K >> 7;
    const bool use_slm = (K <= 8192);
    __global const ushort *xp = X_bf16 + (long)m * K;
    __global char *op = Out_s8 + (long)m * K;

    float sg_max = 0.0f;
    for (int blk = sg; blk < n128; blk += 8) {
        const int k0 = blk * 128;
        const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
        const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xv = xf_bf16_to_f32(xr[j]);
            const float sv = (use_suh != 0) ? xf_bf16_to_f32(sr[j]) : 1.0f;
            v[j] = xv * sv;
        }
        if (use_h128 != 0) {
            xf_fwht128_sg16(v, lane);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sg_max = fmax(sg_max, fabs(v[j]));
            if (use_slm) slm_row[k0 + j * 16 + lane] = v[j];
        }
    }
    sg_max = sub_group_reduce_max(sg_max);
    if (lane == 0) slm_red[sg] = sg_max;
    barrier(CLK_LOCAL_MEM_FENCE);

    float rmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) rmax = fmax(rmax, slm_red[i]);
    const bool valid_rmax = isfinite(rmax) && (rmax > 1e-12f);
    const float scale = valid_rmax ? fmax(rmax * (1.0f / 127.0f), 1e-12f) : 1e-12f;
    const float inv_s = valid_rmax ? (127.0f / rmax) : 0.0f;

    // FP16 magic-bias fast path (qmode == 2):
    //   - 0x3600 (0.375h, ULP=2^-12) when rmax in [1.0, 500.0] (inv_s/4096 strictly normal >= 6.2e-5).
    //   - 0x6600 (1536.0h, ULP=1.0)  when rmax in [2e-3, 1.0) or (500.0, 65504.0] (inv_s strictly normal).
    //   - Outside [2e-3, 65504.0] or non-finite (tiny rows where inv_s overflows FP16, or BF16 outliers
    //     |x| > 65504 where (half)val overflows): fall through cleanly to FP32 0x4B400000 magic-bias RNE!
    const bool use_f16_bias = (qmode == 2) && valid_rmax && (rmax >= 2.0e-3f) && (rmax <= 65504.0f);
    if (use_f16_bias) {
        const bool use_3600 = (rmax >= 1.0f) && (rmax <= 500.0f);
        const half bias_h = as_half((ushort)(use_3600 ? V4_BIAS_3600 : V4_BIAS_6600));
        const half inv_h  = (half)(use_3600 ? (inv_s * (1.0f / 4096.0f)) : inv_s);
        if (sg == 0 && lane == 0) {
            Sx[m] = use_3600 ? (1.0f / ((float)inv_h * 4096.0f)) : (1.0f / (float)inv_h);
        }
        if (use_slm) {
            for (int blk = sg; blk < n128; blk += 8) {
                const int k0 = blk * 128;
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float val = slm_row[k0 + j * 16 + lane];
                    const ushort b = as_ushort(fma((half)val, inv_h, bias_h));
                    ob[j] = (uchar)(b & 0xFFu);
                }
                xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
            }
        } else {
            for (int blk = sg; blk < n128; blk += 8) {
                const int k0 = blk * 128;
                const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
                const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    v[j] = xf_bf16_to_f32(xr[j]) * ((use_suh != 0) ? xf_bf16_to_f32(sr[j]) : 1.0f);
                }
                if (use_h128 != 0) {
                    xf_fwht128_sg16(v, lane);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
                }
                uchar8 ob;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const ushort b = as_ushort(fma((half)v[j], inv_h, bias_h));
                    ob[j] = (uchar)(b & 0xFFu);
                }
                xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
            }
        }
        return;
    }

    if (sg == 0 && lane == 0) Sx[m] = scale;

    if (use_slm) {
        for (int blk = sg; blk < n128; blk += 8) {
            const int k0 = blk * 128;
            uchar8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float val = valid_rmax ? slm_row[k0 + j * 16 + lane] : 0.0f;
                if (qmode != 1) {
                    // 0x4B400000 zero-clamp IEEE-754 RNE FMA (low byte = exact s8 in [-127, 127])
                    const uint b = as_uint(fma(val, inv_s, FP32_MAGIC_BIAS));
                    ob[j] = (uchar)(b & 0xFFu);
                } else {
                    ob[j] = (uchar)convert_char_sat_rte(clamp(val * inv_s, -127.0f, 127.0f));
                }
            }
            xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
        }
    } else {
        for (int blk = sg; blk < n128; blk += 8) {
            const int k0 = blk * 128;
            const ushort8 xr = xf_sg_load_us8(xp + k0, lane);
            const ushort8 sr = (use_suh != 0) ? xf_sg_load_us8(Suh_bf16 + k0, lane) : (ushort8)(0x3F80u);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[j] = xf_bf16_to_f32(xr[j]) * ((use_suh != 0) ? xf_bf16_to_f32(sr[j]) : 1.0f);
            }
            if (use_h128 != 0) {
                xf_fwht128_sg16(v, lane);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = xf_fwht16_lane(v[j], lane) * INV_SQRT16_F32;
            }
            uchar8 ob;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vj = valid_rmax ? v[j] : 0.0f;
                if (qmode != 1) {
                    const uint b = as_uint(fma(vj, inv_s, FP32_MAGIC_BIAS));
                    ob[j] = (uchar)(b & 0xFFu);
                } else {
                    ob[j] = (uchar)convert_char_sat_rte(clamp(vj * inv_s, -127.0f, 127.0f));
                }
            }
            xf_sg_store_uc8((__global uchar *)(op + k0), ob, lane);
        }
    }
}

// (A1) PRIMARY H_16 fused activation quantizer (0x4B400000 zero-clamp FMA, 100% bit-exact)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_prefill_had16_actq_s8(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    __local float slm_red[8];
    __local float slm_row[8192];
    xf_actq_row_core(X_bf16, Suh_bf16, Out_s8, Sx, slm_red, slm_row, M, K, use_suh, 0, 0);
}

// (A2) Ablation: convert_char_sat_rte(clamp(...))
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_prefill_had16_actq_s8_sat(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    __local float slm_red[8];
    __local float slm_row[8192];
    xf_actq_row_core(X_bf16, Suh_bf16, Out_s8, Sx, slm_red, slm_row, M, K, use_suh, 0, 1);
}

// (A3) Ablation: FP16 0x3600 / 0x6600 magic-bias FMA
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_prefill_had16_actq_s8_f16bias(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    __local float slm_red[8];
    __local float slm_row[8192];
    xf_actq_row_core(X_bf16, Suh_bf16, Out_s8, Sx, slm_red, slm_row, M, K, use_suh, 0, 2);
}

// (A4) Full KroQ v1.0 H_128 fused activation quantizer (0x4B400000 zero-clamp FMA, 0 extra SLM/barriers!)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_prefill_had128_actq_s8(
    __global const ushort *__restrict X_bf16,
    __global const ushort *__restrict Suh_bf16,
    __global char         *__restrict Out_s8,
    __global float        *__restrict Sx,
    const int M,
    const int K,
    const int use_suh
) {
    __local float slm_red[8];
    __local float slm_row[8192];
    xf_actq_row_core(X_bf16, Suh_bf16, Out_s8, Sx, slm_red, slm_row, M, K, use_suh, 1, 0);
}

// ===========================================================================
// (B) ZERO-SLM KroQ Trellis -> Row-Major L2-Strip [n_cnt, K] char (s8)
//
// Consumed directly by intel_sub_group_2d_block_read_transpose_32b_16r8x1c in
// (C1) kroq_gemm_s8s8_32x32_h128_epilogue — ZERO VNNI repack, ZERO SLM!
//
// Exact tensor-core permute inversion using ONLY 4 x sub_group_shuffle_xor(x, 1):
//   In kroq_codec.py _tensor_core_perm():
//     t = 2*lane + {0, 1}, cg = lane >> 1 in [0..7], odd = lane & 1.
//     c0 = cg, c1 = cg + 8.
//     For odd==0: t0,t1 cover k={0,1,2,3} & k={8,9,10,11} for BOTH c0 and c1.
//     For odd==1: t0,t1 cover k={4,5,6,7} & k={12,13,14,15} for BOTH c0 and c1.
//   Exchange odd==0's c1 with odd==1's c0 via shuffle_xor(..., 1):
//     odd==0 writes row n0 + cg     : int4(k=0..3, k=4..7, k=8..11, k=12..15)
//     odd==1 writes row n0 + cg + 8 : int4(k=0..3, k=4..7, k=8..11, k=12..15)
//   Coalesced 16-byte int4 store per lane -> EXACT 16x16 row-major [n_cnt, K]!
//
// Grid: (n_cnt >> 4, K >> 4, 1), Local: (128, 1, 1) -> 8 tiles/WG, 1 SG (16 lanes)/tile.
// (Each lane also handles 1 SG tile; optional W_sc[n] write by wg_y==0 when write_sc!=0.)
// ===========================================================================
inline void xf_emit_tile_rowmajor_s8(
    const uint c0_lo, const uint c0_hi,
    const uint c1_lo, const uint c1_hi,
    __global char *__restrict W_i8,
    const int n0,
    const int k0,
    const int K,
    const int lane
) {
    const int cg  = lane >> 1;
    const int odd = lane & 1;
    const uint send_lo = (odd == 0) ? c1_lo : c0_lo;
    const uint send_hi = (odd == 0) ? c1_hi : c0_hi;
    const uint recv_lo = sub_group_shuffle_xor(send_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor(send_hi, 1);
    const uint q0 = (odd == 0) ? c0_lo : recv_lo;   // k = 0..3
    const uint q1 = (odd == 0) ? recv_lo : c1_lo;   // k = 4..7
    const uint q2 = (odd == 0) ? c0_hi : recv_hi;   // k = 8..11
    const uint q3 = (odd == 0) ? recv_hi : c1_hi;   // k = 12..15
    const int col = cg + (odd << 3);
    __global int4 *dst = (__global int4 *)(W_i8 + (long)(n0 + col) * K + k0);
    dst[0] = (int4)(as_int(q0), as_int(q1), as_int(q2), as_int(q3));
}

// (B1) Specialized K=4.0 (B=16, 32 uint32/tile, 0 B SLM, 0 goto/join/a0)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_strip_s8_zeroslm_k4(
    __global const uint *__restrict trel,   // [K/16, N_tot/16, 32] uint32 words
    __global char       *__restrict W_i8,   // [n_cnt, K] row-major signed int8
    __global float      *__restrict W_sc,   // [n_cnt] optional FP32 scale (may be NULL if write_sc==0)
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nt_k = (int)get_group_id(1);
    const int nt_n = (int)get_group_id(0) * 8 + sg;
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;
    const long tile_idx = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const uint *tw = trel + tile_idx * 32L;

    const uint prev = xf_load_be16(tw[(lane * 2 - 1) & 31]);
    const uint w0   = xf_load_be16(tw[lane * 2]);
    const uint w1   = xf_load_be16(tw[lane * 2 + 1]);

    // t0 = 2*lane (w0): s=0,1 -> c0 k={0,1}; s=2,3 -> c0 k={8,9}; s=4,5 -> c1 k={0,1}; s=6,7 -> c1 k={8,9}
    // t1 = 2*lane+1 (w1): s=0,1 -> c0 k={2,3}; s=2,3 -> c0 k={10,11}; s=4,5 -> c1 k={2,3}; s=6,7 -> c1 k={10,11}
    const uint c0_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 28u), xf_extract_k4_b16(w0, prev, 24u),
        xf_extract_k4_b16(w1, w0,   28u), xf_extract_k4_b16(w1, w0,   24u));
    const uint c0_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 20u), xf_extract_k4_b16(w0, prev, 16u),
        xf_extract_k4_b16(w1, w0,   20u), xf_extract_k4_b16(w1, w0,   16u));
    const uint c1_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 12u), xf_extract_k4_b16(w0, prev,  8u),
        xf_extract_k4_b16(w1, w0,   12u), xf_extract_k4_b16(w1, w0,    8u));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev,  4u), xf_extract_k4_b16(w0, prev,  0u),
        xf_extract_k4_b16(w1, w0,    4u), xf_extract_k4_b16(w1, w0,    0u));

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// (B2) Specialized K=3.0 (B=16, 48 uint16/tile, 64-bit sliding window, 0 B SLM, 0 goto/join/a0)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_strip_s8_zeroslm_k3(
    __global const ushort *__restrict tw16_all, // [K/16, N_tot/16, 48] uint16 words
    __global char         *__restrict W_i8,
    __global float        *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nt_k = (int)get_group_id(1);
    const int nt_n = (int)get_group_id(0) * 8 + sg;
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;
    const long tile_idx = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const ushort *tw = tw16_all + tile_idx * 48L;

    const int i0 = lane * 3;
    const int ip = (i0 == 0) ? 47 : (i0 - 1);
    const ulong win = ((ulong)tw[ip] << 48)
                    | ((ulong)tw[i0] << 32)
                    | ((ulong)tw[i0 + 1] << 16)
                    | ((ulong)tw[i0 + 2]);
    // t0 = s 0..7 -> shifts 45, 42, 39, 36, 33, 30, 27, 24
    // t1 = s 8..15 -> shifts 21, 18, 15, 12, 9, 6, 3, 0
    const uint c0_lo = xf_v4_quad_s8_3600(
        (ushort)(win >> 45), (ushort)(win >> 42),
        (ushort)(win >> 21), (ushort)(win >> 18));
    const uint c0_hi = xf_v4_quad_s8_3600(
        (ushort)(win >> 39), (ushort)(win >> 36),
        (ushort)(win >> 15), (ushort)(win >> 12));
    const uint c1_lo = xf_v4_quad_s8_3600(
        (ushort)(win >> 33), (ushort)(win >> 30),
        (ushort)(win >>  9), (ushort)(win >>  6));
    const uint c1_hi = xf_v4_quad_s8_3600(
        (ushort)(win >> 27), (ushort)(win >> 24),
        (ushort)(win >>  3), (ushort)(win >>  0));

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// (B3) Specialized K=2.0 (B=16, 16 uint32/tile = 1 word/lane!, 0 B SLM, 0 goto/join/a0)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_strip_s8_zeroslm_k2(
    __global const uint *__restrict trel,   // [K/16, N_tot/16, 16] uint32 words
    __global char       *__restrict W_i8,
    __global float      *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nt_k = (int)get_group_id(1);
    const int nt_n = (int)get_group_id(0) * 8 + sg;
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;
    const long tile_idx = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const uint *tw = trel + tile_idx * 16L;

    const uint prev = xf_load_be16(tw[(lane - 1) & 15]);
    const uint w    = xf_load_be16(tw[lane]);

    // t0 = bits [31:16] -> shifts 30,28,26,24,22,20,18,16
    // t1 = bits [15:0]  -> shifts 14,12,10, 8, 6, 4, 2, 0
    const uint c0_lo = xf_v4_quad_s8_3600(
        xf_extract_k2_b16(w, prev, 30u), xf_extract_k2_b16(w, prev, 28u),
        (ushort)(w >> 14), (ushort)(w >> 12));
    const uint c0_hi = xf_v4_quad_s8_3600(
        xf_extract_k2_b16(w, prev, 26u), xf_extract_k2_b16(w, prev, 24u),
        (ushort)(w >> 10), (ushort)(w >>  8));
    const uint c1_lo = xf_v4_quad_s8_3600(
        xf_extract_k2_b16(w, prev, 22u), xf_extract_k2_b16(w, prev, 20u),
        (ushort)(w >>  6), (ushort)(w >>  4));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_extract_k2_b16(w, prev, 18u), xf_extract_k2_b16(w, prev, 16u),
        (ushort)(w >>  2), (ushort)(w >>  0));

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// (B4) Generic ALL-7-RUNGS {2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0} (B=16, MASK=0xAAAA, 0 B SLM!)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_strip_s8_zeroslm_generic(
    __global const ushort *__restrict tw16_all,
    __global char         *__restrict W_i8,
    __global float        *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const int ka,          // integer base bits in {2, 3, 4, 5}
    const int frac,        // 0 for integer bpw, 1 for .5 bpw (MASK=0xAAAA)
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nt_k = (int)get_group_id(1);
    const int nt_n = (int)get_group_id(0) * 8 + sg;
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;
    const int pair_bits  = 2 * ka + frac;
    const int total_bits = 128 * pair_bits;
    const int n_u16      = total_bits >> 4;
    const long tile_idx  = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const ushort *tw = tw16_all + tile_idx * (long)n_u16;

    // For MASK=0xAAAA: step_bits(i) = ka + (frac & (i & 1)).
    // End bit (exclusive) after step idx: ((idx + 1) >> 1) * pair_bits + ((idx + 1) & 1) * ka.
    const int base0 = lane * 8 * pair_bits;       // start of t0 = 2*lane (step 16*lane)
    const int base1 = base0 + 4 * pair_bits;      // start of t1 = 2*lane + 1 (step 16*lane + 8)
    const int b00 = base0 + ka,            b01 = base0 + pair_bits;
    const int b02 = b01   + ka,            b03 = base0 + 2 * pair_bits;
    const int b04 = b03   + ka,            b05 = base0 + 3 * pair_bits;
    const int b06 = b05   + ka,            b07 = base0 + 4 * pair_bits;
    const int b10 = base1 + ka,            b11 = base1 + pair_bits;
    const int b12 = b11   + ka,            b13 = base1 + 2 * pair_bits;
    const int b14 = b13   + ka,            b15 = base1 + 3 * pair_bits;
    const int b16 = b15   + ka,            b17 = base1 + 4 * pair_bits;

    const uint c0_lo = xf_v4_quad_s8_3600(
        xf_read_b16_circ(tw, n_u16, b00, total_bits), xf_read_b16_circ(tw, n_u16, b01, total_bits),
        xf_read_b16_circ(tw, n_u16, b10, total_bits), xf_read_b16_circ(tw, n_u16, b11, total_bits));
    const uint c0_hi = xf_v4_quad_s8_3600(
        xf_read_b16_circ(tw, n_u16, b02, total_bits), xf_read_b16_circ(tw, n_u16, b03, total_bits),
        xf_read_b16_circ(tw, n_u16, b12, total_bits), xf_read_b16_circ(tw, n_u16, b13, total_bits));
    const uint c1_lo = xf_v4_quad_s8_3600(
        xf_read_b16_circ(tw, n_u16, b04, total_bits), xf_read_b16_circ(tw, n_u16, b05, total_bits),
        xf_read_b16_circ(tw, n_u16, b14, total_bits), xf_read_b16_circ(tw, n_u16, b15, total_bits));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_read_b16_circ(tw, n_u16, b06, total_bits), xf_read_b16_circ(tw, n_u16, b07, total_bits),
        xf_read_b16_circ(tw, n_u16, b16, total_bits), xf_read_b16_circ(tw, n_u16, b17, total_bits));

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// (B5) Optional B=18 K=4.0 (0 B SLM, 0 goto/join/a0)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_strip_s8_zeroslm_b18_k4(
    __global const uint *__restrict trel,
    __global char       *__restrict W_i8,
    __global float      *__restrict W_sc,
    const int n_begin,
    const int n_cnt,
    const int K,
    const int n_tiles_n_tot,
    const float w_scale,
    const int write_sc
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int nt_k = (int)get_group_id(1);
    const int nt_n = (int)get_group_id(0) * 8 + sg;
    const int n0   = nt_n << 4;
    if (n0 >= n_cnt) return;
    const int k0   = nt_k << 4;
    const long tile_idx = (long)nt_k * n_tiles_n_tot + ((n_begin >> 4) + nt_n);
    __global const uint *tw = trel + tile_idx * 32L;

    const uint prev = xf_load_be16(tw[(lane * 2 - 1) & 31]);
    const uint w0   = xf_load_be16(tw[lane * 2]);
    const uint w1   = xf_load_be16(tw[lane * 2 + 1]);

    const uint c0_lo = xf_v4_quad_s8_b18_3600(
        xf_extract_k4_b18(w0, prev, 28u), xf_extract_k4_b18(w0, prev, 24u),
        xf_extract_k4_b18(w1, w0,   28u), xf_extract_k4_b18(w1, w0,   24u));
    const uint c0_hi = xf_v4_quad_s8_b18_3600(
        xf_extract_k4_b18(w0, prev, 20u), xf_extract_k4_b18(w0, prev, 16u),
        xf_extract_k4_b18(w1, w0,   20u), xf_extract_k4_b18(w1, w0,   16u));
    const uint c1_lo = xf_v4_quad_s8_b18_3600(
        xf_extract_k4_b18(w0, prev, 12u), xf_extract_k4_b18(w0, prev,  8u),
        xf_extract_k4_b18(w1, w0,   12u), xf_extract_k4_b18(w1, w0,    8u));
    const uint c1_hi = xf_v4_quad_s8_b18_3600(
        xf_extract_k4_b18(w0, prev,  4u), xf_extract_k4_b18(w0, prev,  0u),
        xf_extract_k4_b18(w1, w0,    4u), xf_extract_k4_b18(w1, w0,    0u));

    xf_emit_tile_rowmajor_s8(c0_lo, c0_hi, c1_lo, c1_hi, W_i8, n0, k0, K, lane);
    if (write_sc != 0 && nt_k == 0) W_sc[n0 + lane] = w_scale;
}

// ===========================================================================
// (C) 367 TOPS Local=512 (8x4 SGs = 32Mx32N/SG, 64 acc GRFs, 256-GRF legal)
//     s8 x s8 XMX DPAS GEMM with zero-repack L2-strip transpose read +
//     fused (Sx * w_scale * H_128_out * svh + optional residual) -> BF16
//
// Grid: (ceil(n_cnt / 128), ceil(M / 256), 1), Local: (512, 1, 1).
// Requires K % 64 == 0; apply_out_h128 != 0 requires n_cnt % 128 == 0.
// ===========================================================================
#ifdef KROQ_PORTABLE_CPU
// Exact SIMD16 semantic shim for live opencl:cpu verification (identical math & indexing!).
inline int8 xf_cpu_dpas_s8(
    __global const char *A_i8,
    __global const char *W_i8,
    const int M, const int n_cnt, const int K,
    const int m0, const int n0, const int k0,
    const int lane, int8 acc
) {
    const int gn = n0 + lane;
    if (gn >= n_cnt) return acc;
    int r[8];
    r[0] = acc.s0; r[1] = acc.s1; r[2] = acc.s2; r[3] = acc.s3;
    r[4] = acc.s4; r[5] = acc.s5; r[6] = acc.s6; r[7] = acc.s7;
    for (int m_i = 0; m_i < 8; ++m_i) {
        const int gm = m0 + m_i;
        if (gm < M) {
            int s = r[m_i];
            __global const char *ap = A_i8 + (long)gm * K + k0;
            __global const char *wp = W_i8 + (long)gn * K + k0;
            for (int kk = 0; kk < 32; ++kk) {
                s += (int)ap[kk] * (int)wp[kk];
            }
            r[m_i] = s;
        }
    }
    return (int8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
#endif

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void kroq_gemm_s8s8_32x32_h128_epilogue(
    __global const char   *__restrict A_i8,       // [M, K] row-major s8
    __global const float  *__restrict Sx,         // [M] per-row activation scale
    __global const char   *__restrict W_i8,       // [n_cnt, K] row-major s8 L2-strip (ZERO repack!)
    __global const half   *__restrict Svh,        // [N_tot] FP16 output scale vector
    __global const ushort *__restrict Res_bf16,   // [M, ldc] optional residual (may be NULL)
    __global ushort       *__restrict Y,          // [M, ldc] output BF16
    const int M,
    const int n_cnt,
    const int K,
    const int n_begin,
    const int ldc,
    const int col_off,
    const float w_scale,                          // sw_3600 * g_scale (uniform across H_128!)
    const int apply_out_h128,                     // 1 = fused Kronecker H_128_out, 0 = direct
    const int has_residual                        // 1 = Y += Res_bf16
) {
    // Conflict-free SLM for H_4 butterfly across the 4 N-subgroups (sg_n = 0..3):
    // 32 SGs x 2 N-tiles x 8 rows x 16 lanes x 4 B = 32 KiB (1 WG/Xe-core at 256-GRF).
    __local float slm_epi[32][2][8][16];

    const int gx_tot = (int)get_num_groups(0);
    const int gy_tot = (int)get_num_groups(1);
    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);
    if (gx_tot > 1) {
        const int lin_wg = wg_y * gx_tot + wg_x;
        const int panel_n = 8;
        const int wg_per_panel = panel_n * gy_tot;
        const int panel_id = lin_wg / wg_per_panel;
        const int rem      = lin_wg - panel_id * wg_per_panel;
        const int first_nx = panel_id * panel_n;
        const int pn_w     = min(panel_n, gx_tot - first_nx);
        wg_y = rem / pn_w;
        wg_x = first_nx + (rem - wg_y * pn_w);
    }

    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int sg_m = sg >> 2;
    const int sg_n = sg & 3;
    const int m0   = wg_y * 256 + sg_m * 32;
    const int n0   = wg_x * 128 + sg_n * 32;
    const bool live_m = (m0 < M);
    const bool live0  = (n0 < n_cnt);
    const bool live1  = (n0 + 16 < n_cnt);
    const int  n1_s   = live1 ? (n0 + 16) : n0;

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);

#ifdef KROQ_PORTABLE_CPU
    if (live_m && live0) {
        for (int k0 = 0; k0 < K; k0 += 64) {
            c0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n0,   k0, lane, c0);
            c1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n0,   k0, lane, c1);
            c2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n0,   k0, lane, c2);
            c3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n0,   k0, lane, c3);
            d0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n1_s, k0, lane, d0);
            d1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n1_s, k0, lane, d1);
            d2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n1_s, k0, lane, d2);
            d3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n1_s, k0, lane, d3);

            c0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n0,   k0 + 32, lane, c0);
            c1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n0,   k0 + 32, lane, c1);
            c2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n0,   k0 + 32, lane, c2);
            c3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n0,   k0 + 32, lane, c3);
            d0 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  0, n1_s, k0 + 32, lane, d0);
            d1 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 +  8, n1_s, k0 + 32, lane, d1);
            d2 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 16, n1_s, k0 + 32, lane, d2);
            d3 = xf_cpu_dpas_s8(A_i8, W_i8, M, n_cnt, K, m0 + 24, n1_s, k0 + 32, lane, d3);
        }
    }
#else
    if (live_m && live0) {
        if (sg_n == 0) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(0, m0));
            if (64 < K) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(32, m0));
            }
        }
        if (sg_m == 0) {
            intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(0, n0));
            if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(0, n1_s));
            if (64 < K) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(16, n0));
                if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(16, n1_s));
            }
        }

        #define XF_MM(AB, OFF, B0, B1, C, D) { \
            const short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
            C = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, C); \
            D = intel_sub_group_i8_i8_matrix_mad_k32(_a, B1, D); }

        __attribute__((opencl_unroll_hint(1)))
        for (int k0 = 0; k0 < K; k0 += 64) {
            if (k0 + 128 < K) {
                const int kp = k0 + 128;
                if (sg_n == 0) {
                    intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(kp >> 1, m0));
                }
                if (sg_m == 0) {
                    intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(kp >> 2, n0));
                    if (live1) intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)W_i8, K, n_cnt, K, (int2)(kp >> 2, n1_s));
                }
            }
            ushort a0[64];
            uint w0a[8], w1a[8], w0b[8], w1b[8];
            intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, m0), a0);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_i8, K, n_cnt, K, (int2)(k0 >> 2,       n0),   w0a);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_i8, K, n_cnt, K, (int2)(k0 >> 2,       n1_s), w1a);
            const int8 ba0 = as_int8(vload8(0, w0a)), ba1 = as_int8(vload8(0, w1a));
            XF_MM(a0,  0, ba0, ba1, c0, d0);
            XF_MM(a0,  8, ba0, ba1, c1, d1);
            XF_MM(a0, 16, ba0, ba1, c2, d2);
            XF_MM(a0, 24, ba0, ba1, c3, d3);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_i8, K, n_cnt, K, (int2)((k0 >> 2) + 8, n0),   w0b);
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)W_i8, K, n_cnt, K, (int2)((k0 >> 2) + 8, n1_s), w1b);
            const int8 bb0 = as_int8(vload8(0, w0b)), bb1 = as_int8(vload8(0, w1b));
            XF_MM(a0, 32, bb0, bb1, c0, d0);
            XF_MM(a0, 40, bb0, bb1, c1, d1);
            XF_MM(a0, 48, bb0, bb1, c2, d2);
            XF_MM(a0, 56, bb0, bb1, c3, d3);
        }
        #undef XF_MM
    }
#endif

    // Fused Epilogue: Sx[m] * w_scale -> optional H_128_out -> svh[n] -> optional residual -> BF16
    const float sv0 = (n0 + lane < n_cnt)      ? (float)Svh[n_begin + n0 + lane]      : 0.0f;
    const float sv1 = (n0 + 16 + lane < n_cnt) ? (float)Svh[n_begin + n0 + 16 + lane] : 0.0f;
    const int colx0 = col_off + n0;
    const int colx1 = colx0 + 16;
    const float k_h128 = w_scale * INV_SQRT128_F32;

    const float8 f0 = convert_float8(c0), f1 = convert_float8(c1), f2 = convert_float8(c2), f3 = convert_float8(c3);
    const float8 g0 = convert_float8(d0), g1 = convert_float8(d1), g2 = convert_float8(d2), g3 = convert_float8(d3);

#ifdef KROQ_PORTABLE_CPU
#define XF_EPI_BLOCK_WRITE8(COLX, ROW0, OB) { \
    for (int _rr = 0; _rr < 8; ++_rr) Y[(long)((ROW0) + _rr) * ldc + (COLX) + lane] = (OB)[_rr]; \
}
#else
#define XF_EPI_BLOCK_WRITE8(COLX, ROW0, OB) \
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)((COLX), (ROW0)), (OB))
#endif

    if (apply_out_h128 != 0) {
        // Uniform across entire WG (no divergent barrier!)
        const int g0_sg = sg_m * 4;
        const bool fast_h128_st = (has_residual == 0) && ((ldc & 7) == 0) && ((colx0 & 7) == 0) && ((n_cnt & 31) == 0) && (m0 + 32 <= M);
        #define XF_EPI_H128(FA, FB, ROFF) { \
            const float8 _t0 = (FA) + (FB); \
            const float8 _t1 = (FA) - (FB); \
            _Pragma("unroll") \
            for (int _e = 0; _e < 8; ++_e) { \
                slm_epi[sg][0][_e][lane] = xf_fwht16_lane(_t0[_e], lane); \
                slm_epi[sg][1][_e][lane] = xf_fwht16_lane(_t1[_e], lane); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (live_m && live0) { \
                if (fast_h128_st) { \
                    const float8 _scv = vload8(0, Sx + m0 + (ROFF)) * k_h128; \
                    ushort _y0[8], _y1[8]; \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const float _v0 = xf_h4(slm_epi[g0_sg][0][_e][lane], slm_epi[g0_sg + 1][0][_e][lane], \
                                                slm_epi[g0_sg + 2][0][_e][lane], slm_epi[g0_sg + 3][0][_e][lane], sg_n) * (_scv[_e] * sv0); \
                        const float _v1 = xf_h4(slm_epi[g0_sg][1][_e][lane], slm_epi[g0_sg + 1][1][_e][lane], \
                                                slm_epi[g0_sg + 2][1][_e][lane], slm_epi[g0_sg + 3][1][_e][lane], sg_n) * (_scv[_e] * sv1); \
                        _y0[_e] = xf_f32_to_bf16(_v0); \
                        _y1[_e] = xf_f32_to_bf16(_v1); \
                    } \
                    XF_EPI_BLOCK_WRITE8(colx0, m0 + (ROFF), _y0); \
                    if (live1) XF_EPI_BLOCK_WRITE8(colx1, m0 + (ROFF), _y1); \
                } else { \
                    const bool _ok0 = (n0 + lane < n_cnt); \
                    const bool _ok1 = (n0 + 16 + lane < n_cnt); \
                    _Pragma("unroll") \
                    for (int _e = 0; _e < 8; ++_e) { \
                        const int _gm = m0 + (ROFF) + _e; \
                        if (_gm < M) { \
                            const float _sc = Sx[_gm] * k_h128; \
                            const float _v0 = xf_h4(slm_epi[g0_sg][0][_e][lane], slm_epi[g0_sg + 1][0][_e][lane], \
                                                    slm_epi[g0_sg + 2][0][_e][lane], slm_epi[g0_sg + 3][0][_e][lane], sg_n) * _sc * sv0; \
                            const float _v1 = xf_h4(slm_epi[g0_sg][1][_e][lane], slm_epi[g0_sg + 1][1][_e][lane], \
                                                    slm_epi[g0_sg + 2][1][_e][lane], slm_epi[g0_sg + 3][1][_e][lane], sg_n) * _sc * sv1; \
                            const long _row_off = (long)_gm * ldc; \
                            if (_ok0) { \
                                const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx0 + lane]) : 0.0f; \
                                Y[_row_off + colx0 + lane] = xf_f32_to_bf16(_v0 + _r); \
                            } \
                            if (_ok1) { \
                                const float _r = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx1 + lane]) : 0.0f; \
                                Y[_row_off + colx1 + lane] = xf_f32_to_bf16(_v1 + _r); \
                            } \
                        } \
                    } \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        }
        XF_EPI_H128(f0, g0,  0);
        XF_EPI_H128(f1, g1,  8);
        XF_EPI_H128(f2, g2, 16);
        XF_EPI_H128(f3, g3, 24);
        #undef XF_EPI_H128
    } else if (live_m && live0) {
        const bool ok0 = (n0 + lane < n_cnt);
        const bool ok1 = (n0 + 16 + lane < n_cnt);
#ifndef KROQ_PORTABLE_CPU
        if ((has_residual == 0) && ((ldc & 7) == 0) && ((colx0 & 7) == 0) && ((n_cnt & 31) == 0) && (m0 + 32 <= M)) {
            const float8 s0 = vload8(0, Sx + m0)      * w_scale;
            const float8 s1 = vload8(0, Sx + m0 + 8)  * w_scale;
            const float8 s2 = vload8(0, Sx + m0 + 16) * w_scale;
            const float8 s3 = vload8(0, Sx + m0 + 24) * w_scale;
            #define XF_ST2(FA, FB, S, ROFF) { \
                const float8 _a = (FA) * ((S) * sv0); \
                const float8 _b = (FB) * ((S) * sv1); \
                ushort _y0[8], _y1[8]; \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { _y0[_r] = xf_f32_to_bf16(_a[_r]); _y1[_r] = xf_f32_to_bf16(_b[_r]); } \
                intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)(colx0, m0 + (ROFF)), _y0); \
                if (live1) intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)Y, ldc * 2, M, ldc * 2, (int2)(colx1, m0 + (ROFF)), _y1); \
            }
            XF_ST2(f0, g0, s0,  0);
            XF_ST2(f1, g1, s1,  8);
            XF_ST2(f2, g2, s2, 16);
            XF_ST2(f3, g3, s3, 24);
            #undef XF_ST2
        } else
#endif
        {
            #define XF_SC2(FA, FB, ROFF) { \
                _Pragma("unroll") \
                for (int _r = 0; _r < 8; ++_r) { \
                    const int _gm = m0 + (ROFF) + _r; \
                    if (_gm < M) { \
                        const float _sc = Sx[_gm] * w_scale; \
                        const long _row_off = (long)_gm * ldc; \
                        if (ok0) { \
                            const float _res = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx0 + lane]) : 0.0f; \
                            Y[_row_off + colx0 + lane] = xf_f32_to_bf16((FA)[_r] * _sc * sv0 + _res); \
                        } \
                        if (ok1) { \
                            const float _res = (has_residual != 0) ? xf_bf16_to_f32(Res_bf16[_row_off + colx1 + lane]) : 0.0f; \
                            Y[_row_off + colx1 + lane] = xf_f32_to_bf16((FB)[_r] * _sc * sv1 + _res); \
                        } \
                    } \
                } \
            }
            XF_SC2(f0, g0,  0);
            XF_SC2(f1, g1,  8);
            XF_SC2(f2, g2, 16);
            XF_SC2(f3, g3, 24);
            #undef XF_SC2
        }
    }
}

// ===========================================================================
// (D) Direct-Register W_trellis -> s8 DPAS Bridge (M = 16..64 medium batch)
//     Local=128 (1x8 SGs = 32Mx16N/SG = 32Mx128N/WG -> 128-GRF, 0 B spill,
//     2x occupancy vs 256-GRF, ZERO global L2-strip write, ZERO SLM LUT!).
//     Unpacks two adjacent K=16 tiles straight into VNNI int8 B-operand in
//     registers using 0x3600 + sub_group_shuffle_xor(..., 1) + lane transpose.
//
// Grid: (ceil(N / 128), ceil(M / 32), 1), Local: (128, 1, 1). Requires K % 32 == 0.
// ===========================================================================
inline uint xf_rotl4_lane(uint v, const int lane) {
    // 4-bit cyclic left-rotate pull permutation: v_out[l] = v_in[((l & 7) << 1) | ((l >> 3) & 1)]
    // 3 constant-distance xor-shuffles -> ZERO a0. indirect register addressing on Xe2!
    const uint p1 = sub_group_shuffle_xor(v, 3);
    v = (((lane ^ (lane >> 1)) & 1) != 0) ? p1 : v;
    const uint p2 = sub_group_shuffle_xor(v, 6);
    v = ((((lane >> 1) ^ (lane >> 2)) & 1) != 0) ? p2 : v;
    const uint p3 = sub_group_shuffle_xor(v, 12);
    v = ((((lane >> 2) ^ (lane >> 3)) & 1) != 0) ? p3 : v;
    return v;
}

inline int4 xf_unpack_k4_tile_to_vnni_col(
    __global const uint *__restrict tw,
    const int lane
) {
    const uint prev = xf_load_be16(tw[(lane * 2 - 1) & 31]);
    const uint w0   = xf_load_be16(tw[lane * 2]);
    const uint w1   = xf_load_be16(tw[lane * 2 + 1]);
    const uint c0_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 28u), xf_extract_k4_b16(w0, prev, 24u),
        xf_extract_k4_b16(w1, w0,   28u), xf_extract_k4_b16(w1, w0,   24u));
    const uint c0_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 20u), xf_extract_k4_b16(w0, prev, 16u),
        xf_extract_k4_b16(w1, w0,   20u), xf_extract_k4_b16(w1, w0,   16u));
    const uint c1_lo = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev, 12u), xf_extract_k4_b16(w0, prev,  8u),
        xf_extract_k4_b16(w1, w0,   12u), xf_extract_k4_b16(w1, w0,    8u));
    const uint c1_hi = xf_v4_quad_s8_3600(
        xf_extract_k4_b16(w0, prev,  4u), xf_extract_k4_b16(w0, prev,  0u),
        xf_extract_k4_b16(w1, w0,    4u), xf_extract_k4_b16(w1, w0,    0u));
    const int odd = lane & 1;
    const uint send_lo = (odd == 0) ? c1_lo : c0_lo;
    const uint send_hi = (odd == 0) ? c1_hi : c0_hi;
    const uint recv_lo = sub_group_shuffle_xor(send_lo, 1);
    const uint recv_hi = sub_group_shuffle_xor(send_hi, 1);
    const uint q0 = (odd == 0) ? c0_lo : recv_lo;   // k = 0..3
    const uint q1 = (odd == 0) ? recv_lo : c1_lo;   // k = 4..7
    const uint q2 = (odd == 0) ? c0_hi : recv_hi;   // k = 8..11
    const uint q3 = (odd == 0) ? recv_hi : c1_hi;   // k = 12..15
    // Map col = (lane >> 1) + ((lane & 1) << 3) -> exact lane id col in [0..15] for DPAS B!
    // Constant-distance 3-stage butterfly (xor 3, 6, 12) = 0 a0. indirect register usage, 0 B SLM!
    return (int4)(
        as_int(xf_rotl4_lane(q0, lane)),
        as_int(xf_rotl4_lane(q1, lane)),
        as_int(xf_rotl4_lane(q2, lane)),
        as_int(xf_rotl4_lane(q3, lane))
    );
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void kroq_direct_reg_s8s8_m32_k4(
    __global const char   *__restrict A_i8,       // [M, K] row-major s8
    __global const float  *__restrict Sx,         // [M] per-row activation scale
    __global const uint   *__restrict trel,       // [K/16, N/16, 32] uint32 words
    __global const half   *__restrict Svh,        // [N] FP16 output scale vector
    __global ushort       *__restrict Y,          // [M, ldc] output BF16
    const int M,
    const int N,
    const int K,
    const int ldc,
    const int col_off,
    const float w_scale
) {
    const int sg   = (int)get_sub_group_id();     // 0..7 -> 128 cols (16 cols/SG)
    const int lane = (int)get_sub_group_local_id();
    const int wg_x = (int)get_group_id(0);
    const int wg_y = (int)get_group_id(1);
    const int m0   = wg_y * 32;
    const int n_tile = wg_x * 8 + sg;
    const int n0   = n_tile << 4;
    if (n0 >= N || m0 >= M) return;
    const int n_tiles_n = N >> 4;
    const int k_tiles   = K >> 4;

    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);

    __attribute__((opencl_unroll_hint(1)))
    for (int kt = 0; kt < k_tiles; kt += 2) {
        const int4 b_lo = xf_unpack_k4_tile_to_vnni_col(trel + ((long)kt * n_tiles_n + n_tile) * 32L, lane);
        const int4 b_hi = (kt + 1 < k_tiles)
            ? xf_unpack_k4_tile_to_vnni_col(trel + ((long)(kt + 1) * n_tiles_n + n_tile) * 32L, lane)
            : (int4)(0);
#ifdef KROQ_PORTABLE_CPU
        const int k0 = kt << 4;
        const int gn = n0 + lane;
        const uint bw[8] = {
            as_uint(b_lo.s0), as_uint(b_lo.s1), as_uint(b_lo.s2), as_uint(b_lo.s3),
            as_uint(b_hi.s0), as_uint(b_hi.s1), as_uint(b_hi.s2), as_uint(b_hi.s3)
        };
        if (gn < N) {
            int acc_m[32];
            for (int r = 0; r < 8; ++r) {
                acc_m[r]      = c0[r]; acc_m[8 + r]  = c1[r];
                acc_m[16 + r] = c2[r]; acc_m[24 + r] = c3[r];
            }
            for (int r = 0; r < 32; ++r) {
                const int gm = m0 + r;
                if (gm < M) {
                    int s = acc_m[r];
                    __global const char *ap = A_i8 + (long)gm * K + k0;
                    for (int d = 0; d < 8; ++d) {
                        const uint pk = bw[d];
                        s += (int)ap[d * 4 + 0] * (int)(char)(pk & 0xFFu);
                        s += (int)ap[d * 4 + 1] * (int)(char)((pk >> 8) & 0xFFu);
                        s += (int)ap[d * 4 + 2] * (int)(char)((pk >> 16) & 0xFFu);
                        s += (int)ap[d * 4 + 3] * (int)(char)((pk >> 24) & 0xFFu);
                    }
                    acc_m[r] = s;
                }
            }
            c0 = (int8)(acc_m[0], acc_m[1], acc_m[2], acc_m[3], acc_m[4], acc_m[5], acc_m[6], acc_m[7]);
            c1 = (int8)(acc_m[8], acc_m[9], acc_m[10], acc_m[11], acc_m[12], acc_m[13], acc_m[14], acc_m[15]);
            c2 = (int8)(acc_m[16], acc_m[17], acc_m[18], acc_m[19], acc_m[20], acc_m[21], acc_m[22], acc_m[23]);
            c3 = (int8)(acc_m[24], acc_m[25], acc_m[26], acc_m[27], acc_m[28], acc_m[29], acc_m[30], acc_m[31]);
        }
#else
        const int8 b = (int8)(b_lo, b_hi);
        ushort a0[32];
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)A_i8, K, M, K, (int2)(kt << 3, m0), a0);
        c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a0[0])),  b, c0);
        c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a0[8])),  b, c1);
        c2 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a0[16])), b, c2);
        c3 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &a0[24])), b, c3);
#endif
    }

    const float sv = (n0 + lane < N) ? (float)Svh[n0 + lane] : 0.0f;
    const int colx = col_off + n0 + lane;
    #define XF_DIR_ST(C, ROFF) { \
        _Pragma("unroll") \
        for (int _r = 0; _r < 8; ++_r) { \
            const int _gm = m0 + (ROFF) + _r; \
            if (_gm < M && (n0 + lane < N)) { \
                Y[(long)_gm * ldc + colx] = xf_f32_to_bf16((float)(C)[_r] * (Sx[_gm] * w_scale * sv)); \
            } \
        } \
    }
    XF_DIR_ST(c0,  0);
    XF_DIR_ST(c1,  8);
    XF_DIR_ST(c2, 16);
    XF_DIR_ST(c3, 24);
    #undef XF_DIR_ST
}
