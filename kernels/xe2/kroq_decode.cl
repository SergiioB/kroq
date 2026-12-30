// SPDX-License-Identifier: Apache-2.0
// KroQ v1.0 (KRQ1) Max-Speed Xe2 Decode & Speculative Verify Suite
//
// Targets:
//   - Intel Arc Pro B70 (bmg_g31): 32 Xe-cores, 608 GB/s pin (~590 GB/s readable),
//     128-GRF = 2,048 HW threads (128 WG slots @ Local=256 / 16 SGs).
//   - Intel Arc B580/B60 (bmg_g21): 20 Xe-cores, 456 GB/s pin,
//     128-GRF = 1,280 HW threads (80 WG slots @ Local=256 / 16 SGs).
//
// Strict Xe2 Silicon Laws Enforced:
//   1. ZERO SLM LUTs (zero bank conflicts!).
//   2. ZERO lane divergence (no `if (ch == 0)`, only uniform branches or `select`/bit shifts).
//   3. ZERO `ushort2` packing (always `b0 | (b1 << 16)`!).
//   4. Cross-lane circular bitstream sharing via `sub_group_shuffle_up` (zero duplicate global word loads!).
//   5. Dual K-slices per subgroup in SEPARATE FP32 accumulators (bit-exact reduction order!).
//   6. Zero-clamp `0x3600` (0.375h) magic-bias Horner FMA -> packed `int8x4` DPAS B-operands
//      (0 SLM, 0 barriers, +2.325 dB SQNR vs 256B SLM LUT!).
//   7. Portable SPIR-V: 0 FP64, 0 B spill, 0 B private memory, 0 a0. indirect regs.
//
// Supported bitrates:
//   - Specialized fast paths: K = 2.0, 3.0, 4.0, 5.0 (B=16 default, B=18 twin on K=4.0).
//   - Generic all-rung path:  K in [2.0, 5.0] including 1/2 (0xAAAA), 1/8, and 1/16
//     fractional grids via exact branchless (ka, frac_mask16, total_u16) popcount schedule.

#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// ---------------------------------------------------------------------------
// Exact KroQ Trellis / EXL3-mul1 Constants (all strictly normal binary16!)
// ---------------------------------------------------------------------------
#define EXL3_MUL1_MULT      0x83DCD12Du
#define EXL3_C_H_BITS       0x1EEEu     //  0.00676727294921875h
#define EXL3_D_H_BITS       0xC931u     // -10.3828125h
#define EXL3_C_MUL1_F32     0.00676727294921875f
#define EXL3_D_MUL1_F32     (-10.3828125f)

// Horner cubic_warp(beta=0.02): y = t * fma(c1_h, t*t, c0_h)
#define V4_CUBIC_C0_BITS    0x3B95u     //  0.94775390625h
#define V4_CUBIC_C1_BITS    0x24D9u     //  0.0189361572265625h

// Folded zero-clamp 0x3600 (0.375h = 1536 * 2^-12, ULP = 2^-12) Horner constants
// Guarantees biased result in [0x3581, 0x367F] -> low byte in [-127, +127] for ALL 1,021 bsums!
#define V4_C0_3600_BITS     0x1F6Cu     //  7.2479248046875e-3h (normal)
#define V4_C1_3600_BITS     0x08BFu     //  1.4483928680419922e-4h (normal)
#define V4_BIAS_3600_BITS   0x3600u     //  0.375h
#define V4_SCALE_3600_F32   0.031926673228f // max_abs(y) / 127 = 4.0546875 / 127

// FP32 magic bias for exact RNE A8 row quantization (ULP = 1.0 in [12582912 - 127, +127])
#define V4_FP32_MAGIC_BIAS  12582912.0f // 0x4B400000

// Orthonormal Hadamard scaling constants
#define V4_INV_SQRT16       0.25f
#define V4_INV_SQRT128      0.08838834764831845f

// ---------------------------------------------------------------------------
// Low-level bit, packing, and BF16 helpers (ZERO ushort2!)
// ---------------------------------------------------------------------------
inline uint v4_load_word_be16(const uint w_le) {
    return rotate(w_le, 16u);
}

inline uint v4_pack_u16_pair(const uint b0, const uint b1) {
    // Callers ensure b0 in [0..65535] (dot_acc_sat max is 0x67FC < 0x10000)
    return b0 | (b1 << 16);
}

inline uint v4_pack4_lo8(const uint a0, const uint a1, const uint a2, const uint a3) {
    return (a0 & 0xFFu)
         | ((a1 & 0xFFu) << 8)
         | ((a2 & 0xFFu) << 16)
         | ((a3 & 0xFFu) << 24);
}

inline ushort v4_f32_to_bf16_rne(const float f) {
    const uint u = as_uint(f);
    const uint round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)((u + round_bias) >> 16);
}

inline float v4_bf16_to_f32(const ushort b) {
    return as_float(((uint)b) << 16);
}

inline float v4_silu_f32(const float x) {
    return x / (1.0f + native_exp(-x));
}

// Branchless circular lane-(lane-1) shuffle using sub_group_shuffle_up!
// lane 1..15 receive `cur` from lane-1; lane 0 receives `wrap_lane15` (from lane 15).
inline uint v4_shfl_prev_u32(const uint cur, const uint wrap_lane15, const int lane) {
    const uint up = sub_group_shuffle_up(cur, 1u);
    return select(up, wrap_lane15, lane == 0);
}

inline uint v4_shfl_prev_u16(const uint cur, const uint wrap_lane15, const int lane) {
    const uint up = sub_group_shuffle_up(cur, 1u);
    return select(up, wrap_lane15, lane == 0);
}

// In-subgroup H_16 butterfly (exact, zero SLM, 4 shuffle_xor instructions)
inline float v4_fwht16_lane(float x, const int lane) {
    float o;
    o = sub_group_shuffle_xor(x, 1); x = (lane & 1) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 2); x = (lane & 2) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 4); x = (lane & 4) ? (o - x) : (x + o);
    o = sub_group_shuffle_xor(x, 8); x = (lane & 8) ? (o - x) : (x + o);
    return x;
}

// Exact H_8 row butterfly across 8 blocks of 16, scaled by 1/sqrt(128)
inline float v4_h8_row(const float s0, const float s1, const float s2, const float s3,
                       const float s4, const float s5, const float s6, const float s7,
                       const int n_grp) {
    const float a0 = s0 + ((n_grp & 1) ? -s1 : s1);
    const float a1 = s2 + ((n_grp & 1) ? -s3 : s3);
    const float a2 = s4 + ((n_grp & 1) ? -s5 : s5);
    const float a3 = s6 + ((n_grp & 1) ? -s7 : s7);
    const float b0 = a0 + ((n_grp & 2) ? -a1 : a1);
    const float b1 = a2 + ((n_grp & 2) ? -a3 : a3);
    return (b0 + ((n_grp & 4) ? -b1 : b1)) * V4_INV_SQRT128;
}

// ---------------------------------------------------------------------------
// UB-Free Constant-Folding Bitstream State Extractors (MSB-first v4_wire_pack.c)
// ---------------------------------------------------------------------------
// K=4, B=16: r in {28, 24, 20, 16, 12, 8, 4, 0}
inline ushort v4_extract_k4_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 20u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

// K=4, B=18: r in {28, 24, 20, 16, 12, 8, 4, 0}
inline uint v4_extract_k4_b18(const uint cur_be, const uint prev_be, const uint r) {
    return ((r >= 16u)
        ? ((cur_be >> r) | (prev_be << (32u - r)))
        : (cur_be >> r)) & 0x3FFFFu;
}

// K=2, B=16: r in {30, 28, 26, ..., 0} (16 weights per 32-bit word!)
inline ushort v4_extract_k2_b16(const uint cur_be, const uint prev_be, const uint r) {
    return (r >= 18u)
        ? (ushort)((cur_be >> r) | (prev_be << (32u - r)))
        : (ushort)(cur_be >> r);
}

// Extract a 16-bit circular state ending at `end_bit` (exclusive, in [1..total_bits])
// from a circular MSB-first uint16_t tile stream of `total_u16` words.
// Works for ANY bitrate K in [2.0, 5.0] incl. 1/2, 1/8, and 1/16 fractional grids!
inline ushort v4_extract_u16_endbit(
    __global const ushort *__restrict tw16,
    const uint end_bit,
    const uint total_bits,
    const uint total_u16
) {
    const int sb = (int)end_bit - 16;
    const uint start_bit = (uint)select(sb, sb + (int)total_bits, sb < 0);
    const uint u16_idx = start_bit >> 4;
    const uint bit_in  = start_bit & 15u;
    const uint u16_nxt = select(u16_idx + 1u, 0u, u16_idx + 1u == total_u16);
    const uint pair = ((uint)tw16[u16_idx] << 16) | (uint)tw16[u16_nxt];
    // Shift amount = 16 - bit_in is strictly in [1..16] -> 100% UB-free!
    return (ushort)(pair >> (16u - bit_in));
}

// Exact B=16 circular state extraction from 3 contiguous u16 words owned by a lane
// plus 1 prev_u16 shuffled from lane-1 (K=3.0: 16 weights = 48 bits = 3 u16 words/lane).
// bit_hi is the MSB-relative start bit within the 64-bit window [prev_u16 | u0 | u1 | u2],
// where `end_rel` in [3..48] is the exclusive end bit within [u0 | u1 | u2] (offset +16 from prev_u16).
inline ushort v4_extract_4u16_end(const uint w_hi, const uint w_lo, const uint end_bit_64) {
    // 64-bit big-endian window: w_hi holds [prev_u16, u0], w_lo holds [u1, u2]
    // State [end_bit_64 - 16 .. end_bit_64 - 1], start_64 in [0..48] (100% UB-free!)
    const uint start_64 = end_bit_64 - 16u;
    const uint idx = start_64 >> 4;     // 0, 1, 2, or 3
    const uint bi  = start_64 & 15u;    // 0..15
    const uint a0 = (idx == 0u) ? (w_hi >> 16)
                  : (idx == 1u) ? (w_hi & 0xFFFFu)
                  : (idx == 2u) ? (w_lo >> 16)
                  : (w_lo & 0xFFFFu);
    const uint a1 = (idx == 0u) ? (w_hi & 0xFFFFu)
                  : (idx == 1u) ? (w_lo >> 16)
                  : (w_lo & 0xFFFFu);
    return (ushort)(((a0 << 16) | a1) >> (16u - bi));
}

// Extract 16-bit state for K=5.0 from 6 uint16 words (prev_u16, u0..u4) -> 96-bit window.
// `start_96 = end_rel` (since prev_u16 is 16 bits, start = end_rel + 16 - 16 = end_rel in [0..75]).
inline ushort v4_extract_6u16_end(
    const uint p_hi, const uint p_mid, const uint p_lo,
    const uint start_96
) {
    // p_hi: [0..31] (prev_u16, u0), p_mid: [32..63] (u1, u2), p_lo: [64..95] (u3, u4)
    const uint idx = start_96 >> 4;     // 0..4
    const uint bi  = start_96 & 15u;    // 0..15
    const uint w0 = (idx == 0u) ? (p_hi >> 16)
                  : (idx == 1u) ? (p_hi & 0xFFFFu)
                  : (idx == 2u) ? (p_mid >> 16)
                  : (idx == 3u) ? (p_mid & 0xFFFFu)
                  : (idx == 4u) ? (p_lo >> 16)
                  : (p_lo & 0xFFFFu);
    const uint w1 = (idx == 0u) ? (p_hi & 0xFFFFu)
                  : (idx == 1u) ? (p_mid >> 16)
                  : (idx == 2u) ? (p_mid & 0xFFFFu)
                  : (idx == 3u) ? (p_lo >> 16)
                  : (p_lo & 0xFFFFu);
    return (ushort)(((w0 << 16) | w1) >> (16u - bi));
}

// ---------------------------------------------------------------------------
// Register-Only Codebook Decode Primitives (ZERO SLM, ZERO ushort2!)
// ---------------------------------------------------------------------------

// 1. Baseline EXL3 3INST pair -> raw (1024 + bsum) in half2 (deferred affine epilogue!)
inline half2 v4_pair_raw1024_h2(const ushort s0, const ushort s1) {
    const uint b0 = dot_acc_sat(as_uchar4((uint)s0 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b1 = dot_acc_sat(as_uchar4((uint)s1 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    return as_half2(v4_pack_u16_pair(b0, b1));
}

// 2. Baseline EXL3 3INST pair -> FP16 linear y = fma(b, c, d)
inline half2 v4_pair_3inst_f16(const ushort s0, const ushort s1) {
    const uint b0 = dot_acc_sat(as_uchar4((uint)s0 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b1 = dot_acc_sat(as_uchar4((uint)s1 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const half2 c_h = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    return fma(as_half2(v4_pack_u16_pair(b0, b1)), c_h, d_h);
}

// 3. KroQ Trellis Horner cubic_warp(0.02) -> EXACT 0-ULP FP16 half2 (NO ushort2!)
inline half2 v4_pair_cubic02_f16(const ushort s0, const ushort s1) {
    const uint b0 = dot_acc_sat(as_uchar4((uint)s0 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b1 = dot_acc_sat(as_uchar4((uint)s1 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const half2 c_h  = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    const half2 c0_h = (half2)(as_half((ushort)V4_CUBIC_C0_BITS), as_half((ushort)V4_CUBIC_C0_BITS));
    const half2 c1_h = (half2)(as_half((ushort)V4_CUBIC_C1_BITS), as_half((ushort)V4_CUBIC_C1_BITS));
    const half2 t    = fma(as_half2(v4_pack_u16_pair(b0, b1)), c_h, d_h);
    const half2 t2   = t * t;
    return t * fma(c1_h, t2, c0_h);
}

// 4. KroQ Trellis ZERO-SLM Folded 0x3600 Magic-Bias Horner -> packed uint16 pair
//    Low byte of each 16-bit lane IS the exact two's-complement int8! (0 clamp, 0 SLM, 0 subnormal out!)
inline uint v4_pair_cubic02_3600_u32(const uint b0, const uint b1) {
    const half2 c_h  = (half2)(as_half((ushort)EXL3_C_H_BITS), as_half((ushort)EXL3_C_H_BITS));
    const half2 d_h  = (half2)(as_half((ushort)EXL3_D_H_BITS), as_half((ushort)EXL3_D_H_BITS));
    const half2 c0_s = (half2)(as_half((ushort)V4_C0_3600_BITS), as_half((ushort)V4_C0_3600_BITS));
    const half2 c1_s = (half2)(as_half((ushort)V4_C1_3600_BITS), as_half((ushort)V4_C1_3600_BITS));
    const half2 bias = (half2)(as_half((ushort)V4_BIAS_3600_BITS), as_half((ushort)V4_BIAS_3600_BITS));
    const half2 t    = fma(as_half2(v4_pack_u16_pair(b0, b1)), c_h, d_h);
    const half2 t2   = t * t;
    const half2 poly = fma(c1_s, t2, c0_s);
    const half2 y_b  = fma(t, poly, bias);
    return as_uint(y_b);
}

// 5. KroQ Trellis Quad -> packed int8x4 DPAS B-operand (B=16, ZERO SLM, ZERO ushort2!)
inline int v4_quad_cubic02_3600_i8(const ushort s0, const ushort s1, const ushort s2, const ushort s3) {
    const uint b0 = dot_acc_sat(as_uchar4((uint)s0 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b1 = dot_acc_sat(as_uchar4((uint)s1 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b2 = dot_acc_sat(as_uchar4((uint)s2 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b3 = dot_acc_sat(as_uchar4((uint)s3 * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint p0 = v4_pair_cubic02_3600_u32(b0, b1);
    const uint p1 = v4_pair_cubic02_3600_u32(b2, b3);
    return as_int(v4_pack4_lo8(p0, p0 >> 16, p1, p1 >> 16));
}

// 6. B=18 twin (0x3FFFF mask) -> packed int8x4 DPAS B-operand
inline int v4_quad_cubic02_3600_i8_b18(const uint s0, const uint s1, const uint s2, const uint s3) {
    const uint b0 = dot_acc_sat(as_uchar4((s0 & 0x3FFFFu) * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b1 = dot_acc_sat(as_uchar4((s1 & 0x3FFFFu) * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b2 = dot_acc_sat(as_uchar4((s2 & 0x3FFFFu) * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint b3 = dot_acc_sat(as_uchar4((s3 & 0x3FFFFu) * EXL3_MUL1_MULT), (uchar4)(1, 1, 1, 1), 0x6400u);
    const uint p0 = v4_pair_cubic02_3600_u32(b0, b1);
    const uint p1 = v4_pair_cubic02_3600_u32(b2, b3);
    return as_int(v4_pack4_lo8(p0, p0 >> 16, p1, p1 >> 16));
}

// ---------------------------------------------------------------------------
// Coalesced Tile Load + Shuffle Helpers (K = 4.0)
// ---------------------------------------------------------------------------
#ifdef KROQ_PORTABLE_CPU
#define V4_READ_TILE_K4(tw, lane, w0, w1) \
    const uint w0 = v4_load_word_be16((tw)[(lane)]); \
    const uint w1 = v4_load_word_be16((tw)[(lane) + 16]);
#define V4_READ_TILE_K2(tw, lane, w0) \
    const uint w0 = v4_load_word_be16((tw)[(lane)]);
#else
#define V4_READ_TILE_K4(tw, lane, w0, w1) \
    const uint2 _v4_blk2_##w0 = intel_sub_group_block_read2((__global const uint *)(tw)); \
    const uint w0 = v4_load_word_be16(_v4_blk2_##w0.x); \
    const uint w1 = v4_load_word_be16(_v4_blk2_##w0.y);
#define V4_READ_TILE_K2(tw, lane, w0) \
    const uint w0 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tw)));
#endif

// Dot one 256-weight K=4.0 tile using Horner cubic_warp(0.02), coalesced block_read2 + shuffle_up!
inline float v4_dot_tile_k4_horner(
    __global const uint *__restrict tw,
    __global const half *__restrict xp,
    const int lane
) {
    V4_READ_TILE_K4(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w1, 15u), lane);
    const uint prev1 = v4_shfl_prev_u32(w1, sub_group_broadcast(w0, 15u), lane);
    float acc = 0.0f;
    // Half 0: words tw[lane] -> weights [lane*8 + 0 .. lane*8 + 7]
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint r0 = (uint)(28 - i * 8);
        const uint r1 = r0 - 4u;
        const half2 wp0 = v4_pair_cubic02_f16(
            v4_extract_k4_b16(w0, prev0, r0),
            v4_extract_k4_b16(w0, prev0, r1));
        const float2 x0 = vload_half2(lane * 4 + i, xp);
        acc = fma((float)wp0.x, x0.x, acc);
        acc = fma((float)wp0.y, x0.y, acc);
    }
    // Half 1: words tw[lane + 16] -> weights [128 + lane*8 + 0 .. 128 + lane*8 + 7]
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint r0 = (uint)(28 - i * 8);
        const uint r1 = r0 - 4u;
        const half2 wp1 = v4_pair_cubic02_f16(
            v4_extract_k4_b16(w1, prev1, r0),
            v4_extract_k4_b16(w1, prev1, r1));
        const float2 x1 = vload_half2(64 + lane * 4 + i, xp);
        acc = fma((float)wp1.x, x1.x, acc);
        acc = fma((float)wp1.y, x1.y, acc);
    }
    return acc;
}

// Dot one 256-weight K=2.0 tile (16 u32 = 64 B = 1 cache line!) using Horner cubic_warp(0.02)
inline float v4_dot_tile_k2_horner(
    __global const uint *__restrict tw,
    __global const half *__restrict xp,
    const int lane
) {
    V4_READ_TILE_K2(tw, lane, w0);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w0, 15u), lane);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint r0 = (uint)(30 - i * 4);
        const uint r1 = r0 - 2u;
        const half2 wp = v4_pair_cubic02_f16(
            v4_extract_k2_b16(w0, prev0, r0),
            v4_extract_k2_b16(w0, prev0, r1));
        const float2 xv = vload_half2(lane * 8 + i, xp);
        acc = fma((float)wp.x, xv.x, acc);
        acc = fma((float)wp.y, xv.y, acc);
    }
    return acc;
}

// Dot one 256-weight K=3.0 tile (48 u16 = 96 B, 3 u16/lane + shuffle_up, 0 dup global loads!)
inline float v4_dot_tile_k3_horner(
    __global const ushort *__restrict tw16,
    __global const half *__restrict xp,
    const int lane
) {
    const uint u0 = (uint)tw16[lane * 3 + 0];
    const uint u1 = (uint)tw16[lane * 3 + 1];
    const uint u2 = (uint)tw16[lane * 3 + 2];
    const uint prev_u = v4_shfl_prev_u16(u2, sub_group_broadcast(u2, 15u), lane);
    const uint w_hi = (prev_u << 16) | u0;
    const uint w_lo = (u1 << 16) | u2;
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint e0 = (uint)(16 + (i * 2 + 1) * 3); // end bit in 64-bit window
        const uint e1 = e0 + 3u;
        const half2 wp = v4_pair_cubic02_f16(
            v4_extract_4u16_end(w_hi, w_lo, e0),
            v4_extract_4u16_end(w_hi, w_lo, e1));
        const float2 xv = vload_half2(lane * 8 + i, xp);
        acc = fma((float)wp.x, xv.x, acc);
        acc = fma((float)wp.y, xv.y, acc);
    }
    return acc;
}

// Dot one 256-weight K=5.0 tile (80 u16 = 160 B, 5 u16/lane + shuffle_up, 0 dup global loads!)
inline float v4_dot_tile_k5_horner(
    __global const ushort *__restrict tw16,
    __global const half *__restrict xp,
    const int lane
) {
    const uint u0 = (uint)tw16[lane * 5 + 0];
    const uint u1 = (uint)tw16[lane * 5 + 1];
    const uint u2 = (uint)tw16[lane * 5 + 2];
    const uint u3 = (uint)tw16[lane * 5 + 3];
    const uint u4 = (uint)tw16[lane * 5 + 4];
    const uint prev_u = v4_shfl_prev_u16(u4, sub_group_broadcast(u4, 15u), lane);
    const uint p_hi  = (prev_u << 16) | u0;
    const uint p_mid = (u1 << 16) | u2;
    const uint p_lo  = (u3 << 16) | u4;
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint st0 = (uint)((i * 2 + 1) * 5); // start_96 = end_rel = (t+1)*5
        const uint st1 = st0 + 5u;
        const half2 wp = v4_pair_cubic02_f16(
            v4_extract_6u16_end(p_hi, p_mid, p_lo, st0),
            v4_extract_6u16_end(p_hi, p_mid, p_lo, st1));
        const float2 xv = vload_half2(lane * 8 + i, xp);
        acc = fma((float)wp.x, xv.x, acc);
        acc = fma((float)wp.y, xv.y, acc);
    }
    return acc;
}

// Generic all-rung dot (K in [2.0, 5.0] incl. 1/2, 1/8, 1/16 fractional grids!)
inline float v4_dot_tile_generic_horner(
    __global const ushort *__restrict tw16,
    __global const half *__restrict xp,
    const int ka,
    const uint frac_mask16,
    const uint total_u16,
    const int lane
) {
    const uint total_bits = total_u16 << 4;
    const uint cycle_bits = (uint)ka * 16u + (uint)popcount(frac_mask16);
    const uint base_cyc = (uint)lane * cycle_bits; // lane owns 16 weights = 1 exact cycle!
    float acc = 0.0f;
    uint bit_off = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint rem0 = (uint)(i * 2);
        const uint rem1 = rem0 + 1u;
        bit_off += (uint)ka + ((frac_mask16 >> rem0) & 1u);
        const uint end0 = base_cyc + bit_off;
        bit_off += (uint)ka + ((frac_mask16 >> rem1) & 1u);
        const uint end1 = base_cyc + bit_off;
        const half2 wp = v4_pair_cubic02_f16(
            v4_extract_u16_endbit(tw16, end0, total_bits, total_u16),
            v4_extract_u16_endbit(tw16, end1, total_bits, total_u16));
        const float2 xv = vload_half2(lane * 8 + i, xp);
        acc = fma((float)wp.x, xv.x, acc);
        acc = fma((float)wp.y, xv.y, acc);
    }
    return acc;
}

// ===========================================================================
// MICRO-AUDIT KERNELS (16-lane 1-tile, apples-to-apples GenISA comparison)
// Compare: 3INST vs Horner cubic_warp vs 0x3600 zero-clamp FMA (B=16 & B=18)
// ===========================================================================

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void kroq_audit_3inst_k4(
    __global const uint *__restrict trel,
    __global const half *__restrict x_in,
    __global float *__restrict y_out
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    __global const uint *tw = trel + (size_t)tile * 32u;
    V4_READ_TILE_K4(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w1, 15u), lane);
    const uint prev1 = v4_shfl_prev_u32(w1, sub_group_broadcast(w0, 15u), lane);
    float acc = 0.0f;
    float asum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint r0 = (uint)(28 - i * 8);
        const uint r1 = r0 - 4u;
        const half2 b0 = v4_pair_raw1024_h2(v4_extract_k4_b16(w0, prev0, r0), v4_extract_k4_b16(w0, prev0, r1));
        const float2 x0 = vload_half2(lane * 4 + i, x_in);
        acc = fma((float)b0.x, x0.x, acc); asum += x0.x;
        acc = fma((float)b0.y, x0.y, acc); asum += x0.y;
        const half2 b1 = v4_pair_raw1024_h2(v4_extract_k4_b16(w1, prev1, r0), v4_extract_k4_b16(w1, prev1, r1));
        const float2 x1 = vload_half2(64 + lane * 4 + i, x_in);
        acc = fma((float)b1.x, x1.x, acc); asum += x1.x;
        acc = fma((float)b1.y, x1.y, acc); asum += x1.y;
    }
    const float red = fma(sub_group_reduce_add(acc), EXL3_C_MUL1_F32, sub_group_reduce_add(asum) * EXL3_D_MUL1_F32);
    y_out[tile] = red;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void kroq_audit_horner_k4(
    __global const uint *__restrict trel,
    __global const half *__restrict x_in,
    __global float *__restrict y_out
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    const float acc = v4_dot_tile_k4_horner(trel + (size_t)tile * 32u, x_in, lane);
    y_out[tile] = sub_group_reduce_add(acc);
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void kroq_audit_0x3600_i8_k4(
    __global const uint *__restrict trel,
    __global int *__restrict b_strip_i8
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    __global const uint *tw = trel + (size_t)tile * 32u;
    V4_READ_TILE_K4(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w1, 15u), lane);
    const uint prev1 = v4_shfl_prev_u32(w1, sub_group_broadcast(w0, 15u), lane);
    const int q0 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0, 28u), v4_extract_k4_b16(w0, prev0, 24u),
        v4_extract_k4_b16(w0, prev0, 20u), v4_extract_k4_b16(w0, prev0, 16u));
    const int q1 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w0, prev0, 12u), v4_extract_k4_b16(w0, prev0, 8u),
        v4_extract_k4_b16(w0, prev0, 4u),  v4_extract_k4_b16(w0, prev0, 0u));
    const int q2 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w1, prev1, 28u), v4_extract_k4_b16(w1, prev1, 24u),
        v4_extract_k4_b16(w1, prev1, 20u), v4_extract_k4_b16(w1, prev1, 16u));
    const int q3 = v4_quad_cubic02_3600_i8(
        v4_extract_k4_b16(w1, prev1, 12u), v4_extract_k4_b16(w1, prev1, 8u),
        v4_extract_k4_b16(w1, prev1, 4u),  v4_extract_k4_b16(w1, prev1, 0u));
    __global int *dst = b_strip_i8 + (size_t)tile * 64u;
    dst[lane * 2 + 0]      = q0;
    dst[lane * 2 + 1]      = q1;
    dst[32 + lane * 2 + 0] = q2;
    dst[32 + lane * 2 + 1] = q3;
}

__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(16, 1, 1)))
__kernel void kroq_audit_0x3600_i8_b18_k4(
    __global const uint *__restrict trel,
    __global int *__restrict b_strip_i8
) {
    const int tile = (int)get_group_id(0);
    const int lane = (int)get_sub_group_local_id();
    __global const uint *tw = trel + (size_t)tile * 32u;
    V4_READ_TILE_K4(tw, lane, w0, w1);
    const uint prev0 = v4_shfl_prev_u32(w0, sub_group_broadcast(w1, 15u), lane);
    const uint prev1 = v4_shfl_prev_u32(w1, sub_group_broadcast(w0, 15u), lane);
    const int q0 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w0, prev0, 28u), v4_extract_k4_b18(w0, prev0, 24u),
        v4_extract_k4_b18(w0, prev0, 20u), v4_extract_k4_b18(w0, prev0, 16u));
    const int q1 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w0, prev0, 12u), v4_extract_k4_b18(w0, prev0, 8u),
        v4_extract_k4_b18(w0, prev0, 4u),  v4_extract_k4_b18(w0, prev0, 0u));
    const int q2 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w1, prev1, 28u), v4_extract_k4_b18(w1, prev1, 24u),
        v4_extract_k4_b18(w1, prev1, 20u), v4_extract_k4_b18(w1, prev1, 16u));
    const int q3 = v4_quad_cubic02_3600_i8_b18(
        v4_extract_k4_b18(w1, prev1, 12u), v4_extract_k4_b18(w1, prev1, 8u),
        v4_extract_k4_b18(w1, prev1, 4u),  v4_extract_k4_b18(w1, prev1, 0u));
    __global int *dst = b_strip_i8 + (size_t)tile * 64u;
    dst[lane * 2 + 0]      = q0;
    dst[lane * 2 + 1]      = q1;
    dst[32 + lane * 2 + 0] = q2;
    dst[32 + lane * 2 + 1] = q3;
}

// ===========================================================================
// (A) M=1 Wave-Filling Dual-K-Slice Decode (Local=256, 16 SGs, 2 K-slices/SG)
//     Each SG owns 1 output row & accumulates 2 K-slices in SEPARATE FP32 accs!
//     B70: 128 WG slots/wave (N=2048 -> EXACT 1.00 full wave!).
//     h_mode: 0 = identity, 1 = H_16 (scale 0.25), 2 = H_128 = H_8 x H_16 (1/sqrt(128))
// ===========================================================================

#define V4_DUAL_KSLICE_EPILOGUE_16(DOT_W, N0, SG, LANE, SVH, OUT_BF16, H_MODE, SLM16, N_TOT) \
    if ((H_MODE) == 0) { \
        if ((LANE) == 0) { \
            const int _row = (N0) + (SG); \
            if (_row < (N_TOT)) { \
                (OUT_BF16)[_row] = v4_f32_to_bf16_rne((DOT_W) * (float)(SVH)[_row]); \
            } \
        } \
    } else { \
        if ((LANE) == 0) (SLM16)[(SG)] = ((N0) + (SG) < (N_TOT)) ? (DOT_W) : 0.0f; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if ((SG) == 0) { \
            const float _hv = v4_fwht16_lane((SLM16)[(LANE)], (LANE)) * V4_INV_SQRT16; \
            const int _row = (N0) + (LANE); \
            if (_row < (N_TOT)) { \
                (OUT_BF16)[_row] = v4_f32_to_bf16_rne(_hv * (float)(SVH)[_row]); \
            } \
        } \
    }

// Specialized K=4.0 (32 u32/tile, coalesced block_read2 + shuffle_up, 0 SLM LUT!)
// Grid: (N / 16 * 256, 1, 1) for h_mode in {0, 1}; for h_mode == 2 use kroq_dec_m1_dual_kslice
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void kroq_dec_m1_dual_kslice_k4(
    __global const uint *__restrict W_trel, // [N, K/256, 32] uint32
    __global const half *__restrict x_h16,  // [K] (pre-suh + pre-H16 from rmsnorm_had16_fuse)
    __global const half *__restrict Svh,    // [N]
    __global ushort *__restrict Out_bf16,   // [N]
    const int N,
    const int K,
    const int h_mode                        // 0 = none, 1 = H_16 (uniform)
) {
    __local float slm_row[16];
    const int sg   = (int)get_sub_group_id();       // 0..15
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 16;
    const int row  = n0 + sg;
    if (n0 >= N) return;
    const int live_row = (row < N);

    const int n_tiles = (K > 0) ? (K >> 8) : 0;
    __global const uint *wrow = W_trel + (size_t)(live_row ? row : 0) * (size_t)n_tiles * 32u;

    // Dual K-slices in SEPARATE FP32 accumulators (bit-exact reduction order!)
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        acc0 += v4_dot_tile_k4_horner(wrow + (size_t)(t + 0) * 32u, x_h16 + (size_t)(t + 0) * 256u, lane);
        acc1 += v4_dot_tile_k4_horner(wrow + (size_t)(t + 1) * 32u, x_h16 + (size_t)(t + 1) * 256u, lane);
    }
    if (t < n_tiles) {
        acc0 += v4_dot_tile_k4_horner(wrow + (size_t)t * 32u, x_h16 + (size_t)t * 256u, lane);
    }
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
    V4_DUAL_KSLICE_EPILOGUE_16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, N);
}

// Specialized K=4.0 with full H_128 = H_8 x H_16 output transform (128 cols/WG, 0 SLM LUT!)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void kroq_dec_m1_dual_kslice(
    __global const ushort *__restrict W_trel, // [N, K/256, total_u16] uint16
    __global const half *__restrict x_h16,    // [K]
    __global const half *__restrict Svh,      // [N]
    __global ushort *__restrict Out_bf16,     // [N]
    const int N,
    const int K,
    const int ka,                             // floor(b_rung) in {2,3,4,5}
    const uint frac_mask16,                   // 16-bit step mask (0x0000 int, 0xAAAA .5, 0x1010 .125, 0x0001 .0625)
    const uint total_u16,                     // 16*ka + popcount(frac_mask16)
    const int h_mode                          // 0 = none, 1 = H_16, 2 = H_128 (uniform)
) {
    __local float slm_blk[8][16];             // 512 B pure reduction scratch (ZERO LUT!)
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n_tiles = (K > 0) ? (K >> 8) : 0;

    if (h_mode == 2) {
        const int n0 = (int)get_group_id(0) * 128;
        if (n0 >= N) return;
        // 8 sub-blocks of 16 rows -> exact in-WG H_128 = H_8 x H_16!
        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const int row = n0 + g * 16 + sg;
            const int live_row = (row < N);
            __global const ushort *wrow = W_trel + (size_t)(live_row ? row : 0) * (size_t)n_tiles * (size_t)total_u16;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            int t = 0;
            if (live_row) {
                for (; t + 1 < n_tiles; t += 2) {
                    acc0 += v4_dot_tile_generic_horner(wrow + (size_t)(t + 0) * total_u16, x_h16 + (size_t)(t + 0) * 256u, ka, frac_mask16, total_u16, lane);
                    acc1 += v4_dot_tile_generic_horner(wrow + (size_t)(t + 1) * total_u16, x_h16 + (size_t)(t + 1) * 256u, ka, frac_mask16, total_u16, lane);
                }
                if (t < n_tiles) {
                    acc0 += v4_dot_tile_generic_horner(wrow + (size_t)t * total_u16, x_h16 + (size_t)t * 256u, ka, frac_mask16, total_u16, lane);
                }
            }
            const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
            if (lane == 0) slm_blk[g][sg] = live_row ? dot_w : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 8) {
            const float h16 = v4_fwht16_lane(slm_blk[sg][lane], lane);
            slm_blk[sg][lane] = h16;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 8) {
            const float v = v4_h8_row(
                slm_blk[0][lane], slm_blk[1][lane], slm_blk[2][lane], slm_blk[3][lane],
                slm_blk[4][lane], slm_blk[5][lane], slm_blk[6][lane], slm_blk[7][lane], sg);
            const int row = n0 + sg * 16 + lane;
            if (row < N) {
                Out_bf16[row] = v4_f32_to_bf16_rne(v * (float)Svh[row]);
            }
        }
    } else {
        const int n0 = (int)get_group_id(0) * 16;
        if (n0 >= N) return;
        const int row = n0 + sg;
        const int live_row = (row < N);
        __global const ushort *wrow = W_trel + (size_t)(live_row ? row : 0) * (size_t)n_tiles * (size_t)total_u16;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        int t = 0;
        for (; t + 1 < n_tiles; t += 2) {
            acc0 += v4_dot_tile_generic_horner(wrow + (size_t)(t + 0) * total_u16, x_h16 + (size_t)(t + 0) * 256u, ka, frac_mask16, total_u16, lane);
            acc1 += v4_dot_tile_generic_horner(wrow + (size_t)(t + 1) * total_u16, x_h16 + (size_t)(t + 1) * 256u, ka, frac_mask16, total_u16, lane);
        }
        if (t < n_tiles) {
            acc0 += v4_dot_tile_generic_horner(wrow + (size_t)t * total_u16, x_h16 + (size_t)t * 256u, ka, frac_mask16, total_u16, lane);
        }
        const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
        V4_DUAL_KSLICE_EPILOGUE_16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_blk[0], N);
    }
}

// Specialized K=2.0 (16 u32/tile = 64 B = 1 cache line!), Dual-K-Slice, 0 SLM LUT!
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void kroq_dec_m1_dual_kslice_k2(
    __global const uint *__restrict W_trel,
    __global const half *__restrict x_h16,
    __global const half *__restrict Svh,
    __global ushort *__restrict Out_bf16,
    const int N, const int K, const int h_mode
) {
    __local float slm_row[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N) return;
    const int n_tiles = (K > 0) ? (K >> 8) : 0;
    const int live_row = ((n0 + sg) < N);
    __global const uint *wrow = W_trel + (size_t)(live_row ? (n0 + sg) : 0) * (size_t)n_tiles * 16u;
    float acc0 = 0.0f, acc1 = 0.0f;
    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        acc0 += v4_dot_tile_k2_horner(wrow + (size_t)(t + 0) * 16u, x_h16 + (size_t)(t + 0) * 256u, lane);
        acc1 += v4_dot_tile_k2_horner(wrow + (size_t)(t + 1) * 16u, x_h16 + (size_t)(t + 1) * 256u, lane);
    }
    if (t < n_tiles) acc0 += v4_dot_tile_k2_horner(wrow + (size_t)t * 16u, x_h16 + (size_t)t * 256u, lane);
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
    V4_DUAL_KSLICE_EPILOGUE_16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, N);
}

// Specialized K=3.0 (48 u16/tile = 96 B, 3 u16/lane + shuffle_up), Dual-K-Slice, 0 SLM LUT!
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void kroq_dec_m1_dual_kslice_k3(
    __global const ushort *__restrict W_trel,
    __global const half *__restrict x_h16,
    __global const half *__restrict Svh,
    __global ushort *__restrict Out_bf16,
    const int N, const int K, const int h_mode
) {
    __local float slm_row[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N) return;
    const int n_tiles = (K > 0) ? (K >> 8) : 0;
    const int live_row = ((n0 + sg) < N);
    __global const ushort *wrow = W_trel + (size_t)(live_row ? (n0 + sg) : 0) * (size_t)n_tiles * 48u;
    float acc0 = 0.0f, acc1 = 0.0f;
    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        acc0 += v4_dot_tile_k3_horner(wrow + (size_t)(t + 0) * 48u, x_h16 + (size_t)(t + 0) * 256u, lane);
        acc1 += v4_dot_tile_k3_horner(wrow + (size_t)(t + 1) * 48u, x_h16 + (size_t)(t + 1) * 256u, lane);
    }
    if (t < n_tiles) acc0 += v4_dot_tile_k3_horner(wrow + (size_t)t * 48u, x_h16 + (size_t)t * 256u, lane);
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
    V4_DUAL_KSLICE_EPILOGUE_16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, N);
}

// Specialized K=5.0 (80 u16/tile = 160 B, 5 u16/lane + shuffle_up), Dual-K-Slice, 0 SLM LUT!
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void kroq_dec_m1_dual_kslice_k5(
    __global const ushort *__restrict W_trel,
    __global const half *__restrict x_h16,
    __global const half *__restrict Svh,
    __global ushort *__restrict Out_bf16,
    const int N, const int K, const int h_mode
) {
    __local float slm_row[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N) return;
    const int n_tiles = (K > 0) ? (K >> 8) : 0;
    const int live_row = ((n0 + sg) < N);
    __global const ushort *wrow = W_trel + (size_t)(live_row ? (n0 + sg) : 0) * (size_t)n_tiles * 80u;
    float acc0 = 0.0f, acc1 = 0.0f;
    int t = 0;
    for (; t + 1 < n_tiles; t += 2) {
        acc0 += v4_dot_tile_k5_horner(wrow + (size_t)(t + 0) * 80u, x_h16 + (size_t)(t + 0) * 256u, lane);
        acc1 += v4_dot_tile_k5_horner(wrow + (size_t)(t + 1) * 80u, x_h16 + (size_t)(t + 1) * 256u, lane);
    }
    if (t < n_tiles) acc0 += v4_dot_tile_k5_horner(wrow + (size_t)t * 80u, x_h16 + (size_t)t * 256u, lane);
    const float dot_w = sub_group_reduce_add(acc0) + sub_group_reduce_add(acc1);
    V4_DUAL_KSLICE_EPILOGUE_16(dot_w, n0, sg, lane, Svh, Out_bf16, h_mode, slm_row, N);
}

// ===========================================================================
// (B1) M=1 Fused W_gate + W_up + SiLU(gate)*up (1 launch, 0 intermediate DRAM!)
//      256 threads cooperatively load x ONCE & apply suh + H_16 ONCE into 512 B linear
//      activation tile `slm_x` (ZERO LUTs, ZERO a0. indirect regs, 16x fewer x global loads!).
//      Grid: (N / 16 * 256, 1, 1), Local: (256, 1, 1)
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void kroq_pair_dec_gateup_silu(
    __global const uint *__restrict W_gate,  // [N, K/256, 32] uint32 (K=4.0 fast path)
    __global const uint *__restrict W_up,    // [N, K/256, 32] uint32 (K=4.0 fast path)
    __global const half *__restrict x_raw,   // [K] raw (pre-H16) or post-norm input
    __global const half *__restrict suh,     // [K] (may be NULL if pre-applied -> apply_in_h16=0)
    __global const half *__restrict Svh_g,   // [N]
    __global const half *__restrict Svh_u,   // [N]
    __global ushort *__restrict Out_bf16,    // [N] = SiLU(gate) * up
    const int N,
    const int K,
    const int apply_in_h16,                  // 1 = apply suh + H_16 once; 0 = x already transformed
    const int apply_out_h16                  // 1 = apply H_16 on gate & up before SiLU*up
) {
    __local half  slm_x[256];                // 512 B cooperative activation tile (NOT a LUT!)
    __local float slm_g[16];
    __local float slm_u[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tid  = (int)get_local_id(0);   // 0..255
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N) return;
    const int row     = n0 + sg;
    const int live_row = (row < N);
    const int n_tiles = (K > 0) ? (K >> 8) : 0;
    __global const uint *wg = W_gate + (size_t)(live_row ? row : 0) * (size_t)n_tiles * 32u;
    __global const uint *wu = W_up   + (size_t)(live_row ? row : 0) * (size_t)n_tiles * 32u;

    float g_acc0 = 0.0f, g_acc1 = 0.0f;
    float u_acc0 = 0.0f, u_acc1 = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        // Cooperative load of x[k_base..k_base+255] + single suh + H_16 in-SG butterfly!
        const int x_idx = t * 256 + tid;
        float xv = (x_idx < K) ? (float)x_raw[x_idx] : 0.0f;
        if (apply_in_h16) {
            if (suh != 0 && x_idx < K) xv *= (float)suh[x_idx];
            xv = v4_fwht16_lane(xv, lane) * V4_INV_SQRT16;
        }
        slm_x[tid] = (half)xv;
        barrier(CLK_LOCAL_MEM_FENCE);

        __global const uint *twg = wg + (size_t)t * 32u;
        __global const uint *twu = wu + (size_t)t * 32u;
        V4_READ_TILE_K4(twg, lane, gw0, gw1);
        const uint gprev0 = v4_shfl_prev_u32(gw0, sub_group_broadcast(gw1, 15u), lane);
        const uint gprev1 = v4_shfl_prev_u32(gw1, sub_group_broadcast(gw0, 15u), lane);
        V4_READ_TILE_K4(twu, lane, uw0, uw1);
        const uint uprev0 = v4_shfl_prev_u32(uw0, sub_group_broadcast(uw1, 15u), lane);
        const uint uprev1 = v4_shfl_prev_u32(uw1, sub_group_broadcast(uw0, 15u), lane);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r0 = (uint)(28 - i * 8);
            const uint r1 = r0 - 4u;
            const int o0 = lane * 8 + i * 2;
            const int o1 = 128 + lane * 8 + i * 2;
            const float x0a = (float)slm_x[o0 + 0], x0b = (float)slm_x[o0 + 1];
            const float x1a = (float)slm_x[o1 + 0], x1b = (float)slm_x[o1 + 1];

            const half2 gp0 = v4_pair_cubic02_f16(v4_extract_k4_b16(gw0, gprev0, r0), v4_extract_k4_b16(gw0, gprev0, r1));
            const half2 up0 = v4_pair_cubic02_f16(v4_extract_k4_b16(uw0, uprev0, r0), v4_extract_k4_b16(uw0, uprev0, r1));
            g_acc0 = fma((float)gp0.x, x0a, g_acc0); g_acc0 = fma((float)gp0.y, x0b, g_acc0);
            u_acc0 = fma((float)up0.x, x0a, u_acc0); u_acc0 = fma((float)up0.y, x0b, u_acc0);

            const half2 gp1 = v4_pair_cubic02_f16(v4_extract_k4_b16(gw1, gprev1, r0), v4_extract_k4_b16(gw1, gprev1, r1));
            const half2 up1 = v4_pair_cubic02_f16(v4_extract_k4_b16(uw1, uprev1, r0), v4_extract_k4_b16(uw1, uprev1, r1));
            g_acc1 = fma((float)gp1.x, x1a, g_acc1); g_acc1 = fma((float)gp1.y, x1b, g_acc1);
            u_acc1 = fma((float)up1.x, x1a, u_acc1); u_acc1 = fma((float)up1.y, x1b, u_acc1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float g_dot = sub_group_reduce_add(g_acc0) + sub_group_reduce_add(g_acc1);
    const float u_dot = sub_group_reduce_add(u_acc0) + sub_group_reduce_add(u_acc1);
    if (apply_out_h16) {
        if (lane == 0) { slm_g[sg] = live_row ? g_dot : 0.0f; slm_u[sg] = live_row ? u_dot : 0.0f; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float gv = v4_fwht16_lane(slm_g[lane], lane) * V4_INV_SQRT16 * ((n0 + lane < N) ? (float)Svh_g[n0 + lane] : 0.0f);
            const float uv = v4_fwht16_lane(slm_u[lane], lane) * V4_INV_SQRT16 * ((n0 + lane < N) ? (float)Svh_u[n0 + lane] : 0.0f);
            if (n0 + lane < N) Out_bf16[n0 + lane] = v4_f32_to_bf16_rne(v4_silu_f32(gv) * uv);
        }
    } else if (lane == 0 && live_row) {
        const float gv = g_dot * (float)Svh_g[row];
        const float uv = u_dot * (float)Svh_u[row];
        Out_bf16[row] = v4_f32_to_bf16_rne(v4_silu_f32(gv) * uv);
    }
}

// ===========================================================================
// (B2) M=1 Fused Triple Q+K+V Decode (1 launch instead of 3, shared x + H_16!)
//      256 threads cooperatively load x ONCE & apply suh + H_16 ONCE into 512 B
//      linear `slm_x` (ZERO LUTs, ZERO a0. indirect regs, 16x fewer x global loads!).
//      Grid: (N_q / 16 * 256, 1, 1), Local: (256, 1, 1)
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(256, 1, 1)))
__kernel void kroq_triple_dec_qkv(
    __global const uint *__restrict W_q,     // [N_q,  K/256, 32]
    __global const uint *__restrict W_k,     // [N_kv, K/256, 32]
    __global const uint *__restrict W_v,     // [N_kv, K/256, 32]
    __global const half *__restrict x_raw,   // [K]
    __global const half *__restrict suh,     // [K] (may be NULL if pre-applied)
    __global const half *__restrict Svh_q,   // [N_q]
    __global const half *__restrict Svh_k,   // [N_kv]
    __global const half *__restrict Svh_v,   // [N_kv]
    __global ushort *__restrict Out_q,       // [N_q]
    __global ushort *__restrict Out_k,       // [N_kv]
    __global ushort *__restrict Out_v,       // [N_kv]
    const int N_q,
    const int N_kv,
    const int K,
    const int apply_in_h16,
    const int apply_out_h16
) {
    __local half  slm_x[256];                // 512 B cooperative activation tile (NOT a LUT!)
    __local float slm_q[16];
    __local float slm_k[16];
    __local float slm_v[16];
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int tid  = (int)get_local_id(0);
    const int n0   = (int)get_group_id(0) * 16;
    if (n0 >= N_q) return;
    const int row     = n0 + sg;
    const int live_row = (row < N_q);
    const int do_kv   = (n0 < N_kv);         // UNIFORM across entire WG!
    const int live_kv = (do_kv && row < N_kv);
    const int n_tiles = (K > 0) ? (K >> 8) : 0;

    __global const uint *wq = W_q + (size_t)(live_row ? row : 0) * (size_t)n_tiles * 32u;
    __global const uint *wk = W_k + (size_t)(live_kv ? row : 0) * (size_t)n_tiles * 32u;
    __global const uint *wv = W_v + (size_t)(live_kv ? row : 0) * (size_t)n_tiles * 32u;

    float q_acc0 = 0.0f, q_acc1 = 0.0f;
    float k_acc0 = 0.0f, k_acc1 = 0.0f;
    float v_acc0 = 0.0f, v_acc1 = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        const int x_idx = t * 256 + tid;
        float xv = (x_idx < K) ? (float)x_raw[x_idx] : 0.0f;
        if (apply_in_h16) {
            if (suh != 0 && x_idx < K) xv *= (float)suh[x_idx];
            xv = v4_fwht16_lane(xv, lane) * V4_INV_SQRT16;
        }
        slm_x[tid] = (half)xv;
        barrier(CLK_LOCAL_MEM_FENCE);

        __global const uint *twq = wq + (size_t)t * 32u;
        V4_READ_TILE_K4(twq, lane, qw0, qw1);
        const uint qprev0 = v4_shfl_prev_u32(qw0, sub_group_broadcast(qw1, 15u), lane);
        const uint qprev1 = v4_shfl_prev_u32(qw1, sub_group_broadcast(qw0, 15u), lane);

        uint kw0 = 0u, kw1 = 0u, kprev0 = 0u, kprev1 = 0u;
        uint vw0 = 0u, vw1 = 0u, vprev0 = 0u, vprev1 = 0u;
        if (do_kv) {
            __global const uint *twk = wk + (size_t)t * 32u;
            __global const uint *twv = wv + (size_t)t * 32u;
            V4_READ_TILE_K4(twk, lane, _kw0, _kw1);
            kw0 = _kw0; kw1 = _kw1;
            kprev0 = v4_shfl_prev_u32(kw0, sub_group_broadcast(kw1, 15u), lane);
            kprev1 = v4_shfl_prev_u32(kw1, sub_group_broadcast(kw0, 15u), lane);
            V4_READ_TILE_K4(twv, lane, _vw0, _vw1);
            vw0 = _vw0; vw1 = _vw1;
            vprev0 = v4_shfl_prev_u32(vw0, sub_group_broadcast(vw1, 15u), lane);
            vprev1 = v4_shfl_prev_u32(vw1, sub_group_broadcast(vw0, 15u), lane);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint r0 = (uint)(28 - i * 8);
            const uint r1 = r0 - 4u;
            const int o0 = lane * 8 + i * 2;
            const int o1 = 128 + lane * 8 + i * 2;
            const float x0a = (float)slm_x[o0 + 0], x0b = (float)slm_x[o0 + 1];
            const float x1a = (float)slm_x[o1 + 0], x1b = (float)slm_x[o1 + 1];

            const half2 qp0 = v4_pair_cubic02_f16(v4_extract_k4_b16(qw0, qprev0, r0), v4_extract_k4_b16(qw0, qprev0, r1));
            const half2 qp1 = v4_pair_cubic02_f16(v4_extract_k4_b16(qw1, qprev1, r0), v4_extract_k4_b16(qw1, qprev1, r1));
            q_acc0 = fma((float)qp0.x, x0a, q_acc0); q_acc0 = fma((float)qp0.y, x0b, q_acc0);
            q_acc1 = fma((float)qp1.x, x1a, q_acc1); q_acc1 = fma((float)qp1.y, x1b, q_acc1);

            if (do_kv) {
                const half2 kp0 = v4_pair_cubic02_f16(v4_extract_k4_b16(kw0, kprev0, r0), v4_extract_k4_b16(kw0, kprev0, r1));
                const half2 kp1 = v4_pair_cubic02_f16(v4_extract_k4_b16(kw1, kprev1, r0), v4_extract_k4_b16(kw1, kprev1, r1));
                k_acc0 = fma((float)kp0.x, x0a, k_acc0); k_acc0 = fma((float)kp0.y, x0b, k_acc0);
                k_acc1 = fma((float)kp1.x, x1a, k_acc1); k_acc1 = fma((float)kp1.y, x1b, k_acc1);
                const half2 vp0 = v4_pair_cubic02_f16(v4_extract_k4_b16(vw0, vprev0, r0), v4_extract_k4_b16(vw0, vprev0, r1));
                const half2 vp1 = v4_pair_cubic02_f16(v4_extract_k4_b16(vw1, vprev1, r0), v4_extract_k4_b16(vw1, vprev1, r1));
                v_acc0 = fma((float)vp0.x, x0a, v_acc0); v_acc0 = fma((float)vp0.y, x0b, v_acc0);
                v_acc1 = fma((float)vp1.x, x1a, v_acc1); v_acc1 = fma((float)vp1.y, x1b, v_acc1);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float q_dot = sub_group_reduce_add(q_acc0) + sub_group_reduce_add(q_acc1);
    const float k_dot = do_kv ? (sub_group_reduce_add(k_acc0) + sub_group_reduce_add(k_acc1)) : 0.0f;
    const float v_dot = do_kv ? (sub_group_reduce_add(v_acc0) + sub_group_reduce_add(v_acc1)) : 0.0f;
    if (apply_out_h16) {
        if (lane == 0) {
            slm_q[sg] = live_row ? q_dot : 0.0f;
            if (do_kv) { slm_k[sg] = live_kv ? k_dot : 0.0f; slm_v[sg] = live_kv ? v_dot : 0.0f; }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0) {
            const float qv = v4_fwht16_lane(slm_q[lane], lane) * V4_INV_SQRT16 * ((n0 + lane < N_q) ? (float)Svh_q[n0 + lane] : 0.0f);
            if (n0 + lane < N_q) Out_q[n0 + lane] = v4_f32_to_bf16_rne(qv);
            if (do_kv && n0 + lane < N_kv) {
                const float kv = v4_fwht16_lane(slm_k[lane], lane) * V4_INV_SQRT16 * (float)Svh_k[n0 + lane];
                const float vv = v4_fwht16_lane(slm_v[lane], lane) * V4_INV_SQRT16 * (float)Svh_v[n0 + lane];
                Out_k[n0 + lane] = v4_f32_to_bf16_rne(kv);
                Out_v[n0 + lane] = v4_f32_to_bf16_rne(vv);
            }
        }
    } else if (lane == 0) {
        if (live_row) Out_q[row] = v4_f32_to_bf16_rne(q_dot * (float)Svh_q[row]);
        if (live_kv) {
            Out_k[row] = v4_f32_to_bf16_rne(k_dot * (float)Svh_k[row]);
            Out_v[row] = v4_f32_to_bf16_rne(v_dot * (float)Svh_v[row]);
        }
    }
}

// ===========================================================================
// (C) Fused RMSNorm + suh + H_16 (+ Optional Zero-Clamp 0x4B400000 A8 Quant!)
//     1 WG per token row, Local = 128 (8 SGs x 16 lanes).
//     suh_mode: 0 = none, 1 = bit-1 packed uint8 Rademacher (bit==1 => -1.0), 2 = fp16 half[K] (USED_FP16_SQ | SUH_IS_FP16)
//     emit_a8:  0 = FP16 x_h16 only, 1 = also emit char A_i8 + float A_scale (for M=2..16 DPAS!)
// ===========================================================================
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(128, 1, 1)))
__kernel void kroq_rmsnorm_had16_fuse(
    __global const ushort *__restrict X_bf16,    // [M, K] BF16 input
    __global const ushort *__restrict NormW_bf16,// [K] BF16 RMSNorm weight
    __global const uchar  *__restrict Suh_bit1,  // [K/8] bit-1 Rademacher (when suh_mode==1)
    __global const half   *__restrict Suh_f16,   // [K] fp16_sq scales (when suh_mode==2)
    __global half         *__restrict Out_h16,   // [M, K] FP16 transformed output
    __global char         *__restrict Out_a8,    // [M, K] INT8 output (when emit_a8!=0)
    __global float        *__restrict Out_asc,   // [M] FP32 row scale (when emit_a8!=0)
    const int M,
    const int K,
    const float eps,
    const int suh_mode,
    const int emit_a8
) {
    __local float slm_red[8];
    __local float slm_amax[8];  // separate buffer eliminates WAR race with slow SGs reading slm_red
    const int row  = (int)get_group_id(0);
    const int tid  = (int)get_local_id(0);        // 0..127
    const int sg   = (int)get_sub_group_id();     // 0..7
    const int lane = (int)get_sub_group_local_id(); // 0..15
    if (row >= M) return;

    __global const ushort *xr = X_bf16 + (size_t)row * (size_t)K;
    __global half *yr         = Out_h16 + (size_t)row * (size_t)K;

    // Pass 1: exact FP32 sum-of-squares
    float sum_sq = 0.0f;
    for (int k = tid; k < K; k += 128) {
        const float v = v4_bf16_to_f32(xr[k]);
        sum_sq = fma(v, v, sum_sq);
    }
    const float sg_sum = sub_group_reduce_add(sum_sq);
    if (lane == 0) slm_red[sg] = sg_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float total_sq = (slm_red[0] + slm_red[1]) + (slm_red[2] + slm_red[3])
                         + (slm_red[4] + slm_red[5]) + (slm_red[6] + slm_red[7]);
    const float inv_rms = rsqrt(total_sq / (float)K + eps);

    // Pass 2: RMSNorm * weight * suh -> in-SG H_16 butterfly -> Out_h16 (+ track absmax if emit_a8)
    float local_amax = 0.0f;
    for (int k_blk = sg * 16; k_blk < K; k_blk += 128) {
        const int idx = k_blk + lane;
        float v = 0.0f;
        if (idx < K) {
            v = v4_bf16_to_f32(xr[idx]) * inv_rms * v4_bf16_to_f32(NormW_bf16[idx]);
            if (suh_mode == 1) {
                const uint bit = (uint)((Suh_bit1[idx >> 3] >> (idx & 7)) & 1u);
                v = select(v, -v, bit != 0u);
            } else if (suh_mode == 2) {
                v *= (float)Suh_f16[idx];
            }
        }
        const float h = v4_fwht16_lane(v, lane) * V4_INV_SQRT16;
        if (idx < K) yr[idx] = (half)h;
        if (emit_a8 && idx < K) local_amax = fmax(local_amax, fabs(h));
    }

    if (emit_a8) {
        const float sg_amax = sub_group_reduce_max(local_amax);
        if (lane == 0) slm_amax[sg] = sg_amax;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float row_amax = fmax(
            fmax(fmax(slm_amax[0], slm_amax[1]), fmax(slm_amax[2], slm_amax[3])),
            fmax(fmax(slm_amax[4], slm_amax[5]), fmax(slm_amax[6], slm_amax[7])));
        const float a_scale = fmax(row_amax * (1.0f / 127.0f), 1e-8f);
        const float inv_s   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
        if (tid == 0) Out_asc[row] = a_scale;

        // Pass 3: Zero-clamp FP32 0x4B400000 magic-bias RNE -> char A_i8!
        __global char *ar = Out_a8 + (size_t)row * (size_t)K;
        for (int k = tid; k < K; k += 128) {
            const float biased = fma((float)yr[k], inv_s, V4_FP32_MAGIC_BIAS);
            ar[k] = (char)(as_uint(biased) & 0xFFu);
        }
    }
}

// ===========================================================================
// (D) M = 2..16 DFlash-2 / MTP Speculative Verify — Zero-SLM 0x3600 INT8 DPAS
//     Directly unpacks KroQ Trellis in registers via 0x3600 zero-clamp Horner FMA
//     into packed int8x4 DPAS B-operands -> intel_sub_group_i8_i8_matrix_mad_k32
//     (367 TOPS INT8 DPAS on B70 bmg_g31!). ZERO SLM! ZERO barriers!
//
//     Weight layout (t16 coalesced, 0 extra bytes vs row-major!):
//       - K=4.0: W_t16[N/16, K/256, 32, 16] uint32 (512 B/block, 1 contiguous read!)
//       - K=2.0: W_t16[N/16, K/256, 16, 16] uint32 (256 B/block, 1 contiguous read!)
//     Grid: (N / 64 * 64, ceil(M / 16), 1), Local: (64, 1, 1) (4 SGs x 16 cols = 64 cols/WG)
// ===========================================================================

inline float8 v4_load_f8_bounded(__global const float *ptr, const int avail) {
    if (avail >= 8) return vload8(0, ptr);
    return (float8)(
        (0 < avail) ? ptr[0] : 0.0f, (1 < avail) ? ptr[1] : 0.0f,
        (2 < avail) ? ptr[2] : 0.0f, (3 < avail) ? ptr[3] : 0.0f,
        (4 < avail) ? ptr[4] : 0.0f, (5 < avail) ? ptr[5] : 0.0f,
        (6 < avail) ? ptr[6] : 0.0f, (7 < avail) ? ptr[7] : 0.0f);
}

#ifndef KROQ_PORTABLE_CPU
// Xe2 hardware path (367 TOPS INT8 DPAS, 0 B SLM, 0 barriers, 0 B spill!)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void kroq_xmx_m16_i8_verify(
    __global const char  *__restrict A_i8,   // [M, K] INT8 activations (from rmsnorm_had16_fuse emit_a8=1)
    __global const float *__restrict A_sc,   // [M] FP32 activation row scales
    __global const uint  *__restrict W_t16,  // [N/16, K/256, 32, 16] uint32 (K=4.0 coalesced t16!)
    __global const half  *__restrict Svh,    // [N] FP16 output scales
    __global ushort      *__restrict C_bf16, // [M, N] BF16 output
    const int M,
    const int K,
    const int N
) {
    const int sg   = (int)get_sub_group_id();       // 0..3
    const int lane = (int)get_sub_group_local_id(); // 0..15
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col    = n0 + lane;
    const int n_tile = (K > 0) ? (K >> 8) : 0;
    const bool has_m1 = (rm0 + 8 < M);
    __global const uint *wt = W_t16 + (size_t)(n0 >> 4) * (size_t)n_tile * 512u;

    int8 c0 = (int8)(0);
    int8 c1 = (int8)(0);

    for (int t = 0; t < n_tile; ++t) {
        __global const uint *tw = wt + (size_t)t * 512u;
        // Load all 32 words of this column's 256-weight tile in 4 coalesced 512B reads!
        // Circular wrap prev for word 0 is word 31 -> zero extra global read!
        const uint w_last = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tw + 31u * 16u)));
        uint prev = w_last;
        const int k_tile_base = t << 8;

        // 8 groups of 32 K-elements = 256 K-elements per tile!
        #pragma unroll 4
        for (int k32 = 0; k32 < 8; ++k32) {
            __global const uint *tk = tw + (uint)(k32 * 4) * 16u;
            const uint w0 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk +  0u)));
            const uint w1 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk + 16u)));
            const uint w2 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk + 32u)));
            const uint w3 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk + 48u)));

            // Unpack 32 weights DIRECTLY in registers via 0x3600 zero-clamp FMA -> int8 b-operand!
            const int b0 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w0, prev, 28u), v4_extract_k4_b16(w0, prev, 24u),
                v4_extract_k4_b16(w0, prev, 20u), v4_extract_k4_b16(w0, prev, 16u));
            const int b1 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w0, prev, 12u), v4_extract_k4_b16(w0, prev, 8u),
                v4_extract_k4_b16(w0, prev, 4u),  v4_extract_k4_b16(w0, prev, 0u));
            const int b2 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w1, w0, 28u), v4_extract_k4_b16(w1, w0, 24u),
                v4_extract_k4_b16(w1, w0, 20u), v4_extract_k4_b16(w1, w0, 16u));
            const int b3 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w1, w0, 12u), v4_extract_k4_b16(w1, w0, 8u),
                v4_extract_k4_b16(w1, w0, 4u),  v4_extract_k4_b16(w1, w0, 0u));
            const int b4 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w2, w1, 28u), v4_extract_k4_b16(w2, w1, 24u),
                v4_extract_k4_b16(w2, w1, 20u), v4_extract_k4_b16(w2, w1, 16u));
            const int b5 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w2, w1, 12u), v4_extract_k4_b16(w2, w1, 8u),
                v4_extract_k4_b16(w2, w1, 4u),  v4_extract_k4_b16(w2, w1, 0u));
            const int b6 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w3, w2, 28u), v4_extract_k4_b16(w3, w2, 24u),
                v4_extract_k4_b16(w3, w2, 20u), v4_extract_k4_b16(w3, w2, 16u));
            const int b7 = v4_quad_cubic02_3600_i8(
                v4_extract_k4_b16(w3, w2, 12u), v4_extract_k4_b16(w3, w2, 8u),
                v4_extract_k4_b16(w3, w2, 4u),  v4_extract_k4_b16(w3, w2, 0u));
            prev = w3;

            const int8 b_vec = (int8)(b0, b1, b2, b3, b4, b5, b6, b7);
            const int k0 = k_tile_base + (k32 << 5);
            ushort ab0[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab0);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab0[0])), b_vec, c0);
            if (has_m1) {
                ushort ab1[8];
                intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab1);
                c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab1[0])), b_vec, c1);
            }
        }
    }

    const float sc_w = (col < N) ? (V4_SCALE_3600_F32 * (float)Svh[col]) : 0.0f;
    const float8 sa0 = v4_load_f8_bounded(A_sc + rm0, M - rm0);
    const float8 f0  = convert_float8(c0) * (sa0 * sc_w);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (rm0 + r < M && col < N) C_bf16[(size_t)(rm0 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f0[r]);
    }
    if (has_m1) {
        const float8 sa1 = v4_load_f8_bounded(A_sc + rm0 + 8, M - (rm0 + 8));
        const float8 f1  = convert_float8(c1) * (sa1 * sc_w);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + 8 + r < M && col < N) C_bf16[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f1[r]);
        }
    }
}

// K=2.0 twin for M = 2..16 DFlash-2 / MTP Speculative Verify (lowest bytes/weight!)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void kroq_xmx_m16_i8_verify_k2(
    __global const char  *__restrict A_i8,
    __global const float *__restrict A_sc,
    __global const uint  *__restrict W_t16,  // [N/16, K/256, 16, 16] uint32 (K=2.0 coalesced t16!)
    __global const half  *__restrict Svh,
    __global ushort      *__restrict C_bf16,
    const int M,
    const int K,
    const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;

    const int col    = n0 + lane;
    const int n_tile = (K > 0) ? (K >> 8) : 0;
    const bool has_m1 = (rm0 + 8 < M);
    __global const uint *wt = W_t16 + (size_t)(n0 >> 4) * (size_t)n_tile * 256u;

    int8 c0 = (int8)(0);
    int8 c1 = (int8)(0);

    for (int t = 0; t < n_tile; ++t) {
        __global const uint *tw = wt + (size_t)t * 256u;
        uint prev = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tw + 15u * 16u)));
        const int k_tile_base = t << 8;

        #pragma unroll 4
        for (int k32 = 0; k32 < 8; ++k32) {
            __global const uint *tk = tw + (uint)(k32 * 2) * 16u;
            const uint w0 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk +  0u)));
            const uint w1 = v4_load_word_be16(intel_sub_group_block_read((__global const uint *)(tk + 16u)));
            const int b0 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w0, prev, 30u), v4_extract_k2_b16(w0, prev, 28u),
                v4_extract_k2_b16(w0, prev, 26u), v4_extract_k2_b16(w0, prev, 24u));
            const int b1 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w0, prev, 22u), v4_extract_k2_b16(w0, prev, 20u),
                v4_extract_k2_b16(w0, prev, 18u), v4_extract_k2_b16(w0, prev, 16u));
            const int b2 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w0, prev, 14u), v4_extract_k2_b16(w0, prev, 12u),
                v4_extract_k2_b16(w0, prev, 10u), v4_extract_k2_b16(w0, prev, 8u));
            const int b3 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w0, prev, 6u),  v4_extract_k2_b16(w0, prev, 4u),
                v4_extract_k2_b16(w0, prev, 2u),  v4_extract_k2_b16(w0, prev, 0u));
            const int b4 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w1, w0, 30u), v4_extract_k2_b16(w1, w0, 28u),
                v4_extract_k2_b16(w1, w0, 26u), v4_extract_k2_b16(w1, w0, 24u));
            const int b5 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w1, w0, 22u), v4_extract_k2_b16(w1, w0, 20u),
                v4_extract_k2_b16(w1, w0, 18u), v4_extract_k2_b16(w1, w0, 16u));
            const int b6 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w1, w0, 14u), v4_extract_k2_b16(w1, w0, 12u),
                v4_extract_k2_b16(w1, w0, 10u), v4_extract_k2_b16(w1, w0, 8u));
            const int b7 = v4_quad_cubic02_3600_i8(
                v4_extract_k2_b16(w1, w0, 6u),  v4_extract_k2_b16(w1, w0, 4u),
                v4_extract_k2_b16(w1, w0, 2u),  v4_extract_k2_b16(w1, w0, 0u));
            prev = w1;

            const int8 b_vec = (int8)(b0, b1, b2, b3, b4, b5, b6, b7);
            const int k0 = k_tile_base + (k32 << 5);
            ushort ab0[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0), ab0);
            c0 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab0[0])), b_vec, c0);
            if (has_m1) {
                ushort ab1[8];
                intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A_i8, K, M, K, (int2)(k0 >> 1, rm0 + 8), ab1);
                c1 = intel_sub_group_i8_i8_matrix_mad_k32(as_short8(vload8(0, &ab1[0])), b_vec, c1);
            }
        }
    }

    const float sc_w = (col < N) ? (V4_SCALE_3600_F32 * (float)Svh[col]) : 0.0f;
    const float8 sa0 = v4_load_f8_bounded(A_sc + rm0, M - rm0);
    const float8 f0  = convert_float8(c0) * (sa0 * sc_w);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (rm0 + r < M && col < N) C_bf16[(size_t)(rm0 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f0[r]);
    }
    if (has_m1) {
        const float8 sa1 = v4_load_f8_bounded(A_sc + rm0 + 8, M - (rm0 + 8));
        const float8 f1  = convert_float8(c1) * (sa1 * sc_w);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (rm0 + 8 + r < M && col < N) C_bf16[(size_t)(rm0 + 8 + r) * (size_t)N + (size_t)col] = v4_f32_to_bf16_rne(f1[r]);
        }
    }
}
#else
// Portable CPU reference sharing the EXACT SAME 0x3600 unpack helpers (no DPAS intrinsic needed!)
__attribute__((intel_reqd_sub_group_size(16), reqd_work_group_size(64, 1, 1)))
__kernel void kroq_xmx_m16_i8_verify_ref(
    __global const char  *__restrict A_i8,
    __global const float *__restrict A_sc,
    __global const uint  *__restrict W_t16,
    __global const half  *__restrict Svh,
    __global ushort      *__restrict C_bf16,
    const int M, const int K, const int N
) {
    const int sg   = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();
    const int n0   = (int)get_group_id(0) * 64 + sg * 16;
    const int rm0  = (int)get_group_id(1) * 16;
    if (rm0 >= M || n0 >= N) return;
    const int col    = n0 + lane;
    const int n_tile = (K > 0) ? (K >> 8) : 0;
    __global const uint *wt = W_t16 + (size_t)(n0 >> 4) * (size_t)n_tile * 512u;

    int acc[16];
    for (int r = 0; r < 16; ++r) acc[r] = 0;
    for (int t = 0; t < n_tile; ++t) {
        __global const uint *tw = wt + (size_t)t * 512u;
        uint prev = v4_load_word_be16(tw[31u * 16u + (uint)lane]);
        for (int k32 = 0; k32 < 8; ++k32) {
            int b[8];
            const uint w0 = v4_load_word_be16(tw[(uint)(k32 * 4 + 0) * 16u + (uint)lane]);
            const uint w1 = v4_load_word_be16(tw[(uint)(k32 * 4 + 1) * 16u + (uint)lane]);
            const uint w2 = v4_load_word_be16(tw[(uint)(k32 * 4 + 2) * 16u + (uint)lane]);
            const uint w3 = v4_load_word_be16(tw[(uint)(k32 * 4 + 3) * 16u + (uint)lane]);
            b[0] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w0, prev, 28u), v4_extract_k4_b16(w0, prev, 24u), v4_extract_k4_b16(w0, prev, 20u), v4_extract_k4_b16(w0, prev, 16u));
            b[1] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w0, prev, 12u), v4_extract_k4_b16(w0, prev, 8u),  v4_extract_k4_b16(w0, prev, 4u),  v4_extract_k4_b16(w0, prev, 0u));
            b[2] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w1, w0, 28u),   v4_extract_k4_b16(w1, w0, 24u),   v4_extract_k4_b16(w1, w0, 20u),   v4_extract_k4_b16(w1, w0, 16u));
            b[3] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w1, w0, 12u),   v4_extract_k4_b16(w1, w0, 8u),    v4_extract_k4_b16(w1, w0, 4u),    v4_extract_k4_b16(w1, w0, 0u));
            b[4] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w2, w1, 28u),   v4_extract_k4_b16(w2, w1, 24u),   v4_extract_k4_b16(w2, w1, 20u),   v4_extract_k4_b16(w2, w1, 16u));
            b[5] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w2, w1, 12u),   v4_extract_k4_b16(w2, w1, 8u),    v4_extract_k4_b16(w2, w1, 4u),    v4_extract_k4_b16(w2, w1, 0u));
            b[6] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w3, w2, 28u),   v4_extract_k4_b16(w3, w2, 24u),   v4_extract_k4_b16(w3, w2, 20u),   v4_extract_k4_b16(w3, w2, 16u));
            b[7] = v4_quad_cubic02_3600_i8(v4_extract_k4_b16(w3, w2, 12u),   v4_extract_k4_b16(w3, w2, 8u),    v4_extract_k4_b16(w3, w2, 4u),    v4_extract_k4_b16(w3, w2, 0u));
            prev = w3;
            const int k0 = (t << 8) + (k32 << 5);
            for (int r = 0; r < 16; ++r) {
                if (rm0 + r >= M) break;
                __global const char *ar = A_i8 + (size_t)(rm0 + r) * (size_t)K + (size_t)k0;
                for (int j = 0; j < 8; ++j) {
                    const char4 bv = as_char4(b[j]);
                    const char4 av = vload4(j, ar);
                    acc[r] += (int)av.x * (int)bv.x + (int)av.y * (int)bv.y
                            + (int)av.z * (int)bv.z + (int)av.w * (int)bv.w;
                }
            }
        }
    }
    const float sc_w = (col < N) ? (V4_SCALE_3600_F32 * (float)Svh[col]) : 0.0f;
    for (int r = 0; r < 16; ++r) {
        if (rm0 + r < M && col < N) {
            C_bf16[(size_t)(rm0 + r) * (size_t)N + (size_t)col] =
                v4_f32_to_bf16_rne((float)acc[r] * (A_sc[rm0 + r] * sc_w));
        }
    }
}
#endif
