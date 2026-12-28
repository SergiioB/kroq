/* SPDX-License-Identifier: Apache-2.0
 *
 * kroq_ref.h — Normative C11 reference codec for KroQ v1.0
 *              (Kronecker-Fisher Quantization: KRQ1 / KRZ1 + XEV4 / XEZ4 compat)
 *
 * Properties:
 *   - Pure C11, zero external dependencies (only <stdint.h>, <stddef.h>, <math.h>).
 *   - Bit-exact (0-ULP) IEEE-754 binary16 multiply & FMA in pure integer arithmetic.
 *   - Full Bresenham 1/8 bpw (default) & 1/16 bpw circular trellis packing/unpacking
 *     for all rates n in [24..96] (1.5000..6.0000 bpw) and B in {16, 18}.
 *   - Normative cubic_warp(beta=0.02) FP16 codebook, 0x3600 zero-SLM FP16->INT8
 *     folded-bias transcoding, and 0x4B400000 FP32 magic-bias A8 / k8v4 quantization.
 *   - Orthonormal Walsh-Hadamard H_16 / H_128 transforms, suh/svh/s_row/g_scale,
 *     and 4 KiB NVMe MoE slab alignment helpers.
 */
#ifndef KROQ_REF_H
#define KROQ_REF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Wire Formats & Magic Constants
 * ========================================================================= */
#define KROQ_WIRE_VER               1u
#define KROQ_MAGIC_KRQ1             0x3151524Bu /* Little-endian ASCII "KRQ1" */
#define KROQ_MAGIC_KRZ1             0x315A524Bu /* Little-endian ASCII "KRZ1" */

/* Forbidden magic (explicitly rejected fail-closed even when allow_compat != 0) */
#define KROQ_FORBIDDEN_MAGIC_4VEX   0x34564558u /* Byte-swapped "4VEX" */

/* Legacy compatibility magics (accepted when allow_compat != 0) */
#define KROQ_COMPAT_MAGIC_XEV4      0x58455634u /* Big-endian ASCII "XEV4" */
#define KROQ_COMPAT_MAGIC_XEZ4      0x58455A34u /* Big-endian ASCII "XEZ4" */
#define KROQ_COMPAT_WIRE_VER_V4     4u
#define KROQ_COMPAT_WIRE_VER_V4P1   41u

#define KROQ_HEADER_LEN             12u
#define KROQ_TILE_LEN               256
#define KROQ_HAD_16                 16
#define KROQ_HAD_128                128
#define KROQ_NVME_PAGE_BYTES        4096u
#define KROQ_ZIPF_BLOCK_ROWS        64u         /* KRZ1 row_tier_block_prefix block_size = 64 rows */

/* Valid rate bounds in 1/16 bpw units (n_sixteenths = 16 * K) */
#define KROQ_MIN_N16                24  /* 1.5000 bpw */
#define KROQ_STD_MAX_N16            80  /* 5.0000 bpw */
#define KROQ_EXT_MAX_N16            96  /* 6.0000 bpw (Zipf hot tiers) */

/* =========================================================================
 * Normative Codebook & Transcoding Constants (exact bit patterns)
 * ========================================================================= */
#define KROQ_MUL1_MULT              0x83DCD12Du
#define KROQ_BSUM_BIAS_BITS         0x6400u     /*  1024.0h */
#define KROQ_C_H_BITS               0x1EEEu     /*  0.00676727294921875h */
#define KROQ_D_H_BITS               0xC931u     /* -10.3828125h */

/* cubic_warp(beta=0.02) Horner binary16 coefficients */
#define KROQ_CUBIC_C0_BITS          0x3B95u     /*  0.94775390625h */
#define KROQ_CUBIC_C1_BITS          0x24D9u     /*  0.0189361572265625h */

/* Zero-SLM 0x3600 folded-bias FP16->INT8 coefficients (ULP = 2^-12) */
#define KROQ_C0_3600_BITS           0x1F6Cu     /*  7.2479248046875e-3h */
#define KROQ_C1_3600_BITS           0x08BFu     /*  1.4483928680419922e-4h */
#define KROQ_BIAS_3600_BITS         0x3600u     /*  0.375h = 1536 * 2^-12 */
#define KROQ_SCALE_3600_F32         0.031926673228f /* 4.0546875 / 127 */

/* Legacy half-step mask (p = 8 -> +0.5 bpw) */
#define KROQ_FRAC_HALF_MASK         0xAAAAu

/* FP32 magic bias for exact RNE A8 / k8v4 quantization */
#define KROQ_FP32_MAGIC_BIAS        12582912.0f /* 0x4B400000 = 1.5 * 2^23 */
#define KROQ_FP32_MAGIC_BIAS_U32    0x4B400000u

/* Orthonormal Hadamard scaling constants */
#define KROQ_INV_SQRT16             0.25f
#define KROQ_INV_SQRT128            0.08838834764831845f

/* LUT / codebook modes */
#define KROQ_LUT_CUBIC02            0
#define KROQ_LUT_3INST              1

/* Wire codebook_id (bits [1:0] of packed 1-byte descriptor in flags[23:16]) */
#define KROQ_CB_3INST_LEGACY        0u
#define KROQ_CB_TRELLIS_B16         1u
#define KROQ_CB_TRELLIS_B18         2u
#define KROQ_CB_PAIR_ALULIGHT       3u

/* Hadamard modes */
#define KROQ_HMODE_IDENTITY         0
#define KROQ_HMODE_H16              1
#define KROQ_HMODE_H128             2

/* KRQ1 linear header flag bits (canonical bits 0..11) */
#define KROQ_FLAG_USED_FP16_SQ      (1u << 0)  /* 0x0001: suh is IEEE FP16 uint16[K] */
#define KROQ_FLAG_HAS_S_ROW         (1u << 1)  /* 0x0002: explicit FP32 s_row[n_out] present */
#define KROQ_FLAG_HAS_DEAD_ROWS     (1u << 2)  /* 0x0004: dead-row skip mask present */
#define KROQ_FLAG_HAS_DEAD_ROW      KROQ_FLAG_HAS_DEAD_ROWS /* backwards-compat alias */
#define KROQ_FLAG_USE_H128_OUT      (1u << 3)  /* 0x0008: output Hadamard uses H_128 */
#define KROQ_FLAG_HAS_G_SCALE       (1u << 4)  /* 0x0010: global FP32 g_scale present */
#define KROQ_FLAG_MOE_4K_SLAB       (1u << 5)  /* 0x0020: 4 KiB NVMe O_DIRECT slab separation */
#define KROQ_FLAG_ZEROSLM_3600      (1u << 6)  /* 0x0040: zero-SLM 0x3600 INT8 decode verified */
#define KROQ_FLAG_LEVER_F_OPT       (1u << 7)  /* 0x0080: Lever F sign refinement applied */
#define KROQ_FLAG_A8_BIAS_CAL       (1u << 8)  /* 0x0100: A8 activation bias calibration applied */
#define KROQ_FLAG_MOE_ROUTER_MCKP   (1u << 9)  /* 0x0200: MoE router-weighted MCKP allocation */
#define KROQ_FLAG_SUH_IS_FP16       (1u << 10) /* 0x0400: suh is IEEE FP16 uint16[K] */
#define KROQ_FLAG_FRAC_BRESENHAM    (1u << 11) /* 0x0800: fractional Bresenham grid active */
#define KROQ_FLAG_SUH_FP16_MASK     (KROQ_FLAG_USED_FP16_SQ | KROQ_FLAG_SUH_IS_FP16)

/* KRZ1 Zipf-MCKP header flag bits (wire_ver = 1) */
#define KROQ_ZFLAG_BIT1_SUH          (1u << 0) /* 0x01: bit-1 packed suh (bit==1 => -1.0) */
#define KROQ_ZFLAG_TIED_EMBED_LMH    (1u << 1) /* 0x02: tied embed_tokens / lm_head */
#define KROQ_ZFLAG_ZEROSLM_3600      (1u << 2) /* 0x04: zero-SLM 0x3600 INT8 decode */
#define KROQ_ZFLAG_ROW_TIER_NIBBLE4  (1u << 3) /* 0x08: 4-bit nibble-packed row_tier */
#define KROQ_ZFLAG_HAS_ROW_OFFSET    (1u << 4) /* 0x10: per-row row_offset present */
#define KROQ_KRZ1_FLAG_REAL_TRELLIS  (1u << 5) /* 0x20: circular XeTrellis-v4 cubic_warp states */
#define KROQ_ZFLAG_REAL_TRELLIS      KROQ_KRZ1_FLAG_REAL_TRELLIS

/* Status codes */
#define KROQ_OK                     0
#define KROQ_ERR_NULL              (-1)
#define KROQ_ERR_MAGIC             (-2)
#define KROQ_ERR_WIRE_VER          (-3)
#define KROQ_ERR_STATE_BITS        (-4)
#define KROQ_ERR_BITRATE           (-5)
#define KROQ_ERR_DIMS              (-6)
#define KROQ_ERR_WORDS             (-7)
#define KROQ_ERR_FLAGS             (-8)

/* Parsed 12-word (48 B) KRQ1 (or legacy XEV4) linear header */
typedef struct {
    uint32_t magic;
    uint32_t wire_ver;
    uint32_t n_out;
    uint32_t k_in;
    uint32_t n_pad;
    uint32_t k_pad;
    uint32_t state_bits;
    uint32_t ka;
    uint32_t p_sixteenths;   /* Normalized [0..15] even when read from XEV4 v4 frac={0,1} */
    uint32_t n_sixteenths;   /* 16 * ka + p_sixteenths */
    uint32_t flags;
    uint32_t words_per_tile; /* == n_sixteenths */
    uint32_t n_tiles;
    uint8_t  codebook_id;
    uint8_t  is_legacy_compat;
} kroq_header_t;

/* Parsed 12-word (48 B) KRZ1 (or legacy XEZ4) Zipf-MCKP header */
typedef struct {
    uint32_t magic;
    uint32_t wire_ver;
    uint32_t vocab_rows;
    uint32_t k_in;
    uint32_t k_pad;
    uint32_t num_tiers;
    uint32_t state_bits;
    uint32_t z_flags;
    uint32_t tile_len;
    uint64_t total_payload_bytes;
    uint32_t total_tiles;
    uint8_t  is_legacy_compat;
} kroq_zipf_header_t;

/* =========================================================================
 * IEEE-754 Binary16 Software Arithmetic (0-ULP, Pure Integer)
 * ========================================================================= */
float    kroq_fp16_to_f32(uint16_t h);
uint16_t kroq_f32_to_fp16_rne(float f);
uint16_t kroq_fp16_mul_rne(uint16_t a, uint16_t b);
uint16_t kroq_fp16_fma_rne(uint16_t a, uint16_t b, uint16_t c);

/* =========================================================================
 * Codebook & Zero-SLM 0x3600 Transcoding
 * ========================================================================= */
uint32_t kroq_state_mask(int state_bits);
uint32_t kroq_bsum(uint32_t state, int state_bits);
uint16_t kroq_eval_3inst_f16bits(uint32_t state, int state_bits);
uint16_t kroq_eval_cubic02_f16bits(uint32_t state, int state_bits);
float    kroq_eval_cubic02_f32(uint32_t state, int state_bits);
float    kroq_eval_3inst_f32(uint32_t state, int state_bits);
uint16_t kroq_bsum_to_3600_f16bits(uint32_t bsum);
int8_t   kroq_eval_3600_i8(uint32_t state, int state_bits);

int kroq_build_lut_f16bits(int state_bits, int lut_mode, uint16_t *out_lut);
int kroq_build_lut_f32(int state_bits, int lut_mode, float *out_lut);
int kroq_build_lut_3600_i8(int state_bits, int8_t *out_lut);

/* =========================================================================
 * Bresenham 1/8 & 1/16 bpw Bit-Rate Grid & Circular Tile Codec
 * ========================================================================= */
int      kroq_validate_n16(int n16);
int      kroq_bresenham_dextra(int p, int j);
uint16_t kroq_bresenham_mask16(int p);
int      kroq_step_bits_n16(int n16, int t);
int      kroq_total_bits_n16(int n16);
int      kroq_total_words_n16(int n16);
int      kroq_end_bit_at_n16(int n16, int t);

uint32_t kroq_extract_state_at_n16(
    const uint16_t *pw,
    int n16,
    int state_bits,
    int t
);

int kroq_pack_tile_n16(
    const uint32_t *states_in,
    int n16,
    uint16_t *packed_out
);

int kroq_unpack_tile_n16(
    const uint16_t *packed_in,
    int state_bits,
    int n16,
    int lut_mode,
    uint32_t *states_out,
    uint16_t *recon_f16_out,
    float *recon_f32_out,
    int8_t *recon_i8_3600_out
);

int kroq_unpack_batch_n16(
    const uint16_t *packed_in,
    size_t n_tiles,
    int state_bits,
    int n16,
    int lut_mode,
    uint32_t *states_out,
    uint16_t *recon_f16_out,
    float *recon_f32_out,
    int8_t *recon_i8_3600_out
);


/* Half-step (0.5 bpw) convenience wrappers delegating to *_n16(16*ka + 8*frac) */
#define KROQ_FRAC_MASK KROQ_FRAC_HALF_MASK
int kroq_rung_params(int rung_x2, int *out_ka, int *out_frac);
int kroq_total_bits(int ka, int frac);
int kroq_total_words(int ka, int frac);
int kroq_end_bit_at(int ka, int frac, int t);
int kroq_unpack_tile(
    const uint16_t *packed_in, int state_bits, int ka, int frac, int lut_mode,
    uint32_t *states_out, uint16_t *recon_f16_out, float *recon_f32_out, int8_t *recon_i8_3600_out
);
int kroq_unpack_batch(
    const uint16_t *packed_in, size_t n_tiles, int state_bits, int ka, int frac, int lut_mode,
    uint32_t *states_out, uint16_t *recon_f16_out, float *recon_f32_out, int8_t *recon_i8_3600_out
);

/* =========================================================================
 * Wire Header Builders & Fail-Closed Parsers (KRQ1 / KRZ1 + XEV4 / XEZ4)
 * ========================================================================= */
int kroq_pack_wire_descriptor(uint8_t codebook_id, int n16, uint8_t *out_byte);
int kroq_unpack_wire_descriptor(uint8_t desc_byte, uint8_t *out_codebook_id, int *out_n16);

int kroq_build_header(
    uint32_t n_out,
    uint32_t k_in,
    uint32_t n_pad,
    uint32_t k_pad,
    uint32_t state_bits,
    int n16,
    uint32_t flags,
    uint8_t codebook_id,
    uint32_t out_raw[12]
);

int kroq_parse_header(
    const uint32_t raw[12],
    int allow_legacy_compat,
    kroq_header_t *out
);

int kroq_build_zipf_header(
    uint32_t vocab_rows,
    uint32_t k_in,
    uint32_t k_pad,
    uint32_t num_tiers,
    uint32_t state_bits,
    uint32_t z_flags,
    uint64_t total_payload_bytes,
    uint32_t total_tiles,
    uint32_t out_raw[12]
);

int kroq_parse_zipf_header(
    const uint32_t raw[12],
    int allow_legacy_compat,
    kroq_zipf_header_t *out
);

/* Return 1 when flags specify FP16 suh (USED_FP16_SQ | SUH_IS_FP16), else 0 (bit-1 packed). */
int kroq_flags_suh_is_fp16(uint32_t flags);

/* Number of 64-row prefix blocks for KRZ1 row_tier_block_prefix: ceil(vocab_rows / 64). */
uint32_t kroq_zipf_num_blocks(uint32_t vocab_rows);

/* Validate KRZ1 tier_offsets: uint32[num_tiers + 1] monotonic cumulative ROW offsets [0..vocab_rows]. */
int kroq_validate_zipf_tier_offsets(
    const uint32_t *tier_offsets,
    uint32_t num_tiers,
    uint32_t vocab_rows
);

/* =========================================================================
 * 4 KiB NVMe MoE Slab Helpers
 * ========================================================================= */
uint64_t kroq_moe_raw_payload_bytes(uint64_t n_tiles, int n16);
int      kroq_is_4k_aligned(uint64_t n_bytes);

/* =========================================================================
 * Orthonormal FWHT (H_16, H_128), suh/svh, 0x4B400000 A8, and Linear Matvec
 * ========================================================================= */
void kroq_fwht_inplace_f32(float *x, int n, float scale);
void kroq_fwht16_f32(float *x);
void kroq_fwht128_f32(float *x);
int  kroq_fwht_blocks_f32(float *x, size_t n, int block_dim);

void kroq_apply_suh_bit1_f32(float *x, const uint8_t *suh_bits, size_t k_len);
void kroq_apply_suh_fp16_f32(float *x, const uint16_t *suh_f16, size_t k_len);

void kroq_quantize_a8_row_f32(
    const float *x,
    size_t k_len,
    int8_t *out_a8,
    float *out_scale
);

uint8_t kroq_quantize_v4_scalar_f32(float scaled_v);

int kroq_decode_linear_matvec_f32(
    const uint16_t *packed_w,
    size_t n_pad,
    size_t k_pad,
    int state_bits,
    int n16,
    const float *x_in,
    float *work_x,
    const uint8_t *suh_bits,
    const uint16_t *suh_f16,
    int h_in_mode,
    int h_out_mode,
    const uint16_t *svh_f16,
    const float *s_row_f32,
    size_t n_out,
    float g_scale,
    int use_3600_i8,
    float *y_out
);

/* Header-driven linear matvec: dispatches FP16 vs bit-1 suh via
 * (hdr->flags & (KROQ_FLAG_USED_FP16_SQ | KROQ_FLAG_SUH_IS_FP16)),
 * honors KROQ_FLAG_USE_H128_OUT, KROQ_FLAG_HAS_S_ROW, and KROQ_FLAG_HAS_G_SCALE.
 */
int kroq_decode_linear_matvec_header_f32(
    const kroq_header_t *hdr,
    const uint16_t *stream_w,
    const float *x_in,
    float *work_x,
    const void *suh_data,
    int h_in_mode,
    const uint16_t *svh_f16,
    const float *s_row_f32,
    float g_scale,
    int use_3600_i8,
    float *y_out
);


/* Normative 16x16 tensor-core tile permutation (perm_a / perm_i).
 * For tile lane t in 0..31 (8 elements per lane):
 *   r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9
 *   c0 = t / 4,       c1 = c0 + 8
 *   perm_a[8*t + {0..7}] = {r0*16+c0, r1*16+c0, r2*16+c0, r3*16+c0,
 *                           r0*16+c1, r1*16+c1, r2*16+c1, r3*16+c1}
 * perm_i is the exact inverse permutation (perm_i[perm_a[x]] == x).
 */
void kroq_tensor_core_perm_256(uint8_t perm_a[KROQ_TILE_LEN], uint8_t perm_i[KROQ_TILE_LEN]);

/* 16x16 tensor-core tiled KRQ1 linear matvec:
 *   packed_w layout: [tiles_k, tiles_n, words_per_tile] where
 *   tiles_k = k_pad / 16, tiles_n = n_pad / 16, and each 256-element tile
 *   stores a [16(k), 16(n)] block permuted by perm_a.
 * Computes y = g_scale * s_row * (svh * H_out(W_q * H_in(suh * x))).
 */
int kroq_decode_linear_matvec_tc16_f32(
    const uint16_t *packed_w,
    size_t n_pad,
    size_t k_pad,
    int state_bits,
    int n16,
    const float *x_in,
    float *work_x,
    const uint8_t *suh_bits,
    const uint16_t *suh_f16,
    int h_in_mode,
    int h_out_mode,
    const uint16_t *svh_f16,
    const float *s_row_f32,
    size_t n_out,
    float g_scale,
    int use_3600_i8,
    float *y_out
);

int kroq_decode_linear_matvec_tc16_header_f32(
    const kroq_header_t *hdr,
    const uint16_t *stream_w,
    const float *x_in,
    float *work_x,
    const void *suh_data,
    int h_in_mode,
    const uint16_t *svh_f16,
    const float *s_row_f32,
    float g_scale,
    int use_3600_i8,
    float *y_out
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KROQ_REF_H */
