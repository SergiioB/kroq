/* SPDX-License-Identifier: Apache-2.0
 *
 * kroq_ref.c — Portable C11 reference implementation for KroQ v1.0
 */
#include "kroq_ref.h"

#include <math.h>
#include <string.h>

/* =========================================================================
 * Internal Pure-Integer IEEE-754 Binary16 Helpers (0-ULP, Zero HW FP16)
 * ========================================================================= */
static float kroq_u32_as_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint32_t kroq_f32_as_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static int kroq_msb64(uint64_t x) {
    int r = 0;
    if (x & 0xFFFFFFFF00000000ULL) { x >>= 32; r += 32; }
    if (x & 0x00000000FFFF0000ULL) { x >>= 16; r += 16; }
    if (x & 0x000000000000FF00ULL) { x >>= 8;  r += 8;  }
    if (x & 0x00000000000000F0ULL) { x >>= 4;  r += 4;  }
    if (x & 0x000000000000000CULL) { x >>= 2;  r += 2;  }
    if (x & 0x0000000000000002ULL) { r += 1; }
    return r;
}

float kroq_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t frac = (uint32_t)(h & 0x03FFu);
    uint32_t u;

    if (exp == 0u) {
        if (frac == 0u) {
            u = sign;
        } else {
            int e = -14;
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1;
                e--;
            }
            frac &= 0x03FFu;
            u = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (frac << 13);
        if (frac != 0u) {
            u |= 0x00400000u;
        }
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
    }
    return kroq_u32_as_f32(u);
}

uint16_t kroq_f32_to_fp16_rne(float f) {
    uint32_t u = kroq_f32_as_u32(f);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    int32_t exp   = (int32_t)((u >> 23) & 0xFFu);
    uint32_t frac = u & 0x007FFFFFu;

    if (exp == 255) {
        if (frac != 0u) {
            return (uint16_t)(sign | 0x7E00u);
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp == 0) {
        return sign;
    }

    int32_t h_exp = exp - 127 + 15;
    if (h_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (h_exp <= 0) {
        int shift = 1 - h_exp;
        if (shift > 11) {
            return sign;
        }
        uint32_t mant = frac | 0x00800000u;
        uint32_t total_shift = (uint32_t)(13 + shift);
        uint32_t q = mant >> total_shift;
        uint32_t rem = mant & ((1u << total_shift) - 1u);
        uint32_t half = 1u << (total_shift - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            q++;
        }
        return (uint16_t)(sign | q);
    }

    uint32_t q = frac >> 13;
    uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        q++;
        if (q == 0x0400u) {
            q = 0u;
            h_exp++;
            if (h_exp >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
        }
    }
    return (uint16_t)(sign | ((uint32_t)h_exp << 10) | q);
}

static uint16_t kroq_pack_fp16_rne(uint16_t sign, uint64_t mag, int exp2) {
    if (mag == 0ULL) {
        return sign;
    }
    int msb = kroq_msb64(mag);
    int unb_exp = exp2 + msb;

    if (unb_exp > 15) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (unb_exp < -25) {
        return sign;
    }

    int target_lsb_exp = (unb_exp >= -14) ? (unb_exp - 10) : -24;
    int sh = target_lsb_exp - exp2;

    uint64_t q;
    if (sh <= 0) {
        q = mag << (-sh);
    } else if (sh >= 64) {
        return sign;
    } else {
        uint64_t mask = (1ULL << sh) - 1ULL;
        uint64_t half = 1ULL << (sh - 1);
        uint64_t rem  = mag & mask;
        q = mag >> sh;
        if (rem > half || (rem == half && (q & 1ULL) != 0ULL)) {
            q++;
        }
    }

    if (unb_exp < -14) {
        return (uint16_t)(sign | (uint16_t)q);
    }
    if (q >= 0x0800ULL) {
        q >>= 1;
        unb_exp++;
        if (unb_exp > 15) {
            return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint16_t)(unb_exp + 15) << 10) | (uint16_t)(q & 0x03FFu));
}

uint16_t kroq_fp16_mul_rne(uint16_t a, uint16_t b) {
    uint16_t sa = a & 0x8000u, ea = (uint16_t)((a >> 10) & 0x1Fu), fa = a & 0x03FFu;
    uint16_t sb = b & 0x8000u, eb = (uint16_t)((b >> 10) & 0x1Fu), fb = b & 0x03FFu;
    uint16_t sign = sa ^ sb;

    int a_nan  = (ea == 31u && fa != 0u);
    int b_nan  = (eb == 31u && fb != 0u);
    int a_inf  = (ea == 31u && fa == 0u);
    int b_inf  = (eb == 31u && fb == 0u);
    int a_zero = (ea == 0u && fa == 0u);
    int b_zero = (eb == 0u && fb == 0u);

    if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) {
        return 0x7E00u;
    }
    if (a_inf || b_inf) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (a_zero || b_zero) {
        return sign;
    }

    uint64_t ma = (ea == 0u) ? (uint64_t)fa : (uint64_t)(fa | 0x0400u);
    uint64_t mb = (eb == 0u) ? (uint64_t)fb : (uint64_t)(fb | 0x0400u);
    int exp_a = (ea == 0u) ? -24 : ((int)ea - 25);
    int exp_b = (eb == 0u) ? -24 : ((int)eb - 25);
    return kroq_pack_fp16_rne(sign, ma * mb, exp_a + exp_b);
}

uint16_t kroq_fp16_fma_rne(uint16_t a, uint16_t b, uint16_t c) {
    uint16_t sa = a & 0x8000u, ea = (uint16_t)((a >> 10) & 0x1Fu), fa = a & 0x03FFu;
    uint16_t sb = b & 0x8000u, eb = (uint16_t)((b >> 10) & 0x1Fu), fb = b & 0x03FFu;
    uint16_t sc = c & 0x8000u, ec = (uint16_t)((c >> 10) & 0x1Fu), fc = c & 0x03FFu;
    uint16_t sp = sa ^ sb;

    int a_nan  = (ea == 31u && fa != 0u);
    int b_nan  = (eb == 31u && fb != 0u);
    int c_nan  = (ec == 31u && fc != 0u);
    int a_inf  = (ea == 31u && fa == 0u);
    int b_inf  = (eb == 31u && fb == 0u);
    int c_inf  = (ec == 31u && fc == 0u);
    int a_zero = (ea == 0u && fa == 0u);
    int b_zero = (eb == 0u && fb == 0u);
    int c_zero = (ec == 0u && fc == 0u);

    if (a_nan || b_nan || c_nan || (a_inf && b_zero) || (b_inf && a_zero)) {
        return 0x7E00u;
    }
    if (a_inf || b_inf) {
        if (c_inf && sc != sp) {
            return 0x7E00u;
        }
        return (uint16_t)(sp | 0x7C00u);
    }
    if (c_inf) {
        return (uint16_t)(sc | 0x7C00u);
    }

    int p_zero = (a_zero || b_zero);
    if (p_zero && c_zero) {
        return (sp == sc) ? sp : 0x0000u;
    }
    if (p_zero) {
        return c;
    }
    if (c_zero) {
        uint64_t ma0 = (ea == 0u) ? (uint64_t)fa : (uint64_t)(fa | 0x0400u);
        uint64_t mb0 = (eb == 0u) ? (uint64_t)fb : (uint64_t)(fb | 0x0400u);
        int exp_a0 = (ea == 0u) ? -24 : ((int)ea - 25);
        int exp_b0 = (eb == 0u) ? -24 : ((int)eb - 25);
        return kroq_pack_fp16_rne(sp, ma0 * mb0, exp_a0 + exp_b0);
    }

    uint64_t ma = (ea == 0u) ? (uint64_t)fa : (uint64_t)(fa | 0x0400u);
    uint64_t mb = (eb == 0u) ? (uint64_t)fb : (uint64_t)(fb | 0x0400u);
    uint64_t pm = ma * mb;
    int pe = ((ea == 0u) ? -24 : ((int)ea - 25)) + ((eb == 0u) ? -24 : ((int)eb - 25));

    uint64_t cm = (ec == 0u) ? (uint64_t)fc : (uint64_t)(fc | 0x0400u);
    int ce = (ec == 0u) ? -24 : ((int)ec - 25);

    int p_msb = kroq_msb64(pm);
    int c_msb = kroq_msb64(cm);
    int p_unb = pe + p_msb;
    int c_unb = ce + c_msb;

    uint64_t p_norm = pm << (61 - p_msb);
    uint64_t c_norm = cm << (61 - c_msb);

    uint16_t hi_s, lo_s;
    uint64_t hi_m, lo_m;
    int hi_unb, lo_unb;

    if (p_unb > c_unb || (p_unb == c_unb && p_norm >= c_norm)) {
        hi_s = sp; hi_m = p_norm; hi_unb = p_unb;
        lo_s = sc; lo_m = c_norm; lo_unb = c_unb;
    } else {
        hi_s = sc; hi_m = c_norm; hi_unb = c_unb;
        lo_s = sp; lo_m = p_norm; lo_unb = p_unb;
    }

    int diff = hi_unb - lo_unb;
    uint64_t lo_aligned;
    if (diff == 0) {
        lo_aligned = lo_m;
    } else if (diff < 64) {
        uint64_t sticky = ((lo_m & ((1ULL << diff) - 1ULL)) != 0ULL) ? 1ULL : 0ULL;
        lo_aligned = (lo_m >> diff) | sticky;
    } else {
        lo_aligned = 1ULL;
    }

    uint64_t mag;
    if (hi_s == lo_s) {
        mag = hi_m + lo_aligned;
    } else {
        mag = hi_m - lo_aligned;
        if (mag == 0ULL) {
            return 0x0000u;
        }
    }
    return kroq_pack_fp16_rne(hi_s, mag, hi_unb - 61);
}

/* =========================================================================
 * Codebook & Zero-SLM 0x3600 Transcoding
 * ========================================================================= */
uint32_t kroq_state_mask(int state_bits) {
    return (1u << state_bits) - 1u;
}

uint32_t kroq_bsum(uint32_t state, int state_bits) {
    uint32_t sm = state & kroq_state_mask(state_bits);
    uint32_t p  = sm * KROQ_MUL1_MULT;
    return (p & 0xFFu)
         + ((p >> 8) & 0xFFu)
         + ((p >> 16) & 0xFFu)
         + ((p >> 24) & 0xFFu);
}

uint16_t kroq_eval_3inst_f16bits(uint32_t state, int state_bits) {
    uint16_t b_bits = (uint16_t)(KROQ_BSUM_BIAS_BITS + kroq_bsum(state, state_bits));
    return kroq_fp16_fma_rne(b_bits, KROQ_C_H_BITS, KROQ_D_H_BITS);
}

uint16_t kroq_eval_cubic02_f16bits(uint32_t state, int state_bits) {
    uint16_t t     = kroq_eval_3inst_f16bits(state, state_bits);
    uint16_t t2    = kroq_fp16_mul_rne(t, t);
    uint16_t inner = kroq_fp16_fma_rne(KROQ_CUBIC_C1_BITS, t2, KROQ_CUBIC_C0_BITS);
    return kroq_fp16_mul_rne(t, inner);
}

float kroq_eval_cubic02_f32(uint32_t state, int state_bits) {
    return kroq_fp16_to_f32(kroq_eval_cubic02_f16bits(state, state_bits));
}

float kroq_eval_3inst_f32(uint32_t state, int state_bits) {
    return kroq_fp16_to_f32(kroq_eval_3inst_f16bits(state, state_bits));
}

uint16_t kroq_bsum_to_3600_f16bits(uint32_t bsum) {
    uint16_t b_bits = (uint16_t)(KROQ_BSUM_BIAS_BITS + bsum);
    uint16_t t      = kroq_fp16_fma_rne(b_bits, KROQ_C_H_BITS, KROQ_D_H_BITS);
    uint16_t t2     = kroq_fp16_mul_rne(t, t);
    uint16_t poly   = kroq_fp16_fma_rne(KROQ_C1_3600_BITS, t2, KROQ_C0_3600_BITS);
    return kroq_fp16_fma_rne(t, poly, KROQ_BIAS_3600_BITS);
}

int8_t kroq_eval_3600_i8(uint32_t state, int state_bits) {
    uint16_t yb = kroq_bsum_to_3600_f16bits(kroq_bsum(state, state_bits));
    return (int8_t)(uint8_t)(yb & 0x00FFu);
}

int kroq_build_lut_f16bits(int state_bits, int lut_mode, uint16_t *out_lut) {
    if (!out_lut) return KROQ_ERR_NULL;
    if (state_bits != 16 && state_bits != 18) return KROQ_ERR_STATE_BITS;
    if (lut_mode != KROQ_LUT_CUBIC02 && lut_mode != KROQ_LUT_3INST) return KROQ_ERR_BITRATE;
    uint32_t n = 1u << state_bits;
    for (uint32_t s = 0; s < n; s++) {
        out_lut[s] = (lut_mode == KROQ_LUT_CUBIC02)
            ? kroq_eval_cubic02_f16bits(s, state_bits)
            : kroq_eval_3inst_f16bits(s, state_bits);
    }
    return KROQ_OK;
}

int kroq_build_lut_f32(int state_bits, int lut_mode, float *out_lut) {
    if (!out_lut) return KROQ_ERR_NULL;
    if (state_bits != 16 && state_bits != 18) return KROQ_ERR_STATE_BITS;
    if (lut_mode != KROQ_LUT_CUBIC02 && lut_mode != KROQ_LUT_3INST) return KROQ_ERR_BITRATE;
    uint32_t n = 1u << state_bits;
    for (uint32_t s = 0; s < n; s++) {
        uint16_t h = (lut_mode == KROQ_LUT_CUBIC02)
            ? kroq_eval_cubic02_f16bits(s, state_bits)
            : kroq_eval_3inst_f16bits(s, state_bits);
        out_lut[s] = kroq_fp16_to_f32(h);
    }
    return KROQ_OK;
}

int kroq_build_lut_3600_i8(int state_bits, int8_t *out_lut) {
    if (!out_lut) return KROQ_ERR_NULL;
    if (state_bits != 16 && state_bits != 18) return KROQ_ERR_STATE_BITS;
    uint32_t n = 1u << state_bits;
    for (uint32_t s = 0; s < n; s++) {
        out_lut[s] = kroq_eval_3600_i8(s, state_bits);
    }
    return KROQ_OK;
}

/* =========================================================================
 * Bresenham 1/8 & 1/16 bpw Bit-Rate Grid & Circular Tile Codec
 * ========================================================================= */
int kroq_validate_n16(int n16) {
    if (n16 < KROQ_MIN_N16 || n16 > KROQ_EXT_MAX_N16) return KROQ_ERR_BITRATE;
    return KROQ_OK;
}

int kroq_bresenham_dextra(int p, int j) {
    return (((j + 1) * p) / 16) - ((j * p) / 16);
}

uint16_t kroq_bresenham_mask16(int p) {
    uint16_t m = 0u;
    int pp = p & 15;
    for (int j = 0; j < 16; j++) {
        if (kroq_bresenham_dextra(pp, j)) {
            m = (uint16_t)(m | (uint16_t)(1u << j));
        }
    }
    return m;
}

int kroq_step_bits_n16(int n16, int t) {
    int ka = n16 / 16;
    int p  = n16 % 16;
    return ka + kroq_bresenham_dextra(p, t & 15);
}

int kroq_total_bits_n16(int n16) {
    return 16 * n16;
}

int kroq_total_words_n16(int n16) {
    return n16;
}

int kroq_end_bit_at_n16(int n16, int t) {
    int ka = n16 / 16;
    int p  = n16 % 16;
    int prefix_full = t >> 4;
    int rem = t & 15;
    return (t + 1) * ka + prefix_full * p + (((rem + 1) * p) / 16);
}

uint32_t kroq_extract_state_at_n16(
    const uint16_t *pw,
    int n16,
    int state_bits,
    int t
) {
    int total_bits = kroq_total_bits_n16(n16);
    int end_bit = kroq_end_bit_at_n16(n16, t);
    int start_bit = end_bit - state_bits;
    if (start_bit < 0) start_bit += total_bits;

    uint32_t cur = 0u;
    for (int i = 0; i < state_bits; i++) {
        int bp = start_bit + i;
        if (bp >= total_bits) bp -= total_bits;
        int wi = bp >> 4;
        int bi = 15 - (bp & 15);
        cur = (cur << 1) | ((uint32_t)(pw[wi] >> bi) & 1u);
    }
    return cur & kroq_state_mask(state_bits);
}

int kroq_pack_tile_n16(
    const uint32_t *states_in,
    int n16,
    uint16_t *packed_out
) {
    if (!states_in || !packed_out) return KROQ_ERR_NULL;
    int rc = kroq_validate_n16(n16);
    if (rc != KROQ_OK) return rc;

    int total_words = kroq_total_words_n16(n16);
    for (int w = 0; w < total_words; w++) packed_out[w] = 0u;

    int bit_pos = 0;
    for (int t = 0; t < KROQ_TILE_LEN; t++) {
        int kt = kroq_step_bits_n16(n16, t);
        uint32_t u = states_in[t] & ((1u << kt) - 1u);
        for (int b = kt - 1; b >= 0; b--) {
            uint16_t bit = (uint16_t)((u >> b) & 1u);
            int wi = bit_pos >> 4;
            int bi = 15 - (bit_pos & 15);
            packed_out[wi] = (uint16_t)(packed_out[wi] | (uint16_t)(bit << bi));
            bit_pos++;
        }
    }
    return KROQ_OK;
}

int kroq_unpack_tile_n16(
    const uint16_t *packed_in,
    int state_bits,
    int n16,
    int lut_mode,
    uint32_t *states_out,
    uint16_t *recon_f16_out,
    float *recon_f32_out,
    int8_t *recon_i8_3600_out
) {
    if (!packed_in) return KROQ_ERR_NULL;
    if (state_bits != 16 && state_bits != 18) return KROQ_ERR_STATE_BITS;
    if (lut_mode != KROQ_LUT_CUBIC02 && lut_mode != KROQ_LUT_3INST) return KROQ_ERR_BITRATE;
    int rc = kroq_validate_n16(n16);
    if (rc != KROQ_OK) return rc;

    int total_bits = kroq_total_bits_n16(n16);
    uint32_t mask = kroq_state_mask(state_bits);

    uint32_t cur = 0u;
    for (int i = total_bits - state_bits; i < total_bits; i++) {
        int wi = i >> 4;
        int bi = 15 - (i & 15);
        cur = (cur << 1) | ((uint32_t)(packed_in[wi] >> bi) & 1u);
    }
    cur &= mask;

    int bit_pos = 0;
    for (int t = 0; t < KROQ_TILE_LEN; t++) {
        int kt = kroq_step_bits_n16(n16, t);
        uint32_t u = 0u;
        for (int b = 0; b < kt; b++) {
            int wi = bit_pos >> 4;
            int bi = 15 - (bit_pos & 15);
            u = (u << 1) | ((uint32_t)(packed_in[wi] >> bi) & 1u);
            bit_pos++;
        }
        cur = ((cur << kt) | u) & mask;
        if (states_out) states_out[t] = cur;
        if (recon_f16_out || recon_f32_out) {
            uint16_t h = (lut_mode == KROQ_LUT_CUBIC02)
                ? kroq_eval_cubic02_f16bits(cur, state_bits)
                : kroq_eval_3inst_f16bits(cur, state_bits);
            if (recon_f16_out) recon_f16_out[t] = h;
            if (recon_f32_out) recon_f32_out[t] = kroq_fp16_to_f32(h);
        }
        if (recon_i8_3600_out) {
            recon_i8_3600_out[t] = kroq_eval_3600_i8(cur, state_bits);
        }
    }
    return KROQ_OK;
}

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
) {
    if (!packed_in) return KROQ_ERR_NULL;
    int rc = kroq_validate_n16(n16);
    if (rc != KROQ_OK) return rc;
    size_t words = (size_t)kroq_total_words_n16(n16);
    for (size_t ti = 0; ti < n_tiles; ti++) {
        rc = kroq_unpack_tile_n16(
            packed_in + ti * words,
            state_bits, n16, lut_mode,
            states_out ? (states_out + ti * (size_t)KROQ_TILE_LEN) : NULL,
            recon_f16_out ? (recon_f16_out + ti * (size_t)KROQ_TILE_LEN) : NULL,
            recon_f32_out ? (recon_f32_out + ti * (size_t)KROQ_TILE_LEN) : NULL,
            recon_i8_3600_out ? (recon_i8_3600_out + ti * (size_t)KROQ_TILE_LEN) : NULL
        );
        if (rc != KROQ_OK) return rc;
    }
    return KROQ_OK;
}


int kroq_rung_params(int rung_x2, int *out_ka, int *out_frac) {
    if (!out_ka || !out_frac) return KROQ_ERR_NULL;
    if (rung_x2 < 4 || rung_x2 > 10) return KROQ_ERR_BITRATE;
    *out_ka = rung_x2 / 2;
    *out_frac = rung_x2 & 1;
    return KROQ_OK;
}

int kroq_total_bits(int ka, int frac) {
    return kroq_total_bits_n16(ka * 16 + (frac ? 8 : 0));
}

int kroq_total_words(int ka, int frac) {
    return kroq_total_words_n16(ka * 16 + (frac ? 8 : 0));
}

int kroq_end_bit_at(int ka, int frac, int t) {
    return kroq_end_bit_at_n16(ka * 16 + (frac ? 8 : 0), t);
}

int kroq_unpack_tile(
    const uint16_t *packed_in, int state_bits, int ka, int frac, int lut_mode,
    uint32_t *states_out, uint16_t *recon_f16_out, float *recon_f32_out, int8_t *recon_i8_3600_out
) {
    return kroq_unpack_tile_n16(packed_in, state_bits, ka * 16 + (frac ? 8 : 0), lut_mode,
                                states_out, recon_f16_out, recon_f32_out, recon_i8_3600_out);
}

int kroq_unpack_batch(
    const uint16_t *packed_in, size_t n_tiles, int state_bits, int ka, int frac, int lut_mode,
    uint32_t *states_out, uint16_t *recon_f16_out, float *recon_f32_out, int8_t *recon_i8_3600_out
) {
    return kroq_unpack_batch_n16(packed_in, n_tiles, state_bits, ka * 16 + (frac ? 8 : 0), lut_mode,
                                 states_out, recon_f16_out, recon_f32_out, recon_i8_3600_out);
}

/* =========================================================================
 * Wire Header Builders & Fail-Closed Parsers
 * ========================================================================= */
int kroq_pack_wire_descriptor(uint8_t codebook_id, int n16, uint8_t *out_byte) {
    if (!out_byte) return KROQ_ERR_NULL;
    if (codebook_id > 3u) return KROQ_ERR_FLAGS;
    if (n16 < 24 || n16 > 87) return KROQ_ERR_BITRATE;
    *out_byte = (uint8_t)((codebook_id & 0x03u) | ((uint8_t)(n16 - 24) << 2));
    return KROQ_OK;
}

int kroq_unpack_wire_descriptor(uint8_t desc_byte, uint8_t *out_codebook_id, int *out_n16) {
    if (!out_codebook_id || !out_n16) return KROQ_ERR_NULL;
    *out_codebook_id = (uint8_t)(desc_byte & 0x03u);
    *out_n16 = 24 + (int)(desc_byte >> 2);
    return KROQ_OK;
}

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
) {
    if (!out_raw) return KROQ_ERR_NULL;
    if (state_bits != 16u && state_bits != 18u) return KROQ_ERR_STATE_BITS;
    if (kroq_validate_n16(n16) != KROQ_OK) return KROQ_ERR_BITRATE;
    if (n_out == 0u || k_in == 0u || n_pad < n_out || k_pad < k_in) return KROQ_ERR_DIMS;
    if ((k_pad % (uint32_t)KROQ_TILE_LEN) != 0u) return KROQ_ERR_DIMS;
    if (codebook_id > 3u) return KROQ_ERR_FLAGS;

    uint64_t n_tiles64 = ((uint64_t)n_pad * (uint64_t)k_pad) / (uint64_t)KROQ_TILE_LEN;
    if (n_tiles64 > 0xFFFFFFFFULL) return KROQ_ERR_DIMS;

    uint8_t desc = 0xFFu;
    if (n16 >= 24 && n16 <= 87) {
        int rc = kroq_pack_wire_descriptor(codebook_id, n16, &desc);
        if (rc != KROQ_OK) return rc;
    }

    uint32_t merged_flags = (flags & 0xFFFFu) | ((uint32_t)desc << 16);
    out_raw[0]  = KROQ_MAGIC_KRQ1;
    out_raw[1]  = KROQ_WIRE_VER;
    out_raw[2]  = n_out;
    out_raw[3]  = k_in;
    out_raw[4]  = n_pad;
    out_raw[5]  = k_pad;
    out_raw[6]  = state_bits;
    out_raw[7]  = (uint32_t)(n16 / 16);
    out_raw[8]  = (uint32_t)(n16 % 16);
    out_raw[9]  = merged_flags;
    out_raw[10] = (uint32_t)n16;
    out_raw[11] = (uint32_t)n_tiles64;
    return KROQ_OK;
}

int kroq_parse_header(
    const uint32_t raw[12],
    int allow_legacy_compat,
    kroq_header_t *out
) {
    if (!raw || !out) return KROQ_ERR_NULL;

    uint32_t magic = raw[0];
    uint32_t wire_ver = raw[1];
    uint8_t is_compat = 0u;
    int p_sixteenths = 0;
    uint8_t cb_id = KROQ_CB_TRELLIS_B16;

    if (magic == KROQ_FORBIDDEN_MAGIC_4VEX) return KROQ_ERR_MAGIC;

    if (magic == KROQ_MAGIC_KRQ1) {
        if (wire_ver != KROQ_WIRE_VER) return KROQ_ERR_WIRE_VER;
        if (raw[8] > 15u) return KROQ_ERR_BITRATE;
        if ((raw[9] >> 24) != 0u) return KROQ_ERR_FLAGS;
        p_sixteenths = (int)raw[8];
    } else if (allow_legacy_compat && magic == KROQ_COMPAT_MAGIC_XEV4) {
        is_compat = 1u;
        if (wire_ver == KROQ_COMPAT_WIRE_VER_V4) {
            if (raw[8] > 1u) return KROQ_ERR_BITRATE;
            p_sixteenths = (int)raw[8] * 8;
        } else if (wire_ver == KROQ_COMPAT_WIRE_VER_V4P1) {
            if (raw[8] > 15u) return KROQ_ERR_BITRATE;
            p_sixteenths = (int)raw[8];
        } else {
            return KROQ_ERR_WIRE_VER;
        }
    } else {
        return KROQ_ERR_MAGIC;
    }

    if (raw[6] != 16u && raw[6] != 18u) return KROQ_ERR_STATE_BITS;
    if (raw[7] < 1u || raw[7] > 6u) return KROQ_ERR_BITRATE;
    int n16 = (int)raw[7] * 16 + p_sixteenths;
    if (kroq_validate_n16(n16) != KROQ_OK) return KROQ_ERR_BITRATE;

    if (raw[2] == 0u || raw[3] == 0u || raw[4] < raw[2] || raw[5] < raw[3]) return KROQ_ERR_DIMS;
    if ((raw[5] % (uint32_t)KROQ_TILE_LEN) != 0u) return KROQ_ERR_DIMS;
    if (raw[10] != (uint32_t)n16) return KROQ_ERR_WORDS;

    uint64_t expect_tiles = ((uint64_t)raw[4] * (uint64_t)raw[5]) / (uint64_t)KROQ_TILE_LEN;
    if ((uint64_t)raw[11] != expect_tiles) return KROQ_ERR_DIMS;

    if (magic == KROQ_MAGIC_KRQ1 || wire_ver == KROQ_COMPAT_WIRE_VER_V4P1) {
        uint8_t desc = (uint8_t)((raw[9] >> 16) & 0xFFu);
        if (n16 >= 24 && n16 <= 87) {
            int n16_u = 0;
            kroq_unpack_wire_descriptor(desc, &cb_id, &n16_u);
            if (n16_u != n16) return KROQ_ERR_FLAGS;
        } else {
            if (desc != 0xFFu) return KROQ_ERR_FLAGS;
            cb_id = (raw[6] == 18u) ? KROQ_CB_TRELLIS_B18 : KROQ_CB_TRELLIS_B16;
        }
    } else {
        cb_id = (raw[6] == 18u) ? KROQ_CB_TRELLIS_B18 : KROQ_CB_TRELLIS_B16;
    }

    out->magic            = magic;
    out->wire_ver         = wire_ver;
    out->n_out            = raw[2];
    out->k_in             = raw[3];
    out->n_pad            = raw[4];
    out->k_pad            = raw[5];
    out->state_bits       = raw[6];
    out->ka               = raw[7];
    out->p_sixteenths     = (uint32_t)p_sixteenths;
    out->n_sixteenths     = (uint32_t)n16;
    out->flags            = raw[9];
    out->words_per_tile   = raw[10];
    out->n_tiles          = raw[11];
    out->codebook_id      = cb_id;
    out->is_legacy_compat = is_compat;
    return KROQ_OK;
}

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
) {
    if (!out_raw) return KROQ_ERR_NULL;
    if (vocab_rows == 0u || k_in == 0u || k_pad < k_in) return KROQ_ERR_DIMS;
    if ((k_pad % (uint32_t)KROQ_TILE_LEN) != 0u) return KROQ_ERR_DIMS;
    if (num_tiers == 0u || num_tiers > 64u) return KROQ_ERR_DIMS;
    if (((z_flags & KROQ_ZFLAG_ROW_TIER_NIBBLE4) != 0u) && num_tiers > 16u) return KROQ_ERR_FLAGS;
    if (state_bits != 16u && state_bits != 18u) return KROQ_ERR_STATE_BITS;

    uint64_t expect_tiles = ((uint64_t)vocab_rows * (uint64_t)k_pad) / (uint64_t)KROQ_TILE_LEN;
    if ((uint64_t)total_tiles != expect_tiles) return KROQ_ERR_DIMS;

    out_raw[0]  = KROQ_MAGIC_KRZ1;
    out_raw[1]  = KROQ_WIRE_VER;
    out_raw[2]  = vocab_rows;
    out_raw[3]  = k_in;
    out_raw[4]  = k_pad;
    out_raw[5]  = num_tiers;
    out_raw[6]  = state_bits;
    out_raw[7]  = z_flags;
    out_raw[8]  = (uint32_t)KROQ_TILE_LEN;
    out_raw[9]  = (uint32_t)(total_payload_bytes & 0xFFFFFFFFULL);
    out_raw[10] = total_tiles;
    out_raw[11] = (uint32_t)(total_payload_bytes >> 32);
    return KROQ_OK;
}

int kroq_parse_zipf_header(
    const uint32_t raw[12],
    int allow_legacy_compat,
    kroq_zipf_header_t *out
) {
    if (!raw || !out) return KROQ_ERR_NULL;

    uint32_t magic = raw[0];
    uint32_t wire_ver = raw[1];
    uint8_t is_compat = 0u;

    if (magic == KROQ_FORBIDDEN_MAGIC_4VEX) return KROQ_ERR_MAGIC;

    if (magic == KROQ_MAGIC_KRZ1) {
        if (wire_ver != KROQ_WIRE_VER) return KROQ_ERR_WIRE_VER;
    } else if (allow_legacy_compat && magic == KROQ_COMPAT_MAGIC_XEZ4) {
        is_compat = 1u;
        if (wire_ver != KROQ_COMPAT_WIRE_VER_V4P1) return KROQ_ERR_WIRE_VER;
    } else {
        return KROQ_ERR_MAGIC;
    }

    if (raw[2] == 0u || raw[3] == 0u || raw[4] < raw[3]) return KROQ_ERR_DIMS;
    if ((raw[4] % (uint32_t)KROQ_TILE_LEN) != 0u) return KROQ_ERR_DIMS;
    if (raw[5] == 0u || raw[5] > 64u) return KROQ_ERR_DIMS;
    if (((raw[7] & KROQ_ZFLAG_ROW_TIER_NIBBLE4) != 0u) && raw[5] > 16u) return KROQ_ERR_FLAGS;
    if (raw[6] != 16u && raw[6] != 18u) return KROQ_ERR_STATE_BITS;
    if (raw[8] != (uint32_t)KROQ_TILE_LEN) return KROQ_ERR_DIMS;

    uint64_t expect_tiles = ((uint64_t)raw[2] * (uint64_t)raw[4]) / (uint64_t)KROQ_TILE_LEN;
    if ((uint64_t)raw[10] != expect_tiles) return KROQ_ERR_DIMS;

    out->magic               = magic;
    out->wire_ver            = wire_ver;
    out->vocab_rows          = raw[2];
    out->k_in                = raw[3];
    out->k_pad               = raw[4];
    out->num_tiers           = raw[5];
    out->state_bits          = raw[6];
    out->z_flags             = raw[7];
    out->tile_len            = raw[8];
    out->total_payload_bytes = (uint64_t)raw[9] | ((uint64_t)raw[11] << 32);
    out->total_tiles         = raw[10];
    out->is_legacy_compat    = is_compat;
    return KROQ_OK;
}

int kroq_flags_suh_is_fp16(uint32_t flags) {
    return ((flags & (KROQ_FLAG_USED_FP16_SQ | KROQ_FLAG_SUH_IS_FP16)) != 0u) ? 1 : 0;
}

uint32_t kroq_zipf_num_blocks(uint32_t vocab_rows) {
    if (vocab_rows == 0u) return 0u;
    return (vocab_rows + KROQ_ZIPF_BLOCK_ROWS - 1u) / KROQ_ZIPF_BLOCK_ROWS;
}

int kroq_validate_zipf_tier_offsets(
    const uint32_t *tier_offsets,
    uint32_t num_tiers,
    uint32_t vocab_rows
) {
    if (!tier_offsets) return KROQ_ERR_NULL;
    if (num_tiers == 0u || num_tiers > 64u || vocab_rows == 0u) return KROQ_ERR_DIMS;
    if (tier_offsets[0] != 0u) return KROQ_ERR_DIMS;
    for (uint32_t t = 0u; t < num_tiers; t++) {
        if (tier_offsets[t + 1u] < tier_offsets[t]) return KROQ_ERR_DIMS;
    }
    if (tier_offsets[num_tiers] != vocab_rows) return KROQ_ERR_DIMS;
    return KROQ_OK;
}

/* =========================================================================
 * 4 KiB NVMe MoE Slab Helpers
 * ========================================================================= */
uint64_t kroq_moe_raw_payload_bytes(uint64_t n_tiles, int n16) {
    if (kroq_validate_n16(n16) != KROQ_OK) return 0ULL;
    return n_tiles * 2ULL * (uint64_t)n16;
}

int kroq_is_4k_aligned(uint64_t n_bytes) {
    return (n_bytes % (uint64_t)KROQ_NVME_PAGE_BYTES) == 0ULL ? 1 : 0;
}

/* =========================================================================
 * Orthonormal FWHT (H_16, H_128), suh/svh, 0x4B400000 A8, and Linear Matvec
 * ========================================================================= */
void kroq_fwht_inplace_f32(float *x, int n, float scale) {
    for (int len = 1; len < n; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = 0; j < len; j++) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        x[i] *= scale;
    }
}

void kroq_fwht16_f32(float *x) {
    kroq_fwht_inplace_f32(x, KROQ_HAD_16, KROQ_INV_SQRT16);
}

void kroq_fwht128_f32(float *x) {
    kroq_fwht_inplace_f32(x, KROQ_HAD_128, KROQ_INV_SQRT128);
}

int kroq_fwht_blocks_f32(float *x, size_t n, int block_dim) {
    if (!x) return KROQ_ERR_NULL;
    if (block_dim == 1) return KROQ_OK;
    if (block_dim != 16 && block_dim != 128) return KROQ_ERR_DIMS;
    if ((n % (size_t)block_dim) != 0u) return KROQ_ERR_DIMS;
    float scale = (block_dim == 16) ? KROQ_INV_SQRT16 : KROQ_INV_SQRT128;
    for (size_t off = 0; off < n; off += (size_t)block_dim) {
        kroq_fwht_inplace_f32(x + off, block_dim, scale);
    }
    return KROQ_OK;
}

void kroq_apply_suh_bit1_f32(float *x, const uint8_t *suh_bits, size_t k_len) {
    for (size_t k = 0; k < k_len; k++) {
        uint32_t b = ((uint32_t)suh_bits[k >> 3] >> (k & 7u)) & 1u;
        x[k] = b ? -x[k] : x[k];
    }
}

void kroq_apply_suh_fp16_f32(float *x, const uint16_t *suh_f16, size_t k_len) {
    for (size_t k = 0; k < k_len; k++) {
        x[k] *= kroq_fp16_to_f32(suh_f16[k]);
    }
}

void kroq_quantize_a8_row_f32(
    const float *x,
    size_t k_len,
    int8_t *out_a8,
    float *out_scale
) {
    float amax = 0.0f;
    for (size_t k = 0; k < k_len; k++) {
        float ax = fabsf(x[k]);
        if (ax > amax) amax = ax;
    }
    float sc = amax / 127.0f;
    if (sc < 1e-8f) sc = 1e-8f;
    float inv_sc = 1.0f / sc;
    for (size_t k = 0; k < k_len; k++) {
        float scaled = x[k] * inv_sc;
        if (scaled > 127.0f) scaled = 127.0f;
        if (scaled < -127.0f) scaled = -127.0f;
        float biased = scaled + KROQ_FP32_MAGIC_BIAS;
        uint32_t bits = kroq_f32_as_u32(biased);
        int32_t s = (int32_t)bits - (int32_t)KROQ_FP32_MAGIC_BIAS_U32;
        if (s > 127) s = 127;
        if (s < -127) s = -127;
        out_a8[k] = (int8_t)s;
    }
    if (out_scale) *out_scale = sc;
}

uint8_t kroq_quantize_v4_scalar_f32(float scaled_v) {
    if (scaled_v > 7.0f) scaled_v = 7.0f;
    if (scaled_v < -8.0f) scaled_v = -8.0f;
    float biased = scaled_v + KROQ_FP32_MAGIC_BIAS;
    uint32_t bits = kroq_f32_as_u32(biased);
    return (uint8_t)(bits & 0x0Fu);
}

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
) {
    if (!packed_w || !x_in || !work_x || !y_out) return KROQ_ERR_NULL;
    if ((k_pad % (size_t)KROQ_TILE_LEN) != 0u) return KROQ_ERR_DIMS;
    if (state_bits != 16 && state_bits != 18) return KROQ_ERR_STATE_BITS;
    int rc = kroq_validate_n16(n16);
    if (rc != KROQ_OK) return rc;

    for (size_t k = 0; k < k_pad; k++) work_x[k] = x_in[k];
    if (suh_bits) {
        kroq_apply_suh_bit1_f32(work_x, suh_bits, k_pad);
    } else if (suh_f16) {
        kroq_apply_suh_fp16_f32(work_x, suh_f16, k_pad);
    }

    int in_blk = (h_in_mode == KROQ_HMODE_H128) ? 128 : ((h_in_mode == KROQ_HMODE_H16) ? 16 : 1);
    rc = kroq_fwht_blocks_f32(work_x, k_pad, in_blk);
    if (rc != KROQ_OK) return rc;

    size_t tiles_per_row = k_pad / (size_t)KROQ_TILE_LEN;
    size_t words = (size_t)kroq_total_words_n16(n16);
    float tile_f32[KROQ_TILE_LEN];
    int8_t tile_i8[KROQ_TILE_LEN];

    for (size_t n = 0; n < n_pad; n++) {
        float acc = 0.0f;
        const uint16_t *row_pw = packed_w + n * tiles_per_row * words;
        for (size_t ti = 0; ti < tiles_per_row; ti++) {
            const float *xp = work_x + ti * (size_t)KROQ_TILE_LEN;
            if (use_3600_i8) {
                rc = kroq_unpack_tile_n16(row_pw + ti * words, state_bits, n16,
                                          KROQ_LUT_CUBIC02, NULL, NULL, NULL, tile_i8);
                if (rc != KROQ_OK) return rc;
                float t_acc = 0.0f;
                for (int t = 0; t < KROQ_TILE_LEN; t++) {
                    t_acc += (float)tile_i8[t] * xp[t];
                }
                acc += t_acc * KROQ_SCALE_3600_F32;
            } else {
                rc = kroq_unpack_tile_n16(row_pw + ti * words, state_bits, n16,
                                          KROQ_LUT_CUBIC02, NULL, NULL, tile_f32, NULL);
                if (rc != KROQ_OK) return rc;
                for (int t = 0; t < KROQ_TILE_LEN; t++) {
                    acc += tile_f32[t] * xp[t];
                }
            }
        }
        y_out[n] = acc;
    }

    int out_blk = (h_out_mode == KROQ_HMODE_H128) ? 128 : ((h_out_mode == KROQ_HMODE_H16) ? 16 : 1);
    rc = kroq_fwht_blocks_f32(y_out, n_pad, out_blk);
    if (rc != KROQ_OK) return rc;

    for (size_t n = 0; n < n_pad; n++) {
        float y = y_out[n];
        if (svh_f16) y *= kroq_fp16_to_f32(svh_f16[n]);
        if (s_row_f32 && n < n_out) y *= s_row_f32[n];
        y_out[n] = y * g_scale;
    }
    return KROQ_OK;
}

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
) {
    if (!hdr || !stream_w || !x_in || !work_x || !y_out) return KROQ_ERR_NULL;
    const int suh_fp16 = kroq_flags_suh_is_fp16(hdr->flags);
    const uint8_t  *suh_bits = (!suh_fp16 && suh_data) ? (const uint8_t *)suh_data : NULL;
    const uint16_t *suh_f16  = (suh_fp16  && suh_data) ? (const uint16_t *)suh_data : NULL;
    const int h_out_mode = ((hdr->flags & KROQ_FLAG_USE_H128_OUT) != 0u)
        ? KROQ_HMODE_H128
        : (((hdr->n_pad % (uint32_t)KROQ_HAD_16) == 0u) ? KROQ_HMODE_H16 : KROQ_HMODE_IDENTITY);
    const float *eff_s_row = ((hdr->flags & KROQ_FLAG_HAS_S_ROW) != 0u) ? s_row_f32 : NULL;
    const float  eff_g     = ((hdr->flags & KROQ_FLAG_HAS_G_SCALE) != 0u) ? g_scale : 1.0f;

    return kroq_decode_linear_matvec_f32(
        stream_w,
        (size_t)hdr->n_pad,
        (size_t)hdr->k_pad,
        (int)hdr->state_bits,
        (int)hdr->n_sixteenths,
        x_in,
        work_x,
        suh_bits,
        suh_f16,
        h_in_mode,
        h_out_mode,
        svh_f16,
        eff_s_row,
        (size_t)hdr->n_out,
        eff_g,
        use_3600_i8,
        y_out
    );
}

void kroq_tensor_core_perm_256(uint8_t perm_a[KROQ_TILE_LEN], uint8_t perm_i[KROQ_TILE_LEN]) {
    uint8_t local_a[KROQ_TILE_LEN];
    for (int t = 0; t < 32; t++) {
        int r0 = (t & 3) * 2;
        int r1 = r0 + 1;
        int r2 = r0 + 8;
        int r3 = r0 + 9;
        int c0 = t >> 2;
        int c1 = c0 + 8;
        local_a[t * 8 + 0] = (uint8_t)(r0 * 16 + c0);
        local_a[t * 8 + 1] = (uint8_t)(r1 * 16 + c0);
        local_a[t * 8 + 2] = (uint8_t)(r2 * 16 + c0);
        local_a[t * 8 + 3] = (uint8_t)(r3 * 16 + c0);
        local_a[t * 8 + 4] = (uint8_t)(r0 * 16 + c1);
        local_a[t * 8 + 5] = (uint8_t)(r1 * 16 + c1);
        local_a[t * 8 + 6] = (uint8_t)(r2 * 16 + c1);
        local_a[t * 8 + 7] = (uint8_t)(r3 * 16 + c1);
    }
    if (perm_a) {
        for (int i = 0; i < KROQ_TILE_LEN; i++) perm_a[i] = local_a[i];
    }
    if (perm_i) {
        for (int i = 0; i < KROQ_TILE_LEN; i++) perm_i[local_a[i]] = (uint8_t)i;
    }
}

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
) {
    if (!packed_w || !x_in || !work_x || !y_out) return KROQ_ERR_NULL;
    if ((n_pad % 16u) != 0u || (k_pad % 16u) != 0u) return KROQ_ERR_DIMS;
    if (state_bits != 16 && state_bits != 18) return KROQ_ERR_STATE_BITS;
    int rc = kroq_validate_n16(n16);
    if (rc != KROQ_OK) return rc;

    for (size_t k = 0; k < k_pad; k++) work_x[k] = x_in[k];
    if (suh_bits) {
        kroq_apply_suh_bit1_f32(work_x, suh_bits, k_pad);
    } else if (suh_f16) {
        kroq_apply_suh_fp16_f32(work_x, suh_f16, k_pad);
    }

    int in_blk = (h_in_mode == KROQ_HMODE_H128) ? 128 : ((h_in_mode == KROQ_HMODE_H16) ? 16 : 1);
    rc = kroq_fwht_blocks_f32(work_x, k_pad, in_blk);
    if (rc != KROQ_OK) return rc;

    uint8_t perm_a[KROQ_TILE_LEN];
    kroq_tensor_core_perm_256(perm_a, NULL);

    for (size_t n = 0; n < n_pad; n++) y_out[n] = 0.0f;

    const size_t tiles_k = k_pad / 16u;
    const size_t tiles_n = n_pad / 16u;
    const size_t words = (size_t)kroq_total_words_n16(n16);
    float tile_f32[KROQ_TILE_LEN];
    int8_t tile_i8[KROQ_TILE_LEN];

    for (size_t tk = 0; tk < tiles_k; tk++) {
        const float *xk = work_x + tk * 16u;
        for (size_t tn = 0; tn < tiles_n; tn++) {
            const uint16_t *tp = packed_w + (tk * tiles_n + tn) * words;
            float *yn = y_out + tn * 16u;
            if (use_3600_i8) {
                rc = kroq_unpack_tile_n16(tp, state_bits, n16, KROQ_LUT_CUBIC02,
                                          NULL, NULL, NULL, tile_i8);
                if (rc != KROQ_OK) return rc;
                for (int p = 0; p < KROQ_TILE_LEN; p++) {
                    int pos = (int)perm_a[p];
                    int r = pos >> 4;
                    int c = pos & 15;
                    yn[c] += ((float)tile_i8[p] * KROQ_SCALE_3600_F32) * xk[r];
                }
            } else {
                rc = kroq_unpack_tile_n16(tp, state_bits, n16, KROQ_LUT_CUBIC02,
                                          NULL, NULL, tile_f32, NULL);
                if (rc != KROQ_OK) return rc;
                for (int p = 0; p < KROQ_TILE_LEN; p++) {
                    int pos = (int)perm_a[p];
                    int r = pos >> 4;
                    int c = pos & 15;
                    yn[c] += tile_f32[p] * xk[r];
                }
            }
        }
    }

    int out_blk = (h_out_mode == KROQ_HMODE_H128) ? 128 : ((h_out_mode == KROQ_HMODE_H16) ? 16 : 1);
    rc = kroq_fwht_blocks_f32(y_out, n_pad, out_blk);
    if (rc != KROQ_OK) return rc;

    for (size_t n = 0; n < n_pad; n++) {
        float y = y_out[n];
        if (svh_f16) y *= kroq_fp16_to_f32(svh_f16[n]);
        if (s_row_f32 && n < n_out) y *= s_row_f32[n];
        y_out[n] = y * g_scale;
    }
    return KROQ_OK;
}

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
) {
    if (!hdr || !stream_w || !x_in || !work_x || !y_out) return KROQ_ERR_NULL;
    const int suh_fp16 = kroq_flags_suh_is_fp16(hdr->flags);
    const uint8_t  *suh_bits = (!suh_fp16 && suh_data) ? (const uint8_t *)suh_data : NULL;
    const uint16_t *suh_f16  = (suh_fp16  && suh_data) ? (const uint16_t *)suh_data : NULL;
    const int h_out_mode = ((hdr->flags & KROQ_FLAG_USE_H128_OUT) != 0u)
        ? KROQ_HMODE_H128
        : (((hdr->n_pad % (uint32_t)KROQ_HAD_16) == 0u) ? KROQ_HMODE_H16 : KROQ_HMODE_IDENTITY);
    const float *eff_s_row = ((hdr->flags & KROQ_FLAG_HAS_S_ROW) != 0u) ? s_row_f32 : NULL;
    const float  eff_g     = ((hdr->flags & KROQ_FLAG_HAS_G_SCALE) != 0u) ? g_scale : 1.0f;

    return kroq_decode_linear_matvec_tc16_f32(
        stream_w,
        (size_t)hdr->n_pad,
        (size_t)hdr->k_pad,
        (int)hdr->state_bits,
        (int)hdr->n_sixteenths,
        x_in,
        work_x,
        suh_bits,
        suh_f16,
        h_in_mode,
        h_out_mode,
        svh_f16,
        eff_s_row,
        (size_t)hdr->n_out,
        eff_g,
        use_3600_i8,
        y_out
    );
}
