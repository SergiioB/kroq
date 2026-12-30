/* SPDX-License-Identifier: Apache-2.0
 *
 * test_kroq_ref.c — Comprehensive C11 conformance test suite for KroQ v1.0
 *
 * Compile:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic \
 *       -fsanitize=address,undefined -Icsrc csrc/kroq_ref.c csrc/test_kroq_ref.c -lm -o test_kroq_ref
 */
#include "kroq_ref.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Minimal self-contained SHA-256 for golden vector digest verification */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  data[64];
    size_t   datalen;
} sha256_ctx_t;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)data[i*4] << 24) | ((uint32_t)data[i*4+1] << 16)
             | ((uint32_t)data[i*4+2] << 8) | (uint32_t)data[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(m[i-15], 7) ^ rotr32(m[i-15], 18) ^ (m[i-15] >> 3);
        uint32_t s1 = rotr32(m[i-2], 17) ^ rotr32(m[i-2], 19) ^ (m[i-2] >> 10);
        m[i] = m[i-16] + s0 + m[i-7] + s1;
    }
    uint32_t a=ctx->state[0], b=ctx->state[1], c=ctx->state[2], d=ctx->state[3];
    uint32_t e=ctx->state[4], f=ctx->state[5], g=ctx->state[6], h=ctx->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0]+=a; ctx->state[1]+=b; ctx->state[2]+=c; ctx->state[3]+=d;
    ctx->state[4]+=e; ctx->state[5]+=f; ctx->state[6]+=g; ctx->state[7]+=h;
}

static void sha256_hex(const void *buf, size_t len, char out_hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    sha256_ctx_t ctx;
    ctx.datalen = 0; ctx.bitlen = 0;
    ctx.state[0]=0x6a09e667u; ctx.state[1]=0xbb67ae85u; ctx.state[2]=0x3c6ef372u; ctx.state[3]=0xa54ff53au;
    ctx.state[4]=0x510e527fu; ctx.state[5]=0x9b05688cu; ctx.state[6]=0x1f83d9abu; ctx.state[7]=0x5be0cd19u;
    const uint8_t *p = (const uint8_t *)buf;
    for (size_t i = 0; i < len; i++) {
        ctx.data[ctx.datalen++] = p[i];
        if (ctx.datalen == 64) {
            sha256_transform(&ctx, ctx.data);
            ctx.bitlen += 512;
            ctx.datalen = 0;
        }
    }
    size_t i = ctx.datalen;
    ctx.data[i++] = 0x80u;
    if (i > 56) {
        while (i < 64) ctx.data[i++] = 0;
        sha256_transform(&ctx, ctx.data);
        i = 0;
    }
    while (i < 56) ctx.data[i++] = 0;
    ctx.bitlen += (uint64_t)ctx.datalen * 8ULL;
    for (int j = 0; j < 8; j++) ctx.data[63 - j] = (uint8_t)(ctx.bitlen >> (j * 8));
    sha256_transform(&ctx, ctx.data);
    for (int j = 0; j < 8; j++) {
        for (int b = 3; b >= 0; b--) {
            uint8_t byte = (uint8_t)(ctx.state[j] >> (b * 8));
            out_hex[j * 8 + (3 - b) * 2]     = HEX[byte >> 4];
            out_hex[j * 8 + (3 - b) * 2 + 1] = HEX[byte & 0xFu];
        }
    }
    out_hex[64] = '\0';
}

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static int test_fp16_roundtrip(void) {
    int fails = 0;
    for (uint32_t h = 0; h < 65536u; h++) {
        uint16_t h16 = (uint16_t)h;
        float f = kroq_fp16_to_f32(h16);
        uint16_t rt = kroq_f32_to_fp16_rne(f);
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t frac = h & 0x03FFu;
        if (exp == 31u && frac != 0u) {
            if (((rt >> 10) & 0x1Fu) != 31u || (rt & 0x03FFu) == 0u) fails++;
        } else if (rt != h16) {
            fails++;
            if (fails > 8) return fails;
        }
    }
    if (kroq_f32_to_fp16_rne(1.0f + (1.0f / 2048.0f)) != 0x3C00u) fails++;
    if (kroq_f32_to_fp16_rne(1.0f + (3.0f / 2048.0f)) != 0x3C02u) fails++;
    return fails;
}

static int test_0x3600_all_1021_bsums(void) {
    int fails = 0;
    for (uint32_t b = 0; b <= 1020u; b++) {
        uint16_t yb = kroq_bsum_to_3600_f16bits(b);
        if (yb < 0x3581u || yb > 0x367Fu) {
            fprintf(stderr, "FAIL 0x3600 out-of-range b=%u yb=0x%04X\n", b, yb);
            fails++;
        }
        int8_t q = (int8_t)(uint8_t)(yb & 0x00FFu);
        int32_t diff = (int32_t)yb - (int32_t)0x3600;
        if ((int32_t)q != diff || diff < -127 || diff > 127) {
            fprintf(stderr, "FAIL 0x3600 signed mismatch b=%u q=%d diff=%d\n", b, (int)q, diff);
            fails++;
        }
    }
    return fails;
}

static int test_golden_lut_digests(void) {
    int fails = 0;
    char hex[65];

    /* B = 16 */
    uint16_t *lut16_h = (uint16_t *)malloc(65536u * sizeof(uint16_t));
    float    *lut16_f = (float *)malloc(65536u * sizeof(float));
    int8_t   *lut16_i = (int8_t *)malloc(65536u * sizeof(int8_t));
    if (!lut16_h || !lut16_f || !lut16_i) return 1;

    kroq_build_lut_f16bits(16, KROQ_LUT_CUBIC02, lut16_h);
    sha256_hex(lut16_h, 65536u * 2u, hex);
    if (strcmp(hex, "3650bc324b0d1c044db53221618de242abc993f8a562f40544ee1d5752fdd77d") != 0) {
        fprintf(stderr, "FAIL b16_cubic02_f16_le: got %s\n", hex); fails++;
    }

    kroq_build_lut_f32(16, KROQ_LUT_CUBIC02, lut16_f);
    sha256_hex(lut16_f, 65536u * 4u, hex);
    if (strcmp(hex, "992745a4a9e1e027d7018ad8d6991be1a20e5a7cc08a028d133bfca1534f8fe4") != 0) {
        fprintf(stderr, "FAIL b16_cubic02_f32_le: got %s\n", hex); fails++;
    }

    kroq_build_lut_f16bits(16, KROQ_LUT_3INST, lut16_h);
    sha256_hex(lut16_h, 65536u * 2u, hex);
    if (strcmp(hex, "bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8") != 0) {
        fprintf(stderr, "FAIL b16_3inst_f16_le: got %s\n", hex); fails++;
    }

    kroq_build_lut_3600_i8(16, lut16_i);
    sha256_hex(lut16_i, 65536u, hex);
    if (strcmp(hex, "2b65ec5f85bdb6668a71e6e041cec54d87f896702a6898d87ad22618ad6ac3dd") != 0) {
        fprintf(stderr, "FAIL b16_0x3600_i8: got %s\n", hex); fails++;
    }

    free(lut16_h); free(lut16_f); free(lut16_i);

    /* B = 18 */
    uint16_t *lut18_h = (uint16_t *)malloc(262144u * sizeof(uint16_t));
    int8_t   *lut18_i = (int8_t *)malloc(262144u * sizeof(int8_t));
    if (!lut18_h || !lut18_i) return 1;

    kroq_build_lut_f16bits(18, KROQ_LUT_CUBIC02, lut18_h);
    sha256_hex(lut18_h, 262144u * 2u, hex);
    if (strcmp(hex, "4edba57d7641ce14ee0166354a61fb1ae8ff4ce1be98566b867fafe0ea096a72") != 0) {
        fprintf(stderr, "FAIL b18_cubic02_f16_le: got %s\n", hex); fails++;
    }

    kroq_build_lut_3600_i8(18, lut18_i);
    sha256_hex(lut18_i, 262144u, hex);
    if (strcmp(hex, "353f83bf9b40ae957dd040fe8eab398cbf6dc9bea217f40ea5e39af65679ec36") != 0) {
        fprintf(stderr, "FAIL b18_0x3600_i8: got %s\n", hex); fails++;
    }

    free(lut18_h); free(lut18_i);
    return fails;
}

static int test_bresenham_all_57_rates(void) {
    int fails = 0;
    const uint16_t expect_masks[8] = {
        0x0000u, 0x8080u, 0x8888u, 0xA4A4u,
        0xAAAAu, 0xDADAu, 0xEEEEu, 0xFEFEu
    };
    for (int i = 0; i < 8; i++) {
        uint16_t m = kroq_bresenham_mask16(i * 2);
        if (m != expect_masks[i]) {
            fprintf(stderr, "FAIL mask16(%d) got 0x%04X expect 0x%04X\n", i*2, m, expect_masks[i]);
            fails++;
        }
        /* Periodicity-8 symmetry for 1/8 bpw */
        if ((m >> 8) != (m & 0xFFu)) fails++;
    }

    uint64_t rng = 0x20261226C0DEC0DEULL;
    uint16_t pw[KROQ_EXT_MAX_N16];
    uint16_t pw_rt[KROQ_EXT_MAX_N16];
    uint32_t st_seq[KROQ_TILE_LEN];

    /* Sweep all 57 standard rates n in [24..80] (1.5000..5.0000 bpw) for B=16 and B=18 */
    for (int n16 = KROQ_MIN_N16; n16 <= KROQ_STD_MAX_N16; n16++) {
        int words = kroq_total_words_n16(n16);
        if (kroq_end_bit_at_n16(n16, KROQ_TILE_LEN - 1) != kroq_total_bits_n16(n16)) {
            fprintf(stderr, "FAIL total bits conservation n16=%d\n", n16);
            fails++;
        }
        for (int w = 0; w < words; w++) {
            pw[w] = (uint16_t)(xorshift64(&rng) & 0xFFFFu);
        }
        for (int bi = 0; bi < 2; bi++) {
            int B = (bi == 0) ? 16 : 18;
            if (kroq_unpack_tile_n16(pw, B, n16, KROQ_LUT_CUBIC02, st_seq, NULL, NULL, NULL) != KROQ_OK) {
                fails++; continue;
            }
            for (int t = 0; t < KROQ_TILE_LEN; t++) {
                uint32_t sr = kroq_extract_state_at_n16(pw, n16, B, t);
                if (sr != st_seq[t]) {
                    fprintf(stderr, "FAIL seq vs rand n16=%d B=%d t=%d\n", n16, B, t);
                    fails++;
                }
            }
            if (kroq_pack_tile_n16(st_seq, n16, pw_rt) != KROQ_OK) fails++;
            if (memcmp(pw, pw_rt, (size_t)words * sizeof(uint16_t)) != 0) {
                fprintf(stderr, "FAIL pack/unpack roundtrip n16=%d B=%d\n", n16, B);
                fails++;
            }
        }
        /* GLM-5.3 4 KiB NVMe slab exactness: 98,304 tiles/expert */
        uint64_t slab = kroq_moe_raw_payload_bytes(98304ULL, n16);
        if (!kroq_is_4k_aligned(slab)) {
            fprintf(stderr, "FAIL GLM-5.3 4K alignment n16=%d slab=%llu\n", n16, (unsigned long long)slab);
            fails++;
        }
    }
    return fails;
}

static int test_headers_krq1_krz1_and_compat(void) {
    int fails = 0;
    uint32_t raw[12];
    kroq_header_t hdr;

    /* Canonical KRQ1 3.125 bpw (n16 = 50 = 3*16 + 2) */
    if (kroq_build_header(2048, 2048, 2048, 2048, 16, 50,
                          KROQ_FLAG_USE_H128_OUT | KROQ_FLAG_HAS_S_ROW,
                          KROQ_CB_TRELLIS_B16, raw) != KROQ_OK) fails++;
    if (raw[0] != KROQ_MAGIC_KRQ1 || raw[1] != KROQ_WIRE_VER) fails++;
    if (kroq_parse_header(raw, 0, &hdr) != KROQ_OK) fails++;
    if (hdr.n_sixteenths != 50u || hdr.p_sixteenths != 2u || hdr.is_legacy_compat != 0u) fails++;

    /* Canonical flags bits 0..11 round-trip */
    const uint32_t all_canon_flags =
        KROQ_FLAG_USED_FP16_SQ | KROQ_FLAG_HAS_S_ROW | KROQ_FLAG_HAS_DEAD_ROWS |
        KROQ_FLAG_USE_H128_OUT | KROQ_FLAG_HAS_G_SCALE | KROQ_FLAG_MOE_4K_SLAB |
        KROQ_FLAG_ZEROSLM_3600 | KROQ_FLAG_LEVER_F_OPT | KROQ_FLAG_A8_BIAS_CAL |
        KROQ_FLAG_MOE_ROUTER_MCKP | KROQ_FLAG_SUH_IS_FP16 | KROQ_FLAG_FRAC_BRESENHAM;
    if (all_canon_flags != 0x0FFFu) fails++;
    if (kroq_build_header(2048, 2048, 2048, 2048, 16, 50,
                          all_canon_flags, KROQ_CB_TRELLIS_B16, raw) != KROQ_OK) fails++;
    if (kroq_parse_header(raw, 0, &hdr) != KROQ_OK) fails++;
    if ((hdr.flags & 0xFFFFu) != all_canon_flags) fails++;
    if (!kroq_flags_suh_is_fp16(KROQ_FLAG_USED_FP16_SQ)) fails++;
    if (!kroq_flags_suh_is_fp16(KROQ_FLAG_SUH_IS_FP16)) fails++;
    if (kroq_flags_suh_is_fp16(KROQ_FLAG_HAS_G_SCALE | KROQ_FLAG_HAS_S_ROW)) fails++;

    /* Fail-closed checks (including explicit rejection of forbidden 0x34564558 "4VEX") */
    uint32_t bad[12];
    memcpy(bad, raw, sizeof(raw)); bad[0] = KROQ_FORBIDDEN_MAGIC_4VEX;
    if (kroq_parse_header(bad, 0, &hdr) != KROQ_ERR_MAGIC) fails++;
    if (kroq_parse_header(bad, 1, &hdr) != KROQ_ERR_MAGIC) fails++;
    memcpy(bad, raw, sizeof(raw)); bad[0] = 0xDEADBEEFu;
    if (kroq_parse_header(bad, 1, &hdr) != KROQ_ERR_MAGIC) fails++;
    memcpy(bad, raw, sizeof(raw)); bad[6] = 17u;
    if (kroq_parse_header(bad, 1, &hdr) != KROQ_ERR_STATE_BITS) fails++;
    memcpy(bad, raw, sizeof(raw)); bad[9] |= (1u << 24);
    if (kroq_parse_header(bad, 1, &hdr) != KROQ_ERR_FLAGS) fails++;
    memcpy(bad, raw, sizeof(raw)); bad[10] = 49u;
    if (kroq_parse_header(bad, 1, &hdr) != KROQ_ERR_WORDS) fails++;

    /* Legacy XEV4 wire_ver=4 (3.5 bpw -> frac=1 normalized to p_sixteenths=8, n16=56) */
    uint32_t xev4_v4[12] = {
        KROQ_COMPAT_MAGIC_XEV4, KROQ_COMPAT_WIRE_VER_V4,
        128u, 256u, 128u, 256u, 16u, 3u, 1u, 0u, 56u, 128u
    };
    if (kroq_parse_header(xev4_v4, 0, &hdr) != KROQ_ERR_MAGIC) fails++;
    if (kroq_parse_header(xev4_v4, 1, &hdr) != KROQ_OK) fails++;
    if (hdr.n_sixteenths != 56u || hdr.p_sixteenths != 8u || hdr.is_legacy_compat != 1u) fails++;

    /* Canonical KRZ1 Zipf header + REAL_TRELLIS + 64-row blocks + uint32 row tier_offsets */
    uint32_t zraw[12];
    kroq_zipf_header_t zhdr;
    uint64_t payload_bytes = 5000000000ULL; /* > 4 GiB tests 64-bit split */
    const uint32_t zflags_v1 =
        KROQ_ZFLAG_BIT1_SUH | KROQ_ZFLAG_TIED_EMBED_LMH |
        KROQ_ZFLAG_ZEROSLM_3600 | KROQ_ZFLAG_ROW_TIER_NIBBLE4 |
        KROQ_KRZ1_FLAG_REAL_TRELLIS;
    if (KROQ_KRZ1_FLAG_REAL_TRELLIS != 0x20u) fails++;
    if (KROQ_ZIPF_BLOCK_ROWS != 64u) fails++;
    if (kroq_zipf_num_blocks(0u) != 0u || kroq_zipf_num_blocks(64u) != 1u ||
        kroq_zipf_num_blocks(65u) != 2u || kroq_zipf_num_blocks(512u) != 8u) fails++;
    if (kroq_build_zipf_header(65536u, 2048u, 2048u, 4u, 16u,
                               zflags_v1, payload_bytes, 524288u, zraw) != KROQ_OK) fails++;
    if (kroq_parse_zipf_header(zraw, 0, &zhdr) != KROQ_OK) fails++;
    if (zhdr.total_payload_bytes != payload_bytes || zhdr.is_legacy_compat != 0u) fails++;
    if ((zhdr.z_flags & KROQ_KRZ1_FLAG_REAL_TRELLIS) == 0u) fails++;

    /* Reject forbidden 0x34564558 "4VEX" in Zipf parser too, and NIBBLE4 with >16 tiers */
    uint32_t zbad[12];
    memcpy(zbad, zraw, sizeof(zraw)); zbad[0] = KROQ_FORBIDDEN_MAGIC_4VEX;
    if (kroq_parse_zipf_header(zbad, 1, &zhdr) != KROQ_ERR_MAGIC) fails++;
    if (kroq_build_zipf_header(512u, 256u, 256u, 17u, 16u,
                               KROQ_ZFLAG_ROW_TIER_NIBBLE4, 1024ULL, 512u, zbad) != KROQ_ERR_FLAGS) fails++;

    /* KRZ1 tier_offsets: uint32 cumulative ROW offsets [0, rows_0, ..., vocab_rows] */
    const uint32_t good_row_offsets[5] = { 0u, 32u, 128u, 320u, 512u };
    const uint32_t bad_start_offsets[5] = { 1u, 32u, 128u, 320u, 512u };
    const uint32_t bad_mono_offsets[5]  = { 0u, 128u, 64u, 320u, 512u };
    const uint32_t bad_byte_offsets[5]  = { 0u, 6144u, 21504u, 46080u, 64512u };
    if (kroq_validate_zipf_tier_offsets(good_row_offsets, 4u, 512u) != KROQ_OK) fails++;
    if (kroq_validate_zipf_tier_offsets(bad_start_offsets, 4u, 512u) != KROQ_ERR_DIMS) fails++;
    if (kroq_validate_zipf_tier_offsets(bad_mono_offsets, 4u, 512u) != KROQ_ERR_DIMS) fails++;
    if (kroq_validate_zipf_tier_offsets(bad_byte_offsets, 4u, 512u) != KROQ_ERR_DIMS) fails++;

    uint32_t xez4[12] = {
        KROQ_COMPAT_MAGIC_XEZ4, KROQ_COMPAT_WIRE_VER_V4P1,
        65536u, 2048u, 2048u, 4u, 16u, KROQ_ZFLAG_BIT1_SUH, 256u, 12345678u, 524288u, 0u
    };
    if (kroq_parse_zipf_header(xez4, 0, &zhdr) != KROQ_ERR_MAGIC) fails++;
    if (kroq_parse_zipf_header(xez4, 1, &zhdr) != KROQ_OK) fails++;
    if (zhdr.is_legacy_compat != 1u || zhdr.total_payload_bytes != 12345678ULL) fails++;

    /* Wire descriptor bijection over all 4 * 64 = 256 combinations */
    for (uint8_t cb = 0; cb < 4u; cb++) {
        for (int n16 = 24; n16 <= 87; n16++) {
            uint8_t b = 0;
            uint8_t cb_out = 99;
            int n16_out = 0;
            if (kroq_pack_wire_descriptor(cb, n16, &b) != KROQ_OK) fails++;
            if (kroq_unpack_wire_descriptor(b, &cb_out, &n16_out) != KROQ_OK) fails++;
            if (cb_out != cb || n16_out != n16) fails++;
        }
    }
    return fails;
}

static int test_fwht_a8_and_matvec(void) {
    int fails = 0;
    float x[256], orig[256], work[256];
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < 256; i++) {
        orig[i] = ((float)(int32_t)(xorshift64(&rng) % 2001u) - 1000.0f) * 0.003f;
        x[i] = orig[i];
    }
    /* H_128 involution: H_128(H_128(x)) == x */
    if (kroq_fwht_blocks_f32(x, 256, 128) != KROQ_OK) fails++;
    if (kroq_fwht_blocks_f32(x, 256, 128) != KROQ_OK) fails++;
    for (int i = 0; i < 256; i++) {
        if (fabsf(x[i] - orig[i]) > 1e-5f) fails++;
    }

    /* 0x4B400000 A8 exactness */
    int8_t a8[256];
    float sc = 0.0f;
    kroq_quantize_a8_row_f32(orig, 256, a8, &sc);
    for (int i = 0; i < 256; i++) {
        float recon = (float)a8[i] * sc;
        if (fabsf(recon - orig[i]) > sc * 0.51f + 1e-6f) fails++;
    }
    /* k8v4 V4 exactness across [-8..+7] */
    for (int v = -8; v <= 7; v++) {
        uint8_t nib = kroq_quantize_v4_scalar_f32((float)v);
        if (nib != (uint8_t)(v & 0x0F)) fails++;
    }

    /* Linear matvec smoke (N=128, K=256, 4.0 bpw, H_128) */
    const size_t N = 128, K = 256;
    uint16_t *pw = (uint16_t *)malloc(N * 64u * sizeof(uint16_t));
    float y_f16[128], y_i8[128];
    if (!pw) return 1;
    for (size_t i = 0; i < N * 64u; i++) pw[i] = (uint16_t)(xorshift64(&rng) & 0xFFFFu);
    if (kroq_decode_linear_matvec_f32(pw, N, K, 16, 64, orig, work, NULL, NULL,
                                      KROQ_HMODE_H128, KROQ_HMODE_H128,
                                      NULL, NULL, N, 1.0f, 0, y_f16) != KROQ_OK) fails++;
    if (kroq_decode_linear_matvec_f32(pw, N, K, 16, 64, orig, work, NULL, NULL,
                                      KROQ_HMODE_H128, KROQ_HMODE_H128,
                                      NULL, NULL, N, 1.0f, 1, y_i8) != KROQ_OK) fails++;
    /* FP16 vs 0x3600 INT8 should closely agree */
    float max_diff = 0.0f;
    for (size_t n = 0; n < N; n++) {
        float d = fabsf(y_f16[n] - y_i8[n]);
        if (d > max_diff) max_diff = d;
    }
    if (!isfinite(max_diff) || max_diff > 1.0f) fails++;
    free(pw);

    /* H_128 output transform parity: identity dots -> FWHT128 -> svh */
    {
        uint16_t *pw2 = (uint16_t *)malloc(N * 64u * sizeof(uint16_t));
        uint16_t svh[128];
        float y_id[128], y_h128[128], y_ref[128];
        if (!pw2) return fails + 1;
        for (size_t i = 0; i < N * 64u; i++) pw2[i] = (uint16_t)(xorshift64(&rng) & 0xFFFFu);
        for (size_t n = 0; n < N; n++) {
            svh[n] = kroq_f32_to_fp16_rne(0.25f + 0.01f * (float)(n % 17u));
        }
        if (kroq_decode_linear_matvec_f32(pw2, N, K, 16, 64, orig, work, NULL, NULL,
                                          KROQ_HMODE_IDENTITY, KROQ_HMODE_IDENTITY,
                                          NULL, NULL, N, 1.0f, 0, y_id) != KROQ_OK) fails++;
        if (kroq_decode_linear_matvec_f32(pw2, N, K, 16, 64, orig, work, NULL, NULL,
                                          KROQ_HMODE_IDENTITY, KROQ_HMODE_H128,
                                          svh, NULL, N, 1.0f, 0, y_h128) != KROQ_OK) fails++;
        memcpy(y_ref, y_id, sizeof(y_ref));
        kroq_fwht128_f32(y_ref);
        for (size_t n = 0; n < N; n++) {
            y_ref[n] *= kroq_fp16_to_f32(svh[n]);
            if (fabsf(y_ref[n] - y_h128[n]) > 1e-5f) fails++;
        }
        free(pw2);
    }
    return fails;
}

static int test_suh_is_fp16_gscale_srow(void) {
    int fails = 0;
    const uint32_t N = 128u, K = 256u;
    const int n16 = 64; /* 4.0 bpw */
    uint32_t raw[12];
    kroq_header_t hdr;

    /* Specifically set KROQ_FLAG_SUH_IS_FP16 (bit 10) while leaving bit 0 (USED_FP16_SQ) CLEAR! */
    const uint32_t flags_bit10 =
        KROQ_FLAG_SUH_IS_FP16 | KROQ_FLAG_HAS_G_SCALE |
        KROQ_FLAG_HAS_S_ROW | KROQ_FLAG_USE_H128_OUT | KROQ_FLAG_ZEROSLM_3600;
    if ((flags_bit10 & KROQ_FLAG_USED_FP16_SQ) != 0u) fails++;
    if (kroq_build_header(N, K, N, K, 16u, n16, flags_bit10, KROQ_CB_TRELLIS_B16, raw) != KROQ_OK) fails++;
    if (kroq_parse_header(raw, 0, &hdr) != KROQ_OK) fails++;
    if (kroq_flags_suh_is_fp16(hdr.flags) != 1) fails++;

    uint16_t *pw = (uint16_t *)malloc((size_t)N * (size_t)n16 * sizeof(uint16_t));
    if (!pw) return 1;
    uint64_t rng = 0x51A7BEEFCAFE1234ULL;
    for (size_t i = 0; i < (size_t)N * (size_t)n16; i++) {
        pw[i] = (uint16_t)(xorshift64(&rng) & 0xFFFFu);
    }

    float x[256], work[256], s_row[128];
    uint16_t suh_f16[256], svh_f16[128];
    for (uint32_t k = 0; k < K; k++) {
        x[k] = ((float)(int32_t)(xorshift64(&rng) % 2001u) - 1000.0f) * 0.0025f;
        float s = ((k & 1u) ? -1.0f : 1.0f) * (0.625f + 0.003f * (float)(k & 63u));
        suh_f16[k] = kroq_f32_to_fp16_rne(s);
    }
    for (uint32_t n = 0; n < N; n++) {
        svh_f16[n] = kroq_f32_to_fp16_rne(0.875f + 0.002f * (float)n);
        s_row[n]   = 0.725f + 0.0045f * (float)n; /* strictly != 1.0f */
    }
    const float g_scale = 1.375f; /* strictly != 1.0f */

    float y_hdr[128], y_direct[128], y_unit[128];
    for (int use_3600 = 0; use_3600 <= 1; use_3600++) {
        if (kroq_decode_linear_matvec_header_f32(
                &hdr, pw, x, work, suh_f16, KROQ_HMODE_H128,
                svh_f16, s_row, g_scale, use_3600, y_hdr) != KROQ_OK) fails++;
        if (kroq_decode_linear_matvec_f32(
                pw, N, K, 16, n16, x, work, NULL, suh_f16,
                KROQ_HMODE_H128, KROQ_HMODE_H128,
                svh_f16, s_row, N, g_scale, use_3600, y_direct) != KROQ_OK) fails++;
        if (memcmp(y_hdr, y_direct, sizeof(y_hdr)) != 0) {
            fprintf(stderr, "FAIL SUH_IS_FP16 header vs direct mismatch (use_3600=%d)\n", use_3600);
            fails++;
        }

        /* Compare against unit g_scale=1.0, s_row=NULL to prove g_scale & s_row both apply */
        if (kroq_decode_linear_matvec_f32(
                pw, N, K, 16, n16, x, work, NULL, suh_f16,
                KROQ_HMODE_H128, KROQ_HMODE_H128,
                svh_f16, NULL, N, 1.0f, use_3600, y_unit) != KROQ_OK) fails++;
        for (uint32_t n = 0; n < N; n++) {
            float expect = y_unit[n] * s_row[n] * g_scale;
            if (!isfinite(y_hdr[n]) || fabsf(y_hdr[n] - expect) > 1e-4f * (1.0f + fabsf(expect))) {
                fprintf(stderr, "FAIL g_scale*s_row scaling n=%u got=%g expect=%g\n", n, y_hdr[n], expect);
                fails++;
                break;
            }
        }
    }

    /* Also verify bit-1 packed suh polarity (bit==1 => -1.0, bit==0 => +1.0) when bit 0 & bit 10 clear */
    const uint32_t flags_bit1 = KROQ_FLAG_USE_H128_OUT | KROQ_FLAG_HAS_G_SCALE;
    if (kroq_build_header(N, K, N, K, 16u, n16, flags_bit1, KROQ_CB_TRELLIS_B16, raw) != KROQ_OK) fails++;
    if (kroq_parse_header(raw, 0, &hdr) != KROQ_OK) fails++;
    if (kroq_flags_suh_is_fp16(hdr.flags) != 0) fails++;

    uint8_t suh_bits[32];
    uint16_t suh_pm1_f16[256];
    for (uint32_t b = 0; b < 32u; b++) suh_bits[b] = (uint8_t)((b * 37u + 0x5Au) & 0xFFu);
    for (uint32_t k = 0; k < K; k++) {
        uint32_t bit = ((uint32_t)suh_bits[k >> 3] >> (k & 7u)) & 1u;
        suh_pm1_f16[k] = kroq_f32_to_fp16_rne(bit ? -1.0f : 1.0f);
    }
    if (kroq_decode_linear_matvec_header_f32(
            &hdr, pw, x, work, suh_bits, KROQ_HMODE_H128,
            svh_f16, s_row, g_scale, 0, y_hdr) != KROQ_OK) fails++;
    if (kroq_decode_linear_matvec_f32(
            pw, N, K, 16, n16, x, work, NULL, suh_pm1_f16,
            KROQ_HMODE_H128, KROQ_HMODE_H128,
            svh_f16, NULL, N, g_scale, 0, y_direct) != KROQ_OK) fails++;
    if (memcmp(y_hdr, y_direct, sizeof(y_hdr)) != 0) {
        fprintf(stderr, "FAIL bit-1 suh polarity (bit==1 => -1.0) mismatch\n");
        fails++;
    }

    free(pw);
    return fails;
}

static int test_all_eighth_rungs_and_all_hmodes(void) {
    int fails = 0;
    const size_t N = 128u, K = 256u;
    const int h_modes[3] = { KROQ_HMODE_IDENTITY, KROQ_HMODE_H16, KROQ_HMODE_H128 };
    uint64_t rng = 0xA29F16E801020304ULL;

    float x[256], work[256], y_f16[128], y_i8[128], y_bits[128], y_fp16s[128];
    uint16_t suh_f16[256], suh_pm1_f16[256], svh_f16[128];
    uint8_t suh_bits[32];
    for (size_t k = 0; k < K; k++) {
        x[k] = ((float)(int32_t)(xorshift64(&rng) % 2001u) - 1000.0f) * 0.002f;
        suh_f16[k] = kroq_f32_to_fp16_rne(((k & 1u) ? -1.0f : 1.0f) * (0.75f + 0.002f * (float)(k & 31u)));
    }
    for (size_t b = 0; b < 32u; b++) suh_bits[b] = (uint8_t)((b * 53u + 0x33u) & 0xFFu);
    for (size_t k = 0; k < K; k++) {
        uint32_t bit = ((uint32_t)suh_bits[k >> 3] >> (k & 7u)) & 1u;
        suh_pm1_f16[k] = kroq_f32_to_fp16_rne(bit ? -1.0f : 1.0f);
    }
    for (size_t n = 0; n < N; n++) {
        svh_f16[n] = kroq_f32_to_fp16_rne(0.9f + 0.001f * (float)n);
    }

    uint16_t *pw = (uint16_t *)malloc(N * (size_t)KROQ_EXT_MAX_N16 * sizeof(uint16_t));
    uint16_t pw_rt[KROQ_EXT_MAX_N16];
    uint32_t st[KROQ_TILE_LEN];
    if (!pw) return 1;

    int rungs_tested = 0;
    /* Sweep EVERY 1/8-bpw rung from 1.500 (n16=24) to 4.000 (n16=64): 21 rungs */
    for (int n16 = 24; n16 <= 64; n16 += 2) {
        rungs_tested++;
        for (size_t i = 0; i < N * (size_t)n16; i++) {
            pw[i] = (uint16_t)(xorshift64(&rng) & 0xFFFFu);
        }
        /* 0-ULP circular roundtrip on every tile for both B=16 and B=18 */
        for (int bi = 0; bi < 2; bi++) {
            int B = (bi == 0) ? 16 : 18;
            for (size_t row = 0; row < N; row++) {
                const uint16_t *tp = pw + row * (size_t)n16;
                if (kroq_unpack_tile_n16(tp, B, n16, KROQ_LUT_CUBIC02, st, NULL, NULL, NULL) != KROQ_OK) {
                    fails++; continue;
                }
                if (kroq_pack_tile_n16(st, n16, pw_rt) != KROQ_OK) { fails++; continue; }
                if (memcmp(tp, pw_rt, (size_t)n16 * sizeof(uint16_t)) != 0) {
                    fprintf(stderr, "FAIL 0-ULP 1/8-rung n16=%d B=%d row=%zu\n", n16, B, row);
                    fails++;
                }
            }
        }
        /* 4 KiB MoE O_DIRECT slab alignment for Qwen4-35B-A3B (12288) & NemoChonk-95B-A7B (24576) */
        uint64_t qwen4_slab = kroq_moe_raw_payload_bytes(12288ULL, n16);
        uint64_t nc_slab = kroq_moe_raw_payload_bytes(24576ULL, n16);
        if (!kroq_is_4k_aligned(qwen4_slab) || !kroq_is_4k_aligned(nc_slab)) {
            fprintf(stderr, "FAIL MoE 4K slab alignment n16=%d qwen4=%llu nc=%llu\n",
                    n16, (unsigned long long)qwen4_slab, (unsigned long long)nc_slab);
            fails++;
        }
        /* Every h_mode in {0, 1, 2} across FP16-LUT vs 0x3600 INT8 and bit-1 vs FP16 suh */
        for (int hi = 0; hi < 3; hi++) {
            int hm = h_modes[hi];
            if (kroq_decode_linear_matvec_f32(
                    pw, N, K, 16, n16, x, work, NULL, suh_f16,
                    hm, hm, svh_f16, NULL, N, 1.0f, 0, y_f16) != KROQ_OK) fails++;
            if (kroq_decode_linear_matvec_f32(
                    pw, N, K, 16, n16, x, work, NULL, suh_f16,
                    hm, hm, svh_f16, NULL, N, 1.0f, 1, y_i8) != KROQ_OK) fails++;
            for (size_t n = 0; n < N; n++) {
                if (!isfinite(y_f16[n]) || !isfinite(y_i8[n]) || fabsf(y_f16[n] - y_i8[n]) > 1.0f) {
                    fprintf(stderr, "FAIL matvec n16=%d h_mode=%d n=%zu f16=%g i8=%g\n",
                            n16, hm, n, y_f16[n], y_i8[n]);
                    fails++;
                    break;
                }
            }
            if (kroq_decode_linear_matvec_f32(
                    pw, N, K, 16, n16, x, work, suh_bits, NULL,
                    hm, hm, svh_f16, NULL, N, 1.0f, 0, y_bits) != KROQ_OK) fails++;
            if (kroq_decode_linear_matvec_f32(
                    pw, N, K, 16, n16, x, work, NULL, suh_pm1_f16,
                    hm, hm, svh_f16, NULL, N, 1.0f, 0, y_fp16s) != KROQ_OK) fails++;
            if (memcmp(y_bits, y_fp16s, sizeof(y_bits)) != 0) {
                fprintf(stderr, "FAIL bit-1 vs fp16 pm1 parity n16=%d h_mode=%d\n", n16, hm);
                fails++;
            }
        }
    }
    if (rungs_tested != 21) {
        fprintf(stderr, "FAIL expected 21 1/8-bpw rungs in [1.5..4.0], got %d\n", rungs_tested);
        fails++;
    }
    free(pw);
    return fails;
}


static int test_tc16_tensor_core_perm_and_matvec(void) {
    int fails = 0;
    uint8_t perm_a[KROQ_TILE_LEN], perm_i[KROQ_TILE_LEN];
    kroq_tensor_core_perm_256(perm_a, perm_i);

    /* Verify exact bijection and inverse */
    int seen[KROQ_TILE_LEN] = {0};
    for (int i = 0; i < KROQ_TILE_LEN; i++) {
        uint8_t a = perm_a[i];
        if (seen[a]) {
            fprintf(stderr, "FAIL perm_a duplicate at %d -> %u\n", i, a);
            return 1;
        }
        seen[a] = 1;
        if (perm_i[a] != (uint8_t)i || perm_a[perm_i[i]] != (uint8_t)i) {
            fprintf(stderr, "FAIL perm_a/perm_i inverse mismatch at %d\n", i);
            return 1;
        }
    }
    /* Spot-check canonical lane-0 mapping: (r0=0,r1=1,r2=8,r3=9) x (c0=0,c1=8) */
    const uint8_t exp0[8] = {0, 16, 128, 144, 8, 24, 136, 152};
    for (int i = 0; i < 8; i++) {
        if (perm_a[i] != exp0[i]) {
            fprintf(stderr, "FAIL perm_a[%d]=%u expected %u\n", i, perm_a[i], exp0[i]);
            fails++;
        }
    }

    /* Verify tc16 tiled matvec matches explicit dense W_q * x_rot exactly */
    const size_t N = 128, K = 256;
    const int n16 = 64; /* 4.0 bpw */
    const size_t tiles_k = K / 16u, tiles_n = N / 16u;
    const size_t n_tiles = tiles_k * tiles_n;
    const size_t words = (size_t)kroq_total_words_n16(n16);
    uint16_t *pw = (uint16_t *)calloc(n_tiles * words, sizeof(uint16_t));
    float *W_dense = (float *)calloc(N * K, sizeof(float));
    if (!pw || !W_dense) { free(pw); free(W_dense); return 1; }

    uint32_t rng = 0xCAFEBABEu;
    for (size_t ti = 0; ti < n_tiles; ti++) {
        for (size_t w = 0; w < words; w++) {
            rng = rng * 1664525u + 1013904223u;
            pw[ti * words + w] = (uint16_t)(rng >> 16);
        }
    }
    float tile_f32[KROQ_TILE_LEN];
    for (size_t tk = 0; tk < tiles_k; tk++) {
        for (size_t tn = 0; tn < tiles_n; tn++) {
            if (kroq_unpack_tile_n16(pw + (tk * tiles_n + tn) * words, 16, n16,
                                     KROQ_LUT_CUBIC02, NULL, NULL, tile_f32, NULL) != KROQ_OK) {
                fails++;
            }
            for (int p = 0; p < KROQ_TILE_LEN; p++) {
                int pos = (int)perm_a[p];
                size_t k = tk * 16u + (size_t)(pos >> 4);
                size_t n = tn * 16u + (size_t)(pos & 15);
                W_dense[n * K + k] = tile_f32[p];
            }
        }
    }

    float x[256], work[256], x_rot[256], y_tc16[128], y_ref[128], y_i8[128];
    uint16_t suh_f16[256], svh_f16[128];
    for (size_t k = 0; k < K; k++) {
        x[k] = sinf((float)k * 0.13f);
        suh_f16[k] = kroq_f32_to_fp16_rne(0.8f + 0.3f * cosf((float)k * 0.09f));
        x_rot[k] = x[k] * kroq_fp16_to_f32(suh_f16[k]);
    }
    kroq_fwht_blocks_f32(x_rot, K, 128);
    for (size_t n = 0; n < N; n++) {
        svh_f16[n] = kroq_f32_to_fp16_rne(0.9f + 0.15f * sinf((float)n * 0.17f));
        float acc = 0.0f;
        for (size_t k = 0; k < K; k++) acc += W_dense[n * K + k] * x_rot[k];
        y_ref[n] = acc;
    }
    kroq_fwht_blocks_f32(y_ref, N, 128);
    for (size_t n = 0; n < N; n++) y_ref[n] *= kroq_fp16_to_f32(svh_f16[n]) * 1.25f;

    uint32_t raw_hdr[12];
    kroq_header_t hdr;
    uint32_t flags = KROQ_FLAG_USE_H128_OUT | KROQ_FLAG_HAS_G_SCALE
                   | KROQ_FLAG_ZEROSLM_3600 | KROQ_FLAG_SUH_IS_FP16;
    if (kroq_build_header((uint32_t)N, (uint32_t)K, (uint32_t)N, (uint32_t)K,
                          16u, (uint32_t)n16, flags, KROQ_CB_TRELLIS_B16, raw_hdr) != KROQ_OK) fails++;
    if (kroq_parse_header(raw_hdr, 0, &hdr) != KROQ_OK) fails++;
    if (kroq_decode_linear_matvec_tc16_header_f32(
            &hdr, pw, x, work, suh_f16, KROQ_HMODE_H128,
            svh_f16, NULL, 1.25f, 0, y_tc16) != KROQ_OK) fails++;
    if (kroq_decode_linear_matvec_tc16_header_f32(
            &hdr, pw, x, work, suh_f16, KROQ_HMODE_H128,
            svh_f16, NULL, 1.25f, 1, y_i8) != KROQ_OK) fails++;

    for (size_t n = 0; n < N; n++) {
        if (fabsf(y_tc16[n] - y_ref[n]) > 1e-4f) {
            fprintf(stderr, "FAIL tc16 matvec n=%zu got=%g ref=%g\n", n, y_tc16[n], y_ref[n]);
            fails++;
            break;
        }
        if (!isfinite(y_i8[n]) || fabsf(y_tc16[n] - y_i8[n]) > 1.0f) {
            fprintf(stderr, "FAIL tc16 0x3600 i8 n=%zu f16=%g i8=%g\n", n, y_tc16[n], y_i8[n]);
            fails++;
            break;
        }
    }
    free(pw);
    free(W_dense);
    return fails;
}

int main(void) {
    int f = 0;
    f += test_fp16_roundtrip();
    f += test_0x3600_all_1021_bsums();
    f += test_golden_lut_digests();
    f += test_bresenham_all_57_rates();
    f += test_headers_krq1_krz1_and_compat();
    f += test_fwht_a8_and_matvec();
    f += test_suh_is_fp16_gscale_srow();
    f += test_all_eighth_rungs_and_all_hmodes();
    f += test_tc16_tensor_core_perm_and_matvec();
    if (f != 0) {
        fprintf(stderr, "KroQ C11 reference tests FAILED (%d failures)\n", f);
        return 1;
    }
    printf("KroQ C11 reference conformance tests: ALL PASSED (0 failures)\n");
    printf("  - binary16 roundtrip (65,536 codes + RNE ties): PASS\n");
    printf("  - 0x3600 zero-clamp (1,021 bsums -> [0x3581..0x367F]): PASS\n");
    printf("  - B=16 (65,536) & B=18 (262,144) golden SHA-256 LUT digests: PASS\n");
    printf("  - Bresenham 1/8 & 1/16 across all 57 rates + 4 KiB MoE slab: PASS\n");
    printf("  - KRQ1/KRZ1 canonical (bits 0..11, 4VEX reject, row tier_offsets) + compat: PASS\n");
    printf("  - H_128 FWHT involution + 0x4B400000 A8/V4 + linear matvec: PASS\n");
    printf("  - KROQ_FLAG_SUH_IS_FP16 (bit 10, bit 0 clear) + g_scale + s_row + bit-1 polarity: PASS\n");
    printf("  - All 21 1/8-bpw rungs [1.5..4.0] x h_mode {0,1,2} 0-ULP + MoE 4K slabs: PASS\n");
    printf("  - 16x16 tensor-core perm_a/perm_i bijection + tc16 linear matvec parity: PASS\n");
    return 0;
}
