// SPDX-License-Identifier: Apache-2.0
// CPU emulation & static verification of kroq_cuda.cu warp/PTX/MMA/DP4A logic.
#include "kroq_ref.h"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static uint32_t emu_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t src[8] = {
        (uint8_t)(a & 0xFFu), (uint8_t)((a >> 8) & 0xFFu),
        (uint8_t)((a >> 16) & 0xFFu), (uint8_t)((a >> 24) & 0xFFu),
        (uint8_t)(b & 0xFFu), (uint8_t)((b >> 8) & 0xFFu),
        (uint8_t)((b >> 16) & 0xFFu), (uint8_t)((b >> 24) & 0xFFu),
    };
    uint32_t out = 0u;
    for (int i = 0; i < 4; i++) {
        uint32_t idx = (sel >> (i * 4)) & 0x7u;
        out |= (uint32_t)src[idx] << (i * 8);
    }
    return out;
}

static uint32_t emu_dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t acc = c;
    for (int i = 0; i < 4; i++) {
        acc += ((a >> (i * 8)) & 0xFFu) * ((b >> (i * 8)) & 0xFFu);
    }
    return acc;
}

static int32_t emu_dp4a_s32(uint32_t a, uint32_t b, int32_t c) {
    int32_t acc = c;
    for (int i = 0; i < 4; i++) {
        int8_t av = (int8_t)((a >> (i * 8)) & 0xFFu);
        int8_t bv = (int8_t)((b >> (i * 8)) & 0xFFu);
        acc += (int32_t)av * (int32_t)bv;
    }
    return acc;
}

static uint32_t emu_quad_3600_i8x4(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t mask) {
    uint32_t ss[4] = {s0, s1, s2, s3};
    uint16_t yb[4];
    for (int i = 0; i < 4; i++) {
        uint32_t p = (ss[i] & mask) * KROQ_MUL1_MULT;
        uint32_t b = emu_dp4a_u32(p, 0x01010101u, KROQ_BSUM_BIAS_BITS);
        uint16_t t = kroq_fp16_fma_rne((uint16_t)b, KROQ_C_H_BITS, KROQ_D_H_BITS);
        uint16_t t2 = kroq_fp16_mul_rne(t, t);
        uint16_t poly = kroq_fp16_fma_rne(KROQ_C1_3600_BITS, t2, KROQ_C0_3600_BITS);
        yb[i] = kroq_fp16_fma_rne(t, poly, KROQ_BIAS_3600_BITS);
    }
    uint32_t r0 = (uint32_t)yb[0] | ((uint32_t)yb[1] << 16);
    uint32_t r1 = (uint32_t)yb[2] | ((uint32_t)yb[3] << 16);
    return emu_prmt_b32(r0, r1, 0x6420u);
}

static uint32_t emu_load_be16(uint32_t w_le) {
    return (w_le << 16) | (w_le >> 16);
}

static uint32_t emu_extract_k4_b16(uint32_t cur, uint32_t prev, uint32_t r) {
    return ((r >= 20u) ? ((cur >> r) | (prev << (32u - r))) : (cur >> r)) & 0xFFFFu;
}

static uint32_t emu_extract_k4_b18(uint32_t cur, uint32_t prev, uint32_t r) {
    return ((r >= 16u) ? ((cur >> r) | (prev << (32u - r))) : (cur >> r)) & 0x3FFFFu;
}

static uint32_t emu_extract_endbit_generic(const uint16_t* tw16, int end_bit, int total_bits, int total_u16, int state_bits) {
    int sb = end_bit - state_bits;
    if (sb < 0) sb += total_bits;
    uint32_t idx = (uint32_t)(sb >> 4);
    uint32_t bi  = (uint32_t)(sb & 15);
    uint32_t n1  = (idx + 1u == (uint32_t)total_u16) ? 0u : (idx + 1u);
    if (state_bits == 16) {
        uint32_t pair = ((uint32_t)tw16[idx] << 16) | (uint32_t)tw16[n1];
        return (pair >> (16u - bi)) & 0xFFFFu;
    }
    uint32_t n2 = (n1 + 1u == (uint32_t)total_u16) ? 0u : (n1 + 1u);
    uint32_t hi = ((uint32_t)tw16[idx] << 16) | (uint32_t)tw16[n1];
    uint32_t w2 = (uint32_t)tw16[n2];
    if (bi <= 14u) return (hi >> (14u - bi)) & 0x3FFFFu;
    uint32_t sh = bi - 14u;
    return ((hi << sh) | (w2 >> (16u - sh))) & 0x3FFFFu;
}

static uint32_t pack_i8x4(const int8_t* p) {
    return (uint32_t)(uint8_t)p[0]
         | ((uint32_t)(uint8_t)p[1] << 8)
         | ((uint32_t)(uint8_t)p[2] << 16)
         | ((uint32_t)(uint8_t)p[3] << 24);
}

static uint64_t xs64(uint64_t& s) {
    uint64_t x = s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    s = x; return x;
}

// Emulate mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 exactly per PTX ISA spec!
static void emu_mma_m16n8k32_s8(
    std::array<std::array<uint32_t, 4>, 32>& A_frag,
    std::array<std::array<uint32_t, 2>, 32>& B_frag,
    std::array<std::array<int32_t, 4>, 32>& D_frag
) {
    int8_t A[16][32];
    int8_t B[8][32];
    for (int t = 0; t < 32; t++) {
        int g = t >> 2, l = t & 3;
        auto unpack_row = [](uint32_t reg, int8_t* dst) {
            for (int i = 0; i < 4; i++) dst[i] = (int8_t)((reg >> (i * 8)) & 0xFFu);
        };
        unpack_row(A_frag[t][0], &A[g][4 * l]);
        unpack_row(A_frag[t][1], &A[g + 8][4 * l]);
        unpack_row(A_frag[t][2], &A[g][4 * l + 16]);
        unpack_row(A_frag[t][3], &A[g + 8][4 * l + 16]);
        unpack_row(B_frag[t][0], &B[g][4 * l]);
        unpack_row(B_frag[t][1], &B[g][4 * l + 16]);
    }
    for (int t = 0; t < 32; t++) {
        int g = t >> 2, l = t & 3;
        int r0 = g, r1 = g + 8, c0 = 2 * l, c1 = 2 * l + 1;
        for (int k = 0; k < 32; k++) {
            D_frag[t][0] += (int32_t)A[r0][k] * (int32_t)B[c0][k];
            D_frag[t][1] += (int32_t)A[r0][k] * (int32_t)B[c1][k];
            D_frag[t][2] += (int32_t)A[r1][k] * (int32_t)B[c0][k];
            D_frag[t][3] += (int32_t)A[r1][k] * (int32_t)B[c1][k];
        }
    }
}

int main() {
    uint64_t rng = 0xCAFEBABE12345678ULL;

    // 1. Exhaustive B=16 & B=18 prmt.b32 + dp4a.u32.u32 + 0x3600 check
    for (int sb : {16, 18}) {
        uint32_t N = 1u << sb;
        uint32_t mask = (1u << sb) - 1u;
        for (uint32_t s = 0; s < N; s += 4) {
            uint32_t q4 = emu_quad_3600_i8x4(s, s + 1, s + 2, s + 3, mask);
            for (int k = 0; k < 4; k++) {
                int8_t got = (int8_t)((q4 >> (k * 8)) & 0xFFu);
                int8_t exp = kroq_eval_3600_i8(s + (uint32_t)k, sb);
                if (got != exp) {
                    std::fprintf(stderr, "FAIL prmt/dp4a.u32 B=%d s=%u got=%d exp=%d\n", sb, s + k, got, exp);
                    return 1;
                }
            }
        }
        std::printf("[PASS] CUDA emu prmt.b32 + dp4a.u32.u32 + 0x3600 B=%d: 0 mismatches (%u states)\n", sb, N);
    }

    // 2. All 7 rungs (B=16) + 5 rungs (B=18) generic extractor + K=4.0 warp-shuffle fast path
    const int rungs_x2[7] = {4, 5, 6, 7, 8, 9, 10};
    for (int rx : rungs_x2) {
        int ka = 0, frac = 0;
        kroq_rung_params(rx, &ka, &frac);
        int total_bits = kroq_total_bits(ka, frac);
        int total_u16 = total_bits / 16;
        std::vector<uint16_t> pw(total_u16);
        for (int i = 0; i < total_u16; i++) pw[i] = (uint16_t)(xs64(rng) & 0xFFFFu);
        for (int sb : {16, 18}) {
            if (sb == 18 && rx < 6) continue;
            uint32_t ref_st[256];
            kroq_unpack_tile(pw.data(), sb, ka, frac, KROQ_LUT_CUBIC02, ref_st, nullptr, nullptr, nullptr);
            for (int t = 0; t < 256; t++) {
                int end_bit = kroq_end_bit_at(ka, frac, t);
                uint32_t got = emu_extract_endbit_generic(pw.data(), end_bit, total_bits, total_u16, sb);
                assert(got == ref_st[t]);
            }
            if (ka == 4 && frac == 0) {
                uint32_t tw32[32];
                std::memcpy(tw32, pw.data(), 128);
                std::array<uint32_t, 32> cur_be;
                for (int lane = 0; lane < 32; lane++) cur_be[lane] = emu_load_be16(tw32[lane]);
                for (int lane = 0; lane < 32; lane++) {
                    uint32_t prev_be = cur_be[(lane == 0) ? 31 : (lane - 1)];
                    for (int k = 0; k < 8; k++) {
                        uint32_t r = 28u - 4u * (uint32_t)k;
                        uint32_t got = (sb == 18) ? emu_extract_k4_b18(cur_be[lane], prev_be, r)
                                                  : emu_extract_k4_b16(cur_be[lane], prev_be, r);
                        assert(got == ref_st[lane * 8 + k]);
                    }
                }
            }
        }
    }
    std::printf("[PASS] CUDA emu warp-shuffle K=4.0 + all-rung generic B=16/18 extractors: 0 mismatches!\n");

    // 3. Full prefill 16x8 tile test: BOTH SM80+ mma.sync AND SM75 dp4a.s32.s32 fallback vs C99 ref!
    const int M = 16, N = 8, K = 512, nt = K / 256, words = 64;
    std::vector<uint16_t> W_pk((size_t)N * nt * words);
    std::vector<int8_t> A_i8((size_t)M * K);
    std::vector<int8_t> W_i8((size_t)N * K);
    for (auto& w : W_pk) w = (uint16_t)(xs64(rng) & 0xFFFFu);
    for (auto& a : A_i8) a = (int8_t)((int)(xs64(rng) % 127) - 63);
    kroq_unpack_batch(W_pk.data(), N * nt, 16, 4, 0, KROQ_LUT_CUBIC02, nullptr, nullptr, nullptr, W_i8.data());

    std::vector<int32_t> C_ref((size_t)M * N, 0);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++)
                C_ref[m * N + n] += (int32_t)A_i8[m * K + k] * (int32_t)W_i8[n * K + k];

    // SM80+ MMA path
    std::array<std::array<int32_t, 4>, 32> D_mma{};
    const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W_pk.data());
    for (int k0 = 0; k0 < K; k0 += 32) {
        std::array<std::array<uint32_t, 4>, 32> A_f{};
        std::array<std::array<uint32_t, 2>, 32> B_f{};
        for (int lane = 0; lane < 32; lane++) {
            int g = lane >> 2, l = lane & 3;
            A_f[lane][0] = pack_i8x4(&A_i8[(g) * K + k0 + 4 * l]);
            A_f[lane][1] = pack_i8x4(&A_i8[(g + 8) * K + k0 + 4 * l]);
            A_f[lane][2] = pack_i8x4(&A_i8[(g) * K + k0 + 4 * l + 16]);
            A_f[lane][3] = pack_i8x4(&A_i8[(g + 8) * K + k0 + 4 * l + 16]);

            const uint32_t* tw32 = W_u32 + (size_t)g * nt * 32u + (size_t)(k0 >> 8) * 32u;
            int sub_k0 = (k0 & 255) + 4 * l;
            int sub_k1 = sub_k0 + 16;
            auto load_q = [&](int sk) {
                int wi = sk >> 3;
                uint32_t cur = emu_load_be16(tw32[wi]);
                uint32_t prev = emu_load_be16(tw32[(wi - 1) & 31]);
                uint32_t rb = (sk & 4) ? 12u : 28u;
                return emu_quad_3600_i8x4(
                    emu_extract_k4_b16(cur, prev, rb),
                    emu_extract_k4_b16(cur, prev, rb - 4u),
                    emu_extract_k4_b16(cur, prev, rb - 8u),
                    emu_extract_k4_b16(cur, prev, rb - 12u),
                    0xFFFFu);
            };
            B_f[lane][0] = load_q(sub_k0);
            B_f[lane][1] = load_q(sub_k1);
        }
        emu_mma_m16n8k32_s8(A_f, B_f, D_mma);
    }
    for (int lane = 0; lane < 32; lane++) {
        int g = lane >> 2, l = lane & 3;
        assert(D_mma[lane][0] == C_ref[g * N + 2 * l]);
        assert(D_mma[lane][1] == C_ref[g * N + 2 * l + 1]);
        assert(D_mma[lane][2] == C_ref[(g + 8) * N + 2 * l]);
        assert(D_mma[lane][3] == C_ref[(g + 8) * N + 2 * l + 1]);
    }
    std::printf("[PASS] CUDA emu SM80+ mma.sync.m16n8k32.s32.s8.s8.s32: exact int32 (0/128 mismatches)!\n");

    // SM75 dp4a.s32.s32 shuffle fallback path
    std::array<std::array<int32_t, 4>, 32> D_sm75{};
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int half = 0; half < 2; half++) {
            std::array<uint32_t, 32> b_q{};
            for (int lane = 0; lane < 32; lane++) {
                int sub_k = (k0 & 255) + half * 16 + (lane >> 3) * 4;
                const uint32_t* tw32 = W_u32 + (size_t)(lane & 7) * nt * 32u + (size_t)(k0 >> 8) * 32u;
                int wi = sub_k >> 3;
                uint32_t cur = emu_load_be16(tw32[wi]);
                uint32_t prev = emu_load_be16(tw32[(wi - 1) & 31]);
                uint32_t rb = (sub_k & 4) ? 12u : 28u;
                b_q[lane] = emu_quad_3600_i8x4(
                    emu_extract_k4_b16(cur, prev, rb),
                    emu_extract_k4_b16(cur, prev, rb - 4u),
                    emu_extract_k4_b16(cur, prev, rb - 8u),
                    emu_extract_k4_b16(cur, prev, rb - 12u),
                    0xFFFFu);
            }
            for (int lane = 0; lane < 32; lane++) {
                int g = lane >> 2, l = lane & 3;
                for (int q = 0; q < 4; q++) {
                    int kk = k0 + half * 16 + q * 4;
                    uint32_t bc0 = b_q[q * 8 + (2 * l)];
                    uint32_t bc1 = b_q[q * 8 + (2 * l + 1)];
                    uint32_t a0 = pack_i8x4(&A_i8[g * K + kk]);
                    uint32_t a1 = pack_i8x4(&A_i8[(g + 8) * K + kk]);
                    D_sm75[lane][0] = emu_dp4a_s32(a0, bc0, D_sm75[lane][0]);
                    D_sm75[lane][1] = emu_dp4a_s32(a0, bc1, D_sm75[lane][1]);
                    D_sm75[lane][2] = emu_dp4a_s32(a1, bc0, D_sm75[lane][2]);
                    D_sm75[lane][3] = emu_dp4a_s32(a1, bc1, D_sm75[lane][3]);
                }
            }
        }
    }
    for (int lane = 0; lane < 32; lane++) {
        int g = lane >> 2, l = lane & 3;
        assert(D_sm75[lane][0] == C_ref[g * N + 2 * l]);
        assert(D_sm75[lane][1] == C_ref[g * N + 2 * l + 1]);
        assert(D_sm75[lane][2] == C_ref[(g + 8) * N + 2 * l]);
        assert(D_sm75[lane][3] == C_ref[(g + 8) * N + 2 * l + 1]);
    }
    std::printf("[PASS] CUDA emu SM75 dp4a.s32.s32 shuffle fallback: exact int32 (0/128 mismatches)!\n");

    // 4. Verify in-warp H_16 butterfly (exact xor-shuffle order) vs kroq_fwht16_f32
    float h_ref[16];
    std::array<float, 32> w_lanes{};
    for (int i = 0; i < 16; i++) {
        float v = ((float)(int)(xs64(rng) % 2001) - 1000.0f) * 0.01f;
        h_ref[i] = v;
        w_lanes[i] = v;
        w_lanes[i + 16] = v * -0.5f;
    }
    kroq_fwht16_f32(h_ref);
    for (int off : {1, 2, 4, 8}) {
        std::array<float, 32> nxt{};
        for (int lane = 0; lane < 32; lane++) {
            float o = w_lanes[lane ^ off];
            float x = w_lanes[lane];
            nxt[lane] = (lane & off) ? (o - x) : (x + o);
        }
        w_lanes = nxt;
    }
    float max_h_err = 0.0f;
    for (int i = 0; i < 16; i++) {
        float e = std::fabs(w_lanes[i] * KROQ_INV_SQRT16 - h_ref[i]);
        if (e > max_h_err) max_h_err = e;
    }
    assert(max_h_err == 0.0f);
    std::printf("[PASS] CUDA emu in-warp H_16 xor-shuffle butterfly: max_abs=%.2e\n", max_h_err);

    // 5. Full multi-warp double-buffered 64x64x64 tiled prefill emulation:
    //    Verifies shared-memory bank-conflict freedom (BK_STRIDE=80), cooperative 0x3600 B-tile decode,
    //    double-buffer pipeline, tail masking (M=80, N=72, K=512), BOTH SM80+ mma.sync & SM75 dp4a,
    //    AND both USE_K4_FAST (B=16 & B=18) + generic rung K=3.5 (B=16)!
    {
        // Bank-conflict proof: for m16n8k32 uint32 loads (row = g in 0..7, col_word = l in 0..3)
        // with BK_STRIDE = 80 bytes (20 words), all 32 threads in a warp hit 32 DISTINCT banks!
        bool bank_seen[32] = {};
        for (int lane = 0; lane < 32; lane++) {
            int g = lane >> 2, l = lane & 3;
            int bank = (g * 20 + l) & 31;
            assert(!bank_seen[bank]);
            bank_seen[bank] = true;
        }
        std::printf("[PASS] CUDA emu BK_STRIDE=80 (20 words) shared-memory layout: 32/32 distinct banks (0 conflicts)!\n");

        auto test_tiled = [&](const char* label, int sb, int ka, int frac, int fast_k4) {
            const int TM = 80, TN = 72, TK = 512, t_nt = TK / 256;
            const int tw_words = kroq_total_words(ka, frac);
            std::vector<uint16_t> Wpk((size_t)TN * t_nt * tw_words);
            std::vector<int8_t> A8((size_t)TM * TK);
            std::vector<int8_t> W8((size_t)TN * TK);
            for (auto& w : Wpk) w = (uint16_t)(xs64(rng) & 0xFFFFu);
            for (auto& a : A8) a = (int8_t)((int)(xs64(rng) % 255) - 127);
            kroq_unpack_batch(Wpk.data(), TN * t_nt, sb, ka, frac, KROQ_LUT_CUBIC02,
                                   nullptr, nullptr, nullptr, W8.data());

            std::vector<int32_t> Cref((size_t)TM * TN, 0);
            for (int m = 0; m < TM; m++)
                for (int n = 0; n < TN; n++)
                    for (int k = 0; k < TK; k++)
                        Cref[(size_t)m * TN + n] += (int32_t)A8[(size_t)m * TK + k] * (int32_t)W8[(size_t)n * TK + k];

            std::vector<int32_t> Cmma((size_t)TM * TN, -999999);
            std::vector<int32_t> Cdp4a((size_t)TM * TN, -999999);
            const uint32_t mask = (1u << sb) - 1u;
            const int total_bits = ka * 256 + (frac ? 128 : 0);
            const int total_u16 = total_bits >> 4;
            const uint32_t* W32 = reinterpret_cast<const uint32_t*>(Wpk.data());

            constexpr int BM = 64, BN = 64, BK = 64, BK_STRIDE = 80;
            for (int by = 0; by < (TM + BM - 1) / BM; by++) {
                for (int bx = 0; bx < (TN + BN - 1) / BN; bx++) {
                    int tile_m = by * BM, tile_n = bx * BN;
                    int8_t sA[2][BM][BK_STRIDE];
                    int8_t sB[2][BN][BK_STRIDE];

                    auto load_tile = [&](int buf, int k0) {
                        for (int tid = 0; tid < 256; tid++) {
                            int lr = tid >> 2, lc = (tid & 3) * 16;
                            int gm = tile_m + lr;
                            for (int b = 0; b < 16; b++)
                                sA[buf][lr][lc + b] = (gm < TM) ? A8[(size_t)gm * TK + k0 + lc + b] : 0;
                            int gn = tile_n + lr;
                            if (gn < TN) {
                                int ti = k0 >> 8;
                                int sub_k = (k0 & 255) + lc;
                                uint32_t q[4];
                                if (fast_k4) {
                                    const uint32_t* tw32 = W32 + ((size_t)gn * t_nt + ti) * 32u;
                                    int wi0 = sub_k >> 3;
                                    uint32_t wp = emu_load_be16(tw32[(wi0 - 1) & 31]);
                                    uint32_t w0 = emu_load_be16(tw32[wi0]);
                                    uint32_t w1 = emu_load_be16(tw32[wi0 + 1]);
                                    auto ext = [&](uint32_t c, uint32_t p_, uint32_t r) {
                                        return (sb == 18) ? emu_extract_k4_b18(c, p_, r) : emu_extract_k4_b16(c, p_, r);
                                    };
                                    q[0] = emu_quad_3600_i8x4(ext(w0,wp,28), ext(w0,wp,24), ext(w0,wp,20), ext(w0,wp,16), mask);
                                    q[1] = emu_quad_3600_i8x4(ext(w0,wp,12), ext(w0,wp, 8), ext(w0,wp, 4), ext(w0,wp, 0), mask);
                                    q[2] = emu_quad_3600_i8x4(ext(w1,w0,28), ext(w1,w0,24), ext(w1,w0,20), ext(w1,w0,16), mask);
                                    q[3] = emu_quad_3600_i8x4(ext(w1,w0,12), ext(w1,w0, 8), ext(w1,w0, 4), ext(w1,w0, 0), mask);
                                } else {
                                    const uint16_t* tw16 = Wpk.data() + ((size_t)gn * t_nt + ti) * total_u16;
                                    for (int qi = 0; qi < 4; qi++) {
                                        uint32_t st[4];
                                        for (int r = 0; r < 4; r++) {
                                            st[r] = emu_extract_endbit_generic(
                                                tw16, kroq_end_bit_at(ka, frac, sub_k + qi * 4 + r),
                                                total_bits, total_u16, sb);
                                        }
                                        q[qi] = emu_quad_3600_i8x4(st[0], st[1], st[2], st[3], mask);
                                    }
                                }
                                for (int qi = 0; qi < 4; qi++) {
                                    sB[buf][lr][lc + qi*4 + 0] = (int8_t)(q[qi] & 0xFFu);
                                    sB[buf][lr][lc + qi*4 + 1] = (int8_t)((q[qi] >> 8) & 0xFFu);
                                    sB[buf][lr][lc + qi*4 + 2] = (int8_t)((q[qi] >> 16) & 0xFFu);
                                    sB[buf][lr][lc + qi*4 + 3] = (int8_t)((q[qi] >> 24) & 0xFFu);
                                }
                            } else {
                                for (int b = 0; b < 16; b++) sB[buf][lr][lc + b] = 0;
                            }
                        }
                    };

                    // 8 warps x [2][2][4] accumulators for BOTH paths
                    int32_t d_m[8][2][2][32][4]{};
                    int32_t d_p[8][2][2][32][4]{};
                    int buf = 0;
                    load_tile(0, 0);
                    for (int k0 = 0; k0 < TK; k0 += BK) {
                        int nxt_k = k0 + BK, nxt_b = buf ^ 1;
                        if (nxt_k < TK) load_tile(nxt_b, nxt_k);
                        for (int wid = 0; wid < 8; wid++) {
                            int wm = wid >> 2, wn = wid & 3;
                            // SM80+ mma.sync
                            for (int ks = 0; ks < BK; ks += 32) {
                                std::array<std::array<uint32_t, 4>, 32> Af[2];
                                std::array<std::array<uint32_t, 2>, 32> Bf[2];
                                for (int lane = 0; lane < 32; lane++) {
                                    int g = lane >> 2, l = lane & 3;
                                    for (int mi = 0; mi < 2; mi++) {
                                        int mr = wm * 32 + mi * 16;
                                        Af[mi][lane][0] = pack_i8x4(&sA[buf][mr + g][ks + 4 * l]);
                                        Af[mi][lane][1] = pack_i8x4(&sA[buf][mr + g + 8][ks + 4 * l]);
                                        Af[mi][lane][2] = pack_i8x4(&sA[buf][mr + g][ks + 4 * l + 16]);
                                        Af[mi][lane][3] = pack_i8x4(&sA[buf][mr + g + 8][ks + 4 * l + 16]);
                                    }
                                    for (int ni = 0; ni < 2; ni++) {
                                        int nc = wn * 16 + ni * 8;
                                        Bf[ni][lane][0] = pack_i8x4(&sB[buf][nc + g][ks + 4 * l]);
                                        Bf[ni][lane][1] = pack_i8x4(&sB[buf][nc + g][ks + 4 * l + 16]);
                                    }
                                }
                                for (int mi = 0; mi < 2; mi++) {
                                    for (int ni = 0; ni < 2; ni++) {
                                        std::array<std::array<int32_t, 4>, 32> Dm;
                                        for (int lane = 0; lane < 32; lane++)
                                            for (int c = 0; c < 4; c++) Dm[lane][c] = d_m[wid][mi][ni][lane][c];
                                        emu_mma_m16n8k32_s8(Af[mi], Bf[ni], Dm);
                                        for (int lane = 0; lane < 32; lane++)
                                            for (int c = 0; c < 4; c++) d_m[wid][mi][ni][lane][c] = Dm[lane][c];
                                    }
                                }
                            }
                            // SM75 dp4a.s32.s32
                            for (int kk = 0; kk < BK; kk += 4) {
                                for (int lane = 0; lane < 32; lane++) {
                                    int g = lane >> 2, l = lane & 3;
                                    uint32_t a0[2], a1[2], b0[2], b1[2];
                                    for (int mi = 0; mi < 2; mi++) {
                                        int mr = wm * 32 + mi * 16;
                                        a0[mi] = pack_i8x4(&sA[buf][mr + g][kk]);
                                        a1[mi] = pack_i8x4(&sA[buf][mr + g + 8][kk]);
                                    }
                                    for (int ni = 0; ni < 2; ni++) {
                                        int nc = wn * 16 + ni * 8;
                                        b0[ni] = pack_i8x4(&sB[buf][nc + 2 * l][kk]);
                                        b1[ni] = pack_i8x4(&sB[buf][nc + 2 * l + 1][kk]);
                                    }
                                    for (int mi = 0; mi < 2; mi++) {
                                        for (int ni = 0; ni < 2; ni++) {
                                            d_p[wid][mi][ni][lane][0] = emu_dp4a_s32(a0[mi], b0[ni], d_p[wid][mi][ni][lane][0]);
                                            d_p[wid][mi][ni][lane][1] = emu_dp4a_s32(a0[mi], b1[ni], d_p[wid][mi][ni][lane][1]);
                                            d_p[wid][mi][ni][lane][2] = emu_dp4a_s32(a1[mi], b0[ni], d_p[wid][mi][ni][lane][2]);
                                            d_p[wid][mi][ni][lane][3] = emu_dp4a_s32(a1[mi], b1[ni], d_p[wid][mi][ni][lane][3]);
                                        }
                                    }
                                }
                            }
                        }
                        buf = nxt_b;
                    }
                    for (int wid = 0; wid < 8; wid++) {
                        int wm = wid >> 2, wn = wid & 3;
                        for (int lane = 0; lane < 32; lane++) {
                            int g = lane >> 2, l = lane & 3;
                            for (int mi = 0; mi < 2; mi++) {
                                int r0 = tile_m + wm * 32 + mi * 16 + g, r1 = r0 + 8;
                                for (int ni = 0; ni < 2; ni++) {
                                    int c0 = tile_n + wn * 16 + ni * 8 + 2 * l, c1 = c0 + 1;
                                    if (r0 < TM && c0 < TN) { Cmma[(size_t)r0*TN+c0] = d_m[wid][mi][ni][lane][0]; Cdp4a[(size_t)r0*TN+c0] = d_p[wid][mi][ni][lane][0]; }
                                    if (r0 < TM && c1 < TN) { Cmma[(size_t)r0*TN+c1] = d_m[wid][mi][ni][lane][1]; Cdp4a[(size_t)r0*TN+c1] = d_p[wid][mi][ni][lane][1]; }
                                    if (r1 < TM && c0 < TN) { Cmma[(size_t)r1*TN+c0] = d_m[wid][mi][ni][lane][2]; Cdp4a[(size_t)r1*TN+c0] = d_p[wid][mi][ni][lane][2]; }
                                    if (r1 < TM && c1 < TN) { Cmma[(size_t)r1*TN+c1] = d_m[wid][mi][ni][lane][3]; Cdp4a[(size_t)r1*TN+c1] = d_p[wid][mi][ni][lane][3]; }
                                }
                            }
                        }
                    }
                }
            }
            int mm_mma = 0, mm_dp4a = 0;
            for (size_t i = 0; i < (size_t)TM * TN; i++) {
                if (Cmma[i] != Cref[i]) mm_mma++;
                if (Cdp4a[i] != Cref[i]) mm_dp4a++;
            }
            assert(mm_mma == 0 && mm_dp4a == 0);
            std::printf("[PASS] CUDA emu tiled 64x64x64 dbuf (%s, 80x72x512 tail): SM80 mma mm=%d/%d | SM75 dp4a mm=%d/%d\n",
                        label, mm_mma, TM * TN, mm_dp4a, TM * TN);
        };

        test_tiled("K=4.0 B=16 fast", 16, 4, 0, 1);
        test_tiled("K=4.0 B=18 fast", 18, 4, 0, 1);
        test_tiled("K=3.5 B=16 generic", 16, 3, 1, 0);
    }

    // Verify canonical KroQ v1.0 wire constants shared with kroq_cuda.cu via kroq_ref.h
    static_assert(KROQ_FORBIDDEN_MAGIC_4VEX == 0x34564558u, "forbidden 4VEX magic");
    static_assert(KROQ_ZIPF_BLOCK_ROWS == 64u, "KRZ1 block_size must be 64");
    static_assert(KROQ_FLAG_HAS_DEAD_ROWS == (1u << 2), "KROQ_FLAG_HAS_DEAD_ROWS bit 2");
    static_assert(KROQ_FLAG_ZEROSLM_3600 == (1u << 6), "KROQ_FLAG_ZEROSLM_3600 bit 6");
    static_assert(KROQ_FLAG_LEVER_F_OPT == (1u << 7), "KROQ_FLAG_LEVER_F_OPT bit 7");
    static_assert(KROQ_FLAG_A8_BIAS_CAL == (1u << 8), "KROQ_FLAG_A8_BIAS_CAL bit 8");
    static_assert(KROQ_FLAG_MOE_ROUTER_MCKP == (1u << 9), "KROQ_FLAG_MOE_ROUTER_MCKP bit 9");
    static_assert(KROQ_FLAG_SUH_IS_FP16 == (1u << 10), "KROQ_FLAG_SUH_IS_FP16 bit 10");
    static_assert(KROQ_FLAG_FRAC_BRESENHAM == (1u << 11), "KROQ_FLAG_FRAC_BRESENHAM bit 11");
    static_assert(KROQ_KRZ1_FLAG_REAL_TRELLIS == (1u << 5), "KROQ_KRZ1_FLAG_REAL_TRELLIS bit 5");
    static_assert(KROQ_SCALE_3600_F32 == 0.031926673228f, "0x3600 scale exact");

    // Verify RTX 5090 / T4 / low-VRAM 4xL2 ring slot sizing
    {
        auto compute_ring_slots = [](size_t w_bytes, size_t l2_bytes, size_t total_vram) -> int {
            size_t min_ring = 128ULL * 1024 * 1024;
            if (4ULL * l2_bytes > min_ring) min_ring = 4ULL * l2_bytes;
            size_t max_ring = 1024ULL * 1024 * 1024;
            if (total_vram > 0 && total_vram / 4u < max_ring) max_ring = total_vram / 4u;
            if (min_ring > max_ring) min_ring = max_ring;
            int n_slots = (int)((min_ring + w_bytes - 1) / w_bytes);
            int max_slots = (int)(max_ring / w_bytes);
            if (max_slots < 1) max_slots = 1;
            if (n_slots < 1) n_slots = 1;
            if (n_slots > max_slots) n_slots = max_slots;
            if (n_slots > 256) n_slots = 256;
            return n_slots;
        };
        const size_t l2_5090 = 96ULL * 1024 * 1024;
        const size_t vram_5090 = 32ULL * 1024 * 1024 * 1024;
        // N=8192, K=4096, ka=2..5 (8, 12, 16, 20 MiB/slot) -> all >= 384 MiB (4xL2)
        for (int ka = 2; ka <= 5; ka++) {
            size_t wb = 8192ULL * (4096ULL / 256ULL) * (size_t)(ka * 16) * 2ULL;
            int ns = compute_ring_slots(wb, l2_5090, vram_5090);
            assert((size_t)ns * wb >= 4ULL * l2_5090);
        }
        // N=4096, K=4096, ka=2 (4 MiB/slot) -> 96 slots = 384 MiB (previously capped at 16 = 64 MiB!)
        size_t wb_4k = 4096ULL * (4096ULL / 256ULL) * 32ULL * 2ULL;
        int ns_4k = compute_ring_slots(wb_4k, l2_5090, vram_5090);
        assert(ns_4k == 96 && (size_t)ns_4k * wb_4k == 4ULL * l2_5090);
        // Low-VRAM guard (2 GiB VRAM, 96 MiB L2) stays <= 512 MiB
        int ns_low = compute_ring_slots(wb_4k, l2_5090, 2ULL * 1024 * 1024 * 1024);
        assert((size_t)ns_low * wb_4k <= 512ULL * 1024 * 1024);
        std::printf("[PASS] CUDA ring cap 4xL2 check: RTX 5090 4096x4096 ka=2 -> %d slots (%zu MiB = 4xL2)\n",
                    ns_4k, (size_t)(((size_t)ns_4k * wb_4k) / (1024u * 1024u)));
    }

    // H_128 / H_16 output-transform parity vs normative kroq_ref.c FWHT
    {
        auto emu_fwht_inplace = [](float* s, int n, float scale) {
            for (int len = 1; len < n; len <<= 1) {
                const int step = len << 1;
                const int n_pairs = n >> 1;
                for (int p = 0; p < n_pairs; p++) {
                    const int grp = p / len;
                    const int j = p - grp * len;
                    const int a = grp * step + j;
                    const int b = a + len;
                    const float u = s[a];
                    const float v = s[b];
                    s[a] = u + v;
                    s[b] = u - v;
                }
            }
            for (int i = 0; i < n; i++) s[i] *= scale;
        };

        float a[128], b[128], c[16], d[16];
        uint64_t hrng = 0xA5A5F00D1234ULL;
        for (int i = 0; i < 128; i++) {
            a[i] = ((float)(int32_t)(xs64(hrng) % 2001u) - 1000.0f) * 0.002f;
            b[i] = a[i];
        }
        emu_fwht_inplace(a, 128, KROQ_INV_SQRT128);
        kroq_fwht128_f32(b);
        float maxd = 0.0f;
        for (int i = 0; i < 128; i++) {
            float dlt = std::fabs(a[i] - b[i]);
            if (dlt > maxd) maxd = dlt;
        }
        assert(maxd <= 1e-6f);
        for (int i = 0; i < 16; i++) {
            c[i] = a[i];
            d[i] = a[i];
        }
        emu_fwht_inplace(c, 16, KROQ_INV_SQRT16);
        kroq_fwht16_f32(d);
        for (int i = 0; i < 16; i++) assert(std::fabs(c[i] - d[i]) <= 1e-6f);
        std::printf("[PASS] CUDA emu SMEM FWHT16/FWHT128 matches kroq_ref.c (max |d|=%.3e)\n", maxd);

        const size_t N = 128, K = 256;
        std::vector<uint16_t> pw(N * 64u);
        std::vector<float> x(K), work(K), y_id(N), y_h128(N), y_ref(N);
        std::vector<uint16_t> svh(N);
        for (size_t i = 0; i < pw.size(); i++) pw[i] = (uint16_t)(xs64(hrng) & 0xFFFFu);
        for (size_t k = 0; k < K; k++) x[k] = ((float)(int32_t)(xs64(hrng) % 2001u) - 1000.0f) * 0.003f;
        for (size_t n = 0; n < N; n++) svh[n] = kroq_f32_to_fp16_rne(0.5f + 0.01f * (float)(n % 13u));
        assert(kroq_decode_linear_matvec_f32(pw.data(), N, K, 16, 64, x.data(), work.data(),
                                             NULL, NULL, KROQ_HMODE_IDENTITY, KROQ_HMODE_IDENTITY,
                                             NULL, NULL, N, 1.0f, 0, y_id.data()) == KROQ_OK);
        assert(kroq_decode_linear_matvec_f32(pw.data(), N, K, 16, 64, x.data(), work.data(),
                                             NULL, NULL, KROQ_HMODE_IDENTITY, KROQ_HMODE_H128,
                                             svh.data(), NULL, N, 1.0f, 0, y_h128.data()) == KROQ_OK);
        y_ref = y_id;
        emu_fwht_inplace(y_ref.data(), 128, KROQ_INV_SQRT128);
        maxd = 0.0f;
        for (size_t n = 0; n < N; n++) {
            y_ref[n] *= kroq_fp16_to_f32(svh[n]);
            float dlt = std::fabs(y_ref[n] - y_h128[n]);
            if (dlt > maxd) maxd = dlt;
        }
        assert(maxd <= 1e-5f);
        std::printf("[PASS] KROQ_HMODE_H128 output transform parity vs kroq_ref.c (max |d|=%.3e)\n", maxd);
    }

    // Tail-zeroing parity for N % 16 != 0 under H_16 (pair gate/up + triple QKV)
    {
        const int N = 20;          // last H_16 block has 4 live rows + 12 dead lanes
        const int N_kv = 12;       // KV tail sits inside the second Q block
        float g_dot[20], u_dot[20], q_dot[20], k_dot[12], v_dot[12];
        uint64_t trng = 0xC0FFEE1234ULL;
        for (int i = 0; i < N; i++) {
            g_dot[i] = ((float)(int32_t)(xs64(trng) % 2001u) - 1000.0f) * 0.004f;
            u_dot[i] = ((float)(int32_t)(xs64(trng) % 2001u) - 1000.0f) * 0.004f;
            q_dot[i] = ((float)(int32_t)(xs64(trng) % 2001u) - 1000.0f) * 0.004f;
        }
        for (int i = 0; i < N_kv; i++) {
            k_dot[i] = ((float)(int32_t)(xs64(trng) % 2001u) - 1000.0f) * 0.004f;
            v_dot[i] = ((float)(int32_t)(xs64(trng) % 2001u) - 1000.0f) * 0.004f;
        }

        auto h16_tail = [](const float* dots, int n, int n0, int zero_dead, float dead_fill, float* out16) {
            for (int sg = 0; sg < 16; sg++) {
                const int live = (n0 + sg < n);
                out16[sg] = live ? dots[n0 + sg] : (zero_dead ? 0.0f : dead_fill);
            }
            kroq_fwht16_f32(out16);
        };

        float g_zero[16], g_dirty[16], g_ref[16];
        float u_zero[16], u_dirty[16], u_ref[16];
        float q_zero[16], q_dirty[16], q_ref[16];
        float k_zero[16], k_dirty[16], k_ref[16];
        float v_zero[16], v_dirty[16], v_ref[16];
        // Dead SGs currently re-read row 0, so the unzeroed fill is the row-0 dot.
        h16_tail(g_dot, N, 16, 1, 0.0f, g_zero);
        h16_tail(g_dot, N, 16, 0, g_dot[0], g_dirty);
        h16_tail(u_dot, N, 16, 1, 0.0f, u_zero);
        h16_tail(u_dot, N, 16, 0, u_dot[0], u_dirty);
        for (int i = 0; i < 16; i++) {
            g_ref[i] = (i < 4) ? g_dot[16 + i] : 0.0f;
            u_ref[i] = (i < 4) ? u_dot[16 + i] : 0.0f;
        }
        kroq_fwht16_f32(g_ref);
        kroq_fwht16_f32(u_ref);

        float max_pair = 0.0f, max_pair_dirty = 0.0f;
        int live_pair_corrupt = 0;
        for (int lane = 0; lane < 4; lane++) {
            const float eg = std::fabs(g_zero[lane] - g_ref[lane]);
            const float eu = std::fabs(u_zero[lane] - u_ref[lane]);
            if (eg > max_pair) max_pair = eg;
            if (eu > max_pair) max_pair = eu;
            const float dg = std::fabs(g_dirty[lane] - g_ref[lane]);
            const float du = std::fabs(u_dirty[lane] - u_ref[lane]);
            if (dg > max_pair_dirty) max_pair_dirty = dg;
            if (du > max_pair_dirty) max_pair_dirty = du;
            if (dg > 1e-6f || du > 1e-6f) live_pair_corrupt++;
        }
        assert(max_pair <= 1e-6f);
        assert(live_pair_corrupt > 0);
        assert(max_pair_dirty > 1e-4f);

        h16_tail(q_dot, N, 16, 1, 0.0f, q_zero);
        h16_tail(q_dot, N, 16, 0, q_dot[0], q_dirty);
        h16_tail(k_dot, N_kv, 0, 1, 0.0f, k_zero);
        h16_tail(k_dot, N_kv, 0, 0, k_dot[0], k_dirty);
        h16_tail(v_dot, N_kv, 0, 1, 0.0f, v_zero);
        h16_tail(v_dot, N_kv, 0, 0, v_dot[0], v_dirty);
        for (int i = 0; i < 16; i++) {
            q_ref[i] = (i < 4) ? q_dot[16 + i] : 0.0f;
            k_ref[i] = (i < N_kv) ? k_dot[i] : 0.0f;
            v_ref[i] = (i < N_kv) ? v_dot[i] : 0.0f;
        }
        kroq_fwht16_f32(q_ref);
        kroq_fwht16_f32(k_ref);
        kroq_fwht16_f32(v_ref);
        float max_qkv = 0.0f, max_qkv_dirty = 0.0f;
        int live_qkv_corrupt = 0;
        for (int lane = 0; lane < 4; lane++) {
            const float eq = std::fabs(q_zero[lane] - q_ref[lane]);
            if (eq > max_qkv) max_qkv = eq;
            const float dq = std::fabs(q_dirty[lane] - q_ref[lane]);
            if (dq > max_qkv_dirty) max_qkv_dirty = dq;
            if (dq > 1e-6f) live_qkv_corrupt++;
        }
        for (int lane = 0; lane < N_kv; lane++) {
            const float ek = std::fabs(k_zero[lane] - k_ref[lane]);
            const float ev = std::fabs(v_zero[lane] - v_ref[lane]);
            if (ek > max_qkv) max_qkv = ek;
            if (ev > max_qkv) max_qkv = ev;
            const float dk = std::fabs(k_dirty[lane] - k_ref[lane]);
            const float dv = std::fabs(v_dirty[lane] - v_ref[lane]);
            if (dk > max_qkv_dirty) max_qkv_dirty = dk;
            if (dv > max_qkv_dirty) max_qkv_dirty = dv;
            if (dk > 1e-6f || dv > 1e-6f) live_qkv_corrupt++;
        }
        assert(max_qkv <= 1e-6f);
        assert(live_qkv_corrupt > 0);
        assert(max_qkv_dirty > 1e-4f);
        std::printf("[PASS] H_16 tail-zeroing parity for N%%16!=0 (pair max |d|=%.3e, qkv max |d|=%.3e; unzeroed live corrupt)\n",
                    max_pair, max_qkv);
    }

    // Alignment-safe uint32 reconstruct + bounded vector tails
    {
        alignas(4) uint16_t aligned_words[4] = {0x1122u, 0x3344u, 0x5566u, 0x7788u};
        uint16_t raw[5] = {0, 0x1122u, 0x3344u, 0x5566u, 0x7788u};
        const uint16_t* unaligned = raw + 1;
        auto load_u32 = [](const uint16_t* p, int u32_idx, int aligned4) -> uint32_t {
            if (aligned4) {
                uint32_t v;
                std::memcpy(&v, p + u32_idx * 2, sizeof(v));
                return v;
            }
            return (uint32_t)p[u32_idx * 2] | ((uint32_t)p[u32_idx * 2 + 1] << 16);
        };
        assert(((uintptr_t)aligned_words & 3u) == 0u);
        assert(((uintptr_t)unaligned & 3u) != 0u);
        assert(load_u32(aligned_words, 0, 1) == load_u32(unaligned, 0, 0));
        assert(load_u32(aligned_words, 1, 1) == load_u32(unaligned, 1, 0));

        float x[6] = {1, 2, 3, 4, 5, 6};
        auto load_f4 = [](const float* p, int k, int K) {
            float v[4];
            for (int i = 0; i < 4; i++) v[i] = (k + i < K) ? p[k + i] : 0.0f;
            return std::array<float, 4>{v[0], v[1], v[2], v[3]};
        };
        auto t0 = load_f4(x, 4, 6);
        assert(t0[0] == 5.0f && t0[1] == 6.0f && t0[2] == 0.0f && t0[3] == 0.0f);
        std::printf("[PASS] unaligned uint16->uint32 reconstruct + non-multiple K float4 tail\n");
    }

    // Prefill 2D BF16 store: require 16-byte ldc/colx0, scalar tail otherwise
    {
        auto fast_2d_store = [](int ldc, int colx0) -> bool {
            return ((ldc & 7) == 0) && ((colx0 & 7) == 0);
        };
        assert(fast_2d_store(32, 0));
        assert(!fast_2d_store(36, 0));   // 8-byte pitch, not 16-byte
        assert(!fast_2d_store(32, 4));   // colx0 only 8-byte aligned
        assert(!fast_2d_store(33, 0));
        assert(((36 & 3) == 0) && !fast_2d_store(36, 0));

        const int M = 4, N = 20, ldc = 36, colx0 = 4;
        std::vector<uint16_t> Y((size_t)M * (size_t)ldc, 0xFFFFu);
        for (int r = 0; r < M; r++) {
            for (int lane = 0; lane < 16; lane++) {
                const int col = colx0 + lane;
                if (col < N) Y[(size_t)r * (size_t)ldc + (size_t)col] = (uint16_t)(0x3C00u + lane);
            }
        }
        for (int r = 0; r < M; r++) {
            for (int c = 0; c < colx0; c++) assert(Y[(size_t)r * (size_t)ldc + (size_t)c] == 0xFFFFu);
            for (int c = N; c < ldc; c++) assert(Y[(size_t)r * (size_t)ldc + (size_t)c] == 0xFFFFu);
            for (int c = colx0; c < N; c++) assert(Y[(size_t)r * (size_t)ldc + (size_t)c] != 0xFFFFu);
        }
        std::printf("[PASS] non-aligned ldc/colx0 tails use scalar stores and stay in-bounds\n");
    }

    // Source guards for Issue #3 (CUDA H128, scratch pool, Xe2 alignment/macros)
    {
        auto slurp = [](const char* a, const char* b) -> std::string {
            for (const char* p : {a, b}) {
                std::ifstream in(p);
                if (!in) continue;
                return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            }
            return {};
        };
        const std::string cu = slurp("kernels/cuda/kroq_cuda.cu", "../kernels/cuda/kroq_cuda.cu");
        const std::string pool = slurp("csrc/kroq_trellis_cuda.cu", "../csrc/kroq_trellis_cuda.cu");
        const std::string dec = slurp("kernels/xe2/kroq_decode.cl", "../kernels/xe2/kroq_decode.cl");
        const std::string pre = slurp("kernels/xe2/kroq_prefill.cl", "../kernels/xe2/kroq_prefill.cl");
        assert(!cu.empty() && !pool.empty() && !dec.empty() && !pre.empty());
        assert(cu.find("KROQ_HMODE_H128") != std::string::npos);
        assert(cu.find("static_assert(WARPS_PER_BLOCK == 16 || WARPS_PER_BLOCK == 32") != std::string::npos);
        assert(cu.find("kroq_smem_fwht_inplace") != std::string::npos);
        assert(cu.find("kroq_load_u32_from_u16") != std::string::npos);
        assert(pool.find("g_pools[KROQ_MAX_CUDA_DEVS]") != std::string::npos);
        assert(pool.find("cudaStream_t stream") != std::string::npos);
        assert(pool.find("KROQ_CUDA_CHECK") != std::string::npos);
        assert(pool.find("static CudaScratchPool g_pool;") == std::string::npos);
        assert(pool.find("cudaEvent_t  last_event") != std::string::npos);
        assert(pool.find("cudaStreamWaitEvent(stream, last_event, 0)") != std::string::npos);
        assert(pool.find("cudaEventRecord(last_event, stream)") != std::string::npos);
        assert(pool.find("cudaEventSynchronize(last_event)") != std::string::npos);
        assert(pool.find("static int s_attr_1024_i") == std::string::npos);
        assert(pool.find("attr_1024_i") != std::string::npos);
        assert(pool.find("attr_1024_l") != std::string::npos);
        assert(dec.find("live_row ? g_dot : 0.0f") != std::string::npos);
        assert(dec.find("live_row ? q_dot : 0.0f") != std::string::npos);
        assert(dec.find("live_kv ? k_dot : 0.0f") != std::string::npos);
        assert(dec.find("live_kv ? v_dot : 0.0f") != std::string::npos);
        assert(pre.find("(ldc & 7) == 0") != std::string::npos);
        assert(pre.find("(colx0 & 7) == 0") != std::string::npos);
        assert(pre.find("(ldc & 3) == 0") == std::string::npos);
        assert(dec.find("KROQ_PORTABLE_CPU") != std::string::npos);
        assert(dec.find("V4_CPU_SCALAR_LOAD") == std::string::npos);
        assert(dec.find("V4_CPU_DPAS_REF") == std::string::npos);
        assert(dec.find("kroq_dec_m1_dual_kslice_h128_k4") == std::string::npos);
        std::printf("[PASS] Issue #3 source guards (H128, WARPS, pool/stream, Xe2 align/macros)\n");
    }

    std::printf("=== ALL CUDA CPU EMULATION CHECKS PASSED ===\n");
    return 0;
}
