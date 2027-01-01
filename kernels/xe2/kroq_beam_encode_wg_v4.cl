// SPDX-License-Identifier: Apache-2.0
// kroq_beam_encode_wg_v4.cl (v4.1): 2-pass circular tail-biting + V4.1 kt>=5 Packed-Key Top-4 OpenCL Xe2 workgroup-beam
// KroQ 16-bit circular trellis encoder:
//   - Native sub-1.5 bpw (n16 in [12..96], kt in [0..6]) + opt-in kt=0 step-salt
//   - 3-barrier fused subgroup-prefix histogram + sub_group_ballot (K=256/512)
//   - Exact FP16 cubic02 Pass 1+2 with magic 1024.0h bit-pack (0-ULP FP32 Pass 3/decode)
//   - Single-buffered l_beam + aliased l_st/l_dA/l_dB (14.5 KB SLM @ K=256 -> 8 WGs/Xe-core)
//   - Vectorized uint SLM-batched backpointer ring flush (BP_SLM_BATCH=16 @ K=256, 8 @ K=512/1024)
//   - Specialized k4 (n16=64) and k3 (n16=48) kernels for K=256 and K=512, 0-SPILL across all 9 AOT bins.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#ifndef K_BEAM
#define K_BEAM 256
#endif
#ifndef USE_INLINE_CB
#define USE_INLINE_CB 2
#endif
#ifndef KROQ_ALPHA_F
#define KROQ_ALPHA_F 1.25f
#endif

#define LWS (K_BEAM / 2)
#define NSG (LWS / 16)
#define KROQ_TILE_LEN 256
#define KROQ_SCALE_3600_F32 0.031926673228f
#define KROQ_MUL1_MULT 0x83DCD12Du

#if K_BEAM == 256
    #define BP_SLM_BATCH 16
    #define USE_FUSED_HIST 1
    #define HIST_LEN 256
#elif K_BEAM == 512
    #define BP_SLM_BATCH 8
    #define USE_FUSED_HIST 1
    #define HIST_LEN 512
#else /* K_BEAM == 1024 */
    #define BP_SLM_BATCH 8
    #define USE_FUSED_HIST 0
    #define HIST_LEN 256
#endif

inline int step_kt_n16(int n16, int t) {
    const int ka = n16 >> 4;
    const int p = n16 & 15;
    const int j = t & 15;
    return ka + ((((j + 1) * p) >> 4) - ((j * p) >> 4));
}

inline int end_bit_n16(int n16, int t) {
    const int ka = n16 >> 4;
    const int p = n16 & 15;
    return (t + 1) * ka + (t >> 4) * p + ((((t & 15) + 1) * p) >> 4);
}

inline ushort kroq_salt_state(uint s, int t, int kt, int step_salt) {
    return (ushort)((step_salt != 0 && kt == 0)
                    ? ((s ^ (((uint)t * 0x9E37u) & 0xFFFFu)) & 0xFFFFu)
                    : (s & 0xFFFFu));
}

inline float kroq_cb3600_from_pp(uint pp) {
    const uint bsum = dot_acc_sat_4x8packed_uu_uint(pp, 0x01010101u, 0x6400u);
    const half bh = as_half((ushort)bsum);
    const half ch = as_half((ushort)0x1EEEu);
    const half dh = as_half((ushort)0xC931u);
    const half tt = fma(bh, ch, dh);
    const half t2 = tt * tt;
    const half c1 = as_half((ushort)0x08BFu);
    const half c0 = as_half((ushort)0x1F6Cu);
    const half bias = as_half((ushort)0x3600u);
    const half y = fma(tt, fma(c1, t2, c0), bias);
    int q = (int)(as_ushort(y) & 0x00FFu);
    if (q >= 128) q -= 256;
    return (float)q * KROQ_SCALE_3600_F32;
}
inline float kroq_cb3600_f32(ushort s) { return kroq_cb3600_from_pp((uint)s * KROQ_MUL1_MULT); }

inline half kroq_cb_cubic02_h_pp(uint pp) {
    const uint bsum = dot_acc_sat_4x8packed_uu_uint(pp, 0x01010101u, 0x6400u);
    const half bh = as_half((ushort)bsum);
    const half ch = as_half((ushort)0x1EEEu);
    const half dh = as_half((ushort)0xC931u);
    const half tt = fma(bh, ch, dh);
    const half t2 = tt * tt;
    const half c1 = as_half((ushort)0x24D9u);
    const half c0 = as_half((ushort)0x3B95u);
    return tt * fma(c1, t2, c0);
}
inline float kroq_cb_cubic02_from_pp(uint pp) { return (float)kroq_cb_cubic02_h_pp(pp); }
inline float kroq_cb_cubic02_f32(ushort s) { return (float)kroq_cb_cubic02_h_pp((uint)s * KROQ_MUL1_MULT); }
inline float kroq_cb_lut_f32(ushort s, __global const float* restrict lut) { return lut[(uint)s]; }

inline uint _sum4(uint4 v) { return (v.x + v.y) + (v.z + v.w); }
inline float min2f(float a, float b) { return fmin(a, b); }
inline float min4f(float a, float b, float c, float d) { return fmin(fmin(a, b), fmin(c, d)); }
inline half min2h(half a, half b) { return fmin(a, b); }
inline half min4h(half a, half b, half c, half d) { return fmin(fmin(a, b), fmin(c, d)); }

inline uint swar8_notmax(uint b_word) {
    const uint e = b_word & 0x0F0F0F0Fu;
    const uint o = (b_word >> 4) & 0x0F0F0F0Fu;
    const uint ge_e = (e + 0x01010101u) & 0x10101010u;
    const uint lt_e = (ge_e ^ 0x10101010u) >> 4;
    const uint ge_o = (o + 0x01010101u) & 0x10101010u;
    const uint lt_o = (ge_o ^ 0x10101010u) >> 4;
    return dot_acc_sat_4x8packed_uu_uint(lt_o, 0x80200802u,
           dot_acc_sat_4x8packed_uu_uint(lt_e, 0x40100401u, 0u));
}

inline uint2 swar8_lt_eq_nomask(uint b_word, uint tau) {
    const uint T4 = tau * 0x01010101u;
    const uint e = b_word & 0x0F0F0F0Fu;
    const uint o = (b_word >> 4) & 0x0F0F0F0Fu;
    const uint ge_e = (e + 0x10101010u - T4) & 0x10101010u;
    const uint gt_e = (e + 0x0F0F0F0Fu - T4) & 0x10101010u;
    const uint lt_e = (ge_e ^ 0x10101010u) >> 4;
    const uint eq_e = (ge_e & ~gt_e) >> 4;
    const uint ge_o = (o + 0x10101010u - T4) & 0x10101010u;
    const uint gt_o = (o + 0x0F0F0F0Fu - T4) & 0x10101010u;
    const uint lt_o = (ge_o ^ 0x10101010u) >> 4;
    const uint eq_o = (ge_o & ~gt_o) >> 4;
    const uint mlt = dot_acc_sat_4x8packed_uu_uint(lt_o, 0x80200802u,
                     dot_acc_sat_4x8packed_uu_uint(lt_e, 0x40100401u, 0u));
    const uint meq = dot_acc_sat_4x8packed_uu_uint(eq_o, 0x80200802u,
                     dot_acc_sat_4x8packed_uu_uint(eq_e, 0x40100401u, 0u));
    return (uint2)(mlt, meq);
}

// V4.1 Breakthrough: 7-op branchless insertion of packed uint key into sorted (k0 <= k1 <= k2 <= k3)
// For FP16 (USE_FP16_P1==1): key = as_uint((ushort2)((ushort)d, as_ushort(fabs(cb - x_h))))
// For FP32 (USE_FP16_P1==0): key = (as_uint(fabs(cb - x)) & 0xFFFFFFC0u) | d
#define INSERT_KEY_TOP4(key, k0, k1, k2, k3) do { \
    const uint _m3 = min((key), (k3)); \
    const uint _m2 = min(_m3, (k2)); (k3) = max(_m3, (k2)); \
    const uint _m1 = min(_m2, (k1)); (k2) = max(_m2, (k1)); \
    const uint _m0 = min(_m1, (k0)); (k1) = max(_m1, (k0)); \
    (k0) = _m0; \
} while (0)

// V4.1 Top-4 Pass 1+2 macro for kt in {5, 6} (D in {32, 64})
// Schedules live ranges so cAB[8] dies at PACK8_* BEFORE barrier & KROQ_GET_TAU_AND_PREFIX (0-SPILL across K=256/512/1024!)
#if USE_FP16_P1
    #define DO_PASS12_TOP4(D_BOUND, UNROLL_STR, GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        const half x_h = (half)xt_val, pcA_h = (half)pcA, pcB_h = (half)pcB; \
        half cAB[8]; \
        uint dA_pk, dB_pk; \
        { \
            uint k0 = 0xFFFFFFFFu, k1 = 0xFFFFFFFFu, k2 = 0xFFFFFFFFu, k3 = 0xFFFFFFFFu; \
            uint pp = baseA * KROQ_MUL1_MULT; \
            _Pragma(UNROLL_STR) \
            for (uint _d = 0u; _d < (uint)(D_BOUND); ++_d) { \
                const half _ad = fabs(kroq_cb_cubic02_h_pp(pp) - x_h); \
                const uint _key = as_uint((ushort2)((ushort)_d, as_ushort(_ad))); \
                INSERT_KEY_TOP4(_key, k0, k1, k2, k3); \
                pp += KROQ_MUL1_MULT; \
            } \
            const half _a0 = as_half((ushort)(k0 >> 16)), _a1 = as_half((ushort)(k1 >> 16)); \
            const half _a2 = as_half((ushort)(k2 >> 16)), _a3 = as_half((ushort)(k3 >> 16)); \
            cAB[0] = fma(_a0, _a0, pcA_h); cAB[1] = fma(_a1, _a1, pcA_h); \
            cAB[2] = fma(_a2, _a2, pcA_h); cAB[3] = fma(_a3, _a3, pcA_h); \
            dA_pk = (k0 & 0x3Fu) | ((k1 & 0x3Fu) << 6) | ((k2 & 0x3Fu) << 12) | ((k3 & 0x3Fu) << 18); \
        } \
        { \
            uint k0 = 0xFFFFFFFFu, k1 = 0xFFFFFFFFu, k2 = 0xFFFFFFFFu, k3 = 0xFFFFFFFFu; \
            uint pp = baseB * KROQ_MUL1_MULT; \
            _Pragma(UNROLL_STR) \
            for (uint _d = 0u; _d < (uint)(D_BOUND); ++_d) { \
                const half _ad = fabs(kroq_cb_cubic02_h_pp(pp) - x_h); \
                const uint _key = as_uint((ushort2)((ushort)_d, as_ushort(_ad))); \
                INSERT_KEY_TOP4(_key, k0, k1, k2, k3); \
                pp += KROQ_MUL1_MULT; \
            } \
            const half _a0 = as_half((ushort)(k0 >> 16)), _a1 = as_half((ushort)(k1 >> 16)); \
            const half _a2 = as_half((ushort)(k2 >> 16)), _a3 = as_half((ushort)(k3 >> 16)); \
            cAB[4] = fma(_a0, _a0, pcB_h); cAB[5] = fma(_a1, _a1, pcB_h); \
            cAB[6] = fma(_a2, _a2, pcB_h); cAB[7] = fma(_a3, _a3, pcB_h); \
            dB_pk = (k0 & 0x3Fu) | ((k1 & 0x3Fu) << 6) | ((k2 & 0x3Fu) << 12) | ((k3 & 0x3Fu) << 18); \
        } \
        const float lminA = (float)cAB[0]; \
        const float lminB = (float)cAB[4]; \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        const half inv_h = (half)inv_span1, neg_h = (half)neg_gmin_inv1; \
        uint bAB; \
        PACK8_H(cAB, 0, bAB); \
        const float x_sq = xt_val * xt_val; \
        const float GMIN_ADJ_OUT = gmin - x_sq; \
        const float LMAX_CMP_OUT = lmax - x_sq;
#else
    #define DO_PASS12_TOP4(D_BOUND, UNROLL_STR, GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        float cAB[8]; \
        uint dA_pk, dB_pk; \
        { \
            uint k0 = 0xFFFFFFFFu, k1 = 0xFFFFFFFFu, k2 = 0xFFFFFFFFu, k3 = 0xFFFFFFFFu; \
            uint pp = baseA * KROQ_MUL1_MULT; \
            _Pragma("unroll 1") \
            for (uint _d = 0u; _d < (uint)(D_BOUND); ++_d) { \
                const float _ad = fabs(KROQ_CB_PP(baseA | _d, pp) - xt_val); \
                const uint _key = (as_uint(_ad) & 0xFFFFFFC0u) | _d; \
                INSERT_KEY_TOP4(_key, k0, k1, k2, k3); \
                pp += KROQ_MUL1_MULT; \
            } \
            dA_pk = (k0 & 0x3Fu) | ((k1 & 0x3Fu) << 6) | ((k2 & 0x3Fu) << 12) | ((k3 & 0x3Fu) << 18); \
            { const float _cb = KROQ_CB(baseA | (k0 & 0x3Fu)); cAB[0] = fma(_cb, _cb + neg2, pcA); } \
            { const float _cb = KROQ_CB(baseA | (k1 & 0x3Fu)); cAB[1] = fma(_cb, _cb + neg2, pcA); } \
            { const float _cb = KROQ_CB(baseA | (k2 & 0x3Fu)); cAB[2] = fma(_cb, _cb + neg2, pcA); } \
            { const float _cb = KROQ_CB(baseA | (k3 & 0x3Fu)); cAB[3] = fma(_cb, _cb + neg2, pcA); } \
        } \
        { \
            uint k0 = 0xFFFFFFFFu, k1 = 0xFFFFFFFFu, k2 = 0xFFFFFFFFu, k3 = 0xFFFFFFFFu; \
            uint pp = baseB * KROQ_MUL1_MULT; \
            _Pragma("unroll 1") \
            for (uint _d = 0u; _d < (uint)(D_BOUND); ++_d) { \
                const float _ad = fabs(KROQ_CB_PP(baseB | _d, pp) - xt_val); \
                const uint _key = (as_uint(_ad) & 0xFFFFFFC0u) | _d; \
                INSERT_KEY_TOP4(_key, k0, k1, k2, k3); \
                pp += KROQ_MUL1_MULT; \
            } \
            dB_pk = (k0 & 0x3Fu) | ((k1 & 0x3Fu) << 6) | ((k2 & 0x3Fu) << 12) | ((k3 & 0x3Fu) << 18); \
            { const float _cb = KROQ_CB(baseB | (k0 & 0x3Fu)); cAB[4] = fma(_cb, _cb + neg2, pcB); } \
            { const float _cb = KROQ_CB(baseB | (k1 & 0x3Fu)); cAB[5] = fma(_cb, _cb + neg2, pcB); } \
            { const float _cb = KROQ_CB(baseB | (k2 & 0x3Fu)); cAB[6] = fma(_cb, _cb + neg2, pcB); } \
            { const float _cb = KROQ_CB(baseB | (k3 & 0x3Fu)); cAB[7] = fma(_cb, _cb + neg2, pcB); } \
        } \
        const float lminA = min4f(cAB[0], cAB[1], cAB[2], cAB[3]); \
        const float lminB = min4f(cAB[4], cAB[5], cAB[6], cAB[7]); \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        uint bAB; \
        PACK8_F(cAB, 0, bAB); \
        const float GMIN_ADJ_OUT = gmin; \
        const float LMAX_CMP_OUT = lmax;
#endif

#define KROQ_TAU15_TOP4_MASK(MEQ_OUT, MLT_IN, LMAX_CMP) do { \
    uint _lm = 0u; \
    _Pragma("unroll 1") \
    for (int _ci = 0; _ci < 4; ++_ci) { \
        const uint _dA = (dA_pk >> (_ci * 6)) & 0x3Fu; \
        const uint _dB = (dB_pk >> (_ci * 6)) & 0x3Fu; \
        const float _cbA = KROQ_CB(baseA | _dA); \
        const float _cbB = KROQ_CB(baseB | _dB); \
        if (fma(_cbA, _cbA + neg2, pcA) <= (LMAX_CMP)) _lm |= (1u << _ci); \
        if (fma(_cbB, _cbB + neg2, pcB) <= (LMAX_CMP)) _lm |= (1u << (_ci + 4)); \
    } \
    (MEQ_OUT) = _lm & ~(MLT_IN); \
} while (0)

#define KROQ_EMIT_TOP4_LOOP(MLT_AB, MEQ_AB, BASE_LT, BASE_EQ, GMIN_ADJ) do { \
    const uint _meq = ((BASE_EQ) < (uint)K_BEAM) ? (MEQ_AB) : 0u; \
    uint _any = (MLT_AB) | _meq; \
    while (_any != 0u) { \
        const int idx = (int)ctz(_any); const uint bit = 1u << idx; _any &= (_any - 1u); \
        const uint pos = (((MLT_AB) & bit) != 0u) ? ((BASE_LT)++) : ((BASE_EQ)++); \
        if (pos < (uint)K_BEAM) { \
            const int isB = idx >> 2; \
            const int ci = idx & 3; \
            const uint dp = isB ? dB_pk : dA_pk; \
            const uint d = (dp >> (ci * 6)) & 0x3Fu; \
            const uint bns = isB ? baseB : baseA; \
            const float pcv = isB ? pcB : pcA; \
            const uint slot = (uint)(isB ? (tid + LWS) : tid); \
            const uint hz0 = isB ? my_beamB.z : my_beamA.z; \
            const uint hw0 = isB ? my_beamB.w : my_beamA.w; \
            const uint ns = bns | d; \
            const float cb = KROQ_CB(ns); \
            const uint bp = (slot << 6) | d; \
            l_beam[pos] = (uint4)(ns, as_uint(fma(cb, cb + neg2, pcv) - (GMIN_ADJ)), hz0, hw0); \
            bp_dst[pos] = (ushort)bp; \
        } \
    } \
} while (0)

#if USE_INLINE_CB == 1
    #define KROQ_CB(s) kroq_cb3600_f32((ushort)(s))
    #define KROQ_CB_PP(ns, pp) kroq_cb3600_from_pp(pp)
    #define USE_FP16_P1 0
#elif USE_INLINE_CB == 2
    #define KROQ_CB(s) kroq_cb_cubic02_f32((ushort)(s))
    #define KROQ_CB_PP(ns, pp) kroq_cb_cubic02_from_pp(pp)
    #define USE_FP16_P1 1
#else
    #define KROQ_CB(s) kroq_cb_lut_f32((ushort)(s), lut)
    #define KROQ_CB_PP(ns, pp) kroq_cb_lut_f32((ushort)(ns), lut)
    #define USE_FP16_P1 0
#endif

// ---- Subgroup-level reductions & histogram macros per K_BEAM ----
#if NSG == 8 /* K_BEAM == 256, LWS == 128 */
    #define KROQ_REDUCE_STATS(gmin, lmax, mean_lmin) do { \
        const float _v = (lane < 8) ? s_wv[lane] : INFINITY; \
        const float _x = (lane < 8) ? s_wmax[lane] : -INFINITY; \
        const float _s = (lane < 8) ? s_wsum[lane] : 0.0f; \
        gmin = sub_group_reduce_min(_v); \
        lmax = sub_group_reduce_max(_x); \
        mean_lmin = sub_group_reduce_add(_s) * (1.0f / 256.0f); \
    } while (0)
    #define KROQ_ZERO_HIST() do { if (tid < 64) ((__local uint4*)l_hist)[tid] = (uint4)(0u); } while (0)
    #define HIST_INC(bn) atomic_inc(&l_hist[((bn) << 4) | (sg << 1) | (lane & 1)])
    #define KROQ_GET_TAU_AND_PREFIX(tau_out, tot_lt_out, sg_pre_lt_out, sg_pre_eq_out) do { \
        const uint4 _v0 = vload4(lane * 4 + 0, l_hist); \
        const uint4 _v1 = vload4(lane * 4 + 1, l_hist); \
        const uint4 _v2 = vload4(lane * 4 + 2, l_hist); \
        const uint4 _v3 = vload4(lane * 4 + 3, l_hist); \
        const uint _c0 = _v0.x + _v0.y, _c1 = _v0.z + _v0.w; \
        const uint _c2 = _v1.x + _v1.y, _c3 = _v1.z + _v1.w; \
        const uint _c4 = _v2.x + _v2.y, _c5 = _v2.z + _v2.w; \
        const uint _c6 = _v3.x + _v3.y, _c7 = _v3.z + _v3.w; \
        const uint _s = ((_c0 + _c1) + (_c2 + _c3)) + ((_c4 + _c5) + (_c6 + _c7)); \
        uint _pre = 0u; \
        if (sg > 0) _pre += _c0; \
        if (sg > 1) _pre += _c1; \
        if (sg > 2) _pre += _c2; \
        if (sg > 3) _pre += _c3; \
        if (sg > 4) _pre += _c4; \
        if (sg > 5) _pre += _c5; \
        if (sg > 6) _pre += _c6; \
        const uint _excl = sub_group_scan_exclusive_add(_s); \
        const uint _incl = _excl + _s; \
        const uint _m = sub_group_ballot(_incl >= (uint)K_BEAM).x; \
        const int _t = (_m != 0u) ? (int)ctz(_m) : 15; \
        tau_out = _t; \
        tot_lt_out = sub_group_broadcast(_excl, _t); \
        sg_pre_eq_out = sub_group_broadcast(_pre, _t); \
        sg_pre_lt_out = sub_group_reduce_add((lane < _t) ? _pre : 0u); \
    } while (0)
    #define KROQ_EQ_FALLBACK_BASE(tot_lt_in, ex_eq_in, c_eq_in, base_eq_out) do { \
        if (lane == 15) s_sub_eq[sg] = (ex_eq_in) + (c_eq_in); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const uint _veq = (lane < 8) ? s_sub_eq[lane] : 0u; \
        const uint _peq = sub_group_scan_exclusive_add(_veq); \
        base_eq_out = (tot_lt_in) + (uint)intel_sub_group_shuffle((int)_peq, sg) + (ex_eq_in); \
    } while (0)
#elif NSG == 16 /* K_BEAM == 512, LWS == 256 */
    #define KROQ_REDUCE_STATS(gmin, lmax, mean_lmin) do { \
        gmin = sub_group_reduce_min(s_wv[lane]); \
        lmax = sub_group_reduce_max(s_wmax[lane]); \
        mean_lmin = sub_group_reduce_add(s_wsum[lane]) * (1.0f / 512.0f); \
    } while (0)
    #define KROQ_ZERO_HIST() do { if (tid < 128) ((__local uint4*)l_hist)[tid] = (uint4)(0u); } while (0)
    #define HIST_INC(bn) atomic_inc(&l_hist[((bn) << 5) | (sg << 1) | (lane & 1)])
    #define KROQ_GET_TAU_AND_PREFIX(tau_out, tot_lt_out, sg_pre_lt_out, sg_pre_eq_out) do { \
        const uint4 _v0 = vload4(lane * 8 + 0, l_hist); \
        const uint4 _v1 = vload4(lane * 8 + 1, l_hist); \
        const uint4 _v2 = vload4(lane * 8 + 2, l_hist); \
        const uint4 _v3 = vload4(lane * 8 + 3, l_hist); \
        const uint4 _v4 = vload4(lane * 8 + 4, l_hist); \
        const uint4 _v5 = vload4(lane * 8 + 5, l_hist); \
        const uint4 _v6 = vload4(lane * 8 + 6, l_hist); \
        const uint4 _v7 = vload4(lane * 8 + 7, l_hist); \
        const uint _c0  = _v0.x + _v0.y, _c1  = _v0.z + _v0.w; \
        const uint _c2  = _v1.x + _v1.y, _c3  = _v1.z + _v1.w; \
        const uint _c4  = _v2.x + _v2.y, _c5  = _v2.z + _v2.w; \
        const uint _c6  = _v3.x + _v3.y, _c7  = _v3.z + _v3.w; \
        const uint _c8  = _v4.x + _v4.y, _c9  = _v4.z + _v4.w; \
        const uint _c10 = _v5.x + _v5.y, _c11 = _v5.z + _v5.w; \
        const uint _c12 = _v6.x + _v6.y, _c13 = _v6.z + _v6.w; \
        const uint _c14 = _v7.x + _v7.y, _c15 = _v7.z + _v7.w; \
        const uint _s = (((_c0 + _c1) + (_c2 + _c3)) + ((_c4 + _c5) + (_c6 + _c7))) \
                      + (((_c8 + _c9) + (_c10 + _c11)) + ((_c12 + _c13) + (_c14 + _c15))); \
        uint _pre = 0u; \
        if (sg > 0)  _pre += _c0;  if (sg > 1)  _pre += _c1; \
        if (sg > 2)  _pre += _c2;  if (sg > 3)  _pre += _c3; \
        if (sg > 4)  _pre += _c4;  if (sg > 5)  _pre += _c5; \
        if (sg > 6)  _pre += _c6;  if (sg > 7)  _pre += _c7; \
        if (sg > 8)  _pre += _c8;  if (sg > 9)  _pre += _c9; \
        if (sg > 10) _pre += _c10; if (sg > 11) _pre += _c11; \
        if (sg > 12) _pre += _c12; if (sg > 13) _pre += _c13; \
        if (sg > 14) _pre += _c14; \
        const uint _excl = sub_group_scan_exclusive_add(_s); \
        const uint _incl = _excl + _s; \
        const uint _m = sub_group_ballot(_incl >= (uint)K_BEAM).x; \
        const int _t = (_m != 0u) ? (int)ctz(_m) : 15; \
        tau_out = _t; \
        tot_lt_out = sub_group_broadcast(_excl, _t); \
        sg_pre_eq_out = sub_group_broadcast(_pre, _t); \
        sg_pre_lt_out = sub_group_reduce_add((lane < _t) ? _pre : 0u); \
    } while (0)
    #define KROQ_EQ_FALLBACK_BASE(tot_lt_in, ex_eq_in, c_eq_in, base_eq_out) do { \
        if (lane == 15) s_sub_eq[sg] = (ex_eq_in) + (c_eq_in); \
        barrier(CLK_LOCAL_MEM_FENCE); \
        const uint _veq = s_sub_eq[lane]; \
        const uint _peq = sub_group_scan_exclusive_add(_veq); \
        base_eq_out = (tot_lt_in) + (uint)intel_sub_group_shuffle((int)_peq, sg) + (ex_eq_in); \
    } while (0)
#else /* NSG == 32, K_BEAM == 1024, LWS == 512 */
    #define KROQ_REDUCE_STATS(gmin, lmax, mean_lmin) do { \
        gmin = sub_group_reduce_min(fmin(s_wv[lane], s_wv[lane + 16])); \
        lmax = sub_group_reduce_max(fmax(s_wmax[lane], s_wmax[lane + 16])); \
        mean_lmin = sub_group_reduce_add(s_wsum[lane] + s_wsum[lane + 16]) * (1.0f / 1024.0f); \
    } while (0)
    #define KROQ_ZERO_HIST() do { if (tid < 64) ((__local uint4*)l_hist)[tid] = (uint4)(0u); } while (0)
    #define HIST_INC(bn) atomic_inc(&l_hist[((bn) << 4) | lane])
    #define KROQ_GET_TAU_ONLY(tau_out) do { \
        const uint4 _v0 = vload4(lane * 4 + 0, l_hist) + vload4(lane * 4 + 1, l_hist); \
        const uint4 _v1 = vload4(lane * 4 + 2, l_hist) + vload4(lane * 4 + 3, l_hist); \
        const uint _s = _sum4(_v0 + _v1); \
        const uint _excl = sub_group_scan_exclusive_add(_s); \
        const uint _incl = _excl + _s; \
        const uint _m = sub_group_ballot(_incl >= (uint)K_BEAM).x; \
        tau_out = (_m != 0u) ? (int)ctz(_m) : 15; \
    } while (0)
    #define KROQ_WG_PREFIX_32(ex_lt, ex_eq, base_lt, base_eq) do { \
        const uint _vlt0 = s_sub_lt[lane], _vlt1 = s_sub_lt[lane + 16]; \
        const uint _veq0 = s_sub_eq[lane], _veq1 = s_sub_eq[lane + 16]; \
        const uint _plt0 = sub_group_scan_exclusive_add(_vlt0); \
        const uint _slt0 = sub_group_broadcast(_plt0 + _vlt0, 15); \
        const uint _plt1 = _slt0 + sub_group_scan_exclusive_add(_vlt1); \
        const uint _tlt  = sub_group_broadcast(_plt1 + _vlt1, 15); \
        const uint _peq0 = sub_group_scan_exclusive_add(_veq0); \
        const uint _seq0 = sub_group_broadcast(_peq0 + _veq0, 15); \
        const uint _peq1 = _seq0 + sub_group_scan_exclusive_add(_veq1); \
        const uint _shlt0 = (uint)intel_sub_group_shuffle((int)_plt0, sg & 15); \
        const uint _shlt1 = (uint)intel_sub_group_shuffle((int)_plt1, sg & 15); \
        const uint _sheq0 = (uint)intel_sub_group_shuffle((int)_peq0, sg & 15); \
        const uint _sheq1 = (uint)intel_sub_group_shuffle((int)_peq1, sg & 15); \
        base_lt = ((sg < 16) ? _shlt0 : _shlt1) + (ex_lt); \
        base_eq = _tlt + ((sg < 16) ? _sheq0 : _sheq1) + (ex_eq); \
    } while (0)
#endif

// ---- Magic 4-bit bin packing (8 candidates -> 1 uint) ----
#define PACK8_F(arr, off, out_w) do { \
    const uint _y0 = as_uint(fma(clamp(fma((arr)[(off)+0], inv_span1, neg_gmin_inv1), 0.0f, 1.0f), 15.0f, 8388608.0f)); \
    const uint _y1 = as_uint(fma(clamp(fma((arr)[(off)+1], inv_span1, neg_gmin_inv1), 0.0f, 1.0f), 15.0f, 8388608.0f)); \
    const uint _y2 = as_uint(fma(clamp(fma((arr)[(off)+2], inv_span1, neg_gmin_inv1), 0.0f, 1.0f), 15.0f, 8388608.0f)); \
    const uint _y3 = as_uint(fma(clamp(fma((arr)[(off)+3], inv_span1, neg_gmin_inv1), 0.0f, 1.0f), 15.0f, 8388608.0f)); \
    const uint _y4 = as_uint(fma(clamp(fma((arr)[(off)+4], inv_span1, neg_gmin_inv1), 0.0f, 1.0f), 15.0f, 8388608.0f)); \
    const uint _y5 = as_uint(fma(clamp(fma((arr)[(off)+5], inv_span1, neg_gmin_inv1), 0.0f, 1.0f), 15.0f, 8388608.0f)); \
    const uint _y6 = as_uint(fma(clamp(fma((arr)[(off)+6], inv_span1, neg_gmin_inv1), 0.0f, 1.0f), 15.0f, 8388608.0f)); \
    const uint _y7 = as_uint(fma(clamp(fma((arr)[(off)+7], inv_span1, neg_gmin_inv1), 0.0f, 1.0f), 15.0f, 8388608.0f)); \
    out_w = ((_y0 | (_y1 << 4)) & 0xFFu) | (_y2 << 8) | (_y3 << 12) | (_y4 << 16) | (_y5 << 20) | (_y6 << 24) | (_y7 << 28); \
} while (0)

#define PACK8_H(arr, off, out_w) do { \
    const ushort _y0 = as_ushort(fma(clamp(fma((arr)[(off)+0], inv_h, neg_h), (half)0.0h, (half)1.0h), (half)15.0h, (half)1024.0h)); \
    const ushort _y1 = as_ushort(fma(clamp(fma((arr)[(off)+1], inv_h, neg_h), (half)0.0h, (half)1.0h), (half)15.0h, (half)1024.0h)); \
    const ushort _y2 = as_ushort(fma(clamp(fma((arr)[(off)+2], inv_h, neg_h), (half)0.0h, (half)1.0h), (half)15.0h, (half)1024.0h)); \
    const ushort _y3 = as_ushort(fma(clamp(fma((arr)[(off)+3], inv_h, neg_h), (half)0.0h, (half)1.0h), (half)15.0h, (half)1024.0h)); \
    const ushort _y4 = as_ushort(fma(clamp(fma((arr)[(off)+4], inv_h, neg_h), (half)0.0h, (half)1.0h), (half)15.0h, (half)1024.0h)); \
    const ushort _y5 = as_ushort(fma(clamp(fma((arr)[(off)+5], inv_h, neg_h), (half)0.0h, (half)1.0h), (half)15.0h, (half)1024.0h)); \
    const ushort _y6 = as_ushort(fma(clamp(fma((arr)[(off)+6], inv_h, neg_h), (half)0.0h, (half)1.0h), (half)15.0h, (half)1024.0h)); \
    const ushort _y7 = as_ushort(fma(clamp(fma((arr)[(off)+7], inv_h, neg_h), (half)0.0h, (half)1.0h), (half)15.0h, (half)1024.0h)); \
    const ushort _lo = (ushort)(((ushort)(_y0 | (ushort)(_y1 << 4)) & (ushort)0x00FFu) | (ushort)(_y2 << 8) | (ushort)(_y3 << 12)); \
    const ushort _hi = (ushort)(((ushort)(_y4 | (ushort)(_y5 << 4)) & (ushort)0x00FFu) | (ushort)(_y6 << 8) | (ushort)(_y7 << 12)); \
    out_w = as_uint((ushort2)(_lo, _hi)); \
} while (0)

// Coalesced uint backpointer ring flush (LWS == K_BEAM / 2 == K_BEAM ushorts as uints!)
#define FLUSH_BP_RING_PASS(T_EXPR) do { \
    const int _t_fl = (T_EXPR); \
    if ((_t_fl & (BP_SLM_BATCH - 1)) == (BP_SLM_BATCH - 1)) { \
        const int base_t = _t_fl - (BP_SLM_BATCH - 1); \
        __global uint* dst_gu = (__global uint*)(bp_buf + (size_t)base_t * (size_t)K_BEAM); \
        __local const uint* src_lu = (__local const uint*)l_bp_ring; \
        _Pragma("unroll") \
        for (int _b = 0; _b < BP_SLM_BATCH; ++_b) { \
            dst_gu[_b * (K_BEAM >> 1) + tid] = src_lu[_b * (K_BEAM >> 1) + tid]; \
        } \
    } \
} while (0)

// ---- Shared Pass-1 warm-start initial beam population (exact binary merge over sorted LUT) ----
#define KROQ_INIT_AT_T(T_INIT_EXPR) do { \
    const float x0 = l_x[(T_INIT_EXPR)]; \
    const int lo0 = s_t0_lo; \
    const float neg2 = -2.0f * x0; \
    __local float* l_dA = (__local float*)l_bp_ring; \
    __local float* l_dB = l_dA + K_BEAM; \
    for (int _p = 0; _p < 2; ++_p) { \
        const int j = tid + _p * LWS; \
        const int idxL = lo0 - 1 - j, idxR = lo0 + j; \
        l_dA[j] = (idxL >= 0) ? (x0 - sort_val[idxL]) : INFINITY; \
        l_dB[j] = (idxR < 65536) ? (sort_val[idxR] - x0) : INFINITY; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for (int _p = 0; _p < 2; ++_p) { \
        const int j = tid + _p * LWS; \
        const int idxL = lo0 - 1 - j, idxR = lo0 + j; \
        if (idxL >= 0) { \
            const float dL = l_dA[j]; \
            int a = 0, b = K_BEAM; \
            while (a < b) { const int m = (a + b) >> 1; if (l_dB[m] < dL) a = m + 1; else b = m; } \
            const int rA = j + a; \
            if (rA < K_BEAM) { \
                const ushort stL = sort_state[idxL]; const float vL = sort_val[idxL]; \
                const float cL = fma(vL, vL + neg2, 0.0f); \
                l_beam[rA] = (uint4)((uint)stL, as_uint(cL), 0u, 0u); \
            } \
        } \
        if (idxR < 65536) { \
            const float dR = l_dB[j]; \
            int a = 0, b = K_BEAM; \
            while (a < b) { const int m = (a + b) >> 1; if (l_dA[m] <= dR) a = m + 1; else b = m; } \
            const int rB = j + a; \
            if (rB < K_BEAM) { \
                const ushort stR = sort_state[idxR]; const float vR = sort_val[idxR]; \
                const float cR = fma(vR, vR + neg2, 0.0f); \
                l_beam[rB] = (uint4)((uint)stR, as_uint(cR), 0u, 0u); \
            } \
        } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    const float min_c = as_float(l_beam[0].y); \
    my_beamA = l_beam[tid]; my_beamB = l_beam[tid + LWS]; \
    my_beamA.y = as_uint(as_float(my_beamA.y) - min_c); \
    my_beamB.y = as_uint(as_float(my_beamB.y) - min_c); \
} while (0)

// Helper: reduce min(cost) over (my_beamA, my_beamB) to pick s_star = best.z & 0xFFFFu
#define KROQ_PICK_SSTAR_FROM_PASS1(SSTAR_OUT) do { \
    const float _cA = as_float(my_beamA.y); \
    const float _cB = as_float(my_beamB.y); \
    const float _mb = fmin(_cA, _cB); \
    const int _mi = (_cA <= _cB) ? tid : (tid + LWS); \
    const float _sgb = sub_group_reduce_min(_mb); \
    const int _sgi = sub_group_reduce_min((_mb == _sgb) ? _mi : K_BEAM); \
    if (lane == 0) { s_wv[sg] = _sgb; s_wi[sg] = _sgi; } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    if (tid == 0) { \
        float _bv = s_wv[0]; int _bi = s_wi[0]; \
        for (int _i = 1; _i < NSG; ++_i) { \
            if (s_wv[_i] < _bv || (s_wv[_i] == _bv && s_wi[_i] < _bi)) { _bv = s_wv[_i]; _bi = s_wi[_i]; } \
        } \
        s_star_loc = l_beam[_bi].z & 0xFFFFu; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    SSTAR_OUT = s_star_loc; \
} while (0)

// Helper: reduce WG float min across NSG subgroups
#if NSG == 8
    #define KROQ_WG_MIN_F(VAL_IN, OUT_MIN) do { \
        const float _sgm = sub_group_reduce_min((VAL_IN)); \
        if (lane == 0) s_wv[sg] = _sgm; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        OUT_MIN = sub_group_reduce_min((lane < 8) ? s_wv[lane] : INFINITY); \
    } while (0)
    #define KROQ_REDUCE_STATS_N(N_ACT, gmin, lmax, mean_lmin) do { \
        const float _v = (lane < 8) ? s_wv[lane] : INFINITY; \
        const float _x = (lane < 8) ? s_wmax[lane] : -INFINITY; \
        const float _s = (lane < 8) ? s_wsum[lane] : 0.0f; \
        gmin = sub_group_reduce_min(_v); \
        lmax = sub_group_reduce_max(_x); \
        mean_lmin = sub_group_reduce_add(_s) / (float)(N_ACT); \
    } while (0)
#elif NSG == 16
    #define KROQ_WG_MIN_F(VAL_IN, OUT_MIN) do { \
        const float _sgm = sub_group_reduce_min((VAL_IN)); \
        if (lane == 0) s_wv[sg] = _sgm; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        OUT_MIN = sub_group_reduce_min(s_wv[lane]); \
    } while (0)
    #define KROQ_REDUCE_STATS_N(N_ACT, gmin, lmax, mean_lmin) do { \
        gmin = sub_group_reduce_min(s_wv[lane]); \
        lmax = sub_group_reduce_max(s_wmax[lane]); \
        mean_lmin = sub_group_reduce_add(s_wsum[lane]) / (float)(N_ACT); \
    } while (0)
#else
    #define KROQ_WG_MIN_F(VAL_IN, OUT_MIN) do { \
        const float _sgm = sub_group_reduce_min((VAL_IN)); \
        if (lane == 0) s_wv[sg] = _sgm; \
        barrier(CLK_LOCAL_MEM_FENCE); \
        OUT_MIN = sub_group_reduce_min(fmin(s_wv[lane], s_wv[lane + 16])); \
    } while (0)
    #define KROQ_REDUCE_STATS_N(N_ACT, gmin, lmax, mean_lmin) do { \
        gmin = sub_group_reduce_min(fmin(s_wv[lane], s_wv[lane + 16])); \
        lmax = sub_group_reduce_max(fmax(s_wmax[lane], s_wmax[lane + 16])); \
        mean_lmin = sub_group_reduce_add(s_wsum[lane] + s_wsum[lane + 16]) / (float)(N_ACT); \
    } while (0)
#endif

// ---- Pass 2 Seed from single state s_star: exact expansion until n_act == K_BEAM ----
// Supports arbitrary kt(t) in [0..6] and step_salt in {0, 1}.
// Guarantees n_act == K_BEAM upon exit, writing backpointers for t = 0 .. T_EXP_OUT - 1.
#define KROQ_PASS2_SEED_FROM_SSTAR(SSTAR_VAL, GET_KT_AT_T, STEP_SALT_EXPR, T_EXP_OUT) do { \
    if (tid == 0) l_beam[0] = (uint4)((SSTAR_VAL), 0u, 0u, 0u); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int _n_act = 1; \
    int _te = 0; \
    while (_n_act < K_BEAM) { \
        const int _kt = (GET_KT_AT_T(_te)); \
        const int _D = 1 << _kt; \
        const int _nc = _n_act << _kt; \
        const float _neg2 = -2.0f * l_x[_te]; \
        const int _rslot = _te & (BP_SLM_BATCH - 1); \
        __local ushort* _bp_dst = l_bp_ring + _rslot * K_BEAM; \
        if (_nc <= K_BEAM) { \
            uint _ns0 = 0u, _ns1 = 0u; \
            float _c0 = INFINITY, _c1 = INFINITY; \
            ushort _bp0 = 0u, _bp1 = 0u; \
            if (tid < _nc) { \
                const int _p = tid >> _kt; \
                const uint _d = (uint)(tid & (_D - 1)); \
                const uint _ps = l_beam[_p].x & 0xFFFFu; \
                _ns0 = (_kt > 0) ? (((_ps << _kt) | _d) & 0xFFFFu) : _ps; \
                const ushort _se = kroq_salt_state(_ns0, _te, _kt, (STEP_SALT_EXPR)); \
                const float _cb = KROQ_CB(_se); \
                _c0 = fma(_cb, _cb + _neg2, as_float(l_beam[_p].y)); \
                _bp0 = (ushort)((_p << 6) | (int)_d); \
            } \
            const int _idx1 = tid + LWS; \
            if (_idx1 < _nc) { \
                const int _p = _idx1 >> _kt; \
                const uint _d = (uint)(_idx1 & (_D - 1)); \
                const uint _ps = l_beam[_p].x & 0xFFFFu; \
                _ns1 = (_kt > 0) ? (((_ps << _kt) | _d) & 0xFFFFu) : _ps; \
                const ushort _se = kroq_salt_state(_ns1, _te, _kt, (STEP_SALT_EXPR)); \
                const float _cb = KROQ_CB(_se); \
                _c1 = fma(_cb, _cb + _neg2, as_float(l_beam[_p].y)); \
                _bp1 = (ushort)((_p << 6) | (int)_d); \
            } \
            float _gmin; \
            KROQ_WG_MIN_F(fmin(_c0, _c1), _gmin); \
            barrier(CLK_LOCAL_MEM_FENCE); \
            if (tid < _nc) { \
                l_beam[tid] = (uint4)(_ns0, as_uint(_c0 - _gmin), 0u, 0u); \
                _bp_dst[tid] = _bp0; \
            } \
            if (_idx1 < _nc) { \
                l_beam[_idx1] = (uint4)(_ns1, as_uint(_c1 - _gmin), 0u, 0u); \
                _bp_dst[_idx1] = _bp1; \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            FLUSH_BP_RING_PASS(_te); \
            _n_act = _nc; \
            _te++; \
        } else { \
            /* Transition step: _n_act <= LWS and _n_act * _D > K_BEAM -> exact 1-step FP32 histogram prune */ \
            const int _act = (tid < _n_act) ? 1 : 0; \
            const uint _sA = _act ? (l_beam[tid].x & 0xFFFFu) : 0u; \
            const float _pcA = _act ? as_float(l_beam[tid].y) : INFINITY; \
            const uint _baseA = (_sA << _kt) & 0xFFFFu; \
            float _lminA = INFINITY; \
            if (_act) { \
                _Pragma("unroll 1") \
                for (int _d = 0; _d < _D; ++_d) { \
                    const ushort _se = kroq_salt_state(_baseA | (uint)_d, _te, _kt, (STEP_SALT_EXPR)); \
                    const float _cb = KROQ_CB(_se); \
                    _lminA = fmin(_lminA, fma(_cb, _cb + _neg2, _pcA)); \
                } \
            } \
            KROQ_ZERO_HIST(); \
            const float _sg_min = sub_group_reduce_min(_lminA); \
            const float _sg_max = sub_group_reduce_max(_act ? _lminA : -INFINITY); \
            const float _sg_sum = sub_group_reduce_add(_act ? _lminA : 0.0f); \
            if (lane == 0) { s_wv[sg] = _sg_min; s_wmax[sg] = _sg_max; s_wsum[sg] = _sg_sum; } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            float _gmin, _lmax, _mean_lmin; \
            KROQ_REDUCE_STATS_N(_n_act, _gmin, _lmax, _mean_lmin); \
            const float _hi_scale = fmin(_lmax, fma(KROQ_ALPHA_F, _mean_lmin - _gmin, _gmin)); \
            const float _span = _hi_scale - _gmin; \
            const float _inv_span = (_span > 1e-30f) ? (15.0f / _span) : 0.0f; \
            const float _neg_gmin_inv = (_span > 1e-30f) ? (-_gmin * _inv_span) : 15.0f; \
            if (_act) { \
                _Pragma("unroll 1") \
                for (int _d = 0; _d < _D; ++_d) { \
                    const ushort _se = kroq_salt_state(_baseA | (uint)_d, _te, _kt, (STEP_SALT_EXPR)); \
                    const float _cb = KROQ_CB(_se); \
                    const float _c = fma(_cb, _cb + _neg2, _pcA); \
                    const int _bn = clamp((int)rint(fma(_c, _inv_span, _neg_gmin_inv)), 0, 15); \
                    if (_bn < 15) HIST_INC(_bn); \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            int _tau; \
            KROQ_SEED_GET_TAU(_tau); \
            ulong _mlt = 0ul, _meq = 0ul; \
            if (_act) { \
                _Pragma("unroll 1") \
                for (int _d = 0; _d < _D; ++_d) { \
                    const ushort _se = kroq_salt_state(_baseA | (uint)_d, _te, _kt, (STEP_SALT_EXPR)); \
                    const float _cb = KROQ_CB(_se); \
                    const float _c = fma(_cb, _cb + _neg2, _pcA); \
                    const int _bn = clamp((int)rint(fma(_c, _inv_span, _neg_gmin_inv)), 0, 15); \
                    if (_bn < _tau) _mlt |= (1ul << _d); \
                    else if (_bn == _tau) _meq |= (1ul << _d); \
                } \
            } \
            const uint _c_lt = (uint)popcount(_mlt); \
            const uint _c_eq = (uint)popcount(_meq); \
            uint _base_lt, _base_eq; \
            KROQ_SEED_COMPUTE_BASES(_tau, _c_lt, _c_eq, _base_lt, _base_eq); \
            barrier(CLK_LOCAL_MEM_FENCE); \
            ulong _any = _mlt | ((_base_eq < (uint)K_BEAM) ? _meq : 0ul); \
            while (_any != 0ul) { \
                const int _d = (int)ctz(_any); \
                const ulong _bit = 1ul << _d; \
                _any &= (_any - 1ul); \
                const uint _pos = ((_mlt & _bit) != 0ul) ? (_base_lt++) : (_base_eq++); \
                if (_pos < (uint)K_BEAM) { \
                    const uint _ns = _baseA | (uint)_d; \
                    const ushort _se = kroq_salt_state(_ns, _te, _kt, (STEP_SALT_EXPR)); \
                    const float _cb = KROQ_CB(_se); \
                    l_beam[_pos] = (uint4)(_ns, as_uint(fma(_cb, _cb + _neg2, _pcA) - _gmin), 0u, 0u); \
                    _bp_dst[_pos] = (ushort)((tid << 6) | _d); \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            FLUSH_BP_RING_PASS(_te); \
            _n_act = K_BEAM; \
            _te++; \
        } \
    } \
    T_EXP_OUT = _te; \
    my_beamA = l_beam[tid]; \
    my_beamB = l_beam[tid + LWS]; \
} while (0)

#if USE_FUSED_HIST
    #define KROQ_SEED_GET_TAU(TAU_OUT) \
        uint _s_tot_lt, _s_sg_pre_lt, _s_sg_pre_eq; \
        KROQ_GET_TAU_AND_PREFIX(TAU_OUT, _s_tot_lt, _s_sg_pre_lt, _s_sg_pre_eq)
    #define KROQ_SEED_COMPUTE_BASES(TAU_IN, CLT_IN, CEQ_IN, BLT_OUT, BEQ_OUT) do { \
        const uint _ex_pk = sub_group_scan_exclusive_add(((CEQ_IN) << 16) | (CLT_IN)); \
        const uint _ex_lt = _ex_pk & 0xFFFFu; \
        const uint _ex_eq = _ex_pk >> 16; \
        BLT_OUT = _s_sg_pre_lt + _ex_lt; \
        if ((TAU_IN) < 15) { \
            BEQ_OUT = _s_tot_lt + _s_sg_pre_eq + _ex_eq; \
        } else { \
            KROQ_EQ_FALLBACK_BASE(_s_tot_lt, _ex_eq, (CEQ_IN), BEQ_OUT); \
        } \
    } while (0)
#else
    #define KROQ_SEED_GET_TAU(TAU_OUT) KROQ_GET_TAU_ONLY(TAU_OUT)
    #define KROQ_SEED_COMPUTE_BASES(TAU_IN, CLT_IN, CEQ_IN, BLT_OUT, BEQ_OUT) do { \
        (void)(TAU_IN); \
        const uint _ex_lt = sub_group_scan_exclusive_add((CLT_IN)); \
        const uint _ex_eq = sub_group_scan_exclusive_add((CEQ_IN)); \
        if (lane == 15) { s_sub_lt[sg] = _ex_lt + (CLT_IN); s_sub_eq[sg] = _ex_eq + (CEQ_IN); } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        KROQ_WG_PREFIX_32(_ex_lt, _ex_eq, BLT_OUT, BEQ_OUT); \
    } while (0)
#endif

// ---- Pass 1+2 macros for kt=4 (16 cands/state) and kt=3 (8 cands/state) ----
#if USE_FP16_P1
    #define DO_PASS12_K4(GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        half cA[16], cB[16]; \
        const half x_h = (half)xt_val, pcA_h = (half)pcA, pcB_h = (half)pcB; \
        const uint ppA0 = baseA * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 16; ++d) { \
            const half df = kroq_cb_cubic02_h_pp(ppA0 + (uint)d * KROQ_MUL1_MULT) - x_h; \
            cA[d] = fma(df, df, pcA_h); \
        } \
        const uint ppB0 = baseB * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 16; ++d) { \
            const half df = kroq_cb_cubic02_h_pp(ppB0 + (uint)d * KROQ_MUL1_MULT) - x_h; \
            cB[d] = fma(df, df, pcB_h); \
        } \
        const float lminA = (float)min2h(min2h(min4h(cA[0], cA[1], cA[2], cA[3]), min4h(cA[4], cA[5], cA[6], cA[7])), \
                                         min2h(min4h(cA[8], cA[9], cA[10], cA[11]), min4h(cA[12], cA[13], cA[14], cA[15]))); \
        const float lminB = (float)min2h(min2h(min4h(cB[0], cB[1], cB[2], cB[3]), min4h(cB[4], cB[5], cB[6], cB[7])), \
                                         min2h(min4h(cB[8], cB[9], cB[10], cB[11]), min4h(cB[12], cB[13], cB[14], cB[15]))); \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        const half inv_h = (half)inv_span1, neg_h = (half)neg_gmin_inv1; \
        uint bA0, bA1, bB0, bB1; \
        PACK8_H(cA, 0, bA0); PACK8_H(cA, 8, bA1); \
        PACK8_H(cB, 0, bB0); PACK8_H(cB, 8, bB1); \
        const float x_sq = xt_val * xt_val; \
        const float GMIN_ADJ_OUT = gmin - x_sq; \
        const float LMAX_CMP_OUT = lmax - x_sq;

    #define DO_PASS12_K3(GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        half cA[8], cB[8]; \
        const half x_h = (half)xt_val, pcA_h = (half)pcA, pcB_h = (half)pcB; \
        const uint ppA0 = baseA * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 8; ++d) { \
            const half df = kroq_cb_cubic02_h_pp(ppA0 + (uint)d * KROQ_MUL1_MULT) - x_h; \
            cA[d] = fma(df, df, pcA_h); \
        } \
        const uint ppB0 = baseB * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 8; ++d) { \
            const half df = kroq_cb_cubic02_h_pp(ppB0 + (uint)d * KROQ_MUL1_MULT) - x_h; \
            cB[d] = fma(df, df, pcB_h); \
        } \
        const float lminA = (float)min2h(min4h(cA[0], cA[1], cA[2], cA[3]), min4h(cA[4], cA[5], cA[6], cA[7])); \
        const float lminB = (float)min2h(min4h(cB[0], cB[1], cB[2], cB[3]), min4h(cB[4], cB[5], cB[6], cB[7])); \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        const half inv_h = (half)inv_span1, neg_h = (half)neg_gmin_inv1; \
        uint bA0, bB0; \
        PACK8_H(cA, 0, bA0); PACK8_H(cB, 0, bB0); \
        const float x_sq = xt_val * xt_val; \
        const float GMIN_ADJ_OUT = gmin - x_sq; \
        const float LMAX_CMP_OUT = lmax - x_sq;

    #define DO_PASS12_K2(GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        half cAB[8]; \
        const half x_h = (half)xt_val, pcA_h = (half)pcA, pcB_h = (half)pcB; \
        const uint ppA0 = baseA * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 4; ++d) { \
            const half df = kroq_cb_cubic02_h_pp(ppA0 + (uint)d * KROQ_MUL1_MULT) - x_h; \
            cAB[d] = fma(df, df, pcA_h); \
        } \
        const uint ppB0 = baseB * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 4; ++d) { \
            const half df = kroq_cb_cubic02_h_pp(ppB0 + (uint)d * KROQ_MUL1_MULT) - x_h; \
            cAB[4 + d] = fma(df, df, pcB_h); \
        } \
        const float lminA = (float)min4h(cAB[0], cAB[1], cAB[2], cAB[3]); \
        const float lminB = (float)min4h(cAB[4], cAB[5], cAB[6], cAB[7]); \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        const half inv_h = (half)inv_span1, neg_h = (half)neg_gmin_inv1; \
        uint bAB; \
        PACK8_H(cAB, 0, bAB); \
        const float x_sq = xt_val * xt_val; \
        const float GMIN_ADJ_OUT = gmin - x_sq; \
        const float LMAX_CMP_OUT = lmax - x_sq;

    #define DO_PASS12_K1(GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        half cAB[8]; \
        const half x_h = (half)xt_val, pcA_h = (half)pcA, pcB_h = (half)pcB; \
        const uint ppA0 = baseA * KROQ_MUL1_MULT; \
        { const half df0 = kroq_cb_cubic02_h_pp(ppA0) - x_h; cAB[0] = fma(df0, df0, pcA_h); } \
        { const half df1 = kroq_cb_cubic02_h_pp(ppA0 + KROQ_MUL1_MULT) - x_h; cAB[1] = fma(df1, df1, pcA_h); } \
        const uint ppB0 = baseB * KROQ_MUL1_MULT; \
        { const half df0 = kroq_cb_cubic02_h_pp(ppB0) - x_h; cAB[2] = fma(df0, df0, pcB_h); } \
        { const half df1 = kroq_cb_cubic02_h_pp(ppB0 + KROQ_MUL1_MULT) - x_h; cAB[3] = fma(df1, df1, pcB_h); } \
        cAB[4] = (half)INFINITY; cAB[5] = (half)INFINITY; cAB[6] = (half)INFINITY; cAB[7] = (half)INFINITY; \
        const float lminA = (float)min2h(cAB[0], cAB[1]); \
        const float lminB = (float)min2h(cAB[2], cAB[3]); \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        const half inv_h = (half)inv_span1, neg_h = (half)neg_gmin_inv1; \
        uint bAB; \
        PACK8_H(cAB, 0, bAB); \
        bAB |= 0xFFFF0000u; \
        const float x_sq = xt_val * xt_val; \
        const float GMIN_ADJ_OUT = gmin - x_sq; \
        const float LMAX_CMP_OUT = lmax - x_sq;
#else
    #define DO_PASS12_K4(GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        float cA[16], cB[16]; \
        const uint ppA0 = baseA * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 16; ++d) { \
            const float cb = KROQ_CB_PP(baseA | (uint)d, ppA0 + (uint)d * KROQ_MUL1_MULT); \
            cA[d] = fma(cb, cb + neg2, pcA); \
        } \
        const uint ppB0 = baseB * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 16; ++d) { \
            const float cb = KROQ_CB_PP(baseB | (uint)d, ppB0 + (uint)d * KROQ_MUL1_MULT); \
            cB[d] = fma(cb, cb + neg2, pcB); \
        } \
        const float lminA = min2f(min2f(min4f(cA[0], cA[1], cA[2], cA[3]), min4f(cA[4], cA[5], cA[6], cA[7])), \
                                  min2f(min4f(cA[8], cA[9], cA[10], cA[11]), min4f(cA[12], cA[13], cA[14], cA[15]))); \
        const float lminB = min2f(min2f(min4f(cB[0], cB[1], cB[2], cB[3]), min4f(cB[4], cB[5], cB[6], cB[7])), \
                                  min2f(min4f(cB[8], cB[9], cB[10], cB[11]), min4f(cB[12], cB[13], cB[14], cB[15]))); \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        uint bA0, bA1, bB0, bB1; \
        PACK8_F(cA, 0, bA0); PACK8_F(cA, 8, bA1); \
        PACK8_F(cB, 0, bB0); PACK8_F(cB, 8, bB1); \
        const float GMIN_ADJ_OUT = gmin; \
        const float LMAX_CMP_OUT = lmax;

    #define DO_PASS12_K3(GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        float cA[8], cB[8]; \
        const uint ppA0 = baseA * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 8; ++d) { \
            const float cb = KROQ_CB_PP(baseA | (uint)d, ppA0 + (uint)d * KROQ_MUL1_MULT); \
            cA[d] = fma(cb, cb + neg2, pcA); \
        } \
        const uint ppB0 = baseB * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 8; ++d) { \
            const float cb = KROQ_CB_PP(baseB | (uint)d, ppB0 + (uint)d * KROQ_MUL1_MULT); \
            cB[d] = fma(cb, cb + neg2, pcB); \
        } \
        const float lminA = min2f(min4f(cA[0], cA[1], cA[2], cA[3]), min4f(cA[4], cA[5], cA[6], cA[7])); \
        const float lminB = min2f(min4f(cB[0], cB[1], cB[2], cB[3]), min4f(cB[4], cB[5], cB[6], cB[7])); \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        uint bA0, bB0; \
        PACK8_F(cA, 0, bA0); PACK8_F(cB, 0, bB0); \
        const float GMIN_ADJ_OUT = gmin; \
        const float LMAX_CMP_OUT = lmax;

    #define DO_PASS12_K2(GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        float cAB[8]; \
        const uint ppA0 = baseA * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 4; ++d) { \
            const float cb = KROQ_CB_PP(baseA | (uint)d, ppA0 + (uint)d * KROQ_MUL1_MULT); \
            cAB[d] = fma(cb, cb + neg2, pcA); \
        } \
        const uint ppB0 = baseB * KROQ_MUL1_MULT; \
        _Pragma("unroll") \
        for (int d = 0; d < 4; ++d) { \
            const float cb = KROQ_CB_PP(baseB | (uint)d, ppB0 + (uint)d * KROQ_MUL1_MULT); \
            cAB[4 + d] = fma(cb, cb + neg2, pcB); \
        } \
        const float lminA = min4f(cAB[0], cAB[1], cAB[2], cAB[3]); \
        const float lminB = min4f(cAB[4], cAB[5], cAB[6], cAB[7]); \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        uint bAB; \
        PACK8_F(cAB, 0, bAB); \
        const float GMIN_ADJ_OUT = gmin; \
        const float LMAX_CMP_OUT = lmax;

    #define DO_PASS12_K1(GMIN_ADJ_OUT, LMAX_CMP_OUT) \
        float cAB[8]; \
        const uint ppA0 = baseA * KROQ_MUL1_MULT; \
        { const float cb0 = KROQ_CB_PP(baseA, ppA0); cAB[0] = fma(cb0, cb0 + neg2, pcA); } \
        { const float cb1 = KROQ_CB_PP(baseA | 1u, ppA0 + KROQ_MUL1_MULT); cAB[1] = fma(cb1, cb1 + neg2, pcA); } \
        const uint ppB0 = baseB * KROQ_MUL1_MULT; \
        { const float cb0 = KROQ_CB_PP(baseB, ppB0); cAB[2] = fma(cb0, cb0 + neg2, pcB); } \
        { const float cb1 = KROQ_CB_PP(baseB | 1u, ppB0 + KROQ_MUL1_MULT); cAB[3] = fma(cb1, cb1 + neg2, pcB); } \
        cAB[4] = INFINITY; cAB[5] = INFINITY; cAB[6] = INFINITY; cAB[7] = INFINITY; \
        const float lminA = min2f(cAB[0], cAB[1]); \
        const float lminB = min2f(cAB[2], cAB[3]); \
        KROQ_ZERO_HIST(); \
        const float sg_min = sub_group_reduce_min(fmin(lminA, lminB)); \
        const float sg_max = sub_group_reduce_max(fmax(lminA, lminB)); \
        const float sg_sum = sub_group_reduce_add(lminA + lminB); \
        if (lane == 0) { s_wv[sg] = sg_min; s_wmax[sg] = sg_max; s_wsum[sg] = sg_sum; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float gmin, lmax, mean_lmin; \
        KROQ_REDUCE_STATS(gmin, lmax, mean_lmin); \
        const float hi_scale = fmin(lmax, fma(KROQ_ALPHA_F, mean_lmin - gmin, gmin)); \
        const float span = hi_scale - gmin; \
        const float inv_span1 = (span > 1e-30f) ? (1.0f / span) : 0.0f; \
        const float neg_gmin_inv1 = (span > 1e-30f) ? (-gmin * inv_span1) : 1.0f; \
        uint bAB; \
        PACK8_F(cAB, 0, bAB); \
        bAB |= 0xFFFF0000u; \
        const float GMIN_ADJ_OUT = gmin; \
        const float LMAX_CMP_OUT = lmax;
#endif

// ---- Emit helper (fused 3-barrier for K=256/512; 4-barrier for K=1024) ----
#if USE_FUSED_HIST
    #define KROQ_COMPUTE_BASES_32(MLT_AB, MEQ_AB, BASE_LT, BASE_EQ) \
        const uint _c_lt = (uint)popcount(MLT_AB); \
        const uint _c_eq = (uint)popcount(MEQ_AB); \
        const uint _ex_pk = sub_group_scan_exclusive_add((_c_eq << 16) | _c_lt); \
        const uint _ex_lt = _ex_pk & 0xFFFFu; \
        const uint _ex_eq = _ex_pk >> 16; \
        uint BASE_LT = wg_sg_pre_lt + _ex_lt; \
        uint BASE_EQ; \
        if (tau < 15) { \
            BASE_EQ = wg_tot_lt + wg_sg_pre_eq + _ex_eq; \
        } else { \
            KROQ_EQ_FALLBACK_BASE(wg_tot_lt, _ex_eq, _c_eq, BASE_EQ); \
        }
#else
    #define KROQ_COMPUTE_BASES_32(MLT_AB, MEQ_AB, BASE_LT, BASE_EQ) \
        const uint _c_lt = (uint)popcount(MLT_AB); \
        const uint _c_eq = (uint)popcount(MEQ_AB); \
        const uint _ex_lt = sub_group_scan_exclusive_add(_c_lt); \
        const uint _ex_eq = sub_group_scan_exclusive_add(_c_eq); \
        if (lane == 15) { s_sub_lt[sg] = _ex_lt + _c_lt; s_sub_eq[sg] = _ex_eq + _c_eq; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        uint BASE_LT, BASE_EQ; \
        KROQ_WG_PREFIX_32(_ex_lt, _ex_eq, BASE_LT, BASE_EQ);
#endif

#define KROQ_EMIT_LOOP(KT_VAL, MASK_D, MLT_AB, MEQ_AB, BASE_LT, BASE_EQ, GMIN_ADJ, IS_HEAD_EXPR) do { \
    const uint _meq = ((BASE_EQ) < (uint)K_BEAM) ? (MEQ_AB) : 0u; \
    uint _any = (MLT_AB) | _meq; \
    while (_any != 0u) { \
        const int idx = (int)ctz(_any); const uint bit = 1u << idx; _any &= (_any - 1u); \
        const uint pos = (((MLT_AB) & bit) != 0u) ? ((BASE_LT)++) : ((BASE_EQ)++); \
        if (pos < (uint)K_BEAM) { \
            const int isB = idx >> (KT_VAL); const uint d = (uint)(idx & (MASK_D)); \
            const uint bns = isB ? baseB : baseA; \
            const float pcv = isB ? pcB : pcA; \
            const uint slot = (uint)(isB ? (tid + LWS) : tid); \
            const uint hz0 = isB ? my_beamB.z : my_beamA.z; \
            const uint hw0 = isB ? my_beamB.w : my_beamA.w; \
            const uint ns = bns | d; \
            const float cb = KROQ_CB(ns); \
            const uint bp = (slot << 6) | d; \
            if (IS_HEAD_EXPR) { \
                const float ec = fma(cb, cb + neg2, 0.0f); \
                l_beam[pos] = (uint4)(ns, as_uint(pcv + ec - (GMIN_ADJ)), (hz0 << (KT_VAL)) | d, as_uint(as_float(hw0) + ec)); \
            } else { \
                l_beam[pos] = (uint4)(ns, as_uint(fma(cb, cb + neg2, pcv) - (GMIN_ADJ)), hz0, hw0); \
            } \
            bp_dst[pos] = (ushort)bp; \
        } \
    } \
} while (0)

// =========================================================================

// 1. GENERIC KERNEL: n16 in [12..96], kt in [0..6], opt-in kt=0 step_salt (v3 2-pass circular)
// =========================================================================
__kernel __attribute__((reqd_work_group_size(LWS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
void kroq_beam_encode_wg(
    __global const float* restrict x_all,
    __global const float* restrict lut,
    __global const float* restrict sort_val,
    __global const ushort* restrict sort_state,
    const int n16,
    const int n_tiles,
    const int total_words,
    __global ushort* restrict scratch_bp,
    __global ushort* restrict out_packed,
    __global ushort* restrict out_states,
    __global float* restrict out_q,
    const int step_salt
) {
    (void)lut;
    const int tid = (int)get_local_id(0);
    const int sg = tid >> 4;
    const int lane = tid & 15;
    const int slot_id = (int)get_group_id(0);
    const int n_slots = (int)get_num_groups(0);

    const int W_warm = (n16 < 32) ? 64 : 32;
    const int W_wrap = (n16 < 32) ? 24 : 16;
    const int t_warm = KROQ_TILE_LEN - W_warm;

    __local uint4  l_beam[K_BEAM];
    __local uint   l_hist[HIST_LEN];
    __local ushort l_bp_ring[BP_SLM_BATCH * K_BEAM];
    __local float  l_x[KROQ_TILE_LEN];
#if !USE_FUSED_HIST
    __local uint   s_sub_lt[NSG];
#endif
    __local uint   s_sub_eq[NSG];
    __local float  s_wv[NSG];
    __local float  s_wmax[NSG];
    __local float  s_wsum[NSG];
    __local int    s_wi[NSG];
    __local int    s_t0_lo;
    __local uint   s_star_loc;
    __local int    s_t_last_free;
    __local uchar  l_ra[32];
    __local ushort* l_st = (__local ushort*)l_beam;

    if (tid == 0) {
        int acc = 0;
        int tlf = KROQ_TILE_LEN - 1;
        int found = 0;
        for (int t = KROQ_TILE_LEN - 1; t >= KROQ_TILE_LEN - 32; --t) {
            const int kt = step_kt_n16(n16, t);
            l_ra[t - (KROQ_TILE_LEN - 32)] = (uchar)min(acc, 255);
            const int n_fix = (acc < 16) ? min(16 - acc, kt) : 0;
            if (!found && (kt - n_fix) > 0) {
                tlf = t;
                found = 1;
            }
            acc += kt;
        }
        s_t_last_free = tlf;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int t_last_free = s_t_last_free;

    __global ushort* bp_buf = scratch_bp + (size_t)slot_id * (size_t)(KROQ_TILE_LEN * K_BEAM);

    for (int tile = slot_id; tile < n_tiles; tile += n_slots) {
        __global const float* xt = x_all + (size_t)tile * (size_t)KROQ_TILE_LEN;
        for (int i = tid; i < KROQ_TILE_LEN; i += LWS) l_x[i] = xt[i];
        if (tid == 0) {
            const float x0_s = xt[t_warm];
            int lo = 0, hi = 65536;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (sort_val[mid] < x0_s) lo = mid + 1; else hi = mid;
            }
            s_t0_lo = lo;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint4 my_beamA, my_beamB;
        uint s_star = 0u;
        int t_exp = 0;

        for (int pass = 0; pass < 2; ++pass) {
            int n_loop;
            if (pass == 0) {
                KROQ_INIT_AT_T(t_warm);
                n_loop = (W_warm - 1) + W_wrap;
            } else {
                KROQ_PICK_SSTAR_FROM_PASS1(s_star);
                #define _GET_KT_GEN(TT) step_kt_n16(n16, (TT))
                KROQ_PASS2_SEED_FROM_SSTAR(s_star, _GET_KT_GEN, step_salt, t_exp);
                #undef _GET_KT_GEN
                n_loop = t_last_free - t_exp;
            }

            for (int si = 0; si < n_loop; ++si) {
                int t;
                if (pass == 0) {
                    if (si == W_warm - 1) {
                        my_beamA.z = my_beamA.x & 0xFFFFu;
                        my_beamB.z = my_beamB.x & 0xFFFFu;
                    }
                    t = (t_warm + 1 + si) & 255;
                } else {
                    t = t_exp + si;
                }
                const int kt = step_kt_n16(n16, t);
                const float xt_val = l_x[t];
                const float neg2 = -2.0f * xt_val;
                const int is_head = 0;
                const int rslot = t & (BP_SLM_BATCH - 1);
                __local ushort* bp_dst = l_bp_ring + rslot * K_BEAM;

            const uint sA = my_beamA.x & 0xFFFFu;
            const float pcA = as_float(my_beamA.y);
            const uint sB = my_beamB.x & 0xFFFFu;
            const float pcB = as_float(my_beamB.y);

            if (kt == 0) {
                const ushort seA = kroq_salt_state(sA, t, 0, step_salt);
                const ushort seB = kroq_salt_state(sB, t, 0, step_salt);
                const float cbA = KROQ_CB(seA);
                const float cbB = KROQ_CB(seB);
                const float ecA = fma(cbA, cbA + neg2, 0.0f);
                const float ecB = fma(cbB, cbB + neg2, 0.0f);
                const float cA = pcA + ecA;
                const float cB = pcB + ecB;
                const float sg_min = sub_group_reduce_min(fmin(cA, cB));
                if (lane == 0) s_wv[sg] = sg_min;
                barrier(CLK_LOCAL_MEM_FENCE);
                float gmin;
#if NSG == 8
                gmin = sub_group_reduce_min((lane < 8) ? s_wv[lane] : INFINITY);
#elif NSG == 16
                gmin = sub_group_reduce_min(s_wv[lane]);
#else
                gmin = sub_group_reduce_min(fmin(s_wv[lane], s_wv[lane + 16]));
#endif
                my_beamA.y = as_uint(cA - gmin);
                my_beamB.y = as_uint(cB - gmin);
                if (is_head) {
                    my_beamA.w = as_uint(as_float(my_beamA.w) + ecA);
                    my_beamB.w = as_uint(as_float(my_beamB.w) + ecB);
                }
                bp_dst[tid]       = (ushort)(tid << 6);
                bp_dst[tid + LWS] = (ushort)((tid + LWS) << 6);
                if (pass != 0 && rslot == (BP_SLM_BATCH - 1)) {
                    barrier(CLK_LOCAL_MEM_FENCE);
                    FLUSH_BP_RING_PASS(t);
                }
                continue;
            }

            const uint baseA = (sA << kt) & 0xFFFFu;
            const uint baseB = (sB << kt) & 0xFFFFu;

            if (kt == 4) {
                DO_PASS12_K4(gmin_adj, lmax_cmp)
                uint m = swar8_notmax(bA0) | (swar8_notmax(bA1) << 8)
                       | (swar8_notmax(bB0) << 16) | (swar8_notmax(bB1) << 24);
                while (m != 0u) {
                    const int idx = (int)ctz(m); m &= (m - 1u);
                    const uint w = (idx < 16) ? ((idx < 8) ? bA0 : bA1) : ((idx < 24) ? bB0 : bB1);
                    HIST_INC((w >> ((idx & 7) << 2)) & 0xFu);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                int tau;
#if USE_FUSED_HIST
                uint wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq;
                KROQ_GET_TAU_AND_PREFIX(tau, wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq);
#else
                KROQ_GET_TAU_ONLY(tau);
#endif
                const uint2 mAlo = swar8_lt_eq_nomask(bA0, (uint)tau);
                const uint2 mAhi = swar8_lt_eq_nomask(bA1, (uint)tau);
                const uint2 mBlo = swar8_lt_eq_nomask(bB0, (uint)tau);
                const uint2 mBhi = swar8_lt_eq_nomask(bB1, (uint)tau);
                uint mltAB = mAlo.x | (mAhi.x << 8) | (mBlo.x << 16) | (mBhi.x << 24);
                uint meqAB = mAlo.y | (mAhi.y << 8) | (mBlo.y << 16) | (mBhi.y << 24);
                if (tau == 15) {
                    uint lm = 0u;
                    uint pp2A = baseA * KROQ_MUL1_MULT, pp2B = baseB * KROQ_MUL1_MULT;
                    #pragma unroll 1
                    for (int d = 0; d < 16; ++d) {
                        const float cbA = KROQ_CB_PP(baseA | (uint)d, pp2A);
                        const float cbB = KROQ_CB_PP(baseB | (uint)d, pp2B);
                        if (fma(cbA, cbA + neg2, pcA) <= lmax_cmp) lm |= (1u << d);
                        if (fma(cbB, cbB + neg2, pcB) <= lmax_cmp) lm |= (1u << (d + 16));
                        pp2A += KROQ_MUL1_MULT; pp2B += KROQ_MUL1_MULT;
                    }
                    meqAB = lm & ~mltAB;
                }
                KROQ_COMPUTE_BASES_32(mltAB, meqAB, base_lt, base_eq)
                KROQ_EMIT_LOOP(4, 15, mltAB, meqAB, base_lt, base_eq, gmin_adj, is_head);
            } else if (kt == 3) {
                DO_PASS12_K3(gmin_adj, lmax_cmp)
                uint m = swar8_notmax(bA0) | (swar8_notmax(bB0) << 8);
                while (m != 0u) {
                    const int idx = (int)ctz(m); m &= (m - 1u);
                    const uint w = (idx < 8) ? bA0 : bB0;
                    HIST_INC((w >> ((idx & 7) << 2)) & 0xFu);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                int tau;
#if USE_FUSED_HIST
                uint wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq;
                KROQ_GET_TAU_AND_PREFIX(tau, wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq);
#else
                KROQ_GET_TAU_ONLY(tau);
#endif
                const uint2 mA = swar8_lt_eq_nomask(bA0, (uint)tau);
                const uint2 mB = swar8_lt_eq_nomask(bB0, (uint)tau);
                uint mltAB = mA.x | (mB.x << 8);
                uint meqAB = mA.y | (mB.y << 8);
                if (tau == 15) {
                    uint lm = 0u;
                    uint pp2A = baseA * KROQ_MUL1_MULT, pp2B = baseB * KROQ_MUL1_MULT;
                    #pragma unroll 1
                    for (int d = 0; d < 8; ++d) {
                        const float cbA = KROQ_CB_PP(baseA | (uint)d, pp2A);
                        const float cbB = KROQ_CB_PP(baseB | (uint)d, pp2B);
                        if (fma(cbA, cbA + neg2, pcA) <= lmax_cmp) lm |= (1u << d);
                        if (fma(cbB, cbB + neg2, pcB) <= lmax_cmp) lm |= (1u << (d + 8));
                        pp2A += KROQ_MUL1_MULT; pp2B += KROQ_MUL1_MULT;
                    }
                    meqAB = lm & ~mltAB;
                }
                KROQ_COMPUTE_BASES_32(mltAB, meqAB, base_lt, base_eq)
                KROQ_EMIT_LOOP(3, 7, mltAB, meqAB, base_lt, base_eq, gmin_adj, is_head);
            } else if (kt == 2) {
                DO_PASS12_K2(gmin_adj, lmax_cmp)
                uint m = swar8_notmax(bAB);
                while (m != 0u) {
                    const int idx = (int)ctz(m); m &= (m - 1u);
                    HIST_INC((bAB >> (idx << 2)) & 0xFu);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                int tau;
#if USE_FUSED_HIST
                uint wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq;
                KROQ_GET_TAU_AND_PREFIX(tau, wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq);
#else
                KROQ_GET_TAU_ONLY(tau);
#endif
                const uint2 mAB = swar8_lt_eq_nomask(bAB, (uint)tau);
                uint mltAB = mAB.x;
                uint meqAB = mAB.y;
                if (tau == 15) {
                    uint lm = 0u;
                    uint pp2A = baseA * KROQ_MUL1_MULT, pp2B = baseB * KROQ_MUL1_MULT;
                    #pragma unroll 1
                    for (int d = 0; d < 4; ++d) {
                        const float cbA = KROQ_CB_PP(baseA | (uint)d, pp2A);
                        const float cbB = KROQ_CB_PP(baseB | (uint)d, pp2B);
                        if (fma(cbA, cbA + neg2, pcA) <= lmax_cmp) lm |= (1u << d);
                        if (fma(cbB, cbB + neg2, pcB) <= lmax_cmp) lm |= (1u << (d + 4));
                        pp2A += KROQ_MUL1_MULT; pp2B += KROQ_MUL1_MULT;
                    }
                    meqAB = lm & ~mltAB;
                }
                KROQ_COMPUTE_BASES_32(mltAB, meqAB, base_lt, base_eq)
                KROQ_EMIT_LOOP(2, 3, mltAB, meqAB, base_lt, base_eq, gmin_adj, is_head);
            } else if (kt == 1) {
                DO_PASS12_K1(gmin_adj, lmax_cmp)
                uint m = swar8_notmax(bAB) & 0xFu;
                while (m != 0u) {
                    const int idx = (int)ctz(m); m &= (m - 1u);
                    HIST_INC((bAB >> (idx << 2)) & 0xFu);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                int tau;
#if USE_FUSED_HIST
                uint wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq;
                KROQ_GET_TAU_AND_PREFIX(tau, wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq);
#else
                KROQ_GET_TAU_ONLY(tau);
#endif
                const uint2 mAB = swar8_lt_eq_nomask(bAB, (uint)tau);
                uint mltAB = mAB.x & 0xFu;
                uint meqAB = mAB.y & 0xFu;
                if (tau == 15) {
                    uint lm = 0u;
                    uint pp2A = baseA * KROQ_MUL1_MULT, pp2B = baseB * KROQ_MUL1_MULT;
                    #pragma unroll 1
                    for (int d = 0; d < 2; ++d) {
                        const float cbA = KROQ_CB_PP(baseA | (uint)d, pp2A);
                        const float cbB = KROQ_CB_PP(baseB | (uint)d, pp2B);
                        if (fma(cbA, cbA + neg2, pcA) <= lmax_cmp) lm |= (1u << d);
                        if (fma(cbB, cbB + neg2, pcB) <= lmax_cmp) lm |= (1u << (d + 2));
                        pp2A += KROQ_MUL1_MULT; pp2B += KROQ_MUL1_MULT;
                    }
                    meqAB = lm & ~mltAB;
                }
                KROQ_COMPUTE_BASES_32(mltAB, meqAB, base_lt, base_eq)
                KROQ_EMIT_LOOP(1, 1, mltAB, meqAB, base_lt, base_eq, gmin_adj, is_head);
            } else {
                // V4.1 Merged Fast Path for kt in {5, 6}: D in {32, 64} -> Branchless Packed-Key Top-4!
                // Eliminates the 9.5x 3x-recompute FP32 cliff while preserving 2-pass circular & 0-ULP ABI.
                const int D = 1 << kt;
                DO_PASS12_TOP4(D, "unroll 2", gmin_adj, lmax_cmp)
                uint m = swar8_notmax(bAB);
                while (m != 0u) {
                    const int idx = (int)ctz(m); m &= (m - 1u);
                    HIST_INC((bAB >> (idx << 2)) & 0xFu);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                int tau;
#if USE_FUSED_HIST
                uint wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq;
                KROQ_GET_TAU_AND_PREFIX(tau, wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq);
#else
                KROQ_GET_TAU_ONLY(tau);
#endif
                const uint2 mAB = swar8_lt_eq_nomask(bAB, (uint)tau);
                uint mltAB = mAB.x;
                uint meqAB = mAB.y;
                if (tau == 15) {
                    KROQ_TAU15_TOP4_MASK(meqAB, mltAB, lmax_cmp);
                }
                KROQ_COMPUTE_BASES_32(mltAB, meqAB, base_lt, base_eq)
                KROQ_EMIT_TOP4_LOOP(mltAB, meqAB, base_lt, base_eq, gmin_adj);
            }

            barrier(CLK_LOCAL_MEM_FENCE);
            my_beamA = l_beam[tid];
            my_beamB = l_beam[tid + LWS];
            if (pass != 0) FLUSH_BP_RING_PASS(t);
            }
        }

        // Exact Forced-Tail Closure at t_last_free .. 255 ending deterministically at s_star!
        float my_best = INFINITY;
        int my_pack = 0;
        {
            const int kt_lf = step_kt_n16(n16, t_last_free);
            const int ra_lf = (int)l_ra[t_last_free - (KROQ_TILE_LEN - 32)];
            const int n_fix = (ra_lf < 16) ? min(16 - ra_lf, kt_lf) : 0;
            const int n_free = kt_lf - n_fix;
            const int n_choices = 1 << n_free;
            const uint fix_val = (n_fix > 0) ? ((s_star >> ra_lf) & ((1u << n_fix) - 1u)) : 0u;
            const float n2_lf = -2.0f * l_x[t_last_free];

            for (int ab = 0; ab < 2; ++ab) {
                const uint s_cur = (ab == 0) ? (my_beamA.x & 0xFFFFu) : (my_beamB.x & 0xFFFFu);
                const float pc_cur = (ab == 0) ? as_float(my_beamA.y) : as_float(my_beamB.y);
                const int slot = (ab == 0) ? tid : (tid + LWS);
                const uint base_s = (s_cur << kt_lf) & 0xFFFFu;
                #pragma unroll 1
                for (int f = 0; f < n_choices; ++f) {
                    const uint d = ((uint)f << n_fix) | fix_val;
                    uint st_la = base_s | d;
                    const ushort se0 = kroq_salt_state(st_la, t_last_free, kt_lf, step_salt);
                    const float cb0 = KROQ_CB(se0);
                    float c = fma(cb0, cb0 + n2_lf, pc_cur);
                    #pragma unroll 1
                    for (int tt = t_last_free + 1; tt < KROQ_TILE_LEN; ++tt) {
                        const int ktt = step_kt_n16(n16, tt);
                        const int ratt = (int)l_ra[tt - (KROQ_TILE_LEN - 32)];
                        const uint dtt = (ktt > 0) ? ((s_star >> ratt) & ((1u << ktt) - 1u)) : 0u;
                        st_la = (ktt > 0) ? (((st_la << ktt) | dtt) & 0xFFFFu) : st_la;
                        const ushort set = kroq_salt_state(st_la, tt, ktt, step_salt);
                        const float cbt = KROQ_CB(set);
                        c = fma(cbt, fma(-2.0f, l_x[tt], cbt), c);
                    }
                    if (c < my_best) {
                        my_best = c;
                        my_pack = (slot << 6) | (int)d;
                    }
                }
            }
        }

        const float sg_best = sub_group_reduce_min(my_best);
        const int sg_pack = sub_group_reduce_min((my_best == sg_best) ? my_pack : 0x7FFFFFFF);
        if (lane == 0) { s_wv[sg] = sg_best; s_wi[sg] = sg_pack; }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        if (tid == 0) {
            float bv = s_wv[0]; int bp_win = s_wi[0];
            for (int i = 1; i < NSG; ++i) {
                if (s_wv[i] < bv || (s_wv[i] == bv && s_wi[i] < bp_win)) { bv = s_wv[i]; bp_win = s_wi[i]; }
            }
            l_st[t_last_free] = (ushort)(bp_win & 0x3Fu);
            for (int tt = t_last_free + 1; tt < KROQ_TILE_LEN; ++tt) {
                const int ktt = step_kt_n16(n16, tt);
                const int ratt = (int)l_ra[tt - (KROQ_TILE_LEN - 32)];
                l_st[tt] = (ushort)((ktt > 0) ? ((s_star >> ratt) & ((1u << ktt) - 1u)) : 0u);
            }
            const int ring_base = (t_last_free - 1) & ~(BP_SLM_BATCH - 1);
            int cur = bp_win >> 6;
            for (int t = t_last_free - 1; t >= 0; --t) {
                const ushort v = (t >= ring_base)
                               ? l_bp_ring[(t & (BP_SLM_BATCH - 1)) * K_BEAM + cur]
                               : bp_buf[(size_t)t * (size_t)K_BEAM + (size_t)cur];
                const int kt = step_kt_n16(n16, t);
                l_st[t] = (ushort)((uint)v & ((1u << kt) - 1u));
                cur = (int)(v >> 6);
            }
            int tail_start = KROQ_TILE_LEN;
            int tail_bits = 0;
            while (tail_start > 0 && tail_bits < 16) {
                tail_start--;
                tail_bits += step_kt_n16(n16, tail_start);
            }
            uint st = 0u;
            for (int t = tail_start; t < KROQ_TILE_LEN; ++t) {
                const int kt = step_kt_n16(n16, t);
                st = ((st << kt) | ((uint)l_st[t] & ((1u << kt) - 1u))) & 0xFFFFu;
            }
            for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                const int kt = step_kt_n16(n16, t);
                st = ((st << kt) | ((uint)l_st[t] & ((1u << kt) - 1u))) & 0xFFFFu;
                l_st[t] = (ushort)st;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (out_states != 0 || out_q != 0) {
            __global ushort* dst_s = (out_states != 0) ? (out_states + (size_t)tile * (size_t)KROQ_TILE_LEN) : 0;
            __global float*  dst_q = (out_q != 0)      ? (out_q + (size_t)tile * (size_t)KROQ_TILE_LEN)      : 0;
            for (int t = tid; t < KROQ_TILE_LEN; t += LWS) {
                const ushort st = l_st[t];
                const int kt = step_kt_n16(n16, t);
                const ushort se = kroq_salt_state(st, t, kt, step_salt);
                if (dst_s != 0) dst_s[t] = se;
                if (dst_q != 0) dst_q[t] = KROQ_CB(se);
            }
        }
        if (out_packed != 0) {
            __global ushort* pk_row = out_packed + (size_t)tile * (size_t)total_words;
            for (int w = tid; w < total_words; w += LWS) {
                const int lo_bit = w * 16;
                const int hi_bit = lo_bit + 16;
                const int t_start = max(0, (lo_bit * 16) / n16 - 4);
                const int t_end = min(KROQ_TILE_LEN - 1, (hi_bit * 16) / n16 + 4);
                uint word = 0u;
                for (int t = t_start; t <= t_end; ++t) {
                    const int eb = end_bit_n16(n16, t);
                    const int kt = step_kt_n16(n16, t);
                    const int sb = eb - kt;
                    if (kt == 0 || eb <= lo_bit || sb >= hi_bit) continue;
                    const uint dt = (uint)l_st[t] & ((1u << kt) - 1u);
                    const int c0 = max(sb, lo_bit);
                    const int c1 = min(eb, hi_bit);
                    const int src_shift = eb - c1;
                    const int width = c1 - c0;
                    const uint bits = (dt >> src_shift) & ((1u << width) - 1u);
                    const int dst_shift = hi_bit - c1;
                    word |= (bits << dst_shift);
                }
                pk_row[w] = (ushort)word;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#if USE_FUSED_HIST
#define STEP_SPEC_K4(IS_HEAD) do { \
    const float xt_val = l_x[t]; \
    const float neg2 = -2.0f * xt_val; \
    const int rslot = t & (BP_SLM_BATCH - 1); \
    __local ushort* bp_dst = l_bp_ring + rslot * K_BEAM; \
    const uint baseA = (my_beamA.x << 4) & 0xFFFFu; \
    const uint baseB = (my_beamB.x << 4) & 0xFFFFu; \
    const float pcA = as_float(my_beamA.y); \
    const float pcB = as_float(my_beamB.y); \
    DO_PASS12_K4(gmin_adj, lmax_cmp) \
    uint m = swar8_notmax(bA0) | (swar8_notmax(bA1) << 8) \
           | (swar8_notmax(bB0) << 16) | (swar8_notmax(bB1) << 24); \
    while (m != 0u) { \
        const int idx = (int)ctz(m); m &= (m - 1u); \
        const uint w = (idx < 16) ? ((idx < 8) ? bA0 : bA1) : ((idx < 24) ? bB0 : bB1); \
        HIST_INC((w >> ((idx & 7) << 2)) & 0xFu); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int tau; uint wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq; \
    KROQ_GET_TAU_AND_PREFIX(tau, wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq); \
    const uint2 mAlo = swar8_lt_eq_nomask(bA0, (uint)tau); \
    const uint2 mAhi = swar8_lt_eq_nomask(bA1, (uint)tau); \
    const uint2 mBlo = swar8_lt_eq_nomask(bB0, (uint)tau); \
    const uint2 mBhi = swar8_lt_eq_nomask(bB1, (uint)tau); \
    uint mltAB = mAlo.x | (mAhi.x << 8) | (mBlo.x << 16) | (mBhi.x << 24); \
    uint meqAB = mAlo.y | (mAhi.y << 8) | (mBlo.y << 16) | (mBhi.y << 24); \
    if (tau == 15) { \
        uint lm = 0u; \
        uint pp2A = baseA * KROQ_MUL1_MULT, pp2B = baseB * KROQ_MUL1_MULT; \
        _Pragma("unroll 1") \
        for (int d = 0; d < 16; ++d) { \
            const float cbA = KROQ_CB_PP(baseA | (uint)d, pp2A); \
            const float cbB = KROQ_CB_PP(baseB | (uint)d, pp2B); \
            if (fma(cbA, cbA + neg2, pcA) <= lmax_cmp) lm |= (1u << d); \
            if (fma(cbB, cbB + neg2, pcB) <= lmax_cmp) lm |= (1u << (d + 16)); \
            pp2A += KROQ_MUL1_MULT; pp2B += KROQ_MUL1_MULT; \
        } \
        meqAB = lm & ~mltAB; \
    } \
    KROQ_COMPUTE_BASES_32(mltAB, meqAB, base_lt, base_eq) \
    KROQ_EMIT_LOOP(4, 15, mltAB, meqAB, base_lt, base_eq, gmin_adj, IS_HEAD); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    my_beamA = l_beam[tid]; \
    my_beamB = l_beam[tid + LWS]; \
    if (pass != 0) FLUSH_BP_RING_PASS(t); \
} while (0)

// =========================================================================

// 2. SPECIALIZED k4 KERNEL: n16 == 64 (4.0 bpw), step_salt == 0 (v3 2-pass circular)
// =========================================================================
__kernel __attribute__((reqd_work_group_size(LWS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
void kroq_beam_encode_wg_k4(
    __global const float* restrict x_all,
    __global const float* restrict lut,
    __global const float* restrict sort_val,
    __global const ushort* restrict sort_state,
    const int n16,
    const int n_tiles,
    const int total_words,
    __global ushort* restrict scratch_bp,
    __global ushort* restrict out_packed,
    __global ushort* restrict out_states,
    __global float* restrict out_q,
    const int step_salt
) {
    (void)lut; (void)n16; (void)total_words; (void)step_salt;
    const int tid = (int)get_local_id(0);
    const int sg = tid >> 4;
    const int lane = tid & 15;
    const int slot_id = (int)get_group_id(0);
    const int n_slots = (int)get_num_groups(0);

    __local uint4  l_beam[K_BEAM];
    __local uint   l_hist[HIST_LEN];
    __local ushort l_bp_ring[BP_SLM_BATCH * K_BEAM];
    __local float  l_x[KROQ_TILE_LEN];
#if !USE_FUSED_HIST
    __local uint   s_sub_lt[NSG];
#endif
    __local uint   s_sub_eq[NSG];
    __local float  s_wv[NSG];
    __local float  s_wmax[NSG];
    __local float  s_wsum[NSG];
    __local int    s_wi[NSG];
    __local int    s_t0_lo;
    __local uint   s_star_loc;
    __local ushort* l_st = (__local ushort*)l_beam;

    __global ushort* bp_buf = scratch_bp + (size_t)slot_id * (size_t)(KROQ_TILE_LEN * K_BEAM);

    for (int tile = slot_id; tile < n_tiles; tile += n_slots) {
        __global const float* xt = x_all + (size_t)tile * (size_t)KROQ_TILE_LEN;
        for (int i = tid; i < KROQ_TILE_LEN; i += LWS) l_x[i] = xt[i];
        if (tid == 0) {
            const float x0_s = xt[224];
            int lo = 0, hi = 65536;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (sort_val[mid] < x0_s) lo = mid + 1; else hi = mid;
            }
            s_t0_lo = lo;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint4 my_beamA, my_beamB;
        uint s_star = 0u;
        int t_exp = 0;

        for (int pass = 0; pass < 2; ++pass) {
            int n_loop;
            if (pass == 0) {
                KROQ_INIT_AT_T(224);
                n_loop = 31 + 16;
            } else {
                KROQ_PICK_SSTAR_FROM_PASS1(s_star);
                #define _GET_KT_K4(TT) 4
                KROQ_PASS2_SEED_FROM_SSTAR(s_star, _GET_KT_K4, 0, t_exp);
                #undef _GET_KT_K4
                n_loop = 251 - t_exp;
            }
            for (int si = 0; si < n_loop; ++si) {
                int t;
                if (pass == 0) {
                    if (si == 31) {
                        my_beamA.z = my_beamA.x & 0xFFFFu;
                        my_beamB.z = my_beamB.x & 0xFFFFu;
                    }
                    t = (225 + si) & 255;
                } else {
                    t = t_exp + si;
                }
                STEP_SPEC_K4(0);
            }
        }

        // Exact Forced-Tail Closure at t_last_free = 251 (4 free bits -> 16 choices, 4 forced nibbles 252..255)
        float my_best = INFINITY;
        int my_pack = 0;
        {
            const float n2_251 = -2.0f * l_x[251];
            const float n2_252 = -2.0f * l_x[252];
            const float n2_253 = -2.0f * l_x[253];
            const float n2_254 = -2.0f * l_x[254];
            const float n2_255 = -2.0f * l_x[255];
            const uint d252 = (s_star >> 12) & 0xFu;
            const uint d253 = (s_star >> 8)  & 0xFu;
            const uint d254 = (s_star >> 4)  & 0xFu;
            const uint d255 =  s_star        & 0xFu;
            const float cb255 = KROQ_CB(s_star);
            const float c255 = fma(cb255, cb255 + n2_255, 0.0f);
            for (int ab = 0; ab < 2; ++ab) {
                const uint s_cur = (ab == 0) ? (my_beamA.x & 0xFFFFu) : (my_beamB.x & 0xFFFFu);
                const float pc_cur = (ab == 0) ? as_float(my_beamA.y) : as_float(my_beamB.y);
                const int slot = (ab == 0) ? tid : (tid + LWS);
                const uint base_s = (s_cur << 4) & 0xFFFFu;
                #pragma unroll 1
                for (uint d = 0u; d < 16u; ++d) {
                    const uint s251 = base_s | d;
                    const uint s252 = ((s251 << 4) | d252) & 0xFFFFu;
                    const uint s253 = ((s252 << 4) | d253) & 0xFFFFu;
                    const uint s254 = ((s253 << 4) | d254) & 0xFFFFu;
                    const float cb1 = KROQ_CB(s251);
                    const float cb2 = KROQ_CB(s252);
                    const float cb3 = KROQ_CB(s253);
                    const float cb4 = KROQ_CB(s254);
                    float c = fma(cb1, cb1 + n2_251, pc_cur);
                    c = fma(cb2, cb2 + n2_252, c);
                    c = fma(cb3, cb3 + n2_253, c);
                    c = fma(cb4, cb4 + n2_254, c) + c255;
                    if (c < my_best) {
                        my_best = c;
                        my_pack = (slot << 6) | (int)d;
                    }
                }
            }
        }

        const float sg_best = sub_group_reduce_min(my_best);
        const int sg_pack = sub_group_reduce_min((my_best == sg_best) ? my_pack : 0x7FFFFFFF);
        if (lane == 0) { s_wv[sg] = sg_best; s_wi[sg] = sg_pack; }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        if (tid == 0) {
            float bv = s_wv[0]; int bp_win = s_wi[0];
            for (int i = 1; i < NSG; ++i) {
                if (s_wv[i] < bv || (s_wv[i] == bv && s_wi[i] < bp_win)) { bv = s_wv[i]; bp_win = s_wi[i]; }
            }
            l_st[251] = (ushort)(bp_win & 0xFu);
            l_st[252] = (ushort)((s_star >> 12) & 0xFu);
            l_st[253] = (ushort)((s_star >> 8)  & 0xFu);
            l_st[254] = (ushort)((s_star >> 4)  & 0xFu);
            l_st[255] = (ushort)(s_star & 0xFu);
            const int ring_base = 250 & ~(BP_SLM_BATCH - 1);
            int cur = bp_win >> 6;
            for (int t = 250; t >= 0; --t) {
                const ushort v = (t >= ring_base)
                               ? l_bp_ring[(t & (BP_SLM_BATCH - 1)) * K_BEAM + cur]
                               : bp_buf[(size_t)t * (size_t)K_BEAM + (size_t)cur];
                l_st[t] = (ushort)(v & 0xFu);
                cur = (int)(v >> 6);
            }
            uint s = 0u;
            for (int t = KROQ_TILE_LEN - 4; t < KROQ_TILE_LEN; ++t) s = ((s << 4) | (uint)l_st[t]) & 0xFFFFu;
            for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                s = ((s << 4) | (uint)l_st[t]) & 0xFFFFu;
                l_st[t] = (ushort)s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (out_states != 0) {
            __global ushort* dst = out_states + (size_t)tile * (size_t)KROQ_TILE_LEN;
            for (int t = tid; t < KROQ_TILE_LEN; t += LWS) dst[t] = l_st[t];
        }
        if (out_q != 0) {
            __global float* dst = out_q + (size_t)tile * (size_t)KROQ_TILE_LEN;
            for (int t = tid; t < KROQ_TILE_LEN; t += LWS) dst[t] = KROQ_CB(l_st[t]);
        }
        if (out_packed != 0 && tid < 64) {
            __global ushort* dst = out_packed + (size_t)tile * 64u;
            const int base_t = tid << 2;
            const uint w = (((uint)l_st[base_t + 0] & 0xFu) << 12)
                         | (((uint)l_st[base_t + 1] & 0xFu) << 8)
                         | (((uint)l_st[base_t + 2] & 0xFu) << 4)
                         | (((uint)l_st[base_t + 3] & 0xFu));
            dst[tid] = (ushort)w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#define STEP_SPEC_K3(IS_HEAD) do { \
    const float xt_val = l_x[t]; \
    const float neg2 = -2.0f * xt_val; \
    const int rslot = t & (BP_SLM_BATCH - 1); \
    __local ushort* bp_dst = l_bp_ring + rslot * K_BEAM; \
    const uint baseA = (my_beamA.x << 3) & 0xFFFFu; \
    const uint baseB = (my_beamB.x << 3) & 0xFFFFu; \
    const float pcA = as_float(my_beamA.y); \
    const float pcB = as_float(my_beamB.y); \
    DO_PASS12_K3(gmin_adj, lmax_cmp) \
    uint m = swar8_notmax(bA0) | (swar8_notmax(bB0) << 8); \
    while (m != 0u) { \
        const int idx = (int)ctz(m); m &= (m - 1u); \
        const uint w = (idx < 8) ? bA0 : bB0; \
        HIST_INC((w >> ((idx & 7) << 2)) & 0xFu); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int tau; uint wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq; \
    KROQ_GET_TAU_AND_PREFIX(tau, wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq); \
    const uint2 mA = swar8_lt_eq_nomask(bA0, (uint)tau); \
    const uint2 mB = swar8_lt_eq_nomask(bB0, (uint)tau); \
    uint mltAB = mA.x | (mB.x << 8); \
    uint meqAB = mA.y | (mB.y << 8); \
    if (tau == 15) { \
        uint lm = 0u; \
        uint pp2A = baseA * KROQ_MUL1_MULT, pp2B = baseB * KROQ_MUL1_MULT; \
        _Pragma("unroll 1") \
        for (int d = 0; d < 8; ++d) { \
            const float cbA = KROQ_CB_PP(baseA | (uint)d, pp2A); \
            const float cbB = KROQ_CB_PP(baseB | (uint)d, pp2B); \
            if (fma(cbA, cbA + neg2, pcA) <= lmax_cmp) lm |= (1u << d); \
            if (fma(cbB, cbB + neg2, pcB) <= lmax_cmp) lm |= (1u << (d + 8)); \
            pp2A += KROQ_MUL1_MULT; pp2B += KROQ_MUL1_MULT; \
        } \
        meqAB = lm & ~mltAB; \
    } \
    KROQ_COMPUTE_BASES_32(mltAB, meqAB, base_lt, base_eq) \
    KROQ_EMIT_LOOP(3, 7, mltAB, meqAB, base_lt, base_eq, gmin_adj, IS_HEAD); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    my_beamA = l_beam[tid]; \
    my_beamB = l_beam[tid + LWS]; \
    if (pass != 0) FLUSH_BP_RING_PASS(t); \
} while (0)

// =========================================================================

// 3. SPECIALIZED k3 KERNEL: n16 == 48 (3.0 bpw), step_salt == 0 (v3 2-pass circular)
// =========================================================================
__kernel __attribute__((reqd_work_group_size(LWS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
void kroq_beam_encode_wg_k3(
    __global const float* restrict x_all,
    __global const float* restrict lut,
    __global const float* restrict sort_val,
    __global const ushort* restrict sort_state,
    const int n16,
    const int n_tiles,
    const int total_words,
    __global ushort* restrict scratch_bp,
    __global ushort* restrict out_packed,
    __global ushort* restrict out_states,
    __global float* restrict out_q,
    const int step_salt
) {
    (void)lut; (void)n16; (void)total_words; (void)step_salt;
    const int tid = (int)get_local_id(0);
    const int sg = tid >> 4;
    const int lane = tid & 15;
    const int slot_id = (int)get_group_id(0);
    const int n_slots = (int)get_num_groups(0);

    __local uint4  l_beam[K_BEAM];
    __local uint   l_hist[HIST_LEN];
    __local ushort l_bp_ring[BP_SLM_BATCH * K_BEAM];
    __local float  l_x[KROQ_TILE_LEN];
#if !USE_FUSED_HIST
    __local uint   s_sub_lt[NSG];
#endif
    __local uint   s_sub_eq[NSG];
    __local float  s_wv[NSG];
    __local float  s_wmax[NSG];
    __local float  s_wsum[NSG];
    __local int    s_wi[NSG];
    __local int    s_t0_lo;
    __local uint   s_star_loc;
    __local ushort* l_st = (__local ushort*)l_beam;

    __global ushort* bp_buf = scratch_bp + (size_t)slot_id * (size_t)(KROQ_TILE_LEN * K_BEAM);

    for (int tile = slot_id; tile < n_tiles; tile += n_slots) {
        __global const float* xt = x_all + (size_t)tile * (size_t)KROQ_TILE_LEN;
        for (int i = tid; i < KROQ_TILE_LEN; i += LWS) l_x[i] = xt[i];
        if (tid == 0) {
            const float x0_s = xt[224];
            int lo = 0, hi = 65536;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (sort_val[mid] < x0_s) lo = mid + 1; else hi = mid;
            }
            s_t0_lo = lo;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint4 my_beamA, my_beamB;
        uint s_star = 0u;
        int t_exp = 0;

        for (int pass = 0; pass < 2; ++pass) {
            int n_loop;
            if (pass == 0) {
                KROQ_INIT_AT_T(224);
                n_loop = 31 + 16;
            } else {
                KROQ_PICK_SSTAR_FROM_PASS1(s_star);
                #define _GET_KT_K3(TT) 3
                KROQ_PASS2_SEED_FROM_SSTAR(s_star, _GET_KT_K3, 0, t_exp);
                #undef _GET_KT_K3
                n_loop = 250 - t_exp;
            }
            for (int si = 0; si < n_loop; ++si) {
                int t;
                if (pass == 0) {
                    if (si == 31) {
                        my_beamA.z = my_beamA.x & 0xFFFFu;
                        my_beamB.z = my_beamB.x & 0xFFFFu;
                    }
                    t = (225 + si) & 255;
                } else {
                    t = t_exp + si;
                }
                STEP_SPEC_K3(0);
            }
        }

        // Exact Forced-Tail Closure at t_last_free = 250 (2 free bits + 1 fixed bit -> 4 choices, 5 forced steps 251..255)
        float my_best = INFINITY;
        int my_pack = 0;
        {
            const uint fix250 = (s_star >> 15) & 1u;
            const uint d251 = (s_star >> 12) & 7u;
            const uint d252 = (s_star >> 9)  & 7u;
            const uint d253 = (s_star >> 6)  & 7u;
            const uint d254 = (s_star >> 3)  & 7u;
            const uint d255 =  s_star        & 7u;
            const float n2_250 = -2.0f * l_x[250];
            const float n2_251 = -2.0f * l_x[251];
            const float n2_252 = -2.0f * l_x[252];
            const float n2_253 = -2.0f * l_x[253];
            const float n2_254 = -2.0f * l_x[254];
            const float n2_255 = -2.0f * l_x[255];
            const float cb255 = KROQ_CB(s_star);
            const float c255 = fma(cb255, cb255 + n2_255, 0.0f);
            for (int ab = 0; ab < 2; ++ab) {
                const uint s_cur = (ab == 0) ? (my_beamA.x & 0xFFFFu) : (my_beamB.x & 0xFFFFu);
                const float pc_cur = (ab == 0) ? as_float(my_beamA.y) : as_float(my_beamB.y);
                const int slot = (ab == 0) ? tid : (tid + LWS);
                const uint base_s = (s_cur << 3) & 0xFFFFu;
                #pragma unroll 1
                for (uint f = 0u; f < 4u; ++f) {
                    const uint d = (f << 1) | fix250;
                    const uint s250 = base_s | d;
                    const uint s251 = ((s250 << 3) | d251) & 0xFFFFu;
                    const uint s252 = ((s251 << 3) | d252) & 0xFFFFu;
                    const uint s253 = ((s252 << 3) | d253) & 0xFFFFu;
                    const uint s254 = ((s253 << 3) | d254) & 0xFFFFu;
                    const float cb0 = KROQ_CB(s250);
                    const float cb1 = KROQ_CB(s251);
                    const float cb2 = KROQ_CB(s252);
                    const float cb3 = KROQ_CB(s253);
                    const float cb4 = KROQ_CB(s254);
                    float c = fma(cb0, cb0 + n2_250, pc_cur);
                    c = fma(cb1, cb1 + n2_251, c);
                    c = fma(cb2, cb2 + n2_252, c);
                    c = fma(cb3, cb3 + n2_253, c);
                    c = fma(cb4, cb4 + n2_254, c) + c255;
                    if (c < my_best) {
                        my_best = c;
                        my_pack = (slot << 6) | (int)d;
                    }
                }
            }
        }

        const float sg_best = sub_group_reduce_min(my_best);
        const int sg_pack = sub_group_reduce_min((my_best == sg_best) ? my_pack : 0x7FFFFFFF);
        if (lane == 0) { s_wv[sg] = sg_best; s_wi[sg] = sg_pack; }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        if (tid == 0) {
            float bv = s_wv[0]; int bp_win = s_wi[0];
            for (int i = 1; i < NSG; ++i) {
                if (s_wv[i] < bv || (s_wv[i] == bv && s_wi[i] < bp_win)) { bv = s_wv[i]; bp_win = s_wi[i]; }
            }
            l_st[250] = (ushort)(bp_win & 7u);
            l_st[251] = (ushort)((s_star >> 12) & 7u);
            l_st[252] = (ushort)((s_star >> 9)  & 7u);
            l_st[253] = (ushort)((s_star >> 6)  & 7u);
            l_st[254] = (ushort)((s_star >> 3)  & 7u);
            l_st[255] = (ushort)(s_star & 7u);
            const int ring_base = 249 & ~(BP_SLM_BATCH - 1);
            int cur = bp_win >> 6;
            for (int t = 249; t >= 0; --t) {
                const ushort v = (t >= ring_base)
                               ? l_bp_ring[(t & (BP_SLM_BATCH - 1)) * K_BEAM + cur]
                               : bp_buf[(size_t)t * (size_t)K_BEAM + (size_t)cur];
                l_st[t] = (ushort)(v & 7u);
                cur = (int)(v >> 6);
            }
            uint s = 0u;
            for (int t = KROQ_TILE_LEN - 6; t < KROQ_TILE_LEN; ++t) s = ((s << 3) | (uint)l_st[t]) & 0xFFFFu;
            for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                s = ((s << 3) | (uint)l_st[t]) & 0xFFFFu;
                l_st[t] = (ushort)s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (out_states != 0) {
            __global ushort* dst = out_states + (size_t)tile * (size_t)KROQ_TILE_LEN;
            for (int t = tid; t < KROQ_TILE_LEN; t += LWS) dst[t] = l_st[t];
        }
        if (out_q != 0) {
            __global float* dst = out_q + (size_t)tile * (size_t)KROQ_TILE_LEN;
            for (int t = tid; t < KROQ_TILE_LEN; t += LWS) dst[t] = KROQ_CB(l_st[t]);
        }
        if (out_packed != 0 && tid < 16) {
            __global ushort* dst = out_packed + (size_t)tile * 48u;
            const int bt = tid << 4;
            ulong bits = 0ul;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                bits = (bits << 3) | ((ulong)l_st[bt + k] & 7ul);
            }
            const int bw = tid * 3;
            dst[bw + 0] = (ushort)((bits >> 32) & 0xFFFFul);
            dst[bw + 1] = (ushort)((bits >> 16) & 0xFFFFul);
            dst[bw + 2] = (ushort)( bits        & 0xFFFFul);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}


#define STEP_SPEC_TOP4(KT_C, D_C, UNROLL_STR) do { \
    const float xt_val = l_x[t]; \
    const float neg2 = -2.0f * xt_val; \
    const int rslot = t & (BP_SLM_BATCH - 1); \
    __local ushort* bp_dst = l_bp_ring + rslot * K_BEAM; \
    const uint baseA = (my_beamA.x << (KT_C)) & 0xFFFFu; \
    const uint baseB = (my_beamB.x << (KT_C)) & 0xFFFFu; \
    const float pcA = as_float(my_beamA.y); \
    const float pcB = as_float(my_beamB.y); \
    DO_PASS12_TOP4(D_C, UNROLL_STR, gmin_adj, lmax_cmp) \
    uint m = swar8_notmax(bAB); \
    while (m != 0u) { \
        const int idx = (int)ctz(m); m &= (m - 1u); \
        HIST_INC((bAB >> (idx << 2)) & 0xFu); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    int tau; uint wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq; \
    KROQ_GET_TAU_AND_PREFIX(tau, wg_tot_lt, wg_sg_pre_lt, wg_sg_pre_eq); \
    const uint2 mAB = swar8_lt_eq_nomask(bAB, (uint)tau); \
    uint mltAB = mAB.x; \
    uint meqAB = mAB.y; \
    if (tau == 15) { \
        KROQ_TAU15_TOP4_MASK(meqAB, mltAB, lmax_cmp); \
    } \
    KROQ_COMPUTE_BASES_32(mltAB, meqAB, base_lt, base_eq) \
    KROQ_EMIT_TOP4_LOOP(mltAB, meqAB, base_lt, base_eq, gmin_adj); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    my_beamA = l_beam[tid]; \
    my_beamB = l_beam[tid + LWS]; \
    if (pass != 0) FLUSH_BP_RING_PASS(t); \
} while (0)

// =========================================================================
// 4. SPECIALIZED k5 KERNEL: n16 == 80 (5.0 bpw), step_salt == 0 (v4 2-pass circular + V4.1 Top-4)
// =========================================================================
__kernel __attribute__((reqd_work_group_size(LWS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
void kroq_beam_encode_wg_k5(
    __global const float* restrict x_all,
    __global const float* restrict lut,
    __global const float* restrict sort_val,
    __global const ushort* restrict sort_state,
    const int n16,
    const int n_tiles,
    const int total_words,
    __global ushort* restrict scratch_bp,
    __global ushort* restrict out_packed,
    __global ushort* restrict out_states,
    __global float* restrict out_q,
    const int step_salt
) {
    (void)lut; (void)n16; (void)total_words; (void)step_salt;
    const int tid = (int)get_local_id(0);
    const int sg = tid >> 4;
    const int lane = tid & 15;
    const int slot_id = (int)get_group_id(0);
    const int n_slots = (int)get_num_groups(0);

    __local uint4  l_beam[K_BEAM];
    __local uint   l_hist[HIST_LEN];
    __local ushort l_bp_ring[BP_SLM_BATCH * K_BEAM];
    __local float  l_x[KROQ_TILE_LEN];
    __local uint   s_sub_eq[NSG];
    __local float  s_wv[NSG];
    __local float  s_wmax[NSG];
    __local float  s_wsum[NSG];
    __local int    s_wi[NSG];
    __local int    s_t0_lo;
    __local uint   s_star_loc;
    __local ushort* l_st = (__local ushort*)l_beam;

    __global ushort* bp_buf = scratch_bp + (size_t)slot_id * (size_t)(KROQ_TILE_LEN * K_BEAM);

    for (int tile = slot_id; tile < n_tiles; tile += n_slots) {
        __global const float* xt = x_all + (size_t)tile * (size_t)KROQ_TILE_LEN;
        for (int i = tid; i < KROQ_TILE_LEN; i += LWS) l_x[i] = xt[i];
        if (tid == 0) {
            const float x0_s = xt[224];
            int lo = 0, hi = 65536;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (sort_val[mid] < x0_s) lo = mid + 1; else hi = mid;
            }
            s_t0_lo = lo;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint4 my_beamA, my_beamB;
        uint s_star = 0u;
        int t_exp = 0;

        for (int pass = 0; pass < 2; ++pass) {
            int n_loop;
            if (pass == 0) {
                KROQ_INIT_AT_T(224);
                n_loop = 31 + 16;
            } else {
                KROQ_PICK_SSTAR_FROM_PASS1(s_star);
                #define _GET_KT_K5(TT) 5
                KROQ_PASS2_SEED_FROM_SSTAR(s_star, _GET_KT_K5, 0, t_exp);
                #undef _GET_KT_K5
                n_loop = 252 - t_exp;
            }
            for (int si = 0; si < n_loop; ++si) {
                int t;
                if (pass == 0) {
                    if (si == 31) {
                        my_beamA.z = my_beamA.x & 0xFFFFu;
                        my_beamB.z = my_beamB.x & 0xFFFFu;
                    }
                    t = (225 + si) & 255;
                } else {
                    t = t_exp + si;
                }
                STEP_SPEC_TOP4(5, 32u, "unroll 4");
            }
        }

        // Exact Forced-Tail Closure at t_last_free = 252 (4 free bits + 1 fixed bit -> 16 choices, 3 forced 5-bit steps 253..255)
        float my_best = INFINITY;
        int my_pack = 0;
        {
            const uint fix252 = (s_star >> 15) & 1u;
            const uint d253 = (s_star >> 10) & 31u;
            const uint d254 = (s_star >> 5)  & 31u;
            const uint d255 =  s_star        & 31u;
            const float n2_252 = -2.0f * l_x[252];
            const float n2_253 = -2.0f * l_x[253];
            const float n2_254 = -2.0f * l_x[254];
            const float n2_255 = -2.0f * l_x[255];
            const float cb255 = KROQ_CB(s_star);
            const float c255 = fma(cb255, cb255 + n2_255, 0.0f);
            for (int ab = 0; ab < 2; ++ab) {
                const uint s_cur = (ab == 0) ? (my_beamA.x & 0xFFFFu) : (my_beamB.x & 0xFFFFu);
                const float pc_cur = (ab == 0) ? as_float(my_beamA.y) : as_float(my_beamB.y);
                const int slot = (ab == 0) ? tid : (tid + LWS);
                const uint base_s = (s_cur << 5) & 0xFFFFu;
                #pragma unroll 1
                for (uint f = 0u; f < 16u; ++f) {
                    const uint d = (f << 1) | fix252;
                    const uint s252 = base_s | d;
                    const uint s253 = ((s252 << 5) | d253) & 0xFFFFu;
                    const uint s254 = ((s253 << 5) | d254) & 0xFFFFu;
                    const float cb2 = KROQ_CB(s252);
                    const float cb3 = KROQ_CB(s253);
                    const float cb4 = KROQ_CB(s254);
                    float c = fma(cb2, cb2 + n2_252, pc_cur);
                    c = fma(cb3, cb3 + n2_253, c);
                    c = fma(cb4, cb4 + n2_254, c) + c255;
                    if (c < my_best) {
                        my_best = c;
                        my_pack = (slot << 6) | (int)d;
                    }
                }
            }
        }

        const float sg_best = sub_group_reduce_min(my_best);
        const int sg_pack = sub_group_reduce_min((my_best == sg_best) ? my_pack : 0x7FFFFFFF);
        if (lane == 0) { s_wv[sg] = sg_best; s_wi[sg] = sg_pack; }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        if (tid == 0) {
            float bv = s_wv[0]; int bp_win = s_wi[0];
            for (int i = 1; i < NSG; ++i) {
                if (s_wv[i] < bv || (s_wv[i] == bv && s_wi[i] < bp_win)) { bv = s_wv[i]; bp_win = s_wi[i]; }
            }
            l_st[252] = (ushort)(bp_win & 31u);
            l_st[253] = (ushort)((s_star >> 10) & 31u);
            l_st[254] = (ushort)((s_star >> 5)  & 31u);
            l_st[255] = (ushort)(s_star & 31u);
            const int ring_base = 251 & ~(BP_SLM_BATCH - 1);
            int cur = bp_win >> 6;
            for (int t = 251; t >= 0; --t) {
                const ushort v = (t >= ring_base)
                               ? l_bp_ring[(t & (BP_SLM_BATCH - 1)) * K_BEAM + cur]
                               : bp_buf[(size_t)t * (size_t)K_BEAM + (size_t)cur];
                l_st[t] = (ushort)(v & 31u);
                cur = (int)(v >> 6);
            }
            uint s = 0u;
            for (int t = KROQ_TILE_LEN - 4; t < KROQ_TILE_LEN; ++t) s = ((s << 5) | (uint)l_st[t]) & 0xFFFFu;
            for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                s = ((s << 5) | (uint)l_st[t]) & 0xFFFFu;
                l_st[t] = (ushort)s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (out_states != 0) {
            __global ushort* dst = out_states + (size_t)tile * (size_t)KROQ_TILE_LEN;
            for (int t = tid; t < KROQ_TILE_LEN; t += LWS) dst[t] = l_st[t];
        }
        if (out_q != 0) {
            __global float* dst = out_q + (size_t)tile * (size_t)KROQ_TILE_LEN;
            for (int t = tid; t < KROQ_TILE_LEN; t += LWS) dst[t] = KROQ_CB(l_st[t]);
        }
        if (out_packed != 0 && tid < 16) {
            __global ushort* dst = out_packed + (size_t)tile * 80u;
            const int bt = tid << 4;
            ulong hi40 = 0ul, lo40 = 0ul;
            #pragma unroll
            for (int k = 0; k < 8; ++k) hi40 = (hi40 << 5) | ((ulong)l_st[bt + k] & 31ul);
            #pragma unroll
            for (int k = 8; k < 16; ++k) lo40 = (lo40 << 5) | ((ulong)l_st[bt + k] & 31ul);
            const int bw = tid * 5;
            dst[bw + 0] = (ushort)((hi40 >> 24) & 0xFFFFul);
            dst[bw + 1] = (ushort)((hi40 >> 8)  & 0xFFFFul);
            dst[bw + 2] = (ushort)(((hi40 & 0xFFul) << 8) | ((lo40 >> 32) & 0xFFul));
            dst[bw + 3] = (ushort)((lo40 >> 16) & 0xFFFFul);
            dst[bw + 4] = (ushort)( lo40        & 0xFFFFul);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// =========================================================================
// 5. SPECIALIZED k6 KERNEL: n16 == 96 (6.0 bpw), step_salt == 0 (v4 2-pass circular + V4.1 Top-4)
// =========================================================================
__kernel __attribute__((reqd_work_group_size(LWS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
void kroq_beam_encode_wg_k6(
    __global const float* restrict x_all,
    __global const float* restrict lut,
    __global const float* restrict sort_val,
    __global const ushort* restrict sort_state,
    const int n16,
    const int n_tiles,
    const int total_words,
    __global ushort* restrict scratch_bp,
    __global ushort* restrict out_packed,
    __global ushort* restrict out_states,
    __global float* restrict out_q,
    const int step_salt
) {
    (void)lut; (void)n16; (void)total_words; (void)step_salt;
    const int tid = (int)get_local_id(0);
    const int sg = tid >> 4;
    const int lane = tid & 15;
    const int slot_id = (int)get_group_id(0);
    const int n_slots = (int)get_num_groups(0);

    __local uint4  l_beam[K_BEAM];
    __local uint   l_hist[HIST_LEN];
    __local ushort l_bp_ring[BP_SLM_BATCH * K_BEAM];
    __local float  l_x[KROQ_TILE_LEN];
    __local uint   s_sub_eq[NSG];
    __local float  s_wv[NSG];
    __local float  s_wmax[NSG];
    __local float  s_wsum[NSG];
    __local int    s_wi[NSG];
    __local int    s_t0_lo;
    __local uint   s_star_loc;
    __local ushort* l_st = (__local ushort*)l_beam;

    __global ushort* bp_buf = scratch_bp + (size_t)slot_id * (size_t)(KROQ_TILE_LEN * K_BEAM);

    for (int tile = slot_id; tile < n_tiles; tile += n_slots) {
        __global const float* xt = x_all + (size_t)tile * (size_t)KROQ_TILE_LEN;
        for (int i = tid; i < KROQ_TILE_LEN; i += LWS) l_x[i] = xt[i];
        if (tid == 0) {
            const float x0_s = xt[224];
            int lo = 0, hi = 65536;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (sort_val[mid] < x0_s) lo = mid + 1; else hi = mid;
            }
            s_t0_lo = lo;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        uint4 my_beamA, my_beamB;
        uint s_star = 0u;
        int t_exp = 0;

        for (int pass = 0; pass < 2; ++pass) {
            int n_loop;
            if (pass == 0) {
                KROQ_INIT_AT_T(224);
                n_loop = 31 + 16;
            } else {
                KROQ_PICK_SSTAR_FROM_PASS1(s_star);
                #define _GET_KT_K6(TT) 6
                KROQ_PASS2_SEED_FROM_SSTAR(s_star, _GET_KT_K6, 0, t_exp);
                #undef _GET_KT_K6
                n_loop = 253 - t_exp;
            }
            for (int si = 0; si < n_loop; ++si) {
                int t;
                if (pass == 0) {
                    if (si == 31) {
                        my_beamA.z = my_beamA.x & 0xFFFFu;
                        my_beamB.z = my_beamB.x & 0xFFFFu;
                    }
                    t = (225 + si) & 255;
                } else {
                    t = t_exp + si;
                }
                STEP_SPEC_TOP4(6, 64u, "unroll 4");
            }
        }

        // Exact Forced-Tail Closure at t_last_free = 253 (2 free bits + 4 fixed bits -> 4 choices, 2 forced 6-bit steps 254..255)
        float my_best = INFINITY;
        int my_pack = 0;
        {
            const uint fix253 = (s_star >> 12) & 15u;
            const uint d254 = (s_star >> 6)  & 63u;
            const uint d255 =  s_star        & 63u;
            const float n2_253 = -2.0f * l_x[253];
            const float n2_254 = -2.0f * l_x[254];
            const float n2_255 = -2.0f * l_x[255];
            const float cb255 = KROQ_CB(s_star);
            const float c255 = fma(cb255, cb255 + n2_255, 0.0f);
            for (int ab = 0; ab < 2; ++ab) {
                const uint s_cur = (ab == 0) ? (my_beamA.x & 0xFFFFu) : (my_beamB.x & 0xFFFFu);
                const float pc_cur = (ab == 0) ? as_float(my_beamA.y) : as_float(my_beamB.y);
                const int slot = (ab == 0) ? tid : (tid + LWS);
                const uint base_s = (s_cur << 6) & 0xFFFFu;
                #pragma unroll 1
                for (uint f = 0u; f < 4u; ++f) {
                    const uint d = (f << 4) | fix253;
                    const uint s253 = base_s | d;
                    const uint s254 = ((s253 << 6) | d254) & 0xFFFFu;
                    const float cb3 = KROQ_CB(s253);
                    const float cb4 = KROQ_CB(s254);
                    float c = fma(cb3, cb3 + n2_253, pc_cur);
                    c = fma(cb4, cb4 + n2_254, c) + c255;
                    if (c < my_best) {
                        my_best = c;
                        my_pack = (slot << 6) | (int)d;
                    }
                }
            }
        }

        const float sg_best = sub_group_reduce_min(my_best);
        const int sg_pack = sub_group_reduce_min((my_best == sg_best) ? my_pack : 0x7FFFFFFF);
        if (lane == 0) { s_wv[sg] = sg_best; s_wi[sg] = sg_pack; }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        if (tid == 0) {
            float bv = s_wv[0]; int bp_win = s_wi[0];
            for (int i = 1; i < NSG; ++i) {
                if (s_wv[i] < bv || (s_wv[i] == bv && s_wi[i] < bp_win)) { bv = s_wv[i]; bp_win = s_wi[i]; }
            }
            l_st[253] = (ushort)(bp_win & 63u);
            l_st[254] = (ushort)((s_star >> 6) & 63u);
            l_st[255] = (ushort)(s_star & 63u);
            const int ring_base = 252 & ~(BP_SLM_BATCH - 1);
            int cur = bp_win >> 6;
            for (int t = 252; t >= 0; --t) {
                const ushort v = (t >= ring_base)
                               ? l_bp_ring[(t & (BP_SLM_BATCH - 1)) * K_BEAM + cur]
                               : bp_buf[(size_t)t * (size_t)K_BEAM + (size_t)cur];
                l_st[t] = (ushort)(v & 63u);
                cur = (int)(v >> 6);
            }
            uint s = 0u;
            for (int t = KROQ_TILE_LEN - 3; t < KROQ_TILE_LEN; ++t) s = ((s << 6) | (uint)l_st[t]) & 0xFFFFu;
            for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                s = ((s << 6) | (uint)l_st[t]) & 0xFFFFu;
                l_st[t] = (ushort)s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (out_states != 0) {
            __global ushort* dst = out_states + (size_t)tile * (size_t)KROQ_TILE_LEN;
            for (int t = tid; t < KROQ_TILE_LEN; t += LWS) dst[t] = l_st[t];
        }
        if (out_q != 0) {
            __global float* dst = out_q + (size_t)tile * (size_t)KROQ_TILE_LEN;
            for (int t = tid; t < KROQ_TILE_LEN; t += LWS) dst[t] = KROQ_CB(l_st[t]);
        }
        if (out_packed != 0 && tid < 32) {
            __global ushort* dst = out_packed + (size_t)tile * 96u;
            const int bt = tid << 3;
            ulong bits = 0ul;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                bits = (bits << 6) | ((ulong)l_st[bt + k] & 63ul);
            }
            const int bw = tid * 3;
            dst[bw + 0] = (ushort)((bits >> 32) & 0xFFFFul);
            dst[bw + 1] = (ushort)((bits >> 16) & 0xFFFFul);
            dst[bw + 2] = (ushort)( bits        & 0xFFFFul);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#endif
