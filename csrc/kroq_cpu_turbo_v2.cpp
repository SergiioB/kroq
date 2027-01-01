// SPDX-License-Identifier: Apache-2.0
// kroq_cpu_turbo_v2.cpp: C++/OpenMP CPU accelerators for KroQ Turbo v2:
//   (A) Multi-domain minimax k-bucket DP rate allocator (solve_minimax_b1plus_batch_c)
//   (B) Fused multi-expert FP16 upper-tri unpack + continuous Empirical-Bayes blend +
//       calibrated OAS shrinkage + cond_diag (> 1e-12) guard (batch_prep_hdown_eb_oas_c)
//   (C) Batched FP64 Cholesky + block-16 LDL triangular solve with optional 2-sided H_128
//       rotation (batch_cholesky_ldl16_f32_c)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr double KROQ_RD_BPWS[7] = {1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0};
static constexpr double KROQ_RD_LOGD[7] = {
    -1.084208, -1.617761, -2.142297, -2.766213, -3.377209, -3.998070, -4.602049
};

static inline double interp_D_c(double bpw) {
    if (bpw <= KROQ_RD_BPWS[0]) return std::exp(KROQ_RD_LOGD[0]);
    if (bpw >= KROQ_RD_BPWS[6]) return std::exp(KROQ_RD_LOGD[6]);
    for (int i = 0; i < 6; ++i) {
        if (bpw <= KROQ_RD_BPWS[i + 1]) {
            double t = (bpw - KROQ_RD_BPWS[i]) / (KROQ_RD_BPWS[i + 1] - KROQ_RD_BPWS[i]);
            return std::exp(KROQ_RD_LOGD[i] + t * (KROQ_RD_LOGD[i + 1] - KROQ_RD_LOGD[i]));
        }
    }
    return std::exp(KROQ_RD_LOGD[6]);
}

static void solve_k_bucket_dp_c(
    const double* weights,
    int E,
    const double* rungs,
    const double* D_r,
    int R,
    double target_avg_bpw,
    int n_buckets,
    double* out_rungs,
    int32_t* out_n16,
    double* out_avg_bpw
) {
    // Stable descending argsort matching np.argsort(-weights, kind="stable")
    std::vector<int> order(E);
    for (int i = 0; i < E; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return weights[a] > weights[b];
    });

    std::vector<double> prefix_w(E + 1, 0.0);
    for (int i = 0; i < E; ++i) prefix_w[i + 1] = prefix_w[i] + weights[order[i]];

    double rmin = rungs[0], rmax = rungs[R - 1];
    double t_clamped = std::max(rmin, std::min(rmax, target_avg_bpw));
    double target_bits = t_clamped * static_cast<double>(E);

    const int N = E + 1;
    std::vector<double> C_mat(static_cast<size_t>(N) * static_cast<size_t>(N));
    std::vector<int32_t> R_mat(static_cast<size_t>(N) * static_cast<size_t>(N));
    std::vector<double> dp(static_cast<size_t>(n_buckets + 1) * static_cast<size_t>(N));
    std::vector<int32_t> back_j(static_cast<size_t>(n_buckets + 1) * static_cast<size_t>(N));
    std::vector<int32_t> back_r(static_cast<size_t>(n_buckets + 1) * static_cast<size_t>(N));
    const double INF = 1e100;

    auto dp_for_lam = [&](double lam, double& b_used_out, int* seg_a, int* seg_b, int* seg_r, int& n_segs) {
        for (int j = 0; j < E; ++j) {
            double pw_j = prefix_w[j];
            double* Crow = C_mat.data() + static_cast<size_t>(j) * N;
            int32_t* Rrow = R_mat.data() + static_cast<size_t>(j) * N;
            for (int i = j + 1; i <= E; ++i) {
                double sw = prefix_w[i] - pw_j;
                double sc = static_cast<double>(i - j);
                double best_c = sw * D_r[0] + lam * sc * rungs[0];
                int32_t best_r = 0;
                for (int r = 1; r < R; ++r) {
                    double c = sw * D_r[r] + lam * sc * rungs[r];
                    if (c < best_c) {
                        best_c = c;
                        best_r = r;
                    }
                }
                Crow[i] = best_c;
                Rrow[i] = best_r;
            }
        }
        std::fill(dp.begin(), dp.end(), INF);
        dp[0] = 0.0;
        for (int k = 1; k <= n_buckets; ++k) {
            const double* dp_prev = dp.data() + static_cast<size_t>(k - 1) * N;
            double* dp_cur = dp.data() + static_cast<size_t>(k) * N;
            int32_t* bj_cur = back_j.data() + static_cast<size_t>(k) * N;
            int32_t* br_cur = back_r.data() + static_cast<size_t>(k) * N;
            dp_cur[0] = INF;
            bj_cur[0] = 0;
            br_cur[0] = 0;
            for (int i = 1; i <= E; ++i) {
                double best = INF;
                int32_t best_j = 0;
                for (int j = 0; j < i; ++j) {
                    double prev = dp_prev[j];
                    if (prev >= INF * 0.5) continue;
                    double v = prev + C_mat[static_cast<size_t>(j) * N + i];
                    if (v < best) {
                        best = v;
                        best_j = j;
                    }
                }
                dp_cur[i] = best;
                bj_cur[i] = best_j;
                br_cur[i] = R_mat[static_cast<size_t>(best_j) * N + i];
            }
        }
        n_segs = 0;
        int cur = E;
        double bu = 0.0;
        for (int k = n_buckets; k >= 1; --k) {
            int j = back_j[static_cast<size_t>(k) * N + cur];
            int r_id = back_r[static_cast<size_t>(k) * N + cur];
            if (cur > j) {
                seg_a[n_segs] = j;
                seg_b[n_segs] = cur;
                seg_r[n_segs] = r_id;
                bu += static_cast<double>(cur - j) * rungs[r_id];
                n_segs++;
            }
            cur = j;
        }
        b_used_out = bu;
    };

    std::vector<int> seg_a(static_cast<size_t>(std::max(n_buckets, 16)));
    std::vector<int> seg_b(static_cast<size_t>(std::max(n_buckets, 16)));
    std::vector<int> seg_r(static_cast<size_t>(std::max(n_buckets, 16)));
    int n_segs = 0;
    double lo = 0.0, hi = 1.0, bu = 0.0;
    while (hi < 1e30) {
        dp_for_lam(hi, bu, seg_a.data(), seg_b.data(), seg_r.data(), n_segs);
        if (bu <= target_bits + 1e-9) break;
        hi *= 2.0;
    }
    for (int it = 0; it < 44; ++it) {
        double mid = 0.5 * (lo + hi);
        dp_for_lam(mid, bu, seg_a.data(), seg_b.data(), seg_r.data(), n_segs);
        if (bu > target_bits + 1e-9) lo = mid;
        else hi = mid;
    }
    dp_for_lam(hi, bu, seg_a.data(), seg_b.data(), seg_r.data(), n_segs);
    for (int s = 0; s < n_segs; ++s) {
        double r = rungs[seg_r[s]];
        int32_t n16v = static_cast<int32_t>(std::llround(r * 16.0));
        for (int p = seg_a[s]; p < seg_b[s]; ++p) {
            int idx = order[p];
            out_rungs[idx] = r;
            out_n16[idx] = n16v;
        }
    }
    *out_avg_bpw = bu / static_cast<double>(E);
}

extern "C" void solve_minimax_b1plus_batch_c(
    const double* mass_all,     // [L, D, E]
    int L, int D, int E,
    const int32_t* allowed_n16, // [R] sorted unique
    int R,
    const double* target_bpws,  // [L]
    double alpha_eb,
    double beta_max,
    double eta,
    int n_iters,
    int n_buckets,
    int32_t* out_n16_all,       // [L, E]
    double* out_worst_obj_all   // [L]
) {
    if (!mass_all || !allowed_n16 || !target_bpws || !out_n16_all || !out_worst_obj_all) return;
    if (L <= 0 || D <= 0 || E <= 0 || R <= 0 || n_buckets <= 0) return;

    std::vector<double> rungs(R), D_r(R);
    for (int r = 0; r < R; ++r) {
        rungs[r] = static_cast<double>(allowed_n16[r]) / 16.0;
        D_r[r] = interp_D_c(rungs[r]);
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int l = 0; l < L; ++l) {
        std::vector<double> M_mat(static_cast<size_t>(D) * E);
        std::vector<double> M_env(E, 0.0);
        for (int d = 0; d < D; ++d) {
            const double* src = mass_all + (static_cast<size_t>(l) * D + d) * E;
            double s = 0.0;
            for (int e = 0; e < E; ++e) {
                double v = src[e] > 0.0 ? src[e] : 0.0;
                M_mat[static_cast<size_t>(d) * E + e] = v;
                s += v;
            }
            double inv = 1.0 / std::max(s, 1e-30);
            for (int e = 0; e < E; ++e) {
                double v = M_mat[static_cast<size_t>(d) * E + e] * inv;
                M_mat[static_cast<size_t>(d) * E + e] = v;
                if (v > M_env[e]) M_env[e] = v;
            }
        }
        double env_sum = 0.0;
        for (int e = 0; e < E; ++e) env_sum += M_env[e];
        double env_inv = 1.0 / std::max(env_sum, 1e-30);
        for (int e = 0; e < E; ++e) M_env[e] *= env_inv;

        std::vector<double> pi(D, 1.0 / static_cast<double>(D));
        std::vector<double> W_e(E), cur_rungs(E), D_e(E), L_d(D);
        std::vector<int32_t> cur_n16(E), best_n16(E);
        double best_worst = 1e300;

        for (int it = 0; it < n_iters; ++it) {
            for (int e = 0; e < E; ++e) {
                double mix = 0.0;
                for (int d = 0; d < D; ++d) mix += pi[d] * M_mat[static_cast<size_t>(d) * E + e];
                W_e[e] = (1.0 - alpha_eb) * ((1.0 - beta_max) * mix + beta_max * M_env[e])
                       + (alpha_eb / static_cast<double>(E));
            }
            double avg_bpw = 0.0;
            solve_k_bucket_dp_c(W_e.data(), E, rungs.data(), D_r.data(), R, target_bpws[l], n_buckets,
                                cur_rungs.data(), cur_n16.data(), &avg_bpw);
            double mean_D = 0.0;
            for (int e = 0; e < E; ++e) {
                D_e[e] = interp_D_c(cur_rungs[e]);
                mean_D += D_e[e];
            }
            mean_D /= static_cast<double>(E);

            double max_L = -1e300, sum_L = 0.0;
            for (int d = 0; d < D; ++d) {
                double v = 0.0;
                for (int e = 0; e < E; ++e) v += M_mat[static_cast<size_t>(d) * E + e] * D_e[e];
                L_d[d] = v;
                if (v > max_L) max_L = v;
                sum_L += v;
            }
            double worst_obj = (1.0 - alpha_eb) * max_L + alpha_eb * mean_D;
            if (worst_obj < best_worst) {
                best_worst = worst_obj;
                best_n16 = cur_n16;
            }
            double L_bar = std::max(sum_L / static_cast<double>(D), 1e-30);
            double pi_sum = 0.0;
            for (int d = 0; d < D; ++d) {
                pi[d] *= std::exp(eta * (L_d[d] / L_bar - 1.0));
                pi_sum += pi[d];
            }
            for (int d = 0; d < D; ++d) pi[d] /= pi_sum;
        }
        std::memcpy(out_n16_all + static_cast<size_t>(l) * E, best_n16.data(),
                    static_cast<size_t>(E) * sizeof(int32_t));
        out_worst_obj_all[l] = best_worst;
    }
}

// Fast IEEE-754 FP16 -> FP32 LUT (65,536 entries, thread-safe one-time init)
static float g_f16_to_f32[65536];
static std::once_flag g_f16_once;

static void ensure_f16_lut() {
    std::call_once(g_f16_once, []() {
        for (uint32_t h = 0; h < 65536; ++h) {
            uint32_t sign = (h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x3FFu;
            uint32_t u;
            if (exp == 0) {
                if (mant == 0) {
                    u = sign;
                } else {
                    exp = 1;
                    while ((mant & 0x400u) == 0) {
                        mant <<= 1;
                        exp--;
                    }
                    mant &= 0x3FFu;
                    u = sign | ((exp + 112u) << 23) | (mant << 13);
                }
            } else if (exp == 31) {
                u = sign | 0x7F800000u | (mant << 13);
            } else {
                u = sign | ((exp + 112u) << 23) | (mant << 13);
            }
            std::memcpy(&g_f16_to_f32[h], &u, 4);
        }
    });
}

// Fused multi-expert H_down FP16 upper-tri unpack + Continuous EB + Calibrated OAS + cond_diag guard.
extern "C" void batch_prep_hdown_eb_oas_c(
    const uint16_t* const* triu_ptrs, // [E] pointers to packed upper-tri fp16 (len = D*(D+1)/2), NULL if missing
    const float* scales,              // [E]
    const int64_t* tok_cnts,          // [E]
    const float* H_pool_f32,          // [D, D] symmetric float32
    int E, int D,
    double eb_prior_tokens,
    const float* oas_alphas,          // [E] precomputed adaptive OAS alpha per expert
    float* out_H_all,                 // [E, D, D] float32
    float* out_sigma_reg              // [E] float32
) {
    if (!triu_ptrs || !scales || !tok_cnts || !H_pool_f32 || !oas_alphas || !out_H_all || !out_sigma_reg) return;
    if (E <= 0 || D <= 0) return;

    ensure_f16_lut();
    double tr_p = 0.0;
    for (int i = 0; i < D; ++i) tr_p += static_cast<double>(H_pool_f32[static_cast<size_t>(i) * D + i]);
    const double inv_tr_p = (tr_p > 1e-12) ? (1.0 / tr_p) : 0.0;

    std::vector<int> row_off(D);
    int off = 0;
    for (int r = 0; r < D; ++r) {
        row_off[r] = off;
        off += (D - r);
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int e = 0; e < E; ++e) {
        float* Hout = out_H_all + static_cast<size_t>(e) * static_cast<size_t>(D) * static_cast<size_t>(D);
        const uint16_t* tri = triu_ptrs[e];
        const double sc = static_cast<double>(scales[e]);
        const int64_t n_e = tok_cnts[e];
        const double oas_a = static_cast<double>(oas_alphas[e]);
        const double one_m_oas = 1.0 - oas_a;

        if (tri == nullptr) {
            double max_d = 0.0, min_d = 1e300;
            for (int r = 0; r < D; ++r) {
                for (int c = 0; c < D; ++c) {
                    double v = static_cast<double>(H_pool_f32[static_cast<size_t>(r) * D + c]);
                    if (r == c) {
                        Hout[static_cast<size_t>(r) * D + c] = static_cast<float>(v);
                        if (v > max_d) max_d = v;
                        if (v > 1e-12 && v < min_d) min_d = v;
                    } else {
                        Hout[static_cast<size_t>(r) * D + c] = static_cast<float>(one_m_oas * v);
                    }
                }
            }
            double cond = (min_d < 1e299 && min_d > 1e-12) ? (max_d / min_d) : 1e12;
            out_sigma_reg[e] = (cond > 1e5) ? 0.010f : 0.005f;
            continue;
        }

        double tr_e = 0.0;
        for (int r = 0; r < D; ++r) {
            tr_e += static_cast<double>(g_f16_to_f32[tri[row_off[r]]]) * sc;
        }

        bool use_pool_only = (tr_p > 1e-12 && eb_prior_tokens > 0.0 && (n_e <= 0 || tr_e <= 1e-12));
        double w_e = sc, w_p = 0.0;
        if (tr_p > 1e-12 && eb_prior_tokens > 0.0 && !use_pool_only) {
            double alpha = static_cast<double>(n_e) / (static_cast<double>(n_e) + eb_prior_tokens);
            w_e = alpha * sc;
            w_p = (1.0 - alpha) * tr_e * inv_tr_p;
        } else if (use_pool_only) {
            w_e = 0.0;
            w_p = 1.0;
        }

        double max_d = 0.0, min_d = 1e300;
        const double w_e_off = one_m_oas * w_e;
        const double w_p_off = one_m_oas * w_p;
        for (int r = 0; r < D; ++r) {
            const uint16_t* tr_row = tri + row_off[r];
            const float* hp_row = H_pool_f32 + static_cast<size_t>(r) * D;
            float* ho_row = Hout + static_cast<size_t>(r) * D;
            double dval = w_e * static_cast<double>(g_f16_to_f32[tr_row[0]])
                        + w_p * static_cast<double>(hp_row[r]);
            ho_row[r] = static_cast<float>(dval);
            if (dval > max_d) max_d = dval;
            if (dval > 1e-12 && dval < min_d) min_d = dval;
            for (int c = r + 1; c < D; ++c) {
                float v = static_cast<float>(
                    w_e_off * static_cast<double>(g_f16_to_f32[tr_row[c - r]])
                    + w_p_off * static_cast<double>(hp_row[c])
                );
                ho_row[c] = v;
                Hout[static_cast<size_t>(c) * D + r] = v;
            }
        }
        double cond = (min_d < 1e299 && min_d > 1e-12) ? (max_d / min_d) : 1e12;
        out_sigma_reg[e] = (cond > 1e5) ? 0.010f : 0.005f;
    }
}

// =========================================================================
// (C) Batched FP64 Cholesky + Block-16 LDL Triangular Solve (with H_128)
// =========================================================================
static void fwht128_f64(double* x) {
    for (int h = 1; h < 128; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < h; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= inv_sqrt128;
}

static bool cholesky_lower_f64(const double* A, int n, double* L) {
    std::fill(L, L + static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        double* Li = L + static_cast<size_t>(i) * n;
        for (int j = 0; j <= i; ++j) {
            const double* Lj = L + static_cast<size_t>(j) * n;
            double s = A[static_cast<size_t>(i) * n + j];
            for (int k = 0; k < j; ++k) s -= Li[k] * Lj[k];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) return false;
                Li[j] = std::sqrt(s);
            } else {
                Li[j] = s / Lj[j];
            }
        }
    }
    return true;
}

// Compute transposed block-16 LDL factor L_in_T [B, K, K] in FP32 from [B, K, K] symmetric Hessians.
// For each expert e:
//   1. H <- 0.5 * (H + H^T) + sigma_reg[e] * mean(diag(H)) * I
//   2. If su_all != NULL: H <- diag(su[e]) * H * diag(su[e]), diag floored at 1e-6 * mean(diag)
//   3. If apply_h128 != 0 and K % 128 == 0: H <- H_128 * H * H_128
//   4. Cholesky H = L L^T in FP64 (with progressive ridge fallback on ill-conditioned inputs)
//   5. Block-16 normalization: L_blk[:, b_j] = L[:, b_j] @ inv(L[b_j, b_j]), write L_blk^T -> out_Lin_T[e]
// Returns number of experts that converged cleanly (and writes 0=ok, >0=ridge fallback, -1=failed to out_status).
extern "C" int batch_cholesky_ldl16_f32_c(
    const float* H_all,         // [B, K, K] float32
    const float* su_all,        // [B, K] float32 or NULL
    const float* sigma_reg_all, // [B] float32
    int B, int K,
    int apply_h128,
    float* out_Lin_T,           // [B, K, K] float32
    int32_t* out_status         // [B] int32 or NULL
) {
    if (!H_all || !sigma_reg_all || !out_Lin_T || B <= 0 || K <= 0 || (K & 15) != 0) return -1;
    const bool do_h128 = (apply_h128 != 0) && ((K & 127) == 0);
    const int blk = 16;
    const int m = K / blk;
    int ok_count = 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:ok_count)
#endif
    for (int e = 0; e < B; ++e) {
        const float* Hin = H_all + static_cast<size_t>(e) * K * K;
        float* Lout_T = out_Lin_T + static_cast<size_t>(e) * K * K;
        std::vector<double> H(static_cast<size_t>(K) * K);
        std::vector<double> L(static_cast<size_t>(K) * K);

        // 1. Symmetrize + ridge damping
        double diag_sum = 0.0;
        for (int r = 0; r < K; ++r) {
            for (int c = r; c < K; ++c) {
                double v = 0.5 * (static_cast<double>(Hin[static_cast<size_t>(r) * K + c])
                                + static_cast<double>(Hin[static_cast<size_t>(c) * K + r]));
                H[static_cast<size_t>(r) * K + c] = v;
                H[static_cast<size_t>(c) * K + r] = v;
            }
            diag_sum += H[static_cast<size_t>(r) * K + r];
        }
        const double diag_mean = std::max(diag_sum / static_cast<double>(K), 1e-12);
        const double damp = std::max(static_cast<double>(sigma_reg_all[e]), 0.0) * diag_mean;
        for (int r = 0; r < K; ++r) H[static_cast<size_t>(r) * K + r] += damp;

        // 2. Optional input scale conjugation
        if (su_all != nullptr) {
            const float* su = su_all + static_cast<size_t>(e) * K;
            double dsum2 = 0.0;
            for (int r = 0; r < K; ++r) {
                const double sr = static_cast<double>(su[r]);
                for (int c = 0; c < K; ++c) {
                    H[static_cast<size_t>(r) * K + c] *= sr * static_cast<double>(su[c]);
                }
                dsum2 += H[static_cast<size_t>(r) * K + r];
            }
            const double dfloor = std::max(1e-6 * (dsum2 / static_cast<double>(K)), 1e-18);
            for (int r = 0; r < K; ++r) {
                double& dv = H[static_cast<size_t>(r) * K + r];
                if (dv < dfloor) dv = dfloor;
            }
        }

        // 3. Optional 2-sided H_128 rotation
        if (do_h128) {
            for (int r = 0; r < K; ++r) {
                double* row = H.data() + static_cast<size_t>(r) * K;
                for (int c = 0; c < K; c += 128) fwht128_f64(row + c);
            }
            std::vector<double> col(128);
            for (int c = 0; c < K; ++c) {
                for (int r0 = 0; r0 < K; r0 += 128) {
                    for (int k = 0; k < 128; ++k) col[k] = H[static_cast<size_t>(r0 + k) * K + c];
                    fwht128_f64(col.data());
                    for (int k = 0; k < 128; ++k) H[static_cast<size_t>(r0 + k) * K + c] = col[k];
                }
            }
            for (int r = 0; r < K; ++r) {
                for (int c = r + 1; c < K; ++c) {
                    double v = 0.5 * (H[static_cast<size_t>(r) * K + c] + H[static_cast<size_t>(c) * K + r]);
                    H[static_cast<size_t>(r) * K + c] = v;
                    H[static_cast<size_t>(c) * K + r] = v;
                }
            }
        }

        // 4. Cholesky with progressive ridge safety net
        int status = 0;
        bool chol_ok = cholesky_lower_f64(H.data(), K, L.data());
        if (!chol_ok) {
            double dm_cur = 0.0;
            for (int r = 0; r < K; ++r) dm_cur += std::max(H[static_cast<size_t>(r) * K + r], 0.0);
            dm_cur = std::max(dm_cur / static_cast<double>(K), 1e-12);
            double extra = 1e-3 * dm_cur;
            for (int attempt = 1; attempt <= 6 && !chol_ok; ++attempt) {
                for (int r = 0; r < K; ++r) H[static_cast<size_t>(r) * K + r] += extra;
                chol_ok = cholesky_lower_f64(H.data(), K, L.data());
                status = attempt;
                extra *= 10.0;
            }
        }

        if (!chol_ok) {
            // Identity fallback (fail-safe)
            std::fill(Lout_T, Lout_T + static_cast<size_t>(K) * K, 0.0f);
            for (int r = 0; r < K; ++r) Lout_T[static_cast<size_t>(r) * K + r] = 1.0f;
            if (out_status) out_status[e] = -1;
            continue;
        }

        // 5. Block-16 normalization: invert each lower-triangular 16x16 diagonal block L_jj,
        //    then compute L_blk[i, b_j] = L[i, b_j] @ inv(L_jj) and store transposed into Lout_T.
        std::fill(Lout_T, Lout_T + static_cast<size_t>(K) * K, 0.0f);
        double inv_blk[16 * 16];
        for (int bj = 0; bj < m; ++bj) {
            const int j0 = bj * blk;
            std::fill(inv_blk, inv_blk + 256, 0.0);
            // Lower triangular forward substitution for inv(L[j0:j0+16, j0:j0+16])
            for (int r = 0; r < blk; ++r) {
                const double* Lr = L.data() + static_cast<size_t>(j0 + r) * K + j0;
                const double inv_diag = 1.0 / Lr[r];
                inv_blk[r * blk + r] = inv_diag;
                for (int c = 0; c < r; ++c) {
                    double s = 0.0;
                    for (int k = c; k < r; ++k) s += Lr[k] * inv_blk[k * blk + c];
                    inv_blk[r * blk + c] = -s * inv_diag;
                }
            }
            // Diagonal 16x16 block of L_blk^T is exact identity
            for (int r = 0; r < blk; ++r) {
                Lout_T[static_cast<size_t>(j0 + r) * K + (j0 + r)] = 1.0f;
            }
            // Strict lower block rows i >= j0 + blk -> written transposed to Lout_T[j0 + c, i]
            for (int i = j0 + blk; i < K; ++i) {
                const double* Li = L.data() + static_cast<size_t>(i) * K + j0;
                for (int c = 0; c < blk; ++c) {
                    double s = 0.0;
                    for (int k = c; k < blk; ++k) s += Li[k] * inv_blk[k * blk + c];
                    Lout_T[static_cast<size_t>(j0 + c) * K + i] = static_cast<float>(s);
                }
            }
        }
        if (out_status) out_status[e] = status;
        ok_count += 1;
    }
    return ok_count;
}
