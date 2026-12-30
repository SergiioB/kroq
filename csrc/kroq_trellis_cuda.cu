// SPDX-License-Identifier: Apache-2.0
// =========================================================================
// kroq_trellis_cuda.cu — High-Speed CUDA C++ Viterbi Trellis Encoder +
//                        Circular MSB-First Bit-Packer/Unpacker for KroQ v1.0
//
// Exact 0-ULP ABI compatible with the normative C11 codec (csrc/kroq_ref.c)
// (`quantize_v4_wava_states_batch`) plus zero-copy GPU-pointer entry point
// (`quantize_v4_wava_states_batch_dev`) and fast C/OpenMP circular bit
// pack/unpack helpers for arbitrary 1/8 and 1/16 bpw Bresenham schedules.
//
// Compile on NVIDIA L4 (SM89):
//   nvcc -O3 -std=c++17 -arch=sm_89 --shared -Xcompiler -fPIC,-fopenmp \
//        kroq_trellis_cuda.cu -o libkroq_trellis_cuda.so
// =========================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif

#define KROQ_CUDA_CHECK(expr)                                                          \
    do {                                                                               \
        cudaError_t _kroq_cu_err = (expr);                                             \
        if (_kroq_cu_err != cudaSuccess) {                                             \
            fprintf(stderr, "kroq_trellis_cuda: %s failed: %s\n", #expr,               \
                    cudaGetErrorString(_kroq_cu_err));                                 \
            return _kroq_cu_err;                                                       \
        }                                                                              \
    } while (0)

#define KROQ_CUDA_CHECK_VOID(expr)                                                     \
    do {                                                                               \
        cudaError_t _kroq_cu_err = (expr);                                             \
        if (_kroq_cu_err != cudaSuccess) {                                             \
            fprintf(stderr, "kroq_trellis_cuda: %s failed: %s\n", #expr,               \
                    cudaGetErrorString(_kroq_cu_err));                                 \
            return;                                                                    \
        }                                                                              \
    } while (0)

#define KROQ_MAX_CUDA_DEVS 16

#define KROQ_COST_INVALID    1e30f
#define KROQ_COST_REJECT     1e31f
#define KROQ_MUL1_MULT       0x83DCD12Du
#define KROQ_BSUM_BIAS_BITS  0x6400u
#define KROQ_C_H_BITS        0x1EEEu
#define KROQ_D_H_BITS        0xC931u
#define KROQ_CUBIC_C0_BITS   0x3B95u
#define KROQ_CUBIC_C1_BITS   0x24D9u
#define KROQ_TILE_LEN        256
#define KROQ_MAX_WORDS       128

// =========================================================================
// Device Codebook Evaluation (0-ULP bit-exact vs csrc/kroq_ref.c)
// =========================================================================
__device__ __forceinline__ float v4_codebook_eval_f16_cuda(
    uint32_t s,
    uint32_t state_mask,
    int lut_mode
) {
    const uint32_t sm = s & state_mask;
    const uint32_t p = sm * KROQ_MUL1_MULT;
    uint32_t bsum;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    asm("dp4a.u32.u32 %0, %1, %2, %3;"
        : "=r"(bsum)
        : "r"(p), "r"(0x01010101u), "r"(KROQ_BSUM_BIAS_BITS));
#else
    bsum = KROQ_BSUM_BIAS_BITS
         + (p & 0xFFu) + ((p >> 8) & 0xFFu) + ((p >> 16) & 0xFFu) + (p >> 24);
#endif
    const __half bh = __ushort_as_half((uint16_t)bsum);
    const __half ch = __ushort_as_half((uint16_t)KROQ_C_H_BITS);
    const __half dh = __ushort_as_half((uint16_t)KROQ_D_H_BITS);
    const __half t  = __hfma(bh, ch, dh);
    if (lut_mode == 1) {
        return __half2float(t);
    }
    const __half c0 = __ushort_as_half((uint16_t)KROQ_CUBIC_C0_BITS);
    const __half c1 = __ushort_as_half((uint16_t)KROQ_CUBIC_C1_BITS);
    const __half t2 = __hmul(t, t);
    const __half y  = __hmul(t, __hfma(c1, t2, c0));
    return __half2float(y);
}

__global__ void eval_cubic02_lut_kernel(int state_bits, int lut_mode, float* out) {
    const uint32_t n = 1u << state_bits;
    const uint32_t mask = n - 1u;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = v4_codebook_eval_f16_cuda(i, mask, lut_mode);
    }
}

// =========================================================================
// Block-Wide Deterministic Argmin (Lowest-Index Tie-Break)
// =========================================================================
template <int STATE_BITS>
__device__ __forceinline__ int v4_argmin_dp_cuda(
    const float* __restrict__ dp,
    float ignore_thresh,
    float* s_wv,
    int*   s_ws
) {
    constexpr int S = 1 << STATE_BITS;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;

    float lv = KROQ_COST_REJECT;
    int   ls = -1;
    for (int s = tid; s < S; s += nthreads) {
        const float v = dp[s];
        if (v < ignore_thresh) {
            if (ls < 0 || v < lv || (v == lv && s < ls)) {
                lv = v;
                ls = s;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, lv, off);
        const int   os = __shfl_down_sync(0xFFFFFFFFu, ls, off);
        if (os >= 0 && (ls < 0 || ov < lv || (ov == lv && os < ls))) {
            lv = ov;
            ls = os;
        }
    }

    if (lane == 0) {
        s_wv[warp] = lv;
        s_ws[warp] = ls;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < nwarps) ? s_wv[lane] : KROQ_COST_REJECT;
        int   bs = (lane < nwarps) ? s_ws[lane] : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int   os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (os >= 0 && (bs < 0 || ov < bv || (ov == bv && os < bs))) {
                bv = ov;
                bs = os;
            }
        }
        if (lane == 0) {
            s_ws[0] = bs;
        }
    }
    __syncthreads();
    return s_ws[0];
}

// =========================================================================
// Coalesced Warp-Shuffle Viterbi Step (100% Unit-Stride dp_curr Stores!)
// =========================================================================
template <int STATE_BITS, int USE_INLINE_CB, int KT>
__device__ __forceinline__ void v4_viterbi_step_kt(
    const float* __restrict__ dp_prev,
    float* __restrict__ dp_curr,
    uint8_t* __restrict__ bp_row,
    const float* __restrict__ lut,
    float tgt,
    int lut_mode,
    int write_bp
) {
    constexpr int S = 1 << STATE_BITS;
    constexpr uint32_t STATE_MASK = (1u << STATE_BITS) - 1u;
    constexpr int BRANCH = 1 << KT;
    constexpr int STRIDE = S >> KT;
    constexpr int HI_SHIFT = STATE_BITS - KT;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;

    for (int q = tid; q < STRIDE; q += nthreads) {
        float best_v = dp_prev[q];
        int   best_j = 0;
        #pragma unroll 4
        for (int j = 1; j < BRANCH; ++j) {
            const float v = dp_prev[q | (j << HI_SHIFT)];
            if (v < best_v) {
                best_v = v;
                best_j = j;
            }
        }
        if (write_bp) {
            bp_row[q] = (uint8_t)best_j;
        }
        const int d_warp0 = (q - lane) << KT;
        #pragma unroll 4
        for (int c = 0; c < BRANCH; ++c) {
            const int lane_off = (c << 5) + lane;
            const float bv = __shfl_sync(0xFFFFFFFFu, best_v, lane_off >> KT);
            const int d = d_warp0 + lane_off;
            const float cb = USE_INLINE_CB
                ? v4_codebook_eval_f16_cuda((uint32_t)d, STATE_MASK, lut_mode)
                : lut[d];
            const float diff = cb - tgt;
            dp_curr[d] = __fadd_rn(bv, __fmul_rn(diff, diff));
        }
    }
}

template <int STATE_BITS, int USE_INLINE_CB>
__device__ __forceinline__ void v4_viterbi_step_dispatch(
    const float* __restrict__ dp_prev,
    float* __restrict__ dp_curr,
    uint8_t* __restrict__ bp_row,
    const float* __restrict__ lut,
    int kt,
    float tgt,
    int lut_mode,
    int write_bp
) {
    switch (kt) {
        case 1: v4_viterbi_step_kt<STATE_BITS, USE_INLINE_CB, 1>(dp_prev, dp_curr, bp_row, lut, tgt, lut_mode, write_bp); break;
        case 2: v4_viterbi_step_kt<STATE_BITS, USE_INLINE_CB, 2>(dp_prev, dp_curr, bp_row, lut, tgt, lut_mode, write_bp); break;
        case 3: v4_viterbi_step_kt<STATE_BITS, USE_INLINE_CB, 3>(dp_prev, dp_curr, bp_row, lut, tgt, lut_mode, write_bp); break;
        case 4: v4_viterbi_step_kt<STATE_BITS, USE_INLINE_CB, 4>(dp_prev, dp_curr, bp_row, lut, tgt, lut_mode, write_bp); break;
        case 5: v4_viterbi_step_kt<STATE_BITS, USE_INLINE_CB, 5>(dp_prev, dp_curr, bp_row, lut, tgt, lut_mode, write_bp); break;
        case 6: v4_viterbi_step_kt<STATE_BITS, USE_INLINE_CB, 6>(dp_prev, dp_curr, bp_row, lut, tgt, lut_mode, write_bp); break;
        default: break;
    }
}

// =========================================================================
// Mode 3: Outlier-Proof IEEE FP16-DP Turbo W=16 Viterbi
//   - Stores dp_prev/dp_curr in IEEE FP16 (__half, 128 KiB/buf -> 256 KiB/slot)
//   - Unreachable states use exact IEEE +INFINITY (0x7C00); valid states are
//     always strictly finite in [-60000, +60000] -> mathematically IMPOSSIBLE
//     for a valid path to become unreachable or break the circular seam!
//   - Evaluates (cb - tgt)^2 - tgt^2 = cb * (cb - 2*tgt) so extreme outlier
//     targets (|tgt| >> 100) never overflow FP16!
//   - Zero-reduction scalar centering via dp_prev[ref_s] (0 extra syncthreads!)
//   - Streaming __stcs writes on bp_row so backpointers never pollute L2
// =========================================================================
#define KROQ_FP16_VALID_LIMIT 60000.0f

__device__ __forceinline__ __half kroq_h_pos_inf() {
    return __ushort_as_half((unsigned short)0x7C00u);
}

template <int STATE_BITS>
__device__ __forceinline__ int v4_argmin_dp_fp16_cuda(
    const __half* __restrict__ dp,
    float* __restrict__ s_wv,
    int*   __restrict__ s_ws
) {
    constexpr int S = 1 << STATE_BITS;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = nthreads >> 5;

    float lv = INFINITY;
    int   ls = -1;
    for (int s = tid; s < S; s += nthreads) {
        const float v = __half2float(dp[s]);
        if (isfinite(v) && (ls < 0 || v < lv)) {
            lv = v;
            ls = s;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, lv, off);
        const int   os = __shfl_down_sync(0xFFFFFFFFu, ls, off);
        if (os >= 0 && (ls < 0 || ov < lv || (ov == lv && os < ls))) {
            lv = ov;
            ls = os;
        }
    }
    if (lane == 0) {
        s_wv[warp] = lv;
        s_ws[warp] = ls;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < nwarps) ? s_wv[lane] : INFINITY;
        int   bs = (lane < nwarps) ? s_ws[lane] : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int   os = __shfl_down_sync(0xFFFFFFFFu, bs, off);
            if (os >= 0 && (bs < 0 || ov < bv || (ov == bv && os < bs))) {
                bv = ov;
                bs = os;
            }
        }
        if (lane == 0) {
            s_ws[0] = bs;
        }
    }
    __syncthreads();
    return s_ws[0];
}

template <int STATE_BITS, int USE_INLINE_CB, int KT>
__device__ __forceinline__ void v4_viterbi_step_fp16dp_kt(
    const __half* __restrict__ dp_prev,
    __half* __restrict__ dp_curr,
    uint8_t* __restrict__ bp_row,
    const float* __restrict__ lut,
    float tgt,
    float prev_shift,
    int lut_mode,
    int write_bp
) {
    constexpr int S = 1 << STATE_BITS;
    constexpr uint32_t STATE_MASK = (1u << STATE_BITS) - 1u;
    constexpr int BRANCH = 1 << KT;
    constexpr int STRIDE = S >> KT;
    constexpr int HI_SHIFT = STATE_BITS - KT;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const __half h_inf = kroq_h_pos_inf();
    const float neg_2tgt = -2.0f * tgt;

    for (int q = tid; q < STRIDE; q += nthreads) {
        float best_v = __half2float(dp_prev[q]);
        int   best_j = 0;
        #pragma unroll 4
        for (int j = 1; j < BRANCH; ++j) {
            const float v = __half2float(dp_prev[q | (j << HI_SHIFT)]);
            if (v < best_v) {
                best_v = v;
                best_j = j;
            }
        }
        if (write_bp) {
            __stcs(&bp_row[q], (uint8_t)best_j);
        }
        const float shifted_v = isfinite(best_v) ? (best_v - prev_shift) : INFINITY;
        const int d_warp0 = (q - lane) << KT;
        #pragma unroll 4
        for (int c = 0; c < BRANCH; ++c) {
            const int lane_off = (c << 5) + lane;
            const float bv = __shfl_sync(0xFFFFFFFFu, shifted_v, lane_off >> KT);
            const int d = d_warp0 + lane_off;
            if (isfinite(bv)) {
                const float cb = USE_INLINE_CB
                    ? v4_codebook_eval_f16_cuda((uint32_t)d, STATE_MASK, lut_mode)
                    : lut[d];
                // Exact (cb - tgt)^2 - tgt^2 = cb * (cb - 2*tgt) -> invariant argmin, outlier-proof!
                float nv = __fmaf_rn(cb, __fadd_rn(cb, neg_2tgt), bv);
                nv = fminf(fmaxf(nv, -KROQ_FP16_VALID_LIMIT), KROQ_FP16_VALID_LIMIT);
                dp_curr[d] = __float2half_rn(nv);
            } else {
                dp_curr[d] = h_inf;
            }
        }
    }
}

template <int STATE_BITS, int USE_INLINE_CB>
__device__ __forceinline__ void v4_viterbi_step_fp16dp_dispatch(
    const __half* __restrict__ dp_prev,
    __half* __restrict__ dp_curr,
    uint8_t* __restrict__ bp_row,
    const float* __restrict__ lut,
    int kt,
    float tgt,
    float prev_shift,
    int lut_mode,
    int write_bp
) {
    switch (kt) {
        case 1: v4_viterbi_step_fp16dp_kt<STATE_BITS, USE_INLINE_CB, 1>(dp_prev, dp_curr, bp_row, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 2: v4_viterbi_step_fp16dp_kt<STATE_BITS, USE_INLINE_CB, 2>(dp_prev, dp_curr, bp_row, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 3: v4_viterbi_step_fp16dp_kt<STATE_BITS, USE_INLINE_CB, 3>(dp_prev, dp_curr, bp_row, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 4: v4_viterbi_step_fp16dp_kt<STATE_BITS, USE_INLINE_CB, 4>(dp_prev, dp_curr, bp_row, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 5: v4_viterbi_step_fp16dp_kt<STATE_BITS, USE_INLINE_CB, 5>(dp_prev, dp_curr, bp_row, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 6: v4_viterbi_step_fp16dp_kt<STATE_BITS, USE_INLINE_CB, 6>(dp_prev, dp_curr, bp_row, lut, tgt, prev_shift, lut_mode, write_bp); break;
        default: break;
    }
}

template <int STATE_BITS, int USE_INLINE_CB>
__global__ void kroq_viterbi_encode_fp16dp_kernel(
    const float* __restrict__ targets,
    const float* __restrict__ lut,
    const int*   __restrict__ ds_in,
    int n_tiles,
    int lut_mode,
    size_t bp_total,
    int total_words,
    __half*   __restrict__ scratch_dp,
    uint8_t*  __restrict__ scratch_bp,
    float*    __restrict__ out_q,
    uint32_t* __restrict__ out_states,
    uint16_t* __restrict__ out_packed
) {
    constexpr int S = 1 << STATE_BITS;
    constexpr uint32_t STATE_MASK = (1u << STATE_BITS) - 1u;

    const int slot     = blockIdx.x;
    const int n_slots  = gridDim.x;
    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;

    __half*  dp0    = scratch_dp + (size_t)slot * (size_t)(2 * S);
    __half*  dp1    = dp0 + (size_t)S;
    uint8_t* bp_buf = scratch_bp + (size_t)slot * bp_total;

    __shared__ float    s_x[KROQ_TILE_LEN];
    __shared__ int      s_ds[KROQ_TILE_LEN];
    __shared__ size_t   s_bpo[KROQ_TILE_LEN];
    __shared__ int      s_bit_off[KROQ_TILE_LEN + 1];
    __shared__ uint32_t s_st[KROQ_TILE_LEN];
    __shared__ float    s_wv[32];
    __shared__ int      s_ws[32];

    if (tid == 0) {
        size_t off = 0;
        int boff = 0;
        s_bit_off[0] = 0;
        for (int t = 0; t < KROQ_TILE_LEN; ++t) {
            const int kt = ds_in[t];
            s_ds[t] = kt;
            s_bpo[t] = off;
            off += (size_t)(S >> kt);
            boff += kt;
            s_bit_off[t + 1] = boff;
        }
    }
    __syncthreads();

    const __half h_zero = __float2half_rn(0.0f);
    const __half h_inf  = kroq_h_pos_inf();

    for (int tile = slot; tile < n_tiles; tile += n_slots) {
        if (tid < KROQ_TILE_LEN) {
            s_x[tid] = targets[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid];
        }
        for (int s = tid; s < S; s += nthreads) {
            dp0[s] = h_zero;
        }
        __syncthreads();

        __half* dp_prev = dp0;
        __half* dp_curr = dp1;

        // 16-step circular wrap warmup (0-reduction centering on dp_prev[0])
        const int W = 16;
        for (int w = 0; w < W; ++w) {
            const int t = (KROQ_TILE_LEN - W + w) & 255;
            const float r0 = __half2float(dp_prev[0]);
            const float shift = isfinite(r0) ? r0 : 0.0f;
            v4_viterbi_step_fp16dp_dispatch<STATE_BITS, USE_INLINE_CB>(
                dp_prev, dp_curr, bp_buf, lut, s_ds[t], s_x[t], shift, lut_mode, 0
            );
            __syncthreads();
            __half* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
        }

        const int best_s = v4_argmin_dp_fp16_cuda<STATE_BITS>(dp_prev, s_wv, s_ws);
        const int si = (best_s >= 0) ? best_s : 0;
        for (int s = tid; s < S; s += nthreads) {
            dp_prev[s] = (s == si) ? h_zero : h_inf;
        }
        __syncthreads();

        // 256-step enforced circular pass (0-reduction centering on dp_prev[si])
        for (int t = 0; t < KROQ_TILE_LEN; ++t) {
            const float rs = __half2float(dp_prev[si]);
            const float shift = isfinite(rs) ? rs : 0.0f;
            v4_viterbi_step_fp16dp_dispatch<STATE_BITS, USE_INLINE_CB>(
                dp_prev, dp_curr, bp_buf + s_bpo[t], lut, s_ds[t], s_x[t], shift, lut_mode, 1
            );
            __syncthreads();
            __half* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
        }

        if (tid == 0) {
            uint32_t d = (uint32_t)si;
            for (int t = KROQ_TILE_LEN - 1; t >= 0; --t) {
                s_st[t] = d;
                const int kt = s_ds[t];
                const uint32_t q = d >> kt;
                const uint32_t j = (uint32_t)bp_buf[s_bpo[t] + (size_t)q];
                d = q | (j << (STATE_BITS - kt));
            }
        }
        __syncthreads();

        if (tid < KROQ_TILE_LEN) {
            const uint32_t my_st = s_st[tid];
            if (out_q != nullptr) {
                out_q[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid] =
                    USE_INLINE_CB
                        ? v4_codebook_eval_f16_cuda(my_st, STATE_MASK, lut_mode)
                        : lut[my_st];
            }
            if (out_states != nullptr) {
                out_states[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid] = my_st;
            }
        }

        if (out_packed != nullptr && tid < total_words) {
            const int bit0 = tid << 4;
            int lo = 0, hi = KROQ_TILE_LEN;
            for (int it = 0; it < 8; ++it) {
                const int mid = (lo + hi) >> 1;
                if (s_bit_off[mid] <= bit0) lo = mid; else hi = mid;
            }
            int cur_t = lo;
            uint16_t word = 0u;
            for (int bi = 0; bi < 16; ++bi) {
                const int bp = bit0 + bi;
                while (bp >= s_bit_off[cur_t + 1]) {
                    cur_t++;
                }
                const int kt = s_ds[cur_t];
                const int b_in_step = bp - s_bit_off[cur_t];
                const uint32_t bit = (s_st[cur_t] >> (kt - 1 - b_in_step)) & 1u;
                word = (uint16_t)(word | (uint16_t)(bit << (15 - bi)));
            }
            out_packed[(size_t)tile * (size_t)total_words + (size_t)tid] = word;
        }
        __syncthreads();
    }
}

// =========================================================================
// Mode 4: Exact W=16 FP16-DP Turbo with Warp-Ballot Bit-Plane u32 Backpointers
//   - Packs exact kt-bit backpointers (1/2/3/4/5/6 bits/entry) via __ballot_sync
//   - 4x less BP write BW at K=2.0, 2.67x at K=3.0, 2x at K=4.0 vs u8!
//   - Streaming __stcs writes; 0 extra shared memory; outlier-proof FP16-DP
// =========================================================================
template <int STATE_BITS, int USE_INLINE_CB, int KT>
__device__ __forceinline__ void v4_viterbi_step_fp16dp_bitplane_kt(
    const __half* __restrict__ dp_prev,
    __half* __restrict__ dp_curr,
    uint32_t* __restrict__ bp_row_u32,
    const float* __restrict__ lut,
    float tgt,
    float prev_shift,
    int lut_mode,
    int write_bp
) {
    constexpr int S = 1 << STATE_BITS;
    constexpr uint32_t STATE_MASK = (1u << STATE_BITS) - 1u;
    constexpr int BRANCH = 1 << KT;
    constexpr int STRIDE = S >> KT;
    constexpr int HI_SHIFT = STATE_BITS - KT;

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane = tid & 31;
    const __half h_inf = kroq_h_pos_inf();
    const float neg_2tgt = -2.0f * tgt;

    for (int q = tid; q < STRIDE; q += nthreads) {
        float best_v = __half2float(dp_prev[q]);
        int   best_j = 0;
        #pragma unroll 4
        for (int j = 1; j < BRANCH; ++j) {
            const float v = __half2float(dp_prev[q | (j << HI_SHIFT)]);
            if (v < best_v) {
                best_v = v;
                best_j = j;
            }
        }
        if (write_bp) {
            uint32_t my_plane = 0u;
            #pragma unroll
            for (int b = 0; b < KT; ++b) {
                const uint32_t plane = __ballot_sync(0xFFFFFFFFu, ((best_j >> b) & 1) != 0);
                if (lane == b) my_plane = plane;
            }
            if (lane < KT) {
                __stcs(&bp_row_u32[(q >> 5) * KT + lane], my_plane);
            }
        }
        const float shifted_v = isfinite(best_v) ? (best_v - prev_shift) : INFINITY;
        const int d_warp0 = (q - lane) << KT;
        #pragma unroll 4
        for (int c = 0; c < BRANCH; ++c) {
            const int lane_off = (c << 5) + lane;
            const float bv = __shfl_sync(0xFFFFFFFFu, shifted_v, lane_off >> KT);
            const int d = d_warp0 + lane_off;
            if (isfinite(bv)) {
                const float cb = USE_INLINE_CB
                    ? v4_codebook_eval_f16_cuda((uint32_t)d, STATE_MASK, lut_mode)
                    : lut[d];
                float nv = __fmaf_rn(cb, __fadd_rn(cb, neg_2tgt), bv);
                nv = fminf(fmaxf(nv, -KROQ_FP16_VALID_LIMIT), KROQ_FP16_VALID_LIMIT);
                dp_curr[d] = __float2half_rn(nv);
            } else {
                dp_curr[d] = h_inf;
            }
        }
    }
}

template <int STATE_BITS, int USE_INLINE_CB>
__device__ __forceinline__ void v4_viterbi_step_fp16dp_bitplane_dispatch(
    const __half* __restrict__ dp_prev,
    __half* __restrict__ dp_curr,
    uint32_t* __restrict__ bp_row_u32,
    const float* __restrict__ lut,
    int kt,
    float tgt,
    float prev_shift,
    int lut_mode,
    int write_bp
) {
    switch (kt) {
        case 1: v4_viterbi_step_fp16dp_bitplane_kt<STATE_BITS, USE_INLINE_CB, 1>(dp_prev, dp_curr, bp_row_u32, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 2: v4_viterbi_step_fp16dp_bitplane_kt<STATE_BITS, USE_INLINE_CB, 2>(dp_prev, dp_curr, bp_row_u32, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 3: v4_viterbi_step_fp16dp_bitplane_kt<STATE_BITS, USE_INLINE_CB, 3>(dp_prev, dp_curr, bp_row_u32, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 4: v4_viterbi_step_fp16dp_bitplane_kt<STATE_BITS, USE_INLINE_CB, 4>(dp_prev, dp_curr, bp_row_u32, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 5: v4_viterbi_step_fp16dp_bitplane_kt<STATE_BITS, USE_INLINE_CB, 5>(dp_prev, dp_curr, bp_row_u32, lut, tgt, prev_shift, lut_mode, write_bp); break;
        case 6: v4_viterbi_step_fp16dp_bitplane_kt<STATE_BITS, USE_INLINE_CB, 6>(dp_prev, dp_curr, bp_row_u32, lut, tgt, prev_shift, lut_mode, write_bp); break;
        default: break;
    }
}

template <int STATE_BITS, int USE_INLINE_CB>
__global__ void kroq_viterbi_encode_fp16dp_bitplane_kernel(
    const float* __restrict__ targets,
    const float* __restrict__ lut,
    const int*   __restrict__ ds_in,
    int n_tiles,
    int lut_mode,
    size_t bp_total_u32,
    int total_words,
    __half*   __restrict__ scratch_dp,
    uint32_t* __restrict__ scratch_bp_u32,
    float*    __restrict__ out_q,
    uint32_t* __restrict__ out_states,
    uint16_t* __restrict__ out_packed
) {
    constexpr int S = 1 << STATE_BITS;
    constexpr uint32_t STATE_MASK = (1u << STATE_BITS) - 1u;

    const int slot     = blockIdx.x;
    const int n_slots  = gridDim.x;
    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;

    __half*   dp0    = scratch_dp + (size_t)slot * (size_t)(2 * S);
    __half*   dp1    = dp0 + (size_t)S;
    uint32_t* bp_buf = scratch_bp_u32 + (size_t)slot * bp_total_u32;

    __shared__ float    s_x[KROQ_TILE_LEN];
    __shared__ int      s_ds[KROQ_TILE_LEN];
    __shared__ size_t   s_bpo[KROQ_TILE_LEN];
    __shared__ int      s_bit_off[KROQ_TILE_LEN + 1];
    __shared__ uint32_t s_st[KROQ_TILE_LEN];
    __shared__ float    s_wv[32];
    __shared__ int      s_ws[32];

    if (tid == 0) {
        size_t off = 0;
        int boff = 0;
        s_bit_off[0] = 0;
        for (int t = 0; t < KROQ_TILE_LEN; ++t) {
            const int kt = ds_in[t];
            s_ds[t] = kt;
            s_bpo[t] = off;
            off += (size_t)((S >> (kt + 5)) * kt);
            boff += kt;
            s_bit_off[t + 1] = boff;
        }
    }
    __syncthreads();

    const __half h_zero = __float2half_rn(0.0f);
    const __half h_inf  = kroq_h_pos_inf();

    for (int tile = slot; tile < n_tiles; tile += n_slots) {
        if (tid < KROQ_TILE_LEN) {
            s_x[tid] = targets[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid];
        }
        for (int s = tid; s < S; s += nthreads) {
            dp0[s] = h_zero;
        }
        __syncthreads();

        __half* dp_prev = dp0;
        __half* dp_curr = dp1;

        const int W = 16;
        for (int w = 0; w < W; ++w) {
            const int t = (KROQ_TILE_LEN - W + w) & 255;
            const float r0 = __half2float(dp_prev[0]);
            const float shift = isfinite(r0) ? r0 : 0.0f;
            v4_viterbi_step_fp16dp_bitplane_dispatch<STATE_BITS, USE_INLINE_CB>(
                dp_prev, dp_curr, bp_buf, lut, s_ds[t], s_x[t], shift, lut_mode, 0
            );
            __syncthreads();
            __half* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
        }

        const int best_s = v4_argmin_dp_fp16_cuda<STATE_BITS>(dp_prev, s_wv, s_ws);
        const int si = (best_s >= 0) ? best_s : 0;
        for (int s = tid; s < S; s += nthreads) {
            dp_prev[s] = (s == si) ? h_zero : h_inf;
        }
        __syncthreads();

        for (int t = 0; t < KROQ_TILE_LEN; ++t) {
            const float rs = __half2float(dp_prev[si]);
            const float shift = isfinite(rs) ? rs : 0.0f;
            v4_viterbi_step_fp16dp_bitplane_dispatch<STATE_BITS, USE_INLINE_CB>(
                dp_prev, dp_curr, bp_buf + s_bpo[t], lut, s_ds[t], s_x[t], shift, lut_mode, 1
            );
            __syncthreads();
            __half* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
        }

        if (tid == 0) {
            uint32_t d = (uint32_t)si;
            for (int t = KROQ_TILE_LEN - 1; t >= 0; --t) {
                s_st[t] = d;
                const int kt = s_ds[t];
                const uint32_t q = d >> kt;
                const uint32_t widx = (q >> 5) * (uint32_t)kt;
                const uint32_t bit = q & 31u;
                const uint32_t* row = bp_buf + s_bpo[t];
                uint32_t j = 0u;
                for (int b = 0; b < kt; ++b) {
                    j |= ((row[widx + b] >> bit) & 1u) << b;
                }
                d = q | (j << (STATE_BITS - kt));
            }
        }
        __syncthreads();

        if (tid < KROQ_TILE_LEN) {
            const uint32_t my_st = s_st[tid];
            if (out_q != nullptr) {
                out_q[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid] =
                    USE_INLINE_CB
                        ? v4_codebook_eval_f16_cuda(my_st, STATE_MASK, lut_mode)
                        : lut[my_st];
            }
            if (out_states != nullptr) {
                out_states[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid] = my_st;
            }
        }

        if (out_packed != nullptr && tid < total_words) {
            const int bit0 = tid << 4;
            int lo = 0, hi = KROQ_TILE_LEN;
            for (int it = 0; it < 8; ++it) {
                const int mid = (lo + hi) >> 1;
                if (s_bit_off[mid] <= bit0) lo = mid; else hi = mid;
            }
            int cur_t = lo;
            uint16_t word = 0u;
            for (int bi = 0; bi < 16; ++bi) {
                const int bp = bit0 + bi;
                while (bp >= s_bit_off[cur_t + 1]) {
                    cur_t++;
                }
                const int kt = s_ds[cur_t];
                const int b_in_step = bp - s_bit_off[cur_t];
                const uint32_t bit = (s_st[cur_t] >> (kt - 1 - b_in_step)) & 1u;
                word = (uint16_t)(word | (uint16_t)(bit << (15 - bi)));
            }
            out_packed[(size_t)tile * (size_t)total_words + (size_t)tid] = word;
        }
        __syncthreads();
    }
}

// =========================================================================
// R68 Phase 2: SRAM-Only Circular-Seam Beam Viterbi (modes 5/6/7)
//   - mode 5: beam_circ_k1024 (+0.08..+0.14 dB vs exact FP32, 6x-11x faster)
//   - mode 6: beam_circ_k512  (-0.00..-0.07 dB vs exact FP32, 10x-20x faster)
//   - mode 7: beam_circ_k256  (-0.21..-0.30 dB vs exact FP32, 17x-34x faster)
//   - Full FP32 cost in SMEM (zero FP16 precision loss at 4.0 bpw!)
//   - Outlier-proof cb*(cb - 2*tgt) step metric + per-step min_cost shift
//   - 2-pass IEEE-float log-bucket histogram (as_uint(delta)>>20, zero sort!)
//   - Exact min-cost open-addressed SMEM hash dedup (atomicCAS + atomicMin)
//   - O(1) circular wrap-seam eval via s_head_d / s_head_cost at t=255
//   - Forward circular pass after backtrack -> 100% 0-ULP KRQ1 wire format!
// =========================================================================
__device__ __forceinline__ int kroq_beam_cost_bin(float delta) {
    if (delta <= 0.0f || !isfinite(delta)) return (delta <= 0.0f) ? 0 : 255;
    const int b = (int)(__float_as_uint(delta) >> 20) - 0x380;
    return (b < 0) ? 0 : ((b > 255) ? 255 : b);
}

static inline size_t kroq_beam_smem_bytes(int k_beam) {
    // s_cost(2K*4) + s_head_cost(2K*4) + s_head_d(2K*4) + s_ht_key(2K*4) + s_ht_best(2K*4)
    // + s_state(2K*2) + s_free(K*2) + fixed meta (5408 bytes)
    return (size_t)k_beam * 46u + 5408u;
}

template <int K_BEAM, int USE_INLINE_CB>
__global__ void kroq_beam_circ_encode_kernel(
    const float* __restrict__ targets,      // [n_tiles, 256]
    const float* __restrict__ lut,          // [65536] (unused if USE_INLINE_CB=1)
    const int*   __restrict__ ds_in,        // [256]
    int n_tiles,
    int lut_mode,
    int total_words,
    uint16_t* __restrict__ scratch_bp,      // [n_slots, 256 * K_BEAM]
    float*    __restrict__ out_q,           // [n_tiles, 256] (nullable)
    uint32_t* __restrict__ out_states,      // [n_tiles, 256] (nullable)
    uint16_t* __restrict__ out_packed       // [n_tiles, total_words] (nullable)
) {
    constexpr int S = 65536;
    constexpr uint32_t STATE_MASK = 0xFFFFu;
    constexpr int H = 2 * K_BEAM;
    constexpr uint32_t H_MASK = (uint32_t)(H - 1);

    extern __shared__ unsigned char smem_raw[];
    size_t off = 0;
    float*    s_cost      = (float*)(smem_raw + off);    off += (size_t)(2 * K_BEAM) * sizeof(float);
    float*    s_head_cost = (float*)(smem_raw + off);    off += (size_t)(2 * K_BEAM) * sizeof(float);
    uint32_t* s_head_d    = (uint32_t*)(smem_raw + off); off += (size_t)(2 * K_BEAM) * sizeof(uint32_t);
    uint32_t* s_ht_key    = (uint32_t*)(smem_raw + off); off += (size_t)H * sizeof(uint32_t);
    uint32_t* s_ht_best   = (uint32_t*)(smem_raw + off); off += (size_t)H * sizeof(uint32_t);
    uint32_t* s_hist      = (uint32_t*)(smem_raw + off); off += 256u * sizeof(uint32_t);
    float*    s_x         = (float*)(smem_raw + off);    off += KROQ_TILE_LEN * sizeof(float);
    int*      s_ds        = (int*)(smem_raw + off);      off += KROQ_TILE_LEN * sizeof(int);
    int*      s_bit_off   = (int*)(smem_raw + off);      off += 260u * sizeof(int);
    uint32_t* s_st        = (uint32_t*)(smem_raw + off); off += KROQ_TILE_LEN * sizeof(uint32_t);
    uint16_t* s_state     = (uint16_t*)(smem_raw + off); off += (size_t)(2 * K_BEAM) * sizeof(uint16_t);
    uint16_t* s_free      = (uint16_t*)(smem_raw + off); off += (size_t)K_BEAM * sizeof(uint16_t);
    float*    s_wv        = (float*)(smem_raw + off);    off += 32u * sizeof(float);
    int*      s_ws        = (int*)(smem_raw + off);      off += 32u * sizeof(int);

    __shared__ float s_min_c;
    __shared__ int   s_tau;
    __shared__ int   s_out_cnt;
    __shared__ int   s_free_cnt;
    __shared__ int   s_add_cnt;
    __shared__ int   s_m_tail;
    __shared__ int   s_head_bits;
    __shared__ int   s_best_i;

    const int slot     = blockIdx.x;
    const int n_slots  = gridDim.x;
    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int nwarps   = nthreads >> 5;

    uint16_t* bp_buf = scratch_bp + (size_t)slot * (size_t)(KROQ_TILE_LEN * K_BEAM);

    if (tid == 0) {
        int boff = 0;
        int mt = 0;
        s_bit_off[0] = 0;
        for (int t = 0; t < KROQ_TILE_LEN; ++t) {
            const int kt = ds_in[t];
            s_ds[t] = kt;
            boff += kt;
            s_bit_off[t + 1] = boff;
            if (mt == 0 && boff >= 16) mt = t + 1;
        }
        if (mt == 0) mt = KROQ_TILE_LEN;
        s_m_tail = mt;
        s_head_bits = s_bit_off[mt];
    }
    __syncthreads();

    const int m_tail = s_m_tail;
    const int head_bits = s_head_bits;

    for (int tile = slot; tile < n_tiles; tile += n_slots) {
        if (tid < KROQ_TILE_LEN) {
            s_x[tid] = targets[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid];
        }
        __syncthreads();

        // -----------------------------------------------------------------
        // t = 0: Evaluate all 65,536 states (distinct; no hash dedup needed)
        // -----------------------------------------------------------------
        int cur = 0;
        int cur_n = 0;
        {
            const int kt0 = s_ds[0];
            const uint32_t dmask0 = (1u << kt0) - 1u;
            const float neg2 = -2.0f * s_x[0];

            float lmin = INFINITY;
            for (int s = tid; s < S; s += nthreads) {
                const float cb = USE_INLINE_CB
                    ? v4_codebook_eval_f16_cuda((uint32_t)s, STATE_MASK, lut_mode)
                    : lut[s];
                const float c = __fmaf_rn(cb, __fadd_rn(cb, neg2), 0.0f);
                if (c < lmin) lmin = c;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, o));
            }
            if (lane == 0) s_wv[warp] = lmin;
            if (tid < 256) s_hist[tid] = 0u;
            __syncthreads();
            if (warp == 0) {
                float bm = (lane < nwarps) ? s_wv[lane] : INFINITY;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    bm = fminf(bm, __shfl_down_sync(0xFFFFFFFFu, bm, o));
                }
                if (lane == 0) s_min_c = isfinite(bm) ? bm : 0.0f;
            }
            __syncthreads();
            const float min_c = s_min_c;

            for (int s = tid; s < S; s += nthreads) {
                const float cb = USE_INLINE_CB
                    ? v4_codebook_eval_f16_cuda((uint32_t)s, STATE_MASK, lut_mode)
                    : lut[s];
                const float c = __fmaf_rn(cb, __fadd_rn(cb, neg2), 0.0f);
                atomicAdd(&s_hist[kroq_beam_cost_bin(c - min_c)], 1u);
            }
            __syncthreads();

            if (tid == 0) {
                uint32_t acc = 0u;
                int tau = 255;
                for (int b = 0; b < 256; ++b) {
                    acc += s_hist[b];
                    if (acc >= (uint32_t)K_BEAM) { tau = b; break; }
                }
                s_tau = tau;
                s_out_cnt = 0;
            }
            __syncthreads();
            const int tau = s_tau;

            for (int s = tid; s < S; s += nthreads) {
                const float cb = USE_INLINE_CB
                    ? v4_codebook_eval_f16_cuda((uint32_t)s, STATE_MASK, lut_mode)
                    : lut[s];
                const float c = __fmaf_rn(cb, __fadd_rn(cb, neg2), 0.0f);
                if (kroq_beam_cost_bin(c - min_c) < tau) {
                    const int pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < K_BEAM) {
                        s_cost[pos] = c - min_c;
                        s_state[pos] = (uint16_t)s;
                        const uint32_t d = (uint32_t)s & dmask0;
                        s_head_d[pos] = d;
                        s_head_cost[pos] = c;
                        bp_buf[pos] = (uint16_t)(d & 0x3Fu);
                    }
                }
            }
            __syncthreads();
            if (s_out_cnt < K_BEAM) {
                for (int s = tid; s < S; s += nthreads) {
                    if (*(volatile int*)&s_out_cnt >= K_BEAM) break;
                    const float cb = USE_INLINE_CB
                        ? v4_codebook_eval_f16_cuda((uint32_t)s, STATE_MASK, lut_mode)
                        : lut[s];
                    const float c = __fmaf_rn(cb, __fadd_rn(cb, neg2), 0.0f);
                    if (kroq_beam_cost_bin(c - min_c) == tau) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < K_BEAM) {
                            s_cost[pos] = c - min_c;
                            s_state[pos] = (uint16_t)s;
                            const uint32_t d = (uint32_t)s & dmask0;
                            s_head_d[pos] = d;
                            s_head_cost[pos] = c;
                            bp_buf[pos] = (uint16_t)(d & 0x3Fu);
                        }
                    }
                }
                __syncthreads();
            }
            cur_n = (s_out_cnt < K_BEAM) ? s_out_cnt : K_BEAM;
        }

        // -----------------------------------------------------------------
        // t = 1..255: Expand + 2-Pass Log Histogram + Exact Min-Cost Hash Dedup
        // -----------------------------------------------------------------
        for (int t = 1; t < KROQ_TILE_LEN; ++t) {
            const int nxt = cur ^ 1;
            const int cur_off = cur * K_BEAM;
            const int nxt_off = nxt * K_BEAM;
            const int kt = s_ds[t];
            const uint32_t dmask = (1u << kt) - 1u;
            const int n_cand = cur_n << kt;
            const float neg2 = -2.0f * s_x[t];
            const int is_head = (t < m_tail);

            float lmin = INFINITY;
            for (int idx = tid; idx < n_cand; idx += nthreads) {
                const int p = idx >> kt;
                const float pc = s_cost[cur_off + p];
                if (!isfinite(pc)) continue;
                const uint32_t d = (uint32_t)idx & dmask;
                const uint32_t ns = (((uint32_t)s_state[cur_off + p] << kt) | d) & STATE_MASK;
                const float cb = USE_INLINE_CB
                    ? v4_codebook_eval_f16_cuda(ns, STATE_MASK, lut_mode)
                    : lut[ns];
                const float c = __fmaf_rn(cb, __fadd_rn(cb, neg2), pc);
                if (c < lmin) lmin = c;
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, o));
            }
            if (lane == 0) s_wv[warp] = lmin;
            if (tid < 256) s_hist[tid] = 0u;
            __syncthreads();
            if (warp == 0) {
                float bm = (lane < nwarps) ? s_wv[lane] : INFINITY;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    bm = fminf(bm, __shfl_down_sync(0xFFFFFFFFu, bm, o));
                }
                if (lane == 0) s_min_c = isfinite(bm) ? bm : 0.0f;
            }
            __syncthreads();
            const float min_c = s_min_c;

            // Pass 1: Histogram
            for (int idx = tid; idx < n_cand; idx += nthreads) {
                const int p = idx >> kt;
                const float pc = s_cost[cur_off + p];
                if (!isfinite(pc)) continue;
                const uint32_t d = (uint32_t)idx & dmask;
                const uint32_t ns = (((uint32_t)s_state[cur_off + p] << kt) | d) & STATE_MASK;
                const float cb = USE_INLINE_CB
                    ? v4_codebook_eval_f16_cuda(ns, STATE_MASK, lut_mode)
                    : lut[ns];
                const float c = __fmaf_rn(cb, __fadd_rn(cb, neg2), pc);
                atomicAdd(&s_hist[kroq_beam_cost_bin(c - min_c)], 1u);
            }
            __syncthreads();

            // Single-thread prefix scan + parallel hash table clear
            if (tid == 0) {
                uint32_t acc = 0u;
                int tau = 255;
                for (int b = 0; b < 256; ++b) {
                    acc += s_hist[b];
                    if (acc >= (uint32_t)K_BEAM) { tau = b; break; }
                }
                s_tau = tau;
                s_out_cnt = 0;
                s_free_cnt = 0;
                s_add_cnt = 0;
            }
            for (int h = tid; h < H; h += nthreads) {
                s_ht_key[h] = 0xFFFFFFFFu;
                s_ht_best[h] = 0xFFFFFFFFu;
            }
            __syncthreads();
            const int tau = s_tau;

            uint16_t* bp_row = bp_buf + (size_t)t * (size_t)K_BEAM;

            // Pass 2a: Compact strictly bin < tau (mathematically guaranteed < K_BEAM)
            for (int idx = tid; idx < n_cand; idx += nthreads) {
                const int p = idx >> kt;
                const float pc = s_cost[cur_off + p];
                if (!isfinite(pc)) continue;
                const uint32_t d = (uint32_t)idx & dmask;
                const uint32_t ns = (((uint32_t)s_state[cur_off + p] << kt) | d) & STATE_MASK;
                const float cb = USE_INLINE_CB
                    ? v4_codebook_eval_f16_cuda(ns, STATE_MASK, lut_mode)
                    : lut[ns];
                const float ec = __fmaf_rn(cb, __fadd_rn(cb, neg2), 0.0f);
                const float c = pc + ec;
                if (kroq_beam_cost_bin(c - min_c) < tau) {
                    const int m = atomicAdd(&s_out_cnt, 1);
                    if (m < K_BEAM) {
                        s_cost[nxt_off + m] = c - min_c;
                        s_state[nxt_off + m] = (uint16_t)ns;
                        s_head_d[nxt_off + m] = is_head ? ((s_head_d[cur_off + p] << kt) | d) : s_head_d[cur_off + p];
                        s_head_cost[nxt_off + m] = is_head ? (s_head_cost[cur_off + p] + ec) : s_head_cost[cur_off + p];
                        bp_row[m] = (uint16_t)(((uint32_t)p << 6) | (d & 0x3Fu));
                    }
                }
            }
            __syncthreads();
            const int m = (s_out_cnt < K_BEAM) ? s_out_cnt : K_BEAM;

            // Step D: Exact min-cost dedup on nxt[0..m-1] via open-addressed hash table
            for (int i = tid; i < m; i += nthreads) {
                const uint32_t ns = (uint32_t)s_state[nxt_off + i];
                const uint32_t h0 = (ns * 40503u) & H_MASK;
                for (int pr = 0; pr < 64; ++pr) {
                    const uint32_t hh = (h0 + (uint32_t)pr) & H_MASK;
                    const uint32_t prev = atomicCAS(&s_ht_key[hh], 0xFFFFFFFFu, ns);
                    if (prev == 0xFFFFFFFFu || prev == ns) {
                        const uint32_t c20 = (__float_as_uint(fmaxf(0.0f, s_cost[nxt_off + i])) >> 11) & 0xFFFFFu;
                        atomicMin(&s_ht_best[hh], (c20 << 11) | (uint32_t)i);
                        break;
                    }
                }
            }
            __syncthreads();

            for (int i = tid; i < m; i += nthreads) {
                const uint32_t ns = (uint32_t)s_state[nxt_off + i];
                const uint32_t h0 = (ns * 40503u) & H_MASK;
                int alive = 0;
                for (int pr = 0; pr < 64; ++pr) {
                    const uint32_t hh = (h0 + (uint32_t)pr) & H_MASK;
                    if (s_ht_key[hh] == ns) {
                        alive = ((s_ht_best[hh] & 0x7FFu) == (uint32_t)i) ? 1 : 0;
                        break;
                    }
                }
                if (!alive) {
                    s_cost[nxt_off + i] = INFINITY;
                    const int fpos = atomicAdd(&s_free_cnt, 1);
                    s_free[fpos] = (uint16_t)i;
                }
            }
            __syncthreads();

            const int free_cnt = s_free_cnt;
            const int need = K_BEAM - (m - free_cnt);

            // Pass 2b (bin == tau) then Pass 2c (bin > tau if duplicate burst left < K_BEAM)
            for (int pass = 0; pass < 2 && s_add_cnt < need; ++pass) {
                for (int idx = tid; idx < n_cand; idx += nthreads) {
                    if (*(volatile int*)&s_add_cnt >= need) break;
                    const int p = idx >> kt;
                    const float pc = s_cost[cur_off + p];
                    if (!isfinite(pc)) continue;
                    const uint32_t d = (uint32_t)idx & dmask;
                    const uint32_t ns = (((uint32_t)s_state[cur_off + p] << kt) | d) & STATE_MASK;
                    const float cb = USE_INLINE_CB
                        ? v4_codebook_eval_f16_cuda(ns, STATE_MASK, lut_mode)
                        : lut[ns];
                    const float ec = __fmaf_rn(cb, __fadd_rn(cb, neg2), 0.0f);
                    const float c = pc + ec;
                    const int b = kroq_beam_cost_bin(c - min_c);
                    if (pass == 0 ? (b != tau) : (b <= tau)) continue;
                    const uint32_t h0 = (ns * 40503u) & H_MASK;
                    int inserted = 0;
                    for (int pr = 0; pr < 64; ++pr) {
                        const uint32_t hh = (h0 + (uint32_t)pr) & H_MASK;
                        const uint32_t curk = ((volatile uint32_t*)s_ht_key)[hh];
                        if (curk == ns) break;
                        if (curk == 0xFFFFFFFFu) {
                            const uint32_t prev = atomicCAS(&s_ht_key[hh], 0xFFFFFFFFu, ns);
                            if (prev == 0xFFFFFFFFu) { inserted = 1; break; }
                            if (prev == ns) break;
                        }
                    }
                    if (!inserted) continue;
                    const int k = atomicAdd(&s_add_cnt, 1);
                    if (k < need) {
                        const int pos = (k < free_cnt) ? (int)s_free[k] : (m + (k - free_cnt));
                        s_cost[nxt_off + pos] = c - min_c;
                        s_state[nxt_off + pos] = (uint16_t)ns;
                        s_head_d[nxt_off + pos] = is_head ? ((s_head_d[cur_off + p] << kt) | d) : s_head_d[cur_off + p];
                        s_head_cost[nxt_off + pos] = is_head ? (s_head_cost[cur_off + p] + ec) : s_head_cost[cur_off + p];
                        bp_row[pos] = (uint16_t)(((uint32_t)p << 6) | (d & 0x3Fu));
                    }
                }
                __syncthreads();
            }

            const int added = (s_add_cnt < need) ? s_add_cnt : need;
            const int cand_n = m + (added - free_cnt);
            const int next_n = (cand_n > m) ? cand_n : m;
            cur_n = (next_n < K_BEAM) ? next_n : K_BEAM;
            cur = nxt;
        }

        // -----------------------------------------------------------------
        // Finalization (t = 255): O(1) true circular wrap-seam evaluation!
        // -----------------------------------------------------------------
        {
            const int cur_off = cur * K_BEAM;
            float bv = INFINITY;
            int   bi = 0;
            for (int i = tid; i < cur_n; i += nthreads) {
                const float pc = s_cost[cur_off + i];
                if (!isfinite(pc)) continue;
                uint32_t c = (uint32_t)s_state[cur_off + i];
                const uint32_t hd = s_head_d[cur_off + i];
                int rem = head_bits;
                float hc = 0.0f;
                for (int m = 0; m < m_tail; ++m) {
                    const int km = s_ds[m];
                    rem -= km;
                    const uint32_t d = (hd >> rem) & ((1u << km) - 1u);
                    c = ((c << km) | d) & STATE_MASK;
                    const float cb = USE_INLINE_CB
                        ? v4_codebook_eval_f16_cuda(c, STATE_MASK, lut_mode)
                        : lut[c];
                    hc = __fmaf_rn(cb, __fadd_rn(cb, -2.0f * s_x[m]), hc);
                }
                const float tot = (pc - s_head_cost[cur_off + i]) + hc;
                if (tot < bv || (tot == bv && i < bi)) {
                    bv = tot;
                    bi = i;
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, o);
                const int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, o);
                if (ov < bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_wv[warp] = bv; s_ws[warp] = bi; }
            __syncthreads();
            if (warp == 0) {
                float gv = (lane < nwarps) ? s_wv[lane] : INFINITY;
                int   gi = (lane < nwarps) ? s_ws[lane] : 0;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_down_sync(0xFFFFFFFFu, gv, o);
                    const int   oi = __shfl_down_sync(0xFFFFFFFFu, gi, o);
                    if (ov < gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
                }
                if (lane == 0) s_best_i = gi;
            }
            __syncthreads();

            if (tid == 0) {
                const int win = s_best_i;
                const uint32_t win_state = (uint32_t)s_state[cur_off + win];
                int idx = win;
                for (int t = KROQ_TILE_LEN - 1; t >= 0; --t) {
                    const uint16_t e = bp_buf[(size_t)t * (size_t)K_BEAM + (size_t)idx];
                    s_st[t] = (uint32_t)(e & 0x3Fu);
                    idx = (int)(e >> 6);
                }
                // Forward circular wrap pass -> exact 0-ULP KRQ1 states for t=0..255!
                uint32_t cs = win_state;
                for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                    const int kt = s_ds[t];
                    cs = ((cs << kt) | s_st[t]) & STATE_MASK;
                    s_st[t] = cs;
                }
            }
            __syncthreads();
        }

        if (tid < KROQ_TILE_LEN) {
            const uint32_t my_st = s_st[tid];
            if (out_q != nullptr) {
                out_q[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid] =
                    USE_INLINE_CB
                        ? v4_codebook_eval_f16_cuda(my_st, STATE_MASK, lut_mode)
                        : lut[my_st];
            }
            if (out_states != nullptr) {
                out_states[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid] = my_st;
            }
        }

        if (out_packed != nullptr && tid < total_words) {
            const int bit0 = tid << 4;
            int lo = 0, hi = KROQ_TILE_LEN;
            for (int it = 0; it < 8; ++it) {
                const int mid = (lo + hi) >> 1;
                if (s_bit_off[mid] <= bit0) lo = mid; else hi = mid;
            }
            int cur_t = lo;
            uint16_t word = 0u;
            for (int bi = 0; bi < 16; ++bi) {
                const int bp = bit0 + bi;
                while (bp >= s_bit_off[cur_t + 1]) {
                    cur_t++;
                }
                const int kt = s_ds[cur_t];
                const int b_in_step = bp - s_bit_off[cur_t];
                const uint32_t bit = (s_st[cur_t] >> (kt - 1 - b_in_step)) & 1u;
                word = (uint16_t)(word | (uint16_t)(bit << (15 - bi)));
            }
            out_packed[(size_t)tile * (size_t)total_words + (size_t)tid] = word;
        }
        __syncthreads();
    }
}

// =========================================================================
// Main Persistent-Slot Multi-Tile Viterbi + Optional Bit-Pack Kernel
// =========================================================================
template <int STATE_BITS, int USE_INLINE_CB>
__global__ void kroq_viterbi_encode_kernel(
    const float* __restrict__ targets,      // [n_tiles, 256]
    const float* __restrict__ lut,          // [S] (unused if USE_INLINE_CB=1)
    const int*   __restrict__ ds_in,        // [256]
    int n_tiles,
    int mode,                               // -1=W=16 2-pass, 0=WAVA, 1=1-pass, 2=Turbo W=16 (272 steps)
    int lut_mode,                           // 0=cubic02, 1=3inst
    size_t bp_total,
    int total_words,
    float*    __restrict__ scratch_dp,      // [n_slots, 2 * S]
    uint8_t*  __restrict__ scratch_bp,      // [n_slots, bp_total]
    float*    __restrict__ out_q,           // [n_tiles, 256] (nullable)
    uint32_t* __restrict__ out_states,      // [n_tiles, 256] (nullable)
    uint16_t* __restrict__ out_packed       // [n_tiles, total_words] (nullable)
) {
    constexpr int S = 1 << STATE_BITS;
    constexpr uint32_t STATE_MASK = (1u << STATE_BITS) - 1u;

    const int slot     = blockIdx.x;
    const int n_slots  = gridDim.x;
    const int tid      = threadIdx.x;
    const int nthreads = blockDim.x;

    float*   dp0    = scratch_dp + (size_t)slot * (size_t)(2 * S);
    float*   dp1    = dp0 + (size_t)S;
    uint8_t* bp_buf = scratch_bp + (size_t)slot * bp_total;

    __shared__ float    s_x[KROQ_TILE_LEN];
    __shared__ int      s_ds[KROQ_TILE_LEN];
    __shared__ size_t   s_bpo[KROQ_TILE_LEN];
    __shared__ int      s_bit_off[KROQ_TILE_LEN + 1];
    __shared__ uint32_t s_st[KROQ_TILE_LEN];
    __shared__ float    s_wv[32];
    __shared__ int      s_ws[32];
    __shared__ int      s_chosen;
    __shared__ int      s_s_init;
    __shared__ int      s_p1_end;
    __shared__ int      s_found;
    __shared__ int      s_wava_done;

    if (tid == 0) {
        size_t off = 0;
        int boff = 0;
        s_bit_off[0] = 0;
        for (int t = 0; t < KROQ_TILE_LEN; ++t) {
            const int kt = ds_in[t];
            s_ds[t] = kt;
            s_bpo[t] = off;
            off += (size_t)(S >> kt);
            boff += kt;
            s_bit_off[t + 1] = boff;
        }
    }
    __syncthreads();

    for (int tile = slot; tile < n_tiles; tile += n_slots) {
        if (tid < KROQ_TILE_LEN) {
            s_x[tid] = targets[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid];
        }
        for (int s = tid; s < S; s += nthreads) {
            dp0[s] = 0.0f;
        }
        __syncthreads();

        float* dp_prev = dp0;
        float* dp_curr = dp1;

        if (mode == 2) {
            // Turbo W=16 Tail-Biting: 16-step wrap warmup + 256-step enforced circular pass (272 steps)
            const int W = 16;
            for (int w = 0; w < W; ++w) {
                const int t = (KROQ_TILE_LEN - W + w) & 255;
                v4_viterbi_step_dispatch<STATE_BITS, USE_INLINE_CB>(
                    dp_prev, dp_curr, bp_buf, lut, s_ds[t], s_x[t], lut_mode, 0
                );
                __syncthreads();
                float* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
            }
            const int best_s = v4_argmin_dp_cuda<STATE_BITS>(dp_prev, KROQ_COST_REJECT, s_wv, s_ws);
            const int si = (best_s >= 0) ? best_s : 0;
            for (int s = tid; s < S; s += nthreads) {
                dp_prev[s] = (s == si) ? 0.0f : KROQ_COST_INVALID;
            }
            __syncthreads();

            for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                v4_viterbi_step_dispatch<STATE_BITS, USE_INLINE_CB>(
                    dp_prev, dp_curr, bp_buf + s_bpo[t], lut, s_ds[t], s_x[t], lut_mode, 1
                );
                __syncthreads();
                float* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
            }
            if (tid == 0) {
                s_chosen = si;
            }
            __syncthreads();
        } else {
            // Pass 1: Free-start forward Viterbi (modes -1, 0, 1)
            const int p1_write_bp = (mode == 1) ? 1 : 0;
            for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                v4_viterbi_step_dispatch<STATE_BITS, USE_INLINE_CB>(
                    dp_prev, dp_curr, bp_buf + s_bpo[t], lut, s_ds[t], s_x[t], lut_mode, p1_write_bp
                );
                __syncthreads();
                float* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
            }
            const int p1_best = v4_argmin_dp_cuda<STATE_BITS>(dp_prev, KROQ_COST_REJECT, s_wv, s_ws);
            if (tid == 0) {
                s_p1_end = (p1_best >= 0) ? p1_best : 0;
                s_chosen = s_p1_end;
                s_found = (mode == 1) ? 1 : 0;
                s_wava_done = 0;
            }
            __syncthreads();

            if (mode == -1) {
                // Exact W=16 wrapped seam (matches v4_wire_pack.c mode == -1 bit-for-bit!)
                const int W = 16;
                for (int t = 0; t < W; ++t) {
                    v4_viterbi_step_dispatch<STATE_BITS, USE_INLINE_CB>(
                        dp_prev, dp_curr, bp_buf + s_bpo[t], lut, s_ds[t], s_x[t], lut_mode, 1
                    );
                    __syncthreads();
                    float* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
                }
                const int w_end = v4_argmin_dp_cuda<STATE_BITS>(dp_prev, KROQ_COST_REJECT, s_wv, s_ws);
                if (tid == 0) {
                    uint32_t d = (uint32_t)((w_end >= 0) ? w_end : 0);
                    for (int wt = W - 1; wt >= 0; --wt) {
                        const int kt = s_ds[wt];
                        const uint32_t q = d >> kt;
                        const uint32_t j = (uint32_t)bp_buf[s_bpo[wt] + (size_t)q];
                        d = q | (j << (STATE_BITS - kt));
                    }
                    s_s_init = (int)d;
                }
                __syncthreads();

                const int si = s_s_init;
                for (int s = tid; s < S; s += nthreads) {
                    dp_prev[s] = (s == si) ? 0.0f : KROQ_COST_INVALID;
                }
                __syncthreads();

                for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                    v4_viterbi_step_dispatch<STATE_BITS, USE_INLINE_CB>(
                        dp_prev, dp_curr, bp_buf + s_bpo[t], lut, s_ds[t], s_x[t], lut_mode, 1
                    );
                    __syncthreads();
                    float* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
                }
                if (tid == 0) {
                    s_chosen = si;
                }
                __syncthreads();
            } else if (mode == 0) {
                // Exact WAVA 2-pass + top-256 closed-cycle search
                for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                    v4_viterbi_step_dispatch<STATE_BITS, USE_INLINE_CB>(
                        dp_prev, dp_curr, bp_buf + s_bpo[t], lut, s_ds[t], s_x[t], lut_mode, 1
                    );
                    __syncthreads();
                    float* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
                }
                for (int k = 0; k < 256; ++k) {
                    const int bs = v4_argmin_dp_cuda<STATE_BITS>(dp_prev, KROQ_COST_INVALID, s_wv, s_ws);
                    if (tid == 0) {
                        if (bs < 0) {
                            s_wava_done = 1;
                        } else {
                            uint32_t d = (uint32_t)bs;
                            for (int t = KROQ_TILE_LEN - 1; t >= 0; --t) {
                                const int kt = s_ds[t];
                                const uint32_t q = d >> kt;
                                const uint32_t j = (uint32_t)bp_buf[s_bpo[t] + (size_t)q];
                                d = q | (j << (STATE_BITS - kt));
                            }
                            if ((int)d == bs) {
                                s_chosen = bs;
                                s_found = 1;
                                s_wava_done = 1;
                            } else {
                                dp_prev[bs] = KROQ_COST_REJECT;
                            }
                        }
                    }
                    __syncthreads();
                    if (s_wava_done != 0) break;
                }
                if (s_found == 0) {
                    const int si = s_p1_end;
                    for (int s = tid; s < S; s += nthreads) {
                        dp_prev[s] = (s == si) ? 0.0f : KROQ_COST_INVALID;
                    }
                    __syncthreads();
                    for (int t = 0; t < KROQ_TILE_LEN; ++t) {
                        v4_viterbi_step_dispatch<STATE_BITS, USE_INLINE_CB>(
                            dp_prev, dp_curr, bp_buf + s_bpo[t], lut, s_ds[t], s_x[t], lut_mode, 1
                        );
                        __syncthreads();
                        float* tmp = dp_prev; dp_prev = dp_curr; dp_curr = tmp;
                    }
                    if (tid == 0) {
                        s_chosen = si;
                    }
                    __syncthreads();
                }
            }
        }

        // Backtrack into shared memory
        if (tid == 0) {
            uint32_t d = (uint32_t)s_chosen;
            for (int t = KROQ_TILE_LEN - 1; t >= 0; --t) {
                s_st[t] = d;
                const int kt = s_ds[t];
                const uint32_t q = d >> kt;
                const uint32_t j = (uint32_t)bp_buf[s_bpo[t] + (size_t)q];
                d = q | (j << (STATE_BITS - kt));
            }
        }
        __syncthreads();

        if (tid < KROQ_TILE_LEN) {
            const uint32_t my_st = s_st[tid];
            if (out_q != nullptr) {
                out_q[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid] =
                    USE_INLINE_CB
                        ? v4_codebook_eval_f16_cuda(my_st, STATE_MASK, lut_mode)
                        : lut[my_st];
            }
            if (out_states != nullptr) {
                out_states[(size_t)tile * (size_t)KROQ_TILE_LEN + (size_t)tid] = my_st;
            }
        }

        if (out_packed != nullptr && tid < total_words) {
            const int bit0 = tid << 4;
            int lo = 0, hi = KROQ_TILE_LEN;
            for (int it = 0; it < 8; ++it) {
                const int mid = (lo + hi) >> 1;
                if (s_bit_off[mid] <= bit0) lo = mid; else hi = mid;
            }
            int cur_t = lo;
            uint16_t word = 0u;
            for (int bi = 0; bi < 16; ++bi) {
                const int bp = bit0 + bi;
                while (bp >= s_bit_off[cur_t + 1]) {
                    cur_t++;
                }
                const int kt = s_ds[cur_t];
                const int b_in_step = bp - s_bit_off[cur_t];
                const uint32_t bit = (s_st[cur_t] >> (kt - 1 - b_in_step)) & 1u;
                word = (uint16_t)(word | (uint16_t)(bit << (15 - bi)));
            }
            out_packed[(size_t)tile * (size_t)total_words + (size_t)tid] = word;
        }
        __syncthreads();
    }
}

// =========================================================================
// Persistent High-Water-Mark CUDA Scratch Pool (Zero per-call cudaMalloc!)
// =========================================================================
struct CudaScratchPool {
    float*    d_dp = nullptr;      size_t cap_dp = 0;
    uint8_t*  d_bp = nullptr;      size_t cap_bp = 0;
    float*    d_targets = nullptr; size_t cap_targets = 0;
    float*    d_out_q = nullptr;   size_t cap_out_q = 0;
    uint32_t* d_out_st = nullptr;  size_t cap_out_st = 0;
    uint16_t* d_out_pk = nullptr;  size_t cap_out_pk = 0;
    float*    d_lut = nullptr;     size_t cap_lut = 0;
    int*      d_ds = nullptr;
    int       last_ds[KROQ_TILE_LEN];
    int       has_last_ds = 0;
    int       num_sms = 58;
    int       initialized = 0;
    int       device_id = -1;
    float*    h_cubic02_b16 = nullptr;
    cudaEvent_t  last_event = nullptr;
    cudaStream_t last_stream = nullptr;
    int       has_last_stream = 0;
    int       has_recorded = 0;
    int       attr_1024_i = 0;
    int       attr_1024_l = 0;

    cudaError_t wait_prior_stream(cudaStream_t stream) {
        if (last_event == nullptr || !has_recorded) return cudaSuccess;
        if (has_last_stream && last_stream == stream) return cudaSuccess;
        // Cross-stream reuse of d_dp/d_bp/d_ds/d_lut (and host-visible ds cache).
        has_last_ds = 0;
        KROQ_CUDA_CHECK(cudaStreamWaitEvent(stream, last_event, 0));
        return cudaSuccess;
    }

    cudaError_t record_stream(cudaStream_t stream) {
        if (last_event == nullptr) return cudaErrorInvalidResourceHandle;
        KROQ_CUDA_CHECK(cudaEventRecord(last_event, stream));
        last_stream = stream;
        has_last_stream = 1;
        has_recorded = 1;
        return cudaSuccess;
    }

    cudaError_t sync_last_event() {
        if (last_event == nullptr || !has_recorded) return cudaSuccess;
        KROQ_CUDA_CHECK(cudaEventSynchronize(last_event));
        return cudaSuccess;
    }

    cudaError_t init_once(int dev, cudaStream_t stream) {
        if (initialized) return cudaSuccess;
        device_id = dev;
        cudaDeviceProp prop;
        cudaError_t err = cudaGetDeviceProperties(&prop, dev);
        if (err != cudaSuccess) {
            fprintf(stderr, "kroq_trellis_cuda: cudaGetDeviceProperties failed: %s\n",
                    cudaGetErrorString(err));
            return err;
        }
        num_sms = prop.multiProcessorCount;
        float* tmp = nullptr;
        auto fail_init = [&](cudaError_t e, const char* what) -> cudaError_t {
            fprintf(stderr, "kroq_trellis_cuda: %s failed: %s\n", what, cudaGetErrorString(e));
            if (tmp != nullptr) {
                cudaStreamSynchronize(stream);
                cudaFree(tmp);
                tmp = nullptr;
            }
            release();
            return e;
        };
        err = cudaMalloc(&d_ds, KROQ_TILE_LEN * sizeof(int));
        if (err != cudaSuccess) return fail_init(err, "cudaMalloc(d_ds)");
        h_cubic02_b16 = (float*)malloc((1u << 16) * sizeof(float));
        if (h_cubic02_b16 == nullptr) {
            fprintf(stderr, "kroq_trellis_cuda: host LUT malloc failed\n");
            release();
            return cudaErrorMemoryAllocation;
        }
        err = cudaMalloc(&tmp, (1u << 16) * sizeof(float));
        if (err != cudaSuccess) return fail_init(err, "cudaMalloc(tmp)");
        eval_cubic02_lut_kernel<<<(1u << 16) / 256, 256, 0, stream>>>(16, 0, tmp);
        err = cudaGetLastError();
        if (err != cudaSuccess) return fail_init(err, "eval_cubic02_lut_kernel");
        err = cudaMemcpyAsync(h_cubic02_b16, tmp, (1u << 16) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return fail_init(err, "cudaMemcpyAsync(h_cubic02_b16)");
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return fail_init(err, "cudaStreamSynchronize(init)");
        err = cudaFree(tmp);
        tmp = nullptr;
        if (err != cudaSuccess) return fail_init(err, "cudaFree(tmp)");
        err = cudaEventCreateWithFlags(&last_event, cudaEventDisableTiming);
        if (err != cudaSuccess) return fail_init(err, "cudaEventCreateWithFlags(last_event)");
        initialized = 1;
        return cudaSuccess;
    }

    template <typename T>
    cudaError_t ensure(T** ptr, size_t* cap, size_t need_bytes) {
        if (*cap >= need_bytes && *ptr != nullptr) return cudaSuccess;
        if (*ptr != nullptr) {
            KROQ_CUDA_CHECK(sync_last_event());
            KROQ_CUDA_CHECK(cudaFree(*ptr));
            *ptr = nullptr;
            *cap = 0;
        }
        size_t alloc_b = need_bytes < 4096 ? 4096 : need_bytes;
        cudaError_t err = cudaMalloc(ptr, alloc_b);
        if (err != cudaSuccess) {
            fprintf(stderr, "kroq_trellis_cuda: cudaMalloc(%zu) failed: %s\n", alloc_b, cudaGetErrorString(err));
            *ptr = nullptr;
            *cap = 0;
            return err;
        }
        *cap = alloc_b;
        return cudaSuccess;
    }

    cudaError_t release() {
        cudaError_t e = cudaSuccess;
        cudaError_t t;
        if (last_event != nullptr) {
            if (has_recorded) {
                t = cudaEventSynchronize(last_event);
                if (t != cudaSuccess) e = t;
            }
            t = cudaEventDestroy(last_event);
            last_event = nullptr;
            if (t != cudaSuccess) e = t;
        }
        has_recorded = 0;
        has_last_stream = 0;
        last_stream = nullptr;
#define KROQ_FREE_DEV(p) do { if ((p) != nullptr) { t = cudaFree(p); (p) = nullptr; if (t != cudaSuccess) e = t; } } while (0)
        KROQ_FREE_DEV(d_dp);
        KROQ_FREE_DEV(d_bp);
        KROQ_FREE_DEV(d_targets);
        KROQ_FREE_DEV(d_out_q);
        KROQ_FREE_DEV(d_out_st);
        KROQ_FREE_DEV(d_out_pk);
        KROQ_FREE_DEV(d_lut);
        KROQ_FREE_DEV(d_ds);
#undef KROQ_FREE_DEV
        free(h_cubic02_b16);
        h_cubic02_b16 = nullptr;
        cap_dp = cap_bp = cap_targets = cap_out_q = cap_out_st = cap_out_pk = cap_lut = 0;
        has_last_ds = 0;
        attr_1024_i = 0;
        attr_1024_l = 0;
        initialized = 0;
        return e;
    }
};

static CudaScratchPool g_pools[KROQ_MAX_CUDA_DEVS];
static std::mutex g_pool_mu[KROQ_MAX_CUDA_DEVS];

static cudaError_t kroq_lock_current_pool(CudaScratchPool** pool_out, int* dev_out,
                                          std::unique_lock<std::mutex>* lock_out) {
    int dev = 0;
    KROQ_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= KROQ_MAX_CUDA_DEVS) {
        fprintf(stderr, "kroq_trellis_cuda: device %d exceeds KROQ_MAX_CUDA_DEVS\n", dev);
        return cudaErrorInvalidDevice;
    }
    *lock_out = std::unique_lock<std::mutex>(g_pool_mu[dev]);
    *pool_out = &g_pools[dev];
    *dev_out = dev;
    return cudaSuccess;
}

static int resolve_mode_override(int mode) {
    const char* env = getenv("KROQ_CUDA_TRELLIS_MODE_OVERRIDE");
    if (env != nullptr && env[0] != '\0') {
        return atoi(env);
    }
    const char* tmode = getenv("KROQ_TRELLIS_MODE");
    if (tmode != nullptr && tmode[0] != '\0') {
        if (strcmp(tmode, "auto") == 0 || strcmp(tmode, "beam1024") == 0 || strcmp(tmode, "beam_circ_k1024") == 0) return 5;
        if (strcmp(tmode, "beam512") == 0 || strcmp(tmode, "beam_circ_k512") == 0) return 6;
        if (strcmp(tmode, "beam256") == 0 || strcmp(tmode, "beam_circ_k256") == 0) return 7;
        if (strcmp(tmode, "exact_bp") == 0 || strcmp(tmode, "exact4") == 0) return 4;
        if (strcmp(tmode, "exact") == 0 || strcmp(tmode, "exact3") == 0) return 3;
        if (strcmp(tmode, "fp32_exact") == 0) return -1;
    }
    return mode;
}

static cudaError_t launch_viterbi_core(
    CudaScratchPool* pool,
    int dev,
    cudaStream_t stream,
    const float* d_targets,
    const float* lut_host_or_null,
    const int*   ds_host,
    int T,
    int L,
    int state_bits,
    int mode,
    float*    d_out_q,
    uint32_t* d_out_st,
    uint16_t* d_out_pk,
    int       total_words,
    int       force_inline_cubic02
) {
    KROQ_CUDA_CHECK(pool->init_once(dev, stream));
    KROQ_CUDA_CHECK(pool->wait_prior_stream(stream));
    if (L != KROQ_TILE_LEN || T <= 0) return cudaSuccess;

    int eff_mode = resolve_mode_override(mode);
    const int S = 1 << state_bits;
    if (state_bits != 16 && eff_mode >= 5 && eff_mode <= 7) {
        eff_mode = 4; // beam_circ targets canonical B=16 KRQ1; fall back cleanly for B=18
    }

    size_t bp_total = 0;
    size_t bp_total_u32 = 0;
    int total_bits = 0;
    for (int t = 0; t < KROQ_TILE_LEN; ++t) {
        const int kt = ds_host[t];
        bp_total += (size_t)(S >> kt);
        bp_total_u32 += (size_t)((S >> (kt + 5)) * kt);
        total_bits += kt;
    }
    if (total_words <= 0) total_words = total_bits / 16;

    // Fit concurrent working set cleanly inside L4's 48 MiB L2 cache!
    // FP16-DP B=16 (modes 3/4): 256 KiB/slot -> 2 * num_sms (116 slots = 29.0 MiB < 48 MiB L2!)
    // FP32-DP B=16 (modes -1..2): 512 KiB/slot -> num_sms
    // beam_circ (modes 5/6/7): SMEM-only DP; BP = 512/256/128 KiB/slot
    int max_slots;
    if (eff_mode == 3 || eff_mode == 4) {
        max_slots = (state_bits == 16) ? (2 * pool->num_sms) : 20;
    } else if (eff_mode == 5) {
        max_slots = pool->num_sms;
    } else if (eff_mode == 6 || eff_mode == 7) {
        max_slots = 2 * pool->num_sms;
    } else {
        max_slots = (state_bits == 16) ? pool->num_sms : 20;
    }
    const char* slots_env = getenv("KROQ_CUDA_MAX_SLOTS");
    if (slots_env != nullptr && slots_env[0] != '\0') {
        int req = atoi(slots_env);
        if (req > 0) max_slots = req;
    }
    const int n_slots = (T < max_slots) ? T : max_slots;
    // Maximize SM warp occupancy: 1024 thr/blk when 1 blk/SM, 512 thr/blk when 2 blk/SM
    const int threads = (eff_mode >= 5) ? 512 : ((n_slots <= pool->num_sms) ? 1024 : 512);

    if (eff_mode >= 5 && eff_mode <= 7) {
        const int k_beam = (eff_mode == 5) ? 1024 : ((eff_mode == 6) ? 512 : 256);
        KROQ_CUDA_CHECK(pool->ensure(&pool->d_bp, &pool->cap_bp, (size_t)n_slots * (size_t)(KROQ_TILE_LEN * k_beam) * sizeof(uint16_t)));
    } else if (eff_mode == 4) {
        KROQ_CUDA_CHECK(pool->ensure(&pool->d_dp, &pool->cap_dp, (size_t)n_slots * (size_t)(2 * S) * sizeof(__half)));
        KROQ_CUDA_CHECK(pool->ensure(&pool->d_bp, &pool->cap_bp, (size_t)n_slots * bp_total_u32 * sizeof(uint32_t)));
    } else {
        const size_t dp_elem_sz = (eff_mode == 3) ? sizeof(__half) : sizeof(float);
        KROQ_CUDA_CHECK(pool->ensure(&pool->d_dp, &pool->cap_dp, (size_t)n_slots * (size_t)(2 * S) * dp_elem_sz));
        KROQ_CUDA_CHECK(pool->ensure(&pool->d_bp, &pool->cap_bp, (size_t)n_slots * bp_total));
    }
    if (!pool->has_last_ds || memcmp(pool->last_ds, ds_host, KROQ_TILE_LEN * sizeof(int)) != 0) {
        KROQ_CUDA_CHECK(cudaMemcpyAsync(pool->d_ds, ds_host, KROQ_TILE_LEN * sizeof(int), cudaMemcpyHostToDevice, stream));
        memcpy(pool->last_ds, ds_host, KROQ_TILE_LEN * sizeof(int));
        pool->has_last_ds = 1;
    }

    int use_inline = force_inline_cubic02;
    if (!use_inline && lut_host_or_null != nullptr && state_bits == 16 && pool->h_cubic02_b16 != nullptr) {
        if (memcmp(lut_host_or_null, pool->h_cubic02_b16, (size_t)S * sizeof(float)) == 0) {
            use_inline = 1;
        }
    }

    const float* d_lut_ptr = nullptr;
    if (!use_inline && lut_host_or_null != nullptr) {
        KROQ_CUDA_CHECK(pool->ensure(&pool->d_lut, &pool->cap_lut, (size_t)S * sizeof(float)));
        KROQ_CUDA_CHECK(cudaMemcpyAsync(pool->d_lut, lut_host_or_null, (size_t)S * sizeof(float), cudaMemcpyHostToDevice, stream));
        d_lut_ptr = pool->d_lut;
    }

    if (eff_mode >= 5 && eff_mode <= 7) {
        uint16_t* d_bp_u16 = reinterpret_cast<uint16_t*>(pool->d_bp);
        if (eff_mode == 5) {
            const size_t smem = kroq_beam_smem_bytes(1024);
            if (use_inline) {
                if (!pool->attr_1024_i) { KROQ_CUDA_CHECK(cudaFuncSetAttribute(kroq_beam_circ_encode_kernel<1024, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)); pool->attr_1024_i = 1; }
                kroq_beam_circ_encode_kernel<1024, 1><<<n_slots, threads, smem, stream>>>(d_targets, nullptr, pool->d_ds, T, 0, total_words, d_bp_u16, d_out_q, d_out_st, d_out_pk);
            } else {
                if (!pool->attr_1024_l) { KROQ_CUDA_CHECK(cudaFuncSetAttribute(kroq_beam_circ_encode_kernel<1024, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)); pool->attr_1024_l = 1; }
                kroq_beam_circ_encode_kernel<1024, 0><<<n_slots, threads, smem, stream>>>(d_targets, d_lut_ptr, pool->d_ds, T, 0, total_words, d_bp_u16, d_out_q, d_out_st, d_out_pk);
            }
        } else if (eff_mode == 6) {
            const size_t smem = kroq_beam_smem_bytes(512);
            if (use_inline) {
                kroq_beam_circ_encode_kernel<512, 1><<<n_slots, threads, smem, stream>>>(d_targets, nullptr, pool->d_ds, T, 0, total_words, d_bp_u16, d_out_q, d_out_st, d_out_pk);
            } else {
                kroq_beam_circ_encode_kernel<512, 0><<<n_slots, threads, smem, stream>>>(d_targets, d_lut_ptr, pool->d_ds, T, 0, total_words, d_bp_u16, d_out_q, d_out_st, d_out_pk);
            }
        } else {
            const size_t smem = kroq_beam_smem_bytes(256);
            if (use_inline) {
                kroq_beam_circ_encode_kernel<256, 1><<<n_slots, threads, smem, stream>>>(d_targets, nullptr, pool->d_ds, T, 0, total_words, d_bp_u16, d_out_q, d_out_st, d_out_pk);
            } else {
                kroq_beam_circ_encode_kernel<256, 0><<<n_slots, threads, smem, stream>>>(d_targets, d_lut_ptr, pool->d_ds, T, 0, total_words, d_bp_u16, d_out_q, d_out_st, d_out_pk);
            }
        }
    } else if (eff_mode == 4) {
        __half* d_dp_h = reinterpret_cast<__half*>(pool->d_dp);
        uint32_t* d_bp_u32 = reinterpret_cast<uint32_t*>(pool->d_bp);
        if (state_bits == 16) {
            if (use_inline) {
                kroq_viterbi_encode_fp16dp_bitplane_kernel<16, 1><<<n_slots, threads, 0, stream>>>(d_targets, nullptr, pool->d_ds, T, 0, bp_total_u32, total_words, d_dp_h, d_bp_u32, d_out_q, d_out_st, d_out_pk);
            } else {
                kroq_viterbi_encode_fp16dp_bitplane_kernel<16, 0><<<n_slots, threads, 0, stream>>>(d_targets, d_lut_ptr, pool->d_ds, T, 0, bp_total_u32, total_words, d_dp_h, d_bp_u32, d_out_q, d_out_st, d_out_pk);
            }
        } else if (state_bits == 18) {
            if (use_inline) {
                kroq_viterbi_encode_fp16dp_bitplane_kernel<18, 1><<<n_slots, threads, 0, stream>>>(d_targets, nullptr, pool->d_ds, T, 0, bp_total_u32, total_words, d_dp_h, d_bp_u32, d_out_q, d_out_st, d_out_pk);
            } else {
                kroq_viterbi_encode_fp16dp_bitplane_kernel<18, 0><<<n_slots, threads, 0, stream>>>(d_targets, d_lut_ptr, pool->d_ds, T, 0, bp_total_u32, total_words, d_dp_h, d_bp_u32, d_out_q, d_out_st, d_out_pk);
            }
        }
    } else if (eff_mode == 3) {
        __half* d_dp_h = reinterpret_cast<__half*>(pool->d_dp);
        if (state_bits == 16) {
            if (use_inline) {
                kroq_viterbi_encode_fp16dp_kernel<16, 1><<<n_slots, threads, 0, stream>>>(
                    d_targets, nullptr, pool->d_ds, T, 0, bp_total, total_words,
                    d_dp_h, pool->d_bp, d_out_q, d_out_st, d_out_pk
                );
            } else {
                kroq_viterbi_encode_fp16dp_kernel<16, 0><<<n_slots, threads, 0, stream>>>(
                    d_targets, d_lut_ptr, pool->d_ds, T, 0, bp_total, total_words,
                    d_dp_h, pool->d_bp, d_out_q, d_out_st, d_out_pk
                );
            }
        } else if (state_bits == 18) {
            if (use_inline) {
                kroq_viterbi_encode_fp16dp_kernel<18, 1><<<n_slots, threads, 0, stream>>>(
                    d_targets, nullptr, pool->d_ds, T, 0, bp_total, total_words,
                    d_dp_h, pool->d_bp, d_out_q, d_out_st, d_out_pk
                );
            } else {
                kroq_viterbi_encode_fp16dp_kernel<18, 0><<<n_slots, threads, 0, stream>>>(
                    d_targets, d_lut_ptr, pool->d_ds, T, 0, bp_total, total_words,
                    d_dp_h, pool->d_bp, d_out_q, d_out_st, d_out_pk
                );
            }
        }
    } else if (state_bits == 16) {
        if (use_inline) {
            kroq_viterbi_encode_kernel<16, 1><<<n_slots, threads, 0, stream>>>(
                d_targets, nullptr, pool->d_ds, T, eff_mode, 0, bp_total, total_words,
                pool->d_dp, pool->d_bp, d_out_q, d_out_st, d_out_pk
            );
        } else {
            kroq_viterbi_encode_kernel<16, 0><<<n_slots, threads, 0, stream>>>(
                d_targets, d_lut_ptr, pool->d_ds, T, eff_mode, 0, bp_total, total_words,
                pool->d_dp, pool->d_bp, d_out_q, d_out_st, d_out_pk
            );
        }
    } else if (state_bits == 18) {
        if (use_inline) {
            kroq_viterbi_encode_kernel<18, 1><<<n_slots, threads, 0, stream>>>(
                d_targets, nullptr, pool->d_ds, T, eff_mode, 0, bp_total, total_words,
                pool->d_dp, pool->d_bp, d_out_q, d_out_st, d_out_pk
            );
        } else {
            kroq_viterbi_encode_kernel<18, 0><<<n_slots, threads, 0, stream>>>(
                d_targets, d_lut_ptr, pool->d_ds, T, eff_mode, 0, bp_total, total_words,
                pool->d_dp, pool->d_bp, d_out_q, d_out_st, d_out_pk
            );
        }
    }
    KROQ_CUDA_CHECK(cudaGetLastError());
    KROQ_CUDA_CHECK(pool->record_stream(stream));
    return cudaSuccess;
}

extern "C" {

void eval_cubic02_lut_cuda_stream(int state_bits, int lut_mode, float* out_host, cudaStream_t stream);
void quantize_v4_wava_states_batch_stream(
    const float* targets, const float* lut, const int* ds, int T, int L,
    int state_bits, int mode, int num_threads, float* out_q, uint32_t* out_states,
    cudaStream_t stream);
void quantize_v4_wava_states_batch_dev_pack_stream(
    const float* d_targets, const int* ds_host, int T, int L, int state_bits, int mode,
    int total_words, float* d_out_q, uint16_t* packed_host, cudaStream_t stream);
void quantize_v4_wava_states_batch_dev_pack_devout_stream(
    const float* d_targets, const int* ds, int T, int L, int state_bits, int mode,
    int total_words, float* d_out_q, uint16_t* d_out_packed, cudaStream_t stream);

void eval_cubic02_lut_cuda(int state_bits, int lut_mode, float* out_host) {
    eval_cubic02_lut_cuda_stream(state_bits, lut_mode, out_host, /*stream=*/0);
}

void eval_cubic02_lut_cuda_stream(int state_bits, int lut_mode, float* out_host, cudaStream_t stream) {
    const uint32_t n = 1u << state_bits;
    float* d_out = nullptr;
    cudaError_t err = cudaMalloc(&d_out, (size_t)n * sizeof(float));
    if (err != cudaSuccess) {
        fprintf(stderr, "kroq_trellis_cuda: cudaMalloc(d_out) failed: %s\n", cudaGetErrorString(err));
        return;
    }
    eval_cubic02_lut_kernel<<<n / 256, 256, 0, stream>>>(state_bits, lut_mode, d_out);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "kroq_trellis_cuda: eval_cubic02_lut_kernel failed: %s\n", cudaGetErrorString(err));
        cudaStreamSynchronize(stream);
        cudaFree(d_out);
        return;
    }
    err = cudaMemcpyAsync(out_host, d_out, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "kroq_trellis_cuda: cudaMemcpyAsync(out_host) failed: %s\n", cudaGetErrorString(err));
        cudaStreamSynchronize(stream);
        cudaFree(d_out);
        return;
    }
    err = cudaStreamSynchronize(stream);
    cudaError_t free_err = cudaFree(d_out);
    if (err != cudaSuccess) {
        fprintf(stderr, "kroq_trellis_cuda: cudaStreamSynchronize failed: %s\n", cudaGetErrorString(err));
        return;
    }
    if (free_err != cudaSuccess) {
        fprintf(stderr, "kroq_trellis_cuda: cudaFree(d_out) failed: %s\n", cudaGetErrorString(free_err));
    }
}

cudaError_t kroq_cuda_free_pool(int dev) {
    if (dev < 0 || dev >= KROQ_MAX_CUDA_DEVS) return cudaErrorInvalidDevice;
    std::lock_guard<std::mutex> lock(g_pool_mu[dev]);
    int prev = 0;
    cudaError_t e_get = cudaGetDevice(&prev);
    if (e_get != cudaSuccess) return e_get;
    cudaError_t e_set = cudaSetDevice(dev);
    if (e_set != cudaSuccess) return e_set;
    cudaError_t e_rel = g_pools[dev].release();
    cudaError_t e_restore = cudaSetDevice(prev);
    return (e_rel != cudaSuccess) ? e_rel : e_restore;
}

// Exact ABI drop-in for v4_wire_pack.c:quantize_v4_wava_states_batch
void quantize_v4_wava_states_batch(
    const float* targets,
    const float* lut,
    const int*   ds,
    int T,
    int L,
    int state_bits,
    int mode,
    int num_threads,
    float*    out_q,
    uint32_t* out_states
) {
    quantize_v4_wava_states_batch_stream(
        targets, lut, ds, T, L, state_bits, mode, num_threads, out_q, out_states, /*stream=*/0);
}

void quantize_v4_wava_states_batch_stream(
    const float* targets,
    const float* lut,
    const int*   ds,
    int T,
    int L,
    int state_bits,
    int mode,
    int num_threads,
    float*    out_q,
    uint32_t* out_states,
    cudaStream_t stream
) {
    (void)num_threads;
    if (T <= 0 || L != KROQ_TILE_LEN) return;
    CudaScratchPool* pool = nullptr;
    int dev = 0;
    std::unique_lock<std::mutex> lock;
    KROQ_CUDA_CHECK_VOID(kroq_lock_current_pool(&pool, &dev, &lock));
    KROQ_CUDA_CHECK_VOID(pool->init_once(dev, stream));
    KROQ_CUDA_CHECK_VOID(pool->wait_prior_stream(stream));

    const size_t flt_bytes = (size_t)T * (size_t)L * sizeof(float);
    const size_t st_bytes  = (size_t)T * (size_t)L * sizeof(uint32_t);
    KROQ_CUDA_CHECK_VOID(pool->ensure(&pool->d_targets, &pool->cap_targets, flt_bytes));
    KROQ_CUDA_CHECK_VOID(pool->ensure(&pool->d_out_q,   &pool->cap_out_q,   flt_bytes));
    if (out_states != nullptr) {
        KROQ_CUDA_CHECK_VOID(pool->ensure(&pool->d_out_st, &pool->cap_out_st, st_bytes));
    }

    KROQ_CUDA_CHECK_VOID(cudaMemcpyAsync(pool->d_targets, targets, flt_bytes, cudaMemcpyHostToDevice, stream));
    KROQ_CUDA_CHECK_VOID(launch_viterbi_core(
        pool, dev, stream,
        pool->d_targets, lut, ds, T, L, state_bits, mode,
        (out_q != nullptr) ? pool->d_out_q : nullptr,
        (out_states != nullptr) ? pool->d_out_st : nullptr,
        nullptr, 0, 0
    ));
    if (out_q != nullptr) {
        KROQ_CUDA_CHECK_VOID(cudaMemcpyAsync(out_q, pool->d_out_q, flt_bytes, cudaMemcpyDeviceToHost, stream));
    }
    if (out_states != nullptr) {
        KROQ_CUDA_CHECK_VOID(cudaMemcpyAsync(out_states, pool->d_out_st, st_bytes, cudaMemcpyDeviceToHost, stream));
    }
    KROQ_CUDA_CHECK_VOID(pool->record_stream(stream));
    KROQ_CUDA_CHECK_VOID(cudaStreamSynchronize(stream));
}

// Zero-copy GPU-resident entry point: d_targets & d_out_q live on CUDA (PyTorch tensors!),
// and packed_host receives the compact uint16[T, total_words] circular bitstream directly!
void quantize_v4_wava_states_batch_dev_pack(
    const float* d_targets,
    const int*   ds_host,
    int T,
    int L,
    int state_bits,
    int mode,
    int total_words,
    float*    d_out_q,
    uint16_t* packed_host
) {
    quantize_v4_wava_states_batch_dev_pack_stream(
        d_targets, ds_host, T, L, state_bits, mode, total_words, d_out_q, packed_host, /*stream=*/0);
}

void quantize_v4_wava_states_batch_dev_pack_stream(
    const float* d_targets,
    const int*   ds_host,
    int T,
    int L,
    int state_bits,
    int mode,
    int total_words,
    float*    d_out_q,
    uint16_t* packed_host,
    cudaStream_t stream
) {
    if (T <= 0 || L != KROQ_TILE_LEN) return;
    CudaScratchPool* pool = nullptr;
    int dev = 0;
    std::unique_lock<std::mutex> lock;
    KROQ_CUDA_CHECK_VOID(kroq_lock_current_pool(&pool, &dev, &lock));
    KROQ_CUDA_CHECK_VOID(pool->init_once(dev, stream));
    KROQ_CUDA_CHECK_VOID(pool->wait_prior_stream(stream));
    const size_t pk_bytes = (size_t)T * (size_t)total_words * sizeof(uint16_t);
    uint16_t* d_pk = nullptr;
    if (packed_host != nullptr) {
        KROQ_CUDA_CHECK_VOID(pool->ensure(&pool->d_out_pk, &pool->cap_out_pk, pk_bytes));
        d_pk = pool->d_out_pk;
    }
    KROQ_CUDA_CHECK_VOID(launch_viterbi_core(
        pool, dev, stream,
        d_targets, nullptr, ds_host, T, L, state_bits, mode,
        d_out_q, nullptr, d_pk, total_words, 1
    ));
    if (packed_host != nullptr) {
        KROQ_CUDA_CHECK_VOID(cudaMemcpyAsync(packed_host, d_pk, pk_bytes, cudaMemcpyDeviceToHost, stream));
    }
    KROQ_CUDA_CHECK_VOID(pool->record_stream(stream));
    KROQ_CUDA_CHECK_VOID(cudaStreamSynchronize(stream));
}

// Fast C/OpenMP arbitrary-Bresenham circular MSB-first bit-packer
void pack_frac_v4p1_states_c(
    const uint32_t* __restrict__ states_in,
    uint16_t* __restrict__ packed_out,
    int T,
    int L,
    const int* __restrict__ ds,
    int total_words
) {
    #pragma omp parallel for schedule(static) if (T >= 64)
    for (int ti = 0; ti < T; ++ti) {
        const uint32_t* st = states_in + (size_t)ti * (size_t)L;
        uint16_t* pw = packed_out + (size_t)ti * (size_t)total_words;
        memset(pw, 0, (size_t)total_words * sizeof(uint16_t));
        int bit_pos = 0;
        for (int t = 0; t < L; ++t) {
            const int kt = ds[t];
            const uint32_t u = st[t] & ((1u << kt) - 1u);
            for (int b = kt - 1; b >= 0; --b) {
                const uint16_t bit = (uint16_t)((u >> b) & 1u);
                const int wi = bit_pos >> 4;
                const int bi = 15 - (bit_pos & 15);
                pw[wi] |= (uint16_t)(bit << bi);
                bit_pos++;
            }
        }
    }
}

// Fast C/OpenMP arbitrary-Bresenham circular MSB-first bit-unpacker
void unpack_frac_v4p1_states_c(
    const uint16_t* __restrict__ packed_in,
    uint32_t* __restrict__ states_out,
    int T,
    int L,
    int state_bits,
    const int* __restrict__ ds,
    int total_words
) {
    const uint32_t state_mask = (1u << state_bits) - 1u;
    const int total_bits = total_words * 16;

    #pragma omp parallel for schedule(static) if (T >= 64)
    for (int ti = 0; ti < T; ++ti) {
        const uint16_t* pw = packed_in + (size_t)ti * (size_t)total_words;
        uint32_t* st = states_out + (size_t)ti * (size_t)L;
        uint32_t cur = 0u;
        for (int i = total_bits - state_bits; i < total_bits; ++i) {
            const int wi = i >> 4;
            const int bi = 15 - (i & 15);
            const uint32_t bit = (uint32_t)((pw[wi] >> bi) & 1u);
            cur = (cur << 1) | bit;
        }
        cur &= state_mask;
        int bit_pos = 0;
        for (int t = 0; t < L; ++t) {
            const int kt = ds[t];
            for (int b = 0; b < kt; ++b) {
                const int wi = bit_pos >> 4;
                const int bi = 15 - (bit_pos & 15);
                const uint32_t bit = (uint32_t)((pw[wi] >> bi) & 1u);
                cur = ((cur << 1) | bit) & state_mask;
                bit_pos++;
            }
            st[t] = cur;
        }
    }
}

// Zero-stall device-in / device-out API (no D2H sync per LDLQ step!)
void quantize_v4_wava_states_batch_dev_pack_devout(
    const float* d_targets,
    const int*   ds,
    int T,
    int L,
    int state_bits,
    int mode,
    int total_words,
    float*    d_out_q,
    uint16_t* d_out_packed
) {
    quantize_v4_wava_states_batch_dev_pack_devout_stream(
        d_targets, ds, T, L, state_bits, mode, total_words, d_out_q, d_out_packed, /*stream=*/0);
}

void quantize_v4_wava_states_batch_dev_pack_devout_stream(
    const float* d_targets,
    const int*   ds,
    int T,
    int L,
    int state_bits,
    int mode,
    int total_words,
    float*    d_out_q,
    uint16_t* d_out_packed,
    cudaStream_t stream
) {
    if (T <= 0 || L != KROQ_TILE_LEN) return;
    CudaScratchPool* pool = nullptr;
    int dev = 0;
    std::unique_lock<std::mutex> lock;
    KROQ_CUDA_CHECK_VOID(kroq_lock_current_pool(&pool, &dev, &lock));
    KROQ_CUDA_CHECK_VOID(launch_viterbi_core(
        pool, dev, stream,
        d_targets, nullptr, ds, T, L, state_bits, mode,
        d_out_q, nullptr, d_out_packed, total_words, /*force_inline_cubic02=*/1
    ));
}

} // extern "C"
