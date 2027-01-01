// SPDX-License-Identifier: Apache-2.0
// kroq_fwht16.cpp: C++/OpenMP orthonormal block-16 Walsh-Hadamard transform.
// Matches kroq_fwht16_f32 and fwht_blocks_f32(..., 16) bit-for-bit (0-ULP butterfly + 0.25f scale).

#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline void fwht16_inplace_f32(float* v) {
    // Stage 1 (h = 1)
    for (int i = 0; i < 16; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    // Stage 2 (h = 2)
    for (int i = 0; i < 16; i += 4) {
        const float a0 = v[i + 0], b0 = v[i + 2];
        const float a1 = v[i + 1], b1 = v[i + 3];
        v[i + 0] = a0 + b0;
        v[i + 2] = a0 - b0;
        v[i + 1] = a1 + b1;
        v[i + 3] = a1 - b1;
    }
    // Stage 3 (h = 4)
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b;
            v[i + j + 4] = a - b;
        }
    }
    // Stage 4 (h = 8) + orthonormal scale 1 / sqrt(16) = 0.25f
    for (int j = 0; j < 8; ++j) {
        const float a = v[j], b = v[j + 8];
        v[j] = (a + b) * 0.25f;
        v[j + 8] = (a - b) * 0.25f;
    }
}

extern "C" {

void fwht16_rows_f32(float* data, int64_t rows, int64_t K) {
    if (!data || rows <= 0 || K <= 0 || (K & 15) != 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows * K >= 65536)
#endif
    for (int64_t r = 0; r < rows; ++r) {
        float* row = data + r * K;
        for (int64_t c = 0; c < K; c += 16) {
            fwht16_inplace_f32(row + c);
        }
    }
}

// Forward fused: dst[r, :] = FWHT16(src[r, :] * suh[:])
void fwht16_mul_suh_rows_f32(
    const float* src,
    const float* suh,
    float* dst,
    int64_t rows,
    int64_t K
) {
    if (!src || !suh || !dst || rows <= 0 || K <= 0 || (K & 15) != 0) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows * K >= 65536)
#endif
    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * K;
        float* drow = dst + r * K;
        for (int64_t c = 0; c < K; c += 16) {
            float tmp[16];
            for (int j = 0; j < 16; ++j) tmp[j] = srow[c + j] * suh[c + j];
            fwht16_inplace_f32(tmp);
            for (int j = 0; j < 16; ++j) drow[c + j] = tmp[j];
        }
    }
}

// Inverse fused: dst[r, :k_out] = (FWHT16(src[r, :K]) * suh[:K])[:k_out]
void fwht16_inv_mul_suh_rows_f32(
    const float* src,
    const float* suh,
    float* dst,
    int64_t rows,
    int64_t K,
    int64_t k_out
) {
    if (!src || !suh || !dst || rows <= 0 || K <= 0 || (K & 15) != 0 || k_out <= 0 || k_out > K) return;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (rows * K >= 65536)
#endif
    for (int64_t r = 0; r < rows; ++r) {
        const float* srow = src + r * K;
        float* drow = dst + r * k_out;
        for (int64_t c = 0; c < k_out; c += 16) {
            float tmp[16];
            for (int j = 0; j < 16; ++j) tmp[j] = srow[c + j];
            fwht16_inplace_f32(tmp);
            const int64_t rem = k_out - c;
            const int lim = (rem < 16) ? static_cast<int>(rem) : 16;
            for (int j = 0; j < lim; ++j) drow[c + j] = tmp[j] * suh[c + j];
        }
    }
}

}  // extern "C"
