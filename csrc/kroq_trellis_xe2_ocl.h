/* SPDX-License-Identifier: Apache-2.0
 *
 * kroq_trellis_xe2_ocl.h: Intel Arc Battlemage (Xe2 bmg_g31 + bmg_g21) OpenCL
 * workgroup-beam KroQ trellis encoder (K=256 / K=512 / K=1024, 16-bit circular
 * trellis, V4.1 kt>=5 packed-key Top-4, 0x3600 zero-SLM or custom LUT,
 * arbitrary fractional Bresenham schedules n16 in [12..96], optional step_salt).
 */
#ifndef KROQ_TRELLIS_XE2_OCL_H
#define KROQ_TRELLIS_XE2_OCL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* kroq_trellis_version(void);
int kroq_trellis_device_count(void);
int kroq_trellis_set_device(int device_index);
int kroq_trellis_get_device(void);
const char* kroq_trellis_last_error(void);

/* Primary 8-argument batch encode ABI (CUDA-compatible names/order). Returns 0 on success. */
int kroq_trellis_encode_batch_cuda(
    const float* targets,
    int n_tiles,
    const int* ds_in,
    const float* lut,
    int mode,
    float* out_q,
    uint16_t* out_states,
    uint16_t* out_packed
);

/* Same as above with explicit device_index. */
int kroq_trellis_encode_batch_ocl(
    const float* targets,
    int n_tiles,
    const int* ds_in,
    const float* lut,
    int mode,
    float* out_q,
    uint16_t* out_states,
    uint16_t* out_packed,
    int device_index
);

/* Drop-in CPU ABI wrapper (state_bits must be 16, L must be 256). out_states is uint32_t[T, 256]. */
void quantize_v4_wava_states_batch_ocl(
    const float* targets,
    const float* lut,
    const int* ds,
    int T,
    int L,
    int state_bits,
    int mode,
    int num_threads,
    float* out_q,
    uint32_t* out_states
);

/* Same as quantize_v4_wava_states_batch_ocl, returning 0 on success or negative error code. */
int kroq_trellis_quantize_v4_wava_ocl(
    const float* targets,
    const float* lut,
    const int* ds,
    int T,
    int L,
    int state_bits,
    int mode,
    int num_threads,
    float* out_q,
    uint32_t* out_states
);

/* Fast C/OpenMP arbitrary-Bresenham circular MSB-first bit packer and unpacker (CPU-only). */
void pack_frac_v4p1_states_c(
    const uint32_t* states_in,
    uint16_t* packed_out,
    int T,
    int L,
    const int* ds,
    int total_words
);

void unpack_frac_v4p1_states_c(
    const uint16_t* packed_in,
    uint32_t* states_out,
    int T,
    int L,
    int state_bits,
    const int* ds,
    int total_words
);

/* 0x3600 zero-SLM i8 codebook as float32[65536] (i8 * KROQ_SCALE_3600_F32). Returns 0. */
int kroq_trellis_build_lut_3600_f32(float* out_lut);

#ifdef __cplusplus
}
#endif
#endif /* KROQ_TRELLIS_XE2_OCL_H */
