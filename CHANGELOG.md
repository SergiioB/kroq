# Changelog

All notable changes to KroQ are documented in this file.

## [Unreleased]

### Added

- **KroQ Turbo v2 Intel Xe2 OpenCL trellis encoder (`kernels/xe2/kroq_beam_encode_wg_v4.cl`, `csrc/kroq_trellis_xe2_ocl.h`, `csrc/kroq_trellis_xe2_ocl_v4.cpp`, `scripts/gen_ocl_v4_embed.py`):**
  - Packed-key `uint` Top-4 Viterbi beam search (`kt >= 5`) and 2-pass circular tail-biting encoder covering `n16 = 12..96` with `step_salt` and `K = 256 / 512 / 1024`.
  - Dual-SKU `ocloc` verification in `scripts/check_xe2_ocloc.py` covering `bmg_g31` and `bmg_g21` across all 9 `K_BEAM` and codebook modes (`58` kernels per SKU, `116` dual-SKU kernels total, `0` warnings, `0 B` spill/private/scratch, `0` FP64 SPIR-V/ISA).
  - New `Makefile` target `ocl-v4` producing `build/libkroq_trellis_xe2_ocl_v4.so` with optional embedded AOT zebins.
- **KroQ Turbo v2 native C++ CPU accelerators (`Makefile` target `turbo-native`):**
  - `csrc/kroq_fwht16.cpp` (`libkroq_fwht16.so`): OpenMP block-16 orthonormal FWHT forward/inverse transforms matching `fwht_blocks_f32(..., 16)` to `0.00e+00`.
  - `csrc/kroq_cpu_turbo_v2.cpp` (`libkroq_cpu_turbo_v2.so`): fused multi-expert FP16 upper-triangle unpack + Empirical-Bayes shrinkage + diagonal-preserving OAS + `d > 1e-12` `cond_diag` guard, FP64 batched Cholesky + block-16 LDL solve, and multi-domain minimax k-bucket allocator.
  - `csrc/stage5_turbo.cpp` (`stage5_turbo`): OpenMP streaming `.safetensors` exporter and zero-copy `KRQ1` / `KRZ1` `0-ULP` + passthrough verifier with OpenSSL EVP SHA-256 and a built-in FIPS 180-4 fallback.
- **Batched MoE trellis driver and multi-GPU LPT sharding (`python/kroq/turbo.py`, `python/kroq/native.py`):**
  - One-sided batched LDLQ with `epoch_g = 8` deferred error-feedback flush, batched heterogeneous `H_down` LDL factorization, `gate+up` vs `down` job splitting, memory-bounded batch planning, and lock-safe parameterized multi-GPU Longest-Processing-Time (LPT) work-stealing sharding (fails closed when sequential QEP is active).
- **KroQ v5.1/v5.2 quantizer math modules (`python/kroq/planner.py`, `python/kroq/calibration.py`, `python/kroq/quant_v5.py`, `python/kroq/healer.py`):**
  - Elasticity-weighted multi-domain RD-calibrated MCKP planner (`domain_elasticity_w`, `down_proj` boost, hard `down_proj >= 2.50 bpw` floor, BF16 HC/shared spine accounting, and `hybrid_fullattn_bf16` routing full `.self_attn.` to BF16 and `.linear_attn.` to INT8-g128).
  - Leak-free 64K multi-domain calibration pack builder (`V52_64K_DOMAIN_SEQ_COUNTS`) with automated `0/0` 8-gram overlap guard, train-split validation, and streaming FP64 `UpperTriHessianAccumulator` with `sigma_reg = 0.025` and `eb_prior_tokens = 1536.0`.
  - Closed-form `H_x`-weighted `alpha_opt` variance-restoring scale (`clamp [0.99, 1.035]` for `bpw <= 3.5`, `+0 B` fold into FP16 `svh`), Empirical-Bayes `D_y` shrinkage, Woodbury-dual QEP target update, and `KRZ1` Block-256 `H_lmhead`-LDLQ + Zipf-MCKP packing (`0-ULP` verified).
  - Output-space QR EOS nullspace gradient projection (`project_grad_h_eos_invariant`), dense/routed RMS-separated dual `(svh, suh)` trust-region stepping (`gate.suh == up.suh`), and relative WT2/val FKL acceptance guard (`max(1.5, 0.025 * pre_kl)` and `eos_limit <= 0.145`).
- **CPU test coverage (`tests/test_v52_and_turbo_v2.py`) and offline suite integration (`scripts/verify_all.sh`).**

## [1.0.0]

- Initial clean-room Apache-2.0 release of KroQ (`KRQ1`/`KRZ1` format, C11 reference codec, C++20 verifier, Intel Xe2 and NVIDIA CUDA kernels, Python package, 334 Lean 4 theorems, and receipt-backed benchmarks).
