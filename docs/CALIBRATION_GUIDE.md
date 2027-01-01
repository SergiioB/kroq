# KroQ Calibration, Bit Allocation & Healing Guide

This guide documents the calibration mathematics, fail-closed validation invariants, `1/8 bpw` MCKP rate allocation, Lever F sign refinement, and `+0 B` Forward-KL scale healing implemented in [`python/kroq/`](../python/kroq/) and formally verified in [`proofs/`](../proofs/).

---

## 1. Multi-Domain Calibration Corpus Principle

Single-domain WikiText calibration overfits prose statistics and degrades code, math, structured JSON, and multilingual accuracy. KroQ calibration and evaluation both use a balanced **6-domain corpus**:

1. `wiki` (encyclopedic prose)
2. `code` (multi-language source code)
3. `math_stem` (mathematical reasoning & STEM)
4. `structured_json` (schemas, function calls, structured payloads)
5. `multilingual` (non-English natural language)
6. `chat_instruct` (conversational instruction-following)

**Separation invariant:** calibration tokens and evaluation tokens (`sealed6`) MUST be disjoint. Never calibrate on the `sealed6` evaluation splits.

---

## 2. Two-Sided Kronecker-Fisher Geometry (`H_x` & `D_y`)

For a linear projection $y = W x$, quadratic output distortion under weight error $\Delta W = \hat{W} - W$ is governed by both the input activation covariance and output-channel sensitivity:

- **Forward input second moment:** $H_x = \mathbb{E}[x x^\top]$ (stored as upper triangle `triu` to halve cache size, stabilized with Oracle Approximating Shrinkage before LDL/Cholesky factorization).
- **Backward causal-LM output Fisher:** $D_y[l, j] = \mathbb{E}[(\partial \mathcal{L} / \partial y_j)^2]$.

### Fail-Closed Backward Fisher Validation

Before MCKP bit allocation is permitted to consume a backward Fisher vector `D_y`, [`check_backward_fisher_dy_valid()`](../python/kroq/quant.py) enforces four hard checks:

1. `dy_is_backward` must be explicitly `True` (prevents silently feeding activation variance in place of true backward gradients).
2. Zero `NaN` or `±Inf` entries.
3. Strictly non-negative entries (`min >= 0`).
4. Non-collapsed distribution (not all zeros, not constant across channels).

If any check fails, the allocator rejects the invalid Fisher input fail-closed rather than silently skewing bit rates.

### Two-Sided Hadamard Incoherence (`H_128` / `H_16`) & Lever F

- Orthonormal Sylvester Hadamard blocks (`H_d^T = H_d`, `H_d^2 = I_d`, proved in [`proofs/LoRAFusion.lean`](../proofs/LoRAFusion.lean)) flatten outlier peaks before trellis coding.
- **Lever F sign refinement** ([`lever_f_sign_refinement()`](../python/kroq/quant.py)): iteratively optimizes Rademacher input signs `suh ∈ {±1}^K` to minimize post-Hadamard block peaks prior to trellis search (recorded via `FLAG_LEVER_F_OPT`, bit 7).
- **FP16 input scales (`in_scales != 1`):** whenever non-unit per-channel input scales are folded into `suh`, the exporter writes exact IEEE binary16 `suh` and sets `FLAG_SUH_IS_FP16` (bit 10, `0x0400`) while keeping legacy `FLAG_USED_FP16_SQ` (bit 0) clear.

---

## 3. `1/8 bpw` Bresenham Lagrangian MCKP Rate Allocation

Rather than forcing every projection onto coarse integer bit-widths (`2.0`, `3.0`, `4.0`), KroQ allocates per-layer rates on the **`1/8 bpw` (`0.125 bpw`) Bresenham grid** (`n16 ∈ {24, 26, 28, ..., 96}`):

- Implemented in [`allocate_mckp_1_8_rates()`](../python/kroq/quant.py) and [`solve_kf_lagrangian_mckp_v1()`](../python/kroq/quant.py).
- Periodicity-8 `mask16(p)` bit conservation across all 57 standard rates (`1.5000..5.0000 bpw`) is machine-checked in [`proofs/FracRateAndNVMe.lean`](../proofs/FracRateAndNVMe.lean).
- **MoE routing allocation:** for sparse MoE models, allocate bits across experts by router selection frequency rather than cross-expert mean/delta coding, and enforce `FLAG_MOE_4K_SLAB` with RAM-pinned metadata so every expert payload is `4096 B`-aligned for zero-pad `O_DIRECT` / `io_uring` streaming.

---

## 4. Zipf-MCKP Tied Vocabulary / `lm_head` Compression (`KRZ1`)

On compact models with large vocabularies (e.g., `LFM3-1.7B`, where a tied BF16 embedding occupies `524.3 MB`), keeping the embedding in BF16 dominates total checkpoint size.

- [`quantize_zipf_matrix()`](../python/kroq/quant.py) partitions vocabulary rows into frequency-ranked Zipf tiers (default 4 tiers: `n16 = (96, 80, 64, 48)` = `6.0 / 5.0 / 4.0 / 3.0 bpw` from most frequent to rarest tokens) and packs them into canonical `KRZ1` format with O(1) 64-row block prefix lookup (`row_tier_block_prefix`).
- The bytes saved from compressing the tied embedding can be reinvested into the transformer linear body. On `LFM3-1.7B`, `KroQ-v1 2.0 bpw + Zipf-MCKP` fits in `0.8308 GiB` total (smaller than plain `2.0 bpw` at `0.8333 GiB`) while lifting the linear body to `4.145 bpw` and matching BF16 on 4/4 downstream tasks (see [`benchmarks/BENCHMARKS.md`](../benchmarks/BENCHMARKS.md)).

---

## 5. `+0 B` Forward-KL Scale Healing

Post-quantization **Forward-KL scale healing** ([`heal_linear_stack_forward_kl()`](../python/kroq/healer.py)) optimizes lightweight scale factors to minimize exact teacher-to-student forward KL divergence:

$$\mathrm{KL}\!\left(P_{\text{teacher}} \,\|\, P_{\text{student}}\right)$$

- **Zero storage overhead (`+0 B`):** healed output-channel scales fold directly into existing FP16 `svh` / `g_scale` tensors (`heal_bytes_added == 0`), proved mathematically lossless in [`proofs/XeFITQ_Unified_Proof.lean`](../proofs/XeFITQ_Unified_Proof.lean).
- **Fail-closed finite-range guard:** any scale update exceeding FP16 finite range (`65504`) or underflowing normal range fails closed rather than silently clamping.
- **Measured impact on `LFM3-1.7B` (`sealed6` FP64 KL):** reduces macro KL from `171.44 → 155.90 mnat` (`-9.1%`) at `2.5 bpw` and from `353.33 → 295.19 mnat` (`-16.5%`) at `2.0 bpw` with `0 B` added to the checkpoint.

---

## 6. Large-`K` Memory Safety

For wide projections (`max(n_out, k_in) >= 12288`, such as 30B+ MLP `down_proj` layers), run OAS shrinkage and LDL/Cholesky factorizations in host CPU FP64 to avoid GPU VRAM spikes during calibration, and never overlap two 30B+ quantization jobs on a 64 GB RAM host.

---

## 7. v5.1/v5.2 Calibration, Planning & Healing Upgrades

The following parameterized CPU-verifiable modules extend the baseline pipeline while keeping the canonical `KRQ1`/`KRZ1` wire ABI unchanged:

1. **Leak-free 64K multi-domain calibration collector ([`python/kroq/calibration.py`](../python/kroq/calibration.py)):**
   - Packs balanced `128 x 512` (`65,536` tokens) multi-domain sequences (`V52_64K_DOMAIN_SEQ_COUNTS`) in deterministic round-robin order and enforces an automated `0/0` 8-gram overlap guard (`verify_zero_ngram_overlap`) plus train-split metadata validation (`validate_source_split_metadata`).
   - Streams FP64 `H_x` and `H_lmhead` accumulations into compact FP16 upper-triangle caches (`UpperTriHessianAccumulator`), applies diagonal-preserving OAS shrinkage (`DEFAULT_SIGMA_REG = 0.025` in `"adaptive"`/`"none"` modes, capped at `0.005` or `0.010` when `cond_diag > 1e5` in `"calibrated"` mode, with `DEFAULT_HDOWN_EB_PRIOR = 1536.0`), and filters dead channels (`d > 1e-12`) in `compute_hessian_cond_diag`.
2. **Elasticity-weighted multi-domain RD-calibrated MCKP planner ([`python/kroq/planner.py`](../python/kroq/planner.py)):**
   - `solve_elasticity_mckp_v52` takes any parameterized `ModelGeometry` and routing mass `[L, D, E]`, applies per-domain elasticity weights (`domain_elasticity_w`), enforces `down_proj` boost plus a hard `down_proj >= 2.50 bpw` floor (`min_down_n16 >= 40`), accounts for BF16 HC/shared spines, and supports `hybrid_fullattn_bf16` (lossless BF16 `.self_attn.` paired with INT8-g128 `.linear_attn.`).
3. **Closed-form `alpha_opt` variance scale and `KRZ1` Block-256 `H_lmhead`-LDLQ ([`python/kroq/quant_v5.py`](../python/kroq/quant_v5.py)):**
   - `compute_low_bpw_alpha_opt` computes a closed-form `H_x`-weighted blend of MMSE and variance-preserving scales clamped to `[0.99, 1.035]` (intended for `bpw <= 3.5`) and folds it directly into FP16 `svh` (`apply_alpha_opt_to_svh`, `+0 B`).
   - `quantize_zipf_lmhead_ldlq` quantizes `[V, K]` vocabulary heads into canonical `KRZ1` using Block-256 `H_lmhead`-LDLQ error feedback, Zipf-MCKP per-row tiering with hard-pinned anchor/EOS tokens (`build_zipf_mckp_row_n16s`), and `H_lmhead`-weighted FP16 `row_scale` polish (`0-ULP` verified).
4. **EOS-nullspace Forward-KL healing and relative WT2/val guard ([`python/kroq/healer.py`](../python/kroq/healer.py)):**
   - `project_grad_h_eos_invariant` applies an exact output-space QR projection that removes both `eos_cent` and `eos_rawlp` anchor drift without extra backward passes.
   - `separated_rms_dual_scale_step` separates dense and routed RMS normalization for dual `(svh, suh)` FP16 trust-region updates while tying `gate_proj.suh == up_proj.suh`.
   - `check_fkl_wt2_guard` enforces a relative WT2 regression cap of `max(1.5, 0.025 * pre_kl)` mnat and `eos_limit <= 0.145`.

