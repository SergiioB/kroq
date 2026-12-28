# KroQ v1.0 Calibration, Bit Allocation & Healing Guide

This guide documents the reference calibration, Fisher-MCKP rate allocation, and `+0 B` forward-KL healing pipeline used to produce the KroQ v1.0 (`KRQ1` / `KRZ1`) checkpoints reported in [`benchmarks/BENCHMARKS.md`](../benchmarks/BENCHMARKS.md).

**Core rule:** never calibrate, heal, or validate on the same tokens. The reference corpus is a frozen 6-domain split with exact zero 6-gram overlap between calibration, healing, and evaluation.

---

## 1. Pipeline At a Glance

| Stage | What It Does | Key Output / Guard |
|---:|---|---|
| 1 | Build or load the frozen 6-domain corpora (`calib` / `heal` / `eval`) | Exact zero 6-gram overlap across all splits |
| 2 | Collect activations and Hessians (`H_x`) per linear projection | Packed upper-triangular cache (`~49.9%` smaller than dense) |
| 3 | Collect true causal-LM backward Fisher `D_y` per output row | Fail-closed rejection of missing / collapsed / negative Fisher |
| 4 | Allocate per-layer rates with `1/8 bpw` KF-Lagrangian MCKP | Minimax predicted sum-KL, `G=4`-aligned rungs |
| 5 | Quantize with 2-sided rotation, Lever F, zero-SLM `0x3600` | Default Turbo trellis mode 5 (`beam_circ_k1024`) |
| 6 | Dual Forward-KL heal (`+0 B` folded into FP16 `svh`) | Monotonic held-out guard; pre/post KL & PPL recorded |
| 7 | Export `KRQ1` / `KRZ1` and verify disk reconstruction | Full `W_q` + 0-ULP tile check + passthrough SHA-256 |

---

## 2. Six-Domain Disjoint Corpora

The reference split (`sealed6`) uses six balanced domains:

| Domain | Source Profile |
|---|---|
| `wiki` | English encyclopedia prose |
| `code` | Python / Rust / multi-language source code |
| `math_stem` | Math and STEM problem text |
| `structured_json` | JSON / structured records |
| `multilingual` | Spanish / Chinese / Japanese / German text |
| `chat_instruct` | Instruction and tool-use style dialogue |

### 2.1 Token Budgets

| Split | Documents | Tokens per Document | Total Tokens | Purpose |
|---|---:|---:|---:|---|
| `calib` | 6 domains × 12 | 512 | `36,864` | Hessian eigen-spectrum and input-scale statistics |
| `heal` | 6 domains × 4 | 512 | `12,288` | Held-out forward-KL healing and monotonic guard |
| `eval` | 6 domains × 4 | 2,048 | `49,152` input / `49,104` scored (`pos >= 1`) | Independent `sealed6` KL / PPL / Top-1 evaluation |

- All three splits are verified on the final packed tensors to have **zero shared 6-grams** (`calib` vs `eval`, `heal` vs `eval`, `calib` vs `heal`).
- On hybrid or sparse-attention models, collect calibration context with `--calib-ctx 4096` so sliding / sparse attention windows are exercised beyond their local window.
- Cache raw tokens and teacher hidden states on disk keyed by SHA-256 of the token tensor. Restores are instant and deterministic.

### 2.2 CPU-Only Safety

Export and evaluation paths run CPU-only by default. Before any CPU mode or verification pass, set:

```bash
export KFC_USE_GPU=0 EXL3_USE_GPU=0 FITQ2_USE_GPU=0
export CUDA_VISIBLE_DEVICES="" ZE_AFFINITY_MASK="" ONEAPI_DEVICE_SELECTOR=opencl:cpu
```

Training/quantization recipes likewise skip GPU access during `--help`, `--dry-run-mckp`, and plain CPU runs.

---

## 3. Hessian Collection & 2-Sided Kronecker-Fisher

### 3.1 Forward Hessian `H_x`

For each linear projection `y = W x`, accumulate the empirical second-moment matrix `H_x = E[x x^T]` over the calibration corpus. Cache the **upper triangle** (`triu`) — identical math at roughly half the storage (`~49.9%` reduction; measured relative error of the cache roundtrip `max_H_rel_err ≈ 4.17e-7`).

- Adaptive OAS shrinkage stabilizes small-sample covariance estimates before decomposition.
- Use `H_128` / `H_16` orthonormal rotation: `H_d^T = H_d`, `H_d² = I_d`. Rotating the input basis flattens outliers before trellis coding.
- Two-sided rotation applies output-space `H_128_out` where beneficial (`USE_H128_OUT`) plus per-row `svh` polishing.

### 3.2 True Causal-LM Backward Fisher `D_y`

Rate allocation needs per-output-channel sensitivity, not just activation variance. The reference pipeline computes the **true causal-LM cross-entropy backward Fisher**:

```text
D_y[l, j] = E[(∂L/∂y_j)²]
```

where `y_j` is the pre-backward output of projection `j` in layer `l`.

**Fail-closed checks** (must pass before MCKP is allowed to use `D_y`):

1. `dy_is_backward` flag must be true; otherwise reject and fall back to uniform allocation.
2. No `NaN` or infinite entries.
3. No negative entries.
4. Not collapsed (e.g. all zeros or a single constant repeated across rows).

To preserve the measured `46×` sensitivity gap across projection roles, normalize each projection's Fisher to unit mean, then multiply by the cross-role domain-mean scale `Dy_dom_mean`:

```text
D_y_used[l] = (D_y[l] / mean(D_y[l])) * Dy_dom_mean[role(l)]
```

Without the cross-role mean, per-layer normalization erases the relative importance of attention versus MLP projections.

### 3.3 Large-`K` CPU FP64 OAS / LDL Guard

Wide projections (for example `Muse-30B` `mlp.down_proj` with `K = 19,968`, or fused Qwen4 GDN `qkvz`) allocate oversized GPU buffers during Cholesky / LDL factorization. Set:

```bash
export KROQ_CPU_FP64_LDL_MIN_K=12288
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

When `max(n_out, k_in) >= 12288`, move `H_x` to host CPU FP64 for OAS shrinkage and LDL/Cholesky solve, then move the resulting transform back. This uses `0 B` of GPU VRAM for the factorization and matches GPU FP64 to `~3.7e-9` relative while keeping peak GPU memory flat on 24 GB class devices.

---

## 4. `1/8 bpw` Bresenham MCKP Rate Allocation

### 4.1 Grid

Allocate rates on the **37-rung `1/8 bpw` grid** from `1.500` to `6.000 bpw` (`n16` even, `24..96`; group alignment `G = 4`):

- Default target range for linear layers: `1.5 .. 6.0 bpw`, fractional step `0.125`.
- Period-8 `mask16(p)` matches legacy `wire_ver = 4.0` bit-for-bit at `p ∈ {0, 8}`.
- Every rung maps losslessly into the 1-byte wire descriptor unless extended (`n16 ∈ [88..96]` uses the `0xFF` sentinel).

### 4.2 KF-Trace Lagrangian Sum-KL MCKP

The reference solver (`solve_kf_lagrangian_mckp_v1`) minimizes predicted total KL under a target average bitrate:

```text
S_l = 0.5 * (||W_l||_F² / (N_l * K_l)) * Tr(D_y[l]) * Tr(H_x[l])
```

Plain language: `S_l` is a scalar weight combining how large the projection's weights are with how sensitive its inputs and outputs are; layers with larger `S_l` receive higher-rate rungs. The predicted KL contribution of a rung scales as `S_l * 2^(-rate_l)`.

- Marginal gain is divided by `delta_bits` (the exact rung bit cost, e.g. `0.125 bpw`), fixing the classic greedy bug that ignored fractional delta cost.
- Safe minimum rate floor: `min_bpw = max(1.75, target_bpw - 0.5)` so sensitive projections never collapse to extreme low rates.
- A binary-search Lagrangian multiplier finds a feasible allocation, followed by a greedy polish pass across `1/8 bpw` rungs.
- When backward Fisher is absent or fails validation, fall back cleanly to uniform allocation at the target rung.
- Measured synthetic reference check from the standalone codec test suite: `predicted_kl_ratio_vs_uniform = 0.85902` (`< 0.87`) with the floor preserving `>= 1.75 bpw` on weak projections.

### 4.3 MoE Allocation

- **Routed experts:** use router-frequency-weighted DP/MCKP allocation across experts. Do **not** use cross-expert shared mean or low-rank delta coding — measured pairwise expert cosine similarity is `≤ 0.0029` (noise).
- **Per-layer slab invariant:** on architectures whose runtime expects a single expert slab per layer (for example Qwen4-35B-A3B under `--tp 2` / `--ep 2` / 4 KiB NVMe slabs), assign one shared `1/8 bpw` rung to all routed experts in that layer, while dense GDN/QSA and shared-expert projections keep individual rungs.
- **4 KiB alignment:** verify `raw_payload % 4096 == 0` for every expert rung (`FLAG_MOE_4K_SLAB`, bit 5). Standard Qwen4 (`12,288` tiles/expert), NemoChonk (`24,576`), and GLM-5.3 (`98,304`) shapes satisfy this with `0 B` pad waste on even `n16`.

---

## 5. Quantization Knobs (`1/8 bpw` + Lever F + Zero-SLM)

| Knob | Reference Setting | Effect |
|---|---|---|
| Trellis solver | `mode=5` (`beam_circ_k1024`) | `6×–11×` faster than brute-force `mode=3` and `+0.08..+0.14 dB` higher SQNR, same `0-ULP` wire |
| Fast mode | `mode=6` (`beam_circ_k512`) | `10×–20×` faster, `-0.00..-0.07 dB`; verified on Intel Arc Pro B70 OpenCL (`16,951 / 10,812 / 4,702` tiles/s at `2.0 / 3.0 / 4.0 bpw`, `0` spills, `0-ULP`) |
| Startup self-test | `mode=-1` (`fp32_exact`) | 2-second parity check only; re-lock `mode=5` before quantizing |
| State bits | `B=16` default; `B=18` optional at `K ≥ 3.0` | `65,536` vs `262,144` trellis states |
| `--zeroslm-3600` | On | `0x3600` folded-bias `FP16 → INT8` transcode; `+2.325 dB` strip SQNR, `0 B` SLM |
| `--a8-bias-fp32` | On (`0x4B400000`) | Exact RNE `A8` activation / `k8v4` KV quantization; never `0x4B000000` |
| `--lever-f auto` | On when `bpw ≥ 3.5` | Rademacher input sign refinement; `+0 B` decode overhead |
| `suh` mode | `use_fp16_sq=False`, `suh_mode="fp16_inscale"` | Exact FP16 `(su_full / g_scale).fp16()` with `FLAG_SUH_IS_FP16` bit 10; never double-scale or binarize |

**Banned in production sweeps:** brute-force `mode=3` (`exact W=16` DP Turbo) burns multi-hour compute per tier on cloud GPUs and yields *lower* SQNR than `mode=5`. Reserve `mode=3` only for explicit debugging with `--allow-slow-mode3`.

---

## 6. Dual Forward-KL Healing (`+0 B`)

KroQ healing runs two complementary passes and folds every update into existing exported scales (FP16 `svh`, `g_scale`, `suh`, or norms) so the checkpoint gains **zero bytes**:

### 6.1 Pass 1 — Micro-Batched Per-Layer Post-Heal

For each decoder layer, optimize a small per-row / per-input scale correction to minimize output MSE against the BF16 teacher:

- Reference defaults: micro-batch `mb = 2`, `8` AdamW steps per layer, `--heal-lr-scale 1e-3`.
- Learning rate is guarded by `guard_heal_lr_scale`; pass `--allow-unsafe-heal-lr` only when debugging.
- Fold converged row scales into `svh` and re-check the folded result against FP16 finite-range and normal-range limits.
- Every checkpoint layer is written atomically (`tmp -> os.replace`).

### 6.2 Pass 2 — Streaming Reverse-Mode End-to-End Forward-KL Heal

A short end-to-end pass optimizes scale parameters directly against full-model forward KL on the dedicated `heal` split while streaming layers in reverse:

- Reference defaults: `--fkl-samples 8`, `--fkl-steps 3`, `--fkl-lr 4e-3` (plus per-layer settings above).
- **Teacher cache before overwrite:** the unmodified BF16 teacher logits are cached from original weights *before* quantized weights are loaded/evaluated. This prevents the self-teacher bug where the quantized model was used as its own reference.
- **Fail-closed self-teacher guard:** if the pre-heal validation score (`KL` / NLL proxy) is `<= 1e-4`, abort instead of accepting a zero-gradient self-distillation loop.
- **BF16 teacher rounding:** teacher logits are rounded to BF16 before computing the reference distribution so healing targets the actual inference reference precision.
- **Monotonic held-out guard:** accept the update only if held-out forward KL strictly improves; otherwise roll back. Record `healed`, `heal_bytes_added: 0`, and pre/post KL, PPL, and Top-1 into `kroq_quant_config.json`.

### 6.3 Measured Healing Effect (`LFM3-1.7B`, sealed6)

Numbers below are from [`benchmarks/receipts/lfm3_sealed6_pareto.json`](../benchmarks/receipts/lfm3_sealed6_pareto.json):

| Tier | Pre-heal macro KL (mnat) | Post-heal macro KL (mnat) | Delta | Stored bytes added |
|---|---:|---:|---:|---:|
| `4.0 bpw` | `21.0410` | `21.0410` | `0.0%` (already optimal at 4.0) | `0 B` |
| `3.0 bpw` | `82.6775` | `82.0261` | `-0.79%` | `0 B` |
| `2.5 bpw` | `171.4375` | `155.9037` | `-9.06%` | `0 B` |
| `2.0 bpw` | `353.3305` | `295.1854` | `-16.46%` | `0 B` |
| `2.0 bpw + Zipf-MCKP` | `20.6798` (receipt records same pre/post field) | `20.6798` | final laid-out result | `0 B` |

> `2.0 bpw + Zipf-MCKP` is an iso-total-bytes re-allocation: total checkpoint bytes are `892,022,522 B` (`0.8308 GiB`), while **linear transformer** `eff_bpw` is `4.14509` because the tied `524.3 MB` embedding is compressed by `KRZ1`. Never label it as a `2.0 bpw` linear checkpoint.

---

## 7. Zipf-MCKP Tied Vocabulary (`KRZ1`)

Modern vocabularies (`128K–256K` tokens) can dominate a compressed checkpoint if kept in BF16. `Zipf-MCKP` packs vocabulary / `lm_head` rows into frequency tiers (hot tokens high rate, rare tail low rate):

- Header: `KRZ1` (`0x315A524B`), `wire_ver = 1`, `block_size = 64` rows for the `row_tier_block_prefix` lookup table.
- Tables: `tier_bpw_n16`, `tier_offsets` (row cumulative offsets), `nibble4` `row_tier` (when `num_tiers ≤ 16`), `row_tier_block_prefix`, `row_scale` (FP16 per row), optional `row_offset`, bit-1 `suh`, and per-tier `uint16` payloads.
- CLI controls: `--zipf-lmhead-bpw 4.0|4.5|5.0` (or `--zipf-embed`) and `--iso-total-bytes-anchor <bpw>` to reinvest saved bytes into higher linear `1/8 bpw` rungs at equal total bytes.
- Optional `--zipf-asymmetric-offset` adds per-row FP16 offsets for skewed row means.

**Honesty rule:** always report **both** total file bytes and linear transformer-body `eff_bpw`. The reference `LFM3-1.7B` Zipf checkpoint is `892,022,522 B` total (`0.8308 GiB`) with `4.14509` linear `eff_bpw` and `4.128` whole-file `eff_bpw` — matching the `~0.83 GiB` size class while achieving `20.6798 mnat` sealed6 KL.

---

## 8. Pre-Export Checklist

1. Confirmed `0` 6-gram overlap between calibration, healing, and evaluation corpora.
2. Backward Fisher produced finite, positive, non-collapsed `D_y`; `Dy_dom_mean` multiplied before MCKP.
3. `KROQ_CPU_FP64_LDL_MIN_K=12288` set for `30B+` / wide projections.
4. `KROQ_RUN_TRELLIS_MODE=5` locked; `mode=-1` used only for startup self-test.
5. `suh` exported as exact FP16 with `FLAG_SUH_IS_FP16` bit 10; `use_fp16_sq=False`.
6. Healing recorded `healed: true`, `heal_bytes_added: 0`, and pre/post held-out metrics.
7. Fixes applied in the reference pipeline: canonical `self_attn.gate_proj` naming (never `g_proj` duplicates), teacher cache restored before heal, no double scaling of `suh`.
8. Export headers canonical `KRQ1` / `KRZ1`; no legacy `XEV4` / `XEZ4` unless explicitly requested.
9. 0-ULP disk reconstruction + passthrough SHA-256 verification pass before any publication step.
