# Formal Verification (`Lean 4.37.1`, Core-Only)

All core mathematical, numerical, bit-packing, and memory-layout invariants of **KroQ**
are formally machine-checked in **Lean 4.37.1** using **zero external libraries**
(no Mathlib, no Batteries, no Std — only Lean's built-in `Init` kernel).

## Verification Guarantees

| Metric | Value |
|---|---|
| Lean toolchain | `leanprover/lean4:v4.37.1` |
| External packages | `0` (`Init` core only) |
| Proof modules | `5` |
| **Total theorems** | **`334`** (`290` public + `44` private) |
| `sorry` / `admit` | **`0`** |
| `native_decide` | **`0`** (all finite checks use kernel `decide`, zero compiler trust) |
| Custom axioms | **`0`** (only standard `propext`, `Classical.choice`, `Quot.sound`) |


> **Module naming note:** `XeFITQ_Unified_Proof.lean` and `XeTrellisV4ZeroClamp.lean` retain their original pre-release research module names so existing Lean 4 imports and `lakefile.toml` targets remain stable.

## Plain-English Summary of Each Proof Module

### 1. `XeFITQ_Unified_Proof.lean` — **209 theorems** (`203` public, `6` private)
Proves the foundational quantization math over exact rationals (`ℚ`):
- **2-sided Kronecker-Fisher & Schur complement PSD bounds:** Guarantees the Hessian/Fisher conditioning matrices remain positive semi-definite under shrinkage and block-diagonalization.
- **Per-row `s_row` optimal scaling & `+0 B` fold invariance:** Proves closed-form output-matching scaling strictly reduces or preserves quadratic distortion and folds losslessly into existing scale factors.
- **MCKP & minimax rate allocation:** Proves optimality and budget conservation of discrete bit-rate allocation across heterogeneous layers and domains.
- **Sparse & outlier handling:** Proves exact reconstruction bounds and refutes naive approximations where they fail.

### 2. `LoRAFusion.lean` — **42 theorems** (`30` public, `12` private)
Proves exact linear algebra for **Sylvester Hadamard transforms (`H_16`, `H_128`)** and **rotated-space LoRA fusion**:
- **Symmetry & involution:** `H_{2^k}^T = H_{2^k}` and `H_{2^k} · H_{2^k} = 2^k · I` for all `k` (instantiated for `H_16` with exact rational scale `1/4`, and `H_128` with `s² = 1/128`).
- **Energy preservation (Parseval):** Inner products and L2 norms are preserved identically under Hadamard rotation.
- **LoRA double-fusion exactness:** Rotating activation `x` *once* (`x_rot = H · S_u⁻¹ · x`) serves both the KroQ-quantized base weights and pre-rotated LoRA adapters `(A_rot, B_rot)` with **zero mathematical error**:
  `S_v⁻¹ · H · (W_rot · x_rot + B_rot · (A_rot · x_rot)) = (W + α · B · A) · x`.

### 3. `XeTrellisV4ZeroClamp.lean` — **37 theorems** (`19` public, `18` private)
Exhaustively verifies the **zero-SLM `0x3600` folded-bias FP16 → INT8** transcoding path across **all `1,021` possible `bsum` inputs (`0..1020`)**:
- **Zero-clamp safety (`bias_3600_range_bounds_all_1021`):** Every output lies strictly inside `[0x3581, 0x367F]` (binade `[0.25, 0.5)`, `ULP = 2^-12`), never crossing a binade boundary and never needing min/max clamping.
- **Exact two's-complement extraction (`bias_3600_exact_int8_all_1021`):** The low 8 bits ARE exact signed `int8 ∈ [-127, +127]`.
- **FTZ safety (`bias_3600_ftz_exact_all_1021`):** `0 / 1,021` mismatches under flush-to-zero hardware modes.
- **Bounded rounding error (`bias_3600_max_err_le_1_lsb_all_1021`):** Within `≤ 1 LSB` of ideal `round_rne(y · 127 / 4.0546875)` across all 1,021 values, universally for any state width `B` (`B=16`, `B=18`, ...).

### 4. `FP32MagicBias.lean` — **25 theorems** (`17` public, `8` private)
Proves exact **FP32 `0x4B400000` (`12582912.0f = 1.5 × 2^23`)** magic-bias rounding for `A8` activation quantization and `k8v4` KV-cache packing:
- **Zero binade crossing & exact two's complement** for all `256` signed `int8` values (`[-128, +127]`) and `16` signed `int4` values (`[-8, +7]`).
- **RNE tie-breaking parity invariance:** Because `12582912` is even, `round_rne(x + 12582912) = round_rne(x) + 12582912`.
- **Formal refutation of `0x4B000000` (`1.0 × 2^23`):** `fp32_magic_bias_1p0_fails_neg` proves `0x4B000000` breaks at `q = -1` due to exponent drop from `150` to `149`.

### 5. `FracRateAndNVMe.lean` — **21 theorems** (`21` public, `0` private)
Proves **Bresenham `1/8` & `1/16` bpw bit-packing conservation**, **1-byte wire descriptor bijection**, and **`4 KiB` NVMe MoE slab alignment**:
- **Canonical `1/8 bpw` masks:** `mask16` equals `{0x0000, 0x8080, 0x8888, 0xA4A4, 0xAAAA, 0xDADA, 0xEEEE, 0xFEFE}` with periodicity-8 symmetry.
- **Exact tile conservation across all `57` rates (`1.5000..5.0000 bpw`):** Strictly disjoint, contiguous bit slices summing to exactly `16 * n` bits (`n` `uint16` words) per 256-weight tile.
- **Lossless `+0 B` wire descriptor:** Bijection across all `4 × 64 = 256` `(codebook_id, n16)` pairs.
- **`4 KiB` NVMe `O_DIRECT` alignment:** For `98,304`-tile MoE experts (e.g. `GLM-5.3`), `raw_payload(n) = 48 × 4096 × n` has `0 B` pad waste across all `57` fractional rates when metadata is separated from the slab (whereas inline metadata wastes `3,988 B/expert`).

## Reproducing Locally

```bash
cd proofs
lake build
```
