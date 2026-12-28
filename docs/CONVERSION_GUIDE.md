# KroQ v1.0 Conversion & Export Guide

This guide walks from a Hugging Face `.safetensors` checkpoint to a canonical **KroQ v1.0 (`KRQ1` / `KRZ1`)** checkpoint with verified `0-ULP` disk reconstruction. It covers dense models (`LFM3-1.7B`, `Muse-Glimmer-1.5-30B`), the hybrid MoE `Qwen4-35B-A3B`, and the generic streaming adapter.

---

## 1. Environment & Runtime Layout

Run these commands from the repository root (`/path/to/kroq`):

```bash
# CPU-only prep/inspection (always safe):
export KFC_USE_GPU=0 EXL3_USE_GPU=0 FITQ2_USE_GPU=0
export CUDA_VISIBLE_DEVICES="" ZE_AFFINITY_MASK="" ONEAPI_DEVICE_SELECTOR=opencl:cpu

# Required for GPU quantization jobs (default Turbo mode):
export KROQ_TRELLIS_MODE=auto
export KROQ_RUN_TRELLIS_MODE=5
export KROQ_CPU_FP64_LDL_MIN_K=12288
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Path wiring (all overridable by CLI/env; no machine-specific paths are baked in):
export KROQ_SWARM_ROOT=/path/to/kroq-pipeline-modules   # companion runner/exporter/healer modules
export KROQ_CSRC_DIR="$(pwd)/quantizer/csrc"            # normative C11 codec + verifiers
export XE_SERVE_SRC_DIR=/path/to/xe-serve/src           # headers for optional ABI verifier
```

> **Packaging note:** `quantizer/csrc/` is fully self-contained (C11 reference, conformance tests, CUDA trellis encoder, C++20 verifier). The family recipes in `quantizer/recipes/` (`lfm3_quantize.py`, `muse30b_quantize.py`, `qwen4_35b_quantize_healed.py`, `moe_kroq_quantize.py`, `kroq_hub_adapter.py`, `kroq_generic_cli.py`) share the companion pipeline modules (runner, calibration Hessian cache, Turbo trellis host, exporter, healer) resolved from `KROQ_SWARM_ROOT` using the directory layout listed in [`quantizer/README.md`](../quantizer/README.md). The optional `kroq_verify_xeserve_abi.cpp` additionally needs the `xe-serve` headers via `XE_SERVE_SRC_DIR`.

Requirements: Python 3.10+, `numpy`, `torch`, `safetensors`, `transformers` (only for calibration tokenization and model loading), `gcc`/`g++` (C11/C++20), and CUDA `nvcc` for NVIDIA trellis acceleration (`sm_80` / `sm_89` / `sm_90`, with strict IEEE flags).

---

## 2. Trellis Solver Modes

Every mode produces the **same canonical `0-ULP` `KRQ1` wire format** (`+0 B` header change). Choose by speed vs SQNR tradeoff:

| Mode | Name | Relative Speed | SQNR vs exact `W=16` / FP32 | Recommended Use |
|---:|---|---|---|---|
| `-1` | `fp32_exact` | Baseline reference | Exact reference | 2-second startup parity self-test only; re-lock before quantizing |
| `3` | `dp_turbo_fp16` (exact `W=16` DP Turbo) | Slowest (`~5.5+ h/tier` on L4 class GPUs) | Reference baseline; lower SQNR than `mode=5` at equal target | **Banned in production sweeps**; require explicit `--allow-slow-mode3` |
| **`5`** | **`beam_circ_k1024`** | **`6×–11×` faster than mode 3** | **`+0.08 .. +0.14 dB` higher SQNR than exact `W=16`** | **Production default** for all dense/MoE tiers |
| `6` | `beam_circ_k512` | `10×–20×` faster than mode 3 | `-0.00 .. -0.07 dB` vs exact | Fast cloud/L4 sweep or Intel Arc Pro B70 OpenCL quantizer |
| `7` | `beam_circ_k256` | `17×–34×` faster than mode 3 | `-0.21 .. -0.30 dB` vs exact FP32 | Ultra-fast exploratory sweeps only; not publication default |

Measured Intel Arc Pro B70 OpenCL `beam_circ_k512` (`mode=6`) quantizer throughput: **`16,951` tiles/s at `2.0 bpw`**, **`10,812` tiles/s at `3.0 bpw`**, **`4,702` tiles/s at `4.0 bpw`**, with `0` register spills and `0-ULP` parity (`LFM3-1.7B` in `3.1–4.9` min on `2× B70`). Mode selection is controlled by `KROQ_TRELLIS_MODE` (`auto` resolves to `5`) and `--trellis-mode` / `KROQ_RUN_TRELLIS_MODE` where supported.

---

## 3. Dense Model Conversion

### 3.1 Generic Dense / Multimodal Adapter (`kroq_generic_cli.py`)

Use the generic CLI when your architecture is already covered by `kroq_hub_adapter.py` (Gemma-4, Qwen3, Llama, LFM3, Muse-30B):

```bash
# 1) Read-only metadata dry run (zero weight download, zero GPU):
python3 quantizer/recipes/kroq_generic_cli.py \
  --inspect-only \
  --model-dir /path/to/HF-model-dir \
  --inspect-bpws 4.0,3.5,3.0,2.5,2.0

# 2) Quantize + canonical KRQ1/KRZ1 export + on-disk 0-ULP verification:
python3 quantizer/recipes/kroq_generic_cli.py \
  --model-dir /path/to/HF-model-dir \
  --out-dir ./exports/MyModel-KroQ-3.0bpw \
  --bpw 3.0 --zipf-embed 5.0 \
  --device cuda:0 \
  --pre-heal --post-heal --verify-disk \
  --calib-samples 4 --calib-seq-len 32
```

Key flags: `--bpw` (`1/8 bpw` grid `1.5..6.0`), `--zipf-embed off|on|<bpw>`, `--mckp-mode minimax_lse|uniform`, `--wire-magic KRQ1` (canonical), `--max-shard-gb 4.5`, `--hub-repo` (private destination, dry-run with `--hub-dry-run`).

### 3.2 `LFM3-1.7B` (5-Tier Sweep + Zipf)

```bash
python3 quantizer/recipes/lfm3_quantize.py \
  --model-dir /path/to/LFM3-1.7B \
  --exports-root ./exports \
  --work-root ./work_lfm3 \
  --sealed6-path /path/to/lfm3_sealed6.pt \
  --max-wall-s 14400
```

The recipe produces the five reference tiers (final model-card results, `KRQ1` / `KRQ1+KRZ1`, with Dual Forward-KL heal):

| Tier | Wire Format | Measured disk size (`GiB`) | Measured linear `eff_bpw` | Measured total `eff_bpw` |
|---|---|---:|---:|---:|
| `4.0 bpw` | `KRQ1` | `1.1753` | `4.01987` | `5.84` |
| `3.0 bpw` | `KRQ1` | `1.0043` | `3.01815` | `4.99` |
| `2.5 bpw` | `KRQ1` | `0.9188` | `2.51729` | `4.565` |
| `2.0 bpw` | `KRQ1` | `0.8333` | `2.01643` | `4.14` |
| `2.0 bpw + Zipf-MCKP` | `KRQ1 + KRZ1` | `0.8308` (`892,022,522 B`) | `4.14509` | `4.13` |

The `2.0 bpw + Zipf-MCKP` row is iso-total-bytes with a `4.0 bpw` Zipf-compressed tied vocabulary, not a `2.0 bpw` linear body.

### 3.3 `Muse-Glimmer-1.5-30B` (52-Layer Dense, 4.0 / 3.0)

Muse is a 52-layer dense hybrid with centered RMSNorm `(1 + w)`, QK-norm scale `3.87`, sliding/global attention, sigmoid output gate (`self_attn.gate_proj`), untied `lm_head`, final logit softcapping `20.0`, and an exact BF16 vision tower.

```bash
python3 quantizer/recipes/muse30b_quantize.py \
  --model-dir /path/to/Muse-Glimmer-1.5-30B \
  --exports-root ./exports \
  --work-root ./work_muse30b \
  --calib-samples 16 --calib-seq-len 512 \
  --eval-samples 16 --eval-seq-len 512 \
  --bpws 4.0,3.0
```

- 416 decoder linears (`q/k/v/gate/o/mlp.gate/mlp.up/mlp.down × 52`) quantize to `KRQ1`; vision tower, embeddings, `lm_head`, and all norms stay exact BF16 (SHA-256 verified on passthrough).
- Geometry-based disk estimate with exact BF16 embeddings/vision: `~20.32 GiB` at `4.0 bpw` and `~17.40 GiB` at `3.0 bpw`. Measured published values for the current `Muse-30B` KroQ run are **`TBD — H200 run in progress`**; do not quote unmeasured quality or speed numbers.
- Wide `mlp.down_proj` (`K = 19,968`) triggers the CPU FP64 LDL guard automatically (`KROQ_CPU_FP64_LDL_MIN_K=12288`).

### 3.4 `Qwen4-35B-A3B` (Hybrid MoE Dense GDN/QSA + Routed Experts)

```bash
python3 quantizer/recipes/qwen4_35b_quantize_healed.py \
  --model-dir /path/to/Qwen4-35B-A3B \
  --exports-root ./exports_qwen4_35b \
  --work-root ./work_qwen4_35b \
  --seed-dir ./sealed6_seed_qwen4_35b \
  --bpws 4.0,3.5,3.0 \
  --trellis-mode 5 \
  --dry-run-mckp
```

Remove `--dry-run-mckp` for the full run. The recipe:

1. Allocates individual `1/8 bpw` rungs for dense GDN (`in_proj_qkv`, `in_proj_z`, `out_proj`), QSA (`q/k/v/o_proj`), and shared-expert projections.
2. Assigns **one optimal rung per layer** to routed experts `mlp.experts.{0..255}.{gate,up,down}_proj` to preserve `xe-serve` MoE slab compatibility across `--tp 2`, `--ep 2`, and 4 KiB NVMe slabs.
3. Runs Dual Forward-KL heal (Pass 1 micro-batched per-layer `mb=2`, 8 steps, `1e-3`; Pass 2 streaming reverse-mode `3` steps, `4e-3`) with the `+0 B` FP16 `svh` fold and monotonic held-out guard.
4. Computes exact `Text Weights (GB, excl. embed)` and total disk bytes directly from exported safetensors headers.
5. Exports canonical `KRQ1` with `FLAG_SUH_IS_FP16` bit 10 and verifies disk reconstruction + C++20 ABI hook.

Target no-embed weight classes: `4.0 bpw ~17.2–17.5 GB`, `3.5 bpw ~15.2–15.8 GB`, `3.0 bpw ~13.3 GB`. Current local **unhealed, data-free uniform** reference checkpoints measure `20.8974 GiB` (`4.0 bpw`) and `16.9838 GiB` (`3.0 bpw`) disk size with exact BF16 embeddings/sidecar layout.

### 3.5 Generic MoE Streaming Recipe (`moe_kroq_quantize.py`)

Supports `--family qwen4_moe` (`Qwen/Qwen4-35B-A3B`) and `--family nemochonk` (`NemoChonk-Nano-95B-A7B-Preview`) with on-the-fly BF16 / FP16 / FP32 / MXFP4 E2M1 + UE8M0 / FP8 E4M3FN + UE8M0 dequantization:

```bash
# CPU self-test (no GPU):
python3 quantizer/recipes/moe_kroq_quantize.py --self-test --device cpu

# Streaming run from a local checkpoint directory:
python3 quantizer/recipes/moe_kroq_quantize.py \
  --family qwen4_moe \
  --local-model-dir /path/to/Qwen4-35B-A3B \
  --out-root ./exports_moe \
  --bpws 4.0,3.5,3.0 --device cuda:0 --threads 8
```

MoE invariants enforced fail-closed: `FLAG_MOE_4K_SLAB` on routed experts with `raw_payload % 4096 == 0`, `FLAG_SUH_IS_FP16` bit 10 with `USED_FP16_SQ` bit 0 clear, canonical `KRQ1` suffixes, and on-storage reconstruction verification of every header and tile.

---

## 4. Native Verification (0-ULP)

### 4.1 Build & Run the C11 Reference Conformance Suite

```bash
mkdir -p build
gcc -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined \
    -Iquantizer/csrc quantizer/csrc/kroq_ref.c quantizer/csrc/test_kroq_ref.c \
    -lm -o build/test_kroq_ref
./build/test_kroq_ref
```

Expected output: `KroQ C11 reference conformance tests: ALL PASSED (0 failures)` covering binary16 RNE, `0x3600` all `1,021` bsums, golden SHA-256 LUTs (`B=16` and `B=18`), all 57 Bresenham rates, canonical/compat headers, `4VEX` rejection, `FLAG_SUH_IS_FP16` bit 10, `H_128` FWHT, `0x4B400000` `A8`, and all 21 `1/8 bpw` rungs `[1.5..4.0]` across `h_mode ∈ {0,1,2}`.

### 4.2 Build & Run the Self-Contained C++20 Verifier

```bash
gcc -std=c11 -O2 -c quantizer/csrc/kroq_ref.c -Iquantizer/csrc -o build/kroq_ref.o
g++ -std=c++20 -O2 quantizer/csrc/kroq_verify_cpp20.cpp build/kroq_ref.o \
    -lm -o build/kroq_verify_cpp20

# Verifies header, stream size, 0-ULP tile-0 unpack vs ref_tile0.f32, and bit-exact unpack->repack:
./build/kroq_verify_cpp20 linear /path/to/linear_dump_dir
./build/kroq_verify_cpp20 zipf   /path/to/zipf_dump_dir
```

Dump-directory ABI:

- `linear`: `header.u32`, `stream.u16`, `ref_tile0.f32`
- `zipf`: `header.u32`, `tier_bpw_n16.u16`, `tier_offsets.u32`, `row_tier.u8`, `row_tier_block_prefix.u32`, `row_scale.u16`, `suh_bit1.u8`, `tier_<t>.u16` (plus optional `row_offset.u16`)

Expected lines: `LINEAR_OK ... bit_exact_roundtrip=1 max_abs_err=...` and `ZIPF_OK ... tile0_0ulp_roundtrip=1`.

### 4.3 Optional `xe-serve` C++20 ABI Verifier

`quantizer/csrc/kroq_verify_xeserve_abi.cpp` cross-checks an exported dump against `xe-serve`'s `xefitq_v4_format.hpp` / `xefitq_v4_zipf_lmhead.hpp` parser and unpack routines plus the C11 codec:

```bash
g++ -std=c++20 -O2 -DXE_SAFETENSORS_CPU_ONLY=1 \
    -I/path/to/xe-serve/src -Iquantizer/csrc \
    quantizer/csrc/kroq_verify_xeserve_abi.cpp build/kroq_ref.o \
    -lm -o build/kroq_verify_xeserve_abi
./build/kroq_verify_xeserve_abi linear /path/to/linear_dump_dir
./build/kroq_verify_xeserve_abi zipf   /path/to/zipf_dump_dir
```

### 4.4 CUDA Trellis Encoder

`quantizer/csrc/kroq_trellis_cuda.cu` is a self-contained CUDA C++17 encoder validated for `sm_80`, `sm_89`, and `sm_90` with strict IEEE flags:

```bash
nvcc -O3 -std=c++17 -arch=sm_89 --ptxas-options=-v --shared \
     -Xcompiler -fPIC,-fopenmp quantizer/csrc/kroq_trellis_cuda.cu \
     -o build/libkroq_trellis_cuda.so
```

The recipe harness compiles it automatically for the detected architecture, checks `0 B` spill, and runs a `0-ULP` parity self-test plus a `±1e5` outlier stress test before quantizing.

---

## 5. Post-Export Disk Reconstruction & Verification Order

Every export MUST pass these gates **from storage**, not from in-memory tensors:

1. **Header/size check:** every `.kroq_v1.header` parses as canonical `KRQ1` `wire_ver=1`; every `.kroq_v1_zipf.header` parses as canonical `KRZ1` `wire_ver=1`; stream word counts equal `n_tiles × words_per_tile`.
2. **Tile 0-ULP check:** `kroq_unpack_tile_n16` matches the reference tile; repacked words are bit-identical to the stream (`quantizer/csrc/kroq_verify_cpp20.cpp`).
3. **Full `W_q` disk reconstruction:** re-open the written `.safetensors` shards, dequantize every linear layer, and match the quantized tensor (`0-ULP` / `< 1e-4` relative where FP16 rounding applies); verify exact FP16 `suh` shape `float16[k_pad]` when `FLAG_SUH_IS_FP16` (bit 10) is set.
4. **Passthrough SHA-256:** all BF16/FP32 passthrough tensors (norms, embeddings, vision, `lm_head` when not Zipf-quantized) match the source checkpoint byte-for-byte.
5. **Config record:** `kroq_quant_config.json` records `healed: true`, `heal_bytes_added: 0`, exact `total_model_bytes`, `text_weights_no_embed_gb`, `trellis_mode`, `frac_ds_sched`, and pre/post-heal metrics.

---

## 6. Hugging Face Publishing Checklist

Only after all verification gates pass:

1. **Healed-only gate:** `kroq_quant_config.json` has `healed: true` and `heal_bytes_added: 0`; never upload unhealed or data-free uniform checkpoints as publication checkpoints.
2. **Whole-sequence parity** (where a runtime is available): run deterministic generation with `max_tokens >= 512..1024` to EOS comparing default/graph/eager paths (`ndiff = 0`). Short 64-token stubs are not acceptable parity evidence.
3. **Real downstream trend:** run paired `MMLU 1,000` / `ARC-Challenge 500` / `GSM8K 300` / `HumanEval 164` against the same-family reference and include Wilson 95% CI, paired exact McNemar `p`, and token efficiency (`eval/run_downstream_bench.py`). KLD alone is never sufficient.
4. **Cross-mode parity probe:** run the 40-item INT8-vs-FP16 prefill and `C=1` vs `C=16` logprob probe on the exact checkpoint before blaming quantization for a task gap (see [`docs/EVALUATION_METHODOLOGY.md`](EVALUATION_METHODOLOGY.md)).
5. **Shard & manifest:** emit `<= 4.5 GB` `.safetensors` shards, `model.safetensors.index.json`, `SHA256SUMS`, `README.md` model card populated only from verified receipts.
6. **Privacy & secret scan:** scan the output directory for personal paths, private endpoints, credentials, and tokens; require `0` findings. Never embed API tokens in scripts, logs, or model cards.
7. **Upload hygiene:** use a **private** repository first, single-stream throttled upload for large files, exclude scratch logs, temporary files, and local backups; verify the remote repository with the `xe-serve` model-hub compatibility checker (`tools/` in the `xe-serve` repository) before announcing.
8. **Public model card sections:** all-quants Pareto table (`Text Weights (GB, excl. embed)` and total bytes/GiB), hardware fit table (Arc B580 12 GB, Pro B60 24 GB, 1× Pro B70 32 GB, 2× Pro B70 64 GB), `xe-serve` commands, and verification receipts. Public reference handle: [`SergiioB`](https://huggingface.co/SergiioB).

---

## 7. Memory & Disk Safety Checklist

- **Single heavy job per host:** on 60–64 GB RAM hosts, never overlap two 30B+ quantization/healing processes (`36–48 GiB` peak RSS causes swap thrashing). Run one serially; require `>= 16 GiB` free RAM before launch.
- **Resume checkpoints:** layer checkpoints written atomically (`tmp -> os.replace`); reruns resume from completed layers.
- **Disk headroom:** keep `>= 40 GiB` free on the output volume for a 30B-class model; clean temporary unpack directories after verified export.
- **Dual GPU (when RAM >= 128 GB):** use LPT-balanced projection scheduling with exclusive per-device locks; never share a GPU between two heavy quant jobs.
- **Peak VRAM guard:** set `KROQ_CPU_FP64_LDL_MIN_K=12288`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and drop in-memory reference recon buffers on large models (`hash_ref_recons=True`).
