# KroQ v1.0 Conversion, Build & Verification Guide

This guide covers installing the standalone `kroq` package, quantizing `.safetensors` checkpoints into canonical **KroQ v1.0 (`KRQ1` / `KRZ1`)**, building the C11/C++20/CUDA/Xe2 components, and running the full offline `0-ULP` verification suite.

---

## 1. Installation (Zero External Repo Dependencies)

From the repository root:

```bash
python3 -m pip install -e ".[dev]"
```

Optional PyTorch + safetensors extras (for full-model `.safetensors` checkpoint quantization):

```bash
python3 -m pip install -e ".[torch,dev]"
```

This installs three CLI entrypoints:
- `kroq-quant` — quantize a `.safetensors` file or Hugging Face model directory into `KRQ1` / `KRZ1` with automatic `0-ULP` disk verification.
- `kroq-inspect` — zero-shard header, rate, alignment, and legacy-compat (`XEV4` / `XEZ4`) inspector.
- `kroq-verify` — verify all 10 canonical SHA-256 golden test vectors (`csrc/golden_vectors.json`) and/or a disk `.safetensors` checkpoint.

---

## 2. Quick Smoke Test & Checkpoint Conversion

### 2.1 Synthetic End-to-End Smoke Test (CPU-only, < 5 seconds)

```bash
kroq-quant --synthetic-smoke --tier iso-zipf --output /tmp/kroq_smoke
kroq-inspect /tmp/kroq_smoke/model.safetensors --strict
kroq-verify --golden-file csrc/golden_vectors.json \
            --checkpoint /tmp/kroq_smoke/model.safetensors --strict
```

### 2.2 Dry-Run Bit-Rate Allocation Plan

Inspect the `1/8 bpw` MCKP allocation plan and projected sizes without writing weights:

```bash
kroq-quant --model /path/to/model-dir --tier 3.0 --dry-run --json
```

### 2.3 Quantizing a Local `.safetensors` Model Directory

```bash
# 3.0 bpw linear body + Zipf-MCKP tied vocab/lm_head + 0-ULP disk verification:
kroq-quant \
  --model /path/to/HF-model-dir \
  --output ./exports/MyModel-KroQ-3.0bpw \
  --tier 3.0 \
  --zipf-mckp

# Watch progress on stderr while converting:
kroq-quant --model /path/to/HF-model-dir --output ./exports/MyModel-KroQ-3.0bpw --tier 3.0 --progress

# Custom rate on the 1/8 bpw grid (e.g. 2.625 bpw) with FP16 input scales (FLAG_SUH_IS_FP16 bit 10):
kroq-quant \
  --model /path/to/HF-model-dir \
  --output ./exports/MyModel-KroQ-2.625bpw \
  --bpw 2.625 \
  --suh-mode fp16_inscale
```

Available `--tier` presets: `2.0`, `2.5`, `3.0`, `3.5`, `4.0`, `iso-zipf`, `moe-4k`. Run `kroq-quant --help` for all supported flags (`--state-bits {16,18}`, `--hadamard {16,128}`, `--no-lever-f`, `--no-post-heal`, `--no-fold-zero-bytes`, `--no-verify`, `--json`).

Add `--progress` to show a param-weighted progress bar on stderr while quantizing (one tick per linear layer / Zipf table, plus phase lines for rate allocation, writing, and 0-ULP verify). It is off by default, and stdout stays clean for `--json`:

---

## 3. Building & Running Native Codecs and GPU Kernels

### 3.1 One-Command Full Verification Suite (`8` Gates, CPU-only)

```bash
make verify
# equivalent to: bash scripts/verify_all.sh
```

This runs all 8 gates offline with zero GPU access:
1. C11 reference codec (`csrc/kroq_ref.c` + `csrc/test_kroq_ref.c`, `-Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined`, 10/10 golden SHA-256 vectors + `16×16` TC16 permutation & matvec parity).
2. C++20 standalone verifier (`csrc/kroq_verify_cpp20.cpp`, ASan/UBSan) + Python → C++20 `linear` and `zipf` `0-ULP` round-trip (`examples/verify_cpp20_roundtrip.py`) + `examples/quickstart.py`.
3. NVIDIA CUDA C++17 host emulator (`kernels/cuda/test_cuda_emu.cpp`, ASan/UBSan) verifying warp-shuffle, `prmt`, `dp4a`, `IMMA`, and `0x3600` bit-exactness.
4. `pytest tests/test_kroq.py` + `kroq-quant` / `kroq-inspect` / `kroq-verify` CLI smoke.
5. Downstream evaluation harness `--self-test` (`eval/run_downstream_bench.py`).
6. Intel Xe2 OpenCL kernels (`kernels/xe2/kroq_decode.cl` & `kroq_prefill.cl`) compiled & disassembled via `ocloc` for `bmg_g31` and `bmg_g21` (if `ocloc` is installed): **0 warnings, 0 B spill/private/scratch, 0 FP64 in SPIR-V & ISA**.
7. Lean 4 formal proofs (`proofs/`): static `0 sorry / 0 admit / 0 native_decide` across all **334 theorems** + full `lake build` (if `lake` is installed).
8. Privacy, secret, personal-path, SPDX header, local Markdown link, and clean-room Apache-2.0 hygiene scan.

### 3.2 Manual Native Builds

**C11 reference & C++20 standalone verifier:**

```bash
make csrc
./build/test_kroq_ref
PYTHONPATH=python python3 examples/verify_cpp20_roundtrip.py --verifier ./build/kroq_verify_cpp20
```

**Optional `xe-serve` C++20 ABI verifier** (when an external `xe-serve` source tree is available via `XE_SERVE_SRC_DIR`):

```bash
g++ -std=c++20 -O2 -DXE_SAFETENSORS_CPU_ONLY=1 \
    -I"$XE_SERVE_SRC_DIR" -Icsrc \
    csrc/kroq_verify_xeserve_abi.cpp build/kroq_ref.o \
    -lm -o build/kroq_verify_xeserve_abi
```

**NVIDIA CUDA Viterbi trellis encoder (`sm_80` / `sm_89` / `sm_90`, strict IEEE flags):**

```bash
nvcc -O3 -std=c++17 -arch=sm_89 --ptxas-options=-v --shared \
     -Xcompiler -fPIC,-fopenmp csrc/kroq_trellis_cuda.cu \
     -o build/libkroq_trellis_cuda.so
```

**NVIDIA CUDA decode/prefill kernels (`kernels/cuda/kroq_cuda.cu`):**

```bash
# Compile for target SM (sm_75, sm_80, sm_89, sm_90, sm_120) — never use --use_fast_math:
nvcc -O3 -std=c++17 -arch=sm_89 --ptxas-options=-v -c kernels/cuda/kroq_cuda.cu -o build/kroq_cuda.o
```

---

## 4. Post-Export Disk Verification & Publishing Checklist

Every release checkpoint MUST pass these checks **from storage** (never from in-memory tensors):

1. **Fail-closed header & stream sizes:** `kroq-inspect <checkpoint> --strict` confirms canonical `KRQ1` / `KRZ1` `wire_ver = 1`, zero legacy `4VEX` magic, and exact `n_tiles × words_per_tile` stream counts.
2. **Tile `0-ULP` parity:** `kroq-verify --golden-file csrc/golden_vectors.json --checkpoint <checkpoint> --strict` confirms bit-exact unpack → repack across all quantized tensors.
3. **Exact `suh` representation:** verify `FLAG_SUH_IS_FP16` (bit 10) is set and `FLAG_USED_FP16_SQ` (bit 0) is clear whenever FP16 input scales are written.
4. **Passthrough SHA-256:** all unquantized BF16/FP32 tensors (norms, vision towers, non-Zipf embeddings) match the source checkpoint byte-for-byte.
5. **Real downstream + cross-mode parity evaluation:** run [`eval/run_downstream_bench.py`](../eval/run_downstream_bench.py) paired against the same-family baseline (Wilson 95% CI, exact McNemar `p`, token efficiency) and verify INT8-vs-FP16 prefill parity on identical weights (see [`docs/EVALUATION_METHODOLOGY.md`](EVALUATION_METHODOLOGY.md)).
6. **Honest size reporting:** always report both linear-body `eff_bpw` and total file bytes / GiB (`total_eff_bpw`).
