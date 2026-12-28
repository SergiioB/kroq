# KroQ v1.0 Quantizer & Verifier

This directory contains the normative KroQ v1.0 codec/verifier sources (`csrc/`) and the family conversion recipes (`recipes/`).

---

## 1. Contents

### `csrc/` — Self-Contained Reference & Verifier Sources

| File | Purpose |
|---|---|
| `kroq_ref.h`, `kroq_ref.c` | Normative C11 reference codec: `KRQ1` / `KRZ1` headers, circular trellis pack/unpack, `cubic_warp` binary16 codebook, `0x3600` zero-SLM INT8 transcode, `0x4B400000` `A8`, `H_16`/`H_128` FWHT, `suh` bit-1/FP16, `svh`, `g_scale`, `s_row`, linear matvec, `4 KiB` MoE slab helpers |
| `test_kroq_ref.c` | C11 conformance suite (build with ASan/UBSan): binary16 RNE, all `1,021` `0x3600` bsums, golden SHA-256 LUTs, all 57 Bresenham rates, canonical and legacy headers, `4VEX` rejection, `FLAG_SUH_IS_FP16` bit 10, all 21 `1/8 bpw` rungs × 3 Hadamard modes, MoE `4 KiB` slab math |
| `golden_vectors.json` | Canonical golden SHA-256 digests and header/wire constants |
| `kroq_verify_cpp20.cpp` | Self-contained C++20 `0-ULP` verifier for `linear` and `zipf` dump directories (links only against `kroq_ref.c`) |
| `kroq_verify_xeserve_abi.cpp` | Optional cross-repo ABI verifier against `xe-serve` C++20 headers (requires `XE_SERVE_SRC_DIR`) |
| `kroq_trellis_cuda.cu` | CUDA C++17 circular trellis encoder (0-ULP codebook, beam/DP solver, pack/unpack helpers; builds for `sm_80` / `sm_89` / `sm_90` with strict IEEE flags) |

### `recipes/` — Family Conversion Scripts

| Recipe | Model Family | Purpose |
|---|---|---|
| `lfm3_quantize.py` | `LFM3-1.7B` dense | 5-tier sweep (`4.0 / 3.0 / 2.5 / 2.0 / 2.0-zipf`), Dual Forward-KL heal, native verifier dump |
| `muse30b_quantize.py` | `Muse-Glimmer-1.5-30B` dense (52L) | `4.0 / 3.0` `KRQ1` checkpoints with centered RMSNorm, QK scale `3.87`, exact BF16 vision/embeddings/norms |
| `qwen4_35b_quantize_healed.py` | `Qwen4-35B-A3B` hybrid MoE | Fisher-MCKP (`1/8 bpw`), Dual Forward-KL heal, Zipf, exact no-embed textbook accounting, `FLAG_SUH_IS_FP16` bit 10, 4 KiB MoE slab plan |
| `moe_kroq_quantize.py` | `Qwen4-35B-A3B`, `NemoChonk` | Streaming MoE `KRQ1` quantizer with MXFP4 E2M1 + UE8M0 / FP8 E4M3FN dequant, 4 KiB-aligned routed-expert slabs, `--self-test` |
| `kroq_generic_cli.py` | Generic HF causal/multimodal | `--inspect-only` metadata dry run, rate selection, pre/post heal, disk verification, optional private model-hub upload validation |
| `kroq_hub_adapter.py` | Shared adapter library | Streaming Hugging Face safetensors adapter, tensor classifier, archive-safe loader/exporter glue |

---

## 2. Companion Pipeline Modules (`KROQ_SWARM_ROOT`)

The family recipes import shared quantization modules (calibration Hessian cache, Turbo trellis host, runner, exporter, healer, optional ABI compiler) resolved from the directory set by `KROQ_SWARM_ROOT` (default: `quantizer/lib`, relative to this repository). Expected subdirectories:

```text
<KROQ_SWARM_ROOT>/
├── r14_<hub>_publisher/         (legacy safetensors export helpers; `r14_` + `hf` + `_publisher`)
├── r16_v4_codebook_rd/          (v4_trellis_probe.c)
├── r17_xefitq_v4/               (xefitq_v4_codec.py, v4_wire_pack.c)
├── r18_v4_production_runner/    (forward_kl_healer_v4.py, gpu_xetrellis_v4.py, export_xefitq_v4_safetensors.py)
├── r23_v4p1_upgrades/           (v4p1_upgrades.py)
├── r25_v4p1_runner_addon/       (export_xefitq_v4p1_safetensors.py)
├── r29_kroq_turbo/              (kroq_runner.py, kroq_calib_hessian.py, kroq_healer_turbo.py, kroq_trellis_turbo_host.py, kroq_export_safetensors.py)
├── r32_kroq_generic_adapter/    (kroq_hub_adapter.py copy)
└── r36_colab_qwen3_4b/          (r36_cuda_accel.py, kroq_trellis_cuda.cu, r36_cpp_xeserve_verify.cpp)
```

The normative codec/verifier under `quantizer/csrc/` is fully independent of that tree. `KROQ_CSRC_DIR` defaults to `quantizer/csrc`, and `XE_SERVE_SRC_DIR` is only needed when compiling the optional `kroq_verify_xeserve_abi.cpp`.

---

## 3. Quick Verification

```bash
# 1) C11 reference conformance (CPU-only, ASan/UBSan):
mkdir -p build
gcc -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined \
    -Iquantizer/csrc quantizer/csrc/kroq_ref.c quantizer/csrc/test_kroq_ref.c \
    -lm -o build/test_kroq_ref
./build/test_kroq_ref

# 2) Self-contained C++20 dump verifier:
gcc -std=c11 -O2 -c quantizer/csrc/kroq_ref.c -Iquantizer/csrc -o build/kroq_ref.o
g++ -std=c++20 -O2 quantizer/csrc/kroq_verify_cpp20.cpp build/kroq_ref.o \
    -lm -o build/kroq_verify_cpp20

# 3) Syntax-check all recipes (CPU-only):
python3 -m py_compile quantizer/recipes/*.py
```

---

## 4. Recipe Usage Summary

### Dense (`LFM3-1.7B`)

```bash
export KROQ_RUN_TRELLIS_MODE=5 KROQ_CPU_FP64_LDL_MIN_K=12288
python3 quantizer/recipes/lfm3_quantize.py \
  --model-dir /path/to/LFM3-1.7B \
  --exports-root ./exports --work-root ./work_lfm3 \
  --sealed6-path /path/to/lfm3_sealed6.pt
```

### Dense (`Muse-Glimmer-1.5-30B`)

```bash
python3 quantizer/recipes/muse30b_quantize.py \
  --model-dir /path/to/Muse-Glimmer-1.5-30B \
  --exports-root ./exports --work-root ./work_muse30b \
  --calib-samples 16 --calib-seq-len 512 \
  --eval-samples 16 --eval-seq-len 512 --bpws 4.0,3.0
```

### Hybrid MoE (`Qwen4-35B-A3B`) — plan, then quantize

```bash
# Zero-GPU plan:
python3 quantizer/recipes/qwen4_35b_quantize_healed.py \
  --model-dir /path/to/Qwen4-35B-A3B \
  --exports-root ./exports_qwen4_35b --work-root ./work_qwen4_35b \
  --bpws 4.0,3.5,3.0 --dry-run-mckp

# Full run:
python3 quantizer/recipes/qwen4_35b_quantize_healed.py \
  --model-dir /path/to/Qwen4-35B-A3B \
  --exports-root ./exports_qwen4_35b --work-root ./work_qwen4_35b \
  --bpws 4.0,3.5,3.0 --trellis-mode 5
```

### Generic MoE (`Qwen4` / `NemoChonk`)

```bash
python3 quantizer/recipes/moe_kroq_quantize.py --self-test --device cpu
python3 quantizer/recipes/moe_kroq_quantize.py \
  --family qwen4_moe --local-model-dir /path/to/Qwen4-35B-A3B \
  --out-root ./exports_moe --bpws 4.0,3.5,3.0 --device cuda:0
```

### Generic Adapter CLI

```bash
python3 quantizer/recipes/kroq_generic_cli.py --inspect-only --model-dir /path/to/model
python3 quantizer/recipes/kroq_generic_cli.py \
  --model-dir /path/to/model --out-dir ./exports/model-kroq-3p0 \
  --bpw 3.0 --zipf-embed 5.0 --device cuda:0 --pre-heal --post-heal --verify-disk
```

---

## 5. Mandatory Invariants

- **Canonical wire:** emit `KRQ1` / `KRZ1` `wire_ver = 1`; reject `4VEX` fail-closed.
- **FP16 `suh`:** `FLAG_SUH_IS_FP16` (bit 10) set when writing exact FP16 `suh`; `USED_FP16_SQ` (bit 0) clear; never binarize non-unit input scales.
- **Trellis mode:** default `mode=5` (`beam_circ_k1024`); never benchmark or publish with `mode=3` brute force; `mode=-1` only for startup self-test.
- **Healed-only export:** `kroq_quant_config.json` must record `healed: true`, `heal_bytes_added: 0`, and pre/post metrics.
- **Disk reconstruction:** re-open exported `.safetensors` from storage and verify headers, `0-ULP` tiles, reconstructed `W_q`, and passthrough SHA-256.
- **MoE slabs:** routed expert `raw_payload % 4096 == 0` with `FLAG_MOE_4K_SLAB`; one shared rung per layer where the runtime requires a per-layer slab.
- **No host specifics:** all paths are CLI arguments or env vars; never hardcode usernames, hostnames, private endpoints, or tokens.
