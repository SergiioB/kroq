# KroQ — Kronecker-Fisher Quantization (`KRQ1` / `KRZ1`, Apache-2.0)

KroQ is a clean-room, Apache-2.0 post-training quantization format, calibration/healing pipeline, cross-vendor codec, and verification suite built on **2-sided Kronecker-Fisher trellis quantization**. It is the flagship weight format of the [`xe-serve`](https://github.com/SergiioB/xe-serve) inference engine and is designed for reproducible sub-4-bit checkpoints across dense, hybrid, and MoE models.

- **Canonical wire:** **`KRQ1`** (`0x3151524B` LE, `wire_ver = 1`) for linear layers and **`KRZ1`** (`0x315A524B` LE, `wire_ver = 1`) for Zipf-MCKP vocabulary / `lm_head`.
- **Bit-exact math:** normative C11 reference (`0-ULP`), golden SHA-256 LUT vectors, and a self-contained C++20 verifier.
- **Cross-vendor:** CUDA trellis encoder (`sm_80` / `sm_89` / `sm_90`), Intel Xe2 execution contract (`bmg_g31` / `bmg_g21`, `0 B` spill), and portable CPU reference.
- **Honest receipts:** every published number comes from a measured receipt under [`benchmarks/receipts/`](benchmarks/receipts/); pending cells are marked `TBD`, never projected.

---

## Repository Layout

```text
docs/
  FORMAT_SPEC.md             Complete KRQ1/KRZ1 wire spec, 0x3600 codebook, H_128, 4 KiB MoE slabs, FLAG_SUH_IS_FP16
  CALIBRATION_GUIDE.md       6-domain disjoint calibration, Fisher-MCKP, OAS/LDLQ + CPU FP64 guard, Dual Forward-KL heal, Zipf
  CONVERSION_GUIDE.md        Dense & MoE conversion (LFM3, Muse-30B, Qwen4-35B, NemoChonk), trellis modes, 0-ULP verify, publishing
  EVALUATION_METHODOLOGY.md  Anti-KLD-Only, sealed6, downstream suite, Wilson CI, McNemar, cross-mode parity audit
quantizer/
  csrc/                      kroq_ref.{h,c}, test_kroq_ref.c, golden_vectors.json, kroq_verify_cpp20.cpp,
                             kroq_verify_xeserve_abi.cpp, kroq_trellis_cuda.cu
  recipes/                   lfm3_quantize.py, muse30b_quantize.py, qwen4_35b_quantize_healed.py,
                             moe_kroq_quantize.py, kroq_generic_cli.py, kroq_hub_adapter.py
  README.md                  Verifier build, recipe wiring, invariants
eval/
  run_downstream_bench.py    Zero-dependency task evaluator (MMLU / ARC-C / GSM8K / HumanEval + Wilson CI / McNemar)
  prepare_datasets.py        Canonical dataset download + count/SHA-256 verification
  README.md                  Protocol and commands
benchmarks/
  BENCHMARKS.md              All measured tables (LFM3, Qwen4, Muse baseline, pending placeholders)
  receipts/                  Compact JSON summaries (<50 KB each) + pending_cells.json
```

---

## Quick Start (CPU-Only Verification)

```bash
# 1) Build and run the C11 reference conformance suite (ASan + UBSan):
mkdir -p build
gcc -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -fsanitize=address,undefined \
    -Iquantizer/csrc quantizer/csrc/kroq_ref.c quantizer/csrc/test_kroq_ref.c \
    -lm -o build/test_kroq_ref
./build/test_kroq_ref

# 2) Build the self-contained C++20 0-ULP verifier:
gcc -std=c11 -O2 -c quantizer/csrc/kroq_ref.c -Iquantizer/csrc -o build/kroq_ref.o
g++ -std=c++20 -O2 quantizer/csrc/kroq_verify_cpp20.cpp build/kroq_ref.o \
    -lm -o build/kroq_verify_cpp20

# 3) Self-test the downstream evaluator (zero GPU, no server):
python3 eval/run_downstream_bench.py --self-test

# 4) Syntax-check all recipes:
python3 -m py_compile quantizer/recipes/*.py eval/*.py
```

Converting a checkpoint (GPU job; see [`docs/CONVERSION_GUIDE.md`](docs/CONVERSION_GUIDE.md) for full details and `KROQ_SWARM_ROOT` wiring):

```bash
export KROQ_TRELLIS_MODE=auto KROQ_RUN_TRELLIS_MODE=5 KROQ_CPU_FP64_LDL_MIN_K=12288
python3 quantizer/recipes/qwen4_35b_quantize_healed.py \
  --model-dir /path/to/Qwen4-35B-A3B --bpws 4.0,3.5,3.0 --dry-run-mckp
```

---

## What KroQ Combines

1. **6-domain disjoint calibration + true causal-LM backward Fisher:** `calib` (`36,864` tokens), `heal` (`12,288` tokens), and `eval` (`49,152` tokens) share zero 6-grams. Backward Fisher `D_y = E[(∂L/∂y)²]` is validated fail-closed (non-negative, finite, non-collapsed) and combined with cross-role domain means.
2. **2-sided Kronecker-Fisher + `H_128` rotation + `svh` polish:** orthonormal input/output rotation flattens outliers; large-`K` matrices (`K >= 12288`) factorize in host CPU FP64 with zero extra GPU VRAM (`KROQ_CPU_FP64_LDL_MIN_K=12288`).
3. **`1/8 bpw` Bresenham MCKP:** 37 rungs from `1.500` to `6.000 bpw` (`mask16` period-8) with exact `delta_bits` normalization and a `max(1.75, target - 0.5)` floor.
4. **`cubic_warp` trellis + zero-SLM `0x3600`:** normative `B=16` / `B=18` circular MSB-first trellis; zero-SLM folded-bias `0x3600` emits exact `int8 ∈ [-127, 127]`; `0x4B400000` drives exact RNE `A8` / `k8v4`.
5. **Dual Forward-KL healing (`+0 B`):** micro-batched per-layer post-heal + streaming reverse-mode end-to-end forward-KL heal with monotonic held-out guard, folded into FP16 `svh` / `g_scale` / `suh` at zero added bytes.
6. **`Zipf-MCKP` (`KRZ1`) + `4 KiB` MoE slabs:** frequency-tiered vocab/`lm_head` packing reinvested into linear rungs at iso-total-bytes; routed MoE expert slabs aligned to `4 KiB` with `raw_payload % 4096 == 0` (`0 B` pad waste).
7. **FP16 `suh` invariant:** exact `(su_full / g_scale).fp16()` stored in `suh` with `FLAG_SUH_IS_FP16` (bit 10) set; never binarize non-unit scales.

See [`docs/FORMAT_SPEC.md`](docs/FORMAT_SPEC.md) for the complete wire contract and [`docs/CALIBRATION_GUIDE.md`](docs/CALIBRATION_GUIDE.md) for the math.

---

## Measured Results Snapshot

### `LFM3-1.7B` — `sealed6` 6-Domain KL Pareto (A16; lower is better)

| Tier / Format | Size (`GiB`) | Disk bytes | Linear `eff_bpw` | Total `eff_bpw` | Macro KL (`mnat`) | vs `EXL3-KFC` |
|---|---:|---:|---:|---:|---:|---:|
| BF16 base (teacher) | `3.2202` | `3,457,635,448` | `16.000` | `16.00` | `0.0` | — |
| **KroQ-v1 4.0 bpw** | `1.1753` | `1,261,943,940` | `4.01987` | `5.84` | **`21.0410`** | `-21.3%` |
| **KroQ-v1 3.0 bpw** | `1.0043` | `1,078,344,484` | `3.01815` | `4.99` | **`82.0261`** | `-17.8%` |
| **KroQ-v1 2.5 bpw** | `0.9188` | `986,544,644` | `2.51729` | `4.565` | **`155.9037`** | `-25.2%` |
| **KroQ-v1 2.0 bpw** | `0.8333` | `894,745,092` | `2.01643` | `4.14` | **`295.1854`** | `-24.6%` |
| **KroQ-v1 2.0 bpw + Zipf** | `0.8308` | `892,022,522` | **`4.14509`** | `4.128` | **`20.6798`** | `-22.7%` |
| `EXL3-KFC` 4.0 / 3.0 / 2.5 / 2.0 | `1.1742*` / `1.0032*` / `0.9177*` / `0.8322*` | — | `4.018` / `3.016` / `2.516` / `2.015` | — | `26.7464` / `99.8009` / `208.4080` / `391.2985` | — |
| `FITQ 2.0` 4.0 / 3.0 / 2.5 / 2.0 | `1.1733*` / `1.0026*` / `0.9172*` / `0.8319*` | — | `4.013` / `3.013` / `2.513` / `2.013` | — | `37.5955` / `122.5997` / `240.7182` / `479.5576` | — |

- **30/30 domain wins** vs `EXL3-KFC` (5 tiers × 6 domains) on `sealed6` (`49,104` scored tokens, FP64 full-vocab forward KL, BF16 teacher).
- `2.0 bpw + Zipf` is **`4.14509` linear `eff_bpw`** at `892,022,522 B` total (`0.8308 GiB`); its tied `524.3 MB` embedding is Zipf-compressed, so it is not a `2.0` linear body. `*` peer sizes are formula estimates (never exported to `.safetensors`).
- `1× Intel Arc Pro B70` real-sampling speed (`T=1.0, P=0.95, K=20, n=3`, KV `bf16`): KroQ 4.0 `18,114 / 25,008 / 222.51 tok/s` (`pp512 / pp2048 / tg512`) vs BF16 `16,251 / 21,785 / 137.97`; KroQ 2.0 `250.49 tok/s`.
- **WHOLE parity:** `5/5` tiers pass, `100/100` prompts (`max_tokens = 512`), **`0` token differences across `51,200` tokens** (`graph == eager`).

### `LFM3-1.7B` — Real Downstream Suite (`eval/run_downstream_bench.py`, paired vs BF16)

| Task | BF16 | KroQ 4.0 | Δ pp | Paired McNemar `p` |
|---|---|---:|---:|---:|
| MMLU 1,000 (5-shot) | `51.7%` | `51.5%` | `-0.20` | `0.9111` |
| ARC-C 500 (0-shot) | `68.2%` | `66.8%` | `-1.40` | `0.3368` |
| GSM8K 300 (0-shot) | `91.33%` | `90.00%` | `-1.33` | `0.5413` |
| HumanEval 164 (`pass@1`) | `42.68%` | `41.46%` | `-1.22` | `0.8601` |

MMLU 1,000 / ARC-C 500 across all five tiers: KroQ 4.0 `51.5%` / `66.8%`; 3.0 `52.9%` / `65.0%`; 2.5 `49.7%` / `61.4%` (ARC-C `p = 0.0004379`, significant); 2.0-zipf (`4.14509` linear `eff_bpw`) `51.8%` / `67.8%`. Full tables, Wilson CIs, token efficiency, and the HumanEval truncation caveat are in [`benchmarks/BENCHMARKS.md`](benchmarks/BENCHMARKS.md).

### `Qwen4-35B-A3B` — Unhealed Data-Free Uniform Checkpoints (12,282-token 6-domain PPL vs `EXL3 4.17 fp16`)

| Model | Disk (`GiB`) | Macro PPL | ΔNLL vs EXL3 fp16 | MMLU 1K | ARC-C 500 | GSM8K 300 | HumanEval 164 |
|---|---:|---:|---|---:|---:|---:|---:|
| `EXL3 4.17` fp16 | `19.404` | `2.5168` | reference | `72.2%` | `93.6%` | `97.0%` | `93.29%` |
| **KroQ 4.0** unhealed | `20.8974` | `2.5267` | `+0.003929 ± 0.007867` (NS) | `67.0%`* | `93.0%` | `96.0%` | `95.73%` |
| **KroQ 3.0** unhealed | `16.9838` | `2.5856` | `+0.026966 ± 0.011471` | `63.3%`* | `92.0%` | `96.0%` | `92.07%` |

- `*` **Cross-mode audit finding:** the `-5.12 pp` MMLU gap on KroQ 4.0 was traced to a default `INT8` prefill kernel bug (`6/40` flips, median `|Δlp| = 1.0087`, max `6.7162`), not the quant. `C=1` vs `C=16` is bit-identical (`40/40`); with `FP16` prefill the 40-item probe is `25/40` vs EXL3 `23/40`, and a partial fixed-prefill MMLU audit measured **`508/700 = 72.57%` vs EXL3 `72.20%`**. Full 1,000-item fixed-prefill run: **`TBD — R141`**.
- Healed KroQ checkpoints (`4.0 / 3.5 / 3.0`, Fisher-MCKP + Dual Forward-KL heal + Zipf) and their quality/downstream/speed cells: **`TBD — H200 run in progress`** (R144).

### `Muse-Glimmer-1.5-30B` — Baseline & Pending KroQ

- `EXL3 4.0 bpw` baseline measured: `sealed6` **`8.1329 mnat`** (CI95 `[7.6711, 8.6174]`, PPL `3.77548` vs teacher `3.75801`, Top-1 `96.90%`), `1×` B70 `2,259.87 / 3,251.54 / 3,320.11 / 35.30 tok/s`.
- `KroQ-v1 4.0 bpw` and `3.0 bpw` (export, sealed6 quality, speed, downstream): **`TBD — H200 run in progress`** (R144). `FITQ 2.0 3.0 bpw` quality peer: `40.5783 mnat` (no speed / no local checkpoint).

Full tables, per-domain breakdowns, and pending cells: [`benchmarks/BENCHMARKS.md`](benchmarks/BENCHMARKS.md).

---

## Documentation Index

- [`docs/FORMAT_SPEC.md`](docs/FORMAT_SPEC.md) — normative `KRQ1` / `KRZ1` wire format, flags, trellis, `0x3600`, `0x4B400000`, `H_128`, `FLAG_SUH_IS_FP16`, `4 KiB` MoE slabs, golden SHA-256 vectors.
- [`docs/CALIBRATION_GUIDE.md`](docs/CALIBRATION_GUIDE.md) — 6-domain disjoint splits, true causal-LM backward Fisher, KF-Lagrangian MCKP, CPU FP64 LDL guard, Dual Forward-KL heal, Zipf-MCKP.
- [`docs/CONVERSION_GUIDE.md`](docs/CONVERSION_GUIDE.md) — step-by-step dense/MoE conversion recipes, trellis modes (`-1 / 3 / 5 / 6 / 7`), native `0-ULP` verification, model-hub publishing checklist.
- [`docs/EVALUATION_METHODOLOGY.md`](docs/EVALUATION_METHODOLOGY.md) — Anti-KLD-Only policy, `sealed6`, downstream suite, Wilson CI, exact McNemar, token efficiency, cross-mode prefill audit, honest accounting rules.
- [`quantizer/README.md`](quantizer/README.md) and [`eval/README.md`](eval/README.md) — builder and evaluator usage.

---

## License & Links

- **License:** Apache-2.0 (see [`LICENSE`](LICENSE)).
- **Reference engine:** [`SergiioB/xe-serve`](https://github.com/SergiioB/xe-serve)
- **Repository:** [`SergiioB/kroq`](https://github.com/SergiioB/kroq)
- **Model hub:** [`SergiioB`](https://huggingface.co/SergiioB)
