# KroQ Benchmarks

All measured results in this file are backed by JSON receipts in [`receipts/`](receipts/). Every unmeasured cell is marked **`TBD`** and tracked in [`receipts/pending_cells.json`](receipts/pending_cells.json) — no number is extrapolated or projected.

## Label Conventions & Harness Definitions

- **Linear `eff_bpw` vs total `eff_bpw`:** `linear eff_bpw` counts only non-embedding linear layer bytes divided by non-embedding linear parameters; `total eff_bpw` counts all file bytes divided by total model parameters. On `LFM3-1.7B`, the tied BF16 embedding (`524.3 MB`) is large relative to the linear body, so `2.0 bpw` linear with a BF16 embedding is `4.14` total bpw (`0.8333 GiB`). Compressing the tied embedding with `KRZ1` Zipf-MCKP frees ~`375 MB` and reinvests it into the linear body: `KroQ-v1 2.0 bpw + Zipf-MCKP` achieves **`4.14509` linear `eff_bpw`** in **`892,022,522 B` (`0.8308 GiB`, `4.128` total bpw)** — strictly smaller on disk than plain `2.0 bpw`.
- **`EXL3-mul1 (KF-calib)` baseline definition:** The `LFM3-1.7B` `sealed6` peer labeled `EXL3-mul1 (KF-calib)` is our own ExLlamaV3 `mul1` trellis ablation baseline calibrated and healed on the same Kronecker-Fisher calibration corpus (distinct from `@spiritbuun`'s closed-source `EXL3-KFC` quantizer) and evaluated through the identical `sealed6` FP64 forward-KL harness (49,104 scored tokens across 6 domains: `wiki`, `code`, `math_stem`, `structured_json`, `multilingual`, `chat_instruct`, batch size 1, exact full-vocabulary FP64 accumulation).
- **Speed protocol (`1×` / `2×` Intel Arc Pro B70, `bmg_g31`, 32 GB, 608 GB/s nominal):** Real model-card sampling (`T = 1.0`, `P = 0.95`, `K = 20`, median of `n = 3` after 1 warmup, KV `bf16`, `max_seq = 8192`). Greedy `T = 0` is used strictly for determinism / WHOLE-sequence parity checks, never for headline throughput.
- **Harness separation:** `Qwen4-35B-A3B` quality is 6-domain PPL over `2,048` tokens/domain (`12,282` scored tokens) paired against `EXL3 4.17 fp16`, **not** `sealed6` 49,104-token FP64 KL. Do not compare absolute values across different harnesses (`sealed6`, `pareto_v2`, Qwen4 6-domain PPL).

---

## 1. `LFM3-1.7B` — Exact Total-Bytes Table & `sealed6` Pareto
Source: [`receipts/lfm3_sealed6_pareto.json`](receipts/lfm3_sealed6_pareto.json)

### 1.1 Exact Checkpoint Sizes (`KRQ1` / `KRZ1`) & Dual Forward-KL Heal Impact

| Tier / Format | Disk bytes | Size (`GiB`) | Linear `eff_bpw` | Total `eff_bpw` | Pre-heal KL (`mnat`) | Post-heal `sealed6` KL (`mnat`) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 base (teacher) | `3,457,635,448` | `3.2202` | `16.00000` | `16.000` | — | `0.0` |
| **KroQ-v1 4.0 bpw** | `1,261,943,940` | `1.1753` | `4.01987` | `5.840` | `21.0410` | **`21.0410`** |
| **KroQ-v1 3.0 bpw** | `1,078,344,484` | `1.0043` | `3.01815` | `4.990` | `82.6775` | **`82.0261`** |
| **KroQ-v1 2.5 bpw** | `986,544,644` | `0.9188` | `2.51729` | `4.565` | `171.4375` | **`155.9037`** (`-9.1%`) |
| **KroQ-v1 2.0 bpw** | `894,745,092` | `0.8333` | `2.01643` | `4.140` | `353.3305` | **`295.1854`** (`-16.5%`) |
| **KroQ-v1 2.0 bpw + Zipf-MCKP** | `892,022,522` | `0.8308` | `4.14509` | `4.128` | `20.6798` | **`20.6798`** |

### 1.2 Head-to-Head vs `EXL3-mul1 (KF-calib)` & `FITQ 2.0` (`sealed6` A16)

| Tier | Method | Linear `eff_bpw` | Size (`GiB`) | Macro KL (`mnat`) | Med KL (`mnat`) | Fidelity (`%`) | Top-1 (`%`) | ΔPPL (`%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **4.0** | **KroQ-v1** | `4.01987` | `1.1753` (exact) | **`21.0410`** | *n/l* | *n/l* | *n/l* | *n/l* |
| 4.0 | `EXL3-mul1 (KF-calib)` | `4.01813` | `1.1742*` | `26.7464` | `11.201` | `97.36` | `92.96` | `+1.56` |
| 4.0 | `FITQ 2.0` | `4.01298` | `1.1733*` | `37.5955` | `16.049` | `96.31` | `91.72` | `+2.15` |
| 4.0 | `XeFITQ-v3.3b` | `4.01262` | `1.1732*` | `23.2207` | `9.948` | `97.70` | `93.47` | `+1.28` |
| 4.0 | `XeFITQ-v3.2` | `4.01264` | `1.1732*` | `24.4340` | `10.646` | `97.59` | `93.28` | `+1.26` |
| **3.0** | **KroQ-v1** | `3.01815` | `1.0043` (exact) | **`82.0261`** | *n/l* | *n/l* | *n/l* | *n/l* |
| 3.0 | `EXL3-mul1 (KF-calib)` | `3.01641` | `1.0032*` | `99.8009` | `43.176` | `90.50` | `86.91` | `+5.58` |
| 3.0 | `FITQ 2.0` | `3.01298` | `1.0026*` | `122.5997` | `55.254` | `88.46` | `85.42` | `+7.31` |
| 3.0 | `XeFITQ-v3.3b` | `3.01277` | `1.0026*` | `85.5741` | `37.615` | `91.80` | `87.79` | `+4.33` |
| **2.5** | **KroQ-v1** | `2.51729` | `0.9188` (exact) | **`155.9037`** | *n/l* | *n/l* | *n/l* | *n/l* |
| 2.5 | `EXL3-mul1 (KF-calib)` | `2.51555` | `0.9177*` | `208.4080` | `93.188` | `81.19` | `81.80` | `+14.37` |
| 2.5 | `FITQ 2.0` | `2.51298` | `0.9172*` | `240.7182` | `110.283` | `78.61` | `80.29` | `+17.03` |
| **2.0** | **KroQ-v1** | `2.01643` | `0.8333` (exact) | **`295.1854`** | *n/l* | *n/l* | *n/l* | *n/l* |
| 2.0 | `EXL3-mul1 (KF-calib)` | `2.01469` | `0.8322*` | `391.2985` | `187.850` | `67.62` | `75.26` | `+31.92` |
| 2.0 | `FITQ 2.0` | `2.01298` | `0.8319*` | `479.5576` | `240.287` | `61.91` | `72.64` | `+43.47` |
| 2.0 | `XeFITQ-v3.3b` | `2.01299` | `0.8319*` | `396.3320` | `193.355` | `67.28` | `74.80` | `+33.02` |
| **Iso-bytes (2.0 + Zipf)** | **KroQ-v1 + Zipf** | `4.14509` | `0.8308` (exact) | **`20.6798`** | *n/l* | *n/l* | *n/l* | *n/l* |

- `*` Peer sizes were not exported to `.safetensors`; they are formula estimates (`eff_bpw * 1,466,269,696 / 8 + 524.3 MB BF16 embed`) cross-checked against actual KroQ exports within `<0.2%`. Exact `disk_bytes` are measured for all five KroQ-v1 rows.
- `*n/l*` ("not logged"): the KroQ-v1 `sealed6` evaluator logged exact FP64 macro KL and all six per-domain KLs; secondary summary stats (`med_kl`, `fidelity`, `top1`, `ΔPPL`) were not emitted in that run and are tracked in `pending_cells.json`.

**Clean Pareto summary:**
- **Matched linear body (`24/24` domain wins vs `EXL3-mul1 (KF-calib)`):** Across all four matched linear-rate tiers (`4.0`, `3.0`, `2.5`, `2.0` bpw × 6 domains), KroQ-v1 beats `EXL3-mul1 (KF-calib)` in every single domain, cutting macro KL by **`-21.3%`** (`4.0`), **`-17.8%`** (`3.0`), **`-25.2%`** (`2.5`), and **`-24.6%`** (`2.0`).
- **Iso-total-bytes with `KRZ1` Zipf-MCKP:** At `0.8308 GiB` total (strictly smaller than `EXL3-mul1 (KF-calib) 2.0` at `0.8322* GiB`), `KroQ-v1 2.0 bpw + Zipf-MCKP` achieves **`20.6798 mnat`** — a **`-94.7%`** macro KL reduction vs `EXL3-mul1 (KF-calib) 2.0` (`391.2985 mnat`), and **`-22.7%`** lower KL than `EXL3-mul1 (KF-calib) 4.0` (`26.7464 mnat`) despite being **`29.2%` smaller** on disk (`0.8308` vs `1.1742* GiB`).

### 1.3 Per-Domain `sealed6` KL (`mnat`, lower is better)

#### Matched Linear-Body Tiers (`24/24` wins)

| Tier | Method | `wiki` | `code` | `math_stem` | `structured_json` | `multilingual` | `chat_instruct` |
|---|---|---:|---:|---:|---:|---:|---:|
| 4.0 | **KroQ-v1** | **`27.9888`** | **`16.8007`** | **`14.2790`** | **`16.0695`** | **`33.9714`** | **`17.1366`** |
| 4.0 | `EXL3-mul1 (KF-calib)` | `31.0568` | `23.6363` | `16.5966` | `21.1783` | `47.8397` | `20.1706` |
| 3.0 | **KroQ-v1** | **`104.5201`** | **`67.3635`** | **`53.2873`** | **`62.6068`** | **`134.8079`** | **`69.5712`** |
| 3.0 | `EXL3-mul1 (KF-calib)` | `115.7900` | `87.5534` | `59.5792` | `73.1935` | `181.1252` | `81.5643` |
| 2.5 | **KroQ-v1** | **`189.0684`** | **`126.2117`** | **`105.0387`** | **`123.5651`** | **`259.6687`** | **`131.8696`** |
| 2.5 | `EXL3-mul1 (KF-calib)` | `231.5591` | `175.0219` | `130.5404` | `154.8463` | `379.3500` | `179.1302` |
| 2.0 | **KroQ-v1** | **`345.7748`** | **`238.0258`** | **`195.7802`** | **`235.8514`** | **`492.2687`** | **`263.4116`** |
| 2.0 | `EXL3-mul1 (KF-calib)` | `416.8386` | `331.5856` | `252.8268` | `289.2436` | `713.3305` | `343.9658` |

#### Iso-Total-Bytes Comparison (`~0.83 GiB` total) & Higher-Footprint Reference (`1.17 GiB`)

| Method (Total Disk Size) | `wiki` | `code` | `math_stem` | `structured_json` | `multilingual` | `chat_instruct` |
|---|---:|---:|---:|---:|---:|---:|
| **KroQ-v1 2.0 + Zipf** (`0.8308 GiB`, linear `4.145 bpw`) | **`25.8780`** | **`17.1372`** | **`12.9236`** | **`15.8590`** | **`35.4040`** | **`16.8767`** |
| `EXL3-mul1 (KF-calib) 2.0` (`0.8322* GiB`, iso-bytes peer) | `416.8386` | `331.5856` | `252.8268` | `289.2436` | `713.3305` | `343.9658` |
| `EXL3-mul1 (KF-calib) 4.0` (`1.1742* GiB`, `+41%` larger ref) | `31.0568` | `23.6363` | `16.5966` | `21.1783` | `47.8397` | `20.1706` |

### 1.4 Separated 3-Domain `pareto_v2` Harness (NOT comparable to `sealed6`)

`pareto_v2` uses 3 domains (`prose`, `code`, `math`), `510` tokens/domain, and FP16-cached teacher logits. Absolute mnat values differ from `sealed6` by `6–20×`; never plot on the `sealed6` axis.

**Receipt status (2026-12-30):** Every A16/A8 macro number in this table is a historical `pareto_v2` result from the 2026-12-26 3-domain run and is **pending receipt ingestion** into `benchmarks/receipts/`. The matching rows in [`receipts/lfm3_sealed6_pareto.json`](receipts/lfm3_sealed6_pareto.json) currently have `sealed6_macro_kl_mnat: null` and no `pareto_v2` score fields; the seven rows below (`INT4 W4A8 G256 RTN`, `MXFP4`, `MXFP4-H128`, `NVFP4`, `NVFP4-H128`, `XeFITQ-KFC fq4`, `XeFITQ-KFC fq4 o_proj rot128`) are tracked in [`receipts/pending_cells.json`](receipts/pending_cells.json). Do not cite them as receipt-backed until the per-format `pareto_v2` JSON receipts are added.

| Format | `eff_bpw` | A16 macro (`mnat`) | A8 macro (`mnat`) | Receipt status |
|---|---:|---:|---:|---|
| `INT4 W4A8 G256 RTN` (`audit_passed=False`) | `4.125` | `511.839` | `542.147` | pending ingestion |
| `MXFP4` | `4.25` | `557.335` | `601.118` | pending ingestion |
| `MXFP4-H128` | `4.25031` | `545.339` | `557.31` | pending ingestion |
| `NVFP4` | `4.50001` | `261.12` | `310.267` | pending ingestion |
| `NVFP4-H128` | `4.50031` | `373.761` | `385.932` | pending ingestion |
| `XeFITQ-KFC fq4` | `4.01293` | `161.102` | `161.363` | pending ingestion |
| `XeFITQ-KFC fq4 o_proj rot128` | `4.01346` | `152.501` | `156.604` | pending ingestion |

- **`INT4 W4A8 G256 RTN` audit disclosure:** `receipts/lfm3_sealed6_pareto.json` records `audit_passed=False` for this baseline row. It is shown only as a historical 3-domain reference, not as a verified equivalence claim.

---

## 2. `LFM3-1.7B` — `1× Intel Arc Pro B70` Speed & WHOLE Parity
Source: [`receipts/lfm3_b70_speed.json`](receipts/lfm3_b70_speed.json)

### 2.1 Sampling Speed (`T = 1.0, P = 0.95, K = 20, n = 3` median, KV `bf16`, `max_seq = 8192`)

| Model / Tier | Weight GB (decimal) | `pp512` tok/s | `pp2048` tok/s | `tg512` tok/s | Peak VRAM (MiB) | Effective BW (`GB/s`) | `%` of 608 GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 base | `3.458` | `16,251.4` | `21,785.0` | `137.97` | `3,665.9` | `477.05` | `78.46%` |
| **KroQ-v1 4.0 bpw** | `1.262` | `18,114.1` | `25,008.4` | `222.51` | `1,638.4` | `280.77` | `46.18%` |
| **KroQ-v1 3.0 bpw** | `1.078` | `18,367.0` | `24,917.8` | `242.66` | `1,464.3` | `261.65` | `43.03%` |
| **KroQ-v1 2.5 bpw** | `0.986` | `18,663.4` | `25,365.2` | `245.98` | `1,372.2` | `242.64` | `39.91%` |
| **KroQ-v1 2.0 bpw** | `0.895` | `18,422.1` | `25,253.0` | `250.49` | `1,290.2` | `224.10` | `36.86%` |
| **KroQ-v1 2.0 bpw + Zipf** | `0.892` | `18,335.1` | `25,094.1` | `233.38` | `1,290.2` | `208.16` | `34.24%` |

Observed deltas vs BF16: KroQ 4.0 decode **`+61.3%`** (`222.51` vs `137.97 tok/s`) at **`-55.3%`** peak VRAM (`1,638.4` vs `3,665.9 MiB`); KroQ 2.0 decode **`+81.6%`** (`250.49` vs `137.97 tok/s`); KroQ 2.0 + Zipf decode **`+69.2%`** (`233.38` tok/s) at **`-64.8%`** peak VRAM (`1,290.2 MiB`).

### 2.2 WHOLE-Sequence Deterministic Parity (Greedy, `max_tokens = 512`)

`20` prompts per tier (`5` prompt groups, including tile-boundary offsets `0/1/7/15`), `512` tokens max per prompt, `10,240` tokens/tier, `51,200` tokens across all five tiers (`graph_run1 == graph_run2 == eager` on `content`, `reasoning_content`, `completion_tokens`, `finish_reason`, `cached_tokens == 0`):

| Tier | Graph vs Graph cases | Graph vs Eager cases | Token `ndiff` | Graph tok/s | Eager tok/s |
|---|---:|---:|---:|---:|---:|
| `4.0 bpw` | `20/20` | `20/20` | `0 / 10,240` | `224.05` | `211.95` |
| `3.0 bpw` | `20/20` | `20/20` | `0 / 10,240` | `242.10` | `228.33` |
| `2.5 bpw` | `20/20` | `20/20` | `0 / 10,240` | `246.97` | `233.18` |
| `2.0 bpw` | `20/20` | `20/20` | `0 / 10,240` | `251.39` | `238.28` |
| `2.0 bpw + Zipf` | `20/20` | `20/20` | `0 / 10,240` | `237.10` | `221.00` |

**Overall:** `5/5` tiers pass, `100/100` prompts identical, **`0` token differences across `51,200` tokens**.

---

## 3. `LFM3-1.7B` — Real Downstream Suite (Paired vs BF16)
Source: [`receipts/lfm3_downstream.json`](receipts/lfm3_downstream.json)

Protocol: seed `42`, single-concurrency BF16 KV (`max_seq = 8192`). **Choice-scoring protocol:** MMLU (1,000, 5-shot) and ARC-C (500, 0-shot) were scored with `/v1/completions` greedy decoding at `max_tokens = 1`, `temperature = 0`, **without logprobs** — the emitted single-token completion is matched to the answer letter (`0` non-letter items across all tiers). This is a single-token greedy choice-accuracy check, distinct from the default `eval/run_downstream_bench.py` logprob choice path (`max_tokens = 1`, `logprobs = 20`); see `docs/EVALUATION_METHODOLOGY.md` §3.2. GSM8K (300, 0-shot, `max_tokens = 2048`) and HumanEval (164, `pass@1`, `max_tokens = 1024`, `bwrap` sandbox) use default chat generation with thinking off. All task accuracies are paired item-by-item against BF16 in `receipts/lfm3_downstream.json`.

### 3.1 BF16 Baseline vs KroQ-v1 `4.0 bpw` and `2.0 bpw + Zipf-MCKP` — Complete 4/4 Parity

| Task (`n`) | BF16 acc `%` [Wilson 95% CI] | KroQ 4.0 (`1.175 GiB`) acc `%` [Δ / `p`] | KroQ 2.0+Zipf (`0.831 GiB`) acc `%` [Δ / `p`] | 2.0+Zipf `b / c` & tok ratio |
|---|---|---|---|---|
| **MMLU** (`1,000`) | `51.70` (`517`) [48.60, 54.78] | `51.50` (`515`) [`-0.20 pp`, `p=0.9111`] | **`51.80`** (`518`) [`+0.10 pp`, `p=1.0000`] | `33 / 32`, `1.000×` |
| **ARC-C** (`500`) | `68.20` (`341`) [63.99, 72.13] | `66.80` (`334`) [`-1.40 pp`, `p=0.3368`] | **`67.80`** (`339`) [`-0.40 pp`, `p=0.8601`] | `15 / 17`, `1.000×` |
| **GSM8K** (`300`) | `91.33` (`274`) [87.60, 94.02] | `90.00` (`270`) [`-1.33 pp`, `p=0.5413`] | **`90.67`** (`272`) [`-0.67 pp`, `p=0.8145`] | `8 / 10`, `1.024×` (`460.8` vs `450.2`) |
| **HumanEval** (`164`) | `42.68` (`70`) [35.37, 50.34] | `41.46` (`68`) [`-1.22 pp`, `p=0.8601`] | **`42.68`** (`70`) [`0.00 pp`, `p=1.0000`] | `10 / 10`, `1.038×` (`927.7` vs `893.3`) |

Both **`KroQ-v1 4.0 bpw`** and **`KroQ-v1 2.0 bpw + Zipf-MCKP`** (`3.88×` smaller than BF16) are **statistically indistinguishable from BF16 on 4/4 tasks** (exact two-sided McNemar `p >= 0.33` for 4.0 and `p >= 0.81` for 2.0+Zipf, with matching truncation behavior: GSM8K `18` BF16 vs `19` 2.0+Zipf; HumanEval `126` BF16 vs `124` 2.0+Zipf).

### 3.2 Full Tier Sweep (`4.0`, `3.0`, `2.5`, `2.0 + Zipf`)

#### MMLU (1,000) & ARC-C (500)

| Tier | `sealed6` KL (`mnat`) | MMLU acc `%` [CI] | Δ vs BF16 | `b / c` | `p` | ARC-C acc `%` [CI] | Δ vs BF16 | `b / c` | `p` |
|---|---:|---|---:|---|---:|---|---:|---|---:|
| BF16 | `0.0` | `51.70` (`517`) [48.60, 54.78] | — | — | — | `68.20` (`341`) [63.99, 72.13] | — | — | — |
| **KroQ 2.0+Zipf** | `20.6798` | `51.80` (`518`) [48.70, 54.88] | `+0.10` | `33 / 32` | `1.0000` | `67.80` (`339`) [63.58, 71.75] | `-0.40` | `15 / 17` | `0.8601` |
| **KroQ 4.0** | `21.0410` | `51.50` (`515`) [48.40, 54.59] | `-0.20` | `39 / 41` | `0.9111` | `66.80` (`334`) [62.56, 70.79] | `-1.40` | `16 / 23` | `0.3368` |
| **KroQ 3.0** | `82.0261` | `52.90` (`529`) [49.80, 55.98] | `+1.20` | `64 / 52` | `0.3071` | `65.00` (`325`) [60.72, 69.05] | `-3.20` | `24 / 40` | `0.05994` |
| **KroQ 2.5** | `155.9037` | `49.70` (`497`) [46.61, 52.79] | `-2.00` | `70 / 90` | `0.1328` | `61.40` (`307`) [57.06, 65.56] | `-6.80` | `28 / 62` | **`0.000438`** |

#### GSM8K (300) & HumanEval (164)

| Tier | GSM8K acc `%` [CI] | Δ vs BF16 | `b / c` | `p` | GSM8K tok ratio | HumanEval `pass@1` `%` [CI] | Δ vs BF16 | `b / c` | `p` | HE tok ratio | Trunc GSM8K / HE |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| BF16 | `91.33` (`274`) [87.60, 94.02] | — | — | — | `1.000` | `42.68` (`70`) [35.37, 50.34] | — | — | — | `1.000` | `18 / 126` |
| **KroQ 2.0+Zipf** | `90.67` (`272`) [86.84, 93.46] | `-0.67` | `8 / 10` | `0.8145` | `1.024` | `42.68` (`70`) [35.37, 50.34] | `0.00` | `10 / 10` | `1.0000` | `1.038` | `19 / 124` |
| **KroQ 4.0** | `90.00` (`270`) [86.08, 92.91] | `-1.33` | `10 / 14` | `0.5413` | `0.833` | `41.46` (`68`) [34.20, 49.11] | `-1.22` | `15 / 17` | `0.8601` | `0.964` | `14 / 120` |
| **KroQ 3.0** | `88.33` (`265`) [84.21, 91.49] | `-3.00` | `8 / 17` | `0.1078` | `0.919` | `70.73*` (`116`) [63.36, 77.16] | `+28.05*` | `50 / 4` | `3.8e-11` | `0.388` | `21 / 35` |
| **KroQ 2.5** | `89.33` (`268`) [85.33, 92.34] | `-2.00` | `10 / 16` | `0.3269` | `1.160` | `60.98*` (`100`) [53.34, 68.11] | `+18.29*` | `43 / 13` | `7.3e-5` | `0.412` | `23 / 38` |

`*` **HumanEval truncation caveat (important):** Under the shared `max_tokens = 1024` cap, BF16 hits the length cap on `126/164` completions (producing truncated code / `SyntaxError`s), while KroQ 3.0 and 2.5 emit much shorter completions (`0.388×` and `0.412×` length) and hit the cap only `35/164` and `38/164` times. That apparent `+28 pp` jump is a **truncation-regime artifact**, NOT evidence that lower-bit quantization improves coding ability. Notice that `KroQ 2.0+Zipf` and `KroQ 4.0` preserve BF16's completion-length distribution (`1.038×` and `0.964×`) and match BF16's `pass@1` (`42.68%` and `41.46%`).

---

## 4. `Qwen4-35B-A3B` — Unhealed Uniform Baseline, Speed & Cross-Mode Audit

> **Status:** Current `Qwen4-35B-A3B` KroQ checkpoints (`4.0` and `3.0 bpw`) are **data-free uniform, unhealed** builds (prior to Fisher-MCKP + Dual Forward-KL healing). Healed checkpoints (`4.0 / 3.5 / 3.0 bpw`) are in progress (`TBD`).

### 4.1 Quality: 6-Domain PPL (`2,048` tokens/domain, `12,282` scored tokens)
Source: [`receipts/qwen4_quality_ppl.json`](receipts/qwen4_quality_ppl.json)

| Model | Disk (`GiB`) | Macro PPL | ΔNLL vs EXL3 fp16 ± CI95 | Top-1 agree | `wiki` | `code` | `math_stem` | `structured_json` | `multilingual` | `chat_instruct` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `EXL3 4.17` fp16 | `19.404` | **`2.5168`** | reference | — | `4.9972` | `1.0570` | `1.1925` | `1.7566` | `8.1793` | `2.8083` |
| `EXL3 4.17` auto | — | `2.5202` | `+0.001328 ± 0.003727` (NS) | `97.14%` | `5.0089` | `1.0579` | `1.1915` | `1.7523` | `8.2535` | `2.8058` |
| **KroQ 4.0** unhealed | `20.8974` | `2.5267` | `+0.003929 ± 0.007867` (NS) | `93.22%` | `5.0048` | `1.0611` | `1.2086` | `1.7542` | `8.2970` | `2.7856` |
| **KroQ 3.0** unhealed | `16.9838` | `2.5856` | `+0.026966 ± 0.011471` (sig. worse) | `89.74%` | `5.2585` | `1.0909` | `1.2535` | `1.7543` | `8.3652` | `2.8318` |

Additional matched checks: NIAH 8K and 32K PASS for all three; tool calling `2/2`, structured JSON `2/2`; QA suite `5/6` for all three (`EXL3 4.17` and `KroQ 4.0` fail `spanish_instr`; `KroQ 3.0` fails `logic_knights`).

### 4.2 Speed: Matched `1×` and `2× tp2` Pro B70 Matrix (`T=1.0, P=0.95, K=20, n=3`, KV `bf16`)

| Model | Disk (`GiB`) | 1× VRAM (`GiB`) | 1× `pp512` | 1× `pp2048` | 1× `pp4096` | 1× `tg128` | 2× tp2 `tg128` | 2× tp2 `C16` agg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXL3 4.17` | `19.404` | `18.48` | `7,421.56` | `11,105.88` | `11,203.87` | `134.37` | `158.20` | `767.68` |
| **KroQ 4.0** (unhealed) | `20.8974` | `18.12` | `4,585.93` | `6,933.15` | `7,505.28` | `113.94` | `119.80` | `408.50` |
| **KroQ 3.0** (unhealed) | `16.9838` | `14.22` | `5,100.22` | `7,253.23` | `7,770.36` | `106.77` | `112.86` | `378.86` |

**Honest runtime status:** In this MoE matrix, `EXL3 4.17` is currently faster than `KroQ 4.0` on single-stream decode (`134.37` vs `113.94 tok/s`, `-15.2%`), prefill (`11,105.9` vs `6,933.2 tok/s`), and `C=16` batched concurrency (`767.68` vs `408.50 tok/s`). KroQ 4.0 uses `-0.36 GiB` less active VRAM (`18.12` vs `18.48 GiB`) and is statistically tied on PPL (`+0.0039 ± 0.0079` NLL, NS), while KroQ 3.0 saves `-4.26 GiB` VRAM (`14.22 GiB`) at a `+0.027` NLL PPL cost (unhealed). Closing the MoE grouped-GEMM kernel throughput gap vs EXL3 is active engineering work.

### 4.3 Real Downstream Suite (Unhealed Checkpoints, Paired vs `EXL3 4.17`)
Source: [`receipts/qwen4_downstream.json`](receipts/qwen4_downstream.json)

| Task | `EXL3 4.17` acc `%` [CI] | KroQ 4.0 (default prefill) acc `%` [CI] | 4.0 Δ pp / `b,c` / `p` | KroQ 3.0 (default prefill) acc `%` [CI] | 3.0 Δ pp / `b,c` / `p` |
|---|---|---|---|---|---|
| **MMLU** (5-shot) | `72.20` (`722/1000`) [69.34, 74.89] | `67.00` (`670/1000`) [64.03, 69.84] | `-5.12` / `62,113` / **`1.42e-4`** (`n=997`) | `63.30` (`633/1000`) [60.27, 66.23] | `-8.93` / `77,166` / **`1.14e-8`** (`n=997`) |
| **ARC-C** (0-shot) | `93.60` (`468/500`) [91.10, 95.43] | `93.00` (`465/500`) [90.42, 94.92] | `0.00` / `8,8` / `1.000` (`n=497`) | `92.00` (`460/500`) [89.29, 94.07] | `-1.60` / `12,20` / `0.2153` |
| **GSM8K** (0-shot) | `97.00` (`291/300`) [94.40, 98.41] | `96.00` (`288/300`) [93.14, 97.70] | `-1.00` / `2,5` / `0.4531`; tok `1.028×` | `96.00` (`288/300`) [93.14, 97.70] | `-1.00` / `3,6` / `0.5078`; tok `1.160×` |
| **HumanEval** (`pass@1`) | `93.29` (`153/164`) [88.39, 96.21] | `95.73` (`157/164`) [91.45, 97.92] | `+2.44` / `7,3` / `0.3438`; tok `1.013×` | `92.07` (`151/164`) [86.91, 95.31] | `-1.22` / `5,7` / `0.7744`; tok `1.000×` |

### 4.4 Cross-Mode Prefill Parity Audit (Identical Weights)
Source: [`receipts/qwen4_crossmode_audit.json`](receipts/qwen4_crossmode_audit.json)

Checkpoint: `Qwen4-35B-A3B-KroQ-v1-4.0bpw` (unhealed). Probe: 40-item MMLU 5-shot (`ptok = 400..2000`, `seed = 42`):

| Comparison | Flips | Median `\|Δlp\|` | Max `\|Δlp\|` | 4-choice KL | Accuracy | Verdict |
|---|---|---:|---:|---|---|---|
| Default `INT8` prefill vs `FP16` prefill (`C=16`) | `6/40` (`15%`) | `1.0087` | `6.7162` | `0.0199` → `0.0053` (`3.75×` lower) | `23/40` → `25/40` (`+5.0 pp`) | **FAIL (P0 runtime prefill bug)** |
| Concurrency `C=1` vs `C=16` (default prefill) | `0/40` | `0.0000` | `0.0000` | — | — | **PASS (`40/40` bit-identical)** |
| Partial FP16-prefill MMLU sanity check (`700/1000` items, subject-ordered) | — | — | — | — | `508/700` (`72.57%`) | Partial, non-paired sanity check only |
| Full paired fixed-prefill MMLU `1,000` vs `EXL3 4.17` | — | — | — | — | **`TBD`** | Pending full paired re-run |

Because identical weights flip `6/40` answers (`max |Δlp| = 6.72`) solely when switching prefill dtype from `INT8` to `FP16`, the `-5.12 pp` MMLU drop in §4.3 is diagnosed as a runtime `INT8` prefill kernel bug rather than a format defect. Note that the `508/700` (`72.57%`) FP16-prefill check is an incomplete, subject-ordered subset and is **not** a paired 1,000-item comparison against EXL3 `722/1000`; the full paired 1,000-item fixed-prefill re-run is pending.

---

## 5. `Muse-Glimmer-1.5-30B` — Baseline Receipts & Pending KroQ Cells
Source: [`receipts/muse_exl3_baseline.json`](receipts/muse_exl3_baseline.json)

### 5.1 Measured Peer Baselines (`EXL3 4.0 bpw` & `FITQ 2.0 3.0 bpw`)

| Method / Tier | Disk (`GiB`) | `sealed6` Macro KL (`mnat`) | Med KL | Fidelity / Top-1 | ΔPPL (`%`) | 1× `pp2048` / `tg128` | 2× tp2 `tg128` / `C16` |
|---|---:|---:|---:|---|---:|---|---|
| `EXL3 4.0 bpw` | `18.7576` | **`8.1329`** (`[7.67, 8.62]`) | `2.0824` | `99.19%` / `96.90%` | `+0.46%` | `3,251.5` / `35.30` | `58.84` / `659.78` |
| `FITQ 2.0 3.0 bpw` | — | `40.5783` (A16) | `9.918` | `96.02%` / `93.30%` | `+2.85%` | — | — |

### 5.2 KroQ-v1 on `Muse-Glimmer-1.5-30B` — Pending

| Tier | Checkpoint export | `sealed6` KL / PPL | `1×` / `2×` Pro B70 speed | Real downstream | Status |
|---|---|---|---|---|---|
| **KroQ-v1 4.0 bpw** | `TBD` | `TBD` | `TBD` | `TBD` | Pending |
| **KroQ-v1 3.0 bpw** | `TBD` | `TBD` | `TBD` | `TBD` | Pending |

---

## 6. Pending Evaluations Summary
Source: [`receipts/pending_cells.json`](receipts/pending_cells.json)

| Queue | Pending items |
|---|---|
| **Qwen4 fixed-prefill re-run** | Paired 1,000-item fixed-prefill MMLU + full downstream suite for KroQ 4.0 / 3.0; KroQ 3.0 40-item cross-mode probe |
| **Large-model healed runs** | `Muse-Glimmer-1.5-30B` KroQ-v1 `4.0 / 3.0 bpw` (full matrix); `Qwen4-35B-A3B` healed KroQ-v1 `4.0 / 3.5 / 3.0 bpw` (Fisher-MCKP + Dual Forward-KL + Zipf) |
| **LFM3 remaining** | `LFM3-1.7B` `2.0 bpw` plain (non-Zipf) downstream suite; cross-mode prefill probes; secondary `sealed6` summary stats (`med_kl`, `fidelity`, `top1`, `ΔPPL`) for KroQ-v1 rows |
