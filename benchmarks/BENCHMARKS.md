# KroQ v1.0 Measured Benchmarks & Receipts

**Snapshot:** `2026-12-28` (LFM3 downstream summary last modified `2026-12-28 20:19:40 +01:00`; an active LFM3 evaluation process was still running the `2.0bpw-zipf` GSM8K task at snapshot time). Every number in this document is copied from a measured receipt under [`benchmarks/receipts/`](receipts/). No cell is projected or interpolated: pending measurements are explicitly marked **`TBD — H200 run in progress`** (R144) or **`TBD — R141`**.

---

## 0. Readiness & Provenance Table

| Model | Quality (`sealed6` or 6-domain PPL) | 1× / 2× Pro B70 speed | Real downstream | Cross-mode audit | Status |
|---|---|---|---|---|---|
| **LFM3-1.7B** (`4.0 / 3.0 / 2.5 / 2.0 / 2.0-zipf`) | **Measured** `sealed6` 49,104 tokens, 5 tiers | **Measured** wave4, 1× B70 | **Measured (partial)** BF16 + 4.0/3.0 all 4 tasks; 2.5 all 4 tasks; 2.0-zipf MMLU+ARC | Pending for LFM3 | Verified core; some pending cells |
| **Qwen4-35B-A3B** (unhealed `4.0 / 3.0`) | **Measured** 12,282-token 6-domain PPL vs EXL3 4.17 | **Measured** 1× + 2× tp2 decode/C16 | **Measured** all 4 tasks vs EXL3 4.17 (unhealed) | **INT8 prefill FAIL** -> FP16 prefill `508/700 = 72.57%` vs EXL3 `72.20%`; full 1,000 **`TBD — R141`** | Partial; healed checkpoints **`TBD — H200 run in progress`** |
| **Muse-Glimmer-1.5-30B** | EXL3 4.0 baseline **Measured** (`8.1329 mnat`); FITQ2 3.0 peer `40.5783 mnat` | EXL3 4.0 baseline **Measured**; KroQ **`TBD — H200 run in progress`** | **`TBD — H200 run in progress`** | Sentinels / tools pass baseline; KroQ pending | KroQ 4.0 / 3.0 **`TBD — H200 run in progress`** |

Receipt files:

| Receipt | Contents |
|---|---|
| `receipts/lfm3_sealed6_pareto.json` | LFM3 sealed6 + peer rows, size/GiB, eff_bpw basis, per-domain KL |
| `receipts/lfm3_b70_speed.json` | LFM3 1× B70 sampling speed + 5-tier WHOLE parity (`51,200` tokens, `ndiff = 0`) |
| `receipts/lfm3_downstream.json` | LFM3 BF16 vs KroQ tiers: accuracy, Wilson 95% CI, paired McNemar, token efficiency |
| `receipts/qwen4_quality_ppl.json` | Qwen4 6-domain PPL (12,282 scored tokens), per-domain PPL, ΔNLL + CI, VRAM/speed rows |
| `receipts/qwen4_downstream.json` | Qwen4 EXL3 4.17 vs unhealed KroQ 4.0/3.0 all 4 tasks + paired stats |
| `receipts/qwen4_crossmode_audit.json` | 40-item INT8-vs-FP16 prefill probe, C=1 vs C=16 parity, 700-item FP16 partial audit |
| `receipts/muse_exl3_baseline.json` | Muse EXL3 4.0 sealed6 + speed baseline; FITQ2 3.0 quality; KroQ placeholders |
| `receipts/pending_cells.json` | Exact unmeasured cells and owning work stream |

**Label conventions:**

- `1/8 bpw` linear `eff_bpw` uses non-embed linear parameters only; `total_eff_bpw` uses all file bytes. For LFM3 the tied BF16 embedding (`524.3 MB`) is stored on top of linear weights, so `2.0 bpw` linear is `4.14` total bpw and `2.0 bpw + Zipf` has **`4.14509` linear eff_bpw** at `892,022,522 B` (`0.8308 GiB`) total.
- Speed protocol (`1× Intel Arc Pro B70`, `bmg_g31`, 32 GB, 608 GB/s nominal): **real model-card sampling** `T = 1.0`, `P = 0.95`, `K = 20`, `n = 3` median after 1 warmup, KV `bf16`, `max_seq = 8192`. Greedy `T = 0` is used only for determinism / WHOLE-parity checks, never as a headline speed.
- Qwen4 quality is **6-domain PPL over `2,048` tokens/domain (`12,282` scored tokens)** against `EXL3 4.17 fp16`, not `sealed6` 49,104-token KL. Do not compare its absolute KL/PPL values with LFM3 `sealed6` mnat.

---

## 1. `LFM3-1.7B` — Exact Total-Bytes Table & `sealed6` Pareto

### 1.1 Exact Checkpoint Sizes (`KRQ1` / `KRZ1`)
source: `receipts/lfm3_sealed6_pareto.json`

| Tier / Format | Disk bytes | Size (`GiB`) | Linear `eff_bpw` | Total `eff_bpw` | `sealed6` macro KL (`mnat`) | Pre-heal KL (`mnat`) |
|---|---:|---:|---:|---:|---:|---:|
| BF16 base (teacher) | `3,457,635,448` | `3.2202` | `16.00000` | `16.000` | `0.0` | — |
| **KroQ-v1 4.0 bpw** | `1,261,943,940` | `1.1753` | `4.01987` | `5.84` | **`21.0410`** | `21.0410` |
| **KroQ-v1 3.0 bpw** | `1,078,344,484` | `1.0043` | `3.01815` | `4.99` | **`82.0261`** | `82.6775` |
| **KroQ-v1 2.5 bpw** | `986,544,644` | `0.9188` | `2.51729` | `4.565` | **`155.9037`** | `171.4375` |
| **KroQ-v1 2.0 bpw** | `894,745,092` | `0.8333` | `2.01643` | `4.14` | **`295.1854`** | `353.3305` |
| **KroQ-v1 2.0 bpw + Zipf-MCKP** | `892,022,522` | `0.8308` | **`4.14509`** | `4.128` | **`20.6798`** | `20.6798` |

### 1.2 Head-to-Head vs `EXL3-KFC` & `FITQ 2.0` (A16, post-heal where noted)

| Tier | Method | Linear `eff_bpw` | Size (`GiB`) | Macro KL (`mnat`) | Med KL (`mnat`) | Fidelity (`%`) | Top-1 (`%`) | ΔPPL (`%`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **4.0** | **KroQ-v1** | `4.01987` | `1.1753` (exact) | **`21.0410`** | — | — | — | — |
| 4.0 | `EXL3-KFC` | `4.01813` | `1.1742*` | `26.7464` | `11.201` | `97.36` | `92.96` | `+1.56` |
| 4.0 | `FITQ 2.0` | `4.01298` | `1.1733*` | `37.5955` | `16.049` | `96.31` | `91.72` | `+2.15` |
| 4.0 | `XeFITQ-v3.3b` | `4.01262` | `1.1732*` | `23.2207` | `9.948` | `97.70` | `93.47` | `+1.28` |
| 4.0 | `XeFITQ-v3.2` | `4.01264` | `1.1732*` | `24.4340` | `10.646` | `97.59` | `93.28` | `+1.26` |
| **3.0** | **KroQ-v1** | `3.01815` | `1.0043` (exact) | **`82.0261`** | — | — | — | — |
| 3.0 | `EXL3-KFC` | `3.01641` | `1.0032*` | `99.8009` | `43.176` | `90.50` | `86.91` | `+5.58` |
| 3.0 | `FITQ 2.0` | `3.01298` | `1.0026*` | `122.5997` | `55.254` | `88.46` | `85.42` | `+7.31` |
| 3.0 | `XeFITQ-v3.3b` | `3.01277` | `1.0026*` | `85.5741` | `37.615` | `91.80` | `87.79` | `+4.33` |
| **2.5** | **KroQ-v1** | `2.51729` | `0.9188` (exact) | **`155.9037`** | — | — | — | — |
| 2.5 | `EXL3-KFC` | `2.51555` | `0.9177*` | `208.4080` | `93.188` | `81.19` | `81.80` | `+14.37` |
| 2.5 | `FITQ 2.0` | `2.51298` | `0.9172*` | `240.7182` | `110.283` | `78.61` | `80.29` | `+17.03` |
| **2.0** | **KroQ-v1** | `2.01643` | `0.8333` (exact) | **`295.1854`** | — | — | — | — |
| 2.0 | `EXL3-KFC` | `2.01469` | `0.8322*` | `391.2985` | `187.850` | `67.62` | `75.26` | `+31.92` |
| 2.0 | `FITQ 2.0` | `2.01298` | `0.8319*` | `479.5576` | `240.287` | `61.91` | `72.64` | `+43.47` |
| 2.0 | `XeFITQ-v3.3b` | `2.01299` | `0.8319*` | `396.3320` | `193.355` | `67.28` | `74.80` | `+33.02` |
| **2.0** | **KroQ-v1 + Zipf** | `4.14509` | `0.8308` (exact) | **`20.6798`** | — | — | — | — |

`*` Peer sizes were never exported to `.safetensors`; they are formula estimates (`eff_bpw · 1,466,269,696 / 8 + 524.3 MB BF16 embed`) validated against actual KroQ exports within `<0.2%`. Exact `disk_bytes` are available only for the five KroQ-v1 rows (all measured).

**30/30 domain wins vs `EXL3-KFC`:** For all five KroQ tiers and all six domains, KroQ KL is strictly lower than `EXL3-KFC` at the matched tier (`5 × 6 = 30 / 30`). Macro KL reduction: `4.0: -21.3%`, `3.0: -17.8%`, `2.5: -25.2%`, `2.0: -24.6%`, `2.0-zipf vs EXL3 4.0: -22.7%` (and `-94.7%` vs EXL3 2.0 at iso total bytes).

### 1.3 Per-Domain `sealed6` KL (`mnat`, lower is better)

| Tier | Method | `wiki` | `code` | `math_stem` | `structured_json` | `multilingual` | `chat_instruct` |
|---|---|---:|---:|---:|---:|---:|---:|
| 4.0 | **KroQ-v1** | **`27.9888`** | **`16.8007`** | **`14.2790`** | **`16.0695`** | **`33.9714`** | **`17.1366`** |
| 4.0 | `EXL3-KFC` | `31.0568` | `23.6363` | `16.5966` | `21.1783` | `47.8397` | `20.1706` |
| 3.0 | **KroQ-v1** | **`104.5201`** | **`67.3635`** | **`53.2873`** | **`62.6068`** | **`134.8079`** | **`69.5712`** |
| 3.0 | `EXL3-KFC` | `115.7900` | `87.5534` | `59.5792` | `73.1935` | `181.1252` | `81.5643` |
| 2.5 | **KroQ-v1** | **`189.0684`** | **`126.2117`** | **`105.0387`** | **`123.5651`** | **`259.6687`** | **`131.8696`** |
| 2.5 | `EXL3-KFC` | `231.5591` | `175.0219` | `130.5404` | `154.8463` | `379.3500` | `179.1302` |
| 2.0 | **KroQ-v1** | **`345.7748`** | **`238.0258`** | **`195.7802`** | **`235.8514`** | **`492.2687`** | **`263.4116`** |
| 2.0 | `EXL3-KFC` | `416.8386` | `331.5856` | `252.8268` | `289.2436` | `713.3305` | `343.9658` |
| 2.0-zipf | **KroQ-v1 + Zipf** | **`25.8780`** | **`17.1372`** | **`12.9236`** | **`15.8590`** | **`35.4040`** | **`16.8767`** |
| 2.0-zipf | `EXL3-KFC` @ 4.0 (size peer) | `31.0568` | `23.6363` | `16.5966` | `21.1783` | `47.8397` | `20.1706` |

### 1.4 Separated 3-Domain `pareto_v2` Harness (NOT comparable to `sealed6`)

`pareto_v2` uses 3 domains (`prose`, `code`, `math`), `510` tokens/domain, FP16-cached teacher logits. Absolute mnat values differ from `sealed6` by `6–20×`; never plot on the `sealed6` axis.

| Format | `eff_bpw` | A16 macro (`mnat`) | A8 macro (`mnat`) |
|---|---:|---:|---:|
| `INT4 W4A8 G256 RTN` | `4.125` | `511.839` | `542.147` |
| `MXFP4` | `4.25` | `557.335` | `601.118` |
| `MXFP4-H128` | `4.25031` | `545.339` | `557.31` |
| `NVFP4` | `4.50001` | `261.12` | `310.267` |
| `NVFP4-H128` | `4.50031` | `373.761` | `385.932` |
| `XeFITQ-KFC fq4` | `4.01293` | `161.102` | `161.363` |
| `XeFITQ-KFC fq4 o_proj rot128` | `4.01346` | `152.501` | `156.604` |

---

## 2. `LFM3-1.7B` — `1× Intel Arc Pro B70` Speed & WHOLE Parity
source: `receipts/lfm3_b70_speed.json`

### 2.1 Sampling Speed (`T = 1.0, P = 0.95, K = 20, n = 3` median, KV `bf16`, `max_seq = 8192`)

| Model / Tier | Weight GB (decimal) | `pp512` tok/s | `pp2048` tok/s | `tg512` tok/s | Peak VRAM (MiB) | Effective BW (`GB/s`) | `%` of 608 GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 base | `3.458` | `16,251.4` | `21,785.0` | `137.97` | `3,665.9` | `477.05` | `78.46%` |
| **KroQ-v1 4.0 bpw** | `1.262` | `18,114.1` | `25,008.4` | `222.51` | `1,638.4` | `280.77` | `46.18%` |
| **KroQ-v1 3.0 bpw** | `1.078` | `18,367.0` | `24,917.8` | `242.66` | `1,464.3` | `261.65` | `43.03%` |
| **KroQ-v1 2.5 bpw** | `0.986` | `18,663.4` | `25,365.2` | `245.98` | `1,372.2` | `242.64` | `39.91%` |
| **KroQ-v1 2.0 bpw** | `0.895` | `18,422.1` | `25,253.0` | `250.49` | `1,290.2` | `224.10` | `36.86%` |
| **KroQ-v1 2.0 bpw + Zipf** | `0.892` | `18,335.1` | `25,094.1` | `233.38` | `1,290.2` | `208.16` | `34.24%` |

Observed deltas vs BF16 on this harness: KroQ 4.0 decode `+61.3%` (`222.51` vs `137.97 tok/s`) at `-55.3%` peak VRAM (`1,638.4` vs `3,665.9 MiB`); KroQ 2.0 decode `+81.6%` (`250.49` vs `137.97 tok/s`).

### 2.2 WHOLE-Sequence Deterministic Parity (Greedy, `max_tokens = 512`)

`20` prompts per tier (`5` prompt groups, including tile-boundary offsets `0/1/7/15`), `512` tokens max per prompt, `10,240` tokens/tier, `51,200` tokens across all five tiers. Axes: `graph_run1 == graph_run2 == eager`, compared on `content`, `reasoning_content`, `completion_tokens`, `finish_reason`, and `cached_tokens == 0`.

| Tier | Graph vs Graph cases | Graph vs Eager cases | Token `ndiff` | Graph tok/s | Eager tok/s |
|---|---:|---:|---:|---:|---:|
| `4.0 bpw` | `20/20` | `20/20` | `0 / 10,240` | `224.05` | `211.95` |
| `3.0 bpw` | `20/20` | `20/20` | `0 / 10,240` | `242.10` | `228.33` |
| `2.5 bpw` | `20/20` | `20/20` | `0 / 10,240` | `246.97` | `233.18` |
| `2.0 bpw` | `20/20` | `20/20` | `0 / 10,240` | `251.39` | `238.28` |
| `2.0 bpw + Zipf` | `20/20` | `20/20` | `0 / 10,240` | `237.10` | `221.00` |

**Overall:** `5/5` tiers pass, `100/100` prompts identical, **`0` token differences across `51,200` tokens** (`eos_stop_count = 0`, `length_cap_count = 20` per tier, so parity is tested at the `512`-token cap; no `ndiff=0/64` short stubs).

---

## 3. `LFM3-1.7B` — Real Downstream Suite (Paired vs BF16)
source: `receipts/lfm3_downstream.json`

Protocol: seed `42`, server `--no-auto --no-vision --max-seq 8192 --max-concurrent 1` (default BF16 KV; LFM3 rejects `--kv-quant` and `C > 1`). MMLU/ARC-C use `/v1/completions` greedy `max_tokens = 1` because this build omits `sampler.logprobs(sp)`; greedy top-1 equals argmax over choice logprobs whenever the emitted token is a valid letter. GSM8K/HumanEval use default chat generation, thinking off, `gsm8k_max_tokens = 2048`, `humaneval_max_tokens = 1024`, `bwrap` sandbox.

### 3.1 BF16 Baseline vs KroQ-v1 4.0 bpw — All Four Tasks

| Task | `n` | BF16 acc (`%`) [Wilson 95% CI] | KroQ 4.0 acc (`%`) [Wilson 95% CI] | Δ acc (pp) | Paired `b / c` | Exact McNemar `p` | Token ratio (`ct` mean) | `tokens/correct` ratio |
|---|---:|---|---|---:|---|---:|---:|---:|
| **MMLU** (5-shot) | `1,000` | `51.7` (`517`) [48.60, 54.78] | `51.5` (`515`) [48.40, 54.59] | `-0.20` | `39 / 41` | `0.9111` | `1.000` | — |
| **ARC-C** (0-shot) | `500` | `68.2` (`341`) [63.99, 72.13] | `66.8` (`334`) [62.56, 70.79] | `-1.40` | `16 / 23` | `0.3368` | `1.000` | — |
| **GSM8K** (0-shot) | `300` | `91.33` (`274`) [87.60, 94.02] | `90.00` (`270`) [86.08, 92.91] | `-1.33` | `10 / 14` | `0.5413` | `0.8328` (`450.24 -> 374.98`) | `0.8452` (`492.97 -> 416.65`) |
| **HumanEval** (`pass@1`) | `164` | `42.68` (`70`) [35.37, 50.34] | `41.46` (`68`) [34.20, 49.11] | `-1.22` | `15 / 17` | `0.8601` | `0.9635` (`893.31 -> 860.74`) | `0.9919` (`2092.90 -> 2075.90`) |

All four paired tests are **not significant** (`p >= 0.05`). Truncation (`finish_reason = length`): GSM8K `18` BF16 vs `14` KroQ 4.0; HumanEval `126` BF16 vs `120` KroQ 4.0 — HumanEval pass@1 is measured under the same `1024`-token cap on both sides.

### 3.2 MMLU 1,000 and ARC-C 500 Across All Five Tiers

| Tier | `sealed6` KL (`mnat`) | MMLU 1000 acc `%` [CI] | Δ vs BF16 (pp) | `b / c` | `p` | ARC-C 500 acc `%` [CI] | Δ vs BF16 (pp) | `b / c` | `p` |
|---|---:|---|---:|---|---:|---|---:|---|---:|
| BF16 | `0.0` | `51.7` (`517`) [48.60, 54.78] | — | — | — | `68.2` (`341`) [63.99, 72.13] | — | — | — |
| **KroQ 4.0** | `21.0410` | `51.5` (`515`) [48.40, 54.59] | `-0.20` | `39 / 41` | `0.9111` | `66.8` (`334`) [62.56, 70.79] | `-1.40` | `16 / 23` | `0.3368` |
| **KroQ 3.0** | `82.0261` | `52.9` (`529`) [49.80, 55.98] | `+1.20` | `64 / 52` | `0.3071` | `65.0` (`325`) [60.72, 69.05] | `-3.20` | `24 / 40` | `0.05994` |
| **KroQ 2.5** | `155.9037` | `49.7` (`497`) [46.61, 52.79] | `-2.00` | `70 / 90` | `0.1328` | `61.4` (`307`) [57.06, 65.56] | `-6.80` | `28 / 62` | **`0.0004379`** |
| **KroQ 2.0-zipf** | `20.6798` | `51.8` (`518`) [48.70, 54.88] | `+0.10` | `33 / 32` | `1.0000` | `67.8` (`339`) [63.58, 71.75] | `-0.40` | `15 / 17` | `0.8601` |

- `KroQ 2.0-zipf` is **`4.14509` linear `eff_bpw`** (`0.8308 GiB` / `892,022,522 B` total), not a `2.0` linear rate. Its MMLU/ARC-C are statistically tied with BF16.
- `KroQ 2.5` ARC-C `-6.80 pp` is the only significant downstream regression (`p = 0.0004379`); cross-mode parity probe for LFM3 is still pending, so do not attribute the cause yet.
- `KroQ 3.0` ARC-C `p = 0.05994` is borderline non-significant at `0.05`.

### 3.3 KroQ 3.0 and 2.5 — Completed GSM8K 300 / HumanEval 164

| Tier | GSM8K acc `%` [CI] | Δ vs BF16 | `b / c` | `p` | GSM8K tok ratio | HumanEval `pass@1` `%` [CI] | Δ vs BF16 | `b / c` | `p` | HumanEval tok ratio | Trunc GSM8K / HE |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| BF16 | `91.33` (`274/300`) [87.60, 94.02] | — | — | — | `1.000` | `42.68` (`70/164`) [35.37, 50.34] | — | — | — | `1.000` | `18 / 126` |
| **KroQ 4.0** | `90.00` (`270/300`) [86.08, 92.91] | `-1.33` | `10 / 14` | `0.5413` | `0.8328` | `41.46` (`68/164`) [34.20, 49.11] | `-1.22` | `15 / 17` | `0.8601` | `0.9635` | `14 / 120` |
| **KroQ 3.0** | `88.33` (`265/300`) [84.21, 91.49] | `-3.00` | `8 / 17` | `0.1078` | `0.9188` | `70.73` (`116/164`) [63.36, 77.16] | **`+28.05`** | `50 / 4` | **`3.803e-11`** | `0.3875` | `21 / 35` |
| **KroQ 2.5** | `89.33` (`268/300`) [85.33, 92.34] | `-2.00` | `10 / 16` | `0.3269` | `1.1601` | `60.98` (`100/164`) [53.34, 68.11] | **`+18.29`** | `43 / 13` | **`7.333e-5`** | `0.4117` | `23 / 38` |

**HumanEval caveat:** BF16 hits the `1024`-token cap on `126/164` completions, while KroQ 3.0 and 2.5 hit it on `35/164` and `38/164`; the higher pass@1 with fewer truncated completions reflects real measured generation under the shared cap, but the truncation asymmetry means this is not an apples-to-apples "coding ability" claim. Report `tokens_per_correct` and truncation counts alongside pass@1.

### 3.4 LFM3 Pending Downstream Cells

- KroQ `2.0 bpw + Zipf`: GSM8K 300 and HumanEval 164 were still running / not complete at snapshot (`TBD` at snapshot; MMLU `518/1000 = 51.8%`, ARC-C `339/500 = 67.8%` measured).
- KroQ `2.0 bpw` plain: all four tasks not yet run.
- Cross-mode INT8-vs-FP16 prefill and `C = 1` vs `C = 16` probes for all LFM3 tiers: pending.

---

## 4. `Qwen4-35B-A3B` — Quality, Speed, Downstream & Cross-Mode Audit

Status: current `KroQ 4.0` and `3.0` checkpoints are **data-free uniform, unhealed**. Healed checkpoints (`4.0 / 3.5 / 3.0` with Fisher-MCKP + Dual Forward-KL heal + Zipf) are **`TBD — H200 run in progress`** (R144).

### 4.1 Quality: 6-Domain PPL (2,048 tokens/domain, 12,282 scored tokens)
source: `receipts/qwen4_quality_ppl.json`

| Model | Disk (`GiB`) | Macro PPL | ΔNLL vs EXL3 fp16 ± CI95 | Top-1 agree | `wiki` | `code` | `math_stem` | `structured_json` | `multilingual` | `chat_instruct` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `EXL3 4.17` fp16 | `19.404` | **`2.5168`** | reference | — | `4.9972` | `1.0570` | `1.1925` | `1.7566` | `8.1793` | `2.8083` |
| `EXL3 4.17` auto | — | `2.5202` | `+0.001328 ± 0.003727` (NS) | `97.14%` | `5.0089` | `1.0579` | `1.1915` | `1.7523` | `8.2535` | `2.8058` |
| **KroQ 4.0** unhealed | `20.8974` | `2.5267` | `+0.003929 ± 0.007867` (NS) | `93.22%` | `5.0048` | `1.0611` | `1.2086` | `1.7542` | `8.2970` | `2.7856` |
| **KroQ 3.0** unhealed | `16.9838` | `2.5856` | `+0.026966 ± 0.011471` (significant worse) | `89.74%` | `5.2585` | `1.0909` | `1.2535` | `1.7543` | `8.3652` | `2.8318` |

Additional matched quality checks (from master receipt): NIAH 8K and 32K PASS for all three; tools `2/2`, structured JSON `2/2`; QA suite `5/6` for all three (EXL3 4.17 and KroQ 4.0 fail `spanish_instr`; KroQ 3.0 fails `logic_knights`). There is **no Qwen4 `sealed6` 49,104-token FP64 KL** yet; do not present this PPL table as `mnat`.

### 4.2 Speed: Matched `1×` and `2× tp2` Pro B70 Matrix (`T=1.0, P=0.95, K=20, n=3`, KV `bf16`)

| Model | Disk (`GiB`) | 1× VRAM (`GiB`) | 1× `pp512` | 1× `pp2048` | 1× `pp4096` | 1× `tg128` | 2× tp2 `tg128` | 2× tp2 `C16` agg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXL3 4.17` | `19.404` | `18.48` | `7,421.56` | `11,105.88` | `11,203.87` | `134.37` | `158.20` | `767.68` |
| **KroQ 4.0** | `20.8974` | `18.12` | `4,585.93` | `6,933.15` | `7,505.28` | `113.94` | `119.80` | `408.50` |
| **KroQ 3.0** | `16.9838` | `14.22` | `5.10022e3` | `7,253.23` | `7,770.36` | `106.77` | `112.86` | `378.86` |

(`5.10022e3` is rounded to `5,100` where integer formatting is used; receipts carry the exact float.) Observations: KroQ 4.0 is statistically tied with EXL3 on PPL while using `-0.36 GiB` less allocated VRAM in the matched run, but its disk shards are larger (`20.8974` vs `19.404 GiB`). KroQ 3.0 is `16.9838 GiB` disk / `14.22 GiB` alloc (`-4.26 GiB` vs EXL3) at a significant `+0.027` NLL PPL delta. EXL3 is faster on decode and concurrency in this matrix; this is reported honestly.

### 4.3 Real Downstream Suite (Unhealed Checkpoints, Paired vs `EXL3 4.17`)
source: `receipts/qwen4_downstream.json`

| Task | `EXL3 4.17` acc `%` [CI] | KroQ 4.0 acc `%` [CI] | 4.0 Δ pp / `b,c` / `p` | KroQ 3.0 acc `%` [CI] | 3.0 Δ pp / `b,c` / `p` |
|---|---|---|---|---|---|
| **MMLU** (5-shot) | `72.2` (`722/1000`) [69.34, 74.89] (2 errors) | `67.0` (`670/1000`) [64.03, 69.84] (1 error) | `-5.12` / `62,113` / **`1.422e-4`** (paired n=997) | `63.3` (`633/1000`) [60.27, 66.23] (1 error) | `-8.93` / `77,166` / **`1.143e-8`** (paired n=997) |
| **ARC-C** (0-shot) | `93.6` (`468/500`) [91.10, 95.43] | `93.0` (`465/500`) [90.42, 94.92] (3 errors) | `0.00` / `8,8` / `1.000` (paired n=497) | `92.0` (`460/500`) [89.29, 94.07] | `-1.60` / `12,20` / `0.2153` |
| **GSM8K** (0-shot) | `97.0` (`291/300`) [94.40, 98.41], ct `233.02`, tpc `240.23` | `96.0` (`288/300`) [93.14, 97.70], ct `239.49`, tpc `249.47` | `-1.00` / `2,5` / `0.4531`; token ratio `1.0278` | `96.0` (`288/300`) [93.14, 97.70], ct `270.21`, tpc `281.47` | `-1.00` / `3,6` / `0.5078`; token ratio `1.1596` |
| **HumanEval** (`pass@1`) | `93.29` (`153/164`) [88.39, 96.21], ct `208.70`, tpc `223.70` | `95.73` (`157/164`) [91.45, 97.92], ct `211.49`, tpc `220.92` | `+2.44` / `7,3` / `0.3438`; token ratio `1.0134` | `92.07` (`151/164`) [86.91, 95.31], ct `208.62`, tpc `226.58` | `-1.22` / `5,7` / `0.7744`; token ratio `0.9996` |

**Critical interpretation:** The `-5.12 pp` MMLU gap of unhealed KroQ 4.0 on default prefill was traced by the cross-mode probe to a default `INT8` prefill kernel bug, **not** the quantization format (see §4.4). Do not interpret this table as the final healed or fixed-prefill KroQ quality.

### 4.4 Cross-Mode Prefill Parity Audit (Same Weights)
source: `receipts/qwen4_crossmode_audit.json`

Checkpoint: `Qwen4-35B-A3B-KroQ-v1-4.0bpw` (data-free uniform, unhealed). Probe: 40-item MMLU 5-shot, long prompts `ptok = 400..2000`, `seed = 42`.

| Comparison | Flips | Median `\|Δlp\|` | Max `\|Δlp\|` | 4-choice KL | Accuracy | Verdict |
|---|---|---:|---:|---|---|---|
| Default `INT8` prefill vs `FP16` prefill (`C=16`) | `6/40` (`15%`) | `1.0087` | `6.7162` | `0.0199` -> `0.0053` (`3.75×` lower on FP16) | `23/40` -> `25/40` (`+5.0 pp`) | **FAIL (P0 cross-mode kernel bug)** |
| Concurrency `C=1` vs `C=16` (same default prefill) | `0/40` | `0.0000` | `0.0000` | — | — | **PASS (`40/40` bit-identical)** |
| `FP16` prefill probe vs `EXL3` reference | — | — | — | — | `25/40` vs `23/40` | Consistent with EXL3 |
| Partial fixed-prefill MMLU audit (FP16 prefill) | — | — | — | — | **`508/700 = 72.57%`** vs EXL3 `72.20%` | Partial (700 items) |
| Full fixed-prefill MMLU 1,000 | — | — | — | — | **`TBD — R141`** | Pending kernel fix + rerun |

Hard-fail gate: any `median |Δlp| > 0.05`, `max |Δlp| > 0.5`, or `median 4-choice KL > 0.02` on identical weights is a P0 kernel/runtime bug; fix the kernel, do not blame the quant. Qwen4 KroQ `3.0 bpw` cross-mode probe and fixed-prefill MMLU 1,000 are **`TBD — R141`**.

---

## 5. `Muse-Glimmer-1.5-30B` — Baseline Receipts & Pending KroQ Cells
source: `receipts/muse_exl3_baseline.json`

### 5.1 Measured Baseline: `EXL3 4.0 bpw` (`1×` / `2×` Pro B70)

| Metric | Value |
|---|---|
| Disk size | `18.7576 GiB` (`20,140,791,866 B` per local inventory) |
| `sealed6` macro KL | **`8.1329 mnat`** (CI95 `[7.6711, 8.6174]`), median `2.0824`, p95 `30.4033`, p99 `95.5653`, reverse KL `8.2417` |
| Fidelity / Top-1 / Top-5 | `99.190%` / `96.9005%` / `99.9715%` |
| Flips `p>=0.90` / `m>0.25` / `m>2.0` | `0.00611%` / `0.57225%` / `0.01222%` |
| Teacher / quant PPL | `3.75801` / `3.77548` (`ΔPPL +0.4649%`) |
| Per-domain KL (`mnat`) | `wiki 13.6622` · `code 6.8661` · `math_stem 4.5410` · `structured_json 4.3679` · `multilingual 15.6028` · `chat_instruct 3.7572` |
| Speed `1×` (`T=1.0,P=0.95,K=20,n=3`, KV `bf16`) | `pp512 2,259.87` · `pp2048 3,251.54` · `pp4096 3,320.11` · `tg128 35.30` tok/s |
| Speed `2× tp2` | `tg128 58.84` tok/s · `C16 659.78` agg tok/s |
| VRAM (`1×`) | `20.46 GiB` |

### 5.2 Measured Peer Quality (No Speed / No Local Checkpoint): `FITQ 2.0` 3.0 bpw

`sealed6` macro KL **`40.5783 mnat`** (A16; A8 `41.1172`), median `9.918`, PPL `3.86522` vs teacher `3.75801` (`ΔPPL +2.85%`), Top-1 `93.30%`, Fidelity `96.02%`. Per-domain (`mnat`): `wiki 66.4482`, `code 36.2944`, `math_stem 19.0320`, `structured_json 21.6453`, `multilingual 79.5997`, `chat_instruct 20.4499`.

### 5.3 KroQ-v1 on `Muse-Glimmer-1.5-30B` — All Cells Pending

| Tier | Checkpoint export | `sealed6` KL / PPL | `1×` / `2×` Pro B70 speed | Real downstream | Status |
|---|---|---|---|---|---|
| **KroQ-v1 4.0 bpw** | `TBD — H200 run in progress` | `TBD — H200 run in progress` | `TBD — H200 run in progress` | `TBD — H200 run in progress` | Pending R144 |
| **KroQ-v1 3.0 bpw** | `TBD — H200 run in progress` | `TBD — H200 run in progress` | `TBD — H200 run in progress` | `TBD — H200 run in progress` | Pending R144 |

---

## 6. Pending Cells Waiting for R141 & R144

| Work stream | Item | Current state |
|---|---|---|
| **R141** (Qwen4 fixed prefill) | KroQ 4.0 fixed-prefill MMLU 1,000 (5-shot) paired vs EXL3 4.17 | Partial FP16-prefill audit already `508/700 = 72.57%` vs EXL3 `72.20%`; full 1,000 **`TBD`** |
| **R141** | KroQ 3.0 cross-mode INT8-vs-FP16 prefill probe (40 items) and fixed-prefill MMLU 1,000 | `TBD` |
| **R141** | KroQ 4.0 / 3.0 fixed-prefill fast trend re-run (ARC-C 500, GSM8K 300, HumanEval 164) | `TBD` |
| **R144** (H200) | `Muse-30B` KroQ-v1 4.0 bpw checkpoint, sealed6, speed, downstream | **`TBD — H200 run in progress`** |
| **R144** (H200) | `Muse-30B` KroQ-v1 3.0 bpw checkpoint, sealed6, speed, downstream | **`TBD — H200 run in progress`** |
| **R144** (H200) | `Qwen4-35B-A3B` healed KroQ-v1 4.0 / 3.5 / 3.0 bpw checkpoint, quality, downstream, speed | **`TBD — H200 run in progress`** |
| Other | LFM3 2.0bpw-zipf GSM8K / HumanEval; LFM3 2.0bpw plain downstream; LFM3 cross-mode probes | Pending / running at snapshot |
| Other | LFM3 2.0 bpw full-model sealed6 (coarse predecessor v3.3b baseline `396.332 mnat` only) | Pending |
