# KroQ v1.0 Evaluation Methodology

This document defines how KroQ quality is measured and why **KLD alone is never accepted as a quality verdict**. It covers the frozen 6-domain `sealed6` KL suite, the real downstream task runner, the cross-mode prefill parity gate, and the honest accounting rules used in [`benchmarks/BENCHMARKS.md`](../benchmarks/BENCHMARKS.md).

---

## 1. Principle: Anti-KLD-Only

Six-domain KL is a fast screening signal. It correlates with quality but cannot replace task accuracy: a quantizer or kernel can look clean on KL and still lose task accuracy, or vice versa. Every publication-tier quality claim therefore requires:

1. `sealed6` 6-domain KL / ΔPPL / Top-1 with confidence intervals (screening).
2. Real downstream tasks (`MMLU`, `ARC-Challenge`, `GSM8K`, `HumanEval`) with **paired per-item comparison**, **Wilson 95% CI**, **exact paired two-sided McNemar `p`**, and **Token Efficiency**.
3. A **Cross-Mode Prefill Parity Audit** on the exact same checkpoint before attributing any task regression to quantization.

---

## 2. `sealed6` Six-Domain KL Methodology

### 2.1 Corpus & Scoring

| Property | Value |
|---|---|
| Domains | `wiki`, `code`, `math_stem`, `structured_json`, `multilingual`, `chat_instruct` |
| Evaluation shape | `6 domains × 4 docs × 2,048 tokens = 49,152` input tokens |
| Scored positions | `pos >= 1` (`49,104` scored tokens; position 0 recorded separately) |
| Batch size | `1` (strict single-document streaming) |
| Reference teacher | Unquantized BF16 checkpoint (BF16 logits; quant logits compared in FP32/FP64) |
| Metric accumulation | Full-vocabulary FP64 forward KL `KL(p_teacher || p_quant)` |
| Attention / activation mode | `a16` (weight-only parity) by default; `a8` reported separately |

For each token position, the forward KL is computed over the full vocabulary in FP64:

```text
KL_token = sum_v p_teacher(v) * log(p_teacher(v) / p_quant(v))
```

- **Macro mean KL (`mnat`):** unweighted mean of the six domain mean KLs, in millinats (`1 mnat = 10^-3 nats`). Lower is better.
- **Median KL (`mnat`):** median token KL across the evaluation set.
- **QuantMark / Fidelity (`%`):** `100 * exp(-macro_mean_kl_nats)`. Plain language: `100%` means identical to the teacher; `97%` means the average token cross-entropy penalty is about `0.03` nats.
- **Top-1 (`%`) / Top-5 (`%`):** fraction of positions where the quantized model's highest / top-5 logits contain the teacher argmax.
- **Flips:** count of positions where the quantized argmax differs and the teacher top probability passes a threshold (`p >= 0.90` high-confidence flips, or margin `m > 0.25` / `m > 2.00` nats).
- **ΔPPL (`%`):** relative perplexity change of the quantized model versus the teacher on the same tokens.
- **Reverse KL (`mnat`):** reported for distribution coverage diagnostics (`KL(p_quant || p_teacher)`).

### 2.2 Circular Block Bootstrap 95% CI

Token-level KL values are correlated within documents. Confidence intervals use an exact FP64 **circular block bootstrap**:

- block length `blk = 32`, `n_boot = 2,000` resamples, `seed = 1234`;
- exact circular wrapping with a truncated final block so 100% of tokens are covered;
- chunked resampling keeps extra peak RAM below `60 MiB` even for `49,104`-token sequences.

### 2.3 Activation Parity Modes

- **`a16`:** weight-only parity; activations stay high precision (reference mode for weight-format comparisons).
- **`a8`:** dynamic INT8 activation fake-quant matching runtime parity, either `row`-granularity or `block128`-granularity (FP16 scale, clamp `[-127, 127]`, RNE rounding). Report `a8` alongside `a16` when the serving path uses `s8 x s8` prefill or `k8v4` KV.

### 2.4 Calibration Disjointness

`sealed6` evaluation tokens come from the `eval` split (`4 × 2,048` per domain). Calibration (`12 × 512` per domain) and healing (`4 × 512` per domain) splits are verified to share **zero 6-grams** with `eval` and with each other. See [`docs/CALIBRATION_GUIDE.md`](CALIBRATION_GUIDE.md).

### 2.5 Harness Warning

Absolute KL values are **not comparable across different harnesses**. For example:

- LFM3 `sealed6` = 6 domains, `49,104` scored tokens, full-vocab FP64 forward KL.
- Qwen4 quality receipts = 6-domain macro PPL over `2,048` tokens/domain (`12,282` scored tokens) against `EXL3 4.17` (no local BF16 baseline); do not plot its absolute values on a `sealed6 mnat` axis.
- Historical 3-domain `pareto_v2` rows use `510` tokens/domain with FP16-cached teacher logits and differ by an order of magnitude in absolute mnat; they are kept separate and never mixed into the main table.

---

## 3. Real Downstream Task Suite

The standard-library-only runner is [`eval/run_downstream_bench.py`](../eval/run_downstream_bench.py); dataset preparation is [`eval/prepare_datasets.py`](../eval/prepare_datasets.py).

### 3.1 Datasets (Canonical Counts)

| Task | Source | Canonical rows | Protocol |
|---|---|---:|---|
| **MMLU** | `cais/mmlu`, config `all` | Test `14,042` (+ dev `285` = 57 subjects × 5) | 5-shot by default using each subject's 5 dev examples; logprob choice scoring over `A..D`; prompt ends `Answer:` |
| **ARC-Challenge** | `allenai/ai2_arc`, config `ARC-Challenge` | Test `1,172` | 0-shot; normalized options `A..E`; logprob choice scoring |
| **GSM8K** | `openai/gsm8k`, config `main` | Test `1,319` | 0-shot greedy generation, thinking off by default, `max_tokens=2048`; final number via last `####`, then `\boxed{...}`, then last number; `Decimal` numeric comparison (relative tolerance `1e-6`) |
| **HumanEval** | `openai/openai_humaneval` | Test `164` (full) | 0-shot greedy generation, thinking off by default, `max_tokens=1024`; code extracted from fenced `python` block or `def entry_point`; unit tests run in `bubblewrap` sandbox; `pass@1` |

- Dataset preparation downloads tiny raw parquet files (`~4.1 MiB` total), normalizes them to canonical JSONL, writes `datasets/manifest.json` with source URLs, row counts, and SHA-256 hashes, and asserts exact counts (`14,042` / `285` / `1,319` / `1,172` / `164`).
- Prompt templates and protocol fields are written into every result JSON as a protocol fingerprint; `--resume` refuses to continue under a changed fingerprint.

### 3.2 Server HTTP / Logprob Contract

The runner targets any OpenAI-compatible HTTP inference endpoint (e.g. `xe-serve`, `vLLM`, `llama-server`). Key contract conventions baked into the scorer:

- `echo: true` is rejected on `/v1/completions` (HTTP 400); choice scoring uses `max_tokens: 1`, `temperature: 0`, `logprobs: 20`.
- **Greedy `max_tokens = 1` choice protocol (used by the `LFM3-1.7B` downstream receipt):** when the runtime snapshot omits sampler logprobs, MMLU and ARC-C are scored with `/v1/completions` greedy decoding at `max_tokens = 1`, `temperature = 0`, and the emitted single-token completion is matched to the gold answer letter (`0` non-letter items). Receipts record `scoring_mode: "completions_greedy_max_tokens_1"` on those tasks. This is a single-token greedy accuracy check, not logprob/KL scoring; do not compare its logit margins to logprob-based runs.
- `max_tokens: 0` is rejected everywhere.
- `/v1/chat/completions` requires `logprobs` boolean and `top_logprobs` integer `0..20`; the default scoring endpoint is `chat` with `chat_template_kwargs: {"enable_thinking": false}` so reasoning models emit the answer token directly.
- Logprobs are exact log-softmax over the full vocabulary from raw logits, unaffected by sampling temperature/top-k/top-p.
- Letter choices sum logprobs over single-token variants whose normalized text matches each label (`" A"` / `"A"` / `"▁A"` handled via log-sum-exp). Missing labels below the top-20 cutoff are tracked; the fallback floor sits below every reported top-20 logprob and letter accuracy is unaffected whenever at least one choice label is in the top 20.
- Special/control tokens are skipped by the output callback; a 1-token greedy request can return an empty logprobs record if the first token is a special tag (avoided by thinking-off chat scoring).
- Muse batching with `--max-concurrent > 1` rejects logprobs (HTTP 400): run MMLU/ARC-C against Muse at concurrency 1, or GSM8K/HumanEval at higher concurrency.

### 3.3 HumanEval Sandbox

Every generated HumanEval candidate is executed in a locked `bubblewrap` sandbox:

- read-only host root; writable tmpfs over sensitive directories;
- network namespace disabled (`--unshare-net`); PID / IPC / UTS namespaces; `--die-with-parent`;
- cleared environment; `RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`, `RLIMIT_CORE` set;
- `10 s` wall timeout per task; failure taxonomy recorded (`AssertionError`, `SyntaxError`, `IndentationError`, `NameError`, `Timeout`, etc.).

### 3.4 Fast Trend Before Full Sweeps

Before spending hours on full `14,042`-item MMLU or cloud credits, run the high-signal trend (about 12–18 min on a small model):

| Task | Items | Protocol |
|---|---:|---|
| MMLU | `1,000` | 5-shot, logprob letter scoring |
| ARC-Challenge | `500` | 0-shot, logprob letter scoring |
| GSM8K | `300` | 0-shot greedy generation + numeric compare |
| HumanEval | `164` | Full HumanEval, `pass@1` in sandbox |

Use deterministic sampling (`seed = 42`, order by subject so the server prefix cache can reuse each subject's 5-shot prompt) and pair every candidate against the same-family reference (`BF16` or `EXL3`).

### 3.5 Commands (CPU Self-Test & Live Run)

```bash
# CPU-only self-test (34 checks, zero GPU, no server):
python3 eval/run_downstream_bench.py --self-test

# Prepare/verify datasets (network only on first download):
python3 eval/prepare_datasets.py
python3 eval/prepare_datasets.py --verify-only
python3 eval/run_downstream_bench.py --verify-humaneval-canonical

# Baseline (example: server on port 18000):
python3 eval/run_downstream_bench.py \
  --base-url http://127.0.0.1:18000 --model-label ref \
  --concurrency 16 --tasks mmlu,arc_c,gsm8k,humaneval \
  --mmlu-shots 5 --out results/ref.json

# Candidate with paired comparison against the baseline JSON:
python3 eval/run_downstream_bench.py \
  --base-url http://127.0.0.1:18001 --model-label cand \
  --concurrency 16 --tasks mmlu,arc_c,gsm8k,humaneval \
  --mmlu-shots 5 --compare-json results/ref.json --out results/cand.json
```

Fast-trend limits: `--tasks mmlu,arc_c,gsm8k,humaneval --limit` applies per task only if set; pass per-task limits via separate runs (or the harness's per-task limit config). See [`eval/README.md`](../eval/README.md).

---

## 4. Statistical Reporting

### 4.1 Accuracy & Wilson 95% CI

For `k` correct out of `n` items, accuracy is `k / n`. The Wilson score interval uses `z = 1.96` (95% confidence) and is reported as `[low, high]` plus half-width. Unlike the normal approximation, Wilson remains valid near `0%` and `100%`.

### 4.2 Exact Paired Two-Sided McNemar Test

When comparing candidate and baseline on the same items:

- `b` = candidate correct and baseline wrong;
- `c` = candidate wrong and baseline correct;
- `p` = exact two-sided binomial probability under `H0: b = c` with `p = 0.5`:

```text
p_exact = min(1, 2 * sum_{i=0..min(b,c)} C(b+c, i) / 2^(b+c))
```

- Report `n_paired`, the 2×2 table (`both_correct`, `b`, `c`, `both_wrong`), `p_exact`, and verdict (`significant` when `p < 0.05`, otherwise `not_significant`).
- If items errored on one side (`errors > 0`), paired counts can be smaller than `n`; report both raw accuracy and paired accuracy.

### 4.3 Token Efficiency

Every generation task records:

- `completion_tokens`: mean, median, p95, min, max, total;
- `reasoning_tokens`: same statistics (zero when thinking is off);
- `tokens_per_correct` = total completion tokens / correct answers;
- truncation counts (`finish_reason = length`) and extraction failures.

Paired comparison reports `completion_tokens.ratio = candidate_mean / baseline_mean` and `tokens_per_correct.ratio`. A ratio above `1.0` means the quantized model spends more tokens for the same answers (thinking-bloat or repetition). Ratios below `1.0` mean fewer tokens.

### 4.4 Speed Reporting Rules

- Published speed figures use **real model-card sampling** (`T = 1.0`, `P = 0.95`, `K = 20`), `n = 3` median after one warmup, with recorded context length, KV precision (`bf16`), `max_seq`, and hardware. Greedy `T = 0` speed is never used as a headline.
- Prefill and decode are reported across context depths rather than a single `0K`/`8K` point when the release standard requires scaling curves.
- Hardware provenance is explicit: `1×` or `2×` Intel Arc Pro B70 (`bmg_g31`), and any VRAM-capacity simulation is labeled as such, never as a native measurement on another card.

### 4.5 Roofline & Batched-Scaling Diagnostics

Runtime kernel optimization is measured against physical hardware ceilings rather than prior builds alone:

- **Compute ceiling (`tok/s`):** `active_FLOPs_per_tok / measured_dense_TOPS`. On `1× Intel Arc Pro B70` (`32` Xe2 cores / `256` XMX engines, `608 GB/s` GDDR6), report achieved prefill throughput as a percentage of both nominal and measured dense matrix-engine roofs.
- **Memory ceiling (`tok/s`):** `sustained_BW / active_bytes_per_tok` (or `BW × M / active_weight_GB` at batch `M`). Track effective memory bandwidth (`GB/s` and `%` of nominal DRAM BW) alongside token/s.
- **Batched-scaling cliff detector (`C = 1, 2, 4, 8, 16, 32`):** sweep concurrency and flag any `M >= 2` path whose step latency (`step_ms = 1000 × C / tok/s(C)`) grows linearly with `C`, which exposes accidental fallback to scalar `M=1` kernels instead of grouped matrix-engine GEMM.
- **Independent quality & speed gates:** every kernel speedup must independently pass `0-ULP` tile parity, `0 B` register spill, and the 40-item cross-mode logprob parity gate (§5); a faster kernel that fails parity is rejected.

---

## 5. Cross-Mode Prefill Parity Audit

### 5.1 Why

A real-task accuracy drop on one runtime mode can be a **kernel/runtime bug** rather than a quantization effect. Before blaming a quant tier or shipping any prefill/batch kernel change, run the same-weights parity probe on the **exact same checkpoint**.

### 5.2 Probe Design

- 40-item MMLU 5-shot probe with long prompts (`ptok = 400..2000`), `seed = 42`.
- Three runs on identical weights:
  1. **Default INT8 prefill, `C = 1`** (server `--max-concurrent 1`, client `--concurrency 1`).
  2. **Default INT8 prefill, `C = 16`** (server `--max-concurrent 16`, client `--concurrency 16`).
  3. **FP16 prefill, `C = 16`** using env `XE_EXL3_PREFILL_DTYPE=fp16` (and on KroQ also `XE_KROQ_NO_W2D=1 XE_KROQ_NO_N512=1`).
- Compare per-item choice logprobs and 4-choice KL.

### 5.3 Hard-Fail Gate

Any of the following on identical weights is a **P0 silent kernel/runtime corruption bug** — fix the kernel, do not blame the quant:

- median `|Δlogprob| > 0.05`
- max `|Δlogprob| > 0.5`
- median 4-choice KL `> 0.02`
- any prediction flips between `C = 1` and `C = 16` (must be bit-identical)

### 5.4 Documented Case Study: Qwen4-35B-A3B KroQ-v1 4.0 bpw (Unhealed)

Source: [`benchmarks/receipts/qwen4_crossmode_audit.json`](../benchmarks/receipts/qwen4_crossmode_audit.json).

| Probe | Result |
|---|---|
| Default INT8 prefill vs FP16 prefill (40 items) | **FAIL**: `6/40` flips (`15%`), median `|Δlp| = 1.0087`, max `|Δlp| = 6.7162`, 4-choice KL `0.0199 -> 0.0053` (`3.75×` lower on FP16), accuracy `23/40 -> 25/40` (`+5.0 pp`) |
| Concurrency parity `C=1` vs `C=16` | **PASS**: `40/40` bit-identical, max `|Δlp| = 0.0000` |
| FP16 prefill probe accuracy | `25/40` vs `EXL3` reference `23/40` |
| MMLU 5-shot fast trend on default INT8 prefill | KroQ 4.0 `67.0%` (`670/1000`) vs EXL3 `72.2%` (`722/1000`): `-5.12 pp`, paired `b=62, c=113`, `p = 1.42e-4` (significant) |
| Partial FP16-prefill MMLU sanity check (`700/1000`, subject-ordered) | `508/700` (`72.57%`) — non-paired partial subset only (not directly comparable to 1,000-item EXL3) |
| Full paired fixed-prefill MMLU 1,000 | **`TBD`** (pending full paired re-run after prefill kernel fix) |

**Interpretation:** the Qwen4 KroQ 4.0 MMLU gap was traced to a default INT8 prefill kernel bug, not to the quantization format. The full 1,000-item fixed-prefill run and the 3.0 bpw probe remain pending; do not claim final Qwen4 downstream parity until those complete.

---

## 6. Honest Accounting Rules

1. **Two size numbers always:** report transformer-body linear `eff_bpw` (`8 × quantized linear bytes / non-embed params`) **and** total file bytes / GiB (`total_eff_bpw = 8 × total_bytes / total_params`). Never report only one.
2. **Zipf label:** `LFM3-1.7B-KroQ-2.0bpw-zipf` is `892,022,522 B` total (`0.8308 GiB`) with **`4.14509` linear `eff_bpw`**; the tied `524.3 MB` embedding is compressed by `KRZ1` and the linear body is reinvested to a `4.0 bpw` rate class. Calling it "2.0 bpw" without the linear `eff_bpw` is misleading.
3. **Same-family baseline:** compare checkpoints on the same model family and same prompt protocol. Never compare Qwen4 downstream deltas against a BF16 baseline that does not exist on the host; use `EXL3 4.17` and state it.
4. **Unhealed vs healed:** label `data-free uniform, unhealed` vs `healed (+0 B)` explicitly. Qwen4 current `4.0/3.0` downstream receipts are unhealed; healed checkpoints are pending.
5. **Pending cells:** never fabricate, interpolate, or project an unmeasured cell. Every unmeasured cell is marked `TBD` and tracked in [`benchmarks/receipts/pending_cells.json`](../benchmarks/receipts/pending_cells.json).
6. **Provenance:** every table in `benchmarks/BENCHMARKS.md` cites its receipt JSON under `benchmarks/receipts/`; each receipt records its original measurement source and date.
