# KroQ Real Downstream Evaluation Suite

Zero-dependency, CPU-only client for paired real-task evaluation of quantized checkpoints. The runner itself needs only Python 3 standard library; dataset preparation uses `pyarrow` to normalize tiny Hugging Face parquet files to canonical JSONL.

---

## 1. Files

| Path | Purpose |
|---|---|
| `prepare_datasets.py` | Single-stream download and normalization of the four benchmark datasets to `./datasets/jsonl/*.jsonl` plus `datasets/manifest.json` (URLs, counts, SHA-256 hashes). |
| `run_downstream_bench.py` | OpenAI-compatible HTTP evaluator with choice logprob scoring, greedy generation, bubblewrap sandboxed HumanEval, Wilson 95% CI, exact paired McNemar test, token efficiency, `--resume`, and `--self-test`. |
| `datasets/` | Created on first run by `prepare_datasets.py` (not required for `--self-test`). |

---

## 2. Verified Dataset Counts

| Task | Canonical file | Rows | Notes |
|---|---|---:|---|
| **MMLU** (`cais/mmlu`, config `all`) | `datasets/jsonl/mmlu_test.jsonl` | **14,042** | 57 subjects, 4 choices each |
| MMLU dev (few-shot source) | `datasets/jsonl/mmlu_dev.jsonl` | **285** | Exactly 5 examples per subject (57 × 5) |
| **GSM8K** (`openai/gsm8k`, config `main`) | `datasets/jsonl/gsm8k_test.jsonl` | **1,319** | Every row has `#### <number>`; gold validated |
| **ARC-Challenge** (`allenai/ai2_arc`, config `ARC-Challenge`) | `datasets/jsonl/arc_c_test.jsonl` | **1,172** | Option labels normalized to `A..E` by position |
| **HumanEval** (`openai/openai_humaneval`) | `datasets/jsonl/humaneval_test.jsonl` | **164** | Full test split, canonical solutions verified in sandbox |

Raw download total is about `4.1 MiB` (`4,280,038` bytes across 5 files); no GPU is used.

---

## 3. Quick Verification (No Network, No GPU)

```bash
python3 eval/run_downstream_bench.py --self-test
python3 eval/run_downstream_bench.py --verify-humaneval-canonical  # after datasets are prepared
python3 eval/prepare_datasets.py --verify-only                     # after datasets are prepared
```

`--self-test` runs core prompt, logprob, statistics, and sandbox checks with synthetic records even before datasets are prepared (`26` checks). After `prepare_datasets.py`, it also verifies dataset counts/manifest hashes/integrity and runs canonical HumanEval solutions through the sandbox (`34` checks).

---

## 4. Protocol

- **MMLU:** 5-shot by default using the 5 dev examples of each subject (`--mmlu-shots 0..4` supported); prompt ends `Answer:`; choice logprob scoring. Requests are ordered by subject so the server prefix cache can reuse the few-shot prefix.
- **ARC-Challenge:** 0-shot; question + options `A..E` + `Answer:`; choice logprob letter scoring.
- **GSM8K:** 0-shot greedy generation (`temperature = 0`), thinking off by default, `max_tokens = 2048` (`--gsm8k-max-tokens`); final number extraction via last `#### ...`, then last `\boxed{...}`, then last number; numeric compare with `Decimal` and `1e-6` relative tolerance.
- **HumanEval:** 0-shot greedy chat, thinking off by default, `max_tokens = 1024`; code extracted from a fenced `python` block or raw `def entry_point` slice; tests run in `bubblewrap` with read-only host root, isolated writable tmpfs, disabled network, PID/IPC/UTS namespaces, `--die-with-parent`, cleared environment, CPU/AS/FSIZE/NOFILE/CORE limits, and a `10 s` timeout. Records `pass@1` and failure taxonomy.
- **Scoring endpoint:** default `--score-endpoint chat` with `chat_template_kwargs: {"enable_thinking": false}`; `--score-endpoint completions` supported for raw completion models. `echo: true` and `max_tokens: 0` are rejected by `xe-serve` HTTP 400, so choice scoring uses `max_tokens = 1`, `temperature = 0`, `logprobs = 20`.
- **Greedy `max_tokens = 1` choice variant (LFM3 receipts):** if the endpoint cannot return logprobs, MMLU/ARC-C may be scored with greedy `/v1/completions` at `max_tokens = 1`, `temperature = 0`, matching the single emitted token to the answer letter (`0` non-letter items); receipts mark those tasks `scoring_mode: "completions_greedy_max_tokens_1"`. This is a single-token greedy accuracy protocol, not logprob scoring.
- **Token efficiency:** every generation task records `completion_tokens` (mean/median/p95/min/max/total), `reasoning_tokens`, `tokens_per_correct`, truncation counts, extraction failures, and throughput.
- **Statistics:** per-task accuracy, standard error, Wilson 95% CI; `--compare-json baseline.json` pairs items by id and reports delta accuracy, 2×2 paired table (`both_correct`, `b`, `c`, `both_wrong`), exact two-sided binomial McNemar `p`, significance verdict, and token-efficiency ratios.
- **Resume:** `--resume` continues an interrupted `--out` run under the same protocol fingerprint (port/concurrency may change).

---

## 5. Commands

```bash
# Prepare canonical datasets once:
python3 eval/prepare_datasets.py
python3 eval/run_downstream_bench.py --verify-humaneval-canonical

# Start an OpenAI-compatible server separately (example port 18000 for reference,
# port 18001 for candidate), then run the benchmark client:
python3 eval/run_downstream_bench.py \
  --base-url http://127.0.0.1:18000 \
  --model-label reference --concurrency 16 \
  --tasks mmlu,arc_c,gsm8k,humaneval \
  --out results/reference.json

python3 eval/run_downstream_bench.py \
  --base-url http://127.0.0.1:18001 \
  --model-label candidate --concurrency 16 \
  --tasks mmlu,arc_c,gsm8k,humaneval \
  --compare-json results/reference.json \
  --out results/candidate.json

# Fast trend: separate per-task runs so --limit applies independently
python3 eval/run_downstream_bench.py --base-url http://127.0.0.1:18001 \
  --model-label candidate --concurrency 16 --tasks mmlu --mmlu-shots 5 \
  --limit 1000 --seed 42 --out results/trend_mmlu1000.json
python3 eval/run_downstream_bench.py --base-url http://127.0.0.1:18001 \
  --model-label candidate --concurrency 16 --tasks arc_c \
  --limit 500 --seed 42 --out results/trend_arc_c500.json
python3 eval/run_downstream_bench.py --base-url http://127.0.0.1:18001 \
  --model-label candidate --concurrency 16 --tasks gsm8k \
  --limit 300 --seed 42 --out results/trend_gsm8k300.json
python3 eval/run_downstream_bench.py --base-url http://127.0.0.1:18001 \
  --model-label candidate --concurrency 16 --tasks humaneval \
  --seed 42 --out results/trend_humaneval164.json

# Measurement variant with thinking enabled (token-bloat audit):
python3 eval/run_downstream_bench.py --base-url http://127.0.0.1:18001 \
  --model-label candidate --concurrency 16 --tasks gsm8k \
  --thinking on --out results/thinking_gsm8k.json
```

### Useful Options

- `--limit N` — deterministic random sample per task (recorded in the config fingerprint).
- `--resume` — continue an interrupted `--out` run.
- `--thinking on` — measure reasoning token bloat on generation tasks.
- `--score-endpoint completions|chat` — choose logprob scoring path.
- `--mmlu-shots 0..5` — few-shot count.
- `--api-key <token>` — optional bearer token if the server requires one.
