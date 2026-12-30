#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real downstream task benchmark runner for OpenAI-compatible servers (BF16 vs EXL3 vs KroQ head-to-head).

Zero external dependencies: Python 3 standard library only (no GPU usage, no torch).
Datasets are pre-cached locally as canonical JSONL under ./datasets/jsonl/ by
prepare_datasets.py:
  * MMLU (all 57 subjects, 14,042 test questions)      -- 5-shot loglikelihood accuracy
  * GSM8K (test, 1,319 math problems)                  -- greedy generation + exact final-number
                                                          extraction + completion-token efficiency
  * ARC-Challenge (test, 1,172 science questions)      -- 0-shot loglikelihood accuracy
  * HumanEval (test, 164 coding problems)              -- greedy generation + sandboxed unit-test pass@1

Verified xe-serve HTTP contract (src/http_server.cpp + src/http_observability.hpp):
  * POST /v1/completions with {"prompt": ..., "max_tokens": 1, "temperature": 0,
    "logprobs": 20} returns choices[0].logprobs =
    {"tokens":[str], "token_ids":[int], "token_logprobs":[float],
     "top_logprobs":[{token_str: logprob, ...}], "text_offset":[int]}.
    `echo: true` is rejected (HTTP 400: "echo is not supported (omit it or pass false)").
    `max_tokens: 0` is rejected (HTTP 400: "max_tokens must be >= 1").
    `logprobs` on /v1/completions accepts bool or integer 0..20; top_logprobs is capped at 20.
  * POST /v1/chat/completions with {"messages": [...], "max_tokens": 1, "temperature": 0,
    "logprobs": true, "top_logprobs": 20} returns choices[0].logprobs =
    {"content":[{"token":str, "logprob":float, "bytes":[int], "top_logprobs":[{...}]}]}.
    Chat requires logprobs boolean; top_logprobs is integer 0..20 and requires logprobs.
  * Logprobs are exact log-softmax over the full vocabulary from raw logits
    (temperature/top-k/top-p affect the sampled token but not reported logprobs).
  * The selected token's logprob is `token_logprobs[0]` (completions) or
    `content[0].logprob` (chat); the top-k logprob alternatives are independent of it.
  * Special/reasoning control tokens are skipped by the output token callback, so a
    1-token scoring request can return an EMPTY logprobs record if the model's greedy
    first token is a special/reasoning tag. The default --score-endpoint chat with
    thinking disabled avoids this on Qwen4-family thinking models.
  * Muse-Glimmer batching (--max-concurrent > 1) rejects logprobs (HTTP 400): run
    MMLU/ARC-C scoring against Muse with --max-concurrent 1 (the runner fails fast
    with that server message instead of silently skipping requests).

Examples:
  # CPU-only self-test (no server, no GPU)
  python3 run_downstream_bench.py --self-test

  # Run all four tasks against a server on port 8000
  python3 run_downstream_bench.py --base-url http://127.0.0.1:8000 \
      --model-label bf16 --concurrency 16 --tasks mmlu,gsm8k,arc_c,humaneval \
      --out results/bf16.json

  # Compare a new checkpoint against the BF16 baseline (Wilson 95% CI + McNemar)
  python3 run_downstream_bench.py --base-url http://127.0.0.1:8001 \
      --model-label exl3_4.17 --concurrency 16 --tasks mmlu,gsm8k,arc_c,humaneval \
      --compare-json results/bf16.json --out results/exl3_4.17.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import http.client
import json
import math
import os
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = "downstream_eval_v1"
BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
JSONL_DIR = DATASETS_DIR / "jsonl"
MANIFEST_PATH = DATASETS_DIR / "manifest.json"
DEFAULT_TASKS = ("mmlu", "gsm8k", "arc_c", "humaneval")
EXPECTED_COUNTS = {
    "mmlu_test": 14042,
    "mmlu_dev": 285,
    "gsm8k_test": 1319,
    "arc_c_test": 1172,
    "humaneval_test": 164,
}
ALL_TASKS = ("mmlu", "gsm8k", "arc_c", "humaneval")
TASK_FILES = {
    "mmlu": JSONL_DIR / "mmlu_test.jsonl",
    "arc_c": JSONL_DIR / "arc_c_test.jsonl",
    "gsm8k": JSONL_DIR / "gsm8k_test.jsonl",
    "humaneval": JSONL_DIR / "humaneval_test.jsonl",
}

MMLU_HEADER_TEMPLATE = (
    "The following are multiple choice questions (with answers) about {subject}. "
    "Respond with only the letter of the correct answer."
)
MMLU_LABELS = ("A", "B", "C", "D")
ARC_HEADER = (
    "The following is a multiple choice question about science. "
    "Respond with only the letter of the correct answer."
)
GSM8K_PROMPT_TEMPLATE = (
    "Question: {question}\n\n"
    "Solve this math word problem step by step. "
    "Put the final numeric answer on its own line as: #### <answer>"
)
HUMANEVAL_PROMPT_TEMPLATE = (
    "You are an expert Python programmer. Complete the following Python function so that it is correct. "
    "Return ONLY the complete Python code (with the function definition and any needed imports) "
    "inside a single ```python code block.\n\n{prompt}"
)
PROMPT_TEMPLATES = {
    "mmlu_header": MMLU_HEADER_TEMPLATE,
    "mmlu_item": "{question}\\nA. {c0}\\nB. {c1}\\nC. {c2}\\nD. {c3}\\nAnswer:",
    "mmlu_fewshot_tail": "\\n\\nAnswer: {letter}",
    "arc_header": ARC_HEADER,
    "arc_item": "Question: {question}\\n{options}\\nAnswer:",
    "gsm8k": GSM8K_PROMPT_TEMPLATE,
    "humaneval": HUMANEVAL_PROMPT_TEMPLATE,
}

NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
FENCE_RE = re.compile(r"```(?:python|py|python3)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------------------
# Statistics (Wilson 95% CI, exact McNemar paired test)
# ---------------------------------------------------------------------------

Z_95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z_95) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for k successes out of n trials."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pair counts (b, c).

    b = current correct / baseline wrong
    c = current wrong  / baseline correct
    """
    if b < 0 or c < 0:
        raise ValueError("b and c must be >= 0")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def summarize_token_stats(values: Sequence[int]) -> Dict[str, Any]:
    vals = [int(v) for v in values]
    if not vals:
        return {"count": 0, "total": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0, "max": 0}
    ordered = sorted(vals)
    p95_index = min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)
    return {
        "count": len(vals),
        "total": sum(vals),
        "mean": sum(vals) / len(vals),
        "median": float(statistics.median(vals)),
        "p95": float(ordered[p95_index]),
        "min": int(ordered[0]),
        "max": int(ordered[-1]),
    }


# ---------------------------------------------------------------------------
# Scoring helpers (GSM8K numeric extraction, HumanEval code extraction)
# ---------------------------------------------------------------------------

def extract_final_number(text: str) -> Optional[str]:
    """Extract the final numeric answer from a model response.

    Priority: last `#### <answer>` marker, then last \\boxed{...}, then the last
    number in the text. Returns a normalized numeric string (no commas) or None.
    """
    if not text:
        return None

    def from_fragment(fragment: str) -> Optional[str]:
        matches = NUMBER_RE.findall(fragment)
        if not matches:
            return None
        raw = matches[-1].replace(",", "").rstrip(".")
        try:
            dec = Decimal(raw)
        except InvalidOperation:
            return None
        if not dec.is_finite():
            return None
        # Normalize -0 -> 0 and strip trailing zeros without scientific notation.
        if dec == 0:
            return "0"
        s = format(dec.normalize(), "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s

    hash_positions = [m.start() for m in re.finditer(r"####", text)]
    if hash_positions:
        tail = text[hash_positions[-1] + 4:]
        tail = tail.splitlines()[0] if tail else ""
        got = from_fragment(tail)
        if got is not None:
            return got
        # The final answer might be on the next line after "####".
        got = from_fragment(text[hash_positions[-1] + 4:])
        if got is not None:
            return got

    boxed = list(re.finditer(r"\\boxed\{([^{}]*)\}", text))
    if boxed:
        got = from_fragment(boxed[-1].group(1))
        if got is not None:
            return got

    matches = NUMBER_RE.findall(text)
    if not matches:
        return None
    raw = matches[-1].replace(",", "").rstrip(".")
    try:
        dec = Decimal(raw)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    if dec == 0:
        return "0"
    s = format(dec.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def numbers_equal(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    p = str(pred).strip().replace(",", "")
    g = str(gold).strip().replace(",", "")
    try:
        dp, dg = Decimal(p), Decimal(g)
        if dp == dg:
            return True
        if dp.is_finite() and dg.is_finite():
            fp, fg = float(dp), float(dg)
            return abs(fp - fg) <= 1e-6 * max(1.0, abs(fg))
    except (InvalidOperation, ValueError):
        return p == g
    return False


def extract_python_code(text: str, entry_point: str) -> str:
    """Extract Python code from a chat model response (fenced block or raw)."""
    if not text:
        return ""
    blocks = [m.group(1) for m in FENCE_RE.finditer(text)]
    if blocks:
        for block in blocks:
            if re.search(rf"^def\s+{re.escape(entry_point)}\s*\(", block, re.MULTILINE):
                return block.strip() + "\n"
        return blocks[0].strip() + "\n"

    stripped = text.strip()
    def_re = re.compile(rf"^def\s+{re.escape(entry_point)}\s*\(", re.MULTILINE)
    if def_re.search(stripped):
        # Drop leading prose lines before the first import/def if the model ignored the fence.
        m = def_re.search(stripped)
        prefix = stripped[: m.start()]
        lines = prefix.splitlines()
        keep_from = None
        for i, line in enumerate(lines):
            if re.match(r"^(import|from)\s+", line.strip()):
                keep_from = i
                break
        if keep_from is not None:
            return "\n".join(lines[keep_from:]) + "\n" + stripped[m.start():] + "\n"
        return stripped[m.start():] + "\n"
    return stripped + "\n"


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def format_mmlu_question(item: Dict[str, Any], labels: Sequence[str] = MMLU_LABELS) -> str:
    lines = [str(item["question"]).strip()]
    for label, choice in zip(labels, item["choices"]):
        lines.append(f"{label}. {str(choice).strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def build_mmlu_prompt(item: Dict[str, Any], dev_examples: Sequence[Dict[str, Any]], shots: int) -> str:
    subject = str(item["subject"]).replace("_", " ")
    parts = [MMLU_HEADER_TEMPLATE.format(subject=subject)]
    for ex in dev_examples[:shots]:
        letter = MMLU_LABELS[int(ex["answer"])]
        parts.append(format_mmlu_question(ex) + f" {letter}")
    parts.append(format_mmlu_question(item))
    return "\n\n".join(parts)


def build_arc_prompt(item: Dict[str, Any]) -> str:
    lines = [str(item["question"]).strip()]
    for label, choice in zip(item["labels"], item["choices"]):
        lines.append(f"{label}. {str(choice).strip()}")
    lines.append("Answer:")
    return ARC_HEADER + "\n\n" + "\n".join(lines)


def build_gsm8k_prompt(item: Dict[str, Any]) -> str:
    return GSM8K_PROMPT_TEMPLATE.format(question=str(item["question"]).strip())


def build_humaneval_prompt(item: Dict[str, Any]) -> str:
    return HUMANEVAL_PROMPT_TEMPLATE.format(prompt=str(item["prompt"]))


# ---------------------------------------------------------------------------
# HumanEval sandbox (bubblewrap + rlimits + timeout; network and host-write blocked)
# ---------------------------------------------------------------------------

_SANDBOX_STDERR_LIMIT = 400


def _sandbox_preexec(cpu_seconds: int) -> Callable[[], None]:
    def _limits() -> None:
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            try:
                resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 ** 3, 2 * 1024 ** 3))
            except Exception:
                pass
        except Exception:
            pass
    return _limits


def build_humaneval_script(candidate_code: str, test_code: str, entry_point: str) -> str:
    candidate = candidate_code.rstrip() + "\n"
    test = test_code.rstrip() + "\n"
    call_present = re.search(rf"\bcheck\(\s*{re.escape(entry_point)}\s*\)", test) is not None
    suffix = "" if call_present else f"\ncheck({entry_point})\n"
    return candidate + "\n\n" + test + suffix


def classify_failure(reason: str, stderr_tail: str) -> str:
    if reason in ("timeout", "sandbox_missing", "write_error", "spawn_error"):
        return reason
    m = re.findall(r"([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))", stderr_tail or "")
    if m:
        return m[-1]
    return "nonzero_exit" if reason == "nonzero_exit" else (reason or "failed")


def _build_bwrap_cmd(bwrap: str, workdir: str, existing_dir_fn=os.path.isdir) -> List[str]:
    """Build Bubblewrap command, masking optional host mount points only when present."""
    cmd = [bwrap, "--ro-bind", "/", "/"]
    for mount_point in ("/home", "/root", "/data"):
        if existing_dir_fn(mount_point):
            cmd.extend(["--tmpfs", mount_point])
    cmd.extend([
        "--tmpfs", "/tmp",
        "--dir", "/tmp/work",
        "--bind", workdir, "/tmp/work",
        "--dev", "/dev",
        "--proc", "/proc",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--new-session",
        "--chdir", "/tmp/work",
        "--clearenv",
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "HOME", "/tmp/work",
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "PYTHONIOENCODING", "utf-8",
        "/usr/bin/python3", "-I", "/tmp/work/solution.py",
    ])
    return cmd


def run_code_sandbox(
    script_code: str,
    timeout_s: float = 10.0,
    work_root: Optional[str] = None,
    sandbox_mode: str = "bwrap",
) -> Dict[str, Any]:
    """Execute one Python test script in a bwrap sandbox (no network, read-only host).

    Returns {"passed": bool, "reason": str, "stderr_tail": str, "duration_ms": float,
             "sandbox_mode": "bwrap"}.
    """
    t0 = time.perf_counter()
    workdir = tempfile.mkdtemp(prefix="xe_he_", dir=work_root or "/tmp")
    stdout_path = Path(workdir) / "stdout.txt"
    stderr_path = Path(workdir) / "stderr.txt"
    try:
        script_path = Path(workdir) / "solution.py"
        script_path.write_text(script_code, encoding="utf-8")
        bwrap = shutil.which("bwrap")
        if sandbox_mode == "bwrap" and not bwrap:
            return {
                "passed": False,
                "reason": "sandbox_missing",
                "stderr_tail": "bwrap not found in PATH",
                "duration_ms": (time.perf_counter() - t0) * 1000.0,
                "sandbox_mode": "missing",
            }
        if sandbox_mode == "bwrap":
            cmd = _build_bwrap_cmd(bwrap, workdir)
            cwd = workdir
            env = {}
        else:
            # Explicitly opt-in fallback (still rlimits + isolated temp dir, but NOT network-isolated).
            cmd = ["/usr/bin/python3", "-I", str(script_path)]
            cwd = workdir
            env = {"PATH": "/usr/bin:/bin", "HOME": workdir, "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8"}

        with open(stdout_path, "wb") as fout, open(stderr_path, "wb") as ferr:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=fout,
                stderr=ferr,
                preexec_fn=_sandbox_preexec(max(1, int(math.ceil(timeout_s)) + 2)),
                start_new_session=True,
            )
            timed_out = False
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
                rc = -9
        duration_ms = (time.perf_counter() - t0) * 1000.0
        try:
            err_tail = stderr_path.read_bytes()[-_SANDBOX_STDERR_LIMIT:].decode("utf-8", "replace")
        except Exception:
            err_tail = ""
        if timed_out:
            return {
                "passed": False,
                "reason": "timeout",
                "stderr_tail": err_tail,
                "duration_ms": duration_ms,
                "sandbox_mode": sandbox_mode,
            }
        if rc == 0:
            return {
                "passed": True,
                "reason": "ok",
                "stderr_tail": err_tail,
                "duration_ms": duration_ms,
                "sandbox_mode": sandbox_mode,
            }
        reason = classify_failure("nonzero_exit", err_tail)
        return {
            "passed": False,
            "reason": reason,
            "stderr_tail": err_tail,
            "duration_ms": duration_ms,
            "sandbox_mode": sandbox_mode,
        }
    except Exception as exc:
        return {
            "passed": False,
            "reason": "write_error" if isinstance(exc, OSError) else "spawn_error",
            "stderr_tail": f"{type(exc).__name__}: {exc}",
            "duration_ms": (time.perf_counter() - t0) * 1000.0,
            "sandbox_mode": sandbox_mode,
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def evaluate_humaneval_response(
    item: Dict[str, Any],
    response_text: str,
    timeout_s: float = 10.0,
    sandbox_mode: str = "bwrap",
) -> Dict[str, Any]:
    entry = str(item["entry_point"])
    prompt = str(item["prompt"])
    test_code = str(item["test"])
    extracted = extract_python_code(response_text, entry)
    if not extracted.strip():
        return {"passed": False, "reason": "empty_response", "stderr_tail": "", "duration_ms": 0.0, "sandbox_mode": sandbox_mode}

    variants: List[str] = []
    if re.search(rf"^def\s+{re.escape(entry)}\s*\(", extracted, re.MULTILINE):
        variants.append(extracted)
    else:
        # Model returned only the function body (or raw snippet): prepend the original prompt.
        sep = "" if prompt.endswith("\n") else "\n"
        variants.append(prompt + sep + extracted)
        variants.append(extracted)

    last: Dict[str, Any] = {"passed": False, "reason": "not_run", "stderr_tail": "", "duration_ms": 0.0, "sandbox_mode": sandbox_mode}
    for code in variants:
        script = build_humaneval_script(code, test_code, entry)
        last = run_code_sandbox(script, timeout_s=timeout_s, sandbox_mode=sandbox_mode)
        if last["passed"]:
            return last
        # Syntax/import errors are variant-independent; stop early on SyntaxError.
        if last["reason"] == "SyntaxError" and code is variants[-1]:
            return last
    return last


# ---------------------------------------------------------------------------
# Logprob choice scoring
# ---------------------------------------------------------------------------

def normalize_token_text(token: Any) -> str:
    if token is None:
        return ""
    s = str(token).replace("\u2581", " ")
    return s.strip()


def parse_logprob_response(resp: Dict[str, Any], endpoint: str) -> Tuple[List[Tuple[str, float]], Optional[str], Optional[float]]:
    """Parse either chat or completions logprobs into [(token_text, logprob), ...]."""
    choices = resp.get("choices") or []
    if not choices:
        raise ValueError("response has no choices")
    c0 = choices[0]
    lp = c0.get("logprobs")
    if not lp:
        raise ValueError(
            "empty logprobs (first generated token was likely a special/reasoning tag, or "
            "logprobs were not enabled)"
        )
    if endpoint == "chat":
        content = lp.get("content") or []
        if not content:
            raise ValueError("empty chat logprobs.content (first token may be reasoning/special; use --thinking off / --score-endpoint chat)")
        first = content[0]
        chosen_token = first.get("token")
        chosen_logprob = first.get("logprob")
        tops: List[Tuple[str, float]] = []
        for alt in first.get("top_logprobs") or []:
            if alt.get("logprob") is None:
                continue
            tops.append((str(alt.get("token", "")), float(alt["logprob"])))
        if chosen_token is not None and chosen_logprob is not None:
            if not any(tok == str(chosen_token) and abs(val - float(chosen_logprob)) < 1e-12 for tok, val in tops):
                tops.append((str(chosen_token), float(chosen_logprob)))
        return tops, (str(chosen_token) if chosen_token is not None else None), (
            float(chosen_logprob) if chosen_logprob is not None else None
        )

    if endpoint == "completions":
        tokens = lp.get("tokens") or []
        if not tokens:
            raise ValueError("empty completion logprobs (first generated token was likely special/EOS or not recorded)")
        top_list = lp.get("top_logprobs") or []
        top_dict = top_list[0] if top_list and isinstance(top_list[0], dict) else {}
        tops = [(str(k), float(v)) for k, v in top_dict.items() if v is not None]
        chosen_token = lp.get("token_ids")
        chosen_lp_list = lp.get("token_logprobs") or []
        chosen_text = tokens[0]
        chosen_value = float(chosen_lp_list[0]) if chosen_lp_list and chosen_lp_list[0] is not None else None
        if chosen_value is not None and not any(tok == chosen_text and abs(val - chosen_value) < 1e-12 for tok, val in tops):
            tops.append((chosen_text, chosen_value))
        return tops, str(chosen_text), chosen_value
    raise ValueError(f"unknown endpoint: {endpoint}")


def score_choices(
    tops: Sequence[Tuple[str, float]], labels: Sequence[str]
) -> Tuple[Dict[str, float], str, List[str]]:
    """Sum logprobs of single-label tokens (whitespace/SentencePiece-normalized) per label."""
    label_map = {str(lab).upper(): str(lab) for lab in labels}
    collected: Dict[str, List[float]] = {lab: [] for lab in labels}
    for tok, value in tops:
        norm = normalize_token_text(tok).upper()
        if len(norm) == 1 and norm in label_map:
            collected[label_map[norm]].append(float(value))
    all_vals = [float(v) for _, v in tops if v is not None and math.isfinite(float(v))]
    floor = (min(all_vals) - 1.0) if all_vals else -1e2
    scores: Dict[str, float] = {}
    missing: List[str] = []
    for lab in labels:
        vals = collected[lab]
        if vals:
            m = max(vals)
            scores[lab] = m + math.log(sum(math.exp(v - m) for v in vals))
        else:
            scores[lab] = floor
            missing.append(lab)
    pred = max(labels, key=lambda lab: scores[lab])
    return scores, str(pred), missing


# ---------------------------------------------------------------------------
# HTTP client (thread-local keep-alive, zero deps)
# ---------------------------------------------------------------------------

class ApiError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}" if status else message)
        self.status = status
        self.message = message


class HttpClient:
    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: float = 900.0, retries: int = 2):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"base-url must be http:// or https://, got {base_url!r}")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        base_path = parsed.path.rstrip("/")
        if base_path.endswith("/v1"):
            base_path = base_path[:-3]
        self.base_path = base_path
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self._local = threading.local()

    def _path(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return self.base_path + path

    def _new_conn(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def _conn(self) -> http.client.HTTPConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._new_conn()
            self._local.conn = conn
        return conn

    def _reset_conn(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self._local.conn = None

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {"Accept": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            h.update(extra)
        return h

    def get_json(self, path: str, timeout: float = 15.0) -> Dict[str, Any]:
        conn = self._new_conn()
        try:
            conn.timeout = timeout
            conn.request("GET", self._path(path), headers=self._headers())
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise ApiError(resp.status, raw.decode("utf-8", "replace")[:500])
            return json.loads(raw.decode("utf-8"))
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def post_json(self, path: str, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = self._headers({"Content-Type": "application/json"})
        timeout = timeout or self.timeout
        last_err: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            conn = self._conn()
            try:
                conn.timeout = timeout
                if conn.sock is not None:
                    try:
                        conn.sock.settimeout(timeout)
                    except Exception:
                        pass
                conn.request("POST", self._path(path), body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                if status != 200:
                    text = raw.decode("utf-8", "replace")
                    message = text[:800]
                    try:
                        obj = json.loads(text)
                        err = obj.get("error")
                        if isinstance(err, dict):
                            message = str(err.get("message") or err.get("type") or text)
                        elif isinstance(err, str):
                            message = err
                    except Exception:
                        pass
                    if status in (429, 502, 503, 504) and attempt < self.retries:
                        self._reset_conn()
                        time.sleep(0.75 * (attempt + 1))
                        continue
                    raise ApiError(status, message)
                try:
                    return json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    raise ApiError(0, f"invalid JSON response: {exc}; head={raw[:200]!r}")
            except ApiError:
                raise
            except (http.client.HTTPException, OSError, TimeoutError) as exc:
                self._reset_conn()
                last_err = exc
                if attempt < self.retries:
                    time.sleep(0.75 * (attempt + 1))
                    continue
                raise ApiError(0, f"network error talking to {self.host}:{self.port}: {exc}")
        raise ApiError(0, f"network error: {last_err}")


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"Missing dataset file: {path}. Run: python3 {BASE_DIR / 'prepare_datasets.py'}")
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_mmlu_dev_by_subject() -> Dict[str, List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for row in load_jsonl(JSONL_DIR / "mmlu_dev.jsonl"):
        groups[row["subject"]].append(row)
    return dict(groups)


# ---------------------------------------------------------------------------
# Task execution
# ---------------------------------------------------------------------------

def build_task_prompt(task: str, item: Dict[str, Any], ctx: Dict[str, Any]) -> str:
    if task == "mmlu":
        return build_mmlu_prompt(item, ctx["mmlu_dev"].get(item["subject"], []), ctx["mmlu_shots"])
    if task == "arc_c":
        return build_arc_prompt(item)
    if task == "gsm8k":
        return build_gsm8k_prompt(item)
    if task == "humaneval":
        return build_humaneval_prompt(item)
    raise ValueError(f"unknown task {task}")


def thinking_payload(thinking: str) -> Dict[str, Any]:
    return {"chat_template_kwargs": {"enable_thinking": thinking == "on"}}


def make_scoring_worker(
    task: str,
    args: argparse.Namespace,
    client: HttpClient,
    model_name: str,
    ctx: Dict[str, Any],
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    labels = list(MMLU_LABELS) if task == "mmlu" else None

    def worker(item: Dict[str, Any]) -> Dict[str, Any]:
        prompt = build_task_prompt(task, item, ctx)
        t0 = time.perf_counter()
        if args.score_endpoint == "chat":
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": args.score_top_logprobs,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            resp = client.post_json("/v1/chat/completions", payload, timeout=args.timeout)
        else:
            payload = {
                "model": model_name,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": args.score_top_logprobs,
                "stream": False,
            }
            resp = client.post_json("/v1/completions", payload, timeout=args.timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tops, chosen_token, chosen_lp = parse_logprob_response(resp, args.score_endpoint)
        item_labels = labels if labels is not None else list(item["labels"])
        scores, pred, missing = score_choices(tops, item_labels)
        gold = MMLU_LABELS[int(item["answer"])] if task == "mmlu" else str(item["answer_letter"])
        usage = resp.get("usage") or {}
        out: Dict[str, Any] = {
            "id": item["id"],
            "gold": gold,
            "pred": pred,
            "correct": pred == gold,
            "choice_logprobs": {k: round(float(v), 6) for k, v in scores.items()},
            "chosen_token": chosen_token,
            "chosen_logprob": round(float(chosen_lp), 6) if chosen_lp is not None else None,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "cached_tokens": int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0),
            "latency_ms": round(elapsed_ms, 2),
        }
        if task == "mmlu":
            out["subject"] = item["subject"]
        if missing:
            out["missing_choices"] = missing
        return out

    return worker


_SANDBOX_SEM = threading.Semaphore(max(1, min(8, os.cpu_count() or 4)))


def make_generation_worker(
    task: str,
    args: argparse.Namespace,
    client: HttpClient,
    model_name: str,
    ctx: Dict[str, Any],
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def worker(item: Dict[str, Any]) -> Dict[str, Any]:
        prompt = build_task_prompt(task, item, ctx)
        max_tokens = args.gsm8k_max_tokens if task == "gsm8k" else args.humaneval_max_tokens
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        payload.update(thinking_payload(args.thinking))
        t0 = time.perf_counter()
        resp = client.post_json("/v1/chat/completions", payload, timeout=args.timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        choices = resp.get("choices") or []
        if not choices:
            raise ValueError("response has no choices")
        c0 = choices[0]
        msg = c0.get("message") or {}
        content = msg.get("content") or ""
        usage = resp.get("usage") or {}
        completion_tokens = int(usage.get("completion_tokens") or 0)
        reasoning_tokens = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        cached_tokens = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        finish_reason = c0.get("finish_reason")

        out: Dict[str, Any] = {
            "id": item["id"],
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "finish_reason": finish_reason,
            "latency_ms": round(elapsed_ms, 2),
        }
        if task == "gsm8k":
            gold = str(item["gold"])
            pred = extract_final_number(content)
            out.update({
                "gold": gold,
                "pred": pred,
                "correct": numbers_equal(pred, gold),
                "response_preview": content[:400],
            })
            return out

        # HumanEval
        with _SANDBOX_SEM:
            sb = evaluate_humaneval_response(
                item,
                content,
                timeout_s=args.humaneval_sandbox_timeout,
                sandbox_mode=args.humaneval_sandbox,
            )
        out.update({
            "passed": bool(sb["passed"]),
            "correct": bool(sb["passed"]),
            "sandbox_reason": sb["reason"],
            "sandbox_mode": sb.get("sandbox_mode"),
            "sandbox_ms": round(float(sb.get("duration_ms") or 0.0), 2),
            "stderr_tail": sb.get("stderr_tail", "")[-200:],
            "response_preview": content[:400],
        })
        return out

    return worker


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def build_config(args: argparse.Namespace, tasks: Sequence[str], manifest_hash: str, model_name: str) -> Dict[str, Any]:
    rel = {
        "tasks": list(tasks),
        "seed": args.seed,
        "limit": args.limit,
        "score_endpoint": args.score_endpoint,
        "score_top_logprobs": args.score_top_logprobs,
        "mmlu_shots": args.mmlu_shots,
        "arc_shots": 0,
        "scoring_thinking": "off",
        "generation_thinking": args.thinking,
        "gsm8k_max_tokens": args.gsm8k_max_tokens,
        "humaneval_max_tokens": args.humaneval_max_tokens,
        "humaneval_sandbox": args.humaneval_sandbox,
        "humaneval_sandbox_timeout": args.humaneval_sandbox_timeout,
        "temperature_scoring": 0.0,
        "temperature_generation": 0.0,
        "prompt_templates": PROMPT_TEMPLATES,
        "dataset_manifest_sha256": manifest_hash,
        "serve_model_name": model_name,
    }
    return rel


def config_fingerprint(config: Dict[str, Any]) -> str:
    # Runtime-only knobs (base URL / port, concurrency, server model alias) may change
    # across resumes; everything that affects evaluated outputs is fingerprinted.
    ignore = {"base_url", "concurrency", "serve_model_name"}
    stable = {k: v for k, v in config.items() if k not in ignore}
    payload = json.dumps(stable, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def summarize_scoring_task(task: str, items: List[Dict[str, Any]], elapsed_s: float) -> Dict[str, Any]:
    n = len(items)
    valid = [it for it in items if not it.get("error")]
    errors = n - len(valid)
    correct = sum(1 for it in valid if it.get("correct"))
    acc = correct / n if n else 0.0
    lo, hi = wilson_ci(correct, n)
    stderr = math.sqrt(acc * (1.0 - acc) / n) if n > 0 else 0.0
    prompt_tokens = [int(it.get("prompt_tokens") or 0) for it in valid]
    cached_tokens = [int(it.get("cached_tokens") or 0) for it in valid]
    total_prompt = sum(prompt_tokens)
    total_cached = sum(cached_tokens)
    summary: Dict[str, Any] = {
        "n": n,
        "correct": correct,
        "accuracy": acc,
        "stderr": stderr,
        "wilson95": {"low": lo, "high": hi, "halfwidth": (hi - lo) / 2.0},
        "errors": errors,
        "missing_choice_items": sum(1 for it in valid if it.get("missing_choices")),
        "all_missing_items": sum(
            1 for it in valid
            if it.get("missing_choices") and len(it["missing_choices"]) >= (4 if task == "mmlu" else 2)
            and len(it["missing_choices"]) == len(it.get("choice_logprobs") or {})
        ),
        "prompt_tokens": {
            "total": total_prompt,
            "mean": (total_prompt / len(prompt_tokens)) if prompt_tokens else 0.0,
        },
        "cached_tokens": {
            "total": total_cached,
            "mean": (total_cached / len(cached_tokens)) if cached_tokens else 0.0,
            "hit_fraction": (total_cached / total_prompt) if total_prompt else 0.0,
        },
        "latency_ms": {
            "mean": (sum(float(it.get("latency_ms") or 0.0) for it in valid) / len(valid)) if valid else 0.0,
            "p95": summarize_token_stats([int(it.get("latency_ms") or 0) for it in valid])["p95"],
        },
        "elapsed_s": elapsed_s,
    }
    if task == "mmlu":
        by_subject: Dict[str, Dict[str, Any]] = {}
        for it in valid:
            subj = str(it.get("subject") or "unknown")
            slot = by_subject.setdefault(subj, {"n": 0, "correct": 0})
            slot["n"] += 1
            if it.get("correct"):
                slot["correct"] += 1
        for slot in by_subject.values():
            slot["accuracy"] = slot["correct"] / slot["n"] if slot["n"] else 0.0
        summary["by_subject"] = dict(sorted(by_subject.items()))
    return summary


def summarize_generation_task(task: str, items: List[Dict[str, Any]], elapsed_s: float) -> Dict[str, Any]:
    n = len(items)
    valid = [it for it in items if not it.get("error")]
    errors = n - len(valid)
    correct = sum(1 for it in valid if it.get("correct"))
    acc = correct / n if n else 0.0
    lo, hi = wilson_ci(correct, n)
    stderr = math.sqrt(acc * (1.0 - acc) / n) if n > 0 else 0.0
    completion_stats = summarize_token_stats([int(it.get("completion_tokens") or 0) for it in valid])
    reasoning_stats = summarize_token_stats([int(it.get("reasoning_tokens") or 0) for it in valid])
    prompt_tokens = [int(it.get("prompt_tokens") or 0) for it in valid]
    finish_counts = collections.Counter(str(it.get("finish_reason")) for it in valid)
    summary: Dict[str, Any] = {
        "n": n,
        "correct": correct,
        "accuracy": acc,
        "stderr": stderr,
        "wilson95": {"low": lo, "high": hi, "halfwidth": (hi - lo) / 2.0},
        "errors": errors,
        "completion_tokens": completion_stats,
        "reasoning_tokens": reasoning_stats,
        "tokens_per_correct": (completion_stats["total"] / correct) if correct > 0 else None,
        "prompt_tokens_mean": (sum(prompt_tokens) / len(prompt_tokens)) if prompt_tokens else 0.0,
        "finish_reason_counts": dict(sorted(finish_counts.items())),
        "truncated": int(finish_counts.get("length", 0)),
        "throughput_completion_tokens_per_s": (completion_stats["total"] / elapsed_s) if elapsed_s > 0 else 0.0,
        "elapsed_s": elapsed_s,
    }
    if task == "humaneval":
        summary["pass_at_1"] = acc
        failures = collections.Counter(
            str(it.get("sandbox_reason") or "error") for it in valid if not it.get("correct")
        )
        summary["sandbox_failures"] = dict(sorted(failures.items()))
        summary["sandbox_mode"] = valid[0].get("sandbox_mode") if valid else None
    if task == "gsm8k":
        summary["extraction_failed"] = sum(1 for it in valid if it.get("pred") is None)
    return summary


def summarize_task(task: str, items: List[Dict[str, Any]], elapsed_s: float) -> Dict[str, Any]:
    if task in ("mmlu", "arc_c"):
        return summarize_scoring_task(task, items, elapsed_s)
    return summarize_generation_task(task, items, elapsed_s)


def print_task_summary(task: str, summary: Dict[str, Any]) -> None:
    acc = summary.get("accuracy", 0.0)
    ci = summary.get("wilson95") or {}
    label = "pass@1" if task == "humaneval" else "accuracy"
    print(
        f"[{task}] {label}={acc:.4f} ({summary.get('correct')}/{summary.get('n')}) "
        f"Wilson95=[{ci.get('low', 0):.4f}, {ci.get('high', 0):.4f}] "
        f"±SE={summary.get('stderr', 0):.4f} errors={summary.get('errors', 0)} "
        f"elapsed={summary.get('elapsed_s', 0):.1f}s",
        flush=True,
    )
    c = summary.get("completion_tokens")
    if c:
        print(
            f"[{task}] completion_tokens mean={c['mean']:.1f} median={c['median']:.1f} "
            f"p95={c['p95']:.1f} total={c['total']} "
            f"reasoning_mean={summary.get('reasoning_tokens', {}).get('mean', 0.0):.1f} "
            f"tokens/correct={summary.get('tokens_per_correct')} "
            f"throughput={summary.get('throughput_completion_tokens_per_s', 0):.1f} tok/s",
            flush=True,
        )
        if task == "humaneval":
            print(f"[{task}] sandbox_failures={summary.get('sandbox_failures')}", flush=True)
        if task == "gsm8k":
            print(
                f"[{task}] truncated={summary.get('truncated')} extraction_failed={summary.get('extraction_failed')} "
                f"finish={summary.get('finish_reason_counts')}",
                flush=True,
            )
    else:
        print(
            f"[{task}] prompt_tokens mean={summary.get('prompt_tokens', {}).get('mean', 0):.1f} "
            f"cached_tokens hit_fraction={summary.get('cached_tokens', {}).get('hit_fraction', 0):.3f} "
            f"missing_choice_items={summary.get('missing_choice_items')} "
            f"all_missing_items={summary.get('all_missing_items')}",
            flush=True,
        )


def prepare_task_items(task: str, args: argparse.Namespace) -> List[Dict[str, Any]]:
    items = load_jsonl(TASK_FILES[task])
    if args.limit is not None and args.limit > 0 and args.limit < len(items):
        rng = random.Random(args.seed)
        items = rng.sample(items, args.limit)
    if task == "mmlu":
        # Group by subject so consecutive requests share the 5-shot prefix in the server's prefix cache.
        items.sort(key=lambda it: (str(it["subject"]), str(it["id"])))
    else:
        items.sort(key=lambda it: str(it["id"]))
    return items


def run_task(
    task: str,
    items: List[Dict[str, Any]],
    args: argparse.Namespace,
    client: HttpClient,
    model_name: str,
    ctx: Dict[str, Any],
    existing_items: List[Dict[str, Any]],
    state: Dict[str, Any],
    out_path: Path,
) -> List[Dict[str, Any]]:
    total = len(items)
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    for it in existing_items or []:
        if isinstance(it, dict) and it.get("id") and not it.get("error"):
            existing_by_id[str(it["id"])] = it

    collected: Dict[str, Dict[str, Any]] = {}
    pending: List[Dict[str, Any]] = []
    for item in items:
        prev = existing_by_id.get(str(item["id"]))
        if prev is not None:
            collected[str(item["id"])] = prev
        else:
            pending.append(item)

    t0 = time.perf_counter()
    print(
        f"=== TASK {task}: {total} items ({len(collected)} resumed, {len(pending)} to run) ===",
        flush=True,
    )
    if not pending:
        return [collected[str(it["id"])] for it in items]

    worker = (
        make_scoring_worker(task, args, client, model_name, ctx)
        if task in ("mmlu", "arc_c")
        else make_generation_worker(task, args, client, model_name, ctx)
    )

    # Preflight the first pending item synchronously: catches HTTP 400 contract errors
    # (e.g. Muse batching rejecting logprobs) before launching thousands of requests.
    first_item = pending[0]
    try:
        first_result = worker(first_item)
    except SystemExit:
        raise
    except ApiError as exc:
        if exc.status == 400 and "logprobs" in exc.message and "Muse" in exc.message:
            raise SystemExit(
                "Server rejected logprobs because Muse batching is active (--max-concurrent > 1). "
                "Restart xe-serve with --max-concurrent 1 to run MMLU/ARC-C scoring, or skip logprob tasks. "
                f"Server message: {exc.message}"
            ) from exc
        raise SystemExit(f"Preflight request for {task} failed: {exc}") from exc
    except Exception as exc:
        hint = ""
        if task in ("mmlu", "arc_c"):
            hint = (
                " Hint: scoring uses max_tokens=1 + logprobs (echo is unsupported by xe-serve); "
                "try --score-endpoint chat (default, thinking off) or check --score-top-logprobs <= 20."
            )
        raise SystemExit(f"Preflight request for {task} failed: {type(exc).__name__}: {exc}.{hint}") from exc
    collected[str(first_item["id"])] = first_result
    print(
        f"[{task}] preflight ok: id={first_result.get('id')} "
        f"pred={first_result.get('pred', first_result.get('passed'))} "
        f"prompt_tokens={first_result.get('prompt_tokens')} cached={first_result.get('cached_tokens')}"
        + (f" completion_tokens={first_result.get('completion_tokens')}" if task in ("gsm8k", "humaneval") else ""),
        flush=True,
    )

    rest = pending[1:]
    save_every = max(1, min(500, max(1, total // 20)))
    last_save = 0
    consecutive_errors = 0

    def save_partial() -> None:
        ordered = [collected[str(it["id"])] for it in items if str(it["id"]) in collected]
        state.setdefault("tasks", {})[task] = {
            "partial": True,
            "n_expected": total,
            "n_completed": len(ordered),
            "elapsed_s": time.perf_counter() - t0,
            "items": ordered,
        }
        atomic_write_json(out_path, state)

    if rest:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
            future_map = {ex.submit(worker, item): item for item in rest}
            for fut in as_completed(future_map):
                item = future_map[fut]
                try:
                    res = fut.result()
                    consecutive_errors = 0
                except ApiError as exc:
                    if exc.status == 400:
                        raise SystemExit(
                            f"Task {task} aborted: server rejected request with HTTP 400: {exc.message}"
                        ) from exc
                    consecutive_errors += 1
                    res = {"id": item["id"], "error": str(exc)}
                    if consecutive_errors >= 5:
                        raise SystemExit(
                            f"Task {task} aborted after {consecutive_errors} consecutive errors; last: {exc}"
                        )
                except Exception as exc:  # parse error etc.
                    consecutive_errors += 1
                    res = {"id": item["id"], "error": f"{type(exc).__name__}: {exc}"}
                    if consecutive_errors >= 5:
                        raise SystemExit(
                            f"Task {task} aborted after {consecutive_errors} consecutive errors; last: {res['error']}"
                        )
                collected[str(item["id"])] = res
                done = len(collected)
                if done - last_save >= save_every and done < total:
                    last_save = done
                    save_partial()
                    elapsed = time.perf_counter() - t0
                    rate = done / elapsed if elapsed > 0 else 0.0
                    eta = (total - done) / rate if rate > 0 else 0.0
                    print(
                        f"[{task}] {done}/{total} ({100 * done / total:.1f}%) "
                        f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                        flush=True,
                    )

    ordered = [collected[str(it["id"])] for it in items]
    elapsed = time.perf_counter() - t0
    return ordered


# ---------------------------------------------------------------------------
# Comparison (Wilson + exact McNemar + token efficiency)
# ---------------------------------------------------------------------------

def _item_correct(item: Dict[str, Any]) -> Optional[bool]:
    if item.get("error"):
        return None
    if "correct" in item:
        return bool(item["correct"])
    if "passed" in item:
        return bool(item["passed"])
    return None


def compare_runs(current: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "baseline_model_label": baseline.get("model_label"),
        "current_model_label": current.get("model_label"),
        "direction": "delta = current - baseline",
        "tasks": {},
    }
    current_tasks = current.get("tasks") or {}
    baseline_tasks = baseline.get("tasks") or {}
    for task in ALL_TASKS:
        if task not in current_tasks or task not in baseline_tasks:
            continue
        cur_items = current_tasks[task].get("items") or []
        base_items = baseline_tasks[task].get("items") or []
        if not cur_items or not base_items:
            continue
        cur_by_id = {str(it["id"]): it for it in cur_items if it.get("id")}
        base_by_id = {str(it["id"]): it for it in base_items if it.get("id")}
        common_ids = sorted(set(cur_by_id) & set(base_by_id))
        paired = [
            (cur_by_id[i], base_by_id[i])
            for i in common_ids
            if _item_correct(cur_by_id[i]) is not None and _item_correct(base_by_id[i]) is not None
        ]
        if not paired:
            continue
        cur_correct = sum(1 for c, _ in paired if _item_correct(c))
        base_correct = sum(1 for _, b in paired if _item_correct(b))
        b = sum(1 for c, base in paired if _item_correct(c) and not _item_correct(base))
        c = sum(1 for cur, base in paired if not _item_correct(cur) and _item_correct(base))
        both_correct = sum(1 for cur, base in paired if _item_correct(cur) and _item_correct(base))
        both_wrong = len(paired) - both_correct - b - c
        n = len(paired)
        cur_acc = cur_correct / n
        base_acc = base_correct / n
        p_value = mcnemar_exact_p(b, c)
        cur_lo, cur_hi = wilson_ci(cur_correct, n)
        base_lo, base_hi = wilson_ci(base_correct, n)

        def tokens_mean(items: List[Dict[str, Any]]) -> Optional[float]:
            vals = [int(it.get("completion_tokens") or 0) for it in items if not it.get("error") and "completion_tokens" in it]
            if not vals:
                return None
            return sum(vals) / len(vals)

        cur_tokens = tokens_mean([x for x, _ in paired])
        base_tokens = tokens_mean([y for _, y in paired])
        cur_summary = current_tasks[task]
        base_summary = baseline_tasks[task]
        entry: Dict[str, Any] = {
            "n_current": len(cur_items),
            "n_baseline": len(base_items),
            "n_paired": n,
            "current_accuracy": cur_acc,
            "baseline_accuracy": base_acc,
            "delta_accuracy": cur_acc - base_acc,
            "current_wilson95": {"low": cur_lo, "high": cur_hi},
            "baseline_wilson95": {"low": base_lo, "high": base_hi},
            "paired_table": {
                "both_correct": both_correct,
                "current_only_correct_b": b,
                "baseline_only_correct_c": c,
                "both_wrong": both_wrong,
            },
            "mcnemar_exact_p": p_value,
            "significant_p_lt_0_05": p_value < 0.05,
            "verdict": "significant" if p_value < 0.05 else "not_significant",
        }
        if cur_tokens is not None and base_tokens is not None:
            entry["completion_tokens"] = {
                "current_mean": cur_tokens,
                "baseline_mean": base_tokens,
                "delta_mean": cur_tokens - base_tokens,
                "ratio": (cur_tokens / base_tokens) if base_tokens > 0 else None,
            }
        if "completion_tokens" in cur_summary and "completion_tokens" in base_summary:
            cur_tpc = cur_summary.get("tokens_per_correct")
            base_tpc = base_summary.get("tokens_per_correct")
            entry["tokens_per_correct"] = {
                "current": cur_tpc,
                "baseline": base_tpc,
                "ratio": (cur_tpc / base_tpc) if (cur_tpc is not None and base_tpc) else None,
            }
            entry["completion_tokens"]["delta_mean"] = cur_tokens - base_tokens if (cur_tokens is not None and base_tokens is not None) else None
        result["tasks"][task] = entry
    return result


def print_comparison(comp: Dict[str, Any]) -> None:
    print("\n=== PAIRED COMPARISON (current - baseline) ===", flush=True)
    print(f"baseline: {comp.get('baseline_model_label')}  current: {comp.get('current_model_label')}")
    for task, e in comp.get("tasks", {}).items():
        tbl = e["paired_table"]
        print(
            f"[{task}] current={e['current_accuracy']:.4f} baseline={e['baseline_accuracy']:.4f} "
            f"delta={e['delta_accuracy']:+.4f} b={tbl['current_only_correct_b']} "
            f"c={tbl['baseline_only_correct_c']} McNemar_p={e['mcnemar_exact_p']:.4g} "
            f"({e['verdict']})"
        )
        ct = e.get("completion_tokens")
        if ct:
            print(
                f"[{task}] completion_tokens current={ct['current_mean']:.1f} baseline={ct['baseline_mean']:.1f} "
                f"delta={ct['delta_mean']:+.1f} ratio={ct['ratio']}"
            )
    print("", flush=True)


# ---------------------------------------------------------------------------
# Self-test (CPU-only, no server, no GPU)
# ---------------------------------------------------------------------------

def run_humaneval_canonical_verify(write_receipt: bool = True) -> Dict[str, Any]:
    items = load_jsonl(TASK_FILES["humaneval"])
    results: List[Dict[str, Any]] = []

    def one(item: Dict[str, Any]) -> Dict[str, Any]:
        code = str(item["prompt"]) + str(item["canonical_solution"])
        script = build_humaneval_script(code, str(item["test"]), str(item["entry_point"]))
        sb = run_code_sandbox(script, timeout_s=10.0, sandbox_mode="bwrap")
        return {
            "id": item["id"],
            "passed": sb["passed"],
            "reason": sb["reason"],
            "duration_ms": round(sb["duration_ms"], 2),
            "sandbox_mode": sb["sandbox_mode"],
        }

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for res in ex.map(one, items):
            results.append(res)
    passed = sum(1 for r in results if r["passed"])
    receipt = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task": "humaneval_canonical_solutions_sandbox_verify",
        "n": len(items),
        "passed": passed,
        "mode": results[0]["sandbox_mode"] if results else None,
        "failures": [r for r in results if not r["passed"]],
    }
    if write_receipt:
        atomic_write_json(DATASETS_DIR / "humaneval_sandbox_canonical_verify.json", receipt)
    return receipt


def self_test() -> None:
    checks_passed = 0

    def ok(name: str, cond: bool, detail: str = "") -> None:
        nonlocal checks_passed
        if not cond:
            raise AssertionError(f"SELF-TEST FAIL [{name}] {detail}")
        checks_passed += 1
        print(f"PASS {name}" + (f" ({detail})" if detail else ""))

    # 1. Dataset counts and integrity on disk (skipped when datasets have not been prepared)
    datasets_ready = (
        all(p.exists() for p in TASK_FILES.values())
        and (JSONL_DIR / "mmlu_dev.jsonl").exists()
        and MANIFEST_PATH.exists()
    )
    if datasets_ready:
        counts = {
            "mmlu_test": len(load_jsonl(JSONL_DIR / "mmlu_test.jsonl")),
            "mmlu_dev": len(load_jsonl(JSONL_DIR / "mmlu_dev.jsonl")),
            "gsm8k_test": len(load_jsonl(JSONL_DIR / "gsm8k_test.jsonl")),
            "arc_c_test": len(load_jsonl(JSONL_DIR / "arc_c_test.jsonl")),
            "humaneval_test": len(load_jsonl(JSONL_DIR / "humaneval_test.jsonl")),
        }
        ok("dataset_counts", counts == EXPECTED_COUNTS, json.dumps(counts))

        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        hashes_ok = True
        for src in manifest.get("sources", []):
            p = BASE_DIR / src["jsonl_file"]
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h != src["jsonl_sha256"] or src["jsonl_rows"] != EXPECTED_COUNTS[src["key"]]:
                hashes_ok = False
        ok("dataset_manifest_hashes", hashes_ok, f"{len(manifest.get('sources', []))} files")

        mmlu_items = load_jsonl(TASK_FILES["mmlu"])
        mmlu_dev = load_jsonl(JSONL_DIR / "mmlu_dev.jsonl")
        subjects = {it["subject"] for it in mmlu_items}
        dev_counts = collections.Counter(it["subject"] for it in mmlu_dev)
        ok(
            "mmlu_integrity",
            len(subjects) == 57
            and set(dev_counts.values()) == {5}
            and all(len(it["choices"]) == 4 and 0 <= int(it["answer"]) < 4 for it in mmlu_items),
            f"57 subjects, dev 5/subject",
        )
        gsm_items = load_jsonl(TASK_FILES["gsm8k"])
        ok(
            "gsm8k_integrity",
            all("####" in it["answer"] and it.get("gold") for it in gsm_items)
            and all(numbers_equal(extract_final_number("#### " + it["gold"]), it["gold"]) for it in gsm_items),
            "1319 golds parsed",
        )
        arc_items = load_jsonl(TASK_FILES["arc_c"])
        ok(
            "arc_integrity",
            all(
                it["answer_letter"] in it["labels"]
                and 0 <= int(it["answer"]) < len(it["choices"])
                and len(it["labels"]) == len(it["choices"])
                for it in arc_items
            ),
            "1172 rows valid",
        )
        he_items = load_jsonl(TASK_FILES["humaneval"])
        ok(
            "humaneval_integrity",
            all(it["entry_point"] and "def check(" in it["test"] and f"def {it['entry_point']}(" in it["prompt"] for it in he_items),
            "164 rows valid",
        )
    else:
        print("SKIP dataset_* integrity checks (datasets not prepared; run prepare_datasets.py to enable)")
        mmlu_items = [
            {"id": "synthetic_mmlu", "subject": "synthetic_subject", "question": "1 + 1 = ?",
             "choices": ["1", "2", "3", "4"], "answer": 1}
        ]
        mmlu_dev = [dict(mmlu_items[0], id=f"synthetic_dev_{i}") for i in range(5)]
        gsm_items = [{"id": "synthetic_gsm", "question": "2 + 2 = ?"}]
        arc_items = [{"id": "synthetic_arc", "question": "2 + 2 = ?", "choices": ["3", "4"], "labels": ["A", "B"]}]
        he_items = [{
            "id": "synthetic_he",
            "entry_point": "add_one",
            "prompt": "def add_one(x):\n",
            "canonical_solution": "    return x + 1\n",
            "test": "def check(candidate):\n    assert candidate(1) == 2\n",
        }]

    # 2. Numeric extraction / equality unit tests
    numeric_cases = [
        ("Janet sells 16 - 3 - 4 = 9 duck eggs a day.\n#### 18", "18"),
        ("The total is $1,234.50.", "1234.5"),
        ("Final answer: \\boxed{-7}", "-7"),
        ("#### 1,500", "1500"),
        ("Steps: 10 + 20 = 30", "30"),
        ("No number here", None),
        ("#### -0", "0"),
    ]
    for text, expected in numeric_cases:
        got = extract_final_number(text)
        ok("extract_final_number", got == expected, f"{text[:28]!r} -> {got!r} (expected {expected!r})")
    ok("numbers_equal", numbers_equal("18", "18.0") and numbers_equal("1234.5", "1234.50") and not numbers_equal("17.999", "18"), "decimal equality")

    # 3. Logprob response parsing & choice scoring
    chat_resp = {
        "choices": [{
            "logprobs": {"content": [{
                "token": " B",
                "logprob": -0.2,
                "top_logprobs": [
                    {"token": " B", "logprob": -0.2},
                    {"token": "A", "logprob": -1.8},
                    {"token": " C", "logprob": -2.5},
                    {"token": "D", "logprob": -3.0},
                ],
            }]}
        }]
    }
    tops, chosen, chosen_lp = parse_logprob_response(chat_resp, "chat")
    scores, pred, missing = score_choices(tops, list(MMLU_LABELS))
    ok(
        "parse_chat_logprobs",
        chosen == " B" and abs((chosen_lp or 0) - (-0.2)) < 1e-12 and pred == "B" and not missing
        and abs(scores["B"] - (-0.2)) < 1e-9
        and abs(scores["A"] - (-1.8)) < 1e-9,
        f"pred={pred}",
    )

    comp_resp = {
        "choices": [{
            "logprobs": {
                "tokens": [" C"],
                "token_ids": [999],
                "token_logprobs": [-0.1],
                "top_logprobs": [{" C": -0.1, "C": -2.0, "A": -3.0, "B": -3.5, "D": -4.0}],
                "text_offset": [0],
            }
        }]
    }
    tops2, _, _ = parse_logprob_response(comp_resp, "completions")
    scores2, pred2, missing2 = score_choices(tops2, list(MMLU_LABELS))
    expected_c = -0.1 + math.log(1.0 + math.exp(-1.9))
    ok(
        "parse_completions_logprobs_logsumexp",
        pred2 == "C" and not missing2 and abs(scores2["C"] - expected_c) < 1e-9,
        f"C={scores2['C']:.6f}",
    )

    missing_resp = {
        "choices": [{
            "logprobs": {"content": [{
                "token": "A",
                "logprob": -0.5,
                "top_logprobs": [
                    {"token": "A", "logprob": -0.5},
                    {"token": "B", "logprob": -1.0},
                ],
            }]}
        }]
    }
    tops3, _, _ = parse_logprob_response(missing_resp, "chat")
    scores3, pred3, missing3 = score_choices(tops3, list(MMLU_LABELS))
    ok(
        "missing_choice_floor",
        pred3 == "A" and set(missing3) == {"C", "D"} and scores3["C"] == scores3["D"] == -2.0,
        f"missing={missing3}",
    )

    # 4. Wilson CI / McNemar exact p
    lo, hi = wilson_ci(50, 100)
    ok("wilson_ci_50_100", abs(lo - 0.403832) < 1e-4 and abs(hi - 0.596168) < 1e-4, f"[{lo:.6f}, {hi:.6f}]")
    lo0, hi0 = wilson_ci(0, 10)
    ok("wilson_ci_0_10", lo0 == 0.0 and abs(hi0 - 0.277533) < 1e-4, f"[{lo0:.6f}, {hi0:.6f}]")
    lo_sym, hi_sym = wilson_ci(10, 10)
    ok("wilson_ci_10_10", abs(lo_sym - (1.0 - hi0)) < 1e-9 and abs(hi_sym - 1.0) < 1e-9, f"[{lo_sym:.6f}, {hi_sym:.6f}]")

    p_10_2 = mcnemar_exact_p(10, 2)
    expected_p = 2.0 * (1 + 12 + 66) / 4096.0
    ok("mcnemar_exact_10_2", abs(p_10_2 - expected_p) < 1e-12 and p_10_2 < 0.05, f"p={p_10_2:.6f}")
    ok(
        "mcnemar_exact_symmetry",
        mcnemar_exact_p(2, 10) == p_10_2
        and mcnemar_exact_p(5, 5) == 1.0
        and mcnemar_exact_p(0, 0) == 1.0,
        "symmetry + edge cases",
    )

    # 5. Prompt builders + HumanEval code extraction
    dev_by_subject = load_mmlu_dev_by_subject() if datasets_ready else {"synthetic_subject": mmlu_dev}
    first_mmlu = mmlu_items[0]
    p5 = build_mmlu_prompt(first_mmlu, dev_by_subject[first_mmlu["subject"]], 5)
    p0 = build_mmlu_prompt(first_mmlu, dev_by_subject[first_mmlu["subject"]], 0)
    ok(
        "mmlu_prompt_shot_counts",
        p5.count("Answer:") == 6 and p0.count("Answer:") == 1 and p5.endswith("Answer:") and p0.endswith("Answer:"),
        "5-shot has 5 example answers + 1 query",
    )
    arc_prompt = build_arc_prompt(arc_items[0])
    ok(
        "arc_prompt",
        arc_items[0]["question"] in arc_prompt and arc_prompt.endswith("Answer:")
        and all(c in arc_prompt for c in arc_items[0]["choices"]),
        "0-shot ARC-C",
    )
    ok(
        "gsm8k_humaneval_prompts",
        gsm_items[0]["question"] in build_gsm8k_prompt(gsm_items[0])
        and he_items[0]["prompt"] in build_humaneval_prompt(he_items[0]),
        "question/prompt embedded",
    )
    he0 = he_items[0]
    fenced = "Here is the code:\n```python\n" + he0["prompt"] + he0["canonical_solution"] + "```\n"
    extracted = extract_python_code(fenced, he0["entry_point"])
    ok(
        "extract_python_code",
        f"def {he0['entry_point']}(" in extracted and "Here is the code" not in extracted,
        "fenced block extracted",
    )

    # 6. Sandbox unit tests (bwrap network + write isolation, timeout, pass/fail)
    ok("bwrap_available", shutil.which("bwrap") is not None, str(shutil.which("bwrap")))
    iso_script = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
        "    raise SystemExit(3)\n"
        "except OSError:\n"
        "    pass\n"
        "try:\n"
        "    open('/etc/xe_eval_probe', 'w')\n"
        "    raise SystemExit(4)\n"
        "except OSError:\n"
        "    pass\n"
        "open('local_ok.txt', 'w').write('ok')\n"
    )
    iso = run_code_sandbox(iso_script, timeout_s=5.0, sandbox_mode="bwrap")
    ok("sandbox_isolation", iso["passed"] and iso["sandbox_mode"] == "bwrap", f"reason={iso['reason']}" + ("" if iso["passed"] else f" stderr={iso['stderr_tail']!r}"))
    timeout_res = run_code_sandbox("while True:\n    pass\n", timeout_s=0.5, sandbox_mode="bwrap")
    ok("sandbox_timeout", (not timeout_res["passed"]) and timeout_res["reason"] == "timeout", f"reason={timeout_res['reason']}")

    for he in (he_items[:3] if datasets_ready else he_items):
        res = evaluate_humaneval_response(he, f"```python\n{he['prompt']}{he['canonical_solution']}\n```", timeout_s=10.0, sandbox_mode="bwrap")
        ok(f"sandbox_canonical_{he['id']}", bool(res["passed"]), f"reason={res['reason']}")
    wrong_code = (
        "```python\ndef has_close_elements(numbers, threshold):\n    return False\n```"
        if datasets_ready
        else "```python\ndef add_one(x):\n    return x\n```"
    )
    bad_res = evaluate_humaneval_response(he0, wrong_code, timeout_s=10.0, sandbox_mode="bwrap")
    ok("sandbox_detects_wrong_code", not bad_res["passed"], f"reason={bad_res['reason']}")

    # 7. compare_runs synthetic test
    def syn(label: str, correct_flags: List[bool], tokens: List[int]) -> Dict[str, Any]:
        items = []
        for i, (flag, tok) in enumerate(zip(correct_flags, tokens)):
            items.append({
                "id": f"x{i}",
                "correct": flag,
                "completion_tokens": tok,
                "error": None,
            })
        n = len(items)
        k = sum(correct_flags)
        return {
            "schema_version": SCHEMA_VERSION,
            "model_label": label,
            "tasks": {
                "gsm8k": {
                    "n": n,
                    "correct": k,
                    "accuracy": k / n,
                    "completion_tokens": summarize_token_stats(tokens),
                    "tokens_per_correct": (sum(tokens) / k) if k else None,
                    "items": items,
                }
            },
        }

    base = syn("bf16", [True] * 8 + [False, False], [100] * 8 + [200, 200])
    cur = syn("exl3", [True] * 8 + [True, False], [100] * 8 + [200, 300])
    comp = compare_runs(cur, base)
    e = comp["tasks"]["gsm8k"]
    ok(
        "compare_runs_synthetic",
        e["paired_table"]["current_only_correct_b"] == 1
        and e["paired_table"]["baseline_only_correct_c"] == 0
        and abs(e["delta_accuracy"] - 0.1) < 1e-12
        and abs(e["mcnemar_exact_p"] - 1.0) < 1e-12
        and abs(e["completion_tokens"]["delta_mean"] - 10.0) < 1e-9,
        f"b={e['paired_table']['current_only_correct_b']} delta={e['delta_accuracy']:+.2f} p={e['mcnemar_exact_p']} tok_delta={e['completion_tokens']['delta_mean']:+.1f}",
    )

    print(f"SELF-TEST OK ({checks_passed} checks passed; zero GPU touched)", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Real downstream benchmark suite for OpenAI-compatible LLM servers (MMLU/GSM8K/ARC-C/HumanEval + token efficiency).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="OpenAI-compatible server HTTP base URL.")
    ap.add_argument("--model-label", default="model", help="Label stored in output JSON (e.g. bf16, exl3_4.17, kroq_4.0).")
    ap.add_argument("--concurrency", type=int, default=16, help="Concurrent HTTP requests (match server --max-concurrent).")
    ap.add_argument(
        "--tasks",
        default="mmlu,gsm8k,arc_c,humaneval",
        help="Comma-separated tasks: mmlu,gsm8k,arc_c,humaneval",
    )
    ap.add_argument("--out", default=None, help="Output JSON path. Default: results/<model-label>.json")
    ap.add_argument("--compare-json", default=None, help="Baseline JSON to compare against (Wilson 95%% CI + McNemar).")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out JSON (same config fingerprint).")
    ap.add_argument("--api-key", default=os.environ.get("XE_SERVE_API_KEY"), help="Optional bearer token for authenticated OpenAI-compatible endpoints.")
    ap.add_argument("--serve-model-name", default=None, help="Model name sent in request body (default: auto from /v1/models).")
    ap.add_argument("--limit", type=int, default=None, help="Run only N deterministically sampled items per task (smoke test).")
    ap.add_argument("--seed", type=int, default=42, help="Seed for --limit sampling.")
    ap.add_argument(
        "--score-endpoint",
        choices=("chat", "completions"),
        default="chat",
        help="Endpoint for MMLU/ARC-C logprob scoring. 'chat' disables thinking and avoids special-token empty logprobs.",
    )
    ap.add_argument("--score-top-logprobs", type=int, default=20, help="top_logprobs count (1..20; server cap is 20).")
    ap.add_argument("--mmlu-shots", type=int, default=5, choices=(0, 1, 2, 3, 4, 5), help="MMLU few-shot count from dev split (5 = standard).")
    ap.add_argument("--thinking", choices=("off", "on"), default="off", help="Thinking mode for GSM8K/HumanEval generation.")
    ap.add_argument("--gsm8k-max-tokens", type=int, default=2048, help="Max completion tokens for GSM8K.")
    ap.add_argument("--humaneval-max-tokens", type=int, default=1024, help="Max completion tokens for HumanEval.")
    ap.add_argument("--timeout", type=float, default=900.0, help="Per-request HTTP timeout in seconds.")
    ap.add_argument("--request-retries", type=int, default=2, help="Network/5xx retry count per request.")
    ap.add_argument(
        "--humaneval-sandbox",
        choices=("bwrap", "rlimit-only"),
        default="bwrap",
        help="HumanEval test sandbox. 'bwrap' blocks network + host writes; 'rlimit-only' is an unsafe fallback.",
    )
    ap.add_argument("--humaneval-sandbox-timeout", type=float, default=10.0, help="Per-test sandbox timeout in seconds.")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only unit/self tests (no server, no GPU) and exit.")
    ap.add_argument(
        "--verify-humaneval-canonical",
        action="store_true",
        help="CPU-only: run all 164 canonical HumanEval solutions through the sandbox scorer and exit.",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.self_test:
        self_test()
        return 0

    if args.verify_humaneval_canonical:
        receipt = run_humaneval_canonical_verify(write_receipt=True)
        print(json.dumps({k: receipt[k] for k in ("n", "passed", "mode")}, indent=2))
        if receipt["passed"] != receipt["n"]:
            print("FAILURES:", json.dumps(receipt["failures"], indent=2))
            return 1
        print("HUMANEVAL CANONICAL SANDBOX VERIFY OK")
        return 0

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in ALL_TASKS]
    if unknown:
        raise SystemExit(f"Unknown tasks: {unknown}; valid: {list(ALL_TASKS)}")
    if not (1 <= args.score_top_logprobs <= 20):
        raise SystemExit("--score-top-logprobs must be in 1..20 (xe-serve server cap)")

    manifest_bytes = MANIFEST_PATH.read_bytes() if MANIFEST_PATH.exists() else b"{}"
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()

    client = HttpClient(args.base_url, api_key=args.api_key, timeout=args.timeout, retries=args.request_retries)
    server_model = args.serve_model_name
    server_info: Dict[str, Any] = {}
    try:
        models = client.get_json("/v1/models", timeout=15.0)
        data = models.get("data") or []
        if data and isinstance(data[0], dict) and data[0].get("id"):
            server_info["model_id"] = data[0]["id"]
            server_info["n_ctx"] = (data[0].get("meta") or {}).get("n_ctx")
        if not server_model:
            server_model = server_info.get("model_id") or "local"
    except Exception as exc:
        raise SystemExit(
            f"Cannot reach OpenAI-compatible server at {args.base_url}/v1/models: {exc}\n"
            "Start the server first (or run --self-test for CPU-only checks)."
        )
    model_name = server_model

    out_path = Path(args.out) if args.out else (BASE_DIR / "results" / f"{args.model_label}.json")
    config = build_config(args, tasks, manifest_hash, model_name)
    config["concurrency"] = args.concurrency
    config["base_url"] = args.base_url
    fingerprint = config_fingerprint(config)

    state: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_label": args.model_label,
        "base_url": args.base_url,
        "server_model": server_info,
        "config": config,
        "config_fingerprint": fingerprint,
        "tasks": {},
    }
    existing_tasks: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if prev.get("config_fingerprint") != fingerprint:
            raise SystemExit(
                f"--resume config mismatch for {out_path}: existing fingerprint "
                f"{prev.get('config_fingerprint')} != current {fingerprint}. Use a new --out path."
            )
        if prev.get("model_label") != args.model_label:
            raise SystemExit(
                f"--resume model-label mismatch: existing {prev.get('model_label')!r} vs {args.model_label!r}"
            )
        existing_tasks = prev.get("tasks") or {}
        print(f"[resume] loaded partial results from {out_path}", flush=True)

    ctx: Dict[str, Any] = {
        "mmlu_dev": load_mmlu_dev_by_subject(),
        "mmlu_shots": args.mmlu_shots,
    }

    print(
        f"model_label={args.model_label} server_model={model_name} base_url={args.base_url} "
        f"concurrency={args.concurrency} tasks={tasks} score_endpoint={args.score_endpoint} "
        f"mmlu_shots={args.mmlu_shots} thinking={args.thinking}",
        flush=True,
    )

    overall_t0 = time.perf_counter()
    for idx, task in enumerate(tasks, 1):
        print(f"\n--- [{idx}/{len(tasks)}] {task} ---", flush=True)
        items = prepare_task_items(task, args)
        existing = (existing_tasks.get(task) or {}).get("items") or []
        prev_task = existing_tasks.get(task) or {}
        if not prev_task.get("partial") and prev_task.get("items") and len(prev_task["items"]) == len(items):
            # Already complete in resume file.
            ordered = prev_task["items"]
            elapsed = float(prev_task.get("elapsed_s") or 0.0)
            summary = summarize_task(task, ordered, elapsed)
            state["tasks"][task] = summary
            state["tasks"][task]["items"] = ordered
            atomic_write_json(out_path, state)
            print_task_summary(task, summary)
            continue
        if prev_task.get("items") and prev_task.get("elapsed_s"):
            state["tasks"].setdefault(task, {})["elapsed_s_before_resume"] = prev_task["elapsed_s"]
        task_t0 = time.perf_counter()
        ordered = run_task(task, items, args, client, model_name, ctx, existing, state, out_path)
        elapsed = time.perf_counter() - task_t0
        if prev_task.get("partial") and prev_task.get("elapsed_s"):
            elapsed += float(prev_task["elapsed_s"])
        summary = summarize_task(task, ordered, elapsed)
        summary["items"] = ordered
        state["tasks"][task] = summary
        atomic_write_json(out_path, state)
        print_task_summary(task, summary)

    state["total_elapsed_s"] = round(time.perf_counter() - overall_t0, 2)
    if args.compare_json:
        baseline_path = Path(args.compare_json)
        if not baseline_path.exists():
            raise SystemExit(f"--compare-json not found: {baseline_path}")
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        comparison = compare_runs(state, baseline)
        state["comparison"] = comparison
        print_comparison(comparison)
    atomic_write_json(out_path, state)
    print(f"\n[done] wrote {out_path} (total {state['total_elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
