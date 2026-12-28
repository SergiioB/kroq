#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Download + normalize the four downstream benchmark datasets (tiny, CPU-only).

Outputs canonical JSONL + raw parquet provenance in:
  ./datasets/ (relative to this script)

Datasets (test split counts are asserted):
  * MMLU (cais/mmlu, config=all): test = 14,042, dev = 285 (5 per subject, 57 subjects)
  * GSM8K (openai/gsm8k, config=main): test = 1,319
  * ARC-Challenge (allenai/ai2_arc, config=ARC-Challenge): test = 1,172
  * HumanEval (openai/openai_humaneval): test = 164

Total raw parquet download is ~4.3 MB (single stream per file). No GPU is touched.
Requires: Python 3 with pyarrow installed.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
JSONL_DIR = DATASETS_DIR / "jsonl"

EXPECTED = {
    "mmlu_test": 14042,
    "mmlu_dev": 285,
    "gsm8k_test": 1319,
    "arc_c_test": 1172,
    "humaneval_test": 164,
}

SOURCES = [
    {
        "key": "mmlu_test",
        "dataset": "cais/mmlu",
        "config": "all",
        "split": "test",
        "raw": "mmlu_all_test.parquet",
        "jsonl": "mmlu_test.jsonl",
        "url": "https://huggingface.co/api/datasets/cais/mmlu/parquet/all/test/0.parquet",
    },
    {
        "key": "mmlu_dev",
        "dataset": "cais/mmlu",
        "config": "all",
        "split": "dev",
        "raw": "mmlu_all_dev.parquet",
        "jsonl": "mmlu_dev.jsonl",
        "url": "https://huggingface.co/api/datasets/cais/mmlu/parquet/all/dev/0.parquet",
    },
    {
        "key": "gsm8k_test",
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "test",
        "raw": "gsm8k_main_test.parquet",
        "jsonl": "gsm8k_test.jsonl",
        "url": "https://huggingface.co/api/datasets/openai/gsm8k/parquet/main/test/0.parquet",
    },
    {
        "key": "arc_c_test",
        "dataset": "allenai/ai2_arc",
        "config": "ARC-Challenge",
        "split": "test",
        "raw": "arc_challenge_test.parquet",
        "jsonl": "arc_c_test.jsonl",
        "url": "https://huggingface.co/api/datasets/allenai/ai2_arc/parquet/ARC-Challenge/test/0.parquet",
    },
    {
        "key": "humaneval_test",
        "dataset": "openai/openai_humaneval",
        "config": "openai_humaneval",
        "split": "test",
        "raw": "humaneval_test.parquet",
        "jsonl": "humaneval_test.jsonl",
        "url": "https://huggingface.co/api/datasets/openai/openai_humaneval/parquet/openai_humaneval/test/0.parquet",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_single_stream(url: str, out: Path, force: bool = False) -> None:
    if out.exists() and out.stat().st_size > 0 and not force:
        print(f"  cached {out.name} ({out.stat().st_size} bytes)")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "kroq-downstream-eval/1.0"})
    t0 = time.time()
    n = 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(65536)  # single stream, 64 KiB reads
            if not chunk:
                break
            f.write(chunk)
            n += len(chunk)
    tmp.replace(out)
    print(f"  downloaded {out.name}: {n} bytes in {time.time() - t0:.1f}s")


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def convert_all(force_download: bool = False) -> Dict[str, Any]:
    try:
        import pyarrow.parquet as pq
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "pyarrow is required for parquet->jsonl conversion; use the system python3 "
            "or .venv (created with --system-site-packages): " + str(exc)
        )

    for src in SOURCES:
        print(f"[{src['key']}] {src['dataset']} / {src['config']} / {src['split']}")
        download_single_stream(src["url"], RAW_DIR / src["raw"], force=force_download)

    manifest_sources = []
    # --- MMLU test + dev ---
    mmlu_test_rows = []
    for i, r in enumerate(pq.read_table(RAW_DIR / "mmlu_all_test.parquet").to_pylist()):
        choices = list(r["choices"])
        answer = int(r["answer"])
        assert len(choices) == 4 and 0 <= answer < 4, f"bad MMLU row {i}"
        mmlu_test_rows.append({
            "id": f"mmlu_test_{i:05d}",
            "subject": str(r["subject"]),
            "question": str(r["question"]),
            "choices": [str(c) for c in choices],
            "answer": answer,
        })
    assert len(mmlu_test_rows) == EXPECTED["mmlu_test"], len(mmlu_test_rows)
    write_jsonl(JSONL_DIR / "mmlu_test.jsonl", mmlu_test_rows)

    mmlu_dev_rows = []
    for i, r in enumerate(pq.read_table(RAW_DIR / "mmlu_all_dev.parquet").to_pylist()):
        choices = list(r["choices"])
        answer = int(r["answer"])
        assert len(choices) == 4 and 0 <= answer < 4, f"bad MMLU dev row {i}"
        mmlu_dev_rows.append({
            "id": f"mmlu_dev_{i:03d}",
            "subject": str(r["subject"]),
            "question": str(r["question"]),
            "choices": [str(c) for c in choices],
            "answer": answer,
        })
    assert len(mmlu_dev_rows) == EXPECTED["mmlu_dev"], len(mmlu_dev_rows)
    assert len({r["subject"] for r in mmlu_test_rows}) == 57
    per_subject = collections.Counter(r["subject"] for r in mmlu_dev_rows)
    assert set(per_subject.values()) == {5}, per_subject
    assert set(per_subject) == {r["subject"] for r in mmlu_test_rows}
    write_jsonl(JSONL_DIR / "mmlu_dev.jsonl", mmlu_dev_rows)

    # --- GSM8K test ---
    gsm_rows = []
    for i, r in enumerate(pq.read_table(RAW_DIR / "gsm8k_main_test.parquet").to_pylist()):
        answer = str(r["answer"])
        assert "####" in answer, f"GSM8K row {i} missing ####"
        gold = answer.split("####")[-1].strip().replace(",", "")
        assert re.fullmatch(r"-?\d+(?:\.\d+)?", gold), f"GSM8K row {i} non-numeric gold: {gold!r}"
        gsm_rows.append({
            "id": f"gsm8k_test_{i:04d}",
            "question": str(r["question"]),
            "answer": answer,
            "gold": gold,
        })
    assert len(gsm_rows) == EXPECTED["gsm8k_test"], len(gsm_rows)
    write_jsonl(JSONL_DIR / "gsm8k_test.jsonl", gsm_rows)

    # --- ARC-Challenge test (normalize option labels A..E by position) ---
    arc_rows = []
    for i, r in enumerate(pq.read_table(RAW_DIR / "arc_challenge_test.parquet").to_pylist()):
        choices = r["choices"]
        texts = [str(t) for t in choices["text"]]
        orig_labels = [str(x) for x in choices["label"]]
        key = str(r["answerKey"])
        assert key in orig_labels, f"ARC row {i} answerKey {key!r} not in {orig_labels}"
        answer_idx = orig_labels.index(key)
        labels = [chr(ord("A") + j) for j in range(len(texts))]
        assert len(texts) >= 2 and 0 <= answer_idx < len(texts)
        arc_rows.append({
            "id": str(r["id"]),
            "question": str(r["question"]),
            "choices": texts,
            "labels": labels,
            "answer": answer_idx,
            "answer_letter": labels[answer_idx],
            "answer_key_original": key,
            "choice_labels_original": orig_labels,
        })
    assert len(arc_rows) == EXPECTED["arc_c_test"], len(arc_rows)
    write_jsonl(JSONL_DIR / "arc_c_test.jsonl", arc_rows)

    # --- HumanEval test ---
    he_rows = []
    for i, r in enumerate(pq.read_table(RAW_DIR / "humaneval_test.parquet").to_pylist()):
        row = {
            "id": str(r["task_id"]),
            "prompt": str(r["prompt"]),
            "canonical_solution": str(r["canonical_solution"]),
            "test": str(r["test"]),
            "entry_point": str(r["entry_point"]),
        }
        assert row["id"] and row["prompt"] and row["test"] and row["entry_point"]
        assert f"def check(" in row["test"]
        he_rows.append(row)
    assert len(he_rows) == EXPECTED["humaneval_test"], len(he_rows)
    write_jsonl(JSONL_DIR / "humaneval_test.jsonl", he_rows)

    files = {}
    for src in SOURCES:
        raw_path = RAW_DIR / src["raw"]
        jsonl_path = JSONL_DIR / src["jsonl"]
        rows = sum(1 for _ in open(jsonl_path, "r", encoding="utf-8"))
        assert rows == EXPECTED[src["key"]], (src["key"], rows)
        manifest_sources.append({
            "key": src["key"],
            "dataset": src["dataset"],
            "config": src["config"],
            "split": src["split"],
            "url": src["url"],
            "raw_file": str(raw_path.relative_to(BASE_DIR)),
            "raw_bytes": raw_path.stat().st_size,
            "raw_sha256": sha256_file(raw_path),
            "jsonl_file": str(jsonl_path.relative_to(BASE_DIR)),
            "jsonl_rows": rows,
            "jsonl_bytes": jsonl_path.stat().st_size,
            "jsonl_sha256": sha256_file(jsonl_path),
        })
        files[src["key"]] = {"raw": raw_path.name, "jsonl": jsonl_path.name, "rows": rows}

    manifest = {
        "format_version": "downstream_eval_datasets_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "expected_counts": EXPECTED,
        "verified_counts": {
            "mmlu_test": len(mmlu_test_rows),
            "mmlu_dev": len(mmlu_dev_rows),
            "gsm8k_test": len(gsm_rows),
            "arc_c_test": len(arc_rows),
            "humaneval_test": len(he_rows),
        },
        "mmlu": {
            "subjects": len({r["subject"] for r in mmlu_test_rows}),
            "dev_per_subject": 5,
            "test_answer_distribution": dict(sorted(collections.Counter(r["answer"] for r in mmlu_test_rows).items())),
        },
        "arc_c": {
            "choice_count_distribution": dict(sorted(collections.Counter(len(r["choices"]) for r in arc_rows).items())),
            "note": "Option labels normalized to A..E by original choice position; answer letter mapped accordingly.",
        },
        "sources": manifest_sources,
    }
    manifest_path = DATASETS_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"[ok] manifest: {manifest_path}")
    print(json.dumps(manifest["verified_counts"], indent=2))
    return manifest


def verify_only() -> None:
    counts = {
        "mmlu_test": sum(1 for _ in open(JSONL_DIR / "mmlu_test.jsonl", "r", encoding="utf-8")),
        "mmlu_dev": sum(1 for _ in open(JSONL_DIR / "mmlu_dev.jsonl", "r", encoding="utf-8")),
        "gsm8k_test": sum(1 for _ in open(JSONL_DIR / "gsm8k_test.jsonl", "r", encoding="utf-8")),
        "arc_c_test": sum(1 for _ in open(JSONL_DIR / "arc_c_test.jsonl", "r", encoding="utf-8")),
        "humaneval_test": sum(1 for _ in open(JSONL_DIR / "humaneval_test.jsonl", "r", encoding="utf-8")),
    }
    for k, v in EXPECTED.items():
        if counts.get(k) != v:
            raise SystemExit(f"count mismatch for {k}: {counts.get(k)} != {v}")
    print("verify ok:", json.dumps(counts))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true", help="Only verify canonical JSONL counts on disk.")
    ap.add_argument("--force-download", action="store_true", help="Re-download raw parquet even if cached.")
    args = ap.parse_args()
    if args.verify_only:
        verify_only()
        return 0
    convert_all(force_download=args.force_download)
    return 0


if __name__ == "__main__":
    sys.exit(main())
