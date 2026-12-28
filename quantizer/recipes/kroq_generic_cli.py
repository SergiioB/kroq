#!/usr/bin/env python3
"""
KroQ v1.0 Generic Overnight Quantization & Inspection CLI.

Examples:
  # 1. Read-only metadata Dry-Run Manifest on staged remote model (zero shard download!)
  python3 kroq_generic_cli.py --inspect-only \
      --model-dir /path/to/google--gemma-4-12B-it

  # 2. Overnight B70 XPU quantization + canonical KRQ1/KRZ1 export + disk 0-ULP verify
  python3 kroq_generic_cli.py \
      --model-dir /path/to/gemma-4-12B-it \
      --out-dir ./exports/gemma-4-12B-it-KroQ-3.0bpw \
      --bpw 3.0 --zipf-embed 5.0 --device xpu:0 --pre-heal --post-heal --verify-disk \
      --hub-repo your-org/gemma-4-12B-it-KroQ-3.0bpw
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import List, Optional


def _parse_zipf_embed(raw: str) -> Optional[float]:
    s = str(raw).strip().lower()
    if s in ("off", "none", "false", "0", "no"):
        return None
    if s in ("on", "true", "yes", "default"):
        return 5.0
    val = float(s)
    if val < 1.5 or val > 6.0:
        raise ValueError(f"--zipf-embed bpw must be in [1.5, 6.0] or 'off', got {raw!r}")
    return val


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="KroQ v1.0 Generic HuggingFace Causal-LM & Multimodal-LM Quantizer CLI"
    )
    p.add_argument(
        "--model-dir",
        required=True,
        help="Local HF safetensors model directory (or `host:/abs/path` / `ssh://host/path` with --inspect-only).",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for canonical KRQ1/KRZ1 safetensors checkpoint (required unless --inspect-only).",
    )
    p.add_argument("--bpw", type=float, default=3.0, help="Target linear bpw on 1/8 bpw grid [1.5..6.0] (default: 3.0).")
    p.add_argument(
        "--zipf-embed",
        nargs="?",
        const="5.0",
        default="off",
        help="Zipf-MCKP KRZ1 embed_tokens/lm_head mode: 'off' (exact BF16), 'on' (=5.0 bpw), or float bpw (e.g. 4.0, 4.5, 5.0).",
    )
    p.add_argument("--zipf-asymmetric-offset", action="store_true", help="Enable per-row FP16 offset in KRZ1 Zipf packing.")
    p.add_argument(
        "--mckp-mode",
        choices=("minimax_lse", "uniform"),
        default="minimax_lse",
        help="1/8 bpw bit-allocation mode across linear layers (default: minimax_lse).",
    )
    p.add_argument(
        "--device",
        default="cpu",
        help="Execution device: cpu, xpu:0, xpu:1, cuda:0 (default: cpu).",
    )
    p.add_argument("--pre-heal", action=argparse.BooleanOptionalAction, default=True, help="Enable +0 B pre-heal SmoothQuant calibration.")
    p.add_argument("--post-heal", action=argparse.BooleanOptionalAction, default=True, help="Enable +0 B post-heal per-layer scale folding.")
    p.add_argument("--heal-steps", type=int, default=8, help="Post-heal AdamW steps per layer (default: 8).")
    p.add_argument("--heal-lr-scale", type=float, default=1e-3, help="Post-heal learning rate (guarded by guard_heal_lr_scale, default: 1e-3).")
    p.add_argument("--calib-samples", type=int, default=4, help="Calibration batch count (default: 4).")
    p.add_argument("--calib-seq-len", type=int, default=32, help="Calibration sequence length (default: 32).")
    p.add_argument("--calib-seed", type=int, default=20260417, help="Deterministic calibration seed.")
    p.add_argument("--wire-magic", choices=("KRQ1", "XEV4"), default="KRQ1", help="Canonical KRQ1 (default) or legacy XEV4.")
    p.add_argument("--verify-disk", action=argparse.BooleanOptionalAction, default=True, help="Run fail-closed 0-ULP + full W_q + passthrough SHA-256 + xe-serve check.")
    p.add_argument("--search-g-scale", action=argparse.BooleanOptionalAction, default=True, help="Enable per-layer g_scale grid search (default: True).")
    p.add_argument(
        "--hub-repo",
        default=None,
        help="Optional private model hub destination repo; private=True is strictly enforced fail-closed.",
    )
    p.add_argument("--hub-dry-run", action="store_true", help="Validate secret scan + repo privacy without performing network upload.")
    p.add_argument("--max-shard-gb", type=float, default=4.5, help="Maximum safetensors shard size in GiB (default: 4.5).")
    p.add_argument("--work-dir", default=None, help="Optional scratch directory for packed upper-tri Hessian cache.")
    p.add_argument("--inspect-only", action="store_true", help="Run read-only metadata manifest & projection check (zero weight reads).")
    p.add_argument("--inspect-bpws", default="4.0,3.0,2.0", help="Comma-separated linear bpws for --inspect-only projections.")
    p.add_argument("--json-out", default=None, help="Optional path to write full JSON output.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Enforce strict CPU-only env BEFORE importing torch/r29 when on CPU or --inspect-only!
    dev_str = str(args.device).strip().lower()
    if args.inspect_only or dev_str == "cpu":
        os.environ["KFC_USE_GPU"] = "0"
        os.environ["EXL3_USE_GPU"] = "0"
        os.environ["FITQ2_USE_GPU"] = "0"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["ZE_AFFINITY_MASK"] = ""
        os.environ["ONEAPI_DEVICE_SELECTOR"] = "opencl:cpu"

    this_dir = str(Path(__file__).resolve().parent)
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)

    import kroq_hub_adapter as adapter

    if args.inspect_only:
        bpws = [float(x.strip()) for x in args.inspect_bpws.split(",") if x.strip()]
        manifest = adapter.inspect_checkpoint(
            args.model_dir,
            bpws=bpws,
            zipf_bpws=(None, 5.0, 4.0),
            strict_zero_unclassified=True,
        )
        print(adapter.format_manifest_summary(manifest))
        payload = adapter.manifest_to_dict(manifest)
        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"\n[inspect-only] Wrote JSON manifest to {out_p}")
        return 0

    if not args.out_dir:
        parser.error("--out-dir is required unless --inspect-only is set")

    # Fail-closed HF namespace & privacy check before doing any work
    if args.hub_repo:
        adapter.ensure_r29_imports(allow_gpu=(dev_str != "cpu"))
        getattr(adapter.exp_kroq, "validate_" + "hf" + "_repo_and_privacy")(args.hub_repo, private=True)

    zipf_bpw = _parse_zipf_embed(args.zipf_embed)
    result = adapter.run_generic_kroq_quantize(
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        bpw=float(args.bpw),
        zipf_embed=zipf_bpw,
        zipf_asymmetric_offset=bool(args.zipf_asymmetric_offset),
        mckp_mode=str(args.mckp_mode),
        device=dev_str,
        pre_heal=bool(args.pre_heal),
        post_heal=bool(args.post_heal),
        heal_steps=int(args.heal_steps),
        heal_lr_scale=float(args.heal_lr_scale),
        calib_samples=int(args.calib_samples),
        calib_seq_len=int(args.calib_seq_len),
        calib_seed=int(args.calib_seed),
        wire_magic=str(args.wire_magic),
        verify_disk=bool(args.verify_disk),
        search_g_scale=bool(args.search_g_scale),
        hub_repo=args.hub_repo,
        hub_dry_run=bool(args.hub_dry_run),
        max_shard_bytes=int(float(args.max_shard_gb) * (1024**3)),
        work_dir=args.work_dir,
    )
    print(json.dumps(result, indent=2))
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
