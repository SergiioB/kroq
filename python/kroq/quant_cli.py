# SPDX-License-Identifier: Apache-2.0
"""kroq-quant — End-to-end KroQ v1.0 quantizer CLI (pre-heal + quant + post-heal + +0 B fold + 0-ULP verify)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import List

import numpy as np

from .format import TIERS
from .quant import quantize_safetensors_checkpoint


def _make_synthetic_model(path: Path) -> Path:
    from safetensors.numpy import save_file

    rng = np.random.default_rng(2026)
    tensors = {
        "model.embed_tokens.weight": rng.standard_normal((512, 256)).astype(np.float32) * 0.02,
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((256, 256)).astype(np.float32) * 0.04,
        "model.layers.0.mlp.up_proj.weight": rng.standard_normal((512, 256)).astype(np.float32) * 0.04,
        "model.layers.0.mlp.down_proj.weight": rng.standard_normal((256, 512)).astype(np.float32) * 0.04,
        "model.norm.weight": np.ones((256,), dtype=np.float32),
    }
    st_file = path / "synthetic_fp32.safetensors"
    save_file(tensors, str(st_file))
    return st_file


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kroq-quant",
        description="Quantize safetensors models into KroQ v1.0 (KRQ1/KRZ1) with 0-ULP disk verification",
    )
    parser.add_argument("--model", type=Path, default=None, help="Input .safetensors file or HF model directory")
    parser.add_argument("--output", type=Path, default=None, help="Output directory for KRQ1/KRZ1 checkpoint")
    parser.add_argument("--tier", choices=sorted(TIERS.keys()), default="3.0", help="KroQ quality/VRAM tier preset")
    parser.add_argument("--bpw", type=float, default=None, help="Override target bpw (snapped to 1/8 bpw grid)")
    parser.add_argument("--state-bits", type=int, choices=[16, 18], default=None, help="Trellis state width B")
    parser.add_argument("--hadamard", type=int, choices=[16, 128], default=None, help="Hadamard rotation block dim")
    parser.add_argument("--no-lever-f", action="store_true", help="Disable Lever F sign refinement")
    parser.add_argument("--zipf-mckp", dest="zipf_mckp", action="store_true", default=None, help="Enable Zipf-MCKP vocab/lm_head")
    parser.add_argument("--no-zipf-mckp", dest="zipf_mckp", action="store_false", help="Keep vocab/lm_head unquantized")
    parser.add_argument("--no-post-heal", action="store_true", help="Disable post-heal scale matching")
    parser.add_argument("--no-fold-zero-bytes", action="store_true", help="Emit separate s_row instead of +0 B fold")
    parser.add_argument("--suh-mode", choices=["auto", "bit1", "fp16_inscale"], default="auto", help="Input scale mode (canonical FLAG_SUH_IS_FP16 bit 10; bit 0 kept clear)")
    parser.add_argument("--no-verify", action="store_true", help="Skip 0-ULP disk verification after export")
    parser.add_argument("--dry-run", action="store_true", help="Print MCKP allocation plan without writing weights")
    parser.add_argument("--progress", action="store_true", help="Show a param-weighted progress bar on stderr while quantizing")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run full E2E pipeline on a tiny synthetic model")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON manifest to stdout")
    args = parser.parse_args(argv)

    if args.synthetic_smoke:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = _make_synthetic_model(td_p)
            out_dir = args.output if args.output is not None else (td_p / "out")
            rep = quantize_safetensors_checkpoint(
                src,
                out_dir,
                tier=args.tier,
                bpw=args.bpw,
                state_bits=args.state_bits,
                hadamard_dim=args.hadamard,
                use_lever_f=not args.no_lever_f,
                use_fp16_sq=False,
                suh_mode=args.suh_mode,
                zipf_mckp=True if args.zipf_mckp is None else args.zipf_mckp,
                post_heal=not args.no_post_heal,
                fold_zero_bytes=not args.no_fold_zero_bytes,
                verify_0ulp=not args.no_verify,
                dry_run=args.dry_run,
                progress=args.progress,
            )
    else:
        if args.model is None:
            parser.error("--model is required unless --synthetic-smoke is set")
        if not args.dry_run and args.output is None:
            parser.error("--output is required unless --dry-run is set")
        rep = quantize_safetensors_checkpoint(
            args.model,
            args.output or Path("."),
            tier=args.tier,
            bpw=args.bpw,
            state_bits=args.state_bits,
            hadamard_dim=args.hadamard,
            use_lever_f=not args.no_lever_f,
            use_fp16_sq=False,
            suh_mode=args.suh_mode,
            zipf_mckp=args.zipf_mckp,
            post_heal=not args.no_post_heal,
            fold_zero_bytes=not args.no_fold_zero_bytes,
            verify_0ulp=not args.no_verify,
            dry_run=args.dry_run,
            progress=args.progress,
        )

    if args.as_json:
        print(json.dumps(rep, indent=2))
    else:
        if rep.get("dry_run"):
            print(f"[DRY-RUN] KroQ tier={rep['plan']['tier']} target_bpw={rep['plan']['target_bpw']}")
            for name, r in rep["plan"]["rate_bpw_map"].items():
                print(f"  {name}: {r:.3f} bpw")
        else:
            v = rep.get("verify") or {}
            avg_sqnr = np.mean([l["sqnr_db"] for l in rep["layers"]]) if rep["layers"] else 0.0
            print(
                f"[PASS] KroQ quant complete: {len(rep['layers'])} linear layers "
                f"(mean SQNR {avg_sqnr:.2f} dB), {len(rep['zipf_tables'])} Zipf tables, "
                f"eff_bpw={v.get('eff_bpw', 0.0):.5f}, 0-ULP={v.get('roundtrip_0ulp', False)}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
