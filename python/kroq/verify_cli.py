# SPDX-License-Identifier: Apache-2.0
"""kroq-verify — Verify KroQ golden SHA-256 test vectors and/or disk checkpoint parity."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .codec import (
    LUT_3INST,
    LUT_CUBIC02,
    build_lut_3600_i8,
    build_lut_f16bits,
    build_lut_f32,
    unpack_batch_n16,
)
from .format import bresenham_mask16
from .quant import verify_checkpoint_0ulp


def _default_golden_path() -> Path:
    here = Path(__file__).resolve()
    # Installed wheel/package data first, then repo checkout csrc/ fallback.
    pkg_cand = here.parent / "golden_vectors.json"
    if pkg_cand.exists():
        return pkg_cand
    for parent in here.parents:
        cand = parent / "csrc" / "golden_vectors.json"
        if cand.exists():
            return cand
    raise FileNotFoundError("Could not locate golden_vectors.json; pass --golden-file")


def verify_golden_vectors(golden_path: Path) -> Dict[str, Any]:
    gv = json.loads(golden_path.read_text())

    # 1. Verify all 10 codebook LUT digests (B=16 and B=18)
    lut_checks = [
        ("b16_cubic02_f16_le", build_lut_f16bits(16, LUT_CUBIC02).tobytes()),
        ("b16_cubic02_f32_le", build_lut_f32(16, LUT_CUBIC02).tobytes()),
        ("b16_3inst_f16_le", build_lut_f16bits(16, LUT_3INST).tobytes()),
        ("b16_3inst_f32_le", build_lut_f32(16, LUT_3INST).tobytes()),
        ("b16_0x3600_i8", build_lut_3600_i8(16).tobytes()),
        ("b18_cubic02_f16_le", build_lut_f16bits(18, LUT_CUBIC02).tobytes()),
        ("b18_cubic02_f32_le", build_lut_f32(18, LUT_CUBIC02).tobytes()),
        ("b18_3inst_f16_le", build_lut_f16bits(18, LUT_3INST).tobytes()),
        ("b18_3inst_f32_le", build_lut_f32(18, LUT_3INST).tobytes()),
        ("b18_0x3600_i8", build_lut_3600_i8(18).tobytes()),
    ]
    for name, buf in lut_checks:
        got = hashlib.sha256(buf).hexdigest()
        exp = gv["lut_sha256"][name]
        if got != exp:
            raise AssertionError(f"LUT digest mismatch for {name}: got {got}, expected {exp}")

    # 2. Verify canonical Bresenham 1/8 masks
    for frac_str, hex_mask in gv.get("bresenham_1_8_masks", {}).items():
        p = int(frac_str.split("/")[0])
        got_m = f"0x{bresenham_mask16(p):04X}"
        if got_m != hex_mask:
            raise AssertionError(f"Bresenham mask mismatch for {frac_str}: got {got_m}, expected {hex_mask}")

    # 3. Verify circular tile unpack invariants & golden state->LUT values across all 12 rung variants
    rng = np.random.default_rng(12345)
    rungs_checked = 0
    rungs_obj = gv.get("rungs", {})
    for r in rungs_obj.values():
        ka = int(r["ka"])
        frac = int(r["frac"])
        n16 = ka * 16 + (8 if frac else 0)
        for v in r.get("variants", {}).values():
            sb = int(v["state_bits"])
            pw = rng.integers(0, 65536, size=(4, n16), dtype=np.uint16)
            unp = unpack_batch_n16(pw, state_bits=sb, n16=n16)
            assert unp["f16bits"].shape == (4, 256)
            assert np.all(unp["i8_3600"] >= -127) and np.all(unp["i8_3600"] <= 127)
            # Cross-check golden tile3_first8_states -> exact f16 hex & 0x3600 int8
            lut_f16 = build_lut_f16bits(sb, LUT_CUBIC02)
            lut_i8 = build_lut_3600_i8(sb)
            for st, f16_hex, i8_val in zip(
                v.get("tile3_first8_states", []),
                v.get("tile3_first8_f16_hex", []),
                v.get("tile3_first8_i8_3600", []),
            ):
                assert f"0x{int(lut_f16[int(st)]):04X}" == f16_hex
                assert int(lut_i8[int(st)]) == int(i8_val)
            rungs_checked += 1

    return {
        "golden_file": str(golden_path),
        "lut_digests_verified": len(lut_checks),
        "bresenham_masks_verified": len(gv.get("bresenham_1_8_masks", {})),
        "rung_configs_verified": rungs_checked,
        "status": "PASS",
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kroq-verify",
        description="Verify KroQ golden SHA-256 test vectors and/or disk checkpoint 0-ULP parity",
    )
    parser.add_argument("--golden-file", type=Path, default=None, help="Path to golden_vectors.json")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to KroQ .safetensors to verify")
    parser.add_argument("--strict", action="store_true", help="Reject legacy XEV4/XEZ4 compat headers")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary")
    args = parser.parse_args(argv)

    result: Dict[str, Any] = {}
    gpath = args.golden_file if args.golden_file is not None else _default_golden_path()
    result["golden"] = verify_golden_vectors(gpath)

    if args.checkpoint is not None:
        result["checkpoint"] = verify_checkpoint_0ulp(
            args.checkpoint, allow_legacy_compat=not args.strict
        )

    if args.as_json:
        print(json.dumps(result, indent=2))
    else:
        g = result["golden"]
        print(
            f"[PASS] KroQ golden vectors: {g['lut_digests_verified']}/10 LUT SHA-256 exact, "
            f"{g['bresenham_masks_verified']} Bresenham masks, {g['rung_configs_verified']} rungs"
        )
        if "checkpoint" in result:
            c = result["checkpoint"]
            print(
                f"[PASS] Checkpoint 0-ULP disk verify: {c['linear_layers']} linear + "
                f"{c['zipf_tables']} Zipf tables, eff_bpw={c['eff_bpw']:.5f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
