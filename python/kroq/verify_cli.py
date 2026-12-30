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
from .format import bresenham_mask16, end_bit_at_n16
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
    #    AND decode the published golden tile3 packed prefix words themselves (not just LUT lookups).
    rng = np.random.default_rng(12345)
    rungs_checked = 0
    tile3_states_verified = 0
    rungs_obj = gv.get("rungs", {})
    for rung_name, r in rungs_obj.items():
        ka = int(r["ka"])
        frac = int(r["frac"])
        n16 = ka * 16 + (8 if frac else 0)
        for vname, v in r.get("variants", {}).items():
            sb = int(v["state_bits"])
            pw = rng.integers(0, 65536, size=(4, n16), dtype=np.uint16)
            unp = unpack_batch_n16(pw, state_bits=sb, n16=n16)
            assert unp["f16bits"].shape == (4, 256)
            assert np.all(unp["i8_3600"] >= -127) and np.all(unp["i8_3600"] <= 127)

            # Decode the golden tile3 packed prefix (little-endian uint16 words, zero-padded
            # beyond the published 16-byte prefix). States whose B-bit circular window lies
            # entirely inside the prefix must match the golden decoded states bit-exactly.
            prefix_hex = v.get("tile3_packed_hex_prefix16", "")
            prefix_words = np.frombuffer(bytes.fromhex(prefix_hex), dtype="<u2")
            assert prefix_words.size > 0 and prefix_words.size <= n16
            pw_golden = np.zeros((1, n16), dtype=np.uint16)
            pw_golden[0, : prefix_words.size] = prefix_words
            unp_golden = unpack_batch_n16(pw_golden, state_bits=sb, n16=n16)
            states_golden = v.get("tile3_first8_states", [])
            f16_golden = v.get("tile3_first8_f16_hex", [])
            i8_golden = v.get("tile3_first8_i8_3600", [])
            prefix_bits = prefix_words.size * 16
            checked_here = 0
            for t, exp_state in enumerate(states_golden):
                end_bit = end_bit_at_n16(n16, t)
                if end_bit - sb >= 0 and end_bit <= prefix_bits:
                    got_state = int(unp_golden["states"][0, t])
                    if got_state != int(exp_state):
                        raise AssertionError(
                            f"Golden tile3 packed-word state mismatch "
                            f"{rung_name}/{vname} t={t}: got {got_state}, expected {exp_state}"
                        )
                    if f16_golden and f"0x{int(unp_golden['f16bits'][0, t]):04X}" != f16_golden[t]:
                        raise AssertionError(
                            f"Golden tile3 f16 hex mismatch {rung_name}/{vname} t={t}"
                        )
                    if i8_golden and int(unp_golden["i8_3600"][0, t]) != int(i8_golden[t]):
                        raise AssertionError(
                            f"Golden tile3 i8_3600 mismatch {rung_name}/{vname} t={t}"
                        )
                    checked_here += 1
            if checked_here == 0:
                raise AssertionError(
                    f"No golden tile3 state fully covered by packed prefix for {rung_name}/{vname}"
                )
            tile3_states_verified += checked_here

            # Cross-check golden tile3_first8_states -> exact f16 hex & 0x3600 int8
            lut_f16 = build_lut_f16bits(sb, LUT_CUBIC02)
            lut_i8 = build_lut_3600_i8(sb)
            for st, f16_hex, i8_val in zip(states_golden, f16_golden, i8_golden):
                assert f"0x{int(lut_f16[int(st)]):04X}" == f16_hex
                assert int(lut_i8[int(st)]) == int(i8_val)
            rungs_checked += 1

    if tile3_states_verified == 0:
        raise AssertionError("Golden tile3 packed words were never decoded")

    return {
        "golden_file": str(golden_path),
        "lut_digests_verified": len(lut_checks),
        "bresenham_masks_verified": len(gv.get("bresenham_1_8_masks", {})),
        "rung_configs_verified": rungs_checked,
        "golden_tile3_states_verified": tile3_states_verified,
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
            f"{g['bresenham_masks_verified']} Bresenham masks, {g['rung_configs_verified']} rungs, "
            f"{g['golden_tile3_states_verified']} golden tile3 packed-word states"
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
