#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Python -> C++20/C11 0-ULP round-trip check for KRQ1 linear & KRZ1 Zipf.

Quantizes a synthetic linear layer (KRQ1) and Zipf vocabulary table (KRZ1) with the
standalone `kroq` Python package, writes the dump ABI expected by
`csrc/kroq_verify_cpp20.cpp`, invokes the compiled binary on both `linear` and `zipf`,
and asserts `LINEAR_OK` + `ZIPF_OK` with `0-ULP` bit-exact tile unpack/repack parity.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

# Allow running directly from a repo checkout without `pip install -e .`
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_PY_SRC = _REPO_ROOT / "python"
if _PY_SRC.is_dir() and str(_PY_SRC) not in sys.path:
    sys.path.insert(0, str(_PY_SRC))

from kroq import (  # noqa: E402
    LUT_CUBIC02,
    quantize_linear_matrix,
    quantize_zipf_matrix,
    unpack_tile_n16,
)


def dump_linear(out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    w = (rng.standard_normal((32, 256)) * 0.05).astype(np.float32)
    res = quantize_linear_matrix(w, prefix="demo.linear", n16=48, state_bits=16, seed=7)

    # Unpack tile 0 with the exact IEEE-754 binary16 Horner codebook (KROQ_LUT_CUBIC02)
    ref_tile0 = unpack_tile_n16(res.packed[0], state_bits=16, n16=48, lut_mode=LUT_CUBIC02)["f32"]

    np.ascontiguousarray(res.header, dtype="<u4").tofile(out_dir / "header.u32")
    np.ascontiguousarray(res.packed, dtype="<u2").tofile(out_dir / "stream.u16")
    np.ascontiguousarray(ref_tile0, dtype="<f4").tofile(out_dir / "ref_tile0.f32")


def dump_zipf(out_dir: pathlib.Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2027)
    w_vocab = (rng.standard_normal((128, 256)) * 0.04).astype(np.float32)
    tensors, _ = quantize_zipf_matrix(
        w_vocab,
        prefix="demo.vocab",
        tier_n16s=(96, 80, 64, 48),
        tier_fracs=(0.125, 0.125, 0.25, 0.50),
        tied_embed_lmhead=True,
        seed=11,
    )

    np.ascontiguousarray(tensors["demo.vocab.header"], dtype="<u4").tofile(out_dir / "header.u32")
    np.ascontiguousarray(tensors["demo.vocab.tier_bpw_n16"], dtype="<u2").tofile(
        out_dir / "tier_bpw_n16.u16"
    )
    np.ascontiguousarray(tensors["demo.vocab.tier_offsets"], dtype="<u4").tofile(
        out_dir / "tier_offsets.u32"
    )
    np.ascontiguousarray(tensors["demo.vocab.row_tier"], dtype=np.uint8).tofile(
        out_dir / "row_tier.u8"
    )
    np.ascontiguousarray(tensors["demo.vocab.row_tier_block_prefix"], dtype="<u4").tofile(
        out_dir / "row_tier_block_prefix.u32"
    )
    np.ascontiguousarray(tensors["demo.vocab.row_scale"], dtype="<u2").tofile(
        out_dir / "row_scale.u16"
    )
    np.ascontiguousarray(tensors["demo.vocab.suh"], dtype=np.uint8).tofile(
        out_dir / "suh_bit1.u8"
    )
    for t in range(4):
        key = f"demo.vocab.tier_{t}.payload"
        arr = tensors.get(key, np.zeros((0,), dtype=np.uint16))
        np.ascontiguousarray(arr, dtype="<u2").tofile(out_dir / f"tier_{t}.u16")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--verifier",
        type=pathlib.Path,
        required=True,
        help="Path to compiled kroq_verify_cpp20 binary",
    )
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="kroq_cpp20_rt_") as td:
        tmp = pathlib.Path(td)
        lin_dir = tmp / "linear"
        zipf_dir = tmp / "zipf"
        dump_linear(lin_dir)
        dump_zipf(zipf_dir)

        for mode, d in (("linear", lin_dir), ("zipf", zipf_dir)):
            proc = subprocess.run(
                [str(args.verifier), mode, str(d)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                print(f"[FAIL] kroq_verify_cpp20 {mode}:\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return proc.returncode
            line = proc.stdout.strip()
            expected_prefix = f"{mode.upper()}_OK"
            if not line.startswith(expected_prefix):
                print(f"[FAIL] Unexpected output for {mode}: {line}", file=sys.stderr)
                return 1
            print(f"  [PASS] {line}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
