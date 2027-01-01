#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate C header embedding Xe2 AOT zebins + OpenCL v4 source for libkroq_trellis_xe2_ocl_v4.so."""

from __future__ import annotations

import argparse
from pathlib import Path


def _c_array(data: bytes, name: str) -> str:
    lines = [f"static const unsigned char {name}[] = {{"]
    for i in range(0, len(data), 16):
        chunk = data[i : i + 16]
        lines.append("  " + ",".join(f"0x{b:02x}" for b in chunk) + ",")
    lines.append("};")
    lines.append(f"static const size_t {name}_len = {len(data)}u;")
    return "\n".join(lines)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin-dir", type=Path, required=True, help="Directory holding compiled kroq_beam_wg_k*.bin")
    ap.add_argument(
        "--cl-src",
        type=Path,
        default=repo_root / "kernels" / "xe2" / "kroq_beam_encode_wg_v4.cl",
        help="Path to kroq_beam_encode_wg_v4.cl",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output .inc header path")
    args = ap.parse_args()

    parts = ["// Emitted via scripts/gen_ocl_v4_embed.py; do not edit.\n"]
    for kb in (256, 512, 1024):
        for tag in ("inline", "inlinecubic", "lut"):
            p = args.bin_dir / f"kroq_beam_wg_k{kb}_{tag}.bin"
            if not p.is_file():
                raise FileNotFoundError(f"Missing AOT binary: {p}")
            parts.append(_c_array(p.read_bytes(), f"g_bin_k{kb}_{tag}"))
    parts.append(_c_array(args.cl_src.read_bytes(), "g_src_beam_wg"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
