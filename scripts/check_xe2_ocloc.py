#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Intel Xe2 OpenCL compile / ISA hygiene gate (ocloc bmg_g31 + bmg_g21).

Runs automatically when `ocloc` is installed and reports an explicit `[SKIP]` notice
when it is absent (or `[FAIL]` when `--require` / `KROQ_REQUIRE_OCLOC=1` is set).
Checks `kernels/xe2/kroq_decode.cl`, `kernels/xe2/kroq_prefill.cl`, and all 9 variants
of `kernels/xe2/kroq_beam_encode_wg_v4.cl` (K=256/512/1024 x inline/inlinecubic/lut) for:
  - SPIR-V 0 `OpCapability Float64` / 0 `OpTypeFloat 64`
  - zero compile warnings
  - zero spill / private / scratch memory in `.ze_info`
  - expected kernel count and zero FP64 `:df` instructions in disassembly
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import List, Tuple


def check_spv_no_fp64(spv: bytes) -> Tuple[int, int]:
    if len(spv) < 20 or struct.unpack_from("<I", spv, 0)[0] != 0x07230203:
        raise AssertionError("Invalid SPIR-V header")
    words = struct.unpack_from(f"<{len(spv) // 4}I", spv, 0)
    i = 5
    cap_f64 = 0
    type_f64 = 0
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        assert wc > 0, "Malformed SPIR-V instruction word count"
        if op == 17 and wc >= 2 and words[i + 1] == 10:  # OpCapability Float64
            cap_f64 += 1
        if op == 22 and wc >= 3 and words[i + 2] == 64:  # OpTypeFloat 64
            type_f64 += 1
        i += wc
    return cap_f64, type_f64


def _output_file(base: pathlib.Path, suffix: str) -> pathlib.Path:
    return base if base.exists() else pathlib.Path(str(base) + suffix)


def run_check(root: pathlib.Path, ocloc_bin: str, targets: List[str]) -> int:
    specs: List[Tuple[str, str, str, int]] = [
        ("kroq_decode.cl", "decode", "-cl-std=CL3.0", 14),
        ("kroq_prefill.cl", "prefill", "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt", 11),
    ]
    v4_cl = root / "kernels" / "xe2" / "kroq_beam_encode_wg_v4.cl"
    if v4_cl.is_file():
        for kb, exp_k in ((256, 5), (512, 5), (1024, 1)):
            for inline_cb, tag in ((1, "inline"), (2, "inlinecubic"), (0, "lut")):
                specs.append(
                    (
                        "kroq_beam_encode_wg_v4.cl",
                        f"beam_v4_k{kb}_{tag}",
                        f"-cl-std=CL3.0 -DK_BEAM={kb} -DUSE_INLINE_CB={inline_cb}",
                        exp_k,
                    )
                )

    passed = 0
    total_kernels = 0
    with tempfile.TemporaryDirectory(prefix="kroq_xe2_ocloc_") as td:
        tmp = pathlib.Path(td)
        for fname, label, opts, expected_k in specs:
            cl = root / "kernels" / "xe2" / fname
            if not cl.is_file():
                raise FileNotFoundError(f"Missing OpenCL source: {cl}")

            for tgt in targets:
                spv_base = tmp / f"{label}_{tgt}_spv"
                ps = subprocess.run(
                    [
                        ocloc_bin,
                        "compile",
                        "-file",
                        str(cl),
                        "-device",
                        tgt,
                        "-options",
                        opts,
                        "-spv_only",
                        "-output",
                        str(spv_base),
                        "-output_no_suffix",
                    ],
                    capture_output=True,
                    text=True,
                )
                if ps.returncode != 0:
                    raise AssertionError(
                        f"ocloc -spv_only failed for {fname} ({label}, {tgt}):\n{ps.stdout}\n{ps.stderr}"
                    )
                spv_file = _output_file(spv_base, ".spv")
                cap_f64, type_f64 = check_spv_no_fp64(spv_file.read_bytes())
                if cap_f64 != 0 or type_f64 != 0:
                    raise AssertionError(
                        f"FP64 found in SPIR-V for {fname} ({label}, {tgt}): "
                        f"capabilities={cap_f64}, types={type_f64}"
                    )

                out_base = tmp / f"{label}_{tgt}"
                pc = subprocess.run(
                    [
                        ocloc_bin,
                        "compile",
                        "-file",
                        str(cl),
                        "-device",
                        tgt,
                        "-options",
                        opts,
                        "-output",
                        str(out_base),
                        "-output_no_suffix",
                    ],
                    capture_output=True,
                    text=True,
                )
                if pc.returncode != 0:
                    raise AssertionError(
                        f"ocloc compile failed {fname} ({label}, {tgt}):\n{pc.stdout}\n{pc.stderr}"
                    )
                combined = pc.stdout + "\n" + pc.stderr
                if re.search(r"\bwarning\b", combined, re.I):
                    raise AssertionError(f"Warnings in {fname} ({label}, {tgt}):\n{combined}")
                bin_file = _output_file(out_base, ".bin")

                dis = tmp / f"dis_{label}_{tgt}"
                if dis.exists():
                    shutil.rmtree(dis)
                dis.mkdir()
                pd = subprocess.run(
                    [
                        ocloc_bin,
                        "disasm",
                        "-file",
                        str(bin_file),
                        "-device",
                        tgt,
                        "-dump",
                        str(dis),
                    ],
                    capture_output=True,
                    text=True,
                )
                if pd.returncode != 0:
                    raise AssertionError(
                        f"ocloc disasm failed {fname} ({label}, {tgt}):\n{pd.stdout}\n{pd.stderr}"
                    )
                ze_path = dis / ".ze_info"
                if not ze_path.is_file():
                    raise AssertionError(f"Missing .ze_info for {fname} ({label}, {tgt})")
                ze = ze_path.read_text()
                spills = [int(x) for x in re.findall(r"(?:spill_mem_size|spill_size)\s*:\s*(\d+)", ze)]
                privs = [int(x) for x in re.findall(r"(?:private_mem_size|private_size)\s*:\s*(\d+)", ze)]
                scratch = [int(x) for x in re.findall(r"(?:per_thread_scratch_size|scratch_size)\s*:\s*(\d+)", ze)]
                if any(x != 0 for x in spills + privs + scratch):
                    raise AssertionError(
                        f"Non-zero spill/priv/scratch in {fname} ({label}, {tgt}): "
                        f"spill={spills} priv={privs} scratch={scratch}"
                    )
                if re.search(r"^has_scratch:\s*true\b", ze, re.I | re.M):
                    raise AssertionError(f"has_scratch: true in {fname} ({label}, {tgt})")
                asms = list(dis.glob("*.asm"))
                if len(asms) != expected_k:
                    raise AssertionError(
                        f"{fname} ({label}, {tgt}): expected {expected_k} kernels, got {len(asms)}"
                    )
                df_hits = sum(len(re.findall(r":df\b", a.read_text())) for a in asms)
                if df_hits != 0:
                    raise AssertionError(f"FP64 :df found in {fname} ({label}, {tgt})")
                print(
                    f"  [PASS] {fname} ({label}) [{tgt}]: {len(asms)} kernels, 0 warn, "
                    f"0 B spill/priv/scratch, 0 FP64 SPIR-V/ISA"
                )
                passed += 1
                total_kernels += len(asms)
    print(
        f"[PASS] Xe2 ocloc check: {passed} source/target combinations "
        f"({total_kernels} dual-SKU kernels) clean"
    )
    return 0


def main(argv: List[str] | None = None) -> int:
    repo_default = pathlib.Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=pathlib.Path, default=repo_default)
    ap.add_argument("--ocloc", default="ocloc", help="Path or name of the ocloc binary (default: ocloc)")
    ap.add_argument(
        "--require",
        action="store_true",
        default=os.environ.get("KROQ_REQUIRE_OCLOC", "0") == "1",
        help="Fail with non-zero exit if ocloc is not installed (or KROQ_REQUIRE_OCLOC=1)",
    )
    args = ap.parse_args(argv)

    ocloc_bin = shutil.which(args.ocloc)
    if ocloc_bin is None:
        msg = (
            f"ocloc not found ({args.ocloc!r}); install intel-ocloc to run the "
            "Xe2 bmg_g31 + bmg_g21 0-spill / 0-FP64 gate"
        )
        if args.require:
            print(f"[FAIL] {msg} (--require / KROQ_REQUIRE_OCLOC=1)", file=sys.stderr)
            return 1
        print(f"[SKIP] Xe2 ocloc check: {msg}")
        return 0

    try:
        return run_check(args.repo_root.resolve(), ocloc_bin, ["bmg_g31", "bmg_g21"])
    except AssertionError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
