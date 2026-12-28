# SPDX-License-Identifier: Apache-2.0
"""kroq-inspect — Zero-shard safetensors & KRQ1/KRZ1 (and XEV4/XEZ4 compat) inspector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .format import (
    COMPAT_MAGIC_XEZ4,
    MAGIC_KRZ1,
    is_4k_aligned,
    parse_header,
    parse_zipf_header,
    read_safetensors_header,
    read_safetensors_tensor_slice,
)


def inspect_path(target: str | Path, allow_legacy_compat: bool = True) -> Dict[str, Any]:
    p = Path(target)
    if p.is_dir():
        st_files = sorted(p.glob("*.safetensors"))
    elif p.is_file():
        st_files = [p]
    else:
        raise FileNotFoundError(f"Path not found: {p}")

    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found at {p}")

    linear_layers: List[Dict[str, Any]] = []
    zipf_tables: List[Dict[str, Any]] = []
    other_tensors = 0
    total_file_bytes = 0
    total_linear_params = 0
    total_zipf_params = 0
    all_4k_aligned = True

    for sf in st_files:
        total_file_bytes += sf.stat().st_size
        meta, data_off = read_safetensors_header(sf)
        keys = [k for k in meta.keys() if k != "__metadata__"]
        header_keys = sorted(k for k in keys if k.endswith(".header"))
        consumed_prefixes = set()

        for hk in header_keys:
            raw_bytes = read_safetensors_tensor_slice(sf, meta, data_off, hk)
            arr = np.frombuffer(raw_bytes, dtype="<u4")
            if arr.size != 12:
                continue
            magic = int(arr[0])
            prefix = hk[: -len(".header")]
            if magic in (MAGIC_KRZ1, COMPAT_MAGIC_XEZ4):
                zh = parse_zipf_header(arr, allow_legacy_compat=allow_legacy_compat)
                zipf_tables.append(
                    {
                        "shard": sf.name,
                        "prefix": prefix,
                        "magic": zh.magic_str,
                        "wire_ver": zh.wire_ver,
                        "vocab_rows": zh.vocab_rows,
                        "k_in": zh.k_in,
                        "num_tiers": zh.num_tiers,
                        "state_bits": zh.state_bits,
                        "payload_bytes": zh.total_payload_bytes,
                        "legacy_compat": zh.is_legacy_compat,
                    }
                )
                total_zipf_params += zh.vocab_rows * zh.k_in
                consumed_prefixes.add(prefix)
            else:
                hdr = parse_header(arr, allow_legacy_compat=allow_legacy_compat)
                aligned = is_4k_aligned(hdr.payload_bytes)
                if not aligned:
                    all_4k_aligned = False
                linear_layers.append(
                    {
                        "shard": sf.name,
                        "prefix": prefix,
                        "magic": hdr.magic_str,
                        "wire_ver": hdr.wire_ver,
                        "shape": [hdr.n_out, hdr.k_in],
                        "pad": [hdr.n_pad, hdr.k_pad],
                        "bpw": hdr.bpw,
                        "n16": hdr.n_sixteenths,
                        "state_bits": hdr.state_bits,
                        "payload_bytes": hdr.payload_bytes,
                        "aligned_4k": aligned,
                        "legacy_compat": hdr.is_legacy_compat,
                    }
                )
                total_linear_params += hdr.n_out * hdr.k_in
                consumed_prefixes.add(prefix)

        for k in keys:
            if not any(k.startswith(pref + ".") for pref in consumed_prefixes):
                other_tensors += 1

    total_params = total_linear_params + total_zipf_params
    eff_bpw = (total_file_bytes * 8.0) / total_params if total_params > 0 else 0.0
    bpws = sorted({round(l["bpw"], 4) for l in linear_layers})
    magics = sorted({l["magic"] for l in linear_layers} | {z["magic"] for z in zipf_tables})

    return {
        "target": str(p),
        "shards": len(st_files),
        "magics": magics,
        "linear_layers": len(linear_layers),
        "zipf_tables": len(zipf_tables),
        "other_tensors": other_tensors,
        "distinct_bpw_rungs": bpws,
        "total_params": total_params,
        "total_file_bytes": total_file_bytes,
        "approx_eff_bpw": round(eff_bpw, 5),
        "all_linear_payloads_4k_aligned": all_4k_aligned if linear_layers else None,
        "linear_details": linear_layers,
        "zipf_details": zipf_tables,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kroq-inspect",
        description="Zero-shard safetensors & KroQ (KRQ1/KRZ1, optional XEV4/XEZ4 compat) inspector",
    )
    parser.add_argument("path", help="Path to .safetensors file or checkpoint directory")
    parser.add_argument("--strict", action="store_true", help="Reject legacy XEV4/XEZ4 compat headers")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)

    rep = inspect_path(args.path, allow_legacy_compat=not args.strict)
    if args.as_json:
        print(json.dumps(rep, indent=2))
        return 0

    print(f"KroQ Inspector: {rep['target']}")
    print(f"  Shards:         {rep['shards']} ({rep['total_file_bytes']:,} bytes)")
    print(f"  Formats found:  {', '.join(rep['magics']) if rep['magics'] else 'none (unquantized)'}")
    print(f"  Linear layers:  {rep['linear_layers']} (rungs: {rep['distinct_bpw_rungs']})")
    print(f"  Zipf tables:    {rep['zipf_tables']}")
    print(f"  Other tensors:  {rep['other_tensors']}")
    print(f"  Total params:   {rep['total_params']:,}")
    print(f"  File eff_bpw:   {rep['approx_eff_bpw']:.5f}")
    print(f"  4 KiB aligned:  {rep['all_linear_payloads_4k_aligned']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
