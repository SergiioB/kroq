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
    FLAG_HAS_G_SCALE,
    FLAG_HAS_S_ROW,
    FLAG_USED_FP16_SQ,
    MAGIC_KRZ1,
    TILE_LEN,
    is_4k_aligned,
    parse_header,
    parse_zipf_header,
    read_safetensors_header,
    read_safetensors_tensor_slice,
    total_words_n16,
    validate_n16,
    validate_zipf_tier_offsets,
    zipf_num_blocks,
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

        def _key_bytes(key: str) -> int:
            entry = meta[key]
            st, en = entry["data_offsets"]
            if st < 0 or en < st:
                raise ValueError(f"{sf}: invalid data_offsets [{st}, {en}) for {key!r}")
            return en - st

        def _require_key(key: str, what: str) -> None:
            if key not in meta or key == "__metadata__":
                raise ValueError(f"{sf}: {what} missing required tensor {key!r}")

        for hk in header_keys:
            raw_bytes = read_safetensors_tensor_slice(sf, meta, data_off, hk)
            if len(raw_bytes) != 48:
                raise ValueError(
                    f"{sf}: {hk}: fail-closed truncated header ({len(raw_bytes)} B != 48 B / 12 x uint32)"
                )
            arr = np.frombuffer(raw_bytes, dtype="<u4")
            magic = int(arr[0])
            prefix = hk[: -len(".header")]
            if magic in (MAGIC_KRZ1, COMPAT_MAGIC_XEZ4):
                zh = parse_zipf_header(arr, allow_legacy_compat=allow_legacy_compat)
                if not allow_legacy_compat:
                    if zh.z_flags & ~0x3F:
                        raise ValueError(f"{sf}: {prefix}: reserved KRZ1 z_flags bits set")
                    for suffix in (
                        "tier_bpw_n16",
                        "tier_offsets",
                        "row_tier",
                        "row_tier_block_prefix",
                        "row_scale",
                        "suh",
                    ):
                        _require_key(f"{prefix}.{suffix}", f"KRZ1 {prefix}")
                    # Validate strict row_tier_block_prefix shape/OOB and payload completeness.
                    bp_raw = read_safetensors_tensor_slice(
                        sf, meta, data_off, f"{prefix}.row_tier_block_prefix"
                    )
                    n_blocks = zipf_num_blocks(zh.vocab_rows)
                    exp_bp_bytes = 4 * n_blocks * zh.num_tiers
                    if len(bp_raw) != exp_bp_bytes:
                        raise ValueError(
                            f"{sf}: {prefix}.row_tier_block_prefix length {len(bp_raw)} != {exp_bp_bytes}"
                        )
                    bp_arr = np.frombuffer(bp_raw, dtype="<u4")
                    if np.any(bp_arr > zh.vocab_rows):
                        raise ValueError(
                            f"{sf}: {prefix}.row_tier_block_prefix: out-of-bounds entry > vocab_rows"
                        )
                    to_raw = read_safetensors_tensor_slice(sf, meta, data_off, f"{prefix}.tier_offsets")
                    if len(to_raw) != 4 * (zh.num_tiers + 1):
                        raise ValueError(f"{sf}: {prefix}.tier_offsets length mismatch")
                    to_arr = validate_zipf_tier_offsets(
                        np.frombuffer(to_raw, dtype="<u4"), zh.num_tiers, zh.vocab_rows
                    )
                    tp_raw = read_safetensors_tensor_slice(sf, meta, data_off, f"{prefix}.tier_bpw_n16")
                    if len(tp_raw) != 2 * zh.num_tiers:
                        raise ValueError(f"{sf}: {prefix}.tier_bpw_n16 length mismatch")
                    tier_n16 = np.frombuffer(tp_raw, dtype="<u2")
                    tiles_per_row = zh.k_pad // TILE_LEN
                    rs_raw = read_safetensors_tensor_slice(sf, meta, data_off, f"{prefix}.row_scale")
                    if len(rs_raw) != 2 * zh.vocab_rows:
                        raise ValueError(f"{sf}: {prefix}.row_scale length mismatch")
                    rs_f32 = np.frombuffer(rs_raw, dtype="<f2").astype(np.float32)
                    if not np.all(np.isfinite(rs_f32)) or np.any(rs_f32 <= 0.0):
                        raise ValueError(f"{sf}: {prefix}.row_scale: non-finite or non-positive FP16")
                    suh_raw = read_safetensors_tensor_slice(sf, meta, data_off, f"{prefix}.suh")
                    if len(suh_raw) != zh.k_pad // 8:
                        raise ValueError(f"{sf}: {prefix}.suh: bit-1 length mismatch")
                    total_payload = 0
                    for tid in range(zh.num_tiers):
                        n16 = validate_n16(int(tier_n16[tid]))
                        cnt = int(to_arr[tid + 1]) - int(to_arr[tid])
                        exp_words = cnt * tiles_per_row * total_words_n16(n16)
                        pk = f"{prefix}.tier_{tid}.payload"
                        if exp_words > 0:
                            _require_key(pk, f"KRZ1 {prefix} tier {tid}")
                            nb = _key_bytes(pk)
                            if nb != exp_words * 2:
                                raise ValueError(
                                    f"{sf}: {pk}: truncated/mismatched payload {nb} B != {exp_words * 2} B"
                                )
                            total_payload += nb
                        elif pk in meta and _key_bytes(pk) != 0:
                            raise ValueError(f"{sf}: {pk}: non-empty payload for empty tier")
                    if total_payload != zh.total_payload_bytes:
                        raise ValueError(
                            f"{sf}: {prefix}: KRZ1 total_payload_bytes={zh.total_payload_bytes} "
                            f"!= actual tier payload bytes {total_payload}"
                        )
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
                if not allow_legacy_compat:
                    payload_key = next(
                        (f"{prefix}{suf}" for suf in (".stream", ".packed", ".trellis") if f"{prefix}{suf}" in meta),
                        None,
                    )
                    if payload_key is None:
                        raise ValueError(f"{sf}: {prefix}: missing payload tensor (.stream / .packed / .trellis)")
                    nb = _key_bytes(payload_key)
                    if nb != hdr.payload_bytes:
                        raise ValueError(
                            f"{sf}: {payload_key}: truncated/mismatched stream {nb} B != header {hdr.payload_bytes} B"
                        )
                    if hdr.flags & FLAG_USED_FP16_SQ:
                        raise ValueError(
                            f"{sf}: {prefix}: strict mode rejects legacy FLAG_USED_FP16_SQ (bit 0)"
                        )
                    _require_key(f"{prefix}.suh", f"KRQ1 {prefix}")
                    _require_key(f"{prefix}.svh", f"KRQ1 {prefix}")
                    suh_key = f"{prefix}.suh"
                    suh_raw = read_safetensors_tensor_slice(sf, meta, data_off, suh_key)
                    if hdr.suh_is_fp16:
                        if len(suh_raw) != 2 * hdr.k_pad:
                            raise ValueError(
                                f"{sf}: {suh_key}: FP16 suh length {len(suh_raw)} != {2 * hdr.k_pad}"
                            )
                        suh_f32 = np.frombuffer(suh_raw, dtype="<f2").astype(np.float32)
                        if not np.all(np.isfinite(suh_f32)) or np.any(suh_f32 == 0.0):
                            raise ValueError(f"{sf}: {suh_key}: non-finite or zero FP16 suh")
                    elif len(suh_raw) != hdr.k_pad // 8:
                        raise ValueError(
                            f"{sf}: {suh_key}: bit-1 suh length {len(suh_raw)} != {hdr.k_pad // 8}"
                        )
                    svh_raw = read_safetensors_tensor_slice(sf, meta, data_off, f"{prefix}.svh")
                    if len(svh_raw) != 2 * hdr.n_pad:
                        raise ValueError(
                            f"{sf}: {prefix}.svh: length {len(svh_raw)} != {2 * hdr.n_pad}"
                        )
                    svh_f32 = np.frombuffer(svh_raw, dtype="<f2").astype(np.float32)
                    if not np.all(np.isfinite(svh_f32)) or np.any(svh_f32 <= 0.0):
                        raise ValueError(f"{sf}: {prefix}.svh: non-finite or non-positive FP16 scale")
                    if hdr.flags & FLAG_HAS_G_SCALE:
                        _require_key(f"{prefix}.g_scale", f"KRQ1 {prefix}")
                        g_raw = read_safetensors_tensor_slice(sf, meta, data_off, f"{prefix}.g_scale")
                        if len(g_raw) != 4:
                            raise ValueError(f"{sf}: {prefix}.g_scale: length {len(g_raw)} != 4")
                        if not np.all(np.isfinite(np.frombuffer(g_raw, dtype="<f4"))):
                            raise ValueError(f"{sf}: {prefix}.g_scale: non-finite g_scale")
                    if hdr.flags & FLAG_HAS_S_ROW:
                        _require_key(f"{prefix}.s_row", f"KRQ1 {prefix}")
                        sr_raw = read_safetensors_tensor_slice(sf, meta, data_off, f"{prefix}.s_row")
                        if len(sr_raw) != 4 * hdr.n_out:
                            raise ValueError(
                                f"{sf}: {prefix}.s_row: length {len(sr_raw)} != {4 * hdr.n_out}"
                            )
                        if not np.all(np.isfinite(np.frombuffer(sr_raw, dtype="<f4"))):
                            raise ValueError(f"{sf}: {prefix}.s_row: non-finite s_row")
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
