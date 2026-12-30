#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal runnable KroQ v1.0 quickstart (CPU-only, zero GPU required).

Demonstrates:
  1. Quantizing a synthetic [64, 256] linear weight matrix to canonical KRQ1 (3.0 bpw).
  2. Verifying 0-ULP circular trellis unpack -> repack parity.
  3. Computing a decoded matvec via both row-major 1x256 and tensor-core 16x16 layouts.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_PY_SRC = _REPO_ROOT / "python"
if _PY_SRC.is_dir() and str(_PY_SRC) not in sys.path:
    sys.path.insert(0, str(_PY_SRC))

from kroq import (  # noqa: E402
    FLAG_USE_H128_OUT,
    decode_linear_matvec_f32,
    decode_linear_matvec_tc16_f32,
    flags_suh_is_fp16,
    fwht_blocks_f32,
    pack_tile_n16,
    parse_header,
    quantize_linear_matrix,
    tensor_core_perm_256,
    unpack_tile_n16,
)
from kroq.quant import quantize_tiles_trellis  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(42)
    n_out, k_in = 64, 256
    w = (rng.standard_normal((n_out, k_in)) * 0.05).astype(np.float32)
    x = rng.standard_normal(k_in).astype(np.float32)

    # 1. Quantize to canonical KRQ1 at 3.0 bpw (n16 = 48)
    res = quantize_linear_matrix(w, prefix="layer0.q_proj", n16=48, state_bits=16, seed=42)
    hdr = parse_header(res.header, allow_legacy_compat=False)

    # 2. Verify 0-ULP bit-exact tile unpack -> repack round-trip on tile 0
    unpacked0 = unpack_tile_n16(res.packed[0], state_bits=hdr.state_bits, n16=hdr.n_sixteenths)
    repacked0 = pack_tile_n16(unpacked0["states"], hdr.n_sixteenths)
    assert np.array_equal(res.packed[0], repacked0), "0-ULP round-trip mismatch!"
    assert np.all(np.isfinite(unpacked0["f32"]))

    # 3. Row-major 1x256 matvec vs FP32 reference
    y_ref = w @ x
    h_out_mode = 128 if (hdr.flags & FLAG_USE_H128_OUT) else 16
    suh_kwargs = (
        {"suh_f16bits": res.suh} if flags_suh_is_fp16(hdr.flags) else {"suh_bits": res.suh}
    )
    y_q = decode_linear_matvec_f32(
        packed_w=res.packed,
        n_pad=hdr.n_pad,
        k_pad=hdr.k_pad,
        state_bits=hdr.state_bits,
        n16=hdr.n_sixteenths,
        x_in=x,
        h_in_mode=128,
        h_out_mode=h_out_mode,
        svh_f16bits=res.svh,
        s_row_f32=res.s_row,
        n_out=hdr.n_out,
        g_scale=float(res.g_scale[0]),
        **suh_kwargs,
    )
    rel_err = float(np.linalg.norm(y_q - y_ref) / max(np.linalg.norm(y_ref), 1e-12))

    # 4. Verify the normative 16x16 tensor-core permutation (perm_a / perm_i) and evaluate
    #    a properly permuted TC16-tiled matvec against both its exact dense reconstruction
    #    and the original W @ x reference.
    perm_a, perm_i = tensor_core_perm_256()
    assert np.array_equal(perm_i[perm_a], np.arange(256, dtype=np.int32))
    assert np.array_equal(perm_a[perm_i], np.arange(256, dtype=np.int32))

    tiles_k = hdr.k_pad // 16
    tiles_n = hdr.n_pad // 16
    h_tc_in, h_tc_out = 128, 16
    # Rotate W as W_rot = H_out W H_in; the TC16 matvec applies H_out(H_in(x) W_rot) * g_scale.
    w_rot = fwht_blocks_f32(fwht_blocks_f32(w, h_tc_in).T, h_tc_out).T
    g_scale_tc = float(np.sqrt(np.mean(w_rot * w_rot, dtype=np.float64)))
    w_norm = w_rot / np.float32(g_scale_tc)
    # TC16 tile (tk, tn) stores a 16x16 (k_local, n_local) block: trellis step p writes to
    # k_local = perm_a[p] >> 4, n_local = perm_a[p] & 15 (matching decode's perm_i gather).
    tc_target = np.empty((tiles_k * tiles_n, 256), dtype=np.float32)
    for tk in range(tiles_k):
        for tn in range(tiles_n):
            block = w_norm[tn * 16 : (tn + 1) * 16, tk * 16 : (tk + 1) * 16]
            tc_target[tk * tiles_n + tn] = block[perm_a & 15, perm_a >> 4]
    packed_tc, _ = quantize_tiles_trellis(
        tc_target, n16=hdr.n_sixteenths, state_bits=hdr.state_bits, n_passes=2
    )
    packed_tc = packed_tc.reshape(tiles_k, tiles_n, hdr.n_sixteenths)

    y_tc = decode_linear_matvec_tc16_f32(
        packed_w=packed_tc,
        n_pad=hdr.n_pad,
        k_pad=hdr.k_pad,
        state_bits=hdr.state_bits,
        n16=hdr.n_sixteenths,
        x_in=x,
        h_in=h_tc_in,
        h_out=h_tc_out,
        g_scale=g_scale_tc,
    )
    assert y_tc.shape == (hdr.n_pad,) and np.all(np.isfinite(y_tc))

    # Exact dense reconstruction from the same packed TC16 tiles (via perm_a) must match y_tc.
    w_dense_tc = np.empty((hdr.k_pad, hdr.n_pad), dtype=np.float32)
    for tk in range(tiles_k):
        for tn in range(tiles_n):
            tile_f32 = unpack_tile_n16(
                packed_tc[tk, tn], state_bits=hdr.state_bits, n16=hdr.n_sixteenths
            )["f32"]
            w_dense_tc[tk * 16 + (perm_a >> 4), tn * 16 + (perm_a & 15)] = tile_f32
    y_exact = (
        fwht_blocks_f32(fwht_blocks_f32(x, h_tc_in) @ w_dense_tc, h_tc_out)
        * np.float32(g_scale_tc)
    )
    assert np.allclose(y_tc, y_exact, atol=1e-4, rtol=1e-4), "TC16 perm_i matvec mismatch"
    tc16_rel_err = float(np.linalg.norm(y_tc - y_ref) / max(np.linalg.norm(y_ref), 1e-12))
    assert tc16_rel_err < 0.35, f"TC16 matvec diverged from W @ x: rel_l2={tc16_rel_err}"

    print(
        f"[PASS] KRQ1 quickstart: shape=({n_out},{k_in}) n16={hdr.n_sixteenths} "
        f"eff_bpw={res.eff_bpw:.3f} sqnr={res.sqnr_db:.2f} dB "
        f"matvec_rel_l2={rel_err:.4f} tc16_matvec_rel_l2={tc16_rel_err:.4f} "
        f"0ulp_roundtrip=OK tc16_perm=OK"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
