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
    pack_tile_n16,
    parse_header,
    quantize_linear_matrix,
    tensor_core_perm_256,
    unpack_tile_n16,
)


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

    # 4. Also verify the normative 16x16 tensor-core permutation (perm_a / perm_i)
    perm_a, perm_i = tensor_core_perm_256()
    assert np.array_equal(perm_i[perm_a], np.arange(256, dtype=np.int32))
    assert np.array_equal(perm_a[perm_i], np.arange(256, dtype=np.int32))

    # Evaluate a 16x256 TC16-tiled matvec (16 tiles along K x 1 tile along N)
    y_tc = decode_linear_matvec_tc16_f32(
        packed_w=res.packed[:16].reshape(16, 1, hdr.n_sixteenths),
        n_pad=16,
        k_pad=256,
        state_bits=hdr.state_bits,
        n16=hdr.n_sixteenths,
        x_in=x,
        h_in=128,
        h_out=16,
        g_scale=float(res.g_scale[0]),
    )
    assert y_tc.shape == (16,) and np.all(np.isfinite(y_tc))

    print(
        f"[PASS] KRQ1 quickstart: shape=({n_out},{k_in}) n16={hdr.n_sixteenths} "
        f"eff_bpw={res.eff_bpw:.3f} sqnr={res.sqnr_db:.2f} dB "
        f"matvec_rel_l2={rel_err:.4f} 0ulp_roundtrip=OK tc16_perm=OK"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
