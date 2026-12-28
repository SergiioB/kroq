# SPDX-License-Identifier: Apache-2.0
"""Clean-room OCP MXFP4 (E2M1+UE8M0) and FP8 (E4M3FN+UE8M0) weight dequantizers."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

# Exact OCP MXFP4 E2M1 magnitude/sign LUT (low nibble = even index, high nibble = odd index).
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Exact UE8M0 power-of-two scale LUT: e=0..254 -> 2^(e-127), e=255 -> NaN (fail-closed).
_UE8M0_LUT = np.empty(256, dtype=np.float32)
_UE8M0_LUT[0] = np.float32(math.ldexp(1.0, -127))
for _e in range(1, 255):
    _UE8M0_LUT[_e] = np.float32(math.ldexp(1.0, _e - 127))
_UE8M0_LUT[255] = np.float32(np.nan)

# Exact FP8 E4M3FN -> float32 LUT (0x7F/0xFF -> NaN, finite codes mapped via binary16 * 256.0).
_E4M3_LUT = np.empty(256, dtype=np.float32)
for _c in range(256):
    if (_c & 0x7F) == 0x7F:
        _E4M3_LUT[_c] = np.float32(np.nan)
    else:
        _h_bits = np.uint16(((_c & 0x7F) << 7) | ((_c & 0x80) << 8))
        _E4M3_LUT[_c] = np.float32(float(_h_bits.view(np.float16)) * 256.0)


def dequant_mxfp4_e2m1_ue8m0(q_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Dequantize packed OCP MXFP4 E2M1 [N, K/2] U8 + UE8M0 [N, K/32] U8 -> FP32 [N, K].

    Fail-closed on dtype/shape mismatches and reserved UE8M0 scale code e == 255 (NaN).
    """
    q = np.asarray(q_u8)
    s = np.asarray(scale_u8)
    if q.dtype != np.uint8 or s.dtype != np.uint8:
        raise TypeError(f"MXFP4 expects uint8 weight/scale, got {q.dtype}/{s.dtype}")
    if q.ndim != 2 or s.ndim != 2:
        raise ValueError(f"MXFP4 expects 2D arrays, got {q.shape}/{s.shape}")
    n_out, k_half = q.shape
    k_in = k_half * 2
    if k_in % 32 != 0 or s.shape != (n_out, k_in // 32):
        raise ValueError(f"MXFP4 shape mismatch: q={q.shape} (K={k_in}), scale={s.shape}")
    sc = _UE8M0_LUT[s]
    if not np.all(np.isfinite(sc)):
        raise ValueError("MXFP4 fail-closed: non-finite UE8M0 scale (e==255)")
    w = np.empty((n_out, k_in), dtype=np.float32)
    w[:, 0::2] = _E2M1_LUT[q & 0x0F]
    w[:, 1::2] = _E2M1_LUT[q >> 4]
    return (w.reshape(n_out, k_in // 32, 32) * sc[:, :, None]).reshape(n_out, k_in)


def dequant_fp8_e4m3_ue8m0(q_raw: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Dequantize FP8 E4M3FN [N, K] (uint8 view) + 1x32 UE8M0 [N, K/32] U8 -> FP32 [N, K].

    Fail-closed on FP8 NaN encodings (0x7F/0xFF) and reserved UE8M0 scale code e == 255.
    """
    q_arr = np.asarray(q_raw)
    s = np.asarray(scale_u8)
    if q_arr.itemsize != 1 or s.dtype != np.uint8:
        raise TypeError(f"FP8 E4M3FN expects 1-byte weights and uint8 scale, got {q_arr.dtype}/{s.dtype}")
    q_u8 = q_arr.view(np.uint8) if q_arr.dtype != np.uint8 else q_arr
    if q_u8.ndim != 2 or s.ndim != 2:
        raise ValueError(f"FP8 expects 2D arrays, got {q_u8.shape}/{s.shape}")
    n_out, k_in = q_u8.shape
    if k_in % 32 != 0 or s.shape != (n_out, k_in // 32):
        raise ValueError(f"FP8 shape mismatch: q={q_u8.shape}, scale={s.shape}")
    w = _E4M3_LUT[q_u8]
    if not np.all(np.isfinite(w)):
        raise ValueError("FP8 E4M3FN fail-closed: NaN code (0x7F/0xFF) encountered in weights")
    sc = _UE8M0_LUT[s]
    if not np.all(np.isfinite(sc)):
        raise ValueError("FP8 fail-closed: non-finite UE8M0 scale (e==255)")
    return (w.reshape(n_out, k_in // 32, 32) * sc[:, :, None]).reshape(n_out, k_in)


def dequant_weight_array(w: np.ndarray, scale: Optional[np.ndarray] = None) -> np.ndarray:
    """Convert raw FP32/FP16/MXFP4/FP8 weight arrays into contiguous FP32 [N, K]."""
    w_arr = np.asarray(w)
    if scale is not None:
        s_arr = np.asarray(scale)
        if s_arr.dtype == np.uint8 and w_arr.dtype == np.uint8 and w_arr.ndim == 2 and s_arr.ndim == 2:
            if w_arr.shape[1] * 2 == s_arr.shape[1] * 32:
                return dequant_mxfp4_e2m1_ue8m0(w_arr, s_arr)
            if w_arr.shape[1] == s_arr.shape[1] * 32:
                return dequant_fp8_e4m3_ue8m0(w_arr, s_arr)
            raise ValueError(f"Unknown U8 quantized layout: w={w_arr.shape}, scale={s_arr.shape}")
        if s_arr.dtype == np.uint8 and w_arr.itemsize == 1 and w_arr.ndim == 2 and s_arr.ndim == 2:
            return dequant_fp8_e4m3_ue8m0(w_arr, s_arr)
        return np.ascontiguousarray(w_arr.astype(np.float32) * s_arr.astype(np.float32))
    return np.ascontiguousarray(w_arr, dtype=np.float32)
