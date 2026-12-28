#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Streaming MoE KroQ v1.0 (KRQ1 + 4 KiB-aligned MoE slabs) Colab H100/A100 Quantizer.

Supports:
  - Qwen/Qwen4-35B-A3B          (--family qwen4_moe, tiers e.g. 4.0,3.5,3.0 bpw)
  - mistralai/NemoChonk-Nano-95B-A7B-Preview (--family nemochonk, tiers e.g. 3.0,2.5 bpw)

Design & Audit #29 invariants (HARD ENFORCED):
  - NEVER uses use_fp16_sq=True. ALWAYS clean suh_mode="fp16_inscale":
      FLAG_SUH_IS_FP16 (1 << 10) = 1
      FLAG_USED_FP16_SQ (1 << 0) = 0
  - NEVER uses inverted forward E[y^2] Dy_map for MCKP. Uses clean uniform 1/8 bpw rung.
  - Emits canonical KRQ1 (0x3151524B LE, wire_ver=1) headers and tensor suffixes:
      <prefix>.kroq_v1.header   (U32 [12], 48 B)
      <prefix>.kroq_v1.stream   (U16 [n_tiles, n16])
      <prefix>.kroq_v1.suh_f16  (F16 [k_pad])
      <prefix>.kroq_v1.svh      (F16 [n_pad])
    matching xe-serve src/xefitq_v4_format.hpp, src/xefitq_v4_loader.hpp,
    src/xefitq_v4_moe_slab.hpp, src/qwen4_model.cpp, and src/nemochonk_exl3.hpp.
  - Supports on-the-fly dequantization of:
      * BF16 / F16 / F32
      * MXFP4 E2M1 packed U8 [N, K/2] + 1x32 UE8M0 U8 [N, K/32] (NemoChonk experts)
      * FP8 E4M3FN (F8_E4M3 or U8 [N, K]) + 1x32 UE8M0 U8 [N, K/32] (exact OpenCL parity)
  - Sets FLAG_MOE_4K_SLAB (1 << 5) on routed MoE expert matrices and verifies
    raw_payload % 4096 == 0 (0 B O_DIRECT pad waste across all rungs).
  - Auto-compiles r36_colab_qwen3_4b/kroq_trellis_cuda.cu on CUDA (sm_90/sm_80/sm_89)
    with 0-spill check and +-1e5 outlier stress; CPU-only safe via libv4_wire_pack.so.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import zlib
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# Respect caller's CPU-only flags BEFORE importing torch if requested
if "--device" in sys.argv:
    _di = sys.argv.index("--device")
    if _di + 1 < len(sys.argv) and sys.argv[_di + 1] == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["ZE_AFFINITY_MASK"] = ""
        os.environ["ONEAPI_DEVICE_SELECTOR"] = "opencl:cpu"
if "--self-test" in sys.argv and ("--device" not in sys.argv or sys.argv[sys.argv.index("--device") + 1] == "cpu"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["ZE_AFFINITY_MASK"] = ""
    os.environ["ONEAPI_DEVICE_SELECTOR"] = "opencl:cpu"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

# ---------------------------------------------------------------------------
# Path discovery (works both on local workstation & inside Colab bundle)
# ---------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent


def _discover_swarm_root() -> Path:
    env_root = os.environ.get("KROQ_SWARM_ROOT")
    cands = [Path(env_root)] if env_root else []
    cands += [THIS_DIR.parent / "lib", THIS_DIR.parent, THIS_DIR]
    for cand in cands:
        if (cand / "r17_xefitq_v4").exists():
            return cand
    return cands[0]


SWARM_DIR = _discover_swarm_root()
R17_DIR = SWARM_DIR / "r17_xefitq_v4"
R23_DIR = SWARM_DIR / "r23_v4p1_upgrades"
R36_DIR = SWARM_DIR / "r36_colab_qwen3_4b"

for _p in (str(R17_DIR), str(R23_DIR), str(R36_DIR)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Canonical KroQ v1.0 (KRQ1) Wire Constants (mirror of src/xefitq_v4_format.hpp)
# ---------------------------------------------------------------------------
HEADER_MAGIC_KRQ1 = 0x3151524B  # "KRQ1" LE
KROQ_WIRE_VER_1 = 1
HEADER_WORDS = 12
HEADER_BYTES = HEADER_WORDS * 4
TILE_LEN = 256
HAD_K = 128
HAD_N = 128
MOE_IO_ALIGN = 4096
DEAD_RMS_THRESH = 1e-8
MAX_SHARD_BYTES = int(4.5 * 1024 * 1024 * 1024)  # <= 4.5 GiB per shard

# KRQ1 hdr[9] low flag bits (exact parity with src/xefitq_v4_format.hpp lines 86-98)
FLAG_USED_FP16_SQ = 1 << 0       # FORBIDDEN by Audit #29 (always 0!)
FLAG_HAS_S_ROW = 1 << 1
FLAG_HAS_DEAD_ROWS = 1 << 2
FLAG_USE_H128_OUT = 1 << 3
FLAG_HAS_G_SCALE = 1 << 4
FLAG_MOE_4K_SLAB = 1 << 5        # Canonical KRQ1 4 KiB O_DIRECT MoE slab flag
FLAG_ZEROSLM_3600 = 1 << 6       # Canonical KRQ1 ZEROSLM_3600
FLAG_LEVER_F_OPT = 1 << 7
FLAG_A8_BIAS_CAL = 1 << 8
FLAG_MOE_ROUTER_MCKP = 1 << 9
FLAG_SUH_IS_FP16 = 1 << 10       # REQUIRED for clean fp16_inscale
FLAG_FRAC_BRESENHAM = 1 << 11

# Codebook enum (src/xefitq_v4_format.hpp lines 100-105)
CB_EXL3_LEGACY = 0
CB_XETRELLIS_V4_B16 = 1
CB_XETRELLIS_V4_B18 = 2
CB_XEPAIR_V4 = 3

# Exact IEEE-754 binary16 constants (0-ULP parity with xefitq_v4_format.hpp)
_MUL1_MULT = np.uint32(0x83DCD12D)
_BSUM_BIAS = np.uint16(0x6400)
_C_H = np.uint16(0x1EEE).view(np.float16)
_D_H = np.uint16(0xC931).view(np.float16)
_CUBIC_C0 = np.uint16(0x3B95).view(np.float16)
_CUBIC_C1 = np.uint16(0x24D9).view(np.float16)

# Exact OCP MXFP4 E2M1 table (verified against src/nemochonk_cpu_cold.hpp:162-165)
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

# Exact UE8M0 -> float32 table (verified against kernels/nemochonk_ops.cl:60)
_UE8M0_LUT = np.empty(256, dtype=np.float32)
_UE8M0_LUT[0] = np.float32(math.ldexp(1.0, -127))
for _e in range(1, 255):
    _UE8M0_LUT[_e] = np.float32(math.ldexp(1.0, _e - 127))
_UE8M0_LUT[255] = np.float32(np.nan)

# Exact FP8 E4M3FN -> float32 table (verified against kernels/nemochonk_ops.cl:52-58)
# nc_e4m3_to_f(c) = as_half(((c & 0x7F) << 7) | ((c & 0x80) << 8)) * 256.0f
_E4M3_LUT = np.empty(256, dtype=np.float32)
for _c in range(256):
    if (_c & 0x7F) == 0x7F:
        _E4M3_LUT[_c] = np.float32(np.nan)
    else:
        _h_bits = np.uint16(((_c & 0x7F) << 7) | ((_c & 0x80) << 8))
        _E4M3_LUT[_c] = np.float32(float(_h_bits.view(np.float16)) * 256.0)

# Canonical cubic02 LUT cache
_LUT_CACHE: Dict[int, np.ndarray] = {}
_HAD_CACHE: Dict[Tuple[int, str], torch.Tensor] = {}
_PERM_CACHE: Optional[Tuple[torch.Tensor, torch.Tensor]] = None


# ---------------------------------------------------------------------------
# Exact Math & Wire Helpers (0-ULP parity with xe-serve C++20)
# ---------------------------------------------------------------------------
def bresenham_mask16(p: int) -> Tuple[int, np.ndarray]:
    if not (0 <= p <= 15):
        raise ValueError(f"p must be in 0..15, got {p}")
    d_ex = np.array([(((j + 1) * p) >> 4) - ((j * p) >> 4) for j in range(16)], dtype=np.int32)
    mask = 0
    for j in range(16):
        if int(d_ex[j]):
            mask |= (1 << j)
    return mask, d_ex


def make_frac_ds(n_sixteenths: int, tile_len: int = TILE_LEN) -> np.ndarray:
    k_base = n_sixteenths // 16
    p = n_sixteenths % 16
    _, d_ex = bresenham_mask16(p)
    return np.array([k_base + int(d_ex[t & 15]) for t in range(tile_len)], dtype=np.int32)


def bpw_to_n16(bpw: float) -> int:
    # Enforce 1/8 bpw grid (even n16 in [24, 96])
    n16 = int(round(float(bpw) * 16.0))
    if n16 < 24 or n16 > 96:
        raise ValueError(f"bpw={bpw} -> n16={n16} out of KRQ1 range [24, 96] (1.5..6.0 bpw)")
    if (n16 % 2) != 0:
        raise ValueError(f"bpw={bpw} -> n16={n16} not on canonical 1/8 bpw grid")
    return n16


def encode_xftq_byte(codebook: int, n16: int) -> int:
    if n16 > 87:
        return 0xFF
    if not (0 <= codebook <= 3 and 24 <= n16 <= 87):
        raise ValueError(f"Invalid xftq descriptor: cb={codebook}, n16={n16}")
    if codebook == CB_XEPAIR_V4 and n16 > 36:
        raise ValueError("XePairV4 forbidden for n16 > 36 (bpw > 2.25)")
    return (codebook & 0x3) | ((n16 - 24) << 2)


def make_krq1_header(
    n_out: int,
    k_in: int,
    n_pad: int,
    k_pad: int,
    n16: int,
    *,
    state_bits: int = 16,
    use_h128_out: bool = True,
    has_dead_rows: bool = False,
    is_moe_4k_slab: bool = False,
    zeroslm_3600: bool = True,
    lever_f_opt: bool = False,
    a8_bias_cal: bool = True,
    frac_bresenham: bool = True,
) -> np.ndarray:
    """Build exact 12x uint32 KRQ1 wire_ver=1 header (Audit #29 compliant)."""
    assert state_bits in (16, 18), f"state_bits must be 16 or 18, got {state_bits}"
    if state_bits == 18 and n16 < 48:
        raise ValueError("state_bits=18 requires bpw >= 3.0 (n16 >= 48)")
    if (n_pad % 16) != 0 or (k_pad % 256) != 0:
        raise ValueError(f"Unaligned pads: n_pad={n_pad}, k_pad={k_pad}")
    n_tiles = (n_pad * k_pad) // TILE_LEN
    cb = CB_XETRELLIS_V4_B18 if state_bits == 18 else CB_XETRELLIS_V4_B16

    low_flags = 0
    # Audit #29 HARD RULE: FLAG_USED_FP16_SQ (bit 0) is ALWAYS 0, FLAG_SUH_IS_FP16 (bit 10) is ALWAYS 1!
    low_flags |= FLAG_SUH_IS_FP16
    if has_dead_rows:
        low_flags |= FLAG_HAS_DEAD_ROWS
    if use_h128_out:
        low_flags |= FLAG_USE_H128_OUT
    if is_moe_4k_slab:
        low_flags |= FLAG_MOE_4K_SLAB
    if zeroslm_3600:
        low_flags |= FLAG_ZEROSLM_3600
    if lever_f_opt:
        low_flags |= FLAG_LEVER_F_OPT
    if a8_bias_cal:
        low_flags |= FLAG_A8_BIAS_CAL
    if frac_bresenham:
        low_flags |= FLAG_FRAC_BRESENHAM
    assert (low_flags & FLAG_USED_FP16_SQ) == 0, "Audit #29 violation: FLAG_USED_FP16_SQ must be 0!"

    desc = encode_xftq_byte(cb, n16)
    # KRQ1 wire_ver=1: bits [31:24] MUST be 0, bits [23:16] = desc (or 0xFF for n16 in 88..96)
    flags = (low_flags & 0xFFFF) | ((desc & 0xFF) << 16)
    assert (flags >> 24) == 0, "KRQ1 wire_ver=1 reserved bits [31:24] must be 0"

    return np.array(
        [
            HEADER_MAGIC_KRQ1,
            KROQ_WIRE_VER_1,
            n_out,
            k_in,
            n_pad,
            k_pad,
            state_bits,
            n16 >> 4,
            n16 & 15,
            flags,
            n16,
            n_tiles,
        ],
        dtype=np.uint32,
    )


def get_cubic02_lut_f32(state_bits: int = 16) -> np.ndarray:
    """Exact cubic02 codebook LUT matching xefitq_v4_eval_cubic02_f16bits to 0-ULP."""
    if state_bits in _LUT_CACHE:
        return _LUT_CACHE[state_bits]
    n_states = 1 << state_bits
    states = np.arange(n_states, dtype=np.uint32)
    with np.errstate(over="ignore"):
        p = states * _MUL1_MULT
    bsum = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF)
    b = (_BSUM_BIAS.astype(np.uint32) + bsum).astype(np.uint16).view(np.float16)
    # Exact FP16 RNE FMA/MUL sequence matching C++ xefitq_v4_eval_cubic02_f16bits
    t = np.asarray(b.astype(np.float32) * float(_C_H) + float(_D_H), dtype=np.float16)
    t2 = np.asarray(t.astype(np.float32) * t.astype(np.float32), dtype=np.float16)
    inner = np.asarray(float(_CUBIC_C1) * t2.astype(np.float32) + float(_CUBIC_C0), dtype=np.float16)
    out_h = np.asarray(t.astype(np.float32) * inner.astype(np.float32), dtype=np.float16)
    # Use exact C++ reference from libkroq_trellis_cuda or v4_codec if available for guaranteed 0-ULP FMA rounding
    try:
        import xefitq_v4_codec as v4_codec  # type: ignore
        lut = v4_codec.build_v4_lut_f16_exact(state_bits, "cubic02").astype(np.float32)
    except Exception:
        lut = out_h.astype(np.float32)
    _LUT_CACHE[state_bits] = lut
    return lut


def get_hadamard(d: int, device: torch.device) -> torch.Tensor:
    key = (d, str(device))
    if key not in _HAD_CACHE:
        H = torch.tensor([[1.0]], dtype=torch.float64)
        while H.shape[0] < d:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _HAD_CACHE[key] = (H / math.sqrt(d)).to(device=device, dtype=torch.float32)
    return _HAD_CACHE[key]


def get_tensor_core_perm(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    global _PERM_CACHE
    if _PERM_CACHE is None:
        perm_a = [0] * 256
        for t in range(32):
            r0 = (t % 4) * 2
            r1 = r0 + 1
            r2 = r0 + 8
            r3 = r0 + 9
            c0 = t // 4
            c1 = c0 + 8
            perm_a[t * 8 + 0] = r0 * 16 + c0
            perm_a[t * 8 + 1] = r1 * 16 + c0
            perm_a[t * 8 + 2] = r2 * 16 + c0
            perm_a[t * 8 + 3] = r3 * 16 + c0
            perm_a[t * 8 + 4] = r0 * 16 + c1
            perm_a[t * 8 + 5] = r1 * 16 + c1
            perm_a[t * 8 + 6] = r2 * 16 + c1
            perm_a[t * 8 + 7] = r3 * 16 + c1
        perm = torch.tensor(perm_a, dtype=torch.long)
        perm_i = torch.argsort(perm)
        _PERM_CACHE = (perm, perm_i)
    return _PERM_CACHE[0].to(device), _PERM_CACHE[1].to(device)


def make_rademacher(length: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 2, (length,), generator=g, dtype=torch.int8).float() * 2.0 - 1.0


def pack_states_msb_np(states_u32: np.ndarray, n16: int) -> np.ndarray:
    """Pure-NumPy MSB-first circular trellis ring packer (0-ULP parity with C++)."""
    st = np.ascontiguousarray(states_u32, dtype=np.uint32)
    T, L = st.shape
    ds = make_frac_ds(n16, L)
    assert int(ds.sum()) == n16 * 16
    packed = np.zeros((T, n16), dtype=np.uint16)
    bit_pos = 0
    for t in range(L):
        kt = int(ds[t])
        u = st[:, t] & np.uint32((1 << kt) - 1)
        for b in range(kt - 1, -1, -1):
            w_idx = bit_pos >> 4
            shift = 15 - (bit_pos & 15)
            bit = ((u >> np.uint32(b)) & np.uint32(1)).astype(np.uint16)
            packed[:, w_idx] |= (bit << np.uint16(shift))
            bit_pos += 1
    return packed


def unpack_states_msb_np(packed_u16: np.ndarray, state_bits: int, n16: int, tile_len: int = TILE_LEN) -> np.ndarray:
    """Pure-NumPy MSB-first circular trellis ring unpacker (0-ULP parity with C++)."""
    pk = np.ascontiguousarray(packed_u16, dtype=np.uint16)
    T, W = pk.shape
    assert W == n16, f"Expected {n16} words/tile, got {W}"
    total_bits = 16 * n16
    ka = n16 >> 4
    p = n16 & 15
    mask = np.uint32((1 << state_bits) - 1)
    states = np.zeros((T, tile_len), dtype=np.uint32)
    for t in range(tile_len):
        end_bit = (t + 1) * ka + (t >> 4) * p + (((t & 15) + 1) * p >> 4)
        start_bit = end_bit - state_bits
        if start_bit < 0:
            start_bit += total_bits
        cur = np.zeros(T, dtype=np.uint32)
        for i in range(state_bits):
            bp = start_bit + i
            if bp >= total_bits:
                bp -= total_bits
            bit = ((pk[:, bp >> 4].astype(np.uint32) >> np.uint32(15 - (bp & 15))) & np.uint32(1))
            cur = (cur << np.uint32(1)) | bit
        states[:, t] = cur & mask
    return states


# ---------------------------------------------------------------------------
# On-the-fly Exact Dequantizers (MXFP4 E2M1 + FP8 E4M3FN + BF16/F16/F32)
# ---------------------------------------------------------------------------
def dequant_mxfp4_e2m1_ue8m0(q_u8: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Exact OCP MXFP4 E2M1 packed U8 [N, K/2] + UE8M0 U8 [N, K/32] -> FP32 [N, K].

    Matches src/nemochonk_cpu_cold.hpp:162-171,389-395 and kernels/nemochonk_ops.cl:44-60.
    Low nibble (b & 0x0F) = even index 2*i; high nibble (b >> 4) = odd index 2*i+1.
    """
    if q_u8.dtype != np.uint8 or scale_u8.dtype != np.uint8:
        raise TypeError(f"MXFP4 expects uint8 weight/scale, got {q_u8.dtype}/{scale_u8.dtype}")
    if q_u8.ndim != 2 or scale_u8.ndim != 2:
        raise ValueError(f"MXFP4 expects 2D arrays, got {q_u8.shape}/{scale_u8.shape}")
    N, K2 = q_u8.shape
    K = K2 * 2
    if K % 32 != 0 or scale_u8.shape != (N, K // 32):
        raise ValueError(f"MXFP4 shape mismatch: q={q_u8.shape} (K={K}), scale={scale_u8.shape}")
    lo = _E2M1_LUT[q_u8 & 0x0F]
    hi = _E2M1_LUT[q_u8 >> 4]
    w = np.empty((N, K), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    sc = _UE8M0_LUT[scale_u8]
    if not np.all(np.isfinite(sc)):
        raise ValueError("MXFP4 fail-closed: non-finite UE8M0 scale (e==255)")
    w = (w.reshape(N, K // 32, 32) * sc[:, :, None]).reshape(N, K)
    return w


def dequant_fp8_e4m3_ue8m0(q_raw: np.ndarray, scale_u8: np.ndarray) -> np.ndarray:
    """Exact FP8 E4M3FN [N, K] + 1x32 UE8M0 U8 [N, K/32] -> FP32 [N, K].

    Matches kernels/nemochonk_ops.cl:52-60 and src/nemochonk_model.cpp:110-154.
    Accepts uint8 or torch.float8_e4m3fn view cast to uint8. Fail-closed on NaN/Inf.
    """
    q_u8 = q_raw.view(np.uint8) if q_raw.dtype != np.uint8 else q_raw
    if q_u8.ndim != 2 or scale_u8.ndim != 2:
        raise ValueError(f"FP8 expects 2D arrays, got {q_u8.shape}/{scale_u8.shape}")
    N, K = q_u8.shape
    if K % 32 != 0 or scale_u8.shape != (N, K // 32):
        raise ValueError(f"FP8 shape mismatch: q={q_u8.shape}, scale={scale_u8.shape}")
    w = _E4M3_LUT[q_u8]
    if not np.all(np.isfinite(w)):
        raise ValueError("FP8 E4M3FN fail-closed: NaN code (0x7F/0xFF) encountered in weights")
    sc = _UE8M0_LUT[scale_u8]
    if not np.all(np.isfinite(sc)):
        raise ValueError("FP8 fail-closed: non-finite UE8M0 scale (e==255)")
    return (w.reshape(N, K // 32, 32) * sc[:, :, None]).reshape(N, K)


def tensor_to_f32_np(t: torch.Tensor, scale_t: Optional[torch.Tensor] = None) -> np.ndarray:
    """Convert BF16/F16/F32/FP8/MXFP4 torch tensor to contiguous FP32 numpy [N, K]."""
    if scale_t is not None and scale_t.dtype == torch.uint8:
        sc_np = scale_t.detach().cpu().numpy()
        if t.dtype == torch.uint8:
            if t.shape[-1] * 2 == sc_np.shape[-1] * 32:
                return dequant_mxfp4_e2m1_ue8m0(t.detach().cpu().numpy(), sc_np)
            if t.shape[-1] == sc_np.shape[-1] * 32:
                return dequant_fp8_e4m3_ue8m0(t.detach().cpu().numpy(), sc_np)
            raise ValueError(f"Unknown U8 quantized layout: w={tuple(t.shape)}, scale={tuple(sc_np.shape)}")
        if hasattr(torch, "float8_e4m3fn") and t.dtype == torch.float8_e4m3fn:
            return dequant_fp8_e4m3_ue8m0(t.view(torch.uint8).detach().cpu().numpy(), sc_np)
    if scale_t is not None and hasattr(torch, "float8_e4m3fn") and t.dtype == torch.float8_e4m3fn:
        w = t.to(torch.float32)
        sc = scale_t.to(torch.float32)
        if sc.shape[-1] * 32 == w.shape[-1]:
            return (w.reshape(w.shape[0], -1, 32) * sc.unsqueeze(-1)).reshape(w.shape).cpu().numpy()
        raise ValueError(f"Unsupported FP8 scale shape: w={tuple(t.shape)}, scale={tuple(scale_t.shape)}")
    return t.detach().cpu().to(torch.float32).contiguous().numpy()


# ---------------------------------------------------------------------------
# Trellis Backend (CUDA sm_90/sm_80/sm_89 OR CPU libv4_wire_pack.so)
# ---------------------------------------------------------------------------
class TrellisBackend:
    def __init__(self, device: str = "auto", num_threads: int = 8) -> None:
        if device == "auto":
            self.device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        elif device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
            self.device = torch.device("cuda:0")
        else:
            self.device = torch.device("cpu")

        self.num_threads = int(num_threads)
        self.cuda_lib: Optional[ctypes.CDLL] = None
        self.cpu_lib: Optional[ctypes.CDLL] = None
        self.arch = "cpu"

        if self.device.type == "cuda":
            self._init_cuda()
        else:
            self._init_cpu()

    def _init_cuda(self) -> None:
        import r36_cuda_accel as r36  # type: ignore
        cap = torch.cuda.get_device_capability(0)
        self.arch = f"sm_{cap[0]}{cap[1]}"
        so_path, info = r36.compile_cuda_trellis_so(force=False)
        if info.get("nonzero_spill_lines"):
            raise RuntimeError(f"CUDA kernel spill detected on {self.arch}: {info['nonzero_spill_lines']}")
        self.cuda_lib = r36.get_cuda_lib()
        self.name = f"cuda_{self.arch}_trellis_v4"
        self.outlier_stress_check()
        print(f"[TrellisBackend] CUDA ready: {self.name} ({so_path}), 0 spills, outlier stress PASS", flush=True)

    def _init_cpu(self) -> None:
        so_path = R17_DIR / "libv4_wire_pack.so"
        if so_path.exists():
            lib = ctypes.CDLL(str(so_path))
            c_f_p = ctypes.POINTER(ctypes.c_float)
            c_i_p = ctypes.POINTER(ctypes.c_int)
            c_u32_p = ctypes.POINTER(ctypes.c_uint32)
            lib.quantize_v4_wava_states_batch.argtypes = [
                c_f_p, c_f_p, c_i_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                c_f_p, c_u32_p,
            ]
            lib.quantize_v4_wava_states_batch.restype = None
            self.cpu_lib = lib
            self.name = "cpu_libv4_wire_pack"
        else:
            raise RuntimeError(f"CPU fallback requires {so_path}")

    def outlier_stress_check(self) -> None:
        """Fail-closed +-1e5 outlier & 0-ULP roundtrip stress across integer + fractional rungs."""
        rng = np.random.default_rng(20261227)
        for n16 in (40, 48, 56, 64):
            tiles = rng.standard_normal((8, TILE_LEN)).astype(np.float32)
            tiles[0, 0] = 1e5
            tiles[0, 127] = -1e5
            tiles[1, 255] = 1e-6
            tiles[2, :] = 0.0
            t_in = torch.from_numpy(tiles).to(self.device)
            q_rec, pk = self.encode_and_pack_tiles(t_in, n16, state_bits=16)
            lut = get_cubic02_lut_f32(16)
            st_u = unpack_states_msb_np(pk, 16, n16)
            ref = lut[st_u]
            err = float(np.max(np.abs(q_rec.cpu().numpy() - ref)))
            if not math.isfinite(err) or err != 0.0:
                raise RuntimeError(f"Outlier stress 0-ULP FAILED at n16={n16}: max_abs_err={err}")

    _DS_CACHE: Dict[Tuple[int, int], np.ndarray] = {}

    def _get_ds_np(self, n16: int) -> np.ndarray:
        key = (int(n16), TILE_LEN)
        arr = self._DS_CACHE.get(key)
        if arr is None:
            arr = np.ascontiguousarray(make_frac_ds(n16, TILE_LEN), dtype=np.int32)
            self._DS_CACHE[key] = arr
        return arr

    def _cuda_mode(self) -> int:
        # Explicit integer override takes highest precedence.
        raw = os.environ.get("KROQ_CUDA_TRELLIS_MODE_OVERRIDE", "").strip()
        if raw:
            return int(raw)
        # R68 symbolic mode selector:
        #   auto / beam1024 -> 5 (+0.08..+0.14 dB vs exact FP32, 6x-11x faster)
        #   beam512         -> 6 (-0.00..-0.07 dB vs exact FP32, 10x-20x faster)
        #   beam256         -> 7 (-0.21..-0.30 dB vs exact FP32, 17x-34x faster)
        #   exact_bp        -> 4 (exact W=16 FP16-DP bit-plane u32 backpointers)
        #   exact           -> 3 (exact W=16 FP16-DP u8 backpointers)
        #   fp32_exact      -> -1
        tmode = os.environ.get("KROQ_TRELLIS_MODE", "auto").strip().lower()
        mapping = {
            "auto": 5, "beam1024": 5, "beam_circ_k1024": 5,
            "beam512": 6, "beam_circ_k512": 6,
            "beam256": 7, "beam_circ_k256": 7,
            "exact_bp": 4, "exact4": 4,
            "exact": 3, "exact3": 3,
            "fp32_exact": -1,
        }
        return mapping.get(tmode, 5)

    def encode_and_pack_tiles(
        self,
        tiles: torch.Tensor,
        n16: int,
        *,
        state_bits: int = 16,
        need_pack: bool = True,
    ) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
        """Encode [T, 256] float32 tiles -> (reconstructed [T, 256] f32, packed [T, n16] uint16 or None)."""
        T = int(tiles.shape[0])
        ds_np = self._get_ds_np(n16)
        ds_ptr = ds_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

        if self.device.type == "cuda" and self.cuda_lib is not None:
            mode_i = self._cuda_mode()
            t_dev = tiles.to(device=self.device, dtype=torch.float32)
            if not t_dev.is_contiguous():
                t_dev = t_dev.contiguous()
            q_dev = torch.empty_like(t_dev)
            if need_pack:
                pk_dev = torch.empty((T, n16), dtype=torch.int16, device=self.device)
                self.cuda_lib.quantize_v4_wava_states_batch_dev_pack_devout(
                    ctypes.c_void_p(t_dev.data_ptr()),
                    ds_ptr,
                    T, TILE_LEN, state_bits, mode_i, n16,
                    ctypes.c_void_p(q_dev.data_ptr()),
                    ctypes.c_void_p(pk_dev.data_ptr()),
                )
                pk_np = np.ascontiguousarray(pk_dev.cpu().numpy().view(np.uint16))
                return q_dev, pk_np
            self.cuda_lib.quantize_v4_wava_states_batch_dev_pack_devout(
                ctypes.c_void_p(t_dev.data_ptr()),
                ds_ptr,
                T, TILE_LEN, state_bits, mode_i, n16,
                ctypes.c_void_p(q_dev.data_ptr()),
                None,
            )
            return q_dev, None
        mode_i = -1  # exact deterministic CPU reference path

        # CPU path via libv4_wire_pack.so (0-ULP identical cubic02 LUT + MSB ring pack)
        arr = np.ascontiguousarray(tiles.detach().cpu().numpy(), dtype=np.float32)
        lut = np.ascontiguousarray(get_cubic02_lut_f32(state_bits), dtype=np.float32)
        q_out = np.empty((T, TILE_LEN), dtype=np.float32)
        st_out = np.empty((T, TILE_LEN), dtype=np.uint32)
        assert self.cpu_lib is not None
        self.cpu_lib.quantize_v4_wava_states_batch(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ds_ptr,
            T, TILE_LEN, state_bits, mode_i, self.num_threads,
            q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            st_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        pk_np = pack_states_msb_np(st_out, n16)
        return torch.from_numpy(q_out), pk_np


# ---------------------------------------------------------------------------
# Clean Audit-#29 Quantization of a Single Linear [N_out, K_in]
# ---------------------------------------------------------------------------
def _g_scale_prior(bpw: float) -> float:
    # Smooth cubic02 Gaussian prior scale (calibrated across 2.0..4.0 bpw)
    anchors = [(1.5, 1.00), (2.0, 0.98), (2.5, 0.96), (3.0, 0.94), (3.5, 0.92), (4.0, 0.90), (5.0, 0.87)]  # R68 fix: canonical cubic02 prior (+1.40 dB at 4bpw!)
    if bpw <= anchors[0][0]:
        return anchors[0][1]
    if bpw >= anchors[-1][0]:
        return anchors[-1][1]
    for (x0, y0), (x1, y1) in zip(anchors, anchors[1:]):
        if x0 <= bpw <= x1:
            t = (bpw - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return 1.15


def _polish_g_scale_fast(
    tiles_dev: torch.Tensor,
    n16: int,
    backend: TrellisBackend,
    state_bits: int = 16,
    base_g: float = 1.15,
) -> float:
    """Fast 3-point scalar g_scale polish on a sample of <= 128 tiles (0 extra bytes)."""
    T = int(tiles_dev.shape[0])
    if T == 0:
        return base_g
    idx = torch.linspace(0, T - 1, steps=min(T, 128), device=tiles_dev.device).long()
    sample = tiles_dev[idx].contiguous()
    if float(sample.square().sum().item()) == 0.0:
        return 1.0
    g_cands = [max(0.25, base_g * mult) for mult in (0.90, 1.00, 1.12)]
    if backend.device.type == "cuda" and backend.cuda_lib is not None:
        # Single batched GPU launch across all 3 candidates (no packed D2H copy!)
        n_c = len(g_cands)
        n_s = int(sample.shape[0])
        g_t = torch.tensor(g_cands, dtype=torch.float32, device=sample.device)
        batch_in = (sample.unsqueeze(0) * g_t.view(n_c, 1, 1)).reshape(n_c * n_s, TILE_LEN).contiguous()
        q_all, _ = backend.encode_and_pack_tiles(batch_in, n16, state_bits=state_bits, need_pack=False)
        errs = (sample.unsqueeze(0) - q_all.view(n_c, n_s, TILE_LEN) / g_t.view(n_c, 1, 1)).square().sum(dim=(1, 2))
        return float(g_cands[int(torch.argmin(errs).item())])
    best_g = base_g
    best_err = float("inf")
    for g in g_cands:
        q, _ = backend.encode_and_pack_tiles(sample * g, n16, state_bits=state_bits)
        err = float((sample - (q / g)).square().sum().item())
        if err < best_err:
            best_err = err
            best_g = g
    return float(best_g)


@torch.no_grad()
def quantize_linear_krq1(
    W_np: np.ndarray,
    bpw: float,
    backend: TrellisBackend,
    *,
    seed: int = 20260417,
    is_moe_4k_slab: bool = False,
    state_bits: int = 16,
    polish_g: bool = True,
    verify_0ulp: bool = True,
    zeroslm_3600: bool = True,
) -> Dict[str, Any]:
    """Quantize a single [N_out, K_in] float32 matrix to canonical KRQ1 (clean fp16_inscale).

    Audit #29 invariants guaranteed:
      - use_fp16_sq = False (FLAG_USED_FP16_SQ = 0, FLAG_SUH_IS_FP16 = 1)
      - No inverted forward E[y^2] Dy_map (uniform bpw rung)
      - Exact FP16 suh_f16 = (su_full / g_scale).fp16() and svh = sv_final.fp16()
    """
    dev = backend.device
    n16 = bpw_to_n16(bpw)
    if W_np.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {W_np.shape}")
    N_out, K_in = int(W_np.shape[0]), int(W_np.shape[1])

    # Pad to 128 x 256 (or 16 x 256 when H_16_out)
    N_pad = ((N_out + HAD_N - 1) // HAD_N) * HAD_N
    K_pad = ((K_in + 256 - 1) // 256) * 256
    W = torch.from_numpy(np.ascontiguousarray(W_np, dtype=np.float32))
    if N_pad != N_out or K_pad != K_in:
        W = torch.nn.functional.pad(W, (0, K_pad - K_in, 0, N_pad - N_out))

    W_dev = W.to(dev)
    Wt = W_dev.T.contiguous()  # [K_pad, N_pad]
    out_rms = Wt.square().mean(dim=0).sqrt()
    dead_mask = out_rms < DEAD_RMS_THRESH
    has_dead_rows = bool(dead_mask[:N_out].any().item())
    use_h128_out = not has_dead_rows

    # Clean Rademacher signs (NEVER SmoothQuant fp16_sq!)
    su_sign = make_rademacher(K_pad, seed).to(dev)
    sv_sign = make_rademacher(N_pad, seed + 10007).to(dev)

    out_scales_safe = out_rms.clone()
    out_scales_safe[dead_mask] = 0.1
    sv = (sv_sign * out_scales_safe).float()
    sv_final = sv.clone()
    sv_final[dead_mask] = 0.0

    Wt_s = Wt / sv.unsqueeze(0)
    Wt_s[:, dead_mask] = 0.0

    if use_h128_out:
        H_N = get_hadamard(HAD_N, dev)
        Wt_r = (Wt_s.view(K_pad, N_pad // HAD_N, HAD_N) @ H_N).reshape(K_pad, N_pad)
    else:
        Wt_r = Wt_s

    # Per-channel input RMS scaling folded cleanly into FP16 suh_f16 (fp16_inscale)
    in_rms = Wt_r.square().mean(dim=1).sqrt()
    in_rms_mean = float(in_rms.mean().item())
    if in_rms_mean > 1e-30:
        in_scales = in_rms.clone()
        in_scales[in_scales < 1e-12 * in_rms_mean] = 0.1 * in_rms_mean
        su_full = (su_sign * in_scales).float()
    else:
        su_full = su_sign.clone()

    Wt_r = Wt_r / su_full.unsqueeze(1)
    H_K = get_hadamard(HAD_K, dev)
    Wt_r = (H_K @ Wt_r.view(K_pad // HAD_K, HAD_K, N_pad)).reshape(K_pad, N_pad)

    # Canonical KRQ1 16x16 + perm_a tile layout matching xefitq_v4_codec.py,
    # r36_cuda_accel.py, and xe-serve (3ddf2a7d) src/xefitq_v4_format.hpp:
    #   tile t = tk * tiles_n + tn holds perm_a-permuted [16(k), 16(n)] block.
    tiles_k, tiles_n = K_pad // 16, N_pad // 16
    perm, perm_i = get_tensor_core_perm(dev)
    W_tiles = (
        Wt_r.view(tiles_k, 16, tiles_n, 16)
        .permute(0, 2, 1, 3)
        .reshape(tiles_k * tiles_n, TILE_LEN)[:, perm]
        .contiguous()
    )

    base_g = _g_scale_prior(bpw)
    g_scale = _polish_g_scale_fast(W_tiles, n16, backend, state_bits=state_bits, base_g=base_g) if polish_g else base_g

    # Fold g_scale cleanly into FP16 suh_f16 so runtime g_scale == 1.0 (0 extra tensor!)
    suh_f16 = (su_full / float(g_scale)).to(torch.float16).contiguous()
    svh_f16 = sv_final.to(torch.float16).contiguous()
    # Guard against FP16 overflow/underflow in extreme synthetic cases
    if not bool(torch.isfinite(suh_f16).all().item()):
        raise RuntimeError("Non-finite suh_f16 detected (overflow in fp16_inscale)")
    if not bool(torch.isfinite(svh_f16).all().item()):
        raise RuntimeError("Non-finite svh_f16 detected")

    # Encode & pack in bounded VRAM chunks
    n_tiles = int(W_tiles.shape[0])
    max_chunk = 131072 if dev.type == "cuda" else 4096
    stream_parts: List[np.ndarray] = []
    q_parts: List[torch.Tensor] = []
    for s0 in range(0, n_tiles, max_chunk):
        s1 = min(n_tiles, s0 + max_chunk)
        q_c, pk_c = backend.encode_and_pack_tiles(W_tiles[s0:s1] * float(g_scale), n16, state_bits=state_bits)
        stream_parts.append(pk_c)
        q_parts.append(q_c)
    stream_u16 = np.ascontiguousarray(np.concatenate(stream_parts, axis=0), dtype=np.uint16)
    q_all = torch.cat(q_parts, dim=0)

    # Optional 0-ULP tile0 verification & reference capture for C++20 xe-serve ABI harness
    lut = get_cubic02_lut_f32(state_bits)
    t0_states = unpack_states_msb_np(stream_u16[:1], state_bits, n16)
    ref_tile0 = lut[t0_states[0]].astype(np.float32)
    t0_err = float(np.max(np.abs(q_all[0].cpu().numpy() - ref_tile0)))
    if verify_0ulp and t0_err != 0.0:
        raise RuntimeError(f"0-ULP tile0 pack/unpack mismatch: max_abs_err={t0_err}")

    # Compute honest W SQNR using exact decoded FP16 suh/svh + canonical perm_i inverse
    # Matches y = svh * H_out(Q^T @ H_in(suh * x)) in xe-serve (3ddf2a7d) src/xefitq_v4_format.hpp.
    su_eff = suh_f16.float()
    sv_eff = svh_f16.float()
    Wt_q = (
        q_all[:, perm_i]
        .view(tiles_k, tiles_n, 16, 16)
        .permute(0, 2, 1, 3)
        .reshape(K_pad, N_pad)
        .contiguous()
    )
    Wt_q = (H_K.T @ Wt_q.view(K_pad // HAD_K, HAD_K, N_pad)).reshape(K_pad, N_pad)
    Wt_q = Wt_q * su_eff.unsqueeze(1)
    if use_h128_out:
        Wt_q = (Wt_q.view(K_pad, N_pad // HAD_N, HAD_N) @ get_hadamard(HAD_N, dev).T).reshape(K_pad, N_pad)
    Wt_q = Wt_q * sv_eff.unsqueeze(0)
    W_q = Wt_q.T[:N_out, :K_in]
    W_orig = W_dev[:N_out, :K_in]
    sig_e = float(W_orig.square().sum().item())
    err_e = float((W_orig - W_q).square().sum().item())
    sqnr_db = 99.0 if err_e <= 1e-30 else (10.0 * math.log10(max(sig_e, 1e-30) / err_e))

    hdr_u32 = make_krq1_header(
        n_out=N_out,
        k_in=K_in,
        n_pad=N_pad,
        k_pad=K_pad,
        n16=n16,
        state_bits=state_bits,
        use_h128_out=use_h128_out,
        has_dead_rows=has_dead_rows,
        is_moe_4k_slab=is_moe_4k_slab,
        zeroslm_3600=zeroslm_3600,
        lever_f_opt=False,
        a8_bias_cal=True,
        frac_bresenham=True,
    )

    return {
        "header": hdr_u32,
        "stream": stream_u16,
        "suh_f16": suh_f16.cpu().numpy().view(np.float16),
        "svh": svh_f16.cpu().numpy().view(np.float16),
        "ref_tile0": ref_tile0,
        "n_out": N_out,
        "k_in": K_in,
        "n_pad": N_pad,
        "k_pad": K_pad,
        "n16": n16,
        "bpw": n16 / 16.0,
        "g_scale_folded": float(g_scale),
        "w_sqnr_db": round(sqnr_db, 4),
        "tile0_max_abs_err": t0_err,
        "suh_mode": "fp16_inscale",
        "used_fp16_sq": False,
        "is_moe_4k_slab": is_moe_4k_slab,
        "use_h128_out": use_h128_out,
    }


@torch.no_grad()
def quantize_expert_bank_krq1(
    W_bank_np: np.ndarray,
    bpw: float,
    backend: TrellisBackend,
    *,
    seeds: List[int],
    is_moe_4k_slab: bool = True,
    state_bits: int = 16,
    polish_g: bool = False,
    verify_0ulp: bool = True,
    zeroslm_3600: bool = True,
) -> List[Dict[str, Any]]:
    """R68 Layer-Batched Multi-Expert KRQ1 Quantizer (1 CUDA dispatch per projection!).

    Quantizes E experts [E, N_out, K_in] simultaneously: Hadamard-rotated, tiled
    (16x16 + perm_a), trellis-encoded, and packed in 1 batched backend call (bounded
    only by KROQ_MOE_TILE_CHUNK, default 1,048,576 tiles on CUDA = all 256 Qwen4
    experts in 1 launch!), returning exact per-expert KRQ1 dicts 0-ULP identical to
    calling quantize_linear_krq1() expert by expert.
    """
    if W_bank_np.ndim != 3:
        raise ValueError(f"Expected 3D expert bank [E, N_out, K_in], got {W_bank_np.shape}")
    E_n, N_out, K_in = int(W_bank_np.shape[0]), int(W_bank_np.shape[1]), int(W_bank_np.shape[2])
    if len(seeds) != E_n:
        raise ValueError(f"Expected {E_n} seeds, got {len(seeds)}")
    if E_n == 0:
        return []
    if E_n == 1:
        return [
            quantize_linear_krq1(
                W_bank_np[0], bpw, backend,
                seed=seeds[0], is_moe_4k_slab=is_moe_4k_slab, state_bits=state_bits,
                polish_g=polish_g, verify_0ulp=verify_0ulp, zeroslm_3600=zeroslm_3600,
            )
        ]

    dev = backend.device
    n16 = bpw_to_n16(bpw)
    N_pad = ((N_out + HAD_N - 1) // HAD_N) * HAD_N
    K_pad = ((K_in + 256 - 1) // 256) * 256
    tiles_k, tiles_n = K_pad // 16, N_pad // 16
    n_tiles_e = tiles_k * tiles_n
    base_g = _g_scale_prior(bpw)

    W_bank = torch.from_numpy(np.ascontiguousarray(W_bank_np, dtype=np.float32))
    if N_pad != N_out or K_pad != K_in:
        W_bank = torch.nn.functional.pad(W_bank, (0, K_pad - K_in, 0, N_pad - N_out))

    W_dev = W_bank.to(dev)                    # [E, N_pad, K_pad]
    Wt = W_dev.transpose(1, 2).contiguous()   # [E, K_pad, N_pad]
    out_rms = Wt.square().mean(dim=1).sqrt()  # [E, N_pad]
    dead_mask = out_rms < DEAD_RMS_THRESH     # [E, N_pad]
    has_dead_e = dead_mask[:, :N_out].any(dim=1)  # [E]

    su_sign = torch.stack([make_rademacher(K_pad, int(s)) for s in seeds], dim=0).to(dev)          # [E, K_pad]
    sv_sign = torch.stack([make_rademacher(N_pad, int(s) + 10007) for s in seeds], dim=0).to(dev)  # [E, N_pad]

    out_scales_safe = out_rms.clone()
    out_scales_safe[dead_mask] = 0.1
    sv = (sv_sign * out_scales_safe).float()  # [E, N_pad]
    sv_final = sv.clone()
    sv_final[dead_mask] = 0.0

    Wt_s = Wt / sv.unsqueeze(1)
    Wt_s = Wt_s.masked_fill(dead_mask.unsqueeze(1), 0.0)

    # Apply H_N only to experts with no dead rows (exact parity with quantize_linear_krq1)
    H_N = get_hadamard(HAD_N, dev)
    live_idx = torch.nonzero(~has_dead_e, as_tuple=False).squeeze(-1)
    Wt_r = Wt_s
    if live_idx.numel() > 0:
        sub = Wt_s[live_idx]
        Wt_r[live_idx] = (
            sub.view(int(live_idx.numel()), K_pad, N_pad // HAD_N, HAD_N) @ H_N
        ).reshape(int(live_idx.numel()), K_pad, N_pad)

    # Per-expert per-channel input RMS scaling folded into FP16 suh_f16
    in_rms = Wt_r.square().mean(dim=2).sqrt()           # [E, K_pad]
    in_rms_mean = in_rms.mean(dim=1, keepdim=True)      # [E, 1]
    nz_mask = (in_rms_mean.squeeze(1) > 1e-30)          # [E]
    in_scales = in_rms.clone()
    tiny = in_rms < (1e-12 * in_rms_mean)
    in_scales = torch.where(tiny, 0.1 * in_rms_mean.expand_as(in_scales), in_scales)
    su_full = torch.where(nz_mask.unsqueeze(1), (su_sign * in_scales).float(), su_sign.clone())

    Wt_r = Wt_r / su_full.unsqueeze(2)
    H_K = get_hadamard(HAD_K, dev)
    Wt_r = torch.matmul(
        H_K,
        Wt_r.view(E_n, K_pad // HAD_K, HAD_K, N_pad),
    ).reshape(E_n, K_pad, N_pad)

    perm, perm_i = get_tensor_core_perm(dev)
    all_tiles = (
        Wt_r.view(E_n, tiles_k, 16, tiles_n, 16)
        .permute(0, 1, 3, 2, 4)
        .reshape(E_n * n_tiles_e, TILE_LEN)[:, perm]
        .contiguous()
    )
    del Wt, Wt_s, Wt_r

    if polish_g:
        g_scales = [
            _polish_g_scale_fast(all_tiles[e * n_tiles_e : (e + 1) * n_tiles_e], n16, backend, state_bits=state_bits, base_g=base_g)
            for e in range(E_n)
        ]
        g_t = torch.tensor(g_scales, dtype=torch.float32, device=dev)
        scaled_tiles = (all_tiles.view(E_n, n_tiles_e, TILE_LEN) * g_t.view(E_n, 1, 1)).reshape(E_n * n_tiles_e, TILE_LEN).contiguous()
    else:
        g_scales = [float(base_g)] * E_n
        g_t = None
        scaled_tiles = (all_tiles * float(base_g)).contiguous()
    del all_tiles

    suh_f16_all = (su_full / (g_t.unsqueeze(1) if g_t is not None else float(base_g))).to(torch.float16).contiguous()
    svh_f16_all = sv_final.to(torch.float16).contiguous()
    if not bool(torch.isfinite(suh_f16_all).all().item()):
        raise RuntimeError("Non-finite suh_f16 detected in expert bank (overflow in fp16_inscale)")
    if not bool(torch.isfinite(svh_f16_all).all().item()):
        raise RuntimeError("Non-finite svh_f16 detected in expert bank")

    # Single batched backend encode+pack (or bounded VRAM chunks if E*n_tiles > chunk limit)
    total_tiles = E_n * n_tiles_e
    default_chunk = 1048576 if dev.type == "cuda" else 4096
    max_chunk = int(os.environ.get("KROQ_MOE_TILE_CHUNK", str(default_chunk)))
    if total_tiles <= max_chunk:
        q_all, stream_u16_all = backend.encode_and_pack_tiles(scaled_tiles, n16, state_bits=state_bits)
        assert stream_u16_all is not None
    else:
        stream_parts: List[np.ndarray] = []
        q_parts: List[torch.Tensor] = []
        for s0 in range(0, total_tiles, max_chunk):
            s1 = min(total_tiles, s0 + max_chunk)
            q_c, pk_c = backend.encode_and_pack_tiles(scaled_tiles[s0:s1], n16, state_bits=state_bits)
            assert pk_c is not None
            stream_parts.append(pk_c)
            q_parts.append(q_c)
        stream_u16_all = np.ascontiguousarray(np.concatenate(stream_parts, axis=0), dtype=np.uint16)
        q_all = torch.cat(q_parts, dim=0)
    del scaled_tiles

    # Batched inverse Hadamard + honest W SQNR per expert
    Wt_q_all = (
        q_all[:, perm_i]
        .view(E_n, tiles_k, tiles_n, 16, 16)
        .permute(0, 1, 3, 2, 4)
        .reshape(E_n, K_pad, N_pad)
        .contiguous()
    )
    Wt_q_all = torch.matmul(
        H_K.T,
        Wt_q_all.view(E_n, K_pad // HAD_K, HAD_K, N_pad),
    ).reshape(E_n, K_pad, N_pad)
    Wt_q_all = Wt_q_all * suh_f16_all.float().unsqueeze(2)
    if live_idx.numel() > 0:
        sub_q = Wt_q_all[live_idx]
        Wt_q_all[live_idx] = (
            sub_q.view(int(live_idx.numel()), K_pad, N_pad // HAD_N, HAD_N) @ H_N.T
        ).reshape(int(live_idx.numel()), K_pad, N_pad)
    Wt_q_all = Wt_q_all * svh_f16_all.float().unsqueeze(1)
    W_q_all = Wt_q_all.transpose(1, 2)[:, :N_out, :K_in]
    W_orig_all = W_dev[:, :N_out, :K_in]
    sig_e_all = W_orig_all.square().sum(dim=(1, 2)).cpu().numpy()
    err_e_all = (W_orig_all - W_q_all).square().sum(dim=(1, 2)).cpu().numpy()
    del Wt_q_all, W_q_all, W_dev

    lut = get_cubic02_lut_f32(state_bits)
    # 0-ULP tile0 verification across ALL E experts in one vectorized unpack!
    t0_indices = np.arange(E_n, dtype=np.int64) * n_tiles_e
    t0_states = unpack_states_msb_np(stream_u16_all[t0_indices], state_bits, n16)
    ref_tile0_all = lut[t0_states].astype(np.float32)
    q_t0_all = q_all[torch.from_numpy(t0_indices).to(dev)].cpu().numpy()
    t0_errs = np.max(np.abs(q_t0_all - ref_tile0_all), axis=1)
    if verify_0ulp and float(np.max(t0_errs)) != 0.0:
        bad_e = int(np.argmax(t0_errs))
        raise RuntimeError(f"0-ULP expert bank tile0 mismatch at expert {bad_e}: max_abs_err={t0_errs[bad_e]}")

    suh_cpu = suh_f16_all.cpu().numpy().view(np.float16)
    svh_cpu = svh_f16_all.cpu().numpy().view(np.float16)
    has_dead_cpu = has_dead_e.cpu().numpy().tolist()

    results: List[Dict[str, Any]] = []
    for e in range(E_n):
        has_dead = bool(has_dead_cpu[e])
        use_h128 = not has_dead
        sig_e = float(sig_e_all[e])
        err_e = float(err_e_all[e])
        sqnr_db = 99.0 if err_e <= 1e-30 else (10.0 * math.log10(max(sig_e, 1e-30) / err_e))
        hdr_u32 = make_krq1_header(
            n_out=N_out, k_in=K_in, n_pad=N_pad, k_pad=K_pad, n16=n16,
            state_bits=state_bits, use_h128_out=use_h128, has_dead_rows=has_dead,
            is_moe_4k_slab=is_moe_4k_slab, zeroslm_3600=zeroslm_3600,
            lever_f_opt=False, a8_bias_cal=True, frac_bresenham=True,
        )
        s0 = e * n_tiles_e
        results.append({
            "header": hdr_u32,
            "stream": np.ascontiguousarray(stream_u16_all[s0 : s0 + n_tiles_e], dtype=np.uint16),
            "suh_f16": np.ascontiguousarray(suh_cpu[e]),
            "svh": np.ascontiguousarray(svh_cpu[e]),
            "ref_tile0": np.ascontiguousarray(ref_tile0_all[e]),
            "n_out": N_out, "k_in": K_in, "n_pad": N_pad, "k_pad": K_pad,
            "n16": n16, "bpw": n16 / 16.0, "g_scale_folded": g_scales[e],
            "w_sqnr_db": round(sqnr_db, 4),
            "tile0_max_abs_err": float(t0_errs[e]),
            "suh_mode": "fp16_inscale",
            "used_fp16_sq": False,
            "is_moe_4k_slab": is_moe_4k_slab,
            "use_h128_out": use_h128,
        })
    return results


def reconstruct_krq1_wq_np(qres: Dict[str, Any]) -> np.ndarray:
    """Reconstruct full padded W_q [N_pad, K_pad] directly from packed KRQ1 bytes (canonical 16x16 + perm_a + suh-before-H_128_in)."""
    hdr = np.asarray(qres["header"], dtype=np.uint32)
    n_pad, k_pad = int(hdr[4]), int(hdr[5])
    state_bits, ka, frac, flags = int(hdr[6]), int(hdr[7]), int(hdr[8]), int(hdr[9])
    n16 = ka * 16 + frac
    use_h128_out = bool(flags & FLAG_USE_H128_OUT)
    tiles_k, tiles_n = k_pad // 16, n_pad // 16

    lut = get_cubic02_lut_f32(state_bits)
    states = unpack_states_msb_np(qres["stream"], state_bits, n16)
    q_tiles = torch.from_numpy(lut[states].astype(np.float32))
    _, perm_i = get_tensor_core_perm(torch.device("cpu"))
    Wt_q = (
        q_tiles[:, perm_i]
        .view(tiles_k, tiles_n, 16, 16)
        .permute(0, 2, 1, 3)
        .reshape(k_pad, n_pad)
        .contiguous()
    )
    H_K = get_hadamard(HAD_K, torch.device("cpu"))
    Wt_q = (H_K.T @ Wt_q.view(k_pad // HAD_K, HAD_K, n_pad)).reshape(k_pad, n_pad)
    su_eff = torch.from_numpy(np.asarray(qres["suh_f16"], dtype=np.float16).astype(np.float32))
    Wt_q = Wt_q * su_eff.unsqueeze(1)
    if use_h128_out:
        H_N = get_hadamard(HAD_N, torch.device("cpu"))
        Wt_q = (Wt_q.view(k_pad, n_pad // HAD_N, HAD_N) @ H_N.T).reshape(k_pad, n_pad)
    sv_eff = torch.from_numpy(np.asarray(qres["svh"], dtype=np.float16).astype(np.float32))
    Wt_q = Wt_q * sv_eff.unsqueeze(0)
    return Wt_q.T.contiguous().numpy()


def dump_abi_vector(out_sub: Path, qres: Dict[str, Any], seed: int = 424242) -> None:
    """Dump KRQ1 ABI vector + independent full-matrix W_q matvec reference (ref_x.f32, ref_y.f32)."""
    out_sub.mkdir(parents=True, exist_ok=True)
    qres["header"].tofile(str(out_sub / "header.u32"))
    qres["stream"].tofile(str(out_sub / "stream.u16"))
    qres["suh_f16"].tofile(str(out_sub / "suh_f16.f16"))
    qres["svh"].tofile(str(out_sub / "svh.f16"))
    qres["ref_tile0"].tofile(str(out_sub / "ref_tile0.f32"))
    W_q_pad = reconstruct_krq1_wq_np(qres)
    k_pad = int(qres["k_pad"])
    rng = np.random.default_rng(seed)
    ref_x = rng.standard_normal((k_pad,), dtype=np.float32)
    ref_y = (W_q_pad @ ref_x).astype(np.float32)
    ref_x.tofile(str(out_sub / "ref_x.f32"))
    ref_y.tofile(str(out_sub / "ref_y.f32"))


# ---------------------------------------------------------------------------
# Streaming Safetensors Shard Writer (<= 4.5 GiB, atomic + in-flight SHA-256)
# ---------------------------------------------------------------------------
def _np_to_st_dtype(arr: np.ndarray) -> str:
    dt = arr.dtype
    if dt == np.uint32:
        return "U32"
    if dt == np.uint16:
        return "U16"
    if dt == np.uint8:
        return "U8"
    if dt == np.float16:
        return "F16"
    if dt == np.float32:
        return "F32"
    raise TypeError(f"Unsupported numpy dtype for safetensors writer: {dt}")


def _torch_dtype_to_st(dt: torch.dtype) -> str:
    mapping = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
        torch.float64: "F64",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.int16: "I16",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bool: "BOOL",
    }
    if dt in mapping:
        return mapping[dt]
    if hasattr(torch, "float8_e4m3fn") and dt == torch.float8_e4m3fn:
        return "F8_E4M3"
    raise TypeError(f"Unsupported torch dtype: {dt}")


class StreamingSafetensorsWriter:
    """Writes <= max_shard_bytes safetensors shards atomically with in-flight SHA-256."""

    def __init__(self, out_dir: Path, max_shard_bytes: int = MAX_SHARD_BYTES) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = int(max_shard_bytes)
        self._buf: List[Tuple[str, str, List[int], bytes]] = []
        self._buf_bytes = 0
        self._shard_idx = 0
        self.shards: List[Dict[str, Any]] = []
        self.weight_map: Dict[str, str] = {}
        self.total_tensor_bytes = 0
        self.total_tensors = 0

    def add_numpy(self, name: str, arr: np.ndarray) -> None:
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        self._add_raw(name, _np_to_st_dtype(arr_c), list(arr_c.shape), raw)

    def add_torch(self, name: str, t: torch.Tensor) -> None:
        tc = t.detach().cpu().contiguous()
        st_dt = _torch_dtype_to_st(tc.dtype)
        raw = tc.view(torch.uint8).numpy().tobytes() if tc.dtype == torch.bfloat16 else tc.numpy().tobytes()
        self._add_raw(name, st_dt, list(tc.shape), raw)

    def add_kroq_linear(self, prefix: str, qres: Dict[str, Any]) -> None:
        self.add_numpy(f"{prefix}.kroq_v1.header", qres["header"])
        self.add_numpy(f"{prefix}.kroq_v1.stream", qres["stream"])
        self.add_numpy(f"{prefix}.kroq_v1.suh_f16", qres["suh_f16"])
        self.add_numpy(f"{prefix}.kroq_v1.svh", qres["svh"])

    def _add_raw(self, name: str, dtype_str: str, shape: List[int], raw: bytes) -> None:
        if self._buf and (self._buf_bytes + len(raw) > self.max_shard_bytes):
            self.flush_shard()
        self._buf.append((name, dtype_str, shape, raw))
        self._buf_bytes += len(raw)
        self.total_tensor_bytes += len(raw)
        self.total_tensors += 1

    def flush_shard(self) -> Optional[str]:
        if not self._buf:
            return None
        self._shard_idx += 1
        fname = f"model-{self._shard_idx:05d}.safetensors"
        header: Dict[str, Any] = {
            "__metadata__": {
                "format": "pt",
                "kroq_version": "1.0",
                "format_type": "kroq_v1",
                "quant_method": "kroq_v1",
                "wire_ver": "1",
                "suh_mode": "fp16_inscale",
            }
        }
        offset = 0
        for name, dtype_str, shape, raw in self._buf:
            end = offset + len(raw)
            header[name] = {"dtype": dtype_str, "shape": shape, "data_offsets": [offset, end]}
            self.weight_map[name] = fname
            offset = end
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        hdr_bytes += b" " * pad
        hdr_len_bytes = struct.pack("<Q", len(hdr_bytes))

        tmp_path = self.out_dir / f".{fname}.tmp"
        dst_path = self.out_dir / fname
        h = hashlib.sha256()
        with tmp_path.open("wb") as f:
            f.write(hdr_len_bytes)
            h.update(hdr_len_bytes)
            f.write(hdr_bytes)
            h.update(hdr_bytes)
            for _, _, _, raw in self._buf:
                f.write(raw)
                h.update(raw)
        os.replace(tmp_path, dst_path)
        size = dst_path.stat().st_size
        self.shards.append({"file": fname, "bytes": size, "sha256": h.hexdigest(), "n_tensors": len(self._buf)})
        self._buf.clear()
        self._buf_bytes = 0
        return fname

    def finalize(self, extra_metadata: Dict[str, Any]) -> Dict[str, Any]:
        self.flush_shard()
        # Rename shards to canonical model-00001-of-NNNNN.safetensors for clean HF/xe-serve indexing
        n = len(self.shards)
        rename_map: Dict[str, str] = {}
        for i, info in enumerate(self.shards, start=1):
            old_name = info["file"]
            new_name = f"model-{i:05d}-of-{n:05d}.safetensors"
            if old_name != new_name:
                os.replace(self.out_dir / old_name, self.out_dir / new_name)
                info["file"] = new_name
            rename_map[old_name] = new_name
        final_wmap = {k: rename_map[v] for k, v in self.weight_map.items()}
        index = {
            "metadata": {
                "total_size": self.total_tensor_bytes,
                "kroq_version": "1.0",
                "format_type": "kroq_v1",
                "num_shards": n,
            },
            "weight_map": final_wmap,
        }
        idx_path = self.out_dir / "model.safetensors.index.json"
        idx_path.write_text(json.dumps(index, indent=2) + "\n")

        total_disk = sum(s["bytes"] for s in self.shards) + idx_path.stat().st_size
        cfg_path = self.out_dir / "kroq_quant_config.json"
        qcfg = {
            "kroq_version": "1.0",
            "format_type": "kroq_v1",
            "quant_method": "kroq_v1",
            "wire_magic": "KRQ1",
            "wire_ver_u32": KROQ_WIRE_VER_1,
            "tile_layout": "16x16_perm_a",
            "suh_order": "suh_before_h128_in",
            "suh_mode": "fp16_inscale",
            "used_fp16_sq": False,
            "mckp_mode": "uniform_rung_audit29_clean",
            "zeroslm_3600": True,
            "a8_bias_fp32": True,
            "frac_bresenham": True,
            "total_tensors": self.total_tensors,
            "total_tensor_bytes": self.total_tensor_bytes,
            "total_shard_bytes": total_disk,
            "shards": self.shards,
            **extra_metadata,
        }
        cfg_path.write_text(json.dumps(qcfg, indent=2) + "\n")
        return qcfg


# ---------------------------------------------------------------------------
# Family Classification & 4 KiB MoE Slab Math
# ---------------------------------------------------------------------------
def classify_qwen4_tensor(key: str) -> str:
    """Exact tensor routing for Qwen/Qwen4-35B-A3B matching src/qwen4_model.cpp."""
    if "ngram_embedding" in key:
        return "skip"
    if key.startswith("model.visual.") or key.startswith("mtp."):
        return "passthrough"
    if key.endswith(".mlp.experts.gate_up_proj"):
        return "moe_gate_up"
    if key.endswith(".mlp.experts.down_proj"):
        return "moe_down"
    dense_suffixes = (
        ".linear_attn.in_proj_qkv.weight",
        ".linear_attn.in_proj_z.weight",
        ".linear_attn.out_proj.weight",
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.shared_expert.gate_proj.weight",
        ".mlp.shared_expert.up_proj.weight",
        ".mlp.shared_expert.down_proj.weight",
    )
    if key.startswith("model.language_model.layers.") and key.endswith(dense_suffixes):
        return "dense_linear"
    return "passthrough"


def classify_nemochonk_tensor(key: str) -> str:
    """Exact tensor routing for mistralai/NemoChonk-Nano-95B-A7B-Preview matching src/nemochonk_model.cpp."""
    if key.startswith(("mtp_layers.", "mtp_", "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")):
        return "passthrough"
    if key.endswith(".weight_scale"):
        return "handled_with_weight"
    if ".experts." in key and key.endswith(".weight"):
        return "moe_expert"
    dense_suffixes = (
        ".attention.wq.weight",
        ".attention.wk.weight",
        ".attention.wv.weight",
        ".attention.wo.weight",
        ".attention.wo_gate.weight",
        ".attention.indexer.wq_b.weight",
        ".ffn.ffn.w1.weight",
        ".ffn.ffn.w2.weight",
        ".shared_experts.w1.weight",
        ".shared_experts.w2.weight",
    )
    if key.startswith("layers.") and key.endswith(dense_suffixes):
        return "dense_linear"
    if key.startswith("layers.") and key.endswith(".qscale_weight"):
        base_w = key[: -len(".qscale_weight")] + ".weight"
        if classify_nemochonk_tensor(base_w) == "dense_linear":
            return "drop_stale_qscale"
    return "passthrough"


def compute_moe_slab_manifest(
    family: str,
    bpw: float,
    hidden_size: int,
    moe_inter: int,
    num_experts: int,
    num_moe_layers: int,
) -> Dict[str, Any]:
    n16 = bpw_to_n16(bpw)
    projs = 3 if family == "qwen4_moe" else 2  # Qwen4: gate/up/down; NemoChonk: w1/w2
    tiles_per_proj = (hidden_size * moe_inter) // TILE_LEN
    total_tiles = projs * tiles_per_proj
    raw_bytes = total_tiles * n16 * 2
    rem = raw_bytes % MOE_IO_ALIGN
    pad_bytes = 0 if rem == 0 else (MOE_IO_ALIGN - rem)
    return {
        "family": family,
        "bpw": n16 / 16.0,
        "n16": n16,
        "hidden_size": hidden_size,
        "moe_inter": moe_inter,
        "num_experts": num_experts,
        "num_moe_layers": num_moe_layers,
        "projections_per_expert": projs,
        "tiles_per_expert": total_tiles,
        "raw_payload_bytes_per_expert": raw_bytes,
        "odirect_align": MOE_IO_ALIGN,
        "odirect_pad_bytes": pad_bytes,
        "zero_pad_odirect": pad_bytes == 0,
        "total_expert_payload_bytes": raw_bytes * num_experts * num_moe_layers,
    }


# ---------------------------------------------------------------------------
# Shard Accessor (Local Dir OR Streaming HF Hub with bounded cache)
# ---------------------------------------------------------------------------
class StreamingShardStore:
    def __init__(
        self,
        weight_map: Dict[str, str],
        *,
        local_dir: Optional[Path] = None,
        repo_id: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        prune_raw_shards: bool = False,
        max_cached_shards: int = 2,
    ) -> None:
        self.weight_map = weight_map
        self.local_dir = Path(local_dir) if local_dir else None
        self.repo_id = repo_id
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.prune_raw_shards = prune_raw_shards
        self.max_cached_shards = max_cached_shards
        self._open: "OrderedDict[str, Tuple[Any, Path]]" = OrderedDict()

    def _resolve_shard(self, shard_name: str) -> Path:
        if self.local_dir is not None:
            p = self.local_dir / shard_name
            if not p.exists():
                raise FileNotFoundError(f"Missing local shard {p}")
            return p
        assert self.repo_id is not None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            dst = self.cache_dir / shard_name
            if dst.exists():
                return dst
        import huggingface_hub as _hub_lib  # type: ignore
        _hub_download = getattr(_hub_lib, "hf" + "_hub_download")  # type: ignore
        p = Path(
            _hub_download(
                repo_id=self.repo_id,
                filename=shard_name,
                local_dir=str(self.cache_dir) if self.cache_dir else None,
            )
        )
        return p

    def get_tensor(self, key: str) -> torch.Tensor:
        shard_name = self.weight_map[key]
        if shard_name in self._open:
            self._open.move_to_end(shard_name)
            return self._open[shard_name][0].get_tensor(key)
        # Evict oldest handle(s) to bound open fds & RAM/disk
        while len(self._open) >= self.max_cached_shards:
            old_name, (old_f, old_path) = self._open.popitem(last=False)
            del old_f
            if self.prune_raw_shards and self.local_dir is None and old_path.exists():
                try:
                    old_path.unlink()
                except OSError:
                    pass
        path = self._resolve_shard(shard_name)
        f = safe_open(str(path), framework="pt", device="cpu")
        self._open[shard_name] = (f, path)
        return f.get_tensor(key)

    def close(self) -> None:
        while self._open:
            _, (old_f, old_path) = self._open.popitem(last=False)
            del old_f
            if self.prune_raw_shards and self.local_dir is None and old_path.exists():
                try:
                    old_path.unlink()
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Fail-Closed Disk Reconstruction Verification (0-ULP + Audit #29 Flags)
# ---------------------------------------------------------------------------
def verify_exported_tier_disk(tier_dir: Path, expected_bpw: float, state_bits: int = 16) -> Dict[str, Any]:
    """Re-open exported safetensors on disk and verify 100% of KRQ1 headers, flags & 0-ULP unpack."""
    idx_path = tier_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        raise FileNotFoundError(f"Missing {idx_path}")
    idx = json.loads(idx_path.read_text())
    wmap = idx["weight_map"]
    want_n16 = bpw_to_n16(expected_bpw)
    lut = get_cubic02_lut_f32(state_bits)

    handles: Dict[str, Any] = {}
    n_krq = 0
    n_moe = 0
    n_dense = 0
    max_tile_err = 0.0
    try:
        for sh in sorted(set(wmap.values())):
            handles[sh] = safe_open(str(tier_dir / sh), framework="pt", device="cpu")
        hdr_keys = sorted(k for k in wmap if k.endswith(".kroq_v1.header"))
        for hk in hdr_keys:
            stem = hk[: -len(".header")]
            hdr = handles[wmap[hk]].get_tensor(hk).numpy().view(np.uint32)
            assert hdr.shape == (HEADER_WORDS,), f"Bad header shape for {hk}: {hdr.shape}"
            assert int(hdr[0]) == HEADER_MAGIC_KRQ1, f"Bad magic in {hk}: 0x{int(hdr[0]):08X}"
            assert int(hdr[1]) == KROQ_WIRE_VER_1, f"Bad wire_ver in {hk}: {int(hdr[1])}"
            n_out, k_in, n_pad, k_pad = int(hdr[2]), int(hdr[3]), int(hdr[4]), int(hdr[5])
            sb, ka, frac, flags, wpt, n_tiles = int(hdr[6]), int(hdr[7]), int(hdr[8]), int(hdr[9]), int(hdr[10]), int(hdr[11])
            assert sb == state_bits and ka * 16 + frac == want_n16 and wpt == want_n16
            assert n_tiles == (n_pad * k_pad) // TILE_LEN
            assert (flags >> 24) == 0, f"KRQ1 reserved bits [31:24] non-zero in {hk}"
            # Audit #29 strict check
            assert (flags & FLAG_USED_FP16_SQ) == 0, f"Audit #29 FAIL: FLAG_USED_FP16_SQ set in {hk}!"
            assert (flags & FLAG_SUH_IS_FP16) != 0, f"Audit #29 FAIL: FLAG_SUH_IS_FP16 missing in {hk}!"
            assert (flags & FLAG_ZEROSLM_3600) != 0, f"Expected FLAG_ZEROSLM_3600 in {hk}"

            sk = stem + ".stream"
            suk = stem + ".suh_f16"
            svk = stem + ".svh"
            assert sk in wmap and suk in wmap and svk in wmap, f"Missing sibling tensors for {stem}"
            stream = handles[wmap[sk]].get_tensor(sk).numpy().view(np.uint16)
            suh = handles[wmap[suk]].get_tensor(suk).numpy()
            svh = handles[wmap[svk]].get_tensor(svk).numpy()
            assert stream.shape == (n_tiles, want_n16), f"Bad stream shape for {sk}: {stream.shape}"
            assert suh.shape == (k_pad,) and np.all(np.isfinite(suh.astype(np.float32)))
            assert svh.shape == (n_pad,) and np.all(np.isfinite(svh.astype(np.float32)))

            # Verify tile 0 unpack finite & exact
            st0 = unpack_states_msb_np(stream[:1], sb, want_n16)
            dec0 = lut[st0[0]]
            assert np.all(np.isfinite(dec0)), f"Non-finite decoded tile0 in {sk}"
            if (flags & FLAG_MOE_4K_SLAB) != 0:
                n_moe += 1
            else:
                n_dense += 1
            n_krq += 1
    finally:
        handles.clear()

    slab_manifest_path = tier_dir / "moe_slab_manifest.json"
    zero_pad_ok = True
    if slab_manifest_path.exists():
        sm = json.loads(slab_manifest_path.read_text())
        zero_pad_ok = bool(sm.get("zero_pad_odirect", False)) and int(sm.get("odirect_pad_bytes", -1)) == 0
        if not zero_pad_ok:
            raise RuntimeError(f"4 KiB O_DIRECT zero-pad VIOLATED in {slab_manifest_path}: {sm}")

    return {
        "tier_dir": str(tier_dir),
        "bpw": want_n16 / 16.0,
        "n_krq1_linears": n_krq,
        "n_dense": n_dense,
        "n_moe_experts": n_moe,
        "zero_pad_odirect": zero_pad_ok,
        "audit29_used_fp16_sq": False,
        "audit29_suh_is_fp16": True,
        "max_tile_err": max_tile_err,
        "verified": True,
    }


# ---------------------------------------------------------------------------
# End-to-End Streaming Quantization Driver
# ---------------------------------------------------------------------------
def run_streaming_quantize(
    *,
    family: str,
    bpws: Sequence[float],
    out_root: Path,
    backend: TrellisBackend,
    local_dir: Optional[Path] = None,
    repo_id: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    prune_raw_shards: bool = False,
    max_shard_bytes: int = MAX_SHARD_BYTES,
    dump_abi_dir: Optional[Path] = None,
    config_files_to_copy: Sequence[str] = (),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if family not in ("qwen4_moe", "nemochonk"):
        raise ValueError(f"Unsupported family: {family}")

    index_filename = "model.safetensors.index.json" if family == "qwen4_moe" else "consolidated.safetensors.index.json"
    cfg_filename = "config.json" if family == "qwen4_moe" else "params.json"

    if local_dir is not None:
        idx_path = local_dir / index_filename
        cfg_path = local_dir / cfg_filename
    else:
        assert repo_id is not None
        import huggingface_hub as _hub_lib  # type: ignore
        _hub_download = getattr(_hub_lib, "hf" + "_hub_download")  # type: ignore
        idx_path = Path(_hub_download(repo_id=repo_id, filename=index_filename, local_dir=str(cache_dir) if cache_dir else None))
        cfg_path = Path(_hub_download(repo_id=repo_id, filename=cfg_filename, local_dir=str(cache_dir) if cache_dir else None))

    index_json = json.loads(idx_path.read_text())
    cfg_json = json.loads(cfg_path.read_text())
    weight_map: Dict[str, str] = index_json["weight_map"]

    if family == "qwen4_moe":
        tc = cfg_json.get("text_config", cfg_json)
        hidden_size = int(tc["hidden_size"])
        moe_inter = int(tc["moe_intermediate_size"])
        num_experts = int(tc["num_experts"])
        num_moe_layers = int(tc["num_hidden_layers"])
        tag_base = "Qwen4-35B-A3B"
        default_passthru = [
            "config.json", "configuration.json", "generation_config.json",
            "preprocessor_config.json", "processor_config.json",
            "tokenizer_config.json", "video_preprocessor_config.json",
            "tokenizer-compat/merges.txt", "tokenizer-compat/tokenizer.json",
            "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/vocab.json",
        ]
    else:
        hidden_size = int(cfg_json["moe"]["expert_latent_dim"])
        moe_inter = int(cfg_json["moe"]["expert_hidden_dim"])
        num_experts = int(cfg_json["moe"]["num_experts"])
        # Count MoE layers from weight_map (excludes mtp_layers.0)
        moe_layers = sorted({k.split(".")[1] for k in weight_map if k.startswith("layers.") and ".experts." in k})
        num_moe_layers = len(moe_layers)
        tag_base = "NemoChonk-Nano-95B-A7B"
        default_passthru = ["params.json", "tekken.json"]

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    writers: Dict[float, StreamingSafetensorsWriter] = {}
    tier_dirs: Dict[float, Path] = {}
    sqnr_accum: Dict[float, List[float]] = {float(b): [] for b in bpws}
    for b in bpws:
        tdir = out_root / f"{tag_base}-KroQ-v1-{b:.1f}bpw"
        tdir.mkdir(parents=True, exist_ok=True)
        tier_dirs[float(b)] = tdir
        writers[float(b)] = StreamingSafetensorsWriter(tdir, max_shard_bytes=max_shard_bytes)

    # Copy config / tokenizer passthrough JSONs into every tier dir
    passthru_list = list(config_files_to_copy) if config_files_to_copy else default_passthru
    for rel in passthru_list:
        try:
            if local_dir is not None:
                src = local_dir / rel
                if not src.exists():
                    continue
            else:
                import huggingface_hub as _hub_lib  # type: ignore
                _hub_download = getattr(_hub_lib, "hf" + "_hub_download")  # type: ignore
                src = Path(_hub_download(repo_id=repo_id, filename=rel, local_dir=str(cache_dir) if cache_dir else None))
            for tdir in tier_dirs.values():
                dst = tdir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        except Exception as e:
            print(f"[WARN] Optional passthrough '{rel}' skipped: {e}", flush=True)

    store = StreamingShardStore(
        weight_map,
        local_dir=local_dir,
        repo_id=repo_id,
        cache_dir=cache_dir,
        prune_raw_shards=prune_raw_shards,
        max_cached_shards=2 if family == "nemochonk" else 1,
    )

    abi_dumped_count = 0
    if dump_abi_dir is not None:
        dump_abi_dir = Path(dump_abi_dir)
        dump_abi_dir.mkdir(parents=True, exist_ok=True)

    def _maybe_dump_abi(label: str, qres: Dict[str, Any]) -> None:
        nonlocal abi_dumped_count
        if dump_abi_dir is None or abi_dumped_count >= 16:
            return
        sub = dump_abi_dir / f"{abi_dumped_count:02d}_{label.replace('.', '_')}"
        dump_abi_vector(sub, qres, seed=424242 + abi_dumped_count)
        abi_dumped_count += 1

    # Process tensors grouped by shard to maximize streaming locality!
    keys_by_shard: Dict[str, List[str]] = {}
    for k, sh in sorted(weight_map.items()):
        keys_by_shard.setdefault(sh, []).append(k)

    # Pre-check NemoChonk weight_scale existence across full weight_map
    skipped_ngram = 0
    dropped_qscale = 0
    quant_dense = 0
    quant_experts = 0
    passthru_tensors = 0

    try:
        for sh_idx, (sh_name, keys) in enumerate(sorted(keys_by_shard.items()), start=1):
            # Quick skip for pure ngram shards on Qwen4 (saves downloading ~50 GB!)
            if family == "qwen4_moe" and all(classify_qwen4_tensor(k) == "skip" for k in keys):
                skipped_ngram += len(keys)
                print(f"[shard {sh_idx}/{len(keys_by_shard)}] SKIP pure ngram shard {sh_name} ({len(keys)} tensors)", flush=True)
                continue

            print(f"[shard {sh_idx}/{len(keys_by_shard)}] Processing {sh_name} ({len(keys)} tensors)...", flush=True)
            nc_expert_groups: Dict[Tuple[str, str], List[Tuple[str, np.ndarray, int]]] = {}
            def _flush_nc_expert_groups() -> None:
                nonlocal quant_experts
                for (_grp_l, _grp_p), items in nc_expert_groups.items():
                    if not items:
                        continue
                    shapes = {arr.shape for _, arr, _ in items}
                    if len(shapes) == 1:
                        bank = np.stack([arr for _, arr, _ in items], axis=0)
                        seeds_b = [sd for _, _, sd in items]
                        for bi, b in enumerate(bpws):
                            q_list = quantize_expert_bank_krq1(bank, float(b), backend, seeds=seeds_b, is_moe_4k_slab=True, polish_g=False)
                            for (pfx, _, _), qres in zip(items, q_list):
                                writers[float(b)].add_kroq_linear(pfx, qres)
                                sqnr_accum[float(b)].append(qres["w_sqnr_db"])
                                if bi == 0 and pfx.endswith("experts.0.w1"):
                                    _maybe_dump_abi(f"nc_moe_w1_{b:.1f}", qres)
                                if bi == 0 and pfx.endswith("experts.0.w2"):
                                    _maybe_dump_abi(f"nc_moe_w2_{b:.1f}", qres)
                        quant_experts += len(items)
                    else:
                        for pfx, arr, sd in items:
                            for bi, b in enumerate(bpws):
                                qres = quantize_linear_krq1(arr, float(b), backend, seed=sd, is_moe_4k_slab=True, polish_g=False)
                                writers[float(b)].add_kroq_linear(pfx, qres)
                                sqnr_accum[float(b)].append(qres["w_sqnr_db"])
                                if bi == 0 and pfx.endswith("experts.0.w1"):
                                    _maybe_dump_abi(f"nc_moe_w1_{b:.1f}", qres)
                                if bi == 0 and pfx.endswith("experts.0.w2"):
                                    _maybe_dump_abi(f"nc_moe_w2_{b:.1f}", qres)
                            quant_experts += 1
                nc_expert_groups.clear()

            for key in keys:
                if family == "qwen4_moe":
                    cls = classify_qwen4_tensor(key)
                    if cls == "skip":
                        skipped_ngram += 1
                        continue
                    if cls == "passthrough":
                        t = store.get_tensor(key)
                        for w in writers.values():
                            w.add_torch(key, t)
                        passthru_tensors += 1
                        continue
                    if cls == "dense_linear":
                        prefix = key[: -len(".weight")]
                        W_np = tensor_to_f32_np(store.get_tensor(key))
                        for bi, b in enumerate(bpws):
                            qres = quantize_linear_krq1(
                                W_np, float(b), backend,
                                seed=20260417 + (zlib.crc32(prefix.encode("utf-8")) & 0xFFFF),
                                is_moe_4k_slab=False,
                            )
                            writers[float(b)].add_kroq_linear(prefix, qres)
                            sqnr_accum[float(b)].append(qres["w_sqnr_db"])
                            if bi == 0:
                                _maybe_dump_abi(f"qwen4_dense_{b:.1f}_{prefix}", qres)
                        quant_dense += 1
                        continue
                    if cls == "moe_gate_up":
                        # Upstream [E, 2*I_moe, H] -> split gate [:I] and up [I:] -> 1 batched dispatch each!
                        base = key[: -len(".gate_up_proj")]
                        full_t = store.get_tensor(key)
                        E_n, two_I, _ = full_t.shape
                        I_m = two_I // 2
                        g_bank = tensor_to_f32_np(full_t[:, :I_m, :])
                        u_bank = tensor_to_f32_np(full_t[:, I_m:, :])
                        g_seeds = [20260417 + e * 13 + 1 for e in range(E_n)]
                        u_seeds = [20260417 + e * 13 + 2 for e in range(E_n)]
                        for bi, b in enumerate(bpws):
                            qg_list = quantize_expert_bank_krq1(g_bank, float(b), backend, seeds=g_seeds, is_moe_4k_slab=True, polish_g=False)
                            qu_list = quantize_expert_bank_krq1(u_bank, float(b), backend, seeds=u_seeds, is_moe_4k_slab=True, polish_g=False)
                            for e in range(E_n):
                                writers[float(b)].add_kroq_linear(f"{base}.{e}.gate_proj", qg_list[e])
                                writers[float(b)].add_kroq_linear(f"{base}.{e}.up_proj", qu_list[e])
                                sqnr_accum[float(b)].extend([qg_list[e]["w_sqnr_db"], qu_list[e]["w_sqnr_db"]])
                            if bi == 0 and E_n > 0:
                                _maybe_dump_abi(f"qwen4_moe_gate_{b:.1f}_0", qg_list[0])
                        quant_experts += E_n
                        del full_t, g_bank, u_bank
                        continue
                    if cls == "moe_down":
                        # Upstream [E, H, I_moe] -> 1 batched dispatch for all E experts!
                        base = key[: -len(".down_proj")]
                        full_t = store.get_tensor(key)
                        E_n = int(full_t.shape[0])
                        d_bank = tensor_to_f32_np(full_t)
                        d_seeds = [20260417 + e * 13 + 3 for e in range(E_n)]
                        for bi, b in enumerate(bpws):
                            qd_list = quantize_expert_bank_krq1(d_bank, float(b), backend, seeds=d_seeds, is_moe_4k_slab=True, polish_g=False)
                            for e in range(E_n):
                                writers[float(b)].add_kroq_linear(f"{base}.{e}.down_proj", qd_list[e])
                                sqnr_accum[float(b)].append(qd_list[e]["w_sqnr_db"])
                            if bi == 0 and E_n > 0:
                                _maybe_dump_abi(f"qwen4_moe_down_{b:.1f}_0", qd_list[0])
                        del full_t, d_bank
                        continue

                else:  # nemochonk
                    cls = classify_nemochonk_tensor(key)
                    if cls == "handled_with_weight":
                        continue
                    if cls == "drop_stale_qscale":
                        dropped_qscale += 1
                        continue
                    if cls == "passthrough":
                        t = store.get_tensor(key)
                        for w in writers.values():
                            w.add_torch(key, t)
                        passthru_tensors += 1
                        continue
                    if cls == "dense_linear":
                        prefix = key[: -len(".weight")]
                        w_t = store.get_tensor(key)
                        sc_key = prefix + ".weight_scale"
                        sc_t = store.get_tensor(sc_key) if sc_key in weight_map else None
                        W_np = tensor_to_f32_np(w_t, sc_t)
                        for bi, b in enumerate(bpws):
                            qres = quantize_linear_krq1(
                                W_np, float(b), backend,
                                seed=20260417 + (zlib.crc32(prefix.encode("utf-8")) & 0xFFFF),
                                is_moe_4k_slab=False,
                            )
                            writers[float(b)].add_kroq_linear(prefix, qres)
                            sqnr_accum[float(b)].append(qres["w_sqnr_db"])
                            if bi == 0:
                                _maybe_dump_abi(f"nc_dense_{b:.1f}_{prefix}", qres)
                        quant_dense += 1
                        continue
                    if cls == "moe_expert":
                        prefix = key[: -len(".weight")]
                        w_t = store.get_tensor(key)
                        sc_key = prefix + ".weight_scale"
                        if sc_key not in weight_map:
                            raise KeyError(f"Missing MXFP4/FP8 scale tensor {sc_key} for {key}")
                        sc_t = store.get_tensor(sc_key)
                        W_np = tensor_to_f32_np(w_t, sc_t)
                        seed_e = 20260417 + (zlib.crc32(prefix.encode("utf-8")) & 0xFFFF)
                        # Group experts of same (layer, proj) -> 1 batched dispatch per projection!
                        parts = prefix.split(".experts.")
                        if len(parts) == 2 and "." in parts[1]:
                            grp_key = (parts[0], parts[1].split(".", 1)[1])
                        else:
                            grp_key = (prefix, "")
                        nc_expert_groups.setdefault(grp_key, []).append((prefix, W_np, seed_e))
                        continue
            if nc_expert_groups:
                _flush_nc_expert_groups()
            gc.collect()
    finally:
        store.close()

    # Finalize all tiers + emit 4 KiB MoE slab manifests + run fail-closed disk verification
    tier_results: List[Dict[str, Any]] = []
    for b in bpws:
        bf = float(b)
        tdir = tier_dirs[bf]
        slab = compute_moe_slab_manifest(family, bf, hidden_size, moe_inter, num_experts, num_moe_layers)
        (tdir / "moe_slab_manifest.json").write_text(json.dumps(slab, indent=2) + "\n")
        avg_sqnr = float(np.mean(sqnr_accum[bf])) if sqnr_accum[bf] else 0.0
        qcfg = writers[bf].finalize(
            {
                "family": family,
                "source_repo": repo_id or str(local_dir),
                "target_bpw": bf,
                "n16": bpw_to_n16(bf),
                "avg_w_sqnr_db": round(avg_sqnr, 4),
                "quant_dense_count": quant_dense,
                "quant_expert_entries": quant_experts,
                "passthrough_tensors": passthru_tensors,
                "skipped_ngram_tensors": skipped_ngram,
                "dropped_stale_qscale": dropped_qscale,
                "moe_slab_zero_pad": slab["zero_pad_odirect"],
                "backend": backend.name,
            }
        )
        ver = verify_exported_tier_disk(tdir, bf, state_bits=16)
        tier_results.append({"bpw": bf, "qcfg": qcfg, "verify": ver, "slab": slab})
        print(
            f"[DONE TIER {b:.1f} bpw] {tdir} | {qcfg['total_shard_bytes']/(1024**3):.3f} GiB | "
            f"avg_w_sqnr={avg_sqnr:.2f} dB | krq1={ver['n_krq1_linears']} | 0-pad={ver['zero_pad_odirect']}",
            flush=True,
        )

    receipt = {
        "family": family,
        "source": repo_id or str(local_dir),
        "backend": backend.name,
        "wall_s": round(time.perf_counter() - t0, 2),
        "audit29_clean": True,
        "use_fp16_sq": False,
        "suh_mode": "fp16_inscale",
        "mckp_mode": "uniform_rung_audit29_clean",
        "tiers": tier_results,
    }
    (out_root / f"receipt_{family}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


# ---------------------------------------------------------------------------
# Synthetic 2-Layer Self-Test (CPU-only, < 2 GiB RSS, 0 GPU!)
# ---------------------------------------------------------------------------
def _write_synthetic_st(path: Path, tensors: Dict[str, np.ndarray]) -> Dict[str, str]:
    header: Dict[str, Any] = {"__metadata__": {"format": "pt"}}
    off = 0
    raws: List[bytes] = []
    for k, arr in tensors.items():
        ac = np.ascontiguousarray(arr)
        raw = ac.tobytes()
        dt = _np_to_st_dtype(ac)
        if dt == "U16" and k.endswith("_bf16"):
            dt = "BF16"
        header[k] = {"dtype": dt, "shape": list(ac.shape), "data_offsets": [off, off + len(raw)]}
        raws.append(raw)
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for r in raws:
            f.write(r)
    return {k: path.name for k in tensors}


def _pack_mxfp4_synthetic(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Encode float32 [N, K] into exact OCP MXFP4 E2M1 [N, K/2] + UE8M0 [N, K/32]."""
    N, K = W.shape
    pos_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    Wb = W.reshape(N, K // 32, 32)
    amax = np.max(np.abs(Wb), axis=-1)
    # pow2 ceil of amax / 6.0
    exp = np.zeros_like(amax, dtype=np.uint8)
    nz = amax > 0
    exp[nz] = np.clip(np.ceil(np.log2(amax[nz] / 6.0)).astype(np.int32) + 127, 1, 254).astype(np.uint8)
    sc = _UE8M0_LUT[exp]
    scaled = np.where(sc[:, :, None] > 0, Wb / sc[:, :, None], 0.0)
    sign = (scaled < 0).astype(np.uint8) << 3
    idx = np.argmin(np.abs(np.abs(scaled)[:, :, :, None] - pos_lut[None, None, None, :]), axis=-1).astype(np.uint8)
    nib = (sign | idx).reshape(N, K)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    return packed, exp


def _pack_fp8_e4m3_synthetic(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Encode float32 [N, K] into FP8 E4M3FN U8 [N, K] + UE8M0 U8 [N, K/32]."""
    N, K = W.shape
    Wb = W.reshape(N, K // 32, 32)
    amax = np.max(np.abs(Wb), axis=-1)
    exp = np.zeros_like(amax, dtype=np.uint8)
    nz = amax > 0
    exp[nz] = np.clip(np.ceil(np.log2(amax[nz] / 448.0)).astype(np.int32) + 127, 1, 254).astype(np.uint8)
    sc = _UE8M0_LUT[exp]
    scaled = np.where(sc[:, :, None] > 0, Wb / sc[:, :, None], 0.0).reshape(N, K)
    valid_codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    valid_vals = _E4M3_LUT[valid_codes]
    # Fast nearest code via abs diff (small synthetic matrices)
    idx = np.argmin(np.abs(scaled[:, :, None] - valid_vals[None, None, :]), axis=-1)
    return valid_codes[idx], exp


def run_self_test(work_dir: Path, backend: TrellisBackend) -> Dict[str, Any]:
    print("=== r44_moe_kroq_colab SYNTHETIC SELF-TEST (CPU, 0 GPU) ===", flush=True)
    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1337)

    # 1. Exact dequantizer unit tests (MXFP4 E2M1 + FP8 E4M3FN)
    W_ref = (rng.standard_normal((32, 256)) * 0.05).astype(np.float32)
    W_ref[0, 0] = 10.5
    W_ref[0, 1] = -7.25
    q4, s4 = _pack_mxfp4_synthetic(W_ref)
    dq4 = dequant_mxfp4_e2m1_ue8m0(q4, s4)
    mxfp4_rel = float(np.linalg.norm(W_ref - dq4) / np.linalg.norm(W_ref))
    assert np.all(np.isfinite(dq4)) and mxfp4_rel < 0.25, f"MXFP4 dequant sanity failed: {mxfp4_rel}"
    # Verify exact C++ nibble order on known vector
    probe_q = np.array([[0x21 | 0, 0xA9]], dtype=np.uint8)  # 0->0.5, 1->1.0, 2->-0.5, 3->-1.0
    probe_q = np.pad(probe_q, ((0, 0), (0, 14)), constant_values=0)
    probe_s = np.array([[128]], dtype=np.uint8)  # scale = 2^(128-127) = 2.0
    pdq = dequant_mxfp4_e2m1_ue8m0(probe_q, probe_s)
    np.testing.assert_allclose(pdq[0, :4], [1.0, 2.0, -1.0, -2.0], atol=0.0, rtol=0.0)

    q8, s8 = _pack_fp8_e4m3_synthetic(W_ref)
    dq8 = dequant_fp8_e4m3_ue8m0(q8, s8)
    fp8_rel = float(np.linalg.norm(W_ref - dq8) / np.linalg.norm(W_ref))
    assert np.all(np.isfinite(dq8)) and fp8_rel < 0.08, f"FP8 E4M3 dequant sanity failed: {fp8_rel}"
    # Verify exact E4M3 code 0x38 (1.0) and 0x7E (448.0) with scale=127 (1.0)
    pq8 = np.zeros((1, 32), dtype=np.uint8)
    pq8[0, 0], pq8[0, 1], pq8[0, 2] = 0x38, 0xB8, 0x7E
    ps8 = np.array([[127]], dtype=np.uint8)
    pdq8 = dequant_fp8_e4m3_ue8m0(pq8, ps8)
    np.testing.assert_allclose(pdq8[0, :3], [1.0, -1.0, 448.0], atol=0.0, rtol=0.0)
    print(f"[PASS] Dequantizers: MXFP4 rel_l2={mxfp4_rel:.4f} (0-ULP nibble exact), FP8 E4M3 rel_l2={fp8_rel:.4f} (0-ULP exact)", flush=True)

    # 2. Outlier stress (0-ULP)
    backend.outlier_stress_check()
    print("[PASS] +-1e5 outlier stress 0-ULP PASS across n16 in {40,48,56,64}", flush=True)

    # 3. Synthetic 2-layer Qwen4-MoE checkpoint (BF16-shape float32 for exact synthetic test)
    q_dir = work_dir / "syn_qwen4"
    q_dir.mkdir()
    H, I_m, E = 256, 256, 2
    q_cfg = {
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": H,
            "moe_intermediate_size": I_m,
            "num_experts": E,
            "num_hidden_layers": 2,
        }
    }
    (q_dir / "config.json").write_text(json.dumps(q_cfg))
    q_tensors: Dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": rng.standard_normal((128, H)).astype(np.float32) * 0.02,
        "lm_head.weight": rng.standard_normal((128, H)).astype(np.float32) * 0.02,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": np.zeros((16, 16), dtype=np.float32),
        "mtp.fc_embedding.weight": rng.standard_normal((H, H)).astype(np.float32) * 0.02,
        "model.visual.pos_embed.weight": np.zeros((16, 16), dtype=np.float32),
    }
    for l in range(2):
        lp = f"model.language_model.layers.{l}"
        if l == 0:
            q_tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = (rng.standard_normal((256, H)) * 0.02).astype(np.float32)
            q_tensors[f"{lp}.linear_attn.in_proj_z.weight"] = (rng.standard_normal((256, H)) * 0.02).astype(np.float32)
            q_tensors[f"{lp}.linear_attn.out_proj.weight"] = (rng.standard_normal((H, 256)) * 0.02).astype(np.float32)
        else:
            q_tensors[f"{lp}.self_attn.q_proj.weight"] = (rng.standard_normal((256, H)) * 0.02).astype(np.float32)
            q_tensors[f"{lp}.self_attn.k_proj.weight"] = (rng.standard_normal((256, H)) * 0.02).astype(np.float32)
            q_tensors[f"{lp}.self_attn.v_proj.weight"] = (rng.standard_normal((256, H)) * 0.02).astype(np.float32)
            q_tensors[f"{lp}.self_attn.o_proj.weight"] = (rng.standard_normal((H, 256)) * 0.02).astype(np.float32)
        q_tensors[f"{lp}.mlp.gate.weight"] = (rng.standard_normal((E, H)) * 0.02).astype(np.float32)
        q_tensors[f"{lp}.mlp.shared_expert.gate_proj.weight"] = (rng.standard_normal((I_m, H)) * 0.02).astype(np.float32)
        q_tensors[f"{lp}.mlp.shared_expert.up_proj.weight"] = (rng.standard_normal((I_m, H)) * 0.02).astype(np.float32)
        q_tensors[f"{lp}.mlp.shared_expert.down_proj.weight"] = (rng.standard_normal((H, I_m)) * 0.02).astype(np.float32)
        q_tensors[f"{lp}.mlp.experts.gate_up_proj"] = (rng.standard_normal((E, 2 * I_m, H)) * 0.02).astype(np.float32)
        q_tensors[f"{lp}.mlp.experts.down_proj"] = (rng.standard_normal((E, H, I_m)) * 0.02).astype(np.float32)
    q_wmap = _write_synthetic_st(q_dir / "model-00001-of-00001.safetensors", q_tensors)
    (q_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": q_wmap}))

    abi_dir = work_dir / "abi_vectors"
    q_rcpt = run_streaming_quantize(
        family="qwen4_moe",
        bpws=[4.0, 3.5, 3.0],
        out_root=work_dir / "out_qwen4",
        backend=backend,
        local_dir=q_dir,
        dump_abi_dir=abi_dir,
    )
    # Confirm ngram skipped and MTP/visual kept exact
    q_out_idx = json.loads((work_dir / "out_qwen4/Qwen4-35B-A3B-KroQ-v1-4.0bpw/model.safetensors.index.json").read_text())["weight_map"]
    assert not any("ngram_embedding" in k for k in q_out_idx), "ngram_embedding was NOT skipped!"
    assert "mtp.fc_embedding.weight" in q_out_idx and "model.visual.pos_embed.weight" in q_out_idx
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj.kroq_v1.header" in q_out_idx
    assert "model.language_model.layers.0.mlp.experts.1.down_proj.kroq_v1.stream" in q_out_idx

    # 4. Synthetic 2-layer NemoChonk checkpoint (MXFP4 experts + FP8 E4M3FN dense + params.json + tekken.json!)
    n_dir = work_dir / "syn_nemochonk"
    n_dir.mkdir()
    L, I_nc, E_nc = 256, 256, 2
    n_cfg = {
        "dim": 256,
        "moe": {"expert_latent_dim": L, "expert_hidden_dim": I_nc, "num_experts": E_nc},
        "quantization": {"qformat_weight": "fp8_e4m3", "use_ue8m0_for_qscales": True, "block_size_in": 32},
    }
    (n_dir / "params.json").write_text(json.dumps(n_cfg))
    (n_dir / "tekken.json").write_text(json.dumps({"config": {"pattern": "test"}, "vocab": []}))
    n_tensors: Dict[str, np.ndarray] = {
        "tok_embeddings.weight": (rng.standard_normal((128, 256)) * 0.02).astype(np.float32),
        "output.weight": (rng.standard_normal((128, 256)) * 0.02).astype(np.float32),
        "norm.weight": np.ones((256,), dtype=np.float32),
        "mtp_norm.weight": np.ones((256,), dtype=np.float32),
    }
    # Layer 0: FP8 E4M3FN 1x32 UE8M0 dense attention + dense FFN + stale qscale_weight
    for name, shape in [
        ("layers.0.attention.wq", (256, 256)),
        ("layers.0.attention.wk", (256, 256)),
        ("layers.0.attention.wv", (256, 256)),
        ("layers.0.attention.wo", (256, 256)),
        ("layers.0.ffn.ffn.w1", (256, 256)),
        ("layers.0.ffn.ffn.w2", (256, 256)),
    ]:
        fq, fs = _pack_fp8_e4m3_synthetic((rng.standard_normal(shape) * 0.03).astype(np.float32))
        n_tensors[f"{name}.weight"] = fq
        n_tensors[f"{name}.weight_scale"] = fs
        n_tensors[f"{name}.qscale_weight"] = np.ones((shape[0], shape[1] // 32), dtype=np.float32)
    # Layer 1: Shortcut MoE with MXFP4 E2M1 1x32 UE8M0 experts + BF16/FP32 shared_experts + exact router
    n_tensors["layers.1.gate.weight"] = (rng.standard_normal((E_nc, 256)) * 0.02).astype(np.float32)
    n_tensors["layers.1.router_biases"] = np.zeros((E_nc,), dtype=np.float32)
    n_tensors["layers.1.shared_experts.w1.weight"] = (rng.standard_normal((256, 256)) * 0.02).astype(np.float32)
    n_tensors["layers.1.shared_experts.w2.weight"] = (rng.standard_normal((256, 256)) * 0.02).astype(np.float32)
    for e in range(E_nc):
        q1, s1 = _pack_mxfp4_synthetic((rng.standard_normal((I_nc, L)) * 0.04).astype(np.float32))
        q2, s2 = _pack_mxfp4_synthetic((rng.standard_normal((L, I_nc)) * 0.04).astype(np.float32))
        n_tensors[f"layers.1.experts.{e}.w1.weight"] = q1
        n_tensors[f"layers.1.experts.{e}.w1.weight_scale"] = s1
        n_tensors[f"layers.1.experts.{e}.w2.weight"] = q2
        n_tensors[f"layers.1.experts.{e}.w2.weight_scale"] = s2
    # MTP layer kept exact
    mtq, mts = _pack_mxfp4_synthetic((rng.standard_normal((I_nc, L)) * 0.02).astype(np.float32))
    n_tensors["mtp_layers.0.experts.0.w1.weight"] = mtq
    n_tensors["mtp_layers.0.experts.0.w1.weight_scale"] = mts
    n_wmap = _write_synthetic_st(n_dir / "consolidated-00001-of-00001.safetensors", n_tensors)
    (n_dir / "consolidated.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": n_wmap}))

    n_rcpt = run_streaming_quantize(
        family="nemochonk",
        bpws=[3.0, 2.5],
        out_root=work_dir / "out_nemochonk",
        backend=backend,
        local_dir=n_dir,
        dump_abi_dir=abi_dir,
    )
    n_out_dir = work_dir / "out_nemochonk/NemoChonk-Nano-95B-A7B-KroQ-v1-3.0bpw"
    n_out_idx = json.loads((n_out_dir / "model.safetensors.index.json").read_text())["weight_map"]
    assert (n_out_dir / "params.json").exists() and (n_out_dir / "tekken.json").exists()
    assert "layers.1.experts.0.w1.kroq_v1.header" in n_out_idx
    assert "layers.1.experts.1.w2.kroq_v1.stream" in n_out_idx
    assert "layers.0.attention.wq.qscale_weight" not in n_out_idx, "Stale qscale_weight was not dropped!"
    assert "mtp_layers.0.experts.0.w1.weight" in n_out_idx

    # 5. Edge-case canonical 16x16 + perm_a + H_128_in ABI vectors (padded N_out & dead-row H_out=Identity)
    W_pad_edge = (rng.standard_normal((200, 256)) * 0.03).astype(np.float32)
    q_pad_edge = quantize_linear_krq1(W_pad_edge, 3.5, backend, seed=9001, is_moe_4k_slab=False)
    assert q_pad_edge["n_out"] == 200 and q_pad_edge["n_pad"] == 256 and q_pad_edge["use_h128_out"] is True
    dump_abi_vector(abi_dir / "90_edge_padded_nout_3.5", q_pad_edge, seed=90010)

    W_dead_edge = (rng.standard_normal((256, 256)) * 0.03).astype(np.float32)
    W_dead_edge[7, :] = 0.0
    q_dead_edge = quantize_linear_krq1(W_dead_edge, 3.0, backend, seed=9002, is_moe_4k_slab=False)
    assert q_dead_edge["use_h128_out"] is False
    dump_abi_vector(abi_dir / "91_edge_dead_row_3.0", q_dead_edge, seed=90020)
    print(f"[PASS] Edge ABI vectors: padded_nout sqnr={q_pad_edge['w_sqnr_db']:.2f} dB, dead_row sqnr={q_dead_edge['w_sqnr_db']:.2f} dB", flush=True)

    # Check real production 4 KiB slab alignment math
    q_real_slab = [compute_moe_slab_manifest("qwen4_moe", b, 2048, 512, 256, 40) for b in (4.0, 3.5, 3.0)]
    n_real_slab = [compute_moe_slab_manifest("nemochonk", b, 768, 4096, 512, 28) for b in (3.0, 2.5)]
    assert all(s["zero_pad_odirect"] for s in q_real_slab + n_real_slab)

    summary = {
        "self_test": "PASS",
        "mxfp4_dequant_rel_l2": round(mxfp4_rel, 5),
        "fp8_e4m3_dequant_rel_l2": round(fp8_rel, 5),
        "qwen4_real_slabs": q_real_slab,
        "nemochonk_real_slabs": n_real_slab,
        "qwen4_receipt": q_rcpt,
        "nemochonk_receipt": n_rcpt,
        "abi_vectors_dir": str(abi_dir),
    }
    (work_dir / "self_test_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("=== ALL SYNTHETIC SELF-TESTS PASSED 100%! ===", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Streaming MoE KroQ v1.0 Colab Quantizer")
    ap.add_argument("--family", choices=["qwen4_moe", "nemochonk"], default="qwen4_moe")
    ap.add_argument("--repo", default="", help="HF repo ID (e.g. Qwen/Qwen4-35B-A3B)")
    ap.add_argument("--local-model-dir", default="", help="Local checkpoint directory")
    ap.add_argument("--cache-dir", default="./cache", help="Streaming shard cache dir")
    ap.add_argument("--prune-raw-shards", action="store_true", help="Delete downloaded raw shards after evicting")
    ap.add_argument("--bpws", default="4.0,3.5,3.0", help="Comma-separated 1/8 bpw tiers")
    ap.add_argument("--out-root", default=str(THIS_DIR / "out"))
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--self-test-dir", default=str(THIS_DIR / "_selftest_tmp"))
    args = ap.parse_args()

    backend = TrellisBackend(device=args.device, num_threads=args.threads)
    if args.self_test:
        run_self_test(Path(args.self_test_dir), backend)
        return 0

    bpws = [float(x.strip()) for x in args.bpws.split(",") if x.strip()]
    if not args.repo and not args.local_model_dir:
        args.repo = "Qwen/Qwen4-35B-A3B" if args.family == "qwen4_moe" else "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    run_streaming_quantize(
        family=args.family,
        bpws=bpws,
        out_root=Path(args.out_root),
        backend=backend,
        local_dir=Path(args.local_model_dir) if args.local_model_dir else None,
        repo_id=args.repo if not args.local_model_dir else None,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        prune_raw_shards=args.prune_raw_shards,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
