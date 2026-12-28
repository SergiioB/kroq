# SPDX-License-Identifier: Apache-2.0
"""Bit-exact (0-ULP) Python/NumPy reference codec for KroQ v1.0."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np

from .format import (
    TILE_LEN,
    end_bit_at_n16,
    step_bits_n16,
    total_bits_n16,
    total_words_n16,
    validate_n16,
)

# Normative codebook constants (exact binary16 / uint32 bit patterns)
MUL1_MULT = 0x83DCD12D
BSUM_BIAS_BITS = 0x6400
C_H_BITS = 0x1EEE
D_H_BITS = 0xC931
CUBIC_C0_BITS = 0x3B95
CUBIC_C1_BITS = 0x24D9
C0_3600_BITS = 0x1F6C
C1_3600_BITS = 0x08BF
BIAS_3600_BITS = 0x3600
SCALE_3600_F32 = np.float32(0.031926673228)
FP32_MAGIC_BIAS = np.float32(12582912.0)  # 0x4B400000
FP32_MAGIC_BIAS_U32 = 0x4B400000
INV_SQRT16 = np.float32(0.25)
INV_SQRT128 = np.float32(0.08838834764831845)

LUT_CUBIC02 = 0
LUT_3INST = 1


# =========================================================================
# Exact Pure-Integer IEEE-754 Binary16 RNE Arithmetic (0-ULP parity w/ C11)
# =========================================================================
def _pack_fp16_rne(sign: int, mag: int, exp2: int) -> int:
    if mag == 0:
        return sign
    msb = mag.bit_length() - 1
    unb_exp = exp2 + msb
    if unb_exp > 15:
        return sign | 0x7C00
    if unb_exp < -25:
        return sign
    target_lsb_exp = (unb_exp - 10) if unb_exp >= -14 else -24
    sh = target_lsb_exp - exp2
    if sh <= 0:
        q = mag << (-sh)
    else:
        mask = (1 << sh) - 1
        half = 1 << (sh - 1)
        rem = mag & mask
        q = mag >> sh
        if rem > half or (rem == half and (q & 1) != 0):
            q += 1
    if unb_exp < -14:
        return sign | q
    if q >= 0x0800:
        q >>= 1
        unb_exp += 1
        if unb_exp > 15:
            return sign | 0x7C00
    return sign | ((unb_exp + 15) << 10) | (q & 0x03FF)


def fp16_mul_rne(a: int, b: int) -> int:
    sa, ea, fa = a & 0x8000, (a >> 10) & 0x1F, a & 0x03FF
    sb, eb, fb = b & 0x8000, (b >> 10) & 0x1F, b & 0x03FF
    sign = sa ^ sb
    a_nan, b_nan = (ea == 31 and fa != 0), (eb == 31 and fb != 0)
    a_inf, b_inf = (ea == 31 and fa == 0), (eb == 31 and fb == 0)
    a_zero, b_zero = (ea == 0 and fa == 0), (eb == 0 and fb == 0)
    if a_nan or b_nan or (a_inf and b_zero) or (b_inf and a_zero):
        return 0x7E00
    if a_inf or b_inf:
        return sign | 0x7C00
    if a_zero or b_zero:
        return sign
    ma = fa if ea == 0 else (fa | 0x0400)
    mb = fb if eb == 0 else (fb | 0x0400)
    exp_a = -24 if ea == 0 else (ea - 25)
    exp_b = -24 if eb == 0 else (eb - 25)
    return _pack_fp16_rne(sign, ma * mb, exp_a + exp_b)


def fp16_fma_rne(a: int, b: int, c: int) -> int:
    sa, ea, fa = a & 0x8000, (a >> 10) & 0x1F, a & 0x03FF
    sb, eb, fb = b & 0x8000, (b >> 10) & 0x1F, b & 0x03FF
    sc, ec, fc = c & 0x8000, (c >> 10) & 0x1F, c & 0x03FF
    sp = sa ^ sb
    a_nan, b_nan, c_nan = (ea == 31 and fa != 0), (eb == 31 and fb != 0), (ec == 31 and fc != 0)
    a_inf, b_inf, c_inf = (ea == 31 and fa == 0), (eb == 31 and fb == 0), (ec == 31 and fc == 0)
    a_zero, b_zero, c_zero = (ea == 0 and fa == 0), (eb == 0 and fb == 0), (ec == 0 and fc == 0)
    if a_nan or b_nan or c_nan or (a_inf and b_zero) or (b_inf and a_zero):
        return 0x7E00
    if a_inf or b_inf:
        if c_inf and sc != sp:
            return 0x7E00
        return sp | 0x7C00
    if c_inf:
        return sc | 0x7C00
    p_zero = a_zero or b_zero
    if p_zero and c_zero:
        return sp if sp == sc else 0x0000
    if p_zero:
        return c
    ma = fa if ea == 0 else (fa | 0x0400)
    mb = fb if eb == 0 else (fb | 0x0400)
    pm = ma * mb
    pe = (-24 if ea == 0 else (ea - 25)) + (-24 if eb == 0 else (eb - 25))
    if c_zero:
        return _pack_fp16_rne(sp, pm, pe)
    cm = fc if ec == 0 else (fc | 0x0400)
    ce = -24 if ec == 0 else (ec - 25)
    # Exact arbitrary-precision Python integer alignment -> zero double rounding
    min_e = min(pe, ce)
    p_val = (pm << (pe - min_e)) * (-1 if sp else 1)
    c_val = (cm << (ce - min_e)) * (-1 if sc else 1)
    total = p_val + c_val
    if total == 0:
        return 0x0000
    sign = 0x8000 if total < 0 else 0
    return _pack_fp16_rne(sign, abs(total), min_e)


@lru_cache(maxsize=1)
def _bsum_tables() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 1,021-entry tables indexed by bsum in [0..1020] (computed once in ~2 ms)."""
    t_3inst = np.empty(1021, dtype=np.uint16)
    t_cubic = np.empty(1021, dtype=np.uint16)
    t_i8 = np.empty(1021, dtype=np.int8)
    for b in range(1021):
        b_bits = BSUM_BIAS_BITS + b
        t = fp16_fma_rne(b_bits, C_H_BITS, D_H_BITS)
        t2 = fp16_mul_rne(t, t)
        inner = fp16_fma_rne(CUBIC_C1_BITS, t2, CUBIC_C0_BITS)
        cub = fp16_mul_rne(t, inner)
        poly = fp16_fma_rne(C1_3600_BITS, t2, C0_3600_BITS)
        yb = fp16_fma_rne(t, poly, BIAS_3600_BITS)
        t_3inst[b] = t
        t_cubic[b] = cub
        t_i8[b] = np.int8(np.uint8(yb & 0xFF))
    return t_cubic, t_3inst, t_i8


def _all_bsums(state_bits: int) -> np.ndarray:
    if state_bits not in (16, 18):
        raise ValueError(f"Unsupported state_bits={state_bits}; must be 16 or 18")
    states = np.arange(1 << state_bits, dtype=np.uint32)
    p = (states * np.uint32(MUL1_MULT)).astype(np.uint32)
    return (
        (p & np.uint32(0xFF))
        + ((p >> np.uint32(8)) & np.uint32(0xFF))
        + ((p >> np.uint32(16)) & np.uint32(0xFF))
        + ((p >> np.uint32(24)) & np.uint32(0xFF))
    )


@lru_cache(maxsize=8)
def build_lut_f16bits(state_bits: int = 16, lut_mode: int = LUT_CUBIC02) -> np.ndarray:
    t_cubic, t_3inst, _ = _bsum_tables()
    bs = _all_bsums(state_bits)
    tbl = t_cubic if lut_mode == LUT_CUBIC02 else t_3inst
    out = tbl[bs].copy()
    out.setflags(write=False)
    return out


@lru_cache(maxsize=8)
def build_lut_f32(state_bits: int = 16, lut_mode: int = LUT_CUBIC02) -> np.ndarray:
    f16_bits = build_lut_f16bits(state_bits, lut_mode)
    out = f16_bits.view(np.float16).astype(np.float32)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=4)
def build_lut_3600_i8(state_bits: int = 16) -> np.ndarray:
    _, _, t_i8 = _bsum_tables()
    bs = _all_bsums(state_bits)
    out = t_i8[bs].copy()
    out.setflags(write=False)
    return out


# =========================================================================
# Circular Trellis Bitstream Pack & Unpack (All Bresenham 1/8 & 1/16 Rates)
# =========================================================================
def pack_tile_n16(states: np.ndarray, n16: int) -> np.ndarray:
    """Pack 256 states into canonical MSB-first circular uint16[n16] ring."""
    n16 = validate_n16(n16)
    st = np.asarray(states, dtype=np.uint32).reshape(TILE_LEN)
    words = np.zeros(n16, dtype=np.uint16)
    bit_pos = 0
    for t in range(TILE_LEN):
        kt = step_bits_n16(n16, t)
        u = int(st[t]) & ((1 << kt) - 1)
        for b in range(kt - 1, -1, -1):
            bit = (u >> b) & 1
            if bit:
                words[bit_pos >> 4] |= np.uint16(1 << (15 - (bit_pos & 15)))
            bit_pos += 1
    return words


def unpack_tile_n16(
    packed: np.ndarray,
    state_bits: int,
    n16: int,
    lut_mode: int = LUT_CUBIC02,
) -> Dict[str, np.ndarray]:
    """Unpack one circular uint16[n16] tile into states, f16bits, f32, and 0x3600 int8."""
    n16 = validate_n16(n16)
    pw = np.asarray(packed, dtype=np.uint16).reshape(n16)
    out = unpack_batch_n16(pw[None, :], state_bits, n16, lut_mode=lut_mode)
    return {k: v[0] for k, v in out.items()}


def unpack_batch_n16(
    packed: np.ndarray,
    state_bits: int,
    n16: int,
    lut_mode: int = LUT_CUBIC02,
) -> Dict[str, np.ndarray]:
    """Vectorized bit-exact unpack of [M, n16] uint16 circular tiles."""
    n16 = validate_n16(n16)
    if state_bits not in (16, 18):
        raise ValueError(f"Unsupported state_bits={state_bits}")
    pw = np.asarray(packed, dtype=np.uint16).reshape(-1, n16)
    m = pw.shape[0]
    total_bits = total_bits_n16(n16)

    # Unpack each uint16 big-endian MSB-first into [M, total_bits] uint8 {0,1}
    hi = (pw >> np.uint16(8)).astype(np.uint8)
    lo = (pw & np.uint16(0xFF)).astype(np.uint8)
    bytes_be = np.stack([hi, lo], axis=-1).reshape(m, 2 * n16)
    bits = np.unpackbits(bytes_be, axis=1, bitorder="big")  # [M, total_bits]

    # Build circular index matrix [TILE_LEN, state_bits] for random-access state extraction
    ends = np.array([end_bit_at_n16(n16, t) for t in range(TILE_LEN)], dtype=np.int64)
    offsets = np.arange(state_bits, dtype=np.int64) - state_bits
    idx = (ends[:, None] + offsets[None, :]) % total_bits  # [256, B]
    weights = (np.uint32(1) << np.arange(state_bits - 1, -1, -1, dtype=np.uint32))

    # Extract states [M, 256]
    gathered = bits[:, idx]  # [M, 256, B]
    states = (gathered.astype(np.uint32) * weights[None, None, :]).sum(axis=2, dtype=np.uint32)

    lut_f16 = build_lut_f16bits(state_bits, lut_mode)
    lut_f32 = build_lut_f32(state_bits, lut_mode)
    lut_i8 = build_lut_3600_i8(state_bits)

    return {
        "states": states,
        "f16bits": lut_f16[states],
        "f32": lut_f32[states],
        "i8_3600": lut_i8[states],
    }


def pack_tiles_n16(states_batch: np.ndarray, n16: int) -> np.ndarray:
    """Vectorized pack of [M, 256] trellis states into [M, n16] uint16 circular tiles."""
    n16 = validate_n16(n16)
    st = np.asarray(states_batch, dtype=np.uint32).reshape(-1, TILE_LEN)
    m = st.shape[0]
    total_bits = total_bits_n16(n16)
    bits = np.zeros((m, total_bits), dtype=np.uint8)
    bit_pos = 0
    for t in range(TILE_LEN):
        kt = step_bits_n16(n16, t)
        col = st[:, t]
        for b in range(kt - 1, -1, -1):
            bits[:, bit_pos] = ((col >> np.uint32(b)) & np.uint32(1)).astype(np.uint8)
            bit_pos += 1
    packed_bytes = np.packbits(bits, axis=1, bitorder="big").reshape(m, n16, 2)
    return (packed_bytes[:, :, 0].astype(np.uint16) << np.uint16(8)) | packed_bytes[:, :, 1].astype(np.uint16)


# =========================================================================
# Orthonormal FWHT (H_16, H_128), suh/svh, 0x4B400000 A8, Linear Matvec
# =========================================================================
def fwht_blocks_f32(x: np.ndarray, block_dim: int) -> np.ndarray:
    """Apply orthonormal Walsh-Hadamard transform along the last axis in blocks of 16 or 128."""
    arr = np.array(x, dtype=np.float32, copy=True)
    if block_dim == 1:
        return arr
    if block_dim not in (16, 128):
        raise ValueError(f"Unsupported Hadamard block_dim={block_dim}; must be 1, 16, or 128")
    if arr.shape[-1] % block_dim != 0:
        raise ValueError(f"Last dim {arr.shape[-1]} not divisible by {block_dim}")
    orig_shape = arr.shape
    v = arr.reshape(-1, block_dim)
    h = 1
    while h < block_dim:
        v_view = v.reshape(-1, block_dim // (2 * h), 2, h)
        u = v_view[:, :, 0, :].copy()
        w = v_view[:, :, 1, :].copy()
        v_view[:, :, 0, :] = u + w
        v_view[:, :, 1, :] = u - w
        h <<= 1
    scale = INV_SQRT16 if block_dim == 16 else INV_SQRT128
    v *= scale
    return v.reshape(orig_shape)


def apply_suh_bit1_f32(x: np.ndarray, suh_bits: np.ndarray) -> np.ndarray:
    arr = np.array(x, dtype=np.float32, copy=True)
    k_len = arr.shape[-1]
    bits = np.unpackbits(np.asarray(suh_bits, dtype=np.uint8), bitorder="little")[:k_len]
    signs = np.where(bits == 1, np.float32(-1.0), np.float32(1.0))
    return arr * signs


def apply_suh_fp16_f32(x: np.ndarray, suh_f16bits: np.ndarray) -> np.ndarray:
    arr = np.array(x, dtype=np.float32, copy=True)
    scales = np.asarray(suh_f16bits, dtype=np.uint16).view(np.float16).astype(np.float32)
    return arr * scales


def quantize_a8_row_f32(x: np.ndarray) -> Tuple[np.ndarray, float]:
    """Exact 0x4B400000 FP32 magic-bias RNE row quantization to int8 in [-127, +127]."""
    arr = np.asarray(x, dtype=np.float32)
    amax = float(np.max(np.abs(arr))) if arr.size else 0.0
    sc = max(amax / 127.0, 1e-8)
    scaled = np.clip(arr * np.float32(1.0 / sc), np.float32(-127.0), np.float32(127.0))
    biased = (scaled + FP32_MAGIC_BIAS).astype(np.float32)
    u32 = biased.view(np.uint32).astype(np.int64) - np.int64(FP32_MAGIC_BIAS_U32)
    q = np.clip(u32, -127, 127).astype(np.int8)
    return q, sc


def decode_linear_matvec_f32(
    packed_w: np.ndarray,
    n_pad: int,
    k_pad: int,
    state_bits: int,
    n16: int,
    x_in: np.ndarray,
    *,
    suh_bits: Optional[np.ndarray] = None,
    suh_f16bits: Optional[np.ndarray] = None,
    h_in_mode: int = 16,
    h_out_mode: int = 16,
    svh_f16bits: Optional[np.ndarray] = None,
    s_row_f32: Optional[np.ndarray] = None,
    n_out: Optional[int] = None,
    g_scale: float = 1.0,
    use_3600_i8: bool = False,
) -> np.ndarray:
    """Reference linear layer matvec: y = g_scale * s_row * svh * H_out(W_q @ H_in(suh * x))."""
    work_x = np.array(x_in, dtype=np.float32, copy=True).reshape(k_pad)
    if suh_bits is not None:
        work_x = apply_suh_bit1_f32(work_x, suh_bits)
    elif suh_f16bits is not None:
        work_x = apply_suh_fp16_f32(work_x, suh_f16bits)
    if h_in_mode in (16, 128):
        work_x = fwht_blocks_f32(work_x, h_in_mode)

    words = total_words_n16(n16)
    tiles_per_row = k_pad // TILE_LEN
    unpacked = unpack_batch_n16(
        np.asarray(packed_w, dtype=np.uint16).reshape(n_pad * tiles_per_row, words),
        state_bits=state_bits,
        n16=n16,
    )
    if use_3600_i8:
        w_q = unpacked["i8_3600"].reshape(n_pad, k_pad).astype(np.float32) * float(SCALE_3600_F32)
    else:
        w_q = unpacked["f32"].reshape(n_pad, k_pad)

    y = (w_q @ work_x).astype(np.float32)
    if h_out_mode in (16, 128):
        y = fwht_blocks_f32(y, h_out_mode)
    if svh_f16bits is not None:
        y = y * np.asarray(svh_f16bits, dtype=np.uint16).view(np.float16).astype(np.float32)
    if s_row_f32 is not None:
        lim = n_out if n_out is not None else n_pad
        y[:lim] = y[:lim] * np.asarray(s_row_f32, dtype=np.float32)[:lim]
    y = (y * np.float32(g_scale)).astype(np.float32)
    return y


def unpack_row_tiers_nibble4(packed: np.ndarray, vocab_rows: int) -> np.ndarray:
    raw = np.asarray(packed, dtype=np.uint8).reshape(-1)
    lo = raw & np.uint8(0x0F)
    hi = (raw >> np.uint8(4)) & np.uint8(0x0F)
    inter = np.empty(raw.size * 2, dtype=np.uint8)
    inter[0::2] = lo
    inter[1::2] = hi
    return inter[:vocab_rows]


def pack_row_tiers_nibble4(tier_ids: np.ndarray) -> np.ndarray:
    t = np.asarray(tier_ids, dtype=np.uint8).reshape(-1)
    if t.size % 2 == 1:
        t = np.concatenate([t, np.zeros(1, dtype=np.uint8)])
    return ((t[0::2] & np.uint8(0x0F)) | ((t[1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)


def decode_linear_matvec_tc16_f32(
    packed_w: np.ndarray,
    n_pad: int,
    k_pad: int,
    state_bits: int,
    n16: int,
    x_in: np.ndarray,
    *,
    suh_bits: Optional[np.ndarray] = None,
    suh_f16: Optional[np.ndarray] = None,
    h_in: int = 128,
    h_out: int = 128,
    svh_f16: Optional[np.ndarray] = None,
    s_row_f32: Optional[np.ndarray] = None,
    g_scale: float = 1.0,
    use_3600_i8: bool = False,
) -> np.ndarray:
    """Reference 16x16 tensor-core tiled KRQ1 linear matvec matching kroq_decode_linear_matvec_tc16_f32."""
    from .format import tensor_core_perm_256

    if (n_pad % 16) != 0 or (k_pad % 16) != 0:
        raise ValueError(f"tc16 layout requires n_pad and k_pad divisible by 16, got ({n_pad}, {k_pad})")
    tiles_k = k_pad // 16
    tiles_n = n_pad // 16
    x = np.asarray(x_in, dtype=np.float32).copy()
    if suh_bits is not None:
        bits = np.unpackbits(np.asarray(suh_bits, dtype=np.uint8), bitorder="little")[:k_pad]
        x *= np.where(bits != 0, -1.0, 1.0).astype(np.float32)
    elif suh_f16 is not None:
        x *= np.asarray(suh_f16, dtype=np.uint16).view(np.float16).astype(np.float32)
    x_rot = fwht_blocks_f32(x, h_in)

    pw = np.asarray(packed_w, dtype=np.uint16).reshape(tiles_k * tiles_n, n16)
    _, perm_i = tensor_core_perm_256()
    unpacked = unpack_batch_n16(pw, state_bits, n16, lut_mode=LUT_CUBIC02)
    if use_3600_i8:
        q_tiles = unpacked["i8_3600"].astype(np.float32) * np.float32(SCALE_3600_F32)
    else:
        q_tiles = unpacked["f32"].astype(np.float32)
    wt = (
        q_tiles[:, perm_i]
        .reshape(tiles_k, tiles_n, 16, 16)
        .transpose(0, 2, 1, 3)
        .reshape(k_pad, n_pad)
    )
    y = (x_rot @ wt).astype(np.float32)
    y = fwht_blocks_f32(y, h_out)
    if svh_f16 is not None:
        y = y * np.asarray(svh_f16, dtype=np.uint16).view(np.float16).astype(np.float32)
    if s_row_f32 is not None:
        sr = np.asarray(s_row_f32, dtype=np.float32)
        y[: sr.shape[0]] *= sr
    return (y * np.float32(g_scale)).astype(np.float32)
