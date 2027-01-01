# SPDX-License-Identifier: Apache-2.0
"""KroQ v5.1/v5.2 quantizer math upgrades: alpha_opt variance scale, EB D_y, QEP, and KRZ1 Block-256 LDLQ."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .codec import (
    LUT_CUBIC02,
    build_lut_f32,
    pack_row_tiers_nibble4,
    pack_tiles_n16,
    unpack_batch_n16,
)
from .format import (
    KRZ1_FLAG_REAL_TRELLIS,
    TILE_LEN,
    ZIPF_BLOCK_ROWS,
    ZFLAG_BIT1_SUH,
    ZFLAG_ROW_TIER_NIBBLE4,
    ZFLAG_TIED_EMBED_LMH,
    ZFLAG_ZEROSLM_3600,
    build_zipf_header,
    validate_n16,
)
from .native import fwht16_inv_mul_suh, fwht16_mul_suh
from .quant import pack_bit1_signs, quantize_tiles_trellis

DEFAULT_ALPHA_OPT_MAX_BPW = 3.5
DEFAULT_ALPHA_OPT_CLAMP_LO = 0.99
DEFAULT_ALPHA_OPT_CLAMP_HI = 1.035
DEFAULT_ALPHA_OPT_VAR_BLEND = 0.5

# Calibrated cubic02 g_scale priors for Block-256 H_lmhead-LDLQ across 1/8-bpw tiers.
LMHEAD_G_PRIOR: Dict[float, float] = {
    3.0: 0.87,
    3.5: 0.88,
    4.0: 0.90,
    4.5: 0.91,
    5.0: 0.92,
    5.5: 0.93,
    6.0: 0.94,
}


def compute_low_bpw_alpha_opt(
    w_ref: np.ndarray,
    w_q: np.ndarray,
    h_x: Optional[np.ndarray] = None,
    *,
    clamp_lo: float = DEFAULT_ALPHA_OPT_CLAMP_LO,
    clamp_hi: float = DEFAULT_ALPHA_OPT_CLAMP_HI,
    var_blend: float = DEFAULT_ALPHA_OPT_VAR_BLEND,
) -> Tuple[float, Dict[str, float]]:
    """Closed-form H_x-weighted variance-restoring scale alpha_opt folded into FP16 svh (+0 B).

    Combines MMSE scale alpha_mmse = sum((W @ H_x) * W_q) / sum((W_q @ H_x) * W_q) with
    variance-preserving scale alpha_var = sqrt(sum((W @ H_x) * W) / sum((W_q @ H_x) * W_q))
    via alpha_raw = alpha_mmse^(1 - var_blend) * alpha_var^var_blend, clamped to [clamp_lo, clamp_hi].
    Intended for low-bpw tiers (bpw <= 3.5) to eliminate MMSE output-variance shrinkage.
    """
    wr = np.asarray(w_ref, dtype=np.float64)
    wq = np.asarray(w_q, dtype=np.float64)
    if wr.shape != wq.shape:
        raise ValueError(f"compute_low_bpw_alpha_opt shape mismatch: {wr.shape} vs {wq.shape}")

    if h_x is not None:
        hf = np.asarray(h_x, dtype=np.float64)
        hf = 0.5 * (hf + hf.T)
        wh = wr @ hf
        qh = wq @ hf
        s_ww = float(np.sum(wh * wr))
        s_wq = float(np.sum(wh * wq))
        s_qq = float(np.sum(qh * wq))
    else:
        s_ww = float(np.sum(wr * wr))
        s_wq = float(np.sum(wr * wq))
        s_qq = float(np.sum(wq * wq))

    if not (math.isfinite(s_ww) and math.isfinite(s_wq) and math.isfinite(s_qq)) or s_ww <= 0.0 or s_wq <= 0.0 or s_qq <= 0.0:
        return 1.0, {
            "alpha_mmse": 1.0,
            "alpha_var": 1.0,
            "alpha_raw": 1.0,
            "alpha_applied": 1.0,
            "norm_r_before": 1.0,
        }

    alpha_mmse = s_wq / s_qq
    alpha_var = math.sqrt(s_ww / s_qq)
    vb = max(0.0, min(1.0, float(var_blend)))
    alpha_raw = (alpha_mmse ** (1.0 - vb)) * (alpha_var ** vb)
    alpha_clamped = max(float(clamp_lo), min(float(clamp_hi), alpha_raw))
    return float(alpha_clamped), {
        "alpha_mmse": float(alpha_mmse),
        "alpha_var": float(alpha_var),
        "alpha_raw": float(alpha_raw),
        "alpha_applied": float(alpha_clamped),
        "norm_r_before": float(math.sqrt(s_qq / s_ww)),
    }


def apply_alpha_opt_to_svh(svh_u16: np.ndarray, alpha_opt: float) -> np.ndarray:
    """Fold scalar alpha_opt directly into FP16 svh uint16 bits (+0 B wire overhead)."""
    arr = np.asarray(svh_u16, dtype=np.uint16)
    if abs(float(alpha_opt) - 1.0) <= 1e-7:
        return arr.copy()
    sv_f32 = arr.view(np.float16).astype(np.float32) * np.float32(alpha_opt)
    sv_f16 = sv_f32.astype(np.float16)
    if not np.all(np.isfinite(sv_f16)) or np.any(sv_f16.astype(np.float32) <= 0.0):
        raise ValueError("apply_alpha_opt_to_svh produced non-finite or non-positive FP16 scale")
    return sv_f16.view(np.uint16).copy()


def apply_eb_dy_shrinkage(
    dy_expert: Optional[np.ndarray],
    dy_layer_pool: np.ndarray,
    n_tokens_expert: float,
    prior_tokens: float = 256.0,
) -> np.ndarray:
    """Empirical-Bayes per-channel backward Fisher D_y shrinkage for routed MoE experts."""
    pool = np.maximum(np.asarray(dy_layer_pool, dtype=np.float32), np.float32(0.0))
    pool_mean = float(np.mean(pool))
    if pool_mean <= 0.0 or not math.isfinite(pool_mean):
        pool = np.ones_like(pool, dtype=np.float32)
        pool_mean = 1.0
    if dy_expert is None or float(n_tokens_expert) <= 0.0:
        return pool.copy()
    exp = np.maximum(np.asarray(dy_expert, dtype=np.float32), np.float32(0.0))
    exp_mean = float(np.mean(exp))
    if exp_mean <= 0.0 or not math.isfinite(exp_mean):
        return pool.copy()
    exp_norm = exp * np.float32(pool_mean / exp_mean)
    w_e = float(n_tokens_expert) / (float(n_tokens_expert) + max(float(prior_tokens), 1e-6))
    blended = np.float32(w_e) * exp_norm + np.float32(1.0 - w_e) * pool
    return np.maximum(blended, np.float32(1e-12 * pool_mean)).astype(np.float32)


def compute_qep_w_eff_from_cov(
    w: np.ndarray,
    h_q: np.ndarray,
    c_ref_q: np.ndarray,
    *,
    gamma: float = 0.50,
    ridge_rel: float = 1e-3,
    max_rel_shift: float = 0.25,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Closed-form QEP weight target W_target = W + gamma * W (C_ref_q - H_q)(H_q + lam I)^(-1)."""
    wf = np.asarray(w, dtype=np.float32)
    if not np.all(np.isfinite(wf)):
        raise ValueError("compute_qep_w_eff_from_cov: non-finite weight matrix W")
    if not math.isfinite(float(gamma)) or float(gamma) <= 0.0:
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    hq = np.asarray(h_q, dtype=np.float64)
    ctq = np.asarray(c_ref_q, dtype=np.float64)
    if not (np.all(np.isfinite(hq)) and np.all(np.isfinite(ctq))):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    hq = 0.5 * (hq + hq.T)
    diag_mean = float(np.mean(np.diag(hq)))
    if diag_mean <= 0.0 or not math.isfinite(diag_mean):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    lam = max(float(ridge_rel) * diag_mean, 1e-12)
    hq_reg = hq.copy()
    hq_reg[np.arange(hq.shape[0]), np.arange(hq.shape[0])] += lam
    diff_cov = ctq - hq
    try:
        proj = np.linalg.solve(hq_reg, diff_cov.T).T
    except np.linalg.LinAlgError:
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    dw = (float(gamma) * (wf.astype(np.float64) @ proj)).astype(np.float32)
    if not np.all(np.isfinite(dw)):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    w_norm = float(np.linalg.norm(wf))
    dw_norm = float(np.linalg.norm(dw))
    rel_shift = dw_norm / max(w_norm, 1e-12)
    if not math.isfinite(rel_shift):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    clamped = 0.0
    if rel_shift > float(max_rel_shift):
        dw = dw * np.float32(float(max_rel_shift) / rel_shift)
        rel_shift = float(max_rel_shift)
        clamped = 1.0
    out = (wf + dw).astype(np.float32)
    if not np.all(np.isfinite(out)):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    return out, {"applied": 1.0, "rel_shift": float(rel_shift), "clamped": clamped}


def compute_qep_w_eff_from_acts(
    w: np.ndarray,
    x_ref: np.ndarray,
    x_q: np.ndarray,
    *,
    gamma: float = 0.50,
    ridge_rel: float = 1e-3,
    max_rel_shift: float = 0.25,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact QEP weight target from paired activations (uses Woodbury dual when M < K)."""
    wf = np.asarray(w, dtype=np.float32)
    if not np.all(np.isfinite(wf)):
        raise ValueError("compute_qep_w_eff_from_acts: non-finite weight matrix W")
    xq = np.asarray(x_q, dtype=np.float64)
    xt = np.asarray(x_ref, dtype=np.float64)
    m_rows, k_dim = int(xq.shape[0]), int(xq.shape[1])
    if m_rows == 0 or not math.isfinite(float(gamma)) or float(gamma) <= 0.0:
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    if not (np.all(np.isfinite(xq)) and np.all(np.isfinite(xt))):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    if m_rows >= k_dim:
        h_q = (xq.T @ xq) / float(m_rows)
        c_tq = (xt.T @ xq) / float(m_rows)
        return compute_qep_w_eff_from_cov(
            wf, h_q, c_tq, gamma=gamma, ridge_rel=ridge_rel, max_rel_shift=max_rel_shift
        )
    diag_mean = float(np.sum(xq * xq)) / float(m_rows * k_dim)
    if diag_mean <= 0.0 or not math.isfinite(diag_mean):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    lam = max(float(ridge_rel) * diag_mean, 1e-12)
    dx = xt - xq
    gram = (xq @ xq.T) / float(m_rows)
    gram[np.arange(m_rows), np.arange(m_rows)] += lam
    if not np.all(np.isfinite(gram)):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    try:
        z = np.linalg.solve(gram, xq)
    except np.linalg.LinAlgError:
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    dw = ((float(gamma) / float(m_rows)) * ((wf.astype(np.float64) @ dx.T) @ z)).astype(np.float32)
    if not np.all(np.isfinite(dw)):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    w_norm = float(np.linalg.norm(wf))
    dw_norm = float(np.linalg.norm(dw))
    rel_shift = dw_norm / max(w_norm, 1e-12)
    if not math.isfinite(rel_shift):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    clamped = 0.0
    if rel_shift > float(max_rel_shift):
        dw = dw * np.float32(float(max_rel_shift) / rel_shift)
        rel_shift = float(max_rel_shift)
        clamped = 1.0
    out = (wf + dw).astype(np.float32)
    if not np.all(np.isfinite(out)):
        return wf.copy(), {"applied": 0.0, "rel_shift": 0.0, "clamped": 0.0}
    return out, {"applied": 1.0, "rel_shift": float(rel_shift), "clamped": clamped}


def build_zipf_mckp_row_n16s(
    vocab_size: int,
    tier_n16: Sequence[int],
    tier_counts: Sequence[int],
    *,
    tok_mass: Optional[np.ndarray] = None,
    anchor_ids: Sequence[int] = (),
) -> np.ndarray:
    """Assign Zipf-MCKP per-row n16 counts with exact tier totals and hard-pinned anchor/EOS IDs."""
    v = int(vocab_size)
    t_n16 = [validate_n16(int(x)) for x in tier_n16]
    t_cnt = [int(x) for x in tier_counts]
    if len(t_n16) != len(t_cnt) or sum(t_cnt) != v:
        raise ValueError(f"tier_counts sum {sum(t_cnt)} != vocab_size {v}")
    if len(t_n16) == 1:
        return np.full((v,), t_n16[0], dtype=np.uint16)

    order_t = np.argsort(np.asarray(t_n16, dtype=np.int32))
    sorted_n16 = [t_n16[i] for i in order_t]
    sorted_cnt = [t_cnt[i] for i in order_t]

    ranks = np.arange(v, dtype=np.float64)
    zipf_tie = 1.0 / (ranks + 100.0)
    if tok_mass is not None and len(tok_mass) == v:
        tm = np.maximum(np.asarray(tok_mass, dtype=np.float64), 0.0)
        tm_sum = float(tm.sum())
        if tm_sum > 0.0 and math.isfinite(tm_sum):
            score = np.log1p((tm / tm_sum) * float(v)) + 1e-4 * zipf_tie
        else:
            score = zipf_tie.copy()
    else:
        score = zipf_tie.copy()

    max_s = float(score.max()) if v > 0 else 1.0
    for aid in anchor_ids:
        if 0 <= int(aid) < v:
            score[int(aid)] = max_s + 1e6 + float(aid)

    row_order = np.argsort(score, kind="mergesort")
    row_n16 = np.empty((v,), dtype=np.uint16)
    cursor = 0
    for n16_v, cnt_v in zip(sorted_n16, sorted_cnt):
        row_n16[row_order[cursor : cursor + cnt_v]] = np.uint16(n16_v)
        cursor += cnt_v

    top_n16 = sorted_n16[-1]
    for aid in anchor_ids:
        if 0 <= int(aid) < v and int(row_n16[int(aid)]) != top_n16:
            raise AssertionError(f"Anchor token {aid} failed top-tier pin (got {row_n16[int(aid)]}, want {top_n16})")
    return row_n16


def _fwht16_f64_rows(x: np.ndarray) -> np.ndarray:
    arr = np.array(x, dtype=np.float64, copy=True)
    orig = arr.shape
    v = arr.reshape(-1, 16)
    h = 1
    while h < 16:
        vv = v.reshape(-1, 16 // (2 * h), 2, h)
        u = vv[:, :, 0, :].copy()
        w = vv[:, :, 1, :].copy()
        vv[:, :, 0, :] = u + w
        vv[:, :, 1, :] = u - w
        h <<= 1
    v *= 0.25
    return v.reshape(orig)


def quantize_zipf_lmhead_ldlq(
    w_lm_f32: np.ndarray,
    h_lmhead: Optional[np.ndarray],
    row_n16s: Sequence[int],
    *,
    prefix: str = "lm_head.kroq_zipf",
    tied_embed_lmhead: bool = False,
    zeroslm_3600: bool = False,
    seed: int = 20260417,
    sigma_reg: float = 0.001,
    use_ldlq: bool = True,
    row_scale_polish: bool = True,
    beam_width: int = 16,
    chunk_rows: int = 1024,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], np.ndarray]:
    """Pack [V, K] lm_head into canonical KRZ1 using Block-256 H_lmhead-LDLQ + Zipf-MCKP (0-ULP exact).

    Uses libkroq_fwht16.so when built for forward/inverse H_16 rotations, exact Block-256 LDLT
    feedback in rotated coordinates, and H_lmhead-weighted FP16 row_scale polish.
    """
    w_np = np.ascontiguousarray(w_lm_f32, dtype=np.float32)
    if w_np.ndim != 2 or not np.all(np.isfinite(w_np)):
        raise ValueError(f"{prefix}: expected finite 2D matrix, got shape={w_np.shape}")
    vocab_rows, k_in = int(w_np.shape[0]), int(w_np.shape[1])
    k_pad = ((k_in + TILE_LEN - 1) // TILE_LEN) * TILE_LEN
    n_tiles_per_row = k_pad // TILE_LEN

    w_pad = np.zeros((vocab_rows, k_pad), dtype=np.float32)
    w_pad[:, :k_in] = w_np

    rn16 = np.asarray(row_n16s, dtype=np.uint16).reshape(-1)
    if rn16.shape[0] != vocab_rows:
        raise ValueError(f"{prefix}: row_n16s len {rn16.shape[0]} != vocab_rows {vocab_rows}")
    tier_n16s = np.unique(rn16).astype(np.uint16)
    for n16_v in tier_n16s.tolist():
        validate_n16(int(n16_v))
    num_tiers = int(tier_n16s.shape[0])
    if not (1 <= num_tiers <= 16):
        raise ValueError(f"{prefix}: KRZ1 nibble4 requires num_tiers in [1..16], got {num_tiers}")
    tier_ids = np.searchsorted(tier_n16s, rn16).astype(np.uint8)

    row_tier_packed = pack_row_tiers_nibble4(tier_ids)
    n_blocks = (vocab_rows + ZIPF_BLOCK_ROWS - 1) // ZIPF_BLOCK_ROWS
    block_prefix = np.zeros((n_blocks, num_tiers), dtype=np.uint32)
    running = np.zeros(num_tiers, dtype=np.uint32)
    for blk in range(n_blocks):
        block_prefix[blk] = running
        seg = tier_ids[blk * ZIPF_BLOCK_ROWS : min(vocab_rows, (blk + 1) * ZIPF_BLOCK_ROWS)]
        for tid in range(num_tiers):
            running[tid] += np.uint32(np.sum(seg == tid))

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    suh_pm1 = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k_pad)
    suh_bit1 = pack_bit1_signs(suh_pm1)
    bits = np.unpackbits(suh_bit1, bitorder="little")[:k_pad]
    suh_rt = np.where(bits == 1, np.float32(-1.0), np.float32(1.0)).astype(np.float32)

    l_blk_f32: Optional[np.ndarray] = None
    hd_f64: Optional[np.ndarray] = None
    if use_ldlq:
        if h_lmhead is None:
            raise ValueError(f"{prefix}: fail-closed use_ldlq=True requires H_lmhead [{k_in}, {k_in}]")
        hd_in = np.asarray(h_lmhead, dtype=np.float64)
        if hd_in.shape != (k_in, k_in) or not np.all(np.isfinite(hd_in)):
            raise ValueError(f"{prefix}: invalid H_lmhead shape {hd_in.shape} (expected ({k_in}, {k_in}))")
        hd_f64 = 0.5 * (hd_in + hd_in.T)
        if k_pad != k_in:
            h_pad = np.zeros((k_pad, k_pad), dtype=np.float64)
            h_pad[:k_in, :k_in] = hd_f64
            dm = max(float(np.mean(np.diag(hd_f64))), 1e-12)
            h_pad[np.arange(k_in, k_pad), np.arange(k_in, k_pad)] = dm
        else:
            h_pad = hd_f64
        dm_pad = max(float(np.mean(np.diag(h_pad))), 1e-12)
        h_reg = h_pad + (float(sigma_reg) * dm_pad) * np.eye(k_pad, dtype=np.float64)
        suh_d = suh_rt.astype(np.float64)
        h_s = (suh_d[:, None] * h_reg) * suh_d[None, :]
        h_rot = _fwht16_f64_rows(_fwht16_f64_rows(h_s).T).T
        h_rot = 0.5 * (h_rot + h_rot.T)
        l_chol = np.linalg.cholesky(h_rot)
        l_blk = np.zeros_like(l_chol)
        for j in range(n_tiles_per_row):
            s, e = j * TILE_LEN, (j + 1) * TILE_LEN
            l_blk[s:, s:e] = l_chol[s:, s:e] @ np.linalg.inv(l_chol[s:e, s:e])
        l_blk_f32 = l_blk.astype(np.float32)
    elif h_lmhead is not None:
        hd_in = np.asarray(h_lmhead, dtype=np.float64)
        hd_f64 = 0.5 * (hd_in + hd_in.T)

    lut_f32 = build_lut_f32(16, LUT_CUBIC02)
    lut_std = max(float(np.std(lut_f32)), 1e-6)

    row_scales_f16 = np.empty(vocab_rows, dtype=np.float16)
    tier_offsets = np.zeros(num_tiers + 1, dtype=np.uint32)
    ref_recon = np.empty((vocab_rows, k_in), dtype=np.float32)
    tensors: Dict[str, np.ndarray] = {}
    total_payload_bytes = 0

    for tid, n16_val in enumerate(tier_n16s.tolist()):
        idxs = np.nonzero(tier_ids == tid)[0]
        cnt = int(idxs.size)
        tier_offsets[tid + 1] = tier_offsets[tid] + np.uint32(cnt)
        if cnt == 0:
            tensors[f"{prefix}.tier_{tid}.payload"] = np.empty((0, n16_val), dtype=np.uint16)
            continue

        g_opt = float(LMHEAD_G_PRIOR.get(n16_val / 16.0, 0.90))
        payload = np.empty((cnt, n_tiles_per_row, n16_val), dtype=np.uint16)

        for p0 in range(0, cnt, max(1, int(chunk_rows))):
            p1 = min(p0 + int(chunk_rows), cnt)
            sub_rows = idxs[p0:p1]
            n_sub = int(sub_rows.size)
            w_rot = fwht16_mul_suh(w_pad[sub_rows], suh_rt)
            row_rms = np.sqrt(np.maximum(np.mean(w_rot * w_rot, axis=1), 1e-24)).astype(np.float32)
            sc_f16 = np.clip(row_rms / np.float32(lut_std * g_opt), np.float32(2.0 ** -14), np.float32(65504.0)).astype(
                np.float16
            )
            sc_f32 = sc_f16.astype(np.float32)

            rec_rt_all = np.empty((n_sub, k_pad), dtype=np.float32)
            err_rot = np.zeros_like(w_rot)

            for j in range(n_tiles_per_row - 1, -1, -1):
                s, e = j * TILE_LEN, (j + 1) * TILE_LEN
                target_j = w_rot[:, s:e].copy()
                if use_ldlq and l_blk_f32 is not None and j < n_tiles_per_row - 1:
                    target_j += err_rot[:, e:] @ l_blk_f32[e:, s:e]
                tiles_j = np.ascontiguousarray(target_j / sc_f32[:, None], dtype=np.float32)
                pk_j, q_out = quantize_tiles_trellis(
                    tiles_j, n16=n16_val, state_bits=16, n_passes=2, beam_width=beam_width
                )
                unp = unpack_batch_n16(pk_j, state_bits=16, n16=n16_val, lut_mode=LUT_CUBIC02)
                rt_pk = pack_tiles_n16(unp["states"], n16_val)
                if not np.array_equal(rt_pk, pk_j):
                    raise ValueError(f"{prefix}: KRZ1 tier {tid} circular repack mismatch")
                rec_rt_j = unp["f32"]
                ulp_mm = int(
                    np.count_nonzero(
                        rec_rt_j.astype(np.float16).view(np.uint16) != q_out.astype(np.float16).view(np.uint16)
                    )
                )
                if ulp_mm != 0:
                    raise ValueError(f"{prefix}: KRZ1 tier {tid} 0-ULP mismatch ({ulp_mm})")
                payload[p0:p1, j, :] = pk_j
                rec_rt_all[:, s:e] = rec_rt_j
                if use_ldlq:
                    err_rot[:, s:e] = w_rot[:, s:e] - (rec_rt_j * sc_f32[:, None])

            q_s = fwht16_inv_mul_suh(rec_rt_all, suh_rt, k_in)
            sc_final_f16 = sc_f16
            if row_scale_polish and hd_f64 is not None:
                w_rec_unpol = (q_s * sc_f32[:, None]).astype(np.float64)
                w_ref_d = w_np[sub_rows].astype(np.float64)
                wh_ref = w_ref_d @ hd_f64
                num = np.sum(wh_ref * w_rec_unpol, axis=1)
                den = np.maximum(np.sum((w_rec_unpol @ hd_f64) * w_rec_unpol, axis=1), 1e-30)
                alpha = np.clip(num / den, 0.85, 1.15).astype(np.float32)
                sc_final_f16 = np.clip(
                    sc_f32 * alpha, np.float32(2.0 ** -14), np.float32(65504.0)
                ).astype(np.float16)

            row_scales_f16[sub_rows] = sc_final_f16
            ref_recon[sub_rows] = (q_s * sc_final_f16.astype(np.float32)[:, None]).astype(np.float32)

        payload_flat = payload.reshape(cnt * n_tiles_per_row, n16_val)
        tensors[f"{prefix}.tier_{tid}.payload"] = np.ascontiguousarray(payload_flat, dtype=np.uint16)
        total_payload_bytes += int(payload_flat.nbytes)

    z_flags = ZFLAG_BIT1_SUH | KRZ1_FLAG_REAL_TRELLIS | ZFLAG_ROW_TIER_NIBBLE4
    if tied_embed_lmhead:
        z_flags |= ZFLAG_TIED_EMBED_LMH
    if zeroslm_3600:
        z_flags |= ZFLAG_ZEROSLM_3600

    header = build_zipf_header(
        vocab_rows=vocab_rows,
        k_in=k_in,
        k_pad=k_pad,
        num_tiers=num_tiers,
        state_bits=16,
        z_flags=z_flags,
        total_payload_bytes=total_payload_bytes,
        total_tiles=vocab_rows * n_tiles_per_row,
    )
    tensors[f"{prefix}.header"] = header
    tensors[f"{prefix}.tier_bpw_n16"] = tier_n16s
    tensors[f"{prefix}.tier_offsets"] = tier_offsets
    tensors[f"{prefix}.row_tier"] = row_tier_packed
    tensors[f"{prefix}.row_tier_block_prefix"] = block_prefix
    tensors[f"{prefix}.row_scale"] = row_scales_f16.view(np.uint16)
    tensors[f"{prefix}.suh"] = suh_bit1

    total_bytes = sum(int(arr.nbytes) for arr in tensors.values())
    meta = {
        "prefix": prefix,
        "vocab_rows": vocab_rows,
        "k_in": k_in,
        "k_pad": k_pad,
        "b256_ldlq": bool(use_ldlq),
        "row_scale_polish": bool(row_scale_polish and hd_f64 is not None),
        "tier_n16": [int(x) for x in tier_n16s.tolist()],
        "tier_bpws": [round(int(x) / 16.0, 4) for x in tier_n16s.tolist()],
        "payload_bytes": total_payload_bytes,
        "total_bytes": total_bytes,
        "eff_bpw": round((total_bytes * 8.0) / float(max(1, vocab_rows * k_in)), 6),
        "roundtrip_0ulp_verified": True,
    }
    return tensors, meta, ref_recon
