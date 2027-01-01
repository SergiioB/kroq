# SPDX-License-Identifier: Apache-2.0
"""End-to-end KroQ v1.0 quantization, Lever-F sign refinement, Zipf-MCKP, +0 B fold, and export."""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .codec import (
    LUT_CUBIC02,
    apply_suh_bit1_f32,
    build_lut_f32,
    fwht_blocks_f32,
    pack_row_tiers_nibble4,
    pack_tiles_n16,
    unpack_batch_n16,
    unpack_row_tiers_nibble4,
)
from .format import (
    CB_TRELLIS_B16,
    CB_TRELLIS_B18,
    FLAG_FRAC_BRESENHAM,
    FLAG_HAS_G_SCALE,
    FLAG_HAS_S_ROW,
    FLAG_LEVER_F_OPT,
    FLAG_MOE_4K_SLAB,
    FLAG_SUH_IS_FP16,
    FLAG_USE_H128_OUT,
    FLAG_USED_FP16_SQ,
    FLAG_ZEROSLM_3600,
    KRZ1_FLAG_REAL_TRELLIS,
    TIERS,
    TILE_LEN,
    ZIPF_BLOCK_ROWS,
    ZFLAG_BIT1_SUH,
    ZFLAG_ROW_TIER_NIBBLE4,
    ZFLAG_TIED_EMBED_LMH,
    ZFLAG_ZEROSLM_3600,
    bpw_to_n16,
    build_header,
    build_zipf_header,
    compute_moe_4k_slab_layout,
    is_4k_aligned,
    load_safetensors_file,
    load_safetensors_tensor,
    read_safetensors_header,
    save_safetensors_mixed,
    normalize_canonical_layer_name,
    parse_header,
    parse_zipf_header,
    step_bits_n16,
    total_words_n16,
    validate_n16,
    validate_zipf_tier_offsets,
    zipf_num_blocks,
)


def _pad_dim(x: int, mult: int) -> int:
    return ((x + mult - 1) // mult) * mult


def pack_bit1_signs(signs_pm1: np.ndarray) -> np.ndarray:
    """Pack {+1, -1} signs into bit-1 bytes (bit=1 => -1.0, bit=0 => +1.0)."""
    bits = (np.asarray(signs_pm1) < 0).astype(np.uint8)
    return np.packbits(bits, bitorder="little")


_FP16_MIN_NORMAL = float(2.0 ** -14)
_FP16_MAX = float(65504.0)
# Reciprocal bound: 1 / in_scales must stay >= 2^-14 (normal FP16, never subnormal/FTZ).
_FP16_INSCALE_MAX = float(2.0 ** 14)


def _fp16_row_scales(w_in: np.ndarray, prefix: str = "svh") -> Tuple[np.ndarray, np.ndarray]:
    """Compute FP16-safe positive per-row scales for rotated weights (clamped to normal FP16 range)."""
    row_rms = np.sqrt(np.mean(w_in * w_in, axis=1)).astype(np.float32)
    if not np.all(np.isfinite(row_rms)):
        raise ValueError(f"{prefix}: non-finite row RMS (non-finite weights?)")
    row_rms = np.clip(row_rms, np.float32(_FP16_MIN_NORMAL), np.float32(_FP16_MAX))
    svh_f16 = row_rms.astype(np.float16)
    if not np.all(np.isfinite(svh_f16)):
        raise ValueError(f"{prefix}: FP16 scale overflow")
    svh_f32 = svh_f16.astype(np.float32)
    if np.any(svh_f32 <= 0.0):
        raise ValueError(f"{prefix}: non-positive FP16 scale")
    return svh_f16, svh_f32


def _rotate_and_normalize(
    w_scaled: np.ndarray,
    suh_signs: np.ndarray,
    h_in: int,
    h_out: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normative encoder rotation matching decoder D_svh * H_out * W_q * H_in * D_suh.

    Inputs:
      w_scaled : [n_pad, k_pad] weights pre-scaled by 1/|suh_eff| along input columns.
      suh_signs: [k_pad] Rademacher signs folded into the input rotation.
    Pipeline:
      1. w_in = (w_scaled * suh_signs) @ H_in
      2. svh  = row_rms(w_in) rounded to FP16 (applied to decoder output rows AFTER H_out in matvec)
      3. w_norm = H_out @ (w_in / svh)  (normalize rows BEFORE applying H_out)
    Returns (w_norm, svh_f16, svh_f32).
    """
    w_in = fwht_blocks_f32(w_scaled * suh_signs[None, :], h_in)
    if not np.all(np.isfinite(w_in)):
        raise ValueError("non-finite weights after input rotation")
    svh_f16, svh_f32 = _fp16_row_scales(w_in)
    w_norm = w_in / svh_f32[:, None]
    if h_out > 1:
        w_norm = fwht_blocks_f32(w_norm.T, h_out).T
    if not np.all(np.isfinite(w_norm)):
        raise ValueError("non-finite rotated weights")
    return w_norm, svh_f16, svh_f32


def lever_f_sign_refinement(
    w_pad: np.ndarray,
    h_in: int,
    h_out: int,
    seed: int = 42,
    n_candidates: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lever F sign refinement: pick Rademacher suh in {+1,-1}^K minimizing rotated kurtosis/max."""
    n_pad, k_pad = w_pad.shape
    rng = np.random.default_rng(seed)
    best_signs = np.ones(k_pad, dtype=np.float32)
    best_w_norm, _, _ = _rotate_and_normalize(w_pad, best_signs, h_in=h_in, h_out=h_out)
    best_score = float(np.mean(np.max(np.abs(best_w_norm), axis=1)))

    for _ in range(max(n_candidates, 1)):
        cand_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k_pad)
        w_norm, _, _ = _rotate_and_normalize(w_pad, cand_signs, h_in=h_in, h_out=h_out)
        score = float(np.mean(np.max(np.abs(w_norm), axis=1)))
        if score < best_score:
            best_score = score
            best_signs = cand_signs
            best_w_norm = w_norm
    return best_signs, best_w_norm


def quantize_tiles_trellis(
    w_norm_tiles: np.ndarray,
    n16: int,
    state_bits: int = 16,
    n_passes: int = 2,
    beam_width: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized beam-Viterbi circular tail-biting trellis encoder (0-ULP matches KRQ1 decoder).

    The trellis is a closed circular ring of length 256. Decoders reconstruct each state from the
    circular B-bit window ending at ``end_bit(n16, t)`` modulo ``16*n16``. For steps
    ``t < m_tail`` (where ``sum_{i<=t} step_bits >= B``) that window wraps across the tile seam and
    depends on the trailing transition bits. This encoder tracks the head transition bits and
    re-scores every surviving beam with a true circular wrap-seam replay before selecting the
    winner, then runs a forward circular pass from the final state so ``states[t]`` match the
    bitstream decoded from ``packed`` bit-for-bit (eliminating the tile-boundary MSE spike).

    Parameters
    ----------
    w_norm_tiles : np.ndarray
        Normalized rotated weight tiles of shape [M, 256], float32 (unit std).
    n16 : int
        Rate in 1/16 bpw units (24..96).
    state_bits : int
        Trellis state width B in {16, 18}.
    n_passes : int
        Circular wrap passes (initial head state from previous circular pass).
    beam_width : int
        Number of surviving Viterbi beam hypotheses per tile (default 16).

    Returns
    -------
    packed : np.ndarray
        uint16[M, n16] canonical MSB-first circular ring.
    recon : np.ndarray
        float32[M, 256] exact reconstructed weights decoded from `packed`.
    """
    n16 = validate_n16(n16)
    tiles = np.asarray(w_norm_tiles, dtype=np.float32).reshape(-1, TILE_LEN)
    m = tiles.shape[0]
    mask = np.uint32((1 << state_bits) - 1)
    lut = build_lut_f32(state_bits, LUT_CUBIC02)
    bw = max(int(beam_width), 1)
    rows = np.arange(m)[:, None]

    kts = [step_bits_n16(n16, t) for t in range(TILE_LEN)]
    cum_bits = 0
    m_tail = 0
    while m_tail < TILE_LEN and cum_bits < state_bits:
        cum_bits += kts[m_tail]
        m_tail += 1
    head_bits = cum_bits

    choice_cache: Dict[int, np.ndarray] = {}
    init_state = np.zeros(m, dtype=np.uint32)
    states = np.zeros((m, TILE_LEN), dtype=np.uint32)

    for _ in range(max(n_passes, 1)):
        # Beam starts at init_state (0 on pass 0; previous circular final state afterwards)
        beam_states = np.broadcast_to(init_state[:, None], (m, 1)).copy()  # [M, B_cur]
        beam_cost = np.zeros((m, 1), dtype=np.float32)
        beam_head_d = np.zeros((m, 1), dtype=np.int64)
        beam_head_cost = np.zeros((m, 1), dtype=np.float32)
        parent_idx = np.zeros((TILE_LEN, m, bw), dtype=np.int16)
        hist_states = np.zeros((TILE_LEN, m, bw), dtype=np.uint32)

        for t in range(TILE_LEN):
            kt = kts[t]
            if kt not in choice_cache:
                choice_cache[kt] = np.arange(1 << kt, dtype=np.uint32)
            choices = choice_cache[kt]  # [C]
            c_len = choices.shape[0]
            b_cur = beam_states.shape[1]

            # Expand [M, b_cur, C]
            cand_st = ((beam_states[:, :, None] << np.uint32(kt)) | choices[None, None, :]) & mask
            cand_val = lut[cand_st]
            diff = cand_val - tiles[:, t : t + 1, None]
            step_cost = diff * diff
            cand_cost = beam_cost[:, :, None] + step_cost
            if t < m_tail:
                cand_hd = (beam_head_d[:, :, None] << np.int64(kt)) | choices[None, None, :].astype(np.int64)
                cand_hc = beam_head_cost[:, :, None] + step_cost
            else:
                cand_hd = np.broadcast_to(beam_head_d[:, :, None], (m, b_cur, c_len))
                cand_hc = np.broadcast_to(beam_head_cost[:, :, None], (m, b_cur, c_len))

            flat_cost = cand_cost.reshape(m, b_cur * c_len)
            flat_st = cand_st.reshape(m, b_cur * c_len)
            flat_hd = cand_hd.reshape(m, b_cur * c_len)
            flat_hc = cand_hc.reshape(m, b_cur * c_len)
            k_keep = min(bw, b_cur * c_len)
            if k_keep < b_cur * c_len:
                top_idx = np.argpartition(flat_cost, k_keep - 1, axis=1)[:, :k_keep]
            else:
                top_idx = np.broadcast_to(np.arange(k_keep)[None, :], (m, k_keep))

            beam_cost = flat_cost[rows, top_idx]
            beam_states = flat_st[rows, top_idx]
            beam_head_d = flat_hd[rows, top_idx]
            beam_head_cost = flat_hc[rows, top_idx]
            parent_idx[t, :, :k_keep] = (top_idx // c_len).astype(np.int16)
            hist_states[t, :, :k_keep] = beam_states

        # True circular wrap-seam evaluation for every surviving beam: replay head transition
        # bits on top of the final state to score the actual circular head states.
        c_eval = beam_states.copy()
        hc_replay = np.zeros(beam_states.shape, dtype=np.float32)
        rem = head_bits
        for mt in range(m_tail):
            km = kts[mt]
            rem -= km
            d_mt = ((beam_head_d >> rem) & ((1 << km) - 1)).astype(np.uint32)
            c_eval = ((c_eval << np.uint32(km)) | d_mt) & mask
            val_mt = lut[c_eval]
            diff_mt = val_mt - tiles[:, mt : mt + 1]
            hc_replay += diff_mt * diff_mt
        total_cost = (beam_cost - beam_head_cost) + hc_replay
        cur_b = np.argmin(total_cost, axis=1)
        win_final_state = beam_states[np.arange(m), cur_b].copy()

        # Backtrack winner transition states, then forward circular pass from final state.
        win_states = np.zeros((m, TILE_LEN), dtype=np.uint32)
        cb = cur_b.copy()
        for t in range(TILE_LEN - 1, -1, -1):
            win_states[:, t] = hist_states[t, np.arange(m), cb]
            cb = parent_idx[t, np.arange(m), cb]

        d_seq = np.empty((TILE_LEN, m), dtype=np.uint32)
        for t in range(TILE_LEN):
            kt = kts[t]
            d_seq[t] = win_states[:, t] & np.uint32((1 << kt) - 1)
        cs = win_final_state.copy()
        for t in range(TILE_LEN):
            kt = kts[t]
            cs = ((cs << np.uint32(kt)) | d_seq[t]) & mask
            states[:, t] = cs
        init_state = states[:, TILE_LEN - 1].copy()

    # Joint circular seam refinement: re-encode the cyclic window (tail K steps + head K steps)
    # with a wide beam and fixed surrounding bits so the head and tail states are optimized
    # together, eliminating the residual boundary MSE bias from beam pruning.
    states = _circular_seam_refine(tiles, states, kts, state_bits, lut, beam_width=bw)
    packed = pack_tiles_n16(states, n16)
    recon = unpack_batch_n16(packed, state_bits=state_bits, n16=n16)["f32"]
    return packed, recon


def _circular_seam_refine(
    tiles: np.ndarray,
    states: np.ndarray,
    kts: List[int],
    state_bits: int,
    lut: np.ndarray,
    *,
    beam_width: int = 128,
    sweeps: int = 2,
    chunk_m: int = 1024,
) -> np.ndarray:
    """Jointly re-encode a cyclic seam window (tail K + head K steps) with fixed boundary bits.

    Tiles are processed in bounded chunks so a 4096x4096 layer (M=65,536 tiles) uses tens of MB
    of transient RAM instead of multi-GB beam tables. The caller's ``beam_width`` (safely capped
    at 128) drives the primary search; a bounded rescue search (<= 256 beams) is attempted only
    for tiles whose primary candidate fails the ``new_cost <= old_cost`` guard. A tile's
    transitions are overwritten only when the resulting cyclic-window cost does not increase.
    """
    m = tiles.shape[0]
    t_len = TILE_LEN
    mask = np.uint32((1 << state_bits) - 1)
    cum_bits = 0
    m_tail = 0
    while m_tail < t_len and cum_bits < state_bits:
        cum_bits += kts[m_tail]
        m_tail += 1
    k_win = min(t_len // 4, max(12, 2 * m_tail))
    f_term = k_win
    seq = [t % t_len for t in range(t_len - k_win, t_len)] + list(range(k_win))
    seq_len = len(seq)
    bw = max(1, min(int(beam_width), 128))
    rescue_bw = min(max(bw, 256), 256)
    out = np.empty_like(states, dtype=np.uint32)
    if m == 0:
        return out

    max_kt = max(kts)
    dseq_dtype = np.uint8 if max_kt <= 8 else np.uint32
    max_c = 1 << max_kt
    search_max = max(bw, rescue_bw)
    eff_chunk = max(
        1,
        min(
            int(chunk_m),
            1_000_000 // max(1, search_max * max(seq_len, max_c)),
        ),
    )

    def _beam_rows(
        t_rows: np.ndarray,
        st_rows: np.ndarray,
        ds_rows: np.ndarray,
        bw_sel: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cm = t_rows.shape[0]
        row_grid = np.arange(cm)[:, None]
        row_idx = np.arange(cm)
        start_state = st_rows[:, (t_len - k_win - 1) % t_len].copy()
        bs = start_state[:, None].copy()
        bc = np.zeros((cm, 1), dtype=np.float32)
        par = np.zeros((seq_len, cm, bw_sel), dtype=np.int16)
        hs = np.zeros((seq_len, cm, bw_sel), dtype=np.uint32)
        for si, t in enumerate(seq):
            kt = kts[t]
            c_len = 1 << kt
            ch = np.arange(c_len, dtype=np.uint32)
            b_cur = bs.shape[1]
            cst = ((bs[:, :, None] << np.uint32(kt)) | ch[None, None, :]) & mask
            diff = lut[cst] - t_rows[:, t : t + 1, None]
            cc = bc[:, :, None] + diff * diff
            fc = cc.reshape(cm, b_cur * c_len)
            fs = cst.reshape(cm, b_cur * c_len)
            kk = min(bw_sel, b_cur * c_len)
            if kk < b_cur * c_len:
                ti = np.argpartition(fc, kk - 1, axis=1)[:, :kk]
            else:
                ti = np.broadcast_to(np.arange(kk)[None, :], (cm, kk))
            bc = fc[row_grid, ti]
            bs = fs[row_grid, ti]
            par[si, :, :kk] = (ti // c_len).astype(np.int16)
            hs[si, :, :kk] = bs
        cost = np.zeros_like(bc)
        cs = bs.copy()
        for fj in range(f_term):
            t = (k_win + fj) % t_len
            kt = kts[t]
            dd = (
                ds_rows[t] & np.uint32((1 << kt) - 1)
            ).astype(np.uint32)[:, None]
            cs = ((cs << np.uint32(kt)) | dd) & mask
            diff = lut[cs] - t_rows[:, t : t + 1]
            cost += diff * diff
        new_cost = bc + cost
        cur = np.argmin(new_cost, axis=1)
        ws = np.zeros((seq_len, cm), dtype=np.uint32)
        cb = cur.copy()
        for si in range(seq_len - 1, -1, -1):
            ws[si] = hs[si, row_idx, cb]
            cb = par[si, row_idx, cb]

        old_cs = start_state.copy()
        old_cost = np.zeros(cm, dtype=np.float32)
        for t in seq:
            kt = kts[t]
            d_old = (
                ds_rows[t] & np.uint32((1 << kt) - 1)
            ).astype(np.uint32)
            old_cs = ((old_cs << np.uint32(kt)) | d_old) & mask
            diff = lut[old_cs] - t_rows[:, t]
            old_cost += diff * diff
        for fj in range(f_term):
            t = (k_win + fj) % t_len
            kt = kts[t]
            d_old = (
                ds_rows[t] & np.uint32((1 << kt) - 1)
            ).astype(np.uint32)
            old_cs = ((old_cs << np.uint32(kt)) | d_old) & mask
            diff = lut[old_cs] - t_rows[:, t]
            old_cost += diff * diff
        cand = np.empty((seq_len, cm), dtype=np.uint32)
        for si, t in enumerate(seq):
            kt = kts[t]
            cand[si] = ws[si] & np.uint32((1 << kt) - 1)
        return cand, new_cost[row_idx, cur], old_cost

    for lo in range(0, m, eff_chunk):
        hi = min(m, lo + eff_chunk)
        cm = hi - lo
        t_chunk = tiles[lo:hi]
        st_chunk = states[lo:hi].astype(np.uint32, copy=True)
        dseq = np.empty((t_len, cm), dtype=dseq_dtype)
        for t in range(t_len):
            kt = kts[t]
            dseq[t] = (st_chunk[:, t] & np.uint32((1 << kt) - 1)).astype(dseq_dtype)

        for _ in range(max(sweeps, 1)):
            cand, new_sel_cost, old_cost = _beam_rows(t_chunk, st_chunk, dseq, bw)
            keep = new_sel_cost <= old_cost
            upd_rows = np.nonzero(keep)[0]
            upd_cand = cand[:, keep]
            if rescue_bw > bw:
                bad = np.nonzero(~keep)[0]
                if bad.size:
                    cand2, new2, old2 = _beam_rows(
                        t_chunk[bad], st_chunk[bad], dseq[:, bad], rescue_bw
                    )
                    keep2 = new2 <= old2
                    if np.any(keep2):
                        upd_rows = np.concatenate([upd_rows, bad[keep2]])
                        upd_cand = np.concatenate(
                            [upd_cand, cand2[:, keep2]], axis=1
                        )
            if upd_rows.size:
                for si, t in enumerate(seq):
                    kt = kts[t]
                    bitmask = np.uint32((1 << kt) - 1)
                    dseq[t, upd_rows] = (upd_cand[si] & bitmask).astype(dseq_dtype)

            # Recompute circular-consistent states for this chunk from the updated transitions.
            cs = np.zeros(cm, dtype=np.uint32)
            for t in range(t_len):
                kt = kts[t]
                d = (dseq[t] & np.uint32((1 << kt) - 1)).astype(np.uint32)
                cs = ((cs << np.uint32(kt)) | d) & mask
            for t in range(t_len):
                kt = kts[t]
                d = (dseq[t] & np.uint32((1 << kt) - 1)).astype(np.uint32)
                cs = ((cs << np.uint32(kt)) | d) & mask
                st_chunk[:, t] = cs
        out[lo:hi] = st_chunk
    return out


def allocate_mckp_1_8_rates(
    layer_sensitivities: Dict[str, Tuple[int, float]],
    target_bpw: float,
    min_bpw: float = 2.0,
    max_bpw: float = 5.0,
) -> Dict[str, int]:
    """Greedy marginal-gain 1/8 bpw Bresenham MCKP allocator under exact parameter budget."""
    if not layer_sensitivities:
        return {}
    min_n16 = bpw_to_n16(min_bpw, snap_eighth=True)
    max_n16 = bpw_to_n16(max_bpw, snap_eighth=True)
    base_n16 = bpw_to_n16(target_bpw, snap_eighth=True)
    base_n16 = max(min_n16, min(max_n16, base_n16))

    total_params = sum(p for p, _ in layer_sensitivities.values())
    budget_bits = int(round(target_bpw * total_params))

    # Start everyone at min_n16, then greedily raise in +2 (1/8 bpw) steps by sensitivity * 2^(-2*bpw)
    alloc: Dict[str, int] = {k: min_n16 for k in layer_sensitivities}
    used_bits = sum((p * min_n16) // 16 for p, _ in layer_sensitivities.values())

    while True:
        best_k = None
        best_gain_per_bit = -1.0
        for k, (params, sens) in layer_sensitivities.items():
            cur_n16 = alloc[k]
            if cur_n16 + 2 > max_n16:
                continue
            delta_bits = (params * 2) // 16
            if used_bits + delta_bits > budget_bits:
                continue
            # Rate-distortion marginal reduction ~ sens * (2^(-2*R) - 2^(-2*(R+0.125))) / delta_bits
            r = cur_n16 / 16.0
            gain_per_bit = (sens * (2.0 ** (-2.0 * r))) / max(float(delta_bits), 1.0)
            if gain_per_bit > best_gain_per_bit:
                best_gain_per_bit = gain_per_bit
                best_k = k
        if best_k is None:
            break
        alloc[best_k] += 2
        used_bits += (layer_sensitivities[best_k][0] * 2) // 16
    return alloc


def _to_f64_array(val: Any) -> np.ndarray:
    """Convert numpy array or optional torch Tensor cleanly to float64 ndarray."""
    if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
        return np.asarray(val.detach().cpu().numpy(), dtype=np.float64)
    return np.asarray(val, dtype=np.float64)


def check_backward_fisher_dy_valid(
    dy_map: Optional[Dict[str, Any]],
    layer_names: List[str],
    *,
    dy_is_backward: bool = True,
) -> Tuple[bool, str]:
    """Fail-closed check that dy_map holds finite, non-negative, non-collapsed backward Fisher.

    Fail-closed invariant: rejects forward activation second moments E[y^2] (`dy_is_backward=False`).
    """
    if not dy_is_backward:
        return False, "dy_is_backward=False (forward E[y^2] rejected fail-closed)"
    if not dy_map:
        return False, "dy_map empty"
    for n in layer_names:
        if n not in dy_map or dy_map[n] is None:
            return False, f"dy_map missing key {n}"
        arr = _to_f64_array(dy_map[n])
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return False, f"dy_map[{n}] non-finite or empty"
        if float(np.min(arr)) < 0.0:
            return False, f"dy_map[{n}] has negative Fisher entries"
        if float(np.sum(arr)) <= 0.0:
            return False, f"dy_map[{n}] collapsed to all-zero"
        if float(np.max(arr)) == float(np.min(arr)):
            return False, f"dy_map[{n}] constant across channels (zero variance, rejected fail-closed)"
    return True, "ok"


def _build_frac_bpw_grid(step: float = 0.125, min_bpw: float = 1.5, max_bpw: float = 6.0) -> List[float]:
    n_lo = int(math.ceil(float(min_bpw) / float(step) - 1e-9))
    n_hi = int(math.floor(float(max_bpw) / float(step) + 1e-9))
    return [round(i * float(step), 6) for i in range(n_lo, max(n_lo, n_hi) + 1)]


def solve_kf_lagrangian_mckp_v1(
    layer_shapes: Dict[str, Tuple[int, int]],
    h_trace_or_map: Dict[str, Any],
    dy_map: Optional[Dict[str, Any]],
    target_bpw: float,
    *,
    weight_frob_sq_map: Optional[Dict[str, float]] = None,
    frac_grid_step: float = 0.125,
    frac_min_bpw: Optional[float] = None,
    frac_max_bpw: Optional[float] = None,
    dy_is_backward: bool = True,
    rd_slope_db_per_bpw: float = 5.8,
) -> Dict[str, Any]:
    """Exact Kronecker-Fisher trace-product Lagrangian sum-KL 1/8-bpw MCKP.

    Per-layer sensitivity:
      S_l = 0.5 * (||W_l||_F^2 / (N_l * K_l)) * Tr(D_{y,l}) * Tr(H_{x,l})
      D_l(k) = S_l * 10^(-rd_slope_db_per_bpw * k / 10)
    Safe floor at target_bpw=2.0: max(1.75, target_bpw - 0.5).
    Rejects non-backward Fisher cleanly (returns uniform_fallback with reason).
    """
    names = sorted(layer_shapes.keys())
    eff_min = float(max(1.75, float(target_bpw) - 0.5)) if frac_min_bpw is None else float(max(1.75, frac_min_bpw))
    eff_max = float(min(6.0, float(target_bpw) + 1.0)) if frac_max_bpw is None else float(min(6.0, frac_max_bpw))
    if eff_min > float(target_bpw):
        eff_min = float(max(1.5, float(target_bpw)))
    if eff_max < float(target_bpw):
        eff_max = float(min(6.0, float(target_bpw)))

    rungs = _build_frac_bpw_grid(step=frac_grid_step, min_bpw=eff_min, max_bpw=eff_max)
    k_unif = bpw_to_n16(float(target_bpw), snap_eighth=True) / 16.0
    k_unif = min(max(k_unif, rungs[0]), rungs[-1])
    if k_unif not in rungs:
        rungs = sorted(set(rungs + [k_unif]))

    n_params_map = {n: int(layer_shapes[n][0]) * int(layer_shapes[n][1]) for n in names}
    total_params = sum(n_params_map.values())
    budget_bits = float(target_bpw) * float(total_params)

    ok_dy, dy_reason = check_backward_fisher_dy_valid(dy_map, names, dy_is_backward=dy_is_backward)
    if not ok_dy or len(rungs) <= 1:
        return {
            "mode": "uniform_fallback",
            "fallback_reason": dy_reason if not ok_dy else "single_rung",
            "budget_bpw": float(target_bpw),
            "eff_bpw": float(k_unif),
            "trellis_bpw": float(k_unif),
            "ladder_used": [float(k_unif)],
            "n_groups": len(names),
            "frac_grid_step": float(frac_grid_step),
            "frac_min_bpw": float(eff_min),
            "frac_max_bpw": float(eff_max),
            "n_grid_rungs": len(rungs),
            "predicted_kl_ratio_vs_uniform": 1.0,
            "assignments": {f"{n}::g0": float(k_unif) for n in names},
            "layer_assignments": {n: float(k_unif) for n in names},
        }

    s_map: Dict[str, float] = {}
    for n in names:
        n_out, k_in = int(layer_shapes[n][0]), int(layer_shapes[n][1])
        h_obj = h_trace_or_map.get(n)
        if h_obj is None:
            tr_h = float(k_in)
        elif np.ndim(h_obj) == 0:
            tr_h = float(h_obj)
        else:
            hf = _to_f64_array(h_obj)
            tr_h = float(np.sum(np.diag(hf))) if hf.ndim == 2 else float(np.sum(hf))
        tr_h = max(tr_h, 1e-12)

        dy_arr = _to_f64_array(dy_map[n])  # type: ignore[index]
        tr_dy = max(float(np.sum(dy_arr)), 1e-30)

        if weight_frob_sq_map is not None and n in weight_frob_sq_map:
            w_mean_sq = max(float(weight_frob_sq_map[n]) / float(max(1, n_out * k_in)), 1e-12)
        else:
            w_mean_sq = 1.0 / float(max(1, k_in))
        s_map[n] = 0.5 * w_mean_sq * tr_dy * tr_h

    slope_exp = -float(rd_slope_db_per_bpw) / 10.0
    q_rungs = [10.0 ** (slope_exp * float(k)) for k in rungs]
    n_list = [n_params_map[n] for n in names]
    s_list = [s_map[n] for n in names]

    def _eval_lambda(lam: float) -> Tuple[List[int], float]:
        chosen: List[int] = []
        tot_b = 0.0
        for s_val, np_val in zip(s_list, n_list):
            best_j = 0
            best_obj = float("inf")
            for j, (k, qk) in enumerate(zip(rungs, q_rungs)):
                obj = s_val * qk + lam * float(np_val) * float(k)
                if obj < best_obj:
                    best_obj = obj
                    best_j = j
            chosen.append(best_j)
            tot_b += float(np_val) * float(rungs[best_j])
        return chosen, tot_b

    lo, hi = 0.0, 1.0
    for _ in range(80):
        _, tb = _eval_lambda(hi)
        if tb <= budget_bits:
            break
        hi *= 4.0
    for _ in range(72):
        mid = 0.5 * (lo + hi)
        _, tb = _eval_lambda(mid)
        if tb > budget_bits:
            lo = mid
        else:
            hi = mid

    chosen, tot_b = _eval_lambda(hi)

    # Greedy leftover budget polish by marginal (-delta_D / delta_bits)
    while True:
        best_i = -1
        best_gain = -1.0
        rem = budget_bits - tot_b
        for i, j in enumerate(chosen):
            if j + 1 >= len(rungs):
                continue
            dbits = float(n_list[i]) * float(rungs[j + 1] - rungs[j])
            if dbits <= rem + 1e-6:
                d_drop = s_list[i] * (q_rungs[j] - q_rungs[j + 1])
                ratio = d_drop / max(dbits, 1.0)
                if ratio > best_gain:
                    best_gain = ratio
                    best_i = i
        if best_i < 0:
            break
        j_old = chosen[best_i]
        chosen[best_i] = j_old + 1
        tot_b += float(n_list[best_i]) * float(rungs[j_old + 1] - rungs[j_old])

    unif_d = sum(s_val * (10.0 ** (slope_exp * float(k_unif))) for s_val in s_list)
    opt_d = sum(s_list[i] * q_rungs[chosen[i]] for i in range(len(names)))
    kl_ratio = opt_d / max(unif_d, 1e-300)
    trellis_bpw = tot_b / float(max(1, total_params))
    layer_assign = {names[i]: float(rungs[chosen[i]]) for i in range(len(names))}
    return {
        "mode": "kf_lagrangian_sum_kl_v1",
        "budget_bpw": float(target_bpw),
        "eff_bpw": float(trellis_bpw),
        "trellis_bpw": float(trellis_bpw),
        "ladder_used": sorted(set(layer_assign.values())),
        "n_groups": len(names),
        "frac_grid_step": float(frac_grid_step),
        "frac_min_bpw": float(eff_min),
        "frac_max_bpw": float(eff_max),
        "n_grid_rungs": len(rungs),
        "predicted_kl_ratio_vs_uniform": round(float(kl_ratio), 5),
        "assignments": {f"{n}::g0": k for n, k in layer_assign.items()},
        "layer_assignments": layer_assign,
    }


class _ProgressBar:
    """Minimal stderr-only progress bar (stdlib only, no new dependency).

    Redraws in place with ``\r``; writes nothing when disabled or ``total == 0``.
    ``advance(weight, label)`` adds ``weight`` (parameter count) to the done total.
    Shows elapsed time from the first draw; the ETA uses a 600s sliding-window
    rate and only appears after the second advance, otherwise ``eta --:--``.
    """

    WINDOW_S = 600.0

    def __init__(self, total: int, *, enabled: bool = True, width: int = 30) -> None:
        self.total = int(total)
        self.enabled = bool(enabled) and self.total > 0
        self.width = int(width)
        self.done = 0
        self._prev_len = 0
        self._start = time.perf_counter()
        self._samples: List[Tuple[float, int]] = [(self._start, 0)]
        self._advances = 0
        if self.enabled:
            self._draw("")

    @staticmethod
    def _fmt(seconds: float) -> str:
        s = int(round(max(seconds, 0.0)))
        return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"

    def _eta_text(self, now: float) -> str:
        if self.done >= self.total:
            return "0:00:00"
        if self._advances < 2:
            return "--:--"
        window = [s for s in self._samples if s[0] >= now - self.WINDOW_S]
        if len(window) < 2:
            return "--:--"
        t0, d0 = window[0]
        span = now - t0
        if span <= 0:
            return "--:--"
        rate = (self.done - d0) / span
        if rate <= 0:
            return "--:--"
        return self._fmt((self.total - self.done) / rate)

    def _draw(self, label: str) -> None:
        now = time.perf_counter()
        frac = min(max(self.done / self.total, 0.0), 1.0)
        filled = int(round(frac * self.width))
        bar = "#" * filled + "-" * (self.width - filled)
        text = (
            f"{label} [{bar}] {frac * 100:.0f}% "
            f"| elapsed {self._fmt(now - self._start)} | eta {self._eta_text(now)} "
            f"| ({self.done}/{self.total})"
        )
        if len(text) < self._prev_len:
            text = text.ljust(self._prev_len)
        self._prev_len = len(text)
        sys.stderr.write("\r" + text)
        sys.stderr.flush()

    def advance(self, weight: int, label: str = "") -> None:
        if self.enabled:
            self.done += int(weight)
            self._advances += 1
            self._samples.append((time.perf_counter(), self.done))
            self._draw(label)

    def close(self) -> None:
        if self.enabled:
            sys.stderr.write("\n")
            sys.stderr.flush()
            self.enabled = False


@dataclass
class QuantizedLinearResult:
    prefix: str
    header: np.ndarray
    packed: np.ndarray
    suh: np.ndarray
    svh: np.ndarray
    s_row: Optional[np.ndarray]
    g_scale: np.ndarray
    sqnr_db: float
    eff_bpw: float
    n16: int
    recon_f32: np.ndarray
    used_fp16_sq: bool = False
    suh_mode: str = "bit1"


def quantize_linear_matrix(
    weight_f32: np.ndarray,
    prefix: str,
    *,
    n16: int = 48,
    state_bits: int = 16,
    hadamard_dim: int = 128,
    use_lever_f: bool = True,
    use_fp16_sq: bool = False,
    in_scales: Optional[np.ndarray] = None,
    suh_mode: str = "auto",
    post_heal: bool = True,
    fold_zero_bytes: bool = True,
    moe_4k_slab: bool = False,
    seed: int = 42,
) -> QuantizedLinearResult:
    """Quantize a single [N, K] linear weight matrix into canonical KRQ1 tensors."""
    w = np.asarray(weight_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"{prefix}: expected 2D matrix, got shape {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{prefix}: non-finite (NaN/Inf) weights rejected fail-closed")
    n_out, k_in = w.shape
    h_in = hadamard_dim if (k_in >= hadamard_dim and hadamard_dim in (16, 128)) else 16
    h_out = hadamard_dim if (n_out >= hadamard_dim and hadamard_dim in (16, 128)) else 16
    n_pad = _pad_dim(n_out, h_out)
    k_pad = _pad_dim(k_in, max(TILE_LEN, h_in))

    w_pad = np.zeros((n_pad, k_pad), dtype=np.float32)
    w_pad[:n_out, :k_in] = w

    if use_fp16_sq:
        raise ValueError(
            "use_fp16_sq=True is disabled by default "
            "(double-scaled FP16 SmoothQuant regressed SQNR by -4..-6 dB). "
            "Use clean fp16_inscale (in_scales=...) or bit-1 Rademacher suh."
        )

    eff_suh_mode = suh_mode
    if eff_suh_mode == "auto":
        eff_suh_mode = "fp16_inscale" if in_scales is not None else "bit1"
    if eff_suh_mode not in ("bit1", "fp16_inscale"):
        raise ValueError(f"Unsupported suh_mode={eff_suh_mode!r}; expected 'bit1' or 'fp16_inscale'")

    if eff_suh_mode == "fp16_inscale":
        if in_scales is not None:
            sc_arr = np.asarray(in_scales, dtype=np.float32).reshape(-1)
            if sc_arr.shape[0] < k_in:
                raise ValueError(f"{prefix}: in_scales len {sc_arr.shape[0]} < k_in {k_in}")
            sc_in = sc_arr[:k_in]
            if not np.all(np.isfinite(sc_in)):
                raise ValueError(f"{prefix}: non-finite in_scales rejected fail-closed")
            if np.any(sc_in <= 0.0):
                raise ValueError(f"{prefix}: non-positive in_scales rejected fail-closed")
            # Clamp to FP16-safe positive bounds so suh_f16 and its reciprocal stay normal FP16
            # (in_scales <= 2^14 guarantees 1 / in_scales >= 2^-14, never subnormal/FTZ).
            in_sc_pad = np.ones(k_pad, dtype=np.float32)
            in_sc_pad[:k_in] = np.clip(
                sc_in, np.float32(_FP16_MIN_NORMAL), np.float32(_FP16_INSCALE_MAX)
            )
        else:
            in_sc_pad = np.ones(k_pad, dtype=np.float32)

        # Round suh magnitude to FP16 FIRST, verify finite/non-zero, then reconstruct the exact
        # FP16-rounded disk scales in_scales_eff = 1 / |f16(suh)| before quantization.
        suh_abs_f16 = (np.float32(1.0) / in_sc_pad).astype(np.float16)
        if not np.all(np.isfinite(suh_abs_f16)):
            raise ValueError(f"{prefix}: FP16 suh overflow (channels out of FP16-safe range)")
        suh_abs_f32 = suh_abs_f16.astype(np.float32)
        if np.any(suh_abs_f32 <= 0.0):
            raise ValueError(f"{prefix}: FP16 suh underflowed to zero")
        in_scales_eff = (np.float32(1.0) / suh_abs_f32).astype(np.float32)
        if not np.all(np.isfinite(in_scales_eff)):
            raise ValueError(f"{prefix}: non-finite reconstructed in_scales")
        w_scaled = w_pad * in_scales_eff[None, :]

        if use_lever_f:
            suh_signs, _ = lever_f_sign_refinement(w_scaled, h_in=h_in, h_out=h_out, seed=seed)
        else:
            suh_signs = np.ones(k_pad, dtype=np.float32)

        suh_f16 = (suh_signs * suh_abs_f32).astype(np.float16)
        if not np.all(np.isfinite(suh_f16)):
            raise ValueError(f"{prefix}: FP16 suh overflow")
        suh_eff = suh_f16.astype(np.float32)
        if np.any(suh_eff == 0.0):
            raise ValueError(f"{prefix}: FP16 suh underflowed to zero")
    else:
        if use_lever_f:
            suh_signs, _ = lever_f_sign_refinement(w_pad, h_in=h_in, h_out=h_out, seed=seed)
        else:
            suh_signs = np.ones(k_pad, dtype=np.float32)
        w_scaled = w_pad
        suh_f16 = None
        suh_eff = suh_signs

    # Normative encoder rotation: svh normalizes rows BEFORE H_out, matching decoder
    # W_hat = diag(svh) @ H_out @ W_q @ H_in @ diag(suh).
    w_norm, svh_f16, svh_f32 = _rotate_and_normalize(
        w_scaled, suh_signs, h_in=h_in, h_out=h_out
    )

    tiles_per_row = k_pad // TILE_LEN
    packed, recon_norm = quantize_tiles_trellis(
        w_norm.reshape(n_pad * tiles_per_row, TILE_LEN),
        n16=n16,
        state_bits=state_bits,
        n_passes=2,
    )
    # Inverse decoder reconstruction: W_hat = diag(svh) H_out W_q H_in diag(suh_eff).
    w_hat_pad = fwht_blocks_f32(recon_norm.reshape(n_pad, k_pad).T, h_out).T
    w_hat_pad = w_hat_pad * svh_f32[:, None]
    w_hat_pad = fwht_blocks_f32(w_hat_pad, h_in) * suh_eff[None, :]

    # Post-heal closed-form row output matching + optional +0 B fold into svh
    s_row_out: Optional[np.ndarray] = None
    flags = (FLAG_USE_H128_OUT if h_out == 128 else 0) | FLAG_HAS_G_SCALE | FLAG_ZEROSLM_3600
    if use_lever_f:
        flags |= FLAG_LEVER_F_OPT
    if (n16 % 16) != 0:
        flags |= FLAG_FRAC_BRESENHAM
    if eff_suh_mode == "fp16_inscale":
        # Canonical v1.0 invariant: FLAG_SUH_IS_FP16 (bit 10) set, FLAG_USED_FP16_SQ (bit 0) clear.
        flags |= FLAG_SUH_IS_FP16
    if moe_4k_slab:
        flags |= FLAG_MOE_4K_SLAB

    g_scale = np.array([1.0], dtype=np.float32)
    if post_heal:
        num = np.sum(w_pad[:n_out, :k_in] * w_hat_pad[:n_out, :k_in], axis=1)
        den = np.sum(w_hat_pad[:n_out, :k_in] * w_hat_pad[:n_out, :k_in], axis=1) + 1e-12
        s_row = np.clip(num / den, 0.5, 2.0).astype(np.float32)
        if fold_zero_bytes:
            # s_row and svh are both post-H_out output-row diagonals and commute; fold per row.
            s_row_full = np.ones(n_pad, dtype=np.float32)
            s_row_full[:n_out] = s_row
            svh_folded_f16 = (svh_f32 * s_row_full).astype(np.float16)
            if not np.all(np.isfinite(svh_folded_f16)):
                raise ValueError(f"{prefix}: folded svh FP16 overflow")
            svh_folded_f32 = svh_folded_f16.astype(np.float32)
            if np.any(svh_folded_f32 <= 0.0):
                raise ValueError(f"{prefix}: folded svh FP16 underflow")
            w_hat_pad = w_hat_pad * (svh_folded_f32 / svh_f32)[:, None]
            svh_f16 = svh_folded_f16
            svh_f32 = svh_folded_f32
        else:
            s_row_out = s_row
            flags |= FLAG_HAS_S_ROW
            w_hat_pad[:n_out, :k_in] *= s_row[:, None]

    if not np.all(np.isfinite(w_hat_pad)):
        raise ValueError(f"{prefix}: non-finite reconstructed weight")
    err = w - w_hat_pad[:n_out, :k_in]
    sig_pow = float(np.mean(w * w)) + 1e-12
    err_pow = float(np.mean(err * err)) + 1e-12
    if not (math.isfinite(sig_pow) and math.isfinite(err_pow) and err_pow > 0.0):
        raise ValueError(f"{prefix}: non-finite SQNR accumulation")
    sqnr_db = 10.0 * math.log10(sig_pow / err_pow)

    cb_id = CB_TRELLIS_B18 if state_bits == 18 else CB_TRELLIS_B16
    header = build_header(
        n_out=n_out,
        k_in=k_in,
        n_pad=n_pad,
        k_pad=k_pad,
        state_bits=state_bits,
        n16=n16,
        flags=flags,
        codebook_id=cb_id,
    )
    suh_out = suh_f16.view(np.uint16) if suh_f16 is not None else pack_bit1_signs(suh_signs)
    svh_u16 = svh_f16.view(np.uint16)

    meta_bytes = header.nbytes + suh_out.nbytes + svh_u16.nbytes + g_scale.nbytes
    if s_row_out is not None:
        meta_bytes += s_row_out.nbytes
    total_bytes = packed.nbytes + meta_bytes
    eff_bpw = (total_bytes * 8.0) / float(n_out * k_in)

    return QuantizedLinearResult(
        prefix=prefix,
        header=header,
        packed=packed,
        suh=suh_out,
        svh=svh_u16,
        s_row=s_row_out,
        g_scale=g_scale,
        sqnr_db=sqnr_db,
        eff_bpw=eff_bpw,
        n16=n16,
        recon_f32=w_hat_pad[:n_out, :k_in],
        used_fp16_sq=False,
        suh_mode=eff_suh_mode,
    )


def quantize_zipf_matrix(
    weight_f32: np.ndarray,
    prefix: str,
    *,
    tier_n16s: Tuple[int, ...] = (96, 80, 64, 48),
    tier_fracs: Tuple[float, ...] = (0.05, 0.15, 0.30, 0.50),
    tied_embed_lmhead: bool = True,
    hadamard_dim: int = 128,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Quantize a [V, K] vocabulary/lm_head matrix using Zipf-MCKP into canonical KRZ1 tensors."""
    w = np.asarray(weight_f32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"{prefix}: expected 2D matrix, got shape {w.shape}")
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{prefix}: non-finite (NaN/Inf) weights rejected fail-closed")
    vocab_rows, k_in = w.shape
    h_dim = hadamard_dim if (k_in >= hadamard_dim and hadamard_dim in (16, 128)) else 16
    k_pad = _pad_dim(k_in, max(TILE_LEN, h_dim))
    tiles_per_row = k_pad // TILE_LEN

    w_pad = np.zeros((vocab_rows, k_pad), dtype=np.float32)
    w_pad[:, :k_in] = w

    rng = np.random.default_rng(seed)
    suh_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=k_pad)
    w_rot = fwht_blocks_f32(w_pad * suh_signs[None, :], h_dim)

    row_rms = np.sqrt(np.mean(w_rot * w_rot, axis=1)).astype(np.float32)
    if not np.all(np.isfinite(row_rms)):
        raise ValueError(f"{prefix}: non-finite Zipf row RMS")
    row_rms = np.clip(row_rms, np.float32(_FP16_MIN_NORMAL), np.float32(_FP16_MAX))
    row_scales = row_rms.astype(np.float16)
    if not np.all(np.isfinite(row_scales)) or np.any(row_scales.astype(np.float32) <= 0.0):
        raise ValueError(f"{prefix}: invalid FP16 Zipf row scales")
    w_norm = w_rot / row_scales.astype(np.float32)[:, None]

    # Assign Zipf tiers by token rank (proxy for Zipf frequency when no corpus histogram provided)
    num_tiers = len(tier_n16s)
    tier_ids = np.full(vocab_rows, num_tiers - 1, dtype=np.uint8)
    cursor = 0
    for tid, frac in enumerate(tier_fracs):
        cnt = int(round(vocab_rows * frac)) if tid < num_tiers - 1 else (vocab_rows - cursor)
        end = min(vocab_rows, cursor + cnt)
        tier_ids[cursor:end] = tid
        cursor = end

    tensors: Dict[str, np.ndarray] = {}
    tier_offsets = np.zeros(num_tiers + 1, dtype=np.uint32)
    total_payload_bytes = 0
    cum_rows = 0
    for tid, n16 in enumerate(tier_n16s):
        rows = np.nonzero(tier_ids == tid)[0]
        cum_rows += int(rows.size)
        tier_offsets[tid + 1] = cum_rows
        if rows.size == 0:
            continue
        sub = w_norm[rows].reshape(rows.size * tiles_per_row, TILE_LEN)
        packed, _ = quantize_tiles_trellis(sub, n16=n16, state_bits=16, n_passes=2)
        tensors[f"{prefix}.tier_{tid}.payload"] = packed
        total_payload_bytes += packed.nbytes

    n_blocks = (vocab_rows + ZIPF_BLOCK_ROWS - 1) // ZIPF_BLOCK_ROWS
    block_prefix = np.zeros((n_blocks, num_tiers), dtype=np.uint32)
    running = np.zeros(num_tiers, dtype=np.uint32)
    for b in range(n_blocks):
        block_prefix[b] = running
        seg = tier_ids[b * ZIPF_BLOCK_ROWS : min(vocab_rows, (b + 1) * ZIPF_BLOCK_ROWS)]
        for tid in range(num_tiers):
            running[tid] += int(np.sum(seg == tid))

    z_flags = ZFLAG_BIT1_SUH | ZFLAG_ZEROSLM_3600 | KRZ1_FLAG_REAL_TRELLIS
    if tied_embed_lmhead:
        z_flags |= ZFLAG_TIED_EMBED_LMH
    if num_tiers <= 16:
        z_flags |= ZFLAG_ROW_TIER_NIBBLE4
        row_tier_packed = pack_row_tiers_nibble4(tier_ids)
    else:
        row_tier_packed = tier_ids

    total_tiles = vocab_rows * tiles_per_row
    header = build_zipf_header(
        vocab_rows=vocab_rows,
        k_in=k_in,
        k_pad=k_pad,
        num_tiers=num_tiers,
        state_bits=16,
        z_flags=z_flags,
        total_payload_bytes=total_payload_bytes,
        total_tiles=total_tiles,
    )
    tensors[f"{prefix}.header"] = header
    tensors[f"{prefix}.tier_bpw_n16"] = np.array(tier_n16s, dtype=np.uint16)
    tensors[f"{prefix}.tier_offsets"] = tier_offsets
    tensors[f"{prefix}.row_tier"] = row_tier_packed
    tensors[f"{prefix}.row_tier_block_prefix"] = block_prefix
    tensors[f"{prefix}.row_scale"] = row_scales.view(np.uint16)
    tensors[f"{prefix}.suh"] = pack_bit1_signs(suh_signs)

    total_bytes = sum(arr.nbytes for arr in tensors.values())
    meta = {
        "prefix": prefix,
        "vocab_rows": vocab_rows,
        "k_in": k_in,
        "k_pad": k_pad,
        "tier_bpws": [n / 16.0 for n in tier_n16s],
        "payload_bytes": total_payload_bytes,
        "total_bytes": total_bytes,
        "eff_bpw": round((total_bytes * 8.0) / float(vocab_rows * k_in), 6),
    }
    return tensors, meta


def verify_checkpoint_0ulp(
    safetensors_path: str | Path,
    allow_legacy_compat: bool = True,
) -> Dict[str, Any]:
    """Read back a KroQ safetensors file strictly from disk and verify fail-closed headers & unpack."""
    tensors = load_safetensors_file(safetensors_path)
    header_keys = sorted(k for k in tensors if k.endswith(".header"))
    if not header_keys:
        raise ValueError(f"{safetensors_path}: no KroQ .header tensors found")
    if not allow_legacy_compat:
        bad_gproj = [k for k in tensors if ".self_attn.g_proj." in k]
        if bad_gproj:
            raise ValueError(
                f"{safetensors_path}: non-canonical self_attn.g_proj keys rejected "
                f"(expected canonical self_attn.gate_proj): {bad_gproj[:3]}"
            )

    linear_checked = 0
    zipf_checked = 0
    total_params = 0
    total_bytes = sum(arr.nbytes for arr in tensors.values())

    for hk in header_keys:
        raw = tensors[hk]
        if raw.dtype != np.uint32 or raw.size != 12 or raw.ndim != 1:
            raise ValueError(
                f"{hk}: fail-closed header must be 1-D uint32[12] (48 B), "
                f"got dtype={raw.dtype} shape={raw.shape}"
            )
        prefix = hk[: -len(".header")]
        magic = int(raw.reshape(-1)[0])
        if magic in (0x315A524B, 0x58455A34):
            zh = parse_zipf_header(raw, allow_legacy_compat=allow_legacy_compat)
            if not allow_legacy_compat and (zh.z_flags & ~0x3F):
                raise ValueError(f"{prefix}: reserved KRZ1 z_flags bits set in 0x{zh.z_flags:08X}")
            # Mandatory KRZ1 companion tensors.
            for suffix in (
                "tier_bpw_n16",
                "tier_offsets",
                "row_tier",
                "row_tier_block_prefix",
                "row_scale",
                "suh",
            ):
                if f"{prefix}.{suffix}" not in tensors:
                    raise ValueError(f"{prefix}: missing required KRZ1 tensor .{suffix}")
            tier_bpw = tensors[f"{prefix}.tier_bpw_n16"]
            if tier_bpw.dtype != np.uint16 or tier_bpw.shape != (zh.num_tiers,):
                raise ValueError(
                    f"{prefix}.tier_bpw_n16: expected uint16[{zh.num_tiers}], "
                    f"got {tier_bpw.dtype} {tier_bpw.shape}"
                )
            tier_n16s = np.array([validate_n16(int(v)) for v in tier_bpw], dtype=np.int64)
            tier_offsets = validate_zipf_tier_offsets(
                tensors[f"{prefix}.tier_offsets"], zh.num_tiers, zh.vocab_rows
            )
            rt = tensors[f"{prefix}.row_tier"]
            tier_ids = (
                unpack_row_tiers_nibble4(rt, zh.vocab_rows)
                if (zh.z_flags & ZFLAG_ROW_TIER_NIBBLE4)
                else rt.reshape(-1)[: zh.vocab_rows]
            )
            # Validate row_tier_block_prefix shape, dtype, OOB and mathematical consistency.
            bp_key = f"{prefix}.row_tier_block_prefix"
            bp = tensors[bp_key]
            expect_bp_shape = (zipf_num_blocks(zh.vocab_rows), zh.num_tiers)
            if bp.shape != expect_bp_shape or bp.dtype != np.uint32:
                raise ValueError(
                    f"{bp_key}: expected uint32{expect_bp_shape}, got {bp.dtype} {bp.shape}"
                )
            if np.any(bp > zh.vocab_rows):
                raise ValueError(f"{bp_key}: out-of-bounds row_tier_block_prefix entry > vocab_rows")
            exp_bp = np.zeros(expect_bp_shape, dtype=np.uint32)
            running = np.zeros(zh.num_tiers, dtype=np.uint64)
            for b in range(expect_bp_shape[0]):
                exp_bp[b] = running.astype(np.uint32)
                seg = tier_ids[b * ZIPF_BLOCK_ROWS : min(zh.vocab_rows, (b + 1) * ZIPF_BLOCK_ROWS)]
                for tid in range(zh.num_tiers):
                    running[tid] += int(np.sum(seg == tid))
            if not np.array_equal(bp, exp_bp):
                raise ValueError(f"{bp_key}: contents do not match row_tier block prefix counts")
            # Validate row_scale, suh, tier payload presence/sizes, and total_payload_bytes.
            rs = tensors[f"{prefix}.row_scale"]
            if rs.dtype != np.uint16 or rs.size != zh.vocab_rows:
                raise ValueError(
                    f"{prefix}.row_scale: expected uint16[{zh.vocab_rows}], got {rs.dtype} {rs.shape}"
                )
            rs_f32 = rs.view(np.float16).astype(np.float32)
            if not np.all(np.isfinite(rs_f32)) or np.any(rs_f32 <= 0.0):
                raise ValueError(f"{prefix}.row_scale: non-finite or non-positive FP16 scale")
            suh_arr = tensors[f"{prefix}.suh"]
            if suh_arr.itemsize != 1 or suh_arr.size != zh.k_pad // 8:
                raise ValueError(
                    f"{prefix}.suh: expected bit-1 uint8[{zh.k_pad // 8}], "
                    f"got {suh_arr.dtype} {suh_arr.shape}"
                )
            tiles_per_row = zh.k_pad // TILE_LEN
            expected_total_payload = 0
            for tid, n16 in enumerate(tier_n16s.tolist()):
                cnt = int(np.sum(tier_ids == tid))
                span = int(tier_offsets[tid + 1]) - int(tier_offsets[tid])
                if cnt != span:
                    raise ValueError(
                        f"{prefix}.tier_offsets[{tid}]: row span {span} != row_tier count {cnt}"
                    )
                expected_words = cnt * tiles_per_row * total_words_n16(n16)
                pk = f"{prefix}.tier_{tid}.payload"
                if expected_words == 0:
                    if pk in tensors and tensors[pk].size != 0:
                        raise ValueError(f"{pk}: non-empty payload for empty tier")
                    continue
                if pk not in tensors:
                    raise ValueError(f"{prefix}: missing required KRZ1 tier payload .tier_{tid}.payload")
                payload = tensors[pk]
                if payload.dtype != np.uint16:
                    raise ValueError(f"{pk}: expected uint16 payload, got dtype {payload.dtype}")
                if payload.size != expected_words:
                    raise ValueError(f"{pk}: size {payload.size} != expected {expected_words}")
                expected_total_payload += payload.nbytes
                unp = unpack_batch_n16(payload, state_bits=zh.state_bits, n16=n16)
                if not np.all(np.isfinite(unp["f32"])):
                    raise ValueError(f"{pk}: non-finite decoded weight")
                # Re-pack roundtrip check (0-ULP bit exact)
                rt_packed = pack_tiles_n16(unp["states"], n16)
                if not np.array_equal(rt_packed.reshape(-1), payload.reshape(-1)):
                    raise ValueError(f"{pk}: 0-ULP circular repack mismatch")
            if int(zh.total_payload_bytes) != int(expected_total_payload):
                raise ValueError(
                    f"{prefix}: KRZ1 header total_payload_bytes={zh.total_payload_bytes} "
                    f"!= actual tier payload bytes {expected_total_payload}"
                )
            total_params += zh.vocab_rows * zh.k_in
            zipf_checked += 1
        else:
            hdr = parse_header(raw, allow_legacy_compat=allow_legacy_compat)
            if not allow_legacy_compat and (hdr.flags & FLAG_USED_FP16_SQ):
                raise ValueError(
                    f"{prefix}: strict mode rejects legacy FLAG_USED_FP16_SQ (bit 0); "
                    "canonical v1.0 writes FLAG_SUH_IS_FP16 (bit 10)"
                )
            pk = next(
                (f"{prefix}{suf}" for suf in (".stream", ".packed", ".trellis") if f"{prefix}{suf}" in tensors),
                None,
            )
            if pk is None:
                raise ValueError(f"{prefix}: missing payload tensor (.stream / .packed / .trellis)")
            # Mandatory companion tensors: .suh (aliases accepted), .svh, .g_scale (flag-gated), .s_row (flag-gated).
            suh_key = None
            for suffix in (".suh", ".suh_f16", ".suh_bit1"):
                if f"{prefix}{suffix}" in tensors:
                    suh_key = f"{prefix}{suffix}"
                    break
            if suh_key is None:
                raise ValueError(f"{prefix}: missing required companion tensor .suh")
            suh_arr = tensors[suh_key]
            if hdr.suh_is_fp16:
                if suh_arr.dtype != np.uint16 or suh_arr.size != hdr.k_pad:
                    raise ValueError(
                        f"{suh_key}: FP16 suh expected uint16[{hdr.k_pad}], "
                        f"got {suh_arr.dtype} {suh_arr.shape}"
                    )
                suh_f32 = suh_arr.view(np.float16).astype(np.float32)
                if not np.all(np.isfinite(suh_f32)) or np.any(suh_f32 == 0.0):
                    raise ValueError(f"{suh_key}: non-finite or zero FP16 suh scale")
            else:
                if suh_arr.itemsize != 1 or suh_arr.size != hdr.k_pad // 8:
                    raise ValueError(
                        f"{suh_key}: bit-1 suh expected {hdr.k_pad // 8}x1B, "
                        f"got {suh_arr.shape} {suh_arr.dtype}"
                    )
            svh_key = f"{prefix}.svh"
            if svh_key not in tensors:
                raise ValueError(f"{prefix}: missing required companion tensor .svh")
            svh_arr = tensors[svh_key]
            if svh_arr.dtype != np.uint16 or svh_arr.size != hdr.n_pad:
                raise ValueError(
                    f"{svh_key}: expected uint16[{hdr.n_pad}], got {svh_arr.dtype} {svh_arr.shape}"
                )
            svh_f32 = svh_arr.view(np.float16).astype(np.float32)
            if not np.all(np.isfinite(svh_f32)) or np.any(svh_f32 <= 0.0):
                raise ValueError(f"{svh_key}: non-finite or non-positive FP16 scale")
            if hdr.flags & FLAG_HAS_G_SCALE:
                gk = f"{prefix}.g_scale"
                if gk not in tensors:
                    raise ValueError(f"{prefix}: FLAG_HAS_G_SCALE set but companion tensor .g_scale missing")
                g_arr = tensors[gk]
                if g_arr.size != 1 or g_arr.dtype != np.float32:
                    raise ValueError(f"{gk}: expected float32[1], got {g_arr.dtype} {g_arr.shape}")
                if not np.all(np.isfinite(g_arr)):
                    raise ValueError(f"{gk}: non-finite g_scale")
            if hdr.flags & FLAG_HAS_S_ROW:
                sk = f"{prefix}.s_row"
                if sk not in tensors:
                    raise ValueError(f"{prefix}: FLAG_HAS_S_ROW set but companion tensor .s_row missing")
                s_arr = tensors[sk]
                if s_arr.dtype != np.float32 or s_arr.size != hdr.n_out:
                    raise ValueError(
                        f"{sk}: expected float32[{hdr.n_out}], got {s_arr.dtype} {s_arr.shape}"
                    )
                if not np.all(np.isfinite(s_arr)):
                    raise ValueError(f"{sk}: non-finite s_row")
            payload = tensors[pk]
            if payload.dtype != np.uint16:
                raise ValueError(f"{pk}: expected uint16 payload, got dtype {payload.dtype}")
            if payload.size != hdr.n_tiles * hdr.words_per_tile:
                raise ValueError(
                    f"{pk}: truncated/mismatched payload size {payload.size} != "
                    f"{hdr.n_tiles * hdr.words_per_tile} words"
                )
            if payload.nbytes != hdr.payload_bytes:
                raise ValueError(f"{pk}: nbytes {payload.nbytes} != header {hdr.payload_bytes}")
            unp = unpack_batch_n16(payload, state_bits=hdr.state_bits, n16=hdr.n_sixteenths)
            if not np.all(np.isfinite(unp["f32"])):
                raise ValueError(f"{pk}: non-finite decoded weight")
            if np.any(unp["i8_3600"] < -127) or np.any(unp["i8_3600"] > 127):
                raise ValueError(f"{pk}: 0x3600 int8 out of [-127, 127]")
            rt_packed = pack_tiles_n16(unp["states"], hdr.n_sixteenths)
            if not np.array_equal(rt_packed.reshape(-1), payload.reshape(-1)):
                raise ValueError(f"{pk}: 0-ULP circular repack mismatch")
            total_params += hdr.n_out * hdr.k_in
            linear_checked += 1

    eff_bpw = (total_bytes * 8.0) / max(total_params, 1)
    return {
        "path": str(safetensors_path),
        "linear_layers": linear_checked,
        "zipf_tables": zipf_checked,
        "total_params": total_params,
        "total_bytes": total_bytes,
        "eff_bpw": round(eff_bpw, 6),
        "roundtrip_0ulp": True,
    }


def quantize_safetensors_checkpoint(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    tier: str = "3.0",
    bpw: Optional[float] = None,
    state_bits: Optional[int] = None,
    hadamard_dim: Optional[int] = None,
    use_lever_f: bool = True,
    use_fp16_sq: bool = False,
    suh_mode: str = "auto",
    h_map: Optional[Dict[str, Any]] = None,
    dy_map: Optional[Dict[str, Any]] = None,
    dy_is_backward: bool = True,
    zipf_mckp: Optional[bool] = None,
    post_heal: bool = True,
    fold_zero_bytes: bool = True,
    moe_4k_slab: Optional[bool] = None,
    verify_0ulp: bool = True,
    dry_run: bool = False,
    progress: bool = False,
) -> Dict[str, Any]:
    """Quantize a local safetensors checkpoint into KroQ v1.0 (KRQ1/KRZ1) format.

    Inspects safetensors headers first so ``dry_run=True`` is strictly metadata-only (zero tensor
    payload I/O), loads only quantized tensors on demand, and streams passthrough tensors in their
    original safetensors dtype/bytes (preserving BF16/FP8 with zero FP32 bloat).
    """
    preset = TIERS[tier]
    target_bpw = float(bpw if bpw is not None else preset["bpw"])
    sb = int(state_bits if state_bits is not None else preset["state_bits"])
    h_dim = int(hadamard_dim if hadamard_dim is not None else preset["hadamard"])
    use_zipf = bool(preset["zipf_mckp"] if zipf_mckp is None else zipf_mckp)
    use_moe4k = bool(preset["moe_4k_slab"] if moe_4k_slab is None else moe_4k_slab)

    if use_fp16_sq:
        raise ValueError(
            "use_fp16_sq=True is disabled; use clean fp16_inscale or bit1 suh."
        )

    in_path = Path(input_path)
    st_files = [in_path] if in_path.is_file() else sorted(in_path.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found at {in_path}")

    # Metadata-only header pass: never decodes tensor payloads into RAM during inspection / dry_run.
    tensor_index: Dict[str, Tuple[Path, Dict[str, Any], int]] = {}
    for sf in st_files:
        meta, data_offset = read_safetensors_header(sf)
        for key, entry in meta.items():
            if key == "__metadata__":
                continue
            if not isinstance(entry, dict) or "dtype" not in entry or "shape" not in entry:
                raise ValueError(f"{sf}: malformed safetensors entry for {key!r}")
            tensor_index[key] = (sf, entry, data_offset)

    linear_keys: List[str] = []
    vocab_keys: List[str] = []
    passthrough_keys: List[str] = []
    linear_params = 0
    vocab_params = 0
    passthrough_params = 0
    passthrough_original_bytes = 0

    for k in sorted(tensor_index.keys()):
        _sf, entry, _off = tensor_index[k]
        shape = tuple(int(d) for d in entry["shape"])
        n_elem = int(np.prod(shape, dtype=np.int64)) if shape else 1
        start, end = entry["data_offsets"]
        nbytes = int(end - start)
        if len(shape) == 2 and ("embed" in k or "lm_head" in k):
            vocab_keys.append(k)
            vocab_params += n_elem
        elif len(shape) == 2 and min(shape) >= 16 and shape[1] >= 16:
            linear_keys.append(k)
            linear_params += n_elem
        else:
            passthrough_keys.append(k)
            passthrough_params += n_elem
            passthrough_original_bytes += nbytes

    # Normalize legacy self_attn.g_proj -> self_attn.gate_proj & suppress duplicates.
    canonical_name_map: Dict[str, str] = {}
    replaced_passthrough: set[str] = set()
    best_key_for_canon: Dict[str, str] = {}
    for k in linear_keys:
        canon_k = normalize_canonical_layer_name(k, tensor_index.keys())
        canonical_name_map[k] = canon_k
        if canon_k != k:
            replaced_passthrough.add(canon_k)
        # Prefer the canonical key itself when both g_proj and gate_proj exist
        # (alphabetical order alone would otherwise keep legacy g_proj first).
        if canon_k not in best_key_for_canon or k == canon_k:
            best_key_for_canon[canon_k] = k
    passthrough_keys = [k for k in passthrough_keys if k not in replaced_passthrough]
    linear_keys = [best_key_for_canon[ck] for ck in sorted(best_key_for_canon.keys())]

    def _load_one(k: str) -> np.ndarray:
        sf, entry, data_offset = tensor_index[k]
        return load_safetensors_tensor(sf, k, entry, data_offset)

    def _phase(msg: str) -> None:
        if progress:
            print(f"[kroq] {msg}", file=sys.stderr, flush=True)

    _phase(f"allocating rates (MCKP, tier={tier})...")

    # Use exact Kronecker-Fisher Lagrangian sum-KL MCKP when backward Fisher is supplied.
    mckp_mode = "proxy_var_mckp_1_8"
    if linear_keys and dy_map is not None:
        if not dy_is_backward:
            raise ValueError(
                "dy_is_backward=False rejected fail-closed (forward E[y^2] forbidden)"
            )
        layer_shapes = {
            k: (int(tensor_index[k][1]["shape"][0]), int(tensor_index[k][1]["shape"][1]))
            for k in linear_keys
        }
        w_frob = (
            None
            if dry_run
            else {k: float(np.sum(np.square(_load_one(k).astype(np.float64)))) for k in linear_keys}
        )
        h_arg = h_map if h_map is not None else {}
        kf_plan = solve_kf_lagrangian_mckp_v1(
            layer_shapes,
            h_arg,
            dy_map,
            target_bpw=target_bpw,
            weight_frob_sq_map=w_frob,
            dy_is_backward=dy_is_backward,
        )
        if kf_plan["mode"] != "kf_lagrangian_sum_kl_v1":
            raise ValueError(f"Backward Fisher validation failed: {kf_plan.get('fallback_reason')}")
        rate_map = {k: bpw_to_n16(bpw_val, snap_eighth=True) for k, bpw_val in kf_plan["layer_assignments"].items()}
        mckp_mode = kf_plan["mode"]
    elif linear_keys and dry_run:
        # Strictly metadata-only dry-run: zero tensor payload reads.
        sensitivities = {
            k: (int(np.prod(tensor_index[k][1]["shape"], dtype=np.int64)), 1.0)
            for k in linear_keys
        }
        rate_map = allocate_mckp_1_8_rates(sensitivities, target_bpw=target_bpw)
        mckp_mode = "dry_run_metadata_only"
    else:
        sensitivities: Dict[str, Tuple[int, float]] = {}
        for k in linear_keys:
            arr = _load_one(k)
            sensitivities[k] = (int(arr.size), float(np.var(arr.astype(np.float32))) + 1e-6)
        rate_map = allocate_mckp_1_8_rates(sensitivities, target_bpw=target_bpw) if linear_keys else {}

    plan = {
        "tier": tier,
        "target_bpw": target_bpw,
        "state_bits": sb,
        "hadamard_dim": h_dim,
        "use_lever_f": use_lever_f,
        "use_fp16_sq": False,
        "suh_mode": suh_mode,
        "mckp_mode": mckp_mode,
        "zipf_mckp": use_zipf,
        "post_heal": post_heal,
        "fold_zero_bytes": fold_zero_bytes,
        "moe_4k_slab": use_moe4k,
        "linear_layers": len(linear_keys),
        "vocab_tables": len(vocab_keys),
        "passthrough_tensors": len(passthrough_keys),
        "linear_params": linear_params,
        "vocab_params": vocab_params,
        "passthrough_params": passthrough_params,
        "passthrough_original_bytes": passthrough_original_bytes,
        "rate_bpw_map": {canonical_name_map[k]: n16 / 16.0 for k, n16 in rate_map.items()},
    }
    if dry_run:
        return {"dry_run": True, "plan": plan}

    # Param-weighted progress total: vocab tensors only count when Zipf-quantized
    # (otherwise they are raw passthrough, not quantize work).
    bar = _ProgressBar(
        linear_params + (vocab_params if use_zipf else 0), enabled=progress
    )

    def _n_elem(k: str) -> int:
        return int(np.prod(tensor_index[k][1]["shape"], dtype=np.int64))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_tensors: Dict[str, np.ndarray] = {}
    raw_passthrough: Dict[str, Tuple[Path, str, Tuple[int, ...], int, int]] = {}
    layer_reports: List[Dict[str, Any]] = []

    def _register_raw_passthrough(k: str) -> None:
        sf, entry, data_offset = tensor_index[k]
        start, end = entry["data_offsets"]
        raw_passthrough[k] = (
            sf,
            str(entry["dtype"]),
            tuple(int(d) for d in entry["shape"]),
            int(data_offset + start),
            int(end - start),
        )

    for idx, k in enumerate(linear_keys):
        canon_k = canonical_name_map[k]
        base = canon_k[:-7] if canon_k.endswith(".weight") else canon_k
        prefix = f"{base}.kroq"
        res = quantize_linear_matrix(
            _load_one(k),
            prefix=prefix,
            n16=rate_map[k],
            state_bits=sb,
            hadamard_dim=h_dim,
            use_lever_f=use_lever_f,
            use_fp16_sq=False,
            suh_mode=suh_mode,
            post_heal=post_heal,
            fold_zero_bytes=fold_zero_bytes,
            moe_4k_slab=use_moe4k,
            seed=42 + idx,
        )
        out_tensors[f"{prefix}.header"] = res.header
        out_tensors[f"{prefix}.stream"] = res.packed
        out_tensors[f"{prefix}.suh"] = res.suh
        out_tensors[f"{prefix}.svh"] = res.svh
        out_tensors[f"{prefix}.g_scale"] = res.g_scale
        if res.s_row is not None:
            out_tensors[f"{prefix}.s_row"] = res.s_row
        bar.advance(_n_elem(k), canon_k)
        slab_info = compute_moe_4k_slab_layout(res.packed.shape[0], res.n16) if use_moe4k else None
        layer_reports.append(
            {
                "name": canon_k,
                "n16": res.n16,
                "bpw": res.n16 / 16.0,
                "eff_bpw": round(res.eff_bpw, 5),
                "sqnr_db": round(res.sqnr_db, 3),
                "used_fp16_sq": res.used_fp16_sq,
                "suh_mode": res.suh_mode,
                "payload_4k_aligned": is_4k_aligned(res.packed.nbytes),
                "slab_bytes": slab_info["padded_bytes_per_expert"] if slab_info else None,
            }
        )

    zipf_reports: List[Dict[str, Any]] = []
    for idx, k in enumerate(vocab_keys):
        if use_zipf:
            base = k[:-7] if k.endswith(".weight") else k
            prefix = f"{base}.kroq_zipf"
            zt, zmeta = quantize_zipf_matrix(
                _load_one(k),
                prefix=prefix,
                hadamard_dim=h_dim,
                seed=1000 + idx,
            )
            out_tensors.update(zt)
            zipf_reports.append(zmeta)
            bar.advance(_n_elem(k), k)
        else:
            _register_raw_passthrough(k)

    for k in passthrough_keys:
        _register_raw_passthrough(k)
    bar.close()

    _phase("writing model.safetensors...")
    out_st = out_dir / "model.safetensors"
    save_safetensors_mixed(
        out_st,
        out_tensors,
        raw_passthrough=raw_passthrough,
        metadata={"format": "kroq", "kroq_version": "1.0"},
    )

    if verify_0ulp:
        _phase("verifying 0-ULP...")
        verify_res = verify_checkpoint_0ulp(out_st)
    else:
        verify_res = None
    manifest = {
        "format": "kroq",
        "version": "1.0",
        "plan": plan,
        "layers": layer_reports,
        "zipf_tables": zipf_reports,
        "verify": verify_res,
    }
    (out_dir / "kroq_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
