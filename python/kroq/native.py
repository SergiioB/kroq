# SPDX-License-Identifier: Apache-2.0
"""ctypes bindings and pure-NumPy fallbacks for KroQ Turbo v2 native C++/OpenCL accelerators."""

from __future__ import annotations

import ctypes
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .codec import build_lut_3600_i8, fwht_blocks_f32, pack_tiles_n16, unpack_batch_n16, SCALE_3600_F32
from .format import TILE_LEN, step_bits_n16

_LIB_CACHE: Dict[Tuple[str, str], ctypes.CDLL] = {}


def find_native_artifact(name: str, explicit_path: Optional[str | Path] = None) -> Optional[Path]:
    """Locate a compiled native artifact (.so or CLI binary) from explicit path, env, or build/."""
    if explicit_path is not None:
        p = Path(explicit_path)
        return p if p.is_file() else None
    env_dir = os.environ.get("KROQ_NATIVE_LIB_DIR", "").strip()
    candidates: List[Path] = []
    if env_dir:
        candidates.append(Path(env_dir) / name)
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "build" / name
        if cand not in candidates:
            candidates.append(cand)
        if (parent / "pyproject.toml").is_file() or (parent / "Makefile").is_file():
            break
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _load_fwht16_lib(so_path: Optional[str | Path] = None) -> Optional[ctypes.CDLL]:
    resolved = find_native_artifact("libkroq_fwht16.so", so_path)
    if resolved is None:
        return None
    key = ("fwht16", str(resolved))
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(str(resolved))
    c_fp = ctypes.POINTER(ctypes.c_float)
    lib.fwht16_rows_f32.argtypes = [c_fp, ctypes.c_int64, ctypes.c_int64]
    lib.fwht16_rows_f32.restype = None
    lib.fwht16_mul_suh_rows_f32.argtypes = [c_fp, c_fp, c_fp, ctypes.c_int64, ctypes.c_int64]
    lib.fwht16_mul_suh_rows_f32.restype = None
    lib.fwht16_inv_mul_suh_rows_f32.argtypes = [
        c_fp, c_fp, c_fp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64
    ]
    lib.fwht16_inv_mul_suh_rows_f32.restype = None
    _LIB_CACHE[key] = lib
    return lib


def fwht16_rows(x: np.ndarray, *, so_path: Optional[str | Path] = None) -> np.ndarray:
    """Apply orthonormal block-16 FWHT along axis -1 (uses libkroq_fwht16.so when built)."""
    arr = np.ascontiguousarray(x, dtype=np.float32).copy()
    if arr.ndim != 2 or (arr.shape[1] & 15) != 0:
        return fwht_blocks_f32(arr, 16)
    lib = _load_fwht16_lib(so_path)
    if lib is None:
        return fwht_blocks_f32(arr, 16)
    lib.fwht16_rows_f32(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(arr.shape[0]),
        ctypes.c_int64(arr.shape[1]),
    )
    return arr


def fwht16_mul_suh(
    w_rows: np.ndarray, suh: np.ndarray, *, so_path: Optional[str | Path] = None
) -> np.ndarray:
    """Compute FWHT16(w_rows * suh) bit-exact with fwht_blocks_f32(w_rows * suh, 16)."""
    w_c = np.ascontiguousarray(w_rows, dtype=np.float32)
    s_c = np.ascontiguousarray(suh, dtype=np.float32).reshape(-1)
    if w_c.ndim != 2 or s_c.shape[0] != w_c.shape[1]:
        raise ValueError(f"fwht16_mul_suh shape mismatch: w={w_c.shape}, suh={s_c.shape}")
    lib = _load_fwht16_lib(so_path)
    if lib is None or (w_c.shape[1] & 15) != 0:
        return fwht_blocks_f32(w_c * s_c[None, :], 16)
    out = np.empty_like(w_c)
    c_fp = ctypes.POINTER(ctypes.c_float)
    lib.fwht16_mul_suh_rows_f32(
        w_c.ctypes.data_as(c_fp),
        s_c.ctypes.data_as(c_fp),
        out.ctypes.data_as(c_fp),
        ctypes.c_int64(w_c.shape[0]),
        ctypes.c_int64(w_c.shape[1]),
    )
    return out


def fwht16_inv_mul_suh(
    x_rows: np.ndarray,
    suh: np.ndarray,
    k_out: int,
    *,
    so_path: Optional[str | Path] = None,
) -> np.ndarray:
    """Compute (FWHT16(x_rows) * suh)[:, :k_out] bit-exact with pure-NumPy reference."""
    x_c = np.ascontiguousarray(x_rows, dtype=np.float32)
    s_c = np.ascontiguousarray(suh, dtype=np.float32).reshape(-1)
    k_lim = int(k_out)
    if x_c.ndim != 2 or s_c.shape[0] != x_c.shape[1] or not (0 < k_lim <= x_c.shape[1]):
        raise ValueError(f"fwht16_inv_mul_suh invalid shapes: x={x_c.shape}, suh={s_c.shape}, k_out={k_lim}")
    lib = _load_fwht16_lib(so_path)
    if lib is None or (x_c.shape[1] & 15) != 0:
        return (fwht_blocks_f32(x_c, 16) * s_c[None, :])[:, :k_lim].copy()
    out = np.empty((x_c.shape[0], k_lim), dtype=np.float32)
    c_fp = ctypes.POINTER(ctypes.c_float)
    lib.fwht16_inv_mul_suh_rows_f32(
        x_c.ctypes.data_as(c_fp),
        s_c.ctypes.data_as(c_fp),
        out.ctypes.data_as(c_fp),
        ctypes.c_int64(x_c.shape[0]),
        ctypes.c_int64(x_c.shape[1]),
        ctypes.c_int64(k_lim),
    )
    return out


def _load_cpu_turbo_lib(so_path: Optional[str | Path] = None) -> Optional[ctypes.CDLL]:
    resolved = find_native_artifact("libkroq_cpu_turbo_v2.so", so_path)
    if resolved is None:
        return None
    key = ("cpu_turbo_v2", str(resolved))
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(str(resolved))
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u16_pp = ctypes.POINTER(c_u16_p)
    c_f_p = ctypes.POINTER(ctypes.c_float)
    c_d_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    lib.batch_prep_hdown_eb_oas_c.argtypes = [
        c_u16_pp, c_f_p, c_i64_p, c_f_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, c_f_p,
        c_f_p, c_f_p,
    ]
    lib.batch_prep_hdown_eb_oas_c.restype = None
    lib.solve_minimax_b1plus_batch_c.argtypes = [
        c_d_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, ctypes.c_int, c_d_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, c_i32_p, c_d_p,
    ]
    lib.solve_minimax_b1plus_batch_c.restype = None
    if hasattr(lib, "batch_cholesky_ldl16_f32_c"):
        lib.batch_cholesky_ldl16_f32_c.argtypes = [
            c_f_p, c_f_p, c_f_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, c_f_p, c_i32_p,
        ]
        lib.batch_cholesky_ldl16_f32_c.restype = ctypes.c_int
    _LIB_CACHE[key] = lib
    return lib


def batch_prep_hdown_eb_oas_numpy(
    triu_list: Sequence[Optional[np.ndarray]],
    scales: np.ndarray,
    tok_cnts: np.ndarray,
    h_pool: np.ndarray,
    *,
    eb_prior_tokens: float = 1536.0,
    oas_alphas: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy reference for fused multi-expert FP16 triu unpack + EB + OAS + cond_diag."""
    e_cnt = len(triu_list)
    h_pool_f = np.asarray(h_pool, dtype=np.float32)
    h_pool_f = 0.5 * (h_pool_f + h_pool_f.T)
    dim = int(h_pool_f.shape[0])
    sc_arr = np.asarray(scales, dtype=np.float64).reshape(e_cnt)
    n_arr = np.asarray(tok_cnts, dtype=np.int64).reshape(e_cnt)
    oas_arr = np.asarray(oas_alphas, dtype=np.float64).reshape(e_cnt)

    tr_p = float(np.sum(np.diag(h_pool_f).astype(np.float64)))
    inv_tr_p = (1.0 / tr_p) if tr_p > 1e-12 else 0.0
    tri_idx = np.triu_indices(dim)

    out_h = np.empty((e_cnt, dim, dim), dtype=np.float32)
    out_sreg = np.empty((e_cnt,), dtype=np.float32)

    for e in range(e_cnt):
        oas_a = float(oas_arr[e])
        one_m_oas = 1.0 - oas_a
        tri = triu_list[e]
        if tri is None:
            h_cur = h_pool_f.astype(np.float64).copy()
            d = np.diag(h_cur).copy()
            h_cur *= one_m_oas
            np.fill_diagonal(h_cur, d)
            pos = d[d > 1e-12]
            cond = float(np.max(d) / np.min(pos)) if pos.size > 0 else 1e12
            out_h[e] = h_cur.astype(np.float32)
            out_sreg[e] = np.float32(0.010 if cond > 1e5 else 0.005)
            continue

        tri_u16 = np.asarray(tri, dtype=np.uint16).reshape(-1)
        tri_f64 = tri_u16.view(np.float16).astype(np.float64)
        mat = np.zeros((dim, dim), dtype=np.float64)
        mat[tri_idx] = tri_f64
        mat = mat + np.triu(mat, 1).T

        sc = float(sc_arr[e])
        n_e = int(n_arr[e])
        tr_e = float(np.sum(np.diag(mat))) * sc
        use_pool_only = (tr_p > 1e-12 and eb_prior_tokens > 0.0 and (n_e <= 0 or tr_e <= 1e-12))
        if tr_p > 1e-12 and eb_prior_tokens > 0.0 and not use_pool_only:
            alpha = float(n_e) / (float(n_e) + float(eb_prior_tokens))
            w_e = alpha * sc
            w_p = (1.0 - alpha) * tr_e * inv_tr_p
        elif use_pool_only:
            w_e = 0.0
            w_p = 1.0
        else:
            w_e = sc
            w_p = 0.0

        h_blend = w_e * mat + w_p * h_pool_f.astype(np.float64)
        d = np.diag(h_blend).copy()
        h_oas = one_m_oas * h_blend
        np.fill_diagonal(h_oas, d)
        pos = d[d > 1e-12]
        cond = float(np.max(d) / np.min(pos)) if pos.size > 0 else 1e12
        out_h[e] = h_oas.astype(np.float32)
        out_sreg[e] = np.float32(0.010 if cond > 1e5 else 0.005)
    return out_h, out_sreg


def batch_prep_hdown_eb_oas(
    triu_list: Sequence[Optional[np.ndarray]],
    scales: np.ndarray,
    tok_cnts: np.ndarray,
    h_pool: np.ndarray,
    *,
    eb_prior_tokens: float = 1536.0,
    oas_alphas: Optional[np.ndarray] = None,
    so_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fused multi-expert H_down FP16 triu unpack + EB + calibrated OAS + cond_diag guard."""
    from .calibration import adaptive_oas_params

    e_cnt = len(triu_list)
    h_pool_f = np.ascontiguousarray(0.5 * (np.asarray(h_pool, dtype=np.float32) + np.asarray(h_pool, dtype=np.float32).T))
    dim = int(h_pool_f.shape[0])
    sc_np = np.ascontiguousarray(scales, dtype=np.float32).reshape(e_cnt)
    tk_np = np.ascontiguousarray(tok_cnts, dtype=np.int64).reshape(e_cnt)
    if oas_alphas is None:
        oas_np = np.array(
            [adaptive_oas_params(max(64, int(tk_np[e])), dim, oas_mode="calibrated")[1] for e in range(e_cnt)],
            dtype=np.float32,
        )
    else:
        oas_np = np.ascontiguousarray(oas_alphas, dtype=np.float32).reshape(e_cnt)

    lib = _load_cpu_turbo_lib(so_path)
    if lib is None:
        out_h, out_sreg = batch_prep_hdown_eb_oas_numpy(
            triu_list, sc_np, tk_np, h_pool_f, eb_prior_tokens=eb_prior_tokens, oas_alphas=oas_np
        )
        return out_h, out_sreg, oas_np

    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    triu_ptrs = (c_u16_p * e_cnt)()
    keep_refs: List[np.ndarray] = []
    expected_len = (dim * (dim + 1)) // 2
    for e, tri in enumerate(triu_list):
        if tri is None:
            triu_ptrs[e] = c_u16_p()
        else:
            arr = np.ascontiguousarray(tri)
            if arr.dtype == np.float16:
                arr = arr.view(np.uint16)
            elif arr.dtype != np.uint16:
                arr = arr.astype(np.float16).view(np.uint16)
            arr = np.ascontiguousarray(arr.reshape(-1), dtype=np.uint16)
            if arr.size != expected_len:
                raise ValueError(f"Expert {e} triu len {arr.size} != expected {expected_len}")
            keep_refs.append(arr)
            triu_ptrs[e] = arr.ctypes.data_as(c_u16_p)

    out_h = np.empty((e_cnt, dim, dim), dtype=np.float32)
    out_sreg = np.empty((e_cnt,), dtype=np.float32)
    c_f_p = ctypes.POINTER(ctypes.c_float)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    lib.batch_prep_hdown_eb_oas_c(
        triu_ptrs,
        sc_np.ctypes.data_as(c_f_p),
        tk_np.ctypes.data_as(c_i64_p),
        h_pool_f.ctypes.data_as(c_f_p),
        ctypes.c_int(e_cnt),
        ctypes.c_int(dim),
        ctypes.c_double(float(eb_prior_tokens)),
        oas_np.ctypes.data_as(c_f_p),
        out_h.ctypes.data_as(c_f_p),
        out_sreg.ctypes.data_as(c_f_p),
    )
    del keep_refs
    return out_h, out_sreg, oas_np


def batch_cholesky_ldl16_numpy(
    h_all: np.ndarray,
    *,
    su_all: Optional[np.ndarray] = None,
    sigma_reg_all: Optional[np.ndarray] = None,
    apply_h128: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy FP64 reference for batched Cholesky + block-16 LDL triangular solve."""
    h_arr = np.asarray(h_all, dtype=np.float32)
    b_cnt, k_dim, k_dim2 = h_arr.shape
    if k_dim != k_dim2 or (k_dim % 16) != 0:
        raise ValueError(f"Expected [B, K, K] with K % 16 == 0, got {h_arr.shape}")
    sreg = (
        np.full((b_cnt,), 0.025, dtype=np.float32)
        if sigma_reg_all is None
        else np.asarray(sigma_reg_all, dtype=np.float32).reshape(b_cnt)
    )
    su = None if su_all is None else np.asarray(su_all, dtype=np.float64).reshape(b_cnt, k_dim)
    do_h128 = bool(apply_h128) and ((k_dim % 128) == 0)
    m = k_dim // 16

    out_lin_t = np.empty((b_cnt, k_dim, k_dim), dtype=np.float32)
    status = np.zeros((b_cnt,), dtype=np.int32)

    for e in range(b_cnt):
        h = 0.5 * (h_arr[e].astype(np.float64) + h_arr[e].astype(np.float64).T)
        dm = max(float(np.mean(np.diag(h))), 1e-12)
        h[np.arange(k_dim), np.arange(k_dim)] += max(float(sreg[e]), 0.0) * dm
        if su is not None:
            h = (su[e][:, None] * h) * su[e][None, :]
            d = np.diag(h)
            dfloor = max(1e-6 * float(np.mean(d)), 1e-18)
            h[np.arange(k_dim), np.arange(k_dim)] = np.maximum(d, dfloor)
        if do_h128:
            # Orthonormal H_128 in float64 along both axes
            def _fwht128_rows_f64(mat: np.ndarray) -> np.ndarray:
                v = mat.reshape(-1, 128).copy()
                step = 1
                while step < 128:
                    vv = v.reshape(-1, 128 // (2 * step), 2, step)
                    u = vv[:, :, 0, :].copy()
                    w = vv[:, :, 1, :].copy()
                    vv[:, :, 0, :] = u + w
                    vv[:, :, 1, :] = u - w
                    step <<= 1
                v *= 1.0 / math.sqrt(128.0)
                return v.reshape(mat.shape)

            h = _fwht128_rows_f64(h)
            h = _fwht128_rows_f64(h.T).T
            h = 0.5 * (h + h.T)

        l_chol = None
        st = 0
        try:
            l_chol = np.linalg.cholesky(h)
        except np.linalg.LinAlgError:
            dm_cur = max(float(np.mean(np.maximum(np.diag(h), 0.0))), 1e-12)
            extra = 1e-3 * dm_cur
            for attempt in range(1, 7):
                h[np.arange(k_dim), np.arange(k_dim)] += extra
                try:
                    l_chol = np.linalg.cholesky(h)
                    st = attempt
                    break
                except np.linalg.LinAlgError:
                    extra *= 10.0

        if l_chol is None:
            out_lin_t[e] = np.eye(k_dim, dtype=np.float32)
            status[e] = -1
            continue

        l_blk = np.zeros_like(l_chol)
        for bj in range(m):
            j0, j1 = bj * 16, (bj + 1) * 16
            inv_jj = np.linalg.inv(l_chol[j0:j1, j0:j1])
            l_blk[j0:j1, j0:j1] = np.eye(16, dtype=np.float64)
            if j1 < k_dim:
                l_blk[j1:, j0:j1] = l_chol[j1:, j0:j1] @ inv_jj
        out_lin_t[e] = l_blk.T.astype(np.float32)
        status[e] = st
    return out_lin_t, status


def batch_cholesky_ldl16(
    h_all: np.ndarray,
    *,
    su_all: Optional[np.ndarray] = None,
    sigma_reg_all: Optional[np.ndarray] = None,
    apply_h128: bool = True,
    so_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched FP64 Cholesky + block-16 LDL solve using libkroq_cpu_turbo_v2.so when built."""
    h_c = np.ascontiguousarray(h_all, dtype=np.float32)
    b_cnt, k_dim, k_dim2 = h_c.shape
    if k_dim != k_dim2 or (k_dim % 16) != 0:
        raise ValueError(f"Expected [B, K, K] with K % 16 == 0, got {h_c.shape}")
    sreg_c = (
        np.full((b_cnt,), 0.025, dtype=np.float32)
        if sigma_reg_all is None
        else np.ascontiguousarray(sigma_reg_all, dtype=np.float32).reshape(b_cnt)
    )
    su_c = None if su_all is None else np.ascontiguousarray(su_all, dtype=np.float32).reshape(b_cnt, k_dim)
    lib = _load_cpu_turbo_lib(so_path)
    if lib is None or not hasattr(lib, "batch_cholesky_ldl16_f32_c"):
        return batch_cholesky_ldl16_numpy(h_c, su_all=su_c, sigma_reg_all=sreg_c, apply_h128=apply_h128)

    out_lin_t = np.empty((b_cnt, k_dim, k_dim), dtype=np.float32)
    status = np.empty((b_cnt,), dtype=np.int32)
    c_f_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    rc = lib.batch_cholesky_ldl16_f32_c(
        h_c.ctypes.data_as(c_f_p),
        su_c.ctypes.data_as(c_f_p) if su_c is not None else c_f_p(),
        sreg_c.ctypes.data_as(c_f_p),
        ctypes.c_int(b_cnt),
        ctypes.c_int(k_dim),
        ctypes.c_int(1 if apply_h128 else 0),
        out_lin_t.ctypes.data_as(c_f_p),
        status.ctypes.data_as(c_i32_p),
    )
    if rc < 0:
        raise RuntimeError(f"batch_cholesky_ldl16_f32_c failed with rc={rc}")
    return out_lin_t, status


def _solve_k_bucket_dp_numpy(
    weights: np.ndarray,
    rungs_f: np.ndarray,
    rungs_c: np.ndarray,
    d_r: np.ndarray,
    target_avg_bpw: float,
    n_buckets: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy mirror of C++ solve_k_bucket_dp_c enforcing <= n_buckets contiguous tiers."""
    n_exp = int(weights.shape[0])
    order = np.argsort(-weights, kind="stable")
    prefix_w = np.empty((n_exp + 1,), dtype=np.float64)
    prefix_w[0] = 0.0
    np.cumsum(weights[order], out=prefix_w[1:])

    t_clamped = float(np.clip(target_avg_bpw, rungs_f[0], rungs_f[-1]))
    target_bits = t_clamped * float(n_exp)

    sw = prefix_w[None, :] - prefix_w[:n_exp, None]
    idx_col = np.arange(n_exp + 1, dtype=np.float64)[None, :]
    idx_row = np.arange(n_exp, dtype=np.float64)[:, None]
    sc = idx_col - idx_row
    sw_d = sw[:, :, None] * d_r[None, None, :]
    inf = 1e100
    k_max = int(n_buckets)

    def _dp_for_lam(lam: float) -> Tuple[float, List[Tuple[int, int, int]]]:
        costs = sw_d + (lam * sc[:, :, None]) * rungs_f[None, None, :]
        r_mat = np.argmin(costs, axis=2)
        c_mat = np.take_along_axis(costs, r_mat[:, :, None], axis=2)[:, :, 0]

        dp = np.full((k_max + 1, n_exp + 1), inf, dtype=np.float64)
        back_j = np.zeros((k_max + 1, n_exp + 1), dtype=np.int32)
        back_r = np.zeros((k_max + 1, n_exp + 1), dtype=np.int32)
        dp[0, 0] = 0.0
        for k in range(1, k_max + 1):
            dp_prev = dp[k - 1]
            for i in range(1, n_exp + 1):
                prev = dp_prev[:i]
                cand = np.where(prev < inf * 0.5, prev + c_mat[:i, i], inf)
                best_j = int(np.argmin(cand))
                best_v = float(cand[best_j])
                if best_v < inf:
                    dp[k, i] = best_v
                    back_j[k, i] = best_j
                    back_r[k, i] = int(r_mat[best_j, i])
                else:
                    dp[k, i] = inf
                    back_j[k, i] = 0
                    back_r[k, i] = int(r_mat[0, i])

        segs: List[Tuple[int, int, int]] = []
        cur = n_exp
        bu = 0.0
        for k in range(k_max, 0, -1):
            j = int(back_j[k, cur])
            r_id = int(back_r[k, cur])
            if cur > j:
                segs.append((j, cur, r_id))
                bu += float(cur - j) * float(rungs_f[r_id])
            cur = j
        return bu, segs

    lo, hi = 0.0, 1.0
    while hi < 1e30:
        bu, _ = _dp_for_lam(hi)
        if bu <= target_bits + 1e-9:
            break
        hi *= 2.0
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        bu, _ = _dp_for_lam(mid)
        if bu > target_bits + 1e-9:
            lo = mid
        else:
            hi = mid
    _, segs = _dp_for_lam(hi)
    out_n16 = np.empty((n_exp,), dtype=np.int32)
    out_d = np.empty((n_exp,), dtype=np.float64)
    for seg_a, seg_b, r_id in segs:
        idx_slice = order[seg_a:seg_b]
        out_n16[idx_slice] = rungs_c[r_id]
        out_d[idx_slice] = d_r[r_id]
    return out_n16, out_d


def solve_minimax_b1plus_batch_numpy(
    mass_all: np.ndarray,
    allowed_n16: Sequence[int],
    target_bpws: Sequence[float],
    *,
    alpha_eb: float = 0.08,
    beta_max: float = 0.15,
    eta: float = 1.15,
    n_iters: int = 18,
    n_buckets: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy exact reference for multi-domain minimax k-bucket DP expert bit allocation."""
    mass_c = np.ascontiguousarray(mass_all, dtype=np.float64)
    if mass_c.ndim != 3:
        raise ValueError(f"Expected mass_all [L, D, E], got {mass_c.shape}")
    n_layers, n_dom, n_exp = mass_c.shape
    if n_layers <= 0 or n_dom <= 0 or n_exp <= 0:
        raise ValueError(f"mass_all dimensions must be positive, got {mass_c.shape}")
    if int(n_buckets) <= 0:
        raise ValueError(f"n_buckets must be >= 1, got {n_buckets}")
    rungs_c = np.ascontiguousarray(sorted(set(int(x) for x in allowed_n16)), dtype=np.int32)
    if rungs_c.size == 0:
        raise ValueError("allowed_n16 must be non-empty")
    tgt_c = np.ascontiguousarray(target_bpws, dtype=np.float64).reshape(n_layers)

    rd_bpws = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=np.float64)
    rd_logd = np.array([-1.084208, -1.617761, -2.142297, -2.766213, -3.377209, -3.998070, -4.602049])
    rungs_f = rungs_c.astype(np.float64) / 16.0
    d_r = np.exp(np.interp(rungs_f, rd_bpws, rd_logd))
    out_n16 = np.empty((n_layers, n_exp), dtype=np.int32)
    out_obj = np.empty((n_layers,), dtype=np.float64)
    for lidx in range(n_layers):
        m_mat = np.maximum(mass_c[lidx], 0.0)
        m_mat = m_mat / np.maximum(m_mat.sum(axis=1, keepdims=True), 1e-30)
        m_env = m_mat.max(axis=0)
        m_env = m_env / max(float(m_env.sum()), 1e-30)
        pi = np.full((n_dom,), 1.0 / n_dom, dtype=np.float64)
        best_worst = float("inf")
        best_n16 = np.full((n_exp,), int(rungs_c[0]), dtype=np.int32)
        for _ in range(int(n_iters)):
            mix = pi @ m_mat
            w_e = (1.0 - alpha_eb) * ((1.0 - beta_max) * mix + beta_max * m_env) + alpha_eb / n_exp
            cur_n16, d_e = _solve_k_bucket_dp_numpy(
                w_e, rungs_f, rungs_c, d_r, float(tgt_c[lidx]), int(n_buckets)
            )
            l_d = m_mat @ d_e
            worst_obj = float((1.0 - alpha_eb) * l_d.max() + alpha_eb * d_e.mean())
            if worst_obj < best_worst:
                best_worst = worst_obj
                best_n16 = cur_n16.copy()
            pi = pi * np.exp(eta * (l_d / max(float(l_d.mean()), 1e-30) - 1.0))
            pi /= pi.sum()
        out_n16[lidx] = best_n16
        out_obj[lidx] = best_worst
    return out_n16, out_obj


def solve_minimax_b1plus_batch(
    mass_all: np.ndarray,
    allowed_n16: Sequence[int],
    target_bpws: Sequence[float],
    *,
    alpha_eb: float = 0.08,
    beta_max: float = 0.15,
    eta: float = 1.15,
    n_iters: int = 18,
    n_buckets: int = 4,
    so_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve multi-domain minimax k-bucket DP expert bit allocation via libkroq_cpu_turbo_v2.so."""
    mass_c = np.ascontiguousarray(mass_all, dtype=np.float64)
    if mass_c.ndim != 3:
        raise ValueError(f"Expected mass_all [L, D, E], got {mass_c.shape}")
    n_layers, n_dom, n_exp = mass_c.shape
    if n_layers <= 0 or n_dom <= 0 or n_exp <= 0:
        raise ValueError(f"mass_all dimensions must be positive, got {mass_c.shape}")
    if int(n_buckets) <= 0:
        raise ValueError(f"n_buckets must be >= 1, got {n_buckets}")
    rungs_c = np.ascontiguousarray(sorted(set(int(x) for x in allowed_n16)), dtype=np.int32)
    if rungs_c.size == 0:
        raise ValueError("allowed_n16 must be non-empty")
    tgt_c = np.ascontiguousarray(target_bpws, dtype=np.float64).reshape(n_layers)
    lib = _load_cpu_turbo_lib(so_path)
    if lib is not None:
        out_n16 = np.empty((n_layers, n_exp), dtype=np.int32)
        out_obj = np.empty((n_layers,), dtype=np.float64)
        lib.solve_minimax_b1plus_batch_c(
            mass_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(n_layers),
            ctypes.c_int(n_dom),
            ctypes.c_int(n_exp),
            rungs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int(rungs_c.size),
            tgt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(float(alpha_eb)),
            ctypes.c_double(float(beta_max)),
            ctypes.c_double(float(eta)),
            ctypes.c_int(int(n_iters)),
            ctypes.c_int(int(n_buckets)),
            out_n16.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_obj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return out_n16, out_obj

    return solve_minimax_b1plus_batch_numpy(
        mass_c,
        rungs_c.tolist(),
        tgt_c.tolist(),
        alpha_eb=alpha_eb,
        beta_max=beta_max,
        eta=eta,
        n_iters=n_iters,
        n_buckets=n_buckets,
    )


def parse_stage5_turbo_output(stdout: str) -> Dict[str, Any]:
    """Parse stage5_turbo verify stdout into structured shard SHA-256 and KRQ1/KRZ1 receipts."""
    shard_shas: Dict[str, str] = {}
    for m in re.finditer(r"shard\s+\d+\s+(\S+\.safetensors)\s+sha256=([0-9a-f]{64})", stdout):
        shard_shas[m.group(1)] = m.group(2)
    m_krq = re.search(r"KRQ1[^:]*:\s+([0-9.]+)\s+s\s+\(tiles=(\d+),\s*bad=(\d+),\s*nonfinite=(\d+)", stdout)
    m_krz = re.search(r"KRZ1[^:]*:\s+([0-9.]+)\s+s\s+\(tiles=(\d+),\s*nonfinite=(\d+)", stdout)
    m_pt = re.search(
        r"Passthrough[^:]*:\s+([0-9.]+)\s+s\s+\(verified=(\d+),\s*bytes=([0-9.]+)\s+GB,\s*bad=(\d+)",
        stdout,
    )
    m_tot = re.search(r"TOTAL VERIFY WALL:\s+([0-9.]+)\s+s", stdout)
    return {
        "shard_shas": shard_shas,
        "krq1_tiles": int(m_krq.group(2)) if m_krq else 0,
        "krq1_bad": int(m_krq.group(3)) if m_krq else -1,
        "krq1_nonfinite": int(m_krq.group(4)) if m_krq else -1,
        "krz1_tiles": int(m_krz.group(2)) if m_krz else 0,
        "krz1_nonfinite": int(m_krz.group(3)) if m_krz else -1,
        "passthrough_verified": int(m_pt.group(2)) if m_pt else 0,
        "passthrough_gb": float(m_pt.group(3)) if m_pt else 0.0,
        "passthrough_bad": int(m_pt.group(4)) if m_pt else -1,
        "wall_s": float(m_tot.group(1)) if m_tot else 0.0,
    }


def run_stage5_turbo_verify(
    ckpt_path: str | Path,
    *,
    src_path: Optional[str | Path] = None,
    full_unpack: bool = True,
    bin_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run compiled stage5_turbo zero-copy verifier on a KroQ checkpoint file or directory."""
    exe = find_native_artifact("stage5_turbo", bin_path)
    if exe is None:
        raise FileNotFoundError("stage5_turbo binary not found; build with `make turbo-native`")
    src_arg = str(src_path) if src_path is not None else "-"
    cmd = [str(exe), "verify", str(ckpt_path), src_arg, "1" if full_unpack else "0"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    parsed = parse_stage5_turbo_output(proc.stdout)
    parsed["returncode"] = int(proc.returncode)
    parsed["stdout"] = proc.stdout
    parsed["stderr"] = proc.stderr
    return parsed


def load_ocl_v4_lib(so_path: Optional[str | Path] = None) -> Optional[ctypes.CDLL]:
    """Load libkroq_trellis_xe2_ocl_v4.so without touching any OpenCL GPU device."""
    resolved = find_native_artifact("libkroq_trellis_xe2_ocl_v4.so", so_path)
    if resolved is None:
        return None
    key = ("ocl_v4", str(resolved))
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    lib = ctypes.CDLL(str(resolved))
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_i_p = ctypes.POINTER(ctypes.c_int)
    c_f_p = ctypes.POINTER(ctypes.c_float)
    lib.kroq_trellis_version.argtypes = []
    lib.kroq_trellis_version.restype = ctypes.c_char_p
    lib.pack_frac_v4p1_states_c.argtypes = [
        c_u32_p, c_u16_p, ctypes.c_int, ctypes.c_int, c_i_p, ctypes.c_int
    ]
    lib.pack_frac_v4p1_states_c.restype = None
    lib.unpack_frac_v4p1_states_c.argtypes = [
        c_u16_p, c_u32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i_p, ctypes.c_int
    ]
    lib.unpack_frac_v4p1_states_c.restype = None
    lib.kroq_trellis_build_lut_3600_f32.argtypes = [c_f_p]
    lib.kroq_trellis_build_lut_3600_f32.restype = ctypes.c_int
    _LIB_CACHE[key] = lib
    return lib


def ocl_v4_pack_unpack_roundtrip_cpu(
    packed: np.ndarray,
    n16: int,
    *,
    state_bits: int = 16,
    so_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run CPU-only ocl_v4 circular bit unpack -> repack (never initializes OpenCL devices)."""
    pw = np.ascontiguousarray(packed, dtype=np.uint16).reshape(-1, int(n16))
    n_tiles = int(pw.shape[0])
    ds = np.ascontiguousarray([step_bits_n16(int(n16), t) for t in range(TILE_LEN)], dtype=np.int32)
    lib = load_ocl_v4_lib(so_path)
    if lib is None:
        states = unpack_batch_n16(pw, state_bits=state_bits, n16=int(n16))["states"]
        repacked = pack_tiles_n16(states, int(n16))
        return states, repacked

    states = np.empty((n_tiles, TILE_LEN), dtype=np.uint32)
    repacked = np.empty((n_tiles, int(n16)), dtype=np.uint16)
    lib.unpack_frac_v4p1_states_c(
        pw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_int(n_tiles),
        ctypes.c_int(TILE_LEN),
        ctypes.c_int(int(state_bits)),
        ds.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(int(n16)),
    )
    lib.pack_frac_v4p1_states_c(
        states.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        repacked.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        ctypes.c_int(n_tiles),
        ctypes.c_int(TILE_LEN),
        ds.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(int(n16)),
    )
    return states, repacked


def ocl_v4_build_lut_3600_cpu(*, so_path: Optional[str | Path] = None) -> np.ndarray:
    """Build 65,536-entry 0x3600 zero-SLM float32 LUT on CPU via ocl_v4 or reference codec."""
    lib = load_ocl_v4_lib(so_path)
    if lib is None:
        return (build_lut_3600_i8(16).astype(np.float32) * np.float32(SCALE_3600_F32)).astype(np.float32)
    out = np.empty((65536,), dtype=np.float32)
    rc = lib.kroq_trellis_build_lut_3600_f32(out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    if rc != 0:
        raise RuntimeError(f"kroq_trellis_build_lut_3600_f32 failed rc={rc}")
    return out
