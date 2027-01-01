# SPDX-License-Identifier: Apache-2.0
"""+0 B forward-KL healing reference with pre-overwrite BF16 teacher caching, EOS nullspace projection, and WT2 guard."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Fail-closed threshold rejecting silent teacher-overwrite bugs (KL(quant || quant) ~ 1e-6).
MIN_VALID_PREHEAL_KL = 1e-4

DEFAULT_FKL_EOS_LIMIT = 0.145
DEFAULT_FKL_WT2_EOS_LIMIT = 0.15


def round_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 array to IEEE bfloat16 (RNE) and return exact float32 representation."""
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    u = arr.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    bf16_bits = (u + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_bits.view(np.float32).copy()


def _log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def forward_kl_from_logits(teacher_logits: np.ndarray, student_logits: np.ndarray) -> float:
    """Mean forward KL divergence KL(p_teacher || p_student) across all leading token dims."""
    t_lp = _log_softmax_f64(teacher_logits)
    s_lp = _log_softmax_f64(student_logits)
    t_p = np.exp(t_lp)
    kl = np.sum(t_p * (t_lp - s_lp), axis=-1)
    return float(np.mean(kl))


def project_grad_h_eos_invariant(
    grad_h: np.ndarray,
    lm_head_w: np.ndarray,
    student_logits: np.ndarray,
    anchor_ids: Sequence[int],
    *,
    d_cent_mean: Optional[np.ndarray] = None,
    d_rawlp_mean: Optional[np.ndarray] = None,
    restore_beta: float = 0.0,
    per_token_rawlp: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Exact output-space QR projection removing BOTH eos_cent and eos_rawlp drift with zero extra backward passes."""
    gh = np.asarray(grad_h, dtype=np.float64).copy()
    w = np.asarray(lm_head_w, dtype=np.float64)
    logits = np.asarray(student_logits, dtype=np.float64)
    if gh.ndim != 3:
        raise ValueError(f"Expected grad_h [B, T, D], got {gh.shape}")
    b_sz, t_len, d_dim = gh.shape
    idx = np.asarray(list(anchor_ids), dtype=np.int64)
    if idx.size == 0:
        raise ValueError("anchor_ids must be non-empty")

    w_bar = np.mean(w, axis=0, keepdims=True)
    w_anc = w[idx]
    v_cent = w_anc - w_bar

    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    probs = ex / np.sum(ex, axis=-1, keepdims=True)
    if per_token_rawlp:
        ep_w = probs @ w
        ep_w_mean = np.mean(ep_w, axis=(0, 1), keepdims=False)[None, :]
    else:
        ep_w_mean = np.mean(probs, axis=(0, 1))[None, :] @ w
        ep_w = None

    v_rawlp_mean = w_anc - ep_w_mean
    basis_mat = np.concatenate([v_cent, v_rawlp_mean], axis=0).T  # [D, 2*A]
    q_full, r_tri = np.linalg.qr(basis_mat, mode="reduced")
    r_diag = np.abs(np.diag(r_tri))
    keep = r_diag > (1e-8 * float(np.max(r_diag) + 1e-30))
    q_mat = q_full[:, keep]

    gh_mean = np.mean(gh, axis=(0, 1))
    pre_cent_proj = float(np.max(np.abs(gh_mean @ v_cent.T)))
    pre_rawlp_proj = float(np.max(np.abs(gh_mean @ v_rawlp_mean.T)))

    gh = gh - (gh @ q_mat) @ q_mat.T
    if per_token_rawlp and ep_w is not None:
        delta_e = ep_w - ep_w_mean.reshape(1, 1, d_dim)
        u = delta_e - (delta_e @ q_mat) @ q_mat.T
        u = u - np.mean(u, axis=(0, 1), keepdims=True)
        u_n2 = float(np.sum(u * u))
        if u_n2 > 1e-24:
            gh = gh - (float(np.sum(gh * u)) / u_n2) * u

    if float(restore_beta) > 0.0 and d_cent_mean is not None and d_rawlp_mean is not None:
        v_all = np.concatenate([v_cent, v_rawlp_mean], axis=0)
        d_vec = np.concatenate([np.asarray(d_cent_mean, dtype=np.float64), np.asarray(d_rawlp_mean, dtype=np.float64)])
        g_v = v_all @ v_all.T
        g_v[np.arange(g_v.shape[0]), np.arange(g_v.shape[0])] += 1e-6 * float(np.mean(np.diag(g_v)) + 1e-12)
        w_rest = np.linalg.solve(g_v, d_vec)
        delta_gh = (float(restore_beta) / float(max(1, b_sz * t_len))) * (w_rest @ v_all)
        gh = gh + delta_gh.reshape(1, 1, d_dim)

    gh_f32 = gh.astype(np.float32)
    gh_post_mean = np.mean(gh_f32.astype(np.float64), axis=(0, 1))
    post_cent_proj = float(np.max(np.abs(gh_post_mean @ v_cent.T)))
    if per_token_rawlp and ep_w is not None:
        post_rawlp_proj = float(
            np.max(np.abs((gh_post_mean @ w_anc.T) - np.mean(np.sum(gh_f32.astype(np.float64) * ep_w, axis=-1))))
        )
    else:
        post_rawlp_proj = float(np.max(np.abs(gh_post_mean @ v_rawlp_mean.T)))

    return gh_f32, {
        "r_eff": float(q_mat.shape[1]),
        "pre_cent_proj": pre_cent_proj,
        "post_cent_proj": post_cent_proj,
        "pre_rawlp_proj": pre_rawlp_proj,
        "post_rawlp_proj": post_rawlp_proj,
    }


def separated_rms_dual_scale_step(
    grads_svh: Mapping[str, np.ndarray],
    best_svh: Mapping[str, np.ndarray],
    init_svh: Mapping[str, np.ndarray],
    *,
    grads_suh: Optional[Mapping[str, np.ndarray]] = None,
    best_suh: Optional[Mapping[str, np.ndarray]] = None,
    init_suh: Optional[Mapping[str, np.ndarray]] = None,
    split_dense_routed: bool = True,
    lr_dense: float = 8.0e-5,
    lr_routed: float = 8.0e-5,
    lr_suh_mult: float = 0.5,
    max_clamp: float = 0.015,
    anchor_wd: float = 2e-3,
    tie_gate_up_suh: bool = True,
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]], Dict[str, float]]:
    """Dense/Routed RMS-separated dual (svh, suh) FP16 trust-region step preserving gate.suh == up.suh."""

    def _rms(gmap: Mapping[str, np.ndarray], filter_routed: Optional[bool]) -> float:
        sq_sum, cnt = 0.0, 0
        for k, g in gmap.items():
            if filter_routed is not None and ((".mlp.experts." in k) != filter_routed):
                continue
            gf = np.asarray(g, dtype=np.float32)
            nz = np.abs(gf) > 1e-12
            if np.any(nz):
                sq_sum += float(np.sum(gf[nz].astype(np.float64) ** 2))
                cnt += int(np.sum(nz))
        return math.sqrt(sq_sum / max(1, cnt)) if cnt > 0 else 1.0

    def _apply_rel_step(
        vec_cur: np.ndarray,
        vec_init: np.ndarray,
        g_norm: np.ndarray,
        lr: float,
        *,
        require_positive: bool = True,
        name: str = "",
    ) -> Tuple[np.ndarray, int]:
        cur_f16 = np.asarray(vec_cur, dtype=np.float16)
        vf = cur_f16.astype(np.float32)
        vi = np.asarray(vec_init, dtype=np.float16).astype(np.float32)
        if not (np.all(np.isfinite(vf)) and np.all(np.isfinite(vi))):
            raise ValueError(f"separated_rms_dual_scale_step: non-finite FP16 scale input for {name!r}")
        n_g = g_norm.size
        out_v = vf.copy()
        cur_s = vf[:n_g]
        ini_s = vi[:n_g]
        rel_cur = (cur_s - ini_s) / np.maximum(np.abs(ini_s), np.float32(1e-7))
        step = np.clip(-np.float32(lr) * g_norm - np.float32(anchor_wd * lr) * rel_cur, -max_clamp * 0.5, max_clamp * 0.5)
        new_rel = np.clip(rel_cur + step, -max_clamp, max_clamp)
        out_v[:n_g] = ini_s * (np.float32(1.0) + new_rel)
        if not np.all(np.isfinite(out_v)) or np.any(np.abs(out_v) > np.float32(65504.0)):
            raise ValueError(
                f"separated_rms_dual_scale_step: FP16 overflow or non-finite scale for {name!r} "
                f"(max_abs={float(np.max(np.abs(out_v))):.6g})"
            )
        out_16 = out_v.astype(np.float16)
        out_f32 = out_16.astype(np.float32)
        if not np.all(np.isfinite(out_16)):
            raise ValueError(f"separated_rms_dual_scale_step: non-finite FP16 scale produced for {name!r}")
        if require_positive:
            if np.any(out_f32 <= 0.0):
                raise ValueError(f"separated_rms_dual_scale_step: non-positive FP16 svh scale produced for {name!r}")
        else:
            if np.any(out_f32 == 0.0):
                raise ValueError(f"separated_rms_dual_scale_step: zero FP16 suh scale produced for {name!r}")
        n_chg = int(np.count_nonzero(out_16.view(np.uint16) != cur_f16.view(np.uint16)))
        return out_16, n_chg

    if split_dense_routed:
        rms_dense_v = max(_rms(grads_svh, False), 1e-12)
        rms_routed_v = max(_rms(grads_svh, True), 1e-12)
    else:
        rms_all_v = max(_rms(grads_svh, None), 1e-12)
        rms_dense_v = rms_routed_v = rms_all_v

    cand_svh: Dict[str, np.ndarray] = {}
    chg_dense_v = tot_dense_v = chg_routed_v = tot_routed_v = 0
    for k, sv0 in best_svh.items():
        if k not in grads_svh or not np.all(np.isfinite(grads_svh[k])):
            cand_svh[k] = np.asarray(sv0, dtype=np.float16).copy()
            continue
        is_rt = ".mlp.experts." in k
        g_norm = np.asarray(grads_svh[k], dtype=np.float32) / np.float32(rms_routed_v if is_rt else rms_dense_v)
        lr = float(lr_routed if (split_dense_routed and is_rt) else lr_dense)
        sv_new, n_chg = _apply_rel_step(sv0, init_svh[k], g_norm, lr, require_positive=True, name=f"{k}.svh")
        cand_svh[k] = sv_new
        if is_rt:
            chg_routed_v += n_chg
            tot_routed_v += sv_new.size
        else:
            chg_dense_v += n_chg
            tot_dense_v += sv_new.size

    cand_suh: Optional[Dict[str, np.ndarray]] = None
    chg_suh = tot_suh = 0
    if grads_suh is not None and best_suh is not None and init_suh is not None:
        eff_g_suh: Dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.float32).copy()
            for k, v in grads_suh.items()
            if np.all(np.isfinite(v))
        }
        if tie_gate_up_suh:
            for k in list(eff_g_suh.keys()):
                if k.endswith(".gate_proj") and ".mlp.experts." in k:
                    k_up = k[: -len(".gate_proj")] + ".up_proj"
                    if k_up in eff_g_suh:
                        avg = 0.5 * (eff_g_suh[k] + eff_g_suh[k_up])
                        eff_g_suh[k] = avg
                        eff_g_suh[k_up] = avg.copy()
        if split_dense_routed:
            rms_dense_u = max(_rms(eff_g_suh, False), 1e-12)
            rms_routed_u = max(_rms(eff_g_suh, True), 1e-12)
        else:
            rms_all_u = max(_rms(eff_g_suh, None), 1e-12)
            rms_dense_u = rms_routed_u = rms_all_u

        cand_suh = {}
        for k, su0 in best_suh.items():
            su_arr = np.asarray(su0)
            if k not in eff_g_suh or su_arr.dtype != np.float16:
                cand_suh[k] = su_arr.copy()
                continue
            is_rt = ".mlp.experts." in k
            g_norm = eff_g_suh[k] / np.float32(rms_routed_u if is_rt else rms_dense_u)
            lr = float(lr_routed if (split_dense_routed and is_rt) else lr_dense) * float(lr_suh_mult)
            su_new, n_chg = _apply_rel_step(su_arr, init_suh[k], g_norm, lr, require_positive=False, name=f"{k}.suh")
            cand_suh[k] = su_new
            chg_suh += n_chg
            tot_suh += su_new.size

    stats = {
        "rms_dense_v": rms_dense_v,
        "rms_routed_v": rms_routed_v,
        "dense_to_routed_rms_ratio": rms_dense_v / max(rms_routed_v, 1e-12),
        "frac_chg_dense_v": chg_dense_v / max(1, tot_dense_v),
        "frac_chg_routed_v": chg_routed_v / max(1, tot_routed_v),
        "frac_chg_suh": chg_suh / max(1, tot_suh),
    }
    return cand_svh, cand_suh, stats


def check_fkl_wt2_guard(
    wt2_pre: Mapping[str, Any],
    wt2_post: Mapping[str, Any],
    *,
    val_pre: Optional[Mapping[str, Any]] = None,
    val_post: Optional[Mapping[str, Any]] = None,
    eos_limit: float = DEFAULT_FKL_EOS_LIMIT,
    wt2_eos_limit: float = DEFAULT_FKL_WT2_EOS_LIMIT,
    max_wt2_kl_regress: Optional[float] = None,
) -> Tuple[bool, str]:
    """Fail-closed post-FKL relative WT2/val acceptance guard (max(1.5, 0.025 * pre_kl) and eos_limit <= 0.145)."""
    pre_kl = float(wt2_pre["forward_kl_mnat"])
    post_kl = float(wt2_post["forward_kl_mnat"])
    pre_eos = float(wt2_pre["eos_worst_combined"])
    post_eos = float(wt2_post["eos_worst_combined"])
    eos_lim = float(eos_limit)
    wt2_eos_lim = float(wt2_eos_limit)
    for name, val in (
        ("wt2_pre.forward_kl_mnat", pre_kl),
        ("wt2_post.forward_kl_mnat", post_kl),
        ("wt2_pre.eos_worst_combined", pre_eos),
        ("wt2_post.eos_worst_combined", post_eos),
        ("eos_limit", eos_lim),
        ("wt2_eos_limit", wt2_eos_lim),
    ):
        if not math.isfinite(val):
            return False, f"non-finite metric {name}={val}"
    eff_max_regress = max(1.5, 0.025 * pre_kl) if max_wt2_kl_regress is None else float(max_wt2_kl_regress)
    if not math.isfinite(eff_max_regress):
        return False, f"non-finite metric max_wt2_kl_regress={eff_max_regress}"

    if post_eos > wt2_eos_lim and post_eos > pre_eos + 0.005:
        return False, f"wt2_eos={post_eos:.4f} > limit {wt2_eos_lim:.3f} (pre={pre_eos:.4f})"
    if post_kl > pre_kl + eff_max_regress:
        return False, f"wt2_kl regressed {pre_kl:.4f} -> {post_kl:.4f} (> +{eff_max_regress:.2f} mnat)"

    if val_pre is not None:
        for k_chk in ("eos_worst_combined", "forward_kl_mnat"):
            if k_chk in val_pre and not math.isfinite(float(val_pre[k_chk])):
                return False, f"non-finite metric val_pre.{k_chk}={val_pre[k_chk]}"
    if val_post is not None:
        for k_chk in ("eos_worst_combined", "forward_kl_mnat"):
            if k_chk in val_post and not math.isfinite(float(val_post[k_chk])):
                return False, f"non-finite metric val_post.{k_chk}={val_post[k_chk]}"

    if val_pre is not None and val_post is not None:
        val_pre_eos = float(val_pre.get("eos_worst_combined", 0.0))
        val_post_eos = float(val_post.get("eos_worst_combined", 0.0))
        if not math.isfinite(val_pre_eos):
            return False, f"non-finite metric val_pre.eos_worst_combined={val_pre_eos}"
        if not math.isfinite(val_post_eos):
            return False, f"non-finite metric val_post.eos_worst_combined={val_post_eos}"
        if val_post_eos > eos_lim and val_post_eos > val_pre_eos + 0.005:
            return False, f"val_eos={val_post_eos:.4f} > limit {eos_lim:.3f} (pre={val_pre_eos:.4f})"
    return True, "OK"


def heal_linear_stack_forward_kl(
    forward_fn: Callable[[Mapping[str, np.ndarray], np.ndarray], np.ndarray],
    orig_weights: Mapping[str, np.ndarray],
    q_weights: Mapping[str, np.ndarray],
    calib_inputs: Sequence[np.ndarray],
    *,
    steps: int = 24,
    lr: float = 0.25,
    min_valid_kl: float = MIN_VALID_PREHEAL_KL,
    cache_bf16_teacher: bool = True,
    teacher_logits_override: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Apply +0 B per-layer scalar scale healing minimizing forward KL against unmodified teacher."""
    if not calib_inputs:
        raise ValueError("calib_inputs must be non-empty")
    keys = sorted(q_weights.keys())
    if not keys:
        raise ValueError("q_weights must be non-empty")

    orig_snap = {k: np.array(v, dtype=np.float32, copy=True) for k, v in orig_weights.items()}
    q_snap = {k: np.array(v, dtype=np.float32, copy=True) for k, v in q_weights.items()}

    if teacher_logits_override is not None:
        if len(teacher_logits_override) != len(calib_inputs):
            raise ValueError("teacher_logits_override length must match calib_inputs")
        teacher_logits = [
            round_to_bf16_f32(t) if cache_bf16_teacher else np.asarray(t, dtype=np.float32).copy()
            for t in teacher_logits_override
        ]
        teacher_cached_before_overwrite = False
    else:
        teacher_logits = []
        for x in calib_inputs:
            tl = forward_fn(orig_snap, x)
            teacher_logits.append(
                round_to_bf16_f32(tl) if cache_bf16_teacher else np.asarray(tl, dtype=np.float32).copy()
            )
        teacher_cached_before_overwrite = True

    def _eval_kl(w_map: Mapping[str, np.ndarray]) -> float:
        total = 0.0
        for x, tl in zip(calib_inputs, teacher_logits):
            sl = forward_fn(w_map, x)
            total += forward_kl_from_logits(tl, sl)
        return total / float(len(calib_inputs))

    val_before = _eval_kl(q_snap)
    if not np.isfinite(val_before) or val_before <= float(min_valid_kl):
        raise RuntimeError(
            f"Healer self-teacher / teacher-overwrite bug detected: "
            f"val_score_before={val_before:.3e} <= {float(min_valid_kl):.3e}"
        )

    scales: Dict[str, float] = {k: 1.0 for k in keys}
    best_scales = dict(scales)
    best_kl = val_before
    best_step = 0
    step_size = float(lr)

    def _apply_scales(sc: Mapping[str, float]) -> Dict[str, np.ndarray]:
        out = dict(q_snap)
        for k, g in sc.items():
            out[k] = q_snap[k] * np.float32(g)
        return out

    for st in range(1, max(int(steps), 1) + 1):
        improved_this_step = False
        for k in keys:
            cur_g = scales[k]
            best_local_g = cur_g
            best_local_kl = best_kl
            for delta in (-step_size, step_size):
                cand_g = float(np.clip(cur_g * math.exp(delta), 0.5, 2.0))
                if abs(cand_g - cur_g) < 1e-6:
                    continue
                scales[k] = cand_g
                kl = _eval_kl(_apply_scales(scales))
                if np.isfinite(kl) and kl < best_local_kl - 1e-9:
                    best_local_kl = kl
                    best_local_g = cand_g
            scales[k] = best_local_g
            if best_local_kl < best_kl - 1e-9:
                best_kl = best_local_kl
                best_scales = dict(scales)
                best_step = st
                improved_this_step = True
        if not improved_this_step:
            step_size *= 0.5
            if step_size < 1e-4:
                break

    healed_weights = _apply_scales(best_scales) if best_kl < val_before else q_snap
    heal_improved = bool(best_kl < val_before)
    meta: Dict[str, Any] = {
        "teacher_cached_before_overwrite": teacher_cached_before_overwrite,
        "teacher_bf16_rounded": bool(cache_bf16_teacher),
        "val_score_before": float(val_before),
        "val_score_after": float(best_kl),
        "delta_kl": float(best_kl - val_before),
        "best_step": int(best_step),
        "heal_improved": heal_improved,
        "g_scales": {k: round(float(best_scales[k]), 6) for k in keys},
        "extra_bytes": 0,
    }
    return healed_weights, meta
