# SPDX-License-Identifier: Apache-2.0
"""+0 B forward-KL healing reference with pre-overwrite BF16 teacher caching."""

from __future__ import annotations

import math

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Fail-closed threshold rejecting silent teacher-overwrite bugs (KL(quant || quant) ~ 1e-6).
MIN_VALID_PREHEAL_KL = 1e-4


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
    """Apply +0 B per-layer scalar scale healing minimizing forward KL against unmodified teacher.

    Forward-KL healing invariants enforced fail-closed:
      1. Teacher logits are ALWAYS cached from unmodified `orig_weights` (BF16-rounded when
         `cache_bf16_teacher=True`) BEFORE evaluating or modifying quantized weights `q_weights`.
      2. `val_score_before` is computed with `q_weights` against those cached teacher logits.
      3. Fail-closed guard raises RuntimeError if `val_score_before <= min_valid_kl`
         (catches teacher-overwrite / self-teacher no-op bugs where KL(quant || quant) ~ 0).
      4. Scale parameters (`g_scale` per layer, folded at +0 B into weights) are accepted ONLY
         when `val_score_after < val_score_before`, reporting `heal_improved=True`.
    """
    if not calib_inputs:
        raise ValueError("calib_inputs must be non-empty")
    keys = sorted(q_weights.keys())
    if not keys:
        raise ValueError("q_weights must be non-empty")

    # Step 1: Cache unmodified BF16 teacher logits BEFORE touching quantized weights.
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

    # Step 2: Evaluate TRUE unhealed quantized model KL against cached teacher logits.
    val_before = _eval_kl(q_snap)

    # Step 3: Fail-closed self-teacher guard.
    if not np.isfinite(val_before) or val_before <= float(min_valid_kl):
        raise RuntimeError(
            f"Healer self-teacher / teacher-overwrite bug detected: "
            f"val_score_before={val_before:.3e} <= {float(min_valid_kl):.3e}"
        )

    # Step 4: Optimize +0 B per-layer multiplicative scale factors g_k via coordinate search.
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
