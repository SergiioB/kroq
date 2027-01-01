# SPDX-License-Identifier: Apache-2.0
"""KroQ Turbo v2 batched MoE trellis driver (epoch_g=8, hetero H_down, gate+up/down split) and multi-GPU LPT sharding."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import subprocess
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .format import tensor_core_perm_256
from .native import batch_cholesky_ldl16

DEFAULT_MAX_MATRICES = 512
DEFAULT_MEM_BUDGET_MB = 16384.0
DEFAULT_OS_EPOCH_G = 8


def run_batched_one_sided_ldlq(
    wt_scaled: np.ndarray,
    l_in_t: np.ndarray,
    encode_tiles_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    words_per_tile: int,
    *,
    epoch_g: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Batched one-sided LDLQ with lazy epoch_g=8 deferred error-feedback flush.

    Groups consecutive tile-rows into epochs of width epoch_g (default 8 when K >= 1024),
    accumulating error rows and flushing in one larger matrix multiply with exact algebraic
    equivalence to epoch_g=1.

    Parameters
    ----------
    wt_scaled : np.ndarray
        Float32 array of shape [E, K, N] (K and N divisible by 16).
    l_in_t : np.ndarray
        Float32 transposed block-16 LDL factor of shape [E, K, K] (upper block-triangular).
    encode_tiles_fn : callable
        Maps [E * (N/16), 256] float32 permuted tiles -> (q_tiles [rows, 256] f32, pk [rows, words] u16).
    words_per_tile : int
        Packed uint16 words per 256-weight tile (n16).
    epoch_g : int, optional
        Deferred flush width (default 8 when K >= 1024 else 1).
    """
    wt = np.ascontiguousarray(wt_scaled, dtype=np.float32)
    lin_t = np.ascontiguousarray(l_in_t, dtype=np.float32)
    e_cnt, k_dim, n_dim = int(wt.shape[0]), int(wt.shape[1]), int(wt.shape[2])
    if (k_dim % 16) != 0 or (n_dim % 16) != 0:
        raise ValueError(f"Expected K and N divisible by 16, got ({k_dim}, {n_dim})")
    if lin_t.shape != (e_cnt, k_dim, k_dim):
        raise ValueError(f"l_in_t shape {lin_t.shape} != ({e_cnt}, {k_dim}, {k_dim})")

    tiles_k, tiles_n = k_dim // 16, n_dim // 16
    words = int(words_per_tile)
    if epoch_g is None:
        eg = DEFAULT_OS_EPOCH_G if k_dim >= 1024 else 1
    else:
        eg = max(1, int(epoch_g))

    perm_a, perm_i = tensor_core_perm_256()
    qt_ekn = np.zeros((e_cnt, k_dim, n_dim), dtype=np.float32)
    f_buf = np.zeros((e_cnt, k_dim, n_dim), dtype=np.float32)
    stream = np.empty((e_cnt, tiles_k, tiles_n, words), dtype=np.uint16)
    e_acc = np.empty((e_cnt, min(k_dim, eg * 16), n_dim), dtype=np.float32) if eg > 1 else None

    rows = e_cnt * tiles_n
    calls = 0
    total_tiles = 0

    for ti_hi in range(tiles_k - 1, -1, -eg):
        ti_lo = max(0, ti_hi - eg + 1)
        ep_b0 = ti_lo * 16
        ep_b1 = (ti_hi + 1) * 16
        ep_len = ep_b1 - ep_b0
        for ti in range(ti_hi, ti_lo - 1, -1):
            bi, bj = ti * 16, (ti + 1) * 16
            blk = (wt[:, bi:bj, :] + f_buf[:, bi:bj, :]).reshape(e_cnt, 16, tiles_n, 16).transpose(0, 2, 1, 3)
            blk_perm = blk.reshape(rows, 256)[:, perm_a]
            q_tiles, pk_tiles = encode_tiles_fn(blk_perm)
            stream[:, ti, :, :] = np.asarray(pk_tiles, dtype=np.uint16).reshape(e_cnt, tiles_n, words)
            calls += 1
            total_tiles += rows

            qw_perm = np.asarray(q_tiles, dtype=np.float32)[:, perm_i].reshape(e_cnt, tiles_n, 16, 16).transpose(0, 2, 1, 3)
            qw_mat = qw_perm.reshape(e_cnt, 16, n_dim)
            qt_ekn[:, bi:bj, :] = qw_mat

            if eg > 1:
                if bi > ep_b0 or ep_b0 > 0:
                    err = wt[:, bi:bj, :] - qw_mat
                    if bi > ep_b0:
                        f_buf[:, ep_b0:bi, :] += np.matmul(lin_t[:, ep_b0:bi, bi:bj], err)
                    if ep_b0 > 0 and e_acc is not None:
                        e_acc[:, bi - ep_b0 : bj - ep_b0, :] = err
            else:
                if bi > 0:
                    err = wt[:, bi:bj, :] - qw_mat
                    f_buf[:, :bi, :] += np.matmul(lin_t[:, :bi, bi:bj], err)

        if eg > 1 and ep_b0 > 0 and e_acc is not None:
            f_buf[:, :ep_b0, :] += np.matmul(lin_t[:, :ep_b0, ep_b0:ep_b1], e_acc[:, :ep_len, :])

    stats = {
        "mode": "one_sided_batched",
        "experts_batched": e_cnt,
        "calls": calls,
        "tiles": total_tiles,
        "max_tiles_per_call": rows,
        "waves": tiles_k,
        "epoch_g": eg,
    }
    return qt_ekn, stream.reshape(e_cnt, tiles_k * tiles_n, words), stats


def scaled_ldl_in_hetero_batched(
    h_list: Sequence[np.ndarray],
    su_batch: np.ndarray,
    sigma_reg_list: Sequence[float],
    *,
    apply_h128: bool = True,
    so_path: Optional[str | Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched transposed block-LDL(16) L_in_T for experts with distinct H_down^(e) Hessians."""
    b_cnt = len(h_list)
    if b_cnt == 0:
        raise ValueError("h_list must be non-empty")
    h_stack = np.stack([np.asarray(h, dtype=np.float32) for h in h_list], axis=0)
    su_arr = np.asarray(su_batch, dtype=np.float32)
    sreg_arr = np.asarray(sigma_reg_list, dtype=np.float32).reshape(b_cnt)
    return batch_cholesky_ldl16(
        h_stack, su_all=su_arr, sigma_reg_all=sreg_arr, apply_h128=apply_h128, so_path=so_path
    )


def split_moe_expert_jobs(
    jobs: Sequence[Mapping[str, Any]],
) -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]]]:
    """Split routed MoE jobs into (gate_up_jobs, down_jobs) for homogeneous shape batching."""
    gu_jobs: List[Mapping[str, Any]] = []
    dn_jobs: List[Mapping[str, Any]] = []
    for job in jobs:
        name = str(job.get("name") or job.get("fb") or job.get("layer_name") or "")
        proj_kind = str(job.get("proj_kind") or "")
        if proj_kind == "down_proj" or name.endswith(".down_proj") or ".down_proj." in name:
            dn_jobs.append(job)
        else:
            gu_jobs.append(job)
    return gu_jobs, dn_jobs


def _estimate_batch_bytes(e_cnt: int, k_pad: int, n_pad: int, n16: int, path_kind: str) -> int:
    per = 3 * k_pad * n_pad * 4
    if path_kind != "rtn":
        per += k_pad * k_pad * 4
    if path_kind == "two_sided_wavefront":
        per += n_pad * 128 * 4
    n_tiles = (k_pad // 16) * (n_pad // 16)
    per += n_tiles * max(int(n16), 1) * 2
    per += 256 * 4 * 64
    return int(e_cnt * per)


def plan_expert_batches(
    jobs: Sequence[Mapping[str, Any]],
    *,
    max_matrices: int = DEFAULT_MAX_MATRICES,
    mem_budget_mb: float = DEFAULT_MEM_BUDGET_MB,
) -> List[List[int]]:
    """Group compatible MoE expert jobs by (shape, n16, path_kind) and split into memory-bounded batches."""
    groups: "OrderedDict[Tuple[int, int, int, str], List[int]]" = OrderedDict()
    for i, job in enumerate(jobs):
        shape = job.get("shape")
        if shape is None and "W" in job:
            shape = tuple(int(d) for d in np.asarray(job["W"]).shape)
        if shape is None or len(shape) != 2:
            raise ValueError(f"Job {i} missing 2D shape or W")
        n_out, k_in = int(shape[0]), int(shape[1])
        n_pad = ((n_out + 127) // 128) * 128
        k_pad = ((k_in + 127) // 128) * 128
        n16 = int(job.get("n16", int(round(float(job.get("target_bpw", 3.0)) * 16.0))))
        path_kind = str(job.get("path_kind", "one_sided"))
        key = (n_pad, k_pad, n16, path_kind)
        groups.setdefault(key, []).append(i)

    budget_bytes = int(float(mem_budget_mb) * 1024.0 * 1024.0)
    out: List[List[int]] = []
    for (n_pad, k_pad, n16, path_kind), idxs in groups.items():
        per_e = _estimate_batch_bytes(1, k_pad, n_pad, n16, path_kind)
        by_mem = max(1, int(budget_bytes // max(per_e, 1)))
        cap = max(1, min(int(max_matrices), by_mem, len(idxs)))
        n_chunks = int(math.ceil(len(idxs) / float(cap)))
        base = len(idxs) // n_chunks
        rem = len(idxs) % n_chunks
        pos = 0
        for ci in range(n_chunks):
            sz = base + (1 if ci < rem else 0)
            out.append(list(idxs[pos : pos + sz]))
            pos += sz
    return out


# =========================================================================
# Multi-GPU Longest-Processing-Time (LPT) Dynamic Work-Stealing Sharding
# =========================================================================
_N16_COST_WEIGHT: Dict[int, float] = {
    32: 0.90,
    40: 0.95,
    48: 1.00,
    56: 1.05,
    64: 1.10,
    72: 1.35,
    80: 1.45,
    88: 1.95,
    96: 2.25,
}


def compute_layer_lpt_weights(
    plan: Mapping[str, Any],
    n_layers: Optional[int] = None,
) -> List[Tuple[int, float]]:
    """Estimate per-layer Stage-2 compute weight and return [(layer_idx, weight), ...] sorted DESC (LPT)."""
    routed_map: Mapping[str, int] = plan.get("routed_n16_map") or {}
    dense_map: Mapping[str, int] = plan.get("dense_n16_map") or {}
    i8_moe = set(int(x) for x in plan.get("i8_g128_moe_layers", []))

    if n_layers is None:
        max_l = -1
        for stem in list(routed_map.keys()) + list(dense_map.keys()):
            m = re.search(r"\.layers\.(\d+)\.", stem)
            if m:
                max_l = max(max_l, int(m.group(1)))
        for li in i8_moe:
            max_l = max(max_l, li)
        n_layers = max(max_l + 1, 1)

    layer_rt = [0.0] * int(n_layers)
    layer_dn = [0.0] * int(n_layers)
    layer_cnt = [0] * int(n_layers)
    for stem, n16 in routed_map.items():
        m = re.search(r"\.layers\.(\d+)\.", stem)
        if m:
            li = int(m.group(1))
            if 0 <= li < n_layers:
                layer_rt[li] += _N16_COST_WEIGHT.get(int(n16), 1.0 + max(0, int(n16) - 64) * 0.04)
                layer_cnt[li] += 1
    for stem, n16 in dense_map.items():
        m = re.search(r"\.layers\.(\d+)\.", stem)
        if m:
            li = int(m.group(1))
            if 0 <= li < n_layers:
                layer_dn[li] += 3.0 * _N16_COST_WEIGHT.get(int(n16), 1.5)

    weights: List[Tuple[int, float]] = []
    for li in range(int(n_layers)):
        denom = float(max(layer_cnt[li], 1))
        if li in i8_moe:
            w = 1.0 + layer_dn[li] / denom
        else:
            w = (layer_rt[li] + layer_dn[li]) / denom
            if w <= 0.0:
                w = 1.0
        weights.append((li, round(w, 4)))
    weights.sort(key=lambda kv: (-kv[1], kv[0]))
    return weights


def simulate_lpt_balance(
    lpt_weights: Sequence[Tuple[int, float]],
    n_gpus: int = 2,
) -> Dict[str, Any]:
    """Simulate greedy LPT makespan assignment across n_gpus and report load imbalance %."""
    g_cnt = max(1, int(n_gpus))
    loads = [0.0] * g_cnt
    assign: List[List[int]] = [[] for _ in range(g_cnt)]
    for li, w in lpt_weights:
        gi = int(np.argmin(loads))
        loads[gi] += float(w)
        assign[gi].append(int(li))
    mean_load = sum(loads) / float(g_cnt)
    imbal_pct = ((max(loads) - min(loads)) / max(mean_load, 1e-12)) * 100.0 if g_cnt > 1 else 0.0
    return {
        "n_gpus": g_cnt,
        "gpu_loads": [round(x, 4) for x in loads],
        "gpu_layers": assign,
        "imbalance_pct": round(imbal_pct, 4),
    }


class LPTLayerQueue:
    """Atomic fcntl.flock-guarded persistent JSON dynamic work-stealing queue for multi-GPU workers."""

    def __init__(self, queue_path: str | Path) -> None:
        self.queue_path = Path(queue_path)
        self.lock_path = self.queue_path.with_suffix(".lock")

    def init(self, pending_layers: Sequence[int], layer_weights: Mapping[int, float]) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "kroq.turbo_v2.lpt_queue.v1",
            "pending": [int(x) for x in pending_layers],
            "weights": {str(int(k)): float(v) for k, v in layer_weights.items()},
            "claimed": {},
            "done": {},
        }
        tmp = self.queue_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.queue_path)

    def claim(self, gpu_id: int) -> Optional[int]:
        """Atomically pop the highest-priority pending layer for gpu_id."""
        with self.lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                data = json.loads(self.queue_path.read_text(encoding="utf-8"))
                pending = data.get("pending", [])
                if not pending:
                    return None
                lidx = int(pending.pop(0))
                data.setdefault("claimed", {})[str(lidx)] = {
                    "gpu": int(gpu_id),
                    "ts": round(time.time(), 3),
                }
                tmp = self.queue_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                tmp.replace(self.queue_path)
                return lidx
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def mark_done(self, layer_idx: int, gpu_id: int, wall_s: float) -> None:
        with self.lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                data = json.loads(self.queue_path.read_text(encoding="utf-8"))
                data.setdefault("done", {})[str(int(layer_idx))] = {
                    "gpu": int(gpu_id),
                    "wall_s": round(float(wall_s), 3),
                }
                tmp = self.queue_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                tmp.replace(self.queue_path)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def snapshot(self) -> Dict[str, Any]:
        return json.loads(self.queue_path.read_text(encoding="utf-8"))


def parse_gpu_list(gpus: str | Sequence[int]) -> List[int]:
    """Validate distinct non-negative GPU indices for multi-GPU LPT sharding."""
    if isinstance(gpus, str):
        ids = [int(x.strip()) for x in gpus.split(",") if x.strip() != ""]
    else:
        ids = [int(x) for x in gpus]
    if not ids or len(set(ids)) != len(ids) or any(g < 0 for g in ids):
        raise ValueError(f"Fail-closed: gpus must list distinct non-negative GPU IDs, got {gpus!r}")
    return ids


def build_multi_gpu_lpt_commands(
    worker_cmd_prefix: Sequence[str],
    gpus: str | Sequence[int],
    *,
    queue_path: str | Path,
    use_qep: bool = False,
    lock_dir: str | Path = "/tmp",
    lock_prefix: str = "kroq-gpu",
    lock_timeout_s: int = 7200,
    affinity_env_var: str = "ZE_AFFINITY_MASK",
) -> List[Tuple[int, List[str]]]:
    """Build lock-safe per-GPU flock worker commands for --dual-gpu-lpt / multi-GPU LPT sharding.

    Refuses concurrent sharding fail-closed when sequential QEP (use_qep=True) is active.
    """
    if use_qep:
        raise ValueError("Fail-closed: --dual-gpu-lpt requires use_qep=False (QEP is strictly sequential across layers)")
    gpu_ids = parse_gpu_list(gpus)
    lock_root = Path(lock_dir)
    cmds: List[Tuple[int, List[str]]] = []
    for g in gpu_ids:
        lock_file = lock_root / f"{lock_prefix}{g}.lock"
        cmd = [
            "flock",
            "-w",
            str(int(lock_timeout_s)),
            str(lock_file),
            "env",
            f"{affinity_env_var}={g}",
            *list(worker_cmd_prefix),
            "--lpt-queue-file",
            str(queue_path),
            "--gpu",
            str(g),
        ]
        cmds.append((g, cmd))
    return cmds


def run_multi_gpu_lpt(
    plan: Mapping[str, Any],
    worker_cmd_prefix: Sequence[str],
    gpus: str | Sequence[int],
    *,
    work_dir: str | Path,
    shards_dir: str | Path,
    n_layers: Optional[int] = None,
    use_qep: bool = False,
    force_recompute: bool = False,
    lock_dir: str | Path = "/tmp",
    lock_prefix: str = "kroq-gpu",
    lock_timeout_s: int = 7200,
    affinity_env_var: str = "ZE_AFFINITY_MASK",
) -> Dict[str, Any]:
    """Host-side CPU orchestrator spawning one lock-isolated worker per GPU over a shared LPT queue."""
    work_p = Path(work_dir)
    shards_p = Path(shards_dir)
    logs_p = work_p / "lpt_logs"
    work_p.mkdir(parents=True, exist_ok=True)
    shards_p.mkdir(parents=True, exist_ok=True)
    logs_p.mkdir(parents=True, exist_ok=True)

    lpt_weights = compute_layer_lpt_weights(plan, n_layers=n_layers)
    weight_map = dict(lpt_weights)
    pending: List[int] = []
    skipped: List[int] = []
    for li, _w in lpt_weights:
        sp = shards_p / f"layer_{li:02d}.pt"
        if sp.is_file() and not force_recompute:
            skipped.append(li)
        else:
            pending.append(li)

    tier_tag = str(plan.get("tier_tag", "kroq"))
    queue = LPTLayerQueue(work_p / f"lpt_queue_{tier_tag}.json")
    queue.init(pending, weight_map)
    cmds = build_multi_gpu_lpt_commands(
        worker_cmd_prefix,
        gpus,
        queue_path=queue.queue_path,
        use_qep=use_qep,
        lock_dir=lock_dir,
        lock_prefix=lock_prefix,
        lock_timeout_s=lock_timeout_s,
        affinity_env_var=affinity_env_var,
    )

    t0 = time.perf_counter()
    if pending:
        procs: List[Tuple[int, subprocess.Popen, Any, Path]] = []
        for g, cmd in cmds:
            log_path = logs_p / f"stage2_{tier_tag}_gpu{g}.log"
            fh = log_path.open("wb")
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
            procs.append((g, proc, fh, log_path))
        bad: List[Tuple[int, int, str]] = []
        for g, proc, fh, log_path in procs:
            rc = proc.wait()
            fh.close()
            if rc != 0:
                bad.append((g, rc, str(log_path)))
        if bad:
            raise RuntimeError(f"Fail-closed: multi-GPU LPT worker failure(s): {bad}")

    return {
        "tier_tag": tier_tag,
        "gpus": [g for g, _ in cmds],
        "pending_count": len(pending),
        "skipped_count": len(skipped),
        "wall_s": round(time.perf_counter() - t0, 3),
        "queue_path": str(queue.queue_path),
        "done": queue.snapshot().get("done", {}),
    }
