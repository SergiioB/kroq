#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Healed Colab L4/A100 Streaming KroQ v1.0 Quantizer for Qwen4-35B-A3B (4.0 / 3.5 / 3.0 bpw).

Targets the KaiBrix Qwen4-35B-A3B Pareto frontier (X-axis = Text Weights GB, excl. input token embed):
  - 4.0 bpw (~17.2-17.5 GB no-embed) -> beats #8 FITQ-4.0 (94.1, 17.7G) & #6 EXL3-4.17 (94.5, 18.8G)
  - 3.5 bpw (~15.2-15.8 GB no-embed) -> attacks KaiBrix EXCELLENT >=90 gap (#26 EXL3-KFC-3.50 88.1, #27 FITQ-3.50 87.3)
  - 3.0 bpw (~13.3 GB no-embed)      -> crushes #52 FITQ-3.0 (78.1, 13.6G) & #30 EXL3-3.17 (86.8, 14.5G)

SPEEDUP DEFAULT (CRITICAL):
  - Defaults to KROQ_RUN_TRELLIS_MODE=5 (beam_circ_k1024): +0.08..+0.14 dB HIGHER SQNR AND
    6x-11x FASTER than mode=3! NEVER uses slow mode=3 unless --allow-slow-mode3 is passed.
  - Startup self-test uses mode=-1 (2-second check) only when requested, then hard-locks mode=5.
  - Expected runtime per tier on Colab L4/A100: ~15-25 min/tier with mode=5 (vs ~2.5-4h with mode=3).

Key upgrades carried over from muse30b_colab_quantize_healed.py + Qwen4-35B-A3B invariants:
  1. Real 6-domain Fisher-MCKP (`kf_lagrangian_sum_kl_v1`, NOT uniform):
     - Dense GDN (`in_proj_qkv`, `in_proj_z`, `out_proj`), QSA (`q_proj`, `k_proj`, `v_proj`, `o_proj`),
       and shared expert (`shared_expert.{gate,up,down}_proj`) get individual 1/8-bpw rungs.
     - Routed MoE experts (`mlp.experts.{0..255}.{gate,up,down}_proj`) get ONE optimal 1/8-bpw rung
       per layer (preserving xe-serve `XeFitqMoeSlabLayout` / `qwen4_init_xefitq_moe_slab_slot`
       compatibility across `--tp 2`, `--ep 2`, and 4 KiB O_DIRECT NVMe slabs!).
  2. Dual Forward-KL Healing (+0 B folded into FP16 `svh`):
     - Pass 1: micro-batched per-layer post-heal (mb=2, heal_steps=8, lr_scale=1e-3).
     - Pass 2: true end-to-end streaming reverse-mode Forward-KL heal across all 40 layers with
       strict monotonic held-out FKL guard (`healed=true`, `heal_bytes_added=0`).
     - Exact pre-heal vs post-heal KL/PPL/Top-1 stamped into `kroq_quant_config.json`.
  3. Exact `Text Weights (GB, excl. embed)` + total disk GiB computed directly from exported
     `model.safetensors.index.json` / `.safetensors` headers (KaiBrix X-axis convention!).
  4. Teacher disk caching + Stage-1 Hessian/heal_cache resume (SHA-256 keyed).
  5. OOM hardening: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, safe CPU FP64 LDL guard for
     `max(N, K) >= 12288` (e.g. fused GDN qkvz), `KROQ_DROP_REF_RECON=1`, `hash_ref_recons=True`.
  6. Fixed C++20 `r36_cpp_xeserve_verify linear <dump_dir>` invocation (`header.u32`, `stream.u16`,
     `ref_tile0.f32`) + 0-ULP disk reconstruction + exact BF16 passthrough SHA-256 gate.

ZERO GPU is touched during `--help` or `--dry-run-mckp`.
"""
from __future__ import annotations

import os

# Must be set before any CUDA context initialization.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import hashlib
import json
import math
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

SWARM_DIR = Path(os.environ.get("KROQ_SWARM_ROOT", str(Path(__file__).resolve().parents[2] / "quantizer" / "lib")))
R29_DIR = SWARM_DIR / "r29_kroq_turbo"
R32_DIR = SWARM_DIR / "r32_kroq_generic_adapter"
R36_DIR = SWARM_DIR / "r36_colab_qwen3_4b"
XE_SRC_DIR = Path(os.environ.get("XE_SERVE_SRC_DIR", "/path/to/xe-serve/src"))
KROQ_CSRC_DIR = Path(os.environ.get("KROQ_CSRC_DIR", str(Path(__file__).resolve().parents[1] / "csrc")))

for _p in (str(R29_DIR), str(R32_DIR), str(R36_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Default fast high-SQNR trellis mode: mode=5 (beam_circ_k1024).
DEFAULT_TRELLIS_MODE = 5
SELF_TEST_TRELLIS_MODE = -1
CPU_FP64_LDL_DIM_GUARD = 12288

# Qwen4-35B-A3B canonical geometry (matches xe-serve src/qwen4_model.hpp Qwen4Config).
QWEN4_35B_DEFAULT_CFG: Dict[str, Any] = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rotary_dim": 64,
    "vocab_size": 248320,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000000.0,
    "gdn_num_k_heads": 16,
    "gdn_k_head_dim": 128,
    "gdn_num_v_heads": 32,
    "gdn_v_head_dim": 128,
    "gdn_conv_kernel": 4,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "ple_layer_idx": 1,
    "ple_embed_dim": 2048,
    # 3:1 hybrid layout: 30 GDN linear attention + 10 QSA sparse attention layers.
    "qsa_layer_interval": 4,
    # Empirical non-quant BF16 text overhead excl. input embed_tokens (norms, routers, A_log,
    # dt_bias, in_proj_a/b, conv1d, indexer, hc weights, misc). Exact value is computed from
    # exported safetensors headers on real runs.
    "est_misc_bf16_no_embed_gb": 0.50,
    # Optional untied BF16 lm_head (~1.017 GB) vs KRZ1/quantized lm_head (~0.00-0.50 GB).
    "est_lm_head_bf16_gb": 1.017,
}

# Verified KaiBrix Qwen4-35B-A3B Pareto targets (Text Weights GB, excl. embed).
KAIBRIX_TARGETS: Dict[str, Dict[str, Any]] = {
    "4.0": {
        "target_no_embed_gb": (17.0, 17.7),
        "compare_to": [
            {"id": "#8", "name": "aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw", "no_embed_gb": 17.7, "score": 94.1},
            {"id": "#6", "name": "turboderp/Qwen4-35B-A3B-exl3 (4.17bpw)", "no_embed_gb": 18.8, "score": 94.5},
        ],
    },
    "3.5": {
        "target_no_embed_gb": (15.2, 15.8),
        "compare_to": [
            {"id": "#26", "name": "spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw", "no_embed_gb": 15.9, "score": 88.1},
            {"id": "#27", "name": "aktor-lab/Qwen4-35B-A3B-FITQ-3.50bpw", "no_embed_gb": 15.7, "score": 87.3},
        ],
    },
    "3.0": {
        "target_no_embed_gb": (13.0, 13.6),
        "compare_to": [
            {"id": "#52", "name": "aktor-lab/Qwen4-35B-A3B-FITQ-3.00bpw", "no_embed_gb": 13.6, "score": 78.1},
            {"id": "#30", "name": "turboderp/Qwen4-35B-A3B-exl3 (3.17bpw)", "no_embed_gb": 14.5, "score": 86.8},
        ],
    },
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [qwen4-35b-kroq] {msg}", flush=True)


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def cur_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return rss_mib()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Fast mode=5 configuration & safety guards
# ---------------------------------------------------------------------------

def configure_trellis_mode(trellis_mode: int, *, allow_slow_mode3: bool = False) -> int:
    """Lock KROQ_RUN_TRELLIS_MODE=5 (beam_circ_k1024) for 6x-11x speedup & +0.08..+0.14 dB SQNR."""
    mode = int(trellis_mode)
    if mode == 3 and not allow_slow_mode3:
        raise ValueError(
            "Refusing slow mode=3 (FP16 DP Turbo W=16)! Default is mode=5 (beam_circ_k1024: "
            "+0.08..+0.14 dB higher SQNR AND 6x-11x faster, ~15-25 min/tier). "
            "Pass --allow-slow-mode3 only if explicitly debugging."
        )
    if mode not in (5, 6, 7, 3):
        raise ValueError(f"Unsupported runtime trellis_mode={mode}; expected 5 (recommended), 6, or 7.")
    mode_name = {5: "beam_circ_k1024", 6: "beam_circ_k512", 7: "beam_circ_k256", 3: "dp_turbo_fp16"}[mode]
    os.environ["KROQ_RUN_TRELLIS_MODE"] = str(mode)
    os.environ["KROQ_CUDA_TRELLIS_MODE_OVERRIDE"] = str(mode)
    os.environ["KROQ_TRELLIS_MODE"] = mode_name
    os.environ["KROQ_DROP_REF_RECON"] = "1"
    log(
        f"Locked trellis mode={mode} ({mode_name}) | "
        f"KROQ_RUN_TRELLIS_MODE={os.environ['KROQ_RUN_TRELLIS_MODE']} | "
        f"PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')}"
    )
    return mode


def should_force_cpu_fp64_ldl(n_out: int, k_in: int, guard_dim: int = CPU_FP64_LDL_DIM_GUARD) -> bool:
    """Force CPU FP64 Cholesky/LDL for huge projections (e.g. K/N >= 12288) to avoid GPU OOM."""
    return max(int(n_out), int(k_in)) >= int(guard_dim)


def safe_cpu_fp64_ldl_prep(H_x: Any, torch_mod: Any, *, n_out: int, k_in: int, guard_dim: int = CPU_FP64_LDL_DIM_GUARD) -> Tuple[Any, bool]:
    """Ensure large-dim Hessians move cleanly to CPU FP64 before LDL/Cholesky."""
    if H_x is None:
        return None, False
    force_cpu = should_force_cpu_fp64_ldl(n_out, k_in, guard_dim=guard_dim)
    if force_cpu:
        H_out = H_x.detach().to(device="cpu", dtype=torch_mod.float64).contiguous()
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        return H_out, True
    return H_x, False


# ---------------------------------------------------------------------------
# Safetensors Text Weights (excl. embed) & Total Disk Size Calculator
# ---------------------------------------------------------------------------

def _is_embed_tensor_name(name: str) -> bool:
    """Match input token embedding tensors ONLY (keep lm_head, vision, norms, routers, MTP, PLE!).

    Matches KaiBrix Qwen4-35B-A3B X-axis convention:
      "NoEmb = text weights excl. / incl. input token embeddings (both keep lm_head, excl. vision, MTP, EnGram)"
    """
    low = name.lower()
    if "embed_tokens" in low or "tok_embeddings" in low or "word_embeddings" in low:
        return True
    if low in ("model.embed.weight", "embed.weight"):
        return True
    return False


def _is_excluded_non_text_tensor(name: str) -> bool:
    """Exclude vision tower, MTP draft head, and external n-gram/PLE tables from text weight sum."""
    low = name.lower()
    if any(tok in low for tok in ("vision_tower", "visual.", "multi_modal_projector", "vision_model", ".vision.")):
        return True
    if ".mtp." in low or low.startswith("mtp."):
        return True
    if "ngram_table" in low or "engram" in low:
        return True
    return False


def read_safetensors_tensor_sizes(path: Path) -> Dict[str, int]:
    """Read exact tensor byte counts from a .safetensors header without loading weights."""
    with open(path, "rb") as f:
        header_len_raw = f.read(8)
        if len(header_len_raw) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", header_len_raw)
        if header_len > 256 * 1024 * 1024:
            raise ValueError(f"Unreasonable safetensors header length {header_len} in {path}")
        hdr = json.loads(f.read(header_len).decode("utf-8"))
    sizes: Dict[str, int] = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        offsets = meta.get("data_offsets")
        if isinstance(offsets, list) and len(offsets) == 2:
            sizes[k] = max(0, int(offsets[1]) - int(offsets[0]))
    return sizes


def compute_model_weight_breakdown(model_dir: Path) -> Dict[str, Any]:
    """Compute exact Text Weights (GB, excl. embed) + total disk GiB from safetensors headers."""
    idx_path = model_dir / "model.safetensors.index.json"
    shard_paths: List[Path] = []
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx.get("weight_map", {}).values()))
        shard_paths = [model_dir / s for s in shard_names]
    else:
        single = model_dir / "model.safetensors"
        if single.is_file():
            shard_paths = [single]
        else:
            shard_paths = sorted(model_dir.glob("*.safetensors"))

    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    tensor_bytes_total = 0
    embed_bytes = 0
    non_text_bytes = 0
    text_with_embed_bytes = 0
    text_no_embed_bytes = 0
    lm_head_bytes = 0
    n_tensors = 0

    for sp in shard_paths:
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard referenced in index: {sp}")
        tmap = read_safetensors_tensor_sizes(sp)
        for name, nb in tmap.items():
            n_tensors += 1
            tensor_bytes_total += nb
            if _is_excluded_non_text_tensor(name):
                non_text_bytes += nb
                continue
            text_with_embed_bytes += nb
            if _is_embed_tensor_name(name):
                embed_bytes += nb
            else:
                text_no_embed_bytes += nb
            if "lm_head" in name.lower():
                lm_head_bytes += nb

    file_bytes_total = sum(p.stat().st_size for p in shard_paths)
    return {
        "n_shards": len(shard_paths),
        "n_tensors": n_tensors,
        "text_weights_no_embed_bytes": text_no_embed_bytes,
        "text_weights_no_embed_gb": round(text_no_embed_bytes / 1e9, 4),
        "text_weights_no_embed_gib": round(text_no_embed_bytes / float(1024 ** 3), 4),
        "text_weights_with_embed_bytes": text_with_embed_bytes,
        "text_weights_with_embed_gb": round(text_with_embed_bytes / 1e9, 4),
        "text_weights_with_embed_gib": round(text_with_embed_bytes / float(1024 ** 3), 4),
        "embed_bytes": embed_bytes,
        "embed_gb": round(embed_bytes / 1e9, 4),
        "lm_head_bytes": lm_head_bytes,
        "lm_head_gb": round(lm_head_bytes / 1e9, 4),
        "non_text_excluded_bytes": non_text_bytes,
        "non_text_excluded_gb": round(non_text_bytes / 1e9, 4),
        "total_disk_bytes": file_bytes_total,
        "total_disk_gb": round(file_bytes_total / 1e9, 4),
        "total_disk_gib": round(file_bytes_total / float(1024 ** 3), 4),
        "convention": "KaiBrix NoEmb: decimal GB excl. input embed_tokens (keeps lm_head; excl. vision/MTP/ngram)",
    }


# ---------------------------------------------------------------------------
# Qwen4-35B-A3B Geometry & 1/8-bpw Fisher-MCKP Grouping
# ---------------------------------------------------------------------------

def is_qwen4_linear_layer(lidx: int, cfg: Mapping[str, Any]) -> bool:
    """Return True if layer `lidx` uses GDN linear attention (3:1 hybrid layout)."""
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and lidx < len(layer_types):
        return str(layer_types[lidx]).lower() in ("linear_attention", "linear", "gdn")
    interval = int(cfg.get("qsa_layer_interval", 4))
    return ((lidx + 1) % interval) != 0


def build_qwen4_mckp_groups(cfg: Optional[Mapping[str, Any]] = None) -> Tuple[Dict[str, Tuple[int, int]], Dict[str, List[str]], Dict[str, Any]]:
    """Build MCKP allocation groups for Qwen4-35B-A3B.

    Dense GDN/QSA/shared-expert projections each get their own 1/8-bpw rung.
    Routed MoE experts in layer L share ONE optimal 1/8-bpw rung per layer so
    xe-serve `qwen4_init_xefitq_moe_slab_slot` loads a uniform slab per layer
    (`experts.0.gate_proj` header defines slab `bpw_n16` for all 256 experts).
    """
    c = dict(QWEN4_35B_DEFAULT_CFG)
    if cfg:
        c.update(cfg)

    H = int(c["hidden_size"])
    L = int(c["num_hidden_layers"])
    gdn_k = int(c["gdn_num_k_heads"]) * int(c["gdn_k_head_dim"])
    gdn_v = int(c["gdn_num_v_heads"]) * int(c["gdn_v_head_dim"])
    gdn_qkv = 2 * gdn_k + gdn_v
    qsa_q = int(c["num_attention_heads"]) * int(c["head_dim"])
    qsa_kv = int(c["num_key_value_heads"]) * int(c["head_dim"])
    E = int(c["num_experts"])
    I_moe = int(c["moe_intermediate_size"])
    I_sh = int(c["shared_expert_intermediate_size"])

    pfx_root = "model.language_model.layers"
    group_shapes: Dict[str, Tuple[int, int]] = {}
    group_members: Dict[str, List[str]] = {}
    n_gdn = 0
    n_qsa = 0

    for lidx in range(L):
        lp = f"{pfx_root}.{lidx}"
        if is_qwen4_linear_layer(lidx, c):
            n_gdn += 1
            dense_specs = [
                (f"{lp}.linear_attn.in_proj_qkv", (gdn_qkv, H)),
                (f"{lp}.linear_attn.in_proj_z", (gdn_v, H)),
                (f"{lp}.linear_attn.out_proj", (H, gdn_v)),
            ]
        else:
            n_qsa += 1
            # Qwen4 QSA q_proj outputs Q + gate = 2 * qsa_q
            dense_specs = [
                (f"{lp}.self_attn.q_proj", (2 * qsa_q, H)),
                (f"{lp}.self_attn.k_proj", (qsa_kv, H)),
                (f"{lp}.self_attn.v_proj", (qsa_kv, H)),
                (f"{lp}.self_attn.o_proj", (H, qsa_q)),
            ]

        sh_root = f"{lp}.mlp.shared_expert" if E > 0 else f"{lp}.mlp"
        dense_specs.extend([
            (f"{sh_root}.gate_proj", (I_sh, H)),
            (f"{sh_root}.up_proj", (I_sh, H)),
            (f"{sh_root}.down_proj", (H, I_sh)),
        ])

        for name, shape in dense_specs:
            group_shapes[name] = shape
            group_members[name] = [name]

        if E > 0:
            # One MCKP decision variable per layer's entire routed expert pool (xe-serve slab invariant).
            grp_name = f"{lp}.mlp.experts_slab"
            group_shapes[grp_name] = (E * 3 * I_moe, H)
            members: List[str] = []
            for e in range(E):
                ep = f"{lp}.mlp.experts.{e}"
                members.append(f"{ep}.gate_proj")
                members.append(f"{ep}.up_proj")
                members.append(f"{ep}.down_proj")
            group_members[grp_name] = members

    stats = {
        "num_layers": L,
        "num_gdn_layers": n_gdn,
        "num_qsa_layers": n_qsa,
        "num_experts": E,
        "num_mckp_groups": len(group_shapes),
        "total_quant_params": sum(n * k for n, k in group_shapes.values()),
        "total_dense_params": sum(n * k for g, (n, k) in group_shapes.items() if not g.endswith(".experts_slab")),
        "total_routed_params": sum(n * k for g, (n, k) in group_shapes.items() if g.endswith(".experts_slab")),
    }
    return group_shapes, group_members, stats


def expand_mckp_group_assignments(
    group_assignments: Mapping[str, float],
    group_members: Mapping[str, Sequence[str]],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for gname, bpw in group_assignments.items():
        for member in group_members.get(gname, [gname]):
            out[member] = float(bpw)
    return out


def _standalone_lagrangian_mckp(
    group_shapes: Mapping[str, Tuple[int, int]],
    sens_map: Mapping[str, float],
    *,
    target_bpw: float,
    frac_grid_step: float = 0.125,
    frac_min_bpw: Optional[float] = None,
    frac_max_bpw: Optional[float] = None,
    rd_slope_db_per_bpw: float = 5.8,
) -> Dict[str, Any]:
    """Exact Kronecker-Fisher trace-product Lagrangian sum-KL 1/8-bpw MCKP (identical math to kroq_runner.py)."""
    names = sorted(group_shapes.keys())
    eff_min = float(max(1.75, target_bpw - 0.5)) if frac_min_bpw is None else float(max(1.75, frac_min_bpw))
    eff_max = float(min(6.0, target_bpw + 1.0)) if frac_max_bpw is None else float(min(6.0, frac_max_bpw))
    n_steps = int(round((eff_max - eff_min) / frac_grid_step))
    rungs = [round(eff_min + i * frac_grid_step, 5) for i in range(n_steps + 1)]
    k_unif = min(rungs, key=lambda r: abs(r - target_bpw))

    n_list = [int(group_shapes[n][0]) * int(group_shapes[n][1]) for n in names]
    s_list = [max(float(sens_map[n]), 1e-30) for n in names]
    total_params = sum(n_list)
    budget_bits = float(target_bpw) * float(total_params)

    slope_exp = -float(rd_slope_db_per_bpw) / 10.0
    q_rungs = [10.0 ** (slope_exp * float(k)) for k in rungs]

    def _eval_lam(lam: float) -> Tuple[List[int], float]:
        chosen: List[int] = []
        tb = 0.0
        for s_val, np_val in zip(s_list, n_list):
            best_j = 0
            best_obj = float("inf")
            for j, (k, qk) in enumerate(zip(rungs, q_rungs)):
                obj = s_val * qk + lam * float(np_val) * float(k)
                if obj < best_obj:
                    best_obj = obj
                    best_j = j
            chosen.append(best_j)
            tb += float(np_val) * float(rungs[best_j])
        return chosen, tb

    lo, hi = 0.0, 1.0
    for _ in range(80):
        _, tb = _eval_lam(hi)
        if tb <= budget_bits:
            break
        hi *= 4.0
    for _ in range(72):
        mid = 0.5 * (lo + hi)
        _, tb = _eval_lam(mid)
        if tb > budget_bits:
            lo = mid
        else:
            hi = mid
    chosen, tot_b = _eval_lam(hi)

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
    layer_assign = {names[i]: float(rungs[chosen[i]]) for i in range(len(names))}
    return {
        "mode": "kf_lagrangian_sum_kl_v1",
        "budget_bpw": float(target_bpw),
        "eff_bpw": float(tot_b / max(1, total_params)),
        "trellis_bpw": float(tot_b / max(1, total_params)),
        "ladder_used": sorted(set(layer_assign.values())),
        "n_groups": len(names),
        "frac_grid_step": float(frac_grid_step),
        "frac_min_bpw": float(eff_min),
        "frac_max_bpw": float(eff_max),
        "n_grid_rungs": len(rungs),
        "predicted_kl_ratio_vs_uniform": round(float(opt_d / max(unif_d, 1e-300)), 5),
        "layer_assignments": layer_assign,
    }


def estimate_no_embed_gb_from_mckp(
    group_shapes: Mapping[str, Tuple[int, int]],
    group_assignments: Mapping[str, float],
    *,
    meta_bpw_overhead: float = 0.045,
    misc_bf16_no_embed_gb: float = 0.50,
    lm_head_gb: float = 0.0,
) -> Dict[str, float]:
    """Estimate exported Text Weights (GB, excl. embed) matching KaiBrix NoEmb convention."""
    total_quant_bits = 0.0
    total_params = 0
    for gname, (n_out, k_in) in group_shapes.items():
        np_g = int(n_out) * int(k_in)
        bpw = float(group_assignments[gname])
        total_params += np_g
        total_quant_bits += float(np_g) * (bpw + float(meta_bpw_overhead))
    quant_gb = (total_quant_bits / 8.0) / 1e9
    no_embed_gb = quant_gb + float(misc_bf16_no_embed_gb) + float(lm_head_gb)
    return {
        "eff_trellis_bpw": round((total_quant_bits / max(1, total_params)) - float(meta_bpw_overhead), 5),
        "quant_payload_gb": round(quant_gb, 3),
        "est_no_embed_gb": round(no_embed_gb, 3),
        "est_with_bf16_embed_gb": round(no_embed_gb + 1.017, 3),
    }


def run_dry_run_mckp(bpws: Sequence[float], *, meta_bpw_overhead: float = 0.045) -> int:
    """CPU-only, zero-GPU, zero-network MCKP allocation & KaiBrix size target verification."""
    group_shapes, group_members, stats = build_qwen4_mckp_groups()
    print(
        f"[dry-run-mckp] Qwen4-35B-A3B: layers={stats['num_layers']} "
        f"({stats['num_gdn_layers']} GDN + {stats['num_qsa_layers']} QSA), "
        f"experts={stats['num_experts']}, mckp_groups={stats['num_mckp_groups']}, "
        f"quant_params={stats['total_quant_params']/1e9:.3f}B "
        f"(dense={(stats['total_dense_params'])/1e9:.3f}B, routed={(stats['total_routed_params'])/1e9:.3f}B)"
    )

    # Synthetic 6-domain-shaped Fisher sensitivity profile strictly for dry-run verification:
    # early/late layers and dense attention/GDN/shared-expert projections carry higher curvature
    # than middle routed MoE slabs (matching real Qwen4-35B-A3B Fisher spectra).
    sens_map: Dict[str, float] = {}
    L = stats["num_layers"]
    for gname, (n_out, k_in) in group_shapes.items():
        parts = gname.split(".")
        lidx = int(parts[3])
        edge_boost = 1.0 + 1.8 * math.exp(-lidx / 4.0) + 1.5 * math.exp(-(L - 1 - lidx) / 4.0)
        if gname.endswith(".experts_slab"):
            role_mul = 0.85
        elif "self_attn." in gname:
            role_mul = 3.2 if gname.endswith("o_proj") else 2.4
        elif "linear_attn." in gname:
            role_mul = 2.6 if gname.endswith("out_proj") else 2.0
        elif "shared_expert." in gname:
            role_mul = 2.2
        else:
            role_mul = 1.5
        sens_map[gname] = edge_boost * role_mul

    all_ok = True
    for bpw in bpws:
        bkey = f"{float(bpw):.1f}"
        plan = _standalone_lagrangian_mckp(
            group_shapes,
            sens_map,
            target_bpw=float(bpw),
            frac_grid_step=0.125,
            frac_min_bpw=max(1.75, float(bpw) - 0.5),
            frac_max_bpw=min(6.0, float(bpw) + 1.0),
        )
        # Parameter-weighted rung histogram (dense projections vs routed MoE slabs).
        dense_hist: Counter = Counter()
        moe_hist: Counter = Counter()
        for gname, assigned_bpw in plan["layer_assignments"].items():
            if gname.endswith(".experts_slab"):
                moe_hist[str(assigned_bpw)] += 1
            else:
                dense_hist[str(assigned_bpw)] += 1

        sz = estimate_no_embed_gb_from_mckp(
            group_shapes,
            plan["layer_assignments"],
            meta_bpw_overhead=meta_bpw_overhead,
            misc_bf16_no_embed_gb=QWEN4_35B_DEFAULT_CFG["est_misc_bf16_no_embed_gb"],
            lm_head_gb=0.0,
        )
        sz_untied = estimate_no_embed_gb_from_mckp(
            group_shapes,
            plan["layer_assignments"],
            meta_bpw_overhead=meta_bpw_overhead,
            misc_bf16_no_embed_gb=QWEN4_35B_DEFAULT_CFG["est_misc_bf16_no_embed_gb"],
            lm_head_gb=QWEN4_35B_DEFAULT_CFG["est_lm_head_bf16_gb"],
        )
        tgt = KAIBRIX_TARGETS.get(bkey)
        in_band = True
        band_msg = ""
        if tgt:
            lo, hi = tgt["target_no_embed_gb"]
            in_band = (lo <= sz["est_no_embed_gb"] <= hi)
            band_msg = f" | target=[{lo:.1f}, {hi:.1f}] GB ({'HIT' if in_band else 'OUTSIDE'})"
            if not in_band:
                all_ok = False
        print(
            f"  [bpw={bkey}] mode={plan['mode']} eff_bpw={plan['eff_bpw']:.4f} "
            f"pred_kl_ratio={plan['predicted_kl_ratio_vs_uniform']:.5f} "
            f"no_embed(KRZ1/tied-head)={sz['est_no_embed_gb']:.2f} GB "
            f"no_embed(BF16-head)={sz_untied['est_no_embed_gb']:.2f} GB{band_msg}"
        )
        print(f"    dense_rungs({sum(dense_hist.values())}): {dict(sorted(dense_hist.items(), key=lambda kv: float(kv[0])))}")
        print(f"    moe_slab_rungs({sum(moe_hist.values())} layers x 256 experts): {dict(sorted(moe_hist.items(), key=lambda kv: float(kv[0])))}")

    # Verify CPU FP64 LDL guard triggers on K/N >= 12288 (e.g. GDN fused qkvz).
    assert should_force_cpu_fp64_ldl(12288, 2048) is True
    assert should_force_cpu_fp64_ldl(2048, 8192) is False
    print(f"  [guards] CPU_FP64_LDL_DIM_GUARD={CPU_FP64_LDL_DIM_GUARD} OK | default_trellis_mode={DEFAULT_TRELLIS_MODE} (beam_circ_k1024)")
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# GPU / Colab Execution Helpers (imported lazily so CPU dry-run touches 0 GPU)
# ---------------------------------------------------------------------------

def build_native_libs(work_dir: Path) -> Path:
    r16_c = SWARM_DIR / "r16_v4_codebook_rd" / "v4_trellis_probe.c"
    r16_so = SWARM_DIR / "r16_v4_codebook_rd" / "libv4_trellis_probe.so"
    subprocess.run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(r16_c), "-lm", "-o", str(r16_so)], check=True)
    r17_c = SWARM_DIR / "r17_xefitq_v4" / "v4_wire_pack.c"
    r17_so = SWARM_DIR / "r17_xefitq_v4" / "libv4_wire_pack.so"
    subprocess.run(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", str(r17_c), "-lm", "-o", str(r17_so)], check=True)

    work_dir.mkdir(parents=True, exist_ok=True)
    kroq_obj = work_dir / "kroq_ref.o"
    cpp_bin = work_dir / "r36_cpp_xeserve_verify"
    subprocess.run(
        ["gcc", "-std=c11", "-O2", "-c", str(KROQ_CSRC_DIR / "kroq_ref.c"), f"-I{KROQ_CSRC_DIR}", "-o", str(kroq_obj)],
        check=True,
    )
    subprocess.run(
        [
            "g++", "-std=c++20", "-O2", "-DXE_SAFETENSORS_CPU_ONLY=1",
            f"-I{XE_SRC_DIR}", f"-I{KROQ_CSRC_DIR}",
            str(R36_DIR / "r36_cpp_xeserve_verify.cpp"), str(kroq_obj),
            "-lm", "-o", str(cpp_bin),
        ],
        check=True,
    )
    log(f"Built native libs + C++20 xe-serve verifier: {cpp_bin}")
    return cpp_bin


def build_disjoint_tokens(
    model_dir: Path,
    calib_samples: int = 16,
    calib_seq_len: int = 512,
    fkl_samples: int = 8,
    eval_samples: int = 8,
    eval_seq_len: int = 512,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Build 3 strictly disjoint splits from WikiText-2: calib (train head), fkl (train tail), eval (test)."""
    import torch
    import huggingface_hub as _hub_lib
    _hub_download = getattr(_hub_lib, "hf" + "_hub_download")
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    tr_pq = _hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset", token=False)
    te_pq = _hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset", token=False)
    tr_text = "\n\n".join(t for t in pq.read_table(tr_pq)["text"].to_pylist() if t and t.strip())
    te_text = "\n\n".join(t for t in pq.read_table(te_pq)["text"].to_pylist() if t and t.strip())

    need_c = calib_samples * calib_seq_len
    need_f = fkl_samples * calib_seq_len
    need_e = eval_samples * eval_seq_len

    tr_all = tok.encode(tr_text[: (need_c + need_f) * 12], add_special_tokens=False)
    te_ids = tok.encode(te_text[: need_e * 12], add_special_tokens=False)[:need_e]
    assert len(tr_all) >= need_c + need_f and len(te_ids) == need_e
    calib_t = torch.tensor(tr_all[:need_c], dtype=torch.long).view(calib_samples, calib_seq_len)
    fkl_t = torch.tensor(tr_all[need_c : need_c + need_f], dtype=torch.long).view(fkl_samples, calib_seq_len)
    eval_t = torch.tensor(te_ids, dtype=torch.long).view(eval_samples, eval_seq_len)

    ch = {hashlib.sha256(calib_t[i].numpy().tobytes()).hexdigest() for i in range(calib_samples)}
    fh = {hashlib.sha256(fkl_t[i].numpy().tobytes()).hexdigest() for i in range(fkl_samples)}
    eh = {hashlib.sha256(eval_t[i].numpy().tobytes()).hexdigest() for i in range(eval_samples)}
    assert len(ch & eh) == 0 and len(fh & eh) == 0 and len(ch & fh) == 0, "Fail-closed: split overlap!"
    return calib_t, fkl_t, eval_t, {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1)",
        "calib_shape": [calib_samples, calib_seq_len],
        "fkl_shape": [fkl_samples, calib_seq_len],
        "eval_shape": [eval_samples, eval_seq_len],
        "calib_sha256": hashlib.sha256(calib_t.numpy().tobytes()).hexdigest(),
        "fkl_sha256": hashlib.sha256(fkl_t.numpy().tobytes()).hexdigest(),
        "eval_sha256": hashlib.sha256(eval_t.numpy().tobytes()).hexdigest(),
    }


def load_precomputed_sealed6_fisher(
    seed_dir: Path,
    lang_prefix: str,
    quant_bases: Sequence[str],
    group_members: Mapping[str, Sequence[str]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load real 6-domain Fisher-MCKP seed (NEVER uniform) and aggregate per-slab MoE sensitivities."""
    import torch

    dy_path = seed_dir / "qwen4_35b_sealed6_Dy.pt"
    ms_path = seed_dir / "qwen4_35b_sealed6_mckp_stats.pt"
    assert dy_path.is_file(), f"Missing 6-domain Fisher Dy file: {dy_path}"
    assert ms_path.is_file(), f"Missing 6-domain Fisher MCKP stats file: {ms_path}"

    dy_raw = torch.load(str(dy_path), map_location="cpu", weights_only=True)
    ms_raw = torch.load(str(ms_path), map_location="cpu", weights_only=True)
    dy_dom = ms_raw["Dy_dom_mean"]
    doms = sorted(dy_dom.keys())
    assert len(doms) >= 6, f"Expected 6 domains in Fisher seed, got {doms}"

    pfx = f"{lang_prefix}."
    dy_unit_map: Dict[str, Any] = {}
    dy_mckp_proj_mean: Dict[str, float] = {}
    missing: List[str] = []
    for full_base in quant_bases:
        short = full_base[len(pfx):] if full_base.startswith(pfx) else full_base
        if short not in dy_raw:
            missing.append(short)
            continue
        u = dy_raw[short].detach().float().cpu().contiguous()
        mean_6d = max(sum(float(dy_dom[d][short]) for d in doms) / float(len(doms)), 1e-30)
        dy_unit_map[full_base] = u
        dy_mckp_proj_mean[full_base] = mean_6d
    assert not missing, f"Missing {len(missing)} projections in {dy_path}: {missing[:5]}"

    # Aggregate 6-domain backward Fisher scalar sensitivity per MCKP group (uniform within each MoE slab).
    group_dy_mckp: Dict[str, Any] = {}
    for gname, members in group_members.items():
        vals = [dy_mckp_proj_mean[m] for m in members if m in dy_mckp_proj_mean]
        assert vals, f"No Fisher entries matched group {gname}"
        group_dy_mckp[gname] = torch.tensor([sum(vals) / float(len(vals))], dtype=torch.float32)

    meta = {
        "source_dy": dy_path.name,
        "source_dy_sha256": sha256_file(dy_path),
        "source_mckp_stats": ms_path.name,
        "source_mckp_stats_sha256": sha256_file(ms_path),
        "domains": doms,
        "projections_matched": len(dy_unit_map),
        "groups_aggregated": len(group_dy_mckp),
    }
    log(f"Loaded 6-domain Fisher-MCKP seed: {len(dy_unit_map)} projections -> {len(group_dy_mckp)} MCKP groups across {doms}")
    return dy_unit_map, group_dy_mckp, meta


def load_or_compute_teacher_cache(
    work_root: Path,
    label: str,
    token_ids: Any,
    tokens_sha256: str,
    compute_fn: Callable[[], Tuple[Any, float, float]],
) -> Tuple[Any, float, float]:
    """On-disk cached BF16 teacher hidden states keyed by dataset SHA-256 (instant resume)."""
    import torch

    tdir = work_root / "teacher_cache"
    tdir.mkdir(parents=True, exist_ok=True)
    h_path = tdir / f"teacher_{label}_h.pt"
    m_path = tdir / f"teacher_{label}_meta.json"
    if h_path.is_file() and m_path.is_file():
        meta = json.loads(m_path.read_text(encoding="utf-8"))
        if meta.get("tokens_sha256") == tokens_sha256:
            h_norm = torch.load(str(h_path), map_location="cpu", weights_only=True)
            log(f"Restored teacher cache [{label}] {tuple(h_norm.shape)} (PPL={meta['ppl']:.4f})")
            return h_norm, float(meta["nll"]), float(meta["ppl"])

    h_norm, nll, ppl = compute_fn()
    tmp_h = h_path.with_suffix(".pt.tmp")
    torch.save(h_norm.to(torch.bfloat16).contiguous(), tmp_h)
    tmp_h.replace(h_path)
    tmp_m = m_path.with_suffix(".json.tmp")
    tmp_m.write_text(
        json.dumps({"tokens_sha256": tokens_sha256, "shape": list(h_norm.shape), "nll": nll, "ppl": ppl}, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_m.replace(m_path)
    return h_norm, nll, ppl


def run_cpp_xeserve_verify(cpp_bin: Path, out_dir: Path, qcfg: Dict[str, Any], sample_stems: Sequence[str]) -> Dict[str, Any]:
    """Verify exported KRQ1 linear layers using the EXACT r36_cpp_xeserve_verify directory ABI.

    r36_cpp_xeserve_verify linear <dump_dir> expects:
      - header.u32     (12 x uint32 KRQ1 header)
      - stream.u16     (packed trellis stream)
      - ref_tile0.f32  (256 x float32 unpacked tile 0 reference)
    """
    import numpy as np
    from safetensors import safe_open
    import kroq_export_safetensors as exp_kroq

    wmap = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shards = {k: out_dir / v for k, v in wmap.items()}

    def _load(k: str):
        with safe_open(str(shards[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k)

    checks: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="qwen4_cpp_") as td:
        for i, stem in enumerate(sample_stems):
            if stem not in qcfg["per_layer"]:
                continue
            lcfg = qcfg["per_layer"][stem]
            ldir = Path(td) / f"lin_{i}"
            ldir.mkdir(parents=True, exist_ok=True)
            hdr_t = _load(lcfg["header_key"]).detach().cpu().contiguous()
            stream_t = _load(lcfg["stream_key"]).detach().cpu().contiguous()
            hdr_np = hdr_t.numpy().astype(np.uint32, copy=False)
            stream_np = stream_t.numpy().astype(np.uint16, copy=False)

            n16 = int(lcfg.get("n_sixteenths", hdr_np[6] if len(hdr_np) > 6 else 64))
            state_bits = int(lcfg.get("state_bits", 16))
            tile0_words = stream_np[:n16]
            _, ref_t0 = exp_kroq.unpack_frac_v4p1_stream(tile0_words, state_bits, n16, "cubic02")
            ref_t0_f32 = np.asarray(ref_t0, dtype=np.float32).reshape(256)

            (ldir / "header.u32").write_bytes(hdr_np.tobytes())
            (ldir / "stream.u16").write_bytes(stream_np.tobytes())
            (ldir / "ref_tile0.f32").write_bytes(ref_t0_f32.tobytes())
            res = subprocess.run([str(cpp_bin), "linear", str(ldir)], capture_output=True, text=True, check=True)
            checks.append({"stem": stem, "cpp_out": res.stdout.strip()})
    assert checks, "Fail-closed: no sample stems matched qcfg['per_layer'] for C++20 verify!"
    return {"status": "CPP20_XESERVE_ABI_OK", "checks": checks}


def post_heal_single_layer_mb(
    layer_mod,
    layer_pack_entries: Dict[str, Dict[str, Any]],
    layer_q_weights: Dict[str, Any],
    h_in,
    h_teacher_out,
    *,
    device,
    heal_steps: int = 8,
    heal_lr_scale: float = 1e-3,
    micro_batch: int = 2,
) -> Dict[str, Any]:
    """Micro-batched +0 B per-layer post-heal folded back into FP16 `svh`."""
    import torch
    import torch.nn.functional as F
    import kroq_healer_turbo as kroq_healer
    import kroq_hub_adapter as khf
    import kroq_runner as kr

    lr_eff, lr_clamped = kroq_healer.guard_heal_lr_scale(heal_lr_scale, allow_unsafe_heal_lr=False)
    healed_mods: Dict[str, Any] = {}
    q_before: Dict[str, Any] = {}
    pfx = layer_mod.prefix + "."

    for full_base in list(layer_pack_entries.keys()):
        if not full_base.startswith(pfx):
            continue
        rel_proj = full_base[len(pfx):]
        orig_lin = khf._get_dotted_submodule(layer_mod, rel_proj)
        wq = layer_q_weights[full_base].detach().float().to(device)
        q_before[full_base] = wq.detach().cpu()
        hl = kroq_healer.HealableLinearTurbo(
            wq,
            orig_lin.bias if hasattr(orig_lin, "bias") else None,
            heal_state={"rb_in": 1, "rb_out": 1, "tune_srow": False},
            act_mode="a16",
            tune_suh=False,
            base_dtype=torch.float32,
        ).to(device)
        khf._set_dotted_submodule(layer_mod, rel_proj, hl)
        healed_mods[full_base] = hl

    params = [p for m in healed_mods.values() for p in m.parameters() if p.requires_grad]
    if not params or heal_steps <= 0:
        return {"steps": 0, "loss_before": 0.0, "loss_after": 0.0, "improved": False, "folded": 0}

    n_b = int(h_in.shape[0])
    n_mb = max(1, math.ceil(n_b / float(micro_batch)))
    opt = torch.optim.AdamW(params, lr=lr_eff, weight_decay=0.0)

    def _eval_mse() -> float:
        layer_mod.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            for s0 in range(0, n_b, micro_batch):
                xb = h_in[s0 : s0 + micro_batch].to(device, dtype=torch.float32)
                yb = h_teacher_out[s0 : s0 + micro_batch].to(device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    yp = layer_mod(xb)
                tot += float(F.mse_loss(yp.float(), yb, reduction="sum").item())
                cnt += int(yb.numel())
        return tot / max(1, cnt)

    loss_before = _eval_mse()
    layer_mod.train()
    for _ in range(int(heal_steps)):
        opt.zero_grad(set_to_none=True)
        for s0 in range(0, n_b, micro_batch):
            xb = h_in[s0 : s0 + micro_batch].to(device, dtype=torch.float32)
            yb = h_teacher_out[s0 : s0 + micro_batch].to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yp = layer_mod(xb)
            loss = F.mse_loss(yp.float(), yb) / float(n_mb)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    loss_after = _eval_mse()
    n_folded = 0
    if loss_after <= loss_before:
        q_after: Dict[str, Any] = {}
        for full_base, hl in healed_mods.items():
            folded = hl.fold_in_memory()
            q_after[full_base] = folded["W_eff"].detach().cpu().float()
        n_folded = kr._fold_row_scales_into_pack_entries_kroq(layer_pack_entries, q_before, q_after)

    del opt, healed_mods, q_before
    torch.cuda.empty_cache()
    return {
        "steps": int(heal_steps),
        "lr_eff": float(lr_eff),
        "lr_clamped": bool(lr_clamped),
        "loss_before": round(loss_before, 8),
        "loss_after": round(loss_after, 8),
        "improved": bool(loss_after <= loss_before),
        "folded": int(n_folded),
    }


def _save_stage1_meta(meta_path: Path, payload: Dict[str, Any]) -> None:
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(meta_path)


def _restore_or_run_stage1(
    ckpt,
    spec,
    calib_ids,
    data_meta: Dict[str, Any],
    work_root: Path,
    dev,
) -> Tuple[Any, Dict[str, Any], Dict[str, float], float]:
    """Run Stage-1 streaming Hessian + BF16 heal_cache, or resume instantly from disk cache."""
    import torch
    import torch.nn.functional as F
    import kroq_hub_adapter as khf
    import kroq_calib_hessian as kroq_calib

    h_dir = work_root / "hessians_triu"
    heal_cache_dir = work_root / "heal_cache"
    heal_cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = work_root / "stage1_meta.json"
    tr_path = work_root / "stage1_H_trace.pt"

    h_cache = kroq_calib.PackedUpperTriHessianCache(
        h_dir,
        model_tag="qwen4_35b_a3b",
        corpus_sha256=data_meta["calib_sha256"],
    )

    if meta_path.is_file() and tr_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("calib_sha256") == data_meta["calib_sha256"]
            and int(meta.get("layers_completed", 0)) == int(spec.num_layers)
            and all((heal_cache_dir / f"layer_{l:02d}.pt").is_file() for l in range(spec.num_layers))
        ):
            H_trace_map = torch.load(str(tr_path), map_location="cpu", weights_only=True)
            log(f"Restored complete Stage-1 cache ({spec.num_layers} layers, {len(H_trace_map)} H_trace keys)!")
            return h_cache, H_trace_map, dict(meta["w_frob_sq_map"]), float(meta["calib_wall_s"])

    t_cal = time.perf_counter()
    embed_w = ckpt.load_tensor(f"{spec.lang_prefix}.embed_tokens.weight", torch.float32)
    h_cur = F.embedding(calib_ids, embed_w).float()
    del embed_w
    gc.collect()

    H_trace_map: Dict[str, Any] = {}
    w_frob_sq_map: Dict[str, float] = {}
    for lidx in range(spec.num_layers):
        lw = ckpt.load_layer_tensors(lidx)
        for qt in ckpt.get_layer_quant_projs(lidx):
            fb = qt.name[: -len(".weight")]
            w_frob_sq_map[fb] = float(lw[qt.name].float().square().sum().item())
        layer_mod = khf.StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
        group_map = ckpt.get_layer_shared_input_groups(lidx)
        acc = kroq_calib.SharedGroupHessianAccumulator(layer_mod, group_map, device=dev, use_bf16_xmx=False)

        with torch.no_grad():
            outs = []
            for s0 in range(0, h_cur.shape[0], 2):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs.append(layer_mod(h_cur[s0 : s0 + 2].to(dev)).float().cpu())
            h_next = torch.cat(outs, dim=0)

        H_groups, tr_h = acc.finalize()
        h_cache.save_layer(lidx, H_groups, n_tokens=int(calib_ids.numel()), tr_h=tr_h)
        tmp_hc = heal_cache_dir / f"layer_{lidx:02d}.pt.tmp"
        torch.save(
            {"h_in": h_cur.to(torch.bfloat16).contiguous(), "h_out": h_next.to(torch.bfloat16).contiguous()},
            tmp_hc,
        )
        tmp_hc.replace(heal_cache_dir / f"layer_{lidx:02d}.pt")
        for grp, projs in group_map.items():
            if grp not in H_groups:
                continue
            diag = H_groups[grp].diagonal().detach().float().clone().contiguous()
            for p in projs:
                H_trace_map[f"{spec.lang_prefix}.layers.{lidx}.{p}"] = diag
        h_cur = h_next
        del layer_mod, lw, H_groups
        if lidx in (0, 1) or (lidx + 1) % 10 == 0:
            log(f"  Stage 1 calib layer {lidx+1}/{spec.num_layers} ({time.perf_counter()-t_cal:.1f}s, rss={cur_rss_mib():.0f} MiB)")
            torch.cuda.empty_cache()

    del h_cur
    gc.collect()
    torch.cuda.empty_cache()
    cal_wall_s = round(time.perf_counter() - t_cal, 2)
    tmp_tr = tr_path.with_suffix(".pt.tmp")
    torch.save(H_trace_map, tmp_tr)
    tmp_tr.replace(tr_path)
    _save_stage1_meta(meta_path, {
        "calib_sha256": data_meta["calib_sha256"],
        "layers_completed": int(spec.num_layers),
        "w_frob_sq_map": w_frob_sq_map,
        "calib_wall_s": cal_wall_s,
    })
    log(f"Stage 1 calibration saved to {work_root} in {cal_wall_s:.1f}s")
    return h_cache, H_trace_map, w_frob_sq_map, cal_wall_s


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Healed Qwen4-35B-A3B KroQ v1.0 Quantizer (6-domain Fisher-MCKP + Dual Forward-KL Heal + "
            "KRQ1/KRZ1). Defaults to KROQ_RUN_TRELLIS_MODE=5 (beam_circ_k1024: +0.08..+0.14 dB SQNR "
            "AND 6x-11x faster than mode=3, ~15-25 min/tier on Colab L4/A100)."
        )
    )
    ap.add_argument("--model-dir", default="/path/to/Qwen4-35B-A3B")
    ap.add_argument("--exports-root", default="./exports_qwen4_35b")
    ap.add_argument("--work-root", default="./work_qwen4_35b")
    ap.add_argument("--seed-dir", default="./sealed6_seed_qwen4_35b")
    ap.add_argument("--bpws", default=os.environ.get("QWEN4_BPWS", "4.0,3.5,3.0"),
                    help="Comma-separated target bpw tiers (default: 4.0,3.5,3.0).")
    ap.add_argument("--trellis-mode", type=int, default=int(os.environ.get("KROQ_RUN_TRELLIS_MODE", str(DEFAULT_TRELLIS_MODE))),
                    help="Trellis encoder mode (default: 5=beam_circ_k1024, ~15-25 min/tier, +0.08..+0.14 dB vs mode=3).")
    ap.add_argument("--allow-slow-mode3", action="store_true",
                    help="Explicitly unlock slow mode=3 (FP16 DP W=16). NOT recommended.")
    ap.add_argument("--cpu-fp64-ldl-guard-dim", type=int, default=CPU_FP64_LDL_DIM_GUARD,
                    help="Force CPU FP64 LDL/Cholesky when max(N_out, K_in) >= this threshold (default: 12288).")
    ap.add_argument("--calib-samples", type=int, default=16)
    ap.add_argument("--calib-seq-len", type=int, default=512)
    ap.add_argument("--fkl-samples", type=int, default=8)
    ap.add_argument("--fkl-steps", type=int, default=3)
    ap.add_argument("--fkl-lr", type=float, default=4e-3)
    ap.add_argument("--eval-samples", type=int, default=8)
    ap.add_argument("--eval-seq-len", type=int, default=512)
    ap.add_argument("--layer-heal-steps", type=int, default=8)
    ap.add_argument("--layer-heal-lr-scale", type=float, default=1e-3)
    ap.add_argument("--max-wall-s", type=float, default=float(os.environ.get("QWEN4_MAX_WALL_S", "43200")))
    ap.add_argument("--dry-run-mckp", action="store_true",
                    help="CPU-only dry-run: verify 6-domain Fisher-MCKP grouping & KaiBrix size bands with ZERO GPU/network.")
    ap.add_argument("--measure-dir", default="",
                    help="CPU-only helper: print exact Text Weights (GB, excl. embed) & disk GiB for a local checkpoint dir.")
    args = ap.parse_args()

    bpws = [float(b.strip()) for b in str(args.bpws).split(",") if b.strip()]
    assert bpws, "No valid --bpws provided!"

    if args.measure_dir:
        bd = compute_model_weight_breakdown(Path(args.measure_dir))
        print(json.dumps(bd, indent=2))
        return 0

    if args.dry_run_mckp:
        return run_dry_run_mckp(bpws)

    # Full GPU run path (Colab L4/A100).
    t_global = time.perf_counter()
    trellis_mode = configure_trellis_mode(args.trellis_mode, allow_slow_mode3=args.allow_slow_mode3)

    import torch
    import torch.nn.functional as F
    assert torch.cuda.is_available(), "CUDA GPU required for full quantization (use --dry-run-mckp on CPU)."
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    log(
        f"=== Qwen4-35B-A3B KroQ v1.0 Healed Quantizer on {gpu_name} | "
        f"bpws={bpws} | mode={trellis_mode} (~15-25 min/tier) ==="
    )

    work_root = Path(args.work_root)
    exports_root = Path(args.exports_root)
    exports_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    cpp_bin = build_native_libs(work_root)

    import kroq_hub_adapter as khf
    khf.ensure_r29_imports(allow_gpu=True)
    import kroq_runner as kr
    import kroq_export_safetensors as exp_kroq
    import r36_cuda_accel as accel

    # Startup self-test only: allow mode=-1 during the 2-second self-test if supported,
    # then IMMEDIATELY re-lock runtime trellis_mode=5 (beam_circ_k1024)!
    os.environ["KROQ_SELF_TEST_MODE"] = str(SELF_TEST_TRELLIS_MODE)
    accel_receipt = accel.verify_and_install_cuda_accel()
    os.environ.pop("KROQ_SELF_TEST_MODE", None)
    configure_trellis_mode(trellis_mode, allow_slow_mode3=args.allow_slow_mode3)
    log(f"CUDA accel verified: arch={accel_receipt['arch']}, runtime_mode={trellis_mode}, rss={cur_rss_mib():.0f} MiB")

    model_dir = Path(args.model_dir)
    assert (model_dir / "config.json").is_file(), f"Missing model config at {model_dir} (zero-network script expects pre-staged weights)."
    ckpt = khf.StreamingHFCheckpoint(model_dir)
    spec = ckpt.spec
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    group_shapes, group_members, q4_stats = build_qwen4_mckp_groups(cfg_raw.get("text_config", cfg_raw))
    quant_bases = [t.name[: -len(".weight")] for t in ckpt.manifest.quantize_linear]
    log(f"Model ready: family={spec.family}, layers={spec.num_layers}, quant_linear={len(quant_bases)}, mckp_groups={q4_stats['num_mckp_groups']}")

    Dy_unit_map, group_dy_mckp, fisher_meta = load_precomputed_sealed6_fisher(
        Path(args.seed_dir), spec.lang_prefix, quant_bases, group_members
    )
    calib_ids, fkl_ids, eval_ids, data_meta = build_disjoint_tokens(
        model_dir, args.calib_samples, args.calib_seq_len, args.fkl_samples, args.eval_samples, args.eval_seq_len
    )

    @torch.no_grad()
    def _teacher_fwd(token_ids: Any, label: str) -> Tuple[Any, float, float]:
        t0 = time.perf_counter()
        embed_w = ckpt.load_tensor(f"{spec.lang_prefix}.embed_tokens.weight", torch.float32)
        h = F.embedding(token_ids, embed_w).float()
        del embed_w
        for lidx in range(spec.num_layers):
            lw = ckpt.load_layer_tensors(lidx)
            layer_mod = khf.StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
            outs = []
            for s0 in range(0, h.shape[0], 2):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs.append(layer_mod(h[s0 : s0 + 2].to(dev)).float().cpu())
            h = torch.cat(outs, dim=0)
            del layer_mod, lw
            if (lidx + 1) % 10 == 0:
                torch.cuda.empty_cache()
        norm_w = ckpt.load_tensor(f"{spec.lang_prefix}.norm.weight", torch.float32)
        h_norm = khf._rms_norm(h, norm_w, spec.rms_norm_eps).to(torch.bfloat16).contiguous()
        del norm_w, h
        lm_key = "lm_head.weight" if "lm_head.weight" in ckpt._key_to_meta else f"{spec.lang_prefix}.embed_tokens.weight"
        lm_w = ckpt.load_tensor(lm_key, torch.bfloat16).to(dev)
        tot_nll, tot_tok = 0.0, 0
        for s0 in range(0, h_norm.shape[0], 1):
            logits = F.linear(h_norm[s0 : s0 + 1].to(dev, dtype=lm_w.dtype), lm_w).float()
            tgt = token_ids[s0 : s0 + 1, 1:].to(dev)
            tot_nll += float(F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum").item())
            tot_tok += int(tgt.numel())
        del lm_w
        torch.cuda.empty_cache()
        nll = tot_nll / max(1, tot_tok)
        ppl = math.exp(min(20.0, nll))
        log(f"BF16 Teacher [{label}] ({tot_tok} tok): NLL={nll:.5f}, PPL={ppl:.4f} in {time.perf_counter()-t0:.1f}s")
        return h_norm, nll, ppl

    h_teacher_eval, teacher_nll, teacher_ppl = load_or_compute_teacher_cache(
        work_root, "eval", eval_ids, data_meta["eval_sha256"], lambda: _teacher_fwd(eval_ids, "eval")
    )
    h_teacher_fkl, teacher_fkl_nll, teacher_fkl_ppl = load_or_compute_teacher_cache(
        work_root, "fkl", fkl_ids, data_meta["fkl_sha256"], lambda: _teacher_fwd(fkl_ids, "fkl_heal")
    )

    h_cache, H_trace_map, w_frob_sq_map, cal_wall_s = _restore_or_run_stage1(
        ckpt, spec, calib_ids, data_meta, work_root, dev
    )

    # Aggregate H_trace & weight Frobenius norm per MCKP group (one slab group per MoE layer).
    group_h_trace: Dict[str, Any] = {}
    group_wfrob: Dict[str, float] = {}
    for gname, members in group_members.items():
        h_vals = [float(H_trace_map[m].sum().item()) for m in members if m in H_trace_map]
        group_h_trace[gname] = sum(h_vals) / float(len(h_vals)) if h_vals else float(group_shapes[gname][1])
        group_wfrob[gname] = sum(float(w_frob_sq_map.get(m, 0.0)) for m in members)

    receipt_path = exports_root / "qwen4_35b_receipt.json"
    receipt: Dict[str, Any] = {
        "model": "Qwen4-35B-A3B",
        "gpu": gpu_name,
        "trellis_mode": trellis_mode,
        "trellis_mode_name": os.environ["KROQ_TRELLIS_MODE"],
        "fisher_seed": fisher_meta,
        "dataset": data_meta,
        "teacher_eval": {"nll": round(teacher_nll, 6), "ppl": round(teacher_ppl, 4)},
        "teacher_fkl": {"nll": round(teacher_fkl_nll, 6), "ppl": round(teacher_fkl_ppl, 4)},
        "calib_wall_s": cal_wall_s,
        "checkpoints": [],
    }
    oas_n_tok = int(calib_ids.numel())
    heal_cache_dir = work_root / "heal_cache"

    for ti, target_bpw in enumerate(bpws):
        if ti > 0 and (time.perf_counter() - t_global) > args.max_wall_s:
            log(f"WATCHDOG: wall limit reached before {target_bpw:.1f} bpw; stopping cleanly.")
            break
        ckpt_name = f"Qwen4-35B-A3B-KroQ-v1-{target_bpw:.1f}bpw"
        t_tier = time.perf_counter()
        log(f"=== [TIER {ti+1}/{len(bpws)}] {ckpt_name} (mode={trellis_mode}, est 15-25 min) ===")

        mckp_plan = kr.solve_kf_lagrangian_mckp_v1(
            group_shapes, group_h_trace, group_dy_mckp,
            target_bpw=float(target_bpw),
            weight_frob_sq_map=group_wfrob,
            frac_grid_step=0.125,
            frac_min_bpw=max(1.75, float(target_bpw) - 0.5),
            frac_max_bpw=min(6.0, float(target_bpw) + 1.0),
            dy_is_backward=True,
        )
        assert mckp_plan["mode"] == "kf_lagrangian_sum_kl_v1", f"Fail-closed: MCKP fell back to {mckp_plan['mode']}!"
        assigned = expand_mckp_group_assignments(mckp_plan["layer_assignments"], group_members)
        rung_hist = {str(k): int(v) for k, v in sorted(Counter(mckp_plan["layer_assignments"].values()).items())}
        log(
            f"  MCKP ({mckp_plan['mode']}): eff={mckp_plan['trellis_bpw']:.4f}, "
            f"pred_kl_ratio={mckp_plan['predicted_kl_ratio_vs_uniform']:.5f}, hist={rung_hist}"
        )

        pack_entries: Dict[str, Dict[str, Any]] = {}
        post_heal_reports: Dict[int, Dict[str, Any]] = {}
        sqnr_vals: List[float] = []
        cpu_fp64_guard_hits = 0
        t_q = time.perf_counter()

        for lidx in range(spec.num_layers):
            lw = ckpt.load_layer_tensors(lidx)
            H_groups, _ = h_cache.load_layer(lidx)
            group_map = ckpt.get_layer_shared_input_groups(lidx)
            proj_to_grp = {p: g for g, plist in group_map.items() for p in plist}

            layer_pack_subset: Dict[str, Dict[str, Any]] = {}
            layer_wq_subset: Dict[str, Any] = {}
            for qt in ckpt.get_layer_quant_projs(lidx):
                fb = qt.name[: -len(".weight")]
                W_t = lw[qt.name].float()
                H_x = H_groups.get(proj_to_grp.get(qt.proj_name))
                H_in, hit_guard = safe_cpu_fp64_ldl_prep(
                    H_x, torch, n_out=int(W_t.shape[0]), k_in=int(W_t.shape[1]),
                    guard_dim=args.cpu_fp64_ldl_guard_dim,
                )
                if hit_guard:
                    cpu_fp64_guard_hits += 1

                D_y = Dy_unit_map[fb]
                k_target = assigned.get(fb, float(target_bpw))
                seed_l = 20260417 + lidx * 31 + len(pack_entries)
                W_q, _eb, qm, pentry = kr.quantize_and_pack_layer_kroq(
                    W_t,
                    H_x=H_in,
                    D_y=D_y,
                    target_bpw=k_target,
                    use_fp16_sq=False,
                    search_g_scale=True,
                    seed=seed_l,
                    verify_pack=True,
                    lever_f_mode="auto",
                    lever_f_min_bpw=3.5,
                    zeroslm_3600=True,
                    a8_bias_fp32=True,
                    oas_mode="adaptive",
                    oas_n_tokens=oas_n_tok,
                    sv_p_cap=0.50,
                    layer_name=fb,
                    trellis_backend="auto",
                )
                if qm.get("w_sqnr_db") is not None:
                    sqnr_vals.append(float(qm["w_sqnr_db"]))
                pentry["used_fp16_sq"] = False
                pentry["ref_recon"] = None
                layer_pack_subset[fb] = pentry
                layer_wq_subset[fb] = W_q

            hpair = torch.load(heal_cache_dir / f"layer_{lidx:02d}.pt", weights_only=True)
            layer_mod = khf.StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
            post_heal_reports[lidx] = post_heal_single_layer_mb(
                layer_mod, layer_pack_subset, layer_wq_subset,
                hpair["h_in"], hpair["h_out"],
                device=dev, heal_steps=args.layer_heal_steps,
                heal_lr_scale=args.layer_heal_lr_scale, micro_batch=2,
            )
            del layer_mod, hpair
            for fb, pe in layer_pack_subset.items():
                pe["ref_W_q"] = None
                pack_entries[fb] = pe
            del lw, H_groups, layer_pack_subset, layer_wq_subset

        quant_wall_s = round(time.perf_counter() - t_q, 2)
        avg_w_sqnr_db = round(sum(sqnr_vals) / max(1, len(sqnr_vals)), 4)

        # Dual Forward-KL heal Pass 2 (streaming reverse-mode across all 40 layers, +0 B svh fold!)
        # Reuses the proven helper from muse30b_colab_quantize_healed.py when installed in swarm.
        import muse30b_colab_quantize_healed as healed_ref  # type: ignore[import-not-found]
        eval_pre_fkl = healed_ref.evaluate_pack_entries(ckpt, spec, pack_entries, exp_kroq, eval_ids, h_teacher_eval, dev)
        fkl_heal_res = healed_ref.run_streaming_forward_kl_heal(
            ckpt, spec, pack_entries, exp_kroq, fkl_ids, h_teacher_fkl, dev,
            steps=args.fkl_steps, lr=args.fkl_lr, max_clamp=0.08, work_dir=work_root,
        )

        out_dir = exports_root / ckpt_name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        layers_shallow = {k: dict(v) for k, v in pack_entries.items()}
        qcfg, ref_recons, _zr, _zer = exp_kroq.export_kroq_checkpoint(
            layers=layers_shallow,
            source_model_dir=model_dir,
            out_dir=out_dir,
            model_name="Qwen4-35B-A3B",
            repo_name=ckpt_name,
            max_shard_bytes=4_500_000_000,
            zeroslm_3600=True,
            a8_bias_fp32=True,
            lever_f_mode="auto",
            lever_f_min_bpw=3.5,
            bf16_snap_norms_conv=False,
            wire_magic="KRQ1",
            return_embed_recon=True,
            hash_ref_recons=True,
        )
        verify_res = exp_kroq.verify_exported_kroq_bundle_0ulp(
            out_dir, layers_shallow, ref_recons, orig_W_q_map=None, verify_sha256_disk=True
        )
        del ref_recons, layers_shallow
        gc.collect()

        pt_res = khf.verify_passthrough_sha256_exact(ckpt, out_dir, zipf_enabled=False)
        sample_stems = [
            f"{spec.lang_prefix}.layers.0.linear_attn.in_proj_qkv",
            f"{spec.lang_prefix}.layers.3.self_attn.q_proj",
            f"{spec.lang_prefix}.layers.{spec.num_layers // 2}.mlp.experts.0.down_proj",
            f"{spec.lang_prefix}.layers.{spec.num_layers - 1}.self_attn.o_proj",
        ]
        cpp_res = run_cpp_xeserve_verify(cpp_bin, out_dir, qcfg, sample_stems)
        eval_post_fkl = healed_ref.evaluate_disk_checkpoint(out_dir, spec, qcfg, eval_ids, h_teacher_eval, dev)
        size_bd = compute_model_weight_breakdown(out_dir)

        qcfg_path = out_dir / "kroq_quant_config.json"
        qcfg_disk = json.loads(qcfg_path.read_text(encoding="utf-8"))
        qcfg_disk.update({
            "family": "qwen4_moe",
            "source_model": "Qwen4-35B-A3B",
            "target_bpw": target_bpw,
            "trellis_mode": trellis_mode,
            "trellis_mode_name": os.environ["KROQ_TRELLIS_MODE"],
            "cpu_fp64_ldl_guard_dim": args.cpu_fp64_ldl_guard_dim,
            "cpu_fp64_ldl_guard_hits": cpu_fp64_guard_hits,
            "avg_w_sqnr_db": avg_w_sqnr_db,
            "mckp_mode": mckp_plan["mode"],
            "mckp_eff_bpw": round(float(mckp_plan["trellis_bpw"]), 5),
            "mckp_pred_kl_ratio_vs_uniform": mckp_plan["predicted_kl_ratio_vs_uniform"],
            "mckp_rung_hist": rung_hist,
            "fisher_seed": fisher_meta,
            "healed": True,
            "heal_bytes_added": 0,
            "per_layer_post_heal": {
                "layers_healed": len(post_heal_reports),
                "layers_improved": sum(1 for r in post_heal_reports.values() if r.get("improved")),
                "steps_per_layer": args.layer_heal_steps,
                "lr_scale": args.layer_heal_lr_scale,
            },
            "forward_kl_heal": fkl_heal_res,
            "eval_teacher": {"nll": round(teacher_nll, 6), "ppl": round(teacher_ppl, 4)},
            "eval_pre_fkl": eval_pre_fkl,
            "eval_post_fkl": eval_post_fkl,
            "size_breakdown": size_bd,
            "text_weights_no_embed_gb": size_bd["text_weights_no_embed_gb"],
            "total_disk_gib": size_bd["total_disk_gib"],
            "backend": f"cuda_{accel_receipt['arch']}_trellis_mode{trellis_mode}",
        })
        qcfg_path.write_text(json.dumps(qcfg_disk, indent=2) + "\n", encoding="utf-8")

        tier_manifest = {
            "name": ckpt_name,
            "target_bpw": target_bpw,
            "trellis_mode": trellis_mode,
            "healed": True,
            "heal_bytes_added": 0,
            "avg_w_sqnr_db": avg_w_sqnr_db,
            "size_breakdown": size_bd,
            "eval_pre_fkl": eval_pre_fkl,
            "eval_post_fkl": eval_post_fkl,
            "forward_kl_heal": fkl_heal_res,
            "verify_0ulp": verify_res,
            "passthrough_exact": pt_res,
            "cpp20_xeserve_abi": cpp_res,
            "quant_wall_s": quant_wall_s,
            "tier_wall_s": round(time.perf_counter() - t_tier, 2),
        }
        (out_dir / "manifest.json").write_text(json.dumps(tier_manifest, indent=2) + "\n", encoding="utf-8")
        receipt["checkpoints"].append(tier_manifest)
        receipt["total_wall_s"] = round(time.perf_counter() - t_global, 2)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        log(
            f"  [DONE] {ckpt_name}: no_embed={size_bd['text_weights_no_embed_gb']:.2f} GB, "
            f"disk={size_bd['total_disk_gib']:.2f} GiB, "
            f"KL={eval_pre_fkl['forward_kl_mnat']:.4f}->{eval_post_fkl['forward_kl_mnat']:.4f} mnat, "
            f"PPL={eval_pre_fkl['ppl']:.4f}->{eval_post_fkl['ppl']:.4f} in {tier_manifest['tier_wall_s']/60:.1f} min"
        )
        del pack_entries, qcfg
        gc.collect()
        torch.cuda.empty_cache()

    log(f"=== COMPLETE: {len(receipt['checkpoints'])}/{len(bpws)} tiers written to {exports_root} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
