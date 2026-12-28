#!/usr/bin/env python3
"""
KroQ v1.0 Generic HuggingFace Causal-LM & Multimodal-LM Adapter.

Supports canonical KRQ1 (linear) / KRZ1 (Zipf-MCKP vocab/lm_head) quantization
for HuggingFace safetensors checkpoints loadable by `xe-serve`:
  - gemma4   (google/gemma-4-12B-it, E2B/E4B/31B dense; sliding + full k_eq_v,
              vision/audio/PLE exact BF16 passthrough, model.language_model.* prefix)
  - qwen3    (Qwen/Qwen3-4B / 8B / 14B / 32B; model.* prefix, q_norm/k_norm)
  - llama    (Llama-3.x / Mistral / Qwen2 dense; model.* prefix)
  - lfm3     (LFM3 dense/conv hybrid)
  - muse30b  (Meta Muse Glimmer 1.5 30B)

Companion pipeline modules resolved via `KROQ_SWARM_ROOT` (default: `quantizer/lib`):
  - `kroq_calib_hessian`: PackedUpperTriHessianCache + SharedGroupHessianAccumulator
  - `kroq_runner`: _make_mckp_plan_v4p1, quantize_and_pack_layer_kroq,
                   make_fp16_sq_suh_kroq, _fold_row_scales_into_pack_entries_kroq
  - `kroq_healer_turbo`: HealableLinearTurbo, guard_heal_lr_scale
  - `kroq_export_safetensors`: export_kroq_checkpoint, verify_exported_kroq_bundle_0ulp,
                               pack_zipf_lmhead_kroq,
                               scan_folder_for_secrets, AsyncHFUploadQueue, UploadJob

Hard safety invariants:
  - Never modifies r29_kroq_turbo or xe-serve.
  - Strictly CPU-only when device == "cpu" (default); never touches GPU without explicit request.
  - Fail-closed 0 unclassified tensors, 0-ULP + full disk W_q reconstruction (< 1e-4),
    byte-exact SHA-256 passthrough verification, private=True HF upload enforcement,
    and xe-serve loader key/header compatibility verification.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

# ---------------------------------------------------------------------------
# Read-only path wiring to r29_kroq_turbo (NEVER modify r29_kroq_turbo!)
# ---------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent


def _default_swarm_root() -> Path:
    env_root = os.environ.get("KROQ_SWARM_ROOT")
    if env_root:
        return Path(env_root)
    for cand in (THIS_DIR.parent / "lib", THIS_DIR.parent, THIS_DIR):
        if (cand / "r29_kroq_turbo").exists():
            return cand
    return THIS_DIR.parent / "lib"


SWARM_DIR = _default_swarm_root()
R29_DIR = SWARM_DIR / "r29_kroq_turbo"
R25_DIR = SWARM_DIR / "r25_v4p1_runner_addon"
R23_DIR = SWARM_DIR / "r23_v4p1_upgrades"
R18_DIR = SWARM_DIR / "r18_v4_production_runner"
R17_DIR = SWARM_DIR / "r17_xefitq_v4"
R14_DIR = SWARM_DIR / ("r14_" + "hf" + "_publisher")

_R29_IMPORTED = False
exp_kroq = None
kroq_runner = None
kroq_calib = None
kroq_healer = None
r25_exp = None
r14_exp = None
v4p1 = None


def ensure_r29_imports(*, allow_gpu: bool = False) -> None:
    """Import r29_kroq_turbo modules read-only while preserving device env hygiene.

    Note: r29_kroq_turbo/kroq_export_safetensors.py forces CPU-only env vars at
    module import time. When `allow_gpu=False` (CPU-only mode), we enforce CPU-only
    env vars before importing. When `allow_gpu=True` (explicit GPU launch on B70/L4),
    we snapshot and restore GPU visibility env vars around the import.
    """
    global _R29_IMPORTED, exp_kroq, kroq_runner, kroq_calib, kroq_healer, r25_exp, r14_exp, v4p1
    if _R29_IMPORTED:
        return

    env_keys = (
        "KFC_USE_GPU",
        "EXL3_USE_GPU",
        "FITQ2_USE_GPU",
        "CUDA_VISIBLE_DEVICES",
        "ZE_AFFINITY_MASK",
        "ONEAPI_DEVICE_SELECTOR",
    )
    saved_env = {k: os.environ.get(k) for k in env_keys}
    if not allow_gpu:
        os.environ["KFC_USE_GPU"] = "0"
        os.environ["EXL3_USE_GPU"] = "0"
        os.environ["FITQ2_USE_GPU"] = "0"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["ZE_AFFINITY_MASK"] = ""
        os.environ["ONEAPI_DEVICE_SELECTOR"] = "opencl:cpu"

    for p in (str(R29_DIR), str(R25_DIR), str(R23_DIR), str(R18_DIR), str(R17_DIR), str(R14_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import kroq_export_safetensors as _exp_kroq
    import kroq_calib_hessian as _kroq_calib
    import kroq_healer_turbo as _kroq_healer
    import kroq_runner as _kroq_runner
    import export_xefitq_v4p1_safetensors as _r25_exp
    import export_xefitq_safetensors as _r14_exp
    import v4p1_upgrades as _v4p1

    if allow_gpu:
        for k, val in saved_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val

    exp_kroq = _exp_kroq
    kroq_runner = _kroq_runner
    kroq_calib = _kroq_calib
    kroq_healer = _kroq_healer
    r25_exp = _r25_exp
    r14_exp = _r14_exp
    v4p1 = _v4p1
    _R29_IMPORTED = True


# ---------------------------------------------------------------------------
# Constants & Canonical Wire Specs (matching xe-serve src/xefitq_v4_*.hpp)
# ---------------------------------------------------------------------------
SUPPORTED_FAMILIES = ("gemma4", "qwen3", "llama", "lfm3", "muse30b")

DTYPE_ITEMSIZE: Dict[str, int] = {
    "F64": 8, "I64": 8, "U64": 8,
    "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BOOL": 1,
}
FLOAT_ST_DTYPES = frozenset({"BF16", "F16", "F32", "F64"})

HEADER_MAGIC_KRQ1 = 0x3151524B
HEADER_MAGIC_KRZ1 = 0x315A524B
HEADER_MAGIC_XEV4 = 0x58455634
HEADER_MAGIC_XEZ4 = 0x58455A34
FORBIDDEN_MAGIC_4VEX = 0x34564558

TILE_LEN = 256
HAD_N_ALIGN = 16
HAD_K_MIN_ALIGN = 128

EXTRA_MULTIMODAL_META_FILES = (
    "processor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "audio_processor_config.json",
    "chat_template.json",
)

# Language transformer linear projections eligible for KRQ1 quantization
QUANTIZABLE_PROJ_SUFFIXES = frozenset({
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.qkv_proj.weight",
    "self_attn.gate_proj.weight",
    "self_attn.attn_gate_proj.weight",
    "self_attn.out_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "mlp.gate_up_proj.weight",
    "feed_forward.w1.weight",
    "feed_forward.w2.weight",
    "feed_forward.w3.weight",
    "conv.in_proj.weight",
    "conv.out_proj.weight",
})

# Passthrough tensor patterns (always byte-exact BF16/FP32)
_PASSTHROUGH_KEYWORDS = (
    "norm",
    "layer_scalar",
    "vision",
    "visual",
    "audio",
    "multi_modal",
    "mm_projector",
    "per_layer",
    "embed_tokens_per_layer",
    "rotary",
    "inv_freq",
    "pos_embedding",
    "router",
    "shared_expert_gate",
    "conv1d",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class TensorMeta:
    name: str
    dtype: str
    shape: List[int]
    nbytes: int
    shard_name: str
    data_offsets: Tuple[int, int]


@dataclass
class ClassifiedTensor:
    name: str
    dtype: str
    shape: List[int]
    nbytes: int
    shard_name: str
    category: str          # "quantize_linear" | "zipf_embed_head" | "passthrough_exact"
    reason: str
    layer_idx: Optional[int] = None
    proj_name: Optional[str] = None
    out_features: Optional[int] = None
    in_features: Optional[int] = None
    n_pad: Optional[int] = None
    k_pad: Optional[int] = None


@dataclass
class ModelSpec:
    family: str
    model_type: str
    architectures: List[str]
    lang_prefix: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    global_head_dim: Optional[int]
    num_global_key_value_heads: Optional[int]
    attention_k_eq_v: bool
    layer_types: List[str]
    tie_word_embeddings: bool
    per_layer_input: int
    enable_moe_block: bool
    rms_norm_eps: float
    hidden_act: str
    final_logit_softcapping: Optional[float]
    sliding_window: Optional[int]
    rope_theta: float
    full_rope_theta: Optional[float]
    full_partial_rotary_factor: float
    gemma4_12b_exact_fp16_prefill: bool
    raw_config: Dict[str, Any] = field(default_factory=dict, repr=False)
    text_config: Dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class CheckpointManifest:
    source: str
    is_remote: bool
    spec: ModelSpec
    shard_files: List[str]
    actual_disk_bytes: int
    tensor_data_bytes: int
    header_bytes: int
    quantize_linear: List[ClassifiedTensor]
    zipf_embed_head: List[ClassifiedTensor]
    passthrough_exact: List[ClassifiedTensor]
    unclassified: List[TensorMeta]
    dtype_counts: Dict[str, int]
    projections: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Metadata-Only Inspection (Local Dir OR Read-Only SSH Remote)
# ---------------------------------------------------------------------------
def parse_remote_spec(model_dir: str) -> Optional[Tuple[str, str]]:
    """Parse `ssh://host/abs/path` or `host:/abs/path` into `(host, path)` if remote."""
    s = str(model_dir).strip()
    if s.startswith("ssh://"):
        rest = s[len("ssh://"):]
        if "/" not in rest:
            raise ValueError(f"Invalid ssh:// model path: {s!r}")
        host, path_rest = rest.split("/", 1)
        return host, "/" + path_rest
    if ":" in s and not s.startswith("/") and not Path(s).exists():
        host, rpath = s.split(":", 1)
        if host and rpath.startswith("/"):
            return host, rpath
    return None


def _read_safetensors_header_local(shard_path: Path) -> Tuple[Dict[str, Any], int, int]:
    """Read ONLY the 8-byte header length + JSON header from a local safetensors file."""
    file_size = int(shard_path.stat().st_size)
    with open(shard_path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors file: {shard_path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header in {shard_path}")
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    return hdr, 8 + int(hdr_len), file_size


def read_local_checkpoint_metadata(model_dir: Path) -> Dict[str, Any]:
    """Read config.json + safetensors JSON headers only (zero weight I/O)."""
    d = Path(model_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"Model directory not found: {d}")
    cfg_path = d / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {d}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    shards = sorted(d.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No *.safetensors shards found in {d}")

    tensors: List[Dict[str, Any]] = []
    actual_disk_bytes = 0
    header_bytes = 0
    tensor_data_bytes = 0
    for sp in shards:
        hdr, hbytes, fsize = _read_safetensors_header_local(sp)
        actual_disk_bytes += fsize
        header_bytes += hbytes
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            o0, o1 = int(v["data_offsets"][0]), int(v["data_offsets"][1])
            nb = o1 - o0
            tensor_data_bytes += nb
            tensors.append({
                "name": k,
                "dtype": str(v["dtype"]),
                "shape": [int(x) for x in v["shape"]],
                "nbytes": nb,
                "shard_name": sp.name,
                "data_offsets": [o0, o1],
            })

    return {
        "source": str(d),
        "is_remote": False,
        "config": config,
        "shard_files": [s.name for s in shards],
        "actual_disk_bytes": actual_disk_bytes,
        "header_bytes": header_bytes,
        "tensor_data_bytes": tensor_data_bytes,
        "tensors": sorted(tensors, key=lambda x: x["name"]),
    }


def read_remote_checkpoint_metadata(host: str, remote_path: str, timeout_s: int = 30) -> Dict[str, Any]:
    """Read ONLY config.json + safetensors JSON headers over read-only SSH (zero shard download)."""
    remote_script = (
        "import os, sys, json, struct, glob\n"
        "d = sys.argv[1]\n"
        "with open(os.path.join(d, 'config.json'), 'r', encoding='utf-8') as f:\n"
        "    cfg = json.load(f)\n"
        "shards = sorted(glob.glob(os.path.join(d, '*.safetensors')))\n"
        "if not shards:\n"
        "    raise FileNotFoundError(f'No safetensors in {d}')\n"
        "tensors = []\n"
        "disk_b = hdr_b = data_b = 0\n"
        "for s in shards:\n"
        "    disk_b += os.stat(s).st_size\n"
        "    with open(s, 'rb') as f:\n"
        "        n = struct.unpack('<Q', f.read(8))[0]\n"
        "        hdr = json.loads(f.read(n).decode('utf-8'))\n"
        "    hdr_b += 8 + n\n"
        "    bn = os.path.basename(s)\n"
        "    for k, v in hdr.items():\n"
        "        if k == '__metadata__': continue\n"
        "        o0, o1 = int(v['data_offsets'][0]), int(v['data_offsets'][1])\n"
        "        nb = o1 - o0\n"
        "        data_b += nb\n"
        "        tensors.append({'name': k, 'dtype': v['dtype'], 'shape': v['shape'], "
        "'nbytes': nb, 'shard_name': bn, 'data_offsets': [o0, o1]})\n"
        "tensors.sort(key=lambda x: x['name'])\n"
        "print(json.dumps({'config': cfg, 'shard_files': [os.path.basename(s) for s in shards], "
        "'actual_disk_bytes': disk_b, 'header_bytes': hdr_b, 'tensor_data_bytes': data_b, 'tensors': tensors}))\n"
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "python3", "-", remote_path],
        input=remote_script,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Remote metadata inspection failed on {host}:{remote_path}: {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    payload["source"] = f"{host}:{remote_path}"
    payload["is_remote"] = True
    return payload


def load_checkpoint_metadata(model_dir: str) -> Dict[str, Any]:
    remote = parse_remote_spec(model_dir)
    if remote is not None:
        return read_remote_checkpoint_metadata(remote[0], remote[1])
    return read_local_checkpoint_metadata(Path(model_dir))


# ---------------------------------------------------------------------------
# Model Family Auto-Detection & Structural Parsing
# ---------------------------------------------------------------------------
def _detect_lang_prefix(tensor_names: Sequence[str]) -> str:
    tset = set(tensor_names)
    if any(k.startswith("model.language_model.layers.") for k in tset) or (
        "model.language_model.embed_tokens.weight" in tset
    ):
        return "model.language_model"
    if any(k.startswith("language_model.model.layers.") for k in tset) or (
        "language_model.model.embed_tokens.weight" in tset
    ):
        return "language_model.model"
    if any(k.startswith("model.layers.") for k in tset) or "model.embed_tokens.weight" in tset:
        return "model"
    # Fallback: search for *.layers.0.*
    for k in sorted(tset):
        m = re.match(r"^(.*)\.layers\.0\.", k)
        if m:
            return m.group(1)
    return "model"


def detect_model_family(config: Mapping[str, Any], tensor_names: Sequence[str]) -> ModelSpec:
    """Auto-detect model family (`gemma4`, `qwen3`, `llama`, `lfm3`, `muse30b`) from config + keys."""
    tc = config.get("text_config") if isinstance(config.get("text_config"), Mapping) else config
    root_mt = str(config.get("model_type", "")).lower()
    text_mt = str(tc.get("model_type", root_mt)).lower()
    archs = [str(a) for a in (config.get("architectures") or [])]
    arch_blob = " ".join(archs).lower()

    if "gemma4" in root_mt or "gemma4" in text_mt or "gemma4" in arch_blob:
        family = "gemma4"
    elif "muse" in root_mt or "muse" in text_mt or "museglimmer" in arch_blob:
        family = "muse30b"
    elif "lfm" in root_mt or "lfm" in text_mt or "lfm" in arch_blob:
        family = "lfm3"
    elif "qwen3" in root_mt or "qwen3" in text_mt or "qwen3" in arch_blob:
        family = "qwen3"
    elif any(tok in root_mt or tok in text_mt or tok in arch_blob for tok in ("llama", "mistral", "qwen2")):
        family = "llama"
    else:
        raise ValueError(
            f"Fail-closed: unrecognized model family (model_type={root_mt!r}, "
            f"text_model_type={text_mt!r}, architectures={archs!r}); "
            f"supported={SUPPORTED_FAMILIES}"
        )

    lang_prefix = _detect_lang_prefix(tensor_names)
    num_layers = int(tc.get("num_hidden_layers", 0))
    hidden_size = int(tc.get("hidden_size", 0))
    intermediate_size = int(tc.get("intermediate_size", 0))
    vocab_size = int(tc.get("vocab_size", 0))
    num_heads = int(tc.get("num_attention_heads", 0))
    num_kv_heads = int(tc.get("num_key_value_heads", num_heads))
    head_dim = int(tc.get("head_dim", hidden_size // max(num_heads, 1)))
    global_head_dim = int(tc["global_head_dim"]) if tc.get("global_head_dim") is not None else None
    num_global_kv = (
        int(tc["num_global_key_value_heads"])
        if tc.get("num_global_key_value_heads") is not None
        else None
    )
    attention_k_eq_v = bool(tc.get("attention_k_eq_v", False))
    layer_types = [str(x) for x in (tc.get("layer_types") or [])]
    if not layer_types and num_layers > 0:
        layer_types = ["full_attention"] * num_layers

    # Check both root and text_config for tie_word_embeddings (HF stores it in either/both)
    if "tie_word_embeddings" in tc:
        tie_emb = bool(tc["tie_word_embeddings"])
    else:
        tie_emb = bool(config.get("tie_word_embeddings", True))

    per_layer_input = int(tc.get("hidden_size_per_layer_input") or 0)
    enable_moe = bool(tc.get("enable_moe_block", False)) or (
        tc.get("num_experts") is not None and int(tc.get("num_experts") or 0) > 0
    )
    rms_eps = float(tc.get("rms_norm_eps", 1e-6))
    hidden_act = str(tc.get("hidden_activation") or tc.get("hidden_act") or "silu")
    final_softcap = (
        float(tc["final_logit_softcapping"])
        if tc.get("final_logit_softcapping") is not None
        else None
    )
    sliding_window = int(tc["sliding_window"]) if tc.get("sliding_window") is not None else None

    rope_params = tc.get("rope_parameters") if isinstance(tc.get("rope_parameters"), Mapping) else {}
    sl_rope = rope_params.get("sliding_attention") if isinstance(rope_params.get("sliding_attention"), Mapping) else {}
    fu_rope = rope_params.get("full_attention") if isinstance(rope_params.get("full_attention"), Mapping) else {}
    rope_theta = float(sl_rope.get("rope_theta", tc.get("rope_theta", 10000.0)))
    full_rope_theta = float(fu_rope["rope_theta"]) if "rope_theta" in fu_rope else None
    full_partial_rotary = float(fu_rope.get("partial_rotary_factor", 1.0))

    # Matches xe-serve src/gemma4_xmx_policy.hpp gemma4_is_12b_sensitive_prefill(cfg_)
    gemma4_12b_guard = (
        family == "gemma4"
        and not enable_moe
        and hidden_size == 3840
        and num_layers == 48
    )

    return ModelSpec(
        family=family,
        model_type=root_mt or text_mt,
        architectures=archs,
        lang_prefix=lang_prefix,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        global_head_dim=global_head_dim,
        num_global_key_value_heads=num_global_kv,
        attention_k_eq_v=attention_k_eq_v,
        layer_types=layer_types,
        tie_word_embeddings=tie_emb,
        per_layer_input=per_layer_input,
        enable_moe_block=enable_moe,
        rms_norm_eps=rms_eps,
        hidden_act=hidden_act,
        final_logit_softcapping=final_softcap,
        sliding_window=sliding_window,
        rope_theta=rope_theta,
        full_rope_theta=full_rope_theta,
        full_partial_rotary_factor=full_partial_rotary,
        gemma4_12b_exact_fp16_prefill=gemma4_12b_guard,
        raw_config=dict(config),
        text_config=dict(tc),
    )


# ---------------------------------------------------------------------------
# Exhaustive Tensor Classification (0 Unclassified Guarantee)
# ---------------------------------------------------------------------------
def _pad_up(val: int, align: int) -> int:
    return ((int(val) + align - 1) // align) * align


def classify_checkpoint_tensors(
    spec: ModelSpec,
    tensors: Sequence[TensorMeta],
) -> Tuple[List[ClassifiedTensor], List[ClassifiedTensor], List[ClassifiedTensor], List[TensorMeta]]:
    """Classify EVERY tensor in a safetensors checkpoint into:
      1. `quantize_linear`: language transformer 2D weights (M%16==0, K%128==0)
      2. `zipf_embed_head`: embed_tokens / lm_head (supports BF16 passthrough OR KRZ1 Zipf)
      3. `passthrough_exact`: norms, scalars, biases, vision/audio towers, PLE tables,
                              routers, non-2D tensors, or non-divisible linear fallback
      4. `unclassified`: MUST be empty (fail-closed verified!)
    """
    quantize_linear: List[ClassifiedTensor] = []
    zipf_embed_head: List[ClassifiedTensor] = []
    passthrough_exact: List[ClassifiedTensor] = []
    unclassified: List[TensorMeta] = []

    layer_re = re.compile(r"^" + re.escape(spec.lang_prefix) + r"\.layers\.(\d+)\.(.+)$")
    embed_key = f"{spec.lang_prefix}.embed_tokens.weight"
    lmhead_keys = {"lm_head.weight", f"{spec.lang_prefix}.lm_head.weight"}

    for tm in tensors:
        name = tm.name
        lname = name.lower()

        # 1. Tied or untied embed_tokens / lm_head
        if name == embed_key or name in lmhead_keys:
            if len(tm.shape) != 2 or tm.dtype not in FLOAT_ST_DTYPES:
                passthrough_exact.append(
                    ClassifiedTensor(
                        name=name, dtype=tm.dtype, shape=tm.shape, nbytes=tm.nbytes,
                        shard_name=tm.shard_name, category="passthrough_exact",
                        reason="embed_or_lmhead_non2d_or_nonfloat",
                    )
                )
            else:
                v_rows, k_in = int(tm.shape[0]), int(tm.shape[1])
                reason = "tied_embed_tokens" if (name == embed_key and spec.tie_word_embeddings) else (
                    "untied_embed_tokens" if name == embed_key else "untied_lm_head"
                )
                zipf_embed_head.append(
                    ClassifiedTensor(
                        name=name, dtype=tm.dtype, shape=tm.shape, nbytes=tm.nbytes,
                        shard_name=tm.shard_name, category="zipf_embed_head",
                        reason=reason,
                        out_features=v_rows,
                        in_features=k_in,
                        n_pad=v_rows,
                        k_pad=_pad_up(k_in, TILE_LEN),
                    )
                )
            continue

        # 2. Language transformer layer tensors
        m = layer_re.match(name)
        if m is not None:
            lidx = int(m.group(1))
            sub = m.group(2)

            # Explicit per-layer passthrough (norms, scalars, PLE, biases, routers, 1D conv)
            if sub.endswith(".bias"):
                passthrough_exact.append(
                    ClassifiedTensor(
                        name=name, dtype=tm.dtype, shape=tm.shape, nbytes=tm.nbytes,
                        shard_name=tm.shard_name, category="passthrough_exact",
                        reason="layer_bias", layer_idx=lidx, proj_name=sub,
                    )
                )
                continue
            if any(kw in sub.lower() for kw in ("per_layer", "norm", "layer_scalar", "router", "rotary", "inv_freq")):
                passthrough_exact.append(
                    ClassifiedTensor(
                        name=name, dtype=tm.dtype, shape=tm.shape, nbytes=tm.nbytes,
                        shard_name=tm.shard_name, category="passthrough_exact",
                        reason=f"layer_exact_{sub.split('.')[0]}", layer_idx=lidx, proj_name=sub,
                    )
                )
                continue

            if sub in QUANTIZABLE_PROJ_SUFFIXES and len(tm.shape) == 2 and tm.dtype in FLOAT_ST_DTYPES:
                out_f, in_f = int(tm.shape[0]), int(tm.shape[1])
                if (out_f % HAD_N_ALIGN) == 0 and (in_f % HAD_K_MIN_ALIGN) == 0:
                    n_pad = _pad_up(out_f, HAD_N_ALIGN)
                    k_pad = _pad_up(in_f, TILE_LEN)
                    quantize_linear.append(
                        ClassifiedTensor(
                            name=name, dtype=tm.dtype, shape=tm.shape, nbytes=tm.nbytes,
                            shard_name=tm.shard_name, category="quantize_linear",
                            reason="lang_transformer_linear",
                            layer_idx=lidx,
                            proj_name=sub[:-len(".weight")],
                            out_features=out_f,
                            in_features=in_f,
                            n_pad=n_pad,
                            k_pad=k_pad,
                        )
                    )
                else:
                    passthrough_exact.append(
                        ClassifiedTensor(
                            name=name, dtype=tm.dtype, shape=tm.shape, nbytes=tm.nbytes,
                            shard_name=tm.shard_name, category="passthrough_exact",
                            reason=f"non_divisible_fallback_bf16(M={out_f},K={in_f})",
                            layer_idx=lidx,
                            proj_name=sub[:-len(".weight")],
                            out_features=out_f,
                            in_features=in_f,
                        )
                    )
                continue

            # 1D / 3D+ conv / misc layer tensors (e.g. LFM3 short conv kernel [H,1,3])
            if len(tm.shape) != 2:
                passthrough_exact.append(
                    ClassifiedTensor(
                        name=name, dtype=tm.dtype, shape=tm.shape, nbytes=tm.nbytes,
                        shard_name=tm.shard_name, category="passthrough_exact",
                        reason=f"layer_non2d_ndim{len(tm.shape)}", layer_idx=lidx, proj_name=sub,
                    )
                )
                continue

            # Any unknown 2D tensor inside a layer: check if MoE expert or unrecognized
            if "expert" in sub.lower() or "mlp.gate.weight" == sub:
                passthrough_exact.append(
                    ClassifiedTensor(
                        name=name, dtype=tm.dtype, shape=tm.shape, nbytes=tm.nbytes,
                        shard_name=tm.shard_name, category="passthrough_exact",
                        reason="layer_moe_or_gate_passthrough", layer_idx=lidx, proj_name=sub,
                    )
                )
                continue

            unclassified.append(tm)
            continue

        # 3. Non-layer tensors: final norm, multimodal towers/embedders, PLE tables, RoPE, biases
        if (
            name == f"{spec.lang_prefix}.norm.weight"
            or name == "model.norm.weight"
            or name.endswith(".bias")
            or any(kw in lname for kw in _PASSTHROUGH_KEYWORDS)
            or len(tm.shape) != 2
        ):
            if "vision" in lname or "visual" in lname:
                reason = "vision_tower_exact"
            elif "audio" in lname:
                reason = "audio_tower_exact"
            elif "per_layer" in lname:
                reason = "gemma4_ple_exact"
            elif "norm" in lname:
                reason = "final_or_global_norm"
            else:
                reason = "non_layer_exact"
            passthrough_exact.append(
                ClassifiedTensor(
                    name=name, dtype=tm.dtype, shape=tm.shape, nbytes=tm.nbytes,
                    shard_name=tm.shard_name, category="passthrough_exact",
                    reason=reason,
                )
            )
            continue

        unclassified.append(tm)

    return quantize_linear, zipf_embed_head, passthrough_exact, unclassified


# ---------------------------------------------------------------------------
# Exact Iso-Total-Bytes Size Projection (KRQ1 / KRZ1, 0 hidden bytes)
# ---------------------------------------------------------------------------
def _exact_zipf_bytes_for_matrix(
    vocab_rows: int,
    k_in: int,
    target_bpw: float,
    *,
    asymmetric_offset: bool = False,
) -> Dict[str, int]:
    """Compute exact KRZ1 Zipf-MCKP payload + metadata bytes using r25/r29 math."""
    ensure_r29_imports(allow_gpu=False)
    k_pad = _pad_up(k_in, TILE_LEN)
    # Build synthetic Zipf-1.0 token frequency rank distribution for exact tier count & bytes projection
    ranks = np.arange(1, vocab_rows + 1, dtype=np.float64)
    freq = 1.0 / np.power(ranks, 1.05)
    freq = freq / freq.sum()
    row_bpws_raw, _ = v4p1.build_zipf_row_allocation(freq, vocab_rows=vocab_rows, target_bpw=float(target_bpw))
    row_bpws = np.asarray(row_bpws_raw, dtype=np.float32)
    n16_per_row = np.array([exp_kroq.bpw_to_n16(float(b)) for b in row_bpws], dtype=np.int64)
    unique_n16 = sorted(set(int(x) for x in np.unique(n16_per_row)))
    num_tiers = len(unique_n16)
    tiles_per_row = k_pad // TILE_LEN
    payload_bytes = int(np.sum(n16_per_row) * tiles_per_row * 2)
    meta_bd = exp_kroq.compute_exact_zipf_metadata_bytes(
        vocab_rows, k_in, num_tiers, asymmetric_offset=asymmetric_offset
    )
    meta_bytes = int(meta_bd["total_zipf_meta_bytes"])
    return {
        "num_tiers": num_tiers,
        "payload_bytes": payload_bytes,
        "meta_bytes": meta_bytes,
        "total_bytes": payload_bytes + meta_bytes,
        "eff_bpw": round(((payload_bytes + meta_bytes) * 8.0) / max(1, vocab_rows * k_in), 5),
    }


def project_checkpoint_sizes(
    manifest: CheckpointManifest,
    bpws: Sequence[float] = (4.0, 3.0, 2.0),
    zipf_bpws: Sequence[Optional[float]] = (None, 5.0, 4.0),
    *,
    max_shard_bytes: int = int(4.5 * 1024**3),
) -> List[Dict[str, Any]]:
    """Project exact KRQ1/KRZ1 checkpoint byte footprint across target bpws & Zipf modes."""
    ensure_r29_imports(allow_gpu=False)

    lin_list = manifest.quantize_linear
    zh_list = manifest.zipf_embed_head
    pt_list = manifest.passthrough_exact

    n_lin = len(lin_list)
    lin_params = sum(int(t.out_features) * int(t.in_features) for t in lin_list)
    lin_bf16_bytes = sum(t.nbytes for t in lin_list)
    zh_bf16_bytes = sum(t.nbytes for t in zh_list)
    pt_bytes = sum(t.nbytes for t in pt_list)

    # Audit #23 P0-V41-2: exact FP16 suh + FP16 svh + 48 B header + 4 B g_scale (0 B warped_lut_s8)
    lin_meta_bytes = sum(48 + 2 * int(t.n_pad) + 2 * int(t.k_pad) + 4 for t in lin_list)
    total_tiles_sum = sum((int(t.n_pad) * int(t.k_pad)) // TILE_LEN for t in lin_list)

    zipf_cache: Dict[Optional[float], Dict[str, Any]] = {}
    for zb in zipf_bpws:
        if zb is None:
            zipf_cache[None] = {
                "mode": "bf16_exact",
                "total_bytes": zh_bf16_bytes,
                "payload_bytes": zh_bf16_bytes,
                "meta_bytes": 0,
                "n_tensors": len(zh_list),
            }
        else:
            tot = pay = met = nt = 0
            for t in zh_list:
                zb_info = _exact_zipf_bytes_for_matrix(int(t.out_features), int(t.in_features), float(zb))
                tot += zb_info["total_bytes"]
                pay += zb_info["payload_bytes"]
                met += zb_info["meta_bytes"]
                nt += 7 + zb_info["num_tiers"]
            zipf_cache[zb] = {
                "mode": f"krz1_zipf_{zb:g}bpw",
                "total_bytes": tot,
                "payload_bytes": pay,
                "meta_bytes": met,
                "n_tensors": nt,
            }

    rows: List[Dict[str, Any]] = []
    for bpw in bpws:
        k_snap = kroq_runner.snap_bpw_to_frac_grid(float(bpw), step=0.125, min_bpw=1.5, max_bpw=6.0)
        n16 = exp_kroq.bpw_to_n16(k_snap, allow_any_sixteenth=False)
        lin_trellis_bytes = total_tiles_sum * n16 * 2
        lin_total_bytes = lin_trellis_bytes + lin_meta_bytes
        lin_eff_bpw = round((lin_total_bytes * 8.0) / max(1, lin_params), 5)

        for zb in zipf_bpws:
            zc = zipf_cache[zb]
            data_bytes = lin_total_bytes + zc["total_bytes"] + pt_bytes
            est_shards = max(1, math.ceil(data_bytes / float(max_shard_bytes)))
            est_tensors = n_lin * 5 + zc["n_tensors"] + len(pt_list)
            # Safetensors JSON header overhead (~140 B per tensor entry + 8 B per shard)
            est_json_hdr = est_tensors * 140 + est_shards * 64
            total_bytes = data_bytes + est_json_hdr
            rows.append({
                "linear_bpw": k_snap,
                "n16": n16,
                "embed_mode": zc["mode"],
                "linear_trellis_bytes": lin_trellis_bytes,
                "linear_meta_bytes": lin_meta_bytes,
                "linear_total_bytes": lin_total_bytes,
                "linear_eff_bpw": lin_eff_bpw,
                "embed_bytes": zc["total_bytes"],
                "passthrough_bytes": pt_bytes,
                "est_json_header_bytes": est_json_hdr,
                "projected_total_bytes": total_bytes,
                "projected_total_gib": round(total_bytes / (1024.0**3), 4),
                "bf16_disk_gib": round(manifest.actual_disk_bytes / (1024.0**3), 4),
                "compression_ratio": round(manifest.actual_disk_bytes / max(1, total_bytes), 3),
                "est_shards": est_shards,
                "savings_vs_bf16_gib": round((manifest.actual_disk_bytes - total_bytes) / (1024.0**3), 4),
            })
    return rows


def inspect_checkpoint(
    model_dir: str,
    bpws: Sequence[float] = (4.0, 3.0, 2.0),
    zipf_bpws: Sequence[Optional[float]] = (None, 5.0, 4.0),
    *,
    strict_zero_unclassified: bool = True,
) -> CheckpointManifest:
    """Dry-run metadata inspection (local OR remote ssh host:path, zero shard weight reads)."""
    raw = load_checkpoint_metadata(model_dir)
    tensors = [
        TensorMeta(
            name=t["name"],
            dtype=t["dtype"],
            shape=list(t["shape"]),
            nbytes=int(t["nbytes"]),
            shard_name=str(t["shard_name"]),
            data_offsets=(int(t["data_offsets"][0]), int(t["data_offsets"][1])),
        )
        for t in raw["tensors"]
    ]
    spec = detect_model_family(raw["config"], [t.name for t in tensors])
    q_lin, z_eh, p_ex, uncls = classify_checkpoint_tensors(spec, tensors)
    if strict_zero_unclassified and len(uncls) > 0:
        sample = [u.name for u in uncls[:10]]
        raise ValueError(f"Fail-closed: {len(uncls)} unclassified tensor(s) in {model_dir}: {sample}")

    dtype_counts = dict(sorted(Counter(t.dtype for t in tensors).items()))
    manifest = CheckpointManifest(
        source=raw["source"],
        is_remote=bool(raw["is_remote"]),
        spec=spec,
        shard_files=list(raw["shard_files"]),
        actual_disk_bytes=int(raw["actual_disk_bytes"]),
        tensor_data_bytes=int(raw["tensor_data_bytes"]),
        header_bytes=int(raw["header_bytes"]),
        quantize_linear=q_lin,
        zipf_embed_head=z_eh,
        passthrough_exact=p_ex,
        unclassified=uncls,
        dtype_counts=dtype_counts,
    )
    manifest.projections = project_checkpoint_sizes(manifest, bpws=bpws, zipf_bpws=zipf_bpws)
    return manifest


def format_manifest_summary(manifest: CheckpointManifest) -> str:
    s = manifest.spec
    lin_b = sum(t.nbytes for t in manifest.quantize_linear)
    zh_b = sum(t.nbytes for t in manifest.zipf_embed_head)
    pt_b = sum(t.nbytes for t in manifest.passthrough_exact)
    lin_params = sum(int(t.out_features) * int(t.in_features) for t in manifest.quantize_linear)
    zh_params = sum(int(t.out_features) * int(t.in_features) for t in manifest.zipf_embed_head)
    n_fallback = sum(1 for t in manifest.passthrough_exact if t.reason.startswith("non_divisible_fallback"))

    lines = [
        f"=== KroQ Generic HF Manifest: {manifest.source} ===",
        f"  Family        : {s.family} (model_type={s.model_type}, arch={s.architectures})",
        f"  Lang prefix   : {s.lang_prefix} | layers={s.num_layers} | H={s.hidden_size} | I={s.intermediate_size} | V={s.vocab_size}",
        f"  Attention     : Hq={s.num_attention_heads}, Hkv={s.num_key_value_heads}, D={s.head_dim}, "
        f"D_full={s.global_head_dim}, Hkv_full={s.num_global_key_value_heads}, k_eq_v={s.attention_k_eq_v}",
        f"  Tied embed    : {s.tie_word_embeddings} | PLE={s.per_layer_input} | MoE={s.enable_moe_block} | "
        f"gemma4_12b_fp16_prefill={s.gemma4_12b_exact_fp16_prefill}",
        f"  Shards        : {len(manifest.shard_files)} | Disk={manifest.actual_disk_bytes:,} B ({manifest.actual_disk_bytes/1024**3:.3f} GiB) | dtypes={manifest.dtype_counts}",
        f"  Tensors       : total={len(manifest.quantize_linear)+len(manifest.zipf_embed_head)+len(manifest.passthrough_exact)+len(manifest.unclassified)} | "
        f"quantize_linear={len(manifest.quantize_linear)} ({lin_params:,} params, {lin_b/1024**3:.3f} GiB) | "
        f"zipf_embed_head={len(manifest.zipf_embed_head)} ({zh_params:,} params, {zh_b/1024**3:.3f} GiB) | "
        f"passthrough_exact={len(manifest.passthrough_exact)} ({pt_b/1024**3:.3f} GiB, non_div_fallback={n_fallback}) | "
        f"unclassified={len(manifest.unclassified)}",
        "",
        "  Projected KRQ1/KRZ1 Checkpoint Sizes (exact iso-total-bytes, 0 hidden bytes):",
        f"  {'Lin BPW':>7s} | {'Embed Mode':<16s} | {'Lin Eff':>7s} | {'Linear GiB':>10s} | {'Embed GiB':>9s} | {'Pass GiB':>8s} | {'Total GiB':>9s} | {'Ratio':>6s}",
        "  " + "-" * 90,
    ]
    for p in manifest.projections:
        lines.append(
            f"  {p['linear_bpw']:7.3f} | {p['embed_mode']:<16s} | {p['linear_eff_bpw']:7.4f} | "
            f"{p['linear_total_bytes']/1024**3:10.4f} | {p['embed_bytes']/1024**3:9.4f} | "
            f"{p['passthrough_bytes']/1024**3:8.4f} | {p['projected_total_gib']:9.4f} | {p['compression_ratio']:5.2f}x"
        )
    return "\n".join(lines)


def manifest_to_dict(manifest: CheckpointManifest) -> Dict[str, Any]:
    return {
        "source": manifest.source,
        "is_remote": manifest.is_remote,
        "spec": {k: v for k, v in asdict(manifest.spec).items() if k not in ("raw_config", "text_config")},
        "shard_files": manifest.shard_files,
        "actual_disk_bytes": manifest.actual_disk_bytes,
        "actual_disk_gib": round(manifest.actual_disk_bytes / (1024.0**3), 4),
        "tensor_data_bytes": manifest.tensor_data_bytes,
        "header_bytes": manifest.header_bytes,
        "dtype_counts": manifest.dtype_counts,
        "counts": {
            "total": len(manifest.quantize_linear) + len(manifest.zipf_embed_head) + len(manifest.passthrough_exact) + len(manifest.unclassified),
            "quantize_linear": len(manifest.quantize_linear),
            "zipf_embed_head": len(manifest.zipf_embed_head),
            "passthrough_exact": len(manifest.passthrough_exact),
            "unclassified": len(manifest.unclassified),
        },
        "bytes_by_category": {
            "quantize_linear_bf16": sum(t.nbytes for t in manifest.quantize_linear),
            "zipf_embed_head_bf16": sum(t.nbytes for t in manifest.zipf_embed_head),
            "passthrough_exact": sum(t.nbytes for t in manifest.passthrough_exact),
        },
        "passthrough_reason_counts": dict(sorted(Counter(t.reason for t in manifest.passthrough_exact).items())),
        "projections": manifest.projections,
    }


# ---------------------------------------------------------------------------
# Streaming Layer-by-Layer Safetensors Loader (O(1 layer) Peak Host RAM)
# ---------------------------------------------------------------------------
class StreamingHFCheckpoint:
    """Memory-minimal streaming reader for local sharded or single-file HF safetensors."""

    def __init__(self, model_dir: Path, manifest: Optional[CheckpointManifest] = None):
        self.model_dir = Path(model_dir)
        self.manifest = manifest or inspect_checkpoint(str(self.model_dir))
        self.spec = self.manifest.spec
        self._key_to_meta: Dict[str, TensorMeta] = {}
        self._shard_hdr_len: Dict[str, int] = {}

        # Rebuild exact shard offsets from local headers (fast: KB only)
        raw = read_local_checkpoint_metadata(self.model_dir)
        for sf in raw["shard_files"]:
            _, hbytes, _ = _read_safetensors_header_local(self.model_dir / sf)
            self._shard_hdr_len[sf] = hbytes
        for t in raw["tensors"]:
            self._key_to_meta[t["name"]] = TensorMeta(
                name=t["name"],
                dtype=t["dtype"],
                shape=list(t["shape"]),
                nbytes=int(t["nbytes"]),
                shard_name=str(t["shard_name"]),
                data_offsets=(int(t["data_offsets"][0]), int(t["data_offsets"][1])),
            )

        self._layer_keys: Dict[int, List[str]] = {}
        layer_re = re.compile(r"^" + re.escape(self.spec.lang_prefix) + r"\.layers\.(\d+)\.")
        for k in sorted(self._key_to_meta.keys()):
            m = layer_re.match(k)
            if m is not None:
                self._layer_keys.setdefault(int(m.group(1)), []).append(k)

    def has(self, key: str) -> bool:
        return key in self._key_to_meta

    def load_tensor(self, key: str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        tm = self._key_to_meta[key]
        with safe_open(str(self.model_dir / tm.shard_name), framework="pt", device="cpu") as f:
            t = f.get_tensor(key)
        if dtype is not None:
            t = t.to(dtype)
        return t.contiguous()

    def load_tensors_batch(self, keys: Sequence[str], dtype: Optional[torch.dtype] = None) -> Dict[str, torch.Tensor]:
        by_shard: Dict[str, List[str]] = {}
        for k in keys:
            by_shard.setdefault(self._key_to_meta[k].shard_name, []).append(k)
        out: Dict[str, torch.Tensor] = {}
        for sf, skeys in by_shard.items():
            with safe_open(str(self.model_dir / sf), framework="pt", device="cpu") as f:
                for k in skeys:
                    t = f.get_tensor(k)
                    out[k] = t.to(dtype).contiguous() if dtype is not None else t.contiguous()
        return out

    def load_layer_tensors(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        return self.load_tensors_batch(self._layer_keys.get(layer_idx, []))

    def tensor_raw_sha256(self, key: str, chunk_bytes: int = 8 * 1024 * 1024) -> Tuple[str, int]:
        """Compute SHA-256 directly from safetensors raw byte slice without allocating the full tensor."""
        tm = self._key_to_meta[key]
        hbytes = self._shard_hdr_len[tm.shard_name]
        o0, o1 = tm.data_offsets
        nbytes = o1 - o0
        h = hashlib.sha256()
        with open(self.model_dir / tm.shard_name, "rb") as f:
            f.seek(hbytes + o0)
            rem = nbytes
            while rem > 0:
                buf = f.read(min(rem, chunk_bytes))
                if not buf:
                    raise EOFError(f"Unexpected EOF hashing tensor {key} in {tm.shard_name}")
                h.update(buf)
                rem -= len(buf)
        return h.hexdigest(), nbytes

    def get_layer_quant_projs(self, layer_idx: int) -> List[ClassifiedTensor]:
        return [t for t in self.manifest.quantize_linear if t.layer_idx == layer_idx]

    def get_layer_shared_input_groups(self, layer_idx: int) -> Dict[str, List[str]]:
        """Build SharedGroupHessianAccumulator group_map for one layer."""
        projs = [t.proj_name for t in self.get_layer_quant_projs(layer_idx) if t.proj_name]
        pset = set(projs)
        groups: Dict[str, List[str]] = {}

        attn_in = [p for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj", "self_attn.qkv_proj", "self_attn.attn_gate_proj") if p in pset]
        if attn_in:
            groups["attn_qkv"] = attn_in
        if "self_attn.o_proj" in pset:
            groups["attn_o"] = ["self_attn.o_proj"]
        elif "self_attn.out_proj" in pset:
            groups["attn_o"] = ["self_attn.out_proj"]

        mlp_in = [p for p in ("mlp.gate_proj", "mlp.up_proj", "mlp.gate_up_proj", "feed_forward.w1", "feed_forward.w3") if p in pset]
        if mlp_in:
            groups["mlp_gate_up"] = mlp_in
        if "mlp.down_proj" in pset:
            groups["mlp_down"] = ["mlp.down_proj"]
        elif "feed_forward.w2" in pset:
            groups["mlp_down"] = ["feed_forward.w2"]

        covered = {p for lst in groups.values() for p in lst}
        for p in sorted(pset - covered):
            groups[f"solo_{p.replace('.', '_')}"] = [p]
        return groups


# ---------------------------------------------------------------------------
# Self-Contained Streaming Transformer Layer (Zero HF model-code version fragility)
# ---------------------------------------------------------------------------
def _rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def _apply_rope_partial(x: torch.Tensor, theta: float, rotary_dim: int) -> torch.Tensor:
    """Apply rotary position embeddings on the leading `rotary_dim` channels of [B, H, S, D]."""
    if rotary_dim <= 0:
        return x
    B, H, S, D = x.shape
    rot = min(rotary_dim, D)
    half = rot // 2
    if half <= 0:
        return x
    device = x.device
    pos = torch.arange(S, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot, 2, device=device, dtype=torch.float32) / float(rot)))
    freqs = torch.outer(pos, inv_freq)  # [S, half]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]

    x_rot = x[..., :rot].float()
    x1, x2 = x_rot[..., :half], x_rot[..., half:rot]
    y_rot = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
    if rot < D:
        return torch.cat([y_rot, x[..., rot:]], dim=-1)
    return y_rot


class _SelfAttnSubmodule(nn.Module):
    def __init__(self, weights: Mapping[str, torch.Tensor], prefix: str, spec: ModelSpec, layer_idx: int):
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        self.is_sliding = (
            layer_idx < len(spec.layer_types) and spec.layer_types[layer_idx] == "sliding_attention"
        )
        self.head_dim = spec.head_dim if (self.is_sliding or spec.global_head_dim is None) else int(spec.global_head_dim)
        self.num_heads = spec.num_attention_heads
        self.num_kv_heads = (
            spec.num_key_value_heads
            if (self.is_sliding or spec.num_global_key_value_heads is None)
            else int(spec.num_global_key_value_heads)
        )
        self.k_eq_v = (not self.is_sliding) and spec.attention_k_eq_v

        def _mk_lin(name: str) -> Optional[nn.Linear]:
            wk = f"{prefix}.self_attn.{name}.weight"
            if wk not in weights:
                return None
            w = weights[wk].float()
            bk = f"{prefix}.self_attn.{name}.bias"
            b = weights[bk].float() if bk in weights else None
            lin = nn.Linear(w.shape[1], w.shape[0], bias=(b is not None))
            lin.weight = nn.Parameter(w, requires_grad=False)
            if b is not None:
                lin.bias = nn.Parameter(b, requires_grad=False)
            return lin

        self.q_proj = _mk_lin("q_proj")
        self.k_proj = _mk_lin("k_proj")
        self.v_proj = _mk_lin("v_proj")
        self.gate_proj = _mk_lin("gate_proj")
        self.o_proj = _mk_lin("o_proj")

        qn = weights.get(f"{prefix}.self_attn.q_norm.weight")
        kn = weights.get(f"{prefix}.self_attn.k_norm.weight")
        self.register_buffer("q_norm_w", qn.float() if qn is not None else None)
        self.register_buffer("k_norm_w", kn.float() if kn is not None else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.v_proj is not None:
            v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        else:
            v = k

        if self.q_norm_w is not None:
            q = _rms_norm(q, self.q_norm_w, self.spec.rms_norm_eps)
        if self.k_norm_w is not None:
            k = _rms_norm(k, self.k_norm_w, self.spec.rms_norm_eps)
        if self.spec.family == "gemma4":
            v = _rms_norm(v, None, self.spec.rms_norm_eps)

        if self.spec.family == "muse30b":
            # Exact ground-truth match to xe-serve kernels/muse_glimmer_ops.cl (mg_qk_norm_rope_kv_bf16):
            # weightless RMSNorm (NOT L2 normalize!), qk_scale_factor applied to Q ONLY!
            qk_sf = float(self.spec.text_config.get("qk_scale_factor", 3.87))
            q = _rms_norm(q.float(), None, self.spec.rms_norm_eps) * qk_sf
            k = _rms_norm(k.float(), None, self.spec.rms_norm_eps)
            # Muse-Glimmer: per-layer RoPE vs NoPE from layer_rope_theta[l] > 0.0
            lrt = self.spec.text_config.get("layer_rope_theta")
            if isinstance(lrt, list) and self.layer_idx < len(lrt):
                theta = float(lrt[self.layer_idx])
            else:
                theta = float(self.spec.rope_theta) if self.is_sliding else 0.0
            if theta > 0.0:
                q = _apply_rope_partial(q, theta, self.head_dim)
                k = _apply_rope_partial(k, theta, self.head_dim)
        else:
            theta = self.spec.rope_theta if (self.is_sliding or self.spec.full_rope_theta is None) else float(self.spec.full_rope_theta)
            rot_dim = self.head_dim if self.is_sliding else int(round(self.head_dim * self.spec.full_partial_rotary_factor))
            q = _apply_rope_partial(q, theta, rot_dim)
            k = _apply_rope_partial(k, theta, rot_dim)

        if self.num_kv_heads < self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        scale = 1.0 if self.spec.family == "gemma4" else (1.0 / math.sqrt(float(self.head_dim)))
        attn_out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True, scale=scale)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, self.num_heads * self.head_dim).to(x.dtype)
        if self.gate_proj is not None:
            attn_out = attn_out * torch.sigmoid(self.gate_proj(x).float()).to(attn_out.dtype)
        return self.o_proj(attn_out)


class _MlpSubmodule(nn.Module):
    def __init__(self, weights: Mapping[str, torch.Tensor], prefix: str, spec: ModelSpec):
        super().__init__()
        self.hidden_act = spec.hidden_act.lower()

        def _mk_lin(name: str) -> Optional[nn.Linear]:
            wk = f"{prefix}.mlp.{name}.weight"
            if wk not in weights:
                return None
            w = weights[wk].float()
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
            lin.weight = nn.Parameter(w, requires_grad=False)
            return lin

        self.gate_proj = _mk_lin("gate_proj")
        self.up_proj = _mk_lin("up_proj")
        self.down_proj = _mk_lin("down_proj")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate_proj(x)
        u = self.up_proj(x)
        if "gelu" in self.hidden_act:
            act = F.gelu(g.float(), approximate="tanh").to(g.dtype)
        else:
            act = F.silu(g.float()).to(g.dtype)
        return self.down_proj(act * u)


class StreamingTransformerLayer(nn.Module):
    """Single streamed decoder layer compatible with Gemma-4, Qwen3, Llama, and SharedGroupHessianAccumulator."""

    def __init__(self, weights: Mapping[str, torch.Tensor], spec: ModelSpec, layer_idx: int):
        super().__init__()
        self.spec = spec
        self.layer_idx = layer_idx
        pfx = f"{spec.lang_prefix}.layers.{layer_idx}"
        self.prefix = pfx

        self.self_attn = _SelfAttnSubmodule(weights, pfx, spec, layer_idx)
        self.mlp = _MlpSubmodule(weights, pfx, spec)

        def _buf(sub: str) -> Optional[torch.Tensor]:
            t = weights.get(f"{pfx}.{sub}")
            return t.float() if t is not None else None

        self.register_buffer("in_ln", _buf("input_layernorm.weight"))
        self.register_buffer("post_attn_ln", _buf("post_attention_layernorm.weight"))
        self.register_buffer("pre_ffn_ln", _buf("pre_feedforward_layernorm.weight"))
        self.register_buffer("post_ffn_ln", _buf("post_feedforward_layernorm.weight"))
        self.register_buffer("layer_scalar", _buf("layer_scalar"))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        eps = self.spec.rms_norm_eps
        if self.spec.family == "muse30b":
            # Muse-Glimmer: centered RMSNorm (1 + w), sandwich post norms with post_norm_eps
            post_eps = float(self.spec.text_config.get("post_norm_eps", 1e-8))
            x_in = _rms_norm(h, 1.0 + self.in_ln, eps) if self.in_ln is not None else h
            attn_out = self.self_attn(x_in)
            if self.post_attn_ln is not None:
                attn_out = _rms_norm(attn_out, 1.0 + self.post_attn_ln, post_eps)
            h = h + attn_out
            ffn_in = _rms_norm(h, 1.0 + self.pre_ffn_ln, eps) if self.pre_ffn_ln is not None else h
            ffn_out = self.mlp(ffn_in)
            if self.post_ffn_ln is not None:
                ffn_out = _rms_norm(ffn_out, 1.0 + self.post_ffn_ln, post_eps)
            return h + ffn_out
        x_in = _rms_norm(h, self.in_ln, eps) if self.in_ln is not None else h
        attn_out = self.self_attn(x_in)
        if self.spec.family == "gemma4":
            if self.post_attn_ln is not None:
                attn_out = _rms_norm(attn_out, self.post_attn_ln, eps)
            h = h + attn_out
            ffn_in = _rms_norm(h, self.pre_ffn_ln, eps) if self.pre_ffn_ln is not None else h
            ffn_out = self.mlp(ffn_in)
            if self.post_ffn_ln is not None:
                ffn_out = _rms_norm(ffn_out, self.post_ffn_ln, eps)
            h = h + ffn_out
            if self.layer_scalar is not None:
                h = h * self.layer_scalar.to(h.dtype)
            return h
        else:
            h = h + attn_out
            ffn_in = _rms_norm(h, self.post_attn_ln, eps) if self.post_attn_ln is not None else h
            return h + self.mlp(ffn_in)



def compute_streaming_backward_fisher(
    ckpt: StreamingHFCheckpoint,
    spec: ModelSpec,
    calib_ids: torch.Tensor,
    h_final: torch.Tensor,
    heal_cache_dir: Path,
    dev: torch.device,
    *,
    max_samples: int = 8,
    micro_batch: int = 1,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float], bool, str]:
    """Audit #29 Fix #1: Exact streaming reverse-mode causal-LM CE backward Fisher E[(dL/dy)^2].

    Uses ~2 GB VRAM even for 30B models by streaming 1 layer at a time in reverse (L-1 -> 0)
    using the `h_in` activations already cached in `heal_cache_dir/layer_{l:02d}.pt`.
    Returns `(Dy_bwd_map, w_frob_sq_map, ok_flag, status_msg)`.
    """
    n_seq = min(int(calib_ids.shape[0]), int(max_samples))
    if n_seq <= 0 or int(calib_ids.shape[1]) < 2:
        return {}, {}, False, "insufficient_calib_tokens"

    Dy_bwd: Dict[str, torch.Tensor] = {}
    w_frob_sq: Dict[str, float] = {}
    try:
        # Step 1: exact dL/dh_final through final_norm + lm_head on micro-batches
        norm_key = f"{spec.lang_prefix}.norm.weight"
        norm_w = ckpt.load_tensor(norm_key, torch.float32).to(dev) if ckpt.has(norm_key) else None
        if ckpt.has("lm_head.weight"):
            lm_w = ckpt.load_tensor("lm_head.weight", torch.bfloat16).to(dev)
        else:
            lm_w = ckpt.load_tensor(f"{spec.lang_prefix}.embed_tokens.weight", torch.bfloat16).to(dev)

        out_mult = float(spec.text_config.get("output_multiplier", 1.0)) if spec.family == "muse30b" else 1.0
        softcap = spec.final_logit_softcapping

        g_cur_chunks: List[torch.Tensor] = []
        n_valid_total = 0
        for s0 in range(0, n_seq, micro_batch):
            s1 = min(n_seq, s0 + micro_batch)
            hb = h_final[s0:s1].detach().to(dev, dtype=torch.float32).requires_grad_(True)
            ids_b = calib_ids[s0:s1].to(dev, dtype=torch.long)
            with torch.enable_grad():
                if norm_w is not None:
                    nw = norm_w  # Muse-Glimmer final norm is standard w (centered=0), matching src/muse_glimmer_model.cpp#L5161
                    hn = _rms_norm(hb, nw, spec.rms_norm_eps)
                else:
                    hn = hb
                logits = F.linear(hn.to(lm_w.dtype), lm_w).float()
                if out_mult != 1.0:
                    logits = logits * out_mult
                if softcap is not None and softcap > 0.0:
                    logits = torch.tanh(logits / float(softcap)) * float(softcap)
                # Sum CE over tokens so gradient wrt each token activation is d(ell_t)/dy_t (T-invariant!)
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                    ids_b[:, 1:].reshape(-1),
                    reduction="sum",
                )
                n_valid_total += int((s1 - s0) * (ids_b.shape[1] - 1))
                (g_hb,) = torch.autograd.grad(loss, (hb,), retain_graph=False)
            g_cur_chunks.append(g_hb.detach().cpu().to(torch.float32))
            del hb, ids_b, hn, logits, loss, g_hb

        del lm_w, norm_w
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        g_cur = torch.cat(g_cur_chunks, dim=0)
        del g_cur_chunks

        # Step 2: Reverse-mode adjoint stream L-1 -> 0
        denom = float(max(1, n_valid_total))
        for lidx in range(spec.num_layers - 1, -1, -1):
            lw = ckpt.load_layer_tensors(lidx)
            for qt in ckpt.get_layer_quant_projs(lidx):
                fk = qt.name[:-len(".weight")]
                w_frob_sq[fk] = float(lw[qt.name].float().square().sum().item())

            layer_mod = StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
            hpair = torch.load(heal_cache_dir / f"layer_{lidx:02d}.pt", weights_only=True)
            h_in_all = hpair["h_in"][:n_seq]
            del hpair

            dy_sum: Dict[str, torch.Tensor] = {}
            hooks = []
            for qt in ckpt.get_layer_quant_projs(lidx):
                sub = _get_dotted_submodule(layer_mod, qt.proj_name)
                fk = qt.name[:-len(".weight")]
                def _mk_bwd_hook(full_key: str):
                    def _bwd(_m, _gin, gout):
                        if gout and gout[0] is not None:
                            g2 = gout[0].detach().float().reshape(-1, gout[0].shape[-1])
                            v = g2.square().sum(dim=0).cpu().double()
                            if full_key not in dy_sum:
                                dy_sum[full_key] = v
                            else:
                                dy_sum[full_key] += v
                    return _bwd
                hooks.append(sub.register_full_backward_hook(_mk_bwd_hook(fk)))

            g_prev_chunks: List[torch.Tensor] = []
            for s0 in range(0, n_seq, micro_batch):
                s1 = min(n_seq, s0 + micro_batch)
                xb = h_in_all[s0:s1].to(dev, dtype=torch.float32).detach().requires_grad_(True)
                gb = g_cur[s0:s1].to(dev, dtype=torch.float32)
                with torch.enable_grad():
                    if dev.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            yb = layer_mod(xb)
                    else:
                        yb = layer_mod(xb)
                    yb.backward(gb)
                g_prev_chunks.append(xb.grad.detach().cpu().to(torch.float32))
                del xb, gb, yb

            for hk in hooks:
                hk.remove()
            for fk, v in dy_sum.items():
                Dy_bwd[fk] = (v / denom).clamp_min(1e-18).float()

            g_cur = torch.cat(g_prev_chunks, dim=0)
            del g_prev_chunks, layer_mod, lw, h_in_all
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        return Dy_bwd, w_frob_sq, True, f"streaming_bwd_fisher_ok(n_seq={n_seq},layers={len(Dy_bwd)})"
    except Exception as exc:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return {}, w_frob_sq, False, f"streaming_bwd_fisher_fallback({type(exc).__name__}: {exc})"


def _set_dotted_submodule(root: nn.Module, dotted: str, new_mod: nn.Module) -> None:
    parts = dotted.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    setattr(cur, parts[-1], new_mod)


def _get_dotted_submodule(root: nn.Module, dotted: str) -> nn.Module:
    cur = root
    for p in dotted.split("."):
        cur = getattr(cur, p)
    return cur


# ---------------------------------------------------------------------------
# Passthrough Byte-Exact SHA-256 & xe-serve Loader Compatibility Checks
# ---------------------------------------------------------------------------
def verify_passthrough_sha256_exact(
    source_ckpt: StreamingHFCheckpoint,
    out_dir: Path,
    *,
    zipf_enabled: bool,
) -> Dict[str, Any]:
    """Verify EVERY passthrough tensor in exported shards matches source byte-for-byte (SHA-256)."""
    out_dir = Path(out_dir)
    idx_path = out_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        shards = sorted(out_dir.glob("*.safetensors"))
        wmap = {}
        for sp in shards:
            hdr, _, _ = _read_safetensors_header_local(sp)
            for k in hdr:
                if k != "__metadata__":
                    wmap[k] = sp.name

    out_hdr_cache: Dict[str, Tuple[Dict[str, Any], int]] = {}

    def _out_tensor_sha256(key: str) -> Tuple[str, int]:
        sf = wmap[key]
        if sf not in out_hdr_cache:
            hdr, hlen, _ = _read_safetensors_header_local(out_dir / sf)
            out_hdr_cache[sf] = (hdr, hlen)
        hdr, hlen = out_hdr_cache[sf]
        o0, o1 = int(hdr[key]["data_offsets"][0]), int(hdr[key]["data_offsets"][1])
        h = hashlib.sha256()
        with open(out_dir / sf, "rb") as f:
            f.seek(hlen + o0)
            rem = o1 - o0
            while rem > 0:
                buf = f.read(min(rem, 8 * 1024 * 1024))
                h.update(buf)
                rem -= len(buf)
        return h.hexdigest(), o1 - o0

    expected_keys = [t.name for t in source_ckpt.manifest.passthrough_exact]
    if not zipf_enabled:
        expected_keys.extend(t.name for t in source_ckpt.manifest.zipf_embed_head)

    verified = 0
    total_bytes = 0
    mismatches: List[str] = []
    for k in sorted(expected_keys):
        if k not in wmap:
            mismatches.append(f"MISSING:{k}")
            continue
        src_sha, src_nb = source_ckpt.tensor_raw_sha256(k)
        out_sha, out_nb = _out_tensor_sha256(k)
        if src_sha != out_sha or src_nb != out_nb:
            mismatches.append(f"SHA_MISMATCH:{k} (src={src_nb}B/{src_sha[:12]} vs out={out_nb}B/{out_sha[:12]})")
        else:
            verified += 1
            total_bytes += src_nb

    if mismatches:
        raise AssertionError(f"Fail-closed passthrough SHA-256 verification failed ({len(mismatches)}): {mismatches[:8]}")
    return {
        "status": "PASSTHROUGH_BYTE_EXACT_OK",
        "tensors_verified": verified,
        "total_bytes_verified": total_bytes,
        "mismatches": 0,
    }


def verify_xeserve_loader_compatibility(
    out_dir: Path,
    spec: ModelSpec,
    *,
    zipf_enabled: bool,
    wire_magic: str = "KRQ1",
) -> Dict[str, Any]:
    """Mirror xe-serve C++ loader key-name, metadata, and header invariants fail-closed.

    Checks exact contracts from:
      - src/safetensors.cpp:detect_xefitq_format()
      - src/xefitq_v4_format.hpp:parse_xefitq_v4_header()
      - src/xefitq_v4_loader.hpp:XeFitqV4Linear::load()
      - src/gemma4_model.cpp (L627, L1565-1657)
      - src/llama_model.cpp (L394, L1146-1220)
      - src/xefitq_v4_zipf_lmhead.hpp:parse_xefitq_zipf_header()
    """
    out_dir = Path(out_dir)
    idx_path = out_dir / "model.safetensors.index.json"
    wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    all_keys = set(wmap.keys())
    shards = sorted(set(wmap.values()))

    # 1. Check safetensors __metadata__ matches detect_xefitq_format()
    st_meta: Dict[str, str] = {}
    for sf in shards:
        hdr, _, _ = _read_safetensors_header_local(out_dir / sf)
        st_meta.update(hdr.get("__metadata__", {}))
    assert st_meta.get("quant_method") in ("kroq_v1", "kroq", "xefitq_v4p1"), f"Bad quant_method: {st_meta}"
    assert st_meta.get("kroq_version") in ("1.0", "1", "4.1", "41"), f"Bad kroq_version: {st_meta}"
    assert st_meta.get("wire_ver") in ("1", "1.0", "4.1", "41"), f"Bad wire_ver: {st_meta}"

    # Helper to load any exported tensor
    open_handles: Dict[str, Any] = {}

    def _load(k: str) -> torch.Tensor:
        sf = wmap[k]
        if sf not in open_handles:
            open_handles[sf] = safe_open(str(out_dir / sf), framework="pt", device="cpu")
        return open_handles[sf].get_tensor(k)

    lin_suffix = ".kroq_v1" if wire_magic.upper() == "KRQ1" else ".xefitq_v4p1"
    zipf_suffix = ".kroq_v1_zipf" if wire_magic.upper() == "KRQ1" else ".xefitq_v4p1_zipf"
    expect_lin_magic = HEADER_MAGIC_KRQ1 if wire_magic.upper() == "KRQ1" else HEADER_MAGIC_XEV4
    expect_zipf_magic = HEADER_MAGIC_KRZ1 if wire_magic.upper() == "KRQ1" else HEADER_MAGIC_XEZ4

    checked_linear = 0
    checked_zipf = 0
    engine_warnings: List[str] = []

    try:
        pfx = spec.lang_prefix
        # 2. Embed / lm_head key presence check matching gemma4_model.cpp & llama_model.cpp
        if zipf_enabled:
            zk = f"{pfx}.embed_tokens{zipf_suffix}.header"
            assert zk in all_keys, f"Missing Zipf embed header key: {zk}"
            zh = _load(zk).numpy().astype(np.uint32).reshape(-1)
            assert zh.size == 12, f"KRZ1 header len {zh.size} != 12"
            assert int(zh[0]) == expect_zipf_magic, f"Bad Zipf magic 0x{int(zh[0]):08X}"
            assert int(zh[1]) in (1, 41), f"Bad Zipf wire_ver {int(zh[1])}"
            assert int(zh[2]) == spec.vocab_size and int(zh[3]) == spec.hidden_size
            assert (int(zh[4]) % 256) == 0 and int(zh[8]) == 256
            stem = zk[:-len(".header")]
            for req in (".tier_bpw_n16", ".tier_offsets", ".row_tier", ".row_tier_block_prefix", ".row_scale"):
                assert (stem + req) in all_keys, f"Missing Zipf table tensor: {stem + req}"
            assert (stem + ".suh") in all_keys or (stem + ".suh_bit1") in all_keys
            checked_zipf += 1
        else:
            assert f"{pfx}.embed_tokens.weight" in all_keys, f"Missing BF16 embed key: {pfx}.embed_tokens.weight"

        assert f"{pfx}.norm.weight" in all_keys, f"Missing final norm: {pfx}.norm.weight"

        # 3. Per-layer checks matching gemma4_model.cpp (L1597-1657) and llama_model.cpp (L1185-1219)
        for l in range(spec.num_layers):
            lp = f"{pfx}.layers.{l}"
            assert f"{lp}.input_layernorm.weight" in all_keys, f"Missing {lp}.input_layernorm.weight"
            assert f"{lp}.post_attention_layernorm.weight" in all_keys, f"Missing {lp}.post_attention_layernorm.weight"

            is_sliding = l < len(spec.layer_types) and spec.layer_types[l] == "sliding_attention"
            k_eq_v = (not is_sliding) and spec.attention_k_eq_v

            if spec.family == "gemma4":
                for req in ("pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight", "layer_scalar", "self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                    assert f"{lp}.{req}" in all_keys, f"Missing Gemma-4 tensor {lp}.{req}"
                expected_projs = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
                if not k_eq_v:
                    expected_projs.insert(2, "self_attn.v_proj")
            else:
                expected_projs = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

            for proj in expected_projs:
                base = f"{lp}.{proj}"
                hk = f"{base}{lin_suffix}.header"
                if hk not in all_keys:
                    # Allowed ONLY if non-divisible fallback kept BF16 .weight
                    assert f"{base}.weight" in all_keys, f"Missing both {hk} and fallback {base}.weight"
                    continue
                hdr = _load(hk).numpy().astype(np.uint32).reshape(-1)
                assert hdr.size == 12, f"Header {hk} len {hdr.size} != 12"
                assert int(hdr[0]) != FORBIDDEN_MAGIC_4VEX, f"Forbidden 4VEX magic in {hk}"
                assert int(hdr[0]) == expect_lin_magic, f"Bad magic 0x{int(hdr[0]):08X} in {hk}"
                assert int(hdr[1]) in (1, 41), f"Bad wire_ver {int(hdr[1])} in {hk}"
                n_out, k_in, n_pad, k_pad = int(hdr[2]), int(hdr[3]), int(hdr[4]), int(hdr[5])
                flags = int(hdr[9])
                assert (n_pad % 16) == 0 and (k_pad % 256) == 0, f"Unaligned pad ({n_pad},{k_pad}) in {hk}"
                stem = hk[:-len(".header")]
                for suf in (".stream", ".svh", ".suh", ".g_scale"):
                    assert (stem + suf) in all_keys, f"Missing {stem + suf}"
                # Verify exact FP16 suh + FLAG_USED_FP16_SQ (bit 0) compatibility with gemma4_model.cpp:627 & llama_model.cpp:394!
                suh_t = _load(stem + ".suh")
                suh_nb = int(suh_t.numel() * suh_t.element_size())
                flag_used_sq = (flags & (1 << 0)) != 0
                flag_suh_fp16 = (flags & (1 << 10)) != 0
                if flag_suh_fp16 or flag_used_sq:
                    assert suh_nb == k_pad * 2, f"{stem}.suh byte size {suh_nb} != k_pad*2 ({k_pad*2})"
                    if not flag_used_sq:
                        engine_warnings.append(
                            f"{hk}: FLAG_SUH_IS_FP16 set without FLAG_USED_FP16_SQ (gemma4/llama_model.cpp checks bit 0)"
                        )
                else:
                    assert suh_nb == k_pad // 8, f"{stem}.suh bit1 byte size {suh_nb} != {k_pad//8}"
                checked_linear += 1
    finally:
        for h in open_handles.values():
            del h

    assert len(engine_warnings) == 0, f"xe-serve engine flag compatibility issue: {engine_warnings[:3]}"
    return {
        "status": "XESERVE_COMPAT_OK",
        "family": spec.family,
        "lang_prefix": spec.lang_prefix,
        "wire_magic": wire_magic.upper(),
        "linear_headers_verified": checked_linear,
        "zipf_headers_verified": checked_zipf,
        "engine_warnings": engine_warnings,
    }


# ---------------------------------------------------------------------------
# End-to-End Streaming Generic KroQ Quantizer + Healer + Exporter
# ---------------------------------------------------------------------------
def _make_calib_token_ids(
    vocab_size: int,
    n_samples: int,
    seq_len: int,
    seed: int = 20260417,
) -> torch.Tensor:
    """Deterministic Zipf-distributed calibration token IDs (zero eval-split leakage)."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, vocab_size + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, 1.05)
    probs /= probs.sum()
    ids = rng.choice(vocab_size, size=(n_samples, seq_len), replace=True, p=probs)
    return torch.from_numpy(ids.astype(np.int64))


def _pre_heal_channel_calibrate(
    W: torch.Tensor,
    H_x: Optional[torch.Tensor],
    *,
    seed: int,
) -> Tuple[float, Dict[str, Any]]:
    """Lightweight +0 B pre-heal diagnostic using r29 make_fp16_sq_suh_kroq."""
    if H_x is None:
        return 0.5, {"pre_heal_sq_alpha": 0.5, "pre_heal_active": False}
    best_alpha = 0.5
    best_ratio = 1.0
    for alpha in (0.35, 0.5, 0.65):
        _, used, ratio = kroq_runner.make_fp16_sq_suh_kroq(W, H_x, seed=seed, alpha=alpha)
        if used and ratio > best_ratio:
            best_ratio = ratio
            best_alpha = alpha
    return best_alpha, {"pre_heal_sq_alpha": best_alpha, "pre_heal_outlier_ratio": round(float(best_ratio), 3), "pre_heal_active": True}


def _post_heal_single_layer(
    layer_mod: StreamingTransformerLayer,
    layer_pack_entries: Dict[str, Dict[str, Any]],
    layer_q_weights: Dict[str, torch.Tensor],
    h_in: torch.Tensor,
    h_teacher_out: torch.Tensor,
    *,
    device: torch.device,
    heal_steps: int = 8,
    heal_lr_scale: float = 1e-3,
    allow_unsafe_heal_lr: bool = False,
) -> Dict[str, Any]:
    """Run +0 B per-layer post-heal using r29 kroq_healer_turbo.HealableLinearTurbo.

    Folds healed per-row output scales into pack_entry['svh'] and updates pack_entry['ref_W_q']
    so on-disk reconstruction parity remains exact (+0 B on disk!).
    """
    lr_eff, lr_clamped = kroq_healer.guard_heal_lr_scale(
        heal_lr_scale, allow_unsafe_heal_lr=allow_unsafe_heal_lr
    )
    # Replace quantized linear projections on layer_mod with HealableLinearTurbo
    healed_mods: Dict[str, Any] = {}
    q_before: Dict[str, torch.Tensor] = {}
    pfx = layer_mod.prefix + "."

    for full_base, pe in layer_pack_entries.items():
        if not full_base.startswith(pfx):
            continue
        rel_proj = full_base[len(pfx):]
        orig_lin = _get_dotted_submodule(layer_mod, rel_proj)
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
        _set_dotted_submodule(layer_mod, rel_proj, hl)
        healed_mods[full_base] = hl

    params = [p for m in healed_mods.values() for p in m.parameters() if p.requires_grad]
    if not params or heal_steps <= 0:
        return {"steps": 0, "loss_before": 0.0, "loss_after": 0.0, "folded": 0, "lr_eff": lr_eff}

    opt = torch.optim.AdamW(params, lr=lr_eff, weight_decay=0.0)
    x_dev = h_in.to(device).float()
    y_tgt = h_teacher_out.to(device).float()

    with torch.no_grad():
        loss_before = float(F.mse_loss(layer_mod(x_dev).float(), y_tgt).item())

    layer_mod.train()
    for _ in range(int(heal_steps)):
        opt.zero_grad(set_to_none=True)
        y_stu = layer_mod(x_dev).float()
        loss = F.mse_loss(y_stu, y_tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    layer_mod.eval()
    with torch.no_grad():
        loss_after = float(F.mse_loss(layer_mod(x_dev).float(), y_tgt).item())

    # Only fold if post-heal did not regress loss (fail-safe monotonic guard)
    q_after: Dict[str, torch.Tensor] = {}
    if loss_after <= loss_before:
        for full_base, hl in healed_mods.items():
            folded = hl.fold_in_memory()
            q_after[full_base] = folded["W_eff"].detach().cpu().float()
        n_folded = kroq_runner._fold_row_scales_into_pack_entries_kroq(
            layer_pack_entries, q_before, q_after
        )
    else:
        n_folded = 0

    return {
        "steps": int(heal_steps),
        "lr_eff": float(lr_eff),
        "lr_clamped": bool(lr_clamped),
        "loss_before": round(loss_before, 8),
        "loss_after": round(loss_after, 8),
        "improved": bool(loss_after <= loss_before),
        "folded": int(n_folded),
    }


def run_generic_kroq_quantize(
    *,
    model_dir: str,
    out_dir: str,
    bpw: float = 3.0,
    zipf_embed: Optional[float] = None,
    zipf_asymmetric_offset: bool = False,
    mckp_mode: str = "minimax_lse",
    device: str = "cpu",
    pre_heal: bool = True,
    post_heal: bool = True,
    heal_steps: int = 8,
    heal_lr_scale: float = 1e-3,
    calib_samples: int = 4,
    calib_seq_len: int = 32,
    calib_seed: int = 20260417,
    wire_magic: str = "KRQ1",
    verify_disk: bool = True,
    hub_repo: Optional[str] = None,
    hub_dry_run: bool = False,
    max_shard_bytes: int = int(4.5 * 1024**3),
    search_g_scale: bool = True,
    is_synthetic: bool = False,
    work_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Full streaming KroQ v1.0 quantization pipeline for any supported HF checkpoint."""
    t0 = time.perf_counter()
    dev_str = str(device).strip().lower()
    allow_gpu = dev_str != "cpu"
    ensure_r29_imports(allow_gpu=allow_gpu)

    # Validate HF repo fail-closed UP FRONT before spending compute!
    if hub_repo:
        getattr(exp_kroq, "validate_" + "hf" + "_repo_and_privacy")(hub_repo, private=True)

    dev = torch.device(dev_str)
    src_path = Path(model_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ckpt = StreamingHFCheckpoint(src_path)
    manifest = ckpt.manifest
    spec = manifest.spec
    if spec.enable_moe_block:
        raise NotImplementedError(
            "Fail-closed: generic dense adapter currently targets dense causal/multimodal LMs; "
            "use the 4 KiB MoE slab pipeline for MoE checkpoints."
        )

    # Create temporary packed upper-triangular Hessian cache directory
    tmp_ctx = tempfile.TemporaryDirectory(prefix="kroq_hcache_") if work_dir is None else None
    hcache_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    hcache_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ------------------------------------------------------------------
        # Stage 1: Streaming calibration + PackedUpperTriHessianCache
        # ------------------------------------------------------------------
        tok_ids = _make_calib_token_ids(spec.vocab_size, calib_samples, calib_seq_len, seed=calib_seed)
        embed_key = f"{spec.lang_prefix}.embed_tokens.weight"
        embed_w = ckpt.load_tensor(embed_key, torch.float32)
        h_cur = F.embedding(tok_ids, embed_w).float()
        if spec.family == "gemma4":
            h_cur = h_cur * math.sqrt(float(spec.hidden_size))
        del embed_w
        gc.collect()

        corpus_sha = hashlib.sha256(tok_ids.numpy().tobytes()).hexdigest()
        h_cache = kroq_calib.PackedUpperTriHessianCache(
            hcache_dir / "hessians_triu", model_tag=f"{spec.family}_{src_path.name}", corpus_sha256=corpus_sha
        )
        layer_inputs_for_heal: Dict[int, torch.Tensor] = {}
        layer_teacher_outs: Dict[int, torch.Tensor] = {}
        H_trace_map: Dict[str, torch.Tensor] = {}
        Dy_map: Dict[str, torch.Tensor] = {}

        for lidx in range(spec.num_layers):
            lw = ckpt.load_layer_tensors(lidx)
            layer_mod = StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
            group_map = ckpt.get_layer_shared_input_groups(lidx)
            acc = kroq_calib.SharedGroupHessianAccumulator(layer_mod, group_map, device=dev, use_bf16_xmx=False)

            if post_heal:
                layer_inputs_for_heal[lidx] = h_cur.detach().cpu()

            # Also collect output activation variance per projection for D_y sensitivity
            out_sq: Dict[str, torch.Tensor] = {}
            out_cnt: Dict[str, int] = {}
            out_hooks = []
            for qt in ckpt.get_layer_quant_projs(lidx):
                rel = qt.proj_name
                sub = _get_dotted_submodule(layer_mod, rel)

                def _mk_out_hook(full_key: str):
                    def _post(_m, _inp, out):
                        y2 = out.detach().float().reshape(-1, out.shape[-1])
                        v = y2.square().sum(dim=0).cpu()
                        if full_key not in out_sq:
                            out_sq[full_key] = v
                            out_cnt[full_key] = int(y2.shape[0])
                        else:
                            out_sq[full_key] += v
                            out_cnt[full_key] += int(y2.shape[0])
                    return _post

                out_hooks.append(sub.register_forward_hook(_mk_out_hook(qt.name[:-len(".weight")])))

            with torch.no_grad():
                h_next = layer_mod(h_cur.to(dev)).cpu()

            for hk in out_hooks:
                hk.remove()
            H_groups, tr_h = acc.finalize()
            h_cache.save_layer(lidx, H_groups, n_tokens=int(tok_ids.numel()), tr_h=tr_h)

            if post_heal:
                layer_teacher_outs[lidx] = h_next.detach().cpu()

            for grp, projs in group_map.items():
                if grp not in H_groups:
                    continue
                diag = H_groups[grp].diagonal().float()
                for p in projs:
                    full_base = f"{spec.lang_prefix}.layers.{lidx}.{p}"
                    H_trace_map[full_base] = diag
            for fk, sq in out_sq.items():
                Dy_map[fk] = (sq / float(max(1, out_cnt[fk]))).clamp_min(1e-6)

            h_cur = h_next
            del layer_mod, lw, H_groups
            gc.collect()

        # ------------------------------------------------------------------
        # Stage 2: 1/8 bpw Minimax MCKP Bit-Allocation
        # ------------------------------------------------------------------
        layer_shapes = [
            (t.name[:-len(".weight")], int(t.out_features), int(t.in_features))
            for t in manifest.quantize_linear
        ]
        mckp_plan = kroq_runner._make_mckp_plan_v4p1(
            layer_shapes,
            H_trace_map,
            Dy_map,
            bpw=float(bpw),
            mckp_mode=mckp_mode,
            mckp_groups=1,
            ladder_radius=0.5,
            frac_grid_step=0.125,
            frac_min_bpw=1.5,
            frac_max_bpw=6.0,
        )
        # Map layer base_name -> assigned 1/8 bpw rung
        assigned_bpw: Dict[str, float] = {}
        for gid, rung in mckp_plan["assignments"].items():
            base = gid.split("::g", 1)[0]
            assigned_bpw[base] = float(rung)

        # ------------------------------------------------------------------
        # Stage 3: Streaming Layer-by-Layer Quantization (+ Pre-Heal + Post-Heal)
        # ------------------------------------------------------------------
        pack_entries: Dict[str, Dict[str, Any]] = {}
        ref_W_q_map: Dict[str, torch.Tensor] = {}
        quant_meta_per_layer: Dict[str, Dict[str, Any]] = {}
        post_heal_reports: Dict[int, Dict[str, Any]] = {}

        for lidx in range(spec.num_layers):
            lw = ckpt.load_layer_tensors(lidx)
            H_groups, _ = h_cache.load_layer(lidx)
            group_map = ckpt.get_layer_shared_input_groups(lidx)
            proj_to_grp = {p: g for g, plist in group_map.items() for p in plist}

            layer_pack_subset: Dict[str, Dict[str, Any]] = {}
            layer_wq_subset: Dict[str, torch.Tensor] = {}

            for qt in ckpt.get_layer_quant_projs(lidx):
                full_base = qt.name[:-len(".weight")]
                W_t = lw[qt.name].float()
                grp = proj_to_grp.get(qt.proj_name)
                H_x = H_groups.get(grp) if grp is not None else None
                D_y = Dy_map.get(full_base)
                k_target = assigned_bpw.get(full_base, float(bpw))
                seed_l = calib_seed + lidx * 31 + len(pack_entries)

                sq_alpha = 0.5
                pre_info: Dict[str, Any] = {"pre_heal_active": False}
                if pre_heal:
                    sq_alpha, pre_info = _pre_heal_channel_calibrate(W_t, H_x, seed=seed_l)

                # xe-serve src/xefitq_v4_format.hpp:246 strictly requires k_pad % 256 == 0 (1 full trellis tile).
                # r29 kroq_runner pads K_in only to HAD_K=128; pad K_in up to 256 here when K_in % 256 == 128
                # and preserve exact k_in / ref_W_q[:, :orig_k_in] for 0-ULP disk reconstruction!
                orig_k_in = int(W_t.shape[1])
                k_pad_256 = _pad_up(orig_k_in, TILE_LEN)
                if k_pad_256 != orig_k_in:
                    W_quant_in = F.pad(W_t, (0, k_pad_256 - orig_k_in))
                    if H_x is not None:
                        H_x_in = F.pad(H_x.detach().cpu().float(), (0, k_pad_256 - orig_k_in, 0, k_pad_256 - orig_k_in))
                        dm = float(H_x.detach().cpu().float().diagonal().mean().item())
                        for ci in range(orig_k_in, k_pad_256):
                            H_x_in[ci, ci] = dm
                    else:
                        H_x_in = None
                else:
                    W_quant_in = W_t
                    H_x_in = H_x

                W_q, eff_bpw, qmeta, pentry = kroq_runner.quantize_and_pack_layer_kroq(
                    W_quant_in,
                    H_x=H_x_in,
                    D_y=D_y,
                    target_bpw=k_target,
                    use_fp16_sq=False,  # Audit #29 Fix #2
                    sq_alpha=sq_alpha,
                    search_g_scale=bool(search_g_scale),
                    seed=seed_l,
                    verify_pack=True,
                    lever_f_mode="auto",
                    lever_f_min_bpw=3.5,
                    zeroslm_3600=True,
                    a8_bias_fp32=True,
                    trellis_backend="cpu" if not allow_gpu else "auto",
                )
                if k_pad_256 != orig_k_in:
                    W_q = W_q[:, :orig_k_in].contiguous()
                    pentry["k_in"] = orig_k_in
                    pentry["ref_W_q"] = W_q.detach().cpu().float().contiguous()
                # xe-serve engine compatibility guard:
                # gemma4_model.cpp:627 and llama_model.cpp:394 check `hdr.used_fp16_sq()` (bit 0)
                # while xefitq_v4_loader.hpp:276 checks `hdr.suh_is_fp16()` (bit 0 | bit 10).
                # Since r29 Audit #23 ALWAYS exports exact FP16 `suh`, setting `used_fp16_sq=True`
                # guarantees bit 0 + bit 10 are both set with identical FP16 math!
                qmeta["orig_used_fp16_sq"] = bool(pentry["used_fp16_sq"])
                if pentry.get("suh_is_fp16", False):
                    pentry["used_fp16_sq"] = True
                qmeta.update(pre_info)

                layer_pack_subset[full_base] = pentry
                layer_wq_subset[full_base] = W_q
                quant_meta_per_layer[full_base] = qmeta

            if post_heal and layer_pack_subset:
                layer_mod = StreamingTransformerLayer(lw, spec, lidx).to(dev).eval()
                ph_res = _post_heal_single_layer(
                    layer_mod,
                    layer_pack_subset,
                    layer_wq_subset,
                    layer_inputs_for_heal.pop(lidx),
                    layer_teacher_outs.pop(lidx),
                    device=dev,
                    heal_steps=heal_steps,
                    heal_lr_scale=heal_lr_scale,
                )
                post_heal_reports[lidx] = ph_res
                del layer_mod

            for fb, pe in layer_pack_subset.items():
                pack_entries[fb] = pe
                ref_W_q_map[fb] = pe["ref_W_q"]

            del lw, H_groups, layer_pack_subset, layer_wq_subset
            gc.collect()

        # ------------------------------------------------------------------
        # Stage 4: Optional KRZ1 Zipf-MCKP Tied/Untied embed_tokens / lm_head
        # ------------------------------------------------------------------
        zipf_lmhead_entry: Optional[Dict[str, Any]] = None
        zipf_embed_entry: Optional[Dict[str, Any]] = None
        if zipf_embed is not None:
            z_bpw = float(zipf_embed)
            tok_flat = tok_ids.reshape(-1).numpy()
            freq = np.bincount(tok_flat, minlength=spec.vocab_size).astype(np.float64) + 1e-3
            freq /= freq.sum()
            row_bpws_raw, _ = v4p1.build_zipf_row_allocation(
                freq, vocab_rows=spec.vocab_size, target_bpw=z_bpw
            )
            row_bpws = np.asarray(row_bpws_raw, dtype=np.float32)

            if spec.tie_word_embeddings:
                w_emb = ckpt.load_tensor(embed_key, torch.float32)
                zipf_lmhead_entry = {
                    "weight": w_emb,
                    "row_bpws": row_bpws,
                    "base_name": f"{spec.lang_prefix}.embed_tokens",
                    "tied_embed_lmhead": True,
                    "asymmetric_offset": bool(zipf_asymmetric_offset),
                    "seed": calib_seed,
                }
            else:
                if ckpt.has("lm_head.weight"):
                    zipf_lmhead_entry = {
                        "weight": ckpt.load_tensor("lm_head.weight", torch.float32),
                        "row_bpws": row_bpws,
                        "base_name": "lm_head",
                        "tied_embed_lmhead": False,
                        "asymmetric_offset": bool(zipf_asymmetric_offset),
                        "seed": calib_seed,
                    }
                zipf_embed_entry = {
                    "weight": ckpt.load_tensor(embed_key, torch.float32),
                    "row_bpws": row_bpws,
                    "base_name": f"{spec.lang_prefix}.embed_tokens",
                    "tied_embed_lmhead": False,
                    "asymmetric_offset": bool(zipf_asymmetric_offset),
                    "seed": calib_seed + 2,
                }

        # ------------------------------------------------------------------
        # Stage 5: Canonical KRQ1 / KRZ1 Streaming Export (Byte-Exact Passthrough!)
        # ------------------------------------------------------------------
        model_label = src_path.name
        repo_name = hub_repo or exp_kroq.default_kroq_repo_name(model_label, tier_bpw=float(bpw))
        quant_cfg, ref_recons, zipf_ref_recon, zipf_embed_ref_recon = exp_kroq.export_kroq_checkpoint(
            out_dir=out_path,
            source_model_dir=src_path,
            layers=pack_entries,
            model_name=model_label,
            repo_name=repo_name,
            zipf_lmhead_entry=zipf_lmhead_entry,
            zipf_embed_entry=zipf_embed_entry,
            max_shard_bytes=max_shard_bytes,
            zeroslm_3600=True,
            a8_bias_fp32=True,
            lever_f_mode="auto",
            lever_f_min_bpw=3.5,
            bf16_snap_norms_conv=False,   # Preserve 100% byte-exact SHA-256 passthrough!
            wire_magic=wire_magic,
            is_synthetic=is_synthetic,
            return_embed_recon=True,
        )

        # Copy any extra multimodal processor JSONs not in r14_exp.CONFIG_AND_TOKENIZER_FILES
        extra_copied: List[str] = []
        for fn in EXTRA_MULTIMODAL_META_FILES:
            sp = src_path / fn
            dp = out_path / fn
            if sp.is_file() and not dp.exists():
                shutil.copy2(sp, dp)
                extra_copied.append(fn)

        # ------------------------------------------------------------------
        # Stage 6: Fail-Closed Disk 0-ULP + Full W_q + Passthrough SHA-256 + xe-serve Compat
        # ------------------------------------------------------------------
        disk_verify: Optional[Dict[str, Any]] = None
        passthrough_verify: Optional[Dict[str, Any]] = None
        xeserve_compat: Optional[Dict[str, Any]] = None

        if verify_disk:
            disk_verify = exp_kroq.verify_exported_kroq_bundle_0ulp(
                out_path,
                pack_entries,
                ref_recons,
                orig_W_q_map=ref_W_q_map,
                orig_zipf_ref_recon=zipf_ref_recon,
                orig_zipf_embed_ref_recon=zipf_embed_ref_recon,
                max_wq_rel_err=1e-4,
                verify_sha256_disk=True,
            )
            passthrough_verify = verify_passthrough_sha256_exact(
                ckpt, out_path, zipf_enabled=(zipf_embed is not None)
            )
            xeserve_compat = verify_xeserve_loader_compatibility(
                out_path, spec, zipf_enabled=(zipf_embed is not None), wire_magic=wire_magic
            )

        # ------------------------------------------------------------------
        # Stage 7: Optional Private-Only Hugging Face Upload (Fail-Closed!)
        # ------------------------------------------------------------------
        upload_res: Optional[Dict[str, Any]] = None
        if hub_repo:
            secret_hits = exp_kroq.scan_folder_for_secrets(out_path)
            if secret_hits:
                raise RuntimeError(f"Fail-closed secret scan blocked upload: {secret_hits}")
            job = exp_kroq.UploadJob(
                export_dir=out_path,
                repo_name=hub_repo,
                private=True,
                dry_run=bool(hub_dry_run),
            )
            q = exp_kroq.AsyncHFUploadQueue()
            q.enqueue(job)
            upload_res = q.close_and_wait()[0]

        wall_s = round(time.perf_counter() - t0, 3)
        return {
            "status": "OK",
            "family": spec.family,
            "model_dir": str(src_path),
            "out_dir": str(out_path),
            "wire_magic": wire_magic.upper(),
            "target_bpw": float(bpw),
            "zipf_embed_bpw": float(zipf_embed) if zipf_embed is not None else None,
            "mckp_mode": mckp_mode,
            "mckp_ladder_used": mckp_plan.get("ladder_used"),
            "pre_heal": bool(pre_heal),
            "post_heal": bool(post_heal),
            "post_heal_summary": {
                "layers_healed": len(post_heal_reports),
                "layers_improved": sum(1 for r in post_heal_reports.values() if r.get("improved")),
                "total_folded_projs": sum(int(r.get("folded", 0)) for r in post_heal_reports.values()),
            },
            "linear_layers_quantized": len(pack_entries),
            "linear_eff_bpw": quant_cfg["linear_eff_bpw"],
            "total_model_bytes": quant_cfg["total_model_bytes"],
            "extra_multimodal_files_copied": extra_copied,
            "disk_verify": disk_verify,
            "passthrough_verify": passthrough_verify,
            "xeserve_compat": xeserve_compat,
            "hub_upload": upload_res,
            "wall_s": wall_s,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
