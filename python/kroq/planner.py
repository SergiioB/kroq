# SPDX-License-Identifier: Apache-2.0
"""KroQ v5.1/v5.2 elasticity-weighted multi-domain RD-calibrated MCKP planner (100% parameterized, CPU-only)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .format import NVME_PAGE_BYTES, TILE_LEN, ZIPF_BLOCK_ROWS

MIN_NO_SALT_N16 = 16  # 1.000 bpw (kt >= 1 on all 16 steps, zero step_salt)
MAX_LEGAL_N16 = 96    # 6.000 bpw

RD_SLOPE_DB_PER_BPW = 5.86
RD_SLOPE_LOG10 = RD_SLOPE_DB_PER_BPW / 10.0  # 0.586
RD_ANCHOR_BPW = 3.00
RD_ANCHOR_SQNR_DB = 17.23
RD_EXACT_FP16_BONUS_DB = 0.10

DOMAINS_7 = (
    "wiki",
    "latin_multilingual",
    "cjk_multilingual",
    "code",
    "math",
    "json",
    "reasoning",
)
PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")

LMHEAD_MODES: Dict[str, Dict[str, Any]] = {
    "krz1_ldlq_zipf_5p0": {
        "format": "krz1",
        "ldlq": True,
        "zipf_mckp": True,
        "tier_n16": (72, 80, 96),
        "tier_fracs": (0.527835, 0.208247, 0.263918),
        "desc": "KRZ1 Zipf-MCKP Block-256 H-LDLQ 5.00b avg (6.0b hot / 5.0b mid / 4.5b cold)",
    },
    "krz1_ldlq_unif_5p0": {
        "format": "krz1",
        "ldlq": True,
        "zipf_mckp": False,
        "tier_n16": (80,),
        "tier_fracs": (1.0,),
        "desc": "KRZ1 Uniform Block-256 H-LDLQ 5.00b (n16=80)",
    },
    "krz1_ldlq_zipf_5p5": {
        "format": "krz1",
        "ldlq": True,
        "zipf_mckp": True,
        "tier_n16": (80, 88, 96),
        "tier_fracs": (0.329897, 0.340206, 0.329897),
        "desc": "KRZ1 Zipf-MCKP Block-256 H-LDLQ 5.50b avg",
    },
    "krz1_ldlq_6p0": {
        "format": "krz1",
        "ldlq": True,
        "zipf_mckp": False,
        "tier_n16": (96,),
        "tier_fracs": (1.0,),
        "desc": "KRZ1 Uniform Block-256 H-LDLQ 6.00b (n16=96)",
    },
    "bf16": {
        "format": "bf16",
        "ldlq": False,
        "zipf_mckp": False,
        "tier_n16": (),
        "tier_fracs": (),
        "desc": "BF16 lossless lm_head",
    },
}

DENSE_SPINE_2P50: Dict[str, int] = {
    "shared_expert.gate_proj": 88,
    "shared_expert.up_proj": 88,
    "shared_expert.down_proj": 88,
    "linear_attn.in_proj_qkv": 80,
    "linear_attn.in_proj_z": 80,
    "linear_attn.out_proj": 80,
    "self_attn.q_proj": 80,
    "self_attn.k_proj": 80,
    "self_attn.v_proj": 80,
    "self_attn.o_proj": 80,
}

DENSE_SPINE_SHARED96: Dict[str, int] = {
    "shared_expert.gate_proj": 96,
    "shared_expert.up_proj": 96,
    "shared_expert.down_proj": 96,
    "linear_attn.in_proj_qkv": 96,
    "linear_attn.in_proj_z": 96,
    "linear_attn.out_proj": 96,
    "self_attn.q_proj": 96,
    "self_attn.k_proj": 96,
    "self_attn.v_proj": 96,
    "self_attn.o_proj": 96,
}

V52_TIER_PRESETS: Dict[str, Dict[str, Any]] = {
    "2.50": {
        "name_tag": "2.50bpw",
        "target_bpw": 2.50,
        "shared_expert_bf16": True,
        "attn_format": "krq1_table",
        "dense_spine_table": dict(DENSE_SPINE_2P50),
        "lm_head_mode": "krz1_ldlq_zipf_5p0",
        "allowed_routed_n16": (32, 40, 48, 56, 64),
        "min_down_n16": 40,          # Hard floor: down_proj >= 2.50 bpw (zero down_proj at 2.0 bpw)
        "min_down_minus_gate": 0.42,
        "zeroslm_f16_min_n16": 72,
        "n_i8_g128_moe_layers": 0,
        "band_target_delta_bpw": [
            (0.0, 0.05, -0.06),
            (0.075, 0.125, -0.10),
            (0.15, 0.325, -0.05),
            (0.35, 0.575, +0.02),
            (0.60, 0.875, +0.10),
            (0.90, 1.00, +0.04),
        ],
        "down_boost_mult": 2.35,
        "max_gate_floor_frac": 0.96,
        "max_total_floor_frac": 0.65,
        "alpha_eb": 0.08,
        "beta_max": 0.15,
        "gamma_expert": 0.92,
        "fisher_expert_blend": 0.28,
        "fisher_layer_blend": 0.15,
        "domain_elasticity_w": [2.85, 1.85, 1.55, 1.15, 0.70, 0.80, 0.85],
    },
    "3.50": {
        "name_tag": "3.50bpw",
        "target_bpw": 3.50,
        "shared_expert_bf16": True,
        "attn_format": "int8_g128",
        "dense_spine_table": dict(DENSE_SPINE_SHARED96),
        "lm_head_mode": "krz1_ldlq_zipf_5p0",
        "allowed_routed_n16": (48, 56, 64, 72, 80),
        "min_down_n16": 48,
        "min_down_minus_gate": 0.32,
        "zeroslm_f16_min_n16": 72,
        "n_i8_g128_moe_layers": 0,
        "band_target_delta_bpw": [
            (0.0, 0.05, -0.22),
            (0.075, 0.125, -0.26),
            (0.15, 0.325, -0.14),
            (0.35, 0.575, +0.08),
            (0.60, 0.875, +0.30),
            (0.90, 1.00, +0.04),
        ],
        "down_boost_mult": 2.85,
        "max_gate_floor_frac": 0.78,
        "max_total_floor_frac": 0.65,
        "alpha_eb": 0.06,
        "beta_max": 0.12,
        "gamma_expert": 0.90,
        "fisher_expert_blend": 0.25,
        "fisher_layer_blend": 0.15,
        "domain_elasticity_w": [2.25, 1.70, 1.40, 1.25, 0.90, 0.95, 0.95],
    },
    "4.50": {
        "name_tag": "4.50bpw",
        "target_bpw": 4.50,
        "shared_expert_bf16": True,
        "attn_format": "int8_g128",
        "dense_spine_table": dict(DENSE_SPINE_SHARED96),
        "lm_head_mode": "krz1_ldlq_6p0",
        "allowed_routed_n16": (56, 64, 72, 80, 88, 96),
        "min_down_n16": 56,
        "min_down_minus_gate": 0.32,
        "zeroslm_f16_min_n16": 72,
        "n_i8_g128_moe_layers": 0,
        "band_target_delta_bpw": [
            (0.0, 0.05, -0.20),
            (0.075, 0.125, -0.24),
            (0.15, 0.325, -0.14),
            (0.35, 0.575, +0.08),
            (0.60, 0.875, +0.30),
            (0.90, 1.00, +0.06),
        ],
        "down_boost_mult": 3.05,
        "max_gate_floor_frac": 0.68,
        "max_total_floor_frac": 0.52,
        "alpha_eb": 0.06,
        "beta_max": 0.12,
        "gamma_expert": 0.90,
        "fisher_expert_blend": 0.25,
        "fisher_layer_blend": 0.18,
        "domain_elasticity_w": [3.20, 2.00, 1.70, 1.10, 0.60, 0.75, 0.80],
    },
    "5.40": {
        "name_tag": "5.40bpw",
        "target_bpw": 5.40,
        "shared_expert_bf16": True,
        "attn_format": "hybrid_fullattn_bf16",  # Full .self_attn. BF16 lossless + .linear_attn. INT8-g128
        "dense_spine_table": dict(DENSE_SPINE_SHARED96),
        "lm_head_mode": "krz1_ldlq_6p0",
        "allowed_routed_n16": (72, 80, 88, 96),
        "min_down_n16": 72,
        "min_down_minus_gate": 0.22,
        "zeroslm_f16_min_n16": 72,
        "n_i8_g128_moe_layers": 0,
        "band_target_delta_bpw": [
            (0.0, 0.05, -0.14),
            (0.075, 0.125, -0.18),
            (0.15, 0.325, -0.10),
            (0.35, 0.575, +0.06),
            (0.60, 0.875, +0.24),
            (0.90, 1.00, +0.06),
        ],
        "down_boost_mult": 2.85,
        "max_gate_floor_frac": 0.68,
        "max_total_floor_frac": 0.52,
        "alpha_eb": 0.06,
        "beta_max": 0.12,
        "gamma_expert": 0.92,
        "fisher_expert_blend": 0.25,
        "fisher_layer_blend": 0.18,
        "domain_elasticity_w": [3.00, 1.90, 1.60, 1.10, 0.65, 0.78, 0.82],
    },
    "6.25": {
        "name_tag": "6.25bpw",
        "target_bpw": 6.25,
        "shared_expert_bf16": True,
        "attn_format": "bf16",
        "dense_spine_table": dict(DENSE_SPINE_SHARED96),
        "lm_head_mode": "krz1_ldlq_6p0",
        "allowed_routed_n16": (80, 88, 96),
        "min_down_n16": 80,
        "min_down_minus_gate": 0.05,
        "zeroslm_f16_min_n16": 72,
        "n_i8_g128_moe_layers": 5,
        "band_target_delta_bpw": [
            (0.0, 0.05, -0.02),
            (0.075, 0.125, -0.08),
            (0.15, 0.325, -0.06),
            (0.35, 0.575, 0.00),
            (0.60, 0.875, +0.16),
            (0.90, 1.00, +0.22),
        ],
        "down_boost_mult": 1.60,
        "max_gate_floor_frac": 0.45,
        "max_total_floor_frac": 0.52,
        "alpha_eb": 0.14,
        "beta_max": 0.25,
        "gamma_expert": 0.80,
        "fisher_expert_blend": 0.35,
        "fisher_layer_blend": 0.25,
        "domain_elasticity_w": [1.50, 1.30, 1.15, 1.05, 0.90, 0.95, 0.95],
    },
}


@dataclass(frozen=True)
class ModelGeometry:
    """Parameterized MoE + hybrid-attention model geometry for elasticity-weighted MCKP planning."""

    num_layers: int
    num_experts: int
    hidden_size: int
    moe_inter: int
    vocab_size: int
    dense_projs: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    n_hc_modules: int = 0
    hc_bf16_bytes_per_module: int = 0
    hc_i8_g32_bytes_per_module: int = 0
    passthrough_other_text_bytes: int = 0
    passthrough_embed_bytes: int = 0
    lang_prefix: str = "model.language_model"


def verify_n16_even_legal(n16: int, *, context: str = "") -> int:
    iv = int(n16)
    if not (MIN_NO_SALT_N16 <= iv <= MAX_LEGAL_N16):
        raise ValueError(
            f"Fail-closed ({context}): n16={iv} outside legal no-salt range [{MIN_NO_SALT_N16}, {MAX_LEGAL_N16}]"
        )
    if (iv & 1) != 0:
        raise ValueError(f"Fail-closed ({context}): n16={iv} must be even (1/8 bpw grid)")
    return iv


def build_rd_table(
    min_n16: int = MIN_NO_SALT_N16,
    max_n16: int = MAX_LEGAL_N16,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Build empirical RD-calibrated SQNR (dB) and normalized distortion D(n16) tables."""
    sqnr_by_n16: Dict[int, float] = {}
    d_by_n16: Dict[int, float] = {}
    for n16 in range(min_n16, max_n16 + 1, 2):
        bpw = n16 / 16.0
        sqnr = RD_ANCHOR_SQNR_DB + RD_SLOPE_DB_PER_BPW * (bpw - RD_ANCHOR_BPW)
        if n16 >= 72:
            sqnr += RD_EXACT_FP16_BONUS_DB
        sqnr_by_n16[n16] = round(sqnr, 4)
        d_by_n16[n16] = float(10.0 ** (-sqnr / 10.0))
    return sqnr_by_n16, d_by_n16


RD_SQNR_DB, RD_D_BY_N16 = build_rd_table()


def krq1_linear_exact_bytes(n_out: int, k_in: int, n16: int, *, fp16_suh: bool = True) -> Tuple[int, int]:
    """Return exact (payload_bytes, metadata_bytes) for a KRQ1 linear projection."""
    n_pad = ((int(n_out) + 127) // 128) * 128
    k_pad = ((int(k_in) + 255) // 256) * 256
    n_tiles = (n_pad * k_pad) // TILE_LEN
    payload_bytes = n_tiles * int(n16) * 2
    suh_bytes = (k_pad * 2) if fp16_suh else (k_pad // 8)
    meta_bytes = 48 + suh_bytes + (n_pad * 2) + 4  # header + suh + svh + g_scale
    return payload_bytes, meta_bytes


def krz1_zipf_exact_bytes(
    vocab_size: int,
    hidden_size: int,
    tier_counts: Sequence[int],
    tier_n16s: Sequence[int],
) -> Tuple[int, int]:
    """Return exact (payload_bytes, metadata_bytes) for a canonical KRZ1 Zipf-MCKP table."""
    v = int(vocab_size)
    k_pad = ((int(hidden_size) + TILE_LEN - 1) // TILE_LEN) * TILE_LEN
    tiles_per_row = k_pad // TILE_LEN
    num_tiers = len(tier_n16s)
    payload_bytes = sum(int(cnt) * tiles_per_row * int(n16) * 2 for cnt, n16 in zip(tier_counts, tier_n16s))
    n_blocks = (v + ZIPF_BLOCK_ROWS - 1) // ZIPF_BLOCK_ROWS
    row_tier_bytes = ((v + 1) // 2) if num_tiers <= 16 else v
    meta_bytes = (
        48
        + num_tiers * 2
        + (num_tiers + 1) * 4
        + row_tier_bytes
        + n_blocks * num_tiers * 4
        + v * 2
        + (k_pad // 8)
    )
    return payload_bytes, meta_bytes


def _tier_counts_for_vocab(vocab_size: int, tier_fracs: Sequence[float]) -> List[int]:
    if not tier_fracs:
        return []
    counts: List[int] = []
    used = 0
    for i, frac in enumerate(tier_fracs):
        if i == len(tier_fracs) - 1:
            counts.append(int(vocab_size) - used)
        else:
            c = int(round(float(vocab_size) * float(frac)))
            counts.append(c)
            used += c
    return counts


def _match_dense_n16(stem: str, table: Mapping[str, int]) -> int:
    for suffix, n16 in table.items():
        if stem.endswith(suffix):
            return verify_n16_even_legal(int(n16), context=f"dense:{stem}")
    raise KeyError(f"Unmatched dense spine projection stem: {stem!r}")


def compute_fixed_spine_bytes(
    geometry: ModelGeometry,
    *,
    n_hc_bf16: int,
    shared_expert_bf16: bool,
    attn_format: str,
    dense_spine_table: Mapping[str, int],
    lm_head_mode: str,
    i8_g128_moe_layers: Sequence[int] = (),
) -> Tuple[Dict[str, int], Dict[str, int], List[str], List[str], List[str], float, Dict[str, Any]]:
    """Compute exact fail-closed byte accounting for HC, shared_expert, attention, and lm_head.

    Independently routes shared_expert vs full attention (.self_attn.) vs linear attention (.linear_attn.),
    including hybrid_fullattn_bf16 (full attention in BF16 lossless, linear attention in INT8-g128).
    """
    h = int(geometry.hidden_size)
    i_moe = int(geometry.moe_inter)
    v = int(geometry.vocab_size)
    n_layers = int(geometry.num_layers)
    n_experts = int(geometry.num_experts)

    i8_moe_set = sorted(set(int(x) for x in i8_g128_moe_layers))
    n_krq_layers = n_layers - len(i8_moe_set)

    if lm_head_mode not in LMHEAD_MODES:
        raise ValueError(f"Unsupported lm_head_mode={lm_head_mode!r}; valid: {sorted(LMHEAD_MODES)}")
    lm_spec = dict(LMHEAD_MODES[lm_head_mode])
    if lm_spec["format"] == "krz1":
        t_n16 = [verify_n16_even_legal(int(x), context=f"lm_head:{lm_head_mode}") for x in lm_spec["tier_n16"]]
        t_cnt = _tier_counts_for_vocab(v, lm_spec["tier_fracs"])
        lm_pay, lm_meta = krz1_zipf_exact_bytes(v, h, t_cnt, t_n16)
        lm_total = lm_pay + lm_meta
        lm_avg_bpw = sum(c * (n / 16.0) for c, n in zip(t_cnt, t_n16)) / float(max(1, v))
        lm_spec["tier_n16"] = t_n16
        lm_spec["tier_counts"] = t_cnt
        lm_spec["avg_bpw"] = round(lm_avg_bpw, 4)
    elif lm_spec["format"] == "bf16":
        lm_pay, lm_meta = v * h * 2, 0
        lm_total = lm_pay
        lm_spec["tier_counts"] = []
        lm_spec["avg_bpw"] = 16.0
    else:
        raise ValueError(f"Unknown lm_head format: {lm_spec['format']!r}")

    _, mg = krq1_linear_exact_bytes(i_moe, h, 64)
    _, mu = krq1_linear_exact_bytes(i_moe, h, 64)
    _, md = krq1_linear_exact_bytes(h, i_moe, 64)
    routed_krq_meta = n_krq_layers * n_experts * (mg + mu + md)

    i8_moe_bytes_per_layer = n_experts * (
        (2 * i_moe) * h + (2 * i_moe) * max(1, h // 128) * 4
        + h * i_moe + h * max(1, i_moe // 128) * 4
    )
    routed_i8_g128_bytes = len(i8_moe_set) * i8_moe_bytes_per_layer

    dense_n16_map: Dict[str, int] = {}
    bf16_shared_stems: List[str] = []
    i8_g128_attn_stems: List[str] = []
    bf16_attn_stems: List[str] = []
    dense_krq_payload = 0
    dense_krq_meta = 0
    dense_krq_params = 0
    attn_i8_bytes = 0
    attn_bf16_bytes = 0
    shared_bf16_bytes = 0

    for stem, (no, ki) in sorted(geometry.dense_projs.items()):
        no, ki = int(no), int(ki)
        if ".mlp.shared_expert." in stem:
            if shared_expert_bf16:
                bf16_shared_stems.append(stem)
                shared_bf16_bytes += no * ki * 2
            else:
                n16_v = _match_dense_n16(stem, dense_spine_table)
                dense_n16_map[stem] = n16_v
                pb, mb = krq1_linear_exact_bytes(no, ki, n16_v)
                dense_krq_payload += pb
                dense_krq_meta += mb
                dense_krq_params += no * ki
        else:
            if attn_format == "krq1_table":
                n16_v = _match_dense_n16(stem, dense_spine_table)
                dense_n16_map[stem] = n16_v
                pb, mb = krq1_linear_exact_bytes(no, ki, n16_v)
                dense_krq_payload += pb
                dense_krq_meta += mb
                dense_krq_params += no * ki
            elif attn_format == "krq1_96":
                n16_v = verify_n16_even_legal(96, context=f"dense_attn:{stem}")
                dense_n16_map[stem] = n16_v
                pb, mb = krq1_linear_exact_bytes(no, ki, n16_v)
                dense_krq_payload += pb
                dense_krq_meta += mb
                dense_krq_params += no * ki
            elif attn_format == "int8_g128":
                if ki % 128 != 0 or no % 16 != 0:
                    raise ValueError(f"INT8-g128 requires k_in%128==0 and n_out%16==0 for {stem}: {(no, ki)}")
                i8_g128_attn_stems.append(stem)
                attn_i8_bytes += no * ki + no * (ki // 128) * 4
            elif attn_format == "bf16":
                bf16_attn_stems.append(stem)
                attn_bf16_bytes += no * ki * 2
            elif attn_format == "hybrid_fullattn_bf16":
                if ".self_attn." in stem:
                    bf16_attn_stems.append(stem)
                    attn_bf16_bytes += no * ki * 2
                elif ".linear_attn." in stem:
                    if ki % 128 != 0 or no % 16 != 0:
                        raise ValueError(
                            f"hybrid_fullattn_bf16 INT8-g128 linear_attn requires k_in%128==0 for {stem}: {(no, ki)}"
                        )
                    i8_g128_attn_stems.append(stem)
                    attn_i8_bytes += no * ki + no * (ki // 128) * 4
                else:
                    raise ValueError(
                        f"hybrid_fullattn_bf16 requires dense attention stem to contain "
                        f"'.self_attn.' or '.linear_attn.', got {stem!r}"
                    )
            else:
                raise ValueError(f"Unsupported attn_format: {attn_format!r}")

    dense_krq_avg_bpw = (dense_krq_payload * 8.0 / float(dense_krq_params)) if dense_krq_params > 0 else 0.0
    dense_spine_total_bytes = dense_krq_payload + dense_krq_meta + attn_i8_bytes + attn_bf16_bytes + shared_bf16_bytes

    n_hc_total = int(geometry.n_hc_modules)
    n_hc_bf16_eff = max(0, min(int(n_hc_bf16), n_hc_total))
    n_hc_i8_eff = n_hc_total - n_hc_bf16_eff
    hc_bytes = (
        n_hc_bf16_eff * int(geometry.hc_bf16_bytes_per_module)
        + n_hc_i8_eff * int(geometry.hc_i8_g32_bytes_per_module)
    )

    fixed = {
        "lm_head_bytes": lm_total,
        "lm_head_payload_bytes": lm_pay,
        "lm_head_meta_bytes": lm_meta,
        "routed_krq_meta_bytes": routed_krq_meta,
        "routed_i8_g128_bytes": routed_i8_g128_bytes,
        "dense_krq_payload_bytes": dense_krq_payload,
        "dense_krq_meta_bytes": dense_krq_meta,
        "attn_i8_g128_bytes": attn_i8_bytes,
        "attn_bf16_bytes": attn_bf16_bytes,
        "shared_expert_bf16_bytes": shared_bf16_bytes,
        "dense_spine_total_bytes": dense_spine_total_bytes,
        "hc_bf16_modules_count": n_hc_bf16_eff,
        "hc_i8_g32_modules_count": n_hc_i8_eff,
        "hc_bytes": hc_bytes,
        "other_text_bytes": int(geometry.passthrough_other_text_bytes),
        "embed_bf16_bytes": int(geometry.passthrough_embed_bytes),
        "fixed_no_embed_ex_routed_krq_payload_bytes": (
            lm_total
            + routed_krq_meta
            + routed_i8_g128_bytes
            + dense_spine_total_bytes
            + hc_bytes
            + int(geometry.passthrough_other_text_bytes)
        ),
    }
    return (
        fixed,
        dense_n16_map,
        bf16_shared_stems,
        i8_g128_attn_stems,
        bf16_attn_stems,
        dense_krq_avg_bpw,
        lm_spec,
    )


def _build_smooth_layer_curve(
    num_layers: int,
    band_frac_deltas: Sequence[Tuple[float, float, float]],
) -> np.ndarray:
    if num_layers <= 1:
        return np.zeros((max(1, num_layers),), dtype=np.float64)
    anchors_x = [0.5 * (f0 + f1) * float(num_layers - 1) for f0, f1, _ in band_frac_deltas]
    anchors_y = [float(dy) for _, _, dy in band_frac_deltas]
    xs = np.arange(num_layers, dtype=np.float64)
    curve = np.interp(xs, anchors_x, anchors_y)
    for lidx in range(num_layers):
        if (lidx % 4) == 3:
            curve[lidx] += 0.015
    curve[-1] += 0.035
    curve -= curve.mean()
    return curve


def solve_elasticity_mckp_v52(
    geometry: ModelGeometry,
    routing_mass: np.ndarray,
    *,
    tier: str = "3.50",
    target_no_embed_bytes: Optional[int] = None,
    hard_no_embed_ceiling_bytes: Optional[int] = None,
    domain_names: Optional[Sequence[str]] = None,
    fisher_routed: Optional[np.ndarray] = None,
    fisher_tokens: Optional[np.ndarray] = None,
    n_hc_bf16: Optional[int] = None,
    config_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Solve elasticity-weighted multi-domain RD-calibrated MCKP bit allocation for MoE + hybrid spine.

    Parameters
    ----------
    geometry : ModelGeometry
        Model dimensions, dense projection map, and optional HC module counts.
    routing_mass : np.ndarray
        Routing frequency tensor of shape [L, D, E] across L layers, D domains, E experts.
    tier : str
        Preset tier in {"2.50", "3.50", "4.50", "5.40", "6.25"}.
    target_no_embed_bytes : int, optional
        Target total non-embedding byte budget. When omitted, derived cleanly from tier target_bpw.
    hard_no_embed_ceiling_bytes : int, optional
        Hard fail-closed ceiling in bytes (defaults to target_no_embed_bytes).
    """
    if tier not in V52_TIER_PRESETS:
        raise ValueError(f"Unsupported tier={tier!r}; valid: {sorted(V52_TIER_PRESETS)}")
    cfg = dict(V52_TIER_PRESETS[tier])
    if config_overrides:
        for k, v in config_overrides.items():
            if v is not None:
                cfg[k] = v

    n_layers = int(geometry.num_layers)
    n_experts = int(geometry.num_experts)
    h = int(geometry.hidden_size)
    i_moe = int(geometry.moe_inter)

    m_raw = np.asarray(routing_mass, dtype=np.float64)
    if m_raw.ndim != 3 or m_raw.shape[0] != n_layers or m_raw.shape[2] != n_experts:
        raise ValueError(
            f"routing_mass shape {m_raw.shape} incompatible with (L={n_layers}, D, E={n_experts})"
        )
    n_dom = int(m_raw.shape[1])
    dom_names = list(domain_names) if domain_names is not None else [
        DOMAINS_7[i] if i < len(DOMAINS_7) else f"domain_{i}" for i in range(n_dom)
    ]
    if len(dom_names) != n_dom:
        raise ValueError(f"domain_names len {len(dom_names)} != D={n_dom}")

    allowed_n16 = tuple(
        sorted(verify_n16_even_legal(int(x), context=f"tier_{tier}_routed") for x in cfg["allowed_routed_n16"])
    )
    min_down_n16 = verify_n16_even_legal(int(cfg.get("min_down_n16", allowed_n16[0])), context=f"tier_{tier}_min_down")
    if min_down_n16 not in allowed_n16:
        raise ValueError(f"min_down_n16={min_down_n16} not in allowed_routed_n16={allowed_n16}")
    min_down_idx = allowed_n16.index(min_down_n16)
    min_d_minus_g = float(cfg.get("min_down_minus_gate", 0.0))

    f16_min_n16 = int(cfg["zeroslm_f16_min_n16"])
    n_hc_bf16_eff = int(geometry.n_hc_modules if n_hc_bf16 is None else n_hc_bf16)
    shared_expert_bf16 = bool(cfg["shared_expert_bf16"])
    attn_format = str(cfg["attn_format"])
    lm_head_mode = str(cfg["lm_head_mode"])
    down_boost_mult = float(cfg["down_boost_mult"])
    alpha_eb = float(cfg["alpha_eb"])
    beta_max = float(cfg["beta_max"])
    gamma_expert = float(cfg.get("gamma_expert", 0.90))
    fisher_expert_blend = float(cfg["fisher_expert_blend"])
    fisher_layer_blend = float(cfg["fisher_layer_blend"])
    n_i8_moe_req = min(int(cfg.get("n_i8_g128_moe_layers", 0)), max(0, n_layers - 1))

    m_norm = np.maximum(m_raw, 0.0)
    m_norm = m_norm / np.maximum(m_norm.sum(axis=2, keepdims=True), 1e-30)
    m_env = np.max(m_norm, axis=1)
    m_env /= np.maximum(m_env.sum(axis=1, keepdims=True), 1e-30)

    g_exp = np.ones((n_layers, n_experts, 3), dtype=np.float64)
    layer_fish = np.ones((n_layers, 3), dtype=np.float64)
    if fisher_routed is not None and fisher_tokens is not None:
        rfish = np.maximum(np.asarray(fisher_routed, dtype=np.float64), 0.0)
        rtok = np.maximum(np.asarray(fisher_tokens, dtype=np.float64), 0.0)
        kappa_eb = 48.0
        for lidx in range(n_layers):
            n_le = rtok[lidx] if rtok.ndim == 2 else np.sum(rtok[:, lidx, :], axis=0)
            n_sum = max(float(n_le.sum()), 1e-12)
            for pi_idx in range(3):
                f_sum = rfish[lidx, :, pi_idx] if rfish.ndim == 3 else np.sum(rfish[:, lidx, :, pi_idx], axis=0)
                raw_pt = f_sum / np.maximum(n_le, 1.0)
                active = n_le > 0
                med_g = float(np.median(raw_pt[active])) if np.any(active) else 1e-12
                g_layer_raw = float(f_sum.sum()) / n_sum
                cap_g = 3.0 * max(g_layer_raw, med_g, 1e-12)
                g_raw = np.minimum(raw_pt, cap_g)
                g_layer = float(np.sum(g_raw * n_le)) / n_sum
                w_eb = n_le / (n_le + kappa_eb)
                g_hat = w_eb * g_raw + (1.0 - w_eb) * g_layer
                g_exp[lidx, :, pi_idx] = g_hat / max(float(g_hat.mean()), 1e-12)
                layer_fish[lidx, pi_idx] = max(g_layer * n_sum, 1e-12)

    g_exp_gu = np.power(0.5 * (g_exp[:, :, 0] + g_exp[:, :, 1]), fisher_expert_blend)
    g_exp_dn = np.power(g_exp[:, :, 2], fisher_expert_blend)
    g_exp_gu /= np.maximum(g_exp_gu.mean(axis=1, keepdims=True), 1e-12)
    g_exp_dn /= np.maximum(g_exp_dn.mean(axis=1, keepdims=True), 1e-12)

    delta_bpw_curve = _build_smooth_layer_curve(n_layers, cfg["band_target_delta_bpw"])
    prior_s = 10.0 ** (RD_SLOPE_LOG10 * delta_bpw_curve)
    prior_s /= max(float(prior_s.mean()), 1e-12)

    fish_layer_gu = (0.5 * (layer_fish[:, 0] + layer_fish[:, 1]))
    fish_layer_dn = layer_fish[:, 2]
    fish_layer_gu = (fish_layer_gu / max(float(fish_layer_gu.mean()), 1e-12)) ** 0.40
    fish_layer_dn = (fish_layer_dn / max(float(fish_layer_dn.mean()), 1e-12)) ** 0.40

    l_gu = (prior_s ** (1.0 - fisher_layer_blend)) * (fish_layer_gu ** fisher_layer_blend)
    l_dn = (prior_s ** (1.0 - fisher_layer_blend)) * (fish_layer_dn ** fisher_layer_blend)
    l_gu /= max(float(l_gu.mean()), 1e-12)
    l_dn = (l_dn / max(float(l_dn.mean()), 1e-12)) * down_boost_mult

    layer_total_sens = 2.0 * l_gu + l_dn
    cand_i8_layers = [int(x) for x in np.argsort(-layer_total_sens).tolist()]

    h_pad = ((h + 255) // 256) * 256
    i_pad = ((i_moe + 127) // 128) * 128
    routed_tiles = (h_pad * i_pad) // TILE_LEN
    bytes_1proj = np.array([routed_tiles * n16 * 2 for n16 in allowed_n16], dtype=np.float64)
    bytes_2proj = 2.0 * bytes_1proj
    d_arr = np.array([RD_D_BY_N16[n16] for n16 in allowed_n16], dtype=np.float64)
    n16_arr = np.array(allowed_n16, dtype=np.int32)

    i8_moe_layers = sorted(cand_i8_layers[:n_i8_moe_req]) if n_i8_moe_req > 0 else []
    i8_moe_set = set(i8_moe_layers)
    krq_layers = [l for l in range(n_layers) if l not in i8_moe_set]

    (
        fixed,
        dense_n16_map,
        bf16_shared_stems,
        i8_g128_attn_stems,
        bf16_attn_stems,
        dense_krq_avg_bpw,
        lm_spec,
    ) = compute_fixed_spine_bytes(
        geometry,
        n_hc_bf16=n_hc_bf16_eff,
        shared_expert_bf16=shared_expert_bf16,
        attn_format=attn_format,
        dense_spine_table=cfg["dense_spine_table"],
        lm_head_mode=lm_head_mode,
        i8_g128_moe_layers=i8_moe_layers,
    )

    min_poss = int(len(krq_layers) * n_experts * (bytes_2proj[0] + bytes_1proj[min_down_idx]))
    max_poss = int(len(krq_layers) * n_experts * (bytes_2proj[-1] + bytes_1proj[-1]))

    if target_no_embed_bytes is None:
        routed_target_bpw = float(cfg["target_bpw"])
        raw_routed_bytes = int(round(len(krq_layers) * n_experts * 3 * routed_tiles * (routed_target_bpw * 16.0) * 2.0))
        routed_payload_budget = max(min_poss, min(max_poss, raw_routed_bytes))
        eff_target_no_embed = int(fixed["fixed_no_embed_ex_routed_krq_payload_bytes"]) + routed_payload_budget
    else:
        eff_target_no_embed = int(target_no_embed_bytes)
        routed_payload_budget = eff_target_no_embed - int(fixed["fixed_no_embed_ex_routed_krq_payload_bytes"])

    eff_ceiling = int(hard_no_embed_ceiling_bytes) if hard_no_embed_ceiling_bytes is not None else eff_target_no_embed
    if eff_target_no_embed > eff_ceiling:
        eff_target_no_embed = eff_ceiling
        routed_payload_budget = eff_target_no_embed - int(fixed["fixed_no_embed_ex_routed_krq_payload_bytes"])

    if routed_payload_budget < min_poss:
        raise ValueError(
            f"Tier {tier}: routed payload budget {routed_payload_budget:,} B < min possible {min_poss:,} B"
        )

    n_krq_l = len(krq_layers)
    raw_elast = list(cfg.get("domain_elasticity_w", [1.0] * n_dom))
    if len(raw_elast) < n_dom:
        raw_elast = raw_elast + [1.0] * (n_dom - len(raw_elast))
    elast_w = np.asarray(raw_elast[:n_dom], dtype=np.float64)
    pi = elast_w / max(float(elast_w.sum()), 1e-30)

    m_norm_krq = m_norm[krq_layers]
    m_env_krq = m_env[krq_layers]
    l_gu_krq = l_gu[krq_layers]
    l_dn_krq = l_dn[krq_layers]
    g_gu_krq = g_exp_gu[krq_layers]
    g_dn_krq = g_exp_dn[krq_layers]

    best_obj = float("inf")
    best_state = None
    eta = 1.15
    for _ in range(18):
        m_mix = np.einsum("d,lde->le", pi, m_norm_krq)
        w_e_raw = (1.0 - alpha_eb) * ((1.0 - beta_max) * m_mix + beta_max * m_env_krq) + (alpha_eb / float(n_experts))
        w_e = np.power(np.maximum(w_e_raw, 1e-30), gamma_expert)
        w_e /= np.maximum(w_e.sum(axis=1, keepdims=True), 1e-30)

        w_gu = w_e * g_gu_krq
        w_dn = w_e * g_dn_krq
        w_gu /= np.maximum(w_gu.sum(axis=1, keepdims=True), 1e-30)
        w_dn /= np.maximum(w_dn.sum(axis=1, keepdims=True), 1e-30)

        s_gu_flat = (l_gu_krq[:, None] * w_gu).reshape(-1)
        s_dn_flat = (l_dn_krq[:, None] * w_dn).reshape(-1)

        if routed_payload_budget >= max_poss:
            idx_gu = np.full(s_gu_flat.shape[0], len(allowed_n16) - 1, dtype=np.int64)
            idx_dn = np.full(s_dn_flat.shape[0], len(allowed_n16) - 1, dtype=np.int64)
            tot_pay = max_poss
            hi = 0.0
        else:
            def _eval_mu(mu: float) -> Tuple[int, np.ndarray, np.ndarray]:
                ig = np.argmin(2.0 * s_gu_flat[:, None] * d_arr[None, :] + mu * bytes_2proj[None, :], axis=1)
                idn_sub = np.argmin(
                    s_dn_flat[:, None] * d_arr[None, min_down_idx:] + mu * bytes_1proj[None, min_down_idx:],
                    axis=1,
                )
                idn = idn_sub + min_down_idx
                tb = int(np.sum(bytes_2proj[ig]) + np.sum(bytes_1proj[idn]))
                return tb, ig, idn

            lo, hi = 0.0, 1e-14
            while _eval_mu(hi)[0] > routed_payload_budget and hi < 1e20:
                hi *= 2.0
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if _eval_mu(mid)[0] > routed_payload_budget:
                    lo = mid
                else:
                    hi = mid
            tot_pay, idx_gu, idx_dn = _eval_mu(hi)

        d_g = d_arr[idx_gu].reshape(n_krq_l, n_experts)
        d_d = d_arr[idx_dn].reshape(n_krq_l, n_experts)
        l_d_raw = np.array(
            [float(np.mean(np.sum(m_norm_krq[:, d, :] * (0.55 * d_g + 0.45 * d_d), axis=1))) for d in range(n_dom)]
        )
        l_d = elast_w * l_d_raw
        obj = float(l_d.max())
        if obj < best_obj:
            best_obj = obj
            best_state = (tot_pay, idx_gu.copy(), idx_dn.copy(), s_gu_flat.copy(), s_dn_flat.copy(), pi.copy(), l_d.copy(), hi)
        pi = pi * np.exp(eta * (l_d / max(float(l_d.mean()), 1e-30) - 1.0))
        pi /= pi.sum()

    assert best_state is not None
    tot_pay, cur_gu, cur_dn, s_gu_flat, s_dn_flat, pi_final, ld_final, best_mu = best_state

    # Greedy slack polish by marginal distortion drop per byte
    slack = routed_payload_budget - tot_pay
    if len(allowed_n16) > 1:
        step_1b = int(min(bytes_1proj[k + 1] - bytes_1proj[k] for k in range(len(allowed_n16) - 1)))
        while slack >= step_1b:
            best_ratio = -1.0
            best_choice = None
            m_dn = cur_dn < (len(allowed_n16) - 1)
            if np.any(m_dn):
                ids = np.nonzero(m_dn)[0]
                nk = cur_dn[ids] + 1
                db = bytes_1proj[nk] - bytes_1proj[cur_dn[ids]]
                feas = db <= slack
                if np.any(feas):
                    ids, nk, db = ids[feas], nk[feas], db[feas]
                    gain = s_dn_flat[ids] * (d_arr[cur_dn[ids]] - d_arr[nk])
                    bi = int(np.argmax(gain / db))
                    r = float(gain[bi] / db[bi])
                    if r > best_ratio:
                        best_ratio = r
                        best_choice = ("dn", int(ids[bi]), int(nk[bi]), int(db[bi]))
            m_gu = cur_gu < (len(allowed_n16) - 1)
            if np.any(m_gu) and slack >= 2 * step_1b:
                ids = np.nonzero(m_gu)[0]
                nk = cur_gu[ids] + 1
                db = bytes_2proj[nk] - bytes_2proj[cur_gu[ids]]
                feas = db <= slack
                if np.any(feas):
                    ids, nk, db = ids[feas], nk[feas], db[feas]
                    gain = 2.0 * s_gu_flat[ids] * (d_arr[cur_gu[ids]] - d_arr[nk])
                    bi = int(np.argmax(gain / db))
                    r = float(gain[bi] / db[bi])
                    if r > best_ratio:
                        best_ratio = r
                        best_choice = ("gu", int(ids[bi]), int(nk[bi]), int(db[bi]))
            if best_choice is None:
                break
            kind, idx_b, nk_b, db_b = best_choice
            if kind == "dn":
                cur_dn[idx_b] = nk_b
            else:
                cur_gu[idx_b] = nk_b
            slack -= db_b
            tot_pay += db_b

    gu_krq_2d = n16_arr[cur_gu].reshape(n_krq_l, n_experts)
    dn_krq_2d = n16_arr[cur_dn].reshape(n_krq_l, n_experts)
    if int(dn_krq_2d.min()) < min_down_n16:
        raise AssertionError(
            f"Fail-closed tier {tier}: down_proj min n16={int(dn_krq_2d.min())} < min_down_n16={min_down_n16}"
        )

    krq_pos = {l: i for i, l in enumerate(krq_layers)}
    routed_n16_map: Dict[str, int] = {}
    bucket_counts_all: Counter = Counter()
    bucket_counts_by_proj: Dict[str, Counter] = {p: Counter() for p in PROJ_NAMES}
    routed_krq_payload_bytes = 0
    eff_bpw_3d = np.zeros((n_layers, n_experts, 3), dtype=np.float64)
    layers_slab: List[Dict[str, Any]] = []
    tot_slab_b = 0

    for lidx in range(n_layers):
        if lidx in i8_moe_set:
            eff_bpw_3d[lidx, :, :] = 8.25
            continue
        ki = krq_pos[lidx]
        g_row = gu_krq_2d[ki]
        d_row = dn_krq_2d[ki]
        eff_bpw_3d[lidx, :, 0] = g_row / 16.0
        eff_bpw_3d[lidx, :, 1] = g_row / 16.0
        eff_bpw_3d[lidx, :, 2] = d_row / 16.0
        cursor = 0
        max_stride = 0
        for e in range(n_experts):
            ng, nd = int(g_row[e]), int(d_row[e])
            for pj, n16_v in (("gate_proj", ng), ("up_proj", ng), ("down_proj", nd)):
                stem = f"{geometry.lang_prefix}.layers.{lidx}.mlp.experts.{e}.{pj}"
                routed_n16_map[stem] = n16_v
                bucket_counts_all[n16_v] += 1
                bucket_counts_by_proj[pj][n16_v] += 1
                routed_krq_payload_bytes += routed_tiles * n16_v * 2
            raw_b = routed_tiles * 2 * (ng + ng + nd)
            stride = ((raw_b + NVME_PAGE_BYTES - 1) // NVME_PAGE_BYTES) * NVME_PAGE_BYTES
            cursor += stride
            max_stride = max(max_stride, stride)
        tot_slab_b += cursor
        layers_slab.append({
            "layer": lidx,
            "total_slab_bytes": cursor,
            "max_expert_stride_bytes": max_stride,
            "gate_n16": [int(x) for x in g_row.tolist()],
            "up_n16": [int(x) for x in g_row.tolist()],
            "down_n16": [int(x) for x in d_row.tolist()],
        })

    no_embed_bytes = int(fixed["fixed_no_embed_ex_routed_krq_payload_bytes"]) + routed_krq_payload_bytes
    if no_embed_bytes > eff_ceiling:
        raise AssertionError(
            f"Fail-closed tier {tier}: NoEmb {no_embed_bytes:,} B > hard ceiling {eff_ceiling:,} B"
        )

    d_minus_g = float(eff_bpw_3d[:, :, 2].mean() - eff_bpw_3d[:, :, 0].mean())
    if min_d_minus_g > 0.0 and routed_payload_budget < max_poss and d_minus_g < min_d_minus_g - 1e-6:
        raise AssertionError(
            f"Fail-closed tier {tier}: down_proj boost violated (d - g = {d_minus_g:+.5f} < {min_d_minus_g:+.5f})"
        )

    return {
        "schema": "kroq.v52.elasticity_mckp_plan.v1",
        "tier": tier,
        "tier_tag": f"v5.2-{cfg['name_tag']}",
        "target_bpw": float(cfg["target_bpw"]),
        "rd_calibration": {
            "rd_slope_db_per_bpw": RD_SLOPE_DB_PER_BPW,
            "rd_anchor_bpw": RD_ANCHOR_BPW,
            "rd_anchor_sqnr_db": RD_ANCHOR_SQNR_DB,
            "exact_fp16_bonus_db_ge_n16_72": RD_EXACT_FP16_BONUS_DB,
            "sqnr_db_by_n16": {str(n): RD_SQNR_DB[n] for n in allowed_n16},
        },
        "lm_head_mode": lm_head_mode,
        "lm_head_spec": lm_spec,
        "attn_format": attn_format,
        "shared_expert_format": "BF16_LOSSLESS" if shared_expert_bf16 else "KRQ1_EXACT_FP16",
        "bf16_shared_expert_stems": bf16_shared_stems,
        "i8_g128_attn_stems": i8_g128_attn_stems,
        "bf16_attn_stems": bf16_attn_stems,
        "i8_g128_moe_layers": i8_moe_layers,
        "krq1_moe_layers": krq_layers,
        "allowed_routed_n16": list(allowed_n16),
        "min_down_n16": int(min_down_n16),
        "zeroslm_f16_min_n16": f16_min_n16,
        "hyperparams": {
            "domain_elasticity_w": {dom_names[i]: float(elast_w[i]) for i in range(n_dom)},
            "pi_final": {dom_names[i]: round(float(pi_final[i]), 4) for i in range(n_dom)},
            "domain_D_final": {dom_names[i]: round(float(ld_final[i]), 6) for i in range(n_dom)},
            "down_boost_mult": down_boost_mult,
            "lagrange_mu": float(best_mu),
        },
        "summary": {
            "routed_avg_bpw": round(float(eff_bpw_3d.mean()), 5),
            "routed_gate_avg_bpw": round(float(eff_bpw_3d[:, :, 0].mean()), 5),
            "routed_down_avg_bpw": round(float(eff_bpw_3d[:, :, 2].mean()), 5),
            "routed_down_minus_gate_bpw": round(d_minus_g, 5),
            "routed_down_at_2p0_count": int(bucket_counts_by_proj["down_proj"].get(32, 0)),
            "dense_krq_avg_bpw": round(dense_krq_avg_bpw, 4),
            "dense_krq_count": len(dense_n16_map),
            "i8_g128_attn_count": len(i8_g128_attn_stems),
            "bf16_attn_count": len(bf16_attn_stems),
            "bf16_shared_count": len(bf16_shared_stems),
            "hc_bf16_count": int(fixed["hc_bf16_modules_count"]),
            "hc_i8_g32_count": int(fixed["hc_i8_g32_modules_count"]),
        },
        "routed_global_bucket_counts": {str(k): int(v) for k, v in sorted(bucket_counts_all.items())},
        "routed_bucket_counts_by_proj": {
            p: {str(k): int(v) for k, v in sorted(c.items())} for p, c in bucket_counts_by_proj.items()
        },
        "byte_breakdown": {
            **fixed,
            "routed_krq_payload_bytes": routed_krq_payload_bytes,
            "text_weights_no_embed_bytes": no_embed_bytes,
            "hard_no_embed_ceiling_bytes": eff_ceiling,
        },
        "dense_n16_map": dense_n16_map,
        "routed_n16_map": routed_n16_map,
        "moe_slab_manifest": {
            "odirect_align": NVME_PAGE_BYTES,
            "total_expert_payload_bytes": tot_slab_b,
            "i8_g128_moe_layers": i8_moe_layers,
            "layers": layers_slab,
        },
    }
