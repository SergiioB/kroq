# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for KroQ v5.1/v5.2 math upgrades and KroQ Turbo v2 native/OpenCL/LPT modules."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from kroq import (
    DEFAULT_FKL_EOS_LIMIT,
    DEFAULT_HDOWN_EB_PRIOR,
    DEFAULT_SIGMA_REG,
    LPTLayerQueue,
    ModelGeometry,
    UpperTriHessianAccumulator,
    V52_64K_DOMAIN_SEQ_COUNTS,
    apply_alpha_opt_to_svh,
    apply_eb_dy_shrinkage,
    apply_oas_shrinkage_and_cond_guard,
    batch_cholesky_ldl16,
    batch_cholesky_ldl16_numpy,
    batch_prep_hdown_eb_oas,
    batch_prep_hdown_eb_oas_numpy,
    build_lut_3600_i8,
    build_multidomain_calib_pack,
    build_multi_gpu_lpt_commands,
    build_rd_table,
    build_zipf_mckp_row_n16s,
    check_fkl_wt2_guard,
    compute_hessian_cond_diag,
    compute_layer_lpt_weights,
    compute_low_bpw_alpha_opt,
    compute_qep_w_eff_from_acts,
    compute_qep_w_eff_from_cov,
    find_native_artifact,
    fwht16_inv_mul_suh,
    fwht16_mul_suh,
    fwht16_rows,
    fwht_blocks_f32,
    ocl_v4_build_lut_3600_cpu,
    ocl_v4_pack_unpack_roundtrip_cpu,
    pack_upper_tri_fp16,
    plan_expert_batches,
    project_grad_h_eos_invariant,
    quantize_linear_matrix,
    quantize_zipf_lmhead_ldlq,
    run_batched_one_sided_ldlq,
    run_stage5_turbo_verify,
    scaled_ldl_in_hetero_batched,
    separated_rms_dual_scale_step,
    simulate_lpt_balance,
    solve_elasticity_mckp_v52,
    solve_minimax_b1plus_batch,
    solve_minimax_b1plus_batch_numpy,
    split_moe_expert_jobs,
    unpack_batch_n16,
    unpack_upper_tri_fp16,
    validate_source_split_metadata,
    verify_checkpoint_0ulp,
    verify_zero_ngram_overlap,
)
from kroq.codec import SCALE_3600_F32
from kroq.format import save_safetensors_mixed
from kroq.inspect_cli import inspect_path
from kroq.quant import quantize_tiles_trellis

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_geometry(num_layers: int = 8, num_experts: int = 16) -> ModelGeometry:
    dense_projs = {}
    for lidx in range(num_layers):
        p = f"model.language_model.layers.{lidx}"
        dense_projs[f"{p}.mlp.shared_expert.gate_proj"] = (512, 1024)
        dense_projs[f"{p}.mlp.shared_expert.up_proj"] = (512, 1024)
        dense_projs[f"{p}.mlp.shared_expert.down_proj"] = (1024, 512)
        if (lidx % 4) == 3:
            dense_projs[f"{p}.self_attn.q_proj"] = (1024, 1024)
            dense_projs[f"{p}.self_attn.k_proj"] = (256, 1024)
            dense_projs[f"{p}.self_attn.v_proj"] = (256, 1024)
            dense_projs[f"{p}.self_attn.o_proj"] = (1024, 1024)
        else:
            dense_projs[f"{p}.linear_attn.in_proj_qkv"] = (1536, 1024)
            dense_projs[f"{p}.linear_attn.in_proj_z"] = (1024, 1024)
            dense_projs[f"{p}.linear_attn.out_proj"] = (1024, 1024)
    return ModelGeometry(
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=1024,
        moe_inter=512,
        vocab_size=4096,
        dense_projs=dense_projs,
        n_hc_modules=num_layers,
        hc_bf16_bytes_per_module=65536,
        hc_i8_g32_bytes_per_module=36864,
        passthrough_other_text_bytes=131072,
        passthrough_embed_bytes=4096 * 1024 * 2,
    )


def _make_routing_mass(num_layers: int = 8, num_domains: int = 7, num_experts: int = 16) -> np.ndarray:
    rng = np.random.default_rng(12345)
    raw = rng.gamma(shape=1.5, scale=1.0, size=(num_layers, num_domains, num_experts))
    # Give domain 0 (wiki) a distinct skewed hot-expert subset so elasticity weights visibly steer rates.
    raw[:, 0, :4] *= 5.0
    raw[:, 4, 12:] *= 4.0
    return raw / raw.sum(axis=2, keepdims=True)


# =========================================================================
# 1. Elasticity-weighted multi-domain RD-calibrated MCKP planner
# =========================================================================
def test_elasticity_mckp_v52_tiers_floors_and_hybrid_spine() -> None:
    geom = _make_synthetic_geometry(num_layers=8, num_experts=16)
    mass = _make_routing_mass(num_layers=8, num_domains=7, num_experts=16)

    sqnr_tbl, d_tbl = build_rd_table()
    assert sqnr_tbl[48] == pytest.approx(17.23, abs=1e-4)
    assert sqnr_tbl[64] - sqnr_tbl[48] == pytest.approx(5.86, abs=1e-4)
    assert sqnr_tbl[72] > sqnr_tbl[64] + 2.93
    assert d_tbl[96] < d_tbl[32]

    # Tier 2.50: hard down_proj >= 2.50b floor (zero down_proj at 2.0b / n16=32) + BF16 HC/shared spine
    plan_25 = solve_elasticity_mckp_v52(geom, mass, tier="2.50")
    assert plan_25["summary"]["routed_down_at_2p0_count"] == 0
    assert plan_25["summary"]["routed_down_minus_gate_bpw"] >= 0.42 - 1e-6
    assert plan_25["summary"]["bf16_shared_count"] == 8 * 3
    assert plan_25["summary"]["hc_bf16_count"] == 8
    assert plan_25["summary"]["hc_i8_g32_count"] == 0
    assert all(
        plan_25["routed_n16_map"][k] >= 40
        for k in plan_25["routed_n16_map"]
        if k.endswith(".down_proj")
    )

    # Tier 3.50: INT8-g128 attention + BF16 shared_expert + KRZ1 Zipf-MCKP lm_head
    plan_35 = solve_elasticity_mckp_v52(geom, mass, tier="3.50")
    assert plan_35["attn_format"] == "int8_g128"
    assert plan_35["summary"]["i8_g128_attn_count"] == 2 * 4 + 6 * 3
    assert plan_35["summary"]["bf16_attn_count"] == 0
    assert plan_35["summary"]["routed_down_minus_gate_bpw"] >= 0.32 - 1e-6
    assert plan_35["lm_head_mode"] == "krz1_ldlq_zipf_5p0"

    # Tier 5.40: hybrid_fullattn_bf16 (.self_attn. BF16 lossless, .linear_attn. INT8-g128)
    plan_54 = solve_elasticity_mckp_v52(geom, mass, tier="5.40")
    assert plan_54["attn_format"] == "hybrid_fullattn_bf16"
    assert len(plan_54["bf16_attn_stems"]) == 2 * 4
    assert len(plan_54["i8_g128_attn_stems"]) == 6 * 3
    assert all(".self_attn." in s for s in plan_54["bf16_attn_stems"])
    assert all(".linear_attn." in s for s in plan_54["i8_g128_attn_stems"])
    assert plan_54["moe_slab_manifest"]["odirect_align"] == 4096
    for lrec in plan_54["moe_slab_manifest"]["layers"]:
        assert (lrec["total_slab_bytes"] % 4096) == 0

    # Domain elasticity weights must actually shift bit mass toward high-elasticity domain experts
    plan_wiki_heavy = solve_elasticity_mckp_v52(
        geom, mass, tier="3.50", config_overrides={"domain_elasticity_w": [8.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]}
    )
    plan_math_heavy = solve_elasticity_mckp_v52(
        geom, mass, tier="3.50", config_overrides={"domain_elasticity_w": [0.5, 0.5, 0.5, 0.5, 8.0, 0.5, 0.5]}
    )
    wiki_e03 = np.mean([
        plan_wiki_heavy["routed_n16_map"][f"model.language_model.layers.{l}.mlp.experts.{e}.gate_proj"]
        for l in range(8) for e in range(4)
    ])
    math_e03 = np.mean([
        plan_math_heavy["routed_n16_map"][f"model.language_model.layers.{l}.mlp.experts.{e}.gate_proj"]
        for l in range(8) for e in range(4)
    ])
    assert wiki_e03 > math_e03

    # Fail-closed hard ceiling rejection when budget cannot cover minimum routed floor
    with pytest.raises(ValueError, match="min possible"):
        solve_elasticity_mckp_v52(geom, mass, tier="3.50", target_no_embed_bytes=1024)

    # hybrid_fullattn_bf16 must fail closed on unrecognized dense stems outside .self_attn./.linear_attn.
    bad_dense = dict(geom.dense_projs)
    bad_dense["model.language_model.layers.0.weird_proj"] = (1024, 1024)
    bad_geom = ModelGeometry(
        num_layers=geom.num_layers,
        num_experts=geom.num_experts,
        hidden_size=geom.hidden_size,
        moe_inter=geom.moe_inter,
        vocab_size=geom.vocab_size,
        dense_projs=bad_dense,
        n_hc_modules=geom.n_hc_modules,
        hc_bf16_bytes_per_module=geom.hc_bf16_bytes_per_module,
        hc_i8_g32_bytes_per_module=geom.hc_i8_g32_bytes_per_module,
        passthrough_other_text_bytes=geom.passthrough_other_text_bytes,
        passthrough_embed_bytes=geom.passthrough_embed_bytes,
    )
    with pytest.raises(ValueError, match="hybrid_fullattn_bf16 requires dense attention stem"):
        solve_elasticity_mckp_v52(bad_geom, mass, tier="5.40")


# =========================================================================
# 2. Leak-free multi-domain 64K calibration collector & 8-gram overlap guard
# =========================================================================
def test_multidomain_calib_pack_zero_ngram_guard_and_oas() -> None:
    assert sum(V52_64K_DOMAIN_SEQ_COUNTS.values()) == 128
    assert sum(V52_64K_DOMAIN_SEQ_COUNTS.values()) * 512 == 65536

    def _tok(s: str) -> list[int]:
        return [int(x) for x in s.split()]

    # Disjoint token ranges for train vs eval so 0/0 8-gram overlap is guaranteed
    eval_pack = np.arange(90000, 90000 + 2 * 32, dtype=np.int32).reshape(2, 32)
    domain_docs = {}
    base = 100
    for dom in ("wiki", "multilingual", "code", "math", "json", "chat"):
        docs = []
        # Inject one poisoned document containing an eval 8-gram to prove automated rejection
        poison = " ".join(str(x) for x in eval_pack[0, :16].tolist())
        docs.append(poison)
        for d in range(8):
            toks = [base + d * 40 + j for j in range(40)]
            docs.append(" ".join(str(x) for x in toks))
        base += 2000
        domain_docs[dom] = docs

    counts = {"wiki": 3, "multilingual": 2, "code": 2, "math": 1, "json": 1, "chat": 1}
    ids_np, rr_doms, prov = build_multidomain_calib_pack(
        domain_docs,
        _tok,
        counts,
        forbidden_packs={"eval_sealed": eval_pack},
        seq_len=32,
        min_doc_tokens=16,
        ngram_n=8,
    )
    assert ids_np.shape == (10, 32)
    assert len(rr_doms) == 10
    assert prov["forbidden_pack_overlaps"]["eval_sealed"] == 0
    assert verify_zero_ngram_overlap(ids_np, {"eval_sealed": eval_pack}, n=8) == {"eval_sealed": 0}

    # Inject overlap directly and confirm fail-closed ValueError
    leaked = ids_np.copy()
    leaked[0, :8] = eval_pack[0, :8]
    with pytest.raises(ValueError, match="overlapping 8-grams"):
        verify_zero_ngram_overlap(leaked, {"eval_sealed": eval_pack}, n=8)

    # Source metadata guard rejects non-train splits and test filenames
    validate_source_split_metadata("wiki_train.jsonl", {"split": "train"})
    with pytest.raises(ValueError, match="split='train'"):
        validate_source_split_metadata("wiki_val.jsonl", {"split": "validation"})
    with pytest.raises(ValueError, match="forbidden calibration source"):
        validate_source_split_metadata("wikitext__test__.jsonl", {"split": "train"})

    # Streaming FP64 Hessian accumulator + FP16 triu pack/unpack + OAS cond_diag guard
    rng = np.random.default_rng(7)
    acc = UpperTriHessianAccumulator(32)
    x1 = rng.standard_normal((128, 32)).astype(np.float32)
    x2 = rng.standard_normal((128, 32)).astype(np.float32)
    acc.update(x1)
    acc.update(x2)
    fin = acc.finalize()
    assert fin["n_tokens"] == 256
    h_rt = unpack_upper_tri_fp16(fin["triu_u16"], fin["scale"], 32)
    assert np.max(np.abs(h_rt - fin["H"])) < 1e-2

    # d > 1e-12 dead-channel guard ignores exact zeros on diagonal
    h_dead = np.diag([10.0, 2.0, 0.0, 1e-15]).astype(np.float64)
    assert compute_hessian_cond_diag(h_dead) == pytest.approx(5.0, rel=1e-6)

    # pack_upper_tri_fp16 fails closed on non-finite or non-square inputs
    h_nan = np.eye(8, dtype=np.float32)
    h_nan[0, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        pack_upper_tri_fp16(h_nan)
    with pytest.raises(ValueError, match="square"):
        pack_upper_tri_fp16(np.ones((4, 8), dtype=np.float32))

    h_shrunk, eff_sreg, oas_info = apply_oas_shrinkage_and_cond_guard(
        fin["H"], oas_mode="calibrated", oas_n_tokens=65536, sigma_reg=DEFAULT_SIGMA_REG
    )
    assert DEFAULT_SIGMA_REG == pytest.approx(0.025)
    assert DEFAULT_HDOWN_EB_PRIOR == pytest.approx(1536.0)
    assert h_shrunk is not None
    assert np.allclose(np.diag(h_shrunk), np.diag(fin["H"]), rtol=1e-5, atol=1e-6)
    assert oas_info["oas_alpha"] > 0.0
    assert eff_sreg == pytest.approx(0.005)


# =========================================================================
# 3. Quantizer math upgrades: alpha_opt, EB D_y, QEP Woodbury, KRZ1 Block-256 LDLQ
# =========================================================================
def test_alpha_opt_eb_dy_and_qep_woodbury_exact_parity() -> None:
    rng = np.random.default_rng(42)
    w_ref = rng.standard_normal((64, 64)).astype(np.float32)
    # Simulate 2% MMSE shrinkage -> alpha_opt should restore toward ~1.02 inside [0.99, 1.035]
    w_q = (0.98 * w_ref + 0.01 * rng.standard_normal(w_ref.shape)).astype(np.float32)
    a_mat = rng.standard_normal((128, 64)).astype(np.float64)
    h_x = (a_mat.T @ a_mat) / 128.0
    alpha, info = compute_low_bpw_alpha_opt(w_ref, w_q, h_x)
    assert 1.01 < alpha <= 1.035
    assert info["alpha_applied"] == pytest.approx(alpha)

    # Severe shrinkage must clamp cleanly at 1.035; over-amplification clamps at 0.99
    alpha_hi, _ = compute_low_bpw_alpha_opt(w_ref, 0.80 * w_ref, h_x)
    alpha_lo, _ = compute_low_bpw_alpha_opt(w_ref, 1.25 * w_ref, h_x)
    assert alpha_hi == pytest.approx(1.035)
    assert alpha_lo == pytest.approx(0.99)

    # Fold into FP16 svh (+0 B)
    svh_u16 = np.full((64,), 1.0, dtype=np.float16).view(np.uint16)
    svh_new = apply_alpha_opt_to_svh(svh_u16, alpha)
    assert svh_new.shape == svh_u16.shape and svh_new.dtype == np.uint16
    assert np.allclose(svh_new.view(np.float16).astype(np.float32), alpha, atol=2e-3)

    # EB D_y shrinkage falls back cleanly to pool when n_tokens == 0
    dy_pool = np.linspace(1.0, 2.0, 32, dtype=np.float32)
    dy_exp = np.linspace(5.0, 1.0, 32, dtype=np.float32)
    assert np.allclose(apply_eb_dy_shrinkage(dy_exp, dy_pool, 0.0, 256.0), dy_pool)
    dy_mid = apply_eb_dy_shrinkage(dy_exp, dy_pool, 256.0, 256.0)
    assert np.all(dy_mid > 0.0) and not np.allclose(dy_mid, dy_pool)

    # QEP Woodbury dual (M < K) must match direct covariance solve to float32 precision
    x_ref = rng.standard_normal((24, 64)).astype(np.float32)
    x_q = (x_ref + 0.05 * rng.standard_normal((24, 64))).astype(np.float32)
    h_q = (x_q.astype(np.float64).T @ x_q.astype(np.float64)) / 24.0
    c_tq = (x_ref.astype(np.float64).T @ x_q.astype(np.float64)) / 24.0
    w_dual, m_dual = compute_qep_w_eff_from_acts(w_ref, x_ref, x_q, gamma=0.5, ridge_rel=1e-2)
    w_cov, m_cov = compute_qep_w_eff_from_cov(w_ref, h_q, c_tq, gamma=0.5, ridge_rel=1e-2)
    assert m_dual["applied"] == 1.0 and m_cov["applied"] == 1.0
    assert np.max(np.abs(w_dual - w_cov)) < 1e-5


def test_krz1_block256_ldlq_zipf_mckp_0ulp_and_disk_verify(tmp_path: Path) -> None:
    rng = np.random.default_rng(2027)
    vocab, k_in = 128, 512
    w_lm = (rng.standard_normal((vocab, k_in)) * 0.04).astype(np.float32)

    # Correlated H_lmhead so Block-256 LDLQ error feedback strictly beats RTN (use_ldlq=False)
    basis = rng.standard_normal((64, k_in)).astype(np.float64)
    h_lm = (basis.T @ basis) / 64.0 + 0.05 * np.eye(k_in, dtype=np.float64)

    tok_mass = np.exp(-np.linspace(0.0, 5.0, vocab))
    anchors = (0, 127)
    row_n16 = build_zipf_mckp_row_n16s(
        vocab, tier_n16=(72, 80, 96), tier_counts=(64, 32, 32), tok_mass=tok_mass, anchor_ids=anchors
    )
    assert int(row_n16[0]) == 96 and int(row_n16[127]) == 96
    assert int(np.sum(row_n16 == 72)) == 64

    tensors_ldlq, meta_ldlq, recon_ldlq = quantize_zipf_lmhead_ldlq(
        w_lm, h_lm, row_n16, use_ldlq=True, row_scale_polish=True, beam_width=16, chunk_rows=64
    )
    _, _, recon_rtn = quantize_zipf_lmhead_ldlq(
        w_lm, h_lm, row_n16, use_ldlq=False, row_scale_polish=False, beam_width=16, chunk_rows=64
    )
    assert meta_ldlq["roundtrip_0ulp_verified"] is True

    def _h_err(w_hat: np.ndarray) -> float:
        d = (w_lm - w_hat).astype(np.float64)
        return float(np.sum((d @ h_lm) * d))

    assert _h_err(recon_ldlq) < _h_err(recon_rtn)

    # Save KRZ1 + KRQ1 + passthrough tensor to safetensors and verify via inspect_cli, verify_checkpoint_0ulp, and stage5_turbo
    w_lin = (rng.standard_normal((128, 256)) * 0.05).astype(np.float32)
    lin_pref = "model.layers.0.mlp.gate_proj.kroq"
    q_lin = quantize_linear_matrix(w_lin, n16=48, prefix=lin_pref)
    passthrough = rng.standard_normal((64,)).astype(np.float32)

    out_tensors = {}
    out_tensors.update(tensors_ldlq)
    out_tensors[f"{lin_pref}.header"] = q_lin.header
    out_tensors[f"{lin_pref}.stream"] = q_lin.packed
    out_tensors[f"{lin_pref}.suh"] = q_lin.suh
    out_tensors[f"{lin_pref}.svh"] = q_lin.svh
    out_tensors[f"{lin_pref}.g_scale"] = q_lin.g_scale
    if q_lin.s_row is not None:
        out_tensors[f"{lin_pref}.s_row"] = q_lin.s_row
    out_tensors["model.norm.weight"] = passthrough

    ckpt_file = tmp_path / "model.safetensors"
    src_file = tmp_path / "src.safetensors"
    save_safetensors_mixed(ckpt_file, out_tensors)
    save_safetensors_mixed(src_file, {"model.norm.weight": passthrough})

    rep = inspect_path(ckpt_file, allow_legacy_compat=False)
    assert rep["linear_layers"] == 1
    assert rep["zipf_tables"] == 1
    vrep = verify_checkpoint_0ulp(ckpt_file, allow_legacy_compat=False)
    assert vrep["linear_layers"] == 1
    assert vrep["zipf_tables"] == 1

    stage5_bin = find_native_artifact("stage5_turbo")
    if stage5_bin is not None:
        s5 = run_stage5_turbo_verify(ckpt_file, src_path=src_file, full_unpack=True, bin_path=stage5_bin)
        assert s5["returncode"] == 0, f"stage5_turbo failed:\n{s5['stdout']}\n{s5['stderr']}"
        assert s5["krq1_bad"] == 0 and s5["krq1_nonfinite"] == 0
        assert s5["krz1_nonfinite"] == 0 and s5["krz1_tiles"] == vocab * (k_in // 256)
        assert s5["passthrough_verified"] == 1 and s5["passthrough_bad"] == 0
        expected_sha = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()
        assert s5["shard_shas"][ckpt_file.name] == expected_sha

        # Also verify stage5_turbo streaming export produces an identical SHA-256 copy
        exp_dir = tmp_path / "exported"
        exp_dir.mkdir()
        proc = subprocess.run(
            [str(stage5_bin), "export", str(ckpt_file), str(exp_dir)],
            capture_output=True,
            text=True,
            check=True,
        )
        exp_out = exp_dir / ckpt_file.name
        assert exp_out.is_file()
        assert hashlib.sha256(exp_out.read_bytes()).hexdigest() == expected_sha
        assert expected_sha in proc.stdout
        vrep_exp = verify_checkpoint_0ulp(exp_out, allow_legacy_compat=False)
        assert vrep_exp["linear_layers"] == 1 and vrep_exp["zipf_tables"] == 1


# =========================================================================
# 4. Relative WT2/val FKL guard & EOS nullspace projection
# =========================================================================
def test_fkl_eos_nullspace_projection_dual_rms_and_wt2_guard() -> None:
    rng = np.random.default_rng(99)
    b_sz, t_len, d_dim, vocab = 2, 16, 48, 64
    grad_h = rng.standard_normal((b_sz, t_len, d_dim)).astype(np.float32)
    lm_w = rng.standard_normal((vocab, d_dim)).astype(np.float32)
    logits = rng.standard_normal((b_sz, t_len, vocab)).astype(np.float32)

    proj_g, pinfo = project_grad_h_eos_invariant(grad_h, lm_w, logits, anchor_ids=[0, 1, 7], per_token_rawlp=True)
    assert proj_g.shape == grad_h.shape
    assert pinfo["pre_cent_proj"] > 1e-2
    assert pinfo["post_cent_proj"] < 1e-5
    assert pinfo["post_rawlp_proj"] < 1e-5

    # Separated dense/routed RMS step ties gate_proj.suh == up_proj.suh bit-identically
    g_svh = {
        "layers.0.self_attn.q_proj": np.full((16,), 10.0, dtype=np.float32),
        "layers.0.mlp.experts.0.gate_proj": np.full((16,), 0.01, dtype=np.float32),
        "layers.0.mlp.experts.0.up_proj": np.full((16,), 0.01, dtype=np.float32),
    }
    init_svh = {k: np.ones((16,), dtype=np.float16) for k in g_svh}
    g_suh = {
        "layers.0.mlp.experts.0.gate_proj": np.linspace(1.0, 2.0, 16, dtype=np.float32),
        "layers.0.mlp.experts.0.up_proj": np.linspace(-0.5, 1.5, 16, dtype=np.float32),
    }
    init_suh = {k: np.ones((16,), dtype=np.float16) for k in g_suh}
    cand_svh, cand_suh, dstats = separated_rms_dual_scale_step(
        g_svh, init_svh, init_svh,
        grads_suh=g_suh, best_suh=init_suh, init_suh=init_suh,
        split_dense_routed=True, lr_dense=5e-3, lr_routed=5e-3, tie_gate_up_suh=True,
    )
    assert dstats["dense_to_routed_rms_ratio"] == pytest.approx(1000.0, rel=1e-3)
    assert cand_suh is not None
    assert np.array_equal(
        cand_suh["layers.0.mlp.experts.0.gate_proj"].view(np.uint16),
        cand_suh["layers.0.mlp.experts.0.up_proj"].view(np.uint16),
    )
    assert cand_svh["layers.0.mlp.experts.0.gate_proj"].dtype == np.float16

    # Relative WT2 guard: max(1.5, 0.025 * pre_kl) + eos_limit <= 0.145
    assert DEFAULT_FKL_EOS_LIMIT == pytest.approx(0.145)
    ok, msg = check_fkl_wt2_guard(
        {"forward_kl_mnat": 200.0, "eos_worst_combined": 0.08},
        {"forward_kl_mnat": 204.5, "eos_worst_combined": 0.09},
        val_pre={"eos_worst_combined": 0.09},
        val_post={"eos_worst_combined": 0.140},
    )
    assert ok and msg == "OK"

    ok_kl, msg_kl = check_fkl_wt2_guard(
        {"forward_kl_mnat": 200.0, "eos_worst_combined": 0.08},
        {"forward_kl_mnat": 205.5, "eos_worst_combined": 0.09},
    )
    assert not ok_kl and "wt2_kl regressed" in msg_kl

    ok_eos, msg_eos = check_fkl_wt2_guard(
        {"forward_kl_mnat": 100.0, "eos_worst_combined": 0.08},
        {"forward_kl_mnat": 99.0, "eos_worst_combined": 0.09},
        val_pre={"eos_worst_combined": 0.10},
        val_post={"eos_worst_combined": 0.148},
    )
    assert not ok_eos and "val_eos" in msg_eos


# =========================================================================
# 5. Native C++ accelerators (libkroq_fwht16, libkroq_cpu_turbo_v2) & ocl_v4 CPU parity
# =========================================================================
def test_native_fwht16_0ulp_parity() -> None:
    rng = np.random.default_rng(101)
    x = rng.standard_normal((128, 256)).astype(np.float32)
    suh = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(256,))

    ref_fw = fwht_blocks_f32(x, 16)
    got_fw = fwht16_rows(x)
    assert np.max(np.abs(got_fw - ref_fw)) == 0.0

    ref_mul = fwht_blocks_f32(x * suh[None, :], 16)
    got_mul = fwht16_mul_suh(x, suh)
    assert np.max(np.abs(got_mul - ref_mul)) == 0.0

    ref_inv = (fwht_blocks_f32(got_mul, 16) * suh[None, :])[:, :240]
    got_inv = fwht16_inv_mul_suh(got_mul, suh, 240)
    assert np.max(np.abs(got_inv - ref_inv)) == 0.0


def test_native_cpu_turbo_v2_parity() -> None:
    rng = np.random.default_rng(202)
    e_cnt, dim = 6, 128
    pool_a = rng.standard_normal((256, dim)).astype(np.float32)
    h_pool = ((pool_a.T @ pool_a) / 256.0 + 0.1 * np.eye(dim, dtype=np.float32)).astype(np.float32)

    triu_list = []
    scales = []
    tok_cnts = np.array([2048, 512, 0, 128, 4096, 64], dtype=np.int64)
    for e in range(e_cnt):
        if e == 2:
            triu_list.append(None)
            scales.append(1.0)
        else:
            a = rng.standard_normal((192, dim)).astype(np.float32)
            he = ((a.T @ a) / 192.0 + 0.05 * np.eye(dim, dtype=np.float32)).astype(np.float32)
            t_u16, sc = pack_upper_tri_fp16(he)
            triu_list.append(t_u16)
            scales.append(sc)
    sc_arr = np.asarray(scales, dtype=np.float32)
    oas_arr = np.array([0.01, 0.02, 0.05, 0.04, 0.008, 0.06], dtype=np.float32)

    h_c, sreg_c, _ = batch_prep_hdown_eb_oas(
        triu_list, sc_arr, tok_cnts, h_pool, eb_prior_tokens=1536.0, oas_alphas=oas_arr
    )
    h_py, sreg_py = batch_prep_hdown_eb_oas_numpy(
        triu_list, sc_arr, tok_cnts, h_pool, eb_prior_tokens=1536.0, oas_alphas=oas_arr
    )
    rel_l2 = float(np.linalg.norm(h_c - h_py) / max(float(np.linalg.norm(h_py)), 1e-12))
    assert rel_l2 < 1e-6
    assert np.array_equal(sreg_c, sreg_py)

    # Batched Cholesky + block-16 LDL parity
    su_all = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(e_cnt, dim))
    lin_c, st_c = batch_cholesky_ldl16(h_c, su_all=su_all, sigma_reg_all=sreg_c, apply_h128=True)
    lin_py, st_py = batch_cholesky_ldl16_numpy(h_c, su_all=su_all, sigma_reg_all=sreg_c, apply_h128=True)
    assert np.array_equal(st_c, st_py)
    assert np.all(st_c == 0)
    assert float(np.max(np.abs(lin_c - lin_py))) < 1e-4

    # Minimax multi-domain batch allocator
    mass = _make_routing_mass(num_layers=4, num_domains=6, num_experts=16)
    n16_out, obj_out = solve_minimax_b1plus_batch(mass, [32, 40, 48, 56, 64], [3.0, 3.25, 2.75, 3.5])
    assert n16_out.shape == (4, 16)
    assert np.all(np.isfinite(obj_out)) and np.all(obj_out > 0.0)
    for lidx, tgt in enumerate([3.0, 3.25, 2.75, 3.5]):
        assert float(np.mean(n16_out[lidx]) / 16.0) <= tgt + 1e-6


def test_ocl_v4_cpu_pack_unpack_0ulp_and_lut_3600() -> None:
    rng = np.random.default_rng(303)
    for n16 in (24, 32, 40, 48, 56, 64, 72, 80, 88, 96):
        packed = rng.integers(0, 65536, size=(8, n16), dtype=np.uint16)
        states_c, repacked_c = ocl_v4_pack_unpack_roundtrip_cpu(packed, n16, state_bits=16)
        ref = unpack_batch_n16(packed, state_bits=16, n16=n16)["states"]
        assert np.array_equal(states_c, ref), f"ocl_v4 unpack mismatch at n16={n16}"
        assert np.array_equal(repacked_c, packed), f"ocl_v4 repack mismatch at n16={n16}"

    # When compiled libkroq_trellis_xe2_ocl_v4.so is present, also verify extended sub-1.5bpw rates n16=12..20
    if find_native_artifact("libkroq_trellis_xe2_ocl_v4.so") is not None:
        for n16 in (12, 16, 20):
            packed = rng.integers(0, 65536, size=(8, n16), dtype=np.uint16)
            _, repacked_c = ocl_v4_pack_unpack_roundtrip_cpu(packed, n16, state_bits=16)
            assert np.array_equal(repacked_c, packed), f"ocl_v4 sub-1.5bpw repack mismatch at n16={n16}"

    lut_c = ocl_v4_build_lut_3600_cpu()
    lut_ref = (build_lut_3600_i8(16).astype(np.float32) * np.float32(SCALE_3600_F32)).astype(np.float32)
    assert lut_c.shape == (65536,)
    assert np.array_equal(lut_c.view(np.uint32), lut_ref.view(np.uint32))


# =========================================================================
# 6. Turbo v2 batched MoE driver (epoch_g=8, hetero H_down, split) & multi-GPU LPT
# =========================================================================
def test_turbo_v2_batched_one_sided_epoch_g8_and_hetero_ldl() -> None:
    rng = np.random.default_rng(404)
    e_cnt, k_dim, n_dim, n16 = 3, 256, 64, 48
    wt = (rng.standard_normal((e_cnt, k_dim, n_dim)) * 0.2).astype(np.float32)

    h_list = []
    for _ in range(e_cnt):
        a = rng.standard_normal((320, k_dim)).astype(np.float32)
        h_list.append(((a.T @ a) / 320.0 + 0.05 * np.eye(k_dim, dtype=np.float32)).astype(np.float32))
    su_batch = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(e_cnt, k_dim))
    l_in_t, st = scaled_ldl_in_hetero_batched(h_list, su_batch, [0.005] * e_cnt, apply_h128=True)
    assert np.all(st == 0)

    # (a) Exact algebraic equivalence of epoch_g=8 deferred flush vs epoch_g=1 using a continuous mock quantizer
    def _smooth_enc(tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = (0.85 * tiles).astype(np.float32)
        pk = np.zeros((tiles.shape[0], n16), dtype=np.uint16)
        return q, pk

    qt_s1, _, info_s1 = run_batched_one_sided_ldlq(wt, l_in_t, _smooth_enc, n16, epoch_g=1)
    qt_s8, _, info_s8 = run_batched_one_sided_ldlq(wt, l_in_t, _smooth_enc, n16, epoch_g=8)
    assert info_s1["epoch_g"] == 1 and info_s8["epoch_g"] == 8
    assert float(np.max(np.abs(qt_s8 - qt_s1))) < 1e-5

    # (b) Real discrete trellis encoder: valid packed streams and matched reconstruction MSE
    def _enc(tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pk, q = quantize_tiles_trellis(tiles, n16=n16, state_bits=16, n_passes=1, beam_width=8)
        return q, pk

    qt_g1, st_g1, info1 = run_batched_one_sided_ldlq(wt, l_in_t, _enc, n16, epoch_g=1)
    qt_g8, st_g8, info8 = run_batched_one_sided_ldlq(wt, l_in_t, _enc, n16, epoch_g=8)
    assert info1["calls"] == info8["calls"] == k_dim // 16
    assert st_g8.shape == st_g1.shape == (e_cnt, (k_dim // 16) * (n_dim // 16), n16)
    mse1 = float(np.mean((qt_g1 - wt) ** 2))
    mse8 = float(np.mean((qt_g8 - wt) ** 2))
    assert abs(mse8 - mse1) / max(mse1, 1e-12) < 0.05

    # gate+up / down split and memory-bounded batch planner
    jobs = [
        {"name": "layers.0.mlp.experts.0.gate_proj", "shape": (512, 1024), "n16": 48},
        {"name": "layers.0.mlp.experts.0.up_proj", "shape": (512, 1024), "n16": 48},
        {"name": "layers.0.mlp.experts.0.down_proj", "shape": (1024, 512), "n16": 56},
        {"name": "layers.0.mlp.experts.1.gate_proj", "shape": (512, 1024), "n16": 48},
        {"name": "layers.0.mlp.experts.1.down_proj", "shape": (1024, 512), "n16": 56},
    ]
    gu, dn = split_moe_expert_jobs(jobs)
    assert len(gu) == 3 and len(dn) == 2
    batches = plan_expert_batches(gu, max_matrices=2, mem_budget_mb=1024.0)
    assert sorted(i for b in batches for i in b) == [0, 1, 2]
    assert max(len(b) for b in batches) <= 2


def test_turbo_v2_lpt_sharding_queue_and_fail_closed_qep(tmp_path: Path) -> None:
    geom = _make_synthetic_geometry(num_layers=8, num_experts=16)
    mass = _make_routing_mass(num_layers=8, num_domains=7, num_experts=16)
    plan = solve_elasticity_mckp_v52(geom, mass, tier="3.50")

    weights = compute_layer_lpt_weights(plan, n_layers=8)
    assert len(weights) == 8
    assert weights == sorted(weights, key=lambda kv: (-kv[1], kv[0]))
    bal = simulate_lpt_balance(weights, n_gpus=2)
    assert bal["n_gpus"] == 2
    assert bal["imbalance_pct"] < 15.0

    # Concurrent 40-layer flock stress test (zero duplicate claims, 40/40 done)
    q_path = tmp_path / "lpt_queue.json"
    q = LPTLayerQueue(q_path)
    q.init(list(range(40)), {i: float(40 - i) for i in range(40)})

    def _worker(gpu_id: int) -> list[int]:
        claimed = []
        while True:
            li = q.claim(gpu_id)
            if li is None:
                break
            claimed.append(li)
            q.mark_done(li, gpu_id, 0.001)
        return claimed

    with ThreadPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_worker, [0, 1, 2, 3]))
    flat = [x for sub in res for x in sub]
    assert len(flat) == 40
    assert sorted(flat) == list(range(40))
    assert len(q.snapshot()["done"]) == 40

    # Parameterized lock-safe commands + fail-closed rejection when use_qep=True
    cmds = build_multi_gpu_lpt_commands(
        [sys.executable, "worker.py"], "0,1", queue_path=q_path, use_qep=False, lock_dir=tmp_path
    )
    assert len(cmds) == 2
    assert cmds[0][0] == 0 and "ZE_AFFINITY_MASK=0" in cmds[0][1]
    assert cmds[1][0] == 1 and "ZE_AFFINITY_MASK=1" in cmds[1][1]
    assert "flock" == cmds[0][1][0]

    with pytest.raises(ValueError, match="use_qep=False"):
        build_multi_gpu_lpt_commands([sys.executable, "worker.py"], "0,1", queue_path=q_path, use_qep=True)
    with pytest.raises(ValueError, match="distinct non-negative"):
        build_multi_gpu_lpt_commands([sys.executable, "worker.py"], "0,0", queue_path=q_path, use_qep=False)


# =========================================================================
# 7. Dual-SKU Xe2 ocloc 0-SPILL / 0-FP64 check (when ocloc is available)
# =========================================================================
def test_xe2_ocloc_dual_sku_zero_spill_if_installed() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_xe2_ocloc.py"), "--repo-root", str(REPO_ROOT)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"check_xe2_ocloc.py failed:\n{proc.stdout}\n{proc.stderr}"
    if "[SKIP]" not in proc.stdout:
        assert "0 warn, 0 B spill/priv/scratch, 0 FP64 SPIR-V/ISA" in proc.stdout
        assert "(116 dual-SKU kernels) clean" in proc.stdout


# =========================================================================
# 8. Fail-closed & parity regression tests
# =========================================================================
def test_stage5_turbo_fail_closed_krz1_and_passthrough(tmp_path: Path) -> None:
    stage5_bin = find_native_artifact("stage5_turbo")
    if stage5_bin is None:
        pytest.skip("stage5_turbo binary not built")

    rng = np.random.default_rng(777)
    vocab, k_in = 64, 256
    w_lm = (rng.standard_normal((vocab, k_in)) * 0.04).astype(np.float32)
    row_n16 = build_zipf_mckp_row_n16s(
        vocab, tier_n16=(48, 64, 80), tier_counts=(32, 16, 16), anchor_ids=(0, 63)
    )
    krz_tensors, _, _ = quantize_zipf_lmhead_ldlq(
        w_lm, None, row_n16, use_ldlq=False, row_scale_polish=False, beam_width=8, chunk_rows=64
    )
    passthrough = rng.standard_normal((32,)).astype(np.float32)

    base_tensors = dict(krz_tensors)
    base_tensors["model.norm.weight"] = passthrough

    ckpt_ok = tmp_path / "ok.safetensors"
    src_ok = tmp_path / "src_ok.safetensors"
    save_safetensors_mixed(ckpt_ok, base_tensors)
    save_safetensors_mixed(src_ok, {"model.norm.weight": passthrough})

    ok_res = run_stage5_turbo_verify(ckpt_ok, src_path=src_ok, full_unpack=True, bin_path=stage5_bin)
    assert ok_res["returncode"] == 0, f"valid checkpoint failed:\n{ok_res['stdout']}\n{ok_res['stderr']}"
    assert ok_res["krz1_tiles"] == vocab * (k_in // 256)
    assert ok_res["passthrough_verified"] == 1 and ok_res["passthrough_bad"] == 0

    # Missing declared non-empty KRZ1 tier payload must fail closed
    t_missing_tier = dict(base_tensors)
    del t_missing_tier["lm_head.kroq_zipf.tier_0.payload"]
    ckpt_missing_tier = tmp_path / "missing_tier.safetensors"
    save_safetensors_mixed(ckpt_missing_tier, t_missing_tier)
    res_mt = run_stage5_turbo_verify(ckpt_missing_tier, src_path=None, full_unpack=True, bin_path=stage5_bin)
    assert res_mt["returncode"] != 0
    assert res_mt["krq1_bad"] >= 1

    # Invalid KRZ1 wire_ver != 1 must fail closed
    t_bad_ver = dict(base_tensors)
    bad_hdr = base_tensors["lm_head.kroq_zipf.header"].copy()
    bad_hdr[1] = np.uint32(2)
    t_bad_ver["lm_head.kroq_zipf.header"] = bad_hdr
    ckpt_bad_ver = tmp_path / "bad_ver.safetensors"
    save_safetensors_mixed(ckpt_bad_ver, t_bad_ver)
    res_bv = run_stage5_turbo_verify(ckpt_bad_ver, src_path=None, full_unpack=True, bin_path=stage5_bin)
    assert res_bv["returncode"] != 0

    # Missing required KRZ1 companion tensor (row_scale) must fail closed
    t_missing_rs = dict(base_tensors)
    del t_missing_rs["lm_head.kroq_zipf.row_scale"]
    ckpt_missing_rs = tmp_path / "missing_rs.safetensors"
    save_safetensors_mixed(ckpt_missing_rs, t_missing_rs)
    res_mrs = run_stage5_turbo_verify(ckpt_missing_rs, src_path=None, full_unpack=True, bin_path=stage5_bin)
    assert res_mrs["returncode"] != 0

    # Non-finite FP16 row_scale (NaN = 0x7E00) must fail closed
    t_nan_rs = dict(base_tensors)
    nan_rs = base_tensors["lm_head.kroq_zipf.row_scale"].copy()
    nan_rs[0] = np.uint16(0x7E00)
    t_nan_rs["lm_head.kroq_zipf.row_scale"] = nan_rs
    ckpt_nan_rs = tmp_path / "nan_rs.safetensors"
    save_safetensors_mixed(ckpt_nan_rs, t_nan_rs)
    res_nrs = run_stage5_turbo_verify(ckpt_nan_rs, src_path=None, full_unpack=True, bin_path=stage5_bin)
    assert res_nrs["returncode"] != 0
    assert res_nrs["krz1_nonfinite"] >= 1

    # Nonexistent src_path must fail closed
    res_no_src = run_stage5_turbo_verify(
        ckpt_ok, src_path=tmp_path / "does_not_exist_src_dir", full_unpack=True, bin_path=stage5_bin
    )
    assert res_no_src["returncode"] != 0

    # Valid src_path with 0 matching passthrough tensors must fail closed
    src_empty_match = tmp_path / "src_mismatch.safetensors"
    save_safetensors_mixed(src_empty_match, {"unrelated.tensor": passthrough})
    res_zero_pt = run_stage5_turbo_verify(
        ckpt_ok, src_path=src_empty_match, full_unpack=True, bin_path=stage5_bin
    )
    assert res_zero_pt["returncode"] != 0
    assert res_zero_pt["passthrough_verified"] == 0
    assert res_zero_pt["passthrough_bad"] >= 1

    # Corrupt/unparseable src_path must fail closed
    src_corrupt = tmp_path / "src_corrupt.safetensors"
    src_corrupt.write_bytes(b"not a valid safetensors file")
    res_corrupt = run_stage5_turbo_verify(
        ckpt_ok, src_path=src_corrupt, full_unpack=True, bin_path=stage5_bin
    )
    assert res_corrupt["returncode"] != 0


def test_check_fkl_wt2_guard_fail_closed_nonfinite() -> None:
    nan = float("nan")
    inf = float("inf")

    ok, msg = check_fkl_wt2_guard(
        {"forward_kl_mnat": 100.0, "eos_worst_combined": 0.08},
        {"forward_kl_mnat": nan, "eos_worst_combined": nan},
        val_pre={"eos_worst_combined": 0.08},
        val_post={"eos_worst_combined": nan},
    )
    assert not ok and "non-finite" in msg

    ok_pre_inf, msg_pre_inf = check_fkl_wt2_guard(
        {"forward_kl_mnat": inf, "eos_worst_combined": 0.08},
        {"forward_kl_mnat": 1000.0, "eos_worst_combined": 0.08},
    )
    assert not ok_pre_inf and "non-finite" in msg_pre_inf

    ok_post_inf, msg_post_inf = check_fkl_wt2_guard(
        {"forward_kl_mnat": 100.0, "eos_worst_combined": 0.08},
        {"forward_kl_mnat": inf, "eos_worst_combined": 0.08},
    )
    assert not ok_post_inf and "non-finite" in msg_post_inf

    ok_val_nan, msg_val_nan = check_fkl_wt2_guard(
        {"forward_kl_mnat": 100.0, "eos_worst_combined": 0.08},
        {"forward_kl_mnat": 100.0, "eos_worst_combined": 0.08},
        val_pre={"eos_worst_combined": 0.08},
        val_post={"eos_worst_combined": nan},
    )
    assert not ok_val_nan and "non-finite" in msg_val_nan

    ok_val_inf, msg_val_inf = check_fkl_wt2_guard(
        {"forward_kl_mnat": 100.0, "eos_worst_combined": 0.08},
        {"forward_kl_mnat": 100.0, "eos_worst_combined": 0.08},
        val_pre={"eos_worst_combined": inf},
        val_post={"eos_worst_combined": 0.08},
    )
    assert not ok_val_inf and "non-finite" in msg_val_inf

    ok_cap_nan, msg_cap_nan = check_fkl_wt2_guard(
        {"forward_kl_mnat": 100.0, "eos_worst_combined": 0.08},
        {"forward_kl_mnat": 100.0, "eos_worst_combined": 0.08},
        max_wt2_kl_regress=nan,
    )
    assert not ok_cap_nan and "non-finite" in msg_cap_nan


def test_solve_minimax_b1plus_batch_k_bucket_parity(tmp_path: Path) -> None:
    mass = _make_routing_mass(num_layers=4, num_domains=6, num_experts=16)
    allowed = [32, 40, 48, 56, 64]
    targets = [2.75, 3.0, 3.25, 3.5]
    missing_so = tmp_path / "nonexistent_libkroq_cpu_turbo_v2.so"
    has_native = find_native_artifact("libkroq_cpu_turbo_v2.so") is not None

    for n_buckets in (2, 3, 4):
        n16_py, obj_py = solve_minimax_b1plus_batch(
            mass, allowed, targets, n_buckets=n_buckets, so_path=missing_so
        )
        n16_np, obj_np = solve_minimax_b1plus_batch_numpy(
            mass, allowed, targets, n_buckets=n_buckets
        )
        assert np.array_equal(n16_py, n16_np)
        assert np.allclose(obj_py, obj_np, rtol=1e-12, atol=1e-12)

        for lidx, tgt in enumerate(targets):
            uniq_buckets = len(set(n16_py[lidx].tolist()))
            assert uniq_buckets <= n_buckets, (
                f"n_buckets={n_buckets} violated on layer {lidx}: got {uniq_buckets} unique rungs"
            )
            assert float(np.mean(n16_py[lidx]) / 16.0) <= tgt + 1e-6

        if has_native:
            n16_cpp, obj_cpp = solve_minimax_b1plus_batch(mass, allowed, targets, n_buckets=n_buckets)
            assert np.array_equal(n16_cpp, n16_py), (
                f"C++ vs NumPy k-bucket DP mismatch for n_buckets={n_buckets}"
            )
            assert np.allclose(obj_cpp, obj_py, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match="n_buckets"):
        solve_minimax_b1plus_batch(mass, allowed, targets, n_buckets=0, so_path=missing_so)


def test_qep_woodbury_and_cov_fail_closed_nonfinite() -> None:
    rng = np.random.default_rng(515)
    w_ref = rng.standard_normal((32, 64)).astype(np.float32)
    x_ref = rng.standard_normal((24, 64)).astype(np.float32)
    x_q = (x_ref + 0.05 * rng.standard_normal((24, 64))).astype(np.float32)

    # Woodbury branch (M < K): NaN in x_ref must fail closed cleanly with applied=0.0
    x_ref_nan = x_ref.copy()
    x_ref_nan[0, 0] = np.nan
    w_out, meta = compute_qep_w_eff_from_acts(w_ref, x_ref_nan, x_q, gamma=0.5, ridge_rel=1e-2)
    assert meta["applied"] == 0.0 and meta["rel_shift"] == 0.0 and meta["clamped"] == 0.0
    assert np.all(np.isfinite(w_out))
    assert np.array_equal(w_out, w_ref)

    # Woodbury branch: Inf in x_q must fail closed cleanly
    x_q_inf = x_q.copy()
    x_q_inf[1, 3] = np.inf
    w_out2, meta2 = compute_qep_w_eff_from_acts(w_ref, x_ref, x_q_inf, gamma=0.5, ridge_rel=1e-2)
    assert meta2["applied"] == 0.0 and np.all(np.isfinite(w_out2)) and np.array_equal(w_out2, w_ref)

    # Woodbury branch: all-zero x_q (diag_mean == 0) must fail closed cleanly
    w_out3, meta3 = compute_qep_w_eff_from_acts(
        w_ref, x_ref, np.zeros_like(x_q), gamma=0.5, ridge_rel=1e-2
    )
    assert meta3["applied"] == 0.0 and np.all(np.isfinite(w_out3)) and np.array_equal(w_out3, w_ref)

    # Covariance branch: NaN in covariance must fail closed cleanly
    h_q = np.eye(64, dtype=np.float64)
    c_nan = h_q.copy()
    c_nan[2, 2] = np.nan
    w_cov, meta_cov = compute_qep_w_eff_from_cov(w_ref, h_q, c_nan, gamma=0.5, ridge_rel=1e-2)
    assert meta_cov["applied"] == 0.0 and np.all(np.isfinite(w_cov)) and np.array_equal(w_cov, w_ref)

    # Non-finite weight matrix W raises ValueError in both entrypoints
    w_nan = w_ref.copy()
    w_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_qep_w_eff_from_acts(w_nan, x_ref, x_q)
    with pytest.raises(ValueError, match="non-finite"):
        compute_qep_w_eff_from_cov(w_nan, h_q, h_q)


def test_separated_rms_dual_scale_step_fail_closed_fp16_overflow() -> None:
    import warnings

    # FP16 max svh stepped upward must fail closed with ValueError and no overflow RuntimeWarning
    g_svh = {"layers.0.self_attn.q_proj": np.full((16,), -1.0, dtype=np.float32)}
    init_svh = {"layers.0.self_attn.q_proj": np.full((16,), 65504.0, dtype=np.float16)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="FP16 overflow"):
            separated_rms_dual_scale_step(
                g_svh, init_svh, init_svh, split_dense_routed=True, lr_dense=0.05
            )
        overflow_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert not overflow_warns

    # Non-positive svh must fail closed
    init_zero = {"layers.0.self_attn.q_proj": np.zeros((16,), dtype=np.float16)}
    with pytest.raises(ValueError, match="non-positive"):
        separated_rms_dual_scale_step(
            g_svh, init_zero, init_zero, split_dense_routed=True, lr_dense=1e-3
        )

    # FP16 overflow on suh must fail closed, while valid signed FP16 suh succeeds
    g_suh = {"layers.0.self_attn.q_proj": np.full((16,), -1.0, dtype=np.float32)}
    init_svh_ok = {"layers.0.self_attn.q_proj": np.ones((16,), dtype=np.float16)}
    init_suh_ovf = {"layers.0.self_attn.q_proj": np.full((16,), -65504.0, dtype=np.float16)}
    with pytest.raises(ValueError, match="FP16 overflow"):
        separated_rms_dual_scale_step(
            g_svh, init_svh_ok, init_svh_ok,
            grads_suh=g_suh, best_suh=init_suh_ovf, init_suh=init_suh_ovf,
            split_dense_routed=True, lr_dense=0.05, lr_suh_mult=1.0,
        )

    init_suh_signed = {
        "layers.0.self_attn.q_proj": np.array([-1.0, 1.0] * 8, dtype=np.float16)
    }
    _, cand_suh, _ = separated_rms_dual_scale_step(
        g_svh, init_svh_ok, init_svh_ok,
        grads_suh=g_suh, best_suh=init_suh_signed, init_suh=init_suh_signed,
        split_dense_routed=True, lr_dense=5e-3, lr_suh_mult=0.5,
    )
    assert cand_suh is not None
    assert np.all(np.isfinite(cand_suh["layers.0.self_attn.q_proj"]))
    assert np.all(cand_suh["layers.0.self_attn.q_proj"].astype(np.float32) != 0.0)
