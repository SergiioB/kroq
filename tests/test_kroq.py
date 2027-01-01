# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit & end-to-end tests for the KroQ Python package & CLIs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from kroq.codec import (
    LUT_3INST,
    LUT_CUBIC02,
    build_lut_3600_i8,
    build_lut_f16bits,
    build_lut_f32,
    decode_linear_matvec_f32,
    fwht_blocks_f32,
    pack_tile_n16,
    quantize_a8_row_f32,
    unpack_tile_n16,
)
from kroq.format import (
    COMPAT_MAGIC_XEV4,
    COMPAT_MAGIC_XEZ4,
    COMPAT_WIRE_VER_V4,
    COMPAT_WIRE_VER_V4P1,
    FLAG_A8_BIAS_CAL,
    FLAG_FRAC_BRESENHAM,
    FLAG_HAS_DEAD_ROWS,
    FLAG_HAS_G_SCALE,
    FLAG_HAS_S_ROW,
    FLAG_LEVER_F_OPT,
    FLAG_MOE_4K_SLAB,
    FLAG_MOE_ROUTER_MCKP,
    FLAG_SUH_IS_FP16,
    FLAG_USE_H128_OUT,
    FLAG_USED_FP16_SQ,
    FLAG_ZEROSLM_3600,
    FORBIDDEN_MAGIC_4VEX,
    KRZ1_FLAG_REAL_TRELLIS,
    MAGIC_KRQ1,
    MAGIC_KRZ1,
    WIRE_VER,
    ZIPF_BLOCK_ROWS,
    flags_suh_is_fp16,
    validate_zipf_tier_offsets,
    zipf_num_blocks,
    bresenham_mask16,
    build_header,
    build_zipf_header,
    is_4k_aligned,
    moe_raw_payload_bytes,
    pack_wire_descriptor,
    parse_header,
    parse_zipf_header,
    unpack_wire_descriptor,
)
from kroq.inspect_cli import inspect_path
from kroq.inspect_cli import main as inspect_main
from kroq.quant import (
    allocate_mckp_1_8_rates,
    quantize_linear_matrix,
    quantize_safetensors_checkpoint,
    verify_checkpoint_0ulp,
)
from kroq.quant_cli import main as quant_main
from kroq.verify_cli import main as verify_main

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = REPO_ROOT / "csrc" / "golden_vectors.json"


def test_golden_lut_digests_exact() -> None:
    gv = json.loads(GOLDEN_PATH.read_text())
    checks = [
        ("b16_cubic02_f16_le", build_lut_f16bits(16, LUT_CUBIC02).tobytes()),
        ("b16_cubic02_f32_le", build_lut_f32(16, LUT_CUBIC02).tobytes()),
        ("b16_3inst_f16_le", build_lut_f16bits(16, LUT_3INST).tobytes()),
        ("b16_3inst_f32_le", build_lut_f32(16, LUT_3INST).tobytes()),
        ("b16_0x3600_i8", build_lut_3600_i8(16).tobytes()),
        ("b18_cubic02_f16_le", build_lut_f16bits(18, LUT_CUBIC02).tobytes()),
        ("b18_cubic02_f32_le", build_lut_f32(18, LUT_CUBIC02).tobytes()),
        ("b18_3inst_f16_le", build_lut_f16bits(18, LUT_3INST).tobytes()),
        ("b18_3inst_f32_le", build_lut_f32(18, LUT_3INST).tobytes()),
        ("b18_0x3600_i8", build_lut_3600_i8(18).tobytes()),
    ]
    for name, raw in checks:
        assert hashlib.sha256(raw).hexdigest() == gv["lut_sha256"][name]


def test_bresenham_masks_and_all_57_rates_roundtrip() -> None:
    expected = {
        0: 0x0000,
        2: 0x8080,
        4: 0x8888,
        6: 0xA4A4,
        8: 0xAAAA,
        10: 0xDADA,
        12: 0xEEEE,
        14: 0xFEFE,
    }
    for p, m in expected.items():
        got = bresenham_mask16(p)
        assert got == m
        assert (got >> 8) == (got & 0xFF)  # period-8 symmetry

    rng = np.random.default_rng(7)
    for n16 in range(24, 81):
        pw = rng.integers(0, 65536, size=n16, dtype=np.uint16)
        unp = unpack_tile_n16(pw, state_bits=16, n16=n16)
        rt = pack_tile_n16(unp["states"], n16=n16)
        assert np.array_equal(pw, rt)
        # GLM-5.3 MoE 4 KiB slab alignment exact across all 57 rates
        assert is_4k_aligned(moe_raw_payload_bytes(98304, n16))


def test_headers_krq1_krz1_and_legacy_compat() -> None:
    # Canonical KRQ1 at 3.125 bpw (n16=50)
    raw = build_header(2048, 2048, 2048, 2048, 16, 50)
    assert int(raw[0]) == MAGIC_KRQ1
    assert int(raw[1]) == WIRE_VER
    hdr = parse_header(raw, allow_legacy_compat=False)
    assert hdr.n_sixteenths == 50
    assert hdr.bpw == 3.125
    assert not hdr.is_legacy_compat

    # Wire descriptor bijection over all 256 combinations
    for cb in range(4):
        for n16 in range(24, 88):
            b = pack_wire_descriptor(cb, n16)
            cb2, n16_2 = unpack_wire_descriptor(b)
            assert (cb2, n16_2) == (cb, n16)

    # Legacy XEV4 v4 (frac=1 -> +0.5 bpw => n16=56)
    xev4_v4 = np.array(
        [COMPAT_MAGIC_XEV4, COMPAT_WIRE_VER_V4, 128, 256, 128, 256, 16, 3, 1, 0, 56, 128],
        dtype=np.uint32,
    )
    with pytest.raises(ValueError):
        parse_header(xev4_v4, allow_legacy_compat=False)
    hdr_c = parse_header(xev4_v4, allow_legacy_compat=True)
    assert hdr_c.is_legacy_compat and hdr_c.n_sixteenths == 56 and hdr_c.bpw == 3.5

    # Canonical KRZ1 (>4 GiB payload test) & legacy XEZ4
    zraw = build_zipf_header(65536, 2048, 2048, 4, 16, 0x0B, 5_000_000_000, 524288)
    assert int(zraw[0]) == MAGIC_KRZ1
    zh = parse_zipf_header(zraw, allow_legacy_compat=False)
    assert zh.total_payload_bytes == 5_000_000_000

    xez4 = np.array(
        [COMPAT_MAGIC_XEZ4, COMPAT_WIRE_VER_V4P1, 65536, 2048, 2048, 4, 16, 0x0B, 256, 12345678, 524288, 0],
        dtype=np.uint32,
    )
    with pytest.raises(ValueError):
        parse_zipf_header(xez4, allow_legacy_compat=False)
    zh_c = parse_zipf_header(xez4, allow_legacy_compat=True)
    assert zh_c.is_legacy_compat and zh_c.total_payload_bytes == 12345678


def test_fwht_a8_and_linear_matvec() -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal(256).astype(np.float32)
    rt = fwht_blocks_f32(fwht_blocks_f32(x, 128), 128)
    assert np.max(np.abs(rt - x)) < 1e-5

    q, sc = quantize_a8_row_f32(x)
    assert q.dtype == np.int8
    assert np.all(q >= -127) and np.all(q <= 127)
    assert np.max(np.abs(q.astype(np.float32) * sc - x)) <= sc * 0.51 + 1e-6

    w = rng.standard_normal((128, 256)).astype(np.float32) * 0.05
    res = quantize_linear_matrix(w, prefix="layer0", n16=64, hadamard_dim=128)
    assert res.sqnr_db > 15.0  # genuine trellis quantization quality at 4.0 bpw
    y_f16 = decode_linear_matvec_f32(
        res.packed, 128, 256, 16, 64, x,
        suh_bits=res.suh, h_in_mode=128, h_out_mode=128,
        svh_f16bits=res.svh, g_scale=float(res.g_scale[0]), use_3600_i8=False,
    )
    y_i8 = decode_linear_matvec_f32(
        res.packed, 128, 256, 16, 64, x,
        suh_bits=res.suh, h_in_mode=128, h_out_mode=128,
        svh_f16bits=res.svh, g_scale=float(res.g_scale[0]), use_3600_i8=True,
    )
    y_ref = w @ x
    # Both FP16 and 0x3600 INT8 closely track the unquantized matvec
    assert np.corrcoef(y_f16, y_ref)[0, 1] > 0.98
    assert np.corrcoef(y_i8, y_ref)[0, 1] > 0.98


def test_mckp_1_8_allocator() -> None:
    sens = {f"l{i}": (256 * 256, 1.0 + i * 2.0) for i in range(6)}
    alloc = allocate_mckp_1_8_rates(sens, target_bpw=3.0)
    assert all(n16 % 2 == 0 for n16 in alloc.values())
    # More sensitive layers should receive >= rate of least sensitive layer
    assert alloc["l5"] >= alloc["l0"]


def test_end_to_end_quant_inspect_verify_clis(tmp_path: Path) -> None:
    # 1. Synthetic checkpoint quant -> export KRQ1/KRZ1 -> 0-ULP verify
    out_dir = tmp_path / "kroq_out"
    rc = quant_main(["--synthetic-smoke", "--tier", "iso-zipf", "--output", str(out_dir)])
    assert rc == 0
    model_st = out_dir / "model.safetensors"
    assert model_st.exists()

    # 2. Zero-shard inspect
    rep = inspect_path(model_st, allow_legacy_compat=False)
    assert rep["magics"] == ["KRQ1", "KRZ1"]
    assert rep["linear_layers"] == 3
    assert rep["zipf_tables"] == 1
    assert inspect_main([str(model_st), "--strict"]) == 0

    # 3. Verify CLI (golden + checkpoint)
    assert verify_main(["--golden-file", str(GOLDEN_PATH), "--checkpoint", str(model_st), "--strict"]) == 0

    # 4. Dry-run mode on saved checkpoint
    rng = np.random.default_rng(9)
    raw_st = tmp_path / "raw.safetensors"
    save_file({"w0.weight": rng.standard_normal((128, 256)).astype(np.float32)}, str(raw_st))
    dry = quantize_safetensors_checkpoint(raw_st, tmp_path / "unused", tier="3.0", dry_run=True)
    assert dry["dry_run"] is True
    assert not (tmp_path / "unused").exists()


def test_locked_v1_flags_4vex_stream_and_krz1_row_offsets(tmp_path: Path) -> None:
    from safetensors.numpy import load_file

    # 1. All canonical KRQ1 flag bits 0..11 & SUH_IS_FP16 (bit 10 set, bit 0 clear)
    all_flags = (
        FLAG_USED_FP16_SQ | FLAG_HAS_S_ROW | FLAG_HAS_DEAD_ROWS | FLAG_USE_H128_OUT
        | FLAG_HAS_G_SCALE | FLAG_MOE_4K_SLAB | FLAG_ZEROSLM_3600 | FLAG_LEVER_F_OPT
        | FLAG_A8_BIAS_CAL | FLAG_MOE_ROUTER_MCKP | FLAG_SUH_IS_FP16 | FLAG_FRAC_BRESENHAM
    )
    assert all_flags == 0x0FFF
    raw = build_header(128, 256, 128, 256, 16, 50, flags=FLAG_SUH_IS_FP16 | FLAG_HAS_G_SCALE | FLAG_HAS_S_ROW)
    hdr = parse_header(raw, allow_legacy_compat=False)
    assert hdr.suh_is_fp16 is True
    assert (hdr.flags & FLAG_USED_FP16_SQ) == 0
    assert flags_suh_is_fp16(FLAG_SUH_IS_FP16) is True
    assert flags_suh_is_fp16(FLAG_USED_FP16_SQ) is True
    assert flags_suh_is_fp16(FLAG_HAS_G_SCALE | FLAG_HAS_S_ROW) is False

    # 2. Forbidden magic 0x34564558 ("4VEX") explicitly rejected even with allow_legacy_compat=True
    bad_4vex = raw.copy()
    bad_4vex[0] = FORBIDDEN_MAGIC_4VEX
    with pytest.raises(ValueError, match="4VEX"):
        parse_header(bad_4vex, allow_legacy_compat=True)

    zraw = build_zipf_header(512, 256, 256, 4, 16, 0x0F | KRZ1_FLAG_REAL_TRELLIS, 65536, 512)
    zbad = zraw.copy()
    zbad[0] = FORBIDDEN_MAGIC_4VEX
    with pytest.raises(ValueError, match="4VEX"):
        parse_zipf_header(zbad, allow_legacy_compat=True)
    zh = parse_zipf_header(zraw, allow_legacy_compat=False)
    assert (zh.z_flags & KRZ1_FLAG_REAL_TRELLIS) == 0x20

    # 3. KRZ1 block_size=64 and uint32 cumulative ROW tier_offsets validation
    assert ZIPF_BLOCK_ROWS == 64
    assert zipf_num_blocks(64) == 1 and zipf_num_blocks(65) == 2
    validate_zipf_tier_offsets(np.array([0, 32, 128, 320, 512], dtype=np.uint32), 4, 512)
    with pytest.raises(ValueError):
        validate_zipf_tier_offsets(np.array([0, 32, 128, 320, 512], dtype=np.uint64), 4, 512)
    with pytest.raises(ValueError):
        validate_zipf_tier_offsets(np.array([0, 6144, 21504, 46080, 64512], dtype=np.uint32), 4, 512)

    # 4. Canonical .stream output + accepted .packed alias + uint32 row tier_offsets on disk
    out_dir = tmp_path / "canonical_out"
    assert quant_main(["--synthetic-smoke", "--tier", "iso-zipf", "--output", str(out_dir)]) == 0
    tensors = load_file(str(out_dir / "model.safetensors"))
    stream_keys = [k for k in tensors if k.endswith(".stream")]
    assert len(stream_keys) == 3
    toff = tensors["model.embed_tokens.kroq_zipf.tier_offsets"]
    assert toff.dtype == np.uint32 and int(toff[0]) == 0 and int(toff[-1]) == 512
    zh_disk = parse_zipf_header(tensors["model.embed_tokens.kroq_zipf.header"], allow_legacy_compat=False)
    assert (zh_disk.z_flags & KRZ1_FLAG_REAL_TRELLIS) == 0x20

    # Rename .stream -> .packed alias and confirm verify_checkpoint_0ulp still passes
    aliased = {(k[:-7] + ".packed" if k.endswith(".stream") else k): v for k, v in tensors.items()}
    alias_st = tmp_path / "alias_packed.safetensors"
    save_file(aliased, str(alias_st))
    vrep = verify_checkpoint_0ulp(alias_st, allow_legacy_compat=False)
    assert vrep["linear_layers"] == 3 and vrep["zipf_tables"] == 1


def test_backward_fisher_validation_and_kf_lagrangian_mckp(tmp_path: Path) -> None:
    """Backward Fisher guard: reject forward E[y^2], enforce true backward Fisher & kf_lagrangian_sum_kl_v1."""
    from safetensors.numpy import save_file
    from kroq.quant import (
        check_backward_fisher_dy_valid,
        quantize_safetensors_checkpoint,
        solve_kf_lagrangian_mckp_v1,
    )

    shapes = {
        "layers.0.conv.out_proj.weight": (128, 256),
        "layers.0.feed_forward.w1.weight": (128, 256),
        "layers.0.self_attn.v_proj.weight": (128, 256),
    }
    # Simulate sensitivity inversion: conv.out_proj has huge backward Fisher, small forward H_x;
    # feed_forward.w1 has tiny backward Fisher, large forward H_x.
    h_map = {
        "layers.0.conv.out_proj.weight": np.full(256, 1e-5, dtype=np.float32),
        "layers.0.feed_forward.w1.weight": np.full(256, 7e-2, dtype=np.float32),
        "layers.0.self_attn.v_proj.weight": np.full(256, 5e-3, dtype=np.float32),
    }
    # Non-constant per-channel backward Fisher (constant vectors are rejected fail-closed).
    ramp = np.linspace(0.5, 1.5, 128, dtype=np.float32)
    dy_true = {
        "layers.0.conv.out_proj.weight": (ramp * np.float32(2e-2)).astype(np.float32),
        "layers.0.feed_forward.w1.weight": (ramp * np.float32(2e-7)).astype(np.float32),
        "layers.0.self_attn.v_proj.weight": (ramp * np.float32(5e-5)).astype(np.float32),
    }
    w_frob = {k: 100.0 for k in shapes}

    # 1. Fail-closed rejection when dy_is_backward=False (forward E[y^2])
    ok_bad, reason_bad = check_backward_fisher_dy_valid(dy_true, list(shapes), dy_is_backward=False)
    assert ok_bad is False and "E[y^2]" in reason_bad
    fb = solve_kf_lagrangian_mckp_v1(shapes, h_map, dy_true, target_bpw=2.0, dy_is_backward=False)
    assert fb["mode"] == "uniform_fallback"

    # 2. Reject negative / NaN / zero-collapsed backward Fisher
    bad_dy = dict(dy_true)
    bad_dy["layers.0.conv.out_proj.weight"] = np.full(128, -1.0, dtype=np.float32)
    assert check_backward_fisher_dy_valid(bad_dy, list(shapes), dy_is_backward=True)[0] is False

    # 3. True backward Fisher uses kf_lagrangian_sum_kl_v1, respects safe >=1.75 floor, and beats uniform
    plan = solve_kf_lagrangian_mckp_v1(
        shapes, h_map, dy_true, target_bpw=2.0, weight_frob_sq_map=w_frob, dy_is_backward=True
    )
    assert plan["mode"] == "kf_lagrangian_sum_kl_v1"
    assign = plan["layer_assignments"]
    assert all(r >= 1.75 for r in assign.values())
    assert plan["trellis_bpw"] <= 2.0 + 1e-6
    assert assign["layers.0.self_attn.v_proj.weight"] > assign["layers.0.feed_forward.w1.weight"]
    assert assign["layers.0.conv.out_proj.weight"] > assign["layers.0.feed_forward.w1.weight"]
    assert plan["predicted_kl_ratio_vs_uniform"] < 0.87  # 0.859 on 3 equal-shape layers with >=1.75 floor

    # 4. End-to-end checkpoint quantizer rejects dy_is_backward=False fail-closed
    rng = np.random.default_rng(29)
    raw_st = tmp_path / "raw_f1.safetensors"
    save_file({k: rng.standard_normal(sh).astype(np.float32) * 0.02 for k, sh in shapes.items()}, str(raw_st))
    with pytest.raises(ValueError, match="dy_is_backward=False"):
        quantize_safetensors_checkpoint(
            raw_st, tmp_path / "bad_out", tier="2.0", h_map=h_map, dy_map=dy_true, dy_is_backward=False
        )
    ok_man = quantize_safetensors_checkpoint(
        raw_st, tmp_path / "ok_out", tier="2.0", h_map=h_map, dy_map=dy_true, dy_is_backward=True, zipf_mckp=False
    )
    assert ok_man["plan"]["mckp_mode"] == "kf_lagrangian_sum_kl_v1"


def test_fp16_suh_single_scale_and_clean_fp16_inscale() -> None:
    """FP16 suh contract: use_fp16_sq=False default, zero double-scaling, clean fp16_inscale."""
    from kroq.codec import fwht_blocks_f32, unpack_batch_n16
    from kroq.quant import quantize_linear_matrix

    rng = np.random.default_rng(292)
    w = rng.standard_normal((128, 256)).astype(np.float32) * 0.05
    in_scales = np.linspace(0.5, 2.5, 256, dtype=np.float32)

    # 1. Passing use_fp16_sq=True fails closed
    with pytest.raises(ValueError, match="use_fp16_sq=True is disabled"):
        quantize_linear_matrix(w, "test.w", n16=48, use_fp16_sq=True)

    # 2. Clean fp16_inscale sets FLAG_SUH_IS_FP16 (bit 10) with FLAG_USED_FP16_SQ (bit 0) CLEAR
    res = quantize_linear_matrix(w, "test.w", n16=48, in_scales=in_scales, use_fp16_sq=False, seed=7)
    hdr = parse_header(res.header, allow_legacy_compat=False)
    assert res.used_fp16_sq is False
    assert res.suh_mode == "fp16_inscale"
    assert (hdr.flags & FLAG_USED_FP16_SQ) == 0
    assert (hdr.flags & FLAG_SUH_IS_FP16) != 0
    assert hdr.suh_is_fp16 is True
    assert res.suh.dtype == np.uint16 and res.suh.shape == (256,)

    # 3. Verify disk-reconstructed W matches in-RAM recon_f32 (proves single-scale, NO double-scaling!)
    unp = unpack_batch_n16(res.packed, state_bits=hdr.state_bits, n16=hdr.n_sixteenths)
    # Normative decoder order: W_hat = D_svh * H_out * W_q * H_in * D_suh.
    w_q = unp["f32"].reshape(128, 256)
    w_rec = fwht_blocks_f32(w_q.T, 128).T * res.svh.view(np.float16).astype(np.float32)[:, None]
    w_rec = fwht_blocks_f32(w_rec, 128) * res.suh.view(np.float16).astype(np.float32)[None, :]
    w_rec *= float(res.g_scale[0])
    if res.s_row is not None:
        w_rec *= res.s_row[:, None]
    rel_err = float(np.linalg.norm(w_rec - res.recon_f32) / np.linalg.norm(res.recon_f32))
    assert rel_err < 1e-5, f"Double-scaling or suh mismatch: rel_err={rel_err}"


def test_healer_caches_bf16_teacher_and_improves_kl() -> None:
    """Forward-KL heal guard: BF16 teacher cached before overwrite, fail-closed self-teacher guard, heal_improved=True."""
    from kroq.healer import heal_linear_stack_forward_kl

    rng = np.random.default_rng(293)
    orig = {
        "l0": rng.standard_normal((32, 32)).astype(np.float32) * 0.25,
        "l1": rng.standard_normal((16, 32)).astype(np.float32) * 0.25,
    }
    # Simulate quantization shrinkage/distortion on both layers
    quant = {
        "l0": orig["l0"] * np.float32(0.72) + rng.standard_normal((32, 32)).astype(np.float32) * 0.015,
        "l1": orig["l1"] * np.float32(0.68) + rng.standard_normal((16, 32)).astype(np.float32) * 0.015,
    }
    calib_x = [rng.standard_normal((4, 32)).astype(np.float32) for _ in range(3)]

    def fwd(wm: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ wm["l0"].T)
        return h @ wm["l1"].T

    # 1. Self-teacher bug MUST raise RuntimeError fail-closed
    bad_teacher = [fwd(quant, x) for x in calib_x]
    with pytest.raises(RuntimeError, match="self-teacher"):
        heal_linear_stack_forward_kl(fwd, orig, quant, calib_x, teacher_logits_override=bad_teacher)

    # 2. Clean healing caches BF16 teacher before overwrite and genuinely improves KL
    healed, meta = heal_linear_stack_forward_kl(fwd, orig, quant, calib_x, steps=24, lr=0.25)
    assert meta["teacher_cached_before_overwrite"] is True
    assert meta["teacher_bf16_rounded"] is True
    assert meta["val_score_before"] > 1e-4
    assert meta["heal_improved"] is True
    assert meta["val_score_after"] < meta["val_score_before"]
    assert meta["extra_bytes"] == 0
    assert set(healed.keys()) == set(quant.keys())


def test_canonical_gate_proj_normalization_and_krq1_krz1_headers(tmp_path: Path) -> None:
    """Canonical layer naming: normalize self_attn.g_proj -> self_attn.gate_proj, drop duplicate passthrough, KRQ1/KRZ1 v1."""
    from safetensors.numpy import load_file, save_file
    from kroq.format import normalize_canonical_layer_name
    from kroq.quant import quantize_safetensors_checkpoint

    assert normalize_canonical_layer_name("model.layers.0.self_attn.g_proj.weight") == (
        "model.layers.0.self_attn.gate_proj.weight"
    )
    rng = np.random.default_rng(294)
    raw_st = tmp_path / "lfm3_like.safetensors"
    save_file(
        {
            "model.layers.0.self_attn.g_proj.weight": rng.standard_normal((128, 256)).astype(np.float32) * 0.05,
            "model.layers.0.self_attn.gate_proj.weight": rng.standard_normal((128, 256)).astype(np.float32) * 0.05,
            "model.embed_tokens.weight": rng.standard_normal((512, 256)).astype(np.float32) * 0.02,
        },
        str(raw_st),
    )
    out_dir = tmp_path / "canon_gate_out"
    man = quantize_safetensors_checkpoint(raw_st, out_dir, tier="3.0", zipf_mckp=True, verify_0ulp=True)
    tensors = load_file(str(out_dir / "model.safetensors"))

    assert not any(".self_attn.g_proj." in k for k in tensors)
    assert "model.layers.0.self_attn.gate_proj.weight" not in tensors
    assert "model.layers.0.self_attn.gate_proj.kroq.header" in tensors
    hdr = parse_header(tensors["model.layers.0.self_attn.gate_proj.kroq.header"], allow_legacy_compat=False)
    zh = parse_zipf_header(tensors["model.embed_tokens.kroq_zipf.header"], allow_legacy_compat=False)
    assert hdr.magic == MAGIC_KRQ1 and hdr.wire_ver == 1
    assert zh.magic == MAGIC_KRZ1 and zh.wire_ver == 1
    assert man["verify"]["roundtrip_0ulp"] is True

    # Verify strict verifier rejects non-canonical self_attn.g_proj keys if ever injected
    bad_tensors = {
        (k.replace(".self_attn.gate_proj.", ".self_attn.g_proj.") if ".self_attn.gate_proj." in k else k): v
        for k, v in tensors.items()
    }
    bad_st = tmp_path / "bad_gproj.safetensors"
    save_file(bad_tensors, str(bad_st))
    with pytest.raises(ValueError, match="self_attn.g_proj"):
        verify_checkpoint_0ulp(bad_st, allow_legacy_compat=False)


def test_mxfp4_fp8_dequant_and_moe_4k_slab() -> None:
    """Verify exact MXFP4 E2M1 + FP8 E4M3FN UE8M0 dequantizers (fail-closed) and 4 KiB MoE slab layout."""
    from kroq.dequant import dequant_fp8_e4m3_ue8m0, dequant_mxfp4_e2m1_ue8m0, dequant_weight_array
    from kroq.format import compute_moe_4k_slab_layout

    # 1. MXFP4 E2M1 nibble pack: low=even (+1.5 -> 0x3), high=odd (-6.0 -> 0xF), scale e=128 (2.0)
    q_mxfp4 = np.full((2, 16), 0xF3, dtype=np.uint8)
    s_mxfp4 = np.full((2, 1), 128, dtype=np.uint8)
    w4 = dequant_mxfp4_e2m1_ue8m0(q_mxfp4, s_mxfp4)
    assert w4.shape == (2, 32) and np.all(w4[:, 0::2] == 3.0) and np.all(w4[:, 1::2] == -12.0)
    assert np.array_equal(dequant_weight_array(q_mxfp4, s_mxfp4), w4)
    with pytest.raises(ValueError, match="UE8M0"):
        dequant_mxfp4_e2m1_ue8m0(q_mxfp4, np.full((2, 1), 255, dtype=np.uint8))

    # 2. FP8 E4M3FN: 0x38 = 1.0, scale e=129 (4.0) => 4.0; reject 0x7F/0xFF NaN and e=255
    q_fp8 = np.full((2, 32), 0x38, dtype=np.uint8)
    s_fp8 = np.full((2, 1), 129, dtype=np.uint8)
    w8 = dequant_fp8_e4m3_ue8m0(q_fp8, s_fp8)
    assert w8.shape == (2, 32) and np.allclose(w8, 4.0)
    q_nan = q_fp8.copy()
    q_nan[0, 0] = 0x7F
    with pytest.raises(ValueError, match="NaN"):
        dequant_fp8_e4m3_ue8m0(q_nan, s_fp8)
    with pytest.raises(ValueError, match="UE8M0"):
        dequant_fp8_e4m3_ue8m0(q_fp8, np.full((2, 1), 255, dtype=np.uint8))

    # 3. 4 KiB O_DIRECT slab layout: 0 B pad waste across ALL 21 1/8-bpw rungs [1.5..4.0]
    for n16 in range(24, 65, 2):
        qwen4 = compute_moe_4k_slab_layout(12288, n16, num_experts=256)
        nemochonk = compute_moe_4k_slab_layout(24576, n16, num_experts=512)
        assert qwen4["is_4k_aligned"] and qwen4["pad_waste_per_expert"] == 0
        assert nemochonk["is_4k_aligned"] and nemochonk["pad_waste_per_expert"] == 0


def test_tensor_core_perm_256_and_tc16_matvec():
    import kroq

    perm_a, perm_i = kroq.tensor_core_perm_256()
    assert perm_a.shape == (256,) and perm_i.shape == (256,)
    assert np.array_equal(perm_i[perm_a], np.arange(256, dtype=np.uint8))
    assert np.array_equal(perm_a[perm_i], np.arange(256, dtype=np.uint8))
    assert list(perm_a[:8]) == [0, 16, 128, 144, 8, 24, 136, 152]

    rng = np.random.default_rng(12345)
    n_pad, k_pad, n16 = 128, 256, 64
    tiles_k, tiles_n = k_pad // 16, n_pad // 16
    packed = rng.integers(0, 65536, size=(tiles_k * tiles_n, n16), dtype=np.uint16)
    x = rng.standard_normal(k_pad).astype(np.float32)
    suh_f16 = (0.8 + 0.3 * rng.random(k_pad)).astype(np.float16).view(np.uint16)
    svh_f16 = (0.9 + 0.2 * rng.random(n_pad)).astype(np.float16).view(np.uint16)

    y_tc16 = kroq.decode_linear_matvec_tc16_f32(
        packed, n_pad, k_pad, 16, n16, x,
        suh_f16=suh_f16, h_in=128, h_out=128, svh_f16=svh_f16, g_scale=1.25,
    )
    y_tc16_i8 = kroq.decode_linear_matvec_tc16_f32(
        packed, n_pad, k_pad, 16, n16, x,
        suh_f16=suh_f16, h_in=128, h_out=128, svh_f16=svh_f16, g_scale=1.25, use_3600_i8=True,
    )
    # Explicit reference via dense W_t reconstruction
    q = kroq.unpack_batch_n16(packed, 16, n16)["f32"].astype(np.float32)
    wt = q[:, perm_i].reshape(tiles_k, tiles_n, 16, 16).transpose(0, 2, 1, 3).reshape(k_pad, n_pad)
    x_rot = kroq.fwht_blocks_f32(x * suh_f16.view(np.float16).astype(np.float32), 128)
    y_ref = kroq.fwht_blocks_f32((x_rot @ wt).astype(np.float32), 128) * svh_f16.view(np.float16).astype(np.float32) * np.float32(1.25)
    assert np.allclose(y_tc16, y_ref, atol=1e-4, rtol=1e-4)
    assert np.all(np.isfinite(y_tc16_i8))
    assert float(np.max(np.abs(y_tc16 - y_tc16_i8))) < 1.0


def _write_bf16_safetensors(path: Path, tensors_f32: dict[str, np.ndarray]) -> None:
    """Write a synthetic BF16 safetensors file using raw uint16 << 16 encoding (zero torch)."""
    import struct

    entries = {}
    blobs = []
    offset = 0
    for k, arr in tensors_f32.items():
        a = np.asarray(arr, dtype=np.float32)
        u = a.view(np.uint32)
        rounded = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
        raw = rounded.astype("<u2").tobytes()
        entries[k] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    hdr = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        for b in blobs:
            f.write(b)


def test_circular_tail_biting_boundary_mse_ratio() -> None:
    """Circular encoder must close the tail-biting loop (no boundary MSE spike t=0..7)."""
    from kroq.codec import unpack_batch_n16
    from kroq.quant import quantize_tiles_trellis

    rng = np.random.default_rng(42)
    tiles = rng.standard_normal((256, 256)).astype(np.float32)
    packed, recon = quantize_tiles_trellis(tiles, n16=48, state_bits=16, n_passes=2, beam_width=16)
    err = (recon - tiles) ** 2
    head_mse = float(err[:, 0:8].mean())
    body_mse = float(err[:, 128:256].mean())
    ratio = head_mse / body_mse
    assert ratio <= 1.5, f"tail-biting boundary MSE ratio {ratio:.3f} > 1.5 (head={head_mse} body={body_mse})"
    assert np.all(np.isfinite(recon))
    unp = unpack_batch_n16(packed, state_bits=16, n16=48)
    assert np.all(np.isfinite(unp["f32"]))
    small = tiles[:32]
    for n16 in (24, 32, 40, 64, 80):
        _p2, r2 = quantize_tiles_trellis(small, n16=n16, state_bits=16, n_passes=2, beam_width=16)
        e2 = (r2 - small) ** 2
        ratio2 = float(e2[:, 0:8].mean() / e2[:, 128:256].mean())
        assert ratio2 <= 1.5, f"n16={n16}: boundary MSE ratio {ratio2:.3f} > 1.5"


def _run_c11_matvec_parity(tmp_path: Path, res, hdr, x: np.ndarray) -> np.ndarray:
    """Compile/run csrc/kroq_ref.c header-driven matvec on disk tensors and return y_out."""
    import subprocess

    d = tmp_path / "c11_parity"
    d.mkdir(parents=True, exist_ok=True)
    res.header.astype("<u4").tofile(d / "header.u32")
    res.packed.astype("<u2").tofile(d / "stream.u16")
    if hdr.suh_is_fp16:
        res.suh.view(np.uint16).astype("<u2").tofile(d / "suh.bin")
    else:
        res.suh.astype(np.uint8).tofile(d / "suh.bin")
    res.svh.astype("<u2").tofile(d / "svh.u16")
    res.g_scale.astype("<f4").tofile(d / "g.f32")
    if res.s_row is not None:
        res.s_row.astype("<f4").tofile(d / "srow.f32")
    x.astype("<f4").tofile(d / "x.f32")

    harness = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "kroq_ref.h"
static void *rd(const char *p, size_t nbytes) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
    void *b = malloc(nbytes ? nbytes : 1);
    if (nbytes && fread(b, 1, nbytes, f) != nbytes) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f); return b;
}
int main(void) {
    uint32_t raw[12]; kroq_header_t hdr;
    FILE *f = fopen("header.u32", "rb"); if (!f || fread(raw, 4, 12, f) != 12) return 4; fclose(f);
    if (kroq_parse_header(raw, 0, &hdr) != KROQ_OK) return 5;
    size_t tiles = ((size_t)hdr.n_pad * (size_t)hdr.k_pad) / 256u;
    size_t words = (size_t)hdr.words_per_tile;
    uint16_t *pw = (uint16_t*)rd("stream.u16", tiles * words * 2u);
    float *x = (float*)rd("x.f32", (size_t)hdr.k_pad * 4u);
    void *suh = NULL;
    if (kroq_flags_suh_is_fp16(hdr.flags)) suh = rd("suh.bin", (size_t)hdr.k_pad * 2u);
    else suh = rd("suh.bin", (size_t)hdr.k_pad / 8u);
    uint16_t *svh = (uint16_t*)rd("svh.u16", (size_t)hdr.n_pad * 2u);
    float *g = (float*)rd("g.f32", 4u);
    float *srow = NULL;
    if (hdr.flags & KROQ_FLAG_HAS_S_ROW) srow = (float*)rd("srow.f32", (size_t)hdr.n_out * 4u);
    float *work = (float*)malloc((size_t)hdr.k_pad * 4u);
    float *y = (float*)malloc((size_t)hdr.n_pad * 4u);
    int rc = kroq_decode_linear_matvec_header_f32(
        &hdr, pw, x, work, suh, KROQ_HMODE_H128, svh, srow, g[0], 0, y);
    if (rc != KROQ_OK) return 6;
    f = fopen("y.f32", "wb"); if (!f || fwrite(y, 4, (size_t)hdr.n_out, f) != (size_t)hdr.n_out) return 7; fclose(f);
    return 0;
}
"""
    c_path = d / "harness.c"
    c_path.write_text(harness)
    exe = d / "harness"
    subprocess.run(
        ["gcc", "-std=c11", "-O2", "-I", str(REPO_ROOT / "csrc"),
         str(REPO_ROOT / "csrc" / "kroq_ref.c"), str(c_path), "-lm", "-o", str(exe)],
        check=True, capture_output=True, text=True,
    )
    subprocess.run([str(exe)], cwd=str(d), check=True, capture_output=True, text=True)
    return np.fromfile(d / "y.f32", dtype="<f4")


def test_svh_h_out_ordering_parity_with_codec_and_c11(tmp_path: Path) -> None:
    """svh/H_out encoder order must match codec.py, C11 ref, and eliminate silent collapse."""
    from kroq.codec import decode_linear_matvec_f32
    from kroq.format import FLAG_USE_H128_OUT, parse_header

    rng = np.random.default_rng(2026)
    n_out, k_in = 128, 256
    # H_128-aligned structured rank-1 + noise matrix (heterogeneous row norms within H_out blocks).
    u = rng.standard_normal((n_out, 1)).astype(np.float32)
    v = rng.standard_normal((1, k_in)).astype(np.float32)
    aligned = ((u @ v) * 0.05 + rng.standard_normal((n_out, k_in)).astype(np.float32) * 0.01).astype(np.float32)
    spiky = (rng.standard_normal((n_out, k_in)).astype(np.float32) * 0.05).astype(np.float32)
    spiky[:16] *= 8.0

    for name, w in (("h128_aligned", aligned), ("spiky_rows", spiky)):
        res = quantize_linear_matrix(w, prefix=f"test.{name}", n16=64, hadamard_dim=128, seed=42)
        hdr = parse_header(res.header, allow_legacy_compat=False)
        assert hdr.n_pad == 128 and hdr.k_pad == 256
        x = rng.standard_normal(k_in).astype(np.float32)
        x_pad = np.zeros(256, dtype=np.float32)
        x_pad[:k_in] = x
        y_dec = decode_linear_matvec_f32(
            res.packed, hdr.n_pad, hdr.k_pad, hdr.state_bits, hdr.n_sixteenths, x_pad,
            suh_bits=res.suh if not hdr.suh_is_fp16 else None,
            suh_f16bits=res.suh if hdr.suh_is_fp16 else None,
            h_in_mode=128, h_out_mode=128 if (hdr.flags & FLAG_USE_H128_OUT) else 16,
            svh_f16bits=res.svh, s_row_f32=res.s_row, n_out=hdr.n_out,
            g_scale=float(res.g_scale[0]),
        )[: hdr.n_out]
        y_enc = res.recon_f32 @ x
        y_c11 = _run_c11_matvec_parity(tmp_path, res, hdr, x_pad)
        denom = float(np.linalg.norm(y_dec)) + 1e-12
        rel = float(np.linalg.norm(y_enc - y_dec)) / denom
        assert rel < 1e-4, f"{name}: encoder/decoder svh ordering mismatch rel_l2={rel}"
        assert float(np.max(np.abs(y_c11 - y_dec))) < 2e-3
        y_true = w @ x
        sqnr_true = float(10.0 * np.log10(np.mean(y_true**2) / max(np.mean((y_dec - y_true) ** 2), 1e-30)))
        assert res.sqnr_db > 12.0, f"{name}: reported SQNR collapsed: {res.sqnr_db}"
        assert sqnr_true > 8.0, f"{name}: actual decoder SQNR collapsed: {sqnr_true}"


def test_fp16_in_scales_and_nonfinite_guards() -> None:
    """Fail-closed on non-finite weights / invalid in_scales; FP16-safe clamping preserves reconstruction."""
    from kroq.quant import check_backward_fisher_dy_valid

    rng = np.random.default_rng(77)
    w = rng.standard_normal((64, 256)).astype(np.float32) * 0.05

    bad_w = w.copy()
    bad_w[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        quantize_linear_matrix(bad_w, "bad.w", n16=48)

    for bad_val, match in (
        (np.nan, "non-finite"),
        (np.inf, "non-finite"),
        (-1.0, "non-positive"),
        (0.0, "non-positive"),
    ):
        sc = np.full(256, 1.0, dtype=np.float32)
        sc[3] = bad_val
        with pytest.raises(ValueError, match=match):
            quantize_linear_matrix(w, "bad.sc", n16=48, in_scales=sc)

    for tiny, huge in ((1e-6, 1e6), (1e-12, 1e9)):
        sc = np.full(256, 1.0, dtype=np.float32)
        sc[0] = tiny
        sc[1] = huge
        res = quantize_linear_matrix(w, "clamped.sc", n16=48, in_scales=sc, seed=5)
        assert np.all(np.isfinite(res.recon_f32))
        suh_f16 = res.suh.view(np.float16).astype(np.float32)
        assert np.all(np.isfinite(suh_f16)) and np.all(suh_f16 != 0.0)
        assert np.all(np.abs(suh_f16) >= 2.0**-14), "suh must stay normal FP16 (no subnormal/FTZ)"
        assert np.isfinite(res.sqnr_db)

    ok, reason = check_backward_fisher_dy_valid(
        {"l0": np.ones(128, dtype=np.float32)}, ["l0"], dy_is_backward=True
    )
    assert ok is False and "constant" in reason
    ok2, reason2 = check_backward_fisher_dy_valid(
        {"l0": np.full(64, 3.0, dtype=np.float32)}, ["l0"], dy_is_backward=True
    )
    assert ok2 is False and "constant" in reason2
    varying = np.linspace(1.0, 2.0, 64, dtype=np.float32)
    ok3, _ = check_backward_fisher_dy_valid({"l0": varying}, ["l0"], dy_is_backward=True)
    assert ok3 is True


def test_bf16_safetensors_roundtrip_quantize_and_gate_proj_preference(tmp_path: Path) -> None:
    """BF16 checkpoints quantize cleanly (zero torch) and canonical gate_proj beats legacy g_proj."""
    from kroq.format import load_safetensors_file, read_safetensors_header

    rng = np.random.default_rng(99)
    gate_w = rng.standard_normal((64, 256)).astype(np.float32) * 0.05
    g_w = np.zeros((64, 256), dtype=np.float32)
    norm = rng.standard_normal(256).astype(np.float32)
    embed = rng.standard_normal((128, 256)).astype(np.float32) * 0.02

    bf16_in = tmp_path / "model_bf16.safetensors"
    _write_bf16_safetensors(
        bf16_in,
        {
            "model.layers.0.self_attn.g_proj.weight": g_w,
            "model.layers.0.self_attn.gate_proj.weight": gate_w,
            "model.norm.weight": norm,
            "model.embed_tokens.weight": embed,
        },
    )
    out_dir = tmp_path / "bf16_out"
    man = quantize_safetensors_checkpoint(bf16_in, out_dir, tier="3.0", zipf_mckp=True, verify_0ulp=True)
    assert man["verify"]["roundtrip_0ulp"] is True
    assert any("gate_proj" in l["name"] for l in man["layers"])
    assert not any("g_proj" in l["name"] for l in man["layers"])
    st_out = out_dir / "model.safetensors"
    assert verify_checkpoint_0ulp(st_out, allow_legacy_compat=False)["roundtrip_0ulp"] is True
    assert inspect_path(st_out, allow_legacy_compat=False)["linear_layers"] >= 1
    out_meta, _ = read_safetensors_header(st_out)
    assert out_meta["model.norm.weight"]["dtype"] == "BF16"
    tensors = load_safetensors_file(st_out)
    hdr = parse_header(tensors["model.layers.0.self_attn.gate_proj.kroq.header"], allow_legacy_compat=False)
    svh = tensors["model.layers.0.self_attn.gate_proj.kroq.svh"].view(np.float16).astype(np.float32)
    assert hdr.n_out == 64 and np.any(svh > 0.0)


def test_verify_and_inspect_fail_closed_on_corrupt_checkpoints(tmp_path: Path) -> None:
    """verify_checkpoint_0ulp and kroq-inspect --strict must reject every corrupt/truncated case."""
    from safetensors.numpy import load_file, save_file

    rng = np.random.default_rng(1234)
    raw_st = tmp_path / "raw.safetensors"
    save_file(
        {
            "model.layers.0.mlp.up_proj.weight": rng.standard_normal((64, 256)).astype(np.float32) * 0.04,
            "model.embed_tokens.weight": rng.standard_normal((128, 256)).astype(np.float32) * 0.02,
        },
        str(raw_st),
    )
    out_dir = tmp_path / "valid"
    quantize_safetensors_checkpoint(
        raw_st, out_dir, tier="3.0", zipf_mckp=True, fold_zero_bytes=False, verify_0ulp=True
    )
    valid_st = out_dir / "model.safetensors"
    base = load_file(str(valid_st))

    def _save_mut(mut: dict[str, np.ndarray], name: str) -> Path:
        p = tmp_path / name
        save_file(mut, str(p))
        return p

    def _expect_err(mut: dict[str, np.ndarray], name: str, match: str) -> None:
        p = _save_mut(mut, name)
        with pytest.raises(ValueError, match=match):
            verify_checkpoint_0ulp(p, allow_legacy_compat=False)
        with pytest.raises(ValueError, match=match):
            inspect_path(p, allow_legacy_compat=False)

    lin_pref = "model.layers.0.mlp.up_proj.kroq"
    zipf_pref = "model.embed_tokens.kroq_zipf"

    for suf in ("suh", "svh", "g_scale", "s_row"):
        m = dict(base)
        del m[f"{lin_pref}.{suf}"]
        _expect_err(m, f"missing_{suf}.safetensors", f"(missing.*{suf}|{suf}.*missing)")

    m = dict(base)
    svh = m[f"{lin_pref}.svh"].copy()
    svh[0] = 0x7C00
    m[f"{lin_pref}.svh"] = svh
    _expect_err(m, "inf_svh.safetensors", "svh|FP16")

    m = dict(base)
    g = m[f"{lin_pref}.g_scale"].copy()
    g[0] = np.nan
    m[f"{lin_pref}.g_scale"] = g
    _expect_err(m, "nan_g.safetensors", "g_scale")

    m = dict(base)
    sr = m[f"{lin_pref}.s_row"].copy()
    sr[0] = np.inf
    m[f"{lin_pref}.s_row"] = sr
    _expect_err(m, "inf_srow.safetensors", "s_row")

    m = dict(base)
    del m[f"{zipf_pref}.tier_0.payload"]
    p = _save_mut(m, "missing_tier0.safetensors")
    with pytest.raises(ValueError, match="tier_0|tier payload"):
        verify_checkpoint_0ulp(p, allow_legacy_compat=False)
    with pytest.raises(ValueError, match="tier_0|tier"):
        inspect_path(p, allow_legacy_compat=False)

    m = dict(base)
    bp = m[f"{zipf_pref}.row_tier_block_prefix"].copy()
    bp[0, 0] = 999999
    m[f"{zipf_pref}.row_tier_block_prefix"] = bp
    p = _save_mut(m, "oob_bp.safetensors")
    with pytest.raises(ValueError, match="row_tier_block_prefix"):
        verify_checkpoint_0ulp(p, allow_legacy_compat=False)
    with pytest.raises(ValueError, match="row_tier_block_prefix"):
        inspect_path(p, allow_legacy_compat=False)

    m = dict(base)
    zh = m[f"{zipf_pref}.header"].copy()
    zh[9] = np.uint32(12345)
    m[f"{zipf_pref}.header"] = zh
    _expect_err(m, "bad_total_payload.safetensors", "total_payload_bytes")

    m = dict(base)
    stream = m[f"{lin_pref}.stream"]
    m[f"{lin_pref}.stream"] = stream[:1].copy()
    p = _save_mut(m, "truncated_stream.safetensors")
    with pytest.raises(ValueError, match="truncated|payload|stream"):
        verify_checkpoint_0ulp(p, allow_legacy_compat=False)
    with pytest.raises(ValueError, match="truncated|stream"):
        inspect_path(p, allow_legacy_compat=False)

    for nbytes, arr in ((10, np.zeros(10, dtype=np.uint8)), (44, np.zeros(11, dtype=np.uint32))):
        ph = tmp_path / f"trunc_hdr_{nbytes}.safetensors"
        save_file({"bad.header": arr}, str(ph))
        with pytest.raises(ValueError, match="header|truncated|uint32"):
            verify_checkpoint_0ulp(ph, allow_legacy_compat=False)
        with pytest.raises(ValueError, match="header|truncated|48"):
            inspect_path(ph, allow_legacy_compat=False)
        with pytest.raises(ValueError, match="header|truncated|48"):
            inspect_main([str(ph), "--strict"])


def test_inspect_strict_rejects_file_level_truncation(tmp_path: Path) -> None:
    """Truncating a .safetensors file mid-.stream or mid-.tier_i.payload fails closed."""
    from kroq.format import read_safetensors_header

    rng = np.random.default_rng(2026)
    raw_st = tmp_path / "raw_trunc.safetensors"
    save_file(
        {
            "model.layers.0.mlp.up_proj.weight": rng.standard_normal((64, 256)).astype(np.float32) * 0.04,
            "model.embed_tokens.weight": rng.standard_normal((128, 256)).astype(np.float32) * 0.02,
        },
        str(raw_st),
    )
    out_dir = tmp_path / "valid_trunc"
    quantize_safetensors_checkpoint(
        raw_st, out_dir, tier="3.0", zipf_mckp=True, fold_zero_bytes=False, verify_0ulp=True
    )
    valid_st = out_dir / "model.safetensors"
    blob = valid_st.read_bytes()
    meta, data_off = read_safetensors_header(valid_st)

    lin_pref = "model.layers.0.mlp.up_proj.kroq"
    zipf_pref = "model.embed_tokens.kroq_zipf"
    for key, tag in ((f"{lin_pref}.stream", "stream"), (f"{zipf_pref}.tier_0.payload", "tier0")):
        st, en = meta[key]["data_offsets"]
        cut = data_off + st + max(1, (en - st) // 2)
        assert cut < data_off + en <= len(blob)
        trunc = tmp_path / f"truncated_{tag}.safetensors"
        trunc.write_bytes(blob[:cut])
        with pytest.raises(ValueError, match="truncated|exceeds|file size"):
            inspect_path(trunc, allow_legacy_compat=False)
        with pytest.raises(ValueError, match="truncated|exceeds|file size"):
            inspect_main([str(trunc), "--strict"])


def test_inspect_strict_rejects_bad_json_dtype_and_krz1_row_tier(tmp_path: Path) -> None:
    """Strict inspect validates JSON dtype/shape and KRZ1 row_tier/block_prefix norms."""
    from safetensors.numpy import load_file
    from kroq.format import ZFLAG_ROW_TIER_NIBBLE4, parse_zipf_header

    rng = np.random.default_rng(4321)
    raw_st = tmp_path / "raw_dtype.safetensors"
    save_file(
        {
            "model.layers.0.mlp.up_proj.weight": rng.standard_normal((64, 256)).astype(np.float32) * 0.04,
            "model.embed_tokens.weight": rng.standard_normal((128, 256)).astype(np.float32) * 0.02,
        },
        str(raw_st),
    )
    out_dir = tmp_path / "valid_dtype"
    quantize_safetensors_checkpoint(
        raw_st, out_dir, tier="3.0", zipf_mckp=True, fold_zero_bytes=False, verify_0ulp=True
    )
    valid_st = out_dir / "model.safetensors"
    base = load_file(str(valid_st))
    lin_pref = "model.layers.0.mlp.up_proj.kroq"
    zipf_pref = "model.embed_tokens.kroq_zipf"

    def _save(mut: dict[str, np.ndarray], name: str) -> Path:
        p = tmp_path / name
        save_file(mut, str(p))
        return p

    # Wrong dtype F16 for .svh (JSON says F16, expected U16).
    m = dict(base)
    m[f"{lin_pref}.svh"] = m[f"{lin_pref}.svh"].view(np.float16)
    p = _save(m, "svh_f16.safetensors")
    with pytest.raises(ValueError, match="svh|dtype|U16"):
        inspect_path(p, allow_legacy_compat=False)
    with pytest.raises(ValueError, match="svh|dtype|U16"):
        inspect_main([str(p), "--strict"])
    with pytest.raises(ValueError, match="svh|dtype|uint16|U16"):
        verify_checkpoint_0ulp(p, allow_legacy_compat=False)

    # Wrong dtype U8 for .header (JSON says U8, expected U32[12]).
    m = dict(base)
    m[f"{lin_pref}.header"] = m[f"{lin_pref}.header"].view(np.uint8)
    p = _save(m, "header_u8.safetensors")
    with pytest.raises(ValueError, match="header|dtype|U32"):
        inspect_path(p, allow_legacy_compat=False)
    with pytest.raises(ValueError, match="header|dtype|U32"):
        inspect_main([str(p), "--strict"])
    with pytest.raises(ValueError, match="header|dtype|uint32|U32"):
        verify_checkpoint_0ulp(p, allow_legacy_compat=False)

    # Truncated KRZ1 .row_tier and .row_tier_block_prefix fail closed.
    zh = parse_zipf_header(base[f"{zipf_pref}.header"], allow_legacy_compat=False)
    assert zh.z_flags & ZFLAG_ROW_TIER_NIBBLE4
    m = dict(base)
    m[f"{zipf_pref}.row_tier"] = m[f"{zipf_pref}.row_tier"][:-1].copy()
    p = _save(m, "row_tier_trunc.safetensors")
    with pytest.raises(ValueError, match="row_tier"):
        inspect_path(p, allow_legacy_compat=False)
    with pytest.raises(ValueError, match="row_tier"):
        inspect_main([str(p), "--strict"])
    with pytest.raises(ValueError, match="row_tier|tier_offsets|row span"):
        verify_checkpoint_0ulp(p, allow_legacy_compat=False)

    m = dict(base)
    m[f"{zipf_pref}.row_tier_block_prefix"] = m[f"{zipf_pref}.row_tier_block_prefix"][:-1].copy()
    p = _save(m, "bp_trunc.safetensors")
    with pytest.raises(ValueError, match="row_tier_block_prefix"):
        inspect_path(p, allow_legacy_compat=False)

    # .suh_f16 / .suh_bit1 aliases remain accepted consistently by verify and strict inspect.
    m = dict(base)
    m[f"{lin_pref}.suh_f16"] = m.pop(f"{lin_pref}.suh")
    p = _save(m, "suh_alias.safetensors")
    assert inspect_path(p, allow_legacy_compat=False)["linear_layers"] == 1
    assert verify_checkpoint_0ulp(p, allow_legacy_compat=False)["linear_layers"] == 1


def test_circular_seam_refine_chunked_m_gt_1024_beam_width() -> None:
    """Chunked _circular_seam_refine handles M > 1024 with caller beam_width and no cost regression."""
    from kroq.format import step_bits_n16
    from kroq.quant import _circular_seam_refine

    rng = np.random.default_rng(31415)
    m = 1100  # > chunk_m=1024 forces multiple chunks
    n16 = 48
    tiles = rng.standard_normal((m, 256)).astype(np.float32)
    kts = [step_bits_n16(n16, t) for t in range(256)]
    mask = np.uint32((1 << 16) - 1)

    dseq = np.empty((256, m), dtype=np.uint32)
    for t, kt in enumerate(kts):
        dseq[t] = rng.integers(0, 1 << kt, size=m, dtype=np.uint32)
    states = np.zeros((m, 256), dtype=np.uint32)
    cs = np.zeros(m, dtype=np.uint32)
    for t in range(256):
        kt = kts[t]
        cs = ((cs << np.uint32(kt)) | dseq[t]) & mask
    for t in range(256):
        kt = kts[t]
        cs = ((cs << np.uint32(kt)) | dseq[t]) & mask
        states[:, t] = cs
    states_before = states.copy()

    lut = build_lut_f32(16, LUT_CUBIC02)
    refined = _circular_seam_refine(tiles, states, kts, 16, lut, beam_width=16, sweeps=2)
    assert np.array_equal(states, states_before)
    assert refined.shape == states.shape and refined.dtype == np.uint32
    assert np.all(refined < (1 << 16))

    # Rows are independent: chunked full output matches a single-chunk subset call.
    subset = _circular_seam_refine(tiles[:64], states[:64], kts, 16, lut, beam_width=16, sweeps=2)
    assert np.array_equal(refined[:64], subset)

    # Guard: refined cyclic-window cost never exceeds the pre-refinement cost.
    cum_bits = 0
    m_tail = 0
    while m_tail < 256 and cum_bits < 16:
        cum_bits += kts[m_tail]
        m_tail += 1
    k_win = min(256 // 4, max(12, 2 * m_tail))
    window_steps = [t % 256 for t in range(256 - k_win, 256)] + list(range(k_win))
    term_steps = [(k_win + fj) % 256 for fj in range(k_win)]
    steps = window_steps + term_steps

    def _window_cost(st: np.ndarray) -> np.ndarray:
        total = np.zeros(st.shape[0], dtype=np.float32)
        for t in steps:
            total += (lut[st[:, t]] - tiles[:, t]) ** 2
        return total

    old_cost = _window_cost(states_before)
    new_cost = _window_cost(refined)
    assert np.all(new_cost <= old_cost + 1e-4)


def test_issue12_bwrap_omits_missing_data_mount() -> None:
    import importlib.util

    eval_script = Path(__file__).resolve().parents[1] / "eval" / "run_downstream_bench.py"
    spec = importlib.util.spec_from_file_location("run_downstream_bench", eval_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cmd_no_data = mod._build_bwrap_cmd(
        "/usr/bin/bwrap",
        "/tmp/work_test",
        existing_dir_fn=lambda p: p in ("/home", "/root"),
    )
    assert "/data" not in cmd_no_data
    assert "--tmpfs" in cmd_no_data and "/home" in cmd_no_data

    cmd_with_data = mod._build_bwrap_cmd(
        "/usr/bin/bwrap",
        "/tmp/work_test",
        existing_dir_fn=lambda p: p in ("/home", "/root", "/data"),
    )
    idx = cmd_with_data.index("/data")
    assert cmd_with_data[idx - 1] == "--tmpfs"


def test_issue13_dry_run_metadata_only_and_bf16_passthrough_exact(tmp_path: Path, monkeypatch) -> None:
    import json as _json
    import struct as _struct
    from kroq import quant as kroq_quant
    from kroq.format import read_safetensors_header

    rng = np.random.default_rng(13)
    w_lin_f32 = rng.standard_normal((128, 256)).astype(np.float32)
    w_lin_bf16 = (w_lin_f32.view(np.uint32) >> 16).astype("<u2").tobytes()
    exp3d_f32 = rng.standard_normal((4, 32, 32)).astype(np.float32)
    exp3d_bf16 = (exp3d_f32.view(np.uint32) >> 16).astype("<u2").tobytes()
    norm_f32 = np.ones((128,), dtype=np.float32)
    norm_bf16 = (norm_f32.view(np.uint32) >> 16).astype("<u2").tobytes()

    hdr = {
        "layers.0.linear.weight": {"dtype": "BF16", "shape": [128, 256], "data_offsets": [0, len(w_lin_bf16)]},
        "layers.0.mlp.experts.weight": {
            "dtype": "BF16",
            "shape": [4, 32, 32],
            "data_offsets": [len(w_lin_bf16), len(w_lin_bf16) + len(exp3d_bf16)],
        },
        "layers.0.norm.weight": {
            "dtype": "BF16",
            "shape": [128],
            "data_offsets": [len(w_lin_bf16) + len(exp3d_bf16), len(w_lin_bf16) + len(exp3d_bf16) + len(norm_bf16)],
        },
    }
    hdr_bytes = _json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    in_st = tmp_path / "bf16_moe.safetensors"
    with in_st.open("wb") as f:
        f.write(_struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(w_lin_bf16)
        f.write(exp3d_bf16)
        f.write(norm_bf16)

    def _boom(*_a, **_kw):
        raise AssertionError("dry_run must not read tensor payloads")

    monkeypatch.setattr(kroq_quant, "load_safetensors_tensor", _boom)
    monkeypatch.setattr(kroq_quant, "load_safetensors_file", _boom)
    dry = quantize_safetensors_checkpoint(in_st, tmp_path / "never_created", tier="3.0", dry_run=True)
    assert dry["dry_run"] is True
    assert dry["plan"]["mckp_mode"] == "dry_run_metadata_only"
    assert dry["plan"]["linear_layers"] == 1
    assert dry["plan"]["passthrough_tensors"] == 2
    assert dry["plan"]["passthrough_original_bytes"] == len(exp3d_bf16) + len(norm_bf16)
    assert not (tmp_path / "never_created").exists()

    monkeypatch.undo()
    out_dir = tmp_path / "out_bf16_moe"
    quantize_safetensors_checkpoint(in_st, out_dir, tier="3.0", dry_run=False, verify_0ulp=True)
    out_st = out_dir / "model.safetensors"
    out_meta, out_off = read_safetensors_header(out_st)
    assert out_meta["layers.0.mlp.experts.weight"]["dtype"] == "BF16"
    assert out_meta["layers.0.norm.weight"]["dtype"] == "BF16"
    with out_st.open("rb") as f:
        s0, e0 = out_meta["layers.0.mlp.experts.weight"]["data_offsets"]
        f.seek(out_off + s0)
        assert f.read(e0 - s0) == exp3d_bf16
        s1, e1 = out_meta["layers.0.norm.weight"]["data_offsets"]
        f.seek(out_off + s1)
        assert f.read(e1 - s1) == norm_bf16


def test_progress_bar_stderr_only_and_silent_by_default(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(7)
    raw_st = tmp_path / "raw_prog.safetensors"
    save_file(
        {
            "model.embed_tokens.weight": rng.standard_normal((256, 128)).astype(np.float32) * 0.02,
            "model.layers.0.mlp.down_proj.weight": rng.standard_normal((128, 128)).astype(np.float32) * 0.04,
        },
        str(raw_st),
    )

    man = quantize_safetensors_checkpoint(
        raw_st, tmp_path / "out_prog", tier="3.0", zipf_mckp=True, progress=True
    )
    captured = capsys.readouterr()
    assert captured.out == ""  # bar + phase lines go to stderr only
    assert "100%" in captured.err
    assert "elapsed" in captured.err and "eta" in captured.err
    assert "allocating rates" in captured.err
    assert "writing model.safetensors" in captured.err
    assert "verifying 0-ULP" in captured.err
    assert man["verify"]["roundtrip_0ulp"] is True

    # Default (progress=False): completely silent, same result.
    quantize_safetensors_checkpoint(raw_st, tmp_path / "out_quiet", tier="3.0", zipf_mckp=True)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""

    # CLI: --progress + --json keeps stdout pure JSON, bar stays on stderr.
    out_cli = tmp_path / "out_cli_prog"
    assert quant_main(
        ["--synthetic-smoke", "--tier", "iso-zipf", "--progress", "--json", "--output", str(out_cli)]
    ) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["verify"]["roundtrip_0ulp"] is True
    assert "100%" in captured.err


def test_progress_bar_eta_smoothing_fake_clock(capsys, monkeypatch) -> None:
    import kroq.quant as quant_mod

    clock = [0.0]
    monkeypatch.setattr(quant_mod.time, "perf_counter", lambda: clock[0])
    bar = quant_mod._ProgressBar(1000, width=10)
    last = capsys.readouterr().err.split("\r")[-1]
    assert "elapsed 0:00:00" in last and "eta --:--" in last

    clock[0] = 10.0
    bar.advance(100, "layer0")  # first advance: still warming up
    last = capsys.readouterr().err.split("\r")[-1]
    assert "elapsed 0:00:10" in last and "eta --:--" in last

    clock[0] = 30.0
    bar.advance(100, "layer1")  # 2 advances: window rate 200/30s -> eta 120s
    last = capsys.readouterr().err.split("\r")[-1]
    assert "elapsed 0:00:30" in last and "eta 0:02:00" in last

    clock[0] = 1000.0
    bar.advance(100, "layer2")  # earlier samples fall out of the 600s window
    last = capsys.readouterr().err.split("\r")[-1]
    assert "eta --:--" in last

    clock[0] = 1010.0
    bar.advance(700, "layer3")  # complete: eta is zero
    last = capsys.readouterr().err.split("\r")[-1]
    assert "100%" in last and "eta 0:00:00" in last
    bar.close()
