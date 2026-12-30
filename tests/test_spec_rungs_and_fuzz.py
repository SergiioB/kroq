# SPDX-License-Identifier: Apache-2.0
"""Spec-grid round-trip coverage (all 1/8 & 1/16 rungs, B=16/18), out-of-spec rejection,
deterministic fuzz fail-closed checks, and golden `tile3` packed-word decode tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kroq.codec import (
    pack_tile_n16,
    pack_tiles_n16,
    unpack_batch_n16,
    unpack_tile_n16,
)
from kroq.format import (
    CB_TRELLIS_B16,
    CB_TRELLIS_B18,
    COMPAT_MAGIC_XEV4,
    COMPAT_MAGIC_XEZ4,
    EXT_MAX_N16,
    FLAG_HAS_G_SCALE,
    FLAG_USE_H128_OUT,
    FORBIDDEN_MAGIC_4VEX,
    MAGIC_KRQ1,
    MAGIC_KRZ1,
    MIN_N16,
    TILE_LEN,
    WIRE_VER,
    bpw_to_n16,
    build_header,
    build_zipf_header,
    end_bit_at_n16,
    pack_wire_descriptor,
    parse_header,
    parse_zipf_header,
    unpack_wire_descriptor,
    validate_n16,
)
from kroq.verify_cli import verify_golden_vectors

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = REPO_ROOT / "csrc" / "golden_vectors.json"

ALL_EIGHTH_RUNGS = list(range(24, 97, 2))
OUT_OF_SPEC_N16 = list(range(16, 24)) + list(range(97, 129))


def _raw_linear_header(
    *,
    n_out: int = 128,
    k_in: int = 256,
    n_pad: int = 128,
    k_pad: int = 256,
    state_bits: int = 16,
    n16: int = 48,
    flags: int = 0,
    desc: int | None = None,
) -> np.ndarray:
    if desc is None:
        desc = pack_wire_descriptor(CB_TRELLIS_B16, n16) if 24 <= n16 <= 87 else 0xFF
    merged = (int(flags) & 0xFFFF) | ((int(desc) & 0xFF) << 16)
    return np.array(
        [
            MAGIC_KRQ1,
            WIRE_VER,
            n_out,
            k_in,
            n_pad,
            k_pad,
            state_bits,
            n16 // 16,
            n16 % 16,
            merged,
            n16,
            (n_pad * k_pad) // TILE_LEN,
        ],
        dtype=np.uint32,
    )


def test_all_37_eighth_bpw_rungs_present() -> None:
    # 1/8 bpw grid over the full normative [1.5000..6.0000] range: 37 rungs.
    assert len(ALL_EIGHTH_RUNGS) == 37
    assert ALL_EIGHTH_RUNGS[0] == 24 and ALL_EIGHTH_RUNGS[-1] == 96
    assert all(n16 % 2 == 0 for n16 in ALL_EIGHTH_RUNGS)
    assert MIN_N16 == 24 and EXT_MAX_N16 == 96


@pytest.mark.parametrize("state_bits", [16, 18])
@pytest.mark.parametrize("n16", ALL_EIGHTH_RUNGS)
def test_all_37_eighth_bpw_rungs_roundtrip_b16_and_b18(n16: int, state_bits: int) -> None:
    rng = np.random.default_rng(20261230 + n16 * 3 + state_bits)
    tiles = rng.integers(0, 65536, size=(4, n16), dtype=np.uint16)
    unp = unpack_batch_n16(tiles, state_bits=state_bits, n16=n16)
    assert unp["states"].shape == (4, 256)
    assert int(unp["states"].max()) < (1 << state_bits)
    assert np.all(unp["i8_3600"] >= -127) and np.all(unp["i8_3600"] <= 127)
    assert np.all(np.isfinite(unp["f32"]))
    rt = pack_tiles_n16(unp["states"], n16)
    assert np.array_equal(rt, tiles)

    unp0 = unpack_tile_n16(tiles[0], state_bits=state_bits, n16=n16)
    assert np.array_equal(unp0["states"], unp["states"][0])
    assert np.array_equal(pack_tile_n16(unp0["states"], n16), tiles[0])


@pytest.mark.parametrize("state_bits", [16, 18])
def test_all_73_sixteenth_bpw_rates_roundtrip_b16_and_b18(state_bits: int) -> None:
    rng = np.random.default_rng(0x517 + state_bits)
    for n16 in range(24, 97):
        tiles = rng.integers(0, 65536, size=(2, n16), dtype=np.uint16)
        unp = unpack_batch_n16(tiles, state_bits=state_bits, n16=n16)
        rt = pack_tiles_n16(unp["states"], n16)
        assert np.array_equal(rt, tiles), f"roundtrip mismatch at n16={n16} B={state_bits}"


@pytest.mark.parametrize("state_bits", [16, 18])
def test_extended_n16_81_to_96_header_descriptor_and_roundtrip(state_bits: int) -> None:
    expected_cb = CB_TRELLIS_B18 if state_bits == 18 else CB_TRELLIS_B16
    for n16 in range(81, 97):
        raw = build_header(
            256,
            2048,
            256,
            2048,
            state_bits,
            n16,
            flags=FLAG_USE_H128_OUT | FLAG_HAS_G_SCALE,
        )
        hdr = parse_header(raw, allow_legacy_compat=False)
        assert hdr.n_sixteenths == n16
        assert hdr.bpw == n16 / 16.0
        assert hdr.state_bits == state_bits
        assert hdr.words_per_tile == n16
        desc = (int(raw[9]) >> 16) & 0xFF
        if n16 >= 88:
            assert desc == 0xFF  # extended sentinel; codebook inferred from state_bits
            assert hdr.codebook_id == expected_cb
        else:
            cb, n16_u = unpack_wire_descriptor(desc)
            assert n16_u == n16
            assert cb == expected_cb

        rng = np.random.default_rng(n16 * 17 + state_bits)
        pw = rng.integers(0, 65536, size=(1, n16), dtype=np.uint16)
        unp = unpack_batch_n16(pw, state_bits=state_bits, n16=n16)
        assert np.array_equal(pack_tiles_n16(unp["states"], n16), pw)


def test_out_of_spec_bpw_below_1_5_and_above_6_0_rejected() -> None:
    for bpw in (1.0, 1.125, 1.25, 1.375, 6.125, 6.25, 6.375, 6.5, 7.0, 8.0):
        with pytest.raises(ValueError):
            bpw_to_n16(bpw, snap_eighth=True)
    for n16 in OUT_OF_SPEC_N16:
        with pytest.raises(ValueError):
            bpw_to_n16(n16 / 16.0, snap_eighth=False)
        if n16 % 2 == 0:
            with pytest.raises(ValueError):
                bpw_to_n16(n16 / 16.0, snap_eighth=True)
    assert bpw_to_n16(1.5) == 24
    assert bpw_to_n16(6.0) == 96
    assert bpw_to_n16(6.0, snap_eighth=False) == 96


@pytest.mark.parametrize("n16", OUT_OF_SPEC_N16)
def test_out_of_spec_n16_rejected_by_all_codecs_and_headers(n16: int) -> None:
    assert not (MIN_N16 <= n16 <= EXT_MAX_N16)
    with pytest.raises(ValueError):
        validate_n16(n16)
    with pytest.raises(ValueError):
        build_header(128, 256, 128, 256, 16, n16)
    with pytest.raises(ValueError):
        pack_tile_n16(np.zeros(256, dtype=np.uint32), n16)
    with pytest.raises(ValueError):
        unpack_tile_n16(np.zeros(n16, dtype=np.uint16), 16, n16)
    raw = _raw_linear_header(n16=n16)
    with pytest.raises(ValueError):
        parse_header(raw, allow_legacy_compat=True)


def test_invalid_n_pad_with_use_h128_out_rejected() -> None:
    flags = FLAG_USE_H128_OUT | FLAG_HAS_G_SCALE
    for bad_n_pad in (127, 129, 144):
        with pytest.raises(ValueError, match="n_pad"):
            build_header(64, 256, bad_n_pad, 256, 16, 48, flags=flags)
    with pytest.raises(ValueError, match="n_pad"):
        build_header(64, 256, 130, 256, 16, 48)

    base = build_header(64, 256, 128, 256, 16, 48, flags=flags).copy()
    for bad_n_pad in (127, 129, 144):
        bad = base.copy()
        bad[4] = bad_n_pad
        with pytest.raises(ValueError, match="n_pad"):
            parse_header(bad, allow_legacy_compat=False)

    hdr = parse_header(base, allow_legacy_compat=False)
    assert hdr.n_pad == 128

    # n_pad=144 is aligned to H_16 but not H_128: accepted without bit 3, rejected with bit 3.
    no_flag = base.copy()
    no_flag[9] = int(base[9]) & ~FLAG_USE_H128_OUT
    no_flag[4] = 144
    no_flag[11] = (144 * 256) // 256
    hdr_h16 = parse_header(no_flag, allow_legacy_compat=False)
    assert hdr_h16.n_pad == 144
    with_flag = no_flag.copy()
    with_flag[9] = int(no_flag[9]) | FLAG_USE_H128_OUT
    with pytest.raises(ValueError, match="n_pad"):
        parse_header(with_flag, allow_legacy_compat=False)

    # Even without USE_H128_OUT, n_pad must be a multiple of 16.
    not_16 = no_flag.copy()
    not_16[4] = 130
    with pytest.raises(ValueError, match="n_pad"):
        parse_header(not_16, allow_legacy_compat=False)


def test_bad_magic_rejected_for_krq1_and_krz1_headers() -> None:
    hdr = build_header(128, 256, 128, 256, 16, 48)
    for magic in (0, 0xDEADBEEF, 0x3151524C):
        bad = hdr.copy()
        bad[0] = magic
        with pytest.raises(ValueError, match="magic"):
            parse_header(bad, allow_legacy_compat=True)

    zh = build_zipf_header(512, 256, 256, 4, 16, 0, 65536, 512)
    for magic in (0, 0xDEADBEEF, 0x315A524C):
        bad = zh.copy()
        bad[0] = magic
        with pytest.raises(ValueError, match="magic"):
            parse_zipf_header(bad, allow_legacy_compat=True)


def test_deterministic_fuzz_headers_fail_closed() -> None:
    rng = np.random.default_rng(0xC0FFEE)
    valid_magics = {
        MAGIC_KRQ1,
        MAGIC_KRZ1,
        COMPAT_MAGIC_XEV4,
        COMPAT_MAGIC_XEZ4,
        FORBIDDEN_MAGIC_4VEX,
    }

    # Arbitrary wrong-length headers (including truncated / empty) must raise ValueError, never IndexError.
    for shape in range(0, 25):
        if shape == 12:
            continue
        junk = rng.integers(0, 1 << 32, size=shape, dtype=np.uint32)
        with pytest.raises(ValueError):
            parse_header(junk, allow_legacy_compat=True)
        with pytest.raises(ValueError):
            parse_zipf_header(junk, allow_legacy_compat=True)

    base = build_header(256, 2048, 256, 2048, 16, 96, flags=FLAG_USE_H128_OUT)
    for i in range(120):
        arr = base.copy()
        field = i % 6
        if field == 0:
            m = int(rng.integers(1, 1 << 32))
            while m in valid_magics:
                m = int(rng.integers(1, 1 << 32))
            arr[0] = m
        elif field == 1:
            arr[1] = int(rng.integers(2, 1000))
        elif field == 2:
            arr[4] = 129 + 16 * (i % 5)  # misaligned for 16 or for H_128
        elif field == 3:
            arr[6] = int([0, 1, 15, 17, 19][i % 5])
        elif field == 4:
            arr[10] = int(arr[10]) + int(rng.integers(1, 100))
        else:
            arr[11] = int(arr[11]) + int(rng.integers(1, 100))
        with pytest.raises(ValueError):
            parse_header(arr, allow_legacy_compat=True)

    zbase = build_zipf_header(512, 256, 256, 4, 16, 0, 65536, 512)
    for i in range(80):
        arr = zbase.copy()
        field = i % 7
        if field == 0:
            m = int(rng.integers(1, 1 << 32))
            while m in valid_magics:
                m = int(rng.integers(1, 1 << 32))
            arr[0] = m
        elif field == 1:
            arr[1] = int(rng.integers(2, 1000))
        elif field == 2:
            arr[5] = int([0, 65, 100][i % 3])  # num_tiers out of [1..64]
        elif field == 3:
            arr[6] = int([0, 15, 17, 19][i % 4])
        elif field == 4:
            arr[8] = 128  # tile_len != 256
        elif field == 5:
            arr[10] = int(arr[10]) + int(rng.integers(1, 100))
        else:
            arr[2] = 0  # vocab_rows <= 0
        with pytest.raises(ValueError):
            parse_zipf_header(arr, allow_legacy_compat=True)


def test_golden_tile3_packed_words_decode_to_golden_states_and_lut() -> None:
    gv = json.loads(GOLDEN_PATH.read_text())
    verified_states = 0
    for rung_name, rung in gv["rungs"].items():
        n16 = int(rung["ka"]) * 16 + (8 if int(rung["frac"]) else 0)
        for variant_name, variant in rung["variants"].items():
            sb = int(variant["state_bits"])
            prefix = np.frombuffer(
                bytes.fromhex(variant["tile3_packed_hex_prefix16"]), dtype="<u2"
            )
            pw = np.zeros((1, n16), dtype=np.uint16)
            pw[0, : prefix.size] = prefix
            unp = unpack_batch_n16(pw, state_bits=sb, n16=n16)
            for t, exp_state in enumerate(variant["tile3_first8_states"]):
                end_bit = end_bit_at_n16(n16, t)
                if end_bit - sb >= 0 and end_bit <= prefix.size * 16:
                    got = int(unp["states"][0, t])
                    assert got == int(exp_state), (
                        f"{rung_name}/{variant_name} tile3 state {t}: {got} != {exp_state}"
                    )
                    assert f"0x{int(unp['f16bits'][0, t]):04X}" == variant["tile3_first8_f16_hex"][t]
                    assert int(unp["i8_3600"][0, t]) == int(variant["tile3_first8_i8_3600"][t])
                    verified_states += 1

    assert verified_states == 45
    rep = verify_golden_vectors(GOLDEN_PATH)
    assert rep["status"] == "PASS"
    assert rep["golden_tile3_states_verified"] == verified_states
