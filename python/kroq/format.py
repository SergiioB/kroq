# SPDX-License-Identifier: Apache-2.0
"""Normative KroQ v1.0 wire format, Bresenham 1/8 & 1/16 grid, and safetensors header tools."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Canonical KroQ v1.0 wire magics (little-endian ASCII FourCC)
MAGIC_KRQ1 = 0x3151524B  # "KRQ1"
MAGIC_KRZ1 = 0x315A524B  # "KRZ1"
WIRE_VER = 1

# Forbidden magic (explicitly rejected fail-closed even with allow_legacy_compat=True)
FORBIDDEN_MAGIC_4VEX = 0x34564558  # byte-swapped "4VEX"

# Optional legacy compatibility magics (read-only compat)
COMPAT_MAGIC_XEV4 = 0x58455634  # "XEV4"
COMPAT_MAGIC_XEZ4 = 0x58455A34  # "XEZ4"
COMPAT_WIRE_VER_V4 = 4
COMPAT_WIRE_VER_V4P1 = 41

HEADER_LEN = 12
TILE_LEN = 256
NVME_PAGE_BYTES = 4096
ZIPF_BLOCK_ROWS = 64

MIN_N16 = 24  # 1.5000 bpw
STD_MAX_N16 = 80  # 5.0000 bpw
EXT_MAX_N16 = 96  # 6.0000 bpw

# Codebook IDs in 1-byte wire descriptor (flags[23:16])
CB_3INST_LEGACY = 0
CB_TRELLIS_B16 = 1
CB_TRELLIS_B18 = 2
CB_PAIR_ALULIGHT = 3

# KRQ1 linear flags (canonical bits 0..11)
FLAG_USED_FP16_SQ = 1 << 0       # 0x0001
FLAG_HAS_S_ROW = 1 << 1          # 0x0002
FLAG_HAS_DEAD_ROWS = 1 << 2      # 0x0004
FLAG_HAS_DEAD_ROW = FLAG_HAS_DEAD_ROWS  # backwards-compat alias
FLAG_USE_H128_OUT = 1 << 3       # 0x0008
FLAG_HAS_G_SCALE = 1 << 4        # 0x0010
FLAG_MOE_4K_SLAB = 1 << 5        # 0x0020
FLAG_ZEROSLM_3600 = 1 << 6       # 0x0040
FLAG_LEVER_F_OPT = 1 << 7        # 0x0080
FLAG_A8_BIAS_CAL = 1 << 8        # 0x0100
FLAG_MOE_ROUTER_MCKP = 1 << 9    # 0x0200
FLAG_SUH_IS_FP16 = 1 << 10       # 0x0400
FLAG_FRAC_BRESENHAM = 1 << 11    # 0x0800
FLAG_SUH_FP16_MASK = FLAG_USED_FP16_SQ | FLAG_SUH_IS_FP16

# KRZ1 Zipf flags (wire_ver = 1)
ZFLAG_BIT1_SUH = 1 << 0          # 0x01
ZFLAG_TIED_EMBED_LMH = 1 << 1    # 0x02
ZFLAG_ZEROSLM_3600 = 1 << 2      # 0x04
ZFLAG_ROW_TIER_NIBBLE4 = 1 << 3  # 0x08
ZFLAG_HAS_ROW_OFFSET = 1 << 4    # 0x10
KRZ1_FLAG_REAL_TRELLIS = 1 << 5  # 0x20: circular XeTrellis-v4 cubic_warp states
ZFLAG_REAL_TRELLIS = KRZ1_FLAG_REAL_TRELLIS

TIERS: Dict[str, Dict[str, Any]] = {
    "4.0": {
        "bpw": 4.0,
        "n16": 64,
        "state_bits": 16,
        "hadamard": 128,
        "zipf_mckp": False,
        "moe_4k_slab": False,
        "summary": "Reference quality (near-BF16, coding/reasoning flagship)",
    },
    "3.5": {
        "bpw": 3.5,
        "n16": 56,
        "state_bits": 16,
        "hadamard": 128,
        "zipf_mckp": False,
        "moe_4k_slab": False,
        "summary": "High-accuracy sweet spot when 4.0 bpw slightly exceeds VRAM",
    },
    "3.0": {
        "bpw": 3.0,
        "n16": 48,
        "state_bits": 16,
        "hadamard": 128,
        "zipf_mckp": False,
        "moe_4k_slab": False,
        "summary": "Best quality-per-byte daily driver (6/6 domain wins at ~3.01 bpw)",
    },
    "2.5": {
        "bpw": 2.5,
        "n16": 40,
        "state_bits": 16,
        "hadamard": 128,
        "zipf_mckp": True,
        "moe_4k_slab": False,
        "summary": "VRAM-constrained dense / large-context fit with Zipf-MCKP",
    },
    "2.0": {
        "bpw": 2.0,
        "n16": 32,
        "state_bits": 16,
        "hadamard": 128,
        "zipf_mckp": True,
        "moe_4k_slab": False,
        "summary": "Ultra-compact extreme fit (post-heal mandatory: -16.1% KL)",
    },
    "iso-zipf": {
        "bpw": 3.0,
        "n16": 48,
        "state_bits": 16,
        "hadamard": 128,
        "zipf_mckp": True,
        "zipf_avg_bpw": 5.0,
        "moe_4k_slab": False,
        "summary": "Iso-byte Zipf-MCKP vocab compression reinvested into linear layers via 1/8 bpw MCKP",
    },
    "moe-4k": {
        "bpw": 3.0,
        "n16": 48,
        "state_bits": 16,
        "hadamard": 128,
        "zipf_mckp": False,
        "moe_4k_slab": True,
        "summary": "MoE 4 KiB O_DIRECT NVMe io_uring slab separation (0 B pad waste across 57 rates)",
    },
}


def validate_n16(n16: int) -> int:
    n16 = int(n16)
    if n16 < MIN_N16 or n16 > EXT_MAX_N16:
        raise ValueError(f"Invalid n16={n16}: must be in [{MIN_N16}..{EXT_MAX_N16}] (1.5000..6.0000 bpw)")
    return n16


def bpw_to_n16(bpw: float, snap_eighth: bool = True) -> int:
    if snap_eighth:
        n8 = int(round(bpw * 8.0))
        return validate_n16(n8 * 2)
    return validate_n16(int(round(bpw * 16.0)))


def bresenham_dextra(p: int, j: int) -> int:
    return (((j + 1) * p) // 16) - ((j * p) // 16)


def bresenham_mask16(p: int) -> int:
    pp = int(p) & 15
    mask = 0
    for j in range(16):
        if bresenham_dextra(pp, j):
            mask |= 1 << j
    return mask


def step_bits_n16(n16: int, t: int) -> int:
    ka = n16 // 16
    p = n16 % 16
    return ka + bresenham_dextra(p, t & 15)


def total_bits_n16(n16: int) -> int:
    return 16 * validate_n16(n16)


def total_words_n16(n16: int) -> int:
    return validate_n16(n16)


def end_bit_at_n16(n16: int, t: int) -> int:
    ka = n16 // 16
    p = n16 % 16
    return (t + 1) * ka + (t >> 4) * p + (((t & 15) + 1) * p) // 16


def pack_wire_descriptor(codebook_id: int, n16: int) -> int:
    if not (0 <= codebook_id <= 3):
        raise ValueError(f"Invalid codebook_id={codebook_id}")
    if not (24 <= n16 <= 87):
        raise ValueError(f"n16={n16} outside 1-byte descriptor range [24..87]")
    return (codebook_id & 0x03) | ((n16 - 24) << 2)


def unpack_wire_descriptor(desc_byte: int) -> Tuple[int, int]:
    b = int(desc_byte) & 0xFF
    return (b & 0x03), 24 + (b >> 2)


@dataclass(frozen=True)
class KroqHeader:
    magic: int
    wire_ver: int
    n_out: int
    k_in: int
    n_pad: int
    k_pad: int
    state_bits: int
    ka: int
    p_sixteenths: int
    n_sixteenths: int
    flags: int
    words_per_tile: int
    n_tiles: int
    codebook_id: int
    is_legacy_compat: bool = False

    @property
    def bpw(self) -> float:
        return self.n_sixteenths / 16.0

    @property
    def magic_str(self) -> str:
        if self.magic == MAGIC_KRQ1:
            return "KRQ1"
        if self.magic == COMPAT_MAGIC_XEV4:
            return "XEV4"
        return f"0x{self.magic:08X}"

    @property
    def payload_bytes(self) -> int:
        return self.n_tiles * self.words_per_tile * 2

    @property
    def suh_is_fp16(self) -> bool:
        return flags_suh_is_fp16(self.flags)


@dataclass(frozen=True)
class KroqZipfHeader:
    magic: int
    wire_ver: int
    vocab_rows: int
    k_in: int
    k_pad: int
    num_tiers: int
    state_bits: int
    z_flags: int
    tile_len: int
    total_payload_bytes: int
    total_tiles: int
    is_legacy_compat: bool = False

    @property
    def magic_str(self) -> str:
        if self.magic == MAGIC_KRZ1:
            return "KRZ1"
        if self.magic == COMPAT_MAGIC_XEZ4:
            return "XEZ4"
        return f"0x{self.magic:08X}"


def build_header(
    n_out: int,
    k_in: int,
    n_pad: int,
    k_pad: int,
    state_bits: int,
    n16: int,
    flags: int = 0,
    codebook_id: Optional[int] = None,
) -> np.ndarray:
    validate_n16(n16)
    if state_bits not in (16, 18):
        raise ValueError(f"Invalid state_bits={state_bits}; must be 16 or 18")
    if n_out <= 0 or k_in <= 0 or n_pad < n_out or k_pad < k_in:
        raise ValueError(f"Invalid dims ({n_out},{k_in}) pad ({n_pad},{k_pad})")
    if n_pad % 16 != 0:
        raise ValueError(f"Fail-closed: n_pad={n_pad} must be a multiple of 16")
    if (int(flags) & FLAG_USE_H128_OUT) and (n_pad % 128) != 0:
        raise ValueError(f"Fail-closed: n_pad={n_pad} must be a multiple of 128 when FLAG_USE_H128_OUT is set")
    if k_pad % TILE_LEN != 0:
        raise ValueError(f"k_pad={k_pad} must be a multiple of {TILE_LEN}")
    n_tiles = (n_pad * k_pad) // TILE_LEN
    if codebook_id is None:
        codebook_id = CB_TRELLIS_B18 if state_bits == 18 else CB_TRELLIS_B16
    desc = pack_wire_descriptor(codebook_id, n16) if 24 <= n16 <= 87 else 0xFF
    merged_flags = (int(flags) & 0xFFFF) | ((desc & 0xFF) << 16)
    return np.array(
        [
            MAGIC_KRQ1,
            WIRE_VER,
            int(n_out),
            int(k_in),
            int(n_pad),
            int(k_pad),
            int(state_bits),
            int(n16 // 16),
            int(n16 % 16),
            merged_flags,
            int(n16),
            int(n_tiles),
        ],
        dtype=np.uint32,
    )


def parse_header(raw: Any, allow_legacy_compat: bool = True) -> KroqHeader:
    arr = np.asarray(raw, dtype=np.uint32).reshape(-1)
    if arr.shape[0] != HEADER_LEN:
        raise ValueError(f"Fail-closed: header len {arr.shape[0]} != {HEADER_LEN}")
    magic = int(arr[0])
    wire_ver = int(arr[1])
    is_compat = False

    if magic == FORBIDDEN_MAGIC_4VEX:
        raise ValueError("Fail-closed: forbidden magic 0x34564558 ('4VEX')")

    if magic == MAGIC_KRQ1:
        if wire_ver != WIRE_VER:
            raise ValueError(f"Fail-closed: unsupported KRQ1 wire_ver={wire_ver}")
        p16 = int(arr[8])
        if not (0 <= p16 <= 15):
            raise ValueError(f"Fail-closed: invalid p_sixteenths={p16}")
        if (int(arr[9]) >> 24) != 0:
            raise ValueError(f"Fail-closed: non-zero reserved KRQ1 flag bits [31:24] in 0x{int(arr[9]):08X}")
    elif allow_legacy_compat and magic == COMPAT_MAGIC_XEV4:
        is_compat = True
        if wire_ver == COMPAT_WIRE_VER_V4:
            if int(arr[8]) not in (0, 1):
                raise ValueError(f"Fail-closed: invalid XEV4 v4 frac={int(arr[8])}")
            p16 = int(arr[8]) * 8
        elif wire_ver == COMPAT_WIRE_VER_V4P1:
            p16 = int(arr[8])
            if not (0 <= p16 <= 15):
                raise ValueError(f"Fail-closed: invalid XEV4 v4.1 p_sixteenths={p16}")
        else:
            raise ValueError(f"Fail-closed: unsupported XEV4 wire_ver={wire_ver}")
    else:
        raise ValueError(f"Fail-closed: bad header magic 0x{magic:08X}")

    n_out, k_in, n_pad, k_pad = int(arr[2]), int(arr[3]), int(arr[4]), int(arr[5])
    state_bits, ka, flags, words_per_tile, n_tiles = (
        int(arr[6]),
        int(arr[7]),
        int(arr[9]),
        int(arr[10]),
        int(arr[11]),
    )
    if state_bits not in (16, 18):
        raise ValueError(f"Fail-closed: invalid state_bits={state_bits}")
    n16 = validate_n16(ka * 16 + p16)
    if n_out <= 0 or k_in <= 0 or n_pad < n_out or k_pad < k_in or (k_pad % TILE_LEN) != 0:
        raise ValueError(f"Fail-closed: invalid dims ({n_out},{k_in}) pad ({n_pad},{k_pad})")
    if (n_pad % 16) != 0:
        raise ValueError(f"Fail-closed: n_pad={n_pad} is not aligned to 16")
    if (flags & FLAG_USE_H128_OUT) and (n_pad % 128) != 0:
        raise ValueError(
            f"Fail-closed: n_pad={n_pad} is not aligned to H_128 output block when FLAG_USE_H128_OUT is set"
        )
    if words_per_tile != n16:
        raise ValueError(f"Fail-closed: words_per_tile={words_per_tile} != n16={n16}")
    expect_tiles = (n_pad * k_pad) // TILE_LEN
    if n_tiles != expect_tiles:
        raise ValueError(f"Fail-closed: n_tiles={n_tiles} != expected={expect_tiles}")

    if magic == MAGIC_KRQ1 or wire_ver == COMPAT_WIRE_VER_V4P1:
        desc = (flags >> 16) & 0xFF
        if 24 <= n16 <= 87:
            cb_id, n16_u = unpack_wire_descriptor(desc)
            if n16_u != n16:
                raise ValueError(f"Fail-closed: descriptor n16={n16_u} != header n16={n16}")
        else:
            if desc != 0xFF:
                raise ValueError(f"Fail-closed: expected 0xFF extended sentinel, got 0x{desc:02X}")
            cb_id = CB_TRELLIS_B18 if state_bits == 18 else CB_TRELLIS_B16
    else:
        cb_id = CB_TRELLIS_B18 if state_bits == 18 else CB_TRELLIS_B16

    return KroqHeader(
        magic=magic,
        wire_ver=wire_ver,
        n_out=n_out,
        k_in=k_in,
        n_pad=n_pad,
        k_pad=k_pad,
        state_bits=state_bits,
        ka=ka,
        p_sixteenths=p16,
        n_sixteenths=n16,
        flags=flags,
        words_per_tile=words_per_tile,
        n_tiles=n_tiles,
        codebook_id=cb_id,
        is_legacy_compat=is_compat,
    )


def build_zipf_header(
    vocab_rows: int,
    k_in: int,
    k_pad: int,
    num_tiers: int,
    state_bits: int,
    z_flags: int,
    total_payload_bytes: int,
    total_tiles: int,
) -> np.ndarray:
    if vocab_rows <= 0 or k_in <= 0 or k_pad < k_in or k_pad % TILE_LEN != 0:
        raise ValueError(f"Invalid Zipf dims ({vocab_rows}, {k_in}, pad={k_pad})")
    if not (1 <= num_tiers <= 64):
        raise ValueError(f"Invalid num_tiers={num_tiers}")
    if (int(z_flags) & ZFLAG_ROW_TIER_NIBBLE4) and num_tiers > 16:
        raise ValueError(f"Invalid KRZ1 nibble4 row_tier with num_tiers={num_tiers} > 16")
    if state_bits not in (16, 18):
        raise ValueError(f"Invalid state_bits={state_bits}")
    expect_tiles = (vocab_rows * k_pad) // TILE_LEN
    if total_tiles != expect_tiles:
        raise ValueError(f"total_tiles={total_tiles} != expected={expect_tiles}")
    return np.array(
        [
            MAGIC_KRZ1,
            WIRE_VER,
            int(vocab_rows),
            int(k_in),
            int(k_pad),
            int(num_tiers),
            int(state_bits),
            int(z_flags),
            TILE_LEN,
            int(total_payload_bytes & 0xFFFFFFFF),
            int(total_tiles),
            int((total_payload_bytes >> 32) & 0xFFFFFFFF),
        ],
        dtype=np.uint32,
    )


def parse_zipf_header(raw: Any, allow_legacy_compat: bool = True) -> KroqZipfHeader:
    arr = np.asarray(raw, dtype=np.uint32).reshape(-1)
    if arr.shape[0] != HEADER_LEN:
        raise ValueError(f"Fail-closed: Zipf header len {arr.shape[0]} != {HEADER_LEN}")
    magic = int(arr[0])
    wire_ver = int(arr[1])
    is_compat = False
    if magic == FORBIDDEN_MAGIC_4VEX:
        raise ValueError("Fail-closed: forbidden magic 0x34564558 ('4VEX')")
    if magic == MAGIC_KRZ1:
        if wire_ver != WIRE_VER:
            raise ValueError(f"Fail-closed: unsupported KRZ1 wire_ver={wire_ver}")
    elif allow_legacy_compat and magic == COMPAT_MAGIC_XEZ4:
        is_compat = True
        if wire_ver != COMPAT_WIRE_VER_V4P1:
            raise ValueError(f"Fail-closed: unsupported XEZ4 wire_ver={wire_ver}")
    else:
        raise ValueError(f"Fail-closed: bad Zipf magic 0x{magic:08X}")

    vocab_rows, k_in, k_pad, num_tiers, state_bits, z_flags, tile_len = (
        int(arr[2]),
        int(arr[3]),
        int(arr[4]),
        int(arr[5]),
        int(arr[6]),
        int(arr[7]),
        int(arr[8]),
    )
    total_payload_bytes = int(arr[9]) | (int(arr[11]) << 32)
    total_tiles = int(arr[10])
    if vocab_rows <= 0 or k_in <= 0 or k_pad < k_in or k_pad % TILE_LEN != 0:
        raise ValueError("Fail-closed: invalid Zipf dims")
    if not (1 <= num_tiers <= 64):
        raise ValueError(f"Fail-closed: invalid Zipf num_tiers={num_tiers}")
    if (z_flags & ZFLAG_ROW_TIER_NIBBLE4) and num_tiers > 16:
        raise ValueError(f"Fail-closed: Zipf nibble4 requires num_tiers <= 16, got {num_tiers}")
    if state_bits not in (16, 18):
        raise ValueError(f"Fail-closed: invalid Zipf state_bits={state_bits}")
    if tile_len != TILE_LEN:
        raise ValueError(f"Fail-closed: Zipf tile_len={tile_len} != {TILE_LEN}")
    if total_tiles != (vocab_rows * k_pad) // TILE_LEN:
        raise ValueError("Fail-closed: Zipf total_tiles mismatch")
    return KroqZipfHeader(
        magic=magic,
        wire_ver=wire_ver,
        vocab_rows=vocab_rows,
        k_in=k_in,
        k_pad=k_pad,
        num_tiers=num_tiers,
        state_bits=state_bits,
        z_flags=z_flags,
        tile_len=tile_len,
        total_payload_bytes=total_payload_bytes,
        total_tiles=total_tiles,
        is_legacy_compat=is_compat,
    )


def flags_suh_is_fp16(flags: int) -> bool:
    """Return True when KRQ1 flags select FP16 suh (USED_FP16_SQ | SUH_IS_FP16), else bit-1 packed."""
    return (int(flags) & FLAG_SUH_FP16_MASK) != 0


def zipf_num_blocks(vocab_rows: int) -> int:
    """Return ceil(vocab_rows / 64) for KRZ1 row_tier_block_prefix (block_size = 64)."""
    v = int(vocab_rows)
    if v <= 0:
        return 0
    return (v + ZIPF_BLOCK_ROWS - 1) // ZIPF_BLOCK_ROWS


def validate_zipf_tier_offsets(tier_offsets: Any, num_tiers: int, vocab_rows: int) -> np.ndarray:
    """Validate canonical KRZ1 tier_offsets: uint32[num_tiers + 1] monotonic cumulative ROW offsets."""
    arr = np.asarray(tier_offsets)
    if arr.dtype != np.uint32:
        raise ValueError(f"Fail-closed: KRZ1 tier_offsets dtype {arr.dtype} != uint32 (cumulative row offsets)")
    if arr.ndim != 1 or arr.shape[0] != int(num_tiers) + 1:
        raise ValueError(f"Fail-closed: KRZ1 tier_offsets shape {arr.shape} != ({int(num_tiers) + 1},)")
    if int(arr[0]) != 0 or int(arr[-1]) != int(vocab_rows):
        raise ValueError(
            f"Fail-closed: KRZ1 tier_offsets endpoints [{int(arr[0])}, {int(arr[-1])}] != [0, {int(vocab_rows)}]"
        )
    if np.any(arr[1:] < arr[:-1]):
        raise ValueError("Fail-closed: KRZ1 tier_offsets not monotonic")
    return arr


def moe_raw_payload_bytes(n_tiles: int, n16: int) -> int:
    return int(n_tiles) * 2 * validate_n16(n16)


def is_4k_aligned(n_bytes: int) -> bool:
    return (int(n_bytes) % NVME_PAGE_BYTES) == 0


def compute_moe_4k_slab_layout(
    n_tiles_per_expert: int,
    n16: int,
    num_experts: int = 1,
) -> Dict[str, Any]:
    """Compute 4 KiB O_DIRECT NVMe slab alignment metrics for MoE routed experts."""
    raw_per_expert = moe_raw_payload_bytes(n_tiles_per_expert, n16)
    padded_per_expert = ((raw_per_expert + NVME_PAGE_BYTES - 1) // NVME_PAGE_BYTES) * NVME_PAGE_BYTES
    pad_waste_per_expert = padded_per_expert - raw_per_expert
    ne = max(int(num_experts), 1)
    return {
        "n_tiles_per_expert": int(n_tiles_per_expert),
        "n16": validate_n16(n16),
        "bpw": validate_n16(n16) / 16.0,
        "num_experts": ne,
        "raw_bytes_per_expert": raw_per_expert,
        "padded_bytes_per_expert": padded_per_expert,
        "pad_waste_per_expert": pad_waste_per_expert,
        "is_4k_aligned": (pad_waste_per_expert == 0),
        "total_slab_bytes": padded_per_expert * ne,
        "total_pad_waste_bytes": pad_waste_per_expert * ne,
    }


def normalize_canonical_layer_name(
    name: str,
    known_source_keys: Optional[Any] = None,
) -> str:
    """Normalize legacy alias keys to canonical names.

    Specifically maps `self_attn.g_proj` -> `self_attn.gate_proj` so exported
    checkpoints have exact 1:1 naming parity with standard model loaders and zero
    duplicate BF16 `gate_proj.weight` passthrough tensors.
    """
    if ".self_attn.g_proj" not in name:
        return name
    return name.replace(".self_attn.g_proj", ".self_attn.gate_proj")


def read_safetensors_header(path: str | Path) -> Tuple[Dict[str, Any], int]:
    """Zero-shard safetensors inspector: reads ONLY the JSON header (never loads tensor data)."""
    p = Path(path)
    with p.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"{p}: file too small for safetensors header")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"{p}: unreasonable safetensors header size {hdr_len}")
        hdr_json = f.read(hdr_len)
        if len(hdr_json) != hdr_len:
            raise ValueError(f"{p}: truncated safetensors header")
    return json.loads(hdr_json.decode("utf-8")), 8 + hdr_len


def read_safetensors_tensor_slice(path: str | Path, meta: Dict[str, Any], data_offset: int, key: str) -> bytes:
    """Read raw bytes of a single small tensor (e.g., 48 B KRQ1 header) without loading the shard."""
    if key not in meta:
        raise KeyError(f"{path}: missing safetensors tensor key {key!r}")
    entry = meta[key]
    start, end = entry["data_offsets"]
    if start < 0 or end < start:
        raise ValueError(f"{path}: invalid data_offsets [{start}, {end}) for {key!r}")
    with Path(path).open("rb") as f:
        f.seek(data_offset + start)
        raw = f.read(end - start)
    if len(raw) != end - start:
        raise ValueError(
            f"{path}: truncated tensor {key!r}: expected {end - start} bytes, read {len(raw)}"
        )
    return raw


_SAFETENSORS_NP_DTYPES: Dict[str, str] = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "i1",
    "U64": "<u8",
    "U32": "<u4",
    "U16": "<u2",
    "U8": "u1",
    "BOOL": "?",
}


def load_safetensors_file(path: str | Path) -> Dict[str, np.ndarray]:
    """Load all tensors from a safetensors file, cleanly decoding BF16/FP8 with zero extra deps.

    ``safetensors.numpy.load_file`` raises ``TypeError: data type 'bfloat16' not understood`` on
    standard Hugging Face BF16 checkpoints because NumPy has no native bfloat16 dtype. This reader
    parses the safetensors JSON header directly and decodes BF16 raw bytes as
    ``(uint16.astype(uint32) << 16).view(float32)``; FP8 E4M3FN uses the exact LUT in ``dequant``.
    """
    meta, data_offset = read_safetensors_header(path)
    out: Dict[str, np.ndarray] = {}
    with Path(path).open("rb") as f:
        for key, entry in meta.items():
            if key == "__metadata__":
                continue
            if not isinstance(entry, dict) or "dtype" not in entry or "shape" not in entry:
                raise ValueError(f"{path}: malformed safetensors entry for {key!r}")
            dtype = str(entry["dtype"])
            shape = tuple(int(d) for d in entry["shape"])
            start, end = entry["data_offsets"]
            if start < 0 or end < start:
                raise ValueError(f"{path}: invalid data_offsets [{start}, {end}) for {key!r}")
            f.seek(data_offset + start)
            raw = f.read(end - start)
            if len(raw) != end - start:
                raise ValueError(
                    f"{path}: truncated tensor {key!r}: expected {end - start} bytes, read {len(raw)}"
                )
            if dtype == "BF16":
                if (end - start) != int(np.prod(shape, dtype=np.int64)) * 2:
                    raise ValueError(f"{path}: BF16 tensor {key!r} byte length mismatch")
                u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
                arr = (u16 << np.uint32(16)).view(np.float32).reshape(shape).copy()
            elif dtype == "F8_E4M3":
                from .dequant import _E4M3_LUT

                if (end - start) != int(np.prod(shape, dtype=np.int64)):
                    raise ValueError(f"{path}: F8_E4M3 tensor {key!r} byte length mismatch")
                arr = _E4M3_LUT[np.frombuffer(raw, dtype=np.uint8)].astype(np.float32).reshape(shape).copy()
            elif dtype in _SAFETENSORS_NP_DTYPES:
                np_dt = np.dtype(_SAFETENSORS_NP_DTYPES[dtype])
                n_elem = int(np.prod(shape, dtype=np.int64)) if shape else 1
                if (end - start) != n_elem * np_dt.itemsize:
                    raise ValueError(f"{path}: tensor {key!r} byte length mismatch for {dtype}")
                arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
            else:
                raise ValueError(f"{path}: unsupported safetensors dtype {dtype!r} for {key!r}")
            out[key] = arr
    return out


_NP_TO_SAFETENSORS_DTYPE: Dict[np.dtype, str] = {
    np.dtype("<f8"): "F64",
    np.dtype("<f4"): "F32",
    np.dtype("<f2"): "F16",
    np.dtype("<i8"): "I64",
    np.dtype("<i4"): "I32",
    np.dtype("<i2"): "I16",
    np.dtype("i1"): "I8",
    np.dtype("<u8"): "U64",
    np.dtype("<u4"): "U32",
    np.dtype("<u2"): "U16",
    np.dtype("u1"): "U8",
    np.dtype("?"): "BOOL",
}


def decode_safetensors_raw_tensor(
    raw: bytes, dtype: str, shape: Tuple[int, ...], *, path: str | Path = "<memory>", key: str = ""
) -> np.ndarray:
    """Decode raw safetensors payload bytes for a single tensor (including BF16/FP8)."""
    n_elem = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if dtype == "BF16":
        if len(raw) != n_elem * 2:
            raise ValueError(f"{path}: BF16 tensor {key!r} byte length mismatch")
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (u16 << np.uint32(16)).view(np.float32).reshape(shape).copy()
    if dtype == "F8_E4M3":
        from .dequant import _E4M3_LUT

        if len(raw) != n_elem:
            raise ValueError(f"{path}: F8_E4M3 tensor {key!r} byte length mismatch")
        return _E4M3_LUT[np.frombuffer(raw, dtype=np.uint8)].astype(np.float32).reshape(shape).copy()
    if dtype in _SAFETENSORS_NP_DTYPES:
        np_dt = np.dtype(_SAFETENSORS_NP_DTYPES[dtype])
        if len(raw) != n_elem * np_dt.itemsize:
            raise ValueError(f"{path}: tensor {key!r} byte length mismatch for {dtype}")
        return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
    raise ValueError(f"{path}: unsupported safetensors dtype {dtype!r} for {key!r}")


def load_safetensors_tensor(
    path: str | Path,
    key: str,
    entry: Dict[str, Any],
    data_offset: int,
) -> np.ndarray:
    """Load and decode a single tensor from a safetensors file using pre-parsed header metadata."""
    dtype = str(entry["dtype"])
    shape = tuple(int(d) for d in entry["shape"])
    start, end = entry["data_offsets"]
    if start < 0 or end < start:
        raise ValueError(f"{path}: invalid data_offsets [{start}, {end}) for {key!r}")
    with Path(path).open("rb") as f:
        f.seek(data_offset + start)
        raw = f.read(end - start)
    if len(raw) != end - start:
        raise ValueError(
            f"{path}: truncated tensor {key!r}: expected {end - start} bytes, read {len(raw)}"
        )
    return decode_safetensors_raw_tensor(raw, dtype, shape, path=path, key=key)


def save_safetensors_mixed(
    out_path: str | Path,
    np_tensors: Dict[str, np.ndarray],
    raw_passthrough: Optional[Dict[str, Tuple[Path, str, Tuple[int, ...], int, int]]] = None,
    metadata: Optional[Dict[str, str]] = None,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> None:
    """Write a safetensors file combining NumPy tensors and zero-conversion raw passthrough slices.

    ``raw_passthrough`` maps ``key -> (src_path, dtype_str, shape_tuple, abs_byte_offset, nbytes)``.
    Passthrough tensors (e.g. BF16/FP8 norms, embeddings, or 3D packed MoE experts) are streamed
    directly from disk in their original dtype without ever expanding to FP32 in RAM.
    """
    raw_map = raw_passthrough or {}
    overlap = set(np_tensors.keys()) & set(raw_map.keys())
    if overlap:
        raise ValueError(f"Duplicate keys between np_tensors and raw_passthrough: {sorted(overlap)[:5]}")

    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    np_plan: List[Tuple[str, np.ndarray]] = []
    for k in sorted(np_tensors.keys()):
        arr = np.ascontiguousarray(np_tensors[k])
        dt = arr.dtype.newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
        if arr.dtype != dt:
            arr = np.ascontiguousarray(arr.astype(dt))
        st_dtype = _NP_TO_SAFETENSORS_DTYPE.get(arr.dtype)
        if st_dtype is None:
            raise ValueError(f"Unsupported NumPy dtype {arr.dtype!r} for safetensors key {k!r}")
        nbytes = int(arr.nbytes)
        header[k] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, offset + nbytes],
        }
        np_plan.append((k, arr))
        offset += nbytes

    out = Path(out_path)
    out_resolved = out.resolve()
    raw_items = sorted(
        raw_map.items(),
        key=lambda kv: (str(kv[1][0]), int(kv[1][3]), kv[0]),
    )
    raw_plan: List[Tuple[str, Path, int, int]] = []
    for k, (src_path, st_dtype, shape, abs_off, nbytes) in raw_items:
        src_p = Path(src_path)
        if src_p.resolve() == out_resolved:
            raise ValueError(f"Refusing to overwrite source safetensors shard in-place: {out}")
        header[k] = {
            "dtype": str(st_dtype),
            "shape": [int(d) for d in shape],
            "data_offsets": [offset, offset + int(nbytes)],
        }
        raw_plan.append((k, src_p, int(abs_off), int(nbytes)))
        offset += int(nbytes)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fout:
        fout.write(struct.pack("<Q", len(header_bytes)))
        fout.write(header_bytes)
        for _k, arr in np_plan:
            fout.write(arr.tobytes(order="C"))
        cur_path: Optional[Path] = None
        cur_fh: Any = None
        try:
            for k, src_path, abs_off, nbytes in raw_plan:
                if cur_path != src_path:
                    if cur_fh is not None:
                        cur_fh.close()
                    cur_fh = src_path.open("rb")
                    cur_path = src_path
                cur_fh.seek(abs_off)
                remaining = nbytes
                while remaining > 0:
                    buf = cur_fh.read(min(remaining, chunk_bytes))
                    if not buf:
                        raise ValueError(
                            f"{src_path}: unexpected EOF copying passthrough tensor {k!r}"
                        )
                    fout.write(buf)
                    remaining -= len(buf)
        finally:
            if cur_fh is not None:
                cur_fh.close()


def tensor_core_perm_256() -> Tuple[np.ndarray, np.ndarray]:
    """Return normative 16x16 tensor-core tile permutation (perm_a, perm_i) as uint8[256].

    Matches csrc/kroq_ref.c:kroq_tensor_core_perm_256 and docs/FORMAT_SPEC.md section 2.1:
      For lane t in 0..31 (8 elements per lane):
        r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9
        c0 = t // 4,      c1 = c0 + 8
        perm_a[8*t + 0..7] = [r0*16+c0, r1*16+c0, r2*16+c0, r3*16+c0,
                              r0*16+c1, r1*16+c1, r2*16+c1, r3*16+c1]
    """
    perm_a = np.empty(TILE_LEN, dtype=np.uint8)
    for t in range(32):
        r0 = (t & 3) * 2
        r1, r2, r3 = r0 + 1, r0 + 8, r0 + 9
        c0 = t >> 2
        c1 = c0 + 8
        base = t * 8
        perm_a[base + 0] = r0 * 16 + c0
        perm_a[base + 1] = r1 * 16 + c0
        perm_a[base + 2] = r2 * 16 + c0
        perm_a[base + 3] = r3 * 16 + c0
        perm_a[base + 4] = r0 * 16 + c1
        perm_a[base + 5] = r1 * 16 + c1
        perm_a[base + 6] = r2 * 16 + c1
        perm_a[base + 7] = r3 * 16 + c1
    perm_i = np.empty(TILE_LEN, dtype=np.uint8)
    perm_i[perm_a] = np.arange(TILE_LEN, dtype=np.uint8)
    return perm_a, perm_i
