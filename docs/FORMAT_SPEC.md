# KroQ v1.0 Normative Binary & Safetensors Format Specification

**Version:** `1.0` (`KRQ1` / `KRZ1`)  
**License:** Apache-2.0 (`SPDX-License-Identifier: Apache-2.0`)  
**Reference codec:** [`csrc/kroq_ref.h`](../csrc/kroq_ref.h), [`csrc/kroq_ref.c`](../csrc/kroq_ref.c), [`csrc/test_kroq_ref.c`](../csrc/test_kroq_ref.c)  
**Golden vectors:** [`csrc/golden_vectors.json`](../csrc/golden_vectors.json)  
**C++20 verifier:** [`csrc/kroq_verify_cpp20.cpp`](../csrc/kroq_verify_cpp20.cpp)  
**GPU kernels:** [`kernels/xe2/`](../kernels/xe2/) (Intel Xe2 OpenCL), [`kernels/cuda/`](../kernels/cuda/) (NVIDIA CUDA SM75–SM120)  
**Formal proofs:** [`proofs/`](../proofs/) (334 machine-checked Lean 4 theorems, `0 sorry`)

---

## 1. Scope, Normative Keywords & Portability

The key words **MUST**, **MUST NOT**, **SHOULD**, and **MAY** are normative.

- A conforming `KroQ v1.0` decoder **MUST** produce bit-exact (`0-ULP`) circular trellis state extractions, `cubic_warp` binary16 codebook outputs, `0x3600` zero-SLM `int8` outputs, and `0x4B400000` `A8` / `k8v4` outputs matching [`kroq_ref.c`](../csrc/kroq_ref.c) and the canonical SHA-256 digests in §11.
- **IEEE-754 portability:** all normative arithmetic uses strict IEEE-754 binary16/binary32 round-to-nearest-even (RNE) with the exact hexadecimal constants below. Compilers **MUST NOT** enable `--use_fast_math` or `-ffast-math` on `fp16_fma_rne`, `0x3600`, or `0x4B400000` code paths.
- **Clean-room boundary:** this specification and all source files in this repository are clean-room Apache-2.0. No third-party copyleft or non-commercial source is vendored.

---

## 2. Binary Container & Safetensors Layout

Safetensors checkpoints store each quantized linear projection under tensor-key prefix `<prefix>` (for example `model.layers.0.self_attn.q_proj`) with the canonical suffixes below.

### 2.1 `KRQ1` Per-Layer Linear Header (`12 × uint32_t` LE = 48 Bytes)

- `<prefix>.header` — `uint32[12]` (48 B, canonical magic `KRQ1`, canonical `wire_ver = 1`)
- `<prefix>.stream` — `uint16[n_tiles, words_per_tile]` (canonical circular MSB-first trellis payload; readers also accept `<prefix>.packed` as a legacy alias)
- `<prefix>.suh` (or `.suh_f16` / `.suh_bit1`) — either IEEE binary16 `uint16[k_pad]` when `(flags & (USED_FP16_SQ | SUH_IS_FP16)) != 0`, or packed bit-1 Rademacher `uint8[k_pad / 8]` otherwise. Bit-1 polarity is normative: `bit == 1 ⇒ -1.0`, `bit == 0 ⇒ +1.0`. Bit order within byte is LSB-first: bit for index `k` is `(byte[k >> 3] >> (k & 7)) & 1`.
- `<prefix>.svh` — `uint16[n_pad]` (IEEE binary16 output row scales)
- `<prefix>.g_scale` — optional `float32[1]` (present when `FLAG_HAS_G_SCALE` is set)
- `<prefix>.s_row` — optional `float32[n_out]` (present when `FLAG_HAS_S_ROW` is set; omitted under `+0 B` fold)
- `<prefix>.dead_rows` — optional dead-row skip mask (present when `FLAG_HAS_DEAD_ROWS` is set)

| Word | Field | Type | Normative Constraint |
|---:|---|---|---|
| `0` | `magic` | `uint32_t` | **`0x3151524B`** (little-endian ASCII `"KRQ1"`; forbidden `0x34564558` `"4VEX"` **MUST** be rejected fail-closed) |
| `1` | `wire_ver` | `uint32_t` | **`1`** |
| `2` | `n_out` | `uint32_t` | Logical output rows (`> 0`) |
| `3` | `k_in` | `uint32_t` | Logical input columns (`> 0`) |
| `4` | `n_pad` | `uint32_t` | Padded output rows (`n_pad ≥ n_out`, multiple of `H_out` block dim = 16 or 128) |
| `5` | `k_pad` | `uint32_t` | Padded input columns (`k_pad ≥ k_in`, `k_pad % 256 == 0`) |
| `6` | `state_bits` | `uint32_t` | `B ∈ {16, 18}` (`16` default; `18` optional for `K ≥ 3.0`) |
| `7` | `ka` | `uint32_t` | Integer base bits per weight `⌊n16 / 16⌋` (`1..6`) |
| `8` | `p_sixteenths` | `uint32_t` | Fractional numerator `n16 mod 16 ∈ {0..15}` (default `1/8 bpw` grid uses even `p ∈ {0,2,4,6,8,10,12,14}`) |
| `9` | `flags` | `uint32_t` | `flags[15:0]` = layer flags; `flags[23:16]` = 1-byte wire descriptor `(codebook_id & 3) | ((n16 - 24) << 2)` for `n16 ∈ [24..87]` (`0xFF` sentinel for extended `88..96`); `flags[31:24] == 0` required for `KRQ1` |
| `10` | `words_per_tile` | `uint32_t` | `n16 = 16 * ka + p_sixteenths` (`uint16_t` count per 256-weight tile; valid range `[24..96]`, standard `[24..80]`) |
| `11` | `n_tiles` | `uint32_t` | `(n_pad * k_pad) / 256` |

**`flags[15:0]` canonical bitfield (`bits 0..11`):**

| Bit | Mask | Name | Meaning |
|---:|---|---|---|
| `0` | `0x0001` | `USED_FP16_SQ` | Legacy SmoothQuant marker: `suh` is IEEE FP16 `uint16[k_pad]`. Canonical v1.0 exports keep this clear and set bit 10. |
| `1` | `0x0002` | `HAS_S_ROW` | Explicit per-row FP32 `s_row[n_out]` tensor present. |
| `2` | `0x0004` | `HAS_DEAD_ROWS` | Dead-row skip mask present. |
| `3` | `0x0008` | `USE_H128_OUT` | Output Hadamard uses `H_128` (`0` = `H_16` or identity). |
| `4` | `0x0010` | `HAS_G_SCALE` | Global scalar FP32 `g_scale` present. |
| `5` | `0x0020` | `MOE_4K_SLAB` | Expert payload follows `4 KiB` NVMe `O_DIRECT` slab separation. On legacy `XEV4`, bit 5 was `ZEROSLM_3600`. |
| `6` | `0x0040` | `ZEROSLM_3600` | Canonical zero-SLM `0x3600` INT8 weight transcoding enabled (`KRQ1`; legacy `XEV4` accepts bit 5 or bit 6). |
| `7` | `0x0080` | `LEVER_F_OPT` | Lever F Rademacher input sign refinement applied. |
| `8` | `0x0100` | `A8_BIAS_CAL` | `A8` activation bias calibration applied (`0x4B400000`). |
| `9` | `0x0200` | `MOE_ROUTER_MCKP` | MoE router-weighted MCKP per-expert allocation applied. |
| `10` | `0x0400` | **`SUH_IS_FP16`** | `suh` tensor is exact IEEE FP16 `uint16[k_pad]` `(su_full / g_scale).fp16()` (bit 0 stays clear). |
| `11` | `0x0800` | `FRAC_BRESENHAM` | Fractional Bresenham bit-rate grid active (`p_sixteenths != 0`). |

**`suh` FP16 invariant (fail-closed):**
- Whenever non-unit input scales exist (`in_scales != 1`), the exporter **MUST** write `suh` as exact FP16 `(su_full / g_scale).fp16()`, set `FLAG_SUH_IS_FP16` (bit 10 = `0x0400`), and keep `USED_FP16_SQ` (bit 0) clear.
- It **MUST NOT** binarize `suh` to `±1` signs when `in_scales != 1` (that silently drops the scales).
- Readers decide FP16 vs bit-1 using `(flags & (FLAG_USED_FP16_SQ | FLAG_SUH_IS_FP16)) != 0`; the legacy bit-0 alias remains accepted for backward compatibility, while canonical writers always emit bit 10.
- For diagnostics, `flags` bit 0 and bit 10 both being set is treated as the legacy SmoothQuant layout (`used_fp16_sq()` true); new exports never produce it.

**Wire descriptor byte (`flags[23:16]`):**
- `desc[1:0]` = `codebook_id`: `0 = 3INST_LEGACY`, `1 = TRELLIS_B16` (default), `2 = TRELLIS_B18`, `3 = PAIR_ALULIGHT`.
- `desc[7:2]` = `n16 - 24` (`0..63`, encoding `1.5000..5.4375 bpw` losslessly in one byte; `0xFF` sentinel for `n16 ∈ [88..96]`).

**Tile layouts (`1×256` row-major vs `16×16` tensor-core `_tensor_core_perm`):**

Every circular trellis tile encodes `256` weights (`n16` `uint16_t` words). Conforming engines support two well-defined tile-to-matrix mappings:

1. **Row-major `1×256` layout** (`[n_pad, k_pad / 256, n16]`): each tile holds `256` consecutive input columns of one output row. Used by `KRZ1` Zipf row tables and by the standalone row-major reference codecs (`kroq_decode_linear_matvec_f32` in [`csrc/kroq_ref.c`](../csrc/kroq_ref.c), `decode_linear_matvec_f32` in [`python/kroq/codec.py`](../python/kroq/codec.py)).
2. **Tensor-core `16×16` layout** (`[k_pad / 16, n_pad / 16, n16]`): each tile `(tk, tn)` holds a `16 × 16` `(k_local, n_local)` sub-block (`k_local ∈ [0..15]`, `n_local ∈ [0..15]`) stored in warp/subgroup register-friendly order via the bijective permutation `perm_a` / `perm_i` (matching the ExLlamaV3 `16×16` MMA tile layout). For lane `t ∈ [0..31]` (`8` elements per lane):

```c
for (int t = 0; t < 32; ++t) {
    int r0 = (t & 3) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
    int c0 = t >> 2,      c1 = c0 + 8;
    int b  = t * 8;
    perm_a[b + 0] = r0 * 16 + c0;  perm_a[b + 1] = r1 * 16 + c0;
    perm_a[b + 2] = r2 * 16 + c0;  perm_a[b + 3] = r3 * 16 + c0;
    perm_a[b + 4] = r0 * 16 + c1;  perm_a[b + 5] = r1 * 16 + c1;
    perm_a[b + 6] = r2 * 16 + c1;  perm_a[b + 7] = r3 * 16 + c1;
}
/* Inverse permutation: for x in 0..255, perm_i[perm_a[x]] = x */
```

- **Spot-check vector (`t = 0`):** `perm_a[0..7] = [0, 16, 128, 144, 8, 24, 136, 152]`.
- **Inverse indexing:** flat `16×16` row-major index `k_local * 16 + n_local` maps to trellis step `step = perm_i[k_local * 16 + n_local]` (equivalently, decoded trellis step `s` writes to `k_local = perm_a[s] >> 4`, `n_local = perm_a[s] & 15`).
- **Reference implementations:** `kroq_tensor_core_perm_256` & `kroq_decode_linear_matvec_tc16_f32` in [`csrc/kroq_ref.c`](../csrc/kroq_ref.c) and `tensor_core_perm_256` & `decode_linear_matvec_tc16_f32` in [`python/kroq/`](../python/kroq/codec.py).
- **Logical evaluation:** `y = g_scale · s_row ⊙ (svh ⊙ H_out(W_q @ H_in(suh ⊙ x)))` where `H_in = H_128` (or `H_16`) and `H_out = H_128` when `USE_H128_OUT` is set.

### 2.2 `KRZ1` Zipf-MCKP Vocabulary / `lm_head` Header (`12 × uint32_t` LE = 48 Bytes)

For frequency-tiered vocabulary embeddings and/or `lm_head` matrices stored under prefix `<zprefix>` (canonical suffix `.kroq_v1_zipf.header` / `.kroq_v1_zipf.*`):

- `<zprefix>.header` — `uint32[12]` (48 B, canonical magic `KRZ1`)
- `<zprefix>.tier_bpw_n16` — `uint16[num_tiers]` (rate `n16` of each tier, e.g. `[96, 80, 64, 48]`)
- `<zprefix>.tier_offsets` — `uint32[num_tiers + 1]` (cumulative **row** offsets across tiers: `[0, rows_0, rows_0 + rows_1, ..., vocab_rows]`, monotonic with `tier_offsets[0] == 0` and `tier_offsets[num_tiers] == vocab_rows`)
- `<zprefix>.row_tier` — `uint8[ceil(vocab_rows / 2)]` (nibble4 packed when `num_tiers ≤ 16` and flag set; otherwise `uint8[vocab_rows]`)
- `<zprefix>.row_tier_block_prefix` — `uint32[ceil(vocab_rows / 64), num_tiers]` (`block_size = 64` rows per prefix block for O(1) row-to-tier-slot lookup)
- `<zprefix>.row_scale` — `uint16[vocab_rows]` (binary16 row RMS scale)
- `<zprefix>.row_offset` — optional `uint16[vocab_rows]` (present when `HAS_ROW_OFFSET` is set)
- `<zprefix>.suh` — `uint8[k_pad / 8]` (bit-1 Rademacher input signs)
- `<zprefix>.tier_{i}.payload` — `uint16[tier_rows_i * (k_pad / 256), tier_n16_i]` (exporters may also pack all tiers in `<zprefix>.payload_all` and split identically at load)

| Word | Field | Type | Normative Constraint |
|---:|---|---|---|
| `0` | `magic` | `uint32_t` | **`0x315A524B`** (little-endian ASCII `"KRZ1"`) |
| `1` | `wire_ver` | `uint32_t` | **`1`** |
| `2` | `vocab_rows` | `uint32_t` | Vocabulary size `V > 0` |
| `3` | `k_in` | `uint32_t` | Hidden dimension `K > 0` |
| `4` | `k_pad` | `uint32_t` | Padded hidden dimension (`k_pad ≥ k_in`, `k_pad % 256 == 0`) |
| `5` | `num_tiers` | `uint32_t` | Number of Zipf tiers (`1..64`; `≤ 16` when nibble4 packing is active) |
| `6` | `state_bits` | `uint32_t` | `B ∈ {16, 18}` |
| `7` | `z_flags` | `uint32_t` | See table below |
| `8` | `tile_len` | `uint32_t` | `256` |
| `9` | `payload_bytes_lo` | `uint32_t` | Lower 32 bits of total payload byte count |
| `10` | `total_tiles` | `uint32_t` | `(vocab_rows * k_pad) / 256` |
| `11` | `payload_bytes_hi` | `uint32_t` | Upper 32 bits of total payload byte count (`0` when `< 4 GiB`) |

**`KRZ1` `z_flags` bits:**

| Bit | Mask | Name | Meaning |
|---:|---|---|---|
| `0` | `0x01` | `BIT1_SUH` | Bit-1 packed `suh` (`bit == 1 ⇒ -1.0`, `bit == 0 ⇒ +1.0`). |
| `1` | `0x02` | `TIED` | Tied `embed_tokens` / `lm_head` table. |
| `2` | `0x04` | `ZEROSLM_3600` | Zero-SLM `0x3600` INT8 decoding enabled. |
| `3` | `0x08` | `NIBBLE4` | Nibble-packed `row_tier` (requires `num_tiers ≤ 16`). |
| `4` | `0x10` | `HAS_ROW_OFFSET` | Per-row FP16 `row_offset` tensor present. |
| `5` | `0x20` | `REAL_TRELLIS` | Circular `XeTrellis-v4` `cubic_warp` trellis states stored in tier payloads. |

### 2.3 Optional Legacy Compatibility Reader (`XEV4` / `XEZ4`)

Conforming readers **MAY** accept legacy pre-release headers when compatibility mode is explicitly enabled:

- **`XEV4`** (`magic = 0x58455634`):
  - `wire_ver = 4`: `raw[8] ∈ {0, 1}` represents `0` or `+0.5 bpw`, normalized to `p_sixteenths = raw[8] * 8`.
  - `wire_ver = 41`: `raw[8] ∈ {0..15}` is `p_sixteenths` directly (identical layout to `KRQ1`).
  - Legacy flag names: `suh_is_fp16` alias bit 0, `zeroslm_3600` bit 5 or bit 6.
- **`XEZ4`** (`magic = 0x58455A34`, `wire_ver = 41`): identical 12-word layout to `KRZ1`.
- **Forbidden magic (`0x34564558`, `"4VEX"`):** byte-swapped `"XEV4"` is explicitly **FORBIDDEN** and **MUST** be rejected fail-closed even when legacy compatibility mode is enabled.
- Strict writers **MUST** emit canonical `KRQ1` (`0x3151524B`) and `KRZ1` (`0x315A524B`).

---

## 3. Circular Trellis Geometry & MSB-First Packing

- Matrices are tiled into **`L = 256`** weights per circular trellis tile.
- For rate `K = n16 / 16` bpw (`n16 ∈ [24..96]`):
  - Bits per tile: `total_bits = 16 * n16`
  - Bytes per tile: `total_bytes = 2 * n16`
  - `uint16_t` LE words per tile: `words_per_tile = n16`
- **MSB-first circular ring:** global bit `bp ∈ [0, total_bits)` resides in `words[bp >> 4]` at bit position `15 - (bp & 15)`.
- Step `t ∈ [0, 255]` advances by `step_bits(n16, t)` bits, terminating at exclusive offset `end(t) = Σ_{i=0..t} step_bits(n16, i)`. Its `B`-bit state `s(t) ∈ [0, 2^B)` is the contiguous `B`-bit window ending at `end(t)`, wrapping modulo `total_bits`:

```text
s(t) = sum_{b=0..B-1} 2^(B-1-b) * bit((end(t) - B + b) mod total_bits)
```

---

## 4. Bresenham `1/8` (`0.125`) & `1/16` (`0.0625`) bpw Fractional Grid

Write `ka = ⌊n16 / 16⌋` and `p = n16 mod 16 ∈ {0..15}`:

```text
d_extra(p, j)      = floor(((j + 1) * p) / 16) - floor((j * p) / 16)    for j in 0..15
step_bits(n16, t)  = ka + d_extra(p, t & 15)
end_bit(n16, t)    = (t + 1) * ka + (t >> 4) * p + (((t & 15) + 1) * p) / 16
mask16(p)          = sum_{j=0..15} (d_extra(p, j) << j)
```

| Fractional `p/16` | Rate Offset | `mask16(p)` | Periodicity |
|---:|---:|---|---|
| `0/16` | `+0.000` | `0x0000` | period 1 |
| `2/16` | `+0.125` | `0x8080` | period 8 (`hi8 == lo8`) |
| `4/16` | `+0.250` | `0x8888` | period 8 (`hi8 == lo8`) |
| `6/16` | `+0.375` | `0xA4A4` | period 8 (`hi8 == lo8`) |
| `8/16` | `+0.500` | `0xAAAA` | period 2 (`hi8 == lo8`) |
| `10/16` | `+0.625` | `0xDADA` | period 8 (`hi8 == lo8`) |
| `12/16` | `+0.750` | `0xEEEE` | period 8 (`hi8 == lo8`) |
| `14/16` | `+0.875` | `0xFEFE` | period 8 (`hi8 == lo8`) |

**Default grid:** **`1/8 bpw` (`p` even)** captures ~95% of `1/16 bpw` minimax MCKP gains with half the kernel variants. All 57 standard rates `n16 ∈ [24..80]` are tested to conserve exactly `16 * n16` bits and disjoint bit slices; the C11 conformance suite sweeps all 21 `1/8 bpw` rungs `[1.5..4.0]` plus all 57 rates for packing.

---

## 5. Normative `cubic_warp` Trellis Codebook (`B = 16` / `B = 18`)

Given `B`-bit state `s ∈ [0, 2^B)`:

```c
uint32_t p    = (s & ((1u << B) - 1u)) * 0x83DCD12Du;              /* mod 2^32 */
uint32_t bsum = (p & 0xFFu) + ((p >> 8) & 0xFFu)
              + ((p >> 16) & 0xFFu) + ((p >> 24) & 0xFFu);         /* in [0..1020] */
uint16_t b_h  = (uint16_t)(0x6400u + bsum);                        /* 1024.0h + bsum */
uint16_t t    = fp16_fma_rne(b_h, 0x1EEEu, 0xC931u);               /* 3INST base */
uint16_t t2   = fp16_mul_rne(t, t);
uint16_t in_h = fp16_fma_rne(0x24D9u, t2, 0x3B95u);                /* cubic_warp(beta=0.02) */
uint16_t y_h  = fp16_mul_rne(t, in_h);                             /* normative FP16 output */
```

- All normative binary16 constants (`0x6400`, `0x1EEE`, `0xC931`, `0x3B95`, `0x24D9`, `0x1F6C`, `0x08BF`, `0x3600`) are strictly normal IEEE-754 binary16 values.
- Peak magnitude: `max |y| = 4.0546875 = 519 / 128` (`bsum = 0`).

---

## 6. Zero-SLM `0x3600` Folded-Bias `FP16 → INT8` Transcoding

To feed `s8 × s8` matrix engines (Intel Xe2 DPAS, NVIDIA `IMMA.16832.S8.S8` / `dp4a.s32.s32`) with **0 B SLM**, **0 barriers**, and **0 clamp instructions**:

```c
uint16_t poly = fp16_fma_rne(0x08BFu, t2, 0x1F6Cu);
uint16_t y_b  = fp16_fma_rne(t, poly, 0x3600u);        /* strictly in [0x3581, 0x367F] */
int8_t   q    = (int8_t)(uint8_t)(y_b & 0x00FFu);      /* exact two's complement in [-127, +127] */
const float SCALE_3600 = 0.031926673228f;              /* 4.0546875 / 127 */
```

- `0x3600 = 0.375h = 1536 × 2⁻¹²` sits inside binade `[0.25, 0.5)` (`ULP = 2⁻¹²`).
- Verified exhaustively over all `1,021` `bsum` values in the C11 conformance suite: strictly within `[0x3581, 0x367F]`, `0 / 1,021` FTZ mismatches, `≤ 1 LSB` error vs ideal `round_rne(y · 127 / 4.0546875)`, universal across all `B`.

---

## 7. FP32 `0x4B400000` Magic-Bias `A8` Activation & `k8v4` KV Quantization

```c
const float MAGIC_BIAS_F32 = 12582912.0f;  /* 0x4B400000 = 1.5 * 2^23 (even) */
float biased = (x * inv_sx) + MAGIC_BIAS_F32;          /* IEEE-754 RNE */
int8_t  a8   = (int8_t)(f32_to_u32(biased) & 0xFFu);   /* exact [-127, +127] */
uint8_t v4   = (uint8_t)(f32_to_u32(biased_v) & 0x0Fu);/* exact 4-bit [-8, +7] */
```

- `0x4B000000` (`1.0 × 2²³`) is **not** equivalent and loses binades at `q = -1`; writers **MUST** use `0x4B400000`.

---

## 8. `H_128` 2-Sided Rotation, `suh`/`svh`, Lever F & `+0 B` Scale Fold

A KroQ linear layer evaluates:

```text
x_rot = H_in (suh ⊙ x)
z     = W_q · x_rot
y     = g_scale · s_row ⊙ (svh ⊙ H_out(z))
```

where `H_d ∈ {H_16, H_128}` is orthonormal (`H_d^T = H_d`, `H_d² = I_d`, `INV_SQRT16 = 0.25f`, `INV_SQRT128 = 0.08838834764831845f`). The input rotation `H_in = H_128` is applied after `suh` scaling; `H_out = H_128` when `USE_H128_OUT` is set.

- **Lever F sign refinement:** optimizes Rademacher signs `suh ∈ {±1}^K` to minimize post-Hadamard block peaks (production default enabled when `bpw ≥ 3.5`; `LEVER_F_OPT` bit 7).
- **`+0 B` Forward-KL healing fold:** post-quantization scale healing folds optimal per-row scale updates directly into FP16 `svh` / `g_scale`, adding **0 bytes** to the stored checkpoint (`heal_bytes_added == 0`). Any update that would exceed FP16 finite range (`65504`) or underflow below `2^-14` fails closed instead of silently clamping.
- **LoRA double-fusion:** pre-rotated adapters `A_rot = α · A · S_u · H`, `B_rot = H · S_v · B` share the exact same single `x_rot` transform.

---

## 9. `4 KiB` NVMe MoE Slab Separation

For MoE experts streamed via `O_DIRECT` + `io_uring`, metadata **MUST** be pinned in RAM separately from the raw trellis weight slab:

- **Qwen4-35B-A3B** (`12,288` tiles/expert): `raw_payload(n16) = 12,288 × 2 × n16 = 24 KiB × n16`; divisible by `4096 B` for every even `n16` on the `1/8 bpw` grid.
- **NemoChonk-95B-A7B** (`24,576` tiles/expert): `raw_payload(n16) = 48 KiB × n16`; divisible by `4096 B` for every even `n16`.
- **GLM-5.3-Flash 318B** (`98,304` tiles/expert for gate+up+down): `raw_payload(n16) = 48 × 4096 × n16` (`192 KiB × n16`); `raw_payload(n16) mod 4096 == 0` across all 57 rates `1.5000..5.0000 bpw` (**0 B** pad waste).
- Inlining per-expert metadata (e.g. `36,972 B` for GLM-5.3) would waste `3,988 B/expert` (`65.72 MiB` across `60L × 288E`); hence `FLAG_MOE_4K_SLAB` (bit 5) and separate RAM metadata.
- High-count MoE quantization **MUST NOT** use cross-expert shared mean or low-rank delta coding (measured pairwise expert cosine `≤ 0.0029`, indistinguishable from random); allocate bits via router-frequency-weighted `1/8 bpw` MCKP instead.

---

## 10. Cross-Vendor Silicon Execution Contract

| Stage | Intel Xe2 (`bmg_g31` / `bmg_g21`) | NVIDIA CUDA (`SM89` / `SM75`) | C11 CPU Reference |
|---|---|---|---|
| **Circular word share** | `sub_group_shuffle_up` + `broadcast(15)` | `__shfl_up_sync` (full warp-32 mask) | Direct `uint16_t` ring |
| **`mul1` byte-sum** | `mul` + byte shifts | `prmt.b32` + explicit `dp4a.u32.u32` (never signed `__dp4a`) | Pure `uint32_t` |
| **`0x3600` `s8`** | `fma.hf(..., 0x3600h)` | `__hfma2(..., 0x3600)` + `prmt.b32` | Pure-int `kroq_fp16_fma_rne` |
| **`A8` / `k8v4`** | FP32 `+ 0x4B400000` | `__fadd_rn(..., 12582912.0f)` | IEEE RNE `+ 12582912.0f` |
| **`s8 × s8` MAC** | XMX `dpas` (`0 B` spill) | `IMMA.16832.S8.S8` (`SM80+`) / `dp4a.s32.s32` (`SM75`) | Scalar FP32/INT8 |

CUDA sources: [`kernels/cuda/kroq_cuda.cu`](../kernels/cuda/kroq_cuda.cu) (decode/prefill kernels + [`kernels/cuda/test_cuda_emu.cpp`](../kernels/cuda/test_cuda_emu.cpp) host emulator) and [`csrc/kroq_trellis_cuda.cu`](../csrc/kroq_trellis_cuda.cu) (Viterbi trellis encoder, `sm_80`/`sm_89`/`sm_90`, strict IEEE flags). Intel Xe2 OpenCL sources: [`kernels/xe2/kroq_decode.cl`](../kernels/xe2/kroq_decode.cl) and [`kernels/xe2/kroq_prefill.cl`](../kernels/xe2/kroq_prefill.cl).

---

## 11. Canonical SHA-256 Golden Test Vectors

Full machine-readable JSON: [`csrc/golden_vectors.json`](../csrc/golden_vectors.json). Verified by [`test_kroq_ref.c`](../csrc/test_kroq_ref.c) and the Python verification tools.

| Codebook LUT | Elements | SHA-256 |
|---|---:|---|
| `b16_cubic02_f16_le` | `65,536` | `3650bc324b0d1c044db53221618de242abc993f8a562f40544ee1d5752fdd77d` |
| `b16_cubic02_f32_le` | `65,536` | `992745a4a9e1e027d7018ad8d6991be1a20e5a7cc08a028d133bfca1534f8fe4` |
| `b16_3inst_f16_le` | `65,536` | `bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8` |
| `b16_3inst_f32_le` | `65,536` | `533d7e19d43a60ddfee2a5e77279a3fdb33b652337f0768f84f441250e777e52` |
| `b16_0x3600_i8` | `65,536` | `2b65ec5f85bdb6668a71e6e041cec54d87f896702a6898d87ad22618ad6ac3dd` |
| `b18_cubic02_f16_le` | `262,144` | `4edba57d7641ce14ee0166354a61fb1ae8ff4ce1be98566b867fafe0ea096a72` |
| `b18_cubic02_f32_le` | `262,144` | `28ba33e0658167868e2174309e7767fbefd6aaf3e1777783e66731e230649acc` |
| `b18_3inst_f16_le` | `262,144` | `1d6b330590a68634682d5d598fc5dbfb44172f33d6800bc73477bed8e7a3a4d9` |
| `b18_3inst_f32_le` | `262,144` | `0f5da8b4bc8ffbb19408620277ddab48279f5cae6e8372c62a8fa419221d397c` |
| `b18_0x3600_i8` | `262,144` | `353f83bf9b40ae957dd040fe8eab398cbf6dc9bea217f40ea5e39af65679ec36` |

---

## 12. Non-Negotiable Encoder/Decoder Invariants

1. **Canonical writers only:** emit `KRQ1` `wire_ver = 1` and `KRZ1` `wire_ver = 1`; reject forbidden `4VEX` fail-closed.
2. **Fail-closed rate validation:** `n16 ∈ [24..96]`; default 1/8 grid requires even `n16`; `n_pad` / `k_pad` alignment must be validated against the declared rotation mode.
3. **Exact `suh` representation:** never silently drop `in_scales`; set `FLAG_SUH_IS_FP16` bit 10 when writing FP16 `suh`.
4. **Bit-exact circular codec:** unpacking then repacking any tile must reproduce every `uint16_t` word unchanged for both `B=16` and `B=18` across all rates.
5. **Storage-reconstruction parity:** after export, re-open `.safetensors` from storage and confirm header, tensor sizes, full reconstructed `W_q` parity, and byte-exact SHA-256 of all passthrough tensors.
6. **No hidden bytes:** report both transformer-body linear `eff_bpw` and total file bytes; include every header, scale, alignment pad, and JSON metadata byte.
