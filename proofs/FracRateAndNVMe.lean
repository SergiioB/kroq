-- SPDX-License-Identifier: Apache-2.0
import Init.Data.Rat.Lemmas

/-!
# Bresenham `1/8` & `1/16` bpw Tile-Rate Conservation & `4 KiB` NVMe Slab Alignment (Lean 4.37.1, core only)

Proves:
1. Exact Bresenham 16-step bit-advance schedule conservation, binary step width (`0` or `1`),
   canonical `mask16` encodings (`0x8080, 0x8888, 0xA4A4, 0xAAAA, 0xDADA, 0xEEEE, 0xFEFE`),
   and periodicity-8 symmetry for all `1/8 bpw` rates (`n` even).
2. Exact byte count (`2 * n` bytes), `uint16` word count (`n`), strictly increasing zero-overlap
   contiguous bit-slice partitioning across all `256` steps and all `57` fractional rates
   `n ∈ {24..80}` (`1.5000..5.0000 bpw`, `1/16` step).
3. Zero-overhead (`+0 B`) `wire_ver=4.1` 1-byte header packing `(codebook_id, n - 24)` lossless
   round-trip across all `4 × 64 = 256` combinations (`1.5000..5.4375 bpw`).
4. Exact `GLM-5.3` MoE expert `4 KiB` NVMe `io_uring` slab alignment:
   `gate[2048,4096] + up[2048,4096] + down[4096,2048] = 25,165,824` params (`98,304` tiles).
   - Per `1/16 bpw` (`n` step): `raw_payload(n) = 196,608 * n = 48 * 4096 * n` (`192 KiB * n`).
   - Per `1/8 bpw` (`2k` step): `393,216 * k = 96 * 4096 * k` (`384 KiB * k`).
   - Per `0.5 bpw` (`8m` step): `1,572,864 * m = 384 * 4096 * m` (`1.5 MiB * m`).
   So `raw_payload % 4096 = 0` (`0 B` NVMe pad waste!) for **ALL `57` fractional rates**
   (`1.5000..5.0000 bpw`), whereas inline `36,972 B` metadata wastes exactly `3,988 B/expert`!

Verification guarantees: `0` errors, `0` warnings, `0 sorry`, `0 native_decide`, `0` custom axioms.
-/

namespace XeFITQ.V4.FracRateNVMe

-- =========================================================================
-- 1. Bresenham 16-Step Bit-Advance Schedule
-- =========================================================================

def TILE_LEN : Nat := 256

/-- Extra bit (0 or 1) emitted at step `j ∈ [0, 15]` for fractional numerator `p ∈ [0, 15]`. -/
def dExtra (p j : Nat) : Nat :=
  (((j + 1) * p) / 16) - ((j * p) / 16)

/-- Structurally recursive helper for `mask16` (kernel-reducible for `decide`). -/
def mask16Aux (p k : Nat) : Nat :=
  match k with
  | 0 => 0
  | j + 1 =>
    let rest := mask16Aux p j
    if dExtra p j == 1 then rest ||| (1 <<< j) else rest

/-- Packed 16-bit mask encoding `dExtra p j` in bit `j`. -/
def mask16 (p : Nat) : Nat := mask16Aux p 16

/-- Step bit width at position `t ∈ [0, 255]` for rate `n/16` bpw (`n ∈ [24..80]`). -/
def stepBits (n t : Nat) : Nat :=
  (n / 16) + dExtra (n % 16) (t % 16)

/-- Exclusive end bit offset after `k` steps (`0 ≤ k ≤ 256`) — prefix sum of `stepBits`. -/
def bitEnd (n k : Nat) : Nat :=
  match k with
  | 0 => 0
  | j + 1 => bitEnd n j + stepBits n j

/-- Sum of `dExtra p` over `[0, k)`. -/
def dExtraSum (p k : Nat) : Nat :=
  match k with
  | 0 => 0
  | j + 1 => dExtraSum p j + dExtra p j

/-- Telescoping identity: `dExtraSum p k = (k * p) / 16` for all `k, p : Nat`. -/
theorem dExtraSum_eq_div (p k : Nat) : dExtraSum p k = (k * p) / 16 := by
  induction k with
  | zero => simp [dExtraSum]
  | succ j ih =>
    unfold dExtraSum dExtra
    rw [ih]
    have hmono : (j * p) / 16 ≤ ((j + 1) * p) / 16 := by
      apply Nat.div_le_div_right
      rw [Nat.add_mul, Nat.one_mul]; omega
    omega

/-- Period sum conservation: over one 16-step period, `sum dExtra p = p` identically. -/
theorem bresenham_period_sum (p : Nat) : dExtraSum p 16 = p := by
  rw [dExtraSum_eq_div]
  exact Nat.mul_div_cancel_left p (by omega)

/-- Every Bresenham step emits strictly `0` or `1` extra bit when `p ≤ 15`. -/
theorem bresenham_step_binary (p j : Nat) (hp : p ≤ 15) : dExtra p j ≤ 1 := by
  unfold dExtra
  have h1 : (j + 1) * p = j * p + p := by rw [Nat.add_mul, Nat.one_mul]
  rw [h1]; omega

/-- Every `stepBits n t` is strictly positive for all `n ≥ 16` (hence all `n ∈ [24..80]`). -/
theorem stepBits_pos (n t : Nat) (hn : 16 ≤ n) : 1 ≤ stepBits n t := by
  unfold stepBits
  have : 1 ≤ n / 16 := Nat.div_pos hn (by omega)
  omega

/-- Exact canonical `mask16` values matching `r20_stq_expanded` (`K = 2.0, 2.125, ..., 2.875`). -/
theorem bresenham_canonical_masks_1_8 :
    mask16 0  = 0x0000 ∧
    mask16 2  = 0x8080 ∧
    mask16 4  = 0x8888 ∧
    mask16 6  = 0xA4A4 ∧
    mask16 8  = 0xAAAA ∧
    mask16 10 = 0xDADA ∧
    mask16 12 = 0xEEEE ∧
    mask16 14 = 0xFEFE := by decide

/-- Exact bit-level round-trip: bit `j` of `mask16 p` equals `dExtra p j` for all `p, j ∈ [0, 15]`. -/
theorem bresenham_mask16_roundtrip_all_16 (p j : Nat) (hp : p ≤ 15) (hj : j ≤ 15) :
    ((mask16 p >>> j) &&& 1) = dExtra p j := by
  have hall : (List.range 16).all (fun p' =>
      (List.range 16).all (fun j' => ((mask16 p' >>> j') &&& 1) == dExtra p' j')) = true := by
    decide
  rw [List.all_eq_true] at hall
  have h1 := hall p (List.mem_range.mpr (by omega))
  rw [List.all_eq_true] at h1
  have h2 := h1 j (List.mem_range.mpr (by omega))
  simpa using h2

/-- Periodicity-8 symmetry for all `1/8 bpw` rates (`p` even, `p ∈ {0, 2, ..., 14}`):
    the upper 8 bits of `mask16 p` equal the lower 8 bits identically. -/
theorem bresenham_one_eighth_symm (p : Nat) (hp : p ≤ 15) (heven : p % 2 = 0) :
    (mask16 p >>> 8) = (mask16 p &&& 0xFF) := by
  have hall : (List.range 16).all (fun p' =>
      p' % 2 != 0 || ((mask16 p' >>> 8) == (mask16 p' &&& 0xFF))) = true := by
    decide
  rw [List.all_eq_true] at hall
  have h := hall p (List.mem_range.mpr (by omega))
  simp [heven] at h
  exact h

/-- Helper: `bitEnd` over any full 16-step block advances by exactly `n` bits. -/
theorem bitEnd_add_16 (n k : Nat) : bitEnd n (k + 16) = bitEnd n k + n := by
  have hstep16 : ∀ m, bitEnd n (m + 1) = bitEnd n m + stepBits n m := fun _ => rfl
  have hsum : ∀ d, bitEnd n (k + d) =
      bitEnd n k + d * (n / 16) +
      (((k % 16 + d) * (n % 16)) / 16 - ((k % 16) * (n % 16)) / 16) := by
    intro d
    induction d with
    | zero => simp
    | succ r ih =>
      have hidx : k + (r + 1) = (k + r) + 1 := by omega
      rw [hidx, hstep16, ih]
      unfold stepBits dExtra
      have hmod : (k + r) % 16 = (k % 16 + r) % 16 := by omega
      have hdiv_step : ∀ a p,
          (a + 1) * p / 16 - a * p / 16 = ((a % 16 + 1) * p) / 16 - ((a % 16) * p) / 16 := by
        intro a p
        have ha : a = 16 * (a / 16) + a % 16 := (Nat.div_add_mod a 16).symm
        have hL : a * p = 16 * ((a / 16) * p) + (a % 16) * p := by
          calc a * p
              = (16 * (a / 16) + a % 16) * p := by rw [← ha]
            _ = 16 * (a / 16) * p + (a % 16) * p := Nat.add_mul _ _ _
            _ = 16 * ((a / 16) * p) + (a % 16) * p := by rw [Nat.mul_assoc]
        have hR : (a + 1) * p = 16 * ((a / 16) * p) + (a % 16 + 1) * p := by
          calc (a + 1) * p
              = a * p + p := by rw [Nat.add_mul, Nat.one_mul]
            _ = 16 * ((a / 16) * p) + (a % 16) * p + p := by rw [hL]
            _ = 16 * ((a / 16) * p) + ((a % 16) * p + p) := Nat.add_assoc _ _ _
            _ = 16 * ((a / 16) * p) + (a % 16 + 1) * p := by rw [Nat.add_mul, Nat.one_mul]
        rw [hL, hR, Nat.mul_add_div (by omega), Nat.mul_add_div (by omega)]
        omega
      have h1 := hdiv_step (k % 16 + r) (n % 16)
      rw [← hmod] at h1
      have hmono1 : (k % 16) * (n % 16) / 16 ≤ (k % 16 + r) * (n % 16) / 16 := by
        apply Nat.div_le_div_right; rw [Nat.add_mul]; omega
      have hmono2 : (k % 16 + r) * (n % 16) / 16 ≤ (k % 16 + r + 1) * (n % 16) / 16 := by
        apply Nat.div_le_div_right; exact Nat.mul_le_mul_right _ (Nat.le_succ _)
      have hmul : (r + 1) * (n / 16) = r * (n / 16) + n / 16 := by rw [Nat.add_mul, Nat.one_mul]
      have hassoc : k % 16 + (r + 1) = (k % 16 + r) + 1 := by omega
      rw [hmul, hassoc, ← h1]
      omega
  have h16 := hsum 16
  rw [h16]
  have hmod16 : (k % 16 + 16) * (n % 16) / 16 = (k % 16) * (n % 16) / 16 + n % 16 := by
    have : (k % 16 + 16) * (n % 16) = 16 * (n % 16) + (k % 16) * (n % 16) := by
      rw [Nat.add_mul]; omega
    rw [this, Nat.mul_add_div (by omega)]
    omega
  rw [hmod16]
  have hdn : 16 * (n / 16) + n % 16 = n := Nat.div_add_mod n 16
  omega

/-- Exact closed form for `bitEnd` over `m` full 16-step blocks. -/
theorem bitEnd_blocks (n m : Nat) : bitEnd n (16 * m) = n * m := by
  induction m with
  | zero => simp [bitEnd]
  | succ r ih =>
    have : 16 * (r + 1) = 16 * r + 16 := by omega
    rw [this, bitEnd_add_16, ih, Nat.mul_add, Nat.mul_one]

/-- **Theorem (Exact Tile Bit/Byte/Halfword Count for ALL rates `n/16` bpw):**
    A 256-weight tile holds EXACTLY `16 * n` bits = `2 * n` bytes = `n` `uint16` words. -/
theorem bresenham_tile_bits_exact (n : Nat) :
    bitEnd n TILE_LEN = 16 * n ∧
    bitEnd n TILE_LEN / 8 = 2 * n ∧
    bitEnd n TILE_LEN % 8 = 0 ∧
    bitEnd n TILE_LEN / 16 = n ∧
    bitEnd n TILE_LEN % 16 = 0 := by
  unfold TILE_LEN
  have h : bitEnd n 256 = 16 * n := by
    have := bitEnd_blocks n 16
    simpa [Nat.mul_comm] using this
  rw [h]
  exact ⟨rfl, by omega, by omega, by omega, by omega⟩

/-- **Theorem (Zero-Overlap Contiguous Bit-Slice Partition):**
    For all `n ≥ 16` and every `t < 256`, slice `[bitEnd n t, bitEnd n (t+1))` is
    non-empty, strictly monotone, contiguous, and contained inside `[0, 16 * n)`. -/
theorem bresenham_bit_slice_partition (n t : Nat) (hn : 16 ≤ n) (ht : t < TILE_LEN) :
    bitEnd n t < bitEnd n (t + 1) ∧
    bitEnd n (t + 1) ≤ bitEnd n TILE_LEN := by
  have hlt : bitEnd n t < bitEnd n (t + 1) := by
    show bitEnd n t < bitEnd n t + stepBits n t
    have := stepBits_pos n t hn
    omega
  have hmono : ∀ a b, a ≤ b → bitEnd n a ≤ bitEnd n b := by
    intro a b hab
    induction hab with
    | refl => exact Nat.le_refl _
    | step _ ih =>
      show bitEnd n a ≤ bitEnd n _ + stepBits n _
      omega
  exact ⟨hlt, hmono (t + 1) TILE_LEN ht⟩

/-- Disjointness of any two distinct bit slices `t1 < t2` (`bitEnd n (t1+1) ≤ bitEnd n t2`). -/
theorem bresenham_bit_slice_disjoint (n t1 t2 : Nat) (h : t1 < t2) :
    bitEnd n (t1 + 1) ≤ bitEnd n t2 := by
  have hmono : ∀ a b, a ≤ b → bitEnd n a ≤ bitEnd n b := by
    intro a b hab
    induction hab with
    | refl => exact Nat.le_refl _
    | step _ ih =>
      show bitEnd n a ≤ bitEnd n _ + stepBits n _
      omega
  exact hmono (t1 + 1) t2 h

/-- **Exhaustive Verification Across ALL 57 Fractional Rates (`n = 24..80`, `1.5000..5.0000 bpw`).** -/
theorem bresenham_all_57_rates_exact (n : Nat) (_hlo : 24 ≤ n) (_hhi : n ≤ 80) :
    bitEnd n TILE_LEN = 16 * n ∧
    bitEnd n TILE_LEN / 16 = n ∧
    bitEnd n TILE_LEN % 16 = 0 := by
  have ⟨h1, _, _, h4, h5⟩ := bresenham_tile_bits_exact n
  exact ⟨h1, h4, h5⟩

-- =========================================================================
-- 2. Zero-Overhead `wire_ver=4.1` 1-Byte Header Packing (+0 B)
-- =========================================================================

def packWire41Flags (codebookId nSixteenths : Nat) : Nat :=
  (codebookId &&& 0x3) ||| (((nSixteenths - 24) &&& 0x3F) <<< 2)

def unpackWire41Codebook (flags : Nat) : Nat := flags &&& 0x3
def unpackWire41Rate (flags : Nat) : Nat := ((flags >>> 2) &&& 0x3F) + 24

/-- **Theorem (`wire_ver=4.1` Header Round-Trip, ALL 4 × 64 = 256 Combinations):**
    Packing 2-bit `codebook_id ∈ [0..3]` and 6-bit biased rate `n - 24 ∈ [0..63]`
    (`1.5000..5.4375 bpw`) into one byte round-trips losslessly with `+0 B` overhead. -/
theorem wire41_header_roundtrip_all (cb n : Nat) (hcb : cb ≤ 3) (hlo : 24 ≤ n) (hhi : n ≤ 87) :
    unpackWire41Codebook (packWire41Flags cb n) = cb ∧
    unpackWire41Rate (packWire41Flags cb n) = n ∧
    packWire41Flags cb n < 256 := by
  have hall : (List.range 4).all (fun cb' =>
      (List.range 64).all (fun k =>
        let n' := k + 24
        let fl := packWire41Flags cb' n'
        unpackWire41Codebook fl == cb' && unpackWire41Rate fl == n' && fl < 256)) = true := by
    decide
  rw [List.all_eq_true] at hall
  have h1 := hall cb (List.mem_range.mpr (by omega))
  rw [List.all_eq_true] at h1
  have h2 := h1 (n - 24) (List.mem_range.mpr (by omega))
  have hn : n - 24 + 24 = n := by omega
  simp only [hn, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h2
  exact ⟨h2.1.1, h2.1.2, h2.2⟩

/-- Every one of the `57` fractional rates `1.5000..5.0000 bpw` fits in `wire_ver=4.1`. -/
theorem wire41_covers_all_57_rates (n : Nat) (hlo : 24 ≤ n) (hhi : n ≤ 80) :
    24 ≤ n ∧ n ≤ 87 := by omega

-- =========================================================================
-- 3. `GLM-5.3` MoE Expert `4 KiB` NVMe `io_uring` Slab Alignment
-- =========================================================================

def GLM53_GATE_PARAMS  : Nat := 2048 * 4096
def GLM53_UP_PARAMS    : Nat := 2048 * 4096
def GLM53_DOWN_PARAMS  : Nat := 4096 * 2048
def GLM53_EXP_PARAMS   : Nat := GLM53_GATE_PARAMS + GLM53_UP_PARAMS + GLM53_DOWN_PARAMS
def GLM53_EXP_TILES    : Nat := GLM53_EXP_PARAMS / TILE_LEN
def GLM53_META_FULL_B  : Nat := 36972
def GLM53_META_SHGU_B  : Nat := 20588
def GLM53_EXPERTS_L    : Nat := 288
def NVME_PAGE_B        : Nat := 4096

/-- Raw payload bytes per `GLM-5.3` expert at rate `n/16` bpw. -/
def glm53RawPayloadB (n : Nat) : Nat := GLM53_EXP_TILES * (2 * n)

/-- Padding bytes needed to align `bytes` up to the next `4 KiB` NVMe page boundary. -/
def pad4k (bytes : Nat) : Nat :=
  let r := bytes % NVME_PAGE_B
  if r == 0 then 0 else NVME_PAGE_B - r

/-- Exact `GLM-5.3` expert parameter and tile counts (`25,165,824` params = `98,304` tiles). -/
theorem glm53_expert_shape_exact :
    GLM53_EXP_PARAMS = 25165824 ∧
    GLM53_EXP_TILES = 98304 ∧
    GLM53_EXP_PARAMS % TILE_LEN = 0 := by decide

/-- **Main Theorem (Zero NVMe Pad Waste for ALL `57` Fractional Rates!):**
    For EVERY rate `n/16` bpw (`n : Nat`), `glm53RawPayloadB n = 196,608 * n = 48 * 4096 * n`
    (`48` pages per `1/16 bpw` step; `96` pages per `1/8 bpw` step; `384` pages = `1.5 MiB`
    per `0.5 bpw` step), so `pad4k = 0 B` (`0.0000%` waste) identically! -/
theorem glm53_raw_payload_mod_4096_all_rates (n : Nat) :
    glm53RawPayloadB n = 48 * NVME_PAGE_B * n ∧
    glm53RawPayloadB n % NVME_PAGE_B = 0 ∧
    pad4k (glm53RawPayloadB n) = 0 := by
  have h1 : glm53RawPayloadB n = 48 * NVME_PAGE_B * n := by
    unfold glm53RawPayloadB
    have hconst : GLM53_EXP_TILES * 2 = 48 * NVME_PAGE_B := by decide
    have hassoc : GLM53_EXP_TILES * (2 * n) = (GLM53_EXP_TILES * 2) * n := (Nat.mul_assoc _ _ _).symm
    rw [hassoc, hconst]
  have h2 : glm53RawPayloadB n % NVME_PAGE_B = 0 := by
    rw [h1]
    have hreord : 48 * NVME_PAGE_B * n = NVME_PAGE_B * (48 * n) := by
      calc 48 * NVME_PAGE_B * n
          = NVME_PAGE_B * 48 * n := by rw [Nat.mul_comm 48 NVME_PAGE_B]
        _ = NVME_PAGE_B * (48 * n) := Nat.mul_assoc _ _ _
    rw [hreord, Nat.mul_mod_right]
  have h3 : pad4k (glm53RawPayloadB n) = 0 := by
    unfold pad4k; simp [h2]
  exact ⟨h1, h2, h3⟩

/-- Half-bpw corollary: every `0.5 bpw` step (`n = 8 * m`) is an exact multiple of `1.5 MiB` (`384 × 4 KiB`). -/
theorem glm53_half_bpw_1p5mib_multiple (m : Nat) :
    glm53RawPayloadB (8 * m) = 384 * NVME_PAGE_B * m := by
  have ⟨h1, _, _⟩ := glm53_raw_payload_mod_4096_all_rates (8 * m)
  rw [h1]
  have : 48 * NVME_PAGE_B * (8 * m) = 384 * NVME_PAGE_B * m := by
    calc 48 * NVME_PAGE_B * (8 * m)
        = (48 * NVME_PAGE_B * 8) * m := (Nat.mul_assoc _ _ _).symm
      _ = (48 * 8 * NVME_PAGE_B) * m := by rw [Nat.mul_right_comm 48 NVME_PAGE_B 8]
      _ = 384 * NVME_PAGE_B * m := by rfl
  exact this

/-- Concrete check on all `7` canonical `0.5 bpw` rungs (`2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0`). -/
theorem glm53_canonical_7_rungs_exact :
    glm53RawPayloadB 32 = 6291456  ∧
    glm53RawPayloadB 40 = 7864320  ∧
    glm53RawPayloadB 48 = 9437184  ∧
    glm53RawPayloadB 56 = 11010048 ∧
    glm53RawPayloadB 64 = 12582912 ∧
    glm53RawPayloadB 72 = 14155776 ∧
    glm53RawPayloadB 80 = 15728640 := by decide

/-- Inline metadata (`36,972 B`) forces an identical `3,988 B/expert` `4 KiB` pad waste across ALL rungs! -/
theorem glm53_inline_meta_pad_exact (n : Nat) :
    pad4k (glm53RawPayloadB n + GLM53_META_FULL_B) = 3988 := by
  have ⟨_, hmod, _⟩ := glm53_raw_payload_mod_4096_all_rates n
  unfold pad4k NVME_PAGE_B GLM53_META_FULL_B at *
  have : (glm53RawPayloadB n + 36972) % 4096 = 108 := by omega
  simp [this]

/-- Separating shared `gate/up` metadata into pinned RAM costs `5,929,344 B` (`5.65 MiB/layer`)
    and eliminates `3,988 * 17,280 = 68,912,640 B` (`65.72 MiB`) of NVMe pad waste on `60L × 288E`. -/
theorem glm53_separated_meta_savings :
    GLM53_META_SHGU_B * GLM53_EXPERTS_L = 5929344 ∧
    3988 * (60 * GLM53_EXPERTS_L) = 68912640 := by decide

-- =========================================================================
-- 4. Axiom Audit Receipts
-- =========================================================================
#print axioms dExtraSum_eq_div
#print axioms bresenham_period_sum
#print axioms bresenham_step_binary
#print axioms bresenham_canonical_masks_1_8
#print axioms bresenham_mask16_roundtrip_all_16
#print axioms bresenham_one_eighth_symm
#print axioms bresenham_tile_bits_exact
#print axioms bresenham_bit_slice_partition
#print axioms bresenham_bit_slice_disjoint
#print axioms bresenham_all_57_rates_exact
#print axioms wire41_header_roundtrip_all
#print axioms wire41_covers_all_57_rates
#print axioms glm53_expert_shape_exact
#print axioms glm53_raw_payload_mod_4096_all_rates
#print axioms glm53_half_bpw_1p5mib_multiple
#print axioms glm53_canonical_7_rungs_exact
#print axioms glm53_inline_meta_pad_exact
#print axioms glm53_separated_meta_savings

end XeFITQ.V4.FracRateNVMe
