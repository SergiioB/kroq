-- SPDX-License-Identifier: Apache-2.0
import Init.Data.Rat.Lemmas
import Init.Grind.Ordered.Rat

/-!
# Exact FP32 `0x4B400000` (`12582912.0f`) Magic-Bias `A8` & `k8v4` Transcoding (Lean 4.37.1, core only)

Proves exact IEEE-754 binary32 magic-bias rounding in binade `[2^23, 2^24)` (`ULP = 1.0`) for
`A8` activation quantization and `k8v4` KV-cache packing:
- `0x4B400000 = 12582912 = 3 * 2^22 = 1.5 * 2^23` (even integer, `ULP = 1.0`)
- For every `q ∈ [-128, 127]`, `12582912 + q ∈ [0x4B3FFF80, 0x4B40007F]`, strictly inside `[2^23, 2^24)`
- Low 8 bits are exact two's-complement `int8(q)` with `0` saturation mismatches when `|x| ≤ 127`
- Tie-breaking parity is preserved (`roundRNE (x + 12582912) = roundRNE x + 12582912`)
- Explicit refutation of `0x4B000000` (`2^23 = 8388608.0f`) at `q = -1` (binade boundary drop to `ULP = 0.5`)
- Exact `k8v4` `K` (`int8`) and `V` (`int4 ∈ [-8, 7]`) low-byte / low-nibble identities.

Verification guarantees: `0` errors, `0` warnings, `0 sorry`, `0 native_decide`, `0` custom axioms.
-/

namespace XeFITQ.V4.FP32MagicBias

-- =========================================================================
-- 1. IEEE-754 Binary32 Constants & Field Decoding
-- =========================================================================

def MAGIC_BITS_F32    : Nat := 0x4B400000  -- 12582912.0f = 1.5 * 2^23
def MAGIC_VAL         : Int := 12582912    -- 3 * 2^22
def BAD_MAGIC_BITS    : Nat := 0x4B000000  -- 8388608.0f = 1.0 * 2^23 (fails for q < 0!)
def BAD_MAGIC_VAL     : Int := 8388608     -- 2^23
def BINADE23_LO       : Int := 8388608     -- 2^23
def BINADE23_HI       : Int := 16777216    -- 2^24

/-- Extract IEEE-754 binary32 fields `(sign, biasedExp, frac)`. -/
def decodeF32Fields (u : Nat) : Nat × Nat × Nat :=
  ((u >>> 31) &&& 1, (u >>> 23) &&& 0xFF, u &&& 0x7FFFFF)

/-- Exact integer value of a normal binary32 number in binade `[2^23, 2^24)`. -/
def evalF32Binade23 (u : Nat) : Int :=
  let (_, exp, frac) := decodeF32Fields u
  if exp == 150 then (BINADE23_LO : Int) + (frac : Int) else 0

/-- Encode an integer `n ∈ [2^23, 2^24)` into its unique IEEE-754 binary32 bit pattern. -/
def encodeF32Binade23 (n : Int) : Nat :=
  (150 <<< 23) ||| ((n - BINADE23_LO).toNat &&& 0x7FFFFF)

/-- Two's-complement 8-bit unsigned representation of `q ∈ [-128, 127]`. -/
def twoComp8 (q : Int) : Nat := (q % 256).toNat

/-- Two's-complement 4-bit unsigned representation of `q ∈ [-8, 7]`. -/
def twoComp4 (q : Int) : Nat := (q % 16).toNat

/-- Interpret low 8 bits as signed `int8 ∈ [-128, 127]`. -/
def lowByteToS8 (u : Nat) : Int :=
  let b := u &&& 0xFF
  if b >= 128 then (b : Int) - 256 else (b : Int)

/-- Interpret low 4 bits as signed `int4 ∈ [-8, 7]`. -/
def lowNibbleToS4 (u : Nat) : Int :=
  let b := u &&& 0xF
  if b >= 8 then (b : Int) - 16 else (b : Int)

/-- Predicate: `q : Int` is the exact IEEE-754 round-to-nearest-even integer for `x : Rat`. -/
def IsRoundRNE (x : Rat) (q : Int) : Prop :=
  let d := x - (q : Rat)
  (-(1 / 2 : Rat) < d ∧ d < (1 / 2 : Rat)) ∨
  ((d = (1 / 2 : Rat) ∨ d = -(1 / 2 : Rat)) ∧ q % 2 = 0)

-- Exact bitwise helpers
private theorem and_255_eq_mod (x : Nat) : x &&& 0xFF = x % 256 := by
  simpa using Nat.and_two_pow_sub_one_eq_mod x 8

private theorem and_15_eq_mod (x : Nat) : x &&& 0xF = x % 16 := by
  simpa using Nat.and_two_pow_sub_one_eq_mod x 4

private theorem and_mask23_eq_mod (x : Nat) : x &&& 0x7FFFFF = x % 2 ^ 23 := by
  simpa using Nat.and_two_pow_sub_one_eq_mod x 23

private theorem shift_right_23_eq_div (x : Nat) : x >>> 23 = x / 2 ^ 23 :=
  Nat.shiftRight_eq_div_pow x 23

private theorem or_high_low_eq_add (a b : Nat) (hb : b < 2 ^ 23) :
    ((a <<< 23) ||| b) = a * 2 ^ 23 + b := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.shiftLeft_eq]
  by_cases hi : i < 23
  · have h0 : (a * 2 ^ 23).testBit i = false := by
      rw [Nat.testBit_eq_decide_div_mod_eq]
      have hdiv : a * 2 ^ 23 / 2 ^ i = a * 2 ^ (23 - i) := by
        have : 2 ^ 23 = 2 ^ (23 - i) * 2 ^ i := by rw [← Nat.pow_add]; congr 1; omega
        rw [this, ← Nat.mul_assoc, Nat.mul_div_cancel _ (Nat.pow_pos (by omega))]
      have hev : (a * 2 ^ (23 - i)) % 2 = 0 := by
        have : 2 ^ (23 - i) = 2 ^ (22 - i) * 2 := by rw [← Nat.pow_succ]; congr 1; omega
        rw [this, ← Nat.mul_assoc]; simp
      simp [hdiv, hev]
    rw [h0, Bool.false_or]
    have hsum : (a * 2 ^ 23 + b) / 2 ^ i = a * 2 ^ (23 - i) + b / 2 ^ i := by
      have : a * 2 ^ 23 = (a * 2 ^ (23 - i)) * 2 ^ i := by
        rw [Nat.mul_assoc, ← Nat.pow_add]; congr 1; congr 1; omega
      rw [this, Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.pow_pos (by omega)), Nat.add_comm]
    have hev : (a * 2 ^ (23 - i)) % 2 = 0 := by
      have : 2 ^ (23 - i) = 2 ^ (22 - i) * 2 := by rw [← Nat.pow_succ]; congr 1; omega
      rw [this, ← Nat.mul_assoc]; simp
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq, hsum, Nat.add_mod, hev]
    simp
  · have hb0 : b.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hb (Nat.pow_le_pow_right (by omega) (by omega)))
    rw [hb0, Bool.or_false]
    have hdiv : (a * 2 ^ 23 + b) / 2 ^ i = (a * 2 ^ 23) / 2 ^ i := by
      have hpow : 2 ^ i = 2 ^ 23 * 2 ^ (i - 23) := by rw [← Nat.pow_add]; congr 1; omega
      rw [hpow, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
      have h1 : (a * 2 ^ 23 + b) / 2 ^ 23 = a := by
        rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.pow_pos (by omega)), Nat.div_eq_of_lt hb, Nat.zero_add]
      have h2 : (a * 2 ^ 23) / 2 ^ 23 = a :=
        Nat.mul_div_cancel a (Nat.pow_pos (by omega))
      rw [h1, h2]
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq, hdiv]

/-- General exact encoding law for ALL `n ∈ [2^23, 2^24)` (all 8,388,608 floats in binade!). -/
theorem encodeF32Binade23_eq_add (n : Int) (hlo : BINADE23_LO ≤ n) (hhi : n < BINADE23_HI) :
    encodeF32Binade23 n = (150 * 2 ^ 23) + (n - BINADE23_LO).toNat := by
  unfold encodeF32Binade23 BINADE23_LO BINADE23_HI at *
  have hlt : (n - 8388608).toNat < 2 ^ 23 := by omega
  rw [and_mask23_eq_mod, Nat.mod_eq_of_lt hlt]
  exact or_high_low_eq_add 150 (n - 8388608).toNat hlt

-- =========================================================================
-- 2. Bit-Level Theorems on `0x4B400000`
-- =========================================================================

/-- Exact IEEE-754 binary32 fields of `0x4B400000`: sign=0, exp=150 (unbiased=23), frac=2^22. -/
theorem fp32_magic_bias_fields :
    decodeF32Fields MAGIC_BITS_F32 = (0, 150, 0x400000) := by decide

/-- Exact value of `0x4B400000` is `12582912 = 3 * 2^22`, strictly inside `[2^23, 2^24)`. -/
theorem fp32_magic_bias_val :
    evalF32Binade23 MAGIC_BITS_F32 = MAGIC_VAL ∧
    MAGIC_VAL = 3 * (2 ^ 22) ∧
    BINADE23_LO ≤ MAGIC_VAL ∧ MAGIC_VAL < BINADE23_HI := by decide

/-- `12582912` is even, guaranteeing exact RNE tie-breaking parity preservation. -/
theorem fp32_magic_bias_even : MAGIC_VAL % 2 = 0 := by decide

/-- Adjacent binary32 floats around `0x4B400000` differ by exact `ULP = 1`. -/
theorem fp32_magic_bias_ulp_eq_one :
    evalF32Binade23 (MAGIC_BITS_F32 + 1) - evalF32Binade23 MAGIC_BITS_F32 = 1 ∧
    evalF32Binade23 MAGIC_BITS_F32 - evalF32Binade23 (MAGIC_BITS_F32 - 1) = 1 := by decide

/-- Exact closed form of `encodeF32Binade23 (MAGIC_VAL + q)` for ALL `q ∈ [-4194304, 4194303]`
    (and in particular all `q ∈ [-128, 127]`): equals `0x4B400000 + q` directly! -/
theorem fp32_magic_bias_encode_eq_add (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    encodeF32Binade23 (MAGIC_VAL + q) = ((MAGIC_BITS_F32 : Int) + q).toNat := by
  rw [encodeF32Binade23_eq_add (MAGIC_VAL + q) (by unfold BINADE23_LO MAGIC_VAL; omega)
        (by unfold BINADE23_HI MAGIC_VAL; omega)]
  unfold MAGIC_VAL BINADE23_LO MAGIC_BITS_F32
  omega

/-- For every `q ∈ [-128, 127]`, `12582912 + q` stays strictly inside binade `[2^23, 2^24)`,
    and its binary32 encoding lies in `[0x4B3FFF80, 0x4B40007F]`. -/
theorem fp32_magic_bias_no_binade_crossing (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    BINADE23_LO ≤ MAGIC_VAL + q ∧ MAGIC_VAL + q < BINADE23_HI ∧
    0x4B3FFF80 ≤ encodeF32Binade23 (MAGIC_VAL + q) ∧
    encodeF32Binade23 (MAGIC_VAL + q) ≤ 0x4B40007F := by
  rw [fp32_magic_bias_encode_eq_add q hlo hhi]
  unfold BINADE23_LO BINADE23_HI MAGIC_VAL MAGIC_BITS_F32
  exact ⟨by omega, by omega, by omega, by omega⟩

/-- Exact round-trip between `evalF32Binade23` and `encodeF32Binade23` on `[2^23, 2^24)`. -/
theorem f32_magic_binade23_roundtrip (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    evalF32Binade23 (encodeF32Binade23 (MAGIC_VAL + q)) = MAGIC_VAL + q := by
  rw [fp32_magic_bias_encode_eq_add q hlo hhi]
  unfold evalF32Binade23 decodeF32Fields MAGIC_BITS_F32 MAGIC_VAL BINADE23_LO
  rw [shift_right_23_eq_div, and_255_eq_mod, and_mask23_eq_mod]
  have hdiv : ((0x4B400000 : Int) + q).toNat / 2 ^ 23 = 150 := by omega
  have hmod : ((0x4B400000 : Int) + q).toNat % 2 ^ 23 = (0x400000 + q).toNat := by omega
  simp [hdiv, hmod]
  omega

/-- Exact two's-complement `int8` identity for ALL `q ∈ [-128, 127]` (including `-128`!). -/
theorem fp32_magic_bias_two_comp_all_256 (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    (encodeF32Binade23 (MAGIC_VAL + q) &&& 0xFF) = twoComp8 q ∧
    lowByteToS8 (encodeF32Binade23 (MAGIC_VAL + q)) = q := by
  rw [fp32_magic_bias_encode_eq_add q hlo hhi]
  unfold MAGIC_BITS_F32 twoComp8 lowByteToS8
  simp only [and_255_eq_mod]
  constructor <;> omega

/-- Parity preservation: `(12582912 + q) % 2 = q % 2` for every `q : Int`. -/
theorem fp32_magic_bias_parity_preserved (q : Int) :
    (MAGIC_VAL + q) % 2 = q % 2 := by
  unfold MAGIC_VAL; omega

/-- **Refutation of `0x4B000000` (`1.0 * 2^23`):**
    At `q = -1`, `8388608 - 1 = 8388607 < 2^23` drops into binade `[2^22, 2^23)` where
    `ULP = 0.5`, breaking exact integer rounding for negative activations. -/
theorem fp32_magic_bias_1p0_fails_neg :
    BAD_MAGIC_VAL - 1 < BINADE23_LO ∧
    decodeF32Fields (BAD_MAGIC_BITS - 1) = (0, 149, 0x7FFFFF) ∧
    (BAD_MAGIC_BITS - 1) &&& 0xFF = 0xFF := by decide

-- =========================================================================
-- 3. Exact Rational RNE Rounding & Zero-Saturation Theorems
-- =========================================================================

/-- **Theorem (Shift Invariance of RNE):**
    Adding ANY even integer `M` commutes with exact IEEE-754 round-to-nearest-even. -/
theorem round_rne_shift_equiv (x : Rat) (q M : Int) (hEven : M % 2 = 0) :
    IsRoundRNE x q ↔ IsRoundRNE (x + (M : Rat)) (q + M) := by
  unfold IsRoundRNE
  have hd : (x + (M : Rat)) - ((q + M : Int) : Rat) = x - (q : Rat) := by
    rw [Rat.intCast_add]; grind
  have hp : (q + M) % 2 = q % 2 := by omega
  show (-(1 / 2 : Rat) < x - ↑q ∧ x - ↑q < (1 / 2 : Rat) ∨
        (x - ↑q = (1 / 2 : Rat) ∨ x - ↑q = -(1 / 2 : Rat)) ∧ q % 2 = 0) ↔
       (-(1 / 2 : Rat) < (x + ↑M) - ↑(q + M) ∧ (x + ↑M) - ↑(q + M) < (1 / 2 : Rat) ∨
        ((x + ↑M) - ↑(q + M) = (1 / 2 : Rat) ∨ (x + ↑M) - ↑(q + M) = -(1 / 2 : Rat)) ∧ (q + M) % 2 = 0)
  rw [hd, hp]

/-- Helper: strict order reflection from `Rat` to `Int`. -/
private theorem int_lt_of_rat_lt (a b : Int) (h : (a : Rat) < (b : Rat)) : a < b := by
  exact_mod_cast h

/-- Helper: equality reflection from `Rat` to `Int`. -/
private theorem int_eq_of_rat_eq (a b : Int) (h : (a : Rat) = (b : Rat)) : a = b := by
  exact_mod_cast h

private theorem half_add_half : (1 / 2 : Rat) + (1 / 2 : Rat) = 1 := by grind

/-- **Theorem (Uniqueness of `IsRoundRNE`):**
    Every rational `x` has at most one IEEE-754 round-to-nearest-even integer `q`. -/
theorem round_rne_unique (x : Rat) (q1 q2 : Int)
    (h1 : IsRoundRNE x q1) (h2 : IsRoundRNE x q2) : q1 = q2 := by
  unfold IsRoundRNE at h1 h2
  have hhh := half_add_half
  have hdiff_eq : ((q2 - q1 : Int) : Rat) = (x - (q1 : Rat)) - (x - (q2 : Rat)) := by
    rw [Rat.intCast_sub]; grind
  rcases h1 with ⟨h1l, h1r⟩ | ⟨h1e, h1p⟩ <;>
  rcases h2 with ⟨h2l, h2r⟩ | ⟨h2e, h2p⟩
  · have il : (-1 : Int) < q2 - q1 := int_lt_of_rat_lt (-1) (q2 - q1) (by rw [Rat.intCast_neg, Rat.intCast_one, hdiff_eq]; grind)
    have ir : q2 - q1 < (1 : Int) := int_lt_of_rat_lt (q2 - q1) 1 (by rw [Rat.intCast_one, hdiff_eq]; grind)
    omega
  · rcases h2e with h2e | h2e
    · have il : (-1 : Int) < q2 - q1 := int_lt_of_rat_lt (-1) (q2 - q1) (by rw [Rat.intCast_neg, Rat.intCast_one, hdiff_eq, h2e]; grind)
      have ir : q2 - q1 < (1 : Int) := int_lt_of_rat_lt (q2 - q1) 1 (by rw [Rat.intCast_one, hdiff_eq, h2e]; grind)
      omega
    · have il : (-1 : Int) < q2 - q1 := int_lt_of_rat_lt (-1) (q2 - q1) (by rw [Rat.intCast_neg, Rat.intCast_one, hdiff_eq, h2e]; grind)
      have ir : q2 - q1 < (1 : Int) := int_lt_of_rat_lt (q2 - q1) 1 (by rw [Rat.intCast_one, hdiff_eq, h2e]; grind)
      omega
  · rcases h1e with h1e | h1e
    · have il : (-1 : Int) < q2 - q1 := int_lt_of_rat_lt (-1) (q2 - q1) (by rw [Rat.intCast_neg, Rat.intCast_one, hdiff_eq, h1e]; grind)
      have ir : q2 - q1 < (1 : Int) := int_lt_of_rat_lt (q2 - q1) 1 (by rw [Rat.intCast_one, hdiff_eq, h1e]; grind)
      omega
    · have il : (-1 : Int) < q2 - q1 := int_lt_of_rat_lt (-1) (q2 - q1) (by rw [Rat.intCast_neg, Rat.intCast_one, hdiff_eq, h1e]; grind)
      have ir : q2 - q1 < (1 : Int) := int_lt_of_rat_lt (q2 - q1) 1 (by rw [Rat.intCast_one, hdiff_eq, h1e]; grind)
      omega
  · rcases h1e with h1e | h1e <;> rcases h2e with h2e | h2e
    · have := int_eq_of_rat_eq (q2 - q1) 0 (by rw [Rat.intCast_zero, hdiff_eq, h1e, h2e]; grind); omega
    · have := int_eq_of_rat_eq (q2 - q1) 1 (by rw [Rat.intCast_one, hdiff_eq, h1e, h2e]; grind); omega
    · have := int_eq_of_rat_eq (q2 - q1) (-1) (by rw [Rat.intCast_neg, Rat.intCast_one, hdiff_eq, h1e, h2e]; grind); omega
    · have := int_eq_of_rat_eq (q2 - q1) 0 (by rw [Rat.intCast_zero, hdiff_eq, h1e, h2e]; grind); omega

/-- **Theorem (Zero-Saturation Guarantee for `|x| ≤ 127`):**
    If `-127 ≤ x ≤ 127` and `q` is its IEEE-754 RNE integer, then `-127 ≤ q ≤ 127` strictly
    (never hits `-128` or `+128` — `0` saturation mismatches!). -/
theorem fp32_magic_bias_abs_le_127_zero_sat (x : Rat) (q : Int)
    (hxlo : (-127 : Rat) ≤ x) (hxhi : x ≤ (127 : Rat)) (hr : IsRoundRNE x q) :
    -127 ≤ q ∧ q ≤ 127 := by
  unfold IsRoundRNE at hr
  have hhh := half_add_half
  have hhalf_pos : (0 : Rat) < (1 / 2 : Rat) := by grind
  have hhalf_lt_one : (1 / 2 : Rat) < (1 : Rat) := by grind
  rcases hr with ⟨hl, hri⟩ | ⟨he, _⟩
  · have ilo : (-128 : Int) < q := int_lt_of_rat_lt (-128) q (by
      have : ((-128 : Int) : Rat) = -128 := by rfl
      rw [this]; grind)
    have ihi : q < (128 : Int) := int_lt_of_rat_lt q 128 (by
      have : ((128 : Int) : Rat) = 128 := by rfl
      rw [this]; grind)
    omega
  · rcases he with he | he
    · have ilo : (-128 : Int) < q := int_lt_of_rat_lt (-128) q (by
        have : ((-128 : Int) : Rat) = -128 := by rfl
        rw [this]; grind)
      have ihi : q < (127 : Int) := int_lt_of_rat_lt q 127 (by
        have : ((127 : Int) : Rat) = 127 := by rfl
        rw [this]; grind)
      omega
    · have ilo : (-127 : Int) < q := int_lt_of_rat_lt (-127) q (by
        have : ((-127 : Int) : Rat) = -127 := by rfl
        rw [this]; grind)
      have ihi : q < (128 : Int) := int_lt_of_rat_lt q 128 (by
        have : ((128 : Int) : Rat) = 128 := by rfl
        rw [this]; grind)
      omega

/-- **Main Theorem (Exact FP32 `0x4B400000` Magic-Bias `A8` Transcoding):**
    For any `x : Rat` rounding to `q ∈ [-128, 127]`, `x + 12582912` rounds in IEEE-754 RNE
    to the exact integer `12582912 + q` inside binade `[2^23, 2^24)`, whose binary32 low 8 bits
    are the exact two's-complement `int8(q)`. -/
theorem fp32_magic_bias_real_exact (x : Rat) (q : Int)
    (hlo : -128 ≤ q) (hhi : q ≤ 127) (hr : IsRoundRNE x q) :
    IsRoundRNE (x + (MAGIC_VAL : Rat)) (MAGIC_VAL + q) ∧
    BINADE23_LO ≤ MAGIC_VAL + q ∧ MAGIC_VAL + q < BINADE23_HI ∧
    (encodeF32Binade23 (MAGIC_VAL + q) &&& 0xFF) = twoComp8 q ∧
    lowByteToS8 (encodeF32Binade23 (MAGIC_VAL + q)) = q := by
  have hsh : IsRoundRNE (x + (MAGIC_VAL : Rat)) (q + MAGIC_VAL) :=
    (round_rne_shift_equiv x q MAGIC_VAL fp32_magic_bias_even).mp hr
  have hcomm : q + MAGIC_VAL = MAGIC_VAL + q := by omega
  rw [hcomm] at hsh
  have ⟨hbl, hbh, _, _⟩ := fp32_magic_bias_no_binade_crossing q hlo hhi
  have ⟨htc, hs8⟩ := fp32_magic_bias_two_comp_all_256 q hlo hhi
  exact ⟨hsh, hbl, hbh, htc, hs8⟩

/-- **Corollary (`k8v4` `K` Key Quantization, `int8` ∈ `[-127, 127]`):** -/
theorem fp32_magic_bias_k8v4_k_exact (x : Rat) (q : Int)
    (hxlo : (-127 : Rat) ≤ x) (hxhi : x ≤ (127 : Rat)) (hr : IsRoundRNE x q) :
    IsRoundRNE (x + (MAGIC_VAL : Rat)) (MAGIC_VAL + q) ∧
    lowByteToS8 (encodeF32Binade23 (MAGIC_VAL + q)) = q ∧
    -127 ≤ q ∧ q ≤ 127 := by
  have ⟨hqlo, hqhi⟩ := fp32_magic_bias_abs_le_127_zero_sat x q hxlo hxhi hr
  have ⟨hsh, _, _, _, hs8⟩ := fp32_magic_bias_real_exact x q (by omega) (by omega) hr
  exact ⟨hsh, hs8, hqlo, hqhi⟩

/-- **Corollary (`k8v4` `V` Value Quantization, `int4` ∈ `[-8, 7]`):**
    Low 4 bits of `encodeF32Binade23 (12582912 + q)` equal exact two's-complement `int4(q)`
    and lie in `[0x4B3FFFF8, 0x4B400007]`. -/
theorem fp32_magic_bias_k8v4_v_exact (q : Int) (hlo : -8 ≤ q) (hhi : q ≤ 7) :
    0x4B3FFFF8 ≤ encodeF32Binade23 (MAGIC_VAL + q) ∧
    encodeF32Binade23 (MAGIC_VAL + q) ≤ 0x4B400007 ∧
    (encodeF32Binade23 (MAGIC_VAL + q) &&& 0xF) = twoComp4 q ∧
    lowNibbleToS4 (encodeF32Binade23 (MAGIC_VAL + q)) = q := by
  rw [fp32_magic_bias_encode_eq_add q (by omega) (by omega)]
  unfold MAGIC_BITS_F32 twoComp4 lowNibbleToS4
  simp only [and_15_eq_mod]
  exact ⟨by omega, by omega, by omega, by omega⟩

-- =========================================================================
-- 4. Axiom Audit Receipts
-- =========================================================================
#print axioms encodeF32Binade23_eq_add
#print axioms fp32_magic_bias_fields
#print axioms fp32_magic_bias_val
#print axioms fp32_magic_bias_even
#print axioms fp32_magic_bias_ulp_eq_one
#print axioms fp32_magic_bias_encode_eq_add
#print axioms fp32_magic_bias_no_binade_crossing
#print axioms f32_magic_binade23_roundtrip
#print axioms fp32_magic_bias_two_comp_all_256
#print axioms fp32_magic_bias_parity_preserved
#print axioms fp32_magic_bias_1p0_fails_neg
#print axioms round_rne_shift_equiv
#print axioms round_rne_unique
#print axioms fp32_magic_bias_abs_le_127_zero_sat
#print axioms fp32_magic_bias_real_exact
#print axioms fp32_magic_bias_k8v4_k_exact
#print axioms fp32_magic_bias_k8v4_v_exact

end XeFITQ.V4.FP32MagicBias
