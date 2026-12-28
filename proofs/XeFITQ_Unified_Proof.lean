-- SPDX-License-Identifier: Apache-2.0
import Init.Data.Rat.Lemmas
import Init.Data.List.FinRange
import Init.Grind.Ordered.Linarith
import Init.Grind.Ordered.Rat

/-!
# XeFITQ-KFC (`XeApex-v3`) Unified Formal Proof — Lean 4.37.1, core only

Verification environment: `leanprover/lean4` **v4.37.1** with **no Mathlib, no Batteries, no Std**
(the toolchain ships `Init` + `Lean` only: no `Finset`, no big operators, no `Matrix`, no `Real`,
no `ring`/`linarith`/`norm_num`). Every summation primitive below is therefore built from scratch
on `List`. Real-valued statements are formalised over `ℚ` (exact). Finite identities are closed by
the kernel with `decide` (0 axioms); `native_decide` is never used.

Guarantees: `0` errors, `0` warnings, `0 sorry`, `0` custom axioms (`#print axioms` at the end).

## What is proved — and what is *refuted* (this file is a review, not a rubber stamp)

**Section 1 — FITQ 2.0 ladder and `fixed_v1`:** all 15 codes are symmetric about `centre = q_max/2`;
the 12 unbiased codes have `q_max ≤ 57` (direct signed `s8`), the 3 biased codes lower exactly via
`q ^ 0x80 = q - 128`; the factored-`centre` epilogue is an exact algebraic identity; the `int32`
DPAS accumulator and the activation-sum accumulator cannot overflow for `K ≤ 26,624` on any code
(the largest fan-ins certified for each code class, `296,654` unbiased and `132,104` biased, are
also computed); split-`K` is bit-associative (`0-ULP`); the Vernier `O(1)` fine selection is an
exact arg-min; an asymmetric `centre` is an exact penalty of `|I|·β²` — *under an assumed* zero-sum
residual (the zero sum is a hypothesis, not derived from an odd quantizer).

**Section 2 — coupled two-sided `s_row` refit:** `M = H_out ⊙ (Q H_in Qᵀ)` is symmetric PSD
(Schur product); the objective is an exact quadratic `c₀ - 2αᵀb + αᵀMα`; the *exact* coupled
solution is a global minimiser and never loses to `α = 1` (curing the `0/64` one-sided rejection);
a **proximal** damped solution `(M+λI)α = b + λ·1` is monotone, with the exact decrease
`(1−α)ᵀM(1−α) + 2λ‖1−α‖²` — strictly decreasing when `λ > 0` and `α ≠ 1` on `I`, but only weakly
when `λ = 0` (tight instance). **Refuted:** the *Tikhonov* (toward `0`) damped solution
`(M+λI)α = b` is **not** monotone — an explicit instance increases the objective by `1/4`.

**Section 3 — MCKP:** a Lagrangian certificate gives global optimality for *any* index set (experts
or rows), the λ-band `c_e/2^{r_e+1} ≤ λ ≤ c_e/2^{r_e}` certifies it, and the allocation dominates
uniform at iso-footprint. **Refuted:** the "dual win" — at iso-footprint the router-aware
allocation **raises** expected bytes/token (explicit instance: KL `×0.625`, bytes `×1.267`).
Under an iso-**bandwidth** constraint router frequency cancels exactly (only Fisher matters).

**Section 4 — scale:** the WI-FS-LRC break-even is the threshold `φ > 1 - gain⁻¹` (with the model
inputs `gain = 4^C` and `C = lrcCost b r N K = b·r·(N+K)/(NK)` it reads `Φ(r) > 1 - 4^{-C}`; only
`lrcCost` and the threshold law are theorems, `gain = 4^C` is not); exact `s_row` makes per-row
*relative* error scale invariant (eliminating the unweighted row-scale penalty of `rot_out = 1`);
the *residual* penalty under a two-sided `H_out` is exactly the pairwise alignment of `diag(H_out)`
with row energy (zero for one-sided `H_out ∝ I`); block rotation removes exactly the within-block part.

**Section 5 — adversarial:** KFC sensitivity pre-scaling leaves the weighted objective and the
de-scaled reconstruction unchanged under `rot_out = 1` + exact `s_row` **when the code grid `Q` is
held fixed** (no re-quantization of `γW`); *if* the quantizer is exactly 1-homogeneous (`Q' = γQ`)
even `s_row` is unchanged — an assumption real trellis quantizers only meet up to grid rounding;
a sparse outlier sidecar and the LRC obey the same break-even law.

**Section 6 — multi-domain minimax MCKP and joint calibration:** for `D` domains the worst-case
distortion is the support function of the simplex, `max_d L_d = sup_{w ∈ Δ_D} ∑_d w_d L_d` (epigraph
dual), and weak duality `sup_w inf_r ∑_d w_d L_d(r) ≤ inf_r max_d L_d(r)` holds; a weighted
multi-domain MCKP *is* a single-domain MCKP with `w`-averaged Fisher costs, so the Section 3
`λ`-band certifies minimax-optimal allocations; metadata bits routed to any layer with strictly
positive marginal gain strictly lower the total distortion at identical `eff_bpw`. **Refuted:** the
uniform average `w = (1/2, 1/2)` as a proxy for the worst domain — an explicit 2-layer, 2-domain
instance where the uniform-average allocation loses on Domain 2 while the minimax allocation beats
the uniform baseline on both domains.
-/


namespace XeFITQ

/-! ## Section 0a: ordered-field toolkit for ℚ

`grind` in this toolchain handles ring identities and *linear* arithmetic over hypotheses, but it
does not derive non-linear order facts such as `0 ≤ a * a`, so those are proved explicitly. -/

theorem rat_sq_nonneg (a : Rat) : 0 ≤ a * a := by
  rcases Rat.nonneg_total a with h | h
  · exact Rat.mul_nonneg h h
  · have h2 : 0 ≤ (-a) * (-a) := Rat.mul_nonneg h h
    have hn0 : -a * -a = a * a := by grind
    rw [hn0] at h2
    exact h2

theorem rat_pos_of_nonneg_of_ne (a : Rat) (h : 0 ≤ a) (hne : a ≠ 0) : 0 < a :=
  Rat.lt_of_le_of_ne h (Ne.symm hne)

theorem rat_sq_pos_of_ne (a : Rat) (h : a ≠ 0) : 0 < a * a := by
  rcases Rat.nonneg_total a with hpos | hneg
  · exact Rat.mul_pos (rat_pos_of_nonneg_of_ne _ hpos h) (rat_pos_of_nonneg_of_ne _ hpos h)
  · have hle : a ≤ 0 := by
      have h1 := Rat.neg_le_neg (a := 0) (b := -a) hneg
      rw [Rat.neg_neg, Rat.neg_zero] at h1
      exact h1
    have hn : a < 0 := Rat.lt_of_le_of_ne hle h
    have hna : 0 < -a := by
      have h1 := Rat.neg_lt_neg (a := a) (b := 0) hn
      rw [Rat.neg_zero] at h1
      exact h1
    have h2 : 0 < (-a) * (-a) := Rat.mul_pos hna hna
    have hn0 : -a * -a = a * a := by grind
    rw [hn0] at h2
    exact h2

theorem rat_lt_trans {a b c : Rat} (h1 : a < b) (h2 : b < c) : a < c := by
  refine Rat.lt_of_le_of_ne (Rat.le_trans (Rat.le_of_lt h1) (Rat.le_of_lt h2)) ?_
  intro e
  have h2' : b < a := by rw [e]; exact h2
  have hab : a = b := Rat.le_antisymm (Rat.le_of_lt h1) (Rat.le_of_lt h2')
  rw [hab] at h1
  exact Rat.lt_irrefl h1

theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  Rat.le_trans (Rat.add_le_add_right.mpr h1) (Rat.add_le_add_left.mpr h2)

theorem rat_add_lt_add {a b c d : Rat} (h1 : a < b) (h2 : c < d) : a + c < b + d :=
  rat_lt_trans (Rat.add_lt_add_right.mpr h1) (Rat.add_lt_add_left.mpr h2)

theorem rat_eq_zero_of_nonpos (x : Rat) (h1 : 0 ≤ x) (h2 : x ≤ 0) : x = 0 := Rat.le_antisymm h2 h1

/-! ## Section 0b: list-indexed finite sums over ℚ (replaces the absent `Finset` API) -/

/-- Fold-add over a list of rationals. -/
def lsum : List Rat → Rat
  | [] => 0
  | x :: xs => x + lsum xs

/-- `LS I f` is the finite sum `∑_{i ∈ I} f i` over an explicit index list `I`. -/
def LS {ι : Type} (I : List ι) (f : ι → Rat) : Rat := lsum (I.map f)

@[simp] theorem LS_nil {ι : Type} (f : ι → Rat) : LS ([] : List ι) f = 0 := rfl

@[simp] theorem LS_cons {ι : Type} (i : ι) (I : List ι) (f : ι → Rat) :
    LS (i :: I) f = f i + LS I f := rfl

theorem LS_append {ι : Type} (I J : List ι) (f : ι → Rat) :
    LS (I ++ J) f = LS I f + LS J f := by
  induction I with
  | nil => simp only [List.nil_append, LS_nil, Rat.zero_add]
  | cons x xs ih => simp only [List.cons_append, LS_cons, ih]; grind

theorem LS_congr {ι : Type} {f g : ι → Rat} (I : List ι) (h : ∀ i ∈ I, f i = g i) :
    LS I f = LS I g := by
  induction I with
  | nil => rfl
  | cons x xs ih =>
    simp only [LS_cons]
    rw [h x (by simp), ih (fun i hi => h i (by simp [hi]))]

theorem LS_congr' {ι : Type} {f g : ι → Rat} (I : List ι) (h : ∀ i, f i = g i) :
    LS I f = LS I g :=
  LS_congr I (fun i _ => h i)

theorem LS_add {ι : Type} (f g : ι → Rat) (I : List ι) :
    LS I (fun i => f i + g i) = LS I f + LS I g := by
  induction I with
  | nil => simp only [LS_nil, Rat.zero_add]
  | cons x xs ih => simp only [LS_cons, ih]; grind

theorem LS_sub {ι : Type} (f g : ι → Rat) (I : List ι) :
    LS I (fun i => f i - g i) = LS I f - LS I g := by
  induction I with
  | nil => simp only [LS_nil, Rat.sub_self]
  | cons x xs ih => simp only [LS_cons, ih]; grind

theorem LS_const_mul {ι : Type} (c : Rat) (f : ι → Rat) (I : List ι) :
    LS I (fun i => c * f i) = c * LS I f := by
  induction I with
  | nil => simp only [LS_nil, Rat.mul_zero]
  | cons x xs ih => simp only [LS_cons, ih]; grind

theorem LS_mul_const {ι : Type} (c : Rat) (f : ι → Rat) (I : List ι) :
    LS I (fun i => f i * c) = LS I f * c := by
  induction I with
  | nil => simp only [LS_nil, Rat.zero_mul]
  | cons x xs ih => simp only [LS_cons, ih]; grind

@[simp] theorem LS_const {ι : Type} (c : Rat) (I : List ι) :
    LS I (fun _ => c) = (I.length : Rat) * c := by
  induction I with
  | nil => simp only [LS_nil, List.length_nil]; grind
  | cons x xs ih => simp only [LS_cons, List.length_cons, ih]; grind

/-- Fubini: the order of two nested list sums can be swapped. -/
theorem LS_comm {ι κ : Type} (I : List ι) (J : List κ) (F : ι → κ → Rat) :
    LS I (fun i => LS J (fun j => F i j)) = LS J (fun j => LS I (fun i => F i j)) := by
  induction I with
  | nil => simp only [LS_nil]; rw [LS_const]; grind
  | cons x xs ih => simp only [LS_cons, ih, ← LS_add]

/-- Transposition: `∑_i ∑_j F i j = ∑_i ∑_j F j i`. -/
theorem LS_swap {ι : Type} (I : List ι) (F : ι → ι → Rat) :
    LS I (fun i => LS I (fun j => F i j)) = LS I (fun i => LS I (fun j => F j i)) :=
  LS_comm I I F

/-- Push an inner sum through a left factor: `∑_i u_i · (∑_d g_{d,i}) = ∑_d ∑_i u_i g_{d,i}`. -/
theorem LS_pushmul {ι δ : Type} (u : ι → Rat) (I : List ι) (D : List δ) (g : δ → ι → Rat) :
    LS I (fun i => u i * LS D (fun d => g d i)) = LS D (fun d => LS I (fun i => u i * g d i)) := by
  rw [LS_congr I (fun i _ => (LS_const_mul (u i) (fun d => g d i) D).symm), LS_comm]

/-- Push an inner sum through a right factor. -/
theorem LS_pushmul_right {ι δ : Type} (I : List ι) (D : List δ) (g : δ → ι → Rat) (u : ι → Rat) :
    LS I (fun i => LS D (fun d => g d i) * u i) = LS D (fun d => LS I (fun i => g d i * u i)) := by
  rw [LS_congr I (fun i _ => (LS_mul_const (u i) (fun d => g d i) D).symm), LS_comm]

/-- Product of two sums = double sum of products. -/
theorem LS_mul_LS {ι κ : Type} (I : List ι) (J : List κ) (f : ι → Rat) (g : κ → Rat) :
    LS I f * LS J g = LS I (fun i => LS J (fun j => f i * g j)) := by
  rw [LS_congr I (fun i _ => LS_const_mul (f i) g J)]
  exact (LS_mul_const (LS J g) f I).symm

theorem LS_nonneg {ι : Type} (f : ι → Rat) (I : List ι) (h : ∀ i ∈ I, 0 ≤ f i) : 0 ≤ LS I f := by
  induction I with
  | nil => simp only [LS_nil, Rat.le_refl]
  | cons x xs ih =>
    simp only [LS_cons]
    exact Rat.add_nonneg (h x (by simp)) (ih (fun i hi => h i (by simp [hi])))

theorem LS_le {ι : Type} (f g : ι → Rat) (I : List ι) (h : ∀ i ∈ I, f i ≤ g i) :
    LS I f ≤ LS I g := by
  induction I with
  | nil => simp only [LS_nil, Rat.le_refl]
  | cons x xs ih =>
    simp only [LS_cons]
    exact rat_add_le_add (h x (by simp)) (ih (fun i hi => h i (by simp [hi])))

theorem LS_eq_zero {ι : Type} (f : ι → Rat) (I : List ι) (h : ∀ i ∈ I, f i = 0) : LS I f = 0 := by
  rw [LS_congr I h]
  simp

theorem LS_sq_nonneg {ι : Type} (f : ι → Rat) (I : List ι) : 0 ≤ LS I (fun i => f i * f i) :=
  LS_nonneg _ I (fun i _ => rat_sq_nonneg (f i))

/-- A sum of squares is zero only when every term is zero. -/
theorem LS_sq_eq_zero {ι : Type} (f : ι → Rat) (I : List ι)
    (h : LS I (fun i => f i * f i) = 0) : ∀ i ∈ I, f i = 0 := by
  induction I with
  | nil => intro i hi; simp at hi
  | cons x xs ih =>
    intro i hi
    simp only [LS_cons] at h
    have hx : 0 ≤ f x * f x := rat_sq_nonneg (f x)
    have hrest : 0 ≤ LS xs (fun j => f j * f j) := LS_sq_nonneg f xs
    have hx0 : f x * f x = 0 := rat_eq_zero_of_nonpos _ hx (by grind)
    have hfx : f x = 0 := by
      rcases (Rat.mul_eq_zero).mp hx0 with h1 | h1 <;> exact h1
    rcases List.mem_cons.mp hi with heq | hmem
    · exact heq ▸ hfx
    · refine ih ?_ i hmem
      exact rat_eq_zero_of_nonpos _ hrest (by grind)


/-! ## Section 1: FITQ 2.0 code ladder, signed `s8` lowering, factored `centre`, `fixed_v1` -/

/-- One FITQ 2.0 code. A weight is reconstructed as `((q - centre) * unit) * s_row` with
`q = sc·c + δ·f`, `c ∈ [0, cMax]`, `f ∈ [0, fMax]`, `qMax = sc·cMax + δ·fMax`, `centre = qMax / 2`
(stored doubled as `ctr2 = 2·centre`), nominal rate `rate4 = 4·bpw`, and `biased` flagging the three
codes (`fq5`, `fq5p5`, `fq6`) whose `q` exceeds `127` and are lowered through `q ^ 0x80`. -/
structure FitqCode where
  rate4 : Nat
  cMax : Nat
  sc : Nat
  delta : Nat
  fMax : Nat
  qMax : Nat
  ctr2 : Nat
  biased : Bool
  deriving Repr

/-- The level `q = sc·c + δ·f` of a coarse word `c` and fine word `f`. -/
def FitqCode.q (cd : FitqCode) (c f : Nat) : Nat := cd.sc * c + cd.delta * f

/-- The 15 normative FITQ 2.0 codes (`FORMAT.md §2`), in ladder order `fq0p5 … fq6`. -/
def fitqCodes : List FitqCode :=
  [ { rate4 := 2,  cMax := 3,  sc := 1, delta := 0, fMax := 0,  qMax := 3,   ctr2 := 3,   biased := false },
    { rate4 := 3,  cMax := 2,  sc := 1, delta := 0, fMax := 0,  qMax := 2,   ctr2 := 2,   biased := false },
    { rate4 := 4,  cMax := 15, sc := 1, delta := 0, fMax := 0,  qMax := 15,  ctr2 := 15,  biased := false },
    { rate4 := 5,  cMax := 30, sc := 1, delta := 0, fMax := 0,  qMax := 30,  ctr2 := 30,  biased := false },
    { rate4 := 6,  cMax := 30, sc := 1, delta := 0, fMax := 0,  qMax := 30,  ctr2 := 30,  biased := false },
    { rate4 := 7,  cMax := 30, sc := 1, delta := 0, fMax := 0,  qMax := 30,  ctr2 := 30,  biased := false },
    { rate4 := 8,  cMax := 45, sc := 1, delta := 0, fMax := 0,  qMax := 45,  ctr2 := 45,  biased := false },
    { rate4 := 10, cMax := 45, sc := 1, delta := 0, fMax := 0,  qMax := 45,  ctr2 := 45,  biased := false },
    { rate4 := 12, cMax := 30, sc := 1, delta := 8, fMax := 1,  qMax := 38,  ctr2 := 38,  biased := false },
    { rate4 := 14, cMax := 30, sc := 1, delta := 4, fMax := 3,  qMax := 42,  ctr2 := 42,  biased := false },
    { rate4 := 16, cMax := 45, sc := 1, delta := 4, fMax := 3,  qMax := 57,  ctr2 := 57,  biased := false },
    { rate4 := 18, cMax := 45, sc := 1, delta := 4, fMax := 3,  qMax := 57,  ctr2 := 57,  biased := false },
    { rate4 := 20, cMax := 45, sc := 4, delta := 7, fMax := 7,  qMax := 229, ctr2 := 229, biased := true },
    { rate4 := 22, cMax := 45, sc := 3, delta := 4, fMax := 15, qMax := 195, ctr2 := 195, biased := true },
    { rate4 := 24, cMax := 60, sc := 3, delta := 4, fMax := 15, qMax := 240, ctr2 := 240, biased := true } ]

theorem fitqCodes_length : fitqCodes.length = 15 := by decide

/-- The `i`-th FITQ 2.0 code. -/
def fitq (i : Fin 15) : FitqCode := fitqCodes[i.val]

/-- Bound on the absolute value of the signed `int8` DPAS operand after lowering: `q` itself for
the 12 unbiased codes, `128` for the 3 biased codes (since `q ^ 0x80 = q - 128`). -/
def fitqOper (i : Fin 15) : Nat := if (fitq i).biased then 128 else (fitq i).qMax

/-- Table soundness, checked exhaustively by the kernel over all 15 codes. -/
theorem fitq_ladder_table : ∀ i : Fin 15,
    (fitq i).qMax = (fitq i).sc * (fitq i).cMax + (fitq i).delta * (fitq i).fMax ∧
    (fitq i).ctr2 = (fitq i).qMax ∧
    ((fitq i).biased = false ∧ (fitq i).qMax ≤ 57 ∨
      (fitq i).biased = true ∧ 128 < (fitq i).qMax ∧ (fitq i).qMax ≤ 255) := by
  decide

/-- The ladder's rates in bits per weight (as `4·bpw`). -/
theorem fitq_ladder_rates : (List.finRange 15).map (fun i => (fitq i).rate4) =
    [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24] := by decide

/-- Exactly 12 codes are unbiased and 3 are biased. -/
theorem fitq_ladder_counts : ((List.finRange 15).filter (fun i => !(fitq i).biased)).length = 12 ∧
    ((List.finRange 15).filter (fun i => (fitq i).biased)).length = 3 := by decide

/-- **Every one of the 15 FITQ 2.0 codebooks is exactly symmetric about `centre = qMax / 2`**:
for every reachable level `q` its mirror `qMax - q` is reachable too (witness: `(cMax - c, fMax - f)`). -/
theorem fitq_codebook_symmetric : ∀ i : Fin 15, ∀ c : Fin ((fitq i).cMax + 1), ∀ f : Fin ((fitq i).fMax + 1),
    (fitq i).sc * ((fitq i).cMax - c.val) + (fitq i).delta * ((fitq i).fMax - f.val) =
      (fitq i).qMax - ((fitq i).sc * c.val + (fitq i).delta * f.val) := by
  decide

/-- Two's-complement reading of an 8-bit pattern as a signed integer. -/
def s8 (u : Nat) : Int := if u % 256 < 128 then Int.ofNat (u % 256) else Int.ofNat (u % 256) - 256

set_option maxRecDepth 20000 in
/-- **Direct signed `s8`**: every `q ∈ [0, 127]` is its own `int8` operand (no bias flip). -/
theorem s8_direct : ∀ q : Fin 128, s8 q.val = Int.ofNat q.val := by decide

set_option maxRecDepth 20000 in
/-- **`q ^ 0x80` bias lowering is exact**: for every byte `q`, the XOR-flipped pattern read as
signed `int8` equals `q - 128`, so the effective centre is `centre - 128`. -/
theorem s8_xor_bias : ∀ q : Fin 256, s8 (q.val ^^^ 128) = Int.ofNat q.val - 128 := by decide

/-- Integer dot product (the `fixed_v1` DPAS accumulator) and integer sum. -/
def dotI : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotI xs ys

def sumI : List Int → Int
  | [] => 0
  | x :: xs => x + sumI xs

/-- **Factored-`centre` identity**: `∑ (q_k - c)·a_k = ∑ q_k·a_k - c·∑ a_k`. The two integer
accumulators (`dotI` and `sumI`) therefore carry exactly the same information as a centred
DPAS would; the centre is applied once per row in the epilogue. -/
theorem factored_centre_int (a q : List Int) (c : Int) (h : a.length = q.length) :
    dotI (q.map (fun x => x - c)) a = dotI q a - c * sumI a := by
  induction a generalizing q with
  | nil => cases q <;> simp [dotI, sumI]
  | cons x xs ih =>
    cases q with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp only [List.map_cons, dotI, sumI, ih ys h]
      grind

/-- Generic triangle bound for an integer dot product. -/
theorem abs_dotI_bound (a q : List Int) (A Q : Int) (_hA : 0 ≤ A) (_hQ : 0 ≤ Q)
    (ha : ∀ x ∈ a, -A ≤ x ∧ x ≤ A) (hq : ∀ y ∈ q, -Q ≤ y ∧ y ≤ Q) (h : a.length = q.length) :
    -(a.length : Int) * (A * Q) ≤ dotI a q ∧ dotI a q ≤ (a.length : Int) * (A * Q) := by
  induction a generalizing q with
  | nil => cases q <;> simp [dotI]
  | cons x xs ih =>
    cases q with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      have hxa := ha x (by simp)
      have hqy := hq y (by simp)
      have hrec := ih ys (fun z hz => ha z (by simp [hz])) (fun z hz => hq z (by simp [hz])) h
      have hxy : -(A * Q) ≤ x * y ∧ x * y ≤ A * Q := by
        have h1 : 0 ≤ (A - x) * (Q - y) := Int.mul_nonneg (by omega) (by omega)
        have h2 : 0 ≤ (A + x) * (Q + y) := Int.mul_nonneg (by omega) (by omega)
        have h3 : 0 ≤ (A - x) * (Q + y) := Int.mul_nonneg (by omega) (by omega)
        have h4 : 0 ≤ (A + x) * (Q - y) := Int.mul_nonneg (by omega) (by omega)
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub] at h1
        rw [Int.add_mul, Int.mul_add, Int.mul_add] at h2
        rw [Int.sub_mul, Int.mul_add, Int.mul_add] at h3
        rw [Int.add_mul, Int.mul_sub, Int.mul_sub] at h4
        omega
      simp only [dotI, List.length_cons]
      have hcast : ((xs.length + 1 : Nat) : Int) = (xs.length : Int) + 1 := by omega
      rw [hcast]
      have hstep1 : -((xs.length : Int) + 1) * (A * Q) = -(xs.length : Int) * (A * Q) - A * Q := by grind
      have hstep2 : ((xs.length : Int) + 1) * (A * Q) = (xs.length : Int) * (A * Q) + A * Q := by grind
      rw [hstep1, hstep2]
      omega

/-- For activations in `[-127, 127]` and operands bounded by `Q`, the `int32` accumulator of every
prefix is bounded by `K·Q·127` in absolute value. -/
theorem fixed_v1_accum_bound (K Q : Nat) (a q : List Int) (hK : a.length = K) (hq : q.length = K)
    (ha : ∀ x ∈ a, -(127 : Int) ≤ x ∧ x ≤ 127) (hb : ∀ y ∈ q, -(Q : Int) ≤ y ∧ y ≤ Q) :
    -(K : Int) * ((Q : Int) * 127) ≤ dotI a q ∧ dotI a q ≤ (K : Int) * ((Q : Int) * 127) := by
  have h := abs_dotI_bound a q 127 (Q : Int) (by omega) (by omega) ha hb (by omega)
  rw [← hK]
  grind

/-- One general integer lemma covers every code: operands bounded by `Q ≤ 128` and `K ≤ 26,624`
    keep the `int32` accumulator strictly inside `(-2^31, 2^31)`. -/
theorem fixed_v1_int32_safe (K Q : Nat) (hK : K ≤ 26624) (hQ : Q ≤ 128) :
    (K : Int) * ((Q : Int) * 127) < 2147483648 := by
  have hnum : (26624 : Int) * ((128 : Int) * 127) < 2147483648 := by decide
  have h1 : (K : Int) * ((Q : Int) * 127) ≤ (26624 : Int) * ((Q : Int) * 127) :=
    Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
  have h2 : (26624 : Int) * ((Q : Int) * 127) ≤ (26624 : Int) * ((128 : Int) * 127) :=
    Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
  omega

theorem fitqOper_le_128 : ∀ i : Fin 15, fitqOper i ≤ 128 := by decide

/-- **`fixed_v1` non-overflow for all 15 codes up to `K = 26,624`** (covers `Muse-30B` and `95B+`
fan-ins): the signed DPAS operand of every lowered code is bounded by 128, so the `int32`
accumulator stays strictly inside `int32`. -/
theorem fitq_fixed_v1_no_overflow (i : Fin 15) (K : Nat) (hK : K ≤ 26624) :
    (K : Int) * ((fitqOper i : Int) * 127) < 2147483648 :=
  fixed_v1_int32_safe K (fitqOper i) hK (fitqOper_le_128 i)

/-- The full statement for a concrete activation/operand pair: both accumulators are `int32`-safe. -/
theorem fitq_fixed_v1_accumulators_safe (i : Fin 15) (K : Nat) (hK : K ≤ 26624) (a q : List Int)
    (ha : a.length = K) (hq : q.length = K)
    (hA : ∀ x ∈ a, -(127 : Int) ≤ x ∧ x ≤ 127)
    (hQ : ∀ y ∈ q, -((fitqOper i : Int)) ≤ y ∧ y ≤ (fitqOper i : Int)) :
    -(2147483648 : Int) < dotI a q ∧ dotI a q < 2147483648 ∧
    -(2147483648 : Int) < sumI a ∧ sumI a < 2147483648 := by
  have h1 := fixed_v1_accum_bound K (fitqOper i) a q ha hq hA hQ
  have h2 := fitq_fixed_v1_no_overflow i K hK
  have hsum : ∀ l : List Int, (∀ x ∈ l, -(127 : Int) ≤ x ∧ x ≤ 127) →
      -((l.length : Int)) * 127 ≤ sumI l ∧ sumI l ≤ (l.length : Int) * 127 := by
    intro l
    induction l with
    | nil => simp [sumI]
    | cons x xs ih =>
      intro hb
      have hx := hb x (by simp)
      have hrec := ih (fun z hz => hb z (by simp [hz]))
      simp only [sumI, List.length_cons]
      have hcast : ((xs.length + 1 : Nat) : Int) = (xs.length : Int) + 1 := by omega
      rw [hcast]
      have hstep1 : -((xs.length : Int) + 1) * 127 = -(xs.length : Int) * 127 - 127 := by grind
      have hstep2 : ((xs.length : Int) + 1) * 127 = (xs.length : Int) * 127 + 127 := by grind
      rw [hstep1, hstep2]
      omega
  have h3 := hsum a hA
  rw [ha] at h3
  have hnorm1 : -((K : Int)) * ((fitqOper i : Int) * 127) = -((K : Int) * ((fitqOper i : Int) * 127)) := by
    grind
  have hnorm3 : -((K : Int)) * 127 = -((K : Int) * 127) := by grind
  rw [hnorm1] at h1
  rw [hnorm3] at h3
  have hnum : (26624 : Int) * 127 < 2147483648 := by decide
  have hle : (K : Int) * 127 ≤ (26624 : Int) * 127 := Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
  have hnn1 : 0 ≤ (K : Int) * ((fitqOper i : Int) * 127) :=
    Int.mul_nonneg (by omega) (Int.mul_nonneg (by omega) (by omega))
  have hnn2 : 0 ≤ (K : Int) * 127 := Int.mul_nonneg (by omega) (by omega)
  omega

/-- **Exact maximum fan-in for the worst-case operand of each code class.** The `int32` bound
`K·Q·127` of `fixed_v1_accum_bound` is still below `2^31` at `K = 296,654` for `Q = 57` and at
`K = 132,104` for `Q = 128`, and reaches `2^31` one fan-in later in both cases. `Q = 57` is the
largest `fitqOper` of the 12 unbiased codes and `Q = 128` is the `fitqOper` of the 3 biased codes
(`fixed_v1_class_operands`), so these are the largest fan-ins the bound certifies for a whole
class; `fixed_v1_class_max_K` lifts them to every code. They are the *exact per-code* maxima only
for the codes whose `fitqOper` attains the class bound (the two `qMax = 57` codes and the three
biased codes, `fixed_v1_class_max_K_sharp`); the other ten unbiased codes have smaller operands and
hence larger, here uncomputed, maxima. (The earlier `K ≤ 132,095` figure was conservative.) -/
theorem fixed_v1_max_K :
    296654 * (57 * 127) < 2147483648 ∧ 2147483648 ≤ 296655 * (57 * 127) ∧
    132104 * (128 * 127) < 2147483648 ∧ 2147483648 ≤ 132105 * (128 * 127) := by decide

/-- Monotone form of the `int32` bound: if the corner `(Kmax, Qmax)` is safe, so is every
`K ≤ Kmax` with `Q ≤ Qmax`. -/
theorem fixed_v1_int32_safe_mono (K Q Kmax Qmax : Nat) (hK : K ≤ Kmax) (hQ : Q ≤ Qmax)
    (hcorner : (Kmax : Int) * ((Qmax : Int) * 127) < 2147483648) :
    (K : Int) * ((Q : Int) * 127) < 2147483648 := by
  have h1 : (K : Int) * ((Q : Int) * 127) ≤ (Kmax : Int) * ((Q : Int) * 127) :=
    Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
  have h2 : (Kmax : Int) * ((Q : Int) * 127) ≤ (Kmax : Int) * ((Qmax : Int) * 127) :=
    Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
  omega

/-- The two code classes have a single worst-case DPAS operand each: `57` for the 12 unbiased codes
(attained by exactly the two codes `fitq 10`, `fitq 11`) and `128` for the 3 biased codes
(`12`, `13`, `14`). -/
theorem fixed_v1_class_operands :
    (∀ i : Fin 15, ((fitq i).biased = false ∧ fitqOper i ≤ 57) ∨
      ((fitq i).biased = true ∧ fitqOper i = 128)) ∧
    (List.finRange 15).filter (fun i => fitqOper i = 57) = [10, 11] ∧
    (List.finRange 15).filter (fun i => fitqOper i = 128) = [12, 13, 14] := by decide

theorem fitqOper_le_57_of_unbiased : ∀ i : Fin 15, (fitq i).biased = false → fitqOper i ≤ 57 := by
  decide

/-- **What `fixed_v1_max_K` means per code.** Every unbiased code is `int32`-safe up to fan-in
`296,654` and every biased code up to `132,104`. -/
theorem fixed_v1_class_max_K (i : Fin 15) (K : Nat)
    (hK : (fitq i).biased = false ∧ K ≤ 296654 ∨ (fitq i).biased = true ∧ K ≤ 132104) :
    (K : Int) * ((fitqOper i : Int) * 127) < 2147483648 := by
  have hc1 : (296654 : Int) * ((57 : Int) * 127) < 2147483648 := by decide
  have hc2 : (132104 : Int) * ((128 : Int) * 127) < 2147483648 := by decide
  rcases hK with ⟨hb, hK⟩ | ⟨_, hK⟩
  · exact fixed_v1_int32_safe_mono K (fitqOper i) 296654 57 hK (fitqOper_le_57_of_unbiased i hb) hc1
  · exact fixed_v1_int32_safe_mono K (fitqOper i) 132104 128 hK (fitqOper_le_128 i) hc2

/-- Sharpness: for a code whose operand attains the class bound, one fan-in more than the class
maximum makes the worst-case bound `K·Q·127` reach `2^31`, so `fixed_v1_class_max_K` is exact
for those codes. -/
theorem fixed_v1_class_max_K_sharp :
    (∀ i : Fin 15, fitqOper i = 57 → 2147483648 ≤ (296655 : Int) * ((fitqOper i : Int) * 127)) ∧
    (∀ i : Fin 15, fitqOper i = 128 → 2147483648 ≤ (132105 : Int) * ((fitqOper i : Int) * 127)) := by
  constructor
  · intro i h
    rw [h]
    decide
  · intro i h
    rw [h]
    decide

/-- **Split-`K` is bit-associative (0-ULP)**: the integer dot product is independent of how the
fan-in is partitioned across threads/sub-groups, so `M = 1` and `M = 16` verify paths agree exactly. -/
theorem dotI_split_zero_ulp (a1 a2 q1 q2 : List Int) (h : a1.length = q1.length) :
    dotI (a1 ++ a2) (q1 ++ q2) = dotI a1 q1 + dotI a2 q2 := by
  induction a1 generalizing q1 with
  | nil =>
    cases q1 with
    | nil => simp [dotI]
    | cons y ys => simp at h
  | cons x xs ih =>
    cases q1 with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.add_right_cancel_iff] at h
      simp only [List.cons_append, dotI, ih ys h]
      grind

/-! ### Vernier `O(1)` fine selection -/

/-- Nearest integer to `u / d` (ties round up) — `rint((x/unit + centre - sc·c)/δ)`. -/
def roundDiv (u d : Int) : Int := if 2 * (u % d) < d then u / d else u / d + 1

/-- Clip to the fine-word range `[0, fMax]`. -/
def clipI (x : Int) (fMax : Nat) : Int :=
  if x < 0 then 0 else if (fMax : Int) < x then (fMax : Int) else x

/-- The unclamped optimum leaves a residual `e` with `-d ≤ 2e < d` (i.e. `|2e| < d`, up to the
    round-half-up tie). -/
theorem roundDiv_residual_bounds (u d : Int) (hd : 0 < d) :
    2 * (u - d * roundDiv u d) < d ∧ -d ≤ 2 * (u - d * roundDiv u d) := by
  have hqr : u % d + d * (u / d) = u := by rw [Int.mul_comm]; exact Int.emod_add_ediv_mul u d
  have hr0 : 0 ≤ u % d := Int.emod_nonneg u (by omega)
  have hr1 : u % d < d := Int.emod_lt_of_pos u hd
  unfold roundDiv
  split
  · next hlt =>
    have hdm : d * (u / d) = u - u % d := by grind
    rw [hdm]
    omega
  · next hge =>
    have hdm : d * (u / d + 1) = u - u % d + d := by grind
    rw [hdm]
    omega

/-- Core inequality: a point at distance `≥ d` from the optimum (either direction) has larger
    squared error, because the optimal residual `e` satisfies `-d ≤ 2e < d`. -/
theorem vernier_step (e w d : Int) (hd : 0 < d) (he1 : 2 * e < d) (he2 : -d ≤ 2 * e)
    (hw : d ≤ w ∨ w ≤ -d) : e * e ≤ (e - w) * (e - w) := by
  have hid : (e - w) * (e - w) = e * e + w * (w - 2 * e) := by grind
  rw [hid]
  rcases hw with hw | hw
  · have hpos : 0 ≤ w * (w - 2 * e) := Int.mul_nonneg (by omega) (by omega)
    omega
  · have hpos : 0 ≤ (-w) * (-(w - 2 * e)) := Int.mul_nonneg (by omega) (by omega)
    rw [Int.neg_mul_neg] at hpos
    omega

/-- The closed-form Vernier fine word `f*` minimises the squared error `(u - d·f)²` over **all**
integers `f` — so any tie-breaking convention of `rint` is exactly optimal. -/
theorem vernier_argmin_int (u d : Int) (hd : 0 < d) (f : Int) :
    (u - d * roundDiv u d) * (u - d * roundDiv u d) ≤ (u - d * f) * (u - d * f) := by
  have he := roundDiv_residual_bounds u d hd
  have hshift : u - d * f = (u - d * roundDiv u d) - d * (f - roundDiv u d) := by grind
  rcases Int.lt_trichotomy f (roundDiv u d) with hlt | heq | hgt
  · have hle : d * (f - roundDiv u d) ≤ -d := by
      calc d * (f - roundDiv u d) ≤ d * (-1) := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
        _ = -d := by grind
    rw [hshift]
    exact vernier_step _ _ d hd he.1 he.2 (Or.inr hle)
  · subst heq
    exact Int.le_refl _
  · have hge : d ≤ d * (f - roundDiv u d) := by
      calc d = d * 1 := (Int.mul_one d).symm
        _ ≤ d * (f - roundDiv u d) := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
    rw [hshift]
    exact vernier_step _ _ d hd he.1 he.2 (Or.inl hge)

/-- Below the range: when the target is negative, `0` is nearer than any `f ≥ 0`. -/
theorem vernier_clip_lo (u d f : Int) (hd : 0 < d) (hf : 0 ≤ f) (hu : u < 0) :
    (u - d * 0) * (u - d * 0) ≤ (u - d * f) * (u - d * f) := by
  have hw : 0 ≤ d * f := Int.mul_nonneg (by omega) hf
  have hid : (u - d * f) * (u - d * f) = u * u + d * f * (d * f - 2 * u) := by grind
  rw [Int.mul_zero, Int.sub_zero, hid]
  have hpos : 0 ≤ d * f * (d * f - 2 * u) := Int.mul_nonneg hw (by omega)
  omega

/-- Above the range: when `u > d·fMax`, `fMax` is nearer than any `f ≤ fMax`. -/
theorem vernier_clip_hi (u d fMax f : Int) (hd : 0 < d) (hf : f ≤ fMax) (hu : d * fMax < u) :
    (u - d * fMax) * (u - d * fMax) ≤ (u - d * f) * (u - d * f) := by
  have hw : 0 ≤ d * (fMax - f) := Int.mul_nonneg (by omega) (by omega)
  have hsplit : u - d * f = (u - d * fMax) + d * (fMax - f) := by grind
  have hid : ((u - d * fMax) + d * (fMax - f)) * ((u - d * fMax) + d * (fMax - f)) =
      (u - d * fMax) * (u - d * fMax) + d * (fMax - f) * (d * (fMax - f) + 2 * (u - d * fMax)) := by
    grind
  rw [hsplit, hid]
  have hpos : 0 ≤ d * (fMax - f) * (d * (fMax - f) + 2 * (u - d * fMax)) :=
    Int.mul_nonneg hw (by omega)
  omega

/-- **Vernier `O(1)` fine selection is exactly optimal on the clamped range.** For every target
`u = x/unit + centre - sc·c`, every Vernier step `d = δ > 0`, every fine-word range `[0, fMax]`
and every candidate `f` in range: `clip(rint(u/δ), 0, fMax)` attains the minimum squared error.
This covers all 7 Vernier codes (`fq3, fq3p5, fq4, fq4p5, fq5, fq5p5, fq6`). -/
theorem vernier_fine_selection_exact (u d : Int) (hd : 0 < d) (fMax : Nat) (f : Int)
    (hf0 : 0 ≤ f) (hf1 : f ≤ (fMax : Int)) :
    (u - d * clipI (roundDiv u d) fMax) * (u - d * clipI (roundDiv u d) fMax) ≤
      (u - d * f) * (u - d * f) := by
  have he := roundDiv_residual_bounds u d hd
  have hopt := vernier_argmin_int u d hd f
  have hdecomp : u = (u - d * roundDiv u d) + d * roundDiv u d := by grind
  unfold clipI
  split
  · next hneg =>
    have hD : d * roundDiv u d ≤ -d := by
      calc d * roundDiv u d ≤ d * (-1) := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
        _ = -d := by grind
    have hu : u < 0 := by omega
    exact vernier_clip_lo u d f hd hf0 hu
  · next hnn =>
    split
    · next hhi =>
      have hD : d * (fMax : Int) + d ≤ d * roundDiv u d := by
        calc d * (fMax : Int) + d = d * ((fMax : Int) + 1) := by grind
          _ ≤ d * roundDiv u d := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
      have hu : d * (fMax : Int) < u := by omega
      exact vernier_clip_hi u d (fMax : Int) f hd hf1 hu
    · next hmid =>
      exact hopt

/-- Every Vernier code in the ladder has a positive step, so the theorem above applies to it. -/
theorem fitq_vernier_steps : ∀ i : Fin 15, (fitq i).fMax = 0 ∨ 0 < (fitq i).delta := by decide

/-! ### An asymmetric `centre` is an exact penalty -/

/-- **An asymmetric `centre` is an exact penalty of `|I|·β²` — *given* a zero-sum residual.**
The hypothesis `hzero : ∑_{i ∈ I} (x_i - c_i) = 0` (residual `x - c(x)` of zero mean over the
sample list `I`) is an *assumption*: it is not derived here from an odd quantizer on a symmetric
source (the exact codebook symmetry of all 15 FITQ 2.0 codes, `fitq_codebook_symmetric`, only
motivates it). Under it, shifting every reconstruction by `β` costs exactly `|I|·β²`; strictness
for `I ≠ []` and `β ≠ 0` is `asymmetric_centre_strict_penalty`. -/
theorem asymmetric_centre_penalty {ι : Type} (x c : ι → Rat) (I : List ι) (β : Rat)
    (hzero : LS I (fun i => x i - c i) = 0) :
    LS I (fun i => (x i - (c i + β)) * (x i - (c i + β))) =
      LS I (fun i => (x i - c i) * (x i - c i)) + (I.length : Rat) * (β * β) := by
  have hexp : LS I (fun i => (x i - (c i + β)) * (x i - (c i + β))) =
      LS I (fun i => (x i - c i) * (x i - c i) - 2 * β * (x i - c i) + β * β) :=
    LS_congr I (fun i _ => by grind)
  rw [hexp, LS_add, LS_sub, LS_const_mul _ _ I, hzero]
  simp only [LS_const]
  grind

/-- **Strict form:** on a non-empty sample and for `β ≠ 0`, an asymmetric centre strictly increases
the total squared error (under the same assumed zero-sum residual). -/
theorem asymmetric_centre_strict_penalty {ι : Type} (x c : ι → Rat) (I : List ι) (β : Rat)
    (hzero : LS I (fun i => x i - c i) = 0) (hI : I ≠ []) (hβ : β ≠ 0) :
    LS I (fun i => (x i - c i) * (x i - c i)) <
      LS I (fun i => (x i - (c i + β)) * (x i - (c i + β))) := by
  rw [asymmetric_centre_penalty x c I β hzero]
  have hpos : 0 < I.length := by
    cases I with
    | nil => exact absurd rfl hI
    | cons y ys => simp
  have hr : (0 : Rat) < (I.length : Rat) := by exact_mod_cast hpos
  have hsq : 0 < β * β := rat_sq_pos_of_ne β hβ
  have := Rat.mul_pos hr hsq
  grind

/-! ## Section 2: coupled two-sided `s_row` refit (`M = H_out ⊙ (Q H_in Qᵀ)`) -/

section Coupled
variable {ι κ δ ε : Type}

/-! ### Generic 2-, 3- and 4-level sum algebra -/

theorem LS2_mul_const (f : ι → κ → Rat) (c : ι → Rat) (I : List ι) (J : List κ) :
    LS I (fun i => LS J (fun j => f i j * c i)) = LS I (fun i => LS J (fun j => f i j) * c i) :=
  LS_congr I (fun i _ => LS_mul_const (c i) (f i) J)

theorem LS2_const_mul (f : ι → κ → Rat) (c : ι → Rat) (I : List ι) (J : List κ) :
    LS I (fun i => LS J (fun j => c i * f i j)) = LS I (fun i => c i * LS J (fun j => f i j)) :=
  LS_congr I (fun i _ => LS_const_mul (c i) (f i) J)

theorem LS2_add (f g : ι → κ → Rat) (I : List ι) (J : List κ) :
    LS I (fun i => LS J (fun j => f i j + g i j)) =
      LS I (fun i => LS J (fun j => f i j)) + LS I (fun i => LS J (fun j => g i j)) := by
  rw [LS_congr I (fun i _ => LS_add (f i) (g i) J), LS_add]

theorem LS2_sub (f g : ι → κ → Rat) (I : List ι) (J : List κ) :
    LS I (fun i => LS J (fun j => f i j - g i j)) =
      LS I (fun i => LS J (fun j => f i j)) - LS I (fun i => LS J (fun j => g i j)) := by
  rw [LS_congr I (fun i _ => LS_sub (f i) (g i) J), LS_sub]

theorem LS2_swap12 (F : ι → ι → Rat) (I : List ι) :
    LS I (fun i => LS I (fun j => F i j)) = LS I (fun i => LS I (fun j => F j i)) :=
  LS_swap I F

theorem LS3_mul_const (f : ι → κ → ε → Rat) (c : ι → Rat) (I : List ι) (J : List κ) (K : List ε) :
    LS I (fun i => LS J (fun j => LS K (fun k => f i j k * c i))) =
      LS I (fun i => LS J (fun j => LS K (fun k => f i j k)) * c i) := by
  rw [LS_congr I (fun i _ => LS_congr J (fun j _ => LS_mul_const (c i) (fun k => f i j k) K))]
  exact LS2_mul_const (fun i j => LS K (fun k => f i j k)) c I J

theorem LS3_const_mul (f : ι → κ → ε → Rat) (c : ι → Rat) (I : List ι) (J : List κ) (K : List ε) :
    LS I (fun i => LS J (fun j => LS K (fun k => c i * f i j k))) =
      LS I (fun i => c i * LS J (fun j => LS K (fun k => f i j k))) := by
  rw [LS_congr I (fun i _ => LS_congr J (fun j _ => LS_const_mul (c i) (fun k => f i j k) K))]
  exact LS2_const_mul (fun i j => LS K (fun k => f i j k)) c I J

theorem LS3_add (f g : ι → κ → ε → Rat) (I : List ι) (J : List κ) (K : List ε) :
    LS I (fun i => LS J (fun j => LS K (fun k => f i j k + g i j k))) =
      LS I (fun i => LS J (fun j => LS K (fun k => f i j k))) +
      LS I (fun i => LS J (fun j => LS K (fun k => g i j k))) := by
  rw [LS_congr I (fun i _ => LS_congr J (fun j _ => LS_add (f i j) (g i j) K))]
  exact LS2_add (fun i j => LS K (fun k => f i j k)) (fun i j => LS K (fun k => g i j k)) I J

theorem LS3_sub (f g : ι → κ → ε → Rat) (I : List ι) (J : List κ) (K : List ε) :
    LS I (fun i => LS J (fun j => LS K (fun k => f i j k - g i j k))) =
      LS I (fun i => LS J (fun j => LS K (fun k => f i j k))) -
      LS I (fun i => LS J (fun j => LS K (fun k => g i j k))) := by
  rw [LS_congr I (fun i _ => LS_congr J (fun j _ => LS_sub (f i j) (g i j) K))]
  exact LS2_sub (fun i j => LS K (fun k => f i j k)) (fun i j => LS K (fun k => g i j k)) I J

theorem LS4_mul_const (f : ι → ι → κ → κ → Rat) (c : ι → Rat) (I : List ι) (J : List κ) :
    LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => f i i' k l * c i)))) =
      LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => f i i' k l))) * c i) := by
  rw [LS_congr I (fun i _ => LS_congr I (fun i' _ => LS_congr J (fun k _ =>
    LS_mul_const (c i) (fun l => f i i' k l) J)))]
  exact LS3_mul_const (fun i i' k => LS J (fun l => f i i' k l)) c I I J

theorem LS4_const_mul (f : ι → ι → κ → κ → Rat) (c : ι → Rat) (I : List ι) (J : List κ) :
    LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => c i * f i i' k l)))) =
      LS I (fun i => c i * LS I (fun i' => LS J (fun k => LS J (fun l => f i i' k l)))) := by
  rw [LS_congr I (fun i _ => LS_congr I (fun i' _ => LS_congr J (fun k _ =>
    LS_const_mul (c i) (fun l => f i i' k l) J)))]
  exact LS3_const_mul (fun i i' k => LS J (fun l => f i i' k l)) c I I J

theorem LS4_add (f g : ι → ι → κ → κ → Rat) (I : List ι) (J : List κ) :
    LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => f i i' k l + g i i' k l)))) =
      LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => f i i' k l)))) +
      LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => g i i' k l)))) := by
  rw [LS_congr I (fun i _ => LS_congr I (fun i' _ => LS_congr J (fun k _ => LS_add (f i i' k) (g i i' k) J)))]
  exact LS3_add (fun i i' k => LS J (fun l => f i i' k l)) (fun i i' k => LS J (fun l => g i i' k l)) I I J

theorem LS4_sub (f g : ι → ι → κ → κ → Rat) (I : List ι) (J : List κ) :
    LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => f i i' k l - g i i' k l)))) =
      LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => f i i' k l)))) -
      LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => g i i' k l)))) := by
  rw [LS_congr I (fun i _ => LS_congr I (fun i' _ => LS_congr J (fun k _ => LS_sub (f i i' k) (g i i' k) J)))]
  exact LS3_sub (fun i i' k => LS J (fun l => f i i' k l)) (fun i i' k => LS J (fun l => g i i' k l)) I I J

/-! ### Quadratic and bilinear forms -/

/-- Quadratic form `xᵀ A x = ∑_i ∑_j x_i A_ij x_j` over an index list. -/
def qf (A : ι → ι → Rat) (x : ι → Rat) (I : List ι) : Rat :=
  LS I (fun i => LS I (fun j => x i * A i j * x j))

/-- Bilinear form `xᵀ A y`. -/
def bil (A : ι → ι → Rat) (x y : ι → Rat) (I : List ι) : Rat :=
  LS I (fun i => LS I (fun j => x i * A i j * y j))

/-- Gram matrix `G_ij = ∑_d B_di B_dj` (i.e. `G = Bᵀ B`). -/
def gram (B : δ → ι → Rat) (D : List δ) (i j : ι) : Rat := LS D (fun d => B d i * B d j)

theorem gram_symm (B : δ → ι → Rat) (D : List δ) (i j : ι) : gram B D i j = gram B D j i :=
  LS_congr D (fun d _ => by grind)

theorem bil_symm {A : ι → ι → Rat} (hA : ∀ i j, A i j = A j i) (x y : ι → Rat) (I : List ι) :
    bil A x y I = bil A y x I := by
  simp only [bil]
  rw [LS_swap]
  exact LS_congr I (fun i _ => LS_congr I (fun j _ => by have h := hA j i; grind))

theorem bil_lin_l (A : ι → ι → Rat) (x y z : ι → Rat) (I : List ι) :
    bil A (fun i => x i + y i) z I = bil A x z I + bil A y z I := by
  simp only [bil]
  rw [LS_congr I (fun i _ => LS_congr I (fun j _ => show (x i + y i) * A i j * z j =
    x i * A i j * z j + y i * A i j * z j by grind)),
    LS_congr I (fun i _ => LS_add (fun j => x i * A i j * z j) (fun j => y i * A i j * z j) I), LS_add]

theorem bil_lin_r (A : ι → ι → Rat) (x y z : ι → Rat) (I : List ι) :
    bil A x (fun j => y j + z j) I = bil A x y I + bil A x z I := by
  simp only [bil]
  rw [LS_congr I (fun i _ => LS_congr I (fun j _ => show x i * A i j * (y j + z j) =
    x i * A i j * y j + x i * A i j * z j by grind)),
    LS_congr I (fun i _ => LS_add (fun j => x i * A i j * y j) (fun j => x i * A i j * z j) I), LS_add]

theorem bil_expand {A : ι → ι → Rat} (hA : ∀ i j, A i j = A j i) (x y : ι → Rat) (I : List ι) :
    bil A (fun i => x i + y i) (fun i => x i + y i) I = bil A x x I + 2 * bil A x y I + bil A y y I := by
  rw [bil_lin_l, bil_lin_r, bil_lin_r, bil_symm hA y x I]
  grind

/-! ### Gram matrices are PSD; the Schur product of a PSD form and a Gram matrix is PSD -/

/-- A Gram quadratic form is a sum of squares: `xᵀ(BᵀB)x = ∑_d (∑_i x_i B_di)²`. -/
theorem qf_gram_sq (B : δ → ι → Rat) (D : List δ) (x : ι → Rat) (I : List ι) :
    qf (gram B D) x I =
      LS D (fun d => (LS I (fun i => x i * B d i)) * (LS I (fun i => x i * B d i))) := by
  have hstep : ∀ i : ι,
      LS I (fun j => x i * LS D (fun d => B d i * B d j) * x j) =
        LS D (fun d => LS I (fun j => (x i * B d i) * (x j * B d j))) := by
    intro i
    rw [LS_congr I (fun j _ => show x i * LS D (fun d => B d i * B d j) * x j =
      (x i * x j) * LS D (fun d => B d i * B d j) by grind)]
    rw [LS_pushmul]
    exact LS_congr D (fun d _ => LS_congr I (fun j _ => by grind))
  simp only [qf, gram]
  rw [LS_congr I (fun i _ => hstep i), LS_comm]
  refine LS_congr D (fun d _ => ?_)
  rw [← LS_mul_LS]

/-- **Every Gram matrix is PSD.** -/
theorem gram_psd (B : δ → ι → Rat) (D : List δ) (x : ι → Rat) (I : List ι) :
    0 ≤ qf (gram B D) x I := by
  rw [qf_gram_sq]
  exact LS_nonneg _ D (fun d _ => rat_sq_nonneg _)

/-- **Schur product theorem (quadratic-form form).** For any `H` and any Gram matrix `G = BᵀB`,
`xᵀ (H ⊙ G) x = ∑_d u_dᵀ H u_d` with `u_d = x · B_d`. -/
theorem qf_schur (H : ι → ι → Rat) (B : δ → ι → Rat) (D : List δ) (x : ι → Rat) (I : List ι) :
    qf (fun i j => H i j * gram B D i j) x I = LS D (fun d => qf H (fun i => x i * B d i) I) := by
  have hstep : ∀ i : ι,
      LS I (fun j => x i * (H i j * LS D (fun d => B d i * B d j)) * x j) =
        LS D (fun d => LS I (fun j => (x i * B d i) * H i j * (x j * B d j))) := by
    intro i
    rw [LS_congr I (fun j _ => show x i * (H i j * LS D (fun d => B d i * B d j)) * x j =
      (x i * H i j * x j) * LS D (fun d => B d i * B d j) by grind)]
    rw [LS_pushmul]
    exact LS_congr D (fun d _ => LS_congr I (fun j _ => by grind))
  simp only [qf, gram]
  rw [LS_congr I (fun i _ => hstep i), LS_comm]

/-- **The Schur product of a PSD quadratic form with a Gram matrix is PSD.** -/
theorem schur_psd (H : ι → ι → Rat) (B : δ → ι → Rat) (D : List δ) (I : List ι)
    (hH : ∀ y : ι → Rat, 0 ≤ qf H y I) (x : ι → Rat) :
    0 ≤ qf (fun i j => H i j * gram B D i j) x I := by
  rw [qf_schur]
  exact LS_nonneg _ D (fun d _ => hH _)

/-- `Q (BᵀB) Qᵀ` is the Gram matrix of the rows `Q Bᵀ`. -/
theorem qqT_is_gram (Q : ι → κ → Rat) (Dv : δ → κ → Rat) (D : List δ) (J : List κ) (i j : ι) :
    LS J (fun k => LS J (fun l => Q i k * gram Dv D k l * Q j l)) =
      gram (fun d i => LS J (fun k => Q i k * Dv d k)) D i j := by
  have hstep : ∀ k : κ,
      LS J (fun l => Q i k * LS D (fun d => Dv d k * Dv d l) * Q j l) =
        LS D (fun d => LS J (fun l => (Q i k * Dv d k) * (Dv d l * Q j l))) := by
    intro k
    rw [LS_congr J (fun l _ => show Q i k * LS D (fun d => Dv d k * Dv d l) * Q j l =
      (Q i k * Q j l) * LS D (fun d => Dv d k * Dv d l) by grind)]
    rw [LS_pushmul]
    exact LS_congr D (fun d _ => LS_congr J (fun l _ => by grind))
  simp only [gram]
  rw [LS_congr J (fun k _ => hstep k), LS_comm]
  refine LS_congr D (fun d _ => ?_)
  rw [← LS_mul_LS, LS_congr J (fun l _ => show Dv d l * Q j l = Q j l * Dv d l by grind)]

/-! ### The two-sided Kronecker-Fisher objective -/

/-- Generic 4-level sum of a kernel `t`. -/
def QS (I : List ι) (J : List κ) (t : ι → ι → κ → κ → Rat) : Rat :=
  LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => t i i' k l))))

theorem QS_eq (I : List ι) (J : List κ) (t : ι → ι → κ → κ → Rat) :
    QS I J t = LS I (fun i => LS I (fun i' => LS J (fun k => LS J (fun l => t i i' k l)))) := rfl

theorem QS_congr (I : List ι) (J : List κ) {t t' : ι → ι → κ → κ → Rat}
    (h : ∀ i i' k l, t i i' k l = t' i i' k l) : QS I J t = QS I J t' :=
  LS_congr I (fun i _ => LS_congr I (fun i' _ => LS_congr J (fun k _ => LS_congr J (fun l _ => h i i' k l))))

theorem QS_swap12 (I : List ι) (J : List κ) (t : ι → ι → κ → κ → Rat) :
    QS I J (fun i i' k l => t i' i k l) = QS I J t :=
  (LS_swap I (fun i i' => LS J (fun k => LS J (fun l => t i i' k l)))).symm

theorem QS_swap34 (I : List ι) (J : List κ) (t : ι → ι → κ → κ → Rat) :
    QS I J (fun i i' k l => t i i' l k) = QS I J t :=
  LS_congr I (fun i _ => LS_congr I (fun i' _ => (LS_swap J (fun k l => t i i' k l)).symm))

theorem QS_sub (I : List ι) (J : List κ) (t t' : ι → ι → κ → κ → Rat) :
    QS I J (fun i i' k l => t i i' k l - t' i i' k l) = QS I J t - QS I J t' := LS4_sub t t' I J

/-- Two-sided objective with independent left/right error matrices:
`tr(H_out A H_in Bᵀ) = ∑ H_out,ii' · A_ik · H_in,kl · B_i'l`. -/
def kfObj2 (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (A B : ι → κ → Rat) (I : List ι) (J : List κ) : Rat :=
  QS I J (fun i i' k l => Hout i i' * A i k * Hin k l * B i' l)

/-- The Kronecker-Fisher objective of an error matrix `E`: `tr(H_out E H_in Eᵀ)`. -/
def kfObj (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (E : ι → κ → Rat) (I : List ι) (J : List κ) : Rat :=
  kfObj2 Hout Hin E E I J

/-- The error matrix induced by row scales `α`: `E = W - diag(α) Q`. -/
def kfErr (W Q : ι → κ → Rat) (α : ι → Rat) : ι → κ → Rat := fun i k => W i k - α i * Q i k

theorem kfObj2_symm (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (A B : ι → κ → Rat) (I : List ι) (J : List κ)
    (hHout : ∀ i j, Hout i j = Hout j i) (hHin : ∀ k l, Hin k l = Hin l k) :
    kfObj2 Hout Hin A B I J = kfObj2 Hout Hin B A I J := by
  simp only [kfObj2]
  rw [← QS_swap12, ← QS_swap34]
  exact QS_congr I J (fun i i' k l => by have h1 := hHout i' i; have h2 := hHin l k; grind)

theorem kfObj2_sub_l (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (A B C : ι → κ → Rat) (I : List ι) (J : List κ) :
    kfObj2 Hout Hin (fun i k => A i k - B i k) C I J = kfObj2 Hout Hin A C I J - kfObj2 Hout Hin B C I J := by
  simp only [kfObj2]
  rw [QS_congr I J (fun i i' k l => (show Hout i i' * (A i k - B i k) * Hin k l * C i' l =
    (Hout i i' * A i k * Hin k l * C i' l) - (Hout i i' * B i k * Hin k l * C i' l) by grind))]
  exact QS_sub I J _ _

theorem kfObj2_sub_r (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (A B C : ι → κ → Rat) (I : List ι) (J : List κ) :
    kfObj2 Hout Hin A (fun i' l => B i' l - C i' l) I J = kfObj2 Hout Hin A B I J - kfObj2 Hout Hin A C I J := by
  simp only [kfObj2]
  rw [QS_congr I J (fun i i' k l => (show Hout i i' * A i k * Hin k l * (B i' l - C i' l) =
    (Hout i i' * A i k * Hin k l * B i' l) - (Hout i i' * A i k * Hin k l * C i' l) by grind))]
  exact QS_sub I J _ _

/-- Expanding `(A - B)` in both slots. -/
theorem kfObj_expand (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (A B : ι → κ → Rat) (I : List ι) (J : List κ)
    (hHout : ∀ i j, Hout i j = Hout j i) (hHin : ∀ k l, Hin k l = Hin l k) :
    kfObj Hout Hin (fun i k => A i k - B i k) I J =
      kfObj Hout Hin A I J - 2 * kfObj2 Hout Hin A B I J + kfObj Hout Hin B I J := by
  unfold kfObj
  rw [kfObj2_sub_l, kfObj2_sub_r, kfObj2_sub_r, kfObj2_symm Hout Hin B A I J hHout hHin]
  grind

/-- Right-hand side of the coupled normal equations: `b_i = (H_out W H_in Qᵀ)_ii`. -/
def coupledB (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (W Q : ι → κ → Rat) (I : List ι) (J : List κ) (i : ι) : Rat :=
  LS I (fun c => LS J (fun k => LS J (fun l => Hout c i * W c k * Hin k l * Q i l)))

/-- The coupled matrix `M = H_out ⊙ (Q H_in Qᵀ)`. -/
def coupledM (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (Q : ι → κ → Rat) (J : List κ) (i i' : ι) : Rat :=
  Hout i i' * LS J (fun k => LS J (fun l => Q i k * Hin k l * Q i' l))

theorem kfObj2_W_scaleQ (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (W Q : ι → κ → Rat) (I : List ι) (J : List κ)
    (α : ι → Rat) :
    kfObj2 Hout Hin W (fun i' l => α i' * Q i' l) I J = LS I (fun i => α i * coupledB Hout Hin W Q I J i) := by
  simp only [kfObj2]
  rw [QS_congr I J (fun i i' k l => (show Hout i i' * W i k * Hin k l * (α i' * Q i' l) =
    (Hout i i' * W i k * Hin k l * Q i' l) * α i' by grind)), QS_eq]
  rw [LS_congr I (fun i _ => LS_congr I (fun i' _ => LS_congr J (fun k _ =>
    LS_mul_const (α i') (fun l => Hout i i' * W i k * Hin k l * Q i' l) J)))]
  rw [LS_congr I (fun i _ => LS_congr I (fun i' _ => LS_mul_const (α i') (fun k => LS J (fun l =>
    Hout i i' * W i k * Hin k l * Q i' l)) J))]
  rw [LS_swap I (fun i i' => (LS J (fun k => LS J (fun l => Hout i i' * W i k * Hin k l * Q i' l))) * α i')]
  refine LS_congr I (fun i _ => ?_)
  calc LS I (fun c => (LS J (fun k => LS J (fun l => Hout c i * W c k * Hin k l * Q i l))) * α i)
      = (LS I (fun c => LS J (fun k => LS J (fun l => Hout c i * W c k * Hin k l * Q i l)))) * α i :=
        LS_mul_const _ _ I
    _ = α i * LS I (fun c => LS J (fun k => LS J (fun l => Hout c i * W c k * Hin k l * Q i l))) :=
        Rat.mul_comm _ _
    _ = α i * coupledB Hout Hin W Q I J i := rfl

theorem kfObj2_scaleQ_scaleQ (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (Q : ι → κ → Rat) (I : List ι) (J : List κ)
    (α : ι → Rat) :
    kfObj2 Hout Hin (fun i k => α i * Q i k) (fun i' l => α i' * Q i' l) I J = bil (coupledM Hout Hin Q J) α α I := by
  simp only [kfObj2]
  rw [QS_congr I J (fun i i' k l => (show Hout i i' * (α i * Q i k) * Hin k l * (α i' * Q i' l) =
    (Hout i i' * Q i k * Hin k l * Q i' l) * (α i * α i') by grind)), QS_eq]
  rw [LS_congr I (fun i _ => LS_congr I (fun i' _ => LS_congr J (fun k _ =>
    LS_mul_const (α i * α i') (fun l => Hout i i' * Q i k * Hin k l * Q i' l) J)))]
  rw [LS_congr I (fun i _ => LS_congr I (fun i' _ => LS_mul_const (α i * α i') (fun k => LS J (fun l =>
    Hout i i' * Q i k * Hin k l * Q i' l)) J))]
  have hfac : ∀ i i' : ι,
      LS J (fun k => LS J (fun l => Hout i i' * Q i k * Hin k l * Q i' l)) = coupledM Hout Hin Q J i i' := by
    intro i i'
    simp only [coupledM]
    rw [LS_congr J (fun k _ => LS_congr J (fun l _ => show Hout i i' * Q i k * Hin k l * Q i' l =
      Hout i i' * (Q i k * Hin k l * Q i' l) by grind))]
    rw [LS_congr J (fun k _ => LS_const_mul (Hout i i') (fun l => Q i k * Hin k l * Q i' l) J)]
    exact LS_const_mul _ _ J
  rw [LS_congr I (fun i _ => LS_congr I (fun i' _ => by rw [hfac i i']))]
  simp only [bil]
  exact LS_congr I (fun i _ => LS_congr I (fun i' _ => by grind))

/-! ### The objective is an exact quadratic in the row scales -/

theorem coupledM_symm (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (Q : ι → κ → Rat) (J : List κ)
    (hHout : ∀ i j, Hout i j = Hout j i) (hHin : ∀ k l, Hin k l = Hin l k) (i i' : ι) :
    coupledM Hout Hin Q J i i' = coupledM Hout Hin Q J i' i := by
  simp only [coupledM]
  rw [hHout, LS_swap J (fun k l => Q i k * Hin k l * Q i' l)]
  exact congrArg (Rat.mul (Hout i' i))
    (LS_congr J (fun k _ => LS_congr J (fun l _ => by rw [hHin l k]; grind)))

/-- **Quadratic identity.** With `E α = W - diag(α) Q`, the two-sided objective is exactly
`obj(α) = obj(W) - 2 ∑_i α_i b_i + αᵀ M α` where `b_i = (H_out W H_in Qᵀ)_ii` and `M = H_out ⊙ (Q H_in Qᵀ)`. -/
theorem coupled_objective_quadratic (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (W Q : ι → κ → Rat) (I : List ι)
    (J : List κ) (hHout : ∀ i j, Hout i j = Hout j i) (hHin : ∀ k l, Hin k l = Hin l k) (α : ι → Rat) :
    kfObj Hout Hin (kfErr W Q α) I J =
      kfObj Hout Hin W I J - 2 * LS I (fun i => α i * coupledB Hout Hin W Q I J i) +
        bil (coupledM Hout Hin Q J) α α I := by
  have h := kfObj_expand Hout Hin W (fun i k => α i * Q i k) I J hHout hHin
  rw [kfObj2_W_scaleQ] at h
  have hsq : kfObj Hout Hin (fun i k => α i * Q i k) I J = bil (coupledM Hout Hin Q J) α α I :=
    kfObj2_scaleQ_scaleQ Hout Hin Q I J α
  rw [hsq] at h
  exact h

/-! ### Vectors: dot products and matrix-vector products -/

/-- Matrix-vector product `(M α)_i = ∑_c M_ic α_c`. -/
def mvec (M : ι → ι → Rat) (α : ι → Rat) (I : List ι) (i : ι) : Rat := LS I (fun c => M i c * α c)

/-- Plain dot product `∑_i x_i y_i`. -/
def dprod (x y : ι → Rat) (I : List ι) : Rat := LS I (fun i => x i * y i)

theorem qf_eq_bil (M : ι → ι → Rat) (x : ι → Rat) (I : List ι) : qf M x I = bil M x x I := rfl

theorem dprod_sub_l (x y z : ι → Rat) (I : List ι) :
    dprod (fun i => x i - y i) z I = dprod x z I - dprod y z I := by
  simp only [dprod]
  rw [LS_congr I (fun i _ => show (x i - y i) * z i = x i * z i - y i * z i by grind)]
  exact LS_sub _ _ I

theorem dprod_sub_r (x y z : ι → Rat) (I : List ι) :
    dprod x (fun i => y i - z i) I = dprod x y I - dprod x z I := by
  simp only [dprod]
  rw [LS_congr I (fun i _ => show x i * (y i - z i) = x i * y i - x i * z i by grind)]
  exact LS_sub _ _ I

theorem dprod_mvec (M : ι → ι → Rat) (x α : ι → Rat) (I : List ι) :
    dprod x (mvec M α I) I = bil M x α I := by
  simp only [dprod, mvec, bil]
  rw [LS_congr I (fun i _ => (LS_const_mul (x i) (fun c => M i c * α c) I).symm)]
  exact LS_congr I (fun i _ => LS_congr I (fun c _ => by grind))

theorem bil_sub_l (A : ι → ι → Rat) (x y z : ι → Rat) (I : List ι) :
    bil A (fun i => x i - y i) z I = bil A x z I - bil A y z I := by
  simp only [bil]
  rw [LS_congr I (fun i _ => LS_congr I (fun j _ => show (x i - y i) * A i j * z j =
    x i * A i j * z j - y i * A i j * z j by grind)),
    LS_congr I (fun i _ => LS_sub (fun j => x i * A i j * z j) (fun j => y i * A i j * z j) I), LS_sub]

theorem bil_sub_r (A : ι → ι → Rat) (x y z : ι → Rat) (I : List ι) :
    bil A x (fun j => y j - z j) I = bil A x y I - bil A x z I := by
  simp only [bil]
  rw [LS_congr I (fun i _ => LS_congr I (fun j _ => show x i * A i j * (y j - z j) =
    x i * A i j * y j - x i * A i j * z j by grind)),
    LS_congr I (fun i _ => LS_sub (fun j => x i * A i j * y j) (fun j => x i * A i j * z j) I), LS_sub]

theorem bil_scale_r (A : ι → ι → Rat) (x y : ι → Rat) (t : Rat) (I : List ι) :
    bil A x (fun j => t * y j) I = t * bil A x y I := by
  simp only [bil]
  rw [LS_congr I (fun i _ => LS_congr I (fun j _ => show x i * A i j * (t * y j) = t * (x i * A i j * y j) by grind))]
  rw [LS_congr I (fun i _ => LS_const_mul t (fun j => x i * A i j * y j) I)]
  exact LS_const_mul _ _ I

theorem bil_scale_l (A : ι → ι → Rat) (x y : ι → Rat) (t : Rat) (I : List ι) :
    bil A (fun i => t * x i) y I = t * bil A x y I := by
  simp only [bil]
  rw [LS_congr I (fun i _ => LS_congr I (fun j _ => show t * x i * A i j * y j = t * (x i * A i j * y j) by grind))]
  rw [LS_congr I (fun i _ => LS_const_mul t (fun j => x i * A i j * y j) I)]
  exact LS_const_mul _ _ I

/-- For symmetric `M`: `xᵀ M (M x) = ‖M x‖²`. -/
theorem bil_mvec_self (M : ι → ι → Rat) (hM : ∀ i j, M i j = M j i) (x : ι → Rat) (I : List ι) :
    bil M x (mvec M x I) I = dprod (mvec M x I) (mvec M x I) I := by
  simp only [bil, mvec, dprod]
  rw [LS_congr I (fun i _ => LS_congr I (fun c _ => show x i * M i c * (LS I (fun c' => M c c' * x c')) =
      (x i * M c i) * (LS I (fun c' => M c c' * x c')) by have h := hM i c; grind))]
  rw [LS_swap]
  rw [LS_congr I (fun c _ => LS_mul_const (LS I (fun c' => M c c' * x c')) (fun i => x i * M c i) I)]
  refine LS_congr I (fun c _ => ?_)
  have h : LS I (fun i => x i * M c i) = LS I (fun c' => M c c' * x c') :=
    LS_congr I (fun i _ => by grind)
  rw [h, Rat.mul_comm]

/-! ### The master difference identity -/

/-- **Master difference identity.** If `α` satisfies the damped coupled normal equations anchored at
`c`, i.e. `M α + λ(α − c) = b`, then for every `β`
`obj(β) − obj(α) = (β−α)ᵀ M (β−α) + 2λ ⟨β−α, c−α⟩`.
(`c = 1` is proximal damping, `c = 0` is Tikhonov damping, `λ = 0` is the exact solution.) -/
theorem coupled_refit_difference (Hout : ι → ι → Rat) (Hin : κ → κ → Rat) (W Q : ι → κ → Rat) (I : List ι)
    (J : List κ) (hHout : ∀ i j, Hout i j = Hout j i) (hHin : ∀ k l, Hin k l = Hin l k)
    (lam : Rat) (c α β : ι → Rat)
    (hstat : ∀ i, mvec (coupledM Hout Hin Q J) α I i + lam * (α i - c i) = coupledB Hout Hin W Q I J i) :
    kfObj Hout Hin (kfErr W Q β) I J - kfObj Hout Hin (kfErr W Q α) I J =
      qf (coupledM Hout Hin Q J) (fun i => β i - α i) I +
        2 * lam * dprod (fun i => β i - α i) (fun i => c i - α i) I := by
  have h1 := coupled_objective_quadratic Hout Hin W Q I J hHout hHin β
  have h2 := coupled_objective_quadratic Hout Hin W Q I J hHout hHin α
  have hM := coupledM_symm Hout Hin Q J hHout hHin
  have h3 : LS I (fun i => (β i - α i) * coupledB Hout Hin W Q I J i)
      = LS I (fun i => β i * coupledB Hout Hin W Q I J i) - LS I (fun i => α i * coupledB Hout Hin W Q I J i) :=
    dprod_sub_l β α (coupledB Hout Hin W Q I J) I
  have h4 : LS I (fun i => (β i - α i) * coupledB Hout Hin W Q I J i)
      = bil (coupledM Hout Hin Q J) (fun i => β i - α i) α I
        + lam * dprod (fun i => β i - α i) (fun i => α i - c i) I := by
    rw [LS_congr I (fun i _ => show (β i - α i) * coupledB Hout Hin W Q I J i
        = (β i - α i) * mvec (coupledM Hout Hin Q J) α I i + lam * ((β i - α i) * (α i - c i)) by
          rw [← hstat i]; grind)]
    rw [LS_add, LS_const_mul]
    exact congrArg (fun t => t + lam * dprod (fun i => β i - α i) (fun i => α i - c i) I)
      (dprod_mvec (coupledM Hout Hin Q J) (fun i => β i - α i) α I)
  have h6 : bil (coupledM Hout Hin Q J) β β I - bil (coupledM Hout Hin Q J) α α I
      = bil (coupledM Hout Hin Q J) (fun i => β i - α i) β I
        + bil (coupledM Hout Hin Q J) (fun i => β i - α i) α I := by
    have a := bil_sub_l (coupledM Hout Hin Q J) β α β I
    have b := bil_sub_l (coupledM Hout Hin Q J) β α α I
    have s := bil_symm hM α β I
    grind
  have h7 : bil (coupledM Hout Hin Q J) (fun i => β i - α i) β I
      = qf (coupledM Hout Hin Q J) (fun i => β i - α i) I
        + bil (coupledM Hout Hin Q J) (fun i => β i - α i) α I := by
    have a := bil_sub_r (coupledM Hout Hin Q J) (fun i => β i - α i) β α I
    rw [qf_eq_bil]
    grind
  have h8 : dprod (fun i => β i - α i) (fun i => c i - α i) I + dprod (fun i => β i - α i) (fun i => α i - c i) I = 0 := by
    have a := dprod_sub_r (fun i => β i - α i) c α I
    have b := dprod_sub_r (fun i => β i - α i) α c I
    grind
  have hstep : kfObj Hout Hin (kfErr W Q β) I J - kfObj Hout Hin (kfErr W Q α) I J =
      (bil (coupledM Hout Hin Q J) β β I - bil (coupledM Hout Hin Q J) α α I) -
      2 * LS I (fun i => (β i - α i) * coupledB Hout Hin W Q I J i) := by
    rw [h1, h2, h3]
    grind
  rw [hstep, h6, h7, h4]
  have h8' : dprod (fun i => β i - α i) (fun i => α i - c i) I =
      -dprod (fun i => β i - α i) (fun i => c i - α i) I := by grind
  rw [h8']
  grind

/-! ### PSD of the coupled matrix and consequences -/

/-- **`M = H_out ⊙ (Q H_in Qᵀ)` is PSD** whenever `H_out` is PSD (quadratic-form sense) and `H_in`
is a Gram matrix (equivalently, by the spectral theorem over ℝ, whenever `H_in ≽ 0`). -/
theorem coupledM_psd (Hout : ι → ι → Rat) (Q : ι → κ → Rat) (Dv : δ → κ → Rat) (D : List δ) (I : List ι)
    (J : List κ) (hHout : ∀ y : ι → Rat, 0 ≤ qf Hout y I) (x : ι → Rat) :
    0 ≤ qf (coupledM Hout (gram Dv D) Q J) x I := by
  have h : qf (coupledM Hout (gram Dv D) Q J) x I
      = qf (fun i i' => Hout i i' * gram (fun d i => LS J (fun k => Q i k * Dv d k)) D i i') x I := by
    simp only [qf]
    exact LS_congr I (fun i _ => LS_congr I (fun i' _ => by
      simp only [coupledM]
      rw [qqT_is_gram Q Dv D J i i']))
  rw [h]
  exact schur_psd Hout _ D I hHout x

/-- A symmetric PSD form vanishes at `d` only if `M d = 0` (the usual quadratic-in-`t` argument). -/
theorem qf_zero_imp_mvec_zero (M : ι → ι → Rat) (I : List ι) (hM : ∀ i j, M i j = M j i)
    (hpsd : ∀ y : ι → Rat, 0 ≤ qf M y I) (d : ι → Rat) (h0 : qf M d I = 0) :
    ∀ i ∈ I, mvec M d I i = 0 := by
  have hA : 0 ≤ dprod (mvec M d I) (mvec M d I) I := LS_sq_nonneg _ I
  have hC : 0 ≤ qf M (mvec M d I) I := hpsd _
  have hexp : ∀ t : Rat, qf M (fun i => d i + t * (mvec M d I) i) I
      = 2 * t * dprod (mvec M d I) (mvec M d I) I + t * t * qf M (mvec M d I) I := by
    intro t
    rw [qf_eq_bil, bil_expand hM d (fun i => t * (mvec M d I) i) I, ← qf_eq_bil, h0, bil_scale_r, bil_scale_l,
      bil_scale_r, bil_mvec_self M hM d I, ← qf_eq_bil]
    grind
  have hA0 : dprod (mvec M d I) (mvec M d I) I = 0 := by
    rcases Rat.le_iff_lt_or_eq.mp hA with hpos | hzero
    · exfalso
      rcases Rat.le_iff_lt_or_eq.mp hC with hCpos | hCzero
      · -- `C > 0`: evaluate at `t = -A·C⁻¹`, which gives `-A²/C < 0`
        have hCne : qf M (mvec M d I) I ≠ 0 := by grind
        have hCinv : (qf M (mvec M d I) I)⁻¹ * qf M (mvec M d I) I = 1 := Rat.inv_mul_cancel _ hCne
        have hv := hexp (-dprod (mvec M d I) (mvec M d I) I * (qf M (mvec M d I) I)⁻¹)
        have hnn : 0 ≤ qf M (fun i => d i + (-dprod (mvec M d I) (mvec M d I) I *
            (qf M (mvec M d I) I)⁻¹) * (mvec M d I) i) I := hpsd _
        have hinvpos : 0 < (qf M (mvec M d I) I)⁻¹ := Rat.inv_pos.mpr hCpos
        have hsq : 0 < dprod (mvec M d I) (mvec M d I) I * dprod (mvec M d I) (mvec M d I) I :=
          Rat.mul_pos hpos hpos
        have hneg : 2 * (-dprod (mvec M d I) (mvec M d I) I * (qf M (mvec M d I) I)⁻¹) *
            dprod (mvec M d I) (mvec M d I) I +
            (-dprod (mvec M d I) (mvec M d I) I * (qf M (mvec M d I) I)⁻¹) *
              (-dprod (mvec M d I) (mvec M d I) I * (qf M (mvec M d I) I)⁻¹) * qf M (mvec M d I) I
          = -(dprod (mvec M d I) (mvec M d I) I * dprod (mvec M d I) (mvec M d I) I) *
              (qf M (mvec M d I) I)⁻¹ := by grind
        rw [hv, hneg] at hnn
        have : 0 < dprod (mvec M d I) (mvec M d I) I * dprod (mvec M d I) (mvec M d I) I *
            (qf M (mvec M d I) I)⁻¹ := Rat.mul_pos hsq hinvpos
        grind
      · -- `C = 0`: evaluate at `t = -1`, which gives `-2A < 0`
        have hv := hexp (-1)
        have hnn : 0 ≤ qf M (fun i => d i + (-1) * (mvec M d I) i) I := hpsd _
        rw [hv] at hnn
        grind
    · exact hzero.symm
  intro i hi
  exact LS_sq_eq_zero (mvec M d I) I hA0 i hi

/-! ### The three refit guarantees -/

/-- **Exact coupled solution is a global minimiser.** If `M α* = b` exactly, then for every `β`,
`obj(β) − obj(α*) = (β − α*)ᵀ M (β − α*) ≥ 0`. In particular it never loses to `α = 1` (no refit),
which cures the `0/64` rejection of the one-sided proposal. -/
theorem coupled_exact_global_min (Hout : ι → ι → Rat) (Dv : δ → κ → Rat) (D : List δ) (W Q : ι → κ → Rat)
    (I : List ι) (J : List κ) (hHout : ∀ i j, Hout i j = Hout j i)
    (hpsd : ∀ y : ι → Rat, 0 ≤ qf Hout y I) (α : ι → Rat)
    (hsol : ∀ i, mvec (coupledM Hout (gram Dv D) Q J) α I i = coupledB Hout (gram Dv D) W Q I J i)
    (β : ι → Rat) :
    kfObj Hout (gram Dv D) (kfErr W Q β) I J - kfObj Hout (gram Dv D) (kfErr W Q α) I J =
        qf (coupledM Hout (gram Dv D) Q J) (fun i => β i - α i) I ∧
    0 ≤ kfObj Hout (gram Dv D) (kfErr W Q β) I J - kfObj Hout (gram Dv D) (kfErr W Q α) I J := by
  have h := coupled_refit_difference Hout (gram Dv D) W Q I J hHout (gram_symm Dv D) 0 (fun _ => (0 : Rat)) α β
    (fun i => by rw [hsol i]; grind)
  constructor
  · rw [h]
    grind
  · rw [h]
    exact Rat.add_nonneg (coupledM_psd Hout Q Dv D I J hpsd _) (by grind)

/-- **The exact coupled solution vs `α = 1`**: `obj(1) − obj(α*) = (1 − α*)ᵀ M (1 − α*)`. -/
theorem coupled_exact_vs_one (Hout : ι → ι → Rat) (Dv : δ → κ → Rat) (D : List δ) (W Q : ι → κ → Rat)
    (I : List ι) (J : List κ) (hHout : ∀ i j, Hout i j = Hout j i)
    (hpsd : ∀ y : ι → Rat, 0 ≤ qf Hout y I) (α : ι → Rat)
    (hsol : ∀ i, mvec (coupledM Hout (gram Dv D) Q J) α I i = coupledB Hout (gram Dv D) W Q I J i) :
    kfObj Hout (gram Dv D) (kfErr W Q (fun _ => (1 : Rat))) I J - kfObj Hout (gram Dv D) (kfErr W Q α) I J =
      qf (coupledM Hout (gram Dv D) Q J) (fun i => (1 : Rat) - α i) I :=
  (coupled_exact_global_min Hout Dv D W Q I J hHout hpsd α hsol (fun _ => (1 : Rat))).1

/-- **Strictness.** The exact coupled solution strictly beats `α = 1` whenever `M(1 − α*) ≠ 0`. -/
theorem coupled_exact_strictly_beats_one (Hout : ι → ι → Rat) (Dv : δ → κ → Rat) (D : List δ) (W Q : ι → κ → Rat)
    (I : List ι) (J : List κ) (hHout : ∀ i j, Hout i j = Hout j i)
    (hpsd : ∀ y : ι → Rat, 0 ≤ qf Hout y I) (α : ι → Rat)
    (hsol : ∀ i, mvec (coupledM Hout (gram Dv D) Q J) α I i = coupledB Hout (gram Dv D) W Q I J i)
    (hne : 0 < dprod (mvec (coupledM Hout (gram Dv D) Q J) (fun i => (1 : Rat) - α i) I)
      (mvec (coupledM Hout (gram Dv D) Q J) (fun i => (1 : Rat) - α i) I) I) :
    kfObj Hout (gram Dv D) (kfErr W Q α) I J < kfObj Hout (gram Dv D) (kfErr W Q (fun _ => (1 : Rat))) I J := by
  have h := coupled_exact_vs_one Hout Dv D W Q I J hHout hpsd α hsol
  have hM := coupledM_symm Hout (gram Dv D) Q J hHout (gram_symm Dv D)
  have hpsdM := coupledM_psd Hout Q Dv D I J hpsd
  have hpos : 0 < qf (coupledM Hout (gram Dv D) Q J) (fun i => (1 : Rat) - α i) I := by
    rcases Rat.le_iff_lt_or_eq.mp (hpsdM (fun i => (1 : Rat) - α i)) with hlt | heq
    · exact hlt
    · exfalso
      have hz := qf_zero_imp_mvec_zero (coupledM Hout (gram Dv D) Q J) I hM hpsdM (fun i => (1 : Rat) - α i) heq.symm
      have hz0 : dprod (mvec (coupledM Hout (gram Dv D) Q J) (fun i => (1 : Rat) - α i) I)
          (mvec (coupledM Hout (gram Dv D) Q J) (fun i => (1 : Rat) - α i) I) I = 0 :=
        LS_eq_zero _ I (fun i hi => by rw [hz i hi]; grind)
      rw [hz0] at hne
      exact Rat.lt_irrefl hne
  rw [← h] at hpos
  grind

/-- **Proximal damping is monotone — and this is the sharp statement.** If `(M + λI)α = b + λ·1`
(i.e. `Mα + λ(α − 1) = b`) and `λ ≥ 0`, then the objective decrease against no refit is *exactly*
`obj(1) − obj(α) = (1−α)ᵀ M (1−α) + 2λ‖1−α‖²`, hence `≥ 0`: the damped coupled refit never
increases the objective relative to no refit. The decrease is **not** strict in general when
`α ≠ 1`: both terms vanish when `λ = 0` and `1 − α ∈ ker M` (`coupled_proximal_weak_is_tight`).
Strictness needs an extra hypothesis — `λ > 0` with `α i ≠ 1` for some `i ∈ I`
(`coupled_proximal_strict_monotone`), or, for the undamped exact solution, `M(1 − α*) ≠ 0`
(`coupled_exact_strictly_beats_one`). -/
theorem coupled_proximal_monotone (Hout : ι → ι → Rat) (Dv : δ → κ → Rat) (D : List δ) (W Q : ι → κ → Rat)
    (I : List ι) (J : List κ) (hHout : ∀ i j, Hout i j = Hout j i)
    (hpsd : ∀ y : ι → Rat, 0 ≤ qf Hout y I) (lam : Rat) (hlam : 0 ≤ lam) (α : ι → Rat)
    (hstat : ∀ i, mvec (coupledM Hout (gram Dv D) Q J) α I i + lam * (α i - 1) =
      coupledB Hout (gram Dv D) W Q I J i) :
    kfObj Hout (gram Dv D) (kfErr W Q (fun _ => (1 : Rat))) I J - kfObj Hout (gram Dv D) (kfErr W Q α) I J =
        qf (coupledM Hout (gram Dv D) Q J) (fun i => (1 : Rat) - α i) I +
          2 * lam * dprod (fun i => (1 : Rat) - α i) (fun i => (1 : Rat) - α i) I ∧
    0 ≤ kfObj Hout (gram Dv D) (kfErr W Q (fun _ => (1 : Rat))) I J - kfObj Hout (gram Dv D) (kfErr W Q α) I J := by
  have h : kfObj Hout (gram Dv D) (kfErr W Q (fun _ => (1 : Rat))) I J -
        kfObj Hout (gram Dv D) (kfErr W Q α) I J =
      qf (coupledM Hout (gram Dv D) Q J) (fun i => (1 : Rat) - α i) I +
        2 * lam * dprod (fun i => (1 : Rat) - α i) (fun i => (1 : Rat) - α i) I :=
    coupled_refit_difference Hout (gram Dv D) W Q I J hHout (gram_symm Dv D) lam (fun _ => (1 : Rat)) α
      (fun _ => (1 : Rat)) hstat
  constructor
  · exact h
  · rw [h]
    exact Rat.add_nonneg (coupledM_psd Hout Q Dv D I J hpsd _)
      (Rat.mul_nonneg (Rat.mul_nonneg (by grind) hlam) (LS_sq_nonneg _ I))

/-- A sum of squares is strictly positive as soon as one of its terms is non-zero. -/
theorem dprod_self_pos (f : ι → Rat) (I : List ι) (hpos : ∃ i ∈ I, f i ≠ 0) :
    0 < dprod f f I := by
  have hne : dprod f f I ≠ 0 := by
    intro h0
    obtain ⟨i, hi, hne'⟩ := hpos
    exact hne' (LS_sq_eq_zero f I h0 i hi)
  exact rat_pos_of_nonneg_of_ne _ (LS_sq_nonneg f I) hne

/-- **Proximal damping is strictly monotone when `λ > 0`.** Under the same stationarity hypothesis,
if `0 < lam` and `α i ≠ 1` for some `i ∈ I`, the damped coupled refit *strictly* decreases the
objective relative to no refit: `obj(α) < obj(1)`. -/
theorem coupled_proximal_strict_monotone (Hout : ι → ι → Rat) (Dv : δ → κ → Rat) (D : List δ) (W Q : ι → κ → Rat)
    (I : List ι) (J : List κ) (hHout : ∀ i j, Hout i j = Hout j i)
    (hpsd : ∀ y : ι → Rat, 0 ≤ qf Hout y I) (lam : Rat) (hlam : 0 < lam) (α : ι → Rat)
    (hstat : ∀ i, mvec (coupledM Hout (gram Dv D) Q J) α I i + lam * (α i - 1) =
      coupledB Hout (gram Dv D) W Q I J i)
    (hne : ∃ i ∈ I, α i ≠ 1) :
    kfObj Hout (gram Dv D) (kfErr W Q α) I J < kfObj Hout (gram Dv D) (kfErr W Q (fun _ => (1 : Rat))) I J := by
  have h := (coupled_proximal_monotone Hout Dv D W Q I J hHout hpsd lam (Rat.le_of_lt hlam) α hstat).1
  have hsq : 0 < dprod (fun i => (1 : Rat) - α i) (fun i => (1 : Rat) - α i) I :=
    dprod_self_pos _ I (by
      obtain ⟨i, hi, hne'⟩ := hne
      exact ⟨i, hi, by grind⟩)
  have hterm : 0 < 2 * lam * dprod (fun i => (1 : Rat) - α i) (fun i => (1 : Rat) - α i) I :=
    Rat.mul_pos (Rat.mul_pos (by decide) hlam) hsq
  have hpos : 0 < kfObj Hout (gram Dv D) (kfErr W Q (fun _ => (1 : Rat))) I J -
      kfObj Hout (gram Dv D) (kfErr W Q α) I J := by
    rw [h]
    have hpsdM := coupledM_psd Hout Q Dv D I J hpsd (fun i => (1 : Rat) - α i)
    grind
  grind

/-- **The weak statement is tight.** `Q = 0` makes `M = 0` and `b = 0` (with `H_out = H_in = 1`
Gram matrices, `W = 1`), so with `λ = 0` *every* `α` satisfies the stationarity hypothesis of
`coupled_proximal_monotone` — here `α = 1/2 ≠ 1` — yet `obj(α) = obj(1)`: no strict decrease.
Strictness therefore genuinely needs `λ > 0` (`coupled_proximal_strict_monotone`) or a
non-vanishing `M(1 − α*)` (`coupled_exact_strictly_beats_one`). -/
theorem coupled_proximal_weak_is_tight :
    (∀ α : Unit → Rat, ∀ i : Unit,
      mvec (coupledM (gram (fun (_d : Unit) (_k : Unit) => (1 : Rat)) [()])
          (gram (fun (_d : Unit) (_k : Unit) => (1 : Rat)) [()]) (fun _ _ => (0 : Rat)) [()])
          α [()] i + (0 : Rat) * (α i - 1) =
        coupledB (gram (fun (_d : Unit) (_k : Unit) => (1 : Rat)) [()])
          (gram (fun (_d : Unit) (_k : Unit) => (1 : Rat)) [()]) (fun _ _ => (1 : Rat)) (fun _ _ => (0 : Rat))
          [()] [()] i) ∧
    (fun (_ : Unit) => (1 : Rat) / 2) ≠ (fun _ => (1 : Rat)) ∧
    kfObj (gram (fun (_d : Unit) (_k : Unit) => (1 : Rat)) [()])
      (gram (fun (_d : Unit) (_k : Unit) => (1 : Rat)) [()])
      (kfErr (fun _ _ => (1 : Rat)) (fun _ _ => (0 : Rat)) (fun _ => (1 : Rat) / 2)) [()] [()] =
    kfObj (gram (fun (_d : Unit) (_k : Unit) => (1 : Rat)) [()])
      (gram (fun (_d : Unit) (_k : Unit) => (1 : Rat)) [()])
      (kfErr (fun _ _ => (1 : Rat)) (fun _ _ => (0 : Rat)) (fun _ => (1 : Rat))) [()] [()] := by
  refine ⟨?_, fun h => by have := congrFun h (); grind, ?_⟩
  · simp only [mvec, coupledM, coupledB, gram, LS_cons, LS_nil]
    grind
  · simp only [kfObj, kfObj2, QS, kfErr, gram, LS_cons, LS_nil]
    grind

/-! ### Refutation: Tikhonov (toward `0`) damping is not monotone -/

/-- The counterexample is a legitimate instance: `H_out = H_in = 1` are Gram matrices
(hence symmetric, PSD). -/
theorem tikhonov_instance_grams :
    gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()] () () = (1 : Rat) ∧
    ∀ y : Unit → Rat, 0 ≤ qf (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()]) y [()] := by
  constructor
  · simp only [gram, LS_cons, LS_nil]
    grind
  · intro y
    exact gram_psd _ [()] y [()]

/-- **Refutation.** Tikhonov damping toward `0`, `(M + λI)α = b`, is **not** monotone with respect to
`α = 1`. Instance: one output, one input, `H_out = H_in = Q = W = 1`, `λ = 1`. The damped solution
`α = 1/2` satisfies the damped equations exactly, yet raises the objective from `0` to `1/4`. -/
theorem tikhonov_counterexample :
    mvec (coupledM (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
        (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()]) (fun _ _ => (1 : Rat)) [()])
        (fun _ => (1 : Rat) / 2) [()] ()
        + (1 : Rat) * ((1 : Rat) / 2 - (0 : Rat))
      = coupledB (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
          (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()]) (fun _ _ => (1 : Rat)) (fun _ _ => (1 : Rat))
          [()] [()] () ∧
    kfObj (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (kfErr (fun _ _ => (1 : Rat)) (fun _ _ => (1 : Rat)) (fun _ => (1 : Rat) / 2)) [()] [()] = (1 : Rat) / 4 ∧
    kfObj (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (kfErr (fun _ _ => (1 : Rat)) (fun _ _ => (1 : Rat)) (fun _ => (1 : Rat))) [()] [()] = (0 : Rat) := by
  constructor
  · simp only [mvec, coupledM, coupledB, gram, LS_cons, LS_nil]
    grind
  · constructor
    · simp only [kfObj, kfObj2, QS, kfErr, gram, LS_cons, LS_nil]
      grind
    · simp only [kfObj, kfObj2, QS, kfErr, LS_cons, LS_nil]
      grind

/-- The Tikhonov-damped solution exceeds the un-refit objective by exactly `1/4`. -/
theorem tikhonov_increases_objective :
    kfObj (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (kfErr (fun _ _ => (1 : Rat)) (fun _ _ => (1 : Rat)) (fun _ => (1 : Rat) / 2)) [()] [()] -
    kfObj (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (kfErr (fun _ _ => (1 : Rat)) (fun _ _ => (1 : Rat)) (fun _ => (1 : Rat))) [()] [()] =
        (1 : Rat) / 4 ∧
    0 < kfObj (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (kfErr (fun _ _ => (1 : Rat)) (fun _ _ => (1 : Rat)) (fun _ => (1 : Rat) / 2)) [()] [()] -
    kfObj (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (gram (fun (_d : Unit) (_i : Unit) => (1 : Rat)) [()])
      (kfErr (fun _ _ => (1 : Rat)) (fun _ _ => (1 : Rat)) (fun _ => (1 : Rat))) [()] [()] := by
  constructor
  · rw [tikhonov_counterexample.2.1, tikhonov_counterexample.2.2]
    grind
  · rw [tikhonov_counterexample.2.1, tikhonov_counterexample.2.2]
    grind

end Coupled


/-! ## Section 3: MCKP — Lagrangian optimality, λ-band, iso-footprint refutation, iso-bandwidth cancellation -/

section MCKP

/-- Exact integer power of two (kept local so Section 3 needs no extra imports). -/
def pow2 : Nat → Nat
  | 0 => 1
  | n + 1 => 2 * pow2 n

@[simp] theorem pow2_zero : pow2 0 = 1 := rfl
@[simp] theorem pow2_succ (n : Nat) : pow2 (n + 1) = 2 * pow2 n := rfl

theorem pow2_pos (n : Nat) : 0 < pow2 n := by
  induction n with
  | zero => decide
  | succ k ih => simp only [pow2_succ]; omega

theorem pow2_rat_pos (n : Nat) : (0 : Rat) < (pow2 n : Rat) := by
  have h : 0 < pow2 n := pow2_pos n
  exact_mod_cast h

theorem pow2_rat_ne_zero (n : Nat) : (pow2 n : Rat) ≠ 0 :=
  Rat.ne_of_gt (pow2_rat_pos n)

theorem pow2_rat_inv_pos (n : Nat) : (0 : Rat) < ((pow2 n : Rat))⁻¹ :=
  Rat.inv_pos.mpr (pow2_rat_pos n)

theorem pow2_rat_inv_succ (n : Nat) :
    ((pow2 n : Rat))⁻¹ - ((pow2 (n + 1) : Rat))⁻¹ = ((pow2 (n + 1) : Rat))⁻¹ := by
  have hp : (pow2 n : Rat) ≠ 0 := pow2_rat_ne_zero n
  have h2 : (pow2 (n + 1) : Rat) = 2 * (pow2 n : Rat) := by
    simp only [pow2_succ]
    push_cast
    rfl
  have h2ne : (pow2 (n + 1) : Rat) ≠ 0 := pow2_rat_ne_zero (n + 1)
  have hmul : (((pow2 n : Rat))⁻¹ - 2 * ((pow2 (n + 1) : Rat))⁻¹) * (pow2 (n + 1) : Rat) = 0 := by
    rw [h2]
    have hinv1 : ((pow2 n : Rat))⁻¹ * (pow2 n : Rat) = 1 := Rat.inv_mul_cancel _ hp
    have hinv2 : ((2 * (pow2 n : Rat)))⁻¹ * (2 * (pow2 n : Rat)) = 1 := Rat.inv_mul_cancel _ (by grind)
    grind
  have hz : ((pow2 n : Rat))⁻¹ - 2 * ((pow2 (n + 1) : Rat))⁻¹ = 0 := by
    rcases Rat.mul_eq_zero.mp hmul with h | h
    · exact h
    · exact absurd h h2ne
  grind

theorem pow2_rat_inv_antitone {m n : Nat} (h : m ≤ n) :
    ((pow2 n : Rat))⁻¹ ≤ ((pow2 m : Rat))⁻¹ := by
  induction h with
  | refl => exact Rat.le_refl
  | @step k _ ih =>
    have hstep : ((pow2 (k + 1) : Rat))⁻¹ ≤ ((pow2 k : Rat))⁻¹ := by
      have heq := pow2_rat_inv_succ k
      have hpos := pow2_rat_inv_pos (k + 1)
      grind
    exact Rat.le_trans hstep ih

/-- Total MCKP distortion objective `∑_{e ∈ I} c_e · 2^{-r_e}`. -/
def mckpDist {ι : Type} (c : ι → Rat) (r : ι → Nat) (I : List ι) : Rat :=
  LS I (fun e => c e * ((pow2 (r e) : Rat))⁻¹)

/-- Total MCKP resource usage `∑_{e ∈ I} w_e · r_e` (footprint when `w = 1`, bandwidth when `w = p`). -/
def mckpBudget {ι : Type} (w : ι → Rat) (r : ι → Nat) (I : List ι) : Rat :=
  LS I (fun e => w e * (r e : Rat))

/-- Per-coordinate Lagrangian term `c_e · 2^{-r_e} + λ · w_e · r_e`. -/
def mckpLagTerm (c w lam : Rat) (r : Nat) : Rat :=
  c * ((pow2 r : Rat))⁻¹ + lam * (w * (r : Rat))

/-- Full Lagrangian `∑_{e ∈ I} (c_e · 2^{-r_e} + λ · w_e · r_e)`. -/
def mckpLag {ι : Type} (c w : ι → Rat) (lam : Rat) (r : ι → Nat) (I : List ι) : Rat :=
  mckpDist c r I + lam * mckpBudget w r I

theorem mckp_lag_decomp {ι : Type} (c w : ι → Rat) (lam : Rat) (r : ι → Nat) (I : List ι) :
    mckpLag c w lam r I = LS I (fun e => mckpLagTerm (c e) (w e) lam (r e)) := by
  simp only [mckpLag, mckpDist, mckpBudget, mckpLagTerm]
  rw [← LS_const_mul lam _ I, ← LS_add]

/-- **Lagrangian certificate for global MCKP optimality.** Works for *any* index list `I`
(experts, rows, or layers) and any non-negative multiplier `λ ≥ 0`: if `r*` minimises each
coordinate's Lagrangian term against `r` and uses at most as much budget, it has at most as much
distortion. -/
theorem mckp_lagrangian_certificate {ι : Type} (c w : ι → Rat) (lam : Rat) (hlam : 0 ≤ lam)
    (I : List ι) (rStar r : ι → Nat)
    (hcoord : ∀ e ∈ I, mckpLagTerm (c e) (w e) lam (rStar e) ≤ mckpLagTerm (c e) (w e) lam (r e))
    (hbud : mckpBudget w r I ≤ mckpBudget w rStar I) :
    mckpDist c rStar I ≤ mckpDist c r I := by
  have hlag : mckpLag c w lam rStar I ≤ mckpLag c w lam r I := by
    rw [mckp_lag_decomp, mckp_lag_decomp]
    exact LS_le _ _ I hcoord
  have hpen : lam * mckpBudget w r I ≤ lam * mckpBudget w rStar I :=
    Rat.mul_le_mul_of_nonneg_left hbud hlam
  simp only [mckpLag] at hlag
  grind

/-- Exact-budget variant: when budgets are equal, the Lagrangian certificate holds for *any* `λ`. -/
theorem mckp_lagrangian_certificate_iso {ι : Type} (c w : ι → Rat) (lam : Rat)
    (I : List ι) (rStar r : ι → Nat)
    (hcoord : ∀ e ∈ I, mckpLagTerm (c e) (w e) lam (rStar e) ≤ mckpLagTerm (c e) (w e) lam (r e))
    (hbud : mckpBudget w r I = mckpBudget w rStar I) :
    mckpDist c rStar I ≤ mckpDist c r I := by
  have hlag : mckpLag c w lam rStar I ≤ mckpLag c w lam r I := by
    rw [mckp_lag_decomp, mckp_lag_decomp]
    exact LS_le _ _ I hcoord
  simp only [mckpLag, hbud] at hlag
  grind

/-- **Dominance over uniform allocation** at iso-footprint (or lower budget). -/
theorem mckp_dominates_uniform {ι : Type} (c w : ι → Rat) (lam : Rat) (hlam : 0 ≤ lam)
    (I : List ι) (rStar : ι → Nat) (ru : Nat)
    (hcoord : ∀ e ∈ I, mckpLagTerm (c e) (w e) lam (rStar e) ≤ mckpLagTerm (c e) (w e) lam ru)
    (hbud : mckpBudget w (fun _ => ru) I ≤ mckpBudget w rStar I) :
    mckpDist c rStar I ≤ mckpDist c (fun _ => ru) I :=
  mckp_lagrangian_certificate c w lam hlam I rStar (fun _ => ru) hcoord hbud

/-- **Exact λ-band certificate for unit-step rates.**
If `c / 2^{r*+1} ≤ λ ≤ c / 2^{r*}` (with `c ≥ 0`), then `r*` minimises `c / 2^k + λ·k` over
*every* `k : Nat`. -/
theorem mckp_lambda_band_unit_step (c lam : Rat) (hc : 0 ≤ c) (rStar k : Nat)
    (hlo : c * ((pow2 (rStar + 1) : Rat))⁻¹ ≤ lam)
    (hhi : lam ≤ c * ((pow2 rStar : Rat))⁻¹) :
    mckpLagTerm c 1 lam rStar ≤ mckpLagTerm c 1 lam k := by
  have hstep_up : ∀ j : Nat, rStar ≤ j →
      mckpLagTerm c 1 lam j ≤ mckpLagTerm c 1 lam (j + 1) := by
    intro j hj
    have hpow : ((pow2 (j + 1) : Rat))⁻¹ ≤ ((pow2 (rStar + 1) : Rat))⁻¹ :=
      pow2_rat_inv_antitone (Nat.succ_le_succ hj)
    have hcmul : c * ((pow2 (j + 1) : Rat))⁻¹ ≤ c * ((pow2 (rStar + 1) : Rat))⁻¹ :=
      Rat.mul_le_mul_of_nonneg_left hpow hc
    have hdiff := pow2_rat_inv_succ j
    have hcast : ((j + 1 : Nat) : Rat) = (j : Rat) + 1 := by push_cast; rfl
    simp only [mckpLagTerm, Rat.one_mul, hcast]
    have hstep : c * ((pow2 j : Rat))⁻¹ - c * ((pow2 (j + 1) : Rat))⁻¹ =
        c * ((pow2 (j + 1) : Rat))⁻¹ := by
      have : c * ((pow2 j : Rat))⁻¹ - c * ((pow2 (j + 1) : Rat))⁻¹ =
          c * (((pow2 j : Rat))⁻¹ - ((pow2 (j + 1) : Rat))⁻¹) := by grind
      rw [this, hdiff]
    grind
  have hstep_dn : ∀ j : Nat, j + 1 ≤ rStar →
      mckpLagTerm c 1 lam (j + 1) ≤ mckpLagTerm c 1 lam j := by
    intro j hj
    have hpow : ((pow2 rStar : Rat))⁻¹ ≤ ((pow2 (j + 1) : Rat))⁻¹ :=
      pow2_rat_inv_antitone hj
    have hcmul : c * ((pow2 rStar : Rat))⁻¹ ≤ c * ((pow2 (j + 1) : Rat))⁻¹ :=
      Rat.mul_le_mul_of_nonneg_left hpow hc
    have hdiff := pow2_rat_inv_succ j
    have hcast : ((j + 1 : Nat) : Rat) = (j : Rat) + 1 := by push_cast; rfl
    simp only [mckpLagTerm, Rat.one_mul, hcast]
    have hstep : c * ((pow2 j : Rat))⁻¹ - c * ((pow2 (j + 1) : Rat))⁻¹ =
        c * ((pow2 (j + 1) : Rat))⁻¹ := by
      have : c * ((pow2 j : Rat))⁻¹ - c * ((pow2 (j + 1) : Rat))⁻¹ =
          c * (((pow2 j : Rat))⁻¹ - ((pow2 (j + 1) : Rat))⁻¹) := by grind
      rw [this, hdiff]
    grind
  have hup : ∀ d : Nat, mckpLagTerm c 1 lam rStar ≤ mckpLagTerm c 1 lam (rStar + d) := by
    intro d
    induction d with
    | zero => exact Rat.le_refl
    | succ m ih => exact Rat.le_trans ih (hstep_up (rStar + m) (Nat.le_add_right rStar m))
  have hdn : ∀ d : Nat, d ≤ rStar → mckpLagTerm c 1 lam rStar ≤ mckpLagTerm c 1 lam (rStar - d) := by
    intro d hd
    induction d with
    | zero => exact Rat.le_refl
    | succ m ih =>
      have hm : m ≤ rStar := by omega
      have hstep : mckpLagTerm c 1 lam (rStar - m) ≤ mckpLagTerm c 1 lam (rStar - (m + 1)) := by
        have heq : (rStar - (m + 1)) + 1 = rStar - m := by omega
        have := hstep_dn (rStar - (m + 1)) (by omega)
        rwa [heq] at this
      exact Rat.le_trans (ih hm) hstep
  rcases Nat.le_total rStar k with hge | hle
  · have := hup (k - rStar)
    have hk : rStar + (k - rStar) = k := by omega
    rwa [hk] at this
  · have := hdn (rStar - k) (by omega)
    have hk : rStar - (rStar - k) = k := by omega
    rwa [hk] at this

/-- Global optimality over *all* natural-number rate assignments from a common `λ`-band. -/
theorem mckp_lambda_band_global_min {ι : Type} (c : ι → Rat) (lam : Rat) (hlam : 0 ≤ lam)
    (I : List ι) (rStar r : ι → Nat)
    (hc : ∀ e ∈ I, 0 ≤ c e)
    (hlo : ∀ e ∈ I, c e * ((pow2 (rStar e + 1) : Rat))⁻¹ ≤ lam)
    (hhi : ∀ e ∈ I, lam ≤ c e * ((pow2 (rStar e) : Rat))⁻¹)
    (hbud : mckpBudget (fun _ => (1 : Rat)) r I ≤ mckpBudget (fun _ => (1 : Rat)) rStar I) :
    mckpDist c rStar I ≤ mckpDist c r I :=
  mckp_lagrangian_certificate c (fun _ => (1 : Rat)) lam hlam I rStar r
    (fun e he => mckp_lambda_band_unit_step (c e) lam (hc e he) (rStar e) (r e) (hlo e he) (hhi e he))
    hbud

/-! ### Refutation: the iso-footprint "dual win" claim is false -/

/-- Two-expert router probabilities `p = (9/10, 1/10)`. -/
def mckpP : Bool → Rat
  | false => (9 : Rat) / 10
  | true  => (1 : Rat) / 10

/-- Unit Fisher sensitivity `F = (1, 1)`. -/
def mckpF (_ : Bool) : Rat := 1

/-- Effective distortion weights `c_e = p_e · F_e`. -/
def mckpC (e : Bool) : Rat := mckpP e * mckpF e

/-- Router-aware optimum on budget `12` over the half-bit ladder `[4, 5, 6, 7, 8]`: `r* = (8, 4)`. -/
def mckpRStar : Bool → Nat
  | false => 8
  | true  => 4

/-- Uniform allocation on the same budget `12`: `r_u = (6, 6)`. -/
def mckpRUnif (_ : Bool) : Nat := 6

/-- `λ = 1/320` certifies `r* = (8, 4)` as globally optimal over *all* `r : Bool → Nat` with
total footprint `≤ 12` (not just the finite ladder). -/
theorem mckp_counterexample_lambda_cert (r : Bool → Nat)
    (hbud : mckpBudget (fun _ => (1 : Rat)) r [false, true] ≤
      mckpBudget (fun _ => (1 : Rat)) mckpRStar [false, true]) :
    mckpDist mckpC mckpRStar [false, true] ≤ mckpDist mckpC r [false, true] := by
  refine mckp_lambda_band_global_min mckpC ((1 : Rat) / 320) (by grind) [false, true] mckpRStar r
    ?_ ?_ ?_ hbud
  · intro e he
    cases e <;> simp only [mckpC, mckpP, mckpF] <;> grind
  · intro e he
    cases e <;> simp only [mckpC, mckpP, mckpF, mckpRStar, pow2] <;> grind
  · intro e he
    cases e <;> simp only [mckpC, mckpP, mckpF, mckpRStar, pow2] <;> grind

/-- **Refutation of the "dual win" claim.** At iso-footprint budget `12` on two experts with
`p = (9/10, 1/10)`, `F = (1, 1)`, the globally optimal allocation `r* = (8, 4)` cuts KL distortion
from `1/64` to `5/512` (factor `5/8`, `-37.5%`), yet **raises** expected bytes/token from `6` to
`38/5` (factor `19/15`, `+26.67%`). -/
theorem mckp_dual_win_counterexample :
    mckpBudget (fun _ => (1 : Rat)) mckpRStar [false, true] = 12 ∧
    mckpBudget (fun _ => (1 : Rat)) mckpRUnif [false, true] = 12 ∧
    mckpDist mckpC mckpRStar [false, true] = (5 : Rat) / 512 ∧
    mckpDist mckpC mckpRUnif [false, true] = (1 : Rat) / 64 ∧
    mckpDist mckpC mckpRStar [false, true] < mckpDist mckpC mckpRUnif [false, true] ∧
    mckpDist mckpC mckpRStar [false, true] = ((5 : Rat) / 8) * mckpDist mckpC mckpRUnif [false, true] ∧
    mckpBudget mckpP mckpRStar [false, true] = (38 : Rat) / 5 ∧
    mckpBudget mckpP mckpRUnif [false, true] = 6 ∧
    mckpBudget mckpP mckpRUnif [false, true] < mckpBudget mckpP mckpRStar [false, true] ∧
    mckpBudget mckpP mckpRStar [false, true] = ((19 : Rat) / 15) * mckpBudget mckpP mckpRUnif [false, true] := by
  simp only [mckpBudget, mckpDist, mckpC, mckpP, mckpF, mckpRStar, mckpRUnif, LS_cons, LS_nil, pow2]
  grind

/-- **Iso-bandwidth cancellation.** Under an iso-bandwidth constraint (`w_e = p_e`, `c_e = p_e · F_e`),
any strictly positive router frequency `p_e > 0` cancels identically from the per-expert Lagrangian
comparison: only the Fisher weight `F_e` determines the optimal bitwidth. -/
theorem mckp_isobw_router_cancels (p F lam : Rat) (hp : 0 < p) (r1 r2 : Nat) :
    mckpLagTerm (p * F) p lam r1 ≤ mckpLagTerm (p * F) p lam r2 ↔
      mckpLagTerm F 1 lam r1 ≤ mckpLagTerm F 1 lam r2 := by
  have h1 : mckpLagTerm (p * F) p lam r1 = p * mckpLagTerm F 1 lam r1 := by
    simp only [mckpLagTerm]; grind
  have h2 : mckpLagTerm (p * F) p lam r2 = p * mckpLagTerm F 1 lam r2 := by
    simp only [mckpLagTerm]; grind
  rw [h1, h2]
  constructor
  · intro h
    have hinv : 0 < p⁻¹ := Rat.inv_pos.mpr hp
    have hmul := Rat.mul_le_mul_of_nonneg_left h (Rat.le_of_lt hinv)
    have hcancel : p⁻¹ * p = 1 := Rat.inv_mul_cancel _ (Rat.ne_of_gt hp)
    have hl : p⁻¹ * (p * mckpLagTerm F 1 lam r1) = mckpLagTerm F 1 lam r1 := by
      rw [← Rat.mul_assoc, hcancel, Rat.one_mul]
    have hr : p⁻¹ * (p * mckpLagTerm F 1 lam r2) = mckpLagTerm F 1 lam r2 := by
      rw [← Rat.mul_assoc, hcancel, Rat.one_mul]
    rw [hl, hr] at hmul
    exact hmul
  · intro h
    exact Rat.mul_le_mul_of_nonneg_left h (Rat.le_of_lt hp)

/-- When all experts share the same Fisher weight `F₀ ≥ 0`, uniform allocation `r_u` is globally
optimal under iso-bandwidth for *any* strictly positive router distribution `p`. -/
theorem mckp_isobw_uniform_fisher_opt {ι : Type} (p : ι → Rat) (F0 lam : Rat) (ru : Nat)
    (I : List ι) (hF0 : 0 ≤ F0) (hlam : 0 ≤ lam) (hp : ∀ e ∈ I, 0 < p e)
    (hlo : F0 * ((pow2 (ru + 1) : Rat))⁻¹ ≤ lam)
    (hhi : lam ≤ F0 * ((pow2 ru : Rat))⁻¹)
    (r : ι → Nat)
    (hbud : mckpBudget p r I ≤ mckpBudget p (fun _ => ru) I) :
    mckpDist (fun e => p e * F0) (fun _ => ru) I ≤ mckpDist (fun e => p e * F0) r I := by
  refine mckp_lagrangian_certificate (fun e => p e * F0) p lam hlam I (fun _ => ru) r ?_ hbud
  intro e he
  exact (mckp_isobw_router_cancels (p e) F0 lam (hp e he) ru (r e)).mpr
    (mckp_lambda_band_unit_step F0 lam hF0 ru (r e) hlo hhi)

end MCKP

/-! ## Section 4: WI-FS-LRC scale break-even, exact `s_row` scale invariance, and `rot_out=1` alignment -/

section Scale

/-- Storage cost (bits per weight) of a rank-`r`, `b`-bit low-rank correction on an `N × K` matrix. -/
def lrcCost (b r N K : Rat) : Rat := b * r * (N + K) / (N * K)

/-- Symmetric scaling law: LRC cost per rank scales identically in `1/N + 1/K` (not `K`-only). -/
theorem lrc_cost_scales_symm (b r N K : Rat) (hN : N ≠ 0) (hK : K ≠ 0) :
    lrcCost b r N K = b * r * (N⁻¹ + K⁻¹) := by
  simp only [lrcCost]
  have hNK : N * K ≠ 0 := by
    intro h
    rcases Rat.mul_eq_zero.mp h with h1 | h1
    · exact hN h1
    · exact hK h1
  have h1 : (N + K) * (N * K)⁻¹ = N⁻¹ + K⁻¹ := by
    have hm : ((N + K) * (N * K)⁻¹ - (N⁻¹ + K⁻¹)) * (N * K) = 0 := by
      have c1 : (N * K)⁻¹ * (N * K) = 1 := Rat.inv_mul_cancel _ hNK
      have c2 : N⁻¹ * N = 1 := Rat.inv_mul_cancel _ hN
      have c3 : K⁻¹ * K = 1 := Rat.inv_mul_cancel _ hK
      grind
    rcases Rat.mul_eq_zero.mp hm with hz | hz
    · grind
    · exact absurd hz hNK
  rw [Rat.div_def, Rat.mul_assoc, h1]

/-- **Exact break-even law for LRC vs trellis bits.** With trellis error-reduction factor
`gain = 4^C > 0` and baseline error energy `E₀ > 0`, LRC strictly beats spending those bits on
trellis precision iff its captured Fisher energy fraction `φ` exceeds `1 - gain⁻¹`.
The statement needs *no* sign condition on `gain`: the equivalence is pure cancellation of `E₀ > 0`
(`gain⁻¹` is whatever rational it is; positivity of the modelled `gain = 4^C` only interprets it). -/
theorem lrc_breakeven_iff (E0 phi gain : Rat) (hE0 : 0 < E0) :
    E0 * (1 - phi) < E0 * gain⁻¹ ↔ 1 - gain⁻¹ < phi := by
  constructor
  · intro h
    have hinv : 0 < E0⁻¹ := Rat.inv_pos.mpr hE0
    have hm := Rat.mul_lt_mul_of_pos_left h hinv
    have hc : E0⁻¹ * E0 = 1 := Rat.inv_mul_cancel _ (Rat.ne_of_gt hE0)
    have hl : E0⁻¹ * (E0 * (1 - phi)) = 1 - phi := by rw [← Rat.mul_assoc, hc, Rat.one_mul]
    have hr : E0⁻¹ * (E0 * gain⁻¹) = gain⁻¹ := by rw [← Rat.mul_assoc, hc, Rat.one_mul]
    rw [hl, hr] at hm
    grind
  · intro h
    have hsub : 1 - phi < gain⁻¹ := by grind
    exact Rat.mul_lt_mul_of_pos_left hsub hE0

/-- Weak-inequality variant of `lrc_breakeven_iff` (again with no sign condition on `gain`). -/
theorem lrc_breakeven_le_iff (E0 phi gain : Rat) (hE0 : 0 < E0) :
    E0 * (1 - phi) ≤ E0 * gain⁻¹ ↔ 1 - gain⁻¹ ≤ phi := by
  constructor
  · intro h
    have hinv : 0 < E0⁻¹ := Rat.inv_pos.mpr hE0
    have hm := Rat.mul_le_mul_of_nonneg_left h (Rat.le_of_lt hinv)
    have hc : E0⁻¹ * E0 = 1 := Rat.inv_mul_cancel _ (Rat.ne_of_gt hE0)
    have hl : E0⁻¹ * (E0 * (1 - phi)) = 1 - phi := by rw [← Rat.mul_assoc, hc, Rat.one_mul]
    have hr : E0⁻¹ * (E0 * gain⁻¹) = gain⁻¹ := by rw [← Rat.mul_assoc, hc, Rat.one_mul]
    rw [hl, hr] at hm
    grind
  · intro h
    have hsub : 1 - phi ≤ gain⁻¹ := by grind
    exact Rat.mul_le_mul_of_nonneg_left hsub (Rat.le_of_lt hE0)

/-- **Fisher-concentration threshold form.** For any positive isotropic capture baseline `φ_iso > 0`
(`κ` written multiplicatively as `φ · φ_iso⁻¹`), LRC wins iff `κ > (1 - gain⁻¹) · φ_iso⁻¹`. As in
`lrc_breakeven_iff`, no sign condition on `gain` is needed. -/
theorem lrc_fisher_concentration_threshold (E0 phi gain phiIso : Rat)
    (hE0 : 0 < E0) (hphiIso : 0 < phiIso) :
    E0 * (1 - phi) < E0 * gain⁻¹ ↔ (1 - gain⁻¹) * phiIso⁻¹ < phi * phiIso⁻¹ := by
  rw [lrc_breakeven_iff E0 phi gain hE0]
  have hinv : 0 < phiIso⁻¹ := Rat.inv_pos.mpr hphiIso
  constructor
  · intro h
    exact Rat.mul_lt_mul_of_pos_right h hinv
  · intro h
    have hm := Rat.mul_lt_mul_of_pos_right h hphiIso
    have hc : phiIso⁻¹ * phiIso = 1 := Rat.inv_mul_cancel _ (Rat.ne_of_gt hphiIso)
    have hl : (1 - gain⁻¹) * phiIso⁻¹ * phiIso = 1 - gain⁻¹ := by rw [Rat.mul_assoc, hc, Rat.mul_one]
    have hr : phi * phiIso⁻¹ * phiIso = phi := by rw [Rat.mul_assoc, hc, Rat.mul_one]
    rw [hl, hr] at hm
    exact hm

/-- Exact rational LRC costs (bpw) for the six benchmark matrix shapes at `b = 8, r = 32`. -/
theorem lrc_cost_shapes_exact :
    lrcCost 8 32 512 512 = 1 ∧
    lrcCost 8 32 2048 7680 = (19 : Rat) / 120 ∧
    lrcCost 8 32 2048 2048 = (1 : Rat) / 4 ∧
    lrcCost 8 32 6656 19968 = (2 : Rat) / 39 ∧
    lrcCost 8 32 19968 6656 = (2 : Rat) / 39 ∧
    lrcCost 8 32 19968 26624 = (7 : Rat) / 312 := by
  simp only [lrcCost]
  grind

/-- **Break-even certificate for the `512 × 512` MoE expert.** Proved: the LRC cost at `b = 8`,
`r = 32` is exactly `1` bpw, and for the *literal* inputs `gain = 4` and `φ_iso = 1/4`, LRC wins
iff `φ > 3/4`, equivalently iff `φ · φ_iso⁻¹ > 3`. The two literals are inputs, not theorems:
`gain = 4^C` with `C = 1` is the modelling of the trellis gain, and `φ_iso = 1/4` is the
Marchenko–Pastur upper edge `r(√N + √K)²/(NK)` at `r = 32`, `N = K = 512` (`32 · 4 · 512 / 512²`),
which needs `√` over `ℝ` and is not derived here. -/
theorem lrc_moe_512_exact_breakeven (E0 phi : Rat) (hE0 : 0 < E0) :
    lrcCost 8 32 512 512 = 1 ∧
    (E0 * (1 - phi) < E0 * ((4 : Rat))⁻¹ ↔ (3 : Rat) / 4 < phi) ∧
    (E0 * (1 - phi) < E0 * ((4 : Rat))⁻¹ ↔ (3 : Rat) < phi * ((1 : Rat) / 4)⁻¹) := by
  refine ⟨by simp only [lrcCost]; grind, ?_, ?_⟩
  · rw [lrc_breakeven_iff E0 phi 4 hE0]
    grind
  · rw [lrc_fisher_concentration_threshold E0 phi 4 ((1 : Rat) / 4) hE0 (by grind)]
    grind

/-! ### Exact `s_row` optimality and scale invariance -/

/-- Row inner product `⟨u, v⟩ = ∑_{k ∈ J} u_k v_k`. -/
def rowDot {κ : Type} (u v : κ → Rat) (J : List κ) : Rat :=
  LS J (fun k => u k * v k)

/-- Row squared Euclidean norm `‖u‖² = ∑_{k ∈ J} u_k²`. -/
def rowNormSq {κ : Type} (u : κ → Rat) (J : List κ) : Rat :=
  rowDot u u J

/-- Per-row squared reconstruction error `‖w - s · q‖²`. -/
def rowErrSq {κ : Type} (w q : κ → Rat) (s : Rat) (J : List κ) : Rat :=
  rowNormSq (fun k => w k - s * q k) J

/-- Closed-form exact optimal row scale `s* = ⟨w, q⟩ / ‖q‖²`. -/
def optSRow {κ : Type} (w q : κ → Rat) (J : List κ) : Rat :=
  rowDot w q J / rowNormSq q J

theorem rowNormSq_nonneg {κ : Type} (u : κ → Rat) (J : List κ) : 0 ≤ rowNormSq u J :=
  LS_sq_nonneg u J

theorem rowDot_scale_l {κ : Type} (α : Rat) (u v : κ → Rat) (J : List κ) :
    rowDot (fun k => α * u k) v J = α * rowDot u v J := by
  simp only [rowDot]
  rw [LS_congr J (fun k _ => show α * u k * v k = α * (u k * v k) by grind)]
  exact LS_const_mul α _ J

theorem rowNormSq_scale {κ : Type} (α : Rat) (u : κ → Rat) (J : List κ) :
    rowNormSq (fun k => α * u k) J = (α * α) * rowNormSq u J := by
  simp only [rowNormSq, rowDot]
  rw [LS_congr J (fun k _ => show (α * u k) * (α * u k) = (α * α) * (u k * u k) by grind)]
  exact LS_const_mul (α * α) _ J

theorem rowErrSq_expand {κ : Type} (w q : κ → Rat) (s : Rat) (J : List κ) :
    rowErrSq w q s J = rowNormSq w J - 2 * s * rowDot w q J + s * s * rowNormSq q J := by
  simp only [rowErrSq, rowNormSq, rowDot]
  rw [LS_congr J (fun k _ => show (w k - s * q k) * (w k - s * q k) =
    (w k * w k - (2 * s) * (w k * q k)) + (s * s) * (q k * q k) by grind)]
  rw [LS_add, LS_sub, LS_const_mul, LS_const_mul]

/-- Exact optimality of `optSRow`: for every `s : Rat`, the excess error is `(s - s*)² ‖q‖² ≥ 0`. -/
theorem srow_opt_global_min {κ : Type} (w q : κ → Rat) (J : List κ)
    (hq : 0 < rowNormSq q J) (s : Rat) :
    rowErrSq w q s J - rowErrSq w q (optSRow w q J) J =
        (s - optSRow w q J) * (s - optSRow w q J) * rowNormSq q J ∧
    rowErrSq w q (optSRow w q J) J ≤ rowErrSq w q s J := by
  have hne : rowNormSq q J ≠ 0 := Rat.ne_of_gt hq
  have hstat : optSRow w q J * rowNormSq q J = rowDot w q J :=
    Rat.div_mul_cancel hne
  have hdiff : rowErrSq w q s J - rowErrSq w q (optSRow w q J) J =
      (s - optSRow w q J) * (s - optSRow w q J) * rowNormSq q J := by
    rw [rowErrSq_expand, rowErrSq_expand, ← hstat]
    grind
  refine ⟨hdiff, ?_⟩
  have hnn : 0 ≤ (s - optSRow w q J) * (s - optSRow w q J) * rowNormSq q J :=
    Rat.mul_nonneg (rat_sq_nonneg _) (Rat.le_of_lt hq)
  grind

/-- Exact scale equivariance of the optimal row scale: `s*(α w, q) = α · s*(w, q)`. -/
theorem srow_opt_scale_equivariant {κ : Type} (α : Rat) (w q : κ → Rat) (J : List κ) :
    optSRow (fun k => α * w k) q J = α * optSRow w q J := by
  simp only [optSRow, rowDot_scale_l, Rat.div_def]
  grind

/-- Exact scaling of optimal squared error: `err*(α w, q) = α² · err*(w, q)`. -/
theorem srow_err_scales_sq {κ : Type} (α : Rat) (w q : κ → Rat) (J : List κ) :
    rowErrSq (fun k => α * w k) q (optSRow (fun k => α * w k) q J) J =
      (α * α) * rowErrSq w q (optSRow w q J) J := by
  rw [srow_opt_scale_equivariant, rowErrSq_expand, rowErrSq_expand, rowNormSq_scale, rowDot_scale_l]
  grind

/-- **Exact `s_row` relative-error scale invariance.** Scaling any row `w` by any non-zero `α`
and refitting `s_row` leaves the per-row relative squared error `‖w - s* q‖² / ‖w‖²` identically
unchanged. -/
theorem srow_rel_err_scale_invariant {κ : Type} (α : Rat) (hα : α ≠ 0) (w q : κ → Rat) (J : List κ)
    (hw : rowNormSq w J ≠ 0) :
    rowErrSq (fun k => α * w k) q (optSRow (fun k => α * w k) q J) J /
      rowNormSq (fun k => α * w k) J =
      rowErrSq w q (optSRow w q J) J / rowNormSq w J := by
  rw [srow_err_scales_sq, rowNormSq_scale]
  have hα2 : α * α ≠ 0 := by
    intro h
    rcases Rat.mul_eq_zero.mp h with h1 | h1
    · exact hα h1
    · exact hα h1
  have hm : ((α * α) * rowErrSq w q (optSRow w q J) J / ((α * α) * rowNormSq w J) -
      rowErrSq w q (optSRow w q J) J / rowNormSq w J) * ((α * α) * rowNormSq w J) = 0 := by
    have c1 : (((α * α) * rowNormSq w J))⁻¹ * ((α * α) * rowNormSq w J) = 1 :=
      Rat.inv_mul_cancel _ (by
        intro h
        rcases Rat.mul_eq_zero.mp h with h1 | h1
        · exact hα2 h1
        · exact hw h1)
    have c2 : (rowNormSq w J)⁻¹ * rowNormSq w J = 1 := Rat.inv_mul_cancel _ hw
    simp only [Rat.div_def]
    grind
  rcases Rat.mul_eq_zero.mp hm with hz | hz
  · grind
  · rcases Rat.mul_eq_zero.mp hz with h1 | h1
    · exact absurd h1 hα2
    · exact absurd h1 hw

/-! ### Two-sided `H_out` residual alignment identity and block rotation -/

/-- **Exact pairwise alignment identity** for the residual penalty of `rot_out = 1`:
`2 · (N · ∑ F_i s_i - (∑ F_i)(∑ s_i)) = ∑_i ∑_j (F_i - F_j)(s_i - s_j)`. -/
theorem rot_out1_alignment_identity {ι : Type} (I : List ι) (F s : ι → Rat) :
    2 * ((I.length : Rat) * LS I (fun i => F i * s i) - LS I F * LS I s) =
      LS I (fun i => LS I (fun j => (F i - F j) * (s i - s j))) := by
  have hexp : LS I (fun i => LS I (fun j => (F i - F j) * (s i - s j))) =
      LS I (fun i => LS I (fun j => (F i * s i + F j * s j) - (F i * s j + F j * s i))) :=
    LS_congr I (fun i _ => LS_congr I (fun j _ => by grind))
  rw [hexp]
  have hsub : LS I (fun i => LS I (fun j => (F i * s i + F j * s j) - (F i * s j + F j * s i))) =
      LS I (fun i => LS I (fun j => F i * s i + F j * s j)) -
      LS I (fun i => LS I (fun j => F i * s j + F j * s i)) := by
    rw [LS_congr I (fun i _ => LS_sub _ _ I), LS_sub]
  rw [hsub]
  have h1 : LS I (fun i => LS I (fun j => F i * s i + F j * s j)) =
      2 * ((I.length : Rat) * LS I (fun i => F i * s i)) := by
    rw [LS_congr I (fun i _ => LS_add _ _ I), LS_add]
    have ha : LS I (fun i => LS I (fun _ => F i * s i)) =
        (I.length : Rat) * LS I (fun i => F i * s i) := by
      rw [LS_congr I (fun i _ => LS_const (F i * s i) I), LS_const_mul]
    have hb : LS I (fun _ => LS I (fun j => F j * s j)) =
        (I.length : Rat) * LS I (fun i => F i * s i) := LS_const _ I
    rw [ha, hb]
    grind
  have h2 : LS I (fun i => LS I (fun j => F i * s j + F j * s i)) = 2 * (LS I F * LS I s) := by
    rw [LS_congr I (fun i _ => LS_add _ _ I), LS_add]
    have ha : LS I (fun i => LS I (fun j => F i * s j)) = LS I F * LS I s :=
      (LS_mul_LS I I F s).symm
    have hb : LS I (fun i => LS I (fun j => F j * s i)) = LS I F * LS I s := by
      rw [LS_swap, ← LS_mul_LS]
    rw [ha, hb]
    grind
  rw [h1, h2]
  grind

/-- Equivalent half-factor form: `N · ∑ F_i s_i - (∑ F_i)(∑ s_i) = (1/2) · ∑_i ∑_j (F_i - F_j)(s_i - s_j)`. -/
theorem rot_out1_alignment_half {ι : Type} (I : List ι) (F s : ι → Rat) :
    (I.length : Rat) * LS I (fun i => F i * s i) - LS I F * LS I s =
      ((1 : Rat) / 2) * LS I (fun i => LS I (fun j => (F i - F j) * (s i - s j))) := by
  have h := rot_out1_alignment_identity I F s
  rw [← h]
  grind

/-- For one-sided `H_out = c · I` (constant `F`), the alignment residual is identically zero. -/
theorem rot_out1_residual_zero_of_const_F {ι : Type} (I : List ι) (c : Rat) (F s : ι → Rat)
    (hF : ∀ i ∈ I, F i = c) :
    (I.length : Rat) * LS I (fun i => F i * s i) - LS I F * LS I s = 0 := by
  rw [rot_out1_alignment_half]
  have hz : LS I (fun i => LS I (fun j => (F i - F j) * (s i - s j))) = 0 :=
    LS_eq_zero _ I (fun i hi => LS_eq_zero _ I (fun j hj => by rw [hF i hi, hF j hj]; grind))
  rw [hz, Rat.mul_zero]

/-- For uniform row energy (constant `s`), the alignment residual is identically zero. -/
theorem rot_out1_residual_zero_of_const_s {ι : Type} (I : List ι) (c : Rat) (F s : ι → Rat)
    (hs : ∀ i ∈ I, s i = c) :
    (I.length : Rat) * LS I (fun i => F i * s i) - LS I F * LS I s = 0 := by
  rw [rot_out1_alignment_half]
  have hz : LS I (fun i => LS I (fun j => (F i - F j) * (s i - s j))) = 0 :=
    LS_eq_zero _ I (fun i hi => LS_eq_zero _ I (fun j hj => by rw [hs i hi, hs j hj]; grind))
  rw [hz, Rat.mul_zero]

/-- Mean of a function over a list (0 on the empty list). -/
def listMean {ι : Type} (B : List ι) (f : ι → Rat) : Rat :=
  LS B f / (B.length : Rat)

/-- Within a single block `B`, replacing `F` by its block mean `F̄` removes *exactly* the
within-block covariance `∑_{i ∈ B} (F_i - F̄)(s_i - s̄)`. -/
theorem block_within_alignment_exact {ι : Type} (B : List ι) (F s : ι → Rat) :
    LS B (fun i => F i * s i) - LS B (fun i => listMean B F * s i) =
      LS B (fun i => (F i - listMean B F) * (s i - listMean B s)) := by
  cases B with
  | nil => simp only [LS_nil]; grind
  | cons x xs =>
    let B' := x :: xs
    have hlen : (B'.length : Rat) ≠ 0 := by
      have hpos : (0 : Nat) < B'.length := by simp [B']
      have hr : (0 : Rat) < (B'.length : Rat) := by exact_mod_cast hpos
      exact Rat.ne_of_gt hr
    have hsum_zero : LS B' (fun i => F i - listMean B' F) = 0 := by
      rw [LS_sub, LS_const]
      simp only [listMean, Rat.div_def]
      have hc : (B'.length : Rat) * (B'.length : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ hlen
      grind
    rw [LS_congr B' (fun i _ => show (F i - listMean B' F) * (s i - listMean B' s) =
      (F i * s i - listMean B' F * s i) - (F i - listMean B' F) * listMean B' s by grind)]
    rw [LS_sub, LS_mul_const, hsum_zero, Rat.zero_mul, LS_sub]
    grind

/-- **Block rotation decomposition.** Summing over a partition of rows into blocks `Bs`,
the total weighted error `∑_b ∑_{i ∈ b} F_i s_i` equals the block-averaged (between-block) term
plus the exact within-block alignment terms removed by block rotation. -/
theorem block_rotation_removes_within {ι : Type} (Bs : List (List ι)) (F s : ι → Rat) :
    LS Bs (fun B => LS B (fun i => F i * s i)) =
      LS Bs (fun B => LS B (fun i => listMean B F * s i)) +
      LS Bs (fun B => LS B (fun i => (F i - listMean B F) * (s i - listMean B s))) := by
  rw [← LS_add]
  refine LS_congr Bs (fun B _ => ?_)
  have h := block_within_alignment_exact B F s
  grind

/-- **Outlier row attenuation by block rotation (`H16`, `H128`).** Averaging a single outlier row
of ratio `ρ > 1` across a block of size `B ≥ 2` strictly lowers its effective Fisher weight to
`(ρ + (B - 1)) / B`, and `H128` strictly dominates `H16`. -/
theorem outlier_row_block_suppression (rho : Rat) (hrho : 1 < rho) :
    (rho + 15) / 16 < rho ∧
    (rho + 127) / 128 < (rho + 15) / 16 ∧
    (16 + 15 : Rat) / 16 = (31 : Rat) / 16 ∧
    (100 + 15 : Rat) / 16 = (115 : Rat) / 16 ∧
    (100 + 127 : Rat) / 128 = (227 : Rat) / 128 ∧
    (1000 + 15 : Rat) / 16 = (1015 : Rat) / 16 ∧
    (1000 + 127 : Rat) / 128 = (1127 : Rat) / 128 := by
  grind

end Scale

/-! ## Section 5: adversarial checks — KFC pre-scaling no-op, sparse outlier law, H16 orthogonality -/

section Adversarial

/-- **Row-level KFC sensitivity pre-scaling invariance — on a *fixed* code grid.** Under `rot_out = 1`
(diagonal `H_out`) and exact `s_row` refit, pre-scaling row `w` by *any* positive sensitivity
`γ > 0` while scaling its Hessian weight `F ↦ F / γ²` leaves the weighted squared error identically
unchanged. *Scope:* the integer grid `q` is the same before and after pre-scaling — only the scale is
refit on the pre-scaled row; re-quantizing `γ·w` to a new grid is *not* modelled here (the exactly
1-homogeneous case is `kfc_prescale_equivariant_quant`). -/
theorem kfc_prescale_row_err_invariant {κ : Type} (F gamma : Rat) (hgamma : 0 < gamma)
    (w q : κ → Rat) (J : List κ) :
    (F / (gamma * gamma)) *
      rowErrSq (fun k => gamma * w k) q (optSRow (fun k => gamma * w k) q J) J =
    F * rowErrSq w q (optSRow w q J) J := by
  rw [srow_err_scales_sq]
  have hgne : gamma ≠ 0 := Rat.ne_of_gt hgamma
  have hg2 : gamma * gamma ≠ 0 := by
    intro h
    rcases Rat.mul_eq_zero.mp h with h1 | h1
    · exact hgne h1
    · exact hgne h1
  have hc : (gamma * gamma)⁻¹ * (gamma * gamma) = 1 := Rat.inv_mul_cancel _ hg2
  rw [Rat.div_def, Rat.mul_assoc F ((gamma * gamma)⁻¹), ← Rat.mul_assoc ((gamma * gamma)⁻¹),
    hc, Rat.one_mul]

/-- **Full-matrix KFC sensitivity pre-scaling is a no-op on a *fixed* grid.** Under `rot_out = 1`
(`H_out = diag(F)`) and exact per-row `s_row`, pre-scaling every row `i` by an arbitrary `γ_i > 0`
leaves the total weighted objective **and** every de-scaled reconstructed entry `γ_i⁻¹ (s_i*' Q_ik)`
identically unchanged. *Scope:* `Q` is held fixed — the same grid before and after pre-scaling.
The theorem makes no claim about a pipeline that re-quantizes `γ_i W_i` to a new grid `Q'_i`; for
that case see `kfc_prescale_equivariant_quant`, which *assumes* exact 1-homogeneity. -/
theorem kfc_prescale_noop_under_rot_out1 {ι κ : Type} (I : List ι) (J : List κ)
    (F gamma : ι → Rat) (W Q : ι → κ → Rat) (hgamma : ∀ i ∈ I, 0 < gamma i) :
    LS I (fun i => (F i / (gamma i * gamma i)) *
      rowErrSq (fun k => gamma i * W i k) (Q i) (optSRow (fun k => gamma i * W i k) (Q i) J) J) =
    LS I (fun i => F i * rowErrSq (W i) (Q i) (optSRow (W i) (Q i) J) J) ∧
    ∀ i ∈ I, ∀ k : κ,
      (gamma i)⁻¹ * (optSRow (fun l => gamma i * W i l) (Q i) J * Q i k) =
        optSRow (W i) (Q i) J * Q i k := by
  refine ⟨LS_congr I (fun i hi => kfc_prescale_row_err_invariant (F i) (gamma i) (hgamma i hi) (W i) (Q i) J), ?_⟩
  intro i hi k
  rw [srow_opt_scale_equivariant]
  have hc : (gamma i)⁻¹ * gamma i = 1 := Rat.inv_mul_cancel _ (Rat.ne_of_gt (hgamma i hi))
  rw [← Rat.mul_assoc, ← Rat.mul_assoc, hc, Rat.one_mul]

/-- **Exactly 1-homogeneous quantizer invariance — an *assumption*, not a property of real encoders.**
If the quantizer applied to the pre-scaled row returns exactly `γ · q` (`Q' = γ Q`), then even
`s_row` is unchanged (`s*' = s*`) and the weighted objective is identically invariant. Positive
1-homogeneity is a hypothesis here: real trellis/lattice quantizers obey it only up to grid
rounding (finite precision of the scale, clipping), which is not modelled; no statement about a
real re-quantizing encoder is made. -/
theorem kfc_prescale_equivariant_quant {κ : Type} (F gamma : Rat) (hgamma : 0 < gamma)
    (w q : κ → Rat) (J : List κ) :
    optSRow (fun k => gamma * w k) (fun k => gamma * q k) J = optSRow w q J ∧
    (F / (gamma * gamma)) *
      rowErrSq (fun k => gamma * w k) (fun k => gamma * q k)
        (optSRow (fun k => gamma * w k) (fun k => gamma * q k) J) J =
    F * rowErrSq w q (optSRow w q J) J := by
  have hgne : gamma ≠ 0 := Rat.ne_of_gt hgamma
  have hg2 : gamma * gamma ≠ 0 := by
    intro h
    rcases Rat.mul_eq_zero.mp h with h1 | h1
    · exact hgne h1
    · exact hgne h1
  have hc : (gamma * gamma)⁻¹ * (gamma * gamma) = 1 := Rat.inv_mul_cancel _ hg2
  have hs : optSRow (fun k => gamma * w k) (fun k => gamma * q k) J = optSRow w q J := by
    simp only [optSRow]
    have hd : rowDot (fun k => gamma * w k) (fun k => gamma * q k) J = (gamma * gamma) * rowDot w q J := by
      simp only [rowDot]
      rw [LS_congr J (fun k _ => show (gamma * w k) * (gamma * q k) = (gamma * gamma) * (w k * q k) by grind)]
      exact LS_const_mul (gamma * gamma) _ J
    rw [hd, rowNormSq_scale]
    by_cases hq : rowNormSq q J = 0
    · simp only [hq, Rat.mul_zero, Rat.div_def, Rat.inv_zero]
    · have hmul : ((gamma * gamma) * rowDot w q J / ((gamma * gamma) * rowNormSq q J) -
          rowDot w q J / rowNormSq q J) * ((gamma * gamma) * rowNormSq q J) = 0 := by
        have c1 : ((gamma * gamma) * rowNormSq q J)⁻¹ * ((gamma * gamma) * rowNormSq q J) = 1 :=
          Rat.inv_mul_cancel _ (by
            intro h
            rcases Rat.mul_eq_zero.mp h with h1 | h1
            · exact hg2 h1
            · exact hq h1)
        have c2 : (rowNormSq q J)⁻¹ * rowNormSq q J = 1 := Rat.inv_mul_cancel _ hq
        simp only [Rat.div_def]
        grind
      rcases Rat.mul_eq_zero.mp hmul with hz | hz
      · grind
      · rcases Rat.mul_eq_zero.mp hz with h1 | h1
        · exact absurd h1 hg2
        · exact absurd h1 hq
  refine ⟨hs, ?_⟩
  rw [hs, rowErrSq_expand, rowErrSq_expand, rowNormSq_scale, rowNormSq_scale]
  have hd : rowDot (fun k => gamma * w k) (fun k => gamma * q k) J = (gamma * gamma) * rowDot w q J := by
    simp only [rowDot]
    rw [LS_congr J (fun k _ => show (gamma * w k) * (gamma * q k) = (gamma * gamma) * (w k * q k) by grind)]
    exact LS_const_mul (gamma * gamma) _ J
  rw [hd]
  have hfac : (gamma * gamma) * rowNormSq w J - 2 * optSRow w q J * ((gamma * gamma) * rowDot w q J) +
      optSRow w q J * optSRow w q J * ((gamma * gamma) * rowNormSq q J) =
      (gamma * gamma) * (rowNormSq w J - 2 * optSRow w q J * rowDot w q J +
        optSRow w q J * optSRow w q J * rowNormSq q J) := by grind
  rw [hfac, Rat.div_def, Rat.mul_assoc F ((gamma * gamma)⁻¹),
    ← Rat.mul_assoc ((gamma * gamma)⁻¹), hc, Rat.one_mul]

/-- Explicit 2-row instance of the **fixed-grid** sensitivity pre-scaling invariance:
with `F = (1, 1)`, `γ = (1, 10)`, `W₀ = W₁ = (3, 4)` and the *same* grid `Q₀ = Q₁ = (1, 1)` before
and after pre-scaling, `s_row` shifts from `(7/2, 7/2)` to `(7/2, 35)`, yet the de-scaled
reconstruction is unchanged and the total weighted objective difference is identically `0`.
The grid is not re-searched for `γ_i W_i` (it is held fixed, as in
`kfc_prescale_noop_under_rot_out1`). -/
theorem kfc_prescale_counterexample :
    let W : Bool → Bool → Rat := fun _ k => if k then 4 else 3
    let Q : Bool → Bool → Rat := fun _ _ => 1
    let F : Bool → Rat := fun _ => 1
    let gam : Bool → Rat := fun i => if i then 10 else 1
    optSRow (W false) (Q false) [false, true] = (7 : Rat) / 2 ∧
    optSRow (W true) (Q true) [false, true] = (7 : Rat) / 2 ∧
    optSRow (fun k => gam true * W true k) (Q true) [false, true] = 35 ∧
    LS [false, true] (fun i => (F i / (gam i * gam i)) *
      rowErrSq (fun k => gam i * W i k) (Q i)
        (optSRow (fun k => gam i * W i k) (Q i) [false, true]) [false, true]) -
    LS [false, true] (fun i => F i *
      rowErrSq (W i) (Q i) (optSRow (W i) (Q i) [false, true]) [false, true]) = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [optSRow, rowDot, rowNormSq, LS_cons, LS_nil]; grind
  · simp only [optSRow, rowDot, rowNormSq, LS_cons, LS_nil]; grind
  · simp only [optSRow, rowDot, rowNormSq, LS_cons, LS_nil]; grind
  · have hinv := (kfc_prescale_noop_under_rot_out1 [false, true] [false, true]
      (fun _ => (1 : Rat)) (fun i => if i then 10 else 1)
      (fun _ k => if k then 4 else 3) (fun _ _ => 1)
      (by intro i hi; cases i <;> grind)).1
    rw [hinv]
    exact Rat.sub_self

/-! ### Sparse outlier sidecar obeys the same break-even law as LRC -/

/-- Effective cost (bpw) of storing fraction `δ` of weights as outliers (`bVal` value bits + `bIdx` index bits). -/
def outlierCost (delta bVal bIdx : Rat) : Rat := delta * (bVal + bIdx)

/-- At `δ = 0.5% = 1/200`, FP16 outlier *values* alone cost `0.08 = 2/25` bpw. -/
theorem outlier_fp16_vals_cost : outlierCost ((1 : Rat) / 200) 16 0 = (2 : Rat) / 25 := by
  simp only [outlierCost]
  grind

/-- **Unified break-even law.** For any effective trellis gain `gain` (no sign condition is
needed, as in `lrc_breakeven_iff`), a sparse outlier sidecar beats spending the same bit budget on
trellis precision iff its captured energy share `φ_out` exceeds `1 - gain⁻¹` — the exact same
threshold law as WI-FS-LRC.
(Note: numerical Gaussian `erfc` energy values such as `4.86%` require `ℝ`/`erfc` and are not
claimed as theorems over `ℚ`.) -/
theorem outlier_sidecar_breakeven_iff (E0 phiOut gain : Rat) (hE0 : 0 < E0) :
    E0 * (1 - phiOut) < E0 * gain⁻¹ ↔ 1 - gain⁻¹ < phiOut :=
  lrc_breakeven_iff E0 phiOut gain hE0

/-- Index overhead strictly raises the required outlier energy share (for `0 < gainVals < gainFull`). -/
theorem outlier_idx_overhead_strictly_tightens (gainVals gainFull : Rat)
    (h1 : 0 < gainVals) (h2 : gainVals < gainFull) :
    1 - gainVals⁻¹ < 1 - gainFull⁻¹ := by
  have hi1 : 0 < gainVals⁻¹ := Rat.inv_pos.mpr h1
  have hfull : 0 < gainFull := rat_lt_trans h1 h2
  have hi2 : 0 < gainFull⁻¹ := Rat.inv_pos.mpr hfull
  have hcmp : gainFull⁻¹ < gainVals⁻¹ := by
    have hm := Rat.mul_lt_mul_of_pos_left h2 (Rat.mul_pos hi1 hi2)
    have c1 : gainVals⁻¹ * gainVals = 1 := Rat.inv_mul_cancel _ (Rat.ne_of_gt h1)
    have c2 : gainFull⁻¹ * gainFull = 1 := Rat.inv_mul_cancel _ (Rat.ne_of_gt hfull)
    have hl : gainVals⁻¹ * gainFull⁻¹ * gainVals = gainFull⁻¹ := by
      have : gainVals⁻¹ * gainFull⁻¹ * gainVals = (gainVals⁻¹ * gainVals) * gainFull⁻¹ := by grind
      rw [this, c1, Rat.one_mul]
    have hr : gainVals⁻¹ * gainFull⁻¹ * gainFull = gainVals⁻¹ := by
      rw [Rat.mul_assoc, c2, Rat.mul_one]
    rw [hl, hr] at hm
    exact hm
  grind

/-- Sidecar and LRC with equal effective trellis gain share the *exact same* break-even predicate
(again for any `gain`, with no sign condition). -/
theorem outlier_lrc_unified_breakeven (E0 phi gain : Rat) (hE0 : 0 < E0) :
    (E0 * (1 - phi) < E0 * gain⁻¹) ↔ (1 - gain⁻¹ < phi) :=
  lrc_breakeven_iff E0 phi gain hE0

/-! ### H16 Walsh-Hadamard butterfly: exact Parseval norm preservation and involution -/

/-- Index partner in a 16-lane XOR butterfly. -/
private def xor16 (i : Fin 16) (s : Nat) : Fin 16 :=
  ⟨(i.val ^^^ s) % 16, Nat.mod_lt _ (by decide)⟩

/-- One XOR-butterfly stage at stride `s` (matches `intel_sub_group_shuffle_xor(x, s)`):
for every pair `(i, i ^^^ s)`, replaces `(x_i, x_{i ^^^ s})` by `(x_i + x_{i ^^^ s}, x_i - x_{i ^^^ s})`
with the `+` branch on the lower index. -/
def h16Stage (s : Nat) (x : Fin 16 → Rat) (i : Fin 16) : Rat :=
  let j := xor16 i s
  if i.val &&& s = 0 then x i + x j else x j - x i

/-- Full 4-stage unnormalised H16 butterfly (strides `1, 2, 4, 8`). -/
def h16Apply (x : Fin 16 → Rat) : Fin 16 → Rat :=
  h16Stage 8 (h16Stage 4 (h16Stage 2 (h16Stage 1 x)))

/-- Explicit enumeration of `Fin 16` for kernel-clean reduction. -/
def fin16List : List (Fin 16) :=
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

/-- Exact squared Euclidean norm on `Fin 16`. -/
def norm16 (x : Fin 16 → Rat) : Rat :=
  LS fin16List (fun i => x i * x i)

private theorem pair_parseval (a b : Rat) :
    (a + b) * (a + b) + (a - b) * (a - b) = 2 * (a * a + b * b) := by grind

/-- Generic 8-pair sum identity: no ring solver needed, linear-time `rw` only. -/
private theorem sum8_pair_parseval
    (a0 b0 a1 b1 a2 b2 a3 b3 a4 b4 a5 b5 a6 b6 a7 b7 : Rat) :
    ((a0 + b0) * (a0 + b0) + (a0 - b0) * (a0 - b0)) +
    (((a1 + b1) * (a1 + b1) + (a1 - b1) * (a1 - b1)) +
    (((a2 + b2) * (a2 + b2) + (a2 - b2) * (a2 - b2)) +
    (((a3 + b3) * (a3 + b3) + (a3 - b3) * (a3 - b3)) +
    (((a4 + b4) * (a4 + b4) + (a4 - b4) * (a4 - b4)) +
    (((a5 + b5) * (a5 + b5) + (a5 - b5) * (a5 - b5)) +
    (((a6 + b6) * (a6 + b6) + (a6 - b6) * (a6 - b6)) +
    ((a7 + b7) * (a7 + b7) + (a7 - b7) * (a7 - b7)))))))) =
    2 * ((a0 * a0 + b0 * b0) + ((a1 * a1 + b1 * b1) + ((a2 * a2 + b2 * b2) +
      ((a3 * a3 + b3 * b3) + ((a4 * a4 + b4 * b4) + ((a5 * a5 + b5 * b5) +
      ((a6 * a6 + b6 * b6) + (a7 * a7 + b7 * b7)))))))) := by
  rw [pair_parseval a0 b0, pair_parseval a1 b1, pair_parseval a2 b2, pair_parseval a3 b3,
      pair_parseval a4 b4, pair_parseval a5 b5, pair_parseval a6 b6, pair_parseval a7 b7]
  simp only [← Rat.mul_add]

private theorem xor16_invol :
    ∀ s ∈ ([1, 2, 4, 8] : List Nat), ∀ i : Fin 16, xor16 (xor16 i s) s = i := by decide

private theorem xor16_flip_bit :
    ∀ s ∈ ([1, 2, 4, 8] : List Nat), ∀ i : Fin 16,
      (((xor16 i s).val &&& s) == 0) = !((i.val &&& s) == 0) := by decide

private theorem xor16_comm :
    ∀ s ∈ ([1, 2, 4, 8] : List Nat), ∀ t ∈ ([1, 2, 4, 8] : List Nat), ∀ i : Fin 16,
      xor16 (xor16 i s) t = xor16 (xor16 i t) s := by decide

private theorem xor16_pres_other_bit :
    ∀ s ∈ ([1, 2, 4, 8] : List Nat), ∀ t ∈ ([1, 2, 4, 8] : List Nat), s ≠ t → ∀ i : Fin 16,
      (((xor16 i s).val &&& t) == 0) = ((i.val &&& t) == 0) := by decide

/-- Every single butterfly stage doubles squared norm exactly (no rounding, no SLM). -/
theorem h16_stage_parseval (s : Nat) (hs : s = 1 ∨ s = 2 ∨ s = 4 ∨ s = 8) (x : Fin 16 → Rat) :
    norm16 (h16Stage s x) = 2 * norm16 x := by
  rcases hs with rfl | rfl | rfl | rfl
  · -- stride 1: pairs (0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)
    have hsum := sum8_pair_parseval
      (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) (x 7)
      (x 8) (x 9) (x 10) (x 11) (x 12) (x 13) (x 14) (x 15)
    simp only [norm16, fin16List, h16Stage, xor16, LS_cons, LS_nil, Rat.add_zero]
    rw [show ∀ a b c d e f g h i j k l m n o p : Rat,
        a + (b + (c + (d + (e + (f + (g + (h + (i + (j + (k + (l + (m + (n + (o + p)))))))))))))) =
        (a + b) + ((c + d) + ((e + f) + ((g + h) + ((i + j) + ((k + l) + ((m + n) + (o + p)))))))
        by intro a b c d e f g h i j k l m n o p; ac_rfl]
    rw [show ∀ a b c d e f g h i j k l m n o p : Rat,
        a + (b + (c + (d + (e + (f + (g + (h + (i + (j + (k + (l + (m + (n + (o + p)))))))))))))) =
        (a + b) + ((c + d) + ((e + f) + ((g + h) + ((i + j) + ((k + l) + ((m + n) + (o + p)))))))
        by intro a b c d e f g h i j k l m n o p; ac_rfl]
    exact hsum
  · -- stride 2: pairs (0,2),(1,3),(4,6),(5,7),(8,10),(9,11),(12,14),(13,15)
    have hsum := sum8_pair_parseval
      (x 0) (x 2) (x 1) (x 3) (x 4) (x 6) (x 5) (x 7)
      (x 8) (x 10) (x 9) (x 11) (x 12) (x 14) (x 13) (x 15)
    simp only [norm16, fin16List, h16Stage, xor16, LS_cons, LS_nil, Rat.add_zero]
    rw [show ∀ a b c d e f g h i j k l m n o p : Rat,
        a + (b + (c + (d + (e + (f + (g + (h + (i + (j + (k + (l + (m + (n + (o + p)))))))))))))) =
        (a + c) + ((b + d) + ((e + g) + ((f + h) + ((i + k) + ((j + l) + ((m + o) + (n + p)))))))
        by intro a b c d e f g h i j k l m n o p; ac_rfl]
    rw [show ∀ a b c d e f g h i j k l m n o p : Rat,
        a + (b + (c + (d + (e + (f + (g + (h + (i + (j + (k + (l + (m + (n + (o + p)))))))))))))) =
        (a + c) + ((b + d) + ((e + g) + ((f + h) + ((i + k) + ((j + l) + ((m + o) + (n + p)))))))
        by intro a b c d e f g h i j k l m n o p; ac_rfl]
    exact hsum
  · -- stride 4: pairs (0,4),(1,5),(2,6),(3,7),(8,12),(9,13),(10,14),(11,15)
    have hsum := sum8_pair_parseval
      (x 0) (x 4) (x 1) (x 5) (x 2) (x 6) (x 3) (x 7)
      (x 8) (x 12) (x 9) (x 13) (x 10) (x 14) (x 11) (x 15)
    simp only [norm16, fin16List, h16Stage, xor16, LS_cons, LS_nil, Rat.add_zero]
    rw [show ∀ a b c d e f g h i j k l m n o p : Rat,
        a + (b + (c + (d + (e + (f + (g + (h + (i + (j + (k + (l + (m + (n + (o + p)))))))))))))) =
        (a + e) + ((b + f) + ((c + g) + ((d + h) + ((i + m) + ((j + n) + ((k + o) + (l + p)))))))
        by intro a b c d e f g h i j k l m n o p; ac_rfl]
    rw [show ∀ a b c d e f g h i j k l m n o p : Rat,
        a + (b + (c + (d + (e + (f + (g + (h + (i + (j + (k + (l + (m + (n + (o + p)))))))))))))) =
        (a + e) + ((b + f) + ((c + g) + ((d + h) + ((i + m) + ((j + n) + ((k + o) + (l + p)))))))
        by intro a b c d e f g h i j k l m n o p; ac_rfl]
    exact hsum
  · -- stride 8: pairs (0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15)
    have hsum := sum8_pair_parseval
      (x 0) (x 8) (x 1) (x 9) (x 2) (x 10) (x 3) (x 11)
      (x 4) (x 12) (x 5) (x 13) (x 6) (x 14) (x 7) (x 15)
    simp only [norm16, fin16List, h16Stage, xor16, LS_cons, LS_nil, Rat.add_zero]
    rw [show ∀ a b c d e f g h i j k l m n o p : Rat,
        a + (b + (c + (d + (e + (f + (g + (h + (i + (j + (k + (l + (m + (n + (o + p)))))))))))))) =
        (a + i) + ((b + j) + ((c + k) + ((d + l) + ((e + m) + ((f + n) + ((g + o) + (h + p)))))))
        by intro a b c d e f g h i j k l m n o p; ac_rfl]
    rw [show ∀ a b c d e f g h i j k l m n o p : Rat,
        a + (b + (c + (d + (e + (f + (g + (h + (i + (j + (k + (l + (m + (n + (o + p)))))))))))))) =
        (a + i) + ((b + j) + ((c + k) + ((d + l) + ((e + m) + ((f + n) + ((g + o) + (h + p)))))))
        by intro a b c d e f g h i j k l m n o p; ac_rfl]
    exact hsum

/-- **H16 exact Parseval identity:** `‖H16 x‖² = 16 · ‖x‖²` for every vector `x : Fin 16 → Rat`. -/
theorem h16_parseval (x : Fin 16 → Rat) :
    norm16 (h16Apply x) = 16 * norm16 x := by
  simp only [h16Apply]
  rw [h16_stage_parseval 8 (Or.inr (Or.inr (Or.inr rfl))),
      h16_stage_parseval 4 (Or.inr (Or.inr (Or.inl rfl))),
      h16_stage_parseval 2 (Or.inr (Or.inl rfl)),
      h16_stage_parseval 1 (Or.inl rfl)]
  grind

/-- Every single butterfly stage is an involution scaled by `2`. -/
theorem h16_stage_involution (s : Nat) (hs : s = 1 ∨ s = 2 ∨ s = 4 ∨ s = 8)
    (x : Fin 16 → Rat) (i : Fin 16) :
    h16Stage s (h16Stage s x) i = 2 * x i := by
  have hmem : s ∈ ([1, 2, 4, 8] : List Nat) := by
    rcases hs with rfl | rfl | rfl | rfl <;> simp
  have hinv := xor16_invol s hmem i
  have hflip := xor16_flip_bit s hmem i
  simp only [h16Stage]
  by_cases hb : i.val &&& s = 0
  · have hb_j : (xor16 i s).val &&& s ≠ 0 := by
      have : ((i.val &&& s) == 0) = true := beq_iff_eq.mpr hb
      rw [this] at hflip
      simp at hflip
      exact hflip
    simp only [hb, hb_j, ite_true, ite_false, hinv]
    grind
  · have hb_j : (xor16 i s).val &&& s = 0 := by
      have : ((i.val &&& s) == 0) = false := beq_eq_false_iff_ne.mpr hb
      rw [this] at hflip
      simp at hflip
      exact hflip
    simp only [hb, hb_j, ite_true, ite_false, hinv]
    grind

/-- Two distinct (or equal) butterfly stages commute. -/
theorem h16_stage_comm (s t : Nat)
    (hs : s = 1 ∨ s = 2 ∨ s = 4 ∨ s = 8) (ht : t = 1 ∨ t = 2 ∨ t = 4 ∨ t = 8)
    (x : Fin 16 → Rat) (i : Fin 16) :
    h16Stage s (h16Stage t x) i = h16Stage t (h16Stage s x) i := by
  by_cases hst : s = t
  · subst hst; rfl
  · have hms : s ∈ ([1, 2, 4, 8] : List Nat) := by
      rcases hs with rfl | rfl | rfl | rfl <;> simp
    have hmt : t ∈ ([1, 2, 4, 8] : List Nat) := by
      rcases ht with rfl | rfl | rfl | rfl <;> simp
    have hc := xor16_comm s hms t hmt i
    have hpt := xor16_pres_other_bit s hms t hmt hst i
    have hps := xor16_pres_other_bit t hmt s hms (fun h => hst h.symm) i
    simp only [h16Stage]
    by_cases hbs : i.val &&& s = 0 <;> by_cases hbt : i.val &&& t = 0
    · have hbs' : (xor16 i t).val &&& s = 0 := by
        rw [beq_iff_eq.mpr hbs] at hps; exact beq_iff_eq.mp hps
      have hbt' : (xor16 i s).val &&& t = 0 := by
        rw [beq_iff_eq.mpr hbt] at hpt; exact beq_iff_eq.mp hpt
      simp only [hbs, hbt, hbs', hbt', ite_true, hc]; grind
    · have hbs' : (xor16 i t).val &&& s = 0 := by
        rw [beq_iff_eq.mpr hbs] at hps; exact beq_iff_eq.mp hps
      have hbt' : (xor16 i s).val &&& t ≠ 0 := by
        rw [beq_eq_false_iff_ne.mpr hbt] at hpt; exact beq_eq_false_iff_ne.mp hpt
      simp only [hbs, hbt, hbs', hbt', ite_true, ite_false, hc]; grind
    · have hbs' : (xor16 i t).val &&& s ≠ 0 := by
        rw [beq_eq_false_iff_ne.mpr hbs] at hps; exact beq_eq_false_iff_ne.mp hps
      have hbt' : (xor16 i s).val &&& t = 0 := by
        rw [beq_iff_eq.mpr hbt] at hpt; exact beq_iff_eq.mp hpt
      simp only [hbs, hbt, hbs', hbt', ite_true, ite_false, hc]; grind
    · have hbs' : (xor16 i t).val &&& s ≠ 0 := by
        rw [beq_eq_false_iff_ne.mpr hbs] at hps; exact beq_eq_false_iff_ne.mp hps
      have hbt' : (xor16 i s).val &&& t ≠ 0 := by
        rw [beq_eq_false_iff_ne.mpr hbt] at hpt; exact beq_eq_false_iff_ne.mp hpt
      simp only [hbs, hbt, hbs', hbt', ite_false, hc]; grind

end Adversarial

/-! ## Section 6: formal multi-domain minimax MCKP and joint calibration theory

`D` calibration domains, each with its own per-layer distortion `L_d`, replace the single pooled
calibration set. Core has no `⨆`/`⨅`, so `sup` and `inf` are expressed through their defining
`∀`/`∃` properties, and every maximum is the explicit list maximum `domMax`.

**Proved:** the epigraph dual `max_d L_d = sup_{w ∈ Δ_D} ∑_d w_d L_d` and weak duality
`sup_w inf_r ∑_d w_d L_d(r) ≤ inf_r max_d L_d(r)`; a weighted multi-domain MCKP *is* a single-domain
MCKP with `w`-averaged Fisher costs, so the Section 3 `λ`-band certifies minimax-optimal allocations;
metadata bits routed to any layer with strictly positive marginal gain strictly lower the total
distortion at identical `eff_bpw`. **Refuted:** the uniform average `w = (1/2, 1/2)` as a proxy for
the worst domain (explicit 2-layer, 2-domain instance). -/

section Minimax

/-! ### Setup: simplex weights, the finite maximum over a domain list, list helpers -/

/-- Simplex weights over a domain list `D`: `w_d ≥ 0` for `d ∈ D` and `∑_{d ∈ D} w_d = 1`. -/
def simplex {δ : Type} (D : List δ) (w : δ → Rat) : Prop := (∀ d ∈ D, 0 ≤ w d) ∧ LS D w = 1

/-- Worst-case distortion over a domain list: `max_{d ∈ D} L d` (defined by cases so that on a
non-empty list it is exactly one of the `L d`; the empty list maps to `0` and is excluded by
hypothesis wherever the value is used as a maximum). -/
def domMax {δ : Type} (L : δ → Rat) : List δ → Rat
  | [] => 0
  | [d] => L d
  | d :: e :: D => max (L d) (domMax L (e :: D))

theorem le_domMax {δ : Type} (L : δ → Rat) (D : List δ) : ∀ d ∈ D, L d ≤ domMax L D := by
  induction D with
  | nil => intro d hd; simp at hd
  | cons x xs ih =>
    cases xs with
    | nil =>
      intro d hd
      simp only [List.mem_singleton] at hd
      rw [hd]
      simp only [domMax]
      exact Rat.le_refl
    | cons y ys =>
      intro d hd
      simp only [domMax]
      rcases List.mem_cons.mp hd with hx | hm
      · rw [hx]
        exact Std.left_le_max
      · exact Rat.le_trans (ih d hm) (Std.right_le_max)

theorem domMax_mem {δ : Type} (L : δ → Rat) (D : List δ) (hD : D ≠ []) :
    ∃ d ∈ D, L d = domMax L D := by
  induction D with
  | nil => exact absurd rfl hD
  | cons x xs ih =>
    cases xs with
    | nil => exact ⟨x, by simp, rfl⟩
    | cons y ys =>
      simp only [domMax]
      rcases Std.max_eq_or (a := L x) (b := domMax L (y :: ys)) with h | h
      · exact ⟨x, by simp, h.symm⟩
      · obtain ⟨d, hd, hLd⟩ := ih (by simp)
        exact ⟨d, by simp [hd], by rw [h, hLd]⟩

/-- The list maximum is the least upper bound: `max_d L_d ≤ t` iff `t` dominates every `L_d`. -/
theorem domMax_le_iff {δ : Type} (L : δ → Rat) (D : List δ) (hD : D ≠ []) (t : Rat) :
    domMax L D ≤ t ↔ ∀ d ∈ D, L d ≤ t := by
  constructor
  · intro h d hd
    exact Rat.le_trans (le_domMax L D d hd) h
  · intro h
    obtain ⟨d, hd, hLd⟩ := domMax_mem L D hD
    rw [← hLd]
    exact h d hd

/-- A sum of non-negative terms with at least one strictly positive term is strictly positive. -/
theorem LS_pos_of_nonneg {ι : Type} (f : ι → Rat) (I : List ι) (h : ∀ i ∈ I, 0 ≤ f i)
    (hpos : ∃ i ∈ I, 0 < f i) : 0 < LS I f := by
  induction I with
  | nil => obtain ⟨i, hi, _⟩ := hpos; simp at hi
  | cons x xs ih =>
    simp only [LS_cons]
    obtain ⟨i, hi, hpi⟩ := hpos
    rcases List.mem_cons.mp hi with hx | hmem
    · subst hx
      have hnn : 0 ≤ LS xs f := LS_nonneg f xs (fun j hj => h j (by simp [hj]))
      grind
    · have hnn : 0 ≤ f x := h x (by simp)
      have hpos' : 0 < LS xs f := ih (fun j hj => h j (by simp [hj])) ⟨i, hmem, hpi⟩
      grind

/-- Summing a value placed only on the occurrences of `i₀` gives `#{i₀} · c`. -/
theorem LS_if_const {δ : Type} [DecidableEq δ] (i₀ : δ) (c : Rat) (D : List δ) :
    LS D (fun d => if d = i₀ then c else 0) = (D.count i₀) * c := by
  induction D with
  | nil => simp only [LS_nil, List.count_nil]; grind
  | cons x xs ih =>
    by_cases h : x = i₀
    · subst h
      simp only [LS_cons, List.count_cons_self, ih]
      grind
    · have hb : (x == i₀) = false := beq_eq_false_iff_ne.mpr h
      simp only [LS_cons, ite_eq_right h, ih, List.count_cons, hb]
      grind

/-- Adding `c` on the occurrences of `i₀` only adds `#{i₀} · c` to the sum. -/
theorem LS_update_add {δ : Type} [DecidableEq δ] (f : δ → Rat) (c : Rat) (i₀ : δ) (D : List δ) :
    LS D (fun d => if d = i₀ then f d + c else f d) = LS D f + LS D (fun d => if d = i₀ then c else 0) := by
  induction D with
  | nil => simp only [LS_nil, Rat.zero_add]
  | cons x xs ih =>
    by_cases h : x = i₀
    · subst h
      simp only [LS_cons, ih]
      grind
    · simp only [LS_cons, ite_eq_right h, ih]
      grind

theorem rat_inv_lt_inv_of_lt {a b : Rat} (ha : 0 < a) (hb : 0 < b) (h : b < a) : a⁻¹ < b⁻¹ := by
  have hia : 0 < a⁻¹ := Rat.inv_pos.mpr ha
  have hib : 0 < b⁻¹ := Rat.inv_pos.mpr hb
  have hm : b * (b⁻¹ * a⁻¹) < a * (b⁻¹ * a⁻¹) :=
    Rat.mul_lt_mul_of_pos_right (c := b⁻¹ * a⁻¹) h (Rat.mul_pos hib hia)
  have hb' : b * (b⁻¹ * a⁻¹) = a⁻¹ := by
    rw [← Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt hb), Rat.one_mul]
  have ha' : a * (b⁻¹ * a⁻¹) = b⁻¹ := by
    rw [Rat.mul_comm b⁻¹ a⁻¹, ← Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt ha), Rat.one_mul]
  rw [hb', ha'] at hm
  exact hm

theorem pow2_rat_mono {m n : Nat} (h : m ≤ n) : (pow2 m : Rat) ≤ pow2 n := by
  induction h with
  | refl => exact Rat.le_refl
  | @step k _ ih =>
    have hs : (pow2 (k + 1) : Rat) = 2 * (pow2 k : Rat) := by simp only [pow2_succ]; push_cast; rfl
    rw [hs]
    have hpos := pow2_rat_pos k
    grind

/-- Strict companion of `pow2_rat_inv_antitone`: more rate steps mean strictly less `2^{-r}`. -/
theorem pow2_rat_inv_lt_antitone {m n : Nat} (h : m < n) : ((pow2 n : Rat))⁻¹ < ((pow2 m : Rat))⁻¹ := by
  have hmono : (pow2 m : Rat) < pow2 n := by
    have h1 : (pow2 (m + 1) : Rat) = 2 * (pow2 m : Rat) := by simp only [pow2_succ]; push_cast; rfl
    have h2 := pow2_rat_mono (show m + 1 ≤ n from h)
    have hpos := pow2_rat_pos m
    rw [h1] at h2
    grind
  exact rat_inv_lt_inv_of_lt (pow2_rat_pos n) (pow2_rat_pos m) hmono

/-! ### The Minimax Multi-Domain Epigraph Dual Theorem and weak duality -/

/-- Pointwise half of the dual identity: every weighted average is at most the maximum. -/
theorem simplex_weighted_le_domMax {δ : Type} (L : δ → Rat) (D : List δ) (w : δ → Rat)
    (hw : simplex D w) : LS D (fun d => w d * L d) ≤ domMax L D := by
  calc LS D (fun d => w d * L d) ≤ LS D (fun d => w d * domMax L D) :=
        LS_le _ _ D (fun d hd => Rat.mul_le_mul_of_nonneg_left (le_domMax L D d hd) (hw.1 d hd))
    _ = LS D w * domMax L D := LS_mul_const _ _ D
    _ = domMax L D := by rw [hw.2, Rat.one_mul]

/-- Attainment half: the supremum over the simplex is a maximum. It is attained by the one-hot
weight on a worst domain, normalised by multiplicity (`1/#{d₀}`), so no duplicate-free assumption
is needed. -/
theorem minimax_sup_attained {δ : Type} [DecidableEq δ] (L : δ → Rat) (D : List δ) (hD : D ≠ []) :
    ∃ w : δ → Rat, simplex D w ∧ LS D (fun d => w d * L d) = domMax L D := by
  obtain ⟨d₀, hd₀, hLd⟩ := domMax_mem L D hD
  have hcp : (0 : Rat) < (D.count d₀ : Rat) := by
    have h := (List.count_pos_iff).mpr hd₀
    exact_mod_cast h
  have hcn : (D.count d₀ : Rat) ≠ 0 := Rat.ne_of_gt hcp
  refine ⟨fun d => if d = d₀ then (D.count d₀ : Rat)⁻¹ else 0, ⟨fun d hd => ?_, ?_⟩, ?_⟩
  · dsimp only
    by_cases h : d = d₀
    · rw [ite_eq_left h]
      exact Rat.le_of_lt (Rat.inv_pos.mpr hcp)
    · rw [ite_eq_right h]
      exact Rat.le_refl
  · rw [LS_if_const, Rat.mul_inv_cancel _ hcn]
  · dsimp only
    have hc : LS D (fun d => (if d = d₀ then (D.count d₀ : Rat)⁻¹ else 0) * L d) =
        LS D (fun d => if d = d₀ then (D.count d₀ : Rat)⁻¹ * L d₀ else 0) := by
      refine LS_congr D (fun d _ => ?_)
      by_cases h : d = d₀
      · simp only [h, ite_true]
      · simp only [ite_eq_right h, Rat.zero_mul]
    rw [hc, LS_if_const, ← Rat.mul_assoc, Rat.mul_inv_cancel _ hcn, Rat.one_mul, hLd]

/-- **Minimax Multi-Domain Epigraph Dual Theorem.** For a non-empty domain list, the epigraph of the
worst-case distortion is exactly the set of `t` dominating every weighted average:
`max_d L_d ≤ t ↔ ∀ w ∈ Δ_D, ∑_d w_d L_d ≤ t`. With `minimax_sup_attained` (the supremum is
attained) this is `max_d L_d(r) = sup_{w ∈ Δ_D} ∑_d w_d L_d(r)` for every allocation `r`. -/
theorem minimax_epigraph_dual {δ : Type} [DecidableEq δ] (L : δ → Rat) (D : List δ) (hD : D ≠ [])
    (t : Rat) :
    domMax L D ≤ t ↔ ∀ w : δ → Rat, simplex D w → LS D (fun d => w d * L d) ≤ t := by
  constructor
  · intro h w hw
    exact Rat.le_trans (simplex_weighted_le_domMax L D w hw) h
  · intro h
    obtain ⟨w, hw, hwL⟩ := minimax_sup_attained L D hD
    rw [← hwL]
    exact h w hw

/-- **Weak duality**, `sup_{w ∈ Δ_D} inf_r ∑_d w_d L_d(r) ≤ inf_r max_d L_d(r)`, in lower-bound form:
every lower bound `a` of every weighted objective `r ↦ ∑_d w_d L_d(r)` is a lower bound of the
worst-case objective `r ↦ max_d L_d(r)`. -/
theorem minimax_weak_duality {δ ρ : Type} (L : δ → ρ → Rat) (D : List δ) (w : δ → Rat)
    (hw : simplex D w) (a : Rat) (hlb : ∀ r : ρ, a ≤ LS D (fun d => w d * L d r)) :
    ∀ r : ρ, a ≤ domMax (fun d => L d r) D :=
  fun r => Rat.le_trans (hlb r) (simplex_weighted_le_domMax (fun d => L d r) D w hw)

/-- **A dual certificate implies minimax optimality.** If `r*` minimises the `w`-weighted objective
over the feasible set and the pair is gap-free (`∑_d w_d L_d(r*) = max_d L_d(r*)`), then `r*`
minimises the worst-case distortion over the feasible set. -/
theorem minimax_dual_certificate {δ ρ : Type} (L : δ → ρ → Rat) (D : List δ) (w : δ → Rat)
    (hw : simplex D w) (feas : ρ → Prop) (rstar : ρ)
    (hmin : ∀ r, feas r → LS D (fun d => w d * L d rstar) ≤ LS D (fun d => w d * L d r))
    (hgap : domMax (fun d => L d rstar) D = LS D (fun d => w d * L d rstar)) :
    ∀ r, feas r → domMax (fun d => L d rstar) D ≤ domMax (fun d => L d r) D := by
  intro r hr
  rw [hgap]
  exact Rat.le_trans (hmin r hr) (simplex_weighted_le_domMax (fun d => L d r) D w hw)

/-- **Joint-calibration support condition (saddle point).** At a gap-free pair `(w, r)` the weights
sit only on the worst domains: `L_d(r) < max_e L_e(r)` forces `w_d = 0`. -/
theorem minimax_saddle_support {δ : Type} (L : δ → Rat) (D : List δ) (w : δ → Rat)
    (hw : simplex D w) (hgap : LS D (fun d => w d * L d) = domMax L D) :
    ∀ d ∈ D, L d < domMax L D → w d = 0 := by
  intro d hd hlt
  have hnonneg : ∀ e ∈ D, 0 ≤ w e * (domMax L D - L e) := fun e he =>
    Rat.mul_nonneg (hw.1 e he) (by
      have hle := le_domMax L D e he
      grind)
  have hsum : LS D (fun e => w e * (domMax L D - L e)) = 0 := by
    have h1 : LS D (fun e => w e * (domMax L D - L e)) =
        domMax L D * LS D w - LS D (fun e => w e * L e) := by
      rw [LS_congr D (fun e _ => show w e * (domMax L D - L e) = domMax L D * w e - w e * L e by grind),
        LS_sub, LS_const_mul]
    rw [h1, hw.2, Rat.mul_one, hgap, Rat.sub_self]
  have hkey : ¬ 0 < w d := by
    intro hwd
    have hpos : 0 < LS D (fun e => w e * (domMax L D - L e)) :=
      LS_pos_of_nonneg _ D hnonneg ⟨d, hd, Rat.mul_pos hwd (by grind)⟩
    rw [hsum] at hpos
    exact Rat.lt_irrefl hpos
  exact Rat.le_antisymm (Rat.not_lt.mp hkey) (hw.1 d hd)

/-! ### Joint calibration: a weighted multi-domain MCKP is a single-domain MCKP -/

/-- **Fisher reduction.** Weighting the domains with `w` turns the multi-domain MCKP into the
single-domain MCKP of Section 3 with Fisher costs `c̄_e = ∑_d w_d c_{d,e}`:
`∑_d w_d ∑_e c_{d,e} 2^{-r_e} = ∑_e (∑_d w_d c_{d,e}) 2^{-r_e}`. -/
theorem mckp_joint_fisher_reduction {δ ι : Type} (c : δ → ι → Rat) (r : ι → Nat) (I : List ι)
    (D : List δ) (w : δ → Rat) :
    LS D (fun d => w d * mckpDist (c d) r I) =
      mckpDist (fun e => LS D (fun d => w d * c d e)) r I := by
  simp only [mckpDist]
  rw [LS_pushmul w D I (fun e d => c d e * ((pow2 (r e) : Rat))⁻¹)]
  refine LS_congr I (fun e _ => ?_)
  rw [LS_congr D (fun d _ => show w d * (c d e * ((pow2 (r e) : Rat))⁻¹) =
    (w d * c d e) * ((pow2 (r e) : Rat))⁻¹ by grind), LS_mul_const]

/-- **Minimax `λ`-band certificate.** With non-negative per-domain Fisher costs, the Section 3
`λ`-band for the `w`-averaged Fisher costs on every layer, a budget no larger than `r*`'s, and a
gap-free pair `(r*, w)` together certify that `r*` minimises the worst-case distortion over *all*
allocations with at most that budget. -/
theorem minimax_lambda_band_certificate {δ ι : Type} (c : δ → ι → Rat) (lam : Rat) (hlam : 0 ≤ lam)
    (D : List δ) (w : δ → Rat) (hw : simplex D w) (I : List ι) (rstar r : ι → Nat)
    (hc : ∀ d ∈ D, ∀ e ∈ I, 0 ≤ c d e)
    (hlo : ∀ e ∈ I, (LS D (fun d => w d * c d e)) * ((pow2 (rstar e + 1) : Rat))⁻¹ ≤ lam)
    (hhi : ∀ e ∈ I, lam ≤ (LS D (fun d => w d * c d e)) * ((pow2 (rstar e) : Rat))⁻¹)
    (hbud : mckpBudget (fun _ => (1 : Rat)) r I ≤ mckpBudget (fun _ => (1 : Rat)) rstar I)
    (hgap : domMax (fun d => mckpDist (c d) rstar I) D =
      LS D (fun d => w d * mckpDist (c d) rstar I)) :
    domMax (fun d => mckpDist (c d) rstar I) D ≤ domMax (fun d => mckpDist (c d) r I) D := by
  have hmin : ∀ s : ι → Nat,
      mckpBudget (fun _ => (1 : Rat)) s I ≤ mckpBudget (fun _ => (1 : Rat)) rstar I →
      LS D (fun d => w d * mckpDist (c d) rstar I) ≤ LS D (fun d => w d * mckpDist (c d) s I) := by
    intro s hs
    rw [mckp_joint_fisher_reduction c rstar I D w, mckp_joint_fisher_reduction c s I D w]
    exact mckp_lambda_band_global_min (fun e => LS D (fun d => w d * c d e)) lam hlam I rstar s
      (fun e he => LS_nonneg _ D (fun d hd => Rat.mul_nonneg (hw.1 d hd) (hc d hd e he)))
      (fun e he => hlo e he) (fun e he => hhi e he) hs
  exact minimax_dual_certificate (fun d (s : ι → Nat) => mckpDist (c d) s I) D w hw
    (fun s => mckpBudget (fun _ => (1 : Rat)) s I ≤ mckpBudget (fun _ => (1 : Rat)) rstar I) rstar
    hmin hgap r hbud

/-! ### Refutation: the uniform average `(1/2, 1/2)` is not a safe proxy for the worst domain -/

/-- Per-domain, per-layer Fisher costs `c_{d,e}` of the instance. Domain `false` (Domain 1) is
dominated by layer `0` (`64 : 1`); domain `true` (Domain 2) is far milder (`28 : 10`). -/
def mdC : Bool → Bool → Rat
  | false, false => 64
  | false, true  => 1
  | true,  false => 28
  | true,  true  => 10

/-- Per-domain distortion of an allocation: `L_d(r) = ∑_e c_{d,e} · 2^{-r_e}`. -/
def mdL (d : Bool) (r : Bool → Nat) : Rat := mckpDist (mdC d) r [false, true]

/-- Uniform baseline `r_u = (6, 6)`: equal rate on both layers, Fisher ignored. -/
def mdRUnif (_ : Bool) : Nat := 6

/-- Minimax allocation `r_mm = (7, 5)`. -/
def mdRMM : Bool → Nat
  | false => 7
  | true  => 5

/-- Uniform-average allocation `r_avg = (8, 4)`. -/
def mdRAvg : Bool → Nat
  | false => 8
  | true  => 4

/-- Minimax certificate weight `w* = (0, 1)`: all mass on Domain 2. -/
def mdWMM (d : Bool) : Rat := if d then 1 else 0

/-- Uniform-average Fisher costs `c̄_e = ½ c_{1,e} + ½ c_{2,e}`. -/
def mdCbar (e : Bool) : Rat := LS [false, true] (fun d => (1 : Rat) / 2 * mdC d e)

theorem md_cbar_val : ∀ e : Bool, mdCbar e = if e then (11 : Rat) / 2 else 46 := by
  intro e
  cases e <;> simp [mdCbar, mdC] <;> grind

theorem md_c2_val : ∀ e : Bool, mdC true e = if e then (10 : Rat) else 28 := by
  intro e
  cases e <;> simp [mdC]

/-- The six per-domain distortion values of the instance. -/
theorem md_values :
    mdL false mdRUnif = (65 : Rat) / 64 ∧ mdL true mdRUnif = (19 : Rat) / 32 ∧
    mdL false mdRMM = (17 : Rat) / 32 ∧ mdL true mdRMM = (17 : Rat) / 32 ∧
    mdL false mdRAvg = (5 : Rat) / 16 ∧ mdL true mdRAvg = (47 : Rat) / 64 := by
  simp only [mdL, mckpDist, mdC, mdRUnif, mdRMM, mdRAvg, LS_cons, LS_nil, pow2]
  grind

theorem md_minimax_value : domMax (fun d => mdL d mdRMM) [false, true] = (17 : Rat) / 32 := by
  obtain ⟨_, _, h3, h4, _, _⟩ := md_values
  simp only [domMax]
  rw [h3, h4]
  grind

/-- The uniform-average objective is the single-domain MCKP with Fisher costs `c̄ = (46, 11/2)`. -/
theorem md_uniform_average_eq (r : Bool → Nat) :
    LS [false, true] (fun d => (1 : Rat) / 2 * mdL d r) = mckpDist mdCbar r [false, true] :=
  mckp_joint_fisher_reduction mdC r [false, true] [false, true] (fun _ => (1 : Rat) / 2)

/-- `λ = 23/128` certifies `r_avg = (8, 4)` as a global minimiser of the uniform-average objective
over *all* `r : Bool → Nat` with footprint `≤ 12`. -/
theorem md_uniform_average_optimum (r : Bool → Nat)
    (hbud : mckpBudget (fun _ => (1 : Rat)) r [false, true] ≤
      mckpBudget (fun _ => (1 : Rat)) mdRAvg [false, true]) :
    LS [false, true] (fun d => (1 : Rat) / 2 * mdL d mdRAvg) ≤
      LS [false, true] (fun d => (1 : Rat) / 2 * mdL d r) := by
  rw [md_uniform_average_eq, md_uniform_average_eq]
  refine mckp_lambda_band_global_min mdCbar ((23 : Rat) / 128) (by grind) [false, true] mdRAvg r
    (fun e _ => by rw [md_cbar_val e]; cases e <;> grind) ?_ ?_ hbud
  · intro e _
    rw [md_cbar_val e]
    cases e <;> simp [mdRAvg, pow2] <;> grind
  · intro e _
    rw [md_cbar_val e]
    cases e <;> simp [mdRAvg, pow2] <;> grind

theorem md_simplex_wmm : simplex [false, true] mdWMM := by
  refine ⟨fun d _ => ?_, ?_⟩
  · cases d <;> simp [mdWMM] <;> grind
  · simp [mdWMM] <;> grind

/-- Under `w* = (0, 1)` the weighted objective is Domain 2's distortion alone. -/
theorem md_minimax_weighted_eq (r : Bool → Nat) :
    LS [false, true] (fun d => mdWMM d * mdL d r) = mdL true r := by
  simp [mdWMM] <;> grind

/-- `λ = 7/32` certifies `r_mm = (7, 5)` as a global minimiser of Domain 2's distortion alone over
*all* `r : Bool → Nat` with footprint `≤ 12`. -/
theorem md_minimax_cert (r : Bool → Nat)
    (hbud : mckpBudget (fun _ => (1 : Rat)) r [false, true] ≤
      mckpBudget (fun _ => (1 : Rat)) mdRMM [false, true]) :
    LS [false, true] (fun d => mdWMM d * mdL d mdRMM) ≤ LS [false, true] (fun d => mdWMM d * mdL d r) := by
  rw [md_minimax_weighted_eq, md_minimax_weighted_eq]
  simp only [mdL, mckpDist, md_c2_val]
  refine mckp_lambda_band_global_min (fun e => if e then (10 : Rat) else 28) ((7 : Rat) / 32)
    (by grind) [false, true] mdRMM r (fun e _ => by cases e <;> grind) ?_ ?_ hbud
  · intro e _
    cases e <;> simp [mdRMM, pow2] <;> grind
  · intro e _
    cases e <;> simp [mdRMM, pow2] <;> grind

/-- Gap-free: at `r_mm` both domains have the same distortion `17/32`, so the worst-case value
equals the `w*`-weighted objective. -/
theorem md_minimax_gapfree :
    domMax (fun d => mdL d mdRMM) [false, true] = LS [false, true] (fun d => mdWMM d * mdL d mdRMM) := by
  obtain ⟨_, _, _, h4, _, _⟩ := md_values
  rw [md_minimax_weighted_eq]
  exact md_minimax_value.trans h4.symm

/-- **The minimax allocation is globally minimax-optimal** over all `r : Bool → Nat` with footprint
`≤ 12`, with worst-case distortion `17/32`. -/
theorem md_minimax_optimal (r : Bool → Nat)
    (hbud : mckpBudget (fun _ => (1 : Rat)) r [false, true] ≤
      mckpBudget (fun _ => (1 : Rat)) mdRMM [false, true]) :
    (17 : Rat) / 32 ≤ domMax (fun d => mdL d r) [false, true] := by
  rw [← md_minimax_value]
  exact minimax_dual_certificate (fun d (s : Bool → Nat) => mdL d s) [false, true] mdWMM md_simplex_wmm
    (fun s => mckpBudget (fun _ => (1 : Rat)) s [false, true] ≤
      mckpBudget (fun _ => (1 : Rat)) mdRMM [false, true]) mdRMM
    (fun s hs => md_minimax_cert s hs) md_minimax_gapfree r hbud

theorem md_allocs_distinct : mdRUnif ≠ mdRMM ∧ mdRUnif ≠ mdRAvg ∧ mdRMM ≠ mdRAvg := by
  refine ⟨?_, ?_, ?_⟩ <;> intro h <;> have h' := congrFun h false <;>
    simp [mdRUnif, mdRMM, mdRAvg] at h'

/-- **Uniform-Average Failure Counterexample.** Two layers, two domains, iso-footprint budget `12`
(`r_0 + r_1 ≤ 12`). The uniform baseline is `r_u = (6, 6)` with distortions `L₁ = 65/64` and
`L₂ = 19/32`.
* The **minimax** allocation `r_mm = (7, 5)` strictly beats the baseline on **both** domains:
  `L₁ = L₂ = 17/32`.
* The **uniform-average** allocation `r_avg = (8, 4)` — a global minimiser of `½(L₁ + L₂)` by
  `md_uniform_average_optimum` — **loses on Domain 2**: `L₂ = 47/64 > 19/32`.
* `r_avg` is not minimax-optimal: its worst case `47/64` exceeds the minimax value `17/32`.
All three allocations use the same footprint `12` and are pairwise distinct. -/
theorem md_uniform_average_failure :
    (mdL false mdRUnif = (65 : Rat) / 64 ∧ mdL true mdRUnif = (19 : Rat) / 32) ∧
    (mdL false mdRMM = (17 : Rat) / 32 ∧ mdL true mdRMM = (17 : Rat) / 32) ∧
    mdL false mdRMM < mdL false mdRUnif ∧ mdL true mdRMM < mdL true mdRUnif ∧
    (mdL false mdRAvg = (5 : Rat) / 16 ∧ mdL true mdRAvg = (47 : Rat) / 64) ∧
    mdL true mdRUnif < mdL true mdRAvg ∧
    (domMax (fun d => mdL d mdRAvg) [false, true] = (47 : Rat) / 64) ∧
    domMax (fun d => mdL d mdRMM) [false, true] < domMax (fun d => mdL d mdRAvg) [false, true] ∧
    (LS [false, true] (fun d => (1 : Rat) / 2 * mdL d mdRAvg) = (67 : Rat) / 128 ∧
      LS [false, true] (fun d => (1 : Rat) / 2 * mdL d mdRMM) = (17 : Rat) / 32 ∧
      LS [false, true] (fun d => (1 : Rat) / 2 * mdL d mdRUnif) = (103 : Rat) / 128) ∧
    (mckpBudget (fun _ => (1 : Rat)) mdRUnif [false, true] = 12 ∧
      mckpBudget (fun _ => (1 : Rat)) mdRMM [false, true] = 12 ∧
      mckpBudget (fun _ => (1 : Rat)) mdRAvg [false, true] = 12) ∧
    mdRUnif ≠ mdRMM ∧ mdRUnif ≠ mdRAvg ∧ mdRMM ≠ mdRAvg := by
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := md_values
  have ha : LS [false, true] (fun d => (1 : Rat) / 2 * mdL d mdRAvg) = (67 : Rat) / 128 ∧
      LS [false, true] (fun d => (1 : Rat) / 2 * mdL d mdRMM) = (17 : Rat) / 32 ∧
      LS [false, true] (fun d => (1 : Rat) / 2 * mdL d mdRUnif) = (103 : Rat) / 128 := by
    simp only [mdL, mckpDist, mdC, mdRUnif, mdRMM, mdRAvg, LS_cons, LS_nil, pow2]
    grind
  have hb : mckpBudget (fun _ => (1 : Rat)) mdRUnif [false, true] = 12 ∧
      mckpBudget (fun _ => (1 : Rat)) mdRMM [false, true] = 12 ∧
      mckpBudget (fun _ => (1 : Rat)) mdRAvg [false, true] = 12 := by
    simp only [mdRUnif, mdRMM, mdRAvg, mckpBudget, LS_cons, LS_nil]
    grind
  have hd : domMax (fun d => mdL d mdRAvg) [false, true] = (47 : Rat) / 64 := by
    simp only [domMax]
    rw [h5, h6]
    grind
  obtain ⟨d1, d2, d3⟩ := md_allocs_distinct
  rw [hd, md_minimax_value]
  exact ⟨⟨h1, h2⟩, ⟨h3, h4⟩, by grind, by grind, ⟨h5, h6⟩, by grind, rfl, by grind, ha, hb, d1, d2, d3⟩

/-! ### Exact bit-reallocation dominance at identical `eff_bpw` -/

/-- Effective bits per weight: `(weight bits + metadata bits) / weights`. -/
def effBpw (N tot m : Rat) : Rat := (tot + m) / N

/-- **Exact Bit-Reallocation Dominance Lemma.** The metadata budget changes from `m` to `m − Δ`
(a drop when `Δ > 0`, e.g. a 1-bit `suh` sign replacing an FP16 `suh`). The freed budget is routed
to layer `i₀` alone: every other listed layer keeps its rate (`hsame`) and the total weight-bit cost
rises by exactly `Δ` (`hbudget`), so `eff_bpw` is *identical*. If layer `i₀` has a strictly positive
marginal gain `g = L_{i₀}(b_{i₀}) − L_{i₀}(b'_{i₀}) > 0`, the total distortion strictly decreases.
Rates are of an arbitrary type `β`, the cost `cost i b` is arbitrary, and no sign or size condition
on `Δ` is needed. -/
theorem bit_realloc_dominance {ι β : Type} (N : Rat) (cost : ι → β → Rat) (b b' : ι → β)
    (L : ι → β → Rat) (I : List ι) (m Δ : Rat) (i₀ : ι) (hi : i₀ ∈ I)
    (hsame : ∀ i ∈ I, i ≠ i₀ → b' i = b i)
    (hbudget : LS I (fun i => cost i (b' i)) = LS I (fun i => cost i (b i)) + Δ)
    (hg : 0 < L i₀ (b i₀) - L i₀ (b' i₀)) :
    effBpw N (LS I (fun i => cost i (b' i))) (m - Δ) = effBpw N (LS I (fun i => cost i (b i))) m ∧
    LS I (fun i => L i (b' i)) < LS I (fun i => L i (b i)) := by
  refine ⟨?_, ?_⟩
  · rw [hbudget]
    simp only [effBpw]
    grind
  · have hpos : 0 < LS I (fun i => L i (b i) - L i (b' i)) :=
      LS_pos_of_nonneg _ I (fun i hi' => by
        by_cases h : i = i₀
        · rw [h]
          exact Rat.le_of_lt hg
        · rw [hsame i hi' h]
          grind)
        ⟨i₀, hi, hg⟩
    rw [LS_sub _ _ I] at hpos
    grind

/-- Rate vector after routing a budget `Δ` to layer `i₀`: each occurrence of `i₀` in `I` receives
`Δ / (#{i₀} · n_{i₀})` extra rate, so the total cost `∑_i n_i b_i` rises by exactly `Δ`
(`reallocTo_budget`). -/
def reallocTo {ι : Type} [DecidableEq ι] (n b : ι → Rat) (I : List ι) (i₀ : ι) (Δ : Rat) : ι → Rat :=
  fun i => if i = i₀ then b i + Δ / ((I.count i₀ : Rat) * n i₀) else b i

theorem reallocTo_ne {ι : Type} [DecidableEq ι] (n b : ι → Rat) (I : List ι) (i₀ : ι) (Δ : Rat)
    {i : ι} (h : i ≠ i₀) : reallocTo n b I i₀ Δ i = b i := by
  simp only [reallocTo, ite_eq_right h]

theorem reallocTo_budget {ι : Type} [DecidableEq ι] (n b : ι → Rat) (I : List ι) (i₀ : ι) (Δ : Rat)
    (hi : i₀ ∈ I) (hn : n i₀ ≠ 0) :
    LS I (fun i => n i * reallocTo n b I i₀ Δ i) = LS I (fun i => n i * b i) + Δ := by
  have hcp : (0 : Rat) < (I.count i₀ : Rat) := by
    have h := (List.count_pos_iff).mpr hi
    exact_mod_cast h
  have hcn : (I.count i₀ : Rat) * n i₀ ≠ 0 := by
    intro h
    rcases Rat.mul_eq_zero.mp h with h1 | h1
    · exact Rat.ne_of_gt hcp h1
    · exact hn h1
  have hstep1 : LS I (fun i => n i * reallocTo n b I i₀ Δ i) =
      LS I (fun i => if i = i₀ then n i * b i + n i₀ * (Δ / ((I.count i₀ : Rat) * n i₀)) else n i * b i) := by
    refine LS_congr I (fun i _ => ?_)
    by_cases h : i = i₀
    · rw [h]
      simp only [reallocTo] <;> grind
    · rw [reallocTo_ne n b I i₀ Δ h, ite_eq_right h]
  rw [hstep1, LS_update_add, LS_if_const, Rat.div_def]
  have hinv := Rat.mul_inv_cancel ((I.count i₀ : Rat) * n i₀) hcn
  congr 1
  grind

/-- The routed rate at layer `i₀` strictly increases when `Δ > 0`. -/
theorem reallocTo_lt {ι : Type} [DecidableEq ι] (n b : ι → Rat) (I : List ι) (i₀ : ι) (Δ : Rat)
    (hΔ : 0 < Δ) (hn : 0 < n i₀) (hi : i₀ ∈ I) :
    b i₀ < reallocTo n b I i₀ Δ i₀ := by
  have hcp : (0 : Rat) < (I.count i₀ : Rat) := by
    have h := (List.count_pos_iff).mpr hi
    exact_mod_cast h
  simp only [reallocTo]
  have hpos : 0 < Δ * ((I.count i₀ : Rat) * n i₀)⁻¹ :=
    Rat.mul_pos hΔ (Rat.inv_pos.mpr (Rat.mul_pos hcp hn))
  rw [Rat.div_def]
  grind

/-- **Any layer with a strictly positive marginal gain will do.** If every layer's distortion is
strictly decreasing in its rate, the marginal gain is strictly positive at every layer with
`n_i > 0`: routing the freed budget `Δ > 0` to any such layer strictly lowers the total distortion
at identical `eff_bpw`. -/
theorem bit_realloc_dominance_any_layer {ι : Type} [DecidableEq ι] (N : Rat) (n b : ι → Rat)
    (L : ι → Rat → Rat) (I : List ι) (m Δ : Rat) (hΔ : 0 < Δ) (i₀ : ι) (hi : i₀ ∈ I)
    (hn : 0 < n i₀) (hdec : ∀ i, ∀ t s : Rat, t < s → L i s < L i t) :
    ∃ b' : ι → Rat,
      effBpw N (LS I (fun i => n i * b' i)) (m - Δ) = effBpw N (LS I (fun i => n i * b i)) m ∧
      LS I (fun i => L i (b' i)) < LS I (fun i => L i (b i)) := by
  have h := bit_realloc_dominance N (fun i (t : Rat) => n i * t) b (reallocTo n b I i₀ Δ) L I m Δ i₀ hi
    (fun i _ h => reallocTo_ne n b I i₀ Δ h) (reallocTo_budget n b I i₀ Δ hi (Rat.ne_of_gt hn))
    (by
      have hlt := reallocTo_lt n b I i₀ Δ hΔ hn hi
      have hdec' := hdec i₀ (b i₀) (reallocTo n b I i₀ Δ i₀) hlt
      grind)
  exact ⟨_, h.1, h.2⟩

/-- **One MCKP rate step is worth exactly `c · 2^{-(r+1)}`**: the marginal gain of raising the rate
of a layer with Fisher weight `c` from `r` to `r + 1`. -/
theorem mckp_step_gain (c : Rat) (r : Nat) :
    c * ((pow2 r : Rat))⁻¹ - c * ((pow2 (r + 1) : Rat))⁻¹ = c * ((pow2 (r + 1) : Rat))⁻¹ := by
  have h := pow2_rat_inv_succ r
  grind

/-- **Bit-reallocation dominance in the MCKP model.** Raising the rate of layer `i₀` (all other
listed layers unchanged) while the metadata budget gives back exactly the bits it costs keeps
`eff_bpw` identical and strictly lowers the total MCKP distortion whenever `c_{i₀} > 0`: the
marginal gain `c_{i₀}(2^{-r_{i₀}} − 2^{-r'_{i₀}})` is strictly positive. -/
theorem mckp_bit_realloc_dominance {ι : Type} (N : Rat) (c : ι → Rat) (r r' : ι → Nat) (n : ι → Rat)
    (I : List ι) (m Δ : Rat) (i₀ : ι) (hi : i₀ ∈ I) (hc : 0 < c i₀) (hstep : r i₀ < r' i₀)
    (hsame : ∀ i ∈ I, i ≠ i₀ → r' i = r i)
    (hbudget : LS I (fun i => n i * (r' i : Rat)) = LS I (fun i => n i * (r i : Rat)) + Δ) :
    effBpw N (LS I (fun i => n i * (r' i : Rat))) (m - Δ) = effBpw N (LS I (fun i => n i * (r i : Rat))) m ∧
    mckpDist c r' I < mckpDist c r I := by
  have h := bit_realloc_dominance N (fun i (k : Nat) => n i * (k : Rat)) r r'
    (fun i (k : Nat) => c i * ((pow2 k : Rat))⁻¹) I m Δ i₀ hi hsame hbudget (by
      have hlt : ((pow2 (r' i₀) : Rat))⁻¹ < ((pow2 (r i₀) : Rat))⁻¹ := pow2_rat_inv_lt_antitone hstep
      have hlt' := Rat.mul_lt_mul_of_pos_left hlt hc
      grind)
  refine ⟨h.1, ?_⟩
  simp only [mckpDist]
  exact h.2

end Minimax

end XeFITQ

/-! ## Axiom Audit (must report standard Lean axioms only: `propext`, `Quot.sound`, `Classical.choice`, or none) -/

-- Section 1: FITQ 2.0 ladder, signed s8 lowering, factored centre, fixed_v1, Vernier
#print axioms XeFITQ.fitqOper_le_128
#print axioms XeFITQ.fitq_fixed_v1_no_overflow
#print axioms XeFITQ.fitq_fixed_v1_accumulators_safe
#print axioms XeFITQ.fixed_v1_max_K
#print axioms XeFITQ.fixed_v1_int32_safe_mono
#print axioms XeFITQ.fixed_v1_class_operands
#print axioms XeFITQ.fitqOper_le_57_of_unbiased
#print axioms XeFITQ.fixed_v1_class_max_K
#print axioms XeFITQ.fixed_v1_class_max_K_sharp
#print axioms XeFITQ.dotI_split_zero_ulp
#print axioms XeFITQ.vernier_fine_selection_exact
#print axioms XeFITQ.fitq_vernier_steps
#print axioms XeFITQ.asymmetric_centre_penalty
#print axioms XeFITQ.asymmetric_centre_strict_penalty

-- Section 2: Coupled two-sided s_row refit, Schur PSD, proximal monotonicity, Tikhonov refutation
#print axioms XeFITQ.coupled_objective_quadratic
#print axioms XeFITQ.coupled_refit_difference
#print axioms XeFITQ.coupledM_psd
#print axioms XeFITQ.coupled_exact_global_min
#print axioms XeFITQ.coupled_exact_strictly_beats_one
#print axioms XeFITQ.coupled_proximal_monotone
#print axioms XeFITQ.dprod_self_pos
#print axioms XeFITQ.coupled_proximal_strict_monotone
#print axioms XeFITQ.coupled_proximal_weak_is_tight
#print axioms XeFITQ.tikhonov_instance_grams
#print axioms XeFITQ.tikhonov_counterexample
#print axioms XeFITQ.tikhonov_increases_objective

-- Section 3: MCKP Lagrangian optimality, λ-band, dual-win refutation, iso-bandwidth cancellation
#print axioms XeFITQ.mckp_lagrangian_certificate
#print axioms XeFITQ.mckp_lagrangian_certificate_iso
#print axioms XeFITQ.mckp_dominates_uniform
#print axioms XeFITQ.mckp_lambda_band_unit_step
#print axioms XeFITQ.mckp_lambda_band_global_min
#print axioms XeFITQ.mckp_counterexample_lambda_cert
#print axioms XeFITQ.mckp_dual_win_counterexample
#print axioms XeFITQ.mckp_isobw_router_cancels
#print axioms XeFITQ.mckp_isobw_uniform_fisher_opt

-- Section 4: WI-FS-LRC scale break-even, exact s_row scale invariance, rot_out=1 alignment
#print axioms XeFITQ.lrc_cost_scales_symm
#print axioms XeFITQ.lrc_breakeven_iff
#print axioms XeFITQ.lrc_fisher_concentration_threshold
#print axioms XeFITQ.lrc_cost_shapes_exact
#print axioms XeFITQ.lrc_moe_512_exact_breakeven
#print axioms XeFITQ.srow_opt_global_min
#print axioms XeFITQ.srow_opt_scale_equivariant
#print axioms XeFITQ.srow_rel_err_scale_invariant
#print axioms XeFITQ.rot_out1_alignment_identity
#print axioms XeFITQ.rot_out1_alignment_half
#print axioms XeFITQ.rot_out1_residual_zero_of_const_F
#print axioms XeFITQ.block_within_alignment_exact
#print axioms XeFITQ.block_rotation_removes_within
#print axioms XeFITQ.outlier_row_block_suppression

-- Section 5: Adversarial checks, sensitivity pre-scaling no-op, sparse outlier law, H16 Parseval
#print axioms XeFITQ.kfc_prescale_row_err_invariant
#print axioms XeFITQ.kfc_prescale_noop_under_rot_out1
#print axioms XeFITQ.kfc_prescale_equivariant_quant
#print axioms XeFITQ.kfc_prescale_counterexample
#print axioms XeFITQ.outlier_fp16_vals_cost
#print axioms XeFITQ.outlier_sidecar_breakeven_iff
#print axioms XeFITQ.outlier_idx_overhead_strictly_tightens
#print axioms XeFITQ.outlier_lrc_unified_breakeven
#print axioms XeFITQ.h16_stage_parseval
#print axioms XeFITQ.h16_parseval
#print axioms XeFITQ.h16_stage_involution
#print axioms XeFITQ.h16_stage_comm

-- Section 6: Multi-domain minimax MCKP & joint calibration (setup)
#print axioms XeFITQ.le_domMax
#print axioms XeFITQ.domMax_mem
#print axioms XeFITQ.domMax_le_iff
#print axioms XeFITQ.LS_pos_of_nonneg
#print axioms XeFITQ.LS_if_const
#print axioms XeFITQ.LS_update_add
#print axioms XeFITQ.rat_inv_lt_inv_of_lt
#print axioms XeFITQ.pow2_rat_mono
#print axioms XeFITQ.pow2_rat_inv_lt_antitone
-- Section 6: Minimax Multi-Domain Epigraph Dual Theorem & weak duality
#print axioms XeFITQ.simplex_weighted_le_domMax
#print axioms XeFITQ.minimax_sup_attained
#print axioms XeFITQ.minimax_epigraph_dual
#print axioms XeFITQ.minimax_weak_duality
#print axioms XeFITQ.minimax_dual_certificate
#print axioms XeFITQ.minimax_saddle_support
-- Section 6: Joint calibration (Fisher reduction, minimax λ-band certificate)
#print axioms XeFITQ.mckp_joint_fisher_reduction
#print axioms XeFITQ.minimax_lambda_band_certificate
-- Section 6: Uniform-Average Failure Counterexample
#print axioms XeFITQ.md_cbar_val
#print axioms XeFITQ.md_c2_val
#print axioms XeFITQ.md_values
#print axioms XeFITQ.md_minimax_value
#print axioms XeFITQ.md_uniform_average_eq
#print axioms XeFITQ.md_uniform_average_optimum
#print axioms XeFITQ.md_simplex_wmm
#print axioms XeFITQ.md_minimax_weighted_eq
#print axioms XeFITQ.md_minimax_cert
#print axioms XeFITQ.md_minimax_gapfree
#print axioms XeFITQ.md_minimax_optimal
#print axioms XeFITQ.md_allocs_distinct
#print axioms XeFITQ.md_uniform_average_failure
-- Section 6: Exact Bit-Reallocation Dominance Lemma
#print axioms XeFITQ.bit_realloc_dominance
#print axioms XeFITQ.reallocTo_ne
#print axioms XeFITQ.reallocTo_budget
#print axioms XeFITQ.reallocTo_lt
#print axioms XeFITQ.bit_realloc_dominance_any_layer
#print axioms XeFITQ.mckp_step_gain
#print axioms XeFITQ.mckp_bit_realloc_dominance
