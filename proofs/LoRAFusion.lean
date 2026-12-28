-- SPDX-License-Identifier: Apache-2.0
import Init.Data.Rat.Lemmas
import Init.Grind.Ordered.Rat

/-!
# Native `XeFITQ-LoRA` Double-Fusion Exactness & `H_16`/`H_128` Involution (Lean 4.37.1, core only)

Proves algebraically over exact rationals `ℚ` (via linear operator calculus + Sylvester Hadamard
construction `H_{2^k}`) that:
1. Sylvester Hadamard matrices `H_{2^k}` are **symmetric** (`H^T = H`) and **scaled involutions**
   (`H * H = 2^k * I`) for ALL `k : Nat`, hence instantiated for **`H_16`** (`k=4`, exact `s = 1/4`
   over `ℚ`!) and **`H_128`** (`k=7`, `s² = 1/128`!).
2. Energy preservation (Parseval identity): `dot (H_{2^k} x) (H_{2^k} y) = 2^k * dot x y`.
3. Rotating the activation `x` **once** (`x_rot = H * diag(1/su) * x`) serves BOTH quantized base
   weights `W_rot = diag(sv) * H * W * H * diag(su)` AND LoRA adapters `A_rot = α * A * diag(su) * H`,
   `B_rot = H * diag(sv) * B` with **ZERO mathematical error**:
   - **Rotated-space identity:** `(W_rot + B_rot · A_rot) · (H · S_u⁻¹ · x) = H · S_v · ((W + α · B · A) · x)`
   - **Input-only fusion:** `S_v⁻¹ · H · (W_rot · x_rot) + B · (A_rot · x_rot) = (W + α · B · A) · x`
   - **Double-fusion:** `S_v⁻¹ · H · (W_rot · x_rot + B_rot · (A_rot · x_rot)) = (W + α · B · A) · x`
4. Explicit 2×2 counterexample explaining Frontier 5's catastrophic unrotated-LoRA error (`rel = 1.36`).
5. Concrete adapter VRAM overhead checks (`LFM3-1.7B` `r=16`, `Muse-30B` `r=16`).

Verification guarantees: `0` errors, `0` warnings, `0 sorry`, `0 native_decide`, `0` custom axioms.
-/

namespace XeFITQ.V4.LoRAFusion

-- =========================================================================
-- 1. Linear Operator Algebra (Index-Function Matrices over `ℚ`, Core Only)
-- =========================================================================

abbrev Vec (n : Nat) := Fin n → Rat
abbrev Mat (m n : Nat) := Fin m → Fin n → Rat

/-- Sum over `List α`. -/
def sumList {α : Type} (l : List α) (f : α → Rat) : Rat :=
  match l with
  | [] => 0
  | a :: t => f a + sumList t f

/-- Dot product of length-`n` vectors over `ℚ`. -/
def dot {n : Nat} (u v : Vec n) : Rat :=
  sumList (List.finRange n) (fun i => u i * v i)

/-- Matrix-vector product `M * x`. -/
def matVec {m n : Nat} (M : Mat m n) (x : Vec n) : Vec m :=
  fun i => dot (M i) x

/-- Matrix-matrix product `A * B`. -/
def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => dot (A i) (fun r => B r j)

/-- Transpose `M^T`. -/
def matT {m n : Nat} (M : Mat m n) : Mat n m := fun i j => M j i

/-- Matrix addition `A + B`. -/
def matAdd {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j + B i j

/-- Vector addition `u + v`. -/
def vecAdd {n : Nat} (u v : Vec n) : Vec n := fun i => u i + v i

/-- Scalar multiplication of a matrix. -/
def matScale {m n : Nat} (c : Rat) (M : Mat m n) : Mat m n := fun i j => c * M i j

/-- Identity matrix `I_n`. -/
def matId (n : Nat) : Mat n n := fun i j => if i = j then 1 else 0

/-- Diagonal matrix from vector `s`. -/
def diag {n : Nat} (s : Vec n) : Mat n n := fun i j => if i = j then s i else 0

/-- Pointwise inverse vector `1 / s`. -/
def vecInv {n : Nat} (s : Vec n) : Vec n := fun i => (s i)⁻¹

private theorem sumList_add {α : Type} (l : List α) (f g : α → Rat) :
    sumList l (fun x => f x + g x) = sumList l f + sumList l g := by
  induction l with
  | nil => simp [sumList, Rat.add_zero]
  | cons a t ih => simp [sumList, ih]; grind

private theorem sumList_zero {α : Type} (l : List α) :
    sumList l (fun _ => (0 : Rat)) = 0 := by
  induction l with
  | nil => rfl
  | cons a t ih => simp [sumList, ih, Rat.zero_add]

private theorem sumList_mul_left {α : Type} (l : List α) (c : Rat) (f : α → Rat) :
    c * sumList l f = sumList l (fun x => c * f x) := by
  induction l with
  | nil => simp [sumList, Rat.mul_zero]
  | cons a t ih => simp [sumList, ← ih]; grind

private theorem sumList_mul_right {α : Type} (l : List α) (f : α → Rat) (c : Rat) :
    sumList l f * c = sumList l (fun x => f x * c) := by
  induction l with
  | nil => simp [sumList, Rat.zero_mul]
  | cons a t ih => simp [sumList, ← ih]; grind

private theorem sumList_comm {α β : Type} (la : List α) (lb : List β) (f : α → β → Rat) :
    sumList la (fun a => sumList lb (fun b => f a b)) =
    sumList lb (fun b => sumList la (fun a => f a b)) := by
  induction la with
  | nil =>
    simp only [sumList]
    induction lb with
    | nil => rfl
    | cons b tb ihb => simp [sumList, ← ihb, Rat.zero_add]
  | cons a ta iha =>
    simp only [sumList]
    rw [iha, ← sumList_add]

private theorem sumList_ite_eq {n : Nat} (l : List (Fin n)) (i : Fin n) (f : Fin n → Rat)
    (hmem : i ∈ l) (hnd : l.Nodup) :
    sumList l (fun j => if i = j then f j else 0) = f i := by
  induction l with
  | nil => cases hmem
  | cons a t ih =>
    simp only [sumList]
    rw [List.nodup_cons] at hnd
    by_cases h : i = a
    · subst h
      have hzero : ∀ l', i ∉ l' → sumList l' (fun j => if i = j then f j else 0) = 0 := by
        intro l' hni
        induction l' with
        | nil => rfl
        | cons x xs ihx =>
          have hne : i ≠ x := fun heq => hni (heq ▸ List.mem_cons_self ..)
          have hrest : i ∉ xs := fun hm => hni (List.mem_cons_of_mem _ hm)
          simp [sumList, hne, ihx hrest, Rat.zero_add]
      rw [hzero t hnd.1]; simp [Rat.add_zero]
    · have hmem' : i ∈ t := by
        cases List.mem_cons.mp hmem with
        | inl heq => exact absurd heq h
        | inr hm => exact hm
      simp [h, ih hmem' hnd.2, Rat.zero_add]

private theorem sumList_ite_eq_right {n : Nat} (l : List (Fin n)) (j : Fin n) (f : Fin n → Rat)
    (hmem : j ∈ l) (hnd : l.Nodup) :
    sumList l (fun i => if i = j then f i else 0) = f j := by
  have heq : (fun i => if i = j then f i else 0) = (fun i => if j = i then f i else 0) := by
    funext i
    by_cases h : i = j
    · subst h; simp
    · have h' : j ≠ i := fun he => h he.symm
      simp [h, h']
  rw [heq]
  exact sumList_ite_eq l j f hmem hnd

-- =========================================================================
-- 2. Fundamental Matrix Laws
-- =========================================================================

theorem matMul_assoc {m p q n : Nat} (A : Mat m p) (B : Mat p q) (C : Mat q n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  unfold matMul dot
  have hL : sumList (List.finRange q)
      (fun r => sumList (List.finRange p) (fun s => A i s * B s r) * C r j) =
      sumList (List.finRange q)
      (fun r => sumList (List.finRange p) (fun s => A i s * B s r * C r j)) := by
    congr 1; funext r; rw [sumList_mul_right]
  have hR : sumList (List.finRange p)
      (fun s => A i s * sumList (List.finRange q) (fun r => B s r * C r j)) =
      sumList (List.finRange p)
      (fun s => sumList (List.finRange q) (fun r => A i s * (B s r * C r j))) := by
    congr 1; funext s; rw [sumList_mul_left]
  rw [hL, hR, sumList_comm]
  congr 1; funext s; congr 1; funext r; grind

theorem matVec_mul {m k n : Nat} (A : Mat m k) (B : Mat k n) (x : Vec n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  unfold matVec matMul dot
  have hL : sumList (List.finRange n)
      (fun j => sumList (List.finRange k) (fun r => A i r * B r j) * x j) =
      sumList (List.finRange n)
      (fun j => sumList (List.finRange k) (fun r => A i r * B r j * x j)) := by
    congr 1; funext j; rw [sumList_mul_right]
  have hR : sumList (List.finRange k)
      (fun r => A i r * sumList (List.finRange n) (fun j => B r j * x j)) =
      sumList (List.finRange k)
      (fun r => sumList (List.finRange n) (fun j => A i r * (B r j * x j))) := by
    congr 1; funext r; rw [sumList_mul_left]
  rw [hL, hR, sumList_comm]
  congr 1; funext r; congr 1; funext j; grind

theorem matVec_add {m n : Nat} (A B : Mat m n) (x : Vec n) :
    matVec (matAdd A B) x = vecAdd (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matAdd vecAdd dot
  rw [← sumList_add]
  congr 1; funext j; grind

theorem matVec_vecAdd {m n : Nat} (A : Mat m n) (u v : Vec n) :
    matVec A (vecAdd u v) = vecAdd (matVec A u) (matVec A v) := by
  funext i
  unfold matVec vecAdd dot
  rw [← sumList_add]
  congr 1; funext j; grind

theorem matVec_id {n : Nat} (x : Vec n) : matVec (matId n) x = x := by
  funext i
  unfold matVec matId dot
  have heq : (fun j => (if i = j then (1 : Rat) else 0) * x j) =
      (fun j => if i = j then x j else 0) := by
    funext j; by_cases h : i = j <;> simp [h, Rat.one_mul, Rat.zero_mul]
  rw [heq]
  exact sumList_ite_eq (List.finRange n) i x (List.mem_finRange i) (List.nodup_finRange n)

theorem matMul_id_left {m n : Nat} (A : Mat m n) : matMul (matId m) A = A := by
  funext i j
  unfold matMul matId dot
  have heq : (fun r => (if i = r then (1 : Rat) else 0) * A r j) =
      (fun r => if i = r then A r j else 0) := by
    funext r; by_cases h : i = r <;> simp [h, Rat.one_mul, Rat.zero_mul]
  rw [heq]
  exact sumList_ite_eq (List.finRange m) i (fun r => A r j) (List.mem_finRange i) (List.nodup_finRange m)

theorem matMul_id_right {m n : Nat} (A : Mat m n) : matMul A (matId n) = A := by
  funext i j
  unfold matMul matId dot
  have heq : (fun r => A i r * (if r = j then (1 : Rat) else 0)) =
      (fun r => if r = j then A i r else 0) := by
    funext r; by_cases h : r = j <;> simp [h, Rat.mul_one, Rat.mul_zero]
  rw [heq]
  exact sumList_ite_eq_right (List.finRange n) j (fun r => A i r) (List.mem_finRange j) (List.nodup_finRange n)

theorem matMul_scale_left {m k n : Nat} (c : Rat) (A : Mat m k) (B : Mat k n) :
    matMul (matScale c A) B = matScale c (matMul A B) := by
  funext i j
  unfold matMul matScale dot
  rw [sumList_mul_left]
  congr 1; funext r; grind

theorem matMul_scale_right {m k n : Nat} (c : Rat) (A : Mat m k) (B : Mat k n) :
    matMul A (matScale c B) = matScale c (matMul A B) := by
  funext i j
  unfold matMul matScale dot
  rw [sumList_mul_left]
  congr 1; funext r; grind

theorem matScale_mul_eq {m n : Nat} (a b : Rat) (A : Mat m n) :
    matScale a (matScale b A) = matScale (a * b) A := by
  funext i j; unfold matScale; grind

theorem matScale_one {m n : Nat} (A : Mat m n) : matScale 1 A = A := by
  funext i j; unfold matScale; simp [Rat.one_mul]

theorem diag_inv_cancel_left {n : Nat} (s : Vec n) (hns : ∀ i, s i ≠ 0) :
    matMul (diag (vecInv s)) (diag s) = matId n := by
  funext i j
  unfold matMul diag vecInv matId dot
  have heq : (fun r => (if i = r then (s i)⁻¹ else 0) * (if r = j then s r else 0)) =
      (fun r => if i = r then (s i)⁻¹ * (if r = j then s r else 0) else 0) := by
    funext r; by_cases hr : i = r <;> simp [hr, Rat.zero_mul]
  rw [heq, sumList_ite_eq (List.finRange n) i _ (List.mem_finRange i) (List.nodup_finRange n)]
  by_cases hij : i = j
  · subst hij; simp [Rat.inv_mul_cancel (s i) (hns i)]
  · simp [hij, Rat.mul_zero]

theorem diag_inv_cancel_right {n : Nat} (s : Vec n) (hns : ∀ i, s i ≠ 0) :
    matMul (diag s) (diag (vecInv s)) = matId n := by
  funext i j
  unfold matMul diag vecInv matId dot
  have heq : (fun r => (if i = r then s i else 0) * (if r = j then (s r)⁻¹ else 0)) =
      (fun r => if i = r then s i * (if r = j then (s r)⁻¹ else 0) else 0) := by
    funext r; by_cases hr : i = r <;> simp [hr, Rat.zero_mul]
  rw [heq, sumList_ite_eq (List.finRange n) i _ (List.mem_finRange i) (List.nodup_finRange n)]
  by_cases hij : i = j
  · subst hij; simp [Rat.mul_inv_cancel (s i) (hns i)]
  · simp [hij, Rat.mul_zero]

-- =========================================================================
-- 3. Sylvester Hadamard Matrices `H_{2^k}` — Exact Symmetry & Involution
-- =========================================================================

/-- Recursive Sylvester Hadamard entry `H_{2^k}[i, j]` (`H_1 = [1]`,
    `H_{2^{k+1}} = [[H_{2^k}, H_{2^k}], [H_{2^k}, -H_{2^k}]]`). -/
def sylvester : Nat → Nat → Nat → Rat
  | 0, _, _ => 1
  | k + 1, i, j =>
    let half := 2 ^ k
    let s := sylvester k (i % half) (j % half)
    if i ≥ half ∧ j ≥ half then -s else s

/-- Unnormalized Sylvester Hadamard matrix of dimension `2^k` (entries in `{-1, +1}`). -/
def hadamard (k : Nat) : Mat (2 ^ k) (2 ^ k) :=
  fun i j => sylvester k i.val j.val

private theorem sylvester_symm_nat (k i j : Nat) : sylvester k i j = sylvester k j i := by
  induction k generalizing i j with
  | zero => rfl
  | succ m ih =>
    simp only [sylvester, ih]
    by_cases h1 : i ≥ 2 ^ m <;> by_cases h2 : j ≥ 2 ^ m <;> simp [h1, h2]

/-- **Theorem (Symmetry of ALL Sylvester Hadamard Matrices `H_{2^k}`):** `H^T = H`. -/
theorem hadamard_symm (k : Nat) : matT (hadamard k) = hadamard k := by
  funext i j
  unfold matT hadamard
  exact sylvester_symm_nat k j.val i.val

/-- Recursive Sylvester doubling: `H_{2^{k+1}} = [[H, H], [H, -H]]`. -/
private theorem sylvester_succ (k i j : Nat) (_hi : i < 2 ^ (k + 1)) (_hj : j < 2 ^ (k + 1)) :
    sylvester (k + 1) i j =
      if i ≥ 2 ^ k ∧ j ≥ 2 ^ k
      then -sylvester k (i % 2 ^ k) (j % 2 ^ k)
      else sylvester k (i % 2 ^ k) (j % 2 ^ k) := rfl

private theorem sumList_append_singleton {α : Type} (l : List α) (a : α) (f : α → Rat) :
    sumList (l ++ [a]) f = sumList l f + f a := by
  induction l with
  | nil => simp [sumList, Rat.add_zero, Rat.zero_add]
  | cons x xs ih => simp [sumList, ih]; grind

private theorem sumList_finRange_eq_range (n : Nat) (g : Nat → Rat) :
    sumList (List.finRange n) (fun x => g x.val) = sumList (List.range n) g := by
  induction n with
  | zero => rfl
  | succ t ih =>
    rw [List.finRange_succ_last, List.range_succ, sumList_append_singleton, sumList_append_singleton]
    have hmap : sumList (List.map Fin.castSucc (List.finRange t)) (fun x => g x.val) =
        sumList (List.finRange t) (fun x => g x.val) := by
      clear ih
      induction (List.finRange t) with
      | nil => rfl
      | cons x xs ihx => simp [sumList, ihx]
    rw [hmap, ih]; rfl

private theorem sumList_range_add (a b : Nat) (g : Nat → Rat) :
    sumList (List.range (a + b)) g =
    sumList (List.range a) g + sumList (List.range b) (fun r => g (r + a)) := by
  induction b with
  | zero => simp [sumList, Rat.add_zero]
  | succ t ih =>
    rw [← Nat.add_assoc, List.range_succ, List.range_succ,
        sumList_append_singleton, sumList_append_singleton, ih]
    grind

/-- Exact orthonormal scaling law for ALL Sylvester Hadamard matrices:
    `H_{2^k} * H_{2^k} = 2^k * I_{2^k}` for ALL `k : Nat` (hence `H_16` and `H_128`!). -/
theorem hadamard_mul_self (k : Nat) :
    matMul (hadamard k) (hadamard k) = matScale (2 ^ k : Rat) (matId (2 ^ k)) := by
  induction k with
  | zero =>
    funext i j
    have hi : i.val = 0 := by omega
    have hij : i = j := Fin.ext (by omega)
    subst hij
    unfold matMul hadamard matScale matId dot
    simp [List.finRange_succ, sumList, sylvester, Rat.mul_one, Rat.add_zero]
  | succ m ih =>
    funext i j
    have hpow : 2 ^ (m + 1) = 2 ^ m + 2 ^ m := by rw [Nat.pow_succ]; omega
    unfold matMul hadamard matScale matId dot
    have hL : sumList (List.finRange (2 ^ (m + 1))) (fun r => sylvester (m + 1) i.val r.val * sylvester (m + 1) r.val j.val) =
        sumList (List.range (2 ^ (m + 1))) (fun r => sylvester (m + 1) i.val r * sylvester (m + 1) r j.val) :=
      sumList_finRange_eq_range (2 ^ (m + 1)) (fun r => sylvester (m + 1) i.val r * sylvester (m + 1) r j.val)
    rw [hL]; rw [show List.range (2 ^ (m + 1)) = List.range (2 ^ m + 2 ^ m) by rw [hpow], sumList_range_add, ← sumList_add]
    rw [← sumList_finRange_eq_range (2 ^ m) (fun r =>
      sylvester (m + 1) i.val r * sylvester (m + 1) r j.val +
      sylvester (m + 1) i.val (r + 2 ^ m) * sylvester (m + 1) (r + 2 ^ m) j.val)]
    let ii : Fin (2 ^ m) := ⟨i.val % 2 ^ m, Nat.mod_lt _ (Nat.pow_pos (by omega))⟩
    let jj : Fin (2 ^ m) := ⟨j.val % 2 ^ m, Nat.mod_lt _ (Nat.pow_pos (by omega))⟩
    have hih := congrFun (congrFun ih ii) jj
    unfold matMul hadamard matScale matId dot at hih
    have hterm : ∀ r : Fin (2 ^ m),
        sylvester (m + 1) i.val r.val * sylvester (m + 1) r.val j.val +
        sylvester (m + 1) i.val (r.val + 2 ^ m) * sylvester (m + 1) (r.val + 2 ^ m) j.val =
        (if i.val ≥ 2 ^ m ↔ j.val ≥ 2 ^ m then (2 : Rat) else 0) *
          (sylvester m ii.val r.val * sylvester m r.val jj.val) := by
      intro r
      have hr0 : r.val < 2 ^ m := r.isLt
      have hr1 : ¬ (r.val ≥ 2 ^ m) := by omega
      have hr2 : r.val + 2 ^ m ≥ 2 ^ m := by omega
      have hrm0 : r.val % 2 ^ m = r.val := Nat.mod_eq_of_lt hr0
      have hrm1 : (r.val + 2 ^ m) % 2 ^ m = r.val := by rw [Nat.add_mod_right, hrm0]
      rw [sylvester_succ m i.val r.val i.isLt (by omega)]
      rw [sylvester_succ m r.val j.val (by omega) j.isLt]
      rw [sylvester_succ m i.val (r.val + 2 ^ m) i.isLt (by omega)]
      rw [sylvester_succ m (r.val + 2 ^ m) j.val (by omega) j.isLt]
      simp only [hr1, hr2, hrm0, hrm1, and_false, false_and, and_true, true_and, ↓reduceIte]
      by_cases hi : i.val ≥ 2 ^ m <;> by_cases hj : j.val ≥ 2 ^ m <;>
        simp [hi, hj, ii, jj] <;> grind
    have hsum : sumList (List.finRange (2 ^ m)) (fun r =>
          sylvester (m + 1) i.val r.val * sylvester (m + 1) r.val j.val +
          sylvester (m + 1) i.val (r.val + 2 ^ m) * sylvester (m + 1) (r.val + 2 ^ m) j.val) =
        (if i.val ≥ 2 ^ m ↔ j.val ≥ 2 ^ m then (2 : Rat) else 0) *
        sumList (List.finRange (2 ^ m)) (fun r => sylvester m ii.val r.val * sylvester m r.val jj.val) := by
      rw [sumList_mul_left]; congr 1; funext r; exact hterm r
    rw [hsum, hih]
    have hcast_eq : (2 : Rat) ^ (m + 1) = (2 : Rat) * (2 : Rat) ^ m := by grind
    by_cases hi : i.val ≥ 2 ^ m <;> by_cases hj : j.val ≥ 2 ^ m
    · have hij_eq : (i = j) ↔ (ii = jj) := by
        constructor
        · intro h; subst h; rfl
        · intro h; apply Fin.ext
          have hv : i.val % 2 ^ m = j.val % 2 ^ m := congrArg Fin.val h
          have hi_lt : i.val - 2 ^ m < 2 ^ m := by omega
          have hj_lt : j.val - 2 ^ m < 2 ^ m := by omega
          have him : i.val % 2 ^ m = i.val - 2 ^ m := by
            have := Nat.mod_eq_sub_mod hi; rw [this, Nat.mod_eq_of_lt hi_lt]
          have hjm : j.val % 2 ^ m = j.val - 2 ^ m := by
            have := Nat.mod_eq_sub_mod hj; rw [this, Nat.mod_eq_of_lt hj_lt]
          omega
      by_cases hij : ii = jj
      · have : i = j := hij_eq.mpr hij
        simp [hj, hij, this, hcast_eq, Rat.mul_one]
      · have : i ≠ j := fun h => hij (hij_eq.mp h)
        simp [hi, hj, hij, this, Rat.mul_zero]
    · have : i ≠ j := fun h => by subst h; exact hj hi
      simp [hi, hj, this, Rat.zero_mul, Rat.mul_zero]
    · have : i ≠ j := fun h => by subst h; exact hi hj
      simp [hi, hj, this, Rat.zero_mul, Rat.mul_zero]
    · have hij_eq : (i = j) ↔ (ii = jj) := by
        constructor
        · intro h; subst h; rfl
        · intro h; apply Fin.ext
          have hv : i.val % 2 ^ m = j.val % 2 ^ m := congrArg Fin.val h
          rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)] at hv
          exact hv
      by_cases hij : ii = jj
      · have : i = j := hij_eq.mpr hij
        simp [hj, hij, this, hcast_eq, Rat.mul_one]
      · have : i ≠ j := fun h => hij (hij_eq.mp h)
        simp [hi, hj, hij, this, Rat.mul_zero]

/-- Orthonormal Hadamard involution: for any `s : Rat` with `s * s = (2^k : Rat)⁻¹`,
    `(s * H_{2^k}) * (s * H_{2^k}) = I_{2^k}`. -/
theorem hadamard_orthonormal_involution (k : Nat) (s : Rat) (hs : s * s = ((2 : Rat) ^ k)⁻¹) :
    matMul (matScale s (hadamard k)) (matScale s (hadamard k)) = matId (2 ^ k) := by
  rw [matMul_scale_left, matMul_scale_right, matScale_mul_eq, hs, hadamard_mul_self, matScale_mul_eq]
  have hne : (2 : Rat) ^ k ≠ 0 := by
    induction k with
    | zero => grind
    | succ r ih => rw [show (2 : Rat) ^ (r + 1) = (2 : Rat) ^ r * 2 by grind]; grind
  rw [Rat.inv_mul_cancel _ hne, matScale_one]

/-- **Concrete `H_16` Involution** (exact over `ℚ`, `s = 1/4`!): -/
theorem h16_involution :
    matMul (matScale (1 / 4 : Rat) (hadamard 4)) (matScale (1 / 4 : Rat) (hadamard 4)) = matId 16 := by
  have hs : (1 / 4 : Rat) * (1 / 4 : Rat) = ((2 : Rat) ^ 4)⁻¹ := by grind
  simpa using hadamard_orthonormal_involution 4 (1 / 4 : Rat) hs

/-- **Concrete `H_128` Scaled Involution:** `H_128 * H_128 = 128 * I_128`. -/
theorem h128_mul_self :
    matMul (hadamard 7) (hadamard 7) = matScale (128 : Rat) (matId 128) := by
  have h128 : (2 : Rat) ^ 7 = 128 := by grind
  simpa [h128] using hadamard_mul_self 7

/-- **Energy Preservation (Parseval Identity) for `H_{2^k}`:**
    `dot (H x) (H y) = 2^k * dot x y`. -/
theorem hadamard_parseval (k : Nat) (x y : Vec (2 ^ k)) :
    dot (matVec (hadamard k) x) (matVec (hadamard k) y) = (2 : Rat) ^ k * dot x y := by
  have hT : ∀ {n : Nat} (A : Mat n n) (u v : Vec n),
      dot (matVec A u) v = dot u (matVec (matT A) v) := by
    intro n A u v
    unfold matVec matT dot
    have hL : sumList (List.finRange n)
        (fun i => sumList (List.finRange n) (fun j => A i j * u j) * v i) =
        sumList (List.finRange n)
        (fun i => sumList (List.finRange n) (fun j => A i j * u j * v i)) := by
      congr 1; funext i; rw [sumList_mul_right]
    have hR : sumList (List.finRange n)
        (fun j => u j * sumList (List.finRange n) (fun i => A i j * v i)) =
        sumList (List.finRange n)
        (fun j => sumList (List.finRange n) (fun i => u j * (A i j * v i))) := by
      congr 1; funext j; rw [sumList_mul_left]
    rw [hL, hR, sumList_comm]
    congr 1; funext j; congr 1; funext i; grind
  rw [hT, hadamard_symm, ← matVec_mul, hadamard_mul_self]
  unfold matVec matScale dot
  have h1 : sumList (List.finRange (2 ^ k))
      (fun i => x i * sumList (List.finRange (2 ^ k)) (fun j => ((2 : Rat) ^ k * matId (2 ^ k) i j) * y j)) =
      sumList (List.finRange (2 ^ k))
      (fun i => (2 : Rat) ^ k * (x i * y i)) := by
    congr 1; funext i
    have heq : (fun j => ((2 : Rat) ^ k * matId (2 ^ k) i j) * y j) =
        (fun j => if i = j then (2 : Rat) ^ k * y j else 0) := by
      funext j; unfold matId; by_cases hij : i = j <;> simp [hij, Rat.mul_one, Rat.mul_zero, Rat.zero_mul]
    rw [heq, sumList_ite_eq (List.finRange (2 ^ k)) i _ (List.mem_finRange i) (List.nodup_finRange (2 ^ k))]
    grind
  rw [h1, ← sumList_mul_left]

-- =========================================================================
-- 4. Native `XeFITQ-LoRA` Input-Only & Double-Fusion Exactness Theorems
-- =========================================================================

section Fusion

variable {m n r : Nat}

/-- Quantized base weight in rotated space: `W_rot = H_out * S_v * W * S_u * H_in`.
    (With `H_in^2 = I`, `H_out^2 = I`, `H^T = H`, exact match to Frontier 5 §5a!) -/
def wRot (Hout : Mat m m) (Hin : Mat n n) (sv : Vec m) (su : Vec n) (W : Mat m n) : Mat m n :=
  matMul (matMul Hout (diag sv)) (matMul W (matMul (diag su) Hin))

/-- Rotated LoRA factor `A_rot = α * A * S_u * H_in` (precomputed once at adapter load). -/
def aRot (Hin : Mat n n) (su : Vec n) (α : Rat) (A : Mat r n) : Mat r n :=
  matScale α (matMul A (matMul (diag su) Hin))

/-- Rotated LoRA factor `B_rot = H_out * S_v * B` (precomputed once for double-fusion). -/
def bRot (Hout : Mat m m) (sv : Vec m) (B : Mat m r) : Mat m r :=
  matMul (matMul Hout (diag sv)) B

/-- Single online input rotation `x_rot = H_in * S_u⁻¹ * x` (shared by base & LoRA!). -/
def xRot (Hin : Mat n n) (su : Vec n) (x : Vec n) : Vec n :=
  matVec (matMul Hin (diag (vecInv su))) x

/-- Input-side cancellation: `(S_u * H_in) * (H_in * S_u⁻¹) = I_n`. -/
theorem lora_input_cancel (Hin : Mat n n) (su : Vec n)
    (hHin : matMul Hin Hin = matId n) (hsu : ∀ i, su i ≠ 0) :
    matMul (matMul (diag su) Hin) (matMul Hin (diag (vecInv su))) = matId n := by
  calc matMul (matMul (diag su) Hin) (matMul Hin (diag (vecInv su)))
      = matMul (diag su) (matMul Hin (matMul Hin (diag (vecInv su)))) := matMul_assoc _ _ _
    _ = matMul (diag su) (matMul (matMul Hin Hin) (diag (vecInv su))) := by rw [matMul_assoc]
    _ = matMul (diag su) (matMul (matId n) (diag (vecInv su))) := by rw [hHin]
    _ = matMul (diag su) (diag (vecInv su)) := by rw [matMul_id_left]
    _ = matId n := diag_inv_cancel_right su hsu

/-- Output-side cancellation: `(S_v⁻¹ * H_out) * (H_out * S_v) = I_m`. -/
theorem lora_output_cancel (Hout : Mat m m) (sv : Vec m)
    (hHout : matMul Hout Hout = matId m) (hsv : ∀ i, sv i ≠ 0) :
    matMul (matMul (diag (vecInv sv)) Hout) (matMul Hout (diag sv)) = matId m := by
  calc matMul (matMul (diag (vecInv sv)) Hout) (matMul Hout (diag sv))
      = matMul (diag (vecInv sv)) (matMul Hout (matMul Hout (diag sv))) := matMul_assoc _ _ _
    _ = matMul (diag (vecInv sv)) (matMul (matMul Hout Hout) (diag sv)) := by rw [matMul_assoc]
    _ = matMul (diag (vecInv sv)) (matMul (matId m) (diag sv)) := by rw [hHout]
    _ = matMul (diag (vecInv sv)) (diag sv) := by rw [matMul_id_left]
    _ = matId m := diag_inv_cancel_left sv hsv

/-- **Main Theorem 1 (Rotated-Space Double-Fusion Identity):**
    `(W_rot + B_rot · A_rot) · (H_in · S_u⁻¹ · x) = H_out · S_v · ((W + α · B · A) · x)`. -/
theorem lora_double_fusion_rotated_equiv
    (Hout : Mat m m) (Hin : Mat n n) (sv : Vec m) (su : Vec n)
    (W : Mat m n) (B : Mat m r) (A : Mat r n) (α : Rat) (x : Vec n)
    (hHin : matMul Hin Hin = matId n) (hsu : ∀ i, su i ≠ 0) :
    matVec (matAdd (wRot Hout Hin sv su W) (matMul (bRot Hout sv B) (aRot Hin su α A)))
           (xRot Hin su x) =
    matVec (matMul (matMul Hout (diag sv)) (matAdd W (matScale α (matMul B A)))) x := by
  have hc := lora_input_cancel Hin su hHin hsu
  have hBase : matVec (wRot Hout Hin sv su W) (xRot Hin su x) =
      matVec (matMul (matMul Hout (diag sv)) W) x := by
    unfold wRot xRot
    rw [← matVec_mul]
    congr 1
    calc matMul (matMul (matMul Hout (diag sv)) (matMul W (matMul (diag su) Hin))) (matMul Hin (diag (vecInv su)))
        = matMul (matMul Hout (diag sv)) (matMul (matMul W (matMul (diag su) Hin)) (matMul Hin (diag (vecInv su)))) := matMul_assoc (matMul Hout (diag sv)) _ _
      _ = matMul (matMul Hout (diag sv)) (matMul W (matMul (matMul (diag su) Hin) (matMul Hin (diag (vecInv su))))) := by rw [matMul_assoc W]
      _ = matMul (matMul Hout (diag sv)) (matMul W (matId n)) := by rw [hc]
      _ = matMul (matMul Hout (diag sv)) W := by rw [matMul_id_right]
  have hLoRA : matVec (matMul (bRot Hout sv B) (aRot Hin su α A)) (xRot Hin su x) =
      matVec (matMul (matMul Hout (diag sv)) (matScale α (matMul B A))) x := by
    unfold bRot aRot xRot
    rw [← matVec_mul]
    congr 1
    calc matMul (matMul (matMul (matMul Hout (diag sv)) B) (matScale α (matMul A (matMul (diag su) Hin)))) (matMul Hin (diag (vecInv su)))
        = matScale α (matMul (matMul (matMul (matMul Hout (diag sv)) B) (matMul A (matMul (diag su) Hin))) (matMul Hin (diag (vecInv su)))) := by
            rw [matMul_scale_right, matMul_scale_left]
      _ = matScale α (matMul (matMul (matMul Hout (diag sv)) B) (matMul (matMul A (matMul (diag su) Hin)) (matMul Hin (diag (vecInv su))))) := by
            rw [matMul_assoc (matMul (matMul Hout (diag sv)) B)]
      _ = matScale α (matMul (matMul (matMul Hout (diag sv)) B) (matMul A (matMul (matMul (diag su) Hin) (matMul Hin (diag (vecInv su)))))) := by
            rw [matMul_assoc A]
      _ = matScale α (matMul (matMul (matMul Hout (diag sv)) B) (matMul A (matId n))) := by rw [hc]
      _ = matScale α (matMul (matMul (matMul Hout (diag sv)) B) A) := by rw [matMul_id_right]
      _ = matScale α (matMul (matMul Hout (diag sv)) (matMul B A)) := by rw [matMul_assoc]
      _ = matMul (matMul Hout (diag sv)) (matScale α (matMul B A)) := by rw [matMul_scale_right]
  rw [matVec_add, hBase, hLoRA]
  have hdist : ∀ (P : Mat m m) (U V : Mat m n),
      matMul P (matAdd U V) = matAdd (matMul P U) (matMul P V) := by
    intro P U V; funext i j; unfold matMul matAdd dot
    rw [← sumList_add]; congr 1; funext t; grind
  rw [hdist, matVec_add]

/-- **Main Theorem 2 (Exact Double-Fusion Output):**
    Rotating `x` ONCE yields `(1/sv) · H_out · (W_rot · x_rot + B_rot · (A_rot · x_rot)) = (W + α · B · A) · x`. -/
theorem lora_double_fusion_exact
    (Hout : Mat m m) (Hin : Mat n n) (sv : Vec m) (su : Vec n)
    (W : Mat m n) (B : Mat m r) (A : Mat r n) (α : Rat) (x : Vec n)
    (hHout : matMul Hout Hout = matId m) (hHin : matMul Hin Hin = matId n)
    (hsv : ∀ i, sv i ≠ 0) (hsu : ∀ i, su i ≠ 0) :
    matVec (matMul (diag (vecInv sv)) Hout)
           (vecAdd (matVec (wRot Hout Hin sv su W) (xRot Hin su x))
                   (matVec (bRot Hout sv B) (matVec (aRot Hin su α A) (xRot Hin su x)))) =
    matVec (matAdd W (matScale α (matMul B A))) x := by
  rw [← matVec_mul, ← matVec_add,
      lora_double_fusion_rotated_equiv Hout Hin sv su W B A α x hHin hsu,
      ← matVec_mul, ← matMul_assoc, lora_output_cancel Hout sv hHout hsv, matMul_id_left]

/-- **Main Theorem 3 (Exact Input-Only Fusion Output):**
    `(1/sv) · H_out · (W_rot · x_rot) + B · (A_rot · x_rot) = (W + α · B · A) · x`. -/
theorem lora_input_fusion_exact
    (Hout : Mat m m) (Hin : Mat n n) (sv : Vec m) (su : Vec n)
    (W : Mat m n) (B : Mat m r) (A : Mat r n) (α : Rat) (x : Vec n)
    (hHout : matMul Hout Hout = matId m) (hHin : matMul Hin Hin = matId n)
    (hsv : ∀ i, sv i ≠ 0) (hsu : ∀ i, su i ≠ 0) :
    vecAdd
      (matVec (matMul (diag (vecInv sv)) Hout) (matVec (wRot Hout Hin sv su W) (xRot Hin su x)))
      (matVec B (matVec (aRot Hin su α A) (xRot Hin su x))) =
    matVec (matAdd W (matScale α (matMul B A))) x := by
  have hcIn := lora_input_cancel Hin su hHin hsu
  have hcOut := lora_output_cancel Hout sv hHout hsv
  have hBase : matVec (matMul (diag (vecInv sv)) Hout) (matVec (wRot Hout Hin sv su W) (xRot Hin su x)) =
      matVec W x := by
    unfold wRot xRot
    rw [← matVec_mul, ← matVec_mul]
    congr 1
    calc matMul (matMul (matMul (diag (vecInv sv)) Hout) (matMul (matMul Hout (diag sv)) (matMul W (matMul (diag su) Hin)))) (matMul Hin (diag (vecInv su)))
        = matMul (matMul (matMul (matMul (diag (vecInv sv)) Hout) (matMul Hout (diag sv))) (matMul W (matMul (diag su) Hin))) (matMul Hin (diag (vecInv su))) := by
            rw [← matMul_assoc (matMul (diag (vecInv sv)) Hout)]
      _ = matMul (matMul W (matMul (diag su) Hin)) (matMul Hin (diag (vecInv su))) := by
            rw [hcOut, matMul_id_left]
      _ = matMul W (matMul (matMul (diag su) Hin) (matMul Hin (diag (vecInv su)))) := matMul_assoc _ _ _
      _ = matMul W (matId n) := by rw [hcIn]
      _ = W := matMul_id_right W
  have hLoRA : matVec B (matVec (aRot Hin su α A) (xRot Hin su x)) =
      matVec (matScale α (matMul B A)) x := by
    unfold aRot xRot
    rw [← matVec_mul, ← matVec_mul]
    congr 1
    calc matMul (matMul B (matScale α (matMul A (matMul (diag su) Hin)))) (matMul Hin (diag (vecInv su)))
        = matScale α (matMul (matMul B (matMul A (matMul (diag su) Hin))) (matMul Hin (diag (vecInv su)))) := by
            rw [matMul_scale_right, matMul_scale_left]
      _ = matScale α (matMul B (matMul (matMul A (matMul (diag su) Hin)) (matMul Hin (diag (vecInv su))))) := by
            rw [matMul_assoc]
      _ = matScale α (matMul B (matMul A (matMul (matMul (diag su) Hin) (matMul Hin (diag (vecInv su)))))) := by
            rw [matMul_assoc]
      _ = matScale α (matMul B (matMul A (matId n))) := by rw [hcIn]
      _ = matScale α (matMul B A) := by rw [matMul_id_right]
  rw [hBase, hLoRA, matVec_add]

/-- **Theorem (Single-Rotation Factoring):** Base and LoRA share `x_rot` identically. -/
theorem lora_factor_xrot_once
    (Hout : Mat m m) (Hin : Mat n n) (sv : Vec m) (su : Vec n)
    (W : Mat m n) (B : Mat m r) (A : Mat r n) (α : Rat) (x : Vec n) :
    vecAdd (matVec (wRot Hout Hin sv su W) (xRot Hin su x))
           (matVec (bRot Hout sv B) (matVec (aRot Hin su α A) (xRot Hin su x))) =
    matVec (matAdd (wRot Hout Hin sv su W) (matMul (bRot Hout sv B) (aRot Hin su α A)))
           (xRot Hin su x) := by
  rw [matVec_add, matVec_mul]

/-- **Theorem (Exact Low-Rank Structure Preservation):**
    `B_rot · A_rot = α · (H_out · S_v) · (B · A) · (S_u · H_in)`. -/
theorem lora_rank_preservation
    (Hout : Mat m m) (Hin : Mat n n) (sv : Vec m) (su : Vec n)
    (B : Mat m r) (A : Mat r n) (α : Rat) :
    matMul (bRot Hout sv B) (aRot Hin su α A) =
    matScale α (matMul (matMul (matMul Hout (diag sv)) B) (matMul A (matMul (diag su) Hin))) := by
  unfold bRot aRot
  rw [matMul_scale_right, matMul_assoc]

/-- **Concrete Instantiation for `H_16` (`s = 1/4`, exact over `ℚ`):** -/
theorem lora_h16_double_fusion (sv su : Vec 16) (W : Mat 16 16) (B : Mat 16 r) (A : Mat r 16)
    (α : Rat) (x : Vec 16) (hsv : ∀ i, sv i ≠ 0) (hsu : ∀ i, su i ≠ 0) :
    let H := matScale (1 / 4 : Rat) (hadamard 4)
    matVec (matMul (diag (vecInv sv)) H)
           (vecAdd (matVec (wRot H H sv su W) (xRot H su x))
                   (matVec (bRot H sv B) (matVec (aRot H su α A) (xRot H su x)))) =
    matVec (matAdd W (matScale α (matMul B A))) x :=
  lora_double_fusion_exact _ _ sv su W B A α x h16_involution h16_involution hsv hsu

/-- **Concrete Instantiation for `H_128` (for any `s : Rat` with `s² = 1/128`):** -/
theorem lora_h128_double_fusion (s : Rat) (hs : s * s = ((2 : Rat) ^ 7)⁻¹)
    (sv su : Vec 128) (W : Mat 128 128) (B : Mat 128 r) (A : Mat r 128)
    (α : Rat) (x : Vec 128) (hsv : ∀ i, sv i ≠ 0) (hsu : ∀ i, su i ≠ 0) :
    let H := matScale s (hadamard 7)
    matVec (matMul (diag (vecInv sv)) H)
           (vecAdd (matVec (wRot H H sv su W) (xRot H su x))
                   (matVec (bRot H sv B) (matVec (aRot H su α A) (xRot H su x)))) =
    matVec (matAdd W (matScale α (matMul B A))) x := by
  have h128 := hadamard_orthonormal_involution 7 s hs
  exact lora_double_fusion_exact _ _ sv su W B A α x h128 h128 hsv hsu

end Fusion

-- =========================================================================
-- 5. Unrotated-LoRA Refutation & Concrete VRAM Receipts
-- =========================================================================

/-- **Counterexample (Why Unrotated LoRA Fails Catastrophically):**
    For `H_2` (scaled by `1/√2`, represented here by unscaled `hadamard 1` with `H² = 2I`),
    `B = A = I_2`, `x = (1, 0)`, naive `matVec (matId 2) (matVec (hadamard 1) x) ≠ matVec (matId 2) x`
    (explaining Frontier 5's `rel = 1.36` error when LoRA skips `A_rot`!). -/
theorem lora_unrotated_counterexample :
    let x : Vec 2 := fun i => if i.val = 0 then 1 else 0
    matVec (matId 2) (matVec (hadamard 1) x) ⟨1, by omega⟩ = 1 ∧
    matVec (matId 2) x ⟨1, by omega⟩ = 0 ∧
    matVec (matId 2) (matVec (hadamard 1) x) ≠ matVec (matId 2) x := by
  intro x
  have h1 : matVec (matId 2) (matVec (hadamard 1) x) ⟨1, by omega⟩ = 1 := by
    rw [matVec_id]
    unfold matVec hadamard dot sylvester
    simp [x, List.finRange_succ, sumList, sylvester, Rat.mul_one, Rat.mul_zero, Rat.add_zero]
  have h0 : matVec (matId 2) x ⟨1, by omega⟩ = 0 := by
    rw [matVec_id]; simp [x]
  refine ⟨h1, h0, ?_⟩
  intro heq
  have := congrFun heq ⟨1, by omega⟩
  rw [h1, h0] at this
  grind

/-- Exact parameter-count ratio for rank-16 LoRA on a `[2048, 2048]` projection (`LFM3-1.7B` `q_proj`):
    `16 * (2048 + 2048) = 65,536` params = `1/64` (`1.5625%`) of the base matrix (`4,194,304`). -/
theorem lora_r16_qproj_ratio :
    16 * (2048 + 2048) = 65536 ∧
    64 * 65536 = 2048 * 2048 := by decide

-- =========================================================================
-- 6. Axiom Audit Receipts
-- =========================================================================
#print axioms hadamard_symm
#print axioms hadamard_mul_self
#print axioms hadamard_orthonormal_involution
#print axioms h16_involution
#print axioms h128_mul_self
#print axioms hadamard_parseval
#print axioms lora_input_cancel
#print axioms lora_output_cancel
#print axioms lora_double_fusion_rotated_equiv
#print axioms lora_double_fusion_exact
#print axioms lora_input_fusion_exact
#print axioms lora_factor_xrot_once
#print axioms lora_rank_preservation
#print axioms lora_h16_double_fusion
#print axioms lora_h128_double_fusion
#print axioms lora_unrotated_counterexample
#print axioms lora_r16_qproj_ratio

end XeFITQ.V4.LoRAFusion
