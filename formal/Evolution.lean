import FepSketches.finite_probability
import FepSketches.finite_information
import FepSketches.decision_risk
import FepSketches.active_inference
import FepSketches.information_geometry
import FepSketches.geometric_optimization
import FepSketches.temporal_inference
import FepSketches.finite_markov_dynamics
import Mathlib.Data.Matrix.Mul

namespace Evolution

open FEP Finset
open scoped BigOperators

variable {α β : Type*} [Fintype α] [Fintype β]

noncomputable def mean (p : FiniteLaw α) (z : α → ℝ) : ℝ :=
  ∑ x, p x * z x

noncomputable def covariance (p : FiniteLaw α) (w z : α → ℝ) : ℝ :=
  mean p (fun x => w x * z x) - mean p w * mean p z

noncomputable def variance (p : FiniteLaw α) (w : α → ℝ) : ℝ :=
  mean p (fun x => (w x - mean p w) ^ 2)

/-- A constant observable has that constant as its population mean. -/
theorem mean_const (p : FiniteLaw α) (c : ℝ) :
    mean p (fun _ => c) = c := by
  unfold mean
  rw [← Finset.sum_mul, p.sum_one, one_mul]

/-- Multiplying an observable by a scalar multiplies its mean. -/
theorem mean_scale (p : FiniteLaw α) (w : α → ℝ) (c : ℝ) :
    mean p (fun x => c * w x) = c * mean p w := by
  unfold mean
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro x _
  ring

/-- Linearity of expectation for a sum of two observables. -/
theorem mean_add (p : FiniteLaw α) (u v : α → ℝ) :
    mean p (fun x => u x + v x) = mean p u + mean p v := by
  simp only [mean, mul_add, Finset.sum_add_distrib]

/-- Linearity of expectation for an observable difference. -/
theorem mean_sub (p : FiniteLaw α) (u v : α → ℝ) :
    mean p (fun x => u x - v x) = mean p u - mean p v := by
  simp only [mean, mul_sub, Finset.sum_sub_distrib]

/-- A finite sum of observables can be averaged term by term. -/
theorem mean_sum {ι : Type*} [Fintype ι] (p : FiniteLaw α) (f : ι → α → ℝ) :
    mean p (fun x => ∑ i, f i x) = ∑ i, mean p (f i) := by
  simp only [mean, Finset.mul_sum]
  exact Finset.sum_comm

/-- Covariance is symmetric on the finite carrier. -/
theorem covariance_symm (p : FiniteLaw α) (u v : α → ℝ) :
    covariance p u v = covariance p v u := by
  simp only [covariance, mul_comm (u _) (v _), mul_comm (mean p u) (mean p v)]

/-- Covariance is additive in the first observable. -/
theorem covariance_add_left (p : FiniteLaw α) (u v z : α → ℝ) :
    covariance p (fun x => u x + v x) z = covariance p u z + covariance p v z := by
  simp only [covariance, add_mul, mean_add]
  ring

/-- A constant intercept contributes no covariance. -/
theorem covariance_const_left (p : FiniteLaw α) (c : ℝ) (z : α → ℝ) :
    covariance p (fun _ => c) z = 0 := by
  rw [covariance, mean_scale, mean_const, sub_self]

/-- Covariance is homogeneous in the first observable. -/
theorem covariance_scale_left (p : FiniteLaw α) (u z : α → ℝ) (c : ℝ) :
    covariance p (fun x => c * u x) z = c * covariance p u z := by
  simp only [covariance, mul_assoc, mean_scale]
  ring

/-- Covariance distributes over a finite sum in the first observable. -/
theorem covariance_sum_left {ι : Type*} [Fintype ι]
    (p : FiniteLaw α) (f : ι → α → ℝ) (z : α → ℝ) :
    covariance p (fun x => ∑ i, f i x) z = ∑ i, covariance p (f i) z := by
  simp only [covariance, Finset.sum_mul, mean_sum, Finset.sum_sub_distrib]

/-- A projected absolute-fitness score gives the Lande–Arnold normal equations
when the residual is orthogonal to the measured predictors. No inverse is used. -/
theorem linear_selection_normal_equations {ι : Type*} [Fintype ι]
    (p : FiniteLaw α) (w residual : α → ℝ) (trait : ι → α → ℝ)
    (intercept : ℝ) (coefficient : ι → ℝ)
    (hfit : ∀ x, w x = intercept + (∑ i, coefficient i * trait i x) + residual x)
    (horthogonal : ∀ j, covariance p residual (trait j) = 0) (target : ι) :
    covariance p w (trait target) = ∑ i, coefficient i * covariance p (trait i) (trait target) := by
  have hw : w = fun x => intercept + (∑ i, coefficient i * trait i x) + residual x :=
    funext hfit
  rw [hw, covariance_add_left, covariance_add_left, covariance_const_left,
    horthogonal, zero_add, add_zero, covariance_sum_left]
  simp only [covariance_scale_left]

theorem variance_nonnegative (p : FiniteLaw α) (w : α → ℝ) :
    0 ≤ variance p w := by
  exact Finset.sum_nonneg (fun x _ => mul_nonneg (p.nonneg x) (sq_nonneg _))

theorem variance_eq_covariance (p : FiniteLaw α) (w : α → ℝ) :
    variance p w = covariance p w w := by
  have hexpand : ∀ x, p x * (w x - mean p w) ^ 2 =
      p x * (w x * w x) - 2 * mean p w * (p x * w x) +
        p x * (mean p w) ^ 2 := by
    intro x
    ring
  change (∑ x, p x * (w x - mean p w) ^ 2) = covariance p w w
  simp only [hexpand, Finset.sum_add_distrib,
    Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
  rw [p.sum_one]
  unfold covariance mean
  ring

/-- Selection by nonnegative weights requires positive mean fitness. -/
noncomputable def selection (p : FiniteLaw α) (w : α → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) : FiniteLaw α where
  mass x := p x * w x / mean p w
  nonneg x := div_nonneg (mul_nonneg (p.nonneg x) (hw x)) hmean.le
  sum_one := by
    rw [← Finset.sum_div]
    exact div_self (ne_of_gt hmean)

/-- Relative selection does not depend on a common positive fitness unit. -/
theorem selection_scale_invariant (p : FiniteLaw α) (w : α → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) (c : ℝ) (hc : 0 < c) :
    selection p (fun x => c * w x) (fun x => mul_nonneg hc.le (hw x))
      (by rw [mean_scale]; exact mul_pos hc hmean) =
      selection p w hw hmean := by
  apply FiniteLaw.ext_mass
  funext x
  change p x * (c * w x) / mean p (fun x => c * w x) =
    p x * w x / mean p w
  rw [mean_scale]
  field_simp [ne_of_gt hc, ne_of_gt hmean]

/-- Equal positive reproductive output preserves every initial frequency. -/
theorem selection_neutral (p : FiniteLaw α) (c : ℝ) (hc : 0 < c) :
    selection p (fun _ => c) (fun _ => hc.le)
      (by rw [mean_const]; exact hc) = p := by
  apply FiniteLaw.ext_mass
  funext x
  change p x * c / mean p (fun _ => c) = p x
  rw [mean_const]
  exact mul_div_cancel_right₀ (p x) (ne_of_gt hc)

/-- Selecting on the likelihood of an observed outcome is exact finite Bayes. -/
theorem selection_eq_posterior (p : FiniteLaw α) (k : FiniteKernel α β)
    (y : β) (hy : 0 < FiniteKernel.predictive p k y) :
    selection p (fun x => k x y) (fun x => k.nonneg x y) hy =
      FiniteKernel.posterior p k y hy := by
  apply FiniteLaw.ext_mass
  rfl

theorem selection_mean (p : FiniteLaw α) (w z : α → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    mean (selection p w hw hmean) z =
      mean p (fun x => w x * z x) / mean p w := by
  simp only [mean, selection]
  rw [Finset.sum_div]
  apply Finset.sum_congr rfl
  intro x _
  ring

/-- The same fixed fitness function is evaluated before and after selection. -/
theorem selection_fitness_gain (p : FiniteLaw α) (w : α → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    mean (selection p w hw hmean) w - mean p w =
      variance p w / mean p w := by
  rw [selection_mean, variance_eq_covariance, covariance]
  field_simp [ne_of_gt hmean]

/-- Fixed-fitness selection alone cannot decrease that fitness mean. -/
theorem selection_mean_fitness_nondecreasing (p : FiniteLaw α) (w : α → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    mean p w ≤ mean (selection p w hw hmean) w := by
  have hgain := selection_fitness_gain p w hw hmean
  have hnonneg := div_nonneg (variance_nonnegative p w) hmean.le
  linarith

/-- Weighted Price decomposition, including a within-type trait-change term. -/
theorem weighted_price (p : FiniteLaw α) (w z z' : α → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    mean (selection p w hw hmean) z' - mean p z =
      covariance p w z / mean p w +
        mean p (fun x => w x * (z' x - z x)) / mean p w := by
  rw [selection_mean]
  have hsplit : mean p (fun x => w x * (z' x - z x)) =
      mean p (fun x => w x * z' x) - mean p (fun x => w x * z x) := by
    simp only [mean, mul_sub, Finset.sum_sub_distrib]
  rw [hsplit, covariance]
  field_simp [ne_of_gt hmean]
  ring

/-- The same projected score gives the selection-only differential, normalized
by mean absolute fitness. A descendant response needs a transmission model. -/
theorem linear_selection_price_differential {ι : Type*} [Fintype ι]
    (p : FiniteLaw α) (w residual : α → ℝ) (trait : ι → α → ℝ)
    (intercept : ℝ) (coefficient : ι → ℝ)
    (hfit : ∀ x, w x = intercept + (∑ i, coefficient i * trait i x) + residual x)
    (horthogonal : ∀ j, covariance p residual (trait j) = 0)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) (target : ι) :
    mean (selection p w hw hmean) (trait target) - mean p (trait target) =
      (∑ i, coefficient i * covariance p (trait i) (trait target)) / mean p w := by
  have hprice := weighted_price p w (trait target) (trait target) hw hmean
  rw [linear_selection_normal_equations p w residual trait intercept coefficient hfit
    horthogonal target] at hprice
  simpa only [sub_self, mul_zero, mean_const, zero_div, add_zero] using hprice

/-- Expected descendant trait conditional on a parental type. -/
noncomputable def transmittedTrait (k : FiniteKernel α β) (z : β → ℝ)
    (x : α) : ℝ :=
  ∑ y, k x y * z y

/-- Law of total expectation for the upstream finite transmission kernel. -/
theorem kernel_mean (p : FiniteLaw α) (k : FiniteKernel α β) (z : β → ℝ) :
    mean (FiniteKernel.predictive p k) z = mean p (transmittedTrait k z) := by
  unfold mean transmittedTrait
  simp_rw [FiniteKernel.predictive_mass, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro x _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro y _
  ring

/-- Total covariance for the output of an imported finite kernel. The first
term averages within-row covariance. The second compares row-conditional means. -/
theorem covariance_predictive_decomposition (p : FiniteLaw α) (k : FiniteKernel α β)
    (z t : β → ℝ) :
    covariance (FiniteKernel.predictive p k) z t =
      mean p (fun x => covariance (k.row x) z t) +
        covariance p (transmittedTrait k z) (transmittedTrait k t) := by
  have hrow : ∀ x, covariance (k.row x) z t =
      transmittedTrait k (fun y => z y * t y) x -
        transmittedTrait k z x * transmittedTrait k t x := by
    intro x
    rfl
  simp_rw [hrow]
  rw [mean_sub]
  simp only [covariance, kernel_mean]
  ring

/-- For a nonempty census, a common same-draw covariance and zero cross-draw
covariance give inverse-census scaling. The batch law need not be independent
when the stated second-moment conditions hold. -/
theorem sample_average_covariance {ι : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    (batch : FiniteLaw (ι → β)) (z t : β → ℝ) (singleDrawCovariance : ℝ)
    (hpair : ∀ i j, covariance batch (fun sample => z (sample i))
        (fun sample => t (sample j)) =
      if i = j then singleDrawCovariance else 0) :
    covariance batch (fun sample => (Fintype.card ι : ℝ)⁻¹ * ∑ i, z (sample i))
        (fun sample => (Fintype.card ι : ℝ)⁻¹ * ∑ i, t (sample i)) =
      singleDrawCovariance / (Fintype.card ι : ℝ) := by
  classical
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hsecond : ∀ i, covariance batch (fun sample => z (sample i))
      (fun sample => ∑ j, t (sample j)) = singleDrawCovariance := by
    intro i
    rw [covariance_symm, covariance_sum_left]
    simp_rw [covariance_symm batch (fun sample => t (sample _)), hpair]
    simp
  rw [covariance_scale_left, covariance_symm batch
    (fun sample => ∑ i, z (sample i)), covariance_scale_left,
    covariance_symm batch (fun sample => ∑ i, t (sample i)), covariance_sum_left]
  simp_rw [hsecond, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp

/-- The indicator of a type has mean equal to the type probability. -/
theorem indicator_mean [DecidableEq β] (p : FiniteLaw β) (chosen : β) :
    mean p (fun y => if y = chosen then (1 : ℝ) else 0) = p chosen := by
  simp only [mean, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- A one-draw type indicator contributes Bernoulli covariance q(1−q). -/
theorem indicator_covariance [DecidableEq β] (p : FiniteLaw β) (chosen : β) :
    covariance p (fun y => if y = chosen then (1 : ℝ) else 0)
        (fun y => if y = chosen then (1 : ℝ) else 0) = p chosen * (1 - p chosen) := by
  have hid : (fun y => (if y = chosen then (1 : ℝ) else 0) *
      (if y = chosen then 1 else 0)) = (fun y => if y = chosen then 1 else 0) := by
    funext y
    split <;> simp_all
  rw [covariance, hid, indicator_mean]
  ring

/-- Deterministic expectation: selection precedes normalized transmission. -/
noncomputable def selectionMutation (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    FiniteLaw β :=
  FiniteKernel.predictive (selection p w hw hmean) k

/-- Identity transmission recovers selection without mutation. -/
theorem selection_mutation_identity [DecidableEq α]
    (p : FiniteLaw α) (w : α → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    selectionMutation p w FiniteKernel.identity hw hmean =
      selection p w hw hmean := by
  exact FiniteKernel.predictive_identity (selection p w hw hmean)

/-- Descendant means are weighted conditional descendant trait expectations. -/
theorem selection_mutation_mean (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (z : β → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    mean (selectionMutation p w k hw hmean) z =
      mean p (fun x => w x * transmittedTrait k z x) / mean p w := by
  rw [selectionMutation, kernel_mean, selection_mean]

/-- Offspring heterogeneity decomposes under the selected ancestor law. This
is one-draw covariance, before any assumptions on census sampling. -/
theorem selection_mutation_covariance (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (z t : β → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    covariance (selectionMutation p w k hw hmean) z t =
      mean (selection p w hw hmean) (fun x => covariance (k.row x) z t) +
        covariance (selection p w hw hmean) (transmittedTrait k z) (transmittedTrait k t) := by
  exact covariance_predictive_decomposition (selection p w hw hmean) k z t

/-- Price accounting allows distinct parental and descendant trait carriers. -/
theorem selection_mutation_price_general (p : FiniteLaw α) (w z : α → ℝ)
    (k : FiniteKernel α β) (descendant : β → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    mean (selectionMutation p w k hw hmean) descendant - mean p z =
      covariance p w z / mean p w +
        mean p (fun x => w x * (transmittedTrait k descendant x - z x)) / mean p w := by
  rw [selectionMutation, kernel_mean]
  exact weighted_price p w z (transmittedTrait k descendant) hw hmean

/-- Price accounting after mutation, with an explicit transmission term. -/
theorem selection_mutation_price (p : FiniteLaw α) (w z : α → ℝ)
    (k : FiniteKernel α α)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    mean (selectionMutation p w k hw hmean) z - mean p z =
      covariance p w z / mean p w +
        mean p (fun x => w x * (transmittedTrait k z x - z x)) / mean p w := by
  rw [selectionMutation, kernel_mean]
  exact weighted_price p w z (transmittedTrait k z) hw hmean

/-- Mutation adds a term of unrestricted sign to the selection-only gain. -/
theorem selection_mutation_fitness_change (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α α)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    mean (selectionMutation p w k hw hmean) w - mean p w =
      variance p w / mean p w +
        mean p (fun x => w x * (transmittedTrait k w x - w x)) / mean p w := by
  rw [selection_mutation_price, variance_eq_covariance]

/-- Successive fixed reweightings multiply, provided the product has positive mean. -/
theorem selection_comp (p : FiniteLaw α) (w v : α → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hv : ∀ x, 0 ≤ v x)
    (hmean : 0 < mean p w) (hproduct : 0 < mean p (fun x => w x * v x)) :
    selection (selection p w hw hmean) v hv
        (by rw [selection_mean]; exact div_pos hproduct hmean) =
      selection p (fun x => w x * v x)
        (fun x => mul_nonneg (hw x) (hv x)) hproduct := by
  apply FiniteLaw.ext_mass
  funext x
  change (p x * w x / mean p w) * v x /
      mean (selection p w hw hmean) v =
    p x * (w x * v x) / mean p (fun x => w x * v x)
  rw [selection_mean]
  field_simp [ne_of_gt hmean, ne_of_gt hproduct]

/-- Two transmission stages act on observables in reverse chronological order. -/
theorem transmittedTrait_comp {γ : Type*} [Fintype γ]
    (earlier : FiniteKernel α β) (later : FiniteKernel β γ) (z : γ → ℝ) :
    transmittedTrait (FiniteKernel.comp later earlier) z =
      transmittedTrait earlier (transmittedTrait later z) := by
  funext x
  simp only [transmittedTrait, FiniteKernel.comp]
  simp_rw [Finset.sum_mul, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]

/-- Changing the evaluation function adds a distinct third term to fitness change.
Both evaluations must live on the same carrier; no sign is asserted for this term. -/
theorem selection_mutation_changed_evaluation (p : FiniteLaw α)
    (w changed : α → ℝ) (k : FiniteKernel α α)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    mean (selectionMutation p w k hw hmean) changed - mean p w =
      variance p w / mean p w +
        mean p (fun x => w x * (transmittedTrait k w x - w x)) / mean p w +
        mean (selectionMutation p w k hw hmean) (fun x => changed x - w x) := by
  have hevaluation :
      mean (selectionMutation p w k hw hmean) (fun x => changed x - w x) =
        mean (selectionMutation p w k hw hmean) changed -
          mean (selectionMutation p w k hw hmean) w := by
    simp only [mean, mul_sub, Finset.sum_sub_distrib]
  rw [hevaluation]
  linarith [selection_mutation_fitness_change p w k hw hmean]

/-- A nonnegative selection covariance and row-wise potential preservation
jointly suffice for a nondecreasing mean potential. -/
theorem selection_mutation_potential_nondecreasing (p : FiniteLaw α)
    (w z : α → ℝ) (k : FiniteKernel α α)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w)
    (hselection : 0 ≤ covariance p w z)
    (htransmission : ∀ x, z x ≤ transmittedTrait k z x) :
    mean p z ≤ mean (selectionMutation p w k hw hmean) z := by
  have hwithin : 0 ≤ mean p (fun x => w x * (transmittedTrait k z x - z x)) :=
    Finset.sum_nonneg fun x _ => mul_nonneg (p.nonneg x)
      (mul_nonneg (hw x) (sub_nonneg.mpr (htransmission x)))
  have hprice := selection_mutation_price p w z k hw hmean
  have hcovariance := div_nonneg hselection hmean.le
  have htransmitted := div_nonneg hwithin hmean.le
  linarith

/-- Retaining the ancestral coordinate preserves selection contrast through a
shared channel. Strictly positive reference atoms license the KL chain rule;
this is a joint-law identity, not a statement about the output marginal alone. -/
theorem selection_joint_information_preserved (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w)
    (hprior : ∀ x, 0 < p x) (hkernel : ∀ x y, 0 < k x y) :
    FiniteInformation.finiteKL (k.joint (selection p w hw hmean)) (k.joint p) =
      FiniteInformation.finiteKL (selection p w hw hmean) p := by
  rw [FiniteInformation.finiteKL_joint_chain_rule _ _ _ _ hprior hkernel]
  have hconditional :
      FiniteInformation.conditionalKL (selection p w hw hmean) k k = 0 := by
    simp only [FiniteInformation.conditionalKL,
      FiniteInformation.finiteKL_self, mul_zero, Finset.sum_const_zero]
  rw [hconditional, add_zero]


section TransmissionInformation

open FiniteInformation DecisionRisk

/-- Selection can remove ancestral support but cannot create it. -/
theorem selection_support (p : FiniteLaw α) (w : α → ℝ)
    (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    ∀ x, selection p w hw hmean x ≠ 0 → 0 < p x := by
  intro x hx
  exact lt_of_le_of_ne (p.nonneg x) (fun h => hx (by simp [selection, ← h]))

/-- Even for a sparse shared channel, retaining both coordinates preserves
all of the original contrast. No positivity outside the actual support is needed. -/
theorem selection_joint_sparse (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    finiteKL (k.joint (selection p w hw hmean)) (k.joint p) =
      finiteKL (selection p w hw hmean) p := by
  rw [DecisionRisk.finiteKL_joint_chain_of_relativeSupport _ _ _ _
    (selection_support p w hw hmean)
    (fun x _ y h => lt_of_le_of_ne (k.nonneg x y) h.symm)]
  simp [conditionalKL, finiteKL_self]

/-- The output-only loss is a conditional KL between ancestor posteriors.
No output of selected mass zero constrains either fallback law. -/
theorem transmission_loss (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w)
    (f g : β → FiniteLaw α) :
    let q := selection p w hw hmean
    finiteKL q p - finiteKL (k.predictive q) (k.predictive p) =
      conditionalKL (k.predictive q) (bayesReverse q k f) (bayesReverse p k g) :=
  DecisionRisk.finiteKL_gap_eq_posterior _ _ k (selection_support p w hw hmean) f g

/-- Contraction holds even when weights vanish on part of the prior. -/
theorem transmission_contracts (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    let q := selection p w hw hmean
    finiteKL (k.predictive q) (k.predictive p) ≤ finiteKL q p := by
  rw [← sub_nonneg, transmission_loss p w k hw hmean (fun _ => p) (fun _ => p)]
  exact conditionalKL_nonneg _ _ _

/-- Sufficiency is equality of the ancestral conditionals on occupied outputs. -/
theorem transmission_eq_iff_posterior (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w)
    (f g : β → FiniteLaw α) :
    let q := selection p w hw hmean
    finiteKL q p = finiteKL (k.predictive q) (k.predictive p) ↔
      ∀ y, 0 < k.predictive q y → (bayesReverse q k f).row y = (bayesReverse p k g).row y :=
  DecisionRisk.finiteKL_eq_iff_posterior _ _ k (selection_support p w hw hmean) f g

/-- The same reverse kernel must reproduce both probability laws. -/
theorem transmission_eq_iff_recovery (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    let q := selection p w hw hmean
    finiteKL q p = finiteKL (k.predictive q) (k.predictive p) ↔
      ∃ r : FiniteKernel β α, r.predictive (k.predictive q) = q ∧
        r.predictive (k.predictive p) = p :=
  DecisionRisk.finiteKL_eq_iff_common_reverse _ _ k (selection_support p w hw hmean)

/-- Equality holds precisely when one weight per output agrees with every
occupied ancestor capable of producing it. This includes stochastic overlap
and outputs produced only by ancestors of zero weight. -/
theorem transmission_eq_iff_weights (p : FiniteLaw α) (w : α → ℝ)
    (k : FiniteKernel α β) (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    let q := selection p w hw hmean
    finiteKL q p = finiteKL (k.predictive q) (k.predictive p) ↔
      ∃ v : β → ℝ, ∀ x y, p x ≠ 0 → k x y ≠ 0 → w x = v y := by
  intro q
  let f := fun _ : β => p
  rw [DecisionRisk.finiteKL_eq_iff_posterior q p k (selection_support p w hw hmean) f f]
  have selected (x : α) (y : β) :
      q x * k x y * mean p w = p x * k x y * w x := by
    change p x * w x / mean p w * k x y * mean p w = _
    field_simp
  constructor
  · intro h
    refine ⟨fun y => k.predictive q y * mean p w / k.predictive p y, ?_⟩
    intro x y hx hk
    have hp : k.predictive p y ≠ 0 := by
      intro hz
      have hh := bayesReverse_joint p k f y x
      rw [hz, zero_mul] at hh
      exact mul_ne_zero hx hk hh.symm
    have key : k.predictive q y * bayesReverse p k f y x = q x * k x y := by
      rw [← bayesReverse_joint q k f y x]
      rcases (k.predictive q).nonneg y |>.eq_or_lt with hy | hy
      · rw [← hy, zero_mul, zero_mul]
      rw [show bayesReverse q k f y x = bayesReverse p k f y x from
        congrFun (congrArg FiniteLaw.mass (h y hy)) x]
    apply (eq_div_iff hp).mpr
    apply mul_left_cancel₀ (mul_ne_zero hx hk)
    calc
      _ = q x * k x y * mean p w * k.predictive p y := by rw [selected]; ring
      _ = _ := by rw [← key, ← bayesReverse_joint p k f y x]; ring
  · rintro ⟨v, hv⟩ y hy
    have mass (x : α) : q x * k x y * mean p w = p x * k x y * v y := by
      rw [selected]
      by_cases hx : p x = 0
      · simp [hx]
      by_cases hk : k x y = 0
      · simp [hk]
      rw [hv x y hx hk]
    have total : k.predictive q y * mean p w = k.predictive p y * v y := by
      rw [FiniteKernel.predictive_mass, FiniteKernel.predictive_mass,
        Finset.sum_mul, Finset.sum_mul]
      exact Finset.sum_congr rfl fun x _ => mass x
    apply FiniteLaw.ext_mass
    funext x
    change bayesReverse q k f y x = bayesReverse p k f y x
    apply mul_left_cancel₀ (mul_pos hy hmean).ne'
    calc
      _ = q x * k x y * mean p w := by rw [← bayesReverse_joint q k f y x]; ring
      _ = _ := by rw [mass, total, ← bayesReverse_joint p k f y x]; ring

end TransmissionInformation


section ActiveInferenceBridge

variable {Policy State Outcome Action : Type*}
  [Fintype Policy] [Fintype State] [Fintype Outcome]

/-- Likelihood selection of the model-predicted state law attains the actual
upstream posterior-form VFE bound. This uses upstream totalized finite KL. -/
theorem likelihood_selection_attains_vfe
    (model : ActiveInference.GenerativeModel Policy State Outcome)
    (policy : Policy) (outcome : Outcome)
    (hevidence : 0 < ActiveInference.predictedOutcome model policy outcome) :
    ActiveInference.variationalFreeEnergy model policy outcome hevidence
        (selection (ActiveInference.predictedState model policy)
          (fun state => model.likelihood state outcome)
          (fun state => model.likelihood.nonneg state outcome) hevidence) =
      ActiveInference.outcomeSurprisal model policy outcome := by
  have hselected :
      selection (ActiveInference.predictedState model policy)
        (fun state => model.likelihood state outcome)
        (fun state => model.likelihood.nonneg state outcome) hevidence =
      ActiveInference.posteriorState model policy outcome hevidence :=
    selection_eq_posterior (ActiveInference.predictedState model policy)
      model.likelihood outcome hevidence
  calc
    _ = ActiveInference.variationalFreeEnergy model policy outcome hevidence
        (ActiveInference.posteriorState model policy outcome hevidence) :=
      congrArg (ActiveInference.variationalFreeEnergy model policy outcome hevidence) hselected
    _ = _ := ActiveInference.variationalFreeEnergy_posterior model policy outcome hevidence

/-- Attaining that VFE bound uniquely identifies the likelihood-selected law,
including sparse posteriors under the upstream finite-KL convention. -/
theorem likelihood_selection_unique_vfe
    (model : ActiveInference.GenerativeModel Policy State Outcome)
    (policy : Policy) (outcome : Outcome)
    (hevidence : 0 < ActiveInference.predictedOutcome model policy outcome)
    (recognition : FiniteLaw State) :
    ActiveInference.variationalFreeEnergy model policy outcome hevidence recognition =
        ActiveInference.outcomeSurprisal model policy outcome ↔
      recognition = selection (ActiveInference.predictedState model policy)
        (fun state => model.likelihood state outcome)
        (fun state => model.likelihood.nonneg state outcome) hevidence := by
  have hselected :
      selection (ActiveInference.predictedState model policy)
        (fun state => model.likelihood state outcome)
        (fun state => model.likelihood.nonneg state outcome) hevidence =
      ActiveInference.posteriorState model policy outcome hevidence :=
    selection_eq_posterior (ActiveInference.predictedState model policy)
      model.likelihood outcome hevidence
  have hunique := ActiveInference.variationalFreeEnergy_eq_surprisal_iff
    model policy outcome hevidence recognition
  constructor
  · intro hattains
    exact (hunique.mp hattains).trans hselected.symm
  · intro hrecognition
    exact hunique.mpr (hrecognition.trans hselected)

/-- The support-licensed upstream policy posterior is precisely reweighting of
the policy prior by the defined EFE score. These weights are not reproductive output. -/
theorem policy_posterior_eq_selection (precision : ℝ)
    (model : ActiveInference.GenerativeModel Policy State Outcome)
    (support : ActiveInference.FullSupport model) :
    ActiveInference.policyPosterior precision model support =
      selection model.policyPrior
        (fun policy => Real.exp (-precision * ActiveInference.expectedFreeEnergy model policy))
        (fun _ => Real.exp_nonneg _)
        (by exact ActiveInference.policyPartition_pos precision model) := by
  apply FiniteLaw.ext_mass
  rfl

/-- Expected external output over the upstream infer-select-act joint factors
through its actual policy posterior and action-consistent predicted states.
The separately supplied output map does not turn EFE into reproductive fitness. -/
theorem infer_select_act_expected_output [Fintype Action] [DecidableEq Action]
    (precision : ℝ) (model : ActiveInference.GenerativeModel Policy State Outcome)
    (support : ActiveInference.FullSupport model)
    (interface : ActiveInference.ActionInterface model Action)
    (output : Action → State → ℝ) :
    mean (ActiveInference.inferSelectActJoint precision model support interface)
        (fun result => output result.2.1 result.2.2) =
      mean (ActiveInference.policyPosterior precision model support)
        (fun policy => mean (ActiveInference.predictedState model policy)
          (output (interface.policyToAction policy))) := by
  classical
  unfold mean
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro policy _
  rw [Fintype.sum_prod_type]
  simp_rw [ActiveInference.inferSelectActJoint_factorization]
  simp only [mul_ite, mul_zero, ite_mul, zero_mul]
  rw [Finset.sum_comm]
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro state _
  ring

/-- Reproductive weight from a carrier's model-predictive action and state law.
The output map is supplied separately from the model's outcome preferences. -/
noncomputable def modelOutput [Fintype Action] [DecidableEq Action]
    (precision : ℝ) (model : ActiveInference.GenerativeModel Policy State Outcome)
    (support : ActiveInference.FullSupport model)
    (interface : ActiveInference.ActionInterface model Action)
    (output : Action → State → ℝ) : ℝ :=
  mean (ActiveInference.inferSelectActJoint precision model support interface)
    (fun event => output event.2.1 event.2.2)

/-- Lift an externally specified action–state output law to the upstream
infer-select-act carrier by discarding the policy coordinate. -/
def liftActionStateOutput {Output : Type*} [Fintype Action] [Fintype Output]
    (output : FiniteKernel (Action × State) Output) :
    FiniteKernel (Policy × (Action × State)) Output where
  mass event y := output event.2 y
  nonneg event y := output.nonneg event.2 y
  sum_one event := output.sum_one event.2

/-- A stochastic output kernel gives the same arithmetic expectation as the
conditional output means in `modelOutput`. The kernel is an external input. -/
theorem infer_select_act_stochastic_output_mean {Output : Type*}
    [Fintype Action] [DecidableEq Action] [Fintype Output]
    (precision : ℝ) (model : ActiveInference.GenerativeModel Policy State Outcome)
    (support : ActiveInference.FullSupport model)
    (interface : ActiveInference.ActionInterface model Action)
    (output : FiniteKernel (Action × State) Output) (trait : Output → ℝ) :
    mean (FiniteKernel.predictive
      (ActiveInference.inferSelectActJoint precision model support interface)
      (liftActionStateOutput output)) trait =
      modelOutput precision model support interface
        (fun a s => mean (output.row (a, s)) trait) := by
  rw [kernel_mean]
  rfl

/-- A family of controller-predictive offspring laws supplies the weights for
rectangular Price accounting. Transmission is a separate finite kernel. -/
theorem infer_select_act_transmitted_price [Fintype Action] [DecidableEq Action]
    (p : FiniteLaw α) (precision : α → ℝ)
    (model : α → ActiveInference.GenerativeModel Policy State Outcome)
    (support : ∀ x, ActiveInference.FullSupport (model x))
    (interface : ∀ x, ActiveInference.ActionInterface (model x) Action)
    (output : α → Action → State → ℝ)
    (nonnegative : ∀ x a s, 0 ≤ output x a s)
    (positive : 0 < mean p (fun x =>
      modelOutput (precision x) (model x) (support x) (interface x) (output x)))
    (transmission : FiniteKernel α β) (parentTrait : α → ℝ) (offspringTrait : β → ℝ) :
    let w := fun x => modelOutput (precision x) (model x) (support x) (interface x) (output x)
    let hw : ∀ x, 0 ≤ w x := fun x =>
      Finset.sum_nonneg (fun event _ => mul_nonneg
        ((ActiveInference.inferSelectActJoint (precision x) (model x)
          (support x) (interface x)).nonneg event)
        (nonnegative x event.2.1 event.2.2))
    mean (selectionMutation p w transmission hw positive) offspringTrait - mean p parentTrait =
      covariance p w parentTrait / mean p w +
        mean p (fun x => w x * (transmittedTrait transmission offspringTrait x - parentTrait x)) /
          mean p w := by
  dsimp only
  exact selection_mutation_price_general p _ parentTrait transmission offspringTrait _ positive

end ActiveInferenceBridge

section CoarseLag

variable {ι κ τ : Type*}

/-- Composing two right-inverse lifts preserves the resolved coordinates. -/
theorem rg_composed_lift_resolves [Fintype ι] [Fintype κ] [DecidableEq κ] [DecidableEq τ]
    (C₁ : Matrix κ ι ℝ) (L₁ : Matrix ι κ ℝ)
    (C₂ : Matrix τ κ ℝ) (L₂ : Matrix κ τ ℝ)
    (h₁ : C₁ * L₁ = 1) (h₂ : C₂ * L₂ = 1) :
    (C₂ * C₁) * (L₁ * L₂) = 1 := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc C₁ L₁ L₂, h₁, Matrix.one_mul, h₂]

/-- The projection from a composed lift is absorbed by the intermediate projection
on either side, using only the first lift's right-inverse identity. -/
theorem rg_nested_projection_absorption [Fintype ι] [Fintype κ] [Fintype τ] [DecidableEq κ]
    (C₁ : Matrix κ ι ℝ) (L₁ : Matrix ι κ ℝ)
    (C₂ : Matrix τ κ ℝ) (L₂ : Matrix κ τ ℝ)
    (h₁ : C₁ * L₁ = 1) :
    (L₁ * C₁) * ((L₁ * L₂) * (C₂ * C₁)) = (L₁ * L₂) * (C₂ * C₁) ∧
    ((L₁ * L₂) * (C₂ * C₁)) * (L₁ * C₁) = (L₁ * L₂) * (C₂ * C₁) := by
  constructor
  · rw [Matrix.mul_assoc, ← Matrix.mul_assoc C₁ (L₁ * L₂),
      ← Matrix.mul_assoc C₁ L₁ L₂, h₁, Matrix.one_mul, ← Matrix.mul_assoc]
  · rw [Matrix.mul_assoc, Matrix.mul_assoc C₂ C₁,
      ← Matrix.mul_assoc C₁ L₁ C₁, h₁, Matrix.one_mul]

/-- The intermediate component discarded by the final lift factors through
the intermediate state space. -/
theorem rg_discarded_intermediate_factors [Fintype κ] [Fintype τ] [DecidableEq κ]
    (C₁ : Matrix κ ι ℝ) (L₁ : Matrix ι κ ℝ)
    (C₂ : Matrix τ κ ℝ) (L₂ : Matrix κ τ ℝ) :
    L₁ * C₁ - (L₁ * L₂) * (C₂ * C₁) =
      L₁ * (1 - L₂ * C₂) * C₁ := by
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.mul_assoc]

/-- Evolving through both lags differs from lifting again between lags by
the component discarded at the intermediate time. -/
theorem rg_two_lag_defect [Fintype ι] [Fintype κ] [DecidableEq ι]
    (C : Matrix κ ι ℝ) (L : Matrix ι κ ℝ)
    (U V : Matrix ι ι ℝ) :
    C * (U * V) * L - (C * U * L) * (C * V * L) =
      C * U * (1 - L * C) * V * L := by
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.mul_assoc]

/-- Splitting the final discarded component at an intermediate projection
allocates the two-lag residual to two additive signed contributions. -/
theorem rg_nested_two_lag_defect [Fintype ι] [Fintype κ] [DecidableEq ι]
    (C : Matrix κ ι ℝ) (L : Matrix ι κ ℝ)
    (U V P : Matrix ι ι ℝ) :
    C * (U * V) * L - (C * U * L) * (C * V * L) =
      C * U * (1 - P) * V * L + C * U * (P - L * C) * V * L := by
  rw [rg_two_lag_defect]
  have split : (1 : Matrix ι ι ℝ) - L * C = (1 - P) + (P - L * C) :=
    (sub_add_sub_cancel _ _ _).symm
  rw [split, Matrix.mul_add, Matrix.add_mul, Matrix.add_mul]

/-- A closed observed later lag eliminates the two-lag residual after
every earlier fine evolution, for a lift that resolves the input. -/
theorem rg_intertwining_lag_recovers [Fintype ι] [Fintype κ] [DecidableEq κ]
    (C : Matrix κ ι ℝ) (L : Matrix ι κ ℝ)
    (U V : Matrix ι ι ℝ) (Q : Matrix κ κ ℝ)
    (hCL : C * L = 1) (hU : C * U = Q * C) :
    C * (U * V) * L = (C * U * L) * (C * V * L) := by
  rw [← Matrix.mul_assoc C U V, hU]
  simp only [Matrix.mul_assoc, hCL, Matrix.mul_one]

end CoarseLag

section CoarseConditioning

variable [DecidableEq β]

/-- Prior-weighted mass of an observable in one fibre of a deterministic readout. -/
noncomputable def weightedFibre (p : FiniteLaw α) (w : α → ℝ)
    (label : α → β) (b : β) : ℝ :=
  ∑ x, if label x = b then p x * w x else 0

/-- Conditional mean weight on occupied blocks; zero is the null-block convention. -/
noncomputable def coarseWeight (p : FiniteLaw α) (w : α → ℝ)
    (label : α → β) (b : β) : ℝ :=
  weightedFibre p w label b / (p.map label) b

private theorem mass_le_own_fibre (p : FiniteLaw α) (label : α → β) (x : α) :
    p x ≤ p.map label (label x) := by
  rw [FiniteLaw.map_mass]
  have hnonneg : ∀ u : α, u ∈ Finset.univ →
      0 ≤ (if label u = label x then p u else 0) := by
    intro u _
    split <;> first | exact p.nonneg u | exact le_rfl
  calc
    p x = (if label x = label x then p x else 0) := by simp
    _ ≤ _ := Finset.single_le_sum hnonneg (Finset.mem_univ x)

/-- Multiplication by the coarse prior recovers the fibre numerator, even on a null block. -/
theorem coarseWeight_mul_prior (p : FiniteLaw α) (w : α → ℝ)
    (label : α → β) (b : β) :
    (p.map label) b * coarseWeight p w label b = weightedFibre p w label b := by
  by_cases hb : (p.map label) b = 0
  · rw [hb, zero_mul]
    unfold weightedFibre
    symm
    apply Finset.sum_eq_zero
    intro x _
    by_cases hx : label x = b
    · have hmass := mass_le_own_fibre p label x
      rw [hx, hb] at hmass
      have hpx : p x = 0 := le_antisymm hmass (p.nonneg x)
      simp [hx, hpx]
    · simp [hx]
  · unfold coarseWeight
    field_simp

/-- Summing the disjoint fibre numerators gives the fine mean. -/
theorem sum_weightedFibre (p : FiniteLaw α) (w : α → ℝ) (label : α → β) :
    (∑ b, weightedFibre p w label b) = mean p w := by
  unfold weightedFibre mean
  rw [Finset.sum_comm]
  simp

/-- The coarse prior and its conditional mean weights preserve the fine normalizer. -/
theorem mean_coarseWeight (p : FiniteLaw α) (w : α → ℝ) (label : α → β) :
    mean (p.map label) (coarseWeight p w label) = mean p w := by
  simp only [mean, coarseWeight_mul_prior]
  exact sum_weightedFibre p w label

/-- Conditional mean weights inherit nonnegativity. -/
theorem coarseWeight_nonnegative (p : FiniteLaw α) (w : α → ℝ)
    (label : α → β) (hw : ∀ x, 0 ≤ w x) (b : β) :
    0 ≤ coarseWeight p w label b := by
  apply div_nonneg _ ((p.map label).nonneg b)
  apply Finset.sum_nonneg
  intro x _
  split <;> first | exact mul_nonneg (p.nonneg x) (hw x) | exact le_rfl

/-- Selection and deterministic readout commute with prior-conditional coarse weights. -/
theorem map_selection_coarseWeight (p : FiniteLaw α) (w : α → ℝ)
    (label : α → β) (hw : ∀ x, 0 ≤ w x) (hmean : 0 < mean p w) :
    (selection p w hw hmean).map label =
      selection (p.map label) (coarseWeight p w label)
        (coarseWeight_nonnegative p w label hw)
        (by rw [mean_coarseWeight]; exact hmean) := by
  apply FiniteLaw.ext_mass
  funext b
  change (∑ x, if label x = b then p x * w x / mean p w else 0) =
    (p.map label) b * coarseWeight p w label b /
      mean (p.map label) (coarseWeight p w label)
  rw [mean_coarseWeight, coarseWeight_mul_prior, weightedFibre, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro x _
  by_cases hx : label x = b <;> simp [hx]

/-- If weights factor through the label, the occupied blocks use those same weights. -/
theorem coarseWeight_of_pullback (p : FiniteLaw α) (w : α → ℝ)
    (label : α → β) (v : β → ℝ) (h : ∀ x, w x = v (label x))
    (b : β) (hb : (p.map label) b ≠ 0) : coarseWeight p w label b = v b := by
  have fibre : weightedFibre p w label b = (p.map label) b * v b := by
    rw [weightedFibre, FiniteLaw.map_mass, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro x _
    by_cases hx : label x = b <;> simp [h, hx]
  rw [coarseWeight, fibre]
  field_simp

/-- A single coarse weight function works under all priors exactly when the
fine weight is constant on each represented fibre. Unused labels impose no restriction. -/
theorem coarseWeight_prior_independent_iff [DecidableEq α]
    (w : α → ℝ) (label : α → β) (v : β → ℝ) :
    (∀ (p : FiniteLaw α) (b : β), (p.map label) b ≠ 0 →
      coarseWeight p w label b = v b) ↔ ∀ x, w x = v (label x) := by
  constructor
  · intro independent x
    have hp : (FiniteLaw.pointMass x).map label (label x) = 1 := by
      rw [FiniteLaw.map_mass, Finset.sum_eq_single x]
      · simp [FiniteLaw.pointMass]
      · intro u _ hux
        simp [FiniteLaw.pointMass, hux]
      · simp
    have hw : weightedFibre (FiniteLaw.pointMass x) w label (label x) = w x := by
      unfold weightedFibre
      rw [Finset.sum_eq_single x]
      · simp [FiniteLaw.pointMass]
      · intro u _ hux
        simp [FiniteLaw.pointMass, hux]
      · simp
    have hcoarse := independent (FiniteLaw.pointMass x) (label x)
      (by rw [hp]; exact one_ne_zero)
    simpa only [coarseWeight, hp, hw, div_one] using hcoarse
  · intro h p b hb
    exact coarseWeight_of_pullback p w label v h b hb

private theorem weightedFibre_composition_sum {γ : Type*} [Fintype γ] [DecidableEq γ]
    (p : FiniteLaw α) (w : α → ℝ) (label : α → β) (next : β → γ) (c : γ) :
    (∑ b, if next b = c then weightedFibre p w label b else 0) =
      weightedFibre p w (next ∘ label) c := by
  calc
    _ = ∑ b, ∑ x, if next b = c then (if label x = b then p x * w x else 0) else 0 := by
      apply Finset.sum_congr rfl
      intro b _
      by_cases hb : next b = c <;> simp [weightedFibre, hb]
    _ = ∑ x, ∑ b, if next b = c then (if label x = b then p x * w x else 0) else 0 :=
      Finset.sum_comm
    _ = weightedFibre p w (next ∘ label) c := by
      unfold weightedFibre
      apply Finset.sum_congr rfl
      intro x _
      calc
        _ = ∑ b, if label x = b then (if next (label x) = c then p x * w x else 0) else 0 := by
          apply Finset.sum_congr rfl
          intro b _
          by_cases hb : label x = b
          · subst b
            simp
          · simp [hb]
        _ = _ := by simp

/-- Conditional weights compose along nested deterministic readouts using the
intermediate prior pushforward. The null-block convention is consistent at both levels. -/
theorem coarseWeight_comp {γ : Type*} [Fintype γ] [DecidableEq γ]
    (p : FiniteLaw α) (w : α → ℝ) (label : α → β) (next : β → γ) (c : γ) :
    coarseWeight (p.map label) (coarseWeight p w label) next c =
      coarseWeight p w (next ∘ label) c := by
  have hprior : ((p.map label).map next) c = (p.map (next ∘ label)) c := by
    calc
      _ = ∑ b, if next b = c then weightedFibre p (fun _ => 1) label b else 0 := by
        simp [FiniteLaw.map_mass, weightedFibre]
      _ = _ := by rw [weightedFibre_composition_sum]; simp [weightedFibre, FiniteLaw.map_mass]
  change weightedFibre (p.map label) (coarseWeight p w label) next c / ((p.map label).map next) c =
    weightedFibre p w (next ∘ label) c / (p.map (next ∘ label)) c
  rw [hprior]
  apply congrArg (fun z => z / (p.map (next ∘ label)) c)
  rw [weightedFibre]
  simp only [coarseWeight_mul_prior]
  exact weightedFibre_composition_sum p w label next c

variable {Obs : Type*} [Fintype Obs]

/-- Effective observation channel at this prior. Null rows admit any output law. -/
noncomputable def coarseObservation (p : FiniteLaw α) (label : α → β)
    (k : FiniteKernel α Obs) (fallback : FiniteLaw Obs) : FiniteKernel β Obs where
  mass b o := if (p.map label) b = 0 then fallback o
    else coarseWeight p (fun x => k x o) label b
  nonneg b o := by
    split
    · exact fallback.nonneg o
    · exact coarseWeight_nonnegative p (fun x => k x o) label (fun x => k.nonneg x o) b
  sum_one b := by
    by_cases hb : (p.map label) b = 0
    · simpa only [ite_eq_left hb] using fallback.sum_one
    · simp only [ite_eq_right hb, coarseWeight, ← Finset.sum_div]
      have hsum : (∑ o, weightedFibre p (fun x => k x o) label b) = (p.map label) b := by
        rw [FiniteLaw.map_mass]
        unfold weightedFibre
        rw [Finset.sum_comm]
        apply Finset.sum_congr rfl
        intro x _
        by_cases hx : label x = b
        · simp only [ite_eq_left hx, ← Finset.mul_sum, k.sum_one, mul_one]
        · simp [hx]
      rw [hsum, div_self hb]

private theorem coarseObservation_mul_prior (p : FiniteLaw α) (label : α → β)
    (k : FiniteKernel α Obs) (fallback : FiniteLaw Obs) (b : β) (o : Obs) :
    (p.map label) b * coarseObservation p label k fallback b o =
      weightedFibre p (fun x => k x o) label b := by
  change (p.map label) b * (if (p.map label) b = 0 then fallback o
    else coarseWeight p (fun x => k x o) label b) = _
  have hprior := coarseWeight_mul_prior p (fun x => k x o) label b
  by_cases hb : (p.map label) b = 0
  · simpa only [ite_eq_left hb, hb, zero_mul] using hprior
  · simpa only [ite_eq_right hb] using hprior

/-- Prior-conditional emission averaging preserves the whole evidence law. -/
theorem coarseObservation_predictive (p : FiniteLaw α) (label : α → β)
    (k : FiniteKernel α Obs) (fallback : FiniteLaw Obs) :
    FiniteKernel.predictive (p.map label) (coarseObservation p label k fallback) =
      FiniteKernel.predictive p k := by
  apply FiniteLaw.ext_mass
  funext o
  change (∑ b, (p.map label) b * coarseObservation p label k fallback b o) =
    mean p (fun x => k x o)
  simp only [coarseObservation_mul_prior, sum_weightedFibre]

/-- Coarse Bayes with the effective emission equals the readout of the fine posterior. -/
theorem map_posterior_coarseObservation (p : FiniteLaw α) (label : α → β)
    (k : FiniteKernel α Obs) (fallback : FiniteLaw Obs) (o : Obs)
    (ho : 0 < FiniteKernel.predictive p k o) :
    (FiniteKernel.posterior p k o ho).map label =
      FiniteKernel.posterior (p.map label) (coarseObservation p label k fallback) o
        (by rw [coarseObservation_predictive]; exact ho) := by
  apply FiniteLaw.ext_mass
  funext b
  change (∑ x, if label x = b then p x * k x o / FiniteKernel.predictive p k o else 0) =
    (p.map label) b * coarseObservation p label k fallback b o /
      FiniteKernel.predictive (p.map label) (coarseObservation p label k fallback) o
  rw [coarseObservation_predictive, coarseObservation_mul_prior, weightedFibre, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro x _
  by_cases hx : label x = b <;> simp [hx]

end CoarseConditioning

section PartitionInformation

open FEP.FiniteInformation

/-- An observable of the coarse label has the same expectation before and after mapping. -/
theorem mean_map_pullback [DecidableEq β] (p : FiniteLaw α)
    (label : α → β) (observable : β → ℝ) :
    mean (p.map label) observable = mean p (fun x => observable (label x)) := by
  classical
  unfold mean
  simp only [FiniteLaw.map_mass, Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro x _
  simp [ite_mul, eq_comm]

/-- The existing full-reference-support KL formula is an expectation of log ratios. -/
theorem finiteKL_eq_mean_log_ratio (p q : FiniteLaw α) (hq : ∀ x, 0 < q x) :
    finiteKL p q = mean p (fun x => Real.log (p x) - Real.log (q x)) := by
  rw [finiteKL_eq_crossEntropy_sub_entropy p q hq]
  simp only [crossEntropy, entropy, mean, Real.negMulLog_eq_neg, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro x _
  ring

/-- A reference conditional lift preserves the coarse law and leaves the
unresolved part of the divergence in the fine law. Coarse blocks have positive
mass under both laws here, and the reference has positive fine-state mass. -/
theorem finiteKL_partition_reference_lift [DecidableEq β] (label : α → β)
    (p q lifted : FiniteLaw α) (hq : ∀ x, 0 < q x)
    (hpBlock : ∀ y, 0 < p.map label y) (hqBlock : ∀ y, 0 < q.map label y)
    (hLift : ∀ x, lifted x = q x * p.map label (label x) / q.map label (label x)) :
    finiteKL p q = finiteKL (p.map label) (q.map label) + finiteKL p lifted := by
  have hLiftPositive : ∀ x, 0 < lifted x := by
    intro x
    rw [hLift]
    exact div_pos (mul_pos (hq x) (hpBlock (label x))) (hqBlock (label x))
  rw [finiteKL_eq_mean_log_ratio p q hq,
    finiteKL_eq_mean_log_ratio (p.map label) (q.map label) hqBlock,
    finiteKL_eq_mean_log_ratio p lifted hLiftPositive, mean_map_pullback,
    ← mean_add]
  apply congrArg (mean p)
  funext x
  rw [hLift x, Real.log_div (ne_of_gt (mul_pos (hq x) (hpBlock (label x))))
    (ne_of_gt (hqBlock (label x))),
    Real.log_mul (ne_of_gt (hq x)) (ne_of_gt (hpBlock (label x)))]
  ring

/-- When the coarse model retains the same evidence, the fine-to-coarse
variational gap is the KL divergence to the posterior conditional lift. -/
theorem coarse_vfe_reference_lift_gap [DecidableEq β] (label : α → β)
    (p posterior lifted : FiniteLaw α) (evidence : ℝ)
    (hposterior : ∀ x, 0 < posterior x)
    (hpBlock : ∀ y, 0 < p.map label y)
    (hposteriorBlock : ∀ y, 0 < posterior.map label y)
    (hLift : ∀ x, lifted x =
      posterior x * p.map label (label x) / posterior.map label (label x)) :
    (finiteKL p posterior - Real.log evidence) -
      (finiteKL (p.map label) (posterior.map label) - Real.log evidence) =
      finiteKL p lifted := by
  linarith [finiteKL_partition_reference_lift label p posterior lifted
    hposterior hpBlock hposteriorBlock hLift]

/-- Differences of two partition splits give the exact change in coarse KL. -/
theorem rg_coarse_KL_change
    (fineStart fineEnd coarseStart coarseEnd hiddenStart hiddenEnd : ℝ)
    (startSplit : fineStart = coarseStart + hiddenStart)
    (endSplit : fineEnd = coarseEnd + hiddenEnd) :
    coarseEnd - coarseStart = (hiddenStart - hiddenEnd) - (fineStart - fineEnd) := by
  linarith

/-- Coarse KL grows exactly when loss of the hidden term exceeds
contraction of the fine term. -/
theorem rg_coarse_KL_increases_iff
    (fineStart fineEnd coarseStart coarseEnd hiddenStart hiddenEnd : ℝ)
    (startSplit : fineStart = coarseStart + hiddenStart)
    (endSplit : fineEnd = coarseEnd + hiddenEnd) :
    coarseStart < coarseEnd ↔ fineStart - fineEnd < hiddenStart - hiddenEnd := by
  have changeIdentity := rg_coarse_KL_change fineStart fineEnd coarseStart coarseEnd
    hiddenStart hiddenEnd startSplit endSplit
  constructor <;> intro h <;> linarith

/-- With no hidden initial term, fine contraction and nonnegative final
hidden information imply coarse contraction. -/
theorem rg_coarse_KL_contraction_from_reference_lift
    (fineStart fineEnd coarseStart coarseEnd hiddenEnd : ℝ)
    (startSplit : fineStart = coarseStart)
    (endSplit : fineEnd = coarseEnd + hiddenEnd)
    (fineContracts : fineEnd ≤ fineStart) (hiddenNonnegative : 0 ≤ hiddenEnd) :
    coarseEnd ≤ coarseStart := by
  linarith

end PartitionInformation

section SurvivalConditioning

variable {γ : Type*} [Fintype γ]

/-- Backward propagation of a nonnegative terminal weight is nonnegative. -/
theorem transmittedTrait_nonnegative (k : FiniteKernel α β) (w : β → ℝ)
    (hw : ∀ y, 0 ≤ w y) (x : α) : 0 ≤ transmittedTrait k w x :=
  Finset.sum_nonneg (fun y _ => mul_nonneg (k.nonneg x y) (hw y))

/-- An endpoint-weighted transition row. A zero-weight row is never reached
under the correspondingly reweighted source law and can use any fallback. -/
noncomputable def doobKernel (k : FiniteKernel α β) (w : β → ℝ)
    (hw : ∀ y, 0 ≤ w y) (fallback : FiniteLaw β) : FiniteKernel α β where
  mass x y := if hx : 0 < transmittedTrait k w x then
    selection (k.row x) w hw hx y
    else fallback y
  nonneg x y := by
    split
    · exact (selection (k.row x) w hw _).nonneg y
    · exact fallback.nonneg y
  sum_one x := by
    by_cases hx : 0 < transmittedTrait k w x
    · simpa only [dite_eq_left hx] using (selection (k.row x) w hw hx).sum_one
    · simpa only [dite_eq_right hx] using fallback.sum_one

/-- Before normalization, multiplying the conditioned row by its endpoint
weight recovers the original weighted transition, including null rows. -/
theorem doobKernel_mul_weight (k : FiniteKernel α β) (w : β → ℝ)
    (hw : ∀ y, 0 ≤ w y) (fallback : FiniteLaw β) (x : α) (y : β) :
    transmittedTrait k w x * doobKernel k w hw fallback x y = k x y * w y := by
  change transmittedTrait k w x *
    (if hx : 0 < transmittedTrait k w x then selection (k.row x) w hw hx y
      else fallback y) = _
  by_cases hx : 0 < transmittedTrait k w x
  · rw [dite_eq_left hx]
    change transmittedTrait k w x * (k x y * w y / transmittedTrait k w x) = _
    field_simp
  · rw [dite_eq_right hx]
    have hzero : transmittedTrait k w x = 0 :=
      le_antisymm (le_of_not_gt hx) (transmittedTrait_nonnegative k w hw x)
    have hterm : k x y * w y ≤ transmittedTrait k w x :=
      Finset.single_le_sum (fun z _ => mul_nonneg (k.nonneg x z) (hw z))
        (Finset.mem_univ y)
    rw [hzero] at hterm
    rw [hzero, zero_mul, le_antisymm hterm (mul_nonneg (k.nonneg x y) (hw y))]

/-- The endpoint mean under the joint equals the mean propagated backward to the source. -/
theorem mean_joint_endpoint_weight (p : FiniteLaw α) (k : FiniteKernel α β)
    (w : β → ℝ) :
    mean (FiniteKernel.joint p k) (fun xy => w xy.2) = mean p (transmittedTrait k w) := by
  exact FEP.TemporalInference.terminalTiltJoint_normalizer p k w

/-- Finite-horizon endpoint conditioning tilts the source and the transition.
The joint is unchanged by any choice of fallback for a null row. -/
theorem joint_doob_eq_selection (p : FiniteLaw α) (k : FiniteKernel α β)
    (w : β → ℝ) (hw : ∀ y, 0 ≤ w y) (fallback : FiniteLaw β)
    (h : 0 < mean p (transmittedTrait k w)) :
    FiniteKernel.joint (selection p (transmittedTrait k w)
      (transmittedTrait_nonnegative k w hw) h) (doobKernel k w hw fallback) =
    selection (FiniteKernel.joint p k) (fun xy : α × β => w xy.2) (fun xy => hw xy.2)
      (by rw [mean_joint_endpoint_weight]; exact h) := by
  exact FEP.TemporalInference.terminalTiltJoint_eq_smoothing p k w hw h fallback

/-- Advance a backward-tilted prior with the Doob kernel to get the
endpoint-weighted ordinary prediction. -/
theorem predictive_doob_eq_selection (p : FiniteLaw α) (k : FiniteKernel α β)
    (w : β → ℝ) (hw : ∀ y, 0 ≤ w y) (fallback : FiniteLaw β)
    (h : 0 < mean p (transmittedTrait k w)) :
    FiniteKernel.predictive (selection p (transmittedTrait k w)
      (transmittedTrait_nonnegative k w hw) h) (doobKernel k w hw fallback) =
    selection (FiniteKernel.predictive p k) w hw (by rw [kernel_mean]; exact h) := by
  apply FiniteLaw.ext_mass
  funext y
  change (∑ x, (p x * transmittedTrait k w x / mean p (transmittedTrait k w)) *
      doobKernel k w hw fallback x y) =
    FiniteKernel.predictive p k y * w y / mean (FiniteKernel.predictive p k) w
  rw [kernel_mean, FiniteKernel.predictive_mass, Finset.sum_mul, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro x _
  rw [div_mul_eq_mul_div, mul_assoc, doobKernel_mul_weight, ← mul_assoc]

/-- A binary observation channel for a stochastic survival assay. -/
noncomputable def survivalObservation (w : α → ℝ) (hw : ∀ x, 0 ≤ w x)
    (hle : ∀ x, w x ≤ 1) : FiniteKernel α Bool where
  mass x alive := if alive then w x else 1 - w x
  nonneg x alive := by cases alive <;> simp [hw, sub_nonneg.mpr (hle x)]
  sum_one x := by rw [Fintype.sum_bool]; simp

/-- The survival evidence is the predicted terminal mean of the survival assay. -/
theorem survival_evidence_eq_backward_mean (p : FiniteLaw α) (k : FiniteKernel α β)
    (w : β → ℝ) (hw : ∀ y, 0 ≤ w y) (hle : ∀ y, w y ≤ 1) :
    FiniteKernel.predictive (FiniteKernel.predictive p k) (survivalObservation w hw hle)
      true = mean p (transmittedTrait k w) := by
  rw [← kernel_mean]
  rfl

/-- The terminal prediction from the survival-conditioned process equals the
imported Bayesian posterior of the declared survival observation. -/
theorem predictive_doob_eq_survival_posterior (p : FiniteLaw α) (k : FiniteKernel α β)
    (w : β → ℝ) (hw : ∀ y, 0 ≤ w y) (hle : ∀ y, w y ≤ 1) (fallback : FiniteLaw β)
    (h : 0 < mean p (transmittedTrait k w)) :
    FiniteKernel.predictive (selection p (transmittedTrait k w)
      (transmittedTrait_nonnegative k w hw) h) (doobKernel k w hw fallback) =
    FiniteKernel.posterior (FiniteKernel.predictive p k) (survivalObservation w hw hle) true
      (by rw [survival_evidence_eq_backward_mean]; exact h) := by
  rw [predictive_doob_eq_selection]
  exact selection_eq_posterior _ (survivalObservation w hw hle) true
    (by rw [survival_evidence_eq_backward_mean]; exact h)

/-- The first transition uses the backward weight of the second. The weights
telescope along each path, including paths through a null intermediate row. -/
theorem doobKernel_two_step_weight (earlier : FiniteKernel α β)
    (later : FiniteKernel β γ) (w : γ → ℝ) (hw : ∀ z, 0 ≤ w z)
    (middleFallback : FiniteLaw β) (endFallback : FiniteLaw γ)
    (x : α) (y : β) (z : γ) :
    transmittedTrait earlier (transmittedTrait later w) x *
      doobKernel earlier (transmittedTrait later w) (transmittedTrait_nonnegative later w hw)
        middleFallback x y * doobKernel later w hw endFallback y z =
    earlier x y * later y z * w z := by
  rw [doobKernel_mul_weight, mul_assoc, doobKernel_mul_weight, ← mul_assoc]

/-- On a source row with positive endpoint weight, the two conditioned transitions
compose to the directly conditioned composite transition. No intermediate row need
have positive weight unless it is reached under the conditioning event. -/
theorem doobKernel_comp_of_positive (earlier : FiniteKernel α β)
    (later : FiniteKernel β γ) (w : γ → ℝ) (hw : ∀ z, 0 ≤ w z)
    (middleFallback : FiniteLaw β) (endFallback : FiniteLaw γ) (x : α) (z : γ)
    (h : 0 < transmittedTrait earlier (transmittedTrait later w) x) :
    FiniteKernel.comp (doobKernel later w hw endFallback)
      (doobKernel earlier (transmittedTrait later w) (transmittedTrait_nonnegative later w hw)
        middleFallback) x z =
    doobKernel (FiniteKernel.comp later earlier) w hw endFallback x z := by
  apply mul_left_cancel₀ (ne_of_gt h)
  conv_rhs => rw [← transmittedTrait_comp earlier later w]
  rw [doobKernel_mul_weight]
  change transmittedTrait earlier (transmittedTrait later w) x *
      (∑ y, doobKernel earlier (transmittedTrait later w)
        (transmittedTrait_nonnegative later w hw) middleFallback x y *
        doobKernel later w hw endFallback y z) =
    (∑ y, earlier x y * later y z) * w z
  rw [Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro y _
  rw [← mul_assoc, doobKernel_two_step_weight]

/-- A rowwise coarse transition and fibre-constant endpoint weight preserve
Doob conditioning on rows with positive weight. The stated row condition is
an exact hypothesis on the original dynamics before survival selection. -/
theorem map_doobKernel_of_fibre_weight {δ : Type*} [Fintype δ] [DecidableEq δ]
    (fine : FiniteKernel α β) (coarse : FiniteKernel γ δ)
    (sourceLabel : α → γ) (targetLabel : β → δ) (w : δ → ℝ)
    (hw : ∀ b, 0 ≤ w b) (fineFallback : FiniteLaw β) (coarseFallback : FiniteLaw δ)
    (hmap : ∀ x, (fine.row x).map targetLabel = coarse.row (sourceLabel x))
    (x : α) (h : 0 < transmittedTrait fine (w ∘ targetLabel) x) :
    ((doobKernel fine (w ∘ targetLabel) (fun y => hw (targetLabel y)) fineFallback).row x).map
        targetLabel =
      (doobKernel coarse w hw coarseFallback).row (sourceLabel x) := by
  have hback : transmittedTrait coarse w (sourceLabel x) =
      transmittedTrait fine (w ∘ targetLabel) x := by
    change mean (coarse.row (sourceLabel x)) w = mean (fine.row x) (w ∘ targetLabel)
    rw [← hmap x, mean_map_pullback]
    rfl
  apply FiniteLaw.ext_mass
  funext b
  change (∑ y, if targetLabel y = b then
      doobKernel fine (w ∘ targetLabel) (fun y => hw (targetLabel y)) fineFallback x y else 0) =
    doobKernel coarse w hw coarseFallback (sourceLabel x) b
  apply mul_left_cancel₀ (ne_of_gt h)
  rw [← hback, doobKernel_mul_weight, Finset.mul_sum, hback]
  have hb := congrArg (fun law : FiniteLaw δ => law b) (hmap x)
  change (∑ y, if targetLabel y = b then fine x y else 0) = coarse (sourceLabel x) b at hb
  rw [← hb, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro y _
  by_cases hy : targetLabel y = b
  · simp only [ite_eq_left hy, doobKernel_mul_weight, Function.comp_apply]
    rw [hy]
  · simp [hy]


/-- Two time-inhomogeneous transitions retain the whole path, not only its endpoint. -/
noncomputable def pathJoint (p : FiniteLaw α) (earlier : FiniteKernel α β)
    (later : FiniteKernel β γ) : FiniteLaw (α × β × γ) where
  mass xyz := p xyz.1 * (earlier xyz.1 xyz.2.1 * later xyz.2.1 xyz.2.2)
  nonneg xyz := mul_nonneg (p.nonneg xyz.1)
    (mul_nonneg (earlier.nonneg xyz.1 xyz.2.1) (later.nonneg xyz.2.1 xyz.2.2))
  sum_one := by
    classical
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type, ← Finset.mul_sum, later.sum_one, mul_one,
      earlier.sum_one]
    simpa only [mul_one] using p.sum_one

/-- The endpoint mean on paths is the two-step backward message at the initial law. -/
theorem mean_pathJoint_endpoint_weight (p : FiniteLaw α) (earlier : FiniteKernel α β)
    (later : FiniteKernel β γ) (w : γ → ℝ) :
    mean (pathJoint p earlier later) (fun xyz => w xyz.2.2) =
      mean p (transmittedTrait earlier (transmittedTrait later w)) := by
  classical
  change (∑ xyz : α × β × γ,
    p xyz.1 * (earlier xyz.1 xyz.2.1 * later xyz.2.1 xyz.2.2) * w xyz.2.2) =
    ∑ x, p x * ∑ y, earlier x y * ∑ z, later y z * w z
  rw [Fintype.sum_prod_type]
  simp_rw [Fintype.sum_prod_type, Finset.mul_sum, mul_assoc]

/-- Initial backward tilt and the two successive Doob kernels give exactly
endpoint-selected paths, even through zero-message rows. -/
theorem joint_doob_two_step_eq_selection (p : FiniteLaw α) (earlier : FiniteKernel α β)
    (later : FiniteKernel β γ) (w : γ → ℝ) (hw : ∀ z, 0 ≤ w z)
    (middleFallback : FiniteLaw β) (endFallback : FiniteLaw γ)
    (h : 0 < mean p (transmittedTrait earlier (transmittedTrait later w))) :
    pathJoint (selection p (transmittedTrait earlier (transmittedTrait later w))
      (transmittedTrait_nonnegative earlier _ (transmittedTrait_nonnegative later w hw)) h)
      (doobKernel earlier (transmittedTrait later w) (transmittedTrait_nonnegative later w hw)
        middleFallback) (doobKernel later w hw endFallback) =
    selection (pathJoint p earlier later) (fun xyz => w xyz.2.2) (fun xyz => hw xyz.2.2)
      (by rw [mean_pathJoint_endpoint_weight]; exact h) := by
  exact FEP.TemporalInference.terminalTiltTwoStepPath_eq_smoothing
    p earlier later w hw h middleFallback endFallback

/-- Fallback choices at either time cannot alter any supported conditioned path. -/
theorem joint_doob_two_step_fallback_invariant (p : FiniteLaw α)
    (earlier : FiniteKernel α β) (later : FiniteKernel β γ) (w : γ → ℝ)
    (hw : ∀ z, 0 ≤ w z) (middleFallback₁ middleFallback₂ : FiniteLaw β)
    (endFallback₁ endFallback₂ : FiniteLaw γ)
    (h : 0 < mean p (transmittedTrait earlier (transmittedTrait later w))) :
    pathJoint (selection p (transmittedTrait earlier (transmittedTrait later w))
      (transmittedTrait_nonnegative earlier _ (transmittedTrait_nonnegative later w hw)) h)
      (doobKernel earlier (transmittedTrait later w) (transmittedTrait_nonnegative later w hw)
        middleFallback₁) (doobKernel later w hw endFallback₁) =
    pathJoint (selection p (transmittedTrait earlier (transmittedTrait later w))
      (transmittedTrait_nonnegative earlier _ (transmittedTrait_nonnegative later w hw)) h)
      (doobKernel earlier (transmittedTrait later w) (transmittedTrait_nonnegative later w hw)
        middleFallback₂) (doobKernel later w hw endFallback₂) := by
  exact FEP.TemporalInference.terminalTiltTwoStepPath_fallback_invariant
    p earlier later w hw h middleFallback₁ middleFallback₂ endFallback₁ endFallback₂

/-- A harmonic nonnegative endpoint weight yields the time-homogeneous Doob row. -/
theorem doobKernel_of_harmonic (k : FiniteKernel α α) (w : α → ℝ)
    (hw : ∀ y, 0 ≤ w y) (fallback : FiniteLaw α)
    (harmonic : transmittedTrait k w = w) (x y : α) (hx : 0 < w x) :
    doobKernel k w hw fallback x y = k x y * w y / w x := by
  have hpos : 0 < transmittedTrait k w x := by rw [harmonic]; exact hx
  change (if h : 0 < transmittedTrait k w x then selection (k.row x) w hw h y
    else fallback y) = _
  rw [dite_eq_left hpos]
  change k x y * w y / transmittedTrait k w x = _
  rw [harmonic]

/-- Two steps conditioned on the same harmonic weight compose on positive rows. -/
theorem doobKernel_comp_of_harmonic (k : FiniteKernel α α) (w : α → ℝ)
    (hw : ∀ y, 0 ≤ w y) (fallback : FiniteLaw α)
    (harmonic : transmittedTrait k w = w) (x z : α) (hx : 0 < w x) :
    FiniteKernel.comp (doobKernel k w hw fallback) (doobKernel k w hw fallback) x z =
      doobKernel (FiniteKernel.comp k k) w hw fallback x z := by
  have hpos : 0 < transmittedTrait k (transmittedTrait k w) x := by
    rw [harmonic, harmonic]; exact hx
  have composed := doobKernel_comp_of_positive k k w hw fallback fallback x z hpos
  simpa only [harmonic] using composed

/-- Preservation of unnormalized weighted block masses for every preparation
is equivalent to a finite rowwise test. Point masses prove necessity; linearity
proves sufficiency. This algebraic criterion even permits signed weights. -/
theorem weighted_block_preservation_iff_rowwise {δ : Type*} [Fintype δ]
    [DecidableEq γ] [DecidableEq δ] (fine : FiniteKernel α β)
    (sourceLabel : α → γ) (targetLabel : β → δ) (w : β → ℝ)
    (reduced : γ → δ → ℝ) :
    (∀ p : FiniteLaw α, ∀ d : δ,
      (∑ x, ∑ y, if targetLabel y = d then p x * fine x y * w y else 0) =
        ∑ c, (p.map sourceLabel) c * reduced c d) ↔
    (∀ x : α, ∀ d : δ,
      (∑ y, if targetLabel y = d then fine x y * w y else 0) =
        reduced (sourceLabel x) d) := by
  classical
  have mapped (p : FiniteLaw α) (d : δ) :
      (∑ c, (p.map sourceLabel) c * reduced c d) =
        ∑ x, p x * reduced (sourceLabel x) d :=
    mean_map_pullback p sourceLabel (fun c => reduced c d)
  simp_rw [mapped]
  have upstream := FEP.FiniteMarkovDynamics.weightedBlockMass_forall_laws_iff_rowwise
    fine w targetLabel sourceLabel reduced
  simpa only [FEP.FiniteMarkovDynamics.weightedBlockMass,
    FEP.FiniteMarkovDynamics.weightedBlockRow, FEP.FiniteMarkovDynamics.reducedWeightedBlockMass,
    Finset.mul_sum, mul_ite, mul_zero, mul_assoc] using upstream

/-- Equal conditional coarse observations need not preserve event evidence. -/
theorem conditional_equal_evidence_differs :

    let mass₁ := FEP.FiniteMarkovDynamics.weightedBlockMass (FiniteLaw.pointMass true)
      (FiniteKernel.identity : FiniteKernel Bool Bool)
      (fun y => if y then (4 / 5 : ℝ) else 2 / 5) (fun _ => ())
    let mass₂ := FEP.FiniteMarkovDynamics.weightedBlockMass (FiniteLaw.pointMass false)
      (FiniteKernel.identity : FiniteKernel Bool Bool)
      (fun y => if y then (4 / 5 : ℝ) else 2 / 5) (fun _ => ())
    FEP.FiniteMarkovDynamics.weightedBlockEvidence mass₁ = 4 / 5 ∧ FEP.FiniteMarkovDynamics.weightedBlockEvidence mass₂ = 2 / 5 ∧
    0 < FEP.FiniteMarkovDynamics.weightedBlockEvidence mass₁ ∧ 0 < FEP.FiniteMarkovDynamics.weightedBlockEvidence mass₂ ∧
    FEP.FiniteMarkovDynamics.weightedBlockEvidence mass₁ ≠ FEP.FiniteMarkovDynamics.weightedBlockEvidence mass₂ ∧
    (∀ b, FEP.FiniteMarkovDynamics.conditionalCoarseReadout mass₁ b = FEP.FiniteMarkovDynamics.conditionalCoarseReadout mass₂ b)  :=
  FEP.FiniteMarkovDynamics.bool_conditional_equal_evidence_differs

end SurvivalConditioning


section SufficientObservation

open FEP.TemporalInference

/-- Positive-evidence smoothing commutes with a deterministic readout when the
fine backward message is a pullback of the declared coarse message. -/
theorem map_forwardBackwardSmoothing_of_pullback [DecidableEq β]
    (p : FiniteLaw α) (readout : α → β)
    (fineWeight : α → ℝ) (coarseWeight : β → ℝ)
    (factors : ∀ x, fineWeight x = coarseWeight (readout x))
    (hFine : ∀ x, 0 ≤ fineWeight x) (hCoarse : ∀ y, 0 ≤ coarseWeight y)
    (hEvidence : 0 < smoothingNormalizer p fineWeight) :
    (forwardBackwardSmoothing p fineWeight hFine hEvidence).map readout =
      forwardBackwardSmoothing (p.map readout) coarseWeight hCoarse
        (by
          change 0 < mean (p.map readout) coarseWeight
          rw [mean_map_pullback, ← funext factors]
          exact hEvidence) := by
  have hNormalizer : smoothingNormalizer (p.map readout) coarseWeight =
      smoothingNormalizer p fineWeight := by
    change mean (p.map readout) coarseWeight = mean p fineWeight
    rw [mean_map_pullback, ← funext factors]
  apply FiniteLaw.ext_mass
  funext y
  change (∑ x, if readout x = y then
      p x * fineWeight x / smoothingNormalizer p fineWeight else 0) =
    (p.map readout) y * coarseWeight y /
      smoothingNormalizer (p.map readout) coarseWeight
  rw [hNormalizer, FiniteLaw.map_mass, Finset.sum_mul, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro x _
  by_cases hx : readout x = y
  · simp [hx, factors]
  · simp [hx]

end SufficientObservation

section PairedReadCalibration

open FEP.TemporalInference

/-- Under per-cause specificity and conditionally independent reads, overlap
normalizes the product of the marginal detected masses to the cause mass. -/
theorem pairedRead_prevalence_identified
    (prior : FiniteLaw α) (cause : α) (weightOne weightTwo : α → ℝ)
    (hOne : ∀ state, state ≠ cause → weightOne state = 0)
    (hTwo : ∀ state, state ≠ cause → weightTwo state = 0)
    (hPositive : 0 < smoothingNormalizer prior
      (fun state => weightOne state * weightTwo state)) :
    smoothingNormalizer prior weightOne * smoothingNormalizer prior weightTwo /
      smoothingNormalizer prior (fun state => weightOne state * weightTwo state) =
        prior cause := by
  exact FEP.TemporalInference.pairedRead_prevalence_of_specific
    prior cause weightOne weightTwo hOne hTwo hPositive

/-- Two independent and specific read models matching the same supported
marginals and overlap have the same prevalence and both sensitivities. -/
theorem pairedRead_calibration_unique
    {readOne readTwo overlap p q sensitivityOneP sensitivityTwoP
      sensitivityOneQ sensitivityTwoQ : ℝ}
    (hPositive : 0 < overlap)
    (hOneP : readOne = p * sensitivityOneP)
    (hTwoP : readTwo = p * sensitivityTwoP)
    (hBothP : overlap = p * sensitivityOneP * sensitivityTwoP)
    (hOneQ : readOne = q * sensitivityOneQ)
    (hTwoQ : readTwo = q * sensitivityTwoQ)
    (hBothQ : overlap = q * sensitivityOneQ * sensitivityTwoQ) :
    p = q ∧ sensitivityOneP = sensitivityOneQ ∧ sensitivityTwoP = sensitivityTwoQ := by
  have mass (m s₁ s₂ : ℝ) (hOne : readOne = m * s₁) (hTwo : readTwo = m * s₂)
      (hBoth : overlap = m * s₁ * s₂) :
      readOne * readTwo / overlap = m := by
    apply (div_eq_iff (ne_of_gt hPositive)).2
    rw [hOne, hTwo, hBoth]
    ring
  have hEqual := (mass p _ _ hOneP hTwoP hBothP).symm.trans
    (mass q _ _ hOneQ hTwoQ hBothQ)
  have hNonzero : p ≠ 0 := by
    intro hZero
    rw [hZero, zero_mul, zero_mul] at hBothP
    exact (ne_of_gt hPositive) hBothP
  rw [← hEqual] at hOneQ hTwoQ
  exact ⟨hEqual,
    mul_left_cancel₀ hNonzero (hOneP.symm.trans hOneQ),
    mul_left_cancel₀ hNonzero (hTwoP.symm.trans hTwoQ)⟩

/-- For two causes with fixed observed union masses and a known combined mass,
the interval endpoints are sharp: each point has nonnegative double misses. -/
theorem pairedRead_competing_prevalence_sharp
    (total causeMass observedCause observedOther : ℝ) :
    (∃ missedCause missedOther : ℝ,
      0 ≤ missedCause ∧ 0 ≤ missedOther ∧
        causeMass = observedCause + missedCause ∧
        total - causeMass = observedOther + missedOther) ↔
      observedCause ≤ causeMass ∧ causeMass ≤ total - observedOther := by
  constructor
  · rintro ⟨missedCause, missedOther, hMissedCause, hMissedOther, hCause, hOther⟩
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨hCause, hOther⟩
    exact ⟨causeMass - observedCause, total - causeMass - observedOther,
      sub_nonneg.mpr hCause, by linarith, by ring, by ring⟩

end PairedReadCalibration

section CensoringObservation

/-- A finite first-exit record. None denotes administrative censoring; a
recorded event retains its census and cause. The finite window is fixed. -/
abbrev PassageRecord (window : ℕ) (Cause : Type*) :=
  Option (Fin (window + 1) × Cause)

/-- The observation at a deadline includes events exactly at that deadline.
Later recorded events become administrative censoring at this earlier horizon. -/
def censorAt {window : ℕ} {Cause : Type*} (horizon : ℕ) :
    PassageRecord window Cause → PassageRecord window Cause
  | none => none
  | some event => if event.1.val ≤ horizon then some event else none

/-- A cause-specific deadline event is a likelihood taking only zero or one. -/
def deadlineCauseWeight {window : ℕ} {Cause : Type*} [DecidableEq Cause]
    (horizon : ℕ) (cause : Cause) : PassageRecord window Cause → ℝ
  | none => 0
  | some event => if event.1.val ≤ horizon ∧ event.2 = cause then 1 else 0

/-- Deterministic observation maps compose by finite pushforward. -/
theorem finiteLaw_map_comp {γ : Type*} [Fintype γ] [DecidableEq β] [DecidableEq γ]
    (p : FiniteLaw α) (earlier : α → β) (later : β → γ) :
    (p.map earlier).map later = p.map (later ∘ earlier) := by
  apply FiniteLaw.ext_mass
  funext c
  simpa only [FiniteLaw.map_mass, weightedFibre, mul_one] using
    weightedFibre_composition_sum p (fun _ => 1) earlier later c

/-- An earlier horizon is unchanged by first observing at a later horizon. -/
theorem censorAt_nested {window : ℕ} {Cause : Type*} (earlier later : ℕ)
    (h : earlier ≤ later) (record : PassageRecord window Cause) :
    censorAt earlier (censorAt later record) = censorAt earlier record := by
  cases record with
  | none => rfl
  | some event =>
    by_cases hEarly : event.1.val ≤ earlier
    · have hLate : event.1.val ≤ later := le_trans hEarly h
      simp [censorAt, hEarly, hLate]
    · by_cases hLate : event.1.val ≤ later <;> simp [censorAt, hEarly, hLate]

/-- Nested horizon observations preserve the entire earlier observed law. -/
theorem censorAt_map_nested {window : ℕ} {Cause : Type*}
    [Fintype Cause] [DecidableEq Cause] (p : FiniteLaw (PassageRecord window Cause))
    (earlier later : ℕ) (h : earlier ≤ later) :
    (p.map (censorAt later)).map (censorAt earlier) = p.map (censorAt earlier) := by
  rw [finiteLaw_map_comp]
  have hMap : censorAt earlier ∘ censorAt later =
      (censorAt earlier : PassageRecord window Cause → PassageRecord window Cause) := by
    funext record
    exact censorAt_nested earlier later h record
  rw [hMap]

/-- Cause-specific deadline observations have nonnegative likelihood. -/
theorem deadlineCauseWeight_nonnegative {window : ℕ} {Cause : Type*}
    [DecidableEq Cause] (horizon : ℕ) (cause : Cause)
    (record : PassageRecord window Cause) : 0 ≤ deadlineCauseWeight horizon cause record := by
  cases record with
  | none => norm_num [deadlineCauseWeight]
  | some event =>
    simp only [deadlineCauseWeight]
    split <;> norm_num

/-- The same-horizon record is sufficient for each cause-specific deadline event. -/
theorem deadlineCauseWeight_after_censor {window : ℕ} {Cause : Type*}
    [DecidableEq Cause] (horizon : ℕ) (cause : Cause)
    (record : PassageRecord window Cause) :
    deadlineCauseWeight horizon cause (censorAt horizon record) =
      deadlineCauseWeight horizon cause record := by
  cases record with
  | none => rfl
  | some event =>
    by_cases h : event.1.val ≤ horizon
    · simp [censorAt, h]
    · simp [censorAt, deadlineCauseWeight, h]

/-- Horizon projection preserves the probability of each cause by that deadline. -/
theorem deadlineCause_evidence_censor {window : ℕ} {Cause : Type*}
    [Fintype Cause] [DecidableEq Cause] (p : FiniteLaw (PassageRecord window Cause))
    (horizon : ℕ) (cause : Cause) :
    mean (p.map (censorAt horizon)) (deadlineCauseWeight horizon cause) =
      mean p (deadlineCauseWeight horizon cause) := by
  simpa only [deadlineCauseWeight_after_censor] using
    mean_map_pullback p (censorAt horizon) (deadlineCauseWeight horizon cause)

/-- Conditioning on a cause observed by the deadline commutes with recording
that horizon. Positive event evidence is required, with no invented null law. -/
theorem deadlineCause_conditioning_censor {window : ℕ} {Cause : Type*}
    [Fintype Cause] [DecidableEq Cause] (p : FiniteLaw (PassageRecord window Cause))
    (horizon : ℕ) (cause : Cause) (h : 0 < mean p (deadlineCauseWeight horizon cause)) :
    (selection p (deadlineCauseWeight horizon cause)
      (deadlineCauseWeight_nonnegative horizon cause) h).map (censorAt horizon) =
    selection (p.map (censorAt horizon)) (deadlineCauseWeight horizon cause)
      (deadlineCauseWeight_nonnegative horizon cause)
      (by rw [deadlineCause_evidence_censor]; exact h) := by
  exact map_forwardBackwardSmoothing_of_pullback p (censorAt horizon)
    (deadlineCauseWeight horizon cause) (deadlineCauseWeight horizon cause)
    (fun record => (deadlineCauseWeight_after_censor horizon cause record).symm)
    (deadlineCauseWeight_nonnegative horizon cause)
    (deadlineCauseWeight_nonnegative horizon cause) h


/-- An event exactly at the deadline is recorded, including a census-zero event. -/
theorem censorAt_observed_deadline {window : ℕ} {Cause : Type*}
    (horizon : ℕ) (cause : Cause) (h : horizon ≤ window) :
    censorAt horizon (some ((⟨horizon, Nat.lt_succ_of_le h⟩ : Fin (window + 1)), cause)) =
      some ((⟨horizon, Nat.lt_succ_of_le h⟩ : Fin (window + 1)), cause) := by
  simp [censorAt]

/-- An earlier censored record cannot identify a later deadline event under
all preparations. A later exit and an unobserved exit share the earlier record. -/
theorem later_deadline_not_recoverable_from_censoring {window : ℕ} {Cause : Type*}
    [DecidableEq Cause] (earlier later : ℕ) (cause : Cause)
    (hEarlier : earlier < later) (hWindow : later ≤ window) :
    ¬ ∃ likelihood : PassageRecord window Cause → ℝ,
      ∀ record, deadlineCauseWeight later cause record =
        likelihood (censorAt earlier record) := by
  rintro ⟨likelihood, hLikelihood⟩
  have hNone := hLikelihood none
  have hEvent := hLikelihood
    (some ((⟨later, Nat.lt_succ_of_le hWindow⟩ : Fin (window + 1)), cause))
  have hLate : ¬ later ≤ earlier := Nat.not_le.mpr hEarlier
  simp [deadlineCauseWeight, censorAt, hLate] at hNone hEvent
  linarith

/-- A coarse likelihood preserves a finite event's evidence for every preparation
exactly when the fine likelihood factors through the declared readout. The
normalizer equality itself permits signed weights. -/
theorem smoothingNormalizer_preserved_forall_iff [DecidableEq α] [DecidableEq β]
    (readout : α → β) (fineWeight : α → ℝ) (coarseWeight : β → ℝ) :
    (∀ p : FiniteLaw α,
      FEP.TemporalInference.smoothingNormalizer (p.map readout) coarseWeight =
      FEP.TemporalInference.smoothingNormalizer p fineWeight) ↔
      (∀ x, fineWeight x = coarseWeight (readout x)) := by
  have evaluated (x : α) (weight : α → ℝ) :
      mean (FiniteLaw.pointMass x) weight = weight x := by
    change (∑ y : α, (if y = x then (1 : ℝ) else 0) * weight y) = weight x
    simp [ite_mul]
  constructor
  · intro h x
    have hPoint := h (FiniteLaw.pointMass x)
    change mean ((FiniteLaw.pointMass x).map readout) coarseWeight =
      mean (FiniteLaw.pointMass x) fineWeight at hPoint
    rw [mean_map_pullback] at hPoint
    simpa only [evaluated] using hPoint.symm
  · intro factors p
    change mean (p.map readout) coarseWeight = mean p fineWeight
    rw [mean_map_pullback]
    exact congrArg (mean p) (funext fun x => (factors x).symm)

/-- No fixed likelihood of the earlier record gives the later event evidence
for every preparation when a later event can be censored by that readout. -/
theorem later_deadline_evidence_not_recoverable {window : ℕ} {Cause : Type*}
    [Fintype Cause] [DecidableEq Cause] (earlier later : ℕ) (cause : Cause)
    (hEarlier : earlier < later) (hWindow : later ≤ window) :
    ¬ ∃ likelihood : PassageRecord window Cause → ℝ,
      ∀ p : FiniteLaw (PassageRecord window Cause),
        FEP.TemporalInference.smoothingNormalizer (p.map (censorAt earlier)) likelihood =
        FEP.TemporalInference.smoothingNormalizer p (deadlineCauseWeight later cause) := by
  rintro ⟨likelihood, hEvidence⟩
  exact later_deadline_not_recoverable_from_censoring earlier later cause hEarlier hWindow
    ⟨likelihood, (smoothingNormalizer_preserved_forall_iff
      (censorAt earlier) (deadlineCauseWeight later cause) likelihood).mp hEvidence⟩

end CensoringObservation

end Evolution

#check FEP.FiniteKernel.posterior_mul_predictive
#check FEP.FiniteInformation.finiteKL_eq_crossEntropy_sub_entropy
#check FEP.FiniteInformation.klDiv_finiteWeightMeasure
#check FEP.InformationGeometry.fisherMetric_nonneg
#check FEP.ActiveInference.expectedFreeEnergy_eq_risk_add_ambiguity
#check FEP.GeometricOptimization.replicator_naturalGradient_equivalence
#print axioms Evolution.mean_const
#print axioms Evolution.mean_scale
#print axioms Evolution.mean_add
#print axioms Evolution.mean_sub
#print axioms Evolution.mean_sum
#print axioms Evolution.covariance_symm
#print axioms Evolution.covariance_add_left
#print axioms Evolution.covariance_const_left
#print axioms Evolution.covariance_scale_left
#print axioms Evolution.covariance_sum_left
#print axioms Evolution.linear_selection_normal_equations
#print axioms Evolution.variance_nonnegative
#print axioms Evolution.variance_eq_covariance
#print axioms Evolution.selection_scale_invariant
#print axioms Evolution.selection_neutral
#print axioms Evolution.selection_eq_posterior
#print axioms Evolution.selection_mean
#print axioms Evolution.selection_fitness_gain
#print axioms Evolution.selection_mean_fitness_nondecreasing
#print axioms Evolution.weighted_price
#print axioms Evolution.linear_selection_price_differential
#print axioms Evolution.kernel_mean
#print axioms Evolution.covariance_predictive_decomposition
#print axioms Evolution.sample_average_covariance
#print axioms Evolution.indicator_mean
#print axioms Evolution.indicator_covariance
#print axioms Evolution.selection_mutation_identity
#print axioms Evolution.selection_mutation_mean
#print axioms Evolution.selection_mutation_covariance
#print axioms Evolution.selection_mutation_price_general
#print axioms Evolution.selection_mutation_price
#print axioms Evolution.selection_mutation_fitness_change
#print axioms Evolution.selection_comp
#print axioms Evolution.transmittedTrait_comp
#print axioms Evolution.selection_mutation_changed_evaluation
#print axioms Evolution.selection_mutation_potential_nondecreasing
#print axioms Evolution.selection_joint_information_preserved
#print axioms Evolution.selection_support
#print axioms Evolution.selection_joint_sparse
#print axioms Evolution.transmission_loss
#print axioms Evolution.transmission_contracts
#print axioms Evolution.transmission_eq_iff_posterior
#print axioms Evolution.transmission_eq_iff_recovery
#print axioms Evolution.transmission_eq_iff_weights
#print axioms Evolution.likelihood_selection_attains_vfe
#print axioms Evolution.likelihood_selection_unique_vfe
#print axioms Evolution.policy_posterior_eq_selection
#print axioms Evolution.infer_select_act_expected_output
#print axioms Evolution.infer_select_act_stochastic_output_mean
#print axioms Evolution.infer_select_act_transmitted_price
#print axioms Evolution.rg_composed_lift_resolves
#print axioms Evolution.rg_nested_projection_absorption
#print axioms Evolution.rg_discarded_intermediate_factors
#print axioms Evolution.rg_two_lag_defect
#print axioms Evolution.rg_nested_two_lag_defect
#print axioms Evolution.rg_intertwining_lag_recovers
#print axioms Evolution.coarseWeight_mul_prior
#print axioms Evolution.sum_weightedFibre
#print axioms Evolution.mean_coarseWeight
#print axioms Evolution.coarseWeight_nonnegative
#print axioms Evolution.map_selection_coarseWeight
#print axioms Evolution.coarseWeight_of_pullback
#print axioms Evolution.coarseWeight_prior_independent_iff
#print axioms Evolution.coarseWeight_comp
#print axioms Evolution.coarseObservation_predictive
#print axioms Evolution.map_posterior_coarseObservation
#print axioms Evolution.mean_map_pullback
#print axioms Evolution.finiteKL_eq_mean_log_ratio
#print axioms Evolution.finiteKL_partition_reference_lift
#print axioms Evolution.coarse_vfe_reference_lift_gap
#print axioms Evolution.rg_coarse_KL_change
#print axioms Evolution.rg_coarse_KL_increases_iff
#print axioms Evolution.rg_coarse_KL_contraction_from_reference_lift
#print axioms Evolution.transmittedTrait_nonnegative
#print axioms Evolution.doobKernel_mul_weight
#print axioms Evolution.mean_joint_endpoint_weight
#print axioms Evolution.joint_doob_eq_selection
#print axioms Evolution.predictive_doob_eq_selection
#print axioms Evolution.survival_evidence_eq_backward_mean
#print axioms Evolution.predictive_doob_eq_survival_posterior
#print axioms Evolution.doobKernel_two_step_weight
#print axioms Evolution.doobKernel_comp_of_positive
#print axioms Evolution.map_doobKernel_of_fibre_weight

#print axioms Evolution.mean_pathJoint_endpoint_weight
#print axioms Evolution.joint_doob_two_step_eq_selection
#print axioms Evolution.joint_doob_two_step_fallback_invariant
#print axioms Evolution.doobKernel_of_harmonic
#print axioms Evolution.doobKernel_comp_of_harmonic
#print axioms Evolution.weighted_block_preservation_iff_rowwise

#print axioms Evolution.conditional_equal_evidence_differs

#print axioms Evolution.pairedRead_prevalence_identified
#print axioms Evolution.pairedRead_calibration_unique
#print axioms Evolution.pairedRead_competing_prevalence_sharp

#print axioms Evolution.map_forwardBackwardSmoothing_of_pullback
#print axioms Evolution.smoothingNormalizer_preserved_forall_iff
#print axioms Evolution.later_deadline_evidence_not_recoverable

#print axioms Evolution.finiteLaw_map_comp
#print axioms Evolution.censorAt_nested
#print axioms Evolution.censorAt_map_nested
#print axioms Evolution.deadlineCauseWeight_nonnegative
#print axioms Evolution.deadlineCauseWeight_after_censor
#print axioms Evolution.deadlineCause_evidence_censor
#print axioms Evolution.deadlineCause_conditioning_censor
#print axioms Evolution.censorAt_observed_deadline
#print axioms Evolution.later_deadline_not_recoverable_from_censoring
