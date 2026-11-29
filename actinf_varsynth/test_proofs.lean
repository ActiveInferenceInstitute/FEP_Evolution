module
public import src.simple_langevin_proof
public import src.advanced_langevin_proof
public import src.langevin_simulator

@[expose] public section
namespace FepEvolution.SimpleLangevinProof
example : simple_example.variance = 0.2 := rfl
example (x : state) (t : time) :
    evolution_equation simple_example x t = -x + 0.1 := example_evolution_calculation x t
example (leq : simple_langevin_equation) (x : state) :
    ∃ y, y = leq.flow x := flow_well_defined leq x
example (leq : simple_langevin_equation) : leq.variance > 0 := variance_positive leq
example (leq : simple_langevin_equation) (x : state) (t : time) :
    evolution_equation leq x t = leq.flow x + leq.noise t ∧ leq.variance > 0 :=
  evolution_preserves_structure leq x t
end FepEvolution.SimpleLangevinProof
namespace FepEvolution.AdvancedLangevinProof
example (v1 v2 : vector_state) (i : Fin dimension) :
    vector_add v1 v2 i = v1 i + v2 i := rfl
example (leq : vector_langevin_equation) (x : vector_state) (t : vector_time) :
    vector_evolution_equation leq x t = vector_add (leq.flow x) (leq.noise t) := rfl
example (x : vector_state) (t : vector_time) :
    ∀ i, vector_evolution_equation vector_example x t i =
      -x i + diagonal_noise (fun _ => 0.1) t i := vector_example_evolution_calculation x t
example (x : vector_state) : linear_vector_flow x = (fun i => -x i) := rfl
-- A negative control for the former false independence claim.
example : diagonal_noise (fun _ => 1) 1 0 * diagonal_noise (fun _ => 1) 1 1 ≠ 0 := by
  rw [diagonal_noise_cross_product_counterexample]
  norm_num
end FepEvolution.AdvancedLangevinProof
namespace FepEvolution.LangevinSimulator
example : simple_simulation_step3 1 (1/10) = (7561/10000 : Rat) := by
  norm_num [simple_simulation_step3, simple_simulation_step2, simple_simulation_step1,
    euler_step, evolution_equation, simple_flow, simple_noise]
end FepEvolution.LangevinSimulator
