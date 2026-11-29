module
import Lean
import src.advanced_langevin_proof
import src.biological_equations
import src.langevin_simulator
import src.minimal_proof
import src.simple_langevin_proof
import src.simple_test
import src.simple_vector_proof
import src.stochastic_langevin_proof
import src.stochastic_langevin_working
import src.variational_free_energy
import src.variational_free_energy_simple
import src.vector_langevin_proof
import src.working_proof

open Lean Elab Command
run_cmd do
  let env ← getEnv
  let mut checked : Nat := 0
  for (name, _info) in env.constants.toList do
    if (`FepEvolution).isPrefixOf name then
      let axioms ← collectAxioms name
      for axiomName in axioms do
        unless #[`propext, `Classical.choice, `Quot.sound].contains axiomName do
          throwError "Unapproved axiom {axiomName} in {name}"
      checked := checked + 1
  if checked < 100 then throwError "Project declaration census is unexpectedly small"
  logInfo m!"Audited {checked} project declarations; only standard logical axioms allowed."
