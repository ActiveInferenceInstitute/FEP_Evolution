import Lake
open Lake DSL

package «actinf_varsynth» where
  -- add package configuration options here

require mathlib from git "https://github.com/leanprover-community/mathlib4.git" @ "v4.35.0"

@[default_target]
lean_lib «ActinfVarsynth» where
  globs := #[.submodules `src, .one `test_proofs, .one `test_measure_theory, .one `ProofAudit]
  roots := #[`test_proofs, `test_measure_theory]

@[default_target]
lean_exe «actinf_varsynth» where
  root := `Main

-- Add Langevin simulator executable
lean_exe «langevin_simulator» where
  root := `SimulatorMain
  supportInterpreter := true
