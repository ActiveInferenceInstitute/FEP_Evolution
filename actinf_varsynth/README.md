# actinf_varsynth: exploratory Lean models with Python bindings

A historical exploratory component of this repository: an earlier Lean 4 project, with Python bindings, on variational and Langevin-style models. It is kept for two reasons. Its build and proof audit are exercised by the repository's Lean workflow (`.github/workflows/lean-build.yml`) and by the bindings tests, and its `docs/refs` folder holds the reference article that the [primary-source ledger](../docs/research/scholarship/rg-primary-source-ledger.md) cites.

The monograph, its numerical results and its Lean target in [`formal/`](../formal/README.md) do not depend on this package, and nothing here enlarges the monograph's claims. See the [root README](../README.md) for the maintained work.

## Build and scope

This historical experiment builds all thirteen `src` modules and both root test modules by default, using `leanprover/lean4:v4.35.0` and Mathlib `v4.35.0` (commit `56a005855ea17e0b0958f73ec801ae140b0a1679`). The executable runs the actual deterministic rational Euler example instead of a placeholder greeting.

```sh
lake exe cache get
lake --wfail build
lake --wfail build langevin_simulator
lake env lean -DwarningAsError=true ProofAudit.lean
lake exe actinf_varsynth
```

`ProofAudit.lean` inspects the compiled environment and rejects any project declaration with transitive axioms other than `propext`, `Classical.choice`, and `Quot.sound`. The default build treats admitted proofs as warnings; use `--wfail` as shown to reject them. Generated `.lake` artifacts are local build products, never portable source inputs.

The certified results are elementary structural and algebraic identities. The diagonal matrix example has a proved positive quadratic form. Negating a vector preserves its norm; this does not establish dynamical stability. The deterministic shared-sign noise is **not independent**: a checked counterexample gives cross-product one at distinct coordinates. No Wiener process, stochastic expectation, variance law, or convergence theorem has been established here. Fields and functions bearing those historical names remain simplified model parameters.

Nine formerly admitted variational and biological statements are retained as transparent `*_goal : Prop` definitions, not theorems. They are not scientific acceptance criteria satisfied by the build. Some require stronger hypotheses; some are false as written. For example, the historical Price expression evaluates to 0.21 for its displayed inputs, not the asserted 0.2. The finite quadrature is not a normalized KL divergence, and the unrestricted Gaussian scale includes zero. Historical completion percentages and broad correctness claims remain withdrawn.

The Python binding demonstrations execute fallback numerical implementations and do not establish that each computation follows from compiled Lean proofs. The repository's separate maintained finite-law target and assessment retain their own scope; qualifying this exploratory package does not enlarge that scientific claim.
