---
name: aii-check-finite-evolution
description: "Independently check FEP Evolution’s finite-population transition probabilities and selection-mutation expectations. Trace the scope of the corresponding mathematical and Lean evidence."
---


# Check a finite evolutionary model

Choose the pinned FEP Evolution release cut and its locked numerical environment. Apply the inference-comparison prerequisite by establishing source and destination axes, state enumeration, and tolerances before reading the transition matrix. Treat the Lean and Mathlib crosswalk as a separate verification task with its own pins and declaration names.

## Procedure

1. Write down population size, the count-state enumeration, type order, growth rates, and the direction of the mutation matrix. Identify which axis receives the current state and which lists the next state.
2. Compute the two-individual neutral row independently using the binomial mass. Compare the entries, stochasticity, and the absorbing pure states under neutral evolution without mutation.
3. For the three-individual selection fixture, normalize fecundity-weighted frequencies and apply the declared mutation kernel. Independently calculate the conditional mean by weighting the model's destination states under its emitted transition row. Compare the two mean vectors in the same order.
4. Record the largest normalization and numeric comparison residuals and the tolerance. Keep formal execution and numerical evidence as separate rows. If a formal environment is available, specify the declaration and its assumptions before reporting any formal outcome.

## First check

The `finite-evolution` receipt reports a neutral mixed row of `[0.25, 0.5, 0.25]`, a selected mutation mean close to `[0.52, 0.48]`, and a maximum row-sum residual of `4.44e-16` under a `1e-15` absolute tolerance. Lean was recorded as `not_run`.

## Return a record

Include source and fixture identities, state and type order, growth and mutation conventions, expected and observed probabilities and means, tolerance and residual, and observed numerical and formal statuses. The checked values describe these finite fixtures under their stated assumptions.

## Choose a reference

- [Check neutral and selection–mutation fixtures](references/finite-population.md). Open for the local test, hand calculation, and formal mapping.

## Inputs

- Pinned FEP Evolution source checkout and lockfile
- Population size, growth rates, type order, and mutation convention
- Pinned Lean and Mathlib only for a separate formal run

## Expected outputs

- Exact or tolerance-bounded probability and moment checks
- Separate numerical and formal evidence with declared assumptions

## Skill prerequisites

- aii-compare-inference

## Sources

- <https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/d17fa377da6127a43fcd21a81638bbfe37209493/tests/test_synthesis_finite_population.py>
- <https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/d17fa377da6127a43fcd21a81638bbfe37209493/docs/reproduction/formal-synthesis-crosswalk.md>
- <https://github.com/ActiveInferenceInstitute/FEP_Evolution/blob/d17fa377da6127a43fcd21a81638bbfe37209493/docs/reproduction/current-reproduction.md>
