# Check neutral and selection–mutation fixtures

```sh
uv sync --locked
uv run --locked python -m pytest -q tests/test_synthesis_finite_population.py
```

1. Name the count-state enumeration and its type ordering. For a neutral, two-ancestral-individual population with equal type frequency, compute the destination probabilities independently from two Bernoulli draws. Compare the mixed row with `[0.25, 0.5, 0.25]` and check that both single-type states are absorbing.
2. For the three-individual selection-and-mutation fixture, start with frequencies `[1/3, 2/3]` and growth factors `[3, 1]`. Normalize the selected frequencies to `[0.6, 0.4]` and apply the declared column-stochastic mutation kernel to obtain `[0.52, 0.48]`. Match the enumerated conditional mean and check transition rows sum to one.
3. When mapping arrays to Lean kernels, write down which dimension is the source and which is the destination. Preserve the distinction between observed, latent and evaluated quantities and the conditions on the admitted finite law.

For the recorded fixture, the mutation matrix has rows `[0.8, 0.1]` and `[0.2, 0.9]`. Each column is a conditional next-type distribution for a given selected type. Multiplying it by `[3/5, 2/5]` gives `[0.52, 0.48]`. Opposite orientation can yield a plausible-looking but incorrect conditional mean. Record the orientation beside the numeric comparison.

The `finite-evolution` receipt at `d17fa377da6127a43fcd21a81638bbfe37209493` verifies both numeric fixtures at absolute tolerance `1e-15`, using zero relative tolerance for array checks. Its maximum measured row-sum residual is approximately `4.44e-16`. The receipt's `lean_status: not_run` remains a separate record from the numeric pass. For a formal replay, preserve the toolchain and declaration names and align each formal hypothesis with the numeric fixture before comparing scopes.

## Use a directional fixture to check mutation axes

Use a synthetic kernel with source A switching to B at probability 0.2 and source B switching to A at probability 0.05. Starting with all A gives destination frequencies `[0.8, 0.2]` in A,B order after the one-step mutation expectation. A transpose can pass a symmetric fixture without detecting the wrong axis, so retain the declared transition direction as part of the result.

## Compare a conditional mean in labelled type order

List each destination state's type-count vector in the declared order. Form the weighted sum of those vectors under the selected transition row and divide by population size. Compare with the independently calculated post-mutation frequency in that same order. For a two-type mean `[0.52, 0.48]`, exchanging labels produces `[0.48, 0.52]`. Both sum to one, so keep labels and normalization as separate checks. Lean compilation remains a distinct observation.
