# Finite phenotype switching with a source-authored native GNN controller

The application is a synthetic process-model demonstration. It evaluates finite-horizon
expected log total abundance per generation. It does not estimate an asymptotic growth
exponent, extinction probability, finite census distribution or empirical parameter.

## Information, actions and inheritance

At each generation the shared external environment is binary. It starts from its
stationary uniform law and stays in the same state with configured persistence.
Actions do not change that transition. Each lineage inherits its expressed phenotype.
The controller's hidden state is environment XOR inherited phenotype: matched or
mismatched. Retain and switch act on that mismatch by identity and swap while the
environment is held fixed within the lifetime. The new authored model is
`models/phenotypic_switching.md`.

Every lifetime resets its mismatch prior to the authored uniform D. Its private cue
likelihood A assumes the reliability authored in the model file. A/B/C/D remain unchanged throughout the study;
world cue reliability is separately varied. Even when likelihood reliability agrees,
the reset prior need not match the phenotype/history-conditioned population law.
Precision is an external policy parameter, not an edited generative-model matrix.
Raw C prefers outcomes signaling a match; it is not reproductive fitness.

The production cache uses actual pinned native GNN posterior calls and
native action-score vector kernels (log-preference and zero-utility vectors per cue).
Retained native scores generate the precision grid and preference-only policies.
The greedy cue-reading comparator takes its posterior from the native conditioning of
`models/switching_comparator.md`, which authors a symmetric cue likelihood for each
world reliability and the reset prior. Its cue-blind comparators mix the authored
habits of that file at the study's switch rate. The production family retains the
controller and the comparator as separate executions, and the receipt records the
call counts of each against the retained array shapes.
Reusing this finite table is explicit; no per-generation native-call claim is made.

## Physical abundance and exact benchmark

Expected offspring are the configured matched/mismatched positive factors multiplied
by exp(−cost × switch). For each environment, a square matrix maps inherited
phenotype abundance to expressed phenotype abundance, summing the private cue and
action probabilities before reproduction. Its columns are growth factors, not
normalized transition probabilities. Starting abundance is uniform over the phenotypes.

Matrix propagation represents the large-cohort conditional expectation, with private
cue/action draws averaging within each cohort. There is no integer offspring draw,
demographic extinction, density regulation, fixed-size resampling or extra mutation.
The environmental history is common to every lineage in a replicate. Per-history
growth is log(total abundance)/T; expectation over shared environmental histories is
taken after the logarithm, not before it.

All binary environmental histories are enumerated with their exact Markov weights.
The main propagation rescales abundance at each generation and accumulates log mass.
An independent scalar binary recursion propagates unscaled abundance and sums branch
expectations. Their agreement is retained as `enumeration_error`. Seeded independent
environmental histories provide Monte Carlo checks, using common uniforms across
strategy and regime contrasts. MCSE describes environmental-history sampling, not
organism counts or the already averaged private cue/action draws.

## Comparators and decisive controls

The native precision grid, its highest-precision preference-only ablation, a declared
grid of cue-blind fixed switching rates, and a cue arithmetic-greedy policy are
compared. The greedy policy sees only the present cue, knows current world reliability
and external offspring/cost, and resets to a uniform mismatch prior. It neither uses
history nor conditions on actual population composition. The best blind or native
grid member is selected by exact expected growth; this is a finite-grid comparator,
not a claim of global strategy optimality. Paired MCSE uses the independently sampled
histories for these exact-selected members.

The grids are refined with exact finite-horizon growth. Native policies at any
nonnegative precision are the softmax of the retained controller scores; the local
construction is asserted to reproduce the retained native policies at every
configured precision to the tolerance fixed in the code. The native precision is then searched on a fine grid
from zero to the largest configured precision (larger precisions are outside the
declared range) and the cue-blind rate on a fine grid over zero to one. The report
gives the largest shortfall of each coarse grid and the native-minus-blind contrast
range with each side refined (`switching_report.native_refinement` and
`blind_refinement`).

Neutral offspring (all factors one, zero cost) give zero growth for every policy and
history. Zero precision gives a uniform action policy. Uninformative physical cues
reduce any cue policy to its marginal blind switching rate. Symmetric sensing with
identity/swap B gives identical information gain across actions, so full native and
preference-only policies agree: this application makes no epistemic-advantage claim.

At zero cost, fair switching gives the same total offspring factor in every
environment and hence log of the arithmetic mean offspring. Under independent shared
environments it outperforms the tested static mixture of inherited specialists.
Conversely a permanently persistent environment supplies a concrete counterexample:
selection within that static mixture can outperform fair switching. The executable
tests retain the limits instead of asserting universal benefit from diversification.

## Formal bridge diagnostics

Cached native cue posteriors are compared with normalized likelihood selection;
supported VFE at those posteriors is compared with outcome surprisal. Independently
computed risk-plus-ambiguity EFE generates exponential selection from the uniform
action prior and is checked against native-score policies. Raw C is read through
the admitted GNN extractor; its logsumexp normalization is retained explicitly when
comparing raw utility scores with normalized-log-preference native scores.

These controls correspond to downstream `Evolution.likelihood_selection_attains_vfe`,
`policy_posterior_eq_selection`, and the source definitions supporting those theorems.
The posterior/likelihood inputs have positive support; no sparse-KL convention is
silently substituted. The expected externally supplied output is calculated
from the action/state joint and separately by the policy-weighted conditional expectation,
corresponding to `Evolution.infer_select_act_expected_output`. That diagnostic uses
the cue posterior as the agent model's initial state and its authored transition.
It is an arithmetic expectation under the agent predictive law, not an equality to
the potentially mismatched physical world or population log growth.

## Admission, exports and reproduction

The XOR B tensor is exactly invariant under all axis permutations. A narrow loader
case admits such a tensor only with its explicit canonical semantic declaration,
matching expected dimensions, no contradiction, and exact equality under every
axis permutation. Missing/contradictory declarations and non-invariant ambiguous
tensors remain errors. Tests exercise actual upstream extraction for these cases.

`run_switching` never resets a shared native epoch. `export_switching` refuses an
occupied destination and retains read-only `float64` arrays in a verified non-pickle
NPZ, a typed JSON summary, source identity, model-source SHA, numeric fingerprint,
native execution delta and local-source binding. `write_switching_figures` exports
the retained data as PNG/SVG/PDF (`switching-growth`). `switching_values` supplies all
manuscript values, including configuration and comparison tables; generated grid
values use semicolons, avoiding table literals that resemble mathematical markup.

The main reproduction runs the application as its seventh native family. The
independent all-model child dynamically discovers this fifth authored GNN model and
executes its posterior, all-action score, independent parity and smoke checks. The
portable receipt gate requires the switching sidecars, native delta, configuration,
source identity, finite carriers and residual bounds. Scholarly comparisons motivate
the construction; it is not a reproduction or fit of the cited biological experiments.
