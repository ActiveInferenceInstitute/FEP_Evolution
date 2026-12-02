# Legacy model-selection compatibility

`phylogenetic.evolutionary_processes.bayesian_model_selection` remains an exploratory
Monte Carlo model-comparison API. It is available through the existing public import
layouts, including `src.bayesian_model_selection`. It is outside the manuscript's
native GNN posterior/action-scoring evidence path.

The compatibility entry point retains the standard-normal parameter prior, the
per-observation nonnegative likelihood callback, NumPy's existing global random
stream, candidate order and `(best_index, posterior, log_evidence)` return tuple.
`compute_model_evidence`, including its optional explicit generator, is unchanged.

The duplicate hand-written model-posterior softmax is retired. Posterior normalization
now uses `synthesis.probability.log_update`, the same finite support-aware operation
used by the maintained probability methods. A supplied model prior must be a matching
probability vector; arbitrary positive weights are not silently interpreted as a prior.
Zero prior mass excludes a candidate even when its evidence is positive. An individual
model may have zero evidence, but zero evidence across all prior-supported candidates
has no normalized posterior and raises `ProbabilityError`, a `ValueError` subtype.
Previously that case returned NaN probabilities; zero priors also triggered log-zero
warnings. Neither clipping nor an arbitrary fallback posterior is introduced.

The regression controls use analytically integrable constant likelihoods, sparse-prior
and impossible-evidence counterexamples, underflow-scale likelihoods, the unchanged
public evidence sampling sequence, and the real root-only `src` import layout. They
do not assert that Monte Carlo evidence is exact for arbitrary parameterized models.

Other historical methods retain their existing scientific limits. In particular, a
distance-based tree, the random-recipient donation simulator and the legacy
covariance-adapting optimizer are not promoted to certified biological or optimization
methods by this consolidation. The random-recipient simulator remains a public compatibility callable that emits a
`DeprecationWarning`; maintained figures and scripts call `simulate_assortative_kin_selection`. No branches, worktrees, files or public callables are
removed by this patch.
