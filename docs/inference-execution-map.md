# Inference execution and mathematical responsibilities

The canonical manuscript production path is `scripts/reproduce.py`. Its admitted
GNN source is read-only and pinned in `config/upstream_sources.json`. The native
`src/gnn/execute/jax/semantic_runner.py` provides the executed inference functions.

| Method | Production execution | Independent validation or scope |
|---|---|---|
| Categorical posterior | `gnn_runtime.condition_loglikelihood` → native `posterior` | Local finite Bayes is an oracle only; impossible observations fail |
| Single-step EFE | Native `action_scores` with log-normalized preferences, then sign conversion | Local risk/ambiguity decomposition checks the same convention |
| Preference-only policy | Native score calls isolate and subtract information | Same predictive law and preference utility |
| Recursive contingent planning | Native scoring and native posterior at every supported branch | Bounded explicitly specified recursion; no generic optimal-control claim |
| Biological active-inference setting | The same categorical and planning API | Other biological settings are quantitative genetics/statistics |
| Synaptic phase inference | Gaussian emission log likelihood → native posterior | Independent short-path enumeration; finite phase filtering, not DEM |
| Synaptic screening | Precision hypotheses and screen prior read from `models/synaptic_precision.md` → conditional scores → native posterior | Conditional residual approximation, not parameter-integrated BMR |
| Observed-state Dirichlet update | Exact conjugate sufficient statistics on the initial concentrations of `models/dirichlet_likelihood.md` | Statistical parameter learning, not a second controller backend |
| Gamma precision adaptation | Conditional expected residual sufficient statistics on the initial shape and rate of `models/synaptic_precision.md` | Approximate learning with uncertain phases; not exact joint Bayes |
| Switching comparator | Native posterior of `models/switching_comparator.md`; cue-blind arms mix its authored habits | Independent direct-Bayes audit; the comparison is a policy comparison, not an agent claim |
| Foraging belief | Closed form on the tables extracted from `models/foraging_belief.md`; native conditioning only in the model audit | Native audit of seeded stays against the closed form; a continuous gamma reference measures the discretization |
| Experiment Bayes reference | Closed-form update on the tables of `models/bayes_reference.md` | The model audit conditions the same tables natively; the closed form is kept for exact comparison |
| Selection, mutation, drift, Price and breeder response | Explicit evolutionary and statistical operators | Neither interpreted nor counted as neural active inference |
| Generator RG and Moran coarse dynamics | Conservative rate matrices, conditional lift and matrix exponentials | Dynamics and closure validation, not posterior inference |

The runtime binds a single GNN checkout per session, checks admitted owner bytes before
native calls, and records model fingerprints and posterior/action-call counts.
The end-to-end receipt records execution epochs for each production family.
Source parsing, successful native execution, independent numerical checks and
visual inspection are separate evidence layers.

Historical `variational/`, `fitness/`, and `phylogenetic/` utilities include path
summaries, user-supplied probability functions and heuristic scores. They are not
used as an active-inference engine by the canonical pipeline. Their names do not
qualify them as implementations of general Bayesian mechanics, generalized
filtering, or the paper's complete path-space RG. Historical outputs do not
establish the current manuscript's claims.
