# Interacting agents and an inherited resource

This finite synthetic study extends a single-agent lifetime to a small census of exchangeable
individuals; the counts of the design are generated below. It is an ecological population model with a persistent environmental
state, not an empirical ecosystem model or a universal equivalence theorem.
`models/ecosystem_agent.md` authors the actual controller in GNN. The production
adapter imports the admitted GNN extractor, and its JAX `posterior` and
`action_scores` methods perform all controller conditioning and negative-EFE
scoring. NumPy formulas appear only in independent numerical audit oracles.

## Counts of the design

Every count that the text below names comes from the configuration and the authored controller:

<!-- generated:ecosystem-design-counts -->
| Quantity | Value | Derivation |
|---|---|---|
| Exchangeable individuals | 2 | Restorer-count columns minus one |
| Resource states | 2 | Rows of the abundance table |
| Population states | 6 | Resource states times the possible counts of the first type |
| Shared uniforms per replicate and generation | 7 | One cue, one action and one parent choice per individual, plus one resource transition |
| Native posterior calls | 2 | One per cue outcome |
| Native action-score calls | 4 | Cue outcomes times actions |
| First-passage protocols | 4 | `PASSAGE_PROTOCOLS` |
| Landmark horizon of this configuration | 4 | Smaller of `LANDMARK_HORIZON` and the generations |
| Synaptic phases | 5 | `pools` |
| Synaptic Gaussian channels | 20 | `pools` times `contacts_per_pool` |
<!-- /generated:ecosystem-design-counts -->

## Generative controller and coupled world

Resource state is scarce or replete; private cues have likelihood `A`.
Individuals can harvest or restore. Every newborn starts from `D`. Raw preference
utility `C` is converted to a positive outcome preference law by softmax.
Conditional action probabilities are local SciPy softmax of the actual GNN scores
with the inherited precision of each type. The types use the same authored
generative model. The arrays are the `InitialParameterization` of
`models/ecosystem_agent.md`, and the state and action indices are the ones that
the configuration table below uses:

<!-- generated:ecosystem-controller -->
| Array | Authored value |
|---|---|
| `A` | `[[0.85, 0.15], [0.15, 0.85]]` |
| `B` | `[[[0.725, 0.375], [0.575, 0.225]], [[0.275, 0.625], [0.425, 0.775]]]` |
| `C` | `[0, 1]` |
| `D` | `[0.5, 0.5]` |
<!-- /generated:ecosystem-controller -->

The world has a joint kernel `K[next_resource,current_resource,a0,a1]`. Its
probabilities of a replete next resource are indexed by the current resource and
the number of restorers, as the configuration table below lists them. Authored
`B[next,current,own_action]` is the arithmetic mean
of K over the actions of the other agent. The implementation checks equality
for either agent's role. The actual other agent need not act uniformly: the
resulting controller/world mismatch is an explicit assumption. B does not
silently change to match an evolving partner.

## Reproduction and ecological inheritance

After simultaneous actions and the joint resource transition, individual i
receives a fixed positive offspring factor `R[next_resource,a_i]` times
`exp(-cost[a_i])`, with R and the costs from the configuration table below.
The descendant parent choices are conditionally independent categorical
draws proportional to these factors. Descendants inherit their parent's
controller type. This is a fixed-size Wright–Fisher census with population
size equal to the number of individuals; it does not model demographic expansion or a species community.

R is a commensurable reproductive bridge fixed across the coupled and
decoupled comparisons. It is never set to preferred utility C, information
gain, or negative EFE. The resource survives the reproductive census; the
newborns reset belief to D. Offspring are exchangeable and are ordered by
type at the next generation. Stored parent indices identify a parent within
a generation, not a persistent individual pedigree.

## Predeclared controls and uncertainty

`config/ecosystem.json` stores every choice, including the seed, the replicate
and generation counts, and the initial census with its initial resource. Its
committed values are:

<!-- generated:ecosystem-configuration -->
| Setting | Value |
|---|---|
| `seed` | 62011 |
| `generations` | 12 |
| `replicates` | 64 |
| `initial_resource` | replete (1) |
| `initial_type1_count` | 1 |
| `precision` by inherited type | 0, 6 |

Probability of a replete next resource, by current resource and number of restorers:

| Current resource | 0 restorers | 1 restorer | 2 restorers |
|---|---|---|---|
| scarce | 0.1 | 0.45 | 0.8 |
| replete | 0.25 | 0.6 | 0.95 |

| Offspring factor R | harvest (0) | restore (1) |
|---|---|---|
| next resource scarce | 0.9 | 0.75 |
| next resource replete | 1.6 | 1.15 |
| `action_cost` | 0 | 0.04 |
<!-- /generated:ecosystem-configuration -->

The coupled arm uses K above. The decoupled arm fixes the resource
probability to each row's single-restorer baseline, independent of the actions,
while retaining exactly the same R, costs, priors, and controller. The neutral
reproduction arm keeps coupled ecological feedback but sets the reproductive
weights to one. It checks that conditional focal-type offspring probability is
exactly its census frequency; realized descendant counts can still drift.

The shared uniforms per replicate and generation couple the arms: a single cue, a single
action and a single parent choice per individual, and a single resource transition. Sharing
randomness reduces variance without replacing either arm's conditional law.
The summary reports the paired mean post-initial replete-resource contrast
and final focal-type frequency contrast for coupled minus decoupled, with their
Monte Carlo standard errors. Fixation and growth outcomes depend on this
finite design; no sign or monotonicity is enforced.

## Exact independent benchmark and retained evidence

The population states have index `(individuals + 1) * resource + type_one_count`
over the counts of individuals of the first type, from none to every individual. A separate
oracle enumerates every cue, every action, the next resource and the binomial
descendant count to construct a column-stochastic square transition matrix on
the population states for each arm. Exact state laws propagate this matrix.
The manuscript publishes the state order with the initial law and the
coupled, decoupled and neutral-reproduction kernels (to the significant digits its tables declare)
as generated tables from the retained `transition` and `exact_state_law`
arrays; `tests/test_systems_report_exact.py` recomputes the exact contrasts
from those arrays independently.
The event simulation samples each physical substep from retained uniforms;
it never samples from the oracle matrix. Tests additionally check a neutral
factorization into resource probability times an independent binomial law,
single-generation Monte Carlo agreement, event reconstruction, and genetic
fixation being absorbing.

Numerical arrays retain resource/count histories, cues, actions, within-step
parent indices, external log offspring factors, uniforms, authored A/B/C/D,
the joint K kernels, oracle matrices, exact and empirical state laws,
and actual native controller posterior/score arrays. Because every newborn
starts at D, exactly the GNN posterior and action-score kernel calls of the
design table construct the reusable finite controller table. The execution receipt reports
these actual calls; it makes no claim of a native call per population event.
The production epoch is not reset by `run_ecosystem`.

## Physical cue interventions under a fixed controller

The matched action control draws each cue independently of the resource from
the authored likelihood averaged over the lifetime prior. Each inherited type
keeps its marginal action probabilities under that reference prior. The
separate uninformative-cue control makes the physical channel equal to that
same reference mixture in each resource state. Complete census enumeration
then gives the same law as routing the independent reference cue.

The signed cue comparison varies only the physical cue likelihood. A zero
level uses the independent likelihood and a positive level interpolates
toward the authored likelihood. Negative levels reverse the column deviations
and reduce their amplitude if required to keep probabilities nonnegative.
The authored reference prior gives the same cue frequencies, and therefore
the same type-specific reference action frequencies, across this family.
For the declared uniform prior over the resource states the negative endpoint exchanges
the physical resource columns and has the same reference mutual information
as the authored endpoint.

At each cue-strength level the exact enumerator constructs a census
kernel on the population states. A separate event sampler starts at the same census, uses the
configured number of trajectories per level and shares uniforms across levels. The native policy
table, resource dynamics, reproductive weights and inheritance law are fixed.
The analysis compares the final joint census law, repletion probability and
expected focal-type frequency with the zero-level law. The paired Monte Carlo
standard errors describe endpoint contrasts. The simultaneous Hoeffding bound at the family
level defined in `src/synthesis/interval_levels.py` checks all noninitial census mass coordinates across levels
and generations.

The `summary.cue_sweep` field in `ecosystem/summary.json` records cue and
action marginal errors, endpoint kernel checks, information and the census
mass acceptance bound. The `sweep_*` fields in `ecosystem/arrays.npz` retain
physical channels, exact and sampled laws, sampled census codes, contrasts
and Monte Carlo standard errors. The full producer exports
`figures/ecosystem-cue-strength` in PDF, SVG and PNG. The focused invocation
writes the arrays, summary and `figures/` into its specified output directory. See the
[usage guide](../../guides/how-to-use.md) for the offline gate that verifies these
products and the [manuscript results](../../manuscript/sections/04c_ecosystem_results.md)
for their interpretation.

A relabeling control separates cue coding from cue informativeness. Exchanging the cue labels preserves mutual information under the uniform reference prior and reverses what a fixed decoder does with the signal, so the census kernel changes. Exchanging the decoder's cue axis as well is a pure relabeling and restores the authored kernel exactly. `run_cue_sweep` records them as `relabeling_cue_only_change` and `relabeling_restoration_error`. The simultaneous Hoeffding radius is `sqrt(log(2m/alpha)/(2n))` with `n` independent trajectories per arm and `m` predeclared mass coordinates; each summary records its own `simultaneous_coordinates`.

## First loss or fixation and survival-conditioned resources

The first-passage study compares authored cues, inverted cues, and authored
cues with neutral parental sampling. It stops at the first census with zero
or a full census of copies of the first type. The exact census kernel induces a
substochastic transition among the mixed censuses, with separate exit masses
for the absorbing counts. Under neutral parents the mixing survival and exit
masses per step follow from the binomial offspring law; the study reports their
residuals instead of restating them here. Monomorphic starts record their outcome at time zero.

To find the first-generation resource distribution among cohorts still mixed
through the smaller of the landmark horizon in the design table and the configured number of generations,
reweight the first-generation mixed mass by its resource-specific future
survival likelihood. Normalize if continued mixing has positive evidence. An
unconditional resource census includes cohorts that have already exited.

The direct sampler uses the configured number of cue-to-offspring trajectories
per protocol and shares its uniforms for each generation across protocols. The `passage_exact`
and `passage_empirical` arrays in `ecosystem/arrays.npz` use protocol,
generation and outcome axes. Outcomes are continuing mixed, first focal-type
loss by that generation, and first focal-type fixation by that generation.
`passage_event_records` gives first-hit time and exit count. A time a unit
greater than the last generation and a unit exit count mark right censoring.
`passage_transient`, `passage_exit`, `passage_live_mass` and
`passage_backward` retain the restricted kernel and the forward and backward
evidence. The `passage_*_landmark` arrays contain joint masses of the
resource at the first generation and continued mixing through the horizon.

`summary.first_passage` binds the horizon, the exact-law residual, the neutral
identity residual, and the event error with its simultaneous bound. The
offline receipt replays these arrays, diagnostics and event records from the
admitted policy table and frozen design. The full run and focused producer
export `figures/ecosystem-first-passage` in PDF, SVG and PNG. The comparison
is a finite synthetic benchmark for the declared inheritance and ecological
laws.

## Every model must actually run

`audit_all_gnn_models` discovers every regular Markdown source in `models/`;
an unsupported addition fails rather than being skipped. Each categorical
model is parsed and admitted, has all supported cues conditioned by GNN, all
actions scored by GNN, and is compared with direct finite probability
formulas. A neutral complete-lifetime law and a seeded multi-step episode
exercise production execution beyond static matrix checks.

`synaptic_sequence.md` instead authors discrete phases and continuous Gaussian
channels, whose counts are in the design table, without an action space. Its actual GNN-parsed
phase/contact/prior parameters build the declared local Gaussian adapter.
A short run of observations is conditioned by the actual native GNN posterior and
compared against every latent phase path. Its audit records zero authored actions
and no EFE score: an extractor's default action count is inapplicable. This
short filtering check does not certify the separate approximate Gamma
parameter update or synaptic relocation study. All audit records include
source model hashes, admitted source/version identities, and actual native
execution counters. Invoke this audit in its own child process because it
deliberately starts a fresh receipt epoch.


## First-passage cue control and censoring extension

The first-passage panel includes the protocols of the design table: authored cues, inverted
cues, neutral parents, and uninformative cues. The last uses the zero-contrast
channel from the existing cue sweep under the same coupled world and frozen
native cue-conditioned policies. The state columns equal the authored
reference cue marginal. It does not change the physical resource transition.

Retained resource-specific mixed mass is compared with direct event counts at
every census, alongside cumulative first loss/fixation and landmark joint mass.
The complete stored first-exit record and the shorter landmark observation
record have different domains. Full-window first-passage curves continue to use
the former. `passage_horizon_records` records the observed time and cause at the
shorter limit. `censor_event_records` requires the actual final available census
as `observed_through`, separately from a raw no-exit sentinel. It rejects a
requested horizon beyond that window and cannot extend an earlier censoring
time. A biological exit at the limit is observed. A path whose first
exit occurs later is recorded at that limit as right-censored, with its later
cause unobserved. The explicit record construction does not change the
biological transition or the complete-window curves.

The known-law likelihood in the registered `ecosystem_observed_record`
equation assigns cause-specific first-hit mass to an observed exit and survival
mass through the limit to a censored record. `horizon_record_error` checks the
short-record categories against complete first-passage frequencies evaluated
at that limit. Short exact census paths independently verify the competing
exits, continued mixing and earlier resource landmark. No empirical event-time
or transition estimator is fitted. See the
[primary observation-window source review](../scholarship/observation-window-scholarship-review.md)
for the classical censoring context and access qualifications.

The separate planning extension compares future observation access under the
same authored model. The unobserved continuation uses a predictive belief;
contingent continuation uses native posterior updates on future positive-mass
observations. These continuations use the same native action scores and softmax policy-weighted
continuation. The retained arrays distinguish their values and probabilities;
this decision protocol is not installed as an inherited population controller.
