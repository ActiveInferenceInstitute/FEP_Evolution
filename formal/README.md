# Downstream finite evolution proofs

`Evolution.lean` imports upstream `FepSketches` modules: finite probability,
finite information, decision risk, active inference, information geometry,
geometric optimization, temporal inference, and finite Markov dynamics.
The upstream `controlled_markov`, `variational_duality`, `markov_blanket`, and
`native_blanket` modules enter through their closure. The runner's project import closure is the
`modules` list of the `fep_formal` entry in `config/upstream_sources.json`, and
[the counts record](../docs/counts.md) reports its length and the declaration
counts of this file.
The upstream checkout is read-only. Its required revision, Mathlib revision, and
Lean toolchain are the `fep_formal` entries of `config/upstream_sources.json`.
The authoritative repository is
[ActiveInferenceInstitute/fep_formal](https://github.com/ActiveInferenceInstitute/fep_formal),
and its finite-probability module at the pinned revision
owns the normalized law and kernel carriers. This downstream target does not
replace those definitions with a parallel local formalization.

The target prints an axiom report for each named theorem. Fresh compiler
acceptance and negative controls establish the admitted results for the current
upstream snapshot. The target states the following results.

- Nonnegative fitness reweighting with positive mean fitness constructs an
  upstream `FEP.FiniteLaw`.
- Selection with the likelihood of an observed outcome equals the upstream
  finite Bayes posterior, provided that outcome has positive evidence.
- The weighted Price identity decomposes trait-mean change into covariance
  divided by mean fitness and the weighted within-type change term.
- Centered finite variance is nonnegative and equals self-covariance.
- `selection_fitness_gain` identifies the increase in the mean of the same
  fixed fitness function as its pre-selection variance divided by its
  positive pre-selection mean. `selection_mean_fitness_nondecreasing`
  proves this increase is nonnegative, for nonnegative fitness weights.
- `mean_const` and `mean_scale` supply the finite expectation identities used
  by `selection_neutral` and `selection_scale_invariant`: identical positive
  output preserves frequencies, and a common positive multiplier cancels.
- `kernel_mean` proves the finite law of total expectation using the imported
  `FiniteKernel.predictive`, including rectangular parental/descendant carriers.
- `selection_mutation_identity` recovers selection from identity transmission;
  `selection_mutation_mean` computes the mean after selection then transmission.
- `selection_mutation_price_general` proves Price accounting for distinct parental
  and descendant carriers with independently supplied trait functions; it matches
  the rectangular transmission API in `synthesis.evolutionary_information`.
- `selection_mutation_price` proves the Price decomposition for a normalized
  transmission kernel on the same trait carrier. `selection_mutation_fitness_change`
  isolates the nonnegative selection contribution and a transmission contribution
  whose sign is unrestricted.
- `infer_select_act_transmitted_price` supplies the rectangular Price weights from
  a family of upstream infer-select-act laws. Nonnegative action–state output
  and positive population mean output license reweighting. The transmission
  kernel and the interpretation of output remain independent model inputs.

## Extended formal concordance

The extension adds the declarations of the table below rather than replacing the existing Price
and selection results. Their statements use the upstream carriers directly.
The source inventory alone does not confer proof admission: consult the fresh
compiler and axiom-control receipt for the exact source hash.

| Downstream declaration | Exact content and hypotheses | Upstream reuse |
|---|---|---|
| `selection_comp` | Successive fixed reweightings equal a single reweighting by the product of their weights. The weight functions are nonnegative; the initial and product means are positive. The latter supplies positivity of the second normalization. | `FiniteLaw`, finite normalization |
| `transmittedTrait_comp` | The expected observable under chronologically ordered kernel stages is obtained by applying the later observable map and then the earlier map. The finite carriers may all differ. | `FiniteKernel.comp` |
| `selection_mutation_changed_evaluation` | Mean change splits into fixed-weight variance gain, transmission, and descendant mean change in the evaluation function. Parent and descendant evaluation functions share a carrier. | `FiniteKernel.predictive`, existing downstream variance/Price results |
| `selection_mutation_potential_nondecreasing` | Mean potential is nondecreasing if its selection covariance is nonnegative and every kernel row has expected potential at least its parent's potential. Neither condition is automatic. | Normalized kernel and downstream Price accounting |
| `selection_joint_information_preserved` | Applying a shared channel while retaining the ancestral coordinate preserves the KL contrast between selected and ancestral laws. The reference ancestral law and every channel entry are strictly positive. | `FiniteInformation.finiteKL_joint_chain_rule` and `finiteKL_self` |
| `selection_support`, `selection_joint_sparse` | Nonnegative weights of positive mean give a selected law supported on the prior. Keeping ancestry preserves KL through any common finite channel. | `DecisionRisk.finiteKL_joint_chain_of_relativeSupport` |
| `transmission_loss`, `transmission_contracts` | Discarding ancestry loses exactly the selected-output average KL of ancestor posteriors. | `DecisionRisk.finiteKL_gap_eq_posterior` |
| `transmission_eq_iff_posterior`, `transmission_eq_iff_recovery`, `transmission_eq_iff_weights` | Loss vanishes exactly when posteriors agree on selected outputs of positive mass, when a shared reverse kernel recovers the ancestral and selected laws, or when weights coincide across occupied ancestors sharing an output. | `DecisionRisk.finiteKL_eq_iff_posterior`, `DecisionRisk.finiteKL_eq_iff_common_reverse`, and the Bayes joint identity |
| `likelihood_selection_attains_vfe` | Selection of the actual model-predicted state law by its outcome likelihood attains the model's posterior-form VFE bound. The observed outcome has positive predictive mass. | `ActiveInference.GenerativeModel`, `posteriorState`, `variationalFreeEnergy_posterior` |
| `likelihood_selection_unique_vfe` | Recognition attains that bound if and only if it equals the likelihood-selected state law. Positive evidence suffices even when the posterior is sparse, under upstream totalized finite KL. | `variationalFreeEnergy_eq_surprisal_iff` |
| `policy_posterior_eq_selection` | The actual posterior policy law is selection of the actual policy prior by exponential negative EFE weights. Upstream `FullSupport` is explicit; precision may be any real number. | `policyPosterior`, `policyPartition_pos`, `expectedFreeEnergy` |
| `infer_select_act_expected_output` | An independently supplied action/state output has expectation equal to the posterior-policy average of its policy-conditioned state expectation. | `inferSelectActJoint_factorization`, `ActionInterface`, `FullSupport` |

The first likelihood bridge uses **the model-predicted state law**, not an
arbitrary population law. Its conclusion is a conditional recovery statement:
only the specified likelihood weighting implements the specified Bayes update.
The VFE theorems reuse upstream posterior-form VFE, which is defined using
totalized real-valued `finiteKL`. Equality is separating for normalized laws,
including sparse laws, in this carrier. Interpreting the formula as ordinary
logarithmic or extended-real KL additionally requires recognition to be
absolutely continuous with respect to the posterior. The theorem does not
erase that semantic distinction or make every reproductive normalizer evidence.

The policy bridge supplies a second use of the same normalized reweighting
operator, with a different carrier and meaning. EFE policy weights do not
thereby become offspring counts. In the expected-output bridge, `output` is
specified separately from the generative model. Action and state generally
remain statistically dependent. The identity gives an **arithmetic** expected
output under `model.initialState` and its consistent action transitions. A
cue-conditioned reading requires explicitly supplying an initial law updated
for that cue. A biological offspring interpretation needs nonnegative output;
expected logarithmic growth needs positivity and further temporal assumptions.
No world-model identification or reproductive optimality follows.

The sparse transmission proofs allow zero prior mass, zero weights and
zero channel entries. An output seen only under the prior contributes
nothing to the conditional remainder. Every occupied ancestor capable
of generating that output then has zero weight. Assigning a weight to
each output that agrees with every contributing ancestor therefore
handles stochastic overlap and outputs lost under selection.
The reverse kernel recovers probability laws. It need not recover
individual ancestral identities.

## Census covariance, trait projections, and stochastic output

`covariance_predictive_decomposition` uses the imported `FiniteKernel.row`
and `FiniteKernel.predictive` to separate average within-row covariance from
covariance of row-conditional means. `selection_mutation_covariance`
specializes the antecedent law to normalized reproductive reweighting.
These statements describe an output law. They require no invertibility or
nonzero within-row variance.

`sample_average_covariance` takes a law over a nonempty finite batch and
requires a common same-draw covariance and zero covariance across distinct
draws. The covariance of batch averages is the per-draw covariance divided
by census size. `indicator_mean` and `indicator_covariance` identify the
per-draw mean and Bernoulli variance for an indicator. The independent
Wright–Fisher census satisfies the cross-draw premise, and a mixture of shared
histories can violate it. A binomial probability mass function and a diffusion
limit are separate results.

`linear_selection_normal_equations` gives the finite Lande–Arnold covariance
projection for absolute fitness with a residual orthogonal to the measured
traits. `linear_selection_price_differential` normalizes its selection-only
trait shift by positive mean fitness. The equations remain valid if the
trait covariance matrix is singular. Uniqueness, a causal interpretation,
and a response involving additive genetic covariance require further
assumptions and information about inheritance.

`infer_select_act_stochastic_output_mean` composes the actual upstream
`inferSelectActJoint` with a supplied normalized action–state output kernel.
The resulting arithmetic mean equals the existing `modelOutput` evaluated
at the conditional output means. A kernel's higher moments remain meaningful
even when those means agree. A reproductive interpretation requires specifying
its units and matching the intended sampling law.

## Exact selection–transmission contract

Let `p` be a finite normalized parental law, `w(x) ≥ 0` and
`w̄ = Σₓ p(x)w(x) > 0`. Let `K(x,y) ≥ 0` satisfy `Σᵧ K(x,y) = 1`.
The construction `selectionMutation` is the normalized descendant law

\[
p'(y)=\sum_x\frac{p(x)w(x)}{\bar w}K(x,y).
\]

For a descendant trait `z`, `transmittedTrait K z x = Σᵧ K(x,y)z(y)`.
The expectation identity in the target is

\[
\mathbb E_{p'}[z]
=\frac{\mathbb E_p[w(Kz)]}{\bar w}.
\]

For an ancestral trait `z(x)` and an independently supplied descendant trait
`y(y)`, the new general Price declaration is

\[
\mathbb E_{p'}[y]-\mathbb E_p[z]
=\frac{\operatorname{Cov}_p(w,z)}{\bar w}
+\frac{\mathbb E_p[w(Ky-z)]}{\bar w}.
\]

The functions may have different carriers and biological units must still be
made commensurable by the modeler. The identity alone does not identify a causal
inheritance mechanism.

When parent and descendant types share a carrier, the Price identity becomes

\[
\mathbb E_{p'}[z]-\mathbb E_p[z]
=\frac{\operatorname{Cov}_p(w,z)}{\bar w}
+\frac{\mathbb E_p[w(Kz-z)]}{\bar w}.
\]

Setting `z = w` gives the implemented fitness accounting:

\[
\mathbb E_{p'}[w]-\bar w
=\frac{\operatorname{Var}_p(w)}{\bar w}
+\frac{\mathbb E_p[w(Kw-w)]}{\bar w}.
\]

These are deterministic expectations. In `src/synthesis/selection.py`,
`replicator_mutator` stores a destination-by-source column-stochastic matrix,
so its entry `mutation[y,x]` corresponds to Lean's `K x y`.
`price_partition` receives the conditional descendant means as
`descendant_traits`; it does not infer ancestry from an unlabelled sample.
The subsequent Wright–Fisher multinomial realization fluctuates around its
expectation. The formal batch result covers second moments under the stated
cross-draw conditions. The exact count law is independently supplied by the
numerical model.

Mutation prevents a universal monotonicity conclusion. As a manually evaluated
counterexample, take `p = (1/2,1/2)`, fixed `w = (2,1)` and a kernel sending
every type to the second type. Mean fitness falls from `3/2` to `1`;
the variance contribution is `1/6` and the transmission contribution is `−2/3`.
This example illustrates the theorem's sign boundary; it is not an additional
machine-checked theorem in the target.

These are finite algebraic identities. They do not prove that biological
selection implements active inference, that a population minimizes a universal
free energy, or that evolution guarantees increasing fitness. The fixed-fitness
selection result includes neither mutation nor changing fitness and is not a
formalization of Fisher's fundamental theorem. Active inference
interfaces now participate in the likelihood/VFE, policy-selection, and
expected-output proofs above. The geometric optimization signature remains an
upstream reference check; its presence is not a downstream evolutionary
equivalence proof.
Upstream `finiteKL` uses totalized real division: disjoint Boolean point masses
have the value of one, not infinity. Comparisons with ordinary logarithmic numerical KL
must restrict to positive reference support.

## Reproduce

From the repository root, set the actual mounted upstream and external Lean
runtime paths, and write below a new output directory:

```sh
uv run --frozen --no-sync python scripts/run_lean_build.py "$FEP_FORMAL_ROOT" \
  --lean "$FEP_FORMAL_LEAN_BIN" --output-dir "$FEP_OUTPUT_DIR/formal"
```

The canonical compiler setting is `FEP_FORMAL_LEAN_BIN`; an explicit `--lean`
argument takes precedence. Deprecated `FEP_LEAN_BIN` remains a warned fallback
only when the canonical key is absent. A present but empty canonical value
refuses rather than selecting the legacy value or a host executable.

The runner does not install dependencies or run Lake in
upstream. It checks all admitted source, owner, toolchain, and manifest hashes against
`config/upstream_sources.json` and the pinned Git blobs. It freshly compiles
the complete project import closure into the selected output's
`imports/FepSketches` directory. This includes the direct
`information_geometry` import and the transitive `controlled_markov` module.
Every imported project module must be declared
and built before its dependent; no cached upstream `FepSketches` module is
placed in `LEAN_PATH`. Canonical owners under `src/fep_formal/formal/` and
workspace mirrors under `lean/FepSketches/` must have identical pinned bytes.
The runner separately rechecks every Lake dependency's Git HEAD against the
pinned manifest. External Mathlib and support-package caches remain inputs;
this is a fresh project-closure rebuild, not a fresh build of all Mathlib or
the entire formal catalog.
A missing dependency, wrong pin, compiler failure, or accepted false control
returns nonzero. `--output-dir` must select a new empty evidence directory;
occupied outputs and their historical receipts are preserved and refused.
Imported owner bytes and all dependency revisions are rechecked before the
final success record, so concurrent source drift cannot acquire a green receipt.
The receipt binds the actual Lean executable by `SHA-256` as well as its version
output. It also hashes every generated project artifact: the upstream
modules' public, private, server, IR and IR-signature objects, and the
downstream public object. This preserves the auxiliary-object custody that a
public `.olean` hash alone does not describe.

The default receipt is `output/revision/formal/summary.json`; `build.log`
contains qualified signatures and `#print axioms` for the downstream results.
`Evolution.olean` is the compiled artifact. `FalseControl.lean` deliberately
asserts `0 = 1`; its rejection is retained in `negative-control.log`.

The runner now requires axiom reports for the downstream theorem inventory and
permits only `propext`, `Classical.choice`, and `Quot.sound`. Missing reports or
additional axioms fail admission. `AxiomControl.lean` deliberately compiles a
theorem from `untrusted : False`; its compilation must succeed and the axiom
audit must reject it. `axiom-control.log` and `axiom_control_rejected` retain
that distinction. Compilation alone does not establish proof admission.

All declared downstream theorem and lemma names are discovered from
`Evolution.lean`, and each must have its own `#print axioms` report. Adding a theorem without
adding its report therefore fails the gate; duplicate reports also fail rather
than allowing a first acceptable report to conceal a later untrusted dependency.
Git subprocesses have closed standard input, and the runner neither fetches dependencies nor alters an
upstream checkout.

## Current software identity and native information interface

The admitted main-branch source snapshot is the canonical implementation
recorded in `config/upstream_sources.json`, with its verification time. Upstream
`CITATION.cff` declares the software version recorded in that file. Its
[concept DOI](https://doi.org/10.5281/zenodo.23196891) covers the software.
The [archived software](https://doi.org/10.5281/zenodo.23631895) predates
the pinned source and lacks declarations used here. Its preferred
article citation uses
[10.5281/zenodo.23607007](https://doi.org/10.5281/zenodo.23607007).
The modules of the import closure, toolchain file and Lake manifest match
the owners at the pinned source revision. The source commit, software archive, article,
Lean toolchain and Mathlib revision record separate parts of the provenance.

Current `finite_information` also exports `klDiv_finiteWeightMeasure`, an actual
Mathlib-native `InformationTheory.klDiv` formula for finite Dirac measures under
nonnegative weights and positive reference support on every occupied source
atom. The target prints this qualified interface as a reference check. It does
not equate the unrestricted totalized `finiteKL` with ordinary extended-real KL;
measure normalization and absolute continuity remain explicit assumptions.

## Open obligations

The following remain research tasks, not consequences of the finite proofs:

| Proposed extension | Additional objects and obligations |
|---|---|
| Drift and finite-population Price accounting | A multinomial probability law, conditional expectations, covariance and finite-sample residuals |
| Frequency-dependent selection | A specified state-dependent fitness map; no fixed-fitness monotonicity transfer |
| Environmental change | The supplied changed-evaluation term is now an algebraic theorem; deriving the evaluation process from observed ecological dynamics remains open |
| Long-run stochastic growth | Positive random reproduction, integrability and ergodicity assumptions; distinguish arithmetic from geometric growth |
| Variational inference as a reproductive mechanism | An observed GNN policy process and an independently specified behavior-to-offspring map |
| Information/fitness bounds | Positive-support KL semantics, environmental distribution and actual payoffs; distinguish information value from guaranteed benefit |
| Ecological inheritance and niche construction | An explicit joint organism–environment transition, ancestry and ecological feedback |
| Multilevel or cultural transmission | Group membership, reproductive units and a conditional transmission kernel at each level |

The theorem inventory in the manuscript is generated from this target. A
source change requires fresh compilation and fresh receipts before its results
can be described as checked for that revision.

## Nested coarse dynamics

The finite matrix results use the pinned Mathlib matrix library. The earlier
probability and active-inference results use the imported fep_formal carriers.

- `rg_composed_lift_resolves` and `rg_nested_projection_absorption` establish
  the composed right inverse and absorption of the final projection by the
  intermediate projection. They require right-inverse identities on the
  declared finite state spaces.
- `rg_discarded_intermediate_factors` factors the difference between the
  intermediate and final projections through the intermediate space.
- `rg_two_lag_defect` and `rg_nested_two_lag_defect` identify the difference
  between direct fine evolution and a coarse lift reinserted between lags.
  The nested version splits this difference into signed matrix terms.
- `rg_intertwining_lag_recovers` proves exact recovery over consecutive lags for every
  earlier fine propagator when the later propagator intertwines with the
  observed coarse map and the lift is a right inverse.

These algebraic results take input propagators as matrices. The analytical
continuous-time argument supplies the semigroup relation for a fixed
generator and clock. Numerical residuals and biological state sufficiency
require separate tests.

## Exact conditioning on a coarse readout

`weightedFibre` sums the fine prior times an observable over a block of a
deterministic readout. `coarseWeight` divides the fibre numerator by the
pushed-forward prior mass, with value zero on a null block. Multiplication
by the coarse prior recovers the numerator even when the block is null.
These weights preserve the fine selection normalizer, so
`map_selection_coarseWeight` proves that selection followed by readout equals
coarse selection by these conditional weights. It requires nonnegative
weights and a strictly positive fine normalizer.

`coarseWeight_prior_independent_iff` characterizes a fixed coarse weight on
all occupied blocks across all fine priors. This holds exactly when the fine
weight factors through the readout. The converse tests point-mass priors on
each fine state. `coarseWeight_comp` proves the tower property for
nested deterministic maps using the intermediate prior pushforward. The
weights compose even when either readout has null blocks.

`coarseObservation` forms an actual upstream `FiniteKernel` by applying this
averaging to each component of the observation row. A null block gets an
arbitrary normalized fallback row. `coarseObservation_predictive` preserves
the entire predictive evidence law. At positive evidence,
`map_posterior_coarseObservation` proves that Bayes on the coarse prior
agrees with the upstream fine posterior pushed through the readout. In a
multistep model the conditional emission weights use the fine predictive
law for that step. Dynamic closure is covered by the separate hypotheses
of the nested coarse dynamics results.

## Partition information and coarse variational free energy

The partition proof reuses the admitted fep_formal deterministic pushforward
and full-reference-support finite KL formula. It assumes positive coarse
block masses under each law, positive fine masses for the reference law,
and a supplied normalized conditional lift with the displayed pointwise
factorization. The variational corollary retains the same evidence in the fine
and coarse scores and uses the posterior as the reference for the lift.

The temporal budget compares the endpoint decompositions. Coarse KL grows
exactly when loss of the unresolved conditional term exceeds contraction of
fine KL. A lifted initial law gives coarse contraction when the fine process
contracts and the final unresolved term is nonnegative. The matrix
exponential and the sparse finite KL cases are handled in the analytical and
numerical treatments.

The `rg_coarse_KL_*` declarations and `pairedRead_competing_prevalence_sharp`
are algebraic corollaries over the reals. The caller supplies the partition
splits or masses as hypotheses, and these declarations add no KL content of
their own; the KL content enters only through `finiteKL_partition_reference_lift`
and `coarse_vfe_reference_lift_gap`.

## Finite-horizon survival and Doob conditioning

For a normalized transition kernel `k` and a nonnegative terminal weight `w`,
`transmittedTrait k w` is the backward weight on the source states. The
`doobKernel` weights each transition by its destination weight and divides by
the backward weight of that row. When the backward weight is zero the input
requires a fallback probability law. `doobKernel_mul_weight` proves the
weighted-row equation in every row, including zero-weight rows. Such rows
carry zero mass after the source prior has been reweighted.

`joint_doob_eq_selection` equates the joint obtained from the tilted source
and conditioned transition with terminal reweighting of the original joint.
`predictive_doob_eq_selection` recovers the weighted terminal marginal.
When the weights lie in the unit interval, `survivalObservation` interprets
them as the true outcome probabilities of a binary channel.
`survival_evidence_eq_backward_mean` identifies the evidence, and
`predictive_doob_eq_survival_posterior` identifies the terminal marginal with
the actual `fep_formal` Bayes posterior at positive evidence. A killed process
can be represented by a normalized transition on states including an absorbing
cemetery state and an endpoint indicator of survival.

`doobKernel_two_step_weight` proves cancellation of the intermediate backward
weight along each path of successive transitions, including paths through a null row.
`doobKernel_comp_of_positive` sums that identity to recover the directly
conditioned composite on every source row of positive terminal weight. This
is a finite-horizon statement. A time-homogeneous conditioned process for
an eventual event requires the corresponding harmonic weight.

`map_doobKernel_of_fibre_weight` proves rowwise coarse recovery under
conditions that the next sentence states. The fine dynamics must already push forward to the declared
coarse transition, and terminal weights must factor through the coarse label.
On rows with positive backward weight, conditioning may then be performed
before or after projection with the same coarse result. The theorem leaves
arbitrary fallback rows unconstrained when the conditioning probability is
zero.


## Stepwise path conditioning and a finite event-preservation test

`pathJoint` retains the initial, intermediate and terminal states for
possibly different finite kernels. The downstream additions are:

| Declaration | Contract |
|---|---|
| `mean_pathJoint_endpoint_weight` | Endpoint expectation is the initial expectation of the backward weight propagated through the whole path. |
| `joint_doob_two_step_eq_selection` | A positive global endpoint mean permits an initial tilt and successive Doob transitions to reconstruct the entire endpoint-selected path law. |
| `joint_doob_two_step_fallback_invariant` | Changing either null-row fallback leaves that conditioned path law identical. |
| `doobKernel_of_harmonic` | A nonnegative harmonic weight gives the homogeneous row on each positive-weight source. |
| `doobKernel_comp_of_harmonic` | Such steps compose to the Doob transform of the composed kernel on positive rows, with the same weight. |
| `weighted_block_preservation_iff_rowwise` | Preservation of unnormalized event-weighted block masses for every preparation is equivalent to testing each fine source and target block. |

Every added theorem has its own `#print axioms` command. A successful fresh
compiler/axiom receipt, rather than this inventory, admits the declarations.
The block criterion is algebraic and holds even for signed weights; a
probabilistic event interpretation additionally requires weights in the unit interval.
Arbitrary nonnegative weights retain their interpretation as unnormalized tilts.
Its proof tests point-mass laws for necessity and uses linearity for sufficiency.
The source and target labels may be different, with finite target and source
coarse carriers and decidable equality. No lumpability of an unweighted kernel
alone implies the weighted criterion.

The Python count-chain helpers preserve the row-source convention, while the
RG code uses source columns. `deadline_fixation_probabilities` returns every
backward message including the terminal indicator. `eventual_fixation_probabilities`
solves the transient absorption system with all pure states absorbing. Each
refuses a changed fixation event under mutation. Explicit null-row results and
zero-global-evidence refusal are different cases. All arrays remain finite
floating-point calculations; the Lean declarations concern exact real laws.

### Upstream temporal and weighted dynamics integration

Every public named theorem in `Evolution.lean` is axiom-audited; the manuscript
inventory and the equation-to-theorem crosswalk are generated from that file.

The `fep_formal` revision pinned in `config/upstream_sources.json`
supplies `temporal_inference` and `finite_markov_dynamics`, with
`controlled_markov` in their complete import closure. Existing public joint and
composed-step path selection signatures reuse `terminalTiltJoint_normalizer`,
`terminalTiltJoint_eq_smoothing`, `terminalTiltTwoStepPath_eq_smoothing`, and
`terminalTiltTwoStepPath_fallback_invariant`. The weighted block criterion reuses
`weightedBlockMass_forall_laws_iff_rowwise`. The additional public
`conditional_equal_evidence_differs` witness reuses
`bool_conditional_equal_evidence_differs`: matching normalized conditional
readouts does not imply preservation of event evidence. Every named public
theorem remains included in the runner's compiler and axiom audit.


## Administrative horizons as finite observation maps

`PassageRecord window Cause` distinguishes a recorded census/cause pair from
an administratively censored record. `censorAt horizon` retains an event at
or before that census and maps a later recorded event to censoring. This
observation map leaves the physical process unchanged. A finite law on these
records is supplied, rather than inferred from these algebraic declarations.

| Declaration | Observation contract |
|---|---|
| `finiteLaw_map_comp` | Finite deterministic pushforwards compose exactly. |
| `censorAt_nested`, `censorAt_map_nested` | Observing at a later horizon and then censoring earlier gives the entire earlier record and its law. |
| `deadlineCauseWeight_after_censor` | Each cause-specific deadline indicator is measurable from the record at that deadline. |
| `deadlineCause_evidence_censor` | That projection preserves the probability of each competing event by the deadline. |
| `deadlineCause_conditioning_censor` | At positive event probability, conditioning and horizon projection give the same observed conditional law. |
| `censorAt_observed_deadline` | Events exactly at the deadline remain observed, including an initial event at census zero. |
| `later_deadline_not_recoverable_from_censoring` | No universal likelihood on an earlier censored record reconstructs a later deadline event. |

The impossibility result compares a recorded event at the later deadline with
a censored record. The recorded and censored records produce the same earlier observation, while their
later event indicators differ. Consequently, recovering a later event from
earlier data requires additional information or a declared process model.
This statement concerns administrative observation. It does not estimate an
empirical censoring mechanism or license independent-censoring assumptions.
The numerical study separately checks full short-path laws and cause-specific
event probabilities. The compiler and per-theorem axiom audit admit only the
finite propositions displayed here.

## Paired reads and latent cause calibration

`pairedRead_prevalence_identified` instantiates the imported
`FEP.TemporalInference.pairedRead_prevalence_of_specific` to recover a latent cause mass from the product of the observed
marginals divided by their positive overlap. Each detection is specific to
the cause, and the paired likelihood is the pointwise product of the
read weights. `pairedRead_calibration_unique` shows uniqueness of prevalence
and the sensitivities among models satisfying this factorization.

`pairedRead_competing_prevalence_sharp` gives the interval when the cause
union masses and the combined latent mass are fixed. Each point has
nonnegative unobserved mass for each cause, and an infeasible point would
require a negative joint miss. This is an identification interval for
exact record probabilities under the stated specificity and combined-mass
assumptions. It does not encode sampling intervals or estimate detection
dependence from the records.

## Sufficient observations and the smoothing normalizer

`map_forwardBackwardSmoothing_of_pullback` uses the imported
`FEP.TemporalInference.forwardBackwardSmoothing` on each carrier. A
nonnegative fine backward message must be the pullback of the declared
coarse message. If the fine evidence is positive, the coarse evidence is
positive and smoothing followed by readout yields the same law as readout
followed by smoothing. Unoccupied states and unused readout labels are
allowed. The existing same-deadline conditioning theorem specializes this
transport identity.

`smoothingNormalizer_preserved_forall_iff` characterizes equality of the
normalizer for every preparation. Necessity follows by evaluating point-mass
laws. Sufficiency follows by transporting the finite sum. The algebraic
criterion permits signed weights, while the smoothing construction requires
nonnegative weights and positive evidence. The all-preparation criterion
gives `later_deadline_evidence_not_recoverable` for strict horizon censoring.
