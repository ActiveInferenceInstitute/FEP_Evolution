# Formal domains, objective alignment, and the next proof obligations

The checked evolutionary target concerns normalized finite laws and explicit
reproductive and transmission maps. The current source cut admits the downstream
theorems listed in the generated inventory, using freshly compiled project imports
at the `fep_formal` revision, Lean toolchain, and Mathlib revision recorded under
`fep_formal` in `config/upstream_sources.json`. The formal receipt retains each
theorem's permitted-axiom report and the negative controls. That receipt
applies to the tested release tree. Each later source cut requires its own
fresh-import compiler and axiom-control receipt. The
[formal guide](../../formal/README.md) defines the gate. The
[selection-information guide](../research/evolutionary-information.md) gives the implemented
logarithmic calculations.

## Trace the imported interfaces to the numerical model

The [inherited sensory model](../../models/evolution_agent.md) gives a concrete
carrier correspondence. Its categorical state prior `D` supplies a finite
initial law. Each action slice `B[:, :, a]` supplies a normalized transition
kernel, and `A` supplies the likelihood kernel. Lean uses a source-first
kernel `K(s,s')` or `K(s,o)`, while the numerical arrays store the destination
on the first axis. The local preference vector supplies a finite outcome law
after normalizing the authored utilities. Production uses single actions as
candidate policies and a uniform policy prior. The upstream
`FEP.ActiveInference.GenerativeModel` keeps the policy prior as an explicit law.

| Step | Pinned formal owner | Downstream evidence |
| --- | --- | --- |
| Condition on a supported cue | `FEP.FiniteKernel.posterior` and `FEP.ActiveInference.posteriorState` | `Evolution.selection_eq_posterior` and independent numerical posterior/evidence parity for the authored GNN models |
| Evaluate a single-step action | `FEP.ActiveInference.expectedFreeEnergy_eq_negPragmaticValuePlusEpistemicValue` | Native GNN raw utility plus mutual information with a sign and utility normalization convention recorded in the [GNN integration guide](gnn-current-integration.md) |
| Select a policy law | `FEP.ActiveInference.policyPosterior` | `Evolution.policy_posterior_eq_selection` and complete numerical policy-odds comparisons under the stated priors |
| Average an output under the agent joint | `FEP.ActiveInference.inferSelectActJoint_factorization` | `Evolution.infer_select_act_expected_output` for a supplied arithmetic output observable |
| Carry reproductive weights through inheritance | `FEP.FiniteKernel.predictive` | `Evolution.selection_mutation_price_general` on possibly distinct ancestral and descendant carriers |

A current-state cue update in the GNN controller conditions its current prior.
To instantiate `posteriorState` for that same step, supply the prior as the
Lean predicted state, for example by using an identity transition. A
post-transition cue update instead uses the corresponding policy prediction.
For an independent world with different initial, cue or transition laws, use
that world to evaluate the reproduction map. The downstream `infer_select_act_transmitted_price` declaration connects a
supplied agent-joint output map to rectangular Price accounting. Biological
application depends on a separately justified world and offspring law.

## Separate census dependence and inherited response

A finite offspring kernel gives a conditional trait distribution. Conditional
means and covariances enter the law of total covariance on its destination
carrier. The checked batch identity requires a common within-draw covariance
and zero covariance across distinct draws. In the ecosystem example those
cross terms vanish after conditioning on the realized joint history. Averaging
over the history restores marginal covariance between offspring slots. The count kernel
and retained census moments check that distinction with native GNN action laws.

The selection normal equations constrain a regression coefficient through the
phenotypic covariance. Under rank deficiency the projection can be fixed while
coefficients remain nonunique. Predicting an inherited change additionally
requires the additive covariance and a transmission model. The controlled
vocabulary qualifies these as finite biological roles through the
[ontology concordance](ontology-concordance.md).

## Keep the optimization domains distinct

| Layer | Objects held fixed for the comparison | Object updated or compared | What must connect it to the next layer |
|---|---|---|---|
| State inference | A generative model, prior, and observed outcome with positive evidence | A recognition law on hidden states; finite Bayes is its exact posterior | A prediction and action interface |
| Action selection | Belief, predictive kernels, strictly positive preferences, action precision, and action prior | A distribution on actions evaluated by the specified single-step EFE | A supplied world model and a behavior-to-offspring map |
| Episode reproduction | World cue and transition laws, positive offspring multipliers, and finite action costs | A distribution of realized log offspring factors | A choice of arithmetic or geometric aggregation and a definition of reproductive units |
| Population selection | An ancestral type law and supplied nonnegative weights with positive mean | Relative type frequencies after selection and transmission | An explicit inheritance kernel and, for stochastic descendants, a sampling law |
| Population histories | A specified environment and population transition process | A law on paths or a long-run growth quantity | Integrability, environmental statistics, and any required ergodicity assumptions |

The recognition, action, type, and path laws live on different carriers. A
variational description at a given layer does not identify its objective with an
objective at another. The native GNN controller supplies posterior and action
computations; the experiment separately supplies offspring multipliers and
costs. In particular, the controller does not learn its reproductive objective
merely because the updates use normalized exponential weights.

The current geometric bridge uses the exponential of expected episode log
offspring. Expected offspring is a different arithmetic quantity. Their Jensen
gap is an accounting distinction, not evidence that a particular aggregation is the
correct reproductive mechanism for every organism or population. The
[Kelly](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x) and
[within-generation offspring-variance](https://doi.org/10.1093/genetics/76.3.601)
questions therefore remain model dependent.

There is still a precise shared mathematical construction. A prior law tilted
by a finite score minimizes relative entropy minus expected score on its
supported simplex. For action selection the score is negative precision times
EFE and the prior is an action prior; for finite-log population selection the
score is the supplied log reproductive weight and the prior is the ancestral
type law. Positive observation likelihoods can supply a log-likelihood score
for state inference. The carriers, scores, and normalizers change between
these uses. The algebraic Bayes-selection theorem also permits zero
likelihoods that remove occupied ancestral types; that case lies outside the
strictly positive finite-log support-preservation contract. A common Gibbs
form therefore establishes a conditional structural correspondence without
identifying the biological meanings of its inputs.

The extension instantiates this correspondence in the actual upstream
`ActiveInference.GenerativeModel`. Likelihood selection of its
`predictedState` attains the posterior-form `variationalFreeEnergy` bound and
uniquely characterizes equality, at positive predictive evidence. These
declarations use the actual upstream `posteriorState` and VFE theorems rather
than a replacement local recognition model. Sparse posteriors are allowed in
the upstream totalized real `finiteKL` carrier; ordinary logarithmic or
extended-real semantics additionally require recognition to be absolutely
continuous with respect to that posterior.

The actual upstream `policyPosterior` is also identified with selection of the
actual `policyPrior` by exponential negative-EFE weights, under its explicit
`FullSupport` contract. The formal identity permits arbitrary real precision;
the behavioral interpretation of precision as nonnegative is an additional
modeling choice. This policy identity does not prove the reproductive-policy
alignment criterion below and does not identify EFE weights as offspring.

Finally, `infer_select_act_expected_output` integrates an independently supplied
action–state output over the actual upstream `inferSelectActJoint`. It equals
the policy-posterior average of output under each consistent policy-conditioned
state prediction. This is arithmetic expectation under the **agent model's**
initial law and transitions. Cue conditioning requires explicitly supplying
the cue-updated initial law. The output map must be nonnegative to represent
offspring; expected log growth needs positivity and additional temporal
assumptions. Action and state can remain dependent, and no identification with
an independently supplied world law follows.

## An exact alignment condition for finite action policies

Fix a cue with positive probability under the supplied world model and with
positive evidence for the agent's observation update. Let
\(V_{\mathrm{rep}}(a,o)\) be expected episode log offspring if action \(a\)
is assigned after that cue:

\[
V_{\mathrm{rep}}(a,o)=\sum_{s,s'}\rho^*(s\mid o)
B^*(s'\mid s,a)\{\log R(s',a)-k(a)\}.
\]

Here \(\rho^*\) is the world posterior obtained from the world initial law
and cue kernel. It need not equal the agent's recognition law. The formula is
an evaluation within a supplied world model, not identification of an
intervention distribution from observational data.

The implemented uniform-prior EFE policy has action log odds

\[
\log\frac{\pi_g(a\mid o)}{\pi_g(b\mid o)}
=-\gamma\{\mathcal G_g(a;o)-\mathcal G_g(b;o)\}.
\]

For comparison, define a hypothetical entropy-regularized reproductive policy
\(\pi^{\mathrm{rep}}(a\mid o)\propto
\exp\{\eta_{\mathrm{rep}} V_{\mathrm{rep}}(a,o)\}\), with uniform action prior and finite
nonnegative precision \(\eta_{\mathrm{rep}}\). The policies are equal exactly when

\[
-\gamma\{\mathcal G_g(a;o)-\mathcal G_g(b;o)\}
=\eta_{\mathrm{rep}}\{V_{\mathrm{rep}}(a,o)-V_{\mathrm{rep}}(b,o)\}
\quad\text{for every }a,b.
\]

To derive the criterion, divide each Gibbs policy by its value at a reference
action, cancel its partition function, and take logarithms. Equal differences
imply proportional positive weights; normalization then makes the laws equal.
The criterion compares all finite action odds, rather than only a shared
maximizer. At zero precision the corresponding policy is uniform. Different nonuniform action priors add their log-prior odds. To compare
complete laws, first check that their positive policy supports agree, then
compare odds on that common support. The upstream `FullSupport` contract
concerns the predicted state, outcome and preference laws and permits
zero-mass entries in the policy prior.

This is a new analytical comparison, not an implemented reproductive policy,
a fitted alignment test, or an additional theorem in `Evolution.lean`.
Changing the external offspring table while holding the agent model fixed can
change reproductive values without changing EFE action scores. Such a
perturbation is an immediate discriminating test of an asserted objective
identification. EFE's derivation and interpretation remain conditional on the
chosen generative construction; see [Whence the Expected Free Energy?](https://doi.org/10.1162/neco_a_01354).

## The information lost by transmission is conditional information

Let \(q_g=p_g e^{L_g}/\mathcal Z\) for finite log weights, and let
\(K_{hg}\) be a nonnegative column-stochastic transmission kernel. Selected
and ancestral laws have the same positive support. For an output with positive
selected mass, define the ancestral posteriors

\[
q(g\mid h)=\frac{K_{hg}q_g}{(Kq)_h},\qquad
p(g\mid h)=\frac{K_{hg}p_g}{(Kp)_h}.
\]

The exact chain-rule expression for the loss is

\[
D_{\rm KL}(q\Vert p)-D_{\rm KL}(Kq\Vert Kp)
=\sum_{h:(Kq)_h>0}(Kq)_h
D_{\rm KL}\bigl(q(\cdot\mid h)\Vert p(\cdot\mid h)\bigr).
\]

For a direct finite derivation, form the joint laws \(q_gK_{hg}\) and
\(p_gK_{hg}\). Cancel the common channel on occupied joint atoms to recover
the ancestral divergence. Alternatively factor each joint mass into its output
marginal and ancestral conditional; expanding the logarithm gives the displayed
marginal divergence and conditional remainder. Every term is finite here
because the tilted law has the same support as its ancestor law.

The data-processing inequality follows from nonnegativity of each conditional
divergence. Equality holds exactly when the ancestral conditional laws agree
for every output with positive selected probability. Equivalently, the
selected-to-prior ratio is constant among the occupied ancestors capable of
producing each such output. For a deterministic partition, log reproductive
weights must be constant within every occupied output block. The channel can
discard type identity while retaining all information about this particular
selection contrast. Identical-column transmission erases the contrast; identity
transmission preserves it.

The numerical API computes the difference between ancestral and transmitted
divergences. An independent test computes the conditional remainder directly
for identity, sufficient and mixed partitions, and erasure, including an
unoccupied output. A separate control uses direct weights to test an output
reachable only before selection and an overlap that produces positive loss.

The Lean proof starts from general nonnegative reproductive weights of
positive mean. `selection_support` gives \(q\ll p\). The relative-support
chain rule gives joint preservation, and
`FEP.DecisionRisk.finiteKL_gap_eq_posterior` gives the displayed loss.
The theorem `transmission_eq_iff_weights` identifies a weight per output,
\(v_h=\bar w(Kq)_h/(Kp)_h\) whenever \((Kp)_h>0\).
Loss vanishes exactly when \(w_g=v_h\) for every pair with
\(p_g K_{hg}>0\). This includes outputs with zero selected mass, where
every contributing ancestor has weight zero. Outputs absent even from
the ancestral law impose no constraint. The same criterion permits a
common reverse kernel to reconstruct the ancestral and selected laws. This need not
identify which ancestor produced a particular descendant.

## Changing the function used to evaluate fitness

Assume the same finite type carrier before and after transmission. Let
\(p^+=K\operatorname{Sel}(p,w)\), \(\bar w=\mathbb E_p[w]>0\), and let
\(w^+\) be the next evaluation function, expressed in commensurable offspring
units. Adding and subtracting \(\mathbb E_{p^+}[w]\) gives

\[
\begin{aligned}
\mathbb E_{p^+}[w^+]-\mathbb E_p[w]
={}&\frac{\operatorname{Var}_p(w)}{\bar w}
+\frac{\mathbb E_p[w(K^\mathsf T w-w)]}{\bar w}\\
&+\mathbb E_{p^+}[w^+-w].
\end{aligned}
\]

The contributions are fixed-function selection, transmission under that same
function, and changed evaluation. Only the first has the stated nonnegative
sign. The last can represent an externally changing environment or a modeler's
changed evaluation rule; assigning it a biological cause requires further
observations and a specified organism–environment mechanism. When the carriers
differ, subtracting evaluation functions requires an explicit comparison map;
the rectangular Price theorem instead compares independently supplied parental
and descendant observables directly.

Frequency dependence also changes the evaluation function: evaluating a
state-dependent weight map at the new population generally contributes to the
last term. Separating this contribution from an environmental contribution
requires a declared intermediate counterfactual evaluation. Their attribution
can depend on the order of that decomposition when the map has interactions;
the total identity does not supply a unique causal partition.

This display is the downstream
`selection_mutation_changed_evaluation` declaration, using the existing
fitness-change theorem and expectation linearity. It is admitted in the
fresh-import receipt. The result accounts for supplied evaluations on the same
carrier. The sign of total change depends on the supplied transmission and
next evaluation.

## Composition and a conditional potential regime

`selection_comp` identifies successive fixed reweightings with a single
reweighting by their pointwise product. The weight functions are nonnegative,
the first mean is positive, and the product has positive ancestral mean. These
conditions also establish the second stage's positive normalizer. The theorem
does not assert that state-dependent or history-dependent weights can be
reordered without changing their evaluation.

`transmittedTrait_comp` uses actual upstream `FiniteKernel.comp` to propagate
an observable through successive transmission stages, allowing different finite
carriers. Chronological state transport and reverse-order observable evaluation
therefore retain the existing Price interface without introducing another kernel
implementation.

`selection_mutation_potential_nondecreasing` supplies a sufficient monotonic
regime: the potential has nonnegative selection covariance and each transmission
row has expected potential at least its parental value. Positive mean selection
weight and a common potential carrier remain explicit. Neither covariance nor
row-wise preservation is supplied by normalization or by an EFE objective.

## Complete downstream assumption crosswalk

Every row below uses the finite carrier imported from `fep_formal`. The
inventory lists source declarations. The fresh compiler and axiom receipt
determines which are admitted for a given source cut.

| Declarations in `Evolution` | Additional hypotheses | Exact conclusion and boundary |
|---|---|---|
| `mean_const`, `mean_scale` | A normalized finite law; real observable and scalar | Constant and scalar expectation laws; no reproductive mechanism |
| `variance_nonnegative`, `variance_eq_covariance` | A normalized finite law; finite real weight function | Nonnegative centered variance and equality with self-covariance |
| `selection_neutral`, `selection_scale_invariant` | Positive constant output, or admissible weights and a positive common multiplier | Neutrality and relative-scale invariance; no absolute offspring-scale identification |
| `selection_eq_posterior` | Weights equal a specified kernel likelihood; observed outcome has positive evidence | Equality of the selected law and that Bayes posterior; arbitrary fitness is not identified as an observation likelihood |
| `selection_mean`, `selection_fitness_gain`, `selection_mean_fitness_nondecreasing` | Nonnegative weights and positive mean; the gain evaluates the same weight function before and after pure selection | Exact selected expectation and variance gain; no transmission, changing-fitness, or long-run guarantee |
| `weighted_price` | Admissible selection weights; supplied parental and assigned descendant traits on the ancestral carrier | Exact weighted covariance and trait-change accounting; no causal ancestry estimation |
| `kernel_mean`, `selection_mutation_identity`, `selection_mutation_mean` | A normalized finite transmission kernel; selection hypotheses when selection is present; identity recovery uses decidable equality | Total expectation, identity recovery, and selected transmitted means; deterministic expectation is distinct from a random descendant sample |
| `selection_mutation_price_general`, `selection_mutation_price`, `selection_mutation_fitness_change` | Admissible selection and normalized transmission; the general Price theorem has distinct carriers and independently supplied traits; fitness change uses a common carrier and fixed evaluation function | Rectangular and same-carrier Price identities; transmission contribution has unrestricted sign |
| `selection_comp` | Nonnegative stage weights; positive first and product ancestral means | Successive fixed reweightings equal product reweighting; changing the weight evaluation between stages is a different process |
| `transmittedTrait_comp` | Successive normalized finite kernels and a real descendant observable | Compositional total expectation on possibly different carriers |
| `selection_mutation_changed_evaluation` | Admissible selection and a normalized same-carrier kernel; supplied earlier and later evaluations | Variance gain, fixed-evaluation transmission, and changed-evaluation terms; no sign for the latter terms |
| `selection_mutation_potential_nondecreasing` | Admissible selection, nonnegative covariance with the potential, and every row's expected potential at least its parental value | Nondecreasing mean potential under those sufficient assumptions |
| `selection_joint_information_preserved` | Admissible selection; strictly positive ancestral reference and strictly positive shared channel | KL contrast preserved on the paired ancestor–output carrier |
| `selection_support`, `selection_joint_sparse` | Nonnegative weights of positive mean and any shared finite channel | Relative support of selection and joint KL preservation |
| `transmission_loss`, `transmission_contracts` | Same hypotheses, arbitrary fallback probability laws for undefined conditionals | Exact conditional remainder and output contraction |
| `transmission_eq_iff_posterior`, `transmission_eq_iff_recovery`, `transmission_eq_iff_weights` | Same hypotheses | Equivalence of zero loss, posterior agreement on occupied selected outputs, common reverse recovery and constancy of weights for occupied ancestors sharing an output |
| `likelihood_selection_attains_vfe`, `likelihood_selection_unique_vfe` | Actual upstream generative model, policy, and outcome with positive predictive evidence | Likelihood-selected model prediction attains and uniquely identifies its posterior-form VFE bound in the upstream totalized finite-KL carrier |
| `policy_posterior_eq_selection` | Actual upstream generative model and `FullSupport`; any real precision | Exact prior-weighted exponential-EFE policy reweighting; no reproductive objective identification |
| `infer_select_act_expected_output` | Actual upstream `FullSupport` model, a consistent `ActionInterface`, and a separately supplied action–state output | Arithmetic model-predictive output expectation; no world-model, long-run growth, or offspring-optimality claim |
| `infer_select_act_transmitted_price` | A `FullSupport` model and consistent action interface per ancestor, nonnegative supplied outputs of positive population mean, a finite transmission kernel, and separate parental and offspring traits | Source target for composing model-predictive arithmetic weights with rectangular Price accounting. Admission is receipt-bound. |

Upstream reference checks, the analytical displays in this document, tested
floating-point identities, and the downstream axiom-audited declarations are
different evidence categories. The admitted theorem count must not grow merely
because an additional equation, imported name, or numerical witness is added.

## A bounded logarithmic proof route

1. Construct the nonempty positive-support subtype of an ancestral finite law.
   Restrict supported candidate laws to that carrier and prove normalization.
2. Define finite exponential weights there, prove positive finite partition,
   and identify the tilted law with the existing algebraic `selection`.
3. Prove the pointwise logarithmic ratio on positive occupied atoms. State
   explicitly how zero candidate mass contributes through continuous entropy
   terms rather than applying a logarithm identity at zero.
4. Reuse `weighted_klFun_eq_log_score` and
   `finiteKL_eq_crossEntropy_sub_entropy` on the supported carrier, where their
   strict reference-support hypotheses hold. Connect the normalized supported
   result to `klDiv_finiteWeightMeasure`; do not identify unrestricted totalized
   real `finiteKL` with extended-real KL on support violations.
5. Derive the selection-information and candidate-gap identities. Nonnegativity
   and `finiteKL_eq_zero_iff` then supply minimization and uniqueness within the
   supported simplex. These target statements remain unadmitted until compiled
   and individually axiom audited.
6. Keep the mathematical support theorem separate from floating-point support
   loss. Log-space residuals, overflow refusals, and underflow controls belong
   to implementation validation; a real-number identity alone does not verify
   the numerical algorithm.

This route reuses canonical upstream owners and the downstream selection
operator. It introduces no replacement generative-model implementation and
requires no new axioms. Empirical claims would still need a specified
reproductive unit, actual offspring observations, environmental interventions,
and independent evidence for inheritance and model calibration.

A development build is not a substitute for the release gate: the final
publication receipt must freshly rebuild the selected upstream project closure
and bind the integrated source.


## Path-law and event-preservation extension

The finite terminal-conditioning bridge now includes the full composed-transition
path, through `pathJoint`, `mean_pathJoint_endpoint_weight`,
`joint_doob_two_step_eq_selection` and
`joint_doob_two_step_fallback_invariant`. The hypothesis is positive **global**
initial endpoint weight. Intermediate null rows require no positivity
assumption: their arbitrary fallback is multiplied by zero supported path mass.
`doobKernel_of_harmonic` and `doobKernel_comp_of_harmonic` specialize to the
homogeneous eventual-absorption setting without replacing a deadline message
by a harmonic one.

`weighted_block_preservation_iff_rowwise` characterizes equality of
unnormalized event-weighted coarse masses over the entire fine initial-law
simplex. Necessity evaluates each point mass. Sufficiency expands any law as a
linear combination of point masses. In the column-source implementation,
`check_event_preservation` compares C M with C M L C and independently evaluates
each point-mass preparation. It also records unweighted movement closure,
event-likelihood discrepancies, and conditional discrepancies on the declared
positive-evidence preparation domain. Equal conditional readout by itself does
not imply event preservation. These are finite projection/readout constructions,
not the grouping and reduction operators of the cited renormalizing generative
model framework.

The independent count-path tests enumerate neutral and selected populations of
small sizes, including each null-row fallback. Their target is
the endpoint-selected path law under absorbing fixation, not an empirical
inference about selection. Compilation, numerical tests, and biological
adequacy remain separate evidence classes.

### Upstream temporal and weighted dynamics integration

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


## Deadline observation, competing events, and information loss

The first-passage record has a census and a biological cause whenever an exit
is observed. Administrative censoring is represented separately. The finite
`censorAt` map converts a record from the full supplied window into the record
available at a chosen horizon. It retains an event occurring exactly at the
deadline. The declarations use the imported `FEP.FiniteLaw` carrier and its
deterministic pushforward, with `mean_map_pullback` connecting an event
indicator to its probability.

`censorAt_nested` and `censorAt_map_nested` show that later observation followed
by earlier censoring yields the entire earlier observed record and its law.
`deadlineCauseWeight_after_censor` states the sufficient-readout condition for
each cause-specific deadline event. `deadlineCause_evidence_censor` then
preserves its probability, and `deadlineCause_conditioning_censor` preserves
the observed conditional law at strictly positive evidence. At zero evidence
no conditional law is asserted.

The converse limitation is concrete.
`later_deadline_not_recoverable_from_censoring` rules out a prior-independent
likelihood that reconstructs a later deadline event from an earlier censored
record. A later exit and a record still censored in the full supplied window
have the same earlier observation and different later event indicators.
This is a finite instance of the fibre condition already characterized by
`coarseWeight_prior_independent_iff`. A process-dependent conditional forecast
can use extra assumptions; the observed record alone does not determine it.
The theorem does not identify a biological hazard, estimate a censoring
mechanism, or imply empirical independent censoring.

All new public declarations have explicit `#print axioms` controls and enter
the formal runner's discovered inventory. Their admission requires the new
source-bound compiler receipt. Numerical short-path enumeration and direct
GNN-driven event simulation remain separate evidence for the declared process.

## Observation sufficiency for event evidence and smoothing

For a fixed coarse likelihood, `Evolution.smoothingNormalizer_preserved_forall_iff`
characterizes evidence preservation in every initial preparation by
pointwise factorization of the fine likelihood through the readout. For a
nonnegative factored likelihood and positive global evidence,
`Evolution.map_forwardBackwardSmoothing_of_pullback` gives equality of the
observed smoothing laws using the imported temporal-inference construction.
This covers a same-horizon cause indicator. With a strictly earlier horizon
the later cause indicator can vary within the censoring fibre, so
`Evolution.later_deadline_evidence_not_recoverable` excludes a universal
coarse likelihood for that later evidence. A specified fine transition and
recording process can still supply model-conditional forecasts.
