# Lean sources, theorems and assumptions

## Formal source ownership

FEP_Formal [@fepformal2026] supplies the following exact foundational interfaces. The downstream module import is real, the cited path is revision bound, and the condition below constrains the correspondence. The target imports these upstream modules directly:

{{formal.direct_imports}}

The pinned closure also contains {{formal.transitive_imports}}, which enter through the upstream import chain. The downstream target does not import them directly. The information-geometry and geometric-optimization modules are reference-checked only. The target prints a declaration from each, and no downstream proof depends on either module.

{{formal.imports}}

## Qualified foundations and downstream results

The formal target uses probability, finite information, decision risk, active-inference, temporal-inference, and finite Markov dynamics foundations from the qualified fep_formal revision:

{{sources.formal_commit}}

The pinned source declares software version {{formal.release_version}}. The software DOI identifies an earlier archive. The paired-read, Doob, smoothing, coarse-block, and sparse transmission proofs require declarations from the pinned source that the earlier archive lacks.

Downstream results use a finite probability carrier, nonnegative reproductive weights, and positive mean output. The admitted theorem inventory is generated from the formal target:

{{formal.theorems}}

The selection identity connects likelihood reweighting with conditioning under positive evidence. The selected-mean identity expresses an expectation under the reweighted law. The weighted Price result includes the covariance contribution and assigned descendant trait change. These propositions concern their stated finite hypotheses; they do not identify a reproductive map from data or certify every floating-point implementation.

The fixed-fitness identity in the main evolutionary proof section evaluates the same reproductive weight function before and immediately after pure selection.

Centered variance is nonnegative under the finite ancestor law. Positive mean weight therefore yields nondecrease for this selection step. This does not imply nondecrease after transmission or when the function used to evaluate fitness changes. A generated finite example applies a swapping transmission kernel after selection. The fixed-weight example in \autoref{tbl:selection-boundary} shows the mean weight after selection and after the swap.

{{tables.selection_boundary}}

: Fixed weights, ancestor frequencies, and frequencies after selection and after a type swap, with the population mean weight in the last row. {#tbl:selection-boundary}

### Composition, changing evaluation, and a conditional potential regime

The extended target adds compositional and evaluation-sensitive results. `selection_comp` identifies successive fixed reweightings with a single reweighting by their pointwise product. The weights are nonnegative, the initial mean is positive, and the product has positive ancestral mean; these conditions also establish the second normalizer. `transmittedTrait_comp` propagates a descendant observable through actual upstream kernel composition. Its finite carriers may differ, while the observable is averaged through the later kernel before the earlier one.

`selection_mutation_changed_evaluation` supplies the changed-evaluation identity in Equation {{eqref.changing_fitness_accounting}}. The evaluations share a carrier. Their biological units must also be made commensurable. The theorem separates fixed-evaluation selection gain, transmission under that evaluation, and descendant change of evaluation. The latter contributions have unrestricted sign. Deriving the changed evaluation from an environmental process remains a modeling obligation.

`selection_mutation_potential_nondecreasing` gives a sufficient monotonic regime. Selection covariance with the potential is nonnegative, and each transmission row has expected potential at least its parental value. Together with nonnegative selection weights and positive mean output, these conditions yield nondecreasing mean potential. Normalization alone supplies neither additional condition.

### Nested coarse dynamics and composed-lag closure

The nested projection results use finite rectangular matrices from pinned Mathlib. `rg_composed_lift_resolves` and `rg_nested_projection_absorption` establish the composed right inverse and the absorption relations between the intermediate and final projections. `rg_discarded_intermediate_factors` writes the additional discarded component through the intermediate carrier. `rg_two_lag_defect` and `rg_nested_two_lag_defect` prove the algebra in Equation {{eqref.rg_nested_semigroup_defect}} when the combined fine propagator is the product of the successive fine propagators. `rg_intertwining_lag_recovers` supplies exact recovery under a later-lag intertwining and a right-inverse lift. The proof treats the supplied propagators as finite matrices. The continuous-time identification and the biological choice of scale map are separate assumptions.

### Effective likelihoods under a deterministic readout

`map_selection_coarseWeight` proves that normalized selection and deterministic readout commute when the coarse weights are the prior-conditional means of the fine weights within each coarse block. Each block contributes its fine prior-weighted mass, including a zero contribution from a null block. The same positive selection normalizer appears on each carrier. `coarseWeight_comp` proves that the weights computed by nested readouts agree with those from the composite readout when the intermediate prior is its pushforward.

`coarseWeight_prior_independent_iff` states when a single fixed coarse weight can serve every fine prior. The fine weight must be constant across each represented fiber and equal to that fiber's coarse weight. The proof tests a point-mass prior for each fine state. When weights differ within a block, the conditional mean can depend on the unresolved composition even at fixed coarse mass.

`coarseObservation_predictive` specializes the weight construction to the actual imported `FiniteKernel` observation law. The effective coarse observation channel preserves the full predictive evidence law. An arbitrary normalized row fills each block of zero prior mass. With positive probability for the observed outcome, `map_posterior_coarseObservation` recovers the readout of the fine posterior by conditioning the coarse prior. This equality supplies shared evidence for the partition information result under its separate support hypotheses. A forecast-dependent coarse observation row gives this single-step recovery at the declared predictive law. Iterating a closed coarse dynamics also requires the transition and state-sufficiency conditions stated in the coarse dynamics section.

### Endpoint survival conditions the starting law and the transition

`doobKernel_mul_weight` equates the weighted conditioned row with the original row times the terminal weight. The identity also holds on null rows, where the conditioned kernel may have any normalized fallback law. `joint_doob_eq_selection` reweights the source prior by its backward mean of the terminal weight and proves that the resulting transition joint equals terminal weighting of the original joint. `predictive_doob_eq_survival_posterior` identifies the terminal marginal with the actual imported Bayes posterior when the terminal weight is the probability of a declared binary survival observation and the predictive evidence is positive.

`doobKernel_two_step_weight` cancels the intermediate backward weight before normalization, even on a path entering a null row. Summation in `doobKernel_comp_of_positive` recovers the directly conditioned composite on every source row with positive endpoint evidence. These results concern a finite horizon. Applying a single time-homogeneous conditioned kernel to an eventual event requires the corresponding harmonic weight, which is a separate condition.

`map_doobKernel_of_fibre_weight` proves coarse recovery when the unconditioned transition already intertwines with the readouts and the terminal weight is constant on each target fiber. Arbitrary fallback rows remain unconstrained at zero conditioning probability. A coarse survival law computed from a fixed lift can fail either premise. Its acceptance requires a distinct analytical or numerical comparison of the survival mass and conditional composition.

### Censoring and deadline evidence

A finite first-exit record keeps the census and cause of an event, and an explicit censored label otherwise. The window is fixed. `censorAt` keeps an event at or before a deadline and maps a later event to censoring. `censorAt_nested` and `censorAt_map_nested` prove that observing at a later deadline and then at an earlier deadline gives the earlier record, and the earlier law, when the earlier deadline does not exceed the later. `censorAt_observed_deadline` retains an event exactly at a deadline that lies inside the window, including an event at census zero.

`deadlineCauseWeight_nonnegative` and `deadlineCauseWeight_after_censor` treat a cause-specific deadline event as a likelihood taking only zero or one, determined by the record at that deadline. `deadlineCause_evidence_censor` preserves the probability of each cause by that deadline under horizon observation. At positive event probability, `deadlineCause_conditioning_censor` makes conditioning on the event and recording the horizon commute. No null-row law is invented.

`later_deadline_not_recoverable_from_censoring` requires an earlier deadline strictly before a later one that lies inside the window. It shows that no likelihood of the earlier censored record reproduces the later indicator on every record. `later_deadline_evidence_not_recoverable` states the corresponding failure for event evidence: no single likelihood of the earlier censored record gives the evidence of the later event under all preparation laws at once, although a likelihood can match for a particular preparation law. These results concern the declared record. They identify no empirical censoring mechanism and do not license an independent-censoring assumption.

### Partition information and the coarse variational gap

`mean_map_pullback` uses upstream deterministic pushforward to carry expectations through a partition. With positive coarse block masses and a strictly positive fine reference, `finiteKL_partition_reference_lift` identifies the difference between fine and coarse KL as the divergence to the reference conditional lift. The proof uses the normalized lift and its pointwise factorization as hypotheses. `coarse_vfe_reference_lift_gap` applies the same identity to fine and coarse scores that share the evidence term and use the observation posterior as reference.

`rg_coarse_KL_change` and `rg_coarse_KL_increases_iff` turn endpoint identities into a test of whether hidden information loss exceeds fine contraction. `rg_coarse_KL_contraction_from_reference_lift` handles the zero-hidden-information start when the fine term contracts and the final hidden term is nonnegative. The analytical argument treats zero-mass blocks separately and supplies the Markov contraction for the specified physical process. The `rg_coarse_KL_*` declarations and `pairedRead_competing_prevalence_sharp` are algebraic corollaries over the reals. The caller supplies the partition splits or masses as hypotheses, and these declarations add no KL content of their own.

### Recognition, policy, and externally supplied output

The likelihood bridge now instantiates the actual imported generative model. `likelihood_selection_attains_vfe` applies selection to its model-predicted state law with weights equal to its outcome likelihood. Positive predictive evidence then yields attainment of the upstream posterior-form variational-free-energy bound. `likelihood_selection_unique_vfe` characterizes equality by that same selected law. This is a conditional identification of a specified recognition update, not an identification of arbitrary reproductive weights with observations.

`policy_posterior_eq_selection` reuses the actual upstream policy prior, EFE definition, and posterior-policy law. Under `FullSupport`, selection by exponential negative-EFE weights yields that policy posterior. The formal identity permits arbitrary real precision. A nonnegative behavioral precision and a biological meaning for the prior remain modeling choices; reproductive output is supplied separately.

`infer_select_act_expected_output` integrates a separately supplied action–state output over the actual imported infer-select-act joint. A consistent `ActionInterface` and `FullSupport` are explicit. The result equals the posterior-policy average of output under each model-predicted state law. It is arithmetic expectation under the agent model's initial law and transitions. Cue conditioning requires an explicitly updated initial law, and offspring interpretation requires a nonnegative output map. Action and state need not be independent. The theorem supplies neither a world-law estimate nor a long-run log-growth or reproductive-optimality result.

`infer_select_act_transmitted_price` applies the rectangular Price identity to a family of these model-predictive laws indexed by ancestral type. Each type has its own precision, model, support witness, consistent action interface and nonnegative output function. The population mean of the resulting weights must be positive. A separate finite kernel maps parent types to descendant types, which can carry a different commensurable trait. The proof composes the imported action–state law with normalized selection and transmission. The numerical witness evaluates its offspring weights under an explicit cue and world law, so comparing the numerical and formal weights requires matching their predictive distributions.

### Conditional covariance, finite censuses, and trait projections

`covariance_predictive_decomposition` uses the imported finite-kernel row and predictive law to partition output covariance into an average within-row term and a covariance between row-conditional means. `selection_mutation_covariance` applies the same decomposition to a normalized fitness-selected parental law. The conditioning label may index a parental type or a physical history, depending on the kernel. This choice determines which dependence the second term captures.

`sample_average_covariance` derives inverse-census scaling from a common within-draw covariance and vanishing covariance between different draws in the specified batch law. `indicator_covariance` supplies the Bernoulli factor for a type indicator. Independent Wright–Fisher replacement is sufficient for the cross-draw premise. The ecological model conditions on a shared history, so an independent draw law at the mean parental probability generally loses the between-history term. The numerical count law retains that term. The Lean declaration concerns moments of the specified finite law. Exact binomial probabilities and a diffusion limit are distinct targets.

`linear_selection_normal_equations` projects absolute fitness onto measured traits with an orthogonal residual. `linear_selection_price_differential` gives the corresponding normalized selection differential. The covariance identity does not invert the predictor covariance matrix. An additive genetic response requires a breeding-value and transmission model.

`infer_select_act_stochastic_output_mean` composes the upstream joint with a normalized conditional output law. Its mean agrees with `modelOutput` applied to conditional means. This makes the expected-output comparison explicit while allowing reproductive laws with the same mean to differ in variance and dependence.

### Joint information and proof admission

`selection_joint_information_preserved` applies the joint chain rule under strict positivity. `selection_joint_sparse` removes that restriction using `selection_support`. On discarding ancestry, `transmission_loss` and `transmission_contracts` give the conditional remainder in Equation {{eqref.transmission_information_loss}} and its nonnegativity. The equality theorems characterize a sufficient output by agreement of ancestor posteriors, recovery of the selected and ancestral laws by the same reverse kernel, or constancy of reproductive weight among occupied ancestors sharing each output.

The source inventory identifies the declarations. Admission is recorded in the fresh-import receipt. The native runner checks pinned source bytes, freshly compiles selected upstream modules into a downstream overlay, compiles the downstream target, and requires an axiom report for every declared theorem or lemma. Admission permits only the stated standard foundational axioms and rejects missing or duplicate reports and additional axioms. A false proposition must fail compilation. A separate control deliberately compiles a theorem using an untrusted axiom and must then fail admission. The receipt hashes the actual compiler and generated project objects, including auxiliary Lean objects. Transitive dependencies use the qualified build cache. Compiler acceptance and the negative controls apply to the selected source, toolchain and imported foundations.

## Support and semantics

The upstream real-valued, totalized finite-divergence definition differs from ordinary extended-real Kullback–Leibler divergence on support violations. The numerical code uses the extended-real convention. Their logarithmic formulas can be compared only under the corresponding positivity assumptions; agreement on supported laws does not license an equivalence on disjoint support. For disjoint point masses the pinned totalized divergence evaluates to one, while extended-real divergence is infinite; the posterior-form free energy inherits the finite value.

The model-level VFE equality theorems require positive evidence but allow a sparse posterior in the upstream totalized finite-KL carrier. Ordinary KL is finite when recognition is absolutely continuous with respect to the posterior and infinite otherwise. For the transmission results, selection itself ensures that every occupied selected atom has positive ancestral probability. A shared channel preserves this support inclusion. The supported logarithmic candidate-gap formula and complete reproductive-policy alignment criterion retain their analytical status.

A variational-free-energy expression defined through posterior divergence and surprisal does not independently derive a joint-energy formula merely by stating its bound. The numerical controls evaluate independent finite expressions. Likewise, expected-free-energy decompositions carry support hypotheses, replicator tangency alone does not establish convergence of an ordinary differential equation, and a natural-gradient interpretation depends on the stated geometric representation.

## Actual model-source integration

Generalized Notation Notation is qualified at revision:

{{sources.gnn_commit}}

The authored model supplies explicit matrices and transition orientation. The adapter verifies revision and source-owner hashes, executes the headless extractor, and rejects missing matrices, orientation that is neither detected nor explicitly declared canonical, invalid probabilities, and silent normalization.

The admitted GNN backend executes posterior updates and action scoring on this model. Raw utility plus mutual information differs from negative local expected free energy by the action-independent normalizer of the utility-derived preferences. Numerical parity applies this conversion on the declared observations and actions. This establishes bounded agreement for the supplied discrete model, not interchangeability of every backend or a proof of arbitrary-horizon planning.

## Distinct evidence layers

| Evidence | What it establishes | Boundary |
|---|---|---|
| Analytic numerical controls | Specified finite identities and input rejection | Tested cases, implementation, and numerical precision |
| Model-source receipt | Admitted-source extraction and numerical agreement | Supplied model and executed backend |
| Native proof compilation and axiom report | Exact propositions type-check | Hypotheses, imported foundations, and toolchain |
| False-proposition rejection | The compiler control can fail | The stated rejected proposition |
| Retained arrays and generated summaries | Replayable synthetic outcomes | Declared inputs and random-stream design |
| Registry and citation checks | Consistent injected values and references | Structural consistency, not scientific truth |
| Rendered artifact inspection | Readability of the delivered document | The inspected artifact revision |

The generator-defect error bound, the minimax forecast limits for the paired survey, the classical stored-bit rival, and the cue relabeling control are analytic numerical controls. They are checked by exact enumeration or matrix calculation and are outside the compiled proof target.

Historical formal material, admitted proofs outside the selected target, and fallback numerical bindings do not acquire guarantees from this bounded compilation. A receipt belongs to its exact sources and outputs. Reusing a filename or an old successful log does not establish that a changed manuscript, model, or executable has been revalidated.
