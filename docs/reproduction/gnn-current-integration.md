# Current GNN source integration

The integration is pinned to the `gnn` entry of
[`config/upstream_sources.json`](../../config/upstream_sources.json): its revision,
declared package version, repository and verification time are recorded there, and
[the generated pin table](current-reproduction.md) states them. The executed source
is identified by that commit, its package metadata and its citation record. The
version-specific software archive and the concept DOI of the project are listed with
the other upstream citations in [current upstream citations](current-upstream-citations.md).

The authored models and the `GNNSection` kind that each file declares are generated
from the model directory; [the counts record](../counts.md) holds the same inventory.

<!-- generated:model-kinds -->
| GNN section | Authored files | Audit treatment |
|---|---|---|
| `ActInfPOMDP` | 6 | Categorical A, B, C and D; cue posterior and action scores in the model audit (the foraging belief authors one inert action and adds a native stay audit) |
| `FiniteCategoricalObservationHMM` | 5 | Passive finite model with no actions; native posterior in the model audit |
| `DirichletLikelihoodLearningHMM` | 1 | Likelihood table whose columns the model audit normalizes natively; the count update is exact conjugate algebra |
| `GammaPrecisionScreenHMM` | 1 | Precision screen; native posterior over the hypotheses, with the Gamma update as algebra on the file's initial values |
| `FinitePhaseGaussianObservationHMM` | 1 | Gaussian emission with finite phases; posterior through a local adapter |
<!-- /generated:model-kinds -->

<!-- generated:model-inventory -->
| Authored file | GNN section |
|---|---|
| [`models/bayes_reference.md`](../../models/bayes_reference.md) | `FiniteCategoricalObservationHMM` |
| [`models/biological_forager.md`](../../models/biological_forager.md) | `ActInfPOMDP` |
| [`models/dirichlet_likelihood.md`](../../models/dirichlet_likelihood.md) | `DirichletLikelihoodLearningHMM` |
| [`models/ecosystem_agent.md`](../../models/ecosystem_agent.md) | `ActInfPOMDP` |
| [`models/evolution_agent.md`](../../models/evolution_agent.md) | `ActInfPOMDP` |
| [`models/evolution_environment.md`](../../models/evolution_environment.md) | `ActInfPOMDP` |
| [`models/first_exit_observation.md`](../../models/first_exit_observation.md) | `FiniteCategoricalObservationHMM` |
| [`models/foraging_belief.md`](../../models/foraging_belief.md) | `ActInfPOMDP` |
| [`models/paired_exit_survey.md`](../../models/paired_exit_survey.md) | `FiniteCategoricalObservationHMM` |
| [`models/phenotypic_switching.md`](../../models/phenotypic_switching.md) | `ActInfPOMDP` |
| [`models/rg_filter_channel.md`](../../models/rg_filter_channel.md) | `FiniteCategoricalObservationHMM` |
| [`models/switching_comparator.md`](../../models/switching_comparator.md) | `FiniteCategoricalObservationHMM` |
| [`models/synaptic_precision.md`](../../models/synaptic_precision.md) | `GammaPrecisionScreenHMM` |
| [`models/synaptic_sequence.md`](../../models/synaptic_sequence.md) | `FinitePhaseGaussianObservationHMM` |
<!-- /generated:model-inventory -->

## Executed interfaces

The selected import closure remains the standard-library headless extractor
and the native JAX semantic runner. The manifest binds the numerical
owners together with the package version and citation files. The production gate
runs the selected closure under the interpreter recorded in `.python-version`. GNN's
installable package declares its own supported Python range in the pinned package
metadata, which can differ from the production interpreter. The source admission and
parity receipts apply to the selected entry points and configured runtime.

`synthesis.upstream.gnn_source_version` reads the literal version from the
hash-admitted package AST. It neither executes the package to obtain metadata
nor trusts an ambient installed distribution. Parity and production
receipts retain this source version. The whole-manuscript receipt checker
requires it to match the manifest's current GNN version.

`inspect_gnn_model` executes GNN's actual headless extraction and returns typed
metadata for the graph/report surface: model name, section and kind,
dimensions, connections, authored ontology annotations, extraction schema,
input hash, upstream revision and source-derived version. It is an inspection
interface, not a claim to execute every framework or every model family.
Dimension provenance is retained: an extractor fallback, such as the unused
action count of the finite-phase Gaussian adapter, is not an authored control
factor and must not be displayed as one.
The all-model audit calls the admitted `gnn.extract.pomdp_extractor.extract_pomdp_from_file`
and records completed calls to `gnn.execute.jax.semantic_runner.posterior` and
`action_scores`. The categorical models that author actions exercise every supported cue and
every authored action against direct finite references. The synaptic sequence
model supplies Gaussian likelihoods and phase transitions through a local
adapter. Its audit over the authored phase sequence compares GNN conditioning with
independent enumeration of hidden-state paths. The Gaussian model authors no actions.
The passive first-exit model uses strict stochastic extraction of the authored
census transition, preparation and observation channels. It calls the
native posterior on supported detailed, grade-merged and binary records.
An independent rational path oracle checks evidence, posterior, and next-census
forecasts. Missing observations have their own likelihoods. A scheduled no-read
uses the unconditioned forecast. The model authors no actions.
The passive filter-channel model authors binary report channels and initial fine laws. The audit conditions every law on every report of every channel with the native posterior and compares each result with direct Bayes on the same tables. It authors no transition, so the filtering study keeps its generator, aggregation and lifting in the renormalization design.

| Authored model | Executed role | Additional process inputs |
| --- | --- | --- |
| [Inherited sensory controller](../../models/evolution_agent.md) | Cue posterior and action scores | World cue and transition kernels, costs, offspring multipliers, and transmission |
| [Biological forager](../../models/biological_forager.md) | Cue posterior and action scores of the synthetic clonal forager, at the authored likelihood and along the cue-strength grid | World cue and transition tables, reproduction, action cost, policy precision of each carrier, and clonal or counterfactual transmission |
| [Resource-context controller](../../models/evolution_environment.md) | Cue posterior and action scores across the resource contexts | Separate single-lifetime reproduction table |
| [Ecosystem agent](../../models/ecosystem_agent.md) | Private cue posterior and action scores | Shared resource update, joint action, parental sampling, and inheritance |
| [Phenotypic switching](../../models/phenotypic_switching.md) | Posterior on environmental match and action scores | Markov environment, phenotype inheritance, and growth laws |
| [Switching comparator](../../models/switching_comparator.md) | Native posterior of the greedy cue-reading comparator for each world reliability; the cue-blind habits | The study's switch rate, which mixes the authored habits into each cue-blind policy, and the sweep of policy rates |
| [Foraging belief](../../models/foraging_belief.md) | Discretized belief over the initial reward rate of a patch, evaluated in closed form on the extracted tables; native conditioning in the model audit | The fitted decay constant, which rescales the exposure of each bin, and the leaving-rule fit |
| [First-exit observation](../../models/first_exit_observation.md) | Passive finite posterior and retained census forecast | Offspring census, report masks, and rational path oracle |
| [Paired exit survey](../../models/paired_exit_survey.md) | Passive posterior conditioned on an ordered survey pair | Independent cause-specific reads and an observationally equivalent dependent channel |
| [Filter channels](../../models/rg_filter_channel.md) | Passive finite posterior of the report channels under the initial fine laws; the study's channels and laws | Fine generator, block aggregation and lifting of the renormalization design, and the relative-entropy budget |
| [Synaptic sequence](../../models/synaptic_sequence.md) | Finite-phase posterior conditioned on Gaussian observations | Gaussian emission model, phase dynamics, and approximate precision adaptation |
| [Synaptic precision](../../models/synaptic_precision.md) | The precision screen: native posterior over the precision hypotheses; initial Gamma shape and rate | The Gamma update, which is algebra on the file's initial values and the residuals of the study |
| [Bayes reference](../../models/bayes_reference.md) | Prior and report likelihood of the experiment's reference checks, conditioned natively in the model audit | The experiment's closed-form Bayes update, kept for exact comparison |
| [Dirichlet likelihood](../../models/dirichlet_likelihood.md) | Initial concentrations of the likelihood learner; native normalization of its columns in the model audit | The exact conjugate count update, which the pinned runner does not provide |

The admitted semantic runner returns expected raw utility plus mutual
information. The adapter supplies normalized log preferences and takes the
negative score for EFE. This matches the finite single-step expression in
`FEP.ActiveInference.expectedFreeEnergy_eq_negPragmaticValuePlusEpistemicValue`
on the shared support and preference domain. The project separately applies a
uniform-prior softmax for action probabilities. The Lean policy law can have
a supplied nonuniform prior, and its support theorem requires positive
predicted state and outcome masses for all policies and positive preferences.
Those requirements and the mapping from single actions to policy labels must be
checked before interpreting numerical agreement as an instance of the Lean
interface. The local observation-contingent recursion uses the same GNN
kernels, while the upstream Lean cumulative EFE recursion advances an open-loop
policy list. They evaluate different future decision rules.

## Authored ontology annotations

Every authored model uses the exact `ActInfOntologyAnnotation` section
read by the
current extractor, `src/gnn/extract/pomdp_sections.py`, pinned in the table below.
An `OntologyAnnotation` section is not read by that
interface. Labels are checked against the selected GNN declared vocabulary;
unknown labels and absent canonical sections are explicit inspection errors.
No `obo:ACTO_*` or `obo:TEMP_*` identifier is emitted by the local metadata
surface.

<!-- generated:gnn-extractor-files -->
| Admitted extractor file |
|---|
| [`src/gnn/extract/__init__.py`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/extract/__init__.py) |
| [`src/gnn/extract/pomdp_axes.py`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/extract/pomdp_axes.py) |
| [`src/gnn/extract/pomdp_state.py`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/extract/pomdp_state.py) |
| [`src/gnn/extract/pomdp_support.py`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/extract/pomdp_support.py) |
| [`src/gnn/extract/pomdp_sections.py`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/extract/pomdp_sections.py) |
| [`src/gnn/extract/pomdp_parameters.py`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/extract/pomdp_parameters.py) |
| [`src/gnn/extract/pomdp_orientation.py`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/extract/pomdp_orientation.py) |
| [`src/gnn/extract/pomdp_stochastic.py`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/extract/pomdp_stochastic.py) |
| [`src/gnn/extract/pomdp_extractor.py`](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/574a43ed25670d52e1e6c0a8418ab25cb2f47041/src/gnn/extract/pomdp_extractor.py) |
<!-- /generated:gnn-extractor-files -->

GNN embeds a content-release ontology bridge pinned to its own ontology
commit, distinct from the commit admitted here. Its copied bridge has the `SHA-256`
recorded for the bridge file in `config/ontology_concordance.json`,
matching the direct bridge admitted at the ontology source pinned there. These bridges resolve
`LikelihoodMapping`, `TransitionMatrix` and `Preferences` to `term-likelihood`,
`term-transition` and `term-preference`, respectively, through canonical labels
or aliases. Across the complete vocabulary, only part of the declared labels
resolve and the rest remain unresolved; `atlas/gnn-ontology-bindings.json`
records the counts for each run. An authored annotation with no canonical term, such as the habit and gamma-parameter labels of the newer passive models, stays unresolved with an empty target and is reported as such. The full vocabulary and the used annotations have different
coverage denominators. The [project concordance](ontology-concordance.md) independently
binds the selected ontology and cognitive sources and qualifies its conceptual
mappings. Matching bridge bytes does not establish equality of the complete
ontologies or a biological identification.

The adapter imports no graphing or full-pipeline dependency merely to inspect
these models, and does not modify the upstream checkout. A retained detached
worktree is the stable input for reproducible execution while upstream `main`
continues changing.

Discrete authored models opt into `strict_probabilities=True` at extraction.
The admitted closure includes `pomdp_stochastic.py` before the extractor.
The Gaussian synaptic metadata adapter explicitly disables strict validation
and probability checks because the model has no categorical A or B; it does not
execute as a categorical POMDP.

## Section conformance and project extensions

The pinned `gnn.schemas.section_contract` lists the required sections:
`GNNSection`, `GNNVersionAndFlags`, `ModelName`, `ModelAnnotation`,
`StateSpaceBlock`, `Connections`, `InitialParameterization`, `Time` and `Footer`.
Every authored model declares all of them. `synthesis.gnn_audit.REQUIRED_SECTIONS`
mirrors the pinned tuple, a test compares it with the pinned source, and
`audit_all_gnn_models` refuses any model that lacks one. This is a section-name
check, not full schema validation: the pinned schema validator is not part of the
admitted extractor closure, and the Gaussian model does not satisfy strict
categorical validation.

Some names are project extensions rather than pinned-contract sections.
`RuntimeBoundary` (the passive and Gaussian models) states what the
extractor reads and what the Python adapter supplies. `ConcordanceBoundary`
(resource-context controller) points to `config/ontology_concordance.json` and
limits the annotations' meaning. The `GNNSection` value (for example
`FiniteCategoricalObservationHMM`) names the model kind and is likewise a local
label read as authored text; the extractor does not interpret it as a registered
upstream kind. Extensions are inert to the extractor and carry no executable
content.

## Pipeline compatibility

The audit uses the extractor and the native posterior and action-score
operators. The upstream render and execute stages need categorical A, B, C and D,
so they are not claimed for models that lack a component. "Yes" means the stage
is applicable to the authored layout; this project exercises extraction and
native posterior or action-score calls, not the upstream render or execute stages.

| Model | Extract | Strict validate | Render and execute contract | Reason |
| --- | --- | --- | --- | --- |
| Inherited sensory controller | Yes | Yes | Applicable | Categorical A, B, C and D |
| Resource-context controller | Yes | Yes | Applicable | Categorical A, B, C and D |
| Biological forager | Yes | Yes | Applicable | Categorical A, B, C and D |
| Ecosystem agent | Yes | Yes | Applicable | Categorical A, B, C and D |
| Phenotypic switching | Yes | Yes | Applicable | Categorical A, B, C and D |
| First-exit observation | Yes | Yes | No | Passive: authors no C or actions; native posterior only |
| Paired exit survey | Yes | Yes | No | Passive: authors no C or actions; native posterior only |
| Filter channels | Yes | Yes | No | Passive: authors no transition, C or actions; native posterior only |
| Switching comparator | Yes | Yes | No | Passive: authors no transition, C or actions; native posterior only |
| Bayes reference | Yes | Yes | No | Passive: authors no transition, C or actions; native posterior only |
| Dirichlet likelihood | Yes | Yes | No | Passive: a likelihood table; native normalization of its columns |
| Synaptic precision | Yes | Yes | No | Passive: screen hypotheses and Gamma hyperparameters; no transition, C or actions |
| Foraging belief | Yes | Yes | Applicable | Categorical A, B, C and D with an inert action; the study evaluates the closed form on the extracted tables |
| Synaptic sequence | Yes | No | No | Gaussian emission; no categorical A or B; posterior through a local adapter |

The passive models stop at extraction and posterior because they have no
preference vector C and no control, and the render contract needs all of A, B,
C and D. The Gaussian model stops there because its emission is a density
rather than a categorical matrix.

## Biological forager

The active-inference forager of the biological settings is the authored model
`models/biological_forager.md`. `config/biological_settings.json` references the
file and no longer carries agent tables. `biological_forager.load_forager_model`
extracts it through the pinned extractor (strict probabilities, explicit A, B, C
and D, no upstream defaults) and refuses a file whose bytes change during
extraction. The ensemble cue sweep overrides the likelihood alone, through
`ForagerModel.with_cue_strength`, which rejects any derived model whose B, C or D
differs from the extracted base. The all-model audit executes the file like the
other categorical models.

## Renormalization filter channels

The coarse filtering comparison of the renormalization study reads its report
channels and initial fine laws from `models/rg_filter_channel.md`.
`rg_filter_model.load_filter_model` extracts the file through the pinned
extractor (strict probabilities, no upstream defaults), refuses a file whose
bytes change during extraction, and retains the file hash and a table
fingerprint in `FilterChannelModel.summary`. `rg_filtering.filtering_diagnostics`
refuses a generator unless its stationary law equals the authored law exactly,
the block channel is constant on the generator's blocks, and the hidden channel
reports the same law for every block. The error terms are relative entropies
of finite joint laws, and the conditional laws that enter them are computed in
Python by exact linear algebra on the extracted tables and the generator. The
study makes no native posterior call. The native posterior of the same tables is
exercised separately by the all-model audit.

## Foraging belief

Rule B of the foraging leaving-rule comparison keeps a belief over the initial reward rate of a patch. That belief is the authored model `models/foraging_belief.md`: a categorical model whose emission table A carries the grid of rate levels, whose discretized prior D carries the prior over them and whose transition B is the identity, because the initial rate is static within a patch. The grid, the count classes and the reference exposure are declared in `config/foraging.json`, and the file is generated from that declaration by `synthesis.foraging_models.write_belief_model`; a test requires the committed file to equal it. `foraging_belief.load_belief_model` extracts the file through the pinned extractor with strict probabilities, refuses symlinks and changed bytes, and recovers the rate levels from the extracted A rather than from configuration.

The fitted decay constant is a continuous parameter that rescales the exposure of each bin, so no fixed table can carry it and the decay is not a transition. The leaving-rule fit therefore evaluates the closed form of the belief on the extracted tables. The study makes no native posterior call. The dedicated model audit (`gnn_audit_foraging`) conditions the native posterior bin by bin along seeded stays at declared decay constants and compares each result with the closed form. A continuous conjugate Gamma posterior is retained only as a reference that measures the discretization error and as a labelled sensitivity analysis; it is not inference. The receipt requires the retained stay audit, so the categorical branch cannot pass without it. [Foraging models](../research/methods/foraging-models.md) states the rule, the guards on overflow counts and on top-level mass, and the sensitivity analyses.

## Synaptic precision screen

The precision hypotheses of the screen, the screen prior and the initial Gamma shape and rate come from `models/synaptic_precision.md`. `synaptic_precision.load_precision_layout` extracts the file through the pinned extractor in strict mode, binds its bytes and refuses a configuration that disagrees with it. Acceptance parses the same tables from the digest-bound text without an upstream checkout. The conditioning of the screen is the native conditioner. The Gamma update itself is algebra on the file's initial values: the shape grows in proportion to the sample count and the rate in proportion to the residual, the Gamma conjugate update, and the pinned runner has no such update. The native audit (`gnn_audit_precision`) compares the screen with direct Bayes.

## Switching comparator

The greedy cue-reading comparator of the switching study takes its posterior from the native conditioning of `models/switching_comparator.md`, which authors a symmetric cue likelihood for each world reliability and the reset prior. The cue-blind arms are mixtures of the authored habits, `E_stay` and `E_switch`, at the study's switch rate, and a single function builds them for the design, for its refinement and for the cue-averaged control. The switch rates remain the sweep parameter of the study. The production family of the switching study retains the controller and the comparator as separate executions, and the native audit (`gnn_audit_comparator`) compares the comparator with direct Bayes and checks that every habit mixture is a policy with identical rows.

## Experiment reference tables

The prior and the binary report likelihood of the experiment's Bayes reference come from `models/bayes_reference.md` through `experiment_reference`. The native audit (`gnn_audit_reference`) conditions the same tables. The experiment's reference checks nevertheless evaluate the closed-form Bayes update on the extracted tables, deliberately: the native posterior of the same tables differs from the closed form in the last floating-point digit, which would turn a retained exact zero into a rounding residue.

## Dirichlet likelihood

The initial concentrations of the learner of the experiment's cue likelihood come from `models/dirichlet_likelihood.md`, which the study refuses to contradict. The count update is the exact conjugate update, algebra on the extracted table, and the all-model audit exercises the native normalization of the table's columns.

## Outside the GNN path

The rule that inference behind a reported result runs from an authored GNN file through the pinned extractor and native posterior holds for the models listed above, with the stated exceptions of the closed-form evaluations that the dedicated audits check natively. The following computations remain outside it, each for the stated reason.

| Computation | Where | Why it is outside |
| --- | --- | --- |
| Closed-form evaluation of the foraging belief and of the experiment's Bayes reference | `foraging_models.py`, `experiment.py` | They evaluate a closed form on tables extracted from an authored file, so the tables are authored and the native posterior is audited against the same closed form, but the study itself calls no native posterior there. |
| Descriptive foraging leaving rules other than the belief rule | `foraging_models.py` | Hazard fits to recorded patch data by held-out likelihood. They have no authored generative model of an observer and compute no posterior. |
| Conditional laws of the coarse filtering comparison | `rg_filtering.py` | Exact linear algebra in Python, with matrix exponentials, joint laws and relative entropies, on the channel and initial-law tables extracted from `models/rg_filter_channel.md`. The study calls no native posterior; the all-model audit conditions the same tables natively. |
| Rational census oracles and direct-Bayes references | `observation_sufficiency.py`, `paired_exit_survey.py`, the audit modules | Independent closed-form checks written to disagree with the native path if it errs. Routing them through the extractor would remove their independence. |
| Cue-blindness control of the switching statistics | `switching_statistics.py` | An independent oracle for the comparison. Its policy kernel comes from the authored habits through the same function as the design, so only the oracle's computation is independent. |
| Switching bridge, offspring arithmetic and path growth | `switching_growth.py` | A growth identity over environmental histories, not inference. |
| Selection, transmission and variational identities on grids, and the replicator initial conditions and payoff of the information atlas | `information_atlas.py`, `evolutionary_information.py` | Finite identities and an integrated dynamical system. Their priors and laws are swept over grids, are not observer generative models and are conditioned on no observation. The controller of the atlas is the authored model. |
| Fine generators, block aggregation, lifting and survival kernels | `renormalization.py`, `rg_memory_design.py`, `rg_survival.py` | Population dynamics and exact reductions. They are not probability tables of an observer. |
| Synaptic emission means and phase transition | `synaptic_study.py` | Built from the authored contact layout, phase angles and prior of `models/synaptic_sequence.md` and from `config/synaptic.json` (bump concentration, waves and samples, which set the advance probability); the audit compares the native conditioning of the authored phase sequence with independent enumeration. |
| Inherited-agent ablations | `experiment.py` (`inherited_agents`) | The uninformative-cue and reversed-cue agents are derived from the authored likelihood table of the inherited controller by replacing it with a flat table and by reversing its columns. They are comparison arms of the inherited design, not authored agents. |
| Dirichlet count updates and planning orchestration | `dirichlet_model.py`, `learning.py`, `planning.py` | Counting statistics of observed states and the local recursion over observations. The posterior and score calls inside the recursion are native. |

Each entry is a statement about the code at this revision, not a claim that the computation is unnecessary. Moving an entry onto the GNN path requires an authored model whose tables the computation then reads.
