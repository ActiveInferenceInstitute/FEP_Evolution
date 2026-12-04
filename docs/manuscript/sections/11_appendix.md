# Reproduction and literature provenance

## Reproducing the numerical, formal, and manuscript results {#computational-reproduction}

Select a fresh output location with `FEP_OUTPUT_DIR` and use the frozen environment with its integration dependencies. Set `GNN_ROOT`, `FEP_FORMAL_ROOT`, `COGNITIVE_ROOT`, and `ACTIVE_INFERENCE_ONTOLOGY_ROOT` to the admitted sources. Set `FEP_TEMPLATE_ROOT` to the admitted renderer and `FEP_FORMAL_LEAN_BIN` to the pinned compiler. The repository guide `docs/current-reproduction.md` specifies the compatible versions and setup. The release gate checks the frozen environment, runs the tests and complete reproduction, and binds the results to the source and generated artifacts.

```bash
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.verify release
```

To produce the numerical results, formal evidence, figures, and manuscript in an already prepared environment, run the lower-level reproduction entry point. Use the focused biological-settings command to run the mechanism settings and their replicated ensembles on their own.

```bash
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.reproduce
uv run --frozen --no-sync python -m scripts.run_biological_settings
```

The focused command validates the biological and ensemble settings and calls the same study routines as full reproduction. It writes numerical summaries and arrays without pickled objects. Full reproduction also renders figures and inserts the computed values and their source references into the manuscript. Required stages fail if their input, source, compiler, or rendering gates fail. The reproduction receipt binds local method and manuscript sources, model and configuration bytes, dependency state, runtime identity, source qualifications, and generated output hashes. A changed source or input requires a fresh corresponding run.

The manuscript is a template over registered values. Equations and symbols come from the notation catalog; study settings come from the validated experiment configuration; numerical tables and interpretations come from retained arrays; source identities come from the admission manifest; author-year citations and bibliographic identity come from the reference registry. Native Pandoc, BibTeX and natbib resolve the linked bibliography. Unknown variables, handwritten numerical values or mathematics, unresolved citations, duplicate reference identities, and uncited required sources are rejected before delivery. This prevents transcription drift without asserting that a consistent source is scientifically correct.

## Measured foraging records {#foraging-reproduction}

A comparison of leaving rules uses the measured public mouse patch-foraging records of Webb and colleagues [@webb2025], deposited as a data record [@webb2025records] with DOI {{foraging.record_doi}} under the {{foraging.license}} license. The committed table is an adaptation of that record and is released under the same license with credit to the authors. The comparison is behavioral and concerns leaving decisions only; no inheritance, reproduction, fitness or neural claim rests on these data, and every other array in this work is synthetic. The raw archives stay outside the repository and full reproduction does not read them. Run the derivation command with the directory holding the archives as `--raw` and a fresh directory as `--output-dir` to rebuild the per-patch table that is committed with its provenance and attribution under `data/empirical`.

```bash
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.derive_webb_patches \
  --raw <archive-directory> --output-dir <fresh-directory>
```

The committed table is stored with its provenance and attribution under `data/empirical`. The provenance file records the archive checksums, the exclusions by reason, the residence-outlier tails, the sessions and patches beside the counts the authors report, the entry and grace decisions that rest on the sample tolerance and digests of the parser and the table, so a rebuilt table can be compared byte for byte with the committed one. The repository guides `docs/foraging-records.md` and `docs/foraging-models.md` specify the format, the exclusion rules and the model comparison.

## Model inputs, policies, and random streams

The repository holds {{models.count}} authored GNN model files: {{models.list}}. The shared-resource study reads the controller from {{models.file.ecosystem_agent}} and the design from `config/ecosystem.json`. The switching study uses {{models.file.phenotypic_switching}} and `config/switching.json`, and reads its greedy comparator from {{models.file.switching_comparator}}. The biological active-inference forager reads its generative model from {{models.file.biological_forager}}, and the extracted tables are retained under the `forager_model` key of the biological ledgers. The coarse filtering comparison reads its report channels and initial laws from {{models.file.rg_filter_channel}}; the generator, aggregation and lifting stay in the renormalization design, and each generator is refused unless it matches the extracted stationary law and blocks. The precision screen and the Gamma hyperparameters of the synaptic study come from {{models.file.synaptic_precision}}, the belief of the leaving-rule comparison from {{models.file.foraging_belief}}, the report law of the identity checks from {{models.file.bayes_reference}}, and the initial concentrations of the likelihood learner from {{models.file.dirichlet_likelihood}}. The model sources record the authored matrices, and the design files record the physical kernels, offspring laws, costs, and sampling settings. The ecosystem and switching summaries and arrays are retained in `ecosystem/summary.json`, `ecosystem/arrays.npz`, `switching/summary.json`, and `switching/arrays.npz`. They preserve the finite laws and the sampled runs.

The native Generalized Notation Notation runner [@gnn2026] evaluates posteriors and utility-plus-information scores. The comparison accounts for preference normalization and converts score sign to the stated EFE convention. The preference-only comparison removes the native information score. Contingent planning calls the same posterior operator on prospective observations. Sequential Gaussian filtering applies stable log-likelihood scaling before conditioning. Run receipts record model identities, source revision and owner hashes, and completed calls. Admission fails when the required native implementation is unavailable or changed.

The ecosystem study recorded {{ecosystem.native_posterior_calls}} posterior calls and {{ecosystem.native_score_calls}} action-score calls. The switching study recorded {{switching.native_posterior_calls}} posterior calls and {{switching.native_score_calls}} action-score calls. These are calls used to construct the reusable policy tables. The ecosystem sampler and the switching precision comparison reuse the resulting values at later events and settings, respectively. The independent audit of all registered models has a separate execution record. \autoref{tbl:study-seeds} lists the seed of each study.

| Study | Seed |
|---|---:|
| Exact finite-population benchmark | {{exact.seed}} |
| Biological ensembles | {{bioensemble.config.seed}} |
| Shared-resource ecosystem | {{ecosystem.seed}} |
| Phenotype switching | {{switching.seed}} |

: Random seed of each study that fixes its own random stream. {#tbl:study-seeds}

The finite-population benchmark derives its seed separately from the baseline population study. The biological ensemble splits its seed into independent streams by biological setting and microbial control arm. The study artifacts record their replicate counts and pairing.

## Controls and reproducibility limits

The finite controls cover conditioning, impossible evidence, support mismatch, variational identities, Price accounting with transmission, mutation departures from conditioning, neutral selection, sampling moments, genetic covariance, information-sensitive action, and coarse-graining loss. Additional controls distinguish mean uncertainty from population dispersion, preserve paired resampling, check endpoint binomial limits, compare planning recursion against bounded cases, and verify supervised sequence evidence through independent calculations.

Negative controls are retained with their failures. Passing controls establish their specified behavior, not exhaustive scientific validation. Historical outputs and exploratory mechanisms outside the current pipeline remain outside its acceptance claim. Evidence of a successful calculation, proof, source admission, rendering, and delivery are separate records and must refer to compatible inputs.

## Literature access and version boundaries

Published bibliographic identity is checked against primary publisher metadata. Inspection of an author preprint or an archived published scan is recorded as such and does not assert that every passage is identical across versions. The variational-synthesis record uses the published author list and retains its version-specific inspection record. Harper is cited as the revised arXiv preprint, not as an asserted journal publication. Historical sources accessible only as metadata are used for attribution, while the finite definitions and controls are stated independently. Full-text inspection supports only the indicated claims; it is not a replication of an article's analysis.

This is a targeted synthesis of sources addressing the model's inferential and evolutionary interfaces, rather than a systematic review. Selection-information theory, fluctuating-environment growth, social reproduction, ecological inheritance, quantitative genetics and dynamical reduction supply complementary questions. Agreement in update algebra does not establish equivalence between those research programs. The linked inspection record below distinguishes theoretical results, empirical motivation, software provenance and methodological guidance through its claim scope and limitations.

\autoref{tbl:source-qualification} records inspected versions, bounded claim scope, and access limitations for each source.

{{sources.qualification}}

: Source qualification: inspected version, access level reached, and the claim scope and limitations that bound each use of the source. {#tbl:source-qualification}
