# Ontology concordance for the finite evolutionary synthesis

The project uses complementary sources for conceptual concordances:
[Active Inference Ontology](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology)
supplies controlled vocabulary identities, and
[cognitive](https://github.com/ActiveInferenceInstitute/cognitive) supplies
knowledge-base discussions connecting inference, mathematical models and
biological interpretation. The resulting crosswalk is a curated research
artifact. Model execution continues to use GNN, and mathematical proof admission
continues to use the pinned `fep_formal` imports.

[The registry](../../config/ontology_concordance.json) records the project
concepts, each with local source paths, a local definition, a real ontology term ID,
an inspected cognitive document heading, independently qualified relations and
a scope boundary. Its sources are bound to these inspected commits:

<!-- generated:concordance-sources -->
| Source | Inspected revision | Role |
|---|---|---|
| [Active Inference Ontology](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/tree/bf0a5cc0a6d2e9804b98ee6475b7327384843e8a) | `bf0a5cc0a6d2e9804b98ee6475b7327384843e8a` | Controlled vocabulary, with its canonical source schema and content release |
| [cognitive](https://github.com/ActiveInferenceInstitute/cognitive/tree/1898b520129a200786b2f190a33da49c05762d9a) | `1898b520129a200786b2f190a33da49c05762d9a` | Document and heading references for conceptual comparison |
<!-- /generated:concordance-sources -->

The files inspected in those sources, each linked at its pinned commit:

<!-- generated:concordance-files -->
| Source | Inspected file at the pinned commit |
|---|---|
| Active Inference Ontology | [`ontology.source.json`](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/bf0a5cc0a6d2e9804b98ee6475b7327384843e8a/ontology.source.json) |
| Active Inference Ontology | [`GNN/act_inf_ontology_terms.json`](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/bf0a5cc0a6d2e9804b98ee6475b7327384843e8a/GNN/act_inf_ontology_terms.json) |
| Active Inference Ontology | [`GNN/declared-labels.json`](https://github.com/ActiveInferenceInstitute/Active_Inference_Ontology/blob/bf0a5cc0a6d2e9804b98ee6475b7327384843e8a/GNN/declared-labels.json) |
| cognitive | [`knowledge_base/cognitive/generative_model.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/cognitive/generative_model.md) |
| cognitive | [`knowledge_base/free_energy_principle/cognitive/learning.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/free_energy_principle/cognitive/learning.md) |
| cognitive | [`knowledge_base/free_energy_principle/mathematics/expected_free_energy.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/free_energy_principle/mathematics/expected_free_energy.md) |
| cognitive | [`knowledge_base/free_energy_principle/mathematics/information_geometry.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/free_energy_principle/mathematics/information_geometry.md) |
| cognitive | [`knowledge_base/free_energy_principle/mathematics/markov_blankets.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/free_energy_principle/mathematics/markov_blankets.md) |
| cognitive | [`knowledge_base/free_energy_principle/mathematics/variational_free_energy.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/free_energy_principle/mathematics/variational_free_energy.md) |
| cognitive | [`knowledge_base/mathematics/bayesian_generative_models.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/mathematics/bayesian_generative_models.md) |
| cognitive | [`knowledge_base/mathematics/precision_parameter.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/mathematics/precision_parameter.md) |
| cognitive | [`knowledge_base/mathematics/replicator_dynamics.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/mathematics/replicator_dynamics.md) |
| cognitive | [`knowledge_base/ontology/biological_ontology.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/ontology/biological_ontology.md) |
| cognitive | [`knowledge_base/mathematics/renormalization_group.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/mathematics/renormalization_group.md) |
| cognitive | [`knowledge_base/biology/niche_construction.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/biology/niche_construction.md) |
| cognitive | [`knowledge_base/biology/population_genetics.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/biology/population_genetics.md) |
| cognitive | [`knowledge_base/biology/quantitative_genetics.md`](https://github.com/ActiveInferenceInstitute/cognitive/blob/1898b520129a200786b2f190a33da49c05762d9a/knowledge_base/biology/quantitative_genetics.md) |
<!-- /generated:concordance-files -->

The registry pins the `SHA-256` of the canonical ontology source and the
selected cognitive documents, plus the ontology bridge and its declared-label input. The declared-label input records the vocabulary snapshot of a tagged GNN release, and its file hash matches the vocabulary at the executed GNN revision. The selected files cover coarse-graining, reciprocal niche modification,
finite population drift and quantitative-genetic response. Their hashes refer to the same cognitive revision.

## Relations and identity

`exact`, `close`, `related` and `proposed` are project curation labels with
different strengths. `exact` would assert matching conceptual scope; `close`
allows a declared restriction; `related` provides a useful comparison without
equivalence; `proposed` reserves an unestablished interpretation for explicit
future review. They are not emitted as OWL identities or SKOS entailments. The
current crosswalk uses `close` and `related`; there is no automatic upgrade
from matching labels to matching mathematical or biological meaning.

The ontology's canonical structured source, `ontology.source.json`,
contains explicit opaque IDs such as `term-generative-model` and
`term-expected-free-energy`. The registry preserves these IDs and exact display
labels. A GitHub source citation identifies the inspected document; it does not
invent a new resolvable ontology IRI for each ID. A cognitive heading is recorded
as a heading within a versioned file, without promoting it to a controlled
vocabulary identifier.

The pinned snapshot supplies primary definitions for all locally mapped terms,
including Likelihood, Precision, Evolution, fitness and selection. Their registry
qualification is `definition_present`. The verifier checks each qualification
against the exact canonical source bytes. A primary definition does not certify
mathematical completeness or upgrade a related correspondence to equivalence.

The ontology's own
GNN bridge contract (`GNN/README.md` of the ontology repository)
distinguishes resolved canonical IDs from unresolved labels and explicitly does
not adopt GNN's `obo:ACTO_*` and `obo:TEMP_*` placeholders as identities. This
project follows that rule. The ontology bridge was generated from a tagged GNN
release, whose revision its own metadata records. Its declared-label
record and the selected GNN main revision have the same vocabulary `SHA-256`
and the same labels. The authored `D=Prior`, `s=HiddenState`,
`o=Observation`, `u=Action` and `precision=Precision` annotations resolve by
normalized-label matching to `term-prior`, `term-hidden-state`,
`term-observation`, `term-action` and `term-precision`. The authored
`LikelihoodMapping`, `TransitionMatrix` and `Preferences` labels resolve to
`term-likelihood`, `term-transition` and `term-preference` in the
pinned bridge. The regenerated authored-model concordance reports its resolved and unresolved
annotation counts in `atlas/gnn-ontology-bindings.json` and in the manuscript
summary. An annotation with no canonical term, such as the habit and
gamma-parameter labels of the newer passive models, stays unresolved with an
empty target and is never assigned one. The related curated entries
`term-likelihood`, `term-transition` and `term-preference` supply the same
canonical identities for local tables. Model extraction and numerical
execution use the authored GNN specification.

The production atlas retains `gnn-ontology-bindings.json` for all authored models.
It joins actual GNN parser declarations to the admitted bridge, compares GNN's
admitted vocabulary bytes to the declared input hash, and checks resolved IDs
against canonical terms. Each row retains the authored model digest, variable,
GNN label and resolution status. Unresolved rows retain an empty target. The
manuscript summarizes those rows and keeps the curated biological relations
separate from the bridge's normalized-label matches.

## Conceptual boundaries that affect evolutionary claims

The opening manuscript reading guide joins the mathematical symbol catalog
with selected entries in this registry. It renders source links to each
admitted ontology file and cognitive document while retaining the curated
relation and definition status in the ontology column. Study roles and carriers
remain in a separate column. The full supplementary concordance retains the
remaining mappings and the separately verified GNN annotation resolutions.

| Project object | Concordance use | Required boundary |
| --- | --- | --- |
| Agent A, B, C and D tables | Generative model, hidden state, likelihood, transition and prior | These describe agent assumptions. Physical world kernels and reproductive consequences remain separate. |
| An observed cue and its posterior | Observation and posterior | A datum and an updating operation are different objects, even where the vocabulary uses a broad observation sense. |
| Outcome preferences and action scores | Preference, expected free energy and policy selection | Preferred outcomes do not automatically measure offspring output or biological fitness. |
| Policy precision and sensory precision | Precision | A softmax scaling parameter and a Gaussian inverse variance have different roles and units. |
| Dirichlet likelihood updates | Learning | Observed-state conjugate learning and latent fractional-count approximation have different assumptions. |
| Numerical KL and imported finite KL | Relative entropy | The numerical implementation diverges at missing reference support; the admitted Lean source totalizes real division. Compare them only with adequate support hypotheses. |
| Selection, mutation and finite sampling | Evolution and selection | An exact normalized-product identity for selection does not extend automatically to mutation or realized finite populations. |
| Reproductive multipliers | fitness | Arithmetic offspring and geometric temporal growth summarize different processes. Neither becomes Bayesian model evidence through vocabulary matching. |
| Conditional independence across a candidate boundary | Markov blanket | An organism, population or constructed niche requires its own conditional-independence model and evidence. |
| Fine-to-coarse state projection | `term-coarse-graining`, related with a primary definition | Closure depends on the specified generator and projection. An iteration across scales requires an explicit transformation in addition to projection. |
| Action-modified persistent resource | `term-niche-construction`, related with a primary definition | The synthetic resource pathway represents stipulated reciprocal feedback. Estimating this pathway in a biological system requires observations or interventions. |

The coarse-graining record cites the pinned cognitive discussion of
renormalization principles (`knowledge_base/mathematics/renormalization_group.md`, section on overview and principles).
The niche record cites
the niche construction perspective (`knowledge_base/biology/niche_construction.md`),
where reciprocal environmental modification motivates the synthetic resource
pathway. These references identify conceptual context. The numerical closure
condition and the ecosystem feedback law have their own local mathematical
definitions and tests.

The cognitive
replicator discussion (`knowledge_base/mathematics/replicator_dynamics.md`)
is a useful qualified bridge: it separates the normalized-product correspondence
from richer evolutionary processes. Some other cognitive pages develop broader
interpretations of evolution and niche construction. Their presence in a
knowledge base supplies a research hypothesis or context, rather than a proof
that genomes encode probabilistic models or that evolution universally minimizes
free energy. This project retains that distinction in each mapping's boundary.

## Load, cite and optionally verify

`synthesis.ontology.load_concordance()` validates the registry using bounded
reads and strict models. It rejects unknown fields, duplicate JSON members,
duplicate project IDs, malformed or escaping relative paths, unpinned targets,
unknown repository identities, invalid hashes and unsupported schemas. Loading
performs no network request, Git call, upstream import or cache write.

```python
from pathlib import Path
from synthesis.ontology import (
    load_concordance,
    render_concordance,
    verify_concordance_sources,
)

concordance = load_concordance()
table = render_concordance(concordance)

# Explicit, read-only verification against locally available source snapshots.
receipts = verify_concordance_sources(
    concordance,
    {
        "active_inference_ontology": Path("/mounted/sources/Active_Inference_Ontology"),
        "cognitive": Path("/mounted/sources/cognitive"),
    },
)
```

Source verification requires the local roots, checks their HEADs with bounded
Git reads using `stdin=DEVNULL`, checks pinned owner bytes, refuses source-file
symlinks, and checks the ontology's ID/display-label/definition qualifications and
the cognitive document headings. Missing snapshots, changed bytes, timeouts and
missing targets remain errors. It never fetches or repairs an upstream checkout.
The returned records establish only the observed revision and selected source
bytes. They do not verify a repository's entire contents, origin, ontology logic,
scientific truth or theorem correctness. Ordinary table rendering explicitly
identifies itself as registry-only unless source verification is separately run.

The focused tests include wrong-revision, changed-byte, missing-file, symlink,
oversized-source, invented-ID, duplicate-ID, wrong-label and missing-heading
controls. They also ensure that a matching source hash alone cannot admit a
semantically incorrect target. Run them offline,
together with the existing suite.

Future ontology updates should be reviewed as changes to identities, definitions,
relations and scope, then pinned to new inspected commits and hashes. Updates to
these files neither install an inference backend nor upgrade any mathematical
claim's proof status.
