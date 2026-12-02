# Scholarship and claim boundaries

`config/references.json` is the source of bibliographic identity, inspected
versions and claim qualifications. Manuscript sources use a single `[@key]` token per
citation. The reproduction pipeline preserves these through value injection and
generates BibTeX from the registry. Pandoc/natbib, BibTeX and XeLaTeX produce the
linked author-year citations and alphabetical bibliography using the native
docxology/template rendering route. Authors should edit the registry rather than
maintain a second handwritten bibliography. The supplemental source table is
also generated from that registry, with links to the actual inspected versions.

The registry separates its access qualifications: `full_text` means the
specified institutional or author version was retrieved and relevant passages
inspected; `abstract_and_metadata` means only the publisher abstract and
bibliographic identity were checked; `metadata_only` means no substantive
full-text verification is claimed. These labels describe access during this
review, not journal quality, mathematical correctness, or empirical validation.

The journal records were checked against publisher-deposited Crossref
metadata. Crossref verifies bibliographic
identity; it does not independently verify article conclusions. DOI links in the
generated bibliography identify the published articles. The inspection links
below identify the versions actually checked. This is a scoped literature map,
not a systematic review or an exhaustive account of evolutionary theory. The
expansion and current inspection qualifications are described below;
access limits are not permanent claims about source availability.

## Claim-to-source map

| Key and inspected source | Access qualification | Permitted use here | Limit |
|---|---|---|---|
| [`friston2023`](https://pmc.ncbi.nlm.nih.gov/articles/PMC10378262/) | full text | Variational proposal linking phenotypic trajectories and evolutionary change through particular partitions and separated temporal scales. | Published text, publisher PDF and author PDF inspected in the GNN/RG revision; their figure/version differences are recorded. The finite model is a separate construction, not empirical confirmation or the complete particular-partition procedure. |
| [`harper2010`](https://arxiv.org/abs/0911.1763v3) | full text | Formal relation between normalized replicator updates and Bayesian reweighting. | Cites the revised preprint version, first posted in an earlier year; no journal publication asserted. Mutation, finite-population sampling and changing likelihood interpretations require additional assumptions. |
| [`price1970`](https://www.nature.com/articles/227520a0) | abstract and metadata | Historical attribution for selection and covariance; this repository independently derives and tests its finite Price partition. | Publisher abstract and metadata checked; full original text not inspected. A covariance identity alone establishes neither mechanism nor causation; the publisher notes a subsequent erratum. |
| [`lande1983`](https://gwern.net/doc/genetics/selection/natural/1983-lande.pdf) | full text | Distinguishes within-generation phenotypic selection, partial-regression gradients and inherited response under genetic assumptions. | Original published scan inspected and matched to publisher metadata; the copy is independently archived. Empirical genetic covariance and causal effects are not identified by citation or phenotypic regression alone. |
| [`friston2017`](https://openaccess.city.ac.uk/id/eprint/16683/) | full text | Active-inference process theory with discrete generative models, belief updating, and policy selection. | Institutional repository copy inspected. The present finite single-step controller is a restricted example, not a reproduction of the paper neuronal dynamics or all policies. |
| [`dacosta2020`](https://arxiv.org/abs/2001.07203) | full text | Discrete-state generative models, variational belief updating and expected-free-energy policy objectives. | Author preprint inspected and journal metadata verified separately. A single-step exact calculation omits multi-step posterior approximations, parameter learning and neuronal process claims. |
| [`millidge2021`](https://arxiv.org/abs/2004.08128) | full text | Distinction between variational free energy and expected free energy; the epistemic term depends on the chosen future objective. | Accepted author preprint inspected; published in 2021. This source cautions against claiming EFE follows uniquely by moving VFE into the future; no evolutionary optimality result follows. |
| [`ramstead2023`](https://arxiv.org/abs/2205.11543) | full text | Distinguishes path-tracking, mode-tracking and mode-matching formulations of Bayesian mechanics and their assumptions. | Author preprint inspected and journal metadata verified separately. The finite simulation does not establish a physical Markov blanket, steady-state density, or path-integral reduction. |
| [`wright1931`](https://api.crossref.org/works/10.1093/genetics/16.2.97) | metadata only | Historical population-genetic context for finite-population evolutionary dynamics. | Publisher-deposited metadata checked; original full text not inspected. The implemented multinomial sampling kernel and its moments are specified and tested independently; this citation is not an exact reproduction claim. |
| [`efron1979`](https://api.crossref.org/works/10.1214/aos/1176344552) | metadata only | Historical attribution for bootstrap resampling. | Publisher-deposited metadata checked; publisher download returned an access page, not the article. Replicate-level resampling and percentile interval implementation are defined independently; no small-sample coverage guarantee is claimed. |
| [`clopper1934`](https://api.crossref.org/works/10.1093/biomet/26.4.404) | metadata only | Historical attribution for binomial confidence limits. | Publisher-deposited metadata checked; full text not inspected. Exact interval interpretation requires independent Bernoulli replicate outcomes with a common success probability; it does not describe biological uncertainty. |

## Growth and physical-assumption extension

See [Evolutionary bridges and their limits](../../evolutionary_bridges.md) for the
explicit population model, source versions, and independent arithmetic example.

- [`kelly1956`](https://homepage.sns.it/marmi/esameIUE/kelly.pdf): Repeated multiplicative capital growth and the distinction between expected capital and expected log growth. Institutionally hosted reproduction, marked reproduced with permission of AT&T, inspected at pp. 919-920; publisher-deposited metadata verified separately. Betting result supplies no universal biological fitness or free-energy equivalence.
- [`gillespie1974`](https://www.zoology.ubc.ca/let/pdfs/Gillespie1973.pdf): Selection on within-generation offspring variance under a finite-population diffusion approximation, distinct from temporal environmental variation. Institutionally hosted scan of the published 1974 article inspected at its printed pages; the year in the filename refers neither to the publication year nor to a separate cited article. Independent offspring variables and the density-regulation approximation are model assumptions, not universal fitness laws.
- [`biehl2021`](https://mdpi-res.com/d_attachment/entropy/entropy-23-00293/article_deploy/entropy-23-00293-v2.pdf): Specific counterexamples and additional assumptions needed in original FEP derivations; distinctions between blanket conditions and inference interpretations. Publisher PDF inspected, especially overview and argument map. Critique concerns specified derivations and does not invalidate agents whose free-energy objective is assumed by construction, nor constitute a blanket refutation of later FEP formulations.

## Interpretive rules

The bridge is conditional. For a fixed nonnegative weight vector and positive
normalizer, selection and Bayes updates share normalized multiplication. The
identification needs an explicit likelihood interpretation; mutation and finite
sampling add distinct operations. Harper's Section 2 provides the formal analogy;
it does not make every evolutionary process a literal inference algorithm.

The variational synthesis supplies a research program linking fast phenotypic
and slow evolutionary processes. The executable finite model is a deliberately
bounded construction. Its preferences, reproductive payoffs, inheritance kernel,
and coarse groups are specified inputs. Numerical agreement in that model does
not establish a universal fitness/free-energy equivalence. Ramstead and
colleagues distinguish assumptions for densities over paths from those for
steady-state densities over states; this repository does not certify either
physical construction merely by partitioning a finite vector.

Expected free energy must be stated by formula and by the probabilities used to
evaluate it. Friston and colleagues and Da Costa and colleagues supply process
and implementation context. Millidge and colleagues explain why EFE is not
uniquely obtained by treating variational free energy as a future quantity. A
preference-only controller, an information-seeking controller, and a population
with externally assigned reproductive weights need separate definitions and
comparisons.

Price and Wright provide historical context for selection and population-genetic
dynamics; current access qualifications are source-specific. Lande and Arnold's
published derivation directly supports the distinction between phenotypic
selection and inherited response. The model's finite equations and numerical
checks remain independently specified. A Price identity does not identify a
causal mechanism, and phenotypic association is not itself additive genetic
response.

Resampling and binomial intervals quantify repeated simulation outcomes under
the stipulated design. Efron and Clopper–Pearson are cited for methodological
provenance only in this access-qualified review. The implemented resampling unit,
interval formulas, treatment of zero/all successes, and independence assumptions
must be documented and verified separately. No empirical biological uncertainty,
population-wide causal effect, or guaranteed bootstrap coverage follows.

## Version and metadata corrections

- `friston2023` cites the published Entropy article, including Chris
  Fields. The published and author versions were inspected; the shorter-author-list arXiv
  record is not the only available source.
- `harper2010` identifies the revised arXiv version, whose dates the registry record states. It is explicitly a preprint. A later typesetting date within its PDF does
  not change the arXiv version history.
- `millidge2021` uses the journal year; the inspected accepted preprint is
  dated earlier. The same distinction between preprint inspection and journal
  metadata applies to `dacosta2020` and `ramstead2023`.
- `wright1931` identifies Genetics 16(2), 97–159, DOI
  `10.1093/genetics/16.2.97`; the separate erratum page is not the article.
- The Efron Crossref response does not supply page numbers. Its registry locator
  is therefore volume and issue only; missing pages have not been invented.

## Machine validation

`load_references(path)` returns immutable `Reference` records in registry order.
It refuses empty registries, missing or unexpected metadata fields, duplicate
keys/DOIs, invalid years, invalid access dates, and unsupported qualifications.
A primary article without a verified DOI records explicit `null` and a stable
HTTPS verification URL. Empty or malformed DOI strings remain invalid. Such
articles retain their source URL in BibTeX, and duplicate DOI-less source URLs
are rejected. The original Aalen-Johansen paper supplies this case; a JSTOR
stable identifier is not treated as a DOI.
`validate_citations(content, path, require_all=True)` additionally requires every
registry entry to be cited in the combined manuscript. The default allows a
partial section to omit sources. Unknown and malformed symbolic citations and
unmanaged numeric citations fail before rendering.
`render_citations` preserves validated symbolic citations for Pandoc;
`render_references` places the native bibliography. `render_bibtex` serializes
the strict registry with escaped text and explicit DOI URLs for software and
preprints. The caller inserts its own References heading and validates the
combined source before rendering individual sections. The compiled auxiliary
file must resolve exactly the cited keys without duplicates. The native PDF
fixture checks real destinations and DOI or stable-source link annotations, including compound
family names and records without page metadata.

Run the real-file tests with `uv run --frozen --no-sync pytest
 tests/test_scholarship.py`. Failure cases include unknown keys, invalid metadata,
duplicate DOI identity, malformed tokens, and uncited required sources. Those
controls demonstrate that successful rendering is a meaningful gate. These
checks establish consistency of the registry and citations, not truth of the
scientific claims associated with them.

## Expanded evolutionary and dynamical scholarship

The current revision integrates additional sources with substantive
roles in the introduction, methods, discussion and supplemental framework map.
The [primary-source research note](scholarship-expansion-research.md) records
selection-information theory, recursive selection, social reproduction,
information value, niche construction and microbial switching. The
[quantitative-genetic source note](evolutionary-scholarship.md) retains exact
equation and formal-import qualifications. The [dynamical methods
note](../methods/dynamical-renormalization.md) distinguishes generator reduction from
memory-free closure.

- Frank's derivation concerns information in population change, distinct from
  cue mutual information or an agent's objective. Price's recursive partitions
  and Hamilton's social model address different aspects of group interpretation.
- Donaldson-Matasci and colleagues and Rivoire/Leibler make information value
  conditional on strategy, environment, inheritance and signal structure. Acar's
  engineered switching system motivates an empirical comparator rather than
  validating the synthetic controller.
- Laland and colleagues supply an explicit resource-mediated inheritance
  mechanism. Rausher's abstract supports the environmental-confounding problem;
  full-text estimator verification is not claimed.
- Moran's publisher abstract identifies individual birth-death reproduction.
  Buchholz's abstract supports the exact-versus-approximate aggregation
  distinction. Their detailed original theorems were not inspected; local event
  rates and closure equations are stated independently.
- Zwanzig's abstract provides the historical memory-projection connection;
  Chorin and colleagues' author-hosted published paper was inspected directly
  for resolved, memory and initial-data terms. Morris and colleagues' full text
  supports simulation-design and Monte Carlo uncertainty reporting.

Primary metadata establishes source identity;
the article's inspected passage establishes its bounded use. This narrative
synthesis makes no systematic-search or exhaustive-review claim.
