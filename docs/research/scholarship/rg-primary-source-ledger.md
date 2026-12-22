# Primary-source ledger: variational synthesis, RG and finite projection memory

This is a source inspection and an implementation concordance, not an execution receipt. It supplies the figure count and custody language that the [reproduction map](../../reproduction/variational-synthesis-reproduction-map.md) relies on.

## Source identity and custody

The central source is Friston, Friedman, Constant, Knight, Fields, Parr and Campbell, *A Variational Synthesis of Evolutionary and Developmental Dynamics*, **Entropy 25(7),964**, DOI [10.3390/e25070964](https://doi.org/10.3390/e25070964). The [publisher article](https://www.mdpi.com/1099-4300/25/7/964) page was rate-limited during inspection, so the [official publisher PDF](https://mdpi-res.com/d_attachment/entropy/entropy-25-00964/article_deploy/entropy-25-00964-v2.pdf?version=1687741685) was retrieved and retained as a research source; its size and `SHA-256` are in [the source provenance record](../../rg-source-provenance.json).

Direct PMC requests returned a browser challenge rather than article content. The official [EuropePMC full-text XML for the same PMCID](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10378262/fullTextXML) was retrieved successfully; its size and `SHA-256` are in the same record. Its DOI, author list, section tree, equation markup and figure nodes identify the published article. The primary copies state the `CC-BY-4.0` license. Source images and text remain attributed to the authors.

The publisher PDF's figures and inspected page images are recorded in the same provenance record (`published_pdf_pages_visually_inspected`); the XML supplied readable text and equation structure. The PDF's extracted text contains duplicated hidden proof-stage material, so visible pages and XML govern locators. The author-hosted copy is an alternative version, not evidence that the publisher omitted a figure.

The [portable source-provenance record](../../rg-source-provenance.json) lists source URLs, exact hashes and the inspected scope. The publisher PDF is redistributed under its license in [the reference folder](../../../actinf_varsynth/docs/refs/README.md); the other source copies and the reading images are not bundled with the repository, and no claim here rests on saved MATLAB arrays or validation scripts that are not part of the repository.

## Published construction and exact locators

| Published location | Source object or condition | Relationship to the finite project |
|---|---|---|
| Section 2.1, Eqs. (1)–(2), pp.5–6; Figure 1 | Sparse particular partition, Langevin dynamics and the stated steady-density decomposition | Current finite models declare carriers and transition laws; they do not infer physical internal/blanket/external partitions or establish this continuum decomposition. |
| Section 2.2, Eqs. (3)–(6), pp.6–7 | State/path surprisal, generalized motion, least action and conditional path structure | A finite trajectory probability and a state-vector evolution remain distinct objects. A discrete sum of controller costs does not acquire the source's continuous path-action interpretation automatically. |
| Section 2.3, Eqs. (7)–(8), pp.7–8 | Coupling-based grouping into particular entities | Generator blocks are prescribed subsets of possible microstates, not inferred interacting physical entities. The maps have different domains. |
| Section 2.3, Eqs. (9)–(10), pp.8–9; Figure 2 | Alternating grouping and reduction, retaining slow descriptors | The project supplies nested aggregation, conditional lifting, transformed rates and clocks. Predictive recovery of this construction does not establish the paper's biological individuation. |
| Section 2.4, Lemma 1/Eq. (11), p.10 | Genotype/path likelihood identification at evolutionary steady state | The supplied offspring functional does not verify this hypothesis; a joint genotype–phenotype path model would be needed. |
| Section 2.4, Eqs. (12)–(15), pp.11–12 | Conditional fast/slow dynamics, including the fast classical/small-fluctuation treatment | Neither a generational label nor a generator eigenvalue establishes these physical assumptions. Solenoidal terms and stochastic conventions cannot be dropped without a stated approximation. |
| Section 3, Lemma 2/Eqs. (16)–(18), pp.12–14 | Variational representation with additional autonomous-dynamics and conditional-density assumptions | The finite posterior/VFE identities check probability relations on specified carriers; they do not prove the source's physical least-action construction. |
| Section 4, pp.14–16; Figure 3 | Variational recipe and synaptic-selection illustration | Native finite-phase GNN reconstruction retains inference/adaptation/structure roles while changing the state model and parameter update. It is an independent executable example. |
| Sections 5–6, pp.17–19; Figure 4 on p. 17 | Genotype–phenotype feedback schematic and explicit limitations | A diagram supplies an organizing hypothesis. Identifying its reproductive, developmental and likelihood mechanisms requires process-specific evidence. |

The primary construction is therefore more specific than arbitrary dimensional reduction. Its grouping identifies entities through coupling, whereas its reduction selects descriptors across time. The finite implementation tests a declared predictive transformation without claiming to derive those entities or the conditional fitness identification.

## Classical RG and projection sources

The [official Wilson Nobel lecture](https://www.nobelprize.org/uploads/2018/06/wilson-lecture-2.pdf) was freshly retrieved; its `SHA-256` is in the source provenance record. Printed pp.111–112 discuss successive effective descriptions and dimensionless fixed-point analysis; p.124 expressly cautions that RG transformations need not exhibit fixed points. This supports explicit scale transformations while withholding any fixed-point or universality claim for the finite hierarchy. The existing journal citation remains`wilson1983`; the lecture's delivery date and journal year are distinct.

Additional original sources sharpen this boundary:

- **`polchinski1984`**, DOI [10.1016/0550-3213(84)90287-6](https://doi.org/10.1016/0550-3213(84)90287-6): the [publisher-indexed abstract](https://www.sciencedirect.com/science/article/abs/pii/0550321384902876) describes cutoff-dependent effective Lagrangians in a specified scalar-field theory. Full-text retrieval timed out. It supports the field-theoretic comparison, not a claim that the present CTMC performs momentum-shell integration or perturbative renormalization.
- **`mori1965`**, DOI [10.1143/PTP.33.423](https://doi.org/10.1143/PTP.33.423): the [publisher-indexed abstract](https://academic.oup.com/ptp/article/33/3/423/1925580) describes a generalized Langevin treatment with collective motion and damping. Full derivation was not accessed. The project does not reproduce its transport coefficients or fluctuation–dissipation relation.

Existing `zwanzig1961`, `chorin2000` and `buchholz1994` remain qualified as recorded. The finite block identities are independently derived in `docs/research/methods/finite-rg-memory-derivation.md`; they are not attributed wholesale to abstract-only sources. Crossref response bytes verify the additions' complete identities and are included in the source manifest.

### Current source and classical comparators

The publisher HTML was read in full. Section 2.3 and
Figure 2 distinguish grouping through sparse sensory/autonomous coupling,
selection of invariant or slowly changing descriptors through reduction,
and recursive construction of higher-scale entities. The source's selected
descriptors include initial states and flow parameters. Its Jacobian example
illustrates why a time-scale ranking alone does not identify biological
individuals. Section 2.4 conditions the evolutionary likelihood relation
separately. The matrix identity over consecutive lags addresses predictive closure
on prescribed state spaces and is derived in the [finite generator
note](../methods/finite-rg-memory-derivation.md).

[Leslie's age-structured census](https://doi.org/10.1093/biomet/33.3.183)
compares an ordinary and condensed projection in the original paper's
discussion of the characteristic roots. The dominant growth factors agree
after conversion of the census interval while the secondary roots can
differ. [Esposito's stochastic thermodynamics](https://doi.org/10.1103/PhysRevE.85.041125)
and [author preprint](https://arxiv.org/abs/1112.5410) give another
specific reduction target. Sections III and IV separate dynamical
aggregation from entropy bookkeeping and analyze recovery under rapid
thermalization within mesostates. The [publisher-linked erratum](https://doi.org/10.1103/PhysRevE.86.049904)
is noted. The finite probability diagnostics do not estimate thermodynamic
reservoir currents or entropy production.

### Relative entropy at fine, coarse and observed resolutions

[Morimoto's original Markov-process H-theorem](https://www.jstage.jst.go.jp/article/jpsj1946/18/3/18_3_328/_article/-char/en)
provides historical context for monotonicity without microscopic reversibility.
The project applies data processing to a stochastic fine propagator and
its preserved positive reference. [Ge and Qian](https://doi.org/10.1103/PhysRevE.81.051133)
give a master-equation account in which stationary-reference relative entropy
has a Lyapunov role. Their [author manuscript](https://arxiv.org/abs/0911.3984),
Sections II and III, distinguishes its dissipation in the studied physical
setting from housekeeping and heat quantities. The finite RG comparison
reports dimensionless information and tests where an observed coarse
divergence can rise while the fine divergence contracts. The stationary
conditional decomposition also applies to fixed-evidence variational free
energy when the reference is replaced by the posterior.

## Current code correspondence and analytical obligations

`src/synthesis/renormalization.py` uses column probability laws, deterministic state aggregation, a stationary conditional lift and positive time dilation. `renormalize` forms the effective generator; the `GeneratorRG` diagnostics separately evaluate lumpability, propagators, semigroup failure and the memory kernel. Conservation and pushed-forward stationarity establish a valid effective generator without establishing transient closure.

The `rg_memory`, `rg_volterra`, `rg_resolvent` and hierarchy modules carry a complete declared projection calculation. The unresolved component is a signed residual, not an independently normalized hidden population. Its initial value matters separately from the retained coarse law. The [finite derivation](../methods/finite-rg-memory-derivation.md) distinguishes:

- **All-initial-law closure:** the unresolved-to-resolved coupling vanishes, removing memory and forcing for every fine preparation.
- **Invariant lifted states:** the resolved-to-unresolved coupling vanishes. Lifted preparations close, while off-lift preparations can still force the retained evolution.
- **Conditional-lift preparation:** initial forcing vanishes for that initial law, while memory can remain.
- **Vanishing kernel:** this alone identifies neither strong closure nor absence of initial forcing; cancellation and invariant-lift examples must be distinguished.

The complete time-domain equation can be checked against direct fine propagation, with numerical history integration evaluated independently. Its Laplace-domain elimination supplies a resolvent comparison at admissible arguments. A memory norm, stationary residual, retained eigenvalue or lifted-semigroup agreement each answers a narrower question than predictive agreement over arbitrary initial laws. The prepared initial-slip family provides an analytical control for dropping forcing when the kernel is zero. These are analytical CTMC results with numerical acceptance targets, not Lean theorems; execution evidence comes from the reproduction receipt.

## Source-sign and physical-assumption checks

Published Eq. (16) gives variational free energy as divergence minus log evidence. Thus its consistent bound is on **negative log evidence**; negative VFE supplies a lower bound on log evidence. The remark that follows it instead uses an imprecise “upper bound on log evidence” phrase. The manuscript follows the equation and distinguishes this sign from software quantities called free energy.

The source's convex-Lagrangian argument also requires its convexity hypothesis. Gaussian innovations do not alone establish global convexity of a squared residual in arbitrary nonlinear state coordinates. No local Jacobian, successful finite filter or conserved generator is used here to infer global least-action convergence. Likewise, the steady-state and path-partition hypotheses are not consequences of merely normalizing a finite distribution.

## Author software: inspected reference, not executed backend

The [primary software note](https://www.frontiersin.org/journals/systems-neuroscience/articles/10.3389/fnsys.2011.00080/full) points to SPM's DEM demonstration of synaptic selection. The following official sources were re-read at the historical immutable commit pinned in the [reproduction map](../../reproduction/variational-synthesis-reproduction-map.md):

- `DEM_demo_dendrite.m`: continuous dynamics, inversion, precision-sensitive prior comparison and contact relocation; observations are regenerated after changes.
- `spm_lotka_volterra.m`: nonlinear latent-flow helper.
- `spm_log_evidence.m`: returned score is reduced-model minus full-model log evidence under its stated Gaussian approximation. Relocation logic must be interpreted with that sign and the actual alternative prior.
- `LICENCE`: retained with reference text copies. These files are research evidence, not imported or relicensed project implementation.

This pin is neither asserted to be the latest SPM release nor established as the exact revision used in the 2023 figure. No MATLAB/SPM code, saved workspace or original random stream was run. A similar-looking GNN plot does not establish source-run equivalence. The current GNN remains the project's actual inference backend; its approximate residual precision adaptation is distinct from SPM generalized inversion and analytic prior-change evidence.

## Registry scope

The registry carries the published `friston2023` record with its author list and version-specific inspection, together with the classical RG and projection sources cited above. Manuscript prose retains every registered token, figure and equation, and registers no numerical result from this ledger. The ledger is a source-custody and concordance record; no environment, Git state or scientific runtime is changed by reading it.
