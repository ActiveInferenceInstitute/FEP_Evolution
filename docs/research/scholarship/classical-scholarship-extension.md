# Classical quantitative biology and information scholarship extension

This note records the classical quantitative-biology and information sources with their inspection scope and permitted use. It expands the classical mechanisms and statistical questions used by the analytical concordance, rather than assigning every source the same FEP interpretation.

## Evidence and claim ledger

The `full_text` qualification means relevant original passages were inspected, not that every theorem in an entire monograph was audited. Source-hosted copies of original papers remain primary text; their hosting location and inspected passages are stated below. Publisher-deposited Crossref responses establish bibliographic identity separately from text access. Their original bytes, sizes and `SHA-256` hashes are listed in `sources/evidence-manifest.json`.

| Key and primary identity | Inspected evidence | Permitted use and boundary |
|---|---|---|
| `fisher1922`, [Royal Society original publication](https://royalsocietypublishing.org/doi/10.1098/rsta.1922.0009), DOI **10.1098/rsta.1922.0009** | Original [article scan](https://errorstatistics.com/wp-content/uploads/2021/04/fisher-1922.pdf): definitions, statistical specification and sufficiency passages, especially printed pp.309–316 and330–331. Crossref publication identity. **Full text, selected passages.** | Distinguish sampling-model likelihood, estimation and information-preserving statistics. No claim that maximum likelihood is universally sufficient, or that likelihood itself is a posterior. |
| `haldane1927`, [Cambridge original publication](https://www.cambridge.org/core/product/identifier/S0305004100015644/type/journal_article), DOI **10.1017/S0305004100015644** | Original Part V in the [Haldane collected scan](https://pdf.jbshaldane.org/books/1932-Causes-of-Evolution/haldane-MathematicalTheoryOfNaturalAndArtificialSelection-1924-1932.pdf), printed pp.838–844, PDF pp.58–64. **Full text, Part V.** | Rare-lineage offspring distributions and survival differ from deterministic frequency accounting. Branching assumptions remain explicit; no special establishment approximation is generalized. Earlier parts and later reprint introductions are not substituted for Part V. |
| `kimura1955`, [PMC original scans](https://pmc.ncbi.nlm.nih.gov/articles/PMC528040/), DOI **10.1073/pnas.41.3.144** | Printed pp.144–145 inspected as actual PMC page images; image originals retained. Crossref publication identity. **Full text, selected passages.** | Neutral drift has a population distribution and a continuous approximation with explicit assumptions. Random mating, nonoverlapping generations and absence of selection, mutation and migration delimit this example. No spectral-solution replication is claimed. |
| `shahshahani1979`, [AMS owner](https://www.ams.org/memo/0211), DOI **10.1090/memo/0211** | Publisher-deposited identity and owner URLs inspected; AMS endpoints returned access challenges. **Metadata only.** | Establish the historical existence of the linkage-and-selection framework. No specific metric, natural-gradient formula or general gradient-flow theorem is attributed from unread text. |
| `kullback1951`, [Project Euclid owner](https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-22/issue-1/On-Information-and-Sufficiency/10.1214/aoms/1177729694.full), DOI **10.1214/aoms/1177729694** | Publisher-deposited author/title/locator identity. Article and download endpoints exposed an access iframe. **Metadata only.** | Establish historical bibliographic provenance. Current formulas are derived locally or tied to separately inspected primary mathematics; no uninspected sufficiency theorem is imported. |
| `csiszar1975`, [original article at MIT](https://web.mit.edu/6.291/www/handouts/csiszar_Idiv.pdf), DOI **10.1214/aop/1176996454** | Original printed pp.146–149 visually inspected; bounded source PDF and reading images retained. **Full text, selected passages.** | Relative entropy depends on support; projection existence requires stated convexity, closure and finite-divergence conditions. It is not a metric. No claim that every evolutionary trajectory is a projection. |
| `jaynes1957`, [original paper in author archive](https://bayes.wustl.edu/etj/articles/theory.1.pdf), DOI **10.1103/PhysRev.106.620** | Original printed pp.620–622 visually inspected; publisher identity and original PDF retained. **Full text, selected passages.** | Probability assignment from partial information is distinct from physical specification of states. No biological entropy-maximization law or EFE derivation is imported. |
| `blackwell1953`, [Project Euclid owner](https://projecteuclid.org/journals/annals-of-mathematical-statistics/volume-24/issue-2/Equivalent-Comparisons-of-Experiments/10.1214/aoms/1177729032.full), DOI **10.1214/aoms/1177729032** | Original abstract reproduced in the [Blackwell collected-paper archive](https://celebratio.org/Blackwell_DH/article/255/); Crossref identity. **Abstract and metadata.** | Decision-problem comparisons motivate an operational comparator. A single retained divergence is not presented as a complete experiment ordering. No comparison theorem is newly formalized. |
| `cohen1966`, [publisher abstract](https://www.sciencedirect.com/science/article/abs/pii/0022519366901883), DOI **10.1016/0022-5193(66)90188-3** | Primary abstract retrieved from publisher-indexed text; direct access was intermittently refused. Crossref identity. **Abstract and metadata.** | Germination versus dormant-seed retention motivates variable-environment growth comparisons. No optimal-fraction formula, measured seed parameter or asymptotic result is imported into the switching application. |
| `levins1962`, [publisher abstract](https://www.journals.uchicago.edu/doi/10.1086/282245), DOI **10.1086/282245** | Publisher abstract, author, original date and locator inspected. **Abstract and metadata.** | Niche-specific fitness and environmental heterogeneity motivate specialization and diversification. No exact trade-off condition is attributed beyond the inspected abstract. |

The Kimura source selected for citation is the original neutral-drift paper, not the later diffusion review. The latter's candidate metadata remains retained as unused research evidence. The Csiszár choice is the verified original projection paper; no unverified DOI was assigned to the earlier information-type-measures paper. Existing Moran, Wright, Taylor–Jonker, Price, Robertson, Lande, Kelly, Gillespie, Kussell, Acar and Beaumont records are retained rather than duplicated.

## Analytical use and actual formal ownership

The manuscript connects distinct questions: what population process generates descendants; what observations retain about a declared law; and what objective is evaluated across an environment history. Classical results constrain each interface. They are not redescribed as consequences of a universal variational biological law.

The downstream proof declarations reuse the real imported `FiniteLaw`, `FiniteKernel.comp`, finite-information chain rule and active-inference definitions. They are:

- Chronological selection composition requires nonnegative stage weights and positive initial/product means. Observable transport composes through the actual imported kernels, including distinct carriers.
- Changed evaluation adds its own term to selection and transmission. A nondecreasing potential additionally requires nonnegative selection covariance and rowwise transmission expectations no smaller than the parental potential.
- Joint KL preservation retains the ancestor coordinate and assumes a strictly positive reference law and channel. It is not an output-marginal data-processing proof or a Blackwell comparison theorem.
- Likelihood selection uses the actual model-predicted state law and outcome likelihood, at positive evidence. Posterior-form VFE uses upstream totalized finite KL. Ordinary or extended-real KL additionally requires recognition absolute continuity with respect to the posterior.
- The policy identity uses the actual policy prior, EFE and posterior, under upstream `FullSupport`; real precision is mathematically unrestricted. A reproductive reading remains an external model assignment.
- The expected-output identity uses the actual inference–action joint law, `FullSupport` and action-interface consistency. It is an arithmetic expectation under the supplied initial state and model transitions; an updated cue law, independent world identification and offspring interpretation are additional inputs.

Admission of these declarations, the artifact hashes and the theorem and axiom inventory come from the fresh formal build and its negative controls for the exact source cut, not from this note. The sparse transmission proof characterizes equality by constancy of reproductive weight among occupied ancestors sharing an output. The logarithmic candidate gap and complete reproductive-policy alignment keep their analytical status.

## Phenotypic switching and variable-environment growth

The switching application specifies an inherited phenotype, a shared Markov environment per generation and private noisy cues of current mismatch. Retain/switch actions alter phenotype compatibility through the authored GNN transition; they do not control the external environment. A positive world-defined reproductive map and switching cost remain separate from native EFE scoring.

Conditional expected-abundance matrices propagate phenotype composition within an environment history. Independent enumeration of finite histories targets expected log total abundance over the declared horizon. The environment is random; integer demographic reproduction is not simulated in that large-cohort construction. Initial composition, horizon and history law therefore remain part of the estimand. This is not an asymptotic Lyapunov-exponent estimate, an extinction probability, a measured switching-rate fit or a replication of any cited experiment.

Cue-blind switching comparators make specialization and diversification substantive alternatives to state-sensitive control. The symmetric sensor and identity/swap action channel make policy mutual information action-invariant in this particular construction; the study verifies and reports agreement of full-EFE and preference-only policies rather than inventing an epistemic advantage. This analytical property belongs to the authored model, not to the abstract-only classical sources.

## Finite-census and growth comparators

The following records carry their inspection scope. Their role is to give each classical recovery a source-specific boundary. The analytic illustrations in the Results are derived for this manuscript.

| Record | Primary material inspected | Role |
|---|---|---|
| `cannings1974` | [Original Cambridge PDF](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/021DA6E54477DA691253699280509526/S0001867800045365a.pdf/latent_roots_of_certain_markov_chains_arising_in_genetics_a_new_approach_i_haploid_models.pdf), Introduction and sections 3.1–3.2. | Separates exchangeability from independent Wright replacement and identifies the census assumptions. |
| `zhao2013drift` | [Original Genetics article](https://doi.org/10.1534/genetics.113.152017), the discrete process and diffusion-boundary discussion. | Separates finite count probabilities and boundary masses in diffusion. |
| `heywood2005` | [Original abstract and issue record](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.0014-3820.2005.tb00939.x). | Distinguishes the linear parent–offspring regression from other transmission terms. |
| `henshaw2020` | [Original Evolution paper](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/evo.14091), causal-model overview and methods. | Separates measured selection associations from pathway-specific claims about reproduction. |
| `lewontin1969growth` | [Original abstract and issue record](https://pubmed.ncbi.nlm.nih.gov/5256406/). | Motivates distinct arithmetic and multiplicative-growth comparisons. |
| `ellner2011eco` | [Original Ecology Letters paper](https://onlinelibrary.wiley.com/doi/10.1111/j.1461-0248.2011.01616.x), analytical overview and causal diagram. | Separates heritable effects on ecology from plasticity, structure and direct environmental change. |
| `loreau2001` | [Original abstract and indexed issue record](https://pubmed.ncbi.nlm.nih.gov/11452308/). | Shows a Price-analogous yield partition with species and monoculture baselines. |
| `shimizu2010chemotaxis` | [Original Molecular Systems Biology paper](https://link.springer.com/article/10.1038/msb.2010.37), Synopsis and dynamic-stimulus results. | Provides a measured kinetic comparator for held-out cue and perturbation responses. |
| `levin1992scale` | [Original Ecology paper, university-hosted scan](https://www.columbia.edu/cu/e3bgrads/JC/Levin_1992_Ecology.pdf), ecological heterogeneity and scale discussion. | Separates the observation scale from predictive closure of a biological process. |

The accompanying Results give independently derived illustrations of nonlinear finite-census prediction, neutral absorption, nested Price accounting, breeder residuals and growth rankings. These illustrations specify the estimand and assumptions for each recovery. The simulation outputs and empirical source studies retain their separate roles.

## Fixation probability, time and sample inclusion

The finite census extension uses the following primary sources. The small count-chain example is derived from the declared discrete binomial kernel with exact fractions.

| Record | Evidence inspected | Role |
|---|---|---|
| `kimura1962fixation` | [Original Genetics article scan](https://www.zoology.ubc.ca/let/pdfs/Kimura_1962.pdf), printed pp. 713–715. | Distinguishes fixation within a time interval from eventual fixation under a diffusion approximation. |
| `kimuraohta1969fixation` | [Original Genetics article](https://academic.oup.com/genetics/article-pdf/61/3/763/35334945/genetics0763.pdf), printed pp. 763–764 and Eqs. (1)–(4). | Identifies conditional time to fixation as a separate estimand. |
| `doob1957` | [Original article](https://www.numdam.org/item/10.24033/bsmf.1494.pdf), sections 4 and 5. | Establishes historical attribution for conditioning Markov paths by a harmonic function. The finite census derivation uses its own discrete probability argument. |
| `zhao2013fixation` | [Original Genetics article](https://pmc.ncbi.nlm.nih.gov/articles/PMC3813879/), conditional fixation law and Appendix A. | Connects deadline-based selection of paths to an apparent additional force in a diffusion description. |
| `zhao2014conditioned` | [Original abstract and bibliographic record](https://pubmed.ncbi.nlm.nih.gov/25173081/). | Cites exact finite Wright–Fisher endpoint-conditioned simulation. The table in the manuscript is an independent census enumeration. |
| `shafiey2017fixation` | [Original abstract and bibliographic record](https://pubmed.ncbi.nlm.nih.gov/28648561/). | Motivates the stochastic representation of eventually fixing trajectories. The neutral specialization here follows directly by size-biasing a binomial row. |

This manuscript keeps the fixation deadline, sampling rule and latent offspring law explicit. Its small-population neutral witness also shows that strong lumpability of the absorbed-versus-segregating transition does not preserve a fixation assay when loss and fixation share the absorbed block. The witness supplies analytical evidence about that count model.

## Where the sources are used

The Introduction, analytical Results, Discussion and scholarship supplement cite these records, and the References chapter carries an access-scope note before the generated bibliography. The registry requires that every record is cited, and checks that no handwritten numerical result or equation appears in the templates. Switching competitors are the authored synthetic construction; empirical switching kinetics and demographic abundance fluctuations remain prospective. Runtime proof and application claims are bound to their own receipts.
