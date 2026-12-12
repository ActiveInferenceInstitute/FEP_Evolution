# Evolutionary scholarship and imported foundations

This note records the evolutionary sources in `config/references.json` and the imported formal modules they motivate. It complements [the source map](scholarship.md). The manuscript keys are `lande1979`, `robertson1966`, `lande1982`, `etterson2001`, `franks2007`, `lenski1991`, and `fepformal2026`. Each manuscript citation uses its own `[@key]` token, and the bibliography validator requires every registered reference to be cited in the complete manuscript. The [scholarship expansion](scholarship-expansion-research.md) and the [source guide](scholarship.md) add the information, social and ecological interpretations. Lande and Arnold's original published article is inspected in full text. The formal-import mappings below are tied to the admitted source revision recorded in `config/upstream_sources.json`; the theorem inventory itself is in the [formal crosswalk](../../reproduction/formal-synthesis-crosswalk.md).

## Quantitative genetics and biological settings

| Source key | Verified primary source and appropriate use | Qualification and boundary |
|---|---|---|
| `lande1979` | [Lande, multivariate evolution and brain-body allometry](https://academic.oup.com/evolut/article-abstract/33/1Part2/402/6871290) supplies historical attribution. | Publisher metadata inspected; subscription text unavailable. The response equations below are stated with their own assumptions, rather than claimed as a checked transcription. |
| `robertson1966` | [Robertson, dairy-cattle culling](https://www.cambridge.org/core/journals/animal-science/article/abs/mathematical-model-of-the-culling-process-in-dairy-cattle/DBA6E1B59B0DF3B71D7A28B779442600), the extract points on selection differentials, distinguishes phenotypic differential from genetic gain. | Publisher extract and metadata inspected. Multiplication by heritability requires matching genetic and phenotypic regressions in this culling model. The article year is the one in the registry; its online date is later. |
| `lande1982` | [Lande, life-history evolution](https://esajournals.onlinelibrary.wiley.com/doi/10.2307/1936778) connects demographic fitness weighting with genetic correlations among traits. | Publisher abstract inspected. Weak selection and nearly stable age structure qualify the approximation; constant phenotype- and age-specific rates qualify the adaptive-topography claim. |
| `etterson2001` | [Etterson and Shaw, prairie-plant adaptation](https://pubmed.ncbi.nlm.nih.gov/11588260/) reports that antagonistic genetic correlations can restrict predicted response despite genetic variance in selected traits. | Author abstract and metadata inspected. This motivates correlated traits, but supplies no estimated covariance matrix for our synthetic study. |
| `franks2007` | [Franks, Sim and Weis, flowering time](https://www7.nau.edu/mpcer/direnet/publications/publications_f/files/Franks_et_al._2007_PNAS_rapid_plant_evolution_to_drought.pdf) uses stored ancestors, descendants and hybrids of *Brassica rapa* in common environments to study drought-associated phenological evolution. | Published PDF inspected, particularly pp. 1279-1281. Heritability was estimated in the greenhouse; selection came from field observations. The authors discuss varying selection and seed banks as limitations of predicted response. |
| `lenski1991` | [Lenski and colleagues, experimental *E. coli* evolution](https://www.journals.uchicago.edu/doi/abs/10.1086/285289?journalCode=an) provides empirical context for adaptation and divergence of independently evolving clonal populations. | Publisher abstract inspected; author-hosted PDF retrieval failed. Clonality and stochastic substitution histories motivate an asexual setting but do not calibrate the synthetic mutation kernel or reproductive weights. |

These are biological motivations and interpretive comparisons. No empirical data
from these studies were imported (the foraging records are a separate source), no reported population was fitted, and the
synthetic trait covariance must not be described as an estimated additive genetic
covariance. Flowering date, fecundity, survival and microbial reproductive success
are distinct observables, with their own units, census definitions and inheritance
models.

## Equation qualifications

For a finite parental distribution \(p_i\), nonnegative reproductive weights
\(w_i\) and \(\bar w=\sum_i p_iw_i>0\), the selected distribution is
\(p_i^{\rm sel}=p_iw_i/\bar w\). For any fixed trait \(z_i\), its selection
differential is exactly
\(S=\operatorname{Cov}_p(z,w)/\bar w\). This is a change in the selected
parental mean; it becomes an offspring response only after inheritance is
specified. `Evolution.weighted_price` retains the transmission term
\(\mathbb E_p[w(z'-z)]/\bar w\).

Write a vector phenotype as \(\mathbf z=\mathbf a+\mathbf e\), with additive
breeding values \(\mathbf a\). Under unbiased transmission of breeding values,
a stable environmental mean, and the appropriate parental reproductive weights,
the inherited mean response is represented by
\(\operatorname{Cov}(\mathbf a,w)/\bar w\). To obtain the familiar
\(\Delta\bar{\mathbf z}=\mathbf G\boldsymbol\beta\), additionally posit
\(w/\bar w=1+\boldsymbol\beta^T(\mathbf z-\bar{\mathbf z})+\epsilon\),
\(\operatorname{Cov}(\mathbf a,\epsilon)=0\), and
\(\operatorname{Cov}(\mathbf a,\mathbf z)=\mathbf G\). The last condition
holds in the additive decomposition when genetic and residual components are
uncorrelated. A phenotypic least-squares residual being orthogonal to phenotype
does not itself establish orthogonality to breeding value. An invertible
phenotypic covariance \(\mathbf P\) permits the descriptive gradient
\(\boldsymbol\beta=\mathbf P^{-1}\mathbf S\); that algebra alone does not
establish an inherited response.

In a single dimension the corresponding conditions give
\(R=h^2S\), with \(h^2=V_A/V_P\). Robertson's extract directly warns that
this prediction can fail when selection acts through a culling variable whose
genetic and phenotypic regressions differ. These are model assumptions to test,
not consequences of observing a phenotypic selection differential. The existing
Lean file does not prove the multivariate breeder equation or estimate a genetic
covariance matrix.

For the same fixed fitness function evaluated before and immediately after
selection, `Evolution.selection_fitness_gain` states
\(\bar w_{\rm sel}-\bar w=\operatorname{Var}_p(w)/\bar w\), and
`Evolution.selection_mean_fitness_nondecreasing` proves nondecrease. This is a
finite selection-only identity. It is not Fisher's general additive-genetic
theorem, and it does not cover mutation, recombination, changing environments,
or frequency-dependent reassignment of fitness between the evaluations.

An asexual mutation-selection construction can instead specify
\(p'_j=\sum_i p_i^{\rm sel}M_{ij}\), where each row of \(M\) is a normalized
nonnegative offspring-type distribution. That kernel is an assumption about
inheritance and mutation. The cited microbial experiment provides context, not
evidence that this finite kernel equals a measured mutation process.

## FEP_Formal source identity and precise import boundary

The software citation `fepformal2026` identifies Daniel Ari Friedman's
`fep_formal` software. The software DOI `10.5281/zenodo.23631895` identifies
an earlier archive. The concept DOI is `10.5281/zenodo.23196891`.
The admitted source revision is the `fep_formal` row of the
[generated pins](../../reproduction/current-reproduction.md#upstream-source-identities); this revision, rather than the version
label alone, binds the module statements below. The CFF also contains a separate
preferred article citation, DOI `10.5281/zenodo.23607007`; the registry entry here
is explicitly for the software, not a claim to have reviewed that article.

The actual imports in [formal/Evolution.lean](../../../formal/Evolution.lean) are
`FepSketches.finite_probability`, `FepSketches.finite_information`,
`FepSketches.decision_risk`, `FepSketches.active_inference`, `FepSketches.information_geometry`,
`FepSketches.geometric_optimization`, `FepSketches.temporal_inference` and
`FepSketches.finite_markov_dynamics`; the table below maps the modules that carry the equations of this note.

| Equation or construction | Exact imported identifier and pinned module | Conditions and scope |
|---|---|---|
| Posterior times evidence equals prior times likelihood | `FEP.FiniteKernel.posterior_mul_predictive`, `finite_probability.lean` | Finite normalized law and kernel, positive predictive probability of the observed outcome. The local `Evolution.selection_eq_posterior` additionally chooses fitness equal to that likelihood. |
| \(D_{\rm KL}(p\Vert q)=H(p,q)-H(p)\) | `FEP.FiniteInformation.finiteKL_eq_crossEntropy_sub_entropy`, `finite_information.lean` | Finite normalized laws and strictly positive reference mass at every point. The condition prevents interpreting totalized real logarithms at zero as ordinary extended-real KL. |
| Selection information lost through a shared channel | `FEP.DecisionRisk.finiteKL_gap_eq_posterior`, `decision_risk.lean` | Selection with nonnegative weights of positive mean supplies the required support inclusion. The conditional remainder applies to a common finite channel, including sparse transmission. |
| EFE equals preference risk plus likelihood ambiguity | `FEP.ActiveInference.expectedFreeEnergy_eq_risk_add_ambiguity`, `active_inference.lean` | A `GenerativeModel` with `FullSupport`: positive predicted states, predicted outcomes and preferences. EFE is defined as pragmatic cost minus mutual information; the epistemic sign is a definition, not a universal theorem about evolution. |
| Replicator vector is a categorical natural gradient | `FEP.GeometricOptimization.replicator_naturalGradient_equivalence`, `geometric_optimization.lean` | A `CategoricalFisherCarrier` certifies positive law and Fisher lowering on simplex tangents. The result identifies the vector with the natural gradient of centered fitness; it is not a theorem about every mutation-selection process or a discrete solver's convergence. |

The modules and citation file are pinned at the admitted revision:

<!-- generated:fep-formal-files -->
| Admitted file |
|---|
| [`lean/FepSketches/finite_probability.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/finite_probability.lean) |
| [`lean/FepSketches/finite_information.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/finite_information.lean) |
| [`lean/FepSketches/active_inference.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/active_inference.lean) |
| [`lean/FepSketches/information_geometry.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/information_geometry.lean) |
| [`lean/FepSketches/geometric_optimization.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/geometric_optimization.lean) |
| [`CITATION.cff`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/CITATION.cff) |
| [`lean/FepSketches/controlled_markov.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/controlled_markov.lean) |
| [`lean/FepSketches/temporal_inference.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/temporal_inference.lean) |
| [`lean/FepSketches/finite_markov_dynamics.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/finite_markov_dynamics.lean) |
| [`lean/FepSketches/variational_duality.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/variational_duality.lean) |
| [`lean/FepSketches/markov_blanket.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/markov_blanket.lean) |
| [`lean/FepSketches/native_blanket.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/native_blanket.lean) |
| [`lean/FepSketches/decision_risk.lean`](https://github.com/ActiveInferenceInstitute/fep_formal/blob/7a718848963203326d271d6f5bf261f1a3a71645/lean/FepSketches/decision_risk.lean) |
<!-- /generated:fep-formal-files -->

These are source-level mappings. Actual Lean build and axiom receipts must be
checked separately for the manuscript's claimed build. Importing a module does
not establish biological identification, data adequacy, physical Markov blankets,
or catalog-wide formal verification. Local Price and fixed-fitness theorems are
owned by this repository; they should not be attributed to upstream as if they
were imported declarations.

## Author block

The admitted public CFF identifies **Daniel Ari Friedman**, **Active Inference
Institute**, contact **daniel@activeinference.institute**, ORCID
[0000-0001-6232-9096](https://orcid.org/0000-0001-6232-9096). These details come from the public source metadata above, not from initials.
No postal address or additional institutional affiliation is recorded for this
manuscript.

## Source access

Source retrievals, inspected passages and pinned citation metadata back the registry. Access qualifications in the registry describe exactly the material inspected; a publisher page or abstract is never promoted to full-text review. This source map is a bounded research note, not a systematic literature review or an independent review of the implementation.
