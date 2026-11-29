## Lande–Arnold selection gradients and the inherited response

### A selection association does not identify the inherited response

The Price accounting result also locates the additional assumptions behind quantitative-genetic prediction. Unbiased mean transmission of additive breeding values reduces the inherited response to a selection covariance [@robertson1966]. A phenotypic regression supplies a descriptive gradient. Predicting inherited response by multiplying that gradient by the genetic covariance matrix additionally requires the genetic residual covariance to vanish. Equation {{eqref.breeder_conditions}} keeps these statements distinct [@lande1983].

A counterexample quantifies the gap. Take a scalar phenotype equal to the sum of independent centered terms, an additive breeding value and an environmental deviation, each taking values {{witness.selection.support_low}} and {{witness.selection.support_high}} with equal probability. Set relative fitness to a baseline of unity plus the environmental deviation times {{witness.selection.fitness_slope}}. The phenotypic selection differential is {{witness.selection.differential}} and the phenotypic variance is {{witness.selection.phenotypic_variance}}, so the regression gradient is {{witness.selection.gradient}}. The breeding value has variance {{witness.selection.breeding_variance}} and is independent of relative fitness. Its actual selection covariance is {{witness.selection.actual_covariance}}. The genetic residual covariance is {{witness.selection.residual_covariance}} and cancels the positive breeder prediction {{witness.selection.breeder_prediction}}.

The same residual logic applies to direct parent–offspring records. Project the conditional descendant trait mean on the scalar parental trait under the unselected parental law. Suppose that every contributing ancestral state with the same phenotype also has the same conditional descendant mean under the transmission kernel. Then the difference between the expected descendant mean and the unselected parental mean is the unweighted parent–offspring mean shift plus the projection slope times the phenotypic selection differential, with a covariance correction for the projection residual.

{{eq.breeder_projection_residual}}

The residual is orthogonal to the trait by construction. It can still covary with fitness through a nonlinear dependence on phenotype. This specialization of Price accounting identifies why a parent–offspring slope and the additive genetic interpretation of heritability require different evidence [@heywood2005].

The Gaussian stabilizing-selection and exponential-tilt settings recover the supplied classical response formulas under their respective distributional assumptions, as recorded in Equations {{eqref.phenology_response}} and {{eqref.exponential_response}}. The finite inherited-precision example instead uses explicit clonal transmission and finite Price accounting. Connecting an inference parameter to reproduction can therefore retain conventional evolutionary mechanisms without assigning that parameter an unsupported additive-genetic interpretation.

The biological examples instantiate the selection, transmission, and covariance relations developed in the analytical concordance. Constructed populations make reproductive weights, inherited values, and sensory hypotheses explicit, so their computed responses show how those relations compose with an active-inference controller. All observations in these demonstrations are generated from the declared models and parameters.

### A genetic rank constraint limits the cross-environment response

Equation {{eqref.reaction_norm_response}} supplies a counterexample to reasoning separately from the local gradients. Suppose the additive breeding values in each environment are the same centered unit-variance variable and independent environmental deviations give the phenotypes full-rank covariance. In the Gaussian exponential-tilt setting, use equal and opposite gradients across the environments. The common breeding value then cancels from the log reproductive weight. The inherited means remain unchanged despite nonzero directional phenotypic gradients. With the first gradient alone, the inherited means shift by the same amount. The contrast between them remains fixed even in that case [@via1985reaction].

This analytic witness fixes the genetic rank and changes the supplied gradient. A cue intervention can strongly change expressed behavior while leaving the inherited contrast fixed. An additional perturbation that distinguishes controllers at the same expressed response would need to target observations with different predictions under their respective policy or memory models.

### Scalar and correlated responses are evaluated from their classical formulas

The phenology breeder and Robertson responses are {{bio.phenology.breeder_response}} and {{bio.phenology.robertson_price_response}} days. These are evaluations of the corresponding analytic expressions under the declared additive, Gaussian construction.

The multivariate inherited response is {{bio.life_history.response}} standardized units, compared with {{bio.life_history.diagonal_control_response}} under diagonal genetic covariance. This contrast illustrates why a phenotypic selection differential and an inherited response require different covariance information.

\autoref{fig:biological-settings} places the analytic controls on their respective biological units, including the transmission intervention at fixed forager weights.

![Synthetic recovery of selection and inheritance relations. Microbial controls separate selection and transmission. Plant phenology separates selected parents and inherited offspring means. A diagonal-covariance control isolates correlated inherited responses. The forager panel compares clonal offspring with the stochastic transmission intervention (diamonds) at fixed enumerated reproductive weights.](figures/biological_settings.pdf){#fig:biological-settings}

### Finite-cohort simulations connect the analytic responses to sampling and inheritance

The phenology response mean is {{bioensemble.phenology_responses.mean}} days with Monte Carlo standard error {{bioensemble.phenology_responses.mcse}} days. The mean full-minus-diagonal trait response is {{bioensemble.life_history_paired_difference.mean}}, with paired Monte Carlo standard error {{bioensemble.life_history_paired_difference.mcse}} in standardized trait units. These simulations connect the analytic expressions to explicit sampling and inheritance mechanisms; their standard errors quantify estimation of simulation means [@morris2019].

The minimum and median effective parent counts are {{bioensemble.effective_parent_counts.phenology_minimum}} and {{bioensemble.effective_parent_counts.phenology_median}} for phenology, and {{bioensemble.effective_parent_counts.life_history_minimum}} and {{bioensemble.effective_parent_counts.life_history_median}} across multivariate arms. These diagnose concentration of reproductive weights within each generated cohort.

For the distinction between dispersion across populations and Monte Carlo uncertainty about the mean, compare the bands, intervals and exact-law references in \autoref{fig:biological-populations}.

![Replicated synthetic populations with explicit sampling units. Microbial and forager bands describe realized population dispersion; thin solid curves are deterministic recursions and dashed curves are simulated means. The flowering histogram shows inherited responses, while trait intervals and point error bars distinguish replicate dispersion from Monte Carlo uncertainty in the mean. Analytic predictions remain separate reference marks.](figures/biological_populations.pdf){#fig:biological-populations}

The individual-level flowering and breeding-value views connect phenotype selection and inherited covariance to the population summaries. The cue-cost surfaces then hold behavior fixed while changing reproductive consequences, exposing the separate roles of inference and the reproductive bridge.

The cohort distributions and the enumerated cue–cost responses in \autoref{fig:biological-mechanisms} show which features of the preceding population summaries depend on individual selection, inherited covariance, or the chosen reproductive bridge.

![Mechanistic readouts generated from retained synthetic arrays. Flowering distributions distinguish original parents, selected parents, and offspring. The breeding-value cloud retains simulated additive values and their selected mean. Cue-cost surfaces and carrier-specific reproductive curves hold behavior fixed under the cost intervention; the active-inference forager's behavior comes from the categorical A, B, C, and D tables of the authored GNN model {{models.file.biological_forager}}, scored by the native GNN posterior and action-score operators. Individual cohorts, exact episode surfaces, and replicate populations provide distinct evidence units.](figures/biological_mechanisms.pdf){#fig:biological-mechanisms}

The analytical and sampled comparisons retain different evidential roles. The Gaussian expressions describe the supplied population law; finite cohorts realize explicit parent weighting and clonal transmission under that law. Their discrepancy and sampling variability therefore do not identify an empirical genetic covariance. The biological extension would need inheritance data and environmental controls that discriminate a phenotypic association from a transmitted response.
