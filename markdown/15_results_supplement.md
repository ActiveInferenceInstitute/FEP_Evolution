# Numerical results and validation designs

## Numerical outcomes and uncertainty

### Baseline trajectories and algebraic controls

\autoref{tbl:baseline-growth} gives the exact log growth rates and endpoint frequencies of the baseline study, and \autoref{tbl:baseline-numerical-controls} gives the algebraic and information checks that qualify those summaries.

{{tables.growth}}

: Exact log growth rate under expected-free-energy and preference-only action selection for each inherited sensory type, their difference, and the endpoint frequencies after selection and after mutation. {#tbl:baseline-growth}

{{tables.controls}}

: Algebraic residuals and information diagnostics for the baseline selection, variational, and coarsening calculations. {#tbl:baseline-numerical-controls}

### Reproductive summaries and an ordering reversal

The log-offspring summaries appear in \autoref{tbl:reproductive-log-summary}, and the geometric and arithmetic weight comparisons appear in \autoref{tbl:reproductive-weights}.

{{tables.bridge_log_summary}}

: Mean log offspring against log mean offspring, with their Jensen gap and the variance of log offspring, for each inherited sensory type. {#tbl:reproductive-log-summary}

{{tables.bridge_weights}}

: Geometric and arithmetic weights, offspring variance, and the endpoint frequencies each weighting produces, for each inherited sensory type. {#tbl:reproductive-weights}

\autoref{tbl:bridge-ordering-reversal} gives the independent multiplier example.

{{tables.bridge_counterexample}}

: Episode multipliers, event probabilities, and geometric and arithmetic weights for a constant and a variable type whose ordering reverses between the weightings. {#tbl:bridge-ordering-reversal}

### Monte Carlo precision, population dispersion, and paired effects

\autoref{tbl:endpoint-intervals} reports the endpoint intervals, \autoref{tbl:paired-controller-contrasts} the paired controller effects, and \autoref{tbl:endpoint-absence-intervals} the exact binomial intervals for endpoint absence.

{{tables.endpoint_intervals}}

: Mean endpoint frequency with Monte Carlo standard error, bootstrap interval, and population interval for each inherited sensory type. {#tbl:endpoint-intervals}

{{tables.paired_contrasts}}

: Paired controller contrasts for each inherited sensory type, with the Monte Carlo standard error and bootstrap interval of the mean effect. {#tbl:paired-controller-contrasts}

{{tables.endpoint_absence}}

: Counts of replicates in which each inherited sensory type is absent at the endpoint, with exact binomial intervals. {#tbl:endpoint-absence-intervals}

### Exact population calibration and endpoint absence

\autoref{tbl:finite-population-endpoint-means} compares the sampled endpoint means with the enumerated finite-population law, and \autoref{tbl:finite-population-endpoint-absence} does the same for endpoint absence.

{{tables.exact_population_means}}

: Exact and sampled endpoint means by inherited sensory type in the declared finite-population benchmark, with the exact Monte Carlo standard error and the standardized difference. {#tbl:finite-population-endpoint-means}

{{tables.exact_absence}}

: Exact probabilities of endpoint absence and sampled absence frequencies by inherited sensory type in the declared finite-population benchmark. {#tbl:finite-population-endpoint-absence}

### Planning and inherited-trait benchmark summaries

\autoref{tbl:planning-values} lists the bounded planning values and the inherited-trait benchmark summaries.

{{tables.planning}}

: Action probabilities and recursive action values by future cue and planning horizon. Contingent is the observation-contingent protocol and Unobserved is the matched continuation that does not read future observations. {#tbl:planning-values}

The synthetic recovery of the analytic quantities in each biological context is reported in \autoref{tbl:biological-recovery-microbial}, \autoref{tbl:biological-recovery-phenology}, \autoref{tbl:biological-recovery-life-history}, and \autoref{tbl:biological-recovery-active-inference}.

{{bio.table.microbial}}

: Synthetic recovery results for the microbial setting; each row is a computed quantity. {#tbl:biological-recovery-microbial}

{{bio.table.phenology}}

: Synthetic recovery results for the plant-phenology setting; each row is a computed quantity. {#tbl:biological-recovery-phenology}

{{bio.table.life_history}}

: Synthetic recovery results for the life-history setting; a row per named trait and a column per computed trait vector. {#tbl:biological-recovery-life-history}

{{bio.table.active_inference}}

: Synthetic recovery results for the active-inference forager, whose generative model is the authored Generalized Notation Notation file {{models.file.biological_forager}}, loaded through the pinned extractor and scored by native posterior and action-score operators; each row is a computed quantity. {#tbl:biological-recovery-active-inference}

## Detailed computational proofs of concept

These diagnostics support the analytical concordance and its executable constructions. All outcomes are conditional on their declared synthetic generating mechanisms. They document reproductive-functional sensitivity, finite-ensemble uncertainty, and conditional learning; they do not supply empirical biological fits.

### Reproductive functional dependence under fixed-world interventions

The following summaries come from the same physical episode laws. Variance of the multiplier and variance of its logarithm are reported separately. Alternative deterministic endpoints apply selection and the same transmission kernel for the configured evolutionary duration, using the indicated fixed reproductive summary.

An independently specified positive-multiplier example demonstrates a reversal of type ordering between geometric and arithmetic weighting.

This example concerns the reproductive functional itself. It is not evidence that the EFE controller acquires either example's multiplier distribution, nor that arithmetic weighting is a universal replacement for geometric growth.

\autoref{fig:bridge-sensitivity} places the fixed-world belief intervention and the separate payoff intervention on distinct panels, with the same scale for the reproductive surfaces.

![Reproductive bridges and separate sensory and payoff interventions. Baseline bars compare mean log offspring with log mean offspring. The belief interpolation changes assumed likelihoods in a fixed world. The payoff surfaces compare the matched EFE and preference-only controllers using geometric or arithmetic weights, with a common grayscale scale for the signed contrast. A contour marks a zero contrast only where that surface crosses zero. These contrasts are enumerated conditional outcomes, without Monte Carlo intervals.](figures/bridge_sensitivity.pdf){#fig:bridge-sensitivity}

### Endpoint variability, Monte Carlo precision, and paired controller effects

The endpoint summaries distinguish Monte Carlo standard error, a bootstrap interval for the mean terminal frequency, and an empirical interval across population outcomes. The paired controller contrast uses a common-random-number construction and resamples replicate differences. Its uncertainty concerns variation among simulated population endpoints; it is not uncertainty in the enumerated growth difference above.

The nominal interval coverage is {{study.confidence}} and the bootstrap uses {{study.bootstrap_draws}} draws. A narrow mean interval can coexist with substantial between-population variation. Conversely, a finite simulation ensemble can estimate tail behavior poorly even when its mean is stable. The binomial intervals refer to endpoint absence at a fixed setting. Under mutation, absence at that time does not establish permanent extinction.

\autoref{fig:uncertainty} distinguishes intervals for estimated means from the spread of realized populations and from the paired controller contrast.

![Simulation uncertainty under the configured world and reproduction map. Endpoint frequency summaries distinguish uncertainty in the mean from dispersion across populations. Controller effects compare paired expected-free-energy and preference-only trajectories using shared random uniforms.](figures/uncertainty.pdf){#fig:uncertainty}

### Sensitivity to mutation, sensory reliability, and population size

The mutation analysis varies the transmission mechanism while holding the remaining configured inputs fixed. The population-size analysis changes finite sampling and summarizes independent ensembles, without treating rows at different sizes as paired. Reliability interpolation changes the world observation law and the corresponding family of inherited likelihoods. It therefore assesses a combined sensory-environment scenario rather than isolating agent mismatch in an otherwise unchanged world.

\autoref{fig:robustness} links each sensitivity curve to the changed input, separating inherited transmission, finite sampling, and the matched sensory-environment scenario.

![Sensitivity across configured mutation rates, sensory reliability settings, and population sizes. Mutation settings are {{study.mutation_grid}} and population sizes are {{study.population_grid}}. Reliability is evaluated over {{study.reliability_points}} settings. Differences between population-size ensembles are unpaired. The panels describe the declared parameter ranges and do not establish robustness to arbitrary ecologies.](figures/robustness.pdf){#fig:robustness}

These sweeps expose dependence on explicit mechanisms. They do not estimate a probability distribution over biological environments, and they do not justify extrapolating beyond the configured ranges. The aggregation controls likewise identify losses of information and failures of unrestricted coarse closure, rather than establishing a general multiscale reduction.

### Horizon-dependent decisions and supervised sequence evidence

The bounded planning study evaluates horizons {{study.planning_horizons}} from the posterior after observation {{study.planning_observation}}, with discount {{study.planning_discount}}. The action values include future observation branches and a policy-weighted continuation. The planning summary above reports the complete values.

These values are scores for the stated recursive decision rule. Longer lookahead is not, by itself, evidence of better reproductive performance; the evolutionary trajectories retain their specified controller.

The supervised learning sequence contains {{study.learning_observations}} labeled observations. Final world-weighted likelihood divergence is {{learning.final_kl}}, and final cumulative mean pre-update predictive log loss is {{learning.final_loss}}. Integrated ordered-sequence log evidence is {{learning.evidence}}; the sum of sequential predictive log probabilities is {{learning.prequential_evidence}}. Their agreement checks the conjugate evidence calculation conditional on the observed state labels. It does not validate exact latent-state inference or learned inheritance in the evolutionary experiment.

The bounded policy scores and sequential likelihood diagnostics in \autoref{fig:learning-planning} identify what the planning and learning calculations measure on their respective horizons.

![Bounded contingent planning and supervised likelihood learning. Planning compares the configured horizons using cumulative expected-free-energy scores and policy-weighted continuation. Learning tracks divergence from the known synthetic observation law and cumulative pre-update predictive loss over {{study.learning_observations}} labeled observations. The curves are a single configured learning realization, not confidence bands or an empirical learning-rate estimate.](figures/learning_planning.pdf){#fig:learning-planning}

## Prospective biological validation

\autoref{tbl:prospective-validation} states the interventions, held-out predictions, and disconfirming outcomes for each mechanism.

| Proposed mechanism | Prospective intervention | Held-out prediction | Evidence against |
|---|---|---|---|
| Sensory-model accuracy | Change available cues while measuring the physical cue law | Cue-conditioned actions and descendants in new environments | Accurate fitted beliefs fail to predict held-out actions or reproduction |
| Epistemic action term | Match preference costs while changing information availability | Action changes attributable to predicted information | A preference-only model predicts the same manipulation better |
| Reproductive bridge | Measure episode offspring and lineage growth separately | A prespecified summary predicts the relevant descendant endpoint | Geometric and arithmetic rankings disagree with the observed endpoint |
| Inheritance and transmission | Link ancestor and descendant carrier measurements | The measured transmission model predicts changes beyond selection | Offspring carriers violate the measured kernel or require unmodeled learning |
| Population sampling | Replicate populations under controlled demography | Dispersion and endpoint events follow the stated sampling model | Overdispersion, dependence, or density effects contradict the kernel |

: Prospective validation design pairing each proposed mechanism with an intervention, a held-out prediction, and the evidence that would count against it. {#tbl:prospective-validation}
