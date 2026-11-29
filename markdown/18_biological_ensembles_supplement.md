# Replicated populations and ecological contrasts

## Complete sampling configuration and population-level response summaries

\autoref{tbl:biological-ensemble-configuration} lists the sampling configuration, \autoref{tbl:biological-ensemble-results} the population-level response summaries and \autoref{tbl:biological-ensemble-parent-counts} the effective parent counts of the quantitative-trait arms.

{{bioensemble.configuration}}

: Sampling configuration of the replicated biological populations. {#tbl:biological-ensemble-configuration}

{{bioensemble.results}}

: Population-level response summaries of the replicated biological populations, with a row per retained quantity and named component: mean and Monte Carlo standard error of each trait, arm or precision carrier. {#tbl:biological-ensemble-results}

{{bioensemble.parent_counts}}

: Minimum and median effective number of parents in the replicated quantitative-trait populations. {#tbl:biological-ensemble-parent-counts}

The independent sampling unit is a replicate population. Quantitative-trait parent and offspring means are compared within replicate; full and diagonal genetic-covariance arms retain their stated shared draws. Their paired response contrast uses between-replicate variation in that contrast. Microbial control arms have independent reproductive draws. Generation measurements within the same population are dependent and are not counted as independent replicates.

The retained arrays contain every microbial and precision-carrier trajectory, the quantitative-trait response arms, paired differences, the first-replicate individual cohorts, deterministic reference trajectories, and all cue-cost fitness values. The clonal breeding-value transmission is a single-generation sampling experiment; repeated quantitative-genetic response with recombination or changing covariance is not simulated. Microbial and forager trajectories instead retain their fixed discrete inherited carriers across generations.

Empirical central intervals describe variation among populations at the configured coverage {{bioensemble.config.coverage}}. A Monte Carlo standard error describes numerical uncertainty in a replicate mean. The cue-cost grid is deterministic enumeration conditional on the categorical A, B, C, and D tables of the authored GNN model {{models.file.biological_forager}}, extracted through the pinned parser and scored by the native GNN posterior and action-score operators, and on the reproductive law. Along the cue-strength grid only the likelihood A is overridden, and each override is checked against the file so that B, C, and D remain those of the authored model. More simulated individuals improve numerical characterization of those declared mechanisms; they do not supply observations of a real microbial strain, plant population or foraging species.
