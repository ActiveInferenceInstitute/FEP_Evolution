## Moran dynamics, renormalization, and the limits of coarse prediction

### A preserved information contrast does not establish predictive closure

Preserving the selected-to-ancestor information contrast does not establish a closed dynamical law. Equation {{eqref.rg_closure}} instead supplies the generator intertwining required for exact coarse prediction under the declared clock and initial-law domain [@buchholz1994]. The projected equation separates a history convolution from unresolved initial-state forcing. Either term can vanish even when strong closure fails [@zwanzig1961] [@chorin2000]. The analysis thus distinguishes a sufficient readout for a single information comparison from a sufficient state for future prediction.

The retained classical regime is autonomous coarse prediction under the stated intertwining and clock. When that condition fails, some fine laws with the same coarse initial state have different coarse trajectories. In the Moran birth–death model, an interior state of a threshold bin cannot cross the threshold in a single event, whereas the state immediately adjacent to the threshold can. When these states occur in the same bin and the boundary crossing rate is positive, their initial coarse slopes differ. This is a structural failure of threshold closure, independent of how the reduced rates are estimated.

### Nested generators compose and recover the retained relaxation scales

The finite construction recovers a valid reduced Markov generator and the aggregated stationary law by design. For nested partitions, conditional lifting and time dilation also compose as in Equation {{eqref.rg_hierarchy}}. These are exact map identities even when the coarse dynamics fail to close. Under the additional intertwining conditions, the complete retained propagator is autonomous and the reduced generator predicts every fine initial law. Thus the construction separates existence of a renormalized generator from adequacy of that generator as a predictive state description.

The generator examples operationalize the closure condition in the multiscale concordance. Reduced couplings are constructed from generator slopes, and their state predictions are checked at configured nonzero times without fitting parameters at those times.

Successive partitions recover retained relaxation modes under the declared time rescaling. Comparing spectra in common physical time exposes what each reduction retains, while the propagation checks below determine whether it also retains an autonomous dynamical law.

\autoref{fig:rg-scale-flow} displays which relaxation modes can be compared across time dilations on the declared generator hierarchy.

![Constructed generator hierarchy and retained dynamical scales. Grayscale encodes signed rates in the generator matrices. The spectra use the configured time dilation. The state partitions are explicitly declared, so the figure demonstrates a finite aggregation operation rather than identification of biological particles from observations.](figures/rg_scale_flow.pdf){#fig:rg-scale-flow}

### The Moran threshold reduction loses predictive information

The exact hierarchy's maximum prediction error is {{rg.exact_max_prediction_tv}}; the heterogeneous example gives {{rg.nonlumpable_max_prediction_tv}} and the Moran threshold reduction gives {{rg.moran_max_prediction_tv}}. These total-variation discrepancies compare propagated laws under the stated clock and initial-law class. Each is the largest value on the evaluated grid of pure starts and times. Averaging the same pure-start errors over a preparation law gives values no larger than the worst case. Weighting by the stationary law of the fine generator, the heterogeneous maximum over the grid is {{rg.nonlumpable_max_stationary_weighted_tv}} and the Moran maximum is {{rg.moran_max_stationary_weighted_tv}}. Weighting by the stationary conditional lift of a uniform coarse law gives {{rg.nonlumpable_max_field_weighted_tv}} and {{rg.moran_max_field_weighted_tv}}, respectively. A rare pure start can therefore disprove exact closure without mattering often under a field preparation, and the worst case and the weighted averages answer different questions. The Moran maximum occurs at coarse time {{rg.moran_max_prediction_time}} from the start with focal count {{rg.moran_max_prediction_start}}. A certificate complements this grid maximum. Writing the generator defect as the difference between aggregating the fine generator and applying the coarse generator after aggregation, Duhamel's formula bounds the worst pure-start total-variation error at any time by the elapsed coarse time multiplied by the maximum absolute column sum of the defect, in the normalization of total-variation distance and capped at one:

{{eq.rg_defect_bound}}

Here the norm is the maximum absolute column sum and the maximum runs over pure fine starts. For the Moran reduction that norm is {{rg.moran_generator_defect_column_sum_norm}}, so the bound is {{rg.moran_shortest_time_bound}} at the shortest evaluated time, where the computed error is {{rg.moran_shortest_time_tv}}, and is uninformative at the longer times. The smallest slack between bound and computed error across the approximate reductions is {{rg.generator_defect_bound_minimum_slack}}. This elementary bound uses a different norm from the single-entry lumpability residual and can be loose. Sharper formal bounds for the transient error of aggregated Markov chains exist [@michel2025], and quantitative coarse-graining results relate effective and projected dynamics under assumptions on how fast the unresolved coordinates equilibrate [@hilder2024]. The time grid is a numerical evaluation; no times or subjects were withheld from an estimation step. The contrast recovers exact closure where its construction supports it and identifies where additional state or memory is needed. It gives the analytical closure requirement an executable positive case and counterexamples.

\autoref{fig:rg-closure-validation} relates the propagation error to failures of the semigroup law and distinguishes those tests from the memory diagnostic.

![Synthetic propagation and memory checks for dynamical reduction. Exact closure is compared with a heterogeneous counterexample and a Moran count reduction. Prediction errors, semigroup defects, and memory diagnostics expose transient dynamics discarded by aggregation.](figures/rg_closure_validation.pdf){#fig:rg-closure-validation}

### Intermediate failure can coexist with exact final prediction

The staged split in Equation {{eqref.rg_nested_semigroup_defect}} reconstructs the direct projected defect with maximum absolute matrix residual {{rg_memory.nested_semigroup_identity_error}} across the {{rg_memory.nested_examples}} examples. In the intermediate-failure control, hidden fine state changes transition rates between intermediate labels, yet the slow coordinate has a constant flip rate. The first projection therefore fails the strong-closure test even though the final prediction is exact. The hidden contributions vanish up to numerical roundoff in that case. This gives a positive final recovery that would be incorrectly excluded by requiring an exact Markov description at every intermediate level.

The signed contributions are detectable when the slow rate depends on the discarded coordinates. They also contribute for nested Moran count bins. The first and final rate defects in \autoref{tbl:rg-nested-defects} are maximum absolute intertwining entries in the final clock. The total-variation columns report separate maxima over the lag grid and the prepared final states. The maxima can occur at different lags. The small cube defects and larger Moran defects describe those chosen generators and partitions; their relative magnitudes do not establish a universal ordering.

{{rg_memory.nested.table}}

: Intertwining defects and lag-grid total-variation errors for the declared nested generator reductions. The rate defects use a common final clock. {#tbl:rg-nested-defects}

In \autoref{fig:rg-nested-semigroup}, the component norms and their combined discrepancy use the same lag variables for each generator.

![Lag-grid prediction defects from the {{rg_memory.discarded_scales}} discarded scales. The comparison uses the coupled cube and the nested Moran count process on their declared final clocks. The plotted component norms summarize signed matrix contributions to Equation {{eqref.rg_nested_semigroup_defect}}.](figures/rg-nested-semigroup.pdf){#fig:rg-nested-semigroup}

{{document.synthesis_break}}

### Initial forcing survives without memory

An analytic counterexample makes the initial-law distinction explicit. Partition the fine states into equal pairs and use the conditional lift of the uniform stationary law. The perturbed complete-graph generator below preserves that stationary law and leaves the lifted subspace invariant. Nevertheless, a pure fine initial law lies outside the lift and produces a nonzero retained forcing:

{{eq.rg_initial_slip_counterexample}}

Here the lifted propagator is exactly Markov and its history kernel vanishes, yet the prediction error for the displayed pure fine initial law is strictly positive at every positive time. The obstruction is the initial unresolved component, not a failure of probability normalization or a nonzero memory convolution. This supplies a direct counterexample to using the lifted semigroup test alone as a certificate of strong closure. By comparison, a lifted nonstationary law has no such forcing; departure from stationarity is not the relevant criterion.

### Hidden relative entropy can supply a visible departure from stationarity

Use the same initial-slip generator as in Equation {{eqref.rg_initial_slip_counterexample}}, with a strictly positive fine preparation whose aggregate equals the stationary coarse law. The within-block perturbation has zero aggregate. On the zero-sum subspace the complete-graph term decays exponentially, and the within-block perturbation, an outer product of orthogonal directions, is nilpotent with square zero. Exponentiating the commuting terms gives an exact observed departure at every positive finite lag:

{{eq.rg_stationary_visible_slip}}

At coarse time {{rg_memory.entropy.peak_time}}, the largest sampled visible gain is {{rg_memory.entropy.visible_gain}} nats from initial visible divergence {{rg_memory.entropy.initial_coarse_kl}}. The conditional term falls by {{rg_memory.entropy.hidden_loss}} nats and fine relative entropy contracts by {{rg_memory.entropy.fine_contraction}} nats. Their difference accounts for the visible gain. Direct fine propagation matches the analytic coarse-law reference to {{rg_memory.entropy_slip_analytic_error}} in maximum absolute probability difference, with chain-rule residual {{rg_memory.entropy_chain_rule_error}} nats.

For a nonstationary conditional lift on the same generator, the finite-path check keeps hidden divergence within roundoff and the observed divergence contracts. For the strongly lumpable generator, the observed divergence also contracts when a hidden perturbation is present. The positive-gain case uses a different initial preparation of the slip generator and exposes information discarded by the readout even though the lifted propagator is Markov. These are exact finite-law relationships evaluated over a declared synthetic grid.

The scales in \autoref{fig:rg-information-budget} let the small retained gain be checked against the hidden loss and the closed-form coarse prediction.

![Information partition over time for the stationary-aggregate preparation in Equation {{eqref.rg_stationary_visible_slip}}. Panel A shows the losses in total and within-block divergence on the same scale. Panel B expands the retained divergence in micro-nats, with directly propagated samples and the closed-form coarse law. The dotted line marks the largest sampled gain.](figures/rg-information-budget.pdf){#fig:rg-information-budget}

### Time-domain and resolvent reconstructions agree

When the intertwining fails, Equations {{eqref.rg_projected_blocks}}–{{eqref.rg_resolvent_transfer}} supply an exact extension: retain the history-dependent response and the unresolved initial contribution. This extension generalizes the Markov model while preserving it as the zero-coupling special case. It is a finite linear projection result; it does not infer the source paper's sparse grouping, identify a biological particle, or establish its genotype–phenotypic-path likelihood assumption [@friston2023].

The full projection study compares an exactly closed hierarchy, unequal hidden transition rates, the invariant-lift initial-slip construction and the Moran threshold reduction. The maximum absolute full-velocity decomposition residual is {{rg_memory.quadrature_identity_error}}. The projected-versus-Schur resolvent discrepancy is {{rg_memory.resolvent_error}}, while the arbitrary-initial-law transfer discrepancy is {{rg_memory.initial_resolvent_error}}. These residuals test distinct analytic identities and are not interchangeable with total-variation prediction error. Successive generator construction and its common-clock identity give residuals {{rg_memory.hierarchy_composition_error}} and {{rg_memory.hierarchy_common_clock_error}}, respectively.

The independently stepped Volterra equation retains forcing and memory; it does not clip or renormalize its output to manufacture agreement. \autoref{tbl:rg-memory-recovery} reports worst pure-initial-law trajectory discrepancies for the refined solver and the same solver with forcing omitted. Its kernel-at-zero and forcing columns are maximum absolute operator entries in the declared clock, rather than probability distances. The invariant-lift example can therefore have zero memory while still exhibiting a positive error when forcing is discarded. Agreement of its computed coarse law with the closed-form family in Equation {{eqref.rg_initial_slip_counterexample}} has maximum absolute error {{rg_memory.initial_slip_analytic_law_error}}.

{{rg_memory.table}}

: Initial forcing, memory and state-law recovery for the declared generator–partition pairs. The Schur residual checks a separate Laplace-domain identity. {#tbl:rg-memory-recovery}

\autoref{fig:rg-memory-initial-forcing} connects the time-domain controls with the separate transfer calculation and distinguishes a forcing omission from solver error.

![Complete finite-generator memory and initial-state controls. The unequal-rate example decomposes the resolved velocity into instantaneous, forcing and history terms. The invariant-lift example compares its analytic initial-slip discrepancy with the Markov approximation and the forcing-retaining reconstruction. Independent Volterra refinement and deliberate forcing omission distinguish discretization error from an omitted dynamical term. Direct and Schur resolvents test the projected and arbitrary-initial-law transfer identities over positive Laplace parameters. All panels concern declared synthetic generators and partitions.](figures/rg-memory-initial-forcing.pdf){#fig:rg-memory-initial-forcing}

{{document.synthesis_break}}

### Accurate evidence can conceal a wrong retained-state inference

The controls in \autoref{tbl:rg-filtering-errors} decompose the same joint relative entropy in complementary ways according to Equation {{eqref.rg_filtering_error_split}}. The first positive lag compares the {{rg_memory.filtering.crossed}} generator and emission combinations. The last row uses the initial time, where opposing hidden deviations cancel in the outcome marginal. All errors are in nats. Roundoff-scale cells display as zero.

{{rg_memory.filtering.table}}

: Joint, forecast, emission, evidence, and posterior divergence by initial preparation and emission control. All divergences are in nats. {#tbl:rg-filtering-errors}

The strongly lumpable model with block-constant emissions recovers the joint law to roundoff. When the emission respects the blocks but the initial unresolved component drives the future coarse forecast, the conditional emission term vanishes. Strongly lumpable dynamics recover the forecast even with a hidden-sensitive observation, but averaging that observation using stationary within-bin composition changes the joint law. The directions of these isolated failures are distinguishable through known initial preparations and an independently observed state readout.

In the cancellation control, the evidence terms agree exactly. The models assign each binary observation probability {{rg_memory.filtering.masked_evidence}}. The true posterior gives the first bin probability {{rg_memory.filtering.masked_true_first}} under the first outcome and {{rg_memory.filtering.masked_true_second}} under the second. The reference-lift model assigns {{rg_memory.filtering.masked_reference}} in each case. The mean retained-posterior loss is {{rg_memory.filtering.masked_posterior}} nats. The data-score agreement and posterior disagreement are compatible because the observation marginal integrates across the retained bins.

\autoref{fig:rg-filtering-budget} juxtaposes the decomposition against the matching-evidence control so that predictive agreement and posterior disagreement can be read separately.

![Paired components of filtering error and a control with matching evidence. Panel A shows the joint, forecast, and conditional-emission terms for the slip generator with a hidden-sensitive emission. Panel B compares the exact reference posterior (solid bars) with the fixed-lift model posterior (hatched bars) when the models assign the same observation probabilities. The panels are finite synthetic calculations.](figures/rg-filtering-budget.pdf){#fig:rg-filtering-budget}

{{document.synthesis_break}}

### Hidden survival rates break a closed movement reduction

At the first census the survivor distribution over bins agrees for the fine preparations and the comparison. Their survival probabilities are already different. By the second census the evidence and the distribution among survivors depend on the unresolved initial type. The closed control retains these quantities. The entries below come from the living-state propagation and an independent calculation by direct iteration checks the full laws including the cemetery outcome.

\autoref{tbl:rg-survival-reduction} fixes a common initial bin for every preparation, so the event and composition discrepancies can be compared across preparations.

{{rg_memory.survival.table}}

: Survival and bin-B composition among survivors at census {{witness.survival.lag}} for a common initial bin. The table compares the fine dynamics with the fixed-lift coarse reduction. {#tbl:rg-survival-reduction}

For the preparation with higher first-step survival, the Bernoulli evidence divergence at census {{witness.survival.lag}} is {{rg_memory.survival.high_evidence}} nats and the survival-weighted conditional contribution is {{rg_memory.survival.high_conditional}} nats. The same effective movement matrix could be judged correct on a single-step record restricted to survivors. Recovering the cohort law requires the observed denominator and the living composition over time. In a Wright–Fisher census, the outcome can instead be eventual focal fixation. These calculations share a conditioning structure and use different event likelihoods.

The matched-survivor-readout row supplies the complementary witness. Exact and fixed-lift survivor compositions agree while their inclusion probabilities differ. At the second census its event-evidence KL is {{rg_memory.survival.matched_evidence}} nats and its survival-weighted conditional KL is {{rg_memory.survival.matched_conditional}} nats. Independent rational paths and census-wide comparisons check these quantities. A normalized survivor readout therefore cannot certify event preservation.

### A closed {{witness.survival.lag}}-census readout can fail under repeated reduction

The cycle control in Equation {{eqref.rg_survival_lag_split}} separates preparation from repeated reduction. At the second census, all {{witness.survival.constructions}} constructions give survival evidence {{rg_memory.survival.cycle.evidence}}. The fine and once-per-lag predictions assign conditional bin-B probabilities {{rg_memory.survival.cycle.fine_bin_b}} and {{rg_memory.survival.cycle.lagged_bin_b}}, while the iterated single-step reduction gives {{rg_memory.survival.cycle.iterated_bin_b}}. Its conditional total-variation discrepancy is {{rg_memory.survival.cycle.conditional_tv}}. Equal survival evidence leaves this state-prediction error unresolved.

The fixed-lag all-starts operator defect is {{rg_memory.survival.cycle.lagged_defect}}, while the repeated-reduction defect is {{rg_memory.survival.cycle.iterated_defect}} in maximum absolute entry. The iterated prediction has event-evidence KL {{rg_memory.survival.cycle.evidence_kl}} nats and joint KL {{rg_memory.survival.cycle.joint_kl}} nats. Its conditional KL is {{rg_memory.survival.cycle.conditional_kl}} nats before survival weighting. These are distinct diagnostics of the same finite witness. Closure at the tested lag establishes a useful lag-specific description but does not establish an autonomous single-step reduced process. On a clock advancing {{witness.survival.lag}} censuses at a time, the lagged kernel can itself be iterated exactly for the living-bin and cemetery readouts of every fine starting law. Within-interval exit times remain unresolved at that coarser observation clock.

\autoref{fig:rg-survival-conditioning} compares event evidence, composition among survivors, and the lagged versus iterated predictions on the same census sequence.

![Survival prediction under state reduction. A shows survival evidence and B shows composition among survivors for preparations with matched initial coarse state. The fine starts share initial survival probability but differ in first-step survival. C compares fine, once-per-lag and iterated single-step predictions for the cycle control. D shows maximum absolute entries of the fixed-lag preparation and repeated-reduction defects. The dotted guide marks census {{witness.survival.lag}}, where the fixed-lag readout closes and repeated reduction loses phase information.](figures/rg-survival-conditioning.pdf){#fig:rg-survival-conditioning}

{{document.synthesis_break}}

### Equal survey evidence can conceal different competing-fate forecasts

At a census with a scheduled read, the underlying first loss or fixation and the report about that event are separate. In the finite design all {{witness.phase.arms}} survey models have the same probability of a detected exit and the same probability of a missed record. The detection probabilities for the individual causes differ in the third arm. In that arm a missed record makes loss more probable and fixation less probable than under uniform detection. The total posterior mass already assigned to an exit is unchanged. Forecasting the cause at the second census preserves this discrepancy because the earlier biological causes are absorbing.

Each recorded mixed grade certifies that the cohort was mixed at the first census. In the baseline the grades have equal likelihood at every fine state and give the same future predictions. Under phase-sensitive grading they distinguish the mixed phases, which have different offspring probabilities. The grades then give different second-census fate probabilities. Merging them still preserves the probability of a confirmed mixed record and its conditional mixture forecast. The merged forecast cannot recover either grade-specific prediction from that common record alone. This is the failure of the prediction criterion in Equation {{eqref.encounter_predictive_readout}} for the declared target, even though the coarse record's likelihood is computed exactly.

Pooling confirmed mixing with missed detection loses information even about the current census. Here the grades certify mixing, whereas a negative tally of detected exits includes biologically lost and fixed cohorts. A census without a scheduled reading has a constant observation weight. A missed record with uniform detection happens to give the same update in the baseline. With cause-dependent detection their updates differ. The synthetic evidence and posterior checks concern this known observation model and the declared reproductive transitions.

In \autoref{tbl:observation-readouts}, the exact detected-exit and missed-record probabilities are {{observation.detected_exit}} and {{observation.missing_probability}} in each arm. The maximum next-census total-variation discrepancy between a fine grade and its merged-record forecast is {{observation.grade_control_tv}} in the baseline and {{observation.grade_phase_tv}} with phase-sensitive grading. The current mixing probability falls from {{observation.mixed_confirmed}} given a confirmed mixed record to {{observation.mixed_no_detected_exit}} given no detected exit. The next-census loss probability given a missed record rises from {{observation.loss_missing_control}} under uniform detection to {{observation.loss_missing_differential}} under cause-dependent detection.

{{observation.table}}

: Survey evidence and next-census fate prediction under proportional grades, phase-sensitive grades, and cause-dependent detection. {#tbl:observation-readouts}

The audit executed {{observation.native_posterior_calls}} native posterior computations across the {{witness.phase.arms}} survey designs and all supported readouts. The maximum absolute discrepancy across the archive checks is {{observation.maximum_native_error}}. The support rule excludes normalization at the zero-probability record. The benchmark checks posterior inference from the supplied likelihood and prediction to a later census in a synthetic model. The underlying reproductive process is shared across the observation arms, so these contrasts arise from the likelihood and the record that is retained.

\autoref{fig:observation-sufficiency} locates the ambiguity at the missed record and follows its effect on the next-census target under the grading designs.

![Which census records preserve a future biological prediction. A compares grade-specific and pooled loss forecasts at the second census. B shows equal exit-detection probabilities and different probabilities of true loss given a missed report at the first census. C uses the differential detector to forecast the complete state at the second census after a skipped visit, a missed report or confirmed mixing at the first census. The benchmark uses synthetic finite-state laws.](figures/observation-sufficiency.pdf){#fig:observation-sufficiency}

{{document.synthesis_break}}

### The full paired-record law can agree while cause forecasts diverge

In the paired survey, {{paired.observers}} observers read the same cohort at a single census. Each read can miss an exit, and neither reports an exit that did not occur. Under the first model the {{paired.observers}} reads miss independently given the cause of exit. Under the second model the misses are dependent and the true cause masses differ, with loss at {{paired.true_loss_dependent}} and fixation at {{paired.true_fixation_dependent}}. The models assign the same probability to every combination of reports, including {{paired.double_miss}} for a miss by every observer.

The models disagree about what happens next. After a miss by every observer, the probability of loss at the next census is {{paired.loss_forecast_independent}} under the first model and {{paired.loss_forecast_dependent}} under the second. Any forecast built only from the reports therefore misses one of these {{paired.models}} models by at least {{paired.two_model_minimax_error}}. If the dependence between reads is unrestricted, the forecast can lie anywhere from {{paired.loss_forecast_lower}} to {{paired.loss_forecast_upper}}. The remainder of this subsection gives the calibration, the bounds and their decision consequence.

Under conditional independence, positive overlap recovers true loss mass {{paired.loss_recovered}} and true fixation mass {{paired.fixation_recovered}} by Equation {{eqref.paired_cause_calibration}}. In the dependent arm the true cause masses are {{paired.true_loss_dependent}} and {{paired.true_fixation_dependent}}. Applying the same overlap formula to this arm gives the same recovered values as before because its marginals and their overlap are identical. Conditional association is positive for loss and negative for fixation. At their respective sensitivities, the former increases overlap above the independent value and the latter decreases it. The overlap formula consequently understates this rival's true loss mass and overstates its fixation mass. The entire distribution of ordered report pairs also agrees, including the probability that every observer misses, {{paired.double_miss}}. The minimized variational free energies therefore coincide for each supported record. Independent repeats at this same preparation multiply the same likelihood factors in each arm. Such repeats can measure the observable law more precisely while leaving the latent allocation unresolved.

As reported in \autoref{tbl:paired-survey-calibration}, the next-census probability of loss given a miss by every observer is {{paired.loss_forecast_independent}} under independence and {{paired.loss_forecast_dependent}} in the dependent control. Pooling the cause labels retains each observer's exit indication and their joint detection. The pooled record loses the cause-specific positive cells needed for separate calibration. In this witness the pooled exit indicators are conditionally independent given a true exit in each arm. The pooled overlap formula therefore recovers the combined exit mass even in the dependent arm. This agreement at the retained resolution leaves the underlying cause-specific dependence unresolved. Even before pooling, an independently known total exit mass only narrows true loss prevalence to the sharp interval from {{paired.loss_prevalence_lower}} to {{paired.loss_prevalence_upper}} when dependence is allowed. The next-loss forecast then ranges from {{paired.loss_forecast_lower}} to {{paired.loss_forecast_upper}} under the declared transition and known mixed-phase masses. These ranges are consequences of Equation {{eqref.paired_exit_bounds}} and its feasible endpoint channels. The ambiguity has a decision consequence. A forecast based only on the shared report law must miss one of these {{paired.models}} models by at least {{paired.two_model_minimax_error}}, the distance from either forecast to their midpoint. Across the whole sharp interval the minimax absolute error is {{paired.interval_minimax_error}}, the distance from its midpoint to either endpoint. The interval result is conditional on the fixed biology and known combined exit mass, while the model-comparison result needs only the declared models. Because the models assign the same law to every record, any strictly proper scoring rule gives them equal expected scores on the records; only an independently observed later fate can separate their conditional forecasts [@gneiting2007]. Once an identification interval is estimated from finite cohorts, sampling variation raises a second problem, in which coverage of the target value and coverage of the whole identified set are different requirements [@imbens2004]. The plug-in prevalence estimator also divides by the observed overlap. Here the per-cohort probability of a fixation report that is positive from every observer is {{paired.fixation_overlap}}, so a study of several independent cohorts observes none with probability equal to {{paired.fixation_no_overlap}} raised to the number of cohorts. Expected overlaps by cause should therefore be reported before choosing a cohort size. A coarsened report also has a quantifiable cost for predicting a future target. Writing the future target, the full observation, and its coarsening with the letters below, the expected extra log loss of the best forecast from the coarsened report is a conditional mutual information:

{{eq.coarsened_report_loss}}

It is zero exactly when the future-target law agrees within each occupied report class. Estimating it requires adjudicated targets or a justified generative law, which the report-only witness deliberately withholds.

{{paired.table}}

: True cause masses, overlapping positive reports, and next-census loss after a miss by every observer under independent and dependent detection. {#tbl:paired-survey-calibration}

The passive Generalized Notation Notation model ran {{paired.native_posterior_calls}} native updates across supported fine and pooled records. Exact path enumeration supplied an independent comparison, with maximum disagreement {{paired.maximum_native_error}} in the archived checks. Each native update conditions on the report pair as a single emission from a fixed census state. The forecast advances the biological kernel once, after conditioning.

\autoref{fig:paired-survey-calibration} ties each forecast to its paired-record model and shows what the separately constrained exit mass contributes to the identification interval.

![A single paired survey law supports different latent prevalences and forecasts. A shows the full ordered report-pair probabilities shared by the detector designs, rounded to the nearest {{paired.cell_resolution}}. B shows true loss prevalence at the observed census. C shows next-census loss probability after a miss by every observer. Shading gives sharp identification intervals for cause-specific reports with known total exit mass and unrestricted dependence between reads. The forecast interval also fixes the mixed-phase masses and biological transition.](figures/paired-survey-calibration.pdf){#fig:paired-survey-calibration}

### The counterexamples locate where extra state or memory is required

The counterexamples show where an added state coordinate, a memory description, or a declared approximation is required. They do not establish a generic hierarchy of biological scales. A biological reduction would need the measured state, event clock, initial-law domain and perturbations against which predictive sufficiency is assessed.

{{document.synthesis_break}}
