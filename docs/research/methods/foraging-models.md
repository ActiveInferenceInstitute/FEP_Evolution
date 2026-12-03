# Foraging models

`synthesis.foraging_models` compares the rules listed below for leaving a patch by how well each predicts the next leave-or-stay decision on held-out sessions. The records are the freely moving mouse sessions described in [foraging-records.md](foraging-records.md). The comparison is **behavioral**. It tests a decision rule against measured choices. It carries no information about inheritance, reproduction or fitness, and a result says nothing about them.

## Decisions

A stay is cut into bins of `bin_width_s` seconds on the reward clock, which starts when the entry delay ends. Bin `k` covers `[k w, (k + 1) w)`. The stay ends in bin `n - 1`, with `n` the ceiling of the stay on the reward clock divided by `w`. Every bin is a decision. The outcome is stay for bins `0 .. n - 2` and leave for bin `n - 1`.

**Information.** The features of bin `k` use only the rewards delivered strictly before `k w`. A reward in bin `k` itself is not available to the rule for bin `k`. The last bin is cut short by the exit, so a feature that counted its own bin would observe less time in leave bins than in stay bins and would favor the rules that read it. The cue rule therefore reads the bins before the decision, as many as the cue-lag constant below states, not the current bin. The hidden drip events, the true decay constant and the environment parameters never enter a feature. Port and travel time are permitted information that no rule uses.

| Feature | Meaning at bin `k` |
|---------|--------------------|
| `t` | Elapsed time `k w`, in units of `time_scale_s` |
| `n` | Number of rewards delivered before `k w` |
| `s` | Time since the last reward, counted in bins from the bin of that reward. With no reward yet, time since the patch start. In units of `time_scale_s` |
| `c1`, `c2` | Indicators of a reward in bin `k - 1` and in bin `k - 2`; the number of cue-lag bins is in the table of constants below |

Features take integer values on the bin grid, so a fit needs only the counts of stay and leave decisions for each distinct feature tuple.

## Rules

Each rule is a logistic hazard `p = 1 / (1 + exp(-z))` with a short parameter vector.

| Rule | Label | Logit `z` | Parameter vector |
|------|-------|-----------|------------------|
| N | constant hazard | `a` | `a` |
| T | elapsed time | `a + b t` | `a`, `b` |
| H | time since last reward | `a + b t + g s` | `a`, `b`, `g` |
| C | recent reward cue | `a + d1 c1 + d2 c2` | `a`, `d1`, `d2` |
| B | belief-state reward rate | `a - beta r(k)` | `a`, `beta`, `log tau` |

### Belief-state rule

The belief-state rule scores a leave decision by a belief over the initial reward rate of the patch. The belief is the authored categorical model `models/foraging_belief.md`: a grid of rate levels carried by the emission table `A`, a prior over the levels in `D` that discretizes a gamma prior (the midpoint rule on the log-rate grid) with shape and rate `belief_file_shape` and `belief_file_rate_s`, an identity transition `B`, a flat preference and an inert action. The pinned extractor reads the file under strict validation; [the GNN integration note](../../reproduction/gnn-current-integration.md#foraging-belief) states what the loader refuses and how the native audit checks it. The levels are recovered from the extracted `A`, never from the configuration, which only declares the design the file must equal. The file is generated from `config/foraging.json` by `write_belief_model`, and a test requires the committed file to equal the generated `UTF-8` bytes.

The generator evaluates the geometric grid, Poisson count probabilities and
discretized gamma prior in a private mpmath context at the precision set by
`SERIALIZATION_DIGITS` in the [renderer](../../../src/synthesis/foraging_belief.py).
It rounds each table entry to `binary64` before writing Python's
round-trip decimal representation and uses LF line endings. This avoids
last-bit differences between platform math libraries and SIMD implementations.
The scientific checks still compare the generated tables with the SciPy
calculations and validate them through the pinned GNN extractor. The current
model was regenerated with this method. The original model and its digest
remain available in the [release archive](https://github.com/ActiveInferenceInstitute/FEP_Evolution/releases/tag/v0.1.0).

The internal model treats each delivered reward as an event of a Poisson process with intensity `lambda0 exp(-t / tau)`. The initial rate `lambda0` is static within a patch, so the transition is the identity and the decay is not a transition. The decay constant `tau` is a fitted parameter of the rule and is not the task's value. It rescales the exposure of each bin, so no fixed table can carry it, and the fit evaluates the belief in closed form on the extracted tables.

For `n` rewards at times `t_1 .. t_n` in `[0, T]` the likelihood is

`lambda0^n exp(-lambda0 L(T)) prod_i exp(-t_i / tau)`, with `L(T) = tau (1 - exp(-T / tau))`.

The product over reward times does not involve `lambda0`. Conditioning the discretized prior bin by bin telescopes to the posterior weight `q_j` proportional to `D_j lambda_j^n exp(-lambda_j L(T))` over the rate levels `lambda_j`, so only the count and the exposure enter. The estimate of the current rate at `T` is the posterior mean of `lambda0 exp(-T / tau)`, that is `exp(-T / tau)` times the `q`-weighted mean of the levels.

The hazard is logistic in a threshold minus this estimate, `z = a - beta r`, with `beta` the precision. The threshold is `a / beta` when `beta` is positive and is not identified as `beta` approaches zero, where the rule becomes the constant rule. The analytic gradient of `r` with respect to `log tau` is used in the fit: the posterior mean falls with exposure at a rate equal to the posterior variance. The `prior_shape` and `prior_rate_s` of the configuration override the prior `D` only, which is how the prior grid below varies it.

The study makes no native posterior call. The all-model audit conditions the native posterior bin by bin along seeded stays and compares each result with this closed form. A continuous conjugate gamma posterior is a reference, selected by `belief_posterior`, that measures the discretization error and appears as a labelled sensitivity analysis; it is not inference. Guards refuse a frame that the discretization cannot represent: a recorded bin in the overflow count class, and an authored-grid estimate whose decayed top-level mass is not negligible.

### Misspecification of the belief rule

The internal model is a simple account that the task does not satisfy, and the rule is a hypothesis about the animal, not a model of the task.

- **Delivered rewards are thinned, not Poisson.** Rewards are delivered at every `L`-th event of a hidden inhomogeneous Poisson process, with `L` the reward volume divided by the drip volume. The values of `L` in the table, in the primary range (the sessions from `min_session` upward) and only before it, are generated from the patch table:

<!-- generated:foraging-thinning-factors -->
| Sessions | Values of `L` |
|---|---|
| Every session of the table | {1, 2, 8, 20, 50} |
| Primary range, sessions 26 and later | {1, 2, 8, 20} |
| Only before session 26 | {50} |
| `L` = 50, reservoir and drip volume (uL) | 5 and 0.1 |
<!-- /generated:foraging-thinning-factors -->

For `L > 1` the delivered counts are more regular than Poisson counts, and for `L = 1` the model is exact. An internal Poisson model is shared by all environments, as it would be for an animal that does not know `L`.
- **Deliveries depend on licking.** A delivered reward requires the animal to be licking when the event falls due. The delivered sequence is therefore partly a product of the animal's own behavior, and the count before a bin depends on how long and how actively the animal stayed.
- **Exposure ignores pump time.** The exposure `L(T)` is the elapsed time on the reward clock. Time the pump spends delivering and the animal spends consuming is not removed.
- **Sign constraint.** The precision `beta` is bounded below at zero, so more estimated reward rate never raises the leave probability. The slopes of rules H and C, and the time slope of T, have free sign. A rule with a free-sign slope can fit a pattern that rule B excludes by construction, and rule B can only fit patterns of the form "leave earlier when the estimated rate is low".

## Fitting

Each rule minimizes the negative log likelihood of the counts, plus a ridge penalty `ridge / 2` times the squared slopes, with scipy's L-BFGS-B and analytic gradients. Offsets are not penalized. For rule B the penalty applies to `beta / precision_scale`. The penalty is used in training only. Held-out loss is the plain log loss.

- Rule N uses the closed form: the offset is the logit of the leave frequency.
- Rules T, H and C start from the solution of the rule they extend (N for T and C, T for H). The penalized objective cannot rise along that chain, and the fit asserts the ordering.
- Rule B is not convex in `log tau`. It starts from each value of `tau_starts_s`, with the offset chosen to match the average hazard, and keeps the best converged fit. Its bounds are `offset_bound` on the offset, `[0, precision_max]` on `beta` and `tau_bounds_s` on `tau`.

**Convergence is never silent.** A fit the optimizer does not declare converged is never used. If none of a rule's starts converged, `retry_starts` further starts are run, drawn from a generator seeded by `seed` and the rule. If those fail too, `ForagingModelError` is raised and the evaluation stops. Fits that needed the extra starts are counted as `retried`.

**Fits at a bound.** Every rule is counted, in every stage. A rule B fit is at a bound when a parameter lies within `BOUND_FRACTION` of its range from either end. The other rules have no bounds; one of them counts when a parameter reaches `degenerate_parameter` in magnitude, which marks a separated fit. The counts are reported per rule for the cross-validation within animal, the stage that leaves each animal out in turn, the per-animal full fits, the model recovery and every sensitivity analysis, and the belief-rule prior grid (outside its primary-prior cell, whose fits the within-animal stage already counts), and are summed over stages. A fit at a bound is a fit whose parameter is set by the bound and not by the data, so a result that rests on such fits is conditional on the bound.

## Evaluation

**Within animal.** Sessions are keyed by animal and session number, because session numbers repeat across animals. Within each animal a seeded permutation of its sessions is dealt round robin into `folds` folds, so a session is in exactly a single fold and folds are balanced. Each fold is held out once. Parameters are fitted per animal on the other folds and predict the held-out decisions.

**Across animals.** Each animal is held out in turn. Parameters pooled over the other animals predict it.

**Scores** are computed on held-out decisions only.

| Score | Definition |
|-------|------------|
| Log loss | Mean negative log probability of the observed outcome per decision. The logit is clipped at `LOGIT_CLIP`, the logit of the probability floor in the table of constants below, so a probability reaches the floor or its complement at most, and the loss is computed from the clipped logit. No second clip of the probability is made |
| Decisions at the clip | Per rule, the count of held-out decisions whose logit reaches the clip, and how many of them lie on the wrong side of the outcome |
| Session standard error | Session-cluster ratio-estimator error of the difference in mean log loss between a rule and the best rule: `sqrt(S / (S - 1) sum_s (d_s - m n_s)^2) / sum_s n_s`, with `d_s` the session difference in loss sums, `n_s` the session decision count and `m` the pooled difference per decision. It matches the pooled per-decision mean. The best rule has none |
| Animal-level evidence | For each rule against the best rule: the number of animals in which the best rule has the lower held-out mean loss, the number in which the rule has the lower loss, ties, the exact bilateral sign-test p-value over animals with ties left out, and the animal-clustered paired standard error of the same ratio estimator with animals as clusters |
| Animal winner counts | For each rule, the number of animals in which it has the lowest held-out mean loss |
| Brier score | Mean squared difference between the clipped probability and the outcome |
| Calibration | Counts, mean predicted probability and observed leave frequency over fixed probability bins `calibration_edges`, and the calibration error, the decision-weighted mean absolute gap between predicted and observed frequency over occupied bins |

**What the standard errors do and do not cover.** The session standard error treats the held-out per-session losses as the only source of variation. It ignores the variance of the fits and the overlap between training sets of different folds, so it understates the uncertainty of a difference in the expected loss of a refitted rule. The animal-level numbers use the animal as the cluster, which is the unit that a claim about the species would need, and are limited by the number of animals: the smallest bilateral sign-test p-value follows from that number, as the table of constants below states. A rule is called separated from the best rule when its excess loss exceeds a stated multiple of the session standard error. That is a descriptive threshold on a summary of the data, not a hypothesis test, and it does not control an error rate.

**Calibration of the winner.** The constant rule N issues a single forecast per fit, so its calibration error is small by construction. Whether it is exactly zero is reported (`constant_rule_error_exactly_zero`), and it is not assumed. A ranking of calibration among rules with varying forecasts uses only rules whose forecasts differ within some fit, judged from the distinct forecast values and not from how many probability bins are occupied. The summary names the least calibrated rule among them and states as a boolean whether it is the best rule (`best_rule_is_least_calibrated_varying`).

## Sensitivity analyses

Each analysis is a full refit and held-out scoring in the within-animal design, with its own frame and folds. The results are stored under `summary["sensitivity"]` with the per-rule held-out log loss, the best rule, the animal winner counts, the animal-level evidence and the fit counts.

**Order of design decisions.** The primary session range (`min_session`), the dropping of flagged residence outliers and the belief-rule prior grid were adopted after a first run on all sessions. The original design, which keeps all sessions and the flagged outliers, is reported as the `early_sessions_included` and `residence_outliers_kept` rows, so the primary design is not the only design shown, and the choice of it was made after seeing results.

| Key | Variation |
|-----|-----------|
| `residence_outliers_kept` | Patches flagged by the residence-outlier rule stay in the frame |
| `early_sessions_included` | The session range starts at `sensitivity_min_session` instead of `min_session`, so sessions that precede the authors' analyzed range enter |
| `forward_chaining` | Within each animal, sessions in order of session number are cut into `folds` contiguous blocks. Block `j` is predicted by fits to the earlier blocks; the first block only trains. Only tested decisions are scored, the same for every rule |
| `belief_prior_grid` | Rule B refitted for every combination of `sensitivity_prior_shapes` and `sensitivity_prior_rates_s`, with the other rules unchanged. The grid lies in the configuration, but it was added after a first evaluation of all sessions, so it is a post-hoc robustness check and not a preregistered one. The cell at the primary prior reuses the primary scores and fits; the other cells add their belief-rule fits to the stage `belief_prior_grid` of `summary["fit_counts"]` |
| `belief_resolution` | Rule B refitted on grids of the other sizes in `sensitivity_belief_levels`, each rendered from the declared design by the generator that a test equates with the committed file, and read through the same strict extraction as the authored file. The other rules are unchanged. The summary reports the held-out loss change, the logit shift from the authored grid and the worst relative estimate error of each size |
| `belief_conjugate` | Rule B refitted with the continuous conjugate gamma posterior in place of the authored grid. It is a reference that measures the discretization, not inference, and is labelled so in the summary |

## Model recovery

For each generating rule and replicate and animal the rule is simulated on that animal's recorded reward sequences, with parameters fitted to the animal's real decisions. Each bin draws a leave with the rule's hazard. All rules are then fitted to the simulated decisions by the same grouped cross-validation within the animal, and the rule with the lowest held-out log loss is the recovered rule. Ties go to the earlier rule in the order of the rule table. The unit of the confusion matrix is an animal in a replicate, so each row has `animals` times `recovery_replicates` entries. The generating rule is also fitted on all simulated decisions of the animal, and its parameters are compared with the generating values. The summary gives the share recovered for each generating rule in every replicate, with its mean, standard deviation and range over replicates, so the spread between replicates is visible.

**Recovery is conditional.** The simulated stays use the recorded reward sequences and exits, and the generating parameters are the fits to the recorded decisions. The shares recovered say how well these rules can be told apart given those rewards, exits and parameter values. They are not a power calculation for other data.

**Rewards beyond the recorded stay.** A rule can keep a simulated animal in the patch after the recorded animal left. The reward times after that exit are not in the data. No reward is invented. The simulated stay is censored at the last recorded bin: it contributes stay decisions up to there and no leave. The summary counts the censored patches and the simulated decisions for every rule. Rewards depend on licking in the real data, so reward sequences of a simulated animal that leaves earlier or later than the recorded one are an approximation.

## Simulated-median check

Each patch is simulated with the point estimates of the fit that excluded its session, with the leave time jittered uniformly within its bin. The check uses cross-fitted point estimates, so it carries no parameter uncertainty. The simulations below run, and the median residence per environment is compared with the observed median on the reward clock.

- **Censored.** Stays stop at the recorded last bin. A leave in any bin up to and including that bin is an event, timed at the jittered leave time but no later than the recorded exit. A stay that has not left by then is right-censored at the recorded exit. The decision rests on the bin index and never on the jittered time. The censoring time is the recorded exit, which depends on the reward history, so the median is biased toward the observed one for rules that read the history. The check is informative mainly for large departures.
- **Extended.** The stay continues for `median_check_extension_s` further seconds with no further rewards, which is the conservative rule for unrecorded rewards. A stay still going at the cap is right-censored there. The summary counts the decisions beyond the recording.

Errors are computed on a common environment set: every rule must have a finite median in every populated environment, or the evaluation raises.

## Results object

`evaluate_foraging_models(table, config)` returns a frozen `ForagingModelResults` with a JSON-serializable `summary` and a mapping of float arrays. `save(path)` writes an uncompressed npz whose bytes depend only on the content, and `load(path)` restores it.

| Part | Content |
|------|---------|
| `summary["counts"]` | Number of rules, cue-lag bins, animals, sessions, decisions and patches of the primary frame, folds, and the residence outliers flagged and dropped |
| `summary["data"]` | Counts of patches, decisions, sessions and animals, the leave fraction and the session range present |
| `summary["kfold_within_animal"]`, `summary["leave_one_animal_out"]` | Per rule: log loss, difference to the best, session standard error, animal-level evidence, Brier score, per-animal log loss, decisions at the clip and the calibration table; the best rule, the animal winner counts, `calibration_summary`, and per-rule counts of fits, fits at a bound and retried fits |
| `summary["full_fits"]` | Per-animal parameters and negative log likelihood per decision from fits to all of an animal's decisions |
| `summary["recovery"]` | Confusion matrix, share recovered, share recovered per replicate with its spread, censoring counts, parameter recovery error and fit counts |
| `summary["simulated_median_check"]` | Observed and predicted medians per environment and their errors, for the simulations |
| `summary["sensitivity"]` | The sensitivity analyses above |
| `summary["fit_counts"]` | Fits, fits at a bound and retried fits per rule, by stage and in total |
| arrays | Fold and full-fit parameters, per-session loss sums, session folds, the recovery arrays and the medians |

## Constants of the comparison

Counts and small constants that the text above names are generated from the code and the patch table:

<!-- generated:foraging-model-constants -->
| Quantity | Value |
|---|---|
| Rules compared | 5 |
| Cue-lag bins read by rule C | 2 |
| Animals in the patch table | 8 |
| Smallest two-sided sign-test p-value over animals, no ties | 1/128 |
| Probability floor of a clipped forecast | 1e-12 |
| Range fraction within which a rule B parameter is at a bound | 1e-06 |
<!-- /generated:foraging-model-constants -->

## Configuration

`config/foraging.json` declares the design. Loading rejects unknown keys.

| Key | Meaning |
|-----|---------|
| `seed` | Seed of fold assignment and every simulation |
| `bin_width_s`, `time_scale_s` | Decision bin width and the fixed scale of time features |
| `folds` | Number of cross-validation folds within animal |
| `min_session`, `max_session` | Inclusive session range of the patches that enter. The primary range starts at the first of the authors' analyzed Poisson-drip sessions |
| `drop_residence_outliers` | Drop patches flagged by the residence-outlier rule of the patch table; the table keeps them with a flag |
| `ridge`, `precision_scale` | Ridge weight on the slopes and the scale of the precision penalty |
| `prior_shape`, `prior_rate_s` | Gamma prior of the initial rate in rule B |
| `tau_bounds_s`, `precision_max`, `offset_bound`, `tau_starts_s` | Bounds and starts of rule B |
| `retry_starts`, `degenerate_parameter` | Extra starts after a non-converged fit, and the parameter magnitude that marks a separated fit of an unbounded rule |
| `calibration_edges` | Probability bin edges of the reliability table |
| `sensitivity_min_session`, `sensitivity_prior_shapes`, `sensitivity_prior_rates_s` | Session start of the early-sessions analysis and the prior grid of rule B |
| `belief_model`, `belief_file_levels`, `belief_file_shape`, `belief_file_rate_s` | The authored belief file, the number of its rate levels and the gamma prior that its `D` discretizes. The `prior_shape` and `prior_rate_s` keys replace `D` alone on the extracted model |
| `belief_levels`, `belief_rate_bounds_per_s`, `belief_count_classes` | The grid size that the fits use (the committed file when it equals `belief_file_levels`, otherwise a grid rendered and extracted the same way), the bounds of the geometric rate grid and the count classes of the Poisson emission at the reference exposure |
| `belief_posterior` | `authored` evaluates the extracted tables; `conjugate` is the continuous reference |
| `sensitivity_belief_levels` | Grid sizes of the belief-resolution analysis; each must differ from `belief_file_levels` |
| `native_audit_stays_per_animal`, `native_audit_tolerance` | Seeded stays per animal of the native stay audit and its tolerance |
| `recovery_replicates`, `median_check_replicates` | Replicates of the recovery and the median simulations |
| `median_check_extension_s` | Length of the extended simulation beyond the recorded stay |

The committed values are:

<!-- generated:foraging-configuration -->
| Key | Configured value |
|---|---|
| `seed` | 62041 |
| `bin_width_s` | 0.5 |
| `folds` | 5 |
| `min_session` | 26 |
| `max_session` | 100000 |
| `drop_residence_outliers` | true |
| `time_scale_s` | 10 |
| `ridge` | 1 |
| `precision_scale` | 10 |
| `prior_shape` | 1 |
| `prior_rate_s` | 1 |
| `tau_bounds_s` | [0.25, 500] |
| `precision_max` | 200 |
| `offset_bound` | 30 |
| `tau_starts_s` | [2, 8, 30] |
| `calibration_edges` | [0, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.25, 0.5, 1] |
| `retry_starts` | 6 |
| `degenerate_parameter` | 25 |
| `sensitivity_min_session` | 1 |
| `sensitivity_prior_shapes` | [0.5, 1, 2] |
| `sensitivity_prior_rates_s` | [0.5, 1, 2] |
| `recovery_replicates` | 8 |
| `median_check_replicates` | 8 |
| `median_check_extension_s` | 60 |
| `belief_model` | foraging_belief.md |
| `belief_file_levels` | 96 |
| `belief_levels` | 96 |
| `belief_rate_bounds_per_s` | [0.0001, 50] |
| `belief_count_classes` | 8 |
| `belief_file_shape` | 1 |
| `belief_file_rate_s` | 1 |
| `belief_posterior` | authored |
| `sensitivity_belief_levels` | [48, 192, 384] |
| `native_audit_stays_per_animal` | 25 |
| `native_audit_tolerance` | 1e-10 |
<!-- /generated:foraging-configuration -->

The primary range is the sessions from `min_session` upward with flagged residence outliers dropped. The sessions before it and the flagged patches stay in the patch table and enter only through the sensitivity analyses. The environment parameters never enter a rule, so sessions of different environments share a parameter vector per animal.

## Verification

`tests/test_foraging_models.py` checks the posterior against numerical integration, the analytic gradient of every rule against finite differences, parameter recovery of each rule on a constructed table, model selection on belief-rule data, the nesting order of the fits, the retry and the raise on non-convergence, the clip and its counts, the exact sign test and the animal-level evidence, the forward-chaining blocks, the common environment set, the feature values of a hand-built stay, fold assignment, held-out scoring with a case where leakage changes the number, the standard error and product-limit median by hand, the censoring rule and the byte-identical save of repeated evaluations.
