# Finite-phase synaptic reconstruction

This Gaussian-observation hidden Markov model executes the pinned Generalized Notation Notation posterior for every filtering and precision-screening update. Its authored GNN specification supplies the contact layout, phase angles, and prior through the admitted extractor. Gaussian densities and conditional parameter updates are explicit adapter operations.

The predeclared design in `config/synaptic.json` declares the pools, the contacts per segment, the cycles, the time samples, the smooth activity waves and the independent paired replicates. The physical signal is a circular bump, `exp[kappa (cos(phase - pool angle) - 1)]`. Physical contacts select the observed pool. The recognition model expects channels in fixed segment order and approximates continuous phase using a hidden phase state for each pool. Its transition either stays or advances a phase, with advance probability `waves * pools / samples`. The initial hidden phase prior is uniform.

Each replicate starts the arms from the same shuffled balanced contacts. The adaptive arm can relocate contacts; the fixed-contact arm cannot, but each learns precision. Training and heldout Gaussian noise draws, proposals and time-shuffle permutations are paired across arms in every cycle. All cycles and seeds are retained without requiring improvement. Heldout comparisons concern each arm's actual physical contacts under paired activity and noise; they do not pretend different contact assignments produce identical observations.

Each cycle has distinct stages:

1. Generate physical observations and condition the phase prior sequentially through actual GNN posterior calls. Training logscore is the sum of conditional predictive log densities, in nats, across the lifetime. Higher scores are better.
2. Update the Gamma shape and rate by the conjugate increments, `shape += T / 2` and `rate += r / 2` with `r` the filtering-posterior expected squared residual per contact. The initial shape and rate come from `models/synaptic_precision.md`, and the study refuses a configuration that states different values. This treats filtering residuals as sufficient statistics conditionally; it is approximate latent-state learning, not an exact joint posterior. Statistics accumulate across cycles, and relocated contacts reset to the configured Gamma prior.
3. Evaluate the precision hypotheses of `models/synaptic_precision.md` using conditional expected-residual Gaussian log scores and actual GNN posterior conditioning with the screen prior of that file. Store the posterior probability of the high-precision hypothesis. This is conditional precision screening rather than evidence integrated over uncertain parameters.
4. Evaluate independent heldout noise with parameters frozen at the learned values. Heldout observations never update precision or screen contacts.
5. Record the cycle, then relocate adaptive contacts whose high-precision probability falls below threshold using uniform pool proposals. A proposal may equal the existing contact; relocation counts count selected proposals, not necessarily changed assignments. Do not relocate after the final cycle.

`assignments`, `log_precision`, and `screening_probability` have axes (arm, replicate, cycle, contact). The first arm is adaptive and the second arm fixes contacts. Assignments and log precision describe the recorded cycle before relocation, after precision learning. Training scores and snapshot beliefs use pre-learning precision; heldout scores use learned precision. Scalar histories have axes (arm, replicate, cycle). Arrays are finite `float64` and read-only. First/final observations and beliefs describe the adaptive arm's replicate zero training trajectory. `phase_activity` is the physical smooth signal, not inferred beliefs. `expected_contacts` contains zero-based segment labels.

Endpoint summary uncertainty is the sample SD and Monte Carlo standard error of the paired adaptive-minus-fixed heldout score across independent replicates, not a claim of population-level biological uncertainty. The shuffled endpoint control permutes heldout observation times and reruns frozen inference. Cyclic alignment maximizes contact agreement under a single global rotation, affects no inference or selection, and is reported only as a diagnostic. Smooth dynamics and continuous Gaussian observations are genuine model inputs; the finite recognition grid, filtering-conditioned Gamma update, and conditional screening are explicit approximations.

Run from the repository with the admitted GNN root configured:

```python
from pathlib import Path
from synthesis.synaptic_config import load_synaptic_config
from synthesis.synaptic_study import run_synaptic_study

result = run_synaptic_study(load_synaptic_config(Path("config/synaptic.json")))
```

The result contains immutable numerical arrays and a JSON-serializable summary with the canonical validated configuration `SHA256`. Upstream execution provenance is collected by `synthesis.gnn_runtime.runtime_receipt()` in the surrounding run session.

## Authored GNN and execution boundary

`models/synaptic_sequence.md` is consumed by the real hash-admitted upstream extractor. Its expected-contact order, phase angles and prior enter the actual simulation; malformed structural values fail admission. The study receipt includes the file `SHA256`. The parser is used with strict categorical validation disabled because the model has no categorical A or B: its observation is a Gaussian density. Parsing the file therefore establishes authored structural input, not upstream validation of a Gaussian HMM execution contract. The adapter validates dimensions, probabilities and finite precisions itself, calculates the explicit Gaussian log likelihood, and executes actual upstream `posterior` for every observation. Equations in GNN are explanatory source text, not silently executed code. Numeric study settings come from the validated runtime configuration recorded in the summary, including any bounded-test overrides.

`relocation_proposals` (replicate, cycle, contact) and `relocation_mask` (arm, replicate, cycle, contact) retain the complete proposal/selection history; the next contact array can be reconstructed from them exactly.

## Crossed contact-by-precision design

`synthesis.synaptic_crossed.run_synaptic_crossed(config)` separates the interventions that the adaptive arm combines. The arms are indexed `2 * relocated + adapted`: fixed contacts with fixed precision, fixed contacts with adapted precision, relocated contacts with fixed precision, and relocated contacts with adapted precision (`ARMS`). Fixed precision equals the Gamma prior mean for every contact and cycle. Adapted precision follows the Gamma residual update described above, and relocation resets it for relocated contacts. Relocation uses the same screening rule and uniform proposals as the paired study.

All arms share the initial contacts, training noise, held-out noise and relocation proposals within each replicate. The generator draws them in the order of `run_synaptic_study`, including the time-shuffle permutation that the crossed study does not use, so the fixed-contact adapted-precision arm reproduces the paired fixed arm exactly and the relocated adapted-precision arm reproduces the paired adaptive arm exactly. Tests assert these identities array by array.

Scores are recorded with axes (arm, replicate, cycle). `heldout_logscore` is the held-out conditional log density of the arm's own observations. `target_logscore` is the sum over held-out samples of the log filtering posterior probability of the true phase. `true_phase` holds the pool nearest the wave position at each sample, computed by integer rounding of `pools * waves * t / T` with ties rounded up, and is stored with the arrays. A held-out posterior that assigns zero probability to the true phase is an error, not a clipped value.

`crossed_effects` turns endpoint scores with axes (arm, replicate) into per-replicate contrasts. The main effect of relocation averages relocated minus fixed contacts over the precision conditions. The main effect of adaptation averages adapted minus fixed precision over the contact conditions. The interaction is the relocation effect under adapted precision minus the relocation effect under fixed precision. The summary reports, for each score, every arm's mean and standard error and every effect's mean, standard error and per-replicate values. Standard errors are the sample standard deviation of the paired per-replicate values divided by the square root of the replicate count.

Interpretation separates readings. An own-sensor effect of relocation can arise because the relocated sensors are easier to predict, since the observation set itself changes. A target effect measures how well the same latent phase is decoded from whichever sensors the arm has. The scores can disagree, and neither is an evidence ranking over a common observed dataset.

`save_synaptic_crossed(result, output)` writes `synaptic-crossed.npz` and `synaptic-crossed.json`. `crossed_values(result)` returns the manuscript registry values: per-arm and per-effect means and standard errors for the scores, and the results table. `build_registry` accepts the result through its `synaptic_crossed` argument.

## Acceptance replay

`check_receipt` admits a completed run only after `synthesis.synaptic_replay.check_synaptic` has replayed the retained archives, `synaptic-study` and `synaptic-crossed`. The replay compares decisions exactly and arrays within a tolerance, and it fails with a `Synaptic replay rejected` message naming the array that differs.

The first part needs no inference. It admits each archive strictly (receipt hash, roster, `float64` dtype, shapes, finite values), regenerates the seeded streams, wave activity, true phase, snapshot observations and relocation logic from the committed configuration and the authored model, bounds precision by the Gamma bookkeeping, recomputes the summaries from the retained arrays with the functions that wrote them, requires the crossed archive to reproduce the paired arms it contains, and checks that the production receipt binds the native posterior-call count that the design implies.

The second part reruns the studies from `config/synaptic.json` and `models/synaptic_sequence.md` through the pinned native runner and compares every retained array with the rerun. It is the only check that regenerates conditional log scores and beliefs, so it is what rejects an archive whose `target_logscore`, `heldout_logscore`, `training_logscore`, `shuffled_endpoint_logscore` or snapshot beliefs were edited after the run and whose summary was then recomputed and rehashed. The rerun covers every cell of the studies: no subset is replayed.

- The runner comes from `gnn_runtime.admitted_root()`, so `GNN_ROOT` must name the pinned checkout. A missing or mismatched checkout raises; the replay never skips.
- Decisions and labels (`assignments`, `relocation_mask`, `relocated_counts`, `relocation_proposals`, `expected_contacts`, `true_phase`) must match exactly. Every other array, including beliefs, screening probabilities, log precisions and all log scores, must match to a relative and an absolute tolerance of `REPLAY_REL` and `REPLAY_ABS`, declared in `synthesis.synaptic_replay`.
- The tolerance is justified by measurement. The runner is deterministic: repeated posterior calls return identical bytes, and a rerun of the committed design reproduced the archives of the previous release bit for bit. The closed-form reference conditioner, `exact_conditioner`, differs from the runner by a gap that the replay tests measure on the committed design. The tolerance sits well above that gap, so it admits the reference (which builds the test fixtures) and floating-point differences between platforms, and it excludes any edit larger than round-off. An edit smaller than the tolerance is not detectable, and none is claimed to be.
- The rerun costs a native posterior call per conditioning step, so a rerun takes about a minute on the development machine and is computed once per process and reused by later checks in that process. `check_synaptic` and `check_studies` accept a `condition` argument for bounded tests, which pass `exact_conditioner`; production acceptance uses the default, `condition_loglikelihood`.
- The rerun adds its native calls to the session counters of `gnn_runtime`. The production receipt is written before acceptance and is unaffected, but a process that reads `runtime_receipt()` after an acceptance check sees those calls.
