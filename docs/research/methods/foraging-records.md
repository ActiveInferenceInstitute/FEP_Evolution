# Foraging records

The freely moving patch-foraging sessions of Webb et al. (2025), PLoS Comput Biol 21(4): e1012989 (data record [10.5281/zenodo.15104572](https://doi.org/10.5281/zenodo.15104572), license `CC-BY-4.0`) supply the first measured dataset of this repository. They support a **behavioral** test of leaving rules. A leaving rule is a decision rule that maps what a forager has observed in a patch to a time of departure. The records carry no inheritance, reproduction or fitness information, and a fit to them says nothing about any of those.

The raw recordings never enter the repository. A committed per-patch table and its provenance file in `data/empirical/` replace them.

## Raw session format

A zip archive holds a single mouse. Each session is a directory `W23xx/sessNN/` with the files below.

| File | Content |
|------|---------|
| `W23xx_dNN_data.csv` | Header lines (`Experiment Data File.`, `Version 1.1`), then a row per sample: master time in ms, the GPIO word as an integer, the encoder columns and the computer time in s |
| `W23xx_dNN_params.yaml` | The task configuration: `GPIO` labels with pin `Number`, `Info` (`MouseID`, `Session`, `Note`, `TaskType`) and the `StateMachine` states |

The first rows of a file are start-up artifacts: a placeholder row, and in some files a block of buffered rows whose master time precedes a jump to the real stream. The reader drops every row up to the last irregular step among the leading rows examined (`LEADING_ROWS`), requires strictly increasing master time afterwards and measures all times in seconds from the first valid sample. The sampling interval is the median step of the master time. Later irregular steps are intervals of missing samples. Master time and the computer clock agree across them, so elapsed time includes the interval and the poke and reward state inside it is unknown. The sampling period and the start-up window of the committed records are generated from their provenance:

<!-- generated:foraging-parser-constants -->
| Quantity | Value |
|---|---|
| Sampling period of the raw data files (ms) | 2 |
| Leading rows examined for start-up artifacts | 20 |
| Leading rows dropped in a session, as observed | {1, 6} |
<!-- /generated:foraging-parser-constants -->

## Decoding

- The GPIO word is decoded by label. Bit `Number - 1` of the word carries the label (`Poke1`, `Poke2`, `Reward1`, `Reward2`, `Lick1`, `Lick2`). No bit position is assumed.
- Each port `k` is found from the state `InPatchk-Waiting` of type `Patch`. Its `ModelParams` give the decay time constant `tau`, the initial event rate `lambda0` and the drip volume `V0`. The reservoir threshold (reward volume) is the value of the `InPatchk-Available` rule. The reward bit is the label named by `DispensePin` of `InPatchk-Reward`. The pin watched by `InPatchk-Entering` must equal the `Pokek` number, otherwise the session is refused.
- The entry delay is the `ElapsedTime` duration of `InPatchk-Entering`. The leaving grace is the `ElapsedTime` duration of `InPatchk-Leaving`. The pump sequence is the sum of the `PumpOnDelay` and `PumpOffDelay` values of the port, and the availability check interval is the `ElapsedTime` duration of `InPatchk-Available`. All are read per session and per port. Environment parameters are kept per port because the ports of a session can differ.
- Reward pulses that start within the leading rows (`LEADING_ROWS` samples) are board start-up glitches and are not rewards.
- The archive path names the animal (`W23xx/`) and the session (`sessNN/`). `Info` must agree. A disagreement is recorded as an identity note, and the session is excluded under `identity_conflict`.
- The track length is the number of metres in `Info.Note`.

Sessions whose `TaskType` is not `Poisson Drip` are not parsed. They are counted under `not_poisson_drip`.

## Patch segmentation

A patch is a stay at a port. The segmentation reproduces the task logic on the poke signals.

1. A poke is a high interval of a poke bit. A poke at the awaited port that lasts longer than the entry delay starts a patch. A shorter poke is an aborted entry. The first patch of a session may start at either port. Afterwards the other port is awaited.
2. A later poke at the same port that begins within the leaving grace of an unpoke continues the patch. The patch ends at the final unpoke whose successor is later than the grace.
3. The state machine does not read the poke pin while the pump sequence of a reward runs. An unpoke that falls inside a sequence, or within a check interval before its onset, starts the grace clock when the sequence ends, so a repoke up to the grace after the sequence still continues the patch.
4. Pokes at the port just left, and pokes at the other port while a patch is open, are ignored, as in the task.
5. A tolerance of `tolerance_samples` samples, that many sampling intervals, applies to the entry and grace comparisons, so the effective entry threshold and the effective grace each exceed their state-machine delay by the tolerance. The provenance counts the decisions that rest on the tolerance: poke segments longer than the entry delay by at most the tolerance (rejected as aborted entries only because of it) and unpoke gaps longer than the grace by at most the tolerance (merged only because of it), that is, the segments and gaps longer than the delay by no more than the tolerance. Each such decision would flip with a tolerance of zero, so the counts bound the sensitivity of the patch table to this choice.
6. An interval of missing samples longer than `max_gap_s` (the default is in the table of defaults below; it is the length of a pump pulse) resets the awaited port, because a stay may have been lost inside it. The decision uses the whole poke segment: a segment that begins before the interval and continues after it counts as overlapping it, so it opens a stay at its own port. A stay that overlaps such an interval is marked, and the travel time across one is NaN.

Per patch the record holds the animal, session, port, ordinal within the session, poke onset (`entry_time_s`), final unpoke (`exit_time_s`), the entry delay, the reward pump onsets, the travel time and the port environment.

- `residence_time_s` is `exit_time_s - entry_time_s`. The reward process starts after the entry delay, so `process_residence_s` (`residence_time_s - entry_delay_s`) is the time on the reward clock.
- Reward times are the rising edges of the port's reward bit that fall within the stay, in seconds after poke onset. They are pump deliveries after a lick, not tone-signalled availability times of the hidden event process, which are not logged. Every reward-dependent rule therefore sees delivered rewards only.
- `travel_time_s` is the previous exit to this poke onset within the session. The first patch has no predecessor and carries NaN.

Diagnostics per session report counts of pokes, aborted entries, ignored pokes, grace merges, the entry and grace decisions that rest on the tolerance, reward pulses and reward pulses outside every patch.

## Exclusion rules

`apply_exclusions` applies named rules in a fixed order. Each removal is counted once, under the first rule that removes it. Thresholds are arguments of `ExclusionRules`, and the derivation script exposes them as flags.

| Order | Reason | Rule | Parameter |
|-------|--------|------|---------|
| first | `not_poisson_drip` | Session of another task type (training), skipped | none |
| first | `identity_conflict` | Poisson-drip session whose `Info` names another animal or session than its archive path | none |
| first | `no_patches_detected` | Poisson-drip session without a detected patch | none |
| first | `reward_outside_patch` | Poisson-drip session with a reward pulse outside every detected patch, which signals a segmentation that lost a stay | none |
| second | `last_patch_of_session` | The final patch of each session is dropped. This rule is not the authors'. | `drop_last_patch` |
| third | `data_gap_in_patch` | Patches that overlap an interval of missing samples. This rule is not the authors'. | `max_gap_s` |
| fourth | `too_few_patches` | Sessions with fewer patches than the threshold after the previous rules | `min_patches` |
| fifth | `long_reward_latency_patch` | Patches with a reward latency above the threshold | `max_latency_s` |
| fifth | `long_reward_latency_session` | Sessions whose fraction of such patches exceeds the threshold | `max_latency_fraction` |
| sixth | `residence_outlier` | Patches whose the common logarithm of the reward-clock residence lies more than the threshold from the mean within animal, track and port environment, in units of the population standard deviation. Flagged, not dropped | `outlier_sd` |
| seventh | `too_few_patches_after_filters` | Sessions left with fewer patches than the threshold, not counting flagged outliers | `min_patches_after_filters` |

Each parameter is an argument of `ExclusionRules`, except `max_gap_s`, which is a parameter of `parse_session`. The defaults are:

<!-- generated:foraging-exclusion-defaults -->
| Parameter | Default |
|---|---|
| `min_patches` | 20 |
| `outlier_sd` | 3 |
| `max_latency_s` | 0.5 |
| `max_latency_fraction` | 0.1 |
| `min_patches_after_filters` | 10 |
| `drop_last_patch` | true |
| `tolerance_samples` | 2 |
| `max_gap_s` | 0.1 |
<!-- /generated:foraging-exclusion-defaults -->

An environment is the track length together with the reward parameters of the patch's own port (decay constant, initial rate, drip volume and reservoir threshold). The ports of an asymmetric session therefore belong to different environments. The result lists, per session, the outcome and the reason, and per reason the sessions and patches removed.

**Residence outliers.** For each animal and environment the rule takes the common logarithm of `process_residence_s` for every patch that reaches this step, over all sessions together, and computes the mean and the population standard deviation (divisor n). A patch is flagged when its distance from the mean exceeds the threshold times that deviation. Flagged patches stay in the table with `residence_outlier` true, and `exclusions.residence_outlier.patches` counts them, including those in a session that a later rule removes. An analysis that follows the authors drops them. The provenance records how many flagged patches lie below the group mean (`residence_outlier_tails.short`) and above it (`.long`). The tail counts show which tail the flags come from; when nearly all lie below the mean, the rule is unilateral in practice, and the derived table is of that kind.

**Reward latency.** The latency of a reward is the observed delivery time minus the time the reward became available. Availability follows the hidden drip process, which the log does not record. The rule runs only when the caller supplies per-patch latencies. The derivation script supplies none, so the latency reasons count nothing and the provenance records `latency_rule_evaluated` as false. The rule is tested on supplied latencies.

## Derivation

```sh
PYTHONPATH=src uv run --frozen --no-sync python -m scripts.derive_webb_patches \
  --raw DIR [--output-dir data/empirical] [--force]
```

`--max-gap-s` sets the missing-sample threshold. `--raw` defaults to the environment variable `WEBB_FORAGING_ROOT`. The script reads every `W*.zip` under the directory in sorted order and streams sessions from the archives without extracting them. An archive that does not open as a zip, for example an unfinished download, is recorded as unreadable in the provenance and its sessions are absent from the table. The script refuses to overwrite existing outputs unless `--force` is given. The same input bytes produce identical output files.

| Output | Content |
|--------|---------|
| `data/empirical/webb2025_patches.npz` | Flat per-patch arrays, reward times as a flat vector with an offsets array, and a `UTF-8` JSON legend of animals and environments stored as bytes |
| `data/empirical/webb2025_provenance.json` | Record DOI and license, each archive's name, size and `MD5`, session and patch counts, exclusion counts by reason, the thresholds used, per-session outcomes and diagnostics, residence quartiles per environment, and `SHA-256` digests of the parser source and of the table |
| `data/empirical/README.md` | Attribution, license and the column meanings |

The table is an uncompressed zip with fixed member order and timestamps, so its bytes depend only on its content.

## Loading

`synthesis.foraging_records.load_patch_table(path)` returns a frozen `PatchTable`. It checks column lengths, the offsets array, entry before exit, time order within each session, row order by animal, reward times inside their patch, and agreement of every row's parameters with the environment legend. `PatchTable.rewards(i)` returns the reward times of patch `i`, and `residence_quartiles` summarizes reward-clock residence time per environment.

## Limits

- `residence_time_s` is the poke-to-unpoke interval of the log. The authors measure from the end of the entry delay, which the reward-clock residence (`process_residence_s`) reproduces. The outlier rule and the environment quartiles use the reward-clock residence.
- The `session` column lets a user restrict the table to a session range. Sessions before the authors' analyzed range stay in the table: the authors' Poisson-drip sessions are numbered from the `min_session` of `config/foraging.json` upward, and the sessions just before that range use a smaller reservoir threshold.
- The segmentation applies the state machine's own delays. A recording whose sensor noise differs from the task's assumptions can yield patches the task did not register.
- The latency rule needs regenerated availability times and is inactive in the derived table.

## Comparison with the published counts

The provenance block `authors_comparison` lists the table counts beside the counts the authors report, for the full table and for the sessions from the analyzed range upward, once with the flagged outliers kept and once with them dropped:

<!-- generated:foraging-published-comparison -->
| Counts | Sessions | Patches |
|---|---|---|
| Derived table, all sessions | 429 | 20,437 |
| Derived table, sessions 26 and later, flagged outliers kept | 402 | 19,522 |
| Derived table, sessions 26 and later, flagged outliers dropped | 402 | 19,258 |
| Webb et al. (2025), Methods | 385 | 17,877 |
| Webb et al. (2025), Discussion | 300 | 14,060 |
<!-- /generated:foraging-published-comparison -->

The counts differ from the authors' for the following reasons.

- The latency rule is not evaluated, because availability times are not logged.
- The authors' Methods give only a minimum number of patches per session (`min_patches` is the value used here). Here the minimum is applied after the last-patch and recording-gap removals and without the latency filter, so a session counts fewer patches than a plain count of its detected stays.
- Dropping the last patch of each session (`last_patch_of_session`) is not described by the authors. It is a rule of this module.
- The sessions just before the analyzed range use a smaller reservoir threshold.
- The `data_gap_in_patch` rule and the `reward_outside_patch` rule belong to this module.
- Each session excluded as `identity_conflict` has an `Info` block that names another animal, and its parameters are byte-identical to the session of that animal with the same number while its data differ. The provenance records them:

<!-- generated:foraging-identity-conflicts -->
| Archive animal | Session | Recorded note |
|---|---|---|
| W2316 | 53 | path names W2316 session 53; Info names W2319 session 53 |
<!-- /generated:foraging-identity-conflicts -->

- The behavioral test constrains decision rules for leaving. Evolutionary claims need independent evidence.
