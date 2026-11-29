# Webb et al. (2025) freely moving patch-foraging records

Per-patch records derived from the freely moving mouse sessions of Webb et al. (2025), PLoS Comput Biol 21(4): e1012989.
The raw recordings are in the Zenodo record [10.5281/zenodo.15104572](https://doi.org/10.5281/zenodo.15104572),
released under `CC BY 4.0`. The derived files here are an adaptation of that
data, released under the same license. Credit: Webb et al. (2025).

The derivation tests leaving rules by behavior only. It carries no information
about inheritance, reproduction or fitness.

## Files

- `webb2025_patches.npz`: flat per-patch arrays, uncompressed npz. Variable-length reward
  times are stored as a flat vector with an offsets array.
- `webb2025_provenance.json`: archive checksums, session and patch counts, exclusion
  counts by reason, the tails of the flagged residence outliers, the entry and
  grace tolerance counts, counts for the sessions of the analyzed range beside the
  authors' published counts, the thresholds used, per-session outcomes, residence
  quartiles per environment and the `SHA-256` of the parser source and of the table.

Regenerate with `python -m scripts.derive_webb_patches --raw DIR --force`. Read
with `synthesis.foraging_records.load_patch_table`.

## Columns

Times are seconds from the first valid sample of the session. Rows are ordered by
animal, session and patch ordinal.

| Column | Meaning |
|--------|---------|
| `animal_code`, `session`, `port`, `ordinal` | Animal index into the legend, session number, port, patch index within the session counted from the first patch (gaps mark removed patches) |
| `entry_time_s`, `exit_time_s` | Poke onset and final unpoke of the stay |
| `entry_delay_s` | Entry delay read from the session state machine; the reward process starts at `entry_time_s + entry_delay_s` |
| `travel_time_s` | Previous exit to this poke onset in the same session; NaN for the first patch and across a data gap |
| `residence_outlier` | True for a patch the residence-outlier rule flags: the common logarithm of the reward-clock residence lies more than the configured threshold (`ExclusionRules.outlier_sd`, in population standard deviations) from the mean within animal, track and port environment, pooled over all sessions. Flagged patches stay in the table |
| `track_m` | Track length from the session note |
| `environment_id` | Index into the legend environments: the track length with the reward parameters of this patch's port |
| `decay_tau_s`, `initial_rate_per_s`, `drip_volume_ul`, `reward_volume_ul` | Parameters of this patch's port: decay constant, initial event rate, drip volume, reservoir threshold |
| `reward_offsets`, `reward_times_s` | Reward pump onsets of patch `i` are `reward_times_s[reward_offsets[i]:reward_offsets[i+1]]`, seconds after poke onset |
| `legend_json` | `UTF-8` JSON bytes: animals, environments, format version |
