# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=2.2.6", "pyyaml>=6.0.3"]
# ///
# Run: uv run --frozen --no-sync python -m scripts.derive_webb_patches --raw DIR
"""Thin orchestration: raw Webb et al. (2025) session zips to a committed patch table."""

import hashlib
import json
import os
import re
import sys
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from src.synthesis.foraging_records import (
    FORMAT_VERSION,
    ExclusionRules,
    ForagingRecordError,
    SessionRecords,
    apply_exclusions,
    build_patch_table,
    load_params,
    parse_session,
    residence_quartiles,
    save_patch_table,
    task_type,
)

RAW_ENV = "WEBB_FORAGING_ROOT"
DOI = "10.5281/zenodo.15104572"
ARTICLE = "Webb et al. (2025), PLoS Comput Biol 21(4): e1012989"
LICENSE = "CC BY 4.0"
TOLERANCE_SAMPLES = 2
DEFAULT_MAX_GAP_S = 0.1
FORAGING_CONFIG = Path(__file__).resolve().parents[1] / "config/foraging.json"


def _first_analysed_session() -> int:
    """The first session of the analyzed range, read from the declared design."""
    design = cast(dict[str, object], json.loads(FORAGING_CONFIG.read_text("utf-8")))
    value = design["min_session"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("min_session in the foraging design must be an integer")
    return value


FIRST_ANALYSED_SESSION = _first_analysed_session()
PUBLISHED_COUNTS = (
    {
        "source": "Webb et al. (2025), Methods",
        "sessions": 385,
        "patches": 17877,
    },
    {
        "source": "Webb et al. (2025), Discussion",
        "sessions": 300,
        "patches": 14060,
    },
)
TABLE_NAME = "webb2025_patches.npz"
PROVENANCE_NAME = "webb2025_provenance.json"
README_NAME = "README.md"

README = f"""# Webb et al. (2025) freely moving patch-foraging records

Per-patch records derived from the freely moving mouse sessions of {ARTICLE}.
The raw recordings are in the Zenodo record [{DOI}](https://doi.org/{DOI}),
released under `{LICENSE}`. The derived files here are an adaptation of that
data, released under the same license. Credit: Webb et al. (2025).

The derivation tests leaving rules by behavior only. It carries no information
about inheritance, reproduction or fitness.

## Files

- `{TABLE_NAME}`: flat per-patch arrays, uncompressed npz. Variable-length reward
  times are stored as a flat vector with an offsets array.
- `{PROVENANCE_NAME}`: archive checksums, session and patch counts, exclusion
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
"""


@dataclass(frozen=True)
class Options:
    """Command-line settings."""

    raw: Path | None
    output_dir: Path
    force: bool
    rules: ExclusionRules
    max_gap_s: float


USAGE = (
    "usage: [--raw DIR] [--output-dir DIR] [--force] [--min-patches N] "
    "[--outlier-sd X] [--max-latency-s X] [--max-latency-fraction X] [--max-gap-s X] "
    "[--min-patches-after-filters N]"
)


def parse_args(argv: list[str]) -> Options:
    """Read flags; thresholds default to the authors' description."""
    force = "--force" in argv
    rest = [a for a in argv if a != "--force"]
    if len(rest) % 2 or any(not key.startswith("--") for key in rest[::2]):
        raise SystemExit(USAGE)
    given = dict(zip(rest[::2], rest[1::2]))
    known = {
        "--raw",
        "--output-dir",
        "--min-patches",
        "--outlier-sd",
        "--max-latency-s",
        "--max-latency-fraction",
        "--min-patches-after-filters",
        "--max-gap-s",
    }
    if not set(given) <= known:
        raise SystemExit(USAGE)
    base = ExclusionRules()
    rules = ExclusionRules(
        min_patches=int(given.get("--min-patches", base.min_patches)),
        outlier_sd=float(given.get("--outlier-sd", base.outlier_sd)),
        max_latency_s=float(given.get("--max-latency-s", base.max_latency_s)),
        max_latency_fraction=float(
            given.get("--max-latency-fraction", base.max_latency_fraction)
        ),
        min_patches_after_filters=int(
            given.get("--min-patches-after-filters", base.min_patches_after_filters)
        ),
    )
    raw = given.get("--raw", os.environ.get(RAW_ENV))
    return Options(
        None if raw is None else Path(raw),
        Path(given.get("--output-dir", "data/empirical")),
        force,
        rules,
        float(given.get("--max-gap-s", DEFAULT_MAX_GAP_S)),
    )


def digest(path: Path, name: str) -> str:
    """Hex digest of a file."""
    hasher = hashlib.new(name)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_archive(path: Path, tolerance: int, max_gap_s: float) -> list[SessionRecords]:
    """Parse every session of one animal's archive, streaming members from the zip."""
    sessions: list[SessionRecords] = []
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        for name in sorted(n for n in names if n.endswith("_params.yaml")):
            params = load_params(archive.read(name).decode("utf-8"))
            data_name = name.removesuffix("_params.yaml") + "_data.csv"
            if data_name not in names:
                raise ForagingRecordError(f"{path.name} lacks {data_name}")
            # Skip the data read for non-task sessions; parse_session records why.
            data = (
                archive.read(data_name) if task_type(params) == "Poisson Drip" else b""
            )
            found = re.fullmatch(r"(W\d+)/sess(\d+)/[^/]+_params\.yaml", name)
            if found is None or found.group(1) != path.stem:
                raise ForagingRecordError(f"{path.name} holds unexpected member {name}")
            sessions.append(
                parse_session(
                    data,
                    params,
                    tolerance_samples=tolerance,
                    max_gap_s=max_gap_s,
                    animal=found.group(1),
                    session=int(found.group(2)),
                )
            )
    return sessions


def main(argv: list[str]) -> int:
    options = parse_args(argv)
    if options.raw is None:
        print(f"give --raw DIR or set {RAW_ENV}", file=sys.stderr)
        return 2
    out = options.output_dir
    targets = [out / TABLE_NAME, out / PROVENANCE_NAME, out / README_NAME]
    existing = [t for t in targets if t.exists()]
    if existing and not options.force:
        print(f"refusing to overwrite {existing[0]}; use --force", file=sys.stderr)
        return 2
    rules = options.rules
    archives: list[dict[str, object]] = []
    sessions: list[SessionRecords] = []
    for path in sorted(options.raw.glob("W*.zip")):
        try:
            sessions.extend(read_archive(path, TOLERANCE_SAMPLES, options.max_gap_s))
        except zipfile.BadZipFile as error:
            archives.append(
                {
                    "file": path.name,
                    "status": f"unreadable: {error}",
                    "size_bytes": path.stat().st_size,
                }
            )
            print(f"absent (not a readable zip): {path.name}", file=sys.stderr)
            continue
        archives.append(
            {
                "file": path.name,
                "status": "read",
                "size_bytes": path.stat().st_size,
                "md5": digest(path, "md5"),
            }
        )
    if not sessions:
        print("no readable archives", file=sys.stderr)
        return 1
    result = apply_exclusions(sessions, rules)
    kept_from = {
        (o.animal, o.session): o.kept_patches
        for o in result.outcomes
        if o.status == "kept" and o.session >= FIRST_ANALYSED_SESSION
    }
    flagged_from = sum(
        1
        for p in result.kept
        if p.residence_outlier and p.session >= FIRST_ANALYSED_SESSION
    )
    diagnostics = [d for s in sessions if (d := s.diagnostics) is not None]
    table = build_patch_table(result.kept)
    out.mkdir(parents=True, exist_ok=True)
    save_patch_table(table, out / TABLE_NAME)
    source = Path(__file__).resolve().parents[1] / "src/synthesis/foraging_records.py"
    by_id = {(s.animal, s.session): s for s in sessions}
    provenance: dict[str, object] = {
        "article": ARTICLE,
        "record_doi": DOI,
        "license": LICENSE,
        "scope": "behavioral test of leaving rules only",
        "format_version": FORMAT_VERSION,
        "archives": archives,
        "sessions_listed": len(sessions),
        "patches_detected": sum(len(s.patches) for s in sessions),
        "patches_kept": len(result.kept),
        "exclusions": {k: asdict(v) for k, v in result.counts.items()},
        "residence_outlier_tails": {
            "short": result.outliers_short,
            "long": result.outliers_long,
        },
        "tolerance_samples_effect": {
            "entry_pokes_in_tolerance_strip": sum(
                d.entry_tolerance_pokes for d in diagnostics
            ),
            "grace_gaps_in_tolerance_strip": sum(
                d.grace_tolerance_gaps for d in diagnostics
            ),
        },
        "authors_comparison": {
            "first_session": FIRST_ANALYSED_SESSION,
            "table_sessions": sum(1 for o in result.outcomes if o.status == "kept"),
            "table_patches": len(result.kept),
            "from_first_session": {
                "sessions": len(kept_from),
                "patches_outliers_flagged": sum(kept_from.values()),
                "patches_outliers_dropped": sum(kept_from.values()) - flagged_from,
            },
            "published": list(PUBLISHED_COUNTS),
        },
        "latency_rule_evaluated": result.latency_rule_evaluated,
        "rules": asdict(rules),
        "parse": {
            "tolerance_samples": TOLERANCE_SAMPLES,
            "max_gap_s": options.max_gap_s,
        },
        "parser_sha256": digest(source, "sha256"),
        "table_sha256": digest(out / TABLE_NAME, "sha256"),
        "environments": residence_quartiles(table),
        "sessions": [
            {
                **asdict(o),
                "task_type": by_id[(o.animal, o.session)].task_type,
                "identity_note": by_id[(o.animal, o.session)].identity_note,
                "diagnostics": (
                    None
                    if (d := by_id[(o.animal, o.session)].diagnostics) is None
                    else asdict(d)
                ),
            }
            for o in result.outcomes
        ],
    }
    _ = (out / PROVENANCE_NAME).write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _ = (out / README_NAME).write_text(README, encoding="utf-8")
    for target in targets:
        print(target)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
