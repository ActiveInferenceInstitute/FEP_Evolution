"""Run the patch-foraging comparison, retain it and register its manuscript values.

The study fits five leaving rules to the committed patch table derived from the
freely moving mouse records of Webb et al. (2025) and compares them by held-out
decisions. It is a behavioral comparison of a leaving rule. It carries no
inheritance, reproduction or fitness content, and the cue-dependent and
belief-state rules are simple hazard models, not the discrete controller of the
population studies.

Every manuscript value is read back from the retained summary and the
provenance of the table. The winner, the runner-up and the weakest rule are
derived from the scores, so prose built on these values stays correct whichever
rule predicts best.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final, cast

import numpy as np

from .foraging_models import (
    RULE_LABELS,
    RULES,
    ForagingConfig,
    ForagingModelResults,
    evaluate_foraging_models,
    load_foraging_config,
)
from .foraging_records import PatchTable, load_patch_table
from .manuscript import ManuscriptValue
from .probability import FloatArray

TABLE: Final = "data/empirical/webb2025_patches.npz"
PROVENANCE: Final = "data/empirical/webb2025_provenance.json"
CONFIG: Final = "config/foraging.json"
SOURCE: Final = "foraging-study.json"
ARRAYS: Final = "foraging-study.npz"
SCOPE: Final = "behavioral comparison of leaving rules on public records"
STUDY: Final = "patch_foraging_leaving_rules"
SCHEMA_VERSION: Final = 1
WITHIN: Final = "kfold_within_animal"
ACROSS: Final = "leave_one_animal_out"
SEPARATION: Final = 2.0
"""A rule is separated from the best rule above this many paired standard errors."""
MIN_BIN_DECISIONS: Final = 1000.0
"""Fewest decisions a calibration bin holds before it is read as a top bin."""
HIGH_FORECAST: Final = 0.15
"""Predicted leave probability from which a calibration bin counts as high."""
LONGEST_FRACTION: Final = 0.25
"""Share of environments, longest observed median first, read as long stays."""
PARSER: Final = "src/synthesis/foraging_records.py"
RESULTS_HEADER: Final = "| Rule | Log loss | Excess over best (SE) | Brier | Excess, across animals (SE) | Calibration error | Median-stay error (s) |"
RESULTS_SEPARATOR: Final = "|:--------------------------|--------------:|---------------------:|-----------:|---------------------:|---------------:|---------------:|"
RECOVERY_SEPARATOR: Final = "|:-------------------------|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|"
SENSITIVITY_HEADER: Final = "| Analysis | Decisions | Best rule | Animals won | Runner-up excess (paired SE) | Runner-up sign-test p over animals |"
SENSITIVITY_SEPARATOR: Final = "|:----------------------------|----------:|:--------------------------|----------:|--------------------:|--------------------:|"
RECOVERY_COLUMNS: Final = {
    "N": "Constant",
    "T": "Elapsed",
    "H": "Last reward",
    "C": "Cue",
    "B": "Belief",
}
"""Single-word column heads for the recovery table, in rule order."""
MEDIAN: Final = "simulated_median_check"
SENSITIVITY: Final = "sensitivity"
CHAINED: Final = "forward_chaining"
KEPT: Final = "residence_outliers_kept"
EARLY: Final = "early_sessions_included"
GRID: Final = "belief_prior_grid"
RESOLUTION: Final = "belief_resolution"
CONJUGATE: Final = "belief_conjugate"
BELIEF: Final = "belief"
POSITION: Final = {rule: index for index, rule in enumerate(RULES)}
_ORDINALS: Final = ("first", "second", "third", "fourth", "fifth")
_EXCLUSIONS: Final = (
    "not_poisson_drip",
    "identity_conflict",
    "no_patches_detected",
    "reward_outside_patch",
    "last_patch_of_session",
    "data_gap_in_patch",
    "too_few_patches",
    "long_reward_latency_patch",
    "long_reward_latency_session",
    "residence_outlier",
    "too_few_patches_after_filters",
)
_PROVENANCE_KEYS: Final = (
    "article",
    "parser_sha256",
    "record_doi",
    "license",
    "scope",
    "table_sha256",
    "sessions_listed",
    "patches_detected",
    "patches_kept",
    "latency_rule_evaluated",
    "exclusions",
    "rules",
    "parse",
    "residence_outlier_tails",
    "tolerance_samples_effect",
    "authors_comparison",
)


class ForagingReportError(ValueError):
    """The study summary or its provenance does not have the retained shape."""


@dataclass(frozen=True, eq=False)
class ForagingStudy:
    """Held-out results together with the provenance of the table they used."""

    results: ForagingModelResults
    data: Mapping[str, object]


# ---------------------------------------------------------------------------
# Running and retaining the study.
# ---------------------------------------------------------------------------


def load_provenance(root: Path) -> Mapping[str, object]:
    """Read the derivation record and require that it describes table and parser.

    The record binds the table by digest and the parser source that derived it.
    A parser that has changed since the derivation no longer explains the table,
    so the study refuses it. The excerpt also carries the smallest session number
    of the table, which no other record states.
    """
    document = cast(object, json.loads((root / PROVENANCE).read_text(encoding="utf-8")))
    if not isinstance(document, dict):
        raise ForagingReportError("provenance must be a mapping")
    provenance = cast(Mapping[str, object], document)
    recorded = provenance.get("table_sha256")
    actual = sha256((root / TABLE).read_bytes()).hexdigest()
    if recorded != actual:
        raise ForagingReportError("provenance does not describe the patch table")
    parser = sha256((root / PARSER).read_bytes()).hexdigest()
    if provenance.get("parser_sha256") != parser:
        raise ForagingReportError(
            "provenance was derived by a different parser than the current one"
        )
    excerpt = {key: _node(provenance, key) for key in _PROVENANCE_KEYS}
    excerpt["table_first_session"] = int(load_patch_table(root / TABLE).session.min())
    return excerpt


def evaluate_table(
    table: PatchTable, provenance: Mapping[str, object], config: ForagingConfig
) -> ForagingStudy:
    """Compare the rules on one table and keep its provenance excerpt."""
    return ForagingStudy(evaluate_foraging_models(table, config), provenance)


def run_foraging_study(
    root: Path, config: ForagingConfig | None = None
) -> ForagingStudy:
    """Evaluate the committed table under the committed design."""
    provenance = load_provenance(root)
    design = load_foraging_config(root / CONFIG) if config is None else config
    return evaluate_table(load_patch_table(root / TABLE), provenance, design)


def save_foraging_study(study: ForagingStudy, output: Path) -> None:
    """Write the arrays and a summary that binds them by digest."""
    arrays = output / ARRAYS
    study.results.save(arrays)
    document = {
        "schema_version": SCHEMA_VERSION,
        "study": STUDY,
        "scope": SCOPE,
        "data": dict(study.data),
        "summary": dict(study.results.summary),
        "arrays_sha256": sha256(arrays.read_bytes()).hexdigest(),
    }
    _ = (output / SOURCE).write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


# ---------------------------------------------------------------------------
# Reading the retained summary.
# ---------------------------------------------------------------------------


def _node(root: object, *path: str) -> object:
    node = root
    for key in path:
        if not isinstance(node, Mapping):
            raise ForagingReportError("study record lacks " + ".".join(path))
        mapping = cast(Mapping[str, object], node)
        if key not in mapping:
            raise ForagingReportError("study record lacks " + ".".join(path))
        node = mapping[key]
    return node


def _scalar(root: object, *path: str) -> float:
    value = _node(root, *path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ForagingReportError(
            "study record entry is not numeric: " + ".".join(path)
        )
    result = float(value)
    if not math.isfinite(result):
        raise ForagingReportError("study record entry is not finite: " + ".".join(path))
    return result


def _count(root: object, *path: str) -> int:
    value = _node(root, *path)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ForagingReportError(
            "study record entry is not a count: " + ".".join(path)
        )
    return value


def _text(root: object, *path: str) -> str:
    value = _node(root, *path)
    if not isinstance(value, str):
        raise ForagingReportError("study record entry is not text: " + ".".join(path))
    return value


def _optional_scalar(root: object, *path: str) -> float | None:
    """A finite number, or None where the record holds null (the best rule)."""
    if _node(root, *path) is None:
        return None
    return _scalar(root, *path)


def _optional_count(root: object, *path: str) -> int | None:
    if _node(root, *path) is None:
        return None
    return _count(root, *path)


def _flag(root: object, *path: str) -> bool:
    value = _node(root, *path)
    if not isinstance(value, bool):
        raise ForagingReportError(
            "study record entry is not boolean: " + ".".join(path)
        )
    return value


def _items(root: object, *path: str) -> list[object]:
    value = _node(root, *path)
    if not isinstance(value, list):
        raise ForagingReportError("study record entry is not a list: " + ".".join(path))
    return cast(list[object], value)


def _entry(item: object, where: str) -> float:
    if item is None:
        return math.nan
    if isinstance(item, bool) or not isinstance(item, (int, float)):
        raise ForagingReportError("study record entry is not numeric: " + where)
    return float(item)


def _series(root: object, *path: str) -> FloatArray:
    items = _items(root, *path)
    values: FloatArray = np.array(
        [_entry(item, ".".join(path)) for item in items], dtype=np.float64
    )
    return values


def _matrix(root: object, *path: str) -> FloatArray:
    rows = [_entry_row(row, ".".join(path)) for row in _items(root, *path)]
    matrix: FloatArray = np.array(rows, dtype=np.float64)
    return matrix


def _entry_row(row: object, where: str) -> list[float]:
    if not isinstance(row, list):
        raise ForagingReportError("study record entry is not a matrix: " + where)
    return [_entry(item, where) for item in cast(list[object], row)]


@dataclass(frozen=True, eq=False)
class RuleScore:
    """Held-out score of one rule under one design."""

    log_loss: float
    excess: float
    standard_error: float
    brier: float
    by_animal: FloatArray
    counts: FloatArray
    predicted: FloatArray
    observed: FloatArray
    best_lower: int | None
    rule_lower: int | None
    tied: int | None
    sign_p: float | None
    animal_se: float | None

    @property
    def ratio(self) -> float:
        """Excess over the best rule in paired standard errors; zero for the best."""
        return self.excess / self.standard_error if self.standard_error > 0 else 0.0


def design_scores(summary: object, design: str) -> dict[str, RuleScore]:
    """Scores of every rule in one held-out design, checked against its winner."""
    scores: dict[str, RuleScore] = {}
    for rule in RULES:
        scores[rule] = RuleScore(
            log_loss=_scalar(summary, design, "rules", rule, "log_loss"),
            excess=_scalar(summary, design, "rules", rule, "log_loss_minus_best"),
            standard_error=_scalar(
                summary, design, "rules", rule, "standard_error_vs_best"
            ),
            brier=_scalar(summary, design, "rules", rule, "brier"),
            by_animal=_series(summary, design, "rules", rule, "animal_log_loss"),
            counts=_series(summary, design, "rules", rule, "calibration", "counts"),
            predicted=_series(
                summary, design, "rules", rule, "calibration", "predicted"
            ),
            observed=_series(summary, design, "rules", rule, "calibration", "observed"),
            best_lower=_optional_count(
                summary, design, "rules", rule, "best_lower_animals"
            ),
            rule_lower=_optional_count(
                summary, design, "rules", rule, "rule_lower_animals"
            ),
            tied=_optional_count(summary, design, "rules", rule, "tied_animals"),
            sign_p=_optional_scalar(summary, design, "rules", rule, "sign_test_p"),
            animal_se=_optional_scalar(
                summary, design, "rules", rule, "animal_standard_error_vs_best"
            ),
        )
    best = ranking(scores)[0]
    if _text(summary, design, "best_rule") != best:
        raise ForagingReportError("recorded winner differs from the scores: " + design)
    if any(
        abs(score.excess - (score.log_loss - scores[best].log_loss)) > 1e-9
        for score in scores.values()
    ):
        raise ForagingReportError("recorded excess differs from the scores: " + design)
    return scores


def ranking(scores: Mapping[str, RuleScore]) -> list[str]:
    """Rules from lowest to highest loss; ties keep the declared rule order."""
    return sorted(RULES, key=lambda rule: scores[rule].log_loss)


def populated_bins(score: RuleScore) -> int:
    """Number of calibration bins that hold decisions."""
    return int(np.count_nonzero(score.counts > 0))


def top_bin(score: RuleScore) -> tuple[float, float]:
    """Predicted and observed rate in the highest bin with enough decisions."""
    for index in range(score.counts.size - 1, -1, -1):
        if score.counts.item(index) >= MIN_BIN_DECISIONS:
            return score.predicted.item(index), score.observed.item(index)
    raise ForagingReportError("no calibration bin holds enough decisions")


def simulated_medians(summary: object) -> tuple[FloatArray, dict[str, FloatArray]]:
    """Observed median stay per environment and the extended-simulation medians."""
    observed = _series(summary, MEDIAN, "observed_median_s")
    predicted = {
        rule: _series(summary, MEDIAN, "extended", "median_s", rule) for rule in RULES
    }
    return observed, predicted


# ---------------------------------------------------------------------------
# Manuscript values.
# ---------------------------------------------------------------------------


def _loss(value: float) -> str:
    return f"{value:.5f}"


def _with_error(score: RuleScore, best: bool) -> str:
    if best:
        return "best"
    return f"{_loss(score.excess)} ({_loss(score.standard_error)})"


def _plain(name: str) -> str:
    return name.replace("_", " ")


def _join(texts: list[str]) -> str:
    """Names joined as `a`, `a and b` or `a, b and c`."""
    if len(texts) == 0:
        raise ForagingReportError("a list of names cannot be empty")
    return ", ".join(texts[:-1]) + " and " + texts[-1] if len(texts) > 1 else texts[0]


def _number_list(values: list[object], where: str) -> str:
    return _join([f"{_entry(value, where):g}" for value in values])


def _ties(values: list[float], best: float) -> list[int]:
    """Positions whose value equals `best`, up to rounding of the arithmetic."""
    return [i for i, value in enumerate(values) if math.isclose(value, best)]


def _results_table(
    within: Mapping[str, RuleScore],
    across: Mapping[str, RuleScore],
    calibration: Mapping[str, float],
    errors: Mapping[str, float],
) -> str:
    best_within, best_across = ranking(within)[0], ranking(across)[0]
    rows = [RESULTS_HEADER, RESULTS_SEPARATOR]
    for rule in RULES:
        cells = (
            RULE_LABELS[rule],
            _loss(within[rule].log_loss),
            _with_error(within[rule], rule == best_within),
            _loss(within[rule].brier),
            _with_error(across[rule], rule == best_across),
            f"{calibration[rule]:.4f}",
            f"{errors[rule]:.2f}",
        )
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _recovery_table(confusion: FloatArray, ranges: Mapping[str, str]) -> str:
    header = " | ".join(RECOVERY_COLUMNS[rule] for rule in RULES)
    rows = [
        f"| Generating rule | {header} | Share correct | Range |",
        RECOVERY_SEPARATOR,
    ]
    totals: FloatArray = confusion.sum(axis=1)
    for g, rule in enumerate(RULES):
        total = totals.item(g)
        cells = " | ".join(f"{confusion.item(g, c):.0f}" for c in range(len(RULES)))
        share = f"{confusion.item(g, g) / total:.2f}"
        rows.append(f"| {RULE_LABELS[rule]} | {cells} | {share} | {ranges[rule]} |")
    return "\n".join(rows)


class _Adder:
    """Collect registry values and refuse a repeated key."""

    def __init__(self) -> None:
        self.values: list[ManuscriptValue] = []
        self._keys: set[str] = set()

    def __call__(self, key: str, rendered: str) -> None:
        if key in self._keys:
            raise ForagingReportError("repeated manuscript value: " + key)
        self._keys.add(key)
        self.values.append(ManuscriptValue(key, rendered, SOURCE))


def _in_all_or(count: int, total: int, unit: str, noun: str) -> str:
    """Word a count out of a total; a saturated count says "every" instead."""
    return f"every {unit}" if count == total else f"{count} of {total} {noun}"


def _lower_phrase(lowest: int, ties: int, animals: int) -> str:
    """Animals in which the best rule scores lower, and the ties, worded to fit."""
    where = (
        f"in all {animals} animals"
        if lowest == animals
        else f"in at least {lowest} of {animals} animals"
    )
    if ties == 0:
        return where + ", with no ties"
    noun = "tie" if ties == 1 else "ties"
    return f"{where}, with at most {ties} {noun}"


def _rules_phrase(count: int, others: int) -> str:
    """The number of the other rules that meet a criterion, worded to fit."""
    if count == others:
        return f"each of the {others} other rules"
    if count == 0:
        return f"none of the {others} other rules"
    return f"{count} of the {others} other rules"


def _required[T](value: T | None, what: str) -> T:
    if value is None:
        raise ForagingReportError("study record lacks animal-level evidence: " + what)
    return value


def _comparison_values(
    prefix: str,
    design: str,
    summary: object,
    scores: Mapping[str, RuleScore],
    add: _Adder,
) -> list[str]:
    """Per-rule and winner values of one held-out design; returns the order."""
    order = ranking(scores)
    best, runner, weakest = order[0], order[1], order[-1]
    for rule in RULES:
        score = scores[rule]
        key = f"foraging.{prefix}.{rule}."
        add(key + "log_loss", _loss(score.log_loss))
        add(key + "excess", _loss(score.excess))
        add(key + "se", _loss(score.standard_error))
        add(key + "ratio", f"{score.ratio:.1f}")
        add(key + "brier", _loss(score.brier))
    key = f"foraging.{prefix}."
    add(key + "best.label", RULE_LABELS[best])
    add(key + "best.log_loss", _loss(scores[best].log_loss))
    add(key + "best.brier", _loss(scores[best].brier))
    wins = _count(summary, design, "animal_winner_counts", best)
    animals = _count(summary, "data", "animals")
    add(key + "best.animals", str(wins))
    add(key + "best.animals_phrase", _in_all_or(wins, animals, "animal", "animals"))
    add(key + "runner_up.label", RULE_LABELS[runner])
    add(key + "runner_up.excess", _loss(scores[runner].excess))
    add(key + "runner_up.se", _loss(scores[runner].standard_error))
    add(key + "runner_up.ratio", f"{scores[runner].ratio:.1f}")
    add(key + "weakest.label", RULE_LABELS[weakest])
    add(key + "weakest.excess", _loss(scores[weakest].excess))
    add(key + "weakest.ratio", f"{scores[weakest].ratio:.1f}")
    separated = sum(1 for rule in order[1:] if scores[rule].ratio > SEPARATION)
    add(key + "separated", str(separated))
    add(key + "separated_phrase", _rules_phrase(separated, len(RULES) - 1))
    others = order[1:]
    lowest = min(_required(scores[r].best_lower, r) for r in others)
    tied = max(_required(scores[r].tied, r) for r in others)
    add(key + "animals.best_lower_min", str(lowest))
    add(key + "animals.tied_max", str(tied))
    add(key + "animals.lower_phrase", _lower_phrase(lowest, tied, animals))
    add(
        key + "sign_p.max",
        f"{max(_required(scores[r].sign_p, r) for r in others):.4f}",
    )
    add(key + "runner_up.best_lower", str(_required(scores[runner].best_lower, runner)))
    add(key + "runner_up.sign_p", f"{_required(scores[runner].sign_p, runner):.4f}")
    add(key + "runner_up.animal_se", _loss(_required(scores[runner].animal_se, runner)))
    add(
        key + "weakest.animal_se",
        _loss(_required(scores[weakest].animal_se, weakest)),
    )
    return order


def foraging_values(study: ForagingStudy) -> tuple[ManuscriptValue, ...]:
    """Registry values for the patch-foraging comparison and its tables."""
    summary = study.results.summary
    data = study.data
    add = _Adder()
    _data_values(summary, data, add)
    within = design_scores(summary, WITHIN)
    across = design_scores(summary, ACROSS)
    order = _comparison_values("within", WITHIN, summary, within, add)
    _ = _comparison_values("across", ACROSS, summary, across, add)
    add("foraging.rules.count", str(_count(summary, "counts", "rules")))
    add("foraging.rules.others", str(len(RULES) - 1))
    for rule in RULES:
        add(f"foraging.rule.{rule}.label", RULE_LABELS[rule])
    add("foraging.separation", f"{SEPARATION:g}")
    animals = _count(summary, "data", "animals")
    add("foraging.sign_test.floor", f"{2 / 2**animals:.4f}")
    calibration = _calibration_values(summary, within, order[0], add)
    _high_forecast_values(within, add)
    errors = _median_values(summary, order[0], add)
    _long_stay_values(summary, add)
    _fit_values(summary, add)
    _belief_values(summary, add)
    sensitivity = _sensitivity_values(summary, add)
    _early_session_value(summary, data, add)
    confusion, ranges = _recovery_values(summary, order[0], add)
    add("foraging.table", _results_table(within, across, calibration, errors))
    add("foraging.sensitivity.table", sensitivity)
    add("foraging.recovery.table", _recovery_table(confusion, ranges))
    return tuple(add.values)


def _belief_values(summary: object, add: _Adder) -> None:
    """Design, discretization error and native audit plan of the authored belief."""
    key = "foraging.belief."
    add(key + "file", _text(summary, BELIEF, "file"))
    add(key + "levels", str(_count(summary, BELIEF, "levels")))
    add(key + "classes", str(_count(summary, BELIEF, "count_classes")))
    add(key + "rate_low", f"{_scalar(summary, BELIEF, 'rate_low_per_s'):g}")
    add(key + "rate_high", f"{_scalar(summary, BELIEF, 'rate_high_per_s'):g}")
    add(key + "overflow", str(_count(summary, BELIEF, "count_classes") - 1))
    add(key + "max_bin_count", str(_count(summary, BELIEF, "max_bin_count")))
    add(key + "top_mass_limit", _scientific(_scalar(summary, BELIEF, "top_mass_limit")))
    add(key + "inference_path", _text(summary, BELIEF, "inference_path"))
    add(
        key + "study_native_calls",
        str(_count(summary, BELIEF, "native_calls_in_study")),
    )
    error = ("discretization",)
    add(
        key + "error.worst_abs",
        _scientific(_scalar(summary, BELIEF, *error, "worst_abs_per_s")),
    )
    add(
        key + "error.worst_rel",
        _scientific(_scalar(summary, BELIEF, *error, "worst_relative")),
    )
    add(
        key + "error.typical_rel",
        _scientific(_scalar(summary, BELIEF, *error, "typical_relative")),
    )
    add(
        key + "error.logit_shift",
        _scientific(_scalar(summary, BELIEF, *error, "worst_logit_shift_at_fit")),
    )
    audit = ("native_audit",)
    add(
        key + "audit.stays_per_animal",
        str(_count(summary, BELIEF, *audit, "stays_per_animal")),
    )
    add(key + "audit.stays", str(_count(summary, BELIEF, *audit, "stays")))
    add(key + "audit.decisions", str(_count(summary, BELIEF, *audit, "decisions")))
    add(
        key + "audit.native_calls", str(_count(summary, BELIEF, *audit, "native_calls"))
    )
    add(
        key + "audit.decay_constants",
        _number_list(
            _items(summary, BELIEF, *audit, "decay_constants_s"), "decay_constants_s"
        ),
    )
    add(key + "audit.tolerance", f"{_scalar(summary, BELIEF, *audit, 'tolerance'):.0e}")


def _published(data: Mapping[str, object], where: str) -> tuple[int, int]:
    for item in _items(data, "authors_comparison", "published"):
        if where in _text(item, "source"):
            return _count(item, "sessions"), _count(item, "patches")
    raise ForagingReportError("authors comparison lacks the published " + where)


def _data_values(summary: object, data: Mapping[str, object], add: _Adder) -> None:
    per_animal = _items(summary, "data", "sessions_per_animal")
    for key in ("animals", "sessions", "patches", "decisions", "min_session"):
        add("foraging." + key, str(_count(summary, "data", key)))
    add("foraging.max_session", str(_count(summary, "data", "max_session")))
    add(
        "foraging.leave_fraction",
        f"{_scalar(summary, 'data', 'decision_leave_fraction'):.4f}",
    )
    sessions = [_entry(item, "sessions_per_animal") for item in per_animal]
    add("foraging.sessions_per_animal.min", f"{min(sessions):.0f}")
    add("foraging.sessions_per_animal.max", f"{max(sessions):.0f}")
    add("foraging.cue_lag_bins", str(_count(summary, "counts", "cue_lag_bins")))
    add("foraging.license", _text(data, "license"))
    add("foraging.record_doi", _text(data, "record_doi"))
    add("foraging.sessions_listed", str(_count(data, "sessions_listed")))
    add("foraging.patches_detected", str(_count(data, "patches_detected")))
    add("foraging.patches_kept", str(_count(data, "patches_kept")))
    latency = _node(data, "latency_rule_evaluated")
    if not isinstance(latency, bool):
        raise ForagingReportError("latency flag must be boolean")
    add("foraging.latency_rule", "is applied" if latency else "is not applied")
    for reason in _EXCLUSIONS:
        for unit in ("patches", "sessions"):
            add(
                f"foraging.excluded.{reason}.{unit}",
                str(_count(data, "exclusions", reason, unit)),
            )
    for key in ("min_patches", "min_patches_after_filters"):
        add("foraging.threshold." + key, str(_count(data, "rules", key)))
    add("foraging.threshold.outlier_sd", f"{_scalar(data, 'rules', 'outlier_sd'):g}")
    add("foraging.threshold.max_gap_s", f"{_scalar(data, 'parse', 'max_gap_s'):g}")
    add(
        "foraging.threshold.max_latency_s",
        f"{_scalar(data, 'rules', 'max_latency_s'):g}",
    )
    short = _count(data, "residence_outlier_tails", "short")
    long = _count(data, "residence_outlier_tails", "long")
    flagged = _count(summary, "counts", "residence_outliers_flagged_in_table")
    if short + long != flagged:
        raise ForagingReportError("outlier tails differ from the flagged patches")
    add("foraging.outliers.short", str(short))
    add("foraging.outliers.long", str(long))
    add("foraging.outliers.flagged", str(flagged))
    add(
        "foraging.outliers.dropped",
        str(_count(summary, "counts", "residence_outliers_dropped")),
    )
    add("foraging.tolerance.samples", str(_count(data, "parse", "tolerance_samples")))
    for key in ("entry_pokes_in_tolerance_strip", "grace_gaps_in_tolerance_strip"):
        add(
            "foraging.tolerance." + key,
            str(_count(data, "tolerance_samples_effect", key)),
        )
    comparison = ("authors_comparison", "from_first_session")
    add(
        "foraging.authors.first_session",
        str(_count(data, "authors_comparison", "first_session")),
    )
    add(
        "foraging.authors.table_sessions",
        str(_count(data, "authors_comparison", "table_sessions")),
    )
    add(
        "foraging.authors.table_patches",
        str(_count(data, "authors_comparison", "table_patches")),
    )
    for key in ("sessions", "patches_outliers_flagged", "patches_outliers_dropped"):
        add("foraging.authors.from_first." + key, str(_count(data, *comparison, key)))
    for name, where in (("methods", "Methods"), ("discussion", "Discussion")):
        published_sessions, published_patches = _published(data, where)
        add(f"foraging.authors.{name}.sessions", str(published_sessions))
        add(f"foraging.authors.{name}.patches", str(published_patches))
    config = _node(summary, "config")
    first = _count(data, "authors_comparison", "first_session")
    if first != _count(config, "min_session"):
        raise ForagingReportError(
            "the provenance compares from a different first session than the design"
        )
    for key in (
        "bin_width_s",
        "ridge",
        "precision_scale",
        "prior_shape",
        "prior_rate_s",
        "median_check_extension_s",
        "degenerate_parameter",
    ):
        add("foraging.config." + key, f"{_scalar(config, key):g}")
    for key in (
        "folds",
        "recovery_replicates",
        "median_check_replicates",
        "seed",
        "retry_starts",
        "sensitivity_min_session",
    ):
        add("foraging.config." + key, str(_count(config, key)))
    add(
        "foraging.config.tau_starts",
        _number_list(_items(config, "tau_starts_s"), "tau_starts_s"),
    )
    bounds = _items(config, "tau_bounds_s")
    add("foraging.config.tau_low", f"{_entry(bounds[0], 'tau_bounds_s'):g}")
    add("foraging.config.tau_high", f"{_entry(bounds[1], 'tau_bounds_s'):g}")
    add(
        "foraging.config.calibration_bins",
        str(len(_items(config, "calibration_edges")) - 1),
    )
    add("foraging.config.min_bin_decisions", f"{MIN_BIN_DECISIONS:.0f}")


def _calibration_values(
    summary: object,
    within: Mapping[str, RuleScore],
    winner: str,
    add: _Adder,
) -> dict[str, float]:
    block = _node(summary, WITHIN, "calibration_summary")
    errors = {rule: _scalar(block, "error", rule) for rule in RULES}
    varies = {rule: _flag(block, "varies_within_fit", rule) for rule in RULES}
    graded = sorted((rule for rule in RULES if varies[rule]), key=lambda r: errors[r])
    if len(graded) < 2:
        raise ForagingReportError("calibration needs two rules with varying forecasts")
    best, weakest = graded[0], graded[-1]
    if _text(block, "least_calibrated_varying_rule") != weakest:
        raise ForagingReportError("recorded least calibrated rule differs from errors")
    winner_is_least = _flag(block, "best_rule_is_least_calibrated_varying")
    if winner_is_least != (winner == weakest):
        raise ForagingReportError("recorded calibration flag differs from errors")
    for rule in RULES:
        add(f"foraging.calibration.{rule}.error", f"{errors[rule]:.4f}")
        add(f"foraging.calibration.{rule}.bins", str(populated_bins(within[rule])))
    add("foraging.calibration.best.label", RULE_LABELS[best])
    add("foraging.calibration.best.error", f"{errors[best]:.4f}")
    add("foraging.calibration.weakest.label", RULE_LABELS[weakest])
    add("foraging.calibration.weakest.error", f"{errors[weakest]:.4f}")
    for name, rule in (("winner", winner), ("weakest", weakest)):
        predicted, observed = top_bin(within[rule])
        add(f"foraging.calibration.{name}.top_predicted", f"{predicted:.3f}")
        add(f"foraging.calibration.{name}.top_observed", f"{observed:.3f}")
    add("foraging.calibration.winner.least", "is" if winner_is_least else "is not")
    add(
        "foraging.calibration.constant.error",
        f"{_scalar(block, 'constant_rule_error'):.6f}",
    )
    add(
        "foraging.calibration.constant.zero",
        "is" if _flag(block, "constant_rule_error_exactly_zero") else "is not",
    )
    add(
        "foraging.calibration.constant.forecasts",
        str(_count(block, "distinct_forecasts", "N")),
    )
    add("foraging.calibration.varying", str(len(graded)))
    _calibration_reading(within, errors, graded, winner, add)
    return errors


def _calibration_reading(
    within: Mapping[str, RuleScore],
    errors: Mapping[str, float],
    graded: list[str],
    winner: str,
    add: _Adder,
) -> None:
    """Rank and resolution of the best-scoring rule among the varying rules.

    The prose built on these values reads a low calibration error of the best
    calibrated rule as low resolution, and the best-scoring rule's top bin as a
    direction of error. It refuses a record for which either reading would be false.
    """
    best = graded[0]
    if winner not in graded:
        raise ForagingReportError("the best-scoring rule has constant forecasts")
    if winner == best:
        raise ForagingReportError("the best-scoring rule is also the best calibrated")
    if errors[best] <= 0.0:
        raise ForagingReportError("the best calibrated rule has no calibration error")
    best_bins, winner_bins = (
        populated_bins(within[best]),
        populated_bins(within[winner]),
    )
    if best_bins >= winner_bins:
        raise ForagingReportError(
            "the best calibrated rule does not have the coarser forecasts"
        )
    add("foraging.calibration.winner.rank", _ORDINALS[graded.index(winner)])
    add("foraging.calibration.winner.error", f"{errors[winner]:.4f}")
    add("foraging.calibration.winner.over_best", f"{errors[winner] / errors[best]:.1f}")
    add("foraging.calibration.best.bins", str(best_bins))
    add("foraging.calibration.winner.bins", str(winner_bins))
    for name, rule in (("winner", winner), ("weakest", graded[-1])):
        predicted, observed = top_bin(within[rule])
        if predicted == observed:
            raise ForagingReportError("the top bin is exactly calibrated: " + rule)
        direction = "overpredicts" if predicted > observed else "underpredicts"
        add(f"foraging.calibration.{name}.top_direction", direction)


def _early_session_value(
    summary: object, data: Mapping[str, object], add: _Adder
) -> None:
    """The smallest session the early-session analysis can include."""
    first = _count(data, "table_first_session")
    lowest = _count(summary, "config", "sensitivity_min_session")
    primary = _count(summary, "config", "min_session")
    if first < lowest:
        raise ForagingReportError(
            "the table holds sessions below the early-session bound"
        )
    if first >= primary:
        raise ForagingReportError("the table holds no session before the primary range")
    add("foraging.sens.early.first_session", str(first))


def _high_forecast_values(within: Mapping[str, RuleScore], add: _Adder) -> None:
    """Over-prediction in the bins of high predicted leave probability.

    A bin is high when its mean prediction reaches HIGH_FORECAST and it holds at
    least MIN_BIN_DECISIONS decisions. The prose says that every rule with such a
    bin predicts leaving more often than observed, so a bin that does not, or a
    record without any, is refused.
    """
    gaps: dict[str, float] = {}
    for rule in RULES:
        score = within[rule]
        found: list[float] = []
        for index in range(score.counts.size):
            if score.counts.item(index) < MIN_BIN_DECISIONS:
                continue
            predicted = score.predicted.item(index)
            if math.isnan(predicted) or predicted < HIGH_FORECAST:
                continue
            found.append(predicted - score.observed.item(index))
        if found and min(found) <= 0.0:
            raise ForagingReportError(
                "a high-probability bin does not over-predict leaving: " + rule
            )
        if found:
            gaps[rule] = max(found)
    if not gaps:
        raise ForagingReportError("no rule has a high-probability calibration bin")
    widest = max(gaps, key=lambda rule: gaps[rule])
    listed = [rule for rule in RULES if rule in gaps]
    add("foraging.calibration.high.threshold", f"{HIGH_FORECAST:g}")
    add("foraging.calibration.high.rules", str(len(listed)))
    add("foraging.calibration.high.others", str(len(RULES) - len(listed)))
    add("foraging.calibration.high.labels", _join([RULE_LABELS[r] for r in listed]))
    add("foraging.calibration.high.gap", f"{gaps[widest]:.3f}")
    add("foraging.calibration.high.gap_label", RULE_LABELS[widest])


def _long_stay_values(summary: object, add: _Adder) -> None:
    """Under-prediction of the longest observed median stays.

    The prose says every rule simulates a shorter median than observed in the
    environments with the longest observed medians, so a record where one does
    not is refused.
    """
    observed, predicted = simulated_medians(summary)
    used = [
        index
        for index in range(observed.size)
        if not math.isnan(observed.item(index))
        and all(not math.isnan(predicted[rule].item(index)) for rule in RULES)
    ]
    count = max(1, math.ceil(LONGEST_FRACTION * len(used)))
    longest = sorted(used, key=lambda index: observed.item(index))[-count:]
    shortfalls = [
        observed.item(index) - predicted[rule].item(index)
        for rule in RULES
        for index in longest
    ]
    if min(shortfalls) <= 0.0:
        raise ForagingReportError(
            "a rule does not under-predict the longest observed median stays"
        )
    add("foraging.median.long.count", str(count))
    add("foraging.median.long.shortfall.min", f"{min(shortfalls):.1f}")
    add("foraging.median.long.shortfall.max", f"{max(shortfalls):.1f}")


def _median_values(summary: object, winner: str, add: _Adder) -> dict[str, float]:
    errors: dict[str, float] = {}
    censored: dict[str, float] = {}
    fractions: dict[str, float] = {}
    for rule in RULES:
        errors[rule] = _scalar(
            summary, MEDIAN, "extended", "errors", rule, "patch_weighted_abs_error_s"
        )
        censored[rule] = _scalar(
            summary, MEDIAN, "censored", "errors", rule, "patch_weighted_abs_error_s"
        )
        fractions[rule] = _scalar(
            summary, MEDIAN, "censored", "censored_patch_fraction", rule
        )
        add(f"foraging.median.{rule}.error", f"{errors[rule]:.2f}")
        add(f"foraging.median.{rule}.error_censored", f"{censored[rule]:.2f}")
    ranked: list[str] = sorted(RULES, key=lambda rule: errors[rule])
    add("foraging.median.best.label", RULE_LABELS[ranked[0]])
    add("foraging.median.best.error", f"{errors[ranked[0]]:.2f}")
    add("foraging.median.weakest.label", RULE_LABELS[ranked[-1]])
    add("foraging.median.weakest.error", f"{errors[ranked[-1]]:.2f}")
    add("foraging.median.winner.rank", _ORDINALS[ranked.index(winner)])
    add("foraging.median.winner.error", f"{errors[winner]:.2f}")
    add(
        "foraging.median.environments",
        str(_count(summary, MEDIAN, "populated_environments")),
    )
    add("foraging.median.censored_error.min", f"{min(censored.values()):.2f}")
    add("foraging.median.censored_error.max", f"{max(censored.values()):.2f}")
    add("foraging.median.censored_fraction.min", f"{min(fractions.values()):.2f}")
    add("foraging.median.censored_fraction.max", f"{max(fractions.values()):.2f}")
    gap = max(abs(errors[rule] - censored[rule]) for rule in RULES)
    add("foraging.median.variant_gap.max", f"{gap:.2f}")
    censored_order: list[str] = sorted(RULES, key=lambda rule: censored[rule])
    add(
        "foraging.median.variant_order",
        "identically" if censored_order == ranked else "differently",
    )
    cap = max(
        _scalar(summary, MEDIAN, "extended", "patch_fraction_at_cap", rule)
        for rule in RULES
    )
    add("foraging.median.at_cap.max", f"{cap:.4f}")
    return errors


def _stage_total(summary: object, stage: str, kind: str) -> int:
    return sum(
        _count(summary, "fit_counts", "by_stage", stage, kind, rule) for rule in RULES
    )


PRIMARY_STAGES: Final = ("full_fits", WITHIN, ACROSS)
SENSITIVITY_STAGES: Final = (KEPT, EARLY, CHAINED)
GRID_STAGE: Final = GRID
BELIEF_STAGES: Final = (RESOLUTION, CONJUGATE)
RECOVERY_STAGE: Final = "recovery"


def _fit_values(summary: object, add: _Adder) -> None:
    stages = _node(summary, "fit_counts", "by_stage")
    if not isinstance(stages, Mapping):
        raise ForagingReportError("fit counts lack stages")
    names = list(cast(Mapping[str, object], stages))
    groups = {
        "primary": PRIMARY_STAGES,
        "sensitivity": SENSITIVITY_STAGES,
        "grid": (GRID_STAGE,),
        "belief": BELIEF_STAGES,
        "recovery": (RECOVERY_STAGE,),
    }
    if sorted(names) != sorted(name for group in groups.values() for name in group):
        raise ForagingReportError("fit counts hold stages outside the declared groups")
    for kind in ("fits", "at_bound", "retried"):
        total = sum(
            _count(summary, "fit_counts", "total", kind, rule) for rule in RULES
        )
        if total != sum(_stage_total(summary, name, kind) for name in names):
            raise ForagingReportError("fit counts differ from their stages: " + kind)
        add(f"foraging.fit.total.{kind}", str(total))
        for rule in RULES:
            add(
                f"foraging.fit.{rule}.{kind}",
                str(_count(summary, "fit_counts", "total", kind, rule)),
            )
        for group, members in groups.items():
            add(
                f"foraging.fit.{group}.{kind}",
                str(sum(_stage_total(summary, name, kind) for name in members)),
            )
        add(
            f"foraging.fit.recorded.{kind}",
            str(total - _stage_total(summary, RECOVERY_STAGE, kind)),
        )
    belief_fits = _count(summary, "fit_counts", "by_stage", RECOVERY_STAGE, "fits", "B")
    belief_bound = _count(
        summary, "fit_counts", "by_stage", RECOVERY_STAGE, "at_bound", "B"
    )
    if belief_fits <= 0:
        raise ForagingReportError("recovery holds no belief-rule fits")
    add("foraging.recovery.belief.fits", str(belief_fits))
    add("foraging.recovery.belief.at_bound", str(belief_bound))
    add("foraging.recovery.belief.at_bound_share", f"{belief_bound / belief_fits:.2f}")


@dataclass(frozen=True)
class _Compact:
    """The best rule, the runner-up and the animal evidence of one analysis."""

    best: str
    runner: str
    excess: float
    se: float
    sign_p: float
    animals: int
    decisions: int


def _compact(block: object) -> _Compact:
    losses = {rule: _scalar(block, "rules", rule, "log_loss") for rule in RULES}
    order = sorted(RULES, key=lambda rule: losses[rule])
    best, runner = order[0], order[1]
    if _text(block, "best_rule") != best:
        raise ForagingReportError("recorded winner differs from the scores")
    return _Compact(
        best=best,
        runner=runner,
        excess=_scalar(block, "rules", runner, "log_loss_minus_best"),
        se=_scalar(block, "rules", runner, "standard_error_vs_best"),
        sign_p=_scalar(block, "rules", runner, "sign_test_p"),
        animals=_count(block, "animal_winner_counts", best),
        decisions=_count(block, "decisions"),
    )


def _single_row(label: str, entry: _Compact) -> str:
    cells = (
        label,
        str(entry.decisions),
        RULE_LABELS[entry.best],
        str(entry.animals),
        f"{_loss(entry.excess)} ({_loss(entry.se)})",
        f"{entry.sign_p:.4f}",
    )
    return "| " + " | ".join(cells) + " |"


def _span(values: list[float], text: str) -> str:
    low, high = min(values), max(values)
    return (
        text.format(low)
        if low == high
        else f"{text.format(low)} to {text.format(high)}"
    )


def _scientific(value: float) -> str:
    """Three significant figures, in scientific form where the value is small."""
    return f"{value:.3g}"


def _conjugate_values(summary: object, add: _Adder) -> None:
    """Held-out change of rule B under the continuous Gamma posterior."""
    block = _node(summary, SENSITIVITY, CONJUGATE)
    primary = _scalar(summary, WITHIN, "rules", "B", "log_loss")
    changed = _scalar(block, "rules", "B", "log_loss")
    key = "foraging.sens.conjugate."
    add(key + "loss_change", _scientific(abs(changed - primary)))
    add(key + "logit_max", _scientific(_scalar(block, "max_logit_difference")))
    add(key + "logit_mean", _scientific(_scalar(block, "mean_logit_difference")))


def _resolution_row(
    summary: object, primary: "_Compact", add: _Adder
) -> tuple[str, bool]:
    """Values and table row of the grid-size analysis; whether every cell agrees."""
    block = _node(summary, SENSITIVITY, RESOLUTION)
    raw = _items(block, "cells")
    cells = [_compact(cell) for cell in raw]
    levels = [_count(cell, "levels") for cell in raw]
    primary_loss = _scalar(summary, WITHIN, "rules", "B", "log_loss")
    changes = [
        abs(_scalar(cell, "rules", "B", "log_loss") - primary_loss) for cell in raw
    ]
    shifts = [_scalar(cell, "max_logit_difference") for cell in raw]
    best_rules = {cell.best for cell in cells}
    best_text = (
        RULE_LABELS[cells[0].best] if len(best_rules) == 1 else "differs by cell"
    )
    animals = [float(cell.animals) for cell in cells]
    excess = [cell.excess for cell in cells]
    key = "foraging.sens.resolution."
    add(key + "cells", str(len(cells)))
    add(key + "levels", _join([str(value) for value in levels]))
    add(key + "levels_min", str(min(levels)))
    add(key + "levels_max", str(max(levels)))
    belief_best = sum(1 for cell in cells if cell.best == "B")
    add(key + "belief_best", str(belief_best))
    add(
        key + "belief_best_phrase",
        _in_all_or(belief_best, len(cells), "grid", "grids"),
    )
    add(key + "best.label", best_text)
    add(key + "animals_min", f"{min(animals):.0f}")
    add(key + "loss_change.max", _scientific(max(changes)))
    add(key + "loss_change.finest", _scientific(changes[levels.index(max(levels))]))
    add(key + "logit_max.max", _scientific(max(shifts)))
    add(key + "logit_max.finest", _scientific(shifts[levels.index(max(levels))]))
    errors = [_scalar(cell, "worst_relative_estimate_error") for cell in raw]
    add(key + "error.coarsest", _scientific(errors[levels.index(min(levels))]))
    add(key + "error.finest", _scientific(errors[levels.index(max(levels))]))
    add(key + "sign_p.max", f"{max(cell.sign_p for cell in cells):.4f}")
    row = (
        f"Belief-rule grid of {len(cells)} other sizes",
        str(cells[0].decisions),
        best_text,
        _span(animals, "{:.0f}"),
        _span(excess, "{:.5f}"),
        f"{max(cell.sign_p for cell in cells):.4f}",
    )
    return "| " + " | ".join(row) + " |", best_rules == {primary.best}


def _sensitivity_values(summary: object, add: _Adder) -> str:
    blocks = _node(summary, SENSITIVITY)
    if not isinstance(blocks, Mapping):
        raise ForagingReportError("sensitivity record is not a mapping")
    analyses = sorted(cast(Mapping[str, object], blocks))
    if analyses != sorted((KEPT, EARLY, CHAINED, GRID, RESOLUTION, CONJUGATE)):
        raise ForagingReportError("sensitivity analyses differ from the declared set")
    primary = _compact(_node(summary, WITHIN))
    primary_across = _compact(_node(summary, ACROSS))
    rows = [
        SENSITIVITY_HEADER,
        SENSITIVITY_SEPARATOR,
        _single_row("Within animal, primary design", primary),
        _single_row("Across animals, primary design", primary_across),
    ]
    design_agree = 0
    reference_agree = 0
    for name, prefix, label in (
        (KEPT, "outliers", "Residence outliers kept"),
        (EARLY, "early", "Sessions from the early range included"),
        (CHAINED, "chained", "Forward-chaining folds"),
        (CONJUGATE, "conjugate", "Belief rule with the continuous Gamma posterior"),
    ):
        block = _node(summary, SENSITIVITY, name)
        entry = _compact(block)
        agrees = int(entry.best == primary.best)
        if name == CONJUGATE:
            reference_agree += agrees
        else:
            design_agree += agrees
        key = f"foraging.sens.{prefix}."
        add(key + "decisions", str(entry.decisions))
        add(key + "sessions", str(_count(block, "sessions")))
        add(key + "animals", str(_count(block, "animals")))
        add(key + "best.label", RULE_LABELS[entry.best])
        add(key + "best.animals", str(entry.animals))
        add(
            key + "best.animals_phrase",
            _in_all_or(entry.animals, _count(block, "animals"), "animal", "animals"),
        )
        add(key + "runner_up.label", RULE_LABELS[entry.runner])
        add(key + "runner_up.excess", _loss(entry.excess))
        add(key + "runner_up.se", _loss(entry.se))
        add(key + "runner_up.sign_p", f"{entry.sign_p:.4f}")
        rows.append(_single_row(label, entry))
    add(
        "foraging.sens.chained.blocks",
        str(_count(summary, SENSITIVITY, CHAINED, "blocks")),
    )
    _conjugate_values(summary, add)
    resolution_row, resolution_agrees = _resolution_row(summary, primary, add)
    reference_agree += int(resolution_agrees)
    grid = _node(summary, SENSITIVITY, GRID)
    cells = [_compact(cell) for cell in _items(grid, "cells")]
    belief_best = sum(1 for cell in cells if cell.best == "B")
    if belief_best != _count(grid, "belief_best_cells"):
        raise ForagingReportError("recorded belief-best cell count differs")
    best_rules = {cell.best for cell in cells}
    design_agree += int(best_rules == {primary.best})
    best_text = (
        RULE_LABELS[cells[0].best] if len(best_rules) == 1 else "differs by cell"
    )
    animals = [float(cell.animals) for cell in cells]
    excess = [cell.excess for cell in cells]
    key = "foraging.sens.grid."
    add(key + "cells", str(len(cells)))
    add(key + "belief_best", str(belief_best))
    add(
        key + "belief_best_phrase",
        _in_all_or(belief_best, len(cells), "cell", "cells"),
    )
    add(key + "best.label", best_text)
    add(key + "animals_min", f"{min(animals):.0f}")
    add(key + "excess_min", _loss(min(excess)))
    add(key + "excess_max", _loss(max(excess)))
    add(key + "sign_p.max", f"{max(cell.sign_p for cell in cells):.4f}")
    add(
        key + "shapes",
        _number_list(_items(grid, "prior_shapes"), "prior_shapes"),
    )
    add(
        key + "rates",
        _number_list(_items(grid, "prior_rates_s"), "prior_rates_s"),
    )
    grid_row = (
        f"Belief-rule prior grid, {len(cells)} cells",
        str(cells[0].decisions),
        best_text,
        _span(animals, "{:.0f}"),
        _span(excess, "{:.5f}"),
        f"{max(cell.sign_p for cell in cells):.4f}",
    )
    rows.append("| " + " | ".join(grid_row) + " |")
    rows.append(resolution_row)
    reference = (RESOLUTION, CONJUGATE)
    designed = len(analyses) - len(reference)
    add("foraging.sens.agree", str(design_agree + reference_agree))
    add("foraging.sens.analyses", str(len(analyses)))
    add("foraging.sens.design.analyses", str(designed))
    add("foraging.sens.design.agree", str(design_agree))
    add(
        "foraging.sens.design.agree_phrase",
        _in_all_or(design_agree, designed, "change of design", "changes of design"),
    )
    add("foraging.sens.reference.analyses", str(len(reference)))
    add("foraging.sens.reference.agree", str(reference_agree))
    add(
        "foraging.sens.reference.agree_phrase",
        _in_all_or(
            reference_agree,
            len(reference),
            "reference computation",
            "reference computations",
        ),
    )
    return "\n".join(rows)


def _recovery_values(
    summary: object, winner: str, add: _Adder
) -> tuple[FloatArray, dict[str, str]]:
    confusion = _matrix(summary, "recovery", "confusion")
    if confusion.shape != (len(RULES), len(RULES)):
        raise ForagingReportError("confusion matrix must be square over the rules")
    totals: FloatArray = confusion.sum(axis=1)
    if not bool(np.all(totals > 0)):
        raise ForagingReportError("every generating rule needs recovery fits")
    if float(totals.min()) != float(totals.max()):
        raise ForagingReportError("generating rules need equally many recovery fits")
    shares = [confusion.item(g, g) / totals.item(g) for g in range(len(RULES))]
    ranges: dict[str, str] = {}
    for g, rule in enumerate(RULES):
        key = f"foraging.recovery.{rule}."
        add(key + "hits", f"{confusion.item(g, g):.0f}")
        add(key + "total", f"{totals.item(g):.0f}")
        add(key + "share", f"{shares[g]:.2f}")
        low = _scalar(summary, "recovery", "share_recovered_by_replicate", rule, "min")
        high = _scalar(summary, "recovery", "share_recovered_by_replicate", rule, "max")
        add(key + "min", f"{low:.2f}")
        add(key + "max", f"{high:.2f}")
        ranges[rule] = f"{low:.2f} to {high:.2f}"
    strongest = _ties(shares, max(shares))
    weakest = _ties(shares, min(shares))
    if len(weakest) != 1:
        raise ForagingReportError("the weakest generating rule is not unique")
    weak = weakest[0]
    add("foraging.recovery.overall", f"{np.trace(confusion) / confusion.sum():.2f}")
    spread = _optional_scalar(summary, "recovery", "overall_share_by_replicate", "sd")
    add(
        "foraging.recovery.overall_sd",
        "undefined" if spread is None else f"{spread:.2f}",
    )
    for stat in ("min", "max"):
        value = _scalar(summary, "recovery", "overall_share_by_replicate", stat)
        add(f"foraging.recovery.overall_{stat}", f"{value:.2f}")
    add(
        "foraging.recovery.strongest.label",
        _join([RULE_LABELS[RULES[g]] for g in strongest]),
    )
    add("foraging.recovery.strongest.share", f"{shares[strongest[0]]:.2f}")
    add("foraging.recovery.weakest.label", RULE_LABELS[RULES[weak]])
    add("foraging.recovery.weakest.share", f"{shares[weak]:.2f}")
    misses = [-1.0 if c == weak else confusion.item(weak, c) for c in range(len(RULES))]
    confused = _ties(misses, max(misses))
    add(
        "foraging.recovery.confused.label",
        _join([RULE_LABELS[RULES[c]] for c in confused]),
    )
    add(
        "foraging.recovery.confused.share",
        f"{confusion.item(weak, confused[0]) / totals.item(weak):.2f}",
    )
    column = float(np.sum(confusion[:, POSITION[winner]]))
    add("foraging.recovery.winner.selected", f"{column:.0f}")
    add(
        "foraging.recovery.winner.precision",
        f"{confusion.item(POSITION[winner], POSITION[winner]) / column:.2f}"
        if column > 0
        else "undefined",
    )
    fractions: list[float] = []
    for rule in RULES:
        simulated = _scalar(summary, "recovery", "censoring", rule, "simulated_patches")
        censored = _scalar(summary, "recovery", "censoring", rule, "censored_patches")
        fractions.append(censored / simulated)
    add("foraging.recovery.censored.min", f"{min(fractions):.2f}")
    add("foraging.recovery.censored.max", f"{max(fractions):.2f}")
    worst_name, worst_error = _worst_parameter(summary)
    add("foraging.recovery.parameter.worst", worst_name)
    add("foraging.recovery.parameter.worst_error", f"{worst_error:.2f}")
    return confusion, ranges


def _worst_parameter(summary: object) -> tuple[str, float]:
    worst = ("", -1.0)
    parameters = _node(summary, "recovery", "parameters")
    if not isinstance(parameters, Mapping) or not parameters:
        raise ForagingReportError("recovery lacks parameter summaries")
    parameters = cast(Mapping[str, object], parameters)
    for rule in RULES:
        block = _node(parameters, rule)
        if not isinstance(block, Mapping):
            raise ForagingReportError("recovery parameter block is not a mapping")
        block = cast(Mapping[str, object], block)
        for name in block:
            error = _node(block, name, "relative_rmse")
            if error is None:
                continue
            value = _entry(error, name)
            if value > worst[1]:
                worst = (f"{_plain(name)} of the {RULE_LABELS[rule]} rule", value)
    if worst[1] < 0:
        raise ForagingReportError("no parameter has a relative error")
    return worst
