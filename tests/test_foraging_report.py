"""Foraging report values on hand-built summaries and a small retained study."""

import copy
import json
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from matplotlib.lines import Line2D

from synthesis import foraging_report as fr
from synthesis.foraging_figure import (
    build_foraging_figure,
    rule_style,
    write_foraging_figure,
)
from synthesis.foraging_models import (
    RULES,
    ForagingModelResults,
    load_foraging_config,
)
from synthesis.foraging_records import load_patch_table, save_patch_table
from synthesis.manuscript import ManuscriptRegistry
from tests.test_foraging_models import random_table, small_config

ROOT = Path(__file__).resolve().parents[1]
LOSS = {"N": 0.30, "T": 0.26, "H": 0.25, "C": 0.28, "B": 0.20}
SE = 0.002


def _evidence(rule: str, best: str) -> dict[str, object]:
    if rule == best:
        return {
            "best_lower_animals": None,
            "rule_lower_animals": None,
            "tied_animals": None,
            "sign_test_p": None,
            "animal_standard_error_vs_best": None,
        }
    return {
        "best_lower_animals": 2,
        "rule_lower_animals": 0,
        "tied_animals": 0,
        "sign_test_p": 0.5,
        "animal_standard_error_vs_best": 0.001,
    }


def _compact(losses: dict[str, float], best_rule: str) -> dict[str, object]:
    best = min(losses, key=lambda rule: losses[rule])
    assert best == best_rule
    return {
        "best_rule": best,
        "decisions": 4100,
        "sessions": 4,
        "animals": 2,
        "animal_winner_counts": {rule: 2 if rule == best else 0 for rule in RULES},
        "rules": {
            rule: {
                "log_loss": losses[rule],
                "log_loss_minus_best": losses[rule] - losses[best],
                "standard_error_vs_best": 0.0 if rule == best else SE,
            }
            | _evidence(rule, best)
            for rule in RULES
        },
    }


def _design(losses: dict[str, float], animals: list[list[float]]) -> dict[str, object]:
    best = min(losses, key=lambda rule: losses[rule])
    rules: dict[str, object] = {}
    for index, rule in enumerate(RULES):
        single = rule in ("N", "C")
        rules[rule] = {
            "label": rule,
            "log_loss": losses[rule],
            "log_loss_minus_best": losses[rule] - losses[best],
            "standard_error_vs_best": 0.0 if rule == best else SE,
            "brier": 0.05 + 0.001 * index,
            "animal_log_loss": animals[index],
            "calibration": {
                "counts": [0.0, 2000.0, 0.0] if single else [1500.0, 2000.0, 500.0],
                "predicted": [None, 0.12, None] if single else [0.1, 0.3, 0.5],
                "observed": [None, 0.12, None] if single else [0.1, 0.2, 0.5],
            },
        } | _evidence(rule, best)
    return {
        "best_rule": best,
        "decisions": 4000,
        "animal_winner_counts": {rule: 2 if rule == best else 0 for rule in RULES},
        "rules": rules,
        "at_bound_fits": [0.0] * 5,
        "calibration_summary": {
            "error": {"N": 0.0, "T": 0.05, "H": 0.04, "C": 0.01, "B": 0.02},
            "varies_within_fit": {rule: rule != "N" for rule in RULES},
            "distinct_forecasts": {"N": 10, "T": 50, "H": 50, "C": 50, "B": 50},
            "constant_rule_error": 0.0,
            "constant_rule_error_exactly_zero": True,
            "least_calibrated_varying_rule": "T",
            "best_rule_is_least_calibrated_varying": best == "T",
        },
    }


def _animal_losses(losses: dict[str, float]) -> list[list[float]]:
    return [[losses[rule], losses[rule] + 0.01] for rule in RULES]


def _counts(value: int, **changes: int) -> dict[str, int]:
    return {rule: changes.get(rule, value) for rule in RULES}


def _fit_stage(fits: int, at_bound: int, retried: int) -> dict[str, object]:
    return {
        "fits": _counts(fits),
        "at_bound": _counts(0, B=at_bound),
        "retried": _counts(0, T=retried),
    }


def _summary(losses: dict[str, float]) -> dict[str, object]:
    best = min(losses, key=lambda rule: losses[rule])
    confusion = [
        [3.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 2.0, 2.0],
    ]
    errors = {
        rule: {"patch_weighted_abs_error_s": 1.0 + index}
        for index, rule in enumerate(RULES)
    }
    parameters = {
        rule: {"offset": {"relative_rmse": 0.1 * (index + 1)}}
        for index, rule in enumerate(RULES)
    }
    stages: dict[str, dict[str, object]] = {
        "full_fits": _fit_stage(2, 0, 0),
        "kfold_within_animal": _fit_stage(10, 0, 1),
        "leave_one_animal_out": _fit_stage(2, 0, 0),
        "residence_outliers_kept": _fit_stage(10, 0, 0),
        "early_sessions_included": _fit_stage(10, 0, 0),
        "forward_chaining": _fit_stage(8, 0, 0),
        "belief_prior_grid": {
            "fits": _counts(0, B=4),
            "at_bound": _counts(0),
            "retried": _counts(0),
        },
        "belief_resolution": {
            "fits": _counts(0, B=6),
            "at_bound": _counts(0),
            "retried": _counts(0),
        },
        "belief_conjugate": {
            "fits": _counts(0, B=2),
            "at_bound": _counts(0),
            "retried": _counts(0),
        },
        "recovery": _fit_stage(16, 5, 0),
    }
    total = {
        kind: {
            rule: sum(_count_of(stage, kind, rule) for stage in stages.values())
            for rule in RULES
        }
        for kind in ("fits", "at_bound", "retried")
    }
    grid_cell = _compact(losses, best) | {
        "prior_shape": 1.0,
        "prior_rate_s": 1.0,
        "is_primary_prior": True,
    }
    return {
        "config": {
            "bin_width_s": 0.5,
            "ridge": 1.0,
            "prior_shape": 1.0,
            "prior_rate_s": 1.0,
            "median_check_extension_s": 60.0,
            "degenerate_parameter": 25.0,
            "folds": 5,
            "recovery_replicates": 4,
            "median_check_replicates": 3,
            "retry_starts": 6,
            "min_session": 26,
            "precision_scale": 10.0,
            "sensitivity_min_session": 1,
            "seed": 7,
            "tau_starts_s": [2.0, 8.0, 30.0],
            "tau_bounds_s": [0.25, 500.0],
            "calibration_edges": [0.0, 0.1, 0.4, 1.0],
        },
        "belief": {
            "file": "models/foraging_belief.md",
            "levels": 96,
            "count_classes": 8,
            "rate_low_per_s": 0.0001,
            "rate_high_per_s": 50.0,
            "inference_path": "closed form on the extracted tables",
            "native_calls_in_study": 0,
            "max_bin_count": 3,
            "top_mass_limit": 1e-6,
            "discretization": {
                "worst_abs_per_s": 2.4e-7,
                "worst_relative": 4.4e-6,
                "typical_relative": 1.0e-15,
                "worst_logit_shift_at_fit": 3.0e-6,
            },
            "native_audit": {
                "stays_per_animal": 25,
                "stays": 50,
                "decisions": 1000,
                "native_calls": 950,
                "decay_constants_s": [0.25, 2.0, 8.0, 30.0, 500.0],
                "tolerance": 1e-10,
            },
        },
        "counts": {
            "rules": 5,
            "cue_lag_bins": 2,
            "residence_outliers_flagged_in_table": 3,
            "residence_outliers_dropped": 2,
        },
        "data": {
            "animals": 2,
            "sessions": 4,
            "patches": 40,
            "decisions": 4000,
            "min_session": 3,
            "max_session": 9,
            "decision_leave_fraction": 0.05,
            "sessions_per_animal": [2, 2],
        },
        WITHIN_KEY: _design(losses, _animal_losses(losses)),
        ACROSS_KEY: _design(losses, _animal_losses(losses)),
        "fit_counts": {"by_stage": stages, "total": total},
        "sensitivity": {
            fr.KEPT: _compact(losses, best),
            fr.EARLY: _compact(losses, best),
            fr.CHAINED: _compact(losses, best) | {"blocks": 5},
            fr.GRID: {
                "cells": [grid_cell, grid_cell],
                "belief_best_cells": 2 if best == "B" else 0,
            }
            | {"prior_shapes": [0.5, 1.0], "prior_rates_s": [0.5, 1.0]},
            fr.RESOLUTION: {
                "cells": [
                    _compact(losses, best)
                    | {
                        "levels": levels,
                        "worst_relative_estimate_error": error,
                        "max_logit_difference": shift,
                        "mean_logit_difference": shift / 10.0,
                    }
                    for levels, error, shift in (
                        (48, 2e-4, 0.004),
                        (192, 1e-7, 0.0004),
                    )
                ],
                "belief_best_cells": 2 if best == "B" else 0,
            },
            fr.CONJUGATE: _compact(losses, best)
            | {"max_logit_difference": 1e-6, "mean_logit_difference": 1e-9},
        },
        "simulated_median_check": {
            "populated_environments": 3,
            "observed_median_s": [5.0, 6.0, 7.0],
            "extended": {
                "errors": errors,
                "median_s": {rule: [4.0, 5.0, 6.0] for rule in RULES},
                "patch_fraction_at_cap": {
                    rule: 0.001 * index for index, rule in enumerate(RULES)
                },
            },
            "censored": {
                "errors": errors,
                "censored_patch_fraction": {rule: 0.3 for rule in RULES},
            },
        },
        "recovery": {
            "confusion": confusion,
            "censoring": {
                rule: {"simulated_patches": 100, "censored_patches": 10 * (i + 1)}
                for i, rule in enumerate(RULES)
            },
            "parameters": parameters,
            "share_recovered_by_replicate": {
                rule: {"min": 0.25, "max": 1.0} for rule in RULES
            },
            "overall_share_by_replicate": {"sd": 0.05, "min": 0.7, "max": 0.9},
        },
    }


def _count_of(stage: dict[str, object], kind: str, rule: str) -> int:
    return cast(dict[str, int], stage[kind])[rule]


WITHIN_KEY = fr.WITHIN
ACROSS_KEY = fr.ACROSS


def _provenance() -> dict[str, object]:
    exclusions = {
        reason: {"patches": 1, "sessions": 2}
        for reason in fr._EXCLUSIONS  # pyright: ignore[reportPrivateUsage]
    }
    return {
        "table_first_session": 22,
        "license": "CC BY 4.0",
        "record_doi": "10.5281/zenodo.15104572",
        "sessions_listed": 10,
        "patches_detected": 50,
        "patches_kept": 40,
        "latency_rule_evaluated": False,
        "exclusions": exclusions,
        "rules": {
            "min_patches": 20,
            "min_patches_after_filters": 10,
            "outlier_sd": 3.0,
            "max_latency_s": 0.5,
        },
        "parse": {"max_gap_s": 0.1, "tolerance_samples": 2},
        "residence_outlier_tails": {"short": 2, "long": 1},
        "tolerance_samples_effect": {
            "entry_pokes_in_tolerance_strip": 4,
            "grace_gaps_in_tolerance_strip": 3,
        },
        "authors_comparison": {
            "first_session": 26,
            "table_sessions": 9,
            "table_patches": 40,
            "from_first_session": {
                "sessions": 5,
                "patches_outliers_flagged": 30,
                "patches_outliers_dropped": 28,
            },
            "published": [
                {"sessions": 8, "patches": 90, "source": "Webb et al. (2025), Methods"},
                {
                    "sessions": 6,
                    "patches": 70,
                    "source": "Webb et al. (2025), Discussion",
                },
            ],
        },
    }


def _tokens(losses: dict[str, float]) -> dict[str, str]:
    study = fr.ForagingStudy(ForagingModelResults(_summary(losses), {}), _provenance())
    return {v.key: v.rendered for v in fr.foraging_values(study)}


def test_winner_tokens_follow_the_scores() -> None:
    # Given summaries whose best rule differs
    first = _tokens(LOSS)
    swapped = dict(LOSS, B=0.27, T=0.19)
    second = _tokens(swapped)
    # When the winner tokens are read
    # Then each names its own best rule and its own runner-up
    assert first["foraging.within.best.label"] == "belief-state reward rate"
    assert second["foraging.within.best.label"] == "elapsed time"
    assert first["foraging.within.runner_up.label"] == "time since last reward"
    assert second["foraging.within.runner_up.label"] == "time since last reward"
    # And the runner-up ratio is excess over paired standard error: 0.05 / 0.002
    assert first["foraging.within.runner_up.ratio"] == "25.0"
    assert first["foraging.within.runner_up.excess"] == "0.05000"
    # And every other rule is separated from the best by more than two SE
    assert first["foraging.within.separated"] == "4"


def test_recorded_winner_must_match_the_scores() -> None:
    # Given a summary whose recorded winner is wrong
    summary = _summary(LOSS)
    within = summary[fr.WITHIN]
    assert isinstance(within, dict)
    within["best_rule"] = "N"
    # When the scores are read
    # Then the mismatch fails loudly
    with pytest.raises(fr.ForagingReportError, match="recorded winner"):
        _ = fr.design_scores(summary, fr.WITHIN)


def test_missing_entries_fail_loudly() -> None:
    # Given a summary without the recovery block
    summary = _summary(LOSS)
    del summary["recovery"]
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    # Then the absent entry is named
    with pytest.raises(fr.ForagingReportError, match="recovery"):
        _ = fr.foraging_values(study)


def test_calibration_summary_by_hand() -> None:
    # Given the hand-built bins: counts 1500, 2000, 500 and recorded errors
    tokens = _tokens(LOSS)
    # When the calibration values are read
    # Then each error is the recorded one
    assert tokens["foraging.calibration.T.error"] == "0.0500"
    assert tokens["foraging.calibration.N.error"] == "0.0000"
    assert tokens["foraging.calibration.N.bins"] == "1"
    # And the best and weakest are taken among rules whose forecasts vary
    assert tokens["foraging.calibration.best.label"] == "recent reward cue"
    assert tokens["foraging.calibration.weakest.label"] == "elapsed time"
    assert tokens["foraging.calibration.varying"] == "4"
    # And the best-scoring rule is not the least calibrated one
    assert tokens["foraging.calibration.winner.least"] == "is not"
    # And the top bin holding 1000 decisions is the middle bin
    assert tokens["foraging.calibration.winner.top_predicted"] == "0.300"
    assert tokens["foraging.calibration.winner.top_observed"] == "0.200"
    # And the winner ranks second of four by error, at twice the best error
    assert tokens["foraging.calibration.winner.rank"] == "second"
    assert tokens["foraging.calibration.winner.error"] == "0.0200"
    assert tokens["foraging.calibration.winner.over_best"] == "2.0"
    # And the best calibrated rule fills one bin where the winner fills three
    assert tokens["foraging.calibration.best.bins"] == "1"
    assert tokens["foraging.calibration.winner.bins"] == "3"
    # And the winner overpredicts in its top bin, 0.3 against 0.2
    assert tokens["foraging.calibration.winner.top_direction"] == "overpredicts"


def test_constant_rule_error_comes_from_the_record() -> None:
    # Given a record whose constant rule has a small nonzero error
    summary = _summary(LOSS)
    block = cast(dict[str, object], summary[fr.WITHIN])["calibration_summary"]
    assert isinstance(block, dict)
    block["constant_rule_error"] = 6.9e-5
    block["constant_rule_error_exactly_zero"] = False
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    tokens = {v.key: v.rendered for v in fr.foraging_values(study)}
    # Then the error is stated and not called zero
    assert tokens["foraging.calibration.constant.error"] == "0.000069"
    assert tokens["foraging.calibration.constant.zero"] == "is not"
    assert tokens["foraging.calibration.constant.forecasts"] == "10"


def test_recorded_calibration_ranking_must_match_the_errors() -> None:
    # Given a record that names the wrong least calibrated rule
    summary = _summary(LOSS)
    block = cast(dict[str, object], summary[fr.WITHIN])["calibration_summary"]
    assert isinstance(block, dict)
    block["least_calibrated_varying_rule"] = "B"
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    # Then the mismatch fails loudly
    with pytest.raises(fr.ForagingReportError, match="least calibrated"):
        _ = fr.foraging_values(study)


def test_animal_evidence_tokens_follow_the_record() -> None:
    # Given the hand-built animal evidence: every other rule is lower in 2 animals
    tokens = _tokens(LOSS)
    # When the animal-level tokens are read
    # Then the sign test, the clustered error and the floor are the recorded values
    assert tokens["foraging.within.animals.best_lower_min"] == "2"
    assert tokens["foraging.within.sign_p.max"] == "0.5000"
    assert tokens["foraging.within.runner_up.animal_se"] == "0.00100"
    assert tokens["foraging.within.best.animals"] == "2"
    assert tokens["foraging.sign_test.floor"] == "0.5000"


def _tokens_of(summary: dict[str, object]) -> dict[str, str]:
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    return {v.key: v.rendered for v in fr.foraging_values(study)}


def test_saturated_counts_are_worded_as_all_or_every() -> None:
    # Given a record whose every count is saturated: the best rule is lowest in
    # every animal with no ties, separated from every other rule, and every
    # sensitivity analysis agrees
    tokens = _tokens(LOSS)
    # Then no phrase says "at least n of n", "at most 0 ties" or "n of n"
    assert tokens["foraging.within.animals.lower_phrase"] == (
        "in all 2 animals, with no ties"
    )
    assert tokens["foraging.within.separated_phrase"] == "each of the 4 other rules"
    assert tokens["foraging.across.separated_phrase"] == "each of the 4 other rules"
    assert tokens["foraging.within.best.animals_phrase"] == "every animal"
    assert tokens["foraging.sens.outliers.best.animals_phrase"] == "every animal"
    assert tokens["foraging.sens.grid.belief_best_phrase"] == "every cell"
    assert tokens["foraging.sens.resolution.belief_best_phrase"] == "every grid"
    assert tokens["foraging.sens.design.agree_phrase"] == "every change of design"
    assert tokens["foraging.sens.reference.agree_phrase"] == (
        "every reference computation"
    )


def test_unsaturated_counts_keep_the_k_of_n_form() -> None:
    # Given a record that is short of saturation in each count
    summary = _summary(LOSS)
    within = cast(dict[str, object], summary[fr.WITHIN])
    rules = cast(dict[str, dict[str, object]], within["rules"])
    rules["T"]["best_lower_animals"] = 1
    rules["T"]["tied_animals"] = 1
    rules["N"]["standard_error_vs_best"] = 1.0
    cast(dict[str, int], within["animal_winner_counts"])["B"] = 1
    blocks = cast(dict[str, dict[str, object]], summary["sensitivity"])
    swapped = dict(LOSS, T=0.15)
    blocks[fr.KEPT] = _compact(swapped, "T")
    blocks[fr.CONJUGATE] = _compact(swapped, "T") | {
        "max_logit_difference": 1e-6,
        "mean_logit_difference": 1e-9,
    }
    # When the tokens are built
    tokens = _tokens_of(summary)
    # Then each phrase states the count out of its total
    assert tokens["foraging.within.animals.lower_phrase"] == (
        "in at least 1 of 2 animals, with at most 1 tie"
    )
    assert tokens["foraging.within.separated_phrase"] == "3 of the 4 other rules"
    assert tokens["foraging.within.best.animals_phrase"] == "1 of 2 animals"
    assert tokens["foraging.sens.design.agree_phrase"] == "3 of 4 changes of design"
    assert tokens["foraging.sens.reference.agree_phrase"] == (
        "1 of 2 reference computations"
    )
    assert tokens["foraging.sens.agree"] == "4"


def test_a_criterion_met_by_no_rule_is_worded_as_none() -> None:
    # Given a record in which no rule is separated from the best
    summary = _summary(LOSS)
    within = cast(dict[str, object], summary[fr.WITHIN])
    rules = cast(dict[str, dict[str, object]], within["rules"])
    for rule in RULES:
        rules[rule]["standard_error_vs_best"] = 1.0
    tokens = _tokens_of(summary)
    # Then the phrase says none of the other rules
    assert tokens["foraging.within.separated_phrase"] == "none of the 4 other rules"
    # And the tie wording uses the plural beyond one tie
    rules["T"]["tied_animals"] = 2
    assert (
        "with at most 2 ties"
        in _tokens_of(summary)["foraging.within.animals.lower_phrase"]
    )


def test_analyses_split_into_designs_and_references() -> None:
    tokens = _tokens(LOSS)
    # Then the six analyses are four changes of design and two references
    assert tokens["foraging.sens.analyses"] == "6"
    assert tokens["foraging.sens.design.analyses"] == "4"
    assert tokens["foraging.sens.reference.analyses"] == "2"
    assert tokens["foraging.sens.design.agree"] == "4"
    assert tokens["foraging.sens.reference.agree"] == "2"


def test_missing_animal_evidence_fails_loudly() -> None:
    # Given a record with no animal-level evidence for a rule that is not best
    summary = _summary(LOSS)
    within = cast(dict[str, object], summary[fr.WITHIN])
    rules = cast(dict[str, dict[str, object]], within["rules"])
    rules["T"]["sign_test_p"] = None
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    # Then the absent evidence is named
    with pytest.raises(fr.ForagingReportError, match="animal-level evidence"):
        _ = fr.foraging_values(study)


def test_sensitivity_fit_and_provenance_tokens() -> None:
    # Given the hand-built sensitivity, fit-count and provenance records
    tokens = _tokens(LOSS)
    # Then the six analyses agree with the primary best rule
    assert tokens["foraging.sens.agree"] == "6"
    assert tokens["foraging.sens.analyses"] == "6"
    assert tokens["foraging.config.precision_scale"] == "10"
    assert tokens["foraging.sens.grid.cells"] == "2"
    assert tokens["foraging.sens.grid.belief_best"] == "2"
    assert tokens["foraging.sens.chained.blocks"] == "5"
    # And the compact table has a header, a separator and eight rows
    table = tokens["foraging.sensitivity.table"].splitlines()
    assert len(table) == 2 + 8
    # And fit counts sum their stages, the belief analyses included: 58 fits per
    # rule, 70 for B
    assert tokens["foraging.fit.N.fits"] == "58"
    assert tokens["foraging.fit.B.fits"] == "70"
    assert tokens["foraging.fit.total.fits"] == "302"
    # And the groups partition the total: 70 primary, 140 sensitivity, 4 grid,
    # 8 pooled-grid and reference, 80 recovery
    assert tokens["foraging.fit.primary.fits"] == "70"
    assert tokens["foraging.fit.sensitivity.fits"] == "140"
    assert tokens["foraging.fit.grid.fits"] == "4"
    assert tokens["foraging.fit.belief.fits"] == "8"
    assert tokens["foraging.fit.recovery.fits"] == "80"
    assert tokens["foraging.fit.recorded.fits"] == "222"
    assert tokens["foraging.fit.B.at_bound"] == "5"
    assert tokens["foraging.fit.total.at_bound"] == "5"
    assert tokens["foraging.fit.recovery.at_bound"] == "5"
    assert tokens["foraging.recovery.belief.fits"] == "16"
    assert tokens["foraging.recovery.belief.at_bound"] == "5"
    assert tokens["foraging.recovery.belief.at_bound_share"] == "0.31"
    assert tokens["foraging.fit.total.retried"] == "1"
    # And provenance counts reach the registry
    assert tokens["foraging.outliers.short"] == "2"
    assert tokens["foraging.outliers.flagged"] == "3"
    assert tokens["foraging.tolerance.entry_pokes_in_tolerance_strip"] == "4"
    assert tokens["foraging.authors.methods.sessions"] == "8"
    assert tokens["foraging.authors.discussion.patches"] == "70"
    assert tokens["foraging.authors.first_session"] == "26"
    assert tokens["foraging.record_doi"] == "10.5281/zenodo.15104572"
    assert tokens["foraging.excluded.reward_outside_patch.sessions"] == "2"


def test_belief_tokens_follow_the_recorded_design_and_audit_plan() -> None:
    # Given the hand-built belief ledger and belief sensitivity blocks
    tokens = _tokens(LOSS)
    # Then the design reaches the registry as recorded
    assert tokens["foraging.belief.file"] == "models/foraging_belief.md"
    assert tokens["foraging.belief.levels"] == "96"
    assert tokens["foraging.belief.classes"] == "8"
    assert tokens["foraging.belief.overflow"] == "7"
    assert tokens["foraging.belief.rate_low"] == "0.0001"
    assert tokens["foraging.belief.rate_high"] == "50"
    assert tokens["foraging.belief.study_native_calls"] == "0"
    assert tokens["foraging.belief.max_bin_count"] == "3"
    assert tokens["foraging.belief.top_mass_limit"] == "1e-06"
    # And the discretization error is the recorded worst case in scientific form
    assert tokens["foraging.belief.error.worst_abs"] == "2.4e-07"
    assert tokens["foraging.belief.error.logit_shift"] == "3e-06"
    # And the native audit plan is the recorded one
    assert tokens["foraging.belief.audit.stays"] == "50"
    assert tokens["foraging.belief.audit.native_calls"] == "950"
    assert tokens["foraging.belief.audit.tolerance"] == "1e-10"
    assert tokens["foraging.belief.audit.decay_constants"] == ("0.25, 2, 8, 30 and 500")
    assert tokens["foraging.config.tau_low"] == "0.25"
    assert tokens["foraging.config.tau_high"] == "500"
    # And the pooled grids and the continuous reference report their own values
    assert tokens["foraging.sens.resolution.levels"] == "48 and 192"
    assert tokens["foraging.sens.resolution.levels_min"] == "48"
    assert tokens["foraging.sens.resolution.levels_max"] == "192"
    assert tokens["foraging.sens.resolution.logit_max.max"] == "0.004"
    assert tokens["foraging.sens.resolution.logit_max.finest"] == "0.0004"
    assert tokens["foraging.sens.resolution.error.coarsest"] == "0.0002"
    assert tokens["foraging.sens.resolution.error.finest"] == "1e-07"
    assert tokens["foraging.sens.conjugate.logit_max"] == "1e-06"
    assert tokens["foraging.sens.conjugate.loss_change"] == "0"


def test_outlier_tails_must_sum_to_the_flagged_patches() -> None:
    # Given provenance whose tails differ from the flagged count
    provenance = _provenance()
    provenance["residence_outlier_tails"] = {"short": 5, "long": 5}
    study = fr.ForagingStudy(ForagingModelResults(_summary(LOSS), {}), provenance)
    # When the values are built
    # Then the disagreement fails loudly
    with pytest.raises(fr.ForagingReportError, match="outlier tails"):
        _ = fr.foraging_values(study)


def test_recovery_tokens_by_hand() -> None:
    # Given a confusion matrix with rows 4 4 4 4 4
    tokens = _tokens(LOSS)
    # When the recovery values are read
    # Then shares are diagonal over row sums
    assert tokens["foraging.recovery.N.share"] == "0.75"
    assert tokens["foraging.recovery.B.share"] == "0.50"
    assert tokens["foraging.recovery.overall"] == str(f"{(3 + 4 + 4 + 4 + 2) / 20:.2f}")
    # And the three rules tied at the highest share are all named
    assert tokens["foraging.recovery.strongest.label"] == (
        "elapsed time, time since last reward and recent reward cue"
    )
    assert tokens["foraging.recovery.strongest.share"] == "1.00"
    # And the weakest generating rule is the one with the lowest share
    assert tokens["foraging.recovery.weakest.label"] == "belief-state reward rate"
    assert tokens["foraging.recovery.confused.label"] == "recent reward cue"
    # And the winner column holds two selections, both from that rule
    assert tokens["foraging.recovery.winner.selected"] == "2"
    assert tokens["foraging.recovery.winner.precision"] == "1.00"
    # And the censored range is 10% to 50%
    assert tokens["foraging.recovery.censored.min"] == "0.10"
    assert tokens["foraging.recovery.censored.max"] == "0.50"
    # And the spread over replicates comes from the record
    assert tokens["foraging.recovery.N.min"] == "0.25"
    assert tokens["foraging.recovery.overall_sd"] == "0.05"


def test_tables_mark_the_best_rule_and_are_registrable() -> None:
    # Given the tokens of one summary
    tokens = _tokens(LOSS)
    table = tokens["foraging.table"].splitlines()
    recovery = tokens["foraging.recovery.table"].splitlines()
    # When the tables are read
    # Then each has a header, a separator and one row per rule
    assert len(table) == 2 + len(RULES) and len(recovery) == 2 + len(RULES)
    assert table[-1].count("best") == 2
    # And the recovery table ends each row with the range over replicates
    assert recovery[-1].endswith("0.25 to 1.00 |")
    # And the registry accepts every key
    study = fr.ForagingStudy(ForagingModelResults(_summary(LOSS), {}), _provenance())
    _ = ManuscriptRegistry(fr.foraging_values(study))


@pytest.fixture(scope="module")
def retained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, fr.ForagingStudy]:
    root = tmp_path_factory.mktemp("root")
    data = root / "data/empirical"
    data.mkdir(parents=True)
    (root / "config").mkdir()
    (root / "src/synthesis").mkdir(parents=True)
    _ = (root / fr.PARSER).write_bytes((ROOT / fr.PARSER).read_bytes())
    table = random_table(51, animals=2, sessions=6, patches=6, residence=(3.0, 12.0))
    save_patch_table(table, data / "webb2025_patches.npz")
    provenance = cast(dict[str, object], json.loads((ROOT / fr.PROVENANCE).read_text()))
    flagged = int(np.count_nonzero(table.residence_outlier))
    provenance["residence_outlier_tails"] = {"short": flagged, "long": 0}
    comparison = cast(dict[str, object], provenance["authors_comparison"])
    comparison["first_session"] = 1
    provenance["table_sha256"] = sha256(
        (data / "webb2025_patches.npz").read_bytes()
    ).hexdigest()
    _ = (data / "webb2025_provenance.json").write_text(json.dumps(provenance))
    config = small_config(
        folds=2,
        recovery_replicates=1,
        median_check_replicates=1,
        median_check_extension_s=4.0,
    )
    _ = (root / "config/foraging.json").write_text(config.model_dump_json())
    return root, fr.run_foraging_study(root)


def test_saved_study_binds_its_arrays(
    retained: tuple[Path, fr.ForagingStudy], tmp_path: Path
) -> None:
    # Given a small study run from a retained table
    _, study = retained
    # When it is saved
    fr.save_foraging_study(study, tmp_path)
    # Then the summary names the digest of the arrays beside it
    document = cast(dict[str, object], json.loads((tmp_path / fr.SOURCE).read_text()))
    assert (
        document["arrays_sha256"]
        == sha256((tmp_path / fr.ARRAYS).read_bytes()).hexdigest()
    )
    summary = cast(dict[str, dict[str, object]], document["summary"])
    assert summary["kfold_within_animal"]["best_rule"] in RULES
    loaded = ForagingModelResults.load(tmp_path / fr.ARRAYS)
    assert loaded.summary == study.results.summary
    # And a study too small to fill a calibration bin refuses to state values
    with pytest.raises(fr.ForagingReportError, match="enough decisions"):
        _ = fr.foraging_values(study)


def test_provenance_must_describe_the_table(tmp_path: Path) -> None:
    # Given a root whose provenance records another digest
    data = tmp_path / "data/empirical"
    data.mkdir(parents=True)
    _ = (data / "webb2025_patches.npz").write_bytes(b"table")
    provenance = copy.deepcopy(
        cast(dict[str, object], json.loads((ROOT / fr.PROVENANCE).read_text()))
    )
    _ = (data / "webb2025_provenance.json").write_text(json.dumps(provenance))
    # When it is loaded
    # Then the mismatch is refused
    with pytest.raises(fr.ForagingReportError, match="does not describe"):
        _ = fr.load_provenance(tmp_path)


def test_rule_styles_are_distinct_pairs_and_the_figure_draws_them(
    retained: tuple[Path, fr.ForagingStudy], tmp_path: Path
) -> None:
    # Given the five rule styles
    pairs = {(rule_style(i).linestyle, rule_style(i).marker) for i in range(5)}
    # Then no line-style and marker pair repeats
    assert len(pairs) == 5
    # And markers are distinct per rule, and one figure legend names every rule
    _, study = retained
    figure = build_foraging_figure(study)
    try:
        assert len({rule_style(i).marker for i in range(5)}) == len(RULES)
        assert len(figure.axes[1].lines) > 1 + len(RULES)
        assert figure.legends
        handles = figure.legends[0].legend_handles
        assert len(handles) == len(RULES) + 1
        drawn = {
            (h.get_linestyle(), h.get_marker())
            for h in handles[: len(RULES)]
            if isinstance(h, Line2D)
        }
        assert len(drawn) == len(RULES)
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)
    paths = write_foraging_figure(tmp_path, study)
    assert [p.suffix for p in paths] == [".png", ".svg", ".pdf"]
    assert all(p.stat().st_size > 0 for p in paths)


def test_committed_design_is_the_default() -> None:
    # Given the committed design
    config = load_foraging_config(ROOT / fr.CONFIG)
    # Then recovery keeps at least one replicate
    assert config.recovery_replicates >= 1
    assert np.isfinite(config.ridge)


def test_every_fit_stage_belongs_to_one_declared_group() -> None:
    # Given a record with a stage that no group declares
    summary = _summary(LOSS)
    stages = cast(
        dict[str, object],
        cast(dict[str, object], summary["fit_counts"])["by_stage"],
    )
    stages["unlisted"] = _fit_stage(1, 0, 0)
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    # Then the stray stage fails loudly
    with pytest.raises(fr.ForagingReportError, match="outside the declared groups"):
        _ = fr.foraging_values(study)


def test_a_missing_grid_stage_is_refused() -> None:
    # Given a record whose fit counts lack the prior-grid stage
    summary = _summary(LOSS)
    stages = cast(
        dict[str, object],
        cast(dict[str, object], summary["fit_counts"])["by_stage"],
    )
    del stages["belief_prior_grid"]
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    # Then the absent stage fails loudly
    with pytest.raises(fr.ForagingReportError, match="outside the declared groups"):
        _ = fr.foraging_values(study)


def test_analysis_count_comes_from_the_sensitivity_blocks() -> None:
    # Given a record with a fifth sensitivity analysis
    summary = _summary(LOSS)
    blocks = cast(dict[str, object], summary["sensitivity"])
    blocks["extra"] = _compact(LOSS, "B")
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    # Then the undeclared analysis is refused and not silently counted as four
    with pytest.raises(fr.ForagingReportError, match="declared set"):
        _ = fr.foraging_values(study)


def test_provenance_must_compare_from_the_design_first_session() -> None:
    # Given provenance that compares from another session than the design starts at
    provenance = _provenance()
    comparison = cast(dict[str, object], provenance["authors_comparison"])
    comparison["first_session"] = 27
    study = fr.ForagingStudy(ForagingModelResults(_summary(LOSS), {}), provenance)
    # When the values are built
    # Then the disagreement fails loudly
    with pytest.raises(fr.ForagingReportError, match="first session"):
        _ = fr.foraging_values(study)


def test_unique_weakest_recovery_rule_is_required() -> None:
    # Given a confusion matrix with two rules at the lowest share
    summary = _summary(LOSS)
    cast(dict[str, object], summary["recovery"])["confusion"] = [
        [2.0, 2.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 2.0, 2.0],
    ]
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    # Then the tie is refused, because the prose names one weakest rule
    with pytest.raises(fr.ForagingReportError, match="not unique"):
        _ = fr.foraging_values(study)


def test_recovery_rows_must_hold_equally_many_refits() -> None:
    # Given a confusion matrix whose rows differ in size
    summary = _summary(LOSS)
    cast(dict[str, object], summary["recovery"])["confusion"] = [
        [3.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 4.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 4.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 2.0, 1.0],
    ]
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    # Then the unequal weighting is refused
    with pytest.raises(fr.ForagingReportError, match="equally many"):
        _ = fr.foraging_values(study)


def test_median_variants_report_their_gap_and_ordering() -> None:
    # Given extended errors 1 to 5 and censored errors that differ from them
    summary = _summary(LOSS)
    median = cast(dict[str, dict[str, object]], summary)["simulated_median_check"]
    censored = cast(dict[str, object], median["censored"])

    def tokens_with(errors: dict[str, float]) -> dict[str, str]:
        censored["errors"] = {
            rule: {"patch_weighted_abs_error_s": value}
            for rule, value in errors.items()
        }
        study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
        return {v.key: v.rendered for v in fr.foraging_values(study)}

    close = tokens_with({"N": 1.0, "T": 2.5, "H": 3.0, "C": 4.0, "B": 6.0})
    # Then the gap is the largest absolute difference, |5 - 6| = 1
    assert close["foraging.median.variant_gap.max"] == "1.00"
    # And the rules keep their order, so the orderings agree
    assert close["foraging.median.variant_order"] == "identically"
    # And a censored error that moves a rule past the others changes the ordering
    moved = tokens_with({"N": 9.0, "T": 2.0, "H": 3.0, "C": 4.0, "B": 5.0})
    assert moved["foraging.median.variant_order"] == "differently"
    assert moved["foraging.median.variant_gap.max"] == "8.00"


def test_calibration_reading_refuses_a_record_it_would_misdescribe() -> None:
    # Given a record whose best-scoring rule is also the best calibrated
    summary = _summary(LOSS)
    block = cast(
        dict[str, dict[str, float]],
        cast(dict[str, object], summary[fr.WITHIN])["calibration_summary"],
    )
    block["error"]["B"] = 0.001
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    # When the values are built
    # Then the prose that contrasts the two is refused
    with pytest.raises(fr.ForagingReportError, match="best calibrated"):
        _ = fr.foraging_values(study)


def test_provenance_must_come_from_the_current_parser(tmp_path: Path) -> None:
    # Given a root whose parser differs from the one the provenance was bound to
    data = tmp_path / "data/empirical"
    data.mkdir(parents=True)
    (tmp_path / "src/synthesis").mkdir(parents=True)
    table = (ROOT / fr.TABLE).read_bytes()
    _ = (tmp_path / fr.TABLE).write_bytes(table)
    _ = (tmp_path / fr.PROVENANCE).write_bytes((ROOT / fr.PROVENANCE).read_bytes())
    _ = (tmp_path / fr.PARSER).write_bytes(b"changed parser\n")
    # When it is loaded
    # Then the mismatch is refused
    with pytest.raises(fr.ForagingReportError, match="different parser"):
        _ = fr.load_provenance(tmp_path)


def test_committed_table_matches_its_provenance() -> None:
    # Given the committed table and provenance
    provenance = cast(dict[str, object], json.loads((ROOT / fr.PROVENANCE).read_text()))
    # Then the table and the parser digests agree with the record
    assert (
        sha256((ROOT / fr.TABLE).read_bytes()).hexdigest() == provenance["table_sha256"]
    )
    assert (
        sha256((ROOT / fr.PARSER).read_bytes()).hexdigest()
        == provenance["parser_sha256"]
    )
    # And the loader accepts the committed pair and finds the earliest session
    loaded = fr.load_provenance(ROOT)
    table = load_patch_table(ROOT / fr.TABLE)
    assert loaded["table_first_session"] == int(table.session.min())
    # And the table counts agree with the provenance counts
    assert table.size == provenance["patches_kept"]
    environments = cast(list[dict[str, object]], provenance["environments"])
    assert len(environments) == int(table.environment_id.max()) + 1
    for index, entry in enumerate(environments):
        assert int(np.count_nonzero(np.equal(table.environment_id, index))) == cast(
            int, entry["patches"]
        )
    sessions = cast(list[dict[str, object]], provenance["sessions"])
    kept = {
        (str(item["animal"]), int(cast(int, item["session"])))
        for item in sessions
        if cast(int, item["kept_patches"]) > 0
    }
    pairs = np.unique(np.stack([table.animal_code, table.session]), axis=1)
    assert pairs.shape[1] == len(kept)
    for name, session in kept:
        code = table.animals.index(name)
        here = np.logical_and(
            np.equal(table.animal_code, code), np.equal(table.session, session)
        )
        assert bool(np.any(here))
    # And the kept patches of the sessions sum to the table size
    assert sum(cast(int, item["kept_patches"]) for item in sessions) == table.size


def test_early_session_value_and_its_guards() -> None:
    # Given the hand-built record, the earliest session is named
    assert _tokens(LOSS)["foraging.sens.early.first_session"] == "22"
    # And a table that reaches below the early bound or not below the primary is refused
    for first in (0, 26):
        provenance = _provenance()
        provenance["table_first_session"] = first
        study = fr.ForagingStudy(ForagingModelResults(_summary(LOSS), {}), provenance)
        with pytest.raises(fr.ForagingReportError, match="session"):
            _ = fr.foraging_values(study)


def test_high_forecast_and_long_stay_values_follow_the_record() -> None:
    # Given the hand-built record
    tokens = _tokens(LOSS)
    # Then the rules with a high bin over-predict there and the rest have none
    assert tokens["foraging.calibration.high.rules"] == "3"
    assert tokens["foraging.calibration.high.others"] == "2"
    assert tokens["foraging.calibration.high.gap"] == "0.100"
    # And a bin that does not over-predict is refused
    summary = _summary(LOSS)
    within = cast(
        dict[str, dict[str, dict[str, dict[str, dict[str, list[float]]]]]], summary
    )
    within[fr.WITHIN]["rules"]["T"]["calibration"]["observed"] = [0.1, 0.4, 0.5]
    study = fr.ForagingStudy(ForagingModelResults(summary, {}), _provenance())
    with pytest.raises(fr.ForagingReportError, match="over-predict"):
        _ = fr.foraging_values(study)
