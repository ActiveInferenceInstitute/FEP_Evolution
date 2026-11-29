"""Replay retained paired observations and assemble source-bound manuscript values."""

from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import cast

import numpy as np
from numpy.lib.npyio import NpzFile

from .manuscript import ManuscriptValue
from .paired_exit_survey import (
    CASES,
    CELL_DECIMALS,
    DOUBLE_MISS,
    MODEL,
    REALLOCATION,
    SENSITIVITY,
    PairedSurveyWitness,
    check_paired_survey_arrays,
)
from .probability import FloatArray, ProbabilityError

ARTIFACT = f"gnn-audit/{Path(MODEL).stem}.npz"


def load_paired_survey_evidence(path: Path) -> PairedSurveyWitness:
    """Check every recorded value against finite rational enumeration."""
    with path.open("rb") as stream:
        archive = cast("NpzFile[np.float64]", np.load(stream, allow_pickle=False))
        with archive:
            keys = tuple(PairedSurveyWitness.__dataclass_fields__)
            if len(archive.files) != len(keys) or set(archive.files) != set(keys):
                raise ProbabilityError(
                    "Paired survey evidence has an unexpected array roster"
                )
            arrays: dict[str, FloatArray] = {name: archive[name] for name in keys}
            if any(array.dtype != np.float64 for array in arrays.values()):
                raise ProbabilityError("Paired survey evidence arrays must be float64")
    witness = PairedSurveyWitness(**arrays)
    _ = check_paired_survey_arrays(witness)
    return witness


def _fraction(value: float) -> str:
    return str(Fraction(value).limit_denominator())


def _cell_resolution() -> str:
    """Rounding unit of the figure's printed probabilities, in percentage points."""
    step = Decimal(1).scaleb(-CELL_DECIMALS)
    return f"{step} percentage point" + ("" if step == 1 else "s")


def forecast_decision_limits(
    witness: PairedSurveyWitness,
) -> tuple[tuple[str, float, str], ...]:
    """Bound what any forecast based on the shared report law can achieve.

    A single loss forecast after a miss by every observer cannot be closer than half the gap
    to both declared models, and half the sharp interval width under arbitrary
    read dependence. The fixation overlap is the per-cohort chance of the double
    positive that the plug-in prevalence estimator divides by.
    """
    forecasts: FloatArray = witness.forecast[:, DOUBLE_MISS, 1]
    gap = abs(forecasts.item(1) - forecasts.item(0))
    width = witness.next_loss_bounds.item(1) - witness.next_loss_bounds.item(0)
    if gap <= 0 or width < gap:
        raise ProbabilityError("Paired survey forecasts do not bracket an ambiguity")
    overlap = witness.ascertainment.item(0, 1, 2)
    return (
        ("two_model_minimax_error", gap / 2, "forecast"),
        ("interval_minimax_error", width / 2, "next_loss_bounds"),
        ("fixation_overlap", overlap, "ascertainment"),
        ("fixation_no_overlap", 1 - overlap, "ascertainment"),
    )


def paired_survey_values(
    witness: PairedSurveyWitness, native_calls: int
) -> tuple[ManuscriptValue, ...]:
    """Show observable agreement, conditional recovery and the remaining ambiguity."""
    rows = [
        "| Protocol | True loss | True fixation | Joint loss | Joint fixation | Loss after a miss by every observer |",
        "|:----------------------------|-----------:|-----------:|-----------:|-----------:|-----------:|",
    ]
    for arm, name in enumerate(CASES):
        values = (
            witness.prior.item(arm, 2),
            witness.prior.item(arm, 3),
            witness.ascertainment.item(arm, 0, 2),
            witness.ascertainment.item(arm, 1, 2),
            witness.forecast.item(arm, DOUBLE_MISS, 1),
        )
        rows.append(f"| {name} | " + " | ".join(map(_fraction, values)) + " |")
    forecasts: FloatArray = witness.forecast[:, DOUBLE_MISS, :]
    reconstruction = (
        (
            "loss_recovered",
            witness.recovered_prevalence.item(0, 0),
            "recovered_prevalence",
        ),
        (
            "fixation_recovered",
            witness.recovered_prevalence.item(0, 1),
            "recovered_prevalence",
        ),
        ("double_miss", witness.evidence.item(0, DOUBLE_MISS), "evidence"),
        ("loss_forecast_independent", forecasts.item(0, 1), "forecast"),
        ("loss_forecast_dependent", forecasts.item(1, 1), "forecast"),
        (
            "loss_prevalence_lower",
            witness.loss_prevalence_bounds.item(0),
            "loss_prevalence_bounds",
        ),
        (
            "loss_prevalence_upper",
            witness.loss_prevalence_bounds.item(1),
            "loss_prevalence_bounds",
        ),
        ("loss_forecast_lower", witness.next_loss_bounds.item(0), "next_loss_bounds"),
        ("loss_forecast_upper", witness.next_loss_bounds.item(1), "next_loss_bounds"),
        (
            "forecast_tv",
            0.5
            * sum(
                abs(forecasts.item(0, z) - forecasts.item(1, z))
                for z in range(forecasts.shape[1])
            ),
            "forecast",
        ),
        ("true_loss_dependent", witness.prior.item(1, 2), "prior"),
        ("true_fixation_dependent", witness.prior.item(1, 3), "prior"),
        *forecast_decision_limits(witness),
    )
    return tuple(
        ManuscriptValue(f"paired.{key}", _fraction(value), f"{ARTIFACT}:{field}")
        for key, value, field in reconstruction
    ) + (
        ManuscriptValue(
            "paired.reallocation",
            str(REALLOCATION),
            "src/synthesis/paired_exit_survey.py:REALLOCATION",
        ),
        ManuscriptValue(
            "paired.sensitivity",
            str(SENSITIVITY),
            "src/synthesis/paired_exit_survey.py:SENSITIVITY",
        ),
        ManuscriptValue("paired.table", "\n".join(rows), ARTIFACT),
        ManuscriptValue(
            "paired.cell_resolution",
            _cell_resolution(),
            "src/synthesis/paired_exit_survey.py:CELL_DECIMALS",
        ),
        ManuscriptValue(
            "paired.native_posterior_calls",
            str(native_calls),
            "gnn-audit/summary.json:" + Path(MODEL).stem,
        ),
        ManuscriptValue(
            "paired.maximum_native_error",
            f"{check_paired_survey_arrays(witness):.3g}",
            ARTIFACT,
        ),
    )
