"""Retained observation evidence and source-bound manuscript values."""

from fractions import Fraction
from pathlib import Path
from typing import cast

import numpy as np
from numpy.lib.npyio import NpzFile

from .manuscript import ManuscriptValue
from .observation_sufficiency import (
    CASES,
    ObservationRecord,
    ObservationWitness,
    check_observation_arrays,
)
from .probability import FloatArray, ProbabilityError

ARTIFACT = "gnn-audit/first_exit_observation.npz"


def load_observation_evidence(path: Path) -> ObservationWitness:
    """Read and independently replay an archive without native GNN or upstream files."""
    with path.open("rb") as stream:
        archive = cast("NpzFile[np.float64]", np.load(stream, allow_pickle=False))
        with archive:
            keys = tuple(ObservationWitness.__dataclass_fields__)
            if len(archive.files) != len(keys) or set(archive.files) != set(keys):
                raise ProbabilityError(
                    "Observation evidence has an unexpected array roster"
                )
            values: dict[str, FloatArray] = {key: archive[key] for key in keys}
            if any(array.dtype != np.float64 for array in values.values()):
                raise ProbabilityError("Observation evidence arrays must be float64")
    witness = ObservationWitness(**values)
    _ = check_observation_arrays(witness)
    return witness


def _forecast_cell(
    witness: ObservationWitness, case: int, record: ObservationRecord
) -> str:
    if witness.evidence.item(case, record) == 0:
        return "undefined"
    return ", ".join(
        f"{witness.forecast.item(case, record, target):.6f}"
        for target in range(witness.forecast.shape[-1])
    )


def observation_values(
    witness: ObservationWitness, native_calls: int
) -> tuple[ManuscriptValue, ...]:
    """Summarize the parent record, phase sensitivity and cause-specific ascertainment."""
    error = check_observation_arrays(witness)
    record = ObservationRecord
    grade_forecasts: FloatArray = witness.forecast[:, :2, :]
    merged_forecasts: FloatArray = witness.forecast[:, record.CONFIRMED_MIXED, :]
    grade_tv: FloatArray = np.max(
        0.5 * np.sum(np.abs(grade_forecasts - merged_forecasts[:, None, :]), axis=2),
        axis=1,
    )
    pair_tv: FloatArray = 0.5 * np.sum(
        np.abs(grade_forecasts[:, 0, :] - grade_forecasts[:, 1, :]), axis=1
    )
    columns = [
        (
            f"{witness.evidence.item(case, record.DETECTED_EXIT):.6f}",
            f"{witness.evidence.item(case, record.MISSING):.6f}",
            f"{witness.forecast.item(case, record.MISSING, 1):.6f}",
            _forecast_cell(witness, case, record.GRADE_A),
            _forecast_cell(witness, case, record.GRADE_B),
            f"{pair_tv.item(case):.6f}",
            f"{grade_tv.item(case):.6f}",
            _forecast_cell(witness, case, record.IMPOSSIBLE),
        )
        for case in range(len(CASES))
    ]
    labels = (
        "Detected exit",
        "Missing",
        "Next loss given missing",
        "Grade A (mixed, loss, fixation)",
        "Grade B (mixed, loss, fixation)",
        "Grade A/B TV",
        "Max grade-merge TV",
        "Impossible record forecast",
    )
    rows = [
        "| Observation readout | " + " | ".join(CASES) + " |",
        "|:---|" + "---:|" * len(CASES),
        *(
            f"| {label} | " + " | ".join(cells) + " |"
            for label, cells in zip(labels, zip(*columns, strict=True), strict=True)
        ),
    ]
    values = (
        ("table", "\n".join(rows), ARTIFACT),
        (
            "loss_detection",
            str(
                Fraction(
                    witness.likelihoods.item(2, record.SEEN_LOSS, 2)
                ).limit_denominator()
            ),
            ARTIFACT + ":likelihoods",
        ),
        (
            "fixation_detection",
            str(
                Fraction(
                    witness.likelihoods.item(2, record.SEEN_FIXATION, 3)
                ).limit_denominator()
            ),
            ARTIFACT + ":likelihoods",
        ),
        ("grade_control_tv", f"{grade_tv.item(0):.6f}", ARTIFACT + ":forecast"),
        ("grade_phase_tv", f"{grade_tv.item(1):.6f}", ARTIFACT + ":forecast"),
        (
            "detected_exit",
            f"{witness.evidence.item(0, record.DETECTED_EXIT):.6f}",
            ARTIFACT + ":evidence",
        ),
        (
            "missing_probability",
            f"{witness.evidence.item(0, record.MISSING):.6f}",
            ARTIFACT + ":evidence",
        ),
        (
            "mixed_confirmed",
            f"{np.sum(witness.posterior[0, record.CONFIRMED_MIXED, :2]).item():g}",
            ARTIFACT + ":posterior",
        ),
        (
            "mixed_no_detected_exit",
            f"{np.sum(witness.posterior[0, record.NO_DETECTED_EXIT, :2]).item():.6f}",
            ARTIFACT + ":posterior",
        ),
        (
            "loss_missing_control",
            f"{witness.forecast.item(0, record.MISSING, 1):.6f}",
            ARTIFACT + ":forecast",
        ),
        (
            "loss_missing_differential",
            f"{witness.forecast.item(2, record.MISSING, 1):.6f}",
            ARTIFACT + ":forecast",
        ),
        (
            "native_posterior_calls",
            str(native_calls),
            "gnn-audit/summary.json:" + Path(ARTIFACT).stem,
        ),
        ("maximum_native_error", f"{error:.3g}", ARTIFACT),
    )
    return tuple(
        ManuscriptValue("observation." + key, text, source)
        for key, text, source in values
    )
