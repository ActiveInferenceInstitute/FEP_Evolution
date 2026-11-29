"""Design values of the persistent-phase census benchmark, read from its exact oracle.

The census transition and the record likelihoods are defined in
``observation_sufficiency``. This module reads them back as exact rationals, checks
that they have the structure the methods prose describes, and registers each
quoted value, so no design value is typed twice.
"""

from fractions import Fraction
from math import isqrt
from typing import Final

from .manuscript import ManuscriptValue
from .observation_sufficiency import (
    CASES,
    OFFSPRING_DRAWS,
    TARGET_COUNT,
    ObservationRecord,
    exact_census_transition,
    exact_observation_witness,
)

SOURCE: Final = "src/synthesis/observation_sufficiency.py:"
MIXED_PHASES: Final = (0, 1)
LOSS_STATE: Final = 2
FIXATION_STATE: Final = 3
BASELINE_CASE: Final = 0
PHASE_CASE: Final = 1
SMALLEST_DENOMINATOR_LIMIT: Final = 1000


def _exact(value: float) -> Fraction:
    exact = Fraction(value)
    if exact != exact.limit_denominator(SMALLEST_DENOMINATOR_LIMIT):
        raise ValueError(f"{value!r} is not an exact small rational")
    return exact


def _rational_root(value: Fraction) -> Fraction:
    root = Fraction(isqrt(value.numerator), isqrt(value.denominator))
    if root * root != value:
        raise ValueError("The census law must be a square of a parent probability")
    return root


def phase_design_values() -> tuple[ManuscriptValue, ...]:
    """Parent, persistence, grade and detection probabilities of the benchmark."""
    transition = exact_census_transition()
    parent = tuple(_rational_root(transition[FIXATION_STATE][s]) for s in MIXED_PHASES)
    if any(
        transition[LOSS_STATE][s] != (1 - parent[s]) ** OFFSPRING_DRAWS
        for s in MIXED_PHASES
    ):
        raise ValueError("Loss must be the chance that no draw is focal")
    persistence = tuple(
        transition[s][s] / (OFFSPRING_DRAWS * parent[s] * (1 - parent[s]))
        for s in MIXED_PHASES
    )
    witness = exact_observation_witness()
    if witness.forecast.shape[2] != TARGET_COUNT:
        raise ValueError("The forecast must cover every target category")
    likelihoods = witness.likelihoods
    grades = (ObservationRecord.GRADE_A, ObservationRecord.GRADE_B)
    baseline = {
        _exact(likelihoods.item(BASELINE_CASE, grade, phase))
        for grade in grades
        for phase in MIXED_PHASES
    }
    if len(baseline) != 1:
        raise ValueError("Baseline grades must be equally likely in either phase")
    first_phase = tuple(
        _exact(likelihoods.item(PHASE_CASE, grade, MIXED_PHASES[0])) for grade in grades
    )
    second_phase = tuple(
        _exact(likelihoods.item(PHASE_CASE, grade, MIXED_PHASES[1])) for grade in grades
    )
    if first_phase[0] <= first_phase[1] or second_phase != first_phase[::-1]:
        raise ValueError("Phase-sensitive grades must reverse between the phases")
    detection = {
        _exact(
            likelihoods.item(BASELINE_CASE, ObservationRecord.SEEN_LOSS, LOSS_STATE)
        ),
        _exact(
            likelihoods.item(
                BASELINE_CASE, ObservationRecord.SEEN_FIXATION, FIXATION_STATE
            )
        ),
    }
    if len(detection) != 1:
        raise ValueError("Baseline exits must be recognized equally often")
    entries = (
        ("parent_first", parent[0], "exact_census_transition"),
        ("parent_second", parent[1], "exact_census_transition"),
        ("persist_first", persistence[0], "exact_census_transition"),
        ("persist_second", persistence[1], "exact_census_transition"),
        ("baseline_grade", next(iter(baseline)), "exact_observation_witness"),
        ("phase_high", first_phase[0], "exact_observation_witness"),
        ("phase_low", first_phase[1], "exact_observation_witness"),
        ("baseline_detection", next(iter(detection)), "exact_observation_witness"),
        ("offspring", OFFSPRING_DRAWS, "OFFSPRING_DRAWS"),
        ("arms", len(CASES), "CASES"),
        ("targets", TARGET_COUNT, "TARGET_COUNT"),
    )
    return tuple(
        ManuscriptValue("witness.phase." + key, str(Fraction(value)), SOURCE + origin)
        for key, value, origin in entries
    )
