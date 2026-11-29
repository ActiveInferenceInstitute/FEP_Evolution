"""A passive finite observation experiment and its independent rational oracle."""

from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction as F
from itertools import product
from math import comb
from typing import Final

import numpy as np

from .probability import FloatArray, ProbabilityError, probability, stochastic
from .rg_memory import maximum

MODEL: Final = "first_exit_observation.md"
SEMANTICS: Final = "finite_categorical_observation_hmm"
CASES: Final = (
    "Proportional grades",
    "Phase-sensitive grades",
    "Differential detection",
)
STATE_COUNT: Final = 4
RECORD_COUNT: Final = 6
TARGET_COUNT: Final = 3
POSTERIOR_CASES: Final = 33
# Independent offspring draws per census. One mixed count between the absorbing
# counts requires exactly two draws, which the census law below checks.
OFFSPRING_DRAWS: Final = 2
if OFFSPRING_DRAWS != 2:
    raise ValueError("The census law has one mixed count, so it needs two draws")


class ObservationRecord(IntEnum):
    GRADE_A = 0
    GRADE_B = 1
    SEEN_LOSS = 2
    SEEN_FIXATION = 3
    MISSING = 4
    IMPOSSIBLE = 5
    CONFIRMED_MIXED = 6
    MERGED_LOSS = 7
    MERGED_FIXATION = 8
    MERGED_MISSING = 9
    DETECTED_EXIT = 10
    NO_DETECTED_EXIT = 11


# Concatenated row families for full, split-merged and binary recording.
RECORD_GROUPS: Final = (
    (0,),
    (1,),
    (2,),
    (3,),
    (4,),
    (5,),
    (0, 1),
    (2,),
    (3,),
    (4,),
    (2, 3),
    (0, 1, 4),
)
FAMILIES: Final = (slice(0, 6), slice(6, 10), slice(10, 12))
TARGET_BIN: Final = (0, 0, 1, 2)


@dataclass(frozen=True, slots=True)
class ObservationDesign:
    initial: FloatArray
    transition: FloatArray
    likelihoods: FloatArray

    def __post_init__(self) -> None:
        if (
            self.initial.shape != (STATE_COUNT,)
            or self.transition.shape != (STATE_COUNT, STATE_COUNT)
            or self.likelihoods.shape != (len(CASES), RECORD_COUNT, STATE_COUNT)
        ):
            raise ProbabilityError("Unexpected passive census or record carrier")
        _ = probability(self.initial, name="census preparation")
        _ = stochastic(self.transition, name="census transition")
        for case in range(self.likelihoods.shape[0]):
            channel: FloatArray = np.take(self.likelihoods, [case], axis=0).squeeze(
                axis=0
            )
            _ = stochastic(channel, name="record likelihood")


@dataclass(frozen=True, slots=True)
class ObservationWitness:
    initial: FloatArray
    transition: FloatArray
    likelihoods: FloatArray
    unobserved_prior: FloatArray
    unobserved_forecast: FloatArray
    evidence: FloatArray
    posterior: FloatArray
    forecast: FloatArray
    vfe_slack: FloatArray

    @property
    def arrays(self) -> dict[str, FloatArray]:
        return {
            "initial": self.initial,
            "transition": self.transition,
            "likelihoods": self.likelihoods,
            "unobserved_prior": self.unobserved_prior,
            "unobserved_forecast": self.unobserved_forecast,
            "evidence": self.evidence,
            "posterior": self.posterior,
            "forecast": self.forecast,
            "vfe_slack": self.vfe_slack,
        }


def aggregate_outcome(law: FloatArray) -> FloatArray:
    """Retain mixed, loss and fixation, marginalizing over the two live phases."""
    return np.asarray((law.item(0) + law.item(1), law.item(2), law.item(3)))


def record_likelihoods(channel: FloatArray) -> FloatArray:
    """Push forward one detailed emission table along the declared record maps."""
    return np.stack(
        [np.take(channel, rows, axis=0).sum(axis=0) for rows in RECORD_GROUPS]
    )


def _census_probability(destination: int, source: int) -> F:
    if source >= 2:
        return F(int(destination == source))
    parent = (F(1, 2), F(1, 4))[source]
    if destination == 2:
        return (1 - parent) ** OFFSPRING_DRAWS
    if destination == 3:
        return parent**OFFSPRING_DRAWS
    next_phase0 = (F(3, 4), F(1, 3))[source]
    phase = next_phase0 if destination == 0 else 1 - next_phase0
    mixed = comb(OFFSPRING_DRAWS, 1) * parent * (1 - parent) ** (OFFSPRING_DRAWS - 1)
    return mixed * phase


def exact_census_transition() -> tuple[tuple[F, ...], ...]:
    """Exact next-state by previous-state kernel for the two-offspring census."""
    return tuple(
        tuple(_census_probability(destination, source) for source in range(STATE_COUNT))
        for destination in range(STATE_COUNT)
    )


def _emission(case: int, state: int) -> tuple[F, ...]:
    """Generate record probabilities from attendance and grade laws."""
    if state < 2:
        grade_a = F(1, 2) if case == 0 else (F(2, 3), F(1, 3))[state]
        return (F(3, 4) * grade_a, F(3, 4) * (1 - grade_a), F(0), F(0), F(1, 4), F(0))
    detection = F(3, 4) if case < 2 else (F(43, 64), F(61, 64))[state - 2]
    observed_loss = detection if state == 2 else F(0)
    observed_fixation = detection if state == 3 else F(0)
    return (F(0), F(0), observed_loss, observed_fixation, 1 - detection, F(0))


def exact_observation_witness() -> ObservationWitness:
    """Enumerate joint paths with fractions before normalizing any record."""
    states = range(STATE_COUNT)
    targets = range(TARGET_COUNT)
    initial = (F(1, 2), F(1, 2), F(0), F(0))
    transition = exact_census_transition()
    emissions = tuple(
        tuple(_emission(case, state) for state in states) for case in range(len(CASES))
    )
    path_weights = tuple(
        (
            at_record,
            TARGET_BIN[future],
            initial[start]
            * transition[at_record][start]
            * transition[future][at_record],
        )
        for start, at_record, future in product(states, repeat=3)
    )
    unobserved_prior = [
        sum((weight for state, _, weight in path_weights if state == x), F(0))
        for x in states
    ]
    unobserved_forecast = [
        sum((weight for _, target, weight in path_weights if target == z), F(0))
        for z in targets
    ]
    evidence: FloatArray = np.zeros((len(CASES), len(RECORD_GROUPS)))
    posterior: FloatArray = np.zeros((*evidence.shape, STATE_COUNT))
    forecast: FloatArray = np.zeros((*evidence.shape, TARGET_COUNT))
    for case, channel in enumerate(emissions):
        for record, detailed in enumerate(RECORD_GROUPS):
            joint = [[F(0) for _ in targets] for _ in states]
            for state, target, weight in path_weights:
                joint[state][target] += weight * sum(
                    (channel[state][y] for y in detailed), F(0)
                )
            total = sum((x for row in joint for x in row), F(0))
            evidence[case, record] = float(total)
            if total:
                posterior[case, record] = [
                    float(sum(row, F(0)) / total) for row in joint
                ]
                forecast[case, record] = [
                    float(sum((joint[x][z] for x in states), F(0)) / total)
                    for z in targets
                ]
    return ObservationWitness(
        np.asarray(initial, dtype=np.float64),
        np.asarray(transition, dtype=np.float64),
        np.asarray(emissions, dtype=np.float64).transpose(0, 2, 1),
        np.asarray(unobserved_prior, dtype=np.float64),
        np.asarray(unobserved_forecast, dtype=np.float64),
        evidence,
        posterior,
        forecast,
        np.zeros_like(evidence),
    )


def check_observation_arrays(witness: ObservationWitness) -> float:
    """Check actual support, numeric error and declared experiment against the oracle."""
    expected = exact_observation_witness()
    errors: list[float] = []
    for (name, values), reference in zip(
        witness.arrays.items(), expected.arrays.values(), strict=True
    ):
        if values.shape != reference.shape or not np.all(np.isfinite(values)):
            raise ProbabilityError(f"Invalid observation evidence array: {name}")
        if name != "vfe_slack" and not np.array_equal(
            np.equal(values, 0), np.equal(reference, 0)
        ):
            raise ProbabilityError(f"Observed record support differs in {name}")
        errors.append(maximum(values - reference))
    error = max(errors)
    if error > 1e-10:
        raise ProbabilityError(
            "Passive observation differs from the rational census oracle"
        )
    for family in FAMILIES:
        if not np.allclose(
            witness.evidence[:, family].sum(axis=1), 1.0, rtol=0, atol=1e-10
        ):
            raise ProbabilityError("Record family does not preserve mass")
    return error
