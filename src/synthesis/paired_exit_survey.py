"""Finite paired detections and an independent rational census oracle."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from typing import Final, cast

import numpy as np

from .observation_sufficiency import (
    STATE_COUNT,
    TARGET_BIN,
    TARGET_COUNT,
    exact_census_transition,
)
from .probability import FloatArray, ProbabilityError, probability, stochastic
from .rg_memory import maximum

MODEL: Final = "paired_exit_survey.md"
SEMANTICS: Final = "finite_paired_observation_hmm"
CASES: Final = ("Independent reads", "Dependent reads")
REPORTS: Final = ("none", "loss", "fixation")
CAUSES: Final = (1, 2)
DOUBLE_MISS: Final = 0
RECORD_COUNT: Final = len(REPORTS) ** 2
POSTERIOR_CASES: Final = 22

PAIRS: Final = tuple(
    (first, second) for first in range(len(REPORTS)) for second in range(len(REPORTS))
)
RECORD_GROUPS: Final = tuple((i,) for i in range(RECORD_COUNT)) + tuple(
    tuple(
        i
        for i, (first, second) in enumerate(PAIRS)
        if (first > 0, second > 0) == detections
    )
    for detections in product((False, True), repeat=2)
)


@dataclass(frozen=True, slots=True)
class PairedSurveyDesign:
    prior: FloatArray
    transition: FloatArray
    likelihoods: FloatArray

    def __post_init__(self) -> None:
        if (
            self.prior.shape != (len(CASES), STATE_COUNT)
            or self.transition.shape != (STATE_COUNT, STATE_COUNT)
            or self.likelihoods.shape != (len(CASES), RECORD_COUNT, STATE_COUNT)
        ):
            raise ProbabilityError("Unexpected paired survey carrier")
        _ = stochastic(self.transition, name="paired survey forecast transition")
        for arm in range(len(CASES)):
            _ = probability(cast(FloatArray, self.prior[arm]), name="survey prior")
            _ = stochastic(
                cast(FloatArray, self.likelihoods[arm]), name="paired survey likelihood"
            )


@dataclass(frozen=True, slots=True)
class PairedSurveyWitness:
    prior: FloatArray
    transition: FloatArray
    likelihoods: FloatArray
    evidence: FloatArray
    posterior: FloatArray
    forecast: FloatArray
    vfe_slack: FloatArray
    ascertainment: FloatArray
    recovered_prevalence: FloatArray
    loss_prevalence_bounds: FloatArray
    next_loss_bounds: FloatArray

    @property
    def arrays(self) -> dict[str, FloatArray]:
        return {
            "prior": self.prior,
            "transition": self.transition,
            "likelihoods": self.likelihoods,
            "evidence": self.evidence,
            "posterior": self.posterior,
            "forecast": self.forecast,
            "vfe_slack": self.vfe_slack,
            "ascertainment": self.ascertainment,
            "recovered_prevalence": self.recovered_prevalence,
            "loss_prevalence_bounds": self.loss_prevalence_bounds,
            "next_loss_bounds": self.next_loss_bounds,
        }


def paired_record_likelihoods(detailed: FloatArray) -> FloatArray:
    """Push the detailed pair alphabet through the cause-blind binary readout."""
    return np.stack(
        [np.take(detailed, rows, axis=0).sum(axis=0) for rows in RECORD_GROUPS]
    )


def paired_survey_summary(
    design: PairedSurveyDesign,
    evidence: FloatArray,
    posterior: FloatArray,
    forecast: FloatArray,
    vfe_slack: FloatArray,
) -> PairedSurveyWitness:
    """Calculate recovered and partially identified quantities from joint records."""
    ascertainment: FloatArray = np.asarray(
        [
            [
                (
                    sum(
                        evidence.item(arm, i)
                        for i, (a, _) in enumerate(PAIRS)
                        if a == cause
                    ),
                    sum(
                        evidence.item(arm, i)
                        for i, (_, b) in enumerate(PAIRS)
                        if b == cause
                    ),
                    evidence.item(arm, PAIRS.index((cause, cause))),
                )
                for cause in CAUSES
            ]
            for arm in range(len(CASES))
        ],
        dtype=np.float64,
    )
    if np.any(ascertainment[:, :, 2] <= 0):
        raise ProbabilityError(
            "Paired prevalence recovery requires positive joint detection"
        )
    recovered: FloatArray = (
        ascertainment[:, :, 0] * ascertainment[:, :, 1] / ascertainment[:, :, 2]
    )
    # With known both mixed masses and total exit mass, arbitrary dependence
    # leaves each cause's observed union as its sharp minimum prevalence.
    seen_either: FloatArray = (
        ascertainment[0, :, :2].sum(axis=-1) - ascertainment[0, :, 2]
    )
    total_exit = design.prior.item(0, 2) + design.prior.item(0, 3)
    loss_bounds: FloatArray = np.asarray(
        (seen_either.item(0), total_exit - seen_either.item(1)), dtype=np.float64
    )
    mix_to_loss = sum(
        design.prior.item(0, s) * design.transition.item(2, s) for s in range(2)
    )
    next_loss_bounds: FloatArray = (
        mix_to_loss + loss_bounds - seen_either.item(0)
    ) / evidence.item(0, DOUBLE_MISS)
    return PairedSurveyWitness(
        design.prior,
        design.transition,
        design.likelihoods,
        evidence,
        posterior,
        forecast,
        vfe_slack,
        ascertainment,
        recovered,
        loss_bounds,
        next_loss_bounds,
    )


def _reference_likelihood(pair: tuple[int, int], state: int, positive_cell: F) -> F:
    """The exact cohort likelihood under no false positives for either read."""
    if state < 2:
        return F(int(pair == (0, 0)))
    cause = TARGET_BIN[state]
    if pair == (0, 0):
        return 1 - 3 * positive_cell
    if all(report in (0, cause) for report in pair):
        return positive_cell
    return F(0)


INDEPENDENT_PRIOR: Final = (F(1, 4), F(3, 16), F(13, 32), F(5, 32))
REALLOCATION: Final = F(1, 32)
SENSITIVITY: Final = F(1, 2)
CELL_DECIMALS: Final = 1
"""Decimals of a percentage point in each probability the paired-survey figure prints.

The figure format and the manuscript caption that names the rounding both derive from
this constant."""


def exact_paired_survey_witness() -> PairedSurveyWitness:
    """Enumerate the report and next-census joint law using rational arithmetic."""
    states = range(STATE_COUNT)
    targets = range(TARGET_COUNT)
    transition = exact_census_transition()
    independent_prior = INDEPENDENT_PRIOR
    reallocation = REALLOCATION
    dependent_prior = (
        independent_prior[0],
        independent_prior[1],
        independent_prior[2] + reallocation,
        independent_prior[3] - reallocation,
    )
    priors = (independent_prior, dependent_prior)
    sensitivity = SENSITIVITY
    likelihoods = tuple(
        tuple(
            tuple(
                _reference_likelihood(
                    pair,
                    state,
                    sensitivity**2 * independent_prior[state] / prior[state],
                )
                for state in states
            )
            for pair in PAIRS
        )
        for prior in priors
    )
    evidence: FloatArray = np.zeros((len(CASES), len(RECORD_GROUPS)))
    posterior: FloatArray = np.zeros((*evidence.shape, STATE_COUNT))
    forecast: FloatArray = np.zeros((*evidence.shape, TARGET_COUNT))
    for arm, (prior, channel) in enumerate(zip(priors, likelihoods, strict=True)):
        for record, rows in enumerate(RECORD_GROUPS):
            joint = [[F(0) for _ in targets] for _ in states]
            for latent, future, row in product(states, states, rows):
                joint[latent][TARGET_BIN[future]] += (
                    prior[latent] * channel[row][latent] * transition[future][latent]
                )
            total = sum((mass for row in joint for mass in row), F(0))
            evidence[arm, record] = float(total)
            if total:
                posterior[arm, record] = [
                    float(sum(row, F(0)) / total) for row in joint
                ]
                forecast[arm, record] = [
                    float(sum((joint[s][target] for s in states), F(0)) / total)
                    for target in targets
                ]
    design = PairedSurveyDesign(
        np.asarray(priors, dtype=np.float64),
        np.asarray(transition, dtype=np.float64),
        np.asarray(likelihoods, dtype=np.float64),
    )
    return paired_survey_summary(
        design, evidence, posterior, forecast, np.zeros_like(evidence)
    )


def check_paired_survey_arrays(witness: PairedSurveyWitness) -> float:
    """Verify all retained laws, support and derived recovery against the oracle."""
    errors: list[float] = []
    expected = exact_paired_survey_witness()
    for (name, values), reference in zip(
        witness.arrays.items(), expected.arrays.values(), strict=True
    ):
        if values.shape != reference.shape or not np.all(np.isfinite(values)):
            raise ProbabilityError(f"Invalid paired survey evidence array: {name}")
        if name != "vfe_slack" and not np.array_equal(
            np.equal(values, 0), np.equal(reference, 0)
        ):
            raise ProbabilityError(f"Paired survey support differs in {name}")
        errors.append(maximum(values - reference))
    error = max(errors)
    if error > 1e-10:
        raise ProbabilityError("Paired survey differs from the rational census oracle")
    return error
