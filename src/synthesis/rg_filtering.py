"""Joint observation and retained-state error in a finite generator reduction.

The report channels and initial fine laws are extracted from the authored GNN file
``models/rg_filter_channel.md``. Each generator is checked against them, and the
five error terms are relative entropies of finite joint laws computed from those
tables, not further conditioning.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

import numpy as np
from scipy.linalg import expm

from .probability import FloatArray, ProbabilityError, kl_divergence, probability
from .rg_filter_model import FilterChannelModel, load_filter_model
from .rg_memory import maximum
from .rg_memory_design import RGMemoryConfig, memory_cases
from .rg_study import RGConfig
from .rg_survival import SupportStatus

FILTER_CASES: Final = (
    "Closed control",
    "Forecast only",
    "Emission only",
    "Combined approximations",
    "Masked posterior",
)


class FilterTerm(IntEnum):
    JOINT = 0
    FORECAST = 1
    EMISSION = 2
    EVIDENCE = 3
    POSTERIOR = 4


def _conditional_error(
    exact: FloatArray, reduced: FloatArray, mass: FloatArray
) -> float:
    """Average only supported exact rows; undefined reduced rows contribute infinity."""
    reduced_mass: FloatArray = np.sum(reduced, axis=1)
    total = 0.0
    for row in range(mass.size):
        weight = mass.item(row)
        if weight == 0:
            continue
        if reduced_mass.item(row) == 0:
            return float(np.inf)
        exact_row: FloatArray = np.take(exact, [row], axis=0).ravel()
        reduced_row: FloatArray = np.take(reduced, [row], axis=0).ravel()
        total += weight * kl_divergence(
            exact_row / weight, reduced_row / reduced_mass.item(row)
        )
    return total


@dataclass(frozen=True, slots=True)
class JointBudgetResult:
    status: SupportStatus
    values: FloatArray
    undefined_forecast_rows: tuple[int, ...]
    undefined_evidence_rows: tuple[int, ...]


def supported_joint_information_budget(
    exact: FloatArray, reduced: FloatArray
) -> JointBudgetResult:
    """Retain undefined conditional domains beside the extended-real KL budget."""
    if exact.ndim != 2 or exact.shape != reduced.shape or min(exact.shape) == 0:
        raise ProbabilityError("joint laws must be nonempty matching matrices")
    _ = probability(exact.ravel())
    _ = probability(reduced.ravel())
    exact_rows: FloatArray = np.sum(exact, axis=1)
    reduced_rows: FloatArray = np.sum(reduced, axis=1)
    rows = tuple(
        i
        for i in range(exact.shape[0])
        if exact_rows.item(i) == 0 or reduced_rows.item(i) == 0
    )
    columns = tuple(
        i
        for i in range(exact.shape[1])
        if np.sum(exact[:, i]) == 0 or np.sum(reduced[:, i]) == 0
    )
    values = joint_information_budget(exact, reduced)
    values.setflags(write=False)
    status = (
        SupportStatus.DISJOINT_SUPPORT_INFINITE_KL
        if np.isinf(values.item(0))
        else SupportStatus.EXACT_ZERO_EVIDENCE
        if rows or columns
        else SupportStatus.POSITIVE_SUPPORT
    )
    return JointBudgetResult(status, values, rows, columns)


def joint_information_budget(exact: FloatArray, reduced: FloatArray) -> FloatArray:
    """Joint, forecast, emission, evidence and posterior errors, all in nats."""
    forecast: FloatArray = np.sum(exact, axis=1)
    reduced_forecast: FloatArray = np.sum(reduced, axis=1)
    evidence: FloatArray = np.sum(exact, axis=0)
    reduced_evidence: FloatArray = np.sum(reduced, axis=0)
    return np.array(
        [
            kl_divergence(exact.ravel(), reduced.ravel()),
            kl_divergence(forecast, reduced_forecast),
            _conditional_error(exact, reduced, forecast),
            kl_divergence(evidence, reduced_evidence),
            _conditional_error(exact.T, reduced.T, evidence),
        ]
    )


def filtering_diagnostics(
    config: RGConfig,
    settings: RGMemoryConfig,
    channels: FilterChannelModel | None = None,
) -> dict[str, FloatArray]:
    """Compare joint laws with the initial and post-forecast reference lifts.

    Channels and initial laws come from the extracted filter model; both reference
    generators are refused unless they match its stationary law and blocks.
    """
    authored = load_filter_model() if channels is None else channels
    reductions = dict(memory_cases(config, settings))
    exact, slip = reductions["exact"], reductions["initial_slip"]
    authored.check_generator(exact)
    authored.check_generator(slip)
    block, hidden = authored.block_channel, authored.hidden_channel
    one_block, opposing = authored.block_law, authored.opposing_law
    protocols = (
        (exact, one_block, block),
        (slip, one_block, block),
        (exact, one_block, hidden),
        (slip, one_block, hidden),
        (exact, opposing, hidden),
    )
    grid = (0.0, *config.times)
    joints: FloatArray = np.empty((len(protocols), len(grid), 2, 2))
    approximations: FloatArray = np.empty_like(joints)
    budgets: FloatArray = np.empty((len(protocols), len(grid), len(FilterTerm)))
    for case, (model, law, channel) in enumerate(protocols):
        lifted: FloatArray = model.lifting @ (model.aggregation @ law)
        reference_emission: FloatArray = (channel @ model.lifting).T
        for i, time in enumerate(grid):
            transition: FloatArray = expm(time * model.time_scale * model.fine)
            forecast: FloatArray = transition @ law
            joint: FloatArray = (model.aggregation * forecast) @ channel.T
            reduced_mass: FloatArray = model.aggregation @ transition @ lifted
            approximate: FloatArray = reduced_mass[:, None] * reference_emission
            joints[case, i] = joint
            approximations[case, i] = approximate
            budgets[case, i] = joint_information_budget(joint, approximate)
    return {
        "filter_times": np.asarray(grid),
        "filter_exact_joint": joints,
        "filter_reduced_joint": approximations,
        "filter_budget": budgets,
    }


def _term(budget: FloatArray, term: FilterTerm) -> FloatArray:
    return np.take(budget, [term], axis=2).squeeze(axis=2)


def filtering_checks(arrays: Mapping[str, FloatArray]) -> dict[str, float]:
    budget = arrays["filter_budget"]
    joint = _term(budget, FilterTerm.JOINT)
    forecast = _term(budget, FilterTerm.FORECAST)
    emission = _term(budget, FilterTerm.EMISSION)
    evidence = _term(budget, FilterTerm.EVIDENCE)
    posterior = _term(budget, FilterTerm.POSTERIOR)
    return {
        "filter_forecast_chain_error": maximum(joint - forecast - emission),
        "filter_evidence_chain_error": maximum(joint - evidence - posterior),
        "filter_block_emission_error": maximum(np.take(emission, [0, 1], axis=0)),
        "filter_closed_forecast_error": maximum(np.take(forecast, [0, 2, 4], axis=0)),
        "filter_masked_evidence_error": abs(evidence.item((4, 0))),
    }
