"""Relative entropy split across a hard partition of a finite process."""

from collections.abc import Mapping
from math import exp

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import expm

from .probability import FloatArray, ProbabilityError, kl_divergence, probability
from .renormalization import GeneratorRG
from .rg_memory import maximum
from .rg_memory_design import RGMemoryConfig, memory_cases
from .rg_study import RGConfig


def partition_relative_entropy(
    reduction: GeneratorRG, law: ArrayLike
) -> tuple[float, float, float]:
    """Fine, retained and within-block KL relative to a positive stationary law.

    The output of renormalize supplies the deterministic partition and its
    matching conditional lift. A block with no law mass contributes zero.
    """
    fine = probability(law, name="fine law")
    if fine.shape != reduction.stationary.shape:
        raise ProbabilityError("entropy law must match the fine carrier")
    aggregate: FloatArray = reduction.aggregation @ fine
    coarse_stationary: FloatArray = reduction.aggregation @ reduction.stationary
    conditional: FloatArray = reduction.lifting @ aggregate
    return (
        kl_divergence(fine, reduction.stationary),
        kl_divergence(aggregate, coarse_stationary),
        kl_divergence(fine, conditional),
    )


def entropy_diagnostics(
    config: RGConfig, settings: RGMemoryConfig
) -> dict[str, FloatArray]:
    """Evaluate a stationary-visible slip, a lifted law, and hard closure."""
    cases = dict(memory_cases(config, settings))
    slip, exact = cases["initial_slip"], cases["exact"]
    hidden: FloatArray = np.asarray([0.125, -0.125, 0.0, 0.0])
    coarse: FloatArray = np.asarray([0.75, 0.25])
    preparations = (
        (slip, slip.stationary + hidden),
        (slip, slip.lifting @ coarse),
        (exact, exact.lifting @ coarse + hidden),
    )
    grid = (0.0, *config.times)
    times: FloatArray = np.asarray(grid)
    budgets: FloatArray = np.empty((len(preparations), times.size, 3))
    fine_laws: FloatArray = np.empty((len(preparations), times.size, 4))
    for case, (model, initial) in enumerate(preparations):
        q: FloatArray = model.time_scale * model.fine
        for index, time in enumerate(grid):
            law: FloatArray = expm(time * q) @ initial
            fine_laws[case, index] = law
            budgets[case, index] = partition_relative_entropy(model, law)
    visible_shift: FloatArray = np.asarray(
        [
            0.5
            * settings.initial_slip_epsilon
            * slip.time_scale
            * t
            * exp(-4 * slip.time_scale * t)
            for t in grid
        ]
    )
    return {
        "entropy_times": times,
        "entropy_fine_laws": fine_laws,
        "entropy_budget": budgets,
        "entropy_slip_reference": np.column_stack(
            (0.5 + visible_shift, 0.5 - visible_shift)
        ),
    }


def entropy_checks(arrays: Mapping[str, FloatArray]) -> dict[str, float]:
    """Bound numerical violations and compare direct propagation with the slip formula."""
    budgets = arrays["entropy_budget"]
    fine: FloatArray = np.take(budgets, [0], axis=2).squeeze(axis=2)
    retained: FloatArray = np.take(budgets, [1], axis=2).squeeze(axis=2)
    hidden: FloatArray = np.take(budgets, [2], axis=2).squeeze(axis=2)
    controls: FloatArray = np.take(retained, [1, 2], axis=0)
    lifted: FloatArray = np.take(hidden, [1], axis=0).squeeze(axis=0)
    slip_fine: FloatArray = np.take(arrays["entropy_fine_laws"], [0], axis=0).squeeze(
        axis=0
    )
    slip_visible: FloatArray = slip_fine.reshape((-1, 2, 2)).sum(axis=2)
    return {
        "entropy_chain_rule_error": maximum(fine - retained - hidden),
        "entropy_fine_increase": max(0.0, float(np.max(np.diff(fine, axis=1)))),
        "entropy_control_increase": max(0.0, float(np.max(np.diff(controls, axis=1)))),
        "entropy_lift_hidden_error": maximum(lifted),
        "entropy_slip_analytic_error": maximum(
            slip_visible - arrays["entropy_slip_reference"]
        ),
    }


def entropy_summary(arrays: Mapping[str, FloatArray]) -> dict[str, float]:
    """Tabulate the signed endpoint budget at the largest sampled visible gain."""
    budgets = arrays["entropy_budget"]
    first_case: FloatArray = np.take(budgets, [0], axis=0).squeeze(axis=0)
    visible: FloatArray = np.take(first_case, [1], axis=1).squeeze(axis=1)
    at = int(np.argmax(visible))
    return {
        "peak_time": arrays["entropy_times"].item(at),
        "initial_coarse_kl": budgets.item((0, 0, 1)),
        "visible_gain": budgets.item((0, at, 1)) - budgets.item((0, 0, 1)),
        "hidden_loss": budgets.item((0, 0, 2)) - budgets.item((0, at, 2)),
        "fine_contraction": budgets.item((0, 0, 0)) - budgets.item((0, at, 0)),
    }
