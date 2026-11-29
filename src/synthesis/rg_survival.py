"""Finite killed dynamics reveal which survival quantities a partition retains."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum, IntEnum
from fractions import Fraction
from itertools import product
from math import log
from typing import Final

import numpy as np

from .manuscript import ManuscriptValue
from .probability import (
    FloatArray,
    ProbabilityError,
    kl_divergence,
    probability,
    stochastic,
)
from .rg_memory import maximum

SURVIVAL_CASES: Final = (
    "Closed control",
    "Early high survival",
    "Early low survival",
    "Matched survivor readout",
    "Census cycle",
)
SURVIVAL_MAX_STEP: Final = 8

# Design values of the synthetic survival study. Each fine state is a hidden type
# within a living bin, ordered bin A first type, bin A second type, bin B first
# type, bin B second type; movement keeps the type and switches the bin.
MOVEMENT_SWITCH: Final = Fraction(1, 4)
CONTROL_SURVIVAL: Final = Fraction(7, 10)
HETEROGENEOUS_SURVIVAL: Final = (
    Fraction(9, 10),
    Fraction(1, 2),
    Fraction(3, 5),
    Fraction(4, 5),
)
# Survival depends on the type alone, so both bins carry the same type weights.
MATCHED_SURVIVAL: Final = HETEROGENEOUS_SURVIVAL[:2] * 2
CYCLE_SURVIVAL: Final = Fraction(3, 4)
CYCLE_LAG: Final = 2
"""Census at which the cycle control reads its fixed-lag and iterated predictions."""
CONSTRUCTIONS: Final = ("fine", "once per lag", "iterated")
"""Predictions the cycle control compares: exact, lagged and iterated reduction."""


def lifted_survival(survival: tuple[Fraction, ...]) -> tuple[Fraction, Fraction]:
    """Survival of each bin under the uniform lift over its two types."""
    if len(survival) != 4:
        raise ValueError("Survival must give one weight per fine state")
    return (survival[0] + survival[1]) / 2, (survival[2] + survival[3]) / 2


def _survival_design() -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    lifted = lifted_survival(HETEROGENEOUS_SURVIVAL), lifted_survival(MATCHED_SURVIVAL)
    if _movement_matrix().shape != (len(HETEROGENEOUS_SURVIVAL),) * 2:
        raise ValueError("Movement must act on every fine state of the design")
    if any(
        bin_survival != CONTROL_SURVIVAL for pair in lifted for bin_survival in pair
    ):
        raise ValueError("Both heterogeneous designs must lift to the control survival")
    return lifted


def _movement_matrix() -> FloatArray:
    stay, move = float(1 - MOVEMENT_SWITCH), float(MOVEMENT_SWITCH)
    matrix: FloatArray = np.array(
        [
            [stay, 0.0, move, 0.0],
            [0.0, stay, 0.0, move],
            [move, 0.0, stay, 0.0],
            [0.0, move, 0.0, stay],
        ]
    )
    return matrix


def survival_design_values() -> tuple[ManuscriptValue, ...]:
    """Design values the survival-study prose quotes, with the derived lift."""
    lifted = _survival_design()[0][0]
    source = "src/synthesis/rg_survival.py:"
    first_a, second_a, first_b, second_b = HETEROGENEOUS_SURVIVAL
    entries = (
        ("switch", MOVEMENT_SWITCH, "MOVEMENT_SWITCH"),
        ("control", CONTROL_SURVIVAL, "CONTROL_SURVIVAL"),
        ("first_a", first_a, "HETEROGENEOUS_SURVIVAL"),
        ("first_b", first_b, "HETEROGENEOUS_SURVIVAL"),
        ("second_a", second_a, "HETEROGENEOUS_SURVIVAL"),
        ("second_b", second_b, "HETEROGENEOUS_SURVIVAL"),
        ("lifted", lifted, "lifted_survival"),
        ("cycle", CYCLE_SURVIVAL, "CYCLE_SURVIVAL"),
        ("states", len(HETEROGENEOUS_SURVIVAL), "HETEROGENEOUS_SURVIVAL"),
        ("lag", CYCLE_LAG, "CYCLE_LAG"),
        ("constructions", len(CONSTRUCTIONS), "CONSTRUCTIONS"),
    )
    return tuple(
        ManuscriptValue("witness.survival." + key, str(value), source + origin)
        for key, value, origin in entries
    )


class SurvivalTerm(IntEnum):
    JOINT = 0
    EVIDENCE = 1
    CONDITIONAL = 2


def _cemetery(living: FloatArray) -> FloatArray:
    """Append the absorbing outcome to the two living-bin masses."""
    return np.append(living, 1.0 - float(np.sum(living)))


class SupportStatus(Enum):
    """Support of the compared event laws, with exact zeros left exact."""

    POSITIVE_SUPPORT = "positive support"
    EXACT_ZERO_EVIDENCE = "exact zero evidence"
    DISJOINT_SUPPORT_INFINITE_KL = "support mismatch with infinite KL"


@dataclass(frozen=True, slots=True)
class EventBudgetResult:
    status: SupportStatus
    exact_evidence: float
    projected_evidence: float
    joint_kl: float
    evidence_kl: float
    conditional_kl: float | None
    conditional_contribution: float


def event_information_budget(
    exact: FloatArray, projected: FloatArray
) -> EventBudgetResult:
    """Compare living bins plus a cemetery atom without inventing a conditional.

    If either event has zero evidence, its conditional law is undefined (None).
    Its weighted contribution is zero for zero exact evidence, and infinite
    when positive exact event mass has no projected support.
    """
    p, q = probability(exact), probability(projected)
    if p.shape != q.shape or p.size < 2:
        raise ProbabilityError(
            "event laws must have matching living and cemetery atoms"
        )
    a, b = float(np.sum(p[:-1])), float(np.sum(q[:-1]))
    joint = kl_divergence(p, q)
    event = kl_divergence([a, p[-1]], [b, q[-1]])
    conditional = None if a == 0 or b == 0 else kl_divergence(p[:-1] / a, q[:-1] / b)
    if a == 0:
        contribution = 0.0
    elif b == 0:
        contribution = float(np.inf)
    else:
        assert conditional is not None
        contribution = a * conditional
    status = (
        SupportStatus.DISJOINT_SUPPORT_INFINITE_KL
        if np.isinf(joint)
        else SupportStatus.EXACT_ZERO_EVIDENCE
        if a == 0 or b == 0
        else SupportStatus.POSITIVE_SUPPORT
    )
    return EventBudgetResult(status, a, b, joint, event, conditional, contribution)


def _budget(exact: FloatArray, projected: FloatArray) -> FloatArray:
    result = event_information_budget(exact, projected)
    return np.array(
        [result.joint_kl, result.evidence_kl, result.conditional_contribution]
    )


@dataclass(frozen=True, slots=True)
class EventPreservationResult:
    """Fixed-lag and iterated diagnostics on a finite initial-law simplex.

    The original rowwise/readout fields compare against a lift applied once at
    the declared lag. The iterated fields compare against powers of the
    one-step coarse kernel. Each zero-evidence roster refers to its own pair
    of laws; neither roster assigns a conditional law on an empty event.
    """

    lag: int
    movement_defect: float
    rowwise_defect: float
    point_mass_defect: float
    likelihood_defect: float
    conditional_defect: float | None
    positive_preparations: int
    zero_evidence_preparations: tuple[int, ...]
    lagged_kernel_defect: float
    iterated_rowwise_defect: float
    iterated_likelihood_defect: float
    iterated_conditional_defect: float | None
    iterated_positive_preparations: int
    iterated_zero_evidence_preparations: tuple[int, ...]
    decomposition_error: float


def _readout_defects(
    exact: FloatArray, projected: FloatArray
) -> tuple[float, float | None, int, tuple[int, ...]]:
    likelihood = maximum(np.sum(exact, axis=0) - np.sum(projected, axis=0))
    conditional: list[float] = []
    zeros: list[int] = []
    for i in range(exact.shape[1]):
        a, b = float(np.sum(exact[:, i])), float(np.sum(projected[:, i]))
        if a == 0 or b == 0:
            zeros.append(i)
        else:
            conditional.append(maximum(exact[:, i] / a - projected[:, i] / b))
    return (
        likelihood,
        max(conditional) if conditional else None,
        len(conditional),
        tuple(zeros),
    )


def check_event_preservation(
    movement: FloatArray,
    event_weight: FloatArray,
    aggregation: FloatArray,
    lift: FloatArray,
    *,
    lag: int = 1,
    preparations: FloatArray | None = None,
) -> EventPreservationResult:
    """Distinguish a fixed-lag readout from an iterated reduced process.

    Columns are sources. M=P diag(w), with event probabilities w in [0,1].
    The event must be retained at EVERY intervening step. The original fields
    compare C M**t with (C M**t L) C, a lift applied once per declared lag.
    The added iterated fields compare C M**t with (C M L)**t C. Their signed
    difference splits into preparation loss plus repeated-reduction error.
    All point masses test the original finite criterion; conditional and
    evidence readouts use supplied preparation columns, or all point masses.
    Equality at one lag does not certify iteration of the one-step reduction.
    """
    p, c, l = stochastic(movement), stochastic(aggregation), stochastic(lift)
    n = p.shape[0]
    w: FloatArray = np.asarray(event_weight, dtype=np.float64)
    if p.shape != (n, n) or c.shape[1] != n or l.shape != (n, c.shape[0]):
        raise ProbabilityError("movement, aggregation and lift dimensions disagree")
    if w.shape != (n,) or not np.all(np.isfinite(w)) or np.any(w < 0) or np.any(w > 1):
        raise ProbabilityError(
            "event probabilities must be a fine-state vector in [0,1]"
        )
    if not np.all(np.logical_or(np.equal(c, 0), np.equal(c, 1))) or not np.allclose(
        c @ l, np.eye(c.shape[0]), rtol=0, atol=1e-12
    ):
        raise ProbabilityError(
            "aggregation must be a partition and C L must be identity"
        )
    if type(lag) is not int or lag < 1:
        raise ProbabilityError("lag must be a positive integer")
    domain = (
        np.eye(n)
        if preparations is None
        else stochastic(preparations, name="preparation columns")
    )
    if domain.shape[0] != n:
        raise ProbabilityError("preparations must have one row per fine state")
    movement_lag: FloatArray = np.linalg.matrix_power(p, lag)
    killed: FloatArray = p * w
    fine_lag: FloatArray = np.linalg.matrix_power(killed, lag)
    blocks: FloatArray = c @ fine_lag
    lagged: FloatArray = blocks @ l
    iterated: FloatArray = np.linalg.matrix_power(c @ killed @ l, lag)
    preparation_loss: FloatArray = blocks - lagged @ c
    iteration_loss: FloatArray = (lagged - iterated) @ c
    total_loss: FloatArray = blocks - iterated @ c
    point_mass = max(maximum(c @ fine_lag @ e - lagged @ (c @ e)) for e in np.eye(n))
    exact: FloatArray = blocks @ domain
    fixed = _readout_defects(exact, lagged @ c @ domain)
    repeated = _readout_defects(exact, iterated @ c @ domain)
    return EventPreservationResult(
        lag=lag,
        movement_defect=maximum(c @ movement_lag - c @ movement_lag @ l @ c),
        rowwise_defect=maximum(preparation_loss),
        point_mass_defect=point_mass,
        likelihood_defect=fixed[0],
        conditional_defect=fixed[1],
        positive_preparations=fixed[2],
        zero_evidence_preparations=fixed[3],
        lagged_kernel_defect=maximum(lagged - iterated),
        iterated_rowwise_defect=maximum(total_loss),
        iterated_likelihood_defect=repeated[0],
        iterated_conditional_defect=repeated[1],
        iterated_positive_preparations=repeated[2],
        iterated_zero_evidence_preparations=repeated[3],
        decomposition_error=maximum(total_loss - preparation_loss - iteration_loss),
    )


def _cycle_path_oracle() -> FloatArray:
    """Sum two-step rational paths without using any production matrix products."""
    fine = [Fraction(0), Fraction(0)]
    reduced = [Fraction(0), Fraction(0)]
    survival = CYCLE_SURVIVAL
    for path in product(range(4), repeat=2):
        source = 0
        mass = Fraction(1)
        for destination in path:
            mass *= survival if destination == (source + 1) % 4 else 0
            source = destination
        fine[source // 2] += mass
    for path in product(range(2), repeat=2):
        mass = Fraction(1)
        for _ in path:
            mass *= survival / 2
        reduced[path[-1]] += mass
    return np.array(
        [[float(mass) for mass in (*law, 1 - sum(law))] for law in (fine, reduced)],
        dtype=np.float64,
    )


def _cycle_closed_form() -> FloatArray:
    """Closed form of the two-census cycle law, from the survival fraction alone.

    The fine law moves two steps along the cycle into the second bin and keeps
    the survival fraction squared. Each bin carries half of that mass after the
    reduced process, and both laws put the rest on the cemetery.
    """
    living = CYCLE_SURVIVAL**2
    zero, dead = Fraction(0), 1 - living
    return np.array(
        [
            [float(mass) for mass in (zero, living, dead)],
            [float(mass) for mass in (living / 2, living / 2, dead)],
        ],
        dtype=np.float64,
    )


def survival_diagnostics() -> dict[str, FloatArray]:
    """Retain fine, once-per-lag and iterated predictions at an integer census."""
    aggregation: FloatArray = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    lift: FloatArray = aggregation.T / 2
    movement = _movement_matrix()
    _ = _survival_design()
    cycle: FloatArray = np.array(
        [[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
        dtype=np.float64,
    )
    uniform = [float(CONTROL_SURVIVAL)] * 4
    heterogeneous = [float(weight) for weight in HETEROGENEOUS_SURVIVAL]
    matched = [float(weight) for weight in MATCHED_SURVIVAL]
    designs = (
        (movement, uniform, [1.0, 0.0, 0.0, 0.0]),
        (movement, heterogeneous, [1.0, 0.0, 0.0, 0.0]),
        (movement, heterogeneous, [0.0, 1.0, 0.0, 0.0]),
        (movement, matched, [1.0, 0.0, 0.0, 0.0]),
        (cycle, [float(CYCLE_SURVIVAL)] * 4, [1.0, 0.0, 0.0, 0.0]),
    )
    grid = (len(SURVIVAL_CASES), SURVIVAL_MAX_STEP + 1)
    exact: FloatArray = np.empty((*grid, 3))
    projected: FloatArray = np.empty_like(exact)
    lagged_law: FloatArray = np.empty_like(exact)
    budget: FloatArray = np.empty_like(exact)
    defects: FloatArray = np.empty(len(SURVIVAL_CASES))
    lagged_kernels: FloatArray = np.empty((*grid, 2, 2))
    iterated_kernels: FloatArray = np.empty_like(lagged_kernels)
    preparation_loss: FloatArray = np.empty((*grid, 2, 4))
    iteration_loss: FloatArray = np.empty_like(preparation_loss)
    total_loss: FloatArray = np.empty_like(preparation_loss)
    for case, (transition, survival, start) in enumerate(designs):
        killed: FloatArray = transition * np.asarray(survival)
        coarse: FloatArray = aggregation @ killed @ lift
        criterion = check_event_preservation(
            transition, np.asarray(survival), aggregation, lift
        )
        defects[case] = criterion.rowwise_defect
        initial: FloatArray = np.asarray(start)
        fine_mass: FloatArray = initial.copy()
        coarse_mass: FloatArray = aggregation @ fine_mass
        for step in range(SURVIVAL_MAX_STEP + 1):
            blocks: FloatArray = aggregation @ np.linalg.matrix_power(killed, step)
            lagged: FloatArray = blocks @ lift
            iterated: FloatArray = np.linalg.matrix_power(coarse, step)
            fine_law = _cemetery(aggregation @ fine_mass)
            coarse_law = _cemetery(coarse_mass)
            exact[case, step] = fine_law
            projected[case, step] = coarse_law
            lagged_law[case, step] = _cemetery(lagged @ aggregation @ initial)
            lagged_kernels[case, step] = lagged
            iterated_kernels[case, step] = iterated
            preparation_loss[case, step] = blocks - lagged @ aggregation
            iteration_loss[case, step] = (lagged - iterated) @ aggregation
            total_loss[case, step] = blocks - iterated @ aggregation
            budget[case, step] = _budget(fine_law, coarse_law)
            fine_mass = killed @ fine_mass
            coarse_mass = coarse @ coarse_mass
    return {
        "survival_exact_law": exact,
        "survival_reduced_law": projected,
        "survival_lagged_law": lagged_law,
        "survival_budget": budget,
        "survival_closure_defect": defects,
        "survival_lagged_kernel": lagged_kernels,
        "survival_iterated_kernel": iterated_kernels,
        "survival_preparation_defect": preparation_loss,
        "survival_iteration_defect": iteration_loss,
        "survival_total_defect": total_loss,
        "survival_cycle_path_oracle": _cycle_path_oracle(),
    }


def survival_checks(arrays: Mapping[str, FloatArray]) -> dict[str, float]:
    """Check independent rational witnesses and the information budget."""
    exact, reduced, budget = (
        arrays[key]
        for key in ("survival_exact_law", "survival_reduced_law", "survival_budget")
    )
    # Derived by summing the two one-step paths into each destination bin.
    higher: FloatArray = np.array([783, 405, 412], dtype=float) / 1600
    lower: FloatArray = np.array([265, 195, 1140], dtype=float) / 1600
    comparison: FloatArray = np.array([490, 294, 816], dtype=float) / 1600
    exact_high: FloatArray = np.take(exact, [1], axis=0).squeeze(axis=0)
    exact_low: FloatArray = np.take(exact, [2], axis=0).squeeze(axis=0)
    exact_matched: FloatArray = np.take(exact, [3], axis=0).squeeze(axis=0)
    reduced_high: FloatArray = np.take(reduced, [1], axis=0).squeeze(axis=0)
    reduced_low: FloatArray = np.take(reduced, [2], axis=0).squeeze(axis=0)
    reduced_matched: FloatArray = np.take(reduced, [3], axis=0).squeeze(axis=0)
    matched_budget: FloatArray = np.take(budget, [3], axis=0).squeeze(axis=0)
    cycle_exact: FloatArray = np.take(exact, [4], axis=0).squeeze(axis=0)
    cycle_reduced: FloatArray = np.take(reduced, [4], axis=0).squeeze(axis=0)
    cycle_lagged: FloatArray = np.take(
        arrays["survival_lagged_law"], [4], axis=0
    ).squeeze(axis=0)
    oracle = arrays["survival_cycle_path_oracle"]
    oracle_fine: FloatArray = np.take(oracle, [0], axis=0).ravel()
    oracle_reduced: FloatArray = np.take(oracle, [1], axis=0).ravel()
    return {
        "survival_protocol_decomposition_error": maximum(
            arrays["survival_total_defect"]
            - arrays["survival_preparation_defect"]
            - arrays["survival_iteration_defect"]
        ),
        "survival_cycle_oracle_error": max(
            maximum(np.take(cycle_exact, [CYCLE_LAG], axis=0).ravel() - oracle_fine),
            maximum(
                np.take(cycle_reduced, [CYCLE_LAG], axis=0).ravel() - oracle_reduced
            ),
            maximum(oracle - _cycle_closed_form()),
        ),
        "survival_cycle_fixed_lag_error": max(
            maximum(np.take(cycle_lagged - cycle_exact, [CYCLE_LAG], axis=0)),
            maximum(
                np.take(
                    np.take(arrays["survival_preparation_defect"], [4], axis=0),
                    [CYCLE_LAG],
                    axis=1,
                )
            ),
        ),
        "survival_cycle_iteration_error": max(
            abs(
                maximum(
                    np.take(
                        np.take(arrays["survival_total_defect"], [4], axis=0),
                        [CYCLE_LAG],
                        axis=1,
                    )
                )
                - float(CYCLE_SURVIVAL**2 / 2)
            ),
            abs(
                cycle_exact.item(CYCLE_LAG, 1) / (1 - cycle_exact.item(CYCLE_LAG, 2))
                - 1
            ),
            abs(
                cycle_reduced.item(CYCLE_LAG, 1)
                / (1 - cycle_reduced.item(CYCLE_LAG, 2))
                - 0.5
            ),
        ),
        "survival_cycle_information_error": max(
            abs(budget.item(4, CYCLE_LAG, 0) - float(CYCLE_SURVIVAL**2) * log(2)),
            abs(budget.item(4, CYCLE_LAG, 1)),
            abs(budget.item(4, CYCLE_LAG, 2) - float(CYCLE_SURVIVAL**2) * log(2)),
            maximum(
                np.sum(cycle_exact[:, :2], axis=1)
                - float(CYCLE_SURVIVAL) ** np.arange(exact.shape[1])
            ),
            maximum(
                np.sum(cycle_reduced[:, :2], axis=1)
                - float(CYCLE_SURVIVAL) ** np.arange(exact.shape[1])
            ),
        ),
        "survival_matched_readout_error": maximum(
            np.take(matched_budget, [2], axis=1).ravel()
        ),
        "survival_matched_evidence_error": max(
            maximum(
                np.sum(np.take(exact_matched, [0, 1], axis=1), axis=1)
                - float(MATCHED_SURVIVAL[0]) ** np.arange(exact.shape[1])
            ),
            maximum(
                np.sum(np.take(reduced_matched, [0, 1], axis=1), axis=1)
                - float(CONTROL_SURVIVAL) ** np.arange(exact.shape[1])
            ),
        ),
        "survival_chain_error": maximum(
            budget[..., 0] - budget[..., 1] - budget[..., 2]
        ),
        "survival_closed_error": max(
            maximum(np.take(exact, [0], axis=0) - np.take(reduced, [0], axis=0)),
            arrays["survival_closure_defect"].item(0),
        ),
        "survival_rational_error": max(
            maximum(np.take(exact_high, [2], axis=0).ravel() - higher),
            maximum(np.take(exact_low, [2], axis=0).ravel() - lower),
            maximum(np.take(reduced_high, [2], axis=0).ravel() - comparison),
            maximum(np.take(reduced_low, [2], axis=0).ravel() - comparison),
            maximum(
                np.take(exact_matched, [2], axis=0).ravel()
                - np.array([810, 486, 304]) / 1600
            ),
            maximum(np.take(reduced_matched, [2], axis=0).ravel() - comparison),
        ),
    }
