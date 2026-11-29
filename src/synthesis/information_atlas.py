"""Retained finite witnesses for evolutionary information and nonpotential flow."""

from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.integrate import solve_ivp

from .active_inference import CategoricalModel, action_posterior, score_action
from .evolutionary_information import (
    selection_information,
    selection_transmission_price,
    selection_variational_gap,
    transmission_information,
)
from .probability import FloatArray, ProbabilityError

SCOPE: Final = (
    "Finite synthetic mathematical witnesses and a GNN-authored controller; "
    "no empirical biological estimates or physical thermodynamic units."
)


VARIATIONAL_PRIOR: Final = (0.25, 0.75)
VARIATIONAL_FITNESS: Final = (4.0, 2.0)


def variational_selected_probability() -> float:
    """First-type probability of the exact selected law in the variational witness."""
    weights = [
        p * w for p, w in zip(VARIATIONAL_PRIOR, VARIATIONAL_FITNESS, strict=True)
    ]
    return weights[0] / sum(weights)


@dataclass(frozen=True, slots=True)
class InformationAtlas:
    """Immutable numeric arrays and independently interpretable identity checks."""

    arrays: tuple[tuple[str, FloatArray], ...]
    checks: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class ControllerAtlas:
    """Native GNN beliefs and scores, with local softmax action probabilities."""

    arrays: tuple[tuple[str, FloatArray], ...]


def _retained(arrays: dict[str, FloatArray]) -> tuple[tuple[str, FloatArray], ...]:
    for array in arrays.values():
        array.setflags(write=False)
    return tuple(arrays.items())


def run_information_atlas(points: int = 61, time_points: int = 801) -> InformationAtlas:
    """Enumerate finite grids and integrate a declared antisymmetric replicator.

    RPS is a mathematical population-flow witness, not an agent generative model.
    Time and fitness scores are dimensionless. Integration never renormalizes or
    clips a trajectory; violated simplex or invariant tolerances fail the run.
    """
    if type(points) is not int or not 5 <= points <= 201:
        raise ProbabilityError("atlas points must be an integer between 5 and 201")
    if type(time_points) is not int or not 20 <= time_points <= 5001:
        raise ProbabilityError("atlas time points must be between 20 and 5001")
    prior: FloatArray = np.linspace(0.02, 0.98, points)
    ratios: FloatArray = np.linspace(-3, 3, points)
    noise: FloatArray = np.linspace(0, 0.5, points)
    swap: FloatArray = np.linspace(0, 1, points)
    kl: FloatArray = np.empty((points, points))
    entropy_change: FloatArray = np.empty_like(kl)
    selected: FloatArray = np.empty_like(kl)
    net: FloatArray = np.empty_like(kl)
    channels: FloatArray = np.empty((3, points))
    residual = 0.0
    price_error = 0.0
    for i, p in enumerate(prior):
        for j, ratio in enumerate(ratios):
            info = selection_information([p, 1 - p], [ratio, 0])
            kl[i, j] = info.information_gain
            entropy_change[i, j] = info.entropy_change
            selected[i, j] = info.selected[0]
            residual = max(residual, abs(info.residual))
        for j, mutation in enumerate(swap):
            part = selection_transmission_price(
                [p, 1 - p],
                [2, 1],
                [2, 1],
                [2, 1],
                [[1 - mutation, mutation], [mutation, 1 - mutation]],
            )
            net[i, j] = part.change
            price_error = max(price_error, abs(part.residual))
    for i, p in enumerate((0.2, 0.5, 0.8)):
        for j, mutation in enumerate(noise):
            report = transmission_information(
                [p, 1 - p],
                np.log([4, 1]),
                [[1 - mutation, mutation], [mutation, 1 - mutation]],
            )
            channels[i, j] = report.descendant_kl
    candidate: FloatArray = np.linspace(0, 1, points)
    gap: FloatArray = np.array(
        [
            selection_variational_gap(
                [r, 1 - r],
                list(VARIATIONAL_PRIOR),
                np.log(list(VARIATIONAL_FITNESS)),
            )
            for r in candidate
        ]
    )
    witness_prior: FloatArray = np.array([0.5, 0.5])
    witness_fitness: FloatArray = np.array([2.0, 1.0])
    witness_trait: FloatArray = witness_fitness.copy()
    witness_kernel: FloatArray = np.array([[0.0, 1.0], [1.0, 0.0]])
    witness = selection_transmission_price(
        witness_prior,
        witness_fitness,
        witness_trait,
        witness_trait,
        witness_kernel,
    )
    witness_contributions: FloatArray = np.array(
        [
            witness.selection,
            witness.transmission,
            witness.change,
        ]
    )
    price_error = max(price_error, abs(witness.residual))
    payoff: FloatArray = np.array(
        [[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=np.float64
    )
    initial: FloatArray = np.array([[0.65, 0.2, 0.15], [0.45, 0.3, 0.25]])
    time: FloatArray = np.linspace(0, 80, time_points)
    paths: list[FloatArray] = []

    def rhs(_time: float, p: FloatArray) -> FloatArray:
        fitness: FloatArray = payoff @ p
        return p * (fitness - float(p @ fitness))

    for p in initial:
        solution = solve_ivp(rhs, (0.0, 80.0), p, t_eval=time, rtol=1e-10, atol=1e-12)
        if not solution.success:
            raise ProbabilityError("replicator integration failed")
        values: FloatArray = np.asarray(solution.y, dtype=np.float64).T
        if values.shape != (time_points, 3) or not np.all(np.isfinite(values)):
            raise ProbabilityError("replicator integration returned invalid trajectory")
        paths.append(values)
    trajectory: FloatArray = np.stack(paths)
    simplex_error = float(np.max(np.abs(trajectory.sum(axis=2) - 1)))
    product_error = float(
        np.max(np.abs(np.prod(trajectory, axis=2) - np.prod(initial, axis=1)[:, None]))
    )
    if (
        np.min(trajectory) <= 0
        or max(residual, price_error, simplex_error, product_error) > 1e-7
    ):
        raise ProbabilityError("atlas simplex or invariant control failed")
    return InformationAtlas(
        _retained(
            {
                "prior": prior,
                "log_weight_ratio": ratios,
                "selected_probability": selected,
                "selection_kl": kl,
                "entropy_change": entropy_change,
                "channel_noise": noise,
                "channel_kl": channels,
                "swap_probability": swap,
                "net_fixed_fitness_change": net,
                "transmission_witness_prior": witness_prior,
                "transmission_witness_fitness": witness_fitness,
                "transmission_witness_trait": witness_trait,
                "transmission_witness_kernel": witness_kernel,
                "transmission_witness_contributions": witness_contributions,
                "candidate": candidate,
                "variational_gap": gap,
                "rps_payoff": payoff,
                "rps_initial": initial,
                "rps_time": time,
                "rps_trajectory": trajectory,
            }
        ),
        (
            ("selection_identity_error", residual),
            ("price_identity_error", price_error),
            ("rps_simplex_error", simplex_error),
            ("rps_product_error", product_error),
        ),
    )


def run_controller_atlas(model: CategoricalModel) -> ControllerAtlas:
    """Execute GNN inference and scores, then the declared local SciPy softmax."""
    precisions: FloatArray = np.array([0, 1, 4, 16], dtype=np.float64)
    beliefs: list[FloatArray] = []
    policies: list[FloatArray] = []
    scores: list[list[float]] = []
    for cue in range(model.A.shape[0]):
        belief, _ = model.infer(cue)
        beliefs.append(belief)
        policies.append(
            np.stack([action_posterior(model, belief, float(g)) for g in precisions])
        )
        scores.append(
            [
                score_action(model, belief, action).expected_free_energy
                for action in range(model.B.shape[2])
            ]
        )
    policy: FloatArray = np.stack(policies, axis=1)
    if not np.allclose(policy.sum(axis=2), 1, rtol=0, atol=1e-12):
        raise ProbabilityError("controller policies failed normalization")
    return ControllerAtlas(
        _retained(
            {
                "model_A": model.A.copy(),
                "model_B": model.B.copy(),
                "model_C": model.C.copy(),
                "model_D": model.D.copy(),
                "controller_precision": precisions,
                "controller_beliefs": np.stack(beliefs),
                "controller_policies": policy,
                "controller_efe": np.array(scores),
            }
        )
    )
