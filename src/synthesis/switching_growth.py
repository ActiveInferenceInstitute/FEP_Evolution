"""Expected-abundance propagation, environmental histories and exact enumeration."""

from itertools import pairwise, product
from math import exp, log

import numpy as np

from .probability import FloatArray


def offspring_matrices(
    policy: FloatArray,
    reliability: float,
    cost: float,
    matched: float,
    mismatched: float,
) -> FloatArray:
    """M[e, expressed phenotype, inherited phenotype], summing private cue/action draws."""
    matrices: FloatArray = np.zeros((2, 2, 2))
    for environment, inherited, cue, action in product(range(2), repeat=4):
        mismatch = environment ^ inherited
        cue_probability = reliability if cue == mismatch else 1 - reliability
        expressed = inherited ^ action
        offspring = matched if expressed == environment else mismatched
        matrices[environment, expressed, inherited] += (
            cue_probability
            * policy.item((cue, action))
            * offspring
            * exp(-cost * action)
        )
    return matrices


def history_law(horizon: int, persistence: float) -> tuple[FloatArray, FloatArray]:
    """The stationary symmetric environmental process is independent of all actions."""
    histories: FloatArray = np.asarray(
        list(product(range(2), repeat=horizon)), dtype=np.float64
    )
    probability: FloatArray = np.full((1 << horizon), 0.5)
    for index, history in enumerate(product(range(2), repeat=horizon)):
        for previous, following in pairwise(history):
            probability[index] *= (
                persistence if previous == following else 1 - persistence
            )
    return histories, probability


def path_growth(matrices: FloatArray, histories: FloatArray) -> FloatArray:
    """Simulate expected abundance for each shared history, with numerical rescaling."""
    abundance: FloatArray = np.full((histories.shape[0], 2), 0.5)
    cumulative: FloatArray = np.zeros(histories.shape[0])
    for generation in range(histories.shape[1]):
        for environment in range(2):
            column: FloatArray = np.take(histories, [generation], axis=1).squeeze(
                axis=1
            )
            rows: np.ndarray[tuple[int, ...], np.dtype[np.bool_]] = np.fromiter(
                (column.item(index) == environment for index in range(column.size)),
                dtype=np.bool_,
                count=column.size,
            )
            matrix: FloatArray = np.take(matrices, [environment], axis=0).squeeze(
                axis=0
            )
            abundance[rows] = abundance[rows] @ matrix.T
        mass: FloatArray = np.sum(abundance, axis=1)
        cumulative += np.log(mass)
        abundance /= mass[:, None]
    return cumulative / histories.shape[1]


def reference_growth(matrices: FloatArray, horizon: int, persistence: float) -> float:
    """Independent scalar recursion enumerates environmental branches without rescaling.

    This does not call path_growth, history_law or a native inference surrogate.
    Initial phenotype abundance is (.5,.5); initial environment is stationary.
    """

    def descend(remaining: int, environment: int, n0: float, n1: float) -> float:
        following0 = (
            matrices.item((environment, 0, 0)) * n0
            + matrices.item((environment, 0, 1)) * n1
        )
        following1 = (
            matrices.item((environment, 1, 0)) * n0
            + matrices.item((environment, 1, 1)) * n1
        )
        if remaining == 1:
            return log(following0 + following1) / horizon
        return persistence * descend(
            remaining - 1, environment, following0, following1
        ) + (1 - persistence) * descend(
            remaining - 1, 1 - environment, following0, following1
        )

    return 0.5 * (descend(horizon, 0, 0.5, 0.5) + descend(horizon, 1, 0.5, 0.5))


def sampled_histories(uniforms: FloatArray, persistence: float) -> FloatArray:
    histories: FloatArray = np.empty(uniforms.shape)
    histories[:, 0] = uniforms[:, 0] >= 0.5
    for generation in range(1, uniforms.shape[1]):
        histories[:, generation] = np.where(
            uniforms[:, generation] < persistence,
            histories[:, generation - 1],
            1 - histories[:, generation - 1],
        )
    return histories
