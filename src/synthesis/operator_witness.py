"""Finite operator controls; no physical quantum biology or quantum backend."""

from dataclasses import dataclass
from math import sqrt

import numpy as np

from .active_inference import CategoricalModel
from .probability import FloatArray, ProbabilityError, kl_divergence


@dataclass(frozen=True, slots=True)
class OperatorWitness:
    """Retained real matrices and errors for two explicitly distinct controls."""

    arrays: tuple[tuple[str, FloatArray], ...]
    checks: tuple[tuple[str, float], ...]


def _trace(matrix: FloatArray) -> float:
    return sum(matrix.item(index, index) for index in range(matrix.shape[0]))


def _maximum_error(matrix: FloatArray) -> float:
    return max(abs(matrix.item(index)) for index in range(matrix.size))


def _ordered_joint(
    state: FloatArray,
    first: tuple[FloatArray, FloatArray],
    second: tuple[FloatArray, FloatArray],
) -> FloatArray:
    """Compute sequential projective outcomes on the stated real Hilbert space."""
    joint: FloatArray = np.empty((2, 2), dtype=np.float64)
    for i, left in enumerate(first):
        conditioned: FloatArray = left @ state @ left.T
        for j, right in enumerate(second):
            joint[i, j] = _trace(right @ conditioned @ right.T)
    return joint


def _classical_ordered_joint(
    initial: FloatArray, first: FloatArray, second: FloatArray
) -> FloatArray:
    """Enumerate two classical instruments acting on one stored state.

    Each instrument has axes outcome, next state and current state, and sums to
    one over outcome and next state for every current state.
    """
    carried: FloatArray = first @ initial
    emitted: FloatArray = second.sum(axis=1)
    joint: FloatArray = carried @ emitted.T
    return joint


def classical_order_rival() -> tuple[FloatArray, FloatArray]:
    """A stored-bit model with disturbance that reproduces both order tables.

    Reading the retained axis returns the stored bit and leaves it unchanged.
    Reading the other axis emits a fair bit and independently resets the stored
    bit to a fair draw. The tables use retained-axis rows and other-axis columns.
    """
    stored: FloatArray = np.array([1.0, 0.0])
    retain: FloatArray = np.zeros((2, 2, 2), dtype=np.float64)
    for bit in range(2):
        retain[bit, bit, bit] = 1.0
    disturb: FloatArray = np.full((2, 2, 2), 0.25, dtype=np.float64)
    forward = _classical_ordered_joint(stored, retain, disturb)
    reversed_common = _classical_ordered_joint(stored, disturb, retain).T.copy()
    return forward, reversed_common


def run_operator_witness(model: CategoricalModel) -> OperatorWitness:
    """Embed a GNN state kernel, then evaluate a separate measurement-order case.

    The first calculation uses the model's first action kernel and state prior.
    Its operators are real Kraus matrices; transpose is their adjoint here.
    The second calculation is an abstract two-state projective example. It is
    neither a cellular mechanism nor evidence for a physical quantum substrate.
    """
    kernel: FloatArray = model.B[:, :, 0].copy()
    prior: FloatArray = model.D.copy()
    predicted: FloatArray = kernel @ prior
    if np.any(prior <= 0) or np.any(predicted <= 0):
        raise ProbabilityError("operator KL control requires full state support")
    dimension = prior.size
    state: FloatArray = np.diag(prior)
    completion: FloatArray = np.zeros((dimension, dimension), dtype=np.float64)
    transported: FloatArray = np.zeros_like(completion)
    for target in range(dimension):
        for origin in range(dimension):
            operator: FloatArray = np.zeros_like(completion)
            operator[target, origin] = sqrt(kernel.item(target, origin))
            completion += operator.T @ operator
            transported += operator @ state @ operator.T
    diagonal_expected: FloatArray = np.diag(predicted)
    operator_kl = _trace(state @ (np.diag(np.log(prior)) - np.diag(np.log(predicted))))
    classical_kl = kl_divergence(prior, predicted)
    z0: FloatArray = np.diag(np.array([1.0, 0.0]))
    z1: FloatArray = np.diag(np.array([0.0, 1.0]))
    x0: FloatArray = np.array([[0.5, 0.5], [0.5, 0.5]])
    x1: FloatArray = np.array([[0.5, -0.5], [-0.5, 0.5]])
    forward = _ordered_joint(z0, (z0, z1), (x0, x1))
    reversed_common = _ordered_joint(z0, (x0, x1), (z0, z1)).T.copy()
    commutator: FloatArray = z0 @ x0 - x0 @ z0
    rival_forward, rival_reversed = classical_order_rival()
    checks = (
        (
            "kraus_completeness_error",
            _maximum_error(completion - np.eye(dimension)),
        ),
        (
            "diagonal_transport_error",
            _maximum_error(transported - diagonal_expected),
        ),
        ("trace_preservation_error", abs(_trace(transported) - 1.0)),
        ("diagonal_kl_error", abs(operator_kl - classical_kl)),
        ("diagonal_kl", classical_kl),
        (
            "measurement_order_max_difference",
            _maximum_error(forward - reversed_common),
        ),
        (
            "classical_rival_order_error",
            max(
                _maximum_error(forward - rival_forward),
                _maximum_error(reversed_common - rival_reversed),
            ),
        ),
        (
            "projector_commutator_frobenius",
            sqrt(sum(commutator.item(index) ** 2 for index in range(commutator.size))),
        ),
    )
    if any(value > 1e-12 for name, value in checks if name.endswith("_error")):
        raise ProbabilityError("finite operator consistency control failed")
    arrays = {
        "state_kernel": kernel,
        "state_prior": prior,
        "classical_prediction": predicted,
        "initial_density": state,
        "kraus_completeness": completion,
        "transported_density": transported,
        "expected_density": diagonal_expected,
        "probe_density": z0,
        "z_then_x_joint": forward,
        "x_then_z_joint_common_axes": reversed_common,
        "projector_commutator": commutator,
        "classical_rival_z_then_x_joint": rival_forward,
        "classical_rival_x_then_z_joint_common_axes": rival_reversed,
    }
    for array in arrays.values():
        array.setflags(write=False)
    return OperatorWitness(tuple(arrays.items()), checks)
