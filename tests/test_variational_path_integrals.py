"""Tests for variational.path_integrals module."""

import numpy as np

from variational.path_integrals import (
    adaptive_fitness_path_integral,
    bayesian_mechanics_partition,
    free_energy_gradient,
    path_probability,
    variational_action,
)


def test_adaptive_fitness_path_integral_basic():
    trajectory = np.array([[0.5, 0.3], [0.6, 0.4]])
    params = np.array([0.2, 0.1])
    times = np.array([0, 1])

    val = adaptive_fitness_path_integral(
        lambda p, gp: float(np.dot(p, gp)), trajectory, params, times
    )
    assert isinstance(val, float)


def test_variational_action_and_path_probability():
    path = np.array([[0.1, 0.2], [0.2, 0.3]])
    params = np.array([0.1, 0.1])
    times = np.array([0, 1])

    action = variational_action(path, lambda p, gp: float(np.dot(p, gp)), params, times)
    prob = path_probability(path, lambda p, gp: float(np.dot(p, gp)), params, times)

    assert isinstance(action, float)
    assert isinstance(prob, float)
    assert prob >= 0


def test_bayesian_mechanics_partition_non_negative():
    kinds = [
        np.array([[0.1, 0.2] for _ in range(5)]),
        np.array([[0.2, 0.1] for _ in range(5)]),
    ]
    interaction = np.array([[0.0, 0.1], [0.1, 0.0]])
    t = np.linspace(0, 1, 5)

    parts = bayesian_mechanics_partition(kinds, interaction, t)
    assert len(parts) == len(t)
    assert all(p >= 0 for p in parts)


def test_free_energy_gradient_shape():
    state = np.array([0.5, 0.5])
    params = np.array([0.2, 0.2])

    grad = free_energy_gradient(state, lambda p, gp: float(np.dot(p, gp)), params)
    assert isinstance(grad, np.ndarray)
    assert grad.shape == state.shape
