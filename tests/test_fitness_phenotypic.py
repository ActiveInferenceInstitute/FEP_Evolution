"""Tests for fitness.phenotypic module."""

import numpy as np

from fitness.phenotypic import (
    adaptive_landscape_fitness,
    developmental_fitness,
    environmental_fitness,
    multi_objective_fitness,
    variational_fitness,
)


def test_environmental_and_variational():
    phenotype = np.array([0.5, 0.4, 0.3])
    env_params = np.array([0.6, 0.5, 0.4])
    opt = np.array([0.6, 0.5, 0.4])

    ef = environmental_fitness(phenotype, env_params, opt)
    vf = variational_fitness(
        phenotype, np.array([0.5, 0.5, 0.5]), np.array([0.5, 0.5, 0.5])
    )

    assert isinstance(ef, float)
    assert 0 <= ef <= 1
    assert isinstance(vf, float)


def test_multi_objective_and_adaptive():
    phenotype = np.array([0.5, 0.2])

    def f1(p):
        return float(np.sum(p))

    def f2(p):
        return float(np.prod(p))

    mof = multi_objective_fitness(phenotype, [f1, f2])
    alf = adaptive_landscape_fitness(
        phenotype, np.array([0.1, 0.2]), adaptation_rate=0.1
    )

    assert isinstance(mof, float)
    assert isinstance(alf, float)


def test_developmental_fitness():
    traj = np.array([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]])
    constraints = np.array([0.1, 0.1])
    ts = np.array([0, 1, 2])

    df = developmental_fitness(traj, constraints, ts)
    assert isinstance(df, float)
