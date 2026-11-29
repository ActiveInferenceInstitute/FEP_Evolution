"""Analytic oracles and deliberate closure failures for finite dynamical RG."""

import numpy as np
import pytest
from scipy.linalg import expm

from synthesis.probability import ProbabilityError
from synthesis.renormalization import (
    generator,
    heterogeneous_generator,
    moran_generator,
    product_generator,
    renormalize,
    stationary_distribution,
)


def test_exact_rg_when_hidden_independent_coordinates_eliminated():
    # Given: two independent flips, with known slow transition probability.
    q = product_generator((0.2, 3.0))
    # When: eliminate the fast coordinate and use t=2*tau.
    rg = renormalize(q, (0, 0, 1, 1), time_scale=2)
    # Then: the coupling and held-out propagator match an independent formula.
    np.testing.assert_allclose(rg.coarse, [[-0.4, 0.4], [0.4, -0.4]])
    for time in (0.13, 0.91, 2.7):
        expected = (1 - np.exp(-0.8 * time)) / 2
        assert rg.projected_kernel(time)[1, 0] == pytest.approx(expected)
        assert rg.propagation_error(time) < 1e-12
    assert np.linalg.norm(rg.memory_kernel(0.4)) < 1e-12


def test_composition_when_two_coordinates_eliminated():
    # Given: three independently flipping coordinates.
    q = product_generator((0.2, 3, 12))
    first = renormalize(q, tuple(i // 2 for i in range(8)), time_scale=2)
    # When: compose two reductions and compare direct elimination.
    second = renormalize(first.coarse, (0, 0, 1, 1), time_scale=3)
    direct = renormalize(q, (0, 0, 0, 0, 1, 1, 1, 1), time_scale=6)
    # Then: operators and the final physical slow eigenvalue agree.
    np.testing.assert_allclose(second.coarse, direct.coarse)
    np.testing.assert_allclose(first.lifting @ second.lifting, direct.lifting)
    np.testing.assert_allclose(
        second.aggregation @ first.aggregation, direct.aggregation
    )
    np.testing.assert_allclose(np.linalg.eigvalsh(second.coarse), [-2.4, 0], atol=1e-12)


def test_memory_when_group_exit_rates_differ():
    # Given: a reversible chain whose hidden states have different escape rates.
    q = heterogeneous_generator(0.2, 3, 0.8)
    # When: project onto the two slow groups.
    rg = renormalize(q, (0, 0, 1, 1), time_scale=2)
    # Then: generator closure, held-out propagation and semigroup tests fail.
    assert rg.lumpability_residual > 0.3
    assert rg.propagation_error(0.2) > 0.02
    assert rg.semigroup_defect(0.2, 0.074) > 0.0001
    assert np.linalg.norm(rg.memory_kernel(0)) > 0.4


def test_memory_kernel_when_checked_against_propagator_second_derivative():
    # Given: independent finite-difference samples of the exact projected kernel.
    rg = renormalize(heterogeneous_generator(0.2, 3, 0.8), (0, 0, 1, 1))
    h = 1e-4
    curvature = (
        rg.projected_kernel(h)
        - 2 * rg.projected_kernel(0)
        + rg.aggregation @ expm(-h * rg.fine) @ rg.lifting
    ) / h**2
    # When: compute the eliminated-memory correction at zero lag.
    actual = rg.memory_kernel(0)
    # Then: K''(0)=Q_coarse^2+memory(0).
    np.testing.assert_allclose(curvature - rg.coarse @ rg.coarse, actual, atol=1e-7)


def test_time_scaling_negative_control_when_factor_is_omitted():
    # Given: a known slow rate and a coarse clock accelerated by three.
    q = product_generator((0.2, 3))
    rg = renormalize(q, (0, 0, 1, 1), time_scale=3)
    # When: deliberately predict using the unscaled generator.
    wrong = expm(0.7 * rg.coarse / 3)
    # Then: a strong discrepancy exposes the incorrect convention.
    assert np.max(np.abs(wrong - rg.projected_kernel(0.7))) > 0.14


@pytest.mark.parametrize(
    "q",
    [np.ones((2, 3)), [[-1, -1], [1, 1]], [[-1, 2], [1, -1]], [[np.nan]], np.eye(257)],
)
def test_generator_rejects_when_invalid(q):
    # Given/When/Then: invalid conservative-rate contracts cannot be repaired silently.
    with pytest.raises(ProbabilityError):
        generator(q)


@pytest.mark.parametrize("labels", [(0,), (0, 2), (-1, 0), (False, 1)])
def test_partition_rejects_when_invalid(labels):
    # Given/When/Then: a malformed partition is rejected at the boundary.
    with pytest.raises(ProbabilityError):
        renormalize([[-1, 1], [1, -1]], labels)


@pytest.mark.parametrize("scale", [0, -1, np.inf, np.nan])
def test_scale_rejects_when_invalid(scale):
    with pytest.raises(ProbabilityError):
        renormalize([[-1, 1], [1, -1]], (0, 1), time_scale=scale)


def test_stationary_rejects_when_nonunique_or_boundary_supported():
    with pytest.raises(ProbabilityError):
        stationary_distribution(np.zeros((2, 2)))
    with pytest.raises(ProbabilityError):
        stationary_distribution([[0, 1], [0, -1]])


def test_moran_when_neutral_matches_uniform_stationary_special_case():
    # Given: N=2 and mutation=1/4, whose neighbor birth/death rates are all 1/2.
    q = moran_generator(2, 0, 0.25)
    # When: solve the stationary law.
    pi = stationary_distribution(q)
    # Then: analytic birth/death balance fixes the full distribution.
    np.testing.assert_allclose(pi, [1 / 3, 1 / 3, 1 / 3])
    np.testing.assert_allclose(q, [[-0.5, 0.5, 0], [0.5, -1, 0.5], [0, 0.5, -0.5]])


@pytest.mark.parametrize("time", [-1, np.nan, np.inf])
def test_prediction_rejects_when_time_invalid(time):
    rg = renormalize(product_generator((1,)), (0, 1))
    with pytest.raises(ProbabilityError):
        rg.propagation_error(time)


@pytest.mark.parametrize("rates", [(), (0,), (-1,), (np.nan,), (1,) * 9])
def test_product_rejects_when_rate_invalid(rates):
    with pytest.raises(ProbabilityError):
        product_generator(rates)


@pytest.mark.parametrize(
    "n,s,mu",
    [
        (1, 0, 0.1),
        (129, 0, 0.1),
        (True, 0, 0.1),
        (4, np.inf, 0.1),
        (4, 21, 0.1),
        (4, 0, 0),
        (4, 0, np.nan),
    ],
)
def test_moran_rejects_when_parameters_invalid(n, s, mu):
    with pytest.raises(ProbabilityError):
        moran_generator(n, s, mu)


def test_adiabatic_limit_when_hidden_relaxation_accelerates():
    # Given: the same unequal intergroup escape rates at three fast rates.
    reductions = [
        renormalize(heterogeneous_generator(0.2, fast, 0.8), (0, 0, 1, 1))
        for fast in (1, 10, 100)
    ]
    # When: predict at the same held-out physical time.
    errors = [rg.propagation_error(0.7) for rg in reductions]
    # Then: increasing separation suppresses the actual closure error.
    assert errors[0] > 5 * errors[1] > 25 * errors[2]


def test_moran_stationary_negative_control_when_binomial_is_substituted():
    # Given: N=2, mutation=.25; every adjacent rate is .5 by direct enumeration.
    q = moran_generator(2, 0, 0.25)
    # When: substitute a tempting but wrong binomial stationary law.
    residual = q @ np.array([0.25, 0.5, 0.25])
    # Then: the stationarity check fails decisively.
    assert np.linalg.norm(residual, ord=1) == pytest.approx(0.5)
