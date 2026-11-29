from dataclasses import replace

import numpy as np
import pytest

from synthesis.active_inference import (
    CategoricalModel,
    action_posterior,
    enumerate_episode,
    expected_log_growth,
)
from synthesis.probability import ProbabilityError
from synthesis.reproduction import (
    episode_moments,
    reproduction_moments,
    run_bridge_study,
)
from synthesis.study import load_study


@pytest.fixture
def model():
    return CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.stack([[[0.9, 0.3], [0.1, 0.7]], [[0.2, 0.1], [0.8, 0.9]]], axis=2),
        [0.3, 0.7],
        [0.5, 0.5],
    )


def test_geometric_arithmetic_reversal_and_jensen_are_nonvacuous():
    safe = reproduction_moments([0.5, 0.5], np.log([4, 4]))
    risky = reproduction_moments([0.5, 0.5], np.log([1, 9]))
    assert risky.mean_log == pytest.approx(np.log(3))
    assert risky.log_mean == pytest.approx(np.log(5))
    assert risky.log_variance == pytest.approx(np.log(3) ** 2)
    assert risky.offspring_variance == pytest.approx(16)
    assert risky.jensen_gap == pytest.approx(np.log(5 / 3))
    assert risky.mean_log < safe.mean_log and risky.log_mean > safe.log_mean
    assert safe.jensen_gap == pytest.approx(0)
    assert safe.offspring_variance == 0
    assert reproduction_moments([1, 0], [np.log(2), 1e300]).log_variance == 0


def test_episode_moments_match_full_physical_event_enumeration(model):
    world_a = np.array([[0.7, 0.1], [0.3, 0.9]])
    world_b = np.stack([[[0.7, 0.4], [0.3, 0.6]], [[0.1, 0.2], [0.9, 0.8]]], axis=2)
    prior, reproduction, costs = (
        [0.25, 0.75],
        np.array([[1.3, 0.6], [0.9, 2.1]]),
        np.array([0.1, 0.2]),
    )
    expected_arithmetic = 0.0
    expected_log = 0.0
    for s in range(2):
        for o in range(2):
            belief, _ = model.infer(o)
            policy = action_posterior(model, belief, precision=3)
            for a in range(2):
                for next_s in range(2):
                    probability = (
                        prior[s] * world_a[o, s] * policy[a] * world_b[next_s, s, a]
                    )
                    payoff = np.log(reproduction[next_s, a]) - costs[a]
                    expected_log += probability * payoff
                    expected_arithmetic += probability * np.exp(payoff)
    law = enumerate_episode(
        model, world_a, world_b, prior, reproduction, costs, precision=3
    )
    moments = episode_moments(law)
    assert moments.mean_log == pytest.approx(expected_log)
    assert moments.log_mean == pytest.approx(np.log(expected_arithmetic))
    assert not law.probabilities.flags.writeable
    assert law.probabilities.sum() == pytest.approx(1)


def test_fixed_world_belief_sweep_and_transformed_payoff_surfaces(model):
    cfg = load_study().model_copy(
        update={"belief_points": 3, "bridge_tilt_points": 3, "cost_points": 2}
    )
    result = run_bridge_study(model, cfg)
    assert np.ptp(result.belief_growth[0]) < 1e-14
    np.testing.assert_allclose(result.belief_growth[-1], result.mean_log)
    assert np.all(result.jensen_gap >= -1e-14)
    tilted = np.array(cfg.reproduction) * np.exp(
        cfg.bridge_tilt_max * np.array([[-1], [1]])
    )
    costs = np.array(cfg.action_cost) + [cfg.cost_max, 0]
    direct = expected_log_growth(
        model, model.A, model.B, cfg.world_prior, tilted, costs, cfg.precision
    ) - expected_log_growth(
        model,
        model.A,
        model.B,
        cfg.world_prior,
        tilted,
        costs,
        cfg.precision,
        epistemic=False,
    )
    assert result.geometric_contrast[-1, -1] == pytest.approx(direct)
    changed = replace(
        enumerate_episode(
            model, model.A, model.B, cfg.world_prior, tilted, costs, cfg.precision
        ),
        log_offspring=np.array([0.0]),
    )
    with pytest.raises(ProbabilityError):
        episode_moments(changed)


@pytest.mark.parametrize(
    "p,logs",
    [([1], [np.nan]), ([1], [np.inf]), ([1], [0, 1]), ([0.5, 0.5], [-1e200, 1e200])],
)
def test_invalid_or_unrepresentable_moments_fail(p, logs):
    with pytest.raises(ProbabilityError):
        reproduction_moments(p, logs)


def test_nonfinite_realized_log_payoff_fails(model):
    with pytest.raises(ProbabilityError, match="finite"):
        enumerate_episode(
            model, model.A, model.B, model.D, [[1, 1], [1, 1]], [np.inf, 0]
        )


def test_log_representation_retains_large_constant_factors_and_rejects_variance_overflow():
    constant = reproduction_moments([0.5, 0.5], [1000, 1000])
    assert constant.log_mean == 1000
    assert constant.offspring_variance == 0
    with pytest.raises(ProbabilityError, match="offspring variance"):
        reproduction_moments([0.5, 0.5], [350, 700])
