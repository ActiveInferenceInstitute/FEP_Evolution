import numpy as np
import pytest

from synthesis.active_inference import (
    CategoricalModel,
    action_posterior,
    expected_log_growth,
    score_action,
)
from synthesis.probability import ProbabilityError


def model():
    a = [[0.9, 0.2], [0.1, 0.8]]
    b = np.stack([np.eye(2), np.array([[0.2, 0.2], [0.8, 0.8]])], axis=2)
    return CategoricalModel(a, b, [0.2, 0.8], [0.5, 0.5])


def test_observation_identity_changes_posterior():
    m = model()
    q0, _ = m.infer(0)
    q1, _ = m.infer(1)
    np.testing.assert_allclose(q0, [9 / 11, 2 / 11])
    np.testing.assert_allclose(q1, [1 / 9, 8 / 9])


def test_both_efe_decompositions_agree_with_joint_enumeration():
    m, q = model(), np.array([0.3, 0.7])
    for action in range(2):
        score = score_action(m, q, action)
        qs = m.B[:, :, action] @ q
        qo = m.A @ qs
        joint = m.A * qs
        information = sum(
            joint[o, s] * np.log(joint[o, s] / (qo[o] * qs[s]))
            for o in range(2)
            for s in range(2)
        )
        assert score.information_gain == pytest.approx(information)
        assert score.expected_free_energy == pytest.approx(
            score.preference_cost - information
        )


def test_epistemic_control_separates_equal_preference_actions():
    a = [[1, 0, 0.5], [0, 1, 0.5]]
    b = np.stack(
        [np.tile([[0.5], [0.5], [0]], (1, 3)), np.tile([[0], [0], [1]], (1, 3))], axis=2
    )
    m = CategoricalModel(a, b, [0.5, 0.5], [1 / 3] * 3)
    scores = [score_action(m, m.D, i) for i in range(2)]
    assert scores[0].preference_cost == pytest.approx(scores[1].preference_cost)
    assert scores[0].information_gain == pytest.approx(np.log(2))
    assert scores[1].information_gain == pytest.approx(0)
    assert action_posterior(m, m.D)[0] == pytest.approx(2 / 3)
    np.testing.assert_allclose(action_posterior(m, m.D, 0), [0.5, 0.5])


def test_expected_growth_is_separate_from_preferences_and_agent_world_dynamics():
    m = model()
    growth = expected_log_growth(m, m.A, m.B, m.D, np.ones((2, 2)), [0, 0])
    assert growth == 0
    assert expected_log_growth(
        m, m.A, m.B, m.D, np.full((2, 2), 2), [0, 0], epistemic=False
    ) == pytest.approx(np.log(2))
    assert expected_log_growth(
        m, m.A, m.B, m.D, np.ones((2, 2)), [0.2, 0.2]
    ) == pytest.approx(-0.2)


def test_model_copies_caller_arrays():
    a = np.eye(2)
    m = CategoricalModel(a, np.eye(2)[:, :, None], [0.5, 0.5], [0.5, 0.5])
    a[0, 0] = 0
    assert m.A[0, 0] == 1
    assert not m.A.flags.writeable


def test_world_process_is_used_with_state_dependent_reproduction():
    m = model()
    world_a = np.array([[0.1, 0.8], [0.9, 0.2]])
    world_b = np.stack([[[0.7, 0.4], [0.3, 0.6]], [[0.8, 0.3], [0.2, 0.7]]], axis=2)
    world_prior = np.array([0.2, 0.8])
    reproduction = np.array([[1.1, 2.0], [0.7, 1.2]])
    costs = np.array([0.1, 0.2])
    expected = 0.0
    for s in range(2):
        for o in range(2):
            q, _ = m.infer(o)
            policy = action_posterior(m, q, precision=4)
            for a in range(2):
                for next_s in range(2):
                    expected += (
                        world_prior[s]
                        * world_a[o, s]
                        * policy[a]
                        * world_b[next_s, s, a]
                        * (np.log(reproduction[next_s, a]) - costs[a])
                    )
    actual = expected_log_growth(m, world_a, world_b, world_prior, reproduction, costs)
    assert actual == pytest.approx(expected)
    substituted = expected_log_growth(m, m.A, m.B, world_prior, reproduction, costs)
    assert not np.isclose(actual, substituted)


def test_zero_probability_world_observations_are_skipped():
    m = model()
    assert (
        expected_log_growth(m, [[1, 1], [0, 0]], m.B, m.D, np.ones((2, 2)), [0, 0]) == 0
    )


@pytest.mark.parametrize(
    "world_a,world_b,prior,r,cost,precision",
    [
        ([[1]], np.ones((2, 2, 2)), [1], [[1]], [0], 4),
        ([[0.9, 0.2], [0.1, 0.8]], np.eye(2), [0.5, 0.5], np.ones((2, 2)), [0, 0], 4),
        (
            [[0.9, 0.2], [0.1, 0.8]],
            np.stack([np.eye(2)] * 2, axis=2),
            [0.5, 0.5],
            [[1]],
            [0, 0],
            4,
        ),
        (
            [[0.9, 0.2], [0.1, 0.8]],
            np.stack([np.eye(2)] * 2, axis=2),
            [0.5, 0.5],
            np.zeros((2, 2)),
            [0, 0],
            4,
        ),
        (
            [[0.9, 0.2], [0.1, 0.8]],
            np.stack([np.eye(2)] * 2, axis=2),
            [0.5, 0.5],
            np.ones((2, 2)),
            [0, 0],
            -1,
        ),
    ],
)
def test_invalid_world_or_reproduction_is_rejected(
    world_a, world_b, prior, r, cost, precision
):
    with pytest.raises(ProbabilityError):
        expected_log_growth(model(), world_a, world_b, prior, r, cost, precision)


@pytest.mark.parametrize(
    "a,b,c,d",
    [
        ([[1]], [[[1]]], [0.5, 0.5], [1]),
        ([[1]], [[1]], [1], [1]),
        ([[1]], [[[1]]], [0], [1]),
        ([[1]], [[[0]]], [1], [1]),
    ],
)
def test_bad_model_is_rejected(a, b, c, d):
    with pytest.raises(ProbabilityError):
        CategoricalModel(a, b, c, d)


def test_bad_observation_action_and_precision_are_rejected():
    m = model()
    with pytest.raises(ProbabilityError):
        m.infer(2)
    with pytest.raises(ProbabilityError):
        score_action(m, m.D, 2)
    with pytest.raises(ProbabilityError):
        score_action(m, [1], 0)
    with pytest.raises(ProbabilityError):
        action_posterior(m, m.D, -1)
