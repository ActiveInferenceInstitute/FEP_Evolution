import numpy as np
import pytest

from synthesis.active_inference import CategoricalModel, action_posterior
from synthesis.planning import plan_actions
from synthesis.probability import FloatArray, ProbabilityError


def model() -> CategoricalModel:
    return CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.stack([np.eye(2), [[0.2, 0.2], [0.8, 0.8]]], axis=2),
        [0.2, 0.8],
        [0.3, 0.7],
    )


@pytest.mark.parametrize("precision", [0.0, 1.0, 4.0])
def test_horizon_one_matches_existing_policy(precision: float) -> None:
    m = model()
    result = plan_actions(m, m.D, precision=precision)
    np.testing.assert_allclose(
        result.probabilities, action_posterior(m, m.D, precision)
    )
    assert result.horizon == 1
    assert not result.action_values.flags.writeable
    assert not result.probabilities.flags.writeable


def test_two_steps_matches_independent_enumeration() -> None:
    m = model()
    precision, discount = 1.3, 0.6

    def immediate(q: FloatArray, action: int) -> float:
        states = m.B[:, :, action] @ q
        outcomes = m.A @ states
        risk = sum(float(p * np.log(p / c)) for p, c in zip(outcomes, m.C))
        ambiguity = -sum(
            float(states[s] * m.A[o, s] * np.log(m.A[o, s]))
            for s in range(2)
            for o in range(2)
        )
        return risk + ambiguity

    expected = []
    for action in range(2):
        predicted = m.B[:, :, action] @ m.D
        future = 0.0
        for outcome in range(2):
            joint = predicted * m.A[outcome]
            mass = float(sum(joint))
            posterior = joint / mass
            values = np.array([immediate(posterior, a) for a in range(2)])
            weights = np.exp(-precision * values)
            future += mass * float(weights @ values / sum(weights))
        expected.append(immediate(m.D, action) + discount * future)
    actual = plan_actions(m, m.D, 2, precision, discount)
    np.testing.assert_allclose(actual.action_values, expected, atol=1e-12)
    assert not np.allclose(actual.action_values, plan_actions(m, m.D).action_values)


def test_delayed_bad_outcome_reverses_preferred_action() -> None:
    first = np.eye(4)[:, [1, 3, 2, 3]]
    second = np.eye(4)[:, [2, 3, 2, 3]]
    m = CategoricalModel(
        np.eye(4),
        np.stack([first, second], axis=2),
        [0.01, 0.6, 0.3, 0.09],
        [1, 0, 0, 0],
    )
    result = plan_actions(m, m.D, 2)
    assert np.argmax(plan_actions(m, m.D, 1).probabilities) == 0
    assert np.argmax(result.probabilities) == 1
    np.testing.assert_allclose(
        result.action_values, [-np.log(0.6 * 0.09), -np.log(0.3**2)]
    )


def test_zero_discount_and_zero_precision() -> None:
    m = model()
    result = plan_actions(m, m.D, 4, 0, 0)
    np.testing.assert_allclose(
        result.action_values, plan_actions(m, m.D, 1).action_values
    )
    np.testing.assert_allclose(result.probabilities, [0.5, 0.5])


@pytest.mark.parametrize("horizon", [0, 5, True, 1.0])
def test_invalid_horizon_rejected(horizon: int) -> None:
    m = model()
    with pytest.raises(ProbabilityError, match="horizon"):
        plan_actions(m, m.D, horizon)


@pytest.mark.parametrize(
    "precision,discount",
    [(-1, 1), (np.inf, 1), (np.nan, 1), (1, -0.1), (1, 1.1), (1, np.nan)],
)
def test_invalid_decision_parameters_rejected(
    precision: float, discount: float
) -> None:
    m = model()
    with pytest.raises(ProbabilityError):
        plan_actions(m, m.D, precision=precision, discount=discount)


@pytest.mark.parametrize("belief", [[1], [-0.1, 1.1], [0.2, 0.2], [np.nan, 0]])
def test_invalid_belief_rejected(belief: list[float]) -> None:
    with pytest.raises(ProbabilityError):
        plan_actions(model(), belief)


def test_observation_contingent_vs_unobserved_continuation_native_and_independent() -> (
    None
):
    from synthesis.gnn_runtime import model_identity, reset_session, runtime_receipt

    m = model()
    precision, discount = 1.3, 0.6

    def immediate(q: FloatArray, action: int) -> float:
        states = m.B[:, :, action] @ q
        outcomes = m.A @ states
        return float(
            sum(outcomes * np.log(outcomes / m.C))
            - sum(states * np.sum(m.A * np.log(m.A), axis=0))
        )

    expected = []
    for action in range(2):
        predicted = m.B[:, :, action] @ m.D
        values = np.array([immediate(predicted, a) for a in range(2)])
        weights = np.exp(-precision * values)
        expected.append(
            immediate(m.D, action) + discount * float(weights @ values / weights.sum())
        )
    reset_session()
    unobserved = plan_actions(
        m, m.D, 2, precision, discount, observation_contingent=False
    )
    native = next(
        r for r in runtime_receipt().models if r.model_sha256 == model_identity(m)
    )
    assert native.action_score_calls > 0 and native.posterior_calls == 0
    np.testing.assert_allclose(unobserved.action_values, expected, atol=2e-15)
    observed = plan_actions(m, m.D, 2, precision, discount)
    native = next(
        r for r in runtime_receipt().models if r.model_sha256 == model_identity(m)
    )
    assert native.posterior_calls > 0
    assert np.max(np.abs(observed.action_values - unobserved.action_values)) > 0.001
    # Zero discount removes continuation, so the information protocols agree.
    np.testing.assert_allclose(
        plan_actions(m, m.D, 2, discount=0, observation_contingent=False).action_values,
        plan_actions(m, m.D, 2, discount=0).action_values,
    )
