"""Finite controls for analytical displays; these do not extend Lean admission."""

import numpy as np
import pytest
from scipy.special import rel_entr, softmax

from synthesis.active_inference import (
    CategoricalModel,
    action_posterior,
    expected_log_growth,
    score_action,
)
from synthesis.evolutionary_information import (
    selection_transmission_price,
    transmission_information,
)
from synthesis.gnn_runtime import reset_session, runtime_receipt
from synthesis.probability import ProbabilityError, kl_divergence
from synthesis.selection import replicator_mutator


@pytest.mark.integration
def test_reproductive_alignment_requires_full_native_policy_odds():
    reset_session()
    # Every action assigns its corresponding next state; all cues are possible.
    transition = np.repeat(np.eye(3)[:, None, :], 3, axis=1)
    factors = np.array([1.0, 2.0, 4.0])
    model = CategoricalModel(
        np.eye(3), transition, factors / factors.sum(), [1 / 3] * 3
    )
    belief, _ = model.infer(0)
    precision = 0.8
    efe = np.array(
        [score_action(model, belief, a).expected_free_energy for a in range(3)]
    )
    policy = action_posterior(model, belief, precision)
    np.testing.assert_allclose(efe, -np.log(model.C), atol=1e-12)
    odds = np.log(policy[:, None] / policy[None, :])
    np.testing.assert_allclose(
        odds, -precision * (efe[:, None] - efe[None, :]), atol=1e-12
    )
    for values, aligned in ((factors, True), (np.array([3.0, 2.0, 4.0]), False)):
        reproductive_value = np.log(values)  # Deterministic assigned-state reference.
        reference = softmax(precision * reproductive_value)
        reference_odds = precision * (
            reproductive_value[:, None] - reproductive_value[None, :]
        )
        assert bool(np.allclose(policy, reference, atol=1e-12)) is aligned
        assert bool(np.allclose(odds, reference_odds, atol=1e-12)) is aligned
        # The preferred action stays the same even when the complete laws differ.
        assert np.argmax(reference) == np.argmax(policy) == 2
        reproduction = np.tile(values, (3, 1))
        growth = expected_log_growth(
            model, model.A, model.B, model.D, reproduction, np.zeros(3), precision
        )
        assert growth == pytest.approx(policy @ reproductive_value, abs=1e-12)
        np.testing.assert_allclose(
            action_posterior(model, belief, precision), policy, atol=1e-12
        )
        np.testing.assert_allclose(
            [score_action(model, belief, a).expected_free_energy for a in range(3)],
            efe,
            atol=1e-12,
        )
    np.testing.assert_allclose(action_posterior(model, belief, 0), softmax(np.zeros(3)))
    assert runtime_receipt().models[0].posterior_calls > 0
    assert runtime_receipt().models[0].action_score_calls > 0


@pytest.mark.integration
@pytest.mark.parametrize("epistemic", [True, False])
def test_extreme_precision_preserves_action_and_episode_laws(epistemic: bool) -> None:
    transition = np.repeat(np.eye(8)[:, None, :3], 8, axis=1)
    preferences = [0.04, 0.08, 0.12, *([0.152] * 5)]
    model = CategoricalModel(np.eye(8), transition, preferences, [1 / 8] * 8)
    belief, _ = model.infer(0)
    np.testing.assert_array_equal(action_posterior(model, belief, 1e308), [0, 0, 1])
    growth = expected_log_growth(
        model,
        model.A,
        model.B,
        model.D,
        np.tile([1.0, 2.0, 4.0], (8, 1)),
        np.zeros(3),
        precision=1e308,
        epistemic=epistemic,
    )
    assert growth == pytest.approx(np.log(4.0))


@pytest.mark.parametrize(
    "kind", ["identity", "sufficient_partition", "mixed_partition", "erasure"]
)
def test_sparse_channel_loss_is_the_conditional_kl_remainder(kind):
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.0])
    weights = np.array([2.0, 2.0, 5.0, 5.0, 13.0])
    q = p * weights / (p @ weights)
    if kind == "identity":
        channel = np.eye(5)
    elif kind == "sufficient_partition":
        channel = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]])
    elif kind == "mixed_partition":
        channel = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 0, 1]])
    else:
        channel = np.tile([[0.4], [0.6], [0.0]], (1, 5))
    prior, selected = channel @ p, channel @ q
    remainder = 0.0
    conditionals_equal = True
    for row, mass_p, mass_q in zip(channel, prior, selected, strict=True):
        if mass_q == 0:
            assert mass_p == 0  # The zero-probability output has no conditional law.
            continue
        ancestral_p, ancestral_q = row * p / mass_p, row * q / mass_q
        remainder += mass_q * np.sum(rel_entr(ancestral_q, ancestral_p))
        conditionals_equal &= bool(np.allclose(ancestral_q, ancestral_p, atol=1e-12))
    independent_loss = np.sum(rel_entr(q, p)) - np.sum(rel_entr(selected, prior))
    actual = transmission_information(p, np.log(weights), channel)
    assert actual.information_loss == pytest.approx(independent_loss, abs=1e-12)
    assert actual.information_loss == pytest.approx(remainder, abs=1e-12)
    preserves = kind in {"identity", "sufficient_partition"}
    assert conditionals_equal is preserves
    if preserves:
        assert actual.information_loss == pytest.approx(0, abs=1e-12)
    else:
        assert actual.information_loss > 1e-3
    if kind == "erasure":
        assert actual.descendant_kl == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("overlap", [False, True])
def test_zero_weight_transmission_recovers_laws_only_for_constant_weights(overlap):
    # Given zero weights and an absent ancestor with arbitrary weight, some
    # outputs occur only under the prior. Use direct weights outside the log API.
    p = np.array([0.25, 0.25, 0.5, 0.0])
    w = np.array([0.0, 0.0, 2.0, 13.0])
    q = p * w / (p @ w)
    k = np.array([[0.5, 0.25, 0, 0], [0.5, 0.75, 0, 0], [0, 0, 1, 1]])
    if overlap:
        k[:, 0] = [0.5, 0.0, 0.5]
    # When the first ancestor can also produce the selected output, its
    # posterior under the ancestor law gains mass at the expense of type 3.
    kp, kq = k @ p, k @ q
    reverse = k * p / kp[:, None]
    loss = kl_divergence(q, p) - kl_divergence(kq, kp)
    constant = all(np.ptp(w[(row * p) > 0]) == 0 for row in k)
    # Then the selected output has prior probability 5/8 or 1/2. Its
    # posterior puts 4/5 or all mass on the only selected ancestor.
    np.testing.assert_allclose(kq, [0, 0, 1])
    np.testing.assert_allclose(kp @ reverse, p)
    assert loss == pytest.approx(np.log(5 / 4) if overlap else 0, abs=1e-12)
    assert loss == pytest.approx(np.sum(rel_entr(q, reverse[2])), abs=1e-12)
    assert constant is (not overlap)
    assert bool(np.allclose(kq @ reverse, q)) is constant


@pytest.mark.parametrize("later", [[2.0, 1.0], [0.5, 0.5], [1.0, 3.0]])
def test_changed_evaluation_adds_a_separate_term_to_fixed_fitness_price(later):
    p, w = np.array([0.5, 0.5]), np.array([2.0, 1.0])
    channel, later = np.array([[0, 1], [1, 0]]), np.asarray(later)
    descendant = replicator_mutator(p, np.log(w), channel)
    fixed = selection_transmission_price(p, w, w, w, channel)
    changed = selection_transmission_price(p, w, w, later, channel)
    environment = descendant @ (later - w)
    variance_gain = (p @ ((w - p @ w) ** 2)) / (p @ w)
    assert fixed.selection == pytest.approx(variance_gain)
    assert fixed.selection == pytest.approx(1 / 6)
    assert fixed.transmission == pytest.approx(-1 / 3)
    expected = descendant @ later - p @ w
    assert expected == pytest.approx(fixed.selection + fixed.transmission + environment)
    assert changed.change == pytest.approx(expected)
    assert changed.transmission == pytest.approx(fixed.transmission + environment)


def test_rectangular_price_requires_a_descendant_observable_on_its_own_carrier():
    channel = np.array([[1, 0], [0, 0.5], [0, 0.5]])
    with pytest.raises(ProbabilityError, match="square"):
        replicator_mutator([0.5, 0.5], np.log([2, 1]), channel)
    with pytest.raises(ProbabilityError, match="dimensions"):
        selection_transmission_price([0.5, 0.5], [2, 1], [2, 1], [2, 1], channel)
    result = selection_transmission_price(
        [0.5, 0.5], [2, 1], [2, 1], [0, 1, 4], channel
    )
    # Distinct carriers admit the general identity, with an explicit child trait.
    assert result.change == pytest.approx(5 / 6 - 3 / 2)
    assert result.residual == pytest.approx(0, abs=1e-12)
