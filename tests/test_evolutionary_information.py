import numpy as np
import pytest

from synthesis.evolutionary_information import (
    selection_information,
    selection_transmission_price,
    selection_variational_gap,
    transmission_information,
)
from synthesis.probability import ProbabilityError, kl_divergence


def test_independent_rational_selection_and_information_identity():
    p = [0.25, 0.75]
    info = selection_information(p, np.log([4.0, 2.0]))
    np.testing.assert_allclose(info.selected, [0.4, 0.6])
    expected = 0.4 * np.log(0.4 / 0.25) + 0.6 * np.log(0.6 / 0.75)
    assert info.information_gain == pytest.approx(expected)
    assert info.log_normalizer == pytest.approx(np.log(2.5))
    assert abs(info.residual) < 1e-14


def test_scale_invariance_and_neutral_boundary():
    first = selection_information([0, 0.25, 0.75], [4, 2, 1])
    shifted = selection_information([0, 0.25, 0.75], [104, 102, 101])
    np.testing.assert_allclose(first.selected, shifted.selected, atol=1e-14)
    assert shifted.log_normalizer - first.log_normalizer == pytest.approx(100)
    assert shifted.information_gain == pytest.approx(first.information_gain)
    neutral = selection_information([0, 0.25, 0.75], [7, 7, 7])
    np.testing.assert_allclose(neutral.selected, [0, 0.25, 0.75])
    assert neutral.information_gain == pytest.approx(0, abs=1e-14)


def test_huge_neutral_common_offset_preserves_nonuniform_prior_and_gap():
    p, candidate = [0.25, 0.75], [0.6, 0.4]
    logs = [1e16, 1e16]
    neutral = selection_information(p, logs)
    np.testing.assert_allclose(neutral.selected, p, atol=1e-15)
    assert neutral.log_normalizer == 1e16
    assert neutral.selected_mean_log_weight == 1e16
    assert neutral.log_weight_offset == 1e16
    assert neutral.centered_log_normalizer == pytest.approx(0, abs=1e-15)
    assert neutral.selected_mean_centered_log_weight == 0
    assert neutral.residual == pytest.approx(0, abs=1e-14)
    assert selection_variational_gap(candidate, p, logs) == pytest.approx(
        kl_divergence(candidate, p), abs=1e-14
    )


def test_representable_huge_offset_preserves_nonconstant_relative_weights():
    # At 1e16 the float64 spacing is two, so this difference remains representable.
    p, candidate = [0.25, 0.75], [0.6, 0.4]
    baseline = selection_information(p, [0.0, 2.0])
    shifted = selection_information(p, [1e16, 1e16 + 2.0])
    np.testing.assert_allclose(shifted.selected, baseline.selected, atol=1e-15)
    assert shifted.information_gain == pytest.approx(baseline.information_gain)
    assert shifted.centered_log_normalizer == baseline.centered_log_normalizer
    assert shifted.selected_mean_centered_log_weight == (
        baseline.selected_mean_centered_log_weight
    )
    assert shifted.residual == pytest.approx(0, abs=1e-14)
    assert selection_variational_gap(candidate, p, [1e16, 1e16 + 2.0]) == (
        pytest.approx(selection_variational_gap(candidate, p, [0.0, 2.0]))
    )


def test_unrepresentable_supported_log_weight_spread_is_refused():
    with pytest.raises(ProbabilityError, match="spread exceeds finite precision"):
        selection_information([0.5, 0.5], [-1e308, 1e308])
    with pytest.raises(ProbabilityError, match="spread exceeds finite precision"):
        selection_variational_gap([1, 0], [0.5, 0.5], [-1e308, 1e308])


def test_unsupported_log_weights_do_not_change_the_centering_reference():
    info = selection_information([1, 0], [-1e308, 1e308])
    np.testing.assert_array_equal(info.selected, [1, 0])
    assert info.residual == 0
    assert selection_variational_gap([1, 0], [1, 0], [-1e308, 1e308]) == 0


def test_variational_gap_equals_independent_kl_with_nonoptimal_candidate():
    p, logs, r = [0.25, 0.75], np.log([4.0, 2.0]), [0.6, 0.4]
    info = selection_information(p, logs)
    assert selection_variational_gap(r, p, logs) == pytest.approx(
        kl_divergence(r, info.selected)
    )
    assert selection_variational_gap(info.selected, p, logs) == pytest.approx(0)
    assert selection_variational_gap([0.5, 0.5], [1, 0], [0, 1]) == np.inf
    # q[0] rounds to zero, but its logarithm and the variational gap remain finite.
    assert selection_variational_gap([1, 0], [0.5, 0.5], [-1000, 0]) == pytest.approx(
        1000
    )


def test_entropy_can_increase_under_selection():
    info = selection_information([0.9, 0.1], np.log([1, 9]))
    np.testing.assert_allclose(info.selected, [0.5, 0.5])
    assert info.information_gain > 0
    assert info.entropy_change > 0


def test_channel_erases_information_and_identity_preserves_it():
    p, logs = [0.25, 0.75], np.log([4, 2])
    identity = transmission_information(p, logs, np.eye(2))
    assert identity.information_loss == pytest.approx(0)
    erased = transmission_information(p, logs, [[0.3, 0.3], [0.7, 0.7]])
    assert erased.descendant_kl == pytest.approx(0, abs=1e-14)
    assert erased.information_loss == pytest.approx(erased.ancestral_kl)
    rectangular = transmission_information(p, logs, [[1, 1]])
    assert rectangular.descendant_kl == 0


def test_random_channels_contract_kl_for_independently_sampled_laws():
    rng = np.random.default_rng(762)
    for _ in range(30):
        p = rng.dirichlet(np.ones(4))
        kernel = np.column_stack([rng.dirichlet(np.ones(3)) for _ in range(4)])
        result = transmission_information(p, rng.normal(size=4), kernel)
        assert result.information_loss >= -1e-13


def test_rectangular_kernel_price_equals_explicit_descendant_mean_change():
    p, fitness = np.array([0.25, 0.75]), np.array([4.0, 2.0])
    kernel = np.array([[0.8, 0.2], [0.1, 0.3], [0.1, 0.5]])
    parent, child = np.array([0.0, 2.0]), np.array([0.0, 1.0, 4.0])
    partition = selection_transmission_price(p, fitness, parent, child, kernel)
    q = p * fitness / (p @ fitness)
    assert partition.change == pytest.approx((kernel @ q) @ child - p @ parent)
    assert abs(partition.residual) < 1e-14


def test_mutation_can_reverse_fixed_fitness_selection_gain():
    partition = selection_transmission_price(
        [0.5, 0.5], [2, 1], [2, 1], [2, 1], [[0, 1], [1, 0]]
    )
    assert partition.selection == pytest.approx(1 / 6)
    assert partition.transmission == pytest.approx(-1 / 3)
    assert partition.change == pytest.approx(-1 / 6)
    assert abs(partition.residual) < 1e-14


@pytest.mark.parametrize("logs", [[0], [0, np.nan], [0, np.inf], [0, -np.inf]])
def test_information_rejects_invalid_or_nonfinite_log_weights(logs):
    with pytest.raises(ProbabilityError, match="log weights"):
        selection_information([0.5, 0.5], logs)


def test_dimensions_and_invalid_transmission_are_refused():
    with pytest.raises(ProbabilityError, match="candidate"):
        selection_variational_gap([1], [0.5, 0.5], [0, 1])
    with pytest.raises(ProbabilityError, match="source dimension"):
        transmission_information([0.5, 0.5], [0, 1], [[1]])
    for kernel, trait in [([[1]], [1]), ([[1, 1]], [1, 2]), ([[1, 1]], [np.nan])]:
        with pytest.raises(ProbabilityError, match="dimensions"):
            selection_transmission_price([0.5, 0.5], [1, 2], [0, 1], trait, kernel)
    with pytest.raises(ProbabilityError):
        transmission_information([0.5, 0.5], [0, 1], [[0.2, 0.2]])


def test_transmission_underflow_is_unavailable_instead_of_infinite_information():
    # Exact Kq is supported by Kp, but 1e-300 * 1e-100 rounds to zero.
    with pytest.raises(ProbabilityError, match="underflowed reference support"):
        transmission_information(
            [1e-300, 1.0], [1000.0, 0.0], [[1e-100, 0.0], [1.0, 1.0]]
        )
