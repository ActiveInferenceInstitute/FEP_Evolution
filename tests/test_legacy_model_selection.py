"""Support-aware model comparison through the retained public entry points."""

import subprocess
import sys
from collections.abc import Callable
from math import exp, log
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import ArrayLike

from phylogenetic.evolutionary_processes import (
    bayesian_model_selection,
    compute_model_evidence,
)
from synthesis.probability import FloatArray, ProbabilityError


def _constant(value: float) -> Callable[[FloatArray, FloatArray], float]:
    def likelihood(_datum: FloatArray, _parameters: FloatArray) -> float:
        return value

    return likelihood


def test_model_posterior_recovers_exact_prior_weighted_evidence() -> None:
    # Given parameter-independent likelihoods, the integral is known exactly.
    data: FloatArray = np.zeros((2, 1))
    prior: FloatArray = np.array([0.2, 0.8])
    # When evidence is combined with a nonuniform model prior.
    index, posterior, evidence = bayesian_model_selection(
        data, [_constant(0.5), _constant(0.25)], prior
    )
    # Then the two unnormalized model masses both equal 0.05.
    assert index == 0
    np.testing.assert_allclose(posterior, [0.5, 0.5], atol=1e-14)
    np.testing.assert_allclose(evidence, np.log([0.25, 0.0625]), atol=1e-14)
    np.testing.assert_array_equal(prior, [0.2, 0.8])


def test_zero_prior_excludes_a_model_without_log_zero_warning() -> None:
    # Given a valid sparse prior, the excluded model still has finite evidence.
    data: FloatArray = np.zeros((1, 1))
    # When the legacy public method runs with floating-point warnings as errors.
    with np.errstate(divide="raise", invalid="raise"):
        index, posterior, evidence = bayesian_model_selection(
            data, [_constant(0.25), _constant(0.75)], [1.0, 0.0]
        )
    # Then prior support is exact, rather than repaired by clipping.
    assert index == 0
    np.testing.assert_array_equal(posterior, [1.0, 0.0])
    assert np.all(np.isfinite(evidence))


@pytest.mark.parametrize(
    "prior,second_likelihood", (([0.5, 0.5], 0.0), ([1.0, 0.0], 1.0))
)
def test_zero_supported_evidence_rejects_an_undefined_posterior(
    prior: ArrayLike,
    second_likelihood: float,
) -> None:
    # Given no evidence on any model permitted by the prior.
    data: FloatArray = np.zeros((1, 1))
    models = [_constant(0.0), _constant(second_likelihood)]
    # When updating, then fail explicitly rather than returning NaN or reviving
    # an excluded model with positive evidence.
    with (
        np.errstate(divide="raise", invalid="raise"),
        pytest.raises(ProbabilityError, match="zero evidence"),
    ):
        _ = bayesian_model_selection(data, models, prior)


def test_impossible_model_is_allowed_beside_supported_positive_evidence() -> None:
    # Given one impossible and one possible model under the uniform prior.
    data: FloatArray = np.zeros((2, 1))
    # When the posterior is computed in log space.
    index, posterior, evidence = bayesian_model_selection(
        data, [_constant(0.0), _constant(0.5)]
    )
    # Then the impossible model has precisely zero posterior and -infinite log evidence.
    assert index == 1
    np.testing.assert_array_equal(posterior, [0.0, 1.0])
    assert evidence.item(0) == -np.inf
    assert evidence.item(1) == pytest.approx(log(0.25))


def test_tiny_positive_likelihoods_recover_exact_model_odds() -> None:
    # Given ten observations whose raw likelihood products both underflow.
    data: FloatArray = np.zeros((10, 1))
    # When evidence and the posterior retain their log representation.
    index, posterior, evidence = bayesian_model_selection(
        data, [_constant(1e-300), _constant(2e-300)]
    )
    # Then exact odds are 1:2**10, not a zero-evidence event.
    assert index == 1
    np.testing.assert_allclose(posterior, [1 / 1025, 1024 / 1025], atol=1e-12)
    assert np.all(np.isfinite(evidence))


def test_many_tiny_likelihoods_preserve_model_prior_and_normalization() -> None:
    # Equal parameter-independent likelihoods imply the prior is the posterior.
    data: FloatArray = np.zeros((1000, 1))
    likelihood = _constant(1e-300)
    index, posterior, evidence = bayesian_model_selection(
        data, [likelihood, likelihood], [0.2, 0.8]
    )
    assert index == 1
    np.testing.assert_allclose(posterior, [0.2, 0.8], rtol=0, atol=1e-14)
    np.testing.assert_allclose(evidence, 1000 * log(1e-300), rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "prior",
    ([1.0], [[0.5, 0.5]], [-0.1, 1.1], [0.0, 0.0], [1.0, 1.0], [np.nan, 1.0]),
)
def test_invalid_model_prior_is_rejected_before_callbacks(prior: ArrayLike) -> None:
    # Given an invalid prior and callbacks that must not execute for invalid input.
    def forbidden(_datum: FloatArray, _parameters: FloatArray) -> float:
        pytest.fail("model callback executed before prior admission")

    # When called, then the shared probability contract rejects the prior first.
    with pytest.raises(ProbabilityError):
        _ = bayesian_model_selection(np.zeros((1, 1)), [forbidden, forbidden], prior)


def test_empty_model_space_rejects_before_uniform_prior_division() -> None:
    # Given no candidate models; when called, then no invalid uniform prior is made.
    with np.errstate(divide="raise", invalid="raise"), pytest.raises(ProbabilityError):
        _ = bayesian_model_selection(np.zeros((1, 1)), [])


def test_model_comparison_preserves_legacy_evidence_rng_sequence() -> None:
    # Given the public evidence method's original global-RNG sampling sequence.
    def gaussian(datum: FloatArray, parameters: FloatArray) -> float:
        residual = datum.item(0) - parameters.item(0)
        return exp(-0.5 * residual**2)

    data: FloatArray = np.zeros((2, 1))
    state = np.random.get_state()
    try:
        np.random.seed(204)
        expected_evidence = [
            compute_model_evidence(data, gaussian),
            compute_model_evidence(data, gaussian),
        ]
        expected_next_draw = np.random.normal()
        np.random.seed(204)
        # When using the high-level public comparison.
        _, _, evidence = bayesian_model_selection(data, [gaussian, gaussian])
        actual_next_draw = np.random.normal()
        # Then model order, draw consumption and evidence callback semantics agree.
        np.testing.assert_array_equal(evidence, expected_evidence)
        assert actual_next_draw == expected_next_draw
    finally:
        np.random.set_state(state)


def test_src_public_layout_works_without_a_top_level_synthesis_path() -> None:
    # Given only the repository root, rather than the tests' dual-path setup.
    repository = Path(__file__).resolve().parents[1]
    program = (
        "import sys\n"
        f"sys.path.insert(0, {str(repository)!r})\n"
        "import numpy as np\n"
        "import src\n"
        "index, posterior, _ = src.bayesian_model_selection(\n"
        "    np.zeros((1, 1)), [lambda x, p: 0.25, lambda x, p: 0.75])\n"
        "print(index, posterior.item(0), posterior.item(1))\n"
    )
    # When importing and running the historical public API in an isolated interpreter.
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", program],
        capture_output=True,
        check=True,
        text=True,
        timeout=15,
    )
    # Then its real posterior is available without environment path repair.
    assert tuple(float(value) for value in result.stdout.split()) == pytest.approx(
        (1.0, 0.25, 0.75)
    )
