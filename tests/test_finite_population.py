"""Independent binomial-path witnesses for terminal versus eventual fixation."""

from itertools import pairwise, product
from math import comb, exp, prod

import numpy as np
import pytest

from synthesis.finite_population import (
    ConditioningStatus,
    conditioned_deadline_step,
    conditioned_initial_law,
    conditioned_transition_row,
    deadline_fixation_probabilities,
    eventual_fixation_probabilities,
    finite_population_chain,
)
from synthesis.probability import FloatArray, ProbabilityError


@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("advantage", [0.0, 0.7])
def test_independent_binomial_paths_and_null_fallbacks(
    size: int, advantage: float
) -> None:
    chain = finite_population_chain([advantage, 0.0], size)
    # Independent PMF, using count k as the state index (lexicographic enumeration).
    reference = np.zeros((size + 1, size + 1))
    for k in range(size + 1):
        q = k * exp(advantage) / (k * exp(advantage) + size - k)
        for j in range(size + 1):
            reference[k, j] = comb(size, j) * q**j * (1 - q) ** (size - j)
    np.testing.assert_allclose(chain.transition, reference, atol=2e-15)
    horizon = 3
    messages = deadline_fixation_probabilities(chain, horizon=horizon)
    initial: FloatArray = np.arange(1, size + 2, dtype=float)
    initial /= initial.sum()
    terminal: FloatArray = np.take(messages, [horizon], axis=0).ravel()
    tilted, evidence = conditioned_initial_law(initial, terminal)
    independent_evidence = 0.0
    for path in product(range(size + 1), repeat=horizon + 1):
        raw = initial.item(path[0]) * prod(
            reference.item((a, b)) for a, b in pairwise(path)
        )
        selected = raw * (path[-1] == size) / evidence
        independent_evidence += raw * (path[-1] == size)
        for endpoint in (0, size):
            fallback: FloatArray = np.zeros(size + 1)
            fallback[endpoint] = 1
            conditioned = tilted.item(path[0])
            for step, (a, b) in enumerate(pairwise(path)):
                row = conditioned_deadline_step(
                    chain, a, remaining=horizon - step, fallback=fallback
                )
                assert row.probabilities is not None
                conditioned *= row.probabilities.item(b)
            assert conditioned == pytest.approx(selected, abs=1e-15)
    assert evidence == pytest.approx(independent_evidence, abs=2e-15)
    for m in range(horizon + 1):
        power: FloatArray = np.linalg.matrix_power(reference, m)
        expected: FloatArray = np.take(power, [size], axis=1).ravel()
        np.testing.assert_allclose(
            np.take(messages, [m], axis=0).ravel(), expected, atol=2e-15
        )
    h = eventual_fixation_probabilities(chain)
    np.testing.assert_allclose(reference @ h, h, atol=2e-15)
    assert h[1] > messages[horizon, 1]
    if advantage == 0:
        np.testing.assert_allclose(h, np.arange(size + 1) / size, atol=2e-15)
    # A harmonic event weight uses the same row at both time steps.
    row = conditioned_transition_row(chain, 1, h)
    assert row.probabilities is not None
    np.testing.assert_allclose(
        row.probabilities, np.take(reference, [1], axis=0).ravel() * h / h.item(1)
    )
    assert conditioned_transition_row(chain, 0, h).status is ConditioningStatus.NULL_ROW
    assert conditioned_transition_row(chain, 0, h).probabilities is None
    with pytest.raises(ProbabilityError, match="global.*zero evidence"):
        _ = conditioned_initial_law(
            np.eye(size + 1).take([0], axis=0).ravel(), terminal
        )


def test_multiallelic_absorption_and_event_contracts() -> None:
    chain = finite_population_chain([0, 0, 0], 3)
    h = eventual_fixation_probabilities(chain, 1)
    np.testing.assert_allclose(
        h, np.take(chain.counts, [1], axis=1).ravel() / 3, atol=1e-14
    )
    mutation = np.array([[0.9, 0.1], [0.1, 0.9]])
    recurrent = finite_population_chain([0, 0], 2, mutation)
    for function in (eventual_fixation_probabilities, deadline_fixation_probabilities):
        with pytest.raises(ProbabilityError, match="absorbing"):
            _ = function(recurrent)
    with pytest.raises(ProbabilityError, match="focal_index"):
        _ = eventual_fixation_probabilities(chain, -1)
    with pytest.raises(ProbabilityError, match="horizon"):
        _ = deadline_fixation_probabilities(chain, horizon=-1)
    with pytest.raises(ProbabilityError, match="remaining"):
        _ = conditioned_deadline_step(chain, 0, remaining=0)
    for source, message in ((-1, h), (0, [-1]), (0, np.full(h.shape, np.nan))):
        with pytest.raises(ProbabilityError):
            _ = conditioned_transition_row(chain, source, message)
    with pytest.raises(ProbabilityError, match="fallback"):
        _ = conditioned_transition_row(chain, 0, h, fallback=[1])
    with pytest.raises(ProbabilityError, match="terminal message"):
        _ = conditioned_initial_law([1], [-1])
