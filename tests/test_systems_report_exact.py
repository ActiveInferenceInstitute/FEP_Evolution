"""Exact ecosystem contrasts and census tables recomputed from retained arrays."""

import numpy as np
import pytest

from synthesis.active_inference import CategoricalModel
from synthesis.ecosystem import run_ecosystem
from synthesis.ecosystem_config import EcosystemConfig
from synthesis.gnn_runtime import reset_session
from synthesis.operator_witness import run_operator_witness
from synthesis.probability import FloatArray
from synthesis.systems_report import systems_values


def _propagate(kernel: FloatArray, start: int, generations: int) -> FloatArray:
    """Hand-rolled census-law history from a point mass at the declared start."""
    history: FloatArray = np.zeros((generations + 1, 6))
    history[0, start] = 1.0
    for generation in range(generations):
        for following in range(6):
            history[generation + 1, following] = sum(
                kernel.item(following, current) * history.item(generation, current)
                for current in range(6)
            )
    return history


def test_rendered_exact_contrasts_match_independent_propagation() -> None:
    # Given a small study and the retained one-step kernels of its arms.
    reset_session()
    config = EcosystemConfig(generations=3, replicates=8)
    result = run_ecosystem(config)
    arrays = dict(result.arrays)
    model = CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.array([[0.8, 0.3], [0.2, 0.7]])[:, :, None],
        [0.5, 0.5],
        (0.4, 0.6),
    )
    tokens = {
        value.key: value.rendered
        for value in systems_values(result, run_operator_witness(model))
    }
    start = 3 * config.initial_resource + config.initial_type1_count
    # When each arm's law is propagated from the declared start by hand.
    laws = [
        _propagate(arrays["transition"][arm], start, config.generations)
        for arm in (0, 1)
    ]
    replete = [law[:, 3:].sum(axis=1) for law in laws]
    type_one = [
        sum(law.item(-1, state) * (state % 3) / 2 for state in range(6)) for law in laws
    ]
    time_averaged = float(np.mean(replete[0][1:] - replete[1][1:]))
    endpoint = replete[0].item(-1) - replete[1].item(-1)
    # Then the rendered exact tokens equal the independent values.
    assert float(tokens["ecosystem.exact_resource_effect"]) == pytest.approx(
        time_averaged, abs=1e-6
    )
    assert float(tokens["ecosystem.exact_endpoint_resource_effect"]) == pytest.approx(
        endpoint, abs=1e-6
    )
    assert float(tokens["ecosystem.exact_type1_effect"]) == pytest.approx(
        type_one[0] - type_one[1], abs=1e-6
    )
    # And the estimate token is the simulated endpoint difference of the arms.
    final = arrays["resource"][:, :, -1]
    estimate = float(np.mean(final[0]) - np.mean(final[1]))
    assert float(tokens["ecosystem.endpoint_resource_estimate"]) == pytest.approx(
        estimate, abs=1e-6
    )


def test_published_state_and_kernel_tables_match_retained_arrays() -> None:
    # Given the same small study.
    reset_session()
    config = EcosystemConfig(generations=2, replicates=4)
    result = run_ecosystem(config)
    model = CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.array([[0.8, 0.3], [0.2, 0.7]])[:, :, None],
        [0.5, 0.5],
        (0.4, 0.6),
    )
    tokens = {
        value.key: value.rendered
        for value in systems_values(result, run_operator_witness(model))
    }
    arrays = dict(result.arrays)
    start = 3 * config.initial_resource + config.initial_type1_count
    # When the state table is read back, its labels follow resource-major order.
    lines = tokens["ecosystem.census_states_table"].splitlines()
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    assert cells[2][1:] == ["Scarce"] * 3 + ["Replete"] * 3
    assert cells[3][1:] == ["0", "1", "2"] * 2
    # Then the initial law is a point mass at the declared start.
    expected_initial = ["1" if state == start else "0" for state in range(6)]
    assert cells[4][1:] == expected_initial
    # And each kernel table reproduces its retained matrix and has unit columns.
    for arm, name in enumerate(("coupled", "decoupled", "neutral")):
        rows = tokens["ecosystem.kernel_" + name].splitlines()[2:]
        table = np.array(
            [[float(cell) for cell in row.strip("|").split("|")[1:]] for row in rows]
        )
        np.testing.assert_allclose(table, arrays["transition"][arm], atol=5e-4)
        np.testing.assert_allclose(table.sum(axis=0), 1.0, atol=3e-3)
