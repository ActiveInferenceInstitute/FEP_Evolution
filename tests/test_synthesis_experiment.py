from pathlib import Path

import numpy as np
import pytest

from synthesis.active_inference import CategoricalModel
from synthesis.artifacts import write_experiment
from synthesis.experiment import run_experiment


@pytest.fixture(scope="module")
def experiment():
    a = [[0.9, 0.2], [0.1, 0.8]]
    b = np.stack([[[0.9, 0.3], [0.1, 0.7]], [[0.2, 0.1], [0.8, 0.9]]], axis=2)
    model = CategoricalModel(a, b, [1 / (1 + np.e), np.e / (1 + np.e)], [0.5, 0.5])
    return run_experiment(model)


def test_selection_trajectory_matches_constant_growth_closed_form(experiment):
    expected = np.exp(80 * (experiment.growth - max(experiment.growth)))
    expected /= expected.sum()
    np.testing.assert_allclose(experiment.selected[-1], expected, atol=1e-13)
    np.testing.assert_allclose(experiment.neutral, np.full((81, 3), 1 / 3), atol=1e-13)
    np.testing.assert_allclose(experiment.drift.sum(axis=2), 1, atol=1e-13)
    assert np.all(experiment.drift >= 0)
    assert not np.allclose(experiment.selected[-1], experiment.mutated[-1])


def test_delivered_arrays_and_figure_represent_the_experiment(
    experiment, tmp_path: Path
):
    table = write_experiment(experiment, tmp_path)
    with np.load(tmp_path / "experiment.npz") as saved:
        np.testing.assert_array_equal(saved["selected"], experiment.selected)
        np.testing.assert_array_equal(saved["drift"], experiment.drift)
    assert "matched" in table
    assert (tmp_path / "figures/synthesis.png").read_bytes().startswith(b"\x89PNG")
