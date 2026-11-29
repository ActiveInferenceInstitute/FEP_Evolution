from pathlib import Path
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from synthesis.active_inference import CategoricalModel
from synthesis.analysis import StudyStatistics, analyze_experiment
from synthesis.experiment import Experiment, run_experiment
from synthesis.extensions import ExtensionStudy, run_extensions
from synthesis.study import load_study
from synthesis.visuals import (
    build_evolution_figure,
    build_learning_figure,
    build_robustness_figure,
    build_uncertainty_figure,
    write_figures,
)


@pytest.fixture(scope="module")
def visual_study() -> tuple[Experiment, ExtensionStudy, StudyStatistics]:
    config = load_study().model_copy(
        update={
            "generations": 6,
            "replicates": 12,
            "population_size": 40,
            "population_grid": (20, 40, 80),
            "bootstrap_draws": 200,
            "learning_observations": 12,
            "planning_horizons": (1, 2),
        }
    )
    model = CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.stack([[[0.9, 0.3], [0.1, 0.7]], [[0.2, 0.1], [0.8, 0.9]]], axis=2),
        [1 / (1 + np.e), np.e / (1 + np.e)],
        [0.5, 0.5],
    )
    result = run_experiment(model, config=config)
    return result, run_extensions(model, result), analyze_experiment(result)


def test_evolution_lines_match_actual_arrays(
    visual_study: tuple[Experiment, ExtensionStudy, StudyStatistics],
) -> None:
    result, _, _ = visual_study
    fig = build_evolution_figure(result)
    try:
        for trait in range(3):
            np.testing.assert_array_equal(
                fig.axes[0].lines[trait].get_ydata(), result.selected[:, trait]
            )
            np.testing.assert_array_equal(
                fig.axes[1].lines[trait].get_ydata(), result.mutated[:, trait]
            )
            np.testing.assert_array_equal(
                fig.axes[2].lines[trait].get_ydata(),
                np.median(result.drift[:, :, trait], axis=0),
            )
            np.testing.assert_array_equal(
                fig.axes[3].lines[trait].get_ydata(), result.cost_growth[:, trait]
            )
        assert fig.axes[2].get_xlim() == (0, 6)
        assert fig.axes[2].get_ylim() == (0, 1)
    finally:
        plt.close(fig)


def test_uncertainty_intervals_and_variance_match_observations(
    visual_study: tuple[Experiment, ExtensionStudy, StudyStatistics],
) -> None:
    result, _, stats = visual_study
    fig = build_uncertainty_figure(result, stats.drift, stats.paired)
    try:
        for trait in range(3):
            predictive = fig.axes[1].collections[2 * trait].get_paths()[0].vertices
            mean_interval = (
                fig.axes[1].collections[2 * trait + 1].get_paths()[0].vertices
            )
            np.testing.assert_allclose(
                predictive[:, 0],
                [
                    stats.drift.predictive_interval.lower[trait],
                    stats.drift.predictive_interval.upper[trait],
                ],
            )
            np.testing.assert_allclose(
                mean_interval[:, 0],
                [
                    stats.drift.mean_interval.lower[trait],
                    stats.drift.mean_interval.upper[trait],
                ],
            )
            np.testing.assert_array_equal(
                fig.axes[2].lines[2 * trait].get_ydata(),
                np.var(result.drift[:, :, trait], axis=0, ddof=1),
            )
            np.testing.assert_array_equal(
                fig.axes[2].lines[2 * trait + 1].get_ydata(),
                np.var(result.neutral_drift[:, :, trait], axis=0, ddof=1),
            )
    finally:
        plt.close(fig)


def test_robustness_and_learning_show_retained_measurements(
    visual_study: tuple[Experiment, ExtensionStudy, StudyStatistics],
) -> None:
    result, extension, _ = visual_study
    robustness = build_robustness_figure(extension, result.config)
    learning = build_learning_figure(extension, result.config)
    try:
        for trait in range(3):
            np.testing.assert_array_equal(
                robustness.axes[0].lines[trait].get_ydata(),
                extension.mutation_endpoints[:, trait],
            )
            np.testing.assert_array_equal(
                robustness.axes[1].lines[trait].get_ydata(),
                extension.reliability_growth[:, trait],
            )
            np.testing.assert_array_equal(
                robustness.axes[2].lines[trait].get_ydata(),
                np.std(extension.population_final[:, :, trait], axis=1, ddof=1),
            )
        for action in range(2):
            np.testing.assert_array_equal(
                learning.axes[0].lines[action].get_ydata(),
                extension.planning_probabilities[:, action],
            )
        np.testing.assert_array_equal(
            learning.axes[1].lines[0].get_ydata(), extension.learning_kl
        )
        np.testing.assert_array_equal(
            learning.axes[2].lines[0].get_ydata(), extension.learning_mean_loss
        )
        np.testing.assert_array_equal(
            learning.axes[2].lines[1].get_ydata(), [np.log(2), np.log(2)]
        )
    finally:
        plt.close(robustness)
        plt.close(learning)


def test_exports_are_readable_and_configuration_drives_labels(
    visual_study: tuple[Experiment, ExtensionStudy, StudyStatistics], tmp_path: Path
) -> None:
    result, extension, stats = visual_study
    initial_figures = plt.get_fignums()
    paths = write_figures(result, extension, stats, tmp_path)
    assert len(paths) == 12
    assert plt.get_fignums() == initial_figures
    for path in paths:
        assert path.stat().st_size > 1000
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.load()
                assert image.width == 2100
                assert image.height >= 1300
                assert image.format == "PNG"
        elif path.suffix == ".svg":
            root = ElementTree.parse(path).getroot()
            labels = [
                text.text for text in root.iter("{http://www.w3.org/2000/svg}text")
            ]
            assert len(labels) > 10
        else:
            assert path.suffix == ".pdf"
            payload = path.read_bytes()
            assert payload.startswith(b"%PDF-") and payload.rstrip().endswith(b"%%EOF")
            assert b"/Type /Page" in payload
    evolution = ElementTree.parse(tmp_path / "synthesis.svg").getroot()
    labels = [text.text for text in evolution.iter("{http://www.w3.org/2000/svg}text")]
    assert f"C  Finite census (N = {result.config.population_size})" in labels
    assert f"Median and {result.config.confidence:.0%} outcome band" in labels
    assert (
        f"Panel C summarizes {result.config.replicates} independent simulated populations."
        in labels
    )
