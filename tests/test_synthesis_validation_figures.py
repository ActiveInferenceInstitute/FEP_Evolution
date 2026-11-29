from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from synthesis.active_inference import CategoricalModel
from synthesis.experiment import run_experiment
from synthesis.population_validation import (
    PopulationValidation,
    run_population_validation,
)
from synthesis.reproduction import BridgeStudy, run_bridge_study
from synthesis.study import StudyConfig, load_study
from synthesis.validation_figures import (
    build_bridge_figure,
    build_population_validation_figure,
    write_validation_figures,
)


@pytest.fixture(scope="module")
def validation_study() -> tuple[BridgeStudy, PopulationValidation, StudyConfig]:
    config = load_study().model_copy(
        update={
            "generations": 3,
            "replicates": 64,
            "exact_replicates": 64,
            "exact_generations": 3,
            "exact_population_size": 6,
            "exact_initial_counts": (2, 2, 2),
            "belief_points": 3,
            "bridge_tilt_points": 3,
            "cost_points": 3,
        }
    )
    model = CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.stack([[[0.9, 0.3], [0.1, 0.7]], [[0.2, 0.1], [0.8, 0.9]]], axis=2),
        [1 / (1 + np.e), np.e / (1 + np.e)],
        [0.5, 0.5],
    )
    experiment = run_experiment(model, config=config)
    return (
        run_bridge_study(model, config),
        run_population_validation(
            experiment.growth, experiment.preference_only_growth, config
        ),
        config,
    )


def test_bridge_axes_match_arrays(validation_study):
    bridge, _, config = validation_study
    fig = build_bridge_figure(bridge, config)
    try:
        np.testing.assert_array_equal(
            [bar.get_height() for bar in fig.axes[0].patches],
            np.concatenate((bridge.mean_log, bridge.log_mean)),
        )
        for i in range(3):
            np.testing.assert_array_equal(
                fig.axes[1].lines[i].get_ydata(), bridge.belief_growth[:, i]
            )
            np.testing.assert_array_equal(
                fig.axes[1].lines[i].get_xdata(), bridge.belief_grid
            )
        for ax, values in zip(
            fig.axes[2:4],
            (bridge.geometric_contrast, bridge.arithmetic_contrast),
            strict=True,
        ):
            np.testing.assert_array_equal(ax.collections[0].get_array(), values)
            assert len(ax.collections) == 1 + int(np.min(values) < 0 < np.max(values))
        assert (
            fig.axes[2].collections[0].get_clim()
            == fig.axes[3].collections[0].get_clim()
        )
        low, high = fig.axes[2].collections[0].get_clim()
        assert low == -high
    finally:
        plt.close(fig)


def test_zero_surface_has_no_false_contour(validation_study):
    bridge, _, config = validation_study
    bridge = replace(
        bridge,
        geometric_contrast=np.zeros_like(bridge.geometric_contrast),
        arithmetic_contrast=np.zeros_like(bridge.arithmetic_contrast),
    )
    fig = build_bridge_figure(bridge, config)
    try:
        for ax in fig.axes[2:4]:
            assert len(ax.collections) == 1
            assert ax.collections[0].get_clim()[1] > 0
    finally:
        plt.close(fig)


def test_population_axes_match_arrays(validation_study):
    _, validation, config = validation_study
    fig = build_population_validation_figure(validation, config)
    try:
        np.testing.assert_array_equal(
            fig.axes[0].lines[0].get_ydata(), validation.exact_focal_pmf
        )
        np.testing.assert_array_equal(
            fig.axes[0].lines[0].get_xdata(),
            np.arange(config.exact_population_size + 1),
        )
        np.testing.assert_array_equal(
            [bar.get_height() for bar in fig.axes[0].patches],
            validation.sampled_focal_pmf,
        )
        for i in range(3):
            np.testing.assert_array_equal(
                fig.axes[1].lines[2 * i].get_ydata(),
                validation.exact_mean_history[:, i],
            )
            np.testing.assert_array_equal(
                fig.axes[1].lines[2 * i + 1].get_ydata(),
                validation.sampled_history.mean(axis=0)[:, i],
            )
        np.testing.assert_array_equal(
            [bar.get_height() for bar in fig.axes[2].patches],
            validation.standardized_difference,
        )
        np.testing.assert_array_equal(
            [bar.get_height() for bar in fig.axes[3].patches],
            np.concatenate((validation.exact_absence, validation.sampled_absence)),
        )
        assert f"R={config.exact_replicates}" in fig._suptitle.get_text()
    finally:
        plt.close(fig)


def test_exports_decode_with_editable_text(validation_study, tmp_path: Path):
    bridge, validation, config = validation_study
    paths = write_validation_figures(bridge, validation, config, tmp_path)
    assert len(paths) == 6
    for path in paths:
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.load()
                assert image.width == 2100
                assert image.height == 2550
                assert image.info["dpi"][0] == pytest.approx(300, abs=0.01)
        elif path.suffix == ".svg":
            root = ElementTree.parse(path).getroot()
            assert root.findall(".//{http://www.w3.org/2000/svg}text")
        else:
            assert path.suffix == ".pdf"
            payload = path.read_bytes()
            assert payload.startswith(b"%PDF-") and payload.rstrip().endswith(b"%%EOF")
            assert b"/Type /Page" in payload
