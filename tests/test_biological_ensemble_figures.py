from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from synthesis.biological_ensemble_figures import (
    build_mechanism_figure,
    build_population_figure,
    write_ensemble_figures,
)
from synthesis.biological_ensembles import EnsembleConfig, run_biological_ensembles
from synthesis.biological_settings import load_biological_settings


@pytest.fixture
def result():
    return run_biological_ensembles(
        load_biological_settings(),
        EnsembleConfig(
            replicates=16,
            trait_population=128,
            generations=4,
            cue_strengths=(0.0, 0.5, 1.0),
            additional_costs=(0.0, 0.1, 0.2),
        ),
    )


def assert_population_binding(fig, result):
    for arm in range(3):
        np.testing.assert_allclose(
            fig.axes[0].lines[2 * arm].get_ydata(),
            result.arrays["microbial_samples"][arm].mean(axis=0),
        )
        np.testing.assert_array_equal(
            fig.axes[0].lines[2 * arm + 1].get_ydata(),
            result.arrays["microbial_reference"][arm],
        )
        np.testing.assert_allclose(
            fig.axes[1].lines[2 * arm].get_ydata(),
            result.arrays["forager_samples"][:, :, arm].mean(axis=0),
        )
    np.testing.assert_allclose(
        fig.axes[2].lines[1].get_xdata(), result.arrays["phenology_responses"].mean()
    )
    assert sum(patch.get_height() for patch in fig.axes[2].patches) == len(
        result.arrays["phenology_responses"]
    )
    for arm in range(2):
        np.testing.assert_allclose(
            fig.axes[3].containers[arm].lines[0].get_xdata(),
            result.arrays["life_history_responses"][arm].mean(axis=0),
        )


def test_population_panels_bind_all_retained_responses(result):
    fig = build_population_figure(result)
    try:
        assert_population_binding(fig, result)
        fig.axes[0].lines[0].set_ydata(np.zeros(5))
        with pytest.raises(AssertionError):
            assert_population_binding(fig, result)
    finally:
        plt.close(fig)


def test_mechanisms_bind_actual_individuals_and_ecological_surface(result):
    fig = build_mechanism_figure(result)
    try:
        np.testing.assert_array_equal(
            fig.axes[1].collections[0].get_offsets(),
            result.arrays["life_history_breeding_values"][0],
        )
        np.testing.assert_allclose(
            fig.axes[2].collections[0].get_array(),
            result.arrays["forager_fitness_surface"][:, :, -1]
            - result.arrays["forager_fitness_surface"][:, :, 0],
        )
        for carrier, line in enumerate(fig.axes[3].lines):
            np.testing.assert_array_equal(
                line.get_ydata(),
                result.arrays["forager_fitness_surface"][:, -1, carrier],
            )
        assert "first predeclared replicate" in fig.texts[-1].get_text()
    finally:
        plt.close(fig)


def test_ensemble_exports_are_real_and_figures_close_on_export_error(
    result, tmp_path: Path
):
    paths = write_ensemble_figures(result, tmp_path / "figures")
    assert len(paths) == 6
    for path in paths:
        assert path.stat().st_size > 1000
        if path.suffix == ".png":
            with Image.open(path) as image:
                assert image.width >= 2100 and image.height >= 2100
        elif path.suffix == ".pdf":
            assert path.read_bytes().startswith(b"%PDF-")
        else:
            assert "<svg" in path.read_text()
            assert "<text" in path.read_text()
    blocked = tmp_path / "blocked"
    blocked.write_text("real file blocks directory creation")
    before = plt.get_fignums()
    with pytest.raises(FileExistsError):
        write_ensemble_figures(result, blocked)
    assert plt.get_fignums() == before
    failed = tmp_path / "failed-export"
    (failed / "biological_populations.png").mkdir(parents=True)
    with pytest.raises(IsADirectoryError):
        write_ensemble_figures(result, failed)
    assert plt.get_fignums() == before
