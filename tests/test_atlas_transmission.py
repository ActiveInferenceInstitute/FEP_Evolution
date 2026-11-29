"""Retained Price witness provenance and the figure's data-consumption contract."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest

from synthesis.atlas_figures import transmission_figure
from synthesis.information_atlas import run_information_atlas


@pytest.fixture(scope="module")
def atlas():
    return run_information_atlas(points=5, time_points=41)


def test_transmission_bar_witness_retains_inputs_and_exact_price_contributions(atlas):
    values = dict(atlas.arrays)
    np.testing.assert_array_equal(values["transmission_witness_prior"], [0.5, 0.5])
    np.testing.assert_array_equal(values["transmission_witness_fitness"], [2, 1])
    np.testing.assert_array_equal(values["transmission_witness_trait"], [2, 1])
    np.testing.assert_array_equal(
        values["transmission_witness_kernel"], [[0, 1], [1, 0]]
    )
    np.testing.assert_allclose(
        values["transmission_witness_contributions"],
        [1 / 6, -1 / 3, -1 / 6],
        atol=1e-14,
    )


def test_transmission_plot_uses_retained_bars_and_marks_their_ancestral_law(
    atlas, monkeypatch, tmp_path
):
    # Given an independently calculated p=(2/5,3/5), w=z=(2,1) swap witness.
    arrays = dict(atlas.arrays)
    arrays["transmission_witness_prior"] = np.array([0.4, 0.6])
    arrays["transmission_witness_contributions"] = np.array([6 / 35, -1 / 7, 1 / 35])
    alternate = replace(atlas, arrays=tuple(arrays.items()))
    figures = []

    def capture(figure, _output, _stem):
        figures.append(figure)
        return ()

    monkeypatch.setattr("synthesis.atlas_figures.save_figure", capture)
    try:
        # When the real artist builder consumes this retained witness.
        transmission_figure(alternate, tmp_path)
        # Then the bars and marker refer to it, rather than recomputing the default.
        np.testing.assert_allclose(
            [bar.get_height() for bar in figures[0].axes[1].patches],
            [6 / 35, -1 / 7, 1 / 35],
            atol=1e-14,
        )
        np.testing.assert_allclose(
            figures[0].axes[0].collections[-1].get_offsets(), [[1, 0.4]], atol=1e-14
        )
    finally:
        for figure in figures:
            plt.close(figure)
