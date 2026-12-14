from pathlib import Path
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from PIL import Image

from synthesis.biological_figures import (
    build_biological_settings_figure,
    build_graphical_abstract,
    write_biological_figures,
)
from synthesis.biological_settings import (
    BiologicalSettingsResult,
    load_biological_settings,
    run_biological_settings,
)
from synthesis.notation import symbols


@pytest.fixture
def result() -> BiologicalSettingsResult:
    return run_biological_settings(load_biological_settings())


def assert_panels_bound(
    fig: Figure, result: BiologicalSettingsResult, cover: bool
) -> None:
    axes = fig.axes[1:] if cover else fig.axes
    for line, key in zip(
        axes[0].lines,
        (
            "microbial_trajectory",
            "microbial_selection_only_trajectory",
            "microbial_neutral_trajectory",
        ),
        strict=True,
    ):
        np.testing.assert_array_equal(
            line.get_xdata(), result.arrays["microbial_generation"]
        )
        np.testing.assert_array_equal(line.get_ydata(), result.arrays[key])
    np.testing.assert_array_equal(
        axes[1].lines[0].get_ydata(), result.arrays["phenology_means"]
    )
    for artist, key in zip(
        axes[2].collections, ("lande_response", "diagonal_G_response"), strict=True
    ):
        np.testing.assert_array_equal(artist.V, result.arrays[key])
        np.testing.assert_array_equal(artist.U, np.zeros_like(result.arrays[key]))
    if not cover:
        np.testing.assert_array_equal(
            [bar.get_height() for bar in axes[3].patches],
            result.arrays["arithmetic_fitness"],
        )
        np.testing.assert_array_equal(
            axes[-1].lines[0].get_ydata(),
            result.arrays["counterfactual_offspring_frequencies"],
        )
    np.testing.assert_array_equal(
        [bar.get_height() for bar in axes[-1].patches],
        np.concatenate(
            (
                result.arrays["initial_frequencies"],
                result.arrays["offspring_frequencies"],
            )
        ),
    )


@pytest.mark.parametrize("cover", [True, False])
def test_all_panels_bind_retained_arrays(
    result: BiologicalSettingsResult, cover: bool
) -> None:
    fig = (build_graphical_abstract if cover else build_biological_settings_figure)(
        result
    )
    try:
        assert_panels_bound(fig, result, cover)
        assert len(fig.axes) == 5
        if cover:
            assert len(fig.axes[0].patches) == 9
            assert len(fig.axes[0].texts) == 10
    finally:
        plt.close(fig)


@pytest.mark.parametrize("cover", [True, False])
def test_panel_check_rejects_placebo_trajectory(
    result: BiologicalSettingsResult, cover: bool
) -> None:
    fig = (build_graphical_abstract if cover else build_biological_settings_figure)(
        result
    )
    try:
        microbe = fig.axes[1] if cover else fig.axes[0]
        microbe.lines[0].set_ydata(np.zeros_like(result.arrays["microbial_trajectory"]))
        with pytest.raises(AssertionError):
            assert_panels_bound(fig, result, cover)
    finally:
        plt.close(fig)


def test_nondefault_values_reach_every_panel() -> None:
    config = load_biological_settings()
    changed = config.model_copy(
        update={
            "microbial": config.microbial.model_copy(
                update={"frequency": 0.7, "generations": 5}
            ),
            "phenology": config.phenology.model_copy(
                update={"mean": 13.0, "optimum": 18.0}
            ),
            "life_history": config.life_history.model_copy(
                update={"beta": (-0.2, 0.4)}
            ),
            "active_inference": config.active_inference.model_copy(
                update={"precisions": (1.0, 3.0, 6.0)}
            ),
        }
    )
    result = run_biological_settings(changed)
    fig = build_biological_settings_figure(result)
    try:
        assert_panels_bound(fig, result, False)
        np.testing.assert_array_equal(fig.axes[1].lines[1].get_ydata(), [18.0, 18.0])
        assert [tick.get_text() for tick in fig.axes[-1].get_xticklabels()] == [
            "1",
            "3",
            "6",
        ]
    finally:
        plt.close(fig)


def test_exports_real_raster_and_vectors(
    result: BiologicalSettingsResult, tmp_path: Path
) -> None:
    paths = write_biological_figures(result, tmp_path)
    assert {path.name for path in paths} == {
        f"{stem}.{suffix}"
        for stem in ("graphical_abstract", "biological_settings")
        for suffix in ("png", "svg", "pdf")
    }
    for stem, height in (("graphical_abstract", 1095), ("biological_settings", 1920)):
        with Image.open(tmp_path / f"{stem}.png") as image:
            image.load()
            assert image.size == (2130, height)
            assert image.info["dpi"][0] == pytest.approx(300, abs=0.01)
            assert np.asarray(image).std() > 10
        root = ElementTree.parse(tmp_path / f"{stem}.svg").getroot()
        assert len(root.findall(".//{http://www.w3.org/2000/svg}text")) > 20
        assert root.find(".//{http://purl.org/dc/elements/1.1/}date") is None
        pdf = (tmp_path / f"{stem}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
        assert len(pdf) > 10000


def test_export_failure_closes_owned_figure(
    result: BiologicalSettingsResult, tmp_path: Path
) -> None:
    (tmp_path / "graphical_abstract.png").mkdir()
    before = plt.get_fignums()
    with pytest.raises(IsADirectoryError):
        write_biological_figures(result, tmp_path)
    assert plt.get_fignums() == before


def test_mathematical_labels_match_registered_symbols(
    result: BiologicalSettingsResult,
) -> None:
    registered = {symbol.key: symbol.tex for symbol in symbols()}
    fig = build_biological_settings_figure(result)
    try:
        # The legend entries belong to the marker lines, whose shapes distinguish
        # the two responses without relying on color.
        labels = [
            str(line.get_label())
            for line in fig.axes[2].lines
            if not str(line.get_label()).startswith("_")
        ]
        markers = [
            line.get_marker()
            for line in fig.axes[2].lines
            if not str(line.get_label()).startswith("_")
        ]
        assert len(set(markers)) == len(markers) == 2
        expected = [
            "$" + registered["genetic_covariance"] + registered["gradient"] + "$",
            "$\\operatorname{diag}("
            + registered["genetic_covariance"]
            + ")"
            + registered["gradient"]
            + "$",
        ]
        for actual, required in zip(labels, expected, strict=True):
            assert actual.translate(str.maketrans("", "", "{} ")) == required.translate(
                str.maketrans("", "", "{} ")
            )
        phenotype_label = (
            fig.axes[1].get_xlabel().translate(str.maketrans("", "", "{} "))
        )
        for key in ("breeder_response", "heritability", "selection_differential"):
            assert (
                registered[key].translate(str.maketrans("", "", "{} "))
                in phenotype_label
            )
        fig.canvas.draw()
    finally:
        plt.close(fig)
