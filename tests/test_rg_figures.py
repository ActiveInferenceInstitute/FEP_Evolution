from pathlib import Path
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from synthesis.rg_figures import build_rg_flow, build_rg_validation, plot_rg_study
from synthesis.rg_study import RGConfig, RGStudyResult, run_rg_study


@pytest.fixture(scope="module")
def result():
    return run_rg_study(RGConfig())


def test_generator_and_retained_spectrum_bind_to_actual_arrays(result):
    fig = build_rg_flow(result)
    try:
        for i, level in enumerate(("fine", "level1", "level2")):
            np.testing.assert_array_equal(
                fig.axes[i].images[0].get_array(), result.arrays[f"{level}_generator"]
            )
            offsets = fig.axes[4].collections[i].get_offsets()
            np.testing.assert_allclose(
                offsets[:, 0],
                -result.arrays[f"{level}_eigenvalues"]
                / result.summary["time_scales"][i],
            )
    finally:
        plt.close(fig)


def test_validation_preserves_moran_failure_and_roundoff(result):
    fig = build_rg_validation(result)
    try:
        for i, key in enumerate(("exact_error", "nonlumpable_error", "moran_error")):
            np.testing.assert_array_equal(
                fig.axes[0].lines[i].get_ydata(), result.arrays[key]
            )
        assert result.arrays["moran_error"].max() > 0.1
        assert result.arrays["exact_error"].max() < 1e-12
        np.testing.assert_array_equal(
            fig.axes[1].lines[1].get_ydata(), result.arrays["moran_semigroup_defect"]
        )
        np.testing.assert_array_equal(
            fig.axes[2].lines[0].get_ydata(), result.arrays["memory_norm"]
        )
        np.testing.assert_array_equal(
            [p.get_height() for p in fig.axes[3].patches],
            result.arrays["moran_stationary"],
        )
    finally:
        plt.close(fig)


@pytest.mark.parametrize("scales", [None, [1, 2], [1, -1, 4], [1, "bad", 4]])
def test_invalid_rescaling_is_not_silently_plotted(result, scales):
    altered = RGStudyResult(result.arrays, {**result.summary, "time_scales": scales})
    try:
        with pytest.raises(ValueError, match="time_scales"):
            build_rg_flow(altered)
    finally:
        plt.close("all")


def test_rg_triplets_decode_and_close(result, tmp_path: Path):
    paths = plot_rg_study(result, tmp_path)
    assert len(paths) == 6
    assert not plt.get_fignums()
    for path in paths:
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.load()
                assert image.width == 2100
                assert image.info["dpi"][0] == pytest.approx(300, abs=0.01)
        elif path.suffix == ".svg":
            tree = ElementTree.parse(path)
            assert tree.findall(".//{http://www.w3.org/2000/svg}text")
        else:
            assert path.read_bytes().startswith(b"%PDF-")
            assert path.read_bytes().rstrip().endswith(b"%%EOF")
