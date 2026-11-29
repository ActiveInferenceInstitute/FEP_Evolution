from pathlib import Path
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from synthesis.paper_figures import (
    _contacts,
    build_spm_reference,
    build_synaptic_selection,
    build_synaptic_sequence,
    plot_multiscale_structure,
    plot_spm_reference,
    plot_synaptic_study,
)
from synthesis.synaptic_config import SynapticConfig
from synthesis.synaptic_study import run_synaptic_study


@pytest.fixture(scope="module")
def result():
    return run_synaptic_study(SynapticConfig(cycles=3, time_samples=15, replicates=2))


@pytest.fixture
def spm_arrays():
    return {
        "G": np.tile(np.repeat(np.arange(1, 6), 4)[:, None], (1, 3)).astype(float),
        "H": np.arange(60, dtype=float).reshape(20, 3) / 100,
        "F": np.array([-100.0, -105.0, -80.0]),
        "N": np.array(128.0),
    }


def test_selection_uses_real_data_and_clamps_snapshot_cycles(result):
    fig = build_synaptic_selection(result)
    try:
        np.testing.assert_array_equal(
            fig.axes[0].images[0].get_array(), result.arrays["log_precision"][0, 0].T
        )
        np.testing.assert_array_equal(
            fig.axes[1].lines[0].get_ydata(),
            result.arrays["training_logscore"][0].mean(axis=0),
        )
        np.testing.assert_array_equal(
            fig.axes[2].lines[1].get_ydata(),
            result.arrays["heldout_logscore"][1].mean(axis=0),
        )
        np.testing.assert_array_equal(
            fig.axes[3].lines[0].get_ydata(),
            result.arrays["cyclic_alignment"][0].mean(axis=0),
        )
        for ax, cycle in zip(fig.axes[5:], (1, 2, 3, 3), strict=True):
            matrix = ax.images[0].get_array()
            np.testing.assert_array_equal(
                matrix.argmax(axis=1), result.arrays["assignments"][0, 0, cycle - 1]
            )
            assert f"Cycle {cycle}" in ax.get_title(loc="left")
    finally:
        plt.close(fig)


def test_sequence_images_are_unmodified_arrays(result):
    fig = build_synaptic_sequence(result)
    try:
        for i, key in enumerate(
            (
                "phase_activity",
                "phase_activity",
                "first_observations",
                "final_observations",
                "first_beliefs",
                "final_beliefs",
            )
        ):
            np.testing.assert_array_equal(
                fig.axes[i].images[0].get_array(), result.arrays[key].T
            )
        assert fig.axes[2].images[0].get_clim() == fig.axes[3].images[0].get_clim()
    finally:
        plt.close(fig)


def test_spm_negative_iteration_is_preserved(spm_arrays):
    fig = build_spm_reference(spm_arrays)
    try:
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(), [0, -5, 20])
        np.testing.assert_array_equal(
            fig.axes[0].images[0].get_array(), spm_arrays["H"]
        )
        assert "not exact published trace" in fig._suptitle.get_text()
        matrix = fig.axes[3].images[0].get_array()
        np.testing.assert_array_equal(matrix.max(axis=1), np.exp(spm_arrays["H"][:, 0]))
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "key,value",
    [("G", np.zeros((19, 3))), ("F", np.zeros(2)), ("H", np.full((20, 3), np.nan))],
)
def test_invalid_spm_arrays_fail(spm_arrays, key, value):
    with pytest.raises(ValueError, match="SPM"):
        build_spm_reference({**spm_arrays, key: value})


@pytest.mark.parametrize(
    "contacts,weights",
    [
        (np.zeros(19), np.ones(20)),
        (np.full(20, 5.0), np.ones(20)),
        (np.full(20, 0.5), np.ones(20)),
        (np.zeros(20), np.full(20, np.nan)),
    ],
)
def test_invalid_contacts_fail(contacts, weights):
    fig, ax = plt.subplots()
    try:
        with pytest.raises(ValueError, match="contact"):
            _contacts(ax, contacts, weights, "invalid", 1)
    finally:
        plt.close(fig)


def test_all_paper_triplets_decode_with_explicit_caveats(
    result, spm_arrays, tmp_path: Path
):
    paths = plot_synaptic_study(result, tmp_path)
    paths += plot_spm_reference(spm_arrays, tmp_path)
    paths += plot_multiscale_structure(tmp_path)
    assert len(paths) == 12
    assert not plt.get_fignums()
    for path in paths:
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.load()
                assert image.width == 2100
                assert image.info["dpi"][0] == pytest.approx(300, abs=0.01)
        elif path.suffix == ".svg":
            tree = ElementTree.parse(path)
            text = " ".join(
                n.text or ""
                for n in tree.findall(".//{http://www.w3.org/2000/svg}text")
            )
            assert len(text) > 100
            if path.stem == "spm_distributed_reference":
                assert "not exact published trace" in text
            if path.stem == "multiscale_structure":
                assert "Blanket identification needs separate evidence." in text
        else:
            assert path.read_bytes().startswith(b"%PDF-")
            assert path.read_bytes().rstrip().endswith(b"%%EOF")
