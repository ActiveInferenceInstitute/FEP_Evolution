"""Tests for visualizations module (focused FEP visuals)."""

import os

from visualizations import (
    create_graphical_abstract_kin_selection,
    demonstrate_all_visualizations,
    save_visualization,
)


def test_graphical_abstracts_and_save(tmp_path):
    outdir = str(tmp_path / "figures")
    fig = create_graphical_abstract_kin_selection()
    path = save_visualization(fig, "kin.png", outdir)
    assert os.path.exists(path)


def test_demonstrate_all_visualizations_returns_files(tmp_path):
    outdir = str(tmp_path / "figs")
    files = demonstrate_all_visualizations(outdir)
    assert isinstance(files, list)
    assert len(files) >= 1
