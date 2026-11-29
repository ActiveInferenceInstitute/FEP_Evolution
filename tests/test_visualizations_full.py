"""Full exercise of visualization functions to increase coverage.
These tests save figures to a temporary directory (headless via MPLBACKEND).
"""

import os
import warnings

from visualizations import (
    create_advanced_algorithms_visualization,
    create_kin_selection_visualization,
    create_lande_arnold_visualization,
    create_nucleotide_models_visualization,
    create_price_equation_visualization,
    save_visualization,
)


def test_create_and_save_all_visualizations(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _create_and_save_all_visualizations(tmp_path)
    # Normal figure generation uses canonical kin assortment and explicit layouts.
    assert [str(w.message) for w in caught] == []


def _create_and_save_all_visualizations(tmp_path):
    out = str(tmp_path / "figs")
    os.makedirs(out, exist_ok=True)

    f1 = create_kin_selection_visualization()
    p1 = save_visualization(f1, "kin.png", out)
    assert os.path.exists(p1)

    f2 = create_price_equation_visualization()
    p2 = save_visualization(f2, "price.png", out)
    assert os.path.exists(p2)

    f3 = create_lande_arnold_visualization()
    p3 = save_visualization(f3, "lande.png", out)
    assert os.path.exists(p3)

    f4 = create_nucleotide_models_visualization()
    p4 = save_visualization(f4, "nuc.png", out)
    assert os.path.exists(p4)

    # Advanced algorithms visualization may be heavier but should complete
    f5 = create_advanced_algorithms_visualization()
    p5 = save_visualization(f5, "adv_algo.png", out)
    assert os.path.exists(p5)
