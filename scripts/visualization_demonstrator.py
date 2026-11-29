#!/usr/bin/env python3
"""Comprehensive visualization demonstrator for classical evolutionary methods.

This script demonstrates all classical evolutionary and quantitative genetics methods
with comprehensive visualizations, including:
- Kin selection and Hamilton's rule
- Group/multilevel selection
- Price equation decomposition
- Lande and Arnold quantitative genetics
- Nucleotide substitution models
- Advanced evolutionary computation methods

Each domain includes detailed visualizations and graphical abstracts.
"""

from __future__ import annotations

import json
import os
import sys


def _ensure_src_on_path() -> None:
    """Ensure src/ is on Python path for imports."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    src_path = os.path.join(repo_root, "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def main() -> None:
    """Generate comprehensive visualizations for all classical evolutionary domains."""
    # Set matplotlib backend for headless operation
    import matplotlib

    matplotlib.use("Agg")

    # Ensure src/ is on path
    _ensure_src_on_path()

    # Get output directories (centralized)
    try:
        from paths import get_figure_dir, get_output_dir

        output_dir = get_output_dir()
        figure_dir = get_figure_dir()
    except ImportError:
        try:
            from scripts.paths import get_figure_dir, get_output_dir

            output_dir = get_output_dir()
            figure_dir = get_figure_dir()
        except Exception:  # noqa: BLE001 - path fallback
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            output_dir = os.path.join(repo_root, "output")
            figure_dir = os.path.join(output_dir, "figures")
            os.makedirs(figure_dir, exist_ok=True)

    print("🎯 Classical Evolutionary Methods Visualization Demonstrator")
    print("=" * 70)

    # Import visualization module
    from visualizations import (
        create_advanced_algorithms_visualization,
        create_domain_overview_visualization,
        create_graphical_abstract_kin_selection,
        create_graphical_abstract_lande_arnold,
        create_graphical_abstract_price_equation,
        create_kin_selection_visualization,
        create_lande_arnold_visualization,
        create_nucleotide_models_visualization,
        create_price_equation_visualization,
        save_visualization,
    )

    print("📊 Generating comprehensive visualizations...")

    # Generate detailed analysis visualizations
    visualizations = []

    # 1. Kin Selection Analysis
    print("Creating Kin Selection analysis...")
    fig1 = create_kin_selection_visualization()
    path1 = save_visualization(fig1, "classical_kin_selection_analysis.png", figure_dir)
    visualizations.append(("Kin Selection Analysis", path1))

    # 2. Price Equation Analysis
    print("Creating Price Equation analysis...")
    fig2 = create_price_equation_visualization()
    path2 = save_visualization(
        fig2, "classical_price_equation_analysis.png", figure_dir
    )
    visualizations.append(("Price Equation Analysis", path2))

    # 3. Lande-Arnold Analysis
    print("Creating Lande-Arnold analysis...")
    fig3 = create_lande_arnold_visualization()
    path3 = save_visualization(fig3, "classical_lande_arnold_analysis.png", figure_dir)
    visualizations.append(("Lande-Arnold Analysis", path3))

    # 4. Nucleotide Models Analysis
    print("Creating Nucleotide Models analysis...")
    fig4 = create_nucleotide_models_visualization()
    path4 = save_visualization(
        fig4, "classical_nucleotide_models_analysis.png", figure_dir
    )
    visualizations.append(("Nucleotide Models Analysis", path4))

    # 5. Advanced Algorithms Analysis
    print("Creating Advanced Algorithms analysis...")
    fig5 = create_advanced_algorithms_visualization()
    path5 = save_visualization(
        fig5, "classical_advanced_algorithms_analysis.png", figure_dir
    )
    visualizations.append(("Advanced Algorithms Analysis", path5))

    # Generate graphical abstracts
    abstracts = []

    # 6. Kin Selection Abstract
    print("Creating Kin Selection graphical abstract...")
    fig6 = create_graphical_abstract_kin_selection()
    path6 = save_visualization(fig6, "classical_kin_selection_abstract.png", figure_dir)
    abstracts.append(("Kin Selection Abstract", path6))

    # 7. Price Equation Abstract
    print("Creating Price Equation graphical abstract...")
    fig7 = create_graphical_abstract_price_equation()
    path7 = save_visualization(
        fig7, "classical_price_equation_abstract.png", figure_dir
    )
    abstracts.append(("Price Equation Abstract", path7))

    # 8. Lande-Arnold Abstract
    print("Creating Lande-Arnold graphical abstract...")
    fig8 = create_graphical_abstract_lande_arnold()
    path8 = save_visualization(fig8, "classical_lande_arnold_abstract.png", figure_dir)
    abstracts.append(("Lande-Arnold Abstract", path8))

    # 9. Domain Overview
    print("Creating Domain Overview...")
    fig9 = create_domain_overview_visualization()
    path9 = save_visualization(fig9, "classical_domain_overview.png", figure_dir)
    abstracts.append(("Domain Overview", path9))

    # Save summary information
    summary_path = os.path.join(output_dir, "visualization_summary.json")

    summary = {
        "generated_visualizations": len(visualizations) + len(abstracts),
        "detailed_analyses": [
            {"name": name, "path": path} for name, path in visualizations
        ],
        "graphical_abstracts": [
            {"name": name, "path": path} for name, path in abstracts
        ],
        "domains_covered": [
            "Kin Selection & Hamilton's Rule",
            "Group/Multilevel Selection",
            "Price Equation Decomposition",
            "Lande-Arnold Quantitative Genetics",
            "Nucleotide Substitution Models",
            "Advanced Evolutionary Computation",
        ],
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n🎨 Generated {len(visualizations)} detailed analysis visualizations:")
    for name, path in visualizations:
        print(f"   ✅ {name}: {os.path.basename(path)}")

    print(f"\n🖼️  Generated {len(abstracts)} graphical abstracts:")
    for name, path in abstracts:
        print(f"   ✅ {name}: {os.path.basename(path)}")

    print(f"\n📁 All visualizations saved to: {figure_dir}")
    print(f"📋 Summary saved to: {summary_path}")

    # Print paths for render system
    all_paths = [path for _, path in visualizations + abstracts] + [summary_path]
    for path in all_paths:
        print(path)

    print("\n🎯 Classical Evolutionary Methods Visualization Complete!")
    print(f"   Total files generated: {len(all_paths)}")


if __name__ == "__main__":
    main()
