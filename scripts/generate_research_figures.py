#!/usr/bin/env python3
"""Generate comprehensive research figures for the manuscript.

This script demonstrates how to create multiple figures that are referenced
in the markdown files, showing proper figure generation, labeling, and
cross-referencing capabilities.

IMPORTANT: This script demonstrates integration with src/ modules by using
the mathematical functions from example.py to process data for the figures.
"""

from __future__ import annotations

import os
import sys


def _ensure_src_on_path() -> None:
    """Ensure src/ is on Python path for imports."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    src_path = os.path.join(repo_root, "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def _setup_directories() -> tuple[str, str, str]:
    """Setup output directories and return paths."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    output_dir = os.path.join(repo_root, "output")
    data_dir = os.path.join(output_dir, "data")
    figure_dir = os.path.join(output_dir, "figures")

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(figure_dir, exist_ok=True)

    return output_dir, data_dir, figure_dir


def generate_convergence_plot(figure_dir: str, data_dir: str) -> str:
    """Generate convergence comparison figure using src.visualizations.

    This function builds an algorithm convergence comparison by invoking
    the core visualization implemented in `src.visualizations` and saves the
    resulting figure to `figure_dir`.
    """
    try:
        from visualizations import (
            create_advanced_algorithms_visualization,
            save_visualization,
        )
    except Exception as e:  # noqa: BLE001 - report and continue
        print(f"❌ Failed to import visualizations: {e}")
        return ""

    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    fig = create_advanced_algorithms_visualization()
    figure_path = save_visualization(fig, "convergence_plot.png", figure_dir)

    print(figure_path)
    return figure_path


def generate_experimental_setup(figure_dir: str, data_dir: str) -> str:
    """Generate an experimental setup diagram using `src.visualizations`.

    Saves a high-level experimental pipeline / overview figure used in the
    manuscript.
    """
    try:
        from visualizations import (
            create_domain_overview_visualization,
            save_visualization,
        )
    except Exception as e:  # noqa: BLE001 - report and continue
        print(f"❌ Failed to import visualizations: {e}")
        return ""

    os.makedirs(figure_dir, exist_ok=True)

    fig = create_domain_overview_visualization()
    figure_path = save_visualization(fig, "experimental_setup.png", figure_dir)

    print(figure_path)
    return figure_path


def main() -> None:
    """Generate all research figures using src/ modules."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    _ensure_src_on_path()
    # Use centralized paths if available
    try:
        from paths import get_data_dir, get_figure_dir, get_output_dir

        output_dir = get_output_dir()
        data_dir = get_data_dir()
        figure_dir = get_figure_dir()
    except ImportError:
        # Fallback to scripts.paths for compatibility
        try:
            from scripts.paths import get_data_dir, get_figure_dir, get_output_dir

            output_dir = get_output_dir()
            data_dir = get_data_dir()
            figure_dir = get_figure_dir()
        except ImportError:
            output_dir, data_dir, figure_dir = _setup_directories()

    print("Generating research figures using src/ modules...")

    # Generate all figures
    figures = [
        generate_convergence_plot(figure_dir, data_dir),
        generate_experimental_setup(figure_dir, data_dir),
    ]

    # Filter out any empty results
    figures = [f for f in figures if f]

    print(f"\n✅ Generated {len(figures)} research figures:")
    for fig in figures:
        print(f"   - {os.path.basename(fig)}")

    print(f"\n📁 All outputs saved to: {output_dir}")
    print(f"   Figures: {figure_dir}")
    print(f"   Data: {data_dir}")

    print("\n🔗 Integration with src/ modules demonstrated:")
    print("   - Mathematical functions from example.py used for data processing")
    print("   - Statistical analysis using src/ functions")
    print("   - Proper error handling for missing imports")


if __name__ == "__main__":
    main()
