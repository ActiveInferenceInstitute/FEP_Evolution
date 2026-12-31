#!/usr/bin/env python3
"""Lande-Arnold Quantitative Genetics Demonstrator.

This script demonstrates Lande-Arnold quantitative genetics methods with comprehensive
visualizations and analysis. It serves as a thin orchestrator for the quantitative
genetics methods implemented in src/population/natural_kinds.py.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np


def _ensure_src_on_path() -> None:
    """Ensure src/ is on Python path for imports."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    src_path = os.path.join(repo_root, "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def demonstrate_selection_gradients() -> dict[str, np.ndarray]:
    """Demonstrate Lande-Arnold selection gradient estimation."""
    print("📊 Demonstrating Lande-Arnold Selection Gradients")

    from population.natural_kinds import lande_arnold_selection_gradient

    np.random.seed(42)
    n_individuals = 80
    n_traits = 3

    # Coefficients of the synthetic absolute response.
    slopes = np.array([0.4, -0.2, 0.6])

    # Generate phenotype data
    base_phenotypes = np.random.normal(0.5, 0.15, (n_individuals, n_traits))

    # Compare the fitted coefficients on the same relative scale.
    fitness_values = (
        1.0
        + np.sum(slopes * base_phenotypes, axis=1)
        + np.random.normal(0, 0.1, n_individuals)
    )

    true_gradients = slopes / fitness_values.mean()
    linear_gradients = lande_arnold_selection_gradient(
        base_phenotypes, fitness_values, "linear"
    )
    quadratic_beta, gamma = lande_arnold_selection_gradient(
        base_phenotypes - base_phenotypes.mean(axis=0),
        fitness_values,
        "quadratic",
        return_gamma=True,
    )

    results = {
        "true_gradients": true_gradients,
        "linear_gradients": linear_gradients,
        "quadratic_beta": quadratic_beta,
        "quadratic_gradients": gamma,
        "linear_accuracy": np.mean(np.abs(linear_gradients - true_gradients)),
        "quadratic_accuracy": np.mean(np.abs(quadratic_beta - true_gradients)),
    }

    print(f"  True selection gradients: {true_gradients}")
    print(f"  Estimated linear gradients: {linear_gradients}")
    print(f"  Linear estimation error: {results['linear_accuracy']:.4f}")
    print(
        f"  Quadratic fit slope error at the mean: {results['quadratic_accuracy']:.4f}"
    )
    print(f"  Quadratic selection matrix: {gamma}")

    return results


def demonstrate_trait_covariance() -> dict[str, dict[str, np.ndarray | float]]:
    """Compare sample covariances of standardized synthetic traits."""
    print("Standardized sample trait covariance")

    from population.natural_kinds import compute_g_matrix

    np.random.seed(42)

    # Generate phenotype data for different scenarios
    scenarios = [
        {
            "name": "Independent Traits",
            "phenotypes": np.random.normal(0.5, 0.1, (100, 3)),
        },
        {
            "name": "Correlated Traits",
            "phenotypes": np.random.multivariate_normal(
                [0.5, 0.5, 0.5],
                [[0.1, 0.05, 0.02], [0.05, 0.1, 0.03], [0.02, 0.03, 0.1]],
                100,
            ),
        },
    ]

    results = {}

    for scenario in scenarios:
        covariance = compute_g_matrix(scenario["phenotypes"])
        eigenvalues = np.linalg.eigvalsh(covariance)
        condition_number = np.max(eigenvalues) / np.min(eigenvalues)

        results[scenario["name"]] = {
            "sample_trait_covariance": covariance,
            "eigenvalues": eigenvalues,
            "condition_number": condition_number,
            "determinant": np.linalg.det(covariance),
            "trace": np.trace(covariance),
        }

        print(f"  {scenario['name']}:")
        print(f"    Covariance trace: {np.trace(covariance):.4f}")
        print(f"    Covariance determinant: {np.linalg.det(covariance):.6f}")
        print(f"    Condition number: {condition_number:.2f}")
        print(f"    Eigenvalues: {eigenvalues}")

    return results


def demonstrate_covariance_projection() -> dict[str, np.ndarray]:
    """Repeat a fixed projection in trait units without assuming inheritance."""
    print("Illustrative covariance projection")

    from population.natural_kinds import (
        compute_g_matrix,
        lande_arnold_selection_gradient,
    )

    np.random.seed(42)
    n_individuals = 100
    n_traits = 3
    steps = 8

    # Generate initial phenotype data
    phenotypes = np.random.normal(0.5, 0.1, (n_individuals, n_traits))

    # Create fitness landscape favoring certain trait combinations
    selection_gradients = np.array([0.3, -0.1, 0.4])
    fitness_values = (
        1.0
        + np.sum(selection_gradients * phenotypes, axis=1)
        + np.random.normal(0, 0.05, n_individuals)
    )

    # The sample supplies phenotypes only. Additive covariance is unidentified.
    beta = lande_arnold_selection_gradient(phenotypes, fitness_values, "linear")
    covariance = compute_g_matrix(phenotypes, standardize=False)
    projection = covariance @ beta
    trajectory = phenotypes.mean(axis=0) + np.arange(steps + 1)[:, None] * projection

    results = {
        "selection_gradients": beta,
        "sample_trait_covariance": covariance,
        "covariance_projection": projection,
        "projected_means": trajectory,
        "final_projected_mean": trajectory[-1],
        "total_projected_change": trajectory[-1] - trajectory[0],
    }

    print(f"  Selection gradients (β): {beta}")
    print(f"  Sample trait covariance × β: {projection}")
    print(f"  Total projected change: {results['total_projected_change']}")
    print(f"  Final projected mean: {trajectory[-1]}")

    return results


# Keep the original script entry points importable.
demonstrate_genetic_variance_covariance = demonstrate_trait_covariance
demonstrate_response_prediction = demonstrate_covariance_projection


def _save_demonstration(summary_path: str | os.PathLike[str]) -> None:
    """Save numeric arrays and distinguish standardized from raw trait covariance."""
    summary = {
        "selection_gradients": demonstrate_selection_gradients(),
        "standardized_trait_covariance": demonstrate_trait_covariance(),
        "illustrative_covariance_projection": demonstrate_covariance_projection(),
    }
    with open(summary_path, "w", encoding="utf-8") as stream:
        json.dump(
            summary, stream, indent=2, allow_nan=False, default=lambda x: x.tolist()
        )


def create_comprehensive_lande_arnold_figure() -> None:
    """Create comprehensive multi-panel visualization for Lande-Arnold methods."""
    try:
        import matplotlib.pyplot as plt

        from visualizations import create_lande_arnold_visualization

        print("🎨 Creating comprehensive Lande-Arnold visualization...")

        fig = create_lande_arnold_visualization(
            n_individuals=60, n_traits=3, selection_strength=0.35
        )

        # Save the figure (use centralized figure dir if available)
        try:
            from paths import get_figure_dir

            output_dir = get_figure_dir()
        except ImportError:
            try:
                from scripts.paths import get_figure_dir

                output_dir = get_figure_dir()
            except ImportError:
                output_dir = os.path.join(
                    os.path.dirname(__file__), "..", "output", "figures"
                )
                os.makedirs(output_dir, exist_ok=True)

        fig_path = os.path.join(output_dir, "comprehensive_lande_arnold_analysis.png")
        fig.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"✅ Saved comprehensive Lande-Arnold figure: {fig_path}")
        print(fig_path)

    except ImportError as e:
        print(f"⚠️  Visualization failed: {e}")


def main() -> None:
    """Run comprehensive Lande-Arnold quantitative genetics demonstration."""
    # Set matplotlib backend for headless operation
    import matplotlib

    matplotlib.use("Agg")

    # Ensure src/ is on Python path
    _ensure_src_on_path()

    print("🎯 Lande-Arnold Quantitative Genetics Comprehensive Demonstration")
    print("=" * 70)

    # Run demonstrations
    try:
        # Save results summary (use centralized data path if available)
        try:
            from paths import get_data_dir

            data_dir = get_data_dir()
        except ImportError:
            try:
                from scripts.paths import get_data_dir

                data_dir = get_data_dir()
            except ImportError:
                data_dir = os.path.join(
                    os.path.dirname(__file__), "..", "output", "data"
                )
                os.makedirs(data_dir, exist_ok=True)

        summary_path = os.path.join(data_dir, "lande_arnold_demonstration.json")
        _save_demonstration(summary_path)
        create_comprehensive_lande_arnold_figure()

        print("\n✅ Lande-Arnold demonstration completed successfully!")
        print(f"✅ Results saved to: {summary_path}")

        # Print paths for render system
        print(summary_path)

    except ImportError as e:
        print(f"❌ Failed to import required modules: {e}")
        return
    except Exception as e:  # noqa: BLE001 - report and continue
        print(f"❌ Error during demonstration: {e}")
        return


if __name__ == "__main__":
    main()
