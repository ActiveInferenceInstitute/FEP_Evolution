#!/usr/bin/env python3
"""Lande-Arnold Quantitative Genetics Demonstrator.

This script demonstrates Lande-Arnold quantitative genetics methods with comprehensive
visualizations and analysis. It serves as a thin orchestrator for the quantitative
genetics methods implemented in src/population/natural_kinds.py.
"""

from __future__ import annotations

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

    # True selection gradients (what we're trying to estimate)
    true_gradients = np.array([0.4, -0.2, 0.6])

    # Generate phenotype data
    base_phenotypes = np.random.normal(0.5, 0.15, (n_individuals, n_traits))

    # Generate fitness based on true gradients
    fitness_values = (
        1.0
        + np.sum(true_gradients * base_phenotypes, axis=1)
        + np.random.normal(0, 0.1, n_individuals)
    )

    # Estimate selection gradients using different methods
    linear_gradients = lande_arnold_selection_gradient(
        base_phenotypes, fitness_values, "linear"
    )
    quadratic_gradients = lande_arnold_selection_gradient(
        base_phenotypes, fitness_values, "quadratic"
    )

    results = {
        "true_gradients": true_gradients,
        "linear_gradients": linear_gradients,
        "quadratic_gradients": quadratic_gradients[:3],  # First 3 for comparison
        "linear_accuracy": np.mean(np.abs(linear_gradients - true_gradients)),
        "quadratic_accuracy": np.mean(np.abs(quadratic_gradients[:3] - true_gradients)),
    }

    print(f"  True selection gradients: {true_gradients}")
    print(f"  Estimated linear gradients: {linear_gradients}")
    print(f"  Linear estimation error: {results['linear_accuracy']:.4f}")
    print(f"  Quadratic estimation error: {results['quadratic_accuracy']:.4f}")

    return results


def demonstrate_genetic_variance_covariance() -> dict[str, np.ndarray]:
    """Demonstrate G-matrix computation and analysis."""
    print("🧬 Demonstrating Genetic Variance-Covariance Matrix")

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
        # Compute G-matrix
        G_matrix = compute_g_matrix(scenario["phenotypes"])

        # Analyze G-matrix properties
        eigenvalues, _eigenvectors = np.linalg.eigh(G_matrix)
        condition_number = np.max(eigenvalues) / np.min(eigenvalues)

        results[scenario["name"]] = {
            "G_matrix": G_matrix,
            "eigenvalues": eigenvalues,
            "condition_number": condition_number,
            "determinant": np.linalg.det(G_matrix),
            "trace": np.trace(G_matrix),
        }

        print(f"  {scenario['name']}:")
        print(f"    G-matrix trace: {np.trace(G_matrix):.4f}")
        print(f"    G-matrix determinant: {np.linalg.det(G_matrix):.6f}")
        print(f"    Condition number: {condition_number:.2f}")
        print(f"    Eigenvalues: {eigenvalues}")

    return results


def demonstrate_response_prediction() -> dict[str, np.ndarray]:
    """Demonstrate prediction of evolutionary response to selection."""
    print("🔮 Demonstrating Evolutionary Response Prediction")

    from population.natural_kinds import (
        compute_g_matrix,
        lande_arnold_selection_gradient,
    )

    np.random.seed(42)
    n_individuals = 100
    n_traits = 3
    generations = 8

    # Generate initial phenotype data
    phenotypes = np.random.normal(0.5, 0.1, (n_individuals, n_traits))

    # Create fitness landscape favoring certain trait combinations
    selection_gradients = np.array([0.3, -0.1, 0.4])
    fitness_values = (
        1.0
        + np.sum(selection_gradients * phenotypes, axis=1)
        + np.random.normal(0, 0.05, n_individuals)
    )

    # Estimate selection gradients and compute G-matrix
    beta = lande_arnold_selection_gradient(phenotypes, fitness_values, "linear")
    G = compute_g_matrix(phenotypes)

    # Predict response to selection (R = G * beta)
    R = np.dot(G, beta)

    # Simulate evolution
    current_mean = np.mean(phenotypes, axis=0)
    evolution_trajectory = [current_mean.copy()]

    for gen in range(generations):
        # Update mean phenotype based on predicted response
        current_mean += R
        evolution_trajectory.append(current_mean.copy())

    evolution_trajectory = np.array(evolution_trajectory)

    results = {
        "selection_gradients": beta,
        "G_matrix": G,
        "predicted_response": R,
        "evolution_trajectory": evolution_trajectory,
        "final_phenotype": evolution_trajectory[-1],
        "total_change": evolution_trajectory[-1] - evolution_trajectory[0],
    }

    print(f"  Selection gradients (β): {beta}")
    print(f"  Predicted response (R): {R}")
    print(f"  Total evolutionary change: {results['total_change']}")
    print(f"  Final phenotype: {evolution_trajectory[-1]}")

    return results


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
        # Selection gradients
        gradient_results = demonstrate_selection_gradients()
        print()

        # G-matrix analysis
        g_matrix_results = demonstrate_genetic_variance_covariance()
        print()

        # Response prediction
        response_results = demonstrate_response_prediction()
        print()

        # Create comprehensive visualization (use centralized figures dir)
        try:
            from paths import get_figure_dir

            figure_dir = get_figure_dir()
        except ImportError:
            figure_dir = os.path.join(
                os.path.dirname(__file__), "..", "output", "figures"
            )
            os.makedirs(figure_dir, exist_ok=True)

        create_comprehensive_lande_arnold_figure()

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

        import json

        summary_path = os.path.join(data_dir, "lande_arnold_demonstration.json")

        summary = {
            "selection_gradients": gradient_results,
            "g_matrix_analysis": g_matrix_results,
            "response_prediction": response_results,
        }

        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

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
