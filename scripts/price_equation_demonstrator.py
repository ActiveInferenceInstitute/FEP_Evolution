#!/usr/bin/env python3
"""Price Equation Demonstrator.

This script demonstrates the Price equation decomposition with comprehensive
visualizations and analysis. It serves as a thin orchestrator for the
Price equation methods implemented in src/population/natural_kinds.py.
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


def demonstrate_price_equation_decomposition() -> dict[str, float]:
    """Demonstrate Price equation decomposition with various scenarios."""
    print("💰 Demonstrating Price Equation Decomposition")

    from population.natural_kinds import price_equation_decomposition

    np.random.seed(42)

    # Different selection scenarios
    scenarios = [
        {
            "name": "Weak Selection",
            "n_individuals": 100,
            "selection_strength": 0.2,
            "heritability": 0.8,
        },
        {
            "name": "Strong Selection",
            "n_individuals": 100,
            "selection_strength": 0.8,
            "heritability": 0.6,
        },
        {
            "name": "High Heritability",
            "n_individuals": 100,
            "selection_strength": 0.4,
            "heritability": 0.9,
        },
    ]

    results = {}

    for scenario in scenarios:
        # Generate trait and fitness data
        trait_values = np.random.normal(0.5, 0.1, scenario["n_individuals"])
        fitness_values = (
            1.0
            + scenario["selection_strength"] * trait_values
            + np.random.normal(0, 0.05, scenario["n_individuals"])
        )

        # Apply Price equation
        price_results = price_equation_decomposition(trait_values, fitness_values)

        results[scenario["name"]] = {
            "parameters": scenario,
            "decomposition": price_results,
        }

        print(f"  {scenario['name']}:")
        print(f"    Total change Δz: {price_results['total_change']:.6f}")
        print(f"    Selection component: {price_results['selection_component']:.6f}")
        print(
            f"    Transmission component: {price_results['transmission_component']:.6f}"
        )
        print(
            f"    Response potential: {price_results['total_change'] * scenario['heritability']:.6f}"
        )

    return results


def demonstrate_selection_differentials() -> dict[str, dict[str, str | float]]:
    """Report the Price covariance of relative fitness and the trait."""
    print("📈 Demonstrating Selection Differentials")

    from population.natural_kinds import price_equation_decomposition

    np.random.seed(42)
    n_individuals = 150

    # Create trait values with environmental variation
    base_traits = np.random.normal(0.5, 0.1, n_individuals)
    environmental_variation = np.random.normal(0, 0.05, n_individuals)
    trait_values = base_traits + environmental_variation

    # Different fitness landscapes
    fitness_landscapes = [
        {"name": "Directional Selection", "fitness": 1.0 + 0.6 * trait_values},
        {
            "name": "Stabilizing Selection",
            "fitness": 1.0 - 0.3 * (trait_values - 0.5) ** 2,
        },
        {
            "name": "Disruptive Selection",
            "fitness": 1.0 + 0.4 * (trait_values - 0.5) ** 2,
        },
    ]

    results = {}

    for landscape in fitness_landscapes:
        # Apply Price equation for this fitness landscape
        price_results = price_equation_decomposition(trait_values, landscape["fitness"])

        results[landscape["name"]] = {
            "fitness_landscape": landscape["name"],
            "selection_differential": price_results["selection_component"],
            "trait_variance": np.var(trait_values),
            "response_to_selection": price_results["selection_component"]
            * 0.7,  # h² = 0.7
        }

        print(f"  {landscape['name']}:")
        print(f"    Selection differential: {price_results['selection_component']:.6f}")
        print(
            f"    Response to selection: {price_results['selection_component'] * 0.7:.6f}"
        )

    return results


def demonstrate_response_to_selection() -> dict[str, np.ndarray]:
    """Demonstrate evolutionary response to selection over generations."""
    print("🔄 Demonstrating Response to Selection")

    from population.natural_kinds import price_equation_decomposition

    np.random.seed(42)
    generations = 10
    heritability = 0.7

    # Initial trait distribution
    trait_mean = 0.5
    trait_sd = 0.1

    # Selection parameters
    selection_strength = 0.4

    evolution_history = []
    current_mean = trait_mean

    for gen in range(generations):
        # Generate individuals
        n_individuals = 100
        trait_values = np.random.normal(current_mean, trait_sd, n_individuals)

        # Apply selection
        fitness_values = (
            1.0
            + selection_strength * trait_values
            + np.random.normal(0, 0.05, n_individuals)
        )

        # Calculate selection response
        price_results = price_equation_decomposition(trait_values, fitness_values)
        selection_differential = price_results["selection_component"]

        # Update mean (response = h² * S)
        response = heritability * selection_differential
        current_mean += response

        evolution_history.append(
            {
                "generation": gen,
                "trait_mean": current_mean,
                "selection_differential": selection_differential,
                "response": response,
            }
        )

        print(
            f"  Generation {gen}: Mean = {current_mean:.4f}, Response = {response:.6f}"
        )

    return {"evolution_history": evolution_history}


def create_comprehensive_price_equation_figure() -> None:
    """Create comprehensive multi-panel visualization for Price equation."""
    try:
        import matplotlib.pyplot as plt

        from visualizations import create_price_equation_visualization

        print("🎨 Creating comprehensive Price equation visualization...")

        fig = create_price_equation_visualization(
            n_individuals=120, selection_strength=0.5, heritability=0.8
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

        fig_path = os.path.join(output_dir, "comprehensive_price_equation_analysis.png")
        fig.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"✅ Saved comprehensive Price equation figure: {fig_path}")
        print(fig_path)

    except ImportError as e:
        print(f"⚠️  Visualization failed: {e}")


def main() -> None:
    """Run comprehensive Price equation demonstration."""
    # Set matplotlib backend for headless operation
    import matplotlib

    matplotlib.use("Agg")

    # Ensure src/ is on Python path
    _ensure_src_on_path()

    print("🎯 Price Equation Comprehensive Demonstration")
    print("=" * 50)

    # Run demonstrations
    try:
        # Price equation decomposition
        decomposition_results = demonstrate_price_equation_decomposition()
        print()

        # Selection differentials
        differentials = demonstrate_selection_differentials()
        print()

        # Response to selection
        response_results = demonstrate_response_to_selection()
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

        create_comprehensive_price_equation_figure()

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

        summary_path = os.path.join(data_dir, "price_equation_demonstration.json")

        summary = {
            "decomposition_scenarios": decomposition_results,
            "selection_differentials": differentials,
            "response_to_selection": response_results,
        }

        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        print("\n✅ Price equation demonstration completed successfully!")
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
