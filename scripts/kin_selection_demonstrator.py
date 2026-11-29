#!/usr/bin/env python3
"""Kin Selection & Hamilton's Rule Demonstrator.

This script demonstrates kin selection and Hamilton's rule with comprehensive
visualizations and analysis. It serves as a thin orchestrator for the
kin selection methods implemented in src/population/natural_kinds.py.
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


def demonstrate_hamiltons_rule() -> dict[str, float]:
    """Demonstrate Hamilton's rule with various parameter combinations."""
    print("🧬 Demonstrating Hamilton's Rule")

    from population.natural_kinds import hamilton_rule

    # Test various cost-benefit scenarios
    scenarios = [
        (0.1, 0.3, 0.5),  # Standard case: Br > C
        (0.2, 0.4, 0.5),  # Higher cost, higher benefit
        (0.1, 0.2, 0.8),  # High relatedness
        (0.3, 0.2, 0.5),  # Benefit < Cost (should be False)
    ]

    results = {}

    for i, (cost, benefit, relatedness) in enumerate(scenarios):
        favored = hamilton_rule(cost, benefit, relatedness)
        br_product = benefit * relatedness
        results[f"scenario_{i + 1}"] = {
            "cost": cost,
            "benefit": benefit,
            "relatedness": relatedness,
            "br_product": br_product,
            "altruism_favored": favored,
        }

        print(f"  Scenario {i + 1}: C={cost}, B={benefit}, r={relatedness}")
        print(f"    Br = {br_product:.3f}, Altruism favored: {favored}")

    return results


def demonstrate_inclusive_fitness() -> dict[str, np.ndarray]:
    """Demonstrate inclusive fitness calculations."""
    print("👥 Demonstrating Inclusive Fitness")

    from population.natural_kinds import compute_inclusive_fitness

    # Different social scenarios
    scenarios = [
        {
            "individual_fitness": 1.0,
            "effects": [(0.1, 0.5), (-0.05, 0.25), (0.2, 0.75)],
        },
        {"individual_fitness": 0.8, "effects": [(0.15, 0.6), (0.1, 0.4), (-0.1, 0.2)]},
    ]

    results = {}

    for i, scenario in enumerate(scenarios):
        inclusive = compute_inclusive_fitness(
            scenario["individual_fitness"], scenario["effects"]
        )

        results[f"scenario_{i + 1}"] = {
            "individual_fitness": scenario["individual_fitness"],
            "social_effects": scenario["effects"],
            "inclusive_fitness": inclusive,
        }

        print(f"  Scenario {i + 1}:")
        print(f"    Individual fitness: {scenario['individual_fitness']:.3f}")
        print(f"    Social effects: {scenario['effects']}")
        print(f"    Inclusive fitness: {inclusive:.4f}")

    return results


def demonstrate_kin_selection_evolution() -> dict[str, np.ndarray]:
    """Demonstrate kin selection evolution over time."""
    print("🕐 Demonstrating Kin Selection Evolution")

    from population.natural_kinds import simulate_assortative_kin_selection

    # Pairwise donation with explicit kin assortment (rb > c favors altruism)
    simulation = simulate_assortative_kin_selection(
        initial_frequency=0.5,
        generations=30,
        altruism_cost=0.08,
        altruism_benefit=0.25,
        relatedness=0.6,
    )

    print("  Simulation completed:")
    print(f"    Final altruist frequency: {simulation['altruist_frequencies'][-1]:.4f}")
    print(f"    Total generations: {len(simulation['generations'])}")
    print(
        f"    Inclusive-fitness effect (rb - c): {float(simulation['inclusive_fitness_effect']):.4f}"
    )

    return simulation


def create_comprehensive_kin_selection_figure() -> None:
    """Create comprehensive multi-panel visualization for kin selection."""
    try:
        import matplotlib.pyplot as plt

        from visualizations import create_kin_selection_visualization

        print("🎨 Creating comprehensive kin selection visualization...")

        fig = create_kin_selection_visualization(
            cost=0.1, benefit=0.25, relatedness_range=np.linspace(0, 1, 100)
        )

        # Save the figure (use centralized figure dir if available)
        try:
            from paths import get_figure_dir

            output_dir = get_figure_dir()
        except ImportError:
            output_dir = os.path.join(
                os.path.dirname(__file__), "..", "output", "figures"
            )
            os.makedirs(output_dir, exist_ok=True)

        fig_path = os.path.join(output_dir, "comprehensive_kin_selection_analysis.png")
        fig.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"✅ Saved comprehensive kin selection figure: {fig_path}")
        print(fig_path)

    except ImportError as e:
        print(f"⚠️  Visualization failed: {e}")


def main() -> None:
    """Run comprehensive kin selection demonstration."""
    # Set matplotlib backend for headless operation
    import matplotlib

    matplotlib.use("Agg")

    # Ensure src/ is on Python path
    _ensure_src_on_path()

    print("🎯 Kin Selection & Hamilton's Rule Comprehensive Demonstration")
    print("=" * 70)

    # Run demonstrations
    try:
        # Hamilton's rule
        hamilton_results = demonstrate_hamiltons_rule()
        print()

        # Inclusive fitness
        fitness_results = demonstrate_inclusive_fitness()
        print()

        # Evolution simulation
        evolution_results = demonstrate_kin_selection_evolution()
        print()

        # Create comprehensive visualization
        # Use centralized figure dir if available
        try:
            from paths import get_figure_dir

            figure_dir = get_figure_dir()
        except ImportError:
            try:
                from scripts.paths import get_figure_dir

                figure_dir = get_figure_dir()
            except ImportError:
                figure_dir = os.path.join(
                    os.path.dirname(__file__), "..", "output", "figures"
                )
                os.makedirs(figure_dir, exist_ok=True)

        create_comprehensive_kin_selection_figure()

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

        summary_path = os.path.join(data_dir, "kin_selection_demonstration.json")

        summary = {
            "hamilton_rule_scenarios": hamilton_results,
            "inclusive_fitness_scenarios": fitness_results,
            "evolution_simulation": {
                "final_altruist_frequency": evolution_results["altruist_frequencies"][
                    -1
                ],
                "generations": len(evolution_results["generations"]),
                "model": "deterministic pairwise donation with kin assortment",
                "inclusive_fitness_effect": float(
                    evolution_results["inclusive_fitness_effect"]
                ),
            },
        }

        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print("\n✅ Kin selection demonstration completed successfully!")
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
