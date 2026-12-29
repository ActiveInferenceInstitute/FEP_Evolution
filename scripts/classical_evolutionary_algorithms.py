#!/usr/bin/env python3
"""Classical evolutionary algorithms orchestrator script.

This script demonstrates the classical evolutionary and quantitative genetics methods
implemented in src/population/natural_kinds.py, including:
- Kin selection and Hamilton's rule
- Group/multilevel selection
- Price equation decomposition
- Lande and Arnold quantitative genetics
- Nucleotide substitution models
- Advanced evolutionary computation methods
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


def demonstrate_kin_selection() -> dict[str, np.ndarray]:
    """Demonstrate kin selection and Hamilton's rule."""
    print("🧬 Demonstrating Kin Selection and Hamilton's Rule")

    from population.natural_kinds import (
        compute_inclusive_fitness,
        hamilton_rule,
        simulate_assortative_kin_selection,
    )

    # Test Hamilton's rule
    cost = 0.1
    benefit = 0.3
    relatedness = 0.5

    altruism_favored = hamilton_rule(cost, benefit, relatedness)
    print(
        f"  Hamilton's rule test: Cost={cost}, Benefit={benefit}, Relatedness={relatedness}"
    )
    print(f"  Altruism favored: {altruism_favored}")

    # Test inclusive fitness
    individual_fitness = 1.0
    social_effects = [
        (0.1, 0.5),  # Effect size 0.1, relatedness 0.5
        (-0.05, 0.25),  # Effect size -0.05, relatedness 0.25
        (0.2, 0.75),  # Effect size 0.2, relatedness 0.75
    ]

    inclusive_fitness = compute_inclusive_fitness(individual_fitness, social_effects)
    print(f"  Inclusive fitness calculation: {inclusive_fitness:.4f}")

    print("  Running pairwise donation simulation with explicit kin assortment...")
    kin_results = simulate_assortative_kin_selection(
        initial_frequency=0.5,
        generations=20,
        altruism_cost=cost,
        altruism_benefit=benefit,
        relatedness=relatedness,
    )

    print(f"  Final altruist frequency: {kin_results['altruist_frequencies'][-1]:.4f}")
    return kin_results


def demonstrate_group_selection() -> dict[str, float]:
    """Demonstrate group/multilevel selection."""
    print("🏘️  Demonstrating Group/Multilevel Selection")

    from population.natural_kinds import group_selection_fitness

    # Create group phenotypes
    group_phenotypes = [
        np.array([0.5, 0.6]),  # Group member 1
        np.array([0.4, 0.7]),  # Group member 2
        np.array([0.6, 0.5]),  # Group member 3
    ]

    def within_fitness(phenotype):
        return np.sum(phenotype)  # Higher values better

    def between_fitness(group_phenotypes):
        group_mean = np.mean([np.sum(p) for p in group_phenotypes])
        return group_mean * 2  # Amplify group effect

    group_size = len(group_phenotypes)
    fitness = group_selection_fitness(
        group_phenotypes, within_fitness, between_fitness, group_size
    )

    print(f"  Group selection fitness: {fitness:.4f}")
    return {"group_fitness": fitness}


def demonstrate_price_equation() -> dict[str, float]:
    """Demonstrate Price equation decomposition."""
    print("💰 Demonstrating Price Equation Decomposition")

    from population.natural_kinds import price_equation_decomposition

    np.random.seed(42)
    n_individuals = 100

    # Generate trait and fitness data
    trait_values = np.random.normal(0.5, 0.1, n_individuals)
    fitness_values = 1.0 + 0.5 * trait_values + np.random.normal(0, 0.05, n_individuals)

    # Apply Price equation
    price_results = price_equation_decomposition(trait_values, fitness_values)

    print(f"  Total evolutionary change: {price_results['total_change']:.6f}")
    print(f"  Selection component: {price_results['selection_component']:.6f}")
    print(f"  Transmission component: {price_results['transmission_component']:.6f}")

    return price_results


def demonstrate_lande_arnold() -> dict[str, np.ndarray]:
    """Demonstrate Lande-Arnold quantitative genetics."""
    print("📊 Demonstrating Lande-Arnold Selection Gradients")

    from population.natural_kinds import (
        compute_g_matrix,
        lande_arnold_selection_gradient,
    )

    np.random.seed(42)
    n_individuals = 50
    n_traits = 3

    # Generate phenotype and fitness data
    phenotypes = np.random.normal(0.5, 0.1, (n_individuals, n_traits))
    fitness_values = (
        1.0
        + 0.3 * phenotypes[:, 0]
        + 0.7 * phenotypes[:, 1]
        + 0.2 * phenotypes[:, 2]
        + np.random.normal(0, 0.1, n_individuals)
    )

    # Compute selection gradients
    linear_gradients = lande_arnold_selection_gradient(
        phenotypes, fitness_values, "linear"
    )
    quadratic_beta, gamma = lande_arnold_selection_gradient(
        phenotypes, fitness_values, "quadratic", return_gamma=True
    )

    covariance = compute_g_matrix(phenotypes)

    print(f"  Linear selection gradients: {linear_gradients}")
    print(f"  Quadratic fit slopes at the origin: {quadratic_beta}")
    print(f"  Quadratic selection matrix: {gamma}")
    print(f"  Standardized trait covariance shape: {covariance.shape}")
    print(f"  Covariance eigenvalues: {np.linalg.eigvalsh(covariance)}")

    return {
        "linear_gradients": linear_gradients,
        "quadratic_beta": quadratic_beta,
        "quadratic_gradients": gamma,
        "standardized_trait_covariance": covariance,
    }


def demonstrate_nucleotide_models() -> dict[str, float]:
    """Demonstrate nucleotide substitution models."""
    print("🧬 Demonstrating Nucleotide Substitution Models")

    from population.natural_kinds import nucleotide_substitution_rate

    sequences = [
        "ATCGATCGATCG",  # Reference sequence
        "ATCGATCGATCA",  # One transition (G->A)
        "ATCGATCGATCT",  # One transversion (G->T)
        "ATCAATCGATCT",  # Multiple differences
    ]

    reference = sequences[0]
    results = {}

    print(f"  Reference sequence: {reference}")

    for i, seq in enumerate(sequences[1:], 1):
        # Calculate distances using different models
        jc69_dist = nucleotide_substitution_rate(reference, seq, "jc69")
        k2p_dist = nucleotide_substitution_rate(reference, seq, "k2p")

        results[f"sequence_{i}"] = {"sequence": seq, "jc69": jc69_dist, "k2p": k2p_dist}

        print(f"  Sequence {i}: {seq}")
        print(f"    JC69 distance: {jc69_dist:.4f}")
        print(f"    K2P distance: {k2p_dist:.4f}")

    return results


def demonstrate_advanced_algorithms() -> dict[str, np.ndarray]:
    """Demonstrate advanced evolutionary computation methods."""
    print("🚀 Demonstrating Advanced Evolutionary Computation")

    from population.natural_kinds import (
        cma_es_optimization,
        differential_evolution_optimization,
        memetic_algorithm_optimization,
    )

    # Define a challenging optimization problem
    def rosenbrock(x):
        return -np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)

    # Initial population
    np.random.seed(42)
    initial_pop = np.random.uniform(-2, 2, (20, 5))

    results = {}

    # Test Memetic Algorithm
    print("  Running Memetic Algorithm...")
    ma_results = memetic_algorithm_optimization(
        initial_pop, rosenbrock, generations=30, mutation_rate=0.1, local_search_freq=5
    )
    results["memetic"] = ma_results
    print(f"    Final best fitness: {ma_results['best_fitness_history'][-1]:.4f}")

    # Test Differential Evolution
    print("  Running Differential Evolution...")
    de_results = differential_evolution_optimization(
        initial_pop, rosenbrock, generations=30, mutation_factor=0.8, crossover_rate=0.9
    )
    results["differential_evolution"] = de_results
    print(f"    Final best fitness: {de_results['best_fitness_history'][-1]:.4f}")

    # Test CMA-ES
    print("  Running CMA-ES...")
    cma_results = cma_es_optimization(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        rosenbrock,
        generations=30,
        population_size=15,
        sigma=0.5,
    )
    results["cma_es"] = cma_results
    print(f"    Final best fitness: {cma_results['best_fitness_history'][-1]:.4f}")

    return results


def main(argv: list | None = None) -> None:
    """Run the classical algorithms high-level demonstrator.

    Options
    - --dry-run: print the delegate list and exit without executing heavy work
    - --skip-visualizations: skip running the visualization demonstrator
    """
    import argparse

    parser = argparse.ArgumentParser(prog="classical_evolutionary_algorithms.py")
    parser.add_argument(
        "--dry-run", action="store_true", help="List delegates and exit"
    )
    parser.add_argument(
        "--skip-visualizations",
        action="store_true",
        help="Skip visualization generation",
    )
    args = parser.parse_args(argv)

    print("🎯 Classical Evolutionary Algorithms Orchestrator (delegator)")
    print("=" * 70)

    # Scripts to delegate to (order is informational only)
    delegates = [
        "kin_selection_demonstrator.py",
        "price_equation_demonstrator.py",
        "lande_arnold_demonstrator.py",
    ]
    if not args.skip_visualizations:
        delegates.append("visualization_demonstrator.py")

    if args.dry_run:
        print("Dry run: would execute the following delegates:")
        for d in delegates:
            print(f" - {d}")
        return

    repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    scripts_dir = os.path.join(repo_dir, "scripts")

    for script in delegates:
        run_delegate(os.path.join(scripts_dir, script), repo_dir)

    print("Delegation complete.")


def run_delegate(script_path: str, repo_dir: str) -> None:
    """Execute a delegate once and propagate its real exit status and stderr."""
    import subprocess

    environment = os.environ.copy()
    environment["PYTHONPATH"] = (
        os.path.join(repo_dir, "src") + os.pathsep + environment.get("PYTHONPATH", "")
    )
    subprocess.run(
        [sys.executable, script_path], cwd=repo_dir, env=environment, check=True
    )


if __name__ == "__main__":
    main()
