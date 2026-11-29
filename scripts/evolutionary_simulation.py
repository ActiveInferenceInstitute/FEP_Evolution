#!/usr/bin/env python3
"""Evolutionary simulation demonstrating FEP evolution variational synthesis.

This script demonstrates the variational synthesis of evolutionary and developmental
dynamics using the Free Energy Principle framework. It simulates how phenotypes
actively infer their econiche under generative models, with adaptive fitness
computed as path integrals of phenotypic fitness.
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


def simulate_variational_evolution() -> dict:
    """Simulate evolutionary dynamics using variational synthesis.

    Returns:
        Dictionary containing simulation results
    """
    # Import FEP evolution modules
    from fitness.phenotypic import variational_fitness
    from population.natural_kinds import (
        simulate_natural_kinds_dynamics,
    )
    from variational.path_integrals import (
        adaptive_fitness_path_integral,
    )

    print("✅ Successfully imported FEP evolution modules")

    # Simulation parameters
    simulation_time = 5.0
    time_steps = 100
    num_kinds = 3

    t = np.linspace(0, simulation_time, time_steps)

    # Simulate natural kinds ecosystem
    print(f"Simulating {num_kinds} natural kinds over {simulation_time} time units...")
    ecosystem_results = simulate_natural_kinds_dynamics(
        num_kinds=num_kinds, simulation_time=simulation_time, time_steps=time_steps
    )

    # Compute variational fitness for each kind at each time step
    fitness_trajectories = {}
    adaptive_fitness_values = {}

    # Example phenotype and generative model parameters
    example_phenotype = np.array([0.5, 0.3, 0.7, 0.2, 0.8])
    generative_params = np.array([0.6, 0.4, 0.5, 0.3, 0.9])

    for kind_name in ecosystem_results:
        if kind_name not in ["time"]:  # Skip time array
            fitness_trajectory = []
            adaptive_fitnesses = []

            for step in range(time_steps):
                # Get phenotype at this time step
                if step < len(ecosystem_results[kind_name]["phenotype"]):
                    phenotype = ecosystem_results[kind_name]["phenotype"][step]
                else:
                    phenotype = ecosystem_results[kind_name]["phenotype"][-1]

                # Compute variational fitness
                var_fitness = variational_fitness(phenotype, generative_params)
                fitness_trajectory.append(var_fitness)

                # For adaptive fitness, use recent trajectory
                if step >= 10:
                    recent_trajectory = np.array(fitness_trajectory[-10:])
                    recent_time = t[step - 9 : step + 1]
                    adaptive_fitness = adaptive_fitness_path_integral(
                        phenotypic_fitness=lambda p, gp: variational_fitness(p, gp),
                        phenotype_trajectory=np.array(
                            [phenotype] * len(recent_trajectory)
                        ),
                        generative_model_params=generative_params,
                        time_steps=recent_time,
                    )
                    adaptive_fitnesses.append(adaptive_fitness)
                else:
                    adaptive_fitnesses.append(var_fitness)

            fitness_trajectories[kind_name] = np.array(fitness_trajectory)
            adaptive_fitness_values[kind_name] = np.array(adaptive_fitnesses)

    return {
        "time": t,
        "ecosystem_results": ecosystem_results,
        "fitness_trajectories": fitness_trajectories,
        "adaptive_fitness_values": adaptive_fitness_values,
        "phenotype_dimensions": len(example_phenotype),
    }


def main() -> None:
    """Generate evolutionary simulation figures and data."""
    # Set matplotlib backend for headless operation
    import matplotlib

    matplotlib.use("Agg")  # Set backend before importing pyplot
    import matplotlib.pyplot as plt

    # Ensure src/ is on path
    _ensure_src_on_path()

    # Get output directories (centralized)
    try:
        from paths import get_data_dir, get_figure_dir, get_output_dir

        output_dir = get_output_dir()
        data_dir = get_data_dir()
        figure_dir = get_figure_dir()
    except ImportError:
        # Fallback if paths module doesn't exist; try scripts.paths first
        try:
            from scripts.paths import get_data_dir, get_figure_dir, get_output_dir

            output_dir = get_output_dir()
            data_dir = get_data_dir()
            figure_dir = get_figure_dir()
        except ImportError:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
            output_dir = os.path.join(repo_root, "output")
            data_dir = os.path.join(output_dir, "data")
            figure_dir = os.path.join(output_dir, "figures")

            # Create directories if they don't exist
            os.makedirs(data_dir, exist_ok=True)
            os.makedirs(figure_dir, exist_ok=True)

    # Run variational evolution simulation
    try:
        results = simulate_variational_evolution()
    except ImportError as e:
        print(f"❌ Failed to import FEP evolution modules: {e}")
        return

    t = results["time"]
    ecosystem_results = results["ecosystem_results"]
    fitness_trajectories = results["fitness_trajectories"]
    adaptive_fitness_values = results["adaptive_fitness_values"]

    # Create comprehensive figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "FEP Evolution: Variational Synthesis of Evolutionary Dynamics",
        fontsize=16,
        fontweight="bold",
    )

    # Plot 1: Population dynamics of natural kinds
    ax1 = axes[0, 0]
    colors = ["blue", "red", "green", "orange", "purple"]
    for i, kind_name in enumerate(ecosystem_results.keys()):
        if kind_name != "time":
            population_size = ecosystem_results[kind_name]["size"]
            ax1.plot(
                t,
                population_size,
                color=colors[i % len(colors)],
                linewidth=2,
                label=f"{kind_name}",
            )
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Population Size")
    ax1.set_title("Natural Kinds Population Dynamics")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Phenotype evolution
    ax2 = axes[0, 1]
    for i, kind_name in enumerate(ecosystem_results.keys()):
        if kind_name != "time":
            phenotype_evolution = ecosystem_results[kind_name]["phenotype"]
            # Plot mean phenotype over time
            mean_phenotype = np.mean(phenotype_evolution, axis=1)
            ax2.plot(
                t,
                mean_phenotype,
                color=colors[i % len(colors)],
                linewidth=2,
                label=f"{kind_name}",
            )
    ax2.set_xlabel("Time")
    ax2.set_ylabel("Mean Phenotype Value")
    ax2.set_title("Phenotype Evolution")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Fitness trajectories
    ax3 = axes[1, 0]
    for i, kind_name in enumerate(fitness_trajectories.keys()):
        fitness_traj = fitness_trajectories[kind_name]
        ax3.plot(
            t,
            fitness_traj,
            color=colors[i % len(colors)],
            linewidth=2,
            label=f"{kind_name}",
        )
    ax3.set_xlabel("Time")
    ax3.set_ylabel("Variational Fitness")
    ax3.set_title("Phenotypic Fitness Trajectories")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Adaptive fitness (path integral)
    ax4 = axes[1, 1]
    for i, kind_name in enumerate(adaptive_fitness_values.keys()):
        adaptive_fitness = adaptive_fitness_values[kind_name]
        # Pad with NaN for early time steps
        padded_fitness = np.full(len(t), np.nan)
        start_idx = len(t) - len(adaptive_fitness)
        padded_fitness[start_idx:] = adaptive_fitness

        ax4.plot(
            t,
            padded_fitness,
            color=colors[i % len(colors)],
            linewidth=2,
            label=f"{kind_name}",
        )
    ax4.set_xlabel("Time")
    ax4.set_ylabel("Adaptive Fitness (Path Integral)")
    ax4.set_title("Adaptive Fitness Evolution")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    figure_path = os.path.join(figure_dir, "fep_evolution_simulation.png")
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Save simulation data
    data_path = os.path.join(data_dir, "fep_evolution_data.npz")
    np.savez(
        data_path,
        time=t,
        ecosystem_results=ecosystem_results,
        fitness_trajectories=fitness_trajectories,
        adaptive_fitness_values=adaptive_fitness_values,
    )

    # Save summary statistics
    csv_path = os.path.join(data_dir, "fep_evolution_summary.csv")
    with open(csv_path, "w") as f:
        f.write("time_step,time")
        for kind_name in ecosystem_results:
            if kind_name != "time":
                f.write(f",{kind_name}_population,{kind_name}_fitness")
        f.write("\n")

        for step in range(len(t)):
            f.write(f"{step},{t[step]:.3f}")
            for kind_name in ecosystem_results:
                if kind_name != "time":
                    pop_size = ecosystem_results[kind_name]["size"][step]
                    fitness = fitness_trajectories[kind_name][step]
                    f.write(f",{pop_size:.3f},{fitness:.6f}")
            f.write("\n")

    # Print generated paths (this is what the render system captures)
    print(figure_path)
    print(data_path)
    print(csv_path)

    print(f"✅ Generated FEP evolution simulation figure: {figure_path}")
    print(f"✅ Generated simulation data: {data_path}")
    print(f"✅ Generated summary CSV: {csv_path}")

    # Print some analysis results
    final_populations = {}
    for kind_name in ecosystem_results:
        if kind_name != "time":
            final_pop = ecosystem_results[kind_name]["size"][-1]
            final_populations[kind_name] = final_pop
            print(f"  {kind_name} final population: {final_pop:.1f}")

    print("✅ Simulation completed successfully!")


if __name__ == "__main__":
    main()
