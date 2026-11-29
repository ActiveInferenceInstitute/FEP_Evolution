"""Comprehensive visualizations for classical evolutionary and quantitative genetics methods.

This module provides comprehensive visualization functions for all domains of classical
evolutionary biology, including:
- Kin selection and Hamilton's rule
- Group/multilevel selection
- Price equation decomposition
- Lande and Arnold quantitative genetics
- Nucleotide substitution models
- Advanced evolutionary computation methods

Each domain includes:
- Detailed operational visualizations
- Graphical abstract figures
- Parameter sensitivity analysis
- Comparative analysis across methods
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec


def create_kin_selection_visualization(
    cost: float = 0.1, benefit: float = 0.3, relatedness_range: np.ndarray = None
) -> plt.Figure:
    """Create comprehensive kin selection visualization with Hamilton's rule analysis.

    Args:
        cost: Cost of altruistic behavior
        benefit: Benefit to recipient
        relatedness_range: Range of relatedness values to test

    Returns:
        Matplotlib figure object
    """
    if relatedness_range is None:
        relatedness_range = np.linspace(0, 1, 100)

    from population.natural_kinds import compute_inclusive_fitness, hamilton_rule

    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.35,
        wspace=0.3,
        left=0.06,
        right=0.97,
        bottom=0.07,
        top=0.9,
    )

    # 1. Hamilton's rule decision boundary
    ax1 = fig.add_subplot(gs[0, 0])
    altruism_favored = [hamilton_rule(cost, benefit, r) for r in relatedness_range]

    ax1.plot(
        relatedness_range, altruism_favored, "b-", linewidth=3, label="Hamilton's Rule"
    )
    ax1.axhline(y=0.5, color="r", linestyle="--", alpha=0.7, label="Decision Boundary")
    ax1.fill_between(relatedness_range, 0, altruism_favored, alpha=0.3, color="blue")
    ax1.set_xlabel("Relatedness (r)")
    ax1.set_ylabel("Altruism Favored")
    ax1.set_title("Hamilton's Rule: Br > C")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Critical relatedness value
    critical_r = cost / benefit if benefit > 0 else 1.0
    ax1.axvline(
        x=critical_r,
        color="g",
        linestyle=":",
        alpha=0.7,
        label=f"Critical r = {critical_r:.3f}",
    )
    ax1.legend()

    # 2. Inclusive fitness components
    ax2 = fig.add_subplot(gs[0, 1])
    individual_fitness = 1.0
    social_effects = [
        (0.1, r)
        for r in relatedness_range[:20]  # Use first 20 values for clarity
    ]

    inclusive_fitnesses = [
        compute_inclusive_fitness(individual_fitness, social_effects[: i + 1])
        for i in range(len(social_effects))
    ]

    ax2.plot(
        range(len(social_effects)),
        inclusive_fitnesses,
        "g-",
        linewidth=2,
        marker="o",
        markersize=4,
        label="Inclusive Fitness",
    )
    ax2.axhline(
        y=individual_fitness,
        color="r",
        linestyle="--",
        alpha=0.7,
        label="Direct Fitness Only",
    )
    ax2.set_xlabel("Number of Social Effects")
    ax2.set_ylabel("Inclusive Fitness")
    ax2.set_title("Inclusive Fitness Components")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Social effects breakdown
    ax3 = fig.add_subplot(gs[0, 2])
    effect_sizes = [0.1, -0.05, 0.2, -0.1, 0.15]
    relatednesses = [0.5, 0.25, 0.75, 0.3, 0.6]

    ax3.bar(
        range(len(effect_sizes)),
        effect_sizes,
        alpha=0.7,
        color="blue",
        label="Effect Sizes",
    )
    ax3.plot(
        range(len(relatednesses)),
        relatednesses,
        "r-",
        linewidth=2,
        marker="s",
        markersize=6,
        label="Relatedness",
    )
    ax3.set_xlabel("Social Partner")
    ax3.set_ylabel("Value")
    ax3.set_title("Social Effects Breakdown")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Kin selection simulation
    ax4 = fig.add_subplot(gs[1, 0])
    from population.natural_kinds import simulate_assortative_kin_selection

    kin_results = simulate_assortative_kin_selection(
        initial_frequency=0.5,
        generations=30,
        altruism_cost=cost,
        altruism_benefit=benefit,
        relatedness=0.5,
    )
    weak_relatedness = 0.5 * min(max(critical_r, 0.0), 1.0)
    weak_results = simulate_assortative_kin_selection(
        initial_frequency=0.5,
        generations=30,
        altruism_cost=cost,
        altruism_benefit=benefit,
        relatedness=weak_relatedness,
    )

    generations = kin_results["generations"]
    frequencies = kin_results["altruist_frequencies"]

    ax4.plot(generations, frequencies, "purple", linewidth=2, label="r = 0.50")
    ax4.plot(
        weak_results["generations"],
        weak_results["altruist_frequencies"],
        "orange",
        linewidth=2,
        label=f"r = {weak_relatedness:.2f}",
    )
    ax4.axhline(
        y=0.5, color="gray", linestyle="--", alpha=0.7, label="Initial Frequency"
    )
    ax4.set_xlabel("Generation")
    ax4.set_ylabel("Altruist Frequency")
    ax4.set_title("Kin Selection with Assortment")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Relatedness matrix visualization
    ax5 = fig.add_subplot(gs[1, 1])
    n_individuals = 10
    relatedness_matrix = np.random.uniform(0.1, 0.8, (n_individuals, n_individuals))
    relatedness_matrix = (relatedness_matrix + relatedness_matrix.T) / 2  # Symmetric
    np.fill_diagonal(relatedness_matrix, 1.0)  # Self-relatedness = 1

    im = ax5.imshow(relatedness_matrix, cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax5, shrink=0.8)
    ax5.set_xlabel("Individual")
    ax5.set_ylabel("Individual")
    ax5.set_title("Relatedness Matrix")
    ax5.grid(False)

    # 6. Summary statistics
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")

    summary_text = f"""
    KIN SELECTION ANALYSIS

    Parameters:
    Cost (C): {cost:.3f}
    Benefit (B): {benefit:.3f}
    Critical r: {critical_r:.3f}

    Results:
    Altruism favored: {hamilton_rule(cost, benefit, 0.5)}
    Final altruist freq: {frequencies[-1]:.3f}
    Max inclusive fitness: {max(inclusive_fitnesses):.3f}

    Key Insight:
    Altruism evolves when
    indirect benefits (Br)
    exceed direct costs (C)
    """

    ax6.text(
        0.05,
        0.95,
        summary_text,
        transform=ax6.transAxes,
        fontsize=10,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightblue", "alpha": 0.8},
    )

    plt.suptitle(
        "Kin Selection & Hamilton's Rule Analysis", fontsize=16, fontweight="bold"
    )

    return fig


def create_price_equation_visualization(
    n_individuals: int = 100, selection_strength: float = 0.5, heritability: float = 0.7
) -> plt.Figure:
    """Create comprehensive Price equation visualization.

    Args:
        n_individuals: Number of individuals to simulate
        selection_strength: Strength of selection
        heritability: Heritability of the trait

    Returns:
        Matplotlib figure object
    """
    from population.natural_kinds import price_equation_decomposition

    np.random.seed(42)

    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.35,
        wspace=0.3,
        left=0.06,
        right=0.97,
        bottom=0.07,
        top=0.9,
    )

    # Generate data
    trait_values = np.random.normal(0.5, 0.1, n_individuals)
    fitness_values = (
        1.0
        + selection_strength * trait_values
        + np.random.normal(0, 0.05, n_individuals)
    )

    # Apply Price equation
    price_results = price_equation_decomposition(trait_values, fitness_values)

    # 1. Trait-fitness relationship
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(trait_values, fitness_values, alpha=0.6, c="blue", s=30)
    ax1.set_xlabel("Trait Value (z)")
    ax1.set_ylabel("Fitness (w)")
    ax1.set_title("Trait-Fitness Relationship")
    ax1.grid(True, alpha=0.3)

    # Add regression line
    slope, intercept = np.polyfit(trait_values, fitness_values, 1)
    x_range = np.linspace(min(trait_values), max(trait_values), 100)
    ax1.plot(
        x_range,
        slope * x_range + intercept,
        "r-",
        linewidth=2,
        label=f"Slope = {slope:.3f}",
    )
    ax1.legend()

    # 2. Price equation components
    ax2 = fig.add_subplot(gs[0, 1])
    components = ["Total Change", "Selection", "Transmission"]
    values = [
        price_results["total_change"],
        price_results["selection_component"],
        price_results["transmission_component"],
    ]
    colors = ["blue", "red", "green"]

    bars = ax2.bar(components, values, color=colors, alpha=0.7)
    ax2.axhline(y=0, color="black", linestyle="-", alpha=0.5)
    ax2.set_ylabel("Change in Trait Value")
    ax2.set_title("Price Equation Components")
    ax2.grid(True, alpha=0.3)

    # Add value labels
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.001,
            f"{value:.6f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 3. Selection differential vs gradient
    ax3 = fig.add_subplot(gs[0, 2])
    mean_trait_before = np.mean(trait_values)
    mean_trait_after = mean_trait_before + price_results["selection_component"]

    ax3.bar(
        ["Before Selection", "After Selection"],
        [mean_trait_before, mean_trait_after],
        color=["lightblue", "darkblue"],
        alpha=0.7,
    )
    ax3.set_ylabel("Mean Trait Value")
    ax3.set_title("Selection Differential")
    ax3.grid(True, alpha=0.3)

    # 4. Heritability visualization
    ax4 = fig.add_subplot(gs[1, 0])
    generations = np.arange(10)
    trait_means = [np.mean(trait_values)]

    for gen in generations[1:]:
        # Simulate response to selection
        response = heritability * price_results["selection_component"]
        new_mean = trait_means[-1] + response
        trait_means.append(new_mean)

    ax4.plot(
        generations,
        trait_means,
        "purple",
        linewidth=3,
        marker="o",
        markersize=6,
        label="Trait Mean",
    )
    ax4.set_xlabel("Generation")
    ax4.set_ylabel("Mean Trait Value")
    ax4.set_title("Response to Selection")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Population distribution
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.hist(trait_values, bins=20, alpha=0.7, color="lightcoral", edgecolor="black")
    ax5.axvline(
        np.mean(trait_values),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean = {np.mean(trait_values):.3f}",
    )
    ax5.set_xlabel("Trait Value")
    ax5.set_ylabel("Frequency")
    ax5.set_title("Trait Distribution")
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. Summary and equation
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")

    summary_text = f"""
    PRICE EQUATION ANALYSIS

    Δz = Cov(w, z) + E[w Δz]

    Where:
    Δz = Total change: {price_results["total_change"]:.6f}
    Cov(w, z) = Selection: {price_results["selection_component"]:.6f}
    E[w Δz] = Transmission: {price_results["transmission_component"]:.6f}

    Parameters:
    N = {n_individuals}
    Selection strength = {selection_strength}
    Heritability = {heritability}

    Key Insight:
    Evolution = Selection + Transmission
    """

    ax6.text(
        0.05,
        0.95,
        summary_text,
        transform=ax6.transAxes,
        fontsize=10,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightgreen", "alpha": 0.8},
    )

    plt.suptitle("Price Equation Decomposition", fontsize=16, fontweight="bold")

    return fig


def create_lande_arnold_visualization(
    n_individuals: int = 50, n_traits: int = 3, selection_strength: float = 0.3
) -> plt.Figure:
    """Create comprehensive Lande-Arnold quantitative genetics visualization.

    Args:
        n_individuals: Number of individuals
        n_traits: Number of traits
        selection_strength: Strength of selection

    Returns:
        Matplotlib figure object
    """
    from population.natural_kinds import (
        compute_g_matrix,
        lande_arnold_selection_gradient,
    )

    np.random.seed(42)

    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.35,
        wspace=0.3,
        left=0.06,
        right=0.97,
        bottom=0.07,
        top=0.9,
    )

    # Generate phenotype data
    phenotypes = np.random.normal(0.5, 0.1, (n_individuals, n_traits))

    # Create fitness landscape with known selection gradients
    true_gradients = np.array(
        [selection_strength, selection_strength * 0.7, selection_strength * 0.4]
    )
    fitness_values = (
        1.0
        + np.sum(true_gradients * phenotypes, axis=1)
        + np.random.normal(0, 0.1, n_individuals)
    )

    # Compute selection gradients
    linear_gradients = lande_arnold_selection_gradient(
        phenotypes, fitness_values, "linear"
    )
    quadratic_gradients = lande_arnold_selection_gradient(
        phenotypes, fitness_values, "quadratic"
    )

    # Compute G-matrix
    G_matrix = compute_g_matrix(phenotypes)

    # 1. Phenotype-fitness relationships
    ax1 = fig.add_subplot(gs[0, 0])
    colors = ["blue", "red", "green"]
    for i in range(n_traits):
        ax1.scatter(
            phenotypes[:, i],
            fitness_values,
            alpha=0.6,
            c=colors[i],
            label=f"Trait {i + 1}",
            s=30,
        )
    ax1.set_xlabel("Phenotype Value")
    ax1.set_ylabel("Fitness")
    ax1.set_title("Phenotype-Fitness Relationships")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Selection gradients comparison
    ax2 = fig.add_subplot(gs[0, 1])
    trait_names = [f"Trait {i + 1}" for i in range(n_traits)]

    x = np.arange(n_traits)
    width = 0.35

    ax2.bar(
        x - width / 2,
        true_gradients,
        width,
        label="True Gradients",
        alpha=0.7,
        color="blue",
    )
    ax2.bar(
        x + width / 2,
        linear_gradients,
        width,
        label="Estimated Gradients",
        alpha=0.7,
        color="red",
    )

    ax2.set_xlabel("Trait")
    ax2.set_ylabel("Selection Gradient")
    ax2.set_title("Selection Gradients")
    ax2.set_xticks(x)
    ax2.set_xticklabels(trait_names)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. G-matrix visualization
    ax3 = fig.add_subplot(gs[0, 2])
    im = ax3.imshow(G_matrix, cmap="viridis")
    plt.colorbar(im, ax=ax3, shrink=0.8)
    ax3.set_xlabel("Trait")
    ax3.set_ylabel("Trait")
    ax3.set_title("Additive Genetic Variance-Covariance (G)")
    ax3.grid(False)

    # Add text annotations
    for i in range(n_traits):
        for j in range(n_traits):
            ax3.text(
                j,
                i,
                f"{G_matrix[i, j]:.3f}",
                ha="center",
                va="center",
                color="w",
                fontsize=8,
            )

    # 4. Response to selection
    ax4 = fig.add_subplot(gs[1, 0])
    generations = np.arange(11)

    # Predict response to selection
    beta = linear_gradients  # Selection gradients
    G = G_matrix  # Genetic variance-covariance

    # Response vector R = G * beta
    R = np.dot(G, beta)

    # Simulate evolution
    current_phenotype = np.mean(phenotypes, axis=0)
    phenotype_trajectory = [current_phenotype.copy()]

    for gen in generations[1:]:
        new_phenotype = current_phenotype + R
        phenotype_trajectory.append(new_phenotype.copy())
        current_phenotype = new_phenotype

    phenotype_trajectory = np.array(phenotype_trajectory)

    for i in range(n_traits):
        ax4.plot(
            generations,
            phenotype_trajectory[:, i],
            linewidth=2,
            marker="o",
            label=f"Trait {i + 1}",
        )

    ax4.set_xlabel("Generation")
    ax4.set_ylabel("Mean Phenotype")
    ax4.set_title("Predicted Response to Selection")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. Quadratic selection surfaces
    ax5 = fig.add_subplot(gs[1, 1])
    if n_traits >= 2:
        # Create grid for two traits
        x1_range = np.linspace(0.3, 0.7, 20)
        x2_range = np.linspace(0.3, 0.7, 20)
        X1, X2 = np.meshgrid(x1_range, x2_range)

        # Quadratic fitness surface (for 2 traits, we have 6 coefficients: linear, quadratic, cross)
        if len(quadratic_gradients) >= 6:
            fitness_surface = (
                1.0
                + quadratic_gradients[0] * X1
                + quadratic_gradients[1] * X2
                + quadratic_gradients[3] * X1**2
                + quadratic_gradients[4] * X1 * X2
                + quadratic_gradients[5] * X2**2
            )
        else:
            # For 3 traits, we only visualize the first 2
            fitness_surface = (
                1.0 + quadratic_gradients[0] * X1 + quadratic_gradients[1] * X2
            )

        contour = ax5.contourf(X1, X2, fitness_surface, levels=15, cmap="viridis")
        plt.colorbar(contour, ax=ax5, shrink=0.8)
        ax5.set_xlabel("Trait 1")
        ax5.set_ylabel("Trait 2")
        ax5.set_title("Quadratic Selection Surface")
        ax5.grid(True, alpha=0.3)

    # 6. Summary statistics
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")

    summary_text = f"""
    LANDE-ARNOLD ANALYSIS

    Linear Gradients (β):
    {linear_gradients}

    Quadratic Gradients (γ):
    {quadratic_gradients[:3]}...

    G-matrix Eigenvalues:
    {np.linalg.eigvals(G_matrix)}

    Response Vector (R):
    {R}

    Key Insight:
    Δz = Gβ (multivariate breeder's equation)
    """

    ax6.text(
        0.05,
        0.95,
        summary_text,
        transform=ax6.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightcoral", "alpha": 0.8},
    )

    plt.suptitle("Lande-Arnold Quantitative Genetics", fontsize=16, fontweight="bold")

    return fig


def create_nucleotide_models_visualization() -> plt.Figure:
    """Create comprehensive nucleotide substitution models visualization.

    Returns:
        Matplotlib figure object
    """
    from population.natural_kinds import nucleotide_substitution_rate

    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.35,
        wspace=0.3,
        left=0.06,
        right=0.97,
        bottom=0.07,
        top=0.9,
    )

    # Test sequences
    sequences = [
        "ATCGATCGATCG",  # Reference
        "ATCGATCGATCA",  # One difference
        "ATCGATCGATCT",  # Two differences
        "ATCGATCGATTG",  # Three differences
        "ATCGATCGATGG",  # Four differences
        "ATCGATCGAGGG",  # Five differences
    ]

    reference = sequences[0]
    distances = {"jc69": [], "k2p": []}
    differences = []

    # Calculate distances
    for seq in sequences[1:]:
        diff = sum(a != b for a, b in zip(reference, seq))
        differences.append(diff)

        distances["jc69"].append(nucleotide_substitution_rate(reference, seq, "jc69"))
        distances["k2p"].append(nucleotide_substitution_rate(reference, seq, "k2p"))

    # 1. Sequence differences
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.bar(
        range(len(sequences) - 1),
        differences,
        color="lightcoral",
        alpha=0.7,
        edgecolor="black",
    )
    ax1.set_xlabel("Sequence Pair")
    ax1.set_ylabel("Number of Differences")
    ax1.set_title("Sequence Differences")
    ax1.grid(True, alpha=0.3)

    # Add reference sequence
    ax1.text(
        0.02,
        0.98,
        f"Reference:\n{reference}",
        transform=ax1.transAxes,
        fontsize=8,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.8},
    )

    # 2. Distance comparison across models
    ax2 = fig.add_subplot(gs[0, 1])
    x = np.arange(len(sequences) - 1)
    width = 0.25

    ax2.bar(x - width, distances["jc69"], width, label="JC69", alpha=0.7, color="blue")
    ax2.bar(x, distances["k2p"], width, label="K2P", alpha=0.7, color="red")

    ax2.set_xlabel("Sequence Pair")
    ax2.set_ylabel("Genetic Distance")
    ax2.set_title("Nucleotide Substitution Models")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Distance vs differences
    ax3 = fig.add_subplot(gs[0, 2])
    for model, color in [("jc69", "blue"), ("k2p", "red")]:
        ax3.scatter(
            differences, distances[model], alpha=0.7, c=color, s=50, label=model.upper()
        )

    ax3.set_xlabel("Number of Differences")
    ax3.set_ylabel("Genetic Distance")
    ax3.set_title("Distance vs. Differences")
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Add regression lines
    for model, color in [("jc69", "blue"), ("k2p", "red")]:
        slope, intercept = np.polyfit(differences, distances[model], 1)
        x_range = np.linspace(0, max(differences), 100)
        ax3.plot(x_range, slope * x_range + intercept, "--", color=color, alpha=0.7)

    # 4. Model comparison matrix
    ax4 = fig.add_subplot(gs[1, 0])
    models = ["JC69", "K2P"]
    n_models = len(models)

    # Calculate average distances for each model
    avg_distances = [np.mean(distances[model.lower()]) for model in models]

    # Create comparison matrix (differences in distances)
    comparison_matrix = np.zeros((n_models, n_models))
    for i in range(n_models):
        for j in range(n_models):
            comparison_matrix[i, j] = avg_distances[i] - avg_distances[j]

    im = ax4.imshow(comparison_matrix, cmap="RdBu_r", vmin=-0.1, vmax=0.1)
    plt.colorbar(im, ax=ax4, shrink=0.8)

    ax4.set_xticks(range(n_models))
    ax4.set_yticks(range(n_models))
    ax4.set_xticklabels(models)
    ax4.set_yticklabels(models)
    ax4.set_title("Model Distance Differences")

    # 5. Substitution type analysis
    ax5 = fig.add_subplot(gs[1, 1])
    transitions = []
    transversions = []

    for seq in sequences[1:]:
        purines = set("AG")
        pyrimidines = set("CT")
        trans = 0
        transv = 0

        for a, b in zip(reference, seq):
            if a != b:
                if (a in purines and b in purines) or (
                    a in pyrimidines and b in pyrimidines
                ):
                    trans += 1
                else:
                    transv += 1

        transitions.append(trans)
        transversions.append(transv)

    ax5.bar(
        range(len(sequences) - 1),
        transitions,
        alpha=0.7,
        color="blue",
        label="Transitions",
    )
    ax5.bar(
        range(len(sequences) - 1),
        transversions,
        alpha=0.7,
        color="red",
        bottom=transitions,
        label="Transversions",
    )
    ax5.set_xlabel("Sequence Pair")
    ax5.set_ylabel("Number of Substitutions")
    ax5.set_title("Transition vs. Transversion")
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. Model formulas and summary
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")

    summary_text = f"""
    NUCLEOTIDE SUBSTITUTION MODELS

    Jukes-Cantor (1969):
    d = -¾ ln(1 - 4p/3)

    Kimura 2-Parameter:
    d = ½ ln(1/(1-2P-Q)) + ¼ ln(1/(1-2Q))

    Key Parameters:
    p = proportion of differences
    P = transition differences
    Q = transversion differences

    Reference: {reference}
    """

    ax6.text(
        0.05,
        0.95,
        summary_text,
        transform=ax6.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightcyan", "alpha": 0.8},
    )

    plt.suptitle(
        "Nucleotide Substitution Models Analysis", fontsize=16, fontweight="bold"
    )

    return fig


def create_advanced_algorithms_visualization() -> plt.Figure:
    """Create comprehensive advanced evolutionary algorithms visualization.

    Returns:
        Matplotlib figure object
    """
    from population.natural_kinds import (
        cma_es_optimization,
        differential_evolution_optimization,
        memetic_algorithm_optimization,
    )

    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        hspace=0.35,
        wspace=0.3,
        left=0.06,
        right=0.97,
        bottom=0.07,
        top=0.9,
    )

    # Optimization problem
    def rosenbrock(x):
        return -np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)

    np.random.seed(42)
    initial_pop = np.random.uniform(-2, 2, (15, 5))

    # Run algorithms
    algorithms = {}
    colors = ["blue", "red", "green"]

    # Memetic Algorithm
    print("Running Memetic Algorithm...")
    ma_results = memetic_algorithm_optimization(
        initial_pop, rosenbrock, generations=25, mutation_rate=0.1, local_search_freq=3
    )
    algorithms["Memetic"] = ma_results

    # Differential Evolution
    print("Running Differential Evolution...")
    de_results = differential_evolution_optimization(
        initial_pop, rosenbrock, generations=25, mutation_factor=0.8, crossover_rate=0.9
    )
    algorithms["DE"] = de_results

    # CMA-ES
    print("Running CMA-ES...")
    cma_results = cma_es_optimization(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        rosenbrock,
        generations=25,
        population_size=10,
        sigma=0.5,
    )
    algorithms["CMA-ES"] = cma_results

    # 1. Convergence comparison
    ax1 = fig.add_subplot(gs[0, 0])
    for i, (name, results) in enumerate(algorithms.items()):
        ax1.plot(
            results["generations"],
            results["best_fitness_history"],
            color=colors[i],
            linewidth=2,
            label=name,
        )
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Best Fitness")
    ax1.set_title("Algorithm Convergence")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Final performance comparison
    ax2 = fig.add_subplot(gs[0, 1])
    final_scores = [
        results["best_fitness_history"][-1] for results in algorithms.values()
    ]
    algorithm_names = list(algorithms.keys())

    bars = ax2.bar(
        range(len(algorithm_names)),
        final_scores,
        color=colors[: len(algorithm_names)],
        alpha=0.7,
    )
    ax2.set_xlabel("Algorithm")
    ax2.set_ylabel("Final Best Fitness")
    ax2.set_title("Final Performance")
    ax2.set_xticks(range(len(algorithm_names)))
    ax2.set_xticklabels(algorithm_names)
    ax2.grid(True, alpha=0.3)

    # Add value labels
    for bar, score in zip(bars, final_scores):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.001,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 3. Improvement rates
    ax3 = fig.add_subplot(gs[0, 2])
    improvement_rates = []
    for results in algorithms.values():
        initial = results["best_fitness_history"][0]
        final = results["best_fitness_history"][-1]
        rate = (final - initial) / len(results["generations"])
        improvement_rates.append(rate)

    ax3.bar(
        range(len(algorithm_names)),
        improvement_rates,
        color=colors[: len(algorithm_names)],
        alpha=0.7,
    )
    ax3.set_xlabel("Algorithm")
    ax3.set_ylabel("Avg. Improvement/Generation")
    ax3.set_title("Improvement Rate")
    ax3.set_xticks(range(len(algorithm_names)))
    ax3.set_xticklabels(algorithm_names)
    ax3.grid(True, alpha=0.3)

    # 4. Algorithm characteristics
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.axis("off")

    characteristics = {
        "Memetic": [
            "Hybrid EA + Local Search",
            "Global + Local Optimization",
            "High Accuracy",
        ],
        "DE": ["Mutation-based", "Good for Continuous Spaces", "Fast Convergence"],
        "CMA-ES": [
            "Covariance Matrix Adaptation",
            "Self-adapting Step Size",
            "Robust Optimization",
        ],
    }

    char_text = "ALGORITHM CHARACTERISTICS\n\n"
    for alg, chars in characteristics.items():
        char_text += f"{alg}:\n"
        for char in chars:
            char_text += f"  • {char}\n"
        char_text += "\n"

    ax4.text(
        0.05,
        0.95,
        char_text,
        transform=ax4.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.8},
    )

    # 5. Performance statistics
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis("off")

    stats_text = f"""
    PERFORMANCE STATISTICS

    Best Algorithm: {algorithm_names[np.argmax(final_scores)]}
    Worst Algorithm: {algorithm_names[np.argmin(final_scores)]}

    Fitness Range:
    Min: {min(final_scores):.4f}
    Max: {max(final_scores):.4f}
    Mean: {np.mean(final_scores):.4f}

    Most Consistent: {algorithm_names[np.argmax([np.std(results["best_fitness_history"][-10:]) for results in algorithms.values()])]}
    """

    ax5.text(
        0.05,
        0.95,
        stats_text,
        transform=ax5.transAxes,
        fontsize=10,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightpink", "alpha": 0.8},
    )

    # 6. Algorithm workflow
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")

    workflow_text = """
    ALGORITHM WORKFLOW

    1. Initialize Population
       ↓
    2. Evaluate Fitness
       ↓
    3. Selection
       ↓
    4. Variation (Crossover/Mutation)
       ↓
    5. Local Search (Memetic only)
       ↓
    6. Update Population
       ↓
    7. Check Termination
       ↙         ↘
      No         Yes
       ↓         ↓
    Continue    Return Best Solution
    """

    ax6.text(
        0.05,
        0.95,
        workflow_text,
        transform=ax6.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": "lightgray", "alpha": 0.8},
    )

    plt.suptitle(
        "Advanced Evolutionary Computation Methods", fontsize=16, fontweight="bold"
    )

    return fig


def create_graphical_abstract_kin_selection() -> plt.Figure:
    """Create graphical abstract for kin selection domain.

    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create a concept diagram
    ax.axis("off")

    # Main title
    ax.text(
        0.5,
        0.95,
        "KIN SELECTION & HAMILTON'S RULE",
        fontsize=16,
        fontweight="bold",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    # Hamilton's rule equation
    ax.text(
        0.5,
        0.85,
        "Br > C",
        fontsize=24,
        fontweight="bold",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    # Components
    ax.text(
        0.3,
        0.7,
        "Direct Cost\n(C)",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightcoral", "alpha": 0.7},
    )
    ax.text(
        0.7,
        0.7,
        "Indirect Benefit\n(Br)",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightblue", "alpha": 0.7},
    )

    # Arrow showing relationship
    ax.annotate(
        "",
        xy=(0.5, 0.75),
        xytext=(0.3, 0.7),
        arrowprops={"arrowstyle": "->", "linewidth": 2, "color": "red"},
        transform=ax.transAxes,
    )
    ax.text(
        0.4,
        0.72,
        "Cost to donor",
        fontsize=10,
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    ax.annotate(
        "",
        xy=(0.5, 0.75),
        xytext=(0.7, 0.7),
        arrowprops={"arrowstyle": "->", "linewidth": 2, "color": "blue"},
        transform=ax.transAxes,
    )
    ax.text(
        0.6,
        0.72,
        "Benefit to recipient",
        fontsize=10,
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    # Relatedness
    ax.text(
        0.5,
        0.6,
        "Relatedness (r)",
        fontsize=14,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "circle", "facecolor": "lightgreen", "alpha": 0.7},
    )

    # Inclusive fitness
    ax.text(
        0.5,
        0.4,
        "Inclusive Fitness = Direct + Indirect",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.7},
    )

    # Key insight
    ax.text(
        0.5,
        0.2,
        "Altruism evolves when indirect benefits\nexceed direct costs to relatives",
        fontsize=11,
        ha="center",
        va="center",
        transform=ax.transAxes,
        style="italic",
        alpha=0.8,
    )

    # Citation
    ax.text(
        0.5,
        0.05,
        "Hamilton, W.D. (1964). The genetical evolution of social behaviour. I, II.",
        fontsize=8,
        ha="center",
        va="center",
        transform=ax.transAxes,
        alpha=0.6,
    )

    return fig


def create_graphical_abstract_price_equation() -> plt.Figure:
    """Create graphical abstract for Price equation domain.

    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis("off")

    # Main title
    ax.text(
        0.5,
        0.95,
        "PRICE EQUATION",
        fontsize=16,
        fontweight="bold",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    # The equation
    ax.text(
        0.5,
        0.85,
        "Δz = Cov(w, z) + E[w Δz]",
        fontsize=20,
        fontweight="bold",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    # Components
    ax.text(
        0.25,
        0.7,
        "Total\nEvolutionary\nChange\n(Δz)",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightblue", "alpha": 0.7},
    )

    ax.text(
        0.75,
        0.7,
        "Selection\nComponent\nCov(w, z)",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightcoral", "alpha": 0.7},
    )

    ax.text(
        0.5,
        0.55,
        "Transmission\nComponent\nE[w Δz]",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightgreen", "alpha": 0.7},
    )

    # Arrows
    ax.annotate(
        "",
        xy=(0.5, 0.82),
        xytext=(0.25, 0.7),
        arrowprops={"arrowstyle": "->", "linewidth": 2, "color": "blue"},
        transform=ax.transAxes,
    )
    ax.text(
        0.375,
        0.76,
        "Equals",
        fontsize=10,
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    ax.annotate(
        "",
        xy=(0.5, 0.65),
        xytext=(0.75, 0.7),
        arrowprops={"arrowstyle": "->", "linewidth": 2, "color": "red"},
        transform=ax.transAxes,
    )
    ax.text(
        0.625, 0.68, "+", fontsize=14, ha="center", va="center", transform=ax.transAxes
    )

    ax.annotate(
        "",
        xy=(0.5, 0.65),
        xytext=(0.5, 0.55),
        arrowprops={"arrowstyle": "->", "linewidth": 2, "color": "green"},
        transform=ax.transAxes,
    )

    # Key insight
    ax.text(
        0.5,
        0.35,
        "Evolution decomposes into selection and transmission components",
        fontsize=11,
        ha="center",
        va="center",
        transform=ax.transAxes,
        style="italic",
        alpha=0.8,
    )

    # Variables explanation
    ax.text(
        0.5,
        0.2,
        "z = trait value, w = fitness\nΔz = change in trait value\nCov = covariance",
        fontsize=10,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.7},
    )

    # Citation
    ax.text(
        0.5,
        0.05,
        "Price, G.R. (1970). Selection and covariance. Nature.",
        fontsize=8,
        ha="center",
        va="center",
        transform=ax.transAxes,
        alpha=0.6,
    )

    return fig


def create_graphical_abstract_lande_arnold() -> plt.Figure:
    """Create graphical abstract for Lande-Arnold quantitative genetics.

    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis("off")

    # Main title
    ax.text(
        0.5,
        0.95,
        "LANDE-ARNOLD QUANTITATIVE GENETICS",
        fontsize=16,
        fontweight="bold",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    # The equation
    ax.text(
        0.5,
        0.85,
        "Δz = Gβ",
        fontsize=20,
        fontweight="bold",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    # Components
    ax.text(
        0.2,
        0.7,
        "Response to\nSelection\n(Δz)",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightblue", "alpha": 0.7},
    )

    ax.text(
        0.5,
        0.7,
        "Genetic\nVariance-\nCovariance\n(G)",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightgreen", "alpha": 0.7},
    )

    ax.text(
        0.8,
        0.7,
        "Selection\nGradients\n(β)",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightcoral", "alpha": 0.7},
    )

    # Arrows
    ax.annotate(
        "",
        xy=(0.35, 0.82),
        xytext=(0.2, 0.7),
        arrowprops={"arrowstyle": "->", "linewidth": 2, "color": "blue"},
        transform=ax.transAxes,
    )
    ax.text(
        0.275, 0.76, "=", fontsize=14, ha="center", va="center", transform=ax.transAxes
    )

    ax.annotate(
        "",
        xy=(0.65, 0.82),
        xytext=(0.5, 0.7),
        arrowprops={"arrowstyle": "->", "linewidth": 2, "color": "green"},
        transform=ax.transAxes,
    )
    ax.text(
        0.575, 0.76, "×", fontsize=14, ha="center", va="center", transform=ax.transAxes
    )

    ax.annotate(
        "",
        xy=(0.7, 0.82),
        xytext=(0.8, 0.7),
        arrowprops={"arrowstyle": "->", "linewidth": 2, "color": "red"},
        transform=ax.transAxes,
    )

    # Key insight
    ax.text(
        0.5,
        0.5,
        "Multivariate response to selection depends on\ngenetic variances and selection gradients",
        fontsize=11,
        ha="center",
        va="center",
        transform=ax.transAxes,
        style="italic",
        alpha=0.8,
    )

    # Variables explanation
    ax.text(
        0.5,
        0.35,
        "Δz = change in trait means\nG = additive genetic variance-covariance\nβ = selection gradients",
        fontsize=10,
        ha="center",
        va="center",
        transform=ax.transAxes,
        bbox={"boxstyle": "round", "facecolor": "lightyellow", "alpha": 0.7},
    )

    # Citation
    ax.text(
        0.5,
        0.15,
        "Lande, R. & Arnold, S.J. (1983). The measurement of selection on correlated characters.",
        fontsize=8,
        ha="center",
        va="center",
        transform=ax.transAxes,
        alpha=0.6,
    )

    return fig


def create_domain_overview_visualization() -> plt.Figure:
    """Create overview visualization showing all classical evolutionary domains.

    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.axis("off")

    # Main title
    ax.text(
        0.5,
        0.95,
        "CLASSICAL EVOLUTIONARY & QUANTITATIVE GENETICS",
        fontsize=16,
        fontweight="bold",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )

    # Domain boxes
    domains = [
        ("Kin Selection\n& Hamilton's Rule", 0.2, 0.75, "lightblue"),
        ("Group/Multilevel\nSelection", 0.8, 0.75, "lightcoral"),
        ("Price Equation\nDecomposition", 0.2, 0.5, "lightgreen"),
        ("Lande-Arnold\nQuantitative Genetics", 0.8, 0.5, "lightyellow"),
        ("Nucleotide\nSubstitution Models", 0.2, 0.25, "lightpink"),
        ("Advanced Evolutionary\nComputation", 0.8, 0.25, "lightcyan"),
    ]

    for name, x, y, color in domains:
        ax.text(
            x,
            y,
            name,
            fontsize=11,
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.5", "facecolor": color, "alpha": 0.8},
        )

    # Connecting lines
    ax.annotate(
        "",
        xy=(0.5, 0.82),
        xytext=(0.2, 0.75),
        arrowprops={"arrowstyle": "-", "linewidth": 1, "color": "gray"},
        transform=ax.transAxes,
    )
    ax.annotate(
        "",
        xy=(0.5, 0.82),
        xytext=(0.8, 0.75),
        arrowprops={"arrowstyle": "-", "linewidth": 1, "color": "gray"},
        transform=ax.transAxes,
    )

    # Central concept
    ax.text(
        0.5,
        0.82,
        "EVOLUTIONARY\nSYNTHESIS",
        fontsize=12,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontweight="bold",
        bbox={"boxstyle": "circle", "facecolor": "gold", "alpha": 0.8},
    )

    # Key insights
    insights = [
        "Social behavior evolves through inclusive fitness",
        "Selection operates at multiple levels",
        "Evolution decomposes into selection + transmission",
        "Multivariate selection on genetic variance-covariance",
        "Molecular evolution through substitution models",
        "Advanced algorithms for optimization problems",
    ]

    for i, insight in enumerate(insights):
        y_pos = 0.15 - i * 0.02
        ax.text(
            0.02,
            y_pos,
            f"• {insight}",
            fontsize=9,
            transform=ax.transAxes,
            alpha=0.8,
            style="italic",
        )

    # Footer
    ax.text(
        0.5,
        0.02,
        "Comprehensive Framework for Classical Evolutionary Biology",
        fontsize=10,
        ha="center",
        va="center",
        transform=ax.transAxes,
        style="italic",
        alpha=0.7,
    )

    return fig


def save_visualization(
    fig: plt.Figure, filename: str, output_dir: str | None = None
) -> str:
    """Save visualization figure to file.

    Args:
        fig: Matplotlib figure object
        filename: Output filename
        output_dir: Output directory path

    Returns:
        Full path to saved file
    """
    import os

    # Determine canonical figure directory when not provided
    if output_dir is None:
        try:
            # Prefer centralized paths from scripts.paths if available
            from scripts.paths import get_figure_dir

            output_dir = get_figure_dir()
        except Exception:  # noqa: BLE001 - path fallback
            try:
                from paths import get_figure_dir

                output_dir = get_figure_dir()
            except Exception:  # noqa: BLE001 - path fallback
                output_dir = os.path.join(
                    os.path.dirname(__file__), "..", "output", "figures"
                )

    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, filename)
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return filepath


def demonstrate_all_visualizations(output_dir: str | None = None) -> list[str]:
    """Save only FEP evolution-specific visualizations.

    The project is focused on FEP evolution — remove generic demo visualizations
    and only expose the functions that are actively used by the manuscript
    pipeline (e.g., kin selection, price equation, lande-arnold, and the FEP
    evolutionary simulation outputs are generated by scripts/). This function
    saves the domain overview and graphical abstracts relevant to the FEP
    manuscript.
    """
    saved_files = []
    print("Generating focused FEP evolution visualizations...")

    # Save only the domain overview and graphical abstracts
    fig_domain = create_domain_overview_visualization()
    path_domain = save_visualization(
        fig_domain, "classical_domain_overview.png", output_dir
    )
    saved_files.append(path_domain)

    fig_kin = create_graphical_abstract_kin_selection()
    path_kin = save_visualization(
        fig_kin, "classical_kin_selection_abstract.png", output_dir
    )
    saved_files.append(path_kin)

    fig_price = create_graphical_abstract_price_equation()
    path_price = save_visualization(
        fig_price, "classical_price_equation_abstract.png", output_dir
    )
    saved_files.append(path_price)

    fig_lande = create_graphical_abstract_lande_arnold()
    path_lande = save_visualization(
        fig_lande, "classical_lande_arnold_abstract.png", output_dir
    )
    saved_files.append(path_lande)

    print(f"✅ Generated {len(saved_files)} visualization files:")
    for path in saved_files:
        print(f"   - {os.path.basename(path)}")

    return saved_files
