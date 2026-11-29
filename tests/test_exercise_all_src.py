"""Exercise a broad set of src functions to improve coverage by calling
representative code paths with small synthetic inputs.
"""

import numpy as np

from fitness.phenotypic import (
    developmental_fitness,
    resource_competition_fitness,
    social_fitness,
)
from phylogenetic.evolutionary_processes import (
    compute_model_evidence,
    compute_parameter_gradients,
)
from population.natural_kinds import (
    NaturalKind,
    NaturalKindsEcosystem,
    cma_es_optimization,
    differential_evolution_optimization,
    memetic_algorithm_optimization,
    reinforcement_learning_evolutionary_algorithm,
    roulette_wheel_selection,
    simulate_natural_kinds_dynamics,
    tournament_selection,
)
from variational.path_integrals import (
    adaptive_fitness_path_integral,
    free_energy_gradient,
)


def test_resource_and_social_and_developmental():
    phenotype = np.array([0.2, 0.8])
    res_land = np.array([1.0, 0.5])
    r = resource_competition_fitness(phenotype, res_land)
    assert isinstance(r, float)

    social = social_fitness(phenotype, [np.array([0.1, 0.9])])
    assert isinstance(social, float)

    traj = np.array([[0.1, 0.2], [0.2, 0.25], [0.3, 0.35]])
    df = developmental_fitness(traj, np.array([0.1, 0.1]), np.array([0, 1, 2]))
    assert isinstance(df, float)


def test_variational_and_phylogenetic_helpers():
    path = np.array([[0.1, 0.2], [0.2, 0.3]])
    params = np.array([0.1, 0.2])
    t = np.array([0, 1])

    af = adaptive_fitness_path_integral(
        lambda p, gp: float(np.sum(p * gp)), path, params, t
    )
    assert isinstance(af, float)

    grad = free_energy_gradient(
        np.array([0.1, 0.2]), lambda p, gp: float(np.sum(p * gp)), params
    )
    assert grad.shape == (2,)

    # compute_model_evidence is Monte Carlo based; call with tiny input
    data = np.array([[0.1, 0.2]])

    def model(x, params):
        return float(np.exp(-0.5 * np.sum((x - params) ** 2)))

    ev = compute_model_evidence(data, model, num_samples=10)
    assert isinstance(ev, float)

    # parameter gradients (wrapper around compute_total_log_likelihood) - small inputs
    grads = compute_parameter_gradients(np.array([0.1, 0.2]), np.array([[0.2, 0.1]]))
    assert grads.shape == (2,)


def test_population_algorithms_and_visual_stubs():
    # Natural kinds
    k = NaturalKind("k", 10, np.array([0.2, 0.3]))
    k.update_size(0.1, {}, 0.5)
    k.update_phenotype(0.1, np.array([0.5, 0.5]))

    eco = NaturalKindsEcosystem()
    eco.add_kind(k)
    eco.set_interaction("k", "k", 0.0)
    t = np.linspace(0, 1, 5)
    eco.evolve_system(t, lambda name, time: 0.5)

    # Simulate dynamics (light-weight)
    res = simulate_natural_kinds_dynamics(num_kinds=2, time_steps=5)
    assert isinstance(res, dict)

    # Selection and optimization helpers
    pop = np.random.uniform(0, 1, (6, 2))
    fitness_vals = np.random.uniform(0, 1, 6)
    sel = tournament_selection(pop, fitness_vals, tournament_size=2)
    assert sel.shape == pop.shape

    rw = roulette_wheel_selection(pop, np.abs(fitness_vals))
    assert rw.shape == pop.shape

    def f(x):
        return -np.sum((x - 0.5) ** 2)

    ma = memetic_algorithm_optimization(pop, f, generations=5, local_search_freq=2)
    assert "best_fitness_history" in ma

    de = differential_evolution_optimization(pop, f, generations=5)
    assert "best_fitness_history" in de

    cma = cma_es_optimization(np.array([0.0, 0.0]), f, generations=5, population_size=6)
    assert "best_fitness_history" in cma

    rl = reinforcement_learning_evolutionary_algorithm(pop, f, generations=5)
    assert "best_fitness_history" in rl

    # Deprecated visualization functions moved to src.visualizations; nothing to assert here
