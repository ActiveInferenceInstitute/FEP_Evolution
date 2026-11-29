"""Tests for phylogenetic.evolutionary_processes module."""

import numpy as np
import pytest

from phylogenetic.evolutionary_processes import (
    bayesian_model_selection,
    evolutionary_learning,
    phylogenetic_inference,
    simulate_phylogenetic_radiation,
    trajectory_distance,
)


def test_bayesian_model_selection_outputs():
    data = np.array([[0.5, 0.3], [0.6, 0.4]])

    def m1(x, p):
        return float(np.exp(-0.5 * np.sum((x - p) ** 2)))

    def m2(x, p):
        return float(np.exp(-np.sum((x - p) ** 2)))

    idx, posts, ev = bayesian_model_selection(data, [m1, m2])
    assert 0 <= idx < 2
    assert len(posts) == 2
    assert len(ev) == 2


def test_simulation_and_phylogenetic_utils():
    init = np.array([0.5, 0.3])
    res = simulate_phylogenetic_radiation(
        init, num_lineages=2, simulation_time=1.0, time_steps=5
    )
    assert "time" in res and "lineage_phenotypes" in res

    traj1 = np.array([[0.1, 0.2], [0.2, 0.3]])
    traj2 = np.array([[0.2, 0.1], [0.3, 0.2]])
    d = trajectory_distance(traj1, traj2)
    assert isinstance(d, float)

    tree = phylogenetic_inference([traj1, traj2], np.array([0, 1]))
    assert tree is not None


def test_radiation_forced_speciation_adds_one_lineage_per_step():
    # Given a speciation probability above one per step and no extinction
    result = simulate_phylogenetic_radiation(
        np.array([0.5, 0.3]),
        num_lineages=2,
        simulation_time=1.0,
        time_steps=6,
        speciation_rate=100.0,
        extinction_rate=0.0,
    )
    # Then every step adds exactly one finite daughter lineage
    snapshots = result["lineage_phenotypes"]
    assert [snapshot.shape[0] for snapshot in snapshots] == [2, 3, 4, 5, 6, 7]
    assert result["final_diversity"] == 7
    assert all(s.shape[1] == 2 and np.isfinite(s).all() for s in snapshots)


@pytest.mark.parametrize(
    ("phenotype", "options"),
    [
        (np.array([0.5]), {"num_lineages": -1}),
        (np.array([0.5]), {"time_steps": 0}),
        (np.array([0.5]), {"simulation_time": -1.0}),
        (np.array([[0.5]]), {}),
        (np.array([]), {}),
        (np.array([np.nan]), {}),
    ],
)
def test_radiation_rejects_invalid_inputs(phenotype, options):
    with pytest.raises(ValueError, match="must be"):
        simulate_phylogenetic_radiation(phenotype, **options)


def test_evolutionary_learning_without_iterations_returns_a_copy():
    params = np.array([0.1, 0.2])
    learned = evolutionary_learning(params, np.array([[0.5, 0.3]]), num_iterations=0)
    np.testing.assert_array_equal(learned, params)
    assert learned is not params


def test_evolutionary_learning_updates_without_mutating_input():
    params = np.array([0.1, 0.2])
    original = params.copy()
    data = np.array([[0.5, 0.3], [0.4, 0.2]])
    learned = evolutionary_learning(params, data, num_iterations=3)
    assert learned.shape == params.shape
    assert np.isfinite(learned).all()
    assert not np.array_equal(learned, original)
    np.testing.assert_array_equal(params, original)
