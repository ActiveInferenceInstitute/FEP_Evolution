import numpy as np

from variational.renormalization import (
    BlockAveragingRG,
    information_preserving_coarse_grain,
    project_to_relevant_observables,
)


def test_block_averaging_basic():
    traj = np.array([[0.0], [1.0], [2.0], [3.0]])  # shape (4,1)
    rg = BlockAveragingRG(window_size=2)
    coarse = rg.coarse_grain(traj)
    # Two blocks: mean([0,1])=0.5, mean([2,3])=2.5
    assert coarse.shape == (2, 1)
    assert np.allclose(coarse[:, 0], np.array([0.5, 2.5]))


def test_block_averaging_uneven_window():
    traj = np.array([[0.0], [1.0], [2.0]])  # 3 time points, ws=2 -> 2 blocks
    rg = BlockAveragingRG(window_size=2)
    coarse = rg.coarse_grain(traj)
    assert coarse.shape == (2, 1)
    assert np.allclose(coarse[0, 0], 0.5)
    assert np.allclose(coarse[1, 0], 2.0)


def test_project_to_relevant_observables_shape_and_components():
    t1 = np.array([[1.0, 0.0], [0.5, 0.5]])
    t2 = np.array([[0.0, 1.0], [0.2, 0.8]])
    projected, components = project_to_relevant_observables([t1, t2], n_components=1)
    # projected stacked shape = (total_time, n_components)
    assert projected.shape[1] == 1
    assert components.shape[0] == 1


def test_information_preserving_coarse_grain_end_to_end():
    # simple 1D trajectory with clear block means
    traj = np.array([[0.0], [2.0], [4.0], [6.0]])
    projected, comps = information_preserving_coarse_grain(
        traj, window_size=2, n_components=1
    )
    # projected should have two rows (two blocks) and 1 column
    assert projected.shape == (2, 1)
    assert comps.shape[0] == 1
