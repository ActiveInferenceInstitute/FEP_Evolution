"""Legacy trajectory summaries, retained for API compatibility.

Block averaging and SVD here do not transform a dynamical generator, establish
closure, or guarantee information preservation. The historical RG names are
compatibility names only. Executable dynamical renormalization is provided by
``synthesis.renormalization`` and qualified in ``docs/research/methods/dynamical-renormalization.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np


class BlockAveragingRG:
    """Temporal block summary; the historical RG name implies no dynamical closure.

    The operator partitions a time series (trajectory) into contiguous
    windows of size `window_size` and reduces each window to a summary
    statistic (by default the arithmetic mean). This is a deterministic
    coarse-graining that reduces temporal resolution and can be applied to
    individual trajectories or lists of trajectories.

    Example:
        rg = BlockAveragingRG(window_size=5)
        coarse = rg.coarse_grain(traj)
    """

    def __init__(
        self,
        window_size: int = 2,
        reduce_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = int(window_size)
        self.reduce_fn = (
            reduce_fn if reduce_fn is not None else lambda x: np.mean(x, axis=0)
        )

    def coarse_grain(self, trajectory: np.ndarray) -> np.ndarray:
        """Coarse-grain a single trajectory by block averaging.

        Args:
            trajectory: Array with shape (T, D) where T is time and D is dimension.

        Returns:
            Coarse-grained trajectory of shape (T', D) where T' = ceil(T / window_size).
        """
        if trajectory.ndim != 2:
            raise ValueError("trajectory must be a 2D array with shape (T, D)")

        T, D = trajectory.shape
        ws = self.window_size
        n_blocks = (T + ws - 1) // ws

        out = np.zeros((n_blocks, D), dtype=trajectory.dtype)

        for b in range(n_blocks):
            start = b * ws
            end = min(start + ws, T)
            block = trajectory[start:end]
            out[b] = self.reduce_fn(block)

        return out


def project_to_relevant_observables(
    trajectories: Iterable[np.ndarray], n_components: int = 2, center: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Project stacked trajectory data to a low-dimensional subspace via PCA-like SVD.

    This function stacks (concatenates) trajectories along time, computes the
    top `n_components` left singular vectors (principal components) and
    returns a tuple (projected_data, components) where:

    - projected_data: array of shape (N, n_components) with the concatenated
      projection of all input trajectories;
    - components: array of shape (n_components, D) with the basis vectors.

    The function is intentionally small-dependency (uses numpy only) and
    deterministic given the same input.
    """
    trajs = list(trajectories)
    if len(trajs) == 0:
        return np.zeros((0, n_components)), np.zeros((n_components, 0))

    # Verify shapes and stack
    for t in trajs:
        if t.ndim != 2:
            raise ValueError("each trajectory must be a 2D array (T, D)")

    stacked = np.vstack(trajs)  # (N, D)

    if center:
        mean = np.mean(stacked, axis=0, keepdims=True)
        stacked_c = stacked - mean
    else:
        mean = np.zeros((1, stacked.shape[1]))
        stacked_c = stacked

    # Compute SVD
    _U, _S, Vt = np.linalg.svd(stacked_c, full_matrices=False)
    components = Vt[:n_components, :]

    # Project data
    projected = np.dot(stacked_c, components.T)

    return projected, components


def information_preserving_coarse_grain(
    trajectory: np.ndarray, window_size: int = 2, n_components: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy block summary and SVD projection, without an information guarantee.

    This composes `BlockAveragingRG` followed by `project_to_relevant_observables`.
    It returns the projected coarse-grained trajectory and the projection components.
    """
    rg = BlockAveragingRG(window_size=window_size)
    coarse = rg.coarse_grain(trajectory)
    projected, components = project_to_relevant_observables(
        [coarse], n_components=n_components
    )
    return projected, components
