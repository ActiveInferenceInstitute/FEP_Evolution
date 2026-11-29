"""Typed extraction boundary and an exact, orientation-invariant admission case."""

from itertools import permutations
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import JsonValue

from .probability import FloatArray


class ExtractedCategorical(Protocol):
    model_kind: str
    matrix_provenance: dict[str, dict[str, JsonValue]] | None
    B_matrix: list[list[list[float]]] | None
    num_observations: int
    num_states: int
    num_actions: int


class CanonicalCategorical(Protocol):
    A_matrix: list[list[float]] | None
    B_matrix: list[list[list[float]]] | None
    C_vector: list[float] | None
    D_vector: list[float] | None


@runtime_checkable
class CategoricalExtractor(Protocol):
    def extract_pomdp_from_file(
        self,
        path: Path,
        *,
        strict_validation: bool,
        strict_probabilities: bool,
        on_error: str,
        insert_default_c: bool,
    ) -> ExtractedCategorical | None: ...

    def canonicalize_pomdp(
        self, spec: ExtractedCategorical
    ) -> CanonicalCategorical: ...


def invariant_canonical_transition(
    matrix: FloatArray,
    declared: JsonValue,
    explicit: JsonValue,
    expected_shape: tuple[int, int, int],
) -> bool:
    """No guessed orientation: every possible interpretation must be identical.

    Numerical stochasticity cannot distinguish a fully symmetric XOR tensor's
    axes. Its authored canonical declaration still matters, and exact equality
    under every permutation ensures no alternate interpretation changes a byte.
    Doubly-stochastic tensors failing this condition retain the usual rejection.
    """
    return (
        explicit is True
        and declared == ["next_state", "previous_state", "action"]
        and matrix.shape == expected_shape
        and matrix.ndim == 3
        and all(
            np.array_equal(matrix, np.transpose(matrix, axes))
            for axes in permutations(range(3))
        )
    )
