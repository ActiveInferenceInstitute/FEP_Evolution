"""Typed extraction boundary and an explicitly declared B-axis admission case."""

from pathlib import Path
from typing import Final, Protocol, runtime_checkable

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


CANONICAL_B_ORDER: Final = ["next_state", "previous_state", "action"]


def admitted_canonical_transition(
    matrix: FloatArray,
    declared: JsonValue,
    explicit: JsonValue,
    expected_shape: tuple[int, int, int],
) -> bool:
    """Admit an undetected B only under an explicit canonical axis declaration.

    GNN v6 keeps the declared order in ``matrix_provenance['B']`` and leaves
    ``detected_order`` empty when the values fit more than one layout, as they
    do for any doubly-stochastic transition. The authored declaration, not a
    guessed axis, then settles the order, so extraction admits the tensor when
    the model says ``next_state_previous_state_action`` and the extracted shape
    agrees. An absent, contradictory or other-order declaration is rejected,
    and a symmetric tensor with no declaration never passes.
    """
    return (
        explicit is True
        and declared == CANONICAL_B_ORDER
        and matrix.ndim == 3
        and matrix.shape == expected_shape
    )
