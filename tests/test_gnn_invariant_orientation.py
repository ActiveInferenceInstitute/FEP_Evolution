"""A declared canonical axis order admits an otherwise ambiguous transition."""

import os
from pathlib import Path

import numpy as np
import pytest
from pydantic import JsonValue

from synthesis.gnn_orientation import admitted_canonical_transition
from synthesis.source_admission import UpstreamError
from synthesis.upstream import load_gnn_model

MODEL = Path(__file__).resolve().parents[1] / "models/phenotypic_switching.md"
CANONICAL_DECLARATION: JsonValue = ["next_state", "previous_state", "action"]
OTHER_DECLARATION: JsonValue = ["action", "next_state", "previous_state"]


def test_fully_invariant_authored_xor_tensor_executes_without_guessing_axes() -> None:
    model = load_gnn_model(MODEL, Path(os.environ["GNN_ROOT"]))
    np.testing.assert_array_equal(model.B[:, :, 0], np.eye(2))
    np.testing.assert_array_equal(model.B[:, :, 1], np.fliplr(np.eye(2)))


@pytest.mark.parametrize("declaration", ["", "# B[previous_state,next_state,action]"])
def test_missing_or_contradictory_authored_axis_declaration_is_rejected(
    tmp_path: Path, declaration: str
) -> None:
    path = tmp_path / "undeclared.md"
    _ = path.write_text(
        MODEL.read_text().replace("# B[next_state,previous_state,action]", declaration)
    )
    with pytest.raises(UpstreamError, match="orientation"):
        _ = load_gnn_model(path, Path(os.environ["GNN_ROOT"]))


def test_noninvariant_doubly_stochastic_tensor_is_admitted_by_its_declaration(
    tmp_path: Path,
) -> None:
    content = (
        MODEL.read_text()
        .replace("[2,1,", "[3,1,")
        .replace("[2,2,2,", "[3,3,3,")
        .replace("[2,2,", "[3,3,")
        .replace("[2,type=", "[3,type=")
    )
    content = content.replace(
        "A = [[0.9, 0.1], [0.1, 0.9]]",
        "A = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]",
    )
    content = content.replace(
        "B = [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]",
        "B = [[[1,0,0],[0,0,1],[0,1,0]], [[0,1,0],[1,0,0],[0,0,1]], [[0,0,1],[0,1,0],[1,0,0]]]",
    )
    content = content.replace("C = [1.0, 0.0]", "C = [1.0, 0.0, 0.0]").replace(
        "D = [0.5, 0.5]",
        "D = [0.3333333333333333, 0.3333333333333333, 0.3333333333333333]",
    )
    content = (
        content.replace("num_hidden_states: 2", "num_hidden_states: 3")
        .replace("num_obs: 2", "num_obs: 3")
        .replace("num_actions: 2", "num_actions: 3")
    )
    path = tmp_path / "ambiguous.md"
    _ = path.write_text(content)
    model = load_gnn_model(path, Path(os.environ["GNN_ROOT"]))
    np.testing.assert_array_equal(model.B[:, :, 0], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    np.testing.assert_array_equal(model.B[:, :, 1], [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_array_equal(model.B[:, :, 2], [[0, 1, 0], [0, 0, 1], [1, 0, 0]])


def test_other_declared_axis_order_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "other_order.md"
    _ = path.write_text(
        MODEL.read_text().replace(
            "# B[next_state,previous_state,action]",
            "# B[action,next_state,previous_state]",
        )
    )
    with pytest.raises(UpstreamError, match="orientation"):
        _ = load_gnn_model(path, Path(os.environ["GNN_ROOT"]))


def test_admission_requires_an_explicit_canonical_declaration_and_its_shape() -> None:
    matrix = np.stack((np.eye(2), np.fliplr(np.eye(2))), axis=2)
    assert admitted_canonical_transition(matrix, CANONICAL_DECLARATION, True, (2, 2, 2))
    assert not admitted_canonical_transition(matrix, None, False, (2, 2, 2))
    assert not admitted_canonical_transition(matrix, OTHER_DECLARATION, True, (2, 2, 2))
    assert not admitted_canonical_transition(
        matrix, CANONICAL_DECLARATION, True, (3, 3, 2)
    )
