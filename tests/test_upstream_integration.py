"""Real upstream parsing/execution and source-admission negative controls."""

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from synthesis.active_inference import action_posterior
from synthesis.upstream import (
    UpstreamError,
    load_gnn_model,
    verify_gnn_parity,
    verify_source,
)

MODEL = Path(__file__).resolve().parents[1] / "models/evolution_agent.md"


@pytest.fixture
def gnn_root() -> Path:
    configured = os.environ.get("GNN_ROOT")
    if configured is None:
        pytest.fail(
            "Integration tests require GNN_ROOT and uv sync --extra integration"
        )
    return Path(configured)


@pytest.fixture
def source_fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "source"
    root.mkdir()
    owner = root / "owner.py"
    owner.write_text("VALUE = 7\n")
    commands = [
        ["init", "--quiet"],
        ["add", "owner.py"],
        [
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "fixture",
        ],
    ]
    for arguments in commands:
        subprocess.run(
            ["git", "-C", str(root), *arguments], check=True, capture_output=True
        )
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    manifest = tmp_path / "pins.json"
    manifest.write_text(
        json.dumps(
            {
                "fixture": {
                    "revision": revision,
                    "sha256": {"owner.py": sha256(owner.read_bytes()).hexdigest()},
                }
            }
        )
    )
    return root, manifest


def test_source_admitted_when_head_and_owner_match(
    source_fixture: tuple[Path, Path],
) -> None:
    # Given
    root, manifest = source_fixture
    # When
    receipt = verify_source(root, "fixture", manifest)
    # Then
    assert receipt.read_owner("owner.py") == b"VALUE = 7\n"


def test_modified_owner_rejected_even_when_head_matches(
    source_fixture: tuple[Path, Path],
) -> None:
    # Given
    root, manifest = source_fixture
    (root / "owner.py").write_text("VALUE = 8\n")
    # When / Then
    with pytest.raises(UpstreamError, match="SHA256 mismatch"):
        verify_source(root, "fixture", manifest)


def test_revision_mismatch_rejected(source_fixture: tuple[Path, Path]) -> None:
    # Given
    root, manifest = source_fixture
    pins = json.loads(manifest.read_text())
    pins["fixture"]["revision"] = "0" * 40
    manifest.write_text(json.dumps(pins))
    # When / Then
    with pytest.raises(UpstreamError, match="revision mismatch"):
        verify_source(root, "fixture", manifest)


def test_owner_changed_after_admission_is_rejected(
    source_fixture: tuple[Path, Path],
) -> None:
    # Given
    root, manifest = source_fixture
    receipt = verify_source(root, "fixture", manifest)
    (root / "owner.py").write_text("VALUE = 9\n")
    # When / Then
    with pytest.raises(UpstreamError, match="SHA256 mismatch"):
        receipt.read_owner("owner.py")


def test_unpinned_owner_is_rejected(source_fixture: tuple[Path, Path]) -> None:
    # Given
    root, manifest = source_fixture
    receipt = verify_source(root, "fixture", manifest)
    # When / Then
    with pytest.raises(UpstreamError, match="Unpinned"):
        receipt.read_owner("other.py")


def test_empty_owner_manifest_is_rejected(source_fixture: tuple[Path, Path]) -> None:
    # Given
    root, manifest = source_fixture
    pins = json.loads(manifest.read_text())
    pins["fixture"]["sha256"] = {}
    manifest.write_text(json.dumps(pins))
    # When / Then
    with pytest.raises(UpstreamError, match="No source owners"):
        verify_source(root, "fixture", manifest)


def test_missing_source_rejected(tmp_path: Path) -> None:
    # Given / When / Then
    with pytest.raises(UpstreamError, match="Missing upstream"):
        verify_source(tmp_path / "absent", "gnn")


@pytest.mark.integration
def test_authored_matrices_extracted_by_actual_gnn(gnn_root: Path) -> None:
    # Given / When
    model = load_gnn_model(MODEL, gnn_root)
    # Then
    np.testing.assert_allclose(model.A, [[0.9, 0.2], [0.1, 0.8]], rtol=0, atol=0)
    np.testing.assert_allclose(
        model.B[:, :, 1], [[0.2, 0.1], [0.8, 0.9]], rtol=0, atol=0
    )
    np.testing.assert_allclose(model.C, [1 / (1 + np.e), np.e / (1 + np.e)])
    np.testing.assert_allclose(model.D, [0.5, 0.5], rtol=0, atol=0)


@pytest.mark.integration
@pytest.mark.parametrize("matrix", list("ABCD"))
def test_missing_authored_matrix_rejected(
    gnn_root: Path, tmp_path: Path, matrix: str
) -> None:
    # Given
    path = tmp_path / "missing.md"
    path.write_text(
        "\n".join(
            line
            for line in MODEL.read_text().splitlines()
            if not line.startswith(f"{matrix} =")
        )
    )
    # When / Then
    with pytest.raises(UpstreamError, match=f"explicit {matrix}"):
        load_gnn_model(path, gnn_root)


@pytest.mark.integration
def test_ambiguous_transition_orientation_rejected(
    gnn_root: Path, tmp_path: Path
) -> None:
    # Given
    path = tmp_path / "ambiguous.md"
    # Invariant data still needs an explicit authored canonical axis declaration.
    path.write_text(
        MODEL.read_text()
        .replace(
            "B = [[[0.9, 0.2], [0.3, 0.1]], [[0.1, 0.8], [0.7, 0.9]]]",
            "B = [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]",
        )
        .replace(" # B[next_state,previous_state,action]", "")
    )
    # When / Then
    with pytest.raises(UpstreamError, match="Ambiguous"):
        load_gnn_model(path, gnn_root)


@pytest.mark.integration
def test_nonstochastic_authored_likelihood_rejected(
    gnn_root: Path, tmp_path: Path
) -> None:
    # Given
    path = tmp_path / "invalid.md"
    path.write_text(
        MODEL.read_text().replace(
            "A = [[0.9, 0.2], [0.1, 0.8]]", "A = [[0.9, 0.2], [0.5, 0.8]]"
        )
    )
    # When / Then
    with pytest.raises(Exception, match="GNN-E007") as caught:
        load_gnn_model(path, gnn_root)
    assert type(caught.value).__name__ == "GNNExtractionError"
    assert getattr(caught.value, "code", None) == "GNN-E007"


@pytest.mark.integration
def test_model_parameter_change_affects_action_selection(
    gnn_root: Path, tmp_path: Path
) -> None:
    # Given
    original = load_gnn_model(MODEL, gnn_root)
    path = tmp_path / "changed.md"
    path.write_text(MODEL.read_text().replace("C = [0.0, 1.0]", "C = [4.0, -4.0]"))
    # When
    changed = load_gnn_model(path, gnn_root)
    # Then
    assert np.argmax(action_posterior(original, original.D)) == 1
    assert np.argmax(action_posterior(changed, changed.D)) == 0


@pytest.mark.integration
def test_real_jax_posterior_and_action_scores_match(gnn_root: Path) -> None:
    # Given / When
    receipt = verify_gnn_parity(MODEL, gnn_root)
    # Then
    assert receipt.max_posterior_error < 1e-10
    assert receipt.max_action_score_error < 1e-10
    assert receipt.observations_checked == 2
    assert receipt.actions_checked == 2


@pytest.mark.integration
def test_extraction_does_not_import_heavy_pipeline(gnn_root: Path) -> None:
    # Given
    program = (
        "import sys; from synthesis.upstream import load_gnn_model; "
        "load_gnn_model(sys.argv[1],sys.argv[2]); "
        "assert not {'jax','pymdp','matplotlib','psutil'}.intersection(sys.modules); "
        "assert not any(n == 'gnn' or n.startswith('gnn.') for n in sys.modules)"
    )
    # When
    result = subprocess.run(
        [sys.executable, "-c", program, str(MODEL), str(gnn_root)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(MODEL.parent.parent / "src")},
        check=False,
    )
    # Then
    assert result.returncode == 0, result.stderr
