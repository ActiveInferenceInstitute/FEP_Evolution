"""Actual production execution and source-unavailability negative controls."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from synthesis.active_inference import CategoricalModel, action_posterior, score_action
from synthesis.gnn_runtime import model_identity, reset_session, runtime_receipt
from synthesis.planning import plan_actions
from synthesis.probability import ProbabilityError
from synthesis.upstream import UpstreamError, verify_source


def model() -> CategoricalModel:
    return CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.stack([np.eye(2), [[0.2, 0.2], [0.8, 0.8]]], axis=2),
        [0.2, 0.8],
        [0.5, 0.5],
    )


def test_production_records_models_and_actual_recursive_operations() -> None:
    # Given
    reset_session()
    first = model()
    second = CategoricalModel(first.A, first.B, [0.7, 0.3], first.D)
    # When
    first.infer(0)
    plan_actions(first, first.D, horizon=2)
    action_posterior(second, second.D, precision=0)
    # Then
    receipt = runtime_receipt()
    records = {r.model_sha256: r for r in receipt.models}
    assert records[model_identity(first)].posterior_calls == 5
    assert records[model_identity(first)].action_score_calls == 20
    assert records[model_identity(second)].action_score_calls == 4
    assert receipt.owner_sha256 and receipt.revision
    json.dumps(asdict(receipt))


def test_tiny_evidence_preserved_by_actual_gnn() -> None:
    # Given
    reset_session()
    m = CategoricalModel(
        [[1e-250, 2e-250], [1.0, 1.0]], np.eye(2)[:, :, None], [0.5, 0.5], [0.5, 0.5]
    )
    # When
    q, evidence = m.infer(0)
    # Then
    np.testing.assert_allclose(q, [1 / 3, 2 / 3], rtol=1e-13)
    assert evidence == pytest.approx(np.log(1.5e-250))
    assert runtime_receipt().models[0].posterior_calls == 1


def test_impossible_observation_does_not_produce_a_policy() -> None:
    # Given
    m = CategoricalModel(
        [[1.0, 1.0], [0.0, 0.0]], np.eye(2)[:, :, None], [0.5, 0.5], [0.5, 0.5]
    )
    # When / Then
    with pytest.raises(ProbabilityError, match="zero evidence"):
        m.infer(1)


@pytest.mark.parametrize("operation", ["m.infer(0)", "action_posterior(m,m.D)"])
def test_missing_source_stops_real_production_subprocess(
    tmp_path: Path, operation: str
) -> None:
    # Given
    program = (
        "from synthesis.active_inference import CategoricalModel,action_posterior; m=CategoricalModel([[1]],[[[1]]],[1],[1]); "
        + operation
    )
    # When
    result = subprocess.run(
        [sys.executable, "-c", program],
        check=False,
        env={
            **os.environ,
            "GNN_ROOT": str(tmp_path / "missing"),
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        capture_output=True,
        text=True,
    )
    # Then
    assert result.returncode != 0
    assert "Missing upstream source directory" in result.stderr


def test_modified_admitted_runner_stops_cached_execution(tmp_path: Path) -> None:
    # Given: copy pinned owners; git metadata is only read, never modified.
    original = Path(os.environ["GNN_ROOT"])
    source = verify_source(original, "gnn")
    (tmp_path / ".git").symlink_to(original / ".git", target_is_directory=True)
    for owner, _ in source.owners:
        destination = tmp_path / owner
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_owner(owner))
    reset_session(tmp_path)
    m = model()
    score_action(m, m.D, 0)
    owner = tmp_path / "src/gnn/execute/jax/semantic_runner.py"
    owner.write_bytes(
        owner.read_bytes() + b"\n# source changed after runtime admission\n"
    )
    # When / Then
    try:
        with pytest.raises(UpstreamError, match="SHA256 mismatch"):
            score_action(m, m.D, 0)
    finally:
        reset_session()


def test_gaussian_observation_uses_actual_gnn_conditioning() -> None:
    # Given
    from hashlib import sha256

    from synthesis.gnn_runtime import condition_loglikelihood

    reset_session()
    means = np.array([-1.0, 1.0])
    fingerprint = sha256(means.tobytes()).hexdigest()
    log_likelihood = -0.5 * (0.5 - means) ** 2 - 0.5 * np.log(2 * np.pi)
    # When
    posterior, evidence = condition_loglikelihood(
        np.array([0.5, 0.5]), log_likelihood, fingerprint
    )
    # Then
    np.testing.assert_allclose(posterior, [1 / (1 + np.e), np.e / (1 + np.e)])
    assert evidence == pytest.approx(np.log(np.mean(np.exp(log_likelihood))))
    assert runtime_receipt().models[0].posterior_calls == 1
    assert runtime_receipt().models[0].model_sha256 == fingerprint


@pytest.mark.parametrize("offset", [-1e308, 1e308])
def test_gnn_conditioning_preserves_prior_odds_at_extreme_log_scale(
    offset: float,
) -> None:
    from synthesis.gnn_runtime import condition_loglikelihood

    reset_session()
    prior = np.array([0.9, 0.1, 0.0])
    posterior, evidence = condition_loglikelihood(
        prior, np.array([offset, offset, 1e308]), "a" * 64
    )
    np.testing.assert_allclose(posterior, prior, atol=1e-15, rtol=0)
    assert evidence == offset
    assert runtime_receipt().models[0].posterior_calls == 1


@pytest.mark.parametrize(
    "prior,likelihood,fingerprint",
    [
        ([0.5, 0.5], [0.0], "0" * 64),
        ([0.5, 0.5], [np.inf, 0.0], "0" * 64),
        ([0.5, 0.5], [np.nan, 0.0], "0" * 64),
        ([0.5, 0.5], [-np.inf, -np.inf], "0" * 64),
        ([0.5, 0.5], [0.0, 0.0], "not-a-digest"),
    ],
)
def test_loglikelihood_boundary_rejects_invalid_input(
    prior, likelihood, fingerprint
) -> None:
    # Given
    from synthesis.gnn_runtime import condition_loglikelihood

    # When / Then
    with pytest.raises(ProbabilityError):
        condition_loglikelihood(np.array(prior), np.array(likelihood), fingerprint)
