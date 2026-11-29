"""Audit controls and the separately authored native GNN model."""

import os
from pathlib import Path

import numpy as np
import pytest

from scripts.run_synthesis_audit import information_controls, main, run_audit
from synthesis.upstream import load_gnn_model, verify_gnn_parity


def test_audit_negative_controls_and_occupied_output(tmp_path):
    result = information_controls()
    assert result["mutation_counterexample"]["change"] == pytest.approx(-1 / 6)
    assert result["entropy_counterexample"]["entropy_change_nats"] > 0
    with pytest.raises(ValueError, match="new independent directory"):
        run_audit(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)


@pytest.mark.integration
def test_resource_context_model_is_parsed_and_executed_by_pinned_gnn():
    upstream = os.environ.get("GNN_ROOT")
    if not upstream:
        pytest.skip("GNN_ROOT is required for actual upstream execution")
    path = Path(__file__).resolve().parents[1] / "models/evolution_environment.md"
    model = load_gnn_model(path, upstream)
    assert model.A.shape == (3, 3) and model.B.shape == (3, 3, 2)
    np.testing.assert_allclose(model.A.sum(axis=0), 1)
    np.testing.assert_allclose(model.B.sum(axis=0), 1)
    result = verify_gnn_parity(path, upstream)
    assert result.observations_checked == 3 and result.actions_checked == 2
    assert max(result.max_posterior_error, result.max_action_score_error) < 1e-10


def test_audit_cli_uses_all_four_environment_roots(tmp_path, monkeypatch):
    expected = {}
    for variable, argument in (
        ("GNN_ROOT", "gnn_root"),
        ("FEP_FORMAL_ROOT", "formal_root"),
        ("COGNITIVE_ROOT", "cognitive_root"),
        ("ACTIVE_INFERENCE_ONTOLOGY_ROOT", "ontology_root"),
    ):
        path = tmp_path / argument
        monkeypatch.setenv(variable, str(path))
        expected[argument] = path
    observed = {}

    def capture(output, gnn_root, formal_root, cognitive_root, ontology_root):
        observed.update(
            output=output,
            gnn_root=gnn_root,
            formal_root=formal_root,
            cognitive_root=cognitive_root,
            ontology_root=ontology_root,
        )
        return {}

    monkeypatch.setattr("scripts.run_synthesis_audit.run_audit", capture)
    monkeypatch.setattr("sys.argv", ["audit", "--output-dir", str(tmp_path / "audit")])
    main()
    assert observed == {"output": tmp_path / "audit", **expected}
