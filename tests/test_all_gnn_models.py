"""Every canonical model must actually execute its declared observation semantics."""

import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from synthesis.dirichlet_model import DIRICHLET_MODEL
from synthesis.experiment_reference import REFERENCE_MODEL
from synthesis.gnn_audit import MODELS, audit_all_gnn_models
from synthesis.gnn_audit_comparator import POSTERIOR_CASES as COMPARATOR_POSTERIOR_CASES
from synthesis.gnn_audit_dirichlet import POSTERIOR_CASES as DIRICHLET_POSTERIOR_CASES
from synthesis.gnn_audit_export import export_gnn_audit
from synthesis.gnn_audit_filter import POSTERIOR_CASES as FILTER_POSTERIOR_CASES
from synthesis.gnn_audit_precision import POSTERIOR_CASES as PRECISION_POSTERIOR_CASES
from synthesis.gnn_audit_reference import POSTERIOR_CASES as REFERENCE_POSTERIOR_CASES
from synthesis.observation_sufficiency import MODEL, POSTERIOR_CASES
from synthesis.paired_exit_survey import MODEL as PAIRED_MODEL
from synthesis.paired_exit_survey import POSTERIOR_CASES as PAIRED_POSTERIOR_CASES
from synthesis.probability import FloatArray
from synthesis.rg_filter_model import FILTER_MODEL
from synthesis.source_admission import UpstreamError
from synthesis.switching_comparator import COMPARATOR_MODEL
from synthesis.synaptic_precision import PRECISION_MODEL


def test_every_authored_gnn_model_has_a_real_native_execution_audit(
    tmp_path: Path,
) -> None:
    result = audit_all_gnn_models()
    assert {record.report.path for record in result.models} == {
        path.name for path in MODELS.glob("*.md")
    }
    assert len(result.models) == len(list(MODELS.glob("*.md")))
    assert FILTER_MODEL in {record.report.path for record in result.models}
    assert "phenotypic_switching.md" in {record.report.path for record in result.models}
    for record in result.models:
        report = record.report
        assert (
            report.metadata.revision
            == result.report.source.revision
            == result.report.native.revision
        )
        assert len(report.metadata.model_sha256) == 64
        assert report.posterior_cases > 0
        assert report.execution.posterior_calls >= report.posterior_cases
        assert (
            max(
                report.normalization_error,
                report.posterior_error,
                report.evidence_error,
            )
            < 1e-10
        )
        assert report.smoke_probability_mass == pytest.approx(1)
        for _, array in record.arrays:
            assert not array.flags.writeable
        if report.path == "synaptic_sequence.md":
            assert (report.states, report.observations, report.authored_actions) == (
                5,
                20,
                0,
            )
            assert report.score_error is None
            assert report.execution.action_score_calls == 0
            assert report.execution.posterior_calls == 3
            assert "inapplicable" in report.boundary
            np.testing.assert_allclose(
                dict(record.arrays)["beliefs"],
                dict(record.arrays)["reference_beliefs"],
                atol=1e-10,
            )
        elif report.path == MODEL:
            assert report.metadata.model_kind == "discrete"
            assert (report.states, report.observations, report.authored_actions) == (
                4,
                6,
                0,
            )
            assert report.score_error is None
            assert report.execution.action_score_calls == 0
            assert report.execution.posterior_calls == POSTERIOR_CASES
            np.testing.assert_allclose(dict(record.arrays)["vfe_slack"], 0, atol=1e-14)
        elif report.path == PAIRED_MODEL:
            assert (report.states, report.observations, report.authored_actions) == (
                4,
                9,
                0,
            )
            assert report.score_error is None
            assert report.execution.action_score_calls == 0
            assert report.execution.posterior_calls == PAIRED_POSTERIOR_CASES
            arrays = dict(record.arrays)
            independent: FloatArray = np.take(arrays["evidence"], [0], axis=0)
            dependent: FloatArray = np.take(arrays["evidence"], [1], axis=0)
            np.testing.assert_allclose(independent, dependent)
            assert arrays["forecast"][0, 0, 1] != arrays["forecast"][1, 0, 1]
            np.testing.assert_allclose(arrays["vfe_slack"], 0, atol=1e-14)
        elif report.path == FILTER_MODEL:
            assert (report.states, report.observations, report.authored_actions) == (
                4,
                2,
                0,
            )
            assert report.score_error is None
            assert report.execution.action_score_calls == 0
            assert report.execution.posterior_calls == FILTER_POSTERIOR_CASES
            arrays = dict(record.arrays)
            assert arrays["evidence"].shape == (2, 3, 2)
            np.testing.assert_allclose(arrays["evidence"].sum(axis=2), 1, atol=1e-14)
            # The hidden channel reports the same law for both blocks.
            hidden: FloatArray = np.take(
                np.take(arrays["evidence"], [1], axis=0), [0], axis=1
            )
            np.testing.assert_allclose(hidden, 0.5, atol=1e-14)
            np.testing.assert_allclose(arrays["vfe_slack"], 0, atol=1e-14)
        elif report.path == COMPARATOR_MODEL:
            assert (report.states, report.observations, report.authored_actions) == (
                2,
                2,
                0,
            )
            assert report.score_error is None
            assert report.execution.action_score_calls == 0
            assert report.execution.posterior_calls == COMPARATOR_POSTERIOR_CASES
            arrays = dict(record.arrays)
            assert arrays["evidence"].shape == (3, 2)
            for world in range(3):
                total = sum(arrays["evidence"].item(world, cue) for cue in range(2))
                assert total == pytest.approx(1, abs=1e-14)
            # The uninformative world leaves the symmetric prior unchanged.
            assert arrays["posterior"].item(0, 0, 0) == pytest.approx(0.5, abs=1e-14)
            np.testing.assert_allclose(arrays["vfe_slack"], 0, atol=1e-14)
        elif report.path == REFERENCE_MODEL:
            assert (report.states, report.observations, report.authored_actions) == (
                2,
                2,
                0,
            )
            assert report.score_error is None
            assert report.execution.action_score_calls == 0
            assert report.execution.posterior_calls == REFERENCE_POSTERIOR_CASES
            arrays = dict(record.arrays)
            assert float(np.sum(arrays["evidence"])) == pytest.approx(1, abs=1e-14)
            assert arrays["posterior"].item(0, 1) == pytest.approx(3 / 7, abs=1e-14)
            np.testing.assert_allclose(arrays["vfe_slack"], 0, atol=1e-14)
        elif report.path == PRECISION_MODEL:
            assert (report.states, report.observations, report.authored_actions) == (
                2,
                1,
                0,
            )
            assert report.score_error is None
            assert report.execution.action_score_calls == 0
            assert report.execution.posterior_calls == PRECISION_POSTERIOR_CASES
            arrays = dict(record.arrays)
            assert arrays["posterior"].shape == (PRECISION_POSTERIOR_CASES, 2)
            np.testing.assert_allclose(
                arrays["posterior"], arrays["reference_posterior"], atol=1e-12
            )
            # A residual near the high hypothesis favors it; a large one the low.
            assert arrays["posterior"][1, 1] > 0.99
            assert arrays["posterior"][5, 1] < 0.01
        elif report.path == DIRICHLET_MODEL:
            assert (report.states, report.observations, report.authored_actions) == (
                2,
                2,
                0,
            )
            assert report.score_error is None
            assert report.execution.action_score_calls == 0
            assert report.execution.posterior_calls == DIRICHLET_POSTERIOR_CASES
            arrays = dict(record.arrays)
            assert arrays["estimate"].shape == (DIRICHLET_POSTERIOR_CASES, 2)
            np.testing.assert_allclose(
                arrays["estimate"], arrays["reference"], atol=1e-14
            )
            np.testing.assert_allclose(arrays["estimate"].sum(axis=1), 1, atol=1e-14)
            # No counts leave the uniform prior; a hundred and twenty tilt it.
            assert arrays["estimate"][0, 0] == pytest.approx(0.5, abs=1e-14)
            assert arrays["estimate"][5, 0] == pytest.approx(121 / 122, abs=1e-14)
        else:
            assert report.authored_actions == report.metadata.num_actions
            assert (
                report.action_cases == report.posterior_cases * report.authored_actions
            )
            assert report.score_error is not None and report.score_error < 1e-10
            assert report.execution.action_score_calls >= 2 * report.posterior_cases
            assert dict(record.arrays)["smoke_events"].shape == (4, 3)
    output = tmp_path / "audit"
    exported = export_gnn_audit(result, output)
    assert {name for name, _ in exported.artifacts} == {
        f"{Path(record.report.path).stem}.npz" for record in result.models
    }
    for name, digest in exported.artifacts:
        assert sha256((output / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        _ = export_gnn_audit(result, output)


def test_an_empty_model_catalog_is_an_error(tmp_path: Path) -> None:
    root = Path(os.environ["GNN_ROOT"])
    with pytest.raises(UpstreamError, match="nonempty"):
        _ = audit_all_gnn_models(root, tmp_path)


def test_a_new_unsupported_model_cannot_silently_skip_the_audit(tmp_path: Path) -> None:
    _ = (tmp_path / "unsupported.md").write_text(
        "# Deliberately not an executable GNN model\n"
    )
    with pytest.raises((UpstreamError, ValueError)):
        _ = audit_all_gnn_models(Path(os.environ["GNN_ROOT"]), tmp_path)
