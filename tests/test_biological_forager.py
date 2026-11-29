"""The synthetic forager's generative model is an authored GNN file, not JSON."""

import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from synthesis.biological_forager import FORAGER_MODEL, MODELS, load_forager_model
from synthesis.biological_settings import (
    DEFAULT_CONFIG,
    BiologicalSettingsConfig,
    load_biological_settings,
    run_biological_settings,
)
from synthesis.gnn_audit import MODELS as AUDITED_MODELS
from synthesis.probability import ProbabilityError
from synthesis.source_admission import UpstreamError
from synthesis.upstream import inspect_gnn_model

# The tables that config/biological_settings.json carried before the forager became
# an authored model; the extracted file must reproduce them.
PRIOR_A = [[0.85, 0.15], [0.15, 0.85]]
PRIOR_B = [[[0.9, 0.2], [0.1, 0.8]], [[0.1, 0.8], [0.9, 0.2]]]
PRIOR_C = [0.8, 0.2]
PRIOR_D = [0.5, 0.5]


def test_extracted_tables_equal_the_previously_configured_values() -> None:
    forager = load_forager_model()
    model = forager.model
    np.testing.assert_allclose(model.A, PRIOR_A, rtol=0, atol=1e-15)
    np.testing.assert_allclose(model.B, PRIOR_B, rtol=0, atol=1e-15)
    np.testing.assert_allclose(model.C, PRIOR_C, rtol=0, atol=1e-15)
    np.testing.assert_allclose(model.D, PRIOR_D, rtol=0, atol=1e-15)
    assert forager.file == "models/biological_forager.md"
    assert (
        forager.file_sha256 == sha256((MODELS / FORAGER_MODEL).read_bytes()).hexdigest()
    )


def test_configuration_references_the_file_and_carries_no_agent_tables() -> None:
    raw = json.loads(DEFAULT_CONFIG.read_text())["active_inference"]
    assert raw["model"] == FORAGER_MODEL
    assert not {"A", "B", "C", "D"} & raw.keys()
    assert (MODELS / FORAGER_MODEL).parent == AUDITED_MODELS


def test_ledger_binds_the_extracted_tables_and_file_bytes() -> None:
    config = load_biological_settings()
    ledger = run_biological_settings(config).summary["forager_model"]
    forager = load_forager_model()
    assert isinstance(ledger, dict)
    assert ledger["file_sha256"] == forager.file_sha256
    assert ledger["table_identity"] == forager.identity
    np.testing.assert_array_equal(np.asarray(ledger["A"]), forager.model.A)


def test_file_passes_strict_extraction_with_declared_ontology_labels() -> None:
    metadata = inspect_gnn_model(MODELS / FORAGER_MODEL, Path(os.environ["GNN_ROOT"]))
    assert (metadata.num_states, metadata.num_observations, metadata.num_actions) == (
        2,
        2,
        2,
    )
    assert metadata.ontology_mapping["A"] == "LikelihoodMapping"
    assert metadata.model_sha256 == load_forager_model().file_sha256


def test_cue_override_changes_only_the_likelihood() -> None:
    forager = load_forager_model()
    full = forager.with_cue_strength(1.0)
    np.testing.assert_array_equal(full.A, forager.model.A)
    half = forager.with_cue_strength(0.5)
    np.testing.assert_allclose(half.A, 0.5 * forager.model.A + 0.25, atol=1e-15)
    blind = forager.with_cue_strength(0.0)
    np.testing.assert_allclose(blind.A, np.full((2, 2), 0.5), atol=1e-15)
    for derived in (full, half, blind):
        np.testing.assert_array_equal(derived.B, forager.model.B)
        np.testing.assert_array_equal(derived.D, forager.model.D)
        np.testing.assert_allclose(derived.C, forager.model.C, rtol=0, atol=1e-15)
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ProbabilityError, match="cue strength"):
            _ = forager.with_cue_strength(bad)


def edited(tmp_path: Path, old: str, new: str, name: str = "edited.md") -> Path:
    text = (MODELS / FORAGER_MODEL).read_text()
    assert old in text
    (tmp_path / name).write_text(text.replace(old, new))
    return tmp_path


def test_non_stochastic_authored_likelihood_is_refused(tmp_path: Path) -> None:
    directory = edited(
        tmp_path, "A = [[0.85, 0.15], [0.15, 0.85]]", "A = [[0.9, 0.2], [0.2, 0.9]]"
    )
    # The pinned extractor's own error type lives in the admitted module.
    with pytest.raises(Exception, match=r"GNN-E007.*sums to 1\.1"):
        _ = load_forager_model("edited.md", models_dir=directory)


def test_missing_authored_prior_is_refused_not_defaulted(tmp_path: Path) -> None:
    directory = edited(tmp_path, "D = [0.5, 0.5]\n", "")
    with pytest.raises(Exception, match=r"requires explicit D"):
        _ = load_forager_model("edited.md", models_dir=directory)


def test_model_outside_the_models_directory_or_symlinked_is_refused(
    tmp_path: Path,
) -> None:
    for name in ("../README.md", "absent.md"):
        with pytest.raises(UpstreamError, match="regular file"):
            _ = load_forager_model(name)
    (tmp_path / "link.md").symlink_to(MODELS / FORAGER_MODEL)
    with pytest.raises(UpstreamError, match="regular file"):
        _ = load_forager_model("link.md", models_dir=tmp_path)


def test_configuration_rejects_inline_agent_tables_and_bad_model_names() -> None:
    raw = load_biological_settings().model_dump(mode="json")
    for update in ({"A": PRIOR_A}, {"model": "../biological_forager.md"}):
        changed = json.loads(json.dumps(raw))
        changed["active_inference"].update(update)
        with pytest.raises(ValidationError):
            _ = BiologicalSettingsConfig.model_validate_json(json.dumps(changed))


def test_admitted_root_follows_the_session_then_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from synthesis.gnn_runtime import admitted_root, reset_session

    original = admitted_root()
    try:
        reset_session(tmp_path)
        assert admitted_root() == tmp_path.resolve()
        reset_session(None)
        monkeypatch.delenv("GNN_ROOT")
        with pytest.raises(UpstreamError, match="requires GNN_ROOT"):
            _ = admitted_root()
        monkeypatch.setenv("GNN_ROOT", str(tmp_path))
        assert admitted_root() == tmp_path.resolve()
    finally:
        reset_session(original)
