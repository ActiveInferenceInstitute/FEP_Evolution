"""The Dirichlet learner's initial concentrations are an authored GNN file."""

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.lib.npyio import NpzFile

from synthesis.active_inference import CategoricalModel
from synthesis.analysis import analyze_experiment
from synthesis.artifacts import write_study
from synthesis.dirichlet_model import (
    DIRICHLET_MODEL,
    LEARNING_RECORD,
    MODELS,
    DirichletLayout,
    load_dirichlet_layout,
    parse_dirichlet_source,
)
from synthesis.experiment import Experiment, run_experiment
from synthesis.extensions import run_extensions
from synthesis.probability import ProbabilityError
from synthesis.source_admission import UpstreamError
from synthesis.study import load_study
from synthesis.upstream import inspect_gnn_model


def small_study() -> tuple[CategoricalModel, Experiment]:
    config = load_study().model_copy(
        update={
            "generations": 3,
            "replicates": 6,
            "population_size": 11,
            "cost_points": 3,
            "mutation_grid": (0.0, 0.08),
            "population_grid": (7, 11),
            "reliability_points": 3,
            "planning_horizons": (1,),
            "learning_observations": 20,
            "bootstrap_draws": 200,
        }
    )
    model = CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.stack([np.eye(2), [[0.2, 0.1], [0.8, 0.9]]], axis=2),
        [0.3, 0.7],
        [0.4, 0.6],
    )
    return model, run_experiment(model, config=config)


def test_extracted_values_equal_the_former_configuration_literal() -> None:
    layout, digest = load_dirichlet_layout()
    assert layout.pA == ((1.0, 1.0), (1.0, 1.0))
    layout.check_config(load_study())
    assert load_study().dirichlet_concentration == 1.0
    np.testing.assert_array_equal(layout.concentrations, np.full((2, 2), 1.0))
    assert len(digest) == 64
    assert layout.ledger(digest)["file_sha256"] == digest


def test_source_text_parse_equals_the_pinned_extraction() -> None:
    extracted, _ = load_dirichlet_layout()
    source = (MODELS / DIRICHLET_MODEL).read_text(encoding="utf-8")
    assert parse_dirichlet_source(source) == extracted


def test_file_passes_strict_extraction_with_declared_ontology_labels() -> None:
    metadata = inspect_gnn_model(
        MODELS / DIRICHLET_MODEL, Path(os.environ["GNN_ROOT"]), strict_validation=True
    )
    assert (metadata.num_states, metadata.num_observations) == (2, 2)
    assert metadata.ontology_mapping == {"s": "HiddenState", "o": "Observation"}


def edited(tmp_path: Path, old: str, new: str) -> Path:
    text = (MODELS / DIRICHLET_MODEL).read_text()
    assert old in text
    _ = (tmp_path / "edited.md").write_text(text.replace(old, new))
    return tmp_path


def test_invalid_or_missing_authored_values_are_refused(tmp_path: Path) -> None:
    for index, (old, new, match) in enumerate(
        (
            ("[[1.0,1.0],[1.0,1.0]]", "[[1.0,0.0],[1.0,1.0]]", "positive"),
            ("[[1.0,1.0],[1.0,1.0]]", "[[1.0,1.0,1.0],[1.0,1.0,1.0]]", "."),
        )
    ):
        folder = tmp_path / str(index)
        folder.mkdir()
        with pytest.raises(Exception, match=match):
            _ = load_dirichlet_layout("edited.md", models_dir=edited(folder, old, new))
    source = (MODELS / DIRICHLET_MODEL).read_text()
    with pytest.raises(ProbabilityError, match="duplicate"):
        _ = parse_dirichlet_source(
            source.replace(
                "pA = [[1.0,1.0],[1.0,1.0]]", "pA = [[1.0,1.0],[1.0,1.0]]\n" * 2
            )
        )
    with pytest.raises(ProbabilityError, match="exactly"):
        _ = parse_dirichlet_source(source.replace("pA =", "qA ="))


def test_model_outside_the_models_directory_or_symlinked_is_refused(
    tmp_path: Path,
) -> None:
    for name in ("../README.md", "absent.md"):
        with pytest.raises(UpstreamError, match="regular file"):
            _ = load_dirichlet_layout(name)
    (tmp_path / "link.md").symlink_to(MODELS / DIRICHLET_MODEL)
    with pytest.raises(UpstreamError, match="regular file"):
        _ = load_dirichlet_layout("link.md", models_dir=tmp_path)


def test_study_refuses_a_disagreeing_configuration_or_carrier() -> None:
    model, experiment = small_study()
    _, digest = load_dirichlet_layout()
    base = run_extensions(model, experiment)
    assert base.learning_model_sha256 == digest
    shifted = DirichletLayout.model_validate({"pA": ((2.0, 2.0), (2.0, 2.0))})
    with pytest.raises(ProbabilityError, match="authored model"):
        _ = run_extensions(model, experiment, learning=(shifted, digest))
    config = experiment.config.model_copy(update={"dirichlet_concentration": 2.0})
    moved = run_extensions(
        model, replace(experiment, config=config), learning=(shifted, digest)
    )
    assert not np.array_equal(moved.learning_likelihood, base.learning_likelihood)
    narrow = CategoricalModel([[1.0]], np.ones((1, 1, 1)), [1.0], [1.0])
    with pytest.raises(ProbabilityError, match="being learned"):
        shifted.check_carrier(narrow.A)


def test_extension_study_retains_the_authored_ledger_and_refuses_a_tampered_one(
    tmp_path: Path,
) -> None:
    model, experiment = small_study()
    layout, digest = load_dirichlet_layout()
    extension = run_extensions(model, experiment)
    assert extension.learning_model == layout.ledger(digest)
    write_study(experiment, extension, analyze_experiment(experiment), tmp_path)
    record = cast(
        dict[str, object], json.loads((tmp_path / LEARNING_RECORD).read_text())
    )
    assert record == layout.ledger(digest)
    layout.check_record(record, digest)
    with cast(
        NpzFile, np.load(tmp_path / "extensions.npz", allow_pickle=False)
    ) as saved:
        assert str(cast(object, saved["learning_model_sha256"])) == digest
        assert "learning_model" not in saved.files
    for tampered in (
        {**record, "pA": [[2.0, 1.0], [1.0, 1.0]]},
        {**record, "file_sha256": "0" * 64},
        {k: v for k, v in record.items() if k != "pA"},
    ):
        with pytest.raises(ProbabilityError, match="authored model"):
            layout.check_record(tampered, digest)
    with pytest.raises(ProbabilityError, match="authored model"):
        layout.check_record(record, "0" * 64)
