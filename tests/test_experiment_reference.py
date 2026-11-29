"""The experiment's Bayes reference tables are an authored GNN file."""

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from synthesis.artifacts import write_experiment
from synthesis.experiment import reference_checks
from synthesis.experiment_reference import (
    MODELS,
    REFERENCE_MODEL,
    REFERENCE_RECORD,
    load_reference_tables,
    parse_reference_source,
)
from synthesis.gnn_audit import MODELS as AUDITED_MODELS
from synthesis.probability import (
    FloatArray,
    ProbabilityError,
    bayes_update,
    kl_divergence,
    variational_free_energy,
)
from synthesis.selection import aggregate, replicator_mutator
from synthesis.source_admission import UpstreamError
from synthesis.upstream import inspect_gnn_model
from tests.test_dirichlet_model import small_study

# The literals that reference_checks held before the file existed.
FORMER_PRIOR = np.array([0.25, 0.75])
FORMER_LIKELIHOOD = np.array([0.8, 0.2])
SELECTED = np.array([0.2, 0.3, 0.5])
MUTATED = np.array([0.21, 0.29, 0.5])


def former_checks(
    residual: float, mutated: FloatArray, selected: FloatArray
) -> tuple[tuple[str, float], ...]:
    """The independent controls exactly as they read their own literals."""
    p, likelihood = FORMER_PRIOR, FORMER_LIKELIHOOD
    posterior, log_evidence = bayes_update(p, likelihood)
    q: FloatArray = np.array([0.6, 0.4])
    joint_form = float(np.sum(q * np.log(q / (p * likelihood))))
    coarse = np.array([[1, 1, 0], [0, 0, 1]])
    p_fine, q_fine = np.array([0.4, 0.1, 0.5]), np.array([0.1, 0.4, 0.5])
    error: FloatArray = np.abs(replicator_mutator(p, np.log(likelihood)) - posterior)
    difference: FloatArray = np.abs(mutated - selected)
    return (
        ("selection_bayes_max_error", max(error.item(i) for i in range(error.size))),
        (
            "vfe_joint_form_error",
            abs(variational_free_energy(q, p, likelihood) - joint_form),
        ),
        (
            "posterior_vfe_bound_error",
            abs(variational_free_energy(posterior, p, likelihood) + log_evidence),
        ),
        ("max_price_closure_error", residual),
        ("fine_KL_nats", kl_divergence(p_fine, q_fine)),
        (
            "coarse_KL_nats",
            kl_divergence(aggregate(p_fine, coarse), aggregate(q_fine, coarse)),
        ),
        (
            "mutation_bayes_difference",
            max(difference.item(i) for i in range(difference.size)),
        ),
    )


def test_extracted_tables_equal_the_former_python_literals_bit_for_bit() -> None:
    tables = load_reference_tables()
    np.testing.assert_array_equal(tables.prior, FORMER_PRIOR)
    np.testing.assert_array_equal(tables.report_likelihood, FORMER_LIKELIHOOD)
    assert tables.file == "models/bayes_reference.md"
    assert len(tables.file_sha256) == len(tables.identity) == 64
    ledger = tables.summary()
    assert ledger["file_sha256"] == tables.file_sha256
    assert ledger["D"] == FORMER_PRIOR.tolist()


def test_every_retained_check_is_unchanged_by_reading_the_file() -> None:
    now = reference_checks(0.0, MUTATED, SELECTED)
    assert now == former_checks(0.0, MUTATED, SELECTED)
    assert [name for name, _ in now] == [
        "selection_bayes_max_error",
        "vfe_joint_form_error",
        "posterior_vfe_bound_error",
        "max_price_closure_error",
        "fine_KL_nats",
        "coarse_KL_nats",
        "mutation_bayes_difference",
    ]


def test_checks_follow_the_authored_tables() -> None:
    tables = load_reference_tables()
    shifted = replace(tables, prior=np.array([0.5, 0.5]))
    base = dict(reference_checks(0.0, MUTATED, SELECTED))
    other = dict(reference_checks(0.0, MUTATED, SELECTED, shifted))
    assert other["vfe_joint_form_error"] != base["vfe_joint_form_error"]


def test_file_passes_strict_extraction_with_declared_ontology_labels() -> None:
    metadata = inspect_gnn_model(
        MODELS / REFERENCE_MODEL, Path(os.environ["GNN_ROOT"]), strict_validation=True
    )
    assert (metadata.num_states, metadata.num_observations) == (2, 2)
    assert metadata.ontology_mapping["A"] == "LikelihoodMapping"
    assert metadata.ontology_mapping["D"] == "Prior"
    assert metadata.model_sha256 == load_reference_tables().file_sha256
    assert (MODELS / REFERENCE_MODEL).parent == AUDITED_MODELS


def edited(tmp_path: Path, old: str, new: str) -> Path:
    text = (MODELS / REFERENCE_MODEL).read_text()
    assert old in text
    _ = (tmp_path / "edited.md").write_text(text.replace(old, new))
    return tmp_path


def test_non_stochastic_or_missing_authored_tables_are_refused(tmp_path: Path) -> None:
    folder = tmp_path / "sums"
    folder.mkdir()
    with pytest.raises(Exception, match=r"sums to|probabil|stochastic"):
        _ = load_reference_tables(
            "edited.md", models_dir=edited(folder, "D = [0.25,0.75]", "D = [0.4,0.75]")
        )
    other = tmp_path / "missing"
    other.mkdir()
    with pytest.raises(Exception, match="requires exactly|length|prior"):
        _ = load_reference_tables(
            "edited.md", models_dir=edited(other, "D = [0.25,0.75]\n", "")
        )


def test_model_outside_the_models_directory_or_symlinked_is_refused(
    tmp_path: Path,
) -> None:
    for name in ("../README.md", "absent.md"):
        with pytest.raises(UpstreamError, match="regular file"):
            _ = load_reference_tables(name)
    (tmp_path / "link.md").symlink_to(MODELS / REFERENCE_MODEL)
    with pytest.raises(UpstreamError, match="regular file"):
        _ = load_reference_tables("link.md", models_dir=tmp_path)


def test_source_text_parse_equals_the_pinned_extraction() -> None:
    tables = load_reference_tables()
    parsed = parse_reference_source((MODELS / REFERENCE_MODEL).read_text())
    assert parsed.summary() == tables.summary()
    assert parsed.identity == tables.identity
    source = (MODELS / REFERENCE_MODEL).read_text()
    with pytest.raises(ProbabilityError, match="duplicate"):
        _ = parse_reference_source(
            source.replace("D = [", "A = [[0.5,0.5],[0.5,0.5]]\nD = [")
        )
    with pytest.raises(UpstreamError, match="requires exactly"):
        _ = parse_reference_source(source.replace("D =", "E ="))


def test_experiment_retains_the_reference_ledger_and_refuses_a_tampered_one(
    tmp_path: Path,
) -> None:
    _, experiment = small_study()
    tables = load_reference_tables()
    assert experiment.reference == tables.summary()
    _ = write_experiment(experiment, tmp_path, include_figures=False)
    record = cast(
        dict[str, object], json.loads((tmp_path / REFERENCE_RECORD).read_text())
    )
    assert record == tables.summary()
    tables.check_record(record)
    for key, value in (("D", [0.5, 0.5]), ("file_sha256", "0" * 64)):
        with pytest.raises(ProbabilityError, match="authored model"):
            tables.check_record({**record, key: value})
    with pytest.raises(ProbabilityError, match="authored model"):
        tables.check_record({k: v for k, v in record.items() if k != "A"})
