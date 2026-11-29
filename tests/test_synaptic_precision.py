"""The Gamma hyperparameters and precision screen are an authored GNN file."""

import math
import os
from pathlib import Path

import numpy as np
import pytest

from synthesis.probability import ProbabilityError
from synthesis.source_admission import UpstreamError
from synthesis.synaptic_config import SynapticConfig
from synthesis.synaptic_crossed import run_synaptic_crossed
from synthesis.synaptic_precision import (
    MODELS,
    PRECISION_MODEL,
    PrecisionLayout,
    load_precision_layout,
    parse_precision_source,
    screen_identity,
)
from synthesis.synaptic_study import exact_conditioner, run_synaptic_study
from synthesis.upstream import inspect_gnn_model

SMALL = SynapticConfig(cycles=3, time_samples=12, waves=1, replicates=2)


def test_extracted_values_equal_the_former_configuration_literals() -> None:
    layout, digest = load_precision_layout()
    assert layout.precision_hypothesis == (0.5, 8.0)
    assert layout.D == (0.5, 0.5)
    assert (layout.shape, layout.rate) == (2.0, 2.0)
    config = SynapticConfig()
    layout.check_config(config)
    assert (
        config.screening_low_precision,
        config.screening_high_precision,
        config.gamma_shape,
        config.gamma_rate,
    ) == (0.5, 8.0, 2.0, 2.0)
    assert len(digest) == 64


def test_source_text_parse_equals_the_pinned_extraction() -> None:
    extracted, digest = load_precision_layout()
    source = (MODELS / PRECISION_MODEL).read_text(encoding="utf-8")
    assert parse_precision_source(source) == extracted
    assert extracted.ledger(digest)["file_sha256"] == digest


def test_file_passes_strict_extraction_with_declared_ontology_labels() -> None:
    metadata = inspect_gnn_model(
        MODELS / PRECISION_MODEL, Path(os.environ["GNN_ROOT"]), strict_validation=True
    )
    assert (metadata.num_states, metadata.num_observations) == (2, 1)
    assert metadata.ontology_mapping["gamma_shape"] == "GammaParameter"
    assert metadata.ontology_mapping["precision_hypothesis"] == "Precision"
    assert metadata.ontology_mapping["D"] == "Prior"


def test_configuration_that_disagrees_with_the_file_is_refused() -> None:
    layout, _ = load_precision_layout()
    for change in (
        {"screening_high_precision": 9.0},
        {"screening_low_precision": 0.25},
        {"gamma_shape": 3.0},
        {"gamma_rate": 1.0},
    ):
        with pytest.raises(ProbabilityError, match="authored model"):
            layout.check_config(SynapticConfig().model_copy(update=change))


def edited(tmp_path: Path, old: str, new: str) -> Path:
    text = (MODELS / PRECISION_MODEL).read_text()
    assert old in text
    _ = (tmp_path / "edited.md").write_text(text.replace(old, new))
    return tmp_path


def test_invalid_or_missing_authored_values_are_refused(tmp_path: Path) -> None:
    for index, (old, new, match) in enumerate(
        (
            ("D = [0.5,0.5]", "D = [0.7,0.5]", "sums to"),
            ("[0.5,8.0]", "[8.0,0.5]", "increasing"),
            ("gamma_rate = [2.0]", "gamma_rate = [0.0]", "positive"),
        )
    ):
        folder = tmp_path / str(index)
        folder.mkdir()
        directory = edited(folder, old, new)
        with pytest.raises(Exception, match=match):
            _ = load_precision_layout("edited.md", models_dir=directory)
    folder = tmp_path / "missing"
    folder.mkdir()
    directory = edited(folder, "gamma_rate = [2.0]\n", "")
    with pytest.raises(UpstreamError, match="exactly"):
        _ = load_precision_layout("edited.md", models_dir=directory)


def test_text_parse_refuses_duplicates_and_extra_names() -> None:
    source = (MODELS / PRECISION_MODEL).read_text()
    with pytest.raises(ProbabilityError, match="duplicate"):
        _ = parse_precision_source(
            source.replace("D = [0.5,0.5]", "D = [0.5,0.5]\nD = [0.5,0.5]")
        )
    with pytest.raises(ProbabilityError, match="exactly"):
        _ = parse_precision_source(
            source.replace("D = [0.5,0.5]", "D = [0.5,0.5]\nE = [1.0]")
        )


def test_model_outside_the_models_directory_or_symlinked_is_refused(
    tmp_path: Path,
) -> None:
    for name in ("../README.md", "absent.md"):
        with pytest.raises(UpstreamError, match="regular file"):
            _ = load_precision_layout(name)
    (tmp_path / "link.md").symlink_to(MODELS / PRECISION_MODEL)
    with pytest.raises(UpstreamError, match="regular file"):
        _ = load_precision_layout("link.md", models_dir=tmp_path)


def test_study_reads_its_hyperparameters_from_the_file_not_the_configuration() -> None:
    layout, digest = load_precision_layout()
    base = run_synaptic_study(SMALL, condition=exact_conditioner)
    assert base.summary["precision_model"] == layout.ledger(digest)
    shifted = PrecisionLayout.model_validate(
        {**layout.model_dump(), "gamma_shape": (3.0,)}
    )
    with pytest.raises(ProbabilityError, match="authored model"):
        _ = run_synaptic_study(
            SMALL, condition=exact_conditioner, learning=(shifted, digest)
        )
    adjusted = SynapticConfig(
        cycles=3, time_samples=12, waves=1, replicates=2, gamma_shape=3.0
    )
    moved = run_synaptic_study(
        adjusted, condition=exact_conditioner, learning=(shifted, digest)
    )
    assert not np.array_equal(
        moved.arrays["log_precision"], base.arrays["log_precision"]
    )
    crossed = run_synaptic_crossed(
        adjusted, condition=exact_conditioner, learning=(shifted, digest)
    )
    fixed = math.log(shifted.shape / shifted.rate)
    np.testing.assert_allclose(
        crossed.arrays["log_precision"][0, :, 0], np.full((2, 20), fixed)
    )


def test_screen_hypotheses_and_prior_drive_the_screening_posterior() -> None:
    layout, digest = load_precision_layout()
    adjusted = SynapticConfig(
        cycles=3,
        time_samples=12,
        waves=1,
        replicates=2,
        screening_high_precision=16.0,
    )
    wider = PrecisionLayout.model_validate(
        {**layout.model_dump(), "precision_hypothesis": (0.5, 16.0)}
    )
    base = run_synaptic_study(SMALL, condition=exact_conditioner)
    other = run_synaptic_study(
        adjusted, condition=exact_conditioner, learning=(wider, digest)
    )
    assert not np.array_equal(
        base.arrays["screening_probability"], other.arrays["screening_probability"]
    )


def test_screen_identity_binds_the_file_bytes_and_sample_count() -> None:
    assert screen_identity("a" * 64, 12) != screen_identity("b" * 64, 12)
    assert screen_identity("a" * 64, 12) != screen_identity("a" * 64, 13)
    assert len(screen_identity("a" * 64, 12)) == 64
