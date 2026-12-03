"""The renormalization filter's channels and initial laws are an authored GNN file."""

import os
from dataclasses import replace
from math import nextafter
from pathlib import Path

import numpy as np
import pytest

from synthesis.gnn_audit import MODELS as AUDITED_MODELS
from synthesis.probability import FloatArray, ProbabilityError
from synthesis.renormalization import GeneratorRG
from synthesis.rg_filter_model import FILTER_MODEL, MODELS, load_filter_model
from synthesis.rg_filtering import filtering_diagnostics
from synthesis.rg_memory_design import RGMemoryConfig, memory_cases
from synthesis.rg_study import RGConfig
from synthesis.source_admission import UpstreamError
from synthesis.upstream import inspect_gnn_model

# The matrices and laws that rg_filtering built in Python before the file existed;
# the extracted tables must reproduce them exactly.
COARSE_CHANNEL = np.array([[0.8, 0.2], [0.2, 0.8]])
FORMER_BLOCK = COARSE_CHANNEL @ np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
FORMER_HIDDEN = np.tile(COARSE_CHANNEL, (1, 2))
STATIONARY = np.full(4, 0.25)
FORMER_BLOCK_LAW = STATIONARY + np.array([0.125, -0.125, 0.0, 0.0])
FORMER_OPPOSING_LAW = STATIONARY + np.array([0.125, -0.125, -0.125, 0.125])


def exact_generator() -> GeneratorRG:
    return dict(memory_cases(RGConfig(), RGMemoryConfig()))["exact"]


def test_nondefault_generator_checks_authored_blocks_exactly() -> None:
    config = RGConfig(population_size=4, fast_rates=(1.0, 2.0), times=(0.05, 0.2))
    settings = RGMemoryConfig(intervals=16, quadrature_order=8)
    reduction = dict(memory_cases(config, settings))["exact"]
    model = load_filter_model()
    model.check_generator(reduction)
    changed = model.block_channel.copy()
    shifted = nextafter(float(changed.item(0, 1)), 1.0)
    changed[:, 1] = [shifted, 1.0 - shifted]
    with pytest.raises(ProbabilityError, match="constant on the blocks"):
        replace(model, block_channel=changed).check_generator(reduction)


def test_extracted_tables_equal_the_former_python_literals_bit_for_bit() -> None:
    model = load_filter_model()
    np.testing.assert_array_equal(model.block_channel, FORMER_BLOCK)
    np.testing.assert_array_equal(model.hidden_channel, FORMER_HIDDEN)
    np.testing.assert_array_equal(model.stationary, STATIONARY)
    np.testing.assert_array_equal(model.block_law, FORMER_BLOCK_LAW)
    np.testing.assert_array_equal(model.opposing_law, FORMER_OPPOSING_LAW)
    assert model.file == "models/rg_filter_channel.md"
    assert len(model.file_sha256) == len(model.identity) == 64


def test_ledger_names_the_file_bytes_and_every_table() -> None:
    model = load_filter_model()
    ledger = model.summary()
    assert ledger["file_sha256"] == model.file_sha256
    assert ledger["table_identity"] == model.identity
    assert {name for name, _ in model.tables} <= set(ledger)
    assert ledger["D_opposing"] == FORMER_OPPOSING_LAW.tolist()


def test_file_passes_strict_extraction_with_declared_ontology_labels() -> None:
    metadata = inspect_gnn_model(
        MODELS / FILTER_MODEL, Path(os.environ["GNN_ROOT"]), strict_validation=True
    )
    assert (metadata.num_states, metadata.num_observations) == (4, 2)
    assert metadata.ontology_mapping["A_hidden"] == "LikelihoodMapping"
    assert metadata.ontology_mapping["D_opposing"] == "Prior"
    assert metadata.model_sha256 == load_filter_model().file_sha256
    assert (MODELS / FILTER_MODEL).parent == AUDITED_MODELS


def test_diagnostics_do_not_depend_on_a_python_channel() -> None:
    config, settings = RGConfig(times=(0.05, 0.2)), RGMemoryConfig()
    default = filtering_diagnostics(config, settings)
    model = load_filter_model()
    explicit = filtering_diagnostics(config, settings, model)
    for name, values in default.items():
        np.testing.assert_array_equal(explicit[name], values)
    swapped = replace(model, block_channel=np.flip(model.block_channel, axis=0))
    changed = filtering_diagnostics(config, settings, swapped)
    assert not np.array_equal(changed["filter_budget"], default["filter_budget"])


def test_generator_that_disagrees_with_the_file_is_refused() -> None:
    model = load_filter_model()
    reduction = exact_generator()
    model.check_generator(reduction)
    shifted: FloatArray = np.array([0.4, 0.2, 0.2, 0.2])
    with pytest.raises(ProbabilityError, match="stationary"):
        replace(model, stationary=shifted).check_generator(reduction)
    staggered: FloatArray = np.array([[0.8, 0.2, 0.2, 0.8], [0.2, 0.8, 0.8, 0.2]])
    with pytest.raises(ProbabilityError, match="constant on the blocks"):
        replace(model, block_channel=staggered).check_generator(reduction)
    with pytest.raises(ProbabilityError, match="block information"):
        replace(model, hidden_channel=model.block_channel).check_generator(reduction)


def edited(tmp_path: Path, old: str, new: str) -> Path:
    text = (MODELS / FILTER_MODEL).read_text()
    assert old in text
    _ = (tmp_path / "edited.md").write_text(text.replace(old, new))
    return tmp_path


def test_non_stochastic_or_missing_authored_tables_are_refused(tmp_path: Path) -> None:
    directory = edited(
        tmp_path, "D_block = [0.375,0.125,0.25,0.25]", "D_block = [0.5,0.125,0.25,0.25]"
    )
    with pytest.raises(Exception, match=r"sums to"):
        _ = load_filter_model("edited.md", models_dir=directory)
    other = tmp_path / "other"
    other.mkdir()
    directory = edited(other, "D_opposing = [0.375,0.125,0.125,0.375]\n", "")
    with pytest.raises(UpstreamError, match="exactly two channels"):
        _ = load_filter_model("edited.md", models_dir=directory)


def test_model_outside_the_models_directory_or_symlinked_is_refused(
    tmp_path: Path,
) -> None:
    for name in ("../README.md", "absent.md"):
        with pytest.raises(UpstreamError, match="regular file"):
            _ = load_filter_model(name)
    (tmp_path / "link.md").symlink_to(MODELS / FILTER_MODEL)
    with pytest.raises(UpstreamError, match="regular file"):
        _ = load_filter_model("link.md", models_dir=tmp_path)
