"""The cue-reading comparator of the switching study is an authored GNN file."""

import os
from itertools import product
from math import exp
from pathlib import Path

import numpy as np
import pytest

from synthesis.gnn_audit import MODELS as AUDITED_MODELS
from synthesis.gnn_runtime import reset_session, runtime_receipt
from synthesis.probability import FloatArray, ProbabilityError
from synthesis.source_admission import UpstreamError
from synthesis.switching_comparator import (
    COMPARATOR_MODEL,
    MODELS,
    ComparatorModel,
    blind_kernel,
    load_comparator_model,
    parse_comparator_source,
)
from synthesis.switching_config import SwitchingConfig
from synthesis.switching_design import strategy_policies
from synthesis.upstream import inspect_gnn_model

# The symmetric likelihoods that strategy_policies built from the configured
# reliability before the file existed.
FORMER: dict[float, FloatArray] = {
    0.5: np.array([[0.5, 0.5], [0.5, 0.5]]),
    0.7: np.array([[0.7, 0.3], [0.3, 0.7]]),
    0.9: np.array([[0.9, 0.1], [0.1, 0.9]]),
}


def former_greedy(
    config: SwitchingConfig, reliability: float, cost: float
) -> FloatArray:
    """The greedy rule exactly as it read the configured reliability."""
    greedy: FloatArray = np.zeros((2, 2))
    for cue in range(2):
        expected: list[float] = []
        for action in range(2):
            match = reliability if action == cue else 1 - reliability
            expected.append(
                (
                    match * config.match_offspring
                    + (1 - match) * config.mismatch_offspring
                )
                * exp(-cost * action)
            )
        best = max(expected)
        winners = [action for action, value in enumerate(expected) if value == best]
        for action in winners:
            greedy[cue, action] = 1 / len(winners)
    return greedy


def greedy_row(policies: FloatArray) -> FloatArray:
    """The comparator's policy, the last strategy of the stack."""
    last: FloatArray = np.take(policies, [policies.shape[0] - 1], axis=0)
    return np.asarray(last.squeeze(axis=0), dtype=np.float64)


def policy_tables(model: ComparatorModel) -> dict[str, FloatArray]:
    beliefs, _ = model.native_beliefs()
    return {
        "native_policies": np.zeros((3, 2, 2)),
        "preference_only_policy": np.zeros((2, 2)),
        "comparator_reliability": model.reliabilities,
        "comparator_beliefs": beliefs,
        "comparator_habit": model.habits,
    }


def test_extracted_tables_equal_the_former_symmetric_likelihoods() -> None:
    model = load_comparator_model()
    assert model.file == "models/switching_comparator.md"
    assert len(model.file_sha256) == len(model.identity) == 64
    np.testing.assert_array_equal(model.prior, [0.5, 0.5])
    assert model.worlds == len(FORMER)
    for world in range(model.worlds):
        reliability = model.reliabilities.item(world)
        np.testing.assert_array_equal(
            np.take(model.likelihoods, [world], axis=0).squeeze(axis=0),
            FORMER[reliability],
        )
    ledger = model.summary()
    assert ledger["file_sha256"] == model.file_sha256
    assert ledger["D"] == [0.5, 0.5]


def test_file_passes_strict_extraction_with_declared_ontology_labels() -> None:
    metadata = inspect_gnn_model(
        MODELS / COMPARATOR_MODEL, Path(os.environ["GNN_ROOT"]), strict_validation=True
    )
    assert (metadata.num_states, metadata.num_observations) == (2, 2)
    assert metadata.ontology_mapping["A_world1"] == "LikelihoodMapping"
    assert metadata.ontology_mapping["D"] == "Prior"
    assert metadata.model_sha256 == load_comparator_model().file_sha256
    assert (MODELS / COMPARATOR_MODEL).parent == AUDITED_MODELS


def test_native_beliefs_are_the_posterior_of_the_authored_prior() -> None:
    reset_session()
    model = load_comparator_model()
    beliefs, execution = model.native_beliefs()
    assert (execution.posterior_calls, execution.action_score_calls) == (6, 0)
    assert execution.model_sha256 == model.file_sha256
    assert runtime_receipt().models[0].model_sha256 == model.file_sha256
    for world in range(model.worlds):
        reliability = model.reliabilities.item(world)
        for cue in range(2):
            for state in range(2):
                assert beliefs.item(world, cue, state) == pytest.approx(
                    FORMER[reliability].item(cue, state), abs=1e-15
                )


def test_greedy_policies_equal_the_former_closed_form_in_every_regime() -> None:
    reset_session()
    config = SwitchingConfig()
    model = load_comparator_model()
    tables = policy_tables(model)
    for reliability, cost in product(config.world_reliability, config.switch_cost):
        greedy = greedy_row(strategy_policies(config, tables, reliability, cost))
        np.testing.assert_array_equal(greedy, former_greedy(config, reliability, cost))
    # The uninformative cue at zero cost is the exact tie that diversifies.
    np.testing.assert_array_equal(
        greedy_row(strategy_policies(config, tables, 0.5, 0.0)), np.full((2, 2), 0.5)
    )


def test_greedy_policy_reads_the_conditioned_posterior_by_world() -> None:
    reset_session()
    config = SwitchingConfig()
    tables = policy_tables(load_comparator_model())
    expected = former_greedy(config, 0.9, 0.25)
    reordered = {
        **tables,
        "comparator_beliefs": tables["comparator_beliefs"][::-1].copy(),
        "comparator_reliability": tables["comparator_reliability"][::-1].copy(),
    }
    # The world is found by its reliability, so a reordered file chooses the same.
    np.testing.assert_array_equal(
        greedy_row(strategy_policies(config, reordered, 0.9, 0.25)), expected
    )
    # Swapping the cues of the conditioned posterior swaps the chosen actions.
    swapped = {**tables, "comparator_beliefs": tables["comparator_beliefs"][:, ::-1]}
    np.testing.assert_array_equal(
        greedy_row(strategy_policies(config, swapped, 0.9, 0.25)),
        np.flip(expected, axis=0),
    )
    with pytest.raises(ProbabilityError, match="no authored comparator world"):
        _ = strategy_policies(config, tables, 0.6, 0.0)


def test_unauthored_world_reliability_is_refused() -> None:
    model = load_comparator_model()
    model.check_config(SwitchingConfig())
    model.check_config(SwitchingConfig(world_reliability=(0.5, 0.9)))
    with pytest.raises(ProbabilityError, match="not an authored comparator world"):
        model.check_config(SwitchingConfig(world_reliability=(0.5, 0.6)))


def edited(tmp_path: Path, old: str, new: str) -> Path:
    text = (MODELS / COMPARATOR_MODEL).read_text()
    assert old in text
    _ = (tmp_path / "edited.md").write_text(text.replace(old, new))
    return tmp_path


def test_invalid_authored_tables_are_refused(tmp_path: Path) -> None:
    cases = (
        ("D = [0.5,0.5]", "D = [0.6,0.5]", "sums to|probabil"),
        (
            "A_world1 = [[0.7,0.3],[0.3,0.7]]",
            "A_world1 = [[0.7,0.2],[0.3,0.8]]",
            "symmetric",
        ),
        (
            "A_world1 = [[0.7,0.3],[0.3,0.7]]",
            "A_world5 = [[0.7,0.3],[0.3,0.7]]",
            "consecutive|world5",
        ),
    )
    for index, (old, new, match) in enumerate(cases):
        folder = tmp_path / str(index)
        folder.mkdir()
        with pytest.raises(Exception, match=match):
            _ = load_comparator_model("edited.md", models_dir=edited(folder, old, new))


def test_model_outside_the_models_directory_or_symlinked_is_refused(
    tmp_path: Path,
) -> None:
    for name in ("../README.md", "absent.md"):
        with pytest.raises(UpstreamError, match="regular file"):
            _ = load_comparator_model(name)
    (tmp_path / "link.md").symlink_to(MODELS / COMPARATOR_MODEL)
    with pytest.raises(UpstreamError, match="regular file"):
        _ = load_comparator_model("link.md", models_dir=tmp_path)


def test_habits_are_the_two_pure_actions_and_ledger_binds_them() -> None:
    model = load_comparator_model()
    np.testing.assert_array_equal(model.habits, [[1.0, 0.0], [0.0, 1.0]])
    ledger = model.summary()
    assert ledger["habits"] == [[1.0, 0.0], [0.0, 1.0]]
    assert ledger["table_identity"] == model.identity


def test_text_parse_equals_the_pinned_extraction() -> None:
    extracted = load_comparator_model()
    parsed = parse_comparator_source((MODELS / COMPARATOR_MODEL).read_text())
    assert parsed.identity == extracted.identity
    np.testing.assert_array_equal(parsed.likelihoods, extracted.likelihoods)
    np.testing.assert_array_equal(parsed.habits, extracted.habits)
    assert parsed.file_sha256 == extracted.file_sha256


def test_blind_kernels_equal_the_former_literal_policy_at_every_rate() -> None:
    habits = load_comparator_model().habits
    config = SwitchingConfig()
    sweep = [point / 200 for point in range(201)]
    for rate in (*config.blind_switch, *sweep):
        np.testing.assert_array_equal(
            blind_kernel(habits, rate), np.array([[1 - rate, rate], [1 - rate, rate]])
        )


def test_design_builds_every_blind_arm_from_the_authored_habits() -> None:
    reset_session()
    config = SwitchingConfig()
    tables = policy_tables(load_comparator_model())
    stack = strategy_policies(config, tables, 0.9, 0.0)
    start = len(config.precision) + 1
    for offset, rate in enumerate(config.blind_switch):
        np.testing.assert_array_equal(
            np.take(stack, [start + offset], axis=0).squeeze(axis=0),
            np.array([[1 - rate, rate], [1 - rate, rate]]),
        )
    # A habit that is not the pure action changes the blind arm: the file decides.
    softened = {**tables, "comparator_habit": np.array([[0.75, 0.25], [0.25, 0.75]])}
    other = strategy_policies(config, softened, 0.9, 0.0)
    assert not np.array_equal(
        np.take(stack, [start], axis=0), np.take(other, [start], axis=0)
    )


def test_blind_kernel_refuses_rates_outside_the_unit_interval() -> None:
    habits = load_comparator_model().habits
    for rate in (-0.1, 1.1):
        with pytest.raises(ProbabilityError, match="rate in"):
            _ = blind_kernel(habits, rate)
    with pytest.raises(ProbabilityError, match="stay and switch habits"):
        _ = blind_kernel(np.zeros(2), 0.5)


def test_non_stochastic_habit_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "habit"
    folder.mkdir()
    with pytest.raises(Exception, match=r"sum to one|sums to|probabil"):
        _ = load_comparator_model(
            "edited.md",
            models_dir=edited(folder, "E_switch = [0.0,1.0]", "E_switch = [0.5,1.0]"),
        )


def test_text_parse_refuses_missing_sections_duplicates_and_bad_tables() -> None:
    source = (MODELS / COMPARATOR_MODEL).read_text()
    with pytest.raises(ProbabilityError, match="InitialParameterization"):
        _ = parse_comparator_source("# no sections here\n")
    with pytest.raises(ProbabilityError, match="duplicate"):
        _ = parse_comparator_source(
            source.replace("D = [0.5,0.5]", "D = [0.5,0.5]\nD = [0.5,0.5]")
        )
    with pytest.raises(ProbabilityError, match="not a table"):
        _ = parse_comparator_source(source.replace("D = [0.5,0.5]", "D = [0.5,"))
    with pytest.raises(UpstreamError, match="consecutive"):
        _ = parse_comparator_source(source.replace("A_world1 = [[", "A_world7 = [["))
