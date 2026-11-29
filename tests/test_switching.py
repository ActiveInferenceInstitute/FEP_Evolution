"""Native execution and independent finite growth/conditioning controls."""

import os
import re
from hashlib import sha256
from itertools import product
from math import exp, log
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from synthesis.active_inference import CategoricalModel
from synthesis.gnn_runtime import runtime_receipt
from synthesis.probability import FloatArray
from synthesis.switching import run_switching
from synthesis.switching_config import SwitchingConfig, load_switching_config
from synthesis.switching_controller import native_switching_tables
from synthesis.switching_export import export_switching
from synthesis.switching_figures import write_switching_figures
from synthesis.switching_growth import (
    history_law,
    offspring_matrices,
    path_growth,
    reference_growth,
    sampled_histories,
)
from synthesis.switching_report import switching_values
from synthesis.switching_types import SwitchingResult
from synthesis.upstream import load_gnn_model

ROOT = Path(__file__).resolve().parents[1]


def _blind(rate: float) -> FloatArray:
    return np.array([[1 - rate, rate], [1 - rate, rate]])


def test_offspring_matrix_is_the_sum_of_private_cue_and_action_events() -> None:
    policy: FloatArray = np.array([[0.8, 0.2], [0.35, 0.65]])
    matrix = offspring_matrices(policy, 0.7, 0.2, 1.8, 0.4)
    expected: FloatArray = np.zeros((2, 2, 2))
    for environment, inherited, cue, action in product(range(2), repeat=4):
        cue_law = (0.7, 0.3) if environment == inherited else (0.3, 0.7)
        expressed = inherited if action == 0 else 1 - inherited
        expected[environment, expressed, inherited] += (
            cue_law[cue]
            * policy.item((cue, action))
            * (1.8 if expressed == environment else 0.4)
            * exp(-0.2 * action)
        )
    np.testing.assert_allclose(matrix, expected, rtol=0, atol=1e-15)
    # Offspring matrices are positive mass growth operators, not stochastic kernels.
    assert not np.allclose(np.sum(matrix, axis=1), 1)


@pytest.mark.parametrize("persistence", [0.0, 0.2, 0.5, 0.9, 1.0])
def test_history_law_and_independent_scalar_branching_agree(persistence: float) -> None:
    histories, probability = history_law(5, persistence)
    assert float(np.sum(probability)) == pytest.approx(1)
    matrix = offspring_matrices(_blind(0.2), 0.7, 0.15, 1.8, 0.4)
    actual = float(probability @ path_growth(matrix, histories))
    assert actual == pytest.approx(reference_growth(matrix, 5, persistence), abs=1e-14)
    if persistence in (0.0, 1.0):
        assert np.count_nonzero(probability) == 2


def test_fair_diversification_recovers_deterministic_mean_offspring_growth() -> None:
    matrix = offspring_matrices(_blind(0.5), 0.5, 0.0, 1.8, 0.4)
    histories, _ = history_law(6, 0.5)
    np.testing.assert_allclose(
        path_growth(matrix, histories), log(1.1), rtol=0, atol=1e-14
    )
    # Independent environments favor diversification over static inherited specialists.
    static = offspring_matrices(_blind(0.0), 0.5, 0.0, 1.8, 0.4)
    assert reference_growth(matrix, 6, 0.5) > reference_growth(static, 6, 0.5) + 0.02


def test_persistent_environment_is_a_nontrivial_counterexample_to_universal_fair_switching() -> (
    None
):
    fair = offspring_matrices(_blind(0.5), 0.5, 0.0, 1.8, 0.4)
    static = offspring_matrices(_blind(0.0), 0.5, 0.0, 1.8, 0.4)
    expected = log(0.5 * (1.8**6 + 0.4**6)) / 6
    assert reference_growth(static, 6, 1.0) == pytest.approx(expected)
    assert expected > reference_growth(fair, 6, 1.0) + 0.2


def test_neutrality_and_private_cue_marginalization_are_exact() -> None:
    asymmetric: FloatArray = np.array([[0.9, 0.1], [0.4, 0.6]])
    histories, _ = history_law(4, 0.5)
    neutral = offspring_matrices(asymmetric, 0.83, 0.0, 1.0, 1.0)
    np.testing.assert_allclose(path_growth(neutral, histories), 0, rtol=0, atol=1e-14)
    actual = offspring_matrices(asymmetric, 0.5, 0.1, 1.8, 0.4)
    blind = offspring_matrices(_blind(0.35), 0.5, 0.1, 1.8, 0.4)
    np.testing.assert_allclose(actual, blind, rtol=0, atol=1e-15)


def test_same_uniforms_couple_environmental_arms_without_action_feedback() -> None:
    uniforms: FloatArray = np.array([[0.2, 0.1, 0.7, 0.8], [0.8, 0.3, 0.6, 0.1]])
    np.testing.assert_array_equal(
        sampled_histories(uniforms, 1.0), [[0, 0, 0, 0], [1, 1, 1, 1]]
    )
    np.testing.assert_array_equal(
        sampled_histories(uniforms, 0.0), [[0, 1, 0, 1], [1, 0, 1, 0]]
    )


@pytest.fixture
def native_result() -> SwitchingResult:
    config = SwitchingConfig(
        horizon=4, replicates=32, persistence=(0.5, 0.9), world_reliability=(0.5, 0.9)
    )
    return run_switching(config, model_path=ROOT / "models/phenotypic_switching.md")


def test_real_native_controller_is_source_bound_and_cache_counts_are_honest(
    native_result: SwitchingResult, tmp_path: Path
) -> None:
    result = native_result
    assert (result.execution.posterior_calls, result.execution.action_score_calls) == (
        2,
        4,
    )
    assert result.native == runtime_receipt()
    assert result.native.revision == result.source.revision
    assert (
        result.model_sha256
        == sha256((ROOT / "models/phenotypic_switching.md").read_bytes()).hexdigest()
    )
    arrays = dict(result.arrays)
    assert all(not array.flags.writeable for array in arrays.values())
    assert result.summary.enumeration_error < 1e-12
    assert result.summary.preference_policy_error < 1e-12
    assert result.summary.zero_precision_error == 0
    assert result.summary.uninformative_cue_error < 1e-12
    for residual in (
        result.summary.posterior_selection_error,
        result.summary.vfe_attainment_error,
        result.summary.policy_selection_error,
        result.summary.raw_score_shift_error,
        result.summary.agent_output_factorization_error,
    ):
        assert residual < 1e-12
    np.testing.assert_allclose(
        arrays["controller_scores"], -arrays["reference_efe"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        np.sum(arrays["agent_action_state_joint"], axis=(2, 3)), 1, rtol=0, atol=1e-12
    )
    assert arrays["raw_utility_log_normalizer"].item(0) == pytest.approx(
        log(1 + exp(1))
    )
    assert arrays["native_policies"].item((2, 0, 1)) < 0.1
    assert arrays["native_policies"].item((2, 1, 1)) > 0.9
    # Cue improvement does not retroactively alter the authored GNN likelihood.
    np.testing.assert_array_equal(arrays["model_A"], [[0.9, 0.1], [0.1, 0.9]])
    exported = export_switching(
        result, tmp_path / "switching", local_sources=(("fixture", "a" * 64),)
    )
    assert (
        exported.arrays_sha256
        == sha256((tmp_path / "switching/arrays.npz").read_bytes()).hexdigest()
    )
    assert len(write_switching_figures(result, tmp_path / "figures")) == 3
    assert {value.key for value in switching_values(result)} >= {
        "switching.table",
        "switching.enumeration_error",
        "switching.native_score_calls",
    }
    # The refined blind optimum reproduces every declared grid rate, so it can
    # only match or exceed the coarse-grid optimum in each regime.
    from synthesis.switching_report import blind_growth, blind_refinement

    refined = blind_refinement(result)
    native_count = len(result.config.precision)
    blind_grid = arrays["exact_growth"][:, native_count + 1 : -1]
    for regime in range(result.summary.regime_count):
        for column, rate in enumerate(result.config.blind_switch):
            assert blind_growth(result, regime, rate) == pytest.approx(
                blind_grid.item(regime, column), abs=1e-12
            )
    shortfall = refined[:, 1] - blind_grid.max(axis=1)
    assert np.all(shortfall >= -1e-12)
    assert np.all((refined[:, 0] >= 0) & (refined[:, 0] <= 1))
    rendered = {value.key: value.rendered for value in switching_values(result)}
    assert float(rendered["switching.max_blind_grid_shortfall"]) == pytest.approx(
        float(shortfall.max()), abs=1e-6
    )
    # The native side is refined likewise: the local softmax reproduces the
    # retained policies, and the fine precision grid can only match or exceed
    # the coarse-grid optimum within the declared range.
    from synthesis.switching_report import (
        native_growth,
        native_policy_at,
        native_reconstruction_error,
        native_refinement,
    )

    assert native_reconstruction_error(result) < 1e-12
    for index, precision in enumerate(result.config.precision):
        np.testing.assert_allclose(
            native_policy_at(result, precision),
            np.take(arrays["native_policies"], [index], axis=0).squeeze(axis=0),
            rtol=0,
            atol=1e-12,
        )
        for regime in range(result.summary.regime_count):
            assert native_growth(result, regime, precision) == pytest.approx(
                arrays["exact_growth"].item(regime, index), abs=1e-12
            )
    native_refined = native_refinement(result)
    native_best = arrays["exact_growth"][:, :native_count].max(axis=1)
    native_shortfall = native_refined[:, 1] - native_best
    assert np.all(native_shortfall >= -1e-12)
    assert np.all(
        (native_refined[:, 0] >= 0)
        & (native_refined[:, 0] <= max(result.config.precision))
    )
    both = native_refined[:, 1] - refined[:, 1]
    assert float(rendered["switching.max_native_grid_shortfall"]) == pytest.approx(
        float(native_shortfall.max()), abs=1e-6
    )
    assert float(
        rendered["switching.best_native_minus_blind_both_refined"]
    ) == pytest.approx(float(both.max()), abs=1e-6)
    assert float(
        rendered["switching.worst_native_minus_blind_both_refined"]
    ) == pytest.approx(float(both.min()), abs=1e-6)
    header, _, *rows = rendered["switching.table"].splitlines()
    assert header.count("|") == 10 and len(rows) == result.summary.regime_count
    for row in rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        exact_contrast, access = float(cells[5]), float(cells[8])
        assert access == pytest.approx(max(exact_contrast, 0.0), abs=1e-6)
        assert all(re.fullmatch(r"-?\d+\.\d{6}", cells[i]) for i in range(5, 9))
        assert "-0.000000" not in cells
    with pytest.raises(FileExistsError):
        _ = export_switching(result, tmp_path / "switching")


def test_native_coordinate_contract_rejects_a_physical_environment_transition() -> None:
    root = Path(os.environ["GNN_ROOT"])
    model = load_gnn_model(ROOT / "models/phenotypic_switching.md", root)
    wrong: FloatArray = np.full((2, 2, 2), 0.5)
    with pytest.raises(ValueError, match="retain/switch"):
        _ = native_switching_tables(
            SwitchingConfig(), CategoricalModel(model.A, wrong, model.C, model.D)
        )


def test_config_requires_declared_negative_controls_and_bounded_work() -> None:
    assert load_switching_config(ROOT / "config/switching.json").horizon == 8
    for change in (
        {"horizon": 11},
        {"precision": (2.0,)},
        {"world_reliability": (0.9,)},
        {"blind_switch": ()},
        {"switch_cost": (0.25,)},
        {"match_offspring": 0.1},
    ):
        with pytest.raises(ValidationError):
            _ = SwitchingConfig.model_validate(change)
