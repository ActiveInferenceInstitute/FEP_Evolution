"""Independent closed-form, derivative and initial-condition controls for finite RG."""

from dataclasses import replace
from math import exp, fsum, log, log1p, ulp
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from synthesis.probability import FloatArray, ProbabilityError
from synthesis.renormalization import (
    GeneratorRG,
    generator,
    heterogeneous_generator,
    product_generator,
    renormalize,
)
from synthesis.rg_filtering import FilterTerm, filtering_checks, filtering_diagnostics
from synthesis.rg_hierarchy import (
    hierarchy_diagnostics,
    nested_semigroup_defect,
    nested_semigroup_diagnostics,
)
from synthesis.rg_memory import (
    initial_forcing,
    maximum,
    projection_operators,
    resolved_operators,
)
from synthesis.rg_memory_design import (
    RGMemoryConfig,
    initial_slip_generator,
    load_rg_memory_config,
)
from synthesis.rg_memory_entropy import (
    entropy_checks,
    entropy_diagnostics,
    entropy_summary,
    partition_relative_entropy,
)
from synthesis.rg_memory_export import export_rg_memory
from synthesis.rg_memory_figures import write_rg_memory_figures
from synthesis.rg_memory_report import rg_memory_values
from synthesis.rg_memory_study import run_rg_memory_study
from synthesis.rg_resolvent import schur_transfer
from synthesis.rg_study import RGConfig
from synthesis.rg_volterra import solve_volterra


def _slip(scale: float = 2.0) -> GeneratorRG:
    return renormalize(initial_slip_generator(0.25), (0, 0, 1, 1), time_scale=scale)


def test_generator_conservation_is_relative_to_its_event_clock() -> None:
    rate = 1e-13
    with pytest.raises(ProbabilityError, match="zero column sums"):
        _ = generator([[-rate, rate], [rate, 0]])
    rg = renormalize([[-rate, rate], [rate, -rate]], (0, 1), time_scale=1 / rate)
    np.testing.assert_allclose(rg.projected_kernel(1).sum(axis=0), [1, 1], atol=1e-14)
    assert rg.propagation_error(1) < 1e-14


def test_fast_internal_rates_do_not_hide_slow_mass_leakage() -> None:
    fast = 1e12
    rates = np.array(
        [
            [-fast - 0.5, fast, 0.5, 0],
            [fast, -fast - 0.5, 0, 0.5],
            [1, 0, -fast - 1, fast],
            [0, 1, fast, -fast - 1],
        ]
    )
    with pytest.raises(ProbabilityError, match="zero column sums"):
        _ = generator(rates)
    np.fill_diagonal(rates, [-fast - 1, -fast - 1, -fast - 0.5, -fast - 0.5])
    np.testing.assert_array_equal(generator(rates).sum(axis=0), np.zeros(4))


def test_conservative_mixed_clock_retains_two_half_ulp_rates() -> None:
    fast = 1e12
    slow = ulp(fast) / 2
    diagonal = -(fast + 2 * slow)
    rates = [
        [diagonal, fast, slow, slow],
        [fast, diagonal, slow, slow],
        [slow, slow, diagonal, fast],
        [slow, slow, fast, diagonal],
    ]
    np.testing.assert_array_equal(generator(rates), rates)
    generated = product_generator((slow, slow, fast))
    assert generated.item((0, 0)) == diagonal
    assert all(
        fsum(generated.item((row, column)) for row in range(8)) == 0
        for column in range(8)
    )


def test_zero_memory_does_not_imply_zero_initial_forcing_or_strong_closure() -> None:
    a = 2.0
    ops = projection_operators(_slip(a))
    np.testing.assert_allclose(ops.E, 0, atol=1e-13)
    assert maximum(ops.B) > 0.1
    for time in (0.0, 0.17, 0.63):
        factor = (a / 2) * exp(-4 * a * time)
        np.testing.assert_allclose(
            initial_forcing(ops, [1, 0, 0, 0], time), [factor, -factor], atol=1e-12
        )
        resolved = resolved_operators(ops, time, order=16)
        expected = 0.5 + 0.5 * exp(-4 * a * time) + (a * time / 2) * exp(-4 * a * time)
        assert resolved.exact.item((0, 0)) == pytest.approx(expected, abs=1e-12)
        np.testing.assert_allclose(resolved.convolution, 0, atol=1e-12)
        np.testing.assert_allclose(resolved.residual, 0, atol=1e-12)


def test_lifted_nonstationary_initial_law_has_no_unresolved_initial_forcing() -> None:
    rg = _slip()
    ops = projection_operators(rg)
    initial: FloatArray = ops.L @ np.array([0.8, 0.2])
    assert maximum(initial - rg.stationary) > 0.1
    np.testing.assert_allclose(initial_forcing(ops, initial, 0.19), 0, atol=1e-12)
    actual: FloatArray = ops.C @ expm(0.19 * ops.G) @ initial
    np.testing.assert_allclose(actual, expm(0.19 * ops.A) @ [0.8, 0.2], atol=1e-12)


def test_strong_closure_kills_both_forcing_and_memory_for_all_fine_initial_states() -> (
    None
):
    ops = projection_operators(
        renormalize(product_generator((0.2, 3.0)), (0, 0, 1, 1), time_scale=2.0)
    )
    exact = resolved_operators(ops, 0.37, order=16)
    np.testing.assert_allclose(exact.forcing, 0, atol=1e-12)
    np.testing.assert_allclose(exact.convolution, 0, atol=1e-12)
    np.testing.assert_allclose(exact.exact, expm(0.37 * ops.A) @ ops.C, atol=1e-12)


def test_quadrature_full_law_matches_independent_centered_derivative() -> None:
    ops = projection_operators(
        renormalize(
            heterogeneous_generator(0.2, 3.0, 0.8), (0, 0, 1, 1), time_scale=2.0
        )
    )
    time, step = 0.37, 1e-5
    reference: FloatArray = (
        ops.C @ (expm((time + step) * ops.G) - expm((time - step) * ops.G)) / (2 * step)
    )
    terms = resolved_operators(ops, time, order=32)
    np.testing.assert_allclose(
        terms.markov + terms.forcing + terms.convolution, reference, atol=1e-9
    )
    assert maximum(terms.forcing) > 1e-4 and maximum(terms.convolution) > 1e-4


def test_volterra_solver_recovers_independent_resonant_initial_slip_and_refines() -> (
    None
):
    ops = projection_operators(_slip())
    errors: list[float] = []
    for intervals in (16, 32):
        result = solve_volterra(ops, 0.75, intervals)
        expected: FloatArray = np.array(
            [
                0.5
                + 0.5 * exp(-8 * result.times.item(i))
                + result.times.item(i) * exp(-8 * result.times.item(i))
                for i in range(result.times.size)
            ]
        )
        actual: FloatArray = result.resolved[:, 0, 0]
        errors.append(maximum(actual - expected))
        np.testing.assert_allclose(np.sum(result.resolved, axis=1), 1, atol=1e-12)
        assert not result.resolved.flags.writeable
    assert errors[1] < 0.4 * errors[0]
    omitted = solve_volterra(ops, 0.75, 32, include_forcing=False)
    expected_markov = 0.5 + 0.5 * exp(-8 * 0.75)
    assert omitted.resolved.item((-1, 0, 0)) == pytest.approx(
        expected_markov, abs=0.001
    )


@pytest.mark.parametrize("parameter", [0.2, 1.0, 5.0])
def test_laplace_initial_transfer_matches_closed_form_double_pole(
    parameter: float,
) -> None:
    a = 2.0
    result = schur_transfer(projection_operators(_slip(a)), parameter)
    expected = (
        0.5 / parameter + 0.5 / (parameter + 4 * a) + a / (2 * (parameter + 4 * a) ** 2)
    )
    assert result.initial_direct.item((0, 0)) == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(result.projected, result.markov, atol=1e-12)
    np.testing.assert_allclose(result.projected, result.schur, atol=1e-12)
    np.testing.assert_allclose(
        result.initial_direct, result.initial_factored, atol=1e-12
    )
    assert maximum(result.initial_forcing) > 0


def test_nested_generator_composition_does_not_guarantee_dynamic_closure() -> None:
    arrays = hierarchy_diagnostics(RGConfig(times=(0.13, 0.51)))
    assert maximum(arrays["hierarchy_composition_errors"]) < 1e-12
    assert maximum(arrays["hierarchy_common_clock_error"]) < 1e-12
    assert maximum(arrays["hierarchy_wrong_clock_error"]) > 0.02
    assert maximum(np.take(arrays["hierarchy_autonomous_error"], [0], axis=0)) < 1e-12
    assert maximum(np.take(arrays["hierarchy_autonomous_error"], [1], axis=0)) > 1e-5


def test_nested_semigroup_split_matches_explicit_projections_at_unequal_lags() -> None:
    q = initial_slip_generator(0.25)
    first = renormalize(q, (0, 0, 1, 2), time_scale=2.0)
    second = renormalize(first.coarse, (0, 0, 1), time_scale=3.0)
    direct = renormalize(q, (0, 0, 0, 1), time_scale=6.0)
    after, before = 0.07, 0.11
    total, fine_hidden, intermediate_hidden = nested_semigroup_defect(
        first, second, after, before
    )
    left: FloatArray = direct.aggregation @ expm(6.0 * after * q)
    right: FloatArray = expm(6.0 * before * q) @ direct.lifting
    p1: FloatArray = first.lifting @ first.aggregation
    p2: FloatArray = direct.lifting @ direct.aggregation
    independently_intermediate: FloatArray = (
        second.aggregation
        @ first.projected_kernel(3.0 * after)
        @ (np.eye(3) - second.lifting @ second.aggregation)
        @ first.projected_kernel(3.0 * before)
        @ second.lifting
    )
    np.testing.assert_allclose(fine_hidden, left @ (np.eye(4) - p1) @ right, atol=1e-13)
    np.testing.assert_allclose(
        intermediate_hidden, left @ (p1 - p2) @ right, atol=1e-13
    )
    np.testing.assert_allclose(
        intermediate_hidden, independently_intermediate, atol=1e-13
    )
    assert float(np.linalg.norm(total, ord=1)) / 2 == pytest.approx(
        direct.semigroup_defect(after, before), abs=1e-13
    )
    np.testing.assert_allclose(total, fine_hidden + intermediate_hidden, atol=1e-13)
    for matrix in nested_semigroup_defect(first, second, 0.0, before):
        np.testing.assert_allclose(matrix, 0.0, atol=1e-13)
    with pytest.raises(ProbabilityError, match="first coarse generator"):
        _ = nested_semigroup_defect(first, direct, after, before)
    with pytest.raises(ProbabilityError, match="finite and nonnegative"):
        _ = nested_semigroup_defect(first, second, -1.0, before)


def test_nested_scale_controls_distinguish_both_gaps_from_exact_final_closure() -> None:
    arrays = nested_semigroup_diagnostics(RGConfig())
    rates = arrays["nested_lumpability"]
    assert rates.item((2, 0)) > 1.0
    assert rates.item((2, 1)) < 1e-12
    for term in ("total", "fine_hidden", "intermediate_hidden"):
        values = arrays["nested_semigroup_" + term]
        exact_cases: FloatArray = np.take(values, [0, 2], axis=0)
        coupled_cube: FloatArray = np.take(values, [1], axis=0)
        moran: FloatArray = np.take(values, [3], axis=0)
        assert maximum(exact_cases) < 1e-12
        assert min(maximum(coupled_cube), maximum(moran)) > 1e-5


def test_conditional_kl_respects_empty_blocks_and_exact_lift_recovery() -> None:
    rg = _slip()
    fine, visible, hidden = partition_relative_entropy(rg, [1.0, 0.0, 0.0, 0.0])
    assert fine == pytest.approx(2 * visible)
    assert visible == pytest.approx(hidden)
    recovered: FloatArray = rg.lifting @ np.asarray([1.0, 0.0])
    fine, visible, hidden = partition_relative_entropy(rg, recovered)
    assert fine == pytest.approx(visible)
    assert hidden == pytest.approx(0.0, abs=1e-14)
    with pytest.raises(ProbabilityError, match="fine carrier"):
        _ = partition_relative_entropy(rg, [0.5, 0.5])


def test_visible_kl_can_increase_under_strict_fine_contraction() -> None:
    config = RGConfig(times=(0.125, 0.25))
    settings = RGMemoryConfig()
    arrays = entropy_diagnostics(config, settings)
    terms = entropy_summary(arrays)
    drift = terms["visible_gain"]
    shift = 0.5 * settings.initial_slip_epsilon * 0.25 * exp(-1)
    analytic_kl = (0.5 + shift) * log1p(2 * shift) + (0.5 - shift) * log1p(-2 * shift)
    assert terms["initial_coarse_kl"] == pytest.approx(0, abs=1e-14)
    assert terms["peak_time"] == pytest.approx(config.times[0])
    assert drift > 0 and drift == pytest.approx(float(analytic_kl), abs=1e-13)
    assert terms["fine_contraction"] > 0
    assert terms["hidden_loss"] - terms["fine_contraction"] == pytest.approx(drift)
    assert max(entropy_checks(arrays).values()) < 1e-12


def test_projected_filter_distinguishes_forecast_emission_and_masked_errors() -> None:
    arrays = filtering_diagnostics(RGConfig(times=(0.05, 0.2)), RGMemoryConfig())
    budget = arrays["filter_budget"]
    posterior_loss = 0.65 * log(1.3) + 0.35 * log(0.7)
    exact = np.take(arrays["filter_exact_joint"], [4], axis=0)
    reduced = np.take(arrays["filter_reduced_joint"], [4], axis=0)
    exact_initial = np.take(exact, [0], axis=1).reshape(2, 2)
    reduced_initial = np.take(reduced, [0], axis=1).reshape(2, 2)
    np.testing.assert_allclose(exact_initial, [[0.325, 0.175], [0.175, 0.325]])
    np.testing.assert_allclose(reduced_initial, np.full((2, 2), 0.25))
    assert budget.item((4, 0, FilterTerm.POSTERIOR)) == pytest.approx(posterior_loss)
    assert budget.item((1, 1, FilterTerm.FORECAST)) > 0
    assert budget.item((2, 1, FilterTerm.EMISSION)) > 0
    assert max(filtering_checks(arrays).values()) < 1e-12


def test_retained_study_exports_real_arrays_figures_and_registry_values(
    tmp_path: Path,
) -> None:
    result = run_rg_memory_study(
        RGConfig(times=(0.13, 0.51), population_size=4),
        RGMemoryConfig(intervals=16, quadrature_order=16),
    )
    assert all(value < 1e-8 for _, value in result.checks)
    assert all(not values.flags.writeable for _, values in result.arrays)
    assert {case.case for case in result.cases} == {
        "exact",
        "heterogeneous",
        "initial_slip",
        "moran",
    }
    _ = export_rg_memory(result, tmp_path / "study")
    paths = write_rg_memory_figures(result, tmp_path / "figures")
    assert {path.name for path in paths} == {
        f"{stem}.{suffix}"
        for stem in (
            "rg-memory-initial-forcing",
            "rg-nested-semigroup",
            "rg-information-budget",
            "rg-filtering-budget",
            "rg-survival-conditioning",
        )
        for suffix in ("pdf", "png", "svg")
    }
    assert {value.key for value in rg_memory_values(result)} >= {
        "rg_memory.table",
        "rg_memory.configuration",
        "rg_memory.initial_slip_analytic_law_error",
        "rg_memory.nested.table",
        "rg_memory.nested_semigroup_identity_error",
        "rg_memory.entropy_chain_rule_error",
        "rg_memory.entropy.visible_gain",
        "rg_memory.filtering.table",
        "rg_memory.filtering.masked_posterior",
    }
    with pytest.raises(FileExistsError):
        _ = export_rg_memory(result, tmp_path / "study")


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_invalid_time_and_laplace_parameters_refuse_without_repair(
    value: float,
) -> None:
    ops = projection_operators(_slip())
    with pytest.raises(ProbabilityError):
        _ = resolved_operators(ops, value)
    with pytest.raises(ProbabilityError):
        _ = schur_transfer(ops, value)


def test_invalid_initial_projection_and_work_domains_are_explicit(
    tmp_path: Path,
) -> None:
    rg = _slip()
    with pytest.raises(ProbabilityError):
        _ = projection_operators(replace(rg, time_scale=0.0))
    with pytest.raises(ProbabilityError):
        _ = initial_forcing(projection_operators(rg), [0.5, 0.5], 0.1)
    with pytest.raises(ProbabilityError):
        _ = schur_transfer(projection_operators(rg), 0.0)
    with pytest.raises(ProbabilityError):
        _ = solve_volterra(projection_operators(rg), 0.0, 16)
    with pytest.raises(ProbabilityError):
        _ = resolved_operators(projection_operators(rg), 0.1, order=2)
    with pytest.raises(ProbabilityError):
        _ = run_rg_memory_study(RGConfig(population_size=64), RGMemoryConfig())
    path = tmp_path / "invalid.json"
    _ = path.write_text('{"laplace_parameters":[0.0]}')
    with pytest.raises(ProbabilityError):
        _ = load_rg_memory_config(path)


def test_standalone_producer_preserves_an_occupied_destination(tmp_path: Path) -> None:
    from scripts.run_rg_memory import main

    directory = tmp_path / "existing"
    directory.mkdir()
    marker = directory / "keep.txt"
    _ = marker.write_text("original work")
    with pytest.raises(SystemExit):
        _ = main(["--output-dir", str(directory)])
    assert marker.read_text() == "original work"


def test_standalone_producer_records_a_failure_without_reporting_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json
    from typing import cast

    from scripts import run_rg_memory

    def failing_figures(*_: object) -> None:
        raise RuntimeError("probe")

    # Given figure writing that fails after the study and export succeed.
    monkeypatch.setattr(run_rg_memory, "write_rg_memory_figures", failing_figures)
    destination = tmp_path / "fresh"
    # When the producer runs into a fresh destination.
    status = run_rg_memory.main(["--output-dir", str(destination)])
    # Then it returns nonzero, prints no success path and leaves a failure receipt.
    assert status == 1
    assert str(destination) not in capsys.readouterr().out
    receipt = cast(
        "dict[str, object]",
        json.loads((destination / run_rg_memory.FAILURE_RECEIPT).read_text()),
    )
    assert receipt["success"] is False
    assert (receipt["stage"], receipt["error_type"], receipt["error"]) == (
        "figures",
        "RuntimeError",
        "probe",
    )
    assert receipt["local_sources"]


def test_event_support_domains_and_extended_real_budgets() -> None:
    from synthesis.rg_filtering import supported_joint_information_budget
    from synthesis.rg_survival import SupportStatus, event_information_budget

    for p, q, status in (
        ([0, 0, 1], [0, 0, 1], SupportStatus.EXACT_ZERO_EVIDENCE),
        ([0, 0, 1], [0.2, 0.1, 0.7], SupportStatus.EXACT_ZERO_EVIDENCE),
        ([0.2, 0.1, 0.7], [0, 0, 1], SupportStatus.DISJOINT_SUPPORT_INFINITE_KL),
        ([0.2, 0.1, 0.7], [0, 0.3, 0.7], SupportStatus.DISJOINT_SUPPORT_INFINITE_KL),
    ):
        result = event_information_budget(np.array(p), np.array(q))
        assert result.status is status
        assert not np.any(
            np.isnan(
                [result.joint_kl, result.evidence_kl, result.conditional_contribution]
            )
        )
        if sum(p[:2]) == 0 or sum(q[:2]) == 0:
            assert result.conditional_kl is None
    for p, q in (
        ([[1, 0], [0, 0]], [[1, 0], [0, 0]]),
        ([[1, 0], [0, 0]], [[0, 0], [0, 1]]),
        ([[0.5, 0], [0.5, 0]], [[1, 0], [0, 0]]),
    ):
        result = supported_joint_information_budget(np.array(p), np.array(q))
        assert not np.any(np.isnan(result.values))
        assert result.undefined_forecast_rows or result.undefined_evidence_rows
        assert result.values[0] == result.values[1] + result.values[2]
        assert result.values[0] == result.values[3] + result.values[4]
    with pytest.raises(ProbabilityError):
        _ = supported_joint_information_budget(np.ones(2), np.ones(2))


def test_point_masses_characterize_event_preservation_and_matched_readout() -> None:
    from synthesis.rg_survival import check_event_preservation, survival_diagnostics

    p = np.array(
        [[0.75, 0, 0.25, 0], [0, 0.75, 0, 0.25], [0.25, 0, 0.75, 0], [0, 0.25, 0, 0.75]]
    )
    c = np.array([[1, 1, 0, 0], [0, 0, 1, 1.0]])
    l = c.T / 2
    closed = check_event_preservation(p, np.full(4, 0.7), c, l)
    assert (
        closed.movement_defect == closed.rowwise_defect == closed.point_mass_defect == 0
    )
    for lag in (1, 2, 4):
        result = check_event_preservation(
            p, np.array([0.9, 0.5, 0.9, 0.5]), c, l, lag=lag
        )
        assert result.rowwise_defect == result.point_mass_defect
        assert result.rowwise_defect > 0.01
        assert result.likelihood_defect > 0.1
        assert result.conditional_defect == pytest.approx(0, abs=1e-15)
    empty = check_event_preservation(p, np.zeros(4), c, l)
    assert empty.conditional_defect is None and empty.zero_evidence_preparations == (
        0,
        1,
        2,
        3,
    )
    arrays = survival_diagnostics()
    np.testing.assert_allclose(
        np.take(
            np.take(arrays["survival_exact_law"], [3], axis=0).squeeze(axis=0),
            [2],
            axis=0,
        ).ravel(),
        np.array([810, 486, 304]) / 1600,
        atol=1e-15,
    )
    assert np.max(np.abs(arrays["survival_budget"][3, :, 2])) < 1e-15
    assert np.all(arrays["survival_budget"][3, 1:, 1] > 0)
    for args in (
        (p, np.ones(3), c, l),
        (p, np.ones(4), c, l * 2),
        (p, np.ones(4), c, l),
    ):
        with pytest.raises(ProbabilityError):
            _ = check_event_preservation(*args, lag=0)


def test_fixed_lag_cycle_preservation_does_not_certify_coarse_iteration() -> None:
    from synthesis.rg_survival import (
        check_event_preservation,
        survival_checks,
        survival_diagnostics,
    )

    cycle = np.array([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.0]])
    c = np.array([[1, 1, 0, 0], [0, 0, 1, 1.0]])
    result = check_event_preservation(cycle, np.full(4, 0.75), c, c.T / 2, lag=2)
    assert (
        result.rowwise_defect == result.point_mass_defect == result.movement_defect == 0
    )
    assert result.likelihood_defect == result.conditional_defect == 0
    assert result.lagged_kernel_defect == result.iterated_rowwise_defect == 9 / 32
    assert result.iterated_likelihood_defect == 0
    assert result.iterated_conditional_defect == 0.5
    assert result.decomposition_error == 0
    assert result.iterated_positive_preparations == 4
    assert result.iterated_zero_evidence_preparations == ()

    arrays = survival_diagnostics()
    # Enumerate every two-step fine path with rational arithmetic, independently
    # of the production matrix powers and its own path oracle.
    from fractions import Fraction
    from itertools import product

    masses = [Fraction(0), Fraction(0)]
    for middle, endpoint in product(range(4), repeat=2):
        if middle == 1 and endpoint == 2:
            masses[endpoint // 2] += Fraction(3, 4) ** 2
    expected = np.array([float(m) for m in (*masses, 1 - sum(masses))])
    fine_at_two: FloatArray = np.take(
        np.take(arrays["survival_exact_law"], [4], axis=0), [2], axis=1
    ).ravel()
    lagged_at_two: FloatArray = np.take(
        np.take(arrays["survival_lagged_law"], [4], axis=0), [2], axis=1
    ).ravel()
    reduced_at_two: FloatArray = np.take(
        np.take(arrays["survival_reduced_law"], [4], axis=0), [2], axis=1
    ).ravel()
    np.testing.assert_array_equal(fine_at_two, expected)
    np.testing.assert_array_equal(lagged_at_two, expected)
    np.testing.assert_array_equal(reduced_at_two, [9 / 32, 9 / 32, 7 / 16])
    np.testing.assert_allclose(
        arrays["survival_total_defect"],
        arrays["survival_preparation_defect"] + arrays["survival_iteration_defect"],
        atol=1e-15,
        rtol=0,
    )
    assert max(survival_checks(arrays).values()) < 1e-12


@pytest.mark.parametrize("weight", [-0.01, 1.01, float("inf"), float("nan")])
def test_event_checker_rejects_values_outside_probability_domain(weight: float) -> None:
    from synthesis.rg_survival import check_event_preservation

    with pytest.raises(ProbabilityError, match="event probabilities"):
        _ = check_event_preservation(
            np.eye(2), np.array([weight, 0.5]), np.eye(2), np.eye(2)
        )


def test_iterated_event_checker_preserves_undefined_conditional_domain() -> None:
    from synthesis.rg_survival import check_event_preservation

    result = check_event_preservation(
        np.eye(2), np.zeros(2), np.eye(2), np.eye(2), lag=2
    )
    assert result.iterated_conditional_defect is None
    assert result.iterated_positive_preparations == 0
    assert result.iterated_zero_evidence_preparations == (0, 1)
    assert result.iterated_rowwise_defect == result.decomposition_error == 0
