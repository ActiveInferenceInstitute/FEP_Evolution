"""Independent finite identities, nonpotential flow, and native controller figures."""

import os
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image
from scipy.special import xlogy

import synthesis.information_atlas as atlas_module
from synthesis.atlas_figures import information_figure, write_atlas_figures
from synthesis.gnn_runtime import reset_session, runtime_receipt
from synthesis.information_atlas import run_controller_atlas, run_information_atlas
from synthesis.probability import ProbabilityError
from synthesis.upstream import load_gnn_model


@pytest.fixture(scope="module")
def atlas():
    return run_information_atlas(points=5, time_points=41)


def _binary_kl(first, reference):
    return xlogy(first, first / reference) + xlogy(
        1 - first, (1 - first) / (1 - reference)
    )


def _binary_entropy(first):
    return -xlogy(first, first) - xlogy(1 - first, 1 - first)


def test_selection_surfaces_match_closed_form_binary_reweighting(atlas):
    values = dict(atlas.arrays)
    prior = values["prior"][:, None]
    weights = np.exp(values["log_weight_ratio"])[None, :]
    selected = prior * weights / (prior * weights + 1 - prior)
    np.testing.assert_allclose(values["selected_probability"], selected, atol=1e-14)
    np.testing.assert_allclose(
        values["selection_kl"], _binary_kl(selected, prior), atol=1e-14
    )
    np.testing.assert_allclose(
        values["entropy_change"],
        _binary_entropy(selected) - _binary_entropy(prior),
        atol=1e-14,
    )
    neutral = np.flatnonzero(values["log_weight_ratio"] == 0).item()
    np.testing.assert_allclose(values["selected_probability"][:, neutral], prior[:, 0])
    np.testing.assert_allclose(values["selection_kl"][:, neutral], 0, atol=1e-14)
    np.testing.assert_allclose(values["entropy_change"][:, neutral], 0, atol=1e-14)
    assert values["entropy_change"].min() < 0 < values["entropy_change"].max()


def test_variational_gap_keeps_zero_mass_endpoint_conventions(atlas):
    values = dict(atlas.arrays)
    candidate = values["candidate"]
    np.testing.assert_allclose(
        values["variational_gap"], _binary_kl(candidate, 0.4), atol=1e-14
    )
    assert values["variational_gap"][0] == pytest.approx(-np.log(0.6))
    assert values["variational_gap"][-1] == pytest.approx(-np.log(0.4))
    assert np.min(values["variational_gap"]) >= -1e-14


def test_one_common_binary_channel_contracts_then_erases_information(atlas):
    values = dict(atlas.arrays)
    prior = np.array([0.2, 0.5, 0.8])[:, None]
    selected = 4 * prior / (1 + 3 * prior)
    noise = values["channel_noise"][None, :]
    transmitted_prior = (1 - 2 * noise) * prior + noise
    transmitted_selected = (1 - 2 * noise) * selected + noise
    np.testing.assert_allclose(
        values["channel_kl"],
        _binary_kl(transmitted_selected, transmitted_prior),
        atol=1e-14,
    )
    assert np.all(values["channel_kl"][:, 0] > 0)
    assert np.all(np.diff(values["channel_kl"], axis=1) <= 1e-13)
    np.testing.assert_allclose(values["channel_kl"][:, -1], 0, atol=1e-14)


def test_transmission_surface_matches_direct_descendant_mean(atlas):
    values = dict(atlas.arrays)
    prior = values["prior"][:, None]
    swap = values["swap_probability"][None, :]
    selected = 2 * prior / (1 + prior)
    descendant = (1 - 2 * swap) * selected + swap
    # Fitness values are (2,1), so a first-type frequency x has mean 1+x.
    expected_change = descendant - prior
    np.testing.assert_allclose(
        values["net_fixed_fitness_change"], expected_change, atol=1e-14
    )
    middle = len(values["prior"]) // 2
    assert values["net_fixed_fitness_change"][middle, 0] == pytest.approx(1 / 6)
    assert values["net_fixed_fitness_change"][middle, -1] == pytest.approx(-1 / 6)


def test_rps_trajectories_preserve_both_invariants_without_stationarity(atlas):
    values = dict(atlas.arrays)
    payoff = values["rps_payoff"]
    path = values["rps_trajectory"]
    initial = np.array([[0.65, 0.2, 0.15], [0.45, 0.3, 0.25]])
    np.testing.assert_array_equal(payoff.T, -payoff)
    np.testing.assert_array_equal(payoff.sum(axis=0), 0)
    np.testing.assert_array_equal(path[:, 0], initial)
    assert path.shape == (2, 41, 3)
    assert np.all(np.isfinite(path)) and np.all(path > 0)
    np.testing.assert_allclose(path.sum(axis=2), 1, atol=1e-9)
    np.testing.assert_allclose(
        np.prod(path, axis=2),
        np.broadcast_to(np.prod(initial, axis=1)[:, None], (2, 41)),
        atol=1e-8,
    )
    fitness = path @ payoff.T
    np.testing.assert_allclose(np.sum(path * fitness, axis=2), 0, atol=1e-14)
    assert np.all(np.ptp(path, axis=1) > 0.05)
    assert values["rps_time"][0] == 0 and values["rps_time"][-1] == 80
    assert np.all(np.diff(values["rps_time"]) > 0)
    assert all(np.isfinite(value) and value < 1e-7 for _, value in atlas.checks)


def test_native_integrator_receives_known_replicator_derivative_and_output_is_unmodified(
    monkeypatch,
):
    native_solver = atlas_module.solve_ivp
    derivatives = []
    unmodified_paths = []

    def observe_solver(rhs, interval, initial, **settings):
        derivatives.append(rhs(interval[0], initial).copy())
        result = native_solver(rhs, interval, initial, **settings)
        unmodified_paths.append(result.y.T.copy())
        return result

    monkeypatch.setattr(atlas_module, "solve_ivp", observe_solver)
    result = run_information_atlas(points=5, time_points=41)
    np.testing.assert_allclose(
        derivatives,
        [[-0.0325, 0.1, -0.0675], [-0.0225, 0.06, -0.0375]],
        atol=1e-15,
    )
    np.testing.assert_array_equal(
        dict(result.arrays)["rps_trajectory"], np.stack(unmodified_paths)
    )


def test_retained_numeric_arrays_are_read_only(atlas):
    for _, array in atlas.arrays:
        assert array.dtype == np.float64 and not array.flags.writeable
        with pytest.raises(ValueError):
            array.flat[0] = 0


@pytest.mark.parametrize("points", [4, 202, True, 5.0, "5", None])
def test_unbounded_or_ambiguous_spatial_grids_refuse(points):
    with pytest.raises(ProbabilityError, match="atlas points"):
        run_information_atlas(points=points, time_points=41)


@pytest.mark.parametrize("time_points", [19, 5002, True, 41.0, "41", None])
def test_unbounded_or_ambiguous_time_grids_refuse(time_points):
    with pytest.raises(ProbabilityError, match="time points"):
        run_information_atlas(points=5, time_points=time_points)


def test_failed_integration_cannot_emit_a_successful_atlas(monkeypatch):
    monkeypatch.setattr(
        atlas_module,
        "solve_ivp",
        lambda *args, **kwargs: SimpleNamespace(success=False),
    )
    with pytest.raises(ProbabilityError, match="integration failed"):
        run_information_atlas(points=5, time_points=41)


def test_nominal_success_with_nonfinite_states_is_unavailable(monkeypatch):
    def nonfinite_solver(_rhs, _interval, _initial, **settings):
        return SimpleNamespace(
            success=True, y=np.full((3, len(settings["t_eval"])), np.nan)
        )

    monkeypatch.setattr(atlas_module, "solve_ivp", nonfinite_solver)
    with pytest.raises(ProbabilityError):
        run_information_atlas(points=5, time_points=41)


def test_heatmap_cells_are_centered_on_the_evaluated_grid(atlas, monkeypatch, tmp_path):
    figures = []

    def capture(figure, _output, _stem):
        figures.append(figure)
        return ()

    monkeypatch.setattr("synthesis.atlas_figures.save_figure", capture)
    before = set(plt.get_fignums())
    try:
        information_figure(atlas, tmp_path)
        values = dict(atlas.arrays)
        axis = figures[0].axes[0]
        if axis.images:
            artist = axis.images[0]
            left, right, bottom, top = artist.get_extent()
            xstep = (right - left) / len(values["log_weight_ratio"])
            ystep = (top - bottom) / len(values["prior"])
            xcenters = left + xstep * (0.5 + np.arange(len(values["log_weight_ratio"])))
            ycenters = bottom + ystep * (0.5 + np.arange(len(values["prior"])))
        else:
            artist = axis.collections[0]
            coordinates = artist.get_coordinates()
            xcenters = (coordinates[0, :-1, 0] + coordinates[0, 1:, 0]) / 2
            ycenters = (coordinates[:-1, 0, 1] + coordinates[1:, 0, 1]) / 2
        np.testing.assert_allclose(xcenters, values["log_weight_ratio"], atol=1e-14)
        np.testing.assert_allclose(ycenters, values["prior"], atol=1e-14)
        np.testing.assert_allclose(
            np.asarray(artist.get_array()).ravel(), values["selection_kl"].ravel()
        )
        curve = figures[0].axes[2].lines[0]
        np.testing.assert_array_equal(curve.get_xdata(), values["candidate"])
        np.testing.assert_allclose(
            curve.get_ydata(), _binary_kl(values["candidate"], 0.4), atol=1e-14
        )
    finally:
        for figure in figures:
            plt.close(figure)
    assert set(plt.get_fignums()) == before


@pytest.fixture(scope="module")
def native_controller():
    upstream = os.environ.get("GNN_ROOT")
    if not upstream:
        pytest.skip("GNN_ROOT is required for actual upstream controller execution")
    path = Path(__file__).resolve().parents[1] / "models/evolution_environment.md"
    reset_session(upstream)
    try:
        model = load_gnn_model(path, upstream)
        controller = run_controller_atlas(model)
        receipt = runtime_receipt()
        yield model, controller, receipt
    finally:
        reset_session()


@pytest.mark.integration
def test_controller_atlas_executes_real_gnn_and_preserves_probability_roles(
    native_controller,
):
    model, controller, receipt = native_controller
    values = dict(controller.arrays)
    expected = model.A * model.D[None, :]
    expected /= expected.sum(axis=1)[:, None]
    np.testing.assert_allclose(values["controller_beliefs"], expected, atol=1e-13)
    policy = values["controller_policies"]
    assert policy.shape == (4, 3, 2)
    np.testing.assert_allclose(policy.sum(axis=2), 1, atol=1e-13)
    np.testing.assert_allclose(policy[0], 0.5, atol=1e-14)
    scores = values["controller_efe"]
    for index, precision in enumerate(values["controller_precision"]):
        odds = np.exp(-precision * (scores[:, 1] - scores[:, 0]))
        np.testing.assert_allclose(
            policy[index, :, 1] / policy[index, :, 0], odds, rtol=1e-12
        )
    np.testing.assert_array_equal(values["model_C"], model.C)
    np.testing.assert_array_equal(values["model_D"], model.D)
    assert sum(row.posterior_calls for row in receipt.models) >= 3
    assert sum(row.action_score_calls for row in receipt.models) > 0
    for _, array in controller.arrays:
        assert np.all(np.isfinite(array)) and not array.flags.writeable


@pytest.mark.integration
def test_all_atlas_exports_decode_and_close_figures(atlas, native_controller, tmp_path):
    _, controller, _ = native_controller
    before = set(plt.get_fignums())
    paths = write_atlas_figures(atlas, controller, tmp_path)
    assert len(paths) == 12 and len(set(paths)) == 12
    assert set(plt.get_fignums()) == before
    assert {path.suffix for path in paths} == {".png", ".svg", ".pdf"}
    for path in paths:
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.load()
                assert min(image.size) >= 1200
                assert image.info["dpi"][0] == pytest.approx(300, abs=0.01)
        elif path.suffix == ".svg":
            assert ElementTree.parse(path).getroot().tag.endswith("svg")
        else:
            data = path.read_bytes()
            assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
