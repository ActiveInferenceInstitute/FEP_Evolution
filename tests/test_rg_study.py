"""Real configured study integration and falsifiable study controls."""

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.linalg import expm

from synthesis.rg_study import RGConfig, load_rg_config, run_rg_study


def test_study_when_configured_reproduces_closed_and_unclosed_dynamics(tmp_path):
    # Given: checked-in experiment configuration, not fitted held-out times.
    config = load_rg_config(Path("config/renormalization.json"))
    # When: execute and persist the real study.
    result = run_rg_study(config)
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(result.summary))
    np.savez(tmp_path / "arrays.npz", **result.arrays)
    # Then: exact closure succeeds while two distinct negative controls fail it.
    saved = json.loads(path.read_text())
    assert saved["exact_max_prediction_tv"] < 1e-11
    assert saved["nonlumpable_max_prediction_tv"] > 0.01
    assert saved["moran_max_prediction_tv"] > 0.5
    assert saved["composition_generator_error"] < 1e-12
    np.testing.assert_allclose(
        result.arrays["level2_eigenvalues"], [-1.6, 0], atol=1e-12
    )
    assert len(saved["source_sha256"]["renormalization.py"]) == 64


def test_generator_defect_bound_covers_every_evaluated_forecast_error():
    # Given: the configured reductions and an independent defect calculation.
    config = load_rg_config(Path("config/renormalization.json"))
    result = run_rg_study(config)
    fine = result.arrays["moran_generator"]
    coarse = result.arrays["moran_coarse_generator"]
    half = config.population_size // 2
    aggregation = np.array(
        [[float((k > half) == bool(b)) for k in range(fine.shape[0])] for b in (0, 1)]
    )
    defect = config.time_scale * aggregation @ fine - coarse @ aggregation
    norm = float(np.abs(defect).sum(axis=0).max())
    # Then: the recorded norm matches, and min(1, t norm / 2) dominates the error.
    assert result.summary["moran_generator_defect_column_sum_norm"] == pytest.approx(
        norm
    )
    expected = np.minimum(1.0, np.array(config.times) * norm / 2)
    np.testing.assert_allclose(result.arrays["moran_error_bound"], expected)
    assert np.all(result.arrays["moran_error"] <= result.arrays["moran_error_bound"])
    assert np.all(
        result.arrays["nonlumpable_error"] <= result.arrays["nonlumpable_error_bound"]
    )
    assert result.summary["generator_defect_bound_minimum_slack"] >= 0
    # And: the short-time bound is informative while the worst case is located.
    assert result.summary["moran_shortest_time_bound"] < 1
    assert result.summary["moran_max_prediction_time"] in config.times
    assert 0 <= result.summary["moran_max_prediction_start"] <= config.population_size


def test_weighted_error_matches_hand_columns_and_stays_below_worst_case():
    # Given: the Moran reduction and its pure-start error columns recomputed by hand.
    config = load_rg_config(Path("config/renormalization.json"))
    result = run_rg_study(config)
    fine = result.arrays["moran_generator"]
    coarse = result.arrays["moran_coarse_generator"]
    pi = result.arrays["moran_stationary"]
    half = config.population_size // 2
    aggregation = np.array(
        [[float((k > half) == bool(b)) for k in range(fine.shape[0])] for b in (0, 1)]
    )
    mass = aggregation @ pi
    lift = pi[:, None] * aggregation.T / mass[None, :]
    field = lift @ np.array([0.5, 0.5])
    for index, t in enumerate(config.times):
        delta = (
            aggregation @ expm(config.time_scale * t * fine)
            - expm(t * coarse) @ aggregation
        )
        columns = 0.5 * np.abs(delta).sum(axis=0)
        # When: weight the columns by each preparation law.
        stationary_value = float(pi @ columns)
        field_value = float(field @ columns)
        # Then: the study arrays agree and neither average exceeds the worst start.
        assert result.arrays["moran_stationary_weighted_error"][index] == (
            pytest.approx(stationary_value, abs=1e-12)
        )
        assert result.arrays["moran_field_weighted_error"][index] == (
            pytest.approx(field_value, abs=1e-12)
        )
        assert stationary_value <= columns.max() + 1e-12
        assert field_value <= columns.max() + 1e-12
    assert result.summary["moran_max_stationary_weighted_tv"] == pytest.approx(
        float(np.max(result.arrays["moran_stationary_weighted_error"]))
    )
    assert (
        result.summary["moran_max_stationary_weighted_tv"]
        < result.summary["moran_max_prediction_tv"]
    )
    assert result.summary["exact_max_prediction_tv"] < 1e-11


@pytest.mark.parametrize(
    "override",
    [
        {"unknown": 1},
        {"slow_rate": -1},
        {"fast_rates": [3, 2]},
        {"times": [0.2, 0.1]},
        {"times": [0]},
        {"times": [0.1, 0.1]},
        {"population_size": True},
        {"mutation_rate": 0},
        {"heterogeneity": 0},
        {"time_scale": float("nan")},
    ],
)
def test_config_rejects_when_design_invalid(override):
    # Given/When/Then: malformed JSON must fail rather than invoke defaults.
    with pytest.raises(ValidationError):
        RGConfig.model_validate_json(json.dumps(override))
