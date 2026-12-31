"""Independent numerical checks and scientific negative controls."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.integrate import quad

from synthesis.biological_settings import (
    BiologicalSettingsConfig,
    load_biological_settings,
    run_biological_settings,
)


def test_haploid_price_selection_and_mutation() -> None:
    c = load_biological_settings()
    r = run_biological_settings(c)
    p, ps, pm = r.arrays["microbial_frequencies"]
    assert ps == pytest.approx(p * 1.3 / (p * 1.3 + (1 - p)))
    assert pm == pytest.approx(ps * 0.98 + (1 - ps) * 0.01)
    assert pm != pytest.approx(ps)
    assert r.summary["microbial"]["price_residual"] == pytest.approx(0, abs=1e-15)


def test_gaussian_selection_by_independent_quadrature() -> None:
    c = load_biological_settings()
    p = c.phenology

    def density(z: float) -> float:
        return float(
            np.exp(
                -((z - p.mean) ** 2) / (2 * p.phenotypic_variance)
                - (z - p.optimum) ** 2 / (2 * p.selection_width_squared)
            )
        )

    normalizer = quad(density, -100, 100)[0]
    selected_mean = quad(lambda z: z * density(z), -100, 100)[0] / normalizer
    r = run_biological_settings(c)
    values = r.arrays["phenology_means"]
    assert values[1] == pytest.approx(selected_mean)
    assert values[2] - values[0] == pytest.approx(
        p.heritability * (selected_mean - p.mean)
    )
    assert values[2] - values[0] != pytest.approx(
        p.heritability
        * p.phenotypic_variance
        * (p.optimum - p.mean)
        / p.selection_width_squared
    )


def test_lande_correlated_response_and_real_seeded_normal_population() -> None:
    c = load_biological_settings()
    r = run_biological_settings(c)
    g, e = r.arrays["genetic_covariance"], r.arrays["environmental_covariance"]
    rng = np.random.default_rng(462)
    breeding = rng.multivariate_normal([0, 0], g, size=200000)
    phenotype = breeding + rng.multivariate_normal([0, 0], e, size=200000)
    weights = np.exp(phenotype @ np.asarray(c.life_history.beta))
    observed = np.average(breeding, axis=0, weights=weights) - breeding.mean(axis=0)
    np.testing.assert_allclose(observed, r.arrays["lande_response"], atol=0.004)
    assert r.arrays["lande_response"][1] < 0
    assert r.arrays["diagonal_G_response"][1] == 0
    np.testing.assert_allclose(r.arrays["phenotypic_covariance"], g + e)


def test_finite_precision_price_and_log_fitness_negative_control() -> None:
    r = run_biological_settings(load_biological_settings())
    x, q, w = (
        r.arrays[k]
        for k in ("precision_traits", "initial_frequencies", "arithmetic_fitness")
    )
    actual = (q * w) @ x / (q @ w) - q @ x
    assert r.summary["active_inference"]["price_selection_response"] == pytest.approx(
        actual
    )
    assert r.summary["active_inference"]["price_residual"] == pytest.approx(
        0, abs=1e-14
    )
    assert np.all(np.log(w) >= r.arrays["expected_log_growth"] - 1e-14)
    assert not np.allclose(w, np.exp(r.arrays["expected_log_growth"]))


def test_transmission_reverses_precision_response_without_changing_selection() -> None:
    config = load_biological_settings()
    result = run_biological_settings(config)
    ledger = result.summary["active_inference"]
    selected = result.arrays["offspring_frequencies"]
    kernel = np.asarray(config.active_inference.counterfactual_transmission)
    direct = np.array(
        [
            sum(kernel[j, i] * selected[i] for i in range(selected.size))
            for j in range(selected.size)
        ]
    )
    np.testing.assert_allclose(
        result.arrays["counterfactual_offspring_frequencies"], direct
    )
    assert ledger["price_selection_response"] > 0
    assert ledger["counterfactual_total_response"] < 0
    assert ledger["counterfactual_price_residual"] == pytest.approx(0, abs=1e-14)

    raw = config.model_dump(mode="json")
    del raw["active_inference"]["counterfactual_transmission"]
    identity = run_biological_settings(
        BiologicalSettingsConfig.model_validate_json(json.dumps(raw))
    )
    np.testing.assert_array_equal(
        identity.arrays["arithmetic_fitness"], result.arrays["arithmetic_fitness"]
    )
    np.testing.assert_array_equal(
        identity.arrays["counterfactual_offspring_frequencies"], selected
    )
    raw["active_inference"]["counterfactual_transmission"] = kernel.T.tolist()
    with pytest.raises(ValidationError, match="precision transmission"):
        BiologicalSettingsConfig.model_validate_json(json.dumps(raw))


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("phenology", "heritability", 1.1),
        ("phenology", "heritability", -0.1),
        ("phenology", "phenotypic_variance", 0),
        ("phenology", "mean", "20"),
        ("microbial", "fitness", [0, 1]),
        ("microbial", "forward_mutation", 1.1),
        ("life_history", "genetic_covariance", [[1, 2], [2, 1]]),
        ("life_history", "environmental_covariance", [[1, 0.2], [0.1, 1]]),
        ("life_history", "genetic_covariance", [[1]]),
        ("life_history", "beta", [0.2]),
        ("active_inference", "model", "../biological_forager.md"),
        ("active_inference", "frequencies", [0.1, 0.1, 0.1]),
        ("active_inference", "precisions", [1]),
        ("active_inference", "world_A", [[1, 0], [1, 1]]),
        # Forbidden-field case, not malformed-table coverage: the settings carry no
        # observation table, because the authored GNN model owns it, so any `A`
        # key is an unknown field and the strict configuration refuses it.
        ("active_inference", "A", [[1, 1], [0, 0]]),
    ],
)
def test_invalid_scientific_inputs(section: str, field: str, value) -> None:
    raw = load_biological_settings().model_dump(mode="json")
    raw[section][field] = value
    with pytest.raises((ValidationError, ValueError)):
        BiologicalSettingsConfig.model_validate_json(json.dumps(raw))


@pytest.mark.parametrize("occupied", [False, True])
def test_cli_refuses_existing_destination_before_loading_input(
    tmp_path: Path, occupied: bool
) -> None:
    # Given an existing destination, even an invalid input must not be loaded.
    sentinel = tmp_path / "biological_settings.json"
    if occupied:
        sentinel.write_bytes(b"retained ledger")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.run_biological_settings",
            "--output-dir",
            str(tmp_path),
            "--config",
            str(tmp_path / "missing.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "output directory already exists" in result.stderr
    assert list(tmp_path.iterdir()) == ([sentinel] if occupied else [])
    if occupied:
        assert sentinel.read_bytes() == b"retained ledger"


def test_cli_real_exports_and_invalid_flag(tmp_path: Path) -> None:
    output = tmp_path / "fresh"
    command = [
        sys.executable,
        "-m",
        "scripts.run_biological_settings",
        "--output-dir",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    assert "biological_settings.json" in result.stdout
    ledger = json.loads((output / "biological_settings.json").read_text())
    assert ledger["synthetic"] is True
    with np.load(output / "biological_settings.npz", allow_pickle=False) as arrays:
        assert arrays["lande_response"].shape == (2,)
        assert np.isfinite(arrays["arithmetic_fitness"]).all()
    ensemble = json.loads((output / "biological_ensembles.json").read_text())
    assert ensemble["synthetic"] is True
    with np.load(output / "biological_ensembles.npz", allow_pickle=False) as arrays:
        assert arrays["phenology_responses"].shape == (
            ensemble["config"]["replicates"],
        )
        assert np.isfinite(arrays["forager_samples"]).all()

    retained = {path.name: path.read_bytes() for path in output.iterdir()}
    assert set(retained) == {
        "biological_settings.json",
        "biological_settings.npz",
        "biological_ensembles.json",
        "biological_ensembles.npz",
    }
    repeat = subprocess.run(command, capture_output=True, text=True, check=False)
    assert repeat.returncode != 0
    assert "output directory already exists" in repeat.stderr
    assert {path.name: path.read_bytes() for path in output.iterdir()} == retained

    failure = subprocess.run(
        [sys.executable, "-m", "scripts.run_biological_settings", "--unknown"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert failure.returncode != 0
    assert "usage:" in failure.stderr


def test_microbe_trajectory_and_analytic_counterfactuals() -> None:
    c = load_biological_settings()
    r = run_biological_settings(c)
    m = c.microbial
    generations = r.arrays["microbial_generation"]
    odds = (m.frequency / (1 - m.frequency)) * (
        m.fitness[0] / m.fitness[1]
    ) ** generations
    np.testing.assert_allclose(
        r.arrays["microbial_selection_only_trajectory"], odds / (1 + odds)
    )
    equilibrium = m.backward_mutation / (m.forward_mutation + m.backward_mutation)
    expected_neutral = (
        equilibrium
        + (m.frequency - equilibrium)
        * (1 - m.forward_mutation - m.backward_mutation) ** generations
    )
    np.testing.assert_allclose(
        r.arrays["microbial_neutral_trajectory"], expected_neutral
    )
    assert r.arrays["microbial_trajectory"][1] == r.arrays["microbial_frequencies"][2]
    assert np.all(
        (r.arrays["microbial_trajectory"] >= 0)
        & (r.arrays["microbial_trajectory"] <= 1)
    )
    assert (
        r.arrays["microbial_trajectory"][-1]
        < r.arrays["microbial_selection_only_trajectory"][-1]
    )


@pytest.mark.parametrize("heritability", [0.0, 1.0])
def test_heritability_boundaries_and_optimum(heritability: float) -> None:
    c = load_biological_settings()
    p = c.phenology.model_copy(update={"heritability": heritability})
    values = run_biological_settings(c.model_copy(update={"phenology": p})).arrays[
        "phenology_means"
    ]
    assert values[2] - values[0] == pytest.approx(
        heritability * (values[1] - values[0])
    )
    optimum = p.model_copy(update={"optimum": p.mean})
    np.testing.assert_array_equal(
        run_biological_settings(c.model_copy(update={"phenology": optimum})).arrays[
            "phenology_means"
        ],
        [p.mean] * 3,
    )


def test_zero_covariance_admitted_boundary() -> None:
    raw = load_biological_settings().model_dump(mode="json")
    raw["life_history"]["genetic_covariance"] = [[0.0, 0.0], [0.0, 0.0]]
    raw["life_history"]["environmental_covariance"] = [[0.0, 0.0], [0.0, 0.0]]
    result = run_biological_settings(
        BiologicalSettingsConfig.model_validate_json(json.dumps(raw))
    )
    np.testing.assert_array_equal(result.arrays["lande_response"], [0.0, 0.0])


@pytest.mark.parametrize(
    ("section", "changes"),
    [
        (
            "life_history",
            {"genetic_covariance": [[1e308, 0.0], [0.0, 1e308]], "beta": [10.0, 10.0]},
        ),
        ("phenology", {"phenotypic_variance": 1e308, "selection_width_squared": 1e308}),
        ("phenology", {"mean": -1e308, "optimum": 1e308}),
        ("phenology", {"selection_width_squared": 1e-320}),
    ],
)
def test_finite_inputs_that_overflow_fail_before_export(section: str, changes) -> None:
    raw = load_biological_settings().model_dump(mode="json")
    raw[section].update(changes)
    admitted = BiologicalSettingsConfig.model_validate_json(json.dumps(raw))
    with pytest.raises(ValueError, match="finite"):
        run_biological_settings(admitted)


@pytest.mark.parametrize("generations", [0, 10001, 2.5, True])
def test_microbe_generation_contract(generations) -> None:
    raw = load_biological_settings().model_dump(mode="json")
    raw["microbial"]["generations"] = generations
    with pytest.raises(ValidationError):
        BiologicalSettingsConfig.model_validate_json(json.dumps(raw))


def test_neutral_no_mutation_and_fixed_allele_boundaries() -> None:
    c = load_biological_settings()
    for frequency in (0.0, 0.3, 1.0):
        m = c.microbial.model_copy(
            update={
                "frequency": frequency,
                "fitness": (1.0, 1.0),
                "forward_mutation": 0.0,
                "backward_mutation": 0.0,
            }
        )
        result = run_biological_settings(c.model_copy(update={"microbial": m}))
        for name in (
            "microbial_trajectory",
            "microbial_selection_only_trajectory",
            "microbial_neutral_trajectory",
        ):
            np.testing.assert_allclose(result.arrays[name], frequency)
