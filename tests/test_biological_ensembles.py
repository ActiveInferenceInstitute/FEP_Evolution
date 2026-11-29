import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from synthesis.biological_ensembles import (
    EnsembleConfig,
    load_ensemble_config,
    run_biological_ensembles,
    save_biological_ensembles,
)
from synthesis.biological_settings import (
    BiologicalSettingsConfig,
    load_biological_settings,
    run_biological_settings,
)


def small_config(**updates):
    return EnsembleConfig(
        replicates=32,
        trait_population=512,
        generations=3,
        cue_strengths=(0.0, 1.0),
        additional_costs=(0.0, 0.2),
        **updates,
    )


def test_deterministic_seed_and_independent_replicates():
    cfg = small_config()
    biology = load_biological_settings()
    left = run_biological_ensembles(biology, cfg)
    right = run_biological_ensembles(biology, cfg)
    for key in left.arrays:
        np.testing.assert_array_equal(left.arrays[key], right.arrays[key])
        assert not left.arrays[key].flags.writeable
    assert np.std(left.arrays["microbial_samples"][0, :, -1]) > 0
    assert np.std(left.arrays["phenology_responses"]) > 0
    np.testing.assert_allclose(left.arrays["forager_samples"].sum(axis=-1), 1)


def test_neutral_microbes_have_correct_binomial_moments():
    biology = load_biological_settings()
    cfg = EnsembleConfig(
        replicates=20000,
        trait_population=16,
        generations=1,
        cue_strengths=(1.0,),
        additional_costs=(0.0,),
    )
    result = run_biological_ensembles(biology, cfg)
    samples = result.arrays["microbial_samples"][2, :, 1]
    initial = (
        round(cfg.microbial_population * biology.microbial.frequency)
        / cfg.microbial_population
    )
    expected = (
        initial * (1 - biology.microbial.forward_mutation)
        + (1 - initial) * biology.microbial.backward_mutation
    )
    variance = expected * (1 - expected) / cfg.microbial_population
    assert abs(samples.mean() - expected) < 5 * np.sqrt(variance / cfg.replicates)
    assert samples.var() == pytest.approx(variance, rel=0.04)
    assert abs(samples.mean() - initial) > 5 * np.sqrt(variance / cfg.replicates)


def test_gaussian_and_correlated_responses_approach_independent_targets():
    biology = load_biological_settings()
    cfg = EnsembleConfig(
        replicates=256,
        trait_population=4096,
        generations=1,
        cue_strengths=(1.0,),
        additional_costs=(0.0,),
    )
    result = run_biological_ensembles(biology, cfg)
    target = (
        biology.phenology.heritability
        * biology.phenology.phenotypic_variance
        * (biology.phenology.optimum - biology.phenology.mean)
        / (
            biology.phenology.phenotypic_variance
            + biology.phenology.selection_width_squared
        )
    )
    responses = result.arrays["phenology_responses"]
    assert abs(responses.mean() - target) < 5 * responses.std(ddof=1) / np.sqrt(
        cfg.replicates
    )
    response = result.arrays["life_history_responses"]
    targets = np.stack(
        [
            np.asarray(biology.life_history.genetic_covariance)
            @ biology.life_history.beta,
            np.diag(biology.life_history.genetic_covariance)
            * biology.life_history.beta,
        ]
    )
    assert np.all(
        np.abs(response.mean(axis=1) - targets)
        < 5 * response.std(axis=1, ddof=1) / np.sqrt(cfg.replicates)
    )
    assert response[0, :, 1].mean() < 0
    assert abs(response[1, :, 1].mean()) < 0.01


@pytest.mark.parametrize(
    "field,value",
    [
        ("replicates", 1),
        ("seed", -1),
        ("trait_population", 0),
        ("coverage", 1.0),
        ("cue_strengths", (1.1,)),
        ("additional_costs", (-1.0,)),
        ("cue_strengths", (0.5, 0.5)),
        ("cue_strengths", ()),
        ("additional_costs", tuple(index / 100 for index in range(26))),
        ("additional_costs", (0.2, 0.1)),
        ("replicates", True),
        ("generations", 0),
        ("coverage", float("nan")),
    ],
)
def test_invalid_inputs_rejected(field, value):
    with pytest.raises((ValidationError, ValueError)):
        EnsembleConfig(**{field: value})


@pytest.mark.parametrize(
    "settings",
    [
        {"replicates": 20000, "trait_population": 100000},
        {"replicates": 20000, "generations": 1000, "trait_population": 2},
    ],
)
def test_allocations_are_bounded_before_simulation(settings):
    with pytest.raises(ValueError, match="allocation"):
        EnsembleConfig(**settings)


def test_ecological_surface_recovers_benchmark_and_cost_cannot_create_offspring():
    biology = load_biological_settings()
    exact = run_biological_settings(biology)
    result = run_biological_ensembles(biology, small_config())
    surface = result.arrays["forager_fitness_surface"]
    np.testing.assert_allclose(
        surface[0, -1], exact.arrays["arithmetic_fitness"], atol=1e-14
    )
    np.testing.assert_allclose(
        result.arrays["forager_baseline_fitness"], surface[0, -1]
    )
    assert np.all(surface[1] < surface[0])
    assert np.any(abs(surface[:, 0] - surface[:, 1]) > 1e-3)
    for name in ("phenology_effective_parents", "life_history_effective_parents"):
        assert np.all(result.arrays[name] >= 1)
        assert np.all(
            result.arrays[name] <= small_config().trait_population * (1 + 1e-12)
        )
    np.testing.assert_array_equal(
        result.arrays["life_history_paired_difference"],
        result.arrays["life_history_responses"][0]
        - result.arrays["life_history_responses"][1],
    )
    stages = result.arrays["phenology_individuals"]
    assert (
        stages[2].mean() - stages[0].mean() == result.arrays["phenology_responses"][0]
    )


def test_neutral_forager_moments_include_random_initial_counts():
    biology = load_biological_settings()
    agent = biology.active_inference.model_copy(
        update={"reproduction": ((1.0, 1.0), (1.0, 1.0)), "action_cost": (0.0, 0.0)}
    )
    cfg = EnsembleConfig(
        replicates=20000,
        trait_population=2,
        generations=1,
        forager_population=100,
        cue_strengths=(1.0,),
        additional_costs=(0.0,),
    )
    result = run_biological_ensembles(
        biology.model_copy(update={"active_inference": agent}), cfg
    )
    samples = result.arrays["forager_samples"][:, 1, 0]
    p = agent.frequencies[0]
    variance = (
        p * (1 - p) * (2 / cfg.forager_population - 1 / cfg.forager_population**2)
    )
    assert abs(samples.mean() - p) < 5 * np.sqrt(variance / cfg.replicates)
    assert samples.var() == pytest.approx(variance, rel=0.04)
    assert abs(samples.var() - p * (1 - p) / cfg.forager_population) > 0.3 * variance


def test_zero_variance_and_fixed_microbes_are_valid_boundaries():
    biology = load_biological_settings()
    changed = biology.model_copy(
        update={
            "microbial": biology.microbial.model_copy(
                update={
                    "frequency": 1.0,
                    "forward_mutation": 0.0,
                    "backward_mutation": 0.0,
                }
            ),
            "life_history": biology.life_history.model_copy(
                update={
                    "genetic_covariance": ((0.0, 0.0), (0.0, 0.0)),
                    "environmental_covariance": ((0.0, 0.0), (0.0, 0.0)),
                }
            ),
        }
    )
    result = run_biological_ensembles(changed, small_config())
    np.testing.assert_array_equal(result.arrays["microbial_samples"], 1)
    np.testing.assert_array_equal(result.arrays["life_history_responses"], 0)
    np.testing.assert_allclose(
        result.arrays["life_history_effective_parents"], small_config().trait_population
    )


def test_overflow_is_rejected_before_export():
    biology = load_biological_settings()
    changed = biology.model_copy(
        update={
            "phenology": biology.phenology.model_copy(
                update={"mean": -1e308, "optimum": 1e308}
            )
        }
    )
    with pytest.raises(ValueError, match="nonfinite biological ensemble computation"):
        run_biological_ensembles(changed, small_config())


@pytest.mark.parametrize("case", ["dimension", "carrier_count", "carrier_order"])
def test_biological_design_limits_rejected(case):
    raw = load_biological_settings().model_dump(mode="json")
    if case == "dimension":
        raw["life_history"].update(
            traits=[str(i) for i in range(9)],
            mean=[0.0] * 9,
            beta=[0.0] * 9,
            genetic_covariance=np.eye(9).tolist(),
            environmental_covariance=np.eye(9).tolist(),
        )
        message = "eight traits"
    else:
        precisions = list(range(17)) if case == "carrier_count" else [8.0, 0.0, 2.0]
        raw["active_inference"].update(
            precisions=precisions,
            frequencies=[1 / len(precisions)] * len(precisions),
            counterfactual_transmission=None,
        )
        message = "sixteen" if case == "carrier_count" else "increasing"
    biology = BiologicalSettingsConfig.model_validate_json(json.dumps(raw))
    with pytest.raises(ValueError, match=message):
        run_biological_ensembles(biology, small_config())


def test_configuration_and_numerical_exports_round_trip(tmp_path: Path):
    cfg = small_config()
    path = tmp_path / "config.json"
    path.write_text(cfg.model_dump_json())
    assert load_ensemble_config(path) == cfg
    result = run_biological_ensembles(load_biological_settings(), cfg)
    save_biological_ensembles(result, tmp_path / "ledger")
    assert (
        json.loads((tmp_path / "ledger/biological_ensembles.json").read_text())
        == result.summary
    )
    with np.load(
        tmp_path / "ledger/biological_ensembles.npz", allow_pickle=False
    ) as archive:
        assert set(archive.files) == set(result.arrays)
        for key, value in result.arrays.items():
            np.testing.assert_array_equal(archive[key], value)
