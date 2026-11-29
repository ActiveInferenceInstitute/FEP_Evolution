"""Inline trait-vector tokens print trait names beside every value."""

from pydantic import JsonValue

from synthesis.biological_ensembles import EnsembleConfig, run_biological_ensembles
from synthesis.biological_report import biological_values, ensemble_values
from synthesis.biological_settings import (
    BiologicalSettingsResult,
    load_biological_settings,
    run_biological_settings,
)


def _traits(result: BiologicalSettingsResult, key: str = "config") -> list[str]:
    config = result.summary[key]
    assert isinstance(config, dict)
    life = config["life_history"]
    assert isinstance(life, dict) and isinstance(life["traits"], list)
    return [str(trait).replace("_", " ") for trait in life["traits"]]


def _summary_dict(result: BiologicalSettingsResult, key: str) -> dict[str, JsonValue]:
    value = result.summary[key]
    assert isinstance(value, dict)
    return value


def test_settings_tokens_name_each_trait_with_the_computed_value() -> None:
    result = run_biological_settings(load_biological_settings())
    first, second = _traits(result)
    rendered = {value.key: value.rendered for value in biological_values(result)}
    life = _summary_dict(result, "life_history")
    response = life["response"]
    assert isinstance(response, list)
    expected = f"{first} {response[0]:.8g} and {second} {response[1]:.8g}"
    assert rendered["bio.life_history.response"] == expected
    assert rendered["bio.life_history.diagonal_control_response"].startswith(first)
    assert rendered["bio.config.life_history.beta"].startswith(first + " 0.3 and")
    assert "[" not in rendered["bio.life_history.response"]
    assert rendered["bio.config.life_history.traits"] == f"{first} and {second}"
    # Matrices and scalars keep their plain rendering.
    assert rendered["bio.config.life_history.genetic_covariance"].startswith("[[")
    assert rendered["bio.phenology.breeder_response"][0] in "-0123456789"


def test_ensemble_tokens_name_traits_and_arms() -> None:
    result = run_biological_ensembles(
        load_biological_settings(),
        EnsembleConfig(
            replicates=4,
            trait_population=16,
            generations=2,
            cue_strengths=(1.0,),
            additional_costs=(0.0,),
        ),
    )
    first, second = _traits(result, "biological_config")
    rendered = {value.key: value.rendered for value in ensemble_values(result)}
    paired = rendered["bioensemble.life_history_paired_difference.mean"]
    assert paired.startswith(first + " ") and f" and {second} " in paired
    arms = rendered["bioensemble.life_history_responses.mean"]
    assert arms.count(";") == 3
    assert arms.startswith("full genetic covariance, " + first + " ")
    assert "diagonal genetic covariance, " + second + " " in arms
    assert "[" not in paired + arms
