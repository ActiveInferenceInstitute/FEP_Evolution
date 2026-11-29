from dataclasses import replace

import pytest

from synthesis.biological_ensembles import EnsembleConfig, run_biological_ensembles
from synthesis.biological_report import biological_values, ensemble_values
from synthesis.biological_settings import (
    load_biological_settings,
    run_biological_settings,
)
from synthesis.manuscript import ManuscriptRegistry


def test_biological_values_preserve_computed_and_configured_sources():
    result = run_biological_settings(load_biological_settings())
    values = biological_values(result)
    registry = ManuscriptRegistry(values)
    rendered, uses = registry.render(
        "{{bio.phenology.breeder_response}} {{bio.table.microbial}} {{bio.table.phenology}} {{bio.table.life_history}} {{bio.table.active_inference}} {{bio.configuration}}",
        "test",
    )
    assert "\u2212" + "0.576" in rendered
    assert all(use.origin for use in uses)
    assert "forward mutation" in rendered
    assert "phenotypic variance" in rendered


def test_trait_vectors_print_one_row_per_named_trait():
    result = run_biological_settings(load_biological_settings())
    config = result.summary["config"]
    assert isinstance(config, dict)
    life = config["life_history"]
    assert isinstance(life, dict) and isinstance(life["traits"], list)
    traits = [str(trait).replace("_", " ") for trait in life["traits"]]
    rendered = {value.key: value.rendered for value in biological_values(result)}
    table = rendered["bio.table.life_history"].splitlines()
    assert table[0].startswith("| Trait | Response |")
    assert [line.split("|")[1].strip() for line in table[2:]] == traits
    assert len({line.count("|") for line in table}) == 1
    configuration = rendered["bio.configuration"]
    for label in ("traits", "genetic-covariance", "environmental-covariance"):
        assert "{#tbl:bio-config-life-history-" + label + "}" in configuration
    assert "| Trait | " + " | ".join(traits) + " |" in configuration
    assert "(0.12," not in rendered["bio.table.life_history"]


@pytest.mark.parametrize("summary", [{}, {"config": {}}, {"config": {"microbial": {}}}])
def test_incomplete_biological_ledger_is_rejected(summary):
    result = run_biological_settings(load_biological_settings())
    with pytest.raises(TypeError):
        biological_values(replace(result, summary=summary))


def test_ensemble_values_preserve_sampling_unit_and_summary_sources():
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
    registry = ManuscriptRegistry(ensemble_values(result))
    rendered, uses = registry.render(
        "{{bioensemble.config.replicates}} {{bioensemble.configuration}} {{bioensemble.results}} {{bioensemble.parent_counts}}",
        "test",
    )
    assert rendered.startswith("4 ")
    assert "| Trait context | Minimum | Median |" in rendered
    assert "life history paired difference | foraging investment |" in rendered
    assert "forager endpoint | precision 8 |" in rendered
    results = {value.key: value.rendered for value in registry.values}[
        "bioensemble.results"
    ]
    assert "(" not in results and "[" not in results
    assert len({line.count("|") for line in results.splitlines()}) == 1
    assert all(use.origin.startswith("biological_ensembles.json:") for use in uses)


@pytest.mark.parametrize(
    "summary",
    [
        {},
        {"config": {}, "responses": None},
        {"config": {}, "responses": {"broken": []}},
    ],
)
def test_incomplete_ensemble_ledger_is_rejected(summary):
    from synthesis.biological_settings import BiologicalSettingsResult

    with pytest.raises(TypeError):
        ensemble_values(BiologicalSettingsResult(summary, {}))
