import json
import os
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from synthesis.analysis import analyze_experiment
from synthesis.artifacts import write_study, write_validation_arrays
from synthesis.biological_ensembles import EnsembleConfig, run_biological_ensembles
from synthesis.biological_settings import load_biological_settings
from synthesis.ecosystem import run_ecosystem
from synthesis.ecosystem_config import load_ecosystem_config
from synthesis.experiment import run_experiment
from synthesis.extensions import run_extensions
from synthesis.foraging_models import load_foraging_config
from synthesis.foraging_report import run_foraging_study
from synthesis.manuscript import ManuscriptRegistry, ManuscriptValue, audit_template
from synthesis.number_format import PROTECTED_SPANS, is_verbatim
from synthesis.observation_sufficiency import POSTERIOR_CASES, exact_observation_witness
from synthesis.observation_sufficiency_report import observation_values
from synthesis.operator_witness import run_operator_witness
from synthesis.paired_exit_survey import POSTERIOR_CASES as PAIRED_POSTERIOR_CASES
from synthesis.paired_exit_survey import exact_paired_survey_witness
from synthesis.paired_exit_survey_report import paired_survey_values
from synthesis.population_validation import run_population_validation
from synthesis.quantity_words import registry_hits
from synthesis.report_variables import build_registry
from synthesis.reproduction import run_bridge_study
from synthesis.rg_memory_design import RGMemoryConfig
from synthesis.rg_memory_report import rg_memory_values
from synthesis.rg_memory_study import run_rg_memory_study
from synthesis.rg_study import RGConfig, run_rg_study
from synthesis.scholarship import render_citations
from synthesis.study import load_study
from synthesis.switching import run_switching
from synthesis.switching_config import load_switching_config
from synthesis.switching_report import switching_values
from synthesis.synaptic_config import SynapticConfig
from synthesis.synaptic_crossed import run_synaptic_crossed
from synthesis.synaptic_study import run_synaptic_study
from synthesis.systems_report import systems_values
from synthesis.upstream import load_gnn_model

UNTYPESET_SCIENTIFIC = re.compile(r"(?<![\w.])\d+(?:\.\d+)?[eE][−+-]?\d+(?!\w)")


def untypeset_scientific(registry: ManuscriptRegistry) -> list[str]:
    """Rendered values outside the verbatim prefixes that still hold ``1e-3`` forms."""
    found: list[str] = []
    for value in registry.values:
        if is_verbatim(value.key):
            continue
        prose = PROTECTED_SPANS.sub(" ", value.rendered)
        if UNTYPESET_SCIENTIFIC.search(prose):
            found.append(value.key)
    return found


TOKEN_LINE = re.compile(r"\{\{([A-Za-z0-9_.]+)\}\}")
CAPTION_LABEL = re.compile(r"\{#tbl:[a-z0-9-]+\}$")


def _pipe_table_count(text: str) -> int:
    """Count maximal runs of pipe-table lines."""
    count, inside = 0, False
    for line in text.splitlines():
        starts = line.startswith("|")
        count += starts and not inside
        inside = starts
    return count


def _caption_problems(registry: ManuscriptRegistry, raw: str) -> list[str]:
    """Every token that expands to pipe tables must give each table a labelled caption.

    A caption either follows the token line (one table) or is embedded in the
    generated text, one per table (several tables under one token).
    """
    rendered = {value.key: value.rendered for value in registry.values}
    lines = raw.splitlines()
    problems: list[str] = []
    for index, line in enumerate(lines):
        match = TOKEN_LINE.fullmatch(line.strip())
        if match is None or match.group(1) not in rendered:
            continue
        token = match.group(1)
        tables = _pipe_table_count(rendered[token])
        if tables == 0:
            continue
        embedded = [
            text
            for text in rendered[token].splitlines()
            if text.startswith(": ") and CAPTION_LABEL.search(text)
        ]
        if embedded:
            if len(embedded) != tables:
                problems.append(token + " has tables without embedded captions")
            continue
        if tables != 1:
            problems.append(token + " expands to several uncaptioned tables")
        following = [text for text in lines[index + 1 :] if text.strip()]
        caption = following[0] if following else ""
        if not (caption.startswith(": ") and CAPTION_LABEL.search(caption)):
            problems.append(token + " lacks a caption with a table label")
        if "\\autoref{" in caption:
            problems.append(token + " caption contains a cross-reference")
    return problems


@pytest.fixture(scope="module")
def study():
    config = load_study().model_copy(
        update={
            "generations": 3,
            "replicates": 8,
            "bootstrap_draws": 200,
            "population_size": 20,
            "population_grid": (10, 20),
            "learning_observations": 6,
            "cost_points": 2,
            "reliability_points": 2,
            "planning_horizons": (1,),
        }
    )
    root = Path(__file__).resolve().parents[1]
    model = load_gnn_model(
        root / "models/evolution_agent.md", Path(os.environ["GNN_ROOT"])
    )
    result = run_experiment(model, config=config, seed=42)
    extension = run_extensions(model, result)
    stats = analyze_experiment(result)
    return model, result, extension, stats


def test_all_generated_values_have_provenance_and_config_identity(study):
    model, result, extension, stats = study
    root = Path(__file__).resolve().parents[1]
    registry = build_registry(model, result, extension, stats, root)
    text, uses = registry.render(
        "{{study.seed}} {{study.generations}} {{eq.bayes}} {{tables.growth}} {{tables.controls}} {{learning.evidence}} {{model.matrices}} {{formal.theorems}}",
        "test",
    )
    assert text.startswith("42 3 ")
    assert "Evolution.weighted_price" in text
    assert "{{study." not in text
    assert r"\sum_{{ s }}" in text
    assert all(use.origin for use in uses)
    assert all(value.source for value in registry.values)
    rendered, _ = registry.render(
        "{{sym.encounter_evidence}} {{sym.encounter_target}} {{sym.encounter_coarse_record}}",
        "encounter notation",
    )
    assert rendered == r"$Z_{\mathrm{rec}}$ $J_{\mathrm{fut}}$ $R_{\mathrm{c}}$"
    assert (
        "lower"
        in {v.key: v.rendered for v in registry.values}["results.interpretation"]
    )


def test_study_artifacts_are_nonpickled_arrays_and_statistics(study, tmp_path):
    _model, result, extension, stats = study
    write_study(result, extension, stats, tmp_path)
    with np.load(tmp_path / "extensions.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(
            saved["learning_counts"], extension.learning_counts
        )
        assert saved["learning_log_evidence"].item() == extension.learning_log_evidence
    assert json.loads((tmp_path / "study-config.json").read_text())["seed"] == 42
    assert (
        json.loads((tmp_path / "statistics.json").read_text())["drift"]["replicates"]
        == 8
    )
    assert len(list((tmp_path / "figures").glob("*.svg"))) == 4


@pytest.mark.parametrize("seed", [-1, True, 1.2])
def test_seed_override_is_validated(study, seed):
    model, result, _, _ = study
    with pytest.raises(ValueError):
        run_experiment(model, config=result.config, seed=seed)


def test_new_studies_are_injected_into_all_current_templates_and_preserved(
    study, tmp_path
):
    model, result, extension, stats = study
    cfg = result.config.model_copy(
        update={
            "exact_generations": 2,
            "exact_replicates": 64,
            "bridge_tilt_points": 3,
            "belief_points": 3,
        }
    )
    bridge = run_bridge_study(model, cfg)
    validation = run_population_validation(
        result.growth, result.preference_only_growth, cfg
    )
    np.testing.assert_allclose(bridge.mean_log, result.growth)
    np.testing.assert_allclose(bridge.geometric_endpoint, result.mutated[-1])
    root = Path(__file__).resolve().parents[1]
    registry = build_registry(
        model,
        result,
        extension,
        stats,
        root,
        bridge=bridge,
        validation=validation,
        rg=run_rg_study(RGConfig()),
        foraging=run_foraging_study(
            root,
            load_foraging_config(root / "config/foraging.json").model_copy(
                update={
                    "folds": 2,
                    "recovery_replicates": 1,
                    "median_check_replicates": 1,
                    "median_check_extension_s": 4.0,
                }
            ),
        ),
        synaptic_crossed=run_synaptic_crossed(
            SynapticConfig(cycles=2, time_samples=15, replicates=2)
        ),
        synaptic=run_synaptic_study(
            SynapticConfig(cycles=2, time_samples=15, replicates=2)
        ),
        biological_ensembles=run_biological_ensembles(
            load_biological_settings(),
            EnsembleConfig(
                replicates=4,
                trait_population=16,
                generations=2,
                cue_strengths=(1.0,),
                additional_costs=(0.0,),
            ),
        ),
    )
    ecosystem = run_ecosystem(
        load_ecosystem_config(root / "config/ecosystem.json").model_copy(
            update={"generations": 2, "replicates": 4}
        ),
        gnn_root=Path(os.environ["GNN_ROOT"]),
        model_path=root / "models/ecosystem_agent.md",
    )
    switching = run_switching(
        load_switching_config(root / "config/switching.json").model_copy(
            update={
                "horizon": 2,
                "replicates": 4,
                "persistence": (0.5,),
                "world_reliability": (0.5, 0.9),
                "switch_cost": (0.0,),
                "precision": (0.0, 2.0),
                "blind_switch": (0.5,),
            }
        ),
        gnn_root=Path(os.environ["GNN_ROOT"]),
        model_path=root / "models/phenotypic_switching.md",
    )
    registry = ManuscriptRegistry(
        registry.values
        + systems_values(ecosystem, run_operator_witness(model))
        + switching_values(switching)
        + observation_values(exact_observation_witness(), POSTERIOR_CASES)
        + paired_survey_values(exact_paired_survey_witness(), PAIRED_POSTERIOR_CASES)
        + (
            ManuscriptValue(
                "ontology.native_annotations",
                "| Variable | Canonical target |\n|---|---|\n| s | term-hidden-state |",
                "Declared annotation fixture for manuscript injection",
            ),
        )
        + rg_memory_values(
            run_rg_memory_study(
                RGConfig(population_size=4, fast_rates=(1.0, 2.0), times=(0.05, 0.2)),
                RGMemoryConfig(intervals=16, quadrature_order=8),
            )
        )
    )
    assert registry_hits((value.key, value.rendered) for value in registry.values) == ()
    assert untypeset_scientific(registry) == []
    caption_problems: list[str] = []
    for path in sorted((root / "docs/manuscript/sections").glob("*.md")):
        if path.name.startswith("00_"):
            continue
        raw = path.read_text()
        caption_problems.extend(
            path.name + ": " + item for item in _caption_problems(registry, raw)
        )
        audit_template(raw, str(path))
        rendered, uses = registry.render(render_citations(raw), str(path))
        assert rendered and all(use.origin for use in uses)
    if caption_problems:
        pytest.fail("\n".join(caption_problems), pytrace=False)
    write_validation_arrays(bridge, validation, tmp_path)
    with np.load(tmp_path / "population-validation.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(
            saved["sampled_covariance"], validation.sampled_covariance
        )
        np.testing.assert_array_equal(saved["transition"], validation.transition)
    with pytest.raises(ValueError, match="Nonfinite"):
        write_validation_arrays(
            replace(bridge, mean_log=np.full(3, np.nan)), validation, tmp_path
        )
    with np.load(tmp_path / "bridges.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["mean_log"], bridge.mean_log)
    with pytest.raises(ValueError, match="together"):
        build_registry(model, result, extension, stats, root, bridge=bridge)
    with pytest.raises(ValueError, match="together"):
        build_registry(
            model, result, extension, stats, root, rg=run_rg_study(RGConfig())
        )
