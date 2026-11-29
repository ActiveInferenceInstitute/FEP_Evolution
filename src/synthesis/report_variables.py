import json
from pathlib import Path

import numpy as np
from pydantic import JsonValue, TypeAdapter

from .active_inference import CategoricalModel
from .analysis import StudyStatistics
from .analytic_witnesses import FAMILY_SLOTS, witness_values
from .atlas_report import current_values
from .biological_report import biological_values, ensemble_values
from .biological_settings import (
    BiologicalSettingsResult,
    load_biological_settings,
    run_biological_settings,
)
from .count_values import count_values
from .domain_structure import DomainOutline
from .ecosystem_passage import PASSAGE_PROTOCOLS
from .ecosystem_transition import ecosystem_arms
from .experiment import Experiment, inherited_agents
from .extensions import ExtensionStudy
from .foraging_report import ForagingStudy, foraging_values
from .formal_report import formal_values
from .interval_levels import FAMILY_ERROR_LEVEL, NORMAL_INTERVAL_Z
from .manuscript import ManuscriptRegistry, ManuscriptValue
from .model_listing import model_values
from .notation import (
    equation_keys,
    numbered_equation,
    render_equation,
    render_reading_guide_table,
    render_symbol_table,
    symbols,
)
from .notation_crosswalk import END_STYLE, TABLE_STYLE, crosswalk_tables
from .number_format import tex_fraction
from .ontology import load_concordance, render_concordance
from .paper_report import paper_values
from .phase_design import phase_design_values
from .population_validation import PopulationValidation
from .precision_identifiability import (
    INFORMATION_CONTRASTS,
    PAYOFF_SCALES,
    PRECISION,
    RIVAL_SCALE,
    UTILITY_CONTRAST,
    precision_design_table,
    precision_designs,
)
from .probability import FloatArray
from .publication import load_publication, publication_values
from .report_tables import (
    FAMILY_WITNESS,
    FIXATION_DEADLINE,
    FIXATION_RULES,
    controls_table,
    endpoint_absence_table,
    endpoint_interval_table,
    fixation_conditioning_laws,
    fixation_conditioning_table,
    growth_interpretation,
    growth_table,
    paired_contrast_table,
    planning_table,
    same_parent_probability,
)
from .reproduction import BridgeStudy
from .rg_study import RGStudyResult
from .rg_survival import survival_design_values
from .scholarship import load_references, reference_count_values, render_references
from .stage_value_example import environments, stage_value_table
from .study import TYPE_LABELS
from .synaptic_crossed import crossed_values
from .synaptic_study import SynapticStudyResult
from .validation_report import validation_values


def _matrix(value: FloatArray) -> str:
    matrix: FloatArray = np.atleast_2d(value)
    return (
        r"\begin{pmatrix}"
        + r"\\".join(
            " & ".join(f"{matrix.item(i, j):.6g}" for j in range(matrix.shape[1]))
            for i in range(matrix.shape[0])
        )
        + r"\end{pmatrix}"
    )


def build_registry(
    model: CategoricalModel,
    result: Experiment,
    extension: ExtensionStudy,
    stats: StudyStatistics,
    root: Path,
    *,
    bridge: BridgeStudy | None = None,
    validation: PopulationValidation | None = None,
    biological: BiologicalSettingsResult | None = None,
    biological_ensembles: BiologicalSettingsResult | None = None,
    rg: RGStudyResult | None = None,
    synaptic: SynapticStudyResult | None = None,
    synaptic_crossed: SynapticStudyResult | None = None,
    foraging: ForagingStudy | None = None,
) -> ManuscriptRegistry:
    values: list[ManuscriptValue] = []
    values.extend(publication_values(load_publication(root)))
    values.extend(model_values(root))
    values.extend(count_values(root))
    values.extend(
        reference_count_values(load_references(root / "config/references.json"))
    )
    if rg is not None or synaptic is not None:
        if rg is None or synaptic is None:
            raise ValueError("RG and synaptic results must be supplied together")
        values.extend(paper_values(rg, synaptic))
    if synaptic_crossed is not None:
        values.extend(crossed_values(synaptic_crossed))
    if foraging is not None:
        values.extend(foraging_values(foraging))
    if biological is None:
        biological = run_biological_settings(
            load_biological_settings(root / "config/biological_settings.json")
        )
    values.extend(biological_values(biological))
    if biological_ensembles is not None:
        values.extend(ensemble_values(biological_ensembles))
    if (bridge is None) != (validation is None):
        raise ValueError(
            "Bridge and population validation inputs must be supplied together"
        )
    if bridge is not None and validation is not None:
        values.extend(validation_values(bridge, validation))

    def add(key: str, rendered: str, source: str) -> None:
        values.append(ManuscriptValue(key, rendered, source))

    values.extend(current_values(root))
    values.extend(witness_values())
    values.extend(survival_design_values())
    values.extend(phase_design_values())
    add(
        "domains.count",
        str(
            len(
                DomainOutline.model_validate_json(
                    (root / "config/concordance_domains.json").read_bytes()
                ).domains
            )
        ),
        "config/concordance_domains.json:domains",
    )
    add(
        "wf.fixation.rules",
        str(len(FIXATION_RULES)),
        "src/synthesis/report_tables.py:FIXATION_RULES",
    )
    add(
        "wf.fixation.deadline",
        str(FIXATION_DEADLINE),
        "src/synthesis/report_tables.py:FIXATION_DEADLINE",
    )
    add(
        "types.count",
        str(len(TYPE_LABELS)),
        "src/synthesis/study.py:TYPE_LABELS",
    )
    add(
        "witness.ecosystem.arms",
        str(len(ecosystem_arms())),
        "src/synthesis/ecosystem_transition.py:ecosystem_arms",
    )
    add(
        "witness.ecosystem.protocols",
        str(len(PASSAGE_PROTOCOLS)),
        "src/synthesis/ecosystem_passage.py:PASSAGE_PROTOCOLS",
    )
    add(
        "wf.fixation.table",
        fixation_conditioning_table(),
        "src/synthesis/report_tables.py:fixation_conditioning_table",
    )
    add(
        "precision.identifiability.table",
        precision_design_table(),
        "src/synthesis/precision_identifiability.py:precision_design_table",
    )
    for key, value in (
        ("precision", PRECISION),
        ("utility_contrast", UTILITY_CONTRAST),
        ("rival_scale", RIVAL_SCALE),
        ("designs", len(precision_designs())),
        ("payoff_scales", " and ".join(f"{scale:g}" for scale in PAYOFF_SCALES)),
        (
            "information_contrasts",
            " and ".join(f"{contrast:g}" for contrast in INFORMATION_CONTRASTS),
        ),
    ):
        add(
            "precision.identifiability." + key,
            value if isinstance(value, str) else f"{value:g}",
            "src/synthesis/precision_identifiability.py:design constants",
        )
    for name, family in zip(("skewed", "even"), FAMILY_WITNESS, strict=True):
        add(
            f"family.{name}.sizes",
            ", ".join(map(str, family)),
            "src/synthesis/report_tables.py:FAMILY_WITNESS",
        )
        for label, slots in FAMILY_SLOTS:
            add(
                f"family.{name}.{label}",
                str(same_parent_probability(family, slots)),
                "src/synthesis/report_tables.py:same_parent_probability",
            )
    for name, (_, _, evidence, mean) in zip(
        ("all", "eventual", "deadline"), fixation_conditioning_laws(), strict=True
    ):
        add(
            f"wf.fixation.{name}_mean",
            str(mean),
            "src/synthesis/report_tables.py:fixation_conditioning_laws",
        )
        add(
            f"wf.fixation.{name}_evidence",
            str(evidence),
            "src/synthesis/report_tables.py:fixation_conditioning_laws",
        )

    coverage = 100 * (1 - FAMILY_ERROR_LEVEL)
    for key, text in (
        ("family_coverage", f"{coverage:g}%"),
        ("family_error", f"{FAMILY_ERROR_LEVEL:g}"),
        ("normal_z", f"{NORMAL_INTERVAL_Z:g}"),
    ):
        add(
            "intervals." + key,
            text,
            "src/synthesis/interval_levels.py:FAMILY_ERROR_LEVEL,NORMAL_INTERVAL_Z",
        )
    add(
        "layout.keep_with_next",
        "```{=latex}\n\\needspace{9\\baselineskip}\n```",
        "src/synthesis/report_variables.py:layout.keep_with_next",
    )
    add(
        "stage_value.table",
        stage_value_table(),
        "src/synthesis/stage_value_example.py:stage_value_table",
    )
    for name, env in zip(("ref", "alt"), environments(), strict=True):
        for key, value in (
            ("growth", env.growth),
            ("ratio", env.ratio),
            ("juvenile", env.relative[0]),
            ("adult", env.relative[1]),
        ):
            add(
                f"stage_value.{key}_{name}",
                tex_fraction(value),
                "src/synthesis/stage_value_example.py:solve_environment",
            )
    settings: dict[str, JsonValue] = result.config.model_dump(mode="json")
    rows = ["| Setting | Configured value |", "|---|---|"]
    for key, value in settings.items():
        text = json.dumps(value, allow_nan=False)
        add(
            "study." + key,
            text,
            "study-config.json:" + key + " (validated runtime configuration)",
        )
        rows.append(f"| {key.replace('_', ' ')} | {text} |")
    add(
        "tables.configuration",
        "\n".join(rows),
        "study-config.json (validated runtime configuration)",
    )
    for symbol in symbols():
        add(
            "sym." + symbol.key,
            "$" + symbol.tex + "$",
            "src/synthesis/notation.py:" + symbol.key,
        )
    for key in equation_keys():
        add(
            "eq." + key,
            render_equation(key),
            "src/synthesis/notation.py:equation:" + key,
        )
        add(
            "eqref." + key,
            r"\eqref{eq:" + key + "}",
            "TeX automatic equation reference:" + key,
        )
    add("symbols", render_symbol_table(), "src/synthesis/notation.py:symbols")
    add(
        "tables.reading_guide",
        render_reading_guide_table(),
        "src/synthesis/notation.py:render_reading_guide_table",
    )
    for key, text, source in (
        (
            "results.abstract_growth",
            (
                "In the primary experiment, a separate setting from the switching "
                "design, the matched sensory type's exact EFE-minus-preference-only "
                "growth contrast is "
                f"{result.growth.item(0) - result.preference_only_growth.item(0):+.6f}"
                " log offspring units under the configured geometric bridge."
            ),
            "experiment.npz:growth[0]-preference_only_growth[0]",
        ),
        ("tables.growth", growth_table(result), "experiment.npz"),
        ("tables.controls", controls_table(result), "checks.json"),
        (
            "tables.endpoint_intervals",
            endpoint_interval_table(stats),
            "statistics.json:drift",
        ),
        (
            "tables.paired_contrasts",
            paired_contrast_table(stats),
            "statistics.json:paired",
        ),
        (
            "tables.endpoint_absence",
            endpoint_absence_table(stats),
            "statistics.json:absence",
        ),
        ("tables.planning", planning_table(extension), "extensions.npz:planning"),
        (
            "results.interpretation",
            growth_interpretation(result),
            "experiment.npz:growth,preference_only_growth",
        ),
        (
            "learning.evidence",
            f"{extension.learning_log_evidence:.8f}",
            "extensions.npz:learning_log_evidence",
        ),
        (
            "learning.prequential_evidence",
            f"{extension.learning_prequential_log_evidence:.8f}",
            "extensions.npz:learning_prequential_log_evidence",
        ),
        (
            "learning.final_kl",
            f"{extension.learning_kl[-1]:.8f}",
            "extensions.npz:learning_kl[-1]",
        ),
        (
            "learning.final_loss",
            f"{extension.learning_mean_loss[-1]:.8f}",
            "extensions.npz:learning_mean_loss[-1]",
        ),
    ):
        add(key, text, source)
    catalog = {symbol.key: symbol.tex for symbol in symbols()}
    matrices: list[str] = []
    for key, array in (
        ("A", model.A),
        ("D", model.D),
        ("C", model.C),
        ("R", np.asarray(result.config.reproduction)),
        ("M", result.config.mutation_kernel()),
    ):
        matrices.append(
            numbered_equation("matrix." + key, catalog[key] + "=" + _matrix(array))
        )
    for action in range(model.B.shape[2]):
        matrices.append(
            numbered_equation(
                "matrix.B" + str(action),
                "{"
                + catalog["B"]
                + "}"
                + "^{("
                + catalog["a"]
                + "="
                + str(action)
                + ")}= "
                + _matrix(model.B[:, :, action]),
            )
        )
    add(
        "model.matrices",
        "\n\n".join(matrices),
        "models/evolution_agent.md via admitted GNN extractor; config/experiment.json",
    )
    add(
        "model.type_likelihoods",
        "\n\n".join(
            numbered_equation(
                "matrix.A." + label,
                "{" + catalog["A"] + "}^{\\mathrm{" + label + "}}=" + _matrix(agent.A),
            )
            for label, agent in zip(TYPE_LABELS, inherited_agents(model), strict=True)
        ),
        "src/synthesis/experiment.py:inherited_agents; models/evolution_agent.md",
    )
    pins = TypeAdapter(JsonValue).validate_json(
        (root / "config/upstream_sources.json").read_text()
    )
    if not isinstance(pins, dict):
        raise TypeError("Upstream source registry must be an object")
    for name, key in (("gnn", "gnn_commit"), ("fep_formal", "formal_commit")):
        source = pins.get(name)
        if not isinstance(source, dict) or not isinstance(source.get("revision"), str):
            raise TypeError("Missing upstream revision: " + name)
        revision = source["revision"]
        if not isinstance(revision, str):
            raise TypeError("Invalid upstream revision: " + name)
        add(
            "sources." + key,
            "`" + revision + "`",
            "config/upstream_sources.json:" + name,
        )
    values.extend(formal_values(root, pins))
    concordance = load_concordance(root / "config/ontology_concordance.json")
    crosswalk_source = "src/synthesis/notation.py; src/synthesis/notation_crosswalk.py; config/ontology_concordance.json"
    for group, _, table in crosswalk_tables(concordance):
        add("ontology.notation_crosswalk." + group, table, crosswalk_source)
    add(
        "layout.crosswalk_begin",
        f"```{{=latex}}\n{TABLE_STYLE}\n```",
        "src/synthesis/notation_crosswalk.py:TABLE_STYLE",
    )
    add(
        "layout.crosswalk_end",
        f"```{{=latex}}\n{END_STYLE}\n```",
        "src/synthesis/notation_crosswalk.py:END_STYLE",
    )
    add(
        "ontology.concordance",
        render_concordance(concordance),
        "config/ontology_concordance.json; src/synthesis/ontology.py; registry rendering only",
    )
    add(
        "bibliography",
        render_references(root / "config/references.json"),
        "config/references.json",
    )
    qualification = [
        "| Source and version | Checked access and claim boundary |",
        "|---|------------|",
    ]
    for reference in load_references(root / "config/references.json"):
        access = {
            "full_text": "Full text inspected",
            "abstract_and_metadata": "Abstract and metadata inspected",
            "metadata_only": "Metadata inspected",
        }[reference.qualification]
        qualification.append(
            f"| [@{reference.key}]. [Inspected version]({reference.verification_url}); accessed {reference.accessed}. | {access}. {reference.claim_scope} {reference.limitations} |"
        )
    add(
        "sources.qualification",
        "\n".join(qualification),
        "config/references.json:qualification,claim_scope,limitations",
    )
    return ManuscriptRegistry(tuple(values))
