"""Read-only verification that a completed artifact matches its sources and outputs."""

import os
import re
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from scripts.run_lean_build import MODULES, compiled_artifact_hashes
from synthesis.frontmatter import CONCORDANCE_PAGES
from synthesis.manuscript_structure import (
    MANUSCRIPT_PREAMBLE,
    MANUSCRIPT_SECTIONS,
    NARRATIVE_FIGURES,
)
from synthesis.model_audit_receipt import OWNER, SystemsReceipt
from synthesis.publication import load_publication
from synthesis.render_tools import RenderToolReceipt, check_render_tool_version
from synthesis.software import load_software
from synthesis.source_admission import SourcePin
from synthesis.source_lineage import ROOT, source_hashes
from synthesis.study_acceptance import check_studies, check_systems
from synthesis.study_scope import StudyIndex, check_scope, read_receipt

FAMILIES: Final = frozenset(
    {
        "baseline",
        "extensions",
        "bridges",
        "biology",
        "synaptic",
        "ecosystem",
        "switching",
    }
)
REQUIRED_INPUTS: Final = frozenset(
    {
        ".python-version",
        ".basedpyright/baseline.json",
        "models/synaptic_sequence.md",
        "models/first_exit_observation.md",
        "models/paired_exit_survey.md",
        "models/rg_filter_channel.md",
        "models/synaptic_precision.md",
        "models/switching_comparator.md",
        "models/bayes_reference.md",
        "models/dirichlet_likelihood.md",
        "src/synthesis/dirichlet_model.py",
        "src/synthesis/gnn_audit_dirichlet.py",
        "src/synthesis/experiment_reference.py",
        "src/synthesis/gnn_audit_reference.py",
        "src/synthesis/switching_comparator.py",
        "src/synthesis/gnn_audit_comparator.py",
        "src/synthesis/synaptic_precision.py",
        "src/synthesis/gnn_audit_precision.py",
        "src/synthesis/rg_filter_model.py",
        "src/synthesis/gnn_audit_filter.py",
        "src/synthesis/paired_exit_survey.py",
        "src/synthesis/paired_exit_survey_report.py",
        "src/synthesis/paired_exit_survey_figure.py",
        "src/synthesis/observation_sufficiency.py",
        "src/synthesis/observation_sufficiency_report.py",
        "src/synthesis/observation_sufficiency_figure.py",
        "src/synthesis/gnn_audit_observation.py",
        "models/evolution_environment.md",
        "models/biological_forager.md",
        "src/synthesis/biological_forager.py",
        "config/renormalization.json",
        "config/synaptic.json",
        "config/foraging.json",
        "data/empirical/webb2025_patches.npz",
        "data/empirical/webb2025_provenance.json",
        "src/synthesis/foraging_records.py",
        "src/synthesis/foraging_models.py",
        "src/synthesis/foraging_belief.py",
        "src/synthesis/gnn_audit_foraging.py",
        "models/foraging_belief.md",
        "src/synthesis/foraging_report.py",
        "src/synthesis/foraging_figure.py",
        "config/biological_ensembles.json",
        "config/software_sources.json",
        (MANUSCRIPT_SECTIONS / "20_current_atlas.md").as_posix(),
        (MANUSCRIPT_SECTIONS / "21_formal_assumptions.md").as_posix(),
        "config/template_source.json",
        "src/synthesis/template_rendering.py",
        "src/synthesis/template_source_imports.py",
        "src/synthesis/render_tools.py",
        "models/ecosystem_agent.md",
        "src/synthesis/ecosystem_passage.py",
        "config/ecosystem.json",
        "config/switching.json",
        "models/phenotypic_switching.md",
        "src/synthesis/switching.py",
        "src/synthesis/switching_controller.py",
        "src/synthesis/switching_growth.py",
        "src/synthesis/switching_acceptance.py",
        "src/synthesis/switching_config.py",
        "src/synthesis/switching_types.py",
        "src/synthesis/switching_design.py",
        "src/synthesis/switching_statistics.py",
        "src/synthesis/switching_bridges.py",
        "src/synthesis/switching_export.py",
        "src/synthesis/switching_report.py",
        "src/synthesis/switching_figures.py",
        "src/synthesis/gnn_orientation.py",
        "config/manuscript_order.json",
        "config/concordance_domains.json",
        "config/rg_memory.json",
        "src/synthesis/rg_hierarchy.py",
        "src/synthesis/rg_memory.py",
        "src/synthesis/rg_memory_acceptance.py",
        "src/synthesis/rg_memory_case.py",
        "src/synthesis/rg_memory_design.py",
        "src/synthesis/rg_memory_export.py",
        "src/synthesis/rg_memory_entropy.py",
        "src/synthesis/rg_memory_evidence.py",
        "src/synthesis/rg_memory_figures.py",
        "src/synthesis/rg_memory_report.py",
        "src/synthesis/rg_memory_study.py",
        "src/synthesis/rg_memory_types.py",
        "src/synthesis/rg_resolvent.py",
        "src/synthesis/rg_volterra.py",
        "src/synthesis/domain_structure.py",
        "src/synthesis/frontmatter.py",
        "src/synthesis/concordance_abstracts.py",
        "src/synthesis/narrative_figures.py",
        (MANUSCRIPT_SECTIONS / "02_introduction.md").as_posix(),
        (MANUSCRIPT_SECTIONS / "03_00_methods_design.md").as_posix(),
        (MANUSCRIPT_SECTIONS / "03_methodology.md").as_posix(),
        (MANUSCRIPT_SECTIONS / "01_01_graphical_abstracts.md").as_posix(),
        "src/synthesis/manuscript_structure.py",
        "src/synthesis/operator_witness.py",
        "src/synthesis/source_lineage.py",
        "src/synthesis/model_audit_receipt.py",
        "src/synthesis/study_acceptance.py",
        "src/synthesis/synaptic_config.py",
        "src/synthesis/synaptic_study.py",
        "src/synthesis/synaptic_crossed.py",
        "src/synthesis/synaptic_replay.py",
        "scripts/audit_gnn_models.py",
        "src/synthesis/gnn_audit.py",
        "src/synthesis/gnn_audit_export.py",
        (MANUSCRIPT_SECTIONS / "03c_ecosystem_methods.md").as_posix(),
        (MANUSCRIPT_SECTIONS / "03d_operator_methods.md").as_posix(),
        (MANUSCRIPT_SECTIONS / "04c_ecosystem_results.md").as_posix(),
        (MANUSCRIPT_SECTIONS / "04d_operator_results.md").as_posix(),
    }
)
REQUIRED_OUTPUTS: Final = frozenset(
    {
        "experiment.npz",
        "extensions.npz",
        "bridges.npz",
        "population-validation.npz",
        "rg-memory/summary.json",
        "rg-memory/arrays.npz",
        "figures/rg-memory-initial-forcing.png",
        "figures/rg-memory-initial-forcing.svg",
        "figures/rg-memory-initial-forcing.pdf",
        "figures/rg-nested-semigroup.png",
        "figures/rg-nested-semigroup.svg",
        "figures/rg-nested-semigroup.pdf",
        *(f"figures/rg-filtering-budget.{suffix}" for suffix in ("pdf", "png", "svg")),
        *(
            f"figures/rg-survival-conditioning.{suffix}"
            for suffix in ("pdf", "png", "svg")
        ),
        *(
            f"figures/{stem}.{suffix}"
            for stem, _ in CONCORDANCE_PAGES
            for suffix in ("pdf", "png", "svg")
        ),
        *(
            f"figures/{stem}.{suffix}"
            for stem in NARRATIVE_FIGURES
            for suffix in ("pdf", "png", "svg")
        ),
        "renormalization.npz",
        "renormalization.json",
        "synaptic-study.npz",
        "synaptic-study.json",
        "synaptic-crossed.npz",
        "synaptic-crossed.json",
        "foraging-study.json",
        "foraging-study.npz",
        "reference-tables.json",
        "learning-model.json",
        *(
            f"figures/foraging-leaving-rules.{suffix}"
            for suffix in ("pdf", "png", "svg")
        ),
        "biological_settings.json",
        "biological_settings.npz",
        "biological_ensembles.json",
        "biological_ensembles.npz",
        "ecosystem/summary.json",
        "ecosystem/arrays.npz",
        "switching/summary.json",
        "switching/arrays.npz",
        "operator-witness.json",
        "operator-witness.npz",
        "gnn-audit/summary.json",
        "gnn-audit/first_exit_observation.npz",
        "gnn-audit/paired_exit_survey.npz",
        *(
            f"figures/paired-survey-calibration.{suffix}"
            for suffix in ("pdf", "png", "svg")
        ),
        *(
            f"figures/observation-sufficiency.{suffix}"
            for suffix in ("pdf", "png", "svg")
        ),
        "references.bib",
        "manuscript.bbl",
        "manuscript.aux",
        "bibtex.log",
        "manuscript.pdf",
        "manuscript.tex",
        "manuscript.log",
        "manuscript.blg",
        "manuscript.toc",
        "template-rendering.json",
        "template-native-tools.json",
        "template-original-body.md",
        "template-project/manuscript/config.yaml",
        "manuscript.md",
        "manuscript-variables.json",
        "tests.xml",
        "coverage.json",
        "formal/summary.json",
        "atlas-runner.log",
        "atlas/index.html",
        "atlas/summary.json",
        "atlas/atlas-arrays.npz",
        "atlas/gnn-ontology-bindings.json",
        *(
            f"atlas/figures/{stem}.{suffix}"
            for stem in (
                "selection-information-atlas",
                "selection-transmission-boundary",
                "replicator-cycling-witness",
                "native-gnn-resource-controller",
            )
            for suffix in ("pdf", "png", "svg")
        ),
        *(
            f"figures/{stem}.{suffix}"
            for stem in (
                "rg-information-budget",
                "rg_scale_flow",
                "rg_closure_validation",
                "synaptic_selection",
                "synaptic_sequence",
                "multiscale_structure",
                "biological_populations",
                "biological_mechanisms",
                "ecosystem-cue-contrast",
                "ecosystem-cue-strength",
                "ecosystem-first-passage",
                "ecosystem-feedback",
                "switching-growth",
                "operator-classical-boundary",
            )
            for suffix in ("pdf", "png", "svg")
        ),
    }
)


class Execution(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True, extra="forbid")
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    posterior_calls: int = Field(ge=0)
    action_score_calls: int = Field(ge=0)


class Production(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True, extra="forbid")
    root: str
    revision: str
    owner_sha256: str
    jax_version: str
    gnn_version: str
    models: list[Execution]
    semantics: str


def check_production(
    production: Production, families: dict[str, list[Execution]]
) -> None:
    if frozenset(families) != FAMILIES:
        raise RuntimeError("Missing or unexpected production families")
    totals: dict[str, tuple[int, int]] = {}
    for name, models in families.items():
        if not models or len({m.model_sha256 for m in models}) != len(models):
            raise RuntimeError(f"Missing or duplicate production models: {name}")
        if sum(m.posterior_calls for m in models) <= 0 or (
            name != "synaptic" and sum(m.action_score_calls for m in models) <= 0
        ):
            raise RuntimeError(f"Zero production calls: {name}")
        for model in models:
            p, a = totals.get(model.model_sha256, (0, 0))
            totals[model.model_sha256] = (
                p + model.posterior_calls,
                a + model.action_score_calls,
            )
    observed = {
        m.model_sha256: (m.posterior_calls, m.action_score_calls)
        for m in production.models
    }
    if len(observed) != len(production.models) or totals != observed:
        raise RuntimeError("Production family counters do not match epoch")


class Source(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    root: str
    revision: str
    owners: list[tuple[str, str]]


class TemplateReceipt(BaseModel):
    """Portable custody evidence from the native template execution boundary."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    source: Source
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    native_modules: list[tuple[str, str, str]]
    inputs: list[tuple[str, str]]
    native_artifacts: list[tuple[str, str]]
    exported_artifacts: list[tuple[str, str]]


class FormalReceipt(BaseModel):
    """Lean gate evidence with additional build details retained verbatim."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="allow"
    )
    success: bool
    upstream_revision: str
    source_sha256: str
    project_import_closure: list[str]
    build_returncode: int
    negative_returncode: int
    axiom_control_rejected: bool
    olean_sha256: str
    compiled_artifacts: dict[str, str]


class Receipt(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True)
    success: bool
    local_sources: dict[str, str]
    outputs: dict[str, str]
    gnn_production: Production
    scope: StudyIndex
    production_families: dict[str, list[Execution]]
    gnn: Source
    fep_formal: Source
    formal_receipt: FormalReceipt
    template_rendering: TemplateReceipt
    render_tools: tuple[RenderToolReceipt, ...]


class TemplateReceiptError(RuntimeError):
    """Template execution evidence no longer matches its selection or artifacts."""

    reason: str

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def check_template(output: Path, receipt: Receipt) -> None:
    """Check source and native/export custody without requiring upstream checkouts."""
    template = receipt.template_rendering
    stored = TemplateReceipt.model_validate_json(
        (output / "template-rendering.json").read_bytes()
    )
    if template != stored:
        raise TemplateReceiptError(
            "Embedded template receipt differs from retained template-rendering.json"
        )
    manifest = ROOT / "config/template_source.json"
    pin = TypeAdapter(dict[str, SourcePin]).validate_json(manifest.read_bytes())[
        "template"
    ]
    if template.manifest_sha256 != sha256(manifest.read_bytes()).hexdigest():
        raise TemplateReceiptError("Template manifest hash mismatch")
    if (
        template.source.revision != pin.revision
        or dict(template.source.owners) != pin.sha256
    ):
        raise TemplateReceiptError("Template source pin mismatch")
    for pairs in (
        template.source.owners,
        template.inputs,
        template.native_artifacts,
        template.exported_artifacts,
    ):
        if not pairs or len(dict(pairs)) != len(pairs):
            raise TemplateReceiptError("Empty or duplicate template evidence mapping")
    names = [name for name, _, _ in template.native_modules]
    if len(set(names)) != len(names) or not {
        "infrastructure",
        "infrastructure.rendering",
    } <= set(names):
        raise TemplateReceiptError("Missing or duplicate native template imports")
    for name, relative, digest in template.native_modules:
        if (
            not (name == "infrastructure" or name.startswith("infrastructure."))
            or not relative.endswith(".py")
            or pin.sha256.get(relative) != digest
        ):
            raise TemplateReceiptError(
                "Native template module is outside admitted source hashes"
            )
    inputs = dict(template.inputs)
    required = {
        "preamble-source",
        "header-source",
        "original-body",
        "publication-config",
        "template-project/manuscript/config.yaml",
    }
    if not required <= inputs.keys():
        raise TemplateReceiptError("Missing native template inputs")
    bindings = dict(receipt.outputs)
    bindings.update(
        {
            "preamble-source": receipt.local_sources[MANUSCRIPT_PREAMBLE.as_posix()],
            "header-source": receipt.local_sources["scripts/manuscript_header.tex"],
            "original-body": receipt.outputs["template-original-body.md"],
            "publication-config": sha256(
                load_publication(ROOT).model_dump_json().encode()
            ).hexdigest(),
        }
    )
    if any(bindings.get(name) != digest for name, digest in template.inputs):
        raise TemplateReceiptError("Native template input hash mismatch")
    native, exported = (
        dict(template.native_artifacts),
        dict(template.exported_artifacts),
    )
    suffixes = [Path(relative).suffix for relative in native]
    if len(set(suffixes)) != len(suffixes) or not {
        ".pdf",
        ".tex",
        ".aux",
        ".log",
        ".bbl",
        ".blg",
        ".toc",
    } <= set(suffixes):
        raise TemplateReceiptError(
            "Missing or duplicate native compiled template artifacts"
        )
    if set(exported) != {"manuscript" + suffix for suffix in suffixes} | {"bibtex.log"}:
        raise TemplateReceiptError("Native/exported template artifact mappings differ")
    for relative, digest in native.items():
        name = "manuscript" + Path(relative).suffix
        if (
            not relative.startswith("template-project/output/pdf/")
            or exported.get(name) != digest
            or receipt.outputs.get(relative) != digest
            or receipt.outputs.get(name) != digest
        ):
            raise TemplateReceiptError(
                "Native/exported template artifact hash mismatch"
            )
    bibliography_hash = next(
        digest for relative, digest in native.items() if relative.endswith(".blg")
    )
    if (
        exported["bibtex.log"] != bibliography_hash
        or receipt.outputs.get("bibtex.log") != bibliography_hash
    ):
        raise TemplateReceiptError(
            "Native/exported template bibliography log hash mismatch"
        )


def check_render_tools(output: Path, receipt: Receipt) -> None:
    """Verify retained native-tool identities and exact versions without probing binaries."""
    stored = TypeAdapter(tuple[RenderToolReceipt, ...]).validate_json(
        (output / "template-native-tools.json").read_bytes(),
        strict=True,
    )
    if receipt.render_tools != stored:
        raise TemplateReceiptError(
            "Embedded native-tool receipt differs from retained sidecar"
        )
    if len(stored) != 4 or {tool.name for tool in stored} != {
        "Pandoc",
        "XeTeX",
        "BibTeX",
        "Pandoc Crossref",
    }:
        raise TemplateReceiptError(
            "Native-tool receipt requires exactly four rendering executables"
        )
    inventory = load_software()
    for tool in stored:
        if (
            not Path(tool.path).is_absolute()
            or re.fullmatch(r"[0-9a-f]{64}", tool.sha256) is None
        ):
            raise TemplateReceiptError(
                "Native-tool receipt lacks an absolute path or SHA256 identity"
            )
        check_render_tool_version(tool.name, tool.version_output, inventory)


def check_formal(output: Path, receipt: Receipt) -> None:
    """Verify the retained Lean objects against the independently bound summary."""
    formal = output / "formal"
    summary = formal / "summary.json"
    if any(
        path.is_symlink()
        for path in (
            formal,
            formal / "imports",
            formal / "imports/FepSketches",
            summary,
        )
    ):
        raise RuntimeError("Linked Lean evidence path in formal output")
    stored = FormalReceipt.model_validate_json(summary.read_bytes())
    if stored != receipt.formal_receipt:
        raise RuntimeError(
            "Embedded Lean receipt differs from retained formal/summary.json"
        )
    if (
        not stored.success
        or stored.build_returncode != 0
        or stored.negative_returncode == 0
        or not stored.axiom_control_rejected
    ):
        raise RuntimeError("Lean receipt lacks successful build and negative controls")
    if (
        stored.upstream_revision != receipt.fep_formal.revision
        or stored.source_sha256 != receipt.local_sources.get("formal/Evolution.lean")
        or stored.project_import_closure != list(MODULES)
    ):
        raise RuntimeError("Lean receipt source or import closure mismatch")
    try:
        actual = compiled_artifact_hashes(formal, MODULES)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot verify compiled Lean artifacts: {exc}") from exc
    if actual.keys() != stored.compiled_artifacts.keys():
        raise RuntimeError("Missing or unexpected compiled Lean artifact bindings")
    for relative, digest in actual.items():
        if digest != stored.compiled_artifacts[relative]:
            raise RuntimeError(f"Compiled Lean artifact changed: {relative}")
    if actual["Evolution.olean"] != stored.olean_sha256:
        raise RuntimeError(
            "Downstream Evolution.olean hash differs from the build receipt"
        )


def check_receipt(output: Path) -> None:
    """Reject incomplete runs, source drift, escaped paths, and altered artifacts."""
    output = output.resolve()
    receipt = Receipt.model_validate_json(read_receipt(output / "receipt.json"))
    if receipt.success is not True:
        raise RuntimeError("Reproduction receipt does not report success")
    if receipt.local_sources != dict(source_hashes()):
        raise RuntimeError("Reproduction sources have changed")
    if not REQUIRED_INPUTS <= receipt.local_sources.keys():
        raise RuntimeError("Missing required source inputs")
    missing = REQUIRED_OUTPUTS - receipt.outputs.keys()
    if missing:
        raise RuntimeError(f"Missing required outputs: {sorted(missing)}")
    pins = TypeAdapter(dict[str, SourcePin]).validate_json(
        (ROOT / "config/upstream_sources.json").read_text()
    )
    for name, source in (("gnn", receipt.gnn), ("fep_formal", receipt.fep_formal)):
        if (
            source.revision != pins[name].revision
            or dict(source.owners) != pins[name].sha256
        ):
            raise RuntimeError(f"Source pin mismatch: {name}")
    if (
        receipt.gnn_production.revision != pins["gnn"].revision
        or receipt.gnn_production.owner_sha256 != pins["gnn"].sha256[OWNER]
        or receipt.gnn_production.root != receipt.gnn.root
    ):
        raise RuntimeError("Production GNN pin mismatch")
    if (
        pins["gnn"].version is None
        or receipt.gnn_production.gnn_version != pins["gnn"].version
    ):
        raise RuntimeError("Production GNN version mismatch")
    check_production(receipt.gnn_production, receipt.production_families)
    check_formal(output, receipt)
    check_template(output, receipt)
    check_render_tools(output, receipt)
    systems = SystemsReceipt.model_validate_json(receipt.model_dump_json())
    check_systems(output, systems)
    check_studies(output, systems)
    check_scope(receipt.scope, receipt.local_sources, receipt.outputs)
    for relative, expected in receipt.outputs.items():
        path = (output / relative).resolve()
        if (
            Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not path.is_relative_to(output)
        ):
            raise RuntimeError("Receipt output escapes artifact directory")
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Reproduction artifact changed: {relative}")


if __name__ == "__main__":
    check_receipt(Path(os.environ.get("FEP_OUTPUT_DIR", str(ROOT / "output/revision"))))
    print("Receipt matches current sources and retained outputs")
