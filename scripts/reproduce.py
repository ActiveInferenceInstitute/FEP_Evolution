# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "matplotlib", "jax", "pydantic"]
# ///
# Run: uv run --frozen --extra integration python -m scripts.reproduce
"""Reproduce the source-bound GNN, numerical, formal, and manuscript artifacts."""

import json
import os
import subprocess
import sys
import traceback
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from pydantic import JsonValue, TypeAdapter

from src.synthesis.gnn_ontology import (
    MODEL_ONTOLOGY_ARTIFACT,
    ModelOntologyEvidence,
    render_annotation_summary,
)
from src.synthesis.manuscript import ManuscriptRegistry, ManuscriptValue
from src.synthesis.manuscript_build import render_manuscript
from src.synthesis.model_audit_receipt import AllModelsReceipt
from src.synthesis.observation_sufficiency import MODEL as OBSERVATION_MODEL
from src.synthesis.observation_sufficiency_figure import (
    write_observation_sufficiency_figure,
)
from src.synthesis.observation_sufficiency_report import (
    ARTIFACT as OBSERVATION_ARTIFACT,
)
from src.synthesis.observation_sufficiency_report import (
    load_observation_evidence,
    observation_values,
)
from src.synthesis.paired_exit_survey import MODEL as PAIRED_SURVEY_MODEL
from src.synthesis.paired_exit_survey_figure import write_paired_survey_figure
from src.synthesis.paired_exit_survey_report import ARTIFACT as PAIRED_SURVEY_ARTIFACT
from src.synthesis.paired_exit_survey_report import (
    load_paired_survey_evidence,
    paired_survey_values,
)
from src.synthesis.render_tools import verify_render_tools
from src.synthesis.report_variables import build_registry
from src.synthesis.reproduction_products import run_numeric_products
from src.synthesis.reproduction_receipt import RunEvidence, finish_reproduction
from src.synthesis.rg_memory_report import rg_memory_values
from src.synthesis.software import load_software, verify_software_environment
from src.synthesis.source_admission import UpstreamError
from src.synthesis.source_lineage import (
    ROOT,
    execution_delta,
    source_hashes,
)
from src.synthesis.switching_report import switching_values
from src.synthesis.systems_report import systems_values
from src.synthesis.upstream import load_gnn_model, verify_gnn_parity, verify_source

__all__ = ["ROOT", "execution_delta", "main", "render_manuscript", "source_hashes"]


def _reproduce(output: Path) -> None:
    initial = source_hashes()
    software_inventory = load_software()
    software = verify_software_environment(software_inventory)
    render_tools = verify_render_tools(software_inventory)
    gnn_root = Path(os.environ["GNN_ROOT"]).resolve()
    formal_root = Path(os.environ["FEP_FORMAL_ROOT"]).resolve()
    gnn = verify_source(gnn_root, "gnn")
    formal = verify_source(formal_root, "fep_formal")
    model_path = ROOT / "models/evolution_agent.md"
    model = load_gnn_model(model_path, gnn_root)
    parity = verify_gnn_parity(model_path, gnn_root)
    tests = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "--cov=src",
            "--cov-fail-under=90",
            "--junitxml",
            str(output / "tests.xml"),
            "--cov-report=term-missing",
            f"--cov-report=json:{output / 'coverage.json'}",
        ],
        cwd=ROOT,
        env={**os.environ, "COVERAGE_FILE": str(output / ".coverage")},
        capture_output=True,
        text=True,
        check=False,
    )
    _ = (output / "tests.log").write_text(tests.stdout + tests.stderr)
    tests.check_returncode()
    products = run_numeric_products(model, output, gnn_root)
    model_audit = subprocess.run(
        [sys.executable, "-m", "scripts.audit_gnn_models"],
        cwd=ROOT,
        env={
            **os.environ,
            "FEP_GNN_AUDIT_OUTPUT_DIR": str(output / "gnn-audit"),
            "PYTHONPATH": os.pathsep.join(
                (str(ROOT / "src"), os.environ.get("PYTHONPATH", ""))
            ).rstrip(os.pathsep),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    _ = (output / "gnn-audit-runner.log").write_text(
        model_audit.stdout + model_audit.stderr
    )
    model_audit.check_returncode()
    audit_report = AllModelsReceipt.model_validate_json(
        (output / "gnn-audit/summary.json").read_bytes()
    )
    observation_audit = next(
        item for item in audit_report.models if item.path == OBSERVATION_MODEL
    )
    observation = load_observation_evidence(output / OBSERVATION_ARTIFACT)
    _ = write_observation_sufficiency_figure(
        output / "figures",
        observation.evidence,
        observation.posterior,
        observation.forecast,
    )
    paired_audit = next(
        item for item in audit_report.models if item.path == PAIRED_SURVEY_MODEL
    )
    paired = load_paired_survey_evidence(output / PAIRED_SURVEY_ARTIFACT)
    _ = write_paired_survey_figure(output / "figures", paired)
    atlas_process = subprocess.run(
        [sys.executable, "-m", "scripts.build_information_atlas"],
        cwd=ROOT,
        env={**os.environ, "FEP_ATLAS_OUTPUT_DIR": str(output / "atlas")},
        capture_output=True,
        text=True,
        check=False,
    )
    _ = (output / "atlas-runner.log").write_text(
        atlas_process.stdout + atlas_process.stderr
    )
    atlas_process.check_returncode()
    atlas_summary = TypeAdapter(dict[str, JsonValue]).validate_json(
        (output / "atlas/summary.json").read_bytes()
    )
    if atlas_summary.get("success") is not True or atlas_summary.get(
        "local_sources"
    ) != dict(initial):
        raise UpstreamError("Atlas does not report success for the same local sources")
    annotation_path = output / "atlas" / MODEL_ONTOLOGY_ARTIFACT
    annotation_bytes = annotation_path.read_bytes()
    atlas_outputs = atlas_summary.get("outputs")
    if (
        not isinstance(atlas_outputs, dict)
        or atlas_outputs.get(MODEL_ONTOLOGY_ARTIFACT)
        != sha256(annotation_bytes).hexdigest()
    ):
        raise UpstreamError("Atlas does not bind the GNN ontology annotation evidence")
    annotation_table = ManuscriptValue(
        "ontology.native_annotations",
        render_annotation_summary(
            TypeAdapter(ModelOntologyEvidence).validate_json(annotation_bytes)
        ),
        "atlas/" + MODEL_ONTOLOGY_ARTIFACT,
    )
    build = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_lean_build.py"),
            str(formal_root),
            "--output-dir",
            str(output / "formal"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    _ = (output / "formal-runner.log").write_text(build.stdout + build.stderr)
    build.check_returncode()
    registry = build_registry(
        model,
        products.experiment,
        products.extension,
        products.statistics,
        ROOT,
        bridge=products.bridge,
        validation=products.validation,
        biological=products.biological,
        biological_ensembles=products.ensembles,
        rg=products.rg,
        synaptic=products.synaptic,
        synaptic_crossed=products.synaptic_crossed,
        foraging=products.foraging,
    )
    render_manuscript(
        output,
        ManuscriptRegistry(
            registry.values
            + systems_values(products.ecosystem, products.operator)
            + switching_values(products.switching)
            + rg_memory_values(products.rg_memory)
            + observation_values(
                observation, observation_audit.execution.posterior_calls
            )
            + paired_survey_values(paired, paired_audit.execution.posterior_calls)
            + (annotation_table,)
        ),
    )
    from scripts.check_manuscript import check_manuscript

    check_manuscript(output)
    finish_reproduction(
        output,
        products,
        RunEvidence(
            initial,
            software_inventory,
            software,
            render_tools,
            gnn,
            formal,
            parity,
            atlas_summary,
        ),
    )


def main() -> None:
    """Invalidate previous success before any gate; retain failures and old receipts."""
    output = Path(
        os.environ.get("FEP_OUTPUT_DIR", str(ROOT / "output/revision"))
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "receipt.json"
    if receipt.exists():
        archive = output / "prior-receipts"
        archive.mkdir(exist_ok=True)
        _ = receipt.rename(archive / f"{uuid4()}.json")
    _ = receipt.write_text(json.dumps({"success": False, "status": "running"}) + "\n")
    try:
        _reproduce(output)
    except Exception as error:
        _ = receipt.write_text(
            json.dumps({"success": False, "status": "failed", "error": str(error)})
            + "\n"
        )
        _ = (output / f"failure-{uuid4()}.log").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
