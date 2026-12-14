import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Literal, assert_never

import numpy as np
import pytest
from pydantic import TypeAdapter

from scripts.check_receipt import (
    FAMILIES,
    REQUIRED_OUTPUTS,
    Receipt,
    Source,
    TemplateReceipt,
    check_receipt,
)
from scripts.run_lean_build import MODULES, compiled_artifact_hashes
from synthesis.gnn_runtime import OWNER
from synthesis.model_audit_receipt import SystemsReceipt
from synthesis.publication import load_publication
from synthesis.render_tools import RenderToolReceipt, declared_render_versions
from synthesis.software import SoftwareError, load_software
from synthesis.source_admission import SourcePin
from synthesis.source_lineage import ROOT, source_hashes
from synthesis.study_scope import build_scope
from tests.receipt_fixtures import write_systems_evidence
from tests.replay_fixtures import (
    STUDY_OUTPUTS,
    synaptic_execution,
    write_study_evidence,
)


def test_failed_reproduction_retires_previous_success(tmp_path: Path):
    output = tmp_path / "failed-run"
    output.mkdir()
    (output / "receipt.json").write_text('{"success":true}')
    environment = os.environ.copy()
    environment.pop("GNN_ROOT", None)
    environment["FEP_OUTPUT_DIR"] = str(output)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.reproduce"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert json.loads((output / "receipt.json").read_text())["success"] is False
    previous = list((output / "prior-receipts").glob("*.json"))
    assert len(previous) == 1
    assert json.loads(previous[0].read_text())["success"] is True
    assert list(output.glob("failure-*.log"))


@pytest.fixture
def completed_output(tmp_path: Path) -> Path:
    artifact = tmp_path / "artifact.md"
    artifact.write_text("retained result")
    outputs = {artifact.name: sha256(artifact.read_bytes()).hexdigest()}
    for relative in REQUIRED_OUTPUTS:
        if relative.startswith("rg-memory/"):
            continue
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"retained fixture bytes")
        outputs[relative] = sha256(path.read_bytes()).hexdigest()
    manifest = ROOT / "config/template_source.json"
    template_pin = TypeAdapter(dict[str, SourcePin]).validate_json(
        manifest.read_bytes()
    )["template"]
    native = []
    exported = []
    for suffix in (".pdf", ".tex", ".aux", ".log", ".bbl", ".blg", ".toc"):
        relative = "template-project/output/pdf/" + (
            "fep_evolution_combined.pdf"
            if suffix == ".pdf"
            else "_combined_manuscript" + suffix
        )
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("native retained artifact" + suffix).encode())
        destination = tmp_path / ("manuscript" + suffix)
        destination.write_bytes(path.read_bytes())
        digest = sha256(path.read_bytes()).hexdigest()
        outputs[relative] = outputs[destination.name] = digest
        native.append((relative, digest))
        exported.append((destination.name, digest))
    bibliography_log = tmp_path / "bibtex.log"
    bibliography_log.write_bytes((tmp_path / "manuscript.blg").read_bytes())
    outputs[bibliography_log.name] = sha256(bibliography_log.read_bytes()).hexdigest()
    exported.append((bibliography_log.name, outputs[bibliography_log.name]))
    template = TemplateReceipt(
        source=Source(
            root="unavailable-template-checkout",
            revision=template_pin.revision,
            owners=list(template_pin.sha256.items()),
        ),
        manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
        native_modules=[
            (
                "infrastructure",
                "infrastructure/__init__.py",
                template_pin.sha256["infrastructure/__init__.py"],
            ),
            (
                "infrastructure.rendering",
                "infrastructure/rendering/__init__.py",
                template_pin.sha256["infrastructure/rendering/__init__.py"],
            ),
        ],
        inputs=[
            (
                "preamble-source",
                sha256(
                    (ROOT / "docs/manuscript/sections/00_preamble.md").read_bytes()
                ).hexdigest(),
            ),
            (
                "header-source",
                sha256(
                    (ROOT / "scripts/manuscript_header.tex").read_bytes()
                ).hexdigest(),
            ),
            ("original-body", outputs["template-original-body.md"]),
            (
                "publication-config",
                sha256(load_publication(ROOT).model_dump_json().encode()).hexdigest(),
            ),
            (
                "template-project/manuscript/config.yaml",
                outputs["template-project/manuscript/config.yaml"],
            ),
        ],
        native_artifacts=native,
        exported_artifacts=exported,
    )
    template_path = tmp_path / "template-rendering.json"
    template_path.write_text(template.model_dump_json())
    outputs[template_path.name] = sha256(template_path.read_bytes()).hexdigest()
    versions = declared_render_versions(load_software())
    headers = (
        ("Pandoc", "pandoc " + versions["Pandoc"]),
        (
            "XeTeX",
            "XeTeX 3.141592653-2.6-"
            + versions["XeTeX"]
            + " (TeX Live "
            + versions["TeX Live"]
            + ")",
        ),
        (
            "BibTeX",
            "BibTeX " + versions["BibTeX"] + " (TeX Live " + versions["TeX Live"] + ")",
        ),
        (
            "Pandoc Crossref",
            "pandoc-crossref v"
            + versions["Pandoc Crossref"]
            + "\nBuilt with pandoc v"
            + versions["Pandoc"],
        ),
    )
    render_tools = tuple(
        RenderToolReceipt(
            name,
            "/unavailable-native-tools/" + name.replace(" ", "-"),
            str(index) * 64,
            header,
        )
        for index, (name, header) in enumerate(headers, start=1)
    )
    tool_path = tmp_path / "template-native-tools.json"
    tool_path.write_bytes(
        TypeAdapter(tuple[RenderToolReceipt, ...]).dump_json(render_tools)
    )
    outputs[tool_path.name] = sha256(tool_path.read_bytes()).hexdigest()
    pins = json.loads((ROOT / "config/upstream_sources.json").read_text())
    formal_dir = tmp_path / "formal"
    compiled_dir = formal_dir / "imports/FepSketches"
    compiled_dir.mkdir(parents=True)
    (formal_dir / "Evolution.olean").write_bytes(b"downstream Lean fixture")
    for module in MODULES:
        for suffix in (".olean", ".olean.private", ".olean.server", ".ir", ".ir.sig"):
            name = module + suffix
            (compiled_dir / name).write_bytes(name.encode())
    compiled = compiled_artifact_hashes(formal_dir, MODULES)
    formal = {
        "success": True,
        "upstream_revision": pins["fep_formal"]["revision"],
        "source_sha256": sha256(
            (ROOT / "formal/Evolution.lean").read_bytes()
        ).hexdigest(),
        "project_import_closure": list(MODULES),
        "build_returncode": 0,
        "negative_returncode": 1,
        "axiom_control_rejected": True,
        "olean_sha256": compiled["Evolution.olean"],
        "compiled_artifacts": compiled,
    }
    summary = formal_dir / "summary.json"
    summary.write_text(json.dumps(formal))
    outputs["formal/summary.json"] = sha256(summary.read_bytes()).hexdigest()
    model = {"model_sha256": "a" * 64, "posterior_calls": 2, "action_score_calls": 4}
    synaptic = synaptic_execution()
    comparator = {
        "model_sha256": dict(source_hashes())["models/switching_comparator.md"],
        "posterior_calls": 6,
        "action_score_calls": 0,
    }
    receipt = {
        "success": True,
        "local_sources": dict(source_hashes()),
        "outputs": outputs,
        "gnn": {
            "root": "fixture",
            "revision": pins["gnn"]["revision"],
            "owners": list(pins["gnn"]["sha256"].items()),
        },
        "fep_formal": {
            "root": "fixture",
            "revision": pins["fep_formal"]["revision"],
            "owners": list(pins["fep_formal"]["sha256"].items()),
        },
        "gnn_production": {
            "root": "fixture",
            "revision": pins["gnn"]["revision"],
            "owner_sha256": pins["gnn"]["sha256"][OWNER],
            "jax_version": "fixture",
            "gnn_version": pins["gnn"]["version"],
            "semantics": "fixture",
            "models": [
                {
                    **model,
                    "posterior_calls": 2 * (len(FAMILIES) - 1),
                    "action_score_calls": 4 * (len(FAMILIES) - 1),
                },
                synaptic.model_dump(),
                comparator,
            ],
        },
        "production_families": {
            name: (
                [synaptic.model_dump()]
                if name == "synaptic"
                else [model.copy(), comparator.copy()]
                if name == "switching"
                else [model.copy()]
            )
            for name in FAMILIES
        },
        "formal_receipt": formal,
        "template_rendering": template.model_dump(mode="json"),
        "render_tools": [asdict(tool) for tool in render_tools],
    }
    systems = write_systems_evidence(
        tmp_path, SystemsReceipt.model_validate_json(json.dumps(receipt)), ROOT
    )
    systems = write_study_evidence(tmp_path, systems)
    receipt["outputs"] = systems.outputs
    receipt["scope"] = build_scope(systems.local_sources, systems.outputs).model_dump(
        mode="json"
    )
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    return tmp_path


def _store_template_receipt(output: Path, receipt: Receipt) -> None:
    """Retain matching outer/inner JSON so negative controls reach custody checks."""
    artifact = output / "template-rendering.json"
    artifact.write_text(receipt.template_rendering.model_dump_json())
    outputs = {
        **receipt.outputs,
        artifact.name: sha256(artifact.read_bytes()).hexdigest(),
    }
    (output / "receipt.json").write_text(
        receipt.model_copy(update={"outputs": outputs}).model_dump_json()
    )


def test_current_receipt_is_accepted(completed_output: Path):
    check_receipt(completed_output)


def test_altered_artifact_is_rejected(completed_output: Path):
    (completed_output / "artifact.md").write_text("changed result")
    with pytest.raises(RuntimeError, match="artifact changed"):
        check_receipt(completed_output)


@pytest.mark.parametrize("relative", STUDY_OUTPUTS)
def test_altered_synaptic_or_foraging_bytes_are_rejected(
    completed_output: Path, relative: str
):
    path = completed_output / relative
    path.write_bytes(path.read_bytes() + b"changed bytes")
    with pytest.raises(RuntimeError, match="hash/path mismatch"):
        check_receipt(completed_output)


def test_rehashed_synaptic_archive_is_rejected_by_replay(completed_output: Path):
    archive = completed_output / "synaptic-crossed.npz"
    with np.load(archive, allow_pickle=False) as retained:
        arrays = {name: retained[name] for name in retained.files}
    arrays["relocation_mask"][2, 0, 0, 0] = 1 - arrays["relocation_mask"][2, 0, 0, 0]
    np.savez_compressed(archive, allow_pickle=False, **arrays)
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    receipt["outputs"][archive.name] = sha256(archive.read_bytes()).hexdigest()
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="Synaptic replay rejected"):
        check_receipt(completed_output)


def test_missing_downstream_lean_object_is_rejected(completed_output: Path):
    (completed_output / "formal/Evolution.olean").unlink()
    with pytest.raises(
        RuntimeError, match=r"Missing or linked compiled artifact: .*Evolution\.olean"
    ):
        check_receipt(completed_output)


def test_altered_fresh_lean_import_is_rejected(completed_output: Path):
    relative = "imports/FepSketches/finite_probability.olean.private"
    (completed_output / "formal" / relative).write_bytes(b"changed Lean fixture")
    with pytest.raises(RuntimeError, match="Compiled Lean artifact changed"):
        check_receipt(completed_output)


def test_omitted_lean_object_binding_is_rejected(completed_output: Path):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    formal = receipt["formal_receipt"]
    del formal["compiled_artifacts"]["Evolution.olean"]
    summary = completed_output / "formal/summary.json"
    summary.write_text(json.dumps(formal))
    receipt["outputs"]["formal/summary.json"] = sha256(summary.read_bytes()).hexdigest()
    path.write_text(json.dumps(receipt))
    with pytest.raises(
        RuntimeError, match="Missing or unexpected compiled Lean artifact bindings"
    ):
        check_receipt(completed_output)


def test_altered_source_fingerprint_is_rejected(completed_output: Path):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    receipt["local_sources"]["README.md"] = "0" * 64
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="sources have changed"):
        check_receipt(completed_output)


@pytest.mark.parametrize("relative", sorted(REQUIRED_OUTPUTS))
def test_omitted_required_output_is_rejected(completed_output: Path, relative: str):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    del receipt["outputs"][relative]
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="Missing required outputs"):
        check_receipt(completed_output)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_missing_production_family_is_rejected(completed_output: Path, family: str):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    del receipt["production_families"][family]
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="production families"):
        check_receipt(completed_output)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_zero_production_counts_are_rejected(completed_output: Path, family: str):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    for model in receipt["production_families"][family]:
        model["posterior_calls"] = 0
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="Zero production calls"):
        check_receipt(completed_output)


def test_binary_input_mutation_changes_fingerprint(tmp_path: Path):
    import shutil

    for name in (
        "README.md",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".basedpyright",
        "data",
    ):
        source = ROOT / name
        if source.is_dir():
            shutil.copytree(source, tmp_path / name)
        else:
            shutil.copyfile(source, tmp_path / name)
    before = dict(source_hashes(tmp_path))
    binary = tmp_path / "data/reference/DEM_Dendrites.mat"
    binary.write_bytes(binary.read_bytes() + b"mutation")
    after = dict(source_hashes(tmp_path))
    assert (
        before["data/reference/DEM_Dendrites.mat"]
        != after["data/reference/DEM_Dendrites.mat"]
    )


@pytest.mark.parametrize("relative", [".python-version", ".basedpyright/baseline.json"])
def test_execution_policy_input_mutation_changes_fingerprint(
    tmp_path: Path, relative: str
):
    import shutil

    for name in (
        "README.md",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".basedpyright/baseline.json",
    ):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    before = dict(source_hashes(tmp_path))
    target = tmp_path / relative
    target.write_bytes(target.read_bytes() + b"\n")
    after = dict(source_hashes(tmp_path))
    assert before[relative] != after[relative]


@pytest.mark.parametrize(
    "relative", ["models/synaptic_sequence.md", ".basedpyright/baseline.json"]
)
def test_omitted_required_input_is_rejected(completed_output: Path, relative: str):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    del receipt["local_sources"][relative]
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="sources have changed"):
        check_receipt(completed_output)


@pytest.mark.parametrize("source", ["gnn", "fep_formal"])
def test_altered_source_pin_is_rejected(completed_output: Path, source: str):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    receipt[source]["revision"] = "0" * 40
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="Source pin mismatch"):
        check_receipt(completed_output)


def test_altered_epoch_counter_is_rejected(completed_output: Path):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    receipt["gnn_production"]["models"][0]["posterior_calls"] += 1
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="counters do not match epoch"):
        check_receipt(completed_output)


def test_zero_controller_action_calls_are_rejected(completed_output: Path):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    receipt["production_families"]["baseline"][0]["action_score_calls"] = 0
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="Zero production calls"):
        check_receipt(completed_output)


def test_escaping_artifact_is_rejected(completed_output: Path):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    receipt["outputs"]["../escaped.bin"] = "0" * 64
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="escapes artifact directory"):
        check_receipt(completed_output)


def test_production_version_mismatch_is_rejected(completed_output: Path):
    path = completed_output / "receipt.json"
    receipt = json.loads(path.read_text())
    receipt["gnn_production"]["gnn_version"] = "0.0.0"
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="Production GNN version mismatch"):
        check_receipt(completed_output)


@pytest.mark.parametrize(
    "change",
    [
        "revision",
        "owners",
        "manifest",
        "zero_imports",
        "module_hash",
        "module_path",
        "input_hash",
    ],
)
def test_template_selection_import_and_input_corruption_is_rejected(
    completed_output: Path,
    change: Literal[
        "revision",
        "owners",
        "manifest",
        "zero_imports",
        "module_hash",
        "module_path",
        "input_hash",
    ],
):
    receipt = Receipt.model_validate_json(
        (completed_output / "receipt.json").read_bytes()
    )
    template = receipt.template_rendering
    match change:
        case "revision":
            template = template.model_copy(
                update={
                    "source": template.source.model_copy(update={"revision": "0" * 40})
                }
            )
        case "owners":
            template = template.model_copy(
                update={
                    "source": template.source.model_copy(
                        update={"owners": template.source.owners[:-1]}
                    )
                }
            )
        case "manifest":
            template = template.model_copy(update={"manifest_sha256": "0" * 64})
        case "zero_imports":
            template = template.model_copy(update={"native_modules": []})
        case "module_hash":
            name, relative, _ = template.native_modules[0]
            template = template.model_copy(
                update={
                    "native_modules": [
                        (name, relative, "0" * 64),
                        *template.native_modules[1:],
                    ]
                }
            )
        case "module_path":
            name, _, digest = template.native_modules[0]
            template = template.model_copy(
                update={
                    "native_modules": [
                        (name, "unadmitted.py", digest),
                        *template.native_modules[1:],
                    ]
                }
            )
        case "input_hash":
            name, _ = template.inputs[0]
            template = template.model_copy(
                update={"inputs": [(name, "0" * 64), *template.inputs[1:]]}
            )
        case unreachable:
            assert_never(unreachable)
    _store_template_receipt(
        completed_output, receipt.model_copy(update={"template_rendering": template})
    )
    with pytest.raises(RuntimeError, match="[Tt]emplate"):
        check_receipt(completed_output)


def test_retained_template_json_must_equal_the_embedded_receipt(completed_output: Path):
    receipt = Receipt.model_validate_json(
        (completed_output / "receipt.json").read_bytes()
    )
    artifact = completed_output / "template-rendering.json"
    artifact.write_text(
        receipt.template_rendering.model_copy(
            update={"manifest_sha256": "0" * 64}
        ).model_dump_json()
    )
    updated = receipt.model_copy(
        update={
            "outputs": {
                **receipt.outputs,
                artifact.name: sha256(artifact.read_bytes()).hexdigest(),
            }
        }
    )
    (completed_output / "receipt.json").write_text(updated.model_dump_json())
    with pytest.raises(RuntimeError, match="Embedded template receipt differs"):
        check_receipt(completed_output)


@pytest.mark.parametrize(
    "suffix", [".pdf", ".tex", ".aux", ".log", ".bbl", ".blg", ".toc"]
)
def test_every_compiled_template_artifact_requires_native_custody(
    completed_output: Path, suffix: str
):
    receipt = Receipt.model_validate_json(
        (completed_output / "receipt.json").read_bytes()
    )
    template = receipt.template_rendering.model_copy(
        update={
            "native_artifacts": [
                (relative, digest)
                for relative, digest in receipt.template_rendering.native_artifacts
                if Path(relative).suffix != suffix
            ]
        }
    )
    _store_template_receipt(
        completed_output, receipt.model_copy(update={"template_rendering": template})
    )
    with pytest.raises(RuntimeError, match="native compiled"):
        check_receipt(completed_output)


@pytest.mark.parametrize("altered", ["native", "exported"])
def test_individually_hashed_native_and_exported_bytes_must_agree(
    completed_output: Path, altered: str
):
    receipt = Receipt.model_validate_json(
        (completed_output / "receipt.json").read_bytes()
    )
    template = receipt.template_rendering
    native_path, _ = next(
        item for item in template.native_artifacts if item[0].endswith(".pdf")
    )
    relative = native_path if altered == "native" else "manuscript.pdf"
    path = completed_output / relative
    path.write_bytes(path.read_bytes() + b"changed independently")
    digest = sha256(path.read_bytes()).hexdigest()
    field = "native_artifacts" if altered == "native" else "exported_artifacts"
    pairs = (
        template.native_artifacts
        if altered == "native"
        else template.exported_artifacts
    )
    template = template.model_copy(
        update={
            field: [
                (name, digest if name == relative else previous)
                for name, previous in pairs
            ]
        }
    )
    updated = receipt.model_copy(
        update={
            "template_rendering": template,
            "outputs": {**receipt.outputs, relative: digest},
        }
    )
    _store_template_receipt(completed_output, updated)
    with pytest.raises(
        RuntimeError, match="Native/exported template artifact hash mismatch"
    ):
        check_receipt(completed_output)


def test_bibliography_log_alias_must_retain_native_blg_bytes(completed_output: Path):
    receipt = Receipt.model_validate_json(
        (completed_output / "receipt.json").read_bytes()
    )
    path = completed_output / "bibtex.log"
    path.write_bytes(path.read_bytes() + b"changed alias")
    digest = sha256(path.read_bytes()).hexdigest()
    template = receipt.template_rendering.model_copy(
        update={
            "exported_artifacts": [
                (name, digest if name == path.name else previous)
                for name, previous in receipt.template_rendering.exported_artifacts
            ]
        }
    )
    updated = receipt.model_copy(
        update={
            "template_rendering": template,
            "outputs": {**receipt.outputs, path.name: digest},
        }
    )
    _store_template_receipt(completed_output, updated)
    with pytest.raises(RuntimeError, match="bibliography log hash mismatch"):
        check_receipt(completed_output)


def test_native_tool_sidecar_must_match_the_embedded_identity(completed_output: Path):
    receipt = Receipt.model_validate_json(
        (completed_output / "receipt.json").read_bytes()
    )
    tools = (
        replace(receipt.render_tools[0], sha256="0" * 64),
        *receipt.render_tools[1:],
    )
    sidecar = completed_output / "template-native-tools.json"
    sidecar.write_bytes(TypeAdapter(tuple[RenderToolReceipt, ...]).dump_json(tools))
    updated = receipt.model_copy(
        update={
            "outputs": {
                **receipt.outputs,
                sidecar.name: sha256(sidecar.read_bytes()).hexdigest(),
            }
        }
    )
    (completed_output / "receipt.json").write_text(updated.model_dump_json())
    with pytest.raises(RuntimeError, match="native-tool receipt differs"):
        check_receipt(completed_output)


def test_rehashed_native_tool_evidence_still_requires_the_selected_version(
    completed_output: Path,
):
    receipt = Receipt.model_validate_json(
        (completed_output / "receipt.json").read_bytes()
    )
    tools = (
        replace(receipt.render_tools[0], version_output="pandoc 0.0.0"),
        *receipt.render_tools[1:],
    )
    sidecar = completed_output / "template-native-tools.json"
    sidecar.write_bytes(TypeAdapter(tuple[RenderToolReceipt, ...]).dump_json(tools))
    updated = receipt.model_copy(
        update={
            "render_tools": tools,
            "outputs": {
                **receipt.outputs,
                sidecar.name: sha256(sidecar.read_bytes()).hexdigest(),
            },
        }
    )
    (completed_output / "receipt.json").write_text(updated.model_dump_json())
    with pytest.raises(SoftwareError, match="version mismatch"):
        check_receipt(completed_output)


def test_receipt_requires_declared_study_evidence():
    # Given the public receipt interface, no complete receipt may lose its scope.
    assert (
        "scope" in Receipt.model_fields and Receipt.model_fields["scope"].is_required()
    )


def test_main_checker_rejects_reclassified_recovery(completed_output: Path):
    # Given valid bound files with a forged interpretation of a simulated control.
    path = completed_output / "receipt.json"
    raw = json.loads(path.read_bytes())
    study = next(
        s
        for s in raw["scope"]["studies"]
        if s["study"] == "patch_foraging_leaving_rules"
    )
    recovery = next(r for r in study["results"] if r["result"] == "/summary/recovery")
    recovery["kind"] = "measured_behavior"
    path.write_text(json.dumps(raw))
    # When all the files themselves still match, the claim must fail independently.
    with pytest.raises(ValueError, match="source-defined scope"):
        check_receipt(completed_output)
