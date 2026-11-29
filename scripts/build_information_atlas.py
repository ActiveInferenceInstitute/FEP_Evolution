# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "matplotlib", "jax", "pydantic"]
# ///
# Run from the project: uv run --frozen --no-sync python -m scripts.build_information_atlas
"""Build the current-source evolutionary information atlas and offline gallery."""

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Final, override

import numpy as np
from pydantic import JsonValue, TypeAdapter

from src.synthesis.atlas_figures import write_atlas_figures
from src.synthesis.atlas_site import (
    AtlasFigure,
    AtlasPage,
    AtlasSource,
    render_atlas_site,
)
from src.synthesis.gnn_ontology import (
    MODEL_ONTOLOGY_ARTIFACT,
    ModelOntologyEvidence,
    verify_model_annotations,
)
from src.synthesis.gnn_runtime import RuntimeReceipt, reset_session, runtime_receipt
from src.synthesis.information_atlas import (
    SCOPE,
    run_controller_atlas,
    run_information_atlas,
)
from src.synthesis.ontology import (
    ConcordanceVerification,
    load_concordance,
    verify_concordance_sources,
)
from src.synthesis.probability import FloatArray
from src.synthesis.software import (
    SoftwareVerification,
    load_software,
    verify_software_environment,
)
from src.synthesis.source_admission import SourcePin, SourceReceipt, verify_source
from src.synthesis.source_lineage import source_hashes
from src.synthesis.upstream import (
    GNNParity,
    inspect_gnn_model,
    load_gnn_model,
    verify_gnn_parity,
)

ROOT: Final = Path(__file__).resolve().parents[1]
MODEL: Final = "models/evolution_environment.md"
FORMAL_STATUS: Final = (
    "This atlas verifies the current FEP_Formal source pin. It does not invoke Lean; "
    "the separate fresh compiler and axiom-audit receipt establishes theorem admission."
)
FIGURES: Final = (
    (
        "selection-information-atlas",
        "Selection information and transmission",
        "Selection KL, Shannon entropy change, a specified variational gap, and the loss of distinguishability when the same noisy channel acts on both laws.",
        (
            "The finite ancestral law and supplied positive reproductive weights define normalized reweighting.",
            "Positive selection information need not mean decreasing Shannon entropy.",
            "The channel comparison is KL(K selected || K prior), not a comparison with the untransmitted prior.",
        ),
    ),
    (
        "selection-transmission-boundary",
        "A transmission boundary for monotonicity",
        "A symmetric type-flip kernel can reverse the increase in the mean of the same fixed fitness function. The marked bar witness retains p=(0.5, 0.5), w=z=(2, 1), K=[[0, 1], [1, 0]], and its exact weighted Price contributions.",
        (
            "The bar witness uses the same fixed trait z=(2, 1) on ancestral and descendant carriers, with reproductive weights w=(2, 1).",
            "Selection occurs before normalized transmission; the latter contribution has unrestricted sign.",
            "The accounting identity does not identify a causal inheritance mechanism from observations.",
        ),
    ),
    (
        "replicator-cycling-witness",
        "Nonpotential population flow",
        "Two initial population laws evolve under a stated antisymmetric rock-paper-scissors payoff matrix. Cycling trajectories are a mathematical counterexample to universal strict scalar progress.",
        (
            "This replicator flow is a mathematical population witness, not an agent generative model.",
            "Time and fitness scores are dimensionless; no thermodynamic quantity is supplied.",
            "The integrator does not clip or renormalize its path. Simplex and product-invariant errors are retained and gated.",
        ),
    ),
    (
        "native-gnn-resource-controller",
        "The GNN resource-context controller",
        "Authored likelihood and transition tables, actual GNN-conditioned posteriors, restore probabilities from native GNN scores through a local SciPy softmax, and distinct state-prior and outcome-preference roles.",
        (
            "The model has three resource states, three noisy cues, and two available actions.",
            "GNN posterior and EFE action-score methods execute at the pinned revision. Local SciPy softmax converts those scores into probabilities with a uniform action prior.",
            "Raw C utilities are converted to normalized outcome preferences. Neither is automatically reproductive fitness.",
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class AtlasRoots:
    """Four explicit, version-admitted upstream source roots."""

    gnn: Path
    formal: Path
    cognitive: Path
    ontology: Path


@dataclass(frozen=True, slots=True)
class AtlasBuildError(ValueError):
    """A required source, artifact, or runtime identity could not be admitted."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


def _write_json(path: Path, value: JsonValue) -> None:
    """Write new-run evidence without allowing nonfinite JSON values."""
    _ = path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _json_value(content: str | bytes) -> JsonValue:
    """Parse serialized typed evidence at the JSON file boundary."""
    return TypeAdapter(JsonValue).validate_json(content)


def build_information_atlas(
    output: Path, roots: AtlasRoots, project_root: Path = ROOT
) -> None:
    """Execute one fresh atlas; preserve partial outputs and refuse occupied paths.

    This starts a fresh GNN receipt epoch. Run it in a separate process from
    whole-manuscript production-family accounting.
    """
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise AtlasBuildError("Atlas output must be a new independent directory")
    project_root = project_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        initial = source_hashes(project_root)
        inventory = load_software(project_root / "config/software_sources.json")
        software = verify_software_environment(inventory)
        source_manifest = project_root / "config/upstream_sources.json"
        pins = TypeAdapter(dict[str, SourcePin]).validate_json(
            source_manifest.read_bytes()
        )
        gnn_pin = pins["gnn"]
        formal_pin = pins["fep_formal"]
        gnn = verify_source(roots.gnn, "gnn", source_manifest)
        formal = verify_source(roots.formal, "fep_formal", source_manifest)
        concordance = load_concordance(
            project_root / "config/ontology_concordance.json"
        )
        ontology_roots: dict[str, Path | str] = {
            "cognitive": roots.cognitive,
            "active_inference_ontology": roots.ontology,
        }
        ontology = verify_concordance_sources(concordance, roots=ontology_roots)
        model_path = project_root / MODEL
        model = load_gnn_model(model_path, roots.gnn, source_manifest)
        metadata = inspect_gnn_model(model_path, roots.gnn, source_manifest)
        authored = {MODEL: metadata}
        for path in sorted((project_root / "models").glob("*.md")):
            relative = path.relative_to(project_root).as_posix()
            if relative != MODEL:
                authored[relative] = inspect_gnn_model(
                    path,
                    roots.gnn,
                    source_manifest,
                    strict_validation=path.name != "synaptic_sequence.md",
                )
        annotation_evidence = verify_model_annotations(
            authored,
            gnn,
            concordance.sources["active_inference_ontology"],
            roots.ontology,
        )
        _ = (output / MODEL_ONTOLOGY_ARTIFACT).write_bytes(
            TypeAdapter(ModelOntologyEvidence).dump_json(annotation_evidence, indent=2)
        )
        if gnn_pin.version is None or metadata.gnn_version != gnn_pin.version:
            raise AtlasBuildError(
                "Admitted GNN source version differs from the current version pin"
            )
        parity = verify_gnn_parity(model_path, roots.gnn, source_manifest)
        reset_session(roots.gnn)
        atlas = run_information_atlas()
        controller = run_controller_atlas(model)
        native = runtime_receipt()
        if native.gnn_version != gnn_pin.version or native.revision != gnn.revision:
            raise AtlasBuildError(
                "Native execution differs from the admitted GNN identity"
            )
        arrays: dict[str, FloatArray] = {
            "information_" + name: values for name, values in atlas.arrays
        }
        arrays.update(
            {"controller_" + name: values for name, values in controller.arrays}
        )
        np.savez_compressed(output / "atlas-arrays.npz", allow_pickle=False, **arrays)
        figures = write_atlas_figures(atlas, controller, output / "figures")
        if len(figures) != 12 or any(not path.is_file() for path in figures):
            raise AtlasBuildError(
                "Atlas figure export must retain four PNG/SVG/PDF triplets"
            )
        generated = datetime.now(UTC).isoformat()
        source_links = [
            AtlasSource(
                "Generative model and native numerical execution",
                "ActiveInferenceInstitute/Generalized_Notation_Notation",
                gnn.revision,
                gnn_pin.version,
            ),
            AtlasSource(
                "Imported formal foundations",
                "ActiveInferenceInstitute/fep_formal",
                formal.revision,
                formal_pin.version,
            ),
        ]
        source_links.extend(
            AtlasSource(
                "Ontology concordance"
                if item.source == "active_inference_ontology"
                else "Conceptual knowledge concordance",
                item.repository,
                item.revision,
            )
            for item in ontology
        )
        page = AtlasPage(
            title="Evolutionary information: a finite atlas",
            generated_at=generated,
            scope=SCOPE,
            model_path=MODEL,
            model_metadata=metadata.model_dump_json(indent=2),
            execution_metadata=TypeAdapter(RuntimeReceipt)
            .dump_json(native, indent=2)
            .decode(),
            software_observed_at=inventory.observed_at.isoformat(),
            software=(("Python", software.python), *software.packages),
            sources=tuple(source_links),
            checks=atlas.checks,
            formal_status=FORMAL_STATUS,
        )
        panels = tuple(
            AtlasFigure(
                stem,
                title,
                caption,
                hypotheses,
                (output / "figures" / (stem + ".svg")).read_text(encoding="utf-8"),
            )
            for stem, title, caption, hypotheses in FIGURES
        )
        _ = (output / "index.html").write_text(
            render_atlas_site(page, panels), encoding="utf-8"
        )
        if initial != source_hashes(project_root):
            raise AtlasBuildError("Local sources changed during atlas generation")
        if gnn != verify_source(
            roots.gnn, "gnn", source_manifest
        ) or formal != verify_source(roots.formal, "fep_formal", source_manifest):
            raise AtlasBuildError(
                "Numerical or formal sources changed during atlas generation"
            )
        if ontology != verify_concordance_sources(concordance, roots=ontology_roots):
            raise AtlasBuildError("Ontology sources changed during atlas generation")
        if software != verify_software_environment(
            load_software(project_root / "config/software_sources.json")
        ):
            raise AtlasBuildError("Runtime software changed during atlas generation")
        checks = dict(atlas.checks)
        artifacts = {
            str(path.relative_to(output)): _hash(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
        }
        summary: dict[str, JsonValue] = {
            "schema_version": 1,
            "success": True,
            "generated_at": generated,
            "scope": SCOPE,
            "local_sources": _json_value(json.dumps(dict(initial), allow_nan=False)),
            "outputs": _json_value(json.dumps(artifacts, allow_nan=False)),
            "software": _json_value(
                TypeAdapter(SoftwareVerification).dump_json(software)
            ),
            "software_inventory": _json_value(inventory.model_dump_json()),
            "software_observed_at": inventory.observed_at.isoformat(),
            "gnn_source": _json_value(TypeAdapter(SourceReceipt).dump_json(gnn)),
            "formal_source": _json_value(TypeAdapter(SourceReceipt).dump_json(formal)),
            "ontology_sources": _json_value(
                TypeAdapter(tuple[ConcordanceVerification, ...]).dump_json(ontology)
            ),
            "model": _json_value(metadata.model_dump_json()),
            "gnn_parity": _json_value(TypeAdapter(GNNParity).dump_json(parity)),
            "gnn_production": _json_value(
                TypeAdapter(RuntimeReceipt).dump_json(native)
            ),
            "checks": _json_value(json.dumps(checks, allow_nan=False)),
            "configuration": {
                "prior_points": int(dict(atlas.arrays)["prior"].size),
                "time_points": int(dict(atlas.arrays)["rps_time"].size),
            },
            "formal_status": FORMAL_STATUS,
        }
        _write_json(output / "summary.json", summary)
    except (
        Exception
    ) as error:  # BROAD_EXCEPT_OK - receipt job boundary records failure and re-raises
        _write_json(output / "failure.json", {"success": False, "error": str(error)})
        raise


def _root(variable: str) -> Path:
    value = os.environ.get(variable)
    if value is None or not value.strip():
        raise AtlasBuildError("Atlas generation requires " + variable)
    return Path(value)


def main() -> None:
    """Environment-only entry point using the frozen project environment."""
    selected = os.environ.get("FEP_ATLAS_OUTPUT_DIR")
    if selected is not None and not selected.strip():
        raise AtlasBuildError("FEP_ATLAS_OUTPUT_DIR must not be empty")
    output = (
        Path(selected)
        if selected is not None
        else ROOT / "output/revision/current-atlas-20261105"
    )
    roots = AtlasRoots(
        _root("GNN_ROOT"),
        _root("FEP_FORMAL_ROOT"),
        _root("COGNITIVE_ROOT"),
        _root("ACTIVE_INFERENCE_ONTOLOGY_ROOT"),
    )
    _ = build_information_atlas(output, roots)
    print(output / "index.html")
    print(output / "summary.json")


if __name__ == "__main__":
    main()
