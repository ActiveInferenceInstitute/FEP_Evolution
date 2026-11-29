"""Audit finite information bridges and native GNN/ontology interfaces offline."""

import argparse
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from src.synthesis.active_inference import enumerate_episode
from src.synthesis.evolutionary_information import (
    selection_information,
    selection_transmission_price,
    selection_variational_gap,
    transmission_information,
)
from src.synthesis.gnn_runtime import reset_session, runtime_receipt
from src.synthesis.ontology import load_concordance, verify_concordance_sources
from src.synthesis.probability import FloatArray
from src.synthesis.reproduction import episode_moments
from src.synthesis.source_lineage import source_hashes
from src.synthesis.upstream import load_gnn_model, verify_gnn_parity, verify_source

ROOT = Path(__file__).resolve().parents[1]


class AuditConfig(BaseModel):
    """Separate controller model from its supplied reproductive bridge."""

    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True, extra="forbid")
    schema_version: int = Field(ge=1, le=1)
    model: str
    precision: float = Field(ge=0, allow_inf_nan=False)
    reproduction: list[list[float]]
    action_cost: list[float]
    scope: str


def information_controls() -> dict[str, object]:
    """Compute independent finite controls; fail if an identity or sign reverses."""
    p, logs = [0.25, 0.75], np.log([4.0, 2.0])
    selected = selection_information(p, logs)
    gap = selection_variational_gap([0.6, 0.4], p, logs)
    erased = transmission_information(p, logs, [[0.3, 0.3], [0.7, 0.7]])
    entropy_increase = selection_information([0.9, 0.1], np.log([1.0, 9.0]))
    mutation = selection_transmission_price(
        [0.5, 0.5], [2.0, 1.0], [2.0, 1.0], [2.0, 1.0], [[0.0, 1.0], [1.0, 0.0]]
    )
    if (
        abs(selected.residual) > 1e-12
        or gap <= 0
        or abs(erased.descendant_kl) > 1e-12
        or entropy_increase.entropy_change <= 0
        or mutation.selection <= 0
        or mutation.change >= 0
        or abs(mutation.residual) > 1e-12
    ):
        raise ValueError("Finite information or counterexample control failed")
    return {
        "selection": {
            "prior": p,
            "weights": [4.0, 2.0],
            "selected": selected.selected.tolist(),
            "kl_nats": selected.information_gain,
            "log_normalizer": selected.log_normalizer,
            "identity_residual": selected.residual,
            "log_weight_offset": selected.log_weight_offset,
            "centered_log_normalizer": selected.centered_log_normalizer,
            "selected_mean_centered_log_weight": selected.selected_mean_centered_log_weight,
            "nonoptimal_candidate_gap_nats": gap,
        },
        "transmission_erasure": {
            "ancestral_kl_nats": erased.ancestral_kl,
            "descendant_kl_nats": erased.descendant_kl,
            "loss_nats": erased.information_loss,
        },
        "entropy_counterexample": {
            "prior": [0.9, 0.1],
            "weights": [1.0, 9.0],
            "selected": entropy_increase.selected.tolist(),
            "entropy_change_nats": entropy_increase.entropy_change,
        },
        "mutation_counterexample": asdict(mutation),
        "scope": "Finite identities and synthetic counterexamples; no thermodynamic or empirical validation.",
    }


def run_audit(
    output: Path,
    gnn_root: Path,
    formal_root: Path,
    cognitive_root: Path,
    ontology_root: Path,
) -> dict[str, object]:
    """Read admitted sources, execute native GNN, and retain source-bound results."""
    if output.exists():
        raise ValueError("Audit output must be a new independent directory")
    source_before = source_hashes()
    config = AuditConfig.model_validate_json(
        (ROOT / "config/synthesis_audit.json").read_bytes()
    )
    authored_path = ROOT / config.model
    model_path = authored_path.resolve()
    if model_path.parent != ROOT / "models" or authored_path.is_symlink():
        raise ValueError("Audit model must be an authored file under models/")
    concordance = load_concordance()
    ontology_sources = verify_concordance_sources(
        concordance,
        roots={"cognitive": cognitive_root, "active_inference_ontology": ontology_root},
    )
    formal = verify_source(formal_root, "fep_formal")
    gnn = verify_source(gnn_root, "gnn")
    model = load_gnn_model(model_path, gnn_root)
    parity = verify_gnn_parity(model_path, gnn_root)
    reset_session(gnn_root)
    episodes = {
        name: enumerate_episode(
            model,
            model.A,
            model.B,
            model.D,
            config.reproduction,
            config.action_cost,
            config.precision,
            epistemic=epistemic,
        )
        for name, epistemic in (("epistemic", True), ("preference_only", False))
    }
    moments = {name: asdict(episode_moments(law)) for name, law in episodes.items()}
    production = runtime_receipt()
    numerical = information_controls()
    # Recheck every source after native execution, including local files and ontology owners.
    if source_before != source_hashes():
        raise ValueError("Local sources changed during audit")
    _ = verify_source(gnn_root, "gnn")
    _ = verify_source(formal_root, "fep_formal")
    if ontology_sources != verify_concordance_sources(
        concordance,
        roots={"cognitive": cognitive_root, "active_inference_ontology": ontology_root},
    ):
        raise ValueError("Ontology sources changed during audit")
    summary: dict[str, object] = {
        "schema_version": 1,
        "success": True,
        "scope": config.scope,
        "local_sources": dict(source_before),
        "configuration": config.model_dump(),
        "gnn_source": asdict(gnn),
        "gnn_parity": asdict(parity),
        "gnn_production": asdict(production),
        "formal_source": asdict(formal),
        "formal_proof_status": "This audit admits source only; consult the separate fresh Lean/axiom receipt for checked theorems.",
        "ontology_sources": [asdict(source) for source in ontology_sources],
        "information_controls": numerical,
        "controller_reproduction": moments,
    }
    output.mkdir(parents=True)
    arrays: dict[str, FloatArray] = {}
    for name, law in episodes.items():
        for field in ("probabilities", "log_offspring", "next_states", "actions"):
            arrays[f"{name}_{field}"] = getattr(law, field)
    np.savez_compressed(output / "episodes.npz", allow_pickle=False, **arrays)
    summary["outputs"] = {
        "episodes.npz": sha256((output / "episodes.npz").read_bytes()).hexdigest()
    }
    _ = (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


class AuditArguments(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True, extra="forbid")
    output_dir: Path
    gnn_root: Path | None
    formal_root: Path | None
    cognitive_root: Path | None
    ontology_root: Path | None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--output-dir", type=Path, required=True)
    for flag, variable in (
        ("gnn-root", "GNN_ROOT"),
        ("formal-root", "FEP_FORMAL_ROOT"),
        ("cognitive-root", "COGNITIVE_ROOT"),
        ("ontology-root", "ACTIVE_INFERENCE_ONTOLOGY_ROOT"),
    ):
        _ = parser.add_argument(
            "--" + flag, type=Path, default=os.environ.get(variable)
        )
    args = AuditArguments.model_validate(vars(parser.parse_args()))
    gnn_root, formal_root = args.gnn_root, args.formal_root
    cognitive_root, ontology_root = args.cognitive_root, args.ontology_root
    if (
        gnn_root is None
        or formal_root is None
        or cognitive_root is None
        or ontology_root is None
    ):
        parser.error(
            "all four upstream roots are required (flags or documented environment variables)"
        )
    _ = run_audit(args.output_dir, gnn_root, formal_root, cognitive_root, ontology_root)
    print(args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
