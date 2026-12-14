"""Source-owned evidence boundaries for the current reproduction receipt.

Links identify members of the receipt's hash inventories. A result means a
particular comparison or control, never every quantity in the linked file.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import foraging_report as forage
from .ecosystem_statistics import SCOPE as ECOSYSTEM_SCOPE
from .information_atlas import SCOPE as ATLAS_SCOPE
from .model_audit_receipt import Digest, Evidence
from .rg_memory_export import SCOPE as MEMORY_SCOPE
from .switching_statistics import SCOPE as SWITCHING_SCOPE

type Kind = Literal[
    "formal",
    "finite_calculation",
    "enumeration",
    "numerical_control",
    "simulation",
    "measured_behavior",
    "held_out_behavior",
    "execution_check",
]


class Result(Evidence):
    result: str
    kind: Kind
    inventory: Literal["local_sources", "outputs"]
    path: str
    sha256: Digest


class Study(Evidence):
    study: str
    scope: str
    results: tuple[Result, ...]


class StudyIndex(Evidence):
    schema_version: int = Field(ge=1, le=1)
    studies: tuple[Study, ...]


def build_scope(sources: Mapping[str, str], outputs: Mapping[str, str]) -> StudyIndex:
    """Bind the reviewed result classes to the same files used for publication."""

    def output(path: str, result: str, kind: Kind) -> Result:
        return Result(
            result=result,
            kind=kind,
            inventory="outputs",
            path=path,
            sha256=outputs[path],
        )

    def foraging_result(result: str, kind: Kind) -> Result:
        return output(forage.SOURCE, "/summary/" + result, kind)

    def study(name: str, scope: str, *results: Result) -> Study:
        return Study(study=name, scope=scope, results=results)

    median = "simulated_median_check/"
    return StudyIndex(
        schema_version=1,
        studies=(
            study(
                "formal",
                "Selected Lean propositions under their stated assumptions.",
                output(
                    "formal/summary.json",
                    "compiled declarations and negative controls",
                    "formal",
                ),
            ),
            study(
                "population",
                "Finite selection, transmission and sampling under the supplied reproductive map.",
                output("experiment.npz", "selected", "finite_calculation"),
                output("experiment.npz", "drift", "simulation"),
                output("population-validation.npz", "law_history", "enumeration"),
                output("population-validation.npz", "sampled_history", "simulation"),
            ),
            study(
                "extensions",
                "Synthetic sensitivity and finite population experiments.",
                output("extensions.npz", "mutation_endpoints", "finite_calculation"),
                output("extensions.npz", "population_final", "simulation"),
            ),
            study(
                "bridges",
                "Model-dependent mathematical comparisons.",
                output("bridges.npz", "jensen_gap", "finite_calculation"),
            ),
            study(
                "biological_settings",
                "Synthetic mechanisms and replicated ensembles.",
                output(
                    "biological_settings.npz",
                    "microbial_trajectory",
                    "finite_calculation",
                ),
                output("biological_ensembles.npz", "microbial_samples", "simulation"),
            ),
            study(
                "coarse_graining",
                MEMORY_SCOPE,
                output("renormalization.npz", "exact_error", "numerical_control"),
                output("rg-memory/summary.json", "/checks", "numerical_control"),
            ),
            study(
                "synaptic",
                "Synthetic filtering, screening and crossed training controls.",
                output("synaptic-study.json", "/paired_endpoint_effect", "simulation"),
                output("synaptic-crossed.json", "/effects", "simulation"),
            ),
            study(
                "ecosystem",
                ECOSYSTEM_SCOPE,
                output("ecosystem/arrays.npz", "exact_state_law", "enumeration"),
                output("ecosystem/arrays.npz", "empirical_state_law", "simulation"),
            ),
            study(
                "switching",
                SWITCHING_SCOPE,
                output(
                    "switching/summary.json",
                    "/summary/exact_history_count",
                    "enumeration",
                ),
                output(
                    "switching/summary.json", "/summary/maximum_mc_error", "simulation"
                ),
            ),
            study(
                "finite_operator_classical_boundary",
                "Finite operator and measurement-order witnesses.",
                output("operator-witness.json", "/checks", "numerical_control"),
            ),
            study(
                "atlas",
                ATLAS_SCOPE,
                output(
                    "atlas/atlas-arrays.npz",
                    "information_selection_kl",
                    "finite_calculation",
                ),
            ),
            study(
                "gnn_audit",
                "Execution of authored models and comparison with reference calculations.",
                output("gnn-audit/summary.json", "/models", "execution_check"),
            ),
            study(
                forage.STUDY,
                forage.SCOPE
                + ". Leaving decisions only. No inheritance, reproduction, fitness or animal belief-computation claim.",
                Result(
                    result="derived patch table",
                    kind="measured_behavior",
                    inventory="local_sources",
                    path=forage.TABLE,
                    sha256=sources[forage.TABLE],
                ),
                foraging_result("counts", "measured_behavior"),
                foraging_result(forage.WITHIN, "held_out_behavior"),
                foraging_result(forage.ACROSS, "held_out_behavior"),
                foraging_result("recovery", "simulation"),
                foraging_result(median + "observed_median_s", "measured_behavior"),
                foraging_result(median + "censored/median_s", "simulation"),
                foraging_result(median + "extended/median_s", "simulation"),
            ),
        ),
    )


def check_scope(
    scope: StudyIndex, sources: Mapping[str, str], outputs: Mapping[str, str]
) -> None:
    """Rebuild the ordered inventory so missing, extra or relabeled entries fail."""
    try:
        expected = build_scope(sources, outputs)
    except KeyError as error:
        raise ValueError(f"Absent study evidence binding: {error}") from error
    if scope != expected:
        raise ValueError(
            "Study evidence differs from the source-defined scope or bindings"
        )


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields: dict[str, object] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate receipt field: " + key)
        fields[key] = value
    return fields


def read_receipt(path: Path) -> bytes:
    """Reject duplicate JSON keys before a typed reader can collapse them."""
    raw = path.read_bytes()
    if not isinstance(json.loads(raw, object_pairs_hook=_unique), dict):
        raise TypeError("Receipt must be a JSON object")
    return raw
