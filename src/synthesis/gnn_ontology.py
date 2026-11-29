"""Join actual authored GNN annotations to the hash-admitted ontology bridge."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from .ontology import (
    ConcordanceError,
    ConcordanceSource,
    TermId,
    read_concordance_owner,
)
from .source_admission import SourceReceipt
from .upstream import GNNModelMetadata

VOCABULARY = "src/gnn/ontology/act_inf_ontology_terms.json"
CANONICAL = "ontology.source.json"
BRIDGE = "GNN/act_inf_ontology_terms.json"
DECLARATIONS = "GNN/declared-labels.json"
MODEL_ONTOLOGY_ARTIFACT = "gnn-ontology-bindings.json"


class _Identity(BaseModel):
    path: str
    sha256: str


class _DeclarationSource(_Identity):
    repository: Literal["ActiveInferenceInstitute/Generalized_Notation_Notation"]
    commit: str


class _Label(BaseModel):
    label: str


class _Declarations(BaseModel):
    schema_id: Literal["active-inference-ontology/gnn-declared-labels/v1"] = Field(
        alias="schema"
    )
    source: _DeclarationSource
    labels: list[_Label]


class _BridgeRow(BaseModel):
    status: Literal["resolved", "unresolved"]
    id: TermId | None
    match: Literal["normalized-label"] | None
    ontologyTerm: str | None


class _Bridge(BaseModel):
    schema_id: Literal["active-inference-ontology/gnn-terms/v1"] = Field(alias="schema")
    source: _Identity
    declared: dict[str, _BridgeRow]


class _Term(BaseModel):
    id: TermId
    term: str


class _Ontology(BaseModel):
    schema_id: Literal["active-inference-ontology/source/v2"] = Field(alias="schema")
    terms: list[_Term]


@dataclass(frozen=True, slots=True)
class ModelAnnotation:
    model: str
    model_sha256: str
    variable: str
    gnn_label: str
    status: Literal["resolved", "unresolved"]
    ontology_id: str | None


@dataclass(frozen=True, slots=True)
class ModelOntologyEvidence:
    ontology_revision: str
    gnn_revision: str
    bridge_vocabulary_revision: str
    vocabulary_sha256: str
    annotations: tuple[ModelAnnotation, ...]


def verify_model_annotations(
    metadata: Mapping[str, GNNModelMetadata],
    gnn: SourceReceipt,
    ontology: ConcordanceSource,
    ontology_root: Path,
) -> ModelOntologyEvidence:
    """Resolve parser labels through the upstream bridge, preserving unresolved rows."""
    vocabulary_bytes = gnn.read_owner(VOCABULARY)
    vocabulary = TypeAdapter(dict[str, JsonValue]).validate_json(vocabulary_bytes)
    vocabulary_hash = sha256(vocabulary_bytes).hexdigest()
    declarations = _Declarations.model_validate_json(
        read_concordance_owner(ontology_root, ontology, DECLARATIONS)
    )
    bridge = _Bridge.model_validate_json(
        read_concordance_owner(ontology_root, ontology, BRIDGE)
    )
    canonical_bytes = read_concordance_owner(ontology_root, ontology, CANONICAL)
    canonical = _Ontology.model_validate_json(canonical_bytes)
    labels = {entry.label for entry in declarations.labels}
    if (
        declarations.source.path != VOCABULARY
        or declarations.source.sha256 != vocabulary_hash
        or len(labels) != len(declarations.labels)
        or labels != vocabulary.keys()
        or labels != bridge.declared.keys()
        or bridge.source.path != CANONICAL
        or bridge.source.sha256 != sha256(canonical_bytes).hexdigest()
    ):
        raise ConcordanceError(
            "Ontology bridge provenance differs from admitted vocabulary"
        )
    terms = {row.id: row.term for row in canonical.terms}
    if len(terms) != len(canonical.terms):
        raise ConcordanceError("Duplicate canonical ontology identity")
    for label, row in bridge.declared.items():
        if row.status == "resolved":
            if (
                row.id is None
                or row.match != "normalized-label"
                or row.ontologyTerm is None
                or terms.get(row.id) != row.ontologyTerm
            ):
                raise ConcordanceError(f"Ontology bridge target mismatch: {label}")
        elif (row.id, row.match, row.ontologyTerm) != (None, None, None):
            raise ConcordanceError(f"Unresolved ontology label has a target: {label}")
    if not metadata:
        raise ConcordanceError("No authored models to verify against ontology bridge")
    annotations: list[ModelAnnotation] = []
    for path, model in sorted(metadata.items()):
        if model.revision != gnn.revision or not model.ontology_mapping:
            raise ConcordanceError(f"Missing admitted annotation metadata: {path}")
        for variable, label in sorted(model.ontology_mapping.items()):
            if label not in bridge.declared:
                raise ConcordanceError(f"Missing declared GNN label: {label}")
            row = bridge.declared[label]
            annotations.append(
                ModelAnnotation(
                    path, model.model_sha256, variable, label, row.status, row.id
                )
            )
    return ModelOntologyEvidence(
        ontology.revision,
        gnn.revision,
        declarations.source.commit,
        vocabulary_hash,
        tuple(annotations),
    )


def render_annotation_summary(evidence: ModelOntologyEvidence) -> str:
    """Summarize exact annotation joins, retaining per-model evidence in JSON."""
    groups: dict[tuple[str, str, str, str], int] = {}
    for row in evidence.annotations:
        key = (row.variable, row.gnn_label, row.status, row.ontology_id or "Unresolved")
        groups[key] = groups.get(key, 0) + 1
    header = [
        "| Variable | Authored GNN label | Canonical target | Models |",
        "|---|---|---|---:|",
    ]
    for (variable, label, _, target), count in sorted(groups.items()):
        header.append(f"| {variable} | {label} | {target} | {count} |")
    return "\n".join(header)
