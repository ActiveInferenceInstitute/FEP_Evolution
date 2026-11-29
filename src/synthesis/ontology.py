"""Curated, version-bound concept concordances; no inference or import backend."""

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Annotated, ClassVar, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

type JSON = dict[str, "JSON"] | list["JSON"] | str | int | float | bool | None

DEFAULT_CONCORDANCE = (
    Path(__file__).resolve().parents[2] / "config/ontology_concordance.json"
)
MAX_REGISTRY_BYTES = 262_144
MAX_SOURCE_BYTES = 2_097_152
SOURCE_REPOSITORIES = {
    "active_inference_ontology": "ActiveInferenceInstitute/Active_Inference_Ontology",
    "cognitive": "ActiveInferenceInstitute/cognitive",
}


class ConcordanceError(ValueError):
    """A concordance or one of its explicitly checked sources is unavailable."""


def _line(value: str) -> str:
    if value != value.strip() or any(ord(char) < 32 for char in value):
        raise ValueError("Expected nonempty single-line text without outer whitespace")
    return value


def _relative(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {".", ".."} for part in path.parts)
        or "\\" in value
        or ":" in value
    ):
        raise ValueError("Expected a canonical relative POSIX source path")
    return value


Line = Annotated[
    str, StringConstraints(min_length=1, max_length=1600), AfterValidator(_line)
]
RelativePath = Annotated[Line, AfterValidator(_relative)]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Revision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
ConceptId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,79}$")]
TermId = Annotated[str, StringConstraints(pattern=r"^term-[a-z0-9-]{1,120}$")]
Relation = Literal["exact", "close", "related", "proposed"]


class _Record(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )


class ConcordanceSource(_Record):
    """A read-only source snapshot, never a request to install its package."""

    repository: Line
    revision: Revision
    files: dict[RelativePath, Digest] = Field(min_length=1, max_length=128)


class VocabularyTarget(_Record):
    """An actual opaque source ID with an explicitly curated relation."""

    path: RelativePath
    term_id: TermId
    label: Line
    relation: Relation
    qualification: Literal["definition_present", "label_only"]

    @model_validator(mode="after")
    def _qualified_relation(self) -> Self:
        if self.qualification == "label_only" and self.relation == "exact":
            raise ValueError("A label-only term cannot establish exact equivalence")
        return self


class KnowledgeTarget(_Record):
    """A document heading; it is not promoted to an ontology identifier."""

    path: RelativePath
    heading: Line
    relation: Relation


class ConceptMapping(_Record):
    """One project concept with independent vocabulary and knowledge links."""

    id: ConceptId
    label: Line
    local_paths: list[RelativePath] = Field(min_length=1, max_length=8)
    local_definition: Line
    ontology: VocabularyTarget
    cognitive: KnowledgeTarget
    boundary: Line

    @model_validator(mode="after")
    def _unique_local_paths(self) -> Self:
        if len(set(self.local_paths)) != len(self.local_paths):
            raise ValueError("Duplicate local source path")
        return self


class OntologyConcordance(_Record):
    """A curated crosswalk, separate from model and theorem admission."""

    schema_version: Literal[1]
    scope: Literal["curated-concept-concordance"]
    sources: dict[str, ConcordanceSource]
    mappings: list[ConceptMapping] = Field(min_length=1, max_length=100)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _schema_integer(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("Schema version must be an integer, never a boolean")
        return value

    @model_validator(mode="after")
    def _bound_targets(self) -> Self:
        if set(self.sources) != set(SOURCE_REPOSITORIES):
            raise ValueError("Concordance requires exactly the two declared sources")
        for key, repository in SOURCE_REPOSITORIES.items():
            if self.sources[key].repository != repository:
                raise ValueError(f"Unexpected repository identity: {key}")
        ids = [mapping.id for mapping in self.mappings]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate project concept ID")
        for mapping in self.mappings:
            if (
                mapping.ontology.path
                not in self.sources["active_inference_ontology"].files
            ):
                raise ValueError(f"Unpinned ontology target: {mapping.id}")
            if mapping.cognitive.path not in self.sources["cognitive"].files:
                raise ValueError(f"Unpinned cognitive target: {mapping.id}")
        return self


def _unique_object(pairs: list[tuple[str, JSON]]) -> dict[str, JSON]:
    result: dict[str, JSON] = {}
    for key, value in pairs:
        if key in result:
            raise ConcordanceError("Duplicate JSON member")
        result[key] = value
    return result


def _invalid_constant(value: str) -> JSON:
    raise ConcordanceError(f"Nonstandard JSON constant: {value}")


def _json_bytes(content: bytes, decode: Callable[..., JSON] = json.loads) -> JSON:
    try:
        return decode(
            content,
            object_pairs_hook=_unique_object,
            parse_constant=_invalid_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ConcordanceError("Malformed concordance JSON") from error


def _bounded_bytes(path: Path, maximum: int) -> bytes:
    with path.open("rb") as stream:
        content = stream.read(maximum + 1)
    if len(content) > maximum:
        raise ConcordanceError(f"Source exceeds bounded read: {path.name}")
    return content


def load_concordance(path: Path | str = DEFAULT_CONCORDANCE) -> OntologyConcordance:
    """Validate bounded registry bytes without accessing upstream or the network."""
    document = _json_bytes(_bounded_bytes(Path(path), MAX_REGISTRY_BYTES))
    try:
        return OntologyConcordance.model_validate(document)
    except ValidationError as error:
        raise ConcordanceError("Invalid ontology concordance contract") from error


def source_url(source: ConcordanceSource, path: str) -> str:
    """Return a pinned document citation for a declared source file."""
    if path not in source.files:
        raise ConcordanceError("Citation target is not pinned")
    return f"https://github.com/{source.repository}/blob/{source.revision}/{path}"


def _source_file(root: Path, relative: str) -> Path:
    path = root
    for component in PurePosixPath(relative).parts:
        path = path / component
        if path.is_symlink():
            raise ConcordanceError(f"Symlink source refused: {relative}")
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ConcordanceError(f"Missing or escaping source: {relative}")
    return path


def read_concordance_owner(root: Path, pin: ConcordanceSource, relative: str) -> bytes:
    """Read one admitted owner with bounded I/O and an exact digest check."""
    if relative not in pin.files:
        raise ConcordanceError(f"Unpinned concordance source: {relative}")
    content = _bounded_bytes(_source_file(root.resolve(), relative), MAX_SOURCE_BYTES)
    if sha256(content).hexdigest() != pin.files[relative]:
        raise ConcordanceError(f"Source SHA256 mismatch: {pin.repository}/{relative}")
    return content


@dataclass(frozen=True, slots=True)
class ConcordanceVerification:
    """Observed local source identity; it grants no biological or proof claim."""

    source: str
    repository: str
    revision: str
    files: tuple[tuple[str, str], ...]


def verify_concordance_sources(
    concordance: OntologyConcordance,
    roots: dict[str, Path | str],
) -> tuple[ConcordanceVerification, ...]:
    """Explicitly check local HEADs, owner bytes, term IDs and document headings.

    This function never fetches, imports upstream code, writes caches or runs
    either upstream CLI. A failure remains unavailable rather than a match.
    """
    if set(roots) != set(concordance.sources):
        raise ConcordanceError("Supply exactly the two source roots")
    contents: dict[str, dict[str, bytes]] = {}
    receipts: list[ConcordanceVerification] = []
    for key, pin in concordance.sources.items():
        root = Path(roots[key]).resolve()
        if not root.is_dir():
            raise ConcordanceError(f"Missing source root: {key}")
        try:
            revision = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError) as error:
            raise ConcordanceError(f"Source revision unavailable: {key}") from error
        if revision != pin.revision:
            raise ConcordanceError(f"Source revision mismatch: {key}")
        owners: dict[str, bytes] = {}
        for relative in pin.files:
            owners[relative] = read_concordance_owner(root, pin, relative)
        contents[key] = owners
        receipts.append(
            ConcordanceVerification(
                key, pin.repository, revision, tuple(pin.files.items())
            )
        )
    for mapping in concordance.mappings:
        vocabulary = _json_bytes(
            contents["active_inference_ontology"][mapping.ontology.path]
        )
        if not isinstance(vocabulary, dict) or vocabulary.get("schema") != (
            "active-inference-ontology/source/v2"
        ):
            raise ConcordanceError("Unsupported canonical ontology source")
        terms = vocabulary.get("terms")
        if not isinstance(terms, list) or len(terms) > 10_000:
            raise ConcordanceError("Malformed canonical ontology terms")
        matches = [
            term
            for term in terms
            if isinstance(term, dict) and term.get("id") == mapping.ontology.term_id
        ]
        if len(matches) != 1 or matches[0].get("term") != mapping.ontology.label:
            raise ConcordanceError(f"Ontology ID/label mismatch: {mapping.id}")
        definitions = matches[0].get("definitions")
        defined = isinstance(definitions, dict) and bool(definitions.get("primary"))
        if defined != (mapping.ontology.qualification == "definition_present"):
            raise ConcordanceError(
                f"Ontology definition qualification mismatch: {mapping.id}"
            )
        try:
            markdown = contents["cognitive"][mapping.cognitive.path].decode("utf-8")
        except UnicodeDecodeError as error:
            raise ConcordanceError("Invalid knowledge-base UTF-8") from error
        headings = {
            re.sub(r"^#{1,6}\s+", "", line)
            for line in markdown.splitlines()
            if re.match(r"^#{1,6}\s+", line)
        }
        if mapping.cognitive.heading not in headings:
            raise ConcordanceError(f"Knowledge heading unavailable: {mapping.id}")
    return tuple(receipts)


def render_concordance(concordance: OntologyConcordance) -> str:
    """Render citations and relation labels without claiming source verification."""
    lines = [
        "# Curated concept concordance",
        "",
        "Registry-only rendering; local source verification is a separate operation.",
        "",
        "| Project concept | Ontology mapping | Cognitive document | Scope boundary |",
        "| --- | --- | --- | --- |",
    ]
    ontology = concordance.sources["active_inference_ontology"]
    cognitive = concordance.sources["cognitive"]
    for mapping in concordance.mappings:
        term = mapping.ontology
        page = mapping.cognitive
        cells = [
            mapping.label,
            f"[{term.term_id}]({source_url(ontology, term.path)}) ({term.relation}; {term.qualification})",
            f"[{page.heading}]({source_url(cognitive, page.path)}) ({page.relation})",
            mapping.boundary,
        ]
        lines.append(
            "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"
        )
    return "\n".join(lines) + "\n"
