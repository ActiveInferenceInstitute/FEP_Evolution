"""The counts file: every count, pin, version and threshold the docs may point to.

The docs do not restate a count, version, pin, threshold or result by hand. They point
to ``docs/counts.json`` (the structured, schema-validated record) or to the
configuration file that owns the value. This module builds the record from the real
sources, validates its structure, writes ``docs/counts.json`` and the human-readable
``docs/counts.md``, and a test regenerates both and fails when a committed file
differs. Run ``python -m synthesis.doc_counts`` from the repository root with ``src``
on the path to rewrite them.
"""

import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from .manuscript_structure import MANUSCRIPT_SECTIONS

ROOT: Final = Path(__file__).resolve().parents[2]
COUNTS_JSON: Final = "docs/counts.json"
COUNTS_MD: Final = "docs/counts.md"
SCHEMA_VERSION: Final = 1
LEAN_FILE: Final = "formal/Evolution.lean"
_JSON: Final = TypeAdapter(JsonValue)
_DECLARATION: Final = re.compile(
    r"^(?:(?:private|protected|noncomputable)\s+)*"
    + r"(?P<kind>theorem|lemma|def|abbrev|structure|inductive|axiom|instance|class)\b",
    re.MULTILINE,
)
_SORRY: Final = re.compile(r"\bsorry\b")
_SECTION: Final = re.compile(
    r"^## GNNSection[ \t]*\n+(?P<kind>[A-Za-z]+)[ \t]*$", re.MULTILINE
)
MODEL_KINDS: Final[dict[str, str]] = {
    "ActInfPOMDP": "Categorical A, B, C and D; cue posterior and action scores in "
    + "the model audit (the foraging belief authors one inert action and adds a "
    + "native stay audit)",
    "FiniteCategoricalObservationHMM": "Passive finite model with no actions; "
    + "native posterior in the model audit",
    "DirichletLikelihoodLearningHMM": "Likelihood table whose columns the model "
    + "audit normalizes natively; the count update is exact conjugate algebra",
    "GammaPrecisionScreenHMM": "Precision screen; native posterior over the "
    + "hypotheses, with the Gamma update as algebra on the file's initial values",
    "FinitePhaseGaussianObservationHMM": "Gaussian emission with finite phases; "
    + "posterior through a local adapter",
}
"""Meaning of each `GNNSection` value that an authored model declares.

The kind of a model is the section its own file declares, so the table cannot name
a model that the file contradicts. An unknown section raises."""


class CountsError(ValueError):
    """A source of the counts file is missing, malformed or contradictory."""


class Record(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )


class ModelEntry(Record):
    file: str
    kind: str


class Models(Record):
    total: int = Field(ge=1)
    by_kind: dict[str, int]
    files: tuple[ModelEntry, ...]


class Formal(Record):
    file: str
    theorems: int = Field(ge=0)
    lemmas: int = Field(ge=0)
    definitions: int = Field(ge=0)
    abbreviations: int = Field(ge=0)
    structures: int = Field(ge=0)
    unfinished_proofs: int = Field(ge=0)
    upstream_modules: tuple[str, ...]


class Manuscript(Record):
    sections: int = Field(ge=1)
    files: int = Field(ge=1)
    references: int = Field(ge=1)


class Reproduction(Record):
    study_families: tuple[str, ...]
    required_inputs: int = Field(ge=1)
    required_outputs: int = Field(ge=1)
    outputs_by_directory: dict[str, int]
    outputs_by_suffix: dict[str, int]
    checked_type_paths: int = Field(ge=1)
    checked_style_paths: int = Field(ge=1)


class Sources(Record):
    test_files: int = Field(ge=1)
    synthesis_modules: int = Field(ge=1)
    scripts: int = Field(ge=1)
    config_files: int = Field(ge=1)


class Pin(Record):
    repository: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    version: str | None
    verified_at: str | None


class Upstream(Record):
    gnn: Pin
    fep_formal: Pin
    lean_toolchain: str
    mathlib_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    ontology: Pin
    cognitive: Pin
    template: Pin


class Software(Record):
    observed_at: str
    python: str
    packages: dict[str, str]
    tools: dict[str, str]


class Concordance(Record):
    mappings: int = Field(ge=1)
    domains: int = Field(ge=1)
    ontology_files: int = Field(ge=1)
    cognitive_files: int = Field(ge=1)


class Foraging(Record):
    sessions_listed: int = Field(ge=1)
    patches_detected: int = Field(ge=1)
    patches_kept: int = Field(ge=1)
    table_sessions: int = Field(ge=1)
    table_patches: int = Field(ge=1)
    first_analysed_session: int = Field(ge=0)
    published: dict[str, tuple[int, int]]


class Counts(Record):
    schema_version: int
    models: Models
    formal: Formal
    manuscript: Manuscript
    reproduction: Reproduction
    sources: Sources
    upstream: Upstream
    software: Software
    concordance: Concordance
    foraging: Foraging
    thresholds: dict[str, dict[str, int | float | bool]]


def _load(root: Path, relative: str) -> JsonValue:
    return _JSON.validate_json((root / relative).read_bytes())


def _object(value: JsonValue, what: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, dict):
        raise CountsError(f"{what} is not an object")
    return value


def _list(value: JsonValue, what: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise CountsError(f"{what} is not a list")
    return value


def _text(value: JsonValue, what: str) -> str:
    if not isinstance(value, str):
        raise CountsError(f"{what} is not text")
    return value


def _integer(value: JsonValue, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CountsError(f"{what} is not an integer")
    return value


def _models(root: Path) -> Models:
    entries: list[ModelEntry] = []
    for path in sorted((root / "models").glob("*.md")):
        found = _SECTION.search(path.read_text(encoding="utf-8"))
        if found is None or found["kind"] not in MODEL_KINDS:
            raise CountsError(f"{path.name} declares no known GNNSection")
        entries.append(ModelEntry(file=f"models/{path.name}", kind=found["kind"]))
    by_kind = {
        kind: sum(entry.kind == kind for entry in entries) for kind in MODEL_KINDS
    }
    return Models(total=len(entries), by_kind=by_kind, files=tuple(entries))


def _formal(root: Path, modules: tuple[str, ...]) -> Formal:
    text = (root / LEAN_FILE).read_text(encoding="utf-8")
    kinds = [match["kind"] for match in _DECLARATION.finditer(text)]

    def count(*names: str) -> int:
        return sum(kind in names for kind in kinds)

    return Formal(
        file=LEAN_FILE,
        theorems=count("theorem"),
        lemmas=count("lemma"),
        definitions=count("def"),
        abbreviations=count("abbrev"),
        structures=count("structure", "inductive", "class"),
        unfinished_proofs=len(_SORRY.findall(text)),
        upstream_modules=modules,
    )


def _pin(entry: Mapping[str, JsonValue], what: str) -> Pin:
    version = entry.get("version")
    verified = entry.get("verified_at")
    return Pin(
        repository=_text(entry["repository"], what),
        revision=_text(entry["revision"], what),
        version=None if version is None else _text(version, what),
        verified_at=None if verified is None else _text(verified, what),
    )


def _upstream(root: Path) -> tuple[Upstream, tuple[str, ...], Concordance]:
    pins = _object(_load(root, "config/upstream_sources.json"), "upstream sources")
    formal = _object(pins["fep_formal"], "fep_formal pin")
    modules = tuple(
        _text(item, "module") for item in _list(formal["modules"], "modules")
    )
    concordance = _object(
        _load(root, "config/ontology_concordance.json"), "ontology concordance"
    )
    sources = _object(concordance["sources"], "concordance sources")
    ontology = _object(sources["active_inference_ontology"], "ontology source")
    cognitive = _object(sources["cognitive"], "cognitive source")
    template = _object(
        _object(_load(root, "config/template_source.json"), "template source")[
            "template"
        ],
        "template pin",
    )
    domains = _object(
        _load(root, "config/concordance_domains.json"), "concordance domains"
    )
    upstream = Upstream(
        gnn=_pin(_object(pins["gnn"], "gnn pin"), "gnn pin"),
        fep_formal=_pin(formal, "fep_formal pin"),
        lean_toolchain=_text(formal["lean_toolchain"], "lean toolchain"),
        mathlib_revision=_text(formal["mathlib_revision"], "mathlib revision"),
        ontology=_pin(ontology, "ontology pin"),
        cognitive=_pin(cognitive, "cognitive pin"),
        template=_pin(
            {
                "repository": template["repository"],
                "revision": template["revision"],
                "version": None,
                "verified_at": template["verified_at"],
            },
            "template pin",
        ),
    )
    shape = Concordance(
        mappings=len(_list(concordance["mappings"], "mappings")),
        domains=len(_list(domains["domains"], "domains")),
        ontology_files=len(_object(ontology["files"], "ontology files")),
        cognitive_files=len(_object(cognitive["files"], "cognitive files")),
    )
    return upstream, modules, shape


def _software(root: Path) -> Software:
    record = _object(_load(root, "config/software_sources.json"), "software sources")
    packages = {
        _text(_object(item, "package")["name"], "package name"): _text(
            _object(item, "package")["selected_version"], "package version"
        )
        for item in _list(record["packages"], "packages")
    }
    tools = {
        _text(_object(item, "tool")["name"], "tool name"): _text(
            _object(item, "tool")["version"], "tool version"
        )
        for item in _list(record["tools"], "tools")
    }
    python = (root / ".python-version").read_text(encoding="utf-8").strip()
    if python != _text(record["python_version"], "python version"):
        raise CountsError("The Python pin and the software record disagree")
    return Software(
        observed_at=_text(record["observed_at"], "observation time"),
        python=python,
        packages=dict(sorted(packages.items())),
        tools=dict(sorted(tools.items())),
    )


def _foraging(root: Path) -> Foraging:
    record = _object(
        _load(root, "data/empirical/webb2025_provenance.json"), "provenance"
    )
    comparison = _object(record["authors_comparison"], "authors comparison")
    published: dict[str, tuple[int, int]] = {}
    for item in _list(comparison["published"], "published counts"):
        entry = _object(item, "published count")
        published[_text(entry["source"], "published source")] = (
            _integer(entry["sessions"], "published sessions"),
            _integer(entry["patches"], "published patches"),
        )
    return Foraging(
        sessions_listed=_integer(record["sessions_listed"], "sessions listed"),
        patches_detected=_integer(record["patches_detected"], "patches detected"),
        patches_kept=_integer(record["patches_kept"], "patches kept"),
        table_sessions=_integer(comparison["table_sessions"], "table sessions"),
        table_patches=_integer(comparison["table_patches"], "table patches"),
        first_analysed_session=_integer(comparison["first_session"], "first session"),
        published=published,
    )


def _thresholds(root: Path) -> dict[str, dict[str, int | float | bool]]:
    found: dict[str, dict[str, int | float | bool]] = {}
    for path in sorted((root / "config").glob("*.json")):
        record = _JSON.validate_json(path.read_bytes())
        if not isinstance(record, dict):
            continue
        scalars = {
            key: value
            for key, value in record.items()
            if isinstance(value, bool | int | float) and key != "schema_version"
        }
        if scalars:
            found[path.name] = scalars
    return found


def _reproduction(root: Path) -> Reproduction:
    from scripts.check_receipt import (
        FAMILIES,
        REQUIRED_INPUTS,
        REQUIRED_OUTPUTS,
    )

    paths = _object(_load(root, "config/verification_paths.json"), "verification paths")
    directories: dict[str, int] = {}
    suffixes: dict[str, int] = {}
    for relative in sorted(REQUIRED_OUTPUTS):
        parts = relative.split("/")
        group = parts[0] if len(parts) > 1 else "."
        directories[group] = directories.get(group, 0) + 1
        suffix = Path(relative).suffix.lstrip(".")
        suffixes[suffix] = suffixes.get(suffix, 0) + 1
    return Reproduction(
        study_families=tuple(sorted(FAMILIES)),
        required_inputs=len(REQUIRED_INPUTS),
        required_outputs=len(REQUIRED_OUTPUTS),
        outputs_by_directory=directories,
        outputs_by_suffix=suffixes,
        checked_type_paths=len(_list(paths["types"], "type paths")),
        checked_style_paths=len(_list(paths["style"], "style paths")),
    )


def build_counts(root: Path = ROOT) -> Counts:
    """Every record of the counts file, read from its real source."""
    upstream, modules, concordance = _upstream(root)
    order = _object(_load(root, "config/manuscript_order.json"), "manuscript order")
    references = _object(_load(root, "config/references.json"), "references")
    return Counts(
        schema_version=SCHEMA_VERSION,
        models=_models(root),
        formal=_formal(root, modules),
        manuscript=Manuscript(
            sections=len(_list(order["sections"], "sections")),
            files=len(list((root / MANUSCRIPT_SECTIONS).glob("*.md"))),
            references=len(_list(references["references"], "references")),
        ),
        reproduction=_reproduction(root),
        sources=Sources(
            test_files=len(list((root / "tests").glob("test_*.py"))),
            synthesis_modules=len(
                [
                    path
                    for path in (root / "src/synthesis").glob("*.py")
                    if path.name != "__init__.py"
                ]
            ),
            scripts=len(
                [
                    path
                    for path in (root / "scripts").glob("*.py")
                    if path.name != "__init__.py"
                ]
            ),
            config_files=len(list((root / "config").glob("*.json"))),
        ),
        upstream=upstream,
        software=_software(root),
        concordance=concordance,
        foraging=_foraging(root),
        thresholds=_thresholds(root),
    )


def render_json(counts: Counts) -> str:
    """Canonical text of the counts file, validated by round trip through the schema."""
    text = json.dumps(counts.model_dump(mode="json"), indent=2, ensure_ascii=False)
    if Counts.model_validate_json(text, strict=True) != counts:
        raise CountsError("The counts file does not survive its own schema")
    return text + "\n"


def _row(*cells: str) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = [_row(*header), "|" + "|".join("---" for _ in header) + "|"]
    lines.extend(_row(*row) for row in rows)
    return "\n".join(lines)


def render_markdown(counts: Counts) -> str:
    """The human-readable view of the counts file."""
    models = counts.models
    formal = counts.formal
    repro = counts.reproduction
    up = counts.upstream
    sections = [
        "# Counts\n\nGenerated by `synthesis.doc_counts` from the sources named in "
        + "each table; do not edit. [`counts.json`](counts.json) is the structured "
        + "record that the docs point to, and a test regenerates both files.",
        "## Authored GNN models\n\n"
        + _table(
            ("GNN section", "Files", "Meaning"),
            [
                (f"`{kind}`", str(models.by_kind[kind]), meaning)
                for kind, meaning in MODEL_KINDS.items()
            ],
        )
        + f"\n\nAuthored models in total: {models.total}.\n\n"
        + _table(
            ("File", "GNN section"),
            [(f"`{entry.file}`", f"`{entry.kind}`") for entry in models.files],
        ),
        "## Lean file\n\n"
        + _table(
            ("Quantity", "Value"),
            [
                ("Theorems", str(formal.theorems)),
                ("Lemmas", str(formal.lemmas)),
                ("Definitions", str(formal.definitions)),
                ("Abbreviations", str(formal.abbreviations)),
                ("Structures, inductive types and classes", str(formal.structures)),
                ("Unfinished proofs", str(formal.unfinished_proofs)),
                (
                    "Upstream modules",
                    ", ".join(f"`{m}`" for m in formal.upstream_modules),
                ),
            ],
        ),
        "## Manuscript and sources\n\n"
        + _table(
            ("Quantity", "Value"),
            [
                ("Ordered manuscript sections", str(counts.manuscript.sections)),
                ("Manuscript files", str(counts.manuscript.files)),
                ("References", str(counts.manuscript.references)),
                ("Test files", str(counts.sources.test_files)),
                ("Synthesis modules", str(counts.sources.synthesis_modules)),
                ("Scripts", str(counts.sources.scripts)),
                ("Configuration files", str(counts.sources.config_files)),
                ("Concordance mappings", str(counts.concordance.mappings)),
                ("Concordance domains", str(counts.concordance.domains)),
            ],
        ),
        "## Reproduction\n\n"
        + _table(
            ("Quantity", "Value"),
            [
                (
                    "Production study families",
                    ", ".join(f"`{name}`" for name in repro.study_families),
                ),
                ("Required inputs of the receipt", str(repro.required_inputs)),
                ("Required outputs of the receipt", str(repro.required_outputs)),
                ("Paths under the type check", str(repro.checked_type_paths)),
                ("Paths under the style check", str(repro.checked_style_paths)),
            ],
        )
        + "\n\nRequired outputs by directory:\n\n"
        + _table(
            ("Directory", "Outputs"),
            [(f"`{name}`", str(n)) for name, n in repro.outputs_by_directory.items()],
        )
        + "\n\nRequired outputs by suffix:\n\n"
        + _table(
            ("Suffix", "Outputs"),
            [(f"`{name}`", str(n)) for name, n in repro.outputs_by_suffix.items()],
        ),
        "## Upstream pins\n\n"
        + _table(
            ("Source", "Repository", "Revision", "Version"),
            [
                (
                    name,
                    f"`{pin.repository}`",
                    f"`{pin.revision}`",
                    pin.version or "none",
                )
                for name, pin in (
                    ("GNN", up.gnn),
                    ("fep_formal", up.fep_formal),
                    ("Ontology", up.ontology),
                    ("Cognitive", up.cognitive),
                    ("Template", up.template),
                )
            ],
        )
        + f"\n\nLean toolchain `{up.lean_toolchain}`; Mathlib revision "
        + f"`{up.mathlib_revision}`.",
        "## Software\n\n"
        + f"Python `{counts.software.python}`, observed {counts.software.observed_at}.\n\n"
        + _table(
            ("Tool", "Version"),
            [(f"`{n}`", f"`{v}`") for n, v in counts.software.tools.items()],
        )
        + "\n\n"
        + _table(
            ("Package", "Selected version"),
            [(f"`{n}`", f"`{v}`") for n, v in counts.software.packages.items()],
        ),
        "## Measured foraging table\n\n"
        + _table(
            ("Quantity", "Value"),
            [
                ("Sessions listed", str(counts.foraging.sessions_listed)),
                ("Patches detected", str(counts.foraging.patches_detected)),
                ("Patches kept", str(counts.foraging.patches_kept)),
                ("Sessions in the table", str(counts.foraging.table_sessions)),
                ("First analyzed session", str(counts.foraging.first_analysed_session)),
                *(
                    (f"Published: {source}", f"{sessions} sessions, {patches} patches")
                    for source, (sessions, patches) in counts.foraging.published.items()
                ),
            ],
        ),
        "## Configured scalar thresholds\n\n"
        + _table(
            ("File", "Key", "Value"),
            [
                (
                    f"`config/{file}`",
                    f"`{key}`",
                    f"{value:g}"
                    if isinstance(value, float)
                    else str(value).lower()
                    if isinstance(value, bool)
                    else str(value),
                )
                for file, values in counts.thresholds.items()
                for key, value in values.items()
            ],
        ),
    ]
    return "\n\n".join(sections) + "\n"


def main(root: Path = ROOT) -> int:
    """Rewrite the counts files that differ from their sources."""
    counts = build_counts(root)
    for name, text in (
        (COUNTS_JSON, render_json(counts)),
        (COUNTS_MD, render_markdown(counts)),
    ):
        path = root / name
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            _ = path.write_text(text, encoding="utf-8")
            _ = sys.stdout.write(f"rewrote {name}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
