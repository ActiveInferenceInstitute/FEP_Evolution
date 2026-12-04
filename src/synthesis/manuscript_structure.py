"""One explicit, complete manuscript ordering shared by production and checks."""

import re
from pathlib import Path
from typing import ClassVar, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from .manuscript import InjectionError

MANUSCRIPT_SECTIONS: Final = Path("docs/manuscript/sections")
MANUSCRIPT_PREAMBLE: Final = MANUSCRIPT_SECTIONS / "00_preamble.md"
NARRATIVE_FIGURES: Final = ("introduction-paradigms", "methods-evidence-flow")

MAX_ORDER_BYTES: Final = 65_536
SECTION_NAME: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.md")


class ManuscriptStructureError(InjectionError):
    """A declared manuscript cannot be reconciled with its actual source set."""


class ManuscriptOrder(BaseModel):
    """Frozen exact filenames; a permutation is data, never inferred from prose."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    schema_version: Literal[1]
    sections: tuple[str, ...] = Field(min_length=1, max_length=128)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _integer_schema(cls, value: JsonValue) -> JsonValue:
        if type(value) is not int:
            raise ManuscriptStructureError("Manuscript schema must be an integer")
        return value

    @model_validator(mode="after")
    def _safe_unique_names(self) -> Self:
        if len(set(self.sections)) != len(self.sections):
            raise ManuscriptStructureError("Duplicate manuscript section")
        if any(
            SECTION_NAME.fullmatch(name) is None or name.startswith("00_")
            for name in self.sections
        ):
            raise ManuscriptStructureError(
                "Sections must be safe body Markdown basenames"
            )
        return self


def manuscript_sources(root: Path) -> tuple[Path, ...]:
    """Return the complete declared order, or sorted sources in a temporary tree.

    Production receipt admission separately requires the order manifest. A
    missing manifest remains compatible with older isolated test fixtures.
    """
    sections = root / MANUSCRIPT_SECTIONS
    if any(
        path.is_symlink()
        for path in (sections, sections.parent, sections.parent.parent)
    ):
        raise ManuscriptStructureError("Manuscript directory must not be a symlink")
    discovered = tuple(
        path
        for path in sorted(sections.glob("*.md"))
        if not path.name.startswith("00_")
    )
    if any(not path.resolve().is_relative_to(root.resolve()) for path in discovered):
        raise ManuscriptStructureError("Manuscript template escapes source root")
    if any(path.is_symlink() or not path.is_file() for path in discovered):
        raise ManuscriptStructureError(
            "Manuscript sources must be regular independent files"
        )
    config = root / "config"
    if config.is_symlink():
        raise ManuscriptStructureError("Manuscript configuration must not be a symlink")
    manifest = config / "manuscript_order.json"
    if manifest.is_symlink():
        raise ManuscriptStructureError("Manuscript order must not be a symlink")
    if not manifest.exists():
        return discovered
    if not manifest.is_file():
        raise ManuscriptStructureError("Manuscript order must be a regular file")
    with manifest.open("rb") as stream:
        raw = stream.read(MAX_ORDER_BYTES + 1)
    if len(raw) > MAX_ORDER_BYTES:
        raise ManuscriptStructureError("Manuscript order exceeds the bounded read")
    try:
        order = ManuscriptOrder.model_validate_json(raw)
    except ValidationError as error:
        raise ManuscriptStructureError("Invalid manuscript order registry") from error
    names = {path.name for path in discovered}
    declared = set(order.sections)
    if names != declared:
        omitted, absent = sorted(names - declared), sorted(declared - names)
        raise ManuscriptStructureError(
            f"Manuscript order differs from sources: omitted={omitted}; absent={absent}"
        )
    return tuple(sections / name for name in order.sections)
