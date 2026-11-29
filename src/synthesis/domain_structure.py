"""Verify the decimal sections shared by the four main manuscript parts."""

import re
from pathlib import Path
from typing import ClassVar, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .manuscript_structure import SECTION_NAME, manuscript_sources

_PARTS: Final = ("introduction", "methods", "results", "discussion")
_FENCE: Final = re.compile(r"(?ms)^```[^\n]*\n.*?^```[ \t]*$")
_HEADING: Final = re.compile(r"(?m)^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*$")
_UNNUMBERED: Final = re.compile(
    r"\{(?:[^{}]*[ \t])?(?:\.unnumbered|-)(?:[ \t][^{}]*)?\}$"
)


class DomainStructureError(ValueError):
    """A main manuscript part differs from the declared domain hierarchy."""


class ConcordanceDomain(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    id: str = Field(pattern=r"^[a-z][a-z_]+$")
    title: str = Field(min_length=1)
    methods: str
    results: str
    graphical_page: Literal[2, 3, 4]


class PartOverview(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    source: str
    title: str = Field(min_length=1)


class PartOverviews(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    introduction: PartOverview
    methods: PartOverview
    results: PartOverview
    discussion: PartOverview


class DomainOutline(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    schema_version: Literal[2]
    overviews: PartOverviews
    domains: tuple[ConcordanceDomain, ...] = Field(min_length=9, max_length=9)

    @model_validator(mode="after")
    def _unique_safe_domains(self) -> Self:
        if len({d.id for d in self.domains}) != len(self.domains) or len(
            {d.title for d in self.domains}
        ) != len(self.domains):
            raise DomainStructureError(
                "Concordance domain identities and headings must be unique"
            )
        overview_names = (
            self.overviews.introduction.source,
            self.overviews.methods.source,
            self.overviews.results.source,
            self.overviews.discussion.source,
        )
        method_names = {d.methods for d in self.domains}
        result_names = {d.results for d in self.domains}
        if any(
            SECTION_NAME.fullmatch(name) is None
            for name in (*overview_names, *method_names, *result_names)
        ):
            raise DomainStructureError("Domain files must be safe Markdown basenames")
        if len(set(overview_names)) != len(_PARTS):
            raise DomainStructureError("Each IMRAD overview needs its own source")
        if len(method_names) != 9 or len(result_names) != 9:
            raise DomainStructureError(
                "Each domain needs its own Methods and Results source"
            )
        if sorted(d.graphical_page for d in self.domains) != [
            2,
            2,
            2,
            3,
            3,
            3,
            4,
            4,
            4,
        ]:
            raise DomainStructureError(
                "Each graphical abstract must cover three domains"
            )
        return self


def _expected_parts(
    outline: DomainOutline,
) -> tuple[tuple[PartOverview, tuple[tuple[str, str], ...]], ...]:
    overviews = outline.overviews
    domains = outline.domains
    return (
        (
            overviews.introduction,
            tuple((overviews.introduction.source, d.title) for d in domains),
        ),
        (overviews.methods, tuple((d.methods, d.title) for d in domains)),
        (overviews.results, tuple((d.results, d.title) for d in domains)),
        (
            overviews.discussion,
            tuple((overviews.discussion.source, d.title) for d in domains),
        ),
    )


def _validate_part(
    part: str,
    headings: tuple[tuple[str, int, str], ...],
    expected: tuple[tuple[str, str], ...],
) -> None:
    if any(_UNNUMBERED.search(title) for _, _, title in headings):
        raise DomainStructureError("Unnumbered heading in " + part)
    majors = tuple(i for i, (_, rank, _) in enumerate(headings) if rank == 2)
    actual = tuple((headings[i][0], headings[i][2]) for i in majors)
    if not majors or majors[0] != 1 or actual != expected:
        raise DomainStructureError(
            "Major headings or their source order differ in " + part
        )
    for i, end in zip(majors, (*majors[1:], len(headings)), strict=True):
        subsection = headings[i + 1 : end]
        if not subsection or any(rank != 3 for _, rank, _ in subsection):
            raise DomainStructureError(
                f"Each {part} overview and domain needs third-level headings only"
            )


def validate_domain_outline(root: Path) -> DomainOutline:
    """Require an overview and the same nine numbered domains in each main part."""
    config = root / "config/concordance_domains.json"
    if config.is_symlink() or not config.is_file() or config.stat().st_size > 65_536:
        raise DomainStructureError(
            "A regular bounded concordance domain registry is required"
        )
    try:
        outline = DomainOutline.model_validate_json(config.read_bytes())
    except ValidationError as error:
        raise DomainStructureError(str(error)) from error
    headings = tuple(
        (path.name, len(match.group(1)), match.group(2))
        for path in manuscript_sources(root)
        for match in _HEADING.finditer(_FENCE.sub("", path.read_text()))
    )
    top_levels = tuple(i for i, (_, rank, _) in enumerate(headings) if rank == 1)
    expected_parts = _expected_parts(outline)
    for number, (part, (overview, domains)) in enumerate(
        zip(_PARTS, expected_parts, strict=True)
    ):
        starts = tuple(i for i in top_levels if headings[i][0] == overview.source)
        if len(starts) != 1:
            raise DomainStructureError("Expected one top-level heading in " + part)
        start = starts[0]
        end = next((j for j in top_levels if j > start), len(headings))
        if number + 1 < len(expected_parts):
            next_source = expected_parts[number + 1][0].source
            if end == len(headings) or headings[end][0] != next_source:
                raise DomainStructureError(
                    "Top-level IMRAD source order differs in " + part
                )
        _validate_part(
            part, headings[start:end], ((overview.source, overview.title), *domains)
        )
    return outline
