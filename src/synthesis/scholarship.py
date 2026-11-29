"""Validated source registry and deterministic Markdown citation rendering."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

from .manuscript import ManuscriptValue

type JSON = dict[str, "JSON"] | list["JSON"] | str | int | float | bool | None
CITATION: Final = re.compile(r"\[@([a-z][a-z0-9_-]*)\]")
COUNT_NAME: Final = re.compile(r"[a-z][a-z0-9_]*")
PLACEHOLDER: Final = re.compile(r"\{([^{}]*)\}")
DEFAULT_REFERENCES: Final = (
    Path(__file__).resolve().parents[2] / "config/references.json"
)


class ScholarshipError(ValueError):
    """A source record or manuscript citation violates the registry contract."""

    reason: str

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class Reference:
    """Bibliographic identity, checked access level, and bounded claim support."""

    key: str
    authors: tuple[str, ...]
    year: int
    title: str
    venue: str
    locator: str
    doi: str | None
    verification_url: str
    accessed: str
    qualification: str
    claim_scope: str
    limitations: str
    counts: tuple[tuple[str, int], ...] = ()
    """Counts the cited work reports, which the text fields reference as ``{name}``."""


def _text(value: JSON, field: str) -> str:
    """Parse nonempty text without silently coercing missing metadata."""
    match value:
        case str() as text if (
            text.strip() and text == text.strip() and "\n" not in text
        ):
            return text
        case _:
            raise ScholarshipError(f"{field} must be nonempty single-line text")


def _counts(value: JSON) -> tuple[tuple[str, int], ...]:
    """Parse the counts a source reports, each a nonnegative whole number."""
    match value:
        case dict() as fields:
            parsed: list[tuple[str, int]] = []
            for name, count in fields.items():
                if COUNT_NAME.fullmatch(name) is None:
                    raise ScholarshipError(f"invalid count name {name!r}")
                if type(count) is not int or count < 0:
                    raise ScholarshipError(f"count {name} must be a whole number")
                parsed.append((name, count))
            return tuple(parsed)
        case _:
            raise ScholarshipError("counts must be an object")


def _resolve_counts(text: str, counts: dict[str, int], field: str) -> str:
    """Replace each ``{name}`` with its declared count; refuse any other brace."""

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in counts:
            raise ScholarshipError(f"{field} uses undeclared count {name!r}")
        return str(counts[name])

    resolved = PLACEHOLDER.sub(replace, text)
    if "{" in resolved or "}" in resolved:
        raise ScholarshipError(f"{field} has an unmatched brace")
    return resolved


def _reference(value: JSON) -> Reference:
    """Parse one JSON record, rejecting missing or misspelled fields."""
    match value:
        case dict() as fields:
            required = set(Reference.__dataclass_fields__) - {"counts"}
            if not required <= set(fields) <= required | {"counts"}:
                raise ScholarshipError(
                    "reference fields do not match required metadata"
                )
        case _:
            raise ScholarshipError("reference must be a JSON object")
    match fields["authors"]:
        case list() as authors:
            parsed_authors = tuple(_text(author, "author") for author in authors)
            if not parsed_authors:
                raise ScholarshipError("authors must not be empty")
        case _:
            raise ScholarshipError("authors must be a list")
    match fields["year"]:
        case int() as year if (
            type(year) is int and 1000 <= year <= datetime.now(UTC).year
        ):
            pass
        case _:
            raise ScholarshipError("year must be a four-digit publication year")
    counts = _counts(fields.get("counts", {}))
    strings = {
        name: _text(value, name)
        for name, value in fields.items()
        if name not in {"authors", "year", "doi", "counts"}
    }
    for name in ("claim_scope", "limitations"):
        strings[name] = _resolve_counts(strings[name], dict(counts), name)
    if re.fullmatch(r"[a-z][a-z0-9_-]*", strings["key"]) is None:
        raise ScholarshipError("invalid reference key")
    doi = None if fields["doi"] is None else _text(fields["doi"], "doi")
    if doi is not None and re.fullmatch(r"10\.\d{4,9}/\S+", doi, re.IGNORECASE) is None:
        raise ScholarshipError("doi must be a bare DOI or explicitly null")
    url = urlsplit(strings["verification_url"])
    if url.scheme != "https" or not url.netloc:
        raise ScholarshipError("verification_url must be an HTTPS source URL")
    try:
        accessed = date.fromisoformat(strings["accessed"])
    except ValueError as exc:
        raise ScholarshipError("accessed must be an ISO date") from exc
    if (
        accessed > datetime.now(UTC).date()
        or accessed.isoformat() != strings["accessed"]
    ):
        raise ScholarshipError("accessed must be a nonfuture ISO date")
    if strings["qualification"] not in {
        "full_text",
        "abstract_and_metadata",
        "metadata_only",
    }:
        raise ScholarshipError("invalid source qualification")
    return Reference(
        authors=parsed_authors, year=year, doi=doi, counts=counts, **strings
    )


def _decode_json(text: str, decode: Callable[[str], JSON] = json.loads) -> JSON:
    return decode(text)


def load_references(path: Path | str = DEFAULT_REFERENCES) -> tuple[Reference, ...]:
    """Read registry order and reject duplicate keys, DOIs, or invalid metadata."""
    try:
        raw = _decode_json(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ScholarshipError(f"invalid reference JSON: {exc.msg}") from exc
    match raw:
        case {"schema_version": 1, "references": list() as entries} if (
            set(raw) == {"schema_version", "references"}
            and type(raw["schema_version"]) is int
        ):
            references = tuple(_reference(entry) for entry in entries)
        case _:
            raise ScholarshipError("expected schema_version 1 and references list")
    if not references:
        raise ScholarshipError("reference registry must not be empty")
    for label, values in (
        ("key", [reference.key for reference in references]),
        (
            "DOI",
            [
                reference.doi.casefold()
                for reference in references
                if reference.doi is not None
            ],
        ),
        (
            "DOI-less source URL",
            [
                reference.verification_url
                for reference in references
                if reference.doi is None
            ],
        ),
    ):
        if len(set(values)) != len(values):
            raise ScholarshipError(f"duplicate reference {label}")
    return references


def _citation_keys(content: str, references: tuple[Reference, ...]) -> tuple[str, ...]:
    """Validate symbolic citations before any numeric rendering occurs."""
    keys = tuple(dict.fromkeys(CITATION.findall(content)))
    if "[@" in CITATION.sub("", content):
        raise ScholarshipError(
            "malformed citation; use [@key] separately for each source"
        )
    unknown = set(keys) - {reference.key for reference in references}
    if unknown:
        raise ScholarshipError(f"unknown citation keys: {', '.join(sorted(unknown))}")
    if re.search(r"\[\d+(?:\s*[,–-]\s*\d+)*\]", content):
        raise ScholarshipError("numeric citations are generated; use registry keys")
    return keys


def validate_citations(
    content: str,
    references_path: Path | str = DEFAULT_REFERENCES,
    *,
    require_all: bool = False,
) -> tuple[str, ...]:
    """Return unique cited keys in encounter order; optionally require all sources."""
    references = load_references(references_path)
    keys = _citation_keys(content, references)
    missing = {reference.key for reference in references} - set(keys)
    if require_all and missing:
        raise ScholarshipError(f"uncited references: {', '.join(sorted(missing))}")
    return keys


def render_citations(
    content: str,
    references_path: Path | str = DEFAULT_REFERENCES,
) -> str:
    """Validate citation keys while preserving Pandoc's native citation syntax."""
    references = load_references(references_path)
    _ = _citation_keys(content, references)
    return content


def render_references(path: Path | str = DEFAULT_REFERENCES) -> str:
    """Place the native bibliography at the manuscript's references section."""
    _ = load_references(path)
    return (
        "```{=latex}\n\\renewcommand{\\bibsection}{}\n\\bibliography{references}\n```\n"
    )


def reference_count_values(
    references: tuple[Reference, ...],
) -> tuple[ManuscriptValue, ...]:
    """One token per count a cited work reports, with the registry entry as source."""
    values: list[ManuscriptValue] = []
    for reference in references:
        for name, count in reference.counts:
            if "-" in reference.key:
                raise ScholarshipError(
                    f"{reference.key} has counts but a key that cannot name a token"
                )
            values.append(
                ManuscriptValue(
                    f"reference.{reference.key}.{name}",
                    str(count),
                    f"config/references.json:{reference.key}.counts.{name}",
                )
            )
    return tuple(values)
