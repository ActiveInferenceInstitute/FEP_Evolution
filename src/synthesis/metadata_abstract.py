"""The monograph's abstract as carried by the citation and archive metadata files.

``CITATION.cff`` and ``.zenodo.json`` hold the abstract of the monograph itself.
Its text contains generated values, so neither file is kept by hand: this module
writes both from a rendered manuscript, and the manuscript build and its
read-only check refuse a copy that differs from the rendered abstract.

    python -m synthesis.metadata_abstract OUTPUT

rewrites the files from ``OUTPUT/manuscript.md``.
"""

import json
import os
import re
import sys
from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Final, cast

import yaml

from .manuscript_structure import MANUSCRIPT_SECTIONS

ROOT: Final = Path(__file__).resolve().parents[2]
CITATION: Final = "CITATION.cff"
ARCHIVE: Final = ".zenodo.json"
TEMPLATE: Final = (MANUSCRIPT_SECTIONS / "01_abstract.md").as_posix()

_HEADING: Final = re.compile(r"(?m)^# Abstract\b.*$")
_NEXT_HEADING: Final = re.compile(r"(?m)^# ")
_LABELED: Final = re.compile(r"(?m)^\*\*([^*\n]+\.)\*\* (.+)$")
_ADDRESS: Final = re.compile(r"https://[^\s<]*[^\s<.,;]")
_TOKEN: Final = re.compile(r"\{\{([A-Za-z0-9_.]+)\}\}")
_CITATION_FIELD: Final = re.compile(r"(?m)^abstract: .*$")

Paragraphs = tuple[tuple[str, str], ...]


class MetadataAbstractError(ValueError):
    """A metadata file does not carry the rendered abstract."""


def paragraphs(manuscript: str) -> Paragraphs:
    """Labeled paragraphs of the abstract section, as (label, body) in order."""
    heading = _HEADING.search(manuscript)
    if heading is None:
        raise MetadataAbstractError("Manuscript has no abstract section")
    rest = manuscript[heading.end() :]
    following = _NEXT_HEADING.search(rest)
    section = rest if following is None else rest[: following.start()]
    found = tuple(
        (match.group(1), match.group(2).strip()) for match in _LABELED.finditer(section)
    )
    if not found:
        raise MetadataAbstractError("Abstract section has no labeled paragraph")
    return found


def plain_text(parts: Paragraphs) -> str:
    """The abstract as plain text, one labeled paragraph per block."""
    return "\n\n".join(f"{label} {body}" for label, body in parts)


def _linked(body: str) -> str:
    pieces: list[str] = []
    position = 0
    for address in _ADDRESS.finditer(body):
        pieces.append(escape(body[position : address.start()], quote=False))
        target = escape(address.group(0))
        pieces.append(f'<a href="{target}">{target}</a>')
        position = address.end()
    pieces.append(escape(body[position:], quote=False))
    return "".join(pieces)


def html_text(parts: Paragraphs) -> str:
    """The abstract as the HTML an archive record displays, with linked addresses."""
    return "\n".join(
        f"<p><strong>{escape(label, quote=False)}</strong> {_linked(body)}</p>"
        for label, body in parts
    )


def template_patterns(
    template: str, known: dict[str, str]
) -> tuple[tuple[str, re.Pattern[str]], ...]:
    """Each template paragraph as (label, pattern); an unknown token matches any text."""

    def pattern(body: str) -> re.Pattern[str]:
        pieces: list[str] = []
        position = 0
        for token in _TOKEN.finditer(body):
            pieces.append(re.escape(body[position : token.start()]))
            value = known.get(token.group(1))
            pieces.append(r".+?" if value is None else re.escape(value))
            position = token.end()
        pieces.append(re.escape(body[position:]))
        return re.compile("".join(pieces))

    return tuple((label, pattern(body)) for label, body in paragraphs(template))


def citation_abstract(root: Path) -> str:
    """The top-level abstract of the citation file."""
    record = cast(object, yaml.safe_load((root / CITATION).read_text(encoding="utf-8")))
    value = (
        cast(dict[str, object], record).get("abstract")
        if isinstance(record, dict)
        else None
    )
    if not isinstance(value, str):
        raise MetadataAbstractError(f"{CITATION} has no abstract")
    return value


def archive_description(root: Path) -> str:
    """The description of the archive metadata file."""
    record = cast(object, json.loads((root / ARCHIVE).read_text(encoding="utf-8")))
    value = (
        cast(dict[str, object], record).get("description")
        if isinstance(record, dict)
        else None
    )
    if not isinstance(value, str):
        raise MetadataAbstractError(f"{ARCHIVE} has no description")
    return value


def check_metadata(root: Path, manuscript: str) -> None:
    """Require both metadata files to carry the rendered abstract exactly."""
    parts = paragraphs(manuscript)
    hint = "; run python -m synthesis.metadata_abstract"
    if citation_abstract(root) != plain_text(parts):
        raise MetadataAbstractError(
            f"{CITATION} abstract differs from the manuscript abstract{hint}"
        )
    if archive_description(root) != html_text(parts):
        raise MetadataAbstractError(
            f"{ARCHIVE} description differs from the manuscript abstract{hint}"
        )


def write_metadata(root: Path, manuscript: str) -> tuple[str, ...]:
    """Rewrite the abstract of each file that differs; returns the files rewritten."""
    parts = paragraphs(manuscript)
    rewritten: list[str] = []
    citation = (root / CITATION).read_text(encoding="utf-8")
    field = "abstract: " + json.dumps(plain_text(parts), ensure_ascii=False)
    if len(_CITATION_FIELD.findall(citation)) != 1:
        raise MetadataAbstractError(f"{CITATION} needs exactly one abstract line")
    updated = _CITATION_FIELD.sub(lambda _: field, citation)
    if updated != citation:
        _ = (root / CITATION).write_text(updated, encoding="utf-8")
        rewritten.append(CITATION)
    archive = (root / ARCHIVE).read_text(encoding="utf-8")
    record = cast(object, json.loads(archive))
    if not isinstance(record, dict):
        raise MetadataAbstractError(f"{ARCHIVE} is not an object")
    fields = cast(dict[str, object], record)
    fields["description"] = html_text(parts)
    encoded = json.dumps(fields, indent=2, ensure_ascii=False) + "\n"
    if encoded != archive:
        _ = (root / ARCHIVE).write_text(encoded, encoding="utf-8")
        rewritten.append(ARCHIVE)
    check_metadata(root, manuscript)
    return tuple(rewritten)


def main(arguments: Sequence[str], root: Path = ROOT) -> int:
    """Rewrite the metadata abstracts from a rendered manuscript directory."""
    output = Path(
        arguments[0]
        if arguments
        else os.environ.get("FEP_OUTPUT_DIR", str(root / "output/revision"))
    )
    try:
        manuscript = (output / "manuscript.md").read_text(encoding="utf-8")
        rewritten = write_metadata(root, manuscript)
    except (MetadataAbstractError, OSError) as error:
        _ = sys.stderr.write(f"Metadata abstract failed: {error}\n")
        return 1
    for name in rewritten:
        _ = sys.stdout.write(f"rewrote {name}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
