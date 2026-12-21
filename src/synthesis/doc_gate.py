"""Evergreen gate for the repository documentation.

A document states no count, version, pin, threshold or result by hand. Such a value
lives in a generated block (``doc_tables``), in the counts file (``doc_counts``) or in
the configuration file that owns it, and the prose points there. This module scans the
reader-visible text of a document for what a pointer should have replaced.

The scan has no allow-list of numbers or sentences. It removes text that is not a
reader-visible statement, by lexical form only:

* generated blocks, HTML comments, code fences and inline code spans, which hold
  identifiers, file names, commands, anchors and version strings;
* link and image targets, autolinks and reference-style link definitions;
* mathematical spans (dollar, parenthesis and bracket delimiters, and LaTeX
  environments), whose numerals are formula structure, and DOI identifiers;
* ordered-list markers, heading section numbers and table rules;
* bibliographic identifiers of a cited work: a page, equation, section, figure or table
  number after its keyword, a journal volume, issue and page range after an italic
  journal name, a parenthesized or sentence-delimited publication year, a year after
  a date preposition or determiner such as "the" or "since", an ORCID identifier,
  and an italic or quoted title.

A value written inside a mathematical span is exempt like any formula, so a worked
example in a derivation stays; a design value or retained result must not be moved
into a span to pass, and review is the check on that.

Everything else is scanned with the digit rule and the quantity classes of
``quantity_words`` that the manuscript templates also face. Those include the count
that a doc spells as a determiner: "one" or "two" before a noun phrase or as the head
of a hyphenated compound ("two-census"), "both", "pair of" and "double".
"""

import os
import re
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast
from urllib.parse import unquote

from markdown_it import MarkdownIt
from markdown_it.token import Token

from .manuscript_structure import (
    MANUSCRIPT_PREAMBLE,
    MANUSCRIPT_SECTIONS,
    manuscript_sources,
)
from .quantity_words import CLASSES, ENFORCED, number_form_glyph, prose_of

ROOT: Final = Path(__file__).resolve().parents[2]
ROOT_DOCS: Final = (
    "README.md",
    "AGENTS.md",
    "formal/README.md",
    "data/empirical/README.md",
)
GENERATED_FILES: Final = ("docs/counts.md",)
"""Documents written whole by a generator and compared with it by a test."""
GENERATED_BLOCK: Final = re.compile(
    r"<!-- generated:(?P<name>[a-z0-9-]+) -->.*?<!-- /generated:(?P=name) -->",
    re.DOTALL,
)
_COMMENT: Final = re.compile(r"<!--.*?-->", re.DOTALL)
_FENCE: Final = re.compile(
    r"^(?P<mark>`{3,}|~{3,}).*?^(?P=mark)[ \t]*$", re.MULTILINE | re.DOTALL
)
_INLINE_CODE: Final = re.compile(
    r"(?P<ticks>`+)(?:(?!(?P=ticks)).)+?(?P=ticks)", re.DOTALL
)
_LINK_TARGET: Final = re.compile(r"\]\((?:[^()\s]|\([^()]*\))*(?:\s+\"[^\"]*\")?\)")
_AUTOLINK: Final = re.compile(r"<(?:https?|mailto):[^>\s]*>")
_BARE_URL: Final = re.compile(r"https?://[^\s)>\]]+")
_LINK_DEFINITION: Final = re.compile(r"^\s*\[[^\]]+\]:\s+\S+.*$", re.MULTILINE)
_LABEL: Final = re.compile(r"\{#[A-Za-z][\w:.-]*\}")
_MATH: Final = re.compile(
    r"(?<!\\)\$\$[\s\S]*?\$\$|(?<!\\)\$(?:\\.|[^$\\\n])+\$"
    + r"|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]"
    + r"|\\begin\{(?P<env>[a-z*]+)\}[\s\S]*?\\end\{(?P=env)\}"
)
_DOI: Final = re.compile(r"\b10\.\d{4,9}/[^\s\]>,;*]+")
_ORCID: Final = re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b")
_TITLE: Final = re.compile(
    r"(?<!\*)\*(?!\*)[A-Za-z][^*\d]{12,}(?<!\*)\*(?!\*)|“[^”\n\d]*”"
)
"""An italic or quoted title; a span that holds a digit is prose and stays visible."""
_LIST_MARKER: Final = re.compile(r"^[ \t>]*\d+[.)][ \t]", re.MULTILINE)
_HEADING_NUMBER: Final = re.compile(
    r"^(?P<hashes>#+)[ \t]+\d+(?:\.\d+)*\.?[ \t]", re.MULTILINE
)
_TABLE_RULE: Final = re.compile(r"^[ \t]*\|?[ \t:|-]+\|[ \t:|-]*$", re.MULTILINE)
_PLURAL_NOUN: Final = (
    r"(?![a-z]*(?:ss|us|is)\b)(?!(?:has|was|does|goes|its|always|perhaps|sometimes)\b)"
    + r"[a-z]+s\b"
)
_NUMBER: Final = r"\(?\d+(?:\.\d+)*[a-z]?\)?(?!\d)"
_NUMBER_RANGE: Final = (
    _NUMBER + r"(?:\s*(?:[–—-]|,|and|or|to)\s*" + _NUMBER + rf"(?!\s+{_PLURAL_NOUN}))*"
)
_LOCATOR: Final = re.compile(
    r"\b(?:pp?\.|Eqs?\.|Sections?|Subsections?|Figures?|Fig\.|Tables?|Appendix|"
    + r"Appendices|Theorems?|Lemmas?|Propositions?|Corollar(?:y|ies)|Definitions?|"
    + r"Chapters?|Parts?|Pages?|Equations?|Steps?|Annex)\s*"
    + _NUMBER_RANGE,
    re.IGNORECASE,
)
_SECTION_SIGN: Final = re.compile(r"§+\s*" + _NUMBER_RANGE)
_VOLUME_ISSUE: Final = re.compile(
    r"\*{0,2}\d+\*{0,2}\(\d+\)(?:[,:]?\s*[A-Za-z]?\d+(?:\s*[–—-]\s*\d+)?)?"
)
_PAGE_RANGE: Final = re.compile(r"(?<=[,:]\s)\d+\s*[–—-]\s*\d+(?=\s*[.,;])")
_JOURNAL_LOCATOR: Final = re.compile(
    r"\*[^*\n]+\*[,\s]+\d+"
    + r"(?:\(\d+\)(?:[,:]\s*[A-Za-z]?\d+(?:\s*[–—-]\s*\d+)?)?"
    + r"|[,:]\s*\d+\s*[–—-]\s*\d+|[,:]\s*[A-Za-z]\d+)"
)
"""A short italic journal name followed by a volume with an issue, pages or article."""
_YEAR: Final = r"(?:1[5-9]|20|21)\d{2}[a-z]?"
_YEAR_CONTEXT: Final = re.compile(
    rf"\((?:[A-Z][^()\n]*?[\s,;])?{_YEAR}\)"
    + rf"|(?<=et al\.)[,\s]+{_YEAR}\b"
    + rf"|(?<=\w\.\s){_YEAR}(?=\.\s)"
    + r"|\b(?:the|in|since|from|by|until|published|year|dated|original|online"
    + rf"|before|after|circa)\s+{_YEAR}\b"
    + r"(?![-–/:.]?\d)(?!\s+[a-z]+s\b)"
)
_STAGED: Final = (
    _COMMENT,
    _FENCE,
    _INLINE_CODE,
    _LINK_DEFINITION,
    _LINK_TARGET,
    _AUTOLINK,
    _BARE_URL,
    _LABEL,
    _MATH,
    _DOI,
    _ORCID,
    _JOURNAL_LOCATOR,
    _TITLE,
)


@dataclass(frozen=True, slots=True)
class DocHit:
    """One thing in a document's reader text that a pointer should replace."""

    kind: str
    text: str
    context: str


def reader_text(content: str) -> str:
    """The text a reader sees as a statement, with the lexical exemptions removed."""
    text = GENERATED_BLOCK.sub(" ", content)
    for pattern in _STAGED:
        text = pattern.sub(" ", text)
    text = _TABLE_RULE.sub(" ", _HEADING_NUMBER.sub(r"\g<hashes> ", text))
    text = _LIST_MARKER.sub(" ", text)
    for pattern in (
        _PAGE_RANGE,
        _YEAR_CONTEXT,
        _LOCATOR,
        _SECTION_SIGN,
        _VOLUME_ISSUE,
    ):
        text = pattern.sub(" ", text)
    return text


def _context(text: str, start: int, end: int) -> str:
    return " ".join(text[max(0, start - 30) : end + 30].split())


def evergreen_hits(content: str) -> tuple[DocHit, ...]:
    """Every digit, number-form glyph and spelled quantity left in the reader text."""
    text = reader_text(content)
    hits = [
        DocHit("digit", match.group(), _context(text, match.start(), match.end()))
        for match in re.finditer(r"\d[\d,.]*", text)
    ]
    glyph = number_form_glyph(text)
    if glyph is not None:
        at = text.index(glyph)
        hits.append(DocHit("number_form", glyph, _context(text, at, at + 1)))
    spelled = prose_of(text)
    hits.extend(
        DocHit(item.name, match.group(), _context(spelled, match.start(), match.end()))
        for item in CLASSES
        if item.name in ENFORCED
        for match in item.pattern.finditer(spelled)
    )
    return tuple(hits)


def owned_docs(root: Path = ROOT) -> tuple[str, ...]:
    """Owned documentation files, relative to ``root``, in a stable order."""
    nested = sorted(
        path.relative_to(root).as_posix()
        for path in (root / "docs").rglob("*.md")
        if not path.is_relative_to(root / MANUSCRIPT_SECTIONS)
    )
    return (*ROOT_DOCS, *(name for name in nested if name not in GENERATED_FILES))


def scan(
    root: Path = ROOT, names: Iterable[str] | None = None
) -> dict[str, tuple[DocHit, ...]]:
    """Hits per document; documents with none are omitted."""
    chosen: Sequence[str] = tuple(names) if names is not None else owned_docs(root)
    found: dict[str, tuple[DocHit, ...]] = {}
    for name in chosen:
        hits = evergreen_hits((root / name).read_text(encoding="utf-8"))
        if hits:
            found[name] = hits
    return found


_MARKDOWN: Final = MarkdownIt("commonmark", {"inline_definitions": True}).enable(
    "table"
)
_HEADING: Final = re.compile(r"^#{1,6}[ \t]+(?P<title>.+?)[ \t#]*$", re.MULTILINE)
_EXTERNAL: Final = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)


def heading_slug(title: str) -> str:
    """The GitHub anchor of a heading title, before duplicate suffixes."""
    plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
    plain = plain.replace("`", "").replace("*", "").strip().lower()
    kept = re.sub(r"[^\w\- ]", "", plain)
    return kept.replace(" ", "-")


def heading_anchors(content: str) -> frozenset[str]:
    """Every anchor that the headings of a Markdown document define."""
    text = _COMMENT.sub(" ", _FENCE.sub(" ", content))
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    for match in _HEADING.finditer(text):
        slug = heading_slug(match["title"])
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return frozenset(anchors)


def _inline_links(block: Token) -> Iterable[tuple[str, bool]]:
    for token in block.children or ():
        if token.type in {"link_open", "image"}:
            image = token.type == "image"
            target = token.attrGet("src" if image else "href")
            if isinstance(target, str):
                yield target, image


def _public_targets(content: str) -> dict[str, bool]:
    """A target needs a file if any occurrence supplies an image."""
    found: dict[str, bool] = {}
    for block in _MARKDOWN.parse(content):
        if block.type == "definition":
            _ = found.setdefault(cast(str, block.meta["url"]), False)
        for target, image in _inline_links(block):
            found[target] = image or found.get(target, False)
    return found


def link_targets(content: str) -> tuple[str, ...]:
    """Resolve inline links, linked images and definitions outside code examples."""
    return tuple(_public_targets(content))


def manuscript_navigation(content: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve each prose link against explicit Pandoc IDs in the assembled text."""
    links: list[str] = []
    headings: list[str] = []
    blocks = _MARKDOWN.parse(content)
    for index, block in enumerate(blocks):
        if block.type == "heading_open":
            title = blocks[index + 1].content
            if match := re.search(r"\s\{(#[^\s}]+)(?:\s+[^}]*)?\}\s*$", title):
                if match[1] in headings:
                    raise RuntimeError(f"Duplicate manuscript fragment: {match[1]}")
                headings.append(match[1])
        links.extend(
            unquote(target)
            for target, image in _inline_links(block)
            if not image and not _EXTERNAL.match(target)
        )
    if missing := set(links).difference(headings):
        raise RuntimeError(f"Unresolved manuscript navigation: {sorted(missing)}")
    return tuple(links), tuple(headings)


def public_link_errors(root: Path = ROOT) -> tuple[str, ...]:
    """Check public navigation against the index, independent of local build output."""
    root = root.resolve()
    if not (root / ".git").exists():
        raise ValueError(f"Public link verification requires a Git checkout: {root}")
    listing = subprocess.run(
        ["git", "--no-optional-locks", "ls-files", "--cached", "-z"],
        cwd=root,
        env={
            k: v
            for k, v in os.environ.items()
            if k not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"}
        }
        | {"GIT_CEILING_DIRECTORIES": str(root.parent)},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout
    tracked = frozenset(
        Path(os.fsdecode(name)) for name in listing.split(b"\0") if name
    )
    templates = {
        MANUSCRIPT_PREAMBLE,
        *(p.relative_to(root) for p in manuscript_sources(root)),
    }
    pages = sorted(
        path.as_posix()
        for path in tracked
        if path.suffix == ".md"
        and path not in templates
        and (
            len(path.parts) == 1
            or path.parts[0] in {"docs", ".aii", ".github"}
            or path.name in {"README.md", "AGENTS.md", "SKILL.md"}
        )
    )
    if not pages:
        raise ValueError("No tracked documentation pages")
    return broken_links(root, pages, tracked=tracked)


def broken_links(
    root: Path = ROOT,
    names: Iterable[str] | None = None,
    *,
    tracked: frozenset[Path] | None = None,
) -> tuple[str, ...]:
    """Relative links and anchors of the owned docs that do not resolve."""
    root = root.resolve()
    directories = {parent for path in tracked or () for parent in path.parents}
    chosen: Sequence[str] = (
        tuple(names)
        if names is not None
        else (
            *owned_docs(root),
            *GENERATED_FILES,
        )
    )
    broken: list[str] = []
    anchors: dict[Path, frozenset[str]] = {}
    for name in chosen:
        source = root / name
        if source.resolve() != source or not source.is_file():
            broken.append(f"{name}: missing or linked guide")
            continue
        for target, image in _public_targets(
            source.read_text(encoding="utf-8")
        ).items():
            if _EXTERNAL.match(target):
                continue
            path_part, _, fragment = target.partition("#")
            path = unquote(path_part.partition("?")[0])
            fragment = unquote(fragment)
            destination = (
                Path(os.path.abspath(source.parent / path)) if path else source
            )
            if (
                not destination.is_relative_to(root)
                or destination.resolve() != destination
                or not destination.exists()
                or (path.endswith("/") and not destination.is_dir())
            ):
                broken.append(f"{name}: {target} does not exist")
                continue
            if image and not destination.is_file():
                broken.append(f"{name}: {target} is not an image file")
                continue
            if tracked is not None and destination.relative_to(root) not in (
                directories if destination.is_dir() else tracked
            ):
                broken.append(f"{name}: {target} is not tracked")
                continue
            if fragment and destination.suffix == ".md":
                if destination not in anchors:
                    anchors[destination] = heading_anchors(
                        destination.read_text(encoding="utf-8")
                    )
                if fragment not in anchors[destination]:
                    broken.append(f"{name}: {target} has no such heading")
    return tuple(broken)
