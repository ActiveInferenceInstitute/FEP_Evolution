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

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from .manuscript_structure import MANUSCRIPT_SECTIONS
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


_LINK: Final = re.compile(
    r"!?\[(?:[^\]\\]|\\.)*\]\((?P<target>(?:[^()\s]|\([^()]*\))+)(?:\s+\"[^\"]*\")?\)"
)
_LINK_REFERENCE: Final = re.compile(r"^\s*\[[^\]]+\]:\s+(?P<target>\S+)", re.MULTILINE)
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


def link_targets(content: str) -> tuple[str, ...]:
    """Targets of the inline and reference links of a document, code removed."""
    text = _COMMENT.sub(" ", _FENCE.sub(" ", content))
    text = _INLINE_CODE.sub(" ", text)
    found = [match["target"] for match in _LINK.finditer(text)]
    found.extend(match["target"] for match in _LINK_REFERENCE.finditer(text))
    return tuple(found)


def broken_links(
    root: Path = ROOT, names: Iterable[str] | None = None
) -> tuple[str, ...]:
    """Relative links and anchors of the owned docs that do not resolve."""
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
        for target in link_targets(source.read_text(encoding="utf-8")):
            if _EXTERNAL.match(target) or target.startswith("<"):
                continue
            path_part, _, fragment = target.partition("#")
            destination = (
                source if not path_part else (source.parent / path_part).resolve()
            )
            if not destination.exists() or (
                destination.is_absolute() and not destination.is_relative_to(root)
            ):
                broken.append(f"{name}: {target} does not exist")
                continue
            if fragment and destination.suffix == ".md":
                if destination not in anchors:
                    anchors[destination] = heading_anchors(
                        destination.read_text(encoding="utf-8")
                    )
                if fragment not in anchors[destination]:
                    broken.append(f"{name}: {target} has no such heading")
    return tuple(broken)
