"""Verify document navigation and numbered visual callouts in the native PDF."""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pypdf import PageObject, PdfReader
from pypdf.generic import ArrayObject, DictionaryObject

from .frontmatter import CONCORDANCE_PAGES
from .manuscript import FRONT_CALLOUT, VISUAL_CALLOUT
from .publication import PublicationError

_ID = r"[a-z][a-z0-9_-]*"
_LABEL = rf"(?:fig|tbl):{_ID}"
_IMAGE = re.compile(
    r"(?m)^!\[(?P<caption>[^\n]*?)\]\((?P<asset>(?:atlas/)?figures/[\w.-]+)\)"
    rf"(?:\{{#(?P<label>fig:{_ID})(?:[ \t][^}}\n]+)?\}})?[ \t]*$"
)
_TABLE = re.compile(
    rf"(?m)^:[ \t]+(?P<caption>[^\n]+?)[ \t]+\{{#(?P<label>tbl:{_ID})\}}[ \t]*$"
)
_FRONT_TARGET = re.compile(rf"\\hypertarget\{{(front:{_ID})\}}")
_MANUAL = re.compile(r"\b(?:Figures?|Tables?)\s+[1-9][0-9]*\b")
_AUX = re.compile(
    rf"\\newlabel\{{({_LABEL})\}}\{{\{{([1-9][0-9]*)\}}\{{([^{{}}]+)\}}"
    r"\{.+\}\{((?:figure|table)(?:\.[A-Za-z0-9]+)+)\}\{\}\}"
)
_FLOAT = re.compile(r"\\begin\{(figure|longtable)\}(.*?)\\end\{\1\}", re.DOTALL)
_TEX_LABEL = re.compile(rf"\\label\{{({_LABEL})\}}")
_CONTENTS_ENTRY = re.compile(
    r"\\contentsline\s*\{(section|subsection|subsubsection)\}"
    r"\s*\{.+\}\s*\{([^{}]+)\}\s*\{([^{}]+)\}\s*%?"
)
_COMPACT_CONTENTS = r"\fepCompactSupplementContents"


@dataclass(frozen=True, slots=True)
class VisualReferences:
    figures: tuple[tuple[str, str], ...]
    tables: tuple[str, ...]
    callouts: tuple[str, ...]
    front_links: tuple[str, ...]


def validate_visual_references(content: str) -> VisualReferences:
    """Require a caption, a stable target, and a source-text callout for each figure."""
    images = tuple(_IMAGE.finditer(content))
    tables = tuple(_TABLE.finditer(content))
    figures: list[tuple[str, str]] = []
    for image in images:
        label: str | None = image["label"]
        if not label or not image["caption"].strip():
            raise PublicationError(
                f"Figure needs a stable ID and caption: {image['asset']}"
            )
        figures.append((label, Path(image["asset"]).name))
    table_labels = tuple(table["label"] for table in tables)
    labels = {label for label, _ in figures} | set(table_labels)
    if len(labels) != len(figures) + len(table_labels):
        raise PublicationError("Duplicate numbered figure or table label")
    prose = _TABLE.sub("", _IMAGE.sub("", content))
    prose_lines = (
        line for line in prose.splitlines() if not line.lstrip().startswith("|")
    )
    if any(_MANUAL.search(line) for line in prose_lines):
        raise PublicationError(
            "Use automatic references for numbered figures and tables"
        )
    callouts = tuple(VISUAL_CALLOUT.findall(prose))
    if missing := labels - set(callouts):
        raise PublicationError(
            f"Numbered visuals need prose callouts: {', '.join(sorted(missing))}"
        )
    if unknown := set(callouts) - labels:
        raise PublicationError(
            f"Unknown figure or table callout: {', '.join(sorted(unknown))}"
        )
    front_links = tuple(match[1] for match in FRONT_CALLOUT.finditer(prose))
    front_targets = _FRONT_TARGET.findall(content)
    if front_links or front_targets:
        expected = {anchor for _, anchor in CONCORDANCE_PAGES}
        if Counter(front_targets) != Counter(expected) or set(front_links) != expected:
            raise PublicationError(
                "Each graphical concordance needs its own prose link"
            )
    return VisualReferences(tuple(figures), table_labels, callouts, front_links)


def _compiled_targets(
    visuals: VisualReferences, tex: str, auxiliary: str
) -> dict[str, str | None]:
    figures: list[tuple[str, str]] = []
    table_labels: list[str] = []
    for match in _FLOAT.finditer(tex):
        kind, block = match.groups()
        labels = _TEX_LABEL.findall(block)
        if kind == "longtable" and not labels and r"\caption" not in block:
            continue
        prefix = "fig:" if kind == "figure" else "tbl:"
        if (
            len(labels) != 1
            or not labels[0].startswith(prefix)
            or not re.search(r"\\caption\{\S", block)
        ):
            raise PublicationError("Compiled numbered visual lost its label or caption")
        label = labels[0]
        if kind == "figure":
            asset = re.search(r"/(?:figures)/([\w.-]+)\}\}?", block)
            if r"\includegraphics" not in block or asset is None:
                raise PublicationError(f"Compiled figure lost its image: {label}")
            figures.append((label, asset[1]))
        else:
            table_labels.append(label)
    if tuple(figures) != visuals.figures or tuple(table_labels) != visuals.tables:
        raise PublicationError(
            "Compiled visual captions differ from source labels or assets"
        )
    if Counter(VISUAL_CALLOUT.findall(tex)) != Counter(visuals.callouts) or Counter(
        match[1] for match in FRONT_CALLOUT.finditer(tex)
    ) != Counter(visuals.front_links):
        raise PublicationError("Native TeX did not preserve manuscript visual callouts")
    expected = {
        "fig": tuple(label for label, _ in visuals.figures),
        "tbl": visuals.tables,
    }
    observed: dict[str, list[str]] = {"fig": [], "tbl": []}
    destinations: dict[str, str | None] = dict.fromkeys(visuals.front_links)
    for line in auxiliary.splitlines():
        line = line.strip()
        if not line.startswith((r"\newlabel{fig:", r"\newlabel{tbl:")):
            continue
        compiled = _AUX.fullmatch(line)
        if compiled is None:
            raise PublicationError("Invalid compiled visual label or number")
        label, number, page, destination = compiled.groups()
        kind = label[:3]
        observed[kind].append(label)
        destination_kind = "figure." if kind == "fig" else "table."
        if (
            number != str(len(observed[kind]))
            or not destination.startswith(destination_kind)
            or destination in destinations
        ):
            raise PublicationError(
                "Compiled visuals need consecutive numbers and distinct destinations"
            )
        destinations[destination] = page
    if any(tuple(observed[kind]) != labels for kind, labels in expected.items()):
        raise PublicationError("Compiled auxiliary visual labels differ from source")
    return destinations


def _pdf_links(pages: Iterable[PageObject]) -> set[str]:
    targets: set[str] = set()
    for page in pages:
        annotations = page.get("/Annots")
        if annotations is None:
            continue
        entries = annotations.get_object()
        if not isinstance(entries, ArrayObject):
            raise PublicationError("Invalid PDF annotation list")
        for reference in entries:
            annotation = reference.get_object()
            if (
                not isinstance(annotation, DictionaryObject)
                or annotation.get("/Subtype") != "/Link"
            ):
                continue
            action = annotation.get("/A")
            action = action.get_object() if action is not None else None
            if isinstance(action, DictionaryObject) and action.get("/S") == "/GoTo":
                destination = action.get("/D")
            else:
                destination = annotation.get("/Dest")
            if isinstance(destination, str):
                targets.add(destination)
    return targets


def validate_rendered_visual_references(
    visuals: VisualReferences, tex: str, auxiliary: str, pdf: Path
) -> None:
    """Check numbering and verify actual clickable destinations in the delivered PDF."""
    expected = _compiled_targets(visuals, tex, auxiliary)
    reader = PdfReader(pdf, strict=True)
    destinations = reader.named_destinations
    linked = _pdf_links(reader.pages)
    for name, page in sorted(expected.items()):
        destination = destinations.get(name)
        if destination is None or name not in linked:
            raise PublicationError(
                f"Visual PDF destination is missing or unlinked: {name}"
            )
        index = reader.get_destination_page_number(destination)
        if index not in range(len(reader.pages)):
            raise PublicationError(
                f"Visual PDF destination has no physical page: {name}"
            )
        if page is not None:
            recorded_page = destinations.get(f"page.{page}")
            if (
                recorded_page is None
                or reader.get_destination_page_number(recorded_page) != index
            ):
                raise PublicationError(
                    f"Visual PDF destination is on the wrong page: {name}"
                )


def validate_rendered_contents(contents: str, pdf: Path) -> None:
    """Require the printed contents links to open the compiled section pages."""
    visible: dict[str, str] = {}
    hidden: set[str] = set()
    compact = False
    main_details = False
    for line in contents.splitlines():
        line = line.strip()
        if line == _COMPACT_CONTENTS:
            if compact:
                raise PublicationError("Duplicate supplement contents boundary")
            compact = True
        if (entry := _CONTENTS_ENTRY.fullmatch(line)) is None:
            continue
        level, page, target = entry.groups()
        if target in visible or target in hidden:
            raise PublicationError(f"Duplicate contents destination: {target}")
        if compact and level == "subsubsection":
            hidden.add(target)
        else:
            visible[target] = page
            main_details |= level == "subsubsection"
    if not compact or not main_details:
        raise PublicationError(
            "Compiled contents lacks main details or a supplement boundary"
        )

    reader = PdfReader(pdf, strict=True)
    destinations = reader.named_destinations
    pages: list[int] = []
    for target, page in visible.items():
        destination, printed_page = (
            destinations.get(target),
            destinations.get(f"page.{page}"),
        )
        if destination is None or printed_page is None:
            raise PublicationError(f"Contents entry lacks a page destination: {target}")
        index = reader.get_destination_page_number(destination)
        if index is None or index != reader.get_destination_page_number(printed_page):
            raise PublicationError(f"Contents entry points to the wrong page: {target}")
        pages.append(index)
    # Front matter such as the written abstract may sit between the graphical
    # concordances and the contents. The contents begins on the first later page
    # that links to a listed destination.
    first_front_page = 1 + len(CONCORDANCE_PAGES)
    first_contents_page = next(
        (
            index
            for index in range(first_front_page, len(reader.pages))
            if _pdf_links(reader.pages[index : index + 1]) & visible.keys()
        ),
        len(reader.pages),
    )
    body = [index for index in pages if index > first_contents_page]
    front = [index for index in pages if index <= first_contents_page]
    if (
        not body
        or any(not first_front_page <= index < first_contents_page for index in front)
        or not first_contents_page < min(body) < len(reader.pages)
    ):
        raise PublicationError("Contents does not precede the manuscript body")
    linked = _pdf_links(reader.pages[first_contents_page : min(body)])
    if missing := visible.keys() - linked:
        raise PublicationError(
            f"Contents entries are unlinked: {', '.join(sorted(missing))}"
        )
    if linked & hidden:
        raise PublicationError(
            "Compact contents includes third-level supplement entries"
        )
