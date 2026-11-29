import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import ClassVar, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    field_validator,
)
from pypdf import PdfReader

from .frontmatter import graphical_abstract_block
from .manuscript import ManuscriptValue
from .version_date import manuscript_date

COVER_HEIGHT_FRACTION: Final = 0.66
COVER_CAPTION: Final = (
    "The question is when inference within a lifetime and population change across "
    "generations agree. The cover shows the model loop from cues through belief, "
    "policy and action to reproduction and transmission, each classical setting "
    "with its badge and finding, the kinds of evidence, and what an empirical study "
    "must specify. Red marks physical processes and outcomes. Green marks retained "
    "census states. Blue marks agent inference and policy."
)


class PublicationError(ValueError):
    """A declared publication element is absent or inconsistent in rendered output."""

    reason: str

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class PublicationConfig(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)
    title: str = Field(min_length=1)
    subtitle: str = Field(min_length=1)
    author: str = Field(min_length=1)
    affiliations: tuple[str, ...] = Field(min_length=1)
    author_role: str = Field(min_length=1)
    funding_statement: str = Field(min_length=1)
    competing_interests_statement: str = Field(min_length=1)
    acknowledgments: str = Field(min_length=1)
    email: str = Field(pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    orcid: str = Field(pattern=r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$")
    author_source: str = Field(pattern=r"^https://")
    version_date: date
    doi: str = Field(pattern=r"^10\.\d{4,9}/\S+$")
    repository_url: str = Field(pattern=r"^https://github\.com/[\w.-]+/[\w.-]+$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    license: str = Field(min_length=1)
    margin_mm: int = Field(strict=True, ge=8, le=18)
    font_size: Literal["10pt", "11pt", "12pt"]

    @field_validator("orcid")
    @classmethod
    def valid_orcid(cls, value: str) -> str:
        total = 0
        compact = value.replace("-", "")
        for digit in compact[:-1]:
            total = (total + int(digit)) * 2
        check = (12 - total % 11) % 11
        if compact[-1] != ("X" if check == 10 else str(check)):
            raise ValueError("ORCID checksum is invalid")
        return value


def load_publication(root: Path) -> PublicationConfig:
    """Read the publication metadata; the date comes from the commit, not the file."""
    declared = TypeAdapter(dict[str, JsonValue]).validate_json(
        (root / "config/publication.json").read_text()
    )
    if "version_date" in declared:
        raise PublicationError(
            "config/publication.json must not declare a version_date; the "
            + "manuscript date is the committer date of the commit being built"
        )
    return PublicationConfig.model_validate(
        declared | {"version_date": manuscript_date(root).isoformat()}
    )


def tex_text(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in value)


def doi_url(config: PublicationConfig) -> str:
    """Resolver URL for the archive DOI."""
    return "https://doi.org/" + config.doi


def repository_display(config: PublicationConfig) -> str:
    """Repository address without the URL scheme, as shown on the cover."""
    return config.repository_url.removeprefix("https://")


def cover_colophon_tex(config: PublicationConfig) -> str:
    """Version, license, archive DOI link and repository, set under the cover image.

    The pinned template draws the DOI and author lines itself. This block reaches
    the page through the title-page end hook in the project header, so it is the
    configured text that the compiled cover shows beneath the graphical abstract.
    """
    doi = doi_url(config)
    return (
        "Version "
        + tex_text(config.version)
        + r"\enspace\textbar\enspace License "
        + tex_text(config.license)
        + r"\par\smallskip "
        + r"\href{"
        + doi
        + "}{"
        + tex_text(doi)
        + r"}\enspace\textbar\enspace \href{"
        + config.repository_url
        + "}{"
        + tex_text(repository_display(config))
        + "}"
    )


def publication_values(config: PublicationConfig) -> tuple[ManuscriptValue, ...]:
    author = tex_text(config.author)
    affiliation = ", ".join(tex_text(v) for v in config.affiliations)
    cover = (
        "```{=latex}\n"
        + r"\begin{titlepage}\centering\vspace*{3mm}"
        + "\n"
        + r"{\Huge\bfseries "
        + tex_text(config.title)
        + r"\par}\vspace{2mm}"
        + "\n"
        + r"{\Large "
        + tex_text(config.subtitle)
        + r"\par}\vspace{3mm}"
        + "\n"
        + r"{\large\bfseries "
        + author
        + r"\par}"
        + "\n"
        + r"{\footnotesize "
        + affiliation
        + r"\enspace\textbar\enspace \href{mailto:"
        + tex_text(config.email)
        + "}{"
        + tex_text(config.email)
        + r"}\enspace\textbar\enspace \href{https://orcid.org/"
        + config.orcid
        + "}{ORCID: "
        + config.orcid
        + r"}\par}"
        + "\n"
        + r"{\footnotesize "
        + config.version_date.isoformat()
        + r"\par}"
        + "\n"
        + r"{\footnotesize Version "
        + tex_text(config.version)
        + r"\enspace\textbar\enspace "
        + tex_text(config.license)
        + r"\enspace\textbar\enspace \href{"
        + doi_url(config)
        + "}{"
        + doi_url(config)
        + r"}\enspace\textbar\enspace \href{"
        + config.repository_url
        + "}{"
        + tex_text(repository_display(config))
        + r"}\par}\vspace{3mm}"
        + "\n"
        + rf"\includegraphics[width=\textwidth,height={COVER_HEIGHT_FRACTION:g}\textheight,keepaspectratio]"
        + r"{figures/graphical_abstract.pdf}\par\smallskip"
        + "\n"
        + r"{\footnotesize "
        + tex_text(COVER_CAPTION)
        + r"\par}\vfill"
        + "\n"
        + r"\end{titlepage}"
        + "\n```"
    )
    return (
        ManuscriptValue(
            "document.synthesis_break",
            "```{=latex}\n" + r"\clearpage" + "\n```",
            "src/synthesis/publication.py:synthesis_break",
        ),
        ManuscriptValue(
            "document.author_contributions",
            config.author + ": " + config.author_role,
            "config/publication.json:author_role",
        ),
        ManuscriptValue(
            "document.funding",
            config.funding_statement,
            "config/publication.json:funding_statement",
        ),
        ManuscriptValue(
            "document.competing_interests",
            config.competing_interests_statement,
            "config/publication.json:competing_interests_statement",
        ),
        ManuscriptValue(
            "document.acknowledgments",
            config.acknowledgments,
            "config/publication.json:acknowledgments",
        ),
        ManuscriptValue(
            "document.cover",
            cover,
            "config/publication.json; figures/graphical_abstract.pdf",
        ),
        ManuscriptValue(
            "document.graphical_abstracts",
            graphical_abstract_block(),
            "src/synthesis/frontmatter.py:graphical_abstract_block",
        ),
        ManuscriptValue(
            "document.contents",
            "```{=latex}\n"
            + r"\providecommand{\fepTableOfContents}{\tableofcontents}\fepTableOfContents\clearpage"
            + "\n```",
            "src/synthesis/publication.py:contents",
        ),
        ManuscriptValue(
            "document.supplement",
            "```{=latex}\n"
            + r"\clearpage\fepBeginSupplementContents\appendix\setcounter{equation}{0}\renewcommand{\theequation}{S\arabic{equation}}\renewcommand{\theHequation}{S\arabic{equation}}"
            + "\n```",
            "src/synthesis/publication.py:supplement",
        ),
        ManuscriptValue("publication.doi", config.doi, "config/publication.json:doi"),
        ManuscriptValue(
            "publication.doi_url", doi_url(config), "config/publication.json:doi"
        ),
        ManuscriptValue(
            "publication.repository_url",
            config.repository_url,
            "config/publication.json:repository_url",
        ),
        ManuscriptValue(
            "publication.version", config.version, "config/publication.json:version"
        ),
        ManuscriptValue(
            "publication.license", config.license, "config/publication.json:license"
        ),
        ManuscriptValue(
            "document.margin",
            str(config.margin_mm),
            "config/publication.json:margin_mm",
        ),
    )


def validate_equation_labels(content: str) -> None:
    """Require one stable label per automatic display, with no manual numbering."""
    content = _active_tex(content)
    if re.search(
        r"(?<!\\)(?:\$\$|\\\[|\\\])|\\(?:tag\*?|notag|nonumber|eqno|leqno)\b", content
    ):
        raise PublicationError(
            "Displays must use automatic numbered equation environments"
        )
    if re.search(
        r"\\(?:begin|end)\s*\{\s*(?:equation\*|displaymath|align\*?|alignat\*?|flalign\*?|gather\*?|multline\*?|eqnarray\*?)\s*\}",
        content,
    ):
        raise PublicationError(
            "Displays must use automatic numbered equation environments"
        )
    labels = [
        match.group(1)
        for match in re.finditer(r"\\label\{eq:([a-z][a-zA-Z0-9_.]*)\}", content)
    ]
    if len(labels) != len(set(labels)):
        raise PublicationError("Duplicate automatic equation label")
    references = [
        match.group(1)
        for match in re.finditer(r"\\eqref\{eq:([a-zA-Z0-9_.]+)\}", content)
    ]
    if set(references) - set(labels):
        raise PublicationError("Equation reference has no numbered definition")
    blocks = [
        match.group(1)
        for match in re.finditer(
            r"\\begin\{equation\}(.*?)\\end\{equation\}", content, re.DOTALL
        )
    ]
    if len(re.findall(r"\\(?:begin|end)\s*\{\s*equation\s*\}", content)) != 2 * len(
        blocks
    ):
        raise PublicationError(
            "Numbered equation environments are unbalanced or nested"
        )
    if len(blocks) != len(labels) or any(
        len(re.findall(r"\\label\{eq:[^}]+\}", block)) != 1 for block in blocks
    ):
        raise PublicationError(
            "Every displayed equation needs a unique registered label inside it"
        )
    if any(not re.sub(r"\\label\{eq:[^}]+\}", "", block).strip() for block in blocks):
        raise PublicationError("A numbered equation has no mathematical content")


def validate_equation_anchors(content: str, auxiliary: str) -> None:
    """Match real compiler numbers and distinct destinations to source definitions."""
    validate_equation_labels(content)
    expected = [
        match.group(1)
        for match in re.finditer(
            r"\\label\{eq:([a-zA-Z0-9_.]+)\}", _active_tex(content)
        )
    ]
    compiled: dict[str, str] = {}
    numbers: list[str] = []
    for line in _active_tex(auxiliary).splitlines():
        line = line.strip()
        if not line.startswith(r"\newlabel{eq:"):
            continue
        match = re.fullmatch(
            r"\\newlabel\{eq:([^}]+)\}\{\{([^{}]*)\}\{([^{}]+)\}\{.*\}\{(equation\.[^{}]+)\}\{\}\}",
            line,
        )
        if (
            match is None
            or match[1] in compiled
            or re.fullmatch(r"(?:[A-Za-z]\.?)?[1-9][0-9]*(?:\.[0-9]+)*", match[2])
            is None
        ):
            raise PublicationError("Invalid compiled equation label or number")
        compiled[match[1]] = match[4]
        numbers.append(match[2])
    if tuple(compiled) != tuple(expected):
        raise PublicationError(
            "Compiled equation labels differ from registered definitions"
        )
    if len(set(compiled.values())) != len(compiled):
        raise PublicationError(
            "Numbered equations have duplicate hyperlink destinations"
        )
    if len(set(numbers)) != len(numbers):
        raise PublicationError("Numbered equations have duplicate displayed numbers")


def _active_tex(content: str) -> str:
    """Remove TeX comments, preserving escaped percent characters and newlines."""
    return re.sub(r"(?m)(^|[^\\])((?:\\\\)*)%[^\n]*", r"\1\2", content)


@dataclass(frozen=True, slots=True)
class CoverAssets:
    """Physical TeX directory and expected generated graphical abstract."""

    tex_directory: Path
    graphical_abstract: Path


def _escaped(text: str, index: int) -> bool:
    """Whether the character at ``index`` follows an odd run of backslashes."""
    run = 0
    while index - run > 0 and text[index - run - 1] == "\\":
        run += 1
    return run % 2 == 1


def balanced_group_end(text: str, begin: int) -> int | None:
    """Index of the brace closing a group whose body starts at ``begin``.

    A brace is literal only after an odd run of backslashes. After an even run, such
    as the line break ``\\\\`` before a group, it opens or closes a group.
    """
    depth = 1
    for index in range(begin, len(text)):
        char = text[index]
        if char not in "{}" or _escaped(text, index):
            continue
        depth += 1 if char == "{" else -1
        if depth == 0:
            return index
    return None


def macro_body(preamble: str, name: str) -> str | None:
    """Body of the last ``\\def`` of a macro in the preamble, with balanced braces."""
    marker = "\\def\\" + name + "{"
    start = preamble.rfind(marker)
    if start < 0:
        return None
    begin = start + len(marker)
    end = balanced_group_end(preamble, begin)
    return None if end is None else preamble[begin:end]


def hook_bodies(preamble: str, hook: str) -> tuple[str, ...]:
    """Bodies of every ``\\AddToHook`` for one hook name, with balanced braces."""
    marker = "\\AddToHook{" + hook + "}{"
    bodies: list[str] = []
    start = preamble.find(marker)
    while start >= 0:
        begin = start + len(marker)
        end = balanced_group_end(preamble, begin)
        if end is None:
            raise PublicationError("A title-page hook has unbalanced braces")
        bodies.append(preamble[begin:end])
        start = preamble.find(marker, end)
    return tuple(bodies)


COLOPHON_MACRO: Final = "fepCoverColophonText"
TITLEPAGE_END_HOOK: Final = "env/titlepage/end"
_MACRO_USE: Final = re.compile(r"\\" + COLOPHON_MACRO + r"(?![A-Za-z])")
_MACRO_TEST: Final = re.compile(r"\\ifx\s*" + _MACRO_USE.pattern)
_MACRO_DEFINITION: Final = re.compile(
    r"\\(?:(?:re)?newcommand\*?\s*\{?\s*\\"
    + COLOPHON_MACRO
    + r"(?![A-Za-z])|(?:[gex]?def|let)\s*\\"
    + COLOPHON_MACRO
    + r"(?![A-Za-z]))"
)


def _validate_colophon_expansion(
    preamble: str, titlepage: str, hook_texts: tuple[str, ...]
) -> None:
    """Require that the compiled title page sets the colophon exactly once.

    TeX expands the macro when the title-page environment ends, so the compiled
    source shows one hook that uses it once, no use inside the page itself, and a
    last definition that is the filled ``\\def`` rather than a later override.
    """
    if len(_MACRO_USE.findall(titlepage)) != 0:
        raise PublicationError(
            "Rendered cover sets the colophon inside the title page as well as "
            + "in its end hook"
        )
    uses = [
        len(_MACRO_USE.findall(text)) - len(_MACRO_TEST.findall(text))
        for text in hook_texts
    ]
    if sum(uses) != 1 or sum(1 for count in uses if count) != 1:
        raise PublicationError(
            "Rendered cover never sets the colophon under the graphical abstract "
            + "exactly once"
        )
    marker = "\\def\\" + COLOPHON_MACRO + "{"
    last_definition = max(
        (match.start() for match in _MACRO_DEFINITION.finditer(preamble)), default=-1
    )
    if last_definition < 0 or last_definition != preamble.rfind(marker):
        raise PublicationError(
            "Rendered cover redefines the colophon after its filled definition"
        )


def _validate_cover_colophon(
    config: PublicationConfig, preamble: str, titlepage: str
) -> None:
    """Require the version, license, DOI link and repository the cover shows.

    The template draws only the title block and the image. The remaining cover lines
    are our own macro, set by the title-page end hook, so the compiled preamble is the
    place where they are visible to the check.
    """
    colophon = macro_body(preamble, COLOPHON_MACRO)
    if colophon is None:
        raise PublicationError("Rendered cover defines no colophon text")
    flat = " ".join(colophon.split())
    doi = doi_url(config)
    required = (
        "Version " + tex_text(config.version),
        tex_text(config.license),
        r"\href{" + doi + "}{" + tex_text(doi) + "}",
        r"\href{"
        + config.repository_url
        + "}{"
        + tex_text(repository_display(config))
        + "}",
    )
    missing = [item for item in required if item not in flat]
    if missing:
        raise PublicationError(
            "Rendered cover colophon is missing version, license, DOI link or "
            + "repository"
        )
    hooks = hook_bodies(preamble, TITLEPAGE_END_HOOK)
    if not any(_MACRO_USE.search(text) for text in hooks):
        raise PublicationError(
            "Rendered cover never sets the colophon under the graphical abstract"
        )
    _validate_colophon_expansion(preamble, titlepage, hooks)


def validate_cover_pdf_text(config: PublicationConfig, pdf: Path) -> None:
    """Require version, license, DOI and repository in the text of page one.

    The template draws the DOI itself, so the version, license and repository
    display prove that the colophon hook fired. Whitespace is dropped before the
    comparison because the compiler may break a long address across lines.
    """
    reader = PdfReader(pdf, strict=True)
    if not reader.pages:
        raise PublicationError("Compiled manuscript has no first page")
    text = "".join(reader.pages[0].extract_text().split())
    required = {
        "version": "Version" + config.version,
        "license": config.license,
        "DOI": config.doi,
        "repository": repository_display(config),
    }
    missing = [
        name for name, value in required.items() if "".join(value.split()) not in text
    ]
    if missing:
        raise PublicationError(
            "Compiled cover page lacks its " + ", ".join(missing) + " text"
        )


def validate_publication_cover(
    config: PublicationConfig, rendered_tex: str, assets: CoverAssets
) -> None:
    """Require the configured author cover and its actual PDF image in native TeX."""
    source = _active_tex(rendered_tex)
    covers = [
        match.group(1)
        for match in re.finditer(
            r"\\begin\{titlepage\}(.*?)\\end\{titlepage\}", source, re.DOTALL
        )
    ]
    if (
        len(covers) != 1
        or source.count(r"\begin{titlepage}") != 1
        or source.count(r"\end{titlepage}") != 1
    ):
        raise PublicationError(
            "Publication requires exactly one complete graphical title page"
        )
    _validate_cover_colophon(config, source.split(r"\begin{document}", 1)[0], covers[0])
    cover = " ".join(covers[0].split())
    expected = (
        config.title,
        config.subtitle,
        config.author,
        config.email,
        config.orcid,
        config.doi,
        *config.affiliations,
    )
    if any(" ".join(tex_text(value).split()) not in cover for value in expected):
        raise PublicationError(
            "Rendered cover is missing declared author or publication metadata"
        )
    if "https://orcid.org/" + config.orcid not in cover:
        raise PublicationError("Rendered cover is missing its complete ORCID link")
    if r"\href{" + doi_url(config) + "}" not in cover:
        raise PublicationError("Rendered cover is missing its archive DOI link")
    dates = [
        match.group(1)
        for match in re.finditer(
            r"\\date\{([^{}]*)\}", source.split(r"\begin{document}", 1)[0]
        )
    ]
    if config.version_date.isoformat() not in cover and not (
        r"\@date" in cover
        and dates
        and dates[-1].strip() == config.version_date.isoformat()
    ):
        raise PublicationError(
            "Rendered cover is missing the configured publication date"
        )
    paths = [
        match.group(1) or match.group(2)
        for match in re.finditer(
            r"\\includegraphics(?:\[.*?\])?\{(?:\\detokenize\{([^{}]+)\}|([^{}]+))\}",
            covers[0],
            re.DOTALL,
        )
    ]
    graphical = assets.graphical_abstract.resolve()
    if (
        sum((assets.tex_directory / path).resolve() == graphical for path in paths) != 1
        or not graphical.is_file()
    ):
        raise PublicationError(
            "Rendered cover is missing the expected graphical abstract PDF"
        )
    with graphical.open("rb") as stream:
        if not stream.read(8).startswith(b"%PDF-"):
            raise PublicationError("Graphical abstract is not a generated PDF")
