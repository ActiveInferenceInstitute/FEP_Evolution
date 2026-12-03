import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from synthesis.publication import (
    CoverAssets,
    PublicationConfig,
    PublicationError,
    cover_colophon_tex,
    hook_bodies,
    load_publication,
    macro_body,
    publication_values,
    tex_text,
    validate_cover_pdf_text,
    validate_equation_anchors,
    validate_equation_labels,
    validate_publication_cover,
)
from synthesis.version_date import manuscript_date


def test_cover_has_full_verified_author_block_and_source_graphic():
    config = load_publication(Path(__file__).resolve().parents[1])
    values = {v.key: v for v in publication_values(config)}
    cover = values["document.cover"].rendered
    for value in [config.author, config.email, config.orcid, *config.affiliations]:
        assert value in cover
    assert "figures/graphical_abstract.pdf" in cover
    assert values["document.margin"].rendered == "8"
    alternate = config.model_copy(update={"margin_mm": 14})
    alternative_values = {v.key: v for v in publication_values(alternate)}
    assert alternative_values["document.margin"].rendered == "14"
    assert all(v.source for v in values.values())


@pytest.mark.parametrize(
    "update",
    [
        {"orcid": "0000-0001-6232-9097"},
        {"margin_mm": 0},
        {"email": "invalid"},
        {"margin_mm": True},
        {"font_size": "8pt"},
        {"author_source": "file:///private"},
        {"doi": "zenodo.1"},
        {"repository_url": "http://example.org/a/b"},
        {"version": "1.0"},
    ],
)
def test_invalid_publication_metadata_rejected(update):
    data = load_publication(Path(__file__).resolve().parents[1]).model_dump(mode="json")
    with pytest.raises(ValidationError):
        PublicationConfig.model_validate(data | update)


def test_tex_metadata_is_escaped():
    assert tex_text("&_") == r"\&\_"
    assert tex_text("\\") == r"\textbackslash{}"


@pytest.mark.parametrize(
    "text",
    [
        r"\begin{equation}a\end{equation}",
        r"\eqref{eq:absent}",
        r"\label{eq:a}\label{eq:a}",
    ],
)
def test_unlabeled_duplicate_and_missing_equations_rejected(text):
    with pytest.raises(ValueError):
        validate_equation_labels(text)


def test_numbered_equation_references_are_checked():
    validate_equation_labels(
        r"\begin{equation}\label{eq:a}a=b\end{equation}\eqref{eq:a}"
    )


def test_supplemental_equations_require_distinct_compiled_hyperlinks():
    content = (
        r"\begin{equation}\label{eq:growth}a=b\end{equation}"
        + r"\begin{equation}\label{eq:bayes}c=d\end{equation}"
    )
    auxiliary = (
        r"\newlabel{eq:growth}{{1}{5}{Growth}{equation.1}{}}"
        + "\n"
        + r"\newlabel{eq:bayes}{{S1}{31}{Bayes}{equation.1}{}}"
    )
    with pytest.raises(ValueError, match="duplicate hyperlink"):
        validate_equation_anchors(content, auxiliary)
    validate_equation_anchors(
        content, auxiliary.replace("{Bayes}{equation.1}", "{Bayes}{equation.S1}")
    )


@pytest.mark.parametrize(
    "auxiliary",
    [
        "",
        r"\newlabel{eq:a}{{1}{1}{Title}{wrong.1}{}}",
        r"\newlabel{eq:a}{{1}{1}{Title}{equation.1}{}}"
        + "\n"
        + r"\newlabel{eq:a}{{1}{1}{Title}{equation.1}{}}",
    ],
)
def test_missing_malformed_and_duplicated_compiled_labels_fail(auxiliary):
    with pytest.raises(ValueError):
        validate_equation_anchors(
            r"\begin{equation}\label{eq:a}a=b\end{equation}", auxiliary
        )


@pytest.mark.parametrize(
    "content",
    [
        r"\label{eq:outside}\begin{equation}a=b\end{equation}",
        r"\begin{equation}\label{eq:a}\label{eq:b}a=b\end{equation}\begin{equation}c=d\end{equation}",
        r"$$a=b$$",
        r"\[a=b\]",
        r"\begin{equation*}a=b\end{equation*}",
        r"\begin{align}a&=b\end{align}",
        r"\begin {equation}a=b\end {equation}",
        r"\begin{equation}\label{eq:a}a=b\tag{7}\end{equation}",
        r"\begin{equation}\label{eq:a}a=b\nonumber\end{equation}",
        r"\begin{equation}\label{eq:a}\end{equation}",
        r"\end{equation}",
        r"\begin{equation}\begin{equation}\label{eq:a}a=b\end{equation}\end{equation}",
        "\\begin{equation}a=b % \\label{eq:commented}\n\\end{equation}",
    ],
)
def test_displays_cannot_bypass_registered_automatic_numbering(content):
    with pytest.raises(ValueError):
        validate_equation_labels(content)


def test_one_number_can_cover_an_aligned_derivation_with_escaped_percent():
    content = r"\begin{equation}\label{eq:rate}\begin{aligned}a&=b\\c&=5\%\end{aligned}\end{equation}\eqref{eq:rate}"
    validate_equation_labels(content)
    validate_equation_anchors(
        content,
        r"\newlabel{eq:rate}{{1}{6}{A \texorpdfstring{$x$}{x} derivation}{equation.1}{}}",
    )


@pytest.mark.parametrize("number", ["", "0", "??", "manual", r"\theequation"])
def test_compiled_equation_must_have_an_actual_display_number(number):
    content = r"\begin{equation}\label{eq:a}a=b\end{equation}"
    auxiliary = r"\newlabel{eq:a}{{" + number + r"}{6}{Derivation}{equation.1}{}}"
    with pytest.raises(ValueError, match="number"):
        validate_equation_anchors(content, auxiliary)


def test_unique_destinations_cannot_hide_duplicate_displayed_numbers():
    content = r"\begin{equation}\label{eq:a}a=b\end{equation}\begin{equation}\label{eq:b}c=d\end{equation}"
    auxiliary = (
        r"\newlabel{eq:a}{{1}{6}{First}{equation.1}{}}"
        + "\n"
        + r"\newlabel{eq:b}{{1}{7}{Second}{equation.2}{}}"
    )
    with pytest.raises(ValueError, match="duplicate displayed numbers"):
        validate_equation_anchors(content, auxiliary)


HOOK = (
    "\\AddToHook{env/titlepage/end}{%\n"
    + "  \\ifx\\fepCoverColophonText\\empty\\else\\fepCoverColophonText\\fi\n}\n"
)


@pytest.fixture
def native_cover(tmp_path):
    config = load_publication(Path(__file__).resolve().parents[1])
    directory = tmp_path / "pdf"
    directory.mkdir()
    graphic = tmp_path / "figures/graphical_abstract.pdf"
    graphic.parent.mkdir()
    graphic.write_bytes(b"%PDF-1.7\n%%EOF\n")
    cover = (
        "\\newcommand{\\fepCoverColophonText}{}\n"
        + "\\def\\fepCoverColophonText{"
        + cover_colophon_tex(config)
        + "}\n"
        + HOOK
        + "\\date{"
        + config.version_date.isoformat()
        + "}\n\\begin{document}\n\\begin{titlepage}\n"
        + config.title
        + "\\par\n"
        + config.subtitle
        + "\\par\n"
        + config.author
        + "\\par\n"
        + "; ".join(config.affiliations)
        + "\\par\n\\texttt{"
        + config.email
        + "}\n"
        + "\\href{https://orcid.org/"
        + config.orcid
        + "}{ORCID: "
        + config.orcid
        + "}\n"
        + r"{\@date\par}"
        + "\n"
        + "DOI: \\href{https://doi.org/"
        + config.doi
        + "}{"
        + config.doi
        + "}\n"
        + r"\includegraphics[width=0.8\textwidth,alt={Declared model and reproduction}]{\detokenize{../figures/graphical_abstract.pdf}}"
        + "\n\\end{titlepage}\n\\end{document}"
    )
    return config, cover, CoverAssets(directory, graphic)


def test_native_cover_accepts_author_block_date_macro_and_exact_graphic(native_cover):
    config, cover, assets = native_cover
    validate_publication_cover(config, cover, assets)


@pytest.mark.parametrize("field", ["title", "subtitle", "author", "email", "orcid"])
def test_native_cover_cannot_omit_declared_metadata(native_cover, field):
    config, cover, assets = native_cover
    value = getattr(config, field)
    with pytest.raises(ValueError):
        validate_publication_cover(config, cover.replace(value, ""), assets)


def test_native_cover_requires_visible_affiliation(native_cover):
    config, cover, assets = native_cover
    with pytest.raises(ValueError):
        validate_publication_cover(
            config, cover.replace(config.affiliations[0], ""), assets
        )


def test_native_cover_accepts_tex_escaped_literal_metadata(native_cover):
    config, cover, assets = native_cover
    changed = config.model_copy(
        update={"title": "Inference & Inheritance", "affiliations": ("Institute_One",)}
    )
    escaped = cover.replace(config.title, r"Inference \& Inheritance").replace(
        config.affiliations[0], r"Institute\_One"
    )
    validate_publication_cover(changed, escaped, assets)


def test_cover_requires_the_declared_orcid_link_even_with_visible_identifier(
    native_cover,
):
    config, cover, assets = native_cover
    with pytest.raises(ValueError, match="ORCID link"):
        validate_publication_cover(
            config,
            cover.replace("https://orcid.org/", "https://example.invalid/"),
            assets,
        )


def test_cover_date_macro_must_resolve_to_the_configured_version(native_cover):
    config, cover, assets = native_cover
    with pytest.raises(ValueError, match="date"):
        validate_publication_cover(
            config, cover.replace(config.version_date.isoformat(), "1999-01-01"), assets
        )


def test_cover_cannot_rely_on_an_image_elsewhere_in_the_document(native_cover):
    config, cover, assets = native_cover
    reference = r"\includegraphics[width=0.8\textwidth,alt={Declared model and reproduction}]{\detokenize{../figures/graphical_abstract.pdf}}"
    misplaced = cover.replace(reference, "").replace(
        r"\end{titlepage}", r"\end{titlepage}" + reference
    )
    with pytest.raises(ValueError, match="graphical abstract"):
        validate_publication_cover(config, misplaced, assets)


def test_cover_cannot_accept_a_missing_generated_graphic(native_cover):
    config, cover, assets = native_cover
    assets.graphical_abstract.unlink()
    with pytest.raises(ValueError, match="graphical abstract"):
        validate_publication_cover(config, cover, assets)


def test_cover_cannot_accept_a_nonpdf_graphic(native_cover):
    config, cover, assets = native_cover
    assets.graphical_abstract.write_bytes(b"not a PDF")
    with pytest.raises(ValueError, match="generated PDF"):
        validate_publication_cover(config, cover, assets)


def test_cover_shows_doi_repository_version_and_license():
    config = load_publication(Path(__file__).resolve().parents[1])
    values = {v.key: v.rendered for v in publication_values(config)}
    cover = values["document.cover"]
    assert "https://doi.org/" + config.doi in cover
    assert config.repository_url in cover
    assert config.version in cover
    assert config.license in cover
    assert values["publication.doi"] == config.doi
    assert values["publication.doi_url"] == "https://doi.org/" + config.doi
    assert values["publication.repository_url"] == config.repository_url


def test_cover_requires_the_archive_doi_link(native_cover):
    config, cover, assets = native_cover
    target = "https://doi.org/" + config.doi
    broken = cover.replace("\\href{" + target + "}", "\\href{https://example.invalid/}")
    broken = broken.replace("\\end{titlepage}", config.doi + "\\end{titlepage}")
    with pytest.raises(ValueError, match="DOI link"):
        validate_publication_cover(config, broken, assets)


@pytest.mark.parametrize("field", ["version", "license"])
def test_cover_colophon_requires_version_and_license(native_cover, field):
    config, cover, assets = native_cover
    value = tex_text(getattr(config, field))
    head, tail = cover.split(r"\begin{document}", 1)
    with pytest.raises(ValueError, match="colophon"):
        validate_publication_cover(
            config, head.replace(value, "x") + r"\begin{document}" + tail, assets
        )


def test_cover_colophon_requires_the_repository_address(native_cover):
    config, cover, assets = native_cover
    display = tex_text(config.repository_url.removeprefix("https://"))
    with pytest.raises(ValueError, match="colophon"):
        validate_publication_cover(config, cover.replace(display, "elsewhere"), assets)


def test_cover_colophon_requires_the_doi_link_in_the_colophon(native_cover):
    config, cover, assets = native_cover
    head, tail = cover.split(r"\begin{document}", 1)
    broken = head.replace("\\href{https://doi.org/", "\\href{https://example.invalid/")
    with pytest.raises(ValueError, match="colophon"):
        validate_publication_cover(config, broken + r"\begin{document}" + tail, assets)


def test_cover_colophon_must_be_set_by_the_titlepage_hook(native_cover):
    config, cover, assets = native_cover
    with pytest.raises(ValueError, match="never sets the colophon"):
        validate_publication_cover(config, cover.replace(HOOK, ""), assets)


def test_cover_without_any_colophon_definition_is_rejected(native_cover):
    config, cover, assets = native_cover
    stripped = cover.replace(
        "\\def\\fepCoverColophonText{" + cover_colophon_tex(config) + "}\n", ""
    )
    with pytest.raises(ValueError, match="no colophon"):
        validate_publication_cover(config, stripped, assets)


def test_colophon_text_shows_visible_doi_url_version_license_and_repository():
    config = load_publication(Path(__file__).resolve().parents[1])
    colophon = cover_colophon_tex(config)
    assert "}{https://doi.org/" + config.doi + "}" in colophon
    assert "Version " + config.version in colophon
    assert config.license in colophon
    assert tex_text(config.repository_url.removeprefix("https://")) in colophon


def test_author_statements_are_injected_from_the_publication_record():
    root = Path(__file__).resolve().parents[1]
    config = load_publication(root)
    values = {v.key: v.rendered for v in publication_values(config)}
    assert values["document.funding"] == "This work received no funding."
    assert (
        values["document.competing_interests"]
        == "The author declares no competing interests."
    )
    for name in (
        "Karl Friston",
        "Chris Fields",
        "John Campbell",
        "Alexandra Mikhailova",
    ):
        assert name in values["document.acknowledgments"]
    assert "Active Inference Institute" in values["document.acknowledgments"]
    body = (root / "docs/manuscript/sections/06_conclusion.md").read_text()
    for heading, token in (
        ("## Funding {.unnumbered}", "{{document.funding}}"),
        ("## Competing interests {.unnumbered}", "{{document.competing_interests}}"),
        ("## Acknowledgments {.unnumbered}", "{{document.acknowledgments}}"),
    ):
        assert heading + "\n\n" + token + "\n" in body


def test_cover_links_keep_the_document_link_colour() -> None:
    header = (
        Path(__file__).resolve().parents[1] / "scripts/manuscript_header.tex"
    ).read_text()
    cover_hooks = header[header.index(r"\AddToHook{env/titlepage/begin}") :]
    assert "allcolors=black" not in cover_hooks
    assert "linkcolor=black" not in cover_hooks
    assert "urlcolor=black" not in cover_hooks


HYPERREF_COLOR_KEYS = (
    "allcolors",
    "anchorcolor",
    "citecolor",
    "filecolor",
    "linkcolor",
    "menucolor",
    "runcolor",
    "urlcolor",
)
"""Every color key hyperref defines for links; filecolor, menucolor and runcolor
cover local-file, menu and launch links, and anchorcolor the anchors."""


def test_every_hyperref_color_class_is_the_cover_red() -> None:
    header = (
        Path(__file__).resolve().parents[1] / "scripts/manuscript_header.tex"
    ).read_text()
    assignments = re.findall(r"\b(\w*colors?)=([\w#]+)", header)
    declared = {key for key, _ in assignments}
    # Every class is declared, none is left to the template or to a default.
    assert set(HYPERREF_COLOR_KEYS) <= declared
    # Any color key assigned anywhere in the header, including the contents
    # entries, is the same red; a named hierarchy color would fail here.
    assert {value for key, value in assignments} == {"red"}
    assert not re.search(r"\\color\{fepContents", header)
    assert not re.search(r"\\definecolor\{fepContents", header)
    assert "colorlinks=true" in header


def test_contents_entries_keep_the_link_color_of_the_document() -> None:
    header = (
        Path(__file__).resolve().parents[1] / "scripts/manuscript_header.tex"
    ).read_text()
    entries = header[header.index(r"\newcommand{\fepPartContentsLine}") :]
    entries = entries[: entries.index(r"\let\fepClassTableOfContents")]
    assert entries.count(r"\@dottedtocline") == 3
    assert not re.search(r"\\hypersetup|\\color", entries)


def test_acknowledgements_are_the_last_statement_before_the_references() -> None:
    root = Path(__file__).resolve().parents[1]
    body = (root / "docs/manuscript/sections/06_conclusion.md").read_text()
    statements = [
        "## Author contributions {.unnumbered}",
        "## Funding {.unnumbered}",
        "## Competing interests {.unnumbered}",
        "## Code and data availability {.unnumbered}",
        "## Acknowledgments {.unnumbered}",
    ]
    positions = [body.index(heading) for heading in statements]
    assert positions == sorted(positions)
    headings = [line for line in body.splitlines() if line.startswith("#")]
    assert headings[-1] == statements[-1]
    assert body.rstrip().endswith("{{document.acknowledgments}}")
    order = json.loads((root / "config/manuscript_order.json").read_text())["sections"]
    assert order[order.index("06_conclusion.md") + 1] == "09_references.md"


@pytest.mark.parametrize(
    "field",
    ["funding_statement", "competing_interests_statement", "acknowledgments"],
)
def test_author_statements_cannot_be_blank(field):
    data = load_publication(Path(__file__).resolve().parents[1]).model_dump(mode="json")
    with pytest.raises(ValidationError):
        PublicationConfig.model_validate(data | {field: ""})


def test_template_cover_receives_the_archive_doi(tmp_path):
    source = Path(__file__).resolve().parents[1] / "src/synthesis/template_rendering.py"
    assert '"publication": {"doi": publication.doi}' in source.read_text()


ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
DATE_FIELD = re.compile(r"(?im)^\s*\"?[\w-]*date[\w-]*\"?\s*:")


@pytest.mark.parametrize(
    "name", ["config/publication.json", "CITATION.cff", ".zenodo.json"]
)
def test_no_hand_set_date_remains_in_a_static_metadata_file(name: str) -> None:
    text = (Path(__file__).resolve().parents[1] / name).read_text()
    # Neither a date-named field nor any ISO date value: the date is the
    # commit's, and a static file cannot hold the date of its own commit.
    assert not DATE_FIELD.search(text)
    assert not ISO_DATE.search(text)


def test_publication_file_cannot_reintroduce_a_hand_set_date(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "config").mkdir()
    declared = json.loads((root / "config/publication.json").read_text())
    (tmp_path / "config/publication.json").write_text(
        json.dumps(declared | {"version_date": "1999-01-01"})
    )
    with pytest.raises(PublicationError, match="must not declare"):
        load_publication(tmp_path)


def test_publication_date_is_the_commit_date_of_the_checkout() -> None:
    root = Path(__file__).resolve().parents[1]
    assert load_publication(root).version_date == manuscript_date(root)


def test_release_metadata_files_agree_on_identity():
    root = Path(__file__).resolve().parents[1]
    config = load_publication(root)
    cff = (root / "CITATION.cff").read_text()
    zenodo = json.loads((root / ".zenodo.json").read_text())
    full_title = config.title + ": " + config.subtitle
    assert f"doi: {config.doi}\n" in cff
    assert f"version: {config.version}\n" in cff
    assert f'title: "{full_title}"' in cff
    assert zenodo["title"] == full_title
    assert zenodo["version"] == config.version
    assert zenodo["license"] == config.license
    assert f"license: {config.license}\n" in cff
    assert zenodo["creators"][0]["orcid"] == config.orcid
    assert zenodo["creators"][0]["affiliation"] == config.affiliations[0]
    assert zenodo["upload_type"] == "publication"
    assert zenodo["publication_type"] == "book"
    # The monograph is the preferred citation, as a book with the same identity
    block = cff.split("preferred-citation:\n", 1)[1].split("\nkeywords:", 1)[0]
    assert "  type: book\n" in block
    assert f'  title: "{full_title}"\n' in block
    assert f"  doi: {config.doi}\n" in block
    assert f"  version: {config.version}\n" in block
    assert f"  license: {config.license}\n" in block
    assert "family-names: Friedman\n" in block
    assert f'orcid: "https://orcid.org/{config.orcid}"' in block
    relations = {
        (r["identifier"], r["relation"]) for r in zenodo["related_identifiers"]
    }
    assert (config.repository_url, "isSupplementedBy") in relations
    assert ("10.5281/zenodo.15104572", "cites") in relations
    # Signposting runs in each direction: the archive metadata names the
    # repository, and the repository's citation file and README name the DOI.
    doi_url = "https://doi.org/" + config.doi
    readme = (root / "README.md").read_text()
    assert f'url: "{doi_url}"\n' in cff
    assert f'repository-code: "{config.repository_url}"\n' in cff
    assert f'  repository-code: "{config.repository_url}"\n' in block
    assert doi_url in readme
    assert config.repository_url in readme
    assert f"zenodo.org/badge/DOI/{config.doi}.svg" in readme


def test_macro_body_treats_a_brace_after_an_escaped_backslash_as_a_group():
    assert macro_body(r"\def\m{x\\{y}z}", "m") == r"x\\{y}z"
    assert macro_body(r"\def\m{a\{b}", "m") == r"a\{b"
    assert macro_body(r"\def\m{a\\\{b}", "m") == r"a\\\{b"
    assert macro_body(r"\def\m{open{", "m") is None
    assert macro_body(r"\def\n{x}", "m") is None


def test_hook_bodies_keep_nested_groups_and_every_definition():
    text = (
        "\\AddToHook{env/titlepage/end}{%\n a{b}\\\\{c} \n}\n"
        + "\\AddToHook{env/titlepage/end}{second}"
        + "\\AddToHook{env/titlepage/begin}{other}"
    )
    assert hook_bodies(text, "env/titlepage/end") == ("%\n a{b}\\\\{c} \n", "second")
    with pytest.raises(PublicationError, match="unbalanced"):
        hook_bodies("\\AddToHook{env/titlepage/end}{open", "env/titlepage/end")


def test_colophon_expands_exactly_once_in_the_compiled_cover(native_cover):
    config, cover, assets = native_cover
    (hook,) = hook_bodies(cover, "env/titlepage/end")
    assert hook.count("\\fepCoverColophonText") == 2
    validate_publication_cover(config, cover, assets)


def test_colophon_cannot_be_set_twice_by_the_hook(native_cover):
    config, cover, assets = native_cover
    doubled = cover.replace(
        HOOK, HOOK.replace("\\fi\n}", "\\fi\\fepCoverColophonText\n}")
    )
    assert doubled != cover
    with pytest.raises(ValueError, match="exactly once"):
        validate_publication_cover(config, doubled, assets)


def test_colophon_cannot_be_set_by_two_hooks(native_cover):
    config, cover, assets = native_cover
    with pytest.raises(ValueError, match="exactly once"):
        validate_publication_cover(config, cover.replace(HOOK, HOOK + HOOK), assets)


def test_colophon_cannot_also_appear_inside_the_title_page(native_cover):
    config, cover, assets = native_cover
    inside = cover.replace(
        "\\begin{titlepage}\n", "\\begin{titlepage}\n\\fepCoverColophonText\n", 1
    )
    with pytest.raises(ValueError, match="inside the title page"):
        validate_publication_cover(config, inside, assets)


@pytest.mark.parametrize(
    "override",
    [
        "\\renewcommand{\\fepCoverColophonText}{}\n",
        "\\def\\fepCoverColophonText{}\n",
        "\\let\\fepCoverColophonText\\relax\n",
    ],
)
def test_colophon_cannot_be_overridden_after_its_filled_definition(
    native_cover, override
):
    config, cover, assets = native_cover
    late = cover.replace("\\date{", override + "\\date{", 1)
    with pytest.raises(ValueError, match="after its filled definition|colophon"):
        validate_publication_cover(config, late, assets)


def test_test_only_use_in_the_hook_does_not_count_as_setting_the_colophon(
    native_cover,
):
    config, cover, assets = native_cover
    tested = cover.replace(
        HOOK, "\\AddToHook{env/titlepage/end}{\\ifx\\fepCoverColophonText\\empty\\fi}\n"
    )
    with pytest.raises(ValueError, match="exactly once"):
        validate_publication_cover(config, tested, assets)


def _pdf_with_lines(path: Path, lines: list[str]) -> Path:
    """One-page PDF whose text layer is exactly these lines."""
    writer = PdfWriter()
    page = writer.add_blank_page(612, 792)
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): font.indirect_reference}
            )
        }
    )
    body = "BT /F1 10 Tf 14 TL 40 700 Td " + " ".join(
        "(" + line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ") '"
        for line in lines
    )
    stream = DecodedStreamObject()
    stream.set_data((body + " ET").encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as handle:
        _ = writer.write(handle)
    return path


def _cover_lines(config: PublicationConfig) -> list[str]:
    return [
        config.title,
        "DOI: " + config.doi,
        "Version " + config.version + " | " + config.license,
        config.repository_url.removeprefix("https://"),
    ]


def test_cover_pdf_text_accepts_version_license_doi_and_repository(tmp_path):
    config = load_publication(Path(__file__).resolve().parents[1])
    validate_cover_pdf_text(
        config, _pdf_with_lines(tmp_path / "a.pdf", _cover_lines(config))
    )


def test_cover_pdf_text_accepts_an_address_broken_across_lines(tmp_path):
    config = load_publication(Path(__file__).resolve().parents[1])
    address = config.repository_url.removeprefix("https://")
    lines = _cover_lines(config)[:-1] + [address[:12], address[12:]]
    validate_cover_pdf_text(config, _pdf_with_lines(tmp_path / "a.pdf", lines))


@pytest.mark.parametrize("missing", ["Version", "license", "DOI", "repository"])
def test_cover_pdf_text_names_each_missing_element(tmp_path, missing):
    config = load_publication(Path(__file__).resolve().parents[1])
    drop = {
        "Version": "Version " + config.version,
        "license": config.license,
        "DOI": config.doi,
        "repository": config.repository_url.removeprefix("https://"),
    }[missing]
    lines = [line.replace(drop, "") for line in _cover_lines(config)]
    with pytest.raises(PublicationError, match="Compiled cover page lacks"):
        validate_cover_pdf_text(config, _pdf_with_lines(tmp_path / "a.pdf", lines))


def test_cover_pdf_text_reads_only_the_first_page(tmp_path):
    config = load_publication(Path(__file__).resolve().parents[1])
    first = _pdf_with_lines(tmp_path / "first.pdf", ["Title only"])
    second = _pdf_with_lines(tmp_path / "second.pdf", _cover_lines(config))
    writer = PdfWriter()
    writer.append(first)
    writer.append(second)
    combined = tmp_path / "combined.pdf"
    with combined.open("wb") as handle:
        _ = writer.write(handle)
    with pytest.raises(PublicationError, match="Compiled cover page lacks"):
        validate_cover_pdf_text(config, combined)
