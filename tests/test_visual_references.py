from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    NameObject,
    NumberObject,
    TextStringObject,
)

from synthesis.manuscript import InjectionError, audit_template
from synthesis.publication import PublicationError
from synthesis.visual_references import (
    validate_rendered_visual_references,
    validate_visual_references,
)

FIGURE = "![Sample comparison.](figures/comparison.pdf){#fig:comparison}"
TABLE = "|Quantity|Value|\n|---|---|\n|Census|2|\n\n: Census design. {#tbl:census}"
CALLOUTS = r"See \autoref{fig:comparison} and \autoref{tbl:census}."
CONTENT = f"{CALLOUTS}\n\n{FIGURE}\n\n{TABLE}"
TEX = (
    CALLOUTS
    + r"\begin{figure}\includegraphics{../figures/comparison.pdf}"
    + r"\caption{Sample comparison.}\label{fig:comparison}\end{figure}"
    + r"\begin{longtable}\caption{Census design.}\label{tbl:census}\end{longtable}"
)
AUX = (
    r"\newlabel{fig:comparison}{{1}{2}{Sample comparison.}{figure.caption.1}{}}"
    + "\n"
    + r"\newlabel{tbl:census}{{1}{2}{Census design.}{table.1}{}}"
)


def make_pdf(path: Path, *, linked: tuple[str, ...], bad_page: bool = False) -> None:
    writer = PdfWriter()
    _ = writer.add_blank_page(width=72, height=72)
    if bad_page:
        _ = writer.add_blank_page(width=72, height=72)
    _ = writer.add_named_destination("page.2", int(bad_page))
    for name in ("figure.caption.1", "table.1"):
        _ = writer.add_named_destination(name, 0)
    for name in linked:
        _ = writer.add_annotation(
            0,
            DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Annot"),
                    NameObject("/Subtype"): NameObject("/Link"),
                    NameObject("/Rect"): ArrayObject(
                        [NumberObject(n) for n in (4, 4, 30, 14)]
                    ),
                    NameObject("/A"): DictionaryObject(
                        {
                            NameObject("/S"): NameObject("/GoTo"),
                            NameObject("/D"): TextStringObject(name),
                        }
                    ),
                }
            ),
        )
    with path.open("wb") as target:
        _ = writer.write(target)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (FIGURE.replace("{#fig:comparison}", ""), "stable ID"),
        (
            r"\autoref{fig:comparison}"
            + "\n"
            + FIGURE.replace("Sample comparison.", ""),
            "caption",
        ),
        (CONTENT + "\n" + FIGURE, "Duplicate"),
        (FIGURE, "prose callouts"),
        (CONTENT + r" \autoref{tbl:unknown}", "Unknown"),
        (CONTENT + " Figure 4", "automatic references"),
        (
            CONTENT + "\n\n" + r"\hypertarget{front:populations}{}",
            "graphical concordance",
        ),
    ],
)
def test_invalid_visual_definitions_or_callouts(content: str, message: str) -> None:
    with pytest.raises(PublicationError, match=message):
        _ = validate_visual_references(content)


def test_rendered_visual_callouts_require_pdf_links(tmp_path: Path) -> None:
    visuals = validate_visual_references(CONTENT)
    pdf = tmp_path / "visuals.pdf"
    make_pdf(pdf, linked=("figure.caption.1",))
    with pytest.raises(PublicationError, match="unlinked: table.1"):
        validate_rendered_visual_references(visuals, TEX, AUX, pdf)
    make_pdf(pdf, linked=("figure.caption.1", "table.1"))
    validate_rendered_visual_references(visuals, TEX, AUX, pdf)


def test_literature_table_can_name_a_figure_in_an_external_source() -> None:
    visuals = validate_visual_references(
        CONTENT + "\n\n| Primary evidence |\n|---|\n| Figure 4 |\n"
    )
    assert visuals.callouts == ("fig:comparison", "tbl:census")


def test_editorial_callouts_preserve_the_math_and_number_audit() -> None:
    callout = (
        r"See \autoref{fig:comparison} and \hyperlink{front:systems}{the overview}."
    )
    audit_template(callout, "example.md")
    with pytest.raises(InjectionError, match="Handwritten numeric value"):
        audit_template(callout.replace("overview", "page 5"), "example.md")


def test_rendered_visual_destination_must_open_the_caption_page(tmp_path: Path) -> None:
    pdf = tmp_path / "misplaced.pdf"
    make_pdf(pdf, linked=("figure.caption.1", "table.1"), bad_page=True)
    with pytest.raises(PublicationError, match="on the wrong page"):
        validate_rendered_visual_references(
            validate_visual_references(CONTENT), TEX, AUX, pdf
        )


@pytest.mark.parametrize(
    ("tex", "auxiliary", "message"),
    [
        (TEX.replace("comparison.pdf", "other.pdf"), AUX, "source labels or assets"),
        (TEX.replace(r"\autoref{tbl:census}", ""), AUX, "preserve manuscript"),
        (TEX, AUX.replace("{{1}{2}{Census", "{{2}{2}{Census"), "consecutive numbers"),
        (TEX, AUX.splitlines()[0], "auxiliary visual labels"),
    ],
)
def test_visual_compiler_bindings_fail_closed(
    tmp_path: Path, tex: str, auxiliary: str, message: str
) -> None:
    with pytest.raises(PublicationError, match=message):
        validate_rendered_visual_references(
            validate_visual_references(CONTENT), tex, auxiliary, tmp_path / "unused.pdf"
        )
