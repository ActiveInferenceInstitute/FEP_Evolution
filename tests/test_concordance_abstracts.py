"""Publication legibility, actual renderer geometry and vector-export controls."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from defusedxml import ElementTree
from pypdf import PageObject, PdfReader
from pypdf.generic import ArrayObject, RectangleObject

from synthesis.concordance_abstracts import (
    draw_concordance_page,
    write_concordance_abstracts,
)
from synthesis.concordance_canvas import (
    HEIGHT,
    WIDTH,
    layout_issues,
    new_canvas,
    vector_style,
)
from synthesis.concordance_content import concordance_pages
from synthesis.domain_structure import validate_domain_outline
from synthesis.systems_graphical_abstract import (
    EVIDENCE,
    SETTINGS,
    SMALL,
    SPECIFY,
    draw_systems_graphical_abstract,
)


def _page_box(page: PageObject) -> RectangleObject:
    """Read the standard PDF MediaBox array through the typed dictionary API."""
    box = page["/MediaBox"]
    assert isinstance(box, ArrayObject)
    return RectangleObject(box)


def test_all_domain_pages_have_readable_nonoverlapping_native_text() -> None:
    # Bounds come from the actual Agg renderer, including mathematical glyphs.
    for index, page in enumerate(concordance_pages(), start=1):
        with vector_style(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            canvas = draw_concordance_page(page, index)
            try:
                assert not layout_issues(canvas)
                assert not caught
                for region in canvas.regions:
                    size = region.artist.get_fontsize()
                    assert isinstance(size, float)
                    assert size >= 8.8
                assert tuple(canvas.figure.get_size_inches()) == pytest.approx(
                    (WIDTH, HEIGHT)
                )
                # Each domain has its own diagram labels, equation and evidence conditions.
                for card in page.cards:
                    regions = [
                        region for region in canvas.regions if region.domain == card.key
                    ]
                    assert {
                        region.artist.get_text()
                        for region in regions
                        if region.role == "heading"
                    } >= {
                        f".{card.section}",
                        "CLASSICAL BASELINE",
                        "MODEL EXTENSION",
                        "DISCRIMINATING TEST",
                        "CONDITION",
                        "EVIDENCE",
                        "FINDING",
                    }
                    assert sum(region.role == "body" for region in regions) == 3
                    assert any(region.role == "diagram" for region in regions)
                    assert any(region.role == "equation" for region in regions)
                    assert sum(region.role == "condition" for region in regions) == 2
                    # Each card states its finding on one line inside its declared bounds.
                    assert [
                        region.artist.get_text()
                        for region in regions
                        if region.role == "finding"
                    ] == [card.finding]
            finally:
                plt.close(canvas.figure)


def test_decimal_badges_match_the_domain_registry_and_graphical_pages() -> None:
    outline = validate_domain_outline(Path(__file__).resolve().parents[1])
    registry_keys = {
        "price": "price",
        "drift": "wright_fisher",
        "inheritance": "lande_arnold",
        "bayes": "inference",
        "switching": "growth",
        "learning": "learning",
        "moran": "moran",
        "ecology": "ecology",
        "operator": "operators",
    }
    slots = {
        domain.id: (number, domain.graphical_page)
        for number, domain in enumerate(outline.domains, start=2)
    }
    represented = {
        registry_keys[card.key]: (card.section, page_number)
        for page_number, page in enumerate(concordance_pages(), start=2)
        for card in page.cards
    }
    assert represented == slots


def test_cover_names_every_setting_with_its_badge_and_finding() -> None:
    with vector_style():
        canvas = draw_systems_graphical_abstract()
        try:
            assert not layout_issues(canvas)
            texts = {region.artist.get_text() for region in canvas.regions}
            cards = [card for page in concordance_pages() for card in page.cards]
            assert len(cards) == SETTINGS
            for card in cards:
                assert f".{card.section}" in texts
                assert card.law in texts
                assert set(card.brief.split("\n")) <= texts
            assert {*EVIDENCE} <= texts
            assert {label for _, label in SPECIFY} <= texts
            sizes = [float(region.artist.get_fontsize()) for region in canvas.regions]
            assert min(sizes) >= SMALL
            assert SMALL >= 8.4
        finally:
            plt.close(canvas.figure)


def test_cover_separates_native_inference_and_the_external_offspring_law() -> None:
    with vector_style():
        canvas = draw_systems_graphical_abstract()
        try:
            assert not layout_issues(canvas)
            headings = {
                region.artist.get_text()
                for region in canvas.regions
                if region.role == "heading"
            }
            assert {
                "GNN belief update",
                "Policy and action",
                "External offspring law",
                "Resource carried forward",
                "Inherited types",
            } <= headings
        finally:
            plt.close(canvas.figure)


def test_diagnostics_detect_real_overlap_and_clipped_labels() -> None:
    page = concordance_pages()[0]
    with vector_style():
        canvas = draw_concordance_page(page, 1)
        try:
            canvas.text(0.50, 0.50, "deliberately overlapping marker", role="diagram")
            canvas.text(0.50, 0.50, "second marker at the same place", role="diagram")
            canvas.text(1.01, 0.50, "outside page", role="diagram")
            issues = layout_issues(canvas)
            assert any("Text overlap:" in issue for issue in issues)
            assert any("Text outside page:" in issue for issue in issues)
        finally:
            plt.close(canvas.figure)


def test_diagnostics_reject_column_and_card_escape_while_still_on_page() -> None:
    with vector_style():
        canvas = new_canvas()
        try:
            canvas.text(
                0.30,
                0.50,
                "column boundary",
                role="body",
                horizontal_bounds=(0.046, 0.345),
            )
            canvas.text(
                0.90,
                0.30,
                "boundary",
                role="condition",
                horizontal_bounds=(0.046, 0.954),
            )
            issues = layout_issues(canvas)
            assert (
                sum("Text outside declared region:" in issue for issue in issues) == 2
            )
            assert not any("Text outside page:" in issue for issue in issues)
            assert not any("Text overlap:" in issue for issue in issues)
        finally:
            plt.close(canvas.figure)


def test_portrait_exports_are_distinct_vector_pages_with_all_domain_titles(
    tmp_path: Path,
) -> None:
    paths = write_concordance_abstracts(tmp_path)
    assert len(paths) == 9
    for page in concordance_pages():
        assert {path.suffix for path in paths if path.stem == page.stem} == {
            ".pdf",
            ".png",
            ".svg",
        }
        pdf = PdfReader(tmp_path / (page.stem + ".pdf"))
        assert len(pdf.pages) == 1
        box = _page_box(pdf.pages[0])
        assert box.width == pytest.approx(72 * WIDTH)
        assert box.height == pytest.approx(72 * HEIGHT)
        text = pdf.pages[0].extract_text()
        assert all(card.title in text for card in page.cards)
        svg = ElementTree.parse(tmp_path / (page.stem + ".svg")).getroot()
        assert svg is not None
        assert svg.tag == "{http://www.w3.org/2000/svg}svg"
        assert not list(svg.iter("{http://www.w3.org/2000/svg}image"))
        assert len(list(svg.iter("{http://www.w3.org/2000/svg}text"))) > 30
        assert (
            (tmp_path / (page.stem + ".png"))
            .read_bytes()
            .startswith(b"\x89PNG\r\n\x1a\n")
        )
    assert (
        len(
            {
                (tmp_path / (page.stem + ".svg")).read_bytes()
                for page in concordance_pages()
            }
        )
        == 3
    )
