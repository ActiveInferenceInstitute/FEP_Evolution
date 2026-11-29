"""Physical destinations must retain the user's three graphical front pages."""

from pathlib import Path

import pytest
from pypdf import PdfWriter

from synthesis.frontmatter import (
    CONCORDANCE_PAGES,
    FrontmatterError,
    validate_graphical_abstract_pages,
)


def _book(
    path: Path, indices: tuple[int, ...], *, extra: bool = False, pages: int = 6
) -> None:
    writer = PdfWriter()
    for _ in range(pages):
        _ = writer.add_blank_page(width=612, height=792)
    for (_, anchor), index in zip(CONCORDANCE_PAGES, indices):
        _ = writer.add_named_destination(anchor, index)
    if extra:
        _ = writer.add_named_destination("front:unexpected", 4)
    _ = writer.write(path)


def test_concordances_resolve_to_physical_pages_after_cover(tmp_path: Path) -> None:
    pdf = tmp_path / "book.pdf"
    _book(pdf, (1, 2, 3))
    assert validate_graphical_abstract_pages(pdf) == (2, 3, 4)


@pytest.mark.parametrize(
    "indices", [(0, 1, 2), (2, 3, 4), (1, 1, 3), (1, 3, 2), (1, 2)]
)
def test_printed_or_declared_order_cannot_hide_physical_misplacement(
    tmp_path: Path, indices: tuple[int, ...]
) -> None:
    pdf = tmp_path / "misplaced.pdf"
    _book(pdf, indices)
    with pytest.raises(FrontmatterError):
        _ = validate_graphical_abstract_pages(pdf)


def test_an_extra_front_destination_is_rejected(tmp_path: Path) -> None:
    pdf = tmp_path / "extra.pdf"
    _book(pdf, (1, 2, 3), extra=True)
    with pytest.raises(FrontmatterError, match="unexpected"):
        _ = validate_graphical_abstract_pages(pdf)


def test_cover_and_three_front_pages_cannot_replace_the_body(tmp_path: Path) -> None:
    pdf = tmp_path / "no-body.pdf"
    _book(pdf, (1, 2, 3), pages=4)
    with pytest.raises(FrontmatterError, match="body"):
        _ = validate_graphical_abstract_pages(pdf)
