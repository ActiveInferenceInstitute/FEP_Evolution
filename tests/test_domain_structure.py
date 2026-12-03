"""The manuscript must let a reader follow each domain through all IMRAD parts."""

from pathlib import Path

import pytest

from synthesis.domain_structure import (
    DomainOutline,
    DomainStructureError,
    validate_domain_outline,
)
from synthesis.manuscript_structure import ManuscriptOrder

ROOT = Path(__file__).resolve().parents[1]


def _outline(root: Path) -> DomainOutline:
    return DomainOutline.model_validate_json(
        (root / "config/concordance_domains.json").read_bytes()
    )


def _section(title: str) -> str:
    return f"## {title}\n\n### A stated claim\n\nA corresponding argument.\n\n"


@pytest.fixture
def domain_book(tmp_path: Path) -> Path:
    raw = (ROOT / "config/concordance_domains.json").read_bytes()
    registry = DomainOutline.model_validate_json(raw)
    (tmp_path / "config").mkdir()
    markdown = tmp_path / "docs/manuscript/sections"
    markdown.mkdir(parents=True)
    _ = (tmp_path / "config/concordance_domains.json").write_bytes(raw)
    overviews = registry.overviews
    sections = {
        overviews.introduction.source: "# Introduction\n\n"
        + _section(overviews.introduction.title)
        + "".join(_section(domain.title) for domain in registry.domains),
        overviews.methods.source: "# Methods\n\n" + _section(overviews.methods.title),
        **{domain.methods: _section(domain.title) for domain in registry.domains},
        overviews.results.source: "# Results\n\n" + _section(overviews.results.title),
        **{
            domain.results: _section(domain.title)
            for domain in registry.domains
            if domain.results != overviews.results.source
        },
        overviews.discussion.source: "# Discussion\n\n"
        + _section(overviews.discussion.title)
        + "".join(_section(domain.title) for domain in registry.domains),
    }
    sections[overviews.results.source] += _section(registry.domains[0].title)
    for name, body in sections.items():
        _ = (markdown / name).write_text(body)
    order = ManuscriptOrder(schema_version=1, sections=tuple(sections))
    _ = (tmp_path / "config/manuscript_order.json").write_text(order.model_dump_json())
    return tmp_path


def test_actual_book_has_the_same_nine_major_domains_in_every_part() -> None:
    outline = validate_domain_outline(ROOT)
    assert {d.id for d in outline.domains} >= {"price", "wright_fisher", "lande_arnold"}


def test_complete_domain_book_is_accepted(domain_book: Path) -> None:
    assert len(validate_domain_outline(domain_book).domains) == 9


@pytest.mark.parametrize("part", ["introduction", "methods", "results", "discussion"])
def test_demotion_cannot_hide_a_missing_major_domain(
    domain_book: Path, part: str
) -> None:
    registry = _outline(domain_book)
    domain = registry.domains[2]
    name = {
        "introduction": registry.overviews.introduction.source,
        "methods": domain.methods,
        "results": domain.results,
        "discussion": registry.overviews.discussion.source,
    }[part]
    path = domain_book / "docs/manuscript/sections" / name
    _ = path.write_text(
        path.read_text().replace("## " + domain.title, "### " + domain.title)
    )
    with pytest.raises(DomainStructureError, match=f"headings.*{part}"):
        _ = validate_domain_outline(domain_book)


def test_extra_overview_heading_cannot_shift_all_domain_numbers(
    domain_book: Path,
) -> None:
    path = (
        domain_book
        / "docs/manuscript/sections"
        / _outline(domain_book).overviews.methods.source
    )
    _ = path.write_text(path.read_text() + _section("Unregistered overview"))
    with pytest.raises(DomainStructureError, match="headings.*methods"):
        _ = validate_domain_outline(domain_book)


@pytest.mark.parametrize("replacement", ["A paragraph", "#### Skipped a level"])
def test_a_domain_needs_genuine_third_level_headings(
    domain_book: Path, replacement: str
) -> None:
    domain = _outline(domain_book).domains[2]
    path = domain_book / "docs/manuscript/sections" / domain.methods
    _ = path.write_text(path.read_text().replace("### A stated claim", replacement))
    with pytest.raises(DomainStructureError, match="third-level headings"):
        _ = validate_domain_outline(domain_book)


@pytest.mark.parametrize("attribute", ["{-}", "{#claim .unnumbered}"])
def test_turning_off_subsection_numbering_is_rejected(
    domain_book: Path, attribute: str
) -> None:
    domain = _outline(domain_book).domains[2]
    path = domain_book / "docs/manuscript/sections" / domain.methods
    _ = path.write_text(
        path.read_text().replace(
            "### A stated claim", f"### A stated claim {attribute}"
        )
    )
    with pytest.raises(DomainStructureError, match="Unnumbered heading in methods"):
        _ = validate_domain_outline(domain_book)


def test_results_cannot_silently_follow_a_different_domain_order(
    domain_book: Path,
) -> None:
    path = domain_book / "config/manuscript_order.json"
    order = ManuscriptOrder.model_validate_json(path.read_bytes())
    a, b = (domain.results for domain in _outline(domain_book).domains[1:3])
    sections = list(order.sections)
    i, j = sections.index(a), sections.index(b)
    sections[i], sections[j] = sections[j], sections[i]
    reordered = ManuscriptOrder(schema_version=1, sections=tuple(sections))
    _ = path.write_text(reordered.model_dump_json())
    with pytest.raises(DomainStructureError, match="order"):
        _ = validate_domain_outline(domain_book)


def test_a_heading_with_two_different_domain_assignments_is_rejected(
    domain_book: Path,
) -> None:
    path = domain_book / "config/concordance_domains.json"
    registry = _outline(domain_book)
    duplicate = registry.domains[1].model_copy(
        update={"title": registry.domains[0].title}
    )
    invalid = registry.model_copy(
        update={"domains": (registry.domains[0], duplicate, *registry.domains[2:])}
    )
    _ = path.write_text(invalid.model_dump_json())
    with pytest.raises(DomainStructureError, match="unique"):
        _ = validate_domain_outline(domain_book)
