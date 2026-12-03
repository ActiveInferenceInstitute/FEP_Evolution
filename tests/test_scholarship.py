import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from synthesis.bibliography import render_bibtex, validate_bibliography
from synthesis.scholarship import (
    DEFAULT_REFERENCES,
    ScholarshipError,
    load_references,
    reference_count_values,
    render_citations,
    render_references,
    validate_citations,
)


@pytest.fixture
def registry(tmp_path):
    source = json.loads(DEFAULT_REFERENCES.read_text())
    source["references"] = source["references"][:2]
    path = tmp_path / "references.json"
    path.write_text(json.dumps(source))
    return path


def test_rendering_when_citation_order_differs_from_registry(registry):
    # Given: sources are mentioned in reverse registry order, with repetition.
    content = "First [@harper2010], then [@friston2023]; again [@harper2010]."
    # When: the public renderer resolves symbolic citations.
    rendered = render_citations(content, registry)
    assert rendered == content


def test_reference_rendering_when_registry_has_multiple_authors(registry):
    # Given: a real registry includes the published author list.
    # When: its bibliography is rendered.
    rendered = render_bibtex(registry)
    assert "Chris Fields" in rendered
    assert rendered.startswith("@article{friston2023,")
    assert "@misc{harper2010," in rendered
    assert "doi = {10.3390/e25070964}" in rendered
    assert "\\bibliography{references}" in render_references(registry)


def test_native_bibliography_rejects_unresolved_or_duplicated_keys():
    valid = r"\citation{friston2023}\citation{harper2010}\bibcite{friston2023}{{x}}\bibcite{harper2010}{{y}}"
    validate_bibliography(valid, ("friston2023", "harper2010"))
    for invalid in (
        valid.replace(r"\bibcite{harper2010}", r"\bibcite{absent}"),
        valid + r"\bibcite{harper2010}{{y}}",
    ):
        with pytest.raises(ScholarshipError, match="compiled bibliography"):
            validate_bibliography(invalid, ("friston2023", "harper2010"))


def test_bibtex_escapes_authored_latex_metacharacters(registry):
    data = json.loads(registry.read_text())
    data["references"][0]["title"] = r"A & B_1: 50% {proof} \input{unsafe}"
    registry.write_text(json.dumps(data))
    rendered = render_bibtex(registry)
    assert r"A \& B\_1: 50\% \{proof\}" in rendered
    assert r"\textbackslash{}input\{unsafe\}" in rendered


@pytest.mark.parametrize("locator", ["7", "7(1)", "7, 1-26", "7(1), 1-26"])
def test_article_locator_keeps_volume_and_issue_without_pages(registry, locator):
    data = json.loads(registry.read_text())
    data["references"] = data["references"][:1]
    data["references"][0]["locator"] = locator
    registry.write_text(json.dumps(data))
    rendered = render_bibtex(registry)
    assert "volume = {7}" in rendered
    assert ("number = {1}" in rendered) == ("(1)" in locator)
    assert ("pages = {1--26}" in rendered) == ("," in locator)
    assert "note =" not in rendered


def test_validation_when_all_sources_are_cited(registry):
    # Given: repeated symbolic references cover the whole registry.
    content = "[@harper2010] [@friston2023] [@harper2010]"
    # When: completeness is required.
    keys = validate_citations(content, registry, require_all=True)
    # Then: unique keys retain first-mention order.
    assert keys == ("harper2010", "friston2023")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[@absent2024]", "unknown citation"),
        ("[@harper2010; @friston2023]", "malformed citation"),
        ("[@unfinished", "malformed citation"),
        ("[@]", "malformed citation"),
        ("Prior claim [1].", "numeric citations"),
        ("Prior claims [1, 2].", "numeric citations"),
    ],
)
def test_rendering_rejects_bad_citations(registry, content, message):
    # Given: a manuscript contains an unresolvable or unmanaged citation.
    # When / Then: rendering fails before emitting ambiguous references.
    with pytest.raises(ScholarshipError, match=message):
        render_citations(content, registry)


def test_validation_when_required_reference_is_uncited(registry):
    # Given: only one of the two references is cited.
    # When / Then: the complete-manuscript gate rejects the omission.
    with pytest.raises(ScholarshipError, match="uncited references: harper2010"):
        validate_citations("[@friston2023]", registry, require_all=True)


def test_validation_when_partial_document_has_no_citations(registry):
    content = "See [source](https://example.org) for a page."
    keys = validate_citations(content, registry)
    assert keys == ()


def test_manuscript_abstract_has_no_citations():
    abstract = DEFAULT_REFERENCES.parents[1] / "docs/manuscript/sections/01_abstract.md"
    assert validate_citations(abstract.read_text(encoding="utf-8")) == ()


@pytest.mark.parametrize("field", ["key", "doi"])
def test_loading_rejects_duplicate_identity(registry, field):
    # Given: distinct rows share one identity, including case-insensitive DOIs.
    data = json.loads(registry.read_text())
    data["references"][1][field] = data["references"][0][field]
    if field == "doi":
        data["references"][1][field] = data["references"][1][field].upper()
    registry.write_text(json.dumps(data))
    # When / Then: a duplicate cannot acquire a second citation number.
    with pytest.raises(ScholarshipError, match="duplicate reference"):
        load_references(registry)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("title", ""),
        ("title", 3),
        ("title", "two\nlines"),
        ("authors", []),
        ("authors", "Someone"),
        ("authors", [None]),
        ("year", True),
        ("year", 999),
        ("year", "2020"),
        ("doi", "https://doi.org/10.1000/example"),
        ("key", "Bad Key"),
        ("verification_url", "http://example.org"),
        ("accessed", "2026-99-99"),
        ("accessed", "9999-01-01"),
        ("qualification", "assumed"),
    ],
)
def test_loading_rejects_invalid_required_metadata(registry, field, value):
    # Given: a stored reference has a malformed required field.
    data = json.loads(registry.read_text())
    data["references"][0][field] = value
    registry.write_text(json.dumps(data))
    # When / Then: the parser refuses to coerce it into an apparently valid source.
    with pytest.raises(ScholarshipError):
        load_references(registry)


@pytest.mark.parametrize("change", ["missing", "extra", "nonobject"])
def test_loading_rejects_malformed_record_structure(registry, change):
    # Given: a record is incomplete, misspelled or not an object.
    data = json.loads(registry.read_text())
    if change == "missing":
        del data["references"][0]["claim_scope"]
    elif change == "extra":
        data["references"][0]["typo"] = "unknown"
    else:
        data["references"][0] = "not a reference"
    registry.write_text(json.dumps(data))
    # When / Then: malformed provenance is rejected.
    with pytest.raises(ScholarshipError):
        load_references(registry)


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[]",
        "{}",
        '{"schema_version": 2, "references": []}',
        '{"schema_version": true, "references": []}',
        '{"schema_version": 1, "references": []}',
    ],
)
def test_loading_rejects_invalid_registry(registry, raw):
    # Given: a registry is invalid JSON, unsupported, or empty.
    registry.write_text(raw)
    # When / Then: it cannot produce a misleading empty bibliography.
    with pytest.raises(ScholarshipError):
        load_references(registry)


def test_repository_sources_when_registry_is_loaded():
    # Given: the checked-in bibliography is the production rendering input.
    # When: all records cross the same parser used by the manuscript renderer.
    references = load_references()
    # Then: access qualifications and claim limits are present for every source.
    assert len(references) >= 10
    assert all(ref.claim_scope and ref.limitations for ref in references)
    assert {ref.qualification for ref in references} == {
        "full_text",
        "abstract_and_metadata",
        "metadata_only",
    }


def test_loading_when_registry_file_is_absent(tmp_path: Path):
    # Given: no registry exists at the requested path.
    # When / Then: the missing input remains an explicit filesystem failure.
    with pytest.raises(FileNotFoundError):
        load_references(tmp_path / "absent.json")


@pytest.mark.parametrize(
    ("author", "expected"),
    [
        ("J. L. Kelly Jr.", "Kelly, Jr., J. L."),
        ("John van der Smith III", "van der Smith, III, John"),
        ("Kelly, Jr., J. L.", "Kelly, Jr., J. L."),
        ("Da Costa, Lancelot", "Da Costa, Lancelot"),
        ("Active Inference Institute", "{Active Inference Institute}"),
        ("SciPy 1.0 Contributors", "{SciPy 1.0 Contributors}"),
        (
            "National Institute of Standards and Technology",
            "{National Institute of Standards and Technology}",
        ),
    ],
)
def test_bibtex_preserves_suffix_surnames_and_declared_group_authors(
    registry, author, expected
):
    document = json.loads(registry.read_text())
    document["references"] = document["references"][:1]
    document["references"][0]["authors"] = [author]
    registry.write_text(json.dumps(document))
    assert "author = {" + expected + "}" in render_bibtex(registry)


@pytest.mark.parametrize("zone", ["Etc/GMT+12", "Pacific/Kiritimati"])
@pytest.mark.parametrize("future", [False, True])
def test_reference_access_dates_use_utc_in_every_host_timezone(
    registry: Path, zone: str, future: bool
) -> None:
    # These are real child-local timezone settings, not a mocked wall clock.
    data = json.loads(registry.read_text())
    observed = datetime.now(UTC).date()
    accessed = observed + timedelta(days=int(future))
    for record in data["references"]:
        record["accessed"] = accessed.isoformat()
    registry.write_text(json.dumps(data))
    program = (
        "import sys,time;time.tzset();"
        "from synthesis.scholarship import ScholarshipError,load_references;"
        "\ntry: load_references(sys.argv[1])"
        "\nexcept ScholarshipError: raise SystemExit(3)"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", program, str(registry)],
        env={
            **os.environ,
            "TZ": zone,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == (3 if future else 0), result.stderr


def test_doi_less_primary_sources_keep_stable_links_without_invented_identifiers(
    registry,
):
    data = json.loads(registry.read_text())
    for index, reference in enumerate(data["references"]):
        reference["doi"] = None
        reference["verification_url"] = f"https://example.org/primary/{index}"
    registry.write_text(json.dumps(data))
    references = load_references(registry)
    assert all(reference.doi is None for reference in references)
    rendered = render_bibtex(registry)
    assert "doi =" not in rendered
    assert "https://doi.org/None" not in rendered
    assert "url = {https://example.org/primary/0}" in rendered
    data["references"][1]["verification_url"] = data["references"][0][
        "verification_url"
    ]
    registry.write_text(json.dumps(data))
    with pytest.raises(
        ScholarshipError, match="duplicate reference DOI-less source URL"
    ):
        load_references(registry)


@pytest.mark.parametrize("doi", ["", " ", False, 7])
def test_absent_doi_must_be_explicit_null(registry, doi):
    data = json.loads(registry.read_text())
    data["references"][0]["doi"] = doi
    registry.write_text(json.dumps(data))
    with pytest.raises(ScholarshipError, match="doi"):
        load_references(registry)


def _with_counts(registry, counts, **fields):
    source = json.loads(registry.read_text())
    entry = source["references"][0] | fields
    entry["counts"] = counts
    source["references"] = [entry]
    registry.write_text(json.dumps(source))
    return registry


def test_counts_resolve_into_the_text_and_become_tokens(registry):
    # Given: a record that reports 4 figures and writes the count as a placeholder.
    path = _with_counts(
        registry,
        {"figures": 4, "pages": 23},
        claim_scope="Reports {figures} figures.",
        limitations="Read all {pages} pages and {figures} figures.",
    )
    # When: the registry is parsed.
    (reference,) = load_references(path)
    # Then: the digits come from the counts and each count is a registry token.
    assert reference.claim_scope == "Reports 4 figures."
    assert reference.limitations == "Read all 23 pages and 4 figures."
    values = {v.key: v for v in reference_count_values((reference,))}
    assert values[f"reference.{reference.key}.figures"].rendered == "4"
    assert values[f"reference.{reference.key}.pages"].source == (
        f"config/references.json:{reference.key}.counts.pages"
    )


@pytest.mark.parametrize(
    ("counts", "text"),
    [
        ({"figures": 4}, "Reports {pages} pages."),
        ({"figures": 4}, "Reports {figures figures."),
        ({"figures": "4"}, "Reports {figures} figures."),
        ({"figures": -1}, "Reports {figures} figures."),
        ({"figures": True}, "Reports {figures} figures."),
        ({"Figures": 4}, "Reports {Figures} figures."),
    ],
)
def test_counts_reject_undeclared_malformed_or_negative_values(registry, counts, text):
    path = _with_counts(registry, counts, limitations=text)
    with pytest.raises(ScholarshipError):
        load_references(path)


def test_every_count_of_the_repository_registry_is_a_token():
    references = load_references()
    counted = [ref for ref in references if ref.counts]
    assert counted
    keys = {v.key for v in reference_count_values(references)}
    assert keys == {
        f"reference.{ref.key}.{name}" for ref in counted for name, _ in ref.counts
    }
    # Digits that a count supplies never remain as unresolved placeholders.
    assert not any("{" in ref.claim_scope + ref.limitations for ref in references)


def test_every_declared_count_is_used_by_its_text_or_a_template():
    raw = json.loads(DEFAULT_REFERENCES.read_text())["references"]
    templates = "\n".join(
        path.read_text()
        for path in sorted(
            (DEFAULT_REFERENCES.parents[1] / "docs/manuscript/sections").glob("*.md")
        )
    )
    unused = [
        f"{entry['key']}.{name}"
        for entry in raw
        for name in entry.get("counts", {})
        if "{" + name + "}" not in entry["claim_scope"] + entry["limitations"]
        and "{{reference." + entry["key"] + "." + name + "}}" not in templates
    ]
    assert unused == []
