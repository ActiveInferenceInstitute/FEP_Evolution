"""Manuscript ordering is a complete permutation of actual safe source files."""

import json
from pathlib import Path

import pytest

from synthesis.manuscript_structure import (
    MAX_ORDER_BYTES,
    ManuscriptStructureError,
    manuscript_sources,
)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "docs/manuscript/sections").mkdir(parents=True)
    (tmp_path / "config").mkdir()
    for name in (
        "00_preamble.md",
        "03_methods.md",
        "04_results.md",
        "05_discussion.md",
    ):
        _ = (tmp_path / "docs/manuscript/sections" / name).write_text(
            "# A source section\n"
        )
    return tmp_path


def _order(project: Path, sections: list[str]) -> Path:
    path = project / "config/manuscript_order.json"
    _ = path.write_text(json.dumps({"schema_version": 1, "sections": sections}))
    return path


def test_temporary_roots_keep_sorted_body_sources(project: Path) -> None:
    assert [path.name for path in manuscript_sources(project)] == [
        "03_methods.md",
        "04_results.md",
        "05_discussion.md",
    ]


def test_configured_permutation_is_preserved_without_reading_prose(
    project: Path,
) -> None:
    names = ["04_results.md", "03_methods.md", "05_discussion.md"]
    _ = _order(project, names)
    _ = (project / "docs/manuscript/README.md").write_text("# Authoring guide\n")
    assert manuscript_sources(project) == tuple(
        project / "docs/manuscript/sections" / name for name in names
    )


@pytest.mark.parametrize("failure", ["omitted", "absent", "new-source"])
def test_manifest_must_cover_the_complete_current_source_set(
    project: Path, failure: str
) -> None:
    names = ["03_methods.md", "04_results.md", "05_discussion.md"]
    if failure == "omitted":
        _ = names.pop()
    elif failure == "absent":
        names.append("06_missing.md")
    else:
        _ = (project / "docs/manuscript/sections/06_new.md").write_text(
            "# A new source\n"
        )
    _ = _order(project, names)
    with pytest.raises(ManuscriptStructureError, match="differs from sources"):
        _ = manuscript_sources(project)


@pytest.mark.parametrize(
    "bad",
    [
        "../escape.md",
        "/absolute.md",
        "nested/section.md",
        "a\\b.md",
        ".md",
        "a.txt",
        "00_preamble.md",
    ],
)
def test_unsafe_or_nonbody_names_are_rejected(project: Path, bad: str) -> None:
    _ = _order(project, ["03_methods.md", "04_results.md", "05_discussion.md", bad])
    with pytest.raises(ManuscriptStructureError):
        _ = manuscript_sources(project)


def test_duplicate_sections_cannot_repeat_content(project: Path) -> None:
    _ = _order(
        project, ["03_methods.md", "04_results.md", "05_discussion.md", "04_results.md"]
    )
    with pytest.raises(ManuscriptStructureError):
        _ = manuscript_sources(project)


@pytest.mark.parametrize("schema", [True, 1.0, "1", 2])
def test_schema_is_an_exact_supported_integer(
    project: Path, schema: bool | float | str
) -> None:
    path = _order(project, ["03_methods.md", "04_results.md", "05_discussion.md"])
    document = {
        "schema_version": schema,
        "sections": ["03_methods.md", "04_results.md", "05_discussion.md"],
    }
    _ = path.write_text(json.dumps(document))
    with pytest.raises(ManuscriptStructureError):
        _ = manuscript_sources(project)


@pytest.mark.parametrize("raw", [b"{", b"[]", b"\xff", b" " * (MAX_ORDER_BYTES + 1)])
def test_malformed_and_oversized_manifests_refuse(project: Path, raw: bytes) -> None:
    _ = (project / "config/manuscript_order.json").write_bytes(raw)
    with pytest.raises(ManuscriptStructureError):
        _ = manuscript_sources(project)


def test_source_symlink_never_enters_the_declared_manuscript(project: Path) -> None:
    outside = project / "outside.md"
    _ = outside.write_text("# Outside source\n")
    (project / "docs/manuscript/sections/06_link.md").symlink_to(outside)
    with pytest.raises(ManuscriptStructureError, match="regular independent"):
        _ = manuscript_sources(project)


def test_manifest_symlink_is_not_an_admitted_order(project: Path) -> None:
    outside = project / "outside.json"
    _ = outside.write_text('{"schema_version":1,"sections":["03_methods.md"]}')
    (project / "config/manuscript_order.json").symlink_to(outside)
    with pytest.raises(ManuscriptStructureError, match="must not be a symlink"):
        _ = manuscript_sources(project)


def test_symlinked_source_directory_is_not_an_admitted_layout(tmp_path: Path) -> None:
    actual = tmp_path / "actual"
    actual.mkdir()
    _ = (actual / "03_methods.md").write_text("# Methods\n")
    sections = tmp_path / "docs/manuscript/sections"
    sections.parent.mkdir(parents=True)
    sections.symlink_to(actual, target_is_directory=True)
    with pytest.raises(
        ManuscriptStructureError, match="directory must not be a symlink"
    ):
        _ = manuscript_sources(tmp_path)


def test_symlinked_configuration_directory_is_not_an_admitted_layout(
    tmp_path: Path,
) -> None:
    (tmp_path / "docs/manuscript/sections").mkdir(parents=True)
    actual = tmp_path / "actual"
    actual.mkdir()
    (tmp_path / "config").symlink_to(actual, target_is_directory=True)
    with pytest.raises(
        ManuscriptStructureError, match="configuration must not be a symlink"
    ):
        _ = manuscript_sources(tmp_path)


def test_order_registry_cannot_be_a_directory(project: Path) -> None:
    (project / "config/manuscript_order.json").mkdir()
    with pytest.raises(ManuscriptStructureError, match="regular file"):
        _ = manuscript_sources(project)
