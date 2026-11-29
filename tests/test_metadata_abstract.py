"""The citation and archive metadata carry the monograph's own abstract."""

import json
import shutil
from pathlib import Path

import pytest

from synthesis.metadata_abstract import (
    ARCHIVE,
    CITATION,
    ROOT,
    TEMPLATE,
    MetadataAbstractError,
    Paragraphs,
    archive_description,
    check_metadata,
    citation_abstract,
    html_text,
    main,
    paragraphs,
    plain_text,
    template_patterns,
    write_metadata,
)
from synthesis.publication import doi_url, load_publication


def committed_parts() -> Paragraphs:
    """The committed citation abstract, split at the labels of the template."""
    config = load_publication(ROOT)
    patterns = template_patterns(
        (ROOT / TEMPLATE).read_text(encoding="utf-8"),
        {
            "publication.doi_url": doi_url(config),
            "publication.repository_url": config.repository_url,
        },
    )
    blocks = citation_abstract(ROOT).split("\n\n")
    assert len(blocks) == len(patterns)
    parts: list[tuple[str, str]] = []
    for block, (label, pattern) in zip(blocks, patterns, strict=True):
        assert block.startswith(label + " ")
        body = block.removeprefix(label + " ")
        # Every sentence of the template, with only generated values left open
        assert pattern.fullmatch(body), label
        parts.append((label, body))
    return tuple(parts)


def rendered(parts: Paragraphs) -> str:
    body = "\n\n".join(f"**{label}** {text}" for label, text in parts)
    return f"Cover text.\n\n# Abstract {{.unnumbered}}\n\n{body}\n\n# Introduction\n"


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    for name in (CITATION, ARCHIVE):
        _ = shutil.copyfile(ROOT / name, tmp_path / name)
    return tmp_path


def test_committed_metadata_follow_the_abstract_template() -> None:
    parts = committed_parts()
    assert archive_description(ROOT) == html_text(parts)
    assert citation_abstract(ROOT) == plain_text(parts)
    config = load_publication(ROOT)
    assert f'<a href="{doi_url(config)}">{doi_url(config)}</a>.' in html_text(parts)


def test_rendered_abstract_is_read_between_its_heading_and_the_next() -> None:
    parts = committed_parts()
    assert paragraphs(rendered(parts)) == parts
    assert paragraphs("# Abstract\n\n**Only.** Text. ") == (("Only.", "Text."),)
    with pytest.raises(MetadataAbstractError, match="no abstract section"):
        _ = paragraphs("# Introduction\n\n**Label.** Text.")
    with pytest.raises(MetadataAbstractError, match="no labeled paragraph"):
        _ = paragraphs("# Abstract\n\nPlain text.\n\n# Next\n\n**Label.** Text.")


def test_html_escapes_text_and_links_each_address() -> None:
    text = html_text((("A & B.", "See https://example.org/a<b, then stop."),))
    assert text == (
        "<p><strong>A &amp; B.</strong> See "
        '<a href="https://example.org/a">https://example.org/a</a>&lt;b, then stop.</p>'
    )


def test_check_accepts_the_committed_files_and_names_the_one_that_differs(
    tree: Path,
) -> None:
    parts = committed_parts()
    check_metadata(tree, rendered(parts))
    changed = rendered((*parts[:-1], (parts[-1][0], "Another closing sentence.")))
    with pytest.raises(MetadataAbstractError, match="CITATION.cff abstract differs"):
        check_metadata(tree, changed)
    record = json.loads((tree / ARCHIVE).read_text(encoding="utf-8"))
    record["description"] = "A summary kept by hand."
    _ = (tree / ARCHIVE).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(MetadataAbstractError, match="description differs"):
        check_metadata(tree, rendered(parts))


def test_a_file_without_its_field_is_refused(tree: Path) -> None:
    _ = (tree / CITATION).write_text("cff-version: 1.2.0\n", encoding="utf-8")
    with pytest.raises(MetadataAbstractError, match="has no abstract"):
        _ = citation_abstract(tree)
    _ = (tree / CITATION).write_text("- a list\n", encoding="utf-8")
    with pytest.raises(MetadataAbstractError, match="has no abstract"):
        _ = citation_abstract(tree)
    _ = (tree / ARCHIVE).write_text('{"description": 1}', encoding="utf-8")
    with pytest.raises(MetadataAbstractError, match="has no description"):
        _ = archive_description(tree)
    _ = (tree / ARCHIVE).write_text("[]", encoding="utf-8")
    with pytest.raises(MetadataAbstractError, match="has no description"):
        _ = archive_description(tree)


def test_writing_replaces_only_a_differing_abstract(tree: Path) -> None:
    parts = committed_parts()
    assert write_metadata(tree, rendered(parts)) == ()
    for name in (CITATION, ARCHIVE):
        assert (tree / name).read_bytes() == (ROOT / name).read_bytes()
    changed = (*parts[:-1], (parts[-1][0], 'A "quoted" closing sentence.'))
    assert write_metadata(tree, rendered(changed)) == (CITATION, ARCHIVE)
    assert citation_abstract(tree) == plain_text(changed)
    assert archive_description(tree) == html_text(changed)
    before = (ROOT / CITATION).read_text(encoding="utf-8").splitlines()
    after = (tree / CITATION).read_text(encoding="utf-8").splitlines()
    assert [a == b for a, b in zip(before, after, strict=True)].count(False) == 1


def test_writing_refuses_a_malformed_file(tree: Path) -> None:
    manuscript = rendered(committed_parts())
    citation = (tree / CITATION).read_text(encoding="utf-8")
    _ = (tree / CITATION).write_text(citation + "abstract: again\n", encoding="utf-8")
    with pytest.raises(MetadataAbstractError, match="exactly one abstract line"):
        _ = write_metadata(tree, manuscript)
    _ = (tree / CITATION).write_text(citation, encoding="utf-8")
    _ = (tree / ARCHIVE).write_text("[]", encoding="utf-8")
    with pytest.raises(MetadataAbstractError, match="is not an object"):
        _ = write_metadata(tree, manuscript)


def test_command_rewrites_from_a_rendered_directory(
    tree: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    parts = committed_parts()
    output = tree / "output"
    output.mkdir()
    assert main([str(output)], tree) == 1
    assert "Metadata abstract failed" in capsys.readouterr().err
    changed = (*parts[:-1], (parts[-1][0], "A closing sentence."))
    _ = (output / "manuscript.md").write_text(rendered(changed), encoding="utf-8")
    monkeypatch.setenv("FEP_OUTPUT_DIR", str(output))
    assert main([], tree) == 0
    assert capsys.readouterr().out == f"rewrote {CITATION}\nrewrote {ARCHIVE}\n"
    assert main([str(output)], tree) == 0
    assert capsys.readouterr().out == ""
