"""The docs state no value by hand, and every relative link and anchor resolves."""

import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from synthesis.doc_gate import (
    GENERATED_FILES,
    ROOT,
    ROOT_DOCS,
    broken_links,
    evergreen_hits,
    heading_anchors,
    heading_slug,
    link_targets,
    owned_docs,
    public_link_errors,
    reader_text,
    scan,
)
from synthesis.manuscript_structure import MANUSCRIPT_SECTIONS, manuscript_sources

DOCS = owned_docs()


def kinds(content: str) -> set[str]:
    return {hit.kind for hit in evergreen_hits(content)}


@pytest.mark.parametrize("name", DOCS)
def test_doc_states_no_value_by_hand(name: str) -> None:
    hits = scan(names=[name]).get(name, ())
    assert hits == (), [(hit.kind, hit.text, hit.context) for hit in hits]


def test_every_doc_directory_file_is_owned_or_generated() -> None:
    listed = {
        path.relative_to(ROOT).as_posix() for path in (ROOT / "docs").rglob("*.md")
    }
    templates = {
        path.relative_to(ROOT).as_posix()
        for path in (
            *manuscript_sources(ROOT),
            ROOT / MANUSCRIPT_SECTIONS / "00_preamble.md",
        )
    }
    assert listed == (
        {name for name in DOCS if name.startswith("docs/")}
        | set(GENERATED_FILES)
        | templates
    )
    assert all((ROOT / name).is_file() for name in ROOT_DOCS)


def test_documentation_index_reaches_the_nested_guides() -> None:
    docs = ROOT / "docs"
    nested = {
        ROOT / name
        for name in DOCS
        if name.startswith("docs/") and (ROOT / name).parent != docs
    }
    pending = [docs / "README.md"]
    visited: set[Path] = set()
    while pending:
        page = pending.pop()
        if page in visited:
            continue
        visited.add(page)
        for target in link_targets(page.read_text(encoding="utf-8")):
            path, _, _ = target.partition("#")
            destination = (page.parent / path).resolve()
            if destination in nested:
                pending.append(destination)
    assert nested <= visited


def test_digits_and_spelled_quantities_are_hits() -> None:
    assert kinds("The study has 12 arms.") == {"digit"}
    assert kinds("Version 3.15.2 is selected.") == {"digit"}
    assert kinds("It holds three arms and five rules.") == {"small_cardinal"}
    assert kinds("About thirty patches.") == {"scale_numeral"}
    assert kinds("Twice the baseline.") == {"half_multiple"}
    assert kinds("Observed on 2026-11-25 at a later head.") == {"digit"}
    assert kinds("The share is ½.") == {"number_form"}


def test_a_hit_names_its_context() -> None:
    (hit,) = evergreen_hits("The table lists 17 rows of values.")
    assert hit.text == "17" and "lists 17 rows" in hit.context


def test_lexically_exempt_forms_are_not_hits() -> None:
    exempt = (
        "Run `python -m scripts.verify release` with `config/foraging.json`.",
        "```sh\nuv sync --frozen  # 3.15.2\n```",
        "See [the guide](docs/reproduction/current-reproduction.md#verify-a-release-candidate).",
        "<!-- generated:x -->\n| a | 12 |\n<!-- /generated:x -->",
        "<!-- a comment with 12 -->",
        "The identity $x_1 + x_2 = 1$ and \\(a^2\\) hold.",
        "\\begin{aligned}a&=1\\end{aligned}",
        "1. First step\n2. Second step",
        "## 3. Heading with a number",
        "DOI [10.1111/jeb.12010](https://doi.org/10.1111/jeb.12010).",
        "Frank (2012) and Price et al. (1972).",
        "See pp. 486–489 and Eq. (3), Section 2.1, Figure 4.",
        "*Annals of Human Genetics* **35**(4): 485–490.",
        "ORCID 0000-0001-6232-9096.",
        "Cited as “Natural selection as information”.",
        "*Nature* 12(3): 40–52 and *Genetics* 151, 1–10.",
        "*Genetics*, 12, e345.",
        "![figure](figures/a1.png)",
        "[`models/a_1.md`](../models/a_1.md) lists it.",
    )
    for content in exempt:
        assert evergreen_hits(content) == (), content


def test_exemptions_do_not_swallow_adjacent_values() -> None:
    assert kinds("DOI [10.1111/jeb.12010](x) holds 40 patches.") == {"digit"}
    assert kinds("```\n3\n```\nand 4 rows") == {"digit"}
    assert kinds("The code `a` and then 7 rules.") == {"digit"}
    assert kinds("Pandoc 3.14 and CPython 3.15.2.") == {"digit"}
    assert kinds("TeX Live 2026 is selected.") == {"digit"}
    assert kinds("GNN 5.1.0 is pinned.") == {"digit"}
    assert kinds("Figure 4 shows 20 patches.") == {"digit"}
    assert kinds("A dollar $x$ plus 9 groups.") == {"digit"}


@pytest.mark.parametrize(
    "content",
    (
        "**CPython 3.15.2** is used",
        "**TeX Live 2026** is selected",
        "as of 2026 here",
        "up to 1600 rows",
        "and 2048 draws",
        "the 1600 patches",
        "PDF 23 pages",
        "HTTP 404 was seen",
        "Figure 4 and 20 patches",
        "Section 2 holds 7 rules",
        "(Webb et al. 2025, CC BY 4.0, text)",
    ),
)
def test_citation_exemptions_are_limited_to_citation_shapes(content: str) -> None:
    assert evergreen_hits(content) != ()


def test_reader_text_removes_only_non_statements() -> None:
    text = reader_text("A `code` [link](a/b.md) <https://x.y/1> and prose 12.")
    assert "code" not in text and "a/b.md" not in text and "x.y" not in text
    assert "prose" in text and "link" in text


def test_heading_slugs_follow_github() -> None:
    assert heading_slug("Outside the GNN path") == "outside-the-gnn-path"
    assert heading_slug("9. Lineage sampling, `links`") == "9-lineage-sampling-links"
    anchors = heading_anchors("# A\n\n## A\n\n```\n# not a heading\n```\n")
    assert anchors == {"a", "a-1"}


def test_link_targets_skip_code_and_cover_references() -> None:
    content = "[a](x.md#h) `[b](y.md)` ![i](z.png)\n\n[r]: w.md\n"
    assert link_targets(content) == ("x.md#h", "z.png", "w.md")


def test_every_relative_link_and_anchor_resolves() -> None:
    assert broken_links() == ()


@pytest.fixture
def git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        monkeypatch.delenv(key, raising=False)

    def run(*args: str) -> None:
        _ = subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=tmp_path,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=30,
        )

    run("init", "--quiet", "--template=")
    return run


def test_public_links_use_the_git_index_even_after_a_build(
    tmp_path: Path, git: Callable[..., None]
) -> None:
    # Given a public guide beside a chapter whose images only exist after staging.
    sections = tmp_path / MANUSCRIPT_SECTIONS
    sections.mkdir(parents=True)
    _ = (sections / "chapter.md").write_text("![Plot](figures/plot.pdf)")
    guide = sections.parent / "README.md"
    _ = guide.write_text("[producer](<../../make plot.py>) [chapters](sections/)")
    generator = tmp_path / "make plot.py"
    _ = generator.write_text("# Source")
    _ = (tmp_path / ".gitignore").write_text("output/\n")
    git("add", ".")
    assert public_link_errors(tmp_path) == ()

    # When only Git membership is withdrawn, local bytes cannot rescue the link.
    git("rm", "--cached", "--", generator.name)
    assert generator.is_file()
    assert public_link_errors(tmp_path) == (
        "docs/manuscript/README.md: ../../make%20plot.py is not tracked",
    )
    git("add", "--", generator.name)
    assert public_link_errors(tmp_path) == ()

    # Then even a present, ignored build artifact fails as a public destination.
    (tmp_path / "output").mkdir()
    _ = (tmp_path / "output/plot.pdf").write_bytes(b"generated")
    _ = guide.write_text("[![badge](https://example.org/badge)](../../output/plot.pdf)")
    git("add", "--", "docs")
    assert public_link_errors(tmp_path) == (
        "docs/manuscript/README.md: ../../output/plot.pdf is not tracked",
    )


def test_public_skill_references_must_stay_tracked(
    tmp_path: Path, git: Callable[..., None]
) -> None:
    skill = tmp_path / "skills/example"
    target = skill / "references/guide.md"
    target.parent.mkdir(parents=True)
    _ = target.write_text("# Example")
    _ = (skill.parent / "README.md").write_text("[workflow](example/SKILL.md)")
    _ = (skill / "SKILL.md").write_text("[guide](references/guide.md)")
    git("add", ".")
    assert public_link_errors(tmp_path) == ()
    git("rm", "--cached", "--", str(target.relative_to(tmp_path)))
    assert target.is_file()
    assert public_link_errors(tmp_path) == (
        "skills/example/SKILL.md: references/guide.md is not tracked",
    )


def test_a_directory_is_navigation_but_cannot_supply_an_image(
    tmp_path: Path, git: Callable[..., None]
) -> None:
    (tmp_path / "sections").mkdir()
    _ = (tmp_path / "sections/preview.png").write_bytes(b"preview")
    page = tmp_path / "README.md"
    _ = page.write_text("[browse](sections/) ![preview](sections/preview.png)")
    git("add", ".")
    assert public_link_errors(tmp_path) == ()
    for image in ("![preview](sections/)", "![preview][p]\n\n[p]: sections/"):
        _ = page.write_text("[browse](sections/) " + image)
        git("add", "README.md")
        assert public_link_errors(tmp_path) == (
            "README.md: sections/ is not an image file",
        )


def test_public_links_keep_exact_paths_and_decoded_anchors(tmp_path: Path) -> None:
    page = tmp_path / "README.md"
    guide = tmp_path / "User Guide.md"
    _ = guide.write_text("## A title\n")
    _ = page.write_text(
        "[right](User%20Guide.md?raw=1#a%2Dtitle) [wrong](user%20Guide.md)\n"
        + "[folder](User%20Guide.md/)\n\n[figure]: <local plot.pdf>\n"
    )
    _ = (tmp_path / "local plot.pdf").write_bytes(b"local")
    tracked = frozenset((Path(page.name), Path(guide.name)))
    errors = broken_links(tmp_path, [page.name], tracked=tracked)
    assert len(errors) == 3
    assert errors[0].startswith("README.md: user%20Guide.md ")
    assert errors[1:] == (
        "README.md: User%20Guide.md/ does not exist",
        "README.md: local%20plot.pdf is not tracked",
    )


def test_broken_links_are_reported(tmp_path_factory: pytest.TempPathFactory) -> None:
    root = tmp_path_factory.mktemp("docs-root")
    (root / "docs").mkdir()
    _ = (root / "docs/a.md").write_text(
        "# Title\n\n[ok](b.md#target) [no file](gone.md) [no anchor](b.md#absent) "
        + "[self](#title) [self gone](#missing) [web](https://example.org/x)\n",
        encoding="utf-8",
    )
    _ = (root / "docs/b.md").write_text("## Target\n", encoding="utf-8")
    found = broken_links(root, ["docs/a.md"])
    assert sorted(found) == [
        "docs/a.md: #missing has no such heading",
        "docs/a.md: b.md#absent has no such heading",
        "docs/a.md: gone.md does not exist",
    ]


def test_the_counts_file_is_the_pointer_target_of_the_other_docs() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/counts.md" in readme and "docs/counts.json" in readme


@pytest.mark.parametrize(
    "content",
    (
        "The *sessions* 40 are used.",
        "A *count of the retained patches over 40 sessions* is shown.",
        "He wrote “the 40 retained patches of the study”.",
        "*Nature* 12 lists 7 rules.",
        "The *journal* 12(3) also states 9 rules.",
    ),
)
def test_italic_and_quoted_prose_keeps_its_digits_visible(content: str) -> None:
    assert "digit" in kinds(content), content


@pytest.mark.parametrize(
    "content",
    (
        "*Nature* 12(3): 40–52.",
        "*Genetics* 151, 1–10.",
        "A study in *The Annals of Statistics*.",
        "“Natural selection as information”.",
    ),
)
def test_journal_locators_and_digit_free_titles_are_exempt(content: str) -> None:
    assert evergreen_hits(content) == (), content


@pytest.mark.parametrize(
    ("content", "kind"),
    (
        ("It is a two-census benchmark.", "adjectival_cardinal"),
        ("Both workflows cancel a run.", "adjectival_cardinal"),
        ("A pair of survey reports.", "adjectival_cardinal"),
        ("A double miss is possible.", "adjectival_cardinal"),
        ("It has one inert action.", "adjectival_cardinal"),
        ("After two missed detections.", "adjectival_cardinal"),
        ("Its two negative controls.", "adjectival_cardinal"),
        ("Two observation models share it.", "adjectival_cardinal"),
        ("It is a one-step kernel.", "adjectival_cardinal"),
    ),
)
def test_counts_spelled_as_determiners_are_hits(content: str, kind: str) -> None:
    assert kind in kinds(content), content


@pytest.mark.parametrize(
    "content",
    (
        "No one can tell, and one is enough.",
        "The first is one.",
    ),
)
def test_a_pronoun_one_is_not_a_count(content: str) -> None:
    assert evergreen_hits(content) == (), content
