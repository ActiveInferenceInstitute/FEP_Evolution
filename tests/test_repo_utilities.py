"""Exercise repository utilities against real isolated files and subprocesses."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from repo_utilities.generate_glossary import _ensure_glossary_file
from repo_utilities.validate_markdown import (
    collect_symbols,
    find_markdown_files,
    validate_images,
    validate_math,
    validate_refs,
)

REPO = Path(__file__).resolve().parents[1]


def glossary_env(repo: Path) -> dict[str, str]:
    """Prevent inherited glossary settings from escaping the test fixture."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("FEP_GLOSSARY_")
    }
    env["FEP_GLOSSARY_REPO_ROOT"] = str(repo)
    return env


def test_glossary_cli_uses_selected_repository(tmp_path: Path) -> None:
    # Given a source that would fail if imported instead of parsed.
    source = tmp_path / "src"
    source.mkdir()
    (source / "example.py").write_text(
        'raise RuntimeError("do not import")\ndef selected():\n    pass\n'
    )
    # When the actual CLI generates a glossary for that repository.
    result = subprocess.run(
        [sys.executable, str(REPO / "repo_utilities/generate_glossary.py")],
        cwd=tmp_path,
        env=glossary_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    # Then it documents only the selected source.
    assert result.returncode == 0, result.stderr
    table = (tmp_path / "docs/manuscript/sections/10_symbols_glossary.md").read_text()
    assert "| `example` | `selected` | function |" in table
    assert "`build_api_index`" not in table


def test_glossary_cli_overrides_paths_and_is_idempotent(tmp_path: Path) -> None:
    # Given distinct default and explicitly selected sources and output files.
    default_source = tmp_path / "src"
    default_source.mkdir()
    (default_source / "wrong.py").write_text("def wrong():\n    pass\n")
    source = tmp_path / "selected"
    source.mkdir()
    (source / "right.py").write_text("def right():\n    pass\n")
    default_output = tmp_path / "docs/manuscript/sections/10_symbols_glossary.md"
    default_output.parent.mkdir(parents=True)
    default_output.write_text("preserve default\n")
    output = tmp_path / "custom.md"
    output.write_text("# Preserve introduction\n")
    env = glossary_env(tmp_path)
    env.update(FEP_GLOSSARY_SOURCE=str(source), FEP_GLOSSARY_OUTPUT=str(output))
    command = [sys.executable, str(REPO / "repo_utilities/generate_glossary.py")]
    # When generation is repeated through the real process boundary.
    first = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False
    )
    initial = output.read_bytes()
    initial_mtime = output.stat().st_mtime_ns
    second = subprocess.run(
        command, env=env, capture_output=True, text=True, check=False
    )
    # Then the selected output is stable and the default output is untouched.
    assert first.returncode == second.returncode == 0, first.stderr + second.stderr
    assert output.read_bytes() == initial
    assert output.stat().st_mtime_ns == initial_mtime
    assert initial.startswith(b"# Preserve introduction\n")
    assert b"| `right` | `right` | function |" in initial
    assert b"`wrong`" not in initial
    assert default_output.read_text() == "preserve default\n"


def test_glossary_cli_missing_source_fails_without_output(tmp_path: Path) -> None:
    # Given a repository without a source directory.
    command = [sys.executable, str(REPO / "repo_utilities/generate_glossary.py")]
    # When generation is requested.
    result = subprocess.run(
        command, env=glossary_env(tmp_path), capture_output=True, text=True, check=False
    )
    # Then failure is visible and no misleading empty glossary is created.
    assert result.returncode == 1
    assert str(tmp_path / "src") in result.stderr
    assert not (tmp_path / "docs/manuscript/sections").exists()


def test_existing_glossary_is_preserved(tmp_path: Path) -> None:
    # Given an existing manually written glossary.
    output = tmp_path / "glossary.md"
    output.write_text("manual content")
    # When ensuring a glossary exists.
    _ensure_glossary_file(str(output))
    # Then its content is preserved.
    assert output.read_text() == "manual content"


def test_markdown_discovery_and_symbols(tmp_path: Path) -> None:
    # Given two documents and an unrelated file.
    first = tmp_path / "01_first.md"
    second = tmp_path / "02_second.md"
    first.write_text(r"\begin{equation}\label{eq:a}x\end{equation}")
    second.write_text("# Section {#section}\n")
    (tmp_path / "ignore.txt").write_text("ignored")
    # When symbols are collected from discovered Markdown.
    files = find_markdown_files(str(tmp_path))
    symbols = collect_symbols(files)
    # Then discovery is ordered and symbols span both files.
    assert files == [str(first), str(second)]
    assert symbols == ({"eq:a"}, {"section"})


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize("absolute", [True, False])
def test_image_resolution(tmp_path: Path, exists: bool, absolute: bool) -> None:
    # Given a local image reference, optionally with its target present.
    image = tmp_path / "isolated-utility-image.png"
    reference = str(image) if absolute else image.name
    document = tmp_path / "document.md"
    document.write_text(f"![figure]({reference})")
    if exists:
        image.write_bytes(b"image existence fixture")
    # When image references are resolved against real files.
    problems = validate_images([str(document)], str(tmp_path))
    # Then only absent targets fail.
    assert len(problems) == (0 if exists else 1)


@pytest.mark.parametrize(
    "content,expected_count",
    [
        (r"See \eqref{eq:known} and [section](#section)", 0),
        (r"See \eqref{eq:missing}", 1),
        ("[section](#missing)", 1),
        ("https://example.com", 1),
        ("[https://example.com](https://example.com)", 2),
        ("[Example](https://example.com)", 0),
    ],
)
def test_reference_validation(
    tmp_path: Path, content: str, expected_count: int
) -> None:
    # Given a real document with known equation and section symbols.
    document = tmp_path / "document.md"
    document.write_text(content)
    # When its references are validated.
    problems = validate_refs([str(document)], {"eq:known"}, {"section"}, str(tmp_path))
    # Then unresolved symbols and malformed links are detected.
    assert len(problems) == expected_count


@pytest.mark.parametrize(
    "content,expected_count",
    [
        (r"\begin{equation}\label{eq:a}x\end{equation}", 0),
        (r"\begin{equation}x\end{equation}", 1),
        ("$$x$$", 1),
        (r"\[x\]", 1),
        (r"\begin{equation}\label{eq:a}x\end{equation}" * 2, 1),
    ],
)
def test_math_validation(tmp_path: Path, content: str, expected_count: int) -> None:
    # Given mathematical content in a real Markdown file.
    document = tmp_path / "document.md"
    document.write_text(content)
    # When mathematical formatting is checked.
    problems = validate_math([str(document)], str(tmp_path))
    # Then valid equations pass and invalid forms fail.
    assert len(problems) == expected_count


def test_duplicate_equation_labels_across_documents(tmp_path: Path) -> None:
    # Given a repeated equation label in different documents.
    documents = [tmp_path / "one.md", tmp_path / "two.md"]
    for document in documents:
        document.write_text(r"\begin{equation}\label{eq:duplicate}x\end{equation}")
    # When both documents are validated together.
    problems = validate_math([str(path) for path in documents], str(tmp_path))
    # Then the duplicate is reported once in the second document.
    assert len(problems) == 1
    assert "two.md" in problems[0]


@pytest.mark.parametrize(
    "content,strict,expected_exit",
    [
        (None, False, 1),
        ("# Valid document", True, 0),
        ("$$x$$", False, 0),
        ("$$x$$", True, 1),
    ],
)
def test_validator_cli_in_isolated_repository(
    tmp_path: Path,
    content: str | None,
    strict: bool,
    expected_exit: int,
) -> None:
    # Given the actual validator in an isolated repository with chosen inputs.
    utilities = tmp_path / "repo_utilities"
    utilities.mkdir()
    script = utilities / "validate_markdown.py"
    shutil.copyfile(REPO / "repo_utilities/validate_markdown.py", script)
    if content is not None:
        markdown = tmp_path / "docs/manuscript/sections"
        markdown.mkdir(parents=True)
        (markdown / "document.md").write_text(content)
    command = [sys.executable, str(script)] + (["--strict"] if strict else [])
    # When the actual script runs in a fresh process.
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=False
    )
    # Then strict failures and missing inputs have the documented exit status.
    assert result.returncode == expected_exit, result.stdout + result.stderr
    assert result.stdout
    assert not result.stderr
