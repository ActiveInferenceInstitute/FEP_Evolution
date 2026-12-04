import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from synthesis.manuscript import (
    InjectionError,
    ManuscriptRegistry,
    ManuscriptValue,
    audit_template,
)
from synthesis.scholarship import ScholarshipError, render_citations

ROOT = Path(__file__).resolve().parents[1]


def test_numeric_link_labels_cannot_bypass_injection_guard() -> None:
    with pytest.raises(ScholarshipError, match="numeric"):
        render_citations("Replicates: [256](#replicates).")
    for text in ("Replicates: [256](#replicates).", "Replicates: [256][ref]."):
        with pytest.raises(InjectionError, match="numeric"):
            audit_template(text, "methods.md")


def test_values_are_injected_with_use_locations_and_provenance(tmp_path):
    registry = ManuscriptRegistry(
        (ManuscriptValue("study.n", "256", "config/experiment.json#/replicates"),)
    )
    rendered, uses = registry.render(
        "Replicates: {{study.n}}.\nAgain {{study.n}}.", "methods.md"
    )
    assert rendered == "Replicates: 256.\nAgain 256."
    assert [use.line for use in uses] == [1, 2]
    path = tmp_path / "variables.json"
    registry.write_manifest(path, uses, rendered)
    assert json.loads(path.read_text())["token_count"] == 2


@pytest.mark.parametrize(
    "template", ["N = 256", "$p_g$", r"\(p_g\)", "{{unknown}}", "{{invalid-key}}"]
)
def test_unregistered_math_numbers_and_tokens_fail(template):
    with pytest.raises(InjectionError):
        ManuscriptRegistry(()).render(template, "source.md")


def test_duplicate_registry_entries_fail():
    value = ManuscriptValue("a", "x", "source")
    with pytest.raises(InjectionError):
        ManuscriptRegistry((value, value))


def test_symbolic_citations_are_allowed_but_numbers_elsewhere_are_not():
    audit_template("As described [@friston2023].", "intro.md")
    with pytest.raises(InjectionError):
        audit_template("The study used 20 replicates [@friston2023].", "methods.md")


def test_uppercase_notation_suffix_is_valid() -> None:
    registry = ManuscriptRegistry(
        (ManuscriptValue("sym.A", "$A$", "notation registry"),)
    )
    rendered, uses = registry.render("Likelihood {{sym.A}}.", "source.md")
    assert rendered == "Likelihood $A$."
    assert uses[0].key == "sym.A"


@pytest.mark.parametrize(
    "math", [r"$\sum_{{s}} p_s$", "$$\n" + r"\sum_{{s}} p_s" + "\n$$"]
)
def test_generated_math_groups_are_not_template_tokens(math: str) -> None:
    registry = ManuscriptRegistry(
        (ManuscriptValue("eq.sum", math, "equation registry"),)
    )
    rendered, _ = registry.render("Equation: {{eq.sum}}", "source.md")
    assert rendered == "Equation: " + math


def test_registry_cannot_introduce_plain_text_unresolved_tokens() -> None:
    registry = ManuscriptRegistry(
        (ManuscriptValue("text.value", "Unresolved {{missing}}", "registry"),)
    )
    with pytest.raises(InjectionError):
        registry.render("{{text.value}}", "source.md")


def test_numbered_equations_cannot_hide_unresolved_tokens() -> None:
    value = ManuscriptValue(
        "eq.bad",
        "```{=latex}\n\\begin{equation}{{missing}}\\end{equation}\n```",
        "equation registry",
    )
    with pytest.raises(InjectionError, match="unresolved"):
        ManuscriptRegistry((value,)).render("{{eq.bad}}", "source.md")


@pytest.mark.parametrize("template", [r"\alpha", r"\frac{x}{y}", "α", "∑", "p²", "±"])
def test_raw_tex_and_unicode_math_are_rejected(template: str) -> None:
    with pytest.raises(InjectionError):
        audit_template(template, "source.md")


@pytest.fixture
def manuscript_tree(tmp_path: Path) -> tuple[Path, Path]:
    root, output = tmp_path / "source", tmp_path / "output"
    (root / "docs/manuscript/sections").mkdir(parents=True)
    (root / "config").mkdir()
    output.mkdir()
    shutil.copyfile(ROOT / "config/references.json", root / "config/references.json")
    (root / "docs/manuscript/sections/00_excluded.md").write_text("Excluded raw $12$.")
    sections = (
        ("01_intro.md", "Replicates {{study.n}} [@friston2023]."),
        ("02_methods.md", "Again {{study.n}}."),
    )
    registry = ManuscriptRegistry(
        (ManuscriptValue("study.n", "12", "configuration replicate count"),)
    )
    texts, uses = [], []
    for name, raw in sections:
        path = root / "docs/manuscript/sections" / name
        path.write_text(raw)
        text, locations = registry.render(
            render_citations(raw, root / "config/references.json"),
            "docs/manuscript/sections/" + name,
        )
        texts.append(text)
        uses.extend(locations)
    rendered = "\n\n".join(texts)
    (output / "manuscript.md").write_text(rendered)
    registry.write_manifest(output / "manuscript-variables.json", tuple(uses), rendered)
    return root, output


def run_checker(root: Path, output: Path) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        "-m",
        "scripts.check_manuscript",
        str(output),
        "--root",
        str(root),
    ]
    result = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False
    )
    (output / "checker.log").write_text(
        f"Command: {command!r}\nExit: {result.returncode}\n{result.stdout}{result.stderr}"
    )
    return result


def test_checker_reconstructs_sorted_templates_without_mutation(
    manuscript_tree: tuple[Path, Path],
) -> None:
    root, output = manuscript_tree
    manifest_before = (output / "manuscript-variables.json").read_bytes()
    rendered_before = (output / "manuscript.md").read_bytes()
    result = run_checker(root, output)
    assert result.returncode == 0, result.stderr
    assert (output / "manuscript-variables.json").read_bytes() == manifest_before
    assert (output / "manuscript.md").read_bytes() == rendered_before
    assert rendered_before == b"Replicates 12 [@friston2023].\n\nAgain 12."


@pytest.mark.parametrize(
    "suffix",
    [
        " Unknown {{missing}}.",
        " Raw $x$.",
        " Raw 19.",
        r" Raw \alpha.",
        " Raw β.",
        " {{invalid-key}}.",
        " Numeric citation [1].",
    ],
)
def test_checker_rejects_invalid_current_templates(
    manuscript_tree: tuple[Path, Path], suffix: str
) -> None:
    root, output = manuscript_tree
    path = root / "docs/manuscript/sections/02_methods.md"
    path.write_text(path.read_text() + suffix)
    result = run_checker(root, output)
    assert result.returncode == 1
    assert "Manuscript check failed" in result.stderr


def test_checker_rejects_changed_rendered_bytes(
    manuscript_tree: tuple[Path, Path],
) -> None:
    root, output = manuscript_tree
    with (output / "manuscript.md").open("ab") as stream:
        _ = stream.write(b"\n")
    result = run_checker(root, output)
    assert result.returncode == 1
    assert "Rendered manuscript differs" in result.stderr


@pytest.mark.parametrize(
    "change",
    [
        "digest",
        "uses",
        "count",
        "duplicate",
        "extra",
        "bad_type",
        "nested_extra",
        "rules",
        "version",
        "boolean_version",
        "numeric_rule",
    ],
)
def test_checker_rejects_inconsistent_manifest(
    manuscript_tree: tuple[Path, Path], change: str
) -> None:
    root, output = manuscript_tree
    path = output / "manuscript-variables.json"
    manifest = json.loads(path.read_text())
    match change:
        case "digest":
            manifest["rendered_sha256"] = "0" * 64
        case "uses":
            manifest["uses"][0]["source"] = "../outside.md"
        case "count":
            manifest["token_count"] += 1
        case "duplicate":
            manifest["variables"] *= 2
            manifest["variable_count"] = 2
        case "extra":
            manifest["extra"] = "unrecognized"
        case "bad_type":
            manifest["variables"][0]["rendered"] = 12
        case "nested_extra":
            manifest["variables"][0]["extra"] = "unrecognized"
        case "rules":
            manifest["rules"]["handwritten_math"] = True
        case "version":
            manifest["schema_version"] = 2
        case "boolean_version":
            manifest["schema_version"] = True
        case "numeric_rule":
            manifest["rules"]["handwritten_math"] = 0
    path.write_text(json.dumps(manifest))
    result = run_checker(root, output)
    assert result.returncode == 1, result.stdout


def test_checker_rejects_template_symlink_outside_root(
    manuscript_tree: tuple[Path, Path], tmp_path: Path
) -> None:
    root, output = manuscript_tree
    outside = tmp_path / "outside.md"
    outside.write_text("External template.")
    (root / "docs/manuscript/sections/03_external.md").symlink_to(outside)
    result = run_checker(root, output)
    assert result.returncode == 1
    assert "escapes source root" in result.stderr


def test_checker_rejects_missing_templates(manuscript_tree: tuple[Path, Path]) -> None:
    root, output = manuscript_tree
    (root / "docs/manuscript/sections").rename(root / "preserved_templates")
    result = run_checker(root, output)
    assert result.returncode == 1
    assert "No manuscript templates" in result.stderr
