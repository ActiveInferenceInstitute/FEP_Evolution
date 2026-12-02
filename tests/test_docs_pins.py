"""Pins, versions and dates restated in the reproduction docs come from sources."""

import re
from pathlib import Path

import pytest
from pydantic import JsonValue, TypeAdapter

from synthesis.doc_counts import build_counts
from synthesis.doc_gate import GENERATED_BLOCK, owned_docs

ROOT = Path(__file__).resolve().parents[1]

DOCS = (
    "README.md",
    "AGENTS.md",
    "formal/README.md",
    "data/empirical/README.md",
    "docs/guides/how-to-use.md",
    "docs/development/architecture.md",
    "docs/development/workflow.md",
    "docs/guides/examples-showcase.md",
    "docs/reproduction/current-upstream-citations.md",
    "docs/reproduction/ontology-concordance.md",
    "docs/reproduction/current-reproduction.md",
    "docs/development/native-ci.md",
    "docs/development/type-checking.md",
    "docs/reproduction/gnn-current-integration.md",
    "docs/manuscript/template-rendering.md",
    "docs/research/methods/biological-settings.md",
)
VERSION = re.compile(r"(?<![\w.])v?\d+\.\d+\.\d+(?:\.\d+)*[a-z]?(?![\w])")
COMMIT = re.compile(r"(?<![\w])(?=[0-9a-f]*\d)[0-9a-f]{7,64}(?![\w])")
DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_JSON = TypeAdapter(JsonValue)


def _strings(value: JsonValue) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


def source_text() -> str:
    """Every string in the configuration registries plus the pinned workflow files."""
    parts: list[str] = []
    for path in sorted((ROOT / "config").glob("*.json")):
        parts.extend(_strings(_JSON.validate_json(path.read_bytes())))
    parts.extend(
        _strings(
            _JSON.validate_json((ROOT / "docs/rg-source-provenance.json").read_bytes())
        )
    )
    parts.append((ROOT / ".python-version").read_text(encoding="utf-8"))
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        parts.append(path.read_text(encoding="utf-8"))
    return "\n".join(parts)


def unsourced_pins(text: str, sources: str) -> list[str]:
    """Version, commit and date literals in ``text`` that no source contains."""
    missing: list[str] = []
    for pattern in (VERSION, COMMIT, DATE):
        for match in pattern.finditer(text):
            literal = match.group()
            bare = literal[1:] if pattern is VERSION and literal[0] == "v" else literal
            prefix = re.compile(r"(?<![0-9a-f])" + re.escape(bare))
            found = bare in sources or (pattern is COMMIT and prefix.search(sources))
            if not found:
                missing.append(literal)
    return missing


def test_unsourced_pin_detection_has_a_positive_and_a_negative_case() -> None:
    sources = (
        'version "3.15.2" at 0123456789abcdef0123456789abcdef01234567 on 2026-11-08'
    )
    assert unsourced_pins("CPython 3.15.2 and 2026-11-08.", sources) == []
    assert unsourced_pins("Commit `0123456`.", sources) == []
    assert unsourced_pins("CPython 3.15.3.", sources) == ["3.15.3"]
    assert unsourced_pins("Commit `fedcba9`.", sources) == ["fedcba9"]
    assert unsourced_pins("Observed 2026-11-09.", sources) == ["2026-11-09"]


@pytest.mark.parametrize("name", DOCS)
def test_restated_pins_exist_in_a_source_of_truth(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert unsourced_pins(text, source_text()) == []


COUNT_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
]
MODEL_COUNT = re.compile(
    r"\b(?P<count>\d+|"
    + "|".join(COUNT_WORDS)
    + r")\s+"
    + r"(?P<kind>authored|categorical)\s+(?:GNN\s+)?(?:models?|files?)\b",
    re.IGNORECASE,
)
COUNT_DOCS = (
    "README.md",
    "AGENTS.md",
    *(
        path.relative_to(ROOT).as_posix()
        for path in sorted((ROOT / "docs").rglob("*.md"))
    ),
)


def stated_model_counts(text: str) -> list[tuple[str, int]]:
    """Each ``<count> authored|categorical model|file`` statement as (kind, count)."""
    found: list[tuple[str, int]] = []
    for match in MODEL_COUNT.finditer(text):
        word = match["count"].lower()
        value = int(word) if word.isdigit() else COUNT_WORDS.index(word)
        found.append((match["kind"].lower(), value))
    return found


def model_counts() -> dict[str, int]:
    """Authored files in ``models/`` and the share that author actions, from the counts."""
    models = build_counts().models
    return {
        "authored": models.total,
        "categorical": models.by_kind["ActInfPOMDP"],
    }


def test_model_count_statements_have_positive_and_negative_cases() -> None:
    text = (
        "The eight authored files and 5 categorical models, but two observation models."
    )
    assert stated_model_counts(text) == [("authored", 8), ("categorical", 5)]
    assert stated_model_counts("seven authored GNN models") == [("authored", 7)]
    assert stated_model_counts("two survey models and four files") == []
    assert model_counts()["authored"] > model_counts()["categorical"] > 0
    assert "synaptic_sequence.md" in {
        path.name for path in (ROOT / "models").glob("*.md")
    }


@pytest.mark.parametrize("name", COUNT_DOCS)
def test_stated_model_counts_equal_the_authored_set(name: str) -> None:
    expected = model_counts()
    text = (ROOT / name).read_text(encoding="utf-8")
    wrong = [
        (kind, count)
        for kind, count in stated_model_counts(text)
        if count != expected[kind]
    ]
    assert wrong == [], f"{name} restates {wrong}; the source of truth is {expected}"


FULL_COMMIT = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])")


def hand_copied_commits(text: str) -> list[str]:
    """Full commit identifiers outside generated blocks, link targets included."""
    return FULL_COMMIT.findall(GENERATED_BLOCK.sub(" ", text))


def test_hand_copied_commit_detection_has_both_cases() -> None:
    commit = "0123456789abcdef0123456789abcdef01234567"
    link = f"[file](https://github.com/o/r/blob/{commit}/a.py)"
    assert hand_copied_commits(link) == [commit]
    generated = f"<!-- generated:x -->\n{link}\n<!-- /generated:x -->"
    assert hand_copied_commits(generated) == []
    assert hand_copied_commits("`0123456` and " + "f" * 64) == []


@pytest.mark.parametrize("name", owned_docs())
def test_owned_docs_restate_no_full_commit_by_hand(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert hand_copied_commits(text) == [], (
        f"{name} copies a pin; link the generated block instead"
    )
