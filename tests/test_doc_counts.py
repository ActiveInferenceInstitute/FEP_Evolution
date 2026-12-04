"""The counts file is generated from its sources, validated and never hand-kept."""

from pathlib import Path

import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError

from synthesis.doc_counts import (
    COUNTS_JSON,
    COUNTS_MD,
    MODEL_KINDS,
    ROOT,
    Counts,
    CountsError,
    build_counts,
    main,
    render_json,
    render_markdown,
)

_JSON = TypeAdapter(JsonValue)


def load(relative: str) -> dict[str, JsonValue]:
    value = _JSON.validate_json((ROOT / relative).read_bytes())
    assert isinstance(value, dict)
    return value


def items(value: JsonValue) -> list[JsonValue]:
    assert isinstance(value, list)
    return value


def entry(value: JsonValue) -> dict[str, JsonValue]:
    assert isinstance(value, dict)
    return value


def committed(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_committed_counts_equal_their_generated_text() -> None:
    counts = build_counts()
    assert committed(COUNTS_JSON) == render_json(counts), "run synthesis.doc_counts"
    assert committed(COUNTS_MD) == render_markdown(counts), "run synthesis.doc_counts"


def test_the_committed_json_validates_against_the_schema() -> None:
    counts = Counts.model_validate_json(committed(COUNTS_JSON), strict=True)
    assert counts == build_counts()
    assert counts.models.total == sum(counts.models.by_kind.values())
    assert counts.models.total == len(counts.models.files)


def test_the_schema_rejects_a_changed_structure() -> None:
    record = load(COUNTS_JSON)
    models = entry(record["models"])
    upstream = entry(record["upstream"])
    with pytest.raises(ValidationError):
        _ = Counts.model_validate({**record, "extra": 1}, strict=True)
    with pytest.raises(ValidationError):
        _ = Counts.model_validate(
            {**record, "models": {**models, "total": 0}}, strict=True
        )
    renamed = {**upstream, "gnn": {**entry(upstream["gnn"]), "revision": "x"}}
    with pytest.raises(ValidationError):
        _ = Counts.model_validate({**record, "upstream": renamed}, strict=True)


def test_every_model_file_has_exactly_one_kind() -> None:
    counts = build_counts()
    names = sorted(path.name for path in (ROOT / "models").glob("*.md"))
    assert [entry.file for entry in counts.models.files] == [
        f"models/{name}" for name in names
    ]
    assert {entry.kind for entry in counts.models.files} <= set(MODEL_KINDS)
    assert set(counts.models.by_kind) == set(MODEL_KINDS)
    gaussian = [
        e for e in counts.models.files if e.kind == "FinitePhaseGaussianObservationHMM"
    ]
    assert [e.file for e in gaussian] == ["models/synaptic_sequence.md"]


def test_a_model_without_a_known_section_is_refused(tmp_path: Path) -> None:
    mirror(tmp_path, (ROOT / ".python-version").read_text(encoding="utf-8").strip())
    _ = (tmp_path / "models/odd.md").write_text("## GNNSection\nUnknownKind\n")
    with pytest.raises(CountsError, match="odd.md"):
        _ = build_counts(tmp_path)
    _ = (tmp_path / "models/odd.md").write_text("# no section here\n")
    with pytest.raises(CountsError, match="odd.md"):
        _ = build_counts(tmp_path)


def test_counts_follow_the_real_sources() -> None:
    counts = build_counts()
    lean = (ROOT / "formal/Evolution.lean").read_text("utf-8")
    pins = load("config/upstream_sources.json")
    assert counts.manuscript.sections == len(
        items(load("config/manuscript_order.json")["sections"])
    )
    assert counts.manuscript.references == len(
        items(load("config/references.json")["references"])
    )
    assert counts.upstream.gnn.revision == entry(pins["gnn"])["revision"]
    assert counts.upstream.fep_formal.version == entry(pins["fep_formal"])["version"]
    assert counts.formal.theorems >= lean.count("\ntheorem ")
    assert counts.formal.unfinished_proofs == 0
    assert counts.sources.test_files == len(list((ROOT / "tests").glob("test_*.py")))
    assert counts.software.python == (ROOT / ".python-version").read_text().strip()


def test_thresholds_are_the_scalars_of_the_config_files() -> None:
    counts = build_counts()
    foraging = load("config/foraging.json")
    assert counts.thresholds["foraging.json"]["ridge"] == foraging["ridge"]
    assert "tau_bounds_s" not in counts.thresholds["foraging.json"]
    assert all("schema_version" not in found for found in counts.thresholds.values())


def test_measured_table_counts_come_from_the_provenance_record() -> None:
    counts = build_counts()
    record = load("data/empirical/webb2025_provenance.json")
    comparison = entry(record["authors_comparison"])
    assert counts.foraging.patches_kept == record["patches_kept"]
    assert counts.foraging.table_sessions == comparison["table_sessions"]
    assert counts.foraging.table_patches == counts.foraging.patches_kept


def mirror(root: Path, python: str) -> None:
    """A minimal tree holding the sources of the counts file."""
    for relative in (
        "config",
        "models",
        "docs/manuscript/sections",
        "tests",
        "scripts",
        "src/synthesis",
    ):
        (root / relative).mkdir(parents=True)
    for source in (ROOT / "config").glob("*.json"):
        _ = (root / "config" / source.name).write_bytes(source.read_bytes())
    for source in (ROOT / "models").glob("*.md"):
        _ = (root / "models" / source.name).write_bytes(source.read_bytes())
    (root / "data/empirical").mkdir(parents=True)
    provenance = "data/empirical/webb2025_provenance.json"
    _ = (root / provenance).write_bytes((ROOT / provenance).read_bytes())
    (root / "formal").mkdir()
    _ = (root / "formal/Evolution.lean").write_text(
        "theorem a : True := trivial\nlemma b : True := trivial\ndef c := 1\n",
        encoding="utf-8",
    )
    for placeholder in (
        "docs/manuscript/sections/a.md",
        "tests/test_a.py",
        "scripts/a.py",
        "src/synthesis/a.py",
    ):
        _ = (root / placeholder).write_text("", encoding="utf-8")
    _ = (root / ".python-version").write_text(python + "\n", encoding="utf-8")


def test_the_python_pin_and_the_software_record_must_agree(tmp_path: Path) -> None:
    mirror(tmp_path, "0.0.0")
    with pytest.raises(CountsError, match="Python pin"):
        _ = build_counts(tmp_path)


def test_main_writes_both_files_and_then_only_what_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mirror(tmp_path, (ROOT / ".python-version").read_text(encoding="utf-8").strip())
    assert main(tmp_path) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"rewrote {COUNTS_JSON}",
        f"rewrote {COUNTS_MD}",
    ]
    counts = Counts.model_validate_json((tmp_path / COUNTS_JSON).read_bytes())
    assert (
        counts.formal.theorems,
        counts.formal.lemmas,
        counts.formal.definitions,
    ) == (
        1,
        1,
        1,
    )
    assert main(tmp_path) == 0
    assert capsys.readouterr().out == ""
    _ = (tmp_path / COUNTS_MD).write_text("stale\n", encoding="utf-8")
    assert main(tmp_path) == 0
    assert capsys.readouterr().out == f"rewrote {COUNTS_MD}\n"
