"""Read-only controls exercise mixed evidence with no biological inference."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from scripts.check_receipt import REQUIRED_OUTPUTS
from scripts.study_scope import describe
from synthesis.foraging_report import STUDY, TABLE
from synthesis.study_scope import build_scope


@pytest.fixture
def mixed_run():
    sources = {TABLE: sha256(b"measured patch fixture").hexdigest()}
    outputs = {name: sha256(name.encode()).hexdigest() for name in REQUIRED_OUTPUTS}
    return {
        "success": True,
        "local_sources": sources,
        "outputs": outputs,
        "scope": build_scope(sources, outputs).model_dump(mode="json"),
    }


def test_measured_medians_and_simulated_controls_have_distinct_warrants(
    tmp_path: Path, mixed_run
):
    # Given a receipt that binds both a measured input and a mixed study report.
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(mixed_run))
    before = path.read_bytes()
    # When an offline consumer reads it, every entry points at the indicated digest.
    studies = json.loads(describe(path))["studies"]
    assert path.read_bytes() == before
    assert len(studies) == len({s["study"] for s in studies})
    for study in studies:
        for row in study["results"]:
            assert row["sha256"] == mixed_run[row["inventory"]][row["path"]]
    # Then observed and simulated residence medians do not receive the same label.
    study = next(s for s in studies if s["study"] == STUDY)
    classes = {row["result"]: row["kind"] for row in study["results"]}
    assert classes == {
        "derived patch table": "measured_behavior",
        "/summary/counts": "measured_behavior",
        "/summary/kfold_within_animal": "held_out_behavior",
        "/summary/leave_one_animal_out": "held_out_behavior",
        "/summary/recovery": "simulation",
        "/summary/simulated_median_check/observed_median_s": "measured_behavior",
        "/summary/simulated_median_check/censored/median_s": "simulation",
        "/summary/simulated_median_check/extended/median_s": "simulation",
    }


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "duplicate",
        "duplicate-result",
        "missing-result",
        "measured",
        "fitness",
        "unrelated",
        "misbound",
        "version",
        "malformed",
        "absent",
        "extra",
    ],
)
def test_invalid_claims_do_not_pass_index_inspection(
    tmp_path: Path, mixed_run, change: str
):
    # Given plausible syntax with a single false or missing claim.
    scope = mixed_run["scope"]
    studies = scope["studies"]
    study = next(s for s in studies if s["study"] == STUDY)
    results = study["results"]
    recovery = next(r for r in results if r["result"] == "/summary/recovery")
    match change:
        case "missing":
            studies.remove(study)
        case "duplicate":
            studies.append(study)
        case "duplicate-result":
            results.append(recovery)
        case "missing-result":
            results.remove(recovery)
        case "measured":
            recovery["kind"] = "measured_behavior"
        case "fitness":
            study["scope"] = "Evidence for heritable fitness"
        case "unrelated":
            recovery.update(
                path="manuscript.pdf", sha256=mixed_run["outputs"]["manuscript.pdf"]
            )
        case "misbound":
            mixed_run["local_sources"][TABLE] = "a" * 64
        case "version":
            scope["schema_version"] = True
        case "malformed":
            recovery["sha256"] = "short"
        case "absent":
            mixed_run["outputs"].pop(recovery["path"])
        case "extra":
            recovery["fitness"] = True
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(mixed_run))
    # When read even in historical mode, the altered index must fail.
    with pytest.raises(ValueError):
        describe(path, historical=True)


@pytest.mark.parametrize(
    "legacy", [{}, {"scope": "finite synthetic model; no empirical validation"}]
)
def test_history_never_backfills_a_scope(tmp_path: Path, legacy):
    path = tmp_path / "old.json"
    original = json.dumps({"success": True, **legacy}).encode()
    path.write_bytes(original)
    with pytest.raises(ValueError):
        describe(path)
    assert "Per-study evidence is absent" in describe(path, historical=True)
    assert path.read_bytes() == original


def test_duplicate_json_names_fail_before_parsing(tmp_path: Path):
    path = tmp_path / "receipt.json"
    path.write_text('{"success":true,"scope":{},"scope":"legacy"}')
    with pytest.raises(ValueError, match="Duplicate receipt field: scope"):
        describe(path, historical=True)
