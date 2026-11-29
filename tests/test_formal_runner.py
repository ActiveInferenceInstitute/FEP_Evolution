"""Exercise the formal runner's real missing-dependency failure paths."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.run_lean_build import (
    compiled_artifact_hashes,
    lean_from_environment,
    project_imports,
    theorem_inventory,
    validate_project_closure,
    validate_source_profile,
)

ROOT = Path(__file__).resolve().parents[1]


def test_theorem_and_lemma_inventory_requires_individual_reports():
    assert theorem_inventory(
        "theorem first : True := trivial\nlemma second : True := trivial\n"
    ) == ("Evolution.first", "Evolution.second")
    with pytest.raises(ValueError, match="Duplicate"):
        theorem_inventory(
            "theorem duplicate : True := trivial\nlemma duplicate : True := trivial\n"
        )
    with pytest.raises(ValueError, match="No downstream"):
        theorem_inventory("def unrelated := 0\n")


def test_auxiliary_lean_objects_are_bound_and_cannot_be_silently_omitted(
    tmp_path: Path,
):
    public = tmp_path / "Evolution.olean"
    public.write_bytes(b"downstream object")
    imports = tmp_path / "imports/FepSketches"
    imports.mkdir(parents=True)
    names = (
        "finite_probability.olean",
        "finite_probability.olean.private",
        "finite_probability.olean.server",
        "finite_probability.ir",
        "finite_probability.ir.sig",
    )
    for name in names:
        (imports / name).write_bytes(name.encode())
    initial = compiled_artifact_hashes(tmp_path, ("finite_probability",))
    private = imports / "finite_probability.olean.private"
    private.write_bytes(b"different private elaboration object")
    changed = compiled_artifact_hashes(tmp_path, ("finite_probability",))
    assert initial.keys() == changed.keys()
    assert len(initial) == 6
    assert (
        initial["imports/FepSketches/finite_probability.olean.private"]
        != changed["imports/FepSketches/finite_probability.olean.private"]
    )
    (imports / "finite_probability.ir.sig").unlink()
    with pytest.raises(ValueError, match="Missing or linked"):
        compiled_artifact_hashes(tmp_path, ("finite_probability",))


def test_compiled_artifact_cannot_be_replaced_with_an_external_link(tmp_path: Path):
    external = tmp_path / "outside.olean"
    external.write_bytes(b"reused object")
    (tmp_path / "Evolution.olean").symlink_to(external)
    with pytest.raises(ValueError, match="Missing or linked"):
        compiled_artifact_hashes(tmp_path, ())


def test_missing_upstream_fails(tmp_path):
    env = os.environ.copy()
    env.pop("FEP_FORMAL_ROOT", None)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_lean_build.py"),
            "--output-dir",
            str(tmp_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    receipt = json.loads((tmp_path / "summary.json").read_text())
    assert receipt["success"] is False
    assert "dependencies are required" in receipt["error"]


def test_nonexistent_upstream_fails(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_lean_build.py"),
            str(tmp_path / "missing"),
            "--output-dir",
            str(tmp_path / "receipt"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    receipt = json.loads((tmp_path / "receipt/summary.json").read_text())
    assert receipt["success"] is False
    assert "No such file" in receipt["error"]


def test_project_closure_reads_public_and_ordinary_imports():
    assert project_imports(
        "module\npublic import FepSketches.first\nimport FepSketches.second\n"
        "public import Mathlib.Data.Real.Basic\n-- import FepSketches.not_real\n"
    ) == ("first", "second")
    validate_project_closure(
        {"first": "module", "second": "public import FepSketches.first\n"}
    )


def test_undeclared_project_cache_cannot_supply_an_import():
    with pytest.raises(ValueError, match="Unpinned project import"):
        validate_project_closure({"consumer": "public import FepSketches.hidden\n"})


def test_dependency_must_be_rebuilt_before_its_consumer():
    with pytest.raises(ValueError, match="not built before"):
        validate_project_closure(
            {"consumer": "public import FepSketches.later\n", "later": "module"}
        )


def test_current_formal_profile_declares_its_complete_canonical_closure():
    pin = json.loads((ROOT / "config/upstream_sources.json").read_text())["fep_formal"]
    validate_source_profile(pin)


@pytest.mark.parametrize(
    "field,value",
    [
        ("modules", ["finite_probability"]),
        ("lean_toolchain", "leanprover/lean4:v4.0.0"),
        ("mathlib_revision", "0" * 40),
    ],
)
def test_partial_or_incompatible_profiles_cannot_be_admitted(field, value):
    pin = json.loads((ROOT / "config/upstream_sources.json").read_text())["fep_formal"]
    pin[field] = value
    with pytest.raises(ValueError, match="manifest"):
        validate_source_profile(pin)


def test_legacy_resource_owner_does_not_replace_a_canonical_owner():
    pin = json.loads((ROOT / "config/upstream_sources.json").read_text())["fep_formal"]
    canonical = "src/fep_formal/formal/finite_probability.lean"
    pin["sha256"]["src/fep_lean/formal/finite_probability.lean"] = pin["sha256"].pop(
        canonical
    )
    with pytest.raises(ValueError, match="canonical/workspace owner"):
        validate_source_profile(pin)


def test_occupied_output_is_preserved_and_refused(tmp_path):
    receipt = tmp_path / "summary.json"
    original = '{"success": true, "historical": true}\n'
    receipt.write_text(original)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_lean_build.py"),
            "--output-dir",
            str(tmp_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1 and "occupied formal output" in result.stderr
    assert receipt.read_text() == original


def test_lean_environment_is_absent_without_configured_keys(monkeypatch):
    monkeypatch.delenv("FEP_FORMAL_LEAN_BIN", raising=False)
    monkeypatch.delenv("FEP_LEAN_BIN", raising=False)
    assert lean_from_environment() is None


def test_canonical_lean_setting_is_used(monkeypatch):
    monkeypatch.setenv("FEP_FORMAL_LEAN_BIN", "/canonical/lean")
    monkeypatch.delenv("FEP_LEAN_BIN", raising=False)
    assert lean_from_environment() == "/canonical/lean"


def test_legacy_lean_setting_remains_explicitly_deprecated(monkeypatch):
    monkeypatch.delenv("FEP_FORMAL_LEAN_BIN", raising=False)
    monkeypatch.setenv("FEP_LEAN_BIN", "/legacy/lean")
    with pytest.warns(FutureWarning, match="FEP_LEAN_BIN is deprecated"):
        assert lean_from_environment() == "/legacy/lean"


@pytest.mark.parametrize("canonical", ["/canonical/lean", ""])
def test_canonical_presence_wins_even_when_empty(monkeypatch, canonical):
    monkeypatch.setenv("FEP_FORMAL_LEAN_BIN", canonical)
    monkeypatch.setenv("FEP_LEAN_BIN", "/legacy/lean")
    with pytest.warns(
        FutureWarning, match="FEP_FORMAL_LEAN_BIN takes precedence"
    ) as observed:
        assert lean_from_environment() == canonical
    assert "/legacy/lean" not in str(observed[0].message)
