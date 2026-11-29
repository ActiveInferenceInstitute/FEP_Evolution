"""The standalone bindings bootstrap reports readiness only after every step passes."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "actinf_varsynth/python_bindings/setup.py"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bindings_bootstrap", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bootstrap(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = _load()
    # Behavioral doubles: nothing is installed, linked or executed.
    monkeypatch.setattr(module, "install_requirements", lambda: True)
    monkeypatch.setattr(module, "check_lean_library", lambda: None)
    monkeypatch.setattr(module, "test_import", lambda: True)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return module


def test_failed_binding_tests_withhold_the_readiness_banner(
    bootstrap: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(bootstrap, "run_tests", lambda: False)
    assert bootstrap.main() is False
    output = capsys.readouterr().out
    assert "ready to use" not in output and "completed successfully" not in output


def test_readiness_is_reported_only_after_all_steps_pass(
    bootstrap: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(bootstrap, "run_tests", lambda: True)
    assert bootstrap.main() is True
    assert "ready to use" in capsys.readouterr().out


def test_bootstrap_paths_do_not_depend_on_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load()
    calls: list[list[str]] = []

    def record(command: list[str]) -> int:
        calls.append(command)
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module.subprocess, "check_call", record)
    assert module.install_requirements() is True
    assert calls[0][-1] == str(SCRIPT.parent / "requirements.txt")
    assert Path(calls[0][-1]).is_file()
