"""The release gate reserves its destination and fails closed."""

import os
import sys
from pathlib import Path

import pytest

from scripts import verify


def test_release_requires_a_fresh_explicit_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Set FEP_OUTPUT_DIR"):
        verify._fresh_output({})
    existing = tmp_path / "release"
    existing.mkdir()
    retained = existing / "receipt.json"
    retained.write_text("prior evidence")
    with pytest.raises(FileExistsError):
        verify._fresh_output({"FEP_OUTPUT_DIR": str(existing)})
    assert retained.read_text() == "prior evidence"
    fresh = tmp_path / "next"
    assert verify._fresh_output({"FEP_OUTPUT_DIR": str(fresh)}) == fresh.resolve()


def test_worktree_hash_binds_root_documents_and_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    document = tmp_path / "WORKFLOW.md"
    document.write_text("original")
    link = tmp_path / "guide"
    link.symlink_to("WORKFLOW.md")
    paths = {"WORKFLOW.md", "guide"}
    first = verify._worktree_hash(paths)
    document.write_text("edited")
    assert verify._worktree_hash(paths) != first
    document.write_text("original")
    link.unlink()
    link.symlink_to("./WORKFLOW.md")
    assert verify._worktree_hash(paths) != first


def test_failed_child_retains_log_and_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="quality exited 3"):
        verify._stage(
            "quality",
            [sys.executable, "-c", "print('validation failed'); raise SystemExit(3)"],
            os.environ.copy(),
            tmp_path,
        )
    assert (tmp_path / "quality.txt").read_text().strip() == "validation failed"
    assert not (tmp_path / "release-gate.json").exists()


def test_gate_does_not_inherit_pytest_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k skip_everything")
    monkeypatch.setenv("PYTEST_PLUGINS", "extra_plugin")
    monkeypatch.setattr(sys, "argv", ["verify", "release"])
    received = []

    def release(env: dict[str, str]) -> None:
        received.append(env)

    monkeypatch.setattr(verify, "_release", release)
    verify.main()
    assert len(received) == 1
    assert "PYTEST_ADDOPTS" not in received[0]
    assert "PYTEST_PLUGINS" not in received[0]
