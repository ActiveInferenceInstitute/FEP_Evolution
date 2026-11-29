"""The manuscript date is the UTC day of the built commit, never the wall clock."""

import os
import subprocess
import tarfile
from datetime import date
from pathlib import Path

import pytest

from synthesis.version_date import (
    COMMIT_TIMESTAMP_FILE,
    VersionDateError,
    manuscript_date,
)

ROOT = Path(__file__).resolve().parents[1]
# 23:30 on 1 March at UTC-5 is already 2 March in UTC.
LATE_LOCAL_COMMIT = "2026-03-01T23:30:00-05:00"
LATE_LOCAL_UTC_DAY = date.fromisoformat("2026-03-02")
# The same instant, as the Unix seconds that ``%ct`` prints.
LATE_LOCAL_SECONDS = "1772425800"
PLACEHOLDER = "$Format:%ct$\n"


def _git(repository: Path, *arguments: str, when: str | None = None) -> None:
    environment = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }
    if when is not None:
        environment["GIT_COMMITTER_DATE"] = when
        environment["GIT_AUTHOR_DATE"] = when
    _ = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
        timeout=30,
    )


def _repository(path: Path, when: str) -> Path:
    path.mkdir()
    _git(path, "init", "--quiet", "--template=")
    (path / COMMIT_TIMESTAMP_FILE).parent.mkdir()
    _ = (path / COMMIT_TIMESTAMP_FILE).write_text(PLACEHOLDER)
    _ = (path / ".gitattributes").write_text(f"{COMMIT_TIMESTAMP_FILE} export-subst\n")
    _git(path, "add", ".")
    _git(path, "commit", "--quiet", "-m", "commit", when=when)
    return path


def test_checkout_reads_the_utc_committer_day_from_git(tmp_path: Path) -> None:
    repository = _repository(tmp_path / "repository", LATE_LOCAL_COMMIT)
    assert manuscript_date(repository) == LATE_LOCAL_UTC_DAY


def test_a_later_commit_moves_the_date_and_the_clock_does_not(
    tmp_path: Path,
) -> None:
    repository = _repository(tmp_path / "repository", "2026-01-05T12:00:00+00:00")
    assert manuscript_date(repository) == date.fromisoformat("2026-01-05")
    (repository / "note.txt").write_text("x")
    _git(repository, "add", ".")
    _git(repository, "commit", "--quiet", "-m", "next", when="2026-02-06T00:00:00Z")
    assert manuscript_date(repository) == date.fromisoformat("2026-02-06")


def test_git_archive_fills_the_placeholder_and_the_archive_resolves(
    tmp_path: Path,
) -> None:
    repository = _repository(tmp_path / "repository", LATE_LOCAL_COMMIT)
    archive = tmp_path / "source.tar"
    _git(repository, "archive", "--format=tar", "-o", str(archive), "HEAD")
    unpacked = tmp_path / "unpacked"
    with tarfile.open(archive) as bundle:
        bundle.extractall(unpacked, filter="data")
    assert not (unpacked / ".git").exists()
    stamp = (unpacked / COMMIT_TIMESTAMP_FILE).read_text().strip()
    assert stamp == LATE_LOCAL_SECONDS
    assert manuscript_date(unpacked) == LATE_LOCAL_UTC_DAY


def test_substituted_stamp_without_git_resolves_to_the_utc_day(
    tmp_path: Path,
) -> None:
    (tmp_path / COMMIT_TIMESTAMP_FILE).parent.mkdir()
    _ = (tmp_path / COMMIT_TIMESTAMP_FILE).write_text(LATE_LOCAL_SECONDS + "\n")
    assert manuscript_date(tmp_path) == LATE_LOCAL_UTC_DAY


def test_unsubstituted_placeholder_without_git_fails_loudly(tmp_path: Path) -> None:
    (tmp_path / COMMIT_TIMESTAMP_FILE).parent.mkdir()
    _ = (tmp_path / COMMIT_TIMESTAMP_FILE).write_text(PLACEHOLDER)
    with pytest.raises(VersionDateError, match="unsubstituted"):
        manuscript_date(tmp_path)


def test_no_git_and_no_stamp_file_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(VersionDateError, match="no .git"):
        manuscript_date(tmp_path)


@pytest.mark.parametrize("text", ["", "not a number\n", "0\n", "-5\n", "2026-03-02\n"])
def test_a_malformed_stamp_fails_loudly(tmp_path: Path, text: str) -> None:
    (tmp_path / COMMIT_TIMESTAMP_FILE).parent.mkdir()
    _ = (tmp_path / COMMIT_TIMESTAMP_FILE).write_text(text)
    with pytest.raises(VersionDateError, match="timestamp"):
        manuscript_date(tmp_path)


def test_a_broken_repository_never_falls_back_to_the_archive_stamp(
    tmp_path: Path,
) -> None:
    (tmp_path / COMMIT_TIMESTAMP_FILE).parent.mkdir()
    _ = (tmp_path / COMMIT_TIMESTAMP_FILE).write_text(LATE_LOCAL_SECONDS + "\n")
    (tmp_path / ".git").mkdir()
    with pytest.raises(VersionDateError, match="git could not"):
        manuscript_date(tmp_path)


def test_a_repository_without_commits_fails_loudly(tmp_path: Path) -> None:
    _git(tmp_path, "init", "--quiet", "--template=")
    with pytest.raises(VersionDateError, match="git could not"):
        manuscript_date(tmp_path)


def test_project_tracks_the_placeholder_and_its_export_attribute() -> None:
    assert (ROOT / COMMIT_TIMESTAMP_FILE).read_text() == PLACEHOLDER
    attributes = (ROOT / ".gitattributes").read_text().splitlines()
    assert f"{COMMIT_TIMESTAMP_FILE} export-subst" in attributes
