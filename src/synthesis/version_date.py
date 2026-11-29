"""The manuscript date is the committer date of the commit being built.

The date is never typed. A checkout reads it from git as the UTC day of the
``HEAD`` commit, so it depends only on the commit and not on the wall clock. A
source archive has no ``.git``; there the tracked file ``COMMIT_TIMESTAMP_FILE``
carries a ``$Format:%ct$`` placeholder that ``git archive`` fills in through the
``export-subst`` attribute. When neither source resolves, the build stops: no
other date, least of all today's, is substituted.
"""

import os
import re
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

COMMIT_TIMESTAMP_FILE: Final = Path("config/commit_timestamp.txt")
GIT_TIMEOUT_SECONDS: Final = 30
_UNIX_SECONDS: Final = re.compile(r"[1-9]\d{0,14}")


class VersionDateError(ValueError):
    """No committer date can be determined for the source being built."""


def _from_timestamp(text: str, origin: str) -> date:
    value = text.strip()
    if _UNIX_SECONDS.fullmatch(value) is None:
        raise VersionDateError(
            f"{origin} holds {value!r}, not a committer timestamp in Unix seconds"
        )
    try:
        return datetime.fromtimestamp(int(value), UTC).date()
    except (OverflowError, OSError, ValueError) as error:
        raise VersionDateError(
            f"{origin} holds an unrepresentable timestamp"
        ) from error


def _git_commit_date(root: Path) -> date:
    command = ["git", "--no-optional-locks", "log", "-1", "--format=%ct", "HEAD"]
    # Discovery must not climb above the project: a damaged .git here would
    # otherwise answer with an enclosing repository's date.
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR"}
    } | {"GIT_CEILING_DIRECTORIES": str(root.resolve().parent)}
    try:
        run = subprocess.run(
            command,
            cwd=root,
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise VersionDateError(f"git could not be run in {root}: {error}") from error
    if run.returncode != 0:
        raise VersionDateError(
            f"git could not read the HEAD commit date in {root}: {run.stderr.strip()}"
        )
    return _from_timestamp(run.stdout, "The HEAD committer date")


def _archive_commit_date(root: Path) -> date:
    path = root / COMMIT_TIMESTAMP_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise VersionDateError(
            f"{root} has no .git and no readable {COMMIT_TIMESTAMP_FILE}: {error}"
        ) from error
    if text.strip().startswith("$Format:"):
        raise VersionDateError(
            f"{COMMIT_TIMESTAMP_FILE} is an unsubstituted export-subst placeholder "
            + "and there is no .git: build from a checkout or from a git archive"
        )
    return _from_timestamp(text, str(COMMIT_TIMESTAMP_FILE))


def manuscript_date(root: Path) -> date:
    """Return the UTC day of the commit that ``root`` is a checkout or archive of.

    A directory with ``.git`` (a repository or a linked worktree) answers from
    git and never falls back, so a broken repository fails instead of quietly
    reading a stale archive stamp.
    """
    if (root / ".git").exists():
        return _git_commit_date(root)
    return _archive_commit_date(root)
