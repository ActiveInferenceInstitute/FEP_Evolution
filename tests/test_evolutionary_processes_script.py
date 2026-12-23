"""The legacy layout must import when executed directly (``__package__ is None``)."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_evolutionary_processes_runs_as_a_script():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "phylogenetic" / "evolutionary_processes.py"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert "AttributeError" not in proc.stderr
