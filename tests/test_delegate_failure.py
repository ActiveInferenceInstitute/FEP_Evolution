import subprocess
from pathlib import Path

import pytest

from scripts.classical_evolutionary_algorithms import run_delegate


def test_delegate_failure_propagates_status_and_stderr(tmp_path: Path, capfd):
    script = tmp_path / "failing.py"
    script.write_text(
        "import sys\nsys.stderr.write('deliberate delegate failure\\n')\nsys.exit(7)\n"
    )
    with pytest.raises(subprocess.CalledProcessError) as error:
        run_delegate(str(script), str(tmp_path))
    assert error.value.returncode == 7
    assert "deliberate delegate failure" in capfd.readouterr().err
