"""Render the actual appendix commands as inert source text."""

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from synthesis.source_lineage import ROOT

TOOLS = ("pandoc", "xelatex", "pdftotext", "pdftoppm")


@pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in TOOLS),
    reason="Native listing test requires Pandoc, XeLaTeX and Poppler",
)
def test_bash_flags_and_continuations_stay_copyable_in_black_ink(tmp_path: Path):
    # Given the actual Bash blocks, including a variable, flags and a continuation.
    source = (ROOT / "docs/manuscript/sections/11_appendix.md").read_text()
    blocks = re.findall(r"^```bash\n(.*?)^```$", source, re.MULTILINE | re.DOTALL)
    lines = [line.strip() for block in blocks for line in block.splitlines()]
    assert any(
        "PYTHONPATH=" in line and "--frozen" in line and line.endswith("\\")
        for line in lines
    )
    markdown = "\n\n".join(f"```bash\n{block}```" for block in blocks)
    (tmp_path / "sample.md").write_text(markdown)
    colors = {}
    for name, options in (
        ("pandoc", []),
        (
            "print",
            [
                "--natbib",
                "--include-in-header",
                str(ROOT / "scripts/manuscript_header.tex"),
            ],
        ),
    ):
        # When Pandoc uses its normal writer or the admitted project header.
        pdf = name + ".pdf"
        subprocess.run(
            [
                "pandoc",
                "sample.md",
                "-V",
                "geometry:margin=0.6in",
                "--pdf-engine=xelatex",
                *options,
                "-o",
                pdf,
            ],
            cwd=tmp_path,
            check=True,
        )
        text = subprocess.check_output(
            ["pdftotext", "-layout", pdf, "-"], cwd=tmp_path, text=True
        )
        assert [
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.strip().isdigit()
        ] == lines
        subprocess.run(
            ["pdftoppm", "-singlefile", "-png", "-r", "144", pdf, name],
            cwd=tmp_path,
            check=True,
        )
        with Image.open(tmp_path / (name + ".png")) as image:
            rgb = np.asarray(image.convert("RGB"))
            colors[name] = np.count_nonzero(np.ptp(rgb, axis=2) > 3)
    # Then the control detects color and the delivered listings use neutral ink.
    assert colors["pandoc"] > 0
    assert colors["print"] == 0
