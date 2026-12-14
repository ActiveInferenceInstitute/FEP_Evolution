"""Check delivered SVG bytes across processes and deliberately different inputs."""

import os
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

RENDER = """
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from synthesis.figure_style import save_figure

stem, level = sys.argv[2], float(sys.argv[3])
fig, ax = plt.subplots(figsize=(2.5, 2.5))
ax.imshow([[0, level], [1, 0]], vmin=0, vmax=1, cmap="Greys")
ax.plot([0, 1], [1, 0], marker="s", color="black")
ax.set_title("Measured signal")
with mpl.rc_context({"svg.hashsalt": "caller", "svg.fonttype": "path"}):
    save_figure(fig, Path(sys.argv[1]), stem)
    assert mpl.rcParams["svg.hashsalt"] == "caller"
    assert mpl.rcParams["svg.fonttype"] == "path"
"""


def _render(directory: Path, stem: str, level: str) -> tuple[bytes, bytes]:
    subprocess.run(
        [sys.executable, "-c", RENDER, str(directory), stem, level],
        check=True,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
            "MPLBACKEND": "Agg",
        },
    )
    svg = (directory / f"{stem}.svg").read_bytes()
    png = (directory / f"{stem}.png").read_bytes()
    return svg, png


def _references(svg: bytes) -> set[str]:
    root = ElementTree.fromstring(svg)
    ids = [node.attrib["id"] for node in root.iter() if "id" in node.attrib]
    refs = set(re.findall(r'(?:url\(#|href="#)([^)"]+)', svg.decode()))
    assert len(ids) == len(set(ids)) and refs and refs <= set(ids)
    for tag in ("clipPath", "image", "text", "use"):
        assert root.find(f".//{{http://www.w3.org/2000/svg}}{tag}") is not None
    assert b"Measured signal" in svg and b"<dc:date>" not in svg
    return refs


def test_svg_identity_is_stable_and_tracks_figure_and_data(tmp_path: Path) -> None:
    first = _render(tmp_path / "first", "control", "0.5")
    second = _render(tmp_path / "second", "control", "0.5")
    assert first == second
    refs = _references(first[0])
    renamed = _render(tmp_path / "renamed", "other", "0.5")
    assert _references(renamed[0]).isdisjoint(refs)
    assert renamed[1] == first[1]
    changed = _render(tmp_path / "changed", "control", "0.8")
    assert changed[0] != first[0] and changed[1] != first[1]
