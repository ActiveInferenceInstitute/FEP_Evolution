import re
import shutil
import subprocess
from pathlib import Path

import pytest

from synthesis.bibliography import render_bibtex, validate_bibliography
from synthesis.scholarship import load_references, render_references

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ("pandoc", "bibtex", "xelatex", "pdfinfo", "pdftohtml", "pdftotext")


@pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in TOOLS),
    reason="Native PDF citation tools are required",
)
def test_native_natbib_citations_have_pdf_destinations_and_doi_links(tmp_path):
    references = load_references()
    (tmp_path / "references.bib").write_text(render_bibtex())
    (tmp_path / "paper.md").write_text(
        "\n\n".join("Reference [@" + reference.key + "]." for reference in references)
        + "\n\n# References\n\n"
        + render_references()
    )
    commands = [
        [
            "pandoc",
            "paper.md",
            "--standalone",
            "--natbib",
            "--variable=natbiboptions:authoryear,round",
            "--variable=biblio-style:plainnat",
            "--variable=colorlinks:true",
            "--include-in-header",
            str(ROOT / "scripts/manuscript_header.tex"),
            "-o",
            "paper.tex",
        ]
    ]
    commands += [
        ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "paper.tex"],
        ["bibtex", "paper"],
    ]
    commands += [
        ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "paper.tex"]
    ] * 2
    for index, command in enumerate(commands):
        result = subprocess.run(
            command, cwd=tmp_path, capture_output=True, text=True, check=False
        )
        (tmp_path / f"command-{index}.log").write_text(result.stdout + result.stderr)
        assert result.returncode == 0, result.stdout + result.stderr
    validate_bibliography(
        (tmp_path / "paper.aux").read_text(),
        tuple(reference.key for reference in references),
    )
    destinations = subprocess.run(
        ["pdfinfo", "-dests", str(tmp_path / "paper.pdf")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert all("cite." + reference.key in destinations for reference in references)
    xml = subprocess.run(
        ["pdftohtml", "-xml", "-i", "-stdout", str(tmp_path / "paper.pdf")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert all(
        'href="'
        + (
            "https://doi.org/" + reference.doi
            if reference.doi is not None
            else reference.verification_url
        )
        + '"'
        in xml
        for reference in references
    )
    assert re.search(r'<a href="[^"#]*#\d+">[^<]*(Friston|2023)', xml)
    display = subprocess.run(
        ["pdftotext", str(tmp_path / "paper.pdf"), "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    normalized = " ".join(display.split())
    assert "Da Costa et al., 2020" in normalized
    assert "Kelly, 1956" in normalized
    assert "Lewontin and Kojima, 1960" in normalized
    assert "Ken-ichi Kojima" in normalized
    assert "Jr., 1956" not in normalized
    assert "Active Inference Institute, 2023" in normalized
    assert "There were undefined" not in (tmp_path / "paper.log").read_text()


def test_manuscript_has_only_gnn_results_and_no_reference_data_surface():
    source = "\n".join(
        path.read_text()
        for path in (ROOT / "docs/manuscript/sections").glob("*.md")
        if not path.name.startswith("00_")
    )
    assert "spm" not in source.lower()
    assert "{{spm." not in source
    assert "figures/synaptic_selection.pdf" in source
    assert "figures/synaptic_sequence.pdf" in source
    assert "{{synaptic.paired_endpoint_effect}}" in source
