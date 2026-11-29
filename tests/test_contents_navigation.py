import shutil
import subprocess
from pathlib import Path

import pytest
from pypdf import PdfReader

from synthesis.publication import PublicationError
from synthesis.visual_references import validate_rendered_contents

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    shutil.which("xelatex") is None, reason="Native XeLaTeX is required"
)
def test_native_contents_links_main_details_and_compacts_supplement(
    tmp_path: Path,
) -> None:
    header = ROOT / "scripts/manuscript_header.tex"
    fixture = (
        r"""\documentclass[11pt]{article}
\usepackage{xcolor,natbib}
\usepackage[colorlinks=true,linkcolor=red,linktoc=all]{hyperref}
\usepackage{bookmark}
\input{"""
        + header.as_posix()
        + r"""}
\begin{document}
Cover\newpage Concordance one\newpage Concordance two\newpage Concordance three\newpage
\fepTableOfContents\clearpage
\section{Manuscript part}\subsection{Domain heading}\subsubsection{Body detail}
\clearpage\fepBeginSupplementContents\appendix
\section{Supplement part}\subsection{Supplement overview}\subsubsection{Supplement detail}
\end{document}
"""
    )
    _ = (tmp_path / "outline.tex").write_text(fixture)
    for _ in range(2):
        run = subprocess.run(
            ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "outline.tex"],
            cwd=tmp_path,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
    pdf = tmp_path / "outline.pdf"
    contents = (tmp_path / "outline.toc").read_text()
    validate_rendered_contents(contents, pdf)
    reader = PdfReader(pdf, strict=True)
    printed = reader.pages[4].extract_text()
    assert "Body detail" in printed
    assert "Supplement overview" in printed
    assert "Supplement detail" not in printed
    assert "Body detail" in repr(reader.outline)
    assert "Supplement detail" not in repr(reader.outline)
    without_boundary = contents.replace(r"\fepCompactSupplementContents", "")
    with pytest.raises(PublicationError, match="supplement boundary"):
        validate_rendered_contents(without_boundary, pdf)
    shifted_page = contents.replace(
        "{6}{subsubsection.1.1.1}", "{7}{subsubsection.1.1.1}"
    )
    assert contents != shifted_page
    with pytest.raises(PublicationError, match="wrong page: subsubsection.1.1.1"):
        validate_rendered_contents(shifted_page, pdf)


@pytest.mark.skipif(
    shutil.which("xelatex") is None, reason="Native XeLaTeX is required"
)
@pytest.mark.parametrize(
    ("separator", "accepted"), [(r"\clearpage", True), ("", False)]
)
def test_front_matter_may_precede_but_not_share_the_contents_page(
    tmp_path: Path, separator: str, accepted: bool
) -> None:
    header = ROOT / "scripts/manuscript_header.tex"
    fixture = (
        r"""\documentclass[11pt]{article}
\usepackage{xcolor,natbib}
\usepackage[colorlinks=true,linkcolor=red,linktoc=all]{hyperref}
\usepackage{bookmark}
\input{"""
        + header.as_posix()
        + r"""}
\begin{document}
Cover\newpage Concordance one\newpage Concordance two\newpage Concordance three\newpage
\section*{Abstract}\addcontentsline{toc}{section}{Abstract}Written abstract."""
        + separator
        + r"""
\fepTableOfContents\clearpage
\section{Manuscript part}\subsection{Domain heading}\subsubsection{Body detail}
\clearpage\fepBeginSupplementContents\appendix
\section{Supplement part}\subsection{Supplement overview}\subsubsection{Supplement detail}
\end{document}
"""
    )
    _ = (tmp_path / "outline.tex").write_text(fixture)
    for _ in range(2):
        run = subprocess.run(
            ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "outline.tex"],
            cwd=tmp_path,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert run.returncode == 0, run.stdout + run.stderr
    contents = (tmp_path / "outline.toc").read_text()
    if accepted:
        # The abstract occupies physical page five and the contents page six.
        validate_rendered_contents(contents, tmp_path / "outline.pdf")
    else:
        with pytest.raises(PublicationError, match="does not precede"):
            validate_rendered_contents(contents, tmp_path / "outline.pdf")
