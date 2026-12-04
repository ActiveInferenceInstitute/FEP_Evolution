"""Render a private study through the admitted external template implementation."""

import importlib
import json
import os
import re
import shutil
import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final, Protocol, runtime_checkable
from uuid import uuid4

from .manuscript_structure import MANUSCRIPT_PREAMBLE
from .publication import (
    COVER_CAPTION,
    COVER_HEIGHT_FRACTION,
    PublicationConfig,
    cover_colophon_tex,
    tex_text,
)
from .source_admission import SourceReceipt, UpstreamError, verify_source
from .template_source_imports import admitted_template_imports

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
RENDER_PATHS: Final = (
    "template-project",
    "template-rendering.json",
    "template-original-body.md",
    "manuscript.pdf",
    "manuscript.tex",
    "manuscript.aux",
    "manuscript.log",
    "manuscript.bbl",
    "manuscript.blg",
    "manuscript.toc",
    "manuscript.out",
    "bibtex.log",
    "template-native-tools.json",
)


class TemplateRenderError(RuntimeError):
    """Native source identity, resources or actual output were unavailable."""


@dataclass(frozen=True, slots=True)
class TemplateRenderReceipt:
    """Actual native execution inputs, imported owners and unmodified artifacts."""

    source: SourceReceipt
    manifest_sha256: str
    native_modules: tuple[tuple[str, str, str], ...]
    inputs: tuple[tuple[str, str], ...]
    native_artifacts: tuple[tuple[str, str], ...]
    exported_artifacts: tuple[tuple[str, str], ...]


class _NativeConfig(Protocol):
    manuscript_dir: str
    figures_dir: str
    output_dir: str
    pdf_dir: str


class _ConfigFactory(Protocol):
    def __call__(
        self,
        *,
        manuscript_dir: str,
        figures_dir: str,
        output_dir: str,
        pdf_dir: str,
        latex_compiler: str,
        pandoc_path: str,
    ) -> _NativeConfig: ...


class _CombinedRenderer(Protocol):
    def render_combined_pdf(
        self,
        source_files: list[Path],
        manuscript_dir: Path,
        project_name: str,
    ) -> Path: ...


class _ManagerFactory(Protocol):
    def __call__(self, config: _NativeConfig) -> _CombinedRenderer: ...


@runtime_checkable
class _TemplateExports(Protocol):
    RenderingConfig: _ConfigFactory
    RenderManager: _ManagerFactory


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _retire_previous_render(output: Path) -> Path | None:
    """Move only exact renderer-owned paths outside the current receipt tree."""
    previous: list[Path] = []
    for name in RENDER_PATHS:
        path = output / name
        if path.is_symlink():
            raise TemplateRenderError(f"Refusing to retire a symlink: {path}")
        if path.exists():
            valid = path.is_dir() if name == "template-project" else path.is_file()
            if not valid:
                raise TemplateRenderError(
                    f"Unexpected renderer-owned path type: {path}"
                )
            previous.append(path)
    if not previous:
        return None
    history = output.parent / ".template-render-history"
    for directory in (history, history / output.name):
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise TemplateRenderError(f"Unsafe render-history directory: {directory}")
        directory.mkdir(exist_ok=True)
    retired = history / output.name / uuid4().hex
    retired.mkdir(exist_ok=False)
    for path in previous:
        target = retired / path.name
        if path.is_symlink() or target.exists() or target.is_symlink():
            raise TemplateRenderError(
                "Render retirement paths changed before preservation"
            )
        _ = path.rename(target)
    return retired


@contextmanager
def _native_context(working: Path) -> Generator[None]:
    previous_path, previous_directory = sys.path.copy(), Path.cwd()
    previous_bytecode = sys.dont_write_bytecode
    previous_environment = os.environ.get("PYTHONDONTWRITEBYTECODE")
    try:
        sys.dont_write_bytecode = True
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        os.chdir(working)
        yield
    finally:
        sys.path[:] = previous_path
        os.chdir(previous_directory)
        sys.dont_write_bytecode = previous_bytecode
        if previous_environment is None:
            _ = os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
        else:
            os.environ["PYTHONDONTWRITEBYTECODE"] = previous_environment


def _stage_figures(output: Path, destination: Path) -> tuple[tuple[str, str], ...]:
    destination.mkdir(parents=True)
    files: dict[str, str] = {}
    for relative in ("figures", "atlas/figures"):
        for path in sorted((output / relative).glob("*")):
            if path.suffix.lower() not in {".pdf", ".png", ".svg", ".jpg", ".jpeg"}:
                continue
            if path.is_symlink() or not path.is_file():
                raise TemplateRenderError(
                    f"Figure is not an independent regular file: {path}"
                )
            digest = _hash(path)
            if path.name in files and files[path.name] != digest:
                raise TemplateRenderError(
                    f"Flattened figure filename collision: {path.name}"
                )
            if path.name not in files:
                _ = shutil.copyfile(path, destination / path.name)
                if _hash(destination / path.name) != digest or _hash(path) != digest:
                    raise TemplateRenderError(
                        f"Figure changed while being retained: {path.name}"
                    )
                files[path.name] = digest
    if "graphical_abstract.pdf" not in files:
        raise TemplateRenderError(
            "Native cover requires retained graphical_abstract.pdf"
        )
    return tuple(sorted(files.items()))


def _stage_inputs(
    output: Path,
    content: str,
    publication: PublicationConfig,
    manuscript: Path,
    preamble: Path,
    header: Path,
) -> tuple[tuple[str, str], ...]:
    if r"\begin{titlepage}" in content or re.search(
        r"\{\{[a-z][A-Za-z0-9_.]*\}\}", content
    ):
        raise TemplateRenderError(
            "Template input must be hydrated body content without a cover"
        )
    figures = _stage_figures(output, manuscript.parent / "output/figures")
    body = content
    for name, _ in figures:
        for prefix in ("atlas/figures/", "figures/"):
            body = body.replace(
                "(" + prefix + name + ")", "(../output/figures/" + name + ")"
            )
            body = body.replace(
                "{" + prefix + name + "}", "{../output/figures/" + name + "}"
            )
    blocks = [
        match.group(1)
        for match in re.finditer(
            r"(?ms)^```[ \t]*latex[ \t]*\n(.*?)(?:^```[ \t]*$|\Z)",
            preamble.read_text(),
        )
    ]
    if not blocks:
        raise TemplateRenderError("A fenced LaTeX mathematical preamble is required")
    math_lines: list[str] = [
        line
        for block in blocks
        for line in block.splitlines()
        if re.fullmatch(
            r"\\usepackage\{(?:graphicx|amsmath|amssymb|newunicodechar)\}",
            line.strip(),
        )
        or line.strip().startswith(r"\newunicodechar{")
    ]
    if r"\usepackage{amsmath}" not in math_lines:
        raise TemplateRenderError("Source preamble does not declare amsmath")
    header_text = re.sub(
        r"(?m)^\s*\\renewcommand\{\\maketitle\}\{\}\s*$", "", header.read_text()
    )
    _ = (manuscript / "preamble.md").write_text(
        "```latex\n"
        + "\n".join(math_lines)
        + "\n"
        + header_text
        + "\n"
        + r"\def\fepCoverCaptionText{"
        + tex_text(COVER_CAPTION)
        + "}\n"
        + r"\def\fepCoverColophonText{"
        + cover_colophon_tex(publication)
        + "}\n"
        + r"\setcitestyle{authoryear,round}"
        + "\n```\n"
    )
    configuration = {
        "paper": {
            "title": publication.title,
            "subtitle": publication.subtitle,
            "date": publication.version_date.isoformat(),
            "cover": {
                "image": "../output/figures/graphical_abstract.pdf",
                "alt": COVER_CAPTION,
            },
        },
        "publication": {"doi": publication.doi},
        "authors": [
            {
                "name": publication.author,
                "affiliations": publication.affiliations,
                "email": publication.email,
                "orcid": publication.orcid,
            }
        ],
        "metadata": {
            "documentclass": "article",
            "fontsize": publication.font_size,
            # The template adds a 6 mm foot skip beneath the body.
            "geometry": (
                f"margin={publication.margin_mm}mm,"
                f"bottom={max(10, publication.margin_mm)}mm"
            ),
            "language": "en",
        },
        "rendering": {
            "section_breaks": False,
            "include_date": True,
            "cover_height_fraction": COVER_HEIGHT_FRACTION,
            "figure_height_fraction": 0.78,
        },
    }
    _ = (manuscript / "config.yaml").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2) + "\n"
    )
    _ = (manuscript / "body.md").write_text(body)
    _ = (output / "template-original-body.md").write_text(content)
    _ = shutil.copyfile(output / "references.bib", manuscript / "references.bib")
    inputs: list[tuple[str, str]] = [
        ("preamble-source", _hash(preamble)),
        ("header-source", _hash(header)),
        ("original-body", sha256(content.encode()).hexdigest()),
        (
            "publication-config",
            sha256(publication.model_dump_json().encode()).hexdigest(),
        ),
    ]
    inputs.extend(
        (path.relative_to(output).as_posix(), _hash(path))
        for path in sorted(manuscript.iterdir())
        if path.is_file()
    )
    inputs.extend(
        ("template-project/output/figures/" + name, digest) for name, digest in figures
    )
    return tuple(inputs)


def render_with_template(
    output: Path,
    content: str,
    publication: PublicationConfig,
    template_root: Path,
    *,
    preamble_path: Path = PROJECT_ROOT / MANUSCRIPT_PREAMBLE,
    header_path: Path = PROJECT_ROOT / "scripts/manuscript_header.tex",
    template_manifest: Path = PROJECT_ROOT / "config/template_source.json",
) -> TemplateRenderReceipt:
    """Run the admitted native combined renderer and retain original artifacts.

    Call from a fresh subprocess to avoid other projects' infrastructure imports.
    The caller supplies already injected body text and retained references/figures.
    No template files, source environments, or upstream dependencies are changed.
    """
    epoch = os.environ.get("SOURCE_DATE_EPOCH", "").strip()
    deterministic = os.environ.get("TEMPLATE_DETERMINISTIC", "").strip().lower()
    if epoch or deterministic in {"1", "true", "yes", "on"}:
        raise TemplateRenderError(
            "The template's deterministic PDF worker is outside the admitted "
            + "Python import scope; unset SOURCE_DATE_EPOCH and TEMPLATE_DETERMINISTIC"
        )
    output, template_root = output.resolve(), template_root.resolve()
    preamble_path, header_path = preamble_path.resolve(), header_path.resolve()
    template_manifest = template_manifest.resolve()
    source = verify_source(template_root, "template", template_manifest)
    manifest_hash = _hash(template_manifest)
    with admitted_template_imports(source) as importer:
        _ = _retire_previous_render(output)
        project = output / "template-project"
        manuscript, native_pdf_dir = project / "manuscript", project / "output/pdf"
        manuscript.mkdir(parents=True, exist_ok=False)
        inputs = _stage_inputs(
            output, content, publication, manuscript, preamble_path, header_path
        )
        with _native_context(project):
            api = importlib.import_module("infrastructure.rendering")
            # Current template versions resolve these factories on first access.
            # The runtime protocol checks static attributes after they are cached.
            if (
                not hasattr(api, "RenderingConfig")
                or not hasattr(api, "RenderManager")
                or not isinstance(api, _TemplateExports)
            ):
                raise TemplateRenderError(
                    "Admitted template lacks its public rendering API"
                )
            imported = importer.module_owners()
            if not any(name == "infrastructure.rendering" for name, _, _ in imported):
                raise TemplateRenderError(
                    "Native rendering export has no admitted module origin"
                )
            configuration = api.RenderingConfig(
                manuscript_dir=str(manuscript),
                figures_dir=str(project / "output/figures"),
                output_dir=str(project / "output"),
                pdf_dir=str(native_pdf_dir),
                latex_compiler="xelatex",
                pandoc_path="pandoc",
            )
            manager = api.RenderManager(configuration)
            pdf = manager.render_combined_pdf(
                [manuscript / "body.md"], manuscript, "fep_evolution"
            )
            if pdf.resolve() != native_pdf_dir / "fep_evolution_combined.pdf":
                raise TemplateRenderError(
                    "Native renderer returned an unexpected PDF path"
                )
            origins = importer.module_owners()
    if (
        verify_source(template_root, "template", template_manifest) != source
        or _hash(template_manifest) != manifest_hash
    ):
        raise UpstreamError(
            "Template source or selection changed during native rendering"
        )
    if (
        not pdf.is_file()
        or pdf.is_symlink()
        or pdf.stat().st_size < 1000
        or not pdf.read_bytes().startswith(b"%PDF-")
    ):
        raise TemplateRenderError("Native template renderer produced no valid PDF")
    native_files: dict[str, Path] = {".pdf": pdf}
    for suffix in (".tex", ".aux", ".log", ".bbl", ".blg", ".toc", ".out"):
        path = native_pdf_dir / ("_combined_manuscript" + suffix)
        if suffix == ".out" and not path.exists():
            continue
        if not path.is_file() or path.is_symlink():
            raise TemplateRenderError(
                f"Native compiled artifact is missing: {path.name}"
            )
        native_files[suffix] = path
    native_artifacts: list[tuple[str, str]] = []
    exported: list[tuple[str, str]] = []
    for suffix, original in native_files.items():
        target = output / ("manuscript" + suffix)
        if target.exists():
            raise TemplateRenderError(
                f"Refusing to replace a retained compiled artifact: {target}"
            )
        _ = shutil.copyfile(original, target)
        digest = _hash(original)
        if _hash(target) != digest:
            raise TemplateRenderError(
                "Native artifact copy does not preserve original bytes"
            )
        native_artifacts.append((original.relative_to(output).as_posix(), digest))
        exported.append((target.name, digest))
    bibliography_log = output / "bibtex.log"
    if bibliography_log.exists():
        raise TemplateRenderError("Refusing to replace a retained BibTeX log")
    _ = shutil.copyfile(native_files[".blg"], bibliography_log)
    if _hash(bibliography_log) != _hash(native_files[".blg"]):
        raise TemplateRenderError("BibTeX log copy does not preserve native bytes")
    exported.append((bibliography_log.name, _hash(bibliography_log)))
    receipt = TemplateRenderReceipt(
        source, manifest_hash, origins, inputs, tuple(native_artifacts), tuple(exported)
    )
    _ = (output / "template-rendering.json").write_text(
        json.dumps(asdict(receipt), indent=2) + "\n"
    )
    return receipt
