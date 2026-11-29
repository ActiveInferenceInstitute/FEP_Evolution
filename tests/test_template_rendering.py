"""Negative source/output controls; no substitute renderer can certify a PDF."""

import json
import marshal
import struct
import subprocess
import sys
from hashlib import sha256
from importlib.machinery import SourceFileLoader
from importlib.util import MAGIC_NUMBER, cache_from_source
from pathlib import Path
from types import ModuleType

import pytest

from synthesis.publication import (
    COVER_CAPTION,
    COVER_HEIGHT_FRACTION,
    PublicationConfig,
    cover_colophon_tex,
    load_publication,
)
from synthesis.source_admission import UpstreamError
from synthesis.template_rendering import TemplateRenderError, render_with_template

type _NativeFailureInputs = tuple[Path, Path, Path, Path, Path, PublicationConfig]


def _git(root, *arguments):
    return subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Template negative-control fixture",
            "-c",
            "user.email=template-fixture@example.invalid",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.fsmonitor=false",
            *arguments,
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )


@pytest.fixture
def native_failure_fixture(tmp_path, monkeypatch):
    """An admitted negative-control provider deliberately emits no native PDF."""
    # Keep host security/transport configuration intact. Repository selectors
    # must not redirect these entirely local temporary Git operations.
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_COMMON_DIR",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in tuple(sys.modules):
        if name == "infrastructure" or name.startswith("infrastructure."):
            monkeypatch.delitem(sys.modules, name)
    root = tmp_path / "template-source"
    package = root / "infrastructure/rendering"
    package.mkdir(parents=True)
    (root / "infrastructure/__init__.py").write_text("")
    (package / "__init__.py").write_text(
        "from dataclasses import dataclass\nfrom pathlib import Path\n"
        "@dataclass\nclass RenderingConfig:\n"
        "    manuscript_dir: str\n    figures_dir: str\n    output_dir: str\n"
        "    pdf_dir: str\n    latex_compiler: str\n    pandoc_path: str\n"
        "class RenderManager:\n"
        "    def __init__(self, config):\n        self.config = config\n"
        "    def render_combined_pdf(self, sources, manuscript, name):\n"
        "        if (Path(__file__).parent / 'unlisted_probe.py').is_file():\n"
        "            from . import unlisted_probe\n"
        "        return Path(self.config.pdf_dir) / 'fep_evolution_combined.pdf'\n"
    )
    owners = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*.py")
    }
    _git(root, "init", "--quiet", "--initial-branch=fixture")
    _git(root, "add", "--", "infrastructure")
    _git(root, "commit", "--quiet", "-m", "Admit the deliberate missing-output control")
    revision = _git(root, "rev-parse", "HEAD").stdout.strip()
    manifest = tmp_path / "template-source.json"
    manifest.write_text(
        json.dumps({"template": {"revision": revision, "sha256": owners}})
    )
    output = tmp_path / "retained-run"
    (output / "figures").mkdir(parents=True)
    (output / "figures/graphical_abstract.pdf").write_bytes(
        b"negative-control input resource"
    )
    (output / "references.bib").write_text(
        "@article{negative,title={Negative control},year={2026}}\n"
    )
    preamble = tmp_path / "preamble.md"
    preamble.write_text(
        "# Legacy opening\n```latex\n\\usepackage{amsmath}\n\\usepackage{bm}\n"
    )
    header = tmp_path / "header.tex"
    header.write_text(
        "\\usepackage{needspace}\n\\renewcommand{\\maketitle}{}\n"
        "\\ifdefined\\symbfit\\let\\boldsymbol\\symbfit\\fi\n"
    )
    publication = load_publication(Path(__file__).resolve().parents[1])
    yield root, manifest, output, preamble, header, publication
    for name in tuple(sys.modules):
        if name == "infrastructure" or name.startswith("infrastructure."):
            sys.modules.pop(name)


def _render(fixture):
    root, manifest, output, preamble, header, publication = fixture
    return render_with_template(
        output,
        "# A hydrated body\n\nNo scientific execution is claimed by this negative control.\n",
        publication,
        root,
        preamble_path=preamble,
        header_path=header,
        template_manifest=manifest,
    )


def test_wrong_head_cannot_reach_native_rendering(native_failure_fixture):
    manifest = native_failure_fixture[1]
    selection = json.loads(manifest.read_text())
    selection["template"]["revision"] = "0" * 40
    manifest.write_text(json.dumps(selection))
    with pytest.raises(UpstreamError, match="revision mismatch"):
        _render(native_failure_fixture)
    assert not (native_failure_fixture[2] / "template-project").exists()


def test_changed_owner_bytes_cannot_reach_native_rendering(native_failure_fixture):
    source = native_failure_fixture[0] / "infrastructure/rendering/__init__.py"
    source.write_text(source.read_text() + "\n# changed after selection\n")
    with pytest.raises(UpstreamError, match="SHA256 mismatch"):
        _render(native_failure_fixture)
    assert not (native_failure_fixture[2] / "template-project").exists()


def test_missing_native_pdf_cannot_emit_exports_or_a_success_receipt(
    native_failure_fixture,
):
    with pytest.raises(TemplateRenderError, match="no valid PDF"):
        _render(native_failure_fixture)
    output = native_failure_fixture[2]
    assert not (output / "manuscript.pdf").exists()
    assert not (output / "template-rendering.json").exists()
    staged = output / "template-project/manuscript"
    preamble = (staged / "preamble.md").read_text()
    assert preamble.count("```latex") == 1 and preamble.endswith("```\n")
    assert "\\usepackage{amsmath}" in preamble
    assert "\\usepackage{bm}" not in preamble
    assert "\\ifdefined\\symbfit\\let\\boldsymbol\\symbfit\\fi" in preamble
    assert "\\renewcommand{\\maketitle}{}" not in preamble
    configuration = json.loads((staged / "config.yaml").read_text())
    assert (
        configuration["paper"]["cover"]["image"]
        == "../output/figures/graphical_abstract.pdf"
    )
    assert configuration["paper"]["cover"]["alt"] == COVER_CAPTION
    assert r"\def\fepCoverCaptionText{" + COVER_CAPTION + "}" in preamble
    assert (
        r"\def\fepCoverColophonText{"
        + cover_colophon_tex(native_failure_fixture[5])
        + "}"
        in preamble
    )
    assert configuration["rendering"]["cover_height_fraction"] == COVER_HEIGHT_FRACTION
    assert configuration["rendering"]["figure_height_fraction"] == 0.78


def test_lazy_native_exports_are_resolved_under_source_admission(
    native_failure_fixture: _NativeFailureInputs,
) -> None:
    root, manifest, output, _, _, _ = native_failure_fixture
    source = root / "infrastructure/rendering/__init__.py"
    implementation = source.with_name("_implementation.py")
    _ = implementation.write_bytes(source.read_bytes())
    _ = source.write_text(
        "from importlib import import_module\n"
        "def __getattr__(name):\n"
        "    if name not in {'RenderingConfig', 'RenderManager'}:\n"
        "        raise AttributeError(name)\n"
        "    value = getattr(import_module('._implementation', __name__), name)\n"
        "    globals()[name] = value\n"
        "    return value\n"
    )
    _ = _git(root, "add", "--", "infrastructure")
    _ = _git(root, "commit", "--quiet", "-m", "Expose renderer factories lazily")
    revision = _git(root, "rev-parse", "HEAD").stdout.strip()
    owners = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*.py")
    }
    _ = manifest.write_text(
        json.dumps({"template": {"revision": revision, "sha256": owners}})
    )

    with pytest.raises(TemplateRenderError, match="no valid PDF"):
        _ = _render(native_failure_fixture)

    assert not (output / "template-rendering.json").exists()


def test_matching_poisoned_pyc_cannot_execute_during_native_render(
    native_failure_fixture: _NativeFailureInputs,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = native_failure_fixture[0] / "infrastructure/__init__.py"
    marker = tmp_path / "poisoned-bytecode-ran"
    payload = f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n"
    # The standard timestamp header matches the admitted .py size and mtime.
    # Disable the write path in the control to isolate the cache-read behavior.
    monkeypatch.setattr(sys, "pycache_prefix", None)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    metadata = source.stat()
    header = MAGIC_NUMBER + struct.pack(
        "<III", 0, int(metadata.st_mtime) & 0xFFFFFFFF, metadata.st_size & 0xFFFFFFFF
    )
    cache = Path(cache_from_source(str(source)))
    cache.parent.mkdir()
    code = compile(payload, str(source), "exec", dont_inherit=True)
    poisoned = header + marshal.dumps(code)
    _ = cache.write_bytes(poisoned)
    probe_name = "_template_bytecode_control"
    SourceFileLoader(probe_name, str(source)).exec_module(ModuleType(probe_name))
    assert marker.read_text() == "ran"
    marker.unlink()

    with pytest.raises(TemplateRenderError, match="no valid PDF"):
        _ = _render(native_failure_fixture)

    assert not marker.exists()
    assert cache.read_bytes() == poisoned


def test_unlisted_lazy_template_import_is_refused_before_side_effects(
    native_failure_fixture: _NativeFailureInputs,
    tmp_path: Path,
) -> None:
    root, _, output, _, _, _ = native_failure_fixture
    unlisted = root / "infrastructure/rendering/unlisted_probe.py"
    marker = tmp_path / "unlisted-module-ran"
    _ = unlisted.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n"
    )
    previous_meta_path = tuple(sys.meta_path)
    previous_directory = Path.cwd()

    with pytest.raises(UpstreamError) as refusal:
        _ = _render(native_failure_fixture)

    assert not marker.exists()
    assert str(refusal.value) == (
        "Unlisted native template module: infrastructure.rendering.unlisted_probe"
    )
    assert tuple(sys.meta_path) == previous_meta_path
    assert Path.cwd() == previous_directory
    assert not any(
        name == "infrastructure" or name.startswith("infrastructure.")
        for name in tuple(sys.modules)
    )
    assert not (output / "template-rendering.json").exists()


def test_preloaded_template_namespace_is_refused_even_with_admitted_filename(
    native_failure_fixture: _NativeFailureInputs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root, _, output, _, _, _ = native_failure_fixture
    preloaded = ModuleType("infrastructure")
    preloaded.__file__ = str(root / "infrastructure/__init__.py")
    monkeypatch.setitem(sys.modules, "infrastructure", preloaded)

    with pytest.raises(
        UpstreamError, match="Preloaded native template module: infrastructure"
    ):
        _ = _render(native_failure_fixture)

    assert sys.modules["infrastructure"] is preloaded
    assert not (output / "template-project").exists()


@pytest.mark.parametrize(
    ("selector", "value"),
    [("SOURCE_DATE_EPOCH", "0"), ("TEMPLATE_DETERMINISTIC", " Yes ")],
)
def test_unqualified_deterministic_worker_refuses_before_staging(
    native_failure_fixture: _NativeFailureInputs,
    monkeypatch: pytest.MonkeyPatch,
    selector: str,
    value: str,
) -> None:
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    monkeypatch.delenv("TEMPLATE_DETERMINISTIC", raising=False)
    monkeypatch.setenv(selector, value)
    _, _, output, _, _, _ = native_failure_fixture
    previous = output / "manuscript.pdf"
    _ = previous.write_bytes(b"previous retained render")

    with pytest.raises(TemplateRenderError, match="deterministic PDF worker"):
        _ = _render(native_failure_fixture)

    assert previous.read_bytes() == b"previous retained render"
    assert not (output / "template-project").exists()
    assert not (output.parent / ".template-render-history").exists()
