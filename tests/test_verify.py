"""The release gate reserves its destination and fails closed."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from scripts import verify
from synthesis.atlas_report import current_values
from synthesis.frontmatter import CONCORDANCE_PAGES, graphical_abstract_block
from synthesis.manuscript_structure import MANUSCRIPT_PREAMBLE
from synthesis.publication import load_publication
from synthesis.template_rendering import _stage_inputs

type _Stage = tuple[Path, str, dict[str, str], dict[str, str]]
_FIGURE = "![A matrix [[a, b], [c, d]].](figures/result.pdf){#fig:result}"
_LINK = "[reproduction supplement](#computational-reproduction)"
_PROSE = (
    f"See the {_LINK}.\n\nReturn to the {_LINK}.\n\n"
    "## Reproduction {#computational-reproduction}\n\n"
    "## Records {#foraging-reproduction}\n\n"
    "`[example](#absent)`\n\n"
    "```md\n## Example {#computational-reproduction}\n[example](#absent)\n```"
)


def test_release_requires_a_fresh_explicit_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Set FEP_OUTPUT_DIR"):
        verify._fresh_output({})
    existing = tmp_path / "release"
    existing.mkdir()
    retained = existing / "receipt.json"
    retained.write_text("prior evidence")
    with pytest.raises(FileExistsError):
        verify._fresh_output({"FEP_OUTPUT_DIR": str(existing)})
    assert retained.read_text() == "prior evidence"
    fresh = tmp_path / "next"
    assert verify._fresh_output({"FEP_OUTPUT_DIR": str(fresh)}) == fresh.resolve()


@pytest.fixture
def stage(tmp_path: Path) -> _Stage:
    """Prepare real Template inputs, without claiming a compiled artifact."""
    root = verify.ROOT
    output = tmp_path.resolve()
    manuscript = output / "template-project/manuscript"
    manuscript.mkdir(parents=True)
    atlas = [v for v in current_values(root) if v.key.startswith("fig.atlas.")]
    source = "\n\n".join(
        [
            "{{document.cover}}",
            "{{document.graphical_abstracts}}",
            "{{document.synthesis_break}}",
            _FIGURE,
            _PROSE,
            *("{{" + v.key + "}}" for v in atlas),
        ]
    )
    body = "\n\n".join(
        [
            graphical_abstract_block(),
            "```{=latex}\n\\clearpage\n```",
            _FIGURE,
            _PROSE,
            *(v.rendered for v in atlas),
        ]
    )
    cover = "\\includegraphics{figures/graphical_abstract.pdf}\n\n"
    (output / "manuscript.md").write_text(cover + body)
    (output / "references.bib").write_text("")
    for name in [
        "figures/graphical_abstract.pdf",
        "figures/result.pdf",
        *(f"figures/{stem}.pdf" for stem, _ in CONCORDANCE_PAGES),
        *(v.source.partition(";")[0] for v in atlas),
    ]:
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    inputs = dict(
        _stage_inputs(
            output,
            body,
            load_publication(root),
            manuscript,
            root / MANUSCRIPT_PREAMBLE,
            root / "scripts/manuscript_header.tex",
        )
    )
    outputs = {
        path.relative_to(output).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in output.rglob("*")
        if path.is_file()
    }

    return output, source, inputs, outputs


def test_staged_links_require_the_actual_template_inputs(stage: _Stage) -> None:
    # Given a valid stage, withdraw each target without touching the producer copy.
    output, _, inputs, _ = stage
    verify._check_staged_links(*stage)
    names = [name for name in inputs if name.startswith("template-project/")]
    assert "template-project/output/figures/result.pdf" in names
    for name in names:
        if not name.endswith((".pdf", "/body.md", "/config.yaml")):
            continue
        path = output / name
        held = path.rename(output / path.name)
        with pytest.raises(RuntimeError, match=name):
            verify._check_staged_links(*stage)
        held.rename(path)
        # The bytes alone cannot replace the native input binding.
        digest = inputs.pop(name)
        with pytest.raises(RuntimeError, match=name):
            verify._check_staged_links(*stage)
        inputs[name] = digest
        verify._check_staged_links(*stage)


def _rewrite(stage: _Stage, name: str, text: str) -> None:
    output, _, inputs, outputs = stage
    (output / name).write_text(text)
    key = "original-body" if name == "template-original-body.md" else name
    outputs[name] = sha256(text.encode()).hexdigest()
    if key in inputs:
        inputs[key] = outputs[name]


def test_rehashed_bodies_must_retain_the_opening_concordance_target(
    stage: _Stage,
) -> None:
    verify._check_staged_links(*stage)
    first = CONCORDANCE_PAGES[0][1]
    for name in ("template-original-body.md", "template-project/manuscript/body.md"):
        text = (stage[0] / name).read_text()
        _, target, remainder = text.partition(r"\hypertarget{" + first + "}{}\n")
        assert target
        _rewrite(stage, name, remainder)
    with pytest.raises(RuntimeError, match="template-original-body.md"):
        verify._check_staged_links(*stage)


@pytest.mark.parametrize(
    ("scope", "before", "after"),
    (
        ("staged", _LINK, "supplement"),
        ("staged", _LINK, "[supplement](#foraging-reproduction)"),
        ("staged", "Return to", "Unrelated text next to"),
        ("rendered", _LINK, "supplement"),
        ("rendered", _LINK, "[supplement](#foraging-reproduction)"),
        ("authored", _LINK, "[supplement](#missing)"),
        ("authored", "{#computational-reproduction}", ""),
        ("authored", "{#foraging-reproduction}", "{#computational-reproduction}"),
    ),
)
def test_staged_prose_retains_each_link_and_its_explicit_heading(
    stage: _Stage, scope: str, before: str, after: str
) -> None:
    output, source, inputs, outputs = stage
    verify._check_staged_links(*stage)
    names = ["template-project/manuscript/body.md"]
    if scope != "staged":
        names.extend(("template-original-body.md", "manuscript.md"))
    if scope == "authored":
        source = source.replace(before, after, 1)
    for name in names:
        text = (output / name).read_text()
        assert before in text
        _rewrite(stage, name, text.replace(before, after, 1))
    with pytest.raises(RuntimeError, match="navigation|fragment|body.md"):
        verify._check_staged_links(output, source, inputs, outputs)


def test_rehashed_bodies_cannot_lose_or_redirect_authored_links(stage: _Stage) -> None:
    output, _, inputs, outputs = stage
    config = "template-project/manuscript/config.yaml"
    previous = (output / config).read_text()
    for field in ("cover", "date"):
        changed = json.loads(previous)
        if field == "cover":
            changed["paper"]["cover"]["image"] = "../output/figures/result.pdf"
        else:
            changed["paper"]["date"] = "1900-01-01"
        _rewrite(stage, config, json.dumps(changed))
        with pytest.raises(RuntimeError, match=field):
            verify._check_staged_links(*stage)
    _rewrite(stage, config, previous)
    staged = "template-project/manuscript/body.md"
    text = (output / staged).read_text()
    _rewrite(
        stage,
        staged,
        text.replace("../output/figures/result.pdf", "figures/result.pdf"),
    )
    with pytest.raises(RuntimeError, match="body.md"):
        verify._check_staged_links(*stage)
    # Missing the same link everywhere is detectable only from the source.
    _rewrite(
        stage,
        staged,
        text.replace(_FIGURE.replace("(figures/", "(../output/figures/"), ""),
    )
    for name in ("template-original-body.md", "manuscript.md"):
        _rewrite(stage, name, (output / name).read_text().replace(_FIGURE, ""))
    with pytest.raises(RuntimeError, match="result.pdf"):
        verify._check_staged_links(*stage)
    # The producer also guards against losing the link in the section itself.
    source = stage[1].replace(_FIGURE, "")
    with pytest.raises(RuntimeError, match="result.pdf"):
        verify._check_staged_links(output, source, inputs, outputs)


def test_manuscript_requires_source_tokens_and_matching_figure_bytes(
    stage: _Stage,
) -> None:
    output, source, inputs, outputs = stage
    for token in ("{{document.cover}}", "{{document.graphical_abstracts}}"):
        with pytest.raises(RuntimeError, match="token"):
            verify._check_staged_links(
                output, source.replace(token, ""), inputs, outputs
            )
    original = "figures/result.pdf"
    staged = "template-project/output/" + original
    producer = output / original
    saved = producer.read_bytes()
    producer.unlink()
    with pytest.raises(RuntimeError, match=original):
        verify._check_staged_links(*stage)
    producer.write_bytes(saved)
    (output / staged).write_bytes(b"different figure")
    inputs[staged] = outputs[staged] = sha256(b"different figure").hexdigest()
    with pytest.raises(RuntimeError, match=staged):
        verify._check_staged_links(*stage)


def test_worktree_hash_binds_root_documents_and_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    document = tmp_path / "WORKFLOW.md"
    document.write_text("original")
    link = tmp_path / "guide"
    link.symlink_to("WORKFLOW.md")
    paths = {"WORKFLOW.md", "guide"}
    first = verify._worktree_hash(paths)
    document.write_text("edited")
    assert verify._worktree_hash(paths) != first
    document.write_text("original")
    link.unlink()
    link.symlink_to("./WORKFLOW.md")
    assert verify._worktree_hash(paths) != first


def test_failed_child_retains_log_and_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="quality exited 3"):
        verify._stage(
            "quality",
            [sys.executable, "-c", "print('validation failed'); raise SystemExit(3)"],
            os.environ.copy(),
            tmp_path,
        )
    assert (tmp_path / "quality.txt").read_text().strip() == "validation failed"
    assert not (tmp_path / "release-gate.json").exists()


def test_gate_does_not_inherit_pytest_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k skip_everything")
    monkeypatch.setenv("PYTEST_PLUGINS", "extra_plugin")
    monkeypatch.setattr(sys, "argv", ["verify", "release"])
    received = []

    def release(env: dict[str, str]) -> None:
        received.append(env)

    monkeypatch.setattr(verify, "_release", release)
    verify.main()
    assert len(received) == 1
    assert "PYTEST_ADDOPTS" not in received[0]
    assert "PYTEST_PLUGINS" not in received[0]
