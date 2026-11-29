"""Real filesystem preservation for repeated native rendering attempts."""

from pathlib import Path

import pytest

from synthesis.template_rendering import TemplateRenderError, _retire_previous_render


def test_previous_render_bytes_survive_and_current_source_ledgers_stay(tmp_path):
    output = tmp_path / "runs" / "selected"
    native = output / "template-project/output/pdf"
    native.mkdir(parents=True)
    (native / "_combined_manuscript.tex").write_bytes(b"original native TeX\n")
    old = {
        "manuscript.pdf": b"%PDF-previous compiled bytes\n",
        "manuscript.aux": b"previous numbered labels\n",
        "bibtex.log": b"actual previous BibTeX log\n",
        "template-native-tools.json": b'[{"previous":"tools"}]\n',
        "template-rendering.json": b'{"previous":"receipt"}\n',
        "template-original-body.md": b"previous hydrated body\n",
    }
    current = {
        "manuscript.md": b"new hydrated manuscript\n",
        "manuscript-variables.json": b'{"current":"source ledger"}\n',
        "references.bib": b"new selected bibliography\n",
        "unrelated.log": b"independent retained observation\n",
    }
    for name, content in (old | current).items():
        (output / name).write_bytes(content)
    retired = _retire_previous_render(output)
    assert isinstance(retired, Path)
    assert retired.parent == output.parent / ".template-render-history" / output.name
    assert not retired.is_relative_to(output)
    assert len(retired.name) == 32
    for name, content in old.items():
        assert not (output / name).exists()
        assert (retired / name).read_bytes() == content
    assert (
        retired / "template-project/output/pdf/_combined_manuscript.tex"
    ).read_bytes() == b"original native TeX\n"
    for name, content in current.items():
        assert (output / name).read_bytes() == content
        assert not (retired / name).exists()
    assert _retire_previous_render(output) is None
    (output / "manuscript.pdf").write_bytes(b"second attempt bytes\n")
    second = _retire_previous_render(output)
    assert isinstance(second, Path) and second != retired
    assert (second / "manuscript.pdf").read_bytes() == b"second attempt bytes\n"
    assert (retired / "manuscript.pdf").read_bytes() == old["manuscript.pdf"]


@pytest.mark.parametrize("name", ["template-project", "manuscript.pdf"])
def test_symlink_owned_paths_are_refused_without_moving_originals(tmp_path, name):
    output = tmp_path / "run"
    output.mkdir()
    original = tmp_path / "independent-original"
    original.write_bytes(b"preserve outside original\n")
    (output / name).symlink_to(original)
    with pytest.raises(TemplateRenderError, match="symlink"):
        _retire_previous_render(output)
    assert (output / name).is_symlink()
    assert original.read_bytes() == b"preserve outside original\n"
    assert not (output.parent / ".template-render-history").exists()
