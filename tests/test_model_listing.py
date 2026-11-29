"""The authored-model tokens follow the directory listing."""

from pathlib import Path

import pytest

from synthesis.model_listing import authored_models, model_path, model_values

ROOT = Path(__file__).resolve().parents[1]


def test_tokens_equal_the_directory_listing() -> None:
    names = sorted(path.name for path in (ROOT / "models").glob("*.md"))
    values = {value.key: value.rendered for value in model_values(ROOT)}
    assert values["models.count"] == str(len(names))
    assert authored_models(ROOT) == tuple(names)
    for name in names:
        assert values["models.file." + name.removesuffix(".md")] == (
            f"`{model_path(name)}`"
        )
        assert f"`{model_path(name)}`" in values["models.list"]
    assert values["models.list"].count("`models/") == len(names)


def test_list_is_an_english_enumeration(tmp_path: Path) -> None:
    (tmp_path / "models").mkdir()
    for name in ("b.md", "a.md", "c.md", "notes.txt"):
        _ = (tmp_path / "models" / name).write_text("x")
    values = {value.key: value.rendered for value in model_values(tmp_path)}
    assert values["models.count"] == "3"
    assert values["models.list"] == "`models/a.md`, `models/b.md`, and `models/c.md`"


def test_symlinked_and_missing_models_are_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _ = authored_models(tmp_path)
    (tmp_path / "models").mkdir()
    with pytest.raises(ValueError, match="No authored model"):
        _ = authored_models(tmp_path)
    _ = (tmp_path / "real.md").write_text("x")
    (tmp_path / "models" / "link.md").symlink_to(tmp_path / "real.md")
    with pytest.raises(ValueError, match="No authored model"):
        _ = authored_models(tmp_path)
