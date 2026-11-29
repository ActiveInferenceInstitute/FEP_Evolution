"""Authored GNN model files as manuscript values, read from the directory listing.

The count, the list and each model's repository path come from ``models/*.md`` at
build time, so a statement about the authored set cannot drift from the files.
"""

from pathlib import Path
from typing import Final

from .manuscript import ManuscriptValue

MODELS_DIRECTORY: Final = "models"
SOURCE: Final = "models/*.md directory listing"
SUFFIX: Final = ".md"


def authored_models(root: Path) -> tuple[str, ...]:
    """File names of every authored model, sorted."""
    directory = root / MODELS_DIRECTORY
    if not directory.is_dir():
        raise FileNotFoundError(f"Authored model directory is missing: {directory}")
    names = tuple(
        sorted(
            path.name
            for path in directory.iterdir()
            if path.suffix == SUFFIX and path.is_file() and not path.is_symlink()
        )
    )
    if not names:
        raise ValueError("No authored model files were found")
    return names


def model_path(name: str) -> str:
    """Repository-relative path of one model file."""
    return f"{MODELS_DIRECTORY}/{name}"


def _inline_list(items: tuple[str, ...]) -> str:
    quoted = tuple(f"`{item}`" for item in items)
    if len(quoted) == 1:
        return quoted[0]
    return ", ".join(quoted[:-1]) + ", and " + quoted[-1]


def model_values(root: Path) -> tuple[ManuscriptValue, ...]:
    """Count, list and per-file path tokens for the authored models."""
    names = authored_models(root)
    return (
        ManuscriptValue("models.count", str(len(names)), SOURCE),
        ManuscriptValue(
            "models.list", _inline_list(tuple(map(model_path, names))), SOURCE
        ),
        *(
            ManuscriptValue(
                "models.file." + name.removesuffix(SUFFIX),
                f"`{model_path(name)}`",
                f"{SOURCE}:{name}",
            )
            for name in names
        ),
    )
