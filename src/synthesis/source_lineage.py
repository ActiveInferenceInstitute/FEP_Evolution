from __future__ import annotations

"""Source and native-operation evidence shared by independent reproduction jobs."""

from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .gnn_runtime import ModelExecution, RuntimeReceipt

ROOT: Final = Path(__file__).resolve().parents[2]


def source_hashes(root: Path = ROOT) -> tuple[tuple[str, str], ...]:
    """Bind local scientific inputs and instructions, including dirty source bytes."""
    paths = [
        root / "pyproject.toml",
        root / "uv.lock",
        root / "README.md",
        root / ".python-version",
        root / ".basedpyright/baseline.json",
    ]
    for directory in (
        "src",
        "scripts",
        "tests",
        "markdown",
        "formal",
        "models",
        "config",
        "repo_utilities",
        "docs",
        "data",
        ".github/workflows",
    ):
        paths.extend(
            p
            for p in (root / directory).rglob("*")
            if p.suffix
            in {
                ".py",
                ".md",
                ".lean",
                ".json",
                ".yml",
                ".yaml",
                ".tex",
                ".sh",
                ".mat",
                ".npz",
                ".pdf",
                ".txt",
                ".svg",
            }
            and ".lake" not in p.parts
            # Build-generated package metadata is not an authored scientific input.
            and not (
                directory == "src"
                and any(
                    part.endswith(".egg-info")
                    for part in p.relative_to(root / directory).parts[:-1]
                )
            )
        )
    return tuple(
        (str(p.relative_to(root)), sha256(p.read_bytes()).hexdigest())
        for p in sorted(paths)
    )


def execution_delta(
    before: RuntimeReceipt | None, after: RuntimeReceipt
) -> tuple[ModelExecution, ...]:
    """Attribute completed native operations to one production family."""
    from .gnn_runtime import ModelExecution

    previous = {} if before is None else {m.model_sha256: m for m in before.models}
    return tuple(
        ModelExecution(
            m.model_sha256,
            m.posterior_calls
            - previous.get(
                m.model_sha256, ModelExecution(m.model_sha256, 0, 0)
            ).posterior_calls,
            m.action_score_calls
            - previous.get(
                m.model_sha256, ModelExecution(m.model_sha256, 0, 0)
            ).action_score_calls,
        )
        for m in after.models
        if m != previous.get(m.model_sha256)
    )
