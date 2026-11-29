"""Hash-bound source admission shared by parsing and production execution."""

import subprocess
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Final

from pydantic import BaseModel, ConfigDict, TypeAdapter

DEFAULT_MANIFEST: Final = (
    Path(__file__).resolve().parents[2] / "config/upstream_sources.json"
)


class UpstreamError(RuntimeError):
    """A configured source, model, or numerical contract was not admitted."""

    reason: str

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class SourceReceipt:
    """Verified revision and SHA256 owner bytes; unrelated work is untouched."""

    root: str
    revision: str
    owners: tuple[tuple[str, str], ...]

    def read_owner(self, relative: str) -> bytes:
        """Recheck bytes immediately before compilation, refusing unpinned code."""
        expected = dict(self.owners).get(relative)
        path = Path(self.root) / relative
        if expected is None or not path.resolve().is_relative_to(Path(self.root)):
            raise UpstreamError(f"Unpinned or escaping source owner: {relative}")
        content = path.read_bytes()
        if sha256(content).hexdigest() != expected:
            raise UpstreamError(f"Source owner SHA256 mismatch: {relative}")
        return content


class SourcePin(BaseModel):
    """Typed source identity from the pinned manifest boundary."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="allow")
    revision: str
    version: str | None = None
    sha256: dict[str, str]


def verify_source(
    root: Path | str,
    name: str,
    manifest: Path = DEFAULT_MANIFEST,
) -> SourceReceipt:
    """Admit only the configured Git revision AND the configured owner bytes."""
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise UpstreamError(f"Missing upstream source directory: {root_path}")
    config = TypeAdapter(dict[str, SourcePin]).validate_json(manifest.read_bytes())[
        name
    ]
    revision = subprocess.run(
        ["git", "-C", str(root_path), "rev-parse", "HEAD"],
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != config.revision:
        raise UpstreamError(f"{name} revision mismatch: {revision}")
    receipt = SourceReceipt(str(root_path), revision, tuple(config.sha256.items()))
    if not receipt.owners:
        raise UpstreamError(f"No source owners pinned for {name}")
    for relative, _ in receipt.owners:
        _ = receipt.read_owner(relative)
    return receipt
