"""Observe native renderer identities without installation or fallback."""

import re
import shutil
import subprocess
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import Final

from .software import SoftwareError, SoftwareInventory

_EXECUTABLES: Final = (
    ("Pandoc", "pandoc"),
    ("XeTeX", "xelatex"),
    ("BibTeX", "bibtex"),
    ("Pandoc Crossref", "pandoc-crossref"),
)
_HEADERS: Final = {
    "Pandoc": r"^pandoc\s+([0-9][A-Za-z0-9.+_-]*)(?=\s|$)",
    "XeTeX": r"^XeTeX\s+[0-9.]+-[0-9.]+-([0-9.]+)(?=\s|\(|$)",
    "BibTeX": r"^BibTeX\s+([0-9][A-Za-z0-9.]*)(?=\s|\(|$)",
    "Pandoc Crossref": r"^pandoc-crossref\s+v?([0-9][A-Za-z0-9.+_-]*)(?=\s|$)",
}


@dataclass(frozen=True, slots=True)
class RenderToolReceipt:
    """Actual resolved executable bytes and their complete version output."""

    name: str
    path: str
    sha256: str
    version_output: str


def declared_render_versions(inventory: SoftwareInventory) -> dict[str, str]:
    """Require every executable and the TeX distribution before probing."""
    selected = {tool.name: tool.version for tool in inventory.tools}
    required = {name for name, _ in _EXECUTABLES} | {"TeX Live"}
    missing = required - selected.keys()
    if missing:
        raise SoftwareError(
            "Missing declared rendering tools: " + ", ".join(sorted(missing))
        )
    return {name: selected[name] for name in required}


def check_render_tool_version(
    name: str, output: str, inventory: SoftwareInventory
) -> None:
    """Match complete reported versions, including native compatibility labels."""
    selected = declared_render_versions(inventory)
    pattern = _HEADERS.get(name)
    if pattern is None:
        raise SoftwareError("Unknown rendering executable: " + name)
    match = re.search(pattern, output, re.MULTILINE)
    if match is None or match.group(1) != selected[name]:
        raise SoftwareError("Native rendering version mismatch: " + name)
    if name in {"XeTeX", "BibTeX"}:
        distribution = re.search(r"TeX Live ([0-9]{4})(?=[/ )\r\n]|$)", output)
        if distribution is None or distribution.group(1) != selected["TeX Live"]:
            raise SoftwareError("Native TeX Live version mismatch: " + name)
    if name == "Pandoc Crossref":
        built = re.search(
            r"Built with\s+pandoc\s+v?([0-9][A-Za-z0-9.+_-]*)",
            output,
            re.IGNORECASE,
        )
        if built is None or built.group(1) != selected["Pandoc"]:
            raise SoftwareError("Pandoc Crossref built-with-Pandoc mismatch")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_render_tools(inventory: SoftwareInventory) -> tuple[RenderToolReceipt, ...]:
    """Observe required tools; refuse absence, version mismatches, and byte drift."""
    _ = declared_render_versions(inventory)
    receipts: list[RenderToolReceipt] = []
    for name, executable in _EXECUTABLES:
        location = shutil.which(executable)
        if location is None:
            raise SoftwareError("Missing native rendering executable: " + executable)
        try:
            path = Path(location).resolve(strict=True)
            before = _sha256(path)
            result = subprocess.run(
                [str(path), "--version"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            )
            output = result.stdout + result.stderr
            if len(output) > 16_384:
                raise SoftwareError(
                    "Native rendering version output exceeds bound: " + name
                )
            check_render_tool_version(name, output, inventory)
            if _sha256(path) != before:
                raise SoftwareError(
                    "Rendering executable changed during inspection: " + name
                )
        except (OSError, subprocess.SubprocessError) as error:
            raise SoftwareError(
                "Cannot inspect native rendering executable: " + name
            ) from error
        receipts.append(RenderToolReceipt(name, str(path), before, output))
    return tuple(receipts)
