"""Strict software selection and actual environment verification, without network."""

import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import ClassVar, Final, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

DEFAULT_SOFTWARE: Final = (
    Path(__file__).resolve().parents[2] / "config/software_sources.json"
)


class SoftwareError(ValueError):
    """A declared software identity cannot be matched to its evidence."""

    reason: str

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class SoftwarePackage(BaseModel):
    """One observed stable PyPI release, separate from runtime execution proof."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,79}$")
    selected_version: str = Field(pattern=r"^[0-9][A-Za-z0-9.!+_-]{0,79}$")
    latest_stable_version: str
    requires_python: str
    metadata_url: str
    metadata_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _current_release(self) -> Self:
        if self.selected_version != self.latest_stable_version:
            raise SoftwareError(
                "Selected release differs from observed latest stable release"
            )
        expected = f"https://pypi.org/pypi/{self.name}/json"
        if self.metadata_url != expected:
            raise SoftwareError(
                "Package metadata must name its exact primary PyPI endpoint"
            )
        return self


class SoftwareTool(BaseModel):
    """A native tool version; upstream-owned compiler pins retain their policy."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    name: str = Field(min_length=1, max_length=40)
    version: str = Field(min_length=1, max_length=100)
    policy: Literal["latest-stable", "current-upstream-pin"]
    authority: str

    @field_validator("authority")
    @classmethod
    def _https(cls, value: str) -> str:
        url = urlsplit(value)
        if url.scheme != "https" or not url.netloc or url.username or url.password:
            raise SoftwareError("Tool authority must be a credential-free HTTPS URL")
        return value


class SoftwareInventory(BaseModel):
    """Latest-observed releases and their bounded reproducibility policy."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    schema_version: Literal[1]
    observed_at: datetime
    python_version: str = Field(pattern=r"^3\.\d+\.\d+$")
    packages: tuple[SoftwarePackage, ...] = Field(min_length=1, max_length=100)
    tools: tuple[SoftwareTool, ...] = Field(min_length=1, max_length=20)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _integer_schema(cls, value: JsonValue) -> JsonValue:
        if type(value) is not int:
            raise SoftwareError("Software schema version must be an integer")
        return value

    @model_validator(mode="after")
    def _unique_and_dated(self) -> Self:
        if self.observed_at.tzinfo is None:
            raise SoftwareError("Software observation must have an explicit timezone")
        if self.observed_at > datetime.now(UTC):
            raise SoftwareError("Software observation cannot be future dated")
        names = [package.name for package in self.packages]
        if len(set(names)) != len(names):
            raise SoftwareError("Duplicate selected software package")
        tool_names = [tool.name.casefold() for tool in self.tools]
        if len(set(tool_names)) != len(tool_names):
            raise SoftwareError("Duplicate selected software tool")
        return self


@dataclass(frozen=True, slots=True)
class SoftwareVerification:
    """Actual Python and distribution versions, not just lockfile declarations."""

    python: str
    prefix: str
    base_prefix: str
    packages: tuple[tuple[str, str], ...]


def load_software(path: Path = DEFAULT_SOFTWARE) -> SoftwareInventory:
    """Read a bounded exact selection; no automatic update, install or fallback."""
    with path.open("rb") as stream:
        content = stream.read(131_073)
    if len(content) > 131_072:
        raise SoftwareError("Software inventory exceeds the bounded read")
    try:
        return SoftwareInventory.model_validate_json(content)
    except ValidationError as error:
        raise SoftwareError("Invalid software selection registry") from error


def verify_software_environment(inventory: SoftwareInventory) -> SoftwareVerification:
    """Require actual installed releases to match the selected current versions."""
    actual_python = sys.version.split()[0]
    if actual_python != inventory.python_version:
        raise SoftwareError(f"Python version mismatch: {actual_python}")
    installed: list[tuple[str, str]] = []
    for package in inventory.packages:
        try:
            actual = version(package.name)
        except PackageNotFoundError as error:
            raise SoftwareError(
                f"Declared distribution is missing: {package.name}"
            ) from error
        if actual != package.selected_version:
            raise SoftwareError(
                f"Installed release mismatch: {package.name} ({actual})"
            )
        installed.append((package.name, actual))
    return SoftwareVerification(
        actual_python,
        str(Path(sys.prefix).resolve()),
        str(Path(sys.base_prefix).resolve()),
        tuple(installed),
    )


def render_software_rows(inventory: SoftwareInventory) -> str:
    """Render the observed version table alone, without environment verification."""
    lines = [
        "| Component | Selected version | Selection authority |",
        "| --- | --- | --- |",
    ]
    for package in inventory.packages:
        lines.append(
            f"| {package.name} | {package.selected_version} | [Latest stable observed](https://pypi.org/project/{package.name}/{package.selected_version}/) |"
        )
    for tool in inventory.tools:
        if re.search(r"[|\r\n]", tool.name + tool.version):
            raise SoftwareError("Tool display text contains table delimiters")
        displayed_version = (
            tool.version[:12] + "..."
            if re.fullmatch(r"[0-9a-fA-F]{40}", tool.version)
            else tool.version
        )
        lines.append(
            f"| {tool.name} | {displayed_version} | [{tool.policy}]({tool.authority}) |"
        )
    return "\n".join(lines)


def render_software_note(inventory: SoftwareInventory) -> str:
    """State the observation date and the separation from runtime verification."""
    return (
        "Versions are an observation at "
        + inventory.observed_at.isoformat()
        + "; actual environment verification is recorded separately. "
        + "Commit identifiers are abbreviated only for display; the inventory and linked manifests retain full identities."
    )


def render_software_table(inventory: SoftwareInventory) -> str:
    """Render observed version authority without claiming runtime verification."""
    return (
        render_software_rows(inventory)
        + "\n\n"
        + render_software_note(inventory)
        + "\n"
    )
