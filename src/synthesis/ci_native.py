"""Admit exact Linux renderer archives without changing the selected software."""

import re
import tarfile
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from typing import ClassVar, Literal, Protocol, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .software import SoftwareError, SoftwareInventory


class ArchiveSpec(Protocol):
    """The immutable byte and extraction limits shared by bundle payloads."""

    @property
    def name(self) -> str: ...
    @property
    def sha256(self) -> str: ...
    @property
    def max_download_bytes(self) -> int: ...
    @property
    def max_unpacked_bytes(self) -> int: ...


class ArchivePayload(BaseModel):
    """One content-addressed, bounded archive."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_download_bytes: int = Field(gt=0, le=300_000_000)
    max_unpacked_bytes: int = Field(gt=0, le=2_000_000_000)


class NativeArchive(ArchivePayload):
    """A version-selected official native release asset."""

    name: Literal["pandoc", "pandoc-crossref", "texlive"]
    version: str
    bundle: str | None = None
    bin_directory: str
    authority: str

    @field_validator("bin_directory")
    @classmethod
    def relative_directory(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or ":" in value:
            raise SoftwareError("Native bundle binary directory escapes its capsule")
        return value

    @model_validator(mode="after")
    def official_asset(self) -> Self:
        repositories = {
            "pandoc": "jgm/pandoc",
            "pandoc-crossref": "lierdakil/pandoc-crossref",
            "texlive": "rstudio/tinytex-releases",
        }
        parsed = urlsplit(self.url)
        prefix = "/" + repositories[self.name] + "/releases/download/"
        if (
            parsed.scheme != "https"
            or parsed.netloc != "github.com"
            or not parsed.path.startswith(prefix)
            or parsed.query
            or parsed.fragment
        ):
            raise SoftwareError(
                "Native bundle must name its explicit official HTTPS release asset"
            )
        return self


class TeXFile(BaseModel):
    """A plaintext TeX owner copied from its admitted archive member."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    member: str = Field(pattern=r"^tex/latex/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.sty$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TeXSupplement(ArchivePayload):
    """A revision-qualified TeX Live payload matched to its retained TLPDB record."""

    name: Literal["fvextra", "newunicodechar", "xurl"]
    sha512: str = Field(pattern=r"^[0-9a-f]{128}$")
    revision: int = Field(gt=0)
    version: str
    tlpdb_record: str = Field(min_length=1, max_length=8192)
    tex_files: tuple[TeXFile, ...] = Field(min_length=1, max_length=10)

    @model_validator(mode="after")
    def frozen_snapshot(self) -> Self:
        expected = f"https://ftp.snt.utwente.nl/pub/software/tex/systems/texlive/tlnet/archive/{self.name}.r{self.revision}.tar.xz"
        if self.url != expected or any(
            PurePosixPath(owner.member).parts[2] != self.name
            for owner in self.tex_files
        ):
            raise SoftwareError(
                "TeX supplement must use its revision-qualified package and owners"
            )
        required = {
            "name": self.name,
            "revision": str(self.revision),
            "containerchecksum": self.sha512,
            "catalogue-version": self.version,
        }
        for key, value in required.items():
            observed = re.findall(
                r"^" + key + r" (.+)$", self.tlpdb_record, re.MULTILINE
            )
            if observed != [value]:
                raise SoftwareError(
                    "TeX supplement disagrees with its retained TLPDB record: " + key
                )
        return self


class NativeProfile(BaseModel):
    """The complete installed renderer closure, separate from the host OS."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    schema_version: Literal[1]
    platform: Literal["linux-x86_64"]
    archives: tuple[NativeArchive, ...]
    supplements: tuple[TeXSupplement, ...]
    texlive_metadata_url: Literal[
        "https://ftp.snt.utwente.nl/pub/software/tex/systems/texlive/tlnet/tlpkg/texlive.tlpdb.xz"
    ]
    texlive_metadata_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    required_tex_files: tuple[str, ...]

    @field_validator("required_tex_files")
    @classmethod
    def bounded_tex_files(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if not values or len(values) > 128 or len(set(values)) != len(values):
            raise SoftwareError(
                "Native TeX closure must be nonempty, bounded and unique"
            )
        if any(
            re.fullmatch(r"[A-Za-z0-9_.-]+\.(?:sty|cls|otf)", name) is None
            for name in values
        ):
            raise SoftwareError(
                "Native TeX closure accepts explicit package/font filenames"
            )
        return values


def load_native_profile(path: Path, inventory: SoftwareInventory) -> NativeProfile:
    """Require exact selected native versions and the reviewed package closure."""
    content = path.read_bytes()
    if len(content) > 131_072:
        raise SoftwareError("Native CI profile exceeds its bounded read")
    profile = NativeProfile.model_validate_json(content)
    expected = {
        "pandoc": "Pandoc",
        "pandoc-crossref": "Pandoc Crossref",
        "texlive": "TeX Live",
    }
    selected = {tool.name: tool.version for tool in inventory.tools}
    if len(profile.archives) != 3 or {
        archive.name for archive in profile.archives
    } != set(expected):
        raise SoftwareError(
            "Native CI requires exactly three admitted renderer bundles"
        )
    if len(profile.supplements) != 3 or {
        package.name for package in profile.supplements
    } != {"fvextra", "newunicodechar", "xurl"}:
        raise SoftwareError("Native CI requires the three reviewed TeX supplements")
    for archive in profile.archives:
        if selected.get(expected[archive.name]) != archive.version:
            raise SoftwareError(
                "CI bundle differs from selected software: " + archive.name
            )
    return profile


def sha256_file(path: Path) -> str:
    """Hash complete regular-file bytes without loading an archive into memory."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def extract_verified_archive(
    source: Path, destination: Path, archive: ArchiveSpec
) -> None:
    """Verify before extraction; preserve occupied and failed destinations."""
    if source.stat().st_size > archive.max_download_bytes:
        raise SoftwareError("Native archive exceeds its declared download bound")
    if sha256_file(source) != archive.sha256:
        raise SoftwareError("Native archive SHA256 mismatch: " + archive.name)
    with tarfile.open(source, "r:*") as bundle:
        members = bundle.getmembers()
        if (
            len(members) > 100_000
            or sum(member.size for member in members) > archive.max_unpacked_bytes
        ):
            raise SoftwareError("Native archive exceeds its declared extraction bound")
        for member in members:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts or ":" in member.name:
                raise SoftwareError("Native archive member escapes its capsule")
        destination.mkdir(parents=True, exist_ok=False)
        bundle.extractall(destination, members=members, filter="data")


def install_tex_supplement(
    source: Path, destination: Path, package: TeXSupplement
) -> tuple[tuple[str, str], ...]:
    """Install only declared plaintext owners; require both archive digest authorities."""
    with source.open("rb") as stream:
        observed = file_digest(stream, "sha512").hexdigest()
    if observed != package.sha512:
        raise SoftwareError(
            "TeX package differs from frozen TLPDB checksum: " + package.name
        )
    extracted = source.parent / (package.name + "-verified")
    extract_verified_archive(source, extracted, package)
    receipts: list[tuple[str, str]] = []
    for owner in package.tex_files:
        origin = (extracted / owner.member).resolve(strict=True)
        if (
            not origin.is_relative_to(extracted.resolve())
            or not origin.is_file()
            or sha256_file(origin) != owner.sha256
        ):
            raise SoftwareError("TeX package plaintext owner mismatch: " + owner.member)
        target = destination / owner.member
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            _ = stream.write(origin.read_bytes())
        receipts.append((str(target), sha256_file(target)))
    return tuple(receipts)
