"""Provision the admitted Linux renderer capsule and retain its actual identities."""

import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from .ci_native import (
    extract_verified_archive,
    install_tex_supplement,
    load_native_profile,
    sha256_file,
)
from .render_tools import RenderToolReceipt, verify_render_tools
from .software import SoftwareError, load_software


@dataclass(frozen=True, slots=True)
class NativeBootstrapReceipt:
    """Installed bytes, selected profile and the resolved native package closure."""

    schema_version: int
    profile_sha256: str
    archive_hashes: tuple[tuple[str, str], ...]
    supplement_hashes: tuple[tuple[str, str], ...]
    tex_files: tuple[tuple[str, str], ...]
    tex_database_sha256: str
    tools: tuple[RenderToolReceipt, ...]


def _download(url: str, destination: Path, maximum: int) -> None:
    """Use bounded HTTPS curl; extraction separately authenticates complete bytes."""
    _ = subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "20",
            "--max-time",
            "180",
            "--max-filesize",
            str(maximum),
            "--output",
            str(destination),
            url,
        ],
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=190,
    )


def _tex_owner(binary: Path, name: str, capsule: Path) -> tuple[str, str]:
    result = subprocess.run(
        [str(binary), name],
        stdin=subprocess.DEVNULL,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    paths = result.stdout.strip().splitlines()
    if len(paths) != 1:
        raise SoftwareError(
            "TeX package must resolve to exactly one admitted owner: " + name
        )
    resolved = Path(paths[0]).resolve(strict=True)
    if not resolved.is_relative_to(capsule) or not resolved.is_file():
        raise SoftwareError("TeX package resolved outside the native capsule: " + name)
    return str(resolved), sha256_file(resolved)


def bootstrap_native(
    profile_path: Path, root: Path, receipt_path: Path
) -> NativeBootstrapReceipt:
    """Install reviewed assets; never update TeX Live or substitute host renderers."""
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        raise SoftwareError("The native CI profile supports Linux x86_64 only")
    inventory = load_software()
    profile = load_native_profile(profile_path, inventory)
    root.mkdir(parents=True, exist_ok=False)
    root = root.resolve(strict=True)
    downloads = root / "downloads"
    downloads.mkdir()
    binaries: list[Path] = []
    archive_hashes: list[tuple[str, str]] = []
    for archive in profile.archives:
        payload = downloads / (archive.name + ".tar")
        _download(archive.url, payload, archive.max_download_bytes)
        installed = root / archive.name
        extract_verified_archive(payload, installed, archive)
        binaries.append((installed / archive.bin_directory).resolve(strict=True))
        archive_hashes.append((archive.name, sha256_file(payload)))
    tex_root = root / "texlive" / ".TinyTeX"
    tex_bin = tex_root / "bin" / "x86_64-linux"
    supplement_hashes: list[tuple[str, str]] = []
    for package in profile.supplements:
        payload = downloads / (package.name + ".tar.xz")
        _download(package.url, payload, package.max_download_bytes)
        _ = install_tex_supplement(payload, tex_root / "texmf-local", package)
        supplement_hashes.append((package.name, sha256_file(payload)))
    native_path = os.pathsep.join(str(path) for path in binaries)
    os.environ["PATH"] = native_path + os.pathsep + os.environ.get("PATH", "")
    tex_home = root / "texmf-home"
    tex_home.mkdir()
    os.environ["TEXMFHOME"] = str(tex_home)
    _ = subprocess.run(
        [str(tex_bin / "mktexlsr")], stdin=subprocess.DEVNULL, check=True, timeout=60
    )
    owners = tuple(
        _tex_owner(tex_bin / "kpsewhich", name, root)
        for name in profile.required_tex_files
    )
    tools = verify_render_tools(inventory)
    if any(not Path(tool.path).is_relative_to(root) for tool in tools):
        raise SoftwareError(
            "A rendering executable resolved outside the admitted capsule"
        )
    receipt = NativeBootstrapReceipt(
        1,
        sha256_file(profile_path),
        tuple(archive_hashes),
        tuple(supplement_hashes),
        owners,
        sha256_file(tex_root / "tlpkg" / "texlive.tlpdb"),
        tools,
    )
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("xb") as stream:
        _ = stream.write(
            TypeAdapter(NativeBootstrapReceipt).dump_json(receipt, indent=2) + b"\n"
        )
    github_path = os.environ.get("GITHUB_PATH")
    if github_path is not None:
        with Path(github_path).open("a", encoding="utf-8") as stream:
            _ = stream.write("\n".join(str(path) for path in binaries) + "\n")
    github_env = os.environ.get("GITHUB_ENV")
    if github_env is not None:
        with Path(github_env).open("a", encoding="utf-8") as stream:
            _ = stream.write("TEXMFHOME=" + str(tex_home) + "\n")
    return receipt
