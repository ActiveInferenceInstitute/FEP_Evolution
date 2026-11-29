"""Real archive boundaries: authenticated bytes, containment and preservation."""

import io
import tarfile
from hashlib import sha256, sha512
from pathlib import Path

import pytest
from pydantic import ValidationError

from synthesis.ci_native import (
    NativeArchive,
    TeXFile,
    TeXSupplement,
    extract_verified_archive,
    install_tex_supplement,
    load_native_profile,
)
from synthesis.software import SoftwareError, load_software


def _tar(path: Path, member: str, content: bytes, link: str | None = None) -> bytes:
    with tarfile.open(path, "w:xz") as archive:
        item = tarfile.TarInfo(member)
        if link is None:
            item.size = len(content)
            archive.addfile(item, io.BytesIO(content))
        else:
            item.type = tarfile.SYMTYPE
            item.linkname = link
            archive.addfile(item)
    return path.read_bytes()


def _spec(content: bytes) -> NativeArchive:
    return NativeArchive(
        name="pandoc",
        version="3.13",
        url="https://github.com/jgm/pandoc/releases/download/3.13/unit.tar.xz",
        sha256=sha256(content).hexdigest(),
        bin_directory="bin",
        max_download_bytes=10_000,
        max_unpacked_bytes=10_000,
        authority="https://github.com/jgm/pandoc/releases/tag/3.13",
    )


def test_authenticated_archive_extracts_real_file_bytes(tmp_path: Path) -> None:
    # Given a complete admitted archive with an internal executable.
    source = tmp_path / "bundle.tar.xz"
    content = _tar(source, "bin/pandoc", b"original payload\n")
    destination = tmp_path / "capsule"
    # When its exact bytes are admitted.
    extract_verified_archive(source, destination, _spec(content))
    # Then the extracted content is the original archived content.
    assert (destination / "bin/pandoc").read_bytes() == b"original payload\n"


def test_corrupt_archive_is_rejected_before_creating_destination(
    tmp_path: Path,
) -> None:
    source = tmp_path / "bundle.tar.xz"
    content = _tar(source, "bin/pandoc", b"original")
    _ = source.write_bytes(content + b"corruption")
    destination = tmp_path / "capsule"
    with pytest.raises(SoftwareError, match="SHA256 mismatch"):
        extract_verified_archive(source, destination, _spec(content))
    assert not destination.exists()


@pytest.mark.parametrize("member", ["../escape", "/absolute/escape"])
def test_authenticated_path_traversal_is_still_rejected(
    tmp_path: Path, member: str
) -> None:
    source = tmp_path / "bundle.tar.xz"
    content = _tar(source, member, b"escape")
    with pytest.raises(SoftwareError, match="escapes its capsule"):
        extract_verified_archive(source, tmp_path / "capsule", _spec(content))
    assert not (tmp_path / "escape").exists()


def test_external_symlink_cannot_escape_even_authenticated_archive(
    tmp_path: Path,
) -> None:
    source = tmp_path / "bundle.tar.xz"
    content = _tar(source, "link", b"", "../outside")
    with pytest.raises(tarfile.LinkOutsideDestinationError):
        extract_verified_archive(source, tmp_path / "capsule", _spec(content))
    assert not (tmp_path / "outside").exists()


def test_occupied_destination_preserves_existing_contents(tmp_path: Path) -> None:
    source = tmp_path / "bundle.tar.xz"
    content = _tar(source, "bin/pandoc", b"replacement")
    destination = tmp_path / "capsule"
    destination.mkdir()
    _ = (destination / "preserve").write_bytes(b"original")
    with pytest.raises(FileExistsError):
        extract_verified_archive(source, destination, _spec(content))
    assert (destination / "preserve").read_bytes() == b"original"
    assert not (destination / "bin").exists()


def test_declared_unpacked_bound_rejects_small_compressed_bomb(tmp_path: Path) -> None:
    source = tmp_path / "bundle.tar.xz"
    content = _tar(source, "large", b"x" * 20_000)
    with pytest.raises(SoftwareError, match="extraction bound"):
        extract_verified_archive(source, tmp_path / "capsule", _spec(content))
    assert not (tmp_path / "capsule").exists()


def _package(content: bytes, plaintext: bytes) -> TeXSupplement:
    return TeXSupplement(
        name="xurl",
        version="0.10",
        revision=1,
        url="https://ftp.snt.utwente.nl/pub/software/tex/systems/texlive/tlnet/archive/xurl.r1.tar.xz",
        tlpdb_record="name xurl\nrevision 1\ncatalogue-version 0.10\ncontainerchecksum "
        + sha512(content).hexdigest(),
        sha256=sha256(content).hexdigest(),
        sha512=sha512(content).hexdigest(),
        max_download_bytes=10_000,
        max_unpacked_bytes=10_000,
        tex_files=(
            TeXFile(
                member="tex/latex/xurl/xurl.sty", sha256=sha256(plaintext).hexdigest()
            ),
        ),
    )


def test_tex_install_copies_only_digest_bound_plaintext(tmp_path: Path) -> None:
    source = tmp_path / "xurl.tar.xz"
    plaintext = b"% retained package copyright\n\\ProvidesPackage{xurl}\n"
    content = _tar(source, "tex/latex/xurl/xurl.sty", plaintext)
    destination = tmp_path / "texmf-local"
    owners = install_tex_supplement(source, destination, _package(content, plaintext))
    assert (destination / "tex/latex/xurl/xurl.sty").read_bytes() == plaintext
    assert owners == (
        (str(destination / "tex/latex/xurl/xurl.sty"), sha256(plaintext).hexdigest()),
    )


def test_frozen_tlpdb_digest_is_independent_of_sha256_admission(tmp_path: Path) -> None:
    source = tmp_path / "xurl.tar.xz"
    content = _tar(source, "tex/latex/xurl/xurl.sty", b"style")
    package = _package(content, b"style").model_copy(update={"sha512": "0" * 128})
    with pytest.raises(SoftwareError, match="TLPDB checksum"):
        _ = install_tex_supplement(source, tmp_path / "local", package)
    assert not (tmp_path / "local").exists()


def test_selected_inventory_and_complete_native_profile_agree() -> None:
    root = Path(__file__).resolve().parents[1]
    profile = load_native_profile(root / "config/ci_native_tools.json", load_software())
    assert {item.name for item in profile.archives} == {
        "pandoc",
        "pandoc-crossref",
        "texlive",
    }
    assert {
        Path(owner.member).name
        for item in profile.supplements
        for owner in item.tex_files
    } <= set(profile.required_tex_files)


def test_version_drift_is_rejected_before_any_installation() -> None:
    root = Path(__file__).resolve().parents[1]
    inventory = load_software()
    changed = tuple(
        tool.model_copy(update={"version": "0.0.0"}) if tool.name == "Pandoc" else tool
        for tool in inventory.tools
    )
    with pytest.raises(SoftwareError, match="selected software"):
        _ = load_native_profile(
            root / "config/ci_native_tools.json",
            inventory.model_copy(update={"tools": changed}),
        )


def test_internal_engine_alias_remains_usable_inside_capsule(tmp_path: Path) -> None:
    source = tmp_path / "engine.tar.xz"
    with tarfile.open(source, "w:xz") as archive:
        engine = tarfile.TarInfo("bin/xetex")
        engine.size = 6
        archive.addfile(engine, io.BytesIO(b"engine"))
        alias = tarfile.TarInfo("bin/xelatex")
        alias.type = tarfile.SYMTYPE
        alias.linkname = "xetex"
        archive.addfile(alias)
    destination = tmp_path / "capsule"
    extract_verified_archive(source, destination, _spec(source.read_bytes()))
    assert (destination / "bin/xelatex").is_symlink()
    assert (destination / "bin/xelatex").read_bytes() == b"engine"


def test_authenticated_archive_cannot_replace_declared_plaintext_owner(
    tmp_path: Path,
) -> None:
    source = tmp_path / "xurl.tar.xz"
    content = _tar(source, "tex/latex/xurl/xurl.sty", b"different owner")
    package = _package(content, b"reviewed owner")
    destination = tmp_path / "local"
    with pytest.raises(SoftwareError, match="plaintext owner mismatch"):
        _ = install_tex_supplement(source, destination, package)
    assert not (destination / "tex/latex/xurl/xurl.sty").exists()


def test_profile_rejects_package_digest_not_matching_retained_tlpdb(
    tmp_path: Path,
) -> None:
    source = tmp_path / "xurl.tar.xz"
    content = _tar(source, "tex/latex/xurl/xurl.sty", b"style")
    package = _package(content, b"style")
    changed = package.model_copy(
        update={"tlpdb_record": package.tlpdb_record.replace(package.sha512, "0" * 128)}
    )
    with pytest.raises(
        ValidationError, match="retained TLPDB record: containerchecksum"
    ):
        _ = TeXSupplement.model_validate_json(changed.model_dump_json())
