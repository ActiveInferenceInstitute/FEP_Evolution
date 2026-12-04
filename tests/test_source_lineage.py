"""Scientific-source custody remains portable across package metadata generation."""

from hashlib import sha256
from pathlib import Path

import pytest

from synthesis.source_lineage import source_hashes


def _write(root: Path, relative: str, content: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(content)
    return path


def _source_root(root: Path) -> Path:
    for relative in (
        "pyproject.toml",
        "uv.lock",
        "README.md",
        ".python-version",
        ".basedpyright/baseline.json",
        "src/model.py",
    ):
        _ = _write(root, relative, b"authored input\n")
    return root


def test_package_metadata_changes_preserve_the_scientific_inventory(
    tmp_path: Path,
) -> None:
    # Given an authored source tree with existing generated metadata.
    root = _source_root(tmp_path)
    metadata = _write(root, "src/fep_evolution.egg-info/SOURCES.txt", b"old build\n")
    _ = _write(root, "src/fep_evolution.egg-info/requires.txt", b"old requirements\n")
    before = source_hashes(root)
    # When packaging regenerates, adds and nests metadata with admitted suffixes.
    _ = metadata.write_bytes(b"different build manifest\n")
    _ = _write(root, "src/fep_evolution.egg-info/requires.txt", b"new requirements\n")
    _ = _write(root, "src/fep_evolution.egg-info/build/provenance.json", b"{}\n")
    _ = _write(root, "src/nested/other.egg-info/requires.txt", b"nested build\n")
    # Then the complete path/hash inventory is unchanged.
    assert source_hashes(root) == before


def test_clean_checkout_and_built_tree_have_identical_scientific_inputs(
    tmp_path: Path,
) -> None:
    # Given independent clean and built trees with identical authored bytes.
    clean = _source_root(tmp_path / "clean")
    built = _source_root(tmp_path / "built")
    _ = _write(built, "src/fep_evolution.egg-info/SOURCES.txt", b"build paths\n")
    _ = _write(built, "src/fep_evolution.egg-info/requires.txt", b"dependencies\n")
    # When their source inventories are compared, then metadata presence is irrelevant.
    assert source_hashes(clean) == source_hashes(built)


@pytest.mark.parametrize(
    "relative",
    (
        "src/model.py",
        "config/study.json",
        "scripts/produce.sh",
        "tests/control.py",
        "docs/manuscript/sections/results.md",
        "formal/Result.lean",
        "models/controller.md",
        "repo_utilities/header.tex",
        "docs/protocol.yaml",
        ".github/workflows/test.yml",
        "data/reference.mat",
        "data/synthetic.npz",
        "data/source.pdf",
        "data/observations.txt",
        "data/schema.svg",
        "data/authored.egg-info/reference.txt",
        "src/authored.egg-info.txt",
        "src/ordinary.egg-information/study.json",
    ),
)
def test_authored_input_mutation_remains_hash_bound(
    tmp_path: Path,
    relative: str,
) -> None:
    # Given an authored input, even when a non-metadata path resembles the suffix.
    root = _source_root(tmp_path / "workspace.egg-info")
    path = _write(root, relative, b"original scientific bytes\n")
    before = dict(source_hashes(root))
    # When its bytes change.
    changed = b"changed scientific bytes\n"
    _ = path.write_bytes(changed)
    after = dict(source_hashes(root))
    # Then the same carrier is retained with the exact independent SHA-256.
    assert before.keys() == after.keys()
    assert before[relative] != after[relative]
    assert after[relative] == sha256(changed).hexdigest()
