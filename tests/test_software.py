"""Software observations and installed distributions have separate evidence."""

import json
from importlib.metadata import PackageNotFoundError

import pytest

from synthesis import software
from synthesis.software import (
    DEFAULT_SOFTWARE,
    SoftwareError,
    load_software,
    render_software_table,
    verify_software_environment,
)


@pytest.fixture
def registry_document():
    return {
        "schema_version": 1,
        "observed_at": "2026-11-05T09:30:00+00:00",
        "python_version": "3.15.2",
        "packages": [
            {
                "name": "numpy",
                "selected_version": "2.5.4",
                "latest_stable_version": "2.5.4",
                "requires_python": ">=3.12",
                "metadata_url": "https://pypi.org/pypi/numpy/json",
                "metadata_sha256": "a" * 64,
            },
            {
                "name": "scipy",
                "selected_version": "1.18.1",
                "latest_stable_version": "1.18.1",
                "requires_python": ">=3.12",
                "metadata_url": "https://pypi.org/pypi/scipy/json",
                "metadata_sha256": "b" * 64,
            },
        ],
        "tools": [
            {
                "name": "uv",
                "version": "0.13.7",
                "policy": "latest-stable",
                "authority": "https://pypi.org/pypi/uv/json",
            },
            {
                "name": "Lean",
                "version": "4.35.0",
                "policy": "current-upstream-pin",
                "authority": "https://github.com/ActiveInferenceInstitute/fep_formal/blob/4383b363bfbf2b026411b9ce0927ae864858af42/lean/lean-toolchain",
            },
        ],
    }


@pytest.fixture
def registry(tmp_path, registry_document):
    path = tmp_path / "software.json"
    path.write_text(json.dumps(registry_document))
    return path


def test_exact_selection_retains_primary_metadata_and_compiler_policy(registry):
    inventory = load_software(registry)
    assert inventory.schema_version == 1
    assert inventory.python_version == "3.15.2"
    assert inventory.observed_at.isoformat() == "2026-11-05T09:30:00+00:00"
    assert [
        (package.name, package.selected_version) for package in inventory.packages
    ] == [
        ("numpy", "2.5.4"),
        ("scipy", "1.18.1"),
    ]
    assert inventory.packages[0].metadata_sha256 == "a" * 64
    assert inventory.packages[1].requires_python == ">=3.12"
    assert inventory.tools[0].policy == "latest-stable"
    assert inventory.tools[1].policy == "current-upstream-pin"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(schema_version=2),
        lambda d: d.update(schema_version=True),
        lambda d: d.update(schema_version=1.0),
        lambda d: d.update(schema_version="1"),
        lambda d: d.update(observed_at="2026-11-05T09:30:00"),
        lambda d: d.update(observed_at="not a date"),
        lambda d: d.update(observed_at="2999-01-01T00:00:00+00:00"),
        lambda d: d.update(python_version="3.15"),
        lambda d: d.update(unknown="unbound"),
        lambda d: d.update(packages=[]),
        lambda d: d.update(tools=[]),
        lambda d: d["packages"].append(d["packages"][0].copy()),
        lambda d: d["packages"][0].update(selected_version="2.5.3"),
        lambda d: d["packages"][0].update(metadata_sha256="not a digest"),
        lambda d: d["packages"][0].update(metadata_sha256="A" * 64),
        lambda d: d["packages"][0].update(name="NumPy"),
        lambda d: d["packages"][0].update(unknown="unbound"),
        lambda d: d["tools"].append({**d["tools"][0], "name": "UV"}),
        lambda d: d["tools"][0].update(policy="any-new-version"),
        lambda d: d["tools"][0].update(unknown="unbound"),
    ],
)
def test_inconsistent_or_ill_formed_observations_refuse(
    registry, registry_document, mutate
):
    mutate(registry_document)
    registry.write_text(json.dumps(registry_document))
    with pytest.raises(SoftwareError):
        load_software(registry)


@pytest.mark.parametrize(
    "url",
    [
        "http://pypi.org/pypi/numpy/json",
        "https://example.org/pypi/numpy/json",
        "https://pypi.org/pypi/scipy/json",
        "https://pypi.org/pypi/numpy/json?version=2.5.4",
        "https://pypi.org/pypi/numpy/json#latest",
        "https://user:secret@pypi.org/pypi/numpy/json",
    ],
)
def test_package_authority_requires_exact_primary_endpoint(
    registry, registry_document, url
):
    registry_document["packages"][0]["metadata_url"] = url
    registry.write_text(json.dumps(registry_document))
    with pytest.raises(SoftwareError):
        load_software(registry)


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/leanprover/lean4",
        "file:///tmp/lean",
        "https:///missing-host",
        "https://user:secret@github.com/leanprover/lean4",
    ],
)
def test_tool_authority_requires_credential_free_https(
    registry, registry_document, url
):
    registry_document["tools"][1]["authority"] = url
    registry.write_text(json.dumps(registry_document))
    with pytest.raises(SoftwareError):
        load_software(registry)


@pytest.mark.parametrize("raw", [b"{", b"[]", b"{}", b"null", b"\xff"])
def test_malformed_inventory_cannot_load(registry, raw):
    registry.write_bytes(raw)
    with pytest.raises(SoftwareError):
        load_software(registry)


def test_oversized_registry_refuses_before_validation(registry):
    registry.write_bytes(b" " * 131_073)
    with pytest.raises(SoftwareError, match="bounded read"):
        load_software(registry)


def test_matching_runtime_versions_record_actual_prefixes(
    registry, tmp_path, monkeypatch
):
    inventory = load_software(registry)
    calls = []

    def installed_version(name):
        calls.append(name)
        return {"numpy": "2.5.4", "scipy": "1.18.1"}[name]

    monkeypatch.setattr(software, "version", installed_version)
    monkeypatch.setattr(software.sys, "version", "3.15.2 (test interpreter)")
    monkeypatch.setattr(software.sys, "prefix", str(tmp_path / "environment"))
    monkeypatch.setattr(software.sys, "base_prefix", str(tmp_path / "runtime"))
    receipt = verify_software_environment(inventory)
    assert calls == ["numpy", "scipy"]
    assert receipt.python == "3.15.2"
    assert receipt.packages == (("numpy", "2.5.4"), ("scipy", "1.18.1"))
    assert receipt.prefix == str((tmp_path / "environment").resolve())
    assert receipt.base_prefix == str((tmp_path / "runtime").resolve())


def test_wrong_python_refuses_before_distribution_lookup(registry, monkeypatch):
    def unexpected_lookup(_name):
        pytest.fail("Distribution lookup must follow interpreter admission")

    monkeypatch.setattr(software, "version", unexpected_lookup)
    monkeypatch.setattr(software.sys, "version", "3.15.1 (test interpreter)")
    with pytest.raises(SoftwareError, match="Python version mismatch"):
        verify_software_environment(load_software(registry))


@pytest.mark.parametrize("failure", ["missing", "incorrect"])
def test_unavailable_or_different_distribution_cannot_verify(
    registry, monkeypatch, failure
):
    def installed_version(name):
        if name == "numpy":
            return "2.5.4"
        if failure == "missing":
            raise PackageNotFoundError(name)
        return "1.18.0"

    monkeypatch.setattr(software, "version", installed_version)
    monkeypatch.setattr(software.sys, "version", "3.15.2 (test interpreter)")
    message = (
        "Declared distribution is missing"
        if failure == "missing"
        else "Installed release mismatch"
    )
    with pytest.raises(SoftwareError, match=message):
        verify_software_environment(load_software(registry))


def test_rendering_observation_does_not_lookup_installed_distributions(
    registry, monkeypatch
):
    def unexpected_lookup(_name):
        pytest.fail("Inventory rendering must not imply environment verification")

    monkeypatch.setattr(software, "version", unexpected_lookup)
    text = render_software_table(load_software(registry))
    assert "https://pypi.org/project/numpy/2.5.4/" in text
    assert "current-upstream-pin" in text
    assert "2026-11-05T09:30:00+00:00" in text
    assert "actual environment verification is recorded separately" in text


def test_commit_display_abbreviation_preserves_full_registry_and_authority(
    registry, registry_document
):
    commit = "56a005855ea17e0b0958f73ec801ae140b0a1679"
    authority = "https://github.com/ActiveInferenceInstitute/fep_formal/blob/4383b363bfbf2b026411b9ce0927ae864858af42/lean/lake-manifest.json"
    registry_document["tools"].append(
        {
            "name": "Mathlib",
            "version": commit,
            "policy": "current-upstream-pin",
            "authority": authority,
        }
    )
    registry.write_text(json.dumps(registry_document))
    inventory = load_software(registry)

    text = render_software_table(inventory)

    assert inventory.tools[-1].version == commit
    assert json.loads(registry.read_text())["tools"][-1]["version"] == commit
    assert next(
        line for line in text.splitlines() if line.startswith("| Mathlib |")
    ) == ("| Mathlib | 56a005855ea1... | [current-upstream-pin](" + authority + ") |")


@pytest.mark.parametrize("field", ["name", "version"])
@pytest.mark.parametrize("delimiter", ["|", "\n", "\r"])
def test_tool_display_text_cannot_inject_table_rows(
    registry, registry_document, field, delimiter
):
    registry_document["tools"][0][field] += delimiter + "extra"
    registry.write_text(json.dumps(registry_document))
    with pytest.raises(SoftwareError, match="table delimiters"):
        render_software_table(load_software(registry))


@pytest.mark.skipif(
    not DEFAULT_SOFTWARE.is_file(), reason="Production inventory not yet staged"
)
def test_project_selection_retains_distinct_release_and_compiler_authorities():
    inventory = load_software()
    packages = {package.name: package for package in inventory.packages}
    assert {"numpy", "scipy", "matplotlib", "pydantic", "jax"} <= packages.keys()
    assert all(
        package.metadata_url == f"https://pypi.org/pypi/{name}/json"
        and package.selected_version == package.latest_stable_version
        for name, package in packages.items()
    )
    assert any(tool.policy == "current-upstream-pin" for tool in inventory.tools)
    assert any(tool.policy == "latest-stable" for tool in inventory.tools)
