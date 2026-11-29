"""Pure checks of native version text; executable observation remains real."""

import pytest

from synthesis.render_tools import check_render_tool_version, declared_render_versions
from synthesis.software import SoftwareError, SoftwareTool, load_software

VERSIONS = {
    "Pandoc": "3.13",
    "XeTeX": "0.999998",
    "BibTeX": "0.99e",
    "Pandoc Crossref": "0.3.26",
    "TeX Live": "2026",
}
OUTPUTS = {
    "Pandoc": "pandoc 3.13\nFeatures: +server +lua\n",
    "XeTeX": "XeTeX 3.141592653-2.6-0.999998 (TeX Live 2026)\n",
    "BibTeX": "BibTeX 0.99e (TeX Live 2026)\n",
    "Pandoc Crossref": "pandoc-crossref v0.3.26\nBuilt with pandoc 3.13, pandoc-types 1.23.1\n",
}


@pytest.fixture
def inventory():
    tools = tuple(
        SoftwareTool(
            name=name,
            version=version,
            policy="current-upstream-pin",
            authority="https://pandoc.org/",
        )
        for name, version in VERSIONS.items()
    )
    return load_software().model_copy(update={"tools": tools})


@pytest.mark.parametrize("name", OUTPUTS)
def test_reported_native_versions_match_exact_declared_versions(inventory, name):
    check_render_tool_version(name, OUTPUTS[name], inventory)


@pytest.mark.parametrize("name", OUTPUTS)
def test_prefix_version_matches_are_rejected(inventory, name):
    output = OUTPUTS[name].replace(VERSIONS[name], VERSIONS[name] + "1", 1)
    with pytest.raises(SoftwareError, match="version mismatch"):
        check_render_tool_version(name, output, inventory)


@pytest.mark.parametrize("name", ["XeTeX", "BibTeX"])
def test_tex_distribution_year_is_independently_required(inventory, name):
    with pytest.raises(SoftwareError, match="TeX Live version mismatch"):
        check_render_tool_version(
            name, OUTPUTS[name].replace("2026", "2025"), inventory
        )


def test_crossref_must_match_the_selected_pandoc_api(inventory):
    with pytest.raises(SoftwareError, match="built-with-Pandoc"):
        check_render_tool_version(
            "Pandoc Crossref",
            OUTPUTS["Pandoc Crossref"].replace("3.13", "3.12"),
            inventory,
        )


@pytest.mark.parametrize("missing", VERSIONS)
def test_every_native_identity_must_be_declared_before_observation(inventory, missing):
    reduced = inventory.model_copy(
        update={
            "tools": tuple(tool for tool in inventory.tools if tool.name != missing)
        }
    )
    with pytest.raises(SoftwareError, match="Missing declared rendering tools"):
        declared_render_versions(reduced)
