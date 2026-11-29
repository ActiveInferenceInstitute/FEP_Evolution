"""Docs state configured values only inside generated blocks that match their sources."""

import json
from fractions import Fraction
from typing import cast

import pytest

from scripts.derive_webb_patches import README
from synthesis.doc_tables import (
    DOCS,
    GENERATORS,
    ROOT,
    DocTableError,
    block_names,
    render,
)
from synthesis.foraging_models import sign_test_p

README_PATH = ROOT / "data/empirical/README.md"


@pytest.mark.parametrize("name", DOCS)
def test_committed_blocks_equal_their_generated_text(name: str) -> None:
    text = (ROOT / name).read_text(encoding="utf-8")
    assert block_names(text), f"{name} has no generated block"
    assert render(text) == text, "run python -m synthesis.doc_tables to regenerate"


def test_every_generator_is_used_and_every_block_has_a_generator() -> None:
    used = [
        name
        for doc in DOCS
        for name in block_names((ROOT / doc).read_text(encoding="utf-8"))
    ]
    assert len(used) == len(set(used)), "a block name appears in two docs"
    assert sorted(used) == sorted(GENERATORS)


def test_model_inventory_names_every_authored_file_with_its_kind() -> None:
    table = GENERATORS["model-inventory"]()
    kinds = GENERATORS["model-kinds"]()
    files = sorted(path.name for path in (ROOT / "models").glob("*.md"))
    assert [row.split("`")[1] for row in table.splitlines()[2:]] == [
        f"models/{name}" for name in files
    ]
    assert sum(int(row.split("|")[2]) for row in kinds.splitlines()[2:]) == len(files)


def test_pin_and_software_tables_follow_their_config_files() -> None:
    pins = cast(
        dict[str, dict[str, str]],
        json.loads((ROOT / "config/upstream_sources.json").read_text("utf-8")),
    )
    table = GENERATORS["upstream-pins"]()
    assert pins["gnn"]["revision"] in table and pins["fep_formal"]["revision"] in table
    software = cast(
        dict[str, list[dict[str, str]]],
        json.loads((ROOT / "config/software_sources.json").read_text("utf-8")),
    )
    tools = GENERATORS["software-tools"]()
    assert len(tools.splitlines()) - 2 == len(software["tools"])
    packages = GENERATORS["software-packages"]()
    assert all(f"`{p['selected_version']}`" in packages for p in software["packages"])


def test_domain_table_follows_the_registry_order() -> None:
    registry = cast(
        dict[str, list[dict[str, str]]],
        json.loads((ROOT / "config/concordance_domains.json").read_text("utf-8")),
    )
    rows = GENERATORS["concordance-domains"]().splitlines()[2:]
    assert [row.split("|")[2].strip() for row in rows] == [
        f"`.{i}`" for i in range(2, 2 + len(registry["domains"]))
    ]
    assert all(domain["methods"] in "".join(rows) for domain in registry["domains"])


def test_a_stale_block_is_rewritten_from_its_source() -> None:
    stale = (
        "<!-- generated:foraging-exclusion-defaults -->\n"
        "| Parameter | Default |\n|---|---|\n| `min_patches` | 3 |\n"
        "<!-- /generated:foraging-exclusion-defaults -->\n"
    )
    fresh = render(stale)
    assert fresh != stale
    assert "| `min_patches` | 20 |" in fresh
    assert render(fresh) == fresh


def test_unknown_and_duplicate_blocks_are_rejected() -> None:
    with pytest.raises(DocTableError, match="Unknown"):
        _ = render("<!-- generated:nothing -->\n<!-- /generated:nothing -->")
    block = (
        "<!-- generated:ecosystem-controller -->\n"
        "<!-- /generated:ecosystem-controller -->\n"
    )
    with pytest.raises(DocTableError, match="twice"):
        _ = render(block + block)


def test_prose_outside_blocks_is_untouched() -> None:
    text = "Before 1.5 and 20.\n\nAfter."
    assert render(text) == text


def test_the_empirical_readme_is_the_generator_template() -> None:
    assert README_PATH.read_text(encoding="utf-8") == README


def test_model_constants_follow_the_code_and_the_patch_table() -> None:
    table = GENERATORS["foraging-model-constants"]()
    animals = int(
        next(row for row in table.splitlines() if "Animals" in row).split("|")[2]
    )
    floor = next(row for row in table.splitlines() if "sign-test" in row)
    assert (
        f"| {Fraction(sign_test_p(animals, 0)).limit_denominator(1 << animals)} |"
        in floor
    )


def test_thinning_values_come_from_whole_ratios_of_the_table() -> None:
    table = GENERATORS["foraging-thinning-factors"]()
    every = next(row for row in table.splitlines() if "Every session" in row)
    primary = next(row for row in table.splitlines() if "Primary range" in row)
    early = next(row for row in table.splitlines() if "Only before" in row)

    def values(row: str) -> set[str]:
        return set(row.split("|")[2].strip(" {}").replace(" ", "").split(","))

    assert values(primary) | values(early) == values(every)
    assert not values(primary) & values(early)


def test_parser_constants_name_one_sampling_period() -> None:
    table = GENERATORS["foraging-parser-constants"]()
    assert sum("Sampling period" in row for row in table.splitlines()) == 1


def test_design_counts_follow_the_configuration() -> None:
    table = GENERATORS["ecosystem-design-counts"]()
    rows = {
        row.split("|")[1].strip(): row.split("|")[2].strip()
        for row in table.splitlines()[2:]
    }
    individuals = int(rows["Exchangeable individuals"])
    assert int(rows["Population states"]) == int(rows["Resource states"]) * (
        individuals + 1
    )
    assert int(rows["Shared uniforms per replicate and generation"]) == (
        3 * individuals + 1
    )
