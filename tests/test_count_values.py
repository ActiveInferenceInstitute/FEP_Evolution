"""Each design count the prose names has an independent derivation and a refusal."""

import json
from pathlib import Path
from typing import cast

import pytest

from synthesis import count_values as module
from synthesis.analytic_witnesses import HAPLOTYPE_OUTPUT, VARIABLE_MULTIPLIERS
from synthesis.count_values import (
    count_values,
    kernel_families,
    survival_bins,
    type_counts,
)
from synthesis.ecosystem_config import load_ecosystem_config
from synthesis.focal_type import baseline_type, focal_type
from synthesis.manuscript import ManuscriptRegistry
from synthesis.narrative_figures import PARADIGMS, READOUTS
from synthesis.notation import Symbol, symbols
from synthesis.paired_counts import MISSES, MODELS, OBSERVERS
from synthesis.paired_exit_survey import CASES, DOUBLE_MISS, PAIRS
from synthesis.rg_memory_figures import HIDDEN_TERMS
from synthesis.rg_survival import HETEROGENEOUS_SURVIVAL
from synthesis.stage_value_example import STAGES, environments

ROOT = Path(__file__).resolve().parents[1]


def _values() -> dict[str, str]:
    return {value.key: value.rendered for value in count_values(ROOT)}


def test_paired_counts_follow_the_witness_definition() -> None:
    values = _values()
    assert PAIRS[DOUBLE_MISS] == (0,) * OBSERVERS
    assert values["paired.observers"] == str(len(PAIRS[DOUBLE_MISS]))
    assert values["paired.misses"] == str(MISSES) == values["paired.observers"]
    assert values["paired.models"] == str(len(CASES)) == str(MODELS)


def test_ecosystem_counts_follow_the_configuration() -> None:
    config = load_ecosystem_config(ROOT / "config/ecosystem.json")
    values = _values()
    assert values["ecosystem.types"] == str(len(config.precision))
    assert values["ecosystem.resource_levels"] == str(len(config.abundance_probability))
    assert focal_type() == 1
    assert baseline_type(len(config.precision)) == 0
    assert _values()["ecosystem.baseline_type"] == "0"
    assert values["ecosystem.focal_type"] == "1"
    # The state index is the resource times the type-count range plus the count.
    assert type_counts() * len(config.abundance_probability) == 6


def test_survival_design_splits_its_fine_states_evenly() -> None:
    bins, types = survival_bins()
    assert bins * types == len(HETEROGENEOUS_SURVIVAL)
    assert _values()["witness.survival.bins"] == str(bins)
    assert _values()["witness.survival.types"] == str(types)


def test_design_counts_match_their_independent_definitions() -> None:
    values = _values()
    settings = cast(
        list[object],
        json.loads((ROOT / "config/biological_settings.json").read_text()),
    )
    assert values["biological.settings"] == str(len(settings))
    assert HIDDEN_TERMS == ("fine_hidden", "intermediate_hidden")
    assert values["rg_memory.discarded_scales"] == str(len(HIDDEN_TERMS))
    assert values["stage_value.stages"] == str(len(STAGES))
    assert values["stage_value.environments"] == str(len(environments()))
    assert values["witness.growth.environments"] == str(len(VARIABLE_MULTIPLIERS))
    assert values["witness.linked.loci"] == str(len(next(iter(HAPLOTYPE_OUTPUT))))
    assert values["introduction.paradigms"] == str(len(PARADIGMS))
    assert values["methods.readouts"] == str(len(READOUTS))


def test_every_count_is_a_whole_number_with_a_source() -> None:
    for value in count_values(ROOT):
        assert value.rendered.isdigit()
        assert value.source


def test_counts_register_without_duplicates() -> None:
    _ = ManuscriptRegistry(count_values(ROOT))


def test_kernel_families_hold_in_the_catalogue() -> None:
    assert kernel_families() == 3


def test_kernels_that_share_a_glyph_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = tuple(
        Symbol(s.key, r"\mathsf K_{\mathrm{res}}", s.meaning, s.domain)
        if s.key == "eco_joint_kernel"
        else s
        for s in symbols()
    )
    monkeypatch.setattr(module, "symbols", lambda: changed)
    with pytest.raises(ValueError, match="shares a glyph"):
        _ = kernel_families()


def test_kernels_in_the_wrong_style_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    changed = tuple(
        Symbol(s.key, r"\mathbb K_N", s.meaning, s.domain)
        if s.key == "eco_joint_kernel"
        else s
        for s in symbols()
    )
    monkeypatch.setattr(module, "symbols", lambda: changed)
    with pytest.raises(ValueError, match="glyph style"):
        _ = kernel_families()


@pytest.mark.parametrize("types", [1, 3])
def test_a_design_without_one_baseline_type_is_refused(types: int) -> None:
    with pytest.raises(ValueError, match="exactly one baseline"):
        _ = baseline_type(types)
