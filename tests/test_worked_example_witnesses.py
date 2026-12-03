"""Worked-example values come from named constants and exact computations."""

import re
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from synthesis import analytic_witnesses, lineage_witnesses, notation, rg_survival
from synthesis.analytic_witnesses import (
    FAMILY_SLOTS,
    finite_mean,
    growth_ranking,
    haploid_rules,
    lineage_share,
    neutral_census,
    selection_counterexample,
    witness_values,
)
from synthesis.count_values import count_values
from synthesis.lineage_witnesses import (
    Division,
    Leaf,
    chronological,
    live_leaves,
    retrospective,
    stage_witness,
    tree_witness,
)
from synthesis.phase_design import phase_design_values
from synthesis.precision_identifiability import (
    PRECISION,
    RIVAL_SCALE,
    UTILITY_CONTRAST,
    choice_probability,
    precision_designs,
)
from synthesis.report_tables import same_parent_probability
from synthesis.rg_survival import (
    CONTROL_SURVIVAL,
    HETEROGENEOUS_SURVIVAL,
    lifted_survival,
    survival_design_values,
    survival_diagnostics,
)

ROOT = Path(__file__).resolve().parents[1]
F = Fraction


def _values() -> dict[str, str]:
    registry = (
        *witness_values(),
        *phase_design_values(),
        *survival_design_values(),
        *count_values(ROOT),
    )
    return {value.key: value.rendered for value in registry}


def test_stage_witness_matches_the_hand_calculation() -> None:
    result = stage_witness()
    # Value (1, 2) times the projection gives (1 + 1, 4) = 2 * (1, 2).
    assert result.growth == 2
    # The first action gives 2 newborns: count 2, value 2. The second gives 1
    # newborn and 3/4 adult: count 7/4, value 1 + 3/2 = 5/2.
    assert (result.first_count, result.first_value) == (2, 2)
    assert (result.second_count, result.second_value) == (F(7, 4), F(5, 2))
    # The labelled newborn projects to 1 + 1/2 and the labelled adult to 4.
    assert (result.next_first, result.next_second) == (F(3, 2), 4)
    assert (result.initial_fraction, result.projected_fraction) == (F(1, 2), F(3, 11))
    assert result.value_share == F(1, 3)


def test_stage_witness_rejects_values_that_are_not_a_left_eigenvector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lineage_witnesses, "STAGE_VALUE", (F(1), F(3)))
    with pytest.raises(ValueError, match="left eigenvector"):
        _ = stage_witness()


def test_stage_witness_rejects_actions_that_do_not_reverse_the_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lineage_witnesses, "SECOND_ACTION", (F(1), F(1, 4)))
    with pytest.raises(ValueError, match="oppositely"):
        _ = stage_witness()


def test_tree_witness_matches_the_hand_calculation() -> None:
    result = tree_witness()
    # Leaves sit at depths 1, 2 and 2, so the chronological law is 1/2, 1/4, 1/4.
    assert result.chronological_leaves == (F(1, 2), F(1, 4), F(1, 4))
    assert result.retrospective_leaf == F(1, 3)
    assert (result.chronological_follow, result.retrospective_follow) == (
        F(1, 2),
        F(2, 3),
    )
    # The mean division count under the uniform leaf law is (1 + 2 + 2) / 3.
    assert result.mean_divisions == F(5, 3)
    assert (result.chronological_deep, result.retrospective_deep) == (
        F(1, 4),
        F(1, 3),
    )
    assert (result.pooled_deep, result.larger_share) == (F(2, 5), F(3, 5))
    assert (result.survival, result.terminated_mass) == (F(1, 2), F(1, 2))
    assert (result.conditional_leaf, result.live_leaves) == (F(1, 2), 2)


def test_tree_laws_sum_to_one_and_ignore_dead_leaves() -> None:
    tree = Division((Leaf(alive=False), Division((Leaf(), Leaf()))))
    assert sum(chronological(tree), F(0)) == 1
    assert retrospective(tree) == (F(0), F(1, 2), F(1, 2))
    assert live_leaves(tree) == 2


def test_tree_laws_reject_a_tree_without_live_leaves_or_wrong_branching() -> None:
    with pytest.raises(ValueError, match="live leaves"):
        _ = retrospective(Division((Leaf(alive=False), Leaf(alive=False))))
    with pytest.raises(ValueError, match="daughters"):
        _ = chronological(Division((Leaf(), Leaf(), Leaf())))


def test_tree_witness_rejects_a_nonuniform_realized_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lineage_witnesses, "LARGER", lineage_witnesses.TERMINATED)
    with pytest.raises(ValueError, match="uniform"):
        _ = tree_witness()


def test_selection_counterexample_matches_the_hand_calculation() -> None:
    result = selection_counterexample()
    # Fitness 1 + e/2 covaries with z = g + e through e alone: Cov = E[e^2] / 2.
    assert result.differential == F(1, 2)
    assert result.phenotypic_variance == 2
    assert result.gradient == F(1, 4)
    assert result.breeding_variance == 1
    # The breeder predicts 1 * 1/4; the residual -1/4 returns the true zero.
    assert result.breeder_prediction == F(1, 4)
    assert result.residual_covariance == F(-1, 4)
    assert result.actual_covariance == 0


def test_selection_counterexample_rejects_uncentered_traits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(analytic_witnesses, "DEVIATION_SUPPORT", (F(0), F(2)))
    with pytest.raises(ValueError, match="centered"):
        _ = selection_counterexample()


def test_growth_ranking_matches_the_hand_calculation() -> None:
    result = growth_ranking()
    # Arithmetic mean (1/4 + 4) / 2 = 17/8; geometric mean sqrt(1/4 * 4) = 1.
    assert result.arithmetic_variable == F(17, 8)
    assert result.geometric_variable == 1
    assert result.geometric_constant == F(3, 2)


def test_growth_ranking_rejects_an_irrational_mean_and_a_missing_reversal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(analytic_witnesses, "VARIABLE_MULTIPLIERS", (F(1, 4), F(3)))
        with pytest.raises(ValueError, match="rational"):
            _ = growth_ranking()
    with monkeypatch.context() as patch:
        patch.setattr(analytic_witnesses, "CONSTANT_MULTIPLIER", F(1, 2))
        with pytest.raises(ValueError, match="oppositely"):
            _ = growth_ranking()


def test_finite_mean_matches_the_hand_calculation() -> None:
    result = finite_mean()
    # q(1/2) = 1 / (3/2) = 2/3, so the counts are binomial(2, 2/3).
    assert result.count_law == (F(1, 9), F(4, 9), F(4, 9))
    assert result.mean_frequency == F(2, 3)
    # E[q(K/2)] = 4/9 * 2/3 + 4/9 * 1 = 20/27 while q(2/3) = 4/5.
    assert result.mean_of_update == F(20, 27)
    assert result.update_of_mean == F(4, 5)


def test_finite_mean_rejects_a_neutral_update(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analytic_witnesses, "FOCAL_WEIGHT", F(1))
    with pytest.raises(ValueError, match="orders of averaging"):
        _ = finite_mean()


def test_displayed_equations_follow_the_witness_constants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert r"\tfrac{17}{8}" in notation.render_equation("growth_ranking_counterexample")
    assert r"\frac{2x}{1+x}" in notation.render_equation("finite_mean_counterexample")
    monkeypatch.setattr(analytic_witnesses, "FOCAL_WEIGHT", F(3))
    monkeypatch.setattr(notation, "FOCAL_WEIGHT", F(3))
    assert r"\frac{3x}{1+2x}" in notation.finite_mean_equation()
    monkeypatch.setattr(notation, "FOCAL_WEIGHT", F(5, 2))
    with pytest.raises(ValueError, match="whole"):
        _ = notation.finite_mean_equation()


def test_haploid_rules_match_the_hand_calculation() -> None:
    result = haploid_rules()
    # One each gives zero; a multinomial draw gives 4 * 12 / 16 / 12 = 1/4; a
    # chosen pair gives (2 + 2) / 12 = 1/3.
    assert result.pair == (0, F(1, 4), F(1, 3))
    assert dict(FAMILY_SLOTS) == {"pair": 2, "triple": 3}
    assert same_parent_probability((1, 1, 1, 1), 2) == result.pair[0]
    assert same_parent_probability((2, 2, 0, 0), 2) == result.pair[2]


def test_haploid_rules_reject_a_pair_that_cannot_fill_the_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(analytic_witnesses, "CHOSEN_PARENTS", 3)
    with pytest.raises(ValueError, match="fill every"):
        _ = haploid_rules()


def test_lineage_share_matches_the_hand_calculation() -> None:
    result = lineage_share()
    # (1/2 + 3/4) / 2 = 5/8 against mean output 2 over 2 + 1 = 2/3.
    assert result.realized == F(5, 8)
    assert result.normalized == F(2, 3)


def test_lineage_share_rejects_rules_that_agree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(analytic_witnesses, "FIRST_LINEAGE_OUTPUTS", (F(2), F(2)))
    monkeypatch.setattr(analytic_witnesses, "SECOND_LINEAGE_OUTPUT", F(2))
    with pytest.raises(ValueError, match="different predictions"):
        _ = lineage_share()


def test_neutral_census_matches_the_binomial_row() -> None:
    result = neutral_census()
    assert (result.offspring, result.exit_each, result.continuing) == (
        2,
        F(1, 4),
        F(1, 2),
    )


def test_registered_values_carry_exact_renderings_and_provenance() -> None:
    values = {value.key: value for value in witness_values()}
    assert values["witness.tree.mean_divisions"].rendered == "5/3"
    assert values["witness.selection.residual_covariance"].rendered == "-1/4"
    assert values["witness.stage.projected_fraction"].rendered == "3/11"
    assert all(value.source.startswith("src/synthesis/") for value in values.values())


def test_survival_design_values_match_the_prose_and_the_lift() -> None:
    values = _values()
    assert values["witness.survival.switch"] == "1/4"
    assert values["witness.survival.control"] == "7/10"
    assert [
        values[f"witness.survival.{name}"]
        for name in ("first_a", "first_b", "second_a", "second_b")
    ] == ["9/10", "3/5", "1/2", "4/5"]
    assert values["witness.survival.lifted"] == "7/10"
    assert lifted_survival(HETEROGENEOUS_SURVIVAL) == (CONTROL_SURVIVAL,) * 2


def test_survival_design_constants_drive_the_computed_laws() -> None:
    arrays = survival_diagnostics()
    exact = arrays["survival_exact_law"]
    living = np.sum(exact[:, 1, :2], axis=1)
    # One step from bin A: the start state's own survival weight is the living mass.
    expected = (
        CONTROL_SURVIVAL,
        HETEROGENEOUS_SURVIVAL[0],
        HETEROGENEOUS_SURVIVAL[1],
        rg_survival.MATCHED_SURVIVAL[0],
        rg_survival.CYCLE_SURVIVAL,
    )
    assert list(living) == pytest.approx([float(weight) for weight in expected])
    moved = exact[0, 1, :2]
    switch = float(rg_survival.MOVEMENT_SWITCH * CONTROL_SURVIVAL)
    assert moved[1] == pytest.approx(switch)


def test_survival_design_rejects_a_lift_that_misses_the_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rg_survival, "CONTROL_SURVIVAL", F(3, 5))
    with pytest.raises(ValueError, match="control survival"):
        _ = survival_diagnostics()
    with pytest.raises(ValueError, match="one weight per"):
        _ = lifted_survival((F(1, 2),))


def test_phase_design_values_match_the_prose() -> None:
    values = _values()
    names = (
        "parent_first",
        "parent_second",
        "persist_first",
        "persist_second",
        "baseline_grade",
        "baseline_detection",
        "phase_high",
        "phase_low",
        "arms",
        "targets",
    )
    assert [values[f"witness.phase.{name}"] for name in names] == [
        "1/2",
        "1/4",
        "3/4",
        "2/3",
        "3/8",
        "3/4",
        "1/2",
        "1/4",
        "3",
        "3",
    ]


def test_precision_rival_leaves_the_product_of_precision_and_utility_fixed() -> None:
    assert RIVAL_SCALE * PRECISION * (UTILITY_CONTRAST / RIVAL_SCALE) == pytest.approx(
        PRECISION * UTILITY_CONTRAST
    )
    single = precision_designs()[0]
    scale, information = 1.0, 0.0
    rival = choice_probability(2 * PRECISION, UTILITY_CONTRAST / 2, scale, information)
    base = choice_probability(PRECISION, UTILITY_CONTRAST, scale, information)
    assert single.ridge_probability_change == abs(rival - base)


def test_every_worked_example_token_in_the_templates_is_registered() -> None:
    registered = set(_values()) | {
        "witness.ecosystem.arms",
        "witness.ecosystem.protocols",
        "witness.wf.coarse.census",
    }
    token = re.compile(r"\{\{(witness\.[A-Za-z0-9_.]+)\}\}")
    used = {
        (path.name, match.group(1))
        for path in sorted((ROOT / "docs/manuscript/sections").glob("*.md"))
        for match in token.finditer(path.read_text(encoding="utf-8"))
    }
    assert used
    assert {item for item in used if item[1] not in registered} == set()


def test_every_registered_value_is_used_by_a_template_or_a_test() -> None:
    templates = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "docs/manuscript/sections").glob("*.md"))
    )
    new_families = (
        "witness.stage.",
        "witness.tree.",
        "witness.selection.",
        "witness.growth.",
        "witness.finite.",
        "witness.haploid.",
        "witness.lineage.",
        "witness.neutral.",
        "witness.phase.",
        "witness.survival.",
    )
    unused = [
        key
        for key in _values()
        if key.startswith(new_families) and "{{" + key + "}}" not in templates
    ]
    assert unused == []


def test_stage_witness_is_a_frozen_result() -> None:
    result = stage_witness()
    with pytest.raises(AttributeError):
        result.growth = F(3)  # pyright: ignore[reportAttributeAccessIssue]
    assert replace(result, growth=F(3)).growth == 3
