"""Each lexical class of hand-typed quantity has a rejected and an accepted case."""

import re
from fractions import Fraction
from math import log, sqrt
from pathlib import Path

import pytest

from synthesis import analytic_witnesses
from synthesis.analytic_witnesses import coarse_fixation, linked_loci, pooled_histories
from synthesis.interval_levels import FAMILY_ERROR_LEVEL, hoeffding_radius
from synthesis.manuscript import (
    InjectionError,
    ManuscriptRegistry,
    ManuscriptValue,
    audit_template,
)
from synthesis.notation import render_reading_guide_table, render_symbol_table
from synthesis.precision_identifiability import precision_design_table
from synthesis.quantity_words import (
    CLASSES,
    ENFORCED,
    glued_digits,
    number_form_glyph,
    prose_of,
    quantity_hits,
    registry_hits,
)
from synthesis.stage_value_example import stage_value_table

ROOT = Path(__file__).resolve().parents[1]

# (class, rejected text, accepted text)
CASES: tuple[tuple[str, str, str], ...] = (
    (
        "spelled_decimal",
        "Bars show one point nine six standard errors.",
        "Bars show {{intervals.normal_z}} standard errors.",
    ),
    (
        "spelled_decimal",
        "A bound at the ninety-nine percent level.",
        "A bound at the {{intervals.family_coverage}} level.",
    ),
    (
        "scale_numeral",
        "The census has twenty individuals.",
        "The census has {{study.population}} individuals.",
    ),
    (
        "scale_numeral",
        "Across one hundred replicates.",
        "Across {{study.replicates}} replicates.",
    ),
    (
        "spelled_fraction",
        "The share falls to five ninths.",
        "The share falls to {{witness.history.pooled}}.",
    ),
    (
        "spelled_fraction",
        "Survival is seven tenths in both bins.",
        "A third control keeps the bins and the second arm differs.",
    ),
    (
        "spelled_fraction",
        "Mass of one quarter remains.",
        "The first and second arms agree.",
    ),
    (
        "spelled_fraction",
        "Rounded to the nearest tenth.",
        "The third arm and the tenth replicate agree.",
    ),
    (
        "spelled_fraction",
        "A hundredth of the mass remains, a third of it at the boundary.",
        "A third control keeps the bins and the fourth arm differs.",
    ),
    (
        "spelled_fraction",
        "The share grows by a quarter and then holds.",
        "The share grows by the {{study.growth}} and then holds.",
    ),
    (
        "spelled_ratio",
        "The mean is twenty-one over twenty-nine.",
        "The mean is {{wf.fixation.deadline_mean}}.",
    ),
    (
        "half_multiple",
        "The pair carries half the mass.",
        "The pair carries the shared mass.",
    ),
    (
        "half_multiple",
        "The error doubles twice before it halves.",
        "The error shrinks before the next census.",
    ),
    (
        "small_cardinal",
        "The study compares four arms.",
        "The study compares the {{study.arms}} arms.",
    ),
    (
        "small_cardinal",
        "Contrast three survey models.",
        "Contrast a survey model with another.",
    ),
    (
        "small_cardinal",
        "Two observers read the cohort and one of the reads misses.",
        "An observer reads the cohort; the first is blind and the second reads.",
    ),
    (
        "small_cardinal",
        "The four-state cycle repeats.",
        "The {{witness.survival.states}}-state cycle repeats.",
    ),
    (
        "adjectival_cardinal",
        "Both models share a two-state prior and a double miss.",
        "The models share the {{witness.survival.states}}-state prior.",
    ),
    (
        "adjectival_cardinal",
        "Every pair of reports follows one population interval.",
        "Every combination of reports follows a population interval.",
    ),
    (
        "adjectival_cardinal",
        "The two initial preparations differ.",
        "The {{witness.survival.types}} initial preparations differ.",
    ),
    (
        "postposed_cardinal",
        "| Fixation by generation two | Absorbed in phase one |",
        "| Fixation by generation {{wf.fixation.deadline}} | The other one |",
    ),
    (
        "postposed_cardinal",
        "The state at census one differs from census two.",
        "The state at the first census differs from the second; no one is skipped.",
    ),
)


@pytest.mark.parametrize(("name", "rejected", "accepted"), CASES)
def test_each_class_rejects_its_form_and_accepts_the_registered_form(
    name: str, rejected: str, accepted: str
) -> None:
    selected = frozenset({name})
    hits = quantity_hits(rejected, selected)
    assert hits
    assert {hit[0] for hit in hits} == {name}
    assert not quantity_hits(re.sub(r"\{\{[^}]*\}\}", "", accepted), selected)


@pytest.mark.parametrize(
    "text",
    [
        "One can see that the arms differ.",
        "The arms differ from one another.",
        "Each arm differs by one or more units of the same census.",
        "Counts are taken one by one, and no one is skipped.",
        "Only one of those arms is fixed.",
    ],
)
def test_adjectival_cardinal_ignores_pronouns_and_stand_alone_numerals(
    text: str,
) -> None:
    assert not quantity_hits(text, frozenset({"adjectival_cardinal"}))


def test_every_declared_class_has_a_positive_and_negative_case() -> None:
    declared = {item.name for item in CLASSES}
    assert {case[0] for case in CASES} == declared
    assert ENFORCED <= declared


@pytest.mark.parametrize("text", [item[1] for item in CASES if item[0] in ENFORCED])
def test_enforced_classes_fail_the_template_audit(text: str) -> None:
    with pytest.raises(InjectionError, match="Spelled quantity"):
        audit_template(text, "section.md")


@pytest.mark.parametrize("text", [item[2] for item in CASES if item[0] in ENFORCED])
def test_registered_forms_pass_the_template_audit(text: str) -> None:
    audit_template(text, "section.md")


def test_every_declared_class_is_enforced() -> None:
    assert {item.name for item in CLASSES} == ENFORCED


ENFORCED_SAMPLES: tuple[str, ...] = tuple(
    case[1] for case in CASES if case[0] in ENFORCED
)


@pytest.mark.parametrize("sample", ENFORCED_SAMPLES)
def test_captions_and_table_cells_face_the_enforced_classes(sample: str) -> None:
    surfaces = (
        f"![{sample}](figures/panel.png){{#fig:panel}}",
        f": {sample} {{#tbl:panel}}",
        f"| Design | Note |\n|:--|:--|\n| arm | {sample} |",
        f"A heading line.\n\n{sample}",
    )
    for surface in surfaces:
        assert quantity_hits(surface)
        with pytest.raises(InjectionError, match="Spelled quantity"):
            audit_template(surface, "section.md")


def test_label_slugs_and_cross_reference_keys_are_not_reader_text() -> None:
    text = (
        "Rows follow \\autoref{tbl:five-ninths}.\n\n"
        "![A panel.](figures/x.png){#fig:half-mass}\n\n"
        ": A table. {#tbl:twice-seven-tenths}"
    )
    assert not quantity_hits(text, frozenset(item.name for item in CLASSES))
    assert prose_of(text).count("tenths") == 0


def test_generated_registry_text_is_scanned_like_a_template() -> None:
    values = (
        ("tables.ok", "| Design | Share |\n|:--|--:|\n| arm | 3/4 |"),
        ("tables.bad", "| Design | Share |\n|:--|--:|\n| arm | a quarter |"),
        ("captions.bad", "The ridge shrinks by half."),
    )
    assert registry_hits(values) == (
        ("tables.bad", "spelled_fraction", "quarter"),
        ("captions.bad", "half_multiple", "half"),
    )


def test_generated_worked_example_values_pass_every_enforced_class() -> None:
    registry = (
        *((v.key, v.rendered) for v in analytic_witnesses.witness_values()),
        ("precision.table", precision_design_table()),
        ("stage.table", stage_value_table()),
        ("symbols", render_symbol_table()),
        ("reading_guide", render_reading_guide_table()),
    )
    assert registry_hits(registry) == ()


def test_code_and_link_targets_are_not_prose() -> None:
    text = "Use `five_ninths` and [the plan](plans/seven-tenths.md).\n```\nninety\n```"
    assert not quantity_hits(text, frozenset(item.name for item in CLASSES))
    assert prose_of(text).count("ninety") == 0


@pytest.mark.parametrize("glyph", ["½", "①", "Ⅳ", "²"])
def test_number_form_glyphs_are_rejected(glyph: str) -> None:
    assert number_form_glyph("ratio " + glyph) == glyph
    with pytest.raises(InjectionError):
        audit_template("The ratio is " + glyph + " here.", "section.md")


def test_ordinary_text_has_no_number_form_glyph() -> None:
    assert number_form_glyph("An ordinary sentence with a dash – and quotes.") is None


@pytest.mark.parametrize("text", ["panel H2 shows", "a 3x gain", "Fig5 reports"])
def test_digits_attached_to_letters_are_rejected(text: str) -> None:
    assert glued_digits(text) is not None
    with pytest.raises(InjectionError, match="numeric"):
        audit_template(text, "section.md")


def test_citation_keys_and_tokens_with_digits_remain_allowed() -> None:
    audit_template("As shown [@friston2023] with {{study.n}} and {{eq.a1}}.", "x.md")


def test_every_template_passes_every_enforced_class() -> None:
    templates = sorted((ROOT / "docs/manuscript/sections").glob("*.md"))
    assert templates
    for path in templates:
        if path.name.startswith("00_"):
            continue
        audit_template(path.read_text(encoding="utf-8"), path.name)


def test_interval_levels_are_defined_in_one_module() -> None:
    offenders = [
        path.relative_to(ROOT).as_posix()
        for path in sorted((ROOT / "src").rglob("*.py"))
        if path.name != "interval_levels.py"
        and re.search(r"(?<![\w.])1\.96(?![\w])", path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_hoeffding_radius_matches_the_union_bound_and_rejects_empty_panels() -> None:
    radius = hoeffding_radius(10, 1000)
    assert radius == pytest.approx(sqrt(log(2 * 10 / FAMILY_ERROR_LEVEL) / (2 * 1000)))
    with pytest.raises(ValueError, match="at least one"):
        _ = hoeffding_radius(0, 10)
    with pytest.raises(ValueError, match="at least one"):
        _ = hoeffding_radius(10, 0)


def test_pooled_histories_match_the_hand_calculation() -> None:
    result = pooled_histories()
    # Wet shares 8 of 12 and dry shares 1 of 4; pooled value is 9 of 16.
    assert result.selected_share == {"wet": Fraction(2, 3), "dry": Fraction(1, 4)}
    assert result.cohort_mean == Fraction(11, 24)
    assert result.pooled == Fraction(9, 16)
    assert result.wet_value_share == Fraction(3, 4)
    assert result.rescaled_wet_share == Fraction(1, 2)


def test_pooled_histories_reject_an_ordering_the_prose_would_misstate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        analytic_witnesses,
        "HISTORY_VALUES",
        {"wet": (Fraction(8), Fraction(4)), "dry": (Fraction(2), Fraction(1))},
    )
    with pytest.raises(ValueError, match="between the means"):
        _ = pooled_histories()


def test_linked_loci_match_the_hand_calculation() -> None:
    result = linked_loci()
    # Coupled: 4 * 1/2 over mean output 3; repulsed: 1 * 1/2 over mean 3/2.
    assert result.selected_first == {
        "coupled": Fraction(2, 3),
        "repulsed": Fraction(1, 3),
    }
    # Recombination halves the disequilibrium: haplotype masses 3/8 and 1/8.
    assert result.selected_after_recombination == {
        "coupled": Fraction(13, 21),
        "repulsed": Fraction(7, 15),
    }


def test_linked_loci_reject_unmatched_marginals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        analytic_witnesses,
        "REPULSED",
        {"Ab": Fraction(1, 4), "aB": Fraction(3, 4)},
    )
    with pytest.raises(ValueError, match="marginal"):
        _ = linked_loci()


def test_coarse_fixation_matches_the_hand_calculation() -> None:
    result = coarse_fixation()
    # Counts 1 and 2 of 3: segregating mass 4/9 + 2/9; absorbed by two 1/3 + 2/9.
    assert result.segregating == Fraction(2, 3)
    assert result.absorbed_by_two == Fraction(5, 9)
    assert result.assay == (Fraction(29, 243), Fraction(106, 243))


@pytest.mark.parametrize("census", [2, 4, 5])
def test_coarse_fixation_rejects_censuses_that_do_not_lump(census: int) -> None:
    with pytest.raises(ValueError, match="census|lumpable|interior"):
        _ = coarse_fixation(census)


def test_registry_construction_refuses_a_spelled_generated_value() -> None:
    clean = ManuscriptValue("tables.ok", "arm | 3/4", "fixture")
    bad = ManuscriptValue("captions.bad", "The ridge shrinks by half.", "fixture")
    _ = ManuscriptRegistry((clean,))
    with pytest.raises(InjectionError, match="captions.bad"):
        _ = ManuscriptRegistry((clean, bad))
