"""The equation-to-theorem crosswalk is read from, and checked against, Lean."""

from pathlib import Path

import pytest

from synthesis.formal_report import (
    CROSSWALK,
    DISPLAY_THEOREMS,
    TOTALIZED,
    CrosswalkRow,
    crosswalk_table,
    lean_direct_imports,
    lean_theorem_names,
    proof_used_modules,
)

ROOT = Path(__file__).resolve().parents[1]
LEAN = (ROOT / "formal/Evolution.lean").read_text()


def test_every_listed_theorem_is_declared_in_the_lean_file():
    # Given the crosswalk rows and the declarations parsed from the source
    declared = set(lean_theorem_names(LEAN))
    listed = {name for row in CROSSWALK for name in row.theorems}
    # When each listed theorem is looked up
    absent = sorted(listed - declared)
    # Then none is missing
    assert listed
    assert absent == []


def test_absent_theorem_is_rejected():
    # Given a row naming a theorem the source does not declare
    row = CrosswalkRow("selection", ("not_a_theorem",), "None", "None", "Compiled")
    # When the table is generated
    # Then generation fails and names the theorem
    with pytest.raises(ValueError, match="not_a_theorem"):
        crosswalk_table(LEAN, (row,))


def test_unregistered_equation_is_rejected():
    # Given a row whose equation key is not in the notation registry
    row = CrosswalkRow("no_such_equation", (), "None", "None", "Numerical")
    # When the table is generated
    # Then generation fails and names the key
    with pytest.raises(ValueError, match="no_such_equation"):
        crosswalk_table(LEAN, (row,))


def test_lean_names_cover_theorems_and_lemmas_only():
    # Given a hand-written source with a theorem, a lemma, a def and a comment
    text = "theorem a_one : True := trivial\nlemma b_two : True := trivial\n"
    text += "def c_three := 1\n-- theorem d_four\n"
    # When names are extracted
    # Then only the two declarations are returned
    assert lean_theorem_names(text) == ("a_one", "b_two")


def test_status_classes_follow_the_evidence():
    # Given the generated rows
    table = crosswalk_table(LEAN)
    lines = table.splitlines()
    # When the sparse, joint, and solver rows are located
    sparse = [r for r in CROSSWALK if r.hypotheses.startswith("Sparse")]
    joint = [
        r for r in CROSSWALK if "selection_joint_information_preserved" in r.theorems
    ]
    solver = [r for r in CROSSWALK if r.status == "Numerical"]
    # Then sparse loss and equality have compiled counterparts with explicit support
    assert [r.status for r in sparse] == ["Compiled"]
    assert sparse[0].divergence == TOTALIZED
    assert {
        "selection_joint_sparse",
        "transmission_loss",
        "transmission_contracts",
        "transmission_eq_iff_posterior",
        "transmission_eq_iff_recovery",
        "transmission_eq_iff_weights",
    } == set(sparse[0].theorems)
    assert [r.status for r in joint] == ["Compiled"]
    assert solver
    assert all(not r.theorems for r in solver)
    # And one table row exists per crosswalk entry beneath the header pair
    assert len(lines) == len(CROSSWALK) + 2
    assert lines[2].startswith("| \\eqref{eq:selection} |")


def test_every_compiled_display_has_a_row():
    # Given the maintained display-to-theorem map and the default rows
    # When the table is generated, the default map is enforced
    table = crosswalk_table(LEAN)
    # Then every mapped display appears with each of its declarations
    for equation, names in DISPLAY_THEOREMS.items():
        for name in names:
            assert any(
                row.equation == equation and name in row.theorems for row in CROSSWALK
            )
    assert "fitness_gain" in table


def test_display_without_a_row_is_rejected():
    # Given rows that omit a mapped display's declaration
    rows = tuple(row for row in CROSSWALK if row.equation != "fitness_gain")
    # When the table is generated against the display map
    # Then generation fails and names the display and the declaration
    with pytest.raises(ValueError, match="fitness_gain: selection_fitness_gain"):
        crosswalk_table(LEAN, rows, DISPLAY_THEOREMS)


def test_row_declaration_outside_the_display_map_is_rejected():
    # Given a compiled row whose declaration the map does not list
    extra = CrosswalkRow(
        "selection", ("selection_mean",), "Positive mean", "None", "Compiled"
    )
    # When the table is generated against the display map
    # Then generation fails and names the declaration
    with pytest.raises(ValueError, match="selection_mean"):
        crosswalk_table(LEAN, (*CROSSWALK, extra), DISPLAY_THEOREMS)


def test_theorem_column_omits_the_namespace_prefix():
    # Given the generated rows
    table = crosswalk_table(LEAN)
    # Then theorem cells are bare declaration names
    assert "`Evolution." not in table
    assert "`selection_eq_posterior`" in table


def test_paired_calibration_states_conditional_independence():
    # Given the paired-read row
    row = next(r for r in CROSSWALK if r.equation == "paired_cause_calibration")
    # Then its hypotheses name conditional independence of detection
    assert "conditionally independent" in row.hypotheses


def test_direct_imports_and_reference_checked_modules_follow_the_source():
    # Given the Lean source
    direct = lean_direct_imports(LEAN)
    used = proof_used_modules(LEAN)
    # When imports are classified by namespace use outside #check lines
    # Then the geometric modules are reference-checked and the rest are used
    assert "FepSketches.decision_risk" in direct
    assert "decision_risk" in used
    assert "FepSketches.temporal_inference" in direct
    assert "FepSketches.finite_markov_dynamics" in direct
    assert "information_geometry" not in used
    assert "geometric_optimization" not in used
    assert {"temporal_inference", "finite_markov_dynamics"} <= used


def test_unregistered_upstream_module_is_rejected():
    # Given a source importing a module with no registered namespace
    text = "import FepSketches.unknown_module\n"
    # When proof use is classified
    # Then classification fails and names the module
    with pytest.raises(ValueError, match="unknown_module"):
        proof_used_modules(text)
