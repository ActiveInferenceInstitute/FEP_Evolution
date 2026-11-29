import pytest

from scripts.run_lean_build import audit_axioms


def test_standard_axioms_and_axiom_free_proofs_are_admitted():
    log = "'Evolution.a' depends on axioms: [propext, Classical.choice, Quot.sound]\n'Evolution.b' does not depend on any axioms"
    assert audit_axioms(log, ("Evolution.a", "Evolution.b")) == {
        "Evolution.a": ("propext", "Classical.choice", "Quot.sound"),
        "Evolution.b": (),
    }


@pytest.mark.parametrize(
    "log",
    [
        "'Evolution.a' depends on axioms: [sorryAx]",
        "'Evolution.a' depends on axioms: [untrusted]",
        "'Evolution.a' depends on axioms: [propext, hidden_axiom]",
    ],
)
def test_unapproved_axiom_is_rejected(log):
    with pytest.raises(ValueError, match="Unapproved"):
        audit_axioms(log, ("Evolution.a",))


def test_missing_axiom_output_is_rejected():
    with pytest.raises(ValueError, match="Missing"):
        audit_axioms("'Evolution.other' depends on axioms: [propext]", ("Evolution.a",))


@pytest.mark.parametrize(
    "second",
    [
        "'Evolution.a' depends on axioms: [untrusted]",
        "'Evolution.a' depends on axioms: [propext]",
        "'Evolution.a' does not depend on any axioms",
    ],
)
def test_duplicate_report_cannot_hide_a_later_untrusted_dependency(second: str):
    first = "'Evolution.a' depends on axioms: [propext]"
    with pytest.raises(ValueError, match="Duplicate"):
        audit_axioms(first + "\n" + second, ("Evolution.a",))
