"""Each typeset form has an accepted and a left-alone case, and the rewrite is stable."""

from fractions import Fraction

import pytest

from synthesis.manuscript import ManuscriptRegistry, ManuscriptValue
from synthesis.number_format import (
    MINUS,
    VERBATIM_PREFIXES,
    is_verbatim,
    tex_fraction,
    tex_scientific,
    typeset,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3/11", r"$\tfrac{3}{11}$"),
        ("-1/4", r"$-\tfrac{1}{4}$"),
        ("odds 21/29 to 69/148.", r"odds $\tfrac{21}{29}$ to $\tfrac{69}{148}$."),
        ("8/8 animals", r"$\tfrac{8}{8}$ animals"),
    ],
)
def test_fractions_are_inline_tex_as_written(text: str, expected: str) -> None:
    assert typeset(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5.20417e-18", r"$5.20417\times 10^{-18}$"),
        ("1e-06", r"$1\times 10^{-6}$"),
        ("2.5e+03", r"$2.5\times 10^{3}$"),
        ("-4.4e-16", r"$-4.4\times 10^{-16}$"),
        ("| 5.5e-17 | 0 |", r"| $5.5\times 10^{-17}$ | 0 |"),
        ("0.0000e+00", "0.0000"),
        ("residual 1.11022e-16.", r"residual $1.11022\times 10^{-16}$."),
        ("2.6958e-03", r"$2.6958\times 10^{-3}$"),
        ("2.6958e" + MINUS + "03", r"$2.6958\times 10^{-3}$"),
        (MINUS + "1.5e" + MINUS + "10", r"$-1.5\times 10^{-10}$"),
        ("| 1.2000e+00 |", r"| $1.2000\times 10^{0}$ |"),
    ],
)
def test_scientific_notation_is_a_times_ten_power(text: str, expected: str) -> None:
    assert typeset(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("-0.017029", MINUS + "0.017029"),
        ("[0.2, -0.5]", "[0.2, " + MINUS + "0.5]"),
        ("| -2515.8 (3.4) |", "| " + MINUS + "2515.8 (3.4) |"),
        ("x=-1", "x=" + MINUS + "1"),
        ("to -.5", "to " + MINUS + ".5"),
    ],
)
def test_negative_numbers_carry_the_typographic_minus(text: str, expected: str) -> None:
    assert typeset(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "250000",
        "2026-11-25",
        "10-12",
        "pre-2020",
        "hash 2e9804b and bf0a5cc0a6d2e9804b",
        "10.5281/zenodo.24522522",
        "1/1 and 3/",
        "|:---|---:|",
        "`1/2` and `-3e-4`",
        "$x-1$ and $$\\frac{1}{2}-1$$",
        "https://example.org/a-1/2/3e-4",
        "[text](https://example.org/1/2) {#tbl:a-1}",
        "[@key-1] \\autoref{tbl:a-1}",
        "```\n-1 1/2 1e-3\n```",
    ],
)
def test_other_text_is_left_exactly_alone(text: str) -> None:
    assert typeset(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "3/11 and -1/4 and 5e-18 and -0.5",
        "| -1 | 2e-3 | 1/2 |",
        "plain prose with 12 and 3.5",
    ],
)
def test_typesetting_is_idempotent(text: str) -> None:
    once = typeset(text)
    assert typeset(once) == once


def test_digits_are_never_grouped() -> None:
    assert typeset("500000 and 24522522") == "500000 and 24522522"


def test_exact_fraction_helpers() -> None:
    assert tex_fraction(Fraction(3, 4)) == r"$\tfrac{3}{4}$"
    assert tex_fraction(Fraction(-3, 4)) == r"$-\tfrac{3}{4}$"
    assert tex_fraction(Fraction(2)) == "2"
    assert tex_fraction(Fraction(-2)) == MINUS + "2"
    assert tex_scientific("5.2", -17) == r"$5.2\times 10^{-17}$"
    assert tex_scientific("5.2", 3, negative=True) == r"$-5.2\times 10^{3}$"


def test_registry_values_are_typeset_except_verbatim_blocks() -> None:
    registry = ManuscriptRegistry(
        (
            ManuscriptValue("witness.a", "-1/2", "source"),
            ManuscriptValue("witness.b", "12", "source"),
            *(
                ManuscriptValue(prefix + "x", "1/2 and -3", "source")
                for prefix in VERBATIM_PREFIXES
            ),
        )
    )
    by_key = {value.key: value for value in registry.values}
    assert by_key["witness.a"].rendered == r"$-\tfrac{1}{2}$"
    assert by_key["witness.a"].source == "source"
    assert by_key["witness.b"].rendered == "12"
    for prefix in VERBATIM_PREFIXES:
        assert is_verbatim(prefix + "x")
        assert by_key[prefix + "x"].rendered == "1/2 and -3"


def test_registry_is_stable_when_rebuilt_from_its_own_values() -> None:
    first = ManuscriptRegistry((ManuscriptValue("witness.a", "5e-18 and 3/11", "s"),))
    again = ManuscriptRegistry(first.values)
    assert again.values == first.values


def test_rendered_templates_carry_the_typeset_numbers() -> None:
    registry = ManuscriptRegistry(
        (
            ManuscriptValue("witness.a", "3/11", "s"),
            ManuscriptValue("witness.b", "-2", "s"),
        )
    )
    text, _ = registry.render("A {{witness.a}} and {{witness.b}}.", "t.md")
    assert text == "A $\\tfrac{3}{11}$ and " + MINUS + "2."
