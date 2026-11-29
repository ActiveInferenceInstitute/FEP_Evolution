"""One typesetting rule for every number the manuscript registry injects.

A registry value reaches the reader through Pandoc, so its plain text form is
rewritten once, when ``ManuscriptRegistry`` is constructed, and never inside the
modules that compute it. The forms are fixed:

* an exact fraction is inline TeX, ``$\\tfrac{3}{11}$``, in running text and in
  table cells alike, and a whole number stays plain digits;
* a negative number carries the typographic minus sign U+2212, in prose and in
  table cells; inside TeX math the ASCII hyphen already sets a minus;
* scientific notation is ``$a\\times 10^{b}$`` with the exponent as an integer
  without a plus sign or leading zeros, and a zero stays its printed digits;
* digits are never grouped, so ``250000`` stays ``250000``.

Code, TeX math, link targets, URLs, labels, citation keys and TeX commands are
not prose and are left as they are. The rewrite is idempotent.
"""

import re
from fractions import Fraction
from typing import Final

MINUS: Final = "−"
"""Typographic minus sign used in prose and table cells."""

# Registry values that already carry final markup or identifiers rather than
# numbers for the reader: layout and cover blocks, equations and symbols, the
# bibliography and its provenance table, ontology renderings and model paths.
VERBATIM_PREFIXES: Final = (
    "document.",
    "layout.",
    "eq.",
    "eqref.",
    "sym.",
    "symbols",
    "model.",
    "models.",
    "sources.",
    "publication.",
    "bibliography",
    "ontology.",
)

_PROTECTED_PARTS: Final = (
    r"```.*?```",
    r"`[^`\n]*`",
    r"\$\$.*?\$\$",
    r"(?<!\\)\$(?:\\.|[^$\\\n])+\$",
    r"https?://[^\s)\]>]+",
    r"\]\([^)\n]*\)",
    r"\{#[^}\n]*\}",
    r"\[@[^\]\n]*\]",
    r"\\[A-Za-z]+\*?(?:\[[^\]\n]*\])?(?:\{[^{}\n]*\})*",
)
PROTECTED_SPANS: Final = re.compile("|".join(_PROTECTED_PARTS), re.DOTALL)
"""Code, math, links, labels and TeX commands: spans that are not prose."""
_NUMBER_PARTS: Final = (
    r"(?<![\w.$\\/)\]])",
    r"(?:",
    r"(?P<sci_sign>[-−]?)(?P<mantissa>\d+(?:\.\d+)?)[eE]",
    r"(?P<exponent>[+−-]?\d+)(?![\w]|\.\d)",
    r"|(?P<frac_sign>-?)(?P<numerator>\d+)/(?P<denominator>\d+)",
    r"(?![\w/]|\.\d)",
    r"|-(?=\.?\d)",
    r")",
)
_NUMBER: Final = re.compile("".join(_NUMBER_PARTS))


def _tfrac(numerator: str, denominator: str, *, negative: bool) -> str:
    sign = "-" if negative else ""
    return rf"${sign}\tfrac{{{numerator}}}{{{denominator}}}$"


def tex_fraction(value: Fraction) -> str:
    """Inline TeX for an exact rational, plain digits for a whole number."""
    negative = value < 0
    if value.denominator == 1:
        return f"{MINUS if negative else ''}{abs(value.numerator)}"
    return _tfrac(str(abs(value.numerator)), str(value.denominator), negative=negative)


def tex_scientific(mantissa: str, exponent: int, *, negative: bool = False) -> str:
    """Inline TeX ``a\\times 10^{b}`` for a mantissa written as digits."""
    sign = "-" if negative else ""
    return rf"${sign}{mantissa}\times 10^{{{exponent}}}$"


def _replace(match: re.Match[str]) -> str:
    if match["mantissa"] is not None:
        if float(match["mantissa"]) == 0.0:
            # A zero needs no power of ten; keep the printed digits of the cell.
            return match["mantissa"]
        return tex_scientific(
            match["mantissa"],
            int(match["exponent"].replace(MINUS, "-")),
            negative=bool(match["sci_sign"]),
        )
    if match["numerator"] is not None:
        # A ratio of counts such as 8/8 is typeset as written, never reduced.
        if int(match["denominator"]) < 2:
            return match.group()
        return _tfrac(
            match["numerator"], match["denominator"], negative=bool(match["frac_sign"])
        )
    return MINUS


def typeset(text: str) -> str:
    """Rewrite the numbers of prose and table cells; leave everything else."""
    pieces: list[str] = []
    position = 0
    for protected in PROTECTED_SPANS.finditer(text):
        pieces.append(_NUMBER.sub(_replace, text[position : protected.start()]))
        pieces.append(protected.group())
        position = protected.end()
    pieces.append(_NUMBER.sub(_replace, text[position:]))
    return "".join(pieces)


def is_verbatim(key: str) -> bool:
    """Whether a registry key names final markup or identifiers, not reader numbers."""
    return key.startswith(VERBATIM_PREFIXES)
