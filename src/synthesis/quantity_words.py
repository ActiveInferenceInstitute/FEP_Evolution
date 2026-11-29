"""Detect spelled-out and glyph-encoded quantities in manuscript templates.

The digit rule in ``manuscript.audit_template`` cannot see a value written as a
word ("five ninths"), as a Unicode number form, or as digits glued to letters.
Each class below is lexical, so no class lists exempt numbers. A class belongs to
``ENFORCED`` only after every template and registry value passes it; the tests
pin one positive and one negative case per class.

Every surface a reader sees is scanned: running prose, figure and table captions,
table cells and the rendered text of generated registry values. Code, link
targets, label syntax and cross-reference keys are not reader text and are
removed first.

"One" and "two" count directly before a plural noun or before "of the" (class
``small_cardinal``). The class ``adjectival_cardinal`` adds the other counting
forms: "one" or "two" before a hyphenated compound or before any word that is not a
grammatical function word, "both", "pair of" and "double". A function word after
"one" or "two" (a preposition, conjunction, auxiliary or determiner) marks a
pronoun or a numeral that stands alone, which no class reads. Not covered:
"zero", ordinals, and "one" or "two" standing alone.

The class ``postposed_cardinal`` closes the one standing-alone case that is a
count: "one" or "two" placed after the noun it numbers ("generation two",
"phase one"), where the numeral labels a position in a sequence and a stale
label is as wrong as a stale digit. It reads only after a noun that takes such
a label, so a pronoun ("the other one", "no one") never matches.
"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

_UNITS: Final = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    "fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
)
_TENS: Final = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_SCALES: Final = "hundred|thousand|million|billion"
CARDINAL: Final = rf"(?:(?:{_TENS})(?:[- ](?:{_UNITS}))?|{_UNITS}|{_SCALES})"
_ORDINAL_STEMS: Final = (
    "thirds?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?|"
    "elevenths?|twelfths?|(?:thir|four|fif|six|seven|eigh|nine)teenths?|"
    "(?:twen|thir|for|fif|six|seven|eigh|nine)tieths?|hundredths?|thousandths?"
)
_ORDINAL_FRACTIONS: Final = (
    "third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
    "(?:thir|four|fif|six|seven|eigh|nine)teenth|"
    "(?:twen|thir|for|fif|six|seven|eigh|nine)tieth|hundredth|thousandth|"
    "millionth"
)
_COMPOUND_ORDINAL: Final = (
    rf"(?:{_TENS})-(?:firsts?|seconds?|thirds?|fourths?|fifths?|sixths?|"
    r"sevenths?|eighths?|ninths?)"
)


@dataclass(frozen=True, slots=True)
class QuantityClass:
    name: str
    pattern: re.Pattern[str]
    meaning: str


_DECIMAL: Final = (
    rf"\b{CARDINAL}(?:[- ]{CARDINAL})*[- ]point(?:[- ](?:zero|{CARDINAL}))+\b"
)
_PERCENT: Final = rf"\b(?:zero|{CARDINAL})(?:[- ](?:{CARDINAL}))* per ?cent\b"
_TEENS: Final = (
    "eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
)
_SCALE: Final = rf"\b(?:{_TEENS}|{_TENS}|{_SCALES}|dozen)\b"
_FRACTION: Final = (
    rf"\b(?:{CARDINAL}[- ]+(?:{_ORDINAL_STEMS}|quarters?|{_COMPOUND_ORDINAL})"
    rf"|{_COMPOUND_ORDINAL}|(?:{_ORDINAL_STEMS})(?<=s)|quarters?"
    rf"|(?:nearest|per)\s+(?:{_ORDINAL_FRACTIONS})|(?:{_ORDINAL_FRACTIONS})\s+of"
    rf"|(?:a|an)\s+(?:{_ORDINAL_FRACTIONS})(?!\s+(?!(?:and|or|to|than)\b)\w))\b"
)


_PLURAL_NOUN: Final = (
    r"(?![a-z]*(?:ss|us|is)\b)(?!(?:has|was|does|goes|its|always|perhaps|sometimes)\b)"
    r"[a-z]+s\b"
)
_SMALL_CARDINAL: Final = (
    r"\b(?:three|four|five|six|seven|eight|nine|ten)\b"
    rf"|\b(?:one|two)(?=\s+of\s+the\b|\s+{_PLURAL_NOUN})"
)


_FUNCTION_WORD: Final = (
    r"(?!(?:another|of|is|are|was|were|has|have|had|be|been|can|could|may|might|must"
    r"|will|would|shall|should|does|do|did|and|or|nor|but|yet|that|which|who|whom"
    r"|whose|if|when|where|than|to|in|on|at|by|for|with|from|as|the|a|an|its|their"
    r"|this|these|those|not|so|then|too|each|every|per|it|we|they|there|here|how"
    r"|what|why|whether|because|since|while|although|though|until|after|before"
    r"|about|over|under|into|onto|upon|between|among|through|during|across|against"
    r"|within|without|per|via|off|out|up|down)\b)"
)
_ADJECTIVAL_CARDINAL: Final = (
    rf"\b(?:one|two)(?=-[a-z]|\s+{_FUNCTION_WORD}[a-z])"
    r"|\bboth\b|\bpairs? of\b|\bdouble[ds]?\b"
)

_LABELED_NOUN: Final = (
    "generation|step|stage|phase|round|case|part|level|tier|layer|wave|epoch|"
    "census|cohort|order|type|class|group|arm|model|rule|test|trial|panel|"
    "row|column|day|week|era|cycle|iteration|replicate|scale|site|locus|patch"
)
_POSTPOSED_CARDINAL: Final = rf"\b(?:{_LABELED_NOUN})s?\s+(?:one|two)\b(?!-)"


def _compile(expression: str) -> re.Pattern[str]:
    return re.compile(expression, re.IGNORECASE)


CLASSES: Final = (
    QuantityClass(
        "spelled_decimal",
        _compile(_DECIMAL + "|" + _PERCENT),
        "a decimal or percentage spelled as words",
    ),
    QuantityClass(
        "scale_numeral",
        _compile(_SCALE),
        "a teen, tens, hundred, thousand or larger spelled number",
    ),
    QuantityClass(
        "spelled_fraction",
        _compile(_FRACTION),
        "a fraction spelled as a cardinal over a denominator word",
    ),
    QuantityClass(
        "spelled_ratio",
        _compile(rf"\b{CARDINAL}(?:[- ]{CARDINAL})* over {CARDINAL}\b"),
        "a ratio spelled as 'X over Y'",
    ),
    QuantityClass(
        "half_multiple",
        _compile(r"\b(?:half|halves|halved|halving|twice|thrice)\b"),
        "half, twice or thrice of another quantity",
    ),
    QuantityClass(
        "small_cardinal",
        _compile(_SMALL_CARDINAL),
        "a spelled count between three and ten, or one or two before a plural noun",
    ),
    QuantityClass(
        "adjectival_cardinal",
        _compile(_ADJECTIVAL_CARDINAL),
        "one or two before a compound or noun phrase, both, pair of, or double",
    ),
    QuantityClass(
        "postposed_cardinal",
        _compile(_POSTPOSED_CARDINAL),
        "one or two after the noun it numbers, as in 'generation two'",
    ),
)

# Classes whose all-template and registry audit is clean. Tests assert that this
# is a subset of CLASSES; promote a class only after clearing its hits.
ENFORCED: Final[frozenset[str]] = frozenset(
    {
        "spelled_decimal",
        "scale_numeral",
        "spelled_fraction",
        "spelled_ratio",
        "half_multiple",
        "small_cardinal",
        "adjectival_cardinal",
        "postposed_cardinal",
    }
)

_LINK_TARGET: Final = re.compile(r"\]\([^)]*\)")
_INLINE_CODE: Final = re.compile(r"`[^`\n]*`")
_CODE_FENCE: Final = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
_LABEL: Final = re.compile(r"\{#[A-Za-z][\w:.-]*\}")
_REFERENCE: Final = re.compile(r"\\(?:auto|eq)?ref\{[^}]*\}|\\hyperlink\{[^}]*\}")
_GLUED: Final = re.compile(r"(?<![\w{.@:/-])[A-Za-z]+\d+|\d+[A-Za-z]+")


def prose_of(content: str) -> str:
    """Return the reader-visible text, captions and table cells included.

    Code, link targets, ``{#label}`` attributes and cross-reference keys are not
    text a reader sees, so a label slug such as ``fig:four-arms`` cannot match.
    """
    text = _CODE_FENCE.sub(" ", content)
    text = _INLINE_CODE.sub(" ", text)
    text = _LABEL.sub(" ", _REFERENCE.sub(" ", text))
    return _LINK_TARGET.sub("]", text)


def number_form_glyph(text: str) -> str | None:
    """Return a Unicode number-form character (category No or Nl), if any."""
    for char in text:
        if unicodedata.category(char) in {"No", "Nl"}:
            return char
    return None


def glued_digits(text: str) -> str | None:
    """Return a digit run attached to letters ("H2", "3x"), if any."""
    match = _GLUED.search(text)
    return match.group() if match else None


def quantity_hits(
    content: str, classes: frozenset[str] | None = None
) -> tuple[tuple[str, str], ...]:
    """Return ``(class name, matched text)`` for every selected class."""
    chosen = ENFORCED if classes is None else classes
    prose = prose_of(content)
    return tuple(
        (item.name, match.group())
        for item in CLASSES
        if item.name in chosen
        for match in item.pattern.finditer(prose)
    )


def registry_hits(
    values: Iterable[tuple[str, str]], classes: frozenset[str] | None = None
) -> tuple[tuple[str, str, str], ...]:
    """Return ``(key, class name, matched text)`` for generated registry text.

    ``values`` pairs each registry key with its rendered text. Generated tables
    and captions reach the reader without passing through a template, so they
    face the same classes as the templates do.
    """
    return tuple(
        (key, name, text)
        for key, rendered in values
        for name, text in quantity_hits(rendered, classes)
    )
