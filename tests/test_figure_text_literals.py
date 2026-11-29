"""Figure text carries no handwritten quantity: values come from data or indices.

Lexical rule over every string constant of a figure module. A constant must hold
no ASCII digit (except the base of a power-of-ten tick, ``10$^{``), no Unicode
number form, none of the enforced spelled-quantity classes and no spelled small
count in any position ("two-bin", "both", "zero", "pair of"). Only structural
positions are exempt, and none names a number or a sentence: docstrings and other
bare string statements, exception
messages, format specifications, dictionary keys and subscripts, regular
expressions, values of Matplotlib style keywords, color codes, and lower-case
identifier or path strings that name a file or a key. A number that a label must
show is formatted from the configuration, a result, a loop variable or a named
module constant, so a configuration change cannot leave a stale numeral in a figure.
"""

import ast
import re
from pathlib import Path

import pytest

from synthesis.quantity_words import CARDINAL, number_form_glyph, quantity_hits

SOURCE = Path(__file__).resolve().parents[1] / "src/synthesis"
FIGURE_IMPORTS = ("matplotlib", "synthesis.figure_style")
RELATIVE_FIGURE_IMPORTS = (
    "concept_colors",
    "concordance_canvas",
    "ecosystem_plot_api",
    "figure_style",
)
FIGURE_TEXT_SOURCES = ("concordance_content",)
"""Modules that hold figure text as data and import no drawing code themselves.

A figure module imports one of these to place their strings, so the lexical rule
must read them as well; ``test_text_sources_feed_a_figure_module`` pins the link.
"""
NON_TEXT_KEYWORDS = frozenset(
    {
        "align",
        "arrowstyle",
        "boxstyle",
        "c",
        "cmap",
        "color",
        "connectionstyle",
        "edgecolor",
        "facecolor",
        "family",
        "fmt",
        "fontfamily",
        "fontstyle",
        "fontweight",
        "ha",
        "hatch",
        "horizontalalignment",
        "labelcolor",
        "linestyle",
        "loc",
        "location",
        "ls",
        "marker",
        "mode",
        "norm",
        "orientation",
        "role",
        "style",
        "transform",
        "va",
        "verticalalignment",
        "which",
    }
)
ALLOWED_DIGITS = re.compile(r"10\$\^\{")


SPELLED_COUNT = re.compile(
    rf"\b(?:{CARDINAL}|zero|both|double[sd]?|twice|single|pair of)\b", re.IGNORECASE
)
"""Spelled counts in any position, hyphenated compounds included: ``two-bin``."""
FORMAT_SPEC = re.compile(r"[<>^=+\- ]?[#0]?\d*[,_]?(?:\.\d+)?[bcdeEfFgGnosxX%]?")
FORMAT_FIELD = re.compile(r"\{[a-z_]*:([^{}]*)\}")
COLOUR_CODE = re.compile(r"#[0-9A-Fa-f]{6}")
KEY_OR_PATH = re.compile(r"[a-z][a-z0-9_]*(?:[./-][a-z0-9_]+)*")
REGEX_CALLS = frozenset(
    {"compile", "findall", "finditer", "fullmatch", "match", "search", "split", "sub"}
)


LATEX_INDEX = re.compile(r"_\d|_\{[^{}]*\}|\\mathbf\{1\}")
"""Subscript indices and the all-ones vector inside mathematics, which count nothing.

Applies only to text with a ``$`` delimiter. A superscript digit is an exponent, a
quantity, and stays under the rule.
"""


def _without_notation(text: str) -> str:
    """Drop the index and all-ones-vector notation that mathematics requires."""
    return LATEX_INDEX.sub("", text) if "$" in text else text


def _call_name(node: ast.Call) -> str:
    function = node.func
    if isinstance(function, ast.Attribute):
        return function.attr
    return function.id if isinstance(function, ast.Name) else ""


def _constants(node: ast.AST) -> list[ast.Constant]:
    return [item for item in ast.walk(node) if isinstance(item, ast.Constant)]


def _exempt(tree: ast.AST) -> set[int]:
    """Identities of string constants in a structural, non-label position."""
    exempt: set[int] = set()

    def mark(node: ast.AST | None) -> None:
        if node is not None:
            exempt.update(id(item) for item in _constants(node))

    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            mark(node.value)
        elif isinstance(node, ast.Raise):
            mark(node.exc)
        elif isinstance(node, ast.FormattedValue):
            mark(node.format_spec)
        elif isinstance(node, ast.Subscript):
            mark(node.slice)
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                mark(key)
        elif isinstance(node, ast.keyword) and node.arg in NON_TEXT_KEYWORDS:
            mark(node.value)
        elif isinstance(node, ast.Call) and _call_name(node) in REGEX_CALLS:
            for argument in node.args[:1]:
                mark(argument)
            if _call_name(node) == "sub":
                for argument in node.args[1:2]:
                    mark(argument)
    return exempt


def _structural(text: str) -> bool:
    field = FORMAT_FIELD.fullmatch(text)
    return (
        (field is not None and FORMAT_SPEC.fullmatch(field.group(1)) is not None)
        or COLOUR_CODE.fullmatch(text) is not None
        or KEY_OR_PATH.fullmatch(text) is not None
    )


def figure_text_violations(source: str) -> list[tuple[int, str]]:
    """Line and text of every string constant that spells or digits a quantity."""
    tree = ast.parse(source)
    exempt = _exempt(tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            not isinstance(node, ast.Constant)
            or not isinstance(node.value, str)
            or id(node) in exempt
            or _structural(node.value)
        ):
            continue
        text = node.value
        if (
            re.search(r"\d", ALLOWED_DIGITS.sub("", _without_notation(text)))
            or number_form_glyph(text) is not None
            or quantity_hits(text)
            or SPELLED_COUNT.search(text) is not None
        ):
            hits.append((node.lineno, text))
    return hits


def figure_modules() -> list[Path]:
    """Modules of ``src/synthesis`` that draw with matplotlib or its shared style."""
    found: list[Path] = []
    for path in sorted(SOURCE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [("." * node.level) + node.module]
            if path.stem in FIGURE_TEXT_SOURCES or any(
                module.split(".")[0] == "matplotlib"
                or module.lstrip(".") in RELATIVE_FIGURE_IMPORTS
                or module in FIGURE_IMPORTS
                for module in modules
            ):
                found.append(path)
                break
    return found


def test_figure_modules_are_discovered() -> None:
    names = {path.name for path in figure_modules()}
    assert {"ecosystem_figures.py", "paper_figures.py", "figure_style.py"} <= names
    assert len(names) >= 15


FIGURE_MODULES = figure_modules()


@pytest.mark.parametrize("stem", FIGURE_TEXT_SOURCES)
def test_text_sources_feed_a_figure_module(stem: str) -> None:
    importers = [
        path.name
        for path in FIGURE_MODULES
        if path.stem != stem
        and re.search(
            rf"^from \.{stem} import", path.read_text(encoding="utf-8"), re.MULTILINE
        )
    ]
    assert importers, f"{stem} is listed as figure text but no figure module uses it"


@pytest.mark.parametrize(
    "path", FIGURE_MODULES, ids=[path.name for path in FIGURE_MODULES]
)
def test_figure_text_has_no_handwritten_quantity(path: Path) -> None:
    hits = figure_text_violations(path.read_text(encoding="utf-8"))
    assert hits == [], f"{path.name}: derive these quantities from data: {hits}"


@pytest.mark.parametrize(
    "source",
    [
        'figure.supxlabel(f"N=2; {n} replicates")',
        'format_axis(ax, "A  Title", "Census 1", "y")',
        'ax.set_xticks([0.0, 1.0], ["Outcome 0", "Outcome 1"])',
        'ax.plot(x, y, label="bin 0")',
        'figure_title(fig, "t", note="−1 inverted, +1 authored")',
        'ax.text(0.5, 0.5, "{} of 3".format(n))',
        'ax.set(xlabel="Weight (0 = none)")',
        'ax.annotate("peak 2", (0, 0))',
        'fig.suptitle("Run " + "1")',
        'ax.text(0.5, 0.5, "probability ½")',
        'figure_title(fig, "t", note="both models assign one half")',
        'ax.set_ylabel("per time²")',
        'ax.set_title("Half-width of the band")',
        'print("run 1")',
        'ax.text(0, 0, "D1  Foragers")',
        'ax.set_title("A  Two initial laws")',
        'ax.set_title("F  Approximate two-bin generator")',
        'ax.set_title("Type-one frequency")',
        'figure_title(fig, "t", note="The two order protocols share axes")',
        'ax.set_title("The channel acts on both laws")',
        'ax.set_xlabel("Probability of zero count")',
        'ax.set_title("Resource at generation one")',
        'ax.text(0, 0, "A pair of readings, doubled")',
        'ax.text(0, 0, r"$x=2$")',
        'ax.text(0, 0, r"$M^2$")',
        'ax.text(0, 0, r"$(8,12,6,1)/27$")',
        'ax.text(0, 0, "Outcome_1")  # not math, so no index exemption',
    ],
)
def test_scanner_rejects_handwritten_numerals(source: str) -> None:
    assert figure_text_violations(source)


@pytest.mark.parametrize(
    "source",
    [
        'figure.supxlabel(f"N={population}; {n} replicates")',
        'format_axis(ax, "A  Title", f"Census {first}", "y")',
        'ax.set_xticks([0.0, 1.0], [f"Outcome {k}" for k in range(2)])',
        'ax.plot(x, y, color="#202020", marker="o")',
        'ax.errorbar(x, y, fmt="o", color="C0", label="Mean")',
        'figure.supxlabel(f"above the dotted 10$^{{{exponent}}}$ line")',
        'ax.set_title(title, fontsize=10.5, loc="left")',
        'raise ValueError("needs 2 arms")',
        'axis.xaxis.set_major_formatter("{x:.0%}")',
        'label = f"{probability:.1%}"',
        'ax.add_patch(Box(boxstyle="round,pad=0.01", edgecolor="#B8B8B8"))',
        'text = re.sub(r"\\\\(a)(b)", r"\\\\\\1{\\2}", tex)',
        'levels = ("fine", "level1", "level2")',
        'save(fig, "figures/rg-filtering-budget")',
        'def f():\n    """Panel 1 of 2."""\n    return 3',
        'ax.set_title("Initial laws; dots mark starts")',
        'ax.set_title("Approximate coarse generator")',
        'ax.set_title(f"{label} frequency")',
        'ax.set_title("Observed state–observation pairs")',
        'ax.set_title("Stoneware and phone")',
        'ax.text(0, 0, r"$M_{e_1}n_0$")',
        'ax.text(0, 0, r"$\\log(\\mathbf{1}^{\\mathsf{T}}n_T)$")',
        'ax.text(0, 0, f"$M^{{{lag}}}$")',
    ],
)
def test_scanner_accepts_derived_labels_and_non_text_arguments(source: str) -> None:
    assert figure_text_violations(source) == []
