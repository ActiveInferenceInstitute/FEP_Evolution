"""Distinct small analytical schematics; geometry never represents measured data."""

from fractions import Fraction
from math import lcm
from typing import Final

from .concept_colors import BLUE, GREEN, INK, MUTED, PAPER, RED
from .concordance_canvas import ScientificCanvas
from .concordance_content import Diagram
from .report_tables import fixation_conditioning_laws
from .rg_survival import CYCLE_LAG

# Children of each internal node of the drawn tree; a leaf has no entry.
_TREE: Final = {"tip": ("leaf", "inner"), "inner": ("leaf", "leaf")}


def _split(node: str, mass: Fraction) -> tuple[Fraction, ...]:
    """Leaf masses below a node when each branching point splits its mass evenly."""
    children = _TREE.get(node)
    if children is None:
        return (mass,)
    return tuple(
        leaf for child in children for leaf in _split(child, mass / len(children))
    )


def _chronological() -> tuple[Fraction, ...]:
    return _split("tip", Fraction(1))


def _law(masses: tuple[Fraction, ...]) -> str:
    """Mathematics text of a law written as reduced fractions."""
    return r"$(" + r",\,".join(f"{m.numerator}/{m.denominator}" for m in masses) + ")$"


def _count_law(masses: tuple[Fraction, ...]) -> str:
    """Mathematics text of a count law over a common denominator."""
    denominator = lcm(*(mass.denominator for mass in masses))
    counts = ",".join(str(int(mass * denominator)) for mass in masses)
    return f"$({counts})/{denominator}$"


def _flow(canvas: ScientificCanvas, y: float) -> None:
    canvas.arrow((0.273, y), (0.389, y), color=INK)
    canvas.arrow((0.591, y), (0.711, y), color=INK)


def _alternatives(canvas: ScientificCanvas, y: float) -> None:
    """Draw two routes from one initial law, without chaining the outcomes."""
    branch = y + 0.025
    canvas.line([0.274, 0.32], [y, y], color=INK, width=0.9)
    canvas.line(
        [0.32, 0.32, 0.690, 0.690],
        [y, branch, branch, y],
        color=INK,
        width=0.9,
    )
    canvas.arrow((0.314, y), (0.383, y), color=INK)
    canvas.arrow((0.684, y), (0.723, y), color=INK)


def _caption(
    canvas: ScientificCanvas,
    y: float,
    labels: tuple[str, str, str],
    colors: tuple[str, str, str] = (MUTED, MUTED, MUTED),
) -> None:
    for x, label, color in zip((0.18, 0.50, 0.82), labels, colors, strict=True):
        canvas.text(
            x, y - 0.026, label, size=8.8, align="center", role="diagram", color=color
        )


def _price(canvas: ScientificCanvas, y: float) -> None:
    _alternatives(canvas, y)
    tip = (0.176, y + 0.025)
    inner = (0.200, y + 0.007)
    leaves = ((0.147, y - 0.012), (0.182, y - 0.012), (0.221, y - 0.012))
    for source, target in (
        (tip, leaves[0]),
        (tip, inner),
        (inner, leaves[1]),
        (inner, leaves[2]),
    ):
        canvas.line(
            [source[0], target[0]], [source[1], target[1]], color=RED, width=0.85
        )
    for x, height in (tip, inner, *leaves):
        canvas.node(
            x, height, radius=0.006, color=RED, fill=PAPER if height > y else RED
        )
    for center, law in (
        (0.50, _law(_chronological())),
        (0.82, _law((Fraction(1, len(_chronological())),) * len(_chronological()))),
    ):
        canvas.text(
            center,
            y + 0.011,
            law,
            size=11.4,
            align="center",
            role="diagram",
            color=GREEN,
        )
    _caption(
        canvas,
        y,
        (
            "same realized tree",
            "chronological branch choice",
            "uniform descendant sampling",
        ),
        (RED, GREEN, GREEN),
    )


def _drift(canvas: ScientificCanvas, y: float) -> None:
    _alternatives(canvas, y)
    laws = [
        _count_law(conditioned) for _, conditioned, _, _ in fixation_conditioning_laws()
    ]
    for center, formula, color in zip(
        (0.18, 0.50, 0.82), laws, (GREEN, BLUE, BLUE), strict=True
    ):
        canvas.text(
            center,
            y + 0.012,
            formula,
            size=11.1,
            color=color,
            align="center",
            role="diagram",
        )
    _caption(
        canvas,
        y,
        (
            "next count from the focal copy",
            "given eventual fixation",
            "given fixation by the deadline",
        ),
        (GREEN, RED, RED),
    )


def _inheritance(canvas: ScientificCanvas, y: float) -> None:
    _flow(canvas, y)
    for dx, dy in (
        (-0.032, -0.010),
        (-0.015, 0.005),
        (0.0, -0.003),
        (0.018, 0.012),
        (0.036, 0.003),
    ):
        canvas.node(0.18 + dx, y + dy, color=RED, fill=RED, radius=0.003)
    canvas.arrow((0.143, y - 0.015), (0.219, y + 0.017), color=RED)
    canvas.line([0.766, 0.876], [y - 0.017, y - 0.017], color=GREEN, width=0.8)
    canvas.node(0.797, y - 0.001, color=GREEN, radius=0.009)
    canvas.node(0.854, y - 0.001, color=GREEN, fill=GREEN, radius=0.009)
    canvas.arrow((0.797, y + 0.016), (0.854, y + 0.016), color=GREEN)
    canvas.node(0.50, y + 0.012, color=BLUE, radius=0.012)
    for offset in (-0.035, 0.035):
        canvas.arrow((0.50, y + 0.005), (0.50 + offset, y - 0.012), color=BLUE)
        canvas.node(0.50 + offset, y - 0.014, color=BLUE, radius=0.009)
    _caption(
        canvas,
        y,
        (
            "phenotypic association",
            "genetic carrier + inheritance",
            "shift in mean breeding value",
        ),
        (RED, BLUE, GREEN),
    )


def _bayes(canvas: ScientificCanvas, y: float) -> None:
    _flow(canvas, y)
    for x, formula, color in (
        (0.18, r"$p(h)$", GREEN),
        (0.50, r"$p(h)L_o(h)$", BLUE),
        (0.82, r"$p(h)L_o(h)/Z_o$", BLUE),
    ):
        canvas.text(
            x,
            y + 0.010,
            formula,
            size=12.0,
            color=color,
            align="center",
            role="diagram",
        )
    _caption(
        canvas,
        y,
        (
            "predicted state law",
            "weight by the observed record",
            "divide by evidence to normalize",
        ),
        (GREEN, RED, BLUE),
    )


def _switching(canvas: ScientificCanvas, y: float) -> None:
    _flow(canvas, y)
    for x, formula, color in (
        (0.18, r"$n_0$", RED),
        (0.50, r"$M_{e_1}M_{e_0}n_0$", BLUE),
        (0.82, r"$\log(\mathbf{1}^{\mathsf{T}}n_2/\mathbf{1}^{\mathsf{T}}n_0)$", GREEN),
    ):
        canvas.text(
            x,
            y + 0.011,
            formula,
            size=11.3,
            color=color,
            align="center",
            role="diagram",
        )
    _caption(
        canvas,
        y,
        (
            "starting phenotypes",
            "environments in sequence",
            "log growth for this history",
        ),
        (RED, RED, GREEN),
    )


def _learning(canvas: ScientificCanvas, y: float) -> None:
    _flow(canvas, y)
    for index in range(5):
        canvas.box(
            0.123 + index * 0.024,
            y - 0.014,
            0.018,
            0.028,
            color=RED,
            fill=RED if index % 2 else PAPER,
            rounding=0.001,
        )
    for x in (0.463, 0.537):
        for dy in (-0.014, 0.014):
            canvas.node(x, y + dy, color=BLUE, radius=0.007)
    for first, last in ((-0.014, 0.014), (0.014, -0.014), (0.014, 0.014)):
        canvas.line([0.470, 0.530], [y + first, y + last], color=BLUE, width=1.1)
    # Posterior over phases: mass concentrates on the phase the record favors.
    canvas.line([0.762, 0.882], [y - 0.017, y - 0.017], color=BLUE, width=0.8)
    for index, mass in enumerate((0.25, 0.9, 0.45, 0.15)):
        canvas.box(
            0.772 + index * 0.027,
            y - 0.017,
            0.018,
            0.036 * mass,
            color=BLUE,
            fill=BLUE if mass > 0.8 else PAPER,
            rounding=0.001,
        )
    _caption(
        canvas,
        y,
        (
            "generated observations",
            "precision + contacts",
            "filtered phase posterior",
        ),
        (RED, BLUE, BLUE),
    )


def _moran(canvas: ScientificCanvas, y: float) -> None:
    _alternatives(canvas, y)
    for center, formula, color in (
        (0.18, r"$C_{\mathrm{RG}}p_0=\mathbf{e}_0$", GREEN),
        (0.50, rf"$C_{{\mathrm{{RG}}}}M^{{{CYCLE_LAG}}}L_{{\mathrm{{RG}}}}$", GREEN),
        (0.82, rf"$(C_{{\mathrm{{RG}}}}ML_{{\mathrm{{RG}}}})^{{{CYCLE_LAG}}}$", BLUE),
    ):
        canvas.text(
            center,
            y + 0.012,
            formula,
            size=10.3,
            color=color,
            align="center",
            role="diagram",
        )
    _caption(
        canvas,
        y,
        (
            "same initial bin",
            "cycle, lift at the lag",
            "lift at every census",
        ),
        (GREEN, GREEN, BLUE),
    )


def _ecology(canvas: ScientificCanvas, y: float) -> None:
    _flow(canvas, y)
    for center, formula, color in (
        (0.18, r"$(R_0,n_0)$", GREEN),
        (0.50, r"$(\tau,\,J_{\mathrm{exit}})$", RED),
        (0.82, r"$(O_{t,1},\,O_{t,2})\mid X_t$", RED),
    ):
        canvas.text(
            center,
            y + 0.012,
            formula,
            size=11.0,
            color=color,
            align="center",
            role="diagram",
        )
    _caption(
        canvas,
        y,
        (
            "start from a mixed census",
            "time and cause of first exit",
            "reads at the same census",
        ),
        (GREEN, RED, RED),
    )


def _operator(canvas: ScientificCanvas, y: float) -> None:
    canvas.arrow((0.273, y), (0.389, y), color=INK)
    canvas.line([0.664, 0.664], [y - 0.021, y + 0.022], dotted=True)
    canvas.text(
        0.18,
        y + 0.010,
        r"$p\longmapsto Kp$",
        size=11.8,
        color=GREEN,
        align="center",
        role="diagram",
    )
    canvas.text(
        0.50,
        y + 0.010,
        r"$\mathrm{diag}(p)\longmapsto\mathrm{diag}(Kp)$",
        size=11.4,
        color=BLUE,
        align="center",
        role="diagram",
    )

    # Probability tables of the manuscript's explicitly prepared order witness.
    for x, order, cells in (
        (0.716, "Z → X", (0.5, 0.5, 0, 0)),
        (0.842, "X → Z", (0.25,) * 4),
    ):
        for index, mass in enumerate(cells):
            row, column = divmod(index, 2)
            fill = INK if mass == 0.5 else "#AEAEAE" if mass else PAPER
            canvas.box(
                x + column * 0.021,
                y + 0.002 - row * 0.015,
                0.021,
                0.015,
                color=INK,
                fill=fill,
                rounding=0,
                linewidth=0.5,
            )
        canvas.text(x + 0.050, y + 0.009, order, size=8.9, color=RED, role="diagram")
    _caption(
        canvas,
        y,
        (
            "classical state channel",
            "same transport on diagonal states",
            "separate joint laws by order",
        ),
        (GREEN, BLUE, RED),
    )


def draw_domain(canvas: ScientificCanvas, kind: Diagram, y: float) -> None:
    """Dispatch nine actual distinct diagrams; unknown domains cannot silently fall back."""
    diagrams = {
        "price": _price,
        "drift": _drift,
        "inheritance": _inheritance,
        "bayes": _bayes,
        "switching": _switching,
        "learning": _learning,
        "moran": _moran,
        "ecology": _ecology,
        "operator": _operator,
    }
    diagrams[kind](canvas, y)
