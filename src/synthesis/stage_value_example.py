"""Exact two-stage reproductive-value example under two continuation environments."""

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

from .number_format import tex_fraction

STAGES = ("juvenile", "adult")

Projection = tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]

REFERENCE_PROJECTION: Projection = (
    (Fraction(0), Fraction(1)),
    (Fraction(1, 2), Fraction(1, 2)),
)
CONTINUATION_PROJECTION: Projection = (
    (Fraction(0), Fraction(3, 16)),
    (Fraction(1), Fraction(1, 2)),
)


@dataclass(frozen=True)
class StageEnvironment:
    """A two-stage projection with source stages in columns and its exact value law."""

    label: str
    projection: Projection
    growth: Fraction
    value: tuple[Fraction, Fraction]
    relative: tuple[Fraction, Fraction]

    @property
    def ratio(self) -> Fraction:
        """Adult reproductive value divided by juvenile reproductive value."""
        return self.value[1] / self.value[0]

    @property
    def ranking(self) -> tuple[str, str]:
        """Stages ordered from highest to lowest reproductive value."""
        if self.value[0] == self.value[1]:
            raise ValueError("Stage values tie, so the ranking is undefined")
        return STAGES if self.value[0] > self.value[1] else (STAGES[1], STAGES[0])


def _rational_sqrt(value: Fraction) -> Fraction:
    root = Fraction(isqrt(value.numerator), isqrt(value.denominator))
    if root * root != value:
        raise ValueError("Growth factor is not rational for this projection")
    return root


def solve_environment(label: str, projection: Projection) -> StageEnvironment:
    """Solve the exact growth factor and left Perron vector of a 2-by-2 projection."""
    (a, f), (s, p) = projection
    if min(a, f, s, p) < 0:
        raise ValueError("A projection must be nonnegative")
    squared = (
        a * a + f * s,
        a * f + f * p,
        s * a + p * s,
        s * f + p * p,
    )
    if min(squared) <= 0:
        raise ValueError("The projection must be primitive")
    growth = (a + p + _rational_sqrt((a - p) ** 2 + 4 * f * s)) / 2
    # The first column of v^T (L - growth I) = 0 fixes the value ratio exactly.
    value = (s, growth - a)
    total = value[0] + value[1]
    return StageEnvironment(
        label, projection, growth, value, (value[0] / total, value[1] / total)
    )


def environments() -> tuple[StageEnvironment, StageEnvironment]:
    """The reference environment and a continuation environment that reverses rank."""
    reference = solve_environment("Reference", REFERENCE_PROJECTION)
    continuation = solve_environment("Continuation", CONTINUATION_PROJECTION)
    if reference.ranking == continuation.ranking:
        raise ValueError("The continuation environment must reverse the stage ranking")
    return reference, continuation


def _bare(value: Fraction) -> str:
    return tex_fraction(value).strip("$")


def _projection_tex(projection: Projection) -> str:
    rows = r"\\".join(" & ".join(_bare(cell) for cell in row) for row in projection)
    return r"$\begin{pmatrix}" + rows + r"\end{pmatrix}$"


def stage_value_table() -> str:
    """Tabulate projection, growth factor, relative values and ranking per environment."""
    rows = [
        "| Environment | Projection | Growth | Juvenile | Adult | Ranking |",
        "|:-----------|:---------------------|-------:|--------:|--------:|:-------------|",
    ]
    for env in environments():
        rows.append(
            " | ".join(
                (
                    f"| {env.label}",
                    _projection_tex(env.projection),
                    tex_fraction(env.growth),
                    tex_fraction(env.relative[0]),
                    tex_fraction(env.relative[1]),
                    " above ".join(env.ranking) + " |",
                )
            )
        )
    return "\n".join(rows)
