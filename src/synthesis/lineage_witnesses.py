"""Exact two-stage value and lineage-tree witnesses whose inputs the prose quotes.

Each witness declares its design values once, derives every quoted result by exact
arithmetic and raises when a direction the prose asserts fails to hold. The
manuscript draws every quoted value from ``lineage_values`` rather than retyping it.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import log
from typing import Final

from .manuscript import ManuscriptValue

SOURCE: Final = "src/synthesis/lineage_witnesses.py"

# Two-stage projection: destination stage (newborn, adult) by source stage columns.
PROJECTION: Final = (
    (Fraction(1), Fraction(4)),
    (Fraction(1, 2), Fraction(0)),
)
STAGE_VALUE: Final = (Fraction(1), Fraction(2))
# Expected (newborns, adults) after one interval of an action on a newborn.
FIRST_ACTION: Final = (Fraction(2), Fraction(0))
SECOND_ACTION: Final = (Fraction(1), Fraction(3, 4))
# Headcounts of the first label (a newborn) and the second label (an adult).
LABEL_START: Final = (Fraction(1), Fraction(1))


@dataclass(frozen=True, slots=True)
class StageWitness:
    growth: Fraction
    first_count: Fraction
    first_value: Fraction
    second_count: Fraction
    second_value: Fraction
    initial_fraction: Fraction
    next_first: Fraction
    next_second: Fraction
    projected_fraction: Fraction
    value_share: Fraction


def _value(outcome: tuple[Fraction, Fraction]) -> Fraction:
    return outcome[0] * STAGE_VALUE[0] + outcome[1] * STAGE_VALUE[1]


def stage_witness() -> StageWitness:
    """Value growth, an action ranking reversal and a passive label composition."""
    pushed = tuple(
        sum((STAGE_VALUE[row] * PROJECTION[row][col] for row in range(2)), Fraction(0))
        for col in range(2)
    )
    growth = pushed[0] / STAGE_VALUE[0]
    if pushed[1] != growth * STAGE_VALUE[1]:
        raise ValueError(
            "The stage values must be a left eigenvector of the projection"
        )
    first_count, second_count = sum(FIRST_ACTION), sum(SECOND_ACTION)
    first_value, second_value = _value(FIRST_ACTION), _value(SECOND_ACTION)
    if not (first_count > second_count and first_value < second_value):
        raise ValueError("The actions must rank oppositely by count and by value")
    next_first = LABEL_START[0] * (PROJECTION[0][0] + PROJECTION[1][0])
    next_second = LABEL_START[1] * (PROJECTION[0][1] + PROJECTION[1][1])
    initial_fraction = LABEL_START[0] / sum(LABEL_START)
    projected_fraction = next_first / (next_first + next_second)
    if not projected_fraction < initial_fraction:
        raise ValueError("The passive projection must lower the first-label fraction")
    before = LABEL_START[0] * STAGE_VALUE[0]
    share_before = before / (before + LABEL_START[1] * STAGE_VALUE[1])
    after = LABEL_START[0] * (
        STAGE_VALUE[0] * PROJECTION[0][0] + STAGE_VALUE[1] * PROJECTION[1][0]
    )
    rest = LABEL_START[1] * (
        STAGE_VALUE[0] * PROJECTION[0][1] + STAGE_VALUE[1] * PROJECTION[1][1]
    )
    share_after = after / (after + rest)
    if share_before != share_after:
        raise ValueError("Each label must keep its share of total stage value")
    return StageWitness(
        growth,
        first_count,
        first_value,
        second_count,
        second_value,
        initial_fraction,
        next_first,
        next_second,
        projected_fraction,
        share_after,
    )


# Every division yields this many daughters, each chosen with equal probability.
DAUGHTERS: Final = 2
# Path length, in divisions, that the pooled-sampling example tracks.
DEEP_DIVISIONS: Final = 2


@dataclass(frozen=True, slots=True)
class Leaf:
    alive: bool = True


@dataclass(frozen=True, slots=True)
class Division:
    daughters: tuple["Tree", ...]


type Tree = Leaf | Division

LARGER: Final = Division((Leaf(), Division((Leaf(), Leaf()))))
SMALLER: Final = Division((Leaf(), Leaf()))
TERMINATED: Final = Division((Leaf(alive=False), Division((Leaf(), Leaf()))))
HISTORIES: Final = (LARGER, SMALLER)


@dataclass(frozen=True, slots=True)
class LeafPath:
    divisions: int
    alive: bool


def leaf_paths(tree: Tree, depth: int = 0) -> tuple[LeafPath, ...]:
    """Leaves in left-to-right order with their division counts."""
    if isinstance(tree, Leaf):
        return (LeafPath(depth, tree.alive),)
    if len(tree.daughters) != DAUGHTERS:
        raise ValueError("Every division must yield the declared number of daughters")
    return tuple(
        path for daughter in tree.daughters for path in leaf_paths(daughter, depth + 1)
    )


def chronological(tree: Tree) -> tuple[Fraction, ...]:
    """Chance of reaching each leaf when every division picks a daughter evenly."""
    return tuple(Fraction(1, DAUGHTERS**path.divisions) for path in leaf_paths(tree))


def retrospective(tree: Tree) -> tuple[Fraction, ...]:
    """Chronological law reweighted by descendant number among live leaves."""
    paths = leaf_paths(tree)
    weights = tuple(
        (DAUGHTERS**path.divisions if path.alive else 0) * law
        for path, law in zip(paths, chronological(tree), strict=True)
    )
    total = sum(weights, Fraction(0))
    if total == 0:
        raise ValueError("A tree without live leaves has no retrospective law")
    return tuple(weight / total for weight in weights)


def live_leaves(tree: Tree) -> int:
    return sum(path.alive for path in leaf_paths(tree))


def _dividing_daughter(tree: Tree) -> Tree:
    if isinstance(tree, Leaf):
        raise TypeError("A leaf has no daughters")
    dividing = [d for d in tree.daughters if isinstance(d, Division)]
    if len(dividing) != 1:
        raise ValueError("Exactly one daughter of the founder must divide again")
    return dividing[0]


@dataclass(frozen=True, slots=True)
class TreeWitness:
    leaves: int
    chronological_leaves: tuple[Fraction, ...]
    retrospective_leaf: Fraction
    chronological_follow: Fraction
    retrospective_follow: Fraction
    mean_divisions: Fraction
    chronological_deep: Fraction
    retrospective_deep: Fraction
    pooled_deep: Fraction
    larger_share: Fraction
    survival: Fraction
    terminated_mass: Fraction
    conditional_leaf: Fraction
    live_leaves: int


def tree_witness() -> TreeWitness:
    """Descendant sampling of one tree, of two pooled histories and of a dead branch."""
    paths = leaf_paths(LARGER)
    chrono, retro = chronological(LARGER), retrospective(LARGER)
    if len(set(retro)) != 1:
        raise ValueError("The retrospective law of the realized tree must be uniform")
    mean_divisions = sum(
        (law * path.divisions for path, law in zip(paths, retro, strict=True)),
        Fraction(0),
    )
    divergence = sum(
        (float(r) * log(r / c) for r, c in zip(retro, chrono, strict=True)),
        0.0,
    )
    closed_form = float(mean_divisions) * log(DAUGHTERS) - log(len(paths))
    if abs(divergence - closed_form) > 1e-12:
        raise ValueError("The path divergence must equal the closed form")
    daughter = _dividing_daughter(LARGER)
    chronological_follow = Fraction(1, DAUGHTERS)
    retrospective_follow = Fraction(live_leaves(daughter), live_leaves(LARGER))
    weight = Fraction(1, len(HISTORIES))
    chronological_deep = sum(
        (
            weight * law
            for tree in HISTORIES
            for path, law in zip(leaf_paths(tree), chronological(tree), strict=True)
            if path.divisions == DEEP_DIVISIONS
        ),
        Fraction(0),
    )
    retrospective_deep = sum(
        (
            weight * law
            for tree in HISTORIES
            for path, law in zip(leaf_paths(tree), retrospective(tree), strict=True)
            if path.divisions == DEEP_DIVISIONS
        ),
        Fraction(0),
    )
    pool = sum(live_leaves(tree) for tree in HISTORIES)
    pooled_deep = Fraction(
        sum(
            1
            for tree in HISTORIES
            for path in leaf_paths(tree)
            if path.alive and path.divisions == DEEP_DIVISIONS
        ),
        pool,
    )
    if not chronological_deep < retrospective_deep < pooled_deep:
        raise ValueError("Sampling order must raise the deep-path probability stepwise")
    dead_paths = leaf_paths(TERMINATED)
    dead_chrono, dead_retro = chronological(TERMINATED), retrospective(TERMINATED)
    survival = sum(
        (law for path, law in zip(dead_paths, dead_chrono, strict=True) if path.alive),
        Fraction(0),
    )
    live = {
        (law / survival, other)
        for path, law, other in zip(dead_paths, dead_chrono, dead_retro, strict=True)
        if path.alive
    }
    if len(live) != 1 or next(iter(live))[0] != next(iter(live))[1]:
        raise ValueError("Surviving paths must agree between the sampling laws")
    if any(
        other
        for path, other in zip(dead_paths, dead_retro, strict=True)
        if not path.alive
    ):
        raise ValueError("A terminated path must carry no retrospective mass")
    return TreeWitness(
        len(paths),
        chrono,
        retro[0],
        chronological_follow,
        retrospective_follow,
        mean_divisions,
        chronological_deep,
        retrospective_deep,
        pooled_deep,
        Fraction(live_leaves(LARGER), pool),
        survival,
        1 - survival,
        next(iter(live))[0],
        live_leaves(TERMINATED),
    )


def lineage_values() -> tuple[ManuscriptValue, ...]:
    stage = stage_witness()
    tree = tree_witness()
    values: list[tuple[str, Fraction | int, str]] = [
        ("stage.newborn_value", STAGE_VALUE[0], "STAGE_VALUE"),
        ("stage.adult_value", STAGE_VALUE[1], "STAGE_VALUE"),
        ("stage.newborn_to_newborn", PROJECTION[0][0], "PROJECTION"),
        ("stage.newborn_to_adult", PROJECTION[1][0], "PROJECTION"),
        ("stage.adult_to_newborn", PROJECTION[0][1], "PROJECTION"),
        ("stage.growth", stage.growth, "stage_witness"),
        ("stage.first_newborns", FIRST_ACTION[0], "FIRST_ACTION"),
        ("stage.second_newborns", SECOND_ACTION[0], "SECOND_ACTION"),
        ("stage.second_adult_chance", SECOND_ACTION[1], "SECOND_ACTION"),
        ("stage.first_count", stage.first_count, "stage_witness"),
        ("stage.first_value", stage.first_value, "stage_witness"),
        ("stage.second_count", stage.second_count, "stage_witness"),
        ("stage.second_value", stage.second_value, "stage_witness"),
        ("stage.initial_fraction", stage.initial_fraction, "stage_witness"),
        ("stage.next_first", stage.next_first, "stage_witness"),
        ("stage.next_second", stage.next_second, "stage_witness"),
        ("stage.projected_fraction", stage.projected_fraction, "stage_witness"),
        ("stage.value_share", stage.value_share, "stage_witness"),
        ("tree.leaves", tree.leaves, "tree_witness"),
        ("tree.chronological_first", tree.chronological_leaves[0], "tree_witness"),
        ("tree.chronological_second", tree.chronological_leaves[1], "tree_witness"),
        ("tree.chronological_third", tree.chronological_leaves[2], "tree_witness"),
        ("tree.retrospective_leaf", tree.retrospective_leaf, "tree_witness"),
        ("tree.chronological_follow", tree.chronological_follow, "tree_witness"),
        ("tree.retrospective_follow", tree.retrospective_follow, "tree_witness"),
        ("tree.mean_divisions", tree.mean_divisions, "tree_witness"),
        ("tree.daughters", DAUGHTERS, "DAUGHTERS"),
        ("tree.deep_divisions", DEEP_DIVISIONS, "DEEP_DIVISIONS"),
        ("tree.chronological_deep", tree.chronological_deep, "tree_witness"),
        ("tree.retrospective_deep", tree.retrospective_deep, "tree_witness"),
        ("tree.pooled_deep", tree.pooled_deep, "tree_witness"),
        ("tree.larger_share", tree.larger_share, "tree_witness"),
        ("tree.survival", tree.survival, "tree_witness"),
        ("tree.terminated_mass", tree.terminated_mass, "tree_witness"),
        ("tree.conditional_leaf", tree.conditional_leaf, "tree_witness"),
        ("tree.live_leaves", tree.live_leaves, "tree_witness"),
    ]
    return tuple(
        ManuscriptValue("witness." + key, str(Fraction(value)), f"{SOURCE}:{origin}")
        for key, value, origin in values
    )
