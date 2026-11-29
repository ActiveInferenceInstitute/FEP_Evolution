"""Exact rational analytic witnesses whose inputs and results the prose quotes.

Each witness declares its inputs once, derives every quoted result by exact
arithmetic, and raises when a direction the prose asserts fails to hold. The
manuscript draws every number from ``witness_values`` rather than retyping it.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import comb, factorial, prod
from typing import Final

from .lineage_witnesses import lineage_values
from .manuscript import ManuscriptValue

SOURCE: Final = "src/synthesis/analytic_witnesses.py"

# Pooled histories: expected descendant value of each label under each history.
HISTORY_VALUES: Final = {
    "wet": (Fraction(8), Fraction(4)),
    "dry": (Fraction(1), Fraction(3)),
}
HISTORY_WEIGHT: Final = Fraction(1, 2)
WET_RESCALE: Final = Fraction(1, 3)
ANCESTRAL_SHARE: Final = Fraction(1, 2)

# Linked loci: expected output of each haplotype (focal locus first).
HAPLOTYPE_OUTPUT: Final = {"AB": 4, "Ab": 1, "aB": 2, "ab": 2}
COUPLED: Final = {"AB": Fraction(1, 2), "ab": Fraction(1, 2)}
REPULSED: Final = {"Ab": Fraction(1, 2), "aB": Fraction(1, 2)}
RECOMBINATION: Final = Fraction(1, 2)

# Neutral Wright-Fisher census for the coarse fixation witness.
FIXATION_CENSUS: Final = 3

# Neutral two-offspring census: one focal copy among the offspring slots is mixed.
NEUTRAL_CENSUS: Final = 2
NEUTRAL_MIXED_COPIES: Final = 1

# Breeder counterexample: breeding value and environmental deviation are
# independent, each equiprobable on this support, and fitness is linear in the
# deviation.
DEVIATION_SUPPORT: Final = (Fraction(-1), Fraction(1))
FITNESS_SLOPE: Final = Fraction(1, 2)

# Growth criterion: a variable and a constant multiplier across equiprobable
# environments.
VARIABLE_MULTIPLIERS: Final = (Fraction(1, 4), Fraction(4))
CONSTANT_MULTIPLIER: Final = Fraction(3, 2)

# Nonlinear update of a focal frequency: reproductive weights of the focal and
# the other type, the census and the initial focal frequency.
FOCAL_WEIGHT: Final = Fraction(2)
OTHER_WEIGHT: Final = Fraction(1)
MEAN_CENSUS: Final = 2
INITIAL_FREQUENCY: Final = Fraction(1, 2)

# Three haploid reproduction rules over this many parents and offspring slots.
RULE_PARENTS: Final = 4
CHOSEN_PARENTS: Final = 2
PAIR_OFFSPRING: Final = 2
RULE_NAMES: Final = ("one each", "independent", "chosen pair")
FAMILY_SLOTS: Final = (("pair", 2), ("triple", 3))

# Random offspring output: the first lineage draws one of these equiprobable
# outputs and the second always produces the fixed output.
FIRST_LINEAGE_OUTPUTS: Final = (Fraction(1), Fraction(3))
SECOND_LINEAGE_OUTPUT: Final = Fraction(1)


def _text(value: Fraction) -> str:
    return str(value)


@dataclass(frozen=True, slots=True)
class PooledHistories:
    selected_share: dict[str, Fraction]
    cohort_mean: Fraction
    pooled: Fraction
    wet_value_share: Fraction
    rescaled_wet_share: Fraction
    rescaled_cohort_mean: Fraction


def pooled_histories() -> PooledHistories:
    """Average of within-history shares versus the pooled share of the label."""
    if sum(HISTORY_WEIGHT for _ in HISTORY_VALUES) != 1:
        raise ValueError("History weights must sum to one")
    share = {
        name: first / (first + second)
        for name, (first, second) in HISTORY_VALUES.items()
    }
    totals = {name: sum(values, Fraction(0)) for name, values in HISTORY_VALUES.items()}
    cohort_mean = sum(
        (HISTORY_WEIGHT * share[name] for name in HISTORY_VALUES), Fraction(0)
    )
    pooled = sum(
        (HISTORY_WEIGHT * HISTORY_VALUES[name][0] for name in HISTORY_VALUES),
        Fraction(0),
    ) / sum((HISTORY_WEIGHT * totals[name] for name in HISTORY_VALUES), Fraction(0))
    wet_value_share = (
        HISTORY_WEIGHT
        * totals["wet"]
        / sum((HISTORY_WEIGHT * totals[name] for name in HISTORY_VALUES), Fraction(0))
    )
    rescaled_totals = {**totals, "wet": totals["wet"] * WET_RESCALE}
    rescaled_wet_share = (
        HISTORY_WEIGHT
        * rescaled_totals["wet"]
        / sum(
            (HISTORY_WEIGHT * rescaled_totals[name] for name in HISTORY_VALUES),
            Fraction(0),
        )
    )
    rescaled_cohort_mean = cohort_mean  # within-history shares are scale free
    if not cohort_mean < ANCESTRAL_SHARE < pooled:
        raise ValueError("The witness must place the ancestral share between the means")
    wet_first = HISTORY_VALUES["wet"][0] * WET_RESCALE
    if wet_first / rescaled_totals["wet"] != share["wet"]:
        raise ValueError("Rescaling must preserve the selected odds within a history")
    return PooledHistories(
        share,
        cohort_mean,
        pooled,
        wet_value_share,
        rescaled_wet_share,
        rescaled_cohort_mean,
    )


@dataclass(frozen=True, slots=True)
class LinkedLoci:
    selected_first: dict[str, Fraction]
    selected_after_recombination: dict[str, Fraction]
    marginal: Fraction


def _focal_after_selection(frequencies: dict[str, Fraction]) -> Fraction:
    mean = sum(
        (
            frequencies.get(name, Fraction(0)) * HAPLOTYPE_OUTPUT[name]
            for name in HAPLOTYPE_OUTPUT
        ),
        Fraction(0),
    )
    focal = sum(
        (
            frequencies.get(name, Fraction(0)) * HAPLOTYPE_OUTPUT[name]
            for name in HAPLOTYPE_OUTPUT
            if name[0] == "A"
        ),
        Fraction(0),
    )
    return focal / mean


def _recombine(frequencies: dict[str, Fraction]) -> dict[str, Fraction]:
    full = {name: frequencies.get(name, Fraction(0)) for name in HAPLOTYPE_OUTPUT}
    pa = full["AB"] + full["Ab"]
    pb = full["AB"] + full["aB"]
    disequilibrium = full["AB"] * full["ab"] - full["Ab"] * full["aB"]
    kept = (1 - RECOMBINATION) * disequilibrium
    return {
        "AB": pa * pb + kept,
        "Ab": pa * (1 - pb) - kept,
        "aB": (1 - pa) * pb - kept,
        "ab": (1 - pa) * (1 - pb) + kept,
    }


def linked_loci() -> LinkedLoci:
    """Selection before or after recombination at matched marginal frequencies."""
    for population in (COUPLED, REPULSED):
        if sum(population.values(), Fraction(0)) != 1:
            raise ValueError("Haplotype frequencies must sum to one")
    marginals = {
        (
            sum((v for k, v in pop.items() if k[0] == "A"), Fraction(0)),
            sum((v for k, v in pop.items() if k[1] == "B"), Fraction(0)),
        )
        for pop in (COUPLED, REPULSED)
    }
    if len(marginals) != 1:
        raise ValueError("The two populations must share their marginal frequencies")
    first_locus, second_locus = next(iter(marginals))
    if first_locus != second_locus or COUPLED["AB"] != COUPLED["ab"]:
        raise ValueError("The prose quotes one marginal and one coupled frequency")
    marginal = first_locus
    first = {
        "coupled": _focal_after_selection(COUPLED),
        "repulsed": _focal_after_selection(REPULSED),
    }
    after = {
        "coupled": _focal_after_selection(_recombine(COUPLED)),
        "repulsed": _focal_after_selection(_recombine(REPULSED)),
    }
    if not first["coupled"] > marginal > first["repulsed"]:
        raise ValueError("Selection must reverse the focal response across backgrounds")
    return LinkedLoci(first, after, marginal)


@dataclass(frozen=True, slots=True)
class CoarseFixation:
    census: int
    segregating: Fraction
    absorbed_by_two: Fraction
    assay: tuple[Fraction, ...]


def _binomial_row(census: int, copies: int) -> tuple[Fraction, ...]:
    p = Fraction(copies, census)
    return tuple(
        comb(census, n) * p**n * (1 - p) ** (census - n) for n in range(census + 1)
    )


def coarse_fixation(census: int = FIXATION_CENSUS) -> CoarseFixation:
    """Lumped segregating/absorbed chain for a neutral census, with its assay."""
    if census < 3:
        raise ValueError("The census must have at least two interior counts")
    interior = range(1, census)
    rows = {copies: _binomial_row(census, copies) for copies in range(census + 1)}
    segregating = {
        c: sum((rows[c][n] for n in interior), Fraction(0)) for c in interior
    }
    if len(set(segregating.values())) != 1:
        raise ValueError("The segregating block is not strongly lumpable")
    absorbed = {
        c: (1 - segregating[c])
        + sum((rows[c][n] * (1 - segregating[n]) for n in interior), Fraction(0))
        for c in interior
    }
    if len(set(absorbed.values())) != 1:
        raise ValueError("Coarse absorption must not depend on the interior start")
    assay = tuple(
        sum(
            (rows[c][n] * Fraction(n, census) ** census for n in range(census + 1)),
            Fraction(0),
        )
        for c in interior
    )
    if len(set(assay)) != len(assay):
        raise ValueError("The terminal assay must distinguish the interior starts")
    return CoarseFixation(
        census, next(iter(segregating.values())), next(iter(absorbed.values())), assay
    )


@dataclass(frozen=True, slots=True)
class NeutralCensus:
    offspring: int
    exit_each: Fraction
    continuing: Fraction


def neutral_census() -> NeutralCensus:
    """Neutral count law from a mixed census with independent offspring draws."""
    row = _binomial_row(NEUTRAL_CENSUS, NEUTRAL_MIXED_COPIES)
    if row[0] != row[-1]:
        raise ValueError("A neutral mixed census must exit symmetrically")
    if sum(row, Fraction(0)) != 1:
        raise ValueError("The count law must sum to one")
    return NeutralCensus(NEUTRAL_CENSUS, row[0], 1 - row[0] - row[-1])


@dataclass(frozen=True, slots=True)
class SelectionCounterexample:
    differential: Fraction
    phenotypic_variance: Fraction
    gradient: Fraction
    breeding_variance: Fraction
    actual_covariance: Fraction
    residual_covariance: Fraction
    breeder_prediction: Fraction


def selection_counterexample() -> SelectionCounterexample:
    """Exact breeder prediction against actual selection on a breeding value."""
    points = list(product(DEVIATION_SUPPORT, repeat=2))
    weight = Fraction(1, len(points))

    def mean(values: list[Fraction]) -> Fraction:
        return sum((weight * value for value in values), Fraction(0))

    breeding = [g for g, _ in points]
    phenotype = [g + e for g, e in points]
    fitness = [1 + FITNESS_SLOPE * e for _, e in points]
    if mean(fitness) != 1 or mean(phenotype) != 0 or mean(breeding) != 0:
        raise ValueError("Fitness must have mean one and the traits must be centered")

    def covariance(left: list[Fraction], right: list[Fraction]) -> Fraction:
        return mean([a * b for a, b in zip(left, right, strict=True)]) - mean(
            left
        ) * mean(right)

    differential = covariance(fitness, phenotype)
    variance = covariance(phenotype, phenotype)
    gradient = differential / variance
    genetic = covariance(breeding, phenotype)
    slope = genetic / variance
    residual = [g - slope * z for g, z in zip(breeding, phenotype, strict=True)]
    actual = covariance(fitness, breeding)
    residual_covariance = covariance(fitness, residual)
    breeder = genetic * gradient
    if breeder + residual_covariance != actual:
        raise ValueError("The residual must close the breeder prediction exactly")
    if not (breeder > 0 > residual_covariance and actual == 0):
        raise ValueError("The residual must cancel a positive breeder prediction")
    return SelectionCounterexample(
        differential,
        variance,
        gradient,
        covariance(breeding, breeding),
        actual,
        residual_covariance,
        breeder,
    )


def _integer_root(value: int, degree: int) -> int:
    low, high = 0, value + 1
    while low < high:
        middle = (low + high) // 2
        if middle**degree < value:
            low = middle + 1
        else:
            high = middle
    return low


def _exact_geometric_mean(values: tuple[Fraction, ...]) -> Fraction:
    product_value = Fraction(1)
    for value in values:
        product_value *= value
    degree = len(values)
    root = Fraction(
        _integer_root(product_value.numerator, degree),
        _integer_root(product_value.denominator, degree),
    )
    if root**degree != product_value:
        raise ValueError("The geometric mean is not rational for these multipliers")
    return root


@dataclass(frozen=True, slots=True)
class GrowthRanking:
    arithmetic_variable: Fraction
    geometric_variable: Fraction
    geometric_constant: Fraction


def growth_ranking() -> GrowthRanking:
    """Arithmetic and geometric means rank a variable and a constant strategy."""
    arithmetic = sum(VARIABLE_MULTIPLIERS, Fraction(0)) / len(VARIABLE_MULTIPLIERS)
    geometric = _exact_geometric_mean(VARIABLE_MULTIPLIERS)
    if not arithmetic > CONSTANT_MULTIPLIER > geometric:
        raise ValueError("The two means must rank the strategies oppositely")
    return GrowthRanking(arithmetic, geometric, CONSTANT_MULTIPLIER)


def focal_update(frequency: Fraction) -> Fraction:
    """Focal frequency after reproduction with the declared weights."""
    focal = FOCAL_WEIGHT * frequency
    return focal / (focal + OTHER_WEIGHT * (1 - frequency))


@dataclass(frozen=True, slots=True)
class FiniteMean:
    count_law: tuple[Fraction, ...]
    mean_frequency: Fraction
    mean_of_update: Fraction
    update_of_mean: Fraction


def finite_mean() -> FiniteMean:
    """Averaging the nonlinear update differs from updating the average."""
    chance = focal_update(INITIAL_FREQUENCY)
    law = tuple(
        comb(MEAN_CENSUS, k) * chance**k * (1 - chance) ** (MEAN_CENSUS - k)
        for k in range(MEAN_CENSUS + 1)
    )
    frequencies = tuple(Fraction(k, MEAN_CENSUS) for k in range(MEAN_CENSUS + 1))
    mean_frequency = sum(
        (p * x for p, x in zip(law, frequencies, strict=True)), Fraction(0)
    )
    mean_of_update = sum(
        (p * focal_update(x) for p, x in zip(law, frequencies, strict=True)),
        Fraction(0),
    )
    update_of_mean = focal_update(mean_frequency)
    if mean_of_update == update_of_mean:
        raise ValueError("The example must separate the two orders of averaging")
    return FiniteMean(law, mean_frequency, mean_of_update, update_of_mean)


@dataclass(frozen=True, slots=True)
class HaploidRules:
    pair: tuple[Fraction, ...]


def _family_laws() -> tuple[dict[tuple[int, ...], Fraction], ...]:
    slots = RULE_PARENTS
    if CHOSEN_PARENTS * PAIR_OFFSPRING != slots:
        raise ValueError("The chosen parents must fill every offspring slot")
    every = {(1,) * RULE_PARENTS: Fraction(1)}
    draws = Fraction(RULE_PARENTS) ** slots
    independent = {
        family: Fraction(factorial(slots) // prod(factorial(k) for k in family)) / draws
        for family in product(range(slots + 1), repeat=RULE_PARENTS)
        if sum(family) == slots
    }
    chosen = list(combinations(range(RULE_PARENTS), CHOSEN_PARENTS))
    pair = {
        tuple(
            PAIR_OFFSPRING if i in group else 0 for i in range(RULE_PARENTS)
        ): Fraction(1, len(chosen))
        for group in chosen
    }
    return every, independent, pair


def _falling(value: int, depth: int) -> int:
    return prod(value - offset for offset in range(depth))


def haploid_rules() -> HaploidRules:
    """Same-parent probability of two slots under three reproduction rules."""
    chances: list[Fraction] = []
    pair_slots = dict(FAMILY_SLOTS)["pair"]
    for law in _family_laws():
        if sum(law.values(), Fraction(0)) != 1:
            raise ValueError("A family law must sum to one")
        for parent in range(RULE_PARENTS):
            if sum((p * f[parent] for f, p in law.items()), Fraction(0)) != 1:
                raise ValueError("Every rule must give each parent one expected child")
        chances.append(
            sum(
                (
                    p * sum(_falling(size, pair_slots) for size in f)
                    for f, p in law.items()
                ),
                Fraction(0),
            )
            / _falling(RULE_PARENTS, pair_slots)
        )
    if len(chances) != len(RULE_NAMES):
        raise ValueError("Every named reproduction rule needs one computed probability")
    if not chances[0] < chances[1] < chances[2]:
        raise ValueError("The rules must order the pair probability strictly")
    return HaploidRules(tuple(chances))


@dataclass(frozen=True, slots=True)
class LineageShare:
    realized: Fraction
    normalized: Fraction


def lineage_share() -> LineageShare:
    """Expected realized share against the share of mean offspring outputs."""
    realized = sum(
        (o / (o + SECOND_LINEAGE_OUTPUT) for o in FIRST_LINEAGE_OUTPUTS), Fraction(0)
    ) / len(FIRST_LINEAGE_OUTPUTS)
    mean_output = sum(FIRST_LINEAGE_OUTPUTS, Fraction(0)) / len(FIRST_LINEAGE_OUTPUTS)
    normalized = mean_output / (mean_output + SECOND_LINEAGE_OUTPUT)
    if realized == normalized:
        raise ValueError("The two sharing rules must give different predictions")
    return LineageShare(realized, normalized)


def witness_values() -> tuple[ManuscriptValue, ...]:
    pooled = pooled_histories()
    linked = linked_loci()
    coarse = coarse_fixation()
    neutral = neutral_census()
    breeder = selection_counterexample()
    # The displayed equations read these witnesses; compute them here so a broken
    # ranking or averaging order stops the build before any value is registered.
    _ = growth_ranking()
    _ = finite_mean()
    rules = haploid_rules()
    share = lineage_share()
    values: list[tuple[str, Fraction | int, str]] = [
        ("history.wet_first", HISTORY_VALUES["wet"][0], "HISTORY_VALUES"),
        ("history.wet_second", HISTORY_VALUES["wet"][1], "HISTORY_VALUES"),
        ("history.dry_first", HISTORY_VALUES["dry"][0], "HISTORY_VALUES"),
        ("history.dry_second", HISTORY_VALUES["dry"][1], "HISTORY_VALUES"),
        ("history.ancestral", ANCESTRAL_SHARE, "ANCESTRAL_SHARE"),
        ("history.wet_share", pooled.selected_share["wet"], "pooled_histories"),
        ("history.dry_share", pooled.selected_share["dry"], "pooled_histories"),
        ("history.cohort_mean", pooled.cohort_mean, "pooled_histories"),
        ("history.pooled", pooled.pooled, "pooled_histories"),
        ("history.wet_value_share", pooled.wet_value_share, "pooled_histories"),
        ("history.rescale", WET_RESCALE, "WET_RESCALE"),
        ("history.rescaled_wet_share", pooled.rescaled_wet_share, "pooled_histories"),
        ("linked.outputs", len(HAPLOTYPE_OUTPUT), "HAPLOTYPE_OUTPUT"),
        ("linked.output_AB", HAPLOTYPE_OUTPUT["AB"], "HAPLOTYPE_OUTPUT"),
        ("linked.output_Ab", HAPLOTYPE_OUTPUT["Ab"], "HAPLOTYPE_OUTPUT"),
        ("linked.output_aB", HAPLOTYPE_OUTPUT["aB"], "HAPLOTYPE_OUTPUT"),
        ("linked.output_ab", HAPLOTYPE_OUTPUT["ab"], "HAPLOTYPE_OUTPUT"),
        ("linked.coupled_frequency", COUPLED["AB"], "COUPLED"),
        ("linked.repulsed_frequency", REPULSED["Ab"], "REPULSED"),
        ("linked.marginal", linked.marginal, "linked_loci"),
        ("linked.recombination", RECOMBINATION, "RECOMBINATION"),
        ("linked.coupled_selected", linked.selected_first["coupled"], "linked_loci"),
        ("linked.repulsed_selected", linked.selected_first["repulsed"], "linked_loci"),
        (
            "linked.coupled_recombined",
            linked.selected_after_recombination["coupled"],
            "linked_loci",
        ),
        (
            "linked.repulsed_recombined",
            linked.selected_after_recombination["repulsed"],
            "linked_loci",
        ),
        ("wf.coarse.census", coarse.census, "FIXATION_CENSUS"),
        ("wf.coarse.segregating", coarse.segregating, "coarse_fixation"),
        ("wf.coarse.absorbed_by_two", coarse.absorbed_by_two, "coarse_fixation"),
        ("wf.coarse.assay_first", coarse.assay[0], "coarse_fixation"),
        ("wf.coarse.assay_second", coarse.assay[1], "coarse_fixation"),
        ("neutral.offspring", neutral.offspring, "NEUTRAL_CENSUS"),
        ("neutral.exit_each", neutral.exit_each, "neutral_census"),
        ("neutral.continuing", neutral.continuing, "neutral_census"),
        ("selection.support_low", DEVIATION_SUPPORT[0], "DEVIATION_SUPPORT"),
        ("selection.support_high", DEVIATION_SUPPORT[1], "DEVIATION_SUPPORT"),
        ("selection.fitness_slope", FITNESS_SLOPE, "FITNESS_SLOPE"),
        ("selection.differential", breeder.differential, "selection_counterexample"),
        (
            "selection.phenotypic_variance",
            breeder.phenotypic_variance,
            "selection_counterexample",
        ),
        ("selection.gradient", breeder.gradient, "selection_counterexample"),
        (
            "selection.breeding_variance",
            breeder.breeding_variance,
            "selection_counterexample",
        ),
        (
            "selection.actual_covariance",
            breeder.actual_covariance,
            "selection_counterexample",
        ),
        (
            "selection.residual_covariance",
            breeder.residual_covariance,
            "selection_counterexample",
        ),
        (
            "selection.breeder_prediction",
            breeder.breeder_prediction,
            "selection_counterexample",
        ),
        ("growth.variable_low", VARIABLE_MULTIPLIERS[0], "VARIABLE_MULTIPLIERS"),
        ("growth.variable_high", VARIABLE_MULTIPLIERS[1], "VARIABLE_MULTIPLIERS"),
        ("growth.constant", CONSTANT_MULTIPLIER, "CONSTANT_MULTIPLIER"),
        ("finite.focal_weight", FOCAL_WEIGHT, "FOCAL_WEIGHT"),
        ("finite.other_weight", OTHER_WEIGHT, "OTHER_WEIGHT"),
        ("finite.census", MEAN_CENSUS, "MEAN_CENSUS"),
        ("finite.initial", INITIAL_FREQUENCY, "INITIAL_FREQUENCY"),
        ("haploid.parents", RULE_PARENTS, "RULE_PARENTS"),
        ("haploid.rules", len(rules.pair), "haploid_rules"),
        ("haploid.chosen", CHOSEN_PARENTS, "CHOSEN_PARENTS"),
        ("haploid.pair_offspring", PAIR_OFFSPRING, "PAIR_OFFSPRING"),
        ("haploid.triple_slots", dict(FAMILY_SLOTS)["triple"], "FAMILY_SLOTS"),
        ("haploid.one_each_pair", rules.pair[0], "haploid_rules"),
        ("haploid.independent_pair", rules.pair[1], "haploid_rules"),
        ("haploid.chosen_pair", rules.pair[2], "haploid_rules"),
        ("lineage.first_low", FIRST_LINEAGE_OUTPUTS[0], "FIRST_LINEAGE_OUTPUTS"),
        ("lineage.first_high", FIRST_LINEAGE_OUTPUTS[1], "FIRST_LINEAGE_OUTPUTS"),
        ("lineage.second", SECOND_LINEAGE_OUTPUT, "SECOND_LINEAGE_OUTPUT"),
        ("lineage.realized_share", share.realized, "lineage_share"),
        ("lineage.normalized_share", share.normalized, "lineage_share"),
    ]
    return (
        *(
            ManuscriptValue(
                "witness." + key,
                _text(Fraction(value)),
                f"{SOURCE}:{origin}",
            )
            for key, value, origin in values
        ),
        *lineage_values(),
    )
