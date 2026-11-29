from fractions import Fraction
from math import comb, lcm
from typing import Final

from .analysis import StudyStatistics
from .analytic_witnesses import FIXATION_CENSUS
from .experiment import Experiment
from .extensions import ExtensionStudy
from .study import TYPE_LABELS


def _interval(lower: float, upper: float, *, signed: bool = False) -> str:
    """Keep interval endpoints in one prose cell through native math repair."""
    specification = "+.5f" if signed else ".5f"
    return f"{lower:{specification}} to {upper:{specification}}"


def growth_table(result: Experiment) -> str:
    """Per-type log growth rates and endpoint frequencies for the baseline study."""
    rows = [
        "| Type | EFE log rate | Pref. log rate | Difference | Selected | Mutated |",
        "|------|---:|---:|---:|---:|---:|",
    ]
    for i, label in enumerate(TYPE_LABELS):
        rows.append(
            f"| {label} | {result.growth[i]:.6f} | {result.preference_only_growth[i]:.6f} | {result.growth[i] - result.preference_only_growth[i]:+.6f} | {result.selected[-1, i]:.6f} | {result.mutated[-1, i]:.6f} |"
        )
    return "\n".join(rows)


def controls_table(result: Experiment) -> str:
    """Algebraic residuals and diagnostics of the baseline study, one scientific format."""
    rows = ["| Numerical control | Value |", "|---|---:|"]
    rows += [
        f"| {name.replace('_', ' ')} | {value:.6e} |" for name, value in result.checks
    ]
    return "\n".join(rows)


def result_table(result: Experiment) -> str:
    """Both baseline tables for the plain-text results artifact."""
    return growth_table(result) + "\n\n" + controls_table(result)


def endpoint_interval_table(stats: StudyStatistics) -> str:
    """Endpoint mean, Monte Carlo error, bootstrap and population intervals."""
    rows = [
        "| Type | Mean endpoint | MCSE | Bootstrap CI | Pop. interval |",
        "|---|---:|---:|---|---|",
    ]
    for i, label in enumerate(TYPE_LABELS):
        summary = stats.drift
        rows.append(
            f"| {label} | {summary.mean[i]:.5f} | {summary.standard_error[i]:.5f} | {_interval(summary.mean_interval.lower.item(i), summary.mean_interval.upper.item(i))} | {_interval(summary.predictive_interval.lower.item(i), summary.predictive_interval.upper.item(i))} |"
        )
    return "\n".join(rows)


def paired_contrast_table(stats: StudyStatistics) -> str:
    """Paired controller contrasts with their Monte Carlo and bootstrap bounds."""
    rows = [
        "| Paired contrast | Mean effect | MCSE | Bootstrap CI |",
        "|---|---:|---:|---|",
    ]
    summary = stats.paired
    for i, label in enumerate(TYPE_LABELS):
        rows.append(
            f"| {label} | {summary.mean[i]:+.5f} | {summary.standard_error[i]:.5f} | {_interval(summary.mean_interval.lower.item(i), summary.mean_interval.upper.item(i), signed=True)} |"
        )
    return "\n".join(rows)


def endpoint_absence_table(stats: StudyStatistics) -> str:
    """Exact binomial intervals for endpoint absence of each type."""
    rows = [
        "| Type absent at endpoint | Count / replicates | Exact binomial interval |",
        "|---|---:|---|",
    ]
    for label, count, interval in zip(
        TYPE_LABELS, stats.absence_counts, stats.absence_intervals, strict=True
    ):
        rows.append(
            f"| {label} | {count} / {stats.drift.replicates} | {_interval(interval.lower.item(), interval.upper.item())} |"
        )
    return "\n".join(rows)


def planning_table(extension: ExtensionStudy) -> str:
    rows = [
        "| Future cue | Horizon | P(action 0) | P(action 1) | Value zero | Value one |",
        "|:----------|----:|--------:|--------:|--------:|--------:|",
    ]
    for label, probabilities, values in (
        (
            "Contingent",
            extension.planning_probabilities,
            extension.planning_values,
        ),
        (
            "Unobserved",
            extension.planning_unobserved_probabilities,
            extension.planning_unobserved_values,
        ),
    ):
        for i in range(extension.planning_horizons.size):
            horizon = int(extension.planning_horizons.item(i))
            rows.append(
                f"| {label} | {int(horizon)} | {probabilities[i, 0]:.6f} | {probabilities[i, 1]:.6f} | {values[i, 0]:.6f} | {values[i, 1]:.6f} |"
            )
    return "\n".join(rows)


def growth_interpretation(result: Experiment) -> str:
    delta = result.growth.item(0) - result.preference_only_growth.item(0)
    direction = "higher" if delta > 0 else "lower" if delta < 0 else "equal"
    return f"For the matched sensory type, EFE log growth is **{direction}** than preference-only log growth; the exact conditional difference is {delta:+.6f} log offspring units. This contrast is enumerated, so it has no Monte Carlo confidence interval. Selection of an accurate sensory model in this world does not by itself establish a reproductive advantage for the epistemic action term."


def same_parent_probability(family: tuple[int, ...], slots: int) -> Fraction:
    """Chance that distinct sampled offspring slots share one parent.

    For a realized family vector with census size N this is the sum of falling
    factorials (F_i)_k divided by (N)_k. Two slots give pair coalescence; three
    slots expose family concentration that a pair statistic can miss.
    """
    census = sum(family)
    if slots < 2 or census < slots or any(size < 0 for size in family):
        raise ValueError("Family sizes must be nonnegative with enough slots")

    def falling(value: int) -> int:
        product = 1
        for offset in range(slots):
            product *= value - offset
        return product

    return Fraction(sum(falling(size) for size in family), falling(census))


FAMILY_WITNESS = ((3, 1, 1, 1), (2, 2, 2, 0))


# Generations from the initial copy to the fixation deadline. The deadline
# likelihood below is the chance that the whole second census is focal, which
# is exact only for a deadline one census after the first.
FIXATION_DEADLINE: Final = 2
FIXATION_RULES = (
    "Every cohort",
    "Eventual fixation",
    f"Fixation by generation {FIXATION_DEADLINE}",
)


def fixation_conditioning_laws() -> tuple[
    tuple[str, tuple[Fraction, ...], Fraction, Fraction], ...
]:
    """Exact three-copy neutral Wright–Fisher witness from one initial copy.

    Each row gives the sampling rule, the conditioned first-generation count
    law, its evidence and its conditional mean frequency.
    """
    if FIXATION_DEADLINE != 2:
        raise ValueError("The closed-form deadline likelihood needs one further census")
    census = FIXATION_CENSUS
    p = Fraction(1, census)
    next_counts = tuple(range(census + 1))
    prior = tuple(comb(census, n) * p**n * (1 - p) ** (census - n) for n in next_counts)
    frequency = tuple(Fraction(n, census) for n in next_counts)
    likelihoods = (
        (Fraction(1),) * len(next_counts),
        frequency,
        tuple(f**census for f in frequency),
    )
    laws: list[tuple[str, tuple[Fraction, ...], Fraction, Fraction]] = []
    for label, likelihood in zip(FIXATION_RULES, likelihoods, strict=True):
        joint = tuple(
            prior_mass * weight
            for prior_mass, weight in zip(prior, likelihood, strict=True)
        )
        evidence = sum(joint, Fraction(0))
        conditioned = tuple(mass / evidence for mass in joint)
        mean = sum(
            (mass * f for mass, f in zip(conditioned, frequency, strict=True)),
            Fraction(0),
        )
        laws.append((label, conditioned, evidence, mean))
    return tuple(laws)


def fixation_conditioning_table() -> str:
    """Tabulate the conditioned count laws with their evidence and mean frequency."""
    laws = fixation_conditioning_laws()
    counts = range(len(laws[0][1]))
    rows = [
        "| Sampling rule | "
        + " | ".join(f"${count}$" for count in counts)
        + " | Evidence | Mean freq. |",
        "|:-----------------------|"
        + "-------:|" * len(counts)
        + "---------:|---------:|",
    ]
    for label, conditioned, evidence, mean in laws:
        denominator = lcm(*(mass.denominator for mass in conditioned))
        cells = [
            f"${int(mass * denominator)}/{denominator}$" if mass else "$0$"
            for mass in conditioned
        ]
        rows.append(" | ".join((f"| {label}", *cells, f"${evidence}$", f"${mean}$ |")))
    return "\n".join(rows)
