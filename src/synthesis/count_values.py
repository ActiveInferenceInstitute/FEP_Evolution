"""Design counts the prose names, each read from the structure that defines it.

A phrase such as "a double miss" or "a two-stage census" hides a count. The count
is a property of the design, so it is read from the tuple, configuration field or
witness that fixes it and injected as a token. Nothing here repeats a number.
"""

from pathlib import Path
from typing import Final, cast

from annotated_types import Le

from .analytic_witnesses import (
    HAPLOTYPE_OUTPUT,
    PAIR_OFFSPRING,
    VARIABLE_MULTIPLIERS,
)
from .biological_settings import BiologicalSettingsConfig
from .ecosystem_config import EcosystemConfig, load_ecosystem_config
from .focal_type import baseline_type, focal_type
from .manuscript import ManuscriptValue
from .narrative_figures import PARADIGMS, READOUTS
from .notation import symbols
from .paired_counts import CAUSES_OF_EXIT, MISSES, MODELS, OBSERVERS
from .rg_memory_figures import HIDDEN_TERMS
from .rg_survival import HETEROGENEOUS_SURVIVAL, lifted_survival
from .stage_value_example import STAGES, environments
from .synaptic_crossed import EFFECTS

PAIRED: Final = "src/synthesis/paired_exit_survey.py:"


def type_counts() -> int:
    """Possible counts of the focal type, from zero to the bound on the population."""
    field = EcosystemConfig.model_fields[f"initial_type{focal_type()}_count"]
    metadata = cast(list[object], field.metadata)
    bounds = [item.le for item in metadata if isinstance(item, Le)]
    if len(bounds) != 1 or not isinstance(bounds[0], int):
        raise ValueError("The focal type count must have one integer upper bound")
    return bounds[0] + 1


KERNEL_SYMBOLS: Final = (
    ("count chain", "chain_kernel", "fixation_conditioned_kernel"),
    (
        "ecological",
        "eco_resource_kernel",
        "eco_joint_kernel",
        "eco_observation_kernel",
        "eco_transition_kernel",
    ),
    (
        "transmission and coarse time",
        "memory_kernel",
        "rg_final_kernel",
        "rg_lagged_kernel",
        "rg_iterated_kernel",
    ),
)
"""Kernel symbols grouped by the process they describe."""
_FAMILY_STYLE: Final = {
    "count chain": r"\mathbb",
    "ecological": r"\mathsf",
    "transmission and coarse time": "",
}


def kernel_families() -> int:
    """Number of processes whose kernels differ in glyph, checked symbol by symbol.

    The crosswalk states that the count-chain kernels use blackboard bold, the
    ecological kernels sans-serif and the remaining kernels plain capitals. The
    catalog must bear that out, and no two kernels may share a glyph.
    """
    catalog = {symbol.key: symbol.tex for symbol in symbols()}
    seen: set[str] = set()
    for family, *keys in KERNEL_SYMBOLS:
        style = _FAMILY_STYLE[family]
        for key in keys:
            glyph = catalog[key]
            if style and not glyph.startswith(style):
                raise ValueError(f"{key} does not use the {family} glyph style")
            if not style and glyph.startswith("\\math"):
                raise ValueError(f"{key} must use plain capitals")
            if glyph in seen:
                raise ValueError(f"{key} shares a glyph with another kernel")
            seen.add(glyph)
    return len(KERNEL_SYMBOLS)


def survival_bins() -> tuple[int, int]:
    """Living bins of the survival design and unresolved types within each bin."""
    bins = len(lifted_survival(HETEROGENEOUS_SURVIVAL))
    types, remainder = divmod(len(HETEROGENEOUS_SURVIVAL), bins)
    if remainder:
        raise ValueError("Each living bin must hold the same number of types")
    return bins, types


def count_values(root: Path) -> tuple[ManuscriptValue, ...]:
    """Counts for the paired survey, stage example, linkage witness and ecosystem."""
    ecosystem = load_ecosystem_config(root / "config/ecosystem.json")
    ecosystem_source = "config/ecosystem.json:"
    haplotype_loci = {len(haplotype) for haplotype in HAPLOTYPE_OUTPUT}
    if len(haplotype_loci) != 1:
        raise ValueError("Every haplotype must name one allele per locus")
    bins, types = survival_bins()
    survival = "src/synthesis/rg_survival.py:HETEROGENEOUS_SURVIVAL"
    entries = (
        (
            "witness.haploid.slot_minimum",
            PAIR_OFFSPRING,
            "src/synthesis/analytic_witnesses.py:PAIR_OFFSPRING",
        ),
        (
            "witness.growth.environments",
            len(VARIABLE_MULTIPLIERS),
            "src/synthesis/analytic_witnesses.py:VARIABLE_MULTIPLIERS",
        ),
        (
            "biological.settings",
            len(BiologicalSettingsConfig.model_fields),
            "src/synthesis/biological_settings.py:BiologicalSettingsConfig",
        ),
        (
            "rg_memory.discarded_scales",
            len(HIDDEN_TERMS),
            "src/synthesis/rg_memory_figures.py:HIDDEN_TERMS",
        ),
        ("witness.survival.bins", bins, survival),
        ("witness.survival.types", types, survival),
        ("paired.observers", OBSERVERS, PAIRED + "PAIRS"),
        ("paired.misses", MISSES, PAIRED + "PAIRS[DOUBLE_MISS]"),
        ("paired.models", MODELS, PAIRED + "CASES"),
        ("paired.causes", CAUSES_OF_EXIT, PAIRED + "CAUSES"),
        (
            "crossed.factors",
            sum(effect != "interaction" for effect in EFFECTS),
            "src/synthesis/synaptic_crossed.py:EFFECTS",
        ),
        (
            "notation.kernel_families",
            kernel_families(),
            "src/synthesis/count_values.py:KERNEL_SYMBOLS; notation.py symbol catalog",
        ),
        (
            "introduction.paradigms",
            len(PARADIGMS),
            "src/synthesis/narrative_figures.py:PARADIGMS",
        ),
        (
            "methods.readouts",
            len(READOUTS),
            "src/synthesis/narrative_figures.py:READOUTS",
        ),
        (
            "witness.linked.loci",
            haplotype_loci.pop(),
            "src/synthesis/analytic_witnesses.py:HAPLOTYPE_OUTPUT",
        ),
        (
            "stage_value.stages",
            len(STAGES),
            "src/synthesis/stage_value_example.py:STAGES",
        ),
        (
            "stage_value.environments",
            len(environments()),
            "src/synthesis/stage_value_example.py:environments",
        ),
        (
            "ecosystem.types",
            len(ecosystem.precision),
            ecosystem_source + "precision",
        ),
        (
            "ecosystem.resource_levels",
            len(ecosystem.abundance_probability),
            ecosystem_source + "abundance_probability",
        ),
        (
            "ecosystem.type_counts",
            type_counts(),
            "src/synthesis/ecosystem_config.py:EcosystemConfig.initial_type1_count",
        ),
        (
            "ecosystem.baseline_type",
            baseline_type(len(ecosystem.precision)),
            "src/synthesis/count_values.py:baseline_type; config/ecosystem.json:precision",
        ),
        (
            "ecosystem.focal_type",
            focal_type(),
            "src/synthesis/ecosystem_config.py:EcosystemConfig.initial_type1_count",
        ),
    )
    return tuple(
        ManuscriptValue(key, str(value), source) for key, value, source in entries
    )
