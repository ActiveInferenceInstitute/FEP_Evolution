"""Inject computed ecosystem and operator evidence without handwritten results."""

from typing import Final

import numpy as np

from .ecosystem_figures import FIRST_GENERATION, FIRST_PASSAGE_PANELS, FOCAL_LABEL
from .ecosystem_passage import PASSAGE_PROTOCOLS
from .ecosystem_types import EcosystemResult
from .manuscript import ManuscriptValue
from .operator_witness import OperatorWitness
from .probability import FloatArray
from .table_format import fixed


def _six(value: float) -> str:
    """Fixed six-decimal cell of a quantity column."""
    return fixed(value, 6)


def _scientific(value: float) -> str:
    """Four-decimal scientific cell, in the ASCII form that ``typeset`` rewrites."""
    return f"{value:.4e}"


# Pandoc sets pipe-table widths from separator lengths; the protocol column
# must hold "Uninformative" without an overfull box at the manuscript size.
PASSAGE_TABLE_SEPARATOR: Final = "|:-------------------" + "|-------------:" * 6 + "|"
KERNEL_DECIMALS: Final = 4
KERNEL_CORNER: Final = "| Next (rows) / current (columns)"
KERNEL_SEPARATOR: Final = "|:--------------------------" + "|-------:" * 6 + "|"
CENSUS_SEPARATOR: Final = "|:--------------" + "|-------:" * 6 + "|"


def systems_values(
    ecosystem: EcosystemResult, operator: OperatorWitness
) -> tuple[ManuscriptValue, ...]:
    config, summary = ecosystem.config, ecosystem.summary
    values: list[ManuscriptValue] = []

    def add(key: str, text: str, source: str) -> None:
        values.append(ManuscriptValue(key, text, source))

    for name, value in (
        ("generations", config.generations),
        ("replicates", config.replicates),
        ("seed", config.seed),
    ):
        add("ecosystem." + name, str(value), "config/ecosystem.json:" + name)
    arrays = dict(ecosystem.arrays)
    add(
        "ecosystem.agents",
        str(arrays["actions"].shape[-1]),
        "ecosystem/arrays.npz:actions.shape",
    )
    add(
        "ecosystem.states",
        str(arrays["transition"].shape[-1]),
        "ecosystem/arrays.npz:transition.shape",
    )
    for name, value in (
        ("paired_resource_effect", summary.paired_resource_effect),
        ("paired_resource_mcse", summary.paired_resource_mcse),
        ("paired_type1_effect", summary.paired_type1_effect),
        ("paired_type1_mcse", summary.paired_type1_mcse),
        ("neutral_selection_error", summary.neutral_selection_error),
        ("controller_marginal_error", summary.controller_marginal_error),
        ("transition_normalization_error", summary.transition_normalization_error),
    ):
        add(
            "ecosystem." + name,
            f"{value:.6g}",
            "ecosystem/summary.json:summary." + name,
        )
    for name, value in summary.cue_use.estimands():
        add(
            "ecosystem.cue_use." + name,
            f"{value:.6g}",
            "ecosystem/summary.json:summary.cue_use." + name,
        )
    add(
        "ecosystem.sweep_levels",
        str(arrays["sweep_strength"].shape[0]),
        "ecosystem/arrays.npz:sweep_strength.shape",
    )
    add(
        "ecosystem.sweep_replicates",
        str(arrays["sweep_event_census"].shape[1]),
        "ecosystem/arrays.npz:sweep_event_census.shape",
    )
    for name, value in summary.cue_sweep.estimands():
        add(
            "ecosystem.cue_sweep." + name,
            f"{value:.6g}",
            "ecosystem/summary.json:summary.cue_sweep." + name,
        )
    passage = summary.first_passage
    passage_source = "ecosystem/summary.json:summary.first_passage."
    add(
        "ecosystem.passage.horizon",
        str(passage.conditioning_horizon),
        passage_source + "conditioning_horizon",
    )
    add(
        "ecosystem.passage.replicates",
        str(arrays["passage_event_census"].shape[1]),
        "ecosystem/arrays.npz:passage_event_census.shape",
    )
    add(
        "ecosystem.passage.panels",
        str(FIRST_PASSAGE_PANELS),
        "src/synthesis/ecosystem_figures.py:FIRST_PASSAGE_PANELS",
    )
    for name, value in passage.estimands():
        add("ecosystem.passage." + name, f"{value:.6g}", passage_source + name)
    outcomes, replete = arrays["passage_exact"], arrays["passage_exact_replete"]
    landmark = arrays["passage_exact_landmark"]
    horizon = passage.conditioning_horizon
    passage_rows = [
        "| Protocol | Mixed at horizon | Loss by horizon | Fixation by horizon "
        + f"| Replete at generation {FIRST_GENERATION} "
        + f"| Replete at generation {FIRST_GENERATION} given mixed "
        + f"| Replete at generation {FIRST_GENERATION} if mixed to horizon |",
        PASSAGE_TABLE_SEPARATOR,
    ]
    for arm, name in enumerate(PASSAGE_PROTOCOLS):
        masses = [outcomes.item(arm, horizon, category) for category in range(3)]
        through_horizon, first = masses[0], outcomes.item(arm, 1, 0)
        entries = [
            name,
            *(f"{mass:.5f}" for mass in masses),
            f"{replete.item(arm, 0):.5f}",
            f"{replete.item(arm, 1) / first:.5f}" if first > 0 else "undefined",
            f"{landmark.item(arm, 1) / through_horizon:.5f}"
            if through_horizon > 0
            else "undefined",
        ]
        passage_rows.append("| " + " | ".join(entries) + " |")
    add(
        "ecosystem.passage.table",
        "\n".join(passage_rows),
        "ecosystem/arrays.npz:passage_exact,passage_exact_replete,passage_exact_landmark",
    )
    rows = [
        "| Arm | Replete, estimate | Replete, exact "
        + f"| {FOCAL_LABEL}, estimate | {FOCAL_LABEL}, exact "
        + "| Log factor | Monte Carlo error |",
        "|:-----------------" + "|---------------:" * 6 + "|",
    ]
    arm_labels = {
        "coupled": "Coupled",
        "decoupled": "Decoupled",
        "neutral_reproduction": "Neutral parents",
    }
    # Census states are ordered resource-major: index = 3 * resource + type-one count.
    replete: FloatArray = arrays["exact_state_law"][:, :, 3:].sum(axis=2)
    frequency: FloatArray = arrays["exact_state_law"] @ np.array([0.0, 0.5, 1.0] * 2)
    for index, arm in enumerate(summary.arms):
        rows.append(
            f"| {arm_labels[arm.arm]} | "
            + " | ".join(
                _six(value)
                for value in (
                    arm.final_replete_fraction,
                    replete.item(index, -1),
                    arm.final_type1_frequency,
                    frequency.item(index, -1),
                    arm.mean_log_offspring,
                    arm.maximum_empirical_state_error,
                )
            )
            + " |"
        )
    add(
        "ecosystem.table",
        "\n".join(rows),
        "ecosystem/summary.json:summary.arms; ecosystem/arrays.npz:exact_state_law",
    )
    exact_source = "ecosystem/arrays.npz:exact_state_law"
    for name, value in (
        (
            "exact_resource_effect",
            float(np.mean(replete[0, 1:] - replete[1, 1:])),
        ),
        ("exact_endpoint_resource_effect", replete.item(0, -1) - replete.item(1, -1)),
        ("exact_type1_effect", frequency.item(0, -1) - frequency.item(1, -1)),
    ):
        add("ecosystem." + name, f"{value:.6g}", exact_source)
    add(
        "ecosystem.endpoint_resource_estimate",
        f"{summary.arms[0].final_replete_fraction - summary.arms[1].final_replete_fraction:.6g}",
        "ecosystem/summary.json:summary.arms",
    )
    initial = 3 * config.initial_resource + config.initial_type1_count
    state_rows = [
        "| Quantity | " + " | ".join(f"S{state}" for state in range(6)) + " |",
        CENSUS_SEPARATOR,
        "| Resource | "
        + " | ".join("Replete" if state >= 3 else "Scarce" for state in range(6))
        + " |",
        f"| {FOCAL_LABEL} count | "
        + " | ".join(str(state % 3) for state in range(6))
        + " |",
        "| Initial law | "
        + " | ".join(f"{arrays['exact_state_law'].item(0, 0, s):.4g}" for s in range(6))
        + " |",
    ]
    add(
        "ecosystem.census_states_table",
        "\n".join(state_rows),
        "ecosystem/arrays.npz:exact_state_law",
    )
    kernel_labels = {
        "coupled": "coupled",
        "decoupled": "decoupled",
        "neutral_reproduction": "neutral",
    }
    for index, arm in enumerate(summary.arms):
        kernel_rows = [
            KERNEL_CORNER
            + " | "
            + " | ".join(f"S{state}" for state in range(6))
            + " |",
            KERNEL_SEPARATOR,
        ]
        for following in range(6):
            kernel_cells = (
                format(
                    arrays["transition"].item(index, following, current),
                    f".{KERNEL_DECIMALS}f",
                )
                for current in range(6)
            )
            kernel_rows.append(f"| S{following} | " + " | ".join(kernel_cells) + " |")
        add(
            "ecosystem.kernel_" + kernel_labels[arm.arm],
            "\n".join(kernel_rows),
            "ecosystem/arrays.npz:transition",
        )
    columns = (
        "census_selected_mean",
        "census_within_history_variance",
        "census_shared_covariance",
        "census_marginal_variance",
        "census_matched_binomial_variance",
    )
    formats = (_six, _six, _scientific, _six, _six)
    census = [
        r"| Arm | Mean $q_H$ | Within variance | Shared covariance | Exact variance | Binomial variance |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for index, arm in enumerate(summary.arms):
        cells = [
            "Neutral" if arm.arm == "neutral_reproduction" else arm_labels[arm.arm],
            *(
                render(arrays[name].item((index, initial)))
                for name, render in zip(columns, formats, strict=True)
            ),
        ]
        census.append("| " + " | ".join(cells) + " |")
    add(
        "ecosystem.census_moments",
        "\n".join(census),
        "ecosystem/arrays.npz:" + ",".join(columns),
    )
    add(
        "ecosystem.native_posterior_calls",
        str(ecosystem.execution.posterior_calls),
        "ecosystem/summary.json:execution.posterior_calls",
    )
    add(
        "ecosystem.native_score_calls",
        str(ecosystem.execution.action_score_calls),
        "ecosystem/summary.json:execution.action_score_calls",
    )
    for name, value in operator.checks:
        add("operator." + name, f"{value:.6g}", "operator-witness.json:checks." + name)
    add(
        "operator.dimension",
        str(dict(operator.arrays)["state_prior"].size),
        "operator-witness.npz:state_prior.shape",
    )
    return tuple(values)
