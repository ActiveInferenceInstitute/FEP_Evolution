"""Plots of finite reduction, closure, forcing and information loss."""

import math
from pathlib import Path
from typing import Final, Literal, Protocol

import numpy as np
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .ecosystem_plot_api import figure_text, plot_axis
from .figure_style import COLORS, figure_title, format_axis, new_figure, save_figure
from .probability import FloatArray, kl_divergence
from .rg_filtering_figure import build_filtering_figure
from .rg_hierarchy import NESTED_TERMS, nested_semigroup_curves
from .rg_memory import maximum
from .rg_memory_types import RGMemoryResult
from .rg_survival_figure import build_survival_figure

HIDDEN_TERMS: Final = tuple(term for term in NESTED_TERMS if term.endswith("_hidden"))
"""Discarded scales whose defects the nested-semigroup figure plots."""


class _ScaleAxis(Protocol):
    def set_yscale(self, value: str, /, *, linthresh: float) -> None: ...


class _ScaledAxis(Protocol):
    def set_major_formatter(self, formatter: FuncFormatter, /) -> None: ...


class _LegendAxis(Protocol):
    def legend(
        self,
        *,
        frameon: bool,
        fontsize: float,
        loc: Literal["upper right"],
        framealpha: float,
    ) -> Legend: ...


def _upper_legend(axis: _LegendAxis) -> None:
    _ = axis.legend(frameon=True, fontsize=7, loc="upper right", framealpha=1.0)


SYMLOG_THRESHOLD: Final = 1e-8


def _signed_scale(axis: _ScaleAxis, threshold: float) -> None:
    axis.set_yscale("symlog", linthresh=threshold)


def _scaled_axis(axis: _ScaledAxis, peak: float) -> str:
    """Express tick labels in units of a power of ten; return the unit suffix.

    The exponent is written into the axis label rather than as an offset text, so
    it cannot collide with a panel title.
    """
    if not math.isfinite(peak) or peak <= 0.0:
        raise ValueError("a scaled axis needs a positive finite maximum")
    exponent = math.floor(math.log10(peak))
    if -2 < exponent < 3:
        return ""
    scale = math.pow(10.0, exponent)

    def tick_label(value: float, _: int) -> str:
        return f"{value / scale:g}"

    axis.set_major_formatter(FuncFormatter(tick_label))
    return f" (×10$^{{{exponent}}}$)"


def _component(values: FloatArray) -> FloatArray:
    return np.take(np.take(values, [0], axis=1).squeeze(axis=1), [0], axis=1).squeeze(
        axis=1
    )


def write_rg_memory_figures(
    result: RGMemoryResult, directory: Path
) -> tuple[Path, ...]:
    arrays, checks = dict(result.arrays), dict(result.checks)
    figure = new_figure(6.6)
    axes = tuple(figure.add_subplot(2, 2, index) for index in range(1, 5))
    first = plot_axis(axes[0])
    for key, label, color, style, marker in (
        ("derivative", "Direct derivative", COLORS[0], "-", "o"),
        ("markov_term", "Markov term", COLORS[1], "--", "s"),
        ("initial_forcing", "Initial forcing", COLORS[2], ":", "^"),
        ("memory_convolution", "Memory convolution", "#464646", "-.", "D"),
    ):
        _ = first.plot(
            arrays["sample_times"],
            _component(arrays["heterogeneous_" + key]),
            color=color,
            linestyle=style,
            marker=marker,
            markersize=7 if marker == "D" else 4,
            markerfacecolor="none" if marker == "D" else color,
            label=label,
        )
    format_axis(
        axes[0],
        "A  Resolved velocity and its terms",
        "Coarse time τ (pure fine initial state)",
        "Resolved velocity (per coarse time)",
    )
    _ = first.legend(frameon=False, fontsize=7)
    second = plot_axis(axes[1])
    times = arrays["initial_slip_times"]
    _ = second.plot(
        times,
        arrays["initial_slip_analytic_difference"],
        color=COLORS[1],
        linewidth=2.2,
        label="Analytic slip",
    )
    _ = second.plot(
        times,
        arrays["initial_slip_markov_tv"],
        color=COLORS[0],
        linestyle="--",
        label="Markov discrepancy",
    )
    _ = second.plot(
        times,
        arrays["initial_slip_refined_volterra_tv"],
        color=COLORS[2],
        linestyle=":",
        linewidth=2,
        label="Full Volterra error",
    )
    format_axis(
        axes[1],
        "B  No memory, nonzero forcing",
        "Coarse time τ",
        "Worst initial-law TV",
    )
    _upper_legend(axes[1])
    third = plot_axis(axes[2])
    for label, values, color, marker, offset in (
        (
            "Coarse Volterra",
            [case.volterra_coarse_tv for case in result.cases],
            COLORS[0],
            "o",
            -0.20,
        ),
        (
            "Refined Volterra",
            [case.volterra_refined_tv for case in result.cases],
            COLORS[2],
            "s",
            0.0,
        ),
        (
            "Omit initial forcing",
            [case.omitted_forcing_tv for case in result.cases],
            COLORS[1],
            "^",
            0.20,
        ),
    ):
        _ = third.plot(
            [index + offset for index in range(len(result.cases))],
            np.asarray(values),
            color=color,
            linestyle="none",
            marker=marker,
            markersize=5,
            label=label,
        )
    _ = third.set_xticks([0, 1, 2, 3], ["Exact", "Unequal", "Initial slip", "Moran"])
    _signed_scale(axes[2], SYMLOG_THRESHOLD)
    _ = third.axhline(SYMLOG_THRESHOLD, color="#A0A0A0", linestyle=":", linewidth=0.9)
    largest_tv = max(
        max(case.volterra_coarse_tv, case.volterra_refined_tv, case.omitted_forcing_tv)
        for case in result.cases
    )
    _ = axes[2].set_ylim(0.0, max(SYMLOG_THRESHOLD, 2 * largest_tv))
    format_axis(
        axes[2],
        "C  Refinement and forcing omission",
        "Generator and reduction case",
        "Worst initial-law TV (symlog)",
    )
    _ = third.legend(frameon=False, fontsize=7, loc="center right")
    fourth = plot_axis(axes[3])
    largest_residual = 0.0
    for label, left, right, color, style, marker in (
        (
            "Projected / Schur",
            "projected_resolvent",
            "schur_resolvent",
            COLORS[0],
            "-",
            "o",
        ),
        (
            "Initial-law transfer",
            "initial_resolvent_direct",
            "initial_resolvent_factored",
            COLORS[2],
            "--",
            "s",
        ),
    ):
        residual: FloatArray = np.asarray(
            [
                max(
                    maximum(
                        np.take(
                            arrays[case.case + "_" + left]
                            - arrays[case.case + "_" + right],
                            [index],
                            axis=0,
                        )
                    )
                    for case in result.cases
                )
                for index in range(len(result.memory_config.laplace_parameters))
            ]
        )
        largest_residual = max(largest_residual, maximum(residual))
        _ = fourth.plot(
            arrays["laplace_parameters"],
            residual,
            color=color,
            marker=marker,
            markersize=4,
            linestyle=style,
            label=label,
        )
    # Error metrics are nonnegative; only the display range includes padding.
    upper_error = 1.15 * largest_residual if largest_residual > 0.0 else 1e-15
    _ = axes[3].set_ylim(-0.045 * upper_error, upper_error)
    axes[3].yaxis.set_major_locator(MaxNLocator(nbins=4))
    unit = _scaled_axis(axes[3].yaxis, upper_error)
    format_axis(
        axes[3],
        "D  Schur / initial-law transfer",
        "Laplace rate z (per coarse time)",
        "Max. identity error" + unit,
    )
    _upper_legend(axes[3])
    title = figure_text(figure)
    _ = title.suptitle(
        "Finite generator RG: memory, initial forcing and transfer",
        fontsize=12,
        fontweight="bold",
    )
    _ = title.supxlabel(
        f"Maximum residuals: quadrature {checks['quadrature_identity_error']:.2g}, "
        + f"composition {checks['hierarchy_composition_error']:.2g}, "
        + f"common clock {checks['hierarchy_common_clock_error']:.2g}.\n"
        + "C shows raw solutions on a symlog axis, linear below the dotted "
        + f"10$^{{{math.floor(math.log10(SYMLOG_THRESHOLD))}}}$ line. TV = total variation.",
        fontsize=8,
    )
    return (
        *save_figure(figure, directory, "rg-memory-initial-forcing"),
        *save_figure(_build_nested_semigroup(arrays), directory, "rg-nested-semigroup"),
        *save_figure(build_entropy_budget(arrays), directory, "rg-information-budget"),
        *save_figure(build_filtering_figure(arrays), directory, "rg-filtering-budget"),
        *save_figure(
            build_survival_figure(arrays), directory, "rg-survival-conditioning"
        ),
    )


def _build_nested_semigroup(arrays: dict[str, FloatArray]) -> Figure:
    figure = new_figure(3.5)
    curves = nested_semigroup_curves(arrays)
    panels = (
        (1, 1, "A  Coupled binary coordinates"),
        (2, 3, "B  Nested Moran count bins"),
    )
    for panel, index, title in panels:
        raw = figure.add_subplot(1, len(panels), panel)
        axis = plot_axis(raw)
        peak = 0.0
        for term, label, color, style, marker in zip(
            NESTED_TERMS,
            ("Direct defect", "Fine hidden", "Intermediate hidden"),
            COLORS,
            ("-", "--", ":"),
            ("o", "s", "^"),
            strict=True,
        ):
            values: FloatArray = np.take(curves[term], [index], axis=0).squeeze(axis=0)
            peak = max(peak, float(np.max(values)))
            _ = axis.plot(
                arrays["hierarchy_times"],
                values,
                label=label,
                color=color,
                linestyle=style,
                marker=marker,
                markersize=4,
            )
        raw.yaxis.set_major_locator(MaxNLocator(nbins=5))
        unit = _scaled_axis(raw.yaxis, peak)
        format_axis(raw, title, "Lag in the final clock", "Max column TV norm" + unit)
        _ = axis.legend(frameon=False, fontsize=7)
    title = figure_text(figure)
    _ = title.suptitle(
        f"Chapman–Kolmogorov defects at {len(HIDDEN_TERMS)} scales",
        fontsize=11,
        fontweight="bold",
    )
    _ = title.supxlabel(
        "The lags are equal. Signed matrices add before the TV norm is taken.",
        fontsize=8,
    )
    return figure


def build_entropy_budget(arrays: dict[str, FloatArray]) -> Figure:
    """Expose the coarse gain on a scale distinct from the two large losses."""
    times = arrays["entropy_times"]
    budgets: FloatArray = np.take(arrays["entropy_budget"], [0], axis=0).squeeze(axis=0)
    figure = new_figure(3.6)
    losses_axis = figure.add_subplot(1, 2, 1)
    retained_axis = figure.add_subplot(1, 2, 2)
    losses = plot_axis(losses_axis)
    retained = plot_axis(retained_axis)
    # The two losses coincide to plotting precision at every sampled lag, so the
    # hidden loss is a wide pale band beneath the fine contraction line.
    for column, label, color, line, marker, width, alpha, size, order in (
        (2, "Hidden divergence lost", COLORS[2], "-", "s", 6.0, 0.5, 8, 2),
        (0, "Fine contraction", COLORS[0], "--", "o", 1.4, 1.0, 4, 3),
    ):
        curve: FloatArray = budgets.item((0, column)) - budgets[:, column]
        _ = losses.plot(
            times,
            curve,
            color=color,
            linestyle=line,
            marker=marker,
            markersize=size,
            linewidth=width,
            alpha=alpha,
            zorder=order,
            label=label,
        )
    coarse_reference = arrays["entropy_slip_reference"]
    stationary: FloatArray = np.take(coarse_reference, [0], axis=0).squeeze(axis=0)
    analytic: FloatArray = np.asarray(
        [
            kl_divergence(
                np.take(coarse_reference, [index], axis=0).squeeze(axis=0),
                stationary,
            )
            for index in range(times.size)
        ]
    )
    coarse_kl: FloatArray = budgets[:, 1]
    gain: FloatArray = 1e6 * (coarse_kl - coarse_kl.item(0))
    _ = retained.plot(
        times, gain, color=COLORS[2], marker="o", label="From fine propagation"
    )
    _ = retained.plot(
        times,
        1e6 * (analytic - analytic.item(0)),
        color=COLORS[0],
        linestyle="none",
        marker="s",
        markerfacecolor="none",
        markersize=5,
        label="Closed-form coarse law",
    )
    peak = times.item(int(np.argmax(gain)))
    for axis in (losses_axis, retained_axis):
        vertical = plot_axis(axis)
        _ = vertical.axvline(
            peak,
            color="#A0A0A0",
            linestyle=":",
            linewidth=1.0,
            label="Lag of largest gain",
        )
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    format_axis(
        losses_axis, "A  Fine and hidden losses", "Coarse time τ", "Loss (nats)"
    )
    format_axis(
        retained_axis,
        "B  Coarse gain from stationarity",
        "Coarse time τ",
        "Gain (µnat)",
    )
    _ = losses.legend(frameon=False, fontsize=7.5)
    _ = retained.legend(frameon=False, fontsize=7.5)
    figure_title(
        figure,
        "Hidden divergence can supply a departure in the observed law",
        note="The losses coincide at every lag.\nAt the dotted lag, hidden loss minus fine contraction equals the sampled coarse gain.",
    )
    return figure
