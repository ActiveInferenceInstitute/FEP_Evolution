"""Public figure builders and exports for retained simulation arrays."""

from pathlib import Path

import matplotlib.pyplot as plt

from .analysis import StudyStatistics
from .evolution_figures import build_evolution_figure, build_uncertainty_figure
from .experiment import Experiment
from .extension_figures import build_learning_figure, build_robustness_figure
from .extensions import ExtensionStudy
from .figure_style import COLORS, LINESTYLES, MARKERS, save_figure
from .statistics import SamplingSummary

__all__ = [
    "COLORS",
    "LINESTYLES",
    "MARKERS",
    "build_evolution_figure",
    "build_learning_figure",
    "build_robustness_figure",
    "build_uncertainty_figure",
    "plot_evolution",
    "plot_uncertainty",
    "write_figures",
]


def plot_evolution(result: Experiment, output: Path) -> tuple[Path, ...]:
    """Write a paper-width PNG and an SVG with editable labels."""
    with plt.rc_context(
        {"font.size": 9, "svg.fonttype": "none", "lines.linewidth": 1.6}
    ):
        return save_figure(build_evolution_figure(result), output, "synthesis")


def plot_uncertainty(
    result: Experiment,
    drift_summary: SamplingSummary,
    paired_summary: SamplingSummary,
    output: Path,
) -> tuple[Path, ...]:
    """Write predictive intervals and conditional simulation-mean uncertainty."""
    with plt.rc_context(
        {"font.size": 9, "svg.fonttype": "none", "lines.linewidth": 1.6}
    ):
        return save_figure(
            build_uncertainty_figure(result, drift_summary, paired_summary),
            output,
            "uncertainty",
        )


def write_figures(
    result: Experiment, extension: ExtensionStudy, stats: StudyStatistics, output: Path
) -> tuple[Path, ...]:
    """Export four figure pairs into the supplied figures directory."""
    with plt.rc_context(
        {"font.size": 9, "svg.fonttype": "none", "lines.linewidth": 1.6}
    ):
        return (
            *plot_evolution(result, output),
            *plot_uncertainty(result, stats.drift, stats.paired, output),
            *save_figure(
                build_robustness_figure(extension, result.config), output, "robustness"
            ),
            *save_figure(
                build_learning_figure(extension, result.config),
                output,
                "learning_planning",
            ),
        )
