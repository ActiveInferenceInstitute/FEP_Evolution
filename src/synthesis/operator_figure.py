"""Export measured classical transport and separate ordered instrument protocols."""

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator

from .figure_style import (
    figure_title,
    format_axis,
    new_figure,
    probability_colorbar,
    save_figure,
)
from .operator_witness import OperatorWitness


def write_operator_figure(result: OperatorWitness, output: Path) -> tuple[Path, ...]:
    arrays = dict(result.arrays)
    figure = new_figure(6.0)
    axes: list[Axes] = []
    scale = Normalize(vmin=0, vmax=1)
    for panel, (name, title) in enumerate(
        (
            ("state_kernel", "A  Classical state channel"),
            ("transported_density", "B  Embedded diagonal output"),
            ("z_then_x_joint", "C  Measure Z then X"),
            ("x_then_z_joint_common_axes", "D  Measure X then Z"),
        ),
        start=1,
    ):
        axis = figure.add_subplot(2, 2, panel)
        axes.append(axis)
        matrix = arrays[name]
        image = AxesImage(
            axis,
            cmap="Greys",
            norm=scale,
            origin="upper",
            extent=(-0.5, matrix.shape[1] - 0.5, matrix.shape[0] - 0.5, -0.5),
        )
        image.set_data(matrix)
        _ = axis.add_image(image)
        _ = axis.set_xlim(-0.5, matrix.shape[1] - 0.5)
        _ = axis.set_ylim(matrix.shape[0] - 0.5, -0.5)
        axis.set_aspect("equal")
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix.item(row, column)
                # A cell outline keeps zero cells (pure white) inside the panel.
                _ = axis.add_patch(
                    Rectangle(
                        (column - 0.5, row - 0.5),
                        1.0,
                        1.0,
                        facecolor="none",
                        edgecolor="#8A8A8A",
                        linewidth=0.8,
                    )
                )
                label = Text(
                    x=column,
                    y=row,
                    text=f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.57 else "black",
                    transform=axis.transData,
                )
                _ = axis.add_artist(label)
        format_axis(
            axis,
            title,
            "Current state" if panel == 1 else "X outcome" if panel > 2 else "State",
            "Next state" if panel == 1 else "Z outcome" if panel > 2 else "State",
        )
        for line in (*axis.get_xgridlines(), *axis.get_ygridlines()):
            line.set_visible(False)
        axis.xaxis.set_major_locator(FixedLocator(list(range(matrix.shape[1]))))
        axis.yaxis.set_major_locator(FixedLocator(list(range(matrix.shape[0]))))
    probability_colorbar(figure, axes, "Greys")
    figure_title(
        figure,
        "Classical transport and measurement order",
        note="All panels share a probability scale. The order protocols share the same labeled outcome axes.",
    )
    return save_figure(figure, output, "operator-classical-boundary")
