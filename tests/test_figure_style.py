"""Role styles keep figure meaning independent of color."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from synthesis.concordance_canvas import layout_issues, new_canvas
from synthesis.figure_style import (
    HATCHES,
    ROLE_STYLES,
    apply_bar_style,
    bar_style,
    check_legend_sizes,
    check_text_inside_canvas,
    clipped_text,
    draw_role_legend,
    new_figure,
    role_style,
    sentence_case,
)
from synthesis.narrative_figures import (
    draw_introduction_paradigms,
    draw_methods_evidence_flow,
)
from synthesis.paper_figures import plot_multiscale_structure
from synthesis.probability import FloatArray
from synthesis.rg_filtering_figure import build_filtering_figure


def test_roles_are_distinct_in_every_non_colour_channel() -> None:
    # Given the shared role styles
    styles = list(ROLE_STYLES.values())
    # When each non-color channel is collected
    linestyles = {style.linestyle for style in styles}
    markers = {style.marker for style in styles}
    hatches = {style.hatch for style in styles}
    # Then every role differs in line style, marker and hatch
    assert len(linestyles) == len(styles)
    assert len(markers) == len(styles)
    assert len(hatches) == len(styles)


def test_role_style_returns_the_registered_style() -> None:
    # Given the reference role
    # When its style is requested
    style = role_style("reference")
    # Then it is the registered solid circle with no hatch
    assert (style.linestyle, style.marker, style.hatch) == ("-", "o", "")


def test_bar_styles_hatch_every_series_after_the_first() -> None:
    # Given three bar series drawn from the shared helper on a real axis
    fig, ax = plt.subplots()
    try:
        for index in range(3):
            style = bar_style(index)
            _ = ax.bar(
                [index],
                [1.0],
                color=style.facecolor,
                edgecolor=style.edgecolor,
                hatch=style.hatch,
            )
        # When the rendered rectangles are inspected
        hatches = [patch.get_hatch() for patch in ax.patches]
    finally:
        plt.close(fig)
    # Then the solid series stays unhatched and all hatches differ
    assert hatches[0] in {None, ""}
    assert len({hatch or "" for hatch in hatches}) == 3


def test_role_legend_draws_distinct_line_styles_and_markers() -> None:
    # Given a canvas carrying the shared role legend
    canvas = new_canvas(width=7.2, height=4.0)
    try:
        draw_role_legend(
            canvas, 0.05, process="Process", reference="Reference", model="Model"
        )
        # When the drawn key lines are read back from the axis
        keys = canvas.axis.lines
        styles = [(line.get_linestyle(), line.get_marker()) for line in keys]
        # Then each role owns its own dash pattern and marker, and no text overlaps
        assert len(keys) == 3
        assert len(set(styles)) == 3
        assert layout_issues(canvas) == ()
    finally:
        plt.close(canvas.figure)


def _filter_arrays() -> dict[str, FloatArray]:
    times = np.arange(1.0, 5.0)
    budget = np.linspace(0.1, 0.9, 4 * 4 * 5).reshape(4, 4, 5)
    joint = np.full((5, 1, 2, 2), 0.25)
    return {
        "filter_times": times,
        "filter_budget": budget,
        "filter_exact_joint": joint,
        "filter_reduced_joint": joint.copy(),
    }


def test_filtering_figure_separates_series_without_colour() -> None:
    # Given the filtering figure built from real arrays
    fig = build_filtering_figure(_filter_arrays())
    try:
        error_axis, bar_axis = fig.axes[0], fig.axes[1]
        # When line encodings and bar hatches are read from the artists
        lines = [(line.get_linestyle(), line.get_marker()) for line in error_axis.lines]
        hatches = {patch.get_hatch() or "" for patch in bar_axis.patches}
        # Then error terms differ by style and marker, and bar series by hatch
        assert len(set(lines)) == 3
        assert len(hatches) == 2
        legend = bar_axis.get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == [
            "Exact (solid)",
            "Fixed lift (hatched)",
        ]
    finally:
        plt.close(fig)


def test_concept_diagrams_carry_the_role_legend(tmp_path: Path) -> None:
    # Given the narrative diagrams and the multiscale diagram, rendered for real
    canvases = (draw_introduction_paradigms(), draw_methods_evidence_flow())
    try:
        # When their key lines are read back
        for canvas in canvases:
            keys = [
                (line.get_linestyle(), line.get_marker())
                for line in canvas.axis.lines
                if line.get_marker() not in {None, "None", ""}
            ]
            # Then each legend names process, reference and model by style
            assert set(keys) >= {
                (style.linestyle, style.marker)
                for style in map(role_style, ("process", "reference", "model"))
            }
            assert layout_issues(canvas) == ()
    finally:
        for canvas in canvases:
            plt.close(canvas.figure)
    paths = plot_multiscale_structure(tmp_path)
    assert paths
    assert all(path.stat().st_size > 0 for path in paths)


def test_apply_bar_style_hatches_existing_rectangles() -> None:
    # Given a real bar series
    fig, ax = plt.subplots()
    try:
        bars = ax.bar([0, 1], [1.0, 2.0])
        # When the hatched style is applied
        apply_bar_style(bars, bar_style(1))
        # Then every rectangle carries the hatch and an edge in the series color
        assert {patch.get_hatch() for patch in bars.patches} == {HATCHES[1]}
        assert all(patch.get_linewidth() > 0 for patch in bars.patches)
    finally:
        plt.close(fig)


def test_sentence_case_changes_only_a_leading_lowercase_word() -> None:
    # Given labels that start with a word, a quantity symbol and math
    # When the shared rule is applied
    # Then only the leading word is capitalised
    assert sentence_case("log weight ratio") == "Log weight ratio"
    assert sentence_case("p(alive)") == "p(alive)"
    assert sentence_case("Generation") == "Generation"
    assert sentence_case("$z$ rate") == "$z$ rate"


def test_legend_floor_rejects_small_legend_text_and_accepts_seven_points() -> None:
    # Given a real axis with a legend below the printable minimum
    fig, ax = plt.subplots()
    try:
        _ = ax.plot([0, 1], [0, 1], label="series")
        _ = ax.legend(fontsize=5.6)
        # When the floor is checked
        # Then the figure is refused
        with pytest.raises(ValueError, match="minimum is 7 pt"):
            check_legend_sizes(fig)
        # And raising the text to seven points passes
        _ = ax.legend(fontsize=7)
        check_legend_sizes(fig)
    finally:
        plt.close(fig)


def test_text_check_rejects_a_title_wider_than_the_canvas() -> None:
    fig = new_figure(2.0)
    try:
        _ = fig.suptitle("A title that is far too long to fit " * 3, fontsize=12.5)
        assert clipped_text(fig)
        with pytest.raises(ValueError, match="beyond the figure canvas"):
            check_text_inside_canvas(fig)
    finally:
        plt.close(fig)


def test_text_check_accepts_a_title_and_a_wrapped_title() -> None:
    fig = new_figure(2.0)
    try:
        _ = fig.suptitle("Short title\nsecond line", fontsize=12.5)
        assert clipped_text(fig) == []
        check_text_inside_canvas(fig)
    finally:
        plt.close(fig)


def test_shared_ink_keeps_reference_and_model_distinct_on_the_cover() -> None:
    from synthesis.systems_graphical_abstract import draw_systems_graphical_abstract

    reference = role_style("reference")
    model = role_style("model")
    assert reference.color == model.color
    canvas = draw_systems_graphical_abstract()
    try:
        glyphs = [
            line.get_marker()
            for line in canvas.axis.lines
            if len(line.get_xdata()) == 1 and line.get_markersize() == 7.5
        ]
        assert glyphs == ["s", "^", "s", "^", "s", "o", "o"]
        assert {reference.marker, model.marker} <= set(glyphs)
    finally:
        plt.close(canvas.figure)


def test_concordance_keys_survive_grayscale_and_leave_space_for_labels() -> None:
    from synthesis.concordance_abstracts import draw_concordance_page
    from synthesis.concordance_content import concordance_pages

    for index, page in enumerate(concordance_pages(), start=1):
        canvas = draw_concordance_page(page, index)
        try:
            canvas.figure.canvas.draw()
            labels = [region.artist.get_window_extent() for region in canvas.regions]
            glyphs = [
                line
                for line in canvas.axis.lines
                if len(line.get_xdata()) == 1 and line.get_markersize() == 5
            ]
            assert len(glyphs) == len(page.cards) * 3
            for glyph in glyphs:
                box = glyph.get_window_extent()
                assert not any(box.overlaps(label) for label in labels)
            if any(card.key == "drift" for card in page.cards):
                position = next(
                    i for i, card in enumerate(page.cards) if card.key == "drift"
                )
                assert [
                    g.get_marker() for g in glyphs[3 * position : 3 * position + 3]
                ] == ["o", "^", "^"]
        finally:
            plt.close(canvas.figure)
