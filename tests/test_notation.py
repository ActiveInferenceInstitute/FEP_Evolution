import re
from dataclasses import replace

import pytest

from synthesis.notation import (
    equation_keys,
    render_equation,
    render_reading_guide_table,
    render_symbol_table,
    symbols,
)
from synthesis.probability import ProbabilityError


def test_symbol_table_contains_every_catalogued_entry() -> None:
    table = render_symbol_table()
    assert len({entry.key for entry in symbols()}) == len(symbols())
    for entry in symbols():
        assert f"| ${entry.tex}$ | {entry.meaning} | {entry.domain} |" in table
        assert entry.meaning and entry.domain


@pytest.mark.parametrize("key", equation_keys())
def test_equations_expand_every_placeholder(key: str) -> None:
    equation = render_equation(key)
    assert "[[" not in equation and "]]" not in equation
    assert equation.startswith("```{=latex}\n\\begin{equation}")
    assert equation.endswith("\\end{equation}\n```")
    assert "\\label{eq:" + key + "}" in equation
    assert r"\tag" not in equation


def test_precision_rename_propagates_through_all_policy_equations() -> None:
    renamed = tuple(
        replace(entry, tex=r"\kappa") if entry.key == "precision" else entry
        for entry in symbols()
    )
    for key in ["policy", "planning"]:
        equation = render_equation(key, catalog=renamed)
        assert r"\kappa" in equation
        assert r"\gamma" not in equation


def test_unknown_equation_is_rejected() -> None:
    with pytest.raises(ProbabilityError, match="unknown equation"):
        render_equation("unknown")


def test_missing_symbol_is_rejected() -> None:
    catalog = tuple(entry for entry in symbols() if entry.key != "precision")
    with pytest.raises(ProbabilityError, match="unknown symbol: precision"):
        render_equation("policy", catalog=catalog)


def test_duplicate_symbol_is_rejected() -> None:
    with pytest.raises(ProbabilityError, match="duplicate symbol"):
        render_equation("policy", catalog=symbols() + (symbols()[0],))


def test_k_family_symbols_are_visually_distinct() -> None:
    # Given the registered symbols whose TeX uses the letter K
    letter_k = re.compile(r"(?<![A-Za-z])K(?![A-Za-z])")
    k_symbols = [s for s in symbols() if letter_k.search(s.tex)]
    # When their TeX is compared
    tex = [s.tex for s in k_symbols]
    # Then no two processes share a glyph, and the count chain is decorated
    assert len(set(tex)) == len(tex)
    by_key = {s.key: s for s in symbols()}
    assert by_key["transmission_matrix"].tex == "K"
    assert by_key["chain_kernel"].tex.startswith(r"\mathbb K")
    assert by_key["eco_resource_kernel"].tex.startswith(r"\mathsf K")
    assert "K" not in by_key["replicates"].tex.replace(r"\mathrm", "")


def test_symbol_table_carries_orientation_and_units() -> None:
    # Given a symbol registered with orientation and units
    entry = next(s for s in symbols() if s.key == "A")
    # When the full table is rendered
    table = render_symbol_table()
    # Then both appear in that symbol's row, after the original three columns
    assert entry.orientation.startswith("Column-stochastic")
    assert f"| {entry.domain} | {entry.orientation} | {entry.units} |" in table


def test_reading_guide_lists_a_dozen_registered_symbols() -> None:
    # Given the compact reading guide
    lines = render_reading_guide_table().splitlines()[2:]
    # When each row is parsed
    cells = [[c.strip() for c in line.strip("|").split(" | ")] for line in lines]
    # Then there are twelve rows, each with four nonempty cells
    assert len(cells) == 12
    assert all(len(row) == 4 and all(row) for row in cells)
    assert any("Row-stochastic" in row[2] for row in cells)


def _rendered_form(tex: str) -> str:
    """Reduce TeX to what a reader sees: bold variants and spacing collapse."""
    form = tex.replace(r"\boldsymbol", r"\mathbf").replace(r"\bm", r"\mathbf")
    form = re.sub(r"\\mathbf\s*\{([^{}]*)\}", r"\\mathbf \1", form)
    return re.sub(r"\s+", "", form)


def test_every_registered_symbol_renders_distinctly() -> None:
    # Given the whole registry
    by_form: dict[str, list[str]] = {}
    for entry in symbols():
        by_form.setdefault(_rendered_form(entry.tex), []).append(entry.key)
    # Then no two keys share a rendered form, so each symbol names one object
    collisions = {form: keys for form, keys in by_form.items() if len(keys) > 1}
    assert not collisions


def test_collision_check_detects_a_shared_glyph() -> None:
    # Given two entries given the same visible form through a bold variant
    pair = [
        replace(symbols()[0], key="one", tex=r"\mathbf n"),
        replace(symbols()[0], key="two", tex=r"\boldsymbol n"),
    ]
    # Then the reduction identifies them as one glyph
    assert _rendered_form(pair[0].tex) == _rendered_form(pair[1].tex)


def test_matrix_kernels_name_destination_and_source_indices() -> None:
    # Given the registered symbols whose index column describes a matrix
    by_key = {s.key: s for s in symbols()}
    # Then no index column repeats a bare carrier name
    for key in ("memory_kernel", "rg_lagged_kernel"):
        parts = [part.strip() for part in by_key[key].index.split(",")]
        assert len(set(parts)) == len(parts)
