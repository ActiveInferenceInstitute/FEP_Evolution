"""Literal table values must remain prose through native math normalization."""

import re

import numpy as np
import pytest

from synthesis.analysis import StudyStatistics
from synthesis.paper_report import paper_values
from synthesis.report_tables import (
    endpoint_absence_table,
    endpoint_interval_table,
    paired_contrast_table,
)
from synthesis.rg_memory_design import RGMemoryConfig
from synthesis.rg_memory_report import rg_memory_values
from synthesis.rg_memory_study import run_rg_memory_study
from synthesis.rg_study import RGConfig, RGStudyResult
from synthesis.statistics import IntervalEstimate, SamplingSummary
from synthesis.synaptic_study import SynapticStudyResult
from synthesis.table_format import exact_decimals, fixed


def test_signed_intervals_keep_both_endpoints_in_their_table_cell() -> None:
    lower = np.array([-0.11756, 0.07851, 0.01357], dtype=np.float64)
    upper = np.array([-0.09693, 0.10123, 0.02074], dtype=np.float64)
    bounds = IntervalEstimate(lower, upper, 0.95)
    summary = SamplingSummary(
        np.array([-0.10717, 0.09016, 0.01701], dtype=np.float64),
        np.ones(3),
        np.ones(3),
        bounds,
        bounds,
        256,
    )
    absence = IntervalEstimate(np.array(0.0), np.array(0.01431), 0.95)
    statistics = StudyStatistics(
        summary, summary, summary, summary, (0, 0, 0), (absence, absence, absence)
    )
    paired = paired_contrast_table(statistics)
    rendered = "\n\n".join(
        (
            endpoint_interval_table(statistics),
            paired,
            endpoint_absence_table(statistics),
        )
    )
    assert "| matched | -0.10717 | 1.00000 | -0.11756 to -0.09693 |" in paired
    assert "| uninformative | +0.09016 | 1.00000 | +0.07851 to +0.10123 |" in paired
    assert "| reversed | +0.01701 | 1.00000 | +0.01357 to +0.02074 |" in paired
    assert "0.00000 to 0.01431" in rendered
    assert "[" not in rendered and "]" not in rendered


def test_configuration_labels_keep_underscores_as_literal_prose() -> None:
    rg = RGStudyResult({}, {"config": {}})
    synaptic = SynapticStudyResult(
        {},
        {"config": {}, "arms": ["adaptive", "fixed_contacts"], "effects": [0.5, 1.5]},
    )
    lookup = {value.key: value.rendered for value in paper_values(rg, synaptic)}
    assert lookup["synaptic.arms"] == "adaptive; fixed_contacts"
    assert "| arms | adaptive; fixed_contacts |" in lookup["synaptic.results"]
    assert lookup["synaptic.effects"] == "[0.5, 1.5]"


def _columns(table: str) -> list[list[str]]:
    """Body cells of a pipe table, transposed to one list per column."""
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in table.splitlines()[2:]
    ]
    return [list(column) for column in zip(*rows, strict=True)]


def test_rg_memory_tables_use_one_number_format_per_column() -> None:
    result = run_rg_memory_study(
        RGConfig(population_size=4, fast_rates=(1.0, 2.0), times=(0.05, 0.2)),
        RGMemoryConfig(intervals=16, quadrature_order=8),
    )
    rendered = {value.key: value.rendered for value in rg_memory_values(result)}
    fixed, scientific = (
        re.compile(r"-?\d+\.\d{6}"),
        re.compile(r"-?\d\.\d{4}e[+-]\d{2}"),
    )
    cases = _columns(rendered["rg_memory.table"])
    assert all(fixed.fullmatch(cell) for column in cases[1:3] for cell in column)
    assert all(scientific.fullmatch(cell) for column in cases[3:] for cell in column)
    nested = _columns(rendered["rg_memory.nested.table"])
    assert all(scientific.fullmatch(cell) for column in nested[1:] for cell in column)
    filtering = _columns(rendered["rg_memory.filtering.table"])
    assert all(re.fullmatch(r"\d+\.\d{4}", cell) for cell in filtering[1])
    assert all(
        scientific.fullmatch(cell) for column in filtering[2:] for cell in column
    )


def test_column_formats_are_exact_and_never_print_signed_zero() -> None:
    assert exact_decimals((0.0, 0.25)) == 2
    assert exact_decimals((0.0, 2.0, 8.0)) == 0
    assert exact_decimals((0.2, 0.5, 0.9)) == 1
    with pytest.raises(ValueError, match="decimals"):
        _ = exact_decimals((1 / 3,))
    assert fixed(-1e-9, 6) == "0.000000"
    assert fixed(-0.5, 2) == "\u22120.50"
