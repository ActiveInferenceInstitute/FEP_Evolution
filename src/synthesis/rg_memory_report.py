"""Manuscript values from retained finite RG memory evidence and actual configs."""

from collections.abc import Mapping

import numpy as np

from .manuscript import ManuscriptValue
from .probability import FloatArray, kl_divergence
from .rg_filtering import FILTER_CASES, FilterTerm
from .rg_hierarchy import NESTED_CASES, NESTED_TERMS, nested_semigroup_curves
from .rg_memory import maximum
from .rg_memory_entropy import entropy_summary
from .rg_memory_types import RGMemoryResult
from .rg_survival import SURVIVAL_CASES, SurvivalTerm

ROUNDOFF = 1e-12


def _fixed(value: float) -> str:
    """Fixed six-decimal cell for a quantity column."""
    return f"{value:.6f}"


def _scientific(value: float, *, mask: bool = False) -> str:
    """Scientific cell for an error column; masked roundoff prints as exact zero."""
    return f"{0.0 if mask and abs(value) <= ROUNDOFF else value:.4e}"


def _single_value(label: str, values: FloatArray) -> float:
    flat = values.ravel()
    if not np.allclose(flat, flat.item(0), rtol=0, atol=ROUNDOFF):
        raise ValueError(f"{label} must take one value in the cancellation control")
    return flat.item(0)


def _masked_posterior_values(
    arrays: Mapping[str, FloatArray],
) -> tuple[ManuscriptValue, ...]:
    """Evidence and first-bin posteriors of the matching-evidence control."""
    masked = FILTER_CASES.index("Masked posterior")

    def joint(key: str) -> FloatArray:
        grid: FloatArray = np.take(np.take(arrays[key], [masked], axis=0), [0], axis=1)
        return grid.reshape(2, 2)

    exact, lifted = joint("filter_exact_joint"), joint("filter_reduced_joint")
    exact_evidence: FloatArray = np.sum(exact, axis=0)
    lifted_evidence: FloatArray = np.sum(lifted, axis=0)
    if not np.allclose(exact_evidence, lifted_evidence, rtol=0, atol=ROUNDOFF):
        raise ValueError("The cancellation control must match observation evidence")
    evidence = _single_value("Observation evidence", exact_evidence)
    true_first: FloatArray = np.take(exact, [0], axis=0).ravel() / exact_evidence
    lifted_row: FloatArray = np.take(lifted, [0], axis=0).ravel() / lifted_evidence
    lifted_first = _single_value("Reference-lift posterior", lifted_row)
    source = "rg-memory/arrays.npz:filter_exact_joint; filter_reduced_joint"
    crossed = ManuscriptValue(
        "rg_memory.filtering.crossed",
        str(masked),
        "src/synthesis/rg_filtering.py:FILTER_CASES before the masked control",
    )
    return (crossed,) + tuple(
        ManuscriptValue("rg_memory.filtering." + name, f"{value:.6g}", source)
        for name, value in (
            ("masked_evidence", evidence),
            ("masked_true_first", true_first.item(0)),
            ("masked_true_second", true_first.item(1)),
            ("masked_reference", lifted_first),
        )
    )


def rg_memory_values(result: RGMemoryResult) -> tuple[ManuscriptValue, ...]:
    values: list[ManuscriptValue] = []
    for name, value in result.checks:
        values.append(
            ManuscriptValue(
                "rg_memory." + name,
                f"{value:.6g}",
                "rg-memory/summary.json:checks." + name,
            )
        )
    examples = dict(result.arrays)["nested_semigroup_" + NESTED_TERMS[0]].shape[0]
    if examples != len(NESTED_CASES):
        raise ValueError("Nested-semigroup arrays do not cover the declared examples")
    values.append(
        ManuscriptValue(
            "rg_memory.nested_examples",
            str(len(NESTED_CASES)),
            "src/synthesis/rg_hierarchy.py:NESTED_CASES",
        )
    )
    settings = ["| Setting | Value |", "|---|---|"]
    for name, rendered in (
        ("Fine Moran census", str(result.rg_config.population_size)),
        ("Clock scale per stage", f"{result.rg_config.time_scale:g}"),
        ("Coarse integration intervals", str(result.memory_config.intervals)),
        ("Refined integration intervals", str(2 * result.memory_config.intervals)),
        ("Gauss–Legendre order", str(result.memory_config.quadrature_order)),
        (
            "Laplace parameters",
            "; ".join(f"{v:g}" for v in result.memory_config.laplace_parameters),
        ),
        ("Initial-slip perturbation", f"{result.memory_config.initial_slip_epsilon:g}"),
        ("Maximum fine states", str(result.memory_config.max_fine_states)),
        ("Maximum coarse stop time", f"{result.memory_config.max_time:g}"),
        ("Rate × time bound", f"{result.memory_config.rate_time_bound:g}"),
    ):
        settings.append(f"| {name} | {rendered} |")
    values.append(
        ManuscriptValue(
            "rg_memory.configuration",
            "\n".join(settings),
            "config/renormalization.json; config/rg_memory.json",
        )
    )
    rows = [
        "| Case | Memory at zero | Initial forcing | Volterra TV | Omit forcing TV | Schur error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    case_labels = {"heterogeneous": "unequal rates"}
    for case in result.cases:
        label = case_labels.get(case.case, case.case.replace("_", " "))
        rows.append(
            f"| {label} | {_fixed(case.memory_at_zero)} | {_fixed(case.forcing_at_zero)} | {_scientific(case.volterra_refined_tv)} | {_scientific(case.omitted_forcing_tv)} | {_scientific(case.resolvent_error)} |"
        )
        for name, value in (
            ("memory_at_zero", case.memory_at_zero),
            ("forcing_at_zero", case.forcing_at_zero),
            ("quadrature_identity_error", case.quadrature_identity_error),
            ("volterra_coarse_tv", case.volterra_coarse_tv),
            ("volterra_refined_tv", case.volterra_refined_tv),
            ("omitted_forcing_tv", case.omitted_forcing_tv),
            ("markov_tv", case.markov_tv),
            ("resolvent_error", case.resolvent_error),
            ("resolvent_markov_gap", case.resolvent_markov_gap),
        ):
            values.append(
                ManuscriptValue(
                    f"rg_memory.{case.case}.{name}",
                    f"{value:.6g}",
                    f"rg-memory/summary.json:cases.{case.case}.{name}",
                )
            )
    values.append(
        ManuscriptValue(
            "rg_memory.table", "\n".join(rows), "rg-memory/summary.json:cases"
        )
    )
    arrays = dict(result.arrays)
    curves = nested_semigroup_curves(arrays)
    residuals = arrays["nested_lumpability"]
    labels = (
        "Independent",
        "Coupled scales",
        "Middle fails",
        "Moran bins",
    )
    nested = [
        "| Hierarchy | First rate defect | Final rate defect | Direct TV | Fine TV | Middle TV |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for index, (name, label) in enumerate(zip(NESTED_CASES, labels, strict=True)):
        rates = (residuals.item((index, 0)), residuals.item((index, 1)))
        defects = _case_maxima(curves, index)
        row = " | ".join(_scientific(metric) for metric in (*rates, *defects))
        nested.append(f"| {label} | {row} |")
        for term, defect in zip(NESTED_TERMS, defects, strict=True):
            values.append(
                ManuscriptValue(
                    f"rg_memory.nested.{name}.{term}_tv",
                    f"{defect:.6g}",
                    "rg-memory/arrays.npz:nested_semigroup_" + term,
                )
            )
    values.append(
        ManuscriptValue(
            "rg_memory.nested.table", "\n".join(nested), "rg-memory/arrays.npz"
        )
    )
    values.extend(
        ManuscriptValue(
            "rg_memory.entropy." + name,
            f"{value:.6g}",
            "rg-memory/arrays.npz:entropy_budget; entropy_times",
        )
        for name, value in entropy_summary(arrays).items()
    )
    budget = arrays["filter_budget"]
    first_lag = arrays["filter_times"].item(1)
    rows = [
        "| Control | Coarse lag | Joint | Forecast | Emission | Evidence | Posterior |",
        "|:------------------------|----------:|-------------:|-------------:|-------------:|-------------:|-------------:|",
    ]
    for case, label in enumerate(FILTER_CASES):
        index = 0 if case == 4 else 1
        clock = 0.0 if index == 0 else first_lag
        terms = (budget.item((case, index, int(term))) for term in FilterTerm)
        numbers = " | ".join(_scientific(value, mask=True) for value in terms)
        rows.append(f"| {label} | {clock:.4f} | {numbers} |")
    values.extend(
        (
            ManuscriptValue(
                "rg_memory.filtering.table",
                "\n".join(rows),
                "rg-memory/arrays.npz:filter_budget",
            ),
            ManuscriptValue(
                "rg_memory.filtering.masked_posterior",
                f"{budget.item((4, 0, int(FilterTerm.POSTERIOR))):.6g}",
                "rg-memory/arrays.npz:filter_budget",
            ),
        )
    )
    values.extend(_masked_posterior_values(arrays))
    exact = arrays["survival_exact_law"]
    reduced = arrays["survival_reduced_law"]
    errors = arrays["survival_budget"]
    rows = [
        "| Start in bin A | Fine survival | Coarse survival | Fine B if alive | Coarse B if alive |",
        "|:----------------------|-----------:|-----------:|------------:|------------:|",
    ]
    for case, label in enumerate(SURVIVAL_CASES):
        fine_mass = 1 - exact.item((case, 2, 2))
        coarse_mass = 1 - reduced.item((case, 2, 2))
        fine_conditional = exact.item((case, 2, 1)) / fine_mass
        coarse_conditional = reduced.item((case, 2, 1)) / coarse_mass
        rows.append(
            f"| {label} | {fine_mass:.4f} | {coarse_mass:.4f} | {fine_conditional:.4f} | {coarse_conditional:.4f} |"
        )
    values.append(
        ManuscriptValue(
            "rg_memory.survival.table",
            "\n".join(rows),
            "rg-memory/arrays.npz:survival_exact_law; survival_reduced_law",
        )
    )
    for label, term in (
        ("evidence", SurvivalTerm.EVIDENCE),
        ("conditional", SurvivalTerm.CONDITIONAL),
    ):
        values.append(
            ManuscriptValue(
                "rg_memory.survival.high_" + label,
                f"{errors.item((1, 2, int(term))):.5g}",
                "rg-memory/arrays.npz:survival_budget",
            )
        )
    for label, term in (
        ("evidence", SurvivalTerm.EVIDENCE),
        ("conditional", SurvivalTerm.CONDITIONAL),
    ):
        value = errors.item((3, 2, int(term)))
        values.append(
            ManuscriptValue(
                "rg_memory.survival.matched_" + label,
                f"{value:.5g}" if abs(value) > 1e-12 else "0",
                "rg-memory/arrays.npz:survival_budget",
            )
        )
    fine: FloatArray = exact[4, 2, :2]
    lagged: FloatArray = arrays["survival_lagged_law"][4, 2, :2]
    iterated: FloatArray = reduced[4, 2, :2]
    evidence = float(np.sum(fine))
    cycle_fine_conditional: FloatArray = fine / evidence
    cycle_iterated_conditional: FloatArray = iterated / float(np.sum(iterated))
    conditional_difference: FloatArray = np.abs(
        cycle_fine_conditional - cycle_iterated_conditional
    )
    preparation_at_two: FloatArray = np.take(
        np.take(arrays["survival_preparation_defect"], [4], axis=0), [2], axis=1
    ).reshape(2, 4)
    total_at_two: FloatArray = np.take(
        np.take(arrays["survival_total_defect"], [4], axis=0), [2], axis=1
    ).reshape(2, 4)
    cycle_values = {
        "evidence": evidence,
        "fine_bin_b": fine.item(1) / evidence,
        "lagged_bin_b": lagged.item(1) / float(np.sum(lagged)),
        "iterated_bin_b": iterated.item(1) / float(np.sum(iterated)),
        "conditional_tv": 0.5
        * sum(
            conditional_difference.item(i) for i in range(conditional_difference.size)
        ),
        "conditional_kl": kl_divergence(
            cycle_fine_conditional, cycle_iterated_conditional
        ),
        "joint_kl": errors.item(4, 2, int(SurvivalTerm.JOINT)),
        "evidence_kl": errors.item(4, 2, int(SurvivalTerm.EVIDENCE)),
        "lagged_defect": maximum(preparation_at_two),
        "iterated_defect": maximum(total_at_two),
    }
    for name, value in cycle_values.items():
        values.append(
            ManuscriptValue(
                "rg_memory.survival.cycle." + name,
                f"{value:.6g}" if abs(value) > 1e-12 else "0",
                "rg-memory/arrays.npz:survival_exact_law; survival_lagged_law; survival_reduced_law; survival_budget; survival_preparation_defect; survival_total_defect",
            )
        )
    return tuple(values)


def _case_maxima(curves: Mapping[str, FloatArray], index: int) -> tuple[float, ...]:
    row: FloatArray
    maxima: list[float] = []
    for term in NESTED_TERMS:
        row = np.take(curves[term], [index], axis=0)
        maxima.append(float(np.max(row)))
    return tuple(maxima)
