"""Portable source/configuration and actual NPZ custody for finite RG memory."""

from pathlib import Path
from typing import Literal

import numpy as np
from numpy.lib.npyio import NpzFile
from pydantic import JsonValue

from .model_audit_receipt import Digest, Evidence, SystemsReceipt, check_bound_artifact
from .probability import FloatArray
from .rg_filter_model import FILTER_MODEL, ledger_identity
from .rg_memory_design import RGMemoryConfig, configuration_sha256
from .rg_memory_evidence import rg_array_shapes, validate_rg_arrays
from .rg_memory_export import SCOPE
from .rg_memory_types import RGCaseSummary
from .rg_study import RGConfig
from .source_lineage import ROOT


class RGMemoryReceipt(Evidence):
    schema_version: Literal[1]
    rg_config: RGConfig
    memory_config: RGMemoryConfig
    config_sha256: Digest
    cases: tuple[RGCaseSummary, ...]
    checks: tuple[tuple[str, float], ...]
    filter_model: dict[str, JsonValue]
    arrays_sha256: Digest
    array_shapes: tuple[tuple[str, tuple[int, ...]], ...]
    local_sources: tuple[tuple[str, Digest], ...]
    scope: str


def check_rg_memory(output: Path, receipt: SystemsReceipt, root: Path = ROOT) -> None:
    relative = "rg-memory/summary.json"
    if relative not in receipt.outputs:
        raise RuntimeError("Missing RG memory summary")
    check_bound_artifact(output, relative, receipt.outputs[relative], receipt)
    study = RGMemoryReceipt.model_validate_json((output / relative).read_bytes())
    if study.scope != SCOPE:
        raise RuntimeError("Study scope mismatch for " + relative)
    config = RGConfig.model_validate_json(
        (root / "config/renormalization.json").read_bytes()
    )
    settings = RGMemoryConfig.model_validate_json(
        (root / "config/rg_memory.json").read_bytes()
    )
    _ = settings.checked_parameters()
    if (
        study.rg_config != config
        or study.memory_config != settings
        or study.config_sha256 != configuration_sha256(config, settings)
    ):
        raise RuntimeError("RG memory selected configuration/hash mismatch")
    if (
        len(dict(study.local_sources)) != len(study.local_sources)
        or dict(study.local_sources) != receipt.local_sources
    ):
        raise RuntimeError("RG memory local source epoch mismatch")
    source = "models/" + FILTER_MODEL
    bound = receipt.local_sources.get(source)
    if (
        bound is None
        or study.filter_model.get("file") != source
        or study.filter_model.get("file_sha256") != bound
        or study.filter_model.get("table_identity")
        != ledger_identity(study.filter_model)
    ):
        raise RuntimeError(
            "RG filter channels are not bound to the authored GNN model file"
        )
    expected_checks = {
        "projection_error",
        "quadrature_identity_error",
        "quadrature_refinement_error",
        "resolvent_error",
        "initial_resolvent_error",
        "lifted_initial_forcing_error",
        "initial_slip_analytic_forcing_error",
        "initial_slip_analytic_law_error",
        "exact_memory_error",
        "exact_initial_forcing_error",
        "lift_invariant_memory_error",
        "hierarchy_composition_error",
        "hierarchy_common_clock_error",
        "nested_semigroup_identity_error",
        "nested_semigroup_exact_error",
        "nested_final_closure_error",
        "entropy_chain_rule_error",
        "entropy_fine_increase",
        "entropy_control_increase",
        "entropy_lift_hidden_error",
        "entropy_slip_analytic_error",
        "filter_forecast_chain_error",
        "filter_evidence_chain_error",
        "filter_block_emission_error",
        "filter_closed_forecast_error",
        "filter_masked_evidence_error",
        "survival_chain_error",
        "survival_closed_error",
        "survival_rational_error",
        "survival_matched_readout_error",
        "survival_matched_evidence_error",
        "survival_protocol_decomposition_error",
        "survival_cycle_oracle_error",
        "survival_cycle_fixed_lag_error",
        "survival_cycle_iteration_error",
        "survival_cycle_information_error",
    }
    checks = dict(study.checks)
    if (
        set(checks) != expected_checks
        or len(checks) != len(study.checks)
        or any(not 0 <= value <= 1e-8 for value in checks.values())
    ):
        raise RuntimeError("RG memory identity/control residual failed")
    cases = {case.case: case for case in study.cases}
    if tuple(case.case for case in study.cases) != (
        "exact",
        "heterogeneous",
        "initial_slip",
        "moran",
    ):
        raise RuntimeError("RG memory closure-class controls are incomplete")
    for name, case in cases.items():
        expected_n = config.population_size + 1 if name == "moran" else 4
        identity_errors = (
            case.projection_error,
            case.lifted_forcing_error,
            case.quadrature_identity_error,
            case.quadrature_refinement_error,
            case.resolvent_error,
            case.initial_resolvent_error,
        )
        if any(not 0 <= value <= 1e-8 for value in identity_errors):
            raise RuntimeError("RG memory per-case identity residual failed")
        if (
            case.fine_states != expected_n
            or case.coarse_states != 2
            or case.volterra_refined_tv < 0
            or case.volterra_refined_tv > case.volterra_coarse_tv + 1e-10
        ):
            raise RuntimeError(
                "RG memory state carriers or Volterra refinement mismatch"
            )
    slip = cases["initial_slip"]
    if (
        slip.memory_at_zero > 1e-8
        or slip.lift_invariance_defect > 1e-8
        or slip.forcing_at_zero <= 0
        or slip.strong_closure_defect <= 0
        or slip.omitted_forcing_tv <= 0
    ):
        raise RuntimeError("RG memory initial-slip counterexample was lost")
    archive = "rg-memory/arrays.npz"
    check_bound_artifact(output, archive, study.arrays_sha256, receipt)
    shapes = dict(study.array_shapes)
    if len(shapes) != len(study.array_shapes):
        raise RuntimeError("Duplicate RG memory array evidence")
    if shapes != rg_array_shapes(config, settings):
        raise RuntimeError(
            "RG memory archive roster/shapes do not match the selected schema"
        )
    with (output / archive).open("rb") as stream:
        loaded: NpzFile[np.float64] = NpzFile(stream, allow_pickle=False)
        with loaded:
            if set(loaded.files) != set(shapes):
                raise RuntimeError("RG memory actual archive roster mismatch")
            arrays: dict[str, FloatArray] = {
                name: loaded[name] for name in loaded.files
            }
            for name in loaded.files:
                values: FloatArray = loaded[name]
                if (
                    values.shape != shapes[name]
                    or values.dtype != np.dtype(np.float64)
                    or not np.all(np.isfinite(values))
                ):
                    raise RuntimeError(
                        "RG memory actual array shape/dtype/finite contract failed"
                    )
    validate_rg_arrays(arrays, config, settings, study.cases, checks)
