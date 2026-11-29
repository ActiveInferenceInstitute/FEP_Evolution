"""Portable RG evidence rejects rehashed configuration, control and NPZ corruption."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from numpy.lib.npyio import NpzFile
from pydantic import JsonValue

from synthesis.model_audit_receipt import AdmittedSource, NativeReceipt, SystemsReceipt
from synthesis.probability import FloatArray
from synthesis.rg_filter_model import FILTER_MODEL, MODELS
from synthesis.rg_memory_acceptance import RGMemoryReceipt, check_rg_memory
from synthesis.rg_memory_design import RGMemoryConfig
from synthesis.rg_memory_export import export_rg_memory
from synthesis.rg_memory_study import run_rg_memory_study
from synthesis.rg_study import RGConfig


@pytest.fixture
def memory_output(tmp_path: Path) -> tuple[Path, Path, SystemsReceipt]:
    config = RGConfig(times=(0.13, 0.51), population_size=4)
    settings = RGMemoryConfig(intervals=16, quadrature_order=16)
    root, output = tmp_path / "source", tmp_path / "output"
    (root / "config").mkdir(parents=True)
    _ = (root / "config/renormalization.json").write_text(config.model_dump_json())
    _ = (root / "config/rg_memory.json").write_text(settings.model_dump_json())
    sources = tuple(
        (name, sha256((root / name).read_bytes()).hexdigest())
        for name in ("config/renormalization.json", "config/rg_memory.json")
    ) + (
        (
            "models/" + FILTER_MODEL,
            sha256((MODELS / FILTER_MODEL).read_bytes()).hexdigest(),
        ),
    )
    _ = export_rg_memory(
        run_rg_memory_study(config, settings),
        output / "rg-memory",
        local_sources=sources,
    )
    source = AdmittedSource(
        root="unused-by-deterministic-rg-check", revision="0" * 40, owners=()
    )
    native = NativeReceipt(
        root=source.root,
        revision=source.revision,
        owner_sha256="0" * 64,
        jax_version="fixture-unused",
        models=(),
        gnn_version="fixture-unused",
        semantics="No native execution is claimed by this deterministic RG fixture.",
    )
    outputs = {
        str(path.relative_to(output)): sha256(path.read_bytes()).hexdigest()
        for path in output.rglob("*")
        if path.is_file()
    }
    return (
        root,
        output,
        SystemsReceipt(
            local_sources=dict(sources),
            outputs=outputs,
            gnn=source,
            gnn_production=native,
            production_families={},
        ),
    )


def test_actual_rg_sidecar_and_numerical_headers_pass_without_running_inference(
    memory_output: tuple[Path, Path, SystemsReceipt],
) -> None:
    root, output, receipt = memory_output
    check_rg_memory(output, receipt, root)


def test_rehashed_control_cannot_erase_nonzero_initial_forcing(
    memory_output: tuple[Path, Path, SystemsReceipt],
) -> None:
    root, output, receipt = memory_output
    path = output / "rg-memory/summary.json"
    study = RGMemoryReceipt.model_validate_json(path.read_bytes())
    cases = tuple(
        case.model_copy(update={"forcing_at_zero": 0.0})
        if case.case == "initial_slip"
        else case
        for case in study.cases
    )
    _ = path.write_text(study.model_copy(update={"cases": cases}).model_dump_json())
    receipt = receipt.model_copy(
        update={
            "outputs": {
                **receipt.outputs,
                "rg-memory/summary.json": sha256(path.read_bytes()).hexdigest(),
            }
        }
    )
    with pytest.raises(RuntimeError, match="counterexample"):
        check_rg_memory(output, receipt, root)


def test_rehashed_nonfinite_archive_cannot_pass_by_updating_all_digests(
    memory_output: tuple[Path, Path, SystemsReceipt],
) -> None:
    root, output, receipt = memory_output
    path = output / "rg-memory/summary.json"
    study = RGMemoryReceipt.model_validate_json(path.read_bytes())
    result = run_rg_memory_study(study.rg_config, study.memory_config)
    arrays = {name: values.copy() for name, values in result.arrays}
    arrays["exact_G"].flat[0] = np.nan
    archive = output / "rg-memory/arrays.npz"
    np.savez_compressed(archive, allow_pickle=False, **arrays)
    digest = sha256(archive.read_bytes()).hexdigest()
    _ = path.write_text(
        study.model_copy(update={"arrays_sha256": digest}).model_dump_json()
    )
    receipt = receipt.model_copy(
        update={
            "outputs": {
                **receipt.outputs,
                "rg-memory/arrays.npz": digest,
                "rg-memory/summary.json": sha256(path.read_bytes()).hexdigest(),
            }
        }
    )
    with pytest.raises(RuntimeError, match="finite contract"):
        check_rg_memory(output, receipt, root)


def test_selected_configuration_and_local_source_epoch_are_required(
    memory_output: tuple[Path, Path, SystemsReceipt],
) -> None:
    root, output, receipt = memory_output
    path = output / "rg-memory/summary.json"
    study = RGMemoryReceipt.model_validate_json(path.read_bytes())
    _ = path.write_text(
        study.model_copy(update={"config_sha256": "0" * 64}).model_dump_json()
    )
    changed = receipt.model_copy(
        update={
            "outputs": {
                **receipt.outputs,
                "rg-memory/summary.json": sha256(path.read_bytes()).hexdigest(),
            }
        }
    )
    with pytest.raises(RuntimeError, match="configuration/hash"):
        check_rg_memory(output, changed, root)
    _ = path.write_text(
        study.model_copy(update={"local_sources": ()}).model_dump_json()
    )
    changed = receipt.model_copy(
        update={
            "outputs": {
                **receipt.outputs,
                "rg-memory/summary.json": sha256(path.read_bytes()).hexdigest(),
            }
        }
    )
    with pytest.raises(RuntimeError, match="source epoch"):
        check_rg_memory(output, changed, root)


def _rehash_archive(
    output: Path, receipt: SystemsReceipt, arrays: dict[str, FloatArray]
) -> SystemsReceipt:
    archive = output / "rg-memory/arrays.npz"
    np.savez_compressed(archive, allow_pickle=False, **arrays)
    digest = sha256(archive.read_bytes()).hexdigest()
    path = output / "rg-memory/summary.json"
    study = RGMemoryReceipt.model_validate_json(path.read_bytes())
    updated = study.model_copy(
        update={
            "arrays_sha256": digest,
            "array_shapes": tuple(
                (name, values.shape) for name, values in arrays.items()
            ),
        }
    )
    _ = path.write_text(updated.model_dump_json())
    return receipt.model_copy(
        update={
            "outputs": {
                **receipt.outputs,
                "rg-memory/arrays.npz": digest,
                "rg-memory/summary.json": sha256(path.read_bytes()).hexdigest(),
            }
        }
    )


def _retained_arrays(output: Path) -> dict[str, FloatArray]:
    with (output / "rg-memory/arrays.npz").open("rb") as stream:
        archive: NpzFile[np.float64] = NpzFile(stream, allow_pickle=False)
        with archive:
            return {name: archive[name].copy() for name in archive.files}


def test_rehashed_archive_cannot_omit_required_transfer_evidence(
    memory_output: tuple[Path, Path, SystemsReceipt],
) -> None:
    root, output, receipt = memory_output
    arrays = _retained_arrays(output)
    del arrays["initial_slip_initial_resolvent_factored"]
    changed = _rehash_archive(output, receipt, arrays)
    with pytest.raises(RuntimeError, match="roster/shapes"):
        check_rg_memory(output, changed, root)


@pytest.mark.parametrize(
    "name",
    [
        "heterogeneous_B",
        "heterogeneous_schur_resolvent",
        "initial_slip_analytic_difference",
        "moran_higher_memory_convolution",
        "nested_semigroup_fine_hidden",
        "nested_semigroup_intermediate_hidden",
        "entropy_budget",
        "survival_exact_law",
        "survival_budget",
        "survival_lagged_kernel",
        "survival_iteration_defect",
        "survival_cycle_path_oracle",
    ],
)
def test_rehashed_finite_arrays_must_satisfy_their_claimed_identities(
    memory_output: tuple[Path, Path, SystemsReceipt],
    name: str,
) -> None:
    root, output, receipt = memory_output
    arrays = _retained_arrays(output)
    arrays[name].flat[0] += 0.125
    changed = _rehash_archive(output, receipt, arrays)
    with pytest.raises(RuntimeError, match="algebraic/analytic|derived from arrays"):
        check_rg_memory(output, changed, root)


def test_rehashed_refinement_summary_cannot_manufacture_a_coarse_error(
    memory_output: tuple[Path, Path, SystemsReceipt],
) -> None:
    root, output, receipt = memory_output
    path = output / "rg-memory/summary.json"
    study = RGMemoryReceipt.model_validate_json(path.read_bytes())
    cases = tuple(
        case.model_copy(update={"volterra_coarse_tv": case.volterra_coarse_tv + 1.0})
        if case.case == "heterogeneous"
        else case
        for case in study.cases
    )
    _ = path.write_text(study.model_copy(update={"cases": cases}).model_dump_json())
    changed = receipt.model_copy(
        update={
            "outputs": {
                **receipt.outputs,
                "rg-memory/summary.json": sha256(path.read_bytes()).hexdigest(),
            }
        }
    )
    with pytest.raises(RuntimeError, match="derived from arrays"):
        check_rg_memory(output, changed, root)


@pytest.mark.parametrize("field", ["file_sha256", "table_identity", "A_hidden"])
def test_filter_model_ledger_must_match_the_authored_file(
    memory_output: tuple[Path, Path, SystemsReceipt], field: str
) -> None:
    root, output, receipt = memory_output
    path = output / "rg-memory/summary.json"
    study = RGMemoryReceipt.model_validate_json(path.read_bytes())
    edited = dict(study.filter_model)
    replacement: JsonValue = "0" * 64
    if field == "A_hidden":
        replacement = [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]]
    edited[field] = replacement
    _ = path.write_text(
        study.model_copy(update={"filter_model": edited}).model_dump_json()
    )
    receipt = receipt.model_copy(
        update={
            "outputs": {
                **receipt.outputs,
                "rg-memory/summary.json": sha256(path.read_bytes()).hexdigest(),
            }
        }
    )
    with pytest.raises(RuntimeError, match="authored GNN model file"):
        check_rg_memory(output, receipt, root)


def test_receipt_without_the_filter_model_source_is_rejected(
    memory_output: tuple[Path, Path, SystemsReceipt],
) -> None:
    root, output, receipt = memory_output
    sources = {
        name: value
        for name, value in receipt.local_sources.items()
        if name != "models/" + FILTER_MODEL
    }
    path = output / "rg-memory/summary.json"
    study = RGMemoryReceipt.model_validate_json(path.read_bytes())
    edited = {k: v for k, v in study.filter_model.items() if k != "file_sha256"}
    kept = tuple(item for item in study.local_sources if item[0] in sources)
    _ = path.write_text(
        study.model_copy(
            update={"filter_model": edited, "local_sources": kept}
        ).model_dump_json()
    )
    outputs = {
        **receipt.outputs,
        "rg-memory/summary.json": sha256(path.read_bytes()).hexdigest(),
    }
    broken = receipt.model_copy(update={"local_sources": sources, "outputs": outputs})
    with pytest.raises(RuntimeError, match="authored GNN model file"):
        check_rg_memory(output, broken, root)
