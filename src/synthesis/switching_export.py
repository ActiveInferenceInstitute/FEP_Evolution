"""Typed source-bound export of finite switching growth evidence."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile
from pydantic import TypeAdapter

from .gnn_runtime import ModelExecution, RuntimeReceipt
from .source_admission import SourceReceipt
from .switching_config import SwitchingConfig
from .switching_types import SwitchingResult, SwitchingSummary


@dataclass(frozen=True, slots=True)
class SwitchingExport:
    config: SwitchingConfig
    summary: SwitchingSummary
    source: SourceReceipt
    native: RuntimeReceipt
    execution: ModelExecution
    model_sha256: str
    comparator_execution: ModelExecution
    comparator_sha256: str
    comparator_identity: str
    arrays_sha256: str
    array_shapes: tuple[tuple[str, tuple[int, ...]], ...]
    local_sources: tuple[tuple[str, str], ...]


def export_switching(
    result: SwitchingResult,
    output: Path,
    *,
    local_sources: tuple[tuple[str, str], ...] = (),
) -> SwitchingExport:
    output.mkdir(parents=True, exist_ok=False)
    path = output / "arrays.npz"
    np.savez_compressed(path, allow_pickle=False, **dict(result.arrays))
    with path.open("rb") as stream:
        loaded: NpzFile[np.float64] = NpzFile(stream, allow_pickle=False)
        with loaded:
            for name, array in result.arrays:
                if not np.array_equal(loaded[name], array):
                    raise ValueError(f"Switching archive changed array {name}")
    receipt = SwitchingExport(
        result.config,
        result.summary,
        result.source,
        result.native,
        result.execution,
        result.model_sha256,
        result.comparator_execution,
        result.comparator_sha256,
        result.comparator_identity,
        sha256(path.read_bytes()).hexdigest(),
        tuple((name, array.shape) for name, array in result.arrays),
        local_sources,
    )
    _ = (output / "summary.json").write_bytes(
        TypeAdapter(SwitchingExport).dump_json(receipt, indent=2)
    )
    return receipt
