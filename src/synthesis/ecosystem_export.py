"""Typed, source-bound evidence export for a completed ecological population study."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile
from pydantic import TypeAdapter

from .ecosystem_config import EcosystemConfig
from .ecosystem_types import EcosystemResult, EcosystemSummary
from .gnn_runtime import ModelExecution, RuntimeReceipt
from .source_admission import SourceReceipt


@dataclass(frozen=True, slots=True)
class EcosystemExport:
    config: EcosystemConfig
    summary: EcosystemSummary
    source: SourceReceipt
    native: RuntimeReceipt
    execution: ModelExecution
    model_sha256: str
    arrays_sha256: str
    array_shapes: tuple[tuple[str, tuple[int, ...]], ...]
    local_sources: tuple[tuple[str, str], ...] = ()


def export_ecosystem(
    result: EcosystemResult,
    output: Path,
    *,
    local_sources: tuple[tuple[str, str], ...] = (),
) -> EcosystemExport:
    """Refuse occupied output, retain numerical arrays, and bind their actual bytes."""
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "arrays.npz"
    np.savez_compressed(archive, allow_pickle=False, **dict(result.arrays))
    # Verify a portable numerical archive, never pickle arbitrary Python values.
    with archive.open("rb") as stream:
        loaded: NpzFile[np.float64] = NpzFile(stream, allow_pickle=False)
        with loaded:
            for name, value in result.arrays:
                if not np.array_equal(loaded[name], value):
                    raise ValueError(f"Ecosystem archive changed array {name}")
    report = EcosystemExport(
        result.config,
        result.summary,
        result.source,
        result.native,
        result.execution,
        result.model_sha256,
        sha256(archive.read_bytes()).hexdigest(),
        tuple((name, values.shape) for name, values in result.arrays),
        local_sources,
    )
    _ = (output / "summary.json").write_bytes(
        TypeAdapter(EcosystemExport).dump_json(report, indent=2)
    )
    return report
