"""Typed, source-bound finite RG memory sidecar and verified non-pickle archive."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile
from pydantic import JsonValue, TypeAdapter

from .rg_memory_design import RGMemoryConfig, configuration_sha256
from .rg_memory_types import RGCaseSummary, RGMemoryResult
from .rg_study import RGConfig

SCOPE = "Finite stationary-conditional generator RG analogue; exact resolved identity includes signed initial forcing. Volterra integration is approximate and grid-checked. All data synthetic; not a reproduction of the 2023 particular-partition construction."


@dataclass(frozen=True, slots=True)
class RGMemoryExport:
    schema_version: int
    rg_config: RGConfig
    memory_config: RGMemoryConfig
    config_sha256: str
    cases: tuple[RGCaseSummary, ...]
    checks: tuple[tuple[str, float], ...]
    filter_model: dict[str, JsonValue]
    arrays_sha256: str
    array_shapes: tuple[tuple[str, tuple[int, ...]], ...]
    local_sources: tuple[tuple[str, str], ...]
    scope: str


def export_rg_memory(
    result: RGMemoryResult,
    output: Path,
    *,
    local_sources: tuple[tuple[str, str], ...] = (),
) -> RGMemoryExport:
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "arrays.npz"
    np.savez_compressed(archive, allow_pickle=False, **dict(result.arrays))
    with archive.open("rb") as stream:
        loaded: NpzFile[np.float64] = NpzFile(stream, allow_pickle=False)
        with loaded:
            for name, values in result.arrays:
                if not np.array_equal(values, loaded[name]):
                    raise ValueError("RG memory archive changed array " + name)
    receipt = RGMemoryExport(
        1,
        result.rg_config,
        result.memory_config,
        configuration_sha256(result.rg_config, result.memory_config),
        result.cases,
        result.checks,
        result.filter_model,
        sha256(archive.read_bytes()).hexdigest(),
        tuple((name, values.shape) for name, values in result.arrays),
        local_sources,
        SCOPE,
    )
    _ = (output / "summary.json").write_bytes(
        TypeAdapter(RGMemoryExport).dump_json(receipt, indent=2)
    )
    return receipt
