"""Portable, hash-bound output for an actually completed model-wide GNN audit."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile
from pydantic import TypeAdapter

from .gnn_audit_types import AllModelsAudit, AllModelsReport


def export_gnn_audit(result: AllModelsAudit, output: Path) -> AllModelsReport:
    """Write each actual numerical witness and bind it to the portable JSON report."""
    output.mkdir(parents=True, exist_ok=False)
    artifacts: list[tuple[str, str]] = []
    for record in result.models:
        destination = output / f"{Path(record.report.path).stem}.npz"
        np.savez_compressed(destination, allow_pickle=False, **dict(record.arrays))
        with destination.open("rb") as stream:
            archive: NpzFile[np.float64] = NpzFile(stream, allow_pickle=False)
            with archive:
                for name, values in record.arrays:
                    if not np.array_equal(archive[name], values):
                        raise ValueError(
                            f"GNN audit archive changed {record.report.path}:{name}"
                        )
        artifacts.append(
            (destination.name, sha256(destination.read_bytes()).hexdigest())
        )
    report = replace(result.report, artifacts=tuple(artifacts))
    _ = (output / "summary.json").write_bytes(
        TypeAdapter(AllModelsReport).dump_json(report, indent=2)
    )
    return report
