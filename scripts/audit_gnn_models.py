# /// script
# requires-python = ">=3.12"
# ///
"""Audit every GNN model in its own source-admitted production receipt epoch.

Run with PYTHONPATH=src uv run --frozen --no-sync python -m scripts.audit_gnn_models
in a governed test/reproduction launch. GNN_ROOT is required. The optional
FEP_GNN_AUDIT_OUTPUT_DIR must name a fresh directory. No package installation,
PyMDP substitution, unavailable-source fallback, or whole GNN pipeline is used.
"""

import os
from dataclasses import replace
from pathlib import Path

from synthesis.gnn_audit import audit_all_gnn_models
from synthesis.gnn_audit_export import export_gnn_audit
from synthesis.source_lineage import source_hashes


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = Path(
        os.environ.get(
            "FEP_GNN_AUDIT_OUTPUT_DIR",
            str(root / "output/revision/gnn-model-audit-20261105"),
        )
    )
    if output.exists():
        raise FileExistsError(f"GNN audit output must be fresh: {output}")
    initial = source_hashes(root)
    result = audit_all_gnn_models()
    if source_hashes(root) != initial:
        raise ValueError("Local sources changed during the GNN model audit")
    report = replace(result.report, local_sources=initial)
    _ = export_gnn_audit(replace(result, report=report), output)
    if source_hashes(root) != initial:
        raise ValueError("Local sources changed while exporting the GNN model audit")
    print(output / "summary.json")


if __name__ == "__main__":
    main()
