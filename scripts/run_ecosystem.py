# /// script
# requires-python = ">=3.12"
# ///
"""Run only through the project's governed, frozen environment.

Example: PYTHONPATH=src uv run --frozen --no-sync python -m scripts.run_ecosystem
GNN_ROOT admits the exact configured source. FEP_ECOSYSTEM_OUTPUT_DIR selects a
fresh output directory; FEP_ECOSYSTEM_CONFIG may select an explicit JSON design.
"""

import os
from pathlib import Path

from synthesis.ecosystem import run_ecosystem
from synthesis.ecosystem_config import DEFAULT_ECOSYSTEM, load_ecosystem_config
from synthesis.ecosystem_export import export_ecosystem
from synthesis.ecosystem_figures import write_ecosystem_figures
from synthesis.source_lineage import source_hashes


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = Path(
        os.environ.get(
            "FEP_ECOSYSTEM_OUTPUT_DIR", str(root / "output/revision/ecosystem-20261105")
        )
    )
    if output.exists():
        raise FileExistsError(f"Ecological output must be fresh: {output}")
    config = load_ecosystem_config(
        Path(os.environ.get("FEP_ECOSYSTEM_CONFIG", str(DEFAULT_ECOSYSTEM)))
    )
    initial = source_hashes(root)
    result = run_ecosystem(config)
    if source_hashes(root) != initial:
        raise ValueError(
            "Local sources changed during ecological population simulation"
        )
    _ = export_ecosystem(result, output, local_sources=initial)
    _ = write_ecosystem_figures(result, output / "figures")
    if source_hashes(root) != initial:
        raise ValueError(
            "Local sources changed while exporting ecological population evidence"
        )
    print(output / "summary.json")


if __name__ == "__main__":
    main()
