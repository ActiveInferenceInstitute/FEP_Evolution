"""Reproduce finite generator-RG memory controls without running unrelated studies."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final
from uuid import uuid4

from synthesis.rg_memory_design import load_rg_memory_config
from synthesis.rg_memory_export import export_rg_memory
from synthesis.rg_memory_figures import write_rg_memory_figures
from synthesis.rg_memory_study import run_rg_memory_study
from synthesis.rg_study import load_rg_config
from synthesis.source_lineage import ROOT, source_hashes

FAILURE_RECEIPT: Final = "failure.json"


class _Arguments(argparse.Namespace):
    output_dir: Path | None = None


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--output-dir", type=Path)
    options = parser.parse_args(arguments, namespace=_Arguments())
    selected: Path | None = options.output_dir
    output = (selected or ROOT / "output" / ("rg-memory-" + str(uuid4()))).resolve()
    if output.exists():
        parser.error("output directory already exists; select a fresh destination")
    before = source_hashes()
    output.mkdir(parents=True, exist_ok=False)
    stage = "study"
    try:
        result = run_rg_memory_study(
            load_rg_config(ROOT / "config/renormalization.json"),
            load_rg_memory_config(ROOT / "config/rg_memory.json"),
        )
        stage = "export"
        _ = export_rg_memory(result, output / "rg-memory", local_sources=before)
        stage = "figures"
        _ = write_rg_memory_figures(result, output / "figures")
        stage = "source-integrity"
        if source_hashes() != before:
            raise RuntimeError("Scientific sources changed during the RG study")
    except (ArithmeticError, LookupError, OSError, RuntimeError, ValueError) as error:
        # A failed run keeps its partial products but must never read as fresh.
        receipt = {
            "schema_version": 1,
            "success": False,
            "stage": stage,
            "error_type": type(error).__name__,
            "error": str(error),
            "local_sources": before,
        }
        _ = (output / FAILURE_RECEIPT).write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"RG-memory run failed during {stage}: {error}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
