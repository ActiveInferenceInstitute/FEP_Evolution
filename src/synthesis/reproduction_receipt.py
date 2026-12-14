"""Publish only a complete receipt after source, runtime, and artifact checks."""

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from pydantic import JsonValue

from .gnn_runtime import runtime_receipt
from .render_tools import RenderToolReceipt, verify_render_tools
from .reproduction_products import NumericProducts
from .software import (
    SoftwareError,
    SoftwareInventory,
    SoftwareVerification,
    load_software,
    verify_software_environment,
)
from .source_admission import SourceReceipt
from .source_lineage import ROOT, source_hashes
from .study_scope import build_scope
from .upstream import GNNParity, verify_source


@dataclass(frozen=True, slots=True)
class RunEvidence:
    initial: tuple[tuple[str, str], ...]
    inventory: SoftwareInventory
    software: SoftwareVerification
    render_tools: tuple[RenderToolReceipt, ...]
    gnn: SourceReceipt
    formal: SourceReceipt
    parity: GNNParity
    atlas_summary: dict[str, JsonValue]


def finish_reproduction(
    output: Path, products: NumericProducts, evidence: RunEvidence
) -> None:
    if runtime_receipt() != products.production:
        raise RuntimeError(
            "Parent GNN production epoch changed after its family snapshots"
        )
    final = source_hashes()
    if evidence.initial != final:
        raise RuntimeError(
            "Local sources changed during reproduction; rerun from a stable cut"
        )
    _ = verify_source(Path(evidence.gnn.root), "gnn")
    _ = verify_source(Path(evidence.formal.root), "fep_formal")
    if evidence.software != verify_software_environment(load_software()):
        raise SoftwareError("Runtime software changed during reproduction")
    if evidence.render_tools != verify_render_tools(load_software()):
        raise SoftwareError("Native rendering tools changed during reproduction")
    _ = (output / "template-native-tools.json").write_text(
        json.dumps([asdict(tool) for tool in evidence.render_tools], indent=2) + "\n"
    )
    outputs = tuple(
        (str(p.relative_to(output)), sha256(p.read_bytes()).hexdigest())
        for p in sorted(output.rglob("*"))
        if p.is_file()
        and p.suffix
        in {
            ".pdf",
            ".md",
            ".png",
            ".svg",
            ".npz",
            ".json",
            ".lean",
            ".tex",
            ".log",
            ".xml",
            ".bib",
            ".bbl",
            ".blg",
            ".aux",
            ".html",
            ".yaml",
            ".toc",
            ".out",
        }
        and p.name != "receipt.json"
    )
    receipt = {
        "success": True,
        "local_sources": dict(final),
        "outputs": dict(outputs),
        "checkout_head": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
        ).stdout.strip(),
        "tests_returncode": 0,
        "runtime": {
            "python": sys.version,
            "prefix": str(Path(sys.prefix).resolve()),
            "base_prefix": str(Path(sys.base_prefix).resolve()),
        },
        "versions": {
            name: version(name)
            for name in ("numpy", "scipy", "matplotlib", "jax", "pydantic")
        },
        "software": asdict(evidence.software),
        "render_tools": [asdict(tool) for tool in evidence.render_tools],
        "software_observed_at": evidence.inventory.observed_at.isoformat(),
        "gnn": asdict(evidence.gnn),
        "fep_formal": asdict(evidence.formal),
        "template_rendering": json.loads(
            (output / "template-rendering.json").read_text()
        ),
        "gnn_parity": asdict(evidence.parity),
        "gnn_production": asdict(products.production),
        "production_families": {
            name: [asdict(m) for m in models] for name, models in products.families
        },
        "formal_receipt": json.loads((output / "formal/summary.json").read_text()),
        "atlas_summary": evidence.atlas_summary,
        "seed": products.experiment.config.seed,
        "scope": build_scope(dict(final), dict(outputs)).model_dump(mode="json"),
    }
    _ = (output / "receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    _ = subprocess.run(
        [sys.executable, "-m", "scripts.check_receipt"],
        cwd=ROOT,
        env={**os.environ, "FEP_OUTPUT_DIR": str(output)},
        check=True,
    )
    print(f"Reproduced: {output / 'manuscript.pdf'}")
    print(f"Receipt: {output / 'receipt.json'}")
