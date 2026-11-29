"""Retained synaptic and foraging archives for acceptance tests.

The archives are written by the production writers from the committed designs.
Synaptic fixtures condition with the closed-form reference of the native update
(`exact_conditioner`), so building them launches no GNN runner; the production
receipt's call count is declared to match the design. Foraging is the real study of
the committed table. Acceptance never infers; it replays what these files retain.
"""

import json
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from synthesis.foraging_report import (
    ForagingStudy,
    run_foraging_study,
    save_foraging_study,
)
from synthesis.model_audit_receipt import (
    OWNER,
    AdmittedSource,
    NativeExecution,
    NativeReceipt,
    SystemsReceipt,
)
from synthesis.source_admission import SourcePin
from synthesis.source_lineage import ROOT, source_hashes
from synthesis.synaptic_config import (
    SynapticStudyResult,
    load_synaptic_config,
    parse_authored_layout,
)
from synthesis.synaptic_crossed import run_synaptic_crossed, save_synaptic_crossed
from synthesis.synaptic_precision import parse_precision_source
from synthesis.synaptic_replay import expected_posterior_calls
from synthesis.synaptic_study import exact_conditioner, run_synaptic_study

STUDY_OUTPUTS = (
    "synaptic-study.npz",
    "synaptic-study.json",
    "synaptic-crossed.npz",
    "synaptic-crossed.json",
    "foraging-study.json",
    "foraging-study.npz",
)


@cache
def synaptic_reference() -> tuple[SynapticStudyResult, SynapticStudyResult]:
    config = load_synaptic_config(ROOT / "config/synaptic.json")
    source = ROOT / "models/synaptic_sequence.md"
    authored = (
        parse_authored_layout(source.read_text(encoding="utf-8")),
        sha256(source.read_bytes()).hexdigest(),
    )
    screen = ROOT / "models/synaptic_precision.md"
    learning = (
        parse_precision_source(screen.read_text(encoding="utf-8")),
        sha256(screen.read_bytes()).hexdigest(),
    )
    return (
        run_synaptic_study(
            config, authored=authored, condition=exact_conditioner, learning=learning
        ),
        run_synaptic_crossed(
            config, authored=authored, condition=exact_conditioner, learning=learning
        ),
    )


@cache
def foraging_reference() -> ForagingStudy:
    return run_foraging_study(ROOT)


def synaptic_execution() -> NativeExecution:
    """Declared native delta whose posterior count is the study design's."""
    config = load_synaptic_config(ROOT / "config/synaptic.json")
    return NativeExecution(
        model_sha256=sha256(b"declared synaptic fixture").hexdigest(),
        posterior_calls=expected_posterior_calls(config),
        action_score_calls=0,
    )


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write_study_evidence(output: Path, receipt: SystemsReceipt) -> SystemsReceipt:
    """Retain all six study artifacts and bind them in the receipt's outputs."""
    paired, crossed = synaptic_reference()
    for name, study in (("synaptic-study", paired),):
        np.savez_compressed(output / f"{name}.npz", allow_pickle=False, **study.arrays)
        _ = (output / f"{name}.json").write_text(
            json.dumps(study.summary, indent=2, allow_nan=False) + "\n"
        )
    save_synaptic_crossed(crossed, output)
    save_foraging_study(foraging_reference(), output)
    outputs = {**receipt.outputs}
    for relative in STUDY_OUTPUTS:
        outputs[relative] = digest(output / relative)
    return receipt.model_copy(update={"outputs": outputs})


def systems_receipt() -> SystemsReceipt:
    """Minimal portable receipt: source epoch and the synaptic native delta."""
    pin = TypeAdapter(dict[str, SourcePin]).validate_json(
        (ROOT / "config/upstream_sources.json").read_bytes()
    )["gnn"]
    assert pin.version is not None
    execution = synaptic_execution()
    source = AdmittedSource(
        root="/unavailable-gnn-checkout",
        revision=pin.revision,
        owners=tuple(pin.sha256.items()),
    )
    native = NativeReceipt(
        root=source.root,
        revision=source.revision,
        owner_sha256=pin.sha256[OWNER],
        jax_version="fixture",
        gnn_version=pin.version,
        models=(execution,),
        semantics="Declared checker fixture",
    )
    return SystemsReceipt(
        local_sources=dict(source_hashes()),
        outputs={},
        gnn=source,
        gnn_production=native,
        production_families={"synaptic": (execution,)},
    )
