"""Tampered synaptic and foraging archives are rejected by retained-evidence replay."""

import json
import os
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from synthesis import synaptic_replay
from synthesis.foraging_models import ForagingModelResults
from synthesis.model_audit_receipt import NativeExecution, SystemsReceipt
from synthesis.probability import FloatArray
from synthesis.source_lineage import ROOT
from synthesis.study_acceptance import check_foraging, check_studies
from synthesis.synaptic_config import load_synaptic_config
from synthesis.synaptic_crossed import crossed_summary
from synthesis.synaptic_precision import PrecisionLayout, parse_precision_source
from synthesis.synaptic_replay import check_synaptic
from synthesis.synaptic_study import exact_conditioner, paired_summary
from tests.replay_fixtures import (
    STUDY_OUTPUTS,
    digest,
    synaptic_execution,
    systems_receipt,
    write_study_evidence,
)

Mutation = Callable[[dict[str, FloatArray]], None]
PAIRED = "synaptic-study"
CROSSED = "synaptic-crossed"
REJECTED = "Synaptic replay rejected"
REFERENCE = exact_conditioner
"""Conditioner of the bounded reruns: the closed-form update the fixtures are built with."""


@pytest.fixture
def retained(tmp_path: Path) -> tuple[Path, SystemsReceipt]:
    return tmp_path, write_study_evidence(tmp_path, systems_receipt())


def _bind(receipt: SystemsReceipt, output: Path, *names: str) -> SystemsReceipt:
    outputs = {**receipt.outputs, **{name: digest(output / name) for name in names}}
    return receipt.model_copy(update={"outputs": outputs})


def _rewrite(
    output: Path, receipt: SystemsReceipt, stem: str, change: Mutation
) -> SystemsReceipt:
    """Alter retained arrays and re-hash them, so only the replay can object."""
    path = output / f"{stem}.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    change(arrays)
    np.savez_compressed(path, allow_pickle=False, **arrays)
    return _bind(receipt, output, f"{stem}.npz")


def _edit_summary(
    output: Path,
    receipt: SystemsReceipt,
    relative: str,
    change: Callable[[dict[str, object]], None],
) -> SystemsReceipt:
    document = json.loads((output / relative).read_text())
    change(document)
    _ = (output / relative).write_text(json.dumps(document, indent=2) + "\n")
    return _bind(receipt, output, relative)


def test_retained_studies_are_accepted(retained: tuple[Path, SystemsReceipt]) -> None:
    output, receipt = retained
    check_studies(output, receipt, condition=REFERENCE)


@pytest.mark.parametrize("relative", STUDY_OUTPUTS)
def test_changed_bytes_are_rejected_by_every_study_artifact(
    retained: tuple[Path, SystemsReceipt], relative: str
) -> None:
    output, receipt = retained
    path = output / relative
    _ = path.write_bytes(path.read_bytes() + b"changed bytes")
    with pytest.raises(RuntimeError, match="hash/path mismatch"):
        check_studies(output, receipt)


def test_unbound_synaptic_artifact_is_rejected(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = retained
    outputs = {k: v for k, v in receipt.outputs.items() if k != "synaptic-crossed.npz"}
    with pytest.raises(RuntimeError, match="not bound"):
        check_synaptic(output, receipt.model_copy(update={"outputs": outputs}))


def _flip_relocation(arrays: dict[str, FloatArray]) -> None:
    arrays["relocation_mask"][0, 0, 0, 0] = 1 - arrays["relocation_mask"][0, 0, 0, 0]


def _shift_proposal(arrays: dict[str, FloatArray]) -> None:
    arrays["relocation_proposals"][0, 0, 0] = (
        arrays["relocation_proposals"][0, 0, 0] + 1
    ) % 5


def _fixed_arm_moves(arrays: dict[str, FloatArray]) -> None:
    arrays["assignments"][1, 0, 1, 0] = (arrays["assignments"][1, 0, 1, 0] + 1) % 5


def _inflate_precision(arrays: dict[str, FloatArray]) -> None:
    arrays["log_precision"][1, 0, 0, 0] += 10.0


def _shift_snapshot(arrays: dict[str, FloatArray]) -> None:
    arrays["first_observations"][0, 0] += 0.5


def _raise_wave(arrays: dict[str, FloatArray]) -> None:
    arrays["phase_activity"][0, 0] += 0.1


def _wrong_alignment(arrays: dict[str, FloatArray]) -> None:
    arrays["cyclic_alignment"][0, 0, 0] += 0.05


def _break_belief(arrays: dict[str, FloatArray]) -> None:
    arrays["final_beliefs"][3, 0] += 0.2


def _raise_score(arrays: dict[str, FloatArray]) -> None:
    arrays["heldout_logscore"][0, 0, -1] += 100.0


PAIRED_TAMPERS = [
    (_flip_relocation, "relocation does not follow screening"),
    (_shift_proposal, "relocation proposals differ"),
    (_fixed_arm_moves, "contacts do not follow relocation"),
    (_inflate_precision, "precision exceeds"),
    (_shift_snapshot, "snapshot observations"),
    (_raise_wave, "wave activity"),
    (_wrong_alignment, "cyclic alignment"),
    (_break_belief, "beliefs are not distributions"),
    (_raise_score, "does not reproduce the paired"),
]


@pytest.mark.parametrize(("change", "reason"), PAIRED_TAMPERS)
def test_rehashed_paired_archive_is_rejected_by_replay(
    retained: tuple[Path, SystemsReceipt], change: Mutation, reason: str
) -> None:
    output, receipt = retained
    receipt = _rewrite(output, receipt, PAIRED, change)
    with pytest.raises(RuntimeError, match=REJECTED + ".*" + reason):
        check_synaptic(output, receipt)


def _lose_true_phase(arrays: dict[str, FloatArray]) -> None:
    arrays["true_phase"][0] = (arrays["true_phase"][0] + 1) % 5


def _positive_target(arrays: dict[str, FloatArray]) -> None:
    arrays["target_logscore"][0, 0, 0] = 1.0


def _fixed_precision_drifts(arrays: dict[str, FloatArray]) -> None:
    arrays["log_precision"][0, 0, 2, 0] += 0.01


def _break_reproduction(arrays: dict[str, FloatArray]) -> None:
    arrays["heldout_logscore"][3, 0, 5] += 1.0


CROSSED_TAMPERS = [
    (_lose_true_phase, "true phase"),
    (_positive_target, "target score"),
    (_fixed_precision_drifts, "fixed precision"),
]


@pytest.mark.parametrize(("change", "reason"), CROSSED_TAMPERS)
def test_rehashed_crossed_archive_is_rejected_by_replay(
    retained: tuple[Path, SystemsReceipt], change: Mutation, reason: str
) -> None:
    output, receipt = retained
    receipt = _rewrite(output, receipt, CROSSED, change)
    with pytest.raises(RuntimeError, match=REJECTED + ".*" + reason):
        check_synaptic(output, receipt)


def test_crossed_arm_must_reproduce_its_paired_arm_even_with_a_consistent_summary(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = retained
    receipt = _rewrite(output, receipt, CROSSED, _break_reproduction)
    with np.load(output / f"{CROSSED}.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    document = json.loads((output / f"{CROSSED}.json").read_text())
    summary = crossed_summary(
        load_synaptic_config(ROOT / "config/synaptic.json"),
        arrays,
        document["gnn_model_sha256"],
        _authored_precision(),
    )
    _ = (output / f"{CROSSED}.json").write_text(json.dumps(summary, indent=2) + "\n")
    receipt = _bind(receipt, output, f"{CROSSED}.json")
    with pytest.raises(RuntimeError, match="does not reproduce the paired"):
        check_synaptic(output, receipt)


def _authored_precision() -> tuple[PrecisionLayout, str]:
    """The authored precision tables and the digest of the committed file."""
    source = ROOT / "models/synaptic_precision.md"
    return (
        parse_precision_source(source.read_text(encoding="utf-8")),
        sha256(source.read_bytes()).hexdigest(),
    )


def _first_float(node: object) -> tuple[dict[str, object], str]:
    """The container and key of the first float leaf in document order."""
    if isinstance(node, dict):
        mapping = cast(dict[str, object], node)
        for key, value in mapping.items():
            if isinstance(value, float):
                return mapping, key
            try:
                return _first_float(value)
            except LookupError:
                continue
    raise LookupError("no float leaf")


@pytest.mark.parametrize("stem", [PAIRED, CROSSED])
def test_rehashed_summary_that_disagrees_with_its_archive_is_rejected(
    retained: tuple[Path, SystemsReceipt], stem: str
) -> None:
    output, receipt = retained

    def change(document: dict[str, object]) -> None:
        container, key = _first_float(
            document if stem == PAIRED else document["heldout"]
        )
        container[key] = cast(float, container[key]) + 1.0

    receipt = _edit_summary(output, receipt, f"{stem}.json", change)
    with pytest.raises(RuntimeError, match=REJECTED + ".*does not match its archive"):
        check_synaptic(output, receipt)


def test_summary_bound_to_a_different_model_or_configuration_is_rejected(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = retained

    def change(document: dict[str, object]) -> None:
        document["gnn_model_sha256"] = "0" * 64

    receipt = _edit_summary(output, receipt, f"{PAIRED}.json", change)
    with pytest.raises(RuntimeError, match="does not match its archive"):
        check_synaptic(output, receipt)


def test_native_call_count_must_match_the_design(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = retained
    declared = synaptic_execution()
    fewer = NativeExecution(
        model_sha256=declared.model_sha256,
        posterior_calls=declared.posterior_calls - 1,
        action_score_calls=0,
    )
    changed = receipt.model_copy(update={"production_families": {"synaptic": (fewer,)}})
    with pytest.raises(RuntimeError, match="native call counts"):
        check_synaptic(output, changed)


def test_synaptic_config_changed_since_the_source_epoch_is_rejected(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = retained
    sources = {**receipt.local_sources, "config/synaptic.json": "0" * 64}
    with pytest.raises(RuntimeError, match="source epoch"):
        check_synaptic(output, receipt.model_copy(update={"local_sources": sources}))


def test_foraging_input_changed_since_the_source_epoch_is_rejected(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = retained
    sources = {
        **receipt.local_sources,
        "data/empirical/webb2025_patches.npz": "0" * 64,
    }
    with pytest.raises(RuntimeError, match="source epoch"):
        check_foraging(output, receipt.model_copy(update={"local_sources": sources}))


def test_foraging_summary_changed_and_rehashed_is_rejected(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = retained
    stored = ForagingModelResults.load(output / "foraging-study.npz")
    summary = json.loads(json.dumps(stored.summary))
    container, key = _first_float(summary)
    container[key] = cast(float, container[key]) + 0.5
    changed = ForagingModelResults(summary, stored.arrays)
    changed.save(output / "foraging-study.npz")
    receipt = _bind(receipt, output, "foraging-study.npz")

    def rebind(document: dict[str, object]) -> None:
        document["summary"] = summary
        document["arrays_sha256"] = receipt.outputs["foraging-study.npz"]

    receipt = _edit_summary(output, receipt, "foraging-study.json", rebind)
    with pytest.raises(RuntimeError, match="does not replay"):
        check_foraging(output, receipt)


def test_foraging_arrays_changed_and_rehashed_are_rejected(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = retained
    stored = ForagingModelResults.load(output / "foraging-study.npz")
    name = min(stored.arrays)
    arrays = {key: value.copy() for key, value in stored.arrays.items()}
    arrays[name] = arrays[name] + 1.0
    ForagingModelResults(stored.summary, arrays).save(output / "foraging-study.npz")
    receipt = _bind(receipt, output, "foraging-study.npz")

    def rebind(document: dict[str, object]) -> None:
        document["arrays_sha256"] = receipt.outputs["foraging-study.npz"]

    receipt = _edit_summary(output, receipt, "foraging-study.json", rebind)
    with pytest.raises(RuntimeError, match="arrays do not replay"):
        check_foraging(output, receipt)


def test_foraging_archive_that_disagrees_with_its_summary_file_is_rejected(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = retained

    def change(document: dict[str, object]) -> None:
        summary = document["summary"]
        assert isinstance(summary, dict)
        summary["leave_one_animal_out"] = {}

    receipt = _edit_summary(output, receipt, "foraging-study.json", change)
    with pytest.raises(RuntimeError, match="differs from its summary file"):
        check_foraging(output, receipt)


def _forge(
    output: Path,
    receipt: SystemsReceipt,
    edits: dict[str, Mutation],
) -> SystemsReceipt:
    """Edit archives, recompute each summary from the edited arrays and rehash all.

    The result is an internally consistent forgery: hashes bind, shapes and
    decisions hold, and each summary is exactly what the writers would produce from
    the edited arrays. Only the rerun of the native conditioning can object.
    """
    config = load_synaptic_config(ROOT / "config/synaptic.json")
    writers = {PAIRED: paired_summary, CROSSED: crossed_summary}
    for stem, change in edits.items():
        receipt = _rewrite(output, receipt, stem, change)
        with np.load(output / f"{stem}.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        model = json.loads((output / f"{stem}.json").read_text())["gnn_model_sha256"]
        summary = writers[stem](config, arrays, model, _authored_precision())
        _ = (output / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
        receipt = _bind(receipt, output, f"{stem}.json")
    return receipt


def _edit(name: str, index: tuple[int, ...], amount: float) -> Mutation:
    def change(arrays: dict[str, FloatArray]) -> None:
        arrays[name][index] += amount

    return change


def _scale(name: str, index: tuple[int, ...], factor: float) -> Mutation:
    def change(arrays: dict[str, FloatArray]) -> None:
        before = arrays[name][index]
        arrays[name][index] = before * factor
        assert arrays[name][index] != before

    return change


def _swap_belief(name: str) -> Mutation:
    def change(arrays: dict[str, FloatArray]) -> None:
        row = arrays[name][5]
        row[[0, 1]] = row[[1, 0]]
        assert row[0] != row[1]

    return change


FORGERIES = {
    "paired shuffled endpoint score": (
        {PAIRED: _edit("shuffled_endpoint_logscore", (0, 0), 25.0)},
        "paired shuffled_endpoint_logscore",
    ),
    "paired first belief permuted": (
        {PAIRED: _swap_belief("first_beliefs")},
        "paired first_beliefs",
    ),
    "paired final belief permuted": (
        {PAIRED: _swap_belief("final_beliefs")},
        "paired final_beliefs",
    ),
    "crossed target score": (
        {CROSSED: _edit("target_logscore", (3, 0, -1), -40.0)},
        "crossed target_logscore",
    ),
    "crossed own-sensor score outside the shared arms": (
        {CROSSED: _edit("heldout_logscore", (0, 1, -1), 30.0)},
        "crossed heldout_logscore",
    ),
    "crossed training score outside the shared arms": (
        {CROSSED: _edit("training_logscore", (2, 0, 3), 30.0)},
        "crossed training_logscore",
    ),
    "screening probability that keeps its decision": (
        {CROSSED: _scale("screening_probability", (0, 0, 0, 0), 0.999)},
        "crossed screening_probability",
    ),
    "both archives edited consistently": (
        {
            PAIRED: _edit("training_logscore", (0, 0, 3), -12.0),
            CROSSED: _edit("training_logscore", (3, 0, 3), -12.0),
        },
        "paired training_logscore",
    ),
}


@pytest.mark.parametrize("name", sorted(FORGERIES))
def test_consistent_forgery_of_a_conditional_score_or_belief_is_rejected(
    retained: tuple[Path, SystemsReceipt], name: str
) -> None:
    output, receipt = retained
    edits, reason = FORGERIES[name]
    forged = _forge(output, receipt, edits)
    with pytest.raises(RuntimeError, match=REJECTED + ".*" + reason):
        check_synaptic(output, forged, condition=REFERENCE)


def test_forged_arrays_reach_the_rerun(
    retained: tuple[Path, SystemsReceipt], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the rerun the forged archive is accepted, so only the rerun rejects it."""
    output, receipt = retained
    forged = _forge(
        output, receipt, {CROSSED: _edit("target_logscore", (3, 0, -1), -40.0)}
    )
    monkeypatch.setattr(synaptic_replay, "check_replayed", lambda *_: None)
    check_synaptic(output, forged, condition=REFERENCE)


def _require_native_runner() -> None:
    """Skip, with the reason, when the admitted native runner has no checkout."""
    root = os.environ.get("GNN_ROOT")
    if not root or not Path(root).is_dir():
        pytest.skip(
            "GNN_ROOT does not name an admitted GNN checkout, so the native "
            "runner replay of the synaptic archives cannot run"
        )


def test_native_runner_accepts_the_honest_archives(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    _require_native_runner()
    output, receipt = retained
    check_synaptic(output, receipt)


def test_consistent_forgery_is_rejected_by_the_native_runner(
    retained: tuple[Path, SystemsReceipt],
) -> None:
    """The reference conditioner agrees with the runner, so the runner alone must reject."""
    _require_native_runner()
    output, receipt = retained
    edits, reason = FORGERIES["crossed target score"]
    forged = _forge(output, receipt, edits)
    with pytest.raises(RuntimeError, match=REJECTED + ".*" + reason):
        check_synaptic(output, forged)
