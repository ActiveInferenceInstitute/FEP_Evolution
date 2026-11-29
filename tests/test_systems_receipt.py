"""Real retained-file corruption controls for portable systems-study acceptance."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest
from numpy.lib.npyio import NpzFile
from pydantic import TypeAdapter, ValidationError

from synthesis.dirichlet_model import DIRICHLET_MODEL, LEARNING_RECORD
from synthesis.experiment_reference import REFERENCE_MODEL, REFERENCE_RECORD
from synthesis.foraging_belief import BELIEF_MODEL
from synthesis.model_audit_receipt import (
    FORAGING_LEDGER,
    OWNER,
    AdmittedSource,
    AllModelsReceipt,
    NativeExecution,
    NativeReceipt,
    SystemsReceipt,
    check_all_models,
    check_study_models,
)
from synthesis.observation_sufficiency import (
    ObservationRecord,
    exact_observation_witness,
)
from synthesis.observation_sufficiency_report import ARTIFACT
from synthesis.paired_exit_survey import DOUBLE_MISS, exact_paired_survey_witness
from synthesis.paired_exit_survey_report import ARTIFACT as PAIRED_ARTIFACT
from synthesis.probability import FloatArray
from synthesis.source_admission import SourcePin
from synthesis.source_lineage import ROOT, source_hashes
from synthesis.study_acceptance import (
    EcosystemReceipt,
    OperatorReceipt,
    check_ecosystem,
    check_operator,
    check_systems,
)
from tests.receipt_fixtures import retain_json, write_systems_evidence


@pytest.fixture
def systems_output(tmp_path: Path) -> tuple[Path, SystemsReceipt]:
    pin = TypeAdapter(dict[str, SourcePin]).validate_json(
        (ROOT / "config/upstream_sources.json").read_bytes()
    )["gnn"]
    assert pin.version is not None
    execution = NativeExecution(
        model_sha256="a" * 64, posterior_calls=2, action_score_calls=4
    )
    comparator = NativeExecution(
        model_sha256=dict(source_hashes())["models/switching_comparator.md"],
        posterior_calls=6,
        action_score_calls=0,
    )
    families: dict[str, tuple[NativeExecution, ...]] = {
        name: (execution,)
        for name in (
            "baseline",
            "extensions",
            "bridges",
            "biology",
            "synaptic",
            "ecosystem",
        )
    }
    families["switching"] = (execution, comparator)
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
        models=(
            execution.model_copy(
                update={"posterior_calls": 14, "action_score_calls": 28}
            ),
            comparator,
        ),
        semantics="Declared checker fixture",
    )
    receipt = SystemsReceipt(
        local_sources=dict(source_hashes()),
        outputs={},
        gnn=source,
        gnn_production=native,
        production_families=families,
    )
    return tmp_path, write_systems_evidence(tmp_path, receipt, ROOT)


def _audit(output: Path) -> AllModelsReceipt:
    return AllModelsReceipt.model_validate_json(
        (output / "gnn-audit/summary.json").read_bytes()
    )


def _rebind(
    output: Path,
    receipt: SystemsReceipt,
    relative: str,
    value: AllModelsReceipt | EcosystemReceipt | OperatorReceipt,
) -> SystemsReceipt:
    digest = retain_json(output, relative, value)
    return receipt.model_copy(update={"outputs": {**receipt.outputs, relative: digest}})


def test_portable_systems_evidence_accepts_unavailable_upstream_checkouts(
    systems_output: tuple[Path, SystemsReceipt],
):
    output, receipt = systems_output
    check_systems(output, receipt)


@pytest.mark.parametrize(
    "relative",
    ["gnn-audit/evolution_agent.npz", "ecosystem/arrays.npz", "operator-witness.npz"],
)
def test_actual_archive_corruption_is_rejected(
    systems_output: tuple[Path, SystemsReceipt], relative: str
):
    output, receipt = systems_output
    path = output / relative
    _ = path.write_bytes(path.read_bytes() + b"changed bytes")
    with pytest.raises(RuntimeError, match="artifact hash/path mismatch"):
        check_systems(output, receipt)


@pytest.mark.parametrize("paired", [False, True])
def test_rehashed_observation_forecast_still_requires_the_rational_law(
    systems_output: tuple[Path, SystemsReceipt], paired: bool
) -> None:
    output, receipt = systems_output
    summary = "gnn-audit/summary.json"
    relative = PAIRED_ARTIFACT if paired else ARTIFACT
    artifact = output / relative
    if paired:
        arrays = exact_paired_survey_witness().arrays
        arm, record = 1, DOUBLE_MISS
    else:
        arrays = exact_observation_witness().arrays
        arm, record = 2, ObservationRecord.MISSING
    forecast = arrays["forecast"]
    forecast[arm, record, 1] += 0.05
    forecast[arm, record, 2] -= 0.05
    np.savez_compressed(artifact, allow_pickle=False, **arrays)
    digest = sha256(artifact.read_bytes()).hexdigest()
    receipt = receipt.model_copy(
        update={"outputs": {**receipt.outputs, relative: digest}}
    )
    report = _audit(output)
    artifacts = tuple(
        (name, digest if name == artifact.name else original)
        for name, original in report.artifacts
    )
    receipt = _rebind(
        output, receipt, summary, report.model_copy(update={"artifacts": artifacts})
    )
    with pytest.raises(RuntimeError, match="rational census check"):
        check_all_models(output, receipt)


def test_omitting_an_authored_model_cannot_pass_by_rehashing_the_summary(
    systems_output: tuple[Path, SystemsReceipt],
):
    output, receipt = systems_output
    report = _audit(output)
    report = report.model_copy(update={"models": report.models[:-1]})
    receipt = _rebind(output, receipt, "gnn-audit/summary.json", report)
    with pytest.raises(RuntimeError, match="omitted or duplicated authored models"):
        check_all_models(output, receipt)


@pytest.mark.parametrize(
    "change", ["zero_native", "wrong_model_source", "missing_action", "failed_parity"]
)
def test_rehashed_claims_require_native_calls_source_and_independent_parity(
    systems_output: tuple[Path, SystemsReceipt],
    change: Literal[
        "zero_native", "wrong_model_source", "missing_action", "failed_parity"
    ],
):
    output, receipt = systems_output
    report = _audit(output)
    model = report.models[0]
    if change == "zero_native":
        model = model.model_copy(
            update={
                "execution": model.execution.model_copy(update={"posterior_calls": 0})
            }
        )
    elif change == "wrong_model_source":
        model = model.model_copy(
            update={
                "metadata": model.metadata.model_copy(update={"model_sha256": "0" * 64})
            }
        )
    elif change == "missing_action":
        model = model.model_copy(update={"action_cases": model.action_cases - 1})
    else:
        model = model.model_copy(update={"posterior_error": 0.01})
    report = report.model_copy(update={"models": (model, *report.models[1:])})
    receipt = _rebind(output, receipt, "gnn-audit/summary.json", report)
    with pytest.raises((RuntimeError, ValidationError)):
        check_all_models(output, receipt)


def test_gaussian_model_cannot_inherit_extractor_default_actions(
    systems_output: tuple[Path, SystemsReceipt],
):
    output, receipt = systems_output
    report = _audit(output)
    models = tuple(
        model.model_copy(
            update={"authored_actions": 1, "action_cases": 3, "score_error": 0.0}
        )
        if model.path == "synaptic_sequence.md"
        else model
        for model in report.models
    )
    receipt = _rebind(
        output,
        receipt,
        "gnn-audit/summary.json",
        report.model_copy(update={"models": models}),
    )
    with pytest.raises(RuntimeError, match="invented actions"):
        check_all_models(output, receipt)


def test_extra_epoch_calls_cannot_be_attributed_to_audited_models(
    systems_output: tuple[Path, SystemsReceipt],
):
    output, receipt = systems_output
    report = _audit(output)
    extra = NativeExecution(
        model_sha256="b" * 64, posterior_calls=1, action_score_calls=0
    )
    native = report.native.model_copy(update={"models": (*report.native.models, extra)})
    receipt = _rebind(
        output,
        receipt,
        "gnn-audit/summary.json",
        report.model_copy(update={"native": native}),
    )
    with pytest.raises(RuntimeError, match="dedicated native epoch"):
        check_all_models(output, receipt)


@pytest.mark.parametrize("change", ["source_pin", "source_epoch", "missing_archive"])
def test_nested_audit_custody_is_independent_of_outer_success(
    systems_output: tuple[Path, SystemsReceipt],
    change: Literal["source_pin", "source_epoch", "missing_archive"],
):
    output, receipt = systems_output
    report = _audit(output)
    if change == "source_pin":
        report = report.model_copy(
            update={"source": report.source.model_copy(update={"revision": "0" * 40})}
        )
    elif change == "source_epoch":
        report = report.model_copy(update={"local_sources": report.local_sources[:-1]})
    else:
        report = report.model_copy(update={"artifacts": report.artifacts[:-1]})
    receipt = _rebind(output, receipt, "gnn-audit/summary.json", report)
    with pytest.raises(RuntimeError):
        check_all_models(output, receipt)


@pytest.mark.parametrize("change", ["model_source", "native_delta", "changed_design"])
def test_ecosystem_report_requires_its_actual_model_delta_and_design(
    systems_output: tuple[Path, SystemsReceipt],
    change: Literal["model_source", "native_delta", "changed_design"],
):
    output, receipt = systems_output
    report = EcosystemReceipt.model_validate_json(
        (output / "ecosystem/summary.json").read_bytes()
    )
    if change == "model_source":
        report = report.model_copy(update={"model_sha256": "0" * 64})
    elif change == "native_delta":
        report = report.model_copy(
            update={
                "execution": report.execution.model_copy(
                    update={"action_score_calls": 0}
                )
            }
        )
    else:
        report = report.model_copy(
            update={
                "config": report.config.model_copy(
                    update={"generations": report.config.generations + 1}
                )
            }
        )
    receipt = _rebind(output, receipt, "ecosystem/summary.json", report)
    with pytest.raises(RuntimeError):
        check_ecosystem(output, receipt)


@pytest.mark.parametrize(
    "field",
    [
        "cue_shuffled_state_law",
        "sweep_event_census",
        "passage_event_records",
        "passage_horizon_records",
    ],
)
def test_rebound_ecosystem_evidence_must_replay_the_intervention(
    systems_output: tuple[Path, SystemsReceipt],
    field: Literal[
        "cue_shuffled_state_law",
        "sweep_event_census",
        "passage_event_records",
        "passage_horizon_records",
    ],
) -> None:
    output, receipt = systems_output
    relative = "ecosystem/arrays.npz"
    archive = output / relative
    with cast(NpzFile, np.load(archive, allow_pickle=False)) as bundle:
        arrays = {key: cast(FloatArray, bundle[key]) for key in bundle.files}
    # Preserve both digests while substituting a normalized law or valid census.
    data = arrays[field]
    if field == "cue_shuffled_state_law":
        data[-1] = np.roll(np.take(data, [-1], axis=0).squeeze(axis=0), 1)
        error = "cue-use evidence does not replay"
    elif field == "sweep_event_census":
        data[0, 0, -1] = (data.item(0, 0, -1) + 1) % 6
        error = "cue-strength evidence does not replay"
    else:
        data[0, 0, 1] = (data.item(0, 0, 1) + 2) % 3
        error = "first-passage evidence does not replay"
    np.savez_compressed(archive, allow_pickle=False, **arrays)
    digest = sha256(archive.read_bytes()).hexdigest()
    report = EcosystemReceipt.model_validate_json(
        (output / "ecosystem/summary.json").read_bytes()
    ).model_copy(update={"arrays_sha256": digest})
    receipt = receipt.model_copy(
        update={"outputs": receipt.outputs | {relative: digest}}
    )
    receipt = _rebind(output, receipt, "ecosystem/summary.json", report)
    with pytest.raises(RuntimeError, match=error):
        check_ecosystem(output, receipt)


def test_operator_order_effect_is_a_specific_control_not_an_arbitrary_positive_number(
    systems_output: tuple[Path, SystemsReceipt],
):
    output, receipt = systems_output
    report = OperatorReceipt.model_validate_json(
        (output / "operator-witness.json").read_bytes()
    )
    report = report.model_copy(
        update={"checks": {**report.checks, "measurement_order_max_difference": 0.1}}
    )
    receipt = _rebind(output, receipt, "operator-witness.json", report)
    with pytest.raises(RuntimeError, match="finite calculation"):
        check_operator(output, receipt)


def _json_of(output: Path, relative: str) -> dict[str, object]:
    return cast(dict[str, object], json.loads((output / relative).read_text()))


def _retain_text(
    output: Path, receipt: SystemsReceipt, relative: str, value: object
) -> SystemsReceipt:
    path = output / relative
    _ = path.write_text(json.dumps(value))
    digest = sha256(path.read_bytes()).hexdigest()
    return receipt.model_copy(update={"outputs": {**receipt.outputs, relative: digest}})


def _plan_of(ledger: dict[str, object]) -> dict[str, object]:
    summary = cast(dict[str, object], ledger["summary"])
    belief = cast(dict[str, object], summary["belief"])
    return cast(dict[str, object], belief["native_audit"])


@pytest.mark.parametrize("field", ["stays", "native_calls", "per_animal", "decay"])
def test_stay_archive_must_match_the_plan_in_the_study_ledger(
    systems_output: tuple[Path, SystemsReceipt],
    field: Literal["stays", "native_calls", "per_animal", "decay"],
) -> None:
    output, receipt = systems_output
    ledger = _json_of(output, FORAGING_LEDGER)
    plan = _plan_of(ledger)
    if field == "stays":
        plan["stays"] = cast(int, plan["stays"]) + 1
    elif field == "native_calls":
        plan["native_calls"] = cast(int, plan["native_calls"]) + 1
    elif field == "per_animal":
        plan["stays_per_animal"] = cast(int, plan["stays_per_animal"]) + 1
    else:
        plan["decay_constants_s"] = cast(list[float], plan["decay_constants_s"])[1:]
    receipt = _retain_text(output, receipt, FORAGING_LEDGER, ledger)
    with pytest.raises(RuntimeError, match="native stay conditioning"):
        check_all_models(output, receipt)


def test_unbound_or_planless_study_ledger_is_refused(
    systems_output: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = systems_output
    unbound = receipt.model_copy(
        update={
            "outputs": {
                k: v for k, v in receipt.outputs.items() if k != FORAGING_LEDGER
            }
        }
    )
    with pytest.raises(RuntimeError, match="not bound"):
        check_all_models(output, unbound)
    planless = _retain_text(output, receipt, FORAGING_LEDGER, {"summary": {}})
    with pytest.raises(RuntimeError, match="stay audit plan"):
        check_all_models(output, planless)


def _rewrite_stay_archive(
    output: Path, receipt: SystemsReceipt, **changes: FloatArray
) -> SystemsReceipt:
    name = Path(BELIEF_MODEL).stem + ".npz"
    archive = output / "gnn-audit" / name
    with cast(NpzFile, np.load(archive, allow_pickle=False)) as bundle:
        arrays = {key: cast(FloatArray, bundle[key]) for key in bundle.files}
    arrays.update(changes)
    np.savez_compressed(archive, allow_pickle=False, **arrays)
    digest = sha256(archive.read_bytes()).hexdigest()
    report = _audit(output)
    report = report.model_copy(
        update={
            "artifacts": tuple(
                (item, digest if item == name else old)
                for item, old in report.artifacts
            )
        }
    )
    receipt = receipt.model_copy(
        update={"outputs": {**receipt.outputs, "gnn-audit/" + name: digest}}
    )
    return _rebind(output, receipt, "gnn-audit/summary.json", report)


@pytest.mark.parametrize(
    "change", ["belief_gap", "rate_gap", "not_finite", "calls", "animals", "decay"]
)
def test_rehashed_stay_archive_must_keep_the_planned_stays_and_tolerance(
    systems_output: tuple[Path, SystemsReceipt],
    change: Literal[
        "belief_gap", "rate_gap", "not_finite", "calls", "animals", "decay"
    ],
) -> None:
    output, receipt = systems_output
    name = Path(BELIEF_MODEL).stem + ".npz"
    with cast(NpzFile, np.load(output / "gnn-audit" / name, allow_pickle=False)) as b:
        retained = {key: cast(FloatArray, b[key]) for key in b.files}
    tolerance = cast(float, _plan_of(_json_of(output, FORAGING_LEDGER))["tolerance"])
    changes: dict[str, FloatArray] = {}
    if change == "belief_gap":
        gaps = retained["stay_belief_gap"].copy()
        gaps[0] = 10 * tolerance
        changes["stay_belief_gap"] = gaps
    elif change == "rate_gap":
        gaps = retained["stay_rate_gap"].copy()
        gaps[-1] = 10 * tolerance
        changes["stay_rate_gap"] = gaps
    elif change == "not_finite":
        gaps = retained["stay_belief_gap"].copy()
        gaps[0] = np.nan
        changes["stay_belief_gap"] = gaps
    elif change == "calls":
        calls = retained["stay_native_calls"].copy()
        calls[0] += 1
        changes["stay_native_calls"] = calls
    elif change == "animals":
        changes["stay_animals"] = np.zeros_like(retained["stay_animals"])
    else:
        changes["stay_decay_s"] = np.full_like(retained["stay_decay_s"], 1.0)
    receipt = _rewrite_stay_archive(output, receipt, **changes)
    with pytest.raises(RuntimeError, match="native stay conditioning"):
        check_all_models(output, receipt)


def test_stay_archive_gap_is_judged_by_the_ledger_tolerance(
    systems_output: tuple[Path, SystemsReceipt],
) -> None:
    output, receipt = systems_output
    ledger = _json_of(output, FORAGING_LEDGER)
    plan = _plan_of(ledger)
    gaps = np.zeros(cast(int, plan["stays"]))
    gaps[0] = 1e-9
    receipt = _rewrite_stay_archive(output, receipt, stay_belief_gap=gaps)
    with pytest.raises(RuntimeError, match="native stay conditioning"):
        check_all_models(output, receipt)
    plan["tolerance"] = 1e-8
    receipt = _retain_text(output, receipt, FORAGING_LEDGER, ledger)
    check_all_models(output, receipt)


@pytest.mark.parametrize("record", [REFERENCE_RECORD, LEARNING_RECORD])
def test_retained_study_model_records_are_accepted_and_bound(
    systems_output: tuple[Path, SystemsReceipt], record: str
) -> None:
    output, receipt = systems_output
    check_study_models(output, receipt)
    unbound = receipt.model_copy(
        update={"outputs": {k: v for k, v in receipt.outputs.items() if k != record}}
    )
    with pytest.raises(RuntimeError, match="not bound"):
        check_study_models(output, unbound)
    path = output / record
    _ = path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="hash/path mismatch"):
        check_study_models(output, receipt)


@pytest.mark.parametrize(
    ("record", "key", "value"),
    [
        (REFERENCE_RECORD, "D", [0.5, 0.5]),
        (REFERENCE_RECORD, "A", [[0.9, 0.1], [0.1, 0.9]]),
        (REFERENCE_RECORD, "file_sha256", "0" * 64),
        (REFERENCE_RECORD, "table_identity", "0" * 64),
        (LEARNING_RECORD, "pA", [[2.0, 1.0], [1.0, 1.0]]),
        (LEARNING_RECORD, "file_sha256", "0" * 64),
    ],
)
def test_rehashed_tampered_study_model_ledger_is_refused(
    systems_output: tuple[Path, SystemsReceipt], record: str, key: str, value: object
) -> None:
    output, receipt = systems_output
    ledger = _json_of(output, record)
    assert ledger[key] != value
    ledger[key] = value
    receipt = _retain_text(output, receipt, record, ledger)
    with pytest.raises(RuntimeError, match="digest-bound authored model"):
        check_all_models(output, receipt)


@pytest.mark.parametrize("name", [REFERENCE_MODEL, DIRICHLET_MODEL])
def test_study_model_text_must_be_the_one_the_source_epoch_binds(
    systems_output: tuple[Path, SystemsReceipt], tmp_path: Path, name: str
) -> None:
    output, receipt = systems_output
    root = tmp_path / "root"
    (root / "models").mkdir(parents=True)
    for other in (REFERENCE_MODEL, DIRICHLET_MODEL):
        text = (ROOT / "models" / other).read_text()
        _ = (root / "models" / other).write_text(text + "\n" if other == name else text)
    with pytest.raises(RuntimeError, match="source epoch"):
        check_study_models(output, receipt, root)
