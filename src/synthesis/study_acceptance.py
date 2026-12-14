"""Portable source, execution and numerical-sidecar admission for systems studies."""

import json
from functools import cache
from hashlib import sha256
from math import sqrt
from pathlib import Path
from typing import Literal, cast
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile
from pydantic import Field, TypeAdapter, ValidationError

from .ecosystem_config import load_ecosystem_config
from .ecosystem_cue_sweep import cue_sweep_shapes, run_cue_sweep
from .ecosystem_passage import passage_shapes, run_first_passage
from .ecosystem_statistics import SCOPE as ECOSYSTEM_SCOPE
from .ecosystem_statistics import census_law, cue_use_analysis
from .ecosystem_transition import ecosystem_arms, exact_transition
from .ecosystem_types import (
    ControllerTables,
    CueSweepSummary,
    CueUseSummary,
    FirstPassageSummary,
)
from .foraging_models import ForagingModelResults
from .foraging_report import (
    ARRAYS,
    CONFIG,
    PARSER,
    PROVENANCE,
    SCHEMA_VERSION,
    SCOPE,
    SOURCE,
    STUDY,
    TABLE,
    ForagingStudy,
    load_provenance,
    run_foraging_study,
)
from .gnn_runtime import condition_loglikelihood
from .model_audit_receipt import (
    AdmittedSource,
    Digest,
    Evidence,
    NativeExecution,
    NativeReceipt,
    ParityError,
    SystemsReceipt,
    check_all_models,
    check_bound_artifact,
    check_native,
)
from .probability import FloatArray, probability
from .rg_memory_acceptance import check_rg_memory
from .source_lineage import ROOT
from .switching_acceptance import check_switching
from .synaptic_config import JSONValue
from .synaptic_replay import check_synaptic, summaries_agree
from .synaptic_study import Conditioner


class EcosystemDesign(Evidence):
    seed: int = Field(ge=0)
    generations: int = Field(ge=1, le=32)
    replicates: int = Field(ge=2, le=4096)
    initial_resource: int = Field(ge=0, le=1)
    initial_type1_count: int = Field(ge=0, le=2)
    precision: tuple[float, float]
    abundance_probability: tuple[tuple[float, float, float], tuple[float, float, float]]
    reproduction: tuple[tuple[float, float], tuple[float, float]]
    action_cost: tuple[float, float]


class ArmReceipt(Evidence):
    arm: Literal["coupled", "decoupled", "neutral_reproduction"]
    final_replete_fraction: float = Field(ge=0, le=1)
    final_type1_frequency: float = Field(ge=0, le=1)
    final_type1_fixation_fraction: float = Field(ge=0, le=1)
    mean_log_offspring: float
    maximum_empirical_state_error: float = Field(ge=0, le=1)


class EcosystemSummaryReceipt(Evidence):
    scope: str = Field(min_length=1)
    arms: tuple[ArmReceipt, ...]
    paired_resource_effect: float = Field(ge=-1, le=1)
    paired_resource_mcse: float = Field(ge=0)
    paired_type1_effect: float = Field(ge=-1, le=1)
    paired_type1_mcse: float = Field(ge=0)
    neutral_selection_error: ParityError
    controller_marginal_error: ParityError
    transition_normalization_error: ParityError
    cue_use: CueUseSummary
    cue_sweep: CueSweepSummary
    first_passage: FirstPassageSummary
    native_policy_cache: str = Field(min_length=1)


class EcosystemReceipt(Evidence):
    config: EcosystemDesign
    summary: EcosystemSummaryReceipt
    source: AdmittedSource
    native: NativeReceipt
    execution: NativeExecution
    model_sha256: Digest
    arrays_sha256: Digest
    array_shapes: tuple[tuple[str, tuple[int, ...]], ...]
    local_sources: tuple[tuple[str, Digest], ...]


class OperatorReceipt(Evidence):
    schema_version: Literal[1]
    study: Literal["finite_operator_classical_boundary"]
    model_sha256: Digest
    checks: dict[str, float]
    arrays_sha256: Digest


def _sidecar(output: Path, relative: str, receipt: SystemsReceipt) -> bytes:
    digest = receipt.outputs.get(relative)
    if digest is None:
        raise RuntimeError(f"Missing study sidecar: {relative}")
    check_bound_artifact(output, relative, digest, receipt)
    return (output / relative).read_bytes()


def check_ecosystem(output: Path, receipt: SystemsReceipt, root: Path = ROOT) -> None:
    ecosystem = EcosystemReceipt.model_validate_json(
        _sidecar(output, "ecosystem/summary.json", receipt)
    )
    if ecosystem.summary.scope != ECOSYSTEM_SCOPE:
        raise RuntimeError("Ecosystem scope mismatch")
    if ecosystem.source != receipt.gnn:
        raise RuntimeError("Ecosystem source admission mismatch")
    check_native(ecosystem.native, receipt)
    if (
        len(dict(ecosystem.local_sources)) != len(ecosystem.local_sources)
        or dict(ecosystem.local_sources) != receipt.local_sources
    ):
        raise RuntimeError("Ecosystem local source epoch mismatch")
    expected_config = EcosystemDesign.model_validate_json(
        (root / "config/ecosystem.json").read_bytes()
    )
    if ecosystem.config != expected_config:
        raise RuntimeError(
            "Ecosystem design differs from its source-bound configuration"
        )
    if ecosystem.model_sha256 != receipt.local_sources.get("models/ecosystem_agent.md"):
        raise RuntimeError("Ecosystem authored model source mismatch")
    if tuple(arm.arm for arm in ecosystem.summary.arms) != (
        "coupled",
        "decoupled",
        "neutral_reproduction",
    ):
        raise RuntimeError("Ecosystem comparison arms are incomplete")
    execution = ecosystem.execution
    if (execution.posterior_calls, execution.action_score_calls) != (2, 4):
        raise RuntimeError("Ecosystem controller lacks actual native table calls")
    if receipt.production_families.get("ecosystem") != (execution,):
        raise RuntimeError("Ecosystem native delta differs from production family")
    native = {model.model_sha256: model for model in ecosystem.native.models}
    total = {model.model_sha256: model for model in receipt.gnn_production.models}
    if execution.model_sha256 not in native:
        raise RuntimeError("Ecosystem model missing from its native epoch")
    for identity, model in native.items():
        if (
            identity not in total
            or model.posterior_calls > total[identity].posterior_calls
            or model.action_score_calls > total[identity].action_score_calls
        ):
            raise RuntimeError("Ecosystem native snapshot exceeds production epoch")
    snapshot = native[execution.model_sha256]
    if (
        snapshot.posterior_calls < execution.posterior_calls
        or snapshot.action_score_calls < execution.action_score_calls
    ):
        raise RuntimeError("Ecosystem native snapshot omits its completed delta")
    shapes = dict(ecosystem.array_shapes)
    generations, replicates = ecosystem.config.generations, ecosystem.config.replicates
    if len(shapes) != len(ecosystem.array_shapes) or any(
        not shape or any(dimension < 1 for dimension in shape)
        for shape in shapes.values()
    ):
        raise RuntimeError("Ecosystem archive shape evidence is empty or duplicated")
    expected_shapes = {
        "model_A": (2, 2),
        "model_D": (2,),
        "controller_policies": (2, 2, 2),
        "controller_beliefs": (2, 2),
        "controller_scores": (2, 2),
        "cue_reference": (2,),
        "cue_shuffled_policy": (2, 2),
        "cue_shuffled_transition": (6, 6),
        "cue_shuffled_state_law": (generations + 1, 6),
        "resource": (3, replicates, generations + 1),
        "type_count": (3, replicates, generations + 1),
        "transition": (3, 6, 6),
        "census_selected_mean": (3, 6),
        "census_shared_covariance": (3, 6),
        "census_within_history_variance": (3, 6),
        "census_marginal_variance": (3, 6),
        "census_matched_binomial_variance": (3, 6),
        "exact_state_law": (3, generations + 1, 6),
        "empirical_state_law": (3, generations + 1, 6),
        **cue_sweep_shapes(generations),
        **passage_shapes(generations),
    }
    if any(shapes.get(name) != shape for name, shape in expected_shapes.items()):
        raise RuntimeError(
            "Ecosystem archive does not declare the finite study carriers"
        )
    check_bound_artifact(
        output, "ecosystem/arrays.npz", ecosystem.arrays_sha256, receipt
    )

    _check_cue_use(output, ecosystem, root)


def _check_cue_use(output: Path, ecosystem: EcosystemReceipt, root: Path) -> None:
    """Replay the six-state intervention without a native GNN launch."""
    config = load_ecosystem_config(root / "config/ecosystem.json")
    shapes = dict(ecosystem.array_shapes)
    names = (
        "model_A",
        "model_D",
        "controller_beliefs",
        "controller_scores",
        "controller_policies",
        "transition",
        "exact_state_law",
        "cue_reference",
        "cue_shuffled_policy",
        "cue_shuffled_transition",
        "cue_shuffled_state_law",
        *cue_sweep_shapes(config.generations),
        *passage_shapes(config.generations),
    )
    values: dict[str, FloatArray] = {}
    try:
        with cast(
            NpzFile, np.load(output / "ecosystem/arrays.npz", allow_pickle=False)
        ) as archive:
            for name in names:
                value = cast(FloatArray, archive[name])
                if (
                    value.dtype != np.float64
                    or value.shape != shapes[name]
                    or not np.all(np.isfinite(value))
                ):
                    raise ValueError(name)
                values[name] = value
        policies = values["controller_policies"]
        for inherited_type in range(2):
            for cue in range(2):
                row: FloatArray = np.take(
                    policies.reshape((4, 2)), [2 * inherited_type + cue], axis=0
                ).squeeze(axis=0)
                _ = probability(row, name="retained policy")
        controller = ControllerTables(
            values["model_A"],
            values["controller_beliefs"],
            values["controller_scores"],
            policies,
        )
        coupled = exact_transition(config, controller, ecosystem_arms()[0])
        expected_arrays, expected_summary = cue_use_analysis(
            config, controller, values["model_D"], coupled
        )
        expected_sweep, expected_sweep_summary = run_cue_sweep(
            config,
            controller,
            values["model_D"],
            coupled,
            expected_arrays["cue_shuffled_transition"],
        )
        expected_passage, passage_summary = run_first_passage(
            config, controller, values["model_D"]
        )
    except (OSError, KeyError, ValueError, ArithmeticError, BadZipFile) as error:
        raise RuntimeError("Invalid ecosystem cue-use archive evidence") from error
    claimed = ecosystem.summary.cue_use
    estimands = dict(claimed.estimands())
    retained_kernel: FloatArray = np.take(values["transition"], [0], axis=0).squeeze(
        axis=0
    )
    retained_law: FloatArray = np.take(values["exact_state_law"], [0], axis=0).squeeze(
        axis=0
    )
    if (
        claimed.reference_action_error > 1e-10
        or claimed.uninformative_cue_error > 1e-10
        or any(
            not np.allclose(values[name], expected, atol=1e-12, rtol=0)
            for name, expected in expected_arrays.items()
        )
        or not np.allclose(retained_kernel, coupled, atol=1e-12, rtol=0)
        or not np.allclose(
            retained_law,
            census_law(config, coupled),
            atol=1e-12,
            rtol=0,
        )
        or any(
            abs(value - estimands[name]) > 1e-12
            for name, value in expected_summary.estimands()
        )
    ):
        raise RuntimeError("Ecosystem cue-use evidence does not replay")

    claimed_sweep = dict(ecosystem.summary.cue_sweep.estimands())
    if (
        any(
            not np.allclose(values[name], expected, atol=1e-12, rtol=0)
            for name, expected in expected_sweep.items()
        )
        or any(
            abs(value - claimed_sweep[name]) > 1e-12
            for name, value in expected_sweep_summary.estimands()
        )
        or any(
            claimed_sweep[name] > 1e-10
            for name in (
                "reference_cue_error",
                "reference_action_error",
                "independent_endpoint_error",
                "authored_endpoint_error",
                "independent_information",
            )
        )
    ):
        raise RuntimeError("Ecosystem cue-strength evidence does not replay")

    claimed_passage = ecosystem.summary.first_passage
    reported = dict(claimed_passage.estimands())
    if (
        any(
            not np.allclose(values[name], expected, atol=1e-12, rtol=0)
            for name, expected in expected_passage.items()
        )
        or any(
            abs(value - reported[name]) > 1e-12
            for name, value in passage_summary.estimands()
        )
        or claimed_passage.conditioning_horizon != passage_summary.conditioning_horizon
        or claimed_passage.law_consistency_error > 1e-12
        or claimed_passage.horizon_record_error > 1e-12
        or claimed_passage.neutral_identity_error > 1e-12
        or claimed_passage.maximum_event_error
        > claimed_passage.simultaneous_event_bound
    ):
        raise RuntimeError("Ecosystem first-passage evidence does not replay")


def check_operator(output: Path, receipt: SystemsReceipt) -> None:
    operator = OperatorReceipt.model_validate_json(
        _sidecar(output, "operator-witness.json", receipt)
    )
    if operator.model_sha256 != receipt.local_sources.get("models/evolution_agent.md"):
        raise RuntimeError("Operator witness authored GNN source mismatch")
    errors = {
        "kraus_completeness_error",
        "diagonal_transport_error",
        "trace_preservation_error",
        "diagonal_kl_error",
        "classical_rival_order_error",
    }
    expected = errors | {
        "diagonal_kl",
        "measurement_order_max_difference",
        "projector_commutator_frobenius",
    }
    checks = operator.checks
    if (
        set(checks) != expected
        or any(not 0 <= checks[name] <= 1e-12 for name in errors)
        or checks["diagonal_kl"] < -1e-12
        or abs(checks["measurement_order_max_difference"] - 0.25) > 1e-12
        or abs(checks["projector_commutator_frobenius"] - sqrt(0.5)) > 1e-12
    ):
        raise RuntimeError(
            "Operator witness controls do not match the declared finite calculation"
        )
    check_bound_artifact(
        output, "operator-witness.npz", operator.arrays_sha256, receipt
    )


def check_systems(output: Path, receipt: SystemsReceipt, root: Path = ROOT) -> None:
    """Verify retained evidence; no upstream checkout, inference or Lean launch occurs."""
    check_all_models(output, receipt)
    check_ecosystem(output, receipt, root)
    check_operator(output, receipt)
    check_switching(output, receipt, root)
    check_rg_memory(output, receipt, root)


FORAGING_TOLERANCE = 1e-9
"""Relative agreement of the fitted foraging replay, allowing optimizer round-off."""
BELIEF_FILE = "models/foraging_belief.md"
BELIEF_SOURCE = "src/synthesis/foraging_belief.py"


@cache
def _foraging_replay(root: Path, bound: tuple[str, ...]) -> ForagingStudy:
    """Recompute the study once per distinct set of bound source digests."""
    _ = bound
    return run_foraging_study(root)


def _plain(value: object) -> JSONValue:
    """Round-trip through JSON so replayed and retained values share one form."""
    return cast(JSONValue, json.loads(json.dumps(value, allow_nan=False)))


def check_foraging(output: Path, receipt: SystemsReceipt, root: Path = ROOT) -> None:
    """Replay the leaving-rule comparison from the committed table and its design.

    The table, its derivation record, the parser that derived it and the design
    are bound by digest to the receipt's source epoch; the full comparison is then
    recomputed and matched against the retained summary and arrays.
    """
    bound: list[str] = []
    for relative in (
        CONFIG,
        TABLE,
        PROVENANCE,
        PARSER,
        BELIEF_FILE,
        BELIEF_SOURCE,
    ):
        digest = receipt.local_sources.get(relative)
        if (
            digest is None
            or sha256((root / relative).read_bytes()).hexdigest() != digest
        ):
            raise RuntimeError(
                f"Foraging input differs from the source epoch: {relative}"
            )
        bound.append(digest)
    for relative in (SOURCE, ARRAYS):
        digest = receipt.outputs.get(relative)
        if digest is None:
            raise RuntimeError(f"Foraging artifact is not bound: {relative}")
        check_bound_artifact(output, relative, digest, receipt)
    try:
        retained = TypeAdapter(dict[str, object]).validate_json(
            (output / SOURCE).read_bytes()
        )
    except ValidationError as error:
        raise RuntimeError("Foraging summary is not a mapping") from error
    if (
        set(retained)
        != {"schema_version", "study", "scope", "data", "summary", "arrays_sha256"}
        or retained["schema_version"] != SCHEMA_VERSION
        or retained["study"] != STUDY
        or retained["scope"] != SCOPE
        or retained["arrays_sha256"] != receipt.outputs[ARRAYS]
    ):
        raise RuntimeError("Foraging summary header or archive binding mismatch")
    try:
        stored = ForagingModelResults.load(output / ARRAYS)
    except (OSError, KeyError, ValueError, BadZipFile) as error:
        raise RuntimeError("Foraging archive cannot be read") from error
    if not summaries_agree(
        _plain(stored.summary), retained["summary"], FORAGING_TOLERANCE
    ):
        raise RuntimeError("Foraging archive summary differs from its summary file")
    if _plain(load_provenance(root)) != retained["data"]:
        raise RuntimeError("Foraging provenance differs from the committed derivation")
    replay = _foraging_replay(root, tuple(bound))
    if not summaries_agree(
        _plain(replay.results.summary), retained["summary"], FORAGING_TOLERANCE
    ):
        raise RuntimeError("Foraging summary does not replay from the committed table")
    if set(stored.arrays) != set(replay.results.arrays) or any(
        stored.arrays[name].shape != value.shape
        or not np.allclose(
            stored.arrays[name],
            value,
            rtol=FORAGING_TOLERANCE,
            atol=1e-12,
            equal_nan=True,
        )
        for name, value in replay.results.arrays.items()
    ):
        raise RuntimeError("Foraging arrays do not replay from the committed table")


def check_studies(
    output: Path,
    receipt: SystemsReceipt,
    root: Path = ROOT,
    condition: Conditioner = condition_loglikelihood,
) -> None:
    """Replay the synaptic studies natively and the foraging study from its table.

    The synaptic replay reruns both studies through the pinned native runner (or the
    ``condition`` a bounded test supplies); the foraging replay derives from the
    committed table and the authored belief file, so ``GNN_ROOT`` must be set to
    extract it.
    """
    check_synaptic(output, receipt, root, condition)
    check_foraging(output, receipt, root)
