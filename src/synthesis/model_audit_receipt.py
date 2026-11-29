"""Portable evidence checks for exhaustive, separately executed GNN model audits."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, cast

import numpy as np
from numpy.lib.npyio import NpzFile
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .dirichlet_model import (
    DIRICHLET_MODEL,
    DIRICHLET_OBSERVATIONS,
    DIRICHLET_STATES,
    LEARNING_RECORD,
    parse_dirichlet_source,
)
from .experiment_reference import (
    REFERENCE_MODEL,
    REFERENCE_RECORD,
    REPORT_COUNT,
    parse_reference_source,
)
from .experiment_reference import STATE_COUNT as REFERENCE_STATES
from .foraging_belief import BELIEF_MODEL
from .gnn_audit_comparator import POSTERIOR_CASES as COMPARATOR_POSTERIOR_CASES
from .gnn_audit_dirichlet import POSTERIOR_CASES as DIRICHLET_POSTERIOR_CASES
from .gnn_audit_filter import POSTERIOR_CASES as FILTER_POSTERIOR_CASES
from .gnn_audit_precision import POSTERIOR_CASES as PRECISION_POSTERIOR_CASES
from .gnn_audit_reference import POSTERIOR_CASES as REFERENCE_POSTERIOR_CASES
from .observation_sufficiency import (
    MODEL,
    POSTERIOR_CASES,
    RECORD_COUNT,
    SEMANTICS,
    STATE_COUNT,
)
from .observation_sufficiency_report import ARTIFACT, load_observation_evidence
from .paired_exit_survey import MODEL as PAIRED_MODEL
from .paired_exit_survey import POSTERIOR_CASES as PAIRED_POSTERIOR_CASES
from .paired_exit_survey import RECORD_COUNT as PAIRED_RECORD_COUNT
from .paired_exit_survey import SEMANTICS as PAIRED_SEMANTICS
from .paired_exit_survey_report import ARTIFACT as PAIRED_ARTIFACT
from .paired_exit_survey_report import load_paired_survey_evidence
from .probability import ProbabilityError
from .rg_filter_model import FILTER_MODEL
from .rg_filter_model import RECORD_COUNT as FILTER_RECORD_COUNT
from .rg_filter_model import SEMANTICS as FILTER_SEMANTICS
from .source_admission import UpstreamError
from .source_lineage import ROOT
from .switching_comparator import COMPARATOR_MODEL, CUE_COUNT
from .switching_comparator import SEMANTICS as COMPARATOR_SEMANTICS
from .switching_comparator import STATE_COUNT as COMPARATOR_STATES
from .synaptic_precision import PRECISION_MODEL, SCREEN_OBSERVATIONS, SCREEN_STATES

type Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type Count = Annotated[int, Field(ge=0)]
type ParityError = Annotated[float, Field(ge=0, le=1e-10)]

OWNER = "src/gnn/execute/jax/semantic_runner.py"
PASSIVE_AUDIT: Final[
    dict[
        str,
        tuple[
            Literal[
                "finite_categorical_observation_hmm", "finite_paired_observation_hmm"
            ],
            int,
            int,
        ],
    ]
] = {
    MODEL: (SEMANTICS, RECORD_COUNT, POSTERIOR_CASES),
    PAIRED_MODEL: (PAIRED_SEMANTICS, PAIRED_RECORD_COUNT, PAIRED_POSTERIOR_CASES),
    FILTER_MODEL: (FILTER_SEMANTICS, FILTER_RECORD_COUNT, FILTER_POSTERIOR_CASES),
}


TWO_STATE_AUDIT: Final[dict[str, tuple[int, int, int]]] = {
    COMPARATOR_MODEL: (COMPARATOR_STATES, CUE_COUNT, COMPARATOR_POSTERIOR_CASES),
    REFERENCE_MODEL: (REFERENCE_STATES, REPORT_COUNT, REFERENCE_POSTERIOR_CASES),
}
"""Two-state passive models: states, observations and native posterior cases."""


class Evidence(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )


class AdmittedSource(Evidence):
    root: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    owners: tuple[tuple[str, Digest], ...]


class NativeExecution(Evidence):
    model_sha256: Digest
    posterior_calls: Count
    action_score_calls: Count


class NativeReceipt(Evidence):
    root: str
    revision: str
    owner_sha256: Digest
    jax_version: str = Field(min_length=1)
    models: tuple[NativeExecution, ...]
    gnn_version: str = Field(min_length=1)
    semantics: str = Field(min_length=1)


class Dimension(Evidence):
    value: int | None
    source: str


class ModelMetadata(Evidence):
    gnn_version: str
    revision: str
    model_sha256: Digest
    model_name: str
    model_kind: Literal["discrete", "continuous"]
    gnn_section: str | None
    extraction_schema_version: str
    num_states: int = Field(ge=1)
    num_observations: int = Field(ge=1)
    num_actions: int = Field(ge=1)
    dimension_provenance: dict[str, Dimension]
    connections: tuple[tuple[str, str, str], ...]
    ontology_mapping: dict[str, str]


class ModelAuditReceipt(Evidence):
    path: str
    metadata: ModelMetadata
    semantics: Literal[
        "categorical_pomdp",
        "finite_phase_gaussian_hmm",
        "finite_categorical_observation_hmm",
        "finite_paired_observation_hmm",
        "finite_precision_screen_hmm",
        "finite_dirichlet_learning_hmm",
    ]
    states: int = Field(ge=1)
    observations: int = Field(ge=1)
    authored_actions: Count
    posterior_cases: int = Field(ge=1)
    action_cases: Count
    normalization_error: ParityError
    posterior_error: ParityError
    evidence_error: ParityError
    score_error: ParityError | None
    smoke_probability_mass: float
    execution: NativeExecution
    boundary: str = Field(min_length=1)


class AllModelsReceipt(Evidence):
    source: AdmittedSource
    native: NativeReceipt
    models: tuple[ModelAuditReceipt, ...]
    artifacts: tuple[tuple[str, Digest], ...]
    local_sources: tuple[tuple[str, Digest], ...]
    epoch: Literal["dedicated_all_models"]


class SystemsReceipt(BaseModel):
    """Typed view of the outer receipt independent of native model execution."""

    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True)
    local_sources: dict[str, Digest]
    outputs: dict[str, Digest]
    gnn: AdmittedSource
    gnn_production: NativeReceipt
    production_families: dict[str, tuple[NativeExecution, ...]]


def check_native(native: NativeReceipt, receipt: SystemsReceipt) -> None:
    source = receipt.gnn
    if not source.owners or len(dict(source.owners)) != len(source.owners):
        raise RuntimeError("Missing or duplicate admitted GNN source owners")
    if (
        native.root != source.root
        or native.revision != source.revision
        or native.owner_sha256 != dict(source.owners).get(OWNER)
        or native.gnn_version != receipt.gnn_production.gnn_version
        or native.jax_version != receipt.gnn_production.jax_version
    ):
        raise RuntimeError("Study native GNN source/version mismatch")
    if len({m.model_sha256 for m in native.models}) != len(native.models):
        raise RuntimeError("Duplicate native model counters")


def check_bound_artifact(
    output: Path, relative: str, digest: str, receipt: SystemsReceipt
) -> None:
    path = (output / relative).resolve()
    if (
        Path(relative).is_absolute()
        or ".." in Path(relative).parts
        or not path.is_relative_to(output.resolve())
        or receipt.outputs.get(relative) != digest
        or sha256(path.read_bytes()).hexdigest() != digest
    ):
        raise RuntimeError(f"Study artifact hash/path mismatch: {relative}")


FORAGING_LEDGER: Final = "foraging-study.json"
"""Retained foraging study whose belief ledger records the stay audit plan."""


class StayPlan(BaseModel):
    """The native stay audit planned by the study, as its retained ledger records it."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")
    stays_per_animal: int = Field(ge=1)
    stays: int = Field(ge=1)
    native_calls: Count
    decay_constants_s: tuple[float, ...] = Field(min_length=1)
    tolerance: float = Field(gt=0)


class _BeliefLedger(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")
    native_audit: StayPlan


class _StudySummary(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")
    belief: _BeliefLedger


class _ForagingLedger(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")
    summary: _StudySummary


def load_stay_plan(output: Path, receipt: SystemsReceipt) -> StayPlan:
    """The stay plan retained in the receipt-bound foraging study ledger."""
    digest = receipt.outputs.get(FORAGING_LEDGER)
    if digest is None:
        raise RuntimeError("Foraging study ledger is not bound to the receipt")
    check_bound_artifact(output, FORAGING_LEDGER, digest, receipt)
    try:
        ledger = _ForagingLedger.model_validate_json(
            (output / FORAGING_LEDGER).read_bytes()
        )
    except ValidationError as error:
        raise RuntimeError("Foraging study ledger lacks its stay audit plan") from error
    return ledger.summary.belief.native_audit


def check_stay_audit(archive: Path, model: ModelAuditReceipt, plan: StayPlan) -> None:
    """Require the retained stay conditioning behind the foraging belief's audit.

    The categorical branch alone passes with a few dozen posterior calls, so the
    sequential conditioning along recorded stays must be present in the archive.
    It must be the plan the study ledger records: the planned number of stays and
    native calls, the planned stays in every animal, the planned decay constants,
    every gap within the ledger's tolerance, and the calls inside the model's
    retained call count.
    """
    with archive.open("rb") as stream:
        witness: NpzFile[np.float64] = NpzFile(stream, allow_pickle=False)
        with witness:
            calls = np.asarray(witness["stay_native_calls"], dtype=np.float64)
            belief = np.asarray(witness["stay_belief_gap"], dtype=np.float64)
            rate = np.asarray(witness["stay_rate_gap"], dtype=np.float64)
            animals = np.asarray(witness["stay_animals"], dtype=np.float64)
            decay = np.asarray(witness["stay_decay_s"], dtype=np.float64)
    stays = int(calls.size)
    per_animal = Counter(float(animals.item(i)) for i in range(animals.size))
    decays = {float(decay.item(i)) for i in range(decay.size)}
    if (
        stays != plan.stays
        or any(array.size != stays for array in (belief, rate, animals, decay))
        or any(
            not bool(np.all(np.isfinite(array)))
            for array in (calls, belief, rate, decay)
        )
        or float(np.sum(calls)) != float(plan.native_calls)
        or set(per_animal.values()) != {plan.stays_per_animal}
        or decays != set(plan.decay_constants_s)
        or float(np.max(belief)) > plan.tolerance
        or float(np.max(rate)) > plan.tolerance
        or model.execution.posterior_calls
        < float(np.sum(calls)) + 2 * model.posterior_cases + 4
    ):
        raise RuntimeError("Foraging belief audit lacks its native stay conditioning")


def _bound_record(output: Path, receipt: SystemsReceipt, relative: str) -> object:
    digest = receipt.outputs.get(relative)
    if digest is None:
        raise RuntimeError(f"Study model record is not bound: {relative}")
    check_bound_artifact(output, relative, digest, receipt)
    try:
        return cast(object, json.loads((output / relative).read_bytes()))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Study model record is not JSON: {relative}") from error


def _bound_text(receipt: SystemsReceipt, root: Path, relative: str) -> tuple[str, str]:
    digest = receipt.local_sources.get(relative)
    data = (root / relative).read_bytes()
    if digest is None or sha256(data).hexdigest() != digest:
        raise RuntimeError(f"Study model differs from the source epoch: {relative}")
    return data.decode("utf-8"), digest


def check_study_models(
    output: Path, receipt: SystemsReceipt, root: Path = ROOT
) -> None:
    """Retained study records carry the tables of their digest-bound model text.

    The experiment's Bayes reference tables and the extensions study's Dirichlet
    concentrations feed reported values. Each retained ledger is compared with the
    tables read, without a GNN runtime, from the model text whose digest the
    receipt's source epoch already binds.
    """
    reference_file = f"models/{REFERENCE_MODEL}"
    learner_file = f"models/{DIRICHLET_MODEL}"
    reference_text, _ = _bound_text(receipt, root, reference_file)
    learner_text, learner_sha = _bound_text(receipt, root, learner_file)
    try:
        parse_reference_source(reference_text).check_record(
            _bound_record(output, receipt, REFERENCE_RECORD)
        )
        parse_dirichlet_source(learner_text).check_record(
            _bound_record(output, receipt, LEARNING_RECORD), learner_sha
        )
    except (ProbabilityError, UpstreamError) as error:
        raise RuntimeError(
            "Study model record differs from its digest-bound authored model"
        ) from error


def check_all_models(output: Path, receipt: SystemsReceipt, root: Path = ROOT) -> None:
    summary = "gnn-audit/summary.json"
    if summary not in receipt.outputs:
        raise RuntimeError("Missing retained model audit summary")
    check_bound_artifact(output, summary, receipt.outputs[summary], receipt)
    report = AllModelsReceipt.model_validate_json((output / summary).read_bytes())
    if report.source != receipt.gnn:
        raise RuntimeError("Model audit source admission mismatch")
    if (
        len(dict(report.local_sources)) != len(report.local_sources)
        or dict(report.local_sources) != receipt.local_sources
    ):
        raise RuntimeError("Model audit local source epoch mismatch")
    check_native(report.native, receipt)
    expected = {
        Path(path).name: digest
        for path, digest in receipt.local_sources.items()
        if len(Path(path).parts) == 2
        and Path(path).parts[0] == "models"
        and Path(path).suffix == ".md"
    }
    names = [model.path for model in report.models]
    if not expected or len(set(names)) != len(names) or set(names) != set(expected):
        raise RuntimeError("Model audit omitted or duplicated authored models")
    totals: dict[str, tuple[int, int]] = {}
    for model in report.models:
        metadata, execution = model.metadata, model.execution
        if (
            metadata.model_sha256 != expected[model.path]
            or metadata.revision != receipt.gnn.revision
            or metadata.gnn_version != report.native.gnn_version
            or not metadata.ontology_mapping
            or not metadata.dimension_provenance
        ):
            raise RuntimeError(f"Model audit metadata source mismatch: {model.path}")
        if abs(model.smoke_probability_mass - 1.0) > 1e-10:
            raise RuntimeError("Model audit smoke probability is not normalized")
        if execution.posterior_calls < model.posterior_cases:
            raise RuntimeError(
                "Model audit has zero or insufficient native posterior calls"
            )
        if model.path == "synaptic_sequence.md":
            if (
                model.semantics != "finite_phase_gaussian_hmm"
                or (model.states, model.observations, model.posterior_cases)
                != (5, 20, 3)
                or model.authored_actions != 0
                or model.action_cases != 0
                or execution.action_score_calls != 0
                or execution.posterior_calls != 3
                or model.score_error is not None
            ):
                raise RuntimeError(
                    "Gaussian HMM audit invented actions or changed its adapter"
                )
        elif model.path in TWO_STATE_AUDIT:
            states, records, native_calls = TWO_STATE_AUDIT[model.path]
            if (
                model.semantics != COMPARATOR_SEMANTICS
                or metadata.model_kind != "discrete"
                or (model.states, model.observations, model.posterior_cases)
                != (states, records, native_calls)
                or (metadata.num_states, metadata.num_observations) != (states, records)
                or model.authored_actions != 0
                or model.action_cases != 0
                or execution.action_score_calls != 0
                or execution.posterior_calls != native_calls
                or execution.model_sha256 != metadata.model_sha256
                or model.score_error is not None
            ):
                raise RuntimeError(
                    "Comparator or reference audit invented actions or changed its carrier"
                )
        elif model.path == PRECISION_MODEL:
            if (
                model.semantics != "finite_precision_screen_hmm"
                or (model.states, model.observations, model.posterior_cases)
                != (SCREEN_STATES, SCREEN_OBSERVATIONS, PRECISION_POSTERIOR_CASES)
                or (metadata.num_states, metadata.num_observations)
                != (SCREEN_STATES, SCREEN_OBSERVATIONS)
                or metadata.model_kind != "discrete"
                or model.authored_actions != 0
                or model.action_cases != 0
                or execution.action_score_calls != 0
                or execution.posterior_calls != PRECISION_POSTERIOR_CASES
                or execution.model_sha256 != metadata.model_sha256
                or model.score_error is not None
            ):
                raise RuntimeError(
                    "Precision screen audit invented actions or changed its carrier"
                )
        elif model.path == DIRICHLET_MODEL:
            if (
                model.semantics != "finite_dirichlet_learning_hmm"
                or (model.states, model.observations, model.posterior_cases)
                != (DIRICHLET_STATES, DIRICHLET_OBSERVATIONS, DIRICHLET_POSTERIOR_CASES)
                or (metadata.num_states, metadata.num_observations)
                != (DIRICHLET_STATES, DIRICHLET_OBSERVATIONS)
                or metadata.model_kind != "discrete"
                or model.authored_actions != 0
                or model.action_cases != 0
                or execution.action_score_calls != 0
                or execution.posterior_calls != DIRICHLET_POSTERIOR_CASES
                or execution.model_sha256 != metadata.model_sha256
                or model.score_error is not None
            ):
                raise RuntimeError(
                    "Dirichlet learner audit invented actions or changed its carrier"
                )
        elif model.path in PASSIVE_AUDIT:
            semantics, records, native_calls = PASSIVE_AUDIT[model.path]
            if (
                model.semantics != semantics
                or metadata.model_kind != "discrete"
                or (model.states, model.observations, model.posterior_cases)
                != (STATE_COUNT, records, native_calls)
                or (metadata.num_states, metadata.num_observations)
                != (STATE_COUNT, records)
                or model.authored_actions != 0
                or model.action_cases != 0
                or execution.action_score_calls != 0
                or execution.posterior_calls != native_calls
                or execution.model_sha256 != metadata.model_sha256
                or model.score_error is not None
            ):
                raise RuntimeError(
                    "Passive observation audit invented actions or changed its carrier"
                )
        elif (
            model.semantics != "categorical_pomdp"
            or (model.states, model.observations, model.authored_actions)
            != (metadata.num_states, metadata.num_observations, metadata.num_actions)
            or model.posterior_cases > model.observations
            or model.action_cases != model.posterior_cases * model.authored_actions
            or execution.posterior_calls < 2 * model.posterior_cases + 4
            or execution.action_score_calls
            < 2 * model.posterior_cases * (model.authored_actions + 1) + 8
            or model.score_error is None
        ):
            raise RuntimeError(
                "Categorical audit lacks all-action native score coverage"
            )
        p, a = totals.get(execution.model_sha256, (0, 0))
        totals[execution.model_sha256] = (
            p + execution.posterior_calls,
            a + execution.action_score_calls,
        )
    observed = {
        model.model_sha256: (model.posterior_calls, model.action_score_calls)
        for model in report.native.models
    }
    if totals != observed:
        raise RuntimeError(
            "Model audit counters differ from its dedicated native epoch"
        )
    artifacts = dict(report.artifacts)
    if len(artifacts) != len(report.artifacts) or set(artifacts) != {
        Path(name).stem + ".npz" for name in expected
    }:
        raise RuntimeError("Model audit archives do not cover every authored model")
    for name, digest in report.artifacts:
        check_bound_artifact(output, "gnn-audit/" + name, digest, receipt)
    for model in report.models:
        if model.path == BELIEF_MODEL:
            check_stay_audit(
                output / "gnn-audit" / (Path(model.path).stem + ".npz"),
                model,
                load_stay_plan(output, receipt),
            )
    check_study_models(output, receipt, root)
    try:
        if MODEL in expected:
            _ = load_observation_evidence(output / ARTIFACT)
        if PAIRED_MODEL in expected:
            _ = load_paired_survey_evidence(output / PAIRED_ARTIFACT)
    except ProbabilityError as error:
        raise RuntimeError(
            "Passive observation archive failed its rational census check"
        ) from error
