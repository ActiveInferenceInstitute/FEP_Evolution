"""Portable custody and finite-study contracts for native phenotype switching."""

from pathlib import Path
from typing import cast

import numpy as np
from numpy.lib.npyio import NpzFile
from pydantic import Field

from .model_audit_receipt import (
    AdmittedSource,
    Digest,
    Evidence,
    NativeExecution,
    NativeReceipt,
    ParityError,
    SystemsReceipt,
    check_bound_artifact,
    check_native,
)
from .probability import FloatArray
from .source_lineage import ROOT
from .switching_comparator import CUE_COUNT, parse_comparator_source
from .switching_config import SwitchingConfig
from .switching_design import strategy_names
from .switching_statistics import SCOPE


class SwitchingSummaryReceipt(Evidence):
    scope: str = Field(min_length=1)
    strategies: tuple[str, ...]
    regime_count: int = Field(ge=1, le=96)
    exact_history_count: int = Field(ge=4, le=1024)
    native_policy_cache: str = Field(min_length=1)
    enumeration_error: ParityError
    neutral_growth_error: ParityError
    preference_policy_error: ParityError
    zero_precision_error: ParityError
    uninformative_cue_error: ParityError
    posterior_selection_error: ParityError
    vfe_attainment_error: ParityError
    policy_selection_error: ParityError
    raw_score_shift_error: ParityError
    agent_output_factorization_error: ParityError
    maximum_mc_error: float = Field(ge=0)
    maximum_mc_standardized_error: float = Field(ge=0)
    best_native_minus_blind_grid: float
    worst_native_minus_blind_grid: float


class SwitchingReceipt(Evidence):
    config: SwitchingConfig
    summary: SwitchingSummaryReceipt
    source: AdmittedSource
    native: NativeReceipt
    execution: NativeExecution
    model_sha256: Digest
    comparator_execution: NativeExecution
    comparator_sha256: Digest
    comparator_identity: Digest
    arrays_sha256: Digest
    array_shapes: tuple[tuple[str, tuple[int, ...]], ...]
    local_sources: tuple[tuple[str, Digest], ...]


def check_comparator_tables(output: Path, study: SwitchingReceipt, root: Path) -> None:
    """The retained comparator tables are those of the digest-bound model text.

    The text is read without a GNN runtime, as the model's digest is already bound
    by the receipt's source epoch; the retained fingerprint and arrays must match.
    """
    authored = parse_comparator_source(
        (root / "models/switching_comparator.md").read_text(encoding="utf-8")
    )
    if authored.identity != study.comparator_identity:
        raise RuntimeError("Switching comparator tables differ from the authored model")
    with cast(
        NpzFile, np.load(output / "switching/arrays.npz", allow_pickle=False)
    ) as archive:
        retained = {
            name: cast(FloatArray, archive[name])
            for name in (
                "comparator_likelihood",
                "comparator_prior",
                "comparator_habit",
            )
        }
    for name, table in (
        ("comparator_likelihood", authored.likelihoods),
        ("comparator_prior", authored.prior),
        ("comparator_habit", authored.habits),
    ):
        if not np.array_equal(retained[name], table):
            raise RuntimeError(f"Switching archive {name} differs from the model")


def check_switching(output: Path, receipt: SystemsReceipt, root: Path = ROOT) -> None:
    relative = "switching/summary.json"
    if relative not in receipt.outputs:
        raise RuntimeError("Missing switching summary")
    check_bound_artifact(output, relative, receipt.outputs[relative], receipt)
    study = SwitchingReceipt.model_validate_json((output / relative).read_bytes())
    if study.summary.scope != SCOPE:
        raise RuntimeError("Study scope mismatch for " + relative)
    if study.source != receipt.gnn:
        raise RuntimeError("Switching source admission mismatch")
    check_native(study.native, receipt)
    if (
        len(dict(study.local_sources)) != len(study.local_sources)
        or dict(study.local_sources) != receipt.local_sources
    ):
        raise RuntimeError("Switching local source epoch mismatch")
    config = SwitchingConfig.model_validate_json(
        (root / "config/switching.json").read_bytes()
    )
    if study.config != config:
        raise RuntimeError("Switching design differs from source-bound configuration")
    if study.model_sha256 != receipt.local_sources.get(
        "models/phenotypic_switching.md"
    ):
        raise RuntimeError("Switching authored model source mismatch")
    execution = study.execution
    if (execution.posterior_calls, execution.action_score_calls) != (2, 4):
        raise RuntimeError("Switching controller lacks actual native table calls")
    comparator = study.comparator_execution
    if (
        study.comparator_sha256
        != receipt.local_sources.get("models/switching_comparator.md")
        or comparator.model_sha256 != study.comparator_sha256
    ):
        raise RuntimeError("Switching comparator model source mismatch")
    if comparator.action_score_calls != 0:
        raise RuntimeError("Switching comparator lacks its native posterior calls")
    family = receipt.production_families.get("switching")
    if family is None or sorted(family, key=lambda item: item.model_sha256) != sorted(
        (execution, comparator), key=lambda item: item.model_sha256
    ):
        raise RuntimeError("Switching native delta differs from production family")
    native = {item.model_sha256: item for item in study.native.models}
    total = {item.model_sha256: item for item in receipt.gnn_production.models}
    if execution.model_sha256 not in native or comparator.model_sha256 not in native:
        raise RuntimeError("Switching controller missing from native snapshot")
    for identity, model in native.items():
        if (
            identity not in total
            or model.posterior_calls > total[identity].posterior_calls
            or model.action_score_calls > total[identity].action_score_calls
        ):
            raise RuntimeError("Switching native snapshot exceeds production epoch")
    snapshot = native[execution.model_sha256]
    if (
        snapshot.posterior_calls < 2
        or snapshot.action_score_calls < 4
        or native[comparator.model_sha256].posterior_calls < comparator.posterior_calls
    ):
        raise RuntimeError("Switching native snapshot omits its completed delta")
    regimes = (
        len(config.persistence)
        * len(config.world_reliability)
        * len(config.switch_cost)
    )
    strategies = strategy_names(config)
    if (
        study.summary.regime_count != regimes
        or study.summary.strategies != strategies
        or study.summary.exact_history_count != (1 << config.horizon)
    ):
        raise RuntimeError("Switching retained finite design is incomplete")
    shapes = dict(study.array_shapes)
    if len(shapes) != len(study.array_shapes) or any(
        not shape or any(dimension < 1 for dimension in shape)
        for shape in shapes.values()
    ):
        raise RuntimeError("Switching archive shape evidence is empty or duplicated")
    worlds = shapes.get("comparator_reliability")
    if worlds is None or comparator.posterior_calls != CUE_COUNT * worlds[0]:
        raise RuntimeError("Switching comparator lacks its native posterior calls")
    count, histories = len(strategies), (1 << config.horizon)
    required = {
        "regimes": (regimes, 3),
        "policies": (regimes, count, 2, 2),
        "offspring_matrices": (regimes, count, 2, 2, 2),
        "native_policies": (len(config.precision), 2, 2),
        "comparator_beliefs": (worlds[0], CUE_COUNT, 2),
        "comparator_likelihood": (worlds[0], CUE_COUNT, 2),
        "comparator_prior": (2,),
        "comparator_habit": (2, 2),
        "controller_beliefs": (2, 2),
        "controller_scores": (2, 2),
        "controller_information": (2, 2),
        "preference_only_policy": (2, 2),
        "model_A": (2, 2),
        "model_B": (2, 2, 2),
        "model_C": (2,),
        "model_D": (2,),
        "exact_growth": (regimes, count),
        "reference_growth": (regimes, count),
        "sample_growth": (regimes, count, config.replicates),
        "sample_histories": (regimes, config.replicates, config.horizon),
        "exact_histories": (histories, config.horizon),
        "history_probability": (regimes, histories),
        "exact_path_growth": (regimes, count, histories),
        "paired_advantage": (regimes, config.replicates),
        "paired_advantage_mcse": (regimes,),
    }
    if any(shapes.get(name) != shape for name, shape in required.items()):
        raise RuntimeError("Switching archive omits declared finite study carriers")
    if (
        study.summary.worst_native_minus_blind_grid
        > study.summary.best_native_minus_blind_grid
    ):
        raise RuntimeError("Switching contrast range is reversed")
    check_bound_artifact(output, "switching/arrays.npz", study.arrays_sha256, receipt)
    check_comparator_tables(output, study, root)
