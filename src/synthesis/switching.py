"""Native GNN phenotypic switching with exact finite shared-environment growth laws."""

import os
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from .gnn_runtime import runtime_receipt
from .probability import FloatArray
from .source_admission import UpstreamError, verify_source
from .source_lineage import ROOT
from .switching_bridges import bridge_controls, read_authored_utility
from .switching_comparator import COMPARATOR_MODEL, load_comparator_model
from .switching_config import SwitchingConfig
from .switching_controller import native_switching_tables
from .switching_design import strategy_policies
from .switching_growth import (
    history_law,
    offspring_matrices,
    path_growth,
    reference_growth,
    sampled_histories,
)
from .switching_statistics import summarize_switching
from .switching_types import SwitchingResult
from .upstream import load_gnn_model


def run_switching(
    config: SwitchingConfig,
    *,
    gnn_root: Path | None = None,
    model_path: Path | None = None,
    comparator_path: Path | None = None,
) -> SwitchingResult:
    """No epoch reset, source mutation or substitute posterior/scoring implementation.

    The cue-reading comparator conditions its authored prior natively on each cue
    of each authored world; blind comparators read no cue and need no model.
    """
    selected = os.environ.get("GNN_ROOT")
    root = gnn_root if gnn_root is not None else Path(selected) if selected else None
    if root is None:
        raise UpstreamError("Switching execution requires GNN_ROOT")
    path = ROOT / "models/phenotypic_switching.md" if model_path is None else model_path
    digest = sha256(path.read_bytes()).hexdigest()
    source = verify_source(root, "gnn")
    model = load_gnn_model(path, root)
    tables, execution = native_switching_tables(config, model)
    comparator_file = (
        ROOT / "models" / COMPARATOR_MODEL
        if comparator_path is None
        else comparator_path
    )
    comparator = load_comparator_model(
        comparator_file.name, models_dir=comparator_file.parent, root=root
    )
    comparator.check_config(config)
    comparator_beliefs, comparator_execution = comparator.native_beliefs()
    tables = {
        **tables,
        "comparator_reliability": comparator.reliabilities,
        "comparator_likelihood": comparator.likelihoods,
        "comparator_prior": comparator.prior,
        "comparator_habit": comparator.habits,
        "comparator_beliefs": comparator_beliefs,
    }
    regimes = tuple(
        product(config.persistence, config.world_reliability, config.switch_cost)
    )
    count = len(config.precision) + len(config.blind_switch) + 2
    uniforms: FloatArray = np.random.default_rng(config.seed).random(
        (config.replicates, config.horizon)
    )
    exact: FloatArray = np.empty((len(regimes), count))
    reference: FloatArray = np.empty(exact.shape)
    samples: FloatArray = np.empty((*exact.shape, config.replicates))
    path_values: FloatArray = np.empty((*exact.shape, (1 << config.horizon)))
    policies: FloatArray = np.empty((*exact.shape, 2, 2))
    matrices: FloatArray = np.empty((*exact.shape, 2, 2, 2))
    histories: FloatArray = np.empty((len(regimes), config.replicates, config.horizon))
    weights: FloatArray = np.empty((len(regimes), (1 << config.horizon)))
    all_histories, _ = history_law(config.horizon, 0.5)
    for index, (persistence, reliability, cost) in enumerate(regimes):
        environmental_paths, probabilities = history_law(config.horizon, persistence)
        sampled = sampled_histories(uniforms, persistence)
        histories[index], weights[index] = sampled, probabilities
        selected_policies = strategy_policies(config, tables, reliability, cost)
        policies[index] = selected_policies
        for strategy in range(count):
            policy: FloatArray = np.take(selected_policies, [strategy], axis=0).squeeze(
                axis=0
            )
            growth = offspring_matrices(
                policy,
                reliability,
                cost,
                config.match_offspring,
                config.mismatch_offspring,
            )
            matrices[index, strategy] = growth
            values = path_growth(growth, environmental_paths)
            path_values[index, strategy] = values
            exact[index, strategy] = float(probabilities @ values)
            reference[index, strategy] = reference_growth(
                growth, config.horizon, persistence
            )
            samples[index, strategy] = path_growth(growth, sampled)
    arrays: dict[str, FloatArray] = {
        **tables,
        "regimes": np.asarray(regimes),
        "uniforms": uniforms,
        "policies": policies,
        "offspring_matrices": matrices,
        "exact_histories": all_histories,
        "history_probability": weights,
        "sample_histories": histories,
        "exact_path_growth": path_values,
        "exact_growth": exact,
        "reference_growth": reference,
        "sample_growth": samples,
    }
    arrays.update(
        bridge_controls(config, model, arrays, read_authored_utility(path, source))
    )
    summary = summarize_switching(config, arrays)
    if (
        max(
            summary.enumeration_error,
            summary.neutral_growth_error,
            summary.preference_policy_error,
            summary.zero_precision_error,
            summary.uninformative_cue_error,
            summary.posterior_selection_error,
            summary.vfe_attainment_error,
            summary.policy_selection_error,
            summary.raw_score_shift_error,
            summary.agent_output_factorization_error,
        )
        > 1e-10
    ):
        raise RuntimeError("Switching enumeration or analytical control failed")
    native = runtime_receipt()
    if (
        source != verify_source(root, "gnn")
        or digest != sha256(path.read_bytes()).hexdigest()
        or comparator.file_sha256 != sha256(comparator_file.read_bytes()).hexdigest()
    ):
        raise UpstreamError(
            "Switching model or admitted upstream changed during execution"
        )
    if source.revision != native.revision or source.root != native.root:
        raise UpstreamError("Switching execution differs from admitted source")
    for value in arrays.values():
        value.setflags(write=False)
    return SwitchingResult(
        config,
        tuple(arrays.items()),
        summary,
        source,
        native,
        execution,
        digest,
        comparator_execution,
        comparator.file_sha256,
        comparator.identity,
    )
