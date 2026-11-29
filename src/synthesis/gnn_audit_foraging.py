"""Native GNN conditioning of the foraging belief along seeded recorded stays.

The reported foraging fits evaluate a closed form on the extracted tables. This
audit runs the native GNN posterior sequentially, one decision bin at a time,
along a seeded sample of recorded stays in every animal and compares each
belief with that closed form. It extends the categorical audit of the same file,
which conditions every count class natively and scores every action.
"""

from dataclasses import replace
from math import exp
from pathlib import Path
from typing import Final, cast

import numpy as np

from .foraging_belief import (
    BeliefModel,
    count_emission,
    load_belief_model,
)
from .foraging_models import (
    DecisionFrame,
    ForagingConfig,
    audit_stays,
    audit_taus,
    belief_design,
    build_frame,
    load_foraging_config,
    planned_calls,
)
from .foraging_records import load_patch_table
from .gnn_audit_categorical import audit_categorical
from .gnn_audit_types import (
    ModelAudit,
    ModelAuditReport,
    audit_arrays,
    execution_count,
    execution_delta,
)
from .gnn_runtime import condition_loglikelihood
from .probability import FloatArray, ProbabilityError
from .source_admission import UpstreamError
from .source_lineage import ROOT
from .upstream import GNNModelMetadata

TABLE: Final = ROOT / "data/empirical/webb2025_patches.npz"
"""Committed patch table the audited stays are drawn from."""
BOUNDARY: Final = (
    "Actual GNN posterior and negative-EFE scores for every count class of the "
    "authored emission, then the native posterior conditioned bin by bin along a "
    "seeded sample of recorded stays in every animal at the declared decay "
    "constants, each belief compared with the closed form on the extracted "
    "tables. The inert action, preferences are flat and the study "
    "evaluates no policy."
)


def _log(values: FloatArray) -> FloatArray:
    logs: FloatArray = np.full_like(values, -np.inf)
    _ = np.log(values, out=logs, where=values > 0)
    return logs


def _stay_errors(
    model: BeliefModel,
    frame: DecisionFrame,
    patch: int,
    tau_s: float,
    width_s: float,
) -> tuple[float, float, int]:
    """Largest belief and rate-estimate gaps along one stay, and its native calls."""
    first = frame.row_start.item(patch)
    bins = frame.n_bins.item(patch)
    rewards: FloatArray = frame.rows.n[first : first + bins].astype(np.float64)
    elapsed: FloatArray = np.arange(bins, dtype=np.float64) * width_s
    decay: FloatArray = np.exp(-elapsed / tau_s)
    exposure: FloatArray = tau_s * (1.0 - decay)
    closed = model.posterior(rewards, exposure)
    belief: FloatArray = model.prior.copy()
    belief_gap, rate_gap, calls = 0.0, 0.0, 0
    for k in range(bins):
        reference = cast(FloatArray, closed[k])
        gap: FloatArray = np.abs(belief - reference)
        belief_gap = max(belief_gap, float(np.max(gap)))
        rate_gap = max(
            rate_gap,
            decay.item(k) * abs(float(belief @ model.nodes - reference @ model.nodes)),
        )
        if k == bins - 1:
            break
        count = round(rewards.item(k + 1) - rewards.item(k))
        if not 0 <= count < model.classes - 1:
            raise ProbabilityError("a recorded bin reached the overflow class")
        bin_exposure = tau_s * (
            exp(-k * width_s / tau_s) - exp(-(k + 1) * width_s / tau_s)
        )
        likelihood = count_emission(model.nodes, bin_exposure, model.classes)
        belief, _ = condition_loglikelihood(
            belief, _log(cast(FloatArray, likelihood[count])), model.identity
        )
        calls += 1
    return belief_gap, rate_gap, calls


def audit_foraging_belief(
    path: Path, root: Path, metadata: GNNModelMetadata
) -> ModelAudit:
    """Categorical audit of the file plus native conditioning along recorded stays."""
    config: ForagingConfig = load_foraging_config()
    model = load_belief_model(
        belief_design(config), path.name, models_dir=path.parent, root=root
    )
    if model.file_sha256 != metadata.model_sha256:
        raise UpstreamError("Belief model changed between inspection and audit")
    if not np.allclose(
        count_emission(model.nodes, model.exposure_s, model.classes),
        model.emission,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ProbabilityError("the reference exposure does not return the authored A")
    before = execution_count(model.identity)
    base = audit_categorical(path, root, metadata)
    frame = build_frame(load_patch_table(TABLE), config)
    stays = audit_stays(frame, config)
    taus = audit_taus(config)
    started = execution_count(model.identity)
    belief_gaps: FloatArray = np.zeros(stays.size)
    rate_gaps: FloatArray = np.zeros(stays.size)
    calls: FloatArray = np.zeros(stays.size)
    for position in range(stays.size):
        belief_gaps[position], rate_gaps[position], used = _stay_errors(
            model,
            frame,
            stays.item(position),
            taus[position % len(taus)],
            config.bin_width_s,
        )
        calls[position] = used
    sequential = execution_delta(started)
    expected = planned_calls(frame, stays)
    if (sequential.posterior_calls, sequential.action_score_calls) != (expected, 0):
        raise UpstreamError("Native stay conditioning lost or acquired calls")
    worst = max(float(np.max(belief_gaps)), float(np.max(rate_gaps)))
    if worst > config.native_audit_tolerance:
        raise ProbabilityError(
            f"native belief differs from the closed form by {worst:.3e}"
        )
    report: ModelAuditReport = replace(
        base.report,
        posterior_error=max(base.report.posterior_error, worst),
        execution=execution_delta(before),
        boundary=BOUNDARY,
    )
    animals: FloatArray = np.take(frame.animal, stays).astype(np.float64)
    return ModelAudit(
        report,
        base.arrays
        + audit_arrays(
            stay_patches=stays.astype(np.float64),
            stay_animals=animals,
            stay_decay_s=np.array(
                [taus[i % len(taus)] for i in range(stays.size)], dtype=np.float64
            ),
            stay_native_calls=calls,
            stay_belief_gap=belief_gaps,
            stay_rate_gap=rate_gaps,
        ),
    )
