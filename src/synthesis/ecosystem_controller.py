"""Source-authored finite controller tables computed by actual native GNN methods."""

import numpy as np

from .active_inference import CategoricalModel
from .ecosystem_config import EcosystemConfig
from .ecosystem_transition import resource_kernel
from .ecosystem_types import ControllerTables
from .gnn_runtime import ModelExecution, action_values, model_identity, runtime_receipt
from .probability import FloatArray, ProbabilityError, gibbs_policy
from .source_admission import UpstreamError


def _max_abs(values: FloatArray) -> float:
    """Reduce explicitly typed float64 elements without NumPy scalar ambiguity."""
    return max(abs(values.item(index)) for index in range(values.size))


def _previous_execution(identity: str) -> ModelExecution:
    """An absent production epoch has zero calls; other admission errors propagate."""
    try:
        receipt = runtime_receipt()
    except UpstreamError as error:
        if error.reason != "No GNN production execution has been admitted":
            raise
        return ModelExecution(identity, 0, 0)
    return next(
        (item for item in receipt.models if item.model_sha256 == identity),
        ModelExecution(identity, 0, 0),
    )


def native_controller(
    config: EcosystemConfig, model: CategoricalModel
) -> tuple[ControllerTables, ModelExecution, float]:
    """Cache the exact finite lifetime controller; no local scoring oracle is used.

    Every newborn starts from authored D, so each cue/type table is reusable.
    B predicts the fair-partner-action marginal of the coupled world, even when
    actual evolved partner policies differ from that stipulated approximation.
    """
    if model.A.shape != (2, 2) or model.B.shape != (2, 2, 2):
        raise ProbabilityError(
            "ecosystem controller must have two states, cues and actions"
        )
    world = resource_kernel(config, 1.0)
    first_marginal: FloatArray = np.mean(world, axis=3)
    second_marginal: FloatArray = np.mean(world, axis=2)
    marginal_error = max(
        _max_abs(model.B - first_marginal),
        _max_abs(model.B - second_marginal),
    )
    if marginal_error > 1e-12:
        raise ProbabilityError(
            "authored B must equal the uniform-partner-action marginal of joint K"
        )
    identity = model_identity(model)
    previous = _previous_execution(identity)
    beliefs: FloatArray = np.empty((2, 2))
    scores: FloatArray = np.empty((2, 2))
    policies: FloatArray = np.empty((2, 2, 2))
    for cue in range(2):
        belief, _ = model.infer(cue)
        beliefs[cue] = belief
        cue_scores, _ = action_values(model, belief)
        scores[cue] = cue_scores
        for genotype in range(2):
            policies[genotype, cue] = gibbs_policy(
                -cue_scores, config.precision[genotype]
            )
    observed = next(
        item for item in runtime_receipt().models if item.model_sha256 == identity
    )
    execution = ModelExecution(
        identity,
        observed.posterior_calls - previous.posterior_calls,
        observed.action_score_calls - previous.action_score_calls,
    )
    for values in (beliefs, scores, policies):
        values.setflags(write=False)
    return (
        ControllerTables(model.A, beliefs, scores, policies),
        execution,
        marginal_error,
    )
