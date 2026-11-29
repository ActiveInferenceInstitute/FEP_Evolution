"""Actual native GNN posterior/action scores on an authored mismatch coordinate."""

import numpy as np

from .active_inference import CategoricalModel
from .gnn_runtime import ModelExecution, action_values, model_identity, runtime_receipt
from .probability import FloatArray, gibbs_policy
from .source_admission import UpstreamError
from .switching_config import SwitchingConfig
from .switching_types import maximum_error


def _prior_execution(identity: str) -> ModelExecution:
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


def native_switching_tables(
    config: SwitchingConfig, model: CategoricalModel
) -> tuple[dict[str, FloatArray], ModelExecution]:
    """Keep A/B/C/D unchanged; only external policy precision varies.

    State is environment XOR inherited phenotype. Retain/switch maps this state
    by identity/swap; neither action changes the physical environment. Each
    lifetime resets its belief to authored D, an explicit memory restriction.
    """
    if model.A.shape != (2, 2) or model.B.shape != (2, 2, 2):
        raise ValueError("switching needs two mismatch states, cues and actions")
    expected: FloatArray = np.stack((np.eye(2), np.fliplr(np.eye(2))), axis=2)
    if maximum_error(model.B - expected) > 1e-12:
        raise ValueError("authored B must encode retain/switch mismatch coordinates")
    if maximum_error(model.D - np.array([0.5, 0.5])) > 1e-12:
        raise ValueError("the declared memoryless lifetime needs a symmetric prior")
    if maximum_error(model.A - np.flip(model.A, axis=(0, 1))) > 1e-12:
        raise ValueError("symmetric cue likelihood is needed by the declared control")
    identity = model_identity(model)
    before = _prior_execution(identity)
    beliefs: FloatArray = np.empty((2, 2))
    scores: FloatArray = np.empty((2, 2))
    information: FloatArray = np.empty((2, 2))
    for cue in range(2):
        posterior, _ = model.infer(cue)
        beliefs[cue] = posterior
        native_scores, native_information = action_values(model, posterior)
        scores[cue], information[cue] = native_scores, native_information
    policies: FloatArray = np.stack(
        [gibbs_policy(-scores, precision, axis=1) for precision in config.precision]
    )
    preference_only = gibbs_policy(information - scores, max(config.precision), axis=1)
    after = next(
        item for item in runtime_receipt().models if item.model_sha256 == identity
    )
    execution = ModelExecution(
        identity,
        after.posterior_calls - before.posterior_calls,
        after.action_score_calls - before.action_score_calls,
    )
    return {
        "model_A": model.A.copy(),
        "model_B": model.B.copy(),
        "model_C": model.C.copy(),
        "model_D": model.D.copy(),
        "controller_beliefs": beliefs,
        "controller_scores": scores,
        "controller_information": information,
        "native_policies": policies,
        "preference_only_policy": preference_only,
    }, execution
