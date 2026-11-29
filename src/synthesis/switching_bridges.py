"""Diagnostics for four admitted Lean bridges, under the agent's predictive law."""

from math import exp, log
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.special import logsumexp

from .active_inference import CategoricalModel
from .probability import (
    FloatArray,
    entropy,
    gibbs_logits,
    kl_divergence,
    variational_free_energy,
)
from .selection import replicator_mutator
from .source_admission import SourceReceipt, UpstreamError
from .switching_config import SwitchingConfig
from .upstream import extractor_module


class UtilitySpec(Protocol):
    C_vector: list[float] | None


@runtime_checkable
class UtilityExtractor(Protocol):
    def extract_pomdp_from_file(
        self,
        path: Path,
        *,
        strict_validation: bool,
        strict_probabilities: bool,
        on_error: str,
        insert_default_c: bool,
    ) -> UtilitySpec | None: ...


def read_authored_utility(path: Path, source: SourceReceipt) -> FloatArray:
    """Read raw C through actual admitted GNN extraction, preserving its additive gauge."""
    with extractor_module(source) as extractor:
        if not isinstance(extractor, UtilityExtractor):
            raise UpstreamError("GNN utility extraction API is unavailable")
        parsed = extractor.extract_pomdp_from_file(
            path,
            strict_validation=True,
            strict_probabilities=True,
            on_error="raise",
            insert_default_c=False,
        )
        if parsed is None:
            raise UpstreamError("GNN raw utility did not parse")
        values: FloatArray = np.array(parsed.C_vector, dtype=np.float64, copy=True)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise UpstreamError("Switching diagnostic requires two finite raw utilities")
    return values


def bridge_controls(
    config: SwitchingConfig,
    model: CategoricalModel,
    arrays: dict[str, FloatArray],
    raw_utility: FloatArray,
) -> dict[str, FloatArray]:
    """Compare native cached outputs to independent finite formulas, without calls.

    The posterior is treated as initialState when constructing the action/state
    joint. This is an agent-model arithmetic output expectation, separate from
    the mismatched physical world and finite-horizon population log abundance.
    """
    selection: FloatArray = np.empty((2, 2))
    vfe: FloatArray = np.empty((2, 2))
    efe: FloatArray = np.empty((2, 2))
    raw_reference: FloatArray = np.empty((2, 2))
    policy_selection: FloatArray = np.empty(arrays["native_policies"].shape)
    joint: FloatArray = np.empty((len(config.precision), 2, 2, 2))
    expected: FloatArray = np.empty((len(config.precision), 2, 2))
    shift_value: np.float64 = logsumexp(raw_utility)
    shift = float(shift_value)
    for cue in range(2):
        likelihood: FloatArray = np.take(model.A, [cue], axis=0).squeeze(axis=0)
        posterior: FloatArray = np.take(
            arrays["controller_beliefs"], [cue], axis=0
        ).squeeze(axis=0)
        selection[cue] = replicator_mutator(model.D, np.log(likelihood))
        evidence = float(model.D @ likelihood)
        vfe[cue] = (
            variational_free_energy(posterior, model.D, likelihood),
            -log(evidence),
        )
        predictive: FloatArray = np.empty((2, 2))
        for action in range(2):
            transition: FloatArray = np.take(model.B, [action], axis=2).squeeze(axis=2)
            states: FloatArray = transition @ posterior
            predictive[:, action] = states
            outcomes: FloatArray = model.A @ states
            ambiguity = sum(
                states.item(state)
                * entropy(np.take(model.A, [state], axis=1).squeeze(axis=1))
                for state in range(2)
            )
            efe[cue, action] = kl_divergence(outcomes, model.C) + ambiguity
            raw_reference[cue, action] = float(raw_utility @ outcomes) + arrays[
                "controller_information"
            ].item((cue, action))
        for precision_index, precision in enumerate(config.precision):
            objective: FloatArray = np.take(efe, [cue], axis=0).squeeze(axis=0)
            policy_selection[precision_index, cue] = replicator_mutator(
                [0.5, 0.5], gibbs_logits(objective, precision)
            )
            for action in range(2):
                probability = arrays["native_policies"].item(
                    (precision_index, cue, action)
                )
                for state in range(2):
                    joint[precision_index, cue, action, state] = (
                        probability * predictive.item((state, action))
                    )
            # Two separately written finite sums expose the factorization itself.
            direct = sum(
                joint.item((precision_index, cue, action, state))
                * (config.match_offspring if state == 0 else config.mismatch_offspring)
                * exp(-max(config.switch_cost) * action)
                for action in range(2)
                for state in range(2)
            )
            nested = sum(
                arrays["native_policies"].item((precision_index, cue, action))
                * sum(
                    predictive.item((state, action))
                    * (
                        config.match_offspring
                        if state == 0
                        else config.mismatch_offspring
                    )
                    * exp(-max(config.switch_cost) * action)
                    for state in range(2)
                )
                for action in range(2)
            )
            expected[precision_index, cue] = (direct, nested)
    return {
        "authored_raw_C": raw_utility,
        "raw_utility_log_normalizer": np.array([shift]),
        "selection_posterior": selection,
        "posterior_vfe_and_surprisal": vfe,
        "reference_efe": efe,
        "selection_policy": policy_selection,
        "raw_score_reference": raw_reference,
        "raw_score_shifted_native": arrays["controller_scores"] + shift,
        "agent_action_state_joint": joint,
        "agent_expected_output": expected,
    }
