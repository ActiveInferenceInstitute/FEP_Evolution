"""Native categorical inference/EFE audit against direct finite probability formulas."""

from math import log
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .active_inference import enumerate_episode
from .gnn_audit_types import (
    ModelAudit,
    ModelAuditReport,
    audit_arrays,
    execution_count,
    execution_delta,
)
from .gnn_runtime import action_values, model_identity
from .probability import FloatArray, ProbabilityError
from .upstream import GNNModelMetadata, load_gnn_model


def _max_abs(values: FloatArray) -> float:
    """Reduce explicitly typed float64 elements without NumPy scalar ambiguity."""
    return max(abs(values.item(index)) for index in range(values.size))


def _entropy(values: FloatArray) -> float:
    """Direct finite Shannon formula, preserving the zero-support convention."""
    return -sum(
        values.item(index) * log(values.item(index))
        for index in range(values.size)
        if values.item(index) > 0
    )


def audit_categorical(path: Path, root: Path, metadata: GNNModelMetadata) -> ModelAudit:
    """Exercise every supported cue and every action; local formulas only check parity."""
    model = load_gnn_model(path, root)
    before = execution_count(model_identity(model))
    support = np.flatnonzero(model.A @ model.D > 0)
    beliefs: FloatArray = np.empty((support.size, model.D.size))
    scores: FloatArray = np.empty((support.size, model.B.shape[2]))
    information: FloatArray = np.empty_like(scores)
    references: FloatArray = np.empty_like(scores)
    posterior_error, evidence_error, information_error = 0.0, 0.0, 0.0
    conditional_entropy: FloatArray = np.array(
        [
            _entropy(np.take(model.A, [state], axis=1).squeeze(axis=1))
            for state in range(model.D.size)
        ],
        dtype=np.float64,
    )
    for row, cue in enumerate(support):
        likelihood: FloatArray = np.take(model.A, [int(cue)], axis=0).squeeze(axis=0)
        weights: FloatArray = likelihood * model.D
        evidence = np.sum(weights).item()
        belief, log_evidence = model.infer(int(cue))
        beliefs[row] = belief
        posterior_error = max(posterior_error, _max_abs(belief - weights / evidence))
        evidence_error = max(evidence_error, abs(log_evidence - log(evidence)))
        cue_scores, cue_information = action_values(model, belief)
        scores[row], information[row] = cue_scores, cue_information
        for action in range(model.B.shape[2]):
            kernel: FloatArray = np.take(model.B, [action], axis=2).squeeze(axis=2)
            predictive: FloatArray = kernel @ belief
            outcomes: FloatArray = model.A @ predictive
            mi = _entropy(outcomes) - sum(
                conditional_entropy.item(state) * predictive.item(state)
                for state in range(predictive.size)
            )
            references[row, action] = (
                sum(
                    outcomes.item(outcome) * log(model.C.item(outcome))
                    for outcome in range(outcomes.size)
                )
                + mi
            )
            information_error = max(
                information_error, abs(cue_information.item(action) - mi)
            )
    score_error = max(_max_abs(scores - references), information_error)
    likelihood_sums: FloatArray = np.sum(model.A, axis=0) - 1
    transition_sums: FloatArray = np.sum(model.B, axis=0) - 1
    normalization = max(
        _max_abs(likelihood_sums),
        _max_abs(transition_sums),
        abs(np.sum(model.C).item() - 1),
        abs(np.sum(model.D).item() - 1),
    )
    # A neutral externally supplied offspring law checks a full lifetime without identifying fitness with EFE.
    episode = enumerate_episode(
        model,
        model.A,
        model.B,
        model.D,
        np.ones((model.D.size, model.B.shape[2])),
        np.zeros(model.B.shape[2]),
    )
    mass = np.sum(episode.probabilities).item()
    # Four sequential, seeded actual observations exercise propagated beliefs outside authored D.
    rng = np.random.default_rng(721)
    state = int(rng.choice(model.D.size, p=model.D))
    prior = model.D.copy()
    smoke: FloatArray = np.empty((4, 3))
    for time in range(4):
        cue = int(
            rng.choice(
                model.A.shape[0], p=np.take(model.A, [state], axis=1).squeeze(axis=1)
            )
        )
        belief, _ = model.infer(cue, prior)
        values, _ = action_values(model, belief)
        action = int(rng.choice(values.size, p=softmax(4 * values)))
        state_kernel: FloatArray = np.take(model.B, [action], axis=2).squeeze(axis=2)
        following = int(
            rng.choice(
                model.D.size, p=np.take(state_kernel, [state], axis=1).squeeze(axis=1)
            )
        )
        smoke[time] = (state, cue, action)
        prior, state = state_kernel @ belief, following
    if (
        max(normalization, posterior_error, evidence_error, score_error, abs(mass - 1))
        > 1e-10
        or np.count_nonzero(episode.log_offspring) > 0
    ):
        raise ProbabilityError(f"native categorical audit failed for {path.name}")
    return ModelAudit(
        ModelAuditReport(
            path.name,
            metadata,
            "categorical_pomdp",
            model.D.size,
            model.A.shape[0],
            model.B.shape[2],
            support.size,
            int(scores.size),
            normalization,
            posterior_error,
            evidence_error,
            score_error,
            mass,
            execution_delta(before),
            "Actual GNN posterior and negative-EFE scores; local NumPy formulas are independent audit oracles, and SciPy softmax supplies policies.",
        ),
        audit_arrays(
            A=model.A.copy(),
            B=model.B.copy(),
            C=model.C.copy(),
            D=model.D.copy(),
            supported_cues=support.astype(np.float64),
            beliefs=beliefs,
            native_scores=scores,
            native_information=information,
            reference_scores=references,
            smoke_events=smoke,
            episode_probability=episode.probabilities.copy(),
        ),
    )
