"""Finite observation-contingent lookahead of cumulative one-step EFE."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .active_inference import CategoricalModel, score_action
from .probability import FloatArray, ProbabilityError, gibbs_policy, probability


@dataclass(frozen=True, slots=True)
class Plan:
    """Action values and softmax policy, stored as read-only owned copies."""

    action_values: FloatArray
    probabilities: FloatArray
    horizon: int

    def __post_init__(self) -> None:
        for name in ("action_values", "probabilities"):
            values: FloatArray = np.array(
                getattr(self, name), dtype=np.float64, copy=True
            )
            values.setflags(write=False)
            object.__setattr__(self, name, values)


def plan_actions(
    model: CategoricalModel,
    belief: ArrayLike,
    horizon: int = 1,
    precision: float = 4.0,
    discount: float = 1.0,
    *,
    observation_contingent: bool = True,
) -> Plan:
    """Enumerate observation branches with recursively softmax decisions.

    Each action value is its risk-plus-ambiguity score plus discounted expected
    continuation value. Continuation is the policy-weighted action value, not a
    minimum or log partition. This is a specified EFE decision rule, not a claim
    of optimal Bayesian control or a fitness objective. Horizon is bounded at
    four because enumeration grows exponentially in actions and observations.
    With observation_contingent=False the controller advances its predictive
    belief without reading future observations. This is a distinct information
    protocol in the same supplied model, not a change to its physical B or A.
    """
    if type(horizon) is not int or not 1 <= horizon <= 4:
        raise ProbabilityError("horizon must be an integer in [1,4]")
    if not np.isfinite(precision) or precision < 0:
        raise ProbabilityError("precision must be finite and nonnegative")
    if not np.isfinite(discount) or not 0 <= discount <= 1:
        raise ProbabilityError("discount must be finite and in [0,1]")
    q = probability(belief, name="belief")
    if q.shape != model.D.shape:
        raise ProbabilityError("belief dimension must match model states")

    def evaluate(current: FloatArray, remaining: int) -> Plan:
        values: FloatArray = np.array(
            [
                score_action(model, current, action).expected_free_energy
                for action in range(model.B.shape[2])
            ]
        )
        if remaining > 1 and discount > 0:
            for action in range(values.size):
                predicted = model.B[:, :, action] @ current
                if not observation_contingent:
                    continuation = evaluate(predicted, remaining - 1)
                    values[action] += discount * float(
                        continuation.probabilities @ continuation.action_values
                    )
                    continue
                observations = model.A @ predicted
                for outcome in range(observations.size):
                    weight = observations.item(outcome)
                    if weight == 0:
                        continue
                    posterior, _ = model.infer(outcome, predicted)
                    continuation = evaluate(posterior, remaining - 1)
                    values[action] += (
                        discount
                        * weight
                        * float(continuation.probabilities @ continuation.action_values)
                    )
        return Plan(values, gibbs_policy(values, precision), remaining)

    return evaluate(q, horizon)
