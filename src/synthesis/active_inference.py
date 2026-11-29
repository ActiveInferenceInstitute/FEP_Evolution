"""Exact finite active inference with column-stochastic A and B conventions."""

from dataclasses import dataclass
from math import log

import numpy as np
from numpy.typing import ArrayLike

from .probability import (
    FloatArray,
    ProbabilityError,
    entropy,
    gibbs_policy,
    kl_divergence,
    probability,
    stochastic,
)


@dataclass(frozen=True, slots=True, init=False)
class CategoricalModel:
    """Single-factor POMDP; C is a probability law over preferred outcomes.

    B has axes (next_state, current_state, action). Read-only copies prevent
    caller mutation after admission. Agent beliefs are distinct from the world.
    """

    A: FloatArray
    B: FloatArray
    C: FloatArray
    D: FloatArray

    def __init__(self, A: ArrayLike, B: ArrayLike, C: ArrayLike, D: ArrayLike) -> None:
        a = stochastic(A, name="A")
        b: FloatArray = np.array(B, dtype=np.float64, copy=True)
        c, d = probability(C, name="C"), probability(D, name="D")
        if a.shape != (c.size, d.size):
            raise ProbabilityError("A shape must be (outcomes, states)")
        if b.ndim != 3 or b.shape[:2] != (d.size, d.size) or b.shape[2] == 0:
            raise ProbabilityError("B shape must be (next state, state, action)")
        for action in range(b.shape[2]):
            _ = stochastic(b[:, :, action], name="B")
        if np.any(c <= 0):
            raise ProbabilityError(
                "C must have positive support for finite policy scores"
            )
        for name, array in (("A", a), ("B", b), ("C", c), ("D", d)):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    def infer(
        self, observation: int, prior: ArrayLike | None = None
    ) -> tuple[FloatArray, float]:
        """Condition on the actual observed outcome, rejecting impossible events."""
        if not 0 <= observation < self.A.shape[0]:
            raise ProbabilityError("observation index out of range")
        from .gnn_runtime import infer

        return infer(self, observation, self.D if prior is None else probability(prior))


@dataclass(frozen=True, slots=True)
class PolicyScore:
    """One-step EFE decompositions in nats for a specified predictive law."""

    risk: float
    ambiguity: float
    information_gain: float
    preference_cost: float
    upstream_expected_free_energy: float

    @property
    def expected_free_energy(self) -> float:
        return self.upstream_expected_free_energy


def score_action(
    model: CategoricalModel, belief: ArrayLike, action: int
) -> PolicyScore:
    """G = KL(Q(o)||C) + E_Q(s) H(A[:,s]) = cost - I(s;o)."""
    q = probability(belief, name="belief")
    if q.shape != model.D.shape or not 0 <= action < model.B.shape[2]:
        raise ProbabilityError("belief dimension or action index invalid")
    from .gnn_runtime import action_values

    upstream_scores, information = action_values(model, q)
    qs = model.B[:, :, action] @ q
    qo = model.A @ qs
    ambiguity = float(
        np.array([entropy(model.A[:, state]) for state in range(model.A.shape[1])]) @ qs
    )
    return PolicyScore(
        risk=kl_divergence(qo, model.C),
        ambiguity=ambiguity,
        information_gain=information.item(action),
        preference_cost=information.item(action) - upstream_scores.item(action),
        upstream_expected_free_energy=-upstream_scores.item(action),
    )


def action_posterior(
    model: CategoricalModel,
    belief: ArrayLike,
    precision: float = 1.0,
) -> FloatArray:
    """Q(a) proportional to exp(-precision G(a)), with uniform action prior."""
    if not np.isfinite(precision) or precision < 0:
        raise ProbabilityError("precision must be finite and nonnegative")
    scores = [
        score_action(model, belief, a).expected_free_energy
        for a in range(model.B.shape[2])
    ]
    return gibbs_policy(np.array(scores), precision)


@dataclass(frozen=True, slots=True)
class EpisodeLaw:
    probabilities: FloatArray
    log_offspring: FloatArray
    next_states: FloatArray
    actions: FloatArray


def enumerate_episode(
    model: CategoricalModel,
    world_A: ArrayLike,
    world_B: ArrayLike,
    world_prior: ArrayLike,
    reproduction: ArrayLike,
    action_cost: ArrayLike,
    precision: float = 4.0,
    *,
    epistemic: bool = True,
) -> EpisodeLaw:
    """Enumerate one cue-action lifetime using world outcomes and agent beliefs.

    Reproduction is a state by action matrix of positive offspring factors.
    This exposes a biological bridge assumption instead of setting fitness=-G.
    """
    a_world, p_world = stochastic(world_A, name="world A"), probability(world_prior)
    b_world: FloatArray = np.asarray(world_B, dtype=np.float64)
    r: FloatArray = np.asarray(reproduction, dtype=np.float64)
    costs: FloatArray = np.asarray(action_cost, dtype=np.float64)
    if a_world.shape != model.A.shape or p_world.shape != model.D.shape:
        raise ProbabilityError("world dimensions must match agent carrier")
    if b_world.shape != model.B.shape:
        raise ProbabilityError("world transition dimensions must match agent carrier")
    for action in range(b_world.shape[2]):
        _ = stochastic(b_world[:, :, action], name="world B")
    if r.shape != (p_world.size, model.B.shape[2]) or costs.shape != (
        model.B.shape[2],
    ):
        raise ProbabilityError("reproduction or action cost dimensions invalid")
    if np.any(~np.isfinite(r)) or np.any(r <= 0) or np.any(~np.isfinite(costs)):
        raise ProbabilityError("reproduction must be positive and all costs finite")
    if not np.isfinite(precision) or precision < 0:
        raise ProbabilityError("precision must be finite and nonnegative")
    weights: list[float] = []
    payoffs: list[float] = []
    states: list[float] = []
    actions: list[float] = []
    for observation in range(a_world.shape[0]):
        joint: FloatArray = p_world * a_world[observation, :]
        if float(np.sum(joint)) == 0:
            continue
        belief, _ = model.infer(observation)
        scores = [
            score_action(model, belief, action) for action in range(model.B.shape[2])
        ]
        objective: FloatArray = np.array(
            [s.expected_free_energy if epistemic else s.preference_cost for s in scores]
        )
        policy = gibbs_policy(objective, precision)
        for action in range(policy.size):
            next_joint: FloatArray = b_world[:, :, action] @ joint
            action_probability = policy.item(action)
            for state in range(p_world.size):
                weight = action_probability * next_joint.item(state)
                if weight > 0:
                    weights.append(weight)
                    payoffs.append(log(r.item(state, action)) - costs.item(action))
                    states.append(float(state))
                    actions.append(float(action))
    offspring: FloatArray = np.array(payoffs)
    next_states: FloatArray = np.array(states)
    action_indices: FloatArray = np.array(actions)
    arrays = (probability(weights), offspring, next_states, action_indices)
    if not np.all(np.isfinite(arrays[1])):
        raise ProbabilityError("episode log offspring must remain finite")
    for array in arrays:
        array.setflags(write=False)
    return EpisodeLaw(*arrays)


def expected_log_growth(
    model: CategoricalModel,
    world_A: ArrayLike,
    world_B: ArrayLike,
    world_prior: ArrayLike,
    reproduction: ArrayLike,
    action_cost: ArrayLike,
    precision: float = 4.0,
    *,
    epistemic: bool = True,
) -> float:
    law = enumerate_episode(
        model,
        world_A,
        world_B,
        world_prior,
        reproduction,
        action_cost,
        precision,
        epistemic=epistemic,
    )
    return float(law.probabilities @ law.log_offspring)
