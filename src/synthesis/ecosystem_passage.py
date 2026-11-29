"""First exit from the mixed census and conditioning on continued polymorphism."""

from dataclasses import replace
from enum import IntEnum
from typing import Final

import numpy as np

from .ecosystem_config import EcosystemConfig
from .ecosystem_cue_sweep import INDEPENDENT, cue_channel_bank
from .ecosystem_simulation import sample_coupled_censuses
from .ecosystem_statistics import census_law, maximum_absolute_error
from .ecosystem_transition import ecosystem_arms, exact_transition
from .ecosystem_types import ControllerTables, FirstPassageSummary
from .interval_levels import hoeffding_radius
from .probability import FloatArray, ProbabilityError

PASSAGE_PROTOCOLS: Final = (
    "Authored cues",
    "Inverted cues",
    "Neutral parents",
    "Uninformative cues",
)
PASSAGE_REPLICATES: Final = 4096
LANDMARK_HORIZON: Final = 4


def passage_shapes(generations: int) -> dict[str, tuple[int, ...]]:
    """Give the exact and event carriers included in reproduction receipts."""
    size = len(PASSAGE_PROTOCOLS)
    return {
        "passage_transient": (size, 2, 2),
        "passage_exit": (size, 2, 2),
        "passage_backward": (size, generations + 1, 2),
        "passage_live_mass": (size, generations + 1, 2),
        "passage_empirical_live_mass": (size, generations + 1, 2),
        "passage_exact": (size, generations + 1, 3),
        "passage_empirical": (size, generations + 1, 3),
        "passage_event_census": (size, PASSAGE_REPLICATES, generations + 1),
        "passage_event_records": (size, PASSAGE_REPLICATES, 2),
        "passage_horizon_records": (size, PASSAGE_REPLICATES, 2),
        "passage_exact_landmark": (size, 2),
        "passage_empirical_landmark": (size, 2),
        "passage_exact_replete": (size, 2),
    }


def killed_history(
    transition: FloatArray, initial_resource: int, initial_count: int, generations: int
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Propagate mixed mass without returning from a first loss or fixation."""
    mixed: FloatArray = np.take(transition, [1, 4], axis=1)
    transient: FloatArray = np.take(mixed, [1, 4], axis=0)
    exits: FloatArray = np.take(np.sum(mixed.reshape(2, 3, 2), axis=0), [0, 2], axis=0)
    live: FloatArray = np.zeros((generations + 1, 2))
    backward: FloatArray = np.ones_like(live)
    outcomes: FloatArray = np.zeros((generations + 1, 3))
    if initial_count == 1:
        live[0, initial_resource] = outcomes[0, 0] = 1
    else:
        outcomes[0, 1 + initial_count // 2] = 1
    for step in range(1, generations + 1):
        live[step] = transient @ live[step - 1]
        backward[step] = transient.T @ backward[step - 1]
        outcomes[step, 0] = live.item(step, 0) + live.item(step, 1)
        outcomes[step, 1:] = outcomes[step - 1, 1:] + exits @ live[step - 1]
    return transient, exits, live, backward, outcomes


class PassageCause(IntEnum):
    """Administrative censoring is distinct from either biological first exit."""

    TYPE1_LOSS = 0
    RIGHT_CENSORED = 1
    TYPE1_FIXATION = 2


def event_history(
    states: FloatArray, horizon: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Retain full-window first exits, curves and the chosen survivor landmark.

    The horizon selects the landmark only. Raw event records cover every stored
    census, including biological exits after that landmark. No recorded exit
    uses time=number of censuses and cause=RIGHT_CENSORED. Use
    censor_event_records for an observation actually stopped at the horizon.
    """
    if (
        type(horizon) is not int
        or states.ndim != 2
        or states.shape[0] == 0
        or not 1 <= horizon < states.shape[1]
    ):
        raise ProbabilityError(
            "passage horizon must lie within a nonempty census record"
        )
    if (
        not np.all(np.isfinite(states))
        or np.any(states < 0)
        or np.any(states > 5)
        or np.any(np.not_equal(states, np.floor(states)))
    ):
        raise ProbabilityError("passage states must index the six-state census")
    counts: FloatArray = np.remainder(states, 3)
    steps = states.shape[1]
    exit_seen = np.not_equal(counts, 1)
    first = np.argmax(exit_seen, axis=1)
    found = np.any(exit_seen, axis=1)
    time = np.where(found, first, steps)
    cause: FloatArray = np.where(
        found,
        np.take_along_axis(counts, first[:, None], axis=1).ravel(),
        float(PassageCause.RIGHT_CENSORED),
    )
    records: FloatArray = np.column_stack((time, cause)).astype(np.float64)
    outcomes: FloatArray = np.empty((steps, 3))
    for step in range(steps):
        exited = np.less_equal(time, step)
        outcomes[step] = (
            np.mean(np.logical_not(exited)),
            np.mean(np.logical_and(exited, np.equal(cause, 0))),
            np.mean(np.logical_and(exited, np.equal(cause, 2))),
        )
    first_census: FloatArray = np.take(states, [1], axis=1).ravel()
    replete_at_one = np.greater_equal(first_census, 3)
    through_horizon = np.greater(time, horizon)
    landmark: FloatArray = np.array(
        [
            np.mean(np.logical_and(through_horizon, np.logical_not(replete_at_one))),
            np.mean(np.logical_and(through_horizon, replete_at_one)),
        ]
    )
    return records, outcomes, landmark


def censor_event_records(
    records: FloatArray, horizon: int, *, observed_through: int
) -> FloatArray:
    """Project first-event records onto a fixed administrative observation limit.

    Biological events at the limit remain observed. Later exits and records
    known to be unexited through the limit become (horizon, RIGHT_CENSORED).
    An earlier censoring time cannot establish observation through this limit.
    observed_through supplies the actual last available census, separately
    from event_history's no-exit sentinel one census beyond the stored window.
    A later biological event cannot extend that declared observation window.
    """
    if (
        type(horizon) is not int
        or horizon < 0
        or type(observed_through) is not int
        or observed_through < 0
        or horizon > observed_through
    ):
        raise ProbabilityError(
            "observation horizon must be an integer inside the available window"
        )
    if (
        records.ndim != 2
        or records.shape[0] == 0
        or records.shape[1] != 2
        or not np.all(np.isfinite(records))
        or np.any(np.not_equal(records, np.floor(records)))
        or np.any(records[:, 0] < 0)
        or not np.all(np.isin(records[:, 1], [0, 1, 2]))
    ):
        raise ProbabilityError(
            "event records require nonnegative integer times and known causes"
        )
    censored = np.equal(records[:, 1], PassageCause.RIGHT_CENSORED)
    if np.any((~censored) & (records[:, 0] > observed_through)) or np.any(
        censored & (records[:, 0] > observed_through + 1)
    ):
        raise ProbabilityError("event records exceed the declared observation window")
    if np.any(censored & (records[:, 0] < horizon)):
        raise ProbabilityError(
            "earlier censoring cannot establish the requested horizon"
        )
    observed = np.logical_not(censored) & (records[:, 0] <= horizon)
    result: FloatArray = np.column_stack(
        (
            np.where(observed, records[:, 0], horizon),
            np.where(observed, records[:, 1], PassageCause.RIGHT_CENSORED),
        )
    ).astype(np.float64)
    return result


def run_first_passage(
    config: EcosystemConfig, controller: ControllerTables, prior: FloatArray
) -> tuple[dict[str, FloatArray], FirstPassageSummary]:
    """Compare exact first-passage laws with direct cue-to-offspring event samples."""
    coupled, _, neutral = ecosystem_arms()
    channels = cue_channel_bank(controller.likelihood, prior)
    inverted: FloatArray = np.take(channels, [0], axis=0).squeeze(axis=0)
    independent: FloatArray = np.take(channels, [INDEPENDENT], axis=0).squeeze(axis=0)
    designs = (
        (controller.likelihood, coupled),
        (inverted, coupled),
        (controller.likelihood, neutral),
        (independent, coupled),
    )
    generations = config.generations
    horizon = min(generations, LANDMARK_HORIZON)
    uniforms: FloatArray = np.random.default_rng(
        np.random.SeedSequence([config.seed, 509])
    ).random((PASSAGE_REPLICATES, generations, 7))
    arrays = {
        name: np.empty(shape, dtype=np.float64)
        for name, shape in passage_shapes(generations).items()
    }
    law_error = 0.0
    record_error = 0.0
    for index, (channel, arm) in enumerate(designs):
        transition = exact_transition(
            config, replace(controller, likelihood=channel), arm
        )
        transient, exits, live, backward, exact = killed_history(
            transition, config.initial_resource, config.initial_type1_count, generations
        )
        after_first: FloatArray = np.take(live, [1], axis=0).ravel()
        continuation: FloatArray = np.take(backward, [horizon - 1], axis=0).ravel()
        landmark: FloatArray = after_first * continuation
        states = sample_coupled_censuses(
            config,
            controller,
            channel,
            uniforms,
            neutral_reproduction=arm.neutral_reproduction,
        )
        events, empirical, empirical_landmark = event_history(states, horizon)
        observed = censor_event_records(events, horizon, observed_through=generations)
        observed_causes: FloatArray = np.take(observed, [1], axis=1).ravel()
        empirical_at_horizon: FloatArray = np.take(empirical, [horizon], axis=0).ravel()
        observed_frequencies: FloatArray = np.array(
            [
                np.count_nonzero(np.equal(observed_causes, cause)) / states.shape[0]
                for cause in (1, 0, 2)
            ],
            dtype=np.float64,
        )
        record_error = max(
            record_error,
            maximum_absolute_error(observed_frequencies - empirical_at_horizon),
        )
        empirical_live: FloatArray = np.empty_like(live)
        for step in range(generations + 1):
            unexited = np.greater(events[:, 0], step)
            empirical_live[step] = [
                np.mean(unexited & (states[:, step] < 3)),
                np.mean(unexited & (states[:, step] >= 3)),
            ]
        census = census_law(config, transition)
        count_law: FloatArray = np.sum(census.reshape(generations + 1, 2, 3), axis=1)
        law_error = max(
            law_error,
            maximum_absolute_error(exact - count_law[:, [1, 0, 2]]),
            abs(np.sum(landmark).item() - exact.item(horizon, 0)),
        )
        arrays["passage_transient"][index] = transient
        arrays["passage_exit"][index] = exits
        arrays["passage_backward"][index] = backward
        arrays["passage_live_mass"][index] = live
        arrays["passage_empirical_live_mass"][index] = empirical_live
        arrays["passage_exact"][index] = exact
        arrays["passage_empirical"][index] = empirical
        arrays["passage_event_census"][index] = states
        arrays["passage_event_records"][index] = events
        arrays["passage_horizon_records"][index] = observed
        arrays["passage_exact_landmark"][index] = landmark
        arrays["passage_empirical_landmark"][index] = empirical_landmark
        arrays["passage_exact_replete"][index] = np.sum(census[1, 3:]), live.item(1, 1)
    steps: FloatArray = np.arange(generations + 1, dtype=np.float64)
    neutral_survival: FloatArray = np.power(0.5, steps)
    neutral_exit: FloatArray = (1 - neutral_survival) / 2
    neutral_expected: FloatArray = np.stack(
        (neutral_survival, neutral_exit, neutral_exit), axis=1
    )
    if config.initial_type1_count != 1:
        neutral_expected.fill(0)
        neutral_expected[:, 1 + config.initial_type1_count // 2] = 1
    neutral_exact: FloatArray = np.take(arrays["passage_exact"], [2], axis=0).squeeze(
        axis=0
    )
    neutral_backward: FloatArray = np.take(
        arrays["passage_backward"], [2], axis=0
    ).squeeze(axis=0)
    neutral_error = max(
        maximum_absolute_error(neutral_exact - neutral_expected),
        maximum_absolute_error(neutral_backward - neutral_survival.reshape((-1, 1))),
    )
    event_error = max(
        maximum_absolute_error(arrays["passage_empirical"] - arrays["passage_exact"]),
        maximum_absolute_error(
            arrays["passage_empirical_live_mass"] - arrays["passage_live_mass"]
        ),
        maximum_absolute_error(
            arrays["passage_empirical_landmark"] - arrays["passage_exact_landmark"]
        ),
    )
    comparisons = len(designs) * (5 * generations + 2)
    return arrays, FirstPassageSummary(
        conditioning_horizon=horizon,
        law_consistency_error=law_error,
        horizon_record_error=record_error,
        neutral_identity_error=neutral_error,
        maximum_event_error=event_error,
        simultaneous_event_bound=hoeffding_radius(comparisons, PASSAGE_REPLICATES),
        simultaneous_coordinates=float(comparisons),
    )
