"""Predeclared simulation summaries, keeping uncertainty estimands separate."""

from dataclasses import dataclass

import numpy as np

from .experiment import Experiment
from .statistics import (
    IntervalEstimate,
    SamplingSummary,
    binomial_interval,
    paired_mean_difference,
    summarize_replicates,
)


@dataclass(frozen=True, slots=True)
class StudyStatistics:
    drift: SamplingSummary
    preference: SamplingSummary
    neutral: SamplingSummary
    paired: SamplingSummary
    absence_counts: tuple[int, ...]
    absence_intervals: tuple[IntervalEstimate, ...]


def analyze_experiment(result: Experiment) -> StudyStatistics:
    """Bootstrap independent replicate rows, preserving each paired arm contrast."""
    config = result.config
    streams = np.random.SeedSequence(config.seed, spawn_key=(2,)).spawn(4)
    summaries = tuple(
        summarize_replicates(
            samples[:, -1, :],
            rng=np.random.default_rng(stream),
            confidence=config.confidence,
            bootstrap_draws=config.bootstrap_draws,
        )
        for samples, stream in zip(
            (result.drift, result.preference_drift, result.neutral_drift),
            streams[:3],
            strict=True,
        )
    )
    paired = paired_mean_difference(
        result.drift[:, -1, :],
        result.preference_drift[:, -1, :],
        rng=np.random.default_rng(streams[3]),
        confidence=config.confidence,
        bootstrap_draws=config.bootstrap_draws,
    )
    counts = tuple(
        int(np.count_nonzero(np.equal(result.drift[:, -1, i], 0)))
        for i in range(result.growth.size)
    )
    intervals = tuple(
        binomial_interval(count, config.replicates, confidence=config.confidence)
        for count in counts
    )
    return StudyStatistics(
        summaries[0], summaries[1], summaries[2], paired, counts, intervals
    )
