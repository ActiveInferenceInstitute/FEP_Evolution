"""Leaving rules for patch foraging and their held-out comparison.

Each stay in a patch is cut into bins of a fixed width. Every bin is one
decision: the forager stays through it, or leaves in it. A leaving rule maps the
rewards delivered before the bin starts to a leave probability for that bin. The
five rules are logistic hazards with a small parameter vector fitted by
maximum likelihood, so they are compared by the likelihood of the next
decision on sessions the fit never saw.

The comparison is behavioral. It concerns a decision rule and carries no
inheritance, reproduction or fitness content.
"""

import io
import json
import math
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import ClassVar, Final, Literal, Self, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import minimize
from scipy.special import expit

from .foraging_belief import (
    BELIEF_MODEL,
    MODELS,
    TOP_MASS_LIMIT,
    BeliefDesign,
    BeliefModel,
    load_belief_model,
    load_generated_belief,
)
from .foraging_records import BoolArray, IntArray, PatchTable
from .gnn_audit_types import execution_count, execution_delta
from .probability import FloatArray

DEFAULT_FORAGING: Final = Path(__file__).resolve().parents[2] / "config/foraging.json"
RULES: Final = ("N", "T", "H", "C", "B")
RULE_LABELS: Final[Mapping[str, str]] = {
    "N": "constant hazard",
    "T": "elapsed time",
    "H": "time since last reward",
    "C": "recent reward cue",
    "B": "belief-state reward rate",
}
PARAMETER_NAMES: Final[Mapping[str, tuple[str, ...]]] = {
    "N": ("offset",),
    "T": ("offset", "time"),
    "H": ("offset", "time", "since_reward"),
    "C": ("offset", "reward_1_back", "reward_2_back"),
    "B": ("offset", "precision", "log_tau"),
}
MAX_PARAMETERS: Final = 3
NO_LEAVE: Final = 1 << 40
PROBABILITY_FLOOR: Final = 1e-12
LOGIT_CLIP: Final = math.log((1.0 - PROBABILITY_FLOOR) / PROBABILITY_FLOOR)
BOUND_FRACTION: Final = 1e-6
"""Fraction of its range within which a fitted parameter counts as at a bound."""
CUE_LAG_BINS: Final = 2
ORDER_TOLERANCE: Final = 1e-6
FORMAT_VERSION: Final = 1
ZIP_DATE: Final = (1980, 1, 1, 0, 0, 0)
ENTRY_TOLERANCE_S: Final = 1e-6
STAY_SLACK_S: Final = 0.01


class ForagingModelError(ValueError):
    """A violated contract of the leaving-rule models or their evaluation."""


class ForagingConfig(BaseModel):
    """Declared design of the leaving-rule comparison."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    seed: int = Field(default=62041, ge=0)
    bin_width_s: float = Field(default=0.5, gt=0.0, le=5.0)
    folds: int = Field(default=5, ge=2, le=20)
    min_session: int = Field(default=26, ge=0)
    max_session: int = Field(default=100000, ge=0)
    drop_residence_outliers: bool = True
    time_scale_s: float = Field(default=10.0, gt=0.0)
    ridge: float = Field(default=1.0, ge=0.0)
    precision_scale: float = Field(default=10.0, gt=0.0)
    prior_shape: float = Field(default=1.0, gt=0.0)
    prior_rate_s: float = Field(default=1.0, gt=0.0)
    tau_bounds_s: tuple[float, float] = (0.25, 500.0)
    precision_max: float = Field(default=200.0, gt=0.0)
    offset_bound: float = Field(default=30.0, gt=0.0)
    tau_starts_s: tuple[float, ...] = (2.0, 8.0, 30.0)
    calibration_edges: tuple[float, ...] = (
        0.0,
        0.01,
        0.02,
        0.04,
        0.07,
        0.1,
        0.15,
        0.25,
        0.5,
        1.0,
    )
    retry_starts: int = Field(default=6, ge=1, le=64)
    degenerate_parameter: float = Field(default=25.0, gt=0.0)
    sensitivity_min_session: int = Field(default=1, ge=0)
    sensitivity_prior_shapes: tuple[float, ...] = (0.5, 1.0, 2.0)
    sensitivity_prior_rates_s: tuple[float, ...] = (0.5, 1.0, 2.0)
    recovery_replicates: int = Field(default=8, ge=0, le=64)
    median_check_replicates: int = Field(default=8, ge=1, le=64)
    median_check_extension_s: float = Field(default=60.0, ge=0.0)
    belief_model: str = BELIEF_MODEL
    belief_file_levels: int = Field(default=96, ge=8, le=1024)
    belief_levels: int = Field(default=96, ge=8, le=1024)
    belief_rate_bounds_per_s: tuple[float, float] = (1e-4, 50.0)
    belief_count_classes: int = Field(default=8, ge=3, le=64)
    belief_file_shape: float = Field(default=1.0, gt=0.0)
    belief_file_rate_s: float = Field(default=1.0, gt=0.0)
    belief_posterior: Literal["authored", "conjugate"] = "authored"
    sensitivity_belief_levels: tuple[int, ...] = (48, 192, 384)
    native_audit_stays_per_animal: int = Field(default=25, ge=1)
    native_audit_tolerance: float = Field(default=1e-10, gt=0.0)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        low, high = self.tau_bounds_s
        edges = self.calibration_edges
        if not 0.0 < low < high:
            raise ForagingModelError("tau bounds must satisfy 0 < low < high")
        if self.min_session > self.max_session:
            raise ForagingModelError("session range is empty")
        if (
            len(self.sensitivity_prior_shapes) == 0
            or len(self.sensitivity_prior_rates_s) == 0
            or any(v <= 0.0 for v in self.sensitivity_prior_shapes)
            or any(v <= 0.0 for v in self.sensitivity_prior_rates_s)
        ):
            raise ForagingModelError("the prior grid must be nonempty and positive")
        rate_low, rate_high = self.belief_rate_bounds_per_s
        if not 0.0 < rate_low < rate_high:
            raise ForagingModelError("belief rate bounds must satisfy 0 < low < high")
        if len(self.sensitivity_belief_levels) == 0 or any(
            not 8 <= levels <= 1024 or levels == self.belief_file_levels
            for levels in self.sensitivity_belief_levels
        ):
            raise ForagingModelError(
                "the belief grid sizes must differ from the authored one"
            )
        if len(self.tau_starts_s) == 0 or any(
            not low <= s <= high for s in self.tau_starts_s
        ):
            raise ForagingModelError("tau starts must lie inside the tau bounds")
        if (
            len(edges) < 2
            or edges[0] != 0.0
            or edges[-1] != 1.0
            or any(b <= a for a, b in pairwise(edges))
        ):
            raise ForagingModelError("calibration edges must increase from 0 to 1")
        return self

    @property
    def extension_bins(self) -> int:
        """Bins appended after each recorded stay for the extended simulation."""
        return round(self.median_check_extension_s / self.bin_width_s)


def load_foraging_config(path: Path = DEFAULT_FORAGING) -> ForagingConfig:
    """Load the declared design; malformed input has no fallback."""
    return ForagingConfig.model_validate_json(path.read_bytes())


# ---------------------------------------------------------------------------
# Decision frame: one row per bin, features known at the start of the bin only.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Rows:
    """Features of decisions: bin index, reward count, bins since reward, cues."""

    k: IntArray
    n: IntArray
    since: IntArray
    cue1: IntArray
    cue2: IntArray

    @property
    def size(self) -> int:
        """Number of decisions."""
        return int(self.k.size)

    def take(self, index: IntArray) -> "Rows":
        """Select decisions by position."""
        return Rows(
            k=np.take(self.k, index),
            n=np.take(self.n, index),
            since=np.take(self.since, index),
            cue1=np.take(self.cue1, index),
            cue2=np.take(self.cue2, index),
        )


@dataclass(frozen=True, eq=False)
class DecisionFrame:
    """Decision rows of every selected patch, recorded bins then optional extension.

    Row `row_start[i] + k` is bin `k` of patch `i`. Bins `k < n_bins[i]` are
    recorded; the last of them is the leave. Bins beyond are extension bins with
    no rewards, used only by the extended simulation.
    """

    bin_width_s: float
    rows: Rows
    leave: IntArray
    observed: BoolArray
    row_start: IntArray
    n_bins: IntArray
    table_index: IntArray
    session: IntArray
    animal: IntArray
    residence_s: FloatArray
    environment: IntArray
    session_animal: IntArray
    session_key: IntArray

    @property
    def patches(self) -> int:
        """Number of selected patches."""
        return int(self.n_bins.size)

    @property
    def sessions(self) -> int:
        """Number of selected (animal, session) pairs."""
        return int(self.session_animal.size)


@dataclass(frozen=True, eq=False)
class Decisions:
    """Decisions with outcomes: features, leave indicator, session and animal."""

    rows: Rows
    leave: IntArray
    session: IntArray
    animal: IntArray

    @property
    def size(self) -> int:
        """Number of decisions."""
        return self.rows.size

    def take(self, index: IntArray) -> "Decisions":
        """Select decisions by position."""
        return Decisions(
            rows=self.rows.take(index),
            leave=np.take(self.leave, index),
            session=np.take(self.session, index),
            animal=np.take(self.animal, index),
        )


def _row[A: np.ndarray[tuple[int, ...], np.dtype[np.generic]]](
    array: A, index: int
) -> A:
    """The sub-array at one leading index."""
    return cast(A, array[index])


def _last(array: FloatArray, index: int) -> FloatArray:
    """Flattened values of one entry of the last axis."""
    return cast(FloatArray, array[..., index].ravel())


def _total(values: IntArray) -> float:
    """Sum of integers as a float."""
    as_float: FloatArray = values.astype(np.float64)
    return float(np.sum(as_float))


def _flags(mask: BoolArray) -> IntArray:
    """A boolean mask as 0/1 integers."""
    result: IntArray = mask.astype(np.int64)
    return result


def _scaled(values: IntArray, factor: float) -> FloatArray:
    """Integers times a float factor."""
    result: FloatArray = values.astype(np.float64) * factor
    return result


def _segments(starts: IntArray, lens: IntArray) -> IntArray:
    """Concatenated index ranges `starts[i] .. starts[i] + lens[i]`."""
    total = int(lens.sum())
    offsets: IntArray = np.cumsum(lens) - lens
    shift: IntArray = np.repeat(starts - offsets, lens)
    result: IntArray = shift + np.arange(total, dtype=np.int64)
    return result


def build_frame(table: PatchTable, config: ForagingConfig) -> DecisionFrame:
    """Cut every patch of the selected sessions into decision bins.

    The reward clock starts at the end of the entry delay. Bin `k` covers
    `[k w, (k + 1) w)` on that clock. Every feature of bin `k` uses only the
    rewards delivered strictly before `k w`.
    """
    w = config.bin_width_s
    keep: BoolArray = (table.session >= config.min_session) & (
        table.session <= config.max_session
    )
    if config.drop_residence_outliers:
        keep = keep & np.logical_not(table.residence_outlier)
    chosen: IntArray = np.flatnonzero(keep).astype(np.int64)
    if chosen.size == 0:
        raise ForagingModelError("no patch lies in the selected session range")
    residence: FloatArray = np.take(table.process_residence_s, chosen)
    if bool(np.any(residence <= 0.0)):
        raise ForagingModelError("a patch has no stay on the reward clock")
    n_bins: IntArray = np.maximum(1, np.ceil(residence / w - 1e-9)).astype(np.int64)
    extension = config.extension_bins
    total: IntArray = n_bins + extension
    row_start: IntArray = np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(total, dtype=np.int64))
    )
    n_rows = int(row_start.item(-1))
    patch_of_row: IntArray = np.repeat(np.arange(chosen.size, dtype=np.int64), total)
    k: IntArray = np.arange(n_rows, dtype=np.int64) - np.take(
        row_start[:-1], patch_of_row
    )

    lo: IntArray = np.take(table.reward_offsets, chosen)
    hi: IntArray = np.take(table.reward_offsets, chosen + 1)
    counts: IntArray = hi - lo
    flat = _segments(lo, counts)
    owner: IntArray = np.repeat(np.arange(chosen.size, dtype=np.int64), counts)
    delay: FloatArray = np.take(table.entry_delay_s, chosen)
    times: FloatArray = np.take(table.reward_times_s, flat) - np.take(delay, owner)
    if bool(np.any(times < -ENTRY_TOLERANCE_S)):
        raise ForagingModelError("a reward precedes the end of the entry delay")
    if bool(np.any(times > np.take(residence, owner) + STAY_SLACK_S)):
        raise ForagingModelError("a reward follows the end of its stay")
    bins: IntArray = np.clip(
        np.floor(times / w).astype(np.int64), 0, np.take(n_bins, owner) - 1
    )
    reward_count: IntArray = np.bincount(
        np.take(row_start[:-1], owner) + bins, minlength=n_rows
    ).astype(np.int64)

    cumulative: IntArray = np.cumsum(reward_count)
    base: IntArray = np.take(cumulative - reward_count, row_start[:-1])
    n_before: IntArray = cumulative - reward_count - np.take(base, patch_of_row)
    one_back: IntArray = np.concatenate(
        (np.zeros(1, dtype=np.int64), reward_count[:-1])
    )
    two_back: IntArray = np.concatenate(
        (np.zeros(2, dtype=np.int64), reward_count[:-2])
    )
    cue1: IntArray = ((one_back > 0) & (k >= 1)).astype(np.int64)
    cue2: IntArray = ((two_back > 0) & (k >= 2)).astype(np.int64)
    marker: IntArray = np.where(
        reward_count > 0, np.arange(n_rows, dtype=np.int64), np.int64(-1)
    )
    running: IntArray = np.maximum.accumulate(marker)
    before: IntArray = np.concatenate((np.full(1, -1, dtype=np.int64), running[:-1]))
    start_of_row: IntArray = np.take(row_start[:-1], patch_of_row)
    last_k: IntArray = before - start_of_row
    since: IntArray = np.where(before >= start_of_row, k - last_k, k)

    keys: IntArray = np.take(table.animal_code, chosen) * 1_000_000 + np.take(
        table.session, chosen
    )
    session_key, session = np.unique(keys, return_inverse=True)
    session = session.astype(np.int64)
    session_animal: IntArray = (session_key // 1_000_000).astype(np.int64)
    animal_ids = np.unique(session_animal)
    animal_position: IntArray = np.searchsorted(animal_ids, session_animal).astype(
        np.int64
    )
    return DecisionFrame(
        bin_width_s=w,
        rows=Rows(k=k, n=n_before, since=since, cue1=cue1, cue2=cue2),
        leave=_flags(np.equal(k, np.take(n_bins, patch_of_row) - 1)),
        observed=k < np.take(n_bins, patch_of_row),
        row_start=row_start,
        n_bins=n_bins,
        table_index=chosen,
        session=session,
        animal=np.take(animal_position, session),
        residence_s=residence,
        environment=np.take(table.environment_id, chosen),
        session_animal=animal_position,
        session_key=session_key.astype(np.int64),
    )


def recorded_decisions(frame: DecisionFrame) -> Decisions:
    """The recorded decisions: every bin up to and including the leave."""
    index: IntArray = np.flatnonzero(frame.observed).astype(np.int64)
    per_row_patch: IntArray = np.repeat(
        np.arange(frame.patches, dtype=np.int64), np.diff(frame.row_start)
    )
    owner: IntArray = np.take(per_row_patch, index)
    return Decisions(
        rows=frame.rows.take(index),
        leave=np.take(frame.leave, index),
        session=np.take(frame.session, owner),
        animal=np.take(frame.animal, owner),
    )


def assign_session_folds(session_animal: IntArray, folds: int, seed: int) -> IntArray:
    """Fold of each session: a seeded permutation within animal, dealt round robin.

    The assignment is a function of the session alone, so a session is never
    split between folds.
    """
    result: IntArray = np.full(session_animal.size, -1, dtype=np.int64)
    present: IntArray = np.unique(session_animal)
    for position in range(present.size):
        animal = present.item(position)
        members: IntArray = np.flatnonzero(np.equal(session_animal, animal)).astype(
            np.int64
        )
        if members.size < folds:
            raise ForagingModelError(
                f"animal {animal} has {members.size} sessions for {folds} folds"
            )
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(animal)]))
        order: IntArray = rng.permutation(members.size).astype(np.int64)
        result[members[order]] = np.arange(members.size, dtype=np.int64) % folds
    return result


# ---------------------------------------------------------------------------
# Belief state: posterior over the initial reward rate.
#
# The rule runs on the discretized categorical belief authored in models/. The
# continuous Gamma posterior below is the exact reference it approximates and is
# used only to measure the discretization and as a declared sensitivity analysis.
# ---------------------------------------------------------------------------


def belief_design(config: ForagingConfig) -> BeliefDesign:
    """The design the authored belief file must equal, with the authored prior."""
    low, high = config.belief_rate_bounds_per_s
    return BeliefDesign(
        levels=config.belief_file_levels,
        low=low,
        high=high,
        classes=config.belief_count_classes,
        exposure_s=config.bin_width_s,
        shape=config.belief_file_shape,
        rate_s=config.belief_file_rate_s,
    )


@cache
def _belief(
    design: BeliefDesign,
    name: str,
    signature: tuple[int, int],
    prior: tuple[float, float],
    levels: int,
) -> BeliefModel:
    """Extract once per design and file version, then apply a prior.

    The signature is the file stat, so an edited file is extracted again. A grid
    of another size is rendered from the design and extracted the same way. A
    prior that differs from the authored one replaces D alone on the extracted
    model. Neither reads any other table.
    """
    _ = signature
    if levels == design.levels:
        model = load_belief_model(design, name)
    else:
        model = load_generated_belief(replace(design, levels=levels))
    if prior != (design.shape, design.rate_s):
        model = model.with_prior(*prior)
    return model


def belief_for(config: ForagingConfig) -> BeliefModel:
    """The belief of a configuration: the extracted file, a declared prior and grid."""
    status = (MODELS / config.belief_model).stat()
    return _belief(
        belief_design(config),
        config.belief_model,
        (status.st_mtime_ns, status.st_size),
        (config.prior_shape, config.prior_rate_s),
        config.belief_levels,
    )


def max_bin_count(frame: DecisionFrame) -> int:
    """Most rewards in one recorded bin of any patch of the frame."""
    n = frame.rows.n
    following: IntArray = np.concatenate((n[1:], n[-1:]))
    gap: IntArray = following - n
    gap[frame.row_start[1:] - 1] = 0
    return int(gap.max())


def check_bin_counts(frame: DecisionFrame, config: ForagingConfig) -> None:
    """Refuse a frame with a bin in the overflow class of the authored emission.

    The closed form counts rewards exactly. The authored emission lumps the counts
    from ``belief_count_classes - 1`` upward, so a bin that reached that class
    would make the two differ.
    """
    if max_bin_count(frame) >= config.belief_count_classes - 1:
        raise ForagingModelError("a recorded bin reaches the overflow class")


def rate_posterior(
    count: FloatArray, elapsed_s: FloatArray, tau_s: float, shape: float, rate_s: float
) -> tuple[FloatArray, FloatArray]:
    """Gamma posterior of the initial rate after `count` rewards by `elapsed_s`.

    Rewards are modeled as a Poisson process of intensity
    `lambda0 exp(-t / tau)` with `lambda0` Gamma(shape, rate_s). The likelihood
    of reward times `t_1..t_n` in `[0, T]` is
    `lambda0^n exp(-lambda0 L(T)) prod_i exp(-t_i / tau)` with
    `L(T) = tau (1 - exp(-T / tau))`. The reward times enter only through the
    factor that does not involve `lambda0`, so the posterior is
    Gamma(shape + n, rate_s + L(T)).
    """
    exposure: FloatArray = tau_s * (1.0 - np.exp(-elapsed_s / tau_s))
    return shape + count, rate_s + exposure


def current_rate_estimate(
    count: FloatArray, elapsed_s: FloatArray, tau_s: float, shape: float, rate_s: float
) -> FloatArray:
    """Posterior mean of the current reward rate `lambda0 exp(-T / tau)`."""
    post_shape, post_rate = rate_posterior(count, elapsed_s, tau_s, shape, rate_s)
    result: FloatArray = np.exp(-elapsed_s / tau_s) * post_shape / post_rate
    return result


def _rate_and_slope(
    rows: Rows, tau_s: float, config: ForagingConfig
) -> tuple[FloatArray, FloatArray]:
    """Current-rate estimate and its derivative with respect to log tau.

    The estimate is the decayed posterior mean of the initial rate. With the
    authored belief the mean is taken over the extracted levels and its derivative
    in the exposure is minus the posterior variance. The conjugate reference uses
    the Gamma moments instead.
    """
    elapsed: FloatArray = _scaled(rows.k, config.bin_width_s)
    count: FloatArray = rows.n.astype(np.float64)
    decay: FloatArray = np.exp(-elapsed / tau_s)
    exposure: FloatArray = tau_s * (1.0 - decay)
    d_decay: FloatArray = decay * elapsed / tau_s**2
    d_exposure: FloatArray = 1.0 - decay - decay * elapsed / tau_s
    if config.belief_posterior == "conjugate":
        denom: FloatArray = config.prior_rate_s + exposure
        numer: FloatArray = config.prior_shape + count
        mean: FloatArray = numer / denom
        variance: FloatArray = numer / denom**2
    else:
        mean, variance = belief_for(config).moments(count, exposure, decay)
    estimate: FloatArray = decay * mean
    d_tau: FloatArray = d_decay * mean - decay * variance * d_exposure
    return estimate, tau_s * d_tau


# ---------------------------------------------------------------------------
# Rules: predictor, likelihood, gradient.
# ---------------------------------------------------------------------------


def _design(rule: str, rows: Rows, config: ForagingConfig) -> FloatArray:
    """Design matrix of a linear logistic rule."""
    scale = config.bin_width_s / config.time_scale_s
    columns: list[FloatArray] = [np.ones(rows.size, dtype=np.float64)]
    if rule in ("T", "H"):
        columns.append(_scaled(rows.k, scale))
    if rule == "H":
        columns.append(_scaled(rows.since, scale))
    if rule == "C":
        columns.append(rows.cue1.astype(np.float64))
        columns.append(rows.cue2.astype(np.float64))
    result: FloatArray = np.stack(columns, axis=1)
    return result


def _predictor(
    rule: str, theta: FloatArray, rows: Rows, config: ForagingConfig
) -> tuple[FloatArray, FloatArray]:
    """Logit of the leave probability and its Jacobian in the parameters."""
    if rule == "B":
        offset = theta.item(0)
        precision = theta.item(1)
        tau = math.exp(theta.item(2))
        estimate, slope = _rate_and_slope(rows, tau, config)
        logit: FloatArray = offset - precision * estimate
        jacobian: FloatArray = np.stack(
            (np.ones(rows.size), -estimate, -precision * slope), axis=1
        )
        return logit, jacobian
    design = _design(rule, rows, config)
    result: FloatArray = design @ theta
    return result, design


def logit_of(
    rule: str, theta: FloatArray, rows: Rows, config: ForagingConfig
) -> FloatArray:
    """Logit of the leave probability of each decision under a rule."""
    logit, _ = _predictor(rule, theta, rows, config)
    return logit


def hazard(
    rule: str, theta: FloatArray, rows: Rows, config: ForagingConfig
) -> FloatArray:
    """Leave probability of each decision under a rule and its parameters."""
    result: FloatArray = expit(logit_of(rule, theta, rows, config))
    return result


@dataclass(frozen=True, eq=False)
class CountTable:
    """Decisions grouped by identical features, with stay and leave counts."""

    rows: Rows
    stays: FloatArray
    leaves: FloatArray

    @property
    def decisions(self) -> float:
        """Total number of decisions."""
        return float(self.stays.sum() + self.leaves.sum())


def compress(decisions: Decisions) -> CountTable:
    """Group decisions by their feature tuple; fitting needs only the counts."""
    rows = decisions.rows
    if rows.size == 0:
        raise ForagingModelError("no decisions to fit")
    k_span = int(rows.k.max()) + 1
    n_span = int(rows.n.max()) + 1
    s_span = int(rows.since.max()) + 1
    key: IntArray = (
        ((rows.k * n_span + rows.n) * s_span + rows.since) * 2 + rows.cue1
    ) * 2 + rows.cue2
    if k_span * n_span * s_span * 4 >= 2**62:
        raise ForagingModelError("feature key overflows")
    unique, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    leaves: FloatArray = np.bincount(
        inverse, weights=decisions.leave.astype(np.float64), minlength=unique.size
    )
    total: FloatArray = np.bincount(inverse, minlength=unique.size).astype(np.float64)
    return CountTable(
        rows=rows.take(first.astype(np.int64)), stays=total - leaves, leaves=leaves
    )


def _penalty(rule: str, theta: FloatArray, config: ForagingConfig) -> float:
    """Ridge penalty on the slopes; offsets are not penalized."""
    if rule == "N" or config.ridge == 0.0:
        return 0.0
    if rule == "B":
        return 0.5 * config.ridge * (theta.item(1) / config.precision_scale) ** 2
    return 0.5 * config.ridge * float(np.sum(theta[1:] ** 2))


def _penalty_gradient(
    rule: str, theta: FloatArray, config: ForagingConfig
) -> FloatArray:
    grad: FloatArray = np.zeros(theta.size, dtype=np.float64)
    if rule == "N" or config.ridge == 0.0:
        return grad
    if rule == "B":
        grad[1] = config.ridge * theta.item(1) / config.precision_scale**2
        return grad
    grad[1:] = config.ridge * theta[1:]
    return grad


def penalized_nll(
    rule: str, theta: FloatArray, table: CountTable, config: ForagingConfig
) -> tuple[float, FloatArray]:
    """Penalized negative log likelihood of the counts and its analytic gradient."""
    logit, jacobian = _predictor(rule, theta, table.rows, config)
    total: FloatArray = table.stays + table.leaves
    nll = float(
        np.sum(table.stays * np.logaddexp(0.0, logit))
        + np.sum(table.leaves * np.logaddexp(0.0, -logit))
    )
    residual: FloatArray = total * expit(logit) - table.leaves
    gradient: FloatArray = jacobian.T @ residual + _penalty_gradient(
        rule, theta, config
    )
    return nll + _penalty(rule, theta, config), gradient


def unpenalized_nll(
    rule: str, theta: FloatArray, table: CountTable, config: ForagingConfig
) -> float:
    """Negative log likelihood of the counts without the ridge penalty."""
    logit, _ = _predictor(rule, theta, table.rows, config)
    return float(
        np.sum(table.stays * np.logaddexp(0.0, logit))
        + np.sum(table.leaves * np.logaddexp(0.0, -logit))
    )


@dataclass(frozen=True, eq=False)
class RuleFit:
    """A fitted rule: parameters, objectives and optimizer diagnostics.

    `converged` is the optimizer's own verdict and is true for every fit that is
    returned. `retries` counts the extra starts that were needed to reach it.
    """

    rule: str
    theta: FloatArray
    objective: float
    nll: float
    at_bound: bool
    converged: bool
    retries: int = 0


def _bounds(
    rule: str, config: ForagingConfig
) -> list[tuple[float | None, float | None]]:
    if rule == "B":
        return [
            (-config.offset_bound, config.offset_bound),
            (0.0, config.precision_max),
            (math.log(config.tau_bounds_s[0]), math.log(config.tau_bounds_s[1])),
        ]
    return [(None, None)] * len(PARAMETER_NAMES[rule])


def _at_bound(rule: str, theta: FloatArray, config: ForagingConfig) -> bool:
    """Whether a fit touches a declared bound.

    Rule B has bounds. The other rules are unbounded, so a fit counts when a
    parameter reaches `degenerate_parameter` in magnitude, which marks a rule
    that has separated the data.
    """
    if rule != "B":
        return bool(np.any(np.abs(theta) >= config.degenerate_parameter))
    for index, (low, high) in enumerate(_bounds(rule, config)):
        span = cast(float, high) - cast(float, low)
        value = theta.item(index)
        if value - cast(float, low) < BOUND_FRACTION * span:
            return True
        if cast(float, high) - value < BOUND_FRACTION * span:
            return True
    return False


def _minimize(
    rule: str, start: FloatArray, table: CountTable, config: ForagingConfig
) -> RuleFit:
    def objective(theta: FloatArray) -> tuple[float, FloatArray]:
        return penalized_nll(rule, theta, table, config)

    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=_bounds(rule, config),
        options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-7},
    )
    theta: FloatArray = np.array(result.x, dtype=np.float64)
    value = float(result.fun)
    if not math.isfinite(value) or not bool(np.all(np.isfinite(theta))):
        raise ForagingModelError(f"rule {rule} produced a non-finite fit")
    return RuleFit(
        rule=rule,
        theta=theta,
        objective=value,
        nll=unpenalized_nll(rule, theta, table, config),
        at_bound=_at_bound(rule, theta, config),
        converged=bool(result.success),
    )


def _belief_start(
    table: CountTable, offset_n: float, log_tau: float, config: ForagingConfig
) -> FloatArray:
    estimate, _ = _rate_and_slope(table.rows, math.exp(log_tau), config)
    total: FloatArray = table.stays + table.leaves
    mean_rate = float(np.sum(total * estimate) / np.sum(total))
    precision = 5.0
    return np.array([offset_n + precision * mean_rate, precision, log_tau])


def _retry_starts(
    rule: str, base: FloatArray, offset_n: float, config: ForagingConfig
) -> list[FloatArray]:
    """Extra starts after a fit did not converge; a function of the seed alone."""
    rng = np.random.default_rng(
        np.random.SeedSequence([config.seed, 3, RULES.index(rule)])
    )
    starts: list[FloatArray] = []
    for _ in range(config.retry_starts):
        if rule == "B":
            low, high = (math.log(v) for v in config.tau_bounds_s)
            start: FloatArray = np.array(
                [
                    offset_n + rng.normal(0.0, 1.0),
                    rng.uniform(1.0, 30.0),
                    rng.uniform(low + 0.5, high - 0.5),
                ]
            )
        else:
            start = base + rng.normal(0.0, 0.5, base.size)
        starts.append(start)
    return starts


def _solve(
    rule: str,
    starts: Sequence[FloatArray],
    offset_n: float,
    table: CountTable,
    config: ForagingConfig,
) -> RuleFit:
    """Best converged fit over the starts; extra starts if none converged.

    A fit the optimizer does not declare converged is never used. If the extra
    starts fail as well the evaluation stops.
    """
    tried = [_minimize(rule, start, table, config) for start in starts]
    good = [fit for fit in tried if fit.converged]
    retries = 0
    if not good:
        extra = _retry_starts(rule, starts[0], offset_n, config)
        retries = len(extra)
        good = [
            fit
            for fit in (_minimize(rule, start, table, config) for start in extra)
            if fit.converged
        ]
        if not good:
            raise ForagingModelError(
                f"rule {rule} did not converge from {len(starts) + retries} starts"
            )
    best = min(good, key=lambda fit: fit.objective)
    return replace(best, retries=retries)


def fit_rules(
    table: CountTable, config: ForagingConfig, *, rules: Sequence[str] = RULES
) -> dict[str, RuleFit]:
    """Fit the requested rules by maximum likelihood with a ridge on the slopes.

    The nested rules start from the solution of the rule they extend, so the
    penalized objective can only fall along that chain. The ordering is
    asserted after the fits. A rule that is not requested and is not the parent
    of one that is requested is not fitted.
    """
    wanted = set(rules)
    total = table.decisions
    leaves = float(table.leaves.sum())
    p_leave = min(max(leaves / total, PROBABILITY_FLOOR), 1.0 - PROBABILITY_FLOOR)
    offset_n = math.log(p_leave / (1.0 - p_leave))
    base = np.array([offset_n], dtype=np.float64)
    fits: dict[str, RuleFit] = {}
    fits["N"] = RuleFit(
        rule="N",
        theta=base,
        objective=unpenalized_nll("N", base, table, config),
        nll=unpenalized_nll("N", base, table, config),
        at_bound=_at_bound("N", base, config),
        converged=True,
    )
    if wanted & {"T", "H"}:
        fits["T"] = _solve("T", [np.array([offset_n, 0.0])], offset_n, table, config)
    if "H" in wanted:
        fits["H"] = _solve(
            "H",
            [np.array([fits["T"].theta.item(0), fits["T"].theta.item(1), 0.0])],
            offset_n,
            table,
            config,
        )
    if "C" in wanted:
        fits["C"] = _solve(
            "C", [np.array([offset_n, 0.0, 0.0])], offset_n, table, config
        )
    if "B" in wanted:
        fits["B"] = _solve(
            "B",
            [
                _belief_start(table, offset_n, math.log(tau), config)
                for tau in config.tau_starts_s
            ],
            offset_n,
            table,
            config,
        )
    slack = ORDER_TOLERANCE * max(1.0, abs(fits["N"].objective))
    for nested, parent in (("T", "N"), ("H", "T"), ("C", "N")):
        if nested in fits and fits[nested].objective > fits[parent].objective + slack:
            raise ForagingModelError(
                f"rule {nested} fits worse than {parent} that it contains"
            )
    return {rule: fits[rule] for rule in rules}


# ---------------------------------------------------------------------------
# Scores.
# ---------------------------------------------------------------------------


def clipped_logit(logit: FloatArray) -> FloatArray:
    """The logit limited to the range whose probabilities lie in the floor."""
    result: FloatArray = np.clip(logit, -LOGIT_CLIP, LOGIT_CLIP)
    return result


def decision_log_loss(logit: FloatArray, leave: IntArray) -> FloatArray:
    """Negative log probability of each outcome from the logit of a leave.

    The logit is clipped at `LOGIT_CLIP`, so a probability reaches the floor
    `PROBABILITY_FLOOR` or its complement but the loss of the clipped decision
    is still computed from the logit, without a second clip of the probability.
    """
    z = clipped_logit(logit)
    loss: FloatArray = np.where(
        np.equal(leave, 1), np.logaddexp(0.0, -z), np.logaddexp(0.0, z)
    )
    return loss


def clip_counts(logit: FloatArray, leave: IntArray) -> tuple[int, int]:
    """Decisions at the clip, and those among them on the wrong side."""
    high = np.greater_equal(logit, LOGIT_CLIP)
    low = np.less_equal(logit, -LOGIT_CLIP)
    wrong = (high & np.equal(leave, 0)) | (low & np.equal(leave, 1))
    return int(np.count_nonzero(high | low)), int(np.count_nonzero(wrong))


def sign_test_p(wins: int, losses: int) -> float:
    """Exact two-sided sign-test p-value; ties are left out of the counts."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)


def paired_standard_error(
    loss_sums: FloatArray, reference_sums: FloatArray, counts: FloatArray
) -> float:
    """Cluster standard error of a difference of per-decision mean losses.

    The clusters are sessions or animals. The statistic is
    `sum_s d_s / sum_s n_s` with `d_s` the cluster difference of loss sums. The
    standard error is the ratio-estimator form
    `sqrt(S / (S - 1) sum_s (d_s - m n_s)^2) / sum_s n_s`.
    """
    sessions = counts.size
    if sessions < 2:
        raise ForagingModelError("a standard error needs at least two clusters")
    difference: FloatArray = loss_sums - reference_sums
    total = float(counts.sum())
    mean = float(difference.sum()) / total
    residual: FloatArray = difference - mean * counts
    return math.sqrt(sessions / (sessions - 1) * float(np.sum(residual**2))) / total


def calibration_table(
    probability: FloatArray, leave: IntArray, edges: tuple[float, ...]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Counts, mean predicted probability and observed frequency per bin."""
    n_bins = len(edges) - 1
    inner: FloatArray = np.array(edges[1:-1], dtype=np.float64)
    which: IntArray = np.clip(np.digitize(probability, inner), 0, n_bins - 1).astype(
        np.int64
    )
    counts: FloatArray = np.bincount(which, minlength=n_bins).astype(np.float64)
    sum_p: FloatArray = np.bincount(which, weights=probability, minlength=n_bins)
    sum_y: FloatArray = np.bincount(
        which, weights=leave.astype(np.float64), minlength=n_bins
    )
    safe: FloatArray = np.where(counts > 0, counts, 1.0)
    mean_p: FloatArray = np.where(counts > 0, sum_p / safe, np.nan)
    observed: FloatArray = np.where(counts > 0, sum_y / safe, np.nan)
    return counts, mean_p, observed


def forecasts_vary_within_fit(probability: FloatArray, group: IntArray) -> bool:
    """Whether any single fit issues more than one distinct forecast."""
    order: IntArray = np.lexsort((probability, group)).astype(np.int64)
    p = np.take(probability, order)
    g = np.take(group, order)
    if p.size < 2:
        return False
    return bool(np.any(np.equal(g[1:], g[:-1]) & np.not_equal(p[1:], p[:-1])))


@dataclass(frozen=True, eq=False)
class Scores:
    """Held-out scores of every rule on one set of decisions."""

    rules: tuple[str, ...]
    log_loss: FloatArray
    brier: FloatArray
    standard_error: FloatArray
    session_loss: FloatArray
    session_decisions: FloatArray
    animal_log_loss: FloatArray
    animal_decisions: FloatArray
    animal_standard_error: FloatArray
    animal_best_lower: FloatArray
    animal_rule_lower: FloatArray
    animal_sign_p: FloatArray
    animal_winners: FloatArray
    calibration_counts: FloatArray
    calibration_predicted: FloatArray
    calibration_observed: FloatArray
    calibration_error: FloatArray
    distinct_forecasts: FloatArray
    varies_within_fit: tuple[bool, ...]
    clipped: FloatArray
    clipped_wrong: FloatArray
    best: int
    decisions: int

    @property
    def sessions(self) -> int:
        """Number of sessions with at least one scored decision."""
        return int(np.count_nonzero(self.session_decisions > 0))

    @property
    def animals(self) -> int:
        """Number of animals with at least one scored decision."""
        return int(np.count_nonzero(self.animal_decisions > 0))


def score_predictions(
    logit: FloatArray,
    decisions: Decisions,
    sessions: int,
    animals: int,
    config: ForagingConfig,
    rules: tuple[str, ...] = RULES,
    fit_group: IntArray | None = None,
) -> Scores:
    """Score held-out logits, one row per rule, against the outcomes.

    `fit_group` names the fit that produced each forecast; it decides whether a
    rule issues varying forecasts. Without it, one fit is assumed.
    """
    n_rules = logit.shape[0]
    if n_rules != len(rules):
        raise ForagingModelError("one logit row is needed per rule")
    y = decisions.leave
    group: IntArray = (
        np.zeros(decisions.size, dtype=np.int64) if fit_group is None else fit_group
    )
    session_decisions: FloatArray = np.bincount(
        decisions.session, minlength=sessions
    ).astype(np.float64)
    animal_count: FloatArray = np.bincount(decisions.animal, minlength=animals).astype(
        np.float64
    )
    session_loss: FloatArray = np.zeros((n_rules, sessions), dtype=np.float64)
    animal_sum: FloatArray = np.zeros((n_rules, animals), dtype=np.float64)
    brier: FloatArray = np.zeros(n_rules, dtype=np.float64)
    n_edges = len(config.calibration_edges) - 1
    cal_n: FloatArray = np.zeros((n_rules, n_edges), dtype=np.float64)
    cal_p: FloatArray = np.zeros((n_rules, n_edges), dtype=np.float64)
    cal_y: FloatArray = np.zeros((n_rules, n_edges), dtype=np.float64)
    cal_error: FloatArray = np.zeros(n_rules, dtype=np.float64)
    distinct: FloatArray = np.zeros(n_rules, dtype=np.float64)
    clipped: FloatArray = np.zeros(n_rules, dtype=np.float64)
    wrong: FloatArray = np.zeros(n_rules, dtype=np.float64)
    varies: list[bool] = []
    total = float(decisions.size)
    for r in range(n_rules):
        z: FloatArray = _row(logit, r)
        loss = decision_log_loss(z, y)
        p: FloatArray = expit(clipped_logit(z))
        session_loss[r] = np.bincount(
            decisions.session, weights=loss, minlength=sessions
        )
        animal_sum[r] = np.bincount(decisions.animal, weights=loss, minlength=animals)
        brier[r] = float(np.mean((p - y) ** 2))
        cal_n[r], cal_p[r], cal_y[r] = calibration_table(p, y, config.calibration_edges)
        gap: FloatArray = np.abs(_row(cal_p, r) - _row(cal_y, r))
        weights: FloatArray = _row(cal_n, r) / total
        cal_error[r] = float(np.nansum(weights * gap))
        distinct[r] = float(np.unique(p).size)
        varies.append(forecasts_vary_within_fit(p, group))
        clipped[r], wrong[r] = clip_counts(z, y)
    mean_loss: FloatArray = session_loss.sum(axis=1) / total
    best = int(np.argmin(mean_loss))
    here: IntArray = np.flatnonzero(session_decisions > 0).astype(np.int64)
    errors: FloatArray = np.zeros(n_rules, dtype=np.float64)
    for r in range(n_rules):
        if r != best:
            errors[r] = paired_standard_error(
                np.take(_row(session_loss, r), here),
                np.take(_row(session_loss, best), here),
                np.take(session_decisions, here),
            )
    present: IntArray = np.flatnonzero(animal_count > 0).astype(np.int64)
    safe_animals: FloatArray = np.where(animal_count > 0, animal_count, 1.0)
    animal_mean: FloatArray = animal_sum / safe_animals
    animal_errors: FloatArray = np.full(n_rules, np.nan, dtype=np.float64)
    best_lower: FloatArray = np.zeros(n_rules, dtype=np.float64)
    rule_lower: FloatArray = np.zeros(n_rules, dtype=np.float64)
    sign_p: FloatArray = np.ones(n_rules, dtype=np.float64)
    best_mean: FloatArray = np.take(_row(animal_mean, best), present)
    for r in range(n_rules):
        if r == best:
            continue
        rule_mean: FloatArray = np.take(_row(animal_mean, r), present)
        best_lower[r] = float(np.count_nonzero(np.less(best_mean, rule_mean)))
        rule_lower[r] = float(np.count_nonzero(np.less(rule_mean, best_mean)))
        sign_p[r] = sign_test_p(int(best_lower.item(r)), int(rule_lower.item(r)))
        if present.size >= 2:
            animal_errors[r] = paired_standard_error(
                np.take(_row(animal_sum, r), present),
                np.take(_row(animal_sum, best), present),
                np.take(animal_count, present),
            )
    winners: FloatArray = np.zeros(n_rules, dtype=np.float64)
    if present.size > 0:
        by_animal: IntArray = np.argmin(
            np.take(animal_mean, present, axis=1), axis=0
        ).astype(np.int64)
        winners = np.bincount(by_animal, minlength=n_rules).astype(np.float64)
    return Scores(
        rules=rules,
        log_loss=mean_loss,
        brier=brier,
        standard_error=errors,
        session_loss=session_loss,
        session_decisions=session_decisions,
        animal_log_loss=animal_mean,
        animal_decisions=animal_count,
        animal_standard_error=animal_errors,
        animal_best_lower=best_lower,
        animal_rule_lower=rule_lower,
        animal_sign_p=sign_p,
        animal_winners=winners,
        calibration_counts=cal_n,
        calibration_predicted=cal_p,
        calibration_observed=cal_y,
        calibration_error=cal_error,
        distinct_forecasts=distinct,
        varies_within_fit=tuple(varies),
        clipped=clipped,
        clipped_wrong=wrong,
        best=best,
        decisions=decisions.size,
    )


# ---------------------------------------------------------------------------
# Grouped cross-validation.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FoldBlock:
    """Held-out logits of one decision set and the fits that made them."""

    logit: FloatArray
    parameters: FloatArray
    at_bound: FloatArray
    retried: FloatArray

    @property
    def probability(self) -> FloatArray:
        """Held-out leave probabilities from the clipped logits."""
        result: FloatArray = expit(clipped_logit(self.logit))
        return result


def _pad(theta: FloatArray) -> FloatArray:
    padded: FloatArray = np.full(MAX_PARAMETERS, np.nan, dtype=np.float64)
    padded[: theta.size] = theta
    return padded


def cross_validate(
    decisions: Decisions,
    fold_of_decision: IntArray,
    folds: int,
    config: ForagingConfig,
    rules: tuple[str, ...] = RULES,
) -> FoldBlock:
    """Held-out logits from fits that never see the held-out fold.

    `fold_of_decision` is the fold of the session of each decision. Every fold is
    held out once; its logits come from parameters fitted on the other folds of
    the same decision set.
    """
    n_rules = len(rules)
    logit: FloatArray = np.full((n_rules, decisions.size), np.nan)
    parameters: FloatArray = np.full((n_rules, folds, MAX_PARAMETERS), np.nan)
    at_bound: FloatArray = np.zeros((n_rules, folds), dtype=np.float64)
    retried: FloatArray = np.zeros((n_rules, folds), dtype=np.float64)
    for fold in range(folds):
        held: IntArray = np.flatnonzero(np.equal(fold_of_decision, fold)).astype(
            np.int64
        )
        train: IntArray = np.flatnonzero(np.not_equal(fold_of_decision, fold)).astype(
            np.int64
        )
        if held.size == 0 or train.size == 0:
            raise ForagingModelError(f"fold {fold} is empty or has no training data")
        fits = fit_rules(compress(decisions.take(train)), config, rules=rules)
        rows = decisions.rows.take(held)
        for r, rule in enumerate(rules):
            fit = fits[rule]
            logit[r, held] = logit_of(rule, fit.theta, rows, config)
            parameters[r, fold] = _pad(fit.theta)
            at_bound[r, fold] = float(fit.at_bound)
            retried[r, fold] = float(fit.retries > 0)
    if bool(np.any(np.isnan(logit))):
        raise ForagingModelError("a decision was never held out")
    return FoldBlock(logit, parameters, at_bound, retried)


@dataclass(frozen=True, eq=False)
class Evaluation:
    """Cross-validated scores and the fits behind them."""

    scores: Scores
    logit: FloatArray
    parameters: FloatArray
    at_bound: FloatArray
    retried: FloatArray


def evaluate_within_animal(
    decisions: Decisions,
    fold_of_session: IntArray,
    sessions: int,
    animals: int,
    config: ForagingConfig,
    rules: tuple[str, ...] = RULES,
) -> Evaluation:
    """K-fold over sessions within each animal, parameters fitted per animal."""
    n_rules = len(rules)
    logit: FloatArray = np.full((n_rules, decisions.size), np.nan)
    parameters: FloatArray = np.full(
        (n_rules, animals, config.folds, MAX_PARAMETERS), np.nan
    )
    at_bound: FloatArray = np.zeros((n_rules, animals, config.folds))
    retried: FloatArray = np.zeros((n_rules, animals, config.folds))
    fold_of_decision: IntArray = np.take(fold_of_session, decisions.session)
    for animal in range(animals):
        index: IntArray = np.flatnonzero(np.equal(decisions.animal, animal)).astype(
            np.int64
        )
        block = cross_validate(
            decisions.take(index),
            np.take(fold_of_decision, index),
            config.folds,
            config,
            rules,
        )
        logit[:, index] = block.logit
        parameters[:, animal] = block.parameters
        at_bound[:, animal] = block.at_bound
        retried[:, animal] = block.retried
    group: IntArray = decisions.animal * config.folds + fold_of_decision
    scores = score_predictions(
        logit, decisions, sessions, animals, config, rules, group
    )
    return Evaluation(scores, logit, parameters, at_bound, retried)


def forward_chaining_blocks(session_animal: IntArray, blocks: int) -> IntArray:
    """Block of each session: within animal, sessions in order of session number.

    The sessions of an animal are cut into `blocks` contiguous runs of nearly
    equal length. Session positions in the frame are ordered by animal and then
    by session number, so position order is time order.
    """
    result: IntArray = np.full(session_animal.size, -1, dtype=np.int64)
    present: IntArray = np.unique(session_animal)
    for position in range(present.size):
        members: IntArray = np.flatnonzero(
            np.equal(session_animal, present.item(position))
        ).astype(np.int64)
        if members.size < blocks:
            raise ForagingModelError(
                f"animal {present.item(position)} has {members.size} sessions for "
                + f"{blocks} blocks"
            )
        result[members] = (np.arange(members.size, dtype=np.int64) * blocks) // (
            members.size
        )
    return result


def evaluate_forward_chaining(
    decisions: Decisions,
    block_of_session: IntArray,
    sessions: int,
    animals: int,
    config: ForagingConfig,
    rules: tuple[str, ...] = RULES,
) -> Evaluation:
    """Train on the earlier blocks of an animal, test on the next one.

    Block 0 only trains. Blocks 1 and later are each tested once, by fits on all
    earlier blocks of the same animal. Only tested decisions are scored.
    """
    blocks = config.folds
    n_rules = len(rules)
    logit: FloatArray = np.full((n_rules, decisions.size), np.nan)
    parameters: FloatArray = np.full((n_rules, animals, blocks, MAX_PARAMETERS), np.nan)
    at_bound: FloatArray = np.zeros((n_rules, animals, blocks - 1))
    retried: FloatArray = np.zeros((n_rules, animals, blocks - 1))
    block_of_decision: IntArray = np.take(block_of_session, decisions.session)
    for animal in range(animals):
        mine: BoolArray = np.equal(decisions.animal, animal)
        for block in range(1, blocks):
            held: IntArray = np.flatnonzero(
                mine & np.equal(block_of_decision, block)
            ).astype(np.int64)
            train: IntArray = np.flatnonzero(
                mine & np.less(block_of_decision, block)
            ).astype(np.int64)
            if held.size == 0 or train.size == 0:
                raise ForagingModelError(f"block {block} has no data on one side")
            fits = fit_rules(compress(decisions.take(train)), config, rules=rules)
            rows = decisions.rows.take(held)
            for r, rule in enumerate(rules):
                fit = fits[rule]
                logit[r, held] = logit_of(rule, fit.theta, rows, config)
                parameters[r, animal, block] = _pad(fit.theta)
                at_bound[r, animal, block - 1] = float(fit.at_bound)
                retried[r, animal, block - 1] = float(fit.retries > 0)
    tested: IntArray = np.flatnonzero(np.greater(block_of_decision, 0)).astype(np.int64)
    kept = decisions.take(tested)
    group: IntArray = kept.animal * blocks + np.take(block_of_decision, tested)
    scores = score_predictions(
        np.take(logit, tested, axis=1), kept, sessions, animals, config, rules, group
    )
    return Evaluation(scores, logit, parameters, at_bound, retried)


def evaluate_leave_one_animal_out(
    decisions: Decisions, sessions: int, animals: int, config: ForagingConfig
) -> Evaluation:
    """Pooled parameters fitted on the other animals, scored on the held-out one."""
    n_rules = len(RULES)
    logit: FloatArray = np.full((n_rules, decisions.size), np.nan)
    parameters: FloatArray = np.full((n_rules, animals, 1, MAX_PARAMETERS), np.nan)
    at_bound: FloatArray = np.zeros((n_rules, animals, 1))
    retried: FloatArray = np.zeros((n_rules, animals, 1))
    for animal in range(animals):
        held: IntArray = np.flatnonzero(np.equal(decisions.animal, animal)).astype(
            np.int64
        )
        train: IntArray = np.flatnonzero(np.not_equal(decisions.animal, animal)).astype(
            np.int64
        )
        fits = fit_rules(compress(decisions.take(train)), config)
        rows = decisions.rows.take(held)
        for r, rule in enumerate(RULES):
            logit[r, held] = logit_of(rule, fits[rule].theta, rows, config)
            parameters[r, animal, 0] = _pad(fits[rule].theta)
            at_bound[r, animal, 0] = float(fits[rule].at_bound)
            retried[r, animal, 0] = float(fits[rule].retries > 0)
    scores = score_predictions(
        logit, decisions, sessions, animals, config, RULES, decisions.animal
    )
    return Evaluation(scores, logit, parameters, at_bound, retried)


@dataclass(frozen=True, eq=False)
class FullFits:
    """Per-animal fits to all of an animal's decisions."""

    parameters: FloatArray
    nll: FloatArray
    at_bound: FloatArray
    retried: FloatArray


def fit_full(decisions: Decisions, animals: int, config: ForagingConfig) -> FullFits:
    """Per-animal fits on all of an animal's decisions."""
    parameters: FloatArray = np.full((len(RULES), animals, MAX_PARAMETERS), np.nan)
    nll: FloatArray = np.zeros((len(RULES), animals), dtype=np.float64)
    at_bound: FloatArray = np.zeros((len(RULES), animals), dtype=np.float64)
    retried: FloatArray = np.zeros((len(RULES), animals), dtype=np.float64)
    for animal in range(animals):
        index: IntArray = np.flatnonzero(np.equal(decisions.animal, animal)).astype(
            np.int64
        )
        table = compress(decisions.take(index))
        fits = fit_rules(table, config)
        for r, rule in enumerate(RULES):
            parameters[r, animal] = _pad(fits[rule].theta)
            nll[r, animal] = fits[rule].nll / table.decisions
            at_bound[r, animal] = float(fits[rule].at_bound)
            retried[r, animal] = float(fits[rule].retries > 0)
    return FullFits(parameters, nll, at_bound, retried)


# ---------------------------------------------------------------------------
# Simulation on the recorded reward sequences.
# ---------------------------------------------------------------------------


def _trim(theta: FloatArray, rule: str) -> FloatArray:
    return theta[: len(PARAMETER_NAMES[rule])]


def simulate_leave_bins(
    frame: DecisionFrame,
    patches: IntArray,
    rule: str,
    theta: FloatArray,
    config: ForagingConfig,
    rng: np.random.Generator,
    *,
    extended: bool,
) -> IntArray:
    """First leave bin of each patch drawn from a rule; `NO_LEAVE` if none occurs.

    Features come from the recorded reward sequence. With `extended` false the
    simulation stops at the recorded last bin, so a stay that would outlast the
    recording is censored there and no reward is invented. With `extended` true
    it continues through the extension bins, which hold no rewards.
    """
    lens: IntArray = (
        np.take(np.diff(frame.row_start), patches)
        if extended
        else np.take(frame.n_bins, patches)
    )
    index = _segments(np.take(frame.row_start[:-1], patches), lens)
    rows = frame.rows.take(index)
    probability = hazard(rule, _trim(theta, rule), rows, config)
    draw: FloatArray = rng.random(index.size)
    candidate: IntArray = np.where(draw < probability, rows.k, np.int64(NO_LEAVE))
    seg_start: IntArray = np.cumsum(lens) - lens
    first: IntArray = np.minimum.reduceat(candidate, seg_start)
    return first.astype(np.int64)


def simulated_decisions(
    frame: DecisionFrame, patches: IntArray, leave_bin: IntArray
) -> Decisions:
    """Decisions of simulated stays, censored at the last recorded bin."""
    used: IntArray = np.minimum(leave_bin, np.take(frame.n_bins, patches) - 1) + 1
    index = _segments(np.take(frame.row_start[:-1], patches), used)
    owner: IntArray = np.repeat(np.arange(patches.size, dtype=np.int64), used)
    k = np.take(frame.rows.k, index)
    leave: IntArray = _flags(np.equal(k, np.take(leave_bin, owner)))
    source: IntArray = np.take(patches, owner)
    return Decisions(
        rows=frame.rows.take(index),
        leave=leave,
        session=np.take(frame.session, source),
        animal=np.take(frame.animal, source),
    )


def product_limit_median(times: FloatArray, events: BoolArray) -> float:
    """Median of a Kaplan-Meier survival curve; NaN if the curve stays above one half."""
    n = times.size
    if n == 0 or events.size != n:
        raise ForagingModelError("product-limit median needs matched nonempty arrays")
    order: IntArray = np.lexsort((~events, times)).astype(np.int64)
    ordered_t: FloatArray = np.take(times, order)
    ordered_e: FloatArray = np.take(events, order).astype(np.float64)
    at_risk: FloatArray = (n - np.arange(n)).astype(np.float64)
    survival: FloatArray = np.cumprod(1.0 - ordered_e / at_risk)
    below: IntArray = np.flatnonzero(survival <= 0.5).astype(np.int64)
    return float(ordered_t.item(int(below.item(0)))) if below.size else float("nan")


# ---------------------------------------------------------------------------
# Result object.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ForagingModelResults:
    """Frozen results: a JSON-serializable summary and the arrays behind it."""

    summary: Mapping[str, object]
    arrays: Mapping[str, FloatArray]

    def save(self, path: Path) -> None:
        """Write an uncompressed npz whose bytes depend only on the content."""
        payload: dict[str, FloatArray] = dict(self.arrays)
        text = json.dumps(
            {"format_version": FORMAT_VERSION, "summary": self.summary},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(payload):
                buffer = io.BytesIO()
                np.lib.format.write_array(
                    buffer, np.ascontiguousarray(payload[name]), version=(1, 0)
                )
                info = zipfile.ZipInfo(f"array_{name}.npy", date_time=ZIP_DATE)
                info.external_attr = 0o644 << 16
                archive.writestr(info, buffer.getvalue())
            info = zipfile.ZipInfo("summary.json", date_time=ZIP_DATE)
            info.external_attr = 0o644 << 16
            archive.writestr(info, text.encode("utf-8"))

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read results written by `save`."""
        arrays: dict[str, FloatArray] = {}
        with zipfile.ZipFile(path) as archive:
            document = cast(
                Mapping[str, object],
                json.loads(archive.read("summary.json").decode("utf-8")),
            )
            for name in archive.namelist():
                if name.startswith("array_") and name.endswith(".npy"):
                    loaded = np.lib.format.read_array(
                        io.BytesIO(archive.read(name)), allow_pickle=False
                    )
                    arrays[name[len("array_") : -len(".npy")]] = np.array(
                        loaded, dtype=np.float64
                    )
        if document.get("format_version") != FORMAT_VERSION:
            raise ForagingModelError("unsupported results format version")
        summary = document.get("summary")
        if not isinstance(summary, dict):
            raise ForagingModelError("results lack a summary")
        return cls(summary=cast(Mapping[str, object], summary), arrays=arrays)


def _number(value: float) -> float | None:
    """A float as JSON: NaN and infinity become null."""
    return float(value) if math.isfinite(value) else None


def _list(values: FloatArray) -> list[float | None]:
    return [_number(float(v)) for v in values.ravel().tolist()]


def _animal_evidence(scores: Scores, r: int) -> dict[str, object]:
    """Animal-level comparison of one rule with the best rule."""
    if r == scores.best:
        return {
            "best_lower_animals": None,
            "rule_lower_animals": None,
            "tied_animals": None,
            "sign_test_p": None,
            "animal_standard_error_vs_best": None,
        }
    lower = int(scores.animal_best_lower.item(r))
    higher = int(scores.animal_rule_lower.item(r))
    return {
        "best_lower_animals": lower,
        "rule_lower_animals": higher,
        "tied_animals": scores.animals - lower - higher,
        "sign_test_p": _number(scores.animal_sign_p.item(r)),
        "animal_standard_error_vs_best": _number(scores.animal_standard_error.item(r)),
    }


def _compact_summary(scores: Scores) -> dict[str, object]:
    """Log losses, the best rule and the animal-level evidence of one design."""
    return {
        "decisions": scores.decisions,
        "sessions": scores.sessions,
        "animals": scores.animals,
        "best_rule": scores.rules[scores.best],
        "animal_winner_counts": {
            rule: int(scores.animal_winners.item(r))
            for r, rule in enumerate(scores.rules)
        },
        "rules": {
            rule: {
                "log_loss": _number(scores.log_loss.item(r)),
                "log_loss_minus_best": _number(
                    scores.log_loss.item(r) - scores.log_loss.item(scores.best)
                ),
                "standard_error_vs_best": _number(scores.standard_error.item(r)),
            }
            | _animal_evidence(scores, r)
            for r, rule in enumerate(scores.rules)
        },
    }


def _calibration_summary(scores: Scores, config: ForagingConfig) -> dict[str, object]:
    """Calibration error by rule and how it relates to the winning rule.

    A rule whose forecasts never change within one fit is excluded from the
    ranking of varying forecasts, whatever its bin occupancy.
    """
    rules = scores.rules
    varying = [r for r in range(len(rules)) if scores.varies_within_fit[r]]
    order = sorted(varying, key=lambda r: -scores.calibration_error.item(r))
    least = rules[order[0]] if order else None
    constant: float | None = None
    exact = False
    if "N" in rules:
        constant = scores.calibration_error.item(rules.index("N"))
        exact = constant == 0.0
    return {
        "edges": list(config.calibration_edges),
        "error": {
            rule: _number(scores.calibration_error.item(r))
            for r, rule in enumerate(rules)
        },
        "distinct_forecasts": {
            rule: int(scores.distinct_forecasts.item(r)) for r, rule in enumerate(rules)
        },
        "varies_within_fit": {
            rule: scores.varies_within_fit[r] for r, rule in enumerate(rules)
        },
        "varying_rules_by_error": [rules[r] for r in order],
        "least_calibrated_varying_rule": least,
        "best_rule_is_least_calibrated_varying": least == rules[scores.best],
        "constant_rule_error": _number(constant) if constant is not None else None,
        "constant_rule_error_exactly_zero": exact,
    }


def _score_summary(scores: Scores, config: ForagingConfig) -> dict[str, object]:
    compact = _compact_summary(scores)
    per_rule = cast(dict[str, dict[str, object]], compact["rules"])
    for r, rule in enumerate(scores.rules):
        per_rule[rule] |= {
            "label": RULE_LABELS[rule],
            "brier": _number(scores.brier.item(r)),
            "animal_log_loss": _list(_row(scores.animal_log_loss, r)),
            "clipped_decisions": int(scores.clipped.item(r)),
            "clipped_wrong_side": int(scores.clipped_wrong.item(r)),
            "calibration": {
                "counts": _list(_row(scores.calibration_counts, r)),
                "predicted": _list(_row(scores.calibration_predicted, r)),
                "observed": _list(_row(scores.calibration_observed, r)),
            },
        }
    return compact | {
        "calibration_edges": list(config.calibration_edges),
        "calibration_summary": _calibration_summary(scores, config),
        "logit_clip": LOGIT_CLIP,
    }


def _fit_counts(
    fits: FloatArray,
    at_bound: FloatArray,
    retried: FloatArray,
    rules: tuple[str, ...] = RULES,
) -> dict[str, dict[str, int]]:
    """Fits, fits at a bound and fits that needed extra starts, per rule."""
    return {
        "fits": {rule: int(fits.item(r)) for r, rule in enumerate(rules)},
        "at_bound": {rule: int(at_bound.item(r)) for r, rule in enumerate(rules)},
        "retried": {rule: int(retried.item(r)) for r, rule in enumerate(rules)},
    }


def _stage_counts(
    at_bound: FloatArray, retried: FloatArray, rules: tuple[str, ...] = RULES
) -> dict[str, dict[str, int]]:
    """`_fit_counts` for arrays with the rule on the first axis."""
    n = len(rules)
    flat_bound: FloatArray = at_bound.reshape(n, -1)
    flat_retried: FloatArray = retried.reshape(n, -1)
    fits: FloatArray = np.full(n, float(flat_bound.shape[1]))
    return _fit_counts(fits, flat_bound.sum(axis=1), flat_retried.sum(axis=1), rules)


def _kaplan_meier_by_environment(
    times: FloatArray, events: BoolArray, environment: IntArray, n_env: int
) -> FloatArray:
    """Product-limit median of each environment over stacked replicates."""
    result: FloatArray = np.full(n_env, np.nan, dtype=np.float64)
    for env in range(n_env):
        mask: BoolArray = np.equal(environment, env)
        if bool(np.any(mask)):
            result[env] = product_limit_median(times[mask], events[mask])
    return result


def _config_summary(config: ForagingConfig) -> dict[str, object]:
    return cast(dict[str, object], json.loads(config.model_dump_json()))


def _parameter_summary(
    true: FloatArray, estimate: FloatArray, rule: str
) -> dict[str, object]:
    """Recovery error per parameter; arrays are (replicates, animals, parameters)."""
    summary: dict[str, object] = {}
    for p, name in enumerate(PARAMETER_NAMES[rule]):
        t = _last(true, p)
        e = _last(estimate, p)
        gap: FloatArray = e - t
        rmse = math.sqrt(float(np.mean(gap * gap)))
        scale = float(np.mean(np.abs(t)))
        summary[name] = {
            "mean_true": _number(float(np.mean(t))),
            "mean_fitted": _number(float(np.mean(e))),
            "rmse": _number(rmse),
            "relative_rmse": _number(rmse / scale) if scale > 0 else None,
        }
    return summary


def _generator_rng(config: ForagingConfig, *tag: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([config.seed, *tag]))


@dataclass(frozen=True, eq=False)
class RecoveryOutcome:
    """Model and parameter recovery from rule-generated stays."""

    confusion: FloatArray
    replicate_confusion: FloatArray
    true_parameters: FloatArray
    fitted_parameters: FloatArray
    censored_patches: FloatArray
    simulated_patches: FloatArray
    simulated_decisions: FloatArray
    fits: FloatArray
    at_bound: FloatArray
    retried: FloatArray


def run_recovery(
    frame: DecisionFrame,
    full_parameters: FloatArray,
    fold_of_session: IntArray,
    config: ForagingConfig,
) -> RecoveryOutcome:
    """Simulate each rule on the recorded rewards, refit all rules and compare.

    The unit of the confusion matrix is an animal in a replicate. A simulated
    stay that outlasts the recorded stay is censored at the last recorded bin:
    its decisions are stays, and no reward after the recording is invented.
    Ties in held-out loss go to the earlier rule in `RULES`. The generating
    parameters are the fits to the recorded decisions and the reward sequences
    and exits are the recorded ones, so recovery is conditional on both.
    """
    n_rules = len(RULES)
    animals = int(frame.session_animal.max()) + 1
    reps = config.recovery_replicates
    confusion: FloatArray = np.zeros((n_rules, n_rules), dtype=np.float64)
    by_replicate: FloatArray = np.zeros((n_rules, reps, n_rules), dtype=np.float64)
    true_theta: FloatArray = np.full((n_rules, reps, animals, MAX_PARAMETERS), np.nan)
    fitted: FloatArray = np.full((n_rules, reps, animals, MAX_PARAMETERS), np.nan)
    censored: FloatArray = np.zeros(n_rules, dtype=np.float64)
    patches_total: FloatArray = np.zeros(n_rules, dtype=np.float64)
    decisions_total: FloatArray = np.zeros(n_rules, dtype=np.float64)
    fits: FloatArray = np.zeros(n_rules, dtype=np.float64)
    at_bound: FloatArray = np.zeros(n_rules, dtype=np.float64)
    retried: FloatArray = np.zeros(n_rules, dtype=np.float64)
    for g, rule in enumerate(RULES):
        for rep in range(reps):
            for animal in range(animals):
                patches: IntArray = np.flatnonzero(
                    np.equal(frame.animal, animal)
                ).astype(np.int64)
                theta: FloatArray = _row(_row(full_parameters, g), animal)
                rng = _generator_rng(config, 1, g, rep, animal)
                leave_bin = simulate_leave_bins(
                    frame, patches, rule, theta, config, rng, extended=False
                )
                sim = simulated_decisions(frame, patches, leave_bin)
                censored[g] += float(np.sum(leave_bin >= NO_LEAVE))
                patches_total[g] += patches.size
                decisions_total[g] += sim.size
                fold_of_decision: IntArray = np.take(fold_of_session, sim.session)
                block = cross_validate(sim, fold_of_decision, config.folds, config)
                loss: FloatArray = np.array(
                    [
                        float(
                            np.sum(decision_log_loss(_row(block.logit, r), sim.leave))
                        )
                        for r in range(n_rules)
                    ]
                )
                winner = int(np.argmin(loss))
                confusion[g, winner] += 1.0
                by_replicate[g, rep, winner] += 1.0
                refit = fit_rules(compress(sim), config, rules=(rule,))[rule]
                true_theta[g, rep, animal] = theta
                fitted[g, rep, animal] = _pad(refit.theta)
                fits += config.folds
                at_bound += block.at_bound.sum(axis=1)
                retried += block.retried.sum(axis=1)
                fits[g] += 1.0
                at_bound[g] += float(refit.at_bound)
                retried[g] += float(refit.retries > 0)
    return RecoveryOutcome(
        confusion,
        by_replicate,
        true_theta,
        fitted,
        censored,
        patches_total,
        decisions_total,
        fits,
        at_bound,
        retried,
    )


@dataclass(frozen=True, eq=False)
class MedianCheckOutcome:
    """Simulated and observed median residence per environment under each rule."""

    observed_median: FloatArray
    observed_patches: FloatArray
    censored_median: FloatArray
    extended_median: FloatArray
    censored_fraction: FloatArray
    extension_decisions: FloatArray
    extended_decisions: FloatArray
    horizon_fraction: FloatArray


def run_simulated_median_check(
    frame: DecisionFrame,
    cv_parameters: FloatArray,
    fold_of_session: IntArray,
    n_env: int,
    config: ForagingConfig,
) -> MedianCheckOutcome:
    """Simulate stays from cross-fitted rules and compare median residence.

    Each patch is simulated with the point estimates fitted without its
    session's fold, so the check carries no parameter uncertainty. Two
    simulations are run. The censored one stops at the recorded last bin. A
    leave in a bin up to and including the recorded last bin is an event, timed
    at the jittered leave time but no later than the recorded exit. A stay that
    has not left by the end of that bin is right-censored at the recorded exit.
    The decision rests on the bin index alone. The extended one continues for
    `median_check_extension_s` more seconds with no further rewards, which is
    the conservative rule for rewards that were not recorded, and reports a
    median with the cap as the censoring time.
    """
    n_rules = len(RULES)
    reps = config.median_check_replicates
    w = config.bin_width_s
    n_patches = frame.patches
    animals = cv_parameters.shape[1]
    t_cens: FloatArray = np.zeros((n_rules, reps, n_patches))
    e_cens: BoolArray = np.zeros((n_rules, reps, n_patches), dtype=np.bool_)
    t_ext: FloatArray = np.zeros((n_rules, reps, n_patches))
    e_ext: BoolArray = np.zeros((n_rules, reps, n_patches), dtype=np.bool_)
    ext_decisions: FloatArray = np.zeros(n_rules, dtype=np.float64)
    all_decisions: FloatArray = np.zeros(n_rules, dtype=np.float64)
    fold_of_patch: IntArray = np.take(fold_of_session, frame.session)
    horizon: FloatArray = _scaled(frame.n_bins + config.extension_bins, w)
    for r, rule in enumerate(RULES):
        for rep in range(reps):
            for animal in range(animals):
                for fold in range(config.folds):
                    patches: IntArray = np.flatnonzero(
                        np.equal(frame.animal, animal) & np.equal(fold_of_patch, fold)
                    ).astype(np.int64)
                    if patches.size == 0:
                        continue
                    theta: FloatArray = _row(_row(_row(cv_parameters, r), animal), fold)
                    rng = _generator_rng(config, 2, r, rep, animal, fold)
                    jitter: FloatArray = rng.random(patches.size)
                    first = simulate_leave_bins(
                        frame, patches, rule, theta, config, rng, extended=False
                    )
                    recorded_bins: IntArray = np.take(frame.n_bins, patches)
                    happened = first < recorded_bins
                    recorded: FloatArray = np.take(frame.residence_s, patches)
                    stay_time: FloatArray = np.minimum((first + jitter) * w, recorded)
                    t_cens[r, rep, patches] = np.where(happened, stay_time, recorded)
                    e_cens[r, rep, patches] = happened
                    first_ext = simulate_leave_bins(
                        frame, patches, rule, theta, config, rng, extended=True
                    )
                    cap: FloatArray = np.take(horizon, patches)
                    left = first_ext < NO_LEAVE
                    t_ext[r, rep, patches] = np.where(
                        left, (first_ext + jitter) * w, cap
                    )
                    e_ext[r, rep, patches] = left
                    used: IntArray = np.where(
                        left, first_ext + 1, recorded_bins + config.extension_bins
                    )
                    ext_decisions[r] += float(
                        _total(np.maximum(used, recorded_bins)) - _total(recorded_bins)
                    )
                    all_decisions[r] += _total(used)
    environment: IntArray = np.tile(frame.environment, reps)
    censored_median: FloatArray = np.full((n_rules, n_env), np.nan)
    extended_median: FloatArray = np.full((n_rules, n_env), np.nan)
    for r in range(n_rules):
        censored_median[r] = _kaplan_meier_by_environment(
            np.ravel(_row(t_cens, r)),
            np.ravel(_row(e_cens, r)),
            environment,
            n_env,
        )
        extended_median[r] = _kaplan_meier_by_environment(
            np.ravel(_row(t_ext, r)),
            np.ravel(_row(e_ext, r)),
            environment,
            n_env,
        )
    observed: FloatArray = np.full(n_env, np.nan)
    counts: FloatArray = np.zeros(n_env, dtype=np.float64)
    for env in range(n_env):
        mask: BoolArray = np.equal(frame.environment, env)
        counts[env] = float(np.count_nonzero(mask))
        if bool(np.any(mask)):
            observed[env] = float(np.median(frame.residence_s[mask]))
    return MedianCheckOutcome(
        observed_median=observed,
        observed_patches=counts,
        censored_median=censored_median,
        extended_median=extended_median,
        censored_fraction=1.0 - e_cens.mean(axis=(1, 2)),
        extension_decisions=ext_decisions,
        extended_decisions=all_decisions,
        horizon_fraction=1.0 - e_ext.mean(axis=(1, 2)),
    )


def _median_errors(
    predicted: FloatArray, observed: FloatArray, patches: FloatArray
) -> dict[str, object]:
    """Mean absolute median error over the populated environments.

    Every rule must have a finite median in every populated environment, so the
    rules are compared on one common set of environments.
    """
    populated = int(np.count_nonzero(np.isfinite(observed)))
    summary: dict[str, object] = {}
    for r, rule in enumerate(RULES):
        row: FloatArray = _row(predicted, r)
        ok: BoolArray = np.isfinite(row) & np.isfinite(observed)
        if int(np.count_nonzero(ok)) < populated:
            finite = int(np.count_nonzero(ok))
            raise ForagingModelError(
                f"rule {rule} has a finite median in {finite} of {populated} "
                + "populated environments"
            )
        diff: FloatArray = np.abs(row - observed)
        weight: FloatArray = patches[ok]
        usable = populated > 0
        summary[rule] = {
            "environments": int(np.count_nonzero(ok)),
            "mean_abs_error_s": (_number(float(np.mean(diff[ok]))) if usable else None),
            "patch_weighted_abs_error_s": (
                _number(float(np.sum(diff[ok] * weight) / np.sum(weight)))
                if usable
                else None
            ),
        }
    return summary


@dataclass(frozen=True, eq=False)
class Design:
    """A decision frame with its decisions, sessions, animals and folds."""

    frame: DecisionFrame
    decisions: Decisions
    sessions: int
    animals: int
    fold_of_session: IntArray


def prepare_design(table: PatchTable, config: ForagingConfig) -> Design:
    """Frame, recorded decisions and session folds of one configuration."""
    frame = build_frame(table, config)
    if config.belief_posterior == "authored":
        check_bin_counts(frame, config)
    return Design(
        frame=frame,
        decisions=recorded_decisions(frame),
        sessions=frame.sessions,
        animals=int(frame.session_animal.max()) + 1,
        fold_of_session=assign_session_folds(
            frame.session_animal, config.folds, config.seed
        ),
    )


def _recovery_summary(
    recovery: RecoveryOutcome, config: ForagingConfig
) -> dict[str, object]:
    reps = config.recovery_replicates
    rules = RULES
    spread: dict[str, object] = {}
    overall_shares: list[float] = []
    confusion = recovery.replicate_confusion
    for rep in range(reps):
        right = 0.0
        total = 0.0
        for g in range(len(rules)):
            right += confusion.item(g, rep, g)
            total += float(np.sum(_row(_row(confusion, g), rep)))
        overall_shares.append(right / total)
    for g, rule in enumerate(rules):
        shares: list[float] = []
        for rep in range(reps):
            row_total = float(np.sum(_row(_row(confusion, g), rep)))
            shares.append(confusion.item(g, rep, g) / row_total)
        spread[rule] = _spread(shares)
    return {
        "unit": "animal within replicate",
        "replicates": reps,
        "conditional_on": (
            "recorded reward sequences and exits, and parameters fitted to the "
            "recorded decisions"
        ),
        "tie_break": "earlier rule in the order N, T, H, C, B",
        "rules": list(rules),
        "confusion": recovery.confusion.tolist(),
        "correct": _number(
            sum(recovery.confusion.item(i, i) for i in range(len(rules)))
            / max(float(np.sum(recovery.confusion)), 1.0)
        ),
        "share_recovered_by_replicate": spread,
        "overall_share_by_replicate": _spread(overall_shares),
        "censoring": {
            rule: {
                "simulated_patches": int(recovery.simulated_patches.item(g)),
                "censored_patches": int(recovery.censored_patches.item(g)),
                "simulated_decisions": int(recovery.simulated_decisions.item(g)),
                "censored_fraction": _number(
                    float(
                        recovery.censored_patches.item(g)
                        / recovery.simulated_patches.item(g)
                    )
                )
                if recovery.simulated_patches.item(g) > 0
                else None,
            }
            for g, rule in enumerate(rules)
        },
        "parameters": {
            rule: _parameter_summary(
                _row(recovery.true_parameters, g),
                _row(recovery.fitted_parameters, g),
                rule,
            )
            for g, rule in enumerate(rules)
        }
        if reps > 0
        else {},
        "fit_counts": _fit_counts(recovery.fits, recovery.at_bound, recovery.retried),
    }


def _spread(values: Sequence[float]) -> dict[str, object]:
    """Per-replicate values with their mean, standard deviation and range."""
    if len(values) == 0:
        return {"values": [], "mean": None, "sd": None, "min": None, "max": None}
    array: FloatArray = np.array(values, dtype=np.float64)
    return {
        "values": _list(array),
        "mean": _number(float(array.mean())),
        "sd": _number(float(array.std(ddof=1))) if array.size > 1 else None,
        "min": _number(float(array.min())),
        "max": _number(float(array.max())),
    }


def _median_check_summary(
    predictive: MedianCheckOutcome, table: PatchTable
) -> dict[str, object]:
    present = predictive.observed_patches > 0
    return {
        "note": (
            "simulated from cross-fitted point estimates; parameter uncertainty "
            "is not propagated"
        ),
        "environments": [dict(e) for e in table.environments],
        "observed_median_s": _list(predictive.observed_median),
        "observed_patches": _list(predictive.observed_patches),
        "censored": {
            "median_s": {
                rule: _list(_row(predictive.censored_median, r))
                for r, rule in enumerate(RULES)
            },
            "censored_patch_fraction": {
                rule: _number(float(predictive.censored_fraction.item(r)))
                for r, rule in enumerate(RULES)
            },
            "errors": _median_errors(
                predictive.censored_median,
                predictive.observed_median,
                predictive.observed_patches,
            ),
        },
        "extended": {
            "median_s": {
                rule: _list(_row(predictive.extended_median, r))
                for r, rule in enumerate(RULES)
            },
            "patch_fraction_at_cap": {
                rule: _number(float(predictive.horizon_fraction.item(r)))
                for r, rule in enumerate(RULES)
            },
            "decisions_beyond_recording": {
                rule: int(predictive.extension_decisions.item(r))
                for r, rule in enumerate(RULES)
            },
            "simulated_decisions": {
                rule: int(predictive.extended_decisions.item(r))
                for r, rule in enumerate(RULES)
            },
            "errors": _median_errors(
                predictive.extended_median,
                predictive.observed_median,
                predictive.observed_patches,
            ),
        },
        "populated_environments": int(present.sum()),
    }


def _evaluation_counts(evaluation: Evaluation) -> dict[str, dict[str, int]]:
    return _stage_counts(
        evaluation.at_bound, evaluation.retried, evaluation.scores.rules
    )


def _grid_stage_counts(grid: Mapping[str, object]) -> dict[str, dict[str, int]]:
    """Fit counts of the belief-rule prior grid, outside the primary-prior cell.

    The cell at the primary prior reuses the primary fits, which the within-animal
    stage already counts, so only the other cells add fits.
    """
    cells = cast(list[dict[str, object]], grid["cells"])
    stage: dict[str, dict[str, int]] = {
        kind: dict.fromkeys(RULES, 0) for kind in ("fits", "at_bound", "retried")
    }
    for cell in cells:
        if cell.get("is_primary_prior", False):
            continue
        counts = cast(dict[str, dict[str, int]], cell["belief_fit_counts"])
        for kind, per_rule in stage.items():
            for rule, value in counts[kind].items():
                if rule not in per_rule:
                    raise ForagingModelError("unknown rule in grid fit counts: " + rule)
                per_rule[rule] += value
    return stage


def _run_sensitivities(
    table: PatchTable,
    config: ForagingConfig,
    primary: Design,
    within: Evaluation,
    note: Callable[[str], None],
) -> dict[str, object]:
    """Refit and rescore the within-animal design under declared variations."""
    result: dict[str, object] = {}

    def refit(name: str, description: str, changes: dict[str, object]) -> None:
        note(f"sensitivity {name}")
        varied = config.model_copy(update=changes)
        design = prepare_design(table, varied)
        evaluation = evaluate_within_animal(
            design.decisions,
            design.fold_of_session,
            design.sessions,
            design.animals,
            varied,
        )
        result[name] = (
            {"description": description, "changes": changes}
            | _compact_summary(evaluation.scores)
            | {"fit_counts": _evaluation_counts(evaluation)}
        )

    refit(
        "residence_outliers_kept",
        "Patches flagged by the residence-outlier rule stay in the table.",
        {"drop_residence_outliers": False},
    )
    refit(
        "early_sessions_included",
        "Sessions before the primary range enter.",
        {"min_session": config.sensitivity_min_session},
    )
    note("sensitivity forward_chaining")
    blocks = forward_chaining_blocks(primary.frame.session_animal, config.folds)
    chained = evaluate_forward_chaining(
        primary.decisions, blocks, primary.sessions, primary.animals, config
    )
    result["forward_chaining"] = (
        {
            "description": (
                "Within animal, sessions in order of session number are cut into "
                "contiguous blocks. Each block after the first is predicted by "
                "fits to the earlier blocks."
            ),
            "blocks": config.folds,
        }
        | _compact_summary(chained.scores)
        | {"fit_counts": _evaluation_counts(chained)}
    )
    group: IntArray = primary.decisions.animal * config.folds + np.take(
        primary.fold_of_session, primary.decisions.session
    )
    belief_row = RULES.index("B")

    def belief_variant(varied: ForagingConfig) -> tuple[Scores, Evaluation]:
        """Refit rule B under a variation and rescore it beside the unchanged rules."""
        belief = evaluate_within_animal(
            primary.decisions,
            primary.fold_of_session,
            primary.sessions,
            primary.animals,
            varied,
            ("B",),
        )
        stacked: FloatArray = np.concatenate((within.logit[:belief_row], belief.logit))
        scores = score_predictions(
            stacked,
            primary.decisions,
            primary.sessions,
            primary.animals,
            config,
            RULES,
            group,
        )
        return scores, belief

    def logit_shift(belief: Evaluation) -> dict[str, object]:
        """Held-out logit of rule B against the primary rule B."""
        gap: FloatArray = np.abs(_row(belief.logit, 0) - _row(within.logit, belief_row))
        return {
            "max_logit_difference": _number(float(np.max(gap))),
            "mean_logit_difference": _number(float(np.mean(gap))),
        }

    note("sensitivity belief_prior_grid")
    grid: list[dict[str, object]] = []
    for shape in config.sensitivity_prior_shapes:
        for rate in config.sensitivity_prior_rates_s:
            varied = config.model_copy(
                update={"prior_shape": shape, "prior_rate_s": rate}
            )
            if shape == config.prior_shape and rate == config.prior_rate_s:
                scores = within.scores
                counts = _evaluation_counts(within)
                counts = {key: {"B": value["B"]} for key, value in counts.items()}
            else:
                scores, belief = belief_variant(varied)
                counts = _evaluation_counts(belief)
            grid.append(
                {
                    "prior_shape": shape,
                    "prior_rate_s": rate,
                    "is_primary_prior": shape == config.prior_shape
                    and rate == config.prior_rate_s,
                    "belief_fit_counts": counts,
                }
                | _compact_summary(scores)
            )
    result["belief_prior_grid"] = {
        "description": (
            "Rule B refitted over the declared grid of prior shape and rate. "
            "The other rules are unchanged."
        ),
        "prior_shapes": list(config.sensitivity_prior_shapes),
        "prior_rates_s": list(config.sensitivity_prior_rates_s),
        "cells": grid,
        "belief_best_cells": sum(1 for cell in grid if cell["best_rule"] == "B"),
    }
    note("sensitivity belief_resolution")
    resolution: list[dict[str, object]] = []
    distinct = compress(primary.decisions)
    for levels in config.sensitivity_belief_levels:
        varied = config.model_copy(update={"belief_levels": levels})
        scores, belief = belief_variant(varied)
        estimate_error = max(
            cast(
                float,
                _discretization_entry(distinct, tau, "start", varied)["worst_relative"],
            )
            for tau in audit_taus(config)
        )
        resolution.append(
            {
                "levels": belief_for(varied).levels,
                "file_sha256": belief_for(varied).file_sha256,
                "worst_relative_estimate_error": _number(estimate_error),
                "belief_fit_counts": _evaluation_counts(belief),
            }
            | logit_shift(belief)
            | _compact_summary(scores)
        )
    result["belief_resolution"] = {
        "description": (
            "Rule B refitted on grids of other sizes, each generated from the "
            "declared design and read through the same extraction as the authored "
            "file. The other rules are unchanged."
        ),
        "authored_levels": belief_for(config).levels,
        "cells": resolution,
        "belief_best_cells": sum(1 for cell in resolution if cell["best_rule"] == "B"),
    }
    note("sensitivity belief_conjugate")
    reference = config.model_copy(update={"belief_posterior": "conjugate"})
    scores, belief = belief_variant(reference)
    result["belief_conjugate"] = (
        {
            "description": (
                "Rule B refitted with the continuous Gamma posterior in place of "
                "the discretized belief. The other rules are unchanged."
            ),
            "belief_fit_counts": _evaluation_counts(belief),
        }
        | logit_shift(belief)
        | _compact_summary(scores)
    )
    return result


def belief_ledger(
    frame: DecisionFrame, config: ForagingConfig, native_calls: int
) -> dict[str, object]:
    """Extracted belief tables, the bytes they came from and the audit plan.

    The reported fits evaluate the closed form on the extracted tables, and
    ``native_calls`` is the number of native posterior calls the study measured on
    the model. The dedicated model audit conditions the native GNN posterior along
    the stays named here and must make exactly the recorded number of calls.
    """
    model = belief_for(config)
    if (
        model.prior_overridden
        or config.belief_levels != config.belief_file_levels
        or config.belief_posterior != "authored"
    ):
        raise ForagingModelError("the primary design must use the authored belief")
    stays = audit_stays(frame, config)
    bins: IntArray = np.take(frame.n_bins, stays)
    ledger: dict[str, object] = dict(model.summary())
    ledger |= {
        "inference_path": "closed form on the extracted tables",
        "native_calls_in_study": native_calls,
        "max_bin_count": max_bin_count(frame),
        "top_mass_limit": TOP_MASS_LIMIT,
        "native_audit": {
            "stays_per_animal": config.native_audit_stays_per_animal,
            "stays": int(stays.size),
            "decisions": round(_total(bins)),
            "native_calls": planned_calls(frame, stays),
            "decay_constants_s": list(audit_taus(config)),
            "tolerance": config.native_audit_tolerance,
        },
    }
    return ledger


def planned_calls(frame: DecisionFrame, stays: IntArray) -> int:
    """Native conditioning calls along stays: one per bin except the leaving bin."""
    bins: IntArray = np.take(frame.n_bins, stays)
    return round(_total(np.maximum(bins - 1, 0)))


def write_belief_model(config: ForagingConfig | None = None) -> Path:
    """Rewrite the authored belief file from the design (maintenance entry point).

    The committed file is the source the study reads; a test requires it to equal
    this output for the committed configuration.
    """
    path = MODELS / (config or load_foraging_config()).belief_model
    _ = path.write_text(
        belief_design(config or load_foraging_config()).render(), encoding="utf-8"
    )
    return path


def audit_taus(config: ForagingConfig) -> tuple[float, ...]:
    """Decay constants of the native audit: both bounds and the declared starts."""
    return tuple(sorted({*config.tau_bounds_s, *config.tau_starts_s}))


def audit_stays(frame: DecisionFrame, config: ForagingConfig) -> IntArray:
    """Seeded sample of stays in every animal, in animal order.

    A function of the seed, the frame and the declared count alone. An animal
    with fewer stays than the declared count is an inconsistent design.
    """
    chosen: list[IntArray] = []
    for animal in range(int(frame.session_animal.max()) + 1):
        stays: IntArray = np.flatnonzero(np.equal(frame.animal, animal)).astype(
            np.int64
        )
        if stays.size < config.native_audit_stays_per_animal:
            raise ForagingModelError(
                f"animal {animal} has fewer stays than the native audit sample"
            )
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, 5, animal]))
        order: IntArray = rng.permutation(stays.size).astype(np.int64)
        picked: IntArray = np.take(stays, order[: config.native_audit_stays_per_animal])
        chosen.append(picked)
    result: IntArray = np.concatenate(chosen)
    return result


def _weighted_median(values: FloatArray, weights: FloatArray) -> float:
    """Smallest value whose cumulative weight reaches half the total."""
    order: IntArray = np.argsort(values, kind="stable").astype(np.int64)
    cumulative: FloatArray = np.cumsum(np.take(weights, order))
    half = 0.5 * cumulative.item(-1)
    position = int(np.count_nonzero(cumulative < half))
    return float(np.take(values, order).item(position))


def _discretization_entry(
    table: CountTable, tau_s: float, source: str, config: ForagingConfig
) -> dict[str, object]:
    """Error of the discretized current-rate estimate against the Gamma posterior."""
    reference = config.model_copy(update={"belief_posterior": "conjugate"})
    authored, _ = _rate_and_slope(table.rows, tau_s, config)
    exact, _ = _rate_and_slope(table.rows, tau_s, reference)
    gap: FloatArray = np.abs(authored - exact)
    relative: FloatArray = gap / exact
    weights: FloatArray = table.stays + table.leaves
    return {
        "tau_s": tau_s,
        "source": source,
        "worst_abs_per_s": _number(float(np.max(gap))),
        "worst_relative": _number(float(np.max(relative))),
        "median_relative": _number(_weighted_median(relative, weights)),
    }


def discretization_summary(
    decisions: Decisions, full: FullFits, config: ForagingConfig
) -> dict[str, object]:
    """How close the discretized belief is to the continuous conjugate posterior.

    The estimate is compared on every distinct decision of the table at both
    decay-constant bounds, at the declared starts and at each animal's fitted
    constant, and the logit shift is the fitted precision times the estimate gap.
    """
    row = RULES.index("B")
    table = compress(decisions)
    reference = config.model_copy(update={"belief_posterior": "conjugate"})
    entries: list[dict[str, object]] = [
        _discretization_entry(
            table,
            tau,
            "bound" if tau in config.tau_bounds_s else "start",
            config,
        )
        for tau in audit_taus(config)
    ]
    shifts: list[float] = []
    for animal in range(full.parameters.shape[1]):
        theta = cast(FloatArray, full.parameters[row, animal])
        tau = math.exp(theta.item(2))
        entries.append(_discretization_entry(table, tau, "fitted", config))
        mine: IntArray = np.flatnonzero(np.equal(decisions.animal, animal)).astype(
            np.int64
        )
        own = compress(decisions.take(mine))
        authored, _ = _rate_and_slope(own.rows, tau, config)
        exact, _ = _rate_and_slope(own.rows, tau, reference)
        shift: FloatArray = np.abs(theta.item(1) * (authored - exact))
        shifts.append(float(np.max(shift)))

    def peak(key: str) -> float:
        return max(cast(float, entry[key]) for entry in entries)

    return {
        "entries": entries,
        "worst_abs_per_s": _number(peak("worst_abs_per_s")),
        "worst_relative": _number(peak("worst_relative")),
        "typical_relative": _number(peak("median_relative")),
        "worst_logit_shift_at_fit": _number(max(shifts)),
        "distinct_decisions": int(table.rows.size),
    }


def evaluate_foraging_models(
    table: PatchTable,
    config: ForagingConfig,
    *,
    progress: Callable[[str], None] | None = None,
) -> ForagingModelResults:
    """Compare the five leaving rules on one patch table.

    Stages: grouped K-fold within animal, leave-one-animal-out with pooled
    parameters, per-animal fits on all data, model recovery on simulated stays,
    a simulated-median check of residence per environment and the declared
    sensitivity analyses.
    """

    def note(message: str) -> None:
        if progress is not None:
            progress(message)

    design = prepare_design(table, config)
    native_before = execution_count(belief_for(config).identity)
    frame = design.frame
    decisions = design.decisions
    sessions = design.sessions
    animals = design.animals
    fold_of_session = design.fold_of_session
    note("k-fold within animal")
    within = evaluate_within_animal(
        decisions, fold_of_session, sessions, animals, config
    )
    note("leave one animal out")
    across = evaluate_leave_one_animal_out(decisions, sessions, animals, config)
    note("per-animal fits")
    full = fit_full(decisions, animals, config)
    note("model recovery")
    recovery = run_recovery(frame, full.parameters, fold_of_session, config)
    n_env = len(table.environments)
    animal_found: IntArray = np.unique(np.take(table.animal_code, frame.table_index))
    animal_codes = [animal_found.item(i) for i in range(animal_found.size)]
    note("simulated-median check")
    predictive = run_simulated_median_check(
        frame, within.parameters, fold_of_session, n_env, config
    )
    sensitivity = _run_sensitivities(table, config, design, within, note)

    full_counts = _stage_counts(full.at_bound, full.retried)
    full_summary: dict[str, object] = {
        rule: {
            "parameter_names": list(PARAMETER_NAMES[rule]),
            "per_animal": [
                _list(full.parameters[r, a, : len(PARAMETER_NAMES[rule])])
                for a in range(animals)
            ],
            "nll_per_decision": _list(_row(full.nll, r)),
        }
        for r, rule in enumerate(RULES)
    }
    within_counts = _evaluation_counts(within)
    across_counts = _evaluation_counts(across)
    recovery_summary = _recovery_summary(recovery, config)
    stage_counts: dict[str, dict[str, dict[str, int]]] = {
        "kfold_within_animal": within_counts,
        "leave_one_animal_out": across_counts,
        "full_fits": full_counts,
        "recovery": _fit_counts(recovery.fits, recovery.at_bound, recovery.retried),
    }
    for name in ("residence_outliers_kept", "early_sessions_included"):
        stage_counts[name] = cast(
            dict[str, dict[str, int]],
            cast(dict[str, object], sensitivity[name])["fit_counts"],
        )
    stage_counts["forward_chaining"] = cast(
        dict[str, dict[str, int]],
        cast(dict[str, object], sensitivity["forward_chaining"])["fit_counts"],
    )
    stage_counts["belief_prior_grid"] = _grid_stage_counts(
        cast(dict[str, object], sensitivity["belief_prior_grid"])
    )
    stage_counts["belief_resolution"] = _grid_stage_counts(
        cast(dict[str, object], sensitivity["belief_resolution"])
    )
    stage_counts["belief_conjugate"] = _grid_stage_counts(
        {"cells": [cast(dict[str, object], sensitivity["belief_conjugate"])]}
    )
    total: dict[str, dict[str, int]] = {
        key: {
            rule: sum(stage[key].get(rule, 0) for stage in stage_counts.values())
            for rule in RULES
        }
        for key in ("fits", "at_bound", "retried")
    }
    flagged = int(np.count_nonzero(table.residence_outlier))
    summary: dict[str, object] = {
        "config": _config_summary(config),
        "rules": {rule: RULE_LABELS[rule] for rule in RULES},
        "counts": {
            "rules": len(RULES),
            "cue_lag_bins": CUE_LAG_BINS,
            "animals": animals,
            "sessions": sessions,
            "decisions": decisions.size,
            "patches": frame.patches,
            "residence_outliers_flagged_in_table": flagged,
            "residence_outliers_dropped": (
                int(
                    np.count_nonzero(
                        table.residence_outlier
                        & (table.session >= config.min_session)
                        & (table.session <= config.max_session)
                    )
                )
                if config.drop_residence_outliers
                else 0
            ),
            "folds": config.folds,
        },
        "data": {
            "patches": frame.patches,
            "decisions": decisions.size,
            "sessions": sessions,
            "animals": animals,
            "animal_names": [table.animals[c] for c in animal_codes],
            "sessions_per_animal": np.bincount(frame.session_animal).tolist(),
            "decision_leave_fraction": _number(float(decisions.leave.mean())),
            "min_session": int(np.min(np.take(table.session, frame.table_index))),
            "max_session": int(np.max(np.take(table.session, frame.table_index))),
        },
        "kfold_within_animal": _score_summary(within.scores, config)
        | {
            "folds": config.folds,
            "fits": [within_counts["fits"][rule] for rule in RULES],
            "at_bound_fits": [within_counts["at_bound"][rule] for rule in RULES],
            "retried_fits": [within_counts["retried"][rule] for rule in RULES],
        },
        "leave_one_animal_out": _score_summary(across.scores, config)
        | {
            "fits": [across_counts["fits"][rule] for rule in RULES],
            "at_bound_fits": [across_counts["at_bound"][rule] for rule in RULES],
            "retried_fits": [across_counts["retried"][rule] for rule in RULES],
        },
        "full_fits": full_summary,
        "recovery": recovery_summary,
        "simulated_median_check": _median_check_summary(predictive, table),
        "sensitivity": sensitivity,
        "belief": belief_ledger(
            frame,
            config,
            execution_delta(native_before).posterior_calls,
        )
        | {"discretization": discretization_summary(decisions, full, config)},
        "fit_counts": {"by_stage": stage_counts, "total": total},
    }
    arrays: dict[str, FloatArray] = {
        "cv_parameters": within.parameters,
        "loao_parameters": across.parameters,
        "full_parameters": full.parameters,
        "kfold_session_loss": within.scores.session_loss,
        "kfold_session_decisions": within.scores.session_decisions,
        "loao_session_loss": across.scores.session_loss,
        "session_animal": frame.session_animal.astype(np.float64),
        "session_fold": fold_of_session.astype(np.float64),
        "recovery_confusion": recovery.confusion,
        "recovery_replicate_confusion": recovery.replicate_confusion,
        "recovery_true_parameters": recovery.true_parameters,
        "recovery_fitted_parameters": recovery.fitted_parameters,
        "median_check_observed": predictive.observed_median,
        "median_check_censored": predictive.censored_median,
        "median_check_extended": predictive.extended_median,
    }
    return ForagingModelResults(summary=summary, arrays=arrays)
