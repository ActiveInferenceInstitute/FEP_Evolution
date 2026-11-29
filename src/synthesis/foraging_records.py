"""Patch records from freely moving mouse patch-foraging sessions.

The sessions are the Poisson-drip recordings of Webb et al. (2025). A session
holds a 500 Hz log of one integer word per sample (the GPIO word) and the
state-machine configuration that ran the task. This module decodes the word by
label, applies the entry and leaving timings that the state machine itself
declares, and returns one record per patch. A patch is a stay at one port.

The records support a behavioural test of leaving rules. They carry no
inheritance, reproduction or fitness information.
"""

import io
import json
import math
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, cast

import numpy as np
import yaml

from .probability import FloatArray

type IntArray = np.ndarray[tuple[int, ...], np.dtype[np.int64]]
type GenericArray = np.ndarray[tuple[int, ...], np.dtype[np.generic]]
type BoolArray = np.ndarray[tuple[int, ...], np.dtype[np.bool_]]
type EnvironmentKey = tuple[int, tuple[float, float, float, float]]

POISSON_DRIP: Final = "Poisson Drip"
EXPECTED_HEADER: Final = ("Experiment Data File.", "Version")

NOT_POISSON_DRIP: Final = "not_poisson_drip"
IDENTITY: Final = "identity_conflict"
NO_PATCHES: Final = "no_patches_detected"
REWARD_OUTSIDE: Final = "reward_outside_patch"
LAST_PATCH: Final = "last_patch_of_session"
TOO_FEW: Final = "too_few_patches"
LATENCY_PATCH: Final = "long_reward_latency_patch"
LATENCY_SESSION: Final = "long_reward_latency_session"
DATA_GAP: Final = "data_gap_in_patch"
OUTLIER: Final = "residence_outlier"
TOO_FEW_AFTER: Final = "too_few_patches_after_filters"
REASONS: Final = (
    NOT_POISSON_DRIP,
    IDENTITY,
    NO_PATCHES,
    REWARD_OUTSIDE,
    LAST_PATCH,
    DATA_GAP,
    TOO_FEW,
    LATENCY_PATCH,
    LATENCY_SESSION,
    OUTLIER,
    TOO_FEW_AFTER,
)
FORMAT_VERSION: Final = 2
ZIP_DATE: Final = (1980, 1, 1, 0, 0, 0)
LEADING_ROWS: Final = 20
EDGE_SLACK_S: Final = 1e-9


class ForagingRecordError(ValueError):
    """A session file or table violates the documented format."""


@dataclass(frozen=True)
class PortEnvironment:
    """The reward environment and gating delays of one port, from the state machine."""

    port: int
    poke_bit: int
    reward_bit: int
    decay_tau_s: float
    initial_rate_per_s: float
    drip_volume_ul: float
    reward_volume_ul: float
    switch_rate: float
    entry_delay_s: float
    leave_grace_s: float
    pump_sequence_s: float
    check_interval_s: float

    @property
    def key(self) -> tuple[float, float, float, float]:
        """The parameters that define the environment at this port."""
        return (
            self.decay_tau_s,
            self.initial_rate_per_s,
            self.drip_volume_ul,
            self.reward_volume_ul,
        )


@dataclass(frozen=True, eq=False)
class Patch:
    """One stay at one port. Times are seconds from the first valid sample."""

    animal: str
    session: int
    port: int
    ordinal: int
    entry_time_s: float
    exit_time_s: float
    reward_times_s: FloatArray
    travel_time_s: float
    track_m: int
    environment: PortEnvironment
    environment_key: EnvironmentKey
    gap_in_stay: bool
    residence_outlier: bool = False

    @property
    def residence_time_s(self) -> float:
        """Poke onset to final unpoke."""
        return self.exit_time_s - self.entry_time_s

    @property
    def process_residence_s(self) -> float:
        """Residence measured from the end of the entry delay, on the reward clock."""
        return self.residence_time_s - self.environment.entry_delay_s


@dataclass(frozen=True)
class SessionDiagnostics:
    """Counts that describe how one session was segmented."""

    samples: int
    sampling_hz: float
    leading_rows_dropped: int
    data_gaps: int
    largest_gap_s: float
    pokes_by_port: tuple[int, ...]
    aborted_entries: int
    off_port_pokes: int
    grace_merges: int
    pump_extended_merges: int
    truncated_final_patch: bool
    reward_pulses: int
    reward_pulses_outside_patches: int
    entry_tolerance_pokes: int
    grace_tolerance_gaps: int


@dataclass(frozen=True)
class SessionRecords:
    """The parse of one session: patches, or the reason the session is skipped."""

    animal: str
    session: int
    task_type: str
    note: str
    skip_reason: str | None
    track_m: int
    ports: tuple[PortEnvironment, ...]
    patches: tuple[Patch, ...]
    duration_s: float
    diagnostics: SessionDiagnostics | None
    identity_note: str | None = None


@dataclass(frozen=True)
class ExclusionRules:
    """Thresholds of the exclusion rules.

    The patch minimum, the outlier width, the latency limits and the minimum after
    filters follow the authors' description. Dropping the last patch of each session
    is not in that description and is a rule of this module.
    """

    min_patches: int = 20
    outlier_sd: float = 3.0
    max_latency_s: float = 0.5
    max_latency_fraction: float = 0.1
    min_patches_after_filters: int = 10
    drop_last_patch: bool = True


@dataclass(frozen=True)
class ReasonCount:
    """Sessions and patches removed under one named reason."""

    sessions: int
    patches: int


@dataclass(frozen=True)
class SessionOutcome:
    """What happened to one session under the exclusion rules."""

    animal: str
    session: int
    status: str
    reason: str | None
    detected_patches: int
    kept_patches: int


@dataclass(frozen=True)
class ExclusionResult:
    """Kept patches, per-session outcomes and counts by reason."""

    kept: tuple[Patch, ...]
    outcomes: tuple[SessionOutcome, ...]
    counts: Mapping[str, ReasonCount]
    latency_rule_evaluated: bool
    outliers_short: int
    outliers_long: int


def _mapping(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ForagingRecordError(f"{where} must be a mapping")
    return cast(Mapping[str, object], value)


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ForagingRecordError(f"{where} must be a number")
    return float(value)


def _integer(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ForagingRecordError(f"{where} must be an integer")
    return value


def _text(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise ForagingRecordError(f"{where} must be text")
    return value


def _child(parent: Mapping[str, object], key: str, where: str) -> Mapping[str, object]:
    if key not in parent:
        raise ForagingRecordError(f"{where} lacks {key}")
    return _mapping(parent[key], f"{where}/{key}")


def load_params(text: str) -> Mapping[str, object]:
    """Parse a session configuration file."""
    return _mapping(cast(object, yaml.safe_load(text)), "configuration")


def task_type(params: Mapping[str, object]) -> str:
    """The task label recorded by the session."""
    info = _child(params, "Info", "configuration")
    return _text(info.get("TaskType"), "Info/TaskType")


def track_length_m(note: str) -> int:
    """The track length in metres named by the session note."""
    match = re.search(r"(\d+)\s*m(?![a-z])", note, flags=re.IGNORECASE)
    if match is None:
        raise ForagingRecordError(f"no track length in note {note!r}")
    return int(match.group(1))


def _elapsed_ms(state: Mapping[str, object], where: str) -> float:
    transitions = _child(state, "NextState", where)
    durations = [
        _number(rule.get("Duration"), f"{where}/Duration")
        for name in sorted(transitions)
        if (rule := _mapping(transitions[name], f"{where}/{name}")).get("ConditionType")
        == "ElapsedTime"
    ]
    if len(durations) != 1:
        raise ForagingRecordError(f"{where} needs exactly one ElapsedTime rule")
    return durations[0]


def _delay_ms(states: Mapping[str, object], name: str) -> float:
    """The fixed delay of a Delay state; a state that is absent adds nothing."""
    if name not in states:
        return 0.0
    settings = _child(_child(states, name, "States"), "Params", name)
    return _number(settings.get("Value"), f"{name}/Value")


def _gpio_bits(params: Mapping[str, object]) -> Mapping[str, tuple[int, int]]:
    gpio = _child(params, "GPIO", "configuration")
    bits: dict[str, tuple[int, int]] = {}
    for label in sorted(gpio):
        number = _integer(
            _child(gpio, label, "GPIO").get("Number"), f"GPIO/{label}/Number"
        )
        if number < 1:
            raise ForagingRecordError(f"GPIO/{label}/Number must be at least 1")
        bits[label] = (number, number - 1)
    return bits


def read_ports(params: Mapping[str, object]) -> tuple[PortEnvironment, ...]:
    """Read per-port reward parameters and gating delays from the state machine."""
    states = _child(_child(params, "StateMachine", "configuration"), "States", "State")
    bits = _gpio_bits(params)
    ports: list[PortEnvironment] = []
    for name in sorted(states):
        found = re.fullmatch(r"InPatch(\d+)-Waiting", name)
        if found is None:
            continue
        port = int(found.group(1))
        waiting = _child(states, name, "States")
        if waiting.get("Type") != "Patch":
            raise ForagingRecordError(f"{name} is not a Patch state")
        where = f"States/{name}"
        settings = _child(waiting, "Params", where)
        model = _child(settings, "ModelParams", f"{where}/Params")
        if settings.get("ModelType") != "Poisson":
            raise ForagingRecordError(f"{name} does not run a Poisson model")
        available = _child(
            _child(waiting, "NextState", where), f"InPatch{port}-Available", where
        )
        if available.get("ConditionType") != "Reward":
            raise ForagingRecordError(f"{name} availability is not a Reward rule")
        entering = _child(states, f"InPatch{port}-Entering", "States")
        entry_ms = _elapsed_ms(entering, f"States/InPatch{port}-Entering")
        leaving = _child(states, f"InPatch{port}-Leaving", "States")
        grace_ms = _elapsed_ms(leaving, f"States/InPatch{port}-Leaving")
        check_ms = _elapsed_ms(
            _child(states, f"InPatch{port}-Available", "States"),
            f"States/InPatch{port}-Available",
        )
        pump_ms = sum(
            _delay_ms(states, f"InPatch{port}-{kind}")
            for kind in ("PumpOnDelay", "PumpOffDelay")
        )
        poke_number, poke_bit = bits[f"Poke{port}"]
        stages = _child(entering, "NextState", f"States/InPatch{port}-Entering")
        pins = {
            _integer(rule.get("Pin"), "Entering/Pin")
            for label in sorted(stages)
            if (rule := _mapping(stages[label], label)).get("ConditionType") == "GPIO"
        }
        if pins != {poke_number}:
            raise ForagingRecordError(f"Entering pin disagrees with Poke{port}")
        dispense = _text(
            _child(
                _child(states, f"InPatch{port}-Reward", "States"),
                "Params",
                f"InPatch{port}-Reward",
            ).get("DispensePin"),
            "DispensePin",
        )
        ports.append(
            PortEnvironment(
                port=port,
                poke_bit=poke_bit,
                reward_bit=bits[dispense][1],
                decay_tau_s=_number(model.get("tau"), f"{where}/tau"),
                initial_rate_per_s=_number(model.get("lambda0"), f"{where}/lambda0"),
                drip_volume_ul=_number(model.get("V0"), f"{where}/V0"),
                reward_volume_ul=_number(available.get("Value"), f"{where}/Value"),
                switch_rate=_number(settings.get("SwitchRate"), f"{where}/SwitchRate"),
                entry_delay_s=entry_ms / 1000.0,
                leave_grace_s=grace_ms / 1000.0,
                pump_sequence_s=pump_ms / 1000.0,
                check_interval_s=check_ms / 1000.0,
            )
        )
    if len(ports) != 2:
        raise ForagingRecordError("a session needs exactly two patch ports")
    return tuple(ports)


@dataclass(frozen=True)
class SessionLog:
    """A decoded data file: time, the GPIO word and the missing-sample intervals."""

    seconds: FloatArray
    word: IntArray
    step_s: float
    leading_rows_dropped: int
    gaps: tuple[tuple[float, float], ...]


def read_log(data: bytes) -> SessionLog:
    """Decode a data file.

    The first rows of a file are start-up artifacts: a placeholder row and
    buffered rows whose master time does not continue the sampling interval. Every
    row up to the last irregular step among the first rows is dropped. Later
    irregular steps are recorded as gaps, each as the times of the samples on
    either side. Time is measured from the first valid sample.
    """
    head = data.split(b"\n", 2)
    if len(head) < 3:
        raise ForagingRecordError("data file lacks the two header lines")
    for line, expected in zip(head[:2], EXPECTED_HEADER):
        if not line.decode("ascii").strip().startswith(expected):
            raise ForagingRecordError(f"unexpected header line {line!r}")
    table: FloatArray = np.loadtxt(
        io.BytesIO(data), delimiter=",", skiprows=2, usecols=(0, 1), dtype=np.float64
    )
    if table.ndim != 2 or table.shape[0] < 4 + LEADING_ROWS:
        raise ForagingRecordError("data file has too few samples")
    master: FloatArray = table[:, 0]
    word: FloatArray = table[:, 1]
    step = float(np.median(np.diff(master)))
    steps: FloatArray = np.diff(master[: LEADING_ROWS + 1])
    irregular = np.flatnonzero(np.abs(steps - step) > 0.5 * step)
    start = int(irregular.item(-1)) + 1 if irregular.size else 0
    master, word = master[start:], word[start:]
    gaps: FloatArray = np.diff(master)
    if float(np.min(gaps)) <= 0.0:
        raise ForagingRecordError("master time is not strictly increasing")
    words: IntArray = word.astype(np.int64)
    if not np.array_equal(word, words) or int(np.min(words)) < 0:
        raise ForagingRecordError("GPIO words must be non-negative integers")
    seconds: FloatArray = (master - master.item(0)) / 1000.0
    missing = np.flatnonzero(gaps > 1.5 * step)
    intervals = tuple((seconds.item(int(k)), seconds.item(int(k) + 1)) for k in missing)
    return SessionLog(seconds, words, step / 1000.0, start, intervals)


def _bit(word: IntArray, bit: int) -> BoolArray:
    return ((word >> bit) & 1).astype(np.bool_)


def _pokes(signal: BoolArray, seconds: FloatArray) -> list[tuple[float, float, bool]]:
    """Intervals of a high signal as (start, end, still high at the last sample)."""
    rises = np.flatnonzero(signal[1:] & ~signal[:-1]) + 1
    falls = np.flatnonzero(~signal[1:] & signal[:-1]) + 1
    if signal.item(0):
        rises = np.concatenate((np.zeros(1, dtype=rises.dtype), rises))
    open_end = bool(signal.item(-1))
    if open_end:
        falls = np.concatenate((falls, np.full(1, signal.size - 1, dtype=falls.dtype)))
    return [
        (seconds.item(int(r)), seconds.item(int(f)), open_end and k == len(rises) - 1)
        for k, (r, f) in enumerate(zip(rises, falls))
    ]


def _after(times: FloatArray, start: float) -> FloatArray:
    kept: FloatArray = times[times >= start]
    return kept


def _rising_times(signal: BoolArray, seconds: FloatArray) -> FloatArray:
    return np.take(seconds, np.flatnonzero(signal[1:] & ~signal[:-1]) + 1)


def parse_session(
    data: bytes,
    params: Mapping[str, object],
    *,
    tolerance_samples: int = 2,
    max_gap_s: float = 0.1,
    animal: str | None = None,
    session: int | None = None,
) -> SessionRecords:
    """Segment one session into patches under its own state-machine timings.

    A poke counts as an entry when it lasts longer than the entry delay. A
    later poke at the same port that begins within the leaving grace of an
    unpoke continues the patch. The poke pin is not read while a reward pump
    sequence runs, so an unpoke inside a sequence starts the grace clock when
    the sequence ends. Pokes at the port just left, and pokes while the other
    port is awaited, are ignored, as in the task. A gap of missing samples longer
    than ``max_gap_s`` resets the awaited port, makes the travel time across it
    NaN and marks the stays it overlaps. ``animal`` and ``session`` from the
    archive path override ``Info``; a mismatch is recorded in ``identity_note``,
    and the exclusion rules remove such a session. A session whose task type is
    not Poisson Drip returns no patches and the reason.
    """
    info = _child(params, "Info", "configuration")
    info_animal = _text(info.get("MouseID"), "Info/MouseID")
    info_session = _integer(info.get("Session"), "Info/Session")
    task = task_type(params)
    note = _text(info.get("Note"), "Info/Note")
    who = info_animal if animal is None else animal
    which = info_session if session is None else session
    mismatch = (
        None
        if (who, which) == (info_animal, info_session)
        else (
            f"path names {who} session {which}; "
            + f"Info names {info_animal} session {info_session}"
        )
    )
    if task != POISSON_DRIP:
        return SessionRecords(
            who, which, task, note, NOT_POISSON_DRIP, 0, (), (), 0.0, None, mismatch
        )
    track = track_length_m(note)
    ports = read_ports(params)
    log = read_log(data)
    seconds, word, step = log.seconds, log.word, log.step_s
    tolerance = tolerance_samples * step
    data_gaps = [(a, b) for a, b in log.gaps if b - a - step > max_gap_s]

    def gap_within(lo: float, hi: float) -> bool:
        return any(b >= lo and a < hi for a, b in data_gaps)

    by_port = {env.port: env for env in ports}
    # Reward pins glitch while the board configures them at the start of a file.
    startup = LEADING_ROWS * step
    reward_times = {
        env.port: _after(_rising_times(_bit(word, env.reward_bit), seconds), startup)
        for env in ports
    }

    def released(port: int, unpoke: float, since: float) -> float:
        """When the state machine starts reading the poke pin after an unpoke."""
        env = by_port[port]
        times = reward_times[port]
        cutoff = unpoke + env.check_interval_s + tolerance
        last = int(np.searchsorted(times, cutoff, side="right")) - 1
        if last >= 0:
            onset = times.item(last)
            if onset >= since and onset + env.pump_sequence_s > unpoke:
                return onset + env.pump_sequence_s
        return unpoke

    segments = sorted(
        (start, end, env.port, open_end)
        for env in ports
        for start, end, open_end in _pokes(_bit(word, env.poke_bit), seconds)
    )
    aborted = off_port = merges = extended = 0
    entry_tolerance = grace_tolerance = 0
    expected: int | None = None
    previous_end = float("nan")
    stays: list[tuple[int, float, float, bool]] = []
    k = 0
    while k < len(segments):
        start, end, port, open_end = segments[k]
        env = by_port[port]
        if expected is not None and gap_within(previous_end, end):
            expected = None
        if expected is not None and port != expected:
            off_port += 1
            k += 1
        elif end - start <= env.entry_delay_s + tolerance + EDGE_SLACK_S:
            aborted += 1
            entry_tolerance += int(end - start > env.entry_delay_s + EDGE_SLACK_S)
            k += 1
        else:
            first, last = start, k
            limit = tolerance + EDGE_SLACK_S
            for j in range(k + 1, len(segments)):
                s2, e2, p2, o2 = segments[j]
                wait = s2 - released(port, end, first)
                if wait > env.leave_grace_s + limit:
                    break
                if p2 == port:
                    merges += 1
                    grace_tolerance += int(wait > env.leave_grace_s + EDGE_SLACK_S)
                    extended += int(s2 - end > env.leave_grace_s + limit)
                    end, open_end, last = e2, o2, j
            stays.append((port, start, end, open_end))
            off_port += sum(1 for seg in segments[k + 1 : last + 1] if seg[2] != port)
            expected = next(other for other in by_port if other != port)
            previous_end = end
            k = last + 1
            while k < len(segments) and segments[k][0] <= end:
                off_port += 1
                k += 1
    patches: list[Patch] = []
    claimed = 0
    previous_exit = float("nan")
    for ordinal, (port, start, end, _open) in enumerate(stays):
        times = reward_times[port]
        inside: FloatArray = times[(times >= start) & (times <= end + tolerance)]
        claimed += inside.size
        travel_gap = ordinal > 0 and gap_within(previous_exit, start)
        env = by_port[port]
        patches.append(
            Patch(
                animal=who,
                session=which,
                port=port,
                ordinal=ordinal,
                entry_time_s=start,
                exit_time_s=end,
                reward_times_s=inside - start,
                travel_time_s=float("nan") if travel_gap else start - previous_exit,
                track_m=track,
                environment=env,
                environment_key=(track, env.key),
                gap_in_stay=gap_within(start, end),
            )
        )
        previous_exit = end
    pulses = int(sum(t.size for t in reward_times.values()))
    diagnostics = SessionDiagnostics(
        samples=int(seconds.size),
        sampling_hz=1.0 / step,
        leading_rows_dropped=log.leading_rows_dropped,
        data_gaps=len(data_gaps),
        largest_gap_s=max((b - a - step for a, b in log.gaps), default=0.0),
        pokes_by_port=tuple(
            sum(1 for seg in segments if seg[2] == env.port) for env in ports
        ),
        aborted_entries=aborted,
        off_port_pokes=off_port,
        grace_merges=merges,
        pump_extended_merges=extended,
        truncated_final_patch=bool(stays) and stays[-1][3],
        reward_pulses=pulses,
        reward_pulses_outside_patches=pulses - claimed,
        entry_tolerance_pokes=entry_tolerance,
        grace_tolerance_gaps=grace_tolerance,
    )
    duration = seconds.item(int(seconds.size) - 1)
    return SessionRecords(
        who,
        which,
        task,
        note,
        None,
        track,
        ports,
        tuple(patches),
        duration,
        diagnostics,
        mismatch,
    )


def apply_exclusions(
    sessions: Sequence[SessionRecords],
    rules: ExclusionRules | None = None,
    *,
    latency_s: Mapping[tuple[str, int], FloatArray] | None = None,
) -> ExclusionResult:
    """Apply the named exclusion rules in order; each removal is counted once.

    Order: skipped sessions, sessions whose configuration names another animal or
    session than their archive path, empty sessions, sessions with a reward pulse
    outside every detected patch (a rule of this module), the last patch, patches
    that overlap a gap of missing samples (a rule of this module, not the
    authors'), sessions with too few patches, long reward latencies (patch then
    session), residence outliers, and sessions that fall short after the filters.
    A residence outlier is a patch whose log10 reward-clock residence lies more than
    ``outlier_sd`` population standard deviations from the mean over all sessions
    of its animal and port environment. Outliers stay in the kept patches with
    ``residence_outlier`` set; they are counted under their reason, and the
    short-tail and long-tail counts are returned. The post-filter floor counts
    patches that are not outliers. ``latency_s`` maps a session to the per-patch largest latency
    between reward availability and delivery, aligned with the detected
    patches. Availability times are not in the log, so the rule runs only when
    the caller supplies them.
    """
    rules = ExclusionRules() if rules is None else rules
    totals = {reason: [0, 0] for reason in REASONS}
    outcomes: dict[tuple[str, int], SessionOutcome] = {}
    live: dict[tuple[str, int], list[Patch]] = {}
    detected: dict[tuple[str, int], int] = {}

    def drop_session(sid: tuple[str, int], reason: str, patches: int) -> None:
        totals[reason][0] += 1
        totals[reason][1] += patches
        outcomes[sid] = SessionOutcome(
            sid[0], sid[1], "excluded", reason, detected[sid], 0
        )
        _ = live.pop(sid, None)

    for rec in sessions:
        sid = (rec.animal, rec.session)
        if sid in detected:
            raise ForagingRecordError(f"duplicate session {sid}")
        detected[sid] = len(rec.patches)
        if rec.skip_reason is not None:
            totals[rec.skip_reason][0] += 1
            outcomes[sid] = SessionOutcome(
                sid[0], sid[1], "skipped", rec.skip_reason, 0, 0
            )
        elif rec.identity_note is not None:
            drop_session(sid, IDENTITY, len(rec.patches))
        elif not rec.patches:
            drop_session(sid, NO_PATCHES, 0)
        elif (
            rec.diagnostics is not None
            and rec.diagnostics.reward_pulses_outside_patches > 0
        ):
            drop_session(sid, REWARD_OUTSIDE, len(rec.patches))
        else:
            body = list(rec.patches)
            if rules.drop_last_patch:
                _ = body.pop()
                totals[LAST_PATCH][1] += 1
            live[sid] = body
    for sid in sorted(live):
        sound = [p for p in live[sid] if not p.gap_in_stay]
        totals[DATA_GAP][1] += len(live[sid]) - len(sound)
        live[sid] = sound
    for sid in sorted(live):
        if len(live[sid]) < rules.min_patches:
            drop_session(sid, TOO_FEW, len(live[sid]))
    evaluated = latency_s is not None
    if latency_s is not None:
        for sid in sorted(live):
            values = latency_s.get(sid)
            if values is None or values.size != detected[sid]:
                raise ForagingRecordError(f"latencies for {sid} do not match patches")
            flagged = [
                bool(values.item(p.ordinal) > rules.max_latency_s) for p in live[sid]
            ]
            if sum(flagged) > rules.max_latency_fraction * len(flagged):
                drop_session(sid, LATENCY_SESSION, len(flagged))
            else:
                totals[LATENCY_PATCH][1] += sum(flagged)
                live[sid] = [p for p, f in zip(live[sid], flagged) if not f]
    groups: dict[tuple[str, EnvironmentKey], list[Patch]] = {}
    for sid in sorted(live):
        for patch in live[sid]:
            groups.setdefault((patch.animal, patch.environment_key), []).append(patch)
    outlier_ids: set[tuple[str, int, int]] = set()
    short = long = 0
    for members in groups.values():
        logs = [math.log10(p.process_residence_s) for p in members]
        centre = math.fsum(logs) / len(logs)
        spread = math.sqrt(math.fsum((v - centre) ** 2 for v in logs) / len(logs))
        for patch, value in zip(members, logs):
            if spread > 0.0 and abs(value - centre) > rules.outlier_sd * spread:
                outlier_ids.add((patch.animal, patch.session, patch.ordinal))
                short += int(value < centre)
                long += int(value > centre)
    totals[OUTLIER][1] += short + long
    for sid in sorted(live):
        live[sid] = [
            replace(p, residence_outlier=(sid[0], sid[1], p.ordinal) in outlier_ids)
            for p in live[sid]
        ]
    for sid in sorted(live):
        sound_count = sum(1 for p in live[sid] if not p.residence_outlier)
        if sound_count < rules.min_patches_after_filters:
            drop_session(sid, TOO_FEW_AFTER, sound_count)
    for sid in sorted(live):
        outcomes[sid] = SessionOutcome(
            sid[0], sid[1], "kept", None, detected[sid], len(live[sid])
        )
    kept_patches = tuple(p for sid in sorted(live) for p in live[sid])
    return ExclusionResult(
        kept=kept_patches,
        outcomes=tuple(outcomes[sid] for sid in sorted(outcomes)),
        counts={r: ReasonCount(totals[r][0], totals[r][1]) for r in REASONS},
        latency_rule_evaluated=evaluated,
        outliers_short=short,
        outliers_long=long,
    )


@dataclass(frozen=True, eq=False)
class PatchTable:
    """Flat per-patch arrays with an offsets array for the reward times."""

    animal_code: IntArray
    session: IntArray
    port: IntArray
    ordinal: IntArray
    environment_id: IntArray
    track_m: IntArray
    entry_time_s: FloatArray
    exit_time_s: FloatArray
    entry_delay_s: FloatArray
    travel_time_s: FloatArray
    residence_outlier: BoolArray
    decay_tau_s: FloatArray
    initial_rate_per_s: FloatArray
    drip_volume_ul: FloatArray
    reward_volume_ul: FloatArray
    reward_offsets: IntArray
    reward_times_s: FloatArray
    animals: tuple[str, ...]
    environments: tuple[Mapping[str, object], ...]

    @property
    def size(self) -> int:
        """Number of patches."""
        return int(self.entry_time_s.size)

    @property
    def residence_time_s(self) -> FloatArray:
        """Poke onset to final unpoke, per patch."""
        result: FloatArray = self.exit_time_s - self.entry_time_s
        return result

    @property
    def process_residence_s(self) -> FloatArray:
        """Residence on the reward clock: poke onset plus entry delay to final unpoke."""
        result: FloatArray = self.exit_time_s - self.entry_time_s - self.entry_delay_s
        return result

    def rewards(self, index: int) -> FloatArray:
        """Reward times of one patch, seconds after poke onset."""
        lo = self.reward_offsets.item(index)
        hi = self.reward_offsets.item(index + 1)
        return self.reward_times_s[lo:hi]


_FLAT_COLUMNS: Final = ("reward_offsets", "reward_times_s")
_INT_COLUMNS: Final = (
    "animal_code",
    "session",
    "port",
    "ordinal",
    "environment_id",
    "track_m",
)
_BOOL_COLUMNS: Final = ("residence_outlier",)
_FLOAT_COLUMNS: Final = (
    "entry_time_s",
    "exit_time_s",
    "entry_delay_s",
    "travel_time_s",
    "decay_tau_s",
    "initial_rate_per_s",
    "drip_volume_ul",
    "reward_volume_ul",
)


def build_patch_table(patches: Sequence[Patch]) -> PatchTable:
    """Flatten patches, ordered by animal, session and ordinal, into a table."""
    ordered = sorted(patches, key=lambda p: (p.animal, p.session, p.ordinal))
    animals = tuple(sorted({p.animal for p in ordered}))
    keys = sorted({p.environment_key for p in ordered})
    legend: list[Mapping[str, object]] = [
        {
            "id": i,
            "track_m": key[0],
            "decay_tau_s": key[1][0],
            "initial_rate_per_s": key[1][1],
            "drip_volume_ul": key[1][2],
            "reward_volume_ul": key[1][3],
        }
        for i, key in enumerate(keys)
    ]
    counts = np.array([p.reward_times_s.size for p in ordered], dtype=np.int64)
    offsets: IntArray = np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(counts, dtype=np.int64))
    )

    def ints(values: Sequence[int]) -> IntArray:
        return np.array(values, dtype=np.int64)

    def floats(values: Sequence[float]) -> FloatArray:
        return np.array(values, dtype=np.float64)

    flat: FloatArray = (
        np.concatenate([p.reward_times_s for p in ordered])
        if ordered
        else np.zeros(0, dtype=np.float64)
    )
    return PatchTable(
        animal_code=ints([animals.index(p.animal) for p in ordered]),
        session=ints([p.session for p in ordered]),
        port=ints([p.port for p in ordered]),
        ordinal=ints([p.ordinal for p in ordered]),
        environment_id=ints([keys.index(p.environment_key) for p in ordered]),
        track_m=ints([p.track_m for p in ordered]),
        entry_time_s=floats([p.entry_time_s for p in ordered]),
        exit_time_s=floats([p.exit_time_s for p in ordered]),
        entry_delay_s=floats([p.environment.entry_delay_s for p in ordered]),
        travel_time_s=floats([p.travel_time_s for p in ordered]),
        residence_outlier=np.array(
            [p.residence_outlier for p in ordered], dtype=np.bool_
        ),
        decay_tau_s=floats([p.environment.decay_tau_s for p in ordered]),
        initial_rate_per_s=floats([p.environment.initial_rate_per_s for p in ordered]),
        drip_volume_ul=floats([p.environment.drip_volume_ul for p in ordered]),
        reward_volume_ul=floats([p.environment.reward_volume_ul for p in ordered]),
        reward_offsets=offsets,
        reward_times_s=flat,
        animals=animals,
        environments=tuple(legend),
    )


def _vectors(table: PatchTable) -> dict[str, GenericArray]:
    """Every stored array of the table, by column name."""
    return {
        "animal_code": table.animal_code,
        "session": table.session,
        "port": table.port,
        "ordinal": table.ordinal,
        "environment_id": table.environment_id,
        "track_m": table.track_m,
        "entry_time_s": table.entry_time_s,
        "exit_time_s": table.exit_time_s,
        "entry_delay_s": table.entry_delay_s,
        "travel_time_s": table.travel_time_s,
        "residence_outlier": table.residence_outlier,
        "decay_tau_s": table.decay_tau_s,
        "initial_rate_per_s": table.initial_rate_per_s,
        "drip_volume_ul": table.drip_volume_ul,
        "reward_volume_ul": table.reward_volume_ul,
        "reward_offsets": table.reward_offsets,
        "reward_times_s": table.reward_times_s,
    }


def _legend_bytes(table: PatchTable) -> bytes:
    legend = {
        "format_version": FORMAT_VERSION,
        "animals": list(table.animals),
        "environments": list(table.environments),
    }
    return json.dumps(legend, sort_keys=True, separators=(",", ":")).encode("utf-8")


def save_patch_table(table: PatchTable, path: Path) -> None:
    """Write the table as an uncompressed npz whose bytes depend only on its content."""
    arrays = _vectors(table)
    arrays["legend_json"] = np.frombuffer(_legend_bytes(table), dtype=np.uint8)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(
                buffer, np.ascontiguousarray(arrays[name]), version=(1, 0)
            )
            info = zipfile.ZipInfo(f"{name}.npy", date_time=ZIP_DATE)
            info.external_attr = 0o644 << 16
            archive.writestr(info, buffer.getvalue())


def _column(
    archive: zipfile.ZipFile, name: str
) -> np.ndarray[tuple[int, ...], np.dtype[np.generic]]:
    try:
        raw = archive.read(f"{name}.npy")
    except KeyError as error:
        raise ForagingRecordError(f"patch table lacks column {name}") from error
    loaded: np.ndarray[tuple[int, ...], np.dtype[np.generic]] = (
        np.lib.format.read_array(io.BytesIO(raw), allow_pickle=False)
    )
    return loaded


def _as_float(archive: zipfile.ZipFile, name: str) -> FloatArray:
    column = _column(archive, name)
    if column.dtype != np.float64 or column.ndim != 1:
        raise ForagingRecordError(f"column {name} must be a float64 vector")
    result: FloatArray = np.array(column, dtype=np.float64)
    result.flags.writeable = False
    return result


def _as_int(archive: zipfile.ZipFile, name: str) -> IntArray:
    column = _column(archive, name)
    if column.dtype != np.int64 or column.ndim != 1:
        raise ForagingRecordError(f"column {name} must be an int64 vector")
    result: IntArray = np.array(column, dtype=np.int64)
    result.flags.writeable = False
    return result


def _as_bool(archive: zipfile.ZipFile, name: str) -> BoolArray:
    column = _column(archive, name)
    if column.dtype != np.bool_ or column.ndim != 1:
        raise ForagingRecordError(f"column {name} must be a bool vector")
    result: BoolArray = np.array(column, dtype=np.bool_)
    result.flags.writeable = False
    return result


def load_patch_table(path: Path) -> PatchTable:
    """Load and validate a derived patch table."""
    with zipfile.ZipFile(path) as archive:
        ints = {name: _as_int(archive, name) for name in _INT_COLUMNS}
        floats = {name: _as_float(archive, name) for name in _FLOAT_COLUMNS}
        flags = {name: _as_bool(archive, name) for name in _BOOL_COLUMNS}
        offsets = _as_int(archive, "reward_offsets")
        rewards = _as_float(archive, "reward_times_s")
        legend_raw = _column(archive, "legend_json")
    legend = _mapping(
        cast(object, json.loads(bytes(legend_raw.astype(np.uint8)).decode("utf-8"))),
        "legend",
    )
    if legend.get("format_version") != FORMAT_VERSION:
        raise ForagingRecordError("unsupported patch-table format version")
    animals_raw = legend.get("animals")
    envs_raw = legend.get("environments")
    if not isinstance(animals_raw, list) or not isinstance(envs_raw, list):
        raise ForagingRecordError("legend must list animals and environments")
    animals = tuple(_text(a, "legend animal") for a in cast(list[object], animals_raw))
    environments = tuple(
        _mapping(e, "legend environment") for e in cast(list[object], envs_raw)
    )
    table = PatchTable(
        animal_code=ints["animal_code"],
        session=ints["session"],
        port=ints["port"],
        ordinal=ints["ordinal"],
        environment_id=ints["environment_id"],
        track_m=ints["track_m"],
        entry_time_s=floats["entry_time_s"],
        exit_time_s=floats["exit_time_s"],
        entry_delay_s=floats["entry_delay_s"],
        travel_time_s=floats["travel_time_s"],
        residence_outlier=flags["residence_outlier"],
        decay_tau_s=floats["decay_tau_s"],
        initial_rate_per_s=floats["initial_rate_per_s"],
        drip_volume_ul=floats["drip_volume_ul"],
        reward_volume_ul=floats["reward_volume_ul"],
        reward_offsets=offsets,
        reward_times_s=rewards,
        animals=animals,
        environments=environments,
    )
    validate_patch_table(table)
    return table


def validate_patch_table(table: PatchTable) -> None:
    """Check shapes, monotone times, offsets and legend consistency."""
    n = table.size
    for name, column in _vectors(table).items():
        if name not in _FLAT_COLUMNS and column.shape != (n,):
            raise ForagingRecordError(f"column {name} has the wrong length")
    offsets = table.reward_offsets
    if offsets.shape != (n + 1,) or (n + 1 > 0 and offsets.item(0) != 0):
        raise ForagingRecordError("reward offsets must start at zero with n + 1 rows")
    if (
        bool(np.any(np.diff(offsets) < 0))
        or offsets.item(n) != table.reward_times_s.size
    ):
        raise ForagingRecordError("reward offsets must be monotone and cover the times")
    if n == 0:
        return
    if bool(np.any(table.exit_time_s <= table.entry_time_s)):
        raise ForagingRecordError("every patch must exit after it enters")
    if bool(np.any(table.entry_time_s < 0.0)):
        raise ForagingRecordError("times are measured from the session start")
    if table.animal_code.min() < 0 or table.animal_code.max() >= len(table.animals):
        raise ForagingRecordError("animal code outside the legend")
    ids = [_integer(e.get("id"), "environment id") for e in table.environments]
    if ids != list(range(len(ids))):
        raise ForagingRecordError("environment ids must be consecutive from zero")
    if table.environment_id.min() < 0 or table.environment_id.max() >= len(ids):
        raise ForagingRecordError("environment id outside the legend")
    for i in range(n):
        if i > 0 and table.animal_code.item(i) < table.animal_code.item(i - 1):
            raise ForagingRecordError("rows must be ordered by animal")
        if (
            i > 0
            and table.animal_code.item(i) == table.animal_code.item(i - 1)
            and table.session.item(i) == table.session.item(i - 1)
            and (
                table.ordinal.item(i) <= table.ordinal.item(i - 1)
                or table.entry_time_s.item(i) < table.exit_time_s.item(i - 1)
            )
        ):
            raise ForagingRecordError(
                "patches within a session must be ordered in time"
            )
        row = table.environments[table.environment_id.item(i)]
        for key, column in (
            ("decay_tau_s", table.decay_tau_s),
            ("initial_rate_per_s", table.initial_rate_per_s),
            ("drip_volume_ul", table.drip_volume_ul),
            ("reward_volume_ul", table.reward_volume_ul),
        ):
            if _number(row.get(key), key) != column.item(i):
                raise ForagingRecordError(f"row {i} disagrees with legend on {key}")
        if _integer(row.get("track_m"), "track_m") != table.track_m.item(i):
            raise ForagingRecordError(f"row {i} disagrees with legend on track")
        rewards = table.rewards(i)
        if bool(np.any(np.diff(rewards) < 0.0)):
            raise ForagingRecordError(f"row {i} has unsorted reward times")
        if rewards.size and (
            rewards.item(0) < 0.0
            or rewards.item(-1)
            > table.exit_time_s.item(i) - table.entry_time_s.item(i) + 0.01
        ):
            raise ForagingRecordError(f"row {i} has rewards outside its patch")


def residence_quartiles(table: PatchTable) -> list[Mapping[str, object]]:
    """Patch count and reward-clock residence quartiles for each environment."""
    residence = table.process_residence_s
    summary: list[Mapping[str, object]] = []
    for env in table.environments:
        env_id = _integer(env.get("id"), "environment id")
        values: FloatArray = residence[table.environment_id == env_id]
        if values.size == 0:
            continue
        q1 = float(np.percentile(values, 25))
        median = float(np.percentile(values, 50))
        q3 = float(np.percentile(values, 75))
        summary.append(
            {
                "environment": env,
                "patches": int(values.size),
                "process_residence_s_q1": q1,
                "process_residence_s_median": median,
                "process_residence_s_q3": q3,
            }
        )
    return summary
