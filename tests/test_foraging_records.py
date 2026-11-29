"""Patch records from constructed raw-format sessions; no raw download needed."""

import dataclasses
import hashlib
import json
import math
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import yaml

from scripts.derive_webb_patches import main as derive_main
from synthesis import foraging_records as fr

FS = 500
NUMBERS = {
    "Lick1": 5,
    "Lick2": 6,
    "Poke1": 3,
    "Poke2": 4,
    "Reward1": 1,
    "Reward2": 2,
}
Spans = dict[int, list[tuple[float, float]]]

# Hand-built session: times in seconds, ports 1 and 2.
POKES: Spans = {
    1: [
        (1.0, 1.1),  # 0.1 s poke: entry aborted
        (5.0, 7.0),
        (7.2, 9.0),  # 0.2 s unpoke inside the 0.5 s grace: one patch 5.0-9.0
        (10.0, 12.0),  # port just left: ignored
        (25.0, 30.0),
        (50.0, 52.0),
    ],
    2: [
        (14.0, 16.0),
        (16.6, 20.0),  # 0.6 s unpoke exceeds the grace: patch ends at 16.0
        (35.0, 35.4),  # 0.4 s poke: entry aborted
        (38.0, 41.0),
    ],
}
REWARDS: dict[int, list[float]] = {1: [6.0, 8.5, 26.0, 27.0, 29.0], 2: [15.0]}


def _json_tree(path: Path) -> object:
    """Parsed JSON held as an untyped tree for checked traversal."""
    return cast(object, json.loads(path.read_text()))


def _at(tree: object, *keys: str | int) -> object:
    """Follow mapping keys and list indices, failing on any other shape."""
    for key in keys:
        if isinstance(key, int) and isinstance(tree, list):
            tree = cast(list[object], tree)[key]
        elif isinstance(key, str) and isinstance(tree, dict):
            tree = cast(dict[str, object], tree)[key]
        else:
            raise TypeError(f"Cannot follow {key!r}")
    return tree


def make_params(
    *,
    task: str = "Poisson Drip",
    note: str = "LinearTrack-1m",
    taus: tuple[float, float] = (3.0, 12.0),
    entry_ms: float = 500,
    grace_ms: float = 500,
    numbers: Mapping[str, int] = NUMBERS,
    reward_volume: float = 2.0,
    session: int = 7,
    pump_delay_ms: float = 100,
) -> dict[str, object]:
    states: dict[str, object] = {}
    for port in (1, 2):
        states[f"InPatch{port}-Waiting"] = {
            "Type": "Patch",
            "NextState": {
                f"InPatch{port}-Available": {
                    "ConditionType": "Reward",
                    "Priority": 1,
                    "Value": reward_volume,
                },
                f"InPatch{port}-Leaving": {
                    "ConditionType": "GPIO",
                    "Pin": numbers[f"Poke{port}"],
                    "Value": False,
                },
            },
            "Params": {
                "ModelType": "Poisson",
                "SwitchRate": 0.0,
                "ModelParams": {
                    "V0": 0.1,
                    "lambda0": 25.0,
                    "tau": taus[port - 1],
                },
            },
        }
        states[f"InPatch{port}-Entering"] = {
            "Type": "Base",
            "NextState": {
                f"InPatch{port}-Enter": {
                    "ConditionType": "ElapsedTime",
                    "Duration": entry_ms,
                },
                "Interpatch": {
                    "ConditionType": "GPIO",
                    "Pin": numbers[f"Poke{port}"],
                    "Value": False,
                },
            },
        }
        states[f"InPatch{port}-Leaving"] = {
            "Type": "Base",
            "NextState": {
                f"InPatch{port}-Waiting": {
                    "ConditionType": "GPIO",
                    "Pin": numbers[f"Poke{port}"],
                    "Value": True,
                },
                "Interpatch": {"ConditionType": "ElapsedTime", "Duration": grace_ms},
            },
        }
        states[f"InPatch{port}-Available"] = {
            "Type": "Base",
            "NextState": {
                f"InPatch{port}-Waiting": {
                    "ConditionType": "ElapsedTime",
                    "Duration": 10,
                },
                f"InPatch{port}-Reward": {
                    "ConditionType": "GPIO",
                    "Pin": numbers[f"Lick{port}"],
                    "Value": True,
                },
            },
        }
        states[f"InPatch{port}-Reward"] = {
            "Type": "Reward",
            "Params": {"DispensePin": f"Reward{port}", "PumpRunTime": 100},
        }
        for kind in ("PumpOnDelay", "PumpOffDelay"):
            states[f"InPatch{port}-{kind}"] = {
                "Type": "Delay",
                "Params": {"Duration": "Fixed", "Value": pump_delay_ms},
            }
    return {
        "GPIO": {
            label: {"Number": number, "Type": "INPUT"}
            for label, number in numbers.items()
        },
        "Info": {
            "MouseID": "W0001",
            "Note": note,
            "Session": session,
            "TaskType": task,
        },
        "StateMachine": {"States": states},
    }


def session_bytes(
    pokes: Spans = POKES,
    rewards: dict[int, list[float]] = REWARDS,
    numbers: Mapping[str, int] = NUMBERS,
    seconds: float = 60.0,
    stale_rows: int = 0,
    missing: Sequence[tuple[float, float]] = (),
) -> bytes:
    """A data file in the raw format.

    Two header lines, a placeholder row, optional stale start-up rows whose master
    time precedes a jump, then 500 Hz rows. ``missing`` lists (start, end) seconds
    whose samples are absent while master time keeps running.
    """
    word = np.zeros(int(seconds * FS), dtype=np.int64)
    for port, spans in pokes.items():
        for start, end in spans:
            word[round(start * FS) : round(end * FS)] |= 1 << (
                numbers[f"Poke{port}"] - 1
            )
    for port, pulses in rewards.items():
        for start in pulses:
            word[round(start * FS) : round(start * FS) + FS // 10] |= 1 << (
                numbers[f"Reward{port}"] - 1
            )
    stale = [f"{500_000 + 2 * i},0,0,0,0.0" for i in range(stale_rows)]
    rows = [
        f"{1_000_000 + 2 * i},{int(value)},0,0,{440000.0 + 0.002 * i:.6f}"
        for i, value in enumerate(word)
        if not any(a * FS <= i < b * FS for a, b in missing)
    ]
    head = "Experiment Data File.\n   Version 1.1\n0,3,0,0,0\r\n"
    return (head + "\r\n".join([*stale, *rows]) + "\r\n").encode("ascii")


def parsed(
    params: Mapping[str, object] | None = None, data: bytes | None = None
) -> fr.SessionRecords:
    return fr.parse_session(
        session_bytes() if data is None else data,
        make_params() if params is None else params,
    )


def test_patch_edges_grace_and_ignored_pokes() -> None:
    # Given a session with a short aborted poke, a 0.2 s unpoke, a 0.6 s unpoke,
    # a repoke at the port just left and a 0.4 s poke,
    # When it is parsed,
    r = parsed()
    # Then five patches have the hand-read entries and exits.
    stays = [(p.port, p.entry_time_s, p.exit_time_s) for p in r.patches]
    assert [s[0] for s in stays] == [1, 2, 1, 2, 1]
    assert [s[1] for s in stays] == pytest.approx([5.0, 14.0, 25.0, 38.0, 50.0])
    assert [s[2] for s in stays] == pytest.approx([9.0, 16.0, 30.0, 41.0, 52.0])
    assert [p.ordinal for p in r.patches] == [0, 1, 2, 3, 4]
    assert r.patches[0].residence_time_s == pytest.approx(4.0)
    assert r.patches[0].process_residence_s == pytest.approx(3.5)
    assert r.diagnostics is not None
    assert r.diagnostics.leading_rows_dropped == 1
    assert r.diagnostics.grace_merges == 1  # only the 0.2 s unpoke merges
    assert r.diagnostics.pump_extended_merges == 0
    assert r.diagnostics.aborted_entries == 2


def test_diagnostics_count_the_ignored_pokes() -> None:
    # Given the same session, When parsed, Then the leftover pokes are counted
    # as off-port: 10.0 (port left) and 16.6 (after the 0.6 s unpoke).
    d = parsed().diagnostics
    assert d is not None
    assert d.off_port_pokes == 2
    assert d.pokes_by_port == (6, 4)
    assert d.reward_pulses == 6
    assert d.reward_pulses_outside_patches == 0
    assert d.data_gaps == 0 and d.largest_gap_s == 0.0
    assert not d.truncated_final_patch


def test_reward_times_and_travel_are_relative_to_entry_and_previous_exit() -> None:
    # Given the hand-placed reward pulses, When parsed,
    r = parsed()
    # Then rewards are seconds after poke onset, and travel is exit to next onset.
    assert r.patches[0].reward_times_s == pytest.approx([1.0, 3.5])
    assert r.patches[1].reward_times_s == pytest.approx([1.0])
    assert r.patches[2].reward_times_s == pytest.approx([1.0, 2.0, 4.0])
    assert r.patches[3].reward_times_s.size == 0
    assert math.isnan(r.patches[0].travel_time_s)
    assert [p.travel_time_s for p in r.patches[1:]] == pytest.approx(
        [5.0, 9.0, 8.0, 9.0]
    )


def test_environment_parameters_are_per_port() -> None:
    # Given ports with different decay constants and a 1 m note,
    r = parsed(make_params(taus=(3.0, 12.0)))
    # Then each patch carries its own port's parameters.
    assert [p.environment.decay_tau_s for p in r.patches] == [3.0, 12.0, 3.0, 12.0, 3.0]
    assert r.patches[0].environment.initial_rate_per_s == 25.0
    assert r.patches[0].environment.drip_volume_ul == 0.1
    assert r.patches[0].environment.reward_volume_ul == 2.0
    assert r.track_m == 1
    assert parsed(make_params(note="LTrack-4m")).track_m == 4
    assert [p.environment_key for p in r.patches[:2]] == [
        (1, (3.0, 25.0, 0.1, 2.0)),
        (1, (12.0, 25.0, 0.1, 2.0)),
    ]
    assert r.patches[0].environment.pump_sequence_s == pytest.approx(0.2)
    assert r.patches[0].environment.check_interval_s == pytest.approx(0.01)


def test_gating_delays_come_from_the_state_machine() -> None:
    # Given a state machine with a 0.1 s leaving grace,
    r = parsed(make_params(grace_ms=100))
    # Then the 0.2 s unpoke ends the first patch at 7.0 and the repoke is ignored.
    assert r.patches[0].exit_time_s == pytest.approx(7.0)
    assert r.patches[0].environment.leave_grace_s == pytest.approx(0.1)
    # Given a 0.8 s entry delay, Then the delay is recorded and the residence on
    # the reward clock shrinks by that much.
    slow = parsed(make_params(entry_ms=800))
    assert slow.patches[0].environment.entry_delay_s == pytest.approx(0.8)
    assert slow.patches[0].process_residence_s == pytest.approx(4.0 - 0.8)


def test_bits_are_decoded_by_label_not_position() -> None:
    # Given the same behaviour logged under a different pin numbering,
    other = {
        "Lick1": 6,
        "Lick2": 5,
        "Poke1": 2,
        "Poke2": 1,
        "Reward1": 4,
        "Reward2": 3,
    }
    r = fr.parse_session(session_bytes(numbers=other), make_params(numbers=other))
    # Then the patches are the same.
    base = parsed()
    assert [p.entry_time_s for p in r.patches] == [p.entry_time_s for p in base.patches]
    assert [p.reward_times_s.tolist() for p in r.patches] == [
        p.reward_times_s.tolist() for p in base.patches
    ]


def test_inconsistent_state_machine_fails_loudly() -> None:
    # Given an Entering rule that watches a different pin than Poke1,
    params = make_params()
    states = params["StateMachine"]
    assert isinstance(states, dict)
    states["States"]["InPatch1-Entering"]["NextState"]["Interpatch"]["Pin"] = 9
    # Then parsing refuses.
    with pytest.raises(fr.ForagingRecordError, match="Entering pin"):
        _ = parsed(params)
    with pytest.raises(fr.ForagingRecordError, match="track length"):
        _ = fr.track_length_m("Training-AlternatingSites")


def test_log_without_increasing_time_fails() -> None:
    # Given a log whose master time repeats a sample,
    raw = session_bytes().replace(b"1002000,", b"1001998,", 1)
    # Then reading it raises instead of guessing.
    with pytest.raises(fr.ForagingRecordError, match="strictly increasing"):
        _ = parsed(data=raw)


def test_training_session_is_skipped_without_reading_data() -> None:
    # Given a training session,
    params = make_params(task="Training, Alternating Sites, Random Intervals")
    r = fr.parse_session(b"not a data file", params)
    # Then it carries no patches and a skip reason, and is counted by the rules.
    assert r.skip_reason == fr.NOT_POISSON_DRIP
    assert r.patches == ()
    result = fr.apply_exclusions([r])
    assert result.counts[fr.NOT_POISSON_DRIP] == fr.ReasonCount(1, 0)
    assert [o.status for o in result.outcomes] == ["skipped"]
    assert result.kept == ()


def test_yaml_text_round_trips_through_the_loader() -> None:
    # Given a configuration serialized as YAML,
    text = yaml.safe_dump(make_params())
    # Then loading it reproduces the same parse.
    loaded = fr.load_params(text)
    assert fr.task_type(loaded) == fr.POISSON_DRIP
    assert [p.exit_time_s for p in parsed(loaded).patches] == pytest.approx(
        [p.exit_time_s for p in parsed().patches]
    )


def patch(
    animal: str,
    session: int,
    ordinal: int,
    process_s: float,
    gap: bool = False,
) -> fr.Patch:
    env = fr.PortEnvironment(1, 2, 0, 3.0, 25.0, 0.1, 2.0, 0.0, 0.5, 0.5, 0.2, 0.01)
    entry = 100.0 * ordinal
    return fr.Patch(
        animal=animal,
        session=session,
        port=1,
        ordinal=ordinal,
        entry_time_s=entry,
        exit_time_s=entry + 0.5 + process_s,
        reward_times_s=np.array([1.0]),
        travel_time_s=float("nan") if ordinal == 0 else 5.0,
        track_m=1,
        environment=env,
        environment_key=(1, env.key),
        gap_in_stay=gap,
    )


def records(
    animal: str, session: int, count: int, odd: Mapping[int, float] | None = None
) -> fr.SessionRecords:
    odd = {} if odd is None else odd
    patches = tuple(patch(animal, session, i, odd.get(i, 8.0)) for i in range(count))
    return fr.SessionRecords(
        animal,
        session,
        "Poisson Drip",
        "LinearTrack-1m",
        None,
        1,
        (),
        patches,
        1.0,
        None,
    )


def flagged(count: int, slow: Sequence[int]) -> np.ndarray:
    latency = np.full(count, 0.1)
    latency[list(slow)] = 0.8
    return latency


def test_exclusions_are_counted_separately_in_order() -> None:
    # Given an outlier session, a short session, two latency sessions, a
    # training session and an empty Poisson session,
    empty = records("E", 1, 0)
    training = dataclasses.replace(
        records("T", 1, 0), skip_reason=fr.NOT_POISSON_DRIP, task_type="Training"
    )
    sessions = [
        records("A", 1, 25, {23: 80.0}),
        records("B", 1, 10),
        records("C", 1, 25),
        records("D", 1, 25),
        empty,
        training,
    ]
    latencies = {
        ("A", 1): flagged(25, []),
        ("C", 1): flagged(25, [3, 7]),
        ("D", 1): flagged(25, [1, 2, 3, 4, 5]),
    }
    # When the default rules are applied,
    result = fr.apply_exclusions(sessions, latency_s=latencies)
    counts = {k: (v.sessions, v.patches) for k, v in result.counts.items()}
    # Then each rule counts its own removals (hand tally: 85 detected =
    # 4 last + 9 short + 2 latency + 24 latency session + 46 kept, one of the
    # kept being a flagged outlier).
    assert counts == {
        fr.NOT_POISSON_DRIP: (1, 0),
        fr.IDENTITY: (0, 0),
        fr.NO_PATCHES: (1, 0),
        fr.REWARD_OUTSIDE: (0, 0),
        fr.LAST_PATCH: (0, 4),
        fr.DATA_GAP: (0, 0),
        fr.TOO_FEW: (1, 9),
        fr.LATENCY_PATCH: (0, 2),
        fr.LATENCY_SESSION: (1, 24),
        fr.OUTLIER: (0, 1),
        fr.TOO_FEW_AFTER: (0, 0),
    }
    assert len(result.kept) == 46
    assert result.latency_rule_evaluated
    assert (result.outliers_short, result.outliers_long) == (0, 1)
    kept_a = [p.ordinal for p in result.kept if p.animal == "A"]
    assert 24 not in kept_a and 23 in kept_a and len(kept_a) == 24
    marked = [p.ordinal for p in result.kept if p.residence_outlier]
    assert marked == [23]
    status = {(o.animal, o.session): o.status for o in result.outcomes}
    assert status[("D", 1)] == "excluded" and status[("C", 1)] == "kept"


def test_thresholds_are_arguments() -> None:
    # Given an outlier at z = sqrt(23), the 3 SD default removes it and 5 SD keeps it
    # (one value apart from 23 equal ones among 24 has z = sqrt(23) = 4.80).
    sessions = [records("A", 1, 25, {23: 80.0})]
    strict = fr.apply_exclusions(sessions)
    assert strict.counts[fr.OUTLIER].patches == 1
    assert sum(p.residence_outlier for p in strict.kept) == 1
    loose = fr.apply_exclusions(sessions, fr.ExclusionRules(outlier_sd=5.0))
    assert loose.counts[fr.OUTLIER].patches == 0 and len(loose.kept) == 24
    assert not any(p.residence_outlier for p in loose.kept)
    # A session of 10 patches passes with min_patches=9 (nine remain after the last
    # patch is dropped) and fails the post-filter floor of 10.
    short = [records("B", 1, 10)]
    assert len(fr.apply_exclusions(short, fr.ExclusionRules(min_patches=9)).kept) == 0
    rules = fr.ExclusionRules(min_patches=9, min_patches_after_filters=9)
    assert len(fr.apply_exclusions(short, rules).kept) == 9
    keep_last = fr.ExclusionRules(min_patches=10, drop_last_patch=False)
    assert len(fr.apply_exclusions(short, keep_last).kept) == 10


def test_latency_rule_is_not_evaluated_without_availability_times() -> None:
    # Given no latencies, Then the rule counts nothing and says it did not run.
    result = fr.apply_exclusions([records("A", 1, 25)])
    assert not result.latency_rule_evaluated
    assert result.counts[fr.LATENCY_PATCH] == fr.ReasonCount(0, 0)
    with pytest.raises(fr.ForagingRecordError, match="latencies"):
        _ = fr.apply_exclusions(
            [records("A", 1, 25)], latency_s={("A", 1): np.zeros(3)}
        )


def build_table() -> fr.PatchTable:
    r = parsed()
    other = dataclasses.replace(
        r,
        animal="W0002",
        patches=tuple(dataclasses.replace(p, animal="W0002") for p in r.patches),
    )
    return fr.build_patch_table([*other.patches, *r.patches])


def test_table_round_trip_is_exact_and_deterministic(tmp_path: Path) -> None:
    # Given a table built from constructed patches (supplied out of order),
    table = build_table()
    first, second = tmp_path / "a.npz", tmp_path / "b.npz"
    # When it is saved twice and loaded,
    fr.save_patch_table(table, first)
    fr.save_patch_table(table, second)
    loaded = fr.load_patch_table(first)
    # Then the files are byte-identical and the contents survive.
    assert first.read_bytes() == second.read_bytes()
    assert loaded.size == 10 and loaded.animals == ("W0001", "W0002")
    assert loaded.animal_code.tolist() == [0] * 5 + [1] * 5
    assert loaded.entry_time_s[:5] == pytest.approx([5.0, 14.0, 25.0, 38.0, 50.0])
    assert loaded.residence_time_s[:5] == pytest.approx([4.0, 2.0, 5.0, 3.0, 2.0])
    assert loaded.rewards(2).tolist() == pytest.approx([1.0, 2.0, 4.0])
    assert loaded.rewards(3).size == 0
    assert loaded.reward_offsets.tolist()[:6] == [0, 2, 3, 6, 6, 6]
    assert loaded.decay_tau_s[:2].tolist() == [3.0, 12.0]
    assert math.isnan(loaded.travel_time_s.item(0))
    assert loaded.residence_outlier.dtype == np.bool_
    assert not bool(loaded.residence_outlier.any())
    assert len(loaded.environments) == 2  # ports 1 and 2 differ in tau
    assert loaded.environment_id.tolist()[:5] == [0, 1, 0, 1, 0]
    assert loaded.process_residence_s[:5] == pytest.approx([3.5, 1.5, 4.5, 2.5, 1.5])
    summary = fr.residence_quartiles(loaded)
    # Port 1 (tau 3): reward-clock residences 1.5, 1.5, 3.5, 3.5, 4.5, 4.5 give
    # quartiles 2.0, 3.5 and 4.25 by linear interpolation. Port 2 (tau 12):
    # 1.5, 1.5, 2.5, 2.5 give 1.5, 2.0 and 2.5.
    port1, port2 = summary
    assert port1["patches"] == 6 and port2["patches"] == 4
    assert port1["process_residence_s_q1"] == pytest.approx(2.0)
    assert port1["process_residence_s_median"] == pytest.approx(3.5)
    assert port1["process_residence_s_q3"] == pytest.approx(4.25)
    assert port2["process_residence_s_q1"] == pytest.approx(1.5)
    assert port2["process_residence_s_median"] == pytest.approx(2.0)
    assert port2["process_residence_s_q3"] == pytest.approx(2.5)


def test_loader_rejects_inconsistent_tables(tmp_path: Path) -> None:
    table = build_table()
    bad_times = dataclasses.replace(table, exit_time_s=table.entry_time_s - 1.0)
    with pytest.raises(fr.ForagingRecordError, match="exit after"):
        fr.validate_patch_table(bad_times)
    bad_offsets = dataclasses.replace(
        table, reward_offsets=np.concatenate((table.reward_offsets[:-1], [99]))
    )
    with pytest.raises(fr.ForagingRecordError, match="monotone"):
        fr.validate_patch_table(bad_offsets)
    unordered = dataclasses.replace(table, entry_time_s=table.entry_time_s[::-1].copy())
    with pytest.raises(fr.ForagingRecordError):
        fr.validate_patch_table(unordered)
    wrong_env = dataclasses.replace(table, decay_tau_s=table.decay_tau_s + 1.0)
    with pytest.raises(fr.ForagingRecordError, match="legend"):
        fr.validate_patch_table(wrong_env)
    path = tmp_path / "bad.npz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("session.npy", b"")
    with pytest.raises(fr.ForagingRecordError, match="lacks column"):
        _ = fr.load_patch_table(path)


def write_archive(
    path: Path, sessions: Mapping[str, tuple[bytes, dict[str, object]]]
) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, (data, params) in sessions.items():
            archive.writestr(f"W0001/{name}/W0001_{name}_data.csv", data)
            archive.writestr(
                f"W0001/{name}/W0001_{name}_params.yaml", yaml.safe_dump(params)
            )


def test_derive_script_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WEBB_FORAGING_ROOT", raising=False)
    # Given a directory with one good archive, one truncated download and
    # sessions of both kinds,
    raw = tmp_path / "raw"
    raw.mkdir()
    write_archive(
        raw / "W0001.zip",
        {
            "sess1": (
                b"unused",
                make_params(task="Training, Alternating Sites", session=1),
            ),
            "sess2": (session_bytes(), make_params(session=2)),
        },
    )
    _ = (raw / "W0002.zip").write_bytes(b"PK partial download")
    out = tmp_path / "out"
    args = ["--raw", str(raw), "--output-dir", str(out)]
    # When the derivation runs with relaxed thresholds,
    relaxed = ["--min-patches", "3", "--min-patches-after-filters", "3"]
    assert derive_main([*args, *relaxed]) == 0
    # Then it refuses to overwrite without --force,
    assert derive_main([*args, *relaxed]) == 2
    first = (out / "webb2025_patches.npz").read_bytes()
    assert derive_main([*args, *relaxed, "--force"]) == 0
    assert (out / "webb2025_patches.npz").read_bytes() == first
    # and the table keeps the four patches before the last, from the good session.
    table = fr.load_patch_table(out / "webb2025_patches.npz")
    assert table.size == 4
    assert table.entry_time_s.tolist() == pytest.approx([5.0, 14.0, 25.0, 38.0])
    # and the provenance records checksums, counts and the unreadable archive.
    prov = _json_tree(out / "webb2025_provenance.json")
    good = _at(prov, "archives", 0)
    assert _at(good, "md5") == hashlib.md5((raw / "W0001.zip").read_bytes()).hexdigest()
    assert _at(good, "size_bytes") == (raw / "W0001.zip").stat().st_size
    assert str(_at(prov, "archives", 1, "status")).startswith("unreadable")
    assert _at(prov, "record_doi") == "10.5281/zenodo.15104572"
    assert _at(prov, "license") == "CC BY 4.0"
    assert _at(prov, "exclusions", "not_poisson_drip", "sessions") == 1
    assert _at(prov, "exclusions", "last_patch_of_session", "patches") == 1
    assert _at(prov, "patches_detected") == 5 and _at(prov, "patches_kept") == 4
    assert _at(prov, "rules", "min_patches") == 3
    assert _at(prov, "residence_outlier_tails") == {"short": 0, "long": 0}
    assert _at(prov, "authors_comparison", "first_session") == 26
    assert _at(prov, "authors_comparison", "table_patches") == 4
    assert _at(prov, "authors_comparison", "from_first_session", "sessions") == 0
    assert _at(prov, "authors_comparison", "published", 0, "patches") == 17877
    assert _at(prov, "authors_comparison", "published", 1, "sessions") == 300
    assert _at(prov, "tolerance_samples_effect", "entry_pokes_in_tolerance_strip") == 0
    source = Path(fr.__file__).read_bytes()
    assert _at(prov, "parser_sha256") == hashlib.sha256(source).hexdigest()
    assert _at(prov, "table_sha256") == hashlib.sha256(first).hexdigest()
    assert "CC BY 4.0" in (out / "README.md").read_text()
    assert derive_main(["--output-dir", str(out), "--force"]) == 2


PUMP_POKES: Spans = {1: [(20.0, 25.0), (25.55, 28.0)]}


def single_port_patches(rewards: dict[int, list[float]]) -> fr.SessionRecords:
    return fr.parse_session(session_bytes(PUMP_POKES, rewards), make_params())


def test_unpoke_inside_a_pump_sequence_starts_the_grace_late() -> None:
    # Given an unpoke at 25.0 s, 0.1 s after a pump onset at 24.9 s, and a repoke
    # at 25.55 s: 0.55 s after the unpoke, so past the 0.5 s grace, but only
    # 0.45 s after the sequence ends (24.9 + 0.1 + 0.1 = 25.1 s),
    r = single_port_patches({1: [24.9, 26.5]})
    # Then the stay continues to 28.0 and holds both pulses.
    assert len(r.patches) == 1
    assert r.patches[0].entry_time_s == pytest.approx(20.0)
    assert r.patches[0].exit_time_s == pytest.approx(28.0)
    assert r.patches[0].reward_times_s == pytest.approx([4.9, 6.5])
    assert r.diagnostics is not None
    assert r.diagnostics.pump_extended_merges == 1
    assert r.diagnostics.reward_pulses_outside_patches == 0


def test_without_a_pump_sequence_the_same_gap_ends_the_patch() -> None:
    # Given the same pokes with no pump pulse at the unpoke (the pulse is at
    # 24.0 s, a full 1.0 s earlier, and the sequence has ended),
    r = single_port_patches({1: [24.0, 26.5]})
    # Then the patch ends at 25.0 s and the later pulse is outside every patch.
    assert len(r.patches) == 1
    assert r.patches[0].entry_time_s == pytest.approx(20.0)
    assert r.patches[0].exit_time_s == pytest.approx(25.0)
    assert r.patches[0].reward_times_s == pytest.approx([4.0])
    assert r.diagnostics is not None
    assert r.diagnostics.reward_pulses_outside_patches == 1
    assert r.diagnostics.pump_extended_merges == 0


def test_pump_delays_are_read_from_the_state_machine() -> None:
    # Given a configuration with no pump delays, the pulse at 24.9 s does not
    # delay the grace, so the patch ends at 25.0 s.
    data = session_bytes(PUMP_POKES, {1: [24.9, 26.5]})
    r = fr.parse_session(data, make_params(pump_delay_ms=0))
    assert r.patches[0].exit_time_s == pytest.approx(25.0)


def test_start_up_rows_and_missing_samples_are_distinguished() -> None:
    # Given five stale rows after the placeholder, whose master time precedes a
    # jump of 500 s to the real stream,
    base = parsed()
    r = parsed(data=session_bytes(stale_rows=5))
    # Then the six leading rows are dropped, no data gap is reported and the
    # patch times equal those of the clean file.
    assert r.diagnostics is not None
    assert r.diagnostics.leading_rows_dropped == 6
    assert r.diagnostics.data_gaps == 0
    assert [p.entry_time_s for p in r.patches] == pytest.approx(
        [p.entry_time_s for p in base.patches]
    )


def test_a_gap_inside_a_stay_marks_it_and_it_is_excluded_by_name() -> None:
    # Given 1.0 s of missing samples inside the stay at 25-30 s (reward pulses at
    # 26.0 and 27.0 s are lost with them),
    r = parsed(data=session_bytes(missing=[(26.2, 27.2)]))
    # Then only that stay is marked, master time keeps running through the gap,
    # and the data-gap rule removes exactly it from the remaining patches.
    assert [p.gap_in_stay for p in r.patches] == [False, False, True, False, False]
    assert r.patches[2].exit_time_s == pytest.approx(30.0)
    assert r.diagnostics is not None
    assert r.diagnostics.data_gaps == 1
    assert r.diagnostics.largest_gap_s == pytest.approx(1.0, abs=0.01)
    rules = fr.ExclusionRules(min_patches=1, min_patches_after_filters=1)
    result = fr.apply_exclusions([r], rules)
    assert result.counts[fr.DATA_GAP] == fr.ReasonCount(0, 1)
    assert [p.ordinal for p in result.kept] == [0, 1, 3]
    # A gap shorter than the threshold is ignored.
    short = fr.parse_session(
        session_bytes(missing=[(26.2, 26.25)]), make_params(), max_gap_s=0.1
    )
    assert not any(p.gap_in_stay for p in short.patches)
    assert short.diagnostics is not None and short.diagnostics.data_gaps == 0


def test_a_gap_between_stays_resets_the_awaited_port_and_the_travel_time() -> None:
    # Given two stays at the same port, 5-9 s and 30-32 s, with 10 s of missing
    # samples between them,
    pokes: Spans = {1: [(5.0, 9.0), (30.0, 32.0)]}
    with_gap = fr.parse_session(
        session_bytes(pokes, {}, missing=[(15.0, 25.0)]), make_params()
    )
    without = fr.parse_session(session_bytes(pokes, {}), make_params())
    # Then without a gap the second poke is ignored (the other port is awaited),
    # and with a gap it opens a new stay whose travel time is unknown.
    assert len(without.patches) == 1
    assert [p.entry_time_s for p in with_gap.patches] == pytest.approx([5.0, 30.0])
    assert math.isnan(with_gap.patches[1].travel_time_s)
    assert not with_gap.patches[1].gap_in_stay


def test_archive_identity_overrides_info_and_mismatch_is_loud() -> None:
    # Given a training session whose Info names another animal,
    training = make_params(task="Training, Alternating Sites")
    skipped = fr.parse_session(b"", training, animal="W0009", session=3)
    # Then the path identity is used and the difference is noted,
    assert (skipped.animal, skipped.session) == ("W0009", 3)
    assert skipped.identity_note is not None and "W0001" in skipped.identity_note
    # and a Poisson-drip session with a mismatch is removed under its own name.
    clash = fr.parse_session(session_bytes(), make_params(), animal="W0009", session=3)
    assert clash.identity_note is not None and len(clash.patches) == 5
    outcome = fr.apply_exclusions([clash])
    assert outcome.counts[fr.IDENTITY] == fr.ReasonCount(1, 5)
    assert outcome.kept == ()
    # Duplicate sessions are refused by the exclusion rules.
    with pytest.raises(fr.ForagingRecordError, match="duplicate"):
        _ = fr.apply_exclusions([records("A", 1, 25), records("A", 1, 25)])


def test_data_gap_patches_are_counted_before_the_session_floor() -> None:
    # Given a session of 25 patches, two with gaps, and a floor of 23 patches,
    patches = tuple(patch("A", 1, i, 8.0, gap=i in (3, 5)) for i in range(25))
    rec = dataclasses.replace(records("A", 1, 0), patches=patches)
    # Then the last patch (1) and the gap patches (2) go first, leaving 22 < 23.
    result = fr.apply_exclusions([rec], fr.ExclusionRules(min_patches=23))
    assert result.counts[fr.LAST_PATCH].patches == 1
    assert result.counts[fr.DATA_GAP].patches == 2
    assert result.counts[fr.TOO_FEW] == fr.ReasonCount(1, 22)
    assert result.kept == ()


def test_start_up_reward_glitch_and_boundary_gaps_are_handled() -> None:
    # Given a reward pulse in the first 40 ms of the file, before any poke, and an
    # unpoke-repoke gap of exactly the grace plus two samples (0.504 s),
    pokes: Spans = {1: [(5.0, 9.0), (9.504, 12.0)]}
    r = fr.parse_session(session_bytes(pokes, {1: [0.002, 6.0]}), make_params())
    # Then the glitch is not a reward, and the boundary gap merges the stays.
    assert [(p.entry_time_s, p.exit_time_s) for p in r.patches] == [(5.0, 12.0)]
    assert r.patches[0].reward_times_s.tolist() == pytest.approx([1.0])
    assert r.diagnostics is not None
    assert r.diagnostics.reward_pulses == 1


def test_residence_outliers_are_flagged_kept_and_split_by_tail() -> None:
    # Given 24 patches of 8 s with one 80 s and one 0.8 s residence in the same
    # animal and environment, spread over two sessions,
    odd = {3: 80.0, 4: 0.8}
    sessions = [records("A", 1, 13, odd), records("A", 2, 25)]
    # When the rules apply,
    result = fr.apply_exclusions(
        sessions, fr.ExclusionRules(min_patches=5, outlier_sd=2.0)
    )
    # Then both are flagged, both stay in the table, and the tails are counted
    # against the pooled mean, which lies between the typical and the long value.
    assert result.counts[fr.OUTLIER] == fr.ReasonCount(0, 2)
    assert (result.outliers_short, result.outliers_long) == (1, 1)
    marked = sorted(
        p.ordinal for p in result.kept if p.session == 1 and p.residence_outlier
    )
    assert marked == [3, 4]
    assert len([p for p in result.kept if p.session == 1]) == 12
    table = fr.build_patch_table(result.kept)
    assert int(table.residence_outlier.sum()) == 2
    # and the post-filter floor counts only patches that are not outliers.
    floor = fr.ExclusionRules(
        min_patches=5, outlier_sd=2.0, min_patches_after_filters=11
    )
    again = fr.apply_exclusions(sessions, floor)
    assert again.counts[fr.TOO_FEW_AFTER] == fr.ReasonCount(1, 10)


def test_a_poke_that_straddles_a_gap_becomes_a_gapped_stay() -> None:
    # Given a stay at port 1 (5-9 s), then a poke at port 1 from 14 s to 22 s
    # that begins before 2.0 s of missing samples (16-18 s) and ends after them,
    pokes: Spans = {1: [(5.0, 9.0), (14.0, 22.0)], 2: [(30.0, 32.0)]}
    r = fr.parse_session(
        session_bytes(pokes, {}, missing=[(16.0, 18.0)]), make_params()
    )
    # Then the awaited port resets because the whole segment overlaps the gap:
    # the poke is a stay marked as gapped, not an ignored poke at the port left.
    assert [p.port for p in r.patches] == [1, 1, 2]
    assert [p.entry_time_s for p in r.patches] == pytest.approx([5.0, 14.0, 30.0])
    assert [p.gap_in_stay for p in r.patches] == [False, True, False]
    assert r.patches[1].exit_time_s == pytest.approx(22.0)
    assert r.diagnostics is not None and r.diagnostics.off_port_pokes == 0
    # and the data-gap rule removes exactly that stay.
    rules = fr.ExclusionRules(min_patches=1, min_patches_after_filters=1)
    kept = fr.apply_exclusions([r], rules)
    assert kept.counts[fr.DATA_GAP] == fr.ReasonCount(0, 1)
    assert [p.ordinal for p in kept.kept] == [0]


def test_a_session_with_a_reward_outside_every_patch_is_excluded_by_name() -> None:
    # Given the session in which a pump pulse falls outside every stay,
    r = single_port_patches({1: [24.0, 26.5]})
    assert r.diagnostics is not None
    assert r.diagnostics.reward_pulses_outside_patches == 1
    clean = parsed()
    rules = fr.ExclusionRules(min_patches=1, min_patches_after_filters=1)
    # When the rules apply to it and to a session without stray pulses,
    result = fr.apply_exclusions([r, dataclasses.replace(clean, animal="W0002")], rules)
    # Then only the stray session goes, with all its detected patches.
    assert result.counts[fr.REWARD_OUTSIDE] == fr.ReasonCount(1, 1)
    status = {(o.animal, o.session): o.reason for o in result.outcomes}
    assert status[(r.animal, r.session)] == fr.REWARD_OUTSIDE
    assert status[("W0002", clean.session)] is None


def test_tolerance_strip_decisions_are_counted() -> None:
    # Given a 0.502 s poke (aborted only by the two-sample tolerance) and a
    # 0.504 s unpoke gap (merged only by it),
    pokes: Spans = {1: [(2.0, 2.502), (5.0, 9.0), (9.504, 12.0)]}
    r = fr.parse_session(session_bytes(pokes, {}), make_params())
    # Then both decisions are counted, and the merge still happens.
    assert r.diagnostics is not None
    assert r.diagnostics.entry_tolerance_pokes == 1
    assert r.diagnostics.grace_tolerance_gaps == 1
    assert [(p.entry_time_s, p.exit_time_s) for p in r.patches] == [(5.0, 12.0)]
    # A 0.2 s gap is a merge outside the strip and is not counted.
    plain = fr.parse_session(
        session_bytes({1: [(5.0, 9.0), (9.2, 12.0)]}, {}), make_params()
    )
    assert plain.diagnostics is not None
    assert plain.diagnostics.grace_tolerance_gaps == 0
