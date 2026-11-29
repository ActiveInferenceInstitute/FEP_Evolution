"""Crossed contact-by-precision design: shared streams, reproduction, contrasts."""

import json
from pathlib import Path

import numpy as np
import pytest

from synthesis.probability import FloatArray, ProbabilityError
from synthesis.synaptic_config import SynapticConfig
from synthesis.synaptic_crossed import (
    ARMS,
    EFFECTS,
    crossed_effects,
    crossed_values,
    run_synaptic_crossed,
    save_synaptic_crossed,
    true_phase,
)
from synthesis.synaptic_study import filter_sequence, run_synaptic_study

CONFIG = SynapticConfig(cycles=4, time_samples=12, waves=1, replicates=3)


def test_true_phase_is_the_pool_nearest_the_wave_position() -> None:
    # Given
    config = SynapticConfig(cycles=2, time_samples=20, waves=2, replicates=2)
    # When
    truth = true_phase(config)
    # Then
    angles = 2 * np.pi * np.arange(5) / 5
    for step, pool in enumerate(truth):
        position = 2 * np.pi * 2 * step / 20
        gap = np.abs((position - angles + np.pi) % (2 * np.pi) - np.pi)
        assert gap[int(pool)] <= gap.min() + 1e-12
    np.testing.assert_array_equal(
        truth, [0, 1, 1, 2, 2, 3, 3, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 0]
    )


def test_crossed_effects_are_the_stated_contrasts() -> None:
    # Given: arms ordered fixed/fixed, fixed/adapted, moved/fixed, moved/adapted
    scores: FloatArray = np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 11.0], [13.0, 17.0]])
    # When
    effects = crossed_effects(scores)
    # Then: hand calculations per replicate
    np.testing.assert_allclose(effects[0], [8.0, 10.5])
    np.testing.assert_allclose(effects[1], [4.0, 4.5])
    np.testing.assert_allclose(effects[2], [4.0, 3.0])
    with pytest.raises(ProbabilityError):
        crossed_effects(scores[:3])


def test_arms_share_streams_and_fixed_contacts_never_move() -> None:
    # Given / When
    result = run_synaptic_crossed(CONFIG)
    a = result.arrays
    # Then: all arms start from one contact layout
    for arm in range(1, 4):
        np.testing.assert_array_equal(
            a["assignments"][arm, :, 0], a["assignments"][0, :, 0]
        )
    # Same contacts and noise at cycle zero give identical training and held-out
    # scores whenever precision handling is the same.
    for metric in ("training_logscore", "heldout_logscore", "target_logscore"):
        np.testing.assert_array_equal(a[metric][0, :, 0], a[metric][2, :, 0])
        np.testing.assert_array_equal(a[metric][1, :, 0], a[metric][3, :, 0])
    np.testing.assert_array_equal(
        a["training_logscore"][0, :, 0], a["training_logscore"][1, :, 0]
    )
    assert np.any(a["heldout_logscore"][0, :, 0] != a["heldout_logscore"][1, :, 0])
    # Fixed arms never relocate; relocated arms follow the one shared proposal draw.
    for arm in (0, 1):
        assert np.count_nonzero(a["relocation_mask"][arm]) == 0
        np.testing.assert_array_equal(
            a["assignments"][arm], np.repeat(a["assignments"][arm, :, :1], 4, axis=1)
        )
    for arm in (2, 3):
        for cycle in range(3):
            predicted = np.where(
                a["relocation_mask"][arm, :, cycle].astype(bool),
                a["relocation_proposals"][:, cycle],
                a["assignments"][arm, :, cycle],
            )
            np.testing.assert_array_equal(
                a["assignments"][arm, :, cycle + 1], predicted
            )
        assert np.count_nonzero(a["relocation_mask"][arm, :, -1]) == 0
    # Fixed precision stays at the prior mean in every cycle.
    np.testing.assert_allclose(
        a["log_precision"][[0, 2]], np.log(CONFIG.gamma_shape / CONFIG.gamma_rate)
    )
    assert np.all(a["target_logscore"] <= 0)


def test_crossed_arms_reproduce_the_paired_study_arms() -> None:
    # Given
    paired = run_synaptic_study(CONFIG)
    # When
    crossed = run_synaptic_crossed(CONFIG)
    # Then: fixed contacts with adapted precision is the paired fixed arm, and
    # relocated contacts with adapted precision is the paired adaptive arm.
    for crossed_arm, paired_arm in ((1, 1), (3, 0)):
        for name in (
            "assignments",
            "log_precision",
            "training_logscore",
            "heldout_logscore",
            "relocation_mask",
        ):
            np.testing.assert_array_equal(
                crossed.arrays[name][crossed_arm], paired.arrays[name][paired_arm]
            )
    np.testing.assert_array_equal(
        crossed.arrays["relocation_proposals"], paired.arrays["relocation_proposals"]
    )


def test_summary_effects_match_recomputed_contrasts_and_serialize(
    tmp_path: Path,
) -> None:
    # Given
    result = run_synaptic_crossed(CONFIG)
    # When / Then
    for score, array in (
        ("heldout", "heldout_logscore"),
        ("target", "target_logscore"),
    ):
        end = result.arrays[array][:, :, -1]
        expected = {
            "contacts": 0.5 * (end[2] + end[3] - end[0] - end[1]),
            "precision": 0.5 * (end[1] + end[3] - end[0] - end[2]),
            "interaction": (end[3] - end[2]) - (end[1] - end[0]),
        }
        block = result.summary[score]
        assert isinstance(block, dict)
        effects = block["effects"]
        assert isinstance(effects, dict)
        for name in EFFECTS:
            entry = effects[name]
            assert isinstance(entry, dict)
            assert entry["mean"] == pytest.approx(expected[name].mean())
            assert entry["se"] == pytest.approx(
                expected[name].std(ddof=1) / np.sqrt(CONFIG.replicates)
            )
            assert entry["per_replicate"] == pytest.approx(expected[name].tolist())
    save_synaptic_crossed(result, tmp_path)
    loaded = json.loads((tmp_path / "synaptic-crossed.json").read_text())
    assert loaded["arms"] == list(ARMS)
    with np.load(tmp_path / "synaptic-crossed.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(
            stored["target_logscore"], result.arrays["target_logscore"]
        )


def test_registry_values_render_table_and_tokens() -> None:
    # The registry needs a run whose contrasts support the stated reading, and the
    # module CONFIG does not: its three replicates of twelve samples leave the
    # common-target contacts effect within noise, which is exactly what the refusal
    # test below relies on. This design uses fifteen samples per sequence, whose
    # signs hold. The committed configured run, which carries the reading into the
    # manuscript, is covered by
    # test_registry_carries_the_generated_reading_for_the_configured_run in
    # test_synaptic_replay.py.
    # Given: a design whose contrasts support the stated reading
    result = run_synaptic_crossed(
        SynapticConfig(cycles=2, time_samples=15, replicates=2)
    )
    # When
    values = {value.key: value.rendered for value in crossed_values(result)}
    # Then
    assert values["crossed.reading"].endswith("losses on the common target")
    end = result.arrays["target_logscore"][:, :, -1]
    contact = 0.5 * (end[2] + end[3] - end[0] - end[1])
    assert values["crossed.target.effect.contacts.mean"] == f"{contact.mean():.5g}"
    table = values["crossed.table"].splitlines()
    assert len(table) == 2 + len(ARMS) + len(EFFECTS)
    assert table[0].count("|") == table[1].count("|") == table[2].count("|")
    assert "interaction" in table[-1]


def test_registry_refuses_a_reading_the_run_does_not_support() -> None:
    # Given: three short replicates whose common-target contacts effect is noise
    result = run_synaptic_crossed(CONFIG)
    # Then: the generated sentence cannot be emitted
    with pytest.raises(ProbabilityError, match="contacts contrast"):
        _ = crossed_values(result)


def test_true_phase_is_decoded_by_a_correctly_wired_filter() -> None:
    # Given: ordered contacts, the layout the recognition model expects
    config = SynapticConfig(cycles=2, time_samples=60, waves=2, replicates=2)
    pools = 5
    angles = 2 * np.pi * np.arange(pools) / pools
    contacts = np.repeat(np.arange(pools), 4)
    steps = np.arange(config.time_samples)
    wave = 2 * np.pi * config.waves * steps[:, None] / config.time_samples
    activity = np.exp(2.0 * (np.cos(wave - angles) - 1))
    noise = np.random.default_rng(3).normal(0, 0.25, (60, 20))
    means = np.exp(2.0 * (np.cos(angles[:, None] - angles) - 1))[:, contacts]
    advance = config.waves * pools / config.time_samples
    kernel = (1 - advance) * np.eye(pools) + advance * np.roll(np.eye(pools), 1, 0)
    # When
    beliefs = filter_sequence(
        activity[:, contacts] + noise,
        means,
        np.full(20, 16.0),
        kernel,
        np.full(pools, 0.2),
    ).beliefs
    truth = true_phase(config).astype(int)
    # Then: the posterior concentrates on the nearest-pool phase
    assert np.mean(np.argmax(beliefs, axis=1) == truth) > 0.9
    assert np.mean(np.log(beliefs[steps, truth])) > -1.0
