"""Independent path oracle and real GNN synaptic-study execution."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from synthesis.gnn_runtime import reset_session, runtime_receipt
from synthesis.probability import ProbabilityError
from synthesis.synaptic_config import SynapticConfig, load_synaptic_config
from synthesis.synaptic_study import (
    cyclic_alignment,
    filter_sequence,
    run_synaptic_study,
)


def test_short_gaussian_hmm_matches_full_path_enumeration() -> None:
    # Given
    reset_session()
    y = np.array([[0.1], [1.2], [-0.3]])
    means = np.array([[0.0], [1.0]])
    precision = np.array([2.0])
    transition = np.array([[0.8, 0.3], [0.2, 0.7]])
    prior = np.array([0.4, 0.6])
    expected = []
    evidence = 0.0
    for length in range(1, 4):
        terminal = np.zeros(2)
        for path in product(range(2), repeat=length):
            weight = prior[path[0]]
            for t, state in enumerate(path):
                if t:
                    weight *= transition[state, path[t - 1]]
                weight *= np.sqrt(2 / (2 * np.pi)) * np.exp(
                    -((y[t, 0] - means[state, 0]) ** 2)
                )
            terminal[path[-1]] += weight
        evidence = terminal.sum()
        expected.append(terminal / evidence)
    # When
    result = filter_sequence(y, means, precision, transition, prior)
    # Then
    np.testing.assert_allclose(result.beliefs, expected, rtol=1e-12)
    assert result.logscore == pytest.approx(np.log(evidence), abs=1e-12)
    assert runtime_receipt().models[0].posterior_calls == 3
    reversed_result = filter_sequence(y[::-1], means, precision, transition, prior)
    assert abs(reversed_result.logscore - result.logscore) > 0.01


def test_paired_study_is_seed_deterministic_and_fixed_contacts_do_not_move() -> None:
    # Given
    config = SynapticConfig(cycles=3, time_samples=12, waves=1, replicates=2)
    # When
    first, second = run_synaptic_study(config), run_synaptic_study(config)
    # Then
    assert first.summary == second.summary
    for name, values in first.arrays.items():
        np.testing.assert_array_equal(values, second.arrays[name])
        assert not values.flags.writeable
    assignments = first.arrays["assignments"]
    assert assignments.shape == (2, 2, 3, 20)
    np.testing.assert_array_equal(assignments[0, :, 0], assignments[1, :, 0])
    np.testing.assert_array_equal(
        assignments[1], np.repeat(assignments[1, :, :1], 3, axis=1)
    )
    assert np.count_nonzero(first.arrays["relocated_counts"][1]) == 0
    for metric in ("training_logscore", "heldout_logscore"):
        np.testing.assert_array_equal(
            first.arrays[metric][0, :, 0], first.arrays[metric][1, :, 0]
        )
    for cycle in range(2):
        predicted = np.where(
            first.arrays["relocation_mask"][0, :, cycle].astype(bool),
            first.arrays["relocation_proposals"][:, cycle],
            assignments[0, :, cycle],
        )
        np.testing.assert_array_equal(assignments[0, :, cycle + 1], predicted)
    assert first.arrays["first_beliefs"].shape == (12, 5)
    assert first.arrays["final_observations"].shape == (12, 20)
    difference = (
        first.arrays["heldout_logscore"][0, :, -1]
        - first.arrays["heldout_logscore"][1, :, -1]
    )
    assert first.summary["paired_endpoint_effect"] == pytest.approx(difference.mean())
    assert first.summary["paired_endpoint_mcse"] == pytest.approx(
        difference.std(ddof=1) / np.sqrt(2)
    )
    json.dumps(first.summary, allow_nan=False)


def test_cyclic_alignment_is_invariant_to_global_rotation() -> None:
    # Given
    expected = np.repeat(np.arange(5, dtype=float), 4)
    assignments = expected.copy()
    assignments[0] = 3
    # When
    scores = [
        cyclic_alignment((assignments + shift) % 5, expected) for shift in range(5)
    ]
    # Then
    np.testing.assert_allclose(scores, [0.95] * 5)
    assert cyclic_alignment((expected + 2) % 5, expected) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"replicates": 1},
        {"pools": 4},
        {"time_samples": 10},
        {"observation_sd": 0.0},
        {"seed": True},
        {"unknown": 1},
        {"screening_low_precision": 9.0, "screening_high_precision": 8.0},
        {"gamma_rate": float("nan")},
    ],
)
def test_invalid_configuration_is_rejected(change) -> None:
    # Given / When / Then
    with pytest.raises((ValidationError, ProbabilityError)):
        SynapticConfig(**change)


def test_default_configuration_is_explicit_on_disk() -> None:
    # Given / When
    config = load_synaptic_config(
        Path(__file__).resolve().parents[1] / "config/synaptic.json"
    )
    # Then
    assert (config.cycles, config.time_samples, config.waves, config.replicates) == (
        64,
        120,
        2,
        4,
    )


@pytest.mark.parametrize(
    "bad_precision", [np.array([0.0]), np.array([np.inf]), np.array([1.0, 2.0])]
)
def test_invalid_hmm_precision_is_rejected(bad_precision) -> None:
    # Given / When / Then
    with pytest.raises(ProbabilityError):
        filter_sequence(
            np.array([[0.0]]),
            np.array([[0.0], [1.0]]),
            bad_precision,
            np.eye(2),
            np.array([0.5, 0.5]),
        )


def test_invalid_contact_labels_are_rejected() -> None:
    # Given / When / Then
    with pytest.raises(ProbabilityError):
        cyclic_alignment(np.array([0.5]), np.array([0.0]))


def test_actual_gnn_parsed_layout_is_used_and_invalid_layout_is_rejected(
    tmp_path: Path,
) -> None:
    # Given
    from synthesis.synaptic_config import load_synaptic_layout

    original = Path(__file__).resolve().parents[1] / "models/synaptic_sequence.md"
    changed = tmp_path / "changed.md"
    changed.write_text(
        original.read_text().replace("phase_angles = [0.0,", "phase_angles = [0.5,")
    )
    # When
    layout, digest = load_synaptic_layout(original)
    # Then
    assert layout.expected_contacts == tuple(i // 4 for i in range(20))
    assert len(digest) == 64
    with pytest.raises((ValidationError, ProbabilityError)):
        load_synaptic_layout(changed)
