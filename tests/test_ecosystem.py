"""Native controllers, independent demographic controls, and retained event evidence."""

from hashlib import sha256
from itertools import pairwise, product
from math import comb
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pydantic import ValidationError

from synthesis.active_inference import CategoricalModel
from synthesis.ecosystem import run_ecosystem
from synthesis.ecosystem_config import EcosystemConfig, load_ecosystem_config
from synthesis.ecosystem_controller import native_controller
from synthesis.ecosystem_cue_sweep import INDEPENDENT, cue_channel_bank
from synthesis.ecosystem_export import export_ecosystem
from synthesis.ecosystem_figures import write_ecosystem_figures
from synthesis.ecosystem_passage import event_history, killed_history, run_first_passage
from synthesis.ecosystem_simulation import sample_coupled_censuses, simulate_ecosystem
from synthesis.ecosystem_statistics import cue_use_analysis
from synthesis.ecosystem_transition import (
    canonical_types,
    ecosystem_arms,
    exact_transition,
    resource_kernel,
)
from synthesis.ecosystem_types import ControllerTables
from synthesis.gnn_runtime import reset_session
from synthesis.probability import FloatArray, ProbabilityError


def _reference_controller() -> ControllerTables:
    """Independent arbitrary policies exercise the demographic engine without inference."""
    return ControllerTables(
        np.array([[0.8, 0.3], [0.2, 0.7]]),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        np.array([[[0.7, 0.3], [0.4, 0.6]], [[0.2, 0.8], [0.6, 0.4]]]),
    )


def _event(values: FloatArray, arm: int, replicate: int, generation: int) -> FloatArray:
    arm_values: FloatArray = np.take(values, [arm], axis=0).squeeze(axis=0)
    replicate_values: FloatArray = np.take(arm_values, [replicate], axis=0).squeeze(
        axis=0
    )
    return np.take(replicate_values, [generation], axis=0).squeeze(axis=0)


def test_neutral_exact_kernel_factorizes_as_resource_times_binomial() -> None:
    config, controller = EcosystemConfig(), _reference_controller()
    actual = exact_transition(config, controller, ecosystem_arms()[2])
    expected: FloatArray = np.zeros((6, 6))
    for resource, count in product(range(2), range(3)):
        types = [0] * (2 - count) + [1] * count
        restore = [
            float(controller.likelihood[:, resource] @ controller.policies[kind, :, 1])
            for kind in types
        ]
        # Declared resource response is affine in the number of restoring agents.
        abundant = config.abundance_probability[resource][0] + 0.35 * sum(restore)
        for following, descendants in product(range(2), range(3)):
            frequency = count / 2
            probability = (
                comb(2, descendants)
                * frequency**descendants
                * (1 - frequency) ** (2 - descendants)
            )
            expected[3 * following + descendants, 3 * resource + count] = (
                abundant if following else 1 - abundant
            ) * probability
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)


def test_event_sampler_matches_exact_one_generation_distribution() -> None:
    config, controller = (
        EcosystemConfig(generations=1, replicates=4096),
        _reference_controller(),
    )
    arrays = dict(simulate_ecosystem(config, controller))
    for index, arm in enumerate(ecosystem_arms()):
        state = (
            3 * arrays["resource"][index, :, 1] + arrays["type_count"][index, :, 1]
        ).astype(int)
        observed = np.bincount(state, minlength=6) / config.replicates
        expected = exact_transition(config, controller, arm)[:, 4]
        np.testing.assert_allclose(observed, expected, rtol=0, atol=0.04)


def test_event_log_reconstructs_joint_feedback_and_parent_sampling() -> None:
    config = EcosystemConfig(generations=3, replicates=3)
    arrays = dict(simulate_ecosystem(config, _reference_controller()))
    for arm, replicate, generation in product(range(3), range(3), range(3)):
        current = int(arrays["resource"].item(arm, replicate, generation))
        actions: FloatArray = _event(arrays["actions"], arm, replicate, generation)
        replicate_uniforms: FloatArray = np.take(
            arrays["shared_uniforms"], [replicate], axis=0
        ).squeeze(axis=0)
        uniforms: FloatArray = np.take(
            replicate_uniforms, [generation], axis=0
        ).squeeze(axis=0)
        probability = config.abundance_probability[current][
            1 if arm == 1 else int(np.sum(actions).item())
        ]
        assert arrays["resource"].item(arm, replicate, generation + 1) == int(
            uniforms.item(4) < probability
        )
        logs: FloatArray = _event(arrays["log_offspring"], arm, replicate, generation)
        weights: FloatArray = np.exp(logs)
        parents: FloatArray = np.array(
            [
                int(uniforms.item(5 + slot) >= weights.item(0) / np.sum(weights).item())
                for slot in range(2)
            ],
            dtype=np.float64,
        )
        actual_parents: FloatArray = _event(
            arrays["offspring_parent"], arm, replicate, generation
        )
        types: FloatArray = _event(arrays["agent_types"], arm, replicate, generation)
        np.testing.assert_array_equal(actual_parents, parents)
        assert arrays["type_count"].item(arm, replicate, generation + 1) == sum(
            types.item(int(parents.item(slot))) for slot in range(2)
        )
    neutral_logs: FloatArray = np.take(arrays["log_offspring"], [2], axis=0).squeeze(
        axis=0
    )
    neutral_selection: FloatArray = np.take(
        arrays["selection_type1"], [2], axis=0
    ).squeeze(axis=0)
    neutral_counts: FloatArray = arrays["type_count"][2, :, :-1]
    np.testing.assert_array_equal(neutral_logs, 0)
    np.testing.assert_array_equal(neutral_selection, neutral_counts / 2)


def test_cue_shuffling_isolates_conditioning_at_equal_reference_action_rates() -> None:
    design = EcosystemConfig(
        generations=5, reproduction=((1.0, 1.0), (1.0, 1.0)), action_cost=(0.0, 0.0)
    )
    policy = np.repeat(np.eye(2)[None, :, :], 2, axis=0)
    controller = ControllerTables(
        np.array([[0.8, 0.3], [0.2, 0.7]]),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        policy,
    )
    arrays, summary = cue_use_analysis(
        design,
        controller,
        np.array([0.5, 0.5]),
        exact_transition(design, controller, ecosystem_arms()[0]),
    )
    # At the initial replete census, actual restore probability is .7, while
    # independent fake cues restore with reference probability (.2 + .7) / 2.
    # For these parameters repletion is .25 + .35 times the number of restorers.
    # Neutral reproduction makes the type-count law independent of that resource draw.
    np.testing.assert_allclose(arrays["cue_shuffled_policy"], [[0.55, 0.45]] * 2)
    np.testing.assert_allclose(
        np.take(arrays["cue_shuffled_state_law"], [1], axis=0).squeeze(axis=0),
        np.outer([0.435, 0.565], [0.25, 0.5, 0.25]).reshape(-1),
        atol=1e-12,
        rtol=0,
    )
    assert summary.initial_joint_tv == pytest.approx(0.175)
    assert summary.endpoint_type1_change == pytest.approx(0, abs=1e-12)
    assert summary.uninformative_cue_error < 1e-12


def test_signed_channels_hold_the_predictive_cue_law_at_nonuniform_priors() -> None:
    controller = _reference_controller()
    prior: FloatArray = np.array([0.94, 0.06])
    channels = cue_channel_bank(controller.likelihood, prior)
    reference: FloatArray = controller.likelihood @ prior
    np.testing.assert_allclose(
        channels @ prior, np.tile(reference, (channels.shape[0], 1)), atol=1e-12
    )
    np.testing.assert_allclose(channels.sum(axis=1), 1, atol=1e-12)
    # An unrestricted reversed contrast would contain a negative probability.
    assert np.all(channels >= 0)
    assert channels.item(0, 1, 1) == pytest.approx(0)
    assert channels.item(0, 0, 0) < channels.item(INDEPENDENT, 0, 0)


def test_vector_sweep_sampler_matches_native_event_order_at_identical_uniforms() -> (
    None
):
    config = EcosystemConfig(generations=9, replicates=128)
    controller = _reference_controller()
    events = dict(simulate_ecosystem(config, controller))
    new_sample = sample_coupled_censuses(
        config, controller, controller.likelihood, events["shared_uniforms"]
    )
    usual_resource: FloatArray = np.take(events["resource"], [0], axis=0).squeeze(
        axis=0
    )
    usual_count: FloatArray = np.take(events["type_count"], [0], axis=0).squeeze(axis=0)
    np.testing.assert_array_equal(new_sample, 3 * usual_resource + usual_count)


def test_actual_native_study_is_seeded_source_bound_and_counter_honest(
    tmp_path: Path,
) -> None:
    reset_session()
    config = EcosystemConfig(generations=3, replicates=8)
    first, second = run_ecosystem(config), run_ecosystem(config)
    assert first.summary == second.summary
    assert first.source == second.source
    assert len(first.model_sha256) == 64
    for result in (first, second):
        assert (
            result.execution.posterior_calls,
            result.execution.action_score_calls,
        ) == (2, 4)
        assert result.native.revision == result.source.revision
        assert result.summary.controller_marginal_error < 1e-12
        assert result.summary.cue_use.reference_action_error < 1e-12
        assert result.summary.cue_use.uninformative_cue_error < 1e-12
        assert result.summary.cue_use.endpoint_joint_tv > 1e-4
        sweep = result.summary.cue_sweep
        assert sweep.independent_information == 0
        assert sweep.inverted_information == pytest.approx(sweep.aligned_information)
        assert sweep.aligned_information > 0.1
        assert sweep.alignment_joint_tv > 1e-4
        assert sweep.independent_endpoint_error < 1e-12
        assert sweep.authored_endpoint_error < 1e-12
        assert (
            sweep.inverted_replete_change
            * result.summary.cue_use.endpoint_replete_change
            < 0
        )
        assert (
            sweep.inverted_type1_change * result.summary.cue_use.endpoint_type1_change
            < 0
        )
        assert sweep.maximum_sample_error < sweep.simultaneous_sample_bound
        # Exchanging cue labels alone changes the kernel; exchanging the decoder's
        # cue axis as well restores it, so coding is distinct from informativeness.
        assert sweep.relabeling_restoration_error < 1e-12
        assert sweep.relabeling_cue_only_change > 1e-4
        assert sweep.simultaneous_coordinates == 9 * config.generations * 6
        passage = result.summary.first_passage
        assert passage.conditioning_horizon == 3
        assert passage.neutral_identity_error < 1e-12
        assert passage.law_consistency_error < 1e-12
        assert passage.maximum_event_error < passage.simultaneous_event_bound
        assert result.summary.neutral_selection_error == 0
        arrays = dict(result.arrays)
        uniform_policy: FloatArray = np.take(
            arrays["controller_policies"], [0], axis=0
        ).squeeze(axis=0)
        np.testing.assert_array_equal(uniform_policy, 0.5)
        np.testing.assert_allclose(arrays["transition"].sum(axis=1), 1, atol=1e-12)
        covariance = arrays["census_shared_covariance"]
        exact_variance = arrays["census_marginal_variance"]
        independent_variance = arrays["census_matched_binomial_variance"]
        np.testing.assert_allclose(
            exact_variance - independent_variance, covariance / 2, atol=1e-12
        )
        # Both mixed censuses overdisperse when external reproduction depends on
        # actions, even with resource feedback removed. Neutral parent weights do not.
        assert np.all(covariance[:2, 1::3] > 0)
        next_count_law: FloatArray = (
            arrays["transition"].reshape((3, 2, 3, 6)).sum(axis=1)
        )
        np.testing.assert_allclose(
            np.take(next_count_law, [0], axis=0),
            np.take(next_count_law, [1], axis=0),
            atol=1e-12,
        )
        assert not np.allclose(
            np.take(arrays["transition"], [0], axis=0),
            np.take(arrays["transition"], [1], axis=0),
        )
        np.testing.assert_array_equal(np.take(covariance, [2], axis=0), 0)
        np.testing.assert_array_equal(np.take(covariance[:2], [0, 2, 3, 5], axis=1), 0)
        for name, value in result.arrays:
            assert not value.flags.writeable
            np.testing.assert_array_equal(value, dict(first.arrays)[name])
    exported = export_ecosystem(first, tmp_path / "ecosystem")
    assert (
        exported.arrays_sha256
        == sha256((tmp_path / "ecosystem/arrays.npz").read_bytes()).hexdigest()
    )
    assert exported.execution == first.execution
    figures = write_ecosystem_figures(first, tmp_path / "figures")
    assert {path.name for path in figures} == {
        f"{stem}.{suffix}"
        for stem in (
            "ecosystem-feedback",
            "ecosystem-cue-contrast",
            "ecosystem-cue-strength",
            "ecosystem-first-passage",
        )
        for suffix in ("png", "svg", "pdf")
    }
    assert all(path.stat().st_size > 1000 for path in figures)
    with pytest.raises(FileExistsError):
        _ = export_ecosystem(first, tmp_path / "ecosystem")


def test_killed_mixed_census_and_landmark_match_exact_fractions() -> None:
    transition: FloatArray = np.eye(6)
    transition[:, 1] = [1 / 4, 1 / 4, 1 / 4, 0, 1 / 4, 0]
    transition[:, 4] = [1 / 8, 1 / 8, 1 / 8, 0, 5 / 8, 0]
    _, _, live, backward, outcomes = killed_history(transition, 1, 1, 2)
    np.testing.assert_array_equal(
        np.take(outcomes, [1], axis=0).ravel(), [3 / 4, 1 / 8, 1 / 8]
    )
    np.testing.assert_array_equal(
        np.take(outcomes, [2], axis=0).ravel(), [17 / 32, 15 / 64, 15 / 64]
    )
    after_first: FloatArray = np.take(live, [1], axis=0).ravel()
    continuation: FloatArray = np.take(backward, [1], axis=0).ravel()
    joint: FloatArray = after_first * continuation
    np.testing.assert_array_equal(joint, [1 / 16, 15 / 32])
    assert joint.item(1) / np.sum(joint).item() == 15 / 17
    assert after_first.item(1) / np.sum(after_first).item() == 5 / 6


def test_history_records_first_event_and_right_censoring() -> None:
    states: FloatArray = np.array(
        [
            [4.0, 5.0, 4.0, 0.0],
            [4.0, 1.0, 1.0, 4.0],
            [4.0, 0.0, 5.0, 5.0],
            [4.0, 4.0, 4.0, 3.0],
        ]
    )
    records, outcomes, landmark = event_history(states, 2)
    np.testing.assert_array_equal(records, [[1, 2], [4, 1], [1, 0], [3, 0]])
    np.testing.assert_array_equal(
        outcomes, [[1, 0, 0], [0.5, 0.25, 0.25], [0.5, 0.25, 0.25], [0.25, 0.5, 0.25]]
    )
    np.testing.assert_array_equal(landmark, [0.25, 0.25])


@pytest.mark.parametrize("count", [0, 2])
def test_monomorphic_starts_record_time_zero_and_have_no_landmark_mass(
    count: int,
) -> None:
    design = EcosystemConfig(generations=1, initial_type1_count=count)
    arrays, summary = run_first_passage(
        design, _reference_controller(), np.array([0.5, 0.5])
    )
    assert summary.conditioning_horizon == 1
    assert summary.neutral_identity_error < 1e-12
    np.testing.assert_array_equal(arrays["passage_exact_landmark"], 0)
    np.testing.assert_array_equal(arrays["passage_empirical_landmark"], 0)
    np.testing.assert_array_equal(arrays["passage_event_records"][..., 0], 0)
    np.testing.assert_array_equal(arrays["passage_event_records"][..., 1], count)


@pytest.mark.parametrize("count", [0, 2])
def test_inherited_type_fixation_is_absorbing(count: int) -> None:
    config = EcosystemConfig(generations=3, replicates=4, initial_type1_count=count)
    arrays = dict(simulate_ecosystem(config, _reference_controller()))
    np.testing.assert_array_equal(arrays["type_count"], count)


def test_counterfactual_removes_joint_feedback_and_bad_controller_is_rejected() -> None:
    config = EcosystemConfig()
    coupled, decoupled = resource_kernel(config, 1), resource_kernel(config, 0)
    next_replete: FloatArray = np.take(coupled, [1], axis=0).squeeze(axis=0)
    abundance: FloatArray = np.take(next_replete, [1], axis=0).squeeze(axis=0)
    assert np.ptp(abundance).item() > 0.6
    np.testing.assert_array_equal(decoupled[:, :, 0, 0], decoupled[:, :, 1, 1])
    invalid = CategoricalModel(
        np.eye(2), np.repeat(np.eye(2)[:, :, None], 2, axis=2), [0.5, 0.5], [0.5, 0.5]
    )
    with pytest.raises(ProbabilityError, match="uniform-partner"):
        _ = native_controller(config, invalid)
    with pytest.raises(ProbabilityError):
        _ = canonical_types(3)


def test_declared_configuration_and_negative_controls() -> None:
    assert (
        load_ecosystem_config(
            Path(__file__).resolve().parents[1] / "config/ecosystem.json"
        )
        == EcosystemConfig()
    )
    with pytest.raises((ValidationError, ProbabilityError)):
        _ = EcosystemConfig(reproduction=((0.0, 1.0), (1.0, 1.0)))
    with pytest.raises((ValidationError, ProbabilityError)):
        _ = EcosystemConfig(precision=(-1.0, 6.0))
    with pytest.raises((ValidationError, ProbabilityError)):
        _ = EcosystemConfig(abundance_probability=((0.1, 0.4, 1.1), (0.2, 0.5, 0.8)))


def test_four_cue_protocols_exact_path_enumeration_and_censoring() -> None:
    from dataclasses import replace

    from synthesis.ecosystem_passage import PASSAGE_PROTOCOLS, PassageCause

    config = EcosystemConfig(generations=3, replicates=64)
    controller = _reference_controller()
    prior = np.array([0.5, 0.5])
    arrays, summary = run_first_passage(config, controller, prior)
    assert PASSAGE_PROTOCOLS[3] == "Uninformative cues"
    channels = cue_channel_bank(controller.likelihood, prior)
    designs = (
        (controller.likelihood, False),
        (np.take(channels, [0], axis=0).squeeze(axis=0), False),
        (controller.likelihood, True),
        (np.take(channels, [INDEPENDENT], axis=0).squeeze(axis=0), False),
    )
    np.testing.assert_array_equal(
        np.take(
            np.take(channels, [INDEPENDENT], axis=0).squeeze(axis=0), [0], axis=1
        ).ravel(),
        np.take(
            np.take(channels, [INDEPENDENT], axis=0).squeeze(axis=0), [1], axis=1
        ).ravel(),
    )
    for protocol, (channel, neutral) in enumerate(designs):
        arm = ecosystem_arms()[2 if neutral else 0]
        transition = exact_transition(
            config, replace(controller, likelihood=channel), arm
        )
        # Enumerate every six-state path independently of the killed-chain recursion.
        outcomes = np.zeros((4, 3))
        live = np.zeros((4, 2))
        landmark = np.zeros(2)
        initial = 3 * config.initial_resource + config.initial_type1_count
        for tail in product(range(6), repeat=3):
            path = (initial, *tail)
            weight = float(np.prod([transition[b, a] for a, b in pairwise(path)]))
            first = next((t for t, s in enumerate(path) if s % 3 != 1), 4)
            for step in range(4):
                if first > step:
                    outcomes[step, 0] += weight
                    live[step, path[step] // 3] += weight
                else:
                    outcomes[step, 1 + path[first] % 3 // 2] += weight
            if first > 3:
                landmark[path[1] // 3] += weight
        np.testing.assert_allclose(
            np.take(arrays["passage_exact"], [protocol], axis=0).squeeze(axis=0),
            outcomes,
            atol=2e-15,
        )
        np.testing.assert_allclose(
            np.take(arrays["passage_live_mass"], [protocol], axis=0).squeeze(axis=0),
            live,
            atol=2e-15,
        )
        np.testing.assert_allclose(
            np.take(arrays["passage_exact_landmark"], [protocol], axis=0).squeeze(
                axis=0
            ),
            landmark,
            atol=2e-15,
        )
        records: FloatArray = np.take(
            arrays["passage_event_records"], [protocol], axis=0
        ).squeeze(axis=0)
        times: FloatArray = np.take(records, [0], axis=1).ravel()
        causes: FloatArray = np.take(records, [1], axis=1).ravel()
        censored = np.flatnonzero(np.greater(times, 3))
        biological = np.flatnonzero(np.less_equal(times, 3))
        assert np.all(np.equal(np.take(causes, censored), PassageCause.RIGHT_CENSORED))
        assert np.all(
            np.isin(
                np.take(causes, biological),
                [PassageCause.TYPE1_LOSS, PassageCause.TYPE1_FIXATION],
            )
        )
    assert summary.maximum_event_error < summary.simultaneous_event_bound
    with pytest.raises(ProbabilityError, match="horizon"):
        _ = event_history(np.array([[1, 1]]), 2)
    with pytest.raises(ProbabilityError, match="six-state"):
        _ = event_history(np.array([[1, 6]]), 1)


def test_observation_window_keeps_deadline_events_and_hides_future_causes() -> None:
    from synthesis.ecosystem_passage import censor_event_records

    # Initial exit, deadline loss/fixation, late competing exits and no exit.
    raw: FloatArray = np.array(
        [[0, 0], [2, 0], [2, 2], [3, 0], [4, 2], [6, 1]], dtype=float
    )
    original = raw.copy()
    expected = [[0, 0], [2, 0], [2, 2], [2, 1], [2, 1], [2, 1]]
    observed = censor_event_records(raw, 2, observed_through=5)
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(
        censor_event_records(observed, 2, observed_through=2), observed
    )
    for later in (2, 3, 4, 5):
        np.testing.assert_array_equal(
            censor_event_records(
                censor_event_records(raw, later, observed_through=5),
                2,
                observed_through=later,
            ),
            observed,
        )
    np.testing.assert_array_equal(
        censor_event_records(raw, 0, observed_through=5),
        [[0, 0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1]],
    )


@pytest.mark.parametrize("horizon", [-1, 1.5, True])
def test_censoring_rejects_invalid_observation_limits(horizon: int) -> None:
    from synthesis.ecosystem_passage import censor_event_records

    with pytest.raises(ProbabilityError, match="horizon"):
        _ = censor_event_records(np.array([[3.0, 0.0]]), horizon, observed_through=3)


@pytest.mark.parametrize(
    "records",
    [
        np.array([]),
        np.empty((0, 2)),
        np.array([[1.0]]),
        np.array([[np.inf, 0.0]]),
        np.array([[1.5, 0.0]]),
        np.array([[-1.0, 0.0]]),
        np.array([[2.0, 3.0]]),
    ],
)
def test_censoring_rejects_malformed_records(records: FloatArray) -> None:
    from synthesis.ecosystem_passage import censor_event_records

    with pytest.raises(ProbabilityError, match="records"):
        _ = censor_event_records(records, 2, observed_through=3)


def test_censoring_cannot_extend_an_earlier_observation_window() -> None:
    from synthesis.ecosystem_passage import censor_event_records

    with pytest.raises(ProbabilityError, match="earlier censoring"):
        _ = censor_event_records(
            np.array([[1.0, 1.0], [3.0, 0.0]]), 2, observed_through=3
        )
    with pytest.raises(ProbabilityError, match="horizon"):
        _ = event_history(
            np.ones((2, 4)), cast(int, 1.5)
        )  # Exercise invalid runtime input.


def test_censored_prefix_counts_match_independent_cause_specific_path_laws() -> None:
    from synthesis.ecosystem_passage import censor_event_records

    # Enumerate all count paths, including returns after a first event, with
    # rational binary transition probabilities. The observation reads a prefix.
    transition = np.array([[0.5, 0.25, 0.0], [0.5, 0.5, 0.5], [0.0, 0.25, 0.5]])
    paths = [(1, *tail) for tail in product(range(3), repeat=4)]
    raw, _, _ = event_history(np.array(paths, dtype=float), 2)
    weights: FloatArray = np.array(
        [np.prod([transition[b, a] for a, b in pairwise(path)]) for path in paths]
    )
    for horizon in (1, 2, 3, 4):
        observed = censor_event_records(raw, horizon, observed_through=4)
        expected = np.zeros(3)
        for index, path in enumerate(paths):
            prefix_exit = next(
                (value for value in path[: horizon + 1] if value != 1), 1
            )
            expected[prefix_exit] += weights.item(index)
        actual = np.array(
            [np.sum(weights[observed[:, 1] == cause]) for cause in (0, 1, 2)]
        )
        np.testing.assert_array_equal(actual, expected)
        assert np.sum(actual) == 1


def test_observation_window_bound_is_separate_from_no_exit_sentinel() -> None:
    from synthesis.ecosystem_passage import censor_event_records

    with pytest.raises(ProbabilityError, match="horizon"):
        _ = censor_event_records(np.array([[5.0, 1.0]]), 5, observed_through=4)
    for records in (np.array([[5.0, 0.0]]), np.array([[6.0, 1.0]])):
        with pytest.raises(ProbabilityError, match="declared observation window"):
            _ = censor_event_records(records, 2, observed_through=4)
