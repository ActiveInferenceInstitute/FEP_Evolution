"""Leaving-rule models on hand-built and simulated patch tables."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from scipy import integrate

from synthesis import foraging_models as fm
from synthesis.foraging_records import PatchTable
from synthesis.probability import FloatArray

ENTRY_DELAY = 0.5


@dataclass(frozen=True)
class Spec:
    """One constructed patch: reward times are seconds after poke onset."""

    animal: int
    session: int
    residence: float
    rewards: Sequence[float]
    outlier: bool = False


def make_table(specs: Sequence[Spec]) -> PatchTable:
    """A valid patch table from constructed stays, ordered by animal and session."""
    n = len(specs)
    entry = np.zeros(n)
    exit_ = np.zeros(n)
    clock = 0.0
    ordinals = np.zeros(n, dtype=np.int64)
    previous: tuple[int, int] | None = None
    ordinal = 0
    for i, spec in enumerate(specs):
        key = (spec.animal, spec.session)
        if key != previous:
            clock, ordinal = 0.0, 0
            previous = key
        start = clock + 1.0
        clock = start + ENTRY_DELAY + spec.residence
        entry[i] = start
        exit_[i] = clock
        ordinals[i] = ordinal
        ordinal += 1
    counts = np.array([len(s.rewards) for s in specs], dtype=np.int64)
    flat = np.array([t for s in specs for t in s.rewards], dtype=np.float64)
    environment = {
        "id": 0,
        "track_m": 1,
        "decay_tau_s": 6.0,
        "initial_rate_per_s": 1.25,
        "drip_volume_ul": 2.0,
        "reward_volume_ul": 2.0,
    }
    return PatchTable(
        animal_code=np.array([s.animal for s in specs], dtype=np.int64),
        session=np.array([s.session for s in specs], dtype=np.int64),
        port=np.ones(n, dtype=np.int64),
        ordinal=ordinals,
        environment_id=np.zeros(n, dtype=np.int64),
        track_m=np.ones(n, dtype=np.int64),
        entry_time_s=entry,
        exit_time_s=exit_,
        entry_delay_s=np.full(n, ENTRY_DELAY),
        travel_time_s=np.full(n, np.nan),
        decay_tau_s=np.full(n, 6.0),
        initial_rate_per_s=np.full(n, 1.25),
        drip_volume_ul=np.full(n, 2.0),
        reward_volume_ul=np.full(n, 2.0),
        reward_offsets=np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(counts))),
        reward_times_s=flat,
        residence_outlier=np.array([s.outlier for s in specs], dtype=np.bool_),
        animals=tuple(f"A{a}" for a in sorted({s.animal for s in specs})),
        environments=(environment,),
    )


def random_table(
    seed: int,
    animals: int,
    sessions: int,
    patches: int,
    residence: tuple[float, float],
) -> PatchTable:
    """Stays with rewards from a decaying Poisson process, observed whole."""
    rng = np.random.default_rng(seed)
    specs: list[Spec] = []
    for animal in range(animals):
        for session in range(1, sessions + 1):
            for _ in range(patches):
                stay = float(rng.uniform(*residence))
                mass = 6.0 * (1.0 - math.exp(-stay / 6.0))
                count = int(rng.poisson(0.6 * mass))
                u = np.sort(rng.random(count))
                times: FloatArray = -6.0 * np.log(
                    1.0 - u * (1.0 - math.exp(-stay / 6.0))
                )
                rewards = cast(list[float], (ENTRY_DELAY + times).tolist())
                specs.append(Spec(animal, session, stay, rewards))
    return make_table(specs)


def _row_of(array: FloatArray, index: int) -> FloatArray:
    """One row of a matrix."""
    return cast(FloatArray, array[index])


def small_config(**changes: object) -> fm.ForagingConfig:
    """The committed design with fields replaced."""
    return fm.load_foraging_config().model_copy(update={"min_session": 1} | changes)


def test_committed_config_loads() -> None:
    # Given the committed design file
    # When it is loaded
    config = fm.load_foraging_config()
    # Then the declared design is present
    assert config.bin_width_s == 0.5
    assert config.folds == 5
    assert config.min_session == 26
    assert config.drop_residence_outliers
    assert config.extension_bins == 120


def test_features_by_hand_use_only_rewards_before_the_bin() -> None:
    # Given one stay of 4.3 s on the reward clock with rewards at 0.2, 2.5, 2.7
    # and 4.2 s after the entry delay, and bins of one second
    spec = Spec(0, 1, 4.3, [0.7, 3.0, 3.2, 4.7])
    config = small_config(bin_width_s=1.0, median_check_extension_s=0.0)
    # When the frame is built
    frame = fm.build_frame(make_table([spec]), config)
    rows = frame.rows
    # Then five bins exist and the last is the leave
    assert frame.n_bins.tolist() == [5]
    assert frame.leave.tolist() == [0, 0, 0, 0, 1]
    # And rewards counted at bin k are those delivered strictly before k
    # (bin counts are 1, 0, 2, 0, 1, so the reward in the last bin is never counted)
    assert rows.n.tolist() == [0, 1, 1, 3, 3]
    assert rows.cue1.tolist() == [0, 1, 0, 1, 0]
    assert rows.cue2.tolist() == [0, 0, 1, 0, 1]
    # And time since the last reward counts bins from the bin of that reward,
    # or from the patch start if none came
    assert rows.since.tolist() == [0, 1, 2, 1, 2]


def test_extension_bins_hold_no_rewards() -> None:
    # Given the same stay with a three bin extension
    spec = Spec(0, 1, 4.3, [0.7, 3.0, 3.2, 4.7])
    config = small_config(bin_width_s=1.0, median_check_extension_s=3.0)
    # When the frame is built
    frame = fm.build_frame(make_table([spec]), config)
    # Then all rewards, including the one in the last recorded bin, are counted
    # after the stay, and nothing new appears
    assert frame.observed.tolist() == [True] * 5 + [False] * 3
    assert frame.rows.n.tolist() == [0, 1, 1, 3, 3, 4, 4, 4]
    assert frame.rows.cue1.tolist() == [0, 1, 0, 1, 0, 1, 0, 0]
    assert frame.rows.since.tolist() == [0, 1, 2, 1, 2, 1, 2, 3]


def test_frame_refuses_a_reward_before_the_entry_delay() -> None:
    # Given a reward 0.1 s after poke onset, before the 0.5 s entry delay ends
    table = make_table([Spec(0, 1, 4.0, [0.1])])
    # When the frame is built
    # Then the data are refused
    with pytest.raises(fm.ForagingModelError):
        _ = fm.build_frame(table, small_config())


def test_session_range_selects_patches() -> None:
    # Given patches in sessions 1 to 3
    table = make_table([Spec(0, s, 4.0, [1.0]) for s in (1, 2, 3)])
    # When only sessions 2 to 3 are selected
    frame = fm.build_frame(table, small_config(min_session=2, max_session=3))
    # Then two patches remain
    assert frame.patches == 2
    assert frame.session_key.tolist() == [2, 3]


def test_posterior_matches_numerical_integration() -> None:
    # Given a gamma prior on the initial rate, an internal tau and reward times
    shape, rate, tau, horizon = 2.0, 1.5, 4.0, 7.0
    times = [0.8, 2.1, 2.9, 5.5]
    exposure = tau * (1.0 - math.exp(-horizon / tau))

    def unnormalized(lam: float) -> float:
        prior = math.pow(lam, shape - 1.0) * math.exp(-rate * lam)
        likelihood = (
            math.pow(lam, len(times))
            * math.exp(-lam * exposure)
            * math.exp(-sum(times) / tau)
        )
        return prior * likelihood

    mass = integrate.quad(unnormalized, 0.0, math.inf)[0]
    first = integrate.quad(lambda x: x * unnormalized(x), 0.0, math.inf)[0] / mass
    second = integrate.quad(lambda x: x * x * unnormalized(x), 0.0, math.inf)[0] / mass
    # When the closed form is evaluated with the count only
    post_shape, post_rate = fm.rate_posterior(
        np.array([float(len(times))]), np.array([horizon]), tau, shape, rate
    )
    estimate = fm.current_rate_estimate(
        np.array([float(len(times))]), np.array([horizon]), tau, shape, rate
    )
    # Then its moments equal the numerical ones: the reward times drop out
    assert post_shape.item(0) / post_rate.item(0) == pytest.approx(first, rel=1e-7)
    variance = second - first**2
    assert post_shape.item(0) / post_rate.item(0) ** 2 == pytest.approx(
        variance, rel=1e-6
    )
    # And the current-rate estimate is the posterior mean times the decay
    assert estimate.item(0) == pytest.approx(first * math.exp(-horizon / tau), rel=1e-7)


def _random_counts(seed: int) -> tuple[fm.CountTable, fm.ForagingConfig]:
    table = random_table(seed, animals=1, sessions=6, patches=25, residence=(3.0, 15.0))
    config = small_config(median_check_extension_s=0.0)
    decisions = fm.recorded_decisions(fm.build_frame(table, config))
    return fm.compress(decisions), config


@pytest.mark.parametrize("rule", fm.RULES)
def test_gradient_matches_finite_differences(rule: str) -> None:
    # Given a count table and an interior parameter vector for the rule
    counts, config = _random_counts(11)
    theta = {
        "N": [-2.9],
        "T": [-3.5, 0.8],
        "H": [-3.6, 0.5, 1.2],
        "C": [-2.8, -0.4, -0.2],
        "B": [-1.9, 6.0, 1.1],
    }[rule]
    point: FloatArray = np.array(theta, dtype=np.float64)
    # When the analytic gradient is compared with central differences
    _, analytic = fm.penalized_nll(rule, point, counts, config)
    numeric = np.zeros_like(point)
    for j in range(point.size):
        step = 1e-6
        up, down = point.copy(), point.copy()
        up[j] += step
        down[j] -= step
        numeric[j] = (
            fm.penalized_nll(rule, up, counts, config)[0]
            - fm.penalized_nll(rule, down, counts, config)[0]
        ) / (2.0 * step)
    # Then they agree
    np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-6)


def test_fits_respect_the_nesting_order() -> None:
    # Given a count table
    counts, config = _random_counts(12)
    # When all rules are fitted
    fits = fm.fit_rules(counts, config)
    # Then rules that contain another never fit worse on the penalized objective
    assert fits["T"].objective <= fits["N"].objective + 1e-6
    assert fits["H"].objective <= fits["T"].objective + 1e-6
    assert fits["C"].objective <= fits["N"].objective + 1e-6
    # And the constant rule is the empirical frequency
    leaves = float(counts.leaves.sum())
    total = counts.decisions
    p = float(fm.hazard("N", fits["N"].theta, counts.rows, config).item(0))
    assert p == pytest.approx(leaves / total, rel=1e-9)


def _simulate(
    table: PatchTable, rule: str, theta: Sequence[float], seed: int
) -> tuple[fm.DecisionFrame, fm.Decisions, fm.ForagingConfig]:
    config = small_config(median_check_extension_s=0.0)
    frame = fm.build_frame(table, config)
    patches = np.arange(frame.patches, dtype=np.int64)
    leave = fm.simulate_leave_bins(
        frame,
        patches,
        rule,
        np.array(theta, dtype=np.float64),
        config,
        np.random.default_rng(seed),
        extended=False,
    )
    return frame, fm.simulated_decisions(frame, patches, leave), config


@pytest.mark.parametrize(
    ("rule", "theta", "tolerance"),
    [
        ("N", [-2.9], 0.15),
        ("T", [-3.5, 0.9], 0.35),
        ("H", [-3.6, 0.5, 1.5], 0.5),
        ("C", [-2.8, -0.6, -0.4], 0.3),
        ("B", [-1.9, 6.0, 1.2], 0.6),
    ],
)
def test_rule_recovers_known_parameters_from_its_own_simulation(
    rule: str, theta: list[float], tolerance: float
) -> None:
    # Given long recorded stays and leave bins simulated from a rule
    table = random_table(21, animals=1, sessions=40, patches=60, residence=(40.0, 60.0))
    _, sim, config = _simulate(table, rule, theta, seed=5)
    # When the same rule is refitted
    fit = fm.fit_rules(fm.compress(sim), config, rules=(rule,))[rule]
    # Then the parameters return to the generating values
    np.testing.assert_allclose(fit.theta, theta, atol=tolerance)


def test_model_selection_prefers_the_generating_belief_rule() -> None:
    # Given stays simulated from the belief rule on constructed reward sequences
    table = random_table(31, animals=1, sessions=10, patches=80, residence=(40.0, 60.0))
    frame, sim, config = _simulate(table, "B", [-1.9, 6.0, 1.2], seed=9)
    folds = fm.assign_session_folds(frame.session_animal, 5, config.seed)
    # When all rules are scored on held-out sessions
    block = fm.cross_validate(sim, np.take(folds, sim.session), 5, config)
    loss = [
        float(np.sum(fm.decision_log_loss(_row_of(block.logit, r), sim.leave)))
        for r in range(len(fm.RULES))
    ]
    # Then the belief rule has the smallest held-out loss
    assert fm.RULES[int(np.argmin(loss))] == "B"


def test_fold_assignment_never_splits_a_session() -> None:
    # Given two animals whose session numbers repeat
    table = random_table(41, animals=2, sessions=12, patches=3, residence=(3.0, 9.0))
    config = small_config(median_check_extension_s=0.0)
    frame = fm.build_frame(table, config)
    folds = fm.assign_session_folds(frame.session_animal, 4, 99)
    decisions = fm.recorded_decisions(frame)
    fold_of_decision = np.take(folds, decisions.session)
    # When folds are looked up for every decision
    # Then every (animal, session) pair sits in exactly one fold
    assert frame.sessions == 24
    for s in range(frame.sessions):
        assert np.unique(fold_of_decision[decisions.session == s]).size == 1
    # And folds are balanced within each animal and reproducible from the seed
    for a in range(2):
        assert np.bincount(folds[frame.session_animal == a], minlength=4).tolist() == [
            3,
            3,
            3,
            3,
        ]
    assert (
        folds.tolist() == fm.assign_session_folds(frame.session_animal, 4, 99).tolist()
    )
    assert (
        folds.tolist() != fm.assign_session_folds(frame.session_animal, 4, 100).tolist()
    )


def test_fold_assignment_refuses_too_few_sessions() -> None:
    # Given an animal with three sessions and four folds
    animal = np.zeros(3, dtype=np.int64)
    # When folds are assigned
    # Then the request is refused
    with pytest.raises(fm.ForagingModelError):
        _ = fm.assign_session_folds(animal, 4, 1)


def _constant_decisions(
    leaves_by_session: Sequence[int], per_session: int
) -> fm.Decisions:
    """Decisions of the same features, with a chosen number of leaves per session."""
    size = per_session * len(leaves_by_session)
    k = np.tile(np.arange(per_session, dtype=np.int64) % 10, len(leaves_by_session))
    zeros = np.zeros(size, dtype=np.int64)
    leave = np.zeros(size, dtype=np.int64)
    for s, count in enumerate(leaves_by_session):
        leave[s * per_session : s * per_session + count] = 1
    rows = fm.Rows(k=k, n=zeros, since=k.copy(), cue1=zeros.copy(), cue2=zeros.copy())
    return fm.Decisions(
        rows=rows,
        leave=leave,
        session=np.repeat(
            np.arange(len(leaves_by_session), dtype=np.int64), per_session
        ),
        animal=zeros.copy(),
    )


def test_held_out_scores_use_only_the_other_folds() -> None:
    # Given two sessions of 100 decisions with 50 and 10 leaves, one per fold
    config = small_config(median_check_extension_s=0.0, ridge=0.0)
    decisions = _constant_decisions([50, 10], 100)
    fold = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    # When each fold is held out for the constant rule
    block = fm.cross_validate(decisions, fold, 2, config)
    rows: list[FloatArray] = list(block.probability)
    p_rule_n = rows[0]
    # Then fold 0 is predicted from fold 1 alone and the reverse
    assert p_rule_n[:100] == pytest.approx(0.10)
    assert p_rule_n[100:] == pytest.approx(0.50)
    # And the held-out mean loss is the hand value, not the pooled in-sample one
    hand = -(50 * math.log(0.1) + 50 * math.log(0.9) + 100 * math.log(0.5)) / 200
    loss = fm.decision_log_loss(_row_of(block.logit, 0), decisions.leave)
    assert float(loss.mean()) == pytest.approx(hand, rel=1e-9)
    pooled = -(60 * math.log(0.3) + 140 * math.log(0.7)) / 200
    assert abs(hand - pooled) > 0.1


def test_changing_held_out_outcomes_leaves_the_fitted_parameters_alone() -> None:
    # Given the same two folds and a variant that rewrites the fold-0 outcomes
    config = small_config(median_check_extension_s=0.0, ridge=0.0)
    fold = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    base = fm.cross_validate(_constant_decisions([50, 10], 100), fold, 2, config)
    changed = fm.cross_validate(_constant_decisions([5, 10], 100), fold, 2, config)
    # When the fold-0 held-out predictions are compared
    # Then they are identical for every rule: they came from fold 1 only
    np.testing.assert_array_equal(
        base.probability[:, :100], changed.probability[:, :100]
    )
    # And the fold-1 predictions, fitted on fold 0, differ
    assert not np.allclose(base.probability[0, 100:], changed.probability[0, 100:])


def test_paired_standard_error_by_hand() -> None:
    # Given two sessions of two decisions with loss sums for a rule and the best
    rule = np.array([1.0, 3.0])
    best = np.array([0.5, 1.0])
    counts = np.array([2.0, 2.0])
    # When the session-cluster standard error is computed
    se = fm.paired_standard_error(rule, best, counts)
    # Then it equals the hand ratio-estimator value 0.375
    assert se == pytest.approx(0.375, rel=1e-12)


def test_product_limit_median_by_hand() -> None:
    # Given times 1, 2, 3, 4 where the second is censored
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([True, False, True, True])
    # When the product-limit median is computed
    # Then survival is 0.75, 0.75, 0.375 so the median is 3
    assert fm.product_limit_median(times, events) == 3.0
    # And a curve that stays above one half has no median
    assert math.isnan(
        fm.product_limit_median(times, np.array([True, False, False, False]))
    )


def test_calibration_table_by_hand() -> None:
    # Given six predictions and outcomes with edges 0, 0.1, 0.5, 1
    p = np.array([0.05, 0.05, 0.2, 0.4, 0.9, 0.1])
    y = np.array([0, 1, 0, 1, 1, 0], dtype=np.int64)
    # When the reliability table is built
    counts, mean_p, observed = fm.calibration_table(p, y, (0.0, 0.1, 0.5, 1.0))
    # Then bins are half open and the last includes one
    assert counts.tolist() == [2.0, 3.0, 1.0]
    assert mean_p.tolist() == pytest.approx([0.05, (0.2 + 0.4 + 0.1) / 3, 0.9])
    assert observed.tolist() == pytest.approx([0.5, 1.0 / 3.0, 1.0])


def test_simulation_censors_at_the_recorded_stay() -> None:
    # Given two stays of 2.2 s and 3.1 s with half-second bins
    table = make_table([Spec(0, 1, 2.2, []), Spec(0, 1, 3.1, [])])
    config = small_config(median_check_extension_s=0.0)
    frame = fm.build_frame(table, config)
    patches = np.arange(2, dtype=np.int64)
    rng = np.random.default_rng(1)
    never = fm.simulate_leave_bins(
        frame, patches, "N", np.array([-50.0]), config, rng, extended=False
    )
    always = fm.simulate_leave_bins(
        frame, patches, "N", np.array([50.0]), config, rng, extended=False
    )
    # When a rule never leaves it is censored and contributes only stay decisions
    assert never.tolist() == [fm.NO_LEAVE, fm.NO_LEAVE]
    kept = fm.simulated_decisions(frame, patches, never)
    assert kept.size == 5 + 7
    assert int(kept.leave.sum()) == 0
    # And a rule that always leaves does so in the first bin
    assert always.tolist() == [0, 0]
    assert fm.simulated_decisions(frame, patches, always).leave.tolist() == [1, 1]


def test_extended_simulation_runs_on_unrewarded_bins() -> None:
    # Given a stay of 1 s with a 2 s extension and a rule that never leaves early
    table = make_table([Spec(0, 1, 1.0, [0.7])])
    config = small_config(median_check_extension_s=2.0)
    frame = fm.build_frame(table, config)
    patches = np.zeros(1, dtype=np.int64)
    rng = np.random.default_rng(1)
    # When the extended simulation runs with a hazard of nearly zero
    never = fm.simulate_leave_bins(
        frame, patches, "N", np.array([-50.0]), config, rng, extended=True
    )
    # Then no leave occurs in the 2 + 4 bins and it is reported as no leave
    assert never.tolist() == [fm.NO_LEAVE]
    np.testing.assert_array_equal(np.diff(frame.row_start), [6])


def test_scores_pair_the_best_rule_with_itself_at_zero() -> None:
    # Given held-out probabilities for two rules over four decisions in two sessions
    config = small_config(
        calibration_edges=(0.0, 0.5, 1.0), median_check_extension_s=0.0
    )
    decisions = fm.Decisions(
        rows=fm.Rows(*(np.zeros(4, dtype=np.int64) for _ in range(5))),
        leave=np.array([0, 1, 0, 0], dtype=np.int64),
        session=np.array([0, 0, 1, 1], dtype=np.int64),
        animal=np.zeros(4, dtype=np.int64),
    )
    good = np.array([0.1, 0.8, 0.1, 0.1])
    poor = np.array([0.3, 0.3, 0.3, 0.3])
    prob = np.stack([poor, good, good, good, good])
    logit: FloatArray = np.log(prob / (1.0 - prob))
    # When they are scored
    scores = fm.score_predictions(logit, decisions, 2, 1, config)
    # Then the best rule has zero standard error and the others positive
    assert scores.best == 1
    assert scores.standard_error.item(1) == 0.0
    assert scores.standard_error.item(0) > 0.0
    hand = -(math.log(0.9) * 3 + math.log(0.8)) / 4
    assert scores.log_loss.item(1) == pytest.approx(hand)
    assert scores.brier.item(1) == pytest.approx((0.01 + 0.04 + 0.01 + 0.01) / 4)


def test_evaluation_is_deterministic_and_round_trips(tmp_path: Path) -> None:
    # Given a small table of two animals
    table = random_table(51, animals=2, sessions=6, patches=6, residence=(3.0, 12.0))
    config = small_config(
        folds=2,
        recovery_replicates=1,
        median_check_replicates=1,
        median_check_extension_s=4.0,
    )
    # When the evaluation runs twice and the result is saved and loaded
    first = fm.evaluate_foraging_models(table, config)
    second = fm.evaluate_foraging_models(table, config)
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    first.save(a)
    second.save(b)
    loaded = fm.ForagingModelResults.load(a)
    # Then the two saves are byte identical and the load restores both parts
    assert a.read_bytes() == b.read_bytes()
    assert loaded.summary == first.summary
    assert sorted(loaded.arrays) == sorted(first.arrays)
    for name, array in first.arrays.items():
        np.testing.assert_array_equal(loaded.arrays[name], array)
    # And the summary names the best rule among the five
    kfold = loaded.summary["kfold_within_animal"]
    assert isinstance(kfold, dict)
    assert kfold["best_rule"] in fm.RULES
    recovery = cast(dict[str, list[list[int]]], loaded.summary["recovery"])
    confusion = np.array(recovery["confusion"], dtype=np.int64)
    assert confusion.sum() == 5 * 2


def test_residence_outliers_are_dropped_only_when_configured() -> None:
    # Given three patches of one session, the second flagged as a residence outlier
    table = make_table(
        [
            Spec(0, 1, 4.0, [1.0]),
            Spec(0, 1, 90.0, [1.0], outlier=True),
            Spec(0, 1, 5.0, [1.0]),
        ]
    )
    # When frames are built with and without the drop
    dropped = fm.build_frame(table, small_config(drop_residence_outliers=True))
    kept = fm.build_frame(table, small_config(drop_residence_outliers=False))
    # Then the flagged patch is absent from the first only
    assert dropped.table_index.tolist() == [0, 2]
    assert kept.table_index.tolist() == [0, 1, 2]


def test_primary_range_excludes_early_sessions() -> None:
    # Given patches in sessions 24 to 27 and the committed primary range
    table = make_table([Spec(0, s, 4.0, [1.0]) for s in (24, 25, 26, 27)])
    config = fm.load_foraging_config()
    # When the frame is built
    frame = fm.build_frame(table, config)
    # Then only sessions 26 and later enter
    assert frame.session_key.tolist() == [26, 27]


def test_decision_loss_clips_the_logit_and_counts_the_floor() -> None:
    # Given logits far beyond the clip, on the right and the wrong side
    logit = np.array([60.0, 60.0, -60.0, -60.0, 0.0])
    leave = np.array([1, 0, 0, 1, 1], dtype=np.int64)
    # When the loss and the clip counts are computed
    loss = fm.decision_log_loss(logit, leave)
    clipped, wrong = fm.clip_counts(logit, leave)
    # Then the loss of a wrong decision equals the clip, not the probability floor
    assert loss[1] == pytest.approx(fm.LOGIT_CLIP, rel=1e-9)
    assert loss[3] == pytest.approx(fm.LOGIT_CLIP, rel=1e-9)
    assert loss[0] == pytest.approx(0.0, abs=1e-11)
    assert loss[4] == pytest.approx(math.log(2.0))
    # And four decisions reach the floor, two of them on the wrong side
    assert (clipped, wrong) == (4, 2)


def test_sign_test_is_exact_and_two_sided() -> None:
    # Given known win and loss counts
    # When the exact p-values are computed
    # Then they equal the binomial values
    assert fm.sign_test_p(5, 0) == pytest.approx(2 / 32)
    assert fm.sign_test_p(3, 2) == pytest.approx(1.0)
    assert fm.sign_test_p(0, 0) == 1.0
    assert fm.sign_test_p(8, 2) == pytest.approx(2 * 56 / 1024)


def _two_animal_decisions() -> tuple[fm.Decisions, FloatArray]:
    """Two animals; rule 1 wins on both, rule 0 wins nowhere."""
    leave = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    good = np.array([0.1, 0.8, 0.1, 0.8, 0.1, 0.8, 0.1, 0.8])
    poor = np.full(8, 0.4)
    prob = np.stack([poor, good, good, good, good])
    zeros = np.zeros(8, dtype=np.int64)
    decisions = fm.Decisions(
        rows=fm.Rows(*(zeros.copy() for _ in range(5))),
        leave=leave,
        session=np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int64),
        animal=np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64),
    )
    logit: FloatArray = np.log(prob / (1.0 - prob))
    return decisions, logit


def test_animal_level_evidence_counts_animals_and_sign_test() -> None:
    # Given two animals on which one rule beats another
    config = small_config(calibration_edges=(0.0, 0.5, 1.0))
    decisions, logit = _two_animal_decisions()
    # When the predictions are scored
    scores = fm.score_predictions(logit, decisions, 4, 2, config)
    # Then the best rule has the lower loss in both animals
    assert scores.best == 1
    assert scores.animal_best_lower.item(0) == 2.0
    assert scores.animal_rule_lower.item(0) == 0.0
    assert scores.animal_sign_p.item(0) == pytest.approx(0.5)
    assert scores.animal_winners.tolist() == [0.0, 2.0, 0.0, 0.0, 0.0]
    assert math.isfinite(scores.animal_standard_error.item(0))


def test_calibration_summary_ranks_only_rules_with_varying_forecasts() -> None:
    # Given a constant forecast, a varying one and a varying miscalibrated one
    config = small_config(calibration_edges=(0.0, 0.5, 1.0))
    decisions, logit = _two_animal_decisions()
    logit = logit.copy()
    logit[0] = np.full(8, math.log(0.5 / 0.5))
    # When the scores and the calibration summary are built
    group = decisions.animal.copy()
    scores = fm.score_predictions(logit, decisions, 4, 2, config, fm.RULES, group)
    summary = fm._calibration_summary(scores, config)  # pyright: ignore[reportPrivateUsage]
    # Then the constant rule is not ranked, however occupied its bin
    assert scores.varies_within_fit == (False, True, True, True, True)
    assert "N" not in cast(list[str], summary["varying_rules_by_error"])
    assert summary["constant_rule_error_exactly_zero"] is True
    assert isinstance(summary["best_rule_is_least_calibrated_varying"], bool)


def test_non_converged_fits_are_retried_then_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given a count table and an optimizer that never reports convergence
    counts, config = _random_counts(13)
    real = fm._minimize  # pyright: ignore[reportPrivateUsage]

    def failing(
        rule: str, start: FloatArray, table: fm.CountTable, cfg: fm.ForagingConfig
    ) -> fm.RuleFit:
        return replace(real(rule, start, table, cfg), converged=False)

    monkeypatch.setattr(fm, "_minimize", failing)
    # When the rules are fitted
    # Then the failure is raised and not hidden
    with pytest.raises(fm.ForagingModelError, match="did not converge"):
        _ = fm.fit_rules(counts, config, rules=("T",))


def test_non_converged_first_start_is_replaced_by_a_converged_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given an optimizer that fails on its first call only
    counts, config = _random_counts(14)
    real = fm._minimize  # pyright: ignore[reportPrivateUsage]
    calls: list[int] = []

    def flaky(
        rule: str, start: FloatArray, table: fm.CountTable, cfg: fm.ForagingConfig
    ) -> fm.RuleFit:
        calls.append(1)
        fit = real(rule, start, table, cfg)
        return replace(fit, converged=False) if len(calls) == 1 else fit

    monkeypatch.setattr(fm, "_minimize", flaky)
    # When rule T is fitted
    fit = fm.fit_rules(counts, config, rules=("T",))["T"]
    # Then extra starts were used and the returned fit is converged
    assert fit.converged
    assert fit.retries == config.retry_starts


def test_at_bound_is_counted_for_every_rule() -> None:
    # Given a belief fit at its precision bound and a linear fit with a huge slope
    config = small_config()
    # When the flags are computed
    # Then both are reported
    at_cap = np.array([-1.0, config.precision_max, 1.0])
    assert fm._at_bound("B", at_cap, config)  # pyright: ignore[reportPrivateUsage]
    assert fm._at_bound("T", np.array([0.0, 40.0]), config)  # pyright: ignore[reportPrivateUsage]
    assert not fm._at_bound("T", np.array([0.0, 1.0]), config)  # pyright: ignore[reportPrivateUsage]


def test_forward_chaining_blocks_follow_session_order() -> None:
    # Given two animals with ten and six sessions
    session_animal = np.array([0] * 10 + [1] * 6, dtype=np.int64)
    # When sessions are cut into three blocks
    blocks = fm.forward_chaining_blocks(session_animal, 3)
    # Then blocks are contiguous in time and balanced within each animal
    assert blocks[:10].tolist() == [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert blocks[10:].tolist() == [0, 0, 1, 1, 2, 2]
    with pytest.raises(fm.ForagingModelError):
        _ = fm.forward_chaining_blocks(np.zeros(2, dtype=np.int64), 3)


def test_median_errors_require_a_common_environment_set() -> None:
    # Given two populated environments where one rule lacks a finite median
    observed = np.array([5.0, 6.0])
    patches = np.array([10.0, 12.0])
    predicted = np.tile(observed, (5, 1))
    predicted[2, 1] = np.nan
    # When the errors are summarized
    # Then the unequal environment sets are refused
    with pytest.raises(fm.ForagingModelError):
        _ = fm._median_errors(predicted, observed, patches)  # pyright: ignore[reportPrivateUsage]
    # And a common set is accepted
    summary = fm._median_errors(np.tile(observed, (5, 1)), observed, patches)  # pyright: ignore[reportPrivateUsage]
    assert cast(dict[str, dict[str, object]], summary)["N"]["environments"] == 2


def test_evaluation_reports_sensitivities_counts_and_spread() -> None:
    # Given a small table of three animals
    table = random_table(61, animals=3, sessions=6, patches=6, residence=(3.0, 12.0))
    config = small_config(
        folds=2,
        recovery_replicates=2,
        median_check_replicates=1,
        median_check_extension_s=4.0,
        sensitivity_prior_shapes=(1.0, 2.0),
        sensitivity_prior_rates_s=(1.0,),
    )
    # When the evaluation runs
    summary = fm.evaluate_foraging_models(table, config).summary
    # Then the counts other text needs are present
    counts = cast(dict[str, int], summary["counts"])
    assert counts["rules"] == 5
    assert counts["cue_lag_bins"] == 2
    assert counts["animals"] == 3
    assert counts["sessions"] == 18
    # And every sensitivity analysis is reported with a best rule and winner counts
    sensitivity = cast(dict[str, dict[str, object]], summary["sensitivity"])
    for name in ("residence_outliers_kept", "early_sessions_included"):
        assert sensitivity[name]["best_rule"] in fm.RULES
        winners = cast(dict[str, int], sensitivity[name]["animal_winner_counts"])
        assert sum(winners.values()) == 3
    assert sensitivity["forward_chaining"]["best_rule"] in fm.RULES
    grid = cast(list[dict[str, object]], sensitivity["belief_prior_grid"]["cells"])
    assert len(grid) == 2
    # And fit counts cover every rule and stage
    totals = cast(dict[str, dict[str, dict[str, int]]], summary["fit_counts"])["total"]
    assert set(totals["at_bound"]) == set(fm.RULES)
    # And the prior grid is a stage of its own, with fits of the belief rule only
    by_stage = cast(
        dict[str, dict[str, dict[str, dict[str, int]]]], summary["fit_counts"]
    )["by_stage"]
    other_cells = [cell for cell in grid if not cell["is_primary_prior"]]
    assert len(other_cells) == 1
    added = cast(dict[str, dict[str, int]], other_cells[0]["belief_fit_counts"])
    assert added["fits"]["B"] > 0
    assert by_stage["belief_prior_grid"]["fits"]["B"] == added["fits"]["B"]
    for rule in fm.RULES[:4]:
        assert by_stage["belief_prior_grid"]["fits"][rule] == 0
    # And the pooled grids and the continuous reference are stages of their own
    resolution = cast(
        list[dict[str, object]], sensitivity["belief_resolution"]["cells"]
    )
    assert [cell["levels"] for cell in resolution] == list(
        config.sensitivity_belief_levels
    )
    pooled_fits = sum(
        cast(dict[str, dict[str, int]], cell["belief_fit_counts"])["fits"]["B"]
        for cell in resolution
    )
    reference = cast(
        dict[str, dict[str, int]],
        sensitivity["belief_conjugate"]["belief_fit_counts"],
    )
    assert by_stage["belief_resolution"]["fits"]["B"] == pooled_fits > 0
    assert by_stage["belief_conjugate"]["fits"]["B"] == reference["fits"]["B"] > 0
    # And the totals include them, so B has exactly those fits more than the rest
    assert totals["fits"]["B"] - totals["fits"]["N"] == (
        added["fits"]["B"] + pooled_fits + reference["fits"]["B"]
    )
    # And the belief ledger names the file, the planned audit and the error against
    # the continuous posterior
    belief = cast(dict[str, object], summary["belief"])
    assert belief["native_calls_in_study"] == 0
    discretization = cast(dict[str, object], belief["discretization"])
    assert cast(float, discretization["worst_abs_per_s"]) < 1e-4
    # And recovery reports the replicate spread
    recovery = cast(dict[str, object], summary["recovery"])
    spread = cast(
        dict[str, dict[str, object]], recovery["share_recovered_by_replicate"]
    )
    assert len(cast(list[float], spread["N"]["values"])) == 2
    assert "simulated_median_check" in summary
    assert "posterior_predictive" not in summary


def test_grid_stage_counts_skip_the_primary_cell_and_refuse_unknown_rules() -> None:
    # Given a grid of a primary cell and one other cell
    def counts(fits: int) -> dict[str, dict[str, int]]:
        return {kind: {"B": fits} for kind in ("fits", "at_bound", "retried")}

    grid: dict[str, object] = {
        "cells": [
            {"is_primary_prior": True, "belief_fit_counts": counts(7)},
            {"is_primary_prior": False, "belief_fit_counts": counts(3)},
        ]
    }
    # When its stage counts are built
    stage = fm._grid_stage_counts(grid)  # pyright: ignore[reportPrivateUsage]
    # Then only the other cell adds fits, and the other rules hold zeros
    assert stage["fits"] == {"N": 0, "T": 0, "H": 0, "C": 0, "B": 3}
    # And a cell that names a rule outside the declared set is refused
    bad: dict[str, object] = {
        "cells": [
            {
                "is_primary_prior": False,
                "belief_fit_counts": {"fits": {"X": 1}, "at_bound": {}, "retried": {}},
            }
        ]
    }
    with pytest.raises(fm.ForagingModelError, match="unknown rule"):
        _ = fm._grid_stage_counts(bad)  # pyright: ignore[reportPrivateUsage]
