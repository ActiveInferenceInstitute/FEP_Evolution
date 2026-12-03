"""The foraging belief state is an authored, discretized GNN file."""

import os
from dataclasses import replace
from hashlib import sha256
from math import exp
from pathlib import Path

import numpy as np
import pytest

from synthesis import foraging_models as fm
from synthesis.foraging_belief import (
    BELIEF_MODEL,
    MODELS,
    TABLE_TOLERANCE,
    BeliefDesign,
    count_emission,
    level_grid,
    load_belief_model,
    load_generated_belief,
    prior_masses,
)
from synthesis.foraging_records import IntArray, load_patch_table
from synthesis.gnn_audit import MODELS as AUDITED_MODELS
from synthesis.gnn_audit_foraging import audit_foraging_belief
from synthesis.gnn_runtime import reset_session
from synthesis.probability import FloatArray, ProbabilityError
from synthesis.source_admission import UpstreamError
from synthesis.upstream import inspect_gnn_model

ROOT = Path(__file__).resolve().parents[1]
CONFIG = fm.load_foraging_config(ROOT / "config/foraging.json")
DESIGN = fm.belief_design(CONFIG)


def grid_rows() -> fm.Rows:
    """Bin index and reward count pairs a stay can reach at up to two rewards a bin."""
    pairs = [(k, n) for k in range(104) for n in range(min(27, 2 * k + 1))]
    k = np.array([pair[0] for pair in pairs], dtype=np.int64)
    n = np.array([pair[1] for pair in pairs], dtype=np.int64)
    zeros = np.zeros_like(k)
    return fm.Rows(k=k, n=n, since=zeros, cue1=zeros, cue2=zeros)


def test_committed_file_is_exactly_what_the_configuration_implies() -> None:
    assert DESIGN.render().encode("utf-8") == (MODELS / BELIEF_MODEL).read_bytes()
    assert (MODELS / BELIEF_MODEL).parent == AUDITED_MODELS


def test_canonical_tables_agree_with_the_scipy_calculations() -> None:
    designs = (
        DESIGN,
        *(
            replace(DESIGN, levels=levels)
            for levels in CONFIG.sensitivity_belief_levels
        ),
        *(
            replace(DESIGN, shape=shape, rate_s=rate)
            for shape in CONFIG.sensitivity_prior_shapes
            for rate in CONFIG.sensitivity_prior_rates_s
        ),
    )
    for design in designs:
        emission, prior = design._serialization_tables()  # pyright: ignore[reportPrivateUsage]
        np.testing.assert_allclose(
            emission, design.emission, rtol=0.0, atol=TABLE_TOLERANCE
        )
        np.testing.assert_allclose(prior, design.prior, rtol=0.0, atol=TABLE_TOLERANCE)


def test_levels_are_recovered_from_the_extracted_emission() -> None:
    model = load_belief_model(DESIGN)
    np.testing.assert_allclose(model.nodes, DESIGN.nodes, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(model.prior, DESIGN.prior, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(model.emission.sum(axis=0), 1.0, rtol=0.0, atol=1e-12)
    assert model.file == "models/foraging_belief.md"
    assert model.file_sha256 == sha256((MODELS / BELIEF_MODEL).read_bytes()).hexdigest()
    ledger = model.summary()
    assert ledger["file_sha256"] == model.file_sha256
    assert ledger["transition"] == "identity"
    assert (model.levels, model.classes) == (
        CONFIG.belief_levels,
        CONFIG.belief_count_classes,
    )


def test_file_passes_strict_extraction_with_declared_ontology_labels() -> None:
    metadata = inspect_gnn_model(MODELS / BELIEF_MODEL, Path(os.environ["GNN_ROOT"]))
    assert (metadata.num_states, metadata.num_observations, metadata.num_actions) == (
        CONFIG.belief_levels,
        CONFIG.belief_count_classes,
        1,
    )
    assert metadata.ontology_mapping["A"] == "LikelihoodMapping"
    assert metadata.ontology_mapping["D"] == "Prior"
    assert metadata.model_sha256 == load_belief_model(DESIGN).file_sha256


def test_prior_masses_sum_to_one_for_every_declared_prior() -> None:
    nodes = DESIGN.nodes
    for shape in CONFIG.sensitivity_prior_shapes:
        for rate in CONFIG.sensitivity_prior_rates_s:
            mass = prior_masses(nodes, shape, rate)
            assert float(mass.sum()) == pytest.approx(1.0, abs=1e-12)
            assert bool(np.all(mass > 0.0))


def test_discretized_estimate_tracks_the_gamma_posterior_closely() -> None:
    rows = grid_rows()
    reference = CONFIG.model_copy(update={"belief_posterior": "conjugate"})
    worst_abs = worst_rel = 0.0
    for tau in (*CONFIG.tau_bounds_s, *CONFIG.tau_starts_s):
        estimate, _ = fm._rate_and_slope(rows, tau, CONFIG)  # pyright: ignore[reportPrivateUsage]
        exact, _ = fm._rate_and_slope(rows, tau, reference)  # pyright: ignore[reportPrivateUsage]
        gap: FloatArray = np.abs(estimate - exact)
        relative: FloatArray = gap / exact
        worst_abs = max(worst_abs, float(np.max(gap)))
        worst_rel = max(worst_rel, float(np.max(relative)))
    assert worst_abs < 1e-5
    assert worst_rel < 1e-4


def test_a_posterior_beyond_the_top_level_is_refused_unless_it_has_decayed() -> None:
    zeros = np.zeros(1, dtype=np.int64)
    reached = fm.Rows(
        k=np.array([1], dtype=np.int64),
        n=np.array([100], dtype=np.int64),
        since=zeros,
        cue1=zeros,
        cue2=zeros,
    )
    with pytest.raises(ProbabilityError, match="top rate level"):
        _ = fm._rate_and_slope(reached, 8.0, CONFIG)  # pyright: ignore[reportPrivateUsage]
    decayed = fm.Rows(
        k=np.array([100], dtype=np.int64),
        n=np.array([100], dtype=np.int64),
        since=zeros,
        cue1=zeros,
        cue2=zeros,
    )
    estimate, _ = fm._rate_and_slope(decayed, 0.25, CONFIG)  # pyright: ignore[reportPrivateUsage]
    assert estimate.item(0) < 1e-80


def test_conjugate_reference_equals_the_closed_form_gamma_moments() -> None:
    rows = grid_rows()
    reference = CONFIG.model_copy(update={"belief_posterior": "conjugate"})
    estimate, _ = fm._rate_and_slope(rows, 8.0, reference)  # pyright: ignore[reportPrivateUsage]
    elapsed: FloatArray = rows.k.astype(np.float64) * CONFIG.bin_width_s
    exact = fm.current_rate_estimate(
        rows.n.astype(np.float64),
        elapsed,
        8.0,
        CONFIG.prior_shape,
        CONFIG.prior_rate_s,
    )
    np.testing.assert_allclose(estimate, exact, rtol=1e-13, atol=0.0)


def test_analytic_slope_matches_a_finite_difference_of_the_estimate() -> None:
    rows = grid_rows()
    tau, step = 6.0, 1e-5
    _, slope = fm._rate_and_slope(rows, tau, CONFIG)  # pyright: ignore[reportPrivateUsage]
    up, _ = fm._rate_and_slope(rows, tau * exp(step), CONFIG)  # pyright: ignore[reportPrivateUsage]
    down, _ = fm._rate_and_slope(rows, tau * exp(-step), CONFIG)  # pyright: ignore[reportPrivateUsage]
    np.testing.assert_allclose(slope, (up - down) / (2 * step), rtol=1e-6, atol=1e-9)


def test_the_study_posterior_equals_the_log_form_on_the_real_decisions() -> None:
    # Given the belief and every distinct decision of the committed table
    model = load_belief_model(DESIGN)
    table = load_patch_table(ROOT / "data/empirical/webb2025_patches.npz")
    rows = fm.compress(fm.prepare_design(table, CONFIG).decisions).rows
    for tau in (0.25, 3.0, 500.0):
        elapsed = rows.k.astype(np.float64) * CONFIG.bin_width_s
        exposure: FloatArray = tau * (1.0 - np.exp(-elapsed / tau))
        count = rows.n.astype(np.float64)
        # When the posterior is computed directly and through logarithms
        direct = model.posterior(count, exposure)
        logged: FloatArray = np.exp(model.log_posterior(count, exposure))
        # Then the two agree to rounding and each row is a distribution
        np.testing.assert_allclose(direct, logged, rtol=1e-9, atol=1e-15)
        np.testing.assert_allclose(direct.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)


def test_sequential_bayes_on_the_emission_telescopes_to_the_closed_form() -> None:
    model = load_belief_model(DESIGN)
    tau, width = 5.0, CONFIG.bin_width_s
    counts = [0, 1, 0, 2, 0, 0, 1]
    belief: FloatArray = model.prior.copy()
    reward, exposure = 0, 0.0
    for k, count in enumerate(counts):
        rows = np.array([float(reward)])
        closed: FloatArray = np.exp(
            model.log_posterior(rows, np.array([exposure]))
        ).reshape(-1)
        np.testing.assert_allclose(belief, closed, rtol=1e-9, atol=1e-15)
        low = tau * (1.0 - exp(-k * width / tau))
        high = tau * (1.0 - exp(-(k + 1) * width / tau))
        table = count_emission(model.nodes, high - low, model.classes)
        likelihood: FloatArray = table[count : count + 1].reshape(-1)
        belief = belief * likelihood
        belief = belief / belief.sum()
        reward += count
        exposure = high


def test_reference_exposure_returns_the_authored_emission() -> None:
    model = load_belief_model(DESIGN)
    np.testing.assert_allclose(
        count_emission(model.nodes, model.exposure_s, model.classes),
        model.emission,
        rtol=0.0,
        atol=1e-12,
    )


def test_prior_override_replaces_d_alone_and_matches_the_generator() -> None:
    model = load_belief_model(DESIGN)
    other = model.with_prior(2.0, 0.5)
    assert other.prior_overridden and not model.prior_overridden
    np.testing.assert_array_equal(other.nodes, model.nodes)
    np.testing.assert_array_equal(other.emission, model.emission)
    np.testing.assert_allclose(
        other.prior, prior_masses(model.nodes, 2.0, 0.5), rtol=0.0, atol=1e-15
    )
    same = fm.belief_for(CONFIG)
    assert not same.prior_overridden
    cell = fm.belief_for(CONFIG.model_copy(update={"prior_shape": 2.0}))
    assert cell.prior_overridden
    with pytest.raises(ProbabilityError, match="prior needs positive"):
        _ = model.with_prior(0.0, 1.0)


def test_generated_grids_pass_the_same_extraction_and_checks() -> None:
    for levels in CONFIG.sensitivity_belief_levels:
        model = load_generated_belief(replace(DESIGN, levels=levels))
        assert model.levels == levels
        assert model.file == "generated from the declared design"
        assert float(model.prior.sum()) == pytest.approx(1.0, abs=1e-14)
        assert bool(np.all(np.diff(model.nodes) > 0.0))
        np.testing.assert_allclose(
            model.emission.sum(axis=0), 1.0, rtol=0.0, atol=1e-12
        )
    # And the authored size reproduces the committed bytes
    same = load_generated_belief(DESIGN)
    assert same.file_sha256 == load_belief_model(DESIGN).file_sha256


def test_estimates_converge_as_the_grid_is_refined() -> None:
    rows = grid_rows()
    exact = CONFIG.model_copy(update={"belief_posterior": "conjugate"})
    truth, _ = fm._rate_and_slope(rows, 8.0, exact)  # pyright: ignore[reportPrivateUsage]
    gaps: list[float] = []
    for levels in sorted((*CONFIG.sensitivity_belief_levels, CONFIG.belief_levels)):
        grid = CONFIG.model_copy(update={"belief_levels": levels})
        estimate, _ = fm._rate_and_slope(rows, 8.0, grid)  # pyright: ignore[reportPrivateUsage]
        gaps.append(float(np.max(np.abs(estimate - truth) / truth)))
    assert gaps[0] > gaps[1] > 0.0
    assert gaps[0] > 100.0 * gaps[1]
    assert max(gaps[1:]) < 1e-5


def test_the_error_floor_of_fine_grids_is_set_by_the_lower_rate_bound() -> None:
    # Given a long decay constant, where the posterior sits near the lower bound
    rows = grid_rows()
    exact = CONFIG.model_copy(update={"belief_posterior": "conjugate"})
    tau = 500.0
    truth, _ = fm._rate_and_slope(rows, tau, exact)  # pyright: ignore[reportPrivateUsage]
    elapsed = rows.k.astype(np.float64) * CONFIG.bin_width_s
    decay: FloatArray = np.exp(-elapsed / tau)
    exposure: FloatArray = tau * (1.0 - decay)
    count = rows.n.astype(np.float64)
    errors: dict[tuple[int, float], float] = {}
    # When the grid is refined, and when the lower bound is lowered
    for levels, low in ((192, DESIGN.low), (384, DESIGN.low), (192, DESIGN.low / 10)):
        model = load_generated_belief(replace(DESIGN, levels=levels, low=low))
        mean, _ = model.moments(count, exposure, decay)
        errors[(levels, low)] = float(np.max(np.abs(decay * mean - truth) / truth))
    # Then refining the grid leaves the error where it was and the bound removes it
    finer = errors[(384, DESIGN.low)]
    assert finer > 0.5 * errors[(192, DESIGN.low)]
    assert errors[(192, DESIGN.low / 10)] < 0.1 * errors[(192, DESIGN.low)]


def edited(tmp_path: Path, old: str, new: str) -> Path:
    text = (MODELS / BELIEF_MODEL).read_text()
    assert old in text
    _ = (tmp_path / "edited.md").write_text(text.replace(old, new, 1))
    return tmp_path


def test_a_changed_prior_is_refused(tmp_path: Path) -> None:
    prior = (MODELS / BELIEF_MODEL).read_text().split("\nD = [", 1)[1].split("]", 1)[0]
    first, second = prior.split(", ")[:2]
    text = (MODELS / BELIEF_MODEL).read_text()
    _ = (tmp_path / "edited.md").write_text(
        text.replace(f"D = [{first}, {second}", f"D = [{second}, {first}", 1)
    )
    with pytest.raises(UpstreamError, match="discretized prior"):
        _ = load_belief_model(DESIGN, "edited.md", models_dir=tmp_path)


def test_a_different_grid_is_refused(tmp_path: Path) -> None:
    other = replace(DESIGN, high=DESIGN.high * 2.0)
    _ = (tmp_path / "edited.md").write_text(other.render())
    with pytest.raises(UpstreamError, match="declared grid"):
        _ = load_belief_model(DESIGN, "edited.md", models_dir=tmp_path)


def test_model_outside_the_models_directory_or_symlinked_is_refused(
    tmp_path: Path,
) -> None:
    for name in ("../README.md", "absent.md"):
        with pytest.raises(UpstreamError, match="regular file"):
            _ = load_belief_model(DESIGN, name)
    (tmp_path / "link.md").symlink_to(MODELS / BELIEF_MODEL)
    with pytest.raises(UpstreamError, match="regular file"):
        _ = load_belief_model(DESIGN, "link.md", models_dir=tmp_path)


def test_emission_refuses_the_overflow_class_and_bad_designs() -> None:
    nodes = level_grid(8, 0.1, 10.0)
    with pytest.raises(ProbabilityError, match="three classes"):
        _ = count_emission(nodes, 0.5, 2)
    with pytest.raises(ProbabilityError, match="two levels"):
        _ = level_grid(1, 0.1, 10.0)
    design = BeliefDesign(8, 0.1, 10.0, 4, 0.5, 1.0, 1.0)
    assert design.emission.shape == (4, 8)


def test_configuration_refuses_a_sweep_that_repeats_the_authored_grid() -> None:
    with pytest.raises(ValueError, match="differ from the authored"):
        _ = fm.ForagingConfig.model_validate(
            {**CONFIG.model_dump(), "sensitivity_belief_levels": (96,)}
        )
    with pytest.raises(ValueError, match="bounds"):
        _ = fm.ForagingConfig.model_validate(
            {**CONFIG.model_dump(), "belief_rate_bounds_per_s": (2.0, 1.0)}
        )


def test_audit_sample_is_seeded_and_covers_every_animal() -> None:
    table = load_patch_table(ROOT / "data/empirical/webb2025_patches.npz")
    frame = fm.build_frame(table, CONFIG)
    first = fm.audit_stays(frame, CONFIG)
    np.testing.assert_array_equal(first, fm.audit_stays(frame, CONFIG))
    animals = np.take(frame.animal, first)
    counts: IntArray = np.bincount(animals)
    assert counts.size == int(frame.session_animal.max()) + 1
    assert bool(np.all(np.equal(counts, CONFIG.native_audit_stays_per_animal)))
    assert np.unique(first).size == first.size
    greedy = CONFIG.model_copy(update={"native_audit_stays_per_animal": 10**6})
    with pytest.raises(fm.ForagingModelError, match="fewer stays"):
        _ = fm.audit_stays(frame, greedy)


def test_native_posterior_agrees_with_the_closed_form_in_every_animal() -> None:
    root = Path(os.environ["GNN_ROOT"])
    reset_session(root)
    path = MODELS / BELIEF_MODEL
    metadata = inspect_gnn_model(path, root)
    audit = audit_foraging_belief(path, root, metadata)
    report = audit.report
    table = load_patch_table(ROOT / "data/empirical/webb2025_patches.npz")
    frame = fm.build_frame(table, CONFIG)
    stays = fm.audit_stays(frame, CONFIG)
    expected = fm.planned_calls(frame, stays)
    assert report.semantics == "categorical_pomdp"
    assert report.posterior_error < CONFIG.native_audit_tolerance
    assert report.execution.posterior_calls >= expected + report.posterior_cases
    arrays = dict(audit.arrays)
    assert float(arrays["stay_native_calls"].sum()) == expected
    assert np.unique(np.take(frame.animal, stays)).size == (
        int(frame.session_animal.max()) + 1
    )
    assert float(arrays["stay_belief_gap"].max()) < CONFIG.native_audit_tolerance
    assert float(arrays["stay_rate_gap"].max()) < CONFIG.native_audit_tolerance
    reset_session()


def test_ledger_records_the_path_and_the_planned_native_calls() -> None:
    table = load_patch_table(ROOT / "data/empirical/webb2025_patches.npz")
    frame = fm.build_frame(table, CONFIG)
    ledger = fm.belief_ledger(frame, CONFIG, 0)
    assert ledger["native_calls_in_study"] == 0
    assert ledger["max_bin_count"] == fm.max_bin_count(frame)
    assert fm.max_bin_count(frame) < CONFIG.belief_count_classes - 1
    assert ledger["inference_path"] == "closed form on the extracted tables"
    audit = ledger["native_audit"]
    assert isinstance(audit, dict)
    stays = fm.audit_stays(frame, CONFIG)
    assert audit["native_calls"] == fm.planned_calls(frame, stays)
    changed = CONFIG.model_copy(update={"belief_levels": 48})
    with pytest.raises(fm.ForagingModelError, match="authored belief"):
        _ = fm.belief_ledger(frame, changed, 0)


def test_a_recorded_bin_in_the_overflow_class_is_refused() -> None:
    table = load_patch_table(ROOT / "data/empirical/webb2025_patches.npz")
    frame = fm.build_frame(table, CONFIG)
    most = fm.max_bin_count(frame)
    assert most > 0
    fm.check_bin_counts(frame, CONFIG)
    # Declaring the overflow class at or below the busiest recorded bin refuses it.
    tight = CONFIG.model_copy(update={"belief_count_classes": most + 1})
    with pytest.raises(fm.ForagingModelError, match="overflow class"):
        fm.check_bin_counts(frame, tight)
    with pytest.raises(fm.ForagingModelError, match="overflow class"):
        _ = fm.prepare_design(table, tight)
    reference = tight.model_copy(update={"belief_posterior": "conjugate"})
    assert fm.prepare_design(table, reference).frame.patches == frame.patches


def test_study_measures_no_native_posterior_call() -> None:
    from synthesis.gnn_audit_types import execution_count

    table = load_patch_table(ROOT / "data/empirical/webb2025_patches.npz")
    config = CONFIG.model_copy(
        update={"folds": 2, "recovery_replicates": 0, "median_check_replicates": 1}
    )
    belief = fm.belief_for(config)
    before = execution_count(belief.identity)
    design = fm.prepare_design(table, config)
    stays = fm.audit_stays(design.frame, config)
    assert fm.planned_calls(design.frame, stays) > 0
    assert execution_count(belief.identity) == before


def test_receipt_check_requires_the_retained_native_stay_conditioning(
    tmp_path: Path,
) -> None:
    from pydantic import TypeAdapter

    from synthesis.gnn_audit_types import ModelAuditReport
    from synthesis.model_audit_receipt import (
        ModelAuditReceipt,
        StayPlan,
        check_stay_audit,
    )

    root = Path(os.environ["GNN_ROOT"])
    reset_session(root)
    path = MODELS / BELIEF_MODEL
    audit = audit_foraging_belief(path, root, inspect_gnn_model(path, root))
    reset_session()
    receipt = ModelAuditReceipt.model_validate_json(
        TypeAdapter(ModelAuditReport).dump_json(audit.report)
    )
    arrays = dict(audit.arrays)
    archive = tmp_path / "foraging_belief.npz"
    np.savez_compressed(archive, allow_pickle=False, **arrays)
    frame = fm.build_frame(
        load_patch_table(ROOT / "data/empirical/webb2025_patches.npz"), CONFIG
    )
    ledger = fm.belief_ledger(frame, CONFIG, 0)
    plan = StayPlan.model_validate(ledger["native_audit"])
    check_stay_audit(archive, receipt, plan)
    # The archive is judged against the ledger's plan, not against itself.
    for update in (
        {"stays": plan.stays + 1},
        {"native_calls": plan.native_calls + 1},
        {"stays_per_animal": plan.stays_per_animal + 1},
        {"decay_constants_s": plan.decay_constants_s[1:]},
    ):
        with pytest.raises(RuntimeError, match="native stay conditioning"):
            check_stay_audit(archive, receipt, plan.model_copy(update=update))
    # An audit without its stay conditioning is refused, however many calls it has.
    bare = {
        name: values for name, values in arrays.items() if not name.startswith("stay_")
    }
    np.savez_compressed(tmp_path / "bare.npz", allow_pickle=False, **bare)
    with pytest.raises(KeyError):
        check_stay_audit(tmp_path / "bare.npz", receipt, plan)
    for name, bad in (
        ("stay_native_calls", np.zeros_like(arrays["stay_native_calls"])),
        ("stay_belief_gap", arrays["stay_belief_gap"] + 1e-6),
        ("stay_rate_gap", arrays["stay_rate_gap"] + 1e-6),
    ):
        np.savez_compressed(
            tmp_path / "bad.npz", allow_pickle=False, **(arrays | {name: bad})
        )
        with pytest.raises(RuntimeError, match="native stay conditioning"):
            check_stay_audit(tmp_path / "bad.npz", receipt, plan)
    short = receipt.model_copy(
        update={
            "execution": receipt.execution.model_copy(update={"posterior_calls": 30})
        }
    )
    with pytest.raises(RuntimeError, match="native stay conditioning"):
        check_stay_audit(archive, short, plan)
