"""Reference conditioning, authored-layout parsing and the generated contrast reading."""

from copy import deepcopy
from typing import cast

import numpy as np
import pytest

from synthesis.gnn_runtime import condition_loglikelihood
from synthesis.probability import FloatArray, ProbabilityError
from synthesis.source_lineage import ROOT
from synthesis.synaptic_config import (
    JSONValue,
    SynapticConfig,
    load_synaptic_layout,
    parse_authored_layout,
)
from synthesis.synaptic_crossed import (
    contrast_reading,
    crossed_values,
    run_synaptic_crossed,
)
from synthesis.synaptic_replay import (
    REPLAY_ABS,
    check_replayed,
    expected_posterior_calls,
    summaries_agree,
)
from synthesis.synaptic_study import (
    Conditioner,
    exact_conditioner,
    run_synaptic_study,
)
from tests.replay_fixtures import synaptic_reference

CONFIG = SynapticConfig(cycles=3, time_samples=12, waves=1, replicates=2)
SUPPORTED: dict[str, JSONValue] = {
    "heldout": {
        "effects": {
            "contacts": {"mean": 200.0, "se": 20.0},
            "precision": {"mean": 1000.0, "se": 30.0},
            "interaction": {"mean": 300.0, "se": 50.0},
        }
    },
    "target": {
        "effects": {
            "contacts": {"mean": -900.0, "se": 300.0},
            "precision": {"mean": -2400.0, "se": 800.0},
            "interaction": {"mean": -1200.0, "se": 460.0},
        }
    },
}


def test_reference_conditioner_is_the_bayes_update() -> None:
    prior: FloatArray = np.array([0.2, 0.3, 0.5])
    log_likelihood: FloatArray = np.array([-1.0, -2.0, -0.5])
    posterior, evidence = exact_conditioner(prior, log_likelihood, "0" * 64)
    joint = prior * np.exp(log_likelihood)
    np.testing.assert_allclose(posterior, joint / joint.sum(), rtol=1e-14)
    assert evidence == pytest.approx(float(np.log(joint.sum())), abs=1e-14)
    with pytest.raises(ProbabilityError):
        _ = exact_conditioner(prior, log_likelihood, "short")


def test_reference_conditioner_agrees_with_the_native_runner_study() -> None:
    # Given: the same short designs run through the GNN runner and the reference
    native = run_synaptic_crossed(CONFIG)
    layout = load_synaptic_layout()
    reference = run_synaptic_crossed(
        CONFIG, authored=layout, condition=exact_conditioner
    )
    # Then: decisions are identical and scores agree to round-off
    for name in ("assignments", "relocation_mask", "relocation_proposals"):
        np.testing.assert_array_equal(native.arrays[name], reference.arrays[name])
    for name in ("heldout_logscore", "target_logscore", "log_precision"):
        np.testing.assert_allclose(
            native.arrays[name], reference.arrays[name], rtol=1e-9, atol=1e-9
        )
    paired = run_synaptic_study(CONFIG)
    paired_reference = run_synaptic_study(
        CONFIG, authored=layout, condition=exact_conditioner
    )
    np.testing.assert_allclose(
        paired.arrays["heldout_logscore"],
        paired_reference.arrays["heldout_logscore"],
        rtol=1e-9,
        atol=1e-9,
    )


def test_authored_layout_text_parses_to_the_gnn_extracted_layout() -> None:
    # Given
    source = (ROOT / "models/synaptic_sequence.md").read_text(encoding="utf-8")
    # When
    local = parse_authored_layout(source)
    native, _ = load_synaptic_layout()
    # Then
    assert local == native


@pytest.mark.parametrize(
    "broken",
    [
        "## ModelName\nonly\n",
        (
            "## InitialParameterization\nD = [0.2,0.2,0.2,0.2,0.2]\nD = [0.2,0.2,0.2,0.2,0.2]\n"
        ),
        "## InitialParameterization\nD = not a list\n",
        "## InitialParameterization\nD = [0.2,0.2,0.2,0.2,0.2]\n",
    ],
)
def test_incomplete_or_ambiguous_authored_layout_is_rejected(broken: str) -> None:
    with pytest.raises((ProbabilityError, ValueError)):
        _ = parse_authored_layout(broken)


def test_reading_is_stated_only_when_both_main_effects_have_the_stated_signs() -> None:
    assert contrast_reading(SUPPORTED) == (
        "the gains in own-sensor prediction from relocation and adaptation "
        "coincide with losses on the common target"
    )


@pytest.mark.parametrize("effect", ["contacts", "precision"])
@pytest.mark.parametrize("score", ["heldout", "target"])
def test_reading_raises_when_a_sign_or_its_clearance_is_lost(
    score: str, effect: str
) -> None:
    flipped = deepcopy(SUPPORTED)
    block = cast(dict[str, dict[str, dict[str, float]]], flipped)[score]["effects"][
        effect
    ]
    block["mean"] = -block["mean"]
    with pytest.raises(ProbabilityError, match=effect):
        _ = contrast_reading(flipped)
    noisy = deepcopy(SUPPORTED)
    cast(dict[str, dict[str, dict[str, float]]], noisy)[score]["effects"][effect][
        "se"
    ] = 10_000.0
    with pytest.raises(ProbabilityError, match=effect):
        _ = contrast_reading(noisy)


def test_registry_carries_the_generated_reading_for_the_configured_run() -> None:
    _, crossed = synaptic_reference()
    values = {value.key: value.rendered for value in crossed_values(crossed)}
    assert values["crossed.reading"] == contrast_reading(crossed.summary)


def test_summary_comparison_is_exact_on_structure_and_tolerant_on_floats() -> None:
    expected: JSONValue = {"a": [1.0, 2], "b": "text", "c": True}
    assert summaries_agree(expected, {"a": [1.0 + 1e-14, 2], "b": "text", "c": True})
    assert not summaries_agree(expected, {"a": [1.0 + 1e-6, 2], "b": "text", "c": True})
    assert not summaries_agree(expected, {"a": [1.0, 2], "b": "text"})
    assert not summaries_agree(expected, {"a": [1.0, 2], "b": "other", "c": True})
    assert not summaries_agree(expected, {"a": [1.0, 3], "b": "text", "c": True})
    assert not summaries_agree(expected, {"a": [1.0, 2], "b": "text", "c": 1})


def _counting() -> tuple[Conditioner, list[int]]:
    calls = [0]

    def condition(
        prior: FloatArray, log_likelihood: FloatArray, fingerprint: str
    ) -> tuple[FloatArray, float]:
        calls[0] += 1
        return condition_loglikelihood(prior, log_likelihood, fingerprint)

    return condition, calls


def test_native_rerun_is_deterministic_and_within_tolerance_of_the_reference() -> None:
    # Given: a short design run twice natively and once with the closed form
    layout = load_synaptic_layout()
    first = run_synaptic_crossed(CONFIG, authored=layout)
    second = run_synaptic_crossed(CONFIG, authored=layout)
    reference = run_synaptic_crossed(
        CONFIG, authored=layout, condition=exact_conditioner
    )
    # Then: the runner returns identical bytes and the replay admits the reference
    for name, value in first.arrays.items():
        np.testing.assert_array_equal(value, second.arrays[name])
    check_replayed("crossed", first.arrays, reference.arrays)
    check_replayed("crossed", reference.arrays, first.arrays)


@pytest.mark.parametrize(
    ("name", "edit", "accepted"),
    [
        ("heldout_logscore", 0.1 * REPLAY_ABS, True),
        ("heldout_logscore", 1e-6, False),
        ("target_logscore", -1e-6, False),
        ("log_precision", 1e-6, False),
    ],
)
def test_replay_tolerance_admits_round_off_and_nothing_larger(
    name: str, edit: float, accepted: bool
) -> None:
    # Given: a run and a copy with one cell moved by the stated amount
    result = run_synaptic_crossed(CONFIG, authored=load_synaptic_layout())
    moved = {key: value.copy() for key, value in result.arrays.items()}
    moved[name][(0,) * moved[name].ndim] += edit
    # Then
    if accepted:
        check_replayed("crossed", moved, result.arrays)
    else:
        with pytest.raises(RuntimeError, match=f"crossed {name} does not replay"):
            check_replayed("crossed", moved, result.arrays)


@pytest.mark.parametrize("name", ["assignments", "relocation_mask", "true_phase"])
def test_replay_requires_decisions_and_labels_exactly(name: str) -> None:
    result = run_synaptic_crossed(CONFIG, authored=load_synaptic_layout())
    moved = {key: value.copy() for key, value in result.arrays.items()}
    moved[name][(0,) * moved[name].ndim] += 1e-12
    with pytest.raises(RuntimeError, match=f"crossed {name} does not replay"):
        check_replayed("crossed", moved, result.arrays)


def test_replay_rejects_a_changed_roster_or_shape() -> None:
    result = run_synaptic_crossed(CONFIG, authored=load_synaptic_layout())
    short = {k: v for k, v in result.arrays.items() if k != "target_logscore"}
    with pytest.raises(RuntimeError, match="roster"):
        check_replayed("crossed", short, result.arrays)
    wrong = {**result.arrays, "target_logscore": result.arrays["target_logscore"][:1]}
    with pytest.raises(RuntimeError, match="wrong shape"):
        check_replayed("crossed", wrong, result.arrays)


def test_rerun_makes_one_native_posterior_call_per_conditioning_step() -> None:
    # Given: both studies run through a counting wrapper of the native runner
    layout = load_synaptic_layout()
    condition, calls = _counting()
    _ = run_synaptic_study(CONFIG, authored=layout, condition=condition)
    _ = run_synaptic_crossed(CONFIG, authored=layout, condition=condition)
    # Then: the total is the count that the production receipt must bind
    assert calls[0] == expected_posterior_calls(CONFIG)
