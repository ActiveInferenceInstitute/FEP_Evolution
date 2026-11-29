"""Independent hand calculations for the exact witnesses cited in the abstract."""

from fractions import Fraction

import numpy as np

from synthesis.active_inference import CategoricalModel
from synthesis.experiment import inherited_agents
from synthesis.paired_exit_survey import exact_paired_survey_witness
from synthesis.paired_exit_survey_report import forecast_decision_limits
from synthesis.report_tables import (
    FAMILY_WITNESS,
    FIXATION_DEADLINE,
    fixation_conditioning_laws,
    same_parent_probability,
)


def test_fixation_ascertainment_matches_the_weighted_binomial_row() -> None:
    # Given the Binomial(3, 1/3) row weighted by j/3 and by (j/3)^3 by hand.
    laws = {label: rest for label, *rest in fixation_conditioning_laws()}
    # Then evidence and conditional mean frequency follow for each sampling rule.
    assert laws["Every cohort"][1:] == [Fraction(1), Fraction(1, 3)]
    assert laws["Eventual fixation"][1:] == [Fraction(1, 3), Fraction(5, 9)]
    deadline, evidence, mean = laws[f"Fixation by generation {FIXATION_DEADLINE}"]
    assert deadline == tuple(Fraction(n, 29) for n in (0, 4, 16, 9))
    assert (evidence, mean) == (Fraction(29, 243), Fraction(21, 29))


def test_shared_report_law_limits_any_single_loss_forecast() -> None:
    # Given two observationally equivalent models with forecasts 69/148 and 77/148.
    limits = {
        name: Fraction(value).limit_denominator(10_000)
        for name, value, _ in forecast_decision_limits(exact_paired_survey_witness())
    }
    # Then half the gap and half the sharp interval bound the minimax error.
    assert limits["two_model_minimax_error"] == Fraction(1, 37)
    assert limits["interval_minimax_error"] == Fraction(18, 148)
    assert limits["fixation_overlap"] == Fraction(5, 128)
    assert limits["fixation_no_overlap"] == Fraction(123, 128)


def test_reversed_sensory_type_interchanges_hidden_state_columns() -> None:
    # Given an asymmetric two-cue likelihood with cue rows and state columns.
    model = CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.array([[0.8, 0.3], [0.2, 0.7]])[:, :, None],
        [0.5, 0.5],
        (0.4, 0.6),
    )
    matched, uninformative, reversed_type = inherited_agents(model)
    # Then reversal swaps columns, which differs from swapping the cue rows.
    np.testing.assert_array_equal(matched.A, [[0.9, 0.2], [0.1, 0.8]])
    np.testing.assert_array_equal(uninformative.A, np.full((2, 2), 0.5))
    np.testing.assert_array_equal(reversed_type.A, [[0.2, 0.9], [0.8, 0.1]])
    assert not np.array_equal(reversed_type.A, matched.A[::-1, :])


def test_three_slot_statistic_separates_families_with_equal_pair_probability() -> None:
    # Given family vectors (3,1,1,1) and (2,2,2,0) in a census of six.
    skewed, even = FAMILY_WITNESS
    # Then 6/30 pairs coincide while 6/120 and 0 triples do not.
    assert same_parent_probability(skewed, 2) == Fraction(1, 5)
    assert same_parent_probability(even, 2) == Fraction(1, 5)
    assert same_parent_probability(skewed, 3) == Fraction(1, 20)
    assert same_parent_probability(even, 3) == 0
    # And independent enumeration over ordered distinct slots agrees.
    slots = [parent for parent, size in enumerate(skewed) for _ in range(size)]
    triples = [
        (a, b, c)
        for a in range(6)
        for b in range(6)
        for c in range(6)
        if len({a, b, c}) == 3
    ]
    shared = sum(slots[a] == slots[b] == slots[c] for a, b, c in triples)
    assert Fraction(shared, len(triples)) == Fraction(1, 20)
