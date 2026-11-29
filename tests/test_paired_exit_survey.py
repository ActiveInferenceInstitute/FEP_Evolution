"""Discriminating controls for calibration of paired census observations."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from synthesis.paired_exit_survey import (
    DOUBLE_MISS,
    POSTERIOR_CASES,
    exact_paired_survey_witness,
)
from synthesis.paired_exit_survey_report import (
    load_paired_survey_evidence,
    paired_survey_values,
)
from synthesis.probability import FloatArray, ProbabilityError


def test_paired_law_hides_dependent_ascertainment() -> None:
    witness = exact_paired_survey_witness()
    independent: FloatArray = np.take(witness.evidence, [0], axis=0)
    dependent: FloatArray = np.take(witness.evidence, [1], axis=0)
    np.testing.assert_array_equal(independent, dependent)
    np.testing.assert_array_equal(witness.evidence[:, [5, 7]], 0.0)
    assert np.count_nonzero(witness.evidence) == POSTERIOR_CASES
    np.testing.assert_array_equal(witness.posterior[:, [5, 7]], 0.0)
    np.testing.assert_array_equal(witness.forecast[:, [5, 7]], 0.0)
    for index in range(2):
        assert witness.recovered_prevalence.item(0, index) == witness.prior.item(
            0, index + 2
        )
        assert witness.recovered_prevalence.item(
            1, index
        ) == witness.recovered_prevalence.item(0, index)
        assert witness.recovered_prevalence.item(1, index) != witness.prior.item(
            1, index + 2
        )
    assert witness.evidence.item(0, DOUBLE_MISS) == 37 / 64
    assert witness.forecast.item(0, DOUBLE_MISS, 1) == 69 / 148
    assert witness.forecast.item(1, DOUBLE_MISS, 1) == 77 / 148
    np.testing.assert_allclose(
        witness.forecast[:, 9, :], witness.forecast[:, DOUBLE_MISS, :]
    )
    # Each detected cause is certain in this design. The cause-blind positive
    # pair pools these fates and has the same probability in both mechanisms.
    assert witness.forecast.item(0, 4, 1) == 1
    assert witness.forecast.item(0, 8, 1) == 0
    assert witness.forecast.item(0, 12, 1) == pytest.approx(13 / 18)


def test_partial_identification_bounds_have_feasible_endpoint_detectors() -> None:
    witness = exact_paired_survey_witness()
    np.testing.assert_allclose(witness.loss_prevalence_bounds, [39 / 128, 57 / 128])
    np.testing.assert_allclose(witness.next_loss_bounds, [43 / 148, 79 / 148])
    for bound in range(2):
        trial = Fraction(witness.loss_prevalence_bounds.item(bound)).limit_denominator()
        prevalence = (trial, Fraction(9, 16) - trial)
        positive_cells = (Fraction(13, 128), Fraction(5, 128))
        conditional_positive = [
            cell / mass for cell, mass in zip(positive_cells, prevalence, strict=True)
        ]
        assert all(0 <= x <= Fraction(1, 3) for x in conditional_positive)
        missed_loss = prevalence[0] * (1 - 3 * conditional_positive[0])
        missed_fixation = prevalence[1] * (1 - 3 * conditional_positive[1])
        normalizer = Fraction(7, 16) + missed_loss + missed_fixation
        assert normalizer == Fraction(37, 64)
        forecast = (Fraction(43, 256) + missed_loss) / normalizer
        assert float(forecast) == pytest.approx(witness.next_loss_bounds.item(bound))


def test_paired_archive_replays_and_fails_closed_on_carrier_drift(
    tmp_path: Path,
) -> None:
    witness = exact_paired_survey_witness()
    archive = tmp_path / "paired.npz"
    np.savez_compressed(archive, allow_pickle=False, **witness.arrays)
    read_back = load_paired_survey_evidence(archive)
    values = {
        value.key: value.rendered for value in paired_survey_values(read_back, 22)
    }
    assert values["paired.native_posterior_calls"] == "22"
    assert values["paired.forecast_tv"] == "2/37"
    assert values["paired.loss_forecast_lower"] == "43/148"
    assert values["paired.loss_forecast_upper"] == "79/148"
    changed = witness.arrays
    wrong_carrier: FloatArray = np.zeros((1, 4), dtype=np.float64)
    np.savez_compressed(
        archive, allow_pickle=False, **(changed | {"prior": wrong_carrier})
    )
    with pytest.raises(ProbabilityError, match="Invalid paired survey evidence array"):
        _ = load_paired_survey_evidence(archive)
    np.savez_compressed(
        archive,
        allow_pickle=False,
        **(changed | {"forecast": changed["forecast"].astype(np.float32)}),
    )
    with pytest.raises(ProbabilityError, match="float64"):
        _ = load_paired_survey_evidence(archive)
    _ = changed.pop("next_loss_bounds")
    np.savez_compressed(archive, allow_pickle=False, **changed)
    with pytest.raises(ProbabilityError, match="unexpected array roster"):
        _ = load_paired_survey_evidence(archive)
