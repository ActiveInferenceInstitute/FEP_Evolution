"""Discriminating checks for finite observation and target reduction."""

from pathlib import Path

import numpy as np
import pytest

from synthesis.observation_sufficiency import (
    ObservationRecord as R,
)
from synthesis.observation_sufficiency import (
    exact_observation_witness,
)
from synthesis.observation_sufficiency_report import (
    load_observation_evidence,
    observation_values,
)
from synthesis.probability import FloatArray, ProbabilityError


def test_matching_detection_does_not_fix_hidden_cause() -> None:
    witness = exact_observation_witness()
    np.testing.assert_array_equal(witness.evidence[:, R.DETECTED_EXIT], [27 / 64] * 3)
    np.testing.assert_array_equal(witness.evidence[:, R.MISSING], [1 / 4] * 3)
    np.testing.assert_array_equal(
        witness.forecast[:, R.MISSING, 1], [147 / 256, 147 / 256, 359 / 512]
    )
    np.testing.assert_array_equal(witness.forecast[:, R.MISSING, 0], [25 / 128] * 3)
    np.testing.assert_array_equal(witness.evidence[:, R.IMPOSSIBLE], [0] * 3)
    np.testing.assert_array_equal(witness.posterior[:, R.IMPOSSIBLE], np.zeros((3, 4)))
    np.testing.assert_array_equal(
        witness.unobserved_prior, [1 / 4, 3 / 16, 13 / 32, 5 / 32]
    )
    assert witness.forecast[2, R.MISSING, 1] != witness.unobserved_forecast[1]
    detection: FloatArray = (
        witness.likelihoods[:, R.SEEN_LOSS] + witness.likelihoods[:, R.SEEN_FIXATION]
    )
    detection_change: FloatArray = (detection[2:3] - detection[:1]).ravel()
    pure_preparation_change: FloatArray = detection_change @ witness.transition
    np.testing.assert_array_equal(pure_preparation_change[:2], [1 / 32, -1 / 32])
    forecast_average: FloatArray = np.sum(
        witness.evidence[:, :6, None] * witness.forecast[:, :6], axis=1
    )
    np.testing.assert_allclose(
        forecast_average,
        np.tile(witness.unobserved_forecast, (3, 1)),
        atol=1e-15,
    )


def test_record_sufficiency_depends_on_predictive_target() -> None:
    witness = exact_observation_witness()
    confirmed = witness.forecast[:, R.CONFIRMED_MIXED, :]
    grade_error = np.max(
        0.5 * np.sum(np.abs(witness.forecast[:, :2] - confirmed[:, None]), axis=2),
        axis=1,
    )
    np.testing.assert_allclose(grade_error, [0, 3 / 56, 3 / 56], atol=1e-15)
    np.testing.assert_allclose(
        witness.posterior[:, R.CONFIRMED_MIXED, :2].sum(axis=1), 1
    )
    np.testing.assert_allclose(
        witness.posterior[:, R.NO_DETECTED_EXIT, :2].sum(axis=1), 28 / 37
    )


def test_portable_observation_arrays_reject_wrong_support_and_custody(
    tmp_path: Path,
) -> None:
    path = tmp_path / "observation.npz"
    witness = exact_observation_witness()
    np.savez_compressed(path, allow_pickle=False, **witness.arrays)
    checked = load_observation_evidence(path)
    values = {entry.key: entry.rendered for entry in observation_values(checked, 33)}
    assert values["observation.native_posterior_calls"] == "33"
    assert values["observation.grade_phase_tv"] == "0.053571"
    arrays = witness.arrays
    evidence = arrays["evidence"].copy()
    evidence[0, R.IMPOSSIBLE] = 1e-16
    np.savez_compressed(path, allow_pickle=False, **{**arrays, "evidence": evidence})
    with pytest.raises(ProbabilityError, match="record support"):
        _ = load_observation_evidence(path)
    np.savez_compressed(
        path, allow_pickle=False, **{**arrays, "evidence": evidence.astype(np.float32)}
    )
    with pytest.raises(ProbabilityError, match="float64"):
        _ = load_observation_evidence(path)
    _ = arrays.pop("posterior")
    np.savez_compressed(path, allow_pickle=False, **arrays)
    with pytest.raises(ProbabilityError, match="array roster"):
        _ = load_observation_evidence(path)
