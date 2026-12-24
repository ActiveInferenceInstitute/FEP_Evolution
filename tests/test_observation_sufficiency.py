"""Discriminating checks for finite observation and target reduction."""

from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from synthesis.observation_sufficiency import (
    ObservationRecord as R,
)
from synthesis.observation_sufficiency import POSTERIOR_CASES, exact_observation_witness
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


def _offspring_law(parent: F) -> tuple[F, F, F]:
    """Enumerate ordered pairs of offspring as mixed, loss or fixation."""
    draw = (1 - parent, parent)
    count = [F(0), F(0), F(0)]
    for first, second in product(range(2), repeat=2):
        count[first + second] += draw[first] * draw[second]
    return count[1], count[0], count[2]


def _reference_split_merge(
    phase_sensitive: bool,
) -> dict[R, tuple[F, tuple[F, ...] | None]]:
    live_laws = (_offspring_law(F(1, 2)), _offspring_law(F(1, 4)))
    at_read = [F(0)] * 4
    for law, phase_zero in zip(live_laws, (F(3, 4), F(1, 3)), strict=True):
        mixed, loss, fixation = law
        at_read[0] += mixed * phase_zero / 2
        at_read[1] += mixed * (1 - phase_zero) / 2
        at_read[2] += loss / 2
        at_read[3] += fixation / 2
    next_laws = (*live_laws, (F(0), F(1), F(0)), (F(0), F(0), F(1)))

    attendance = F(3, 4)
    grade_a = (F(1, 2), F(1, 4)) if phase_sensitive else (F(3, 8), F(3, 8))
    reference: dict[R, tuple[F, tuple[F, ...] | None]] = {}
    for records, likelihood in (
        ((R.GRADE_A,), (*grade_a, F(0), F(0))),
        ((R.GRADE_B,), (attendance - grade_a[0], attendance - grade_a[1], F(0), F(0))),
        ((R.CONFIRMED_MIXED,), (attendance, attendance, F(0), F(0))),
        ((R.SEEN_LOSS, R.MERGED_LOSS), (F(0), F(0), attendance, F(0))),
        ((R.SEEN_FIXATION, R.MERGED_FIXATION), (F(0), F(0), F(0), attendance)),
        ((R.MISSING, R.MERGED_MISSING), (F(1, 4),) * 4),
        ((R.IMPOSSIBLE,), (F(0),) * 4),
    ):
        weights = tuple(p * q for p, q in zip(at_read, likelihood, strict=True))
        mass = sum(weights, F(0))
        forecast = (
            tuple(
                sum((p * q for p, q in zip(weights, outcome, strict=True)), F(0)) / mass
                for outcome in zip(*next_laws, strict=True)
            )
            if mass
            else None
        )
        for record in records:
            reference[record] = mass, forecast
    return reference


def test_split_merge_preserves_supported_laws_until_grades_reveal_phase() -> None:
    # The second channel redistributes grades without changing attendance or the
    # census process. Check each joint law, not just a maximum discrepancy.
    witness = exact_observation_witness()
    for case, phase_sensitive in enumerate((False, True)):
        for record, (mass, law) in _reference_split_merge(phase_sensitive).items():
            assert witness.evidence.item(case, record) == pytest.approx(
                float(mass), rel=0, abs=1e-15
            )
            if law is None:
                assert witness.evidence.item(case, record) == 0.0
                np.testing.assert_array_equal(witness.forecast[case, record], 0.0)
                continue
            assert witness.evidence.item(case, record) > 0
            np.testing.assert_allclose(
                witness.forecast[case, record], tuple(map(float, law)), rtol=0, atol=1e-15
            )

    for fine, coarse in (
        (R.GRADE_A, R.CONFIRMED_MIXED),
        (R.GRADE_B, R.CONFIRMED_MIXED),
        (R.SEEN_LOSS, R.MERGED_LOSS),
        (R.SEEN_FIXATION, R.MERGED_FIXATION),
        (R.MISSING, R.MERGED_MISSING),
    ):
        np.testing.assert_array_equal(
            witness.forecast[0, fine], witness.forecast[0, coarse]
        )
        assert witness.evidence.item(0, coarse) == witness.evidence.item(1, coarse)
        np.testing.assert_array_equal(
            witness.forecast[0, coarse], witness.forecast[1, coarse]
        )

    gap: FloatArray = witness.forecast[1, R.GRADE_A] - witness.forecast[1, R.GRADE_B]
    np.testing.assert_allclose(gap, [9 / 220, -9 / 88, 27 / 440], rtol=0, atol=1e-15)


def test_no_detected_exit_is_not_a_confirmed_mixed_record() -> None:
    witness = exact_observation_witness()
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
    supported = int(np.count_nonzero(checked.evidence))
    assert supported == POSTERIOR_CASES
    values = {
        entry.key: entry.rendered for entry in observation_values(checked, supported)
    }
    assert values["observation.native_posterior_calls"] == str(supported)
    assert values["observation.grade_phase_tv"] == "0.053571"
    rows = {
        label: cells
        for label, *cells in (
            [cell.strip() for cell in row.strip("|").split("|")]
            for row in values["observation.table"].splitlines()[2:]
        )
    }
    assert rows["Grade A (mixed, loss, fixation)"][1] == "0.465909, 0.335227, 0.198864"
    assert rows["Grade B (mixed, loss, fixation)"][1] == "0.425000, 0.437500, 0.137500"
    assert rows["Grade A/B TV"][:2] == ["0.000000", "0.102273"]
    assert rows["Impossible record forecast"] == ["undefined"] * len(rows["Missing"])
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
