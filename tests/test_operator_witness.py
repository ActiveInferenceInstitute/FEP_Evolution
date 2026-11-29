"""Independent finite-matrix references for the interpretive boundary."""

from math import log, sqrt
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest

from synthesis.active_inference import CategoricalModel
from synthesis.operator_figure import write_operator_figure
from synthesis.operator_witness import classical_order_rival, run_operator_witness
from synthesis.probability import ProbabilityError


def _model(prior: tuple[float, float] = (0.4, 0.6)) -> CategoricalModel:
    return CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.array([[0.8, 0.3], [0.2, 0.7]])[:, :, None],
        [0.5, 0.5],
        prior,
    )


def test_diagonal_density_transport_equals_the_independent_classical_update() -> None:
    # Given a normalized declared state kernel and full-support prior.
    model = _model()
    # When the finite operator control embeds that kernel.
    witness = run_operator_witness(model)
    # Then both representations give the independently computed state law.
    arrays = dict(witness.arrays)
    np.testing.assert_allclose(arrays["classical_prediction"], [0.5, 0.5])
    np.testing.assert_allclose(arrays["transported_density"], np.diag([0.5, 0.5]))
    np.testing.assert_allclose(arrays["kraus_completeness"], np.eye(2))
    expected_kl = 0.4 * log(0.8) + 0.6 * log(1.2)
    assert dict(witness.checks)["diagonal_kl"] == pytest.approx(expected_kl)
    assert all(not value.flags.writeable for _, value in witness.arrays)


def test_measurement_orders_have_distinct_joint_laws_on_identical_axes() -> None:
    # Given the explicitly stated pure Z state and Z/X projectors.
    # When both ordered instrument sequences are evaluated.
    witness = run_operator_witness(_model())
    # Then the common Z-row/X-column tables match an independent calculation.
    arrays = dict(witness.arrays)
    np.testing.assert_allclose(arrays["z_then_x_joint"], [[0.5, 0.5], [0.0, 0.0]])
    np.testing.assert_allclose(
        arrays["x_then_z_joint_common_axes"], np.full((2, 2), 0.25)
    )
    assert dict(witness.checks)["measurement_order_max_difference"] == pytest.approx(
        0.25
    )
    assert dict(witness.checks)["projector_commutator_frobenius"] == pytest.approx(
        sqrt(0.5)
    )


def test_a_stored_bit_with_disturbance_reproduces_both_order_tables() -> None:
    # Given a classical bit that one reading returns and the other reading resets.
    forward, reversed_common = classical_order_rival()
    # When each order is enumerated by hand for a stored zero.
    # Then retained-then-reset keeps the zero row; reset-then-retained is uniform.
    np.testing.assert_array_equal(forward, [[0.5, 0.5], [0.0, 0.0]])
    np.testing.assert_array_equal(reversed_common, np.full((2, 2), 0.25))
    # And the operator witness records exact agreement with its own tables.
    checks = dict(run_operator_witness(_model()).checks)
    assert checks["classical_rival_order_error"] == 0.0


def test_supported_operator_kl_contract_rejects_a_zero_prior_mass() -> None:
    # Given a valid categorical model outside the full-support KL contract.
    # When the restricted operator witness is requested.
    # Then it refuses rather than silently regularizing the state law.
    with pytest.raises(ProbabilityError, match="full state support"):
        _ = run_operator_witness(_model((1.0, 0.0)))


def test_operator_control_exports_valid_native_publication_artifacts(
    tmp_path: Path,
) -> None:
    paths = write_operator_figure(run_operator_witness(_model()), tmp_path)
    formats = {path.suffix: path for path in paths}
    assert set(formats) == {".png", ".svg", ".pdf"}
    assert all(path.stat().st_size > 1000 for path in paths)
    assert formats[".png"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert formats[".pdf"].read_bytes().startswith(b"%PDF-")
    assert (
        ElementTree.parse(formats[".svg"]).getroot().tag
        == "{http://www.w3.org/2000/svg}svg"
    )
