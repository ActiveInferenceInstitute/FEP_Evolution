from fractions import Fraction

import numpy as np
import pytest

from synthesis.number_format import tex_fraction
from synthesis.probability import FloatArray
from synthesis.stage_value_example import (
    CONTINUATION_PROJECTION,
    REFERENCE_PROJECTION,
    environments,
    solve_environment,
    stage_value_table,
)


def _array(rows: tuple[tuple[Fraction, Fraction], ...]) -> FloatArray:
    matrix: FloatArray = np.array([[float(x) for x in row] for row in rows])
    return matrix


def _numpy_left_vector(rows: tuple[tuple[Fraction, Fraction], ...]) -> FloatArray:
    values, vectors = np.linalg.eig(_array(rows).T)
    index = int(np.argmax(values.real))
    vector: FloatArray = np.abs(vectors[:, index].real)
    return vector / vector.sum()


def test_left_eigenvector_identity_holds_exactly() -> None:
    # Given the exact solution for each environment
    for env in environments():
        # When the row vector v^T L is formed by exact rational arithmetic
        (a, f), (s, p) = env.projection
        v1, v2 = env.value
        image = (v1 * a + v2 * s, v1 * f + v2 * p)
        # Then it equals the growth factor times v^T
        assert image == (env.growth * v1, env.growth * v2)


def test_exact_values_match_hand_calculation() -> None:
    # Given the reference projection [[0,1],[1/2,1/2]] with roots 1 and -1/2
    reference, continuation = environments()
    # When the left vector is solved by hand: v1 = v2 / 2
    # Then juveniles are worth half an adult
    assert reference.growth == 1
    assert reference.relative == (Fraction(1, 3), Fraction(2, 3))
    assert reference.ratio == 2
    # And for [[0,3/16],[1,1/2]] the roots are 3/4 and -1/4, with v1/v2 = 4/3
    assert continuation.growth == Fraction(3, 4)
    assert continuation.relative == (Fraction(4, 7), Fraction(3, 7))
    assert continuation.ratio == Fraction(3, 4)


def test_values_agree_with_numpy_eigendecomposition() -> None:
    # Given an independent numerical eigendecomposition of the transpose
    for env, rows in zip(
        environments(), (REFERENCE_PROJECTION, CONTINUATION_PROJECTION), strict=True
    ):
        values, _ = np.linalg.eig(_array(rows))
        vector = _numpy_left_vector(rows)
        # When compared with the exact rational solution
        # Then growth and normalized values coincide
        assert float(env.growth) == pytest.approx(float(values.real.max()))
        assert vector.tolist() == pytest.approx([float(x) for x in env.relative])


def test_ranking_reverses_between_environments() -> None:
    # Given the two environments
    reference, continuation = environments()
    # When ranking by numpy-computed reproductive value
    ranks = [
        int(np.argmax(_numpy_left_vector(rows)))
        for rows in (REFERENCE_PROJECTION, CONTINUATION_PROJECTION)
    ]
    # Then the top stage swaps from adult (index one) to juvenile (index zero)
    assert ranks == [1, 0]
    assert reference.ranking == ("adult", "juvenile")
    assert continuation.ranking == ("juvenile", "adult")


def test_rescaling_cancels_in_relative_values() -> None:
    # Given any positive rescaling of the solved vector
    for env in environments():
        scaled = tuple(Fraction(7, 3) * x for x in env.value)
        # When it is normalized again
        total = scaled[0] + scaled[1]
        # Then the relative values and the stage ratio are unchanged
        assert (scaled[0] / total, scaled[1] / total) == env.relative
        assert scaled[1] / scaled[0] == env.ratio


def test_irrational_growth_and_imprimitive_projection_are_rejected() -> None:
    # Given a projection whose characteristic roots are irrational
    irrational = ((Fraction(0), Fraction(1)), (Fraction(1), Fraction(1)))
    # When solved exactly
    # Then no rational growth factor exists
    with pytest.raises(ValueError, match="rational"):
        solve_environment("irrational", irrational)
    # And a periodic projection is not primitive
    periodic = ((Fraction(0), Fraction(1)), (Fraction(1), Fraction(0)))
    with pytest.raises(ValueError, match="primitive"):
        solve_environment("periodic", periodic)
    negative = ((Fraction(0), Fraction(-1)), (Fraction(1), Fraction(1)))
    with pytest.raises(ValueError, match="nonnegative"):
        solve_environment("negative", negative)


def test_table_lists_every_environment_and_caption_columns() -> None:
    # Given the generated table
    lines = stage_value_table().splitlines()
    # When counting rows and checking cells
    # Then it has a header, a separator and one row per environment
    assert len(lines) == 4
    assert "Reference" in lines[2] and "Continuation" in lines[3]
    assert "adult above juvenile" in lines[2]
    assert "juvenile above adult" in lines[3]
    assert tex_fraction(Fraction(3, 4)) == r"$\tfrac{3}{4}$"
    assert tex_fraction(Fraction(2)) == "2"
