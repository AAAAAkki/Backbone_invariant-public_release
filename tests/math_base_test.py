# -*- coding = utf-8 -*-
# @File: math_base_test.PY

"""Tests for :mod:`bri.base.math_base`: angles, torsions and local frames."""

from typing import Any

import numpy as np
import pytest

from bri.base.math_base import get_angle, get_dihedral_angle, in_frames, local_frames

GROUND_TRUTH: dict[str, Any] = {
    # Two vectors from a shared point, and the angle between them in degrees.
    "angles": [
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 90.0),
        ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), 180.0),
        ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0), 45.0),
        ((1.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0.0),
    ],
    # The torsion of p1-p2-p3-p4 with p1 = (0, 1, 0), p2 = (0, 0, 0),
    # p3 = (1, 0, 0) and p4 below: cis, trans and the two right angles.
    "torsion_points": [(0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
    "torsions": [
        ((1.0, 1.0, 0.0), 0.0),
        ((1.0, -1.0, 0.0), 180.0),
        ((1.0, 0.0, 1.0), 90.0),
        ((1.0, 0.0, -1.0), -90.0),
    ],
}


def _bonds(p4: tuple[float, float, float]) -> tuple[np.ndarray, ...]:
    """The three bond vectors of the torsion that ends in *p4*."""
    p1, p2, p3 = (np.array(p) for p in GROUND_TRUTH["torsion_points"])
    return p2 - p1, p3 - p2, np.array(p4) - p3


# -- Angles ------------------------------------------------------------------------


@pytest.mark.parametrize("v1,v2,expected", GROUND_TRUTH["angles"])
def test_get_angle_of_one_pair(
    v1: tuple[float, ...], v2: tuple[float, ...], expected: float
) -> None:
    angle = get_angle(np.array(v1), np.array(v2))

    assert np.ndim(angle) == 0 and isinstance(angle, float)
    assert angle == pytest.approx(expected)


def test_get_angle_of_rows_matches_one_pair_at_a_time() -> None:
    first = np.array([v1 for v1, _, _ in GROUND_TRUTH["angles"]])
    second = np.array([v2 for _, v2, _ in GROUND_TRUTH["angles"]])

    angles = get_angle(first, second)

    assert angles.shape == (len(first),)
    assert angles.tolist() == [get_angle(a, b) for a, b in zip(first, second)]
    expected = [angle for _, _, angle in GROUND_TRUTH["angles"]]
    assert angles == pytest.approx(expected)


def test_get_angle_with_a_zero_vector_is_nan() -> None:
    first = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    second = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])

    angles = get_angle(first, second)

    assert np.isnan(get_angle(first[0], second[0]))
    assert np.isnan(angles[0]) and angles[1] == pytest.approx(90.0)


# -- Torsions ----------------------------------------------------------------------


@pytest.mark.parametrize("p4,expected", GROUND_TRUTH["torsions"])
def test_get_dihedral_angle_of_one_torsion(
    p4: tuple[float, float, float], expected: float
) -> None:
    torsion = get_dihedral_angle(*_bonds(p4))

    assert np.ndim(torsion) == 0 and isinstance(torsion, float)
    assert torsion == pytest.approx(expected)


def test_get_dihedral_angle_of_rows_matches_one_torsion_at_a_time() -> None:
    bonds = [_bonds(p4) for p4, _ in GROUND_TRUTH["torsions"]]
    v1, v2, v3 = (np.array(column) for column in zip(*bonds))

    torsions = get_dihedral_angle(v1, v2, v3)

    assert torsions.tolist() == [get_dihedral_angle(*bond) for bond in bonds]
    expected = [torsion for _, torsion in GROUND_TRUTH["torsions"]]
    assert torsions == pytest.approx(expected)


def test_get_dihedral_angle_with_a_zero_vector_is_nan() -> None:
    v1, v2, v3 = _bonds((1.0, 1.0, 0.0))

    assert np.isnan(get_dihedral_angle(v1, np.zeros(3), v3))
    assert np.isnan(get_dihedral_angle(np.zeros(3), v2, v3))
    assert np.isnan(get_dihedral_angle(v1, v2, np.zeros(3)))


# -- Local frames ------------------------------------------------------------------


@pytest.fixture
def points() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Origins, first and second points of 50 random frames."""
    rng = np.random.default_rng(7)
    origin, first, second = (rng.normal(size=(50, 3)) * 5 for _ in range(3))
    return origin, first, second


def test_local_frames_are_right_handed_and_orthonormal(
    points: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    origin, first, second = points

    frames = local_frames(origin, first, second)

    assert frames.shape == (50, 3, 3)
    identity = np.einsum("nij,nkj->nik", frames, frames)
    assert np.allclose(identity, np.eye(3))
    assert np.allclose(np.linalg.det(frames), 1.0)
    # e1 points at the first point; the second point lies in the e1-e2 plane.
    towards_first = (first - origin) / np.linalg.norm(first - origin, axis=1)[:, None]
    assert np.allclose(frames[:, 0], towards_first)
    assert np.allclose(np.einsum("ij,ij->i", frames[:, 2], second - origin), 0.0)


def test_in_frames_inverts_the_frames(
    points: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    origin, first, second = points
    frames = local_frames(origin, first, second)
    vectors = second - first

    coordinates = in_frames(vectors, frames)

    assert np.allclose(np.einsum("ik,ikj->ij", coordinates, frames), vectors)


def test_local_frames_of_a_missing_point_are_nan(
    points: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    origin, first, second = (p[:3].copy() for p in points)
    first[1] = np.nan

    frames = local_frames(origin, first, second)

    assert np.isnan(frames[1]).all()
    assert not np.isnan(frames[[0, 2]]).any()
