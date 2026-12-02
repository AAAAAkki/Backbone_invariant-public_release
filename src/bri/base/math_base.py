"""Low-level vector geometry helpers used across the package.

Pure functions for the small set of operations the invariant computation
needs repeatedly: distances, vector norms, bond angles, torsion (dihedral)
angles, local frames, and the law of cosines. :func:`get_angle` and
:func:`get_dihedral_angle` take one vector each or arrays of vectors as rows,
so that a whole chain is computed in one call; :func:`local_frames` and
:func:`in_frames` work on rows.
"""

from typing import Any

import numpy as np
import numpy.typing as npt

#: Type alias for an array of floating-point values, such as coordinates.
FloatArray = npt.NDArray[np.floating[Any]]
#: Type alias for a 1-D array of integers.
IntArray = npt.NDArray[np.integer[Any]]
#: Type alias for a 1-D array of booleans.
BoolArray = npt.NDArray[np.bool_]
#: Type alias for a 1-D array of strings.
StrArray = npt.NDArray[np.str_]
#: Type alias for a 1-D array of numbers, strings, booleans or Python objects.
DataArray = npt.NDArray[np.number[Any] | np.str_ | np.object_ | np.bool_]


def get_distance(data_list: list[float]) -> float:
    """Return the Euclidean length (norm) of a vector.

    :param data_list: A vector given as a sequence of coordinates.
    :return: The Euclidean length ``sqrt(sum(x_i**2))``.
    """
    data_list = [i**2 for i in data_list]
    return sum(data_list) ** 0.5


def get_strength(data_list: list[float]):
    """Triangle "strength" ``sigma = (p-a)(p-b)(p-c) / p**2``.

    With ``p = (a+b+c)/2`` the semi-perimeter. A classical triangle-shape
    descriptor equal to zero for degenerate (collinear) triangles.

    :param data_list: Lengths of the three sides of a triangle.
    :return: The strength value.
    """
    p = sum(data_list) * 0.5
    return np.prod([p - i for i in data_list]) / (p**2)


def get_norm_strength(data_list: list[float]) -> np.floating[Any]:
    """Size-normalised triangle strength ``27 * (p-a)(p-b)(p-c) / p**3``.

    Like :func:`get_strength` but normalised to ``[0, 1]`` for an equilateral
    triangle, making it comparable across triangles of different size.

    :param data_list: Lengths of the three sides of a triangle.
    :return: The normalised strength value.
    """
    p = sum(data_list) * 0.5
    return 27 * np.prod([p - i for i in data_list]) / (p**3)


def vector_norm(vector: FloatArray) -> np.floating[Any]:
    """Return the Euclidean length of a vector.

    :param vector: A 1-D coordinate vector.
    :return: The norm ``||vector||``.
    """
    return np.linalg.norm(vector)


def vector_round(n: FloatArray, decimal: int = 3) -> FloatArray:
    """Round an array element-wise to a fixed number of decimals.

    :param n: Array (or scalar) to round.
    :param decimal: Number of decimals to keep. Default ``3``.
    :return: *n* rounded to *decimal* places.
    """
    n = np.around(n, decimal)
    return n


def get_angle(v1: FloatArray, v2: FloatArray) -> Any:
    """Angle between two vectors, in degrees.

    *v1* and *v2* are one vector each, shape ``(3,)``, or arrays of vectors as
    rows, shape ``(n, 3)``, paired row by row.

    :param v1: Vector(s) originating from the shared point.
    :param v2: Vector(s) originating from the shared point, of the shape of
        *v1*.
    :return: The angle in ``[0, 180]`` degrees, or ``NaN`` where either
        vector is the zero vector: a number for one pair of vectors, an array
        of *n* angles for rows.
    """
    v1, v2 = np.asarray(v1), np.asarray(v2)
    norms = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosines = np.einsum("...i,...i->...", v1, v2) / norms
        angles = np.degrees(np.arccos(cosines))
    return np.where(norms == 0, np.nan, angles)[()]


def get_dihedral_angle(v1: FloatArray, v2: FloatArray, v3: FloatArray) -> Any:
    """Dihedral (torsion) angle defined by three consecutive bond vectors.

    For four sequential points ``p1, p2, p3, p4`` the bond vectors are
    ``v1 = p2 - p1``, ``v2 = p3 - p2``, ``v3 = p4 - p3``; this function returns
    the torsion angle of the plane ``(v1, v2)`` against the plane ``(v2, v3)``.
    Each argument is one vector, shape ``(3,)``, or an array of vectors as
    rows, shape ``(n, 3)``, for *n* torsions at once.

    :param v1: First consecutive bond vector(s).
    :param v2: Second consecutive bond vector(s), the axis of the torsion.
    :param v3: Third consecutive bond vector(s).
    :return: The dihedral angle in degrees, in the range ``(-180, 180]``, or
        ``NaN`` where any vector is the zero vector: a number for one torsion,
        an array of *n* angles for rows.
    """
    v1, v2, v3 = np.asarray(v1), np.asarray(v2), np.asarray(v3)
    n1, n2 = np.cross(v1, v2), np.cross(v2, v3)
    middle = np.linalg.norm(v2, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.einsum("...i,...i->...", np.cross(n1, n2), v2) / middle
        torsions = np.degrees(np.arctan2(y, np.einsum("...i,...i->...", n1, n2)))
    zero = (
        (np.linalg.norm(v1, axis=-1) == 0)
        | (middle == 0)
        | (np.linalg.norm(v3, axis=-1) == 0)
    )
    return np.where(zero, np.nan, torsions)[()]


def local_frames(
    origin: FloatArray, first: FloatArray, second: FloatArray
) -> FloatArray:
    """Right-handed orthonormal frames of points, from two other points each.

    The frame of row *i* has its first axis ``e1`` from ``origin[i]`` towards
    ``first[i]``, its second axis ``e2`` from ``origin[i]`` towards
    ``second[i]`` made orthogonal to ``e1`` (Gram–Schmidt), and its third axis
    ``e3 = e1 × e2``. The BRI uses the frame of each residue from its CA (the
    origin), N (first) and C (second) atoms.

    :param origin: The origins of the frames, as rows: shape ``(n, 3)``.
    :param first: The points that set ``e1``, shape ``(n, 3)``.
    :param second: The points that set the plane of ``e1`` and ``e2``, shape
        ``(n, 3)``.
    :return: The frames, shape ``(n, 3, 3)``: ``frames[i]`` holds ``e1``,
        ``e2`` and ``e3`` as rows. NaN where a point is missing (NaN).
    """
    v1 = first - origin
    v2 = second - origin
    projection = np.einsum("...i,...i->...", v1, v2) / np.einsum(
        "...i,...i->...", v1, v1
    )
    v2 = v2 - projection[..., None] * v1
    e1 = v1 / np.linalg.norm(v1, axis=-1)[..., None]
    e2 = v2 / np.linalg.norm(v2, axis=-1)[..., None]
    return np.stack([e1, e2, np.cross(e1, e2)], axis=-2)


def in_frames(vectors: FloatArray, frames: FloatArray) -> FloatArray:
    """Coordinates of each vector in the frame of the same row.

    :param vectors: Vectors as rows, shape ``(n, 3)``.
    :param frames: Frames as :func:`local_frames` returns them, shape
        ``(n, 3, 3)``.
    :return: Shape ``(n, 3)``: the components of ``vectors[i]`` along ``e1``,
        ``e2`` and ``e3`` of ``frames[i]``.
    """
    return np.einsum("...j,...kj->...k", vectors, frames)


def hamming_distance(str1: str, str2: str) -> tuple[int, tuple[str, str]]:
    """Hamming distance between two equal-length strings.

    :param str1: First string.
    :param str2: Second string. Must have the same length as *str1*.
    :return: A pair ``(count, diffs)`` where *count* is the number of differing
        positions and *diffs* is ``(str1_diffs, str2_diffs)`` — the mismatched
        characters from each string, concatenated in order.
    :raises ValueError: If *str1* and *str2* have different lengths.
    """
    count = 0
    length = len(str1)
    chain_dif1_list: list[str] = []
    chain_dif2_list: list[str] = []
    if length != len(str2):
        raise ValueError("Input lengths not equal")

    for i in range(length):
        if str1[i] != str2[i]:
            count += 1
            chain_dif1_list.append(str1[i])
            chain_dif2_list.append(str2[i])

    chain_dif1 = "".join(chain_dif1_list)
    chain_dif2 = "".join(chain_dif2_list)
    return count, (chain_dif1, chain_dif2)


def random_matrix(shape: list[int] | tuple[int, ...], epsilon: float) -> FloatArray:
    """Random perturbation matrix with bounded row norms.

    Each row is a random direction on the unit sphere scaled so that its length
    is uniformly distributed in ``[0, epsilon]`` — i.e. each row lies within a
    ball of radius *epsilon* centred at the origin. Used to generate coordinate
    noise of controlled magnitude.

    :param shape: Output shape; the first entry sets the number of rows (points).
    :param epsilon: Maximum displacement per row.
    :return: An array of the requested *shape* whose rows are bounded by
        *epsilon*.
    """
    u = np.random.normal(0, 1, shape)
    norm = np.sum(u**2, axis=1) ** 0.5
    r = np.random.uniform(0, epsilon, shape[0])
    x = (
        r.reshape(-1, 1) * u / norm.reshape(-1, 1)
    )  # scale vectors to restrict their distance within epsilon
    return x


def get_third_side_length(a: float, b: float, angle_deg: float) -> float:
    """Third side of a triangle via the law of cosines.

    Given two sides *a*, *b* and the angle (in degrees) between them, returns
    the length of the opposite side.

    :param a: Length of the first known side.
    :param b: Length of the second known side.
    :param angle_deg: Angle between *a* and *b*, in degrees.
    :return: The length of the third side.
    """
    angle_rad = np.deg2rad(angle_deg)
    c_squared = a**2 + b**2 - 2 * a * b * np.cos(angle_rad)
    c_squared = max(c_squared, 0.0)
    return np.sqrt(c_squared)


def get_RMSD(x: FloatArray, y: FloatArray, n_dim: int = 3) -> float:
    """Root-mean-square distance between two point sets.

    :param x: First flattened point set.
    :param y: Second flattened point set, of equal size.
    :param n_dim: Dimensionality of each point. Default ``3`` for 3D structures.
    :return: The RMSD ``sqrt(sum((x - y)**2) / N)`` where ``N`` is the number of
        points.
    """
    N = np.size(x) / n_dim  # number of points
    return np.sqrt(np.sum((x - y) ** 2) / N)
