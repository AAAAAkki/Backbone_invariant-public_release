# -*- coding = utf-8 -*-
"""Atoms and the bonds between them."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bri.base.math_base import FloatArray

__all__ = [
    "Atom",
    "Bond",
]


@dataclass(slots=True)
class Atom:
    """A single atom with its 3D coordinates and physicochemical properties.

    Atoms are mutable to allow in-place coordinate perturbation without
    reallocating the entire structure. Use ``ProteinChain.clone()`` if
    you need a snapshot before mutation.

    :param serial: Unique atom serial number within the entry (from mmCIF
        ``atom_site.id``).
    :param name: Atom name as in PDB/mmCIF, e.g. ``"N"``, ``"CA"``, ``"CB"``,
        ``"OG"``.
    :param element: Chemical element symbol, e.g. ``"C"``, ``"N"``, ``"O"``,
        ``"S"``.
    :param x: Cartesian x coordinate in Angstrom.
    :param y: Cartesian y coordinate in Angstrom.
    :param z: Cartesian z coordinate in Angstrom.
    :param occupancy: Occupancy (0.0–1.0). Default 1.0.
    :param b_factor: B-factor (temperature factor). Default 0.0.
    :param alt_loc: Alternate conformation indicator.  If an atom is provides
        in more than one position, then a non-blank alternate alternate-location
        indicator must be used (``"A"``, ``"B"``) for each atomic position.
    """

    serial: int
    name: str
    element: str
    x: float
    y: float
    z: float
    occupancy: float = 1.0
    b_factor: float = 0.0
    alt_loc: str = "."
    _coord: FloatArray | None = field(default=None, repr=False)

    @property
    def coord(self) -> FloatArray:
        """Coordinates as a (3,) float64 array (cached)."""
        if self._coord is None:
            self._coord = np.array([self.x, self.y, self.z], dtype=np.float64)
        return self._coord

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Atom):
            return NotImplemented
        return self.serial == other.serial

    def __hash__(self) -> int:
        return hash(self.serial)


@dataclass(slots=True)
class Bond:
    """A covalent bond between two atoms, identified by their serial numbers.

    The bond direction is not meaningful — ``Bond(1, 2)`` is equivalent to
    ``Bond(2, 1)`` for equality and hashing.
    """

    a1: int
    a2: int
    order: str = "SING"  #: Bond type.

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Bond):
            return NotImplemented
        return (self.a1 == other.a1 and self.a2 == other.a2) or (
            self.a1 == other.a2 and self.a2 == other.a1
        )

    def __hash__(self) -> int:
        return hash(frozenset((self.a1, self.a2)))
