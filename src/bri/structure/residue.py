# -*- coding = utf-8 -*-
"""Residues: atoms grouped by name, with their alternate conformations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from .atom import Atom

__all__ = [
    "Residue",
]


@dataclass
class Residue:
    """A residue (typically an amino acid) within a protein chain.

    :param name: Three-letter residue name, e.g. ``"ALA"``, ``"GLY"``.
    :param seq_id: Sequence position (from mmCIF ``label_seq_id``). PDB-format
        files have no ``label_seq_id``, so there it is the author residue
        number, which insertion codes can make non-unique.
    :param atoms: Dictionary mapping atom names to their ``Atom`` objects, one
        per alternate conformation; the first is the primary conformation.
    :param auth_seq_id: Author-denoted residue ID (may differ from ``seq_id``).
    :param ins_code: Author insertion code, e.g. ``"A"`` for residue 52A in
        Kabat-numbered antibodies. ``""`` when the residue has none.
    """

    name: str
    seq_id: int
    atoms: dict[str, list[Atom]] = field(default_factory=dict)
    auth_seq_id: int | None = None
    ins_code: str = ""

    # -- Convenience accessors (primary conformation) ---------------
    def _require_atom(self, name: str) -> Atom:
        """Return the primary conformation of *name*, or raise ``KeyError``."""
        atom = self.get_atom(name)
        if atom is None:
            raise KeyError(
                f"Atom {name!r} not found in Residue({self.name}, seq_id={self.seq_id})"
            )
        return atom

    def iter_atoms(self) -> Iterator[Atom]:
        """Iterate over primary-conformation atoms (one per atom name)."""
        for lst in self.atoms.values():
            if lst:
                yield lst[0]

    @property
    def n(self) -> Atom:
        """Backbone amide nitrogen (``N``), primary conformation.

        :raises KeyError: If the residue carries no ``N`` atom. Use
            :meth:`get_atom` for a tolerant ``None``-returning lookup, or
            :attr:`has_complete_backbone` to test in advance.
        """
        return self._require_atom("N")

    @property
    def ca(self) -> Atom:
        """Backbone Cα atom (``CA``), primary conformation.

        :raises KeyError: If the residue carries no ``CA`` atom. Use
            :meth:`get_atom` for a tolerant ``None``-returning lookup, or
            :attr:`has_complete_backbone` to test in advance.
        """
        return self._require_atom("CA")

    @property
    def c(self) -> Atom:
        """Backbone carbonyl carbon (``C``), primary conformation.

        :raises KeyError: If the residue carries no ``C`` atom. Use
            :meth:`get_atom` for a tolerant ``None``-returning lookup, or
            :attr:`has_complete_backbone` to test in advance.
        """
        return self._require_atom("C")

    @property
    def has_complete_backbone(self) -> bool:
        """True if N, CA, C each have at least one conformation."""
        return all(self.atoms.get(k) for k in ("N", "CA", "C"))

    # -- Conformation-aware query API --------------------------------

    def get_atom(self, name: str, altloc: str = "") -> Atom | None:
        """Return the atom with *name* and *altloc*, or None.

        If *altloc* is empty, returns the first (primary) conformation.
        """
        lst = self.atoms.get(name)
        if not lst:
            return None
        if not altloc:
            return lst[0]
        for a in lst:
            if a.alt_loc == altloc:
                return a
        return None

    def get_altlocs(self, name: str) -> list[str]:
        """Return all alternate-location labels for an atom name."""
        lst = self.atoms.get(name)
        return [a.alt_loc for a in lst] if lst else []

    def has_alt_conformations(self, name: str) -> bool:
        """True if *name* has more than one conformation."""
        lst = self.atoms.get(name)
        return len(lst) > 1 if lst else False

    def has_any_alt_conformations(self) -> bool:
        """True if any atom in this residue has multiple conformations."""
        return any(len(lst) > 1 for lst in self.atoms.values())

    def iter_all_atoms(self) -> Iterator[Atom]:
        """Iterate over ALL atoms including all alternate conformations."""
        for lst in self.atoms.values():
            yield from lst

    def __repr__(self) -> str:
        parts = []
        for name, lst in self.atoms.items():
            if len(lst) == 1:
                parts.append(name)
            else:
                parts.append(f"{name}(×{len(lst)})")
        ins = f", ins_code={self.ins_code!r}" if self.ins_code else ""
        return (
            f"Residue({self.name}, seq_id={self.seq_id}{ins}, "
            f"atoms=[{', '.join(parts)}])"
        )
