# -*- coding = utf-8 -*-
"""Chains (:class:`ProteinChain`) and the bonds detected inside them."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import pairwise, product
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence, get_args

import numpy as np
import pandas as pd
from biotite.structure.io.pdbx import BinaryCIFBlock, CIFBlock

from bri.base.math_base import BoolArray, FloatArray
from bri.invariant import (
    BRI_COLUMNS_FULL,
    INVARIANT_META_COLUMNS,
    LAI_COLUMNS,
    InvariantType,
    get_invariant,
)

from .atom import Atom, Bond
from .ccd import ccd_info, residue_bonds
from .cif import asym_entity_info, cif_chain_ids, cif_atom_data, load_cif_block
from .pdb import pdb_atom_classes, pdb_atom_data, pdb_is_polypeptide, read_pdb
from .residue import Residue
from .util import normalize_alt_locs, normalize_ins_codes

__all__ = [
    "BACKBONE_ATOMS",
    "ProteinChain",
    "detect_bonds",
    "detect_non_polymer_bonds",
    "perturb_chain",
]

LOGGER = logging.getLogger(__name__)


BACKBONE_ATOMS: frozenset[str] = frozenset({"N", "CA", "C"})


@dataclass
class ProteinChain:
    """A single protein chain — an ordered sequence of residues with bond connectivity.

    This is the central data structure. It stores:

    - An ordered list of ``Residue`` objects.
    - A list of ``Bond`` objects representing all covalent bonds (intra- and inter-residue).
    - A serial-number index for O(1) atom lookup.

    Typical construction is via the ``from_cif`` classmethod, not the constructor directly.

    :param pdb_id: PDB/entry identifier, e.g. ``"1hho"``.
    :param model_id: Model number (1-indexed).
    :param chain_id: Chain identifier, e.g. ``"A"``.
    :param entity_id: Entity identifier from mmCIF.
    :param auth_chain_id: Author-denoted chain ID.
    :param residues: Ordered list of residues.
    :param bonds: List of covalent bonds.
    """

    pdb_id: str
    model_id: int
    chain_id: str
    entity_id: int = 0
    auth_chain_id: str = ""
    polypeptide: bool = False
    entity_type: str = ""
    residues: list[Residue] = field(default_factory=list)
    bonds: list[Bond] = field(default_factory=list)
    #: Serial -> (residue_idx, atom_name) for O(1) atom lookup.
    _serial_index: dict[int, tuple[int, str]] = field(default_factory=dict, repr=False)
    #: Unordered pair of serials -> Bond for O(1) pairwise bond lookup.
    _bond_index: dict[frozenset[int], Bond] = field(default_factory=dict, repr=False)
    #: Serial -> list of neighbor serials for graph traversal.
    _adjacency: dict[int, list[int]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.bonds:
            self._rebuild_index()
        else:
            self._rebuild_serial_index()

    # -- Indexing --------------------------------------------------------

    def _rebuild_serial_index(self) -> None:
        """Build only the serial-number index (lightweight, no bond graph)."""
        self._serial_index.clear()
        for i, res in enumerate(self.residues):
            for name, atom_list in res.atoms.items():
                for atom in atom_list:
                    self._serial_index[atom.serial] = (i, name)

    def _rebuild_index(self) -> None:
        """Rebuild the serial-number, bond, and adjacency indices."""
        self._rebuild_serial_index()
        self._bond_index.clear()
        self._adjacency.clear()
        for bond in self.bonds:
            self._bond_index[frozenset((bond.a1, bond.a2))] = bond
            self._adjacency.setdefault(bond.a1, []).append(bond.a2)
            self._adjacency.setdefault(bond.a2, []).append(bond.a1)

    def add_bond(self, bond: Bond) -> bool:
        """Append *bond* unless the chain already bonds the same two atoms.

        The duplicate check is a lookup in the bond index, and the bond and
        adjacency indices are extended in place, with the same result as
        appending to :attr:`bonds` and calling :meth:`_rebuild_index`. The
        indices must be current, as they are after building a chain or after
        :meth:`_rebuild_index`.

        :param bond: The bond to add.
        :return: ``True`` if it was added, ``False`` if a bond between the
            same atoms already exists.
        """
        key = frozenset((bond.a1, bond.a2))
        if key in self._bond_index:
            return False
        self.bonds.append(bond)
        self._bond_index[key] = bond
        self._adjacency.setdefault(bond.a1, []).append(bond.a2)
        self._adjacency.setdefault(bond.a2, []).append(bond.a1)
        return True

    def bond_distance(self, a1: int, a2: int) -> int:
        """Return the minimum number of bonds between two atoms (graph distance).

        Returns 0 if *a1* and *a2* are the same atom, -1 if there is no path.

        Uses bidirectional BFS: searches from both atoms simultaneously,
        meeting in the middle. This is dramatically faster than unidirectional
        BFS when the path involves branching (e.g. side-chain to backbone).

        >>> chain.bond_distance(o.serial, ca.serial)
        2   # O–C–CA path
        """
        if a1 == a2:
            return 0

        adj = self._adjacency

        # Forward search: a1 -> ...
        f_visited: dict[int, int] = {a1: 0}
        f_queue: list[int] = [a1]

        # Backward search: a2 -> ...
        b_visited: dict[int, int] = {a2: 0}
        b_queue: list[int] = [a2]

        while f_queue and b_queue:
            # Expand the smaller frontier for balance.
            if len(f_queue) <= len(b_queue):
                nxt: list[int] = []
                for node in f_queue:
                    nd = f_visited[node] + 1
                    for nb in adj.get(node, ()):
                        if nb in b_visited:
                            return nd + b_visited[nb]
                        if nb not in f_visited:
                            f_visited[nb] = nd
                            nxt.append(nb)
                f_queue = nxt
            else:
                nxt = []
                for node in b_queue:
                    nd = b_visited[node] + 1
                    for nb in adj.get(node, ()):
                        if nb in f_visited:
                            return nd + f_visited[nb]
                        if nb not in b_visited:
                            b_visited[nb] = nd
                            nxt.append(nb)
                b_queue = nxt

        return -1

    def get_atom(self, serial: int) -> Atom | None:
        """Look up an atom by its serial number. O(1)."""
        idx = self._serial_index.get(serial)
        if idx is None:
            return None
        res_idx, name = idx
        for atom in self.residues[res_idx].atoms.get(name, ()):
            if atom.serial == serial:
                return atom
        return None

    def get_bond_between(self, a1: int, a2: int) -> Bond | None:
        """Return the bond between two atoms, or None. O(1).

        >>> bond = chain.get_bond_between(n.serial, ca.serial)
        >>> if bond:
        ...     print(bond.order)  # 1 = single, 2 = double, etc.
        """
        return self._bond_index.get(frozenset((a1, a2)))

    def get_bonded(self, serial: int) -> list[Atom]:
        """Return all atoms directly bonded to the given atom serial."""
        result: list[Atom] = []
        for neighbor in self._adjacency.get(serial, ()):
            a = self.get_atom(neighbor)
            if a is not None:
                result.append(a)
        return result

    def get_bonds_of(self, serial: int) -> list[Bond]:
        """Return all bonds involving the given atom serial."""
        return [b for b in self.bonds if b.a1 == serial or b.a2 == serial]

    def get_invariant(self, invariant_type: InvariantType = "bri") -> pd.DataFrame:
        """Compute the backbone rigid invariant from this chain.

        This is a convenience wrapper that converts the chain to a DataFrame,
        delegates to :func:`bri.invariant.get_invariant`, and returns a
        DataFrame containing the requested invariant values with metadata of
        residues in this chain.

        :param invariant_type: Which invariant to return:

            - ``"bri"`` — Backbone Rigid Invariant: the 12 coordinate-based
              values describing relative backbone atom positions (columns
              :data:`bri.invariant.BRI_COLUMNS_FULL`).
            - ``"lai"`` — Length Angle Invariant: bond lengths, bond angles,
              and torsion angles (columns :data:`bri.invariant.LAI_COLUMNS`).
            - ``"all"`` — both, from one computation: the BRI columns
              followed by the LAI columns.

        :return: A DataFrame with metadata columns (``model_id``,
            ``chain_id``, ``residue_id``, ``residue_label``, ``chain_length``)
            followed by the requested columns, one row per residue. Empty if
            the invariant cannot be computed.

            Where residues are missing, the residue after the gap starts a
            new local frame, as the first residue of the chain does. The
            chain stays one unit: ``chain_length`` is its number of rows on
            every row, also for the rows after a gap.
        :raises ValueError: *invariant_type* is unknown; an N, CA or C atom
            has alternate locations (the chain is refused, see below); or
            backbone residues share a residue number (PDB-format files with
            insertion codes).

        Invariants need one position per backbone atom, so a chain in which
        any N, CA or C atom has alternate locations raises an error naming
        those residues. Alternate locations of side-chain atoms are allowed.
        A slice of the chain without such residues (see
        :meth:`slice_residues`) can be computed.
        """
        if invariant_type not in get_args(InvariantType):
            raise ValueError(
                f"invariant_type must be one of {InvariantType}, got {invariant_type!r}."
            )
        if not self.polypeptide:
            return pd.DataFrame()

        disordered = [
            r.seq_id
            for r in self.residues
            if any(r.has_alt_conformations(name) for name in BACKBONE_ATOMS)
        ]
        if disordered:
            shown = ", ".join(map(str, disordered[:5]))
            shown += ", ..." if len(disordered) > 5 else ""
            raise ValueError(
                f"Chain {self.chain_id} (model {self.model_id}) of {self.pdb_id} has "
                + f"backbone atoms with alternate locations in {len(disordered)} "
                + f"residue(s) ({shown}); invariants are computed only for "
                + "chains without them."
            )

        # Residues are ordered and joined by residue number below. Residues
        # sharing a number (only PDB-format files with insertion codes, e.g.
        # 52 and 52A) cannot be ordered that way, so refuse rather than
        # return a silently mis-ordered invariant.
        numbers = [
            r.seq_id
            for r in self.residues
            if any(name in r.atoms for name in BACKBONE_ATOMS)
        ]
        if len(numbers) != len(set(numbers)):
            raise ValueError(
                f"Chain {self.chain_id} (model {self.model_id}) of {self.pdb_id} "
                "has backbone residues that share a residue number (insertion "
                "codes). Backbone invariants need unique residue numbers; load "
                "the structure from mmCIF, which numbers residues by label_seq_id."
            )

        need_ext = invariant_type != "bri"

        df = self.to_dataframe(backbone_only=True)

        break_residues = df.loc[df["residue_id"].diff() > 1]  # Breaking check
        if not break_residues.empty:
            break_res_ids = [None] + break_residues["residue_id"].to_list() + [None]
            invs = []
            for s, e in pairwise(break_res_ids):
                seg = self.slice_residues(s, e)
                invs.append(get_invariant(seg.to_dataframe(True), need_ext))
            inv = pd.concat(invs, ignore_index=True)
            # get_invariant() counts the rows of each segment; the chain is
            # one unit, so that it is grouped and compared as a whole.
            inv["chain_length"] = len(inv)
        else:
            inv = get_invariant(df, angle=need_ext)

        if inv.empty:
            return inv

        cols = [c for c in INVARIANT_META_COLUMNS if c in inv.columns]
        if invariant_type != "lai":
            cols += BRI_COLUMNS_FULL
        if invariant_type != "bri":
            cols += LAI_COLUMNS
        return inv.loc[:, cols]

    def save_invariant(
        self, path: str | Path, invariant_type: InvariantType = "bri", **kwargs
    ) -> None:
        """Save the backbone rigid invariant of this chain as a CSV file.

        High-level convenience wrapper around :meth:`get_invariant` plus
        :meth:`pandas.DataFrame.to_csv`.

        :param path: Output file path (``.csv`` extension recommended).
        :param invariant_type: ``"bri"``, ``"lai"`` or ``"all"``; see
            :meth:`get_invariant`.
        :param kwargs: Additional keyword arguments forwarded to
            :meth:`pandas.DataFrame.to_csv` (e.g. ``sep``, ``index``).
        """
        path = Path(path)
        invariant = self.get_invariant(invariant_type=invariant_type)
        path.parent.mkdir(parents=True, exist_ok=True)
        invariant.to_csv(path, index=False, **kwargs)

    def match(self, **filters) -> bool:  # pyright:ignore[reportMissingParameterType]
        """Return True if this chain satisfies every filter.

        Each filter key is an attribute or property name. Its value is
        interpreted as:

        - a callable ``f(value) -> bool`` — an arbitrary per-attribute
          predicate (e.g. ``num_residues=lambda n: n > 100``);
        - a list / tuple / set / frozenset — membership
          (e.g. ``chain_id=["A", "B"]``);
        - any other value — exact equality (e.g. ``model_id=1``).

        Multiple filters combine by AND: a chain is selected only if it
        passes every one. An unknown attribute name raises ``AttributeError``.
        """
        for attr, want in filters.items():
            have = getattr(self, attr)
            if callable(want):
                if not want(have):
                    return False
            elif isinstance(want, (list, tuple, set, frozenset)):
                if have not in want:
                    return False
            elif have != want:
                return False
        return True

    # -- Backbone coordinate extraction ----------------------------------

    def get_backbone_mask(self) -> BoolArray:
        """Boolean mask of shape (n_residues,) — True where N, CA, C are all present."""
        return np.array([r.has_complete_backbone for r in self.residues], dtype=bool)

    def get_backbone_xyz(self) -> FloatArray:
        """N, CA, C coordinates as an (n_residues, 3, 3) float64 array.

        Missing atoms are represented as NaN. The second axis follows the
        order (N, CA, C) and the third axis is (x, y, z).
        """
        n = len(self.residues)
        coords = np.full((n, 3, 3), np.nan, dtype=np.float64)
        for i, res in enumerate(self.residues):
            for j, name in enumerate(("N", "CA", "C")):
                lst = res.atoms.get(name)
                if lst:
                    coords[i, j] = lst[0].coord
        return coords

    def iter_backbone_atoms(self) -> Iterator[Atom]:
        """Iterate over primary backbone atoms (N, CA, C) in residue order."""
        for res in self.residues:
            for name in ("N", "CA", "C"):
                lst = res.atoms.get(name)
                if lst:
                    yield lst[0]

    # -- Mutation / cloning ----------------------------------------------

    def clone(self) -> ProteinChain:
        """Deep-copy this chain (atoms, bonds, residues — everything)."""
        new_residues: list[Residue] = []
        for res in self.residues:
            new_atoms: dict[str, list[Atom]] = {}
            for name, atom_list in res.atoms.items():
                new_list: list[Atom] = []
                for atom in atom_list:
                    new_list.append(
                        Atom(
                            serial=atom.serial,
                            name=atom.name,
                            element=atom.element,
                            x=atom.x,
                            y=atom.y,
                            z=atom.z,
                            occupancy=atom.occupancy,
                            b_factor=atom.b_factor,
                            alt_loc=atom.alt_loc,
                        )
                    )
                new_atoms[name] = new_list
            new_residues.append(
                Residue(
                    name=res.name,
                    seq_id=res.seq_id,
                    atoms=new_atoms,
                    auth_seq_id=res.auth_seq_id,
                    ins_code=res.ins_code,
                )
            )
        new_bonds = [Bond(b.a1, b.a2, b.order) for b in self.bonds]
        return ProteinChain(
            pdb_id=self.pdb_id,
            model_id=self.model_id,
            chain_id=self.chain_id,
            entity_id=self.entity_id,
            auth_chain_id=self.auth_chain_id,
            polypeptide=self.polypeptide,
            entity_type=self.entity_type,
            residues=new_residues,
            bonds=new_bonds,
        )

    def perturb(self, radius: float, rng: np.random.Generator | None = None) -> None:
        """Apply random 3D perturbation to all atom coordinates in-place.

        Each atom is displaced by a random vector whose length is uniformly
        distributed in [0, *radius*].

        :param radius: Maximum displacement in Angstrom.
        :param rng: NumPy random generator (uses default entropy if ``None``).
        """
        # TODO: return a new object with perturbed atoms
        if rng is None:
            rng = np.random.default_rng()
        for res in self.residues:
            for atom_list in res.atoms.values():
                for atom in atom_list:
                    # Random direction on the unit sphere, scaled to [0, radius].
                    v = rng.normal(0, 1, 3)
                    v *= radius * rng.uniform(0, 1) ** (1 / 3) / np.linalg.norm(v)
                    atom.x += v[0]
                    atom.y += v[1]
                    atom.z += v[2]
                    atom._coord = None  # invalidate cached coordinate array

    def check_clean_status(self):
        """Check possible obstacles to invariant computing by running cleaning filters.

        Runs disorder, non-standard residue, and residue completeness checks to
        avoid fatal errors that may stop the computation of invariants.

        Stops when any check fails to save time.
        """
        if not self.polypeptide or self.is_empty:
            return

        import warnings

        from bri.filter import (
            disorder_check,
            residue_completeness_check,
            standard_residue_check,
        )

        df = self.to_dataframe(backbone_only=True)

        # Run essential checks
        disordered = disorder_check(df)
        if not disordered.empty:
            warnings.warn(
                f"{self} includes disordered atoms which may prevent the computation of invariants."
            )
            return

        non_std = standard_residue_check(df, label_length=3)
        if not non_std.empty:
            warnings.warn(
                f"{self} includes non-standard residues which may cause the loss of data."
            )
            return

        incomplete = residue_completeness_check(df)
        if not incomplete.empty:
            warnings.warn(
                f"{self} includes incomplete residues which may prevent the computation of invariants."
            )
            return

    def to_dataframe(self, backbone_only: bool = False) -> pd.DataFrame:
        """Convert to the legacy flat DataFrame format.

        :param backbone_only: If ``True``, only include backbone atoms (N, CA,
            C).
        :return: A DataFrame with columns matching the legacy
            ``Chain._coordinates`` schema (see
            :data:`~bri.structure.util.LEGACY_COLUMNS`), plus ``B_iso_or_equiv``
            (B-factor / pLDDT) and ``label_alt_id``. The B-factor is metadata
            only — it is not used for invariants.
        """
        rows: list[dict[str, Any]] = []
        backbone_set = {"N", "CA", "C"} if backbone_only else None
        for res in self.residues:
            for name, atom_list in res.atoms.items():
                if backbone_set is not None and name not in backbone_set:
                    continue
                for atom in atom_list:
                    rows.append(
                        {
                            "cate": "ATOM",
                            "residue_label": res.name,
                            "atom": name,
                            "entity_id": self.entity_id,
                            "chain_id": self.chain_id,
                            "auth_chain_id": self.auth_chain_id,
                            "residue_id": res.seq_id,
                            "auth_residue_id": (
                                res.auth_seq_id
                                if res.auth_seq_id is not None
                                else res.seq_id
                            ),
                            "x": atom.x,
                            "y": atom.y,
                            "z": atom.z,
                            "occupancy": str(atom.occupancy),
                            "B_iso_or_equiv": atom.b_factor,
                            "model_id": self.model_id,
                            "label_alt_id": atom.alt_loc,
                        }
                    )
        return pd.DataFrame(rows)

    @classmethod
    def from_cif(
        cls,
        path_or_id: str,
        model_id: int = 1,
        chain_id: str = "A",
        detect_bonds_flag: bool = False,
        check_clean_flag: bool = False,
    ) -> ProteinChain:
        """Build a ProteinChain from a CIF file path, URL, or PDB ID.

        The ``polypeptide`` flag is inferred from the entry's entity metadata.

        :param path_or_id: A local file path, an HTTP URL to a CIF file, or
            an ID: a PDB ID (``1hho``, ``pdb_00001hho``), an RCSB ID of a
            computed structure model (``AF_AFD3ZLC3F1``, ``MA_MAT3VR3931``)
            or an AlphaFold DB ID (``AF-D3ZLC3-F1``, optionally with
            ``-model_v6``; without it, the latest model).
        :param model_id: Model number to extract (default ``1``).
        :param chain_id: Chain identifier to extract (default ``"A"``).
        :param detect_bonds_flag: If ``True``, run bond detection after
            building.
        :param check_clean_flag: If ``True``, run
            :meth:`check_clean_status` after building to warn about residues
            that may prevent invariant computation.
        :return: The loaded :class:`ProteinChain`.
        :raises FileNotFoundError: An explicit local path does not exist, or
            AlphaFold DB has no such entry or model version.
        :raises OSError: A local file cannot be read or a network request fails.
        :raises InvalidFileError: CIF/BCIF data or required atom fields are invalid.
        :raises ValueError: The source is unsupported or the requested model/chain
            has no polymer atoms.
        """
        block, pdb_id = load_cif_block(path_or_id)
        _, polypeptide, entity_type = asym_entity_info(block).get(
            chain_id, (0, False, "")
        )
        # entity_id and auth_chain_id are inferred from the chain's atoms.
        return cls.from_cif_block(
            block,
            pdb_id,
            model_id,
            chain_id,
            polypeptide=polypeptide,
            entity_type=entity_type,
            detect_bonds_flag=detect_bonds_flag,
            check_clean_flag=check_clean_flag,
            source=path_or_id,
        )

    @classmethod
    def from_pdb(
        cls,
        file_path: str,
        model_id: int = 1,
        chain_id: str = "A",
        detect_bonds_flag: bool = False,
        check_clean_flag: bool = False,
    ) -> ProteinChain:
        """Build a ProteinChain from a PDB file.

        It reads a PDB file, extracts a single model and chain, and keeps
        its polymer residues: ``ATOM`` records plus ``HETATM`` amino acids and
        nucleotides such as MSE. Ligands, ions and waters are left out, as in
        :meth:`from_cif`; load them with
        ``ProteinEntry.from_pdb(..., include_non_polymers=True)``.

        :param file_path: Path to a PDB-format file.
        :param model_id: Model number to extract (1-indexed, default ``1``).
        :param chain_id: Chain identifier to extract (default ``"A"``).
        :param detect_bonds_flag: If ``True``, run bond detection after
            building.
        :param check_clean_flag: If ``True``, run
            :meth:`check_clean_status` after building to warn about residues
            that may prevent invariant computation.
        :return: The loaded :class:`ProteinChain`.
        :raises ValueError: The file has no such model, or the chain has no
            polymer atoms in it.
        """
        pdb_id, models = read_pdb(file_path, model_id)
        _, model = models[0]
        atom_data = pdb_atom_data(model, model_id)

        # Keep the polymer atoms of the requested chain, as from_cif does:
        # ligands, ions and waters are not part of a ProteinChain.
        is_polymer, _ = pdb_atom_classes(model)
        mask = is_polymer & (atom_data["chain_id"] == chain_id)
        if not mask.any():
            raise ValueError(
                f"Chain {chain_id!r} has no polymer atoms in model {model_id} "
                f"of {Path(file_path)}."
            )
        chain_atom_data = {k: v[mask] for k, v in atom_data.items()}
        polypeptide = pdb_is_polypeptide(chain_atom_data)

        chain = cls.from_dict(
            pdb_id=pdb_id,
            model_id=model_id,
            chain_id=chain_id,
            atom_data=chain_atom_data,
            auth_chain_id=chain_id,  # PDB chain IDs are author chain IDs
            polypeptide=polypeptide,
            entity_type="polypeptide(L)" if polypeptide else "",
            detect_bonds_flag=detect_bonds_flag,
            check_clean_flag=check_clean_flag,
        )
        return chain

    @classmethod
    def from_cif_block(
        cls,
        block: BinaryCIFBlock | CIFBlock,
        pdb_id: str,
        model_id: int,
        chain_id: str,
        entity_id: int | None = None,
        auth_chain_id: str | None = None,
        polypeptide: bool = False,
        entity_type: str = "",
        detect_bonds_flag: bool = False,
        check_clean_flag: bool = False,
        *,
        source: str | Path | None = None,
    ) -> ProteinChain:
        """Build a ProteinChain from a parsed mmCIF block.

        :param block: A mmCIF block from biotite (``CIFFile`` or
            ``BinaryCIFFile``).
        :param pdb_id: PDB identifier.
        :param model_id: Model number to extract. It is converted to ``int``,
            so ``1.0`` (e.g. from a CSV column with missing values) or ``"1"``
            also select model 1.
        :param chain_id: Chain identifier to extract.
        :param entity_id: Entity identifier. ``None`` (default) infers it as
            :meth:`ProteinEntry.from_cif` does: from ``label_entity_id``, else
            from the ``struct_asym`` table.
        :param auth_chain_id: Author chain identifier. ``None`` (default)
            infers it from ``auth_asym_id``, else uses *chain_id*.
        :param detect_bonds_flag: If ``True``, run bond detection after
            building.
        :param check_clean_flag: If ``True``, run
            :meth:`check_clean_status` after building to warn about residues
            that may prevent invariant computation.
        :param source: Optional source path/URL for diagnostics; defaults to *pdb_id*.
        :return: The loaded :class:`ProteinChain`.
        :raises InvalidFileError: CIF/BCIF data or required atom fields are invalid.
        :raises TypeError: *model_id* is not a whole number.
        :raises ValueError: *model_id* is below 1, or the requested model/chain
            has no polymer atoms.
        """
        try:
            number = int(model_id)
        except (TypeError, ValueError, OverflowError) as e:
            raise TypeError(f"model_id must be an integer, got {model_id!r}") from e
        if number != float(model_id):  # int() alone would truncate 1.5 to 1
            raise TypeError(f"model_id must be an integer, got {model_id!r}")
        model_id = number
        if model_id < 1:
            raise ValueError("model_id must be positive")
        source = pdb_id if source is None else source
        atom_data = cif_atom_data(block, source)

        model_mask = atom_data["model_id"] == model_id
        if not model_mask.any():
            raise ValueError(f"Model {model_id} has no polymer atoms in {source!r}")
        mask = model_mask & (atom_data["chain_id"] == chain_id)
        if not mask.any():
            raise ValueError(
                f"Chain {chain_id!r} has no polymer atoms in model {model_id} of {source!r}"
            )
        filtered = {key: values[mask] for key, values in atom_data.items()}
        if entity_id is None or auth_chain_id is None:
            found_entity, found_auth = cif_chain_ids(
                filtered, chain_id, asym_entity_info(block)
            )
            entity_id = found_entity if entity_id is None else entity_id
            auth_chain_id = found_auth if auth_chain_id is None else auth_chain_id

        return cls.from_dict(
            pdb_id=pdb_id,
            model_id=model_id,
            chain_id=chain_id,
            atom_data=filtered,
            entity_id=entity_id,
            auth_chain_id=auth_chain_id,
            polypeptide=polypeptide,
            entity_type=entity_type,
            detect_bonds_flag=detect_bonds_flag,
            check_clean_flag=check_clean_flag,
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        pdb_id: str,
        model_id: int,
        chain_id: str,
        entity_id: int = 0,
        auth_chain_id: str = "",
        polypeptide: bool = False,
        entity_type: str = "",
        detect_bonds_flag: bool = False,
        check_clean_flag: bool = False,
    ) -> ProteinChain:
        """Build a ProteinChain from a legacy flat DataFrame.

        The DataFrame must contain at minimum the columns:
        ``residue_id``, ``residue_label``, ``atom``, ``x``, ``y``, ``z``.
        Optional columns are read as by :meth:`from_dict`: ``id`` (or
        ``serial``), ``type_symbol``, ``occupancy``, ``B_iso_or_equiv``,
        ``label_alt_id``, ``auth_residue_id`` and ``pdbx_PDB_ins_code``.

        Rows are grouped into residues by ``residue_id``, in order of first
        appearance. Rows whose ``residue_id`` is not an integer (e.g. ``"."``
        for a ligand) are skipped, and unreadable serials, occupancies and
        B-factors become ``0``, ``1.0`` and ``0.0``. Without an ``id`` /
        ``serial`` column, atoms are numbered 1, 2, ... in row order; this is
        the case for frames from :meth:`to_dataframe`, which writes no serials.

        :param df: Legacy atom-table DataFrame.
        :param pdb_id: PDB identifier.
        :param model_id: Model number.
        :param chain_id: Chain identifier.
        :param entity_id: Entity identifier.
        :param auth_chain_id: Author chain identifier.
        :param detect_bonds_flag: If ``True``, run bond detection after
            building.
        :param check_clean_flag: If ``True``, run
            :meth:`check_clean_status` after building to warn about residues
            that may prevent invariant computation.
        :return: The loaded :class:`ProteinChain`.
        """

        def convert(
            values: Iterable[Any], to: Callable[[Any], Any], default: Any
        ) -> list[Any]:
            """``to(value)`` for every value, or *default* where that fails."""
            converted = []
            for value in values:
                try:
                    converted.append(to(value))
                except (ValueError, TypeError):
                    converted.append(default)
            return converted

        # Keep rows with an integer residue number, then bring the rows of
        # each number together in order of first appearance; the stable sort
        # keeps the row order within a residue. from_dict() then reads every
        # number as one residue (split further only by insertion codes).
        numbers = convert(df["residue_id"], int, None)
        kept = np.flatnonzero([number is not None for number in numbers])
        residue_ids = np.array([numbers[i] for i in kept], dtype=np.int64)
        order = np.argsort(pd.factorize(residue_ids)[0], kind="stable")
        rows = df.iloc[kept[order]]

        atom_data: dict[str, Any] = {
            "residue_id": residue_ids[order],
            "residue_label": rows["residue_label"].to_numpy(),
            "atom": rows["atom"].to_numpy(),
            "x": rows["x"].to_numpy(),
            "y": rows["y"].to_numpy(),
            "z": rows["z"].to_numpy(),
            # Without the column the author number is unknown, not the
            # residue number that from_dict() would assume.
            "auth_residue_id": (
                rows["auth_residue_id"].to_numpy()
                if "auth_residue_id" in rows.columns
                else np.full(len(rows), None, dtype=object)
            ),
        }
        serial_column = next((c for c in ("id", "serial") if c in rows.columns), None)
        if serial_column is not None:
            atom_data["id"] = convert(rows[serial_column], int, 0)
        if "occupancy" in rows.columns:
            atom_data["occupancy"] = convert(rows["occupancy"], float, 1.0)
        if "B_iso_or_equiv" in rows.columns:
            atom_data["B_iso_or_equiv"] = convert(rows["B_iso_or_equiv"], float, 0.0)
        for column in ("type_symbol", "label_alt_id", "pdbx_PDB_ins_code"):
            if column in rows.columns:
                atom_data[column] = rows[column].to_numpy()

        return cls.from_dict(
            pdb_id=pdb_id,
            model_id=model_id,
            chain_id=chain_id,
            atom_data=atom_data,
            entity_id=entity_id,
            auth_chain_id=auth_chain_id,
            polypeptide=polypeptide,
            entity_type=entity_type,
            detect_bonds_flag=detect_bonds_flag,
            check_clean_flag=check_clean_flag,
        )

    @classmethod
    def from_dict(
        cls,
        pdb_id: str,
        model_id: int,
        chain_id: str,
        atom_data: dict[str, Any],
        entity_id: int = 0,
        auth_chain_id: str = "",
        polypeptide: bool = False,
        entity_type: str = "",
        detect_bonds_flag: bool = False,
        check_clean_flag: bool = False,
    ) -> ProteinChain:
        """Build a ProteinChain directly from column arrays.

        :param pdb_id: PDB identifier.
        :param model_id: Model number.
        :param chain_id: Chain identifier.
        :param atom_data: Dict mapping column names to equal-length arrays.
            **Required** keys: ``residue_id``, ``residue_label``, ``atom``,
            ``x``, ``y``, ``z``. Optional keys: ``id`` (serial),
            ``type_symbol`` (element), ``occupancy``, ``B_iso_or_equiv``
            (B-factor), ``label_alt_id``, ``auth_residue_id``,
            ``pdbx_PDB_ins_code`` (insertion code). Atoms of one residue
            must be contiguous; a residue is a run of atoms with the same
            ``residue_id`` and insertion code.
        :param entity_id: Entity identifier (default ``0``).
        :param auth_chain_id: Author chain identifier.
        :param polypeptide: Whether the chain is a polypeptide.
        :param entity_type: Entity type string.
        :param detect_bonds_flag: If ``True``, run bond detection after
            building.
        :param check_clean_flag: If ``True``, run
            :meth:`check_clean_status` after building to warn about residues
            that may prevent invariant computation.
        :return: The loaded :class:`ProteinChain`.
        """
        n_atoms = len(atom_data["residue_id"])

        # -- Pull columns, avoiding copies when dtype already matches --------
        def _as_arr(val: Any, dtype: Any = None):  # pyright: ignore[reportExplicitAny]
            arr = np.asarray(val) if not isinstance(val, np.ndarray) else val
            if dtype is not None and arr.dtype != dtype:
                return arr.astype(dtype, copy=False)
            return arr

        res_ids = _as_arr(atom_data["residue_id"])
        res_labels = _as_arr(atom_data["residue_label"])
        atom_names = _as_arr(atom_data["atom"])
        xs = _as_arr(atom_data["x"], np.float64)
        ys = _as_arr(atom_data["y"], np.float64)
        zs = _as_arr(atom_data["z"], np.float64)

        # Optional columns
        serials_arr = atom_data.get("id", atom_data.get("serial"))
        if serials_arr is None:
            serials_arr = np.arange(1, n_atoms + 1)
        else:
            serials_arr = _as_arr(serials_arr, np.int64)

        elements_arr = atom_data.get("type_symbol")
        if elements_arr is None:
            elements_arr = np.full(n_atoms, "", dtype=object)
        else:
            elements_arr = _as_arr(elements_arr)

        occupancies_arr = atom_data.get("occupancy")
        if occupancies_arr is None:
            occupancies_arr = np.ones(n_atoms, dtype=np.float64)
        else:
            occupancies_arr = _as_arr(occupancies_arr, np.float64)

        bfactors_arr = atom_data.get("B_iso_or_equiv")
        if bfactors_arr is None:
            bfactors_arr = np.zeros(n_atoms, dtype=np.float64)
        else:
            bfactors_arr = _as_arr(bfactors_arr, np.float64)

        altlocs_arr = atom_data.get("label_alt_id")
        if altlocs_arr is None:
            altlocs_arr = np.full(n_atoms, ".")
        else:
            altlocs_arr = normalize_alt_locs(altlocs_arr)  # blank, "?" -> "."

        auth_rids_arr = atom_data.get("auth_residue_id")
        if auth_rids_arr is None:
            auth_rids_arr = res_ids

        # Insertion codes ("A" in residue 52A) separate residues that share an
        # author number; "" means the residue has none.
        ins_codes_arr = atom_data.get("pdbx_PDB_ins_code")
        if ins_codes_arr is None:
            ins_codes = np.full(n_atoms, "")
        else:
            ins_codes = normalize_ins_codes(_as_arr(ins_codes_arr))

        # -- Residue grouping -------------------------------------------------
        # The atoms of one residue are contiguous, so a residue is a *run* of
        # atoms with the same residue number and insertion code. Runs, not
        # distinct numbers, are the unit: a number can come back later in a
        # chain (e.g. waters renumbered from 1), and insertion codes split
        # residues that share a number (52, 52A).
        changed = (res_ids[1:] != res_ids[:-1]) | (ins_codes[1:] != ins_codes[:-1])
        boundaries = np.flatnonzero(changed) + 1
        starts = np.concatenate([[0], boundaries]) if n_atoms else boundaries
        ends = np.concatenate([boundaries, [n_atoms]]) if n_atoms else boundaries

        # Per-atom values as Python lists: reading a numpy array element by
        # element creates a numpy scalar for every value, which costs more
        # than building the Atom itself. The numeric columns are int64 /
        # float64 here, so tolist() gives int / float; text columns keep the
        # str() conversion in case they hold other objects.
        names = [str(v) for v in atom_names.tolist()]
        elements = [str(v) for v in elements_arr.tolist()]
        alt_locs = [str(v) for v in altlocs_arr.tolist()]
        serials = serials_arr.tolist()
        x_values, y_values, z_values = xs.tolist(), ys.tolist(), zs.tolist()
        occupancies = occupancies_arr.tolist()
        b_factors = bfactors_arr.tolist()

        residues: list[Residue] = []
        for start, end in zip(starts.tolist(), ends.tolist()):
            res_name = str(res_labels[start])

            atoms: dict[str, list[Atom]] = {}
            for idx in range(start, end):
                name = names[idx]
                atm = Atom(
                    serial=serials[idx],
                    name=name,
                    element=elements[idx],
                    x=x_values[idx],
                    y=y_values[idx],
                    z=z_values[idx],
                    occupancy=occupancies[idx],
                    b_factor=b_factors[idx],
                    alt_loc=alt_locs[idx],
                )
                atoms.setdefault(name, []).append(atm)

            # Auth residue id
            auth_rid: int | None = None
            if auth_rids_arr is not None:
                try:
                    auth_rid = int(auth_rids_arr[start])
                except (ValueError, TypeError):
                    auth_rid = None

            residues.append(
                Residue(
                    name=res_name,
                    seq_id=int(res_ids[start]),
                    atoms=atoms,
                    auth_seq_id=auth_rid,
                    ins_code=str(ins_codes[start]),
                )
            )

        chain = cls(
            pdb_id=pdb_id,
            model_id=model_id,
            chain_id=chain_id,
            entity_id=entity_id,
            auth_chain_id=auth_chain_id,
            polypeptide=polypeptide,
            entity_type=entity_type,
            residues=residues,
        )
        if detect_bonds_flag:
            chain.bonds = detect_bonds(chain)
            chain._rebuild_index()
        if check_clean_flag:
            _ = chain.check_clean_status()
        return chain

    def slice_residues(
        self,
        start_seq_id: int | None = None,
        end_seq_id: int | None = None,
        chain_length: int | None = None,
    ) -> ProteinChain:
        """Return a new ProteinChain filtered to residues in [start, end), or a given
        length from the start.

        If neither of `end_seq_id` or `chain_length` is given, all residues from start
        will be included. However, if both `end_seq_id` and `chain_length` are given,
        an Exception will be raised.

        :param start_seq_id: Inclusive start residue seq_id. If ``None``, starts
            from the beginning of the chain.
        :param end_seq_id: Exclusive end residue seq_id. If ``None``, includes
            residues from start.
        :param chain_length: Length of the chain to include. If ``None``,
            includes residues from start.
        :return: A new chain containing only residues in the specified range.
        """
        if start_seq_id is None:
            start_seq_id = self.residues[0].seq_id
        if end_seq_id is None:
            if chain_length is None:
                end_seq_id = self.residues[-1].seq_id + 1
            else:
                end_seq_id = start_seq_id + chain_length
        elif chain_length is not None:
            raise ValueError("Cannot receive 3 arguments at the same time.")

        filtered = [r for r in self.residues if start_seq_id <= r.seq_id < end_seq_id]
        sliced_chain = ProteinChain(
            pdb_id=self.pdb_id,
            model_id=self.model_id,
            chain_id=self.chain_id,
            entity_id=self.entity_id,
            auth_chain_id=self.auth_chain_id,
            polypeptide=self.polypeptide,
            entity_type=self.entity_type,
            residues=filtered,
            bonds=list(self.bonds),
        )
        if sliced_chain.bonds:
            sliced_chain.bonds = detect_bonds(sliced_chain)
            sliced_chain._rebuild_index()

        return sliced_chain

    def generate_BID(self, invariant: pd.DataFrame | None = None):
        """Generate a Backbone Invariant Diagram (BID).

        Plots the nine coordinate-based BRI values along the chain as nine
        stacked line traces (one per atom coordinate), making it easy to spot
        regular regions (flat traces) versus loops and turns (spikes). N, Cα,
        and C coordinates are drawn in red, green, and blue respectively.

        :param invariant: A pre-computed BRI DataFrame. If ``None``, the BRI is
            computed internally via :meth:`get_invariant`.
        :return: The matplotlib :class:`~matplotlib.figure.Figure` containing
            the BID plot.
        """
        from matplotlib import pyplot as plt

        tick_step = 10
        colors = ("red", "green", "blue")
        fig, axes = plt.subplots(9, 1, sharex=True, figsize=(16, 8))

        if invariant is None:
            invariant = self.get_invariant()
        if invariant.empty:
            return fig

        residue_id = invariant.loc[:, "residue_id"]
        bri = invariant.loc[
            :, ["x(N)", "y(N)", "z(N)", "x(A)", "y(A)", "z(A)", "x(C)", "y(C)", "z(C)"]
        ]
        left, right = int(residue_id.min()), int(residue_id.max())
        tick_l = ((left + tick_step - 1) // tick_step) * tick_step
        tick_r = (right // tick_step + 1) * tick_step

        for i, col in enumerate(bri.columns):
            axes[i].plot(residue_id, bri[col], marker=".", color=colors[i % 3])

            axes[i].set_xlim(left - 0.5, right + 0.5)
            axes[i].set_xticks(range(tick_l, tick_r, tick_step))
            axes[i].set_ylim(-2, 2)
            axes[i].set_ylabel(col, fontsize=8, rotation=0)
            axes[i].grid(axis="y", alpha=0.4)

        axes[-1].set_xlabel("Residue number")
        fig.tight_layout()  # pyright:ignore[reportAttributeAccessIssue]
        return fig

    def generate_BIB(self, invariant: pd.DataFrame | None = None):
        """Generate a Backbone Invariant Barcode (BIB).

        Renders the same nine BRI coordinates as three colour-coded strips
        (one per backbone atom N, Cα, C), where the x, y, z components map to
        red, green, and blue intensity. This compact view exposes
        structure-wide patterns across hundreds of residues at a glance.

        :param invariant: A pre-computed BRI DataFrame. If ``None``, the BRI is
            computed internally via :meth:`get_invariant`.
        :return: The matplotlib :class:`~matplotlib.figure.Figure` containing
            the BIB plot.
        """
        from matplotlib import pyplot as plt

        tick_step = 10
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(16, 3))
        if invariant is None:
            invariant = self.get_invariant()
        if invariant.empty:
            return fig

        residue_id = invariant.loc[:, "residue_id"]
        bri = invariant[
            ["x(N)", "y(N)", "z(N)", "x(A)", "y(A)", "z(A)", "x(C)", "y(C)", "z(C)"]
        ].astype("float")
        bri = (bri + 2) / 4
        bri.iloc[0] = [1] * 9
        left, right = int(residue_id.min()), int(residue_id.max())
        tick_l = ((left + tick_step - 1) // tick_step) * tick_step
        tick_r = (right // tick_step + 1) * tick_step

        for i in range(3):
            data = bri.iloc[:, i * 3 : i * 3 + 3]

            axes[i].set_ylabel(bri.columns[i * 3 + 1][2], fontsize=8, rotation=0)
            axes[i].tick_params(axis="y", left=False, labelleft=False)
            axes[i].set_xticks(range(tick_l, tick_r, tick_step))
            axes[i].set_xlim(left - 0.5, right + 0.5)
            axes[i].imshow(
                data.values.reshape(1, -1, 3),
                aspect="auto",
                extent=(left - 0.5, right + 0.5, 0.5, -0.5),
                norm="linear",
            )
        axes[-1].set_xlabel("Residue number")

        fig.tight_layout()  # pyright:ignore[reportAttributeAccessIssue]
        return fig

    @property
    def is_empty(self) -> bool:
        """True if this chain has no residues."""
        return len(self.residues) == 0

    @property
    def num_residues(self) -> int:
        """Number of residues in the chain."""
        return len(self.residues)

    @property
    def num_atoms(self) -> int:
        """Total number of atoms across all residues (all conformations)."""
        return sum(sum(len(lst) for lst in r.atoms.values()) for r in self.residues)

    @property
    def num_backbone_atoms(self) -> int:
        """Count of N + CA + C atoms (max 3 per residue, primary conformation)."""
        return sum(
            sum(1 for k in ("N", "CA", "C") if r.atoms.get(k)) for r in self.residues
        )

    # -- Dunder methods --------------------------------------------------

    def __repr__(self) -> str:
        kind = "polypeptide" if self.polypeptide else "non-polypeptide"
        return (
            f"ProteinChain(pdb={self.pdb_id}, model={self.model_id}, "
            f"chain={self.chain_id}, {kind}, length={self.num_residues}, "
            f"atoms={self.num_atoms}"
        )

    def __len__(self) -> int:
        return self.num_residues

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ProteinChain):
            return NotImplemented
        return (
            self.pdb_id == other.pdb_id
            and self.model_id == other.model_id
            and self.chain_id == other.chain_id
        )

    def __hash__(self) -> int:
        return hash((self.pdb_id, self.model_id, self.chain_id))


def _residue_bonds(
    residue: Residue, topology: Iterable[tuple[str, str, str]]
) -> list[Bond]:
    """Bonds between the atoms of *residue* that *topology* connects.

    Uses a fast path when both atoms have a single conformation (the common
    case). Otherwise conformations are matched by alternate location: atoms
    sharing an altloc label are bonded to each other, in the order of the
    first atom's conformations, and when the two atoms share no label every
    combination is bonded.

    :param residue: The residue whose atoms are bonded.
    :param topology: ``(atom1, atom2, order)`` triples for the residue type,
        e.g. from the Chemical Component Dictionary.
    :return: The bonds found; pairs with a missing atom are skipped.
    """
    bonds: list[Bond] = []
    for a1_name, a2_name, bt in topology:
        a1_list = residue.atoms.get(a1_name, [])
        a2_list = residue.atoms.get(a2_name, [])
        if not a1_list or not a2_list:
            continue

        # Fast path: single conformation for both atoms
        if len(a1_list) == 1 and len(a2_list) == 1:
            bonds.append(Bond(a1_list[0].serial, a2_list[0].serial, bt))
            continue

        # Slow path: match by altloc. A list, not a set intersection: the
        # order of a set of strings changes with Python's per-process hash
        # seed, and so would the bond order (clash detection follows it).
        a1_by_alt = {a.alt_loc: a for a in a1_list}
        a2_by_alt = {a.alt_loc: a for a in a2_list}
        common = [altloc for altloc in a1_by_alt if altloc in a2_by_alt]
        if common:
            for altloc in common:
                bonds.append(
                    Bond(a1_by_alt[altloc].serial, a2_by_alt[altloc].serial, bt)
                )
        else:
            for a1, a2 in product(a1_list, a2_list):
                bonds.append(Bond(a1.serial, a2.serial, bt))
    return bonds


def detect_bonds(chain: ProteinChain) -> list[Bond]:
    """Detect all covalent bonds in a chain using known chemical topology.

    Detects two categories of bonds:

    1. **Intra-residue bonds** (backbone + side-chain): The bonds of each
       component in bri's copy of the Chemical Component Dictionary (see
       :mod:`bri.structure.ccd`), modified residues such as MSE included.
       Components it does not have receive no intra-residue bonds.
    2. **Peptide bonds** (between residues): C(i) → N(i+1).

    Uses a fast path when atoms have single conformations (the common case),
    avoiding dict/set construction for altloc matching.

    :param chain: The chain to detect bonds for. Atoms must already be placed
        in residues.
    :return: Detected bonds. The caller should assign them to ``chain.bonds``
        and call ``chain._rebuild_index()`` afterwards.
    """
    bonds: list[Bond] = []
    _rb_cache: dict[str, Sequence[tuple[str, str, str]]] = {}

    for i, residue in enumerate(chain.residues):
        # -- Intra-residue bonds (backbone + side-chain, from CCD CIF) --
        rname = residue.name
        if rname not in _rb_cache:
            _rb_cache[rname] = residue_bonds(rname) or ()
        bonds.extend(_residue_bonds(residue, _rb_cache[rname]))

        # -- Inter-residue peptide bond: C(i) → N(i+1) --
        if i + 1 < len(chain.residues):
            c_list = residue.atoms.get("C", [])
            n_list = chain.residues[i + 1].atoms.get("N", [])

            if (
                (chain.residues[i + 1].seq_id > residue.seq_id + 1)
                or not c_list
                or not n_list
            ):
                continue

            # Fast path: single conformation for both atoms
            if len(c_list) == 1 and len(n_list) == 1:
                bonds.append(Bond(c_list[0].serial, n_list[0].serial))
                continue

            # Slow path: match by altloc, in a reproducible order (see
            # _residue_bonds).
            c_by_alt = {a.alt_loc: a for a in c_list}
            n_by_alt = {a.alt_loc: a for a in n_list}
            common = [altloc for altloc in c_by_alt if altloc in n_by_alt]
            if common:
                for altloc in common:
                    bonds.append(Bond(c_by_alt[altloc].serial, n_by_alt[altloc].serial))
            else:
                for a1, a2 in product(c_list, n_list):
                    bonds.append(Bond(a1.serial, a2.serial))

    return bonds


def detect_non_polymer_bonds(groups: list[ProteinChain]) -> None:
    """Add the bonds inside each residue of non-polymer groups, from the CCD.

    Waters, ions and ligands are not linked by peptide bonds, so only bonds
    inside residues are added here; links between molecules (e.g. a sugar
    chain, or a metal bound to a histidine) are kept in
    :attr:`ProteinEntry.links`. Components that bri's copy of the CCD does
    not have (newer ones) get no bonds, and one warning names them.

    :param groups: Non-polymer groups; their ``bonds`` are replaced in place.
    """
    unknown: set[str] = set()
    for group in groups:
        bonds: list[Bond] = []
        for residue in group.residues:
            topology = residue_bonds(residue.name)
            if topology is None:
                unknown.add(residue.name)
                continue
            bonds.extend(_residue_bonds(residue, topology))
        group.bonds = bonds
        group._rebuild_index()
    if unknown:
        LOGGER.warning(
            "Components of %s that bri's CCD (source of %s) does not have get no "
            + "bonds: %s",
            groups[0].pdb_id,
            str(ccd_info()["source_modified"])[:10],
            ", ".join(sorted(unknown)),
        )


def perturb_chain(
    chain: ProteinChain,
    radius: float,
    rng: np.random.Generator | None = None,
) -> ProteinChain:
    """Return a new ProteinChain with perturbed atom coordinates.

    :param chain: Source chain.
    :param radius: Maximum perturbation distance in Angstrom.
    :param rng: NumPy random generator.
    :return: A deep copy with perturbed coordinates.
    """
    new_chain = chain.clone()
    new_chain.perturb(radius, rng)
    return new_chain
