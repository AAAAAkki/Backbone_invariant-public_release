# -*- coding = utf-8 -*-
"""Entries (:class:`ProteinEntry`): the chains, non-polymers and links of one
structure."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from biotite.structure.io.pdbx import BinaryCIFBlock, CIFBlock

from bri.base.math_base import BoolArray, DataArray
from bri.invariant import InvariantType

from .atom import Atom, Bond
from .chain import ProteinChain, detect_non_polymer_bonds
from .cif import (
    asym_entity_info,
    cif_atom_data,
    cif_chain_ids,
    load_cif_block,
    parse_disulfide_conns,
    parse_struct_conn_links,
)
from .links import detect_entry_disulfides, resolve_disulfide_bonds, resolve_links
from .pdb import pdb_atom_classes, pdb_atom_data, pdb_is_polypeptide, read_pdb
from .residue import Residue
from .util import LEGACY_COLUMNS, PDB_SUFFIXES, group_by_model_and_chain, split_groups

__all__ = [
    "ProteinEntry",
    "on_entry",
]


def on_entry(chain_ids: list[str] | None = None, **kwargs):
    """Decorator: apply a chain-wise function to matching chains of a :class:`ProteinEntry`.

    Chains can be selected with keyword arguments matching :class:`ProteinChain` attributes.
    Scalar values require exact equality; list/tuple/set values check membership.

    :param chain_ids: Convenience shorthand for ``chain_id=chain_ids``.
    :param kwargs: Attribute filters (e.g. ``model_id=1``,
        ``chain_id=['A','B','C']``). Each key must be a field of
        :class:`ProteinChain`. When no filters are given, **all** chains in the
        entry are used.
    :return: A decorator that transforms a chain-wise function into an
        entry-wise function.

    Example::

        >>> from bri.invariant import get_invariant_from_structure
        >>> # all chains in the entry:
        >>> get_entry_invariants = on_entry()(get_invariant_from_structure)
        >>> df = get_entry_invariants(entry, ext=True)
        >>> # by chain IDs (shorthand):
        >>> on_entry(chain_ids=['A', 'B'])(func)
        >>> # by model and chain (flexible kwargs):
        >>> on_entry(model_id=1, chain_id=['A', 'B', 'C'])(func)
        >>> on_entry(model_id=[1, 2], chain_id=['A', 'B'])(func)
    """
    # Resolve chain_id from kwargs vs chain_ids shorthand.
    if chain_ids is not None:
        if "chain_id" in kwargs:
            raise ValueError(
                "Cannot specify both chain_ids and chain_id; use one or the other."
            )
        kwargs["chain_id"] = chain_ids

    def decorator(func_on_chain):
        def wrapper(entry: ProteinEntry, *args, **func_kwargs):
            if kwargs:
                chains = [c for c in entry.chains if c.match(**kwargs)]
            else:
                chains = list(entry.chains)

            results = []
            for chain in chains:
                result = func_on_chain(chain, *args, **func_kwargs)
                if result is not None:
                    results.append(result)
            if not results:
                return pd.DataFrame()
            output = pd.concat(results, ignore_index=True)
            output.insert(0, "pdb_id", entry.pdb_id)
            return output

        return wrapper

    return decorator


@dataclass
class ProteinEntry:
    """A PDB/mmCIF entry containing one or more protein chains.

    :param pdb_id: PDB entry identifier.
    :param chains: List of ``ProteinChain`` objects: the polymer chains.
    :param metadata: Arbitrary entry-level metadata (entity info, deposition
        date, etc.).
    :param non_polymers: Non-polymer molecules: ligands, ions, waters and
        branched carbohydrates. Only filled when a loader is called with
        ``include_non_polymers=True``. Each group is a :class:`ProteinChain`
        with ``polypeptide=False`` whose ``entity_type`` says what it holds
        (``"non-polymer"``, ``"water"``, ``"branched"``); see
        :meth:`from_cif` and :meth:`from_pdb` for how atoms are grouped.
        They are kept out of :attr:`chains`, so every chain-based count,
        filter and invariant is unaffected by loading them.
    :param links: Connections between residues declared in the mmCIF
        ``struct_conn`` table (types in
        :data:`~bri.structure.util.LINK_TYPES`): covalent links such as
        glycosylation or a covalently bound inhibitor, disulfides and metal
        coordination. Each is a :class:`Bond` between atom serials whose
        ``order`` is the connection type in upper case (``"COVALE"``,
        ``"DISULF"``, ``"METALC"``). Filled by :meth:`from_cif` with
        ``detect_bonds_flag=True`` for the atoms that were loaded, so links to
        ligands and waters also need ``include_non_polymers=True``.
        Disulfides also stay in the ``bonds`` of the chains they join, as
        before. PDB-format files give no links.
    """

    pdb_id: str
    chains: list[ProteinChain] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)  # pyright:ignore[reportMissingTypeArgument]
    non_polymers: list[ProteinChain] = field(default_factory=list)
    links: list[Bond] = field(default_factory=list)

    def __getitem__(self, key: str) -> ProteinChain:
        """Get a chain by its chain_id."""
        for c in self.chains:
            if c.chain_id == key:
                return c
        raise KeyError(f"Chain '{key}' not found in entry {self.pdb_id}")

    def get_chains(self, **filters) -> list[ProteinChain]:  # pyright:ignore[reportMissingParameterType]
        """Return every chain whose attributes satisfy *filters*.

        Filters are interpreted by :meth:`ProteinChain.match` (exact value,
        membership via list/tuple/set, or a per-attribute callable) and
        combined by AND. Returns an empty list when nothing matches.

        Examples
        --------
        >>> entry.get_chains(chain_id="A")
        >>> entry.get_chains(model_id=1, chain_id=["A", "B"])
        >>> entry.get_chains(polypeptide=True, num_residues=lambda n: n > 100)
        """
        return [c for c in self.chains if c.match(**filters)]

    def iter_chains(self) -> Iterator[ProteinChain]:
        """Iterate over the chains in this entry."""
        yield from self.chains

    def iter_residues(self) -> Iterator[Residue]:
        """Iterate over every residue across all chains."""
        for chain in self.chains:
            yield from chain.residues

    def iter_atoms(self) -> Iterator[Atom]:
        """Iterate over primary-conformation atoms in all chains."""
        for chain in self.chains:
            for residue in chain.residues:
                for atom_list in residue.atoms.values():
                    if atom_list:
                        yield atom_list[0]

    def iter_all_atoms(self) -> Iterator[Atom]:
        """Iterate over ALL atoms including alternate conformations."""
        for chain in self.chains:
            for residue in chain.residues:
                for atom_list in residue.atoms.values():
                    yield from atom_list

    @property
    def num_chains(self) -> int:
        """Number of chains in this entry."""
        return len(self.chains)

    @property
    def num_residues(self) -> int:
        """Total number of residues across all chains."""
        return sum(c.num_residues for c in self.chains)

    @property
    def num_atoms(self) -> int:
        """Total number of atoms across all chains (all conformations)."""
        return sum(c.num_atoms for c in self.chains)

    @property
    def peptide(self) -> bool:
        """True if the entry contains polypeptide entities."""
        return any(c.polypeptide for c in self.chains)

    def to_dataframe(self, backbone_only: bool = False) -> pd.DataFrame:
        """Convert all chains to a single legacy DataFrame.

        :param backbone_only: If ``True``, only include backbone atoms (N, CA,
            C).
        :return: One row per atom across all chains, with the columns listed in
            :data:`~bri.structure.util.LEGACY_COLUMNS`.
        """
        dfs = [c.to_dataframe(backbone_only) for c in self.chains]
        if not dfs:
            return pd.DataFrame(columns=LEGACY_COLUMNS)
        return pd.concat(dfs, ignore_index=True)

    def get_entry_invariant(
        self, invariant_type: InvariantType = "bri", **chain_filters
    ) -> pd.DataFrame:
        """Compute backbone rigid invariants for the whole entry.

        Computes the invariant for every matching (and eligible) chain and
        concatenates the results into one DataFrame with a leading ``pdb_id``
        column.

        :param invariant_type: ``"bri"``, ``"lai"`` or ``"all"``; see
            :meth:`ProteinChain.get_invariant`.
        :param chain_filters: :class:`ProteinChain` attribute filters selecting
            which chains to include (e.g. ``model_id=1``, ``chain_id="A"``).
            Omit to process every chain.
        :return: Invariants for all matching chains, prefixed with a
            ``pdb_id`` column.
        """

        chains = [c for c in self.chains if c.match(**chain_filters)]
        invariants = [c.get_invariant(invariant_type=invariant_type) for c in chains]
        if not invariants:
            return pd.DataFrame()
        output = pd.concat(invariants, ignore_index=True)
        output.insert(0, "pdb_id", self.pdb_id)

        return output

    def save_invariant(
        self, path: str | Path, invariant_type: InvariantType = "bri", **chain_filters
    ) -> None:
        """Save backbone rigid invariants for the entry as a CSV file.

        High-level convenience wrapper around :meth:`get_entry_invariant` plus
        :meth:`pandas.DataFrame.to_csv`.

        :param path: Output file path.
        :param invariant_type: ``"bri"``, ``"lai"`` or ``"all"``; see
            :meth:`get_entry_invariant`.
        :param chain_filters: :class:`ProteinChain` attribute filters forwarded
            to :meth:`get_entry_invariant` (e.g. ``chain_id="A"``,
            ``model_id=1``).
        """
        path = Path(path)
        invariant = self.get_entry_invariant(
            invariant_type=invariant_type, **chain_filters
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        invariant.to_csv(path, index=False)

    # -- CIF parsing -----------------------------------------------------

    @classmethod
    def from_cif(
        cls,
        path_or_id: str,
        detect_bonds_flag: bool = False,
        check_clean_flag: bool = False,
        include_non_polymers: bool = False,
    ) -> ProteinEntry:
        """Build a ProteinEntry from a CIF file path, URL, or PDB ID.

        Automatically detects and extracts all polymer chains: atoms with a
        ``label_seq_id``, one chain per model and ``label_asym_id``.

        :param path_or_id: A local file path, an HTTP URL to a CIF file, or
            an ID: a PDB ID (``1hho``, ``pdb_00001hho``), an RCSB ID of a
            computed structure model (``AF_AFD3ZLC3F1``, ``MA_MAT3VR3931``)
            or an AlphaFold DB ID (``AF-D3ZLC3-F1``, optionally with
            ``-model_v6``; without it, the latest model).
        :param detect_bonds_flag: If ``True``, run bond detection after
            building: residue topology, peptide bonds and disulfides of the
            chains, and the ``struct_conn`` links between loaded atoms (see
            :attr:`links`).
        :param check_clean_flag: If ``True``, run
            :meth:`ProteinChain.check_clean_status` on every chain after
            building to warn about residues that may prevent invariant
            computation.
        :param include_non_polymers: If ``True``, also load the atoms without
            a ``label_seq_id`` (ligands, ions, waters, branched carbohydrates)
            into :attr:`non_polymers`, one group per model and
            ``label_asym_id`` as mmCIF defines them: each ligand instance is
            its own group, and the waters near one chain share a group.
            Residues are numbered by ``auth_seq_id``. With
            *detect_bonds_flag*, the bonds inside each residue come from
            bri's copy of the Chemical Component Dictionary (see
            :func:`detect_non_polymer_bonds`). Default ``False``: they are
            skipped.
        :return: The loaded :class:`ProteinEntry`.
        :raises FileNotFoundError: An explicit local path does not exist, or
            AlphaFold DB has no such entry or model version.
        :raises OSError: A local file cannot be read or a network request fails.
        :raises InvalidFileError: CIF/BCIF data or required atom fields are invalid.
        :raises ValueError: The source is not a supported path, URL, or ID.
        """

        block, pdb_id = load_cif_block(path_or_id)

        atom_data = cif_atom_data(block, path_or_id)

        # Extract entity info for metadata.
        metadata: dict[str, dict[str, Any]] = {}
        entity_cat = block.get("entity", None)
        if entity_cat is not None:
            metadata["entity"] = {
                "id": (
                    entity_cat["id"].as_array().tolist() if "id" in entity_cat else []
                ),
                "type": (
                    entity_cat["type"].as_array().tolist()
                    if "type" in entity_cat
                    else []
                ),
            }
        entity_poly_cat = block.get("entity_poly", None)
        if entity_poly_cat is not None:
            metadata["entity_poly"] = {
                "entity_id": (
                    entity_poly_cat["entity_id"].as_array().tolist()
                    if "entity_id" in entity_poly_cat
                    else []
                ),
                "type": (
                    entity_poly_cat["type"].as_array().tolist()
                    if "type" in entity_poly_cat
                    else []
                ),
            }

        # -- Build one chain per (model_id, chain_id) -------------------
        chains: list[ProteinChain] = []
        asym_info = asym_entity_info(block)  # read the metadata tables once

        for mid, chain_id_str, chain_atom_data in group_by_model_and_chain(atom_data):
            entity_id, auth_chain = cif_chain_ids(
                chain_atom_data, chain_id_str, asym_info
            )
            _, polypeptide, etype = asym_info.get(chain_id_str, (0, False, ""))

            chain = ProteinChain.from_dict(
                pdb_id=pdb_id,
                model_id=mid,
                chain_id=chain_id_str,
                atom_data=chain_atom_data,
                entity_id=entity_id,
                auth_chain_id=auth_chain,
                polypeptide=polypeptide,
                entity_type=etype,
                detect_bonds_flag=detect_bonds_flag,
            )
            if not chain.is_empty:
                chains.append(chain)

        # Add disulfide bonds, from struct_conn when it lists any.
        if detect_bonds_flag:
            disulfide_conns = parse_disulfide_conns(block)
            if disulfide_conns:
                resolve_disulfide_bonds(chains, disulfide_conns)
            else:
                # Fallback: detect by SG–SG distance when struct_conn has no records.
                detect_entry_disulfides(chains)

        if check_clean_flag:
            _ = [c.check_clean_status() for c in chains]

        # Ligands, ions and waters are only read (and validated) on request.
        non_polymers: list[ProteinChain] = []
        if include_non_polymers:
            non_polymers = _cif_non_polymers(block, path_or_id, pdb_id, asym_info)
            if detect_bonds_flag:
                detect_non_polymer_bonds(non_polymers)

        # Connections declared in struct_conn, between the atoms loaded above.
        links: list[Bond] = []
        if detect_bonds_flag:
            records = parse_struct_conn_links(block, path_or_id)
            links = resolve_links(records, chains, non_polymers)

        return cls(
            pdb_id=pdb_id,
            chains=chains,
            metadata=metadata,
            non_polymers=non_polymers,
            links=links,
        )

    @classmethod
    def from_pdb(
        cls,
        file_path: str,
        detect_bonds_flag: bool = False,
        check_clean_flag: bool = False,
        include_non_polymers: bool = False,
    ):
        """Build a ProteinEntry from a PDB-format file.

        Reads every model and chain in the file. Like :meth:`from_cif`,
        chains hold polymer residues only: ``ATOM`` records plus ``HETATM``
        amino acids and nucleotides such as MSE (see
        :func:`pdb_atom_classes`). Because the legacy PDB format carries no
        entity metadata, the polypeptide flag is inferred from the residue
        types present.

        :param file_path: Path to a PDB-format file.
        :param detect_bonds_flag: If ``True``, run bond detection on every
            chain after building.
        :param check_clean_flag: If ``True``, run
            :meth:`ProteinChain.check_clean_status` on every chain after
            building to warn about residues that may prevent invariant
            computation.
        :param include_non_polymers: If ``True``, also load the other
            ``HETATM`` residues (ligands, ions, waters) into
            :attr:`non_polymers`, grouped like mmCIF asym units: the waters of
            each chain form one group, every other residue its own group (see
            :func:`_pdb_non_polymers`). With *detect_bonds_flag*, the bonds
            inside each residue come from the Chemical Component Dictionary,
            as in :meth:`from_cif`; links between molecules are not read from
            PDB files. Default ``False``: they are skipped.
        :return: The loaded :class:`ProteinEntry`.
        """
        pdb_id, models = read_pdb(file_path)

        chains: list[ProteinChain] = []
        non_polymers: list[ProteinChain] = []
        for model_id, model in models:
            atom_data = pdb_atom_data(model, model_id)

            # Chains hold polymer atoms only; ligands, ions and waters are
            # grouped separately, and only when requested.
            is_polymer, is_water = pdb_atom_classes(model)
            if include_non_polymers:
                non_polymers += _pdb_non_polymers(
                    pdb_id, model_id, atom_data, is_polymer, is_water
                )
            polymer_atoms = {k: v[is_polymer] for k, v in atom_data.items()}

            # One chain per chain ID, in alphabetical order.
            atoms_of_chain = dict(
                split_groups(polymer_atoms, polymer_atoms["chain_id"].tolist())
            )
            for chain_id in sorted(atoms_of_chain):
                chain_atom_data = atoms_of_chain[chain_id]
                polypeptide = pdb_is_polypeptide(chain_atom_data)
                chain = ProteinChain.from_dict(
                    pdb_id=pdb_id,
                    model_id=model_id,
                    chain_id=str(chain_id),
                    atom_data=chain_atom_data,
                    auth_chain_id=str(chain_id),  # an author chain ID in PDB files
                    polypeptide=polypeptide,
                    entity_type="polypeptide(L)" if polypeptide else "",
                    detect_bonds_flag=detect_bonds_flag,
                )
                if not chain.is_empty:
                    chains.append(chain)

        # PDB files lack struct_conn — always use distance-based fallback. One
        # scan covers every model; it only pairs atoms of the same model.
        if detect_bonds_flag:
            detect_entry_disulfides(chains)
        if detect_bonds_flag and non_polymers:
            detect_non_polymer_bonds(non_polymers)
        if check_clean_flag:
            _ = [c.check_clean_status() for c in chains]
        # TODO: Fill links from LINK records, as from_cif does from struct_conn
        #  (biotite's PDBFile does not parse them). Partners are named by
        #  residue name, chain, number, insertion code, atom name and altLoc;
        #  keep symmetry operator 1555 only. SSBOND records hold the
        #  disulfides and could replace the distance fallback above.
        return cls(pdb_id=pdb_id, chains=chains, non_polymers=non_polymers)

    @classmethod
    def load(
        cls,
        source: str | Path,
        detect_bonds_flag: bool = False,
        check_clean_flag: bool = False,
        include_non_polymers: bool = False,
    ) -> ProteinEntry:
        """Build a ProteinEntry from a file, URL or ID, whatever its format.

        Local PDB-format files (``.pdb``, ``.ent``) are read with
        :meth:`from_pdb`; everything else (mmCIF and BinaryCIF files, URLs
        and IDs) with :meth:`from_cif`. PDB-format files must be local.

        :param source: A path, an HTTP(S) URL to a CIF file, or an ID that
            :meth:`from_cif` accepts.
        :param detect_bonds_flag: Passed to the loader.
        :param check_clean_flag: Passed to the loader.
        :param include_non_polymers: Passed to the loader.
        :return: The loaded :class:`ProteinEntry`.
        :raises FileNotFoundError: An explicit local path does not exist, or
            AlphaFold DB has no such entry or model version.
        :raises OSError: A file cannot be read or a network request fails.
        :raises InvalidFileError: CIF/BCIF data or required atom fields are
            invalid.
        :raises ValueError: The source is not a supported path, URL or ID, or
            a PDB-format file has no models.
        """
        source = str(source)
        if "://" not in source and Path(source).suffix.lower() in PDB_SUFFIXES:
            return cls.from_pdb(
                source,
                detect_bonds_flag=detect_bonds_flag,
                check_clean_flag=check_clean_flag,
                include_non_polymers=include_non_polymers,
            )
        return cls.from_cif(
            source,
            detect_bonds_flag=detect_bonds_flag,
            check_clean_flag=check_clean_flag,
            include_non_polymers=include_non_polymers,
        )

    def __repr__(self) -> str:
        return (
            f"ProteinEntry(pdb={self.pdb_id}, chains={self.num_chains}, "
            f"residues={self.num_residues}, atoms={self.num_atoms})"
        )


def _cif_non_polymers(
    block: BinaryCIFBlock | CIFBlock,
    source: str | Path,
    pdb_id: str,
    asym_info: dict[str, tuple[int, bool, str]],
) -> list[ProteinChain]:
    """Build one group per model and ``label_asym_id`` from non-polymer atoms.

    mmCIF gives every ligand instance its own asym unit, and the waters near
    one chain share one, so each group holds one ligand, ion or branched
    carbohydrate, or one set of waters. Residues are numbered by
    ``auth_seq_id``, because non-polymer atoms have no ``label_seq_id``.

    :param block: Parsed text or binary CIF block.
    :param source: Source description used in parse errors.
    :param pdb_id: Entry identifier.
    :param asym_info: Result of :func:`asym_entity_info` for *block*.
    :return: One ``ProteinChain`` with ``polypeptide=False`` per group.
    """
    atom_data = cif_atom_data(block, source, polymer=False)
    groups: list[ProteinChain] = []
    for model_id, asym_id, atoms in group_by_model_and_chain(atom_data):
        entity_id, auth_chain_id = cif_chain_ids(atoms, asym_id, asym_info)
        _, _, entity_type = asym_info.get(asym_id, (0, False, ""))
        groups.append(
            ProteinChain.from_dict(
                pdb_id=pdb_id,
                model_id=model_id,
                chain_id=asym_id,
                atom_data=atoms,
                entity_id=entity_id,
                auth_chain_id=auth_chain_id,
                polypeptide=False,
                entity_type=entity_type,
            )
        )
    return groups


def _pdb_non_polymers(
    pdb_id: str,
    model_id: int,
    atom_data: dict[str, DataArray],
    is_polymer: BoolArray,
    is_water: BoolArray,
) -> list[ProteinChain]:
    """Group the non-polymer atoms of one PDB-format model like mmCIF does.

    mmCIF gives every ligand instance its own asym unit and pools the waters
    of each chain in one. PDB files have no asym units, so the same layout is
    rebuilt from the chain letter: one group per chain for its waters
    (``entity_type="water"``) and one group per residue for every other HET
    residue (``entity_type="non-polymer"``). Groups keep the chain letter as
    ``chain_id`` and, since PDB chain IDs are author chain IDs, as
    ``auth_chain_id``; they appear in file order.

    :param pdb_id: Entry identifier.
    :param model_id: Model number of *atom_data*.
    :param atom_data: Atom columns of the whole model, as passed to
        :meth:`ProteinChain.from_dict`.
    :param is_polymer: Polymer mask from :func:`pdb_atom_classes`.
    :param is_water: Water mask from :func:`pdb_atom_classes`.
    :return: One ``ProteinChain`` with ``polypeptide=False`` per group.
    """
    het = ~is_polymer
    atoms = {key: values[het] for key, values in atom_data.items()}
    water = is_water[het]
    n_atoms = len(water)
    ins_codes = atoms.get("pdbx_PDB_ins_code", np.full(n_atoms, ""))

    # Group key per atom: ("water", chain) pools a chain's waters; a ligand
    # residue is identified by its chain, number and insertion code.
    keys = [
        ("water", chain) if is_w else ("non-polymer", chain, number, code)
        for chain, number, code, is_w in zip(
            atoms["chain_id"].tolist(),
            atoms["residue_id"].tolist(),
            ins_codes.tolist(),
            water.tolist(),
        )
    ]

    groups: list[ProteinChain] = []
    for key, group_atoms in split_groups(atoms, keys):
        groups.append(
            ProteinChain.from_dict(
                pdb_id=pdb_id,
                model_id=model_id,
                chain_id=str(key[1]),
                atom_data=group_atoms,
                auth_chain_id=str(key[1]),
                polypeptide=False,
                entity_type=key[0],
            )
        )
    return groups
