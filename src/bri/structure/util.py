# -*- coding = utf-8 -*-
"""Helpers for the formats that structures come in.

File suffixes, telling a path from an ID, labels that mmCIF, PDB and CSV
files write differently, and the column and residue vocabulary of the
loaders. Nothing here uses the data classes, so any module may use these
helpers, inside :mod:`bri.structure` or outside it.
"""

from __future__ import annotations

import json
from collections.abc import Hashable, Iterable
from importlib.resources import files
from pathlib import Path
from typing import Iterator, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from bri.base.math_base import DataArray, StrArray

__all__ = [
    "CIF_COLUMNS",
    "CIF_SUFFIXES",
    "COLUMN_MAP",
    "LEGACY_COLUMNS",
    "LINK_TYPES",
    "ONE_LETTER_CODES",
    "PDB_ANNOT_MAP",
    "PDB_SUFFIXES",
    "STANDARD_AMINO_ACIDS",
    "STANDARD_ONE_LETTER_CODES",
    "STRUCTURE_SUFFIXES",
    "WATER_RESIDUES",
    "group_by_model_and_chain",
    "is_id",
    "normalize_alt_locs",
    "normalize_ins_codes",
    "split_groups",
]

#: Suffixes of PDB-format files, read by
#: :meth:`~bri.structure.ProteinEntry.load` with ``from_pdb``.
PDB_SUFFIXES: tuple[str, ...] = (".pdb", ".ent")

#: Suffixes of mmCIF and BinaryCIF files.
CIF_SUFFIXES: tuple[str, ...] = (".cif", ".bcif")

#: Suffixes of the structure files read from folders, in any letter case.
STRUCTURE_SUFFIXES: tuple[str, ...] = PDB_SUFFIXES + CIF_SUFFIXES

#: Residue names of water in PDB-format files: HOH and DOD (heavy water) in
#: the PDB archive, WAT / H2O / SOL as written by simulation programs.
WATER_RESIDUES: tuple[str, ...] = ("HOH", "DOD", "WAT", "H2O", "SOL")

#: mmCIF struct_conn connection types kept as links between residues: covalent
#: bonds (with the nucleic-acid specific covale_* types), disulfides and metal
#: coordination. Hydrogen bonds (hydrog) and base mismatches (mismat) are not.
LINK_TYPES: frozenset[str] = frozenset(
    {"covale", "covale_base", "covale_phosphate", "covale_sugar", "disulf", "metalc"}
)

#: Columns included by .from_cif().
CIF_COLUMNS = ["id", "type_symbol", "label_alt_id", "pdbx_PDB_ins_code"]

#: Columns produced by ProteinChain.to_dataframe().
LEGACY_COLUMNS = [
    "cate",
    "residue_label",
    "atom",
    "entity_id",
    "chain_id",
    "auth_chain_id",
    "residue_id",
    "auth_residue_id",
    "x",
    "y",
    "z",
    "occupancy",
    "B_iso_or_equiv",
    "model_id",
]

#: mmCIF ``atom_site`` column names and the short names the loaders give them
#: (see :data:`LEGACY_COLUMNS` and :data:`CIF_COLUMNS`).
COLUMN_MAP: dict[str, str] = {
    "group_PDB": "cate",
    "id": "id",
    "type_symbol": "type_symbol",
    "label_alt_id": "label_alt_id",
    "pdbx_PDB_ins_code": "pdbx_PDB_ins_code",
    "B_iso_or_equiv": "B_iso_or_equiv",
    "pdbx_formal_charge": "pdbx_formal_charge",
    "auth_comp_id": "auth_comp_id",
    "occupancy": "occupancy",
    "label_comp_id": "residue_label",
    "label_atom_id": "atom",
    "label_entity_id": "entity_id",
    "label_asym_id": "chain_id",
    "label_seq_id": "residue_id",
    "Cartn_x": "x",
    "Cartn_y": "y",
    "Cartn_z": "z",
    "pdbx_PDB_model_num": "model_id",
    "auth_asym_id": "auth_chain_id",
    "auth_seq_id": "auth_residue_id",
}

#: biotite's annotations of PDB-format atoms and the mmCIF columns they hold.
PDB_ANNOT_MAP = {
    "chain_id": "label_asym_id",
    "res_id": "label_seq_id",
    "res_name": "label_comp_id",
    "ins_code": "pdbx_PDB_ins_code",
    "atom_name": "label_atom_id",
    "element": "type_symbol",
    "occupancy": "occupancy",
    "b_factor": "B_iso_or_equiv",
    "atom_id": "id",
    "altloc_id": "label_alt_id",
    "charge": "pdbx_formal_charge",
}

#: One-letter codes of chemical components (wwPDB CCD), read from
#: ``bri/data/chemical_component_dictionary.json``.
ONE_LETTER_CODES: dict[str, str] = json.loads(
    files("bri.data").joinpath("chemical_component_dictionary.json").read_text()
)

#: The 20 standard amino acids.
STANDARD_AMINO_ACIDS: tuple[str, ...] = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
)

#: One-letter codes of the standard amino acids, in the order of
#: :data:`STANDARD_AMINO_ACIDS`.
STANDARD_ONE_LETTER_CODES = tuple(
    [ONE_LETTER_CODES.get(i) for i in STANDARD_AMINO_ACIDS]
)

_Key = TypeVar("_Key", bound=Hashable)


def is_id(source: str) -> bool:
    """Whether *source* is an ID (``1hho``, ``AF_AFP98088F1``), not a path or URL.

    A path has a separator or a file suffix, and a URL has ``://``.

    :param source: A path, URL or ID, as text.
    :return: ``True`` for an ID.
    """
    return not (
        "/" in source or "\\" in source or "://" in source or Path(source).suffix
    )


def normalize_ins_codes(values: npt.ArrayLike) -> StrArray:
    """Return insertion codes as text, with "no insertion code" as ``""``.

    mmCIF writes a missing code as ``"?"`` or ``"."``, PDB as a blank column,
    and a DataFrame read back from CSV holds NaN.

    :param values: Insertion codes of a set of atoms.
    :return: A string array of the same length.
    """
    values = np.asarray(values)
    missing = pd.isna(values)  # NaN / None, e.g. from a DataFrame
    codes = np.char.strip(values.astype(str))
    return np.where(missing | (codes == "?") | (codes == "."), "", codes)


def normalize_alt_locs(values: npt.ArrayLike) -> StrArray:
    """Return alternate-location labels with "no alternate location" as ``"."``.

    mmCIF writes ``"."`` (or ``"?"``), PDB leaves the column blank, and a
    DataFrame read back from CSV holds NaN. All of them become ``"."``, the
    :class:`~bri.structure.Atom` default, so code comparing labels needs to
    know one value.

    :param values: Alternate-location labels of a set of atoms.
    :return: A string array of the same length.
    """
    values = np.asarray(values)
    missing = pd.isna(values)  # NaN / None, e.g. from a DataFrame
    labels = np.char.strip(values.astype(str))
    return np.where(missing | np.isin(labels, ("", ".", "?")), ".", labels)


def split_groups(
    columns: dict[str, DataArray], keys: Iterable[_Key]
) -> Iterator[tuple[_Key, dict[str, DataArray]]]:
    """Split equal-length columns into groups of rows that share a key.

    Groups come in order of first appearance and keep their rows in input
    order, as if every column were masked once per key. Instead, each column
    is reordered once so that every group is a slice of it: masking costs a
    pass over all rows per group, which adds up for the many groups of an
    NMR ensemble, of a file with thousands of ions, or of a table of many
    chains.

    :param columns: Equal-length columns, e.g. atom data or table columns.
    :param keys: One hashable key per row, e.g. ``(model_id, chain_id)``.
    :return: An iterator of ``(key, columns of the group)``.
    """
    group_of_key: dict[_Key, int] = {}  # key -> group number, first come first
    labels = np.array(
        [group_of_key.setdefault(key, len(group_of_key)) for key in keys],
        dtype=np.intp,
    )
    order = np.argsort(labels, kind="stable")  # stable: rows keep their order
    ends = np.cumsum(np.bincount(labels, minlength=len(group_of_key))).tolist()
    reordered = {name: values[order] for name, values in columns.items()}
    start = 0
    for key, end in zip(group_of_key, ends):
        yield key, {name: values[start:end] for name, values in reordered.items()}
        start = end


def group_by_model_and_chain(
    atom_data: dict[str, DataArray],
) -> Iterator[tuple[int, str, dict[str, DataArray]]]:
    """Split atom columns into one group per ``(model_id, chain_id)``.

    Groups come in order of first appearance and keep their atoms in file
    order.

    :param atom_data: Atom columns as the CIF and PDB readers return them,
        keyed by the names of :data:`LEGACY_COLUMNS`; ``model_id`` and
        ``chain_id`` are required.
    :return: An iterator of ``(model_id, chain_id, atom columns)``.
    """
    keys = zip(atom_data["model_id"].tolist(), atom_data["chain_id"].tolist())
    for (model_id, chain_id), group in split_groups(atom_data, keys):
        yield int(model_id), str(chain_id), group
