# -*- coding = utf-8 -*-
"""Reading PDB-format files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from biotite.structure import AtomArray

from bri.base.math_base import BoolArray, DataArray

from .ccd import amino_acid_names, nucleotide_names
from .util import COLUMN_MAP, PDB_ANNOT_MAP, STANDARD_AMINO_ACIDS, WATER_RESIDUES

__all__ = [
    "pdb_atom_classes",
    "pdb_atom_data",
    "pdb_is_polypeptide",
    "read_pdb",
]


def pdb_atom_classes(model: Any) -> tuple[BoolArray, BoolArray]:
    """Classify the atoms of one PDB-format model as polymer atoms and waters.

    PDB files do not say which residues form the polymer. ``ATOM`` records
    do; a ``HETATM`` residue does too when bri's copy of the Chemical
    Component Dictionary lists it as an amino acid or a nucleotide (modified
    residues such as MSE; see :mod:`bri.structure.ccd`). Every other residue (ligand, ion, water) is a non-polymer, matching
    mmCIF, where those atoms have no ``label_seq_id``. Waters (see
    :data:`~bri.structure.util.WATER_RESIDUES`) are never polymer atoms, even
    when a simulation program writes them as ``ATOM`` records.

    :param model: One model (``AtomArray``) read by biotite's ``PDBFile``.
    :return: Boolean masks ``(is_polymer, is_water)`` over the model's atoms.
    """
    is_water = np.isin(model.res_name, WATER_RESIDUES)
    in_polymer = ~model.hetero | np.isin(model.res_name, amino_acid_names())
    is_polymer = (in_polymer | np.isin(model.res_name, nucleotide_names())) & ~is_water
    return is_polymer, is_water


def read_pdb(
    file_path: str | Path, model_id: int | None = None
) -> tuple[str, list[tuple[int, AtomArray]]]:
    """Read a PDB-format file: its entry ID and its models.

    Shared by :meth:`ProteinChain.from_pdb` and :meth:`ProteinEntry.from_pdb`.
    Each model is read on its own, with its own atoms, B-factors,
    occupancies and serials. (Read as one stack, every model would get the
    annotations of model 1, and models with different numbers of atoms could
    not be read at all.)

    :param file_path: Path to a PDB-format file.
    :param model_id: Only read this model (1-indexed); ``None`` reads all.
    :return: The entry ID and one ``(model number, AtomArray)`` per model.
        The ID is the first word of REMARK 4 (``"1ABC COMPLIES WITH FORMAT
        V. 3.30, ..."``), or the upper-case file name when that is missing.
    :raises FileNotFoundError: The file does not exist.
    :raises ValueError: The file has no models, or no model *model_id*.
    """
    from biotite.structure.io.pdb import PDBFile

    path = Path(file_path)
    if not path.exists():  # biotite 2 raises a plain OSError for this
        raise FileNotFoundError(f"PDB file does not exist: {path}")
    file = PDBFile.read(path)
    # biotite drops the blank first line of the remark; guard against
    # files whose REMARK 4 has nothing after it.
    remark4 = file.get_remark(4)
    words = remark4[0].split() if remark4 else []
    pdb_id = words[0] if words else path.stem.upper()

    n_models = file.get_model_count()
    if n_models == 0:
        raise ValueError(f"No models in PDB file {path}.")
    if model_id is not None and not 1 <= model_id <= n_models:
        raise ValueError(
            f"model_id={model_id} out of range (file has {n_models} model(s))."
        )
    numbers = range(1, n_models + 1) if model_id is None else [model_id]
    models = [
        (
            number,
            file.get_structure(
                model=number,
                extra_fields=["occupancy", "b_factor", "atom_id", "charge"],
                altloc="all",
            ),
        )
        for number in numbers
    ]
    return pdb_id, models


def pdb_atom_data(model: Any, model_id: int) -> dict[str, DataArray]:
    """Atom columns of one PDB-format model, keyed like :func:`cif_atom_data`.

    The blank "no alternate location" of PDB files is kept here and becomes
    ``"."`` in :meth:`ProteinChain.from_dict`.

    :param model: One model (``AtomArray``) from :func:`read_pdb`.
    :param model_id: Its model number.
    :return: Equal-length arrays for :meth:`ProteinChain.from_dict`.
    """
    categories = model.get_annotation_categories()
    atom_data: dict[str, DataArray] = {}
    for annot_key, cif_key in PDB_ANNOT_MAP.items():
        if annot_key in categories:
            short_key = COLUMN_MAP.get(cif_key, cif_key)
            atom_data[short_key] = np.asarray(model.get_annotation(annot_key))
    atom_data["x"] = model.coord[:, 0].astype(np.float64)
    atom_data["y"] = model.coord[:, 1].astype(np.float64)
    atom_data["z"] = model.coord[:, 2].astype(np.float64)
    atom_data["model_id"] = np.full(model.array_length(), model_id)
    return atom_data


def pdb_is_polypeptide(chain_atoms: dict[str, DataArray]) -> bool:
    """Whether a PDB-format chain is a polypeptide.

    PDB files carry no entity metadata, so a chain counts as a polypeptide
    when it holds any of the 20 standard amino acids.

    :param chain_atoms: Atom columns of one chain, from :func:`pdb_atom_data`.
    """
    residue_names = set(chain_atoms["residue_label"].tolist())
    return bool(residue_names & set(STANDARD_AMINO_ACIDS))
