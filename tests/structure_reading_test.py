# -*- coding = utf-8 -*-
# @File: structure_reading_test.PY

"""Regression tests for reading mmCIF, BinaryCIF and PDB files.

Each problem is reproduced with a small synthetic file written to ``tmp_path``.
Tests marked ``network`` compare against live RCSB files
(skip them with ``-m "not network"``).
"""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import msgpack
import numpy as np
import pandas as pd
import pytest
from biotite import InvalidFileError
from biotite.structure.io.pdbx import (
    BinaryCIFBlock,
    BinaryCIFCategory,
    BinaryCIFColumn,
    BinaryCIFData,
    BinaryCIFFile,
    MaskValue,
)

from bri import ProteinChain, ProteinEntry
from bri.structure.cif import load_cif_block

test_data_directory = Path(__file__).parent / "test_data"

GROUND_TRUTH: dict[str, Any] = {
    # One ALA residue in polymer chain A plus two waters in chain B. Waters
    # have no label_seq_id: "." in text CIF, a masked value in BinaryCIF.
    "polymer_and_water": {
        "id": ["1", "2", "3", "4", "5"],
        "type_symbol": ["N", "C", "C", "O", "O"],
        "label_atom_id": ["N", "CA", "C", "O", "O"],
        "label_comp_id": ["ALA", "ALA", "ALA", "HOH", "HOH"],
        "label_asym_id": ["A", "A", "A", "B", "B"],
        "label_seq_id": ["1", "1", "1", ".", "."],
        "Cartn_x": ["0.0", "1.4", "2.4", "5.0", "8.0"],
        "Cartn_y": ["0.0"] * 5,
        "Cartn_z": ["0.0"] * 5,
        "pdbx_PDB_model_num": ["1"] * 5,
    },
    # (chain_id, residues, atoms) loaded from "polymer_and_water".
    "polymer_chains": [("A", 1, 3)],
    # Two CYS residues whose SG atoms are linked by a struct_conn disulfide
    # record. The SG atoms are 4 Å apart, beyond the 3.2 Å distance fallback,
    # so the bond can only come from the struct_conn record.
    "two_cysteines": {
        "id": ["1", "2", "3", "4", "5", "6", "7", "8"],
        "type_symbol": ["N", "C", "C", "S", "N", "C", "C", "S"],
        "label_atom_id": ["N", "CA", "C", "SG", "N", "CA", "C", "SG"],
        "label_comp_id": ["CYS"] * 8,
        "label_asym_id": ["A"] * 8,
        "label_seq_id": ["1", "1", "1", "1", "2", "2", "2", "2"],
        "Cartn_x": ["0.0", "1.4", "2.4", "1.4", "3.4", "4.8", "5.8", "5.4"],
        "Cartn_y": ["0.0", "0.0", "0.0", "1.8", "0.0", "0.0", "0.0", "1.8"],
        "Cartn_z": ["0.0"] * 8,
        "pdbx_PDB_model_num": ["1"] * 8,
    },
    "disulfide_record": {
        "conn_type_id": ["disulf"],
        "ptnr1_label_asym_id": ["A"],
        "ptnr1_label_seq_id": ["1"],
        "ptnr1_label_atom_id": ["SG"],
        "ptnr2_label_asym_id": ["A"],
        "ptnr2_label_seq_id": ["2"],
        "ptnr2_label_atom_id": ["SG"],
    },
    "disulfide_serials": {4, 8},
    # Live RCSB files (network tests): BinaryCIF must load like text CIF.
    "rcsb_bcif_url": "https://models.rcsb.org/{}.bcif",
    "rcsb_cif_url": "https://files.rcsb.org/download/{}.cif",
    "1hho_chains": [("A", 141, 1069), ("B", 146, 1123)],
    "1crn_disulfides": 3,
    # Synthetic PDB chains as (record, residue, number, insertion code).
    # Waters numbered from 1 again after the protein (a residue number that
    # comes back later in the same chain).
    "reused_numbers_pdb": [
        ("ATOM", "GLY", 1, ""),
        ("ATOM", "GLY", 2, ""),
        ("ATOM", "GLY", 3, ""),
        ("HETATM", "HOH", 1, ""),
        ("HETATM", "HOH", 2, ""),
    ],
    # (residue, number) of the chain loaded from "reused_numbers_pdb": the
    # chain holds the polymer only; the waters are a separate group.
    "reused_numbers_residues": [("GLY", 1), ("GLY", 2), ("GLY", 3)],
    "reused_numbers_waters": [("HOH", 1), ("HOH", 2)],
    # Residues 52 and 52A share an author number (Kabat-style numbering).
    "insertion_code_pdb": [
        ("ATOM", "GLY", 51, ""),
        ("ATOM", "ALA", 52, ""),
        ("ATOM", "SER", 52, "A"),
        ("ATOM", "GLY", 53, ""),
    ],
    # (residue, number, insertion code, atoms) loaded from "insertion_code_pdb".
    "insertion_code_residues": [
        ("GLY", 51, "", 3),
        ("ALA", 52, "", 3),
        ("SER", 52, "A", 3),
        ("GLY", 53, "", 3),
    ],
    # from_dict input where residue number 1 comes back after residue 2.
    "reused_numbers_dict": {
        "residue_id": [1, 1, 2, 2, 1],
        "residue_label": ["ALA", "ALA", "GLY", "GLY", "HOH"],
        "atom": ["N", "CA", "N", "CA", "O"],
        "x": [0.0, 1.5, 3.0, 4.5, 9.0],
        "y": [0.0] * 5,
        "z": [0.0] * 5,
    },
    "reused_numbers_dict_residues": [("ALA", 1, 2), ("GLY", 2, 2), ("HOH", 1, 1)],
    # mmCIF author numbering: label_seq_id 1 and 2 are author residues 52 / 52A.
    "cif_insertion_codes": {
        "label_seq_id": ["1", "2"],
        "auth_seq_id": ["52", "52"],
        "pdbx_PDB_ins_code": ["?", "A"],
        "expected": [(1, 52, ""), (2, 52, "A")],  # (seq_id, auth_seq_id, ins_code)
    },
    # (chain_id, entity_id, auth_chain_id) of tests/test_data/1hho.cif.
    "1hho_chain_ids": [("A", 1, "A"), ("B", 2, "B")],
    # Entity tables for an atom_site without label_entity_id / auth_asym_id:
    # the entity must come from struct_asym, the author chain from chain_id.
    "entity_tables": {
        "struct_asym": {"id": ["A"], "entity_id": ["3"]},
        "entity": {"id": ["3"], "type": ["polymer"]},
        "entity_poly": {"entity_id": ["3"], "type": ["'polypeptide(L)'"]},
    },
    "struct_asym_ids": (3, "A", True, "polypeptide(L)"),
    "explicit_ids": (7, "01"),
    # from_dict input with every spelling of "no alternate location" (PDB
    # blank, empty, mmCIF "?" / ".", DataFrame NaN) next to real labels.
    "alt_loc_dict": {
        "residue_id": [1, 1, 1, 1, 1, 1],
        "residue_label": ["SER"] * 6,
        "atom": ["N", "CA", "CA", "C", "O", "OG"],
        "label_alt_id": [" ", "A", "B", "?", ".", float("nan")],
        "x": [0.0, 1.5, 1.6, 2.5, 3.5, 2.0],
        "y": [0.0] * 6,
        "z": [0.0] * 6,
    },
    "alt_loc_expected": [".", "A", "B", ".", ".", "."],
    # Non-polymer groups of tests/test_data/1hho.cif, one per mmCIF asym unit:
    # (chain_id, entity_id, entity_type, auth_chain_id, residue name, residues).
    "1hho_non_polymers": [
        ("C", 3, "non-polymer", "A", "PO4", 1),
        ("D", 4, "non-polymer", "A", "HEM", 1),
        ("E", 5, "non-polymer", "A", "OXY", 1),
        ("F", 4, "non-polymer", "B", "HEM", 1),
        ("G", 5, "non-polymer", "B", "OXY", 1),
        ("H", 6, "water", "A", "HOH", 48),
        ("I", 6, "water", "B", "HOH", 61),
    ],
    # Non-polymer groups of tests/test_data/2OLO.pdb (all in chain A):
    # (entity_type, residue name, residues). Each ligand residue is its own
    # group and the waters share one, mirroring mmCIF asym units.
    "2olo_non_polymers": [
        ("non-polymer", "FAD", 1),
        ("non-polymer", "6PC", 1),
        ("non-polymer", "MPD", 1),
        ("non-polymer", "MPD", 1),
        ("water", "HOH", 250),
    ],
    # Polymer residues of 2OLO chain A (it used to load 647 with the HETATMs).
    "2olo_chain_a_residues": 393,
    # Waters written as ATOM records (as Amber does) stay out of the chain.
    "atom_record_water_pdb": [
        ("ATOM", "GLY", 1, ""),
        ("ATOM", "GLY", 2, ""),
        ("ATOM", "WAT", 3, ""),
    ],
    # auth_seq_id for "polymer_and_water": the waters are author residues 101/102.
    "polymer_and_water_auth_seq_id": ["1", "1", "1", "101", "102"],
    # (chain_id, residues) of the non-polymer groups of "polymer_and_water".
    "polymer_and_water_groups": [("B", [("HOH", 101), ("HOH", 102)])],
    # Bonds inside the non-polymer groups of 1hho.cif, from the CCD (heavy
    # atoms only; the file has no hydrogens): (chain_id, residue, bonds).
    "1hho_non_polymer_bonds": [
        ("C", "PO4", 4),
        ("D", "HEM", 50),
        ("E", "OXY", 1),
        ("F", "HEM", 50),
        ("G", "OXY", 1),
        ("H", "HOH", 0),
        ("I", "HOH", 0),
    ],
    "hem_iron_partners": ["NA", "NB", "NC", "ND"],
    # A modified residue between two alanines, heavy atoms only. bri's CCD
    # bonds MSE (aa-variants-v1.cif had no MSE): per residue the CCD bonds, in
    # CCD order, then the peptide bond to the next residue, as
    # (residue, atom, residue, atom, order).
    "mse_chain": [
        ("ALA", 1, ("N", "CA", "C", "O", "CB")),
        ("MSE", 2, ("N", "CA", "C", "O", "CB", "CG", "SE", "CE")),
        ("ALA", 3, ("N", "CA", "C", "O", "CB")),
    ],
    "mse_chain_bonds": [
        (1, "N", 1, "CA", "SING"),
        (1, "CA", 1, "C", "SING"),
        (1, "CA", 1, "CB", "SING"),
        (1, "C", 1, "O", "DOUB"),
        (1, "C", 2, "N", "SING"),
        (2, "N", 2, "CA", "SING"),
        (2, "CA", 2, "C", "SING"),
        (2, "CA", 2, "CB", "SING"),
        (2, "C", 2, "O", "DOUB"),
        (2, "CB", 2, "CG", "SING"),
        (2, "CG", 2, "SE", "SING"),
        (2, "SE", 2, "CE", "SING"),
        (2, "C", 3, "N", "SING"),
        (3, "N", 3, "CA", "SING"),
        (3, "CA", 3, "C", "SING"),
        (3, "CA", 3, "CB", "SING"),
        (3, "C", 3, "O", "DOUB"),
    ],
    "oxygen_bond": ("O1", "O2", "DOUB"),
    # (residue, bonds) of the non-polymer groups of 2OLO.pdb.
    "2olo_non_polymer_bonds": [
        ("FAD", 58),
        ("6PC", 9),
        ("MPD", 7),
        ("MPD", 7),
        ("HOH", 0),
    ],
    # A ligand whose name is not in the CCD (codes there are upper case).
    "unknown_ligand": {
        "id": ["1", "2", "3", "4", "5"],
        "type_symbol": ["N", "C", "C", "C", "C"],
        "label_atom_id": ["N", "CA", "C", "C1", "C2"],
        "label_comp_id": ["ALA", "ALA", "ALA", "lig", "lig"],
        "label_asym_id": ["A", "A", "A", "B", "B"],
        "label_seq_id": ["1", "1", "1", ".", "."],
        "auth_seq_id": ["1", "1", "1", "201", "201"],
        "Cartn_x": ["0.0", "1.4", "2.4", "6.0", "7.5"],
        "Cartn_y": ["0.0"] * 5,
        "Cartn_z": ["0.0"] * 5,
    },
    # struct_conn links of 1hho.cif with both flags, in record order:
    # (model, partner 1, partner 2, type); partner = chain:residue+number.atom.
    "1hho_links": [
        (1, "A:HIS87.NE2", "D:HEM143.FE", "METALC"),
        (1, "D:HEM143.FE", "E:OXY150.O1", "METALC"),
        (1, "B:HIS92.NE2", "F:HEM147.FE", "METALC"),
        (1, "F:HEM147.FE", "G:OXY150.O1", "METALC"),
    ],
    # Two models of: HIS 1 with two conformations of NE2 (chain A), a zinc
    # ion (asym B, author residue 201) and two waters (asym C, 301 and 302).
    "link_atoms": {
        "id": [str(i) for i in range(1, 13)],
        "type_symbol": ["C", "N", "N", "ZN", "O", "O"] * 2,
        "label_atom_id": ["CA", "NE2", "NE2", "ZN", "O", "O"] * 2,
        "label_alt_id": [".", "A", "B", ".", ".", "."] * 2,
        "label_comp_id": ["HIS", "HIS", "HIS", "ZN", "HOH", "HOH"] * 2,
        "label_asym_id": ["A", "A", "A", "B", "C", "C"] * 2,
        "label_seq_id": ["1", "1", "1", ".", ".", "."] * 2,
        "auth_seq_id": ["1", "1", "1", "201", "301", "302"] * 2,
        "Cartn_x": ["0.0", "2.0", "2.2", "4.0", "6.0", "8.0"] * 2,
        "Cartn_y": ["0.0"] * 12,
        "Cartn_z": ["0.0"] * 12,
        "pdbx_PDB_model_num": ["1"] * 6 + ["2"] * 6,
    },
    # Zn-His (no altloc named: both NE2 conformations), Zn-water 302, a
    # hydrogen bond (not a link) and a Zn link to a symmetry mate (skipped).
    "link_records": {
        "conn_type_id": ["metalc", "metalc", "hydrog", "metalc"],
        "ptnr1_label_asym_id": ["A", "B", "C", "B"],
        "ptnr1_label_seq_id": ["1", ".", ".", "."],
        "ptnr1_label_atom_id": ["NE2", "ZN", "O", "ZN"],
        "pdbx_ptnr1_label_alt_id": ["?", "?", "?", "?"],
        "ptnr1_auth_seq_id": ["1", "201", "301", "201"],
        "ptnr1_symmetry": ["1_555"] * 4,
        "ptnr2_label_asym_id": ["B", "C", "A", "C"],
        "ptnr2_label_seq_id": [".", ".", "1", "."],
        "ptnr2_label_atom_id": ["ZN", "O", "CA", "O"],
        "pdbx_ptnr2_label_alt_id": ["?", "?", "?", "?"],
        "ptnr2_auth_seq_id": ["201", "302", "1", "301"],
        "ptnr2_symmetry": ["1_555", "1_555", "1_555", "2_655"],
    },
    "expected_links": [
        (1, "A:HIS1.NE2/A", "B:ZN201.ZN", "METALC"),
        (1, "A:HIS1.NE2/B", "B:ZN201.ZN", "METALC"),
        (2, "A:HIS1.NE2/A", "B:ZN201.ZN", "METALC"),
        (2, "A:HIS1.NE2/B", "B:ZN201.ZN", "METALC"),
        (1, "B:ZN201.ZN", "C:HOH302.O", "METALC"),
        (2, "B:ZN201.ZN", "C:HOH302.O", "METALC"),
    ],
    # Bond graphs with detect_bonds_flag=True: (number of bonds, sha1 prefix
    # of every chain's bonds and adjacency lists, in order), recorded before
    # the loaders were sped up. All disulfides here come from the distance
    # fallback (1HHO's struct_conn lists none); AFP98088 has 57 of them.
    "bond_graphs": {
        "1hho.cif": (2250, "65acad905d751f6e"),
        "AF_AFP98088F1.bcif": (10822, "6ea32aebbe4ad38e"),
        "2k4p.pdb": (20040, "08dbd2842b0fa5c9"),  # 20 models
        "2OLO.pdb": (3162, "6425a64244fcea1a"),
    },
    # Two GLY residues with conformations B and A, listed in that order.
    "two_conformations": {
        "residue_id": [1, 1, 1, 1, 1, 2, 2, 2, 2],
        "residue_label": ["GLY"] * 9,
        "atom": ["N", "CA", "CA", "C", "C", "N", "N", "CA", "C"],
        "label_alt_id": [".", "B", "A", "B", "A", "B", "A", ".", "."],
        "x": [float(i) for i in range(9)],
        "y": [0.0] * 9,
        "z": [0.0] * 9,
    },
    # Bonds as residue number + atom name (+ "/altloc"), in the order built.
    "two_conformations_bonds": [
        ("1N", "1CA/B"),
        ("1N", "1CA/A"),
        ("1CA/B", "1C/B"),
        ("1CA/A", "1C/A"),
        ("1C/B", "2N/B"),
        ("1C/A", "2N/A"),
        ("2N/B", "2CA"),
        ("2N/A", "2CA"),
        ("2CA", "2C"),
    ],
    # 2K4P stores B-factors per model: atom C of PRO 72, by model number.
    "2k4p_b_factors": {"atom": (72, "C"), "by_model": {1: 21.15, 2: 13.10, 20: 44.35}},
    # "reused_numbers_pdb" as model 1, and without its last water as model 2:
    # atoms per chain (3 GLY) and per water group, in model order.
    "uneven_models": {"chain_atoms": [9, 9], "water_atoms": [2, 1]},
    # (chain_id, auth_chain_id) of every chain and group read from 2OLO.pdb:
    # PDB chain IDs are author chain IDs.
    "2olo_chain_ids": {("A", "A")},
    # A legacy frame with residue 1 split by residue 2, a ligand row without
    # a residue number, and unreadable values.
    "tolerant_frame": {
        "residue_id": [1, 2, 1, ".", 2],
        "residue_label": ["GLY", "ALA", "GLY", "HOH", "ALA"],
        "atom": ["N", "N", "CA", "O", "CA"],
        "x": [0.0, 1.0, 2.0, 3.0, 4.0],
        "y": [0.0] * 5,
        "z": [0.0] * 5,
        "id": [10, 20, 11, 30, "x"],
        "occupancy": ["1.0", "0.5", "?", "1.0", "0.25"],
        "B_iso_or_equiv": [5.0, 6.0, 7.0, 8.0, "bad"],
    },
    # (residue, number, [(atom, serial, occupancy, B-factor)]): rows grouped
    # by first appearance, the ligand row skipped, defaults 0 / 1.0 / 0.0.
    "tolerant_frame_residues": [
        ("GLY", 1, [("N", 10, 1.0, 5.0), ("CA", 11, 1.0, 7.0)]),
        ("ALA", 2, [("N", 20, 0.5, 6.0), ("CA", 0, 0.25, 0.0)]),
    ],
    # model_id values that select model 1, e.g. 1.0 from a CSV column with
    # missing values, and values that are not whole numbers.
    "model_ids_for_model_1": [1, np.int64(1), 1.0, "1"],
    "model_ids_rejected": [1.5, "1.5", "A", None, float("nan")],
}


# -- Synthetic file writers ----------------------------------------------------


def _write_cif(
    path: Path,
    columns: dict[str, list[str]],
    extra: dict[str, dict[str, list[str]]] | None = None,
) -> None:
    """Write *columns* as ``atom_site`` (plus *extra* categories) in text mmCIF."""
    text = "data_0TST\n#\n"
    for name, values in {"atom_site": columns, **(extra or {})}.items():
        text += "loop_\n" + "".join(f"_{name}.{n}\n" for n in values)
        text += "\n".join(" ".join(row) for row in zip(*values.values())) + "\n#\n"
    path.write_text(text)


def _bcif_column(values: list[str]) -> BinaryCIFColumn:
    """Encode text values the way RCSB BinaryCIF does: typed data plus a mask.

    ``"."`` / ``"?"`` become masked rows (with a placeholder in the data
    array), so integer columns such as ``label_seq_id`` stay integer-typed.
    """
    masked = {".": MaskValue.INAPPLICABLE, "?": MaskValue.MISSING}
    mask = np.array([masked.get(v, MaskValue.PRESENT) for v in values], np.uint8)
    filled = ["0" if v in masked else v for v in values]
    data: np.ndarray = np.array(values, dtype=str)
    for dtype in (np.int32, np.float64):
        try:
            data = np.array(filled, dtype=dtype)
            break
        except ValueError:
            continue
    return BinaryCIFColumn(
        BinaryCIFData(data), BinaryCIFData(mask) if mask.any() else None
    )


def _write_bcif(
    path: Path,
    columns: dict[str, list[str]],
    struct_conn: dict[str, list[str]] | None = None,
) -> None:
    """Write *columns* as ``atom_site`` (plus optional ``struct_conn``) BinaryCIF."""
    categories = {
        "atom_site": BinaryCIFCategory(
            {n: _bcif_column(v) for n, v in columns.items()}
        )
    }
    if struct_conn is not None:
        categories["struct_conn"] = BinaryCIFCategory(
            {n: _bcif_column(v) for n, v in struct_conn.items()}
        )
    BinaryCIFFile({"0TST": BinaryCIFBlock(categories)}).write(path)


def _all_masked_string_column(name: str, n_rows: int) -> dict[str, Any]:
    """A raw BinaryCIF column encoded like RCSB encodes an all-masked text column.

    The ``StringArray`` string table is empty and every row has index ``-1``
    plus a mask entry. This is how ``models.rcsb.org`` stores e.g.
    ``label_alt_id`` for a structure without alternate locations.
    """
    int32, uint8 = 3, 4  # BinaryCIF ByteArray type codes
    return {
        "name": name,
        "data": {
            "data": np.full(n_rows, -1, "<i4").tobytes(),
            "encoding": [
                {
                    "kind": "StringArray",
                    "dataEncoding": [{"kind": "ByteArray", "type": int32}],
                    "stringData": "",
                    "offsetEncoding": [{"kind": "ByteArray", "type": int32}],
                    "offsets": np.array([0], "<i4").tobytes(),
                }
            ],
        },
        "mask": {
            "data": np.full(n_rows, MaskValue.INAPPLICABLE, np.uint8).tobytes(),
            "encoding": [{"kind": "ByteArray", "type": uint8}],
        },
    }


def _add_all_masked_columns(path: Path, category: str, names: list[str]) -> None:
    """Append RCSB-style all-masked text columns to *category* of a BinaryCIF file."""
    raw = msgpack.unpackb(path.read_bytes(), raw=False)
    target = next(
        c
        for c in raw["dataBlocks"][0]["categories"]
        if c["name"].lstrip("_") == category
    )
    target["columns"] += [
        _all_masked_string_column(name, target["rowCount"]) for name in names
    ]
    path.write_bytes(msgpack.packb(raw, use_bin_type=True))


def _disulfide_pairs(entry: ProteinEntry) -> set[frozenset[int]]:
    """Serial pairs of all DISULF bonds in *entry* (each bond counted once)."""
    return {
        frozenset((bond.a1, bond.a2))
        for chain in entry.chains
        for bond in chain.bonds
        if bond.order == "DISULF"
    }


@pytest.fixture(autouse=True)
def fresh_cache() -> Iterator[None]:
    """Parsed blocks are cached per path; never reuse one across tests."""
    load_cif_block.cache_clear()
    yield
    load_cif_block.cache_clear()


# -- Polymer / non-polymer atoms (F2) -------------------------------------------


@pytest.mark.parametrize("binary", [False, True])
def test_non_polymer_atoms_are_not_loaded_as_chains(
    tmp_path: Path, binary: bool
) -> None:
    """Atoms without a label_seq_id are dropped from text CIF and BinaryCIF.

    In BinaryCIF the missing values are masked integers; reading the column
    without its mask used to turn the waters into a fake chain "B".
    """
    path = tmp_path / ("model.bcif" if binary else "model.cif")
    writer = _write_bcif if binary else _write_cif
    writer(path, GROUND_TRUTH["polymer_and_water"])

    entry = ProteinEntry.from_cif(str(path))

    chains = [(c.chain_id, c.num_residues, c.num_atoms) for c in entry.chains]
    assert chains == GROUND_TRUTH["polymer_chains"]
    with pytest.raises(ValueError, match="no polymer atoms"):
        _ = ProteinChain.from_cif(str(path), chain_id="B")


# -- All-masked BinaryCIF text columns (F1, and F3 which it caused) -------------


def test_all_masked_text_columns_are_decoded(tmp_path: Path) -> None:
    """An all-masked ``label_alt_id`` (RCSB encoding) loads as ``"."``.

    biotite 1.2.0 cannot decode a ``StringArray`` with an empty string table,
    which used to reject every BinaryCIF file from models.rcsb.org.
    """
    path = tmp_path / "model.bcif"
    _write_bcif(path, GROUND_TRUTH["polymer_and_water"])
    _add_all_masked_columns(path, "atom_site", ["label_alt_id"])

    entry = ProteinEntry.from_cif(str(path))

    assert {atom.alt_loc for atom in entry.iter_all_atoms()} == {"."}


def test_disulfide_records_with_all_masked_alt_ids_are_used(tmp_path: Path) -> None:
    """``struct_conn`` disulfides survive all-masked ``pdbx_ptnr*_label_alt_id``.

    Before the F1 fix the two alt-id columns failed to decode, the records
    were silently dropped, and the distance fallback (3.2 Å) missed this
    4 Å bond.
    """
    path = tmp_path / "cys.bcif"
    _write_bcif(path, GROUND_TRUTH["two_cysteines"], GROUND_TRUTH["disulfide_record"])
    _add_all_masked_columns(
        path, "struct_conn", ["pdbx_ptnr1_label_alt_id", "pdbx_ptnr2_label_alt_id"]
    )

    entry = ProteinEntry.from_cif(str(path), detect_bonds_flag=True)

    assert _disulfide_pairs(entry) == {frozenset(GROUND_TRUTH["disulfide_serials"])}


@pytest.mark.network
def test_rcsb_binary_cif_loads_like_text_cif() -> None:
    """1HHO from models.rcsb.org (BinaryCIF) equals the local text CIF."""
    entry = ProteinEntry.from_cif(GROUND_TRUTH["rcsb_bcif_url"].format("1HHO"))
    local = ProteinEntry.from_cif(str(test_data_directory / "1hho.cif"))

    chains = [(c.chain_id, c.num_residues, c.num_atoms) for c in entry.chains]
    assert chains == GROUND_TRUTH["1hho_chains"]
    assert chains == [(c.chain_id, c.num_residues, c.num_atoms) for c in local.chains]
    assert entry.pdb_id == local.pdb_id


@pytest.mark.network
def test_rcsb_binary_cif_keeps_struct_conn_disulfides() -> None:
    """1CRN has the same 3 struct_conn disulfides from BinaryCIF and text CIF."""
    binary = ProteinEntry.from_cif(
        GROUND_TRUTH["rcsb_bcif_url"].format("1CRN"), detect_bonds_flag=True
    )
    text = ProteinEntry.from_cif(
        GROUND_TRUTH["rcsb_cif_url"].format("1CRN"), detect_bonds_flag=True
    )

    assert len(_disulfide_pairs(binary)) == GROUND_TRUTH["1crn_disulfides"]
    assert _disulfide_pairs(binary) == _disulfide_pairs(text)
    # The same disulfides are listed as entry-level links.
    assert {frozenset((b.a1, b.a2)) for b in binary.links} == _disulfide_pairs(binary)
    assert {b.order for b in binary.links} == {"DISULF"}


# -- Residue grouping and insertion codes (F4) ----------------------------------


def _write_pdb(path: Path, residues: list[tuple[str, str, int, str]]) -> None:
    """Write ``(record, residue, number, insertion code)`` residues as chain A."""
    path.write_text("\n".join(_pdb_lines(residues) + ["END"]) + "\n")


def _pdb_lines(residues: list[tuple[str, str, int, str]]) -> list[str]:
    """``ATOM`` / ``HETATM`` lines for ``(record, residue, number, insertion
    code)`` residues of chain A.

    Amino acids get N, CA and C atoms, waters a single O. Coordinates are
    placeholders along x; only the numbering columns (resSeq 23-26 and
    iCode 27) matter for these tests.
    """
    lines, serial = [], 1
    for record, res_name, number, icode in residues:
        water = res_name in ("HOH", "WAT")
        names = (("O", "O"),) if water else (("N", "N"), ("CA", "C"), ("C", "C"))
        for atom_name, element in names:
            lines.append(
                f"{record:<6s}{serial:5d}  {atom_name:<3s} {res_name} A"
                f"{number:4d}{icode or ' '}   {1.27 * serial:8.3f}{0.0:8.3f}"
                f"{0.0:8.3f}  1.00 10.00           {element}"
            )
            serial += 1
    return lines


def test_residue_numbers_may_repeat_later_in_a_chain() -> None:
    """Each run of atoms is one residue, even if its number was used before."""
    atom_data = {k: np.asarray(v) for k, v in GROUND_TRUTH["reused_numbers_dict"].items()}

    chain = ProteinChain.from_dict("0TST", 1, "A", atom_data)

    residues = [(r.name, r.seq_id, sum(map(len, r.atoms.values()))) for r in chain.residues]
    assert residues == GROUND_TRUTH["reused_numbers_dict_residues"]


def test_pdb_with_reused_residue_numbers_loads(tmp_path: Path) -> None:
    """Waters renumbered from 1 used to raise IndexError while grouping."""
    path = tmp_path / "reused_numbers.pdb"
    _write_pdb(path, GROUND_TRUTH["reused_numbers_pdb"])

    chain = ProteinChain.from_pdb(str(path), 1, "A")
    entry = ProteinEntry.from_pdb(str(path), include_non_polymers=True)

    residues = [(r.name, r.seq_id) for r in chain.residues]
    assert residues == GROUND_TRUTH["reused_numbers_residues"]
    waters = [(r.name, r.seq_id) for g in entry.non_polymers for r in g.residues]
    assert waters == GROUND_TRUTH["reused_numbers_waters"]


def test_insertion_codes_split_residues(tmp_path: Path) -> None:
    """52 and 52A are separate residues (they used to merge into one ALA 52)."""
    path = tmp_path / "insertion_codes.pdb"
    _write_pdb(path, GROUND_TRUTH["insertion_code_pdb"])

    chain = ProteinChain.from_pdb(str(path), 1, "A", detect_bonds_flag=True)

    residues = [
        (r.name, r.seq_id, r.ins_code, sum(map(len, r.atoms.values())))
        for r in chain.residues
    ]
    assert residues == GROUND_TRUTH["insertion_code_residues"]
    # Every backbone is bonded: N-CA-C inside each residue and C(i)-N(i+1).
    for prev, res in zip(chain.residues, chain.residues[1:]):
        assert chain.bond_distance(res.n.serial, res.c.serial) == 2
        assert chain.bond_distance(prev.c.serial, res.n.serial) == 1


def test_get_invariant_rejects_shared_residue_numbers(tmp_path: Path) -> None:
    """Residues 52 and 52A cannot be ordered by number, so BRI refuses them."""
    path = tmp_path / "insertion_codes.pdb"
    _write_pdb(path, GROUND_TRUTH["insertion_code_pdb"])
    chain = ProteinChain.from_pdb(str(path), 1, "A")

    with pytest.raises(ValueError, match="share a residue number"):
        _ = chain.get_invariant()


def test_cif_insertion_codes_are_kept(tmp_path: Path) -> None:
    """mmCIF residues keep their author insertion code (``?`` means none)."""
    case = GROUND_TRUTH["cif_insertion_codes"]
    columns = {
        "id": ["1", "2"],
        "type_symbol": ["C", "C"],
        "label_atom_id": ["CA", "CA"],
        "label_comp_id": ["ALA", "SER"],
        "label_asym_id": ["A", "A"],
        "label_seq_id": case["label_seq_id"],
        "auth_seq_id": case["auth_seq_id"],
        "pdbx_PDB_ins_code": case["pdbx_PDB_ins_code"],
        "Cartn_x": ["0.0", "3.8"],
        "Cartn_y": ["0.0", "0.0"],
        "Cartn_z": ["0.0", "0.0"],
    }
    path = tmp_path / "insertion_codes.cif"
    _write_cif(path, columns)

    chain = ProteinChain.from_cif(str(path))

    residues = [(r.seq_id, r.auth_seq_id, r.ins_code) for r in chain.residues]
    assert residues == case["expected"]


# -- Chain metadata (F5) ---------------------------------------------------------


@pytest.mark.parametrize("chain_id,entity_id,auth_chain_id", GROUND_TRUTH["1hho_chain_ids"])
def test_chain_loaders_agree_on_chain_metadata(
    chain_id: str, entity_id: int, auth_chain_id: str
) -> None:
    """ProteinChain.from_cif used to leave entity_id=0 and auth_chain_id=''."""
    path = str(test_data_directory / "1hho.cif")

    chain = ProteinChain.from_cif(path, 1, chain_id)
    in_entry = ProteinEntry.from_cif(path)[chain_id]

    assert (chain.entity_id, chain.auth_chain_id) == (entity_id, auth_chain_id)
    for attr in ("entity_id", "auth_chain_id", "polypeptide", "entity_type"):
        assert getattr(chain, attr) == getattr(in_entry, attr)


def test_entity_falls_back_to_struct_asym(tmp_path: Path) -> None:
    """Without label_entity_id the entity comes from the struct_asym table."""
    columns = {
        k: v
        for k, v in GROUND_TRUTH["polymer_and_water"].items()
        if k != "label_asym_id"
    }
    columns["label_asym_id"] = ["A"] * len(columns["id"])
    path = tmp_path / "no_entity_column.cif"
    _write_cif(path, columns, GROUND_TRUTH["entity_tables"])

    chain = ProteinChain.from_cif(str(path))
    in_entry = ProteinEntry.from_cif(str(path))["A"]

    for loaded in (chain, in_entry):
        ids = (loaded.entity_id, loaded.auth_chain_id)
        assert ids + (loaded.polypeptide, loaded.entity_type) == GROUND_TRUTH["struct_asym_ids"]


def test_explicit_chain_metadata_is_kept() -> None:
    """Values passed to from_cif_block win over the inferred ones."""
    block, _ = load_cif_block(str(test_data_directory / "1hho.cif"))
    entity_id, auth_chain_id = GROUND_TRUTH["explicit_ids"]

    chain = ProteinChain.from_cif_block(
        block, "1HHO", 1, "B", entity_id=entity_id, auth_chain_id=auth_chain_id
    )

    assert (chain.entity_id, chain.auth_chain_id) == GROUND_TRUTH["explicit_ids"]


@pytest.mark.parametrize("model_id", GROUND_TRUTH["model_ids_for_model_1"])
def test_model_id_is_converted_to_int(model_id: Any) -> None:
    """Whole numbers of any type select the model; the chain stores an int."""
    path = str(test_data_directory / "1hho.cif")

    chain = ProteinChain.from_cif(path, model_id, "A")

    assert type(chain.model_id) is int
    assert chain.model_id == 1


@pytest.mark.parametrize("model_id", GROUND_TRUTH["model_ids_rejected"])
def test_model_id_must_be_a_whole_number(model_id: Any) -> None:
    path = str(test_data_directory / "1hho.cif")

    with pytest.raises(TypeError, match="model_id must be an integer"):
        ProteinChain.from_cif(path, model_id, "A")


def test_pdb_chains_keep_their_author_chain_id() -> None:
    """PDB chain IDs are author chain IDs; auth_chain_id used to be ""."""
    path = str(test_data_directory / "2OLO.pdb")

    entry = ProteinEntry.from_pdb(path, include_non_polymers=True)
    chain = ProteinChain.from_pdb(path, 1, "A")

    loaded = [chain, *entry.chains, *entry.non_polymers]
    ids = {(c.chain_id, c.auth_chain_id) for c in loaded}
    assert ids == GROUND_TRUTH["2olo_chain_ids"]
    frame = chain.to_dataframe()
    assert (frame["auth_chain_id"] == frame["chain_id"]).all()


# -- One value for "no alternate location" (F6) ----------------------------------


def test_alt_loc_spellings_are_normalised() -> None:
    """Blank, "?", "." and NaN all mean "no alternate location" and become "."."""
    atom_data = {k: np.asarray(v, dtype=object) for k, v in GROUND_TRUTH["alt_loc_dict"].items()}

    chain = ProteinChain.from_dict("0TST", 1, "A", atom_data)

    assert [a.alt_loc for a in chain.residues[0].iter_all_atoms()] == GROUND_TRUTH["alt_loc_expected"]


def test_pdb_atoms_use_the_mmcif_alt_loc_value(tmp_path: Path) -> None:
    """PDB files leave the altLoc column blank; it is stored as "." like mmCIF."""
    path = tmp_path / "insertion_codes.pdb"
    _write_pdb(path, GROUND_TRUTH["insertion_code_pdb"])

    chain = ProteinChain.from_pdb(str(path), 1, "A")

    assert {a.alt_loc for r in chain.residues for a in r.iter_all_atoms()} == {"."}


def test_csv_round_trip_keeps_alt_loc(tmp_path: Path) -> None:
    """A blank alt_loc used to come back from CSV as NaN and then as "nan"."""
    path = tmp_path / "insertion_codes.pdb"
    _write_pdb(path, GROUND_TRUTH["insertion_code_pdb"])
    chain = ProteinChain.from_pdb(str(path), 1, "A")
    csv_path = tmp_path / "chain.csv"
    chain.to_dataframe().to_csv(csv_path, index=False)

    without_column = pd.read_csv(csv_path).drop(columns="label_alt_id")
    for frame in (pd.read_csv(csv_path), without_column):
        rebuilt = ProteinChain.from_dataframe(frame, "0TST", 1, "A")
        assert {a.alt_loc for r in rebuilt.residues for a in r.iter_all_atoms()} == {"."}


# -- DataFrames ------------------------------------------------------------------


def test_dataframe_round_trip_keeps_atoms_apart() -> None:
    """to_dataframe() writes no serials; reading the frame back used to give
    every atom serial 0, which made every bond a bond of atom 0 to itself."""
    chain = ProteinChain.from_cif(
        str(test_data_directory / "1hho.cif"), 1, "A", detect_bonds_flag=True
    )

    rebuilt = ProteinChain.from_dataframe(
        chain.to_dataframe(), chain.pdb_id, 1, "A", polypeptide=True, detect_bonds_flag=True
    )

    # Atoms are numbered in row order, so the bond graph is the original one.
    position = {
        a.serial: i for i, a in enumerate(a for r in chain.residues for a in r.iter_all_atoms())
    }
    serials = [a.serial for r in rebuilt.residues for a in r.iter_all_atoms()]
    assert serials == list(range(1, chain.num_atoms + 1))
    original = [(position[b.a1] + 1, position[b.a2] + 1, b.order) for b in chain.bonds]
    assert [(b.a1, b.a2, b.order) for b in rebuilt.bonds] == original


def test_dataframe_rows_are_read_tolerantly() -> None:
    """Rows of a residue are grouped, non-integer residue numbers skipped and
    unreadable serials, occupancies and B-factors replaced by defaults."""
    frame = pd.DataFrame(GROUND_TRUTH["tolerant_frame"])

    chain = ProteinChain.from_dataframe(frame, "0TST", 1, "A")

    residues = [
        (
            r.name,
            r.seq_id,
            [(a.name, a.serial, a.occupancy, a.b_factor) for a in r.iter_all_atoms()],
        )
        for r in chain.residues
    ]
    assert residues == GROUND_TRUTH["tolerant_frame_residues"]


# -- Waters and ligands (non-polymers) ---------------------------------------------


def _describe(group: ProteinChain) -> tuple[str, int, str, str, str, int]:
    """(chain_id, entity_id, entity_type, auth_chain_id, residue names, residues)."""
    names = "/".join(sorted({r.name for r in group.residues}))
    return (
        group.chain_id,
        group.entity_id,
        group.entity_type,
        group.auth_chain_id,
        names,
        group.num_residues,
    )


def _chain_summary(entry: ProteinEntry) -> list[tuple[int, str, int, int]]:
    return [(c.model_id, c.chain_id, c.num_residues, c.num_atoms) for c in entry.chains]


@pytest.mark.parametrize("filename", ["1hho.cif", "2OLO.pdb"])
def test_non_polymers_are_opt_in_and_leave_chains_alone(filename: str) -> None:
    """Default: no non-polymers. With the flag: the same chains, plus groups."""
    path = str(test_data_directory / filename)
    loader = ProteinEntry.from_pdb if filename.endswith(".pdb") else ProteinEntry.from_cif

    default = loader(path)
    with_non_polymers = loader(path, include_non_polymers=True)

    assert default.non_polymers == []
    assert with_non_polymers.non_polymers
    assert _chain_summary(with_non_polymers) == _chain_summary(default)
    for group in with_non_polymers.non_polymers:
        assert group.polypeptide is False
        assert group.bonds == []


def test_cif_non_polymers_follow_asym_units() -> None:
    """One group per mmCIF asym unit: each ligand alone, waters per chain."""
    entry = ProteinEntry.from_cif(
        str(test_data_directory / "1hho.cif"), include_non_polymers=True
    )

    assert [_describe(g) for g in entry.non_polymers] == GROUND_TRUTH["1hho_non_polymers"]


def test_pdb_non_polymers_mirror_asym_units() -> None:
    """PDB files have no asym units; ligands and pooled waters are rebuilt."""
    entry = ProteinEntry.from_pdb(
        str(test_data_directory / "2OLO.pdb"), include_non_polymers=True
    )

    groups = [(g.entity_type, *_describe(g)[4:]) for g in entry.non_polymers]
    assert groups == GROUND_TRUTH["2olo_non_polymers"]
    assert {g.chain_id for g in entry.non_polymers} == {"A"}


def test_pdb_chains_hold_polymer_residues_only() -> None:
    """HETATM ligands and waters are no longer residues of a PDB chain."""
    chain = ProteinChain.from_pdb(str(test_data_directory / "2OLO.pdb"), 1, "A")

    assert chain.num_residues == GROUND_TRUTH["2olo_chain_a_residues"]
    assert not {r.name for r in chain.residues} & {"HOH", "FAD", "6PC", "MPD"}


def test_pdb_models_keep_their_own_b_factors() -> None:
    """Every model has the B-factors of its own records.

    Read as one stack, all models used to get the B-factors of model 1.
    """
    path = str(test_data_directory / "2k4p.pdb")
    number, name = GROUND_TRUTH["2k4p_b_factors"]["atom"]

    entry = ProteinEntry.from_pdb(path)

    for model_id, b_factor in GROUND_TRUTH["2k4p_b_factors"]["by_model"].items():
        alone = ProteinChain.from_pdb(path, model_id, "A")
        for chain in (entry.get_chains(model_id=model_id)[0], alone):
            residue = next(r for r in chain.residues if r.seq_id == number)
            assert residue.get_atom(name).b_factor == pytest.approx(b_factor)


def test_pdb_models_may_differ_in_atoms(tmp_path: Path) -> None:
    """Models with different numbers of atoms used to be unreadable."""
    lines = _pdb_lines(GROUND_TRUTH["reused_numbers_pdb"])
    model_1 = ["MODEL        1", *lines, "ENDMDL"]
    model_2 = ["MODEL        2", *lines[:-1], "ENDMDL"]  # one water fewer
    path = tmp_path / "uneven_models.pdb"
    path.write_text("\n".join(model_1 + model_2 + ["END"]) + "\n")

    entry = ProteinEntry.from_pdb(str(path), include_non_polymers=True)

    expected = GROUND_TRUTH["uneven_models"]
    assert [c.num_atoms for c in entry.chains] == expected["chain_atoms"]
    assert [g.num_atoms for g in entry.non_polymers] == expected["water_atoms"]


def test_waters_written_as_atom_records_are_not_polymer(tmp_path: Path) -> None:
    """Simulation programs may write waters (WAT) as ATOM records."""
    path = tmp_path / "atom_water.pdb"
    _write_pdb(path, GROUND_TRUTH["atom_record_water_pdb"])

    entry = ProteinEntry.from_pdb(str(path), include_non_polymers=True)

    assert [r.name for r in entry["A"].residues] == ["GLY", "GLY"]
    assert [g.entity_type for g in entry.non_polymers] == ["water"]


@pytest.mark.parametrize("binary", [False, True])
def test_cif_and_bcif_non_polymers_agree(tmp_path: Path, binary: bool) -> None:
    """Masked (BCIF) and "." (CIF) label_seq_id both mark non-polymer atoms."""
    columns = {
        **GROUND_TRUTH["polymer_and_water"],
        "auth_seq_id": GROUND_TRUTH["polymer_and_water_auth_seq_id"],
    }
    path = tmp_path / ("model.bcif" if binary else "model.cif")
    (_write_bcif if binary else _write_cif)(path, columns)

    entry = ProteinEntry.from_cif(str(path), include_non_polymers=True)

    groups = [
        (g.chain_id, [(r.name, r.seq_id) for r in g.residues])
        for g in entry.non_polymers
    ]
    assert groups == GROUND_TRUTH["polymer_and_water_groups"]
    chains = [(c.chain_id, c.num_residues, c.num_atoms) for c in entry.chains]
    assert chains == GROUND_TRUTH["polymer_chains"]


def test_non_polymers_without_auth_seq_id_are_skipped_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Without auth_seq_id, non-polymer residues cannot be told apart."""
    path = tmp_path / "no_auth_seq_id.cif"
    _write_cif(path, GROUND_TRUTH["polymer_and_water"])

    entry = ProteinEntry.from_cif(str(path), include_non_polymers=True)

    assert entry.non_polymers == []
    assert "auth_seq_id" in caplog.text


# -- Bonds of waters and ligands --------------------------------------------------


def _bond_summary(entry: ProteinEntry) -> list[tuple[str, str, int]]:
    return [(g.chain_id, g.residues[0].name, len(g.bonds)) for g in entry.non_polymers]


def test_non_polymer_bonds_come_from_the_ccd() -> None:
    """With both flags, each ligand residue is bonded as the CCD defines it."""
    path = str(test_data_directory / "1hho.cif")

    entry = ProteinEntry.from_cif(path, detect_bonds_flag=True, include_non_polymers=True)
    unbonded = ProteinEntry.from_cif(path, include_non_polymers=True)

    assert _bond_summary(entry) == GROUND_TRUTH["1hho_non_polymer_bonds"]
    assert all(group.bonds == [] for group in unbonded.non_polymers)
    heme, oxygen = entry.non_polymers[1], entry.non_polymers[2]
    iron = heme.residues[0].get_atom("FE")
    assert sorted(a.name for a in heme.get_bonded(iron.serial)) == GROUND_TRUTH["hem_iron_partners"]
    bond = oxygen.bonds[0]
    found = (oxygen.get_atom(bond.a1).name, oxygen.get_atom(bond.a2).name, bond.order)
    assert found == GROUND_TRUTH["oxygen_bond"]


def test_non_polymer_bonds_leave_chain_bonds_alone() -> None:
    """Loading ligands with bonds changes no bond of the polymer chains."""
    path = str(test_data_directory / "1hho.cif")

    plain = ProteinEntry.from_cif(path, detect_bonds_flag=True)
    full = ProteinEntry.from_cif(path, detect_bonds_flag=True, include_non_polymers=True)

    assert [c.bonds for c in full.chains] == [c.bonds for c in plain.chains]


def test_pdb_non_polymer_bonds_come_from_the_ccd() -> None:
    """PDB-format ligands are bonded from the CCD as well."""
    entry = ProteinEntry.from_pdb(
        str(test_data_directory / "2OLO.pdb"),
        detect_bonds_flag=True,
        include_non_polymers=True,
    )

    bonds = [(g.residues[0].name, len(g.bonds)) for g in entry.non_polymers]
    assert bonds == GROUND_TRUTH["2olo_non_polymer_bonds"]


def test_components_missing_from_the_ccd_get_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A component newer than bri's CCD is loaded, unbonded, loudly."""
    path = tmp_path / "unknown_ligand.cif"
    _write_cif(path, GROUND_TRUTH["unknown_ligand"])

    entry = ProteinEntry.from_cif(
        str(path), detect_bonds_flag=True, include_non_polymers=True
    )

    assert [g.residues[0].name for g in entry.non_polymers] == ["lig"]
    assert entry.non_polymers[0].bonds == []
    assert "lig" in caplog.text


def _mse_atoms() -> list[tuple[str, str, int, str, str]]:
    """``(record, residue, number, atom, element)`` of the MSE chain; MSE is
    written as ``HETATM`` records, as in PDB files."""
    return [
        (
            "HETATM" if name == "MSE" else "ATOM",
            name,
            number,
            atom,
            "SE" if atom == "SE" else atom[0],
        )
        for name, number, atoms in GROUND_TRUTH["mse_chain"]
        for atom in atoms
    ]


def _chain_bonds(chain: ProteinChain) -> list[tuple[int, str, int, str, str]]:
    """Bonds as ``(residue, atom, residue, atom, order)``, in chain order."""
    where = {
        a.serial: (r.seq_id, a.name) for r in chain.residues for a in r.iter_all_atoms()
    }
    return [(*where[b.a1], *where[b.a2], b.order) for b in chain.bonds]


@pytest.mark.parametrize("suffix", [".pdb", ".cif"])
def test_modified_residues_are_bonded_from_the_ccd(
    tmp_path: Path, suffix: str
) -> None:
    """MSE gets its CCD bonds, and the peptide bonds to both neighbours."""
    atoms = _mse_atoms()
    path = tmp_path / f"mse{suffix}"
    if suffix == ".pdb":
        lines = [
            f"{record:<6s}{serial:5d}  {atom:<3s} {name} A{number:4d}    "
            + f"{1.27 * serial:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 10.00          "
            + f"{element:>2s}"
            for serial, (record, name, number, atom, element) in enumerate(atoms, 1)
        ]
        path.write_text("\n".join([*lines, "END"]) + "\n")
    else:
        _write_cif(
            path,
            {
                "group_PDB": [a[0] for a in atoms],
                "id": [str(i) for i in range(1, len(atoms) + 1)],
                "type_symbol": [a[4] for a in atoms],
                "label_atom_id": [a[3] for a in atoms],
                "label_comp_id": [a[1] for a in atoms],
                "label_asym_id": ["A"] * len(atoms),
                "label_seq_id": [str(a[2]) for a in atoms],
                "Cartn_x": [f"{1.27 * i:.3f}" for i in range(1, len(atoms) + 1)],
                "Cartn_y": ["0.0"] * len(atoms),
                "Cartn_z": ["0.0"] * len(atoms),
            },
        )

    chain = ProteinEntry.load(str(path), detect_bonds_flag=True).chains[0]

    assert [r.name for r in chain.residues] == ["ALA", "MSE", "ALA"]
    assert _chain_bonds(chain) == GROUND_TRUTH["mse_chain_bonds"]


@pytest.mark.parametrize("filename", ["2OLO.pdb", "2k4p.pdb"])
def test_pdb_residue_classes_agree_with_biotite(filename: str) -> None:
    """bri's CCD tells polymer residues of PDB files as biotite's filters do."""
    import biotite.structure as struc

    from bri.structure.pdb import pdb_atom_classes, read_pdb

    _, models = read_pdb(test_data_directory / filename)
    for _, model in models:
        is_polymer, is_water = pdb_atom_classes(model)
        in_polymer = ~model.hetero | struc.filter_amino_acids(model)
        expected = (in_polymer | struc.filter_nucleotides(model)) & ~is_water
        assert np.array_equal(is_polymer, expected)


def test_biotite_ccd_is_never_loaded() -> None:
    """Bonds and residue classes come from bri's CCD, not from biotite's."""
    import biotite.structure.info as info

    # Forget everything biotite read from its CCD (same file, caches cleared).
    info.set_ccd_path(Path(info.__file__).parent / "components.bcif")
    for filename in ("1hho.cif", "2OLO.pdb", "AF_AFP98088F1.bcif"):
        _ = ProteinEntry.load(
            str(test_data_directory / filename),
            detect_bonds_flag=True,
            include_non_polymers=True,
        )

    assert info.get_ccd.cache_info().currsize == 0


# -- Links between residues (struct_conn) -----------------------------------------


def _describe_links(entry: ProteinEntry) -> list[tuple[int, str, str, str]]:
    """``(model, partner 1, partner 2, type)`` per link; a partner reads
    ``chain:residue+number.atom``, plus ``/altloc`` for a named conformation."""
    where: dict[int, tuple[int, str]] = {}
    for group in entry.chains + entry.non_polymers:
        for res in group.residues:
            for atom in res.iter_all_atoms():
                alt = "" if atom.alt_loc == "." else f"/{atom.alt_loc}"
                name = f"{group.chain_id}:{res.name}{res.seq_id}.{atom.name}{alt}"
                where[atom.serial] = (group.model_id, name)
    return [
        (where[b.a1][0], where[b.a1][1], where[b.a2][1], b.order) for b in entry.links
    ]


def test_links_come_from_struct_conn() -> None:
    """1HHO's four Fe links (His-Fe, Fe-O2) are kept on the entry."""
    path = str(test_data_directory / "1hho.cif")

    entry = ProteinEntry.from_cif(path, detect_bonds_flag=True, include_non_polymers=True)

    assert _describe_links(entry) == GROUND_TRUTH["1hho_links"]
    # Links stay out of the bonds of the chains and groups they join.
    linked = {frozenset((b.a1, b.a2)) for b in entry.links}
    for group in entry.chains + entry.non_polymers:
        assert not linked & {frozenset((b.a1, b.a2)) for b in group.bonds}


@pytest.mark.parametrize(
    "kwargs", [{"detect_bonds_flag": True}, {"include_non_polymers": True}]
)
def test_links_need_bond_detection_and_their_atoms(kwargs: dict[str, bool]) -> None:
    """No links without detect_bonds_flag, or when the ligands are not loaded."""
    entry = ProteinEntry.from_cif(str(test_data_directory / "1hho.cif"), **kwargs)

    assert entry.links == []


def test_link_partners_are_resolved_per_model(tmp_path: Path) -> None:
    """Waters by author number, all named conformations, every model; no
    hydrogen bonds and no links to symmetry mates."""
    path = tmp_path / "links.cif"
    _write_cif(
        path,
        GROUND_TRUTH["link_atoms"],
        {"struct_conn": GROUND_TRUTH["link_records"]},
    )

    entry = ProteinEntry.from_cif(
        str(path), detect_bonds_flag=True, include_non_polymers=True
    )

    assert _describe_links(entry) == GROUND_TRUTH["expected_links"]


def test_invalid_link_residue_numbers_are_parse_failures(tmp_path: Path) -> None:
    records = {**GROUND_TRUTH["link_records"]}
    records["ptnr1_label_seq_id"] = ["x1", ".", ".", "."]
    path = tmp_path / "bad_links.cif"
    _write_cif(path, GROUND_TRUTH["link_atoms"], {"struct_conn": records})

    with pytest.raises(InvalidFileError, match="bad_links.cif"):
        _ = ProteinEntry.from_cif(str(path), detect_bonds_flag=True)


# -- Bond graphs -----------------------------------------------------------------


def _bond_graph_fingerprint(entry: ProteinEntry) -> tuple[int, str]:
    """``(bonds, sha1 prefix)`` of every chain's bonds and adjacency, in order.

    The order matters, not only the set of bonds: clash detection walks the
    bonds and adjacency lists in this order and, with early stop, reports the
    first violation it meets.
    """
    graph = [
        (
            c.model_id,
            c.chain_id,
            [(b.a1, b.a2, b.order) for b in c.bonds],
            list(c._adjacency.items()),
        )
        for c in entry.chains
    ]
    n_bonds = sum(len(c.bonds) for c in entry.chains)
    return n_bonds, hashlib.sha1(repr(graph).encode()).hexdigest()[:16]


@pytest.mark.parametrize("filename", list(GROUND_TRUTH["bond_graphs"]))
def test_bond_graphs_are_unchanged(filename: str) -> None:
    """Bonds and adjacency lists, in order, match the recorded fingerprints."""
    path = str(test_data_directory / filename)
    load = ProteinEntry.from_pdb if filename.endswith(".pdb") else ProteinEntry.from_cif

    entry = load(path, detect_bonds_flag=True)

    assert _bond_graph_fingerprint(entry) == GROUND_TRUTH["bond_graphs"][filename]


def test_conformations_are_bonded_in_file_order() -> None:
    """Bonds between alternate conformations follow the file, in every run.

    The labels used to be matched through a set, whose order of strings
    changes with Python's per-process hash seed.
    """
    atom_data = {k: np.asarray(v) for k, v in GROUND_TRUTH["two_conformations"].items()}

    chain = ProteinChain.from_dict("0TST", 1, "A", atom_data, detect_bonds_flag=True)

    names = {
        a.serial: f"{r.seq_id}{a.name}" + ("" if a.alt_loc == "." else f"/{a.alt_loc}")
        for r in chain.residues
        for a in r.iter_all_atoms()
    }
    bonds = [(names[b.a1], names[b.a2]) for b in chain.bonds]
    assert bonds == GROUND_TRUTH["two_conformations_bonds"]
