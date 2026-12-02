# -*- coding = utf-8 -*-
# @File: entry_test.PY

"""Tests for :class:`bri.structure.ProteinEntry`."""

import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from bri import ProteinChain, ProteinEntry

test_data_directory = Path(__file__).parent / "test_data"

# Expected values for the reference test structures. Update this table when
# the test data or the expected function results change.
GROUND_TRUTH: dict[str, Any] = {
    # 1HHO extract (tests/test_data/1hho.cif).
    "1hho": {
        "pdb_id": "1HHO",
        "chains": [("A", 141), ("B", 146)],  # (chain_id, residues)
        "n_residues": 287,
        "n_atoms": 2192,
    },
    # Local PDB-format files: (models, polymer residues per model) for chain A
    # (2OLO's chain A also carries 254 HETATM ligand/water residues).
    "pdb_files": {"2OLO.pdb": (1, 393), "2k4p.pdb": (20, 65)},
    # ProteinEntry.load: name a test file is saved as -> (test file, loader
    # whose result it must match).
    "load": {
        "1hho.cif": ("1hho.cif", "from_cif"),
        "AF_AFP98088F1.bcif": ("AF_AFP98088F1.bcif", "from_cif"),
        "2OLO.pdb": ("2OLO.pdb", "from_pdb"),
        "pdb2olo.ent": ("2OLO.pdb", "from_pdb"),  # wwPDB archive file name
        "2OLO.PDB": ("2OLO.pdb", "from_pdb"),
    },
}


@pytest.fixture(scope="module")
def entry() -> ProteinEntry:
    """1HHO extract: chains A (141 residues) and B (146), 2192 atoms in total."""
    return ProteinEntry.from_cif(str(test_data_directory / "1hho.cif"))


# -- Construction -----------------------------------------------------------


def test_from_cif_local_file(entry: ProteinEntry):
    expected = GROUND_TRUTH["1hho"]
    assert entry.pdb_id == expected["pdb_id"]
    assert entry.num_chains == len(expected["chains"])
    assert entry.num_residues == expected["n_residues"]
    assert entry.num_atoms == expected["n_atoms"]
    assert entry.peptide is True
    assert [(c.chain_id, c.num_residues) for c in entry.iter_chains()] == expected[
        "chains"
    ]
    assert {"entity", "entity_poly"} <= set(entry.metadata)


@pytest.mark.parametrize("filename", list(GROUND_TRUTH["pdb_files"]))
def test_from_pdb_local_file(filename: str):
    n_models, n_residues = GROUND_TRUTH["pdb_files"][filename]
    entry = ProteinEntry.from_pdb(str(test_data_directory / filename))
    assert entry.pdb_id == Path(filename).stem.upper()
    assert entry.num_chains == n_models
    assert {c.chain_id for c in entry.chains} == {"A"}
    assert {c.model_id for c in entry.chains} == set(range(1, n_models + 1))
    assert entry.num_residues == n_models * n_residues


@pytest.mark.parametrize("saved_as", list(GROUND_TRUTH["load"]))
def test_load_picks_the_reader_by_suffix(tmp_path: Path, saved_as: str):
    original, loader = GROUND_TRUTH["load"][saved_as]
    path = tmp_path / saved_as
    _ = shutil.copy(test_data_directory / original, path)
    expected = getattr(ProteinEntry, loader)(str(test_data_directory / original))

    entry = ProteinEntry.load(path)

    assert entry.pdb_id == expected.pdb_id
    assert [(c.model_id, c.chain_id, c.num_atoms) for c in entry.chains] == [
        (c.model_id, c.chain_id, c.num_atoms) for c in expected.chains
    ]


def test_empty_entry():
    entry = ProteinEntry(pdb_id="0EMP")
    assert entry.num_chains == 0
    assert entry.peptide is False
    assert entry.to_dataframe().empty
    assert entry.get_entry_invariant().empty


@pytest.mark.network
def test_from_cif_by_pdb_id():
    entry = ProteinEntry.from_cif("2HHB")
    assert entry.pdb_id == "2HHB"
    assert entry.peptide is True
    assert entry.num_chains >= 2


# -- Chain access -----------------------------------------------------------


def test_getitem(entry: ProteinEntry):
    assert entry["A"].chain_id == "A"
    assert entry["A"] == ProteinChain.from_cif(
        str(test_data_directory / "1hho.cif"), 1, "A"
    )
    with pytest.raises(KeyError):
        entry["Z"]


def test_get_chains(entry: ProteinEntry):
    chain_lengths = dict(GROUND_TRUTH["1hho"]["chains"])
    assert len(entry.get_chains(chain_id="A")) == 1
    assert len(entry.get_chains(chain_id=list(chain_lengths))) == 2
    assert entry.get_chains(chain_id="Z") == []
    assert len(entry.get_chains(model_id=1)) == 2

    threshold = max(chain_lengths.values())
    long_chains = entry.get_chains(num_residues=lambda n: n > threshold)
    # Only chain B passes the threshold.
    assert [c.chain_id for c in long_chains] == [
        cid for cid, n in chain_lengths.items() if n > threshold
    ]


def test_iterators(entry: ProteinEntry):
    assert sum(1 for _ in entry.iter_chains()) == entry.num_chains
    assert sum(1 for _ in entry.iter_residues()) == entry.num_residues
    # The 1HHO extract carries no alternate conformations, so the primary-
    # conformation iteration sees every atom.
    assert sum(1 for _ in entry.iter_atoms()) == entry.num_atoms


# -- DataFrame and invariants --------------------------------------------------


def test_to_dataframe(entry: ProteinEntry):
    frame = entry.to_dataframe()
    assert len(frame) == entry.num_atoms

    backbone = entry.to_dataframe(backbone_only=True)
    assert len(backbone) == sum(c.num_backbone_atoms for c in entry.chains)


def test_get_entry_invariant(entry: ProteinEntry):
    invariant = entry.get_entry_invariant()
    assert "pdb_id" in invariant.columns
    assert (invariant["pdb_id"] == GROUND_TRUTH["1hho"]["pdb_id"]).all()
    assert len(invariant) == entry.num_residues


def test_get_entry_invariant_respects_chain_filters(entry: ProteinEntry):
    chain_lengths = dict(GROUND_TRUTH["1hho"]["chains"])
    invariant_a = entry.get_entry_invariant(chain_id="A")
    assert len(invariant_a) == chain_lengths["A"]
    pd.testing.assert_frame_equal(
        invariant_a.drop(columns="pdb_id"), entry["A"].get_invariant()
    )


def test_save_invariant(entry: ProteinEntry, tmp_path: Path):
    path = tmp_path / "1HHO.csv"
    entry.save_invariant(path)
    saved = pd.read_csv(path)
    assert len(saved) == entry.num_residues
    assert list(saved.columns)[0] == "pdb_id"
