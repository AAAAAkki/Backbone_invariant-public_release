# -*- coding = utf-8 -*-
# @File: chain_test.PY

"""Tests for :class:`bri.structure.ProteinChain`."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bri import ProteinChain, Residue
from bri.invariant import BRI_COLUMNS_FULL, INVARIANT_META_COLUMNS, LAI_COLUMNS
from bri.structure import LEGACY_COLUMNS, Atom

test_data_directory = Path(__file__).parent / "test_data"

GROUND_TRUTH = {
    # 1HHO chain A (tests/test_data/1hho.cif, model 1).
    "1hho_A": {
        "pdb_id": "1HHO",
        "model_id": 1,
        "chain_id": "A",
        "first_residue": "VAL",
        "n_residues": 141,
        "n_atoms": 1069,  # also the row count of 1HHO-1-1-A-1-141.csv
        "n_backbone_atoms": 141 * 3,
    },
    # Local PDB-format files: polymer residues of the first model's chain A
    # (2OLO's chain A also carries 254 HETATM ligand/water residues).
    "pdb_files": {"2OLO.pdb": 393, "2k4p.pdb": 65},
    # Physical ranges of the computed invariants.
    "bri_coordinate_bound": 2.0,  # local-frame coordinates stay within ±2
    "bond_length_bounds": (1.0, 2.0),  # Å, for N–CA, CA–C, C–N
    "bond_angle_bounds": (0.0, 180.0),  # degrees
    # 1HHO chain A without residues 50–52: segments 1–49 and 53–141.
    "gap": {"removed": (50, 52), "segments": [(1, 50), (53, None)], "rows": 138},
    # Second positions (alternate location B) given to atoms of 1HHO chain A:
    # a backbone CA refuses the chain, a side-chain CB does not.
    "altloc": {"residue": 10, "backbone_atom": "CA", "side_chain_atom": "CB"},
}


@pytest.fixture(scope="module")
def chain() -> ProteinChain:
    """1HHO chain A: 141 residues, 1069 atoms — the shared read-only fixture."""
    return ProteinChain.from_cif(str(test_data_directory / "1hho.cif"), 1, "A")


@pytest.fixture(scope="module")
def bonded_chain() -> ProteinChain:
    """The same chain with covalent bonds detected."""
    return ProteinChain.from_cif(
        str(test_data_directory / "1hho.cif"), 1, "A", detect_bonds_flag=True
    )


# -- Construction -----------------------------------------------------------


def test_from_cif_local_file(chain: ProteinChain):
    expected = GROUND_TRUTH["1hho_A"]
    assert chain.pdb_id == expected["pdb_id"]
    assert chain.model_id == expected["model_id"]
    assert chain.chain_id == expected["chain_id"]
    assert chain.polypeptide is True
    assert chain.entity_type.startswith("polypeptide")
    assert chain.residues[0].seq_id == 1
    assert chain.residues[-1].seq_id == expected["n_residues"]


@pytest.mark.parametrize("filename", list(GROUND_TRUTH["pdb_files"]))
def test_from_pdb_local_file(filename: str):
    chain = ProteinChain.from_pdb(str(test_data_directory / filename), 1, "A")
    assert chain.num_residues == GROUND_TRUTH["pdb_files"][filename]
    assert chain.polypeptide is True


@pytest.mark.network
def test_from_cif_by_pdb_id():
    chain = ProteinChain.from_cif("2HHB", 1, "A")
    assert chain.pdb_id == "2HHB"
    assert chain.polypeptide is True
    assert chain.num_residues > 100


# -- DataFrame conversion -----------------------------------------------------


def test_to_dataframe_matches_reference_csv(chain: ProteinChain):
    """All exported atoms match the legacy reference export exactly."""
    reference = pd.read_csv(test_data_directory / "1HHO-1-1-A-1-141.csv")
    exported = chain.to_dataframe()
    merged = reference.merge(
        exported, on=["residue_id", "atom"], suffixes=("_ref", "_new")
    )
    assert len(merged) == len(reference) == GROUND_TRUTH["1hho_A"]["n_atoms"]
    for axis in "xyz":
        assert np.allclose(merged[f"{axis}_ref"], merged[f"{axis}_new"])
    assert (merged["residue_label_ref"] == merged["residue_label_new"]).all()


def test_to_dataframe_columns(chain: ProteinChain):
    frame = chain.to_dataframe()
    assert set(LEGACY_COLUMNS) <= set(frame.columns)
    assert len(frame) == GROUND_TRUTH["1hho_A"]["n_atoms"]

    backbone = chain.to_dataframe(backbone_only=True)
    assert set(backbone["atom"]) == {"N", "CA", "C"}
    assert (
        len(backbone)
        == chain.num_backbone_atoms
        == GROUND_TRUTH["1hho_A"]["n_backbone_atoms"]
    )


def test_dataframe_round_trip(chain: ProteinChain):
    rebuilt = ProteinChain.from_dataframe(
        chain.to_dataframe(),
        pdb_id=chain.pdb_id,
        model_id=chain.model_id,
        chain_id=chain.chain_id,
        polypeptide=True,
    )
    assert rebuilt.num_residues == chain.num_residues
    assert rebuilt.num_atoms == chain.num_atoms
    assert np.allclose(rebuilt.get_backbone_xyz(), chain.get_backbone_xyz())


# -- Properties and accessors ---------------------------------------------------


def test_chain_properties(chain: ProteinChain):
    expected = GROUND_TRUTH["1hho_A"]
    assert len(chain) == chain.num_residues == expected["n_residues"]
    assert chain.num_atoms == expected["n_atoms"]
    assert chain.is_empty is False


def test_empty_chain():
    empty = ProteinChain(pdb_id="0EMP", model_id=1, chain_id="A")
    assert empty.is_empty is True
    assert len(empty) == 0
    assert empty.get_invariant().empty is True
    assert empty.get_backbone_xyz().shape == (0, 3, 3)


def test_residue_accessors(chain: ProteinChain):
    residue = chain.residues[0]
    assert residue.name == GROUND_TRUTH["1hho_A"]["first_residue"]
    assert residue.auth_seq_id == residue.seq_id
    assert residue.n.name == "N"
    assert residue.ca.name == "CA"
    assert residue.c.name == "C"
    assert residue.has_complete_backbone is True
    assert residue.get_atom("N") is residue.n
    assert residue.get_atom("ZZ") is None

    ca = residue.ca
    assert chain.get_atom(ca.serial) is ca
    assert chain.get_atom(-1) is None


def test_backbone_accessors_raise_on_incomplete_residue():
    incomplete = Residue(
        name="GLY",
        seq_id=7,
        atoms={"N": [Atom(serial=1, name="N", element="N", x=0.0, y=0.0, z=0.0)]},
    )
    assert incomplete.n.name == "N"
    with pytest.raises(KeyError):
        _ = incomplete.ca
    with pytest.raises(KeyError):
        _ = incomplete.c
    # The tolerant lookups keep returning None / False.
    assert incomplete.get_atom("CA") is None
    assert incomplete.has_complete_backbone is False


def test_backbone_extraction(chain: ProteinChain):
    xyz = chain.get_backbone_xyz()
    assert xyz.shape == (chain.num_residues, 3, 3)
    assert np.isfinite(xyz).all()
    assert chain.get_backbone_mask().all()
    assert sum(1 for _ in chain.iter_backbone_atoms()) == chain.num_backbone_atoms


# -- Bond handling --------------------------------------------------------------


def test_bond_detection(bonded_chain: ProteinChain):
    ca = bonded_chain.residues[0].ca
    assert bonded_chain.bonds, "no bonds detected"
    assert {"N", "C", "CB"} <= {a.name for a in bonded_chain.get_bonded(ca.serial)}
    assert (
        bonded_chain.get_bond_between(ca.serial, bonded_chain.residues[0].n.serial)
        is not None
    )
    assert bonded_chain.bond_distance(ca.serial, bonded_chain.residues[0].c.serial) == 1
    assert bonded_chain.bond_distance(ca.serial, ca.serial) == 0
    assert bonded_chain.get_bonded(-1) == []


def test_chain_without_bond_detection(chain: ProteinChain):
    assert chain.bonds == []
    assert chain.get_bonded(chain.residues[0].ca.serial) == []
    assert chain.bond_distance(1, 2) == -1


# -- Invariants ------------------------------------------------------------------


def test_get_invariant_bri(chain: ProteinChain):
    invariant = chain.get_invariant()
    assert list(invariant.columns) == INVARIANT_META_COLUMNS + BRI_COLUMNS_FULL
    assert len(invariant) == chain.num_residues

    values = invariant[BRI_COLUMNS_FULL].astype(float).to_numpy()
    assert np.isfinite(values).all()
    # Local-frame coordinates of N, CA, C stay within the unit frame.
    bound = GROUND_TRUTH["bri_coordinate_bound"]
    assert np.abs(values[:, 3:]).max() < bound


def test_get_invariant_lai(chain: ProteinChain):
    lai = chain.get_invariant("lai")
    assert list(lai.columns) == INVARIANT_META_COLUMNS + LAI_COLUMNS
    assert len(lai) == chain.num_residues

    length_min, length_max = GROUND_TRUTH["bond_length_bounds"]
    lengths = lai[["length(N)", "length(A)", "length(C)"]].astype(float).to_numpy()
    assert np.nanmin(lengths) > length_min
    assert np.nanmax(lengths) < length_max

    angle_min, angle_max = GROUND_TRUTH["bond_angle_bounds"]
    angles = lai[["angle(N)", "angle(A)", "angle(C)"]].astype(float).to_numpy()
    assert np.nanmin(angles) > angle_min
    assert np.nanmax(angles) < angle_max


def test_get_invariant_all(chain: ProteinChain):
    """``"all"`` gives the BRI and LAI columns of one computation."""
    both = chain.get_invariant("all")

    assert list(both.columns) == INVARIANT_META_COLUMNS + BRI_COLUMNS_FULL + LAI_COLUMNS
    bri_columns = INVARIANT_META_COLUMNS + BRI_COLUMNS_FULL
    lai_columns = INVARIANT_META_COLUMNS + LAI_COLUMNS
    pd.testing.assert_frame_equal(both[bri_columns], chain.get_invariant("bri"))
    pd.testing.assert_frame_equal(both[lai_columns], chain.get_invariant("lai"))


def test_get_invariant_keeps_a_broken_chain_as_one_unit(chain: ProteinChain):
    """After a gap, a new frame starts, but ``chain_length`` is the chain's."""
    expected = GROUND_TRUTH["gap"]
    first, last = expected["removed"]
    broken = ProteinChain(
        pdb_id=chain.pdb_id,
        model_id=chain.model_id,
        chain_id=chain.chain_id,
        polypeptide=True,
        residues=[r for r in chain.residues if not first <= r.seq_id <= last],
    )
    segments = pd.concat(
        [chain.slice_residues(s, e).get_invariant() for s, e in expected["segments"]],
        ignore_index=True,
    )

    invariant = broken.get_invariant()

    assert (invariant["chain_length"] == expected["rows"]).all()
    pd.testing.assert_frame_equal(
        invariant.drop(columns="chain_length"), segments.drop(columns="chain_length")
    )


def _with_second_position(chain: ProteinChain, seq_id: int, name: str) -> ProteinChain:
    """A copy of *chain* in which atom *name* of residue *seq_id* also has an
    alternate location B, 0.2 Å away."""
    copy = chain.clone()
    residue = next(r for r in copy.residues if r.seq_id == seq_id)
    atom = residue.atoms[name][0]
    second = replace(atom, serial=atom.serial + 100_000, alt_loc="B", x=atom.x + 0.2)
    residue.atoms[name].append(second)
    return copy


def test_get_invariant_refuses_backbone_alternate_locations(chain: ProteinChain):
    expected = GROUND_TRUTH["altloc"]
    disordered = _with_second_position(
        chain, expected["residue"], expected["backbone_atom"]
    )

    with pytest.raises(ValueError, match=r"in 1 residue\(s\) \(10\)"):
        _ = disordered.get_invariant()


def test_get_invariant_allows_side_chain_alternate_locations(chain: ProteinChain):
    expected = GROUND_TRUTH["altloc"]
    disordered = _with_second_position(
        chain, expected["residue"], expected["side_chain_atom"]
    )

    pd.testing.assert_frame_equal(disordered.get_invariant(), chain.get_invariant())


def test_get_invariant_of_a_slice_without_alternate_locations(chain: ProteinChain):
    """A cleaned slice that leaves the residue out is computed."""
    first = chain.residues[0].seq_id
    disordered = _with_second_position(chain, first, "N")

    piece = disordered.slice_residues(first + 1)

    assert len(piece.get_invariant()) == chain.num_residues - 1


def test_get_invariant_rejects_unknown_type(chain: ProteinChain):
    with pytest.raises(ValueError):
        _ = chain.get_invariant("no-such-invariant")  # pyright: ignore[reportArgumentType]


def test_get_invariant_non_polypeptide(chain: ProteinChain):
    non_poly = ProteinChain(
        pdb_id=chain.pdb_id, model_id=1, chain_id="A", polypeptide=False
    )
    assert non_poly.get_invariant().empty is True


def test_save_invariant(chain: ProteinChain, tmp_path: Path):
    path = tmp_path / "1HHO_1_A.csv"
    chain.save_invariant(path)
    saved = pd.read_csv(path)
    assert len(saved) == chain.num_residues
    assert list(saved.columns) == list(chain.get_invariant().columns)


# -- Slicing and filtering ---------------------------------------------------------


def test_slice_residues_by_range(chain: ProteinChain):
    segment = chain.slice_residues(10, 20)
    assert segment.pdb_id == chain.pdb_id
    assert segment.chain_id == chain.chain_id
    assert segment.polypeptide is chain.polypeptide
    assert segment.num_residues == 10
    assert segment.residues[0].seq_id == 10
    assert segment.residues[-1].seq_id == 19
    assert len(segment.get_invariant()) == 10


def test_slice_residues_by_length(chain: ProteinChain):
    assert chain.slice_residues(10, chain_length=5).num_residues == 5
    assert chain.slice_residues(chain_length=5).residues[-1].seq_id == 5


def test_slice_residues_rejects_conflicting_arguments(chain: ProteinChain):
    with pytest.raises(ValueError):
        _ = chain.slice_residues(10, 20, chain_length=5)


def test_match(chain: ProteinChain):
    assert chain.match(pdb_id=GROUND_TRUTH["1hho_A"]["pdb_id"], model_id=1)
    assert chain.match(chain_id=["A", "B"])  # membership
    assert chain.match(num_residues=lambda n: n > 100)  # predicate
    assert not chain.match(pdb_id="2HHB")
    assert not chain.match(num_residues=lambda n: n < 100)
    with pytest.raises(AttributeError):
        _ = chain.match(no_such_attribute=1)


# -- Cloning and perturbation --------------------------------------------------------


def test_clone_is_deep(chain: ProteinChain):
    clone = chain.clone()
    assert clone == chain
    clone.residues[0].ca.x += 100.0
    assert clone.residues[0].ca.x != chain.residues[0].ca.x


def test_perturb_displaces_within_radius(chain: ProteinChain):
    perturbed = chain.clone()
    before = perturbed.get_backbone_xyz()
    perturbed.perturb(0.5, np.random.default_rng(42))
    displacement = np.linalg.norm(perturbed.get_backbone_xyz() - before, axis=-1)
    assert (displacement > 0).all()
    assert (displacement <= 0.5 + 1e-9).all()
    # The source chain is untouched.
    assert np.allclose(chain.get_backbone_xyz(), before)


def test_perturb_changes_invariant(chain: ProteinChain):
    perturbed = chain.clone()
    before = perturbed.get_invariant()[BRI_COLUMNS_FULL].astype(float).to_numpy()
    perturbed.perturb(0.1, np.random.default_rng(1))
    after = perturbed.get_invariant()[BRI_COLUMNS_FULL].astype(float).to_numpy()
    assert not np.allclose(before, after)


def test_perturb_is_deterministic(chain: ProteinChain):
    first, second = chain.clone(), chain.clone()
    first.perturb(0.5, np.random.default_rng(7))
    second.perturb(0.5, np.random.default_rng(7))
    assert np.allclose(first.get_backbone_xyz(), second.get_backbone_xyz())


# -- Identity ---------------------------------------------------------------------------


def test_equality_and_hash(chain: ProteinChain):
    twin = ProteinChain.from_cif(str(test_data_directory / "1hho.cif"), 1, "A")
    other = ProteinChain.from_cif(str(test_data_directory / "1hho.cif"), 1, "B")
    assert chain == twin
    assert hash(chain) == hash(twin)
    assert chain != other
