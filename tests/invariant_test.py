# -*- coding = utf-8 -*-
# @File: invariant_test.PY

"""Regression tests for the invariant values of the local test structures.

The fingerprints below were recorded from the invariant code as of v1.3.3.
Changes to how invariants are computed or called must keep them.
"""

import hashlib
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from bri import ProteinChain, ProteinEntry
from bri.invariant import BTP_ATTR, InvariantType, get_invariant

test_data_directory = Path(__file__).parent / "test_data"

GROUND_TRUTH: dict[str, Any] = {
    # (rows, sha1 prefix) of ProteinEntry.get_entry_invariant(<type>) per file,
    # column by column; see _invariant_fingerprint. The BRI fingerprints date
    # from v1.3.3. The LAI ones were re-recorded when LAI came to be computed
    # from the coordinates instead of from the BRI rounded to 3 decimals, which
    # moved its values by at most 0.001 Å and under 0.1°.
    "fingerprints": {
        ("1hho.cif", "bri"): (287, "0dd1ee6295a12a42"),
        ("1hho.cif", "lai"): (287, "56cb57863369864f"),
        ("AF_AFP98088F1.bcif", "bri"): (1400, "354ceacd6f4589d8"),
        ("AF_AFP98088F1.bcif", "lai"): (1400, "53ce7853a68ebd05"),
        ("2k4p.pdb", "bri"): (1300, "fa36ab6b810ad66f"),  # 20 models
        ("2k4p.pdb", "lai"): (1300, "80a2929127be38a1"),
        ("2OLO.pdb", "bri"): (393, "5ff4bf144a317a10"),
        ("2OLO.pdb", "lai"): (393, "f93f327b7fc0bbc8"),
    },
    # Largest difference to biotite's geometry of 1HHO chain A: lengths in Å
    # and angles in degrees are rounded to 3 and 2 decimals, and biotite keeps
    # coordinates in single precision (about 0.0001° more for angles).
    "biotite_tolerance": {"length": 0.0005, "angle": 0.006},
}


def _number(value: Any) -> str:
    """Text of one number: ``repr`` of the float, ``-0.0`` as ``0.0``."""
    number = float(value)
    if math.isnan(number):
        return "nan"
    return repr(number + 0.0)  # -0.0 + 0.0 is 0.0


def _invariant_fingerprint(invariant: pd.DataFrame) -> tuple[int, str]:
    """``(rows, sha1 prefix)`` of an invariant table, column by column.

    Text columns are compared as text and every other value as a number, so
    the fingerprint does not depend on column dtypes (the core computation
    returns some numeric columns as ``object``) or on how a pandas version
    prints numbers. A zero's sign is ignored.
    """
    text_columns = {"pdb_id", "chain_id", "residue_label"}
    columns = [
        (
            name,
            [
                str(value) if name in text_columns else _number(value)
                for value in invariant[name].tolist()
            ],
        )
        for name in invariant.columns
    ]
    digest = hashlib.sha1(repr(columns).encode()).hexdigest()[:16]
    return len(invariant), digest


@pytest.fixture(scope="module")
def entries() -> dict[str, ProteinEntry]:
    """The test structures, each loaded once."""
    loaded: dict[str, ProteinEntry] = {}
    for filename in {name for name, _ in GROUND_TRUTH["fingerprints"]}:
        path = str(test_data_directory / filename)
        if filename.endswith(".pdb"):
            loaded[filename] = ProteinEntry.from_pdb(path)
        else:
            loaded[filename] = ProteinEntry.from_cif(path)
    return loaded


@pytest.mark.parametrize(
    ("filename", "invariant_type"), list(GROUND_TRUTH["fingerprints"])
)
def test_invariants_are_unchanged(
    entries: dict[str, ProteinEntry], filename: str, invariant_type: InvariantType
) -> None:
    """Every value, column and row matches the recorded invariants."""
    expected = GROUND_TRUTH["fingerprints"][(filename, invariant_type)]

    invariant = entries[filename].get_entry_invariant(invariant_type)

    assert _invariant_fingerprint(invariant) == expected


def test_fingerprint_ignores_dtype_and_zero_sign() -> None:
    """The same numbers give the same fingerprint as floats or objects."""
    floats = pd.DataFrame({"chain_id": ["A", "A"], "x(N)": [-0.0, float("nan")]})
    objects = pd.DataFrame(
        {"chain_id": ["A", "A"], "x(N)": pd.Series([0.0, float("nan")], dtype=object)}
    )

    assert _invariant_fingerprint(floats) == _invariant_fingerprint(objects)


# -- The core function --------------------------------------------------------------


@pytest.fixture
def backbone() -> pd.DataFrame:
    """Backbone atoms of 1HHO chain A, as ProteinChain.to_dataframe gives them."""
    chain = ProteinChain.from_cif(str(test_data_directory / "1hho.cif"), 1, "A")
    return chain.to_dataframe(backbone_only=True)


def test_core_refuses_repeated_backbone_atoms(backbone: pd.DataFrame) -> None:
    """A second CA (an alternate location) is an explicit error."""
    second = backbone.loc[
        (backbone["residue_id"] == 10) & (backbone["atom"] == "CA"), :
    ]
    repeated: pd.DataFrame = pd.concat([backbone, second], ignore_index=True)

    with pytest.raises(ValueError, match=r"alternate locations in residue\(s\) 10;"):
        _ = get_invariant(repeated)


def test_core_refuses_chains_without_an_atom_type(backbone: pd.DataFrame) -> None:
    """A CA-only model is an explicit error, not an IndexError."""
    with pytest.raises(ValueError, match="No N, C atoms"):
        _ = get_invariant(backbone.loc[backbone["atom"] == "CA", :])


def test_core_leaves_its_input_unchanged(backbone: pd.DataFrame) -> None:
    before = backbone.copy()

    invariant = get_invariant(backbone, angle=True)
    # extended = get_invariant_BTP(invariant)

    pd.testing.assert_frame_equal(backbone, before)
    assert not set(BTP_ATTR) & set(invariant.columns)
    # assert set(BTP_ATTR) <= set(extended.columns)


# -- LAI against biotite's geometry -------------------------------------------------


def test_lai_matches_biotite_geometry() -> None:
    """Bond lengths, bond angles and φ/ψ/ω of 1HHO A, as biotite computes them."""
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx

    structure = cast(
        struc.AtomArray,
        pdbx.get_structure(
            pdbx.CIFFile.read(test_data_directory / "1hho.cif"), model=1
        ),
    )
    in_chain_a = (structure.chain_id == "A") & struc.filter_amino_acids(structure)
    atoms = cast(struc.AtomArray, structure[in_chain_a])
    coord = np.asarray(atoms.coord, dtype=float)
    names = np.asarray(atoms.atom_name)
    xyz = {name: coord[names == name] for name in ("N", "CA", "C")}
    phi, psi, omega = (np.degrees(angles) for angles in struc.dihedral_backbone(atoms))
    expected = {
        "length(N)": np.r_[
            np.nan, np.linalg.norm(xyz["N"][1:] - xyz["C"][:-1], axis=1)
        ],
        "length(A)": np.linalg.norm(xyz["CA"] - xyz["N"], axis=1),
        "length(C)": np.linalg.norm(xyz["C"] - xyz["CA"], axis=1),
        "angle(A)": np.degrees(struc.angle(xyz["N"], xyz["CA"], xyz["C"])),
        "tau(NA)": phi,
        "tau(AC)": psi,
        "tau(CN)": omega,
    }
    tolerance = GROUND_TRUTH["biotite_tolerance"]

    lai = ProteinChain.from_cif(
        str(test_data_directory / "1hho.cif"), 1, "A"
    ).get_invariant("lai")

    for column, values in expected.items():
        ours = lai[column].to_numpy(float)
        assert np.array_equal(np.isnan(ours), np.isnan(values)), column
        both = ~np.isnan(ours)
        difference = np.abs(ours[both] - values[both])
        if column.startswith("tau"):
            difference = np.minimum(difference, 360 - difference)
        limit = tolerance["length" if column.startswith("length") else "angle"]
        assert difference.max() <= limit + 1e-9, column
