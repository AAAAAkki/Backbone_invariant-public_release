# -*- coding = utf-8 -*-
# @File: ccd_test.PY

"""Tests for :mod:`bri.structure.ccd`, bri's copy of the Chemical Component
Dictionary (CCD).

A small sample CCD (``test_data/ccd_sample.cif``) exercises the builder and
the lookups; the snapshot shipped with bri is checked against fingerprints of
the standard residues. The test marked ``network`` checks that the wwPDB file
can be reached.
"""

import gzip
import hashlib
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests

from bri.structure import ccd

test_data_directory = Path(__file__).parent / "test_data"

GROUND_TRUTH: dict[str, Any] = {
    # The sample lists ZN first; components are kept in ID order.
    "components": ["AAA", "BNZ", "OLD", "ZN"],
    "bonds": {
        "AAA": (("N", "CA", "SING"), ("CA", "C", "SING"), ("C", "O", "DOUB")),
        "BNZ": (("C1", "C2", "DOUB"), ("C2", "C3", "SING")),  # aromatic
        "OLD": (("C1", "NA", "SING"),),  # obsolete; one bond written as items
        "ZN": (),  # an ion: no bonds
    },
    "n_bonds": 6,
    "aromatic": [False, False, False, True, True, False],
    "aromatic_bonds": {
        "AAA": (),
        "BNZ": (("C1", "C2"), ("C2", "C3")),
        "OLD": (),
        "ZN": (),
    },
    "amino_acids": ("AAA",),  # L-PEPTIDE LINKING
    "nucleotides": ("OLD",),  # DNA LINKING
    "names": ["test amino acid", "benzene (α test)", "obsolete component", "ZINC ION"],
    "newest_component": "2025-05-06",
    "last_modified": "Sat, 07 Nov 2026 01:55:32 GMT",
    "source_modified": "2026-11-07T01:55:32+00:00",
    # The shipped snapshot: the bonds of the 20 standard amino acids and MSE,
    # as (number of bonds, start of the SHA-256 of their repr). When the
    # snapshot was built, the 20 matched aa-variants-v1.cif exactly.
    "standard_residues": (
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE "
        + "LEU LYS MET PHE PRO SER THR TRP TYR VAL MSE"
    ).split(),
    "standard_bonds": (392, "9501473a0a1d9d5d"),
    "mse_bonds": 19,
    # Aromatic bonds in the snapshot: a benzene ring has 6, TRP's indole 10
    # and HIS's imidazole 5; PTR is a modified TYR.
    "aromatic_bond_counts": {
        "ALA": 0,
        "HIS": 5,
        "PHE": 6,
        "TYR": 6,
        "TRP": 10,
        "PTR": 6,
    },
    "min_components": 45000,
}


@pytest.fixture
def sample_ccd(tmp_path: Path) -> Iterator[Path]:
    """Build bri's CCD from the sample and use it; restore the default after."""
    built = tmp_path / "ccd.npz"
    ccd.build_ccd(built, test_data_directory / "ccd_sample.cif")
    ccd.set_ccd_path(built)
    yield built
    ccd.set_ccd_path(None)


@pytest.fixture
def shipped_ccd(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Use the snapshot shipped with bri, whatever ``$BRI_CCD`` says."""
    monkeypatch.delenv(ccd.CCD_ENV, raising=False)
    ccd.set_ccd_path(None)
    yield
    ccd.set_ccd_path(None)


def _sample(tmp_path: Path, replace: tuple[str, str] | None = None) -> Path:
    """A copy of the sample CCD, with one text replacement if given."""
    text = (test_data_directory / "ccd_sample.cif").read_text(encoding="utf-8")
    if replace is not None:
        assert replace[0] in text
        text = text.replace(*replace)
    path = tmp_path / "components.cif"
    path.write_text(text, encoding="utf-8")
    return path


# -- Building ------------------------------------------------------------------


@pytest.mark.parametrize("compressed", [False, True])
def test_build_keeps_every_component(tmp_path: Path, compressed: bool) -> None:
    source = _sample(tmp_path)
    if compressed:
        gz = tmp_path / "components.cif.gz"
        gz.write_bytes(gzip.compress(source.read_bytes()))
        source = gz
    output = tmp_path / "ccd.npz"

    info = ccd.build_ccd(output, source)

    assert info["format"] == 1
    assert info["source"] == str(source)
    assert info["components"] == len(GROUND_TRUTH["components"])
    assert info["bonds"] == GROUND_TRUTH["n_bonds"]
    assert info["newest_component"] == GROUND_TRUTH["newest_component"]
    with np.load(output, allow_pickle=False) as npz:
        assert np.char.decode(npz["comp_id"]).tolist() == GROUND_TRUTH["components"]
        assert npz["aromatic"].tolist() == GROUND_TRUTH["aromatic"]
        assert json.loads(str(npz["info"])) == info
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        {source.name, "components.cif", "ccd.npz"}
    )  # no partial file or download left behind


def test_download_is_streamed_and_dated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The source is streamed to a temporary file; its date comes from the server."""
    body = gzip.compress(_sample(tmp_path).read_bytes())
    requests_made = []

    def fake_get(url: str, **kwargs: Any) -> requests.Response:
        requests_made.append((url, kwargs))
        response = requests.Response()
        response.status_code = 200
        response.url = url
        response.raw = io.BytesIO(body)
        response.headers["Content-Length"] = str(len(body))
        response.headers["Last-Modified"] = GROUND_TRUTH["last_modified"]
        return response

    monkeypatch.setattr(requests, "get", fake_get)
    info = ccd.build_ccd(tmp_path / "ccd.npz", ccd.CCD_URL)

    assert requests_made == [(ccd.CCD_URL, {"stream": True, "timeout": 30.0})]
    assert info["source"] == ccd.CCD_URL
    assert info["source_modified"] == GROUND_TRUTH["source_modified"]
    assert info["components"] == len(GROUND_TRUTH["components"])


@pytest.mark.parametrize(
    "replace,message",
    [
        (
            (
                "chem_comp.id                                    OLD",
                "chem_comp.id      AAA",
            ),
            "listed twice",
        ),
        (
            ("_chem_comp.id                                    BNZ\n", ""),
            "has no chem_comp.id",
        ),
        (('_chem_comp.name                                  "ZINC ION"\n', ""), None),
    ],
)
def test_build_checks_the_components(
    tmp_path: Path, replace: tuple[str, str], message: str | None
) -> None:
    """IDs must be present and unique; another missing item is kept as "?"."""
    source = _sample(tmp_path, replace)
    if message is None:
        info = ccd.build_ccd(tmp_path / "ccd.npz", source)
        assert info["components"] == len(GROUND_TRUTH["components"])
    else:
        with pytest.raises(ValueError, match=message):
            ccd.build_ccd(tmp_path / "ccd.npz", source)


def test_build_needs_components(tmp_path: Path) -> None:
    empty = tmp_path / "empty.cif"
    empty.write_text("")
    with pytest.raises(ValueError, match="holds no component"):
        ccd.build_ccd(tmp_path / "ccd.npz", empty)

    no_chem_comp = tmp_path / "no_chem_comp.cif"
    no_chem_comp.write_text("data_X\n#\n_entry.id X\n#\n")
    with pytest.raises(ValueError, match="has no chem_comp"):
        ccd.build_ccd(tmp_path / "ccd.npz", no_chem_comp)


# -- Reading -------------------------------------------------------------------


def test_bonds_keep_ccd_order(sample_ccd: Path) -> None:
    for name, bonds in GROUND_TRUTH["bonds"].items():
        assert ccd.residue_bonds(name) == bonds
    assert ccd.residue_bonds("UNKNOWN") is None
    assert all(
        type(value) is str for bond in ccd.residue_bonds("AAA") or () for value in bond
    )


def test_aromatic_bonds_follow_the_flag(sample_ccd: Path) -> None:
    """The bonds flagged aromatic, as atom pairs among the component's bonds."""
    for name, pairs in GROUND_TRUTH["aromatic_bonds"].items():
        assert ccd.aromatic_bonds(name) == pairs
        bonds = [bond[:2] for bond in ccd.residue_bonds(name) or ()]
        assert all(pair in bonds for pair in pairs)
    assert ccd.aromatic_bonds("UNKNOWN") is None
    assert all(
        type(atom) is str for pair in ccd.aromatic_bonds("BNZ") or () for atom in pair
    )


def test_residue_classes_follow_chem_comp_type(sample_ccd: Path) -> None:
    assert ccd.amino_acid_names() == GROUND_TRUTH["amino_acids"]
    assert ccd.nucleotide_names() == GROUND_TRUTH["nucleotides"]


def test_ccd_info_names_the_file(sample_ccd: Path) -> None:
    info = ccd.ccd_info()
    assert info["path"] == str(sample_ccd)
    assert info["components"] == len(GROUND_TRUTH["components"])


def test_the_file_bri_uses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_ccd: Path
) -> None:
    """set_ccd_path() comes first, then $BRI_CCD, then the shipped snapshot."""
    assert ccd.ccd_path() == sample_ccd
    ccd.set_ccd_path(None)
    monkeypatch.delenv(ccd.CCD_ENV, raising=False)
    assert ccd.ccd_path().parts[-3:] == ("bri", "data", "ccd.npz")
    monkeypatch.setenv(ccd.CCD_ENV, str(tmp_path / "elsewhere.npz"))
    assert ccd.ccd_path() == tmp_path / "elsewhere.npz"


def test_switching_files_forgets_earlier_lookups(
    tmp_path: Path, sample_ccd: Path
) -> None:
    assert ccd.residue_bonds("AAA") == GROUND_TRUTH["bonds"]["AAA"]
    assert ccd.aromatic_bonds("AAA") == GROUND_TRUTH["aromatic_bonds"]["AAA"]
    other = tmp_path / "other"
    other.mkdir()
    source = _sample(other, ("AAA C  O  DOUB N", "AAA C  O  SING Y"))
    ccd.build_ccd(other / "ccd.npz", source)

    ccd.set_ccd_path(other / "ccd.npz")

    assert (ccd.residue_bonds("AAA") or ())[-1] == ("C", "O", "SING")
    assert ccd.aromatic_bonds("AAA") == (("C", "O"),)


def test_missing_and_foreign_files_are_explained(tmp_path: Path) -> None:
    try:
        ccd.set_ccd_path(tmp_path / "missing.npz")
        with pytest.raises(FileNotFoundError, match="bri fetch ccd"):
            ccd.residue_bonds("ALA")

        foreign = tmp_path / "foreign.npz"
        np.savez(foreign, info=np.array(json.dumps({"format": 99})))
        ccd.set_ccd_path(foreign)
        with pytest.raises(ValueError, match="format 99"):
            ccd.residue_bonds("ALA")
    finally:
        ccd.set_ccd_path(None)


def test_export_csv_is_readable(tmp_path: Path, sample_ccd: Path) -> None:
    components_csv, bonds_csv = ccd.export_csv(tmp_path / "csv")

    components = pd.read_csv(components_csv, keep_default_na=False)
    bonds = pd.read_csv(bonds_csv, keep_default_na=False)
    assert components["id"].tolist() == GROUND_TRUTH["components"]
    assert components["name"].tolist() == GROUND_TRUTH["names"]
    assert components["bonds"].sum() == len(bonds) == GROUND_TRUTH["n_bonds"]
    for name, expected in GROUND_TRUTH["bonds"].items():
        rows = bonds.loc[bonds["comp_id"] == name, ["atom_id_1", "atom_id_2"]]
        assert [tuple(r) for r in rows.to_numpy()] == [b[:2] for b in expected]
    assert (bonds["aromatic"] == "Y").tolist() == GROUND_TRUTH["aromatic"]


# -- The shipped snapshot ------------------------------------------------------


def test_shipped_snapshot(shipped_ccd: None) -> None:
    """The standard residues keep their bonds; modified ones such as MSE have them."""
    info = ccd.ccd_info()
    assert info["source"] == ccd.CCD_URL
    assert info["components"] >= GROUND_TRUTH["min_components"]

    bonds = [ccd.residue_bonds(name) for name in GROUND_TRUTH["standard_residues"]]
    digest = hashlib.sha256(repr(bonds).encode()).hexdigest()[:16]
    assert (sum(map(len, bonds)), digest) == GROUND_TRUTH["standard_bonds"]
    assert len(bonds[-1] or ()) == GROUND_TRUTH["mse_bonds"]
    aromatic = {
        name: len(ccd.aromatic_bonds(name) or ())
        for name in GROUND_TRUTH["aromatic_bond_counts"]
    }
    assert aromatic == GROUND_TRUTH["aromatic_bond_counts"]


@pytest.mark.network
def test_wwpdb_ccd_is_reachable() -> None:
    response = requests.head(ccd.CCD_URL, timeout=30, allow_redirects=True)
    assert response.status_code == 200
