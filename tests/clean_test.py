# -*- coding = utf-8 -*-
# @File: clean_test.PY

"""Tests for :mod:`bri.filter` — structure validation and cleaning."""

from pathlib import Path
from typing import Any, Callable

import pandas as pd
import pytest

from bri import ProteinChain, ProteinEntry
from bri.filter import (
    DIRTY_COLS,
    ENTRY_CLEAN_COL,
    clash_check,
    disorder_check,
    entry_clash_check,
    entry_disorder_check,
    entry_gap_check,
    entry_integrated_cleaning,
    entry_residue_angel_check,
    entry_residue_completeness_check,
    entry_residue_continuity_check,
    entry_standard_residue_check,
    field_check,
    gap_check,
    integrated_chainwise_filter,
    main_chain_check,
    residue_angle_check,
    residue_completeness_check,
    residue_continuity_check,
    residue_count,
    sort_dirty_residues,
    standard_residue_check,
)
from bri.structure import on_entry

test_data_directory = Path(__file__).parent / "test_data"

# Expected values for the reference test structures. Update this table when
# the test data or the expected function results change.
GROUND_TRUTH: dict[str, Any] = {
    # 1HHO extract (tests/test_data/1hho.cif), a fully clean entry.
    "1hho": {
        "n_chains": 2,
        "chain_ids": ["A", "B"],
        "chain_lengths": [141, 146],
        "backbone_atoms": {"A": 423, "B": 438},
        # entry_integrated_cleaning summary of the clean chains.
        "cleaning": {
            "start_residues": [1, 1],
            "auth_seq_id_start": [1, 1],
            "auth_seq_id_end": [141, 146],
            "seq_lengths": [141, 146],
        },
    },
    # Plausible range (degrees) of the N–Cα–C bond angle in real structures.
    "angel_bounds": (95.0, 125.0),
    # 2OLO (tests/test_data/2OLO.pdb), read as a PDB-format file: chain A is
    # clean from residue 2 to 394.
    "2olo_cleaning": {"chain_ids": ["A"], "start_residues": [2], "lengths": [393]},
}


@pytest.fixture(scope="module")
def entry() -> ProteinEntry:
    return ProteinEntry.from_cif(str(test_data_directory / "1hho.cif"))


@pytest.fixture(scope="module")
def clean_chain(entry: ProteinEntry) -> ProteinChain:
    return entry["A"]


# -- Synthetic chain builders -------------------------------------------------
#
# A regular residue has its backbone N, CA, C spaced 1.5 Å apart along x, so a
# chain of consecutive residues has realistic peptide geometry by construction.


def make_atom_frame(
    residues_spec: list[tuple[int, str, dict[str, tuple[float, float, float]]]],
    model_id: int = 1,
    chain_id: str = "A",
) -> pd.DataFrame:
    """Build a legacy backbone DataFrame from (residue_id, label, {atom: xyz}) specs."""
    rows = []
    for residue_id, label, atoms in residues_spec:
        for atom_name, (x, y, z) in atoms.items():
            rows.append(
                {
                    "cate": "ATOM",
                    "residue_label": label,
                    "atom": atom_name,
                    "entity_id": 1,
                    "chain_id": chain_id,
                    "auth_chain_id": chain_id,
                    "residue_id": residue_id,
                    "auth_residue_id": residue_id,
                    "x": x,
                    "y": y,
                    "z": z,
                    "occupancy": "1.0",
                    "B_iso_or_equiv": 0.0,
                    "model_id": model_id,
                    "label_alt_id": ".",
                }
            )
    return pd.DataFrame(rows)


def regular_residue(
    residue_id: int, label: str = "ALA"
) -> tuple[int, str, dict[str, tuple[float, float, float]]]:
    return (
        residue_id,
        label,
        {"N": (0.0, 0.0, 0.0), "CA": (1.5, 0.0, 0.0), "C": (3.0, 0.0, 0.0)},
    )


# -- Per-check functions: clean input --------------------------------------------


@pytest.mark.parametrize(
    "check",
    [
        disorder_check,
        clash_check,
        gap_check,
        residue_continuity_check,
        residue_completeness_check,
        standard_residue_check,
    ],
)
def test_checks_pass_on_clean_chain(
    check: Callable[..., pd.DataFrame], clean_chain: ProteinChain
):
    assert check(clean_chain).empty


def test_entry_checks_pass_on_clean_entry(entry: ProteinEntry):
    for check in (
        entry_disorder_check,
        entry_clash_check,
        entry_gap_check,
        entry_residue_continuity_check,
        entry_residue_completeness_check,
        entry_standard_residue_check,
    ):
        assert check(entry).empty


# -- Per-check functions: flagged input ---------------------------------------------


def test_disorder_check_flags_partial_occupancy_and_altlocs():
    frame = make_atom_frame([regular_residue(1)])
    frame.loc[0, "occupancy"] = "0.5"  # partial occupancy on N
    alternate = frame.iloc[[1]].copy()  # second conformation of CA
    alternate["label_alt_id"] = "B"
    alternate["x"] = 9.9
    frame = pd.concat([frame, alternate], ignore_index=True)

    flagged = disorder_check(frame)
    assert set(flagged["atom"]) == {"N", "CA"}


def test_clash_check_flags_overlapping_atoms():
    # Residue 2 starts on top of residue 1's CA: CA(1)–N(2) distance is 0.
    frame = make_atom_frame(
        [
            regular_residue(1),
            (
                2,
                "GLY",
                {"N": (1.5, 0.0, 0.0), "CA": (3.0, 0.0, 0.0), "C": (4.5, 0.0, 0.0)},
            ),
        ]
    )
    flagged = clash_check(frame, 1.0)
    assert ("CA", "N+1") in set(zip(flagged["atom1"], flagged["atom2"]))
    assert (flagged["distance"] < 1.0).all()


def test_gap_check_flags_stretched_geometry():
    # Residue 2 is 30 Å away: every consecutive pair is far beyond bond length.
    frame = make_atom_frame(
        [
            regular_residue(1),
            (
                2,
                "GLY",
                {"N": (30.0, 0.0, 0.0), "CA": (31.5, 0.0, 0.0), "C": (33.0, 0.0, 0.0)},
            ),
        ]
    )
    flagged = gap_check(frame)
    assert ("N", "N+1") in set(zip(flagged["atom1"], flagged["atom2"]))
    assert (flagged["distance"] > 2.0).all()


def test_residue_continuity_check_reports_missing_residues():
    frame = make_atom_frame([regular_residue(1), regular_residue(3)])
    report = residue_continuity_check(frame)
    assert not report.empty
    assert report.iloc[0]["missed_residues"] == "2"
    assert report.iloc[0]["chain_length"] == 2


def test_residue_completeness_check_flags_missing_atom():
    frame = make_atom_frame(
        [
            regular_residue(1),
            (2, "GLY", {"N": (4.5, 0.0, 0.0), "C": (7.5, 0.0, 0.0)}),  # no CA
        ]
    )
    assert set(residue_completeness_check(frame)["residue_id"]) == {2}


def test_standard_residue_check_flags_modified_residues():
    frame = make_atom_frame([regular_residue(1, label="MSE")])
    assert set(standard_residue_check(frame)["residue_label"]) == {"MSE"}

    # One-letter labels pass once the expected label length is declared.
    frame = make_atom_frame([regular_residue(1, label="A")])
    assert standard_residue_check(frame, label_length=1).empty


def test_residue_angel_check_on_chain(clean_chain: ProteinChain):
    report = residue_angle_check(clean_chain)
    assert list(report.columns) == [
        "model_id",
        "chain_id",
        "min_angle_NAC",
        "max_angle_NAC",
    ]
    lower, upper = GROUND_TRUTH["angel_bounds"]
    assert (
        lower
        < report["min_angle_NAC"].iloc[0]
        < report["max_angle_NAC"].iloc[0]
        < upper
    )


def test_residue_angel_check_rejects_missing_atom(clean_chain: ProteinChain):
    with pytest.raises(KeyError):
        _ = residue_angle_check(clean_chain, origin="O")


def test_entry_residue_angel_check(entry: ProteinEntry):
    report = entry_residue_angel_check(entry)
    assert list(report["chain_id"]) == GROUND_TRUTH["1hho"]["chain_ids"]
    lower, upper = GROUND_TRUTH["angel_bounds"]
    assert report["min_angle_NAC"].between(lower, upper).all()
    assert (report["min_angle_NAC"] <= report["max_angle_NAC"]).all()


# -- Integrated cleaning pipeline -------------------------------------------------------


def test_integrated_chainwise_filter_clean_chain(clean_chain: ProteinChain):
    """A clean chain is returned fully tagged 'clean', from either input type."""
    for chain in (clean_chain, clean_chain.to_dataframe(backbone_only=True)):
        result = integrated_chainwise_filter(chain)
        assert (result["type"] == "clean").all()
        assert len(result) == GROUND_TRUTH["1hho"]["backbone_atoms"]["A"]


def test_integrated_chainwise_filter_flags_chain_break():
    # Residue 4 is missing: the whole chain is rejected as a chain break.
    frame = make_atom_frame([regular_residue(i) for i in (1, 2, 3, 5, 6)])
    result = integrated_chainwise_filter(frame)

    assert list(result["type"]) == ["chain-break"]
    assert list(result["residue_label"]) == ["A,A,A,A,A"]  # full one-letter sequence
    assert result["chain_length"].iloc[0] == 5  # residues kept out of 1..6
    # Per-chain output leaves pdb_id to on_entry().
    assert "pdb_id" not in result.columns


def test_integrated_chainwise_filter_removes_disordered_residues():
    # Residue 2 has partial occupancy; its removal leaves 1 and 3 disconnected.
    frame = make_atom_frame([regular_residue(i) for i in (1, 2, 3)])
    frame.loc[frame["residue_id"] == 2, "occupancy"] = "0.5"
    result = integrated_chainwise_filter(frame)

    types = result["type"].value_counts().to_dict()
    assert types == {"disordered": 1, "chain-break": 1}
    assert set(result.loc[result["type"] == "disordered", "residue_id"]) == {2}


def test_integrated_chainwise_filter_removes_clashing_residues():
    # Residue 2 starts on residue 1's CA; only residue 1 (the flagged row's
    # residue) is dropped, leaving residues 2 and 3 clean.
    frame = make_atom_frame(
        [
            regular_residue(1),
            (
                2,
                "GLY",
                {"N": (1.5, 0.0, 0.0), "CA": (3.0, 0.0, 0.0), "C": (4.5, 0.0, 0.0)},
            ),
            regular_residue(3),
        ]
    )
    result = integrated_chainwise_filter(frame)

    types = result["type"].value_counts().to_dict()
    assert types == {"clean": 6, "clash": 1}
    assert set(result.loc[result["type"] == "clash", "residue_id"]) == {1}
    assert set(result.loc[result["type"] == "clean", "residue_id"]) == {2, 3}


def test_integrated_chainwise_filter_entry_level_dirty_chain():
    """on_entry() stamps pdb_id onto the per-chain cleaning output."""
    frame = make_atom_frame([regular_residue(i) for i in (1, 2, 3, 5, 6)])
    chain = ProteinChain.from_dataframe(
        frame, pdb_id="1XXX", model_id=1, chain_id="A", polypeptide=True
    )
    entry = ProteinEntry(pdb_id="1XXX", chains=[chain])
    result = on_entry()(integrated_chainwise_filter)(entry)

    assert (result["type"] == "chain-break").all()
    assert (result["pdb_id"] == "1XXX").all()


def test_entry_integrated_cleaning_clean_entry():
    expected = GROUND_TRUTH["1hho"]
    clean_set, dirty_set, chain_number = entry_integrated_cleaning(
        str(test_data_directory / "1hho.cif")
    )
    assert chain_number == expected["n_chains"]
    assert dirty_set.empty
    assert list(clean_set.columns) == ENTRY_CLEAN_COL
    assert list(clean_set["chain_id"]) == expected["chain_ids"]
    assert list(clean_set["chain_length"]) == expected["chain_lengths"]
    cleaning = expected["cleaning"]
    assert list(clean_set["start_residue"]) == cleaning["start_residues"]
    assert list(clean_set["auth_seq_id_start"]) == cleaning["auth_seq_id_start"]
    assert list(clean_set["auth_seq_id_end"]) == cleaning["auth_seq_id_end"]
    assert clean_set["seq"].str.len().tolist() == cleaning["seq_lengths"]


def test_entry_integrated_cleaning_reads_pdb_files():
    """A PDB-format file is cleaned, not reported as a non-protein entry."""
    expected = GROUND_TRUTH["2olo_cleaning"]

    clean_set, dirty_set, chain_number = entry_integrated_cleaning(
        str(test_data_directory / "2OLO.pdb")
    )

    assert chain_number == len(expected["chain_ids"])
    assert dirty_set.empty
    assert list(clean_set["chain_id"]) == expected["chain_ids"]
    assert list(clean_set["start_residue"]) == expected["start_residues"]
    assert list(clean_set["chain_length"]) == expected["lengths"]


@pytest.mark.parametrize("filename", ["missing.cif", "missing.pdb"])
def test_field_check_raises_for_missing_files(tmp_path: Path, filename: str):
    """A file that cannot be read is an error, not a non-protein entry."""
    with pytest.raises(FileNotFoundError):
        _ = field_check(str(tmp_path / filename))


# -- Helpers ------------------------------------------------------------------------------


def test_residue_count(entry: ProteinEntry):
    counts = residue_count(entry)
    assert list(counts["chain_id"]) == GROUND_TRUTH["1hho"]["chain_ids"]
    assert list(counts["chain_length"]) == GROUND_TRUTH["1hho"]["chain_lengths"]


@pytest.mark.network
def test_field_check_returns_entry_for_protein():
    loaded = field_check("1HHO")
    assert isinstance(loaded, ProteinEntry)
    assert loaded.peptide is True


@pytest.mark.network
def test_field_check_rejects_non_protein():
    entry_id = "1BNA"  # DNA only
    assert field_check(entry_id) == {"pdb_id": entry_id, "type": "Non-protein"}


@pytest.mark.network
def test_field_check_raises_for_missing_entry():
    """An entry RCSB doesn't have is a download error, not a non-protein."""
    with pytest.raises(OSError):
        _ = field_check("0000")


@pytest.mark.parametrize(
    "file_dict, expected",
    [
        ({}, False),  # no entity_poly
        ({"entity_poly": {"type": "polypeptide(L)"}}, True),  # no modified residues
        (
            {"entity_poly": {"type": "polypeptide(L)"}, "pdbx_struct_mod_residue": [1]},
            False,
        ),
    ],
)
def test_main_chain_check(file_dict: dict[str, Any], expected: bool):
    assert main_chain_check(file_dict) is expected


def test_sort_dirty_residues_deduplicates_and_sorts():
    def dirty(
        residue_ids: list[int], label: str = "ALA", defect: str = "disordered"
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "pdb_id": "1XXX",
                "model_id": 1,
                "chain_id": "A",
                "residue_id": residue_ids,
                "residue_label": label,
                "type": defect,
                "chain_length": 5,
                "x": 0.0,
            }
        )

    merged = sort_dirty_residues([dirty([5, 3]), dirty([3, 4], "GLY", "incomplete")])
    assert list(merged.columns) == DIRTY_COLS + ["chain_length"]
    assert list(merged["residue_id"]) == [3, 4, 5]
    # Residue 3 keeps its first tag; dedup drops the second record.
    assert list(merged["type"]) == ["disordered", "incomplete", "disordered"]


def test_sort_dirty_residues_skips_missing_columns():
    """Per-chain frames without pdb_id are selected by the remaining columns."""

    def dirty(residue_ids: list[int]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "model_id": 1,
                "chain_id": "A",
                "residue_id": residue_ids,
                "residue_label": "ALA",
                "type": "clash",
            }
        )

    merged = sort_dirty_residues([dirty([2, 1])])
    assert list(merged.columns) == [c for c in DIRTY_COLS if c != "pdb_id"] + [
        "chain_length"
    ]
    assert list(merged["residue_id"]) == [1, 2]
    assert merged["chain_length"].isna().all()
