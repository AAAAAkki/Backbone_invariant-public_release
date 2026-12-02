# -*- coding = utf-8 -*-
# @File: workflow_test.PY

"""Tests for :mod:`bri.workflow`, on local files only."""

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from biotite.structure.io.pdb import PDBFile

from bri.invariant import BRI_COLUMNS_FULL, INVARIANT_META_COLUMNS, LAI_COLUMNS
from bri.structure import ProteinEntry
from bri.invariant_compare import group_invariant_compare
from bri.workflow import (
    DUPLICATE_COLUMNS,
    FAILURE_COLUMNS,
    InvariantWriter,
    _line_alpha,
    _split_reference,
    chain_labels,
    compute_invariants,
    invariant_columns,
    iter_invariants,
    compute_distance_matrix,
    compute_invariant_stats,
    distance_table_to_matrix,
    failures_path,
    find_duplicates,
    iter_duplicates,
    list_structure_files,
    read_invariants,
    resolve_reference,
    save_invariants,
)

test_data_directory = Path(__file__).parent / "test_data"

GROUND_TRUTH: dict[str, Any] = {
    # 2OLO chain A (residues 2-394) without residues 50-52: 390 rows, and
    # residue 53 starts a new local frame.
    "gap": {"removed": (50, 52), "rows": 390, "first_after": 53},
    # Rows of the 1HHO invariant (chains A and B) and of its chain A.
    "1hho_rows": 287,
    "1hho_a_rows": 141,
    # save_invariants of a folder with 1hho.cif, a copy and a broken file:
    # the files written (one per chain).
    "dir_files": ["1HHO-1-A.csv", "1HHO-1-B.csv", "COPY-1-A.csv", "COPY-1-B.csv"],
    # An InvariantWriter given the chains of 1HHO twice: the files written.
    "writer_files": [
        "1HHO-1-A.csv",
        "1HHO-1-B.csv",
        "1HHO_2-1-A.csv",
        "1HHO_2-1-B.csv",
    ],
    # Outputs and where their failures are listed.
    "failures_paths": {
        "out": "out/failed_entries.csv",
        "out/bri.csv": "out/bri_failed_entries.csv",
        "bri.PARQUET": "bri_failed_entries.csv",
    },
    # BRI of 2K4P models 1-3: three chains A of 65 residues, and the labels
    # of their rows and columns in distance matrices.
    "nmr_models": [1, 2, 3],
    "nmr_labels": ["2K4P-1-A", "2K4P-2-A", "2K4P-3-A"],
    "nmr_matrices": [
        "distance_matrix_BRI_chebyshev_len65.csv",
        "distance_matrix_BRI_rms_len65.csv",
    ],
    # Reference strings and (source, model_id, chain_id) read from them.
    "references": {
        "1hho-1-A": ("1hho", 1, "A"),
        "1hho-2": ("1hho", 2, None),
        "1abc-1-1": ("1abc", 1, "1"),  # chain "1"
        "AF-D3ZLC3-F1-1-A": ("AF-D3ZLC3-F1", 1, "A"),
        "AF-D3ZLC3-F1": ("AF-D3ZLC3-F1", None, None),
        "AF-D3ZLC3-F1-model_v6": ("AF-D3ZLC3-F1-model_v6", None, None),
        "6xpf": ("6xpf", None, None),
    },
    # Opacity of the gray lines for 1, 20 and 1000 chains.
    "line_alpha": {1: 0.8, 20: 0.15, 1000: 0.03},
    # compute_invariants of 2K4P (residues 22-86) and 1HHO records: (model,
    # chain) -> rows and first residue. Model 3 is the slice of 20 residues
    # from residue 30.
    "records_rows": {(2, "A"): (65, 22), (3, "A"): (20, 30), (1, "A"): (141, 1)},
    # Duplicate search: the pairs of 2K4P models 1-3 (65 residues each), and
    # the chain lengths of 1HHO and a copy of it (one exact pair each).
    "nmr_pairs": [(1, 2), (1, 3), (2, 3)],
    "copy_lengths": [141, 146],
    # compute_invariants of 1hho.cif and of its chain A again: the second
    # chain A gets its own pdb_id.
    "repeated_chains": {"1HHO-1-A": 141, "1HHO-1-B": 146, "1HHO_2-1-A": 141},
    # list_structure_files: files in a folder, and the ones it returns.
    "folder": ["b.pdb", "a.cif", "c.CIF", "d.bcif", "e.ent", "notes.txt", "f.cif.gz"],
    "structure_files": ["a.cif", "b.pdb", "c.CIF", "d.bcif", "e.ent"],
}


@pytest.fixture(scope="module")
def nmr_models() -> pd.DataFrame:
    """BRI of 2K4P models 1-3 (chain A), with a ``pdb_id`` column."""
    entry = ProteinEntry.load(test_data_directory / "2k4p.pdb")
    return entry.get_entry_invariant("bri", model_id=GROUND_TRUTH["nmr_models"])


def _write_without_residues(source: Path, target: Path, first: int, last: int) -> Path:
    """Write model 1 of a PDB-format file without residues *first* to *last*."""
    atoms = PDBFile.read(source).get_structure(model=1)
    kept = atoms[(atoms.res_id < first) | (atoms.res_id > last)]
    pdb_file = PDBFile()
    pdb_file.set_structure(kept)
    pdb_file.write(target)
    return target


# -- Invariants of structure files -------------------------------------------------


def test_save_invariants_starts_a_new_frame_after_a_gap(tmp_path: Path) -> None:
    """A chain break starts a new frame instead of bridging the gap."""
    expected = GROUND_TRUTH["gap"]
    structure = _write_without_residues(
        test_data_directory / "2OLO.pdb", tmp_path / "gap.pdb", *expected["removed"]
    )

    failures = save_invariants([structure], tmp_path / "out", "all")

    assert failures.empty and list(failures.columns) == FAILURE_COLUMNS
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["GAP-1-A.csv"]
    table = pd.read_csv(tmp_path / "out" / "GAP-1-A.csv")
    assert list(table.columns) == invariant_columns("all", source=True)
    assert len(table) == expected["rows"]
    assert (table["chain_length"] == expected["rows"]).all()
    # In a new frame, N lies on the x-axis.
    first_after = table["residue_id"] == expected["first_after"]
    after_gap = table.loc[first_after, ["y(N)", "z(N)"]].to_numpy(float)
    assert np.abs(after_gap).max() == 0
    # The values are those of ProteinEntry.get_entry_invariant.
    invariant = ProteinEntry.load(structure).get_entry_invariant("all")
    values = BRI_COLUMNS_FULL + LAI_COLUMNS
    assert np.allclose(
        table[values].to_numpy(float),
        invariant[values].to_numpy(float),
        equal_nan=True,
    )


def test_save_invariants_skips_files_without_polypeptides(tmp_path: Path) -> None:
    """A file without polypeptide chains gets no (empty) table."""
    # PyMOL-written: one chain "." without entity metadata.
    structure = test_data_directory / "1ilz_extract.cif"

    failures = save_invariants([structure], tmp_path / "out")

    assert failures.empty
    assert list((tmp_path / "out").iterdir()) == []


def test_save_invariants_lists_the_files_that_fail(tmp_path: Path) -> None:
    """Unreadable files are listed and skipped; the others are written."""
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    _ = shutil.copy(test_data_directory / "1hho.cif", input_dir / "1hho.cif")
    _ = shutil.copy(test_data_directory / "1hho.cif", input_dir / "COPY.CIF")
    _ = shutil.copy(test_data_directory / "1ilz_extract.cif", input_dir)
    _ = (input_dir / "broken.cif").write_text("not a CIF file\n")
    output_dir = tmp_path / "out"  # created by the function

    failures = save_invariants(list_structure_files(input_dir), output_dir, "all")

    assert sorted(p.name for p in output_dir.iterdir()) == GROUND_TRUTH["dir_files"]
    assert list(failures["source"]) == [str(input_dir / "broken.cif")]


def test_invariant_writer_keeps_repeated_chains_apart(tmp_path: Path) -> None:
    """A chain written twice in one run gets the pdb_id 1HHO_2 the second time."""
    result = next(iter_invariants([str(test_data_directory / "1hho.cif")]))

    with InvariantWriter(tmp_path / "out") as writer:
        writer.write(result)
        writer.write(result)

    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == GROUND_TRUTH["writer_files"]
    assert writer.files == 4 and writer.chains == 4
    renamed = pd.read_csv(tmp_path / "out" / "1HHO_2-1-A.csv")
    assert set(renamed["pdb_id"]) == {"1HHO_2"}
    assert set(result.tables[0]["pdb_id"]) == {"1HHO"}  # the caller's table


@pytest.mark.parametrize("output", list(GROUND_TRUTH["failures_paths"]))
def test_failures_path(output: str) -> None:
    assert failures_path(output) == Path(GROUND_TRUTH["failures_paths"][output])


def test_list_structure_files(tmp_path: Path) -> None:
    for name in GROUND_TRUTH["folder"]:
        _ = (tmp_path / name).write_text("")
    (tmp_path / "sub.cif").mkdir()  # a folder, not a file

    files = list_structure_files(tmp_path)

    assert [f.name for f in files] == GROUND_TRUTH["structure_files"]


# -- Reading invariant tables back ----------------------------------------------------


def test_read_invariants_reads_only_invariant_tables(tmp_path: Path) -> None:
    """Matrices, projections and empty files sharing the folder are skipped."""
    entry = ProteinEntry.load(test_data_directory / "1hho.cif")
    entry.get_entry_invariant("all").to_csv(tmp_path / "1hho_inv.csv", index=False)
    # A table without pdb_id and chain_length, for a chain named "NA".
    chain = entry["A"].get_invariant().drop(columns="chain_length")
    chain.assign(chain_id="NA").to_csv(tmp_path / "chain_na.csv", index=False)
    pd.DataFrame([[0.0]], index=["1HHO"], columns=["1HHO"]).to_csv(
        tmp_path / "distance_matrix_BRI_rms_len141.csv"
    )
    pd.DataFrame({"pdb_id": ["1HHO"], "x(N)_mean": [0.5]}).to_csv(
        tmp_path / "out_BRI_proj.csv", index=False
    )
    _ = (tmp_path / "empty.csv").write_text("")

    data = read_invariants(tmp_path)

    assert len(data) == GROUND_TRUTH["1hho_rows"] + GROUND_TRUTH["1hho_a_rows"]
    added = data[data["pdb_id"] == "chain_na"]
    assert (added["chain_id"] == "NA").all()
    assert (added["chain_length"] == GROUND_TRUTH["1hho_a_rows"]).all()


def test_read_invariants_without_invariant_tables_raises(tmp_path: Path) -> None:
    _ = (tmp_path / "empty.csv").write_text("")

    with pytest.raises(ValueError, match="No invariant tables"):
        _ = read_invariants(tmp_path)


def test_read_invariants_keeps_the_chains_of_two_tables_apart(
    tmp_path: Path, nmr_models: pd.DataFrame
) -> None:
    """Two tables with the same chains, e.g. two copies of a PDB file."""
    nmr_models.to_csv(tmp_path / "a_inv.csv", index=False)
    nmr_models.to_csv(tmp_path / "b_inv.csv", index=False)

    data = read_invariants(tmp_path)

    renamed = [label.replace("2K4P", "b_inv") for label in GROUND_TRUTH["nmr_labels"]]
    assert sorted(set(chain_labels(data))) == GROUND_TRUTH["nmr_labels"] + renamed


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_read_invariants_reads_a_table_file(
    tmp_path: Path, nmr_models: pd.DataFrame, suffix: str
) -> None:
    """One file, as ``bri inv`` writes it; without pdb_id, the file name."""
    if suffix == ".parquet":
        _ = pytest.importorskip("pyarrow")
        nmr_models.drop(columns="pdb_id").to_parquet(tmp_path / f"nmr{suffix}")
    else:
        nmr_models.drop(columns="pdb_id").to_csv(tmp_path / f"nmr{suffix}", index=False)

    data = read_invariants(tmp_path / f"nmr{suffix}")

    labels = [label.replace("2K4P", "nmr") for label in GROUND_TRUTH["nmr_labels"]]
    assert sorted(set(chain_labels(data))) == labels
    assert len(data) == len(nmr_models)


@pytest.mark.parametrize(
    "name,error",
    [("missing.csv", FileNotFoundError), ("1hho.cif", ValueError)],
)
def test_read_invariants_refuses_other_paths(
    tmp_path: Path, name: str, error: type[Exception]
) -> None:
    _ = shutil.copy(test_data_directory / "1hho.cif", tmp_path / "1hho.cif")

    with pytest.raises(error):
        _ = read_invariants(tmp_path / name)


# -- Matrices and statistics, per chain ----------------------------------------------


def test_compute_distance_matrix_has_a_row_per_chain(nmr_models: pd.DataFrame) -> None:
    """NMR models of one entry are separate rows, not one ``pdb_id``."""
    pairs = group_invariant_compare(nmr_models.copy())

    matrices = compute_distance_matrix(nmr_models)

    assert sorted(matrices) == GROUND_TRUTH["nmr_matrices"]
    for matrix in matrices.values():
        assert list(matrix.index) == GROUND_TRUTH["nmr_labels"]
        assert list(matrix.columns) == GROUND_TRUTH["nmr_labels"]
        values = matrix.to_numpy()
        assert np.array_equal(values, values.T)
        assert (np.diag(values) == 0).all()
    chebyshev = matrices[GROUND_TRUTH["nmr_matrices"][0]]
    for first, second, distance in zip(
        chain_labels(pairs, "1"), chain_labels(pairs, "2"), pairs["distance"]
    ):
        assert chebyshev.loc[first, second] == distance


def test_distance_table_to_matrix_with_id_columns() -> None:
    table = pd.DataFrame({"a": ["x", "x"], "b": ["y", "z"], "distance": [1.0, 2.0]})

    matrix = distance_table_to_matrix(table, "a", "b")

    assert list(matrix.index) == ["x", "y", "z"]
    assert matrix.loc["y", "x"] == 1.0
    assert matrix.loc["z", "x"] == 2.0
    assert np.isnan(matrix.loc["y", "z"])  # not in the table
    with pytest.raises(ValueError, match="both"):
        _ = distance_table_to_matrix(table, "a")


def test_compute_invariant_stats_has_a_row_per_chain(nmr_models: pd.DataFrame) -> None:
    stats = compute_invariant_stats(nmr_models, ["x(N)"])

    assert list(stats.columns) == [
        "pdb_id",
        "model_id",
        "chain_id",
        "x(N)_mean",
        "x(N)_std",
    ]
    assert list(stats["model_id"]) == GROUND_TRUTH["nmr_models"]


# -- The reference of comparison plots ------------------------------------------------


@pytest.mark.parametrize("reference", list(GROUND_TRUTH["references"]))
def test_split_reference(reference: str) -> None:
    assert _split_reference(reference) == GROUND_TRUTH["references"][reference]


def test_resolve_reference_reads_a_file_whose_name_has_dashes(tmp_path: Path) -> None:
    """A file name is never split; a model and chain may follow it."""
    path = tmp_path / "my-ref-2.cif"
    _ = shutil.copy(test_data_directory / "1hho.cif", path)

    first = resolve_reference(path)
    named = resolve_reference(f"{path}-1-B")
    chosen = resolve_reference(str(path), chain_id="B")

    assert first is not None and (first.model_id, first.chain_id) == (1, "A")
    assert named is not None and named.chain_id == "B"
    assert chosen is not None and chosen.chain_id == "B"
    with pytest.raises(ValueError, match="1-A, 1-B"):
        _ = resolve_reference(path, chain_id="Z")


def test_resolve_reference_picks_the_model() -> None:
    path = test_data_directory / "2k4p.pdb"

    chain = resolve_reference(f"{path}-3")

    assert chain is not None and (chain.model_id, chain.chain_id) == (3, "A")
    assert resolve_reference(None) is None


@pytest.mark.parametrize("n_lines", list(GROUND_TRUTH["line_alpha"]))
def test_line_alpha(n_lines: int) -> None:
    assert _line_alpha(n_lines) == pytest.approx(GROUND_TRUTH["line_alpha"][n_lines])


# -- Invariants of entries and chains ------------------------------------------------


def test_compute_invariants_selects_models_chains_and_slices() -> None:
    """Records choose the model and chain, and a slice keeps its length."""
    nmr = str(test_data_directory / "2k4p.pdb")
    hho = str(test_data_directory / "1hho.cif")
    records = [
        {"source": nmr, "model_id": 2, "chain_id": "A"},
        {"pdb_id": nmr, "model_id": 3.0, "start_residue": 30, "chain_length": 20},
        {
            "source": hho,
            "model_id": 1,
            "chain_id": "A",
            "start_residue": 1,
            "chain_length": 141,
        },
    ]

    invariants, failures = compute_invariants(records)

    assert failures.empty and list(failures.columns) == FAILURE_COLUMNS
    assert list(invariants.columns) == invariant_columns("bri", source=True)
    found = {
        key: (len(rows), rows["residue_id"].iloc[0])
        for key, rows in invariants.groupby(["model_id", "chain_id"], sort=False)
    }
    assert found == GROUND_TRUTH["records_rows"]


def test_compute_invariants_keeps_repeated_chains_apart() -> None:
    """A chain listed twice gets the pdb_id 1HHO_2 the second time."""
    hho = str(test_data_directory / "1hho.cif")

    invariants, _ = compute_invariants([hho, {"source": hho, "chain_id": "A"}])

    assert (
        chain_labels(invariants).value_counts().to_dict()
        == GROUND_TRUTH["repeated_chains"]
    )


def test_iter_invariants_loads_each_source_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[str] = []
    load = ProteinEntry.load.__func__

    def counted(cls: type[ProteinEntry], source: str, **options: bool) -> ProteinEntry:
        loads.append(source)
        return load(cls, source, **options)

    monkeypatch.setattr(ProteinEntry, "load", classmethod(counted))
    nmr = str(test_data_directory / "2k4p.pdb")
    records = [{"source": nmr, "model_id": m} for m in (1, 2, 3)] + [nmr]

    results = list(iter_invariants(records))

    assert loads == [nmr]
    assert len(results) == 1
    assert len(results[0].tables) == 3 + 20  # three models, then all 20


def test_iter_invariants_lists_what_fails(tmp_path: Path) -> None:
    """A missing file, a missing chain and an empty slice; others are kept."""
    hho = str(test_data_directory / "1hho.cif")
    records = [
        str(tmp_path / "missing.cif"),
        {"source": hho, "chain_id": "Z"},
        {"source": hho, "chain_id": "A", "start_residue": 500},
        {"source": hho, "chain_id": "B"},
        str(test_data_directory / "1ilz_extract.cif"),  # no polypeptide
    ]

    results = list(iter_invariants(records))

    failures = [f for result in results for f in result.failures]
    assert [(f["source"], f.get("chain_id")) for f in failures] == [
        (records[0], None),
        (hho, "Z"),
        (hho, "A"),
    ]
    assert [len(result.tables) for result in results] == [0, 1, 0]


def test_invariant_columns_without_source() -> None:
    """IDs are the pdb_id, so tables of IDs get no source column."""
    assert invariant_columns("lai") == ["pdb_id", *INVARIANT_META_COLUMNS, *LAI_COLUMNS]
    with pytest.raises(ValueError, match="Unknown invariant type"):
        _ = invariant_columns("btp")  # pyright: ignore[reportArgumentType]


# -- Duplicate search --------------------------------------------------------------


def test_find_duplicates_compares_every_pair_of_equal_length(
    nmr_models: pd.DataFrame,
) -> None:
    pairs = find_duplicates(nmr_models)

    assert list(pairs.columns) == DUPLICATE_COLUMNS
    assert (
        sorted(zip(pairs["model_id1"], pairs["model_id2"])) == GROUND_TRUTH["nmr_pairs"]
    )
    assert (pairs["seq_diff"] == 0).all()
    assert (pairs["chain_length"] == 65).all()
    expected = group_invariant_compare(nmr_models.copy())
    assert sorted(pairs["distance"]) == sorted(expected["distance"])


def test_find_duplicates_without_pairs(nmr_models: pd.DataFrame) -> None:
    pairs = find_duplicates(nmr_models.loc[nmr_models["model_id"] == 1, :])

    assert pairs.empty and list(pairs.columns) == DUPLICATE_COLUMNS


def test_iter_duplicates_compares_one_length_at_a_time(tmp_path: Path) -> None:
    """Exact copies pair up per length; failures are listed; temp files go."""
    _ = shutil.copy(test_data_directory / "1hho.cif", tmp_path / "copy.cif")
    records = [
        str(test_data_directory / "1hho.cif"),
        str(tmp_path / "copy.cif"),
        str(tmp_path / "missing.cif"),
    ]
    failures: list[dict[str, object]] = []

    tables = list(iter_duplicates(records, failures=failures, temp_dir=tmp_path))

    assert [int(t["chain_length"].iloc[0]) for t in tables] == GROUND_TRUTH[
        "copy_lengths"
    ]
    for pairs in tables:
        assert len(pairs) == 1
        assert pairs["distance"].iloc[0] == 0 and pairs["seq_diff"].iloc[0] == 0
    assert [f["source"] for f in failures] == [records[2]]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["copy.cif"]
