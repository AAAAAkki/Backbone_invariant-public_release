# -*- coding = utf-8 -*-
# @File: cli_test.PY

"""Tests for the ``bri`` command-line interface, on local files only."""

import io
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests
from click.testing import CliRunner, Result

from bri import entry_lists
from bri.cli import cli, load_input
from bri.filter import DIRTY_COLS, ENTRY_CLEAN_COL
from bri.structure import ccd
from bri.workflow import (
    DUPLICATE_COLUMNS,
    FAILURE_COLUMNS,
    FAILURES_FILE,
    chain_labels,
    invariant_columns,
)

test_data_directory = Path(__file__).parent / "test_data"

GROUND_TRUTH: dict[str, Any] = {
    "commands": [
        "clean",
        "compare",
        "duplicate",
        "fetch",
        "inv",
        "plot",
        "proj",
    ],
    # 1HHO (tests/test_data/1hho.cif): chains A and B, 141 + 146 residues, and
    # the files bri inv writes for it to a folder.
    "1hho_rows": {"1HHO-1-A": 141, "1HHO-1-B": 146},
    "1hho_files": ["1HHO-1-A.csv", "1HHO-1-B.csv", "failed_entries.csv"],
    # load_input: file name -> (content, the sources it lists). The forms
    # used in data_list/: comma lists, an RCSB search result saved as .txt,
    # cleaned-chain tables, and a list of IDs without a header.
    "inputs": {
        "ids.txt": ("1hho, 2k4p\n4hhb\n\n", ["1hho", "2k4p", "4hhb"]),
        "search.txt": (
            '{"result_set": [{"identifier": "AF_AFP98088F1", "score": 1.0},'
            + ' {"identifier": "MA_MAT3VR3931", "score": 1.0}]}',
            ["AF_AFP98088F1", "MA_MAT3VR3931"],
        ),
        "ids.json": ('["1hho", "2k4p"]', ["1hho", "2k4p"]),
        "records.json": ('[{"pdb_id": "1hho", "chain_id": "A"}]', ["1hho"]),
        "chains.csv": ("pdb_id,model_id,chain_id\n1E10,1,NA\n", ["1E10"]),
        "sources.csv": ("source,pdb_id\n/data/x.cif,X\n", ["/data/x.cif"]),
        "no_header.csv": ("6P6F,\n8QCP,\n", ["6P6F", "8QCP"]),
        # Lines starting with # are comments, e.g. the header of bri fetch.
        "commented.txt": (
            "# list: pdb\n# entries: 3\n1hho, 2k4p\n4hhb\n",
            ["1hho", "2k4p", "4hhb"],
        ),
    },
    # bri clean on 1hho.cif, a missing file and 2OLO.pdb: the clean chains.
    "clean_ids": ["1HHO", "1HHO", "2OLO"],
    # bri inv on those cleaned chains: rows per chain (whole chains).
    "inv_rows": {"1HHO-1-A": 141, "1HHO-1-B": 146, "2OLO-1-A": 393},
    # One CSV per chain for models 1-3 of 2K4P.
    "inv_chain_files": [
        "2K4P-1-A.csv",
        "2K4P-2-A.csv",
        "2K4P-3-A.csv",
        "failed_entries.csv",
    ],
    # Chains in the projection of 1hho.cif, a copy of it and a file without
    # polypeptides (1ilz_extract.cif, which gets no table). Chains A have 141
    # residues, chains B 146.
    "shared_folder_chains": ["1HHO-1-A", "1HHO-1-B", "1HHO_COPY-1-A", "1HHO_COPY-1-B"],
    # compare, proj and plot of a list of 1hho.cif, a copy and a missing
    # file: a file each writes.
    "listed_outputs": {
        "compare": "distance_matrix_BRI_chebyshev_len141.csv",
        "proj": "ids_LAI_proj.csv",
        "plot": "LAI_comparison.png",
    },
    # Chain A of a/1hho.cif and b/1hho.cif: one pdb_id, kept apart.
    "repeated_chains": ["1HHO-1-A", "1HHO_2-1-A"],
    # Fake RCSB answers for bri fetch pdb and csm, and the lists they give.
    "holdings": ["4HHB", "1HHO", "2K4P"],
    "pdb_ids": ["1HHO", "2K4P", "4HHB"],
    "search": {"total_count": 2, "result_set": ["MA_MAT3VR3931", "AF_AFP98088F1"]},
    "csm_ids": ["AF_AFP98088F1", "MA_MAT3VR3931"],
    # The components of tests/test_data/ccd_sample.cif, in ID order.
    "ccd_sample_components": ["AAA", "BNZ", "OLD", "ZN"],
}


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fresh working directory: every command writes ``logs/`` into it."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _invoke(*args: str) -> Result:
    """Run ``bri <args>``; exceptions propagate to the test."""
    return CliRunner().invoke(cli, list(args), catch_exceptions=False)


def _structure_folder(folder: Path, *filenames: str) -> Path:
    """Copy test structures into *folder* and return it."""
    folder.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        _ = shutil.copy(test_data_directory / filename, folder / filename)
    return folder


@pytest.mark.usefixtures("workdir")
def test_help_lists_every_command() -> None:
    result = _invoke("--help")

    assert result.exit_code == 0
    for command in GROUND_TRUTH["commands"]:
        assert f"  {command} " in result.output


def test_inv_writes_one_table_per_chain_to_a_folder(workdir: Path) -> None:
    """A folder of structure files, ``--invariant-type all``."""
    input_dir = _structure_folder(workdir / "in", "1hho.cif")
    output_dir = workdir / "out"

    result = _invoke(
        "inv", str(input_dir), str(output_dir), "--invariant-type", "all", "-n", "1"
    )

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in output_dir.iterdir()) == GROUND_TRUTH["1hho_files"]
    for label, rows in GROUND_TRUTH["1hho_rows"].items():
        table = pd.read_csv(output_dir / f"{label}.csv")
        assert len(table) == rows
        assert list(table.columns) == invariant_columns("all", source=True)


def test_inv_reads_a_single_structure_file(workdir: Path) -> None:
    """One file as INPUT_DATA, the BRI by default, a folder created on the way."""
    structure = _structure_folder(workdir / "in", "1hho.cif") / "1hho.cif"
    output_dir = workdir / "new" / "out"

    result = _invoke("inv", str(structure), str(output_dir), "-n", "1")

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in output_dir.iterdir()) == GROUND_TRUTH["1hho_files"]
    table = pd.read_csv(output_dir / "1HHO-1-A.csv")
    assert list(table.columns) == invariant_columns("bri", source=True)


def test_steps_can_share_one_folder(workdir: Path) -> None:
    """``inv``, ``compare`` and ``proj`` into one folder, twice (cli.rst)."""
    input_dir = _structure_folder(workdir / "in", "1hho.cif", "1ilz_extract.cif")
    _ = shutil.copy(input_dir / "1hho.cif", input_dir / "1hho_copy.cif")
    output_dir = workdir / "out"

    steps = [
        ("inv", input_dir, ["-n", "1", "--invariant-type", "all"]),
        ("compare", output_dir, ["--invariants"]),
        ("proj", output_dir, ["--invariants"]),
    ]
    for _ in range(2):
        for command, source, options in steps:
            result = _invoke(command, str(source), str(output_dir), *options)
            assert result.exit_code == 0, (command, result.output)

    projection = pd.read_csv(output_dir / "out_BRI_proj.csv")
    labels = [
        f"{p}-{m}-{c}"
        for p, m, c in projection[["pdb_id", "model_id", "chain_id"]].itertuples(
            index=False
        )
    ]
    assert labels == GROUND_TRUTH["shared_folder_chains"]
    matrix = pd.read_csv(output_dir / "distance_matrix_BRI_rms_len141.csv", index_col=0)
    assert list(matrix.index) == GROUND_TRUTH["shared_folder_chains"][::2]


def test_plot_takes_the_reference_chain_from_options(workdir: Path) -> None:
    """A reference file whose name has dashes, and its chain B."""
    input_dir = _structure_folder(workdir / "in", "1hho.cif")
    output_dir = workdir / "out"
    reference = workdir / "ref-1hho-2.cif"
    _ = shutil.copy(test_data_directory / "1hho.cif", reference)

    result = _invoke(
        "plot",
        str(input_dir),
        str(output_dir),
        "-s",
        str(reference),
        "--ref-chain",
        "B",
        "-n",
        "1",
    )

    assert result.exit_code == 0, result.output
    assert (output_dir / "BRI_comparison.png").is_file()
    assert (output_dir / "LAI_comparison.png").is_file()


def test_plot_reports_a_missing_reference_chain(workdir: Path) -> None:
    input_dir = _structure_folder(workdir / "in", "1hho.cif")

    result = _invoke(
        "plot",
        str(input_dir),
        "out",
        "-s",
        str(input_dir / "1hho.cif"),
        "--ref-chain",
        "Z",
    )

    assert result.exit_code == 1
    assert "No polypeptide chain Z" in result.output


# -- Reading inputs ------------------------------------------------------------------


@pytest.mark.parametrize("filename", list(GROUND_TRUTH["inputs"]))
def test_load_input_reads_every_form(tmp_path: Path, filename: str) -> None:
    content, sources = GROUND_TRUTH["inputs"][filename]
    path = tmp_path / filename
    _ = path.write_text(content)

    records = load_input(path)

    assert [r["source"] for r in records] == sources


def test_load_input_keeps_identifiers_as_text(tmp_path: Path) -> None:
    """Entry "1E10" is not a number, and chain "NA" is not a missing value."""
    content, _ = GROUND_TRUTH["inputs"]["chains.csv"]
    path = tmp_path / "chains.csv"
    _ = path.write_text(content)

    (record,) = load_input(path)

    assert (record["pdb_id"], record["model_id"], record["chain_id"]) == (
        "1E10",
        1,
        "NA",
    )


def test_load_input_slices_and_reads_folders(tmp_path: Path) -> None:
    content, sources = GROUND_TRUTH["inputs"]["ids.txt"]
    _ = (tmp_path / "ids.txt").write_text(content)
    folder = _structure_folder(tmp_path / "data.v2", "1hho.cif")  # a dot in the name
    _ = (folder / "notes.txt").write_text("not a structure")

    sliced = load_input(tmp_path / "ids.txt", start=1, count=1)
    listed = load_input(folder)

    assert [r["source"] for r in sliced] == sources[1:2]
    assert [r["source"] for r in listed] == [str(folder / "1hho.cif")]
    _ = (tmp_path / "ids.xyz").write_text("1hho")
    with pytest.raises(ValueError, match="Unsupported input"):
        _ = load_input(tmp_path / "ids.xyz")


# -- clean -----------------------------------------------------------------------------


def test_clean_lists_failed_entries_and_exits_with_1(workdir: Path) -> None:
    folder = _structure_folder(workdir / "data", "1hho.cif", "2OLO.pdb")
    missing = folder / "missing.cif"
    entries = [folder / "1hho.cif", missing, folder / "2OLO.pdb"]
    _ = (workdir / "ids.txt").write_text("\n".join(map(str, entries)))

    result = _invoke("clean", "ids.txt", "-o", "out", "-n", "1")

    assert result.exit_code == 1
    cleaned = pd.read_csv(workdir / "out" / "chains_cleaned.csv")
    assert list(cleaned["pdb_id"]) == GROUND_TRUTH["clean_ids"]
    failed = pd.read_csv(workdir / "out" / FAILURES_FILE)
    assert list(failed.columns) == FAILURE_COLUMNS
    assert list(failed["source"]) == [str(missing)]
    assert failed["error"].str.startswith("FileNotFoundError").all()


def test_clean_with_a_pool_keeps_the_input_order(workdir: Path) -> None:
    folder = _structure_folder(workdir / "data", "1hho.cif", "2OLO.pdb")
    entries = [folder / "2OLO.pdb", folder / "1hho.cif"]
    _ = (workdir / "ids.txt").write_text(",".join(map(str, entries)))

    result = _invoke("clean", "ids.txt", "-o", "out", "-n", "2")

    assert result.exit_code == 0, result.output
    cleaned = pd.read_csv(workdir / "out" / "chains_cleaned.csv")
    assert list(cleaned["pdb_id"]) == GROUND_TRUTH["clean_ids"][::-1]
    assert pd.read_csv(workdir / "out" / FAILURES_FILE).empty


def test_clean_without_results_writes_empty_tables(workdir: Path) -> None:
    _ = (workdir / "ids.txt").write_text(str(workdir / "missing.cif"))

    result = _invoke("clean", "ids.txt", "-o", "out", "-n", "1")

    assert result.exit_code == 1
    cleaned = pd.read_csv(workdir / "out" / "chains_cleaned.csv")
    filtered = pd.read_csv(workdir / "out" / "chains_filtered.csv")
    assert cleaned.empty and list(cleaned.columns) == [*ENTRY_CLEAN_COL, "source"]
    assert filtered.empty
    assert list(filtered.columns) == [*DIRTY_COLS, "chain_length", "source"]


def test_unsupported_input_is_a_usage_error(workdir: Path) -> None:
    _ = (workdir / "ids.xyz").write_text("1hho")

    result = _invoke("clean", "ids.xyz")

    assert result.exit_code == 2
    assert "Unsupported input" in result.output


def test_commands_remove_their_log_handlers(workdir: Path) -> None:
    """Each run logs to logs/eval_<time>.log; no handler is left behind."""
    package_logger = logging.getLogger("bri")
    handlers = list(package_logger.handlers)
    _ = (workdir / "ids.txt").write_text(str(workdir / "missing.cif"))

    _ = _invoke("clean", "ids.txt", "-o", "out", "-n", "1")

    assert package_logger.handlers == handlers
    assert len(list((workdir / "logs").glob("eval_*.log"))) == 1


# -- inv on lists -------------------------------------------------------------------------------


def _clean_chains(workdir: Path) -> Path:
    """``bri clean`` of local 1hho.cif and 2OLO.pdb; returns the chain table."""
    folder = _structure_folder(workdir / "data", "1hho.cif", "2OLO.pdb")
    result = _invoke("clean", str(folder), "-o", "clean", "-n", "1")
    assert result.exit_code == 0, result.output
    return workdir / "clean" / "chains_cleaned.csv"


def test_inv_computes_cleaned_chains_from_their_files(workdir: Path) -> None:
    """Whole chains, a pdb_id column, and the local files (no download)."""
    chains = _clean_chains(workdir)

    result = _invoke("inv", str(chains), "all.csv", "-n", "1")

    assert result.exit_code == 0, result.output
    table = pd.read_csv(workdir / "all.csv")
    assert list(table.columns) == invariant_columns("bri", source=True)
    assert chain_labels(table).value_counts().to_dict() == GROUND_TRUTH["inv_rows"]
    assert pd.read_csv(workdir / f"all_{FAILURES_FILE}").empty


def test_inv_writes_parquet(workdir: Path) -> None:
    _ = pytest.importorskip("pyarrow")
    chains = _clean_chains(workdir)

    result = _invoke(
        "inv", str(chains), "all.parquet", "--invariant-type", "all", "-n", "2"
    )

    assert result.exit_code == 0, result.output
    table = pd.read_parquet(workdir / "all.parquet")
    assert list(table.columns) == invariant_columns("all", source=True)
    assert len(table) == sum(GROUND_TRUTH["inv_rows"].values())


def test_inv_writes_one_file_per_chain_and_model(workdir: Path) -> None:
    """Models of one entry get their own files, in a folder bri creates."""
    path = test_data_directory / "2k4p.pdb"
    records = pd.DataFrame({"source": [str(path)] * 3, "model_id": [1, 2, 3]})
    records.to_csv(workdir / "models.csv", index=False)

    result = _invoke("inv", "models.csv", "chains", "-n", "1")

    assert result.exit_code == 0, result.output
    names = sorted(p.name for p in (workdir / "chains").iterdir())
    assert names == GROUND_TRUTH["inv_chain_files"]
    table = pd.read_csv(workdir / "chains" / "2K4P-2-A.csv")
    assert set(table["model_id"]) == {2}


def test_inv_lists_failed_entries_and_chains(workdir: Path) -> None:
    path = test_data_directory / "1hho.cif"
    records = pd.DataFrame(
        {
            "source": [str(workdir / "missing.cif"), str(path), str(path)],
            "chain_id": ["A", "A", "Z"],
        }
    )
    records.to_csv(workdir / "chains.csv", index=False)

    result = _invoke("inv", "chains.csv", "out.csv", "-n", "1")

    assert result.exit_code == 1
    assert chain_labels(pd.read_csv(workdir / "out.csv")).unique().tolist() == [
        "1HHO-1-A"
    ]
    failed = pd.read_csv(workdir / f"out_{FAILURES_FILE}", keep_default_na=False)
    assert list(failed.columns) == FAILURE_COLUMNS
    assert list(failed["chain_id"]) == ["", "Z"]
    assert failed["error"].iloc[0].startswith("FileNotFoundError")


# -- duplicate --------------------------------------------------------------------------


def test_duplicate_writes_summaries_and_full_tables(workdir: Path) -> None:
    folder = _structure_folder(workdir / "data", "1hho.cif")
    _ = shutil.copy(folder / "1hho.cif", folder / "copy.cif")
    assert _invoke("clean", str(folder), "-o", "clean", "-n", "1").exit_code == 0

    result = _invoke("duplicate", "clean/chains_cleaned.csv", "-o", "dup", "-n", "1")

    assert result.exit_code == 0, result.output
    close = pd.read_csv(next((workdir / "dup").glob("L_inf_lt1_*.csv")))
    same = pd.read_csv(next((workdir / "dup").glob("L_inf_lt001_eq_seq_*.csv")))
    assert list(close["chain_length"]) == list(same["chain_length"]) == [141, 146]
    assert (workdir / "dup" / "BRI_L_inf_141.csv").is_file()
    assert (workdir / "dup" / "BRI_L_inf_146.csv").is_file()
    assert pd.read_csv(workdir / "dup" / FAILURES_FILE).empty


def test_duplicate_without_pairs_writes_empty_summaries(workdir: Path) -> None:
    """One chain per length: summaries with columns only, no KeyError."""
    _ = (workdir / "ids.txt").write_text(str(test_data_directory / "2OLO.pdb"))

    result = _invoke("duplicate", "ids.txt", "-n", "1")

    assert result.exit_code == 0, result.output
    summaries = sorted(workdir.glob("L_inf_*.csv"))
    assert len(summaries) == 2
    for path in summaries:
        table = pd.read_csv(path)
        assert table.empty and list(table.columns) == DUPLICATE_COLUMNS


# -- compare, proj and plot -----------------------------------------------------------


@pytest.mark.parametrize("command", list(GROUND_TRUTH["listed_outputs"]))
def test_comparisons_compute_the_listed_entries(workdir: Path, command: str) -> None:
    """The invariants of a list, computed first; failures listed."""
    folder = _structure_folder(workdir / "data", "1hho.cif")
    _ = shutil.copy(folder / "1hho.cif", folder / "copy.cif")
    entries = [folder / "1hho.cif", folder / "copy.cif", folder / "missing.cif"]
    _ = (workdir / "ids.txt").write_text("\n".join(map(str, entries)))

    result = _invoke(command, "ids.txt", "out", "-n", "1")

    assert result.exit_code == 1
    assert (workdir / "out" / GROUND_TRUTH["listed_outputs"][command]).is_file()
    failed = pd.read_csv(workdir / "out" / FAILURES_FILE)
    assert list(failed["source"]) == [str(entries[2])]


def test_compare_keeps_the_chains_of_two_files_apart(workdir: Path) -> None:
    """a/1hho.cif and b/1hho.cif: one pdb_id, two chains of each label."""
    for folder in ("a", "b"):
        _ = _structure_folder(workdir / folder, "1hho.cif")
    _ = (workdir / "ids.txt").write_text("a/1hho.cif\nb/1hho.cif\n")

    result = _invoke("compare", "ids.txt", "out", "-n", "1")

    assert result.exit_code == 0, result.output
    matrix = pd.read_csv(
        workdir / "out" / "distance_matrix_BRI_chebyshev_len141.csv", index_col=0
    )
    assert list(matrix.index) == GROUND_TRUTH["repeated_chains"]
    assert (matrix.to_numpy() == 0).all()


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_invariants_reads_a_table_file(workdir: Path, suffix: str) -> None:
    """``--invariants``: the table that ``inv`` writes; no failure list."""
    if suffix == ".parquet":
        _ = pytest.importorskip("pyarrow")
    input_dir = _structure_folder(workdir / "in", "1hho.cif")
    table = f"all{suffix}"
    computed = _invoke(
        "inv", str(input_dir), table, "--invariant-type", "all", "-n", "1"
    )
    assert computed.exit_code == 0, computed.output

    result = _invoke("proj", table, "out", "--invariants")

    assert result.exit_code == 0, result.output
    stats = pd.read_csv(workdir / "out" / "all_BRI_proj.csv")
    assert chain_labels(stats).tolist() == list(GROUND_TRUTH["1hho_rows"])
    assert not (workdir / "out" / FAILURES_FILE).exists()


@pytest.mark.parametrize(
    "args,message",
    [
        (("compare", "empty", "out", "--invariants", "--start", "1"), "--start"),
        (("compare", "empty", "out", "--invariants"), "No invariant tables"),
        (("proj", "in/1hho.cif", "out", "--invariants"), "Unsupported invariant table"),
    ],
)
def test_invariants_input_errors(
    workdir: Path, args: tuple[str, ...], message: str
) -> None:
    _ = _structure_folder(workdir / "in", "1hho.cif")
    (workdir / "empty").mkdir()

    result = _invoke(*args)

    assert result.exit_code == 2
    assert message in result.output


def test_fetch_ccd_builds_from_a_local_copy(workdir: Path) -> None:
    """``bri fetch ccd OUTPUT --source FILE`` builds without downloading."""
    output = workdir / "ccd.npz"
    source = test_data_directory / "ccd_sample.cif"

    result = _invoke("fetch", "ccd", str(output), "--source", str(source))

    assert result.exit_code == 0
    with np.load(output, allow_pickle=False) as npz:
        assert (
            np.char.decode(npz["comp_id"]).tolist()
            == GROUND_TRUTH["ccd_sample_components"]
        )
        assert json.loads(str(npz["info"]))["source"] == str(source)


def test_fetch_ccd_writes_the_ccd_in_use_as_tables(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--csv DIR`` exports the CCD that bri uses, here the one in $BRI_CCD."""
    built = workdir / "ccd.npz"
    source = test_data_directory / "ccd_sample.cif"
    _ = _invoke("fetch", "ccd", str(built), "--source", str(source))
    monkeypatch.setenv(ccd.CCD_ENV, str(built))
    ccd.set_ccd_path(None)  # forget a CCD loaded by an earlier test
    try:
        result = _invoke("fetch", "ccd", "--csv", "tables")
    finally:
        ccd.set_ccd_path(None)

    assert result.exit_code == 0
    components = pd.read_csv(
        workdir / "tables" / "components.csv", keep_default_na=False
    )
    assert components["id"].tolist() == GROUND_TRUTH["ccd_sample_components"]
    assert (workdir / "tables" / "bonds.csv").is_file()


@pytest.mark.usefixtures("workdir")
def test_fetch_ccd_csv_takes_no_output() -> None:
    result = _invoke("fetch", "ccd", "ccd.npz", "--csv", "tables")

    assert result.exit_code == 2
    assert "--csv" in result.output


def _rcsb_answer(body: object) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response.raw = io.BytesIO(json.dumps(body).encode())
    return response


def test_fetch_pdb_and_csm_write_sorted_lists(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holdings, search = GROUND_TRUTH["holdings"], GROUND_TRUTH["search"]
    monkeypatch.setattr(requests, "get", lambda url, **kw: _rcsb_answer(holdings))
    monkeypatch.setattr(requests, "post", lambda url, **kw: _rcsb_answer(search))

    for name in ("pdb", "csm"):
        result = _invoke("fetch", name, f"{name}.txt")

        assert result.exit_code == 0, result.output
        assert (
            entry_lists.entry_ids(workdir / f"{name}.txt")
            == GROUND_TRUTH[f"{name}_ids"]
        )


def test_load_input_reads_the_named_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``pdb`` is the shipped list; ``csm`` the one built, here a small one."""
    assert [r["source"] for r in load_input("pdb", count=3)] == entry_lists.entry_ids(
        "pdb"
    )[:3]

    csm = tmp_path / "csm_entries.txt"
    _ = csm.write_text("# list: csm\n" + "\n".join(GROUND_TRUTH["csm_ids"]) + "\n")
    monkeypatch.setattr(
        entry_lists, "entry_list_path", lambda name: tmp_path / f"{name}_entries.txt"
    )

    assert [r["source"] for r in load_input("csm")] == GROUND_TRUTH["csm_ids"]


@pytest.mark.parametrize(
    "args,message",
    [
        (("clean", "missing.txt"), "No such file or folder"),
        (("inv", "csm", "out.csv"), "bri fetch csm"),
    ],
)
def test_missing_inputs_are_usage_errors(
    workdir: Path, monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...], message: str
) -> None:
    monkeypatch.setattr(
        entry_lists, "entry_list_path", lambda name: workdir / "no" / name
    )

    result = _invoke(*args)

    assert result.exit_code == 2
    assert message in result.output


def test_inv_computes_a_named_list(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``bri inv csm …`` reads the list that ``bri fetch csm`` built."""
    listed = workdir / "csm_entries.txt"
    _ = listed.write_text(
        "# list: csm\n" + str(test_data_directory / "1hho.cif") + "\n"
    )
    monkeypatch.setattr(entry_lists, "entry_list_path", lambda name: listed)

    result = _invoke("inv", "csm", "out.csv", "-n", "1")

    assert result.exit_code == 0, result.output
    table = pd.read_csv(workdir / "out.csv")
    assert chain_labels(table).value_counts().to_dict() == GROUND_TRUTH["1hho_rows"]
