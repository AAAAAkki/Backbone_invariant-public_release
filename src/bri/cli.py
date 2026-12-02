"""Command-line interface for the BRI evaluation tool.

This module provides click-based subcommands for cleaning protein structure
files (``clean``), computing backbone rigid invariants (BRI, ``inv``),
searching them for near-duplicates (``duplicate``), and comparing chains by
distance matrices (``compare``), statistical projections (``proj``) and
overlay plots (``plot``), and ``bri fetch`` for the reference data they use,
such as the Chemical Component Dictionary.

All but ``fetch`` read the entries or chains that :func:`load_input` reads;
``compare``, ``proj`` and ``plot`` read invariant tables instead when given
``--invariants``. Every command logs to the console and to
``logs/eval_<time>.log`` in the working directory. The commands that read
structures list the entries and chains that fail in ``failed_entries.csv``
next to their outputs, and exit with status 1 when there are any; the others
are still processed.

Example::

    $ bri inv pdbs/ output/
    $ bri compare pdbs/ output/ -n 4
"""

from __future__ import annotations

import datetime
import json
import logging
import multiprocessing as mp
import re
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

import click
import pandas as pd
from biotite import InvalidFileError

from bri import entry_lists
from bri.filter import (
    DIRTY_COLS,
    ENTRY_CLEAN_COL,
    entry_integrated_cleaning,
)
from bri.invariant import InvariantType
from bri.structure.ccd import CCD_URL, build_ccd, ccd_path, export_csv
from bri.workflow import (
    DUPLICATE_COLUMNS,
    FAILURE_COLUMNS,
    FAILURES_FILE,
    STRUCTURE_SUFFIXES,
    comparison_plots,
    compute_distance_matrix,
    compute_invariants,
    failure_row,
    failures_path,
    iter_duplicates,
    list_structure_files,
    map_in_order,
    read_invariants,
    resolve_reference,
    save_invariants,
    scatter_projection,
)

# ─── Logging ────────────────────────────────────────────────────────

logger = logging.getLogger(__name__)

_DEFAULT_N_PROCESS = max(1, mp.cpu_count() // 2)


_CONSOLE_FORMAT = "%(levelname)s - %(message)s"

#: One input entry, or one row of :data:`FAILURES_FILE`: field -> value.
_Record = dict[str, Any]
#: A click command function, as passed to the option decorators.
_Command = TypeVar("_Command", bound=Callable[..., object])


def _begin_task(name: str) -> None:
    """Log the running command to the console and to ``logs/eval_<time>.log``.

    The handlers are attached to the package logger ``bri``, so that the
    messages of every module reach them. When the command ends, its total
    time is logged and the handlers are removed.

    :param name: Name of the task being started.
    """
    package_logger = logging.getLogger("bri")
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    log_file = logging.FileHandler(log_dir / f"eval_{timestamp}.log", encoding="utf-8")
    log_file.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    previous_level = package_logger.level
    package_logger.setLevel(logging.INFO)
    package_logger.addHandler(console)
    package_logger.addHandler(log_file)
    start_time = time.time()

    def end_task() -> None:
        logger.info(f"Total time: {time.time() - start_time:.2f}s")
        for handler in (console, log_file):
            package_logger.removeHandler(handler)
            handler.close()
        package_logger.setLevel(previous_level)

    _ = click.get_current_context().call_on_close(end_task)

    logger.info(f"Start at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 40)
    logger.info(f"Available CPUs: {mp.cpu_count()}")
    logger.info(f"Start running task: {name}")


# ─── Common options ─────────────────────────────────────────────────


def _input_options(command: _Command) -> _Command:
    """The options of the commands that read INPUT_DATA: the part of it to
    process (``--start``, ``--max-samples``), the number of worker processes
    (``-n/--n-process``) and a progress bar (``--process/--no-process``)."""
    options = (
        click.option(
            "--start",
            type=click.IntRange(min=0),
            default=0,
            show_default=True,
            help="Index of the first input entry (0-based); with --max-samples, "
            + "this splits a long input into shards.",
        ),
        click.option(
            "--max-samples",
            type=click.IntRange(min=0),
            default=None,
            help="Maximum number of input entries (default: all).",
        ),
        click.option(
            "-n",
            "--n-process",
            type=click.IntRange(min=1),
            default=_DEFAULT_N_PROCESS,
            show_default=True,
            help="Number of worker processes (half the CPUs by default); 1 runs "
            + "everything in this process.",
        ),
        click.option(
            "--process/--no-process",
            default=False,
            help="Show a real-time progress bar.",
        ),
    )
    for option in reversed(options):
        command = option(command)
    return command


#: ``--invariants``: INPUT_DATA holds invariant tables (compare, proj, plot).
_invariants_option = click.option(
    "--invariants",
    is_flag=True,
    help="Read INPUT_DATA as invariant tables, as 'bri inv' writes them: a "
    + ".csv or .parquet file, or a directory of CSV files.",
)


# ─── Running and reporting ──────────────────────────────────────────


def _report_failures(
    failures: pd.DataFrame | Iterable[_Record] | None, path: Path
) -> None:
    """Write :data:`FAILURES_FILE` and exit with status 1 if anything failed.

    The file is written in any case, with only a header when nothing failed,
    so that the list of an earlier run is never left behind. Nothing is
    written for ``None``: invariant tables read with ``--invariants`` list no
    entries.

    :param failures: Rows made by :func:`~bri.workflow.failure_row`, or a
        table of them.
    :param path: Where to write the list; its folder is created if needed.
    """
    if failures is None:
        return
    table = pd.DataFrame(failures).reindex(columns=FAILURE_COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    if len(table):
        logger.warning(f"{len(table)} input(s) failed; see {path}.")
        click.get_current_context().exit(1)


# ═══════════════════════════════════════════════════════════════════
#  Input loading
# ═══════════════════════════════════════════════════════════════════

#: CSV columns naming the structure to load, in order of preference.
_SOURCE_COLUMNS = ("source", "pdb_id", "entry_id")
#: CSV columns read as text: IDs such as "1E10", or chain "NA".
_TEXT_COLUMNS = (*_SOURCE_COLUMNS, "chain_id", "auth_chain_id", "seq")


def _records_from_json(content: object) -> list[_Record]:
    """Records from parsed JSON: a list of sources or objects, or an RCSB
    search result (``{"result_set": [{"identifier": ...}, ...]}``)."""
    if isinstance(content, dict) and "result_set" in content:
        content = [hit["identifier"] for hit in content["result_set"]]
    if not isinstance(content, list):
        raise ValueError("JSON input must be a list or an RCSB search result")
    return [
        dict(item) if isinstance(item, dict) else {"source": item} for item in content
    ]


def load_input(
    input_path: str | Path, start: int = 0, count: int | None = None
) -> list[_Record]:
    """Read the entries a command works on, one record (dict) each.

    Each record has a ``source``: a file path, URL or ID that
    :meth:`ProteinEntry.load <bri.structure.ProteinEntry.load>` reads.
    Records from CSV rows or JSON objects keep their other fields, such as
    ``model_id``, ``chain_id``, ``start_residue`` and ``chain_length``.

    - ``.txt``: sources separated by commas or line breaks; lines starting
      with ``#`` are comments. A ``.txt`` file holding JSON is read as JSON.
    - ``.json``: a list of sources or of objects, or an RCSB search result,
      whose ``result_set`` identifiers are the sources.
    - ``.csv``: one record per row, with identifiers read as text. The source
      is the ``source`` column, else ``pdb_id``, else ``entry_id``. A file
      without any of them is read as a list of sources, without a header,
      from its first column.
    - A structure file (``.pdb``, ``.ent``, ``.cif``, ``.bcif``): itself.
    - A folder: its structure files (see
      :func:`~bri.workflow.list_structure_files`).
    - ``pdb`` or ``csm``, when no such file exists: the entry lists that
      ``bri fetch pdb`` and ``bri fetch csm`` build (see
      :mod:`bri.entry_lists`).

    :param input_path: The file or folder, or the name of an entry list.
    :param start: Index of the first record to return (0-based).
    :param count: Number of records to return; ``None`` returns all from
        *start*.
    :return: The records.
    :raises FileNotFoundError: The path does not exist, or the named entry
        list has not been built.
    :raises ValueError: The file type is not supported, or a record has no
        source.
    """
    path = Path(input_path)
    name = str(input_path)
    if not path.exists() and name in entry_lists.ENTRY_LISTS:
        path = entry_lists.entry_list_path(name)
        if not path.exists():
            raise FileNotFoundError(
                f"The {name} entry list has not been built; build it with "
                + f"'bri fetch {name}'."
            )
    if not path.exists():
        raise FileNotFoundError(f"No such file or folder: {path}")
    suffix = path.suffix.lower()
    if path.is_dir():
        records = [{"source": str(f)} for f in list_structure_files(path)]
    elif suffix in STRUCTURE_SUFFIXES:
        records = [{"source": str(path)}]
    elif suffix in (".txt", ".json"):
        text = path.read_text(encoding="utf-8").strip()
        if suffix == ".json" or text.startswith(("{", "[")):
            records = _records_from_json(json.loads(text))
        else:
            lines = (line for line in text.splitlines() if line.strip()[:1] != "#")
            items = (item.strip() for item in re.split(r"[,\r\n]+", "\n".join(lines)))
            records = [{"source": item} for item in items if item]
    elif suffix == ".csv":
        columns = set(pd.read_csv(path, nrows=0).columns)
        if columns & set(_SOURCE_COLUMNS):
            converters = {c: str for c in _TEXT_COLUMNS if c in columns}
            records = pd.read_csv(path, converters=converters).to_dict("records")
        else:
            first = pd.read_csv(path, header=None, usecols=[0], converters={0: str})
            items = (item.strip() for item in first[0])
            records = [{"source": item} for item in items if item]
    else:
        raise ValueError(
            f"Unsupported input {path}: give a .txt, .csv or .json file, "
            + "a structure file or a folder."
        )

    for record in records:
        source = next(
            (record.get(c) for c in _SOURCE_COLUMNS if record.get(c) not in (None, "")),
            None,
        )
        if source is None:
            raise ValueError(f"No source, pdb_id or entry_id in input record {record}")
        record["source"] = str(source)
    end = None if count is None else start + count
    return records[start:end]


def _load_records(input_data: Path, start: int, count: int | None) -> list[_Record]:
    """:func:`load_input` for a command: bad input is a usage error."""
    logger.info(f"Processing {input_data} as input")
    try:
        return load_input(input_data, start, count)
    except (ValueError, OSError) as e:
        raise click.BadParameter(str(e), param_hint="INPUT_DATA") from e


def _load_invariants(
    input_data: Path,
    tables: bool,
    invariant_type: InvariantType,
    start: int,
    count: int | None,
    n_process: int,
    progress: bool,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """The invariants that ``compare``, ``proj`` and ``plot`` work on.

    :param tables: INPUT_DATA holds invariant tables (``--invariants``);
        otherwise the invariants of its entries are computed.
    :return: The invariants, and what failed (``None`` for tables).
    """
    if not tables:
        records = _load_records(input_data, start, count)
        invariants, failures = compute_invariants(
            records, invariant_type, n_process, progress
        )
    elif start or count is not None:
        raise click.UsageError(
            "--start and --max-samples select input entries; they do not apply "
            + "to the invariant tables of --invariants."
        )
    else:
        logger.info(f"Reading the invariant tables in {input_data}")
        try:
            invariants, failures = read_invariants(input_data), None
        except (ValueError, OSError, ImportError) as e:
            raise click.BadParameter(str(e), param_hint="INPUT_DATA") from e
    if invariants.empty:
        logger.warning("No invariants to work on.")
    return invariants, failures


# ═══════════════════════════════════════════════════════════════════
#  clean task helpers
# ═══════════════════════════════════════════════════════════════════

_CleanResult = tuple[pd.DataFrame, pd.DataFrame, int]


def _clean_worker(source: str) -> tuple[str, _CleanResult | None, str]:
    """Pool worker: run the cleaning of one entry.

    :param source: Path, URL or ID of the entry.
    :return: ``(source, (clean_set, dirty_set, chain_num), "")``, or
        ``(source, None, error message)`` when the entry cannot be loaded or
        cleaned. Both tables get a last column ``source``.
    """
    try:
        clean_set, dirty_set, chain_num = entry_integrated_cleaning(source)
    except Exception as e:  # reported in failed_entries.csv
        return source, None, f"{type(e).__name__}: {e}"
    # Where each chain was read from, so that later steps load the same file.
    clean_set["source"] = source
    dirty_set["source"] = source
    return source, (clean_set, dirty_set, chain_num), ""


def _save_clean_results(
    results: Iterable[tuple[str, _CleanResult | None, str]], output_dir: Path
) -> list[_Record]:
    """Save cleaning results as cleaned / filtered chain CSVs.

    Both tables are written even when empty, with their columns.

    :param results: Results of :func:`_clean_worker`.
    :param output_dir: Directory for the output CSVs.
    :return: The entries that failed, as rows for :data:`FAILURES_FILE`.
    """
    clean: list[pd.DataFrame] = []
    dirty: list[pd.DataFrame] = []
    failures: list[_Record] = []
    chain_num = 0
    for source, result, error in results:
        if result is None:
            logger.warning(f"Failed to clean {source}: {error}")
            failures.append(failure_row(source, error))
            continue
        clean_set, dirty_set, n_chains = result
        clean += [clean_set] if not clean_set.empty else []
        dirty += [dirty_set] if not dirty_set.empty else []
        chain_num += n_chains

    logger.info("Post-processing cleaning results")
    clean_df = (
        pd.concat(clean, ignore_index=True)
        if clean
        else pd.DataFrame(columns=[*ENTRY_CLEAN_COL, "source"])
    )
    dirty_df = (
        pd.concat(dirty, ignore_index=True)
        if dirty
        else pd.DataFrame(columns=[*DIRTY_COLS, "chain_length", "source"])
    )
    clean_df.to_csv(output_dir / "chains_cleaned.csv", index=False)
    dirty_df.to_csv(output_dir / "chains_filtered.csv", index=False)
    logger.info(f"Task completed. Cleaned {len(clean_df)} chains out of {chain_num}.")
    return failures


# ═══════════════════════════════════════════════════════════════════
#  duplicate task helpers
# ═══════════════════════════════════════════════════════════════════


def _append_csv(table: pd.DataFrame, path: Path, first: bool) -> None:
    """Write *table* to *path*, with the header if *first*, else appended."""
    table.to_csv(path, mode="w" if first else "a", header=first, index=False)


def _save_duplicates(
    pair_tables: Iterable[pd.DataFrame], folder: Path, full: bool
) -> int:
    """Write the duplicate-search summaries, one chain length at a time.

    - ``L_inf_lt1_<date>.csv``: pairs closer than 1 Å (L-infinity).
    - ``L_inf_lt001_eq_seq_<date>.csv``: pairs closer than 0.01 Å with the
      same sequence.
    - With *full*, ``BRI_L_inf_<length>.csv``: every pair of each length.

    The summaries are written even when empty, with their columns.

    :param pair_tables: Pair tables of :func:`~bri.workflow.iter_duplicates`.
    :param folder: Folder for the files.
    :param full: Also write the full table of every chain length.
    :return: The number of pairs compared.
    """
    date = datetime.datetime.now().strftime("%d%m%y")
    close = folder / f"L_inf_lt1_{date}.csv"
    same = folder / f"L_inf_lt001_eq_seq_{date}.csv"
    empty = pd.DataFrame(columns=DUPLICATE_COLUMNS)
    _append_csv(empty, close, first=True)
    _append_csv(empty, same, first=True)
    n_pairs = 0
    for pairs in pair_tables:
        n_pairs += len(pairs)
        _append_csv(pairs.loc[pairs["distance"] < 1, :], close, first=False)
        exact = (pairs["distance"] < 0.01) & (pairs["seq_diff"] < 1)
        _append_csv(pairs.loc[exact, :], same, first=False)
        if full:
            length = int(pairs["chain_length"].iloc[0])
            pairs.to_csv(folder / f"BRI_L_inf_{length}.csv", index=False)
    logger.info(f"Compared {n_pairs} pair(s); summaries saved to {close} and {same}")
    return n_pairs


# ═══════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════


@click.group()
def cli():
    """BRI evaluation tool.

    A suite of commands for cleaning protein structure files, computing
    backbone rigid invariants (BRI), building distance matrices, and
    generating statistical projections and comparison plots.

    Run ``bri <command> --help`` for details on each subcommand.
    """
    pass


# ─── Invariants ─────────────────────────────────────────────────────


@cli.command("inv")
@click.argument("input_data", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
@click.option(
    "--invariant-type",
    type=click.Choice(["bri", "lai", "all"]),
    default="bri",
    show_default=True,
    help="'bri' (coordinate-based), 'lai' (bond lengths, angles, torsions) or "
    + "'all' (both).",
)
@_input_options
def cmd_inv(
    input_data: Path,
    output: Path,
    invariant_type: InvariantType,
    start: int,
    max_samples: int | None,
    n_process: int,
    process: bool,
):
    """Compute the invariants of structures or chains.

    Each input entry is a structure (a file path, URL or ID) and, optionally,
    the chain to compute: ``model_id`` and ``chain_id``, and a part of it,
    ``start_residue`` and ``chain_length``, as in the ``chains_cleaned.csv``
    that ``clean`` writes. An entry without them gives all its polypeptide
    chains. Each structure is loaded once, and the invariants are written as
    they are computed. Entries and chains that fail are listed in
    ``failed_entries.csv`` (``<name>_failed_entries.csv`` next to an output
    file), and the command then exits with status 1.

    \b
    INPUT_DATA: A .txt, .json or .csv file listing entries, a structure file
    (.pdb, .ent, .cif, .bcif), a directory of structure files, or pdb or csm
    for the entry lists that 'bri fetch' builds.
    OUTPUT: A .csv or .parquet file for all invariants, or a directory
    (created if needed) with one CSV per chain.
    """
    _begin_task("inv")
    records = _load_records(input_data, start, max_samples)
    try:
        failures = save_invariants(records, output, invariant_type, n_process, process)
    except ImportError as e:  # Parquet output without pyarrow
        raise click.UsageError(str(e)) from e
    _report_failures(failures, failures_path(output))


# ─── Comparing chains ──────────────────────────────────────────────


@cli.command("compare")
@click.argument("input_data", type=click.Path(path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@_invariants_option
@_input_options
def cmd_compare(
    input_data: Path,
    output_dir: Path,
    invariants: bool,
    start: int,
    max_samples: int | None,
    n_process: int,
    process: bool,
):
    """Calculate RMS and Chebyshev (L-infinity) distance matrices.

    Compares the BRI of every pair of chains of the same length and compiles
    the distances into symmetric matrices, a pair of them per chain length.
    The BRI of the input chains is computed first, unless --invariants is
    given; entries and chains that fail are then listed in
    ``failed_entries.csv``, and the command exits with status 1.

    \b
    INPUT_DATA: The entries or chains, as for 'inv'; with --invariants, an
    invariant table (.csv or .parquet) or a directory of them.
    OUTPUT_DIR: Directory for the distance matrices (created if needed).
    """
    _begin_task("compare")
    data, failures = _load_invariants(
        input_data, invariants, "bri", start, max_samples, n_process, process
    )
    if not data.empty:
        _ = compute_distance_matrix(data, output_dir)
    _report_failures(failures, output_dir / FAILURES_FILE)


@cli.command("proj")
@click.argument("input_data", type=click.Path(path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@_invariants_option
@_input_options
def cmd_proj(
    input_data: Path,
    output_dir: Path,
    invariants: bool,
    start: int,
    max_samples: int | None,
    n_process: int,
    process: bool,
):
    """Calculate statistical summaries and scatter projections.

    Computes the mean and standard deviation of the BRI and LAI columns of
    every chain, and plots them in 2D scatter plots to show their spread
    across the dataset. The files are named after INPUT_DATA, e.g.
    ``pdbs_BRI_proj.csv`` and ``pdbs_BRI_proj.png`` for ``pdbs/``. The
    invariants of the input chains are computed first, unless --invariants is
    given; entries and chains that fail are then listed in
    ``failed_entries.csv``, and the command exits with status 1.

    \b
    INPUT_DATA: The entries or chains, as for 'inv'; with --invariants, an
    invariant table (.csv or .parquet) or a directory of them.
    OUTPUT_DIR: Directory for the statistics and plots (created if needed).
    """
    _begin_task("proj")
    data, failures = _load_invariants(
        input_data, invariants, "all", start, max_samples, n_process, process
    )
    if not data.empty:
        name = input_data.name if input_data.is_dir() else input_data.stem
        _ = scatter_projection(data, output_dir, name=name)
    _report_failures(failures, output_dir / FAILURES_FILE)


@cli.command("plot")
@click.argument("input_data", type=click.Path(path_type=Path))
@click.argument("output_dir", type=click.Path(file_okay=False, path_type=Path))
@_invariants_option
@click.option(
    "-s",
    "--structure",
    type=str,
    default=None,
    help=(
        "Reference structure: a file, URL or ID (PDB, RCSB computed model or "
        "AlphaFold DB), optionally ending in -<model>-<chain>, e.g. 1hho-1-A."
    ),
)
@click.option(
    "--ref-model",
    type=int,
    default=None,
    help="Model of the reference chain [default: the one in -s, else the first].",
)
@click.option(
    "--ref-chain",
    type=str,
    default=None,
    help=(
        "Chain ID of the reference chain [default: the one in -s, else the "
        "first polypeptide chain]."
    ),
)
@click.option(
    "-ofs",
    "--offset",
    type=int,
    default=0,
    show_default=True,
    help="Residue-ID offset for aligning the reference structure.",
)
@_input_options
def cmd_plot(
    input_data: Path,
    output_dir: Path,
    invariants: bool,
    structure: str | None,
    ref_model: int | None,
    ref_chain: str | None,
    offset: int,
    start: int,
    max_samples: int | None,
    n_process: int,
    process: bool,
):
    """Generate comparison plots against a reference.

    Overlays the BRI and the LAI of every chain along the residue sequence as
    gray lines, and optionally those of a reference chain as a red line, in
    ``BRI_comparison.png`` and ``LAI_comparison.png``. The invariants of the
    input chains are computed first, unless --invariants is given; entries
    and chains that fail are then listed in ``failed_entries.csv``, and the
    command exits with status 1.

    \b
    INPUT_DATA: The entries or chains, as for 'inv'; with --invariants, an
    invariant table (.csv or .parquet) or a directory of them.
    OUTPUT_DIR: Directory for the plots (created if needed).
    """
    if structure is None and (ref_model is not None or ref_chain is not None):
        raise click.UsageError("--ref-model and --ref-chain need -s/--structure.")
    _begin_task("plot")
    try:
        reference = resolve_reference(structure, ref_model, ref_chain)
    except (OSError, ValueError, InvalidFileError) as e:
        raise click.ClickException(f"Cannot load the reference {structure!r}: {e}")
    data, failures = _load_invariants(
        input_data, invariants, "all", start, max_samples, n_process, process
    )
    if not data.empty:
        _ = comparison_plots(data, output_dir, reference=reference, offset=offset)
    _report_failures(failures, output_dir / FAILURES_FILE)


# ─── Cleaning and near-duplicates ──────────────────────────────────


@cli.command("clean")
@click.argument("input_data", type=click.Path(path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("."),
    show_default=True,
    help="Directory for the cleaned / filtered chain CSVs (created if missing).",
)
@_input_options
def cmd_clean(
    input_data: Path,
    output: Path,
    start: int,
    max_samples: int | None,
    n_process: int,
    process: bool,
):
    """Clean and filter protein structure files.

    Applies integrated cleaning to each input entry, separating valid chains
    from noisy ones. Results are saved as ``chains_cleaned.csv`` and
    ``chains_filtered.csv``. Entries that cannot be loaded are listed in
    ``failed_entries.csv``, and the command then exits with status 1.

    \b
    INPUT_DATA: Path to a .txt, .json, or .csv file listing entries, a
    directory of structure files, or pdb or csm for the entry lists that
    'bri fetch' builds.
    """
    _begin_task("clean")
    sources = [r["source"] for r in _load_records(input_data, start, max_samples)]

    output.mkdir(parents=True, exist_ok=True)
    results = map_in_order(_clean_worker, sources, n_process, progress=process)
    failures = _save_clean_results(results, output)
    _report_failures(failures, output / FAILURES_FILE)


@cli.command("duplicate")
@click.argument("input_data", type=click.Path(path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Folder (created if needed) for the summaries, the full table of "
    + "every chain length and failed_entries.csv. Default: the summaries and "
    + "failed_entries.csv go to the current folder, without full tables.",
)
@_input_options
def cmd_duplicate(
    input_data: Path,
    output: Path | None,
    start: int,
    max_samples: int | None,
    n_process: int,
    process: bool,
):
    """Detect near-duplicate structures within a dataset.

    Computes the BRI of every input chain once, then compares all chains of
    the same length by BRI distance (L-infinity) and by sequence, one length
    at a time. The input is read as by ``inv``, e.g. the
    ``chains_cleaned.csv`` that ``clean`` writes. Entries and chains that
    fail are listed in ``failed_entries.csv``, and the command then exits with
    status 1.

    \b
    INPUT_DATA: Path to a .txt, .json, or .csv file listing entries or
    chains, a directory of structure files, or pdb or csm.
    """
    _begin_task("duplicate")
    records = _load_records(input_data, start, max_samples)
    folder = Path(".") if output is None else output
    folder.mkdir(parents=True, exist_ok=True)

    failures: list[_Record] = []
    pair_tables = iter_duplicates(
        records, n_process, process, failures=failures, temp_dir=folder
    )
    _ = _save_duplicates(pair_tables, folder, full=output is not None)
    _report_failures(failures, folder / FAILURES_FILE)


# ─── Reference data ────────────────────────────────────────────────


@cli.group("fetch")
def cmd_fetch():
    """Build reference data from public releases.

    Run ``bri fetch <data> --help`` for details.
    """


@cmd_fetch.command("ccd")
@click.argument(
    "output", required=False, type=click.Path(dir_okay=False, path_type=Path)
)
@click.option(
    "--source",
    default=CCD_URL,
    show_default=True,
    help="URL of the wwPDB Chemical Component Dictionary, or a local .cif or "
    + ".cif.gz copy of it.",
)
@click.option(
    "--csv",
    "csv_dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Write the CCD that bri uses as components.csv and bonds.csv into this "
    + "folder, instead of building one.",
)
def cmd_fetch_ccd(output: Path | None, source: str, csv_dir: Path | None):
    """Build bri's copy of the Chemical Component Dictionary (CCD).

    Downloads wwPDB's components.cif.gz (about 120 MB, updated weekly) and
    keeps every component, released or obsolete, with its type and the bonds
    between its atoms. This takes a few minutes. bri uses the file to bond
    the atoms of residues and ligands, and to tell amino acids and
    nucleotides in PDB files. The set of bonds depends on the snapshot, so
    keep the file of an analysis with its results.

    \b
    OUTPUT: The .npz file to write. By default, the file that bri uses:
    $BRI_CCD if set, else the snapshot shipped with bri, refreshed in place.
    """
    _begin_task("fetch ccd")
    if csv_dir is not None:
        if output is not None or source != CCD_URL:
            raise click.UsageError(
                "--csv writes the CCD that bri uses; it takes no OUTPUT or --source."
            )
        components, bonds = export_csv(csv_dir)
        logger.info(f"Wrote {components} and {bonds} from {ccd_path()}")
    else:
        info = build_ccd(output, source, progress=True)
        logger.info(
            f"Wrote {output or ccd_path()}: {info['components']} components and "
            + f"{info['bonds']} bonds; the newest component is from "
            + f"{info['newest_component']}, the source from {info['source_modified']}."
        )


@cmd_fetch.command("pdb")
@click.argument(
    "output", required=False, type=click.Path(dir_okay=False, path_type=Path)
)
def cmd_fetch_pdb(output: Path | None):
    """Fetch the list of current PDB entries from RCSB.

    Writes the IDs of all the experimental structures that RCSB holds (about
    260,000), sorted, one per line. The commands take the list as the input
    ``pdb``, e.g. ``bri clean pdb -o results/``.

    \b
    OUTPUT: The file to write. By default, the list that bri uses, shipped
    with bri, refreshed in place.
    """
    _fetch_entry_list("pdb", output)


@cmd_fetch.command("csm")
@click.argument(
    "output", required=False, type=click.Path(dir_okay=False, path_type=Path)
)
def cmd_fetch_csm(output: Path | None):
    """Fetch the list of the computed structure models that RCSB holds.

    Writes the IDs of all the models from AlphaFold DB and ModelArchive that
    RCSB holds (about 1.06 million, 16 MB), sorted, one per line. The list is
    not shipped with bri. The commands take it as the input ``csm``, e.g.
    ``bri inv csm bri.parquet --start 0 --max-samples 100000``.

    \b
    OUTPUT: The file to write. By default, the list that bri uses, in bri's
    data folder.
    """
    _fetch_entry_list("csm", output)


def _fetch_entry_list(name: entry_lists.EntryList, output: Path | None) -> None:
    """Run ``bri fetch pdb`` or ``bri fetch csm``."""
    _begin_task(f"fetch {name}")
    info = entry_lists.build_entry_list(name, output)
    path = output if output is not None else entry_lists.entry_list_path(name)
    logger.info(f"Wrote {path}: {info['entries']} entries from {info['source']}.")


if __name__ == "__main__":
    cli()
