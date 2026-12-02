# -*- coding = utf-8 -*-
"""High-level workflow helpers.

This module collects the importable, user-friendly functions behind the
``bri`` command-line tools:

===============================  ===============================================
Function                         Use
===============================  ===============================================
:func:`compute_invariants`       Invariants of entries or chains: IDs, files, or
                                 the rows of ``chains_cleaned.csv``
:func:`iter_invariants`          The same, one entry at a time, for large inputs
:func:`save_invariants`          The same, written as they come to a file or one
                                 CSV per chain (``bri inv``)
:func:`read_invariants`          Invariant tables from a file or a folder
:func:`compute_distance_matrix`  Distance matrices per chain length
                                 (``bri compare``)
:func:`find_duplicates`          Distances of all pairs of chains of equal
                                 length, by structure and sequence
:func:`iter_duplicates`          The same for entries or chains, one length at
                                 a time (``bri duplicate``)
:func:`scatter_projection`       Statistics and scatter plots per chain
                                 (``bri proj``)
:func:`comparison_plots`         Overlay plots against a reference chain
                                 (``bri plot``)
===============================  ===============================================

Invariant tables name each chain by ``pdb_id``, ``model_id`` and ``chain_id``
(:data:`CHAIN_KEYS`); :func:`chain_labels` joins them into labels such as
``1HHO-1-A``. The functions can be called directly::

    from pathlib import Path

    from bri.workflow import (
        compute_distance_matrix,
        compute_invariants,
        list_structure_files,
        save_invariants,
    )

    # Chain A of two entries, and every polypeptide chain of a local file.
    records = [{"source": "1hho", "chain_id": "A"}, {"source": "4hhb", "chain_id": "A"}]
    invariants, failures = compute_invariants([*records, "model.cif"])

    # A folder of structure files: one CSV per chain, then distance matrices.
    failures = save_invariants(list_structure_files(Path("pdbs/")), "out/inv/", "all")
    compute_distance_matrix(Path("out/inv/"), Path("out/dist/"))
"""

from __future__ import annotations

import functools
import logging
import math
import multiprocessing as mp
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
import tqdm

from bri.base.math_base import FloatArray
from bri.invariant import (
    BRI_COLUMNS,
    BRI_COLUMNS_FULL,
    INVARIANT_META_COLUMNS,
    LAI_COLUMNS,
    InvariantType,
)
from bri.invariant_compare import group_invariant_compare
from bri.structure import ProteinChain, ProteinEntry
from bri.structure.util import STRUCTURE_SUFFIXES, is_id

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

__all__ = [
    "CHAIN_KEYS",
    "DUPLICATE_COLUMNS",
    "FAILURES_FILE",
    "FAILURE_COLUMNS",
    "STRUCTURE_SUFFIXES",
    "EntryInvariants",
    "InvariantWriter",
    "chain_labels",
    "comparison_plots",
    "compute_distance_matrix",
    "compute_invariant_stats",
    "compute_invariants",
    "distance_table_to_matrix",
    "failures_path",
    "find_duplicates",
    "invariant_columns",
    "iter_duplicates",
    "iter_invariants",
    "list_structure_files",
    "map_in_order",
    "plot_invariant_curves",
    "plot_invariant_scatter",
    "read_invariants",
    "resolve_reference",
    "save_invariants",
    "scatter_projection",
]


#: Columns an invariant table has, besides at least one BRI or LAI column.
_TABLE_KEYS: tuple[str, ...] = ("model_id", "chain_id", "residue_id")

#: Columns of the invariant tables with integer and text values; the others
#: hold floats.
_INTEGER_COLUMNS: tuple[str, ...] = ("model_id", "residue_id", "chain_length")
_STRING_COLUMNS: tuple[str, ...] = ("pdb_id", "source", "chain_id", "residue_label")

#: Columns read as text, so that identifiers such as chain "NA" or entry
#: "1E10" are not read as missing values or numbers.
_TEXT_COLUMNS: dict[str, type[str]] = dict.fromkeys(
    (*_STRING_COLUMNS, "auth_chain_id"), str
)

#: Suffixes of the invariant tables written to one file; other outputs are
#: folders.
_TABLE_SUFFIXES: tuple[str, ...] = (".csv", ".parquet")


#: Columns that identify a chain in invariant tables.
CHAIN_KEYS: tuple[str, ...] = ("pdb_id", "model_id", "chain_id")


def chain_labels(table: pd.DataFrame, suffix: str = "") -> pd.Series:
    """Name the chain of every row ``"<pdb_id>-<model_id>-<chain_id>"``.

    Distance matrices are labelled this way, and ``bri plot -s`` reads the
    same form (``1hho-1-A``).

    :param table: Table with the columns of :data:`CHAIN_KEYS`, each name
        followed by *suffix*.
    :param suffix: ``"1"`` or ``"2"`` to label one side of the pair tables of
        :func:`~bri.invariant_compare.group_invariant_compare` (``pdb_id1``,
        ``model_id1``, ``chain_id1``, ...). Default ``""``.
    :return: The labels, aligned with the rows of *table*.
    """
    pdb_id, model_id, chain_id = (
        table[f"{key}{suffix}"].astype(str) for key in CHAIN_KEYS
    )
    return pdb_id + "-" + model_id + "-" + chain_id


def _distinct_chain(table: pd.DataFrame, seen: set[str]) -> tuple[str, pd.DataFrame]:
    """Keep the chain of *table* apart from the chains seen before.

    A chain whose label (see :func:`chain_labels`) is in *seen* gets the
    ``pdb_id`` ``<pdb_id>_2``, or ``_3`` and so on, with a warning.

    :param table: The invariant table of one chain.
    :param seen: The labels of the chains so far; the label of this chain is
        added.
    :return: The label of the chain, and its table: a renamed copy when the
        chain repeats.
    """
    pdb_id = str(table["pdb_id"].iloc[0])
    label = str(chain_labels(table).iloc[0])
    model_and_chain = label[len(pdb_id) :]  # "-<model_id>-<chain_id>"
    number = 1
    while label in seen:
        number += 1
        label = f"{pdb_id}_{number}{model_and_chain}"
    seen.add(label)
    if number > 1:
        logger.warning(
            f"{pdb_id}{model_and_chain} repeats; its pdb_id is now {pdb_id}_{number}."
        )
        table = table.assign(pdb_id=f"{pdb_id}_{number}")
    return label, table


def list_structure_files(folder: Path) -> list[Path]:
    """Return the structure files in a folder, sorted by name.

    :param folder: Folder to list; subfolders are not searched.
    :return: The files whose suffix is one of
        :data:`~bri.structure.util.STRUCTURE_SUFFIXES`, in any letter case
        (``.CIF`` too).
    """
    return sorted(
        path
        for path in Path(folder).iterdir()
        if path.is_file() and path.suffix.lower() in STRUCTURE_SUFFIXES
    )


def read_invariants(path: Path | str) -> pd.DataFrame:
    """Read invariant tables: a ``.csv`` or ``.parquet`` file, or a folder of
    CSV files.

    A table is an invariant table when it has the columns ``model_id``,
    ``chain_id`` and ``residue_id`` and at least one BRI or LAI column, like
    the tables that ``bri inv`` (:class:`InvariantWriter`) and
    :meth:`ProteinEntry.save_invariant
    <bri.structure.ProteinEntry.save_invariant>` write. In a folder, other CSV
    files, such as the distance matrices and projections that
    :func:`compute_distance_matrix` and :func:`scatter_projection` write, and
    empty files are skipped with a log message, so the outputs of all steps
    can share one folder.

    Identifiers are read as text (chain ``NA`` stays ``NA``), and missing
    values (NaN at chain boundaries) are preserved. A table without a
    ``pdb_id`` column gets the file name; one without ``chain_length`` gets
    the number of rows of each chain. When a table holds a chain that an
    earlier table (in name order) already has, for example two PDB-format
    files of the same entry, its ``pdb_id`` becomes its file name, with a
    warning, so that every chain stays distinct.

    :param path: A ``.csv`` or ``.parquet`` file (Parquet needs pyarrow), or
        a folder whose CSV files are read in name order.
    :return: The invariant tables, concatenated.
    :raises FileNotFoundError: *path* does not exist.
    :raises ValueError: *path* is neither a ``.csv`` or ``.parquet`` file nor
        a folder, or holds no invariant table.
    :raises ImportError: *path* is a Parquet file and pyarrow is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file or folder: {path}")
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
    elif path.suffix.lower() in _TABLE_SUFFIXES:
        files = [path]
    else:
        raise ValueError(
            f"Unsupported invariant table {path}: give a .csv or .parquet file, "
            + "or a folder of CSV files."
        )
    values = set(BRI_COLUMNS_FULL) | set(LAI_COLUMNS)
    data: list[pd.DataFrame] = []
    seen: set[str] = set()  # chain labels of the tables read so far
    for file in files:
        is_parquet = file.suffix.lower() == ".parquet"
        if is_parquet:
            _require_pyarrow()
            table = pd.read_parquet(file)
        else:
            try:
                table = pd.read_csv(file, nrows=0)  # the header only
            except pd.errors.EmptyDataError:
                logger.info(f"Skipped {file.name}: empty file.")
                continue
        columns = set(table.columns)
        if not set(_TABLE_KEYS) <= columns or not columns & values:
            logger.info(f"Skipped {file.name}: not an invariant table.")
            continue
        if not is_parquet:
            table = pd.read_csv(file, converters=_TEXT_COLUMNS)
        if table.empty:
            logger.info(f"Skipped {file.name}: no rows.")
            continue
        if "pdb_id" not in table.columns:
            table.insert(0, "pdb_id", file.stem)
        if "chain_length" not in table.columns:
            chains = table.groupby(list(CHAIN_KEYS))
            table["chain_length"] = chains["residue_id"].transform("size")
        labels = set(chain_labels(table))
        if labels & seen:
            logger.warning(
                f"{file.name} has chains that an earlier table has; "
                + f"its pdb_id is now {file.stem!r}."
            )
            table["pdb_id"] = file.stem
            labels = set(chain_labels(table))
        seen |= labels
        data.append(table)
    if not data:
        raise ValueError(f"No invariant tables found in {path}")
    return pd.concat(data, ignore_index=True)


# ─── Running work in processes ──────────────────────────────────────

#: Columns of the tables that list what failed (``failed_entries.csv``):
#: the source, the chain when one chain failed, and the error.
FAILURE_COLUMNS: list[str] = ["source", "model_id", "chain_id", "error"]

#: Name of the failure table written next to an output folder's tables.
FAILURES_FILE = "failed_entries.csv"

_CONSOLE_FORMAT = "%(levelname)s - %(message)s"

_Item = TypeVar("_Item")
_Result = TypeVar("_Result")


def _init_worker() -> None:
    """Pool initializer: show the log messages of a worker process.

    A forked worker inherits the handlers of its parent. A worker started
    with "spawn" or "forkserver" (the default on macOS and Windows, and on
    Linux from Python 3.14) has none, so it logs to the console.
    """
    package_logger = logging.getLogger("bri")
    if not package_logger.handlers:
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
        package_logger.addHandler(console)
        package_logger.setLevel(logging.INFO)


def map_in_order(
    task: Callable[[_Item], _Result],
    items: Sequence[_Item],
    n_process: int = 1,
    progress: bool = False,
) -> Iterator[_Result]:
    """Apply *task* to every item and yield the results in input order.

    With *n_process* above 1 the items are processed by a
    :class:`multiprocessing.Pool`; with 1, in this process, which has no
    start-up cost and is easier to debug.

    :param task: Function applied to each item; picklable for a pool.
    :param items: The work items.
    :param n_process: Number of worker processes. Default ``1``.
    :param progress: Show a progress bar.
    :return: An iterator over the results, as they become available.
    """
    with tqdm.tqdm(total=len(items), disable=not progress) as bar:
        if n_process <= 1:
            for item in items:
                yield task(item)
                _ = bar.update()
            return
        pool = mp.Pool(n_process, initializer=_init_worker)
        try:
            for result in pool.imap(task, items):
                yield result
                _ = bar.update()
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()


def failure_row(
    source: object, error: BaseException | str, **chain: object
) -> dict[str, object]:
    """One row of a failure table (columns :data:`FAILURE_COLUMNS`).

    :param source: The entry that failed.
    :param error: The exception, or a message.
    :param chain: ``model_id`` and ``chain_id`` when one chain failed.
    """
    if isinstance(error, BaseException):
        error = f"{type(error).__name__}: {error}"
    return {"source": str(source), **chain, "error": error}


def failures_path(output: Path | str) -> Path:
    """Where ``bri`` lists what failed for an output (:data:`FAILURES_FILE`).

    :param output: An output folder, or a ``.csv`` or ``.parquet`` file of
        invariants.
    :return: ``failed_entries.csv`` in the folder, or
        ``<name>_failed_entries.csv`` next to the file.
    """
    output = Path(output)
    if output.suffix.lower() in _TABLE_SUFFIXES:
        return output.with_name(f"{output.stem}_{FAILURES_FILE}")
    return output / FAILURES_FILE


# ─── Invariants of entries and chains ───────────────────────────────


@dataclass
class EntryInvariants:
    """The invariants of one entry, as :func:`iter_invariants` yields them.

    :param source: The entry's source, as given in the records.
    :param columns: The columns of every table; see :func:`iter_invariants`.
    :param tables: One table per chain, or chain slice, that was computed, in
        record order.
    :param failures: What failed, as rows with :data:`FAILURE_COLUMNS`: the
        whole entry when it cannot be loaded, otherwise single chains.
    """

    source: str
    columns: list[str]
    tables: list[pd.DataFrame] = field(default_factory=list)
    failures: list[dict[str, object]] = field(default_factory=list)


def _optional(record: Mapping[str, object], key: str) -> object | None:
    """A record field, or ``None`` when it is missing or empty (NaN, "")."""
    value = record.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _whole_number(value: object, name: str) -> int:
    """*value* as an ``int``; ``1.0`` or ``"1"`` count, ``1.5`` does not."""
    try:
        number = float(str(value))
    except ValueError:
        number = math.nan
    if not number.is_integer():
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return int(number)


def _records_by_source(
    records: Iterable[Mapping[str, object] | str | Path],
) -> list[tuple[str, list[Mapping[str, object]]]]:
    """Group records by source, in the order their sources first appear.

    :raises ValueError: A record has neither ``source`` nor ``pdb_id``.
    """
    groups: dict[str, list[Mapping[str, object]]] = {}
    for record in records:
        if isinstance(record, (str, Path)):
            record = {"source": str(record)}
        source = _optional(record, "source")
        if source is None:
            source = _optional(record, "pdb_id")
        if source is None:
            raise ValueError(f"Record without a source or pdb_id: {dict(record)}")
        groups.setdefault(str(source), []).append(record)
    return list(groups.items())


def invariant_columns(invariant_type: InvariantType, source: bool = False) -> list[str]:
    """Columns of the invariant tables of :func:`iter_invariants`, in order.

    :param invariant_type: ``"bri"``, ``"lai"`` or ``"all"``.
    :param source: Whether the tables have a ``source`` column.
    :return: ``pdb_id``, ``source`` (if *source*), the metadata columns
        (:data:`~bri.invariant.INVARIANT_META_COLUMNS`), then the BRI and/or
        LAI columns.
    :raises ValueError: *invariant_type* is unknown.
    """
    values = {
        "bri": BRI_COLUMNS_FULL,
        "lai": LAI_COLUMNS,
        "all": BRI_COLUMNS_FULL + LAI_COLUMNS,
    }
    if invariant_type not in values:
        raise ValueError(f"Unknown invariant type {invariant_type!r}")
    names = ["source"] if source else []
    return ["pdb_id", *names, *INVARIANT_META_COLUMNS, *values[invariant_type]]


def _typed(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """*table* with *columns* in order, as int64, float64 or text (None if missing)."""
    table = table.reindex(columns=columns)
    for column in columns:
        values = table[column]
        if column in _INTEGER_COLUMNS:
            table[column] = values.astype("int64")
        elif column in _STRING_COLUMNS:
            table[column] = values.astype(object).where(values.notna(), None)
        else:
            table[column] = values.astype("float64")
    return table


def _add_record_tables(
    entry: ProteinEntry,
    record: Mapping[str, object],
    invariant_type: InvariantType,
    result: EntryInvariants,
) -> None:
    """Compute the chains that one record selects, adding them to *result*."""
    model_id = _optional(record, "model_id")
    chain_id = _optional(record, "chain_id")
    start = _optional(record, "start_residue")
    length = _optional(record, "chain_length")

    filters: dict[str, object] = {}
    if model_id is not None:
        filters["model_id"] = _whole_number(model_id, "model_id")
    if chain_id is not None:
        filters["chain_id"] = str(chain_id)
    chains = (
        entry.get_chains(**filters) if filters else entry.get_chains(polypeptide=True)
    )
    if filters and not chains:
        message = f"No chain {chain_id!r} in model {model_id} of the entry"
        result.failures.append(
            failure_row(result.source, message, model_id=model_id, chain_id=chain_id)
        )
        return

    for chain in chains:
        try:
            if start is not None or length is not None:
                chain = chain.slice_residues(
                    None if start is None else _whole_number(start, "start_residue"),
                    chain_length=(
                        None
                        if length is None
                        else _whole_number(length, "chain_length")
                    ),
                )
            table = chain.get_invariant(invariant_type)
            if table.empty:
                raise ValueError("no invariant: not a polypeptide, or no residues")
        except Exception as e:  # listed as a failure; the other chains go on
            result.failures.append(
                failure_row(
                    result.source, e, model_id=chain.model_id, chain_id=chain.chain_id
                )
            )
            continue
        table.insert(0, "pdb_id", entry.pdb_id)
        if "source" in result.columns:
            table.insert(1, "source", result.source)
        result.tables.append(_typed(table, result.columns))


def _entry_invariants(
    group: tuple[str, list[Mapping[str, object]]],
    invariant_type: InvariantType,
    columns: list[str],
) -> EntryInvariants:
    """Worker of :func:`iter_invariants`: one entry, loaded once."""
    source, records = group
    result = EntryInvariants(source, columns)
    try:
        entry = ProteinEntry.load(source)
    except Exception as e:  # listed as a failure; the other entries go on
        result.failures.append(failure_row(source, e))
        return result
    for record in records:
        _add_record_tables(entry, record, invariant_type, result)
    if not result.tables and not result.failures:
        logger.info(f"{source}: no polypeptide chain.")
    return result


def iter_invariants(
    records: Iterable[Mapping[str, object] | str | Path],
    invariant_type: InvariantType = "bri",
    n_process: int = 1,
    progress: bool = False,
) -> Iterator[EntryInvariants]:
    """Compute the invariants of entries or chains, one entry at a time.

    A record names a structure and, optionally, which part of it to compute:

    - Its source is a path, URL or ID that :meth:`ProteinEntry.load
      <bri.structure.ProteinEntry.load>` reads: the record itself when it is
      a string, else its ``source`` or, failing that, ``pdb_id`` field.
      Alone, it selects all polypeptide chains of all models.
    - ``model_id`` and ``chain_id`` select chains, as
      :meth:`ProteinEntry.get_chains <bri.structure.ProteinEntry.get_chains>`
      does.
    - ``start_residue`` and ``chain_length`` keep ``chain_length`` residues
      from ``start_residue`` on; see :meth:`ProteinChain.slice_residues
      <bri.structure.ProteinChain.slice_residues>`.

    The rows of the ``chains_cleaned.csv`` that ``bri clean`` writes are such
    records. Records of one source are computed together, so that every
    entry is loaded once, and the results come in the order in which the
    sources first appear: one :class:`EntryInvariants` per source.

    Every table has the columns :func:`invariant_columns` gives: ``pdb_id``,
    ``source`` when some source is a path or URL rather than an ID, the
    metadata columns, then the invariant values. A source that cannot be
    loaded, and a chain whose invariant cannot be computed, are listed as
    failures, each with a warning; the other chains are kept.

    :param records: The records.
    :param invariant_type: ``"bri"``, ``"lai"`` or ``"all"``; see
        :meth:`ProteinChain.get_invariant
        <bri.structure.ProteinChain.get_invariant>`.
    :param n_process: Number of worker processes; ``1`` (default) computes in
        this process.
    :param progress: Show a progress bar.
    :return: An iterator of the results, one per source.
    :raises ValueError: A record has no source, or *invariant_type* is
        unknown.
    """
    groups = _records_by_source(records)
    source_column = not all(is_id(source) for source, _ in groups)
    columns = invariant_columns(invariant_type, source_column)
    task = functools.partial(
        _entry_invariants, invariant_type=invariant_type, columns=columns
    )
    return _log_failures(map_in_order(task, groups, n_process, progress))


def _log_failures(results: Iterator[EntryInvariants]) -> Iterator[EntryInvariants]:
    """*results*, with a warning for every failure, logged in this process."""
    for result in results:
        for failure in result.failures:
            logger.warning(
                f"Failed: {failure['source']} "
                + f"{failure.get('model_id', '')}-{failure.get('chain_id', '')} "
                + f"{failure['error']}"
            )
        yield result


def compute_invariants(
    records: Iterable[Mapping[str, object] | str | Path],
    invariant_type: InvariantType = "bri",
    n_process: int = 1,
    progress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the invariants of entries or chains into one table.

    :func:`iter_invariants`, collected in memory; see there for the records
    and the columns. A chain that repeats an earlier one, by ``pdb_id``,
    model and chain ID, such as a chain of an entry listed twice, or of two
    files with the same name, gets the ``pdb_id`` ``<pdb_id>_2`` (``_3``,
    ...), with a warning, so that every chain stays distinct.

    :param records: The records.
    :param invariant_type: ``"bri"``, ``"lai"`` or ``"all"``.
    :param n_process: Number of worker processes; ``1`` (default) computes in
        this process.
    :param progress: Show a progress bar.
    :return: ``(invariants, failures)``: all tables in one, and what failed,
        as a table with :data:`FAILURE_COLUMNS`.
    """
    tables: list[pd.DataFrame] = []
    failures: list[dict[str, object]] = []
    columns = invariant_columns(invariant_type)
    seen: set[str] = set()  # chain labels so far
    for result in iter_invariants(records, invariant_type, n_process, progress):
        tables += [_distinct_chain(table, seen)[1] for table in result.tables]
        failures += result.failures
        columns = result.columns
    invariants = (
        pd.concat(tables, ignore_index=True)
        if tables
        else pd.DataFrame(columns=columns)
    )
    return invariants, pd.DataFrame(failures).reindex(columns=FAILURE_COLUMNS)


# ─── Duplicate search ───────────────────────────────────────────────

#: Columns of the pair tables of :func:`find_duplicates`.
DUPLICATE_COLUMNS: list[str] = [
    "distance",
    "pdb_id1",
    "model_id1",
    "chain_id1",
    "pdb_id2",
    "model_id2",
    "chain_id2",
    "seq_diff",
    "seq1",
    "seq2",
    "chain_length",
]

#: Columns kept for duplicate search: chain keys, sequence and the BRI.
_DUPLICATE_INPUT = [
    *CHAIN_KEYS,
    "residue_id",
    "residue_label",
    "chain_length",
    *BRI_COLUMNS,
]


def find_duplicates(invariants: pd.DataFrame) -> pd.DataFrame:
    """Compare every pair of chains of equal length, by structure and sequence.

    The comparison of duplicate search: for each chain length with at least
    two chains, :func:`~bri.invariant_compare.group_invariant_compare` gives
    the L-infinity distance between the BRIs of every pair and the number of
    residues in which their sequences differ. Residues without a one-letter
    code count as ``X``.

    :param invariants: Per-residue BRI of the chains, with the columns
        ``pdb_id``, ``model_id``, ``chain_id``, ``residue_id``,
        ``residue_label``, ``chain_length`` and :data:`~bri.invariant.BRI_COLUMNS`,
        as from :func:`compute_invariants`.
    :return: One row per pair, with :data:`DUPLICATE_COLUMNS`: ``distance``,
        the chain of each side, ``seq_diff``, both sequences and the
        ``chain_length``. Empty when no length has two chains.
    """
    tables: list[pd.DataFrame] = []
    for length, group in invariants.groupby("chain_length", sort=True):
        if group.groupby(list(CHAIN_KEYS)).ngroups < 2:
            continue
        group = group.loc[:, _DUPLICATE_INPUT].copy()
        labels = group["residue_label"]
        group["residue_label"] = labels.where(labels.notna() & (labels != ""), "X")
        pairs = group_invariant_compare(group, seq_compare=True)
        if len(pairs):
            pairs["chain_length"] = length
            tables.append(pairs)
    if not tables:
        return pd.DataFrame(columns=DUPLICATE_COLUMNS)
    return pd.concat(tables, ignore_index=True).reindex(columns=DUPLICATE_COLUMNS)


def iter_duplicates(
    records: Iterable[Mapping[str, object] | str | Path],
    n_process: int = 1,
    progress: bool = False,
    failures: list[dict[str, object]] | None = None,
    temp_dir: Path | None = None,
) -> Iterator[pd.DataFrame]:
    """Find duplicates among the chains of records, one chain length at a time.

    Computes the BRI of the records once with :func:`iter_invariants` (see
    there for the records), keeping the tables on disk by chain length, so
    that memory holds one length at a time. Then yields :func:`find_duplicates`
    of every length with at least two chains, in increasing length.

    :param records: The records, e.g. the rows of ``chains_cleaned.csv``.
    :param n_process: Number of worker processes for the invariants.
    :param progress: Show a progress bar while computing the invariants.
    :param failures: If given, what failed is appended to it, as rows with
        :data:`FAILURE_COLUMNS`.
    :param temp_dir: Folder for the temporary tables, which are deleted at
        the end. Default: the system's temporary folder.
    :return: An iterator of pair tables, one per chain length.
    """
    import tempfile

    with tempfile.TemporaryDirectory(prefix="bri_duplicates_", dir=temp_dir) as name:
        folder = Path(name)
        spill = _TablesByLength(folder)
        for result in iter_invariants(records, "bri", n_process, progress):
            if failures is not None:
                failures += result.failures
            for table in result.tables:
                spill.add(table.loc[:, _DUPLICATE_INPUT])
        spill.flush()
        for length in spill.lengths():
            pairs = find_duplicates(spill.read(length))
            if len(pairs):
                yield pairs


class _TablesByLength:
    """Invariant tables kept on disk, one CSV file per chain length.

    Tables are collected in memory and appended to their files whenever
    *budget_rows* rows are waiting.
    """

    def __init__(self, folder: Path, budget_rows: int = 500_000) -> None:
        self.folder: Path = folder
        self.budget_rows: int = budget_rows
        self._waiting: dict[int, list[pd.DataFrame]] = {}
        self._rows: int = 0

    def _path(self, length: int) -> Path:
        return self.folder / f"length_{length}.csv"

    def add(self, table: pd.DataFrame) -> None:
        """Keep one chain's table (all its rows have one chain length)."""
        length = int(table["chain_length"].iloc[0])
        self._waiting.setdefault(length, []).append(table)
        self._rows += len(table)
        if self._rows >= self.budget_rows:
            self.flush()

    def flush(self) -> None:
        """Append the waiting tables to their files."""
        for length, tables in self._waiting.items():
            path = self._path(length)
            frame = pd.concat(tables, ignore_index=True)
            frame.to_csv(path, mode="a", header=not path.exists(), index=False)
        self._waiting = {}
        self._rows = 0

    def lengths(self) -> list[int]:
        """The chain lengths with tables, in increasing order."""
        return sorted(
            int(p.stem.split("_")[1]) for p in self.folder.glob("length_*.csv")
        )

    def read(self, length: int) -> pd.DataFrame:
        """All tables of one chain length, identifiers as text."""
        return pd.read_csv(self._path(length), converters=_TEXT_COLUMNS)


# ─── Writing invariant tables ───────────────────────────────────────


def _require_pyarrow() -> None:
    """Raise an :class:`ImportError` that says how to install pyarrow, which
    Parquet files need, when it is missing."""
    try:
        import pyarrow  # noqa: F401  # pyright: ignore[reportUnusedImport]
    except ModuleNotFoundError as e:
        raise ImportError(
            "Parquet files need pyarrow: "
            + "pip install 'backbone-rigid-invariant[parquet]'"
        ) from e


class InvariantWriter:
    """Write the results of :func:`iter_invariants` as they arrive.

    Memory use stays flat whatever the number of entries:

    - A ``.csv`` path: one file, written in batches; the header comes first.
    - A ``.parquet`` path: one file with a row group per batch (needs
      pyarrow).
    - Any other path: a folder, created if needed, with one CSV per chain
      named ``<pdb_id>-<model_id>-<chain_id>.csv`` (see :func:`chain_labels`).
      A chain that repeats within one run, such as a second slice of a chain,
      gets the ``pdb_id`` ``<pdb_id>_2`` (``_3``, ...) and the file name that
      goes with it, instead of overwriting.

    Use it as a context manager, or call :meth:`close` at the end::

        with InvariantWriter(Path("out.parquet")) as writer:
            for result in iter_invariants(records):
                writer.write(result)

    :func:`save_invariants` does that and returns what failed.

    :param output: The file or folder.
    :param batch_rows: Rows collected before a batch is written to a file.
    :raises ImportError: A Parquet file is requested and pyarrow is missing.
    """

    def __init__(self, output: Path, batch_rows: int = 200_000) -> None:
        suffix = output.suffix.lower()
        self.output: Path = output
        self.kind: str = suffix if suffix in _TABLE_SUFFIXES else "folder"
        self.batch_rows: int = batch_rows
        self.rows: int = 0
        self.chains: int = 0
        self.files: int = 0
        self._batch: list[pd.DataFrame] = []
        self._batched_rows: int = 0
        self._columns: list[str] | None = None
        self._started: bool = False
        self._parquet: Any = None  # pyarrow.parquet.ParquetWriter
        self._labels: set[str] = set()  # chains written to the folder
        if self.kind == ".parquet":
            _require_pyarrow()
        if self.kind == "folder":
            output.mkdir(parents=True, exist_ok=True)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> InvariantWriter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def write(self, result: EntryInvariants) -> None:
        """Add the tables of one entry."""
        self._columns = result.columns
        self.chains += len(result.tables)
        self.rows += sum(len(table) for table in result.tables)
        if self.kind == "folder":
            for table in result.tables:
                self._write_chain(table)
            return
        self._batch += result.tables
        self._batched_rows += sum(len(table) for table in result.tables)
        if self._batched_rows >= self.batch_rows:
            self._flush()

    def _write_chain(self, table: pd.DataFrame) -> None:
        label, table = _distinct_chain(table, self._labels)
        table.to_csv(self.output / f"{label}.csv", index=False)
        self.files += 1

    def _flush(self) -> None:
        """Write the collected tables; the first batch brings the header."""
        columns = self._columns or []
        frame = (
            pd.concat(self._batch, ignore_index=True)
            if self._batch
            else pd.DataFrame(columns=columns)
        )
        if self.kind == ".csv":
            mode = "a" if self._started else "w"
            frame.to_csv(self.output, mode=mode, header=not self._started, index=False)
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq

            if self._parquet is None:
                self._parquet = pq.ParquetWriter(self.output, _arrow_schema(columns))
            if len(frame):
                table = pa.Table.from_pandas(
                    frame, schema=self._parquet.schema, preserve_index=False
                )
                self._parquet.write_table(table)
        self._started = True
        self.files = 1
        self._batch = []
        self._batched_rows = 0

    def close(self) -> None:
        """Write what is left; an output file without rows still gets its
        columns. Closing twice is harmless."""
        if self.kind == "folder":
            return
        if self._batch or not self._started:
            self._flush()
        if self._parquet is not None:
            self._parquet.close()
            self._parquet = None


def _arrow_schema(columns: list[str]) -> Any:
    """Arrow schema of an invariant table: text, int64 and float64 columns."""
    import pyarrow as pa

    types = dict.fromkeys(_STRING_COLUMNS, pa.string()) | dict.fromkeys(
        _INTEGER_COLUMNS, pa.int64()
    )
    return pa.schema([(column, types.get(column, pa.float64())) for column in columns])


def save_invariants(
    records: Iterable[Mapping[str, object] | str | Path],
    output: Path | str,
    invariant_type: InvariantType = "bri",
    n_process: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    """Compute the invariants of entries or chains, and write them as they come.

    :func:`iter_invariants` written by an :class:`InvariantWriter`, so that
    memory use stays flat whatever the number of entries; ``bri inv`` does
    this. For example, every polypeptide chain of a folder of structure
    files, one CSV per chain::

        save_invariants(list_structure_files(Path("pdbs/")), "inv/", "all")

    :param records: The records; see :func:`iter_invariants`.
    :param output: A ``.csv`` or ``.parquet`` file for all tables, or a
        folder, created if needed, with one CSV per chain; see
        :class:`InvariantWriter`.
    :param invariant_type: ``"bri"`` (default), ``"lai"`` or ``"all"``.
    :param n_process: Number of worker processes; ``1`` (default) computes in
        this process.
    :param progress: Show a progress bar.
    :return: What failed, as a table with :data:`FAILURE_COLUMNS`; ``bri inv``
        writes it to :func:`failures_path`.
    :raises ImportError: *output* is a Parquet file and pyarrow is missing.
    :raises ValueError: A record has no source, or *invariant_type* is
        unknown.
    """
    results = iter_invariants(records, invariant_type, n_process, progress)
    failures: list[dict[str, object]] = []
    with InvariantWriter(Path(output)) as writer:
        for result in results:
            writer.write(result)
            failures += result.failures
    logger.info(
        f"Saved the invariants of {writer.chains} chain(s), {writer.rows} rows, "
        + f"to {writer.output}"
    )
    return pd.DataFrame(failures).reindex(columns=FAILURE_COLUMNS)


# ─── Distance matrices, projections and plots ───────────────────────


def _natural_key(label: str) -> list[str | int]:
    """Sort key that orders the numbers inside labels by value."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", label)]


def distance_table_to_matrix(
    distance_table: pd.DataFrame,
    id_col1: str | None = None,
    id_col2: str | None = None,
    distance_col: str = "distance",
) -> pd.DataFrame:
    """Convert a long distance table into a symmetric distance matrix.

    By default, rows and columns are labelled by chain,
    ``"<pdb_id>-<model_id>-<chain_id>"`` (see :func:`chain_labels`), from the
    pair columns that :func:`~bri.invariant_compare.group_invariant_compare`
    writes. Pass *id_col1* and *id_col2* to label them by other columns.

    :param distance_table: Table of pairs, with the distance column named
        below.
    :param id_col1: Column naming the first member of each pair. Default
        ``None``: the chain label from ``pdb_id1``, ``model_id1`` and
        ``chain_id1``.
    :param id_col2: Column naming the second member of each pair. Default
        ``None``: the chain label from ``pdb_id2``, ``model_id2`` and
        ``chain_id2``.
    :param distance_col: Column name for the distance value. Default
        ``"distance"``.
    :return: A square, symmetric matrix with the labels as both row and
        column labels, in natural order (``2K4P-2-A`` before ``2K4P-10-A``).
        The diagonal is zero, and pairs missing from the table are NaN.
    :raises ValueError: Only one of *id_col1* and *id_col2* is given.
    """
    if (id_col1 is None) != (id_col2 is None):
        raise ValueError("Give both id_col1 and id_col2, or neither.")
    if id_col1 is None or id_col2 is None:
        first = chain_labels(distance_table, "1")
        second = chain_labels(distance_table, "2")
    else:
        first = distance_table[id_col1].astype(str)
        second = distance_table[id_col2].astype(str)

    ordered = sorted(set(first) | set(second), key=_natural_key)
    position = {label: i for i, label in enumerate(ordered)}
    rows = np.array([position[label] for label in first], dtype=np.intp)
    columns = np.array([position[label] for label in second], dtype=np.intp)
    distances = distance_table[distance_col].to_numpy(dtype=float)

    matrix = np.full((len(ordered), len(ordered)), np.nan)
    matrix[rows, columns] = distances
    matrix[columns, rows] = distances
    np.fill_diagonal(matrix, 0.0)
    return pd.DataFrame(matrix, index=ordered, columns=ordered)


def _load_invariant_data(
    data: pd.DataFrame | list[pd.DataFrame] | Path | str,
) -> pd.DataFrame:
    """Normalise the supported input types into one invariant DataFrame.

    :param data: A DataFrame, a list of DataFrames (which are concatenated),
        or the path of invariant tables (read by :func:`read_invariants`).
    :return: A single concatenated invariant DataFrame.
    """
    if isinstance(data, (str, Path)):
        return read_invariants(data)
    if isinstance(data, list):
        return pd.concat(data, ignore_index=True)
    return data


def compute_distance_matrix(
    data: pd.DataFrame | list[pd.DataFrame] | Path | str,
    output_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Calculate BRI distance matrices (Chebyshev and RMS).

    Accepts invariant data as a DataFrame, a list of DataFrames, or the path
    of invariant tables (see :func:`read_invariants`). Chains of different
    lengths cannot be compared by BRI, so each length group produces its own
    pair of matrices, labelled by chain (see :func:`distance_table_to_matrix`).

    :param data: Invariant DataFrame, list of DataFrames, or the path of
        invariant tables (see :func:`read_invariants`).
    :param output_dir: If given, save each matrix as
        ``distance_matrix_BRI_*.csv``. If ``None``, matrices are returned but
        not saved.
    :return: Mapping ``{filename: matrix}``, one entry per (metric,
        chain-length) group.
    """
    data = _load_invariant_data(data)
    if len(data) == 0:
        logger.warning("No invariant data found; cannot compute distance matrices.")
        return {}

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    matrices: dict[str, pd.DataFrame] = {}
    metrics = ["chebyshev", "rms"]
    for length, group in data.groupby("chain_length"):
        for metric in metrics:
            try:
                dist = group_invariant_compare(group, metric=metric)
            except Exception:
                logger.debug(
                    "Skipping %s metric for length %s (not enough data)",
                    metric,
                    length,
                )
                continue
            if dist is None or len(dist) == 0:
                continue
            matrix = distance_table_to_matrix(dist)
            filename = f"distance_matrix_BRI_{metric}_len{int(length)}.csv"
            matrices[filename] = matrix
            if output_dir is not None:
                matrix.to_csv(output_dir / filename)
                logger.info(f"Saved distance matrix: {filename}")
    return matrices


def compute_invariant_stats(
    data: pd.DataFrame,
    value_cols: list[str],
    group_col: str | list[str] | None = None,
) -> pd.DataFrame:
    """Compute per-chain mean and standard deviation of invariant columns.

    Groups the invariant data by *group_col* and computes the mean and
    standard deviation of each column in *value_cols*.

    :param data: Invariant DataFrame.
    :param value_cols: Columns to summarise.
    :param group_col: Column or columns identifying each group. Default
        ``None``: one group per chain, by the columns of :data:`CHAIN_KEYS`
        that *data* has.
    :return: One row per group: the group columns, then ``{col}_mean`` and
        ``{col}_std`` for every column summarised.
    """
    if group_col is None:
        group_col = [key for key in CHAIN_KEYS if key in data.columns]
    available = [c for c in value_cols if c in data.columns]
    stats = data.groupby(group_col)[available].agg(["mean", "std"]).reset_index()
    # Flatten the MultiIndex produced by .agg(["mean", "std"]).
    stats.columns = [f"{col}_{stat}" if stat else col for col, stat in stats.columns]
    return stats


def plot_invariant_scatter(
    data: pd.DataFrame,
    value_cols: list[str],
    group_col: str | list[str] | None = None,
    color: str = "steelblue",
    edge_color: str = "navy",
    figsize: tuple[float, float] | None = None,
):
    """Scatter-plot mean vs. standard deviation for each invariant column.

    Each point represents one chain. Tight clusters mark backbone regions that
    are consistent across chains (rigid); spread-out points mark regions that
    vary (flexible).

    :param data: Invariant DataFrame.
    :param value_cols: Columns to project (one scatter panel each).
    :param group_col: Column or columns identifying each point; see
        :func:`compute_invariant_stats`. Default ``None``: one point per
        chain.
    :param color: Fill colour of the scatter points.
    :param edge_color: Edge colour of the scatter points.
    :param figsize: Figure size; inferred from the panel count if ``None``.
    :return: The figure containing the scatter panels.
    """
    import matplotlib.pyplot as plt

    cols = [c for c in value_cols if c in data.columns]
    if not cols:
        raise ValueError("None of the requested columns are present in the data.")

    stats = compute_invariant_stats(data, cols, group_col)

    n = len(cols)
    n_cols = min(n, 3)
    n_rows = (n + n_cols - 1) // n_cols
    if figsize is None:
        figsize = (n_cols * 4.5, n_rows * 4)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)

    for idx, col in enumerate(cols):
        row, col_idx = divmod(idx, n_cols)
        ax = axes[row][col_idx]
        ax.scatter(
            stats[f"{col}_mean"],
            stats[f"{col}_std"],
            alpha=0.6,
            s=30,
            c=color,
            edgecolors=edge_color,
            linewidth=0.3,
        )
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("mean", fontsize=9)
        ax.set_ylabel("std (flexibility)", fontsize=9)
        ax.grid(alpha=0.2)

    # Hide any unused panels.
    for idx in range(n, n_rows * n_cols):
        row, col_idx = divmod(idx, n_cols)
        axes[row][col_idx].set_visible(False)

    fig.tight_layout()
    return fig


def scatter_projection(
    data: pd.DataFrame | list[pd.DataFrame] | Path | str,
    output_dir: Path | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Compute statistical summaries and scatter plots from invariant data.

    Accepts invariant data as a DataFrame, a list of DataFrames, or the path
    of invariant tables (see :func:`read_invariants`). Each chain is one
    row of the summaries and one point in the plots.

    :param data: Invariant DataFrame, list of DataFrames, or the path of
        invariant tables (see :func:`read_invariants`).
    :param output_dir: If given, save summary CSVs and scatter PNGs there,
        named ``<name>_BRI_proj.csv``, ``<name>_BRI_proj.png`` and the same
        for the LAI. If ``None``, the figures are returned instead of being
        saved.
    :param name: The prefix of the file names. Default: the name of the
        folder *data*, or of the file without its suffix; ``"invariants"``
        for tables.
    :return: Dict with keys ``"bri_stats"`` / ``"lai_stats"`` (summary
        :class:`~pandas.DataFrame` objects) and ``"bri_fig"`` / ``"lai_fig"``
        (matplotlib figures, present only when *output_dir* is ``None``).
    """
    import matplotlib.pyplot as plt

    if name is None and isinstance(data, (str, Path)):
        path = Path(data)
        name = path.name if path.is_dir() else path.stem
    elif name is None:
        name = "invariants"
    data = _load_invariant_data(data)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    for label, cols in [("BRI", BRI_COLUMNS), ("LAI", LAI_COLUMNS)]:
        available = [c for c in cols if c in data.columns]
        if not available:
            continue
        stats = compute_invariant_stats(data, available)
        results[f"{label.lower()}_stats"] = stats
        fig = plot_invariant_scatter(data, available)
        if output_dir is not None:
            stats.to_csv(output_dir / f"{name}_{label}_proj.csv", index=False)
            fig.savefig(output_dir / f"{name}_{label}_proj.png", dpi=300)
            plt.close(fig)
        else:
            results[f"{label.lower()}_fig"] = fig

    if output_dir is not None:
        logger.info(f"Saved projection CSVs and plots to {output_dir}")
    return results


def _apply_y_limits(ax, col: str):
    """Apply sensible y-axis limits based on invariant column type."""
    if col.startswith(("x(", "y(", "z(")):
        ax.set_ylim(-2.3, 2.3)
        ax.set_yticks([-2, -1, 0, 1, 2])
    elif col == "tau(CN)":
        ax.set_ylim(-10, 280)
        ax.set_yticks([0, 90, 180, 270])
    elif col.startswith("tau"):
        ax.set_ylim(-200, 200)
    elif col.startswith("angle"):
        ax.set_ylim(0, 180)
        ax.set_yticks([0, 45, 90, 135, 180])
    elif col.startswith("length"):
        ax.set_ylim(0, 2.5)
        ax.set_yticks([0, 1, 2])


def _unwrap_torsion(values: pd.Series | FloatArray, col: str):
    """Shift *tau(CN)* values below −90° by +360° to avoid the wrap-around."""
    values = values.copy()  # never mutate the caller's data
    if isinstance(values, pd.Series):
        values = values.to_numpy()

    if col == "tau(CN)":
        values[values < -90] += 360

    if len(values) == 0:
        return values

    first = values[0]
    if abs(first) < 1e-2:
        values[0] = np.nan

    return values


def _split_reference(reference: str) -> tuple[str, int | None, str | None]:
    """Split a trailing ``-<model>-<chain>`` or ``-<model>`` off a reference.

    Only a model number (with a chain after it, or at the end) is split off,
    so IDs with dashes such as ``AF-D3ZLC3-F1`` stay whole.

    :param reference: The reference as given, e.g. ``"1hho-1-A"``.
    :return: ``(source, model_id, chain_id)``; the IDs are ``None`` when the
        reference does not name them.
    """
    head, _, chain_id = reference.rpartition("-")
    source, _, model_id = head.rpartition("-")
    if source and model_id.isdigit() and chain_id:
        return source, int(model_id), chain_id
    if head and chain_id.isdigit():
        return head, int(chain_id), None
    return reference, None, None


def resolve_reference(
    reference: ProteinChain | str | Path | None,
    model_id: int | None = None,
    chain_id: str | None = None,
) -> ProteinChain | None:
    """Load the reference chain drawn by :func:`plot_invariant_curves`.

    *reference* is a :class:`~bri.structure.ProteinChain`, returned as is, or
    a structure that :meth:`ProteinEntry.load
    <bri.structure.ProteinEntry.load>` reads: a file path, a URL, or an ID
    such as ``6xpf``, ``AF_AFD3ZLC3F1`` or ``AF-D3ZLC3-F1``. Unless it is an
    existing file, it may end in ``-<model>-<chain>`` or ``-<model>``, as in
    ``1hho-1-A`` or ``AF-D3ZLC3-F1-1-A``.

    :param reference: The reference, or ``None`` for none.
    :param model_id: Model of the chain. Default: the model named in
        *reference*, else the first model.
    :param chain_id: Chain ID (``label_asym_id`` for mmCIF files). Default:
        the chain named in *reference*, else the first polypeptide chain of
        the model.
    :return: The chain, or ``None`` when *reference* is ``None``.
    :raises ValueError: The structure has no such polypeptide chain.
    """
    if reference is None or isinstance(reference, ProteinChain):
        return reference
    source = str(reference)
    named_model, named_chain = None, None
    if not Path(source).is_file():
        source, named_model, named_chain = _split_reference(source)
    model_id = named_model if model_id is None else model_id
    chain_id = named_chain if chain_id is None else chain_id

    chains = [c for c in ProteinEntry.load(source).chains if c.polypeptide]
    if model_id is None and chains:
        model_id = min(c.model_id for c in chains)
    for chain in chains:
        if chain.model_id == model_id and chain_id in (None, chain.chain_id):
            return chain
    listed = ", ".join(f"{c.model_id}-{c.chain_id}" for c in chains) or "none"
    raise ValueError(
        f"No polypeptide chain {chain_id or ''} in model {model_id} of {source!r}; "
        + f"its polypeptide chains (model-chain) are: {listed}."
    )


def _line_alpha(n_lines: int) -> float:
    """Opacity of the dataset lines: 0.15 for 20 lines, higher for fewer.

    The overlap of many faint lines shows where the chains agree; a few lines
    are drawn more strongly. The value stays between 0.03 and 0.8.
    """
    return float(np.clip(3 / max(n_lines, 1), 0.03, 0.8))


def plot_invariant_curves(
    data: pd.DataFrame | list[pd.DataFrame] | Path | str,
    columns: list[str],
    reference: ProteinChain | str | None = None,
    offset: int = 0,
    figsize: tuple[float, float] = (15, 8),
):
    """Overlay-plot invariant values along the residue sequence.

    Each chain in *data* is drawn as a thin gray line, more transparent the
    more chains there are. If a *reference* chain is provided it is overlaid
    as a red line with markers, making it easy to spot where the dataset
    deviates from the reference.

    :param data: Invariant DataFrame, list of DataFrames, or the path of
        invariant tables (see :func:`read_invariants`).
    :param columns: Invariant columns to plot (one subplot per column).
    :param reference: Reference chain: a :class:`ProteinChain`, or a file,
        URL or ID, optionally ending in ``-<model>-<chain>``; see
        :func:`resolve_reference`.
    :param offset: Residue-ID offset for aligning the reference.
    :param figsize: Figure size.
    :return: Matplotlib :class:`~matplotlib.figure.Figure`.
    """
    import matplotlib.pyplot as plt

    data = _load_invariant_data(data)
    available = [c for c in columns if c in data.columns]
    if not available:
        raise ValueError("None of the requested columns are present in the data.")

    # Group by chain so each is drawn as a separate gray line.
    chain_keys = [k for k in CHAIN_KEYS if k in data.columns]
    groups = (
        list(data.groupby(chain_keys, sort=False)) if chain_keys else [(None, data)]
    )
    max_len = max(g["residue_id"].max() for _, g in groups)

    fig, axes = plt.subplots(len(available), 1, figsize=figsize, sharex=True)
    if len(available) == 1:
        axes = [axes]

    # --- Dataset chains (gray) ---
    alpha = _line_alpha(len(groups))
    for _, group_df in groups:
        if "residue_id" in group_df.columns:
            residues = group_df["residue_id"].astype(int).tolist()
        else:
            residues = list(range(1, len(group_df) + 1))
        for i, col in enumerate(available):
            values = pd.to_numeric(group_df.get(col), errors="coerce")
            values = _unwrap_torsion(values, col)
            axes[i].plot(residues, values, color="grey", alpha=alpha, linewidth=0.3)

    # --- Reference (red) ---
    ref_chain = resolve_reference(reference)
    if ref_chain is not None:
        ref_inv = ref_chain.get_invariant("all")

        res_ids = ref_inv["residue_id"].astype(int)
        # Detect discontinuities in residue to draw separate segments.
        gap_positions = np.flatnonzero(res_ids.diff().fillna(0) > 1)
        segment_starts = [0, *gap_positions.tolist()]
        segment_ends = [*gap_positions.tolist(), len(ref_inv)]

        if offset:
            res_ids = res_ids - offset

        for i, col in enumerate(available):
            if col not in ref_inv.columns:
                continue
            values = pd.to_numeric(ref_inv[col], errors="coerce")
            values = _unwrap_torsion(values, col)
            for s, e in zip(segment_starts, segment_ends):
                axes[i].plot(
                    res_ids.iloc[s:e],
                    values[s:e],
                    color="darkred",
                    linewidth=1.2,
                    marker="o",
                    markersize=1.7,
                )
        max_len = int(max(max_len, res_ids.max()))

    # --- Formatting ---
    for i, col in enumerate(available):
        axes[i].set_xlim(-1, max_len + 2)
        axes[i].set_ylabel(col, fontsize=9)
        _apply_y_limits(axes[i], col)
        axes[i].set_xticks(list(range(1, max_len, 10)))
        axes[i].grid(alpha=0.3)

    axes[-1].set_xlabel("Residue number")
    fig.tight_layout()
    return fig


def comparison_plots(
    data: pd.DataFrame | list[pd.DataFrame] | Path | str,
    output_dir: Path | None = None,
    reference: ProteinChain | str | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    """Generate BRI and LAI comparison-curve plots.

    For each invariant type present in *data*, overlays every chain as a
    gray line and (optionally) a reference chain as a red line.

    :param data: Invariant DataFrame, list of DataFrames, or the path of
        invariant tables (see :func:`read_invariants`).
    :param output_dir: If given, save ``BRI_comparison.png`` and
        ``LAI_comparison.png`` there.  If ``None``, figures are returned.
    :param reference: Reference chain for overlay; see
        :func:`resolve_reference`. It is loaded once for both plots.
    :param offset: Residue-ID offset for the reference.
    :return: Dict ``{"bri": fig, "lai": fig}`` (only when *output_dir* is
        ``None``).
    """
    import matplotlib.pyplot as plt

    data = _load_invariant_data(data)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    reference_chain = resolve_reference(reference)

    results: dict[str, Any] = {}

    for label, cols in [("BRI", BRI_COLUMNS), ("LAI", LAI_COLUMNS)]:
        available = [c for c in cols if c in data.columns]
        if not available:
            continue
        fig = plot_invariant_curves(data, available, reference_chain, offset)
        if output_dir is not None:
            fig.savefig(output_dir / f"{label}_comparison.png", dpi=300)
            plt.close(fig)
            logger.info(f"Saved {label}_comparison.png")
        else:
            results[label.lower()] = fig

    return results
