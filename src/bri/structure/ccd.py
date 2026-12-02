# -*- coding = utf-8 -*-
"""The Chemical Component Dictionary (CCD): the bonds inside each component.

bri keeps its own copy of the wwPDB CCD (:data:`CCD_URL`): every component,
released or obsolete, with its ``chem_comp`` record and the bonds between its
atoms, with their orders and aromatic flags. :func:`build_ccd`
(``bri fetch ccd``) builds it as compact NumPy arrays, shipped as
``bri/data/ccd.npz``, which load in a fraction of a second. ``$BRI_CCD`` or
:func:`set_ccd_path` select another file, e.g. a newer build.
"""

from __future__ import annotations

import datetime
import email.utils
import gzip
import io
import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import TextIO
from urllib.parse import urlsplit

import numpy as np
import numpy.typing as npt
import tqdm
from biotite.structure.io.pdbx import CIFCategory, CIFFile

from .remote import fetch_with_retry, timeout

__all__ = [
    "AMINO_ACID_TYPES",
    "CCD_ENV",
    "CCD_URL",
    "NUCLEOTIDE_TYPES",
    "amino_acid_names",
    "aromatic_bonds",
    "build_ccd",
    "ccd_info",
    "ccd_path",
    "export_csv",
    "nucleotide_names",
    "residue_bonds",
    "set_ccd_path",
]

#: The wwPDB Chemical Component Dictionary, updated every week.
CCD_URL = "https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz"

#: Environment variable that names the CCD file to use instead of the packaged
#: snapshot.
CCD_ENV = "BRI_CCD"

#: Layout version of the files that :func:`build_ccd` writes.
CCD_FORMAT = 1

#: The ``chem_comp.type`` values of amino acids, in lower case, as in biotite's
#: ``filter_amino_acids``.
AMINO_ACID_TYPES: frozenset[str] = frozenset(
    {
        "d-beta-peptide, c-gamma linking",
        "d-gamma-peptide, c-delta linking",
        "d-peptide cooh carboxy terminus",
        "d-peptide nh3 amino terminus",
        "d-peptide linking",
        "l-beta-peptide, c-gamma linking",
        "l-gamma-peptide, c-delta linking",
        "l-peptide cooh carboxy terminus",
        "l-peptide nh3 amino terminus",
        "l-peptide linking",
        "peptide linking",
    }
)

#: The ``chem_comp.type`` values of nucleotides, in lower case, as in biotite's
#: ``filter_nucleotides``.
NUCLEOTIDE_TYPES: frozenset[str] = frozenset(
    {
        "dna oh 3 prime terminus",
        "dna oh 5 prime terminus",
        "dna linking",
        "l-dna linking",
        "l-rna linking",
        "rna oh 3 prime terminus",
        "rna oh 5 prime terminus",
        "rna linking",
    }
)

# chem_comp items kept for every component, and the npz arrays they become.
_COMPONENT_ITEMS = {
    "id": "comp_id",
    "type": "type",
    "one_letter_code": "one_letter_code",
    "pdbx_release_status": "release_status",
    "pdbx_modified_date": "modified_date",
}
# chem_comp_bond columns kept for every bond.
_BOND_COLUMNS = ("atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag")

# The file set with set_ccd_path(); None: $BRI_CCD or the packaged snapshot.
_path_override: Path | None = None


# -- Building ------------------------------------------------------------------


def build_ccd(
    output: str | Path | None = None,
    source: str | Path = CCD_URL,
    progress: bool = False,
) -> dict[str, object]:
    """Build bri's copy of the CCD from the wwPDB file.

    Every component is kept, released or obsolete, with its ``chem_comp``
    record and all its ``chem_comp_bond`` rows in CCD order. A download goes
    to a temporary file next to *output*, and the result is written under a
    temporary name and then renamed, so readers never see a partial file.
    Building from the wwPDB file takes a few minutes and a few hundred MB.

    :param output: The ``.npz`` file to write; default :func:`ccd_path`, the
        file bri uses. Its folder must exist.
    :param source: URL of the CCD (default :data:`CCD_URL`) or a local ``.cif``
        or ``.cif.gz`` copy.
    :param progress: Whether to show progress bars.
    :return: The snapshot information, as :func:`ccd_info` reports it.
    :raises ValueError: The source holds no component, a component appears
        twice, or a data block has no ``chem_comp.id``.
    :raises OSError: The download or reading a file fails.
    """
    target = ccd_path() if output is None else Path(output)
    source_text = str(source)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        if "://" in source_text:
            path, modified = _download(source_text, Path(scratch), progress)
        else:
            path = Path(source)
            stamp = path.stat().st_mtime
            modified = datetime.datetime.fromtimestamp(stamp, datetime.timezone.utc)
        arrays = _parse(path, progress)

    modified_dates = np.char.decode(
        arrays["modified_date"].astype(np.bytes_, copy=False), "utf-8"
    ).tolist()
    dates = [d for d in modified_dates if d[:1].isdigit()]
    info = {
        "format": CCD_FORMAT,
        "source": source_text,
        "source_modified": modified.isoformat(timespec="seconds"),
        "built": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "components": len(arrays["comp_id"]),
        "bonds": int(arrays["bond_start"][-1]),
        "newest_component": max(dates, default=""),
    }
    partial = target.with_name(f".{target.name}.partial")
    try:
        with open(partial, "wb") as handle:
            np.savez_compressed(handle, info=np.array(json.dumps(info)), **arrays)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    if target.resolve() == ccd_path().resolve():
        _clear_caches()
    return info


def _download(url: str, folder: Path, progress: bool) -> tuple[Path, datetime.datetime]:
    """Download *url* into *folder*.

    :return: The file and the time the server says it last changed.
    """
    from requests import get

    response = fetch_with_retry(lambda: get(url, stream=True, timeout=timeout()), url)
    path = folder / (Path(urlsplit(url).path).name or "components.cif.gz")
    size = int(response.headers.get("Content-Length", 0)) or None
    with (
        response,
        open(path, "wb") as handle,
        tqdm.tqdm(
            total=size, unit="B", unit_scale=True, desc="Download", disable=not progress
        ) as bar,
    ):
        for chunk in response.iter_content(chunk_size=1 << 20):
            _ = handle.write(chunk)
            _ = bar.update(len(chunk))
    header = response.headers.get("Last-Modified")
    if header:
        modified = email.utils.parsedate_to_datetime(header)
    else:
        modified = datetime.datetime.now(datetime.timezone.utc)
    return path, modified


def _blocks(handle: TextIO) -> Iterator[str]:
    """Split CIF text into the text of its data blocks, as biotite does."""
    lines: list[str] = []
    for line in handle:
        if line.startswith("data_") and lines:
            yield "".join(lines)
            lines = []
        lines.append(line)
    if lines:
        yield "".join(lines)


def _item(category: CIFCategory, name: str) -> str:
    """One value of a single-row category; ``"?"`` when it is absent."""
    return str(category[name].as_item()) if name in category else "?"


def _encode(values: npt.ArrayLike) -> npt.NDArray[np.bytes_]:
    """Text as a fixed-width UTF-8 byte array, compact on disk and in memory."""
    return np.char.encode(np.asarray(values, dtype=str), "utf-8")


def _parse(path: Path, progress: bool) -> dict[str, npt.NDArray[np.generic]]:
    """Read every component of a CCD file into the arrays of bri's format."""
    opener = gzip.open if path.suffix == ".gz" else open
    items: dict[str, list[str]] = {key: [] for key in _COMPONENT_ITEMS}
    names: list[str] = []
    bonds: list[tuple[npt.NDArray[np.str_], ...]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for text in tqdm.tqdm(
            _blocks(handle), desc="Components", unit="", disable=not progress
        ):
            block = CIFFile.read(io.StringIO(text)).block
            chem_comp = block.get("chem_comp")
            if chem_comp is None or "id" not in chem_comp:
                raise ValueError(
                    f"A data block of {path} has no chem_comp.id: {text[:40]!r}"
                )
            for key in items:
                items[key].append(_item(chem_comp, key))
            names.append(_item(chem_comp, "name"))
            table = block.get("chem_comp_bond")
            columns = []
            for column in _BOND_COLUMNS:
                if table is None:
                    values = np.array([], dtype=str)
                elif column in table:
                    values = table[column].as_array().astype(str)
                else:  # bonds without the aromatic flag are not aromatic
                    values = np.full(table.row_count, "N")
                columns.append(values)
            bonds.append(tuple(columns))

    comp_ids = np.array(items["id"], dtype=str)
    if not len(comp_ids):
        raise ValueError(f"{path} holds no component")
    unique, counts = np.unique(comp_ids, return_counts=True)
    if (counts > 1).any():
        raise ValueError(f"Components listed twice in {path}: {unique[counts > 1][:5]}")
    order = np.argsort(comp_ids, kind="stable")
    bonds = [bonds[i] for i in order]
    bond_counts = np.array([len(columns[0]) for columns in bonds], dtype=np.int64)
    encoded_names = [names[i].encode("utf-8") for i in order]

    arrays: dict[str, npt.NDArray[np.generic]] = {
        array: _encode(np.array(items[item], dtype=str)[order])
        for item, array in _COMPONENT_ITEMS.items()
    }
    arrays["name_blob"] = np.frombuffer(b"".join(encoded_names), dtype=np.uint8)
    arrays["name_start"] = np.concatenate(
        [[0], np.cumsum([len(name) for name in encoded_names])]
    ).astype(np.int64)
    arrays["bond_start"] = np.concatenate([[0], np.cumsum(bond_counts)]).astype(
        np.int64
    )
    for i, column in enumerate(("atom_id_1", "atom_id_2", "value_order")):
        arrays[column] = _encode(np.concatenate([columns[i] for columns in bonds]))
    flags = np.concatenate([columns[3] for columns in bonds])
    arrays["aromatic"] = flags == "Y"
    return arrays


# -- Reading -------------------------------------------------------------------


@dataclass(frozen=True)
class _Ccd:
    """The arrays of a CCD file that lookups need."""

    path: Path
    info: dict[str, object]
    comp_id: npt.NDArray[np.bytes_]
    type: npt.NDArray[np.bytes_]
    bond_start: npt.NDArray[np.int64]
    atom_id_1: npt.NDArray[np.bytes_]
    atom_id_2: npt.NDArray[np.bytes_]
    value_order: npt.NDArray[np.bytes_]
    aromatic: npt.NDArray[np.bool_]


def ccd_path() -> Path:
    """The CCD file bri uses.

    :return: The file given to :func:`set_ccd_path`, else the one named by
        ``$BRI_CCD`` (:data:`CCD_ENV`), else the snapshot shipped with bri.
    """
    if _path_override is not None:
        return _path_override
    named = os.environ.get(CCD_ENV)
    if named:
        return Path(named)
    return Path(str(files("bri.data").joinpath("ccd.npz")))


def set_ccd_path(path: str | Path | None) -> None:
    """Use another CCD file in this process, e.g. a newer build.

    Lookups already made are forgotten. Worker processes started afterwards
    with ``fork`` inherit the choice; others read ``$BRI_CCD``.

    :param path: A file that :func:`build_ccd` wrote; ``None`` goes back to
        ``$BRI_CCD`` or the packaged snapshot.
    """
    global _path_override
    _path_override = None if path is None else Path(path)
    _clear_caches()


@lru_cache(maxsize=1)
def _load() -> _Ccd:
    """Load the arrays of the CCD file bri uses (once per process)."""
    path = ccd_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"No CCD file at {path}; build one with 'bri fetch ccd'."
        )
    with np.load(path, allow_pickle=False) as npz:
        info = json.loads(str(npz["info"]))
        if info.get("format") != CCD_FORMAT:
            raise ValueError(
                f"{path} has CCD format {info.get('format')!r}, but bri reads "
                + f"format {CCD_FORMAT}; rebuild it with 'bri fetch ccd'."
            )
        return _Ccd(
            path,
            info,
            npz["comp_id"],
            npz["type"],
            npz["bond_start"],
            npz["atom_id_1"],
            npz["atom_id_2"],
            npz["value_order"],
            npz["aromatic"],
        )


def _clear_caches() -> None:
    _load.cache_clear()
    residue_bonds.cache_clear()
    aromatic_bonds.cache_clear()
    amino_acid_names.cache_clear()
    nucleotide_names.cache_clear()


def ccd_info() -> dict[str, object]:
    """What the CCD file bri uses holds and where it comes from.

    :return: ``path``, ``source`` (URL or file), ``source_modified`` (when the
        source last changed), ``built``, ``components``,
        ``bonds`` and ``newest_component`` (the latest
        ``pdbx_modified_date``).
    """
    ccd = _load()
    return {"path": str(ccd.path), **ccd.info}


def _bond_range(ccd: _Ccd, name: str) -> tuple[int, int] | None:
    """Where the bonds of component *name* are in the bond arrays of *ccd*.

    :return: ``(start, end)``, or ``None`` for a name the CCD does not have.
    """
    key = name.encode("utf-8")
    i = int(np.searchsorted(ccd.comp_id, key))
    if i == len(ccd.comp_id) or ccd.comp_id[i] != key:
        return None
    return int(ccd.bond_start[i]), int(ccd.bond_start[i + 1])


@lru_cache(maxsize=None)
def residue_bonds(name: str) -> tuple[tuple[str, str, str], ...] | None:
    """The bonds inside one component, in CCD order.

    :param name: Component (residue) name, e.g. ``"MSE"``.
    :return: ``(atom1, atom2, order)`` triples with the CCD bond orders
        (``"SING"``, ``"DOUB"``, ...); empty for components without bonds,
        such as metal ions; ``None`` for a name the CCD does not have (a
        component newer than the file, or not a CCD name).
    """
    ccd = _load()
    bounds = _bond_range(ccd, name)
    if bounds is None:
        return None
    start, end = bounds
    return tuple(
        zip(
            np.char.decode(ccd.atom_id_1[start:end], "utf-8").tolist(),
            np.char.decode(ccd.atom_id_2[start:end], "utf-8").tolist(),
            np.char.decode(ccd.value_order[start:end], "utf-8").tolist(),
        )
    )


@lru_cache(maxsize=None)
def aromatic_bonds(name: str) -> tuple[tuple[str, str], ...] | None:
    """The bonds inside one component that the CCD flags aromatic, in CCD order.

    The flag is ``chem_comp_bond.pdbx_aromatic_flag``; a bond without it is
    not aromatic.

    :param name: Component (residue) name, e.g. ``"PHE"``.
    :return: ``(atom1, atom2)`` pairs, the aromatic ones among
        :func:`residue_bonds`; empty for components without aromatic bonds;
        ``None`` for a name the CCD does not have.
    """
    ccd = _load()
    bounds = _bond_range(ccd, name)
    if bounds is None:
        return None
    start, end = bounds
    rows = start + np.flatnonzero(ccd.aromatic[start:end])
    return tuple(
        zip(
            np.char.decode(ccd.atom_id_1[rows], "utf-8").tolist(),
            np.char.decode(ccd.atom_id_2[rows], "utf-8").tolist(),
        )
    )


def _names_of_types(types: frozenset[str]) -> tuple[str, ...]:
    ccd = _load()
    lower = np.char.lower(np.char.decode(ccd.type, "utf-8"))
    members = np.isin(lower, list(types))
    return tuple(np.char.decode(ccd.comp_id[members], "utf-8").tolist())


@lru_cache(maxsize=1)
def amino_acid_names() -> tuple[str, ...]:
    """Names of the amino-acid components (types in :data:`AMINO_ACID_TYPES`)."""
    return _names_of_types(AMINO_ACID_TYPES)


@lru_cache(maxsize=1)
def nucleotide_names() -> tuple[str, ...]:
    """Names of the nucleotide components (types in :data:`NUCLEOTIDE_TYPES`)."""
    return _names_of_types(NUCLEOTIDE_TYPES)


def export_csv(directory: str | Path) -> tuple[Path, Path]:
    """Write the CCD bri uses as two readable tables.

    ``components.csv`` has a row per component: ``id``, ``name``, ``type``,
    ``one_letter_code``, ``release_status``, ``modified_date`` and its number
    of ``bonds``. ``bonds.csv`` has a row per bond, in CCD order: ``comp_id``,
    ``atom_id_1``, ``atom_id_2``, ``value_order`` and ``aromatic`` (``Y`` or
    ``N``). Read them with ``keep_default_na=False``: ``NA`` is an atom name
    (sodium), not a missing value.

    :param directory: Folder for the two files; created if needed.
    :return: The paths of ``components.csv`` and ``bonds.csv``.
    """
    import pandas as pd

    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(_load().path, allow_pickle=False) as npz:
        arrays = {key: npz[key] for key in npz.files if key != "info"}

    def text(key: str) -> npt.NDArray[np.str_]:
        return np.char.decode(arrays[key], "utf-8")

    blob = arrays["name_blob"].tobytes()
    starts = arrays["name_start"].tolist()
    names = [blob[a:b].decode("utf-8") for a, b in zip(starts[:-1], starts[1:])]
    counts = np.diff(arrays["bond_start"])
    components = pd.DataFrame(
        {
            "id": text("comp_id"),
            "name": names,
            "type": text("type"),
            "one_letter_code": text("one_letter_code"),
            "release_status": text("release_status"),
            "modified_date": text("modified_date"),
            "bonds": counts,
        }
    )
    bonds = pd.DataFrame(
        {
            "comp_id": np.repeat(text("comp_id"), counts),
            "atom_id_1": text("atom_id_1"),
            "atom_id_2": text("atom_id_2"),
            "value_order": text("value_order"),
            "aromatic": np.where(arrays["aromatic"], "Y", "N"),
        }
    )
    paths = folder / "components.csv", folder / "bonds.csv"
    components.to_csv(paths[0], index=False)
    bonds.to_csv(paths[1], index=False)
    return paths
