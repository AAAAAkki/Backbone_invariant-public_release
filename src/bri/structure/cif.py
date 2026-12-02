# -*- coding = utf-8 -*-
"""Reading mmCIF and BinaryCIF files: the atom columns, the chain metadata
and the connections declared in ``struct_conn``."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

import msgpack
import numpy as np
from biotite import DeserializationError, InvalidFileError
from biotite.structure.io.pdbx import (
    BinaryCIFBlock,
    BinaryCIFData,
    BinaryCIFFile,
    CIFBlock,
    CIFFile,
)

from bri.base.math_base import DataArray, StrArray

from .remote import AFDB_ID, fetch_with_retry, remote_url, timeout
from .util import CIF_COLUMNS, COLUMN_MAP, LEGACY_COLUMNS, LINK_TYPES, is_id

__all__ = [
    "asym_entity_info",
    "cif_atom_data",
    "cif_chain_ids",
    "load_cif_block",
    "parse_disulfide_conns",
    "parse_struct_conn_links",
]

LOGGER = logging.getLogger(__name__)


def asym_entity_info(
    block: BinaryCIFBlock | CIFBlock,
) -> dict[str, tuple[int, bool, str]]:
    """Map every ``label_asym_id`` to ``(entity_id, polypeptide, entity_type)``.

    The entity of each asym unit comes from ``struct_asym``. ``entity_type``
    is the polymer type from ``entity_poly`` (e.g. ``"polypeptide(L)"``) when
    the entity is a polymer, otherwise the generic ``entity.type``
    (``"non-polymer"``, ``"water"``, ``"branched"``); ``polypeptide`` is true
    when that type starts with ``"polypeptide"``.

    Built once per block so that loading many chains does not re-read the
    metadata tables.

    :param block: Parsed text or binary CIF block.
    :return: The mapping; empty when ``entity`` or ``struct_asym`` is missing.
    """
    entity_cat = block.get("entity", None)
    struct_asym_cat = block.get("struct_asym", None)
    if entity_cat is None or struct_asym_cat is None:
        return {}

    def by_entity(ids: Any, values: Any) -> dict[int, str]:
        # Entity IDs are integers; unparsable IDs (e.g. "?") are skipped and
        # the first row of a repeated ID wins.
        table: dict[int, str] = {}
        for key, value in zip(ids.as_array().tolist(), values.as_array().tolist()):
            try:
                _ = table.setdefault(int(key), str(value))
            except (ValueError, TypeError):
                continue
        return table

    generic_types = by_entity(entity_cat["id"], entity_cat["type"])
    polymer_types: dict[int, str] = {}
    entity_poly_cat = block.get("entity_poly", None)
    if entity_poly_cat is not None:
        polymer_types = by_entity(entity_poly_cat["entity_id"], entity_poly_cat["type"])

    info: dict[str, tuple[int, bool, str]] = {}
    asym_ids = struct_asym_cat["id"].as_array().tolist()
    asym_entity_ids = struct_asym_cat["entity_id"].as_array().tolist()
    for asym_id, raw_entity_id in zip(asym_ids, asym_entity_ids):
        try:
            entity_id = int(raw_entity_id)
        except (ValueError, TypeError):
            continue
        entity_type = polymer_types.get(entity_id) or generic_types.get(entity_id, "")
        polypeptide = entity_type.startswith("polypeptide")
        info[str(asym_id)] = (entity_id, polypeptide, entity_type)
    return info


def cif_chain_ids(
    chain_atoms: dict[str, DataArray],
    chain_id: str,
    asym_info: dict[str, tuple[int, bool, str]],
) -> tuple[int, str]:
    """Return ``(entity_id, auth_chain_id)`` of one chain.

    Both are read from the chain's first atom (``label_entity_id``,
    ``auth_asym_id``). When a file lacks them, the entity falls back to the
    ``struct_asym`` table (see :func:`asym_entity_info`) and then to ``0``,
    and the author chain ID falls back to *chain_id*.

    :param chain_atoms: Atom columns of one chain, as from
        :func:`cif_atom_data`.
    :param chain_id: Label chain ID (``label_asym_id``) of the chain.
    :param asym_info: Result of :func:`asym_entity_info` for the block.
    :return: The entity ID and the author chain ID.
    """
    entity_id: int | None = None
    entities = chain_atoms.get("entity_id")
    if entities is not None and len(entities):
        try:
            entity_id = int(entities[0])
        except (ValueError, TypeError):  # e.g. "." in PyMOL-written files
            entity_id = None
    if entity_id is None:
        entity_id = asym_info.get(chain_id, (0, False, ""))[0]

    authors = chain_atoms.get("auth_chain_id")
    auth_chain_id = (
        str(authors[0]) if authors is not None and len(authors) else chain_id
    )
    return entity_id, auth_chain_id


def cif_atom_data(
    block: BinaryCIFBlock | CIFBlock, source: str | Path, polymer: bool = True
) -> dict[str, DataArray]:
    """Extract validated atom columns for entry and chain loading.

    Polymer atoms are those with a ``label_seq_id``; their ``residue_id`` is
    that number. Non-polymer atoms (ligands, ions, waters, branched
    carbohydrates) have none, so their ``residue_id`` is the author number
    ``auth_seq_id``. Only the selected kind of atom is validated.

    :param block: Parsed text or binary CIF block.
    :param source: Source description used in parse errors.
    :param polymer: ``True`` (default) for polymer atoms, ``False`` for
        non-polymer atoms. Without an ``auth_seq_id`` column non-polymer atoms
        cannot be told apart, so none are returned and a warning is logged.
    :return: Equal-length arrays with numeric atom fields and integer model IDs.
    :raises InvalidFileError: Required atom data cannot be decoded or validated.
    """
    try:
        category = block.get("atom_site", None)
    except DeserializationError as e:
        raise InvalidFileError(f"Invalid atom_site in {source!r}: {e}") from e
    if category is None:
        raise InvalidFileError(f"No atom_site category in {source!r}")

    required = (
        "label_asym_id",
        "label_seq_id",
        "label_comp_id",
        "label_atom_id",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    )
    missing = [col for col in required if col not in category]
    if missing:
        raise InvalidFileError(
            f"Missing atom_site columns in {source!r}: {', '.join(missing)}"
        )

    atom_data: dict[str, DataArray] = {}
    for col, key in COLUMN_MAP.items():
        if key not in LEGACY_COLUMNS and col not in CIF_COLUMNS:
            continue
        if col in category:
            try:
                column = category[col]
                # label_seq_id is read as text so that missing values come
                # back as "." / "?" for BinaryCIF too. For an integer column,
                # biotite's as_array() ignores the mask and returns the
                # placeholder numbers stored for the masked rows.
                if col == "label_seq_id":
                    atom_data[key] = column.as_array(str)
                else:
                    atom_data[key] = column.as_array()
            except (DeserializationError, InvalidFileError, ValueError) as e:
                raise InvalidFileError(
                    f"Invalid atom_site.{col} in {source!r}: {e}"
                ) from e

    if atom_data["residue_id"].ndim != 1:
        raise InvalidFileError(
            f"Inconsistent atom_site column 'residue_id' in {source!r}"
        )
    n_atoms = len(atom_data["residue_id"])
    for col, values in atom_data.items():
        if values.ndim != 1 or len(values) != n_atoms:
            raise InvalidFileError(
                f"Inconsistent atom_site column {col!r} in {source!r}"
            )
    if "model_id" not in atom_data:
        atom_data["model_id"] = np.ones(n_atoms, dtype=np.int64)

    # A missing label_seq_id ("." inapplicable, "?" unknown) marks a
    # non-polymer atom (ligand, ion, water), not a parse failure.
    seq_ids = atom_data["residue_id"].astype(str)
    is_polymer = (seq_ids != ".") & (seq_ids != "?")
    keep = is_polymer if polymer else ~is_polymer
    atom_data = {key: values[keep] for key, values in atom_data.items()}

    # Residue numbers: label_seq_id for polymers; non-polymers only have the
    # author numbering. Every kept value must be an integer.
    if polymer:
        number_column, numbers = "label_seq_id", seq_ids[keep]
    else:
        number_column, numbers = "auth_seq_id", atom_data.get("auth_residue_id")
        if numbers is None:
            if keep.any():
                LOGGER.warning(
                    "No atom_site.auth_seq_id in %r: non-polymer atoms are not loaded.",
                    source,
                )
            return {key: values[:0] for key, values in atom_data.items()}
    try:
        atom_data["residue_id"] = numbers.astype(np.int64)
    except (ValueError, TypeError, OverflowError) as e:
        raise InvalidFileError(
            f"Invalid atom_site.{number_column} in {source!r}: {e}"
        ) from e
    for col, dtype in (
        ("id", np.int64),
        ("x", np.float64),
        ("y", np.float64),
        ("z", np.float64),
        ("occupancy", np.float64),
        ("B_iso_or_equiv", np.float64),
    ):
        if col not in atom_data:
            continue
        try:
            atom_data[col] = atom_data[col].astype(dtype, copy=False)
        except (ValueError, TypeError, OverflowError) as e:
            raise InvalidFileError(
                f"Invalid numeric atom_site column {col!r} in {source!r}: {e}"
            ) from e
        if col in ("x", "y", "z") and not np.isfinite(atom_data[col]).all():
            raise InvalidFileError(
                f"Non-finite coordinates in atom_site column {col!r} of {source!r}"
            )

    models = atom_data["model_id"]
    for value in dict.fromkeys(models):
        try:
            model_id = int(value)
        except (ValueError, TypeError, OverflowError) as e:
            raise InvalidFileError(f"Invalid model ID {value!r} in {source!r}") from e
        if isinstance(value, (float, np.floating)) and value != model_id:
            raise InvalidFileError(f"Invalid model ID {value!r} in {source!r}")
        if model_id < 1:
            raise InvalidFileError(
                f"Model ID must be positive in {source!r}, got {model_id}"
            )
    try:
        atom_data["model_id"] = models.astype(np.int64, copy=False)
    except (ValueError, TypeError, OverflowError) as e:
        raise InvalidFileError(f"Invalid model IDs in {source!r}: {e}") from e
    return atom_data


def _fill_empty_string_tables(unpacked: dict[str, Any]) -> None:
    """Make all-masked BinaryCIF text columns decodable by biotite 1.2.0.

    BinaryCIF stores a text column with a ``StringArray`` encoding: a table of
    the distinct strings plus one table index per row, where masked rows (the
    mmCIF values ``.`` and ``?``) get index ``-1``. When *every* row is masked,
    the RCSB model server writes an empty table, e.g. for ``label_alt_id`` of
    a structure without alternate locations. biotite < 1.5 looks index ``-1``
    up in that empty table, raises ``IndexError``, and the whole file is
    rejected.

    This gives each such column a one-entry table (``"."``). Masked rows still
    decode to ``"."`` or ``"?"`` through the column mask, and no present value
    can change, because no row of a valid file can refer to an empty table.

    The content is modified in place. Remove this workaround once Python 3.10
    support is dropped and biotite >= 1.5 (which decodes these columns) is
    required.

    :param unpacked: Raw BinaryCIF content as returned by
        :func:`msgpack.unpackb`.
    """

    def dicts(value: Any) -> list[dict[str, Any]]:
        # Skip malformed content here; biotite rejects it with a proper error.
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, dict)]

    for block in dicts(unpacked.get("dataBlocks")):
        for category in dicts(block.get("categories")):
            for column in dicts(category.get("columns")):
                data = column.get("data")
                encodings = data.get("encoding") if isinstance(data, dict) else None
                for encoding in dicts(encodings):
                    if encoding.get("kind") != "StringArray":
                        continue
                    if encoding.get("stringData") != "":
                        continue
                    # An empty stringData can still hold empty strings ("")
                    # when there are several offsets; only an offset list of
                    # length <= 1 means a table without any entry.
                    offsets = BinaryCIFData.deserialize(
                        {
                            "data": encoding["offsets"],
                            "encoding": encoding["offsetEncoding"],
                        }
                    ).array
                    if len(offsets) > 1:
                        continue
                    encoding["stringData"] = "."
                    encoding["offsets"] = np.array([0, 1], dtype="<i4").tobytes()
                    # ByteArray type 3 is little-endian int32 in BinaryCIF.
                    encoding["offsetEncoding"] = [{"kind": "ByteArray", "type": 3}]


@lru_cache(maxsize=128)
def load_cif_block(path_or_id: str | Path) -> tuple[BinaryCIFBlock | CIFBlock, str]:
    """Load one mmCIF block from a local path, HTTP(S) URL, or ID (cached).

    IDs are PDB IDs, extended PDB IDs, RCSB IDs of computed structure models
    and AlphaFold DB IDs; see :func:`remote_url`. The entry ID returned is
    the file name without its suffix for paths and URLs, and the ID itself
    for IDs, in upper case.

    Explicit paths are never treated as remote IDs when missing. Network and
    filesystem exceptions retain their types; malformed CIF/BCIF data raises
    :class:`biotite.InvalidFileError` with the source and original cause.
    A source that is neither a string nor a :class:`~pathlib.Path` raises
    :class:`TypeError`.
    """
    from requests import HTTPError, get

    if not isinstance(cast(object, path_or_id), (str, Path)):
        raise TypeError("path_or_id must be a string or Path")
    source = str(path_or_id)
    if not source.strip():
        raise ValueError("path_or_id must not be empty")

    parsed = urlsplit(source)
    if parsed.scheme in ("http", "https"):
        if not parsed.hostname:
            raise ValueError(f"Invalid CIF URL: {source!r}")
        suffix = Path(parsed.path).suffix.lower()
        pdb_id = Path(parsed.path).stem.upper()
        content = fetch_with_retry(
            lambda: get(source, timeout=timeout()), source
        ).content
    elif "://" in source:
        raise ValueError(f"Unsupported CIF URL scheme: {parsed.scheme!r}")
    else:
        path = Path(source)
        if path.exists():
            if path.is_dir():
                raise IsADirectoryError(
                    f"Expected a CIF file, got a directory: {source}"
                )
            suffix = path.suffix.lower()
            pdb_id = path.stem.upper()
            content = path.read_bytes()
        elif isinstance(path_or_id, Path) or not is_id(source):
            raise FileNotFoundError(f"CIF file does not exist: {source}")
        else:
            url = remote_url(source)
            pdb_id = source.upper()
            suffix = Path(urlsplit(url).path).suffix.lower()
            try:
                content = fetch_with_retry(
                    lambda: get(url, timeout=timeout()), url
                ).content
            except HTTPError as e:
                afdb = AFDB_ID.fullmatch(source)
                status = getattr(e.response, "status_code", None)
                if status == 404 and afdb is not None and afdb.group(3) is not None:
                    raise FileNotFoundError(
                        f"AlphaFold DB has no file {url}. It keeps only the latest "
                        + "model of each entry; give the ID without "
                        + f"'-model_v{afdb.group(3)}' to load that."
                    ) from e
                raise

    try:
        text = None
        if suffix != ".bcif":
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                pass
        if text is None:
            unpacked = msgpack.unpackb(content, use_list=True, raw=False)
            if not isinstance(unpacked, dict) or "dataBlocks" not in unpacked:
                raise InvalidFileError("Missing BinaryCIF dataBlocks")
            _fill_empty_string_tables(unpacked)  # biotite 1.2.0 workaround
            file = BinaryCIFFile.deserialize(unpacked)
        else:
            file = CIFFile.deserialize(text)
        if len(file) != 1:
            raise InvalidFileError(f"Expected one CIF data block, found {len(file)}")
        return file.block, pdb_id
    except (
        DeserializationError,
        InvalidFileError,
        ValueError,
        KeyError,
        TypeError,
        msgpack.UnpackException,
    ) as e:
        raise InvalidFileError(f"Cannot parse CIF source {source!r}: {e}") from e


def parse_disulfide_conns(
    block: BinaryCIFBlock | CIFBlock,
) -> list[dict[str, str]]:
    """Extract disulfide-bond records from the ``struct_conn`` category.

    Returns a list of connection dicts, each with label-based keys
    ``chain1``, ``seq1``, ``atom1``, ``chain2``, ``seq2``, ``atom2``.
    Returns an empty list when ``struct_conn`` is absent or lacks the
    required columns.
    """
    link = block.get("struct_conn", None)
    if link is None:
        return []

    try:
        conn_types = link["conn_type_id"].as_array(str)
    except Exception:
        return []

    col_names = [
        "ptnr1_label_asym_id",
        "ptnr1_label_seq_id",
        "ptnr1_label_atom_id",
        "pdbx_ptnr1_label_alt_id",
        "ptnr2_label_asym_id",
        "ptnr2_label_seq_id",
        "ptnr2_label_atom_id",
        "pdbx_ptnr2_label_alt_id",
    ]
    cols: dict[str, StrArray] = {}
    for name in col_names:
        try:
            cols[name] = link[name].as_array(str)
        except Exception:
            return []  # Missing a required column; cannot parse disulfides.

    conns: list[dict[str, str]] = []
    for i, ct in enumerate(conn_types):
        if str(ct).strip().lower() != "disulf":
            continue
        conns.append(
            {
                "chain1": str(cols["ptnr1_label_asym_id"][i]),
                "seq1": str(cols["ptnr1_label_seq_id"][i]),
                "atom1": str(cols["ptnr1_label_atom_id"][i]),
                "alt_loc1": str(cols["pdbx_ptnr1_label_alt_id"][i]),
                "chain2": str(cols["ptnr2_label_asym_id"][i]),
                "seq2": str(cols["ptnr2_label_seq_id"][i]),
                "atom2": str(cols["ptnr2_label_atom_id"][i]),
                "alt_loc2": str(cols["pdbx_ptnr2_label_alt_id"][i]),
            }
        )
    return conns


def parse_struct_conn_links(
    block: BinaryCIFBlock | CIFBlock, source: str | Path
) -> list[dict[str, str]]:
    """Read the links declared in ``struct_conn``.

    Only the connection types in :data:`~bri.structure.util.LINK_TYPES` are kept.

    Each partner is named like an ``atom_site`` row: ``label_asym_id``,
    ``label_seq_id`` (``"."`` for a non-polymer), ``auth_seq_id`` and
    insertion code (which identify a non-polymer residue), atom name and
    alternate location. Links to a symmetry-related copy (an operator other
    than ``1_555``) join atoms outside the deposited coordinates and are
    left out.

    :param block: Parsed text or binary CIF block.
    :param source: Source description used in parse errors.
    :return: One dict per link with the key ``type`` plus, for partners
        ``1`` and ``2``: ``asym``, ``seq``, ``auth_seq``, ``ins``, ``atom``,
        ``alt``, ``sym``. Empty when the category or a required column is
        missing.
    :raises InvalidFileError: A column cannot be decoded, or a residue number
        is not an integer.
    """
    required = {"type": "conn_type_id"}
    optional: dict[str, str] = {}
    for n in ("1", "2"):
        required[f"asym{n}"] = f"ptnr{n}_label_asym_id"
        required[f"seq{n}"] = f"ptnr{n}_label_seq_id"
        required[f"atom{n}"] = f"ptnr{n}_label_atom_id"
        optional[f"auth_seq{n}"] = f"ptnr{n}_auth_seq_id"
        optional[f"ins{n}"] = f"pdbx_ptnr{n}_PDB_ins_code"
        optional[f"alt{n}"] = f"pdbx_ptnr{n}_label_alt_id"
        optional[f"sym{n}"] = f"ptnr{n}_symmetry"

    try:
        category = block.get("struct_conn", None)
        if category is None or any(c not in category for c in required.values()):
            return []
        columns = {key: category[c].as_array(str) for key, c in required.items()}
        for key, c in optional.items():  # absent optional columns read as "?"
            columns[key] = (
                category[c].as_array(str)
                if c in category
                else np.full(category.row_count, "?")
            )
    except (DeserializationError, ValueError) as e:
        raise InvalidFileError(f"Invalid struct_conn in {source!r}: {e}") from e

    records: list[dict[str, str]] = []
    for i in range(len(columns["type"])):
        record = {key: str(values[i]).strip() for key, values in columns.items()}
        if record["type"].lower() not in LINK_TYPES:
            continue
        if any(record[f"sym{n}"] not in ("1_555", ".", "?") for n in ("1", "2")):
            continue  # a link to a symmetry mate
        for key in ("seq1", "seq2", "auth_seq1", "auth_seq2"):
            if record[key] in (".", "?"):
                continue
            try:
                _ = int(record[key])
            except ValueError as e:
                raise InvalidFileError(
                    f"Invalid struct_conn residue number {record[key]!r} in {source!r}"
                ) from e
        records.append(record)
    return records
