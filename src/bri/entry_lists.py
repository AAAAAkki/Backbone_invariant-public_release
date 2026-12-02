# -*- coding = utf-8 -*-
"""The entry lists: the PDB entries and computed structure models that RCSB holds.

``bri fetch pdb`` and ``bri fetch csm`` build them with :func:`build_entry_list`
as text files: one ID per line, sorted, after ``#`` header lines that give the
source and the time of the fetch. The PDB list ships with bri; the CSM list
(about 16 MB) is built where it is needed. The commands take the lists as the
named inputs ``pdb`` and ``csm``.
"""

from __future__ import annotations

import datetime
import json
import os
from importlib.resources import files
from pathlib import Path
from typing import Literal

from .structure.remote import fetch_with_retry, timeout

__all__ = [
    "CSM_QUERY",
    "ENTRY_LISTS",
    "PDB_ENTRIES_URL",
    "SEARCH_URL",
    "EntryList",
    "build_entry_list",
    "entry_ids",
    "entry_list_info",
    "entry_list_path",
]

#: The names of the entry lists.
EntryList = Literal["pdb", "csm"]

#: The file of each entry list in ``bri/data``.
ENTRY_LISTS: dict[str, str] = {"pdb": "pdb_entries.txt", "csm": "csm_entries.txt"}

#: RCSB's list of the current PDB entries, the experimental structures.
PDB_ENTRIES_URL = "https://data.rcsb.org/rest/v1/holdings/current/entry_ids"

#: The RCSB search API.
SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"

#: The search for every computed structure model that RCSB holds (from
#: AlphaFold DB and ModelArchive), returning bare IDs.
CSM_QUERY: dict[str, object] = {
    "query": {"type": "terminal", "service": "text"},
    "return_type": "entry",
    "request_options": {
        "results_content_type": ["computational"],
        "results_verbosity": "compact",
        "return_all_hits": True,
    },
}


def entry_list_path(name: str) -> Path:
    """The file of an entry list in ``bri/data``.

    :param name: ``"pdb"`` or ``"csm"``.
    :return: The path, whether or not the list has been built.
    :raises ValueError: *name* is not an entry list.
    """
    if name not in ENTRY_LISTS:
        raise ValueError(f"No entry list {name!r}; there are {', '.join(ENTRY_LISTS)}.")
    return Path(str(files("bri.data").joinpath(ENTRY_LISTS[name])))


def build_entry_list(
    name: EntryList, output: str | Path | None = None
) -> dict[str, str]:
    """Fetch an entry list from RCSB and write it, sorted, one ID per line.

    ``pdb`` is RCSB's list of the current PDB entries
    (:data:`PDB_ENTRIES_URL`); ``csm`` is the result of :data:`CSM_QUERY` on
    :data:`SEARCH_URL`. Header lines starting with ``#`` give the ``list``,
    the ``source``, the ``query`` (``csm`` only), the time it was ``fetched``
    and the number of ``entries``. The file is written under a temporary name
    and then renamed, so readers never see a partial list.

    :param name: ``"pdb"`` or ``"csm"``.
    :param output: The file to write; default :func:`entry_list_path`. Its
        folder must exist.
    :return: The header fields, as :func:`entry_list_info` reads them back.
    :raises ValueError: *name* is not an entry list, or RCSB's answer holds no
        entry, or not all the hits of the search.
    :raises OSError: The request fails.
    """
    from requests import get, post

    if name not in ENTRY_LISTS:
        raise ValueError(f"No entry list {name!r}; there are {', '.join(ENTRY_LISTS)}.")
    target = entry_list_path(name) if output is None else Path(output)
    info = {"list": name}
    if name == "pdb":
        info["source"] = PDB_ENTRIES_URL
        ids = fetch_with_retry(
            lambda: get(PDB_ENTRIES_URL, timeout=timeout()), PDB_ENTRIES_URL
        ).json()
    else:
        info["source"] = SEARCH_URL
        info["query"] = json.dumps(CSM_QUERY, separators=(",", ":"))
        answer = fetch_with_retry(
            lambda: post(SEARCH_URL, json=CSM_QUERY, timeout=timeout()), SEARCH_URL
        ).json()
        ids = answer.get("result_set", [])
        if len(ids) != answer.get("total_count"):
            raise ValueError(
                f"The search returned {len(ids)} of {answer.get('total_count')} entries."
            )
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"RCSB returned no {name} entries.")

    entries = sorted({str(i) for i in ids})
    info["fetched"] = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )
    info["entries"] = str(len(entries))
    header = [f"# {key}: {value}" for key, value in info.items()]
    partial = target.with_name(f".{target.name}.partial")
    try:
        _ = partial.write_text("\n".join([*header, *entries]) + "\n", encoding="utf-8")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return info


def _list_file(name_or_path: str | Path) -> Path:
    """The file of a named list (``"pdb"``, ``"csm"``), or the path given."""
    if isinstance(name_or_path, str) and name_or_path in ENTRY_LISTS:
        path = entry_list_path(name_or_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"The {name_or_path} entry list has not been built; build it with "
                + f"'bri fetch {name_or_path}'."
            )
        return path
    return Path(name_or_path)


def entry_ids(name_or_path: str | Path) -> list[str]:
    """The IDs of an entry list.

    :param name_or_path: ``"pdb"``, ``"csm"``, or a file that
        :func:`build_entry_list` wrote.
    :return: The IDs, in the order of the file (sorted).
    :raises FileNotFoundError: The list has not been built.
    """
    lines = _list_file(name_or_path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and line[:1] != "#"]


def entry_list_info(name_or_path: str | Path) -> dict[str, str]:
    """The header of an entry list.

    :param name_or_path: ``"pdb"``, ``"csm"``, or a file that
        :func:`build_entry_list` wrote.
    :return: ``list``, ``source``, ``query`` (``csm`` only), ``fetched`` and
        ``entries``.
    :raises FileNotFoundError: The list has not been built.
    """
    info: dict[str, str] = {}
    with open(_list_file(name_or_path), encoding="utf-8") as handle:
        for line in handle:
            if line[:1] != "#":
                break
            key, _, value = line[1:].partition(":")
            info[key.strip()] = value.strip()
    return info
