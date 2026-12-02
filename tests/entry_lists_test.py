# -*- coding = utf-8 -*-
# @File: entry_lists_test.PY

"""Tests for :mod:`bri.entry_lists`, the lists of the entries that RCSB holds.

RCSB's answers are faked; the tests marked ``network`` check that the two
endpoints still answer in the expected form.
"""

import io
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import requests

from bri import entry_lists
from bri.structure import remote

GROUND_TRUTH: dict[str, Any] = {
    # The holdings endpoint answers a JSON array, in no particular order.
    "holdings": ["4HHB", "1HHO", "2K4P", "1HHO"],
    "pdb_ids": ["1HHO", "2K4P", "4HHB"],
    # The search answers the total and the bare IDs (compact verbosity).
    "search": {
        "total_count": 3,
        "result_set": ["MA_MAT3VR3931", "AF_AFP98088F1", "AF_AFD3ZLC3F1"],
    },
    "csm_ids": ["AF_AFD3ZLC3F1", "AF_AFP98088F1", "MA_MAT3VR3931"],
    "pdb_header": ["list", "source", "fetched", "entries"],
    "csm_header": ["list", "source", "query", "fetched", "entries"],
    # The shipped list: PDB IDs as RCSB writes them, and at least this many.
    "pdb_id": r"[0-9][A-Z0-9]{3}|pdb_[0-9a-z]{8}",
    "min_pdb_entries": 250_000,
    "min_csm_entries": 1_000_000,
    # A timeout set on bri.structure.remote while bri runs.
    "run_time_timeout": 7.5,
}


def _answer(body: object) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response.raw = io.BytesIO(json.dumps(body).encode())
    return response


@pytest.fixture
def rcsb(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, dict[str, Any]]]:
    """Fake RCSB: GET answers the holdings, POST the search; requests are kept."""
    requests_made: list[tuple[str, str, dict[str, Any]]] = []

    def fake(method: str, body: object) -> Callable[..., requests.Response]:
        def call(url: str, **kwargs: Any) -> requests.Response:
            requests_made.append((method, url, kwargs))
            return _answer(body)

        return call

    monkeypatch.setattr(requests, "get", fake("GET", GROUND_TRUTH["holdings"]))
    monkeypatch.setattr(requests, "post", fake("POST", GROUND_TRUTH["search"]))
    return requests_made


def test_pdb_list_is_sorted_without_duplicates(
    tmp_path: Path, rcsb: list[tuple[str, str, dict[str, Any]]]
) -> None:
    output = tmp_path / "pdb.txt"

    info = entry_lists.build_entry_list("pdb", output)

    assert rcsb == [("GET", entry_lists.PDB_ENTRIES_URL, {"timeout": 30.0})]
    assert entry_lists.entry_ids(output) == GROUND_TRUTH["pdb_ids"]
    assert info == entry_lists.entry_list_info(output)
    assert list(info) == GROUND_TRUTH["pdb_header"]
    assert info["entries"] == str(len(GROUND_TRUTH["pdb_ids"]))
    assert [p.name for p in tmp_path.iterdir()] == ["pdb.txt"]  # no partial file


def test_csm_list_comes_from_the_search(
    tmp_path: Path, rcsb: list[tuple[str, str, dict[str, Any]]]
) -> None:
    output = tmp_path / "csm.txt"

    info = entry_lists.build_entry_list("csm", output)

    assert rcsb == [
        (
            "POST",
            entry_lists.SEARCH_URL,
            {"json": entry_lists.CSM_QUERY, "timeout": 30.0},
        )
    ]
    assert entry_lists.entry_ids(output) == GROUND_TRUTH["csm_ids"]
    assert list(info) == GROUND_TRUTH["csm_header"]
    assert json.loads(info["query"]) == entry_lists.CSM_QUERY


@pytest.mark.parametrize(
    "answer,message",
    [
        ({"total_count": 4, "result_set": ["AF_AFP98088F1"]}, "returned 1 of 4"),
        ({"total_count": 0, "result_set": []}, "no csm entries"),
    ],
)
def test_incomplete_or_empty_answers_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: dict, message: str
) -> None:
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: _answer(answer))
    output = tmp_path / "csm.txt"

    with pytest.raises(ValueError, match=message):
        entry_lists.build_entry_list("csm", output)
    assert not output.exists()


@pytest.mark.parametrize("name", ["pdb", "csm"])
def test_lists_use_the_timeout_in_force(
    tmp_path: Path,
    rcsb: list[tuple[str, str, dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """``bri.structure.remote.REMOTE_TIMEOUT`` changed after import applies."""
    monkeypatch.setattr(remote, "REMOTE_TIMEOUT", GROUND_TRUTH["run_time_timeout"])

    _ = entry_lists.build_entry_list(name, tmp_path / f"{name}.txt")

    assert [kwargs["timeout"] for _, _, kwargs in rcsb] == [
        GROUND_TRUTH["run_time_timeout"]
    ]


def test_unknown_lists_are_refused() -> None:
    with pytest.raises(ValueError, match="No entry list 'afdb'"):
        entry_lists.entry_list_path("afdb")


def test_lists_that_are_not_built_are_explained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        entry_lists, "entry_list_path", lambda name: tmp_path / f"{name}.txt"
    )

    with pytest.raises(FileNotFoundError, match="'bri fetch csm'"):
        entry_lists.entry_ids("csm")


def test_shipped_pdb_list() -> None:
    """The PDB list ships with bri; its header counts its IDs."""
    ids = entry_lists.entry_ids("pdb")
    info = entry_lists.entry_list_info("pdb")

    assert info["list"] == "pdb"
    assert info["source"] == entry_lists.PDB_ENTRIES_URL
    assert int(info["entries"]) == len(ids) >= GROUND_TRUTH["min_pdb_entries"]
    assert ids == sorted(set(ids))
    pattern = re.compile(GROUND_TRUTH["pdb_id"])
    assert all(pattern.fullmatch(i) for i in ids)


@pytest.mark.network
def test_rcsb_still_answers_in_the_expected_form() -> None:
    holdings = requests.get(entry_lists.PDB_ENTRIES_URL, timeout=60).json()
    assert len(holdings) >= GROUND_TRUTH["min_pdb_entries"]

    page = {
        **entry_lists.CSM_QUERY,
        "request_options": {
            "results_content_type": ["computational"],
            "results_verbosity": "compact",
            "paginate": {"start": 0, "rows": 1},
        },
    }
    answer = requests.post(entry_lists.SEARCH_URL, json=page, timeout=60).json()
    assert answer["total_count"] >= GROUND_TRUTH["min_csm_entries"]
    assert len(answer["result_set"]) == 1
