# -*- coding = utf-8 -*-
# @File: structure_loading_test.PY

"""Tests for where structures come from and how loading them fails.

Sources are local paths, HTTP(S) URLs and IDs (PDB, extended PDB, RCSB
computed structure models, AlphaFold DB). Malformed files and failed requests
must raise, with their source and cause, and never load as an empty entry.
Downloads are faked; tests marked ``network`` use the live services (skip them
with ``-m "not network"``).
"""

import io
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import HTTPError as UrlHTTPError

import msgpack
import numpy as np
import pytest
import requests
from biotite import DeserializationError, InvalidFileError
from biotite.structure.io.pdbx import BinaryCIFBlock, BinaryCIFCategory, BinaryCIFFile

from bri.structure import REMOTE_TIMEOUT, ProteinChain, ProteinEntry
from bri.structure import remote as remote_settings
from bri.structure.cif import load_cif_block
from bri.structure.remote import _afdb_model_url, fetch_with_retry

test_data_directory = Path(__file__).parent / "test_data"

GROUND_TRUTH: dict[str, Any] = {
    # One alanine CA: the smallest polymer an atom_site table can hold.
    "columns": {
        "id": ["1"],
        "type_symbol": ["C"],
        "label_atom_id": ["CA"],
        "label_comp_id": ["ALA"],
        "label_asym_id": ["A"],
        "label_seq_id": ["1"],
        "Cartn_x": ["0.0"],
        "Cartn_y": ["0.0"],
        "Cartn_z": ["0.0"],
        "pdbx_PDB_model_num": ["1"],
        "B_iso_or_equiv": ["85.0"],
    },
    "required_columns": (
        "label_asym_id",
        "label_seq_id",
        "label_comp_id",
        "label_atom_id",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
    ),
    "invalid_values": (
        ("Cartn_x", "invalid"),
        ("Cartn_y", "nan"),
        ("Cartn_z", "inf"),
        ("id", "invalid"),
        ("occupancy", "invalid"),
        ("B_iso_or_equiv", "invalid"),
        ("label_seq_id", "invalid"),
        ("pdbx_PDB_model_num", "invalid"),
        ("pdbx_PDB_model_num", "0"),
    ),
    # Malformed files as (file name, content).
    "malformed": (
        ("invalid.cif", b"not a CIF file"),
        ("invalid.cif", b"data_a\n#\ndata_b\n#\n"),
        ("invalid.bcif", b"invalid binary data"),
        ("invalid.bcif", msgpack.packb({"wrong": []})),
    ),
    "one_atom": 1,
    "score": 85.0,
    "default_model": 1,
    "default_occupancy": 1.0,
    "default_b_factor": 0.0,
    "url": "https://example.test/model.cif?download=1",
    "url_entry_id": "MODEL",
    # IDs and the URL each is downloaded from. Computed structure models
    # (CSMs) by RCSB ID come from models.rcsb.org, AlphaFold DB models with a
    # version straight from AlphaFold DB.
    "remote_urls": {
        "1hho": "https://files.rcsb.org/download/1HHO.cif",
        "pdb_00001hho": "https://models.rcsb.org/PDB_00001HHO.bcif",
        "AF_AFD3ZLC3F1": "https://models.rcsb.org/AF_AFD3ZLC3F1.bcif",
        "ma_mat3vr3931": "https://models.rcsb.org/MA_MAT3VR3931.bcif",
        "AF-D3ZLC3-F1-model_v6": (
            "https://alphafold.ebi.ac.uk/files/AF-D3ZLC3-F1-model_v6.bcif"
        ),
    },
    # An AlphaFold DB ID without a version: the API lists the latest model.
    "afdb_api": {
        "id": "AF-D3ZLC3-F1",
        "api_url": "https://alphafold.ebi.ac.uk/api/prediction/D3ZLC3",
        "model_url": "https://alphafold.ebi.ac.uk/files/AF-D3ZLC3-F1-model_v6.bcif",
    },
    # Sources refused before any request, with the start of their message.
    "invalid_sources": (
        ("", "must not be empty"),
        ("not-an-id", "Invalid PDB ID"),
        ("https://", "Invalid CIF URL"),
        ("ftp://example.test/x.cif", "Unsupported CIF URL scheme"),
        ("12345", "Invalid PDB ID"),
        ("AF_XX123", "Invalid PDB ID"),
        ("AF-D3ZLC3", "Invalid PDB ID"),
        ("AF-D3ZLC3-F1-v6", "Invalid PDB ID"),
    ),
    # D3ZLC3 from RCSB (CSM) and AlphaFold DB: one chain of 1255 residues.
    "d3zlc3": {
        "ids": ["AF_AFD3ZLC3F1", "AF-D3ZLC3-F1", "AF-D3ZLC3-F1-model_v6"],
        "chains": [("A", 1255)],
    },
    # Retries of transient failures.
    "permanent_statuses": (400, 401, 403, 404, 410),
    "transient_statuses": (429, 500, 502, 503, 504),
    "attempts": 3,
    "base_delay": 0.5,
    "delays": [0.5, 1.0],
    "one_attempt": 1,
    # Settings changed on bri.structure.remote while bri runs, and the delays
    # between attempts that the retry settings give.
    "run_time_settings": {"timeout": 7.5, "retries": 2, "retry_delay": 0.25},
    "run_time_delays": [0.25],
}

Loader = Callable[..., ProteinEntry | ProteinChain]

#: Both loaders read files, URLs and IDs the same way, and fail the same way.
LOADERS = pytest.mark.parametrize(
    "load", [ProteinEntry.from_cif, ProteinChain.from_cif], ids=["entry", "chain"]
)


def _first_chain(loaded: ProteinEntry | ProteinChain) -> ProteinChain:
    return loaded.chains[0] if isinstance(loaded, ProteinEntry) else loaded


def _cif_content(columns: dict[str, list[str]]) -> bytes:
    header = "data_0TST\n#\nloop_\n"
    header += "".join(f"_atom_site.{name}\n" for name in columns)
    rows = "\n".join(" ".join(row) for row in zip(*columns.values()))
    return f"{header}{rows}\n#\n".encode()


def _response(status: int, content: bytes = b"") -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.url = GROUND_TRUTH["url"]
    response._content = content
    return response


@pytest.fixture(autouse=True)
def fresh_caches() -> Iterator[None]:
    """Parsed blocks and AlphaFold DB answers are cached; never reuse them."""
    load_cif_block.cache_clear()
    _afdb_model_url.cache_clear()
    yield
    load_cif_block.cache_clear()
    _afdb_model_url.cache_clear()


@pytest.fixture
def cif_path(tmp_path: Path) -> Path:
    path = tmp_path / "model.cif"
    path.write_bytes(_cif_content(GROUND_TRUTH["columns"]))
    return path


@pytest.fixture
def bcif_path(tmp_path: Path) -> Path:
    category = BinaryCIFCategory(
        {name: np.asarray(values) for name, values in GROUND_TRUTH["columns"].items()}
    )
    file = BinaryCIFFile({"0TST": BinaryCIFBlock({"atom_site": category})})
    path = tmp_path / "model.bcif"
    file.write(path)
    return path


@dataclass
class _Remote:
    """What the fake ``requests.get`` serves, and what it was asked for."""

    served: dict[str, bytes] = field(default_factory=dict)
    requested: list[str] = field(default_factory=list)
    timeouts: list[float | None] = field(default_factory=list)


@pytest.fixture
def remote(monkeypatch: pytest.MonkeyPatch) -> _Remote:
    """Answer ``requests.get`` from ``served`` (URL -> body; 404 otherwise).

    The URL and timeout of every request are recorded.
    """
    state = _Remote()

    def fake_get(url: str, timeout: float | None = None) -> requests.Response:
        state.requested.append(url)
        state.timeouts.append(timeout)
        response = requests.Response()
        response.url = url
        response.status_code = 200 if url in state.served else 404
        response.raw = io.BytesIO(state.served.get(url, b""))
        response.encoding = "utf-8"
        return response

    monkeypatch.setattr(requests, "get", fake_get)
    return state


# -- Local files -----------------------------------------------------------------


@LOADERS
@pytest.mark.parametrize("binary", [False, True])
def test_text_and_binary_files_load(
    load: Loader, cif_path: Path, bcif_path: Path, binary: bool
) -> None:
    chain = _first_chain(load(str(bcif_path if binary else cif_path)))

    assert chain.num_atoms == GROUND_TRUTH["one_atom"]
    assert chain.model_id == GROUND_TRUTH["default_model"]
    assert next(chain.residues[0].iter_atoms()).b_factor == GROUND_TRUTH["score"]


@LOADERS
@pytest.mark.parametrize("explicit_path", [False, True])
def test_missing_local_paths_are_not_fetched_as_ids(
    load: Loader, tmp_path: Path, explicit_path: bool
) -> None:
    path = tmp_path / "missing.cif"
    with pytest.raises(FileNotFoundError, match="missing.cif"):
        load(path if explicit_path else str(path))


def test_path_object_without_extension_is_always_local() -> None:
    with pytest.raises(FileNotFoundError):
        load_cif_block(Path("1abc"))


def test_directory_is_not_parsed_or_fetched(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        ProteinEntry.from_cif(str(tmp_path))


def test_permission_error_is_preserved(
    cif_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = PermissionError("CIF access denied")

    def denied(path: Path) -> bytes:
        raise error

    monkeypatch.setattr(Path, "read_bytes", denied)
    with pytest.raises(PermissionError) as exc:
        ProteinEntry.from_cif(str(cif_path))
    assert exc.value is error


# -- Malformed files -------------------------------------------------------------


@LOADERS
@pytest.mark.parametrize("name,content", GROUND_TRUTH["malformed"])
def test_malformed_files_raise_with_source_and_cause(
    load: Loader, tmp_path: Path, name: str, content: bytes
) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(InvalidFileError, match=name) as exc:
        load(str(path))
    assert exc.value.__cause__ is not None


@LOADERS
def test_missing_atom_site_is_not_an_empty_success(
    load: Loader, tmp_path: Path
) -> None:
    path = tmp_path / "metadata_only.cif"
    path.write_text("data_0TST\n_entry.id 0TST\n")
    with pytest.raises(InvalidFileError, match="atom_site") as exc:
        load(str(path))
    assert str(path) in str(exc.value)


@LOADERS
@pytest.mark.parametrize("column", GROUND_TRUTH["required_columns"])
def test_missing_required_columns_are_not_an_empty_success(
    load: Loader, tmp_path: Path, column: str
) -> None:
    columns = {
        name: values
        for name, values in GROUND_TRUTH["columns"].items()
        if name != column
    }
    path = tmp_path / "missing_column.cif"
    path.write_bytes(_cif_content(columns))
    with pytest.raises(InvalidFileError, match=column) as exc:
        load(str(path))
    assert str(path) in str(exc.value)


@LOADERS
@pytest.mark.parametrize("column,value", GROUND_TRUTH["invalid_values"])
def test_invalid_atom_values_are_parse_failures(
    load: Loader, tmp_path: Path, column: str, value: str
) -> None:
    path = tmp_path / "invalid_values.cif"
    path.write_bytes(_cif_content({**GROUND_TRUTH["columns"], column: [value]}))
    with pytest.raises(InvalidFileError, match="invalid_values.cif"):
        load(str(path))


@LOADERS
def test_missing_optional_columns_use_defaults(load: Loader, tmp_path: Path) -> None:
    columns = {
        name: GROUND_TRUTH["columns"][name] for name in GROUND_TRUTH["required_columns"]
    }
    path = tmp_path / "optional.cif"
    path.write_bytes(_cif_content(columns))
    chain = _first_chain(load(str(path)))
    atom = next(chain.residues[0].iter_atoms())

    assert chain.model_id == GROUND_TRUTH["default_model"]
    assert atom.occupancy == GROUND_TRUTH["default_occupancy"]
    assert atom.b_factor == GROUND_TRUTH["default_b_factor"]


@LOADERS
@pytest.mark.parametrize("column", ["Cartn_x", "B_iso_or_equiv"])
def test_column_decode_errors_keep_their_cause(
    load: Loader, cif_path: Path, monkeypatch: pytest.MonkeyPatch, column: str
) -> None:
    block, _ = load_cif_block(str(cif_path))  # the loader reuses this block
    data = block["atom_site"][column]
    original = type(data).as_array
    error = DeserializationError("invalid column encoding")

    def as_array(self: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if self is data:
            raise error
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(data), "as_array", as_array)
    with pytest.raises(InvalidFileError, match=f"atom_site.{column}") as exc:
        load(str(cif_path))
    assert str(cif_path) in str(exc.value)
    assert exc.value.__cause__ is error


@LOADERS
@pytest.mark.parametrize("column", ["Cartn_x", "label_seq_id"])
@pytest.mark.parametrize("shape", [(2,), (1, 1), ()])
def test_inconsistent_column_shapes_are_parse_failures(
    load: Loader,
    cif_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    column: str,
    shape: tuple[int, ...],
) -> None:
    block, _ = load_cif_block(str(cif_path))  # the loader reuses this block
    data = block["atom_site"][column]
    original = type(data).as_array

    def as_array(self: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if self is data:
            return np.zeros(shape)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(data), "as_array", as_array)
    with pytest.raises(InvalidFileError, match="Inconsistent atom_site column"):
        load(str(cif_path))


def test_valid_zero_row_binary_atom_table_can_be_empty(tmp_path: Path) -> None:
    category = BinaryCIFCategory(
        {name: np.array([], dtype=str) for name in GROUND_TRUTH["columns"]}
    )
    file = BinaryCIFFile({"0TST": BinaryCIFBlock({"atom_site": category})})
    path = tmp_path / "empty.bcif"
    file.write(path)
    assert ProteinEntry.from_cif(str(path)).chains == []


@pytest.mark.parametrize("seq_id", [".", "?"])
def test_ligand_only_input_has_no_polymer_chains(tmp_path: Path, seq_id: str) -> None:
    path = tmp_path / "ligand.cif"
    path.write_bytes(
        _cif_content({**GROUND_TRUTH["columns"], "label_seq_id": [seq_id]})
    )

    assert ProteinEntry.from_cif(str(path)).chains == []
    with pytest.raises(ValueError, match="no polymer atoms"):
        ProteinChain.from_cif(str(path))


@LOADERS
def test_unexpected_constructor_errors_propagate(
    load: Loader, cif_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = TypeError("unexpected constructor bug")

    def broken(cls: type[ProteinChain], **kwargs: Any) -> ProteinChain:
        raise error

    monkeypatch.setattr(ProteinChain, "from_dict", classmethod(broken))
    with pytest.raises(TypeError) as exc:
        load(str(cif_path))
    assert exc.value is error


# -- Chain selection -------------------------------------------------------------


@pytest.mark.parametrize("numeric_models", [False, True])
def test_chain_selects_numeric_and_text_binary_models(
    tmp_path: Path, numeric_models: bool
) -> None:
    columns = {
        name: np.asarray(values * 4) for name, values in GROUND_TRUTH["columns"].items()
    }
    columns["id"] = np.array([101, 257, 409, 601], dtype=np.int64)
    columns["label_asym_id"] = np.array(["A", "B", "A", "B"])
    columns["pdbx_PDB_model_num"] = np.array(
        [1, 1, 2, 2], dtype=np.int32 if numeric_models else str
    )
    path = tmp_path / "models.bcif"
    BinaryCIFFile(
        {"0TST": BinaryCIFBlock({"atom_site": BinaryCIFCategory(columns)})}
    ).write(path)
    chain = ProteinChain.from_cif(str(path), model_id=2, chain_id="B")
    assert chain.model_id == 2
    assert chain.chain_id == "B"
    assert [atom.serial for atom in chain.residues[0].iter_atoms()] == [601]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"model_id": 2}, "Model 2"),
        ({"chain_id": "B"}, "Chain 'B'"),
        ({"model_id": 0}, "model_id must be positive"),
    ],
)
def test_chain_selection_errors_are_explicit(
    cif_path: Path, kwargs: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ProteinChain.from_cif(str(cif_path), **kwargs)


def test_chain_block_validation_and_metadata(cif_path: Path) -> None:
    block, _ = load_cif_block(str(cif_path))
    chain = ProteinChain.from_cif_block(
        block,
        "0TST",
        1,
        "A",
        entity_id=7,
        auth_chain_id="01",
        polypeptide=True,
        entity_type="polypeptide(L)",
        detect_bonds_flag=True,
    )
    assert chain.entity_id == 7
    assert chain.auth_chain_id == "01"
    assert chain.polypeptide
    assert chain.entity_type == "polypeptide(L)"
    with pytest.raises(InvalidFileError, match="0TST"):
        ProteinChain.from_cif_block(BinaryCIFBlock({}), "0TST", 1, "A")


# -- Downloads -------------------------------------------------------------------


@pytest.mark.parametrize("entry_id", list(GROUND_TRUTH["remote_urls"]))
def test_ids_are_downloaded_from_their_source(remote: _Remote, entry_id: str) -> None:
    """Each kind of ID is fetched from its URL; the ID becomes ``pdb_id``."""
    url = GROUND_TRUTH["remote_urls"][entry_id]
    sample = "1hho.cif" if url.endswith(".cif") else "AF_AFP98088F1.bcif"
    remote.served[url] = (test_data_directory / sample).read_bytes()

    _, pdb_id = load_cif_block(entry_id)

    assert remote.requested == [url]
    assert remote.timeouts == [REMOTE_TIMEOUT]
    assert pdb_id == entry_id.upper()


def test_downloads_use_the_timeout_in_force(
    remote: _Remote, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``bri.structure.remote.REMOTE_TIMEOUT`` changed after import applies."""
    timeout = GROUND_TRUTH["run_time_settings"]["timeout"]
    monkeypatch.setattr(remote_settings, "REMOTE_TIMEOUT", timeout)
    url = GROUND_TRUTH["remote_urls"]["1hho"]
    remote.served[url] = (test_data_directory / "1hho.cif").read_bytes()

    _ = load_cif_block("1hho")

    assert remote.timeouts == [timeout]


def test_alphafold_id_without_version_loads_the_latest_model(
    remote: _Remote,
) -> None:
    """The AlphaFold DB API gives the URL of the entry's latest model."""
    expected = GROUND_TRUTH["afdb_api"]
    listing = [
        {"entryId": "AF-D3ZLC3-F2", "bcifUrl": "https://example.org/wrong.bcif"},
        {"entryId": expected["id"], "bcifUrl": expected["model_url"]},
    ]
    remote.served[expected["api_url"]] = json.dumps(listing).encode()
    remote.served[expected["model_url"]] = (
        test_data_directory / "AF_AFP98088F1.bcif"
    ).read_bytes()

    _, pdb_id = load_cif_block(expected["id"])

    assert remote.requested == [expected["api_url"], expected["model_url"]]
    assert pdb_id == expected["id"]


def test_alphafold_entries_that_do_not_exist_raise(remote: _Remote) -> None:
    """Missing accessions, fragments and old model versions are named."""
    expected = GROUND_TRUTH["afdb_api"]
    with pytest.raises(FileNotFoundError, match="no prediction for D3ZLC3"):
        _ = load_cif_block(expected["id"])  # the API answers 404

    remote.served[expected["api_url"]] = json.dumps(
        [{"entryId": expected["id"], "bcifUrl": expected["model_url"]}]
    ).encode()
    with pytest.raises(FileNotFoundError, match="no model for AF-D3ZLC3-F2"):
        _ = load_cif_block("AF-D3ZLC3-F2")

    with pytest.raises(FileNotFoundError, match="only the latest"):
        _ = load_cif_block("AF-D3ZLC3-F1-model_v4")  # the file server answers 404


@pytest.mark.parametrize("source,message", GROUND_TRUTH["invalid_sources"])
def test_invalid_sources_fail_without_network(
    remote: _Remote, source: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = load_cif_block(source)
    assert remote.requested == []


@pytest.mark.parametrize("source", [None, 123])
def test_invalid_source_types_fail_without_network(
    remote: _Remote, source: Any
) -> None:
    with pytest.raises(TypeError, match="string or Path"):
        _ = load_cif_block(source)
    assert remote.requested == []


def test_url_loading_has_timeout_and_ignores_query_in_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def get(url: str, *, timeout: float) -> requests.Response:
        calls.append((url, timeout))
        return _response(200, _cif_content(GROUND_TRUTH["columns"]))

    monkeypatch.setattr(requests, "get", get)
    entry = ProteinEntry.from_cif(GROUND_TRUTH["url"])
    assert entry.pdb_id == GROUND_TRUTH["url_entry_id"]
    assert calls == [(GROUND_TRUTH["url"], REMOTE_TIMEOUT)]


def test_failed_request_is_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter(
        [
            _response(404),
            _response(200, _cif_content(GROUND_TRUTH["columns"])),
        ]
    )

    def get(url: str, *, timeout: float) -> requests.Response:
        return next(responses)

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(requests.HTTPError):
        ProteinEntry.from_cif(GROUND_TRUTH["url"])
    assert (
        ProteinEntry.from_cif(GROUND_TRUTH["url"]).pdb_id
        == GROUND_TRUTH["url_entry_id"]
    )


def test_chain_http_failure_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def get(url: str, *, timeout: float) -> requests.Response:
        calls.append(url)
        return _response(404)

    monkeypatch.setattr(requests, "get", get)
    with pytest.raises(requests.HTTPError) as exc:
        ProteinChain.from_cif(GROUND_TRUTH["url"])
    assert exc.value.response.status_code == 404
    assert calls == [GROUND_TRUTH["url"]]


@pytest.mark.network
@pytest.mark.parametrize("entry_id", GROUND_TRUTH["d3zlc3"]["ids"])
def test_computed_models_load_by_id(entry_id: str) -> None:
    """D3ZLC3 loads by its RCSB CSM ID and by its AlphaFold DB IDs."""
    entry = ProteinEntry.from_cif(entry_id)

    assert entry.pdb_id == entry_id.upper()
    chains = [(c.chain_id, c.num_residues) for c in entry.chains if c.polypeptide]
    assert chains == GROUND_TRUTH["d3zlc3"]["chains"]


# -- Retries ---------------------------------------------------------------------


@pytest.mark.parametrize("status", GROUND_TRUTH["permanent_statuses"])
def test_permanent_http_errors_are_not_retried(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fetch() -> requests.Response:
        calls.append(status)
        return _response(status)

    monkeypatch.setattr(
        "time.sleep", lambda _: pytest.fail("Must not retry permanent errors")
    )
    with pytest.raises(requests.HTTPError) as exc:
        fetch_with_retry(fetch, GROUND_TRUTH["url"])
    assert exc.value.response.status_code == status
    assert len(calls) == GROUND_TRUTH["one_attempt"]


@pytest.mark.parametrize("status", GROUND_TRUTH["transient_statuses"])
def test_transient_http_errors_retry_and_preserve_http_error(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, sleeps = [], []

    def fetch() -> requests.Response:
        calls.append(status)
        return _response(status)

    monkeypatch.setattr("time.sleep", sleeps.append)
    with pytest.warns(UserWarning), pytest.raises(requests.HTTPError) as exc:
        fetch_with_retry(
            fetch,
            GROUND_TRUTH["url"],
            retries=GROUND_TRUTH["attempts"],
            base_delay=GROUND_TRUTH["base_delay"],
        )
    assert exc.value.response.status_code == status
    assert len(calls) == GROUND_TRUTH["attempts"]
    assert sleeps == GROUND_TRUTH["delays"]


@pytest.mark.parametrize("exception_type", [requests.Timeout, requests.ConnectionError])
def test_transient_exceptions_preserve_original_exception(
    exception_type: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    error = exception_type("temporary request failure")
    calls, sleeps = [], []

    def fetch() -> None:
        calls.append(error)
        raise error

    monkeypatch.setattr("time.sleep", sleeps.append)
    with pytest.warns(UserWarning), pytest.raises(exception_type) as exc:
        fetch_with_retry(
            fetch,
            GROUND_TRUTH["url"],
            retries=GROUND_TRUTH["attempts"],
            base_delay=GROUND_TRUTH["base_delay"],
        )
    assert exc.value is error
    assert len(calls) == GROUND_TRUTH["attempts"]
    assert sleeps == GROUND_TRUTH["delays"]


def test_transient_failure_can_recover(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([_response(503), _response(429), _response(200)])
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    with pytest.warns(UserWarning):
        result = fetch_with_retry(
            lambda: next(responses),
            GROUND_TRUTH["url"],
            retries=GROUND_TRUTH["attempts"],
            base_delay=GROUND_TRUTH["base_delay"],
        )
    assert result.status_code == 200
    assert sleeps == GROUND_TRUTH["delays"]


def test_retries_use_the_settings_in_force(monkeypatch: pytest.MonkeyPatch) -> None:
    """``REMOTE_RETRIES`` and ``REMOTE_RETRY_DELAY`` changed after import apply."""
    settings = GROUND_TRUTH["run_time_settings"]
    monkeypatch.setattr(remote_settings, "REMOTE_RETRIES", settings["retries"])
    monkeypatch.setattr(remote_settings, "REMOTE_RETRY_DELAY", settings["retry_delay"])
    calls, sleeps = [], []

    def fetch() -> requests.Response:
        calls.append(503)
        return _response(503)

    monkeypatch.setattr("time.sleep", sleeps.append)
    with pytest.warns(UserWarning), pytest.raises(requests.HTTPError):
        fetch_with_retry(fetch, GROUND_TRUTH["url"])
    assert len(calls) == settings["retries"]
    assert sleeps == GROUND_TRUTH["run_time_delays"]


@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.InvalidURL("bad URL"),
        FileNotFoundError("missing file"),
        PermissionError("access denied"),
        RuntimeError("unexpected bug"),
        UrlHTTPError(GROUND_TRUTH["url"], 404, "not found", {}, None),
    ],
)
def test_non_transient_exceptions_are_not_retried(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fetch() -> None:
        calls.append(error)
        raise error

    monkeypatch.setattr(
        "time.sleep", lambda _: pytest.fail("Must not retry this error")
    )
    with pytest.raises(type(error)) as exc:
        fetch_with_retry(fetch, GROUND_TRUTH["url"])
    assert exc.value is error
    assert len(calls) == GROUND_TRUTH["one_attempt"]


@pytest.mark.parametrize("kwargs", [{"retries": 0}, {"base_delay": -1.0}])
def test_invalid_retry_settings_fail_before_fetch(kwargs: dict[str, Any]) -> None:
    def fetch() -> None:
        pytest.fail("Invalid retry settings must fail before requesting")

    with pytest.raises(ValueError):
        fetch_with_retry(fetch, GROUND_TRUTH["url"], **kwargs)
