# -*- coding = utf-8 -*-
"""Downloads by ID: the URLs of PDB entries, computed structure models and
AlphaFold DB models, and retries of transient failures.

The settings ``REMOTE_TIMEOUT``, ``REMOTE_RETRIES`` and ``REMOTE_RETRY_DELAY``
are read at each download, so they can be changed on this module while bri
runs, e.g. ``bri.structure.remote.REMOTE_TIMEOUT = 120``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from functools import lru_cache
from typing import Any

__all__ = [
    "AFDB_ID",
    "AFDB_ROOT",
    "REMOTE_RETRIES",
    "REMOTE_RETRY_DELAY",
    "REMOTE_TIMEOUT",
    "fetch_with_retry",
    "remote_url",
    "timeout",
]

LOGGER = logging.getLogger(__name__)


#: Attempts per download, the first one included.
REMOTE_RETRIES: int = 3

#: Delay before the second attempt, in seconds; later delays double.
REMOTE_RETRY_DELAY: float = 1.0

#: Timeout of each request, in seconds.
REMOTE_TIMEOUT: float = 30.0


def timeout() -> float:
    """The timeout of a request: ``REMOTE_TIMEOUT`` as it is set now.

    Modules that make requests call this instead of importing the value,
    which would keep the value it had when they were imported.
    """
    return REMOTE_TIMEOUT


def fetch_with_retry(
    fetch: Callable[[], Any],
    description: str,
    retries: int | None = None,
    base_delay: float | None = None,
) -> Any:
    """Call *fetch*, retrying transient network errors only.

    Connection/timeout errors and HTTP 429/5xx responses are retried with
    exponential backoff. Other HTTP errors, invalid requests, and local file
    errors fail immediately. The original exception is preserved on failure.

    :param fetch: Zero-argument callable performing the network request.
    :param description: Source URL or PDB ID, used in diagnostics.
    :param retries: Maximum number of attempts; must be at least one.
        Default: ``REMOTE_RETRIES`` as it is set when *fetch* is called.
    :param base_delay: Delay before the second attempt; later delays double.
        Default: ``REMOTE_RETRY_DELAY`` as it is set when *fetch* is called.
    :return: Whatever *fetch* returns.
    """
    import time
    import warnings
    from urllib.error import HTTPError

    from requests import RequestException, Response
    from requests.exceptions import (
        InvalidSchema,
        InvalidURL,
        MissingSchema,
        TooManyRedirects,
    )

    if retries is None:
        retries = REMOTE_RETRIES
    if base_delay is None:
        base_delay = REMOTE_RETRY_DELAY
    if retries < 1:
        raise ValueError("retries must be at least one")
    if base_delay < 0:
        raise ValueError("base_delay must be nonnegative")

    for attempt in range(1, retries + 1):
        try:
            result = fetch()
            if isinstance(result, Response):
                result.raise_for_status()
            return result
        except (RequestException, OSError) as e:
            LOGGER.warning(
                "Request failed: source=%r attempt=%d/%d error=%r",
                description,
                attempt,
                retries,
                e,
            )
            response = getattr(e, "response", None)
            if isinstance(e, HTTPError):
                status = e.code
            else:
                status = getattr(response, "status_code", None)
            permanent = isinstance(
                e,
                (
                    InvalidSchema,
                    InvalidURL,
                    MissingSchema,
                    TooManyRedirects,
                    FileNotFoundError,
                    PermissionError,
                    IsADirectoryError,
                ),
            ) or (status is not None and 400 <= status < 500 and status != 429)
            if permanent or attempt == retries:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            warnings.warn(
                f"Attempt {attempt}/{retries} to fetch {description} failed "
                f"({e}); retrying in {delay:.0f} s."
            )
            time.sleep(delay)
        except Exception as e:
            LOGGER.warning(
                "Request failed: source=%r attempt=%d/%d error=%r",
                description,
                attempt,
                retries,
                e,
            )
            raise
    raise AssertionError("unreachable")  # pragma: no cover


#: RCSB IDs of computed structure models, served by models.rcsb.org: models
#: from AlphaFold DB (``AF_AFP98088F1``) and ModelArchive (``MA_MAT3VR3931``).
_CSM_ID = re.compile(r"(?:AF_AF|MA_MA)[A-Z0-9]+", re.IGNORECASE)


#: AlphaFold DB IDs: ``AF-<UniProt accession>-F<fragment>``, optionally with
#: the model version, as in the file names (``AF-D3ZLC3-F1-model_v6``).
AFDB_ID = re.compile(r"AF-([A-Z0-9]+)-F([0-9]+)(?:-model_v([0-9]+))?", re.IGNORECASE)


#: Root of AlphaFold DB, for its model files and its prediction API.
AFDB_ROOT: str = "https://alphafold.ebi.ac.uk"


def remote_url(entry_id: str) -> str:
    """Return the URL to download an entry given by its ID.

    - PDB IDs (``1hho``): mmCIF from files.rcsb.org.
    - Extended PDB IDs (``pdb_00001hho``) and RCSB IDs of computed structure
      models (``AF_AFD3ZLC3F1``, ``MA_MAT3VR3931``): BinaryCIF from
      models.rcsb.org.
    - AlphaFold DB IDs: BinaryCIF from AlphaFold DB. With a version
      (``AF-D3ZLC3-F1-model_v6``) the ID names the file; without one
      (``AF-D3ZLC3-F1``), the latest model is looked up in the AlphaFold DB
      API (see :func:`_afdb_model_url`).

    :param entry_id: The ID.
    :return: The URL.
    :raises ValueError: *entry_id* is not a supported ID.
    :raises FileNotFoundError: AlphaFold DB has no such entry.
    :raises OSError: The AlphaFold DB API request fails.
    """
    if re.fullmatch(r"[0-9][A-Za-z0-9]{3}", entry_id):
        return f"https://files.rcsb.org/download/{entry_id.upper()}.cif"
    if re.fullmatch(r"pdb_[A-Za-z0-9]{8}", entry_id, re.IGNORECASE) or (
        _CSM_ID.fullmatch(entry_id)
    ):
        return f"https://models.rcsb.org/{entry_id.upper()}.bcif"
    match = AFDB_ID.fullmatch(entry_id)
    if match is None:
        raise ValueError(f"Invalid PDB ID or missing CIF path: {entry_id!r}")
    accession, fragment, version = match.groups()
    name = f"AF-{accession.upper()}-F{fragment}"
    if version is not None:
        return f"{AFDB_ROOT}/files/{name}-model_v{version}.bcif"
    return _afdb_model_url(name)


@lru_cache(maxsize=1024)
def _afdb_model_url(name: str) -> str:
    """URL of the latest model of an AlphaFold DB entry, from its API (cached).

    The API lists, for a UniProt accession, its entries (one per fragment)
    with the URLs of their latest model files.

    :param name: Entry ID without a version, e.g. ``"AF-D3ZLC3-F1"``.
    :return: The BinaryCIF URL, or the mmCIF URL when no BinaryCIF is listed.
    :raises FileNotFoundError: AlphaFold DB has no such entry.
    :raises OSError: The request fails or the response cannot be read.
    """
    from requests import HTTPError, get

    accession = name.split("-")[1]
    api = f"{AFDB_ROOT}/api/prediction/{accession}"
    try:
        response = fetch_with_retry(lambda: get(api, timeout=REMOTE_TIMEOUT), api)
    except HTTPError as e:
        if getattr(e.response, "status_code", None) == 404:
            raise FileNotFoundError(
                f"AlphaFold DB has no prediction for {accession} ({api})"
            ) from e
        raise
    try:
        entries = response.json()
    except ValueError as e:
        raise OSError(f"Unreadable AlphaFold DB API response from {api}: {e}") from e
    listed: list[str] = []
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        entry_id = str(entry.get("entryId", ""))
        listed.append(entry_id)
        url = entry.get("bcifUrl") or entry.get("cifUrl")
        if entry_id.upper() == name.upper() and url:
            return str(url)
    raise FileNotFoundError(
        f"AlphaFold DB has no model for {name}; it lists {listed or 'none'} "
        + f"for {accession} ({api})"
    )
