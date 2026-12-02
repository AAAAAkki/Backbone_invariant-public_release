# -*- coding = utf-8 -*-
# @File: conftest.PY

"""Shared test setup: only tests marked ``network`` may use the network.

The ``network`` marker is registered in ``pyproject.toml``. Deselect those
tests with ``-m "not network"``.
"""

from typing import Any

import pytest
import requests


@pytest.fixture(autouse=True)
def _offline(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail every HTTP request of a test that is not marked ``network``.

    Tests that fake ``requests.get`` are unaffected; a real request means the
    test either needs the mark or is missing a fake.
    """
    if request.node.get_closest_marker("network") is not None:
        return

    def refuse(self: requests.Session, method: str, url: str, **kwargs: Any) -> None:
        pytest.fail(f"Network request without @pytest.mark.network: {method} {url}")

    monkeypatch.setattr(requests.Session, "request", refuse)
