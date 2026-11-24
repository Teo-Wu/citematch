"""Shared fixtures: no test may touch the network or an API key."""

import pytest
from linking_helpers import forbid_network


@pytest.fixture(autouse=True)
def _tests_have_no_network(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard every test (see ``forbid_network``).

    A test marked ``loopback`` connects to a closed port of this machine on
    purpose, to see a refused connection, and is left alone.
    """
    if request.node.get_closest_marker("loopback") is None:
        forbid_network(monkeypatch)
