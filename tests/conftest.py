"""Shared CPU simulator setup."""

from collections.abc import Iterator

import genesis as gs
import pytest


@pytest.fixture(scope="session")
def _genesis_cpu() -> Iterator[None]:
    """Start Genesis once for the suite."""
    gs.init(backend=gs.cpu)
    yield
    gs.destroy()
