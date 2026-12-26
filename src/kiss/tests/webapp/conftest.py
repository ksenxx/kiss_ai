# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared pytest fixtures for the kiss-web web_server tests.

These tests instantiate the real :class:`RemoteAccessServer` and call
the module-level helpers that read/write ``remote-url.json``.  The
default file lives at ``~/.kiss/remote-url.json`` (or
``$KISS_HOME/remote-url.json``), which is re-read every 10 seconds by
the running ``kiss-web`` daemon to publish the active URL.

When the test process and a live ``kiss-web`` daemon share the same
path, writes and unlinks from tests can sever the live agent's
transport.  The root ``tests/conftest.py`` already isolates the
process by setting ``KISS_HOME`` to a per-process ``tempfile.mkdtemp``
so the shared path is no longer the live one.

For per-test isolation beyond that, individual tests can pass an
explicit ``url_file=tmp_path / "remote-url.json"`` to
:class:`RemoteAccessServer` (added by the constructor refactor) and use
that same path for direct file inspection.

Orphan-sweep join guard
-----------------------

Many tests in this folder construct a ``AgentServer`` — which starts
the ``orphan-task-sweep`` daemon thread — and then close their
persistence connection in their teardown, which used to crash the
interpreter with SIGSEGV whenever the sweep was still running SQL on
the connection closed.  The guard against that race lives in the ROOT
``tests/conftest.py`` (``join_orphan_sweeps``), so it protects every
test directory rather than this one only; see its module docstring for
the mechanism.

Persistence connection reset
----------------------------

Many tests in this folder exercise the real sqlite persistence layer
(:mod:`kiss.agents.sorcar.persistence`).  When they run in the same
process AFTER tests from other suites that swap or delete the database
file at ``persistence._DB_PATH``, a stale per-thread connection (or a
still-running background event-writer thread) left behind by those
tests can keep writing into the orphaned old file while these tests
read a fresh, empty database — producing order-dependent failures such
as ``sqlite3.OperationalError: no such table: task_history``.  The
autouse reset imported below is the one of ``tests/persistence_helpers.py``,
which ``tests/server/conftest.py`` imports too.

Shared Chromium
---------------

The ``_browser`` fixture launches one headless Chromium per test
module for the Playwright page tests of this folder.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from playwright.sync_api import Browser, sync_playwright

from kiss.tests.persistence_helpers import (  # noqa: F401  (autouse fixture)
    _reset_persistence_connection_cache,
)


@pytest.fixture(scope="module")
def _browser() -> Iterator[Browser]:
    """Launch one headless Chromium for every test in the module."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            browser.close()
