# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests for the ``remote_password`` shared-config leak.

The whole pytest session shares one ``KISS_HOME`` (set by the root
``tests/conftest.py``), so ``$KISS_HOME/config.json`` is shared by every
test in the run.  A non-empty ``remote_password`` leaked into that file
by one test made every later real-server test fail its websocket
handshake with ``auth_required`` instead of ``auth_ok`` — and the
Playwright-driven tests hung behind the ``#auth-modal`` overlay.  The
failures were order-dependent: they appeared only in large
``tests/webapp`` runs and vanished in isolation.

Two concrete leak paths existed, both closed by the
``_isolated_shared_config`` autouse fixture in the root conftest:

1. **Pinned path overrides.**  ``user_config.CONFIG_DIR`` /
   ``CONFIG_PATH`` are lazy module attributes that follow ``$KISS_HOME``
   on every access.  Many tests save them in ``setUp`` and assign them
   back in ``tearDown`` — which materializes them as permanent module
   globals.  A later test that swaps ``KISS_HOME`` and calls
   ``save_config`` (e.g. ``test_ntfy_topic_isolation.py``, which saves
   a ``remote_password``) then writes into the session-shared
   file instead of its isolated home, and its teardown — which only
   deletes the temp home — cannot undo the damage.  The undo of
   ``monkeypatch.setattr(vc, "CONFIG_PATH", ...)`` pins them as well:
   it puts back the value it read through the lazy attribute.

2. **Direct writes.**  A test that writes the shared ``config.json``
   and fails (or simply forgets) to restore it.

The five steps below act out both leak paths for real, then prove —
with a real :class:`RemoteAccessServer` websocket handshake — that no
password survives into a later test.  They only mean something run in
file order within one pytest process, so they are skipped in the
suite's own run: :func:`test_the_steps_pass_in_order_in_one_process`
runs this module in a pytest process of its own (with its own
session ``KISS_HOME``) and requires all five to pass.  On a conftest
without the fixture, steps 2 and 4 fail exactly like the original
flake.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import pytest
from websockets.asyncio.client import connect

from kiss.core import user_config as vc
from kiss.core.user_config import load_config, save_config
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import no_verify_ssl

# Set in the pytest process that runs the steps in order.
_STEPS_ENV = "KISS_TEST_PASSWORD_LEAK_STEPS"
_IN_STEPS_RUN = os.environ.get(_STEPS_ENV) == "1"
_step = pytest.mark.skipif(
    not _IN_STEPS_RUN, reason="run in order by test_the_steps_pass_in_order_in_one_process",
)
# The node ids of the steps below, in the order they must run.
_STEPS = (
    "test_step1_save_restore_teardown_pattern_pins_overrides",
    "test_step1b_monkeypatch_undo_pins_the_redirected_paths",
    "test_step2_swapped_home_save_lands_in_isolated_home",
    "test_step3_leak_password_directly_without_restore",
    "TestAuthHandshakeAfterLeakers::test_step4_handshake_is_auth_ok_after_leaking_tests",
)
# The JUnit elements of a test case that did not pass.
_NOT_PASSED = ("failure", "error", "skipped")


@pytest.mark.skipif(_IN_STEPS_RUN, reason="this is the run of the steps")
def test_the_steps_pass_in_order_in_one_process() -> None:
    """Run the five steps of this module in order in one fresh pytest process; all pass.

    A split of the suite (or a selection of one step) could otherwise
    separate a leaking step from the step that checks it.  The child
    gets the steps' node ids in order, not the options of this run
    (``PYTEST_ADDOPTS``), and its JUnit report says how each ended.
    """
    env = {**os.environ, _STEPS_ENV: "1"}
    env.pop("PYTEST_ADDOPTS", None)
    with tempfile.TemporaryDirectory(prefix="kiss-leak-steps-") as tmp:
        report = Path(tmp) / "junit.xml"
        run = subprocess.run(
            [
                sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                f"--junitxml={report}", *(f"{__file__}::{step}" for step in _STEPS),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        output = run.stdout + run.stderr
        assert run.returncode == 0, output
        cases = ET.parse(report).getroot().iter("testcase")
        ran = [
            (case.get("name"), [child.tag for child in case if child.tag in _NOT_PASSED])
            for case in cases
        ]
    assert ran == [(step.split("::")[-1], []) for step in _STEPS], output


@_step
def test_step1_save_restore_teardown_pattern_pins_overrides() -> None:
    """Act out the ubiquitous save/restore pattern that pins the paths.

    ``self._orig = vc.CONFIG_DIR`` in ``setUp`` followed by
    ``vc.CONFIG_DIR = self._orig`` in ``tearDown`` restores the right
    *value* but turns the lazy attribute into a permanent module
    global.  The conftest fixture must delete the override after this
    test so the attribute is lazy again for the next one.
    """
    orig_dir = vc.CONFIG_DIR
    orig_path = vc.CONFIG_PATH
    vc.CONFIG_DIR = orig_dir
    vc.CONFIG_PATH = orig_path
    assert "CONFIG_DIR" in vars(vc)
    assert "CONFIG_PATH" in vars(vc)


@_step
def test_step1b_monkeypatch_undo_pins_the_redirected_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Act out a redirection of both paths through ``monkeypatch.setattr``.

    ``monkeypatch`` reads the value to put back through the lazy
    attribute, and its undo sets that value as a module global:
    ``CONFIG_PATH`` becomes the file under the directory that was
    redirected first, this test's own.  The undo must run before the
    conftest fixture deletes the overrides, or the pin outlives it.
    """
    monkeypatch.setattr(vc, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(vc, "CONFIG_PATH", tmp_path / "config.json")
    assert vc.CONFIG_PATH == tmp_path / "config.json"


@_step
def test_step2_swapped_home_save_lands_in_isolated_home() -> None:
    """After steps 1 and 1b, a ``KISS_HOME``-swapped save must stay isolated.

    Without the conftest guard the overrides pinned by those steps survive,
    so ``save_config`` here writes ``remote_password`` into the
    session-shared ``config.json`` — the exact
    ``test_ntfy_topic_isolation.py`` leak.  With the guard the write
    lands in the temporary home and the shared config stays untouched.
    """
    assert "CONFIG_DIR" not in vars(vc), (
        "CONFIG_DIR override pinned by an earlier test survived; "
        "save_config in a KISS_HOME-swapped test will write into the "
        "session-shared config.json"
    )
    assert "CONFIG_PATH" not in vars(vc)

    with tempfile.TemporaryDirectory(prefix="kiss-leak-home-") as home:
        old_home = os.environ.get("KISS_HOME")
        os.environ["KISS_HOME"] = home
        try:
            save_config({"remote_password": "leaked-pw"})
            assert (Path(home) / "config.json").exists(), (
                "save_config did not follow the swapped KISS_HOME"
            )
        finally:
            if old_home is None:
                os.environ.pop("KISS_HOME", None)
            else:
                os.environ["KISS_HOME"] = old_home

    assert load_config().get("remote_password", "") == "", (
        "remote_password leaked into the session-shared config.json"
    )


@_step
def test_step3_leak_password_directly_without_restore() -> None:
    """Deliberately leak a password into the shared config (path 2).

    This test intentionally does NOT restore the config — the conftest
    fixture must roll the shared file back before the next test runs.
    """
    leaked = "direct-leak-pw"
    save_config({"remote_password": leaked})
    assert load_config()["remote_password"] == leaked


@_step
class TestAuthHandshakeAfterLeakers(IsolatedAsyncioTestCase):
    """A later real-server test must still authenticate without password.

    This is the original flake signature: with a leaked
    ``remote_password`` the handshake returns ``auth_required`` (and
    Playwright tests hang behind ``#auth-modal``); with a clean shared
    config it returns ``auth_ok``.
    """

    async def asyncSetUp(self) -> None:
        """Start a real ``RemoteAccessServer`` on the shared config; register its stop."""
        self._server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            work_dir=self.enterContext(
                tempfile.TemporaryDirectory(prefix="kiss-leak-wd-", ignore_cleanup_errors=True),
            ),
            use_tunnel=False,
        )
        self.addAsyncCleanup(self._server.stop_async)
        await self._server.start_async()

    async def _handshake_reply(self) -> Any:
        """Send one empty-password ``auth`` frame; return the reply type."""
        async with await connect(
            f"wss://127.0.0.1:{self._server.port}/ws", ssl=no_verify_ssl(),
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "password": ""}))
            raw = await asyncio.wait_for(ws.recv(), timeout=10)
            return json.loads(raw).get("type")

    async def test_step4_handshake_is_auth_ok_after_leaking_tests(self) -> None:
        """The empty-password handshake must succeed after steps 1–3."""
        self.assertEqual(
            await self._handshake_reply(),
            "auth_ok",
            "a remote_password leaked by an earlier test survived into "
            "the session-shared config.json (the auth_required != "
            "auth_ok / #auth-modal flake)",
        )
