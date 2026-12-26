# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for cloudflared cross-restart adoption.

Exercises the helpers added for the "stable quick-tunnel URL" feature
in :mod:`kiss.server.web_server`:

* :func:`_save_cloudflared_pidfile` / :func:`_load_cloudflared_pidfile`
  — atomic JSON round-trip for ``~/.kiss/cloudflared.pid``.
* :func:`_try_adopt_existing_cloudflared` — adopts nothing without a
  pidfile (its declines of live processes are tested in
  test_adopt_decline_stale_pid.py and test_bughunt9_c_adopt_decline.py).
* :func:`_wait_for_remote_password` — polls the real
  ``~/.kiss/config.json`` until a non-empty password appears, falling
  back to ``""`` after *timeout* seconds (this is what eliminates the
  boot-time password race that was burning through quick-tunnel URLs).

Per the project test rules these are integration tests using real
subprocesses and real ``save_config``/``load_config`` against the
per-process ``KISS_HOME`` tempdir set up in
``src/kiss/tests/conftest.py``.  Only the module-level path constant
``web_server._CLOUDFLARED_PIDFILE`` is redirected via
``monkeypatch.setattr`` so that pidfile tests do not clobber the
user's real ``~/.kiss/cloudflared.pid``.
"""

from __future__ import annotations

import asyncio
import json
import time
from functools import partial
from typing import Any

from kiss.core.remote_password import password_accepted
from kiss.core.user_config import save_config
from kiss.server import web_server as ws
from kiss.tests.server.pause import Pause


def test_save_and_load_pidfile_roundtrip(tmp_path, monkeypatch) -> None:
    pidfile = tmp_path / "cloudflared.pid"
    monkeypatch.setattr(ws, "_CLOUDFLARED_PIDFILE", pidfile)
    ws._save_cloudflared_pidfile(
        12345, 20240, "https://example.trycloudflare.com",
    )
    loaded = ws._load_cloudflared_pidfile()
    assert loaded is not None
    assert loaded["pid"] == 12345
    assert loaded["metrics_port"] == 20240
    assert loaded["url"] == "https://example.trycloudflare.com"


def test_save_pidfile_without_url(tmp_path, monkeypatch) -> None:
    pidfile = tmp_path / "cloudflared.pid"
    monkeypatch.setattr(ws, "_CLOUDFLARED_PIDFILE", pidfile)
    ws._save_cloudflared_pidfile(54321, 20241, None)
    loaded = ws._load_cloudflared_pidfile()
    assert loaded is not None
    assert loaded["pid"] == 54321
    assert loaded["metrics_port"] == 20241
    assert "url" not in loaded


def test_load_pidfile_missing_returns_none(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ws, "_CLOUDFLARED_PIDFILE", tmp_path / "absent.pid")
    assert ws._load_cloudflared_pidfile() is None


def test_load_pidfile_malformed_returns_none(tmp_path, monkeypatch) -> None:
    pidfile = tmp_path / "bad.pid"
    pidfile.write_text("not json{")
    monkeypatch.setattr(ws, "_CLOUDFLARED_PIDFILE", pidfile)
    assert ws._load_cloudflared_pidfile() is None


def test_load_pidfile_no_pid_returns_none(tmp_path, monkeypatch) -> None:
    pidfile = tmp_path / "nopid.pid"
    pidfile.write_text(json.dumps({"metrics_port": 1234}))
    monkeypatch.setattr(ws, "_CLOUDFLARED_PIDFILE", pidfile)
    assert ws._load_cloudflared_pidfile() is None


def test_load_pidfile_non_dict_returns_none(tmp_path, monkeypatch) -> None:
    pidfile = tmp_path / "nondict.pid"
    pidfile.write_text(json.dumps([1, 2, 3]))
    monkeypatch.setattr(ws, "_CLOUDFLARED_PIDFILE", pidfile)
    assert ws._load_cloudflared_pidfile() is None



def test_adopt_returns_none_when_pidfile_missing(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ws, "_CLOUDFLARED_PIDFILE", tmp_path / "missing.pid")
    assert ws._try_adopt_existing_cloudflared() is None


# The tests below change the session's config.json, which the autouse
# ``_isolated_shared_config`` fixture of src/kiss/tests/conftest.py puts back.


def test_wait_for_remote_password_immediate() -> None:
    """When the password is already on disk, return it without waiting out the timeout."""
    save_config({"remote_password": "secret"})
    t0 = time.monotonic()
    pw = asyncio.run(ws._wait_for_remote_password(timeout=30.0))
    assert pw == "secret"
    assert time.monotonic() - t0 < 15.0


def test_wait_for_remote_password_times_out() -> None:
    """When no password ever appears, return ``""`` after ``timeout``."""
    save_config({"remote_password": ""})
    t0 = time.monotonic()
    pw = asyncio.run(ws._wait_for_remote_password(timeout=1.0))
    assert pw == ""
    assert time.monotonic() - t0 >= 1.0


def _second_read(reads: list[dict[str, Any]], frame_locals: dict[str, Any]) -> bool:
    """Match the second ``load_config`` call: a *matching* of :class:`Pause`, with ``partial``."""
    reads.append(frame_locals)
    return len(reads) == 2


async def _password_written_while_waiting() -> str:
    """Write a password while ``_wait_for_remote_password`` polls; return its result.

    Its second config read is held (a :class:`Pause` hook) until the
    password is written: the first read, which it got past, saw none.
    """
    second = Pause(ws.load_config.__code__, partial(_second_read, []))
    with second:
        waiter = asyncio.create_task(ws._wait_for_remote_password(timeout=30.0))
        try:
            assert await asyncio.to_thread(second.paused.wait, 30), "no second read"
            await asyncio.to_thread(save_config, {"remote_password": "set-late"})
        finally:
            second.release()
        return await asyncio.wait_for(waiter, 30.0)


def test_wait_for_remote_password_picks_up_late_write() -> None:
    """A password written after the call began is returned by a later poll."""
    save_config({"remote_password": ""})
    pw = asyncio.run(_password_written_while_waiting())
    assert password_accepted("set-late", pw)
