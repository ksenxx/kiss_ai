# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The blocking ``start()`` finalizer closes the Browser tab and remote streams.

``stop_async`` (embedders, tests) shuts the streamed browser down and
closes every remote-machine stream; the daemon's real exit path, the
``finally`` of the blocking ``start()`` (SIGTERM, Ctrl-C), hung the
terminal shells up but left both behind: the ``kiss-browser-tab`` loop
thread was never stopped (so Playwright's driver killed Chromium
instead of closing its persistent context) and the relay sockets of
tabs bound to a remote machine stayed open until the process died.

The server is started with ``start()`` on a thread, as the lifecycle
tests do; the browser service's private loop is warmed the way the
first open does, and one real stream to a real remote daemon is
registered; stopping the loop runs the finalizer.
"""

from __future__ import annotations

import threading
from pathlib import Path

from kiss.agents.sorcar import machines as mach
from kiss.core.user_config import save_config
from kiss.server.remote_tabs import RemoteTab
from kiss.tests.remote_daemon import start_remote_daemon
from kiss.tests.server.conftest import ensure_loop, find_free_port
from kiss.tests.server.test_blocking_start_releases_port import (
    _make_server,
    _run_start,
    _stop_thread,
    _wait_until_up,
)


def test_stopped_start_shuts_browser_and_remote_tabs(tmp_path: Path) -> None:
    save_config({"remote_password": ""})
    mach.save_machines([])
    remote = start_remote_daemon(tmp_path / "remote-home", password="pw-remote")
    try:
        machine = mach.add_and_introduce("box", remote.url, "pw-remote").machine
        server = _make_server(tmp_path, "finalized", find_free_port())
        errors: list[BaseException] = []
        thread = threading.Thread(target=_run_start, args=(server, errors), daemon=True)
        thread.start()
        try:
            _wait_until_up(server, thread, errors)
            browser_tabs = server._agent_server.browser_tabs
            ensure_loop(browser_tabs)
            browser_thread = browser_tabs._thread
            assert browser_thread is not None and browser_thread.is_alive()
            remote_tabs = server._server_api.remote_tabs
            tab = RemoteTab("tab-1", machine, remote_tabs)
            with remote_tabs._lock:
                remote_tabs._tabs["tab-1"] = tab
        finally:
            # A failed setup must not leave the blocking daemon running.
            _stop_thread(server, thread)

        assert errors == []
        assert browser_tabs._closed, "start() returned without shutting the browser service"
        assert not browser_thread.is_alive(), "the kiss-browser-tab loop thread outlived start()"
        assert tab._closed, "start() returned without closing the remote stream"
        tab._thread.join(timeout=10)
        assert not tab._thread.is_alive(), "the remote relay thread outlived start()"
        with remote_tabs._lock:
            assert remote_tabs._tabs == {}
    finally:
        remote.stop()
        mach.close_links()
        mach.save_machines([])
