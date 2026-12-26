# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Stopping the tunnel closes the stderr pipe of its ``cloudflared`` (T247).

``_terminate_tunnel_proc`` reaped the process and dropped it with the
pipe open: the pipe stayed until the ``Popen`` was collected, which a
holder of the object (the suite's subprocess reaper, a traceback) put
off for as long as it lived.  A real server object and a real child: a
shell script on PATH under the name ``cloudflared``.
"""

import os
import threading
from pathlib import Path

import pytest

from kiss.core.user_config import save_config
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import find_free_port, posix_only

pytestmark = posix_only("the fake cloudflared on PATH is a shebang script")

_URL = "https://t247.trycloudflare.com"


def test_stopping_the_tunnel_closes_its_stderr_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "cloudflared"
    # exec: the SIGTERM of the stop must end the holder of the pipe's write end.
    fake.write_text(f'#!/bin/sh\necho "INF {_URL}" >&2\nexec sleep 60\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    save_config({"remote_password": ""})
    server = RemoteAccessServer(host="127.0.0.1", port=find_free_port(), use_tunnel=False)
    try:
        assert server._start_quick_tunnel() == _URL
        proc = server._tunnel_proc
        assert proc is not None and proc.stderr is not None
        name = f"cloudflared-stderr-drain-{proc.pid}"
        (drain,) = [thread for thread in threading.enumerate() if thread.name == name]
        assert not proc.stderr.closed, "the pipe of a live tunnel must stay open"
    finally:
        server._stop_tunnel()
    drain.join(30)
    assert not drain.is_alive(), "the pipe's reader never saw the end of the stopped process"
    assert proc.poll() is not None
    assert proc.stderr.closed, "the stopped cloudflared's stderr pipe was left open"
