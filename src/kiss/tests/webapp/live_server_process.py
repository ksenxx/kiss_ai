# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Spawn worker for the live-server fixture, without importing pytest's conftest.

Importing conftest would replace the inherited KISS_HOME with a new test home,
losing the settings and custom models the caller saved for this daemon.
"""

from __future__ import annotations

import asyncio
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

STOP_SECONDS = 20
"""Seconds the server may take to stop once the serving ended."""


def readable(connection: Connection) -> bool:
    """Whether *connection* holds a message or its other end is closed.

    ``poll`` says so on POSIX.  On Windows it raises ``BrokenPipeError``
    for a pipe whose other end is closed once nothing is left in it.
    """
    try:
        return connection.poll()
    except BrokenPipeError:
        return True


async def _serve_until_done(tmp_path: Path, stop: Connection, channel: Connection) -> None:
    """Serve a RemoteAccessServer in the child until the other end of *stop* is closed.

    The owner closes it to end the serving, and it closes with an owner
    that was killed outright (a hard pytest timeout, a crashed xdist
    worker): the child stops then too instead of serving on.  A pipe,
    not an ``Event``: an event's lock is shared, and an owner that sets
    one waits for a child that was suspended while it held the lock.
    """
    from kiss.server.web_server import RemoteAccessServer
    from kiss.tests.local_ws import _generate_self_signed_cert

    certfile = tmp_path / "cert.pem"
    keyfile = tmp_path / "key.pem"
    _generate_self_signed_cert(certfile, keyfile)
    server = RemoteAccessServer(
        host="127.0.0.1",
        port=0,
        work_dir=str(tmp_path),
        certfile=str(certfile),
        keyfile=str(keyfile),
        url_file=tmp_path / "remote-url.json",
        local_endpoint_file=tmp_path / "sorcar-local.json",
    )
    await server.start_async()
    try:
        assert server._ws_server is not None
        port = next(iter(server._ws_server.sockets)).getsockname()[1]
        channel.send(("ready", port))
        while not readable(stop):
            await asyncio.sleep(0.02)
    finally:
        await asyncio.wait_for(server.stop_async(), STOP_SECONDS)


def _start_live_server(tmp_path: Path, stop: Connection, channel: Connection) -> None:
    """Run the server in a fresh process and report startup and worker errors."""
    try:
        asyncio.run(_serve_until_done(tmp_path, stop, channel))
    except BaseException:
        channel.send(("error", traceback.format_exc()))
    finally:
        channel.close()
