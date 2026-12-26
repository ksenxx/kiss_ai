# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A local-WSS daemon stand-in that records every ``run`` command it receives.

Tests of the dispatchers (``run_agent``, cron delivery, SEA rollouts)
need to see exactly what ``daemon_client.run`` sends to the daemon.
Instead of replacing ``daemon_client.run`` with a stub, this module
serves the daemon's local endpoint through
:func:`kiss.tests.local_ws.fake_daemon`, so the real client connects,
authenticates and sends its ``run`` command over TLS; the command is
recorded and answered with a scripted ``result`` event.

A test reaches the stand-in either through ``KISS_SORCAR_LOCAL`` (the
endpoint file a standalone client reads) or through a module attribute
such as :data:`kiss.agents.sorcar.cron_agent._daemon_endpoint_file` (the
endpoint a channel launcher started by the daemon records) or
:data:`kiss.agents.third_party_agents._kiss_web_launcher._ENDPOINT_FILE_OVERRIDE`.
:func:`serve_recording_daemon` serves one for the attribute case::

    with serve_recording_daemon(cron_agent, "_daemon_endpoint_file", text="ok") as daemon:
        tool(task="hi")
        assert daemon.run_commands[0]["workDir"] == ...

For the env-var case::

    daemon = RecordingDaemon()
    monkeypatch.setenv("KISS_SORCAR_LOCAL", str(daemon.endpoint_file))
    try:
        tool(task="hi")
    finally:
        daemon.close()
"""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed

from kiss.tests.local_ws import fake_daemon


class RecordingDaemon:
    """Serve a daemon stand-in; record each client's ``run`` command.

    Every authenticated connection's first frame (the ``run`` command) is
    appended to :attr:`commands`; the client's tab then receives
    ``status running=true``, a ``clear`` event carrying *chat_id*, the
    scripted ``result`` event and ``status running=false``, so
    ``daemon_client.run`` returns a successful ``TaskResult``.  Later
    frames on the same connection (``stop`` and the like) are appended
    to :attr:`commands` as well.

    Attributes:
        endpoint_file: The endpoint file the clients read.
        commands: Every command received, in arrival order.
    """

    def __init__(
        self,
        *,
        text: str = "ok",
        cost: float = 0.0,
        tokens: int = 0,
        steps: int = 0,
        chat_id: str = "",
    ) -> None:
        """Start serving in a thread of its own; return once the endpoint file exists."""
        self.result = {
            "type": "result",
            "taskId": "task-recorded-1",
            "success": True,
            "summary": text,
            "text": text,
            "cost": f"{cost:.6f}",
            "total_tokens": tokens,
            "step_count": steps,
        }
        self.chat_id = chat_id
        self.commands: list[dict[str, Any]] = []
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss_recording_daemon_"))
        self.endpoint_file = self.tmp / "sorcar-local.json"
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self._loop = asyncio.new_event_loop()
        self._closed = asyncio.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._loop.close()
            shutil.rmtree(self.tmp, ignore_errors=True)
            raise
        if not self._ready.wait(10) or self._startup_error is not None:
            self.close()
            raise RuntimeError("the recording daemon never came up") from self._startup_error

    def _run(self) -> None:
        """Thread entry: serve on the daemon's own loop until :meth:`close`."""
        self._loop.run_until_complete(self._serve())

    async def _serve(self) -> None:
        try:
            async with fake_daemon(self.tmp, self._handle, endpoint_file=self.endpoint_file):
                self._ready.set()
                await self._closed.wait()
        except BaseException as exc:  # surfaced to the constructor
            self._startup_error = exc
            self._ready.set()

    async def _handle(self, ws: ServerConnection) -> None:
        try:
            command = json.loads(await ws.recv())
        except (ConnectionClosed, ValueError):
            return
        self.commands.append(command)
        tab_id = command.get("tabId", "")
        stream: list[dict[str, Any]] = []
        if self.chat_id:
            stream.append({"type": "clear", "chat_id": self.chat_id})
        stream += [self.result, {"type": "status", "running": False}]
        try:
            await ws.send(json.dumps({"type": "status", "running": True, "tabId": tab_id}))
            await self._hold()
            for event in stream:
                await ws.send(json.dumps({**event, "tabId": tab_id}))
            async for line in ws:
                self.commands.append(json.loads(line))
        except ConnectionClosed:
            pass

    async def _hold(self) -> None:
        """Wait, once the sub-task was reported running, before its result is sent."""

    @property
    def run_commands(self) -> list[dict[str, Any]]:
        """The recorded ``run`` commands only (no ``stop`` or other frames)."""
        return [c for c in self.commands if c.get("type") == "run"]

    @property
    def launched_prompts(self) -> list[str]:
        """The prompts of the recorded ``run`` commands, in order."""
        return [str(command["prompt"]) for command in self.run_commands]

    def close(self) -> None:
        """Stop serving, close every connection, join the server thread, drop the temp dir.

        Bounded: a peer that never answers the close handshake keeps the
        ``websockets`` server busy for its 10 s close timeout, so the join
        waits longer than that and the loop is closed only once its
        thread has really exited (closing a running loop would raise and
        skip the cleanup below).  Idempotent: a second call (the
        constructor's own on a failed start, then the fixture's) finds
        the loop closed and only repeats the harmless cleanup.
        """
        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._closed.set)
        self._thread.join(timeout=30)
        if not self._thread.is_alive():
            self._loop.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


class HoldingDaemon(RecordingDaemon):
    """A :class:`RecordingDaemon` whose sub-tasks stay running until :meth:`release`.

    ``running`` is set once a sub-task was reported running; clearing
    ``gate`` holds the next ones again.  :meth:`close` releases every
    held sub-task first: a handler parked on the gate keeps the server
    from shutting down, so the base ``close`` would wait out its join.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.gate = threading.Event()
        self.running = threading.Event()
        super().__init__(**kwargs)

    async def _hold(self) -> None:
        self.running.set()
        while not self.gate.is_set():
            await asyncio.sleep(0.02)

    def release(self) -> None:
        """Let every held sub-task finish."""
        self.gate.set()

    def close(self) -> None:
        """Release the held sub-tasks, then stop serving."""
        self.release()
        super().close()


@contextmanager
def serve_recording_daemon(
    module: ModuleType,
    attribute: str,
    daemon_class: type[RecordingDaemon] = RecordingDaemon,
    **kwargs: Any,
) -> Iterator[RecordingDaemon]:
    """Serve a :class:`RecordingDaemon` and point ``module.attribute`` at its endpoint file.

    The attribute (the endpoint-file override a dispatcher consults) is
    restored and the daemon closed however the block exits, so a pytest
    fixture is ``with serve_recording_daemon(...) as daemon: yield daemon``
    and a ``unittest`` ``setUp`` is ``self.enterContext(serve_recording_daemon(...))``.

    Args:
        module: The module holding the endpoint-file attribute.
        attribute: Name of that attribute (an ``str | None``).
        daemon_class: The stand-in to serve: :class:`RecordingDaemon` or a
            subclass that answers differently.
        **kwargs: Passed to *daemon_class* (``text``, ``cost``, ...).

    Yields:
        The running daemon stand-in.
    """
    saved = getattr(module, attribute)
    daemon = daemon_class(**kwargs)
    try:
        setattr(module, attribute, str(daemon.endpoint_file))
        yield daemon
    finally:
        try:
            setattr(module, attribute, saved)
        finally:
            daemon.close()
