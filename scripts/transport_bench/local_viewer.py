# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A local client of the benchmark: the daemon connection a ``run_agent`` or CLI run holds.

Connects through the daemon's endpoint file with the code a real local
client uses (:func:`kiss.agents.sorcar.local_endpoint.connect`, the
frames read by :class:`kiss.agents.sorcar.daemon_client._Inbox`, the
commands sent by :func:`kiss.agents.sorcar.daemon_client._send`) and
obeys the line protocol of ``page_viewer.mjs``: one JSON command per
line on stdin (``connects``, ``open``, ``send``, ``rr``, ``collect``,
``replay``, ``quit``), one JSON answer per line on stdout.

    python local_viewer.py <endpoint file>
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from websockets.exceptions import ConnectionClosed

from kiss.agents.sorcar import daemon_client, local_endpoint

Listener = Callable[[dict[str, Any]], bool]
"""Called with every event; returns whether it is done listening."""


def answer(obj: dict[str, Any]) -> None:
    """Write one answer line."""
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


class Client:
    """One local connection: authenticated, its events handed to the listeners."""

    def __init__(self, endpoint_file: Path) -> None:
        self.endpoint_file = endpoint_file
        self.listeners: list[Listener] = []
        self.lock = threading.Lock()

    def dial(self) -> tuple[Any, daemon_client._Inbox, int]:
        """Connect and ping; return the socket, its inbox and the nanoseconds to the pong."""
        started = time.monotonic_ns()
        ws = local_endpoint.connect(
            self.endpoint_file, max_size=daemon_client._MAX_LINE_BYTES, parts=True, bundle=True,
            slices=True,
        )
        inbox = daemon_client._Inbox(ws, self.endpoint_file, "")
        daemon_client._send(ws, {"type": "ping"})
        while True:
            event = inbox.recv_event(30.0)
            if isinstance(event, dict) and event.get("type") == "pong":
                return ws, inbox, time.monotonic_ns() - started

    def open(self) -> int:
        """Open the connection every later command uses and start reading it."""
        self.ws, self.inbox, span = self.dial()
        threading.Thread(target=self._read, daemon=True).start()
        return span

    def _read(self) -> None:
        """Hand every event to the listeners until the connection closes."""
        while True:
            try:
                event = self.inbox.recv_event(3600.0)
            except (ConnectionClosed, TimeoutError):
                return
            if not isinstance(event, dict):
                continue
            with self.lock:
                self.listeners = [listen for listen in self.listeners if not listen(event)]

    def listen(self, listener: Listener) -> None:
        """Hand every later event to *listener* until it returns true."""
        with self.lock:
            self.listeners.append(listener)

    def next(self, accepts: Callable[[dict[str, Any]], bool]) -> queue.SimpleQueue[dict[str, Any]]:
        """Return a queue that gets the first event *accepts* returns true for."""
        got: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()

        def listener(event: dict[str, Any]) -> bool:
            if not accepts(event):
                return False
            got.put(event)
            return True

        self.listen(listener)
        return got

    def send(self, cmd: dict[str, Any]) -> None:
        """Send one command."""
        daemon_client._send(self.ws, cmd)


def connects(client: Client, count: int) -> list[int]:
    """Time *count* fresh connections, dial to first pong."""
    spans = []
    for _ in range(count):
        ws, _inbox, span = client.dial()
        spans.append(span)
        ws.close()
    return spans


def matches(event: dict[str, Any], match: dict[str, Any]) -> bool:
    """Return whether *event* has every field of *match*."""
    return all(event.get(key) == value for key, value in match.items())


def round_trips(
    client: Client, cmd: dict[str, Any], match: dict[str, Any], count: int,
) -> dict[str, Any]:
    """Time *count* round trips of *cmd*, one after the other; a reply has the fields of *match*."""
    spans = []
    error = ""
    for _ in range(count):
        started = time.monotonic_ns()
        got = client.next(lambda event: matches(event, match))
        client.send(cmd)
        error = str(got.get(timeout=120.0).get("error") or "")
        spans.append(time.monotonic_ns() - started)
    return {"spans": spans, "error": error}


def collect(client: Client, run_id: str, n: int) -> None:
    """Answer once the *n* stamped events of workload *run_id* have arrived."""
    prefix = run_id + ":"
    spans: list[int] = []
    gaps: list[int] = []
    state = {"ordered": True, "first": 0, "last": 0}

    def listener(event: dict[str, Any]) -> bool:
        text = str(event.get("text", ""))
        if event.get("type") != "text_delta" or not text.startswith(prefix):
            return False
        at = time.monotonic_ns()
        _, seq, stamp, _ = text.split(":", 3)
        if int(seq) != len(spans):
            state["ordered"] = False
        state["first"] = state["first"] or int(stamp)
        if spans:
            gaps.append(at - state["last"])
        state["last"] = at
        spans.append(at - int(stamp))
        if len(spans) < n:
            return False
        answer({
            "op": "collect", "id": run_id, "ordered": state["ordered"], "spans": spans,
            "gaps": gaps, "total": at - state["first"],
        })
        return True

    client.listen(listener)
    answer({"op": "armed", "id": run_id})


def replay(client: Client, cmd: dict[str, Any]) -> dict[str, Any]:
    """Send the ``resumeSession`` *cmd* and time the tab's ``task_events``."""
    started = time.monotonic_ns()
    got = client.next(
        lambda event: event.get("type") == "task_events" and event.get("tabId") == cmd["tabId"],
    )
    client.send(cmd)
    event = got.get(timeout=600.0)
    span = time.monotonic_ns() - started
    return {"ns": span, "events": len(event["events"]), "chars": len(json.dumps(event))}


def main() -> None:
    """Obey the driver's commands until ``quit`` or EOF."""
    client = Client(Path(sys.argv[1]))
    for line in sys.stdin:
        req = json.loads(line)
        op = req["op"]
        if op == "connects":
            answer({"op": op, "spans": connects(client, req["count"])})
        elif op == "open":
            answer({"op": op, "ns": client.open()})
        elif op == "send":
            client.send(req["cmd"])
        elif op == "rr":
            match = {"type": req["reply"], **req.get("match", {})}
            answer({"op": op, **round_trips(client, req["cmd"], match, req["count"])})
        elif op == "await":
            client.next(lambda event: matches(event, req["match"])).get(timeout=600.0)
            answer({"op": op})
        elif op == "collect":
            collect(client, req["id"], req["n"])
        elif op == "replay":
            answer({"op": op, **replay(client, req["cmd"])})
        elif op == "quit":
            break


if __name__ == "__main__":
    main()
