# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A real :class:`WebPrinter` that records what it would send to its clients."""

from __future__ import annotations

import json
import threading
from concurrent.futures import Future as ConcurrentFuture
from typing import Any

from kiss.server.web_server import Payload, WebPrinter


class WirePrinter(WebPrinter):
    """A real ``WebPrinter`` whose wire payloads are recorded in :attr:`wire`.

    Only :meth:`_send_to_ws_clients`, the one choke point through which
    ``broadcast`` pushes JSON to the connected clients, is overridden, so
    the routing of ``broadcast`` (explicit-``tabId`` events verbatim,
    thread-local ``taskId`` injection, the global fallback and the
    per-subscriber fan-out) runs unchanged, with no asyncio loop needed.
    """

    def __init__(self) -> None:
        super().__init__()
        self.wire: list[dict[str, Any]] = []
        self._wire_lock = threading.Lock()

    def _send_to_ws_clients(self, data: Payload, tab_id: str = "", about: str = "") -> None:
        """Record the decoded JSON payload *data* instead of sending it.

        A replay's slot (a future the replay's payload is set on later)
        is recorded once it is filled; a cancelled one sends nothing.
        """
        if isinstance(data, str):
            self._record(data)
        else:
            data.add_done_callback(self._record_slot)

    def _record_slot(self, slot: ConcurrentFuture[str]) -> None:
        if not slot.cancelled():
            self._record(slot.result())

    def _record(self, data: str) -> None:
        with self._wire_lock:
            self.wire.append(json.loads(data))
