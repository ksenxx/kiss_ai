#!/usr/bin/env python3
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Probe kiss-web's local WebSocket endpoint for in-flight agent tasks.

Called by ``install.sh`` BEFORE it restarts the running ``kiss-web``
daemon.  Without this guard, the installer silently killed any
in-flight agent task — the bug that turned a multi-step task into
``"Task interrupted by server restart/shutdown"`` on task_history rows
3233/3234.

Wire protocol
=============

The daemon publishes its URL and a local token in ``sorcar-local.json``
in its state directory (see ``kiss.agents.sorcar.local_endpoint``).
The probe connects to that URL, authenticates as a local client and
speaks the daemon's JSON protocol:

* Request:  ``{"type":"activeTasksQuery"}``, with ``"holdSeconds":<n>``
  when the asker stops or restarts the daemon right after an idle answer:
  an idle daemon then admits no task for that long (one it admitted
  after its answer would be ended with it); an older daemon ignores it.
* Response: ``{"type":"activeTasksResponse","count":<int>,"tabs":[...],
  "restartPendingFile":<path>}`` -- the last key only from a daemon that
  finishes a deferred restart by itself (``kiss.server.deferred_restart``).

Output
======

For a daemon that names a ``restartPendingFile``, busy or idle, that
path is the one line on stdout: ``install.sh`` records there the restart
it defers, or the update it leaves to the daemon to make.  Nothing is
printed otherwise.

Exit codes
==========

* ``0`` — safe to kill: the endpoint file is absent, the connect was
  actively refused (stale file but no listener), OR the daemon
  reported ``count == 0``.
* ``1`` — NOT safe to kill: ``count > 0`` (in-flight tasks present), OR
  the probe could not be completed (timeout, malformed response,
  unexpected message type).  Matches the conservative "alive +
  active-tasks uncertain → skip" policy in ``daemonHealth.js``.

Environment
===========

* ``KISS_SORCAR_LOCAL`` — the endpoint file to probe.  ``install.sh``
  and ``reinstall-kiss-web-when-idle.sh`` name one per state directory
  they ask.  Default: ``sorcar-local.json`` in the state directory of
  the app this interpreter belongs to (``kiss.core.config.kiss_home``:
  ``$KISS_HOME``, else the home of the app's brand, ``~/.kiss`` for
  the stock one); under an interpreter without the app, in
  ``$KISS_HOME``, else ``~/.kiss``.
* ``KISS_ACTIVE_TASKS_TIMEOUT`` — connect+read timeout in seconds
  (default ``2.0``; ``5.0`` on Windows, where a refused loopback
  connect is only reported after ~2 s of SYN retransmits and would
  otherwise be mistaken for a timeout, i.e. a live daemon).
* ``KISS_ACTIVE_TASKS_STRICT`` — when set to ``1``, a daemon that does
  not understand ``activeTasksQuery`` exits ``1`` instead of ``0``: it
  may well be running tasks, it just cannot say.  This is the
  ``unsupported-query`` policy of ``daemonHealth.js``; install.sh's
  runtime setup uses it because it restarts a daemon it did not build.
* ``KISS_ACTIVE_TASKS_HANDOVER`` — when set to ``1``, an idle daemon
  that names no ``restartPendingFile`` exits ``1`` instead of ``0``: the
  caller has an update to leave to the daemon, and this one cannot take
  it.  So does an endpoint file that is there and cannot be read: the
  daemon that wrote it may run.  Together with the strict policy, exit
  ``0`` with nothing on stdout then means that no daemon is there.
* ``KISS_ACTIVE_TASKS_HOLD`` — the ``holdSeconds`` to ask for; none
  when unset or no positive number.
"""

from __future__ import annotations

import json
import os
import ssl
import sys
import time
from pathlib import Path

DEFAULT_TIMEOUT = 5.0 if sys.platform == "win32" else 2.0


def _default_endpoint_file() -> Path:
    """Return the endpoint file of the daemon this interpreter's app runs.

    The app knows its state directory, which a white-label brand names
    after itself (``~/.s10s``).  An interpreter that cannot import the
    app (a bare ``python3``) cannot know the brand: ``$KISS_HOME``, else
    the stock ``~/.kiss``.
    """
    try:
        from kiss.core.config import kiss_home
    except ImportError:
        env = os.environ.get("KISS_HOME")
        home = Path(env) if env else Path.home() / ".kiss"
    else:
        home = kiss_home()
    return home / "sorcar-local.json"


def _classify_message(msg: object) -> str:
    """Classify a parsed JSON frame from the daemon into one of:

    * ``"response"`` — the awaited ``activeTasksResponse``.
    * ``"old-daemon"`` — an ``{"type":"error","text":"Unknown command:
      activeTasksQuery"}`` broadcast from a pre-``activeTasksQuery``
      daemon.  Treated as "safe to kill" because such a daemon predates
      the in-flight-task accounting we are gating on; killing it cannot
      abort a task that the new accounting would have flagged.
    * ``"skip"`` — any other broadcast frame (event, log, etc.) the
      daemon happened to push to every connected client.  The caller
      should keep reading.
    """
    if not isinstance(msg, dict):
        return "skip"
    msg_type = msg.get("type")
    if msg_type == "activeTasksResponse":
        return "response"
    if msg_type == "error":
        text = msg.get("text")
        if isinstance(text, str) and "Unknown command: activeTasksQuery" in text:
            return "old-daemon"
    return "skip"


def _read_endpoint(endpoint_file: Path) -> tuple[str, str, str | None] | None:
    """Return ``(url, token, ca)`` from the endpoint file, ``None`` when there is no such file.

    Raises:
        ValueError: The file names no endpoint or cannot be read.  One in
            a directory that cannot be searched counts: it may be there.
    """
    try:
        text = endpoint_file.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        raise ValueError(str(exc)) from exc
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    url, token, ca = data.get("url"), data.get("token"), data.get("ca")
    if not isinstance(url, str) or not isinstance(token, str) or not url or not token:
        raise ValueError("no url and token")
    return url, token, ca if isinstance(ca, str) else None


def _probe_active_tasks(
    endpoint_file: Path, timeout: float, strict: bool = False, handover: bool = False,
    hold: float = 0.0,
) -> tuple[int, str]:
    """Probe the kiss-web daemon for active tasks.

    Returns a ``(exit_code, message)`` tuple.  ``exit_code`` follows
    the module docstring's contract (0 safe, 1 unsafe; with *strict*
    a daemon that cannot answer the query is unsafe too, with
    *handover* one that names no ``restartPendingFile``).  A positive
    *hold* is the ``holdSeconds`` the query asks for.  ``message``
    is a single human-readable line written to stderr by ``main``; the
    ``restartPendingFile`` of the daemon is printed to stdout here (see
    Output above).

    The reader is a loop rather than a single ``recv`` because the
    daemon registers every connected client as a broadcast
    destination: unrelated events can land on the wire BEFORE our
    ``activeTasksResponse``.  Frames are consumed until the response
    we asked for arrives, the specific ``Unknown command:
    activeTasksQuery`` error shows the daemon predates the accounting
    we need to defer to, or the deadline elapses.
    """
    try:
        endpoint = _read_endpoint(endpoint_file)
    except ValueError:
        if handover:
            return 1, (
                f"kiss-web endpoint file {endpoint_file} cannot be read, so a "
                "kiss-web that runs cannot be asked; remove the file if none runs."
            )
        endpoint = None
    if endpoint is None:
        return 0, (
            f"kiss-web endpoint file not present at {endpoint_file}; "
            "nothing to defer to."
        )
    url, token, ca = endpoint
    try:
        from websockets.exceptions import ConnectionClosed, InvalidHandshake
        from websockets.sync.client import connect
    except ImportError as exc:
        return 1, f"kiss-web probe cannot import websockets ({exc}); refusing to kill."
    # The daemon serves loopback without TLS (``ws://``); ``ssl=`` is
    # only valid, and only needed, for a ``wss://`` endpoint.
    ssl_ctx: ssl.SSLContext | None = None
    if url.startswith("wss://"):
        ssl_ctx = ssl.create_default_context(cafile=ca) if ca else ssl.create_default_context()
    deadline = time.monotonic() + timeout
    try:
        with connect(
            url, ssl=ssl_ctx, open_timeout=timeout, close_timeout=1.0,
            compression=None,
        ) as ws:
            ws.send(json.dumps({"type": "auth", "token": token}))
            query: dict[str, object] = {"type": "activeTasksQuery"}
            if hold > 0:
                query["holdSeconds"] = hold
            ws.send(json.dumps(query))
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return 1, (
                        f"kiss-web probe at {url} timed out waiting for "
                        "activeTasksResponse; refusing to kill."
                    )
                try:
                    raw = ws.recv(timeout=remaining)
                except TimeoutError:
                    continue
                try:
                    candidate = json.loads(raw)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                kind = _classify_message(candidate)
                if kind == "response":
                    msg = candidate
                    break
                if kind == "old-daemon":
                    if strict:
                        return 1, (
                            f"kiss-web daemon at {url} predates the "
                            "activeTasksQuery handler; its tasks are "
                            "unknown.  Refusing to kill."
                        )
                    return 0, (
                        f"kiss-web daemon at {url} predates the "
                        "activeTasksQuery handler (responded 'Unknown "
                        "command: activeTasksQuery'); cannot have "
                        "in-flight-task accounting to defer to — safe "
                        "to kill so install.sh can replace it."
                    )
    except ConnectionRefusedError:
        return 0, (
            f"kiss-web at {url} refused connection (stale endpoint file, "
            "daemon dead); safe to kill."
        )
    except ConnectionClosed:
        return 1, (
            f"kiss-web probe at {url} closed before sending "
            "activeTasksResponse; refusing to kill."
        )
    except (TimeoutError, OSError, InvalidHandshake) as exc:
        return 1, (
            f"kiss-web probe at {url} failed "
            f"({exc.__class__.__name__}: {exc}); refusing to kill."
        )

    assert isinstance(msg, dict)  # _classify_message returns "response" only for dicts.
    count = msg.get("count")
    # ``type(...) is int``: a JSON ``false`` (a ``bool``, which is an ``int``)
    # is no count.
    if type(count) is not int or count < 0:
        return 1, (
            f"kiss-web probe at {url} returned non-integer "
            f"count {count!r}; refusing to kill."
        )
    restart_pending_file = msg.get("restartPendingFile")
    if isinstance(restart_pending_file, str) and restart_pending_file:
        print(restart_pending_file)
    elif handover:
        return 1, (
            f"kiss-web at {url} names no file to leave an update in; "
            "it cannot take one over."
        )
    if count > 0:
        tabs_raw = msg.get("tabs") or []
        tabs = [t for t in tabs_raw if isinstance(t, str)]
        return 1, (
            f"kiss-web has {count} in-flight task(s): "
            f"{', '.join(tabs) if tabs else '<unnamed>'}.  Refusing to kill."
        )
    return 0, f"kiss-web is idle (count=0) at {url}; safe to kill."


def _seconds(name: str, default: float) -> float:
    """The number of seconds the environment variable *name* holds, else *default*."""
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def main(argv: list[str] | None = None) -> int:
    """Run the probe and write a status line to stderr."""
    del argv  # No CLI args; configured via environment variables.
    env = os.environ.get("KISS_SORCAR_LOCAL")
    endpoint_file = Path(env) if env else _default_endpoint_file()
    timeout = _seconds("KISS_ACTIVE_TASKS_TIMEOUT", DEFAULT_TIMEOUT)
    strict = os.environ.get("KISS_ACTIVE_TASKS_STRICT") == "1"
    handover = os.environ.get("KISS_ACTIVE_TASKS_HANDOVER") == "1"
    hold = _seconds("KISS_ACTIVE_TASKS_HOLD", 0.0)
    exit_code, message = _probe_active_tasks(endpoint_file, timeout, strict, handover, hold)
    print(message, file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
