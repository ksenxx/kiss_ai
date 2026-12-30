# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared end-to-end harness for the parallel sorcar-agent tests.

Everything here is real: a real temp git repository, a real temp
SQLite history database under an isolated ``KISS_HOME``, a real
:class:`~kiss.server.json_printer.JsonPrinter`, real threads, and a
real local HTTP server speaking the OpenAI chat-completions wire
format so agents make genuine model calls without costing money.  No
mocking library, patch, fake or test double is used.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import functools
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
import uuid
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from websockets.exceptions import ConnectionClosed

import kiss.agents.sorcar.persistence as persistence
from kiss.agents.sorcar import local_endpoint
from kiss.core import config as config_module
from kiss.core import user_config
from kiss.core.models import codex_model, model_info
from kiss.core.utils import rmtree_force
from kiss.server import agent_state
from kiss.server.json_printer import JsonPrinter
from kiss.server.task_runner import wait_for_thread_start
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import wait_for as wait_for  # re-exported for the server tests
from kiss.tests.persistence_helpers import (
    drain_leftover_workers,
    keep_leftover_worker,
    redirect_db,
    restore_db,
    retire_when_drained,
)
from kiss.tests.server.conftest import init_repo

# The stand-in server speaks the OpenAI chat-completions wire format,
# so any OpenAI-family model name routes to it once ``model_config``
# supplies ``base_url``.  No request ever leaves the machine.
STANDIN_MODEL = "gpt-4o-mini"


def tool_call_response(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Build an OpenAI chat-completions body holding one tool call."""
    return {
        "id": "chatcmpl-kiss-test",
        "object": "chat.completion",
        "created": 0,
        "model": STANDIN_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{name}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }


def finish_response(summary: str = "done") -> dict[str, Any]:
    """Build a response whose single tool call is ``finish``."""
    return tool_call_response(
        "finish", {"success": "true", "summary_in_html": summary}
    )


def _sse_chunks(body: dict[str, Any]) -> list[bytes]:
    """Split a completion *body* into server-sent-event stream chunks.

    The production model client always requests
    ``stream=True, stream_options={"include_usage": True}``, so the
    stand-in has to answer in the streaming wire format: one chunk
    announcing the tool call, one carrying its JSON arguments, one
    finish-reason chunk, a usage-only chunk, then ``[DONE]``.
    """
    choice = body["choices"][0]
    message = choice["message"]
    call = message["tool_calls"][0]
    base = {
        "id": body["id"],
        "object": "chat.completion.chunk",
        "created": body["created"],
        "model": body["model"],
    }

    def frame(payload: dict[str, Any]) -> bytes:
        return b"data: " + json.dumps({**base, **payload}).encode() + b"\n\n"

    return [
        frame(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": message.get("content") or "",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": call["id"],
                                    "type": "function",
                                    "function": {
                                        "name": call["function"]["name"],
                                        "arguments": "",
                                    },
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            }
        ),
        frame(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "arguments": call["function"][
                                            "arguments"
                                        ],
                                    },
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
                "usage": None,
            }
        ),
        frame(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": choice["finish_reason"],
                    }
                ],
                "usage": None,
            }
        ),
        frame({"choices": [], "usage": body["usage"]}),
        b"data: [DONE]\n\n",
    ]


class StandInModelServer:
    """A local OpenAI-compatible endpoint driven by a Python callback.

    The callback receives the decoded request body of every chat
    completion call and returns the response body to send back, so a
    test can script exactly what each agent does (finish immediately,
    run a shell command, block until the test releases it, ...).
    ``handler_class`` may be overridden by a subclass that needs to see
    the raw request (headers, scripted HTTP failures).
    """

    handler_class: type[BaseHTTPRequestHandler]

    def __init__(
        self, responder: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> None:
        """Start the server on a free loopback port.

        Args:
            responder: Callable mapping a decoded request body to the
                chat-completions response body to return.
        """
        self.responder = responder
        server = ThreadingHTTPServer(("127.0.0.1", 0), self.handler_class)
        # The connection ``select`` announced may be gone when the serving loop
        # accepts it (accept(2)); an accept with no deadline then blocks for good
        # and ``shutdown``, which waits for the loop, with it.
        server.socket.settimeout(0.5)
        server.responder = responder  # type: ignore[attr-defined]
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{server.server_port}/v1"

    @property
    def model_config(self) -> dict[str, Any]:
        """The ``model_config`` kwarg routing an agent at this server."""
        return {"base_url": self.url, "api_key": "kiss-test-key"}

    def stop(self) -> None:
        """Shut the server down and join its thread."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


class _StandInHandler(BaseHTTPRequestHandler):
    """Dispatch every POST to the owning server's responder callback."""

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        """Answer a chat-completions request via the server's responder."""
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            request = json.loads(raw.decode("utf-8"))
        except ValueError:  # pragma: no cover — defensive
            request = {}
        responder = self.server.responder  # type: ignore[attr-defined]
        completion = responder(request)
        if request.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for chunk in _sse_chunks(completion):
                self.wfile.write(chunk)
                self.wfile.flush()
            return
        body = json.dumps(completion).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence the default stderr access log."""


StandInModelServer.handler_class = _StandInHandler


def request_text(request: dict[str, Any]) -> str:
    """Return all message text of a chat-completions *request*.

    Lets a responder route on a marker string the test put in the
    prompt, so each agent in a fan-out can be scripted separately.
    """
    parts: list[str] = []
    for message in request.get("messages", []):
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(
                    block.get("text"), str
                ):
                    parts.append(block["text"])
    return "\n".join(parts)


def asks_for(request: dict[str, Any], task: str) -> bool:
    """Return whether the prompt of *request* gives the one-line *task* as its task.

    The prompt need not end there: a note on the memories may follow.
    """
    heading = r"^# Task[^\n]*\n+"
    return bool(re.search(heading + re.escape(task) + "$", request_text(request), re.MULTILINE))


def tool_names(request: dict[str, Any]) -> list[str]:
    """Return the function names of the ``tools`` array of a chat-completions *request*."""
    return [
        tool["function"]["name"]
        for tool in request.get("tools", [])
        if isinstance(tool, dict) and "function" in tool
    ]


def system_text(request: dict[str, Any]) -> str:
    """Return the system message of a chat-completions *request* (the run's system prompt).

    ``""`` when the request carries no system message.
    """
    for message in request.get("messages", []):
        if message.get("role") == "system":
            content = message.get("content")
            return content if isinstance(content, str) else str(content)
    return ""


class CapturePrinter(JsonPrinter):
    """Real :class:`JsonPrinter` that also records broadcast events."""

    def __init__(self) -> None:
        """Create a printer with an empty capture buffer."""
        super().__init__()
        self.captured: list[dict[str, Any]] = []
        self._capture_lock = threading.Lock()

    def broadcast(self, event: dict[str, Any]) -> None:
        """Record *event*, then run the real broadcast logic."""
        with self._capture_lock:
            self.captured.append(dict(event))
        super().broadcast(event)

    def events_of_type(self, event_type: str) -> list[dict[str, Any]]:
        """Return every captured event whose ``type`` is *event_type*."""
        with self._capture_lock:
            return [e for e in self.captured if e.get("type") == event_type]

    def clear(self) -> None:
        """Forget every event captured so far."""
        with self._capture_lock:
            self.captured.clear()


class TaskCapturePrinter(CapturePrinter):
    """A :class:`CapturePrinter` that records each event with its ``taskId`` already injected."""

    def broadcast(self, event: dict[str, Any]) -> None:
        """Inject the calling thread's ``taskId``, then record and broadcast the event."""
        super().broadcast(self._inject_task_id(event))


class IsolatedKissHome:
    """An isolated ``KISS_HOME`` + history DB + scratch git repo.

    Guarantees the real ``~/.kiss`` and the developer's checkout are
    never touched: the history database, the ``config.json`` consulted
    by :mod:`kiss.core.user_config`, and the git repository the
    agents work in all live under one throwaway temp directory.
    """

    def __init__(self, prefix: str = "kiss-parallel-harness-") -> None:
        """Redirect persistence + ``KISS_HOME`` into a fresh temp dir.

        Raises:
            AssertionError: A task thread an earlier daemon left alive is
                still running after a bounded join: it may still write
                the process-wide history database this would redirect.
        """
        drain_leftover_workers(30.0)
        self.tmpdir = Path(tempfile.mkdtemp(prefix=prefix))
        self.kiss_home = self.tmpdir / ".kiss"
        self.repo = self.tmpdir / "repo"
        self._saved_env = os.environ.get("KISS_HOME")
        # user_config prefers its module-global override over
        # $KISS_HOME, and other test modules set it, so pin both.
        module_globals = vars(user_config)
        self._saved_cfg: tuple[Any, Any] = (
            module_globals.get("CONFIG_DIR"),
            module_globals.get("CONFIG_PATH"),
        )
        try:
            self.kiss_home.mkdir(parents=True, exist_ok=True)
            init_repo(self.repo)
            os.environ["KISS_HOME"] = str(self.kiss_home)
            user_config.CONFIG_DIR = self.kiss_home  # type: ignore[attr-defined]
            user_config.CONFIG_PATH = self.kiss_home / "config.json"  # type: ignore[attr-defined]
            # The previous home's task-owner marker is set aside too, so the
            # marker this home mints is released before the directory goes.
            # redirect_db changes persistence only once nothing can fail.
            self._saved_db = redirect_db(self.kiss_home)
        except BaseException:
            # A failed construction leaves nothing behind; the caller gets
            # no object to clean up.
            self._restore_env_and_delete()
            raise

    def write_config(self, **values: Any) -> None:
        """Write *values* into the isolated ``config.json``."""
        path = self.kiss_home / "config.json"
        existing: dict[str, Any] = {}
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
        existing.update(values)
        path.write_text(json.dumps(existing), encoding="utf-8")

    def cleanup(self) -> None:
        """Restore global state and delete the temp directory.

        While a worker a join left running (or still to start) has not
        ended only the registry is emptied now, and the rest waits for
        :func:`~kiss.tests.persistence_helpers.drain_leftover_workers`:
        closing the DB would make the worker reopen it at the restored (or
        the next test's) path, and removing the home would pull its files
        from under it.  The state of a run that has not started its worker
        stays registered until then too: the run's dispatcher looks it up
        there to drop the worker when a Stop cancels the start, and one
        that found a replacement would leave this state owning a worker
        that never starts.
        """
        with agent_state.STATE_LOCK:
            for key, state in list(agent_state.agent_states.items()):
                thread = state.task_thread
                if thread is None or thread.ident is not None:
                    del agent_state.agent_states[key]
        retire_when_drained(self._retire)

    def _retire(self) -> None:
        """Empty the registry, restore the DB and the environment, delete the temp directory."""
        with agent_state.STATE_LOCK:
            agent_state.agent_states.clear()
        try:
            restore_db(self._saved_db)
        finally:
            self._restore_env_and_delete()

    def _restore_env_and_delete(self) -> None:
        try:
            if self._saved_env is None:
                os.environ.pop("KISS_HOME", None)
            else:
                os.environ["KISS_HOME"] = self._saved_env
            for name, value in zip(
                ("CONFIG_DIR", "CONFIG_PATH"), self._saved_cfg, strict=True,
            ):
                # hasattr is always true: the module's __getattr__ serves
                # the lazy default; only a real override can be deleted.
                if value is not None:
                    setattr(user_config, name, value)
                elif name in vars(user_config):
                    delattr(user_config, name)
        finally:
            # The scratch repo's ``.git/objects`` are read-only, which plain
            # ``rmtree`` cannot delete on Windows; a file still open elsewhere
            # (a straggling process) keeps the cleanup best-effort as before.
            try:
                rmtree_force(self.tmpdir)
            except OSError:
                pass


# Every credential the model resolver reads: each provider's API key
# (from the resolver's own routing tables) and the Bedrock forms.
_PROVIDER_KEYS = (
    *sorted(
        {p.api_key_name for p in model_info.OPENAI_COMPATIBLE_PROVIDERS}
        | {name for _prefix, _label, name in model_info._NATIVE_PROVIDERS if name},
    ),
    "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)

# Enough for git (and every other POSIX tool the agent shells out to)
# while excluding the per-user and Homebrew directories the vendor
# CLIs are installed into.
_MINIMAL_POSIX_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"


def _path_without_vendor_clis() -> str:
    """Return a ``PATH`` that still resolves git but hides ``claude``/``codex``.

    POSIX uses the fixed system directories.  Windows has no such
    convention (git lives under ``Program Files``, the CLIs are
    ``.cmd`` shims under ``%APPDATA%\\npm``), so the current ``PATH`` is
    kept minus every directory a vendor CLI resolves from.
    """
    if sys.platform != "win32":
        return _MINIMAL_POSIX_PATH
    entries = [e for e in os.environ.get("PATH", "").split(os.pathsep) if e]
    for cli in ("claude", "codex"):
        while (found := shutil.which(cli, path=os.pathsep.join(entries))) is not None:
            hidden = Path(found).parent.resolve()
            kept = [e for e in entries if Path(e).resolve() != hidden]
            if len(kept) == len(entries):
                break  # resolved from the working directory, not from PATH
            entries = kept
    return os.pathsep.join(entries)


class OfflineFastModel:
    """Make the auto-commit message generator run without any provider.

    Auto-commit asks
    :func:`~kiss.core.models.model_info.get_fast_model` for a cheap
    model and runs one non-agentic LLM call to write the commit
    subject.  That call is the one place in the worktree cleanup path
    that would otherwise leave the machine (and cost money) even
    though the agents themselves are pointed at a local stand-in
    server.

    Entering this context empties the provider credentials the
    resolver reads and hides the ``claude`` / ``codex`` CLIs it falls
    back to (the ``codex`` bundled with an installed Codex desktop app
    included, which ``find_codex_executable`` finds off ``PATH``), so
    ``get_fast_model()`` answers ``"No model"`` and
    ``auto_commit_changes`` takes its documented fallback message
    path.  The real commit still happens; only the message wording
    changes.
    """

    def __init__(self) -> None:
        """Capture nothing yet; state is saved on ``__enter__``."""
        self._saved_keys: dict[str, str] = {}
        self._saved_env: dict[str, str | None] = {}
        self._saved_path: str | None = None
        self._saved_ui_paths: tuple[str, ...] = ()

    def __enter__(self) -> OfflineFastModel:
        """Empty the provider credentials and trim ``PATH``.

        Whatever stops this half-way (the resolver raising, a model that
        is still found, an interrupt) puts everything back first: a
        ``with`` statement does not call ``__exit__`` when ``__enter__``
        raises, and the tests that follow share this process.
        """
        from kiss.core import config as config_module

        keys = config_module.DEFAULT_CONFIG
        self._saved_path = os.environ.get("PATH")
        self._saved_ui_paths = codex_model._UI_CANDIDATE_PATHS
        try:
            for name in _PROVIDER_KEYS:
                self._saved_keys[name] = getattr(keys, name)
                setattr(keys, name, "")
                self._saved_env[name] = os.environ.pop(name, None)
            os.environ["PATH"] = _path_without_vendor_clis()
            codex_model._UI_CANDIDATE_PATHS = ()
            fast = model_info.get_fast_model()
            if fast != "No model":
                raise AssertionError(f"a fast model is still configured offline: {fast}")
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        """Restore the credentials and ``PATH``."""
        from kiss.core import config as config_module

        keys = config_module.DEFAULT_CONFIG
        for name, value in self._saved_keys.items():
            setattr(keys, name, value)
        for env_name, env_value in self._saved_env.items():
            if env_value is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = env_value
        if self._saved_path is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = self._saved_path
        codex_model._UI_CANDIDATE_PATHS = self._saved_ui_paths


def history_rows() -> list[dict[str, Any]]:
    """Return every ``task_history`` row of the isolated DB as dicts."""
    conn = persistence._get_db()
    cursor = conn.execute(
        "SELECT id, chat_id, parent_task_id, task, is_parallel "
        "FROM task_history ORDER BY timestamp"
    )
    return [
        {
            "id": row[0],
            "chat_id": row[1],
            "parent_task_id": row[2],
            "task": row[3],
            "is_parallel": bool(row[4]),
        }
        for row in cursor.fetchall()
    ]


def shutdown_server(server: RemoteAccessServer, loop: asyncio.AbstractEventLoop) -> None:
    """Stop *server* on *loop* and settle every other task still pending there.

    Closes the listener (and with it every established local connection),
    removes the endpoint file and joins the handlers before the loop stops.
    A shutdown that overruns its 30 s or fails raises here, so the caller
    does not close a loop that is still running.
    """
    run_on_loop(loop, _settle_server(server), timeout=30)


def run_on_loop(
    loop: asyncio.AbstractEventLoop, coro: Coroutine[Any, Any, Any], timeout: float,
) -> Any:
    """Run *coro* on *loop* and return its result within *timeout* seconds.

    A run that overruns is cancelled on the loop as the ``TimeoutError`` is
    raised: a start left waiting would hold the server's lifecycle lock, and
    the shutdown after it would wait for that lock until its own timeout.
    """
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    try:
        return future.result(timeout=timeout)
    finally:
        future.cancel()


async def _settle_server(server: RemoteAccessServer) -> None:
    await server.stop_async()
    pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for t in pending:
        t.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


def _still_owns(state: agent_state.AgentState, thread: threading.Thread) -> bool:
    return state.task_thread is thread


def _pending_start(state: agent_state.AgentState, thread: threading.Thread) -> bool:
    # Under the lock ``_cmd_run`` holds across ``thread.start()``.
    with agent_state.STATE_LOCK:
        return thread.ident is None and state.task_thread is thread


def join_task_threads(timeout: float) -> list[tuple[str, threading.Thread]]:
    """Join every registered task thread for up to *timeout* seconds each.

    A thread its run registered but has not started yet is waited for
    first (``join`` raises on it); one whose run drops it unstarted is
    done.  Every straggler is also kept, with its run's state, as a
    leftover worker (:func:`~kiss.tests.persistence_helpers.keep_leftover_worker`),
    so no home is cleaned up or redirected under it until it has ended.

    Returns:
        The ``(tab_id, thread)`` pairs still alive (or still waiting to
        start) after their join.
    """
    stragglers = []
    for state in agent_state.snapshot():
        # Read once: the worker clears ``task_thread`` as it ends.
        thread = state.task_thread
        if thread is None:
            continue
        deadline = time.monotonic() + timeout
        owns = functools.partial(_still_owns, state, thread)
        if wait_for_thread_start(thread, owns, deadline):
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        pending_start = functools.partial(_pending_start, state, thread)
        if pending_start() or thread.is_alive():
            stragglers.append((state.tab_id, thread))
            keep_leftover_worker(thread, pending_start)
    return stragglers


def stop_loop(loop: asyncio.AbstractEventLoop, thread: threading.Thread) -> None:
    """Stop *loop*, join its *thread* and close it only once the thread has ended."""
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    if thread.is_alive():
        raise AssertionError("the daemon's loop thread is still running; not closing its loop")
    loop.close()


@contextlib.contextmanager
def serve_local_daemon(endpoint_file: str, work_dir: str) -> Iterator[RemoteAccessServer]:
    """Serve a real daemon over *endpoint_file* on its own loop thread for the block.

    The pytest-fixture counterpart of :meth:`LocalDaemonTestCase.start_daemon`:
    the task threads are joined first (a straggler fails the block after the
    shutdown), the server is shut down (pending tasks settled) even when its
    start failed or timed out, and the loop is always stopped, joined and
    closed only once its thread has ended.

    Args:
        endpoint_file: The local endpoint file the daemon listens on.
        work_dir: The daemon's work directory.

    Yields:
        The started server.
    """
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        server = RemoteAccessServer(local_endpoint_file=endpoint_file, work_dir=work_dir)
        try:
            run_on_loop(loop, server.start_private_async(), timeout=30)
            yield server
        finally:
            try:
                stragglers = join_task_threads(30.0)
            finally:
                shutdown_server(server, loop)
            if stragglers:
                raise AssertionError(f"task threads still alive after 30s: {stragglers}")
    finally:
        stop_loop(loop, thread)


def override_attribute(test: unittest.TestCase, owner: Any, name: str, value: Any) -> None:
    """Set ``owner.name`` to *value* for the rest of *test*; the cleanup restores it."""
    test.addCleanup(setattr, owner, name, getattr(owner, name))
    setattr(owner, name, value)


def restore_env(name: str, value: str | None) -> None:
    """Put environment variable *name* back to *value* (``None`` = unset).

    A cleanup for tests that change the environment:
    ``test.addCleanup(restore_env, name, os.environ.get(name))``.

    Args:
        name: The variable's name.
        value: Its value before the test, or ``None`` when it was unset.
    """
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def seed_provider_key(test: unittest.TestCase) -> None:
    """Configure a placeholder OpenAI key for the rest of *test*, on a host without keys too.

    The catalog then has runnable models (a run naming none is admitted on the
    default model, the picker offers the routers); for a test whose executor never
    reaches the provider.  Set in the environment as well, which a daemon re-reads
    the keys from as it starts.  Call it before the daemon starts, so the cleanups
    restore both only after the daemon's task threads were joined.
    """
    test.addCleanup(restore_env, "OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY"))
    os.environ["OPENAI_API_KEY"] = "kiss-test-key"
    override_attribute(test, config_module.DEFAULT_CONFIG, "OPENAI_API_KEY", "kiss-test-key")


class LocalDaemonTestCase(unittest.TestCase):
    """A real :class:`RemoteAccessServer` on its own loop thread, under an isolated home.

    ``setUp`` builds an :class:`IsolatedKissHome`; :meth:`start_daemon`
    then starts an asyncio loop on a daemon thread and serves the daemon
    over a temporary local endpoint file (``self.endpoint_file``) with
    ``self.repo`` as its work dir.  A subclass's ``setUp`` calls
    ``super().setUp()``, writes whatever config the daemon must read at
    construction (``self.home.write_config``), then calls
    ``self.start_daemon()``.

    Cleanups run in LIFO order and every step is strict: the task threads
    are joined (:meth:`join_tasks`) before the daemon stops, a shutdown
    that overruns or raises is reported, and the loop is only closed once
    its thread has ended.  A task thread still alive after the bounded
    join fails the test and keeps the home: its history.db is not closed,
    the persistence/``KISS_HOME`` globals are not restored and the temp
    directory is not removed, so the straggler cannot write into the next
    test's.  A fixture a running task may still be using while its thread
    is joined (a stand-in model server) must be created *before*
    ``super().setUp()`` so its cleanup runs after the join.
    """

    home_prefix = "kiss-local-daemon-"
    # Seconds a task thread may take to end once the test is over.
    task_join_timeout = 30.0

    def setUp(self) -> None:
        drain_leftover_workers(self.task_join_timeout)
        self.home = IsolatedKissHome(prefix=self.home_prefix)
        self.addCleanup(self.home.cleanup)
        self.tmpdir = str(self.home.tmpdir)
        self.repo = str(self.home.repo)
        self.endpoint_file = str(self.home.tmpdir / "sorcar-local.json")

    def start_daemon(self) -> None:
        """Start the loop thread and serve the daemon over ``self.endpoint_file``."""
        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.loop_thread.start()
        self.addCleanup(self._stop_loop)
        self.server = RemoteAccessServer(
            local_endpoint_file=self.endpoint_file,
            work_dir=self.repo,
        )
        # Registered before the start is awaited so a start that times
        # out is still shut down (stop_async on an unstarted server is a no-op).
        self.addCleanup(self._shutdown_server)
        self.run_on_loop(self.server.start_private_async(), timeout=30)
        self.addCleanup(self.join_tasks)

    def run_on_loop(self, coro: Coroutine[Any, Any, Any], timeout: float) -> Any:
        """Run *coro* on the daemon's loop and return its result within *timeout* seconds."""
        return run_on_loop(self.loop, coro, timeout)

    def join_tasks(self) -> None:
        """Join every registered task thread, then drop the registry.

        The daemon answers a client before its task thread has finished
        its bookkeeping (the final row write and the event writer still
        use the test's history.db), so the threads are joined before
        the states are dropped and, later, the DB is closed and the tmpdir
        removed.  A thread still alive after :attr:`task_join_timeout` is
        an error, and :meth:`IsolatedKissHome.cleanup` then leaves its DB,
        globals and home alone.
        """
        stragglers = join_task_threads(self.task_join_timeout)
        if stragglers:
            tabs = ", ".join(repr(tab_id) for tab_id, _ in stragglers)
            raise AssertionError(
                f"task thread of tab {tabs} still alive after {self.task_join_timeout}s; "
                f"its history.db is not closed and its home {self.tmpdir} is left in place"
            )
        for state in agent_state.snapshot():
            if state.agent is not None and state.agent._wt_pending:
                state.agent.discard()
        agent_state.agent_states.clear()

    def raw_run(
        self,
        extra_cmd: dict[str, Any],
        events_out: list[dict[str, Any]] | None = None,
        deadline_seconds: float = 120,
    ) -> dict[str, Any] | None:
        """Send one raw ``run`` command over the local endpoint and wait for its end.

        Bypasses :func:`kiss.server.sorcar.run` so absent or malformed
        wire fields can be sent exactly as an arbitrary/buggy client
        would.  The send is bounded (30 s) and the whole exchange has one
        deadline however many unrelated frames arrive.

        Args:
            extra_cmd: Raw fields merged into the ``run`` command.
            events_out: Optional list that receives every event the
                daemon broadcast for this run's tab, in order.
            deadline_seconds: The bound on the whole exchange.

        Returns:
            The task's last ``result`` event, or ``None`` when the
            task produced none.

        Raises:
            AssertionError: The run did not end within the deadline.
        """
        tab_id = f"raw-{uuid.uuid4().hex}"
        ws = local_endpoint.connect(Path(self.endpoint_file), open_timeout=60)
        try:
            cmd = {
                "type": "run",
                "prompt": "raw client task",
                "tabId": tab_id,
                "taskId": uuid.uuid4().hex,
                "workDir": self.repo,
                "model": "",
                **extra_cmd,
            }
            local_endpoint.send(ws, json.dumps(cmd), timeout=30)
            started = False
            result_event: dict[str, Any] | None = None
            # Without events_out only the diagnostic tail is kept, so a
            # chatty run cannot grow the client's memory without bound.
            tab_events: list[dict[str, Any]] | collections.deque[dict[str, Any]] = (
                events_out if events_out is not None else collections.deque(maxlen=5)
            )
            deadline = time.monotonic() + deadline_seconds
            while (remaining := deadline - time.monotonic()) > 0:
                try:
                    event = json.loads(ws.recv(timeout=remaining))
                except TimeoutError:
                    break
                if event.get("tabId") == tab_id:
                    tab_events.append(event)
                if event.get("type") == "result":
                    # Each test runs its task alone on a private daemon, so
                    # any result event seen here belongs to this run (a
                    # failure before the agent publishes a task-history row
                    # is keyed by tabId, a success by taskId).
                    result_event = event
                    continue
                if event.get("tabId") != tab_id or event.get("type") != "status":
                    continue
                if event.get("running"):
                    started = True
                elif started:
                    return result_event
            raise AssertionError(
                f"the run of tab {tab_id} never ended; last: {list(tab_events)[-5:]}"
            )
        finally:
            ws.close()

    def _shutdown_server(self) -> None:
        shutdown_server(self.server, self.loop)

    def _stop_loop(self) -> None:
        stop_loop(self.loop, self.loop_thread)


_BLOCKING_SEA = '''\
import pathlib
import time

from kiss.agents.seas.base.base_sea import BaseSea

_DIR = pathlib.Path(__file__).resolve().parent


class Sea(BaseSea):
    def {signature}:
        """Park until released; a run that slips through never reaches a model."""
        (_DIR / {entered!r}).write_text("1", encoding="utf-8")
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if (_DIR / {release!r}).exists():
                {on_release}
            time.sleep(0.02)
        raise RuntimeError("timed out waiting for the release")
'''


def blocking_sea_script(
    signature: str = "settings(self, settings)",
    entered: str = "entered",
    release: str = "release",
    on_release: str = 'raise RuntimeError("released")',
) -> str:
    """Return the source of a SEA whose method parks a run on two files beside the script.

    The method writes *entered* on entry, then polls for *release* and runs
    the *on_release* statement once it appears (by default it raises, so
    the run ends in setup without a model call); it raises after 60 s.

    Args:
        signature: The parked method's signature, e.g. ``"description(self)"``.
        entered: The marker file written on entry.
        release: The file whose appearance releases the method.
        on_release: The statement the released method runs.
    """
    return _BLOCKING_SEA.format(
        signature=signature, entered=entered, release=release, on_release=on_release,
    )


_TASK_WORK_SEA = '''\
from kiss.agents.seas.base.base_sea import BaseSea
from kiss.tests.server.parallel_agent_harness import run_task_work


def task_work(marker: str) -> str:
    """Run the work the test queued as *marker*."""
    return run_task_work(marker)


class Sea(BaseSea):
    def description(self):
        return "Runs a test's queued work on the task's thread."

    def settings(self, settings):
        return settings | {settings!r}

    def tools(self, tools):
        return tools + [task_work]
'''

# The work queued for the ``task_work`` tool, by the marker its task's prompt holds.
_task_work: dict[str, tuple[Callable[[], Any], Future[Any]]] = {}


def task_work_sea(model_config: dict[str, Any], **settings: Any) -> str:
    """Return the source of a SEA whose one tool of its own, ``task_work``, runs queued test code.

    A test that has to run Python on a task's real thread (a call that
    reads the thread's task, a wait a stop must end) queues it with
    :func:`queue_task_work` and runs this SEA on a prompt holding the
    marker; the model, a :class:`StandInModelServer` answering with
    :func:`task_work_reply`, calls the tool and then ``finish``.  The
    agent's run loop is the real one.

    Args:
        model_config: The stand-in's ``model_config``; the SEA's settings
            name it, so a ``submit``, which can carry none, reaches it too.
        settings: More settings of the SEA (``tool_profile="none"`` leaves
            the run ``task_work`` and ``finish`` only).
    """
    return _TASK_WORK_SEA.format(
        settings={"model": STANDIN_MODEL, "model_config": model_config, **settings},
    )


def queue_task_work(work: Callable[[], Any]) -> tuple[str, Future[Any]]:
    """Queue *work* for the task whose prompt holds the returned marker.

    Returns:
        The marker, and the future of what ``work()`` returns or raises
        on the task's thread.
    """
    marker = f"work-{uuid.uuid4().hex}"
    outcome: Future[Any] = Future()
    _task_work[marker] = (work, outcome)
    return marker, outcome


def drop_task_work(marker: str) -> None:
    """Forget the work queued as *marker* if no task has run it; its future is cancelled then.

    The cleanup of a test whose task may not get to its tool call (a
    submission that failed, a run stopped before it): the queue is this
    module's, and would keep the work for good.
    """
    queued = _task_work.pop(marker, None)
    if queued is not None:
        queued[1].cancel()


def run_task_work(marker: str) -> str:
    """Run the work queued as *marker* on the calling thread: the body of the ``task_work`` tool.

    What the work returns or raises goes to its future.  An error that
    is no :class:`Exception` (a stop of the task) is raised here too:
    the run ends with it, as it does when a stop interrupts a real tool.
    """
    work, outcome = _task_work.pop(marker)
    try:
        outcome.set_result(work())
    except BaseException as exc:  # noqa: BLE001 - handed to the test
        outcome.set_exception(exc)
        if not isinstance(exc, Exception):
            raise
    return "done"


def task_work_reply(request: dict[str, Any]) -> dict[str, Any]:
    """Answer a run of :func:`task_work_sea`: call ``task_work`` for its queued marker, else finish.

    The work is taken off the queue when the tool starts, so the request
    that follows the tool's result is answered with ``finish``.
    """
    if "task_work" in tool_names(request):
        text = request_text(request)
        for marker in list(_task_work):
            if marker in text:
                return tool_call_response("task_work", {"marker": marker})
    return finish_response()


class PromptLog:
    """A stand-in model's responder that ends each run at once and keeps what the run was asked.

    ``prompts`` holds the prompt of each run, in the order the runs
    came: the user messages of the first request of its loop, which
    carry the task as the agent built it (stripped of the blank lines
    around it).  Each is answered with ``finish`` and the next of
    *summaries* ("done" once they are used up).  A request that offers
    no ``finish`` (a helper's call) is answered the same way and not
    kept.
    """

    def __init__(self, *summaries: str) -> None:
        self.prompts: list[str] = []
        self.requests: list[dict[str, Any]] = []
        self._summaries = list(summaries)
        self._lock = threading.Lock()

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer *request* with ``finish``; keep it when it is a run's."""
        if "finish" not in tool_names(request):
            return finish_response()
        with self._lock:
            self.requests.append(request)
            self.prompts.append(request_text(
                {"messages": [m for m in request["messages"] if m.get("role") == "user"]},
            ).strip())
            return finish_response(self._summaries.pop(0) if self._summaries else "done")


def join_workers(workers: list[threading.Thread], timeout: float = 30.0) -> None:
    """Join the task *workers* a test pinned, then every registered one, and clear the registry.

    A worker clears ``state.task_thread`` before its last viewer broadcasts
    and its disposal, so a scan of the registry alone can miss a worker
    that is still running: a test pins each worker while it is parked
    (``agent_state.find_by_tab(tab).task_thread``) and passes it here.

    Raises:
        AssertionError: A worker is still alive after *timeout* seconds;
            it is kept in the leftover list and the registry is left alone.
    """
    deadline = time.monotonic() + timeout
    for worker in workers:
        worker.join(timeout=max(0.0, deadline - time.monotonic()))
    alive = [worker for worker in workers if worker.is_alive()]
    for worker in alive:
        keep_leftover_worker(worker)
    stragglers = join_task_threads(max(0.0, deadline - time.monotonic()))
    if alive or stragglers:
        raise AssertionError(f"task threads still alive after {timeout}s: {alive}, {stragglers}")
    agent_state.agent_states.clear()


def rmtree_when_drained(path: Path) -> None:
    """Remove *path* now, or once every worker a join left running has ended.

    The cleanup of a test's raw temporary directory, registered before
    :func:`join_workers`: a worker that outlived its join may still poll a
    release file there or write into its work dir.
    """
    retire_when_drained(functools.partial(shutil.rmtree, path, True))


def parked_worker(tab_id: str) -> threading.Thread:
    """Return the worker of *tab_id*'s run, read under ``STATE_LOCK`` while it is parked."""
    with agent_state.STATE_LOCK:
        state = agent_state.find_by_tab(tab_id)
        thread = None if state is None else state.task_thread
    if thread is None:
        raise AssertionError(f"tab {tab_id!r} has no running task thread")
    return thread


class LocalJsonClient:
    """JSON-frame client of a daemon's local endpoint, reading on a thread of its own."""

    def __init__(self, endpoint_file: str | Path) -> None:
        self.ws = local_endpoint.connect(Path(endpoint_file), open_timeout=30)
        self.events: list[dict[str, Any]] = []
        self.closed = False  # set by the reader once the connection ended
        self._cond = threading.Condition()
        self._reader_thread = threading.Thread(target=self._reader, daemon=True)
        self._reader_thread.start()

    def _reader(self) -> None:
        while True:
            try:
                message = self.ws.recv()
            except (ConnectionClosed, OSError):
                with self._cond:
                    self.closed = True
                    self._cond.notify_all()
                return
            with self._cond:
                self.events.append(json.loads(message))
                self._cond.notify_all()

    def send(self, cmd: dict[str, Any]) -> None:
        """Send *cmd* as one JSON frame."""
        self.ws.send(json.dumps(cmd))

    def wait_for(
        self, event_type: str, tab_id: str, timeout: float = 30.0, **fields: Any,
    ) -> dict[str, Any]:
        """Return the first *event_type* event for *tab_id* matching *fields*.

        Raises:
            AssertionError: None arrived within *timeout* seconds, or the
                connection closed before one did.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                for ev in self.events:
                    if (
                        ev.get("type") == event_type
                        and ev.get("tabId") == tab_id
                        and all(ev.get(k) == v for k, v in fields.items())
                    ):
                        return ev
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.closed:
                    closed = " (connection closed)" if self.closed else ""
                    raise AssertionError(
                        f"no {event_type!r} for {tab_id!r}{closed}; got "
                        f"{[e.get('type') for e in self.events]}",
                    )
                self._cond.wait(remaining)

    def close(self) -> None:
        """Close the connection and join the reader.

        Raises:
            AssertionError: The reader is still running 10 s later.
        """
        self.ws.close()
        self._reader_thread.join(timeout=10)
        if self._reader_thread.is_alive():
            raise AssertionError("the local client's reader never ended")
