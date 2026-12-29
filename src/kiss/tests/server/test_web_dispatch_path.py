# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The daemon's one dispatch path serves the chat page's commands.

Remote browsers (WSS) and local token-authenticated peers share one
backend dispatch path (:meth:`RemoteAccessServer._ws_handler` to ``ServerApi.dispatch``).
These tests lock in:

* ``submit`` must forward the page's per-run fields (``useWebTools``,
  ``activeFile``, ``useMemory``, ``classifyTasks``, ``continueTaskId``)
  into the backend
  ``run`` command (the daemon's ``_handle_submit`` is the one submit
  path and used to drop such toggles).
* ``runUpdate`` must locate and run ``~/.kiss/kiss_ai/install.sh`` —
  falling back to the curl bootstrap when the script is missing — and
  must never surface as an "Unknown command" error broadcast.

All tests drive the server through a real local client connection, the
same JSON protocol browsers speak over WSS — both kinds of peer share
that ``ServerApi.dispatch`` call verbatim.
"""

from __future__ import annotations

import asyncio
import functools
import json
import shutil
import signal
import tempfile
import threading
from collections.abc import Callable
from functools import partial
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase, skipUnless

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.core import config as config_module
from kiss.core import singularity
from kiss.core.brand import PRODUCT_NAME
from kiss.core.config import kiss_home
from kiss.core.models.model_info import get_available_models
from kiss.server import agent_state, web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import (
    LocalReader,
    LocalWriter,
    _generate_self_signed_cert,
    open_local_connection,
)
from kiss.tests.persistence_helpers import drain_leftover_workers, retire_when_drained
from kiss.tests.server.conftest import (
    PersistenceState,
    clear_tab_states,
    environ,
    redirect_persistence,
    restore_persistence,
)
from kiss.tests.server.parallel_agent_harness import join_task_threads

_TASK_JOIN_SECONDS = 60.0
"""How long a submitted task's worker may take to end once its test is over."""


class _BadBootstrap(BaseHTTPRequestHandler):
    """Serves the start of a bootstrap script and then stalls or hangs up.

    ``/stall`` is not answered at all, ``/drip`` goes on with a byte
    every fifth of a second, anything else ends half way.
    """

    def __init__(self, script: bytes, done: threading.Event, *args: Any) -> None:
        self.script = script
        self.done = done
        super().__init__(*args)

    def do_GET(self) -> None:  # noqa: N802 - the name http.server calls
        """Answer as the path says, until the test is over or the downloader gave up."""
        if self.path == "/stall":
            self.done.wait()
            return
        self.send_response(200)
        self.send_header("Content-Length", "4096")
        self.end_headers()
        try:
            self.wfile.write(self.script)
            while self.path == "/drip" and not self.done.wait(0.2):
                self.wfile.write(b"#")
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:
        """Keep the requests out of the test's output."""


class _RunRecorder:
    """Stands in for one agent's ``run``: records its keyword arguments and returns."""

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}
        self.ran = threading.Event()

    def __call__(self, **kwargs: Any) -> None:
        self.kwargs.update(kwargs)
        self.ran.set()


class _ClassifyRecorder:
    """Wraps one agent's ``classify_task_for_run``, recording each call's ``enabled``."""

    def __init__(self, classify: Callable[..., Any]) -> None:
        self.classify = classify
        self.enabled: list[Any] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.enabled.append(kwargs.get("enabled"))
        return self.classify(*args, **kwargs)


def _retire_home(saved: PersistenceState, home: tempfile.TemporaryDirectory[str]) -> None:
    """Restore the history database globals, then delete the temporary home."""
    try:
        restore_persistence(saved)
    finally:
        home.cleanup()


def _restore_bootstrap_seconds(seconds: tuple[int, int]) -> None:
    """Put the server's two bootstrap download deadlines back."""
    web_server._BOOTSTRAP_CONNECT_SECONDS, web_server._BOOTSTRAP_FETCH_SECONDS = seconds


def _tools_dir(test: IsolatedAsyncioTestCase, root: Path, *tools: str) -> Path:
    """Return ``root/tools`` holding links to *tools* alone; skip *test* if one is missing."""
    tools_dir = root / "tools"
    tools_dir.mkdir()
    for tool in tools:
        real = shutil.which(tool)
        if real is None:
            test.skipTest(f"{tool} is not installed")
        (tools_dir / tool).symlink_to(real)
    return tools_dir


def _serve_http(test: IsolatedAsyncioTestCase, handler: Callable[..., Any]) -> ThreadingHTTPServer:
    """Serve *handler* on a loopback port for the rest of *test*."""
    web = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    test.addCleanup(web.server_close)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    test.addCleanup(web.shutdown)
    return web


class TestDispatchPath(IsolatedAsyncioTestCase):
    """End-to-end parity tests over the shared dispatch path.

    Every resource is released by a cleanup registered as soon as it is
    acquired, so a failing step leaves nothing behind: the connection is
    closed, then the server stopped, then the database globals restored
    and the home deleted (deferred while a task worker of the test is
    still alive, so none is redirected under it).
    """

    async def asyncSetUp(self) -> None:
        drain_leftover_workers(_TASK_JOIN_SECONDS)
        home = tempfile.TemporaryDirectory()
        self.tmpdir = home.name
        saved = redirect_persistence(self.tmpdir)
        self.addCleanup(retire_when_drained, functools.partial(_retire_home, saved, home))
        # The loop's executor threads read this database and keep it open
        # until they end, which Windows takes as a reason to keep the file:
        # they are joined once the server has stopped, before the home goes.
        self.addAsyncCleanup(asyncio.get_running_loop().shutdown_default_executor)

        certfile = Path(self.tmpdir) / "cert.pem"
        keyfile = Path(self.tmpdir) / "key.pem"
        _generate_self_signed_cert(certfile, keyfile)

        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=0,
            certfile=str(certfile),
            keyfile=str(keyfile),
            url_file=Path(self.tmpdir) / "remote-url.json",
            local_endpoint_file=Path(self.tmpdir) / "sorcar-local.json",
        )
        self.install_root = Path(self.tmpdir) / "kiss_ai"
        self.server._install_root = self.install_root
        self.server._update_log_path = Path(self.tmpdir) / "update.log"
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _connect(self) -> tuple[LocalReader, LocalWriter]:
        """Open a local client connection, closed when the test ends."""
        reader, writer = await open_local_connection(self.server, limit=16 * 1024 * 1024)
        self.addAsyncCleanup(self._close, writer)
        return reader, writer

    @staticmethod
    async def _close(writer: LocalWriter) -> None:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass

    async def _send(
        self, writer: LocalWriter, cmd: dict[str, Any],
    ) -> None:
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    async def _drain_until(
        self, reader: LocalReader, wanted_type: str, timeout: float = 10.0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Read events until *wanted_type*; return (event, all_seen).

        One deadline of *timeout* seconds covers the whole wait: the
        frames read before the wanted one do not restart it.
        """
        seen: list[dict[str, Any]] = []
        try:
            async with asyncio.timeout(timeout):
                while True:
                    line = await reader.readline()
                    assert line, "local connection closed unexpectedly"
                    msg = json.loads(line.decode("utf-8"))
                    assert isinstance(msg, dict)
                    seen.append(msg)
                    if msg.get("type") == wanted_type:
                        return msg, seen
        except TimeoutError:
            raise AssertionError(
                f"did not observe a {wanted_type!r} event within {timeout}s; "
                f"saw {[m.get('type') for m in seen]}",
            ) from None

    @staticmethod
    def _assert_no_unknown_command(events: list[dict[str, Any]]) -> None:
        for ev in events:
            if ev.get("type") == "error" and "Unknown command" in str(
                ev.get("text", ""),
            ):
                raise AssertionError(f"Unknown-command error broadcast: {ev}")

    @staticmethod
    async def _wait_for_text(path: Path, wanted: Callable[[str], bool]) -> None:
        """Wait up to 5 seconds for *path* to hold text that *wanted* accepts.

        The text is checked, not mere existence: a shell redirect
        creates the file empty before echo writes to it.
        """
        for _ in range(100):
            if path.is_file() and wanted(path.read_text()):
                return
            await asyncio.sleep(0.05)

    @skipUnless(singularity.installed(), "a release has no private package to lose")
    async def test_run_update_keeps_the_private_package(self) -> None:
        """Without a clone the update is the public release, which would delete the package.

        It is neither offered nor run, and tasks are admitted again.
        """
        self.enterContext(environ(KISS_UPDATE_BOOTSTRAP_URL=""))
        self.server._latest_version = "2099.1.1"
        reader, writer = await self._connect()
        await self.server._broadcast_update_available()
        offer, _ = await self._drain_until(reader, "update_available")
        self.assertFalse(offer["available"])
        await self._send(writer, {"type": "runUpdate"})
        error, seen = await self._drain_until(reader, "error")
        self.assertEqual(error["text"], web_server.ENTERPRISE_UPDATE_REFUSED)
        self.assertNotIn("notice", [event.get("type") for event in seen])
        self.assertFalse(self.server._agent_server._update_installing)
        self.assertFalse(self.server._update_log_path.exists())
        # A clone to install from is the machine's own choice: its update is offered.
        self.install_root.mkdir()
        (self.install_root / "install.sh").touch()
        await self.server._broadcast_update_available()
        offer, _ = await self._drain_until(reader, "update_available")
        self.assertTrue(offer["available"])

    async def test_run_update_missing_script_runs_curl_bootstrap(
        self,
    ) -> None:
        """``runUpdate`` with no install.sh runs the curl bootstrap.

        A machine without ``~/.kiss/kiss_ai/install.sh`` (the clone
        was deleted) must bootstrap via the public
        ``scripts/install.sh`` instead of refusing with "install.sh not
        found".  ``$KISS_UPDATE_BOOTSTRAP_URL`` points at a ``file://``
        URL here (curl accepts those), so the server's real
        ``curl | bash`` pipeline runs end to end.
        """
        marker = Path(self.tmpdir) / "bootstrap-ran.marker"
        fake = Path(self.tmpdir) / "fake-bootstrap.sh"
        fake.write_text(
            "#!/bin/bash\n"
            f"echo \"nonint=$KISS_NONINTERACTIVE home=$KISS_HOME\" > '{marker}'\n"
            "echo bootstrap-done\n",
        )
        # The daemon pins KISS_HOME to the home it resolved (the brand's
        # default unless overridden), so the installer's hooks and
        # reload marker land where this daemon looks.
        expected = f"nonint=1 home={kiss_home()}"
        self.enterContext(environ(KISS_UPDATE_BOOTSTRAP_URL=f"file://{fake}"))
        reader, writer = await self._connect()
        await self._send(writer, {"type": "runUpdate"})
        notice, seen = await self._drain_until(reader, "notice")
        self._assert_no_unknown_command(seen)
        self.assertIn(
            f"An update of {PRODUCT_NAME} is getting installed",
            str(notice.get("text", "")),
        )
        await self._wait_for_text(marker, lambda text: text.strip() == expected)
        self.assertTrue(marker.is_file(), "curl bootstrap did not run")
        self.assertEqual(marker.read_text().strip(), expected)
        log = self.server._update_log_path
        await self._wait_for_text(log, lambda text: "bootstrap-done" in text)
        self.assertIn("bootstrap-done", log.read_text())

    async def test_run_update_bootstrap_comes_through_wget_without_curl(self) -> None:
        """Where there is no curl the bootstrap is downloaded with wget.

        Ubuntu's desktop ships wget and no curl.  The server's real
        pipeline runs with the real wget against a real web server (wget
        reads no ``file://`` URL), on a PATH of bash and wget alone.
        Skipped where wget is not installed (macOS).
        """
        tools = _tools_dir(self, Path(self.tmpdir), "bash", "wget")
        marker = Path(self.tmpdir) / "wget-bootstrap-ran.marker"
        served = Path(self.tmpdir) / "served"
        served.mkdir()
        (served / "install.sh").write_text(f"echo ran > '{marker}'\n")
        web = _serve_http(self, partial(SimpleHTTPRequestHandler, directory=str(served)))
        reader, writer = await self._connect()
        with environ(
            PATH=str(tools),
            KISS_UPDATE_BOOTSTRAP_URL=f"http://127.0.0.1:{web.server_port}/install.sh",
        ):
            await self._send(writer, {"type": "runUpdate"})
            for _ in range(200):
                if marker.is_file() and marker.read_text() == "ran\n":
                    break
                await asyncio.sleep(0.05)
        self.assertTrue(marker.is_file(), "the bootstrap did not run")
        self.assertEqual(marker.read_text(), "ran\n")

    async def test_run_update_bootstrap_download_by_curl_is_bounded_and_whole(self) -> None:
        """A bootstrap curl gets too slowly, or half of, fails the update, and none of it runs."""
        await self._update_fails_on_bad_bootstraps(
            "curl", (("drip", 30, 2, 28), ("half", 30, 30, 18)),
        )

    async def test_run_update_bootstrap_download_by_wget_is_bounded_and_whole(self) -> None:
        """The same where there is no curl, and nothing but bash and wget.

        wget bounds each of its waits and not their sum: the body that
        keeps trickling in (``drip``) is ended by the daemon's
        interpreter, which runs wget and kills it at the deadline
        (status 1), the server that says nothing (``stall``) by wget
        itself.  The test's process ignores ``SIGTERM`` meanwhile, as an
        embedder of the server may, and wget inherits that: ended with
        a ``SIGTERM``, it went on downloading past the deadline and what
        it got was run.
        """
        previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        self.addCleanup(signal.signal, signal.SIGTERM, previous)
        await self._update_fails_on_bad_bootstraps(
            "wget", (("drip", 30, 2, 1), ("stall", 1, 30, 4), ("half", 30, 30, 4)),
        )

    async def _update_fails_on_bad_bootstraps(
        self, downloader: str, cases: tuple[tuple[str, int, int, int], ...],
    ) -> None:
        """Ask for the update against each bad bootstrap of *cases*, fetched by *downloader*.

        The download had no deadline and went into bash as it came: a
        server that stalled held the installer, and with it the barrier
        that refuses every new task, for good, and what a server sent
        before it hung up was run.  The server's real command runs with
        the real *downloader*, alone with bash on its PATH (no
        ``sleep``, no ``timeout``), against a real web server, and what
        the failed downloads leave in the update log is a few lines.
        Skipped where *downloader* is not installed.

        Args:
            downloader: ``curl`` or ``wget``.
            cases: For each, the page of :class:`_BadBootstrap`, the
                seconds the download may wait for its server and take in
                all (the server's two deadlines, shortened to these),
                and the exit status the update fails with.
        """
        tools = _tools_dir(self, Path(self.tmpdir), "bash", downloader)
        marker = Path(self.tmpdir) / "half-bootstrap-ran.marker"
        done = threading.Event()
        web = _serve_http(
            self, partial(_BadBootstrap, f"echo ran > '{marker}'\n".encode(), done),
        )
        self.addCleanup(done.set)
        self.addCleanup(
            _restore_bootstrap_seconds,
            (web_server._BOOTSTRAP_CONNECT_SECONDS, web_server._BOOTSTRAP_FETCH_SECONDS),
        )
        self.enterContext(environ(PATH=str(tools)))
        reader, writer = await self._connect()
        for page, connect, fetch, code in cases:
            web_server._BOOTSTRAP_CONNECT_SECONDS = connect
            web_server._BOOTSTRAP_FETCH_SECONDS = fetch
            with environ(KISS_UPDATE_BOOTSTRAP_URL=f"http://127.0.0.1:{web.server_port}/{page}"):
                await self._send(writer, {"type": "runUpdate"})
                error, _ = await self._drain_until(reader, "error", timeout=30)
            self.assertIn(f"update failed (exit {code})", error["text"], page)
            # The installer is gone: tasks are admitted again.
            self.assertFalse(self.server._agent_server._update_installing, page)
        self.assertFalse(marker.exists(), "the start of a bootstrap was run")
        self.assertLess(self.server._update_log_path.stat().st_size, 4096)

    async def test_run_update_executes_install_script(self) -> None:
        """``runUpdate`` runs install.sh and broadcasts a notice.

        Announces "An update of KISS Sorcar is getting installed…" and
        executes the script as a detached subprocess.
        """
        self.install_root.mkdir(parents=True, exist_ok=True)
        marker = self.install_root / "marker.txt"
        script = self.install_root / "install.sh"
        # The daemon runs the installer from its work dir (``$HOME`` when it
        # has none), not from the clone: the marker needs an absolute path,
        # and a stamp touched in the script's cwd shows which dir that was.
        work_dir = Path(self.tmpdir) / "work"
        work_dir.mkdir()
        self.server.work_dir = str(work_dir)
        script.write_text(
            f"#!/bin/bash\n: > ./cwd-stamp\necho \"updated $KISS_HOME\" > '{marker}'\necho done\n",
        )
        expected = f"updated {kiss_home()}"
        reader, writer = await self._connect()
        await self._send(writer, {"type": "runUpdate"})
        notice, seen = await self._drain_until(reader, "notice")
        self._assert_no_unknown_command(seen)
        self.assertIn(
            f"An update of {PRODUCT_NAME} is getting installed",
            str(notice.get("text", "")),
        )
        await self._wait_for_text(marker, lambda text: text.strip() == expected)
        self.assertTrue(marker.is_file(), "install.sh did not run")
        self.assertEqual(marker.read_text().strip(), expected)
        self.assertTrue((work_dir / "cwd-stamp").is_file(), "not run from the work dir")
        log = self.server._update_log_path
        await self._wait_for_text(log, lambda text: "done" in text)
        self.assertIn("done", log.read_text())

    def _join_task_threads(self) -> None:
        """Fail the test if a task worker is still alive after a bounded join.

        A straggler is kept as a leftover worker, so the home is not
        restored or deleted under it (:func:`retire_when_drained`).
        """
        stragglers = join_task_threads(_TASK_JOIN_SECONDS)
        self.assertEqual(stragglers, [], "task threads outlived the test")

    def _tab_agent(self, tab_id: str) -> tuple[ChatSorcarAgent, _RunRecorder]:
        """Register a server-owned agent for *tab_id* whose ``run`` only records its arguments.

        A fake Anthropic key makes a Claude model available.  The
        submitted task's worker is joined, then the tab's states are
        unregistered and the key restored, before the server stops.
        """
        keys = config_module.DEFAULT_CONFIG
        self.addCleanup(setattr, keys, "ANTHROPIC_API_KEY", keys.ANTHROPIC_API_KEY)
        keys.ANTHROPIC_API_KEY = "test-anthropic-key"
        agent = ChatSorcarAgent("Sorcar")
        recorder = _RunRecorder()
        agent.run = recorder  # type: ignore[method-assign, assignment]
        self.addCleanup(clear_tab_states, tab_id)
        self.addCleanup(self._join_task_threads)
        agent_state.register(agent_state.AgentState(
            f"{tab_id}-seed", agent=agent, tab_id=tab_id, server_owned=True,
        ))
        return agent, recorder

    async def _submit(
        self, tab_id: str, recorder: _RunRecorder, prompt: str, **fields: Any,
    ) -> None:
        """Submit *prompt* from *tab_id* with the extra wire *fields*; wait for its run to start."""
        model = next((m for m in get_available_models() if m.startswith("claude-")), None)
        assert model is not None, "no Claude model available with the fake key"
        work_dir = Path(self.tmpdir) / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        reader, writer = await self._connect()
        await self._send(writer, {
            "type": "submit",
            "tabId": tab_id,
            "prompt": prompt,
            "model": model,
            "workDir": str(work_dir),
            "attachments": [],
            "isParallel": False,
            **fields,
        })
        _, seen = await self._drain_until(reader, "setTaskText")
        self._assert_no_unknown_command(seen)
        self.assertTrue(
            await asyncio.to_thread(recorder.ran.wait, 10.0), "stub agent.run never started",
        )

    async def test_submit_forwards_web_tools_and_continued_task_to_run(self) -> None:
        """A webapp ``submit`` with ``useWebTools: false`` and ``continueTaskId`` reaches the agent.

        The settings panel's "Use web tools" checkbox rides the
        ``submit`` command as the per-run ``useWebTools`` field; the web
        server's submit → run translation must forward it so
        ``task_runner`` passes ``web_tools=False`` to the agent instead
        of silently falling back to the persisted config default.

        So does ``continueTaskId``, the task a CHATS click scrolled the
        tab to: the run continues it, so the agent's next prompt carries
        that task.
        """
        agent, recorder = self._tab_agent("tab-parity-webtools")
        scrolled_to, _ = th._add_task("the task the click scrolled to")
        await self._submit(
            "tab-parity-webtools", recorder, "do a thing without web tools",
            useWebTools=False, continueTaskId=scrolled_to,
        )
        self.assertIs(
            recorder.kwargs.get("web_tools"), False,
            "useWebTools was dropped on the submit → run path",
        )
        self.assertIn(
            "### Task 1\nthe task the click scrolled to",
            agent.build_chat_prompt("next"),
            "continueTaskId was dropped on the submit → run path",
        )

    async def test_submit_forwards_active_file_and_use_memory_to_run(self) -> None:
        """A webapp ``submit`` with ``activeFile`` and ``useMemory: false`` reaches the agent.

        The remote webapp names the file tab its user viewed last
        (``main.js`` ``editorContext``); the submit → run translation
        must forward it so ``task_runner`` passes it as
        ``current_editor_file``.  The per-run persistent-memory override
        rides the same command as ``useMemory``, which must become
        ``use_memory=False`` instead of the persisted config default.
        """
        _, recorder = self._tab_agent("tab-parity-activefile")
        viewed = Path(self.tmpdir) / "work" / "notes.md"
        viewed.parent.mkdir(parents=True, exist_ok=True)
        viewed.write_text("# notes\n", encoding="utf-8")
        await self._submit(
            "tab-parity-activefile", recorder, "summarize the notes without persistent memory",
            activeFile=str(viewed), useMemory=False,
        )
        self.assertEqual(
            recorder.kwargs.get("current_editor_file"), str(viewed),
            "activeFile was dropped on the submit → run path",
        )
        self.assertIs(
            recorder.kwargs.get("use_memory"), False,
            "useMemory was dropped on the submit → run path",
        )

    async def test_submit_forwards_classify_tasks_to_run(self) -> None:
        """A webapp ``submit`` with ``classifyTasks: false`` reaches the classifier gate.

        The "Classify tasks before running" option rides the ``submit``
        command as the per-run ``classifyTasks`` field; the web
        server's submit → run translation must forward it so
        ``task_runner`` passes ``enabled=False`` to
        ``classify_task_for_run`` instead of silently falling back to
        the persisted ``classify_tasks`` config default.
        """
        agent, recorder = self._tab_agent("tab-parity-classify")
        classify = _ClassifyRecorder(agent.classify_task_for_run)
        agent.classify_task_for_run = classify  # type: ignore[method-assign]
        await self._submit(
            "tab-parity-classify", recorder, "do a thing without pre-run classification",
            classifyTasks=False,
        )
        self.assertEqual(
            classify.enabled, [False], "classifyTasks was dropped on the submit → run path",
        )
