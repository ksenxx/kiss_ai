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
import json
import os
import shutil
import signal
import tempfile
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

import kiss.agents.sorcar.persistence as th
from kiss.core.brand import PRODUCT_NAME
from kiss.core.config import kiss_home
from kiss.server import web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import (
    LocalReader,
    LocalWriter,
    _generate_self_signed_cert,
    open_local_connection,
)
from kiss.tests.server.conftest import redirect_persistence, restore_persistence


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


def _join_task_threads() -> None:
    """Wait for every registered state's worker thread to finish.

    The ``submit`` tests stub ``agent.run`` to return at once, but
    ``_run_task`` keeps working on its SQLite connection afterwards
    (``_persist_subtask_row`` → ``_save_task_result``), and
    ``asyncTearDown`` would restore the database globals and delete the
    temporary home under it.  ``stop_async`` would join the
    worker itself, but only while the state is still registered, and the
    tests clear the registry first; so join here, before that clear.
    The join is unbounded on purpose: the stubbed ``agent.run`` returns
    at once, and returning early (a timed-out join) would leave the
    worker to that teardown — SQLite's busy timeout alone is 30 s.
    """
    from kiss.server import agent_state

    with agent_state.STATE_LOCK:
        threads = [
            state.task_thread
            for state in agent_state.agent_states.values()
            if state.task_thread is not None
        ]
    for thread in threads:
        thread.join()


class TestDispatchPath(IsolatedAsyncioTestCase):
    """End-to-end parity tests over the shared dispatch path."""

    async def asyncSetUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()
        self.saved = redirect_persistence(self.tmpdir)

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
        await self.server.start_async()

    async def asyncTearDown(self) -> None:
        await self.server.stop_async()
        th._close_thread_db()
        restore_persistence(self.saved)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    async def _connect(self) -> tuple[LocalReader, LocalWriter]:
        return await open_local_connection(self.server, limit=16 * 1024 * 1024)

    async def _send(
        self, writer: LocalWriter, cmd: dict[str, Any],
    ) -> None:
        writer.write(json.dumps(cmd).encode("utf-8") + b"\n")
        await writer.drain()

    async def _read_event(
        self, reader: LocalReader, timeout: float = 2.0,
    ) -> dict[str, Any]:
        line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        assert line, "local connection closed unexpectedly"
        msg = json.loads(line.decode("utf-8"))
        assert isinstance(msg, dict)
        return msg

    async def _drain_until(
        self,
        reader: LocalReader,
        wanted_type: str,
        max_events: int = 50,
        timeout: float = 2.0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Read events until *wanted_type*; return (event, all_seen)."""
        seen: list[dict[str, Any]] = []
        for _ in range(max_events):
            msg = await self._read_event(reader, timeout=timeout)
            seen.append(msg)
            if msg.get("type") == wanted_type:
                return msg, seen
        raise AssertionError(
            f"did not observe a {wanted_type!r} event within "
            f"{max_events} messages; saw {[m.get('type') for m in seen]}",
        )

    @staticmethod
    def _assert_no_unknown_command(events: list[dict[str, Any]]) -> None:
        for ev in events:
            if ev.get("type") == "error" and "Unknown command" in str(
                ev.get("text", ""),
            ):
                raise AssertionError(f"Unknown-command error broadcast: {ev}")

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
        saved_url = os.environ.get("KISS_UPDATE_BOOTSTRAP_URL")
        os.environ["KISS_UPDATE_BOOTSTRAP_URL"] = f"file://{fake}"
        if saved_url is None:
            self.addCleanup(
                os.environ.pop, "KISS_UPDATE_BOOTSTRAP_URL", None,
            )
        else:
            self.addCleanup(
                os.environ.__setitem__,
                "KISS_UPDATE_BOOTSTRAP_URL",
                saved_url,
            )
        reader, writer = await self._connect()
        try:
            await self._send(writer, {"type": "runUpdate"})
            notice, seen = await self._drain_until(reader, "notice")
            self._assert_no_unknown_command(seen)
            self.assertIn(
                f"An update of {PRODUCT_NAME} is getting installed",
                str(notice.get("text", "")),
            )
            # Poll for the marker *content*, not mere existence: the
            # shell redirect creates the file empty before echo writes
            # to it, so an existence check can win the race and read ''.
            for _ in range(100):
                if marker.is_file() and marker.read_text().strip() == expected:
                    break
                await asyncio.sleep(0.05)
            self.assertTrue(marker.is_file(), "curl bootstrap did not run")
            self.assertEqual(marker.read_text().strip(), expected)
            log = self.server._update_log_path
            for _ in range(100):
                if log.is_file() and "bootstrap-done" in log.read_text():
                    break
                await asyncio.sleep(0.05)
            self.assertIn("bootstrap-done", log.read_text())
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def test_run_update_bootstrap_comes_through_wget_without_curl(self) -> None:
        """Where there is no curl the bootstrap is downloaded with wget.

        Ubuntu's desktop ships wget and no curl.  The server's real
        pipeline runs with the real wget against a real web server (wget
        reads no ``file://`` URL), on a PATH of bash and wget alone.
        Skipped where wget is not installed (macOS).
        """
        tools = Path(self.tmpdir) / "tools"
        tools.mkdir()
        for tool in ("bash", "wget"):
            real = shutil.which(tool)
            if real is None:
                self.skipTest(f"{tool} is not installed")
            (tools / tool).symlink_to(real)
        marker = Path(self.tmpdir) / "wget-bootstrap-ran.marker"
        served = Path(self.tmpdir) / "served"
        served.mkdir()
        (served / "install.sh").write_text(f"echo ran > '{marker}'\n")
        web = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(served)),
        )
        threading.Thread(target=web.serve_forever, daemon=True).start()
        self.addCleanup(web.server_close)
        self.addCleanup(web.shutdown)
        saved = {name: os.environ.get(name) for name in ("PATH", "KISS_UPDATE_BOOTSTRAP_URL")}
        os.environ["PATH"] = str(tools)
        os.environ["KISS_UPDATE_BOOTSTRAP_URL"] = f"http://127.0.0.1:{web.server_port}/install.sh"
        reader, writer = await self._connect()
        try:
            await self._send(writer, {"type": "runUpdate"})
            for _ in range(200):
                if marker.is_file() and marker.read_text() == "ran\n":
                    break
                await asyncio.sleep(0.05)
        finally:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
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
        tools = Path(self.tmpdir) / "tools"
        tools.mkdir()
        for tool in ("bash", downloader):
            real = shutil.which(tool)
            if real is None:
                self.skipTest(f"{tool} is not installed")
            (tools / tool).symlink_to(real)
        marker = Path(self.tmpdir) / "half-bootstrap-ran.marker"
        done = threading.Event()
        web = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(_BadBootstrap, f"echo ran > '{marker}'\n".encode(), done),
        )
        threading.Thread(target=web.serve_forever, daemon=True).start()
        self.addCleanup(web.server_close)
        self.addCleanup(web.shutdown)
        self.addCleanup(done.set)
        saved = {name: os.environ.get(name) for name in ("PATH", "KISS_UPDATE_BOOTSTRAP_URL")}
        seconds = web_server._BOOTSTRAP_CONNECT_SECONDS, web_server._BOOTSTRAP_FETCH_SECONDS
        os.environ["PATH"] = str(tools)
        reader, writer = await self._connect()
        try:
            for page, connect, fetch, code in cases:
                web_server._BOOTSTRAP_CONNECT_SECONDS = connect
                web_server._BOOTSTRAP_FETCH_SECONDS = fetch
                os.environ["KISS_UPDATE_BOOTSTRAP_URL"] = f"http://127.0.0.1:{web.server_port}/{page}"
                await self._send(writer, {"type": "runUpdate"})
                error, _ = await self._drain_until(reader, "error", timeout=15)
                self.assertIn(f"update failed (exit {code})", error["text"], page)
                # The installer is gone: tasks are admitted again.
                self.assertFalse(self.server._agent_server._update_installing, page)
        finally:
            web_server._BOOTSTRAP_CONNECT_SECONDS, web_server._BOOTSTRAP_FETCH_SECONDS = seconds
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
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
        try:
            await self._send(writer, {"type": "runUpdate"})
            notice, seen = await self._drain_until(reader, "notice")
            self._assert_no_unknown_command(seen)
            self.assertIn(
                f"An update of {PRODUCT_NAME} is getting installed",
                str(notice.get("text", "")),
            )
            # Poll for the marker *content*, not mere existence: the
            # shell redirect creates the file empty before echo writes
            # to it, so an existence check can win the race and read ''.
            for _ in range(100):
                if marker.is_file() and marker.read_text().strip() == expected:
                    break
                await asyncio.sleep(0.05)
            self.assertTrue(marker.is_file(), "install.sh did not run")
            self.assertEqual(marker.read_text().strip(), expected)
            self.assertTrue((work_dir / "cwd-stamp").is_file(), "not run from the work dir")
            log = self.server._update_log_path
            for _ in range(100):
                if log.is_file() and "done" in log.read_text():
                    break
                await asyncio.sleep(0.05)
            self.assertIn("done", log.read_text())
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def test_submit_forwards_web_tools_to_run(self) -> None:
        """A webapp ``submit`` with ``useWebTools: false`` reaches the agent.

        The settings panel's "Use web tools" checkbox rides the
        ``submit`` command as the per-run ``useWebTools`` field; the web
        server's submit → run translation must forward it so
        ``task_runner`` passes ``web_tools=False`` to the agent instead
        of silently falling back to the persisted config default.

        So does ``continueTaskId``, the task a CHATS click scrolled the
        tab to: the run continues it, so the agent's next prompt carries
        that task.
        """
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
        from kiss.core import config as config_module
        from kiss.core.models.model_info import get_available_models
        from kiss.server import agent_state

        keys = config_module.DEFAULT_CONFIG
        saved_key = keys.ANTHROPIC_API_KEY
        keys.ANTHROPIC_API_KEY = "test-anthropic-key"
        try:
            available = get_available_models()
            self.assertTrue(available, "no model available with fake key")
            model = next(m for m in available if m.startswith("claude-"))

            tab_id = "tab-parity-webtools"
            agent = ChatSorcarAgent("Sorcar")
            ran = threading.Event()
            seen_kwargs: dict[str, Any] = {}

            def fake_run(**kwargs: Any) -> None:
                seen_kwargs.update(kwargs)
                ran.set()

            agent.run = fake_run  # type: ignore[assignment]
            seed = agent_state.AgentState(
                "parity-webtools-seed",
                agent=agent,
                tab_id=tab_id,
                server_owned=True,
            )
            agent_state.register(seed)

            work_dir = Path(self.tmpdir) / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            scrolled_to, _ = th._add_task("the task the click scrolled to")

            reader, writer = await self._connect()
            try:
                await self._send(writer, {
                    "type": "submit",
                    "tabId": tab_id,
                    "prompt": "do a thing without web tools",
                    "model": model,
                    "workDir": str(work_dir),
                    "attachments": [],
                    "isParallel": False,
                    "useWebTools": False,
                    "continueTaskId": scrolled_to,
                })
                _, seen = await self._drain_until(reader, "setTaskText")
                self._assert_no_unknown_command(seen)
                self.assertTrue(
                    await asyncio.get_running_loop().run_in_executor(
                        None, ran.wait, 10.0,
                    ),
                    "stub agent.run never started",
                )
                self.assertIs(
                    seen_kwargs.get("web_tools"),
                    False,
                    "useWebTools was dropped on the submit → run path",
                )
                self.assertIn(
                    "### Task 1\nthe task the click scrolled to",
                    agent.build_chat_prompt("next"),
                    "continueTaskId was dropped on the submit → run path",
                )
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
        finally:
            keys.ANTHROPIC_API_KEY = saved_key
            await asyncio.to_thread(_join_task_threads)
            agent_state.agent_states.clear()

    async def test_submit_forwards_active_file_to_run(self) -> None:
        """A webapp ``submit`` with ``activeFile`` reaches the agent.

        The remote webapp names the file tab its user viewed last
        (``main.js`` ``editorContext``); the submit → run translation must forward
        it so ``task_runner`` passes it as ``current_editor_file``.
        """
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
        from kiss.core import config as config_module
        from kiss.core.models.model_info import get_available_models
        from kiss.server import agent_state

        keys = config_module.DEFAULT_CONFIG
        saved_key = keys.ANTHROPIC_API_KEY
        keys.ANTHROPIC_API_KEY = "test-anthropic-key"
        try:
            available = get_available_models()
            self.assertTrue(available, "no model available with fake key")
            model = next(m for m in available if m.startswith("claude-"))

            tab_id = "tab-parity-activefile"
            agent = ChatSorcarAgent("Sorcar")
            ran = threading.Event()
            seen_kwargs: dict[str, Any] = {}

            def fake_run(**kwargs: Any) -> None:
                seen_kwargs.update(kwargs)
                ran.set()

            agent.run = fake_run  # type: ignore[assignment]
            seed = agent_state.AgentState(
                "parity-activefile-seed",
                agent=agent,
                tab_id=tab_id,
                server_owned=True,
            )
            agent_state.register(seed)

            work_dir = Path(self.tmpdir) / "work"
            work_dir.mkdir(parents=True, exist_ok=True)
            viewed = work_dir / "notes.md"
            viewed.write_text("# notes\n", encoding="utf-8")

            reader, writer = await self._connect()
            try:
                await self._send(writer, {
                    "type": "submit",
                    "tabId": tab_id,
                    "prompt": "summarize the notes",
                    "model": model,
                    "workDir": str(work_dir),
                    "activeFile": str(viewed),
                    "attachments": [],
                    "isParallel": False,
                })
                _, seen = await self._drain_until(reader, "setTaskText")
                self._assert_no_unknown_command(seen)
                self.assertTrue(
                    await asyncio.get_running_loop().run_in_executor(
                        None, ran.wait, 10.0,
                    ),
                    "stub agent.run never started",
                )
                self.assertEqual(
                    seen_kwargs.get("current_editor_file"),
                    str(viewed),
                    "activeFile was dropped on the submit → run path",
                )
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
        finally:
            keys.ANTHROPIC_API_KEY = saved_key
            await asyncio.to_thread(_join_task_threads)
            agent_state.agent_states.clear()

    async def test_submit_forwards_use_memory_to_run(self) -> None:
        """A webapp ``submit`` with ``useMemory: false`` reaches the agent.

        The per-run persistent-memory override rides the ``submit``
        command as the ``useMemory`` field; the web server's submit →
        run translation must forward it so ``task_runner`` passes
        ``use_memory=False`` to the agent instead of silently falling
        back to the persisted ``use_memory`` config default.
        """
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
        from kiss.core import config as config_module
        from kiss.core.models.model_info import get_available_models
        from kiss.server import agent_state

        keys = config_module.DEFAULT_CONFIG
        saved_key = keys.ANTHROPIC_API_KEY
        keys.ANTHROPIC_API_KEY = "test-anthropic-key"
        try:
            available = get_available_models()
            self.assertTrue(available, "no model available with fake key")
            model = next(m for m in available if m.startswith("claude-"))

            tab_id = "tab-parity-usememory"
            agent = ChatSorcarAgent("Sorcar")
            ran = threading.Event()
            seen_kwargs: dict[str, Any] = {}

            def fake_run(**kwargs: Any) -> None:
                seen_kwargs.update(kwargs)
                ran.set()

            agent.run = fake_run  # type: ignore[assignment]
            seed = agent_state.AgentState(
                "parity-usememory-seed",
                agent=agent,
                tab_id=tab_id,
                server_owned=True,
            )
            agent_state.register(seed)

            work_dir = Path(self.tmpdir) / "work"
            work_dir.mkdir(parents=True, exist_ok=True)

            reader, writer = await self._connect()
            try:
                await self._send(writer, {
                    "type": "submit",
                    "tabId": tab_id,
                    "prompt": "do a thing without persistent memory",
                    "model": model,
                    "workDir": str(work_dir),
                    "attachments": [],
                    "isParallel": False,
                    "useMemory": False,
                })
                _, seen = await self._drain_until(reader, "setTaskText")
                self._assert_no_unknown_command(seen)
                self.assertTrue(
                    await asyncio.get_running_loop().run_in_executor(
                        None, ran.wait, 10.0,
                    ),
                    "stub agent.run never started",
                )
                self.assertIs(
                    seen_kwargs.get("use_memory"),
                    False,
                    "useMemory was dropped on the submit → run path",
                )
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
        finally:
            keys.ANTHROPIC_API_KEY = saved_key
            await asyncio.to_thread(_join_task_threads)
            agent_state.agent_states.clear()

    async def test_submit_forwards_classify_tasks_to_run(self) -> None:
        """A webapp ``submit`` with ``classifyTasks: false`` reaches the
        classifier gate.

        The "Classify tasks before running" option rides the ``submit``
        command as the per-run ``classifyTasks`` field; the web
        server's submit → run translation must forward it so
        ``task_runner`` passes ``enabled=False`` to
        ``classify_task_for_run`` instead of silently falling back to
        the persisted ``classify_tasks`` config default.
        """
        from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
        from kiss.agents.sorcar.sorcar_agent import SorcarAgent
        from kiss.core import config as config_module
        from kiss.core.models.model_info import get_available_models
        from kiss.server import agent_state

        keys = config_module.DEFAULT_CONFIG
        saved_key = keys.ANTHROPIC_API_KEY
        keys.ANTHROPIC_API_KEY = "test-anthropic-key"
        original_classify = SorcarAgent.classify_task_for_run
        try:
            available = get_available_models()
            self.assertTrue(available, "no model available with fake key")
            model = next(m for m in available if m.startswith("claude-"))

            tab_id = "tab-parity-classify"
            agent = ChatSorcarAgent("Sorcar")
            ran = threading.Event()
            seen_enabled: list[Any] = []

            def recording_classify(
                self_agent: Any, *args: Any, **kwargs: Any,
            ) -> Any:
                seen_enabled.append(kwargs.get("enabled"))
                return original_classify(self_agent, *args, **kwargs)

            def fake_run(**kwargs: Any) -> None:
                ran.set()

            SorcarAgent.classify_task_for_run = recording_classify  # type: ignore[assignment,method-assign]
            agent.run = fake_run  # type: ignore[assignment]
            seed = agent_state.AgentState(
                "parity-classify-seed",
                agent=agent,
                tab_id=tab_id,
                server_owned=True,
            )
            agent_state.register(seed)

            work_dir = Path(self.tmpdir) / "work"
            work_dir.mkdir(parents=True, exist_ok=True)

            reader, writer = await self._connect()
            try:
                await self._send(writer, {
                    "type": "submit",
                    "tabId": tab_id,
                    "prompt": "do a thing without pre-run classification",
                    "model": model,
                    "workDir": str(work_dir),
                    "attachments": [],
                    "isParallel": False,
                    "classifyTasks": False,
                })
                _, seen = await self._drain_until(reader, "setTaskText")
                self._assert_no_unknown_command(seen)
                self.assertTrue(
                    await asyncio.get_running_loop().run_in_executor(
                        None, ran.wait, 10.0,
                    ),
                    "stub agent.run never started",
                )
                self.assertEqual(
                    seen_enabled,
                    [False],
                    "classifyTasks was dropped on the submit → run path",
                )
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
        finally:
            SorcarAgent.classify_task_for_run = original_classify  # type: ignore[method-assign]
            keys.ANTHROPIC_API_KEY = saved_key
            await asyncio.to_thread(_join_task_threads)
            agent_state.agent_states.clear()
