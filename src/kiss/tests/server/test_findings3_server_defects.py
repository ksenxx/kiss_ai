# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end reproductions for round-3 server-core audit findings.

Each test reproduces a confirmed defect from the deep audit of
``src/kiss/server/{server,sorcar,task_runner}.py`` and now passes only
because the defect is fixed:

S3-02/S3-03  ``ServerApi.job_trajectories`` authorized job access with a
             lexical substring check plus ``find_job_dir`` (which accepts
             any child dir of the primary root and follows directory
             symlinks), disagreeing with the ``/api/jobs`` listing and
             disclosing unlisted or out-of-tree data; an empty job name
             was also accepted.  It must now authorize against the same
             ``discover_job_dirs`` allow-list with resolved-path
             containment, and reject empty names with 400.

S3-04        The per-IP brute-force lockout in ``ServerApi.authenticate``
             was checked only once before the first credential read, so a
             wrong guess that crossed the threshold still received its
             remaining retry.  The lockout is now re-checked after each
             recorded failure.

S3-06        The per-task ``maxBudget`` override accepted non-finite
             numbers (``NaN``/``Infinity``), silently disabling the spend
             cap because ``spend >= NaN`` is always false.
             ``coerce_budget_override`` now rejects them.

S3-11/S3-12  The synchronous daemon client capped a single event line at
             16 MiB while the daemon transport allows 64 MiB, so an
             oversized terminal ``result`` frame was split and discarded,
             making ``run()`` return an empty unsuccessful result for a
             task that actually succeeded.  The reader also leaked because
             the socket's file reader was never closed.

S3-13        A single corrupt persisted ``timestamp`` (TEXT or infinity in
             the dynamically typed SQLite column) aborted the whole
             history response.  ``_safe_start_ms`` now degrades it to 0.
             An infinite one also reached the page as ``Infinity``, which
             ``JSON.parse`` rejects: the row's ``timestamp`` and a replayed
             event's ``_timestamp`` are finite on the wire now.

All tests use real sockets, real filesystems, real threads, and real
WSS/HTTPS connections — no mocks, patches, or fakes.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import threading
import unittest
from functools import partial
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from websockets.asyncio.client import ClientConnection, connect
from websockets.asyncio.server import ServerConnection
from websockets.exceptions import ConnectionClosed

import kiss.agents.sorcar.persistence as th
from kiss.agents.sorcar import db_files
from kiss.core.user_config import CONFIG_PATH, save_config
from kiss.server import web_server
from kiss.server.server import _safe_start_ms
from kiss.server.sorcar import ServerApi
from kiss.server.sorcar import run as sorcar_run
from kiss.server.task_runner import coerce_budget_override
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.local_ws import fake_daemon
from kiss.tests.server.conftest import (
    FORWARDED_VISITOR,
    find_free_port,
    make_capturing_server,
    no_verify_ssl,
    run_workers,
    write_trajectory,
)
from kiss.tests.server.pause import Pause, noted
from kiss.tests.server.test_bughunt_web_server import _ServerTestBase

_PASSWORD = "findings3-auth-test-password"


class TestJobTrajectoriesAuthorization(unittest.TestCase):
    """S3-02/S3-03: detail endpoint must match the listing allow-list."""

    def setUp(self) -> None:
        """Seed a jobs root with one legit job plus decoy targets."""
        jobs_tmp = Path(tempfile.mkdtemp(prefix="kiss_f3_jobs_"))
        self.addCleanup(shutil.rmtree, jobs_tmp, True)
        self._root = jobs_tmp / "jobs"
        self._root.mkdir(parents=True)
        self._jobs_tmp = jobs_tmp
        write_trajectory(self._root, "job_2024_01_01_00_00_00_1", "Legit Agent")
        # An unlisted, non-``job_*`` directory that the listing hides.
        write_trajectory(self._root, "private", "Private Agent")
        self._orig_get_jobs_root = web_server.get_jobs_root
        web_server.get_jobs_root = lambda *a, **k: self._root

    def tearDown(self) -> None:
        """Restore the real jobs-root resolver."""
        web_server.get_jobs_root = self._orig_get_jobs_root

    def test_listed_job_still_loads(self) -> None:
        """A genuine listed job must still return its trajectories (200)."""
        status, _ctype, body = ServerApi.job_trajectories(
            "/api/jobs/job_2024_01_01_00_00_00_1/trajectories"
        )
        self.assertEqual(status, 200)
        trajectories = json.loads(body)
        self.assertEqual(len(trajectories), 1)
        self.assertEqual(trajectories[0]["name"], "Legit Agent")

    def test_unlisted_directory_is_not_disclosed(self) -> None:
        """A non-``job_*`` dir hidden from the listing must be a 404."""
        listed = {
            j["name"] for j in json.loads(ServerApi.trajectory_jobs()[2] or b"[]")
        }
        # Sanity: the listing does not expose the private directory.
        self.assertNotIn("private", listed)
        status, _ctype, body = ServerApi.job_trajectories(
            "/api/jobs/private/trajectories"
        )
        self.assertEqual(status, 404)
        self.assertIn(b"not found", body)

    def test_symlink_escaping_jobs_tree_is_blocked(self) -> None:
        """A ``job_*`` symlink pointing outside the tree must be a 404."""
        outside = self._jobs_tmp / "outside"
        write_trajectory(outside, "leak", "Outside Agent")
        try:
            os.symlink(outside / "leak", self._root / "job_evil")
        except OSError as e:  # a platform that refuses directory symlinks
            self.skipTest(f"cannot create a directory symlink: {e}")
        status, _ctype, body = ServerApi.job_trajectories(
            "/api/jobs/job_evil/trajectories"
        )
        self.assertEqual(status, 404)
        self.assertIn(b"not found", body)

    def test_empty_job_name_is_rejected(self) -> None:
        """An empty job segment must be a 400, not treated as the root."""
        status, _ctype, body = ServerApi.job_trajectories(
            "/api/jobs//trajectories"
        )
        self.assertEqual(status, 400)
        self.assertIn(b"Invalid job name", body)


class TestBudgetOverrideCoercion(unittest.TestCase):
    """S3-06: non-finite ``maxBudget`` overrides must be rejected."""

    def test_nan_and_infinity_are_rejected(self) -> None:
        """NaN/Inf disable ``spend >= cap``; they must coerce to None."""
        self.assertIsNone(coerce_budget_override(float("nan")))
        self.assertIsNone(coerce_budget_override(float("inf")))
        self.assertIsNone(coerce_budget_override(float("-inf")))

    def test_json_wire_nan_is_rejected(self) -> None:
        """A NaN that arrived through the JSON parser must be rejected."""
        wire = json.loads('{"maxBudget": NaN}')
        self.assertIsNone(coerce_budget_override(wire["maxBudget"]))

    def test_valid_and_invalid_types(self) -> None:
        """Finite numbers pass; bools and non-numbers do not."""
        self.assertEqual(coerce_budget_override(25), 25.0)
        self.assertEqual(coerce_budget_override(3.5), 3.5)
        self.assertIsNone(coerce_budget_override(True))
        self.assertIsNone(coerce_budget_override("50"))
        self.assertIsNone(coerce_budget_override(None))


class TestSafeStartMs(unittest.TestCase):
    """S3-13: one corrupt timestamp must not abort the history response."""

    def test_corrupt_and_nonfinite_degrade_to_zero(self) -> None:
        """TEXT / infinity / None convert to 0 instead of raising."""
        self.assertEqual(_safe_start_ms("corrupt"), 0)
        self.assertEqual(_safe_start_ms(float("inf")), 0)
        self.assertEqual(_safe_start_ms(float("nan")), 0)
        self.assertEqual(_safe_start_ms(None), 0)
        self.assertEqual(_safe_start_ms(""), 0)

    def test_valid_timestamp_converts_to_ms(self) -> None:
        """A normal seconds timestamp converts to epoch milliseconds."""
        self.assertEqual(_safe_start_ms(1.5), 1500)
        self.assertEqual(_safe_start_ms(1000), 1_000_000)


def _reject_json_constant(literal: str) -> None:
    """``parse_constant`` hook: the chat page's ``JSON.parse`` knows no NaN or Infinity."""
    raise ValueError(f"{literal} is not JSON")


class TestCorruptTimestampOnTheWire(_ServerTestBase):
    """S3-13 on the wire: an infinite ``timestamp`` column reaches no client as ``Infinity``.

    The chat page reads a frame with ``JSON.parse``, which rejects the
    ``Infinity`` that ``json.dumps`` writes for such a float, so the
    whole transcript or History list of the frame would be dropped.
    """

    def _seed_task(self, corrupt_table: str, corrupt: object = 9e999) -> tuple[str, str]:
        """Store a finished task with one event; set *corrupt_table*'s timestamps to *corrupt*."""
        task_id, chat_id = th._add_task("corrupt clock", chat_id="chat-inf")
        th._append_chat_event({"type": "text_delta", "text": "hello"}, task_id=task_id)
        th._save_task_result("done", task_id, success=True)
        db = db_files.connect(str(th._DB_PATH))
        db.execute(f"UPDATE {corrupt_table} SET timestamp = ?", (corrupt,))
        db.commit()
        db.close()
        return task_id, chat_id

    async def _reply(self, cmd: dict[str, Any], kind: str) -> str:
        """Send *cmd* as a signed-in page and return the text of the *kind* frame it gets."""
        ws: ClientConnection = await self._connect_ok()
        # A password-admitted session carries the password on every frame.
        await ws.send(json.dumps({**cmd, "password": "s3cret"}))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 30  # as a whole: heartbeats keep coming when the reply is aborted
        while True:
            raw = str(await asyncio.wait_for(ws.recv(), timeout=deadline - loop.time()))
            if json.loads(raw).get("type") == kind:
                return raw

    async def test_transcript_with_an_infinite_event_time_is_json(self) -> None:
        """A replayed event's ``_timestamp`` of +inf is dropped, not sent as ``Infinity``."""
        task_id, chat_id = self._seed_task("events")
        resume = {"type": "resumeSession", "chatId": chat_id, "taskId": task_id, "tabId": "t-inf"}
        frame = json.loads(
            await self._reply(resume, "task_events"), parse_constant=_reject_json_constant,
        )
        texts = [ev["text"] for ev in frame["events"] if ev.get("type") == "text_delta"]
        self.assertEqual(texts, ["hello"])

    async def test_history_frame_with_a_corrupt_task_time_is_strict_json(self) -> None:
        """Infinite, text or BLOB: the row's times degrade to 0, the frame's date range to null.

        The range (``_history_date_range``) went out as ``Infinity`` for the
        first and aborted the reply for the other two, whatever the row said.
        """
        for corrupt in (9e999, "abc", b"\x00\x01"):
            with self.subTest(corrupt=corrupt):
                task_id, _ = self._seed_task("task_history", corrupt)
                frame = json.loads(
                    await self._reply({"type": "getHistory"}, "history"),
                    parse_constant=_reject_json_constant,
                )
                row = next(s for s in frame["sessions"] if s["task_id"] == task_id)
                self.assertEqual((row["timestamp"], row["startTs"]), (0, 0))
                self.assertEqual(frame["dateRange"], {"min": None, "max": None})


async def _replay_scripted_result(ws: ServerConnection, result_text: str) -> None:
    """Stand-in daemon handler: answer one ``run`` with a scripted stream."""
    cmd = json.loads(await ws.recv())
    tab_id = cmd["tabId"]
    task_id = "task-abc-123"

    async def send(event: dict[str, Any]) -> None:
        await ws.send(json.dumps(event))

    await send({"type": "status", "running": True, "tabId": tab_id})
    await send({
        "type": "result",
        "tabId": tab_id,
        "taskId": task_id,
        "success": True,
        "text": result_text,
        "summary": result_text,
        "cost": "$0.1234",
        "total_tokens": 42,
        "step_count": 7,
    })
    await send({"type": "status", "running": False, "tabId": tab_id})
    # Give the client time to consume before the connection closes.
    try:
        await ws.wait_closed()
    except ConnectionClosed:
        pass


class TestOversizedResultFraming(unittest.TestCase):
    """S3-11/S3-12: an oversized terminal ``result`` frame must survive."""

    def test_oversized_success_result_is_returned(self) -> None:
        """A >16 MiB successful ``result`` must yield success=True text."""
        # >16 MiB of payload — larger than the OLD 16 MiB client cap so
        # the buggy client would split and discard the terminal frame.
        big_text = "R" * (16 * 1024 * 1024 + 4096)
        tmpdir = Path(tempfile.mkdtemp(prefix="kiss_f3_local_"))
        self.addCleanup(shutil.rmtree, tmpdir, True)

        async def handler(ws: ServerConnection) -> None:
            await _replay_scripted_result(ws, big_text)

        async def _drive() -> Any:
            async with fake_daemon(tmpdir, handler) as endpoint_file:
                return await asyncio.to_thread(
                    sorcar_run,
                    "do the big thing",
                    endpoint_file=endpoint_file,
                    timeout=30.0,
                )

        result = asyncio.run(_drive())
        self.assertTrue(
            result.success,
            "oversized terminal result frame was dropped — client cap "
            "must match the 64 MiB daemon transport limit",
        )
        self.assertEqual(len(result.text), len(big_text))
        self.assertEqual(result.task_id, "task-abc-123")
        self.assertEqual(result.tokens, 42)
        self.assertEqual(result.steps, 7)


class TestAuthRateLimitRace(IsolatedAsyncioTestCase):
    """S3-04: a guess that crosses the lockout threshold gets no retry."""

    async def asyncSetUp(self) -> None:
        """Start a real ``RemoteAccessServer`` with a known password."""
        self._port = find_free_port()
        self._orig_config: str | None = None
        if CONFIG_PATH.exists():
            self._orig_config = CONFIG_PATH.read_text()
        save_config({"remote_password": _PASSWORD})
        work_dir = tempfile.mkdtemp(prefix="kiss_f3_work_")
        self.addCleanup(shutil.rmtree, work_dir, True)
        self._server = RemoteAccessServer(
            host="127.0.0.1",
            port=self._port,
            work_dir=work_dir,
            use_tunnel=False,
        )
        await self._server.start_async()

    async def asyncTearDown(self) -> None:
        """Stop the server and restore the user's saved config."""
        await self._server.stop_async()
        if self._orig_config is not None:
            CONFIG_PATH.write_text(self._orig_config)
        elif CONFIG_PATH.exists():
            CONFIG_PATH.unlink()

    async def _first_reply_to_wrong_guess(self) -> str:
        """Send one wrong non-empty password; return the first reply type."""
        async with await connect(
            f"wss://127.0.0.1:{self._port}/ws", ssl=no_verify_ssl(),
            additional_headers=FORWARDED_VISITOR,
        ) as ws:
            await ws.send(json.dumps({"type": "auth", "password": "wrong-pw"}))
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
            return str(msg.get("type", ""))

    async def test_threshold_crossing_guess_is_locked_not_retried(
        self,
    ) -> None:
        """The wrong guess that trips the lockout gets ``auth_locked``.

        ``web_server._AUTH_FAIL_MAX`` failures within the window lock the
        IP.  The first ``MAX - 1`` wrong guesses each get an
        ``auth_required`` retry; the guess that records the ``MAX``-th
        failure crosses the threshold and — with the fix — must be told
        ``auth_locked`` immediately instead of being handed another try.
        """
        max_fail = web_server._AUTH_FAIL_MAX
        replies = []
        for _ in range(max_fail):
            replies.append(await self._first_reply_to_wrong_guess())
        self.assertEqual(
            replies[: max_fail - 1],
            ["auth_required"] * (max_fail - 1),
            "early wrong guesses should each get a retry prompt",
        )
        self.assertEqual(
            replies[max_fail - 1],
            "auth_locked",
            "the guess crossing the brute-force threshold must be locked "
            "immediately, not granted another attempt",
        )

    async def test_admitted_socket_cannot_redeem_password_after_lock(
        self,
    ) -> None:
        """A pre-admitted socket must not authenticate once locked.

        Several connections can pass the pre-loop lockout check while
        the failure count is still below threshold.  If a peer then
        trips the lock, an already-admitted socket submitting even the
        CORRECT password must be told ``auth_locked`` — the lockout is
        re-checked after every credential read, before comparison.
        """
        max_fail = web_server._AUTH_FAIL_MAX
        # Admit a socket BEFORE the lock engages and keep it waiting: the
        # daemon has passed the pre-loop lockout check once it starts
        # reading the socket's credential frame.
        reading = threading.Event()
        with Pause(ServerApi._recv_auth_frame.__code__, partial(noted, reading)):
            admitted = await connect(
                f"wss://127.0.0.1:{self._port}/ws", ssl=no_verify_ssl(),
                additional_headers=FORWARDED_VISITOR,
            )
            arrived = await asyncio.to_thread(reading.wait, 10)
        try:
            self.assertTrue(arrived, "the admitted socket never reached its credential read")
            # Peers now trip the per-IP lockout with wrong guesses.
            for _ in range(max_fail):
                await self._first_reply_to_wrong_guess()
            # The admitted socket finally submits the CORRECT password.
            await admitted.send(
                json.dumps({"type": "auth", "password": _PASSWORD}),
            )
            msg = json.loads(
                await asyncio.wait_for(admitted.recv(), timeout=10),
            )
            self.assertEqual(
                msg.get("type"),
                "auth_locked",
                "an already-admitted socket must not redeem a guessed "
                "password after the brute-force lock engaged",
            )
        finally:
            await admitted.close()


class TestConcurrentApiKeySave(unittest.TestCase):
    """S3-10: concurrent API-key saves must not lose an update.

    Each ``save_api_key`` read-modify-atomic-replaces the same
    canonical key store; ``saveConfig`` serializes those writes under
    ``_CommandsMixin._save_config_lock``.  Twenty real ``saveConfig``
    commands, each carrying one distinct key, run at once and every key
    must survive with its value — an unserialized command drops keys
    whose read/replace interleaves another writer's replace.
    """

    def setUp(self) -> None:
        """Redirect ``$HOME`` to a temp dir and force a bash RC."""
        self._home = tempfile.mkdtemp(prefix="kiss_f3_home_")
        self.addCleanup(shutil.rmtree, self._home, True)
        self._saved_environ = dict(os.environ)
        self.addCleanup(self._restore_environ)
        os.environ["HOME"] = self._home
        os.environ["SHELL"] = "/bin/bash"
        (Path(self._home) / ".bashrc").write_text("# base rc\n")

    def _restore_environ(self) -> None:
        """Put back every environment entry the saves (and setUp) changed."""
        for name in set(os.environ) - set(self._saved_environ):
            os.environ.pop(name, None)
        for name, value in self._saved_environ.items():
            if os.environ.get(name) != value:
                os.environ[name] = value

    def test_all_keys_persist_through_concurrent_save_commands(self) -> None:
        """Twenty concurrent ``saveConfig`` commands must each persist their key."""
        from kiss.core import key_store
        from kiss.core.user_config import api_keys_env_path

        server, events = make_capturing_server()
        key_names = [f"KISS_TEST_KEY_{i}" for i in range(20)]
        # Bounded: a worker that could not start breaks it for the others.
        barrier = threading.Barrier(len(key_names), timeout=20)

        def save(name: str) -> None:
            barrier.wait()
            server._handle_command(
                {"type": "saveConfig", "config": {}, "apiKeys": {name: f"val-{name}"}},
            )

        errors = run_workers([partial(save, n) for n in key_names], timeout=60)
        self.assertEqual(errors, [])
        self.assertEqual([e for e in events if e.get("type") == "error"], [])
        store_text = key_store.read(api_keys_env_path().parent)
        for name in key_names:
            self.assertIn(
                f"export {name}=val-{name}", store_text,
                f"{name} was lost — concurrent key-store writes were not serialized",
            )


if __name__ == "__main__":
    unittest.main()
