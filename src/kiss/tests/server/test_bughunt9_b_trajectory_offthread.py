# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: trajectory endpoints must not do disk I/O on the event loop.

``/trajectories``, ``/api/jobs`` and ``/api/jobs/<job>/trajectories``
walk the jobs root and parse trajectory YAML from disk.  Like the
neighbouring ``/voice-model.tar.gz`` and ``/media/`` branches, that work
must run via ``asyncio.to_thread`` so a large or slow jobs root does not
stall the event loop for every other client.  The test wraps the real
``list_jobs`` / validated-directory trajectory loader functions (and the template
``Path``) with thin recorders that note which thread executes them, then
asserts none of them ran on the server's event-loop thread while the
responses stay byte-for-byte correct.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any
from unittest import IsolatedAsyncioTestCase

from kiss.core.user_config import save_config
from kiss.server import web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import https_get, write_trajectory
from kiss.tests.server.parallel_agent_harness import override_attribute
from kiss.viz_trajectory import server as viz_server


class _ThreadRecordingPath(Path):
    """A real ``Path`` whose ``read_bytes`` records the calling thread."""

    recorded: list[int] = []

    def read_bytes(self) -> bytes:
        _ThreadRecordingPath.recorded.append(threading.get_ident())
        return super().read_bytes()


class TestTrajectoryEndpointsOffThread(IsolatedAsyncioTestCase):
    """Assert trajectory disk work runs off the server event-loop thread."""

    async def asyncSetUp(self) -> None:
        # The session-shared config.json is restored by the autouse
        # ``_isolated_shared_config`` fixture.
        save_config({"remote_password": ""})

        tmp = Path(tempfile.mkdtemp(prefix="kiss_traj_thr_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        self._jobs_root = tmp / "jobs"
        self._jobs_root.mkdir()
        write_trajectory(self._jobs_root, "job_2024_01_01_00_00_00_1", "Agent A")
        jobs_root = self._jobs_root
        override_attribute(self, web_server, "get_jobs_root", lambda *a, **k: jobs_root)

        self._list_threads: list[int] = []
        self._load_threads: list[int] = []
        orig_list, orig_load = web_server.list_jobs, viz_server.load_job_trajectories
        list_threads, load_threads = self._list_threads, self._load_threads

        def recording_list_jobs(artifact_dir: Path) -> list[dict]:
            list_threads.append(threading.get_ident())
            return orig_list(artifact_dir)

        def recording_load(
            artifact_dir: Path, job_name: str, job_dir: Path | None = None,
        ) -> list[dict[str, Any]]:
            load_threads.append(threading.get_ident())
            return orig_load(artifact_dir, job_name, job_dir=job_dir)

        override_attribute(self, web_server, "list_jobs", recording_list_jobs)
        override_attribute(self, viz_server, "load_job_trajectories", recording_load)

        _ThreadRecordingPath.recorded = []
        override_attribute(
            self, web_server, "TRAJECTORY_TEMPLATE",
            _ThreadRecordingPath(str(web_server.TRAJECTORY_TEMPLATE)),
        )

        work_dir = tmp / "work"
        work_dir.mkdir()
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, work_dir=str(work_dir),
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()
        self._loop_thread = threading.get_ident()

    async def _http_get(self, path: str) -> tuple[int, str]:
        return await https_get(self.server.port, path)

    async def test_api_jobs_runs_off_loop_thread(self) -> None:
        """``list_jobs`` for /api/jobs must not run on the event loop."""
        status, body = await self._http_get("/api/jobs")
        self.assertEqual(status, 200)
        jobs = json.loads(body)
        self.assertEqual(jobs[0]["name"], "job_2024_01_01_00_00_00_1")
        self.assertTrue(self._list_threads)
        for ident in self._list_threads:
            self.assertNotEqual(ident, self._loop_thread)

    async def test_job_trajectories_runs_off_loop_thread(self) -> None:
        """``load_job_trajectories`` must not run on the event loop."""
        status, body = await self._http_get(
            "/api/jobs/job_2024_01_01_00_00_00_1/trajectories"
        )
        self.assertEqual(status, 200)
        trajectories = json.loads(body)
        self.assertEqual(trajectories[0]["name"], "Agent A")
        self.assertTrue(self._load_threads)
        for ident in self._load_threads:
            self.assertNotEqual(ident, self._loop_thread)

    async def test_trajectories_page_read_off_loop_thread(self) -> None:
        """The visualizer template read must not run on the event loop."""
        status, body = await self._http_get("/trajectories/")
        self.assertEqual(status, 200)
        self.assertIn("<html", body.lower())
        self.assertTrue(_ThreadRecordingPath.recorded)
        for ident in _ThreadRecordingPath.recorded:
            self.assertNotEqual(ident, self._loop_thread)
