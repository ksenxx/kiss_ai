# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: the job name in ``/api/jobs/<job>/trajectories`` is decoded once.

``_process_request`` URL-decodes the whole request path before dispatch;
``_trajectory_job_response`` must NOT unquote the job segment a second
time, or a job directory whose name contains a literal percent-escape
(e.g. ``job_%20a`` on disk) is double-decoded to ``job_ a`` and spuriously
404s.  The standalone visualizer decodes exactly once.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from kiss.core.user_config import save_config
from kiss.server import web_server
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import https_get, write_trajectory
from kiss.tests.server.parallel_agent_harness import override_attribute


class TestJobNameSingleDecode(IsolatedAsyncioTestCase):
    """Job dirs with literal percent-escapes in their names must resolve."""

    async def asyncSetUp(self) -> None:
        # The session-shared config.json is restored by the autouse
        # ``_isolated_shared_config`` fixture.
        save_config({"remote_password": ""})

        tmp = Path(tempfile.mkdtemp(prefix="kiss_traj_pct_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        self._jobs_root = tmp / "jobs"
        self._jobs_root.mkdir()
        write_trajectory(self._jobs_root, "job_%20a", "Agent Pct")
        write_trajectory(self._jobs_root, "job_plain", "Agent Plain")
        jobs_root = self._jobs_root
        override_attribute(self, web_server, "get_jobs_root", lambda *a, **k: jobs_root)

        work_dir = tmp / "work"
        work_dir.mkdir()
        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, work_dir=str(work_dir),
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def _http_get(self, path: str) -> tuple[int, str]:
        return await https_get(self.server.port, path)

    async def test_percent_escaped_job_name_resolves(self) -> None:
        """A dir literally named ``job_%20a`` is reachable via ``job_%2520a``."""
        status, body = await self._http_get("/api/jobs/job_%2520a/trajectories")
        self.assertEqual(status, 200)
        trajectories = json.loads(body)
        self.assertEqual(len(trajectories), 1)
        self.assertEqual(trajectories[0]["name"], "Agent Pct")

    async def test_plain_job_name_still_resolves(self) -> None:
        """Behavior for normal (unescaped) job names is unchanged."""
        status, body = await self._http_get("/api/jobs/job_plain/trajectories")
        self.assertEqual(status, 200)
        trajectories = json.loads(body)
        self.assertEqual(len(trajectories), 1)
        self.assertEqual(trajectories[0]["name"], "Agent Plain")

    async def test_traversal_job_name_still_rejected(self) -> None:
        """A job name decoding to path traversal is still rejected (400)."""
        status, _ = await self._http_get("/api/jobs/..%2Fetc/trajectories")
        self.assertEqual(status, 400)
