# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for trajectory-viewer job discovery.

Verify that :func:`kiss.viz_trajectory.server.list_jobs` aggregates jobs from
every ``.kiss.artifacts/jobs`` root beneath the project - the main directory,
git worktrees, nested artifact directories - so the viewer loads all jobs, and
that :func:`load_job_trajectories` resolves jobs stored in those extra roots.
"""

from __future__ import annotations

import os
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.request
from collections.abc import Callable
from functools import partial
from pathlib import Path
from unittest import TestCase

import yaml

from kiss.tests.conftest import posix_only, source_pinned_env
from kiss.tests.server.conftest import write_trajectory as _write_trajectory
from kiss.viz_trajectory import server as viz_server
from kiss.viz_trajectory.server import (
    find_job_dir,
    list_jobs,
    load_job_trajectories,
)


def _descriptors_of(path: Path) -> int:
    """How many of this process's open descriptors refer to *path* (Linux ``/proc`` only)."""
    target = path.stat()
    count = 0
    for name in os.listdir("/proc/self/fd"):
        try:
            fd_stat = os.stat(f"/proc/self/fd/{name}")
        except OSError:  # closed since the listing (the listing's own descriptor)
            continue
        count += (fd_stat.st_dev, fd_stat.st_ino) == (target.st_dev, target.st_ino)
    return count


class TestJobDiscovery(TestCase):
    """Test aggregation of jobs across multiple artifact roots."""

    def setUp(self) -> None:
        self.project = Path(tempfile.mkdtemp(prefix="kiss_viz_test_"))
        self.addCleanup(shutil.rmtree, self.project, True)
        self.main_jobs = self.project / ".kiss.artifacts" / "jobs"
        self.main_jobs.mkdir(parents=True)

    def test_main_jobs_listed(self) -> None:
        """Jobs in the primary artifact root are listed."""
        _write_trajectory(self.main_jobs, "job_2024_01_01_00_00_00_1", "Main")
        jobs = list_jobs(self.main_jobs)
        self.assertEqual([j["name"] for j in jobs], ["job_2024_01_01_00_00_00_1"])
        self.assertEqual(jobs[0]["trajectory_count"], 1)

    def test_worktree_jobs_aggregated(self) -> None:
        """Jobs stored inside a git worktree's artifact root are also listed."""
        _write_trajectory(self.main_jobs, "job_2024_01_01_00_00_00_1", "Main")
        wt_jobs = (
            self.project / ".kiss-worktrees" / "wt1" / ".kiss.artifacts" / "jobs"
        )
        wt_jobs.mkdir(parents=True)
        _write_trajectory(wt_jobs, "job_2024_02_02_00_00_00_2", "Worktree")

        names = {j["name"] for j in list_jobs(self.main_jobs)}
        self.assertEqual(
            names, {"job_2024_01_01_00_00_00_1", "job_2024_02_02_00_00_00_2"}
        )

    def test_nested_and_sibling_jobs_aggregated(self) -> None:
        """Jobs in nested and sibling artifact roots are listed too."""
        _write_trajectory(self.main_jobs, "job_2024_01_01_00_00_00_1", "Main")
        nested = self.main_jobs / ".kiss.artifacts" / "jobs"
        nested.mkdir(parents=True)
        _write_trajectory(nested, "job_2024_03_03_00_00_00_3", "Nested")
        sibling = self.project / "src" / ".kiss.artifacts" / "jobs"
        sibling.mkdir(parents=True)
        _write_trajectory(sibling, "job_2024_04_04_00_00_00_4", "Sibling")

        names = {j["name"] for j in list_jobs(self.main_jobs)}
        self.assertEqual(
            names,
            {
                "job_2024_01_01_00_00_00_1",
                "job_2024_03_03_00_00_00_3",
                "job_2024_04_04_00_00_00_4",
            },
        )

    def test_scratch_directories_are_not_searched(self) -> None:
        """A copy of the project in a scratch ``tmp/`` lends the listing no jobs.

        ``tmp/`` is where agents leave their working files: on a machine
        that had run many tasks it held millions of directories, and the
        walk through them kept ``/api/jobs`` (and the daemon's exit, which
        waits for the walk's thread) busy for minutes.  Only the ``tmp/``
        of the checkout and of each worktree is that folder: a worktree
        named ``tmp`` and a folder ``tmp/`` of the project are searched
        like any other.
        """
        _write_trajectory(self.main_jobs, "job_2024_01_01_00_00_00_1", "Main")
        worktrees = self.project / ".kiss-worktrees"
        for scratch in (self.project / "tmp", worktrees / "wt1" / "tmp", worktrees / "tmp" / "tmp"):
            copy_jobs = scratch / "copy" / ".kiss.artifacts" / "jobs"
            _write_trajectory(copy_jobs, "job_2024_06_06_00_00_00_6", "Scratch")
        for named_tmp, job in (
            (worktrees / "tmp", "job_2024_02_02_00_00_00_2"),
            (self.project / "src" / "tmp", "job_2024_03_03_00_00_00_3"),
        ):
            _write_trajectory(named_tmp / ".kiss.artifacts" / "jobs", job, "Named tmp")

        names = [j["name"] for j in list_jobs(self.main_jobs)]
        self.assertEqual(
            names,
            [
                "job_2024_03_03_00_00_00_3",
                "job_2024_02_02_00_00_00_2",
                "job_2024_01_01_00_00_00_1",
            ],
        )

    def test_sorted_newest_first(self) -> None:
        """Aggregated jobs are sorted newest-first by their timestamp."""
        _write_trajectory(self.main_jobs, "job_2024_01_01_00_00_00_1", "Old")
        wt_jobs = (
            self.project / ".kiss-worktrees" / "wt1" / ".kiss.artifacts" / "jobs"
        )
        wt_jobs.mkdir(parents=True)
        _write_trajectory(wt_jobs, "job_2024_12_31_00_00_00_2", "New")

        names = [j["name"] for j in list_jobs(self.main_jobs)]
        self.assertEqual(
            names, ["job_2024_12_31_00_00_00_2", "job_2024_01_01_00_00_00_1"]
        )

    def test_load_trajectories_from_worktree_job(self) -> None:
        """Trajectories load for a job that lives only in a worktree root."""
        wt_jobs = (
            self.project / ".kiss-worktrees" / "wt1" / ".kiss.artifacts" / "jobs"
        )
        wt_jobs.mkdir(parents=True)
        _write_trajectory(wt_jobs, "job_2024_02_02_00_00_00_2", "Worktree")

        trajectories = load_job_trajectories(self.main_jobs, "job_2024_02_02_00_00_00_2")
        self.assertEqual(len(trajectories), 1)
        self.assertEqual(trajectories[0]["name"], "Worktree")

    def test_find_missing_job_returns_none(self) -> None:
        """A job name absent from every root resolves to ``None``."""
        self.assertIsNone(find_job_dir(self.main_jobs, "job_does_not_exist_0"))

    def test_non_standard_root_only_scans_directly(self) -> None:
        """A jobs dir not under ``.kiss.artifacts`` is scanned directly only."""
        plain_dir = tempfile.mkdtemp(prefix="kiss_viz_plain_")
        self.addCleanup(shutil.rmtree, plain_dir, True)
        plain = Path(plain_dir) / "jobs"
        plain.mkdir()
        _write_trajectory(plain, "job_2024_05_05_00_00_00_5", "Plain")
        names = {j["name"] for j in list_jobs(plain)}
        self.assertEqual(names, {"job_2024_05_05_00_00_00_5"})

    def _job_copies(self, job: str, newer_by_ns: int) -> Path:
        """Write ``job`` in the main checkout and in a worktree whose copy
        is ``newer_by_ns`` newer; return the worktree's jobs directory."""
        wt_jobs = self.project / ".kiss-worktrees" / "wt1" / ".kiss.artifacts" / "jobs"
        _write_trajectory(self.main_jobs, job, "Main")
        _write_trajectory(wt_jobs, job, "Worktree")
        older = 1_780_000_000_000_000_000
        os.utime(self.main_jobs / job, ns=(older, older))
        os.utime(wt_jobs / job, ns=(older + newer_by_ns, older + newer_by_ns))
        return wt_jobs

    def test_find_job_dir_compares_nanosecond_mtimes(self) -> None:
        """Two copies whose mtimes differ only below float precision still
        order correctly (``st_mtime`` saw them as a tie)."""
        job = "job_2024_03_03_00_00_00_3"
        wt_jobs = self._job_copies(job, 100)
        main_stat, wt_stat = (self.main_jobs / job).stat(), (wt_jobs / job).stat()
        if main_stat.st_mtime_ns == wt_stat.st_mtime_ns:
            self.skipTest("filesystem stores coarser than 100 ns mtimes")
        self.assertEqual(main_stat.st_mtime, wt_stat.st_mtime)
        self.assertEqual(find_job_dir(self.main_jobs, job), (wt_jobs / job).resolve())

    def test_route_serves_the_listed_copy_and_dotted_names(self) -> None:
        """The standalone route opens exactly the copy the listing picked
        (the newer worktree copy) and a listed name holding ``..``; an
        unlisted name is 404."""
        job = "job_2024_02_02_00_00_00_2"
        wt_jobs = self._job_copies(job, 2_000_000_000)  # 2 s: any filesystem
        _write_trajectory(self.main_jobs, "job_a..b", "Dotted")
        self.assertEqual(find_job_dir(self.main_jobs, job), (wt_jobs / job).resolve())

        self.addCleanup(setattr, viz_server, "ARTIFACT_DIR", viz_server.ARTIFACT_DIR)
        viz_server.ARTIFACT_DIR = self.main_jobs
        client = viz_server.app.test_client()
        names = {j["name"] for j in client.get("/api/jobs").get_json()}
        self.assertEqual(names, {job, "job_a..b"})
        detail = client.get(f"/api/jobs/{job}/trajectories").get_json()
        self.assertEqual([t["name"] for t in detail], ["Worktree"])
        dotted = client.get("/api/jobs/job_a..b/trajectories")
        self.assertEqual(dotted.status_code, 200)
        self.assertEqual(dotted.get_json()[0]["name"], "Dotted")
        self.assertEqual(client.get("/api/jobs/..job_x/trajectories").status_code, 404)


class TestTrajectoryFiles(TestCase):
    """Malformed or hostile trajectory entries stay local to their file."""

    def setUp(self) -> None:
        self.jobs = Path(tempfile.mkdtemp(prefix="kiss_viz_files_")) / "jobs"
        self.addCleanup(shutil.rmtree, self.jobs.parent, True)
        self.job = "job_2024_01_01_00_00_00_1"
        _write_trajectory(self.jobs, self.job, "Good")
        self.traj_dir = self.jobs / self.job / "trajectories"

    def _write(self, name: str, text: str) -> None:
        (self.traj_dir / name).write_text(text)

    def test_directory_entries_are_skipped_and_rejected(self) -> None:
        """A directory named like a trajectory is not counted, and one that
        replaced a listed file is rejected without leaking its descriptor."""
        swapped = self.traj_dir / "trajectory_2.yaml"
        swapped.mkdir()
        self.assertEqual(list_jobs(self.jobs)[0]["trajectory_count"], 1)
        self.assertEqual([t["name"] for t in load_job_trajectories(self.jobs, self.job)],
                         ["Good"])
        has_proc = Path("/proc/self/fd").is_dir()
        before = _descriptors_of(swapped) if has_proc else 0
        # Windows refuses to open a directory; POSIX opens it and fstat rejects it.
        expected = PermissionError if os.name == "nt" else ValueError
        for _ in range(5):
            with self.assertRaises(expected):
                viz_server._parse_trajectory_yaml(swapped)
        if has_proc:
            self.assertEqual(_descriptors_of(swapped), before)

    @staticmethod
    def _call(results: queue.Queue[object], func: Callable[[], object]) -> None:
        try:
            results.put(func())
        except Exception as exc:  # the outcome under test, reported to the test
            results.put(exc)

    @staticmethod
    def _release_reader(fifo: Path) -> None:
        """Unblock a reader stuck opening ``fifo`` (no-op when none is)."""
        try:
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass

    def _bounded(self, func: Callable[[], object]) -> object:
        """Run ``func`` on a worker and fail (not hang) past 10 s."""
        results: queue.Queue[object] = queue.Queue()
        threading.Thread(target=self._call, args=(results, func), daemon=True).start()
        try:
            return results.get(timeout=10)
        except queue.Empty:
            self.fail("blocked opening a FIFO")

    @posix_only("FIFO")
    def test_fifo_entries_neither_block_nor_load(self) -> None:
        """A FIFO named like a trajectory is skipped by the listing, and one
        swapped in after it is rejected on its descriptor; opening a FIFO
        with no writer used to block the request forever."""
        fifo = self.traj_dir / "trajectory_1.yaml"
        os.mkfifo(fifo)
        self.addCleanup(self._release_reader, fifo)
        self.assertEqual(list_jobs(self.jobs)[0]["trajectory_count"], 1)
        loaded = self._bounded(partial(load_job_trajectories, self.jobs, self.job))
        assert isinstance(loaded, list)
        self.assertEqual([t["name"] for t in loaded], ["Good"])
        parsed = self._bounded(partial(viz_server._parse_trajectory_yaml, fifo))
        self.assertIsInstance(parsed, ValueError)

    def test_non_json_values_are_isolated_per_file(self) -> None:
        """A NaN drops only its own file; dates become strings; a huge
        integer timestamp sorts as 0 instead of failing the whole job."""
        self._write("trajectory_1.yaml", "name: NaN\nrun_start_timestamp: .nan\n")
        self._write("trajectory_2.yaml", "name: Dated\nrun_start_timestamp: 2024-01-01\n")
        self._write("trajectory_3.yaml", f"name: Huge\nrun_start_timestamp: {10**400}\n")
        trajectories = load_job_trajectories(self.jobs, self.job)
        self.assertEqual(sorted(t["name"] for t in trajectories), ["Dated", "Good", "Huge"])
        dated = next(t for t in trajectories if t["name"] == "Dated")
        self.assertEqual(dated["run_start_timestamp"], "2024-01-01")
        self.assertEqual(viz_server._trajectory_sort_key({"run_start_timestamp": 10**400}), 0.0)

    def test_budget_prefers_the_runs_total_budget(self) -> None:
        """``total_budget`` beats the legacy keys, and a zero cap is kept."""
        legacy = {"config": {"agent": {"max_agent_budget": 10.0}}}
        cases = [
            ({**legacy, "total_budget": 2.5}, 2.5),
            ({**legacy, "total_budget": 0}, 0),
            ({**legacy, "max_agent_budget": 3.0}, 3.0),
            (legacy, 10.0),
            ({}, 0.0),
        ]
        for data, expected in cases:
            self._write("trajectory_0.yaml", yaml.safe_dump(data))
            parsed = viz_server._parse_trajectory_yaml(self.traj_dir / "trajectory_0.yaml")
            self.assertEqual(parsed["agent_max_budget"], expected, data)

    def test_oversized_job_name_timestamp_sorts_last(self) -> None:
        """A timestamp component beyond the C range does not fail the listing."""
        (self.jobs / f"job_{10**30}_01_01_00_00_00_x").mkdir()
        self.assertEqual(list_jobs(self.jobs)[0]["name"], self.job)


class TestCommandLine(TestCase):
    """The ``python -m kiss.viz_trajectory.server`` entry point."""

    _COMMAND = [sys.executable, "-m", "kiss.viz_trajectory.server"]
    # webbrowser runs /bin/true; a fixed encoding on both ends of the pipe.
    _ENV = source_pinned_env(BROWSER="true", PYTHONIOENCODING="utf-8")

    @staticmethod
    def _stop(proc: subprocess.Popen[str], reader: threading.Thread) -> None:
        """Kill the CLI and let *reader*, the one owner of its stdout, read it to EOF."""
        proc.kill()
        proc.wait(timeout=10)
        reader.join(timeout=10)
        assert not reader.is_alive(), "the CLI's stdout never reached EOF"
        assert proc.stdout is not None
        proc.stdout.close()

    @staticmethod
    def _read_banner(proc: subprocess.Popen[str], banner: queue.Queue[str]) -> None:
        """Put the first ``Server running at`` line, then ``""`` at EOF; the
        pipe is drained to the end so request logs never fill it."""
        assert proc.stdout is not None
        for line in proc.stdout:
            if banner.empty() and line.startswith("Server running at "):
                banner.put(line)
        banner.put("")

    def _banner_url(self, jobs: Path, host: str) -> str:
        """Start the CLI on ``host`` port 0 and return the URL it prints."""
        proc = subprocess.Popen(
            [*self._COMMAND, str(jobs), "--host", host, "--port", "0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            env=self._ENV,
        )
        banner: queue.Queue[str] = queue.Queue()
        reader = threading.Thread(target=self._read_banner, args=(proc, banner), daemon=True)
        self.addCleanup(self._stop, proc, reader)
        reader.start()
        line = banner.get(timeout=30)  # one deadline; queue.Empty fails the test
        self.assertTrue(line, "the CLI exited without printing its URL")
        return line.split()[-1]

    def test_port_zero_prints_the_bound_url(self) -> None:
        """With ``--port 0`` the printed URL names the real bound port (an
        IPv6 literal in brackets) and answers at once."""
        jobs = Path(tempfile.mkdtemp(prefix="kiss_viz_cli_"))
        self.addCleanup(shutil.rmtree, jobs, True)
        _write_trajectory(jobs, "job_2024_01_01_00_00_00_1", "Cli")
        hosts = [("127.0.0.1", r"^http://127\.0\.0\.1:[1-9][0-9]*$")]
        try:
            socket.create_server(("::1", 0), family=socket.AF_INET6).close()
            hosts.append(("::1", r"^http://\[::1\]:[1-9][0-9]*$"))
        except OSError:  # no IPv6 loopback on this machine
            pass
        for host, pattern in hosts:
            with self.subTest(host=host):
                url = self._banner_url(jobs, host)
                self.assertRegex(url, pattern)
                # No proxy: urllib's no_proxy does not match "[::1]".
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f"{url}/api/jobs", timeout=10) as resp:
                    self.assertIn(b"job_2024_01_01_00_00_00_1", resp.read())

    def test_regular_file_argument_is_rejected(self) -> None:
        """A path that is not a directory exits 1 before serving."""
        with tempfile.NamedTemporaryFile() as f:
            done = subprocess.run(
                [*self._COMMAND, f.name, "--port", "0"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=self._ENV,
                timeout=30,
            )
        self.assertEqual(done.returncode, 1)
        self.assertIn("is not a directory", done.stdout)
