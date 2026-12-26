# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``scripts/reinstall-kiss-web-when-idle.sh``.

The helper re-runs ``install.sh`` from a detached job once the kiss-web
daemon reports no in-flight task.  On 2026-10-28 an ad-hoc copy of it was
started with ``launchctl submit``, which keeps the program alive: every time
it finished, launchd restarted it, so it reinstalled and restarted kiss-web
every ~20 s whenever no task was running.  The macOS test here is the
regression test for that incident: it launches the REAL helper through
launchd and checks that the worker ran exactly once.

Every test runs the real script copied into a throwaway checkout whose
``install.sh`` and ``scripts/check-kiss-web-active-tasks.py`` are small
stand-ins driven by files in that checkout (how many probes stay busy, what
each install run prints), against a throwaway ``$HOME`` whose ``.kiss``
holds a daemon's endpoint file and whose ``.kiss/kiss/.venv/bin/python``
is this interpreter.  So nothing installs anything, restarts the real
daemon or touches the real ``~/.kiss``.  One test runs the real probe
against a stand-in daemon that reports a task in flight.  The
Linux launcher branches run on any OS through a ``PATH`` of symlinks to the
real tools plus stub ``uname`` / ``systemd-run`` / ``setsid`` binaries,
exactly as the install.sh tests stub ``git`` and ``curl``.
"""

import asyncio
import functools
import json
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from websockets.asyncio.server import ServerConnection

from kiss.core.processes import kill_env_marked
from kiss.tests.conftest import posix_only
from kiss.tests.local_ws import fake_daemon

pytestmark = posix_only("the helper is a bash script for macOS/Linux daemons")

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / "scripts" / "reinstall-kiss-web-when-idle.sh"
PROBE = REPO / "scripts" / "check-kiss-web-active-tasks.py"

# The probe exits 1 (busy) when its 0-based index is listed in ``busy-probes``
# (or that file says ``all``), else 0 (idle).  Each run appends to
# ``probe-log`` the endpoint file it was given, the interpreter it ran under
# and its strictness.
CHECK_STUB = """\
import os, pathlib, sys
root = pathlib.Path(__file__).resolve().parent.parent
count = root / "probe-count"
n = int(count.read_text() or 0)
count.write_text(str(n + 1))
with open(root / "probe-log", "a") as log:
    log.write("\\t".join([os.environ.get("KISS_SORCAR_LOCAL", ""), sys.executable,
                          os.environ.get("KISS_ACTIVE_TASKS_STRICT", "")]) + "\\n")
busy = (root / "busy-probes").read_text().split()
sys.exit(1 if busy == ["all"] or str(n) in busy else 0)
"""

# Each install run pops the first line of ``install-outcomes`` and prints it;
# a line of the form ``exit:N`` exits N without printing a status.
INSTALL_STUB = """\
#!/bin/bash
root="$(cd "$(dirname "$0")" && pwd)"
outcome="$(head -n 1 "$root/install-outcomes")"
tail -n +2 "$root/install-outcomes" > "$root/install-outcomes.next"
mv "$root/install-outcomes.next" "$root/install-outcomes"
echo "run $(wc -l < "$root/install-outcomes") remaining; args: $*"
case "$outcome" in
    exit:*) exit "${outcome#exit:}" ;;
    *) echo "   $outcome" ;;
esac
"""

TOOLS = ["bash", "date", "dirname", "basename", "sed", "id", "mkdir", "ls", "chmod", "grep",
         "sleep", "ps", "tr", "env", "head", "tail", "mv", "wc", "cat", "nohup"]


async def _busy_daemon(answered: list[dict], ws: ServerConnection) -> None:
    """Answer the probe's query with one task in flight, appending it to *answered*."""
    query = json.loads(await ws.recv())
    await ws.send(json.dumps({"type": "activeTasksResponse", "count": 1, "tabs": ["t"]}))
    answered.append(query)


class ReinstallWhenIdleTest(unittest.TestCase):
    """Run the real helper against a throwaway checkout and ``$HOME``."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="kiss-reinstall-test-"))
        # Cleanups run last-in first-out: the tree goes after every process that uses it.
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.checkout = self.root / "checkout"
        (self.checkout / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPT, self.checkout / "scripts" / SCRIPT.name)
        (self.checkout / "scripts" / "check-kiss-web-active-tasks.py").write_text(CHECK_STUB)
        install = self.checkout / "install.sh"
        install.write_text(INSTALL_STUB)
        install.chmod(0o755)
        (self.checkout / "probe-count").write_text("0")
        self.home = self.root / "home"
        self.kiss_python = self.app_python(self.home / ".kiss", "kiss")
        # The daemon's endpoint file: the worker asks the daemon of every
        # state directory that holds one (the stand-in probe never reads it).
        self.kiss_endpoint = self.endpoint(self.home / ".kiss")
        self.label = f"kiss-reinstall-test-{os.getpid()}-{time.time_ns()}"
        # Every worker of this test, and each command it started, carries the label in
        # its environment, however it was detached: a failed test leaves none running.
        self.addCleanup(kill_env_marked, f"KISS_REINSTALL_LABEL={self.label}")
        self.script = self.checkout / "scripts" / SCRIPT.name
        # The helper's temp directory: it logs in the agents' temp directory
        # there (kiss-tmp), never in the checkout.
        self.tmp = self.root / "temp"
        self.tmp.mkdir()
        self.logdir = self.tmp / "kiss-tmp" / "reinstall-kiss-web"
        self.log = self.logdir / f"{self.label}.log"
        self.env = {
            "HOME": str(self.home),
            "PATH": os.environ["PATH"],
            "TMPDIR": str(self.tmp),
            "KISS_REINSTALL_LABEL": self.label,
            "KISS_REINSTALL_POLL_SECONDS": "0.1",
            # A worker a failed test leaves behind gives up after five minutes.
            "KISS_REINSTALL_DEADLINE_SECONDS": "300",
        }

    def app_python(self, state_dir, app):
        """Make this interpreter the python of app *app* in state directory *state_dir*."""
        python = state_dir / app / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        return python

    def endpoint(self, state_dir):
        """Create the endpoint file of a daemon in state directory *state_dir*."""
        path = state_dir / "sorcar-local.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
        return path

    def probe_log(self):
        """Return ``[endpoint, interpreter, strictness]`` of each run of the stand-in probe."""
        return [line.split("\t") for line in
                (self.checkout / "probe-log").read_text().splitlines()]

    def arrange(self, busy_probes, outcomes):
        """Set which probes (0-based, or ``"all"``) report busy and what each install run prints."""
        busy = busy_probes if busy_probes == "all" else " ".join(str(i) for i in busy_probes)
        (self.checkout / "busy-probes").write_text(busy)
        (self.checkout / "install-outcomes").write_text("".join(o + "\n" for o in outcomes))

    def run_worker(self, **env):
        """Run the worker in the foreground with the test environment and *env*."""
        return subprocess.run(["/bin/bash", str(self.script), "--worker"], env={**self.env, **env},
                              capture_output=True, text=True, timeout=60)

    def wait_for_log(self, needle, timeout=30):
        """Return the worker log once ``needle`` appears in it."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.log.exists() and needle in self.log.read_text():
                return self.log.read_text()
            time.sleep(0.1)
        text = self.log.read_text() if self.log.exists() else "<no log>"
        self.fail(f"{needle!r} not in worker log after {timeout}s:\n{text}")

    def probes(self):
        return int((self.checkout / "probe-count").read_text())

    def transcripts(self):
        return sorted(p.name for p in self.logdir.glob(f"{self.label}.install-*.log"))

    def test_worker_waits_for_idle_retries_after_deferral_then_succeeds(self):
        # busy, idle, busy (resets the streak), idle x3 -> attempt 1.
        self.arrange(busy_probes=[0, 2], outcomes=[
            "kiss-web has tasks in flight; restart deferred (re-run this script once they finish).",
            "kiss-web is up (1s): http://localhost:8787",
        ])
        # $KISS_HOME names the daemon's own state directory, as it does in the
        # shell of a Sorcar task: that daemon is still asked once per poll.
        result = self.run_worker(KISS_HOME=str(self.home / ".kiss"))
        log = self.log.read_text()
        self.assertEqual(result.returncode, 0, log)
        self.assertEqual(result.stdout + result.stderr, "", "worker must log to its file only")
        self.assertIn("running install.sh (attempt 1)", log)
        self.assertIn("tasks became active again; waiting for an idle window and retrying.", log)
        self.assertIn("running install.sh (attempt 2)", log)
        self.assertIn("kiss-web restarted on the new code; done.", log)
        self.assertEqual(self.transcripts(),
                         [f"{self.label}.install-1.log", f"{self.label}.install-2.log"])
        # 6 probes before attempt 1 (see above), 3 idle probes before attempt 2.
        self.assertEqual(self.probes(), 9)
        transcript = (self.logdir / f"{self.label}.install-1.log").read_text()
        # A developer's install: one without --dev would delete the checkout.
        self.assertIn("args: --non-interactive --dev", transcript)
        # The agents' temp directory is the user's alone, as kiss.core.kiss_tmp
        # makes it, and nothing was written into the checkout's tmp/.
        self.assertEqual(stat.S_IMODE((self.tmp / "kiss-tmp").stat().st_mode), 0o700)
        self.assertFalse((self.checkout / "tmp").exists())

    def test_log_directory_avoids_a_kiss_tmp_that_is_not_the_users_own(self):
        """A link planted as ``kiss-tmp`` (a ``/tmp`` several users share) is not written through.

        The log directory is then in ``kiss-tmp-<uid>``, as ``kiss.core.kiss_tmp`` has it;
        with that name taken as well, the helper refuses.  (Another user's real directory
        takes the same branch; making one needs a second user.)
        """
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        (self.tmp / "kiss-tmp").symlink_to(elsewhere)
        self.arrange(busy_probes=[], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        result = self.run_worker()
        own = self.tmp / f"kiss-tmp-{os.getuid()}"
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("done.", (own / "reinstall-kiss-web" / f"{self.label}.log").read_text())
        shutil.rmtree(own)
        own.symlink_to(elsewhere)
        result = self.run_worker()
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"{own} is not a directory of your own; point TMPDIR at one", result.stderr)
        self.assertEqual(list(elsewhere.iterdir()), [])
        self.assertEqual(self.probes(), 3, "the refused worker asked no daemon")

    def test_log_directory_avoids_a_kiss_tmp_that_others_can_write_to(self):
        """What is in such a directory may be theirs; one they could only enter is closed."""
        (self.tmp / "kiss-tmp").mkdir()
        (self.tmp / "kiss-tmp").chmod(0o777)
        own = self.tmp / f"kiss-tmp-{os.getuid()}"
        own.mkdir()
        own.chmod(0o755)
        self.arrange(busy_probes=[], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        result = self.run_worker()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("done.", (own / "reinstall-kiss-web" / f"{self.label}.log").read_text())
        self.assertEqual(stat.S_IMODE(own.stat().st_mode), 0o700)
        self.assertEqual(list((self.tmp / "kiss-tmp").iterdir()), [])

    def test_worker_of_a_sub_agent_logs_in_the_directory_its_private_folder_is_in(self):
        """Its ``TMPDIR`` is that folder, which goes with the sub-agent; the log stays."""
        # The agents' directory is the user's alone, as kiss.core.kiss_tmp makes it: left to
        # a umask of 002 it is group-writable and the worker logs in kiss-tmp-<uid> instead.
        (self.tmp / "kiss-tmp").mkdir(mode=0o700)
        private = self.tmp / "kiss-tmp" / "kiss-sub-ab12cd34"
        private.mkdir()
        self.arrange(busy_probes=[], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        result = self.run_worker(TMPDIR=str(private))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("done.", self.log.read_text())
        self.assertEqual(list(private.iterdir()), [])

    def empty_temp_dir_under_a_waiting_worker(self, link_to=None):
        """Empty the temp directory of a worker that waits for an idle daemon (a link to
        *link_to* takes its place), let the daemon go idle and return the worker's exit code."""
        self.arrange(busy_probes="all", outcomes=["kiss-web is up (1s): http://localhost:8787"])
        worker = subprocess.Popen(["/bin/bash", str(self.script), "--worker"], env=self.env)
        try:
            self.wait_for_log("worker started")
            shutil.rmtree(self.tmp / "kiss-tmp")
            if link_to is not None:
                (self.tmp / "kiss-tmp").symlink_to(link_to)
            (self.checkout / "busy-probes").write_text("")
            return worker.wait(timeout=60)
        finally:
            worker.kill()
            worker.wait(timeout=30)

    def test_worker_makes_its_log_directory_again_when_the_temp_directory_was_emptied(self):
        """The job waits for hours, and a temp directory can be emptied meanwhile.

        The install transcript could then not be written, which read as an install
        without a restart status, and the worker gave up without a trace.
        """
        self.assertEqual(self.empty_temp_dir_under_a_waiting_worker(), 0)
        self.assertIn("kiss-web restarted on the new code; done.", self.log.read_text())
        self.assertEqual(self.transcripts(), [f"{self.label}.install-1.log"])
        self.assertEqual(stat.S_IMODE((self.tmp / "kiss-tmp").stat().st_mode), 0o700)

    def test_worker_does_not_write_through_a_link_that_took_its_temp_directory(self):
        """In a ``/tmp`` several users share, the emptied name can be taken by anyone."""
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        self.assertEqual(self.empty_temp_dir_under_a_waiting_worker(link_to=elsewhere), 1)
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_worker_accepts_an_unchanged_runtime_as_success(self):
        self.arrange(busy_probes=[],
                     outcomes=["kiss-web already serves this runtime; leaving it running."])
        result = self.run_worker()
        self.assertEqual(result.returncode, 0, self.log.read_text())
        self.assertIn("done.", self.log.read_text())
        self.assertEqual(self.transcripts(), [f"{self.label}.install-1.log"])

    def test_worker_accepts_an_update_the_running_daemon_took_over(self):
        """install.sh exits 0 having left a move to another Python line to kiss-web."""
        self.arrange(busy_probes=[], outcomes=[
            "it installs the update itself once no task is in flight, and starts none meanwhile",
            "kiss-web is up (1s): http://localhost:8787",
        ])
        result = self.run_worker()
        log = self.log.read_text()
        self.assertEqual(result.returncode, 0, log)
        self.assertIn("kiss-web took the update over and installs it once idle; done.", log)
        self.assertEqual(self.transcripts(), [f"{self.label}.install-1.log"])

    def test_worker_asks_every_state_directory_through_its_own_app(self):
        """Each daemon that published an endpoint is asked; one busy answer means busy.

        A white-label brand keeps its daemon's state, and the app whose
        python has the probe's dependencies, in its own home (``~/.s10s``,
        app ``~/.s10s/s10s``; ``~/.s10s/kiss`` before the app was named after
        the home), and ``$KISS_HOME`` names any directory (app ``kiss``).  The
        worker asked ``~/.kiss`` alone, so on such an install it took a busy
        daemon for an absent one.
        """
        home, elsewhere = self.home, self.root / "opt"
        brand_python = self.app_python(home / ".s10s", "s10s")
        legacy_python = self.app_python(home / ".old", "kiss")
        elsewhere_python = self.app_python(elsewhere, "kiss")
        bindir = self.root / "python3-bin"
        bindir.mkdir()
        (bindir / "python3").symlink_to(sys.executable)
        (home / ".cache").mkdir()  # no endpoint file: no daemon to ask
        asked = [
            [str(self.endpoint(home / ".bare")), str(bindir / "python3"), "1"],
            [str(self.kiss_endpoint), str(self.kiss_python), "1"],
            [str(self.endpoint(home / ".old")), str(legacy_python), "1"],
            [str(self.endpoint(home / ".s10s")), str(brand_python), "1"],
            [str(self.endpoint(elsewhere)), str(elsewhere_python), "1"],
        ]
        # The second daemon asked is busy once: that poll stops there.
        self.arrange(busy_probes=[1], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        result = self.run_worker(
            PATH=f"{bindir}:{os.environ['PATH']}", KISS_HOME=str(elsewhere),
        )
        self.assertEqual(result.returncode, 0, self.log.read_text())
        self.assertEqual(self.probe_log(), asked[:2] + asked * 3)
        self.assertEqual(self.transcripts(), [f"{self.label}.install-1.log"])

    def test_worker_installs_at_once_when_no_daemon_published_an_endpoint(self):
        self.kiss_endpoint.unlink()
        self.arrange(busy_probes="all", outcomes=["kiss-web is up (1s): http://localhost:8787"])
        result = self.run_worker(KISS_REINSTALL_DEADLINE_SECONDS="5")
        self.assertEqual(result.returncode, 0, self.log.read_text())
        self.assertEqual(self.probes(), 0)
        self.assertEqual(self.transcripts(), [f"{self.label}.install-1.log"])

    async def worker_beside_a_busy_daemon(self, endpoint_file, answered):
        """Run the worker, with a 3 s deadline, while a daemon at *endpoint_file* has a task
        (each query it answers is appended to *answered*)."""
        handler = functools.partial(_busy_daemon, answered)
        async with fake_daemon(self.root, handler, endpoint_file=endpoint_file):
            return await asyncio.to_thread(self.run_worker, KISS_REINSTALL_DEADLINE_SECONDS="3")

    def test_worker_waits_for_a_busy_daemon_in_a_brand_home(self):
        """The real probe, a daemon with a task in ``~/.s10s``: ``install.sh`` must not run."""
        shutil.copy(PROBE, self.checkout / "scripts" / PROBE.name)
        self.kiss_endpoint.unlink()
        # The brand's app python: this interpreter with its packages (a
        # symlink to it would lose the virtual environment).
        python = self.home / ".s10s" / "s10s" / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
        python.chmod(0o755)
        self.arrange(busy_probes=[], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        answered: list[dict] = []
        result = asyncio.run(
            self.worker_beside_a_busy_daemon(self.home / ".s10s" / "sorcar-local.json", answered)
        )
        log = self.log.read_text()
        self.assertEqual(result.returncode, 2, log)
        # The busy answer came from the daemon, not from a probe that could not reach it.
        self.assertIn("activeTasksQuery", [query.get("type") for query in answered], log)
        self.assertIn("deadline reached without an idle window; giving up.", log)
        self.assertEqual(self.transcripts(), [])

    def test_worker_uses_python3_when_the_app_venv_is_absent(self):
        self.arrange(busy_probes=[], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        self.kiss_python.unlink()
        bindir = self.root / "python3-bin"
        bindir.mkdir()
        (bindir / "python3").symlink_to(sys.executable)
        result = self.run_worker(PATH=f"{bindir}:{os.environ['PATH']}")
        self.assertEqual(result.returncode, 0, self.log.read_text())
        self.assertEqual(self.probes(), 3)

    def test_worker_gives_up_when_install_fails_without_a_restart_status(self):
        self.arrange(busy_probes=[], outcomes=["exit:3"])
        result = self.run_worker()
        self.assertEqual(result.returncode, 3)
        self.assertIn("ended without a restart status (exit=3); giving up.", self.log.read_text())

    def test_worker_gives_up_when_install_succeeds_without_a_restart_status(self):
        self.arrange(busy_probes=[], outcomes=["Installed nothing of note"])
        result = self.run_worker()
        self.assertEqual(result.returncode, 1)
        self.assertIn("ended without a restart status (exit=0); giving up.", self.log.read_text())

    def test_worker_gives_up_at_the_deadline_while_tasks_stay_in_flight(self):
        self.arrange(busy_probes="all", outcomes=["kiss-web is up (1s): http://localhost:8787"])
        # A poll interval longer than the deadline is cut short at the deadline.
        started = time.monotonic()
        result = self.run_worker(KISS_REINSTALL_DEADLINE_SECONDS="1",
                                 KISS_REINSTALL_POLL_SECONDS="30")
        self.assertLess(time.monotonic() - started, 15)
        self.assertEqual(result.returncode, 2)
        self.assertIn("deadline reached without an idle window; giving up.", self.log.read_text())
        self.assertEqual(self.transcripts(), [])

    def test_worker_refuses_an_interval_sleep_cannot_take(self):
        """An interval of 0 or ``abc`` made every poll a busy loop, ``inf`` never returned."""
        for poll, deadline in (("0", "5"), ("abc", "5"), ("inf", "5"), ("1", "1.5")):
            result = self.run_worker(KISS_REINSTALL_POLL_SECONDS=poll,
                                     KISS_REINSTALL_DEADLINE_SECONDS=deadline)
            self.assertEqual(result.returncode, 2, (poll, deadline))
            self.assertIn("must be a positive number", result.stderr)
        self.assertEqual(self.probes(), 0)

    def test_worker_reads_shorthand_numbers_and_stops_when_sleep_fails(self):
        """``.1`` is sleep's 0.1 and ``08`` eight seconds (not octal); a sleep that fails ends
        the worker instead of making each poll, or each retry after a deferral, a busy loop."""
        self.arrange(busy_probes=[], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        result = self.run_worker(KISS_REINSTALL_POLL_SECONDS=".1",
                                 KISS_REINSTALL_DEADLINE_SECONDS="08")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.probes(), 3)
        bindir = self.root / "sleep-bin"
        bindir.mkdir()
        (bindir / "sleep").write_text(
            '#!/bin/bash\nn=$(cat "$SLEEP_COUNT" 2>/dev/null || echo 0)\n'
            'echo $((n + 1)) > "$SLEEP_COUNT"\n'
            f'[ "$n" -lt "$SLEEP_WORKS" ] && exec {shutil.which("sleep")} "$@"\nexit 1\n')
        (bindir / "sleep").chmod(0o755)
        self.arrange(busy_probes=[], outcomes=[
            "kiss-web has tasks in flight; restart deferred (re-run this script once they finish).",
        ])
        # Sleep fails at once (while sampling), then on its third call (after the deferral).
        for works, probes in ((0, 4), (2, 7)):
            result = self.run_worker(PATH=f"{bindir}:{os.environ['PATH']}", SLEEP_WORKS=str(works),
                                     SLEEP_COUNT=str(self.root / f"sleeps-{works}"),
                                     KISS_REINSTALL_DEADLINE_SECONDS="30")
            self.assertEqual(result.returncode, 1, self.log.read_text())
            self.assertEqual(self.probes(), probes)
        transcript = (self.logdir / f"{self.label}.install-1.log").read_text()
        self.assertIn("restart deferred", transcript)
        self.assertEqual(self.log.read_text().count("sleep 0.1 failed; giving up."), 2)

    # ---- launcher branches -------------------------------------------------

    def stub_path(self, stubs):
        """A PATH of the real tools the script needs plus the given stubs.

        ``systemd-run`` and ``setsid`` are present only when stubbed, so the
        launcher's branch choice depends on the stubs alone, on any OS.
        """
        bindir = self.root / "bin"
        bindir.mkdir()
        for tool in TOOLS:
            real = shutil.which(tool)
            self.assertIsNotNone(real, tool)
            (bindir / tool).symlink_to(str(real))
        for name, body in stubs.items():
            stub = bindir / name
            stub.write_text(body)
            stub.chmod(0o755)
        return str(bindir)

    def run_launcher(self, path, **env):
        return subprocess.run(["/bin/bash", str(self.script)],
                              env={**self.env, "PATH": path, **env},
                              capture_output=True, text=True, timeout=60)

    def stubs_for(self, os_name, **stubs):
        """A PATH whose ``uname`` reports ``os_name`` plus the given stub binaries."""
        return self.stub_path({"uname": f"#!/bin/bash\necho {os_name}\n", **stubs})

    def test_linux_launcher_runs_the_worker_in_a_one_shot_transient_unit(self):
        self.arrange(busy_probes=[0], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        # The caller's daemon keeps its state in $KISS_HOME, which the unit
        # must be told: it does not inherit the caller's environment.
        elsewhere = self.root / "opt"
        self.kiss_endpoint.unlink()
        asked = [str(self.endpoint(elsewhere)), str(self.app_python(elsewhere, "kiss")), "1"]
        # The stub records its arguments and runs the trailing command
        # detached under the --setenv entries alone, as systemd-run would.
        systemd_run = (
            "#!/bin/bash\n"
            f"printf '%s\\n' \"$@\" > '{self.checkout}/systemd-run-args'\n"
            "exports=()\n"
            "while [ $# -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    --setenv=*) exports+=(\"${1#--setenv=}\") ;;\n"
            "    --*) ;;\n"
            "    *) break ;;\n"
            "  esac\n"
            "  shift\n"
            "done\n"
            "nohup env -i \"${exports[@]}\" \"$@\" </dev/null >/dev/null 2>&1 &\n"
        )
        result = self.run_launcher(
            self.stubs_for("Linux", **{"systemd-run": systemd_run}), KISS_HOME=str(elsewhere),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Detached job {self.label}", result.stdout)
        args = (self.checkout / "systemd-run-args").read_text().splitlines()
        self.assertEqual(args[:3], ["--user", f"--unit={self.label}", "--collect"])
        self.assertIn(f"--setenv=HOME={self.home}", args)
        self.assertIn(f"--setenv=KISS_HOME={elsewhere}", args)
        self.assertIn(f"--setenv=KISS_REINSTALL_LABEL={self.label}", args)
        # The unit has no temp directory of the caller's to find the log directory by.
        self.assertIn(f"--setenv=KISS_REINSTALL_LOGDIR={self.logdir}", args)
        self.assertIn(f"--setenv=KISS_REINSTALL_LOGROOT={self.logdir.parent}", args)
        self.assertIn("--setenv=KISS_REINSTALL_POLL_SECONDS=0.1", args)
        self.assertEqual(args[-3:], ["/bin/bash", str(self.script), "--worker"])
        self.assertTrue(os.path.isabs(args[-2]), "a transient unit starts in $HOME: absolute path")
        log = self.wait_for_log("done.")
        self.assertEqual(log.count("worker started"), 1)
        # Busy once, then idle for the three polls the worker wants.
        self.assertEqual(self.probe_log(), [asked] * 4)

    def test_launcher_falls_back_to_setsid_without_launchd_or_systemd(self):
        self.arrange(busy_probes=[], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        setsid = ("#!/bin/bash\n[ \"$1\" = -f ] && shift\n"
                  f"printf '%s\\n' \"$@\" > '{self.checkout}/setsid-args'\n"
                  "\"$@\" &\n")
        result = self.run_launcher(self.stubs_for("Linux", setsid=setsid))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Detached job {self.label}", result.stdout)
        # Without a $KISS_HOME of the caller's, the job is given none.
        args = (self.checkout / "setsid-args").read_text().splitlines()
        self.assertEqual(args[0], "env")
        self.assertEqual([arg for arg in args if arg.startswith("KISS_HOME=")], [])
        log = self.wait_for_log("done.")
        self.assertEqual(log.count("worker started"), 1)

    def test_launcher_reports_a_detacher_that_fails(self):
        self.arrange(busy_probes=[], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        failing = "#!/bin/bash\necho \"$(basename \"$0\") refused\" >&2\nexit 1\n"
        detachers = [("Darwin", "launchctl"), ("Linux", "systemd-run"), ("Linux", "setsid")]
        for os_name, detacher in detachers:
            with self.subTest(detacher=detacher):
                result = self.run_launcher(self.stubs_for(os_name, **{detacher: failing}))
                shutil.rmtree(self.root / "bin")
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"{detacher} refused", result.stderr)
                self.assertNotIn("Detached job", result.stdout)
                self.assertFalse(self.log.exists())

    def test_launcher_refuses_without_a_way_to_detach(self):
        self.arrange(busy_probes=[], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        result = self.run_launcher(self.stubs_for("Linux"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("need launchctl (macOS), systemd-run or setsid", result.stderr)
        self.assertFalse(self.log.exists())

    @unittest.skipUnless(platform.system() == "Darwin", "launchd is macOS only")
    def test_macos_launcher_runs_the_worker_exactly_once_and_unloads_its_label(self):
        """Regression test for the 2026-10-28 reinstall loop.

        ``launchctl submit`` kept the helper alive, so launchd restarted it
        after every exit and it reinstalled every ~20 s.  The launcher must
        load a one-shot job: after the worker reports ``done.`` there must be
        no second ``worker started``, no further probes, and no label left
        in ``launchctl list``.
        """
        domain = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}"],
                                capture_output=True, check=False, timeout=30)
        if domain.returncode != 0:
            self.skipTest("no launchd GUI domain for this user (not a logged-in session)")
        self.addCleanup(subprocess.run, ["launchctl", "bootout", f"gui/{os.getuid()}/{self.label}"],
                        capture_output=True, check=False, timeout=30)
        self.arrange(busy_probes=[0], outcomes=["kiss-web is up (1s): http://localhost:8787"])
        result = self.run_launcher(os.environ["PATH"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"Detached job {self.label}", result.stdout)
        log = self.wait_for_log("done.")
        self.assertIn("worker started", log)
        probes_at_done = self.probes()
        # launchd restarted the submit-job within a second; a label that is gone
        # cannot be restarted, so once it is gone the counts are final.
        deadline = time.monotonic() + 30
        while self.label in subprocess.run(["launchctl", "list"], capture_output=True, text=True,
                                           check=True, timeout=30).stdout:
            self.assertLess(time.monotonic(), deadline, "the one-shot job must unload its label")
            time.sleep(0.2)
        log = self.log.read_text()
        self.assertEqual(log.count("worker started"), 1, log)
        self.assertEqual(self.probes(), probes_at_done, "a relaunched worker would keep probing")
        self.assertEqual(self.transcripts(), [f"{self.label}.install-1.log"])


if __name__ == "__main__":
    unittest.main()
