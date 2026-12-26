# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test of ``install.sh --restart-only``.

kiss-web runs ``install.sh --restart-only`` (``KISS_HOME`` set, from the
work dir to serve) to finish a restart an earlier run deferred while
tasks were in flight.  The app is installed already; the run must only
(re)start the daemon from it -- no copy, no build, no hooks, no
password box, no webapp window -- keep the problems the deferred run
recorded for the restarted daemon to report, and do what a restart by
step [5/5] does: record the fingerprint, drop the deferred-restart
record and retire the app directory of the old name.

The real ``install.sh`` runs from a seeded fake checkout with a fake
HOME and the whitelisted PATH of ``test_install_update_lock`` (no
``systemctl``: the daemon is started as a detached process).  The
installed app's ``python`` is this test's interpreter and its
``kiss-web`` a stand-in daemon that records how it was started, writes
the endpoint file and listens on ``KISS_WEB_PORT``, as kiss-web does.
"""

import asyncio
import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from collections.abc import Awaitable, Callable, Collection, Mapping
from functools import partial
from pathlib import Path

import pytest
from websockets.asyncio.server import ServerConnection

from kiss.tests.conftest import find_free_port, is_root
from kiss.tests.local_ws import fake_daemon
from kiss.tests.scripts.test_deferred_restart_e2e import LOCK_HOLDER, _wait
from kiss.tests.scripts.test_install_app_script import extract_block
from kiss.tests.scripts.test_install_brand_homes_vscode_notice import STUB_UV
from kiss.tests.scripts.test_install_update_lock import (
    STUB_CLOUDFLARED,
    STUB_CURL,
    STUB_GIT,
    STUB_UNAME,
    WHITELISTED_TOOLS,
    _seed_project,
)
from kiss.tests.test_install_runtime_setup import (
    _tasks_handler,
    as_process,
    python_of_line,
)

pytest.importorskip("fcntl", reason="POSIX-only: bash install.sh and flock")

RECORDING_UV = """\
#!/bin/bash
echo "$UV_PROJECT_ENVIRONMENT $*${UV_LOCKED:+ under UV_LOCKED}" >> "$KISS_TEST_MARK_DIR/uv"
case " $* " in
    *" --frozen "*) [ ! -e "$KISS_TEST_MARK_DIR/staging-fails" ]; exit ;;
esac
if [ "$1" = venv ] && [ -e "$(dirname "$0")/python-on-the-range" ]; then
    mkdir -p "${@: -1}/bin" && cp "$(dirname "$0")/python-on-the-range" "${@: -1}/bin/python"
fi
"$(dirname "$0")/uv-app" "$@" || exit
[ "$1" != sync ] || cp "$(dirname "$0")/kiss-web" "$3/.venv/bin/kiss-web"
"""
"""A ``uv`` that records the project environment it is given, its arguments and
whether it hears a ``UV_LOCKED``.  The staging build (``sync --frozen``) only
succeeds or, with a ``staging-fails`` mark, fails; ``venv`` makes an environment
only of the Python ``python-on-the-range`` beside it, when there is one;
``uv-app`` beside it (``STUB_UV``) answers every other call, and the app it
builds gets this module's stand-in daemon (``kiss-web`` beside it), which comes
up as kiss-web does."""


def app_python_range() -> str:
    """``APP_PYTHON_RANGE`` as bash reads it from the ``kiss-platform`` block of ``install.sh``."""
    return subprocess.run(
        ["bash", "-c", extract_block("kiss-platform") + '\nprintf %s "$APP_PYTHON_RANGE"'],
        capture_output=True, text=True, check=True, timeout=30,
    ).stdout


KISS_WEB = """\
#!/bin/bash
echo "$$" >> "$KISS_TEST_MARK_DIR/daemon"
echo "KISS_HOME=$KISS_HOME APP=$0 PWD=$(pwd -P)" >> "$KISS_TEST_MARK_DIR/daemon-start"
echo "${_KISS_DEFERRED_UPDATE-unset}" >> "$KISS_TEST_MARK_DIR/daemon-env"
exec "$(dirname "$0")/python" -c 'import os, socket, time
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(os.environ["KISS_WEB_PORT"])))
s.listen()
with open(os.environ["KISS_HOME"] + "/sorcar-local.json", "w") as endpoint:
    endpoint.write("{\\"url\\":\\"ws://127.0.0.1:1/\\",\\"token\\":\\"t\\"}")
marks, deadline = os.environ["KISS_TEST_MARK_DIR"], time.monotonic() + 60
while os.path.isdir(marks) and not os.path.exists(marks + "/stop"):
    if time.monotonic() > deadline:
        break
    time.sleep(0.05)'
"""
"""The stand-in daemon: it publishes its endpoint once it listens, as kiss-web
does, so a port taken by another process fails the start instead of passing
for it; it runs until the test's ``stop`` mark, its folder's removal or a
minute, so no test signals a pid that may have been handed to a stranger."""

LATE_TEE = """\
#!/bin/bash
sleep 1
exec /usr/bin/tee "$@"
"""
"""A ``tee`` that starts late: what a run says arrives after the run has ended."""


class RestartOnlyTest(unittest.TestCase):
    """``install.sh --restart-only`` restarts kiss-web and does nothing else."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="kiss-install-restart-only-"))
        self.home = self.tmp / "home"
        self.marks = self.tmp / "marks"
        self.workdir = self.tmp / "work"
        for directory in (self.home, self.marks, self.workdir):
            directory.mkdir()
        tools = self.tmp / "tools"
        tools.mkdir()
        for name in (
            *WHITELISTED_TOOLS, "nohup", "chmod", "id", "mv", "env", "basename", "rmdir", "cp",
        ):
            real = shutil.which(name)
            assert real is not None, f"{name} is required by this test"
            os.symlink(real, tools / name)
        stubs = self.tmp / "stubs"
        stubs.mkdir()
        for name, body in (
            ("git", STUB_GIT), ("curl", STUB_CURL), ("uname", STUB_UNAME),
        ):
            (stubs / name).write_text(body)
            (stubs / name).chmod(0o755)
        self.project = self.tmp / "project"
        _seed_project(self.project)
        # The brand home kiss-web runs from, its app named after it.
        self.kiss_home = self.home / ".brand"
        self.app = self.kiss_home / "brand"
        (self.app / "src" / "kiss").mkdir(parents=True)
        (self.app / "src" / "kiss" / "a.pyc").write_bytes(b"")
        bin_dir = self.app / ".venv" / "bin"
        bin_dir.mkdir(parents=True)
        # The app is on a Python line of the range, whatever line runs this test.
        self.range = app_python_range()
        low = re.match(r">=(3\.\d+),", self.range)
        assert low is not None, self.range
        python_of_line(bin_dir / "python", low[1])
        (bin_dir / "kiss-web").write_text(KISS_WEB)
        (bin_dir / "kiss-web").chmod(0o755)
        self.env = {
            "PATH": f"{stubs}:{tools}",
            "HOME": str(self.home),
            "KISS_HOME": str(self.kiss_home),
            "KISS_WEB_START_TIMEOUT": "20",
            "KISS_TEST_MARK_DIR": str(self.marks),
            "KISS_TEST_RELEASE": str(self.tmp / "release"),
            "KISS_TEST_RELEASE2": str(self.tmp / "release2"),
            "LANG": "C",
        }
        (self.tmp / "release").touch()
        (self.tmp / "release2").touch()

    def tearDown(self) -> None:
        (self.marks / "stop").touch()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _marks(self, name: str) -> list[str]:
        path = self.marks / name
        return path.read_text().splitlines() if path.exists() else []

    def test_restart_only_restarts_kiss_web_from_the_installed_app(self) -> None:
        problems = self.kiss_home / ".install-problems"
        problems.write_text("WARNING: a hook of the deferred run failed\n")
        record = self.kiss_home / ".kiss-web.restart-pending"
        record.write_text("{}\n")
        legacy = self.kiss_home / "kiss"
        (legacy / "src" / "kiss").mkdir(parents=True)
        (legacy / "src" / "kiss" / "old.pyc").write_bytes(b"")

        proc = self._install("--restart-only", dev=False)
        out = proc.stdout

        self.assertEqual(proc.returncode, 0, out)
        self.assertIn(f">>> Restarting kiss-web onto the app in {self.app}...", out)
        self.assertIn("Starting kiss-web as a detached background process...", out)
        self.assertIn("kiss-web is up", out)
        self.assertEqual(
            self._marks("daemon-start"),
            [
                f"KISS_HOME={self.kiss_home} APP={self.app / '.venv' / 'bin' / 'kiss-web'}"
                f" PWD={self.workdir.resolve()}"
            ],
        )
        # Nothing was installed and nothing else ran.
        for step in ("[1/5]", "[5/5]", "post-install hook", "Remote access password",
                     "Waiting for the kiss-web daemon", "App install complete"):
            self.assertNotIn(step, out)
        self.assertFalse((self.app / "pyproject.toml").exists())
        self.assertFalse((self.app / "src" / "kiss" / "__init__.py").exists())
        # What a restart by step [5/5] leaves behind.
        self.assertTrue((self.kiss_home / ".kiss-web.fingerprint").exists())
        self.assertFalse(record.exists())
        self.assertIn(f"Removed the old app directory {legacy}", out)
        self.assertFalse(legacy.exists())
        # The deferred run's problems stay for the restarted daemon.
        self.assertEqual(
            problems.read_text(), "WARNING: a hook of the deferred run failed\n",
        )
        # The run is of a daemon from before ``--dev`` existed, which names no kind of
        # install: the tree it is made from stays.
        self.assertNotIn("Deleting the source code", out)
        self.assertTrue((self.project / "install.sh").exists())
        install_log = (self.home / ".kiss" / "install.log").read_text()
        self.assertIn("Restarting kiss-web onto the app", install_log)

    def test_a_full_install_still_drops_the_previous_runs_problems(self) -> None:
        """Without --restart-only a run starts afresh, as before."""
        problems = self.kiss_home / ".install-problems"
        problems.write_text("WARNING: an earlier run's problem\n")
        stubs = Path(self.env["PATH"].split(":")[0])
        for name, body in (("uv", STUB_UV), ("cloudflared", STUB_CLOUDFLARED)):
            (stubs / name).write_text(body)
            (stubs / name).chmod(0o755)
        proc = self._install(env={"KISS_SKIP_LAUNCH": "1", "KISS_TEST_PYTHON": sys.executable})
        out = proc.stdout
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn(f">>> [1/5] Copying KISS Sorcar to {self.app}...", out)
        self.assertNotIn("earlier run's problem", problems.read_text() if problems.exists() else "")

    # -- an update that moves the app to another Python line ----------------

    def _app_on_an_old_python_line(self, app: Path | None = None) -> None:
        """Put *app* (the installed one) on a Python line the range left behind; record uv."""
        python = (app or self.app) / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python_of_line(python, "3.9")
        (python.parents[2] / ".python-version").write_text("3.9\n")
        stubs = Path(self.env["PATH"].split(":")[0])
        for name, body in (
            ("uv", RECORDING_UV), ("uv-app", STUB_UV), ("kiss-web", KISS_WEB),
            ("cloudflared", STUB_CLOUDFLARED),
        ):
            (stubs / name).write_text(body)
            (stubs / name).chmod(0o755)
        self.env.update(KISS_TEST_PYTHON=sys.executable)

    def _install(
        self, *args: str, env: dict[str, str] | None = None, script: Path | None = None,
        cwd: Path | None = None, unlock: Path | None = None, dev: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Run *script* (the seeded checkout's ``install.sh``) with *args*, from the work dir.

        The install is a developer's (``--dev``), which keeps the checkout,
        unless *args* name the other kind: the last of the two counts.
        Without *dev* the run names no kind, as the ``--restart-only`` run
        that a daemon starts.
        ``stdout`` of the result holds both streams, read to their end: the
        run's ``tee`` may write the last of them after the run has ended.
        With *unlock*, another install holds the update lock until that file
        exists: it is made once the run says that it waits for the lock, and
        on every way out.

        Each run gets a port leased for it, which the daemon it starts binds
        well within the lease.  The run leads a process group of its own
        (``_KISS_NEW_SESSION`` skips the re-exec into a session of the
        installer's making), so a run that does not end in time is killed
        with every process of it, none left to hold the lock or write into
        the fixture the test removes.
        """
        with subprocess.Popen(
            ["bash", str(script or self.project / "install.sh"), "--non-interactive",
             *(("--dev",) if dev else ()), *args],
            cwd=cwd or self.workdir,
            env={
                **self.env, "KISS_WEB_PORT": str(find_free_port()), "_KISS_NEW_SESSION": "1",
                **(env or {}),
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        ) as run:
            deadline = time.monotonic() + 240
            try:
                while unlock is not None and not unlock.exists():
                    try:
                        said = run.communicate(timeout=0.2)[0]
                        break
                    except subprocess.TimeoutExpired as running:
                        if b"Waiting for the KISS update" in (running.output or b""):
                            unlock.touch()
                        self.assertLess(time.monotonic(), deadline, "the run to wait for the lock")
                else:
                    said = run.communicate(timeout=deadline - time.monotonic())[0]
            finally:
                # Killed first, so the wait of ``Popen.__exit__`` ends even if the touch fails.
                if run.returncode is None:  # Not reaped: its pid still names its group.
                    os.killpg(run.pid, signal.SIGKILL)
                if unlock is not None:
                    unlock.touch()
        return subprocess.CompletedProcess(run.args, run.wait(), said.decode(), "")

    async def _install_beside(
        self,
        daemons: Mapping[Path, Callable[[ServerConnection], Awaitable[None]]],
        *args: str,
        strangers: Collection[Path] = (),
        env: dict[str, str] | None = None,
        script: Path | None = None,
        unlock: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run the install while stand-in *daemons* answer, each through its endpoint file.

        The daemons live in this process, which also starts the run: each
        is the daemon that started it, except those of the endpoint files
        *strangers*, which name another process.
        """
        async with contextlib.AsyncExitStack() as stack:
            for endpoint, handler in daemons.items():
                await stack.enter_async_context(fake_daemon(
                    Path(tempfile.mkdtemp(dir=self.tmp)), handler, endpoint_file=endpoint,
                ))
                if endpoint in strangers:
                    as_process(endpoint, 1)
            return await asyncio.to_thread(
                self._install, *args, env=env, script=script, unlock=unlock,
            )

    def test_a_customers_install_leaves_the_deleting_to_the_restart_it_defers(self) -> None:
        """kiss-web runs tasks: its later ``--restart-only`` run is made from this tree.

        The tree stays, with the file that has that run delete it.  A tree
        that the file cannot be written to stays for the user to delete.
        """
        shutil.rmtree(self.project / ".git")  # The git of this harness answers nothing.
        stubs = Path(self.env["PATH"].split(":")[0])
        for name, body in (("uv", STUB_UV), ("cloudflared", STUB_CLOUDFLARED)):
            (stubs / name).write_text(body)
            (stubs / name).chmod(0o755)
        # The stand-in daemon writes no URL file: the run does not wait for one.
        self.env.update(KISS_TEST_PYTHON=sys.executable, KISS_WEB_START_TIMEOUT="0",
                        KISS_WEBAPP_WAIT_SECS="0")
        record = self.kiss_home / ".kiss-web.restart-pending"
        busy = {self.kiss_home / "sorcar-local.json": partial(_tasks_handler, 1, record)}
        mark = self.project / ".remove-after-restart"
        stays = (
            f"The source code in {self.project} stays until kiss-web is restarted; that restart"
            " deletes it."
        )
        left = (
            f"WARNING: the source code in {self.project} is not deleted when kiss-web is"
            " restarted. Delete it yourself then."
        )
        for writable in (True,) if is_root() else (False, True):
            self.project.chmod(0o755 if writable else 0o555)
            deferred = asyncio.run(self._install_beside(busy, "--customer"))
            out = deferred.stdout
            self.assertEqual(deferred.returncode, 0, out)
            self.assertIn("restart deferred: kiss-web restarts itself onto this build", out)
            self.assertNotIn("Deleting the source code", out)
            self.assertEqual((mark.exists(), stays in out, left in out),
                             (writable, writable, not writable), out)
            self.assertTrue((self.project / "install.sh").exists())

        # The daemon's run, as kiss.server.deferred_restart starts it: it names no kind.
        done = self._install("--restart-only", dev=False)
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertIn(">>> Deleting the source code...", done.stdout)
        self.assertIn(f"   Deleted {self.project}\n", done.stdout)
        self.assertFalse(self.project.exists())
        self.assertEqual(len(self._marks("daemon-start")), 1, done.stdout)

    def _syncs(self) -> list[str]:
        """The ``uv sync`` calls made so far, each as ``<project environment> sync <arguments>``."""
        return [call for call in self._marks("uv") if " sync " in call]

    def _is_staging(self, call: str) -> bool:
        """Whether *call* builds the checkout's project in a directory of its own in the home."""
        return re.fullmatch(
            rf"{re.escape(str(self.kiss_home))}/\.python-staging\.\w{{6}}/venv sync --directory "
            rf"{re.escape(str(self.project))} --python {re.escape(self.range)} --frozen",
            call,
        ) is not None

    def _assert_nothing_was_installed(self, out: str) -> None:
        """The run copied, built and started nothing, and its staging directory is gone."""
        self.assertNotIn("[1/5]", out)
        self.assertFalse((self.app / "pyproject.toml").exists(), out)
        self.assertTrue((self.app / "src" / "kiss" / "a.pyc").exists(), out)
        self.assertEqual(self._marks("daemon-start"), [], out)
        self.assertEqual(list(self.kiss_home.glob(".python-staging*")), [], out)

    def _assert_handed_over(self, record: Path) -> Path:
        """The update of this home is left to kiss-web; returns the script that makes it.

        The daemon's record names the script as its installer, and the
        script runs the checkout's ``install.sh`` as the daemon's own update.
        """
        script = self.kiss_home / ".kiss-web.update-pending"
        self.assertEqual(
            json.loads(record.read_text()),
            {
                "installer": str(script),
                "home": str(self.kiss_home),
                "workdir": str(self.workdir.resolve()),
            },
        )
        self.assertEqual(
            shlex.split(script.read_text().splitlines()[-1]),
            ["exec", "$BASH", str(self.project / "install.sh"), "--non-interactive",
             "--deferred-update=$PPID", "--dev"],
        )
        return script

    def test_a_running_kiss_web_gets_the_update_to_another_python_line(self) -> None:
        """Busy or idle, a daemon that finishes a deferred restart makes the update itself.

        What the runs say is read to its end: their ``tee`` writes it late.
        """
        self._app_on_an_old_python_line()
        tee = Path(self.env["PATH"].split(":")[0]) / "tee"
        tee.write_text(LATE_TEE)
        tee.chmod(0o755)
        record = self.kiss_home / ".kiss-web.restart-pending"
        endpoint = self.kiss_home / "sorcar-local.json"
        # A variable of the caller's shell does not make a run the daemon's own.
        for tasks, env in (
            (1, {}),
            (0, {"_KISS_DEFERRED_UPDATE": str(os.getpid())}),
        ):
            handed = asyncio.run(
                self._install_beside({endpoint: partial(_tasks_handler, tasks, record)}, env=env),
            )
            out = handed.stdout + handed.stderr
            self.assertEqual(handed.returncode, 0, out)
            self.assertIn("it installs the update itself once no task is in flight", out)
            self.assertIn(f"(its progress: {self.kiss_home}/update.log).", out)
            self._assert_handed_over(record)
            self._assert_nothing_was_installed(out)
            record.unlink()
        # Each run built the new environment once first, and nothing else.
        self.assertEqual([self._is_staging(call) for call in self._syncs()], [True, True])

    def test_the_daemon_of_a_brand_home_gets_the_update_of_its_app_and_makes_it(self) -> None:
        """A run counts the apps of the other brand homes it installs into and asks their daemons.

        The brand home is one its hook makes known, with no service: its
        daemon publishes its endpoint there and nowhere else.
        """
        other = self.home / ".other"
        hook = other / "post-install.d" / "brand"
        hook.parent.mkdir(parents=True)
        hook.write_text("#!/bin/bash\n")
        hook.chmod(0o755)
        self._app_on_an_old_python_line(other / "other")
        record = other / ".kiss-web.restart-pending"
        daemon = {other / "sorcar-local.json": partial(_tasks_handler, 0, record)}
        handed = asyncio.run(self._install_beside(daemon))
        out = handed.stdout + handed.stderr
        self.assertEqual(handed.returncode, 0, out)
        script = self._assert_handed_over(record)
        self._assert_nothing_was_installed(out)
        self.assertFalse((other / "other" / "pyproject.toml").exists(), out)

        # That daemon runs the record's installer, as it runs any (``--restart-only``):
        # this home's app is installed and, by a pass that is the daemon's too, the brand's.
        done = asyncio.run(self._install_beside(daemon, "--restart-only", script=script))
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 0, out)
        self.assertIn(f"Installed into brand home {other}", out)
        self.assertTrue((self.app / "pyproject.toml").exists(), out)
        self.assertTrue((other / "other" / "pyproject.toml").exists(), out)
        self.assertFalse(script.exists(), out)

    def test_an_update_that_cannot_be_left_to_the_running_kiss_web_is_refused(self) -> None:
        """A kiss-web runs and cannot take the update: nothing is touched, busy or idle."""
        self._app_on_an_old_python_line()
        record = self.kiss_home / ".kiss-web.restart-pending"
        endpoint = self.kiss_home / "sorcar-local.json"
        other = self.home / "other-home"
        other.mkdir()
        (other / ".kiss-web.update-pending").write_text("#!/bin/bash\n")
        others_update = json.dumps({
            "installer": str(other / ".kiss-web.update-pending"), "home": str(other),
            "workdir": "w",
        })
        stock = self.home / ".kiss"
        stock.mkdir()
        busy, idle = partial(_tasks_handler, 1, record), partial(_tasks_handler, 0, record)
        old_busy, old_idle = partial(_tasks_handler, 1, None), partial(_tasks_handler, 0, None)
        cases: tuple[tuple[str, dict[Path, Callable[[ServerConnection], Awaitable[None]]],
                           dict[str, str], str], ...] = (
            ("a busy daemon from before deferred restarts", {endpoint: old_busy}, {}, ""),
            ("an idle one: it names no file either", {endpoint: old_idle}, {}, ""),
            ("a run told to leave the busy daemon alone", {endpoint: busy},
             {"KISS_SKIP_LAUNCH": "1"}, ""),
            ("a run told to leave the idle daemon alone", {endpoint: idle},
             {"KISS_SKIP_LAUNCH": "1"}, ""),
            ("the daemon's one record leaves the update of another home to it",
             {endpoint: idle}, {}, others_update),
            ("two daemons, whatever file each names: the barrier of one does not hold the"
             " other's tasks back", {endpoint: idle, stock / "sorcar-local.json": idle}, {}, ""),
        )
        for case, daemons, env, recorded in cases:
            with self.subTest(case):
                record.unlink(missing_ok=True)
                if recorded:
                    record.write_text(recorded)
                refused = asyncio.run(self._install_beside(
                    daemons, env=env, strangers=[stock / "sorcar-local.json"],
                ))
                out = refused.stdout
                self.assertEqual(refused.returncode, 1, out)
                self.assertIn(
                    "is running and would not survive the move to another Python line, and this"
                    " run cannot leave the update to it. Stop kiss-web (", out,
                )
                self.assertEqual(record.read_text() if record.exists() else "", recorded, out)
                self.assertFalse((stock / ".kiss-web.restart-pending").exists(), out)
                self._assert_nothing_was_installed(out)
        # No daemon answers, and the endpoint file of one cannot be read: it may run.
        endpoint.write_text("{")
        refused = self._install()
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn(f"kiss-web endpoint file {endpoint} cannot be read", refused.stdout)
        self.assertIn("this run cannot leave the update to it. Stop kiss-web (", refused.stdout)
        self._assert_nothing_was_installed(refused.stdout)

    def test_with_no_kiss_web_running_the_run_makes_the_update_itself(self) -> None:
        """Nobody can start a task: the app is rebuilt on the new line, after a staging build.

        The run is one of a shell with a ``CDPATH``, and names the checkout
        and the state directory by relative paths, which are those of the
        directory it is run from: tar and uv are sent to other directories.
        So is a state directory under a directory ``C:``, a spelling that
        begins an absolute path on Windows only.
        """
        here = self.tmp.resolve()
        (here / "C:").symlink_to(".")
        home = self.kiss_home.relative_to(self.tmp)
        for spelling in (str(home), f"C:/{home}"):
            with self.subTest(home=spelling):
                self._app_on_an_old_python_line()
                app = here / spelling / self.app.name
                done = self._install(
                    script=self.project.relative_to(self.tmp) / "install.sh", cwd=here,
                    env={"KISS_SKIP_LAUNCH": "1", "KISS_HOME": spelling, "CDPATH": "."},
                )
                out = done.stdout
                self.assertEqual(done.returncode, 0, out)
                self.assertIn(f">>> [1/5] Copying KISS Sorcar to {app}...", out)
                self.assertIn("KISS_SKIP_LAUNCH set; not starting the kiss-web daemon.", out)
                staging, real = self._syncs()[-2:]
                self.assertRegex(
                    staging,
                    rf"^{re.escape(str(app.parent))}/\.python-staging\.\w{{6}}/venv sync "
                    rf"--directory {re.escape(str(here / 'project'))} "
                    rf"--python {re.escape(self.range)} --frozen$",
                )
                # The app's environment and Python are named to uv, not left to the shell.
                self.assertEqual(real, f"{app}/.venv sync --directory {app} --python {self.range}")
                self.assertEqual(
                    sorted(path.name for path in self.kiss_home.glob(".kiss-web.*")), [], out,
                )
        self.assertEqual(len(self._syncs()), 4)
        self.assertEqual(self._marks("daemon-start"), [])

    def test_the_checkouts_own_environment_is_built_anew_after_the_apps(self) -> None:
        """The checkout the install is run from has a ``.venv`` on an old line: uv is asked for it.

        In the checkout, from its lock file, on the range, after the app's
        (which is on a line of the range), and once: not again in the pass
        that installs into the home of another brand.  The caller's shell
        says how uv takes the lock file of a project of its own and names
        a Python for it: the checkout's build hears neither, the apps'
        builds and the brand's hook hear them as they always did.  The uv
        of the first run builds no environment: the old one is back, with
        a warning for the daemon to report, and the install is complete.
        The uv of the second run builds one, and nothing is reported.
        """
        self._app_on_an_old_python_line(self.project)
        (self.project / "uv.lock").touch()
        other = self.home / ".other"
        hook = other / "post-install.d" / "hook"
        hook.parent.mkdir(parents=True)
        hook.write_text('#!/bin/sh\necho "$UV_PYTHON $UV_LOCKED" >> "$KISS_TEST_MARK_DIR/hook"\n')
        hook.chmod(0o755)
        python = self.project / ".venv" / "bin" / "python"
        pythons = [python.read_text()]
        line = self.range[2:].split(",")[0]
        callers = {"KISS_SKIP_LAUNCH": "1", "UV_LOCKED": "1", "UV_PYTHON": "3.98"}
        for built in (False, True):
            if built:
                on_the_range = Path(self.env["PATH"].split(":")[0]) / "python-on-the-range"
                python_of_line(on_the_range, line)
                pythons.append(on_the_range.read_text())
            done = self._install(env=callers)
            self.assertEqual(done.returncode, 0, done.stdout)
            self.assertIn("=== App install complete ===", done.stdout)
            problems = (self.kiss_home / ".install-problems").read_text()
            self.assertEqual(f"{self.project} was not built anew" in problems, not built, problems)
            self.assertEqual(python.read_text(), pythons[-1])
            self.assertFalse((self.project / ".venv.replaced").exists())
        own = f"{self.project}/.venv sync --directory {self.project} --python {self.range} --frozen"
        syncs = []
        for asked in (self.range, line):  # An app keeps the line that its first build got.
            apps = [
                f"{app}/.venv sync --directory {app} --python {asked} under UV_LOCKED"
                for app in (self.app, other / "other")
            ]
            syncs += [apps[0], own, apps[1]]
        self.assertEqual(self._syncs(), syncs)
        self.assertEqual(self._marks("hook"), ["3.98 1"] * 2)

    def test_kiss_web_makes_the_update_a_run_left_to_it(self) -> None:
        """The daemon runs the record's installer: the whole install, after a staging build."""
        self._app_on_an_old_python_line()
        record = self.kiss_home / ".kiss-web.restart-pending"
        endpoint = self.kiss_home / "sorcar-local.json"
        daemon = {endpoint: partial(_tasks_handler, 0, record)}
        handed = asyncio.run(self._install_beside(daemon))
        self.assertEqual(handed.returncode, 0, handed.stdout + handed.stderr)
        script = self._assert_handed_over(record)
        record.unlink()  # The daemon takes the record before it runs its installer.
        problems = self.kiss_home / ".install-problems"
        problems.write_text("WARNING: an earlier run's problem\n")

        # The daemon was restarted since it started the run, and the new one runs a task: it
        # holds no task back for this run, which leaves the update to it as any other would.
        again = asyncio.run(self._install_beside(
            {endpoint: partial(_tasks_handler, 1, record)}, "--restart-only", script=script,
            strangers=[endpoint],
        ))
        self.assertEqual(again.returncode, 0, again.stdout)
        self._assert_handed_over(record)
        self._assert_nothing_was_installed(again.stdout)
        record.unlink()

        # Another install holds the update lock when the daemon starts its run, which waits:
        # the daemon took the record, and a run that gave up would leave nothing to make the
        # update from.  Then the staging build fails: the app is left as it was and the
        # update stays to be made.
        lock = self.home / ".kiss" / ".update.lock"
        lock.parent.mkdir(exist_ok=True)
        locked, unlock = self.tmp / "locked", self.tmp / "unlock"
        holder = subprocess.Popen(
            [sys.executable, "-c", LOCK_HOLDER, str(lock), str(locked), str(unlock)],
        )
        self.addCleanup(holder.wait, 10)
        self.addCleanup(holder.kill)
        _wait(locked.exists, "the update lock to be taken")
        (self.marks / "staging-fails").touch()
        failed = asyncio.run(self._install_beside(
            daemon, "--restart-only", script=script, unlock=unlock,
        ))
        out = failed.stdout
        self.assertIn(f"Waiting for the KISS update running as pid {holder.pid} to finish...", out)
        self.assertEqual(failed.returncode, 1, out)
        self.assertIn(
            f"the Python environment of the update could not be built; {self.app} is unchanged",
            out,
        )
        self._assert_nothing_was_installed(out)
        self.assertEqual(
            sorted(path.name for path in self.app.iterdir()), [".python-version", ".venv", "src"],
        )
        self.assertEqual((self.app / ".python-version").read_text(), "3.9\n")
        self.assertTrue(script.exists())

        # It succeeds: the whole install follows, and the daemon is started.  The variable
        # is one of the daemon's environment here, and still no daemon inherits it.
        (self.marks / "staging-fails").unlink()
        done = asyncio.run(self._install_beside(
            daemon, "--restart-only", script=script, env={"_KISS_DEFERRED_UPDATE": "1"},
        ))
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 0, out)
        self.assertIn(f">>> [1/5] Copying KISS Sorcar to {self.app}...", out)
        *stagings, real = self._syncs()
        self.assertEqual([self._is_staging(call) for call in stagings], [True] * 4, out)
        self.assertEqual(
            real, f"{self.app}/.venv sync --directory {self.app} --python {self.range}",
        )
        self.assertEqual(list(self.kiss_home.glob(".python-staging*")), [])
        self.assertFalse(script.exists())
        # The daemon is started from the new app; nobody is at a terminal.
        # Up: its endpoint, written once it listens, is newer than the run's launch.
        self.assertIn("kiss-web is up", out)
        self.assertEqual(len(self._marks("daemon-start")), 1)
        self.assertEqual(self._marks("daemon-env"), ["unset"])
        for step in ("Opening the webapp", "Waiting for the kiss-web daemon",
                     "Remote access password"):
            self.assertNotIn(step, out)
        self.assertNotIn("earlier run's problem", problems.read_text() if problems.exists() else "")

    def test_restart_only_installs_nothing_whatever_a_run_left_to_kiss_web(self) -> None:
        """``--restart-only`` only restarts, and an update left to the daemon stays on record."""
        self._app_on_an_old_python_line()
        other = self.home / "other-home"
        other.mkdir()
        for home in (other, self.kiss_home):
            (home / ".kiss-web.update-pending").write_text("#!/bin/bash\n")
        record = self.kiss_home / ".kiss-web.restart-pending"
        others_update = json.dumps({
            "installer": str(other / ".kiss-web.update-pending"), "home": str(other),
            "workdir": "w",
        })
        record.write_text(others_update)
        done = self._install("--restart-only")
        out = done.stdout + done.stderr
        self.assertEqual(done.returncode, 0, out)
        self.assertIn(f">>> Restarting kiss-web onto the app in {self.app}...", out)
        self.assertNotIn("[1/5]", out)
        self.assertEqual(self._syncs(), [], out)
        self.assertIn("kiss-web is up", out)
        self.assertEqual(len(self._marks("daemon-start")), 1, out)
        # The restarted daemon finds the update of the other home still on record.
        self.assertEqual(record.read_text(), others_update)
        self.assertTrue((self.kiss_home / ".kiss-web.update-pending").exists())
