# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A second ``kiss-web`` daemon in its own process, for cross-machine tests.

The persistence module keeps the database path in module globals, so
two daemons with different databases cannot share a process.
:func:`start_remote_daemon` runs this module as a subprocess with its
own ``KISS_HOME``: the child writes the ``remote_password`` into that
home's ``config.json``, seeds its ``history.db`` with the given tasks,
then serves on ``127.0.0.1:<port>`` until it is killed.  It prints one
JSON line, ``{"tasks": {"<chat_id>/<task>": "<task_id>"}, "pid": <pid>}``,
once the rows are in place.

The child binds port 0 and the OS picks the port: the parent learns it
from the endpoint file the daemon publishes once the listener is bound
(``sorcar-local.json`` under the child's home, which also carries the
child's pid).  The pid to match is the one the child printed, not
``Popen.pid``: on Windows a virtual environment's ``python.exe`` is
CPython's venv launcher, which runs the real interpreter as a child
process, so the daemon's ``os.getpid()`` differs from the pid the
parent spawned.  Choosing a free port in the parent and probing it with a
TCP connect is a race under a parallel test run: another process (a
private daemon of a sibling test binds ``127.0.0.1:0``) can take the
port first, the probe then answers from that foreign listener and the
test talks to the wrong daemon.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from kiss.agents.sorcar import local_endpoint


def _python(script: str) -> str:
    """Return the command line that runs *script* with this interpreter."""
    return shlex.join([sys.executable, "-c", script])


MARKING_REBOOT = _python(
    "import os, tempfile; "
    "home = os.environ.get('KISS_HOME') or tempfile.gettempdir(); "
    "open(os.path.join(home, 'kiss-reboot-marker'), 'a').write('rebooted\\n')"
)
"""The session's ``KISS_REBOOT_COMMAND``: a line in ``kiss-reboot-marker`` of the daemon's home.

The root ``conftest.py`` builds the same line before anything of the
package is imported; ``test_conftest_reboot_command.py`` compares the two.
"""
FAILING_REBOOT = _python(
    "import sys; sys.stderr.write('sudo: a password is required\\n'); sys.exit(1)"
)
"""A ``KISS_REBOOT_COMMAND`` that restarts nothing and fails as ``sudo -n`` without the right."""
SLEEPING_REBOOT = _python("import time; time.sleep(15)")
"""A ``KISS_REBOOT_COMMAND`` that restarts nothing and does not end while a test looks."""
HARMLESS_REBOOTS = frozenset({MARKING_REBOOT, FAILING_REBOOT, SLEEPING_REBOOT})
"""Every ``KISS_REBOOT_COMMAND`` a test daemon may start with (:func:`require_harmless_reboot`)."""

_STDERR_FILE = "daemon-stderr.log"
"""The file of a daemon's home its stderr goes to (:func:`start_remote_daemon`)."""


class RemoteDaemon:
    """Handle of a daemon started by :func:`start_remote_daemon`."""

    def __init__(self, process: subprocess.Popen[str], home: Path, port: int,
                 password: str, task_ids: dict[str, str], pid: int) -> None:
        self.process = process
        self.home = home
        self.port = port
        self.password = password
        self.task_ids = task_ids
        """``"<chat_id>/<task>"`` → the id the child gave that seeded row."""
        self.pid = pid
        """The daemon's own ``os.getpid()`` (``process.pid`` on POSIX)."""

    @property
    def url(self) -> str:
        """The daemon's ``https://127.0.0.1:<port>`` address."""
        return f"https://127.0.0.1:{self.port}"

    def stop(self) -> None:
        """Kill the child, wait for it and close its pipe."""
        _kill(self.process)


def _kill(process: subprocess.Popen[str]) -> None:
    """Kill *process*, wait for it and close the pipe its seed line came through."""
    if process.poll() is None:
        process.kill()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass
    assert process.stdout is not None
    process.stdout.close()


def require_test_home() -> Path:
    """Return the KISS home of this machine; fail unless it is a test's own.

    The session ``conftest.py`` of ``src/kiss/tests`` points ``KISS_HOME``
    at a temporary home.  A test file run from anywhere else does not
    load it, and what such a test does to "this machine" (emptying its
    list of machines, linking it to a test daemon) would then happen to
    the home of whoever runs it.

    Returns:
        The home (where ``machines.json`` and the pins are kept), a
        directory under the temp directory.

    Raises:
        AssertionError: When the home is not under the temp directory.
    """
    from kiss.core.config import machine_home

    home = Path(machine_home()).resolve()
    assert Path(tempfile.gettempdir()).resolve() in home.parents, (
        f"{home} is not a test home: run this from src/kiss/tests, or set KISS_HOME "
        "to a directory under the temp directory"
    )
    return home


def require_harmless_reboot(env: Mapping[str, str]) -> None:
    """Fail unless a daemon started with *env* would run a command known to restart nothing.

    Asked to reboot (the Machines pane's button), a daemon runs the
    command of ``KISS_REBOOT_COMMAND``, and the platform's own when the
    variable is missing or blank
    (:func:`kiss.server.machine_reboot.reboot_commands`): a test daemon
    that ran that one would restart the machine the suite runs on.
    Only the complete commands of :data:`HARMLESS_REBOOTS` are let
    through: the session's (the root ``conftest.py`` names it, the
    child inherits it) and the two a test of a reboot that fails or
    hangs hands over.  Any other value is refused whatever it runs,
    another script of this interpreter included, which could ask for
    a restart as well as any program.  The check compares the value
    and starts nothing.

    Args:
        env: The environment the daemon would be started with.

    Raises:
        AssertionError: When the value is none of those commands.
            Raised, not asserted: ``python -O`` must not take the
            check away.
    """
    command = env.get("KISS_REBOOT_COMMAND", "")
    if command not in HARMLESS_REBOOTS:
        raise AssertionError(
            f"KISS_REBOOT_COMMAND is {command!r}, none of the commands known to restart "
            "nothing (HARMLESS_REBOOTS): asked to reboot, the daemon could restart this machine"
        )


def start_remote_daemon(
    home: Path, *, password: str = "", seed: list[dict[str, Any]] | None = None,
    certfile: Path | None = None, keyfile: Path | None = None, timeout: float = 60.0,
    config: dict[str, Any] | None = None, port: int = 0, host: str = "127.0.0.1",
    env: dict[str, str] | None = None, scheduler: bool = True,
) -> RemoteDaemon:
    """Start a daemon under *home* on an OS-picked port and wait until it is bound.

    Args:
        home: The child's ``KISS_HOME`` (created when missing).
        env: Environment variables set for the child on top of this
            process's (a ``HOME`` of its own, so its start-up scan of the
            home directory for the ``@`` picker does not walk the
            developer's).
        password: Its remote password (stored hashed); empty means loopback-only.
        seed: Rows for its ``task_history``: dicts with ``chat_id``,
            ``task`` and optionally ``task_id`` (forced), ``timestamp``
            (forced), ``result``, ``suggested`` (the task's
            ``finish(suggested_next_task=...)``), ``end_ts`` (when it
            ended, in milliseconds), ``pinned`` and ``chat_pinned``
            (true: the task, its chat, is pinned in the CHATS panel)
            and ``running`` (true: the daemon holds the task as
            running until it is stopped; ``"later"``: from the moment
            the test makes the file ``run-<task id>`` in *home*, which
            the daemon answers with ``run-<task id>.done``).
        certfile: Serve this certificate instead of a generated local CA.
        keyfile: The key of *certfile*.
        timeout: Seconds to wait for the child to publish its endpoint.
        config: More ``config.json`` keys of the child (a model
            endpoint for a daemon that runs tasks).
        port: Bind this port instead of an OS-picked one (to restart a
            daemon where an earlier one listened).
        host: The address to bind (``0.0.0.0`` makes the daemon
            reachable at the host's LAN address, as a non-loopback peer).
        scheduler: Whether the child runs the cron scheduler, as an
            installed daemon does: it seeds the default jobs of every
            installation, which start a run of their own on the hour
            (``cron_agent.DEFAULT_JOBS``).  ``False`` for a test that
            counts what its daemon ran.

    Returns:
        The running daemon's handle.

    Raises:
        RuntimeError: When the child exits or never publishes its endpoint.
        AssertionError: When this process itself does not run on a test
            home (:func:`require_test_home`): the tests that start a
            second daemon link this machine to it.  Or when the child,
            asked to reboot, would run anything but a command known to
            restart nothing (:func:`require_harmless_reboot`): the root
            ``conftest.py`` names one, which the child inherits.
            Nothing is made or started then.
    """
    require_test_home()
    child_env = dict(os.environ, **(env or {}), KISS_HOME=str(home))
    require_harmless_reboot(child_env)
    home.mkdir(parents=True, exist_ok=True)
    endpoint_file = home / local_endpoint.LOCAL_ENDPOINT_FILE
    # The child runs in *home*: a ``PYTHONPATH`` naming the checkout
    # under test relative to the test's cwd (``src``) is resolved for
    # it, or the child would import the venv's installed copy instead
    # (or nothing, when that install points elsewhere).
    child_env["PYTHONPATH"] = os.pathsep.join(
        os.path.abspath(p) for p in child_env.get("PYTHONPATH", "").split(os.pathsep) if p
    )
    # The seed goes through a file: a row with a multi-megabyte task
    # text does not fit on the command line.
    seed_file = home / "seed.json"
    seed_file.write_text(json.dumps(seed or []), encoding="utf-8")
    cmd = [
        sys.executable, "-m", "kiss.tests.remote_daemon",
        "--password", password, "--seed-file", str(seed_file),
        "--config", json.dumps(config or {}), "--port", str(port), "--host", host,
    ]
    if certfile is not None and keyfile is not None:
        cmd += ["--certfile", str(certfile), "--keyfile", str(keyfile)]
    if not scheduler:
        cmd.append("--no-scheduler")
    # The child's stderr is kept in its home: a child that dies names the reason there.
    with (home / _STDERR_FILE).open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            cmd, env=child_env, cwd=str(home), stdout=subprocess.PIPE, stderr=stderr, text=True,
        )
    assert process.stdout is not None
    try:
        line = process.stdout.readline()
        if not line:
            # Its stdout ended, so the child is exiting.  The exit code is all there is to
            # tell why when it wrote nothing to stderr (a child the OS could not start).
            code = process.wait(timeout=20)
            raise RuntimeError(
                f"remote daemon exited with {code} before seeding{_stderr_tail(home)}"
            )
        seeded = json.loads(line)
        task_ids, pid = seeded["tasks"], seeded["pid"]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"remote daemon exited with {process.returncode}{_stderr_tail(home)}"
                )
            # A stale file from an earlier daemon of the same home names
            # another pid: wait for this child's record.
            endpoint = local_endpoint.read_endpoint(endpoint_file)
            if endpoint is not None and endpoint.pid == pid:
                bound = urlsplit(endpoint.url).port
                assert bound is not None, endpoint.url
                return RemoteDaemon(process, home, bound, password, task_ids, pid)
            time.sleep(0.1)
        raise RuntimeError(f"remote daemon did not publish {endpoint_file} within {timeout}s")
    except BaseException:
        # The caller gets no handle to stop: a child that did not start,
        # or whose start was interrupted, ends here.
        _kill(process)
        raise


def _stderr_tail(home: Path) -> str:
    """Return the last lines the daemon of *home* wrote to stderr, as the end of an error."""
    lines = (home / _STDERR_FILE).read_text(encoding="utf-8", errors="replace").splitlines()
    return "; its stderr ended:\n" + "\n".join(lines[-20:])


def _run_until_stopped(state: Any, stop: threading.Event) -> None:
    """The worker of a seeded running task: the task runs until a ``stop`` ends it."""
    stop.wait()
    state.is_task_active = False


def _hold_running(task_id: str, chat_id: str) -> None:
    """Register what a run registers: its state, a thread parked until a stop as its worker."""
    from kiss.server import agent_state

    stop = threading.Event()
    state = agent_state.AgentState(
        task_id, tab_id="seeded-" + task_id, chat_id=chat_id, server_owned=True,
        stop_event=stop, is_task_active=True,
    )
    state.task_thread = threading.Thread(
        target=_run_until_stopped, args=(state, stop), daemon=True,
    )
    state.task_thread.start()
    agent_state.register(state)


def _hold_running_when_told(home: Path, task_id: str, chat_id: str) -> None:
    """Hold a seeded task as running from the moment a test makes ``run-<task_id>`` in *home*.

    Until then its row is a task that is over with no end on record,
    which is what a daemon's history says of a task that starts while
    it is read.  ``run-<task_id>.done`` tells the test the task runs.
    """
    told = home / f"run-{task_id}"
    while not told.exists():
        time.sleep(0.02)
    _hold_running(task_id, chat_id)
    told.with_suffix(".done").touch()


def _watch_database_redirect(home: Path, original: Path) -> None:
    """Apply a test-requested database path and publish an acknowledgement."""
    from kiss.agents.sorcar import persistence as th

    control = home / "history-db-redirect"
    status = home / "history-db-redirect.status"
    current: Path | None = None
    while True:
        try:
            requested = control.read_text().strip() if control.exists() else ""
        except OSError:
            requested = ""
        desired = Path(requested) if requested else original
        if desired != current:
            th._DB_PATH = desired
            try:
                status.write_text(str(desired))
            except OSError:
                pass
            current = desired
        time.sleep(0.05)


def main() -> None:
    """Child entry point: write the config, seed the database, serve on ``--port`` (0: any)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--password", default="")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--seed-file", default=None)
    parser.add_argument("--config", default="{}")
    parser.add_argument("--certfile", default=None)
    parser.add_argument("--keyfile", default=None)
    parser.add_argument("--no-scheduler", action="store_true")
    args = parser.parse_args()

    from kiss.agents.sorcar import persistence as th
    from kiss.core.config import kiss_home
    from kiss.core.user_config import save_config
    from kiss.server.web_server import server_class

    home = kiss_home()
    save_config({"remote_password": args.password, **json.loads(args.config)})
    task_ids: dict[str, str] = {}
    seed = json.loads(Path(args.seed_file).read_text(encoding="utf-8")) if args.seed_file else []
    for row in seed:
        task_id, chat_id = th._add_task(row["task"], chat_id=row.get("chat_id", ""))
        if row.get("task_id"):
            db = th._get_db()
            db.execute("UPDATE task_history SET id = ? WHERE id = ?", (row["task_id"], task_id))
            db.commit()
            task_id = row["task_id"]
        if row.get("timestamp") is not None:
            db = th._get_db()
            db.execute(
                "UPDATE task_history SET timestamp = ? WHERE id = ?",
                (float(row["timestamp"]), task_id),
            )
            db.commit()
        if row.get("result"):
            th._save_task_result(row["result"], task_id=task_id)
        if row.get("suggested"):
            th._append_chat_event(
                {"type": "followup_suggestion", "text": row["suggested"]}, task_id=task_id,
            )
            th._flush_chat_events(task_id)
        if row.get("end_ts"):
            th._save_task_extra({"endTs": row["end_ts"]}, task_id=task_id)
        if row.get("pinned"):
            th._set_task_pinned(task_id, True)
        if row.get("chat_pinned"):
            th._set_chat_pinned(chat_id, True)
        if row.get("running") == "later":
            threading.Thread(
                target=_hold_running_when_told, args=(home, task_id, chat_id), daemon=True,
            ).start()
        elif row.get("running"):
            _hold_running(task_id, chat_id)
        task_ids[f"{chat_id}/{row['task']}"] = task_id
    th._close_thread_db()
    threading.Thread(
        target=_watch_database_redirect, args=(home, Path(th._DB_PATH)), daemon=True,
    ).start()
    print(json.dumps({"tasks": task_ids, "pid": os.getpid()}), flush=True)
    # The daemon of this installation, as ``kiss-web`` builds it: the
    # one that serves several users where the private features are
    # installed, the one-user daemon elsewhere (and under
    # ``KISS_SINGULARITY=0``).
    server = server_class()(
        host=args.host, port=args.port, certfile=args.certfile, keyfile=args.keyfile,
        url_file=home / "remote-url.json",
        local_endpoint_file=home / local_endpoint.LOCAL_ENDPOINT_FILE,
        scheduler=not args.no_scheduler,
    )
    server.start()


if __name__ == "__main__":
    main()
