# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Root pytest configuration.

Coverage is *no longer* on by default: ``pyproject.toml``'s ``addopts`` was
dropping ~5x-20x of runtime on the full suite because branch-coverage tracing
(``--cov=src/kiss --cov-branch`` with ``parallel=true`` +
``concurrency=["greenlet","thread"]``) instruments every executed line. To
speed the default ``uv run pytest`` invocation we removed those flags from
``addopts``; users who want a coverage report opt in explicitly with, e.g.::

    uv run pytest --cov=src/kiss --cov-branch

The ``pytest-cov`` plugin is still loaded. This module registers inert
fallback ``--cov``/``--cov-branch`` options *only when the pytest-cov plugin
is not loaded* (i.e., under ``-p no:cov``). They simply absorb any leftover
flags and do nothing, so pytest still parses cleanly if someone re-adds the
coverage flags to a local ``addopts`` while also passing ``-p no:cov``.

This module also raises ``RLIMIT_NOFILE`` (the per-process file-descriptor
soft limit) to at least ``_MIN_NOFILE_SOFT`` at import time. macOS ships with a
very low default soft limit (256) which is exhausted by the test suite's many
concurrent UDS sockets and subprocesses, surfacing as
``OSError: [Errno 24] Too many open files`` deep inside asyncio
``socket.accept()`` calls. Bumping the limit here means every pytest
invocation — CI, local, parallel splits, IDE — gets the higher cap without
relying on anyone remembering to run ``ulimit -n 4096`` in their shell.

A session that inherits ``SIGINT`` ignored gets Python's handler back, and
every run begins with the interpreter it runs on (:func:`pytest_sessionstart`).
"""

import os
import platform
import shlex
import signal
import sys
import threading

import pytest

# Terminate the subprocesses a test, a shared fixture or the session
# leaves running (see kiss/tests/subprocess_reaper.py), and start
# pytest's log capture while no thread can create a logger (see
# kiss/tests/log_capture_lock.py).  Registered from the root conftest
# because ``pytest_plugins`` is only honoured here.
pytest_plugins = ["kiss.tests.subprocess_reaper", "kiss.tests.log_capture_lock"]

# Pre-run task classification (kiss.agents.sorcar.task_classifier) must
# not run during the test suite: it would issue an extra real-LLM call
# before every Sorcar run and could flip worktree/system-prompt behavior
# that tests assert on.  Set unconditionally — an inherited shell/CI
# value like "0" or "" must not defeat the gate.  The classifier's own
# tests re-enable it explicitly.
os.environ["KISS_DISABLE_TASK_CLASSIFIER"] = "1"

# The Machines pane restarts the operating system of a machine
# (kiss.server.machine_reboot).  No test may ever do that to the machine
# the suite runs on: a daemon runs this command in place of the
# platform's, in this process and in every daemon a test starts, which
# inherits the variable.  The command appends a line to
# ``kiss-reboot-marker`` in the KISS home of the daemon that ran it (the
# temp directory when it has none), which the tests of the reboot look
# for.  Set unconditionally, like the gate above: an inherited empty value
# would bring the platform's command back, and an inherited command may
# be a real one.  A test of a reboot that fails names one of the other
# commands the harness knows to restart nothing
# (kiss.tests.remote_daemon.HARMLESS_REBOOTS, which has this line too:
# a daemon is started with no other).
_REBOOT_MARKER_SCRIPT = (
    "import os, tempfile\n"
    "home = os.environ.get('KISS_HOME') or tempfile.gettempdir()\n"
    "with open(os.path.join(home, 'kiss-reboot-marker'), 'a', encoding='utf-8') as f:\n"
    "    f.write('rebooted\\n')\n"
)
os.environ["KISS_REBOOT_COMMAND"] = shlex.join([sys.executable, "-c", _REBOOT_MARKER_SCRIPT])

# No task of this session has entered a channel workspace yet
# (kiss.agents.sorcar.channel_workspace).  A session started from a
# shell that carries the variable, as every command of a daemon older
# than 2026-12-13 does while one of its channel tasks runs, would find
# one held that is never left, and the tests of the hold would fail.
os.environ.pop("KISS_CHANNEL_WORKSPACE", None)

# A Ctrl-C interrupts this session and the programs its tests start.  A
# session started as a background job of a shell without job control
# (``pytest ... &`` in a script, a CI step) inherits the signal ignored,
# and Python leaves an ignored one alone: the tests of an interrupt (five
# in the full run of 2026-12-13) then wait for a ``KeyboardInterrupt``
# that is never raised, here or in a program they start, which inherits
# what this process has.  With Python's handler put back, such a program
# starts with the signal's default.  (Only the main thread may set one.)
if (
    signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    and threading.current_thread() is threading.main_thread()
):
    signal.signal(signal.SIGINT, signal.default_int_handler)

# Target soft limit for RLIMIT_NOFILE. 4096 comfortably covers the full test
# suite (~4200 tests with sockets, subprocesses, tempfiles) while staying well
# below typical hard limits on Linux/macOS CI runners.
_MIN_NOFILE_SOFT = 4096


def _raise_nofile_soft_limit() -> None:
    """Raise the process's ``RLIMIT_NOFILE`` soft limit to at least ``_MIN_NOFILE_SOFT``.

    The new soft limit is ``min(_MIN_NOFILE_SOFT, hard_limit)``: an
    unprivileged process cannot raise its hard cap.

    Returns:
        None. Best-effort: silently skipped on platforms that lack the
        ``resource`` module (e.g. Windows) and on the rare case where
        ``setrlimit`` rejects the call.
    """
    if sys.platform == "win32":
        return
    import resource  # POSIX-only; imported lazily so Windows imports stay clean.

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    new_soft = _MIN_NOFILE_SOFT if hard == resource.RLIM_INFINITY else min(_MIN_NOFILE_SOFT, hard)
    if new_soft <= soft:
        return
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
    except (ValueError, OSError):
        # Some sandboxed environments cap setrlimit; nothing we can do, and
        # failing to raise the limit must not abort the test session.
        return
    print(f"[conftest] Raised RLIMIT_NOFILE soft limit: {soft} -> {new_soft}")


_raise_nofile_soft_limit()


def pytest_addoption(parser: pytest.Parser, pluginmanager: pytest.PytestPluginManager) -> None:
    """Register inert ``--cov`` fallbacks when pytest-cov is disabled.

    Args:
        parser: The pytest command-line option parser to add options to.
        pluginmanager: The pytest plugin manager, used to detect whether the
            ``pytest-cov`` plugin is loaded.

    Returns:
        None. Fallback options are added to *parser* in place only when the
        ``pytest-cov`` plugin is absent (e.g. under ``-p no:cov``).
    """
    if pluginmanager.hasplugin("pytest_cov") or pluginmanager.hasplugin("pytest_cov.plugin"):
        # pytest-cov is active and already owns --cov/--cov-branch: loaded by
        # its entry point it is named "pytest_cov", by ``-p pytest_cov.plugin``
        # (with plugin autoloading off) after its module.
        return
    group = parser.getgroup("cov", "coverage reporting (disabled)")
    group.addoption(
        "--cov",
        action="append",
        nargs="?",
        const=True,
        default=[],
        dest="_cov_disabled",
        help="No-op fallback used when pytest-cov is disabled via -p no:cov.",
    )
    group.addoption(
        "--cov-branch",
        action="store_true",
        default=False,
        dest="_cov_branch_disabled",
        help="No-op fallback used when pytest-cov is disabled via -p no:cov.",
    )


@pytest.hookimpl(tryfirst=True)
def pytest_sessionstart(session: pytest.Session) -> None:
    """Print the interpreter as the first line of the run, also under ``-q``.

    On 2026-11-11 a full run and 43 helpers ran the suite on a stray
    environment's Python 3.14.7 while the fixers ran on the project's
    3.13.5, and no output showed it: ``-q``, which the split commands
    use, drops pytest's own header.  With the line on top of every run,
    two results from two Pythons can be told apart by reading them.

    Args:
        session: The session that starts; its terminal reporter writes
            the line (a process without one, an xdist worker, prints
            nothing).
    """
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(f"interpreter: {sys.executable} (Python {platform.python_version()})")
