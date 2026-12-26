# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Stand-in CLI sources shared by the ``_CLIProcess`` tests: grandchildren that end when told.

A test never signals a grandchild by its recorded pid: once that
process has exited the number may already belong to a stranger.  Every
grandchild here publishes its own pid atomically (once it is ready:
its signal disposition is set), ends as soon as the test creates its
release marker, and has a finite lifetime of its own (a POSIX
``alarm`` ends it even when it is blocked in a write).  The test
releases it in a ``finally`` and awaits its end with :func:`running`,
which does not mistake an unreaped zombie for a live process.
"""

from __future__ import annotations

import json
import textwrap
import threading
from functools import partial
from pathlib import Path

from kiss.core import processes
from kiss.tests.conftest import wait_for

# Well past the 64 KiB pipe buffer, so an unread prompt blocks a naive writer.
BIG_PROMPT = "x" * (300 * 1024)
# The longest a grandchild lives when the test never releases it.
GRANDCHILD_LIFETIME = 120

# ``Popen`` options of a grandchild that inherits the prompt pipe but not
# stdout/stderr, so the adapter sees EOF on both.  It starts its own
# session so the supervisor's group kill does not reach it (on POSIX;
# Windows ignores start_new_session and the grandchild dies with the Job
# Object): only cancellation can free the prompt writer while it lives.
HOLDS_STDIN = "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True"

# A complete Claude ``stream-json`` reply of ``DONE``.
CLAUDE_DONE_REPLY = textwrap.dedent(f"""
    print({
    json.dumps(
        {
            "type": "assistant",
            "message": {"id": "m1", "content": [{"type": "text", "text": "DONE"}]},
        }
    )!r
}, flush=True)
    print({
    json.dumps(
        {"type": "result", "result": "DONE", "usage": {"input_tokens": 10, "output_tokens": 5}}
    )!r
}, flush=True)
""")


def running(pid: int) -> bool:
    """Whether *pid* still runs: it exists and, where ``/proc`` tells, is no zombie.

    A zombie may be reaped between the two probes: the read then fails
    for a process that is gone, so the first probe decides again.  One
    being reaped shows as ``X`` for a moment.
    """
    if not processes.pid_alive(pid):
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:  # reaped since the probe above, or no ``/proc`` (macOS, Windows)
        return processes.pid_alive(pid)
    return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")


def ended(pid: int) -> bool:
    """Whether *pid* no longer runs (gone, or a zombie): the negation of :func:`running`."""
    return not running(pid)


def release_marker(pid_file: Path) -> Path:
    """The file whose creation ends the grandchild that publishes itself in *pid_file*."""
    return pid_file.with_name(pid_file.name + ".release")


def grandchild_source(pid_file: Path, ignores_term: bool = False, body: str = "") -> str:
    """Python source of a grandchild that publishes its pid, runs *body*, then awaits release.

    Args:
        pid_file: Where the grandchild publishes its pid (atomically,
            after its SIGTERM disposition is set).
        ignores_term: Whether the grandchild ignores SIGTERM.
        body: Source run after the publication; a loop in it should
            end once ``released()`` is true.
    """
    part = f"{pid_file}.part"
    release = str(release_marker(pid_file))
    return (
        textwrap.dedent(f"""
        import os, signal, time
        if hasattr(signal, "alarm"):
            signal.alarm({GRANDCHILD_LIFETIME})
        if {ignores_term!r}:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with open({part!r}, "w") as f:
            f.write(str(os.getpid()))
        os.replace({part!r}, {str(pid_file)!r})
        end = time.monotonic() + {GRANDCHILD_LIFETIME}

        def released():
            return os.path.exists({release!r}) or time.monotonic() > end
    """)
        + textwrap.dedent(body)
        + textwrap.dedent("""
        while not released():
            time.sleep(0.05)
    """)
    )


def spawn_grandchild(
    pid_file: Path, popen_options: str, ignores_term: bool = False, body: str = ""
) -> str:
    """Stand-in source that starts a :func:`grandchild_source` and waits for its pid.

    Args:
        pid_file: Where the grandchild publishes its pid.
        popen_options: The ``Popen`` keyword arguments, as source
            (``"stdin=subprocess.DEVNULL, start_new_session=True"``).
        ignores_term: Whether the grandchild ignores SIGTERM.
        body: The grandchild's work after its publication.
    """
    code = grandchild_source(pid_file, ignores_term, body)
    return textwrap.dedent(f"""
        import os, subprocess, sys, time
        subprocess.Popen([sys.executable, "-c", {code!r}], {popen_options})
        published_by = time.monotonic() + 60
        while not os.path.exists({str(pid_file)!r}) and time.monotonic() < published_by:
            time.sleep(0.01)
    """)


def claude_grandchild_holds_stdin(pid_file: Path) -> str:
    """Claude stand-in: leave a grandchild holding the prompt pipe, reply ``DONE``, exit."""
    return spawn_grandchild(pid_file, HOLDS_STDIN) + CLAUDE_DONE_REPLY


def release_grandchild(pid_file: Path, timeout: float = 30.0) -> None:
    """End the grandchild of *pid_file*, await its end, and clear both markers for a next launch.

    A grandchild that never published leaves the release marker in
    place, so it still ends as soon as it starts.

    Raises:
        AssertionError: The grandchild was still running after *timeout* seconds.
    """
    release = release_marker(pid_file)
    release.touch()
    if not pid_file.exists():
        return
    pid = int(pid_file.read_text())
    assert wait_for(partial(ended, pid), timeout), f"grandchild {pid} outlived its release"
    pid_file.unlink()
    release.unlink()


def writer_threads() -> list[threading.Thread]:
    """Every live ``cli-stdin-write`` thread in this process."""
    return [t for t in threading.enumerate() if t.name == "cli-stdin-write"]
