# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The core locks a task thread takes survive the runner's Stop injection.

The runner's Stop delivers ``KeyboardInterrupt`` to a task thread with
``PyThreadState_SetAsyncExc``; CPython raises it at the next check
point of the bytecode, including the one right after a ``with lock:``'s
``__enter__`` returned (gh-74174), so a plain ``with`` on a task thread
leaks the lock.  Every ``kiss.core`` lock a task thread can take and
that outlives the task (process-wide locks, or one re-taken on the
task's own unwind path) therefore goes through
:func:`kiss.core.locked.locked_call` / :func:`kiss.core.locked.locked`.

Each path is hammered from a worker thread with hundreds of injections
in a child process (a leaked process-wide lock would wedge the rest of
the pytest session) and the lock is asserted free after.  Before the
conversion ``Base.__init__`` leaked ``Base._class_lock`` in roughly one
of ten injections, which hangs every later agent construction of the
daemon.

Not hammered: ``ModelEmbedder._client`` (building the embedding model
needs a provider key) and the Windows-only Job Object sections of
:mod:`kiss.core.processes`; both are plain ``locked_call`` wrappers of
the same shape as the paths below.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from kiss.core import browser_handoff, config, secret_redaction
from kiss.core.base import Base
from kiss.core.memoryfield.index import VectorIndex, hashed_embedding
from kiss.core.memoryfield.pages import MemoryDir
from kiss.core.models import codex_model
from kiss.core.models import openai_compatible_model as oai
from kiss.core.models.stream_abort import StreamAbortWatchdog
from kiss.core.user_config import _config_lock, save_config
from kiss.tests.lock_injection import hammer, lock_is_free


def _construct_base() -> None:
    """``Base.__init__`` takes the agent id under ``Base._class_lock``."""
    Base("audit1013-core")


def _artifact_dir() -> None:
    """``get_artifact_dir`` chooses the directory once under ``_artifact_dir_lock``.

    The choice is forgotten first so every call takes the lock, and makes
    a job directory of its own: ``run_hammer`` moves the child's project
    directory, under which they go, to a temporary one under the parent
    test's ``tmp_path``.
    """
    config._artifact_dir = None
    config.get_artifact_dir()


def _tool_effort_verdicts() -> None:
    """Record then read an adaptive ``reasoning_effort`` verdict."""
    oai._record_tool_effort_verdict(("http://audit1013", "m"), True)
    oai._record_tool_effort_verdict(("http://audit1013", "m"), False)
    assert oai._tool_effort_verdict(("http://audit1013", "m")) is False


def _codex_default_model_answers() -> None:
    """Cache a resolved ``codex/default`` answer, then a failure that must not replace it."""
    key = ("/audit1013/codex", "")
    assert codex_model._record_default_model(key, "gpt-audit1013") == "gpt-audit1013"
    assert codex_model._record_default_model(key, None) == "gpt-audit1013"


class _BrowserHandoffClaim:
    """Claim, settle and release one hand-off URL under the module condition.

    A fresh URL per call: an interrupt between the claim and its settle
    leaves a pending claim, and a second claim of the same URL would
    wait for it rather than take the lock again.
    """

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        url = f"http://audit1013.invalid/{self.calls}"
        assert browser_handoff._claim(url) is None
        tab = browser_handoff.BROWSER_TAB
        browser_handoff._settle(url, tab, 0)
        assert browser_handoff._claim(url) == tab
        browser_handoff._release(url)


def _redact_tool_output() -> None:
    """``redact_secrets`` (run on every tool result) under ``secret_redaction._reading``.

    The children's ``KISS_HOME`` holds no key store, so every call takes the lock.
    A plain ``with`` on that lock leaks it on CPython 3.14, whose ``with`` has a
    check point right after ``__enter__`` for a C lock too (3.13 has none there).
    """
    assert secret_redaction.redact_secrets("tool output") == "tool output"


def _save_default_model() -> None:
    """``save_config`` (a Settings save's write) under ``_config_lock`` and its flock."""
    save_config({"default_model": "audit1013"})


class _StreamWatchdog:
    """``beat`` then ``stop`` of a fresh watchdog: the stream loop and its ``finally``."""

    def __init__(self) -> None:
        self.locks: list[threading.RLock] = []

    def __call__(self) -> None:
        watchdog = StreamAbortWatchdog(stream=None, name="audit1013-watchdog")
        self.locks.append(watchdog._lock)
        try:
            watchdog.beat()
        finally:
            watchdog.stop()


class _QueryEmbedding:
    """``embed_query`` (cache miss then hit) under the index's query lock."""

    def __init__(self) -> None:
        root = tempfile.mkdtemp(prefix="audit1013-memory-")
        self.index = VectorIndex(MemoryDir(root), embed=hashed_embedding)
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        self.index.embed_query(f"query {self.calls}")
        self.index.embed_query(f"query {self.calls}")


def run_hammer(name: str) -> None:
    """Child-process body: hammer the path *name* and check its lock stays free."""
    if name == "base":
        hammer(_construct_base, {"Base._class_lock": Base._class_lock})
    elif name == "artifact_dir":
        # The job directories go under the project directory, not the
        # working one: with only that one moved, each run of this path left
        # about 6,000 empty ones in the checkout's ``.kiss.artifacts/jobs``.
        root = Path(tempfile.mkdtemp(prefix="audit1013-artifacts-"))
        config._PROJECT_DIR = root
        assert config.get_jobs_root().is_relative_to(root), "job directories in the checkout"
        hammer(_artifact_dir, {"_artifact_dir_lock": config._artifact_dir_lock})
    elif name == "verdict":
        lock = oai._ADAPTIVE_TOOL_EFFORT_LOCK
        hammer(_tool_effort_verdicts, {"_ADAPTIVE_TOOL_EFFORT_LOCK": lock})
    elif name == "codex_default":
        lock = codex_model._default_model_lock
        hammer(_codex_default_model_answers, {"_default_model_lock": lock}, contend=lock)
    elif name == "handoff":
        hammer(_BrowserHandoffClaim(), {"browser_handoff._lock": browser_handoff._lock})
    elif name == "config":
        hammer(_save_default_model, {"_config_lock": _config_lock})
    elif name == "secrets":
        lock = secret_redaction._reading
        hammer(_redact_tool_output, {"secret_redaction._reading": lock}, contend=lock)
    elif name == "stream":
        call = _StreamWatchdog()
        hammer(call, {})
        assert all(lock_is_free(lock) for lock in call.locks), "a watchdog lock leaked"
    else:
        query = _QueryEmbedding()
        hammer(query, {"_query_lock": query.index._query_lock})


def test_core_lock_paths(tmp_path: Path) -> None:
    """No ``kiss.core`` lock site a task thread runs leaks the lock under injection.

    The children get a ``KISS_HOME`` of their own: an injection that
    lands after ``save_config`` staged ``.config.json-<hex>`` and before
    its cleanup removed it leaves that file behind, and in the session's
    home it made every later ``load_config`` of the session on Windows
    wait 10 s for a write it took to be in flight.  Their temporary
    directories (the memory and artifact roots) are under *tmp_path*
    too, which the parent removes whatever the children did.
    """
    from kiss.tests.conftest import source_pinned_env  # not at import: the children import this

    temp = tmp_path / "tmp"
    temp.mkdir()
    env = source_pinned_env(
        KISS_HOME=str(tmp_path), TMPDIR=str(temp), TEMP=str(temp), TMP=str(temp),
    )
    for name in (
        "base", "artifact_dir", "verdict", "codex_default", "handoff", "config", "secrets",
        "stream", "query",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", f"import {__name__} as m; m.run_hammer({name!r})"],
            capture_output=True, text=True, timeout=120, check=False, env=env,
        )
        assert proc.returncode == 0, f"{name}: {proc.stderr[-3000:]}"
