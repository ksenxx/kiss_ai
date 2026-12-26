# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""A Stop during the git commit still closes the sticky commit toast.

``auto_commit_changes`` shows a sticky "Generating commit message" toast
(``notify_fn("generating", "")``) and must always follow it with a
terminal ``committed`` or ``failed`` update.  The runner's Stop is a
``KeyboardInterrupt`` raised asynchronously in the task thread
(``PyThreadState_SetAsyncExc``); here it is delivered while the
repository's pre-commit hook runs, so it surfaces from ``git commit``
after the commit message was generated.
"""

from __future__ import annotations

import functools
import shlex
from pathlib import Path

from kiss.agents.sorcar.sorcar_agent import auto_commit_changes
from kiss.core.tool_interrupt import inject_async_exception
from kiss.tests.agents.sorcar.conftest import make_repo
from kiss.tests.agents.sorcar.stop_target import StopTarget
from kiss.tests.conftest import posix_only, wait_for

# The hook says it runs, then waits for the test's release (60 s at most), so the commit
# is still running when the Stop is injected however late the test sees the marker.
_HOOK = """#!/bin/sh
touch {marker}
i=0
while [ ! -e {release} ] && [ $i -lt 1200 ]; do sleep 0.05; i=$((i + 1)); done
[ -e {release} ] || touch {expired}
"""


def _expired(tmp_path: Path) -> Path:
    """The file the hook creates when it ends on its 60 s cap instead of the release."""
    return tmp_path / "hook-expired"


def _repo_with_held_hook(tmp_path: Path, marker: Path, release: Path) -> Path:
    """A repo with one commit, an uncommitted file and a pre-commit hook held until *release*."""
    repo = make_repo(tmp_path / "repo")
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text(_HOOK.format(marker=shlex.quote(str(marker)),
                                 release=shlex.quote(str(release)),
                                 expired=shlex.quote(str(_expired(tmp_path)))))
    hook.chmod(0o755)
    (repo / "work.txt").write_text("agent work\n")
    return repo


def _fixed_message(commit_dir: Path, user_prompt: str | None, task_result: str | None) -> str:
    """The commit message (the model call has already returned)."""
    return "test: agent work"


def _record(stages: list[str], stage: str, subject: str) -> None:
    """``notify_fn`` that records the toast stages."""
    stages.append(stage)


@posix_only("the pre-commit hook is a POSIX shell script")
def test_stop_during_commit_hook_closes_the_generating_toast(tmp_path: Path) -> None:
    marker = tmp_path / "hook-started"
    release = tmp_path / "hook-released"
    repo = _repo_with_held_hook(tmp_path, marker, release)
    stages: list[str] = []
    worker = StopTarget(functools.partial(
        auto_commit_changes, repo, None, _fixed_message,
        notify_fn=functools.partial(_record, stages),
    ))
    worker.start()
    try:
        assert wait_for(marker.exists), "the pre-commit hook never ran"
        # Made only while the worker still runs the auto-commit: 0 once that has ended.
        stop = functools.partial(inject_async_exception, exc_type=KeyboardInterrupt)
        assert worker.deliver(stop) == 1
    finally:
        release.touch()
        worker.join(timeout=30)
    assert not worker.is_alive()
    assert not _expired(tmp_path).exists(), "the hook ended on its 60 s cap, not on release"
    assert isinstance(worker.raised, KeyboardInterrupt), (worker.result, worker.raised)
    assert stages == ["generating", "failed"]
