# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: N812, E501
"""End-to-end reproducing tests for Phase-5 ROUND 4 review bugs.

Each test reproduces a CRITICAL or HIGH finding from
``tmp/review_*_r4.md`` against the post-round-4-fix code.  The tests
assert the FIXED behavior; running them on the pre-fix source raises
``AssertionError`` (or the underlying bug itself).
"""

from __future__ import annotations

import sys
import threading
from functools import partial
from pathlib import Path

import pytest

from kiss.agents.sorcar import persistence
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.tests.conftest import wait_for


def test_add_task_accepts_flat_parent_task_id_shape(temp_db: Path) -> None:  # noqa: ARG001
    parent_id, _ = persistence._add_task("parent")
    sub_id, _ = persistence._add_task(
        "sub", extra={"parent_task_id": parent_id},
    )
    db = persistence._get_db()
    row = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (sub_id,),
    ).fetchone()
    assert row["parent_task_id"] == parent_id


def test_add_task_accepts_subagent_string_shorthand(temp_db: Path) -> None:  # noqa: ARG001
    parent_id, _ = persistence._add_task("parent")
    sub_id, _ = persistence._add_task(
        "sub", extra={"subagent": parent_id},
    )
    db = persistence._get_db()
    row = db.execute(
        "SELECT parent_task_id FROM task_history WHERE id = ?",
        (sub_id,),
    ).fetchone()
    assert row["parent_task_id"] == parent_id


def test_add_task_rejects_collision_of_parent_task_id_and_subagent(temp_db: Path) -> None:  # noqa: ARG001
    parent_id, _ = persistence._add_task("parent")
    with pytest.raises(ValueError, match=r"both 'parent_task_id' and 'subagent'"):
        persistence._add_task(
            "sub",
            extra={
                "parent_task_id": parent_id,
                "subagent": {"parent_task_id": parent_id},
            },
        )


def test_resolve_task_id_rejects_an_int_task_id(temp_db: Path) -> None:  # noqa: ARG001
    persistence._add_task("alpha")
    persistence._add_task("beta")
    db = persistence._get_db()
    resolved = persistence._resolve_task_id(db, 42)  # type: ignore[arg-type]
    assert resolved is None


def test_resolve_task_id_returns_real_id_on_valid_match(temp_db: Path) -> None:  # noqa: ARG001
    real_id, _ = persistence._add_task("delta")
    db = persistence._get_db()
    resolved = persistence._resolve_task_id(db, real_id)
    assert resolved == real_id


def _hold_lock(agent: ChatSorcarAgent, held: threading.Event, release: threading.Event) -> None:
    """Hold *agent*'s task-id lock until *release* is set (at most 30 s)."""
    with agent._task_id_lock:
        held.set()
        release.wait(30)


def _read_last_task_id(agent: ChatSorcarAgent, out: list[str]) -> None:
    """Append *agent*'s ``last_task_id`` to *out*."""
    out.append(agent.last_task_id)


def _waits_on(thread: threading.Thread, lock: object) -> bool:
    """Return whether *thread* is inside ``locked_call`` acquiring *lock*."""
    frame = sys._current_frames().get(thread.ident or 0)
    return (
        frame is not None
        and frame.f_code.co_name == "locked_call"
        and frame.f_locals.get("lock") is lock
    )


def test_chat_sorcar_agent_has_per_instance_task_id_lock() -> None:
    """One agent's held task-id lock blocks only that agent's ``last_task_id`` readers."""
    first, second = ChatSorcarAgent(name="a"), ChatSorcarAgent(name="b")
    with first._task_id_lock:
        assert first.last_task_id == ""  # re-entrant for the holding thread
    held, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=_hold_lock, args=(first, held, release), daemon=True)
    holder.start()
    reads: list[str] = []
    try:
        assert held.wait(10)
        other = threading.Thread(target=_read_last_task_id, args=(second, reads), daemon=True)
        other.start()
        other.join(10)
        assert reads == [""], "the second agent's reader waited on the first agent's lock"
        blocked = threading.Thread(target=_read_last_task_id, args=(first, reads), daemon=True)
        blocked.start()
        assert wait_for(partial(_waits_on, blocked, first._task_id_lock), 10), (
            "the first agent's reader never waited on its held lock"
        )
        assert reads == [""], "the first agent's reader ignored its held lock"
    finally:
        release.set()
        holder.join(10)
    blocked.join(10)
    assert reads == ["", ""]
