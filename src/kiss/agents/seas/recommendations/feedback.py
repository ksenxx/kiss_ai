# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the user did with the suggestions of ``/recommendations``.

``<home>/recommendation_feedback.json`` keeps two records, the newest
entry last in each:

* ``lists``: the lists the agent stored lately, ``{"at": epoch seconds,
  "tasks": [sentence, ...]}``, each with the suggestions that were
  added to it while it was on show, ahead of its own, and with the
  rows that those pushed off its end, as many as it shows at most;
* ``clicks``: the suggestions the user clicked in the sidebar,
  ``{"at": epoch seconds, "task": sentence, "position": 3, "shown": 18}``
  (the row's place in the list on show and that list's length), one
  entry per sentence.

``save_recommendations`` records a list (:func:`record_list`),
``add_recommendations`` what joins the list on show between two runs
(:func:`extend_list`) and the daemon's ``recommendationClicked``
command a click (:func:`record_click`); the next run reads them
through the agent's ``clicked_recommendations`` tool and suggests more
of what the user picks.  The writers may be different processes (a
scheduled run, the daemon), so every change is made under an
inter-process lock.

The home is that of whoever the calling code runs for: on a machine
that serves several users a guest's record is in the guest's own store
(:func:`kiss.core.config.kiss_home`), and it is changed only while that
store is open (:func:`home_lock`).
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Iterator
from operator import itemgetter
from pathlib import Path
from typing import Any

from kiss.core import singularity, user_context
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import atomic_write_text, read_bytes_waiting_for_writer

MAX_LISTS = 12
"""Lists kept: three days of the 6-hourly runs."""

MAX_CLICKS = 100
"""Clicks kept (the newest)."""

LOCK_TIMEOUT = 10.0
"""Most seconds a writer waits for another one."""


def feedback_file() -> Path:
    """Path of the record: ``<home>/recommendation_feedback.json``."""
    return kiss_home() / "recommendation_feedback.json"


def load_feedback() -> dict[str, list[dict[str, Any]]]:
    """Return the recorded lists and clicks.

    Returns:
        ``{"lists": [...], "clicks": [...]}`` as the module docstring
        describes them, the newest entry last; both empty when nothing
        is recorded yet or the file is unreadable.
    """
    try:
        feedback = _read()
    except OSError:
        return {"lists": [], "clicks": []}
    feedback["lists"] = feedback["lists"][-MAX_LISTS:]
    return feedback


def _read() -> dict[str, list[dict[str, Any]]]:
    """The record as the file holds it: :func:`load_feedback` with the list kept in
    reserve (see :func:`_save`), for a writer to change and save.

    No file is the empty record, and so is a file that holds no record:
    there is nothing in it to add to.

    Raises:
        OSError: The file is there and cannot be read.  A writer that took
            it for the empty record saved its entry over the lists and
            clicks.
    """
    try:
        data = json.loads(read_bytes_waiting_for_writer(feedback_file()))
        return {
            "lists": [
                {"at": float(entry["at"]), "tasks": [str(task) for task in entry["tasks"]]}
                for entry in data["lists"]
            ],
            "clicks": [
                {
                    "at": float(entry["at"]),
                    "task": str(entry["task"]),
                    "position": int(entry["position"]),
                    "shown": int(entry["shown"]),
                }
                for entry in data["clicks"]
            ],
        }
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        return {"lists": [], "clicks": []}


def _save(feedback: dict[str, list[dict[str, Any]]]) -> None:
    """Write *feedback*, keeping the newest lists and clicks.

    One list more than :data:`MAX_LISTS` is kept: the list that a newly recorded
    one pushed out of what :func:`load_feedback` returns comes back when the new
    one leaves the record again (:func:`forget_list`).
    """
    kept = {
        "lists": feedback["lists"][-MAX_LISTS - 1 :],
        "clicks": feedback["clicks"][-MAX_CLICKS:],
    }
    atomic_write_text(feedback_file(), json.dumps(kept, indent=2))


@contextlib.contextmanager
def home_lock(lock_path: Path) -> Iterator[None]:
    """Hold the lock file *lock_path* of the caller's KISS home for a change made there.

    The owner's home is the machine's.  A guest's is their store, which
    is sealed while nobody uses it: an open store is held open for the
    block by the module that seals it (``multiuser.user_store``,
    :mod:`kiss.core.singularity`), and a closed one is left closed.  A
    writer that outlived the command or the task it served changes
    nothing then, and makes none of the store's folders again.  An
    installation without that module has no guest, and changes nothing
    for one.

    Args:
        lock_path: The lock file, directly in the caller's home.

    Raises:
        OSError: When the caller is a guest whose store is closed (a
            :class:`FileNotFoundError`) or cannot be held, and when
            another writer keeps the lock for :data:`LOCK_TIMEOUT`
            seconds (a :class:`TimeoutError`).
    """
    ctx = user_context.current()
    store = None if ctx is None else ctx.store
    stores = None if store is None else singularity.module("multiuser.user_store")
    kept: contextlib.AbstractContextManager[bool] = (
        contextlib.nullcontext(store is None) if stores is None else stores.keep_open(store)
    )
    with kept as is_open:
        if not is_open:
            raise FileNotFoundError(f"{store} is closed; nothing is changed in it")
        with exclusive_file_lock(lock_path, timeout=LOCK_TIMEOUT, parents=store is None):
            yield


def _lock() -> contextlib.AbstractContextManager[None]:
    """The inter-process lock every change of the record is made under."""
    return home_lock(feedback_file().with_suffix(".lock"))


def record_list(tasks: list[str]) -> float:
    """Record the suggestions *tasks* as the list the agent stores now.

    Called before the list is published, so that a list on show is
    always in the record.  The list is dated once the record is this
    writer's: the lists are dated in the order they are recorded, and a
    task the user started while this call waited for another writer is
    older than the list, which was not on show yet.

    Returns:
        The time the list is recorded with (epoch seconds).
    """
    with _lock():
        feedback = _read()
        at = time.time()
        feedback["lists"].append({"at": at, "tasks": tasks})
        _save(feedback)
    return at


def forget_list(at: float) -> None:
    """Drop the list recorded last, at *at*: it could not be published, so it was never on show.

    Left in the record, it counted as shown, and the list before it as replaced.
    The lists recorded before it are the record again, the oldest of them too:
    dropped when the new list was recorded, it was lost for a list never shown.
    """
    with _lock():
        feedback = _read()
        if feedback["lists"] and feedback["lists"][-1]["at"] == at:
            del feedback["lists"][-1]
            _save(feedback)


def extend_list(tasks: list[str], most: int) -> None:
    """Record that the suggestions *tasks* lead the list on show now, ahead of its others.

    They were put there between two runs (``add_recommendations``) and
    are no list of their own: the list recorded last takes them at its
    start, where one it holds already goes too, and keeps its date.  A
    click on one of them finds its list as a click on any other row
    does, also once the next run replaced the stored list, and
    suggestions added every few minutes push no run's list out of the
    record (:data:`MAX_LISTS`).  A record without a list gets one,
    dated now.

    The rows that the added ones push off the end of the list on show
    stay in the recorded one, behind it: a panel that has not read the
    list since still shows them, and a click on one of them finds its
    list too.

    Args:
        tasks: The suggestions, in the order they are shown in.
        most: How many suggestions the list on show holds at most: the
            recorded one keeps twice as many, from its start, so the
            rows that gave way longest ago are the ones it loses.
    """
    with _lock():
        feedback = _read()
        if not feedback["lists"]:
            feedback["lists"].append({"at": time.time(), "tasks": []})
        shown = feedback["lists"][-1]
        rest = [task for task in shown["tasks"] if task not in tasks]
        shown["tasks"] = (tasks + rest)[: 2 * most]
        _save(feedback)


def record_click(task: str, position: int, shown: int, stored: list[str], at: float) -> bool:
    """Record that the user clicked the suggestion *task*.

    The record is read back to the model, so it only takes a sentence
    that was stored: one of the list stored now or of a recorded list
    (the panel may still show the list before the latest run).  A
    sentence clicked again keeps one entry, the latest by the time of
    the click, and the clicks stay in the order they were made in: a
    click may wait for another writer behind clicks made after it.

    Args:
        task: The clicked sentence.
        position: Its place in the list the panel showed, from 1.
        shown: How many suggestions that list held.
        stored: The suggestions stored now
            (``load_recommendations()["tasks"]``).
        at: When the user clicked (epoch seconds), as the caller read it
            before this call waits for another writer: a task the user
            sends meanwhile started after the click.

    Returns:
        Whether the click was recorded.
    """
    with _lock():
        feedback = _read()
        recorded = feedback["lists"][-MAX_LISTS:]
        if task not in stored and not any(task in entry["tasks"] for entry in recorded):
            return False
        if not any(click["task"] == task and click["at"] > at for click in feedback["clicks"]):
            clicks = [click for click in feedback["clicks"] if click["task"] != task]
            clicks.append({"at": at, "task": task, "position": position, "shown": shown})
            feedback["clicks"] = sorted(clicks, key=itemgetter("at"))
            _save(feedback)
    return True
