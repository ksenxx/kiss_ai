# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end: a machine link's answer is the frame answering its own request.

A real remote daemon (:mod:`kiss.tests.remote_daemon`) registered as
machine ``box``, and the real links to it (:func:`machines.link_for`).
Another client of the daemon adds custom models without pause, each
add pushed to every connection (the link's included) as an unstamped
``myModelsData``; meanwhile the link saves models of its own, and
every answer carries the model it just saved.

Before the fix the link took the first ``myModelsData`` after its
request: a list pushed for the other client's edit while the request
was on its way (in flight, beyond the reach of the link's drain of the
frames already received) passed for the answer, and the real answer,
arriving later, for the next request's.
``test_remote_machine_settings.py::test_broadcasts_queued_on_the_link_
do_not_answer_a_later_request`` failed that way under load.  Now the
daemon echoes the request's ``generation`` on the frame answering it,
and on that frame only: the list a save pushes to every client is
unstamped, the requester gets besides a copy echoing its generation
(a first version stamped the pushed list itself, which another link,
counting from 0 like every link, could be waiting for).  The link
takes no other frame of that type, when the daemon said it echoes
(``echoesGeneration`` in its ``auth_ok``); an older daemon's first
frame of the type is read as the answer, as before.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from websockets.sync.client import connect as ws_connect

from kiss.agents.sorcar import machines as mach
from kiss.tests.conftest import wait_for
from kiss.tests.link_stand_in import stand_in
from kiss.tests.remote_daemon import RemoteDaemon, forget_machines, start_remote_daemon
from kiss.tests.server.conftest import no_verify_ssl

OWNERS = {"user": "", "isOwner": True}
"""What a command carries over a machine's link when the owner of the machine that sends it asks.

The daemons of these tests are signed in nowhere, so their owner has no address.  A command
that names no user is nobody's: the daemon refuses it.
"""

PASSWORD = "pw-remote"
SAVES = 40
"""Saves over the link; each is a chance for a pushed list to pass for the answer."""


@contextmanager
def _client(url: str) -> Iterator[Any]:
    """Yield an authenticated websocket client of the daemon at *url*; closed on the way out."""
    with ws_connect(mach.ws_url(url), ssl=no_verify_ssl(), open_timeout=30) as ws:
        ws.send(json.dumps({"type": "auth", "password": PASSWORD}))
        assert json.loads(ws.recv(timeout=30))["type"] == "auth_ok"
        yield ws


def _frames(ws: Any, timeout: float = 30.0) -> Iterator[dict[str, Any]]:
    """Yield the frames *ws* receives, all within one *timeout* (``TimeoutError`` past it).

    One deadline covers the whole wait: heartbeats and unrelated frames
    do not restart it, and a backlog of queued frames does not outlast it.
    """
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"no awaited frame within {timeout} s")
        yield json.loads(ws.recv(timeout=remaining))


@contextmanager
def _linked_daemon(tmp_path: Path, **kwargs: Any) -> Iterator[RemoteDaemon]:
    """Yield a remote daemon; on the way out this machine forgets it and it is stopped.

    ``forget_machines`` also removes the pinned certificate the link
    left in the shared test home; the stop runs even when that fails.
    """
    remote = start_remote_daemon(tmp_path / "remote-home", password=PASSWORD, **kwargs)
    try:
        yield remote
    finally:
        try:
            forget_machines()
        finally:
            remote.stop()


def _run_reporting(body: Any, args: tuple[Any, ...], errors: list[BaseException]) -> None:
    """Run ``body(*args)``, leaving its failure in *errors* (thread body)."""
    try:
        body(*args)
    except BaseException as exc:  # noqa: BLE001 - reported by the test
        errors.append(exc)


@contextmanager
def _other_client(body: Any, args: tuple[Any, ...]) -> Iterator[list[None]]:
    """Run ``body(*args, stop, acked)`` as another client while the block runs.

    The client appends to *acked* (yielded) once per acknowledged
    request; the block starts after its first one.  On the way out the
    client is stopped and joined (also when its start-up failed), and
    its failure is raised.
    """
    stop = threading.Event()
    acked: list[None] = []
    errors: list[BaseException] = []
    other = threading.Thread(
        target=_run_reporting, args=(body, (*args, stop, acked), errors),
        name="other-client", daemon=True,
    )
    other.start()
    try:
        assert wait_for(lambda: bool(acked) or not other.is_alive(), 60), "other client hung"
        assert not errors, errors
        assert acked, "the other client ended before its first acknowledgement"
        yield acked
    finally:
        stop.set()
        other.join(timeout=60)
    assert not other.is_alive(), "the other client did not stop"
    assert not errors, errors


def _checked_rounds(minimum: int, competitor: list[None] | None) -> Iterator[int]:
    """Yield the numbers of the checked requests to make, the next once the last one ended.

    *minimum* rounds; with a *competitor* (another client's
    acknowledgements) more, back to back, until it had two requests
    acknowledged since the first round ended (so one it sent then was
    answered while the rounds ran), and then one more round, during
    which that request's push may still arrive.  60 s at most.
    """
    deadline = time.monotonic() + 60
    yield 0
    seen = len(competitor) if competitor is not None else 0
    k = 1
    while True:
        last = k >= minimum - 1 and (competitor is None or len(competitor) >= seen + 2)
        assert last or time.monotonic() < deadline, (
            "the other client had no request acknowledged during the checked ones"
        )
        yield k
        if last:
            return
        k += 1


def _answer(
    ws: Any, cmd: dict[str, Any], reply_type: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Send *cmd* on *ws* and return its *reply_type* answer and the pushes before it.

    The answer is the *reply_type* frame echoing the command's
    ``generation`` (the first one, for a command carrying none); the
    pushes are the generation-free *reply_type* frames received before
    it (a frame echoing another generation would be a defect).
    """
    ws.send(json.dumps({**cmd, "password": PASSWORD}))
    generation = cmd.get("generation")
    pushed: list[dict[str, Any]] = []
    for msg in _frames(ws):
        if msg.get("type") != reply_type:
            continue
        if generation is None or msg.get("generation") == generation:
            return msg, pushed
        assert "generation" not in msg, f"a frame of another request's generation: {msg}"
        pushed.append(msg)
    raise AssertionError("unreachable: _frames never ends")


def _names(frame: dict[str, Any]) -> list[str]:
    """Return the model names a ``myModelsData`` *frame* lists."""
    return [m["name"] for m in frame["models"]]


def _lists_pushed_to(ws: Any) -> list[dict[str, Any]]:
    """Return the ``myModelsData`` frames *ws* received before the ``pong`` of a ping sent now."""
    ws.send(json.dumps({"type": "ping", "password": PASSWORD}))
    frames: list[dict[str, Any]] = []
    for msg in _frames(ws):
        if msg.get("type") == "pong":
            return frames
        if msg.get("type") == "myModelsData":
            frames.append(msg)
    raise AssertionError("unreachable: _frames never ends")


def _await_type(ws: Any, reply_type: str) -> None:
    """Skip the frames *ws* receives up to the first of *reply_type* (one 30 s deadline)."""
    next(msg for msg in _frames(ws) if msg.get("type") == reply_type)


def _add_models_without_pause(url: str, stop: threading.Event, acked: list[None]) -> None:
    """Add custom models on the daemon at *url* as another client until *stop*.

    Each acknowledged save appends to *acked*.
    """
    with _client(url) as ws:
        while not stop.is_set():
            name = f"other-{len(acked)}"
            ws.send(json.dumps({"type": "saveMyModel", "name": name, "password": PASSWORD}))
            # A list naming the new model: not another client's push from before the save.
            next(
                msg for msg in _frames(ws)
                if msg.get("type") == "myModelsData" and name in _names(msg)
            )
            acked.append(None)


def _save_over(
    link: mach.MachineLink, tag: str, outcome: dict[str, Any], start: threading.Barrier,
    competitor: list[None] | None = None,
) -> None:
    """Save :data:`SAVES` models ``<tag>-<k>`` over *link*, each answer checked for its own.

    Each save starts together with the other lane's (the *start*
    barrier), so the lanes' requests do overlap; with a *competitor*
    (another client's acknowledgements) the saves go on until it made
    progress while they ran (:func:`_checked_rounds`).  A failure is
    left in *outcome* under *tag* (thread body).
    """
    try:
        for k in _checked_rounds(SAVES, competitor):
            start.wait()
            reply = link.request(
                {"type": "saveMyModel", "name": f"{tag}-{k}", **OWNERS}, "myModelsData",
            )
            assert not reply.get("error"), reply
            names = _names(reply)
            assert f"{tag}-{k}" in names, f"{tag}: save {k} answered without it: {names}"
    except BaseException as exc:  # noqa: BLE001 - reported by the test
        outcome[tag] = exc


def test_a_save_over_the_link_is_answered_with_its_own_list(tmp_path: Path) -> None:
    with _linked_daemon(tmp_path) as remote:
        mach.save_machines([])
        link = mach.link_for(mach.add_and_introduce("box", remote.url, PASSWORD).machine)
        # The link's socket is up before the other client starts.
        assert link.request({"type": "getMyModels", **OWNERS}, "myModelsData")["models"] == []
        outcome: dict[str, Any] = {}
        # The other client's pushes flow while the link asks (its progress is awaited).
        with _other_client(_add_models_without_pause, (remote.url,)) as acked:
            _save_over(link, "mine", outcome, threading.Barrier(1), acked)
        assert "mine" not in outcome, outcome["mine"]


def test_two_links_counting_alike_each_get_their_own_answer(tmp_path: Path) -> None:
    """Two lanes of one machine save without pause; each answer carries the lane's own model.

    Every link counts its generations from 0, so the two stamp their
    requests with the same numbers: a daemon that stamped the pushed
    list itself with the requester's generation (the first version of
    the echo) had one lane take the other's list for its answer.
    """
    with _linked_daemon(tmp_path) as remote:
        mach.save_machines([])
        machine = mach.add_and_introduce("box", remote.url, PASSWORD).machine
        links = [mach.link_for(machine), mach.link_for(machine, "panels")]
        assert links[0] is not links[1]
        for link in links:  # both sockets up, both counters at 1
            assert link.request({"type": "getMyModels", **OWNERS}, "myModelsData")["models"] == []
        outcome: dict[str, Any] = {}
        start = threading.Barrier(2, timeout=60)
        threads = [
            threading.Thread(
                target=_save_over, args=(link, tag, outcome, start), name=tag, daemon=True,
            )
            for link, tag in zip(links, ("lane-a", "lane-b"), strict=True)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
        assert not any(thread.is_alive() for thread in threads), outcome
        assert outcome == {}, outcome


def _retag_without_pause(
    url: str, task_id: str, stop: threading.Event, acked: list[None],
) -> None:
    """Retag *task_id* on the daemon at *url*, as another client, until *stop*.

    Each acknowledged edit appends to *acked*.
    """
    with _client(url) as ws:
        while not stop.is_set():
            tags = ["work", ("coding", "review")[len(acked) % 2]]
            ws.send(json.dumps({
                "type": "setTaskTags", "taskId": task_id, "tags": tags, "password": PASSWORD,
            }))
            _await_type(ws, "tasks_updated")
            acked.append(None)


def test_a_tags_read_over_the_link_is_answered_for_its_own_task(tmp_path: Path) -> None:
    """An edit's ``taskTags`` goes to every connection; a link takes the one echoing its request.

    Another client edits one task's tags without pause while the link
    reads another task's: no answer is the pushed one.
    """
    mine, theirs = "a" * 32, "b" * 32
    seed = [{"task": "mine", "task_id": mine}, {"task": "theirs", "task_id": theirs}]
    with _linked_daemon(tmp_path, seed=seed) as remote:
        with closing(sqlite3.connect(remote.home / "history.db")) as db, db:
            # Tasks that ended: one the daemon still runs takes no edit of its tags.
            db.execute("UPDATE task_history SET tags = 'work', end_ts = 1000")
        mach.save_machines([])
        link = mach.link_for(mach.add_and_introduce("box", remote.url, PASSWORD).machine)
        read = {"type": "getTaskTags", "taskId": mine, **OWNERS}
        assert link.request(read, "taskTags")["tags"] == ["work"]  # the link's socket is up
        answers = []
        with _other_client(_retag_without_pause, (remote.url, theirs)) as acked:
            for _ in _checked_rounds(SAVES * 5, acked):  # the edits run while the link reads
                answers.append(link.request(read, "taskTags"))
        assert {(a["taskId"], *a["tags"]) for a in answers} == {(mine, "work")}


def test_on_the_wire_only_the_requester_gets_the_echo(tmp_path: Path) -> None:
    """A ``myModelsData`` or ``machines`` answer echoes the request's ``generation``.

    A save's list is pushed to every client unstamped (the requester's
    connection included, where it precedes the requester's stamped
    copy); a client that asked nothing sees each mutation once, without
    a generation; a page's request, which carries none, is answered as
    before, without one.
    """
    remote = start_remote_daemon(tmp_path / "remote-home", password=PASSWORD)
    try:
        with _client(remote.url) as ws, _client(remote.url) as other:
            listed, pushed = _answer(ws, {"type": "getMyModels", "generation": 5}, "myModelsData")
            assert listed["generation"] == 5 and listed["models"] == [] and pushed == []
            save = {"type": "saveMyModel", "name": "m", "generation": 6}
            saved, pushed = _answer(ws, save, "myModelsData")
            assert saved["generation"] == 6 and _names(saved) == ["m"]
            assert [p.get("generation") for p in pushed] == [None] and _names(pushed[0]) == ["m"]
            delete = {"type": "deleteMyModel", "name": "m", "generation": 7}
            gone, pushed = _answer(ws, delete, "myModelsData")
            assert gone["generation"] == 7 and gone["models"] == []
            assert [p.get("generation") for p in pushed] == [None] and pushed[0]["models"] == []
            seen = _lists_pushed_to(other)
            assert [(_names(f), f.get("generation")) for f in seen] == [(["m"], None), ([], None)]
            machines, _ = _answer(ws, {"type": "getMachines", "generation": 8}, "machines")
            assert machines["generation"] == 8 and machines["action"] == ""
            refused, _ = _answer(
                ws, {"type": "machineAction", "action": "remove", "name": "nowhere",
                     "generation": 9},
                "machines",
            )
            assert refused["generation"] == 9 and refused["action"] == "remove"
            assert refused["error"], refused
            # A page's request: no generation, none echoed.
            page, _ = _answer(ws, {"type": "getMyModels"}, "myModelsData")
            assert "generation" not in page
            assert "generation" not in _answer(ws, {"type": "getMachines"}, "machines")[0]
    finally:
        remote.stop()


def _older_daemon_answer(cmd: dict[str, Any]) -> list[dict[str, Any]]:
    """An older daemon's answer: the list, echoing no generation."""
    return [{"type": "myModelsData", "models": [{"name": "old"}]}]


def _push_then_echo(cmd: dict[str, Any]) -> list[dict[str, Any]]:
    """A current daemon's frames for a link's save: the unstamped push, then its echo."""
    return [
        {"type": "myModelsData", "models": [{"name": "pushed"}]},
        {"type": "myModelsData", "models": [{"name": "mine"}], "generation": cmd["generation"]},
    ]


def test_a_link_reads_an_older_daemon_as_before(tmp_path: Path) -> None:
    """Without ``echoesGeneration`` in the ``auth_ok``, the type's first frame is the answer."""
    server, machine, ca_file = stand_in(
        tmp_path, _older_daemon_answer, {"type": "auth_ok", "local": False},
    )
    link = mach.MachineLink(machine, cert_file=ca_file)
    try:
        reply = link.request({"type": "getMyModels"}, "myModelsData", timeout=10)
        assert _names(reply) == ["old"] and "generation" not in reply
    finally:
        link.close()
        server.shutdown()


def test_a_link_skips_the_push_before_its_echo(tmp_path: Path) -> None:
    """With ``echoesGeneration``, a generation-free frame of the type is not the answer."""
    server, machine, ca_file = stand_in(
        tmp_path, _push_then_echo, {"type": "auth_ok", "local": False, "echoesGeneration": True},
    )
    link = mach.MachineLink(machine, cert_file=ca_file)
    try:
        reply = link.request({"type": "saveMyModel", "name": "mine"}, "myModelsData", timeout=10)
        assert _names(reply) == ["mine"] and reply["generation"] == 1
    finally:
        link.close()
        server.shutdown()
