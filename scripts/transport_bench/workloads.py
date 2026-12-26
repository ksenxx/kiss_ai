# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The workloads of the transport benchmark: the dev set, the held-out set and a smoke set.

A workload is measured for one *pair* of parties (:data:`harness.PAIRS`):

:class:`Connect`     fresh connections, dial to first reply (for ``link``: a
                     fresh machine link's handshake to its first reply).
:class:`RoundTrips`  one command and its reply, one after the other.
:class:`Stream`      a task streams ``n`` events of ``size`` bytes at ``rate``
                     events per second (0: a flood) to ``viewers`` viewers.
:class:`Replay`      a viewer opens a long finished chat: whole (``lazy``
                     false, the transcript of megabytes) or its first piece
                     (``lazy`` true, what the page asks for).

:class:`Age`         a daemon's life before the workloads that follow it:
                     short tasks in a few tabs, some of them watched across
                     the machine link, and openings of a long chat.
:class:`PageLoads`   the daemon's real page in Chromium: first loads (an
                     empty cache, no service worker) and reloads, until the
                     page is usable.
:class:`LoadsUnderStream`  a paced stream to one page while another page of the
                     same daemon is loaded again and again.
:class:`BusyRoundTrips`  round trips of one tab while a task streams to
                     another tab of the same pair (a press while a task runs).

The dev set is what an optimisation is tuned on; the held-out set has
other event sizes, rates, viewer counts, commands and another chat, and
is run only to check a finished candidate.  ``dev`` and ``heldout`` run
on daemons that have just started; ``dev2`` and ``heldout2`` begin with
an :class:`Age` (a daemon in its late life, with a history of chats),
measure the tails of round trips and paced streams on it and load the
page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from harness import MACHINE


@dataclass(frozen=True)
class Connect:
    """Fresh connections, one after the other."""

    pair: str
    count: int = 20

    @property
    def key(self) -> str:
        """The workload's name in the results."""
        return f"connect/{self.pair}"


@dataclass(frozen=True)
class RoundTrips:
    """*count* round trips of the command *cmd*, answered by a *reply* frame."""

    pair: str
    name: str
    reply: str
    count: int = 300
    cmd: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """The workload's name in the results."""
        return f"rr/{self.pair}/{self.name}"


@dataclass(frozen=True)
class Stream:
    """A task's stream of events to *viewers* viewers, *reps* times."""

    pair: str
    viewers: int
    n: int
    size: int
    rate: int = 0
    reps: int = 3

    @property
    def key(self) -> str:
        """The workload's name in the results."""
        kind = f"paced{self.rate}" if self.rate else "flood"
        return f"stream/{self.pair}/{kind}-s{self.size}-n{self.n}-v{self.viewers}"


@dataclass(frozen=True)
class Replay:
    """Opening the seeded chat number *chat*, *reps* times."""

    pair: str
    chat: int
    lazy: bool = False
    reps: int = 3

    @property
    def key(self) -> str:
        """The workload's name in the results."""
        return f"replay/{self.pair}/chat{self.chat}-{'lazy' if self.lazy else 'whole'}"


@dataclass(frozen=True)
class Age:
    """*tasks* short tasks in *tabs* tabs and *replays* openings of the seeded chat *chat*.

    Every task streams *n* events of *size* bytes; *watchers* tabs at a
    time run a task.  One tab in four is a tab of daemon ``A`` whose
    tasks run on ``B`` across the machine link, and three replays in
    ten cross the link too, so that both daemons age.  The replays come
    after the tasks, or before them (*replays_first*).
    """

    tasks: int = 200
    replays: int = 20
    tabs: int = 8
    watchers: int = 4
    n: int = 40
    size: int = 400
    chat: int = 0
    replays_first: bool = False

    @property
    def key(self) -> str:
        """The workload's name in the results."""
        return f"age/tasks{self.tasks}-replays{self.replays}"


@dataclass(frozen=True)
class PageLoads:
    """*count* first loads of the page of daemon ``B`` in Chromium, each with two reloads.

    *tag* tells two workloads of a set apart (``-cold``: the first load
    of a daemon that has just started).
    """

    tls: bool
    count: int = 30
    tag: str = ""

    @property
    def key(self) -> str:
        """The workload's name in the results."""
        return f"load/{'tls' if self.tls else 'loopback'}{self.tag}"


@dataclass(frozen=True)
class BusyRoundTrips:
    """Round trips of *cmd* in one tab while a task streams to another tab of *pair*.

    The task streams *n* events of *size* bytes at *rate* events per
    second (0: a flood); the round trips go on, twenty at a time with a
    short rest, until the stream has arrived.
    """

    pair: str
    name: str
    reply: str
    cmd: dict[str, Any]
    n: int
    size: int
    rate: int = 0

    @property
    def key(self) -> str:
        """The workload's name in the results."""
        kind = f"paced{self.rate}" if self.rate else "flood"
        return f"rrbusy/{self.pair}/{self.name}-{kind}-s{self.size}"


@dataclass(frozen=True)
class LoadsUnderStream:
    """A paced stream to *viewers* pages of *pair* while the page of ``B`` loads over and over."""

    pair: str
    tls: bool
    n: int
    size: int
    rate: int
    viewers: int = 1

    @property
    def key(self) -> str:
        """The workload's name in the results."""
        loads = "tls" if self.tls else "loopback"
        shape = f"paced{self.rate}-s{self.size}-n{self.n}-v{self.viewers}"
        return f"loadgap/{self.pair}/{loads}-{shape}"


Workload = (
    Connect | RoundTrips | Stream | Replay | Age | PageLoads | LoadsUnderStream | BusyRoundTrips
)

SEEDS = ["20000:17825792", "6000:25165824"]
"""The chats daemon ``B`` stores (replayed events:bytes): 0 is the dev set's, 1 the held-out's."""

_BOX = {"machine": MACHINE}


def _streams(pairs: dict[str, list[int]], n: int, size: int, rate: int = 0, reps: int = 3,
             ) -> list[Workload]:
    """One stream workload per pair and viewer count of *pairs*."""
    return [
        Stream(pair, viewers, n, size, rate, reps)
        for pair, counts in pairs.items() for viewers in counts
    ]


_DEV_DIRECT = {"page-ws": [1, 4], "page-wss": [1], "local": [1]}
_DEV_LINK = {"link": [1, 4]}
_HELD_DIRECT = {"page-ws": [2], "page-wss": [3], "local": [2]}
_HELD_LINK = {"link": [2]}

DEV: list[Workload] = [
    Connect("page-ws"), Connect("page-wss"), Connect("local"), Connect("link", count=8),
    RoundTrips("page-ws", "ping", "pong", cmd={"type": "ping"}),
    RoundTrips("page-wss", "ping", "pong", cmd={"type": "ping"}),
    RoundTrips("local", "ping", "pong", cmd={"type": "ping"}),
    RoundTrips("link", "machineLoad", "machineLoad", cmd={"type": "getMachineLoad", **_BOX}),
    RoundTrips("page-ws", "config", "configData", cmd={"type": "getConfig"}),
    RoundTrips("browser", "config", "configData", cmd={"type": "getConfig"}),
    RoundTrips("page-ws", "models", "models", 100, {"type": "getModels"}),
    RoundTrips("local", "models", "models", 100, {"type": "getModels"}),
    RoundTrips("link", "models", "models", 100, {"type": "getModels", **_BOX}),
    *_streams(_DEV_DIRECT | _DEV_LINK, n=600, size=200, rate=200),
    *_streams(_DEV_DIRECT, n=20000, size=200),
    *_streams(_DEV_LINK, n=8000, size=200),
    *_streams(_DEV_DIRECT, n=6000, size=4096),
    *_streams(_DEV_LINK, n=3000, size=4096),
    Stream("browser", 1, n=600, size=200, rate=200),
    Stream("browser", 1, n=20000, size=200),
    Replay("page-ws", 0), Replay("link", 0), Replay("page-wss", 0), Replay("local", 0),
    Replay("page-ws", 0, lazy=True), Replay("link", 0, lazy=True),
    Replay("browser", 0),
]

HELDOUT: list[Workload] = [
    Connect("page-ws"), Connect("page-wss"), Connect("local"), Connect("link", count=8),
    RoundTrips("page-ws", "history", "history", 100, {"type": "getHistory"}),
    RoundTrips("page-wss", "models", "models", 100, {"type": "getModels"}),
    RoundTrips("local", "history", "history", 100, {"type": "getHistory"}),
    RoundTrips("page-wss", "inputHistory", "inputHistory", cmd={"type": "getInputHistory"}),
    RoundTrips("browser", "cronJobs", "cronJobs", cmd={"type": "getCronJobs"}),
    RoundTrips("link", "config", "configData", cmd={"type": "getConfig", **_BOX}),
    RoundTrips("link", "cronJobs", "cronJobs", cmd={"type": "getCronJobs", **_BOX}),
    RoundTrips("browser-link", "machineLoad", "machineLoad",
               cmd={"type": "getMachineLoad", **_BOX}),
    *_streams(_HELD_DIRECT | _HELD_LINK, n=200, size=1000, rate=50),
    *_streams({"page-ws": [1, 3], "link": [1, 3]}, n=2000, size=120, rate=1000),
    *_streams(_HELD_DIRECT, n=24000, size=500),
    *_streams(_HELD_LINK, n=8000, size=500),
    *_streams({"page-ws": [1, 3], "page-wss": [1], "local": [1]}, n=2000, size=16384),
    *_streams({"link": [1, 3]}, n=1000, size=16384),
    *_streams({"page-ws": [1]}, n=30000, size=120),
    *_streams({"link": [1]}, n=10000, size=120),
    Stream("browser", 1, n=1000, size=500, rate=500),
    Stream("browser", 1, n=12000, size=1000),
    Stream("browser-link", 1, n=6000, size=300),
    Replay("page-ws", 1), Replay("link", 1), Replay("page-wss", 1), Replay("local", 1),
    Replay("page-ws", 1, lazy=True), Replay("link", 1, lazy=True),
    Replay("browser-link", 1),
]

SMOKE: list[Workload] = [
    Connect("page-ws", count=3), Connect("page-wss", count=3), Connect("local", count=3),
    Connect("link", count=2),
    RoundTrips("page-ws", "ping", "pong", 20, {"type": "ping"}),
    RoundTrips("local", "models", "models", 5, {"type": "getModels"}),
    RoundTrips("link", "machineLoad", "machineLoad", 10, {"type": "getMachineLoad", **_BOX}),
    RoundTrips("link", "models", "models", 5, {"type": "getModels", **_BOX}),
    RoundTrips("page-wss", "history", "history", 5, {"type": "getHistory"}),
    RoundTrips("page-wss", "inputHistory", "inputHistory", 5, {"type": "getInputHistory"}),
    RoundTrips("browser", "config", "configData", 20, {"type": "getConfig"}),
    RoundTrips("browser", "cronJobs", "cronJobs", 20, {"type": "getCronJobs"}),
    RoundTrips("link", "config", "configData", 5, {"type": "getConfig", **_BOX}),
    RoundTrips("link", "cronJobs", "cronJobs", 5, {"type": "getCronJobs", **_BOX}),
    RoundTrips("browser-link", "machineLoad", "machineLoad", 20,
               {"type": "getMachineLoad", **_BOX}),
    *_streams({"page-ws": [1, 2], "link": [1, 2], "page-wss": [1], "local": [1], "browser": [1],
               "browser-link": [1]}, n=400, size=200, rate=400, reps=2),
    *_streams({"page-ws": [1], "link": [2], "page-wss": [1], "local": [1], "browser": [1]},
              n=2000, size=4096, reps=1),
    Replay("page-ws", 0, reps=1), Replay("link", 0, reps=1), Replay("local", 0, reps=1),
    Replay("page-ws", 0, lazy=True, reps=1), Replay("link", 0, lazy=True, reps=1),
    Replay("browser", 0, reps=1),
    Age(tasks=8, replays=2, tabs=4, watchers=4, n=20, size=300),
    PageLoads(tls=False, count=2), PageLoads(tls=True, count=2),
    LoadsUnderStream("page-ws", tls=False, n=600, size=200, rate=200),
    LoadsUnderStream("link", tls=True, n=600, size=200, rate=200),
    BusyRoundTrips("page-ws", "config", "configData", {"type": "getConfig"}, 600, 200, 200),
    BusyRoundTrips("link", "config", "configData", {"type": "getConfig", **_BOX}, 8000, 200),
    BusyRoundTrips("page-wss", "history", "history", {"type": "getHistory"}, 20000, 200),
]

DEV2: list[Workload] = [
    PageLoads(tls=False, count=1, tag="-cold"),
    Age(tasks=200, replays=20, tabs=8, watchers=4, n=40, size=400, chat=0),
    RoundTrips("page-ws", "ping", "pong", 2000, {"type": "ping"}),
    RoundTrips("page-ws", "config", "configData", 2000, {"type": "getConfig"}),
    RoundTrips("browser", "config", "configData", 1000, {"type": "getConfig"}),
    RoundTrips("link", "machineLoad", "machineLoad", 2000, {"type": "getMachineLoad", **_BOX}),
    RoundTrips("link", "config", "configData", 2000, {"type": "getConfig", **_BOX}),
    BusyRoundTrips("page-ws", "config", "configData", {"type": "getConfig"}, 3000, 200, 200),
    BusyRoundTrips("page-ws", "ping", "pong", {"type": "ping"}, 150000, 200),
    BusyRoundTrips("link", "config", "configData", {"type": "getConfig", **_BOX},
                   3000, 200, 200),
    BusyRoundTrips("link", "machineLoad", "machineLoad", {"type": "getMachineLoad", **_BOX},
                   60000, 200),
    Stream("page-ws", 1, n=3000, size=200, rate=200, reps=2),
    Stream("page-ws", 4, n=3000, size=200, rate=200, reps=1),
    Stream("link", 1, n=3000, size=200, rate=200, reps=2),
    Stream("link", 4, n=3000, size=200, rate=200, reps=1),
    Stream("page-ws", 1, n=20000, size=200, reps=1), Stream("link", 1, n=8000, size=200, reps=1),
    Replay("page-ws", 0, reps=1), Replay("link", 0, reps=1),
    PageLoads(tls=False), PageLoads(tls=True),
    LoadsUnderStream("page-ws", tls=False, n=3000, size=200, rate=200),
    LoadsUnderStream("page-ws", tls=True, n=3000, size=200, rate=200),
]
"""The dev set of a daemon in its late life: 200 tasks and 20 long replays, 50 chats in history."""

HELDOUT2: list[Workload] = [
    PageLoads(tls=True), PageLoads(tls=False),
    Age(tasks=240, replays=24, tabs=12, watchers=3, n=90, size=1500, chat=1, replays_first=True),
    LoadsUnderStream("page-ws", tls=True, n=2400, size=900, rate=120, viewers=3),
    LoadsUnderStream("link", tls=False, n=2400, size=900, rate=120),
    Replay("page-wss", 1, reps=1), Replay("browser-link", 1, reps=1),
    Stream("page-wss", 1, n=12000, size=500, reps=1), Stream("link", 2, n=6000, size=500, reps=1),
    Stream("link", 3, n=2400, size=900, rate=120, reps=1),
    Stream("page-ws", 3, n=2400, size=900, rate=120, reps=1),
    Stream("page-wss", 2, n=4000, size=350, rate=400, reps=1),
    Stream("local", 2, n=2400, size=900, rate=120, reps=1),
    BusyRoundTrips("link", "cronJobs", "cronJobs", {"type": "getCronJobs", **_BOX}, 40000, 1500),
    BusyRoundTrips("page-wss", "inputHistory", "inputHistory", {"type": "getInputHistory"},
                   1800, 900, 120),
    BusyRoundTrips("local", "history", "history", {"type": "getHistory"}, 80000, 1500),
    BusyRoundTrips("link", "machineLoad", "machineLoad", {"type": "getMachineLoad", **_BOX},
                   1800, 900, 120),
    RoundTrips("link", "cronJobs", "cronJobs", 1500, {"type": "getCronJobs", **_BOX}),
    RoundTrips("browser-link", "machineLoad", "machineLoad", 1000,
               {"type": "getMachineLoad", **_BOX}),
    RoundTrips("page-wss", "inputHistory", "inputHistory", 1500, {"type": "getInputHistory"}),
    RoundTrips("local", "ping", "pong", 1500, {"type": "ping"}),
    RoundTrips("page-ws", "history", "history", 500, {"type": "getHistory"}),
]
"""The held-out set of a daemon in its late life: other shapes, 120 chats, the page first."""

SETS = {"dev": DEV, "heldout": HELDOUT, "smoke": SMOKE, "dev2": DEV2, "heldout2": HELDOUT2}

SET_SEEDS = {
    "dev2": [*SEEDS, *["120:60000"] * 48],
    "heldout2": [*SEEDS, *["300:200000"] * 118],
}
"""The chats of a set that has more than :data:`SEEDS`: the two long ones and small ones (50
chats in the history of ``dev2``, 120 in that of ``heldout2``)."""
