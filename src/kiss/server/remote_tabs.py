# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Chat tabs whose tasks run on a registered remote machine.

The machine drop-down in the bottom strip of a chat page chooses where the
tab's tasks run; a ``submit`` carries the choice as ``machine`` (empty
for this machine).  A click on a remote machine's row of the CHATS
panel binds a tab the same way: its ``resumeSession`` carries the
row's ``machine`` (and the task as ``title``), the machine's daemon
replays the chat into the tab, and the tab's next prompts run there.
Every remote machine is thus managed from this daemon's own surfaces;
the remote's web UI is never opened.  :class:`RemoteTabs` keeps one :class:`RemoteTab`
per tab bound to a remote machine: an authenticated WebSocket to that
machine's daemon (:meth:`MachineLink.open_connection`) over which the
tab's commands are forwarded unchanged, same ``tabId``, so the remote
daemon runs, queues and stops the tab's tasks exactly as it would for
its own chat page.  Every frame the remote stamps with the tab id is
handed to this daemon's clients as it is, bypassing the printer's
task bookkeeping: the task, its events and its history row live on the
remote machine only (the CHATS panel shows them through the merged
history with that machine's chip).

What else the stream carries:

* **Sub-agent tabs.**  A ``new_tab`` the remote announces for a task
  of the bound tab is relayed; every surface then creates its own
  sub-agent tab and asks for the transcript with ``resumeSession
  {taskId, tabId}``, which is forwarded (the sub-agent tab joins the
  stream's tabs, so its frames are relayed and its ``stop`` reaches
  the remote).  The ``subagentDone`` the remote ends it with is
  relayed to every surface, and the tab leaves the stream with it
  (:meth:`RemoteTabs.end_sub_tab`): a sub-agent's tab is a view the
  daemons open and end, and no page reports that it closed one.
* **A path-only prompt.**  A ``submit`` whose prompt is just the path
  of a file on the machine starts no task there: the machine answers
  ``promptOpened`` (the tab takes back the title the prompt displaced
  in the registry) and the file's ``fileContent``, relayed stamped
  ``machine`` like the reply to a forwarded ``openFile``, so the
  editor tab the surface opens saves and reloads the file on the
  machine.
* **Replays.**  A client's ``ready`` (a reload, a surface opening)
  replays every bound tab to that connection: a ``resumeSession`` of
  the tab's remote chat is forwarded and the ``task_events`` it
  answers go to that connection alone, as the daemon does for its own
  chats.
* **The binding.**  ``tabMachine {tabId, machine}`` tells every surface
  which machine a tab is bound to (on bind and on unbind), and
  ``tabMachines {machines}`` names every binding to a connection on its
  ``ready``, so the bottom strip's drop-down agrees across surfaces.
  A sub-agent tab that joins a stream (its ``resumeSession``, or an
  ``openSubagentTab`` a replay announced) is told the same way: the
  drop-down shows the machine for the sub-agent tab as for its
  parent, not this machine.  The binding is also told to
  :class:`~kiss.server.remote_views.RemoteViews`, which keeps a view
  stream to the machine open while a tab is bound
  there: the Browser tab an agent of the machine opens for the user
  (``show_browser``, a sign-in hand-off) reaches this daemon's
  surfaces over it.

A tab stays bound while it exists: a later ``submit`` or
``resumeSession`` for another machine re-binds it, an empty
``machine`` brings it home, a ``resumeSession`` of a local chat or
``closeTab`` unbinds it
(``closeTab`` is forwarded too, so the remote drops its tab; its task
keeps running there as a closed local tab's would).  A machine's chat
shows in one tab of a user, as a local chat does: a ``resumeSession``
of it into another tab displaces the tab of that user that showed it,
closed on every surface of theirs (:meth:`RemoteTabs._displace_locked`);
the machine's daemon, told whose tab each is (``tabUser``, see
:attr:`RemoteTab.user`), keeps one for each of them too.  Losing the socket
ends the tab's running state with an ``error`` naming the machine.
Either way the stream's sub-agent tabs end with a ``subagentDone`` of
this daemon's: no frame of the machine reaches them any more.

A ``run`` (the API command :func:`kiss.agents.sorcar.daemon_client.run`
sends, e.g. for ``run_agent(..., machine="box")``) with a ``machine``
binds its ``api-…`` tab the same way, keeping its ``workDir`` (the
dispatcher sends the path on the machine).  Forwarded with its
``parentTaskId``/``parentTabId``, the remote runs it as a sub-agent
run of the LOCAL caller: no top-level tab on either daemon, and the
``new_tab`` it broadcasts names the caller's tab as parent, which the
stream relays once the run's own frames have told its task id
(:attr:`RemoteTab.subagent`, :attr:`RemoteTab.pending_spawns`: the
remote announces every sub-agent run to every client, siblings
dispatched to the same machine included) so every surface here opens
the nested sub-agent tab under the caller and closes it on the
relayed ``subagentDone``, as for a sub-agent running here; a surface
connecting while it runs is told the same ``new_tab``
(:attr:`RemoteTab.spawn`, :meth:`RemoteTabs.replay_to`).
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from dataclasses import replace
from typing import Any

from kiss.agents.sorcar.machines import Machine, MachineError
from kiss.agents.sorcar.persistence import _record_steer_input, _task_user
from kiss.server import users
from kiss.server.json_printer import named_tab
from kiss.server.machine_stream import DROPPED_FIELDS, MachineStream
from kiss.server.remote_views import RemoteViews, registered_machine, registered_name
from kiss.server.task_runner import _MAX_PROMPT_ID_CHARS, _client_task_id_of

logger = logging.getLogger(__name__)

FORWARDED_COMMANDS = frozenset(
    {
        "submit",
        "run",
        "stop",
        "userAnswer",
        "appendUserMessage",
        "interruptTool",
        "deleteSteerMessage",
        "editSteerMessage",
        "forceSteerMessage",
        "worktreeAction",
        "getAdjacentTask",
    }
)
"""Tab commands a bound tab sends to its machine instead of running here.

The Merge/Discard/Do-nothing bar of a bound tab (``worktreeAction``)
is the machine's: its task left the worktree there, and the machine's
``worktree_result`` comes back stamped with the tab.

The task before or after the one on screen (``getAdjacentTask``) is
the machine's too: the chat's history is there, and this daemon,
which holds none of it, would answer that the chat ends here.

A model pick (``selectModel``) is not one: it is for the machine the
bottom strip's drop-down shows, which the page names in its ``machine``
field (:func:`~kiss.server.sidebar_panels.machine_models_reply`).
"""

BINDING_COMMANDS = frozenset({"submit", "run"})
"""The commands whose ``machine`` field binds (or unbinds) their tab."""

TYPED_COMMANDS = frozenset({"submit", "appendUserMessage"})
"""Forwarded commands whose ``prompt`` the user typed into the composer.

Their text is remembered here too (``steer_inputs``, see
:func:`_record_steer_input`) when it is handed to the machine: the
machine keeps the task row or the steer echo, and this daemon's
composer history (its ArrowUp list, ghost completions and ``/`` popup
order) reads only its own database, so it would forget a prompt or a
``/ask`` line typed into a bound tab.  A ``run`` is an API caller's
text and a ``userAnswer`` an answer, not prompt history.
"""

ROUTED_COMMANDS = FORWARDED_COMMANDS | {"closeTab", "newChat", "resumeSession"}
"""The commands :meth:`RemoteTabs.route` looks at (``ServerApi.routed``).

``ready`` goes to :meth:`RemoteTabs.replay_bindings` and :meth:`RemoteTabs.replay_to`.
"""

_DROPPED_FIELDS = DROPPED_FIELDS + ("workDir", "tabScopeWorkDir", "machineWorkDir")
"""Fields of a forwarded command that only mean something on this daemon.

``workDir`` is a path of this machine: without it the remote daemon
runs the task in its own configured working directory.  A ``run``
keeps it: its sender names the directory on the machine (empty for
the machine's configured one).  A ``submit`` names that directory as
``machineWorkDir``, the folder its page's bottom strip shows for the
machine, which goes to the machine as the command's ``workDir``
(:meth:`RemoteTab._frame`).
"""

_DROPPED_RUN_FIELDS = tuple(f for f in _DROPPED_FIELDS if f != "workDir")

_CLOSED_KEPT = 1000
"""How many ended sub-agent tabs stay known after their streams retired.

See :meth:`RemoteTabs._keep_closed`.
"""


class RemoteTab(MachineStream):
    """One bound tab's stream to the daemon of a remote machine.

    Attributes:
        tab_id: The bound (root) tab.
        user: The user of the bound tab on this daemon: a guest's
            address, ``""`` for the owner.  Every command the stream
            forwards for a guest's tab names the guest (``tabUser``):
            the machine's daemon, for which this daemon's connection
            is its owner's, keeps the tab under that guest
            (``ServerApi._record_tab``), so the owner and every guest
            of this daemon have a tab each on one chat of the machine.
        tab_ids: The root tab plus the sub-agent tabs this daemon's
            clients opened for its tasks; their frames are relayed.
        task_ids: The ids of the sub-agent tasks the remote announced
            (``new_tab``); a ``resumeSession`` naming one is forwarded,
            and frames addressed to its ``{parent}__sub_{task_id}`` tab
            are relayed before any client resumed it
            (:meth:`_owns_sub_tab`).
        announced: By task id, the tab ``{parent}__sub_{task_id}`` the
            surfaces opened on a relayed ``new_tab`` and no client has
            resumed yet (a resume maps the tab, an ``openSubagentTab``
            adopts it, its ``subagentDone`` ends it): a stream lost
            meanwhile ends those tabs too, or they would spin for good.
        closed_tabs: By sub-agent tab whose sub-agent ended while the
            tab was the stream's, the ``subagentDone`` relayed for it,
            which closes the tab on a surface connecting later
            (:meth:`RemoteTabs.replay_to`): a page that was away keeps
            the tab (the registry snapshot never listed it) and would
            show it for good, spinning.  The tab left the stream with
            that end (:meth:`RemoteTabs.end_sub_tab`), and the end the
            machine repeats in every replay of the parent is not
            relayed for a tab that left.
            Apart from ``revoked``, which a takeover of the tab enters
            too: what took the tab over is not to be closed.  In the
            order the tabs ended.  Forgotten when the tab shows
            something else again (a resume into it, a new chat, a
            bind, its machine announcing its sub-agent running:
            :meth:`RemoteTabs._forget_closed`); a stream that retires
            leaves it to its owner (:meth:`RemoteTabs._retire`).
        subagent: Whether the bound tab's run is a sub-agent run of a
            task of this daemon (a forwarded ``run`` with a
            ``parentTaskId``): the ``new_tab`` the remote announces
            for it is relayed, under the caller's tab or parentless
            as the remote broadcast it.  False for a tab the user bound.
        task_id: The run's persisted task id, learnt from the first
            frame of the bound tab that carries one; "" until then.
        pending_spawns: The ``new_tab`` frames announced before the
            run's task id was known, by task id: the remote announces
            every sub-agent run to every client, so a sibling's may
            arrive here too; the run's own is relayed once its id is.
        spawn: The run's own ``new_tab`` frame while the run lasts (""
            before it, and after its terminal ``status``): a surface
            connecting meanwhile gets it from :meth:`RemoteTabs.replay_to`.
        chat_id: The remote chat of the root tab: the chat a
            CHATS-panel click resumed in it, else the one learnt from
            the first relayed frame that carries one; "" until then.
        shown_task_id: The task a CHATS-panel click pinned the root
            tab to (the resume's ``taskId``, as the registry keeps it
            for a local chat), "" while the tab tracks the chat's
            latest task: a surface connecting later is replayed at it.
            Cleared by a submit, whose task becomes the latest; never
            set by a relayed frame, whose replay may predate a submit.
        navigation: Held while a ``resumeSession`` that picks what the
            root tab shows on the machine is chosen and sent: the click
            that records ``chat_id`` and ``shown_task_id``, the replay
            of what they say and the tab's own fetch of it
            (:meth:`RemoteTabs._resume`, :meth:`RemoteTabs.replay_to`,
            :meth:`RemoteTabs._fetch`).
            The machine takes each of them as navigation, so they reach
            it in the order this daemon recorded the views: a replay
            read before a click is not sent after it, which would
            switch the machine's tab back to the chat the click left.
            Held too while a ``submit`` or ``run`` drops the pin and is
            sent (:meth:`RemoteTabs.route`): the task takes the pin off
            the machine's tab, and a replay of the pin sent after it
            would put it back there alone.  And while the resume that
            joined a sub-agent tab to the stream is sent
            (:meth:`RemoteTabs._resume`).
            Each of them is sent only while the tab is the stream's
            (:meth:`has`), and the ``closeTab`` of a tab that left it
            is sent under it too (:meth:`RemoteTabs._unbind`): what was
            being sent reaches the machine before the close, and
            nothing after it, which would open the tab there again.
            Taken while holding no other lock, never by the relay
            thread.
        titled_by: The command the root tab is titled after: the
            ``submit``, ``run`` or click's ``resumeSession`` that bound
            it last (:meth:`RemoteTabs._publish`).  A click that
            another command followed before it was sent is not sent
            (:meth:`RemoteTabs._resume`): the tab would show its chat
            under the title of the other.
        run_token: The token of the API client's ``run`` that bound the
            root tab last (``""``: a page's command did): the run that
            client's ``closeTab`` names (:meth:`RemoteTabs._unbind`).
        displaced_titles: By tab (the root tab or a sub-agent tab the
            stream relays), what the latest forwarded ``submit`` of
            that tab did to the registry: the id the submit was
            stamped with (``promptId``, echoed by the machine's
            ``promptOpened``), the title the prompt replaced ("" when
            the tab had none) and the generation token of that
            publication.  A prompt that is just the path of a file on
            the machine starts no task there: its ``promptOpened`` puts
            the title back (:meth:`RemoteTabs.retitle`), as a
            local tab's page drops the claim it stamped for such a
            prompt -- provided nothing republished the tab since (a
            later real submit's title must not be undone by an earlier
            file prompt's late answer).  The owner's, like
            ``earlier_titles``: read and written under its lock.
        earlier_titles: By tab, the submits published before the latest
            one with nothing but submits in between, oldest first: the
            id of each and the title it replaced.  The prompt of each
            is the title the submit published after it replaced, and
            no title to put back once it turns out to be a file prompt
            itself: its ``promptOpened`` hands the title it replaced
            to that later submit (:meth:`RemoteTabs.retitle`).  A
            submit the machine took for a task is never answered
            ``promptOpened``: the frames naming its prompt
            (``promptIds``) tell that its title stands, and the
            submits published before it are forgotten
            (:meth:`RemoteTabs.settle_titles`), as are those before a
            submit whose prompt is no text, which opens no file
            (:meth:`RemoteTabs._publish`).  What is kept is that
            submit and the ones the machine has not answered yet,
            however many: forgotten, a file prompt would leave its
            path as the title the later ones give back.
        replay_sinks: By replay id, the connection waiting for the
            answer to the forwarded ``resumeSession`` stamped with it
            (:meth:`stamp_replay`).  The remote echoes the id on every
            frame of the answer (the ``task_events`` transcript, or
            ``status running:false`` alone for a chat it has no row
            for and nothing running, or ``subagentDone`` for a
            sub-agent that is over, and the ``openSubagentTab``
            announcements and child transcripts a replay goes on
            with) and ends it with ``replayDone``, which releases the
            sink.  A frame of the tab carrying no id (the task's own
            lifecycle, a transcript nobody here asked for) goes to
            every client, whatever replays are pending.
        asker_replay_ids: By replay id, the id the asker stamped its
            resume with itself, when it did (a ``daemon_client`` run
            getting back to its tab after a dropped connection, a
            daemon relaying for a client of its own).  Such an asker
            tells its answer by that id, as this daemon's own replay
            echoes it: the frames of the answer reach it under it, and
            so does the ``replayDone``.  Released with the sink.
    """

    def __init__(
        self,
        tab_id: str,
        machine: Machine,
        owner: RemoteTabs,
        subagent: bool = False,
        user: str = "",
    ) -> None:
        """Connect to *machine* and start relaying its frames for *tab_id*, a tab of *user*.

        Raises:
            MachineError: When the machine is unreachable or refuses the
                link.
        """
        self.tab_id = tab_id
        self.user = user
        self.tab_ids: set[str] = {tab_id}
        self.task_ids: set[str] = set()
        self.announced: dict[str, str] = {}
        self.revoked: set[str] = set()
        self.orphan_generations: dict[str, int] = {}
        # By sub-agent tab open on every surface (its sub-agent runs),
        # its announcement without replay stamps.
        self.children: dict[str, str] = {}
        self.closed_tabs: dict[str, str] = {}
        self.subagent = subagent
        self.task_id = ""
        self.pending_spawns: dict[str, str] = {}
        self.spawn = ""
        self.chat_id = ""
        self.shown_task_id = ""
        self.navigation = threading.Lock()
        self.titled_by: dict[str, Any] | None = None
        self.run_token = ""
        self.displaced_titles: dict[str, tuple[str, str, int]] = {}
        self.earlier_titles: dict[str, list[tuple[str, str]]] = {}
        self.replay_sinks: dict[str, str] = {}
        self.asker_replay_ids: dict[str, str] = {}
        self.last_status: dict[str, str] = {}
        """The latest ``status`` frame relayed for each of the stream's tabs, by tab id.

        What a client connecting later is told about the tab's running
        state instead of the transcript (:meth:`RemoteTabs.replay_to`).
        """
        super().__init__(machine, owner, f"remote-tab-{tab_id}")

    def _frame(self, cmd: dict[str, Any]) -> dict[str, Any]:
        """*cmd* as the machine's daemon gets it: with the folder it runs in there, if it names one.

        Without :data:`_DROPPED_FIELDS`, except that a ``run`` keeps its
        ``workDir`` and a ``submit`` gets its ``machineWorkDir`` as its
        ``workDir``: the task then runs in the folder the page showed for
        the machine, whatever folder was picked for the tab over there.
        A command of a guest's tab names the guest (:attr:`user`); what
        a client wrote there itself never got this far
        (``ServerApi.dispatch``).  Every command names whose it is
        (``user``), for the machine to carry out only those of its
        owner and of the people it lets sign in: a client's command is
        stamped where it is dispatched, and one this daemon sends for
        the tab itself (the ``resumeSession`` of a replay, the
        ``closeTab`` of an unbind) is the tab's user's, this machine's
        owner's for the owner's tab.
        """
        dropped = _DROPPED_RUN_FIELDS if cmd.get("type") == "run" else _DROPPED_FIELDS
        frame = {k: v for k, v in cmd.items() if k not in dropped}
        folder = cmd.get("machineWorkDir")
        if cmd.get("type") == "submit" and folder and isinstance(folder, str):
            frame["workDir"] = folder
        if self.user:
            frame["tabUser"] = self.user
        if "user" not in frame:
            frame["user"] = self.user or users.owner_now()
        return frame

    def stamp_replay(self, cmd: dict[str, Any], conn_id: str) -> None:
        """Stamp the ``resumeSession`` *cmd* with a replay id whose answer is *conn_id*'s alone.

        Called under ``lock``, before the command is forwarded: the
        remote echoes the id on every frame of the answer
        (:attr:`replay_sinks`).  The id the asker stamped itself, which
        is not unique among the askers, is noted
        (:attr:`asker_replay_ids`).

        Args:
            cmd: The ``resumeSession`` command about to be forwarded
                (mutated in place).
            conn_id: The connection the answer goes to.
        """
        replay_id = uuid.uuid4().hex
        self.replay_sinks[replay_id] = conn_id
        asker_id = str(cmd.get("replayId") or "")
        if asker_id:
            self.asker_replay_ids[replay_id] = asker_id
        cmd["replayId"] = replay_id

    def has(self, tab_id: str) -> bool:
        """Whether the stream is in service and *tab_id* one of its tabs (under ``lock``)."""
        return not self.retired and tab_id in self.tab_ids

    def name_view(self, resume: dict[str, Any]) -> bool:
        """Make the ``resumeSession`` *resume* one of what the root tab shows.

        Called under ``lock``: the chat the tab shows and the task it
        is pinned to (none while it tracks the chat's latest) replace
        whatever *resume* named.

        Returns:
            False when the tab shows no chat (the first task of a tab
            just bound is starting): there is nothing to replay.
        """
        if not self.chat_id:
            return False
        resume["chatId"] = self.chat_id
        resume.pop("taskId", None)
        if self.shown_task_id:
            resume["taskId"] = self.shown_task_id
        return True

    def _relay_frame(self, msg: dict[str, Any], text: str) -> None:
        """Deliver one decoded frame when it belongs to this stream's tabs.

        A frame echoing the id of a pending replay goes to the
        connection that asked for it, under the id that asker named the
        replay itself if it did (``replayDone`` releases the sink and
        reaches such an asker only); an ``openSubagentTab`` (a replay
        announcing a running sub-agent) adopts the sub-agent tab;
        everything else goes to every client.

        A path-only ``submit`` (a prompt that is just the path of a
        file on the machine) starts no task there: the machine answers
        ``promptOpened``, which puts the registry title the prompt
        displaced back, and the file's ``fileContent``, which is
        stamped with the machine before delivery, as the reply to a
        forwarded ``openFile`` is
        (:func:`~kiss.server.sidebar_panels.machine_workspace_reply`):
        the webapp binds the editor tab to the machine named in the
        stamp, so its ``saveFile`` and reload go back there instead of
        to this daemon, which has no such file.  Any other answer to a
        ``submit`` names its prompt (``promptIds``): the title the
        submit published stands (:meth:`RemoteTabs.settle_titles`).
        """
        kind = msg.get("type")
        parent = str(msg.get("parent_tab_id") or "")
        sub_tab = str(msg.get("tab_id") or "")
        addressed = str(msg.get("tabId") or "")  # the frame's tab, "" for a global frame
        replay_id = str(msg.get("replayId") or "")
        to: list[str] | None = []  # [] = every client, [conn] = that one, None = nobody
        adopt = ""
        learnt = False  # the frame told the bound tab's chat
        spawn = ""  # the run's own new_tab, learnt to be ours by this frame
        opened = ""  # the tab whose path-only prompt the frame answers
        ended = False  # the frame ends a sub-agent tab of the stream, which leaves it
        named: list[Any] = []  # the prompts a frame of one of the stream's tabs is about
        with self.lock:
            if self.retired:
                return
            if replay_id in self.replay_sinks:
                to = [self.replay_sinks[replay_id]]
                asker_id = self.asker_replay_ids.get(replay_id)
                if asker_id:
                    msg["replayId"] = asker_id
                    text = json.dumps(msg)
            if kind == "replayDone":
                self.replay_sinks.pop(replay_id, None)
                if not self.asker_replay_ids.pop(replay_id, ""):
                    to = None
            elif kind == "new_tab" and self._owns_sub_tab(parent):
                if _sub_tab_id(msg) in self.revoked:
                    return
                if msg.get("task_id"):
                    self.task_ids.add(str(msg["task_id"]))
                    self.announced[str(msg["task_id"])] = _sub_tab_id(msg)
                    self.children[_sub_tab_id(msg)] = json.dumps(_without_replay_id(msg))
            elif kind == "new_tab" and self.subagent:
                # The remote announces every sub-agent run to every
                # client, this stream's own among those of its
                # siblings: only the one whose task is this run's is
                # this stream's to relay (kept, as ``spawn``, for the
                # surfaces that connect while it runs).  Until the run's
                # own frames have told its task id, the candidates wait.
                spawned = str(msg.get("task_id") or "")
                if not self.task_id:
                    self.pending_spawns[spawned] = text
                    to = None
                elif spawned == self.task_id:
                    self.task_ids.add(spawned)
                    self.announced[spawned] = _sub_tab_id(msg)
                    self.spawn = text
                else:
                    to = None
            elif kind == "openSubagentTab" and self._owns_sub_tab(parent) and sub_tab:
                # Announced by a replay: the sub-agent tab's own (a
                # client resumed it: the transcript follows) or its
                # parent's (a client that just got the parent's replay
                # learns of a running sub-agent).
                if sub_tab in self.revoked:
                    return
                adopt = sub_tab
            elif kind == "subagentDone" and self._ends_tab(sub_tab):
                ended = sub_tab != self.tab_id
                if not ended:
                    self.announced.pop(_sub_task_id(sub_tab), None)
                    self.children.pop(sub_tab, None)
                    self.last_status.pop(sub_tab, None)
                    self.closed_tabs[sub_tab] = json.dumps(_without_replay_id(msg))
            elif msg.get("tabId") in self.tab_ids:
                tab_id = str(msg["tabId"])
                if tab_id == self.tab_id and not self.chat_id and msg.get("chat_id"):
                    self.chat_id = str(msg["chat_id"])
                    learnt = True
                if tab_id == self.tab_id and self.subagent:
                    spawn = self._own_run_frame(kind, msg)
                if kind == "status":
                    # The tab's state as last told (a replay's status is
                    # addressed to one client; the state it carries is
                    # the tab's).
                    self.last_status[tab_id] = (
                        json.dumps(_without_replay_id(msg)) if replay_id else text
                    )
                if kind == "fileContent":
                    msg["machine"] = self.machine.name
                    text = json.dumps(msg)
                elif kind == "promptOpened":
                    opened = tab_id
                if isinstance(msg.get("promptIds"), list):
                    named = msg["promptIds"]
            else:
                to = None
        if to is None:
            return
        if ended:
            # To every client, whichever replay the end answered: the
            # tab leaves the stream for all of them, under the owner's
            # lock (taken before ours).
            self._owner.end_sub_tab(self, _without_replay_id(msg))
            return
        if opened:
            self._owner.retitle(self, opened, str(msg.get("promptId") or ""))
        if named:
            self._owner.settle_titles(self, addressed, named)
        if adopt and not self._owner.adopt(self, adopt):
            return  # the child left while this announcement was in flight
        # Delivered under the lock retirement takes: a retired stream
        # delivers nothing more (the sends themselves are scheduled, not
        # awaited, so nothing blocks here), nor does a tab that left the
        # stream meanwhile (a sub-agent tab a local chat was resumed
        # into, :meth:`RemoteTabs._detach`) get the frame found eligible
        # for it before: it would land in the chat the tab shows now,
        # or, a ``subagentDone``, close the tab that shows it.
        with self.lock:
            if self.retired or (addressed and addressed not in self.tab_ids):
                return
            if kind == "subagentDone" and not self._ends_tab(sub_tab):
                return
            if kind == "openSubagentTab" and not self._owns_sub_tab(sub_tab):
                return
            if kind == "new_tab" and _sub_tab_id(msg) in self.revoked:
                return
            if adopt:  # not the run's own tab: ``spawn`` tells it
                self.children[sub_tab] = json.dumps(_without_replay_id(msg))
            if spawn:
                self._owner.deliver("", spawn, named_tab(json.loads(spawn)))
            if to:
                self._owner.deliver_to(to[0], text)
            else:
                # A frame without a tab (``new_tab``, ``subagentDone``)
                # is global, as the daemon's own broadcast of it is: a
                # peer that only addressed other tabs still gets it,
                # and the browsers of the user whose tab it names.
                self._owner.deliver(addressed, text, named_tab(msg))
        if learnt:
            # After the frame: closing the chat's other tab can wait on
            # its socket's close handshake, the run's output must not.
            self._owner.displace(self)  # takes the owner's lock: outside ours

    def _owns_sub_tab(self, tab_id: str) -> bool:
        """Whether *tab_id* is a tab of this stream's tasks (under ``lock``).

        A tab a client joined (``tab_ids``), or the sub-agent tab
        ``{parent}__sub_{task_id}`` of a task the stream announced
        (``task_ids``) that no client has resumed yet: a sub-agent that
        fans out at once names that derived id as the parent of its
        children's ``new_tab``, and a sub-agent's ``subagentDone`` may
        name it, before any surface's ``resumeSession`` for the tab has
        reached this daemon.  A local run broadcasts those frames to
        every client, so the stream relays them too, or the surfaces
        would never open the nested tabs.
        """
        return tab_id not in self.revoked and (
            tab_id in self.tab_ids or _sub_task_id(tab_id) in self.task_ids
        )

    def _ends_tab(self, tab_id: str) -> bool:
        """Whether a ``subagentDone`` naming *tab_id* ends a tab of this stream (under ``lock``).

        Any tab of its tasks (:meth:`_owns_sub_tab`) but the bound tab
        named after a sub-agent it does not show: the machine tells a
        sub-agent's end to every connection under the tab
        ``{parent}__sub_{task_id}``, and a tab bound under that id (a
        chat of the machine opened in the tab a ``new_tab`` announced)
        shows that chat, which the end would close on every surface.
        """
        return self._owns_sub_tab(tab_id) and (
            tab_id != self.tab_id or _sub_task_id(tab_id) in ("", self.shown_task_id)
        )

    def _own_run_frame(self, kind: Any, msg: dict[str, Any]) -> str:
        """Note what a frame of the bound tab tells about the sub-agent run (under ``lock``).

        The first frame carrying the run's persisted task id (every
        frame but ``status``, whose ``taskId`` is the run token) names
        the run among the ``new_tab`` announcements held back so far;
        the terminal ``status running=false`` ends what a connecting
        surface is told.

        Returns:
            The run's own ``new_tab`` frame when this frame singled it
            out of the held-back ones, to be delivered now; else "".
        """
        if kind == "status":
            if not msg.get("running"):
                self.spawn = ""
            return ""
        if self.task_id or not msg.get("taskId"):
            return ""
        self.task_id = str(msg["taskId"])
        spawn = self.pending_spawns.pop(self.task_id, "")
        self.pending_spawns.clear()
        if spawn:
            self.task_ids.add(self.task_id)
            self.announced[self.task_id] = _sub_tab_id(json.loads(spawn))
            self.spawn = spawn
        return spawn


class RemoteTabs:
    """The tabs of this daemon that run on remote machines."""

    def __init__(self, backend: Any, views: RemoteViews) -> None:
        """*backend* is the daemon (``ServerBackend``): its printer and agent server.

        *views* is told every binding (:meth:`RemoteViews.bind`).
        """
        self._backend = backend
        self._views = views
        # Every tab a stream relays (the bound tab and its sub-agent tabs).
        self._tabs: dict[str, RemoteTab] = {}
        # The ``closed_tabs`` of the streams that retired (:meth:`_keep_closed`).
        self._closed_tabs: dict[str, str] = {}
        # Per tab, the binds connecting for it, and the unbinds of it
        # since the first of those started: a bind whose connect
        # spanned an unbind stands down (its tab is gone).  Both
        # entries go once no bind connects for the tab, so unbinds of
        # the tabs of a long session leave nothing behind.
        self._connecting: dict[str, int] = {}
        self._unbinds: dict[str, int] = {}
        # The binds whose commands are being dispatched and have not
        # started, by command identity: the tab each will bind, or
        # None once a command took that tab off its stream meanwhile
        # (the bind then stands down).  Under a lock of its own, never
        # held across I/O: the event loop takes it.
        self._expected: dict[int, str | None] = {}
        self._expected_lock = threading.Lock()
        # Set by :meth:`close_all`: a bind still connecting then stands
        # down instead of registering a stream the shutdown never closes.
        self._closing = False
        self._lock = threading.Lock()

    def route(self, cmd: dict[str, Any]) -> bool:
        """Send *cmd* to its tab's machine when the tab runs there.

        A ``submit`` or ``run`` binds the tab to the machine it names
        (re-binding when the name changed, unbinding when it is empty);
        every other forwarded command follows the tab's binding.
        A ``resumeSession`` naming a machine binds the tab to it too
        (the machine's chat is replayed into the tab); one of a
        sub-agent task joins its tab to the stream; ``resumeSession``
        of anything else, ``newChat`` and ``closeTab`` unbind the tab
        and are still handled here.  Not a ``closeTab`` sent again (its
        page never saw the answer): that close was decided when it came
        first (:meth:`~kiss.server.tab_registry.TabRegistry.close_tab`),
        and a machine the tab was bound to since, on another surface,
        is not its to leave.  Nor is the tab an API client's to close
        once another command took it from the client's run: that
        ``closeTab`` is consumed (:meth:`_unbind`).

        Returns:
            True when the command was consumed (forwarded, or refused
            with an ``error`` on the tab); False when this daemon
            handles it.
        """
        name = cmd["type"]
        tab_id = str(cmd.get("tabId", "") or "")
        conn_id = str(cmd.get("connId", "") or "")
        if not tab_id:
            return False
        if name == "resumeSession":
            return self._resume(tab_id, str(cmd.get("taskId", "") or ""), conn_id, cmd)
        if name == "newChat":
            self._unbind(tab_id)
            return False
        if name == "closeTab":
            ack = cmd.get("ack")
            return not self._unbind(
                tab_id, forward_close=True, run_token=_client_task_id_of(cmd),
                ack=ack if isinstance(ack, str) else "",
            )
        if name in BINDING_COMMANDS:
            machine_name = str(cmd.get("machine", "") or "")
            if not machine_name:
                # A submit brings its tab home; a run's tab is fresh
                # (nothing to unbind, and nothing to count for it).
                if name == "submit":
                    self._unbind(tab_id)
                return False
            # The model picked in the tab for this machine is kept here,
            # with the tab; the machine's own registry may not list the
            # tab yet.  What the command names comes first.
            picked = self._backend._agent_server.tab_registry.picks(tab_id, machine_name)[1]
            if picked and not cmd.get("model"):
                cmd["model"] = picked
            # A sub-task runs for its parent's user, not for the
            # dispatching agent's connection (the machine's own).  The
            # parent's row is here: the machine's daemon, which does not
            # have it, records the user this daemon names.  A parent
            # without a user on a machine that has an owner is nobody's
            # task, and this daemon says so (``noUser``): a command
            # that names neither would be that machine's owner's.
            parent_task_id = cmd.get("parentTaskId")
            if isinstance(parent_task_id, str) and parent_task_id.strip():
                stamped = str(cmd.get("user", "") or "")
                cmd["user"] = _task_user(parent_task_id.strip(), stamped)
                if stamped and not cmd["user"]:
                    cmd["noUser"] = True
            # The machine carries out the tasks of its owner and of the
            # people it lets sign in, by the address this daemon names.
            # A task of the scheduler is nobody's and names none: it
            # goes there on the word of this machine's owner, whose
            # schedule it is, and still says that nobody sent it
            # (``noUser``, ``cronJob``, its text), so that a machine of
            # the same owner records it as nobody's.
            if not cmd.get("user"):
                cmd["user"] = users.owner_now()
            tab = self._bind(tab_id, machine_name, cmd, str(cmd.get("prompt", "") or ""))
            if tab is None:
                return True
        else:
            with self._lock:
                tab = self._tabs.get(tab_id)
            if tab is None:
                return False
        if name in TYPED_COMMANDS:
            try:
                # For whoever typed it (the stamp of ``ServerApi.dispatch``):
                # the text is offered again to them alone.
                _record_steer_input(
                    str(cmd.get("prompt", "") or ""), str(cmd.get("user", "") or ""),
                )
            except Exception:
                logger.warning("typed text not recorded", exc_info=True)
        if name not in BINDING_COMMANDS:
            self._forward(tab, tab_id, cmd)
            return True
        # The pin is dropped and the task sent as one step
        # (:attr:`RemoteTab.navigation`): a replay that read the pin
        # before is sent before the task, whose run takes the pin off
        # the machine's tab too, never after it.  A tab that left the
        # stream since its bind (another page closed it) sends nothing:
        # the task would open it on the machine again.
        with tab.navigation:
            with tab.lock:
                if not tab.has(tab_id):
                    return True
                # The new task becomes the chat's latest: no pin to replay.
                tab.shown_task_id = ""
            self._forward(tab, tab_id, cmd)
        return True

    def _forward(self, tab: RemoteTab, tab_id: str, cmd: dict[str, Any]) -> None:
        """Send *cmd* down *tab*'s stream; a lost stream fails the command on a sub-agent *tab_id*.

        A failed send ends the stream, whose relay thread then runs
        :meth:`dropped` as lost: that refuses the run on the root tab
        and ends its sub-agent tabs, so only a command of a sub-agent
        tab (which gets no refusal there) is answered here.
        """
        try:
            tab.send(cmd)
        except MachineError as exc:
            with self._lock:
                if tab_id != tab.tab_id and self._tabs.get(tab_id) is tab:
                    self._backend._agent_server._refuse_run(tab_id, str(exc), cmd=cmd)

    def expect_bind(self, tab_id: str, cmd: dict[str, Any]) -> None:
        """Note that *cmd* is about to bind *tab_id*, before the thread that routes it runs.

        Called on the event loop when the daemon starts to dispatch a
        command that binds its tab.  A command that takes the tab off
        its stream in between (another connection's ``closeTab``) then
        stands the bind down, as one landing while it connects does,
        whichever of the two threads runs first.  The caller drops the
        note with :meth:`bind_settled` once the command is done.
        """
        with self._expected_lock:
            self._expected[id(cmd)] = tab_id

    def bind_settled(self, cmd: dict[str, Any]) -> None:
        """Drop what :meth:`expect_bind` noted for *cmd*, if its bind never started."""
        with self._expected_lock:
            self._expected.pop(id(cmd), None)

    def _bind(
        self,
        tab_id: str,
        machine_name: str,
        cmd: dict[str, Any],
        title: str,
    ) -> RemoteTab | None:
        """Bind *tab_id* to the registered machine *machine_name* (None when refused).

        *title* is the tab's title in the registry (the prompt of a
        submit, the task of a resumed chat).  A tab bound to another
        machine is taken off its stream first, in the same critical
        section that counts this bind as connecting: a concurrent bind
        to the same machine then finds the tab already unbound instead
        of unbinding it again, which would stand this bind down (see
        :meth:`_detach`).  A sub-agent tab on its parent's stream gets a
        stream of its own too, whatever the machine (the chat and the
        pin the bind's command sets are the tab's, not its parent's),
        but stays on its parent's until that one is registered: a bind
        that fails or stands down leaves it showing its sub-agent, and
        a page's resume of the sub-agent landing meanwhile is no
        unbind.  Connecting blocks (up to the link's timeout)
        outside the lock, so the other tabs' commands keep flowing
        meanwhile; what happened to the tab in between decides what
        the new stream is worth: an unbind (``_unbinds`` moved, counted
        while this bind is in ``_connecting``) stands it down, a bind
        to the same machine that won the race is kept instead of it,
        one to another machine is retired for it (its sub-agent tabs
        ended), a stream that has the tab as a sub-agent tab, or only
        announced it, gives up that tab alone
        (:meth:`_take_off`), and a stream the remote dropped meanwhile
        (its relay thread ran :meth:`dropped` before this registration)
        refuses the run instead of binding.  The new stream relays
        nothing until that is decided
        (:attr:`~kiss.server.machine_stream.MachineStream.registered`):
        the machine sends the tab's frames to every stream dialled for
        it, and one that is not kept relays none.  An unbind landing after the
        registration stands the bind down at its publication
        (:meth:`_publish`), and a command's unbind that landed since
        this command's dispatch began (:meth:`expect_bind`) before it
        connects at all.  The machine's view stream (its pages and
        terminals, :class:`~kiss.server.remote_views.RemoteViews`) is
        connected meanwhile, not after the tab's stream: a chat opened
        from the machine waits for one round of handshakes, not two.
        When that warm-up's thread cannot start (thread exhaustion) the
        run is refused as when the tab's stream cannot start; a tab
        already on the machine goes on without the warm-up.
        """
        machine = registered_machine(machine_name)
        # The machine the sender meant (``machineId``: its key, or its
        # address): the name may be another machine's since it was read.
        meant = str(cmd.get("machineId", "") or "")
        if machine is not None and meant and meant not in (machine.key, machine.address()):
            self._backend._agent_server._refuse_run(
                tab_id,
                f"{machine_name} names another machine than when the task was sent",
                cmd=cmd,
            )
            return None
        if machine is None:
            self._backend._agent_server._refuse_run(
                tab_id,
                f"{machine_name} is not a registered machine",
                cmd=cmd,
            )
            return None
        with self._lock:
            if self._closing:
                return None
            with self._expected_lock:
                if self._expected.pop(id(cmd), tab_id) is None:
                    return None  # unbound since its command's dispatch began
            tab = self._own(tab_id)
            displaced: RemoteTab | None = None
            orphans: list[str] = []
            if tab is not None and tab.machine != machine:
                displaced, orphans = self._detach(tab_id, displaced=True)
                tab = None
            elif tab is not None:
                # It keeps its stream and shows what this bind brings: the
                # end kept for what it showed before must not close that.
                self._forget_closed(tab_id)
            self._connecting[tab_id] = self._connecting.get(tab_id, 0) + 1
            unbinds = self._unbinds.get(tab_id, 0)
        warming: threading.Thread | None = None
        try:
            if displaced is not None:
                self._end_stream(displaced, orphans)
            try:
                warming = self._views.warm(machine.name)
            except RuntimeError as exc:
                # Thread exhaustion.  A tab already on the machine goes on
                # without the warm-up (``open_for`` below opens the view
                # stream itself); a stream of its own is not even tried.
                logger.warning("the view stream of %s is not warmed: %s", machine.name, exc)
            announce = False
            if tab is None:
                try:
                    if warming is None:
                        raise MachineError(
                            f"{machine.name}: the stream could not start: out of threads"
                        )
                    tab = RemoteTab(
                        tab_id,
                        machine,
                        self,
                        subagent=bool(cmd.get("parentTaskId")),
                        user=self._backend._agent_server.tab_registry.user_of(tab_id),
                    )
                except MachineError as exc:
                    with self._lock:
                        if (not self._closing and self._own(tab_id) is None
                                and self._unbinds.get(tab_id, 0) == unbinds):
                            self._backend._agent_server._refuse_run(tab_id, str(exc), cmd=cmd)
                    return None
                displaced = None
                orphans = []
                same: RemoteTab | None = None  # a bind to the same machine that won
                lost = False
                with self._lock:
                    stood_down = self._closing or self._unbinds.get(tab_id, 0) != unbinds
                    winner = self._own(tab_id)
                    # The machine as dialled: an older version's entry got its key at that dial.
                    if winner is not None and winner.machine == tab.machine:
                        same = winner
                    elif not stood_down:
                        with tab.lock:
                            lost = tab.retired  # dropped before it could be registered
                        if lost:
                            if winner is None:
                                self._backend._agent_server._refuse_run(
                                    tab_id, f"lost the connection to {machine.name}", cmd=cmd,
                                )
                        else:
                            # Whatever stream has the tab by now gives it up: a
                            # bind to another machine that won the race is
                            # retired, a stream the tab joined as a sub-agent
                            # tab meanwhile, or that only announced it, just
                            # loses the tab.  Nothing was unbound, so no other
                            # bind stands down (:meth:`_detach` would count).
                            displaced, orphans = self._take_off(tab_id)
                            self._tabs[tab_id] = tab
                            self._views.bind(tab_id, machine.name)
                    if self._tabs.get(tab_id) is not tab:
                        with tab.lock:
                            tab.retired = True
                    # Decided: the frames the machine sent it meanwhile are
                    # relayed by the stream that has the tab, this one or not.
                    tab.registered.set()
                if displaced is not None:
                    self._end_stream(displaced, orphans)
                if stood_down or same is not None or lost:
                    tab.close()
                if stood_down:
                    return None
                if lost:
                    return None
                if same is not None:
                    tab = same
                announce = same is None
                if announce:
                    self._renamed_meanwhile(tab_id, tab)
            # Registered before the binding is announced: a local client's
            # delivery is narrowed to the tabs it can show.  A sub-agent
            # run (``parentTaskId``) gets no top-level tab, as one running
            # here does not: the surfaces open its nested tab under the
            # caller on the relayed ``new_tab``.
            with self._lock:
                # Whose tab it is from here on, to an API client's close of it.
                binds = cmd.get("type") in BINDING_COMMANDS
                tab.run_token = _client_task_id_of(cmd) if binds else ""
            if not cmd.get("parentTaskId") and not self._publish(tab_id, tab, cmd, title):
                return None
            if announce:
                self._announce(tab_id, tab)
        finally:
            # A stream warmed for a bind that was refused or stood down
            # has no binding to keep it: closed when idle.
            if warming is not None:
                warming.join()
            self._views.release(machine.name)
            with self._lock:
                self._connecting[tab_id] -= 1
                if not self._connecting[tab_id]:
                    del self._connecting[tab_id]
                    self._unbinds.pop(tab_id, None)
        # The run is forwarded only once the machine's pages are watched
        # (a stream that could not be opened for an earlier bind is
        # tried again): the page its agent opens for the user must not
        # slip by before the stream is subscribed.  Under the name the
        # machine has by now (:meth:`_renamed_meanwhile`).
        self._views.open_for(tab.machine.name)
        return tab

    def _renamed_meanwhile(self, tab_id: str, tab: RemoteTab) -> None:
        """Call the machine of the stream just bound to *tab_id* what the registry calls it now.

        The bind dialled outside the lock with the registration it read
        first, and :meth:`rename_machine` visits the tabs registered so
        far: a rename that landed in between missed this one.  The
        registry is written before that visit, so the look here, after
        the tab is registered, misses no rename: one written later
        finds the tab.  Nobody is told here: the bind announces the
        tab's machine next.  Blocking: it reads the registry.
        """
        dialled = tab.machine
        name = registered_name(dialled)
        if name == dialled.name:
            return
        with self._lock:
            # Unless it was unbound, or the rename found it after all, meanwhile.
            if self._tabs.get(tab_id) is tab and tab.machine.name == dialled.name:
                tab.machine = replace(tab.machine, name=name)
                self._views.bind(tab_id, name)

    def _own(self, tab_id: str) -> RemoteTab | None:
        """Return the stream *tab_id* is bound by, under the lock.

        None for a tab without a stream and for a sub-agent tab on its
        parent's: that stream is not the tab's to keep or to write, a
        bind gives the tab one of its own.
        """
        tab = self._tabs.get(tab_id)
        return tab if tab is not None and tab.tab_id == tab_id else None

    def _retire(self, tab: RemoteTab) -> list[str]:
        """Take a stream out of service (under the lock): its frames dropped, its tabs unmapped.

        What it kept to close its sub-agent tabs on the surfaces away
        outlives it (:meth:`_keep_closed`).

        Returns:
            The tab ids the stream was mapped to until now, then the
            tabs of the sub-agents it announced that no client resumed
            (``announced``) and no other stream has since mapped.
        """
        with tab.lock:
            tab.retired = True
            tab_ids = list(tab.tab_ids)
            announced = list(tab.announced.values())
            tab.announced.clear()
            tab.children.clear()
            for tid, closing in tab.closed_tabs.items():
                self._keep_closed(tid, closing)
            tab.closed_tabs.clear()
        unmapped = [tid for tid in tab_ids if self._tabs.get(tid) is tab]
        for tid in unmapped:
            del self._tabs[tid]
        if tab.tab_id in unmapped:
            self._views.bind(tab.tab_id, "")
        orphans = unmapped + [tid for tid in announced if tid not in self._tabs]
        registry = self._backend._agent_server.tab_registry
        tab.orphan_generations.update((tid, registry.generation(tid)) for tid in orphans)
        return orphans

    def _keep_closed(self, tab_id: str, frame: str) -> None:
        """Keep *frame* to close *tab_id* on the surfaces that connect later, under the lock.

        For a sub-agent tab of a stream that retires: what the stream
        kept for the surfaces away (:attr:`RemoteTab.closed_tabs`) and
        the end its retirement tells the ones online
        (:meth:`_end_stream`).  A page that was away shows the tab as
        before, and no stream is left to say it closed
        (:meth:`replay_to`).  Kept until the tab shows something again
        (:meth:`_forget_closed`), the newest :data:`_CLOSED_KEPT` of
        them: every one is told to every surface that connects.
        """
        self._closed_tabs.pop(tab_id, None)  # the newest last
        self._closed_tabs[tab_id] = frame
        if len(self._closed_tabs) > _CLOSED_KEPT:
            del self._closed_tabs[next(iter(self._closed_tabs))]

    def _forget_closed(self, tab_id: str) -> None:
        """Drop what closes *tab_id* on a surface connecting later, under the lock.

        The tab shows something again from here on (a chat resumed into
        it, its machine announcing its sub-agent running, a new chat, a
        bind): the end of the sub-agent it showed
        (:attr:`RemoteTab.closed_tabs`), on a stream in service or kept
        from one that retired, must not close it on a surface
        connecting later.
        """
        self._closed_tabs.pop(tab_id, None)
        for stream in {id(t): t for t in self._tabs.values()}.values():
            with stream.lock:
                stream.closed_tabs.pop(tab_id, None)

    def _detach(
        self, tab_id: str, closed: bool = False, displaced: bool = False,
    ) -> tuple[RemoteTab | None, list[str]]:
        """Unbind *tab_id*, under the lock: binds of it stand down, the tab leaves its stream.

        Counted even for a tab without a stream, so a bind still
        connecting for it stands down; so does a bind of it that has
        not started (:meth:`expect_bind`), unless the tab is
        *displaced*: taken over by a bind, not unbound by a command.
        The tab then leaves its stream (:meth:`_take_off`, whose result
        this returns).
        """
        if tab_id in self._connecting:
            self._unbinds[tab_id] = self._unbinds.get(tab_id, 0) + 1
        if not displaced:
            with self._expected_lock:
                for key, expected in self._expected.items():
                    if expected == tab_id:
                        self._expected[key] = None
        return self._take_off(tab_id, closed)

    def _take_off(
        self, tab_id: str, closed: bool = False,
    ) -> tuple[RemoteTab | None, list[str]]:
        """Take *tab_id* off every stream that has it, under the lock.

        A bound tab's stream is retired and returned with the sub-agent
        tabs it leaves behind, for :meth:`_end_stream` outside the
        lock; a sub-agent tab just leaves its stream (``(None, [])``,
        as for a tab without one), with the task it was derived from,
        whether a client joined it to the stream or the stream only
        announced it so far: the stream must not claim the tab again
        (:meth:`RemoteTab._owns_sub_tab`), or the sub-agent's later
        ``subagentDone`` would close it on every surface while it
        shows something else (a local chat, the chat of a binding of
        its own).  No bind stands down for it: that is an unbind's
        (:meth:`_detach`).  With
        *closed* (a ``closeTab``: the tab is gone, not shown again) the
        ``subagentDone`` kept for a sub-agent tab stays, to end it on
        the surfaces that were away (:attr:`RemoteTab.closed_tabs`);
        otherwise the tab shows something else from here on and what
        was kept goes (:meth:`_forget_closed`), whether or not the tab
        is still a stream's: a closed tab left the stream (and a viewer
        tab's id need not name it) with its end kept, so the local chat
        resumed into the id now is what that end would close.
        """
        tab = self._tabs.get(tab_id)
        if not closed:
            self._forget_closed(tab_id)
        for stream in {id(t): t for t in self._tabs.values()}.values():
            with stream.lock:
                # The tab a local task's run announced is named after the
                # caller's tab, not after the stream's own ``api-…`` one.
                if (tab_id in stream.tab_ids or tab_id.startswith(f"{stream.tab_id}__sub_")
                        or stream.announced.get(_sub_task_id(tab_id)) == tab_id):
                    stream.revoked.add(tab_id)
                    stream.children.pop(tab_id, None)
                    stream.last_status.pop(tab_id, None)
                    stream.task_ids.discard(_sub_task_id(tab_id))
                    stream.announced.pop(_sub_task_id(tab_id), None)
                    if tab_id != stream.tab_id:
                        stream.tab_ids.discard(tab_id)
        if tab is None:
            return None, []
        if tab.tab_id == tab_id:
            return tab, self._retire(tab)
        del self._tabs[tab_id]
        return None, []

    def _end_stream(self, tab: RemoteTab, tab_ids: list[str]) -> None:
        """Finish off the retired stream *tab* outside the lock.

        *tab_ids* is what :meth:`_retire` returned.  The socket is
        closed here (a close handshake can wait on the peer, up to the
        socket's close timeout, and the other tabs' commands must
        not), the sub-agent tabs it relayed end with
        ``subagentDone`` as a sub-agent running here ends (the ones a
        client resumed and the ones only announced so far: the
        sub-agent may still run on the machine, but no frame of it
        reaches this daemon's surfaces any more, and nothing else would
        ever stop their spinners; kept for the surfaces away,
        :meth:`_keep_closed`), the tab's binding is announced gone
        (dropped by :meth:`_announce` when another stream has the tab
        by now) and the machine's view stream is released.  That
        ``subagentDone`` names no task (``task_id`` empty): it ends the
        tab, not the sub-agent, which another stream may announce under
        another tab (its chat opened there), and a page closes the tab
        showing a task a ``subagentDone`` names.

        Child completion is qualified by the registry generation captured
        at retirement: a local chat published during the close handshake
        cannot receive a stale ``subagentDone``, even without a remote mapping.
        """
        tab.close()
        registry = self._backend._agent_server.tab_registry
        with self._lock, registry._lock:
            for tid in dict.fromkeys(tab_ids):
                if (tid != tab.tab_id and tid not in self._tabs
                        and registry.generation(tid) == tab.orphan_generations.get(tid)):
                    done = json.dumps({
                        "type": "subagentDone", "tab_id": tid, "task_id": "", "tabId": "",
                    })
                    self._keep_closed(tid, done)
                    self.deliver("", done, tid)
        self._announce(tab.tab_id, None)
        self._views.release(tab.machine.name)

    def _unbind(
        self, tab_id: str, forward_close: bool = False, run_token: str = "", ack: str = "",
    ) -> bool:
        """Take *tab_id* off its stream: a bound tab's stream ends, a sub-agent tab leaves it.

        With *forward_close* the remote daemon closes the tab too: told
        after what the stream was sending for the tab, the last it is
        sent for it (:attr:`RemoteTab.navigation`).
        Either way every client is told the tab is on no machine any
        more, before what the tab shows next (a task of this machine).

        *run_token* names the run of the API client whose close this is
        (``daemon_client.run`` closes its tab once its run is over).
        The tab is that run's until another command binds it
        (:attr:`RemoteTab.run_token`) or starts to (:meth:`expect_bind`,
        ``_connecting``): from then on the close leaves the tab, its
        stream and the binds of it alone, as it leaves a run started
        since in a tab of this machine alone
        (``AgentServer._close_tab``).  The machine is told the run too,
        and decides the same way.

        *ack* is the token of a page's ``closeTab``.  One decided before
        (:meth:`~kiss.server.tab_registry.TabRegistry.close_decided`)
        unbinds nothing, and that is read in the critical section that
        unbinds: a delivery that waited for the lock while another one
        closed the tab leaves a binding made since alone.

        Returns:
            False when the tab was left to the command that took it.
        """
        close = {"type": "closeTab", "tabId": tab_id}
        with self._lock:
            if ack and self._backend._agent_server.tab_registry.close_decided(tab_id, ack):
                return True
            tab = self._tabs.get(tab_id)
            if run_token:
                close["taskId"] = run_token
                with self._expected_lock:
                    binding = tab_id in self._connecting or tab_id in self._expected.values()
                if binding or (
                    tab is not None and (tab.tab_id != tab_id or tab.run_token != run_token)
                ):
                    return False
            ended, orphans = self._detach(tab_id, closed=forward_close)
        if forward_close and tab is not None:
            with tab.navigation:
                try:
                    tab.send(close)
                except MachineError:
                    pass
        if ended is not None:
            self._end_stream(ended, orphans)
        elif tab is not None:
            self._announce(tab_id, None)
        return True

    def _displace_locked(self, tab: RemoteTab) -> list[tuple[RemoteTab, list[str], int]]:
        """Under the lock: take the user's other tabs showing *tab*'s chat off their streams.

        One tab per chat for each user, as the registry keeps for a
        local chat
        (:meth:`~kiss.server.tab_registry.TabRegistry.update_tab`
        displaces the user's tab bound to the chat before): a machine's
        chat resumed into a second tab (another surface's CHATS-panel
        click, landing before the first tab's replay told that surface
        the chat is on screen) displaces the tab of the same user that
        showed it, as the machine's daemon did on its side when it
        replayed the chat into the new tab.  Another user's tab on the
        chat stays, here and there (:attr:`RemoteTab.user`).  A stream
        carrying a sub-agent run of a local
        task has no chat tab: it neither displaces (the machine
        publishes no tab for the run either) nor is displaced (the
        run's relay would end), and a stream that lost its tab
        meanwhile displaces nothing.

        Returns:
            The displaced streams, each with the tabs it leaves behind
            (what :meth:`_detach` returned) and the registry generation
            its tab carries (the publication the stream owned: made
            under this lock by :meth:`_publish`, re-stamped by anything
            published for the tab since), for :meth:`_close_displaced`
            outside the lock.
        """
        with tab.lock:
            chat_id = tab.chat_id
        if tab.subagent or not chat_id or self._tabs.get(tab.tab_id) is not tab:
            return []
        registry = self._backend._agent_server.tab_registry
        displaced: list[tuple[RemoteTab, list[str], int]] = []
        for other in list({id(t): t for t in self._tabs.values()}.values()):
            if (other is tab or other.subagent or other.machine.name != tab.machine.name
                    or other.user != tab.user):
                continue
            with other.lock:
                same_chat = other.chat_id == chat_id
            if same_chat:
                ended, orphans = self._detach(other.tab_id, displaced=True)
                if ended is not None:
                    displaced.append((ended, orphans, registry.generation(other.tab_id)))
        return displaced

    def _close_displaced(self, displaced: list[tuple[RemoteTab, list[str], int]]) -> None:
        """Finish off the streams :meth:`_displace_locked` retired and close their tabs.

        Each stream ends as an unbound one does (:meth:`_end_stream`:
        its sub-agent tabs end, its binding is announced gone) and its
        tab leaves the registry as a ``closeTab`` of it would (every
        surface closes it) -- unless something republished the tab
        since it was displaced: the stream's end can wait on its
        socket's close handshake, and a chat another surface resumed
        into the tab meanwhile (a local chat: the tab is off its stream
        by then) owns it now, so the close stands down
        (:meth:`~kiss.server.server.AgentServer._close_tab_if_generation`).
        """
        for other, orphans, generation in displaced:
            self._end_stream(other, orphans)
            self._backend._agent_server._close_tab_if_generation(other.tab_id, generation)

    def _publish(self, tab_id: str, tab: RemoteTab, cmd: dict[str, Any], title: str) -> bool:
        """Publish *tab_id*, bound to *tab*'s stream, in the shared tab registry.

        Every surface shows the tab (the registry entry a local run
        publishes) under *title*, with no chat or task: they are the
        machine's.  The local chat the tab showed before goes, with the
        chat view, the task pin and the printer subscriptions that went
        with it: opening that chat in another tab does not displace this
        one, and neither a run of it there nor a local task the tab was
        streaming (still running in another tab) is fanned out to it.
        Published in the critical section that checks the tab is still
        on *tab*'s stream, so an unbind from another connection
        (:meth:`_detach`: a ``closeTab``, ``newChat``, or local-chat
        resume) lands wholly before it (nothing is published: a closed
        tab stays closed, a resumed chat stays shown and subscribed) or
        wholly after it.  A submit is stamped with an id
        (``promptId``) the machine echoes on ``promptOpened``: a
        path-only prompt is no task, and the tab takes back the title
        it displaced if nothing republished it meanwhile.  That title
        is read in the same critical section: read before it, a submit
        of another surface published in between would be undone.  So
        is the submit it was published right on top of remembered
        there (:attr:`RemoteTab.earlier_titles`): that one's answer,
        still to come, may tell that the title read was no title.
        Nothing is remembered beneath a submit whose prompt is no text:
        the machine opens no file for it, so its title stands.  The
        machine names such a prompt in no answer, nor one whose
        ``promptId`` is too long for an id (``task_runner._prompt_of``),
        which is replaced like a missing one: unnamed, a submit would
        stay remembered until a later one is named.

        Returns:
            False when the tab left *tab*'s stream before the publication.
        """
        server = self._backend._agent_server
        registry = server.tab_registry
        with self._lock:
            if self._tabs.get(tab_id) is not tab:
                return False
            tab.titled_by = cmd
            old_title = self._registry_title(tab_id)
            with registry._lock:  # the stamp found and the one given: one step
                before = registry.generation(tab_id)
                # No chat id: nothing is displaced (one tab per local chat).
                changed, _, generation = registry.update_tab(
                    tab_id,
                    chat_id="",
                    title=title,
                    work_dir=str(cmd.get("workDir", "") or ""),
                    task_id="",
                    create=True,
                )
            with server._state_lock:
                server._tab_chat_views.pop(tab_id, None)
                server._tab_opened_task_ids.pop(tab_id, None)
                server._printer_cleanup_tab(tab_id)
            if cmd.get("type") == "submit":
                # The page's own id when it sent one: the machine names the
                # prompt by it in every answer, which the page matches.
                prompt_id = str(cmd.get("promptId") or "")
                if not 0 < len(prompt_id) <= _MAX_PROMPT_ID_CHARS:
                    prompt_id = uuid.uuid4().hex
                cmd["promptId"] = prompt_id
                latest = tab.displaced_titles.get(tab_id)
                earlier = tab.earlier_titles.pop(tab_id, [])
                if latest and latest[2] == before and isinstance(cmd.get("prompt"), str):
                    # Nothing republished the tab since the latest submit,
                    # and this one may be the path of a file.
                    tab.earlier_titles[tab_id] = [*earlier, latest[:2]]
                tab.displaced_titles[tab_id] = (prompt_id, old_title, generation)
        if changed:
            registry.flush()  # with the locks free (:meth:`TabRegistry.flush`)
            server._publish_tabs_state()
        return True

    def _registry_title(self, tab_id: str) -> str:
        """The title the shared tab registry holds for *tab_id* ("" when it has no entry)."""
        registry = self._backend._agent_server.tab_registry
        return next(
            (str(e.get("title", "")) for e in registry.snapshot() if e.get("tabId") == tab_id),
            "",
        )

    def retitle(self, tab: RemoteTab, tab_id: str, prompt_id: str) -> None:
        """Take back the title the forwarded ``submit`` *prompt_id* gave *tab_id*.

        Called by a tab's stream when the machine answered the submit
        with ``promptOpened``: the prompt was the path of a file, no
        task started, and the prompt the bind published as the tab's
        title is taken back.  When the submit is the tab's latest, the
        title it replaced goes back on every surface ("" restores
        nothing: the tab had no registry entry before) -- unless a
        later publication (a resume, a rename) stamped the tab since,
        whose title stands
        (:meth:`~kiss.server.tab_registry.TabRegistry.retitle_if_generation`),
        or the tab left its stream meanwhile (unbound, or displaced by
        another tab of its chat): the restore is a publication of the
        stream's own, and one landing after the displacement captured
        the tab's generation would keep the tab from the close that
        follows (:meth:`_close_displaced`).  The title put back is the
        prompt of the submit published before it
        (:attr:`RemoteTab.earlier_titles`), which is the latest again
        under the restore's stamp: its own answer, relayed after this
        one when the two were sent in the other order, takes that
        title back in turn.  When the submit is an earlier one, the
        submit published after it replaced a title that never stood,
        and is handed the title this one replaced.  Decided under the
        lock the displacement and a submit's publication
        (:meth:`_publish`) take.

        Args:
            tab: The stream that relayed the answer.
            tab_id: The tab the answer names (one of the stream's).
            prompt_id: The id the machine echoed ("" when it named none).
        """
        server = self._backend._agent_server
        registry = server.tab_registry
        restored = False
        with self._lock:
            latest = tab.displaced_titles.get(tab_id)
            if latest is None or tab_id not in self._tabs:
                return
            claims = [*tab.earlier_titles.get(tab_id, []), latest[:2]]
            ids = [claim[0] for claim in claims]
            if prompt_id not in ids:
                return
            at = ids.index(prompt_id)
            if at < len(claims) - 1:  # an earlier submit
                claims[at + 1] = (claims[at + 1][0], claims[at][1])
                del claims[at]
                tab.earlier_titles[tab_id] = claims[:-1]
                tab.displaced_titles[tab_id] = (*claims[-1], latest[2])
                return
            del tab.displaced_titles[tab_id]
            earlier = tab.earlier_titles.pop(tab_id, [])
            stamp = 0
            with registry._lock:  # the restore and the stamp it leaves: one step
                if registry.generation(tab_id) == latest[2]:
                    restored = bool(latest[1]) and registry.retitle_if_generation(
                        tab_id, latest[1], latest[2],
                    )
                    stamp = registry.generation(tab_id)
            if stamp and earlier:
                tab.displaced_titles[tab_id] = (*earlier.pop(), stamp)
                tab.earlier_titles[tab_id] = earlier
        if restored:
            registry.flush()  # with the locks free (:meth:`TabRegistry.flush`)
            server._publish_tabs_state()

    def settle_titles(self, tab: RemoteTab, tab_id: str, prompt_ids: list[Any]) -> None:
        """Forget the submits of *tab_id* published before one the machine named.

        Called by a tab's stream for a frame naming the prompts it is
        about (``promptIds``): the machine took each for a task or a
        message, or refused it, and none for the path of a file, so the
        title its submit published stands and no ``promptOpened`` takes
        it back.  The submits published before it
        (:attr:`RemoteTab.earlier_titles`) replaced titles that one
        covers for good: whatever their own answers tell, it is handed
        nothing, and they are forgotten.  The submit named stays,
        beneath the ones the machine has not answered yet: a tab
        remembers as many submits as it is owed answers, and one more.
        An older daemon names no prompt: the submits it took for tasks
        are owed their answers until the stream ends.

        Args:
            tab: The stream that relayed the frame.
            tab_id: The tab the frame names (one of the stream's).
            prompt_ids: The ids the machine named.
        """
        with self._lock:
            earlier = tab.earlier_titles.get(tab_id)
            if not earlier:
                return
            ids = [*(claim[0] for claim in earlier), tab.displaced_titles[tab_id][0]]
            named = max((at for at, i in enumerate(ids) if i in prompt_ids), default=0)
            del earlier[:named]

    def adopt(self, tab: RemoteTab, sub_tab_id: str) -> bool:
        """Map the sub-agent tab *sub_tab_id* a replay announced running to *tab*'s stream.

        The tab's binding is announced as a bound tab's is: the
        surfaces show the machine for the sub-agent tab too. Return False
        when the child was detached or a different stream owns it. Membership
        and mapping change together, before any announcement is delivered.
        The tab is closed by nothing kept from before
        (:meth:`_forget_closed`): its sub-agent runs, whatever end the
        loss of an earlier stream told here.
        """
        with self._lock, tab.lock:
            if (self._tabs.get(tab.tab_id) is not tab or tab.retired
                    or sub_tab_id in tab.revoked
                    or self._tabs.get(sub_tab_id) not in (None, tab)):
                return False
            self._forget_closed(sub_tab_id)
            if self._tabs.get(sub_tab_id) is not tab:
                self._tabs[sub_tab_id] = tab
                tab.tab_ids.add(sub_tab_id)
                tab.announced.pop(_sub_task_id(sub_tab_id), None)
                self._tell_machine(sub_tab_id, tab.machine.name)
            return True

    def end_sub_tab(self, tab: RemoteTab, done: dict[str, Any]) -> None:
        """End the sub-agent tab the machine's ``subagentDone`` *done* names on *tab*'s stream.

        The stream's other tabs announced for the ended task
        (:attr:`RemoteTab.children`) end with it: a page closes the tab
        showing the task a ``subagentDone`` names, and the machine does
        not end such a tab itself once a chat was opened in it there.
        Every client is told the end of each of those tabs, whichever
        replay *done* answered, and the tab leaves the stream and this
        daemon's tabs in the same critical section, announced as on no
        machine.  One end per tab, whichever of them the machine named
        first: what the surfaces are told and what is kept for the ones
        away (:attr:`RemoteTab.closed_tabs`) does not depend on the
        order the machine ends its views in.  Nothing is sent to the
        machine: its daemon ended its own views of the sub-agent.

        A tab that left is revoked (:meth:`RemoteTab._owns_sub_tab`), so
        neither the end the machine tells for it later, or repeats in
        every replay of the parent, nor an announcement or a resume in
        late touches what the tab shows by then.  The task stays the
        stream's: a page asking for the tab by name gets the end kept
        for it (:meth:`_resume`).

        Args:
            tab: The stream that relays the end.
            done: The ``subagentDone`` frame, without a replay's stamp;
                it names a tab other than the stream's bound one.
        """
        sub_tab_id, task_id = str(done.get("tab_id") or ""), str(done.get("task_id") or "")
        with self._lock, tab.lock:
            if tab.retired or not tab._ends_tab(sub_tab_id):
                return  # its tabs ended with the stream, or the tab shows something else since
            shown = [
                tid for tid, announcement in tab.children.items()
                if task_id and tid != tab.tab_id
                and str(json.loads(announcement).get("task_id") or "") == task_id
            ]
            for tid in dict.fromkeys([sub_tab_id, *shown]):
                frame = json.dumps({**done, "tab_id": tid})
                self.deliver("", frame, tid)
                tab.closed_tabs[tid] = frame
                tab.revoked.add(tid)
                tab.tab_ids.discard(tid)
                tab.children.pop(tid, None)
                tab.last_status.pop(tid, None)
                tab.announced.pop(_sub_task_id(tid), None)
                if self._tabs.get(tid) is tab:
                    del self._tabs[tid]
                    self._tell_machine(tid, "")

    def displace(self, tab: RemoteTab) -> None:
        """Displace the other tabs showing the chat *tab*'s stream just learnt it carries.

        A tab bound by a submit learns its chat from the run's first
        frame: the machine ran the task in the chat the tab already
        had there, which another tab here may show meanwhile (a resume
        of the chat).  The run's tab keeps the chat, as a local run's
        does when its task starts (:meth:`_displace_locked`).
        """
        with self._lock:
            displaced = self._displace_locked(tab)
        self._close_displaced(displaced)

    def _resume(self, tab_id: str, task_id: str, conn_id: str, cmd: dict[str, Any]) -> bool:
        """Route a ``resumeSession``: a machine's chat binds the tab, a sub-agent task's joins it.

        A resume naming a ``machine`` (a click on that machine's row of
        the History panel) binds the tab to the machine as a submit
        would and forwards the resume: the machine's daemon replays its
        chat into this tab, which stays bound, so the user reads and
        continues the chat here instead of in the machine's own web UI.
        The forwarded ``title`` names the tab meanwhile (the replay
        then sets it, as a local chat's would).  A resume of a
        sub-agent task joins its tab to the task's stream: the stream
        that announced the task (``new_tab``) or carries it as its own
        run, when the stream is one of the tab's user
        (:attr:`RemoteTab.user`).  The id of a task is no key to the
        stream of somebody else: such a resume is handled here, as one
        of a task this machine does not have, and its sender is told
        nothing of the machine.  A tab that left that stream (its
        sub-agent over, closed,
        or showing something else since) does not join it again: a
        page's own resume of the ``new_tab`` it was sent before, landing
        after the tab left, is consumed and changes nothing; it is
        answered with the end the tab left with, while that end is kept
        (:meth:`end_sub_tab`), so the page closes the tab it asked for.
        So is a resume of the sub-agent a tab is named after once the
        tab ended with its stream (:meth:`_end_stream`) and no stream
        announces the sub-agent: this daemon has nothing to show for
        it, and the end stays kept for the surfaces away.  A
        ``scoped`` resume of the chat a bound tab shows is the tab's
        own fetch of the transcript :meth:`replay_to` deferred (the
        client answering the ``replay_deferred`` offer when the user
        opens the tab): forwarded to the machine, the answer to that
        connection alone.  So is a ``scoped`` resume of the task a
        sub-agent tab on a stream is named after: the machine's replay
        of the parent offers that transcript too, with the sub-agent's
        chat, to a stream that never saw the sub-agent's ``new_tab``
        when the chat was opened here while it ran.  A ``scoped``
        resume of a chat a bound tab showed before (the offer it
        answers predates a click or a submit of another surface) is
        such a fetch too, answered with what the tab shows now
        (:meth:`_fetch`): it neither unbinds the tab nor switches the
        machine's back.  Any other resume into a bound tab, or one whose
        bind is still connecting, shows a local chat there: the tab is
        unbound (the bind stands down) and the resume handled here.  A
        sub-agent tab on a stream leaves it for a chat (``chatId``) the
        same way, but keeps it on a resume of another task the stream
        never saw: answered here with nothing running, while the
        sub-agent runs on.

        The folder and the model picked in the tab
        (:meth:`~kiss.server.tab_registry.TabRegistry.pick`) were picked
        for the chat it showed: a machine's chat that is another one
        drops them, as a local chat does in the registry itself (the
        entry of a bound tab names no chat, so the registry cannot
        tell).  A click overtaken between its bind and its turn to be
        sent changes nothing: its tab left the stream (closed, or
        showing a chat of this machine, whose picks stay), or another
        command titled the tab since (:attr:`RemoteTab.titled_by`).
        """
        machine_name = str(cmd.get("machine", "") or "")
        if machine_name:
            tab = self._bind(tab_id, machine_name, cmd, str(cmd.get("title", "") or ""))
            if tab is None:
                return True
            server = self._backend._agent_server
            # Recorded and sent as one step (:attr:`RemoteTab.navigation`):
            # the machine's tab ends on the chat recorded last.
            with tab.navigation:
                with self._lock:
                    if self._tabs.get(tab_id) is not tab or tab.titled_by is not cmd:
                        # Overtaken since its bind: the tab left the stream
                        # (closed, or showing a chat of this machine), or
                        # is titled after a later click or task.
                        return True
                    with tab.lock:
                        # The tab shows this chat, at this task, from here on
                        # (a later ``ready`` replays those); taken from the
                        # click, not from the replay it gets, which can cross a
                        # later submit on the socket.
                        chat_id = str(cmd.get("chatId") or cmd.get("id") or "")
                        another_chat = bool(chat_id) and chat_id != tab.chat_id
                        tab.chat_id = chat_id
                        tab.shown_task_id = str(cmd.get("taskId") or "")
                        if cmd.get("scoped") and conn_id:
                            tab.stamp_replay(cmd, conn_id)
                    # One tab per chat, as for a local chat: the tab that
                    # showed the chat is displaced in the critical section
                    # that claims it, so two resumes of the chat racing
                    # each other leave exactly one tab.
                    displaced = self._displace_locked(tab)
                    # While the tab is the stream's: what is picked in it
                    # later is picked for the chat it shows then.
                    unpicked = another_chat and server.tab_registry.pick(
                        tab_id, work_dir="", model="", save=False,
                    )
                self._close_displaced(displaced)
                if unpicked:
                    server.tab_registry.flush()  # with the router's lock free
                    server._publish_tabs_state()
                self._forward(tab, tab_id, cmd)
            return True
        ended: RemoteTab | None = None
        orphans: list[str] = []
        unjoined = False  # a sub-agent tab left its stream for a local chat
        user = self._backend._agent_server.tab_registry.user_of(tab_id)
        with self._lock:
            tab = next(
                (t for t in self._tabs.values()
                 if task_id and t.user == user
                 and (task_id in t.task_ids or task_id == t.task_id)),
                None,
            )
            if tab is not None:
                with tab.lock:
                    if tab_id in tab.revoked:
                        # The tab's leaving stands: see the docstring.
                        closing = tab.closed_tabs.get(tab_id)
                        if closing and conn_id:
                            self.deliver_to(conn_id, closing)
                        return True
            elif (task_id and task_id == _sub_task_id(tab_id)
                    and tab_id not in self._tabs and tab_id in self._closed_tabs):
                # The tab ended with its stream and no stream announces
                # its sub-agent: answered likewise, the end stays kept.
                if conn_id:
                    self.deliver_to(conn_id, self._closed_tabs[tab_id])
                return True
            previous = self._tabs.get(tab_id)
            own_fetch = False
            if tab is None and previous is not None and cmd.get("scoped") and conn_id:
                # The tab's own fetch of what it shows (the answer to a
                # deferred replay's offer): nothing to bind or unbind,
                # the machine replays it to this connection.  A bound
                # tab's names a chat (the one it shows, or showed when
                # the offer was made: :meth:`_fetch` tells); a
                # sub-agent tab on the stream shows the task its id
                # names, whatever chat the machine's offer, and so the
                # fetch, names with it.
                if previous.tab_id == tab_id:
                    own_fetch = bool(cmd.get("chatId") or cmd.get("id"))
                else:
                    own_fetch = bool(task_id) and task_id == _sub_task_id(tab_id)
            if own_fetch:
                tab = previous
            elif tab is None:
                # A local chat shows in the tab: it leaves its own stream,
                # and a bind still connecting for it stands down, as on a
                # closeTab or newChat (both counted by _detach).  A
                # sub-agent tab leaves its parent's stream for a chat
                # only (shown here whatever this daemon has of it); the
                # stream's frames for the tab would land in that chat.
                if previous is None or previous.tab_id == tab_id or cmd.get("chatId"):
                    ended, orphans = self._detach(tab_id)
                    unjoined = previous is not None and previous.tab_id != tab_id
            else:
                # One stream per tab: a tab bound to a machine, or on
                # another run's stream, leaves it (its own stream ends)
                # before it joins the task's stream.
                if previous is not None and previous is not tab:
                    ended, orphans = self._detach(tab_id)
                self._tabs[tab_id] = tab
                self._forget_closed(tab_id)
                with tab.lock:
                    tab.tab_ids.add(tab_id)
                    tab.task_ids.add(task_id)
                    tab.announced.pop(task_id, None)
                    # The tab is the stream's machine's from here on (a
                    # sub-agent tab joining its parent's stream, or a
                    # root tab moved to another): told before its
                    # transcript, as a bound tab's binding precedes its
                    # frames, so the bottom strip's drop-down shows the
                    # machine for the sub-agent tab as for its parent.
                    # Delivered under the stream's lock that just made
                    # the tab one of its own: a frame of the tab already
                    # on the stream (the ``replay_deferred`` offer of a
                    # sub-agent, which a history click's replay
                    # sends to every window after the parent's) is
                    # relayed under that lock too, so it follows the
                    # binding instead of landing in the gap before an
                    # announcement made after the locks were released.
                    # To every client of the tab's user, as
                    # :meth:`_announce` sends it.
                    self._tell_machine(tab_id, tab.machine.name)
        if own_fetch and tab is not None:
            self._fetch(tab, tab_id, conn_id, cmd)
            return True
        if ended is not None:
            self._end_stream(ended, orphans)
        if tab is None:
            if unjoined:
                # This machine's from here on: told before the local
                # chat's transcript, as a bound tab's unbinding is.
                self._announce(tab_id, None)
            return False
        # Sent as a step of the stream's (:attr:`RemoteTab.navigation`),
        # while the tab is still on it: the machine was told to close a
        # tab that another page closed since it joined, and this resume
        # would open it there again.  Its answer is routed only once it
        # is sent: no machine ends the replay of a resume it never got.
        with tab.navigation:
            with tab.lock:
                if not tab.has(tab_id):
                    return True
                if conn_id:
                    tab.stamp_replay(cmd, conn_id)
            self._forward(tab, tab_id, cmd)
        return True

    def _fetch(self, tab: RemoteTab, tab_id: str, conn_id: str, cmd: dict[str, Any]) -> None:
        """Forward *cmd*, *tab_id*'s own fetch of what it shows, answered to *conn_id* alone.

        A sub-agent tab's is forwarded as it is.  The root tab's reads
        the tab, as a scoped resume of a local chat does, while the
        machine takes a forwarded resume as navigation.  So a page's
        (its answer to a ``replay_deferred`` offer) is sent as a step
        of the stream's (:attr:`RemoteTab.navigation`), naming the chat
        and the task the tab shows by then: the offer may predate a
        click or a submit of another surface, and a fetch of the view
        it named would switch the machine's tab back, or unbind the tab
        when taken for a resume of a local chat.  A reconnecting API
        caller's (``recovery``) names its run, for which the machine
        publishes nothing: sent as it is while the tab shows the run's
        chat.  A tab that left the stream meanwhile, shows no chat yet,
        or no longer the caller's, has nothing to send: the fetch
        changes nothing.
        """
        with tab.navigation:
            with tab.lock:
                if not tab.has(tab_id):
                    return
                if tab_id == tab.tab_id:
                    if cmd.get("recovery"):
                        if str(cmd.get("chatId") or cmd.get("id") or "") != tab.chat_id:
                            return
                    elif not tab.name_view(cmd):
                        return
                tab.stamp_replay(cmd, conn_id)
            self._forward(tab, tab_id, cmd)

    def _is_tab_of(self, tab_id: str, user: str) -> bool:
        """Whether the chat tab *tab_id* is *user*'s (``""``: the owner of this machine)."""
        return bool(self._backend._agent_server.tab_registry.user_of(tab_id) == user)

    def replay_bindings(self, conn_id: str, user: str = "") -> None:
        """Tell *conn_id*, whose ``ready`` is being answered, which machine every tab is on.

        One ``tabMachines`` frame names every binding of a tab of the
        connection's user: a
        bound tab's and the sub-agent tabs' on its stream
        (:attr:`RemoteTab.tab_ids`).  A page keeps its bindings through
        an outage, so one it holds that is not named ended while the
        page was away (another surface ran a task of this machine in
        the tab, the machine was lost): the page drops it, and ends
        where a freshly loaded one starts.  The frame goes out under
        the lock every later change is announced under
        (:meth:`_announce`), so the two reach the client in the order
        they happened, and before any transcript of the ``ready``, a
        local chat's included: a transcript's file links are checked
        on the machine its tab is bound to.

        A registry tab on no chat and no stream (a new chat, a tab
        whose machine was lost) has no replay to carry its run state,
        so it is told here: a page that was away when such a tab
        stopped does not keep it spinning.  A tab a stream has is the
        stream's to tell (:meth:`replay_to` sends the last ``status``
        it relayed): a ``running:false`` from here would be followed
        by the stream's ``running:true``, which the page reads as a
        run that just started.  The registry is read in the
        ``_state_lock`` section that sends these statuses: a history
        click that binds such a tab to a running chat meanwhile
        publishes the binding before it sends ``running:true`` under
        that lock, so the tab is either skipped here or told idle
        before the click's status, never after it (the connecting page
        would show the running chat with no spinner).

        Args:
            conn_id: The connection that sent the ``ready``.
            user: The connection's user: a guest's address, ``""`` for
                the owner of this machine.
        """
        server = self._backend._agent_server
        with self._lock:
            machines = {
                tab_id: tab.machine.name
                for tab_id, tab in self._tabs.items()
                # A stream carrying a local task's sub-agent run has no
                # tab of its own, only the sub-agent tabs that joined it.
                if (tab_id != tab.tab_id or not tab.subagent) and self._is_tab_of(tab_id, user)
            }
            self.deliver_to(conn_id, json.dumps({"type": "tabMachines", "machines": machines}))
            with server._state_lock:
                for entry in server.tab_registry.snapshot(user):
                    if not entry["chatId"] and entry["tabId"] not in self._tabs:
                        server._broadcast_replay_status(entry["tabId"], {"connId": conn_id})

    def replay_to(
        self, conn_id: str, shown_tab_id: str = "", lazy: bool = False, user: str = "",
    ) -> None:
        """Replay the bound tab *conn_id* shows to it; offer every other bound tab of its user.

        A tab of another user is neither replayed, offered nor ended
        here: the connection was told none of that user's tabs.

        Called after a client's ``ready`` was handled, so the client has
        the tabs (the ``tabs_state`` snapshot) and their bindings
        (:meth:`replay_bindings`) before their transcripts arrive: a
        replayed transcript (and the ``openSubagentTab`` it carries for
        a sub-agent tab the stream already knows, which announces
        nothing) never reaches the client ahead of the binding its file
        links are checked on.  A stream carrying a sub-agent run of a
        local task has no tab of its own to replay: the client gets the
        run's ``new_tab`` again (if it is still running and its tab has
        not left the stream) and opens and resumes the nested tab itself.

        Only the tab the client is looking at (*shown_tab_id*, the
        ``ready``'s ``tabId``) gets its transcript, as a local tab does
        (``web_server._handle_ready``).  Every other bound tab is
        deferred the same way: the client gets the tab's running state
        (the last ``status`` the stream relayed for it,
        :attr:`RemoteTab.last_status`) and a ``replay_deferred`` offer,
        and asks for the transcript with a ``scoped`` ``resumeSession``
        when the user opens the tab (:meth:`_resume` forwards it to the
        machine).  The sub-agents that finished on the stream end again
        (:attr:`RemoteTab.closed_tabs`), shown tab or not: a page that
        was away when the child finished still has its tab, and the end
        the machine repeats in its replay of the parent is not relayed
        for a tab that left the stream.  So do, last, the tabs of the streams
        that retired (:meth:`_keep_closed`): a stream retiring during
        this replay has left its own there by then.
        Replaying every bound tab used to send each
        connecting page every machine's transcripts, sub-agents
        included (megabytes, ahead of the page's CHATS rows on a slow
        link), for tabs the user may never open.

        Args:
            conn_id: The connection that sent the ``ready``.
            shown_tab_id: The tab it shows (``""`` for none).
            lazy: The page loads transcripts in pieces (the ``ready``'s
                ``lazy``): the machine is asked for a lazy replay.
            user: The connection's user: a guest's address, ``""`` for
                the owner of this machine.
        """
        with self._lock:
            tabs = {tab.tab_id: tab for tab in self._tabs.values()}
        for tab_id, tab in tabs.items():
            with tab.lock:
                if tab.retired:
                    continue
                # The run's tab that left the stream (closed, or showing
                # something else since) is not announced again.
                if (tab.subagent and tab.spawn
                        and _sub_tab_id(json.loads(tab.spawn)) not in tab.revoked
                        and self._is_tab_of(_sub_tab_id(json.loads(tab.spawn)), user)):
                    self.deliver_to(conn_id, tab.spawn)
                if tab_id != shown_tab_id:
                    for child, announcement in tab.children.items():
                        if not self._is_tab_of(child, user):
                            continue
                        self.deliver_to(conn_id, announcement)
                        status = tab.last_status.get(child)
                        if status:
                            self.deliver_to(conn_id, status)
                for closed, closing in tab.closed_tabs.items():
                    if self._is_tab_of(closed, user):
                        self.deliver_to(conn_id, closing)
            if tab.subagent or not self._is_tab_of(tab_id, user):
                continue
            if tab_id != shown_tab_id:
                with tab.lock:
                    if tab.chat_id and not tab.retired:
                        status = tab.last_status.get(tab_id)
                        if status:
                            self.deliver_to(conn_id, status)
                        self.deliver_to(
                            conn_id,
                            _replay_deferred_frame(tab_id, tab.chat_id, tab.shown_task_id),
                        )
                continue
            resume: dict[str, Any] = {"type": "resumeSession", "tabId": tab_id}
            if lazy:
                resume["lazy"] = True
            # What the tab shows is read and its replay sent as one step
            # (:attr:`RemoteTab.navigation`): the machine takes the replay
            # as navigation, and one sent after a click it predates would
            # switch the machine's tab back to the chat the click left;
            # one sent after the tab's close would open it there again.
            with tab.navigation:
                with tab.lock:
                    if not tab.has(tab_id) or not tab.name_view(resume):
                        continue
                    tab.stamp_replay(resume, conn_id)
                try:
                    tab.send(resume)
                except MachineError:
                    pass
        with self._lock:
            for closed, closing in self._closed_tabs.items():
                if self._is_tab_of(closed, user):
                    self.deliver_to(conn_id, closing)

    def _announce(self, tab_id: str, tab: RemoteTab | None) -> None:
        """Tell the clients of *tab_id*'s user that it is bound to *tab*'s machine (None: to none).

        Under the lock, and only while the registry still says so: the
        announcement of a binding that changed again meanwhile (an
        unbind under a bind still announcing, a re-bind under an
        unbind) is dropped, as the later change announced its own, so
        no client ends on a binding the registry does not have.  The
        views learn of a binding as the registry changes (:meth:`_bind`,
        :meth:`_retire`), not here: a bind that finds the tab registered
        by another must find its stream wanted already.

        A binding is a registry event, as ``new_tab`` and
        ``subagentDone`` are: every local peer and every browser of
        the tab's user gets it, whatever tabs it addressed so far (a
        surface shows the machine of every tab of its user, and a peer
        that addresses the tab later must already hold the binding
        when the tab's frames start reaching it).
        """
        with self._lock:
            if self._tabs.get(tab_id) is not tab:
                return
            self._tell_machine(tab_id, tab.machine.name if tab is not None else "")

    def _tell_machine(self, tab_id: str, machine_name: str) -> None:
        """Tell the clients of *tab_id*'s user that the tab is on *machine_name* (``""``: none)."""
        self.deliver("", _tab_machine_frame(tab_id, machine_name), tab_id)

    def rename_machine(self, name: str, new_name: str) -> None:
        """The registered machine *name* is called *new_name* now: its tabs stay bound to it.

        Every stream to the machine carries the registration under its
        new name, so the next command of a tab (which names the machine
        as the registry does) finds the tab bound to it and keeps the
        stream (:meth:`_bind`), and the clients of each of its tabs are
        told the binding's new name.  The views follow
        (:meth:`RemoteViews.rename_machine`).
        """
        with self._lock:
            # A stream is listed under the id of each of its tabs.
            tab_ids = [tab_id for tab_id, tab in self._tabs.items() if tab.machine.name == name]
            for tab_id in tab_ids:
                tab = self._tabs[tab_id]
                tab.machine = replace(tab.machine, name=new_name)
                self._tell_machine(tab_id, new_name)
        self._views.rename_machine(name, new_name)

    def deliver(self, tab_id: str, text: str, about: str = "") -> None:
        """Send one frame of the remote daemon, stamped with *tab_id*, to every client.

        Of the browsers, those of the user whose tab the frame is for
        get it (``WebPrinter._send_to_ws_clients``).

        Args:
            tab_id: The tab the frame is stamped with, ``""`` for a
                global frame.
            text: The frame.
            about: The tab a global frame names in a field of its own
                (``""``: none, the frame goes to every browser).
        """
        self._backend._printer._send_to_ws_clients(text, tab_id, about)

    def deliver_to(self, conn_id: str, text: str) -> None:
        """Send one frame of the remote daemon to the connection *conn_id* only."""
        self._backend._printer._send_to_conn(conn_id, text)

    def dropped(self, tab: RemoteTab, lost: bool) -> None:
        """A stream ended: forget its tabs, and when it was *lost* end the tab's task.

        The tab's run is refused (the surfaces show the loss; the
        terminal status names the machine as ``lost``, as the task may
        still be running there) and the stream finished off as an
        unbound one is (:meth:`_end_stream`: its sub-agent tabs end
        too).  A stream already retired (replaced, unbound) is nobody's
        loss.
        """
        with self._lock:
            # Retired even when not (or no longer) registered: a stream
            # lost while _bind is still about to register it must not be
            # installed; _bind checks the flag.
            registered = self._tabs.get(tab.tab_id) is tab
            tab_ids = self._retire(tab)
            if lost and registered:
                self._backend._agent_server._refuse_run(
                    tab.tab_id,
                    f"lost the connection to {tab.machine.name}",
                    lost=tab.machine.name,
                )
        if lost and registered:
            self._end_stream(tab, tab_ids)

    def close_all(self) -> None:
        """Close every stream (daemon shutdown); a bind still connecting stands down."""
        with self._lock:
            self._closing = True
            tabs = list({id(t): t for t in self._tabs.values()}.values())
            for tab in tabs:
                self._retire(tab)
        for tab in tabs:
            tab.close()


def _tab_machine_frame(tab_id: str, machine_name: str) -> str:
    """The ``tabMachine`` frame announcing *tab_id*'s binding."""
    return json.dumps({"type": "tabMachine", "tabId": tab_id, "machine": machine_name})


def _without_replay_id(msg: dict[str, Any]) -> dict[str, Any]:
    """*msg* without the ``replayId`` stamp of the replay it came in."""
    return {key: value for key, value in msg.items() if key != "replayId"}


def _replay_deferred_frame(tab_id: str, chat_id: str, task_id: str) -> str:
    """The ``replay_deferred`` offer for *tab_id*, as the daemon makes it for a local tab.

    The client answers it with a ``scoped`` ``resumeSession`` of the
    chat (and task) when the user opens the tab
    (:meth:`RemoteTabs._resume` forwards that one to the machine).
    """
    return json.dumps({
        "type": "replay_deferred", "tabId": tab_id, "chatId": chat_id, "taskId": task_id,
    })


def _sub_tab_id(new_tab: dict[str, Any]) -> str:
    """The tab the surfaces open for the sub-agent a ``new_tab`` frame announces.

    ``{parent_tab_id}__sub_{task_id}``, as the webapp derives it (and
    as the daemon names a sub-agent's tab when it replays its chat).
    """
    return f"{new_tab.get('parent_tab_id') or 'task'}__sub_{new_tab.get('task_id') or ''}"


def _sub_task_id(tab_id: str) -> str:
    """The task id a ``{parent}__sub_{task_id}`` tab id names ("" for any other id)."""
    return tab_id.rpartition("__sub_")[2] if "__sub_" in tab_id else ""
