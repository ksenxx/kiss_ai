# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Two-tab cross-interference tests with real LLM calls.

Drives two :class:`AgentServer` ``_cmd_run`` invocations concurrently
against a real local HTTP server that speaks the OpenAI chat-completion
protocol (:class:`StandInModelServer`, so :class:`ChatSorcarAgent` runs
unmodified — same printer, broadcast, recording, persistence, and
subscriber routing as in production).  Each tab's first model call is
held until the peer's first call has arrived, so the two runs really
overlap.  Every payload the printer would put on the wire is captured
with the tab it is sent to (:class:`WirePrinter`), and the tests
assert that the two tabs cannot pollute each other's UI, usage
totals, task-end events, or queued-answer routing.

Which task belongs to which tab is derived from the model's side, not
from the stamps under test: each tab's model call answers with a
summary naming its tab, so the ``result`` carrying that summary names
the task of that tab.

Hypotheses (each verified by one test method):

* **H1 — no display event leaks to another destination.**  Every
  display event must be stamped with, and sent to, one of the two tabs:
  one without a ``tabId`` (or with the empty stamp of a global event)
  would land in whichever tab is active on the frontend.

* **H2 — per-tab fan-out is strict.**  Every payload that carries a
  ``taskId`` must carry the ``tabId`` of the tab that *owns* that task
  and be sent to that tab.

* **H3 — per-tab usage totals are the task's own.**  The two tabs'
  model calls report different usage (15 and 150 tokens), so the
  ``result`` of each tab must report its task's banked spend plus
  exactly its own call's tokens, step and cost.

* **H4 — ``task_done`` carries the owning ``tabId``.**  The
  end-of-task lifecycle event must be tagged with the originating tab
  so that the frontend's "Running …" / "Xm Ys" label flips on the
  right tab only.

* **H5 — ``ask_user_question`` answers do not cross tabs.**  Each
  agent's next model call carries its own tab's answer, not the
  peer's.
"""

from __future__ import annotations

import json
import threading
import time
import unittest
from concurrent.futures import Future
from functools import partial
from typing import Any

import kiss.core.user_config as vc
from kiss.server import agent_state
from kiss.server.json_printer import _DISPLAY_EVENT_TYPES
from kiss.server.server import AgentServer
from kiss.server.web_server import Payload
from kiss.tests.server.conftest import init_repo, stop_task
from kiss.tests.server.parallel_agent_harness import (
    STANDIN_MODEL,
    IsolatedKissHome,
    StandInModelServer,
    finish_response,
    history_rows,
    join_task_threads,
    request_text,
    tool_call_response,
)
from kiss.tests.server.wire_printer import WirePrinter

_PROMPTS = {"tabA": "tab A prompt", "tabB": "tab B prompt"}
_PEER = {"tabA": "tabB", "tabB": "tabA"}
# Different per tab, so a total holding the peer's call (or both) cannot match.
_USAGE = {
    "tabA": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    "tabB": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
}


def _tab_of(request: dict[str, Any]) -> str:
    """Return the tab whose prompt the chat-completions *request* carries."""
    return "tabA" if _PROMPTS["tabA"] in request_text(request) else "tabB"


def _summary(tab: str) -> str:
    """The ``finish`` summary of *tab*'s model call."""
    return f"summary of {tab}"


def _tab_task_thread(tab_id: str) -> threading.Thread | None:
    """Return the task thread of the state launched from *tab_id*.

    ``_cmd_run`` registers a server-owned :class:`AgentState` (with its
    ``task_thread`` installed) before returning.  Returns ``None``
    when the task already finished and cleared its thread.
    """
    with agent_state.STATE_LOCK:
        state = agent_state.find_by_tab(tab_id)
        return state.task_thread if state is not None else None


class _RoutingWirePrinter(WirePrinter):
    """A :class:`WirePrinter` that records each payload with the tab it is sent to.

    :attr:`sent` pairs every payload with the destination
    ``broadcast`` hands the client fan-out (its ``tab_id``, or the
    ``about`` tab of an unstamped one), so a test sees where a payload
    goes, not just how it is stamped.
    """

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[tuple[str, dict[str, Any]]] = []

    def _send_to_ws_clients(self, data: Payload, tab_id: str = "", about: str = "") -> None:
        """Record *data* (a replay slot once it is filled) with its destination."""
        if isinstance(data, str):
            self._deliver(tab_id or about, data)
        else:
            data.add_done_callback(partial(self._deliver_slot, tab_id or about))

    def _deliver_slot(self, destination: str, slot: Future[str]) -> None:
        if not slot.cancelled():
            self._deliver(destination, slot.result())

    def _deliver(self, destination: str, data: str) -> None:
        with self._wire_lock:
            self.sent.append((destination, json.loads(data)))


class _TwoTabFixture(unittest.TestCase):
    """An isolated home, two git work dirs, a stand-in model and a capturing server.

    Every resource is released by its own cleanup, registered as it is
    acquired: the tasks are stopped and joined first, then the model
    server stops, then the home (history DB, config, repositories) is
    restored and deleted.  :meth:`_respond` scripts the model.
    """

    def setUp(self) -> None:
        home = IsolatedKissHome(prefix="kiss-2tab-")
        self.addCleanup(home.cleanup)
        self.work = {"tabA": home.repo, "tabB": home.tmpdir / "repoB"}
        init_repo(self.work["tabB"])
        self.arrived = {tab: threading.Event() for tab in _PROMPTS}
        self.overlapped: dict[str, bool] = {}
        model = StandInModelServer(self._respond)
        self.addCleanup(model.stop)
        vc.save_config({
            "custom_endpoint": model.url,
            "custom_api_key": "kiss-test-key",
            "auto_commit_mode": False,
            "max_budget": 100,
            "use_web_browser": False,
        })
        self.printer = _RoutingWirePrinter()
        self.server = AgentServer(printer=self.printer)
        self.addCleanup(self._stop_tasks)

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        """Finish at once, after both tabs' first calls met, with the tab's own usage."""
        tab = _tab_of(request)
        if not self.arrived[tab].is_set():
            self.arrived[tab].set()
            self.overlapped[tab] = self.arrived[_PEER[tab]].wait(60)
        body = finish_response(_summary(tab))
        body["usage"] = _USAGE[tab]
        return body

    def _stop_tasks(self) -> None:
        """Release any held model call, stop every live task and join them all."""
        for event in self.arrived.values():
            event.set()
        for state in agent_state.snapshot():
            thread = state.task_thread
            if thread is not None and thread.is_alive():
                stop_task(self.server, state.tab_id)
        self.assertEqual(join_task_threads(60.0), [], "a task did not stop")

    def _command(self, tab: str) -> dict[str, Any]:
        """The ``run`` command *tab* submits (memory off: the run stays on loopback)."""
        return {
            "tabId": tab,
            "prompt": _PROMPTS[tab],
            "model": STANDIN_MODEL,
            "workDir": str(self.work[tab]),
            "useWorktree": False,
            "isParallel": False,
            "autoCommit": False,
            "useMemory": False,
        }

    def _join(self, threads: list[threading.Thread | None]) -> None:
        """Join every task thread of *threads* that had not ended when it was looked up."""
        for thread in threads:
            if thread is not None:
                thread.join(timeout=60)
                self.assertFalse(thread.is_alive(), "a task hung")

    def _run_two_tasks(self) -> None:
        """Run both tabs' tasks at once through ``_cmd_run`` and join them.

        Uses ``_cmd_run`` (production entry point) so the full
        ``_run_task`` lifecycle runs unmodified.  Tab A's first model
        call is held until tab B's arrives, so its thread is still live
        when looked up and the two runs overlap.
        """
        self.server._cmd_run(self._command("tabA"))
        thread_a = _tab_task_thread("tabA")
        self.server._cmd_run(self._command("tabB"))
        self._join([thread_a, _tab_task_thread("tabB")])
        self.assertIsNotNone(thread_a)
        self.assertEqual(self.overlapped, {"tabA": True, "tabB": True}, "the runs overlapped")

    def _sent(self) -> list[tuple[str, dict[str, Any]]]:
        """A copy of every (destination, payload) pair captured so far."""
        with self.printer._wire_lock:
            return [(to, dict(e)) for to, e in self.printer.sent]

    def _wire(self) -> list[dict[str, Any]]:
        """A copy of every payload captured so far."""
        return [e for _, e in self._sent()]

    def _events(self, event_type: str, tab_id: str) -> list[dict[str, Any]]:
        """Return the payloads of *event_type* stamped with and sent to *tab_id*."""
        return [
            e for to, e in self._sent()
            if e.get("type") == event_type and to == tab_id and e.get("tabId") == tab_id
        ]

    def _task_owners(self) -> dict[str, str]:
        """Map each task id to its tab by the summary its model call returned."""
        owners = {
            str(e["taskId"]): tab
            for e in self._wire()
            if e.get("type") == "result"
            for tab in _PROMPTS
            if _summary(tab) in json.dumps(e)
        }
        self.assertEqual(sorted(owners.values()), ["tabA", "tabB"], f"owners: {owners}")
        return owners


class TestTwoTabRealLLMNoCrossTabLeak(_TwoTabFixture):
    """H1 — no display event leaks to a third destination while two tabs run."""

    def test_no_untagged_content_event_during_two_concurrent_real_runs(self) -> None:
        """Every display event of the two runs is stamped with one of their tabs."""
        self._run_two_tasks()

        self.assertTrue(self._events("result", "tabA"))
        self.assertTrue(self._events("result", "tabB"))
        leaked = [
            (to, e) for to, e in self._sent()
            if e.get("type") in _DISPLAY_EVENT_TYPES
            and not (e.get("tabId") in _PROMPTS and to == e["tabId"])
        ]
        self.assertEqual(
            leaked, [],
            "Display event(s) of two concurrent runs went to no tab or to every "
            "tab; they would render into whichever tab is active on the frontend.",
        )


class TestTwoTabRealLLMPerTabFanout(_TwoTabFixture):
    """H2 — each task's stamped fan-out copies go only to its owning tab."""

    def test_task_id_only_ever_paired_with_owning_tab_id(self) -> None:
        """Every payload carrying a task's ``taskId`` is stamped with and sent to its tab."""
        self._run_two_tasks()

        owners = self._task_owners()
        crossed = [
            (to, e) for to, e in self._sent()
            if e.get("taskId") and {e.get("tabId"), to} != {owners.get(str(e["taskId"]))}
        ]
        self.assertEqual(crossed, [], "a task's payload went to another tab than its own")


class TestTwoTabRealLLMTaskDoneRoutedToOwningTab(_TwoTabFixture):
    """H4 — ``task_done`` lifecycle events carry the owning ``tabId``."""

    def test_each_tab_receives_its_own_task_done(self) -> None:
        """Each tab receives exactly one ``task_done``: the one of its own task.

        The frontend uses ``task_done`` to flip the "Running …" header
        of the chat page to the time the task took.  Mis-routing would
        either leave a running task labelled "Running …" forever or
        flip the wrong tab's label.
        """
        self._run_two_tasks()

        owners = self._task_owners()
        chat_owners = {row["chat_id"]: owners[row["id"]] for row in history_rows()}
        all_done = [e for e in self._wire() if e.get("type") == "task_done"]
        self.assertEqual(len(all_done), 2, f"task_done events: {all_done!r}")
        for tab in _PROMPTS:
            done = self._events("task_done", tab)
            self.assertEqual(len(done), 1, f"task_done events of {tab}: {done!r}")
            self.assertEqual(chat_owners[done[0]["chatId"]], tab)


class TestTwoTabRealLLMUsageNotDoubleCounted(_TwoTabFixture):
    """H3 — per-tab ``result`` totals are the tab's own."""

    def test_per_tab_result_totals_are_scoped(self) -> None:
        """Each tab's ``result`` is its task's banked spend plus its own model call.

        The banked part is what the task spent before its first step,
        as the step's ``usage_info`` stamps it (``banked``: cost,
        tokens, steps).  The two tabs' calls report 15 and 150 tokens,
        so a total that took the peer's usage, or summed both, cannot
        match.
        """
        self._run_two_tasks()

        costs = {}
        for tab in _PROMPTS:
            calls = self._events("llm_call", tab)
            self.assertEqual(len(calls), 1, f"llm_call events of {tab}: {calls!r}")
            self.assertEqual(calls[0]["input_tokens"] + calls[0]["output_tokens"],
                             _USAGE[tab]["total_tokens"], tab)
            costs[tab] = float(calls[0]["cost"])
            steps = [e for e in self._events("usage_info", tab) if "banked" in e]
            self.assertEqual(len(steps), 1, f"per-step usage_info of {tab}: {steps!r}")
            banked_cost, banked_tokens, banked_steps = steps[0]["banked"]
            results = self._events("result", tab)
            self.assertEqual(len(results), 1, f"result events of {tab}: {results!r}")
            result = results[0]
            self.assertEqual(
                result["total_tokens"], banked_tokens + _USAGE[tab]["total_tokens"], tab,
            )
            self.assertEqual(result["step_count"], banked_steps + 1, tab)
            self.assertAlmostEqual(result["cost_usd"], banked_cost + costs[tab], msg=tab)
        self.assertNotAlmostEqual(costs["tabA"], costs["tabB"])


class TestTwoTabRealLLMAskUserAnswerRouting(_TwoTabFixture):
    """H5 — concurrent ``ask_user_question`` answers don't cross tabs.

    The stand-in model first asks a question naming the tab, and
    finishes once the request carries an answer, recording that
    follow-up request.  Each agent's follow-up must contain only its
    own answer — never the peer's.
    """

    def setUp(self) -> None:
        self.followups: dict[str, list[str]] = {tab: [] for tab in _PROMPTS}
        self.followups_lock = threading.Lock()
        super().setUp()

    def _respond(self, request: dict[str, Any]) -> dict[str, Any]:
        """Ask the tab's question first; finish once the history carries an answer."""
        tab = _tab_of(request)
        text = request_text(request)
        if "ANSWER_" not in text:
            return tool_call_response(
                "ask_user_question", {"question": f"What is your answer for {tab}?"},
            )
        with self.followups_lock:
            self.followups[tab].append(text)
        return finish_response(_summary(tab))

    def _wait_for_askuser(self, tab_id: str, timeout: float = 60.0) -> dict[str, Any]:
        """Block until an ``askUser`` event for *tab_id* is captured.

        The *timeout* only bounds a hang: two agents take 10 s to their
        first question on a machine running a hundred test processes.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            asked = self._events("askUser", tab_id)
            if asked:
                return asked[0]
            time.sleep(0.01)
        raise AssertionError(f"askUser for {tab_id!r} did not arrive within {timeout}s")

    def test_each_tab_answer_routes_to_its_own_agent(self) -> None:
        """Answer ``ANSWER_A`` on tabA and ``ANSWER_B`` on tabB while both agents wait.

        Each agent's resumed request to the model, and its tab's
        ``tool_result`` stream, carry only its own answer.  If the
        printer's per-task routing got crossed, an ``ANSWER_B`` could
        wake up tabA's agent (or vice versa) — corrupting the next
        model call's chat history.
        """
        self.server._cmd_run(self._command("tabA"))
        self.server._cmd_run(self._command("tabB"))
        self.assertIn("tabA", self._wait_for_askuser("tabA").get("question", ""))
        self.assertIn("tabB", self._wait_for_askuser("tabB").get("question", ""))
        threads = [_tab_task_thread("tabA"), _tab_task_thread("tabB")]
        self.assertNotIn(None, threads, "both tasks wait for their answers")

        self.server._cmd_user_answer({"tabId": "tabA", "answer": "ANSWER_A"})
        self.server._cmd_user_answer({"tabId": "tabB", "answer": "ANSWER_B"})
        self._join(threads)

        answers = {"tabA": "ANSWER_A", "tabB": "ANSWER_B"}
        for tab, answer in answers.items():
            peer_answer = answers[_PEER[tab]]
            self.assertEqual(len(self._events("task_done", tab)), 1, tab)
            with self.followups_lock:
                followups = list(self.followups[tab])
            self.assertEqual(len(followups), 1, f"{tab}'s follow-up requests: {followups}")
            self.assertIn(answer, followups[0])
            self.assertNotIn(peer_answer, followups[0], f"{tab}'s history has the peer's answer")
            results = json.dumps(self._events("tool_result", tab))
            self.assertIn(answer, results)
            self.assertNotIn(peer_answer, results, f"{tab}'s tool_result has the peer's answer")


if __name__ == "__main__":  # pragma: no cover — module run as script
    unittest.main()
