# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Reproduces cross-tab chat pollution between two concurrently running tasks.

Symptom (as reported): "the contents of one tab chat can pollute the
chat of another running task in a different tab."

Mechanism
---------
The server owns a single :class:`WebPrinter`.  Every event the agent
emits is routed by ``task_id``: ``WebPrinter.broadcast`` injects the
agent thread's thread-local ``task_id`` and fans the event out *only*
to the tabs subscribed to that task (each copy stamped with its own
``tabId``).  Events that carry an explicit ``tabId`` are "system"
events sent verbatim.  But an event with **neither** an explicit
``tabId`` **nor** a resolvable thread-local ``task_id`` falls into the
"global" branch and is broadcast *verbatim to every connected client*
(no ``tabId``).  The frontend renders any ``tabId``-less event into
whichever tab is currently active (``main.js`` default case:
``if (ev.tabId !== undefined && ev.tabId !== activeTabId) ...`` only
diverts events that *carry* a foreign ``tabId``).  So a ``tabId``-less
content event emitted while task A runs shows up inside whatever tab
the user is currently viewing — including a *different* tab that is
running task B.  That is the cross-tab pollution.

Real trigger
------------
``TaskRunnerMixin._run_task_inner`` emits a ``result`` panel for the
"No model available" / unknown-model case **before**
``ChatSorcarAgent.run`` sets the thread-local ``task_id``.  On the task
thread at that point the printer's thread-local ``task_id`` is unset,
so the ``result`` is broadcast globally and pollutes whichever tab the
user is viewing.

This test uses the real :class:`WebPrinter` (no mocks of the
broadcast/fan-out/subscription logic) and the real
:class:`AgentServer` task lifecycle.
"""

from __future__ import annotations

import pytest

from kiss.server import agent_state
from kiss.server.agent_state import AgentState
from kiss.server.server import AgentServer
from kiss.tests.server.wire_printer import WirePrinter

_CONTENT_EVENT_TYPES = frozenset({
    "result", "text_delta", "text_end", "thinking_start", "thinking_delta",
    "thinking_end", "tool_call", "tool_result", "system_output",
    "system_prompt", "prompt", "usage_info", "clear",
})


@pytest.mark.usefixtures("clean_registry")
def test_no_model_run_sends_nothing_unscoped_while_another_tab_runs() -> None:
    """A no-model run of ``tabA`` scopes its ``result`` to ``tabA`` and leaks no content.

    ``tabB`` is running an unrelated task (subscribed to its event
    stream).  The real ``_run_task_inner`` runs for ``tabA`` with an
    unknown model, so it takes the "No model available" branch and
    returns before any agent, and thus any thread-local ``task_id``,
    is set.  Every ``result`` it emits must carry ``tabId`` ``tabA``,
    and no chat-content event may take ``broadcast``'s global path (no
    ``tabId``), which the frontend would render into ``tabB``'s chat.
    """
    printer = WirePrinter()
    server = AgentServer(printer=printer)
    printer.subscribe_tab("200", "tabB")
    agent_state.register(AgentState(
        "200", tab_id="tabB", server_owned=True, is_task_active=True,
    ))

    server._run_task_inner({
        "tabId": "tabA",
        "prompt": "hello",
        "model": "__definitely_not_a_real_model__",
    })

    results = [e for e in printer.wire if e.get("type") == "result"]
    assert results, "Expected a no-model result broadcast for tabA"
    assert [e.get("tabId") for e in results] == ["tabA"] * len(results), (
        f"a no-model 'result' was not scoped to tabA: {results}"
    )
    leaked = [
        e for e in printer.wire if e.get("type") in _CONTENT_EVENT_TYPES and "tabId" not in e
    ]
    assert not leaked, f"content event(s) broadcast globally with no tabId: {leaked}"
