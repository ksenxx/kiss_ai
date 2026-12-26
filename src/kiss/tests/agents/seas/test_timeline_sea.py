# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the bundled ``/timeline`` agent
(:mod:`kiss.agents.seas.timeline.timeline_sea`).

Each test writes tasks, their events and their sub-agent rows to the
session's SQLite history, calls the SEA's two tools as the model would
and reads the SVG file they wrote; one test runs the agent itself
against a scripted model.  No mocks.

The toy run of :func:`toy` is a 100-minute task whose last sub-agent
ends at minute 104.  Minute by minute: two auditors (2 to 20), a
message of the user (21.5), a wait on a background job (22 to 40, with
three more messages in it), a shell here-document (41 to 60), a fixer
(62 to 70), a question to the user (71 to 83), a wait on a reviewer
that only ran from 95 to 97, a fixer with no recorded end (98), a late
reviewer (99 to 104) and the merge resolver (99.5); a task update at
10 and an ``/ask`` at 31.  A tool call and a message whose events hold
no time are not drawn.  The user edited three of the messages while
they waited for the agent: the first twice, the one that holds no
time, and the last of the wait, which reads as an ``/ask`` question
since.  The fixers and the reviewers are told apart by the letters of
one word with a number in it, as ``FIX2.md``.
"""

from __future__ import annotations

import json
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from kiss.agents.seas.timeline import timeline_sea as sea
from kiss.agents.seas.timeline.timeline_sea import TimelineSea, draw_timeline, timeline_agents
from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
from kiss.agents.sorcar.merge_conflict_resolver import conflict_task
from kiss.agents.sorcar.persistence import _add_task
from kiss.core.utils import read_text_waiting_for_writer
from kiss.tests.agents.seas.conftest import persist_task, registered, run_sea
from kiss.tests.agents.seas.sea_contract import (
    assert_worker_contract,
    system_message,
    tool_names,
    tool_result_text,
    tool_results,
)
from kiss.tests.agents.sorcar.local_model_server import finish_body, tool_call_body
from kiss.tests.conftest import posix_only

pytestmark = pytest.mark.usefixtures("empty_history")

MINUTE = 60_000
SVG = "{http://www.w3.org/2000/svg}"
BAND = "#f4c7c3"
BLUE, RED, GREEN, ORANGE, BROWN = "#4e79a7", "#e15759", "#59a14f", "#f28e2b", "#9c755f"
_WAITS = "Waits of over 10 min in one tool call with no sub-agent running"
_LISTING = "How the task texts of the sub-agents open, every number written as #:"
_NO_TASK = "Pass a task id or the first six or more characters of one."
_QUESTION = "Which of the two designs do you prefer: " + "the one with the queue, " * 5 + "or not?"
# Narrow letters, letters under a combining accent, a letter under nine of them and a character
# that is not drawn, then wide characters, an emoji, the very wide ligature U+FDFD and a
# Cyrillic letter.  Of the nine accents, which fonts stack into a tower, two are shown.
_TOWER = "\u0301" * 9 + "\u202e"
_ANSWER = "il" * 40 + "e\u0301" * 39 + "o" + _TOWER + "キュー\U0001f642\ufdfdж" * 30
_SHOWN = _ANSWER.replace(_TOWER, "\u0301" * 2)
_WIDE = "W@M" * 60  # the widest Latin characters
_AUDIT = "Read /w/AUDIT.md first, follow it exactly and report every defect."
_ROLES = {
    "auditors": ["Read-only code audit"],
    "fixers": ["Read tmp/x/FIX2.md"],
    "reviewers": ["Read tmp/x/REVIEW"],
    "doc reviewers": ["Read tmp/x/REVIEW#.md and follow it for the docs"],
    "other": [""],
}


def _at(start: int, minute: float) -> int:
    """Return the epoch milliseconds of *minute* minutes after *start*."""
    return start + round(minute * MINUTE)


def _call(start: int, minute: float, name: str, **args: Any) -> dict[str, Any]:
    """Return the ``tool_call`` event of *name* at *minute*, *args* as the daemon stores them."""
    return {"type": "tool_call", "name": name, "ts": _at(start, minute), **args}


def _result(start: int, minute: float, content: str = "") -> dict[str, Any]:
    """Return a ``tool_result`` event at *minute*."""
    return {"type": "tool_result", "content": content, "ts": _at(start, minute)}


def _said(start: int, minute: float, text: str) -> dict[str, Any]:
    """Return the event of a message the user sent to the running task at *minute*."""
    return {"type": "prompt", "text": text, "steer": True, "ts": _at(start, minute)}


def _edited(start: int, minute: float, text: str, *ids: str) -> dict[str, Any]:
    """Return the event of the edit at *minute* that gave the waiting messages sent under
    *ids* the new *text*."""
    return {
        "type": "steer_edited", "steer": True, "promptIds": list(ids), "text": text,
        "editId": "e1", "ts": _at(start, minute),
    }


def _read(start: int, minute: float, *ids: str) -> dict[str, Any]:
    """Return the event of the agent reading at *minute* the waiting messages sent under *ids*."""
    return {
        "type": "steer_settled", "steer": True, "promptIds": list(ids), "ts": _at(start, minute),
    }


def _child(
    parent: str, start: int, text: str, begin: float, end: float | None, side: bool = False
) -> str:
    """Persist a sub-agent of *parent* that ran from *begin* to *end* (``None``: no end)."""
    link: dict[str, Any] = (
        {"subagent": {"parent_task_id": parent, "side_channel": True}}
        if side
        else {"parent_task_id": parent}
    )
    ended = 0 if end is None else _at(start, end)
    return persist_task(
        text, (), "ok", success=True, startTs=_at(start, begin), endTs=ended, **link
    )


def _parent(
    minutes: float | None, events: list[dict[str, Any]], start: int, text: str = "the task"
) -> str:
    """Persist a task of prompt *text* that started at *start* and ran *minutes* (``None``: it
    still runs)."""
    ended = 0 if minutes is None else _at(start, minutes)
    return persist_task(text, events, None, startTs=start, endTs=ended)


@pytest.fixture
def toy() -> str:
    """Persist the toy run of the module docstring and return its id."""
    start = int(time.time() * 1000) - 200 * MINUTE
    events = [
        {"type": "prompt", "text": "Audit and fix the parser", "ts": start},
        _result(start, 0.5),  # no call is open: ignored
        _call(start, 1, "Bash", description="List the files"),
        _result(start, 1.5),
        _call(start, 1.6, "Read") | {"ts": "bad"},  # no time: no wait, whenever its result came
        _result(start, 1.7),
        _call(start, 2, "run_parallel", description="Audit the parser"),
        _result(start, 20),
        _call(start, 21, "Bash", description="Run the full test suite", command="pytest"),
        _result(start, 21.1, "Started background job j1a2b3c4 (pid 7).\nLog: /tmp/j1a2b3c4.log"),
        _said(start, 21.5, "Oh, my toy.") | {"promptIds": ["m1", "m1b"]},
        _edited(start, 21.6, "Oh, my toy fell.", "m1", "m1b"),
        _edited(start, 21.7, "Oh, my toy fell down.", "m1b"),
        _call(start, 22, "bash_job", extras={"job_id": "j1a2b3c4", "action": "wait"}),
        _said(start, 24, "/askme <b>anything</b>"),
        _said(start, 25, "lost in time") | {"ts": "bad", "promptIds": ["m3"]},
        _edited(start, 26, "found", "m3", "m0"),  # edits no message that is drawn
        _said(start, 31, "/ask how far along are you?"),
        _said(start, 33, "/ask") | {"promptIds": ["m4"]},
        _edited(start, 34, "/ask what now?", "m4"),
        _result(start, 40),
        _call(start, 41, "Bash", description=_WIDE, command="cat > notes.md <<EOF"),
        _call(start, 41.1, "Write", path="notes.md", content="notes"),
        _result(start, 59.9),
        _result(start, 60),
        _call(start, 61, "run_agent", description="Fix the parser"),
        _result(start, 61.1, "Started the sorcar agent task as job agent-1."),
        _call(start, 71, "ask_user_question", extras={"question": _QUESTION}),
        _said(start, 83, _ANSWER),
        _result(start, 83),
        _call(start, 84, "agent_job", extras={"job_id": "agent-1", "action": "wait"}),
        _result(start, 99),
        _call(start, 99.9, "finish"),
    ]
    run = _parent(100, events, start)
    _child(run, start, "Read tmp/x/REVIEW2.md and follow it for section 1", 95, 97)
    _child(run, start, f"Read-only code audit,\n $SCOPE=C1. {_AUDIT}", 2, 20)
    _child(run, start, f"Read-only code audit, $SCOPE=C12. {_AUDIT}", 2, 20)
    _child(run, start, "Read tmp/x/FIX2.md and follow it for section 1", 62, 70)
    _child(run, start, "Read tmp/x/FIX2.md and follow it for section 2", 98, None)
    _child(run, start, "Read tmp/x/REVIEW3.md and follow it for the docs", 99, 104)
    _child(run, start, "What has this task done so far?", 10, 10.5, side=True)
    _child(run, start, "how far along are you?", 31, 31.2, side=True)
    _child(run, start, conflict_task(Path("/w"), "task", "main", ["a.py"]), 99.5, 99.8, side=True)
    return run


def _marks(unended: int, queries: int, waits: int, inputs: int) -> str:
    """Return the counts sentence both tools end their first line with."""
    return (
        f"Sub-agents with no recorded end: {unended}. Task updates and /ask questions: "
        f"{queries}. {_WAITS}: {waits}. User inputs: {inputs}."
    )


def _elements(path: Path, tag: str, **attributes: str) -> list[ET.Element]:
    """Return the *tag* elements of the SVG at *path* that carry *attributes*."""
    root = ET.fromstring(path.read_text(encoding="utf-8"))
    return [
        element
        for element in root.iter(SVG + tag)
        if all(element.get(name.replace("_", "-")) == value for name, value in attributes.items())
    ]


def _texts(path: Path) -> list[str | None]:
    """Return the text of every ``<text>`` of the SVG at *path*, in document order.

    Each must be bound to a width (``textLength``, its glyphs squeezed to it) that ends 4 px
    inside the SVG, and tell the viewer to draw every space of it; none may overlap another
    or be crossed by a line.  A text is 14 high, 11 of it over its baseline.
    """
    root = ET.fromstring(path.read_text(encoding="utf-8"))
    texts = list(root.iter(SVG + "text"))
    boxes = []
    for text in texts:
        assert text.get("lengthAdjust") == "spacingAndGlyphs", text.text
        assert text.get("{http://www.w3.org/XML/1998/namespace}space") == "preserve", text.text
        x, y, length = (float(text.attrib[name]) for name in ("x", "y", "textLength"))
        assert length > 0 and x + length <= float(root.attrib["width"]) - 4, text.text
        boxes.append((x, x + length, y - 11, y + 3))
    for index, (left, right, top, bottom) in enumerate(boxes):
        for x0, x1, y0, y1 in boxes[index + 1 :]:
            assert not (left < x1 and x0 < right and top < y1 and y0 < bottom), texts[index].text
        for line in root.iter(SVG + "line"):
            x, y0, y1 = (float(line.attrib[name]) for name in ("x1", "y1", "y2"))
            assert not (left <= x <= right and y0 < bottom and top < y1), texts[index].text
    return [text.text for text in texts]


def test_sea_follows_the_contract_and_is_a_registered_command() -> None:
    """The SEA pins its two tools and its prompt; `/timeline` resolves to it."""
    agent = TimelineSea()
    assert_worker_contract(
        sea,
        agent,
        {"tool_profile": "none", "max_budget": 2.0, "timeout": 600, "locked": ["tool_profile"]},
    )
    assert agent.system_prompt("ASSEMBLED") == sea.SYSTEM_PROMPT
    assert agent.tools([print]) == [print, timeline_agents, draw_timeline]
    assert agent.prompt("  36b8e451 ") == f"36b8e451\n\n{sea.ADD_TO_PROMPT}"
    assert agent.prompt(" \n") == sea.ADD_TO_PROMPT
    path = Path(sea.__file__)
    assert sea_commands.get_command("timeline") == path
    assert sea_commands.slash_command("/timeline 36b8e451") == ("36b8e451", path)
    assert sea_commands.help_text_if_command("/timeline help") == agent.description()


def test_the_openings_are_listed_and_the_chart_shows_every_fact_of_the_run(
    toy: str, tmp_path: Path
) -> None:
    """The listing groups the sub-agents by masked opening; the chart has a bar per sub-agent
    in start order, a band per wait, a line per user input, a dashed line per task update or
    `/ask` question, and the notes.  The image tag names the file as a URL does: the whole
    path percent-encoded, the quotes and the space of its directory as the ``#`` of its name."""
    assert timeline_agents(f" {toy[:8].upper()} ").splitlines() == [
        f"Task {toy}, 104 min. Sub-agents: 6. {_marks(1, 2, 4, 4)}",
        _LISTING,
        "- 2 x, first at 2 min: Read-only code audit, $SCOPE=C#. Read /w/AUDIT.md first, fol",
        "- 2 x, first at 62 min: Read tmp/x/FIX#.md and follow it for section #",
        "- 1 x, first at 95 min: Read tmp/x/REVIEW#.md and follow it for section #",
        "- 1 x, first at 99 min: Read tmp/x/REVIEW#.md and follow it for the docs",
    ]
    target = tmp_path / "o'neil's out" / "toy #1.svg"
    report = draw_timeline(toy, json.dumps(_ROLES), str(target))
    assert report == (
        f"Timeline written to {target}. Bars: auditors (2), fixers (2), reviewers (1), "
        f"doc reviewers (1), merge-conflict resolver (1). {_marks(1, 2, 4, 4)}\n"
        f'Show it with: <img src="{quote(str(target))}" '
        f'alt="Timeline of task {toy[:8]}">'
    )
    assert "o%27neil%27s%20out" in report and 'toy%20%231.svg" alt=' in report
    assert _texts(target) == [
        f"Task {toy[:8]}: the task",
        "7 sub-agents, one row each, in start order",
        "1", "2: 18 min", "3", "4", "5: 19 min", "6: 12 min", "7", "8: 11 min",
        "0 min", "15 min", "30 min", "45 min", "60 min", "75 min", "90 min",
        "auditors (2)", "fixers (2)", "reviewers (1)", "doc reviewers (1)",
        "merge-conflict resolver (1)",
        "pale: no end recorded, drawn to the end of the run (1)",
        "dashed: task updates and /ask questions (2)",
        "over 10 min in one tool call of the task while no sub-agent ran",
        "1: user input: Oh, my toy fell down.",
        "2: 18 min in bash_job: Run the full test suite",
        "3: user input: /askme <b>anything</b>",
        # A message that was edited reads as it was left, and stays the input it was sent as.
        "4: user input: /ask what now?",
        # A note is cut where its line ends: after 70 of the widest characters, 133 of prose
        # or 193 of the mixed text, in which an accent takes no room.
        "5: 19 min in Bash: " + _WIDE[:70] + "…",
        "6: 12 min in ask_user_question: " + _QUESTION[:133] + "…",
        "7: user input: " + _SHOWN[:193] + "…",
        "8: 11 min in agent_job",
    ]
    # A mark sits under every earlier label that reaches it: 3 is under the long label of 2,
    # which its line would cross from the top row; 4 and 7 find the top row free again.
    drawn = {text.text: text for text in _elements(target, "text")}
    rows = [drawn[label].get("y") for label in ("1", "2: 18 min", "3", "4", "7", "8: 11 min")]
    assert rows == ["46.0", "60.0", "74.0", "46.0", "46.0", "60.0"]
    # The width a text is bound to is the sum of the Helvetica advances of its characters.
    assert drawn["merge-conflict resolver (1)"].get("textLength") == "139.4"
    # One bar per sub-agent and a legend swatch per role; the bars start under the two lines
    # of the caption and the three rows.
    fills = [rect.get("fill") for rect in _elements(target, "rect")]
    assert [fills.count(c) for c in (BLUE, RED, GREEN, ORANGE, BROWN, BAND)] == [3, 3, 2, 2, 2, 5]
    first, second, third = _elements(target, "rect", fill=BLUE)
    assert (first.get("x"), first.get("y"), first.get("width")) == ("87.3", "82.0", "155.8")
    assert (second.get("x"), second.get("y"), second.get("height")) == ("87.3", "100.0", "17.4")
    assert third.get("width") == "10"  # the legend swatch
    # The fixer with no recorded end is drawn to the end of the run, minute 104, and pale.
    fixers = _elements(target, "rect", fill=RED)[:2]
    assert [(r.get("x"), r.get("width"), r.get("opacity")) for r in fixers] == [
        ("606.5", "69.2", None), ("918.1", "51.9", "0.4"),
    ]
    band = _elements(target, "rect", fill=BAND)[0]
    assert (band.get("x"), band.get("y"), band.get("width")) == ("260.4", "49", "155.8")
    assert len(_elements(target, "line", stroke_dasharray="2,3")) == 2
    lines = _elements(target, "line", stroke="#000")
    assert [(line.get("x1"), line.get("y1")) for line in lines] == [
        ("256.1", "35"), ("277.7", "63"), ("355.6", "35"), ("788.3", "35"),
    ]


def test_a_message_reads_as_the_queue_left_it(tmp_path: Path) -> None:
    """An edit lists every id of each message it rewrote: of two messages that wait under one
    id it rewrites both when it lists that id twice and the second alone when it lists the
    second's ids, and none the agent has read by then.  A message the agent read from its
    queue is an input whatever it reads: an `/ask` line typed before the task had a row waits
    like any message, and is recorded when it is read."""
    start = int(time.time() * 1000) - 30 * MINUTE
    events = [
        _said(start, 1, "one") | {"promptIds": ["x"]},
        _said(start, 2, "two") | {"promptIds": ["x", "y"]},
        _edited(start, 3, "both", "x", "x", "y"),
        _edited(start, 3.5, "second", "x", "y"),
        _read(start, 4, "x", "x", "y"),
        _said(start, 5, "three") | {"promptIds": ["x"]},
        _edited(start, 6, "third", "x"),
        _said(start, 7, "/ask is it done?") | {"promptIds": ["z"]},
        _read(start, 7, "z"),
        _said(start, 8, "/ask how far?") | {"promptIds": ["q"]},
        # A message the user deleted from the queue is no input; the one beside it stays.
        _said(start, 8.5, "delete me") | {"promptIds": ["d"]},
        _said(start, 8.6, "keep me") | {"promptIds": ["k"]},
        _read(start, 8.7, "d") | {"deleted": True},
        # A job the tool detached at its deadline keeps the description of its call; a call
        # of exactly ten minutes, in milliseconds, is no wait (the minutes subtract to
        # 10.000000000000004), one a millisecond longer is.
        _call(start, 9, "Bash", extras={"description": "Build"}),
        _result(start, 9.1, "Still running after 2s; left running as background job ab12 (pid 9)."),
        _call(start, 9.2, "bash_job", extras={"job_id": "ab12", "action": "wait"}),
        _result(start, 20.2),
        {"type": "tool_call", "name": "Read", "ts": start + 1_320_004},
        {"type": "tool_result", "content": "", "ts": start + 1_920_004},
        {"type": "tool_call", "name": "Grep", "ts": start + 1_980_000},
        {"type": "tool_result", "content": "", "ts": start + 2_580_001},
    ]
    run = _parent(50, events, start)
    _child(run, start, "Summarise the log", 1, 2)
    target = tmp_path / "queue.svg"
    draw_timeline(run, '{"writers": ["Summarise"]}', str(target))
    assert _texts(target)[-7:] == [
        "1: user input: both", "2: user input: second", "3: user input: third",
        "4: user input: /ask is it done?", "5: user input: keep me",
        "6: 11 min in bash_job: Build", "7: 10 min in Grep",
    ]


def test_a_short_run_a_long_one_and_one_that_still_runs_get_their_own_axis(
    tmp_path: Path,
) -> None:
    """A 30-second task gets a one-minute axis and no marks; nine hours are ticked in hours;
    a task that has run for 25 days is drawn up to now, ticked every three days."""
    now = int(time.time() * 1000)
    short = _parent(0.5, [], now - 10 * MINUTE)
    _child(short, now - 10 * MINUTE, "Summarise the log", 0.1, 0.3)
    target = tmp_path / "short.svg"
    assert draw_timeline(short, '{"writers": ["Summarise"]}', str(target)).startswith(
        f"Timeline written to {target}. Bars: writers (1). {_marks(0, 0, 0, 0)}\n"
    )
    assert _texts(target) == [
        f"Task {short[:8]}: the task",
        "1 sub-agent, one row each, in start order",
        "0 min", "1 min", "writers (1)",
    ]
    (bar, swatch) = _elements(target, "rect", fill=BLUE)
    assert (bar.get("x"), bar.get("y"), bar.get("width")) == ("160.0", "40.0", "180.0")
    assert not _elements(target, "line", stroke_dasharray="2,3")

    start = now - 600 * MINUTE
    benchmark = [
        _said(start, -1, "early"),
        _call(start, 200, "Bash", description="Run the benchmark"),
        _result(start, 215),
        _call(start, 525, "Bash", description="Run it again"),
        _result(start, 545),
        _said(start, 546, "late"),
    ]
    many = _parent(540, benchmark, start)
    names = [f"task {chr(97 + i // 26)}{chr(97 + i % 26)} of the batch" for i in range(101)]
    for index, name in enumerate(names):
        _child(many, start, name, index, index + 30)
    listing = timeline_agents(many).splitlines()
    assert listing[0] == f"Task {many}, 540 min. Sub-agents: 101. {_marks(0, 0, 2, 2)}"
    assert listing[2] == "- 1 x, first at 0 min: task aa of the batch"
    assert listing[101:] == [
        "- 1 x, first at 99 min: task dv of the batch",
        "... and 1 more openings",
    ]
    target = tmp_path / "many.svg"
    assert draw_timeline(many, '{"workers": ["task"]}', str(target)).startswith(
        f"Timeline written to {target}. Bars: workers (101). "
    )
    # The last sub-agent ended at minute 130: the calls that ran from 200 and from 525 are
    # waits.  Next to the right edge only the number of a mark fits; its note has the rest.
    # What the history stamps outside the run is drawn at the end of the axis next to it:
    # the two messages, and the band of the second wait, which ends with the run.
    texts = _texts(target)
    assert texts[2:16] == ["1", "2: 15 min", "3", "4"] + [f"{hour} h" for hour in range(10)]
    assert texts[-4:] == [
        "1: user input: early", "2: 15 min in Bash: Run the benchmark",
        "3: 20 min in Bash: Run it again", "4: user input: late",
    ]
    labels = [label.get("x") for label in _elements(target, "text")[2:6]]
    assert labels == ["73.0", "406.3", "948.0", "973.0"]
    assert _elements(target, "rect", fill=BAND)[1].get("width") == "25.0"
    assert _elements(target, "rect", fill=BLUE)[100].get("height") == "4.0"

    running = _parent(None, [], now - 25 * 1440 * MINUTE)
    for day, name in enumerate("abcdefghi"):
        _child(running, now - 25 * 1440 * MINUTE, f"{name} work", day * 1440, None)
    long = "W" * 33  # with it a name takes half a line
    nine = {f"role {name} {long}": [f"{name} "] for name in "abcdefghi"}
    target = tmp_path / "running.svg"
    assert draw_timeline(running, json.dumps(nine), str(target)) == (
        "Error: nothing was written. Use at most 8 roles."
    )
    assert not target.exists()
    nine[f"role h {long * 3}"] = nine.pop(f"role h {long}") + nine.pop(f"role i {long}")
    assert draw_timeline(running, json.dumps(nine), str(target)).startswith(
        f"Timeline written to {target}. Bars: role a {long} (1), "
    )
    texts = _texts(target)
    assert texts[2:11] == [f"{hours} h" for hours in range(0, 577, 72)]
    assert texts[11:] == [f"role {name} {long} (1)" for name in "abcdefg"] + [
        f"role h {'W' * 74}…",
        "pale: no end recorded, drawn to the end of the run (9)",
    ]
    # Two legend entries fit a line and a name longer than a line is cut to one: seven roles
    # take four lines, the eighth a fifth and the last entry a sixth.
    assert len({text.get("y") for text in _elements(target, "text")[11:]}) == 6
    # A sub-agent with no recorded end runs up to now: the first bar spans the whole axis.
    first = _elements(target, "rect", fill=BLUE)[0]
    assert (first.get("width"), first.get("opacity")) == ("900.0", "0.4")


def test_the_caption_shows_the_whole_prompt_in_as_many_lines_as_it_takes(tmp_path: Path) -> None:
    """The caption is the task and its whole prompt, as it is but for where its lines end.  A
    line of the prompt stays a line, with its indentation and the spaces between its words, a
    tab as the spaces up to the next tab stop; it is wrapped between two words where it is
    full, and inside a word only when the word alone, or the word after the indentation of
    its line, is wider than a line; a line that shows nothing is left out.  Only a control
    character is left out and the rest is escaped, so the SVG stays valid: every mark of a
    tower of accents, a mark of the writing direction, a joiner between the two characters it
    joins and the tags that make a flag of a region stay.
    A word is broken between two characters that are drawn apart: a picture made of several
    characters is whole in one line, unless it alone is wider than a line.  The chart starts
    under the caption."""
    start = int(time.time() * 1000) - 10 * MINUTE
    wide = "WWWW"  # 45.3 px, and 3.3 px for the space before the next: 18 fill a line of 900 px
    joined = "\U0001f469\u200d\U0001f4bb \u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"
    # Pictures of two characters each, 24 px or 13.3 px wide: a woman and a laptop joined into
    # a programmer, a thumb in a skin tone, a flag of two letters.  37 programmers leave a line
    # room for half of the next, as do the 36 thumbs and the 65 flags of the lines after it.
    coder, thumb = "\U0001f469\u200d\U0001f4bb", "\U0001f44d\U0001f3fd"
    flag = "\U0001f1fa\U0001f1f8"
    chain = "\u200d".join(["\U0001f469"] * 80)  # one picture by its joiners, 960 px wide
    # The flag of Scotland: a black flag and six tags, which print nothing of their own.
    scotland = "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f"
    prompt = "\n".join([
        f"  Audit &amp; fix\tthe <parser>  of \"x\" & 'y'\x07\u202e {joined} ",
        "",
        " \t\u200d \u200c",
        " ".join([wide] * 40),
        "see " + "W" * 200 + " end",  # 79 of them fill a line
        _ANSWER,
        coder * 38 + thumb * 37 + flag * 67,
        chain,
        f"if ready:  # {scotland}",
        "    work()",
        "\xa0\xa0\xa0\xa0rest()",
        "\tdone( 1,  2 )" + " " * 400 + "x",
        " " * 400 + "y",
        '    publish("' + "W" * 74 + '")',  # 892.8 px, and 13.3 px for its indentation
    ])
    task = _parent(5, [_said(start, 1, "hello")], start, prompt)
    _child(task, start, "Summarise the log", 2, 3)
    target = tmp_path / "caption.svg"
    assert draw_timeline(task, '{"writers": [""]}', str(target)).startswith("Timeline written")
    texts = _texts(target)
    assert texts[:8] == [
        f"Task {task[:8]}:   Audit &amp; fix{' ' * 8}the <parser>  of \"x\" & 'y'\u202e {joined}",
        " ".join([wide] * 18), " ".join([wide] * 18), " ".join([wide] * 4),
        "see", "W" * 79, "W" * 79, "W" * 42 + " end",
    ]
    # The next line of the prompt is one word of mixed text, three lines wide: nothing of it
    # is lost where it is broken.
    assert "".join(map(str, texts[8:11])) == _ANSWER
    # The word of pictures is broken before the picture a line has no room for, not inside it.
    assert texts[11:15] == [coder * 37, coder + thumb * 36, thumb + flag * 65, flag * 2]
    # The picture wider than a line is broken where a line is full: after 75 of its women.
    assert texts[15:17] == ["\U0001f469\u200d" * 75, chain[150:]]
    # The code keeps its flag, its indentation and its spacing.  The spaces a line ends with
    # are not drawn, and neither is an indentation wider than a line.
    assert texts[17:23] == [
        f"if ready:  # {scotland}", "    work()", "\xa0\xa0\xa0\xa0rest()",
        "        done( 1,  2 )", "x", "y",
    ]
    # A word that fits a line only without its indentation keeps it: the word is broken
    # where the line is full, as a word wider than a line is.
    assert texts[23:25] == ['    publish("' + "W" * 74, '")']
    assert texts[25:] == [
        "1 sub-agent, one row each, in start order",
        "1", "0 min", "1 min", "2 min", "3 min", "4 min", "5 min", "writers (1)",
        "1: user input: hello",
    ]
    drawn = _elements(target, "text")
    assert [text.get("y") for text in drawn[:26]] == [f"{14 + 16 * line}.0" for line in range(26)]
    assert all(float(text.attrib["textLength"]) <= 900 for text in drawn[:26])
    # An indented line starts where every line does and is as wide as its spaces make it (a
    # space is 3.336 px wide, one that no line is broken at too; a tag of the flag takes no
    # room).
    assert [(text.get("x"), text.get("textLength")) for text in drawn[17:20]] == [
        ("70.0", "71.4"), ("70.0", "46.7"), ("70.0", "41.3"),
    ]
    # The label of the mark, the bar and the height of the picture follow the caption down.
    (bar, _swatch) = _elements(target, "rect", fill=BLUE)
    assert (drawn[26].get("y"), bar.get("y")) == ("430.0", "438.0")
    assert ET.fromstring(target.read_text(encoding="utf-8")).get("height") == "534"


def test_the_time_a_caption_takes_grows_with_the_length_of_the_prompt_and_no_faster(
    tmp_path: Path,
) -> None:
    """A prompt of one word eight times as long is drawn in about eight times the time: a line
    of the word is not measured again for every line before it, which took sixty-four times.
    Measured in the CPU time of this process."""
    start = int(time.time() * 1000) - 10 * MINUTE
    target = tmp_path / "long.svg"
    spent = []
    for length in (10_000, 80_000):
        task = _parent(5, [], start, "W" * length)
        _child(task, start, "Summarise the log", 2, 3)
        # Drawn until a quarter of a second of CPU time is spent, and averaged: the clock of
        # Windows moves in steps of 1/64 s, longer than one drawing of the short prompt
        # takes, which was then measured as no time at all.
        draws, before = 0, time.process_time()
        while time.process_time() - before < 0.25:
            said = draw_timeline(task, '{"writers": [""]}', str(target))
            assert said.startswith("Timeline written")
            draws += 1
        spent.append((time.process_time() - before) / draws)
        assert len(_elements(target, "text")) > length / 79
    assert spent[1] < 24 * spent[0], spent


def test_a_chart_drawn_with_no_model_reads_the_roles_off_the_task_texts(
    toy: str, tmp_path: Path
) -> None:
    """`task_timeline` draws a task named by its whole id: sub-agents whose task texts open
    alike share a role and the merge resolver keeps its own.  Of more openings than colours
    the most frequent keep a role, the first seen of equals, and the rest are `other`, as is
    a sub-agent with no task text.  A task the history does not hold, or one that started no
    sub-agent, has no chart."""
    target = tmp_path / "toy.svg"
    target.write_text(sea.task_timeline(toy), encoding="utf-8")
    assert _texts(target)[17:22] == [
        "Read-only code audit, $SCOPE=C#. Read /w/AUDIT.md first, fol… (2)",
        "Read tmp/x/FIX#.md and follow it for section # (2)",
        "Read tmp/x/REVIEW#.md and follow it for section # (1)",
        "Read tmp/x/REVIEW#.md and follow it for the docs (1)",
        "merge-conflict resolver (1)",
    ]
    fills = [rect.get("fill") for rect in _elements(target, "rect")]
    assert [fills.count(c) for c in (BLUE, RED, GREEN, ORANGE, BROWN, BAND)] == [3, 3, 2, 2, 2, 5]

    start = int(time.time() * 1000) - 30 * MINUTE
    crowd = _parent(20, [], start)
    for minute, name in enumerate(["a", "a", "b", "b", *"cdefghi"]):
        _child(crowd, start, f"job {name}", minute, minute + 1)
    _child(crowd, start, " ", 12, 13)
    target.write_text(sea.task_timeline(crowd), encoding="utf-8")
    assert _texts(target)[-8:] == [
        "job a (2)", "job b (2)", *(f"job {name} (1)" for name in "cdefg"), "other (3)",
    ]
    swatches = {rect.get("fill") for rect in _elements(target, "rect", width="10")}
    assert len(swatches) == 8

    alone = _parent(5, [], start)
    _child(alone, start, "What has this task done?", 1, 2, side=True)
    assert [sea.task_timeline(ref) for ref in (alone, "0" * 32, toy[:8])] == ["", "", ""]


def _draw_until(
    done: threading.Event, results: list[str], task: str, roles: str, target: Path
) -> None:
    """Thread body: draw *task*'s chart into *target* until *done*; keep what each call said."""
    while not done.is_set():
        results.append(draw_timeline(task, roles, str(target)))


def test_a_chart_drawn_by_two_calls_at_once_is_one_whole_svg_at_every_moment(
    toy: str, tmp_path: Path
) -> None:
    """Two calls drawing one task into one file, with role names of other lengths: whoever
    reads the file meanwhile, or after, finds a whole chart, not an emptied or a mixed one."""
    target = tmp_path / "toy.svg"
    longer = {f"{role} of the long-named kind": openings for role, openings in _ROLES.items()}
    # The two whole charts, each drawn alone first: every read must find one of them.
    charts: set[str] = set()
    for roles in (_ROLES, longer):
        draw_timeline(toy, json.dumps(roles), str(target))
        charts.add(target.read_text(encoding="utf-8"))
    assert len(charts) == 2
    done = threading.Event()
    results: tuple[list[str], list[str]] = ([], [])
    writers = [
        threading.Thread(
            target=_draw_until, args=(done, said, toy, json.dumps(roles), target), daemon=True
        )
        for said, roles in zip(results, (_ROLES, longer), strict=True)
    ]
    try:
        for writer in writers:
            writer.start()
        deadline = time.monotonic() + 60
        for read in range(1, 201):  # each after a chart more of both calls, while they draw on
            while min(len(said) for said in results) < read:
                assert time.monotonic() < deadline, "a call stopped drawing"
                time.sleep(0.001)
            # Windows refuses an open of the name for the moment a call replaces the file:
            # its readers wait that out, and find the chart of before or the one of after
            assert read_text_waiting_for_writer(target) in charts
    finally:
        done.set()
        for writer in writers:
            if writer.ident is not None:  # started
                writer.join(60)
    assert not any(writer.is_alive() for writer in writers)
    assert target.read_text(encoding="utf-8") in charts
    written = "Timeline written to "
    assert all(said and all(text.startswith(written) for text in said) for said in results)
    assert len(_elements(target, "svg")) == 1 and list(tmp_path.iterdir()) == [target]


@posix_only("creating a symlink needs no privilege")
def test_a_chart_takes_the_place_of_a_link_and_leaves_the_file_it_names_alone(
    toy: str, tmp_path: Path
) -> None:
    """A link stands at the chart's name, put there by whoever else writes the work folder: the
    chart is the tool's own output, so it replaces the link, and the file elsewhere that the
    link names keeps its bytes."""
    elsewhere = tmp_path / "elsewhere" / "notes.txt"
    elsewhere.parent.mkdir()
    elsewhere.write_text("kept", encoding="utf-8")
    target = tmp_path / "work" / "toy.svg"
    target.parent.mkdir()
    target.symlink_to(elsewhere)
    assert draw_timeline(toy, json.dumps(_ROLES), str(target)).startswith("Timeline written to ")
    assert elsewhere.read_text(encoding="utf-8") == "kept"
    assert not target.is_symlink() and len(_elements(target, "svg")) == 1


def test_a_task_that_cannot_be_drawn_is_refused_and_nothing_is_written(
    toy: str, tmp_path: Path
) -> None:
    """No such task, an ambiguous id, no sub-agents, a bad file name and bad roles each return
    an error that says what to fix, and leave no file."""
    for last in "12":
        _add_task("twin", task_id="abcdef01" + last * 24)
    for ref in ("zz", toy[:5], "g" * 8, "0" * 32, "abcdef01", ""):
        error = f"Error: no single task matches {ref!r}. {_NO_TASK}"
        assert timeline_agents(ref) == error
        assert draw_timeline(ref, "{}", "") == error
    alone = _parent(5, [], int(time.time() * 1000) - 9 * MINUTE)
    _child(alone, int(time.time() * 1000) - 9 * MINUTE, "What has this task done?", 1, 2, side=True)
    error = f"Error: task {alone} started no sub-agents, so it has no timeline."
    assert timeline_agents(alone) == error
    assert draw_timeline(alone, "{}", "") == error

    target = tmp_path / "toy.svg"
    assert draw_timeline(toy, json.dumps(_ROLES), str(tmp_path / "toy.png")) == (
        "Error: svg_file must end in .svg."
    )
    assert draw_timeline(toy, "{auditors}", str(target)).startswith("Error: roles is not JSON: ")
    shape = 'Error: roles must be a JSON object {"role": ["opening", ...], ...}.'
    for roles in ('["Fixer"]', '{"fixers": "Fixer"}', '{"fixers": [1]}', '{" ": ["Fixer"]}'):
        assert draw_timeline(toy, roles, str(target)) == shape
    partial = '{"fixers": ["Read tmp/x/FIX2.md"], "x": ["Read tmp/x/REVIEW"]}'
    assert draw_timeline(toy, partial, str(target)) == (
        "Error: nothing was written. No opening of a role starts the task text of these "
        "sub-agents; add one for each:\n"
        "- 2 x, first at 2 min: Read-only code audit, $SCOPE=C#. Read /w/AUDIT.md first, fol"
    )
    assert list(tmp_path.iterdir()) == []


def test_agent_run_lists_the_openings_draws_the_chart_and_shows_it(
    toy: str, tmp_path: Path
) -> None:
    """A run configured as the daemon configures it: the scripted model asks for the openings,
    draws the chart with its roles and finishes with the image.  The chart lands in the work
    dir of the run, under the default name, and the tool names it relative to that dir."""
    name = f"reports/timeline-{toy[:8]}.svg"
    image = f'<img src="{name}" alt="Timeline of task {toy[:8]}">'
    summary = f"{image}<p>{name}: 7 bars.</p>"
    script = [
        tool_call_body("timeline_agents", {"task": toy[:8]}, 500),
        tool_call_body("draw_timeline", {"task": toy[:8], "roles": json.dumps(_ROLES)}, 600),
        finish_body(summary, prompt_tokens=700),
    ]
    run = sea_commands.evaluate_sea([TimelineSea()], toy[:8])
    assert run.prompt == f"{toy[:8]}\n\n{sea.ADD_TO_PROMPT}"
    agent = ChatSorcarAgent("timeline-sea-test")
    with registered(agent, "timeline-sea-test"):
        parsed, agentic = run_sea(run, script, tmp_path, max_steps=4, agent=agent)
    assert parsed["success"] is True and parsed["summary"] == summary

    assert len(agentic) == 3
    for request in agentic:
        assert tool_names(request) == {"finish", "timeline_agents", "draw_timeline"}
        assert system_message(request).startswith(sea.SYSTEM_PROMPT)
    listing, drawn = (tool_result_text(result) for result in tool_results(agentic[2]))
    assert listing.startswith(f"Task {toy}, 104 min. Sub-agents: 6. ")
    assert drawn == (
        f"Timeline written to {name}. Bars: auditors (2), fixers (2), reviewers (1), "
        f"doc reviewers (1), merge-conflict resolver (1). {_marks(1, 2, 4, 4)}\n"
        f"Show it with: {image}"
    )
    assert len(_elements(tmp_path / name, "rect", fill=RED)) == 3
