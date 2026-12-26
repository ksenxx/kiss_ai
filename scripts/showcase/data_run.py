# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Made-up data of the showcase's ``run`` area: one live task and the stored chats.

``build()["live"]`` is the script of the offsite task as the steps the
storyboard plays one by one (``window.__daemon.run.play(index)``):
the events of each step are what the agent's printer broadcasts, and
``daemon_run.js`` stamps them with the tab, the time and the task's
start.  ``build()["stored"]`` holds the tasks a chat opened from the
Chats sidebar replays, finished ones and ones that still run, laid out
in the pieces a lazy replay sends (``kiss.server.lazy_replay``).
``build()["sequels"]`` holds the steps that a stored task waiting for
an answer takes once it has one, which the storyboard plays one by one
as well (``window.__daemon.run.sequel(taskId, index)``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import zlib
from functools import cache
from html import escape
from itertools import pairwise
from operator import attrgetter, itemgetter
from pathlib import Path
from typing import Any

from showcase import data_build, data_content, data_history, world

from kiss.agents.seas.timeline import chart, history, timeline_sea
from kiss.agents.sorcar.chat_summary import summarize_chat

Event = dict[str, Any]

# The budget cap of every task (the composer area's ``max_budget``).
BUDGET = 25.0
HOST = f"{world.MACHINE}.local"

# The offsite task's sub-agents: task id -> the task ``run_parallel`` gives it.
FLIGHTS, HOTELS, VENUE = (world.OFFSITE_TASK_ID + n for n in (1, 2, 3))
SUBAGENTS = {
    FLIGHTS: "Flights to Lisbon",
    HOTELS: "Hotels near Alfama",
    VENUE: "Venue and dinners",
}

# Fares, prices and counts of the offsite; every text below quotes these.
TRAVELERS_SFO, FARE_SFO = 8, 842
TRAVELERS_JFK, FARE_JFK = 4, 512
PEOPLE = TRAVELERS_SFO + TRAVELERS_JFK
NIGHTS = 4
# (name, nightly price, walking minutes to the venue, what sets it apart, page slug)
HOTEL_LIST = (
    ("Telhados Alfama Hotel", 189, 9, "rooftop meeting room", "telhados-alfama-hotel"),
    ("Casa da Andorinha", 189, 5, "courtyard rooms", "casa-da-andorinha"),
    ("Azulejo Quarter Inn", 204, 7, "breakfast included", "azulejo-quarter-inn"),
)
TOP_HOTEL, TOP_PRICE = HOTEL_LIST[0][0], HOTEL_LIST[0][1]
VENUE_NAME, VENUE_DAY, VENUE_DAYS = "Oficina Tejo", 420, 3
DINNERS = (("Taberna do Largo", 44), ("Cozinha da Colina", 52), ("Mesa do Rio", 48))
DINNER_AVERAGE = sum(price for _, price in DINNERS) // len(DINNERS)
TRANSIT_PASS, AIRPORT_VAN = 22, 24

FLIGHTS_TOTAL = TRAVELERS_SFO * FARE_SFO + TRAVELERS_JFK * FARE_JFK
HOTEL_TOTAL = PEOPLE * NIGHTS * TOP_PRICE
VENUE_TOTAL = VENUE_DAYS * VENUE_DAY
DINNER_TOTAL = PEOPLE * sum(price for _, price in DINNERS)
TRANSPORT_TOTAL = PEOPLE * (TRANSIT_PASS + AIRPORT_VAN)
TOTAL = FLIGHTS_TOTAL + HOTEL_TOTAL + VENUE_TOTAL + DINNER_TOTAL + TRANSPORT_TOTAL

FLIGHT_SITE = "https://flights.example.com/search"
STAY_SITE = "https://stays.example.com/lisbon"
VENUE_SITE = "https://venues.example.com/lisbon/alfama?seats=12&from=2027-03-10&to=2027-03-12"
DINNER_SITE = "https://tables.example.com/lisbon/alfama?party=12"
TRANSIT_SITE = "https://transit.example.com/lisbon/passes"
SPREADSHEET = "budget.xlsx"
REPORT = f"{world.OFFSITE}/reports/offsite-lisbon.html"

QUESTION = (
    "Two hotels tie on price: prefer the rooftop meeting room, or the one four "
    "minutes closer to the venue?"
)
QUESTION_ID = "ask-offsite-hotel-tie"
ANSWER = "The rooftop meeting room."

# The events the agent's printer stamps with its task (``taskId``).
TRANSCRIPT_TYPES = frozenset({
    "task_settings", "thinking_start", "thinking_delta", "thinking_end", "text_delta",
    "text_end", "tool_call", "tool_result", "system_output", "usage_info", "result",
    "followup_suggestion",
})


def _settings(
    task_id: int, chat_id: str, work_dir: str, parent: int | None = None,
    model: str = world.MODEL, budget: float = BUDGET, parallel: bool = True,
    tool_profile: str = "full",
) -> Event:
    """Return the ``task_settings`` event a task starts with.

    Its ``start_ts`` is the placeholder ``"@start"``: the task's start
    is known when the script is played (``daemon_run.js``) or stored
    (``_stored``).
    """
    settings: Event = {
        "model": model, "work_dir": work_dir, "is_parallel": parallel, "max_budget": budget,
        "start_ts": "@start", "chat_id": chat_id, "task_id": task_id,
        "is_subagent": parent is not None, "host": HOST,
    }
    if parent is not None:
        settings["parent_task_id"] = str(parent)
    settings["tool_profile"] = tool_profile
    return {"type": "task_settings", "settings": settings}


def _usage(tokens: int, cost: float, steps: int, budget: float = BUDGET) -> Event:
    """Return the ``usage_info`` event that ends a model step."""
    return {
        "type": "usage_info",
        "text": f"Steps: {steps}/10000, Total tokens: {tokens:,}, "
        f"Budget: ${cost:.4f}/${budget:.2f}, ",
        "total_tokens": tokens, "cost": f"${cost:.4f}", "cost_usd": cost,
        "total_steps": steps, "banked": [0.0, 0, 0],
    }


def _call(name: str, **fields: Any) -> Event:
    """Return a ``tool_call`` event; arguments the page has no field for go in ``extras``."""
    return {"type": "tool_call", "name": name, **fields}


def _done(name: str, content: str = "", **fields: Any) -> Event:
    """Return the ``tool_result`` event of a call of ``name``."""
    return {"type": "tool_result", "content": content, "is_error": False,
            "tool_name": name, **fields}


def _output(text: str) -> Event:
    """Return a ``system_output`` event: a streamed piece of a Bash call's output."""
    return {"type": "system_output", "text": text}


def _page(url: str, title: str, lines: tuple[str, ...]) -> str:
    """Return a web page as a web tool reads it back: its title, its address and ``lines``."""
    return "\n".join((f"Page: {title}", f"URL: {url}", "", *lines))


def _visit(url: str, title: str, lines: tuple[str, ...]) -> list[Event]:
    """Return a ``go_to_url`` call and the page it reads back."""
    return [_call("go_to_url", extras={"url": url}), _done("go_to_url", _page(url, title, lines))]


def _finished(summary: str, tokens: int, cost: float, steps: int) -> Event:
    """Return the ``result`` event of a task that finished with ``summary`` (HTML)."""
    return {
        "type": "result", "text": f"success: true\nis_continue: false\nsummary: {summary}",
        "total_tokens": tokens, "cost": f"${cost:.4f}", "cost_usd": cost, "step_count": steps,
        "success": True, "is_continue": False, "summary": summary,
    }


def _stream(kind: str, text: str) -> list[list[Event]]:
    """Return ``text`` as the event groups that stream it, a few words each.

    ``kind`` is ``"thinking"`` or ``"text"``: a Thinking opens with its
    first group, and the last group of either closes it.
    """
    words = text.split(" ")
    deltas = [" ".join(words[i:i + 4]) for i in range(0, len(words), 4)]
    groups: list[list[Event]] = [
        [{"type": f"{kind}_delta", "text": delta + " "}] for delta in deltas[:-1]
    ]
    groups.append([{"type": f"{kind}_delta", "text": deltas[-1]}, {"type": f"{kind}_end"}])
    if kind == "thinking":
        groups[0].insert(0, {"type": "thinking_start"})
    return groups


class _Timeline:
    """The steps of one tab of the live script, each at its time in the story."""

    def __init__(self, tab: str, task_id: int, start: float) -> None:
        self.tab = tab
        self.task_id = task_id
        self.clock = start
        self.calls = 0
        self.steps: list[Event] = []

    def add(
        self, phase: str, after: float, events: list[Event], pause: int = 450,
        fixed: bool = False,
    ) -> None:
        """Add a step ``after`` seconds of the story later.

        Args:
            phase: The part of the story the step belongs to.
            after: The seconds since the step before it.
            events: What the daemon sends.
            pause: The pause a film leaves after the step, in ms.
            fixed: ``after`` is the work's own time (a tool's run, a
                stream's pace), not a wait: a stored task that took
                longer than its timeline has longer waits only.
        """
        self.clock += after
        for event in events:
            if event["type"] == "tool_call":
                self.calls += 1
                event["callId"] = self.calls
            if event["type"] in TRANSCRIPT_TYPES:
                event["taskId"] = self.task_id
        self.steps.append({"phase": phase, "tab": self.tab, "at": self.clock, "fixed": fixed,
                           "events": events, "pauseMs": pause})

    def say(self, phase: str, after: float, kind: str, text: str) -> None:
        """Add the steps that stream ``text`` as a Thinking or as the model's text."""
        for n, group in enumerate(_stream(kind, text)):
            self.add(phase, 0.3 if n else after, group, pause=70, fixed=n > 0)

    def tool(self, phase: str, after: float, took: float, events: list[Event]) -> None:
        """Add a tool call and, ``took`` seconds later, the rest of its events."""
        self.add(phase, after, events[:1], pause=600)
        self.add(phase, took, events[1:], pause=350, fixed=True)


def _hotel_lines() -> tuple[str, ...]:
    """Return the hotel shortlist as the links of the search page."""
    return tuple(
        f'- link "{name}, ${price} a night, {perk}" [{11 + n}]'
        for n, (name, price, _walk, perk, _slug) in enumerate(HOTEL_LIST)
    )


def _hotel_page(index: int, extra: str) -> list[Event]:
    """Return the visit of the page of hotel ``index`` of the shortlist."""
    name, price, walk, _perk, slug = HOTEL_LIST[index]
    return _visit(f"{STAY_SITE}/{slug}", name, (
        f'- heading "{name}" [level=1]',
        f'- text "${price} a night, {PEOPLE} rooms free Mar 9 to Mar 13, '
        'free cancellation until Feb 23"',
        f'- text "{extra}"',
        f'- text "{walk} min walk to the riverfront"',
        '- button "Hold rooms for 48 hours" [31]',
    ))


FLIGHTS_RESULT = (
    f"<p>Best round trips for March 8 to 13: SFO to LIS at ${FARE_SFO} (1 stop in Newark, "
    f"14 h 05 m) for {TRAVELERS_SFO} travelers and JFK to LIS at ${FARE_JFK} (nonstop, "
    f"6 h 50 m) for {TRAVELERS_JFK}. Flights come to ${FLIGHTS_TOTAL:,}; both fares can be "
    "held until December 4.</p>"
)
HOTELS_RESULT = (
    f"<p>Three stays near Alfama have {PEOPLE} rooms free for March 9 to 13 under $220 a "
    "night: " + ", ".join(
        f"{name} at ${price} ({perk}, {walk} min walk to the riverfront)"
        for name, price, walk, perk, _slug in HOTEL_LIST
    ) + ". The first two tie on price.</p>"
)
VENUE_RESULT = (
    f"<p>{VENUE_NAME}, a riverfront workshop room for 16, is free March 10 to 12 at "
    f"${VENUE_DAY} a day (${VENUE_TOTAL:,}). Three group dinners are held at "
    + ", ".join(f"${price}" for _, price in DINNERS)
    + f" a person (${DINNER_TOTAL:,} for {PEOPLE}). A 72-hour transit pass and a shared "
    f"airport van come to ${TRANSIT_PASS + AIRPORT_VAN} a person (${TRANSPORT_TOTAL}).</p>"
)
SUBAGENT_RESULTS = {FLIGHTS: FLIGHTS_RESULT, HOTELS: HOTELS_RESULT, VENUE: VENUE_RESULT}
# What each sub-agent spent, step by step: (tokens, cost) running totals.
SUBAGENT_USAGE = {
    FLIGHTS: ((9_840, 0.0512), (19_960, 0.1034), (31_220, 0.1611), (38_300, 0.1987)),
    HOTELS: ((10_560, 0.0551), (22_840, 0.1183), (35_470, 0.1832), (48_900, 0.2519),
             (56_800, 0.2931)),
    VENUE: ((10_120, 0.0528), (21_400, 0.1109), (32_950, 0.1702), (40_700, 0.2104)),
}


def _subagent(
    task_id: int, start: float, intro: str, visits: list[tuple[float, list[Event]]],
) -> _Timeline:
    """Return the timeline of one sub-agent: its tab opens, it browses, it reports.

    Args:
        task_id: The sub-agent's task.
        start: When, in seconds of the story, ``run_parallel`` starts it.
        intro: The sentence it opens with.
        visits: Its tool calls: how long each takes and the call's events.
    """
    line = _Timeline(str(task_id), task_id, start)
    usage = SUBAGENT_USAGE[task_id]
    line.add("subagents", 0.6, [_settings(
        task_id, world.OFFSITE_CHAT_ID, world.OFFSITE, world.OFFSITE_TASK_ID,
    )])
    line.say("subagents", 1.4, "text", intro)
    for step, (took, events) in enumerate(visits):
        line.tool("subagents", 2.5, took, [*events, _usage(*usage[step], step + 1)])
    tokens, cost = usage[-1]
    line.add(f"subagent-done-{task_id}", 4.0, [
        _finished(SUBAGENT_RESULTS[task_id], tokens, cost, len(usage)),
        {"type": "task_done", "success": True, "startTs": "@start", "endTs": "@now",
         "subagent": True, "cron": False, "chatId": world.OFFSITE_CHAT_ID},
        {"type": "status", "running": False},
        {"type": "subagentDone", "tab_id": "@tab", "task_id": str(task_id), "tabId": ""},
    ], pause=900)
    return line


def _flights() -> _Timeline:
    """Return the flights sub-agent's timeline."""
    query = "&depart=2027-03-08&return=2027-03-13&travelers="
    return _subagent(FLIGHTS, 9.0, "Searching round trips for March 8 to 13 from both airports.", [
        (9.0, _visit(
            f"{FLIGHT_SITE}?from=SFO&to=LIS{query}{TRAVELERS_SFO}",
            "Round trips SFO to LIS, Mar 8 to Mar 13", (
                f'- heading "SFO to LIS, {TRAVELERS_SFO} travelers" [level=1]',
                '- button "Sort: lowest fare with one stop or fewer" [3]',
                f'- link "1 stop in Newark, 14 h 05 m, ${FARE_SFO} round trip" [7]',
                '- link "1 stop in Boston, 15 h 40 m, $871 round trip" [8]',
                f'- text "Group hold: {TRAVELERS_SFO} seats kept free until Dec 4"',
            ))),
        (8.0, _visit(
            f"{FLIGHT_SITE}?from=JFK&to=LIS{query}{TRAVELERS_JFK}",
            "Round trips JFK to LIS, Mar 8 to Mar 13", (
                f'- heading "JFK to LIS, {TRAVELERS_JFK} travelers" [level=1]',
                f'- link "Nonstop, 6 h 50 m, ${FARE_JFK} round trip" [7]',
                '- link "1 stop in Boston, 9 h 25 m, $547 round trip" [8]',
                f'- text "Group hold: {TRAVELERS_JFK} seats kept free until Dec 4"',
            ))),
        (7.0, [
            _call("get_page_content", extras={"text_only": "True"}),
            _done("get_page_content", "\n".join((
                "Page: Fare rules, JFK to LIS nonstop",
                f"URL: {FLIGHT_SITE}/fare-rules?from=JFK&to=LIS",
                "",
                "One checked bag and seat selection are included. Changes are free until",
                "30 days before departure. The SFO fare has the same rules.",
            ))),
        ]),
    ])


def _hotels() -> _Timeline:
    """Return the hotels sub-agent's timeline: the last of the three to finish."""
    search = world.STAYS_URL
    return _subagent(
        HOTELS, 9.4,
        f"Looking for stays near Alfama with {PEOPLE} rooms free for March 9 to 13.", [
            (10.0, _visit(search, "Lisbon stays near Alfama, Mar 9 to Mar 13", (
                f'- heading "9 stays with {PEOPLE} rooms free, under $220 a night" [level=1]',
                *_hotel_lines(),
                '- link "Show 6 more stays" [20]',
            ))),
            (11.0, _hotel_page(0, "Rooftop meeting room for 14, included for groups of 10")),
            (11.0, _hotel_page(1, "Courtyard rooms on two floors, quiet after 22:00")),
            (12.0, _hotel_page(2, "Breakfast included, tiled reading room")),
        ],
    )


def _venue() -> _Timeline:
    """Return the timeline of the sub-agent for the room, the dinners and the transport."""
    return _subagent(
        VENUE, 9.8, f"Checking meeting rooms for {PEOPLE}, group dinners and how to get around.", [
            (10.0, _visit(VENUE_SITE, "Meeting rooms in Alfama for 12, Mar 10 to Mar 12", (
                '- heading "3 rooms free on all three days" [level=1]',
                f'- link "{VENUE_NAME}, riverfront workshop room, seats 16, '
                f'${VENUE_DAY} a day" [5]',
                '- link "Sala da Colina, seats 12, $510 a day" [6]',
                '- link "Atelier do Miradouro, seats 20, $640 a day" [7]',
            ))),
            (12.0, _visit(DINNER_SITE, "Group dinners in Alfama, party of 12", tuple(
                f'- link "{name}, set menu ${price} a person, Mar {10 + n} at 19:30" [{4 + n}]'
                for n, (name, price) in enumerate(DINNERS)
            ))),
            (11.0, _visit(TRANSIT_SITE, "Lisbon transit passes and airport transfers", (
                f'- text "72-hour transit pass: ${TRANSIT_PASS} a person, metro, trams and buses"',
                f'- text "Shared airport van: ${AIRPORT_VAN} a person, round trip"',
            ))),
        ],
    )


BUDGET_SCRIPT = f"""uv run --with openpyxl python - <<'EOF'
from openpyxl import Workbook

lines = [
    ("Flights from SFO", {TRAVELERS_SFO}, {FARE_SFO}),
    ("Flights from JFK", {TRAVELERS_JFK}, {FARE_JFK}),
    ("{TOP_HOTEL}, {PEOPLE} rooms", {NIGHTS}, {PEOPLE} * {TOP_PRICE}),
    ("{VENUE_NAME} meeting room", {VENUE_DAYS}, {VENUE_DAY}),
    ("Group dinners", {len(DINNERS)}, {PEOPLE} * {DINNER_AVERAGE}),
    ("Transit pass and airport van", {PEOPLE}, {TRANSIT_PASS + AIRPORT_VAN}),
]
book = Workbook()
sheet = book.active
sheet.title = "Budget"
sheet.append(["Item", "Quantity", "Unit price", "Total"])
for row, (item, quantity, price) in enumerate(lines, start=2):
    sheet.append([item, quantity, price, f"=B{{row}}*C{{row}}"])
sheet.append(["Total for {PEOPLE} people", None, None, f"=SUM(D2:D{{len(lines) + 1}})"])
book.save("{SPREADSHEET}")
print("{SPREADSHEET}:", len(lines), "lines, total", sum(q * p for _, q, p in lines))
EOF"""

REPORT_HTML = f"""<h1>Lisbon offsite, March 9 to 13, 2027</h1>
<p>{PEOPLE} people, ${TOTAL:,} in total (${TOTAL // PEOPLE:,} each).</p>
<h2>Flights</h2>
<ul>
  <li>SFO to LIS: ${FARE_SFO} round trip, 1 stop in Newark, {TRAVELERS_SFO} travelers</li>
  <li>JFK to LIS: ${FARE_JFK} round trip, nonstop, {TRAVELERS_JFK} travelers</li>
</ul>
<h2>Hotels near Alfama</h2>
<ol>
""" + "".join(
    f"  <li>{name}: ${price} a night, {perk}, {walk} min walk to the venue</li>\n"
    for name, price, walk, perk, _slug in HOTEL_LIST
) + "</ol>\n"

DIGEST = (
    "- Split the research among three sub-agents: flights, hotels, and the meeting room "
    "with dinners and local transport.\n"
    f"- Flights: **${FARE_SFO}** round trip from SFO for {TRAVELERS_SFO} and "
    f"**${FARE_JFK}** from JFK for {TRAVELERS_JFK}.\n"
    f"- Hotels: {HOTEL_LIST[0][0]} and {HOTEL_LIST[1][0]} tie at **${TOP_PRICE}** a night; "
    f"the user preferred the rooftop meeting room, so {TOP_HOTEL} is the top pick.\n"
    f"- Built `{SPREADSHEET}` (total **${TOTAL:,}** for {PEOPLE} people) and wrote "
    "`reports/offsite-lisbon.html`."
)

OFFSITE_RESULT = (
    f"<p>The offsite comes to <strong>${TOTAL:,} for {PEOPLE} people</strong> "
    f"(${TOTAL // PEOPLE:,} each). Top pick: {TOP_HOTEL}, for its rooftop meeting room.</p>"
    "<table><thead><tr><th>Option</th><th>Details</th><th>Price</th></tr></thead><tbody>"
    f"<tr><td>Flight SFO to LIS</td><td>1 stop in Newark, 14 h 05 m, {TRAVELERS_SFO} "
    f"travelers</td><td>${FARE_SFO} round trip</td></tr>"
    f"<tr><td>Flight JFK to LIS</td><td>Nonstop, 6 h 50 m, {TRAVELERS_JFK} travelers</td>"
    f"<td>${FARE_JFK} round trip</td></tr>"
    + "".join(
        f"<tr><td>{name}</td><td>{perk.capitalize()}, {walk} min walk to the venue</td>"
        f"<td>${price} a night</td></tr>"
        for name, price, walk, perk, _slug in HOTEL_LIST
    )
    + "</tbody></table>"
    f"<p>The budget is in <code>{SPREADSHEET}</code>: flights ${FLIGHTS_TOTAL:,}, hotel "
    f"${HOTEL_TOTAL:,}, meeting room ${VENUE_TOTAL:,}, dinners ${DINNER_TOTAL:,}, local "
    f"transport ${TRANSPORT_TOTAL}. The comparison is in "
    "<code>reports/offsite-lisbon.html</code>.</p>"
)

# What the offsite task's own model calls add to its totals: (tokens, cost) a step.
MAIN_STEPS = ((21_480, 0.1124), (24_960, 0.1297), (27_310, 0.1418), (29_870, 0.1552),
              (31_240, 0.1624), (18_840, 0.0985))


class _Spend:
    """The offsite task's running totals: its own steps and what its sub-agents have spent."""

    def __init__(self) -> None:
        self.own = 0
        self.subagents: dict[int, tuple[int, float, int]] = {}

    def step(self) -> tuple[int, float, int]:
        """Add the task's next own model step and return the totals."""
        self.own += 1
        return self.totals()

    def subagent(self, task_id: int, usage: Event) -> tuple[int, float, int]:
        """Take what sub-agent ``task_id`` has spent so far; return the totals.

        Args:
            task_id: The sub-agent's task.
            usage: Its latest ``usage_info`` event, or its ``result``
                event, which holds the totals of its last step.
        """
        steps = usage["step_count"] if usage["type"] == "result" else usage["total_steps"]
        self.subagents[task_id] = (usage["total_tokens"], usage["cost_usd"], steps)
        return self.totals()

    def totals(self) -> tuple[int, float, int]:
        """Return the tokens, the cost and the steps of the task and its sub-agents so far."""
        spent = [*MAIN_STEPS[:self.own], *(usage[:2] for usage in self.subagents.values())]
        steps = self.own + sum(usage[2] for usage in self.subagents.values())
        return sum(s[0] for s in spent), round(sum(s[1] for s in spent), 4), steps


def _main(subagents: list[_Timeline]) -> _Timeline:
    """Return the offsite task's own timeline.

    The step of phase ``answer`` is what the daemon sends when the user
    answers the question: ``daemon_run.js`` plays it for the page's
    ``userAnswer`` command, with the answer the user typed.

    Args:
        subagents: The sub-agents' timelines: the task's totals grow
            with each step one of them ends.
    """
    line = _Timeline("main", world.OFFSITE_TASK_ID, 0.0)
    spend = _Spend()
    line.add("start", 0.6, [
        _settings(world.OFFSITE_TASK_ID, world.OFFSITE_CHAT_ID, world.OFFSITE),
    ])
    line.say("thinking", 0.8, "thinking", (
        "Flights from two cities, hotels near Alfama, and the meeting room with dinners and "
        "transport can be researched independently, so three sub-agents browsing in parallel "
        "are faster than one. The budget and the report depend on all three and come last."
    ))
    line.say("plan", 0.8, "text", (
        "I will split the research among three sub-agents, then build the budget and a short "
        "report from what they find."
    ))
    line.add("fanout", 1.2, [
        _call("run_parallel", description="Research flights, hotels and the venue in parallel",
              extras={"tasks": json.dumps(list(SUBAGENTS.values()))}),
        *({"type": "new_tab", "task_id": task_id, "parent_tab_id": "@tab", "taskId": ""}
          for task_id in SUBAGENTS),
    ], pause=1200)
    spend.step()
    progress = sorted(
        ((step["at"], sub.task_id, event) for sub in subagents for step in sub.steps
         for event in step["events"] if event["type"] in ("usage_info", "result")),
        key=itemgetter(0),
    )
    for at, task_id, usage in progress:
        line.add("subagents", at + 0.2 - line.clock,
                 [_usage(*spend.subagent(task_id, usage))], pause=0)
    line.add("fanout-result", max(sub.clock for sub in subagents) + 1.5 - line.clock, [
        _done("run_parallel", "\n\n".join(
            f"[{n + 1}] {task}\n{SUBAGENT_RESULTS[task_id]}"
            for n, (task_id, task) in enumerate(SUBAGENTS.items())
        )),
        _usage(*spend.totals()),
    ], pause=900)
    line.say("ask", 1.5, "text", (
        "The research is in and all three hotels are within a 10-minute walk of the venue. "
        "Two of them cost the same, so one question decides the top pick."
    ))
    line.add("question", 1.0, [
        _call("ask_user_question", extras={"question": QUESTION}),
        {"type": "askUser", "question": QUESTION, "questionId": QUESTION_ID},
    ], pause=2500)
    line.add("answer", 13.0, [
        {"type": "askUserDone"},
        _done("ask_user_question", ANSWER),
        _usage(*spend.step()),
    ], pause=600)
    line.say("budget", 1.5, "text", (
        f"Going with {TOP_HOTEL}. Building the budget for {PEOPLE} people."
    ))
    line.tool("budget", 1.0, 7.0, [
        _call("Bash", description=f"Build {SPREADSHEET} with openpyxl", command=BUDGET_SCRIPT),
        _output(f"{SPREADSHEET}: 6 lines, total {TOTAL}\n"),
        _done("Bash"),
        _usage(*spend.step()),
    ])
    line.tool("report", 2.5, 1.2, [
        _call("Write", path=REPORT, lang="html", content=REPORT_HTML),
        _done("Write", f"Successfully wrote {len(REPORT_HTML)} characters to {REPORT}",
              path=REPORT),
        _usage(*spend.step()),
    ])
    line.tool("summary", 4.0, 0.3, [
        _call("summary", description=DIGEST), _done("summary"), _usage(*spend.step()),
    ])
    line.add("result", 9.0, [_finished(OFFSITE_RESULT, *spend.step())], pause=1500)
    line.add("done", 0.4, [
        {"type": "task_done", "success": True, "startTs": "@start", "endTs": "@now",
         "subagent": False, "cron": False, "chatId": world.OFFSITE_CHAT_ID},
        {"type": "followup_suggestion", "text": world.OFFSITE_FOLLOWUP},
        {"type": "status", "running": False},
    ], pause=1500)
    return line


def _offsite() -> list[_Timeline]:
    """Return the timelines of the offsite task: its own, then its sub-agents'."""
    subagents = [_flights(), _hotels(), _venue()]
    return [_main(subagents), *subagents]


def _live(lines: list[_Timeline]) -> list[Event]:
    """Return the live script: the steps of ``lines`` in the order of the story.

    A step's ``storyMs`` is how long after the step before it the story
    has it happen (the page's clock may be advanced by it); its
    ``pauseMs`` is the pause a film leaves after it.
    """
    steps = sorted((step for line in lines for step in line.steps), key=itemgetter("at"))
    clock = 0.0
    for step in steps:
        step["storyMs"] = round((step["at"] - clock) * 1000)
        clock = step["at"]
    return steps


# The Task Progress reports of the offsite task.  The film's daemon writes one a minute
# after the task starts, then every ten minutes, and whenever the refresh button is
# pressed.  That schedule is the film's own: under it the task's first report comes with
# the press on refresh of the Task Info scene (the real daemon runs the first one with
# the task's first poll, the next five minutes later while the task's chat is on a
# screen and half an hour later otherwise, and one when the user comes back to the chat
# from another: task_update.py).  What a report says depends on how far the task is.
# Each: the phase of the live script from whose first step the report holds, what
# writing it costs, the seconds the report says are left (at least, most likely, at
# most: the range the /eta agent states, which the panel shows as it is), and the report.
FIRST_UPDATE_S = 60
UPDATE_INTERVAL_S = 600
UPDATES = (
    ("fanout", 0.0096, 34, 100, 262, (
        "<p>Three sub-agents are researching in parallel: one compares flights from SFO and "
        "JFK, one shortlists hotels near Alfama, one checks the meeting room, dinners and "
        "local transport. Nothing is decided yet.</p>"
    )),
    (f"subagent-done-{FLIGHTS}", 0.0104, 29, 70, 175, (
        f"<p>Flights are compared: ${FARE_SFO} round trip from SFO and ${FARE_JFK} from JFK. "
        "The hotels and the meeting room are still being researched. The budget spreadsheet "
        "and the report come next.</p>"
    )),
    (f"subagent-done-{VENUE}", 0.0113, 23, 55, 140, (
        f"<p>Flights are compared: ${FARE_SFO} round trip from SFO and ${FARE_JFK} from JFK. "
        f"The meeting room is found: {VENUE_NAME}, ${VENUE_DAY} a day. The hotel shortlist is "
        "still being checked. The budget spreadsheet and the report come next.</p>"
    )),
    ("fanout-result", 0.0121, 17, 45, 122, (
        "<p>The research is complete: flights, the meeting room and three hotels under $220 "
        "a night. Two hotels cost the same, so one question to you decides the top pick. "
        "The budget spreadsheet and the report follow your answer.</p>"
    )),
    ("budget", 0.0127, 11, 30, 79, (
        f"<p>The research is complete and the hotel question is answered: {TOP_HOTEL}. "
        "The budget spreadsheet is being built; the report and the final summary are "
        "left.</p>"
    )),
)


def _updates(steps: list[Event]) -> list[Event]:
    """Return the Task Progress reports, each with the index of the step it holds from."""
    phases = [step["phase"] for step in steps]
    return [
        {"fromStep": phases.index(phase), "cost": cost, "etaS": best,
         "etaLowS": low, "etaHighS": high, "content": content}
        for phase, cost, low, best, high, content in UPDATES
    ]


def _stored(line: _Timeline, start: int, end: int) -> list[Event]:
    """Return a timeline as the transcript the daemon stores of it.

    Args:
        line: The task's timeline.
        start: When the task started, in epoch ms.
        end: When its last event happened: the timeline's waits are
            stretched so that it ends there.
    """
    after = [0.0, *(b["at"] - a["at"] for a, b in pairwise(line.steps))]
    waits = sum(delta for delta, step in zip(after, line.steps, strict=True) if not step["fixed"])
    scale = ((end - start) / 1000 - (sum(after) - waits)) / waits
    clock = start / 1000
    events = []
    for delta, step in zip(after, line.steps, strict=True):
        clock += delta if step["fixed"] else delta * scale
        ts = round(clock * 1000)
        for event in step["events"]:
            if event["type"] in TRANSCRIPT_TYPES or event["type"] == "task_done":
                text = json.dumps({**event, "ts": ts}).replace('"@start"', str(start))
                event = json.loads(text.replace('"@now"', str(ts)))
                event.pop("taskId", None)
                events.append(event)
    return events


class _Totals:
    """A history row's totals, spread over the ``usage_info`` events of its task's transcript.

    What a sub-agent spent is the task's own from its report on
    (``collect``), as the daemon counts it; the rest is spread evenly.
    """

    def __init__(self, row: Event) -> None:
        self.row = row
        self.events: list[Event] = []
        # The tokens, dollars and steps of the sub-agents that have reported,
        # and that sum as it stood at each usage event.
        self.collected = (0, 0.0, 0)
        self.held: list[tuple[int, float, int]] = []

    def usage(self) -> Event:
        """Return the next ``usage_info`` event of the task; ``fill`` gives it its numbers."""
        event: Event = {"type": "usage_info"}
        self.events.append(event)
        self.held.append(self.collected)
        return event

    def collect(self, tokens: int, cost: float, steps: int) -> None:
        """Count what a sub-agent that has just reported spent: the next usage events hold it."""
        held = self.collected
        self.collected = (held[0] + tokens, held[1] + cost, held[2] + steps)

    def fill(self, finished: bool) -> None:
        """Give the usage events the sub-agents' spending by then and growing shares of the rest.

        Args:
            finished: The task has a result, whose step spends the last
                share; a running task's last usage event is its totals.
        """
        row = self.row
        parts = len(self.events) + finished
        tokens, cost, steps = self.collected
        for part, (event, held) in enumerate(zip(self.events, self.held, strict=True), start=1):
            share = part / parts
            event.update(_usage(
                held[0] + round((row["tokens"] - tokens) * share),
                round(held[1] + (row["cost"] - cost) * share, 4),
                max(1, held[2] + round((row["steps"] - steps) * share)), row["max_budget"],
            ))


def _row_settings(row: Event) -> Event:
    """Return the ``task_settings`` event of the task of history row ``row``."""
    return _settings(
        int(row["task_id"]), row["id"], row["work_dir"],
        model=row["model"], budget=row["max_budget"], parallel=row["is_parallel"],
    )


def _row_end(line: _Timeline, row: Event, totals: _Totals, summary: str, followup: str) -> None:
    """End the stored task of ``row``: its result and what the daemon sends after it."""
    totals.fill(finished=True)
    result = _finished(summary, row["tokens"], row["cost"], row["steps"])
    if row["failed"]:
        result.update(success=False, text=f"success: false\nsummary: {summary}")
    done: list[Event] = [{"type": "task_done", "success": not row["failed"], "startTs": "@start",
                          "endTs": "@now", "subagent": False, "cron": False}]
    if followup:
        done.append({"type": "followup_suggestion", "text": followup})
    line.add("result", 6.0, [result])
    line.add("done", 0.2, done, fixed=True)


COUPONS = f"{world.STOREFRONT}/{world.CHECKOUT_FILE}"
TEST_FILE, TEST_NAME = world.CHECKOUT_TEST.split("::")
PR_URL = f"https://git.example.com/{world.USER}/storefront/pull/{world.CHECKOUT_PR}"
CHECKOUT_FOLLOWUP = (
    "Use the time an order was placed as the clock in totals.compute, so a checkout that "
    "starts before midnight keeps its discount."
)

CI_RUNS = """STATUS  TITLE                     WORKFLOW  BRANCH  EVENT     ID     ELAPSED  AGE
X       Nightly tests, 23:55 UTC  tests     main    schedule  88213  4m51s    about 17 hours ago
✓       Nightly tests, 23:55 UTC  tests     main    schedule  88102  4m12s    about 1 day ago
X       Nightly tests, 23:55 UTC  tests     main    schedule  87990  4m49s    about 2 days ago
✓       Nightly tests, 23:55 UTC  tests     main    schedule  87871  4m08s    about 3 days ago
X       Nightly tests, 23:55 UTC  tests     main    schedule  87754  4m53s    about 4 days ago
"""

# The stored chat reads, edits and tests the files of data_content.py's
# repository.  The three test outputs are what pytest printed for that
# repository: the commit before the fix with the clock at 23:59:12 UTC
# on November 30 (the nightly run's failure), then the fixed commit.


def _part(text: str, start: str, end: str = "") -> str:
    """Return ``text`` from the marker ``start`` up to the marker ``end`` (or to its end)."""
    begin = text.index(start)
    return text[begin:text.index(end, begin)] if end else text[begin:]


# The test as the agent reads it: the helper it calls and the test itself.
OLD_TEST = _part(data_content.TEST_COUPONS_HEAD, "def winter15", "\n\ndef test_coupon_expired")
OLD_TEST_LINE = data_content.TEST_COUPONS_HEAD[
    :data_content.TEST_COUPONS_HEAD.index("def winter15")
].count("\n") + 1

CI_FAILURE = f"""______________________ {TEST_NAME} _______________________

    def {TEST_NAME}() -> None:
>       assert not is_expired(winter15(date.today()))
E       AssertionError: assert not True
E        +  where True = is_expired(Coupon(code='WINTER15', percent_off=15, \
expires_on=datetime.date(2026, 11, 30), minimum_subtotal=Decimal('50')))
E        +    where Coupon(code='WINTER15', percent_off=15, \
expires_on=datetime.date(2026, 11, 30), minimum_subtotal=Decimal('50')) = \
winter15(datetime.date(2026, 11, 30))
--
=========================== short test summary info ============================
FAILED {world.CHECKOUT_TEST} - As...
FAILED {TEST_FILE}::test_check_rejects_a_subtotal_under_the_minimum
FAILED {TEST_FILE}::test_discount_is_rounded_to_cents[50.00-7.50]
FAILED {TEST_FILE}::test_discount_is_rounded_to_cents[125.00-18.75]
FAILED {TEST_FILE}::test_discount_is_rounded_to_cents[56.30-8.45]
5 failed, 50 passed in 0.04s
"""

# The fix as two edits of coupons.py (the expiry check with its two
# callers, then the imports and the clock) and one of the tests.
LOGIC = "def is_expired("
IMPORTS, CLASSES = "from ", "@dataclass"
TESTS = "from datetime"

REPEATED_RUN = """........................................................................ [ 30%]
........................................................................ [ 60%]
........................................................................ [ 90%]
........................                                                 [100%]
240 passed in 0.04s
"""

FULL_RUN = """............................................................             [100%]
60 passed in 0.03s
"""

CHECKOUT_RESULT = (
    f'<p><strong>The flaky test is fixed</strong> and pull request <a href="{PR_URL}">'
    f"#{world.CHECKOUT_PR}</a> is open on branch <code>{world.CHECKOUT_BRANCH}</code>.</p>"
    "<ul>"
    "<li><strong>Why it failed:</strong> <code>is_expired</code> compared the server's "
    "clock with 23:59 of the coupon's last day. The nightly run starts at 23:55 UTC, so on "
    "a slow day the coupon tests ran inside that last minute and five of them failed "
    "together.</li>"
    f"<li><strong>What changed:</strong> <code>{world.CHECKOUT_FILE}</code> compares dates "
    "in the store's time zone and takes the clock as an argument. The tests stop the clock "
    "at the first and at the last minute of the day.</li>"
    "<li><strong>Also fixed for customers:</strong> on a server that runs in UTC a coupon "
    "ended at 3:59 pm Pacific on its last day. It now lasts until midnight.</li>"
    "<li><strong>Checked:</strong> the coupon tests passed 20 times in a row and the full "
    "suite passes (60 tests).</li>"
    "</ul>"
)


def _checkout(row: Event) -> _Timeline:
    """Return the timeline of the developer task: the flaky test found, fixed and sent as a PR."""
    start = row["startTs"] // 1000
    name = f"wt-{start + 398}-5d2e8c1a"
    worktree = f"{world.STOREFRONT}/.kiss-worktrees/kiss_{name}"
    line = _Timeline("main", world.CHECKOUT_TASK_ID, 0.0)
    totals = _Totals(row)
    line.add("start", 0.5, [_row_settings(row)])
    line.say("thinking", 1.0, "thinking", (
        "A test that fails only sometimes usually depends on time, ordering or shared "
        "state. The CI history shows when it fails, so I will look there before reading "
        "any code."
    ))
    line.tool("ci", 2.0, 3.0, [
        _call("Bash", description="List the recent nightly test runs",
              command="gh run list --workflow tests --event schedule --limit 5"),
        _output(CI_RUNS), _done("Bash"), totals.usage(),
    ])
    line.say("ci", 4.0, "text", (
        "Only the nightly run fails, and only on its three slowest days. Here is the "
        "failure itself."
    ))
    line.tool("ci", 2.0, 4.0, [
        _call("Bash", description="Show the failing test of the last nightly run",
              command="gh run view 88213 --log-failed | sed 's/^.*Z //' | "
              "grep -A 6 -e '_ test_coupon_valid' -e 'short test summary'"),
        _output(CI_FAILURE), _done("Bash"), totals.usage(),
    ])
    line.tool("read", 5.0, 0.4, [
        _call("Read", path=COUPONS, lang="python"),
        _done("Read", data_content.COUPONS_HEAD, path=COUPONS), totals.usage(),
    ])
    line.tool("read", 4.0, 0.4, [
        _call("Read", path=f"{world.STOREFRONT}/{TEST_FILE}", lang="python",
              extras={"start_line": str(OLD_TEST_LINE),
                      "max_lines": str(OLD_TEST.count("\n") + 1)}),
        _done("Read", OLD_TEST, path=f"{world.STOREFRONT}/{TEST_FILE}",
              start_line=OLD_TEST_LINE),
        totals.usage(),
    ])
    line.say("finding", 9.0, "text", (
        "Found it. `is_expired` takes 23:59 of the coupon's last day and compares it with "
        "`datetime.now()`, the server's own clock. The nightly run starts at 23:55 UTC and "
        "reaches the coupon tests about four minutes later. On a slow day that is after "
        "23:59:00, and every test that uses a coupon expiring today fails. Customers are hit "
        "harder: the server runs in UTC, so a coupon ends at 3:59 pm Pacific on its last "
        "day. I will compare dates in the store's time zone and let the caller pass the "
        "clock, so the tests can stop it."
    ))
    line.tool("branch", 3.0, 0.6, [
        _call("Bash", description="Start the fix branch",
              command=f"git switch -c {world.CHECKOUT_BRANCH}"),
        _output(f"Switched to a new branch '{world.CHECKOUT_BRANCH}'\n"), _done("Bash"),
        totals.usage(),
    ])
    line.tool("branch", 2.0, 1.1, [
        _call("create_worktree"),
        _done("create_worktree", (
            f"Created worktree {worktree} on branch 'kiss/{name}' (from "
            f"'{world.CHECKOUT_BRANCH}'). The work dir is now {worktree}: relative paths and "
            "Bash commands use it. Call commit_and_merge when the work is complete and "
            "verified."
        )),
        totals.usage(),
    ])
    edits = (
        (world.CHECKOUT_FILE, _part(data_content.COUPONS_HEAD, LOGIC),
         _part(data_content.COUPONS_FIXED, LOGIC)),
        (world.CHECKOUT_FILE, _part(data_content.COUPONS_HEAD, IMPORTS, CLASSES),
         _part(data_content.COUPONS_FIXED, IMPORTS, CLASSES)),
        (TEST_FILE, _part(data_content.TEST_COUPONS_HEAD, TESTS),
         _part(data_content.TEST_COUPONS_FIXED, TESTS)),
    )
    for path, old, new in edits:
        line.tool("edit", 5.0, 0.4, [
            _call("Edit", path=f"{worktree}/{path}", lang="python", old_string=old,
                  new_string=new),
            _done("Edit", f"Successfully replaced 1 occurrence(s) in {worktree}/{path}\n",
                  path=f"{worktree}/{path}"),
            totals.usage(),
        ])
    line.tool("verify", 4.0, 3.0, [
        _call("Bash", description="Run the coupon tests 20 times",
              command=f"uv run pytest {TEST_FILE} --count 20 -q"),
        _output(REPEATED_RUN), _done("Bash"), totals.usage(),
    ])
    line.tool("verify", 3.0, 1.2, [
        _call("Bash", description="Run the whole test suite", command="uv run pytest -q"),
        _output(FULL_RUN), _done("Bash"), totals.usage(),
    ])
    line.tool("merge", 4.0, 9.0, [
        _call("commit_and_merge"),
        _done("commit_and_merge", (
            f"Successfully merged branch 'kiss/{name}'. The work dir is {world.STOREFRONT} "
            "again."
        )),
        totals.usage(),
    ])
    line.tool("pr", 3.0, 6.0, [
        _call("Bash", description="Push the branch and open the pull request",
              command=f"git push -u origin {world.CHECKOUT_BRANCH} && "
              "gh pr create --base main --fill"),
        _output(
            f"branch '{world.CHECKOUT_BRANCH}' set up to track "
            f"'origin/{world.CHECKOUT_BRANCH}'.\n"
            f"Creating pull request for {world.CHECKOUT_BRANCH} into main in "
            f"{world.USER}/storefront\n\n{PR_URL}\n"
        ),
        _done("Bash"), totals.usage(),
    ])
    _row_end(line, row, totals, CHECKOUT_RESULT, CHECKOUT_FOLLOWUP)
    return line


# ---- The long build: one prompt, its sub-agents dispatched and awaited, a pull request ----

# What the task has spent when it is done: its sub-agents' share as each of them
# reports, the rest spread over its steps (``_Totals``).
ADMIN_TOTALS = {
    "tokens": data_build.TOKENS, "cost": data_build.COST, "steps": data_build.STEPS,
    "max_budget": world.ADMIN_BUDGET,
}
# The background jobs of the two runs of the whole suite.
SUITE_JOBS = ("j3f8a1c20", "j9d24e7b6")
SUITE_COMMAND = "uv run pytest tests/admin -q -n 16"


def _wait(line: _Timeline, second: float) -> float:
    """Return the seconds from the present of ``line`` to ``second`` of its story: one at least."""
    return max(second - line.clock, 1.0)


def _job(agent: data_build.Agent) -> str:
    """Return the id of the job ``run_agent`` started ``agent`` as."""
    return f"agent-{zlib.crc32(agent.text.encode()):08x}"


def _passed(second: float) -> int:
    """Return how many tests the sub-agents done by ``second`` of the build have added."""
    return sum(agent.tests for agent in data_build.AGENTS if agent.end * 3600 <= second)


def _digest(area: str, passed: int) -> str:
    """Return the ``summary`` the build writes when ``area`` is done and ``passed`` tests pass."""
    mine = [agent for agent in data_build.AGENTS if agent.area == area]
    broken = sum(agent.findings for agent in mine if agent.role == data_build.TEST)
    found = sum(agent.findings for agent in mine if agent.role == data_build.REVIEW)
    fixer = mine[-1]
    return (
        f"- **{area.capitalize()}** is done: {len(mine)} sub-agents.\n"
        f"- The testers broke {broken} things and fixed them.\n"
        f"- The review had {found} findings: {fixer.tests} fixed, each with a test, "
        f"{fixer.findings} answered with evidence.\n"
        f"- {passed:,} tests pass on the branch so far."
    )


def _suite(line: _Timeline, totals: _Totals, job: str, start: float, end: float, what: str) -> None:
    """Add a run of the whole suite as a background job, waited for from ``start`` to ``end``."""
    line.tool("suite", _wait(line, start - 10), 2.0, [
        _call("Bash", description=what, command=SUITE_COMMAND, extras={"background": "True"}),
        _done("Bash", f"Started background job {job}. Block on it with bash_job."),
        totals.usage(),
    ])
    line.add("suite", _wait(line, start), [
        _call("bash_job", extras={"job_id": job, "action": "wait"}),
    ], fixed=True)
    line.add("suite", _wait(line, end), [
        _done("bash_job", f"Job {job}: exited with code 0\n{data_build.TESTS:,} passed"),
        totals.usage(),
    ])


def _closed(line: _Timeline, totals: _Totals, area: str, worktree: str) -> None:
    """Add what the build does when the last sub-agent of ``area`` has reported.

    After the research it writes the design; after an area it runs the
    tests and sums the area up.  The last round is closed by ``_shipped``.
    """
    if area == data_build.STUDY:
        path = f"{worktree}/{data_build.DESIGN_FILE}"
        line.tool("design", 2400.0, 1.0, [
            _call("Write", path=path, lang="markdown", content=data_build.DESIGN),
            _done("Write", f"Successfully wrote {len(data_build.DESIGN)} characters to {path}",
                  path=path),
            totals.usage(),
        ])
    elif area != data_build.WHOLE:
        passed = _passed(line.clock)
        line.tool("verify", 60.0, 360.0, [
            _call("run_commands_parallel", description=f"Run the tests of {area}, a split a core"),
            _done("run_commands_parallel", f"16 commands, all exit 0: {passed:,} passed"),
            totals.usage(),
        ])
        line.tool("summary", 20.0, 0.3, [
            _call("summary", description=_digest(area, passed)), _done("summary"), totals.usage(),
        ])


# Once the shell is built the task serves its branch on the build machine and shows
# Maya the page, which gains an area whenever one is built: what it says then, and
# the job of its development server.
SERVED = (
    "The shell is built. I am serving the branch on this machine and showing it in a "
    "Browser tab, so you can look in at any time: the page gains an area whenever one "
    "is built."
)
SERVE_JOB = "j51c07ae9"


def _admin_page(second: float) -> str:
    """Return the admin as a web tool reads it back at ``second`` of the build."""
    admin = data_content.browser_page("admin")
    _shell, *areas = data_build.built(second / 3600)
    names = ("Home", *(area.capitalize() for area in areas))
    return _page(admin["url"], admin["title"], (
        '- navigation "Areas":',
        *(f'  - [{n}] button "{name}"' for n, name in enumerate(names, 1)),
        "- main:",
        '  - heading "Good morning, Maya" [level=1]',
        "  - text: Signed in as Owner",
    ))


def _served(line: _Timeline, totals: _Totals) -> None:
    """Add the development server of the build and its page, shown in a Browser tab.

    The film opens the tab between the steps ``show`` and ``shown``, as
    the real tool does between its call and its result.
    """
    line.say("serve", 30.0, "text", SERVED)
    line.tool("serve", 2.0, 4.0, [
        _call("Bash", description="Serve the branch on the build machine", command="make dev",
              extras={"background": "True"}),
        _done("Bash", f"Started background job {SERVE_JOB}. Block on it with bash_job."),
        totals.usage(),
    ])
    line.tool("serve", 2.0, 3.0, [
        _call("go_to_url", extras={"url": world.ADMIN_URL}),
        _done("go_to_url", _admin_page(line.clock)), totals.usage(),
    ])
    line.add("show", 1.0, [_call("show_browser", extras={"visible": "True"})], pause=0)
    line.add("shown", 2.5, [
        _done("show_browser", _admin_page(line.clock)), totals.usage(),
    ], pause=0, fixed=True)


def _shipped(line: _Timeline, totals: _Totals, worktree: str) -> None:
    """Add the end of the build: its page put away, the suite twice, the merge, the pull request."""
    line.add("hide", 30.0, [_call("show_browser", extras={"visible": "False"})], pause=0)
    line.add("hidden", 2.5, [
        _done("show_browser", _admin_page(line.clock)), totals.usage(),
    ], pause=0, fixed=True)
    base = (world.ADMIN_MINUTES - data_build.TAIL) * 60
    first, second = (
        (base + start * 60, base + end * 60, what)
        for start, end, what in (data_build.SUITE, data_build.MERGED_SUITE)
    )
    _suite(line, totals, SUITE_JOBS[0], *first)
    line.tool("summary", 60.0, 0.3, [
        _call("summary", description=_digest(data_build.WHOLE, data_build.TESTS)),
        _done("summary"), totals.usage(),
    ])
    merge_start, merge_end = (base + minute * 60 for minute in data_build.MERGE)
    line.tool("merge", _wait(line, merge_start), merge_end - merge_start, [
        _call("commit_and_merge"),
        _done("commit_and_merge", (
            f"Successfully merged branch 'kiss/{Path(worktree).name.removeprefix('kiss_')}' into "
            f"'{world.ADMIN_BRANCH}'. The work dir is {world.LINUX_STOREFRONT} again."
        )),
        totals.usage(),
    ])
    _suite(line, totals, SUITE_JOBS[1], *second)
    line.tool("pr", _wait(line, base + data_build.TAIL * 60 - 12.2), 6.0, [
        _call("Bash", description="Push the branch and open the pull request",
              command=f"git push -u origin {world.ADMIN_BRANCH} && gh pr create --base main --fill"),
        _output(
            f"branch '{world.ADMIN_BRANCH}' set up to track 'origin/{world.ADMIN_BRANCH}'.\n"
            f"Creating pull request for {world.ADMIN_BRANCH} into main in "
            f"{world.USER}/storefront\n\n{data_build.PR_URL}\n"
        ),
        _done("Bash"), totals.usage(),
    ])
    totals.fill(finished=True)
    line.add("result", 6.0, [
        _finished(data_build.RESULT, data_build.TOKENS, data_build.COST, data_build.STEPS),
    ], pause=1500)
    line.add("done", 0.2, [
        {"type": "task_done", "success": True, "startTs": "@start", "endTs": "@now",
         "subagent": False, "cron": False, "chatId": world.ADMIN_CHAT_ID},
        {"type": "followup_suggestion", "text": data_build.FOLLOWUP},
        {"type": "status", "running": False},
    ], pause=1500)


def _admin_settings(task_id: int, model: str, parent: int | None = None) -> Event:
    """Return the ``task_settings`` event of the build or of one of its sub-agents.

    They run on the build machine, in the store's repository there.
    """
    event = _settings(
        task_id, world.ADMIN_CHAT_ID, world.LINUX_STOREFRONT, parent, model, world.ADMIN_BUDGET,
    )
    event["settings"]["host"] = world.BUILD_MACHINE
    return event


def _hand(task_id: int, agent: data_build.Agent, start: float) -> _Timeline:
    """Return the timeline of one sub-agent of the build: its tab opens, hours later it reports.

    Args:
        task_id: The sub-agent's task.
        agent: Its place in the schedule.
        start: When, in seconds of the story, ``run_agent`` has started it.
    """
    line = _Timeline(str(task_id), task_id, start)
    line.add("subagents", 0.6, [
        _admin_settings(task_id, data_build.MODELS[agent.role], world.ADMIN_TASK_ID),
    ], pause=0)
    # A second before the task itself is told of the report.
    line.add(f"subagent-done-{task_id}", agent.end * 3600 - 1.0 - line.clock, [
        _finished(f"<p>{escape(agent.report)}</p>", *data_build.spent(agent)),
        {"type": "task_done", "success": True, "startTs": "@start", "endTs": "@now",
         "subagent": True, "cron": False, "chatId": world.ADMIN_CHAT_ID},
        {"type": "status", "running": False},
        {"type": "subagentDone", "tab_id": "@tab", "task_id": str(task_id), "tabId": ""},
    ], pause=0)
    return line


def _admin() -> list[_Timeline]:
    """Return the timelines of the long build: the task's own, then its sub-agents'.

    They are made from ``data_build.AGENTS``: the task dispatches each
    sub-agent when its hours begin and is told of its report when they
    end, so what the film plays agrees with the chart of the chat's
    Timeline line (``data_build.run``).  A step ``look-<hour>`` with no
    event stands where the film looks in (``data_build.LOOKS``): the
    film cuts to it, and the progress report on show then is of that hour.
    """
    name = f"wt-{world.NOW_MS // 1000 + 460}-8a41c9e2"
    worktree = f"{world.LINUX_STOREFRONT}/.kiss-worktrees/kiss_{name}"
    line = _Timeline("main", world.ADMIN_TASK_ID, 0.0)
    totals = _Totals(ADMIN_TOTALS)
    hands = []
    line.add("start", 0.5, [_admin_settings(world.ADMIN_TASK_ID, world.MODEL)])
    line.say("thinking", 1.0, "thinking", data_build.THOUGHT)
    line.say("plan", 2.0, "text", data_build.PLAN)
    line.tool("branch", 3.0, 1.1, [
        _call("Bash", description="Start the branch of the build",
              command=f"git switch -c {world.ADMIN_BRANCH}"),
        _output(f"Switched to a new branch '{world.ADMIN_BRANCH}'\n"), _done("Bash"),
        totals.usage(),
    ])
    line.tool("branch", 2.0, 1.1, [
        _call("create_worktree"),
        _done("create_worktree", (
            f"Created worktree {worktree} on branch 'kiss/{name}' (from "
            f"'{world.ADMIN_BRANCH}'). The work dir is now {worktree}: relative paths and "
            "Bash commands use it. Call commit_and_merge when the work is complete and "
            "verified."
        )),
        totals.usage(),
    ])
    agents = data_build.AGENTS
    closing = {agent.area: agent for agent in sorted(agents, key=attrgetter("end"))}
    shell = max(
        (a for a in agents if a.area == data_build.SHELL[0] and a.role == data_build.BUILD),
        key=attrgetter("end"),
    )
    moments = sorted(
        [(agent.start * 3600, False, n) for n, agent in enumerate(agents)]
        + [(agent.end * 3600, True, n) for n, agent in enumerate(agents)]
    )
    looks = list(data_build.LOOKS)
    for second, reported, n in moments:
        while looks and looks[0] * 3600 < second:
            hour = looks.pop(0)
            line.add(f"look-{hour}", _wait(line, hour * 3600), [], pause=0)
        agent = agents[n]
        task_id = world.ADMIN_TASK_ID + 1 + n
        if not reported:
            line.tool("dispatch", _wait(line, second), 2.0, [
                _call("run_agent", description=f"{agent.role.capitalize()}: {agent.part}",
                      extras={"task": agent.text, "model": data_build.MODELS[agent.role],
                              "wait": "false"}),
                _done("run_agent", f"Started {_job(agent)}. Collect its result with agent_job."),
                {"type": "new_tab", "task_id": task_id, "parent_tab_id": "@tab", "taskId": ""},
                totals.usage(),
            ])
            hands.append(_hand(task_id, agent, line.clock))
            continue
        line.add("report", min(20.0, _wait(line, second) / 2), [
            _call("agent_job", extras={"job_id": "", "action": "wait_any"}),
        ], fixed=True)
        totals.collect(*data_build.spent(agent))
        line.add("report", _wait(line, second), [
            _done("agent_job", f"{_job(agent)} is done.\n{agent.report}"), totals.usage(),
        ])
        if agent is shell:
            _served(line, totals)
        if closing[agent.area] is agent:
            _closed(line, totals, agent.area, worktree)
    _shipped(line, totals, worktree)
    return [line, *hands]


# The steps of the build that change what a progress report says of it, and the film's looks.
REPORTED = frozenset({
    "dispatch", "report", "design", "verify", "suite", "merge", "pr",
    *(f"look-{hour}" for hour in data_build.LOOKS),
})
# The film cuts through the build's days, so its daemon writes the build's
# reports two minutes apart at most: the one on show after a cut is of that hour.
ADMIN_UPDATE_INTERVAL_S = 120


def _admin_reports(steps: list[Event]) -> list[Event]:
    """Return the progress reports of the build, each with the index of the step it holds from.

    A report says what the schedule has of its step's hour
    (``data_build.progress``) and how long the task still runs.  The
    film moves the clock to a step's time before it plays the step
    (``storyboard.story``), and the chat asks for the progress as the
    clock moves: the report of a step is the one to write by then, so
    it holds from the step before its own.
    """
    total = world.ADMIN_MINUTES * 60
    return [
        {"fromStep": index - 1, "cost": 0.0131, "etaS": round(total - step["at"]),
         "etaLowS": round((total - step["at"]) * 0.9),
         "etaHighS": round((total - step["at"]) * 1.2),
         "content": data_build.progress(step["at"] / 3600)}
        for index, step in enumerate(steps)
        if step["tab"] == "main" and step["phase"] in REPORTED
    ]


def _admin_script() -> dict[str, Any]:
    """Return the script of the build, which a submit of ``world.ADMIN_TASK`` plays."""
    lines = _admin()
    steps = _live(lines)
    listing = _listing(
        world.ADMIN_TASK_ID, world.ADMIN_CHAT_ID, world.ADMIN_TASK, world.LINUX_STOREFRONT,
        world.MODEL,
        {"tags": "work,coding,testing,review,research,docs", "tokens": data_build.TOKENS,
         "cost": data_build.COST, "steps": data_build.STEPS},
        world.ADMIN_BUDGET,
    )
    # The Chats sidebar names the registered machine a chat's tasks ran on.
    listing["row"].update(
        machine=world.BUILD_MACHINE,
        machine_url=data_history.MACHINE_URLS[world.BUILD_MACHINE],
    )
    return {
        "taskId": world.ADMIN_TASK_ID, "chatId": world.ADMIN_CHAT_ID,
        "workDir": world.LINUX_STOREFRONT, "model": world.MODEL,
        "subagents": {
            hand.tab: agent.text for hand, agent in zip(lines[1:], data_build.AGENTS, strict=True)
        },
        "steps": steps, "updates": _admin_reports(steps),
        "firstUpdateS": FIRST_UPDATE_S, "updateIntervalS": ADMIN_UPDATE_INTERVAL_S,
        "answer": "", "listing": listing, "files": {},
    }


# What ``ls`` prints in each working directory, by the directory's name.
LISTINGS = {
    "storefront": "README.md\npyproject.toml\nstorefront\ntests\nuv.lock\n",
    "offsite-2027": "agenda.md\nbudget.xlsx\nreports\nsurvey.csv\n",
    "finance": "invoices\nreconciliation\nstatements\n",
    world.USER: "Desktop\nDocuments\nDownloads\nwork\n",
}


def _generic(row: Event) -> _Timeline:
    """Return a short timeline for the task of history row ``row``, built from its text.

    A task the row says is running has no result yet.
    """
    folder = row["work_dir"].rsplit("/", 1)[-1]
    line = _Timeline("main", int(row["task_id"]), 0.0)
    totals = _Totals(row)
    line.add("start", 0.5, [_row_settings(row)])
    line.say("thinking", 1.0, "thinking", (
        "Reading the request and working out what has to be checked before anything is "
        "changed or sent."
    ))
    line.say("plan", 1.0, "text", f"Starting with what `{folder}` already holds.")
    line.tool("work", 2.0, 0.5, [
        _call("Bash", description="List the working directory", command="ls"),
        _output(LISTINGS[folder]), _done("Bash"), totals.usage(),
    ])
    if row["is_running"]:
        totals.fill(finished=False)
        line.say("work", 5.0, "text", "Working through the request step by step.")
    elif row["failed"]:
        _row_end(line, row, totals, (
            "<p>The task stopped before it was finished: a step failed and retrying it "
            "did not help. Nothing was changed.</p>"
        ), "")
    else:
        _row_end(line, row, totals, f"<p><strong>Done.</strong> {escape(row['title'])}</p>", "")
    return line


# ---- The marketing task of the demo: the December newsletter ----

NEWSLETTER_TASK_ID = "4203"
NEWSLETTER = f"{world.HOME}/reports/newsletter-december.html"
SHIPPING_DEADLINES = (
    "Order by   Service    Arrives by\n"
    "Dec 15     Ground     Dec 23\n"
    "Dec 19     2-day      Dec 23\n"
    "Dec 21     Overnight  Dec 23\n"
)
NEWSLETTER_RESULT = (
    "<p>The December newsletter is drafted in <code>reports/newsletter-december.html</code>, "
    "in last month's template.</p>"
    "<ul><li><strong>Lead:</strong> the shipping deadlines, Dec 15 for ground and Dec 21 "
    "for overnight.</li>"
    "<li><strong>Then:</strong> the gift guide, 12 picks under $50, and returns open until "
    "January 31.</li>"
    "<li><strong>Subject lines</strong> for an A/B test: <em>\u201cLast day for ground "
    "shipping is Dec 15\u201d</em> and <em>\u201c12 gifts under $50, here by the "
    "23rd\u201d</em>.</li></ul>"
    "<p>It is saved as a draft; nothing was sent.</p>"
)
NEWSLETTER_HTML = (
    "<h1>Get it by the 23rd</h1>\n"
    "<p>Order by <strong>Dec 15</strong> for free ground shipping, by Dec 19 for 2-day "
    "and by Dec 21 for overnight.</p>\n"
    "<h2>12 gifts under $50</h2>\n"
    "<p>Pour-over kettle $44, ceramic dripper $28, and ten more picks from the gift "
    "guide.</p>\n"
    "<h2>Returns until January 31</h2>\n"
    "<p>Anything bought from November 1 can come back until January 31.</p>\n"
)


def _newsletter(row: Event) -> _Timeline:
    """Return the timeline of the marketing task: the newsletter drafted from the store's facts."""
    line = _Timeline("main", int(row["task_id"]), 0.0)
    totals = _Totals(row)
    line.add("start", 0.5, [_row_settings(row)])
    line.say("thinking", 1.0, "thinking", (
        "A holiday newsletter lives or dies by its dates. I will take the shipping cutoffs "
        "from the carrier table the store uses, not from memory, and reuse last month's "
        "template so the design stays the same."
    ))
    line.tool("facts", 2.0, 0.6, [
        _call("Bash", description="Read the carrier cutoffs for December",
              command="cat ~/work/storefront/docs/holiday-shipping.txt"),
        _output(SHIPPING_DEADLINES), _done("Bash"), totals.usage(),
    ])
    line.tool("facts", 2.0, 1.4, [
        *_visit("https://shop.example.com/gift-guide", "Gift guide | Storefront", (
            "12 gifts under $50: pour-over kettle $44, ceramic dripper $28, ...",
        )),
        totals.usage(),
    ])
    line.tool("write", 3.0, 0.8, [
        _call("Write", path=NEWSLETTER, lang="html", content=NEWSLETTER_HTML),
        _done("Write", f"Successfully wrote {len(NEWSLETTER_HTML)} characters to {NEWSLETTER}",
              path=NEWSLETTER),
        totals.usage(),
    ])
    _row_end(line, row, totals, NEWSLETTER_RESULT, "Schedule the newsletter for Tuesday 9 am")
    return line


# ---- The purchasing task of the demo: two laptop docks, bought once Maya says yes ----

DOCKS_TASK_ID = "4226"
DOCKS_QUESTION = (
    "Order 2 \u00d7 Anker 563 USB-C Dock at $159.99 each ($319.98 with free shipping) from "
    "Best Buy, delivered to the office on Friday, paid with the company Visa ending 4821?"
)
DOCKS_ANSWER = "Yes, go ahead."
# What the task says when the card's bank wants Maya herself.
DOCKS_HANDOFF = (
    "Example Bank wants a 6-digit code that it texts to your phone before it lets the "
    "payment through. I am showing you my browser: type the code there, and I will finish "
    "the order."
)
# The code the bank texts, which Maya types into the Browser tab.
DOCKS_CODE = "739204"
DOCKS_RESULT = (
    "<p><strong>Ordered.</strong> 2 \u00d7 Anker 563 USB-C Dock, $319.98 in total, Best Buy "
    "order <code>BBY01-806512</code>.</p>"
    "<ul><li>Delivery: Friday to the office, 555 Market St.</li>"
    "<li>Paid with the company Visa ending 4821, confirmed with the code you typed; the "
    "receipt is in <code>Documents/receipts</code>.</li></ul>"
)
# What the docks task's row says once it has finished: told yes, it takes eight more steps.
DOCKS_ENDED: Event = {
    "tokens": 250_000, "cost": 0.79, "steps": 20, "tags": "work,shopping,browsing",
}
DOCKS_STEPS_ANSWERED = 8
CHECKOUT_URL = "https://www.bestbuy.com/checkout/r/fast-track"
ORDERED_URL = "https://www.bestbuy.com/checkout/r/thank-you"
# The bank's page (``web/bank.html``) as a web tool reads it back at each of its three steps:
# lines of the tree that ``kiss.agents.sorcar.web_use_tool`` makes of the page, the others
# left out.
BANK_HEADING = '  - heading "Verify this payment" [level=1]'
BANK_HOW = (
    "- main:",
    BANK_HEADING,
    "  - text: Best Buy",
    "  - strong: $319.98",
    "  - text: Company card ending 4821",
    '  - heading "How should we send your code?" [level=2]',
    '  - [1] radio "Text message to the phone ending 0121" [checked]',
    '  - [2] radio "Email to m\u2022\u2022\u2022@northwind.dev"',
    '  - [3] button "Send code"',
)
BANK_ENTER = (
    "- main:",
    BANK_HEADING,
    '  - heading "Enter the 6-digit code" [level=2]',
    "  - paragraph: We texted it to the phone ending 0121.",
    '  - [1] textbox "6-digit code"',
    '  - [2] button "Verify" [disabled]',
)
BANK_APPROVED = (
    "- main:",
    BANK_HEADING,
    '  - heading "Payment approved" [level=2]',
    "  - paragraph: $319.98 to Best Buy. Returning to the store\u2026",
)


def _docks(row: Event) -> _Timeline:
    """Return the timeline of the purchasing task up to its question: three stores compared."""
    line = _Timeline("main", int(row["task_id"]), 0.0)
    totals = _Totals(row)
    line.add("start", 0.5, [_row_settings(row)])
    line.say("thinking", 1.0, "thinking", (
        "Two docks under $180 each, at the office before Monday. Price is only half of it: "
        "each store's delivery date decides."
    ))
    for url, title, lines in (
        ("https://www.bestbuy.com/site/searchpage.jsp?st=usb-c+dock", "USB-C docks - Best Buy",
         ("Anker 563 USB-C Dock (10-in-1) $159.99. Free delivery Fri, Dec 4",)),
        ("https://www.amazon.com/s?k=usb-c+dock", "Amazon.com : usb-c dock",
         ("Anker 563 USB-C Dock $164.99. Delivery Mon, Dec 7",)),
        ("https://www.bhphotovideo.com/c/search?q=usb-c%20dock", "USB-C docks | B&H",
         ("CalDigit TS4 $399.99", "Anker 563 USB-C Dock $169.99. Ships in 3-5 days")),
    ):
        line.tool("compare", 2.0, 1.2, [*_visit(url, title, lines), totals.usage()])
    line.say("compare", 2.0, "text", (
        "Best Buy is cheapest and the only store that delivers before Monday."
    ))
    totals.fill(finished=False)
    line.add("question", 3.0, [_call("ask_user_question", extras={"question": DOCKS_QUESTION})])
    return line


def _docks_usage(row: Event, step: int) -> Event:
    """Return the purchasing task's usage after ``step`` of the steps it takes once told yes.

    ``row`` is its history row, whose totals are those of its question.
    """
    share = step / DOCKS_STEPS_ANSWERED
    tokens, cost, steps = (
        row[key] + (DOCKS_ENDED[key] - row[key]) * share for key in ("tokens", "cost", "steps")
    )
    return _usage(round(tokens), round(cost, 4), round(steps), row["max_budget"])


def _docks_answered(row: Event) -> _Timeline:
    """Return what the purchasing task does once it is told yes, as the steps a film plays.

    It orders, the card's bank asks for a code that only Maya gets, and the
    task shows her its browser: she types the code there, and it finishes
    the order.  The phases are the moments the film waits for something
    else (``demo.py``): the Browser tab opening and closing, the agent's
    click on the page, Maya's typing, the store's confirmation.  A step's
    ``row`` holds what changes in the task's row of the Chats sidebar
    with it.

    Args:
        row: The task's history row, as it is while the question waits.
    """
    line = _Timeline("main", int(DOCKS_TASK_ID), 0.0)
    # Its tool calls are numbered on from those of the transcript so far.
    line.calls = _docks(row).calls
    bank = data_content.browser_page("bank")
    line.add("answer", 0.0, [_done("ask_user_question", DOCKS_ANSWER)], pause=500)
    line.steps[-1]["row"] = {"awaiting_answer": False}
    line.add("checkout", 1.0, [_call("go_to_url", extras={"url": CHECKOUT_URL})], pause=700)
    line.add("checkout", 1.4, [
        _done("go_to_url", _page(CHECKOUT_URL, "Checkout - Best Buy", (
            '- heading "Review and place your order" [level=1]',
            "- text: 2 \u00d7 Anker 563 USB-C Dock $319.98. Free delivery Fri, Dec 4",
            "- text: Visa ending 4821",
            '- [1] button "Place your order"',
        ))),
        _docks_usage(row, 1),
    ], pause=500, fixed=True)
    line.add("checkout", 2.0, [_call("click", extras={"element_id": "1"})], pause=800)
    line.add("checkout", 1.8, [
        _done("click", _page(bank["url"], bank["title"], BANK_HOW)), _docks_usage(row, 2),
    ], pause=500, fixed=True)
    line.say("checkout", 2.0, "text", DOCKS_HANDOFF)
    # The call is on screen for a moment before its tab opens, as with the real tool.
    line.add("show", 1.0, [_call("show_browser", extras={"visible": "True"})], pause=300)
    line.add("shown", 2.5, [
        _done("show_browser", _page(bank["url"], bank["title"], BANK_HOW)), _docks_usage(row, 3),
    ], pause=0, fixed=True)
    line.add("send", 2.0, [_call("click", extras={"element_id": "3"})], pause=0)
    line.add("sent", 1.2, [
        _done("click", _page(bank["url"], bank["title"], BANK_ENTER)), _docks_usage(row, 4),
    ], pause=0, fixed=True)
    line.add("wait", 2.0, [
        _call("wait_for", extras={"text": "Payment approved", "timeout": "120"}),
    ], pause=0)
    line.add("approved", 20.0, [
        _done("wait_for", _page(bank["url"], bank["title"], BANK_APPROVED)), _docks_usage(row, 5),
    ], pause=0, fixed=True)
    line.add("hide", 2.0, [_call("show_browser", extras={"visible": "False"})], pause=0)
    # The headless browser opens the page the tab was on, which is still the bank's.
    line.add("hidden", 2.5, [
        _done("show_browser", _page(bank["url"], bank["title"], BANK_APPROVED)),
        _docks_usage(row, 6),
    ], pause=0, fixed=True)
    line.add("confirm", 2.0, [_call("wait_for", extras={"text": "Your order is placed"})],
             pause=0)
    line.add("confirmed", 1.5, [
        _done("wait_for", _page(ORDERED_URL, "Order confirmed - Best Buy", (
            '- heading "Thanks, Maya. Your order is placed." [level=1]',
            "- text: Order number BBY01-806512. Delivery Friday, Dec 4.",
        ))),
        _docks_usage(row, 7),
    ], pause=0, fixed=True)
    line.add("result", 3.0, [_finished(DOCKS_RESULT, DOCKS_ENDED["tokens"], DOCKS_ENDED["cost"],
                                       DOCKS_ENDED["steps"])], pause=0)
    line.add("done", 0.2, [
        {"type": "task_done", "success": True, "startTs": "@start", "endTs": "@now",
         "subagent": False, "cron": False},
        {"type": "status", "running": False},
    ], pause=0)
    line.steps[-1]["row"] = {**DOCKS_ENDED, "awaiting_answer": False, "is_running": False}
    return line


# ---- /timeline of the demo: the sub-agents of the wallet task, coloured by role ----
# The wallet task dispatched each sub-agent to a model and wrote the model at the head of
# its task text, so the roles that /timeline names from the openings follow the models.

TIMELINE_TASK_ID = 4241
TIMELINE_CHAT_ID = "5d1f0c9a3b7e4e2a9c6b8d4f1e0a7c3b"
WALLET_TASK_ID = "4193"
TIMELINE_PROMPT = f"/timeline {WALLET_TASK_ID}"
TIMELINE_SVG = f"reports/timeline-{WALLET_TASK_ID}.svg"
BUILD, REVIEW, CHECK = "Claude build", "Astra review", "Gemini tests"
TAGS = {
    BUILD: f"[{world.MODEL}]", REVIEW: f"[{world.REVIEW_MODEL}]", CHECK: f"[{world.FAST_MODEL}]",
}
# The wallet task's sub-agents: (task text after the model tag, start and end minute, role).
WALLET_AGENTS = (
    ("Implement the wallet payment adapter in storefront/payments/wallet.py", 0.6, 11.0, BUILD),
    ("Add the wallet_checkout feature flag to settings and the admin page", 0.7, 7.9, BUILD),
    ("Write end-to-end tests for wallet checkout: success, declined, canceled", 1.0, 11.2, CHECK),
    ("Review the wallet adapter diff for error handling and logging", 14.2, 19.6, REVIEW),
    ("Fix the review findings: log the order id with every wallet error", 19.9, 24.7, BUILD),
    ("Update docs/checkout.md with the wallet flow and the flag", 20.3, 23.9, CHECK),
    ("Review the fixes in storefront/payments/wallet.py again", 24.9, 27.6, REVIEW),
)
MERGE_TEXT = "Resolve the merge conflict in storefront/payments/__init__.py"
TIMELINE_ROLES = {role: [tag] for role, tag in TAGS.items()}


def _wallet_run(rows: list[Event]) -> history.Run:
    """Return what the chart shows of the wallet task's run: its text and its eight sub-agents.

    Args:
        rows: The rows of the Chats history, the wallet task's among them.
    """
    prompt = next(row["title"] for row in rows if row["task_id"] == WALLET_TASK_ID)
    agents = [
        history.Agent(history.mask(f"{TAGS[role]} {text}"), start, end, True, role)
        for text, start, end, role in WALLET_AGENTS
    ]
    agents.append(history.Agent(history.mask(MERGE_TEXT), 28.1, 29.4, True, history.MERGE))
    return history.Run(
        WALLET_TASK_ID, prompt, 31.0, agents, queries=[9.5, 21.0], waits=[],
        inputs=[(12.5, "Keep card payments the default.")],
    )


def _timeline_agents(run: history.Run) -> str:
    """Return what the real ``timeline_agents`` tool answers for ``run``."""
    dispatched = [agent for agent in run.agents if agent.role != history.MERGE]
    return "\n".join([
        f"Task {run.task_id}, {run.minutes:.0f} min. Sub-agents: {len(dispatched)}. "
        f"{timeline_sea._marks(run)}",
        "How the task texts of the sub-agents open, every number written as #:",
        *timeline_sea._openings(dispatched),
    ])


TIMELINE_RESULT = (
    f'<p><img src="{TIMELINE_SVG}" alt="Timeline of task {WALLET_TASK_ID}"></p>'
    "<p>Task 4193 ran 31 minutes with 8 sub-agents. Their task texts open with the model "
    f"each was sent to, so the roles follow the models: {BUILD} (3), {CHECK} (2) and "
    f"{REVIEW} (2), plus one merge-conflict resolver. While it ran there were 2 task "
    "updates or /ask questions and 1 message from you.</p>"
)
# The /timeline task's totals after each of its three model steps: (tokens, cost, steps).
TIMELINE_STEPS = ((6_100, 0.0021, 1), (13_400, 0.0046, 2), (19_800, 0.0068, 3))
TIMELINE_BUDGET = 2.0


def _timeline(run: history.Run) -> _Timeline:
    """Return the timeline of the ``/timeline`` task about ``run``: its agents, then the chart."""
    line = _Timeline("main", TIMELINE_TASK_ID, 0.0)
    # timeline_sea.py: TimelineSEA.settings locks the tool profile and sets the budget.
    line.add("start", 0.3, [_settings(
        TIMELINE_TASK_ID, TIMELINE_CHAT_ID, world.STOREFRONT, model=world.FAST_MODEL,
        budget=TIMELINE_BUDGET, tool_profile="none",
    )])
    line.tool("agents", 0.8, 0.4, [
        _call("timeline_agents", extras={"task": WALLET_TASK_ID}),
        _done("timeline_agents", _timeline_agents(run)),
        _usage(*TIMELINE_STEPS[0], budget=TIMELINE_BUDGET),
    ])
    line.tool("chart", 1.0, 0.6, [
        _call("draw_timeline", extras={"task": WALLET_TASK_ID,
                                       "roles": json.dumps(TIMELINE_ROLES)}),
        _done("draw_timeline", (
            f"Timeline written to {TIMELINE_SVG}. Bars: {BUILD} (3), {CHECK} (2), "
            f"{REVIEW} (2), {history.MERGE} (1). {timeline_sea._marks(run)}\n"
            f'Show it with: <img src="{TIMELINE_SVG}" alt="Timeline of task {WALLET_TASK_ID}">'
        )),
        _usage(*TIMELINE_STEPS[1], budget=TIMELINE_BUDGET),
    ])
    line.add("result", 1.2, [_finished(TIMELINE_RESULT, *TIMELINE_STEPS[2])], pause=1500)
    line.add("done", 0.3, [
        {"type": "task_done", "success": True, "startTs": "@start", "endTs": "@now",
         "subagent": False, "cron": False, "chatId": TIMELINE_CHAT_ID},
        {"type": "status", "running": False},
    ])
    return line


# Lays the stored transcripts out in the pieces a lazy replay sends, with the
# product's own planner.  A fresh process: kiss reads its home once, at import.
_LAYOUT_SCRIPT = """
import json
import sys
from kiss.server import lazy_replay
from kiss.server.server import _lazy_piece_events
pieces = {}
for task_id, task in json.load(sys.stdin).items():
    source = lazy_replay.Recorded(task['events'])
    plan = source.plan
    upto = len(task['events'])
    if task['running']:
        first = _lazy_piece_events(source, plan.outline(live=True), task_id)
    else:
        first = _lazy_piece_events(source, plan.finished(task_id, upto), task_id, upto)
    pieces[task_id] = {
        'first': first,
        'outline': _lazy_piece_events(source, plan.outline(live=False), task_id, upto),
        'segments': [
            _lazy_piece_events(source, plan.segment(seg), task_id, upto)
            for seg in range(len(plan.summaries))
        ],
    }
json.dump(pieces, sys.stdout)
"""


def _laid_out(tasks: dict[str, Event]) -> dict[str, Event]:
    """Return ``tasks`` with each one's ``events`` replaced by the pieces a lazy replay sends."""
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="showcase-replay-") as home:
        env = dict(os.environ, KISS_HOME=home)
        env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root / "projects")))
        result = subprocess.run(
            [sys.executable, "-c", _LAYOUT_SCRIPT], input=json.dumps(tasks),
            env=env, capture_output=True, text=True, check=True, timeout=60,
        )
    pieces = json.loads(result.stdout)
    return {
        task_id: {**{key: value for key, value in task.items() if key != "events"},
                  **pieces[task_id]}
        for task_id, task in tasks.items()
    }


def _task(row: Event, line: _Timeline) -> Event:
    """Return the stored task of history row ``row`` whose transcript is ``line``.

    A running task's transcript ends now.
    """
    return {
        "task": row["title"], "chatId": row["id"], "running": row["is_running"],
        "question": "",
        "startTs": row["startTs"],
        "extra": json.dumps({
            "model": row["model"], "work_dir": row["work_dir"],
            "is_parallel": row["is_parallel"], "max_budget": row["max_budget"],
            "startTs": row["startTs"], "endTs": row["endTs"],
        }),
        "usage": {"tokens": row["tokens"], "cost": row["cost"], "steps": row["steps"]},
        "events": _stored(line, row["startTs"], row["endTs"] or world.NOW_MS),
    }


def _offsite_tasks(lines: list[_Timeline]) -> dict[str, Event]:
    """Return the offsite task and its sub-agents as stored tasks: the live script, finished.

    Args:
        lines: The timelines of the offsite task and its sub-agents (``_offsite``).
    """
    tasks = {}
    for line in lines:
        result = next(e for step in line.steps for e in step["events"] if e["type"] == "result")
        row = {
            "task_id": str(line.task_id), "id": world.OFFSITE_CHAT_ID, "is_running": False,
            "awaiting_answer": False, "model": world.MODEL, "work_dir": world.OFFSITE,
            "is_parallel": True, "max_budget": BUDGET,
            "startTs": world.NOW_MS + round(line.steps[0]["at"] * 1000),
            "endTs": world.NOW_MS + round(line.clock * 1000),
            "title": SUBAGENTS.get(line.task_id, world.OFFSITE_TASK),
            "tokens": result["total_tokens"], "cost": result["cost_usd"],
            "steps": result["step_count"],
        }
        tasks[row["task_id"]] = _task(row, line)
        if line.task_id in SUBAGENTS:
            tasks[row["task_id"]]["parent"] = str(world.OFFSITE_TASK_ID)
    return tasks


def _stored_tasks(offsite: list[_Timeline], rows: list[Event]) -> dict[str, Event]:
    """Return every stored task, keyed by task id: the history rows' and the offsite's.

    Args:
        offsite: The timelines of the offsite task and its sub-agents.
        rows: The rows of the Chats history.
    """
    tasks = _offsite_tasks(offsite)
    for row in rows:
        build_line = STORED_LINES.get(row["task_id"], _generic)
        tasks[row["task_id"]] = _task(row, build_line(row))
    tasks[DOCKS_TASK_ID]["question"] = DOCKS_QUESTION
    return _laid_out(tasks)


# The stored tasks whose transcripts are told in full; the rest are _generic.
STORED_LINES = {
    str(world.CHECKOUT_TASK_ID): _checkout, NEWSLETTER_TASK_ID: _newsletter, DOCKS_TASK_ID: _docks,
}


def _listing(
    task_id: int, chat_id: str, task: str, work_dir: str, model: str, ended: Event,
    budget: float = BUDGET,
) -> dict[str, Event]:
    """Return how the Chats sidebar lists a live task (the store of ``daemon_history.js``).

    Args:
        task_id: The task's id.
        chat_id: Its chat's id.
        task: The task's text.
        work_dir: Its work dir.
        model: Its model.
        ended: The fields of the row that its end changes: tags and totals.
        budget: Its max budget.

    Returns:
        ``chat``: the entry of its chat; ``row``: the task's row while
        it runs; ``ended``: the fields of the row that its end changes.
    """
    return {
        "chat": {
            "title": "", "summary": summarize_chat([task]),
            "is_favorite": False, "is_pinned": False, "project": "",
        },
        "row": {
            "id": chat_id, "task_id": str(task_id),
            "title": task, "has_events": True, "failed": False,
            "is_running": True, "awaiting_answer": False, "tokens": 0, "cost": 0, "steps": 0,
            "max_budget": budget, "is_favorite": False, "is_pinned": False,
            "work_dir": work_dir, "model": model, "is_parallel": True,
            "is_cron": False, "endTs": 0, "tags": "", "sea": "",
        },
        "ended": {"is_running": False, **ended},
    }


def _sequel(line: _Timeline) -> list[Event]:
    """Return the steps of ``line`` as ``daemon_run.js`` plays a stored task's sequel.

    Each step: its ``phase``, its ``events``, the pause a film leaves
    after it (``pauseMs``) and the fields its task's row in the Chats
    sidebar takes with it (``row``, None when the row stays as it is).
    """
    return [
        {"phase": step["phase"], "events": step["events"], "pauseMs": step["pauseMs"],
         "row": step.get("row")}
        for step in line.steps
    ]


def _timelines(rows: list[Event], wallet: history.Run) -> dict[str, str]:
    """Return the chart of the Timeline line of each chat of the history, by task id.

    The chart is the product's (``timeline_sea.run_timeline``); it is
    empty for a task that dispatched no sub-agent, as the daemon's is.

    Args:
        rows: The rows of the Chats history.
        wallet: The wallet task's run (``_wallet_run``).
    """
    charts = {row["task_id"]: "" for row in rows}
    for run in (wallet, data_build.run()):
        charts[run.task_id] = timeline_sea.run_timeline(run)
    return charts


@cache
def build() -> dict[str, Any]:
    """Return the area's data, read by ``daemon_run.js`` as ``window.__daemon.data.run``.

    The data is fixed, and laying the stored tasks out runs a subprocess,
    so it is built once per process for every still and film; callers
    must not change it.

    Returns:
        ``live``: the offsite task's script (``steps``) with what the
        handlers need beside it, ``listing`` among it (``_listing``);
        ``stored``: every stored task by task id, in the pieces of a lazy
        replay (``first``, ``outline``, ``segments``); ``sequels``: by task
        id, the steps a stored task that waits for an answer takes once
        it has one (``_sequel``); ``timelines``: by task id, the chart of
        the chat's Timeline line (``_timelines``).
    """
    rows: list[Event] = data_history.build()["rows"]
    offsite = _offsite()
    stored = _stored_tasks(offsite, rows)
    steps = _live(offsite)
    usage = stored[str(world.OFFSITE_TASK_ID)]["usage"]
    wallet = _wallet_run(rows)
    timeline = _live([_timeline(wallet)])
    docks = next(row for row in rows if row["task_id"] == DOCKS_TASK_ID)
    tokens, cost, step_count = TIMELINE_STEPS[-1]
    return {
        "live": {
            "taskId": world.OFFSITE_TASK_ID,
            "chatId": world.OFFSITE_CHAT_ID, "workDir": world.OFFSITE, "model": world.MODEL,
            "subagents": {str(task_id): text for task_id, text in SUBAGENTS.items()},
            "steps": steps, "updates": _updates(steps),
            "firstUpdateS": FIRST_UPDATE_S, "updateIntervalS": UPDATE_INTERVAL_S,
            "answer": ANSWER,
            "listing": _listing(
                world.OFFSITE_TASK_ID, world.OFFSITE_CHAT_ID, world.OFFSITE_TASK,
                world.OFFSITE, world.MODEL,
                {"tags": "work,research,browsing,scheduling", **usage},
            ),
        },
        # The tasks a submit of their exact text plays instead of the offsite's.
        "scripts": {
            world.ADMIN_TASK: _admin_script(),
            TIMELINE_PROMPT: {
                "taskId": TIMELINE_TASK_ID, "chatId": TIMELINE_CHAT_ID,
                "workDir": world.STOREFRONT, "model": world.FAST_MODEL, "subagents": {},
                "steps": timeline, "updates": [],
                "firstUpdateS": FIRST_UPDATE_S, "updateIntervalS": UPDATE_INTERVAL_S,
                "answer": "",
                "listing": _listing(
                    TIMELINE_TASK_ID, TIMELINE_CHAT_ID, TIMELINE_PROMPT, world.STOREFRONT,
                    world.FAST_MODEL,
                    {"tags": "work,coding", "tokens": tokens, "cost": cost, "steps": step_count},
                    TIMELINE_BUDGET,
                ),
                "files": {f"{world.STOREFRONT}/{TIMELINE_SVG}": chart.render(wallet)},
            },
        },
        # The files the stored tasks wrote.
        "files": {NEWSLETTER: NEWSLETTER_HTML},
        "timelines": _timelines(rows, wallet),
        # What the docks task does once it is told yes: played by the film (demo.py).
        "sequels": {DOCKS_TASK_ID: _sequel(_docks_answered(docks))},
        "stored": stored,
    }
