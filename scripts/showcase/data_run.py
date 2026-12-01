# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Made-up data of the showcase's ``run`` area: one live task and the stored chats.

``build()["live"]`` is the script of the offsite task as the steps the
storyboard plays one by one (``window.__daemon.run.play(index)``):
the events of each step are what the agent's printer broadcasts, and
``daemon_run.js`` stamps them with the tab, the time and the task's
start.  ``build()["stored"]`` holds the finished tasks a chat opened
from the Chats sidebar replays, laid out in the pieces a lazy replay
sends (``kiss.server.lazy_replay``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from html import escape
from itertools import pairwise
from operator import itemgetter
from pathlib import Path
from typing import Any

from showcase import data_content, data_history, world

from kiss.agents.sorcar.chat_summary import summarize_chat

Event = dict[str, Any]

# The budget cap of every task (the composer area's ``max_budget``).
BUDGET = 25.0
HOST = f"{world.MACHINE}.local"

# The offsite task's sub-agents: task id -> the task ``run_parallel`` gives it.
FLIGHTS, HOTELS, VENUE = (world.OFFSITE_TASK_ID + n for n in (1, 2, 3))
SUBAGENTS = {
    FLIGHTS: "Flights SFO and JFK to LIS",
    HOTELS: "Hotels near Alfama under $220",
    VENUE: "Meeting room, dinners and local transport",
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
    settings["tool_profile"] = "full"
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


def _visit(url: str, title: str, lines: tuple[str, ...]) -> list[Event]:
    """Return a ``go_to_url`` call and the page it reads back."""
    page = "\n".join((f"Page: {title}", f"URL: {url}", "", *lines))
    return [_call("go_to_url", extras={"url": url}), _done("go_to_url", page)]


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
        """Take what sub-agent ``task_id`` has spent by its ``usage`` event; return the totals."""
        self.subagents[task_id] = (usage["total_tokens"], usage["cost_usd"], usage["total_steps"])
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
         for event in step["events"] if event["type"] == "usage_info"),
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


# The Task Progress reports of the offsite task.  The daemon writes one a minute after
# the task starts, then every ten minutes, and whenever the refresh button is pressed
# (task_update.py: FIRST_UPDATE_DELAY_S, UPDATE_INTERVAL_S); what it says depends on
# how far the task is.  Each: the phase of the live script from whose first step the
# report holds, what writing it costs, the seconds the report says are left (at least,
# most likely, at most), and the report.
FIRST_UPDATE_S = 60
UPDATE_INTERVAL_S = 600
# task_update.py: ETA_RANGE_WIDENING.
ETA_RANGE_WIDENING = 1.75
UPDATES = (
    ("fanout", 0.0096, 60, 100, 150, (
        "<p>Three sub-agents are researching in parallel: one compares flights from SFO and "
        "JFK, one shortlists hotels near Alfama, one checks the meeting room, dinners and "
        "local transport. Nothing is decided yet.</p>"
    )),
    (f"subagent-done-{FLIGHTS}", 0.0104, 50, 70, 100, (
        f"<p>Flights are compared: ${FARE_SFO} round trip from SFO and ${FARE_JFK} from JFK. "
        "The hotels and the meeting room are still being researched. The budget spreadsheet "
        "and the report come next.</p>"
    )),
    (f"subagent-done-{VENUE}", 0.0113, 40, 55, 80, (
        f"<p>Flights are compared: ${FARE_SFO} round trip from SFO and ${FARE_JFK} from JFK. "
        f"The meeting room is found: {VENUE_NAME}, ${VENUE_DAY} a day. The hotel shortlist is "
        "still being checked. The budget spreadsheet and the report come next.</p>"
    )),
    ("fanout-result", 0.0121, 30, 45, 70, (
        "<p>The research is complete: flights, the meeting room and three hotels under $220 "
        "a night. Two hotels cost the same, so one question to you decides the top pick. "
        "The budget spreadsheet and the report follow your answer.</p>"
    )),
    ("budget", 0.0127, 20, 30, 45, (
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
         "etaLowS": round(low / ETA_RANGE_WIDENING), "etaHighS": round(high * ETA_RANGE_WIDENING),
         "content": content}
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
    """A history row's totals, spread over the ``usage_info`` events of its task's transcript."""

    def __init__(self, row: Event) -> None:
        self.row = row
        self.events: list[Event] = []

    def usage(self) -> Event:
        """Return the next ``usage_info`` event of the task; ``fill`` gives it its numbers."""
        event: Event = {"type": "usage_info"}
        self.events.append(event)
        return event

    def fill(self, finished: bool) -> None:
        """Give the usage events growing shares of the row's totals.

        Args:
            finished: The task has a result, whose step spends the last
                share; a running task's last usage event is its totals.
        """
        row = self.row
        parts = len(self.events) + finished
        for part, event in enumerate(self.events, start=1):
            share = part / parts
            event.update(_usage(
                round(row["tokens"] * share), round(row["cost"] * share, 4),
                max(1, round(row["steps"] * share)), row["max_budget"],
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


# What ``ls`` prints in each working directory, by the directory's name.
LISTINGS = {
    "storefront": "README.md\npyproject.toml\nstorefront\ntests\nuv.lock\n",
    "offsite-2027": "agenda.md\nbudget.xlsx\nreports\nsurvey.csv\n",
    "finance": "invoices\nreconciliation\nstatements\n",
    world.USER: "Desktop\nDocuments\nDownloads\nwork\n",
}
GENERIC_QUESTION = "This step cannot be undone. Go ahead?"


def _generic(row: Event) -> _Timeline:
    """Return a short timeline for the task of history row ``row``, built from its text.

    A task the row says is running has no result yet; one that waits
    for an answer ends in its question.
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
        if row["awaiting_answer"]:
            line.add("question", 5.0, [
                _call("ask_user_question", extras={"question": GENERIC_QUESTION}),
            ])
        else:
            line.say("work", 5.0, "text", "Working through the request step by step.")
    elif row["failed"]:
        _row_end(line, row, totals, (
            "<p>The task stopped before it was finished: a step failed and retrying it "
            "did not help. Nothing was changed.</p>"
        ), "")
    else:
        _row_end(line, row, totals, f"<p><strong>Done.</strong> {escape(row['title'])}</p>", "")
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
        "question": GENERIC_QUESTION if row["awaiting_answer"] else "",
        "startTs": row["startTs"],
        "extra": json.dumps({
            "model": row["model"], "work_dir": row["work_dir"],
            "is_parallel": row["is_parallel"], "max_budget": row["max_budget"],
            "startTs": row["startTs"], "endTs": row["endTs"],
        }),
        "usage": {"tokens": row["tokens"], "cost": row["cost"], "steps": row["steps"]},
        "events": _stored(line, row["startTs"], row["endTs"] or world.NOW_MS),
    }


def _offsite_tasks() -> dict[str, Event]:
    """Return the offsite task and its sub-agents as stored tasks: the live script, finished."""
    tasks = {}
    for line in _offsite():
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


@lru_cache(maxsize=1)
def _stored_tasks() -> dict[str, Event]:
    """Return every stored task, keyed by task id: the history rows' and the offsite's."""
    tasks = _offsite_tasks()
    for row in data_history.build()["rows"]:
        build_line = _checkout if row["task_id"] == str(world.CHECKOUT_TASK_ID) else _generic
        tasks[row["task_id"]] = _task(row, build_line(row))
    return _laid_out(tasks)


def _listing() -> dict[str, Event]:
    """Return how the Chats sidebar lists the offsite task (the store of ``daemon_history.js``).

    Returns:
        ``chat``: the entry of its chat; ``row``: the task's row while
        it runs; ``ended``: the fields of the row that its end changes.
    """
    usage = _offsite_tasks()[str(world.OFFSITE_TASK_ID)]["usage"]
    return {
        "chat": {
            "title": "", "summary": summarize_chat([world.OFFSITE_TASK]),
            "is_favorite": False, "is_pinned": False, "project": "",
        },
        "row": {
            "id": world.OFFSITE_CHAT_ID, "task_id": str(world.OFFSITE_TASK_ID),
            "title": world.OFFSITE_TASK, "has_events": True, "failed": False,
            "is_running": True, "awaiting_answer": False, "tokens": 0, "cost": 0, "steps": 0,
            "max_budget": BUDGET, "is_favorite": False, "is_pinned": False,
            "work_dir": world.OFFSITE, "model": world.MODEL, "is_parallel": True,
            "is_cron": False, "endTs": 0, "tags": "", "sea": "",
        },
        "ended": {"is_running": False, "tags": "work,research,browsing,scheduling", **usage},
    }


def build() -> dict[str, Any]:
    """Return the area's data, read by ``daemon_run.js`` as ``window.__daemon.data.run``.

    Returns:
        ``live``: the offsite task's script (``steps``) with what the
        handlers need beside it, ``listing`` among it (``_listing``);
        ``stored``: every stored task by task id, in the pieces of a lazy
        replay (``first``, ``outline``, ``segments``).
    """
    steps = _live(_offsite())
    return {
        "live": {
            "taskId": world.OFFSITE_TASK_ID,
            "chatId": world.OFFSITE_CHAT_ID, "workDir": world.OFFSITE, "model": world.MODEL,
            "subagents": {str(task_id): text for task_id, text in SUBAGENTS.items()},
            "steps": steps, "updates": _updates(steps),
            "firstUpdateS": FIRST_UPDATE_S, "updateIntervalS": UPDATE_INTERVAL_S,
            "answer": ANSWER,
            "listing": _listing(),
        },
        "stored": _stored_tasks(),
    }
