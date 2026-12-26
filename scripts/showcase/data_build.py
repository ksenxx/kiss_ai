# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Made-up data of the showcase's long build: one prompt, almost five days, a whole product.

Maya sends one prompt to the cloud machine that runs the builds and
never writes to the task again.  ``AGENTS`` is the schedule of the
sub-agents the task dispatches.  The script the film plays
(``data_run._admin``), the reports of the chat's Live card
(``progress``), the areas the admin has at an hour (``built``) and the
chart of the chat's Timeline line (``run``) are all made from it, so
they tell the same story, and the figures of the task's result
(``RESULT``) are counted from it.
"""

from __future__ import annotations

import random
from operator import attrgetter
from typing import NamedTuple

from showcase import world

from kiss.agents.seas.timeline import history

RESEARCH, BUILD, REVIEW, FIX, TEST, WRITE = (
    "researcher", "builder", "reviewer", "fixer", "tester", "writer",
)
# How the task text of each role opens.  The chat's Timeline line names a
# sub-agent's role by the first 60 characters of its task text
# (timeline_sea.LISTED_CHARS), so each opening is that long.
OPENINGS = {
    RESEARCH: "You are a researcher for Storefront Admin. Read up on how to",
    BUILD: "You are a builder of Storefront Admin. Build the part below,",
    REVIEW: "You are a reviewer of Storefront Admin. Check the diff below",
    FIX: "You are a fixer of Storefront Admin. Fix the review findings",
    TEST: "You are a tester of Storefront Admin. Try to break this part",
    WRITE: "You are a writer for Storefront Admin. Write the staff guide",
}
# How each goes on, about the part the sub-agent is given.
REST = {
    RESEARCH: " handle {part} in a store's back office. Name three products that do it well "
    "and what to take from each.",
    BUILD: " as docs/admin/design.md describes it: {part}. Cover it with end-to-end tests "
    "and run them before you report.",
    REVIEW: ": {part}. Compare it with docs/admin/design.md and report only demonstrated "
    "issues, each with its file and line.",
    FIX: " of {part}, one commit each, with a test that fails before it. Answer a finding "
    "that is wrong with evidence.",
    TEST: " with end-to-end tests: {part}. Fix what breaks and report each failure with the "
    "steps that reproduce it.",
    WRITE: " to {part}, with a picture of every screen.",
}
# The model each role is sent to: the reviewers read the builders' work on another one.
MODELS = {
    RESEARCH: world.FAST_MODEL, BUILD: world.MODEL, REVIEW: world.REVIEW_MODEL,
    FIX: world.MODEL, TEST: world.FAST_MODEL, WRITE: world.FAST_MODEL,
}

# The area of the researchers, and what they read up on before the task writes the design.
STUDY = "research"
TOPICS = (
    "refunds and chargebacks", "stock counts and low-stock alerts",
    "staff permissions and audit logs",
)
# What every area stands on, then the seven areas of the prompt: (name, the parts built).
SHELL = ("the shell", (
    "the navigation and the page frame", "sign-in and the permission checks",
    "the tables, forms and filters of our design system",
    "the feature flag and the admin API",
))
AREAS = (
    ("orders", ("the list with search and filters", "the order page and its timeline",
                "the API and the bulk actions")),
    ("refunds", ("full and partial refunds", "the approval queue",
                 "the calls to the payment provider")),
    ("inventory", ("stock levels and adjustments", "the low-stock alerts", "the CSV import")),
    ("coupons", ("the coupon editor", "limits and schedules", "the redemption report")),
    ("customers", ("profiles with their order history", "notes and tags",
                   "the privacy export")),
    ("staff roles", ("roles and permissions", "the audit log", "the sign-in policy")),
    ("sales reports", ("revenue by day and channel", "the cohort table",
                       "the CSV and PDF exports")),
)
# How the two testers of an area go at it.
ANGLES = (
    "on a slow connection, with double clicks and the back button",
    "as staff without the permission, in two tabs at once",
)
# The last round, on the whole product.
WHOLE = "the whole product"
LAST_TESTS = (
    "a day at the store, from the first order to the monthly report",
    "every screen with a keyboard and a screen reader",
    "the lists with 200,000 orders and 40,000 customers",
    "every role against every action",
)
GUIDES = ("orders, refunds and inventory", "coupons, customers, staff roles and sales reports")
LAST_REVIEWS = (
    "the whole product, area by area",
    "the migrations, the feature flag and the rollback",
)

# What the dice give a sub-agent of a role in a wave: the hours it works, the tests
# it adds and the findings it reports, each between two bounds.
WORK = {
    RESEARCH: ((1.2, 2.2), (0, 0), (0, 0)),
    BUILD: ((5.0, 9.0), (38, 74), (0, 0)),
    TEST: ((2.5, 4.5), (22, 46), (2, 7)),
    REVIEW: ((1.5, 2.5), (0, 0), (4, 11)),
    WRITE: ((2.0, 3.2), (0, 0), (0, 0)),
}
FIX_HOURS = (2.0, 4.0)
# The hours the task takes to write the design once the research is in.
DESIGN_HOURS = 1.5
# The hours the second track of areas starts after the first.
STAGGER = 3.0
# The hours between a wave's last report and the next wave: the task reads the
# reports and runs the tests of what came back.
GAP = 0.2
# What the task did after its last sub-agent, in minutes after that agent's
# end: the whole suite, the merge, the suite once more on the merged branch,
# the pull request.
SUITE = (8.0, 49.0, "Run the whole suite on the finished tree, file by file")
MERGE = (55.0, 57.0)
MERGED_SUITE = (62.0, 86.0, "Run the whole suite once more on the merged branch")
TAIL = 98.0

# The seed of the dice that give the sub-agents their hours and their yield.
SEED = 4131
# What the whole task has spent when it is done: steps, tokens, dollars.
STEPS, TOKENS, COST = 31_406, 1_128_400_000, 3962.47
# The share of it that its sub-agents spend, in proportion to their hours.
SUBAGENT_SHARE = 0.92

# When Maya asks the running task how far it is: (days after the day she sends
# it, clock).  She sends it on a Tuesday at about half past ten (the film's
# clock by then) and it is done early on Sunday.
SENT = "10:30"
CHECK_INS = (
    (0, "13:10"), (0, "18:45"), (1, "08:50"), (1, "14:20"), (1, "19:05"), (2, "10:40"),
    (2, "15:15"), (2, "21:30"), (3, "11:15"), (3, "20:45"), (4, "08:35"), (4, "12:10"),
    (4, "16:40"), (4, "21:55"), (5, "06:20"),
)
# The hours into the task at which the film looks in on it (``storyboard.build``): half
# a day in, then once a day.  Each look is one more of Maya's check-ins.
LOOKS = (12, 24, 48, 72, 96)


class Agent(NamedTuple):
    """One sub-agent of the build."""

    role: str
    area: str  # the area it belongs to: STUDY, the shell's or an area's name, or WHOLE
    part: str  # what it is given to work on
    start: float  # hours after the task's start
    end: float
    tests: int  # the end-to-end tests it added
    findings: int  # what a reviewer found, a tester broke, a fixer answered with evidence

    @property
    def text(self) -> str:
        """The task text it is dispatched with."""
        return OPENINGS[self.role] + REST[self.role].format(part=self.part)

    @property
    def report(self) -> str:
        """What it reports when it is done, in one line."""
        if self.role == BUILD:
            return f"Built: {self.part}. {self.tests} new tests pass."
        if self.role == FIX:
            return (f"{self.tests} findings fixed, each with a test; {self.findings} answered "
                    "with evidence.")
        if self.role == TEST:
            return (f"{self.tests} tests written; {self.findings} of them failed at first "
                    "and pass now.")
        if self.role == REVIEW:
            return f"{self.findings} findings, each with its file and line."
        if self.role == RESEARCH:
            return f"Report on {self.part}: three products compared."
        return f"Guide written: {self.part}."


class _Schedule:
    """The sub-agents dispatched so far, and the dice that give each its hours and its yield."""

    def __init__(self) -> None:
        self.dice = random.Random(SEED)
        self.agents: list[Agent] = []

    def wave(self, role: str, area: str, parts: tuple[str, ...], start: float) -> float:
        """Dispatch a sub-agent of ``role`` for each of ``parts``, three minutes apart.

        Args:
            role: Their role, which gives their hours and their yield (``WORK``).
            area: The area they belong to.
            parts: What each is given to work on.
            start: When the first is dispatched, in hours after the task's start.

        Returns:
            When the last of them is done.
        """
        hours, tests, findings = WORK[role]
        done = start
        for n, part in enumerate(parts):
            begin = start + n * 0.05
            end = begin + self.dice.uniform(*hours)
            self.agents.append(Agent(
                role, area, part, begin, end,
                self.dice.randint(*tests), self.dice.randint(*findings),
            ))
            done = max(done, end)
        return done

    def reviewed(self, area: str, parts: tuple[str, ...], start: float) -> float:
        """Have ``parts`` of ``area`` reviewed from ``start`` on, then the findings fixed.

        The fixer fixes every finding with a test of its own, but for the
        one, at most, that it answers with evidence.

        Returns:
            When the fixer is done.
        """
        read = self.wave(REVIEW, area, parts, start)
        found = sum(agent.findings for agent in self.agents[-len(parts):])
        wrong = self.dice.randint(0, 1)
        begin = read + GAP
        end = begin + self.dice.uniform(*FIX_HOURS)
        self.agents.append(Agent(FIX, area, area, begin, end, found - wrong, wrong))
        return end

    def area(self, name: str, parts: tuple[str, ...], start: float) -> float:
        """Build the area ``name`` from ``start`` on, attack it, review it and fix the findings.

        Returns:
            When the next area of its track can start.
        """
        built = self.wave(BUILD, name, tuple(f"{name}, {part}" for part in parts), start)
        attacked = self.wave(TEST, name, tuple(f"{name} {angle}" for angle in ANGLES), built + GAP)
        return self.reviewed(name, (name,), attacked + GAP) + GAP


def _agents() -> tuple[Agent, ...]:
    """Return the sub-agents of the build, in the order the task dispatched them.

    The research, the shell, the seven areas on two tracks (every second
    area on each), then the last round on the whole product.  The hours
    are stretched so that the last sub-agent is done ``TAIL`` minutes
    before the task is.
    """
    plan = _Schedule()
    researched = plan.wave(RESEARCH, STUDY, TOPICS, 0.4)
    shell = plan.area(*SHELL, researched + DESIGN_HOURS)
    tracks = [shell, shell + STAGGER]
    for n, (name, parts) in enumerate(AREAS):
        tracks[n % 2] = plan.area(name, parts, tracks[n % 2])
    whole = max(tracks)
    attacked = plan.wave(TEST, WHOLE, LAST_TESTS, whole)
    plan.wave(WRITE, WHOLE, GUIDES, whole + GAP)
    last = plan.reviewed(WHOLE, LAST_REVIEWS, attacked + GAP)
    stretch = (world.ADMIN_MINUTES - TAIL) / 60 / last
    return tuple(
        agent._replace(start=agent.start * stretch, end=agent.end * stretch)
        for agent in sorted(plan.agents, key=attrgetter("start"))
    )


def _peak(agents: tuple[Agent, ...]) -> int:
    """Return how many of ``agents`` worked at once at most: some agent started then."""
    return max(
        sum(other.start <= agent.start < other.end for other in agents) for agent in agents
    )


def _minute(days: int, clock: str) -> float:
    """Return the minutes from the task's start to ``clock`` on the day ``days`` after it."""
    hour, minute = map(int, clock.split(":"))
    start_hour, start_minute = map(int, SENT.split(":"))
    return (days * 24 + hour - start_hour) * 60 + minute - start_minute


AGENTS = _agents()
# What the result says of the build, counted from the schedule.
PEAK = _peak(AGENTS)
TESTS = sum(agent.tests for agent in AGENTS)
FIXED = sum(agent.tests for agent in AGENTS if agent.role == FIX)
WRONG = sum(agent.findings for agent in AGENTS if agent.role == FIX)
# The size of what was built.
FILES, LINES = 428, 64_300
# The areas in the order they are built: the shell, then the seven of the prompt.
ORDER = (SHELL[0], *(name for name, _parts in AREAS))
# How a progress report words what the sub-agents of a role are doing to their area.
DOING = {
    BUILD: "being built", TEST: "being tested", REVIEW: "in review",
    FIX: "review findings being fixed", WRITE: "staff guide being written",
}


def built(hour: float) -> list[str]:
    """Return the areas whose builders have all reported ``hour`` hours into the task.

    Those are the areas the admin has by then on the build machine's
    development server, in the order of its navigation.
    """
    return [
        area for area in ORDER
        if max(a.end for a in AGENTS if a.area == area and a.role == BUILD) <= hour
    ]


def passing(hour: float) -> int:
    """Return the end-to-end tests that pass on the branch ``hour`` hours into the task."""
    return sum(agent.tests for agent in AGENTS if agent.end <= hour)


def spent(agent: Agent) -> tuple[int, float, int]:
    """Return the tokens, the dollars and the steps ``agent`` has spent when it reports.

    The sub-agents share ``SUBAGENT_SHARE`` of the task's totals in
    proportion to their hours.
    """
    share = SUBAGENT_SHARE * (agent.end - agent.start) / sum(a.end - a.start for a in AGENTS)
    return round(TOKENS * share), round(COST * share, 4), max(1, round(STEPS * share))


def progress(hour: float) -> str:
    """Return the task's progress report ``hour`` hours in, as the chat's Live card shows it.

    Before the first builder it tells of the research and the design,
    and after the last sub-agent of the suite, the merge and the pull
    request (``SUITE``, ``MERGE``, ``MERGED_SUITE``).  Between them it
    names the areas whose last sub-agent has reported, what the
    sub-agents at work are doing, and the tests that pass by then.
    """
    working = [agent for agent in AGENTS if agent.start <= hour < agent.end]
    crew = f"{len(working)} sub-agent{'s' if len(working) > 1 else ''} at work"
    if hour < AGENTS[0].start:
        return (
            "<p>Planning: the research first, then the design, then the shell every area "
            "stands on.</p>"
        )
    if hour < min(agent.start for agent in AGENTS if agent.role == BUILD):
        if working:
            return (
                "<p>Research: how good back offices handle refunds, stock and staff "
                f"permissions; {crew}. The design is written next, then the shell every "
                "area stands on.</p>"
            )
        return (
            "<p>The research is in. The design is being written: seven areas on one shell, "
            "each built, attacked by two testers, reviewed on another model and fixed.</p>"
        )
    if hour >= max(agent.end for agent in AGENTS):
        # The minutes since the last sub-agent reported, to the millisecond: the step
        # that ends a stage (a run of the suite, the merge) stands at the stage's end.
        minute = round(hour * 60 - (world.ADMIN_MINUTES - TAIL), 3)
        if minute < SUITE[1]:
            return (
                "<p>Every area is built, tested and reviewed. The whole suite runs on the "
                "finished tree; then the merge, the suite once more and the pull request.</p>"
            )
        if minute < MERGE[1]:
            return (
                "<p>Every area is built, tested and reviewed, and the whole suite passes on "
                "the finished tree. Next: the merge.</p>"
            )
        if minute < MERGED_SUITE[1]:
            return (
                "<p>The branch is merged. The whole suite runs once more, on the merged "
                "branch; the pull request is next.</p>"
            )
        return "<p>The whole suite passes on the merged branch. Last: the pull request.</p>"
    closed = [area for area in ORDER if max(a.end for a in AGENTS if a.area == area) <= hour]
    done = f"Done: {', '.join(closed)}. " if closed else ""
    tests = f"{passing(hour):,} tests pass"
    if not working:
        return (
            f"<p>{done}Now: reading the reports and running the tests of what came back. "
            f"{tests} on the branch.</p>"
        )
    # The sub-agent of an area that was dispatched last tells the area's stage.
    doing = {agent.area: DOING[agent.role] for agent in working}
    now = ", ".join(f"{area} ({what})" for area, what in doing.items())
    return f"<p>{done}Now: {now}. {crew}; {tests} on the branch.</p>"


# How the task opens: what it thinks of the prompt, and its plan.
THOUGHT = (
    "This is a whole product: far more than one context holds, and days of work. I will "
    "keep the design and the progress in files, give every part to a sub-agent of its own, "
    "have another model review what is built, and merge only what passes its tests."
)
PLAN = (
    "Plan: read up on how good back offices handle refunds, stock and permissions; write "
    "the design; build the shell every area stands on; then the seven areas on two tracks, "
    "each built, attacked by two testers, reviewed and fixed; then one more round on the "
    f"whole product, the staff guide, and one pull request behind the {world.ADMIN_FLAG} flag."
)
DESIGN_FILE = "docs/admin/design.md"
AREA_LINES = "\n".join(
    f"{n}. {name.capitalize()}: {', '.join(parts)}" for n, (name, parts) in enumerate(AREAS, 1)
)
DESIGN = f"""# Storefront Admin

The back office of the store, at /admin, behind the feature flag {world.ADMIN_FLAG}.

## Rules for every area

- A screen is built from the design system: Table, Form, Filter, Drawer.
- Every action checks its permission on the server. A screen only hides what staff may not do.
- Every change of data writes one line to the audit log.
- Every screen has end-to-end tests: the happy path, the refusals, the empty state.

## Areas

{AREA_LINES}
"""

PR_URL = f"https://git.example.com/{world.USER}/storefront/pull/{world.ADMIN_PR}"
DAYS, HOURS = divmod(world.ADMIN_MINUTES // 60, 24)
RESULT = (
    f'<p><strong>Storefront Admin is built.</strong> Pull request <a href="{PR_URL}">'
    f"#{world.ADMIN_PR}</a> is open on branch <code>{world.ADMIN_BRANCH}</code>, with all of "
    f"it behind the <code>{world.ADMIN_FLAG}</code> flag.</p>"
    "<ul>"
    f"<li><strong>How:</strong> from your one prompt, in {DAYS} days {HOURS} hours, by "
    f"{len(AGENTS)} sub-agents, up to {PEAK} at a time: builders, testers, reviewers on "
    "another model, fixers.</li>"
    f"<li><strong>Size:</strong> {FILES} files, {LINES:,} lines, {TESTS:,} end-to-end "
    "tests. The whole suite passes on the branch.</li>"
    "<li><strong>Checked:</strong> two testers attacked every area and a reviewer read it: "
    f"{FIXED} findings fixed, each with a test, {WRONG} answered with evidence.</li>"
    f"<li><strong>Try it:</strong> turn on <code>{world.ADMIN_FLAG}</code> for your account "
    "and open <code>/admin</code>.</li>"
    "</ul>"
)
FOLLOWUP = (
    f"Turn on {world.ADMIN_FLAG} for the support team and collect a week of feedback "
    "before the rollout."
)


def run() -> history.Run:
    """Return what the chat's Timeline line draws of the build.

    Its sub-agents, Maya's looks at the progress as the side queries
    they were, the two long waits for the suite, and no message from
    her: the prompt was all she wrote.
    """
    agents = [
        history.Agent(
            history.mask(agent.text[: history.OPENING_CHARS]), agent.start * 60, agent.end * 60,
            True,
        )
        for agent in AGENTS
    ]
    last = world.ADMIN_MINUTES - TAIL
    waits = [
        history.Wait(last + start, last + end, f"bash_job: {what}")
        for start, end, what in (SUITE, MERGED_SUITE)
    ]
    checks = sorted(
        [_minute(days, clock) for days, clock in CHECK_INS] + [hour * 60.0 for hour in LOOKS]
    )
    return history.Run(
        str(world.ADMIN_TASK_ID), world.ADMIN_TASK, world.ADMIN_MINUTES, agents, checks, waits, [],
    )
