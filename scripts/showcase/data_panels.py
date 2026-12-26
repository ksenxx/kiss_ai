# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Made-up data of the showcase's ``panels`` area: the global sections of the right sidebar.

Schedule, Skills · Extensions · Plugins, Connectors, Spend and
Recommendations, and the machines that the bottom strip's drop-down
lists.  Every row has the shape of the daemon reply that carries it
(``src/kiss/server/sidebar_panels.py`` and the skill and package
installers under ``src/kiss/agents/sorcar``); ``daemon_panels.js`` adds
what a reply repeats of its command.

The sections show the machine the bottom strip names: Maya's laptop,
which serves the page, and while the chat of a task she sent to a
registered machine is open, that machine.  The rows are the laptop's
(see :func:`build`), and the showcase has no others: the sections of a
registered machine show the same rows (``daemon_panels.js``).
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable
from datetime import date, timedelta
from itertools import groupby
from typing import Any, NamedTuple

from showcase import world

TODAY = world.NOW.date()

# ---- Schedule ----


def _at(days: int, hour: int, minute: int = 0) -> int:
    """Return the epoch milliseconds of ``hour:minute`` Pacific time, *days* days from today."""
    day = world.NOW + timedelta(days=days)
    return int(day.replace(hour=hour, minute=minute).timestamp() * 1000)


def _job(
    job_id: str, name: str, schedule: str, kind: str, what: str, next_run: int, last_run: int,
    *, status: str = "ok", work_dir: str = "", enabled: bool = True, running: bool = False,
) -> dict[str, Any]:
    """Return one row of ``sidebar_panels.cron_jobs_report``.

    The outcome of the last run is recorded at the time the run began
    (``lastEndedAt``), and the run names no chat (``lastTaskId``,
    ``lastChatId``): the history of this world holds no scheduled task.
    """
    return {
        "id": job_id, "name": name, "schedule": schedule, "kind": kind, "what": what,
        "enabled": enabled, "running": running, "nextRunAt": next_run, "lastRunAt": last_run,
        "lastStatus": status, "lastEndedAt": last_run, "lastTaskId": "", "lastChatId": "",
        "workDir": work_dir,
    }


def _jobs() -> list[dict[str, Any]]:
    """Return the scheduled jobs in the report's order: enabled first, soonest next run first.

    Every time agrees with its schedule (cron expressions are the
    machine's local time, Pacific in this world) and with ``world.NOW``,
    a Tuesday at 10:24.
    """
    return [
        _job(
            "3f9a1c07", "Inbox triage", "every 15m", "prompt",
            "Read the new mail in the support inbox. Label each message billing, shipping, "
            "returns or bug, draft replies to the simple ones, and post anything urgent to "
            "#support on Slack.",
            _at(0, 10, 37), _at(0, 10, 22), running=True,
        ),
        _job(
            "b27e40d5", "Lisbon fare watch", "0 */4 * * *", "prompt",
            "Check the SFO to Lisbon fare for March 9 to 13. Message me on Telegram if it "
            "drops under $780; otherwise stay silent.",
            _at(0, 12), _at(0, 8), status="silent", work_dir=world.OFFSITE,
        ),
        _job(
            "91c6d3e8", "Nightly test run", "0 2 * * *", "command",
            "uv run pytest tests -q -n auto --junitxml=reports/nightly.xml",
            _at(1, 2), _at(0, 2), work_dir=world.STOREFRONT,
        ),
        _job(
            "5d08f6a2", "Morning briefing", "30 8 * * 1-5", "prompt",
            "Brief me for the day in under 200 words: email that needs a reply, today's "
            "calendar, pull requests waiting on my review, and anything that alerted overnight.",
            _at(1, 8, 30), _at(0, 8, 30),
        ),
        _job(
            "e4a7b913", "Friday expense report", "0 16 * * 5", "prompt",
            "Collect this week's receipts from Gmail and the finance folder, add them to the "
            "expenses sheet, and email me the report as a PDF.",
            _at(3, 16), _at(-4, 16), work_dir=world.FINANCE,
        ),
        _job(
            "0c85d7fe", "Dependency updates", "0 6 * * 1", "prompt",
            "Update the storefront's dependencies, run the test suite, and open a pull request "
            "that lists what changed in each package.",
            _at(6, 6), _at(-1, 6), work_dir=world.STOREFRONT,
        ),
        # Paused on Monday night, when the sale ended: its next run is the one it missed.
        _job(
            "7ab3e260", "Sale uptime", "every 5m", "command",
            "curl -fsS --max-time 10 https://shop.example.com/healthz > /dev/null "
            '|| echo "The storefront health check failed"',
            _at(0, 0), _at(-1, 23, 55), status="silent", enabled=False,
        ),
    ]


# ---- Machines ----

DAEMON_PORT = 8787  # machines.DEFAULT_PORT
LOCAL_IP = "203.0.113.10"
# The addresses the hosts of world.MACHINES resolve to, in its order.
REMOTE_IPS = ("203.0.113.21", "203.0.113.22", "203.0.113.24")


def _machine(name: str, ip: str, address: str, local: bool = False) -> dict[str, Any]:
    """Return one row of ``sidebar_panels.machines_report``: a machine that answers."""
    return {
        "name": name, "label": name, "local": local, "ip": ip, "address": address,
        "port": DAEMON_PORT, "status": "reachable", "error": "",
    }


def _machines() -> list[dict[str, Any]]:
    """Return the registry of Maya's laptop: the laptop, then the machines she registered."""
    laptop = _machine(world.MACHINE, LOCAL_IP, f"https://{LOCAL_IP}:{DAEMON_PORT}", local=True)
    registered = [
        _machine(name, ip, f"ssh {login}")
        for (name, login, _what), ip in zip(world.MACHINES, REMOTE_IPS, strict=True)
    ]
    return [laptop, *registered]


def _work_dirs(name: str) -> dict[str, Any]:
    """Return the fields of ``sidebar_panels.machine_work_dirs`` for the machine ``name``.

    It works in its checkout of the store's repository, the one folder
    picked there, and its config names no task budget.
    """
    folder = world.LINUX_STOREFRONT if name in world.LINUX_MACHINES else world.STOREFRONT
    return {
        "workDir": folder,
        "recentWorkDirs": [{"path": folder, "ts": world.NOW.timestamp() - 86400}],
        "maxBudget": None,
    }


# ---- Connectors ----

# Every channel the product ships (agent_dispatch.available_channels) with its
# label (auth_status.channel_label), in the daemon's order: by name.
CHANNELS = (
    ("bluebubbles", "BlueBubbles"), ("brave", "Brave Search"), ("dingtalk", "DingTalk"),
    ("discord", "Discord"), ("email", "Email"), ("feishu", "Feishu"),
    ("firecrawl", "Firecrawl"), ("gcal", "Google Calendar"), ("gdocs", "Google Docs"),
    ("gdrive", "Google Drive"), ("github", "GitHub"), ("gmail", "Gmail"),
    ("googlechat", "Google Chat"), ("gsheets", "Google Sheets"),
    ("homeassistant", "Home Assistant"), ("imessage", "iMessage"), ("irc", "IRC"),
    ("line", "LINE"), ("matrix", "Matrix"), ("mattermost", "Mattermost"),
    ("msteams", "Microsoft Teams"), ("nextcloud", "Nextcloud Talk"), ("nostr", "Nostr"),
    ("notion", "Notion"), ("ntfy", "ntfy"), ("overleaf", "Overleaf"),
    ("phone", "Phone Control"), ("postgres", "Postgres"), ("qq", "QQ"), ("signal", "Signal"),
    ("simplex", "SimpleX Chat"), ("slack", "Slack"), ("sms", "SMS"),
    ("synology", "Synology Chat"), ("telegram", "Telegram"), ("tlon", "Tlon"),
    ("twitch", "Twitch"), ("webhook", "Webhook"), ("wecom", "WeCom"), ("weixin", "Weixin"),
    ("whatsapp", "WhatsApp"), ("zalo", "Zalo"),
)
# The sixteen Maya signed in to on her laptop: her team's chat and mail, the
# store's code and data, the documents of the offsite and her own phone and home.
CONNECTED = frozenset({
    "slack", "gmail", "github", "notion", "whatsapp", "telegram", "discord", "gcal", "gdrive",
    "gdocs", "gsheets", "postgres", "brave", "imessage", "ntfy", "homeassistant",
})


# The channels whose chats can hand tasks to the agent (auth_status.channel_status:
# ``gateway``, the channel module has a ``_make_backend``).
GATEWAYS = frozenset({
    "bluebubbles", "dingtalk", "discord", "email", "feishu", "googlechat", "irc", "line",
    "matrix", "mattermost", "msteams", "nextcloud", "ntfy", "phone", "qq", "signal", "simplex",
    "slack", "sms", "synology", "telegram", "webhook", "weixin", "whatsapp", "zalo",
})
# Why a channel has one account on a machine (sidebar_panels.one_account); "" for the rest.
ONE_ACCOUNT = {
    "imessage": "iMessage works with the Messages of this Mac's user, so it has one account "
    "on this machine.",
    "whatsapp": "WhatsApp works with one paired phone, so it has one account on this machine.",
}
# Maya's Slack accounts: her store's workspace answers the #orders channel, and her
# running club's workspace is signed in but takes no tasks.
SLACK_ACCOUNTS = {"default": {"chats": ["#orders"], "error": ""}, "running-club": None}


def _apps() -> list[dict[str, Any]]:
    """Return the rows of ``sidebar_panels.apps_status``: one app per channel.

    A signed-in channel has the account ``default``; Slack has ``SLACK_ACCOUNTS``.
    """
    apps = []
    for name, label in CHANNELS:
        channels = SLACK_ACCOUNTS if name == "slack" else {"default": None}
        accounts = [
            {"name": account, "channel": channel}
            for account, channel in channels.items() if name in CONNECTED
        ]
        apps.append({
            "name": name, "label": label, "authenticated": name in CONNECTED, "error": "",
            "gateway": name in GATEWAYS, "accounts": accounts,
            "oneAccount": ONE_ACCOUNT.get(name, ""), "channel": channels.get("default"),
        })
    return apps


# ---- Skills · Extensions · Plugins ----


def _skill(name: str, source: str, location: str, description: str) -> dict[str, Any]:
    """Return one row of ``skill_install.skills_reply``.

    Args:
        name: The skill's name.
        source: Where the agent found it, the row's badge.
        location: Its folder, the user's home directory written ``~``.
        description: Its one-line summary.

    A part of an extension or a plugin is deleted with its package, not alone.
    """
    return {
        "name": name, "description": description, "source": source,
        "deletable": source not in ("extension", "plugin"), "location": location,
    }


# Maya's own skills on her laptop.
SKILLS = [
    _skill(
        "brand-voice", "user", "~/.kiss/skills/brand-voice",
        "Write product copy, emails and release notes in the store's voice: plain words, "
        "short sentences, no hype.",
    ),
    _skill(
        "invoice-matching", "claude-user", "~/.claude/skills/invoice-matching",
        "Match invoices to bank and card transactions and list what is missing, duplicated "
        "or off by an amount.",
    ),
    _skill(
        "trip-planner", "agents-user", "~/.agents/skills/trip-planner",
        "Plan group travel: compare flights and hotels against a budget and shortlist the "
        "options with the cost per person.",
    ),
]
STOREFRONT_SHOWN = "~" + world.STOREFRONT.removeprefix(world.HOME)
# The skills kept in a repository, listed while its folder is the one browsed.
PROJECT_SKILLS = {
    world.STOREFRONT: [
        _skill(
            "checkout-runbook", "project", f"{STOREFRONT_SHOWN}/.kiss/skills/checkout-runbook",
            "Diagnose a failing checkout: where the logs are, how to replay an order in "
            "staging and who to page.",
        ),
        _skill(
            "release-steps", "claude-project", f"{STOREFRONT_SHOWN}/.claude/skills/release-steps",
            "Cut a storefront release: version bump, changelog, staging smoke test, tag and "
            "announcement.",
        ),
    ],
}


class _Package(NamedTuple):
    """An extension or a plugin of a catalogue: what adding it brings."""

    name: str
    repo: str  # owner/repo on GitHub (made up)
    path: str  # its folder in the repository, "" for the root
    version: str
    description: str
    parts: tuple[tuple[str, str, str], ...] = ()  # (skill | command | agent, name, description)
    server: str | None = None  # the name of its MCP server
    unused: str = ""  # what it holds that Sorcar does not use


# How package_install._summary counts the parts, and the folder a part is defined in.
PART_WORDS = {
    "skill": ("skill", "skills"), "command": ("command", "commands"),
    "agent": ("sub-agent", "sub-agents"),
}
PART_FOLDERS = {"skill": "skills/{}", "command": "commands", "agent": "agents"}

# The Gemini CLI extensions Maya has added on her laptop.
EXTENSIONS = (
    _Package(
        "postgres-toolkit", "tidewater-dev/postgres-toolkit", "", "1.4.2",
        "Query plans, index advice and safe migrations for PostgreSQL.",
        parts=((
            "skill", "explain",
            "Read a PostgreSQL query plan and say which step is slow and which index would help.",
        ),),
        server="postgres",
    ),
    _Package(
        "web-vitals", "fieldnote/web-vitals-extension", "", "0.9.0",
        "Measure the Core Web Vitals of a page and explain what slows it down.",
        server="vitals",
    ),
    _Package(
        "spreadsheet-studio", "gridworks-labs/spreadsheet-studio", "", "2.1.0",
        "Build, clean and chart spreadsheets from CSV exports and API data.",
        server="sheets", unused="themes",
    ),
    _Package(
        "release-notes", "shipshape-dev/release-notes", "", "1.0.3",
        "Draft release notes and changelogs from merged pull requests.",
        parts=((
            "command", "draft",
            "Draft release notes from the pull requests merged since the last tag.",
        ),),
    ),
)
# The Claude Code plugins Maya has added on her laptop.
PLUGINS = (
    _Package(
        "code-review", "harborlight/agent-plugins", "plugins/code-review", "1.3.0",
        "Review a pull request in passes: correctness, security, tests and style.",
        parts=(
            ("agent", "reviewer",
             "A second reader for a pull request: restates the change, then lists what could "
             "break and what is untested."),
            ("skill", "security-pass",
             "Check a diff for injection, broken access control and secrets left in the code."),
        ),
        unused="hooks",
    ),
    _Package(
        "data-desk", "northquay/knowledge-plugins", "data-desk", "0.8.1",
        "Answer business questions from the warehouse: cohorts, funnels and revenue, with "
        "charts.",
        server="warehouse",
    ),
    _Package(
        "support-desk", "northquay/knowledge-plugins", "support-desk", "2.0.0",
        "Triage tickets, draft replies in your tone and keep the help center current.",
        parts=((
            "skill", "reply-drafts",
            "Draft a reply to a support ticket in your tone, with the order and policy "
            "details filled in.",
        ),),
    ),
    _Package(
        "finance-ops", "northquay/knowledge-plugins", "finance-ops", "1.1.4",
        "Reconcile accounts, prepare the month-end close and draft variance notes.",
        server="ledger",
    ),
)


def _summary(package: _Package) -> str:
    """Return what Sorcar uses of *package*, as ``package_install._summary`` words it."""
    count = Counter(part for part, _name, _description in package.parts)
    used = [f"{count[part]} {words[count[part] > 1]}" for part, words in PART_WORDS.items()
            if count[part]]
    if package.server:
        used.append(f"1 MCP server ({package.server})")
    return ", ".join(used)


def _parts(kind: str, package: _Package) -> list[dict[str, Any]]:
    """Return the Skills rows of an added *package*: its parts."""
    root = f"~/.kiss/{kind}s/{package.name}"
    return [
        _skill(f"{package.name}:{name}", kind, f"{root}/{PART_FOLDERS[part].format(name)}",
               description)
        for part, name, description in package.parts
    ]


def _package_registry(kind: str, catalogue: Iterable[_Package]) -> dict[str, Any]:
    """Return the registry of the Extensions or the Plugins tab.

    By package name, the parts of each package of *catalogue*: the rows
    the Skills tab lists of it.
    """
    return {package.name: _parts(kind, package) for package in catalogue}


def _name(row: dict[str, Any]) -> str:
    """Sort key of a tab's list: the row's name."""
    return str(row["name"])


def _listed(catalogue: Iterable[_Package]) -> list[dict[str, Any]]:
    """Return the rows the Extensions or the Plugins tab lists, by name.

    One row of ``package_install.packages_reply`` for each package of *catalogue*.
    """
    rows = []
    for package in catalogue:
        page = f"https://github.com/{package.repo}"
        source = f"{package.repo}/{package.path}" if package.path else package.repo
        url = f"{page}/tree/HEAD/{package.path}" if package.path else page
        unused = f"Not used by Sorcar: {package.unused}."
        rows.append({
            "name": package.name, "description": package.description,
            "version": package.version, "source": source, "url": url,
            "summary": _summary(package), "notes": [unused] if package.unused else [],
        })
    return sorted(rows, key=_name)


# ---- Spend ----

SPEND_START = date(2026, 6, 1)  # a Monday, 26 weeks before today
# Days without a task (a long weekend, a week away, public holidays).
DAYS_OFF = frozenset(
    date(2026, month, day)
    for month, day in (
        (7, 3), (7, 4), (8, 12), (8, 13), (8, 14), (8, 15), (8, 16), (9, 7), (11, 26),
    )
)
# Days of crunch (a launch, a migration, the preparation of the sale), each with
# how many ordinary working days of its week it cost.
CRUNCH_DAYS = {
    date(2026, 6, 24): 1.45,
    date(2026, 7, 29): 1.6,
    date(2026, 9, 15): 1.5,
    date(2026, 10, 20): 1.55,
    date(2026, 11, 10): 1.5,
    date(2026, 11, 23): 1.62,
    date(2026, 11, 24): 1.38,
}
WEEKDAY_CENTS = 2200  # a working day of the first week
WEEKEND_CENTS = 520
WEEKLY_GROWTH = 0.035
MORNING_CENTS = 1140  # today, until 10:24


class _Role(NamedTuple):
    """One kind of work and the models that did it, each from the day it took over."""

    models: tuple[tuple[date, str], ...]
    weight: float  # its share of a day's cost, relative to the other roles of that day
    chance: float  # how likely a working day has such work
    tokens_per_cent: int
    cents_per_task: int


ROLES = (
    # The tasks themselves.
    _Role(((SPEND_START, "claude-fable-5-1"), (date(2026, 8, 10), world.MODEL)), 10, 1, 5200, 380),
    # Reviews by a model of another family.
    _Role(
        ((SPEND_START, "gpt-5.6-sol"), (date(2026, 9, 14), world.REVIEW_MODEL)),
        3.6, 0.7, 6100, 260,
    ),
    # The scheduled jobs and other small work.
    _Role(
        ((SPEND_START, "gemini-3.6-flash"), (date(2026, 8, 24), world.FAST_MODEL)),
        1.1, 0.9, 42000, 30,
    ),
    # Hard problems, long documents and second opinions.
    _Role(((SPEND_START, "claude-opus-5-5"),), 6.5, 0.2, 4100, 520),
    _Role(((SPEND_START, "claude-sonnet-5"),), 2.6, 0.45, 11000, 150),
    _Role(((SPEND_START, "gemini-4-carbon"),), 3.3, 0.2, 9000, 200),
)


def _day_cents(day: date, rng: random.Random) -> int:
    """Return what *day* cost, in cents: working days dearer than weekends, growing weekly."""
    if day in DAYS_OFF:
        return 0
    if day == TODAY:
        return MORNING_CENTS
    growth = 1 + WEEKLY_GROWTH * ((day - SPEND_START).days // 7)
    if day in CRUNCH_DAYS:
        return round(WEEKDAY_CENTS * growth * CRUNCH_DAYS[day])
    if day.weekday() < 5:
        return round(WEEKDAY_CENTS * growth * rng.uniform(0.6, 1.25))
    # Three weekend days in ten are free of work.
    return 0 if rng.random() < 0.3 else round(WEEKEND_CENTS * growth * rng.uniform(0.4, 1.6))


def _day_entries(day: date, cents: int, rng: random.Random) -> list[dict[str, Any]]:
    """Split a day's *cents* among the models that worked that day, the dearest first."""
    chance = 1 if day.weekday() < 5 else 0.5
    roles = [role for role in ROLES if rng.random() < role.chance * chance] or ROLES[:1]
    weights = [role.weight * rng.uniform(0.6, 1.4) for role in roles]
    entries: list[dict[str, Any]] = []
    for role, weight in zip(roles, weights, strict=True):
        share = int(cents * weight / sum(weights))
        entries.append({
            "date": day.isoformat(),
            "model": [name for since, name in role.models if since <= day][-1],
            "cents": share,
            "tokens": round(share * role.tokens_per_cent * rng.uniform(0.85, 1.15)),
            "tasks": max(1, round(share / role.cents_per_task)),
        })
    entries.sort(key=_cents, reverse=True)
    entries[0]["cents"] += cents - sum(entry["cents"] for entry in entries)
    return [entry for entry in entries if entry["cents"]]


def _cents(entry: dict[str, Any]) -> int:
    """Sort key of the spend entries: the cost."""
    return int(entry["cents"])


def _date(entry: dict[str, Any]) -> str:
    """Group key of the spend entries: the day."""
    return str(entry["date"])


def _model(entry: dict[str, Any]) -> str:
    """Group key of the spend entries: the model."""
    return str(entry["model"])


def _sum(entries: Iterable[dict[str, Any]], **tags: str) -> dict[str, Any]:
    """Return the ``{cost, tokens, tasks}`` sum of *entries* carrying *tags* (date, model).

    The cents are added as integers, so every sum of the report is exact.
    """
    entries = list(entries)
    return {
        **tags,
        "cost": sum(entry["cents"] for entry in entries) / 100,
        "tokens": sum(entry["tokens"] for entry in entries),
        "tasks": sum(entry["tasks"] for entry in entries),
    }


def _cost(row: dict[str, Any]) -> float:
    """Sort key of the cost-by-model rows: the cost."""
    return float(row["cost"])


def _spend() -> dict[str, Any]:
    """Return the report of ``sidebar_panels.spend_report`` of Maya's laptop, up to today."""
    rng = random.Random(2026)
    entries: list[dict[str, Any]] = []
    for offset in range((TODAY - SPEND_START).days + 1):
        day = SPEND_START + timedelta(days=offset)
        cents = _day_cents(day, rng)
        if cents:
            entries += _day_entries(day, cents, rng)
    by_model = [
        _sum(group, model=model) for model, group in groupby(sorted(entries, key=_model), _model)
    ]
    return {
        "total": _sum(entries),
        "days": [_sum(group, date=day) for day, group in groupby(entries, _date)],
        "totalByModel": sorted(by_model, key=_cost, reverse=True),
        "daysByModel": {
            day: [_sum([entry], model=entry["model"]) for entry in group]
            for day, group in groupby(entries, _date)
        },
    }


# ---- Recommendations ----

# What is still on show of the fifty tasks the 6-hourly /recommendations run stored
# at 6:00: twenty that follow from Maya's recent work, each one sentence of at most
# 160 characters.
RECOMMENDATIONS = (
    "Search the storefront for other date checks that read the server's clock, like the "
    f"coupon bug fixed in pull request #{world.CHECKOUT_PR}.",
    "List the tests that failed at least twice in the last 30 nightly runs and rank them by "
    "how often they flake.",
    "Compare checkout p95 latency before and after Friday's deploy and point to the commit "
    "that slowed it down.",
    "Hold the top Alfama hotel for the offsite and put the 48-hour release deadline on the "
    "team calendar.",
    "Draft the offsite agenda for March 9 to 13 in Google Docs and ask the team on Slack to "
    "vote on the two workshop slots.",
    "Chart the SFO to Lisbon fares the fare watch has collected and tell me whether to book "
    "now or wait a week.",
    "Match November's vendor invoices against the card statement and list every charge that "
    "has no invoice.",
    "Send a polite reminder for each invoice that is more than 30 days overdue and log it in "
    "the finance sheet.",
    "Group last week's support tickets by cause and propose the three help center articles "
    "that would prevent the most of them.",
    "Draft replies to the refund requests waiting in the support inbox and queue them for my "
    "approval.",
    "Summarize the sale weekend for the team in one page: orders, conversion, refunds and the "
    "ten best-selling products.",
    "Profile the product search endpoint and open a GitHub issue for its slowest query with "
    "the plan from Postgres.",
    "Write the release notes for this week's storefront changes from the merged pull "
    "requests, in the store's voice.",
    "Turn the Lisbon budget spreadsheet into a cost per person and post the summary to "
    "#offsite on Slack.",
    "Check which dependencies of the storefront have a major version waiting and estimate "
    "the work to adopt each one.",
    "Schedule a nightly check that messages me on Telegram when the Postgres backup is "
    "missing or smaller than usual.",
    "Read the three longest Slack threads I missed yesterday and tell me what was decided "
    "and what is waiting on me.",
    "Move the support inbox triage to office-mini so it keeps running while my laptop is "
    "asleep.",
    "Find the earliest passport renewal appointment in January and add it to my calendar "
    "with the documents to bring.",
    "Review how last month's spend splits by model and suggest which scheduled jobs could "
    "run on a cheaper one.",
)


# ---- The area's data ----


def build() -> dict[str, Any]:
    """Return the area's data, read by ``daemon_panels.js`` as ``window.__daemon.data.panels``.

    Returns:
        ``registry``: the parts of the extensions and those of the plugins
        (``extension`` and ``plugin``: see :func:`_package_registry`).  The
        other keys are what the sections and the bottom strip's machine
        drop-down show of Maya's laptop, which serves the page: ``jobs``,
        ``machines`` and ``apps`` are the rows of the ``cronJobs``,
        ``machines`` and ``appsStatus`` replies, ``skills``,
        ``extension`` and ``plugin`` the rows the three tabs list,
        ``projectSkills`` the skills of a repository by its folder,
        ``spend`` and ``recommendations`` the fields of those two replies,
        ``machineWorkDirs`` the fields of the ``machineWorkDirs`` reply of
        each registered machine.
    """
    return {
        "registry": {
            "extension": _package_registry("extension", EXTENSIONS),
            "plugin": _package_registry("plugin", PLUGINS),
        },
        "jobs": _jobs(),
        "machines": _machines(),
        "machineWorkDirs": {name: _work_dirs(name) for name, _login, _what in world.MACHINES},
        "apps": _apps(),
        "skills": SKILLS,
        "projectSkills": PROJECT_SKILLS,
        "extension": _listed(EXTENSIONS),
        "plugin": _listed(PLUGINS),
        "spend": _spend(),
        "recommendations": {"generatedAt": _at(0, 6), "tasks": list(RECOMMENDATIONS)},
    }
