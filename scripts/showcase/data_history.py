# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Made-up data of the showcase's ``history`` area: the Chats panel and the Projects page.

Six days of Maya's work, Thanksgiving to the Tuesday after Cyber Monday:
31 tasks in 22 chats, eight of the chats in the three projects of
``world.PROJECTS``.  ``build`` returns what the daemon keeps in
``history.db``, in the shape ``daemon_history.js`` answers from:

* ``rows``: one per task, the per-task fields of a ``history`` session
  (``server.py: _get_history``);
* ``chats``: per chat its title, star, pin and project (the
  ``chat_summaries`` table);
* ``projects``: the rows of the ``projects`` event.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from functools import cache
from typing import Any, NamedTuple

from showcase import world

from kiss.agents.sorcar.chat_summary import summarize_chat
from kiss.agents.sorcar.task_metadata import ALL_TAGS

# The product's "Max budget per task ($)" (Settings) and what a project overrides of it.
MAX_BUDGET = 25.0
PROJECT_BUDGETS = {"p-storefront": 40.0, "p-finance": 10.0}

# The address of each registered machine's daemon (``machines.Machine.url``).
MACHINE_URLS = {
    name: f"https://{address.split('@')[1]}:8787" for name, address, _what in world.MACHINES
}
STUDIO = world.LINUX_MACHINES[0]

# (id, description, default model, created days before world.NOW), oldest first.
_PROJECTS = (
    (
        "p-storefront",
        "The online store's code: checkout, search, order history and the CI pipeline.",
        world.ROUTER,
        78,
    ),
    (
        "p-finance",
        "Invoices, bank reconciliation and the monthly paperwork for the bookkeeper.",
        world.REVIEW_MODEL,
        57,
    ),
    (
        "p-offsite",
        "The March offsite in Lisbon for 12 people: dates, travel, hotel, agenda and budget.",
        "",
        13,
    ),
)


class _Task(NamedTuple):
    """One task of a chat, as its ``task_history`` row holds it."""

    id: int
    days_ago: int  # 0 is the day of world.NOW
    clock: str  # launch time, "HH:MM"
    minutes: int  # run time; 0 while the task runs
    steps: int
    tokens: int
    cost: float
    tags: str  # comma-joined, in the order of ALL_TAGS; "" while the task runs
    text: str
    state: str = "done"  # "done", "failed", "running" or "asking" (running, blocked on a question)
    model: str = world.MODEL
    sea: str = ""
    parallel: bool = False
    favorite: bool = False
    pinned: bool = False


class _Chat(NamedTuple):
    """One chat: its tasks, oldest first, and its ``chat_summaries`` row."""

    key: str
    work_dir: str
    tasks: tuple[_Task, ...]
    project: str = ""
    title: str = ""  # the title the user typed over the computed summary
    favorite: bool = False
    pinned: bool = False
    machine: str = ""  # the registered machine the chat's tasks ran on


_CHATS = (
    _Chat(
        "support",
        world.HOME,
        (
            _Task(
                4230, 0, "10:17", 0, 15, 236_000, 0.77, "",
                "Answer the 14 late-delivery support tickets. Offer free express shipping "
                "on the next order and leave each reply as a draft for my review.",
                state="running", parallel=True,
            ),
        ),
    ),
    _Chat(
        "reranker",
        world.LINUX_STOREFRONT,
        (
            _Task(
                4190, 1, "09:15", 22, 37, 905_000, 2.94, "work,coding,data",
                "Train a search reranker from November click logs. Build the training set "
                "first and hold out the last three days for evaluation.",
            ),
            _Task(
                4228, 0, "10:03", 0, 23, 412_000, 1.31, "",
                "Fine-tune on both GPUs and report recall at 10 against the model in "
                "production.",
                state="running",
            ),
        ),
        machine=STUDIO,
    ),
    _Chat(
        "docks",
        world.HOME,
        (
            _Task(
                4226, 0, "09:58", 0, 12, 164_000, 0.52, "",
                "Order two laptop docks for the new hires. Stay under $180 each and have "
                "them delivered to the office before Monday.",
                state="asking",
            ),
        ),
    ),
    _Chat(
        "briefing",
        world.HOME,
        (
            _Task(
                4141, 4, "07:50", 3, 9, 152_000, 0.14, "work,messaging,scheduling",
                "Brief me for Friday: unread mail, today's meetings and the Black Friday alerts.",
                model=world.FAST_MODEL,
            ),
            _Task(
                4188, 1, "07:40", 3, 10, 171_000, 0.16, "work,messaging,scheduling",
                "Brief me for Monday: weekend mail, this week's calendar and the open alerts.",
                model=world.FAST_MODEL,
            ),
            _Task(
                4212, 0, "07:45", 3, 9, 148_000, 0.13, "work,messaging,scheduling",
                "Brief me for Tuesday: unread mail, today's meetings and the overnight alerts.",
                model=world.FAST_MODEL,
            ),
        ),
        title="Morning briefing: inbox, calendar and overnight alerts",
        pinned=True,
    ),
    _Chat(
        "dashboard",
        world.HOME,
        (
            _Task(
                4127, 5, "10:15", 21, 49, 1_520_000, 5.01, "work,data",
                "Build a weekly sales dashboard from order data. Show revenue, orders and "
                "conversion by channel, and refresh it every Monday at 7 am.",
                favorite=True, pinned=True,
            ),
        ),
    ),
    _Chat(
        "checkout",
        world.STOREFRONT,
        (
            _Task(
                world.CHECKOUT_TASK_ID, 0, "09:02", 17, 46, 1_480_000, 4.87,
                "work,coding,testing", world.CHECKOUT_TASK,
            ),
        ),
        project="p-storefront",
        title="Fix the flaky checkout test",
    ),
    _Chat(
        "wallet",
        world.STOREFRONT,
        (
            _Task(
                4193, 1, "10:05", 31, 78, 2_840_000, 9.36, "work,coding",
                "Add wallet checkout behind a feature flag. Keep card payments the default "
                "and log every wallet error with the order id.",
                parallel=True,
            ),
            _Task(
                4198, 1, "13:02", 19, 52, 1_710_000, 5.63, "work,coding,testing",
                "Cover the wallet checkout with end-to-end tests, including a declined card "
                "and a canceled payment sheet.",
            ),
            _Task(
                4209, 1, "17:15", 5, 12, 204_000, 0.67, "work,writing,docs",
                "Write the rollout plan for wallet checkout: 5% of shoppers, then 25%, then "
                "everyone, with the metric that stops each step.",
            ),
        ),
        project="p-storefront",
    ),
    _Chat(
        "invoice-pdf",
        world.STOREFRONT,
        (
            _Task(
                4179, 2, "14:20", 26, 63, 2_210_000, 7.28, "work,coding,testing",
                "Add PDF invoices to order history. Reuse the invoice e-mail template and "
                "cover the download with a test.",
                favorite=True,
            ),
        ),
        project="p-storefront",
    ),
    _Chat(
        "search",
        world.STOREFRONT,
        (
            _Task(
                4144, 4, "09:10", 34, 71, 2_470_000, 8.12, "work,coding,debugging",
                "Speed up the product search endpoint. Profile it, find where the time goes "
                "and cut p95 latency below 200 ms without changing the ranking.",
            ),
            _Task(
                4154, 4, "14:25", 11, 29, 702_000, 2.31, "work,testing,devops",
                "Add a search latency benchmark to CI that fails when p95 regresses by more "
                "than 10%.",
            ),
        ),
        project="p-storefront",
    ),
    _Chat(
        "survey",
        world.OFFSITE,
        (
            _Task(
                4196, 1, "11:20", 5, 13, 188_000, 0.61, "work,messaging,scheduling",
                "Survey the team about the Lisbon offsite. Ask for date conflicts in March, "
                "dietary needs and passport expiry, and collect the answers in a sheet.",
            ),
        ),
        project="p-offsite",
    ),
    _Chat(
        "agenda",
        world.OFFSITE,
        (
            _Task(
                4163, 3, "09:50", 8, 19, 334_000, 1.10, "work,writing,scheduling",
                "Draft a three-day agenda for the offsite. Two workshop days on the 2027 "
                "roadmap, one free day, and dinners within walking distance of Alfama.",
            ),
        ),
        project="p-offsite",
    ),
    _Chat(
        "reconcile",
        world.FINANCE,
        (
            _Task(
                4201, 1, "14:10", 12, 34, 842_000, 2.69, "work,data,finance",
                "Reconcile November invoices against the bank export. Flag every mismatch "
                "over $5 and list the unpaid invoices by age.",
                model=world.REVIEW_MODEL,
            ),
            _Task(
                4205, 1, "15:40", 3, 8, 96_000, 0.31, "work,messaging,finance",
                "Email the two mismatched invoices to the bookkeeper with the bank lines as "
                "evidence.",
                model=world.REVIEW_MODEL,
            ),
        ),
        project="p-finance",
    ),
    _Chat(
        "overdue",
        world.FINANCE,
        (
            _Task(
                4150, 4, "11:40", 4, 10, 131_000, 0.42, "work,writing,finance",
                "Chase the three overdue invoices from October. Write a polite reminder for "
                "each customer with the amount, the due date and the payment link.",
                model=world.REVIEW_MODEL,
            ),
        ),
        project="p-finance",
    ),
    _Chat(
        "supplier-invoices",
        world.FINANCE,
        (
            _Task(
                4167, 3, "11:15", 13, 36, 918_000, 2.94, "work,data,finance",
                "Extract line items from 23 supplier invoice PDFs. Put them in one "
                "spreadsheet with supplier, date, SKU, quantity and unit price.",
                model=world.REVIEW_MODEL,
            ),
        ),
    ),
    _Chat(
        "cyber-monday",
        world.HOME,
        (
            _Task(
                4221, 0, "09:31", 9, 27, 684_000, 2.26, "work,data",
                "Report Cyber Monday sales by channel. Compare them with last year and with "
                "Black Friday, and chart revenue by hour.",
            ),
        ),
    ),
    _Chat(
        "hiring",
        world.HOME,
        (
            _Task(
                4214, 0, "08:10", 14, 41, 1_260_000, 4.15, "work,review",
                "Screen 38 applications for the backend role. Score each against the job "
                "description and shortlist the top eight with one line of reasoning.",
                sea=world.ROUTER, parallel=True,
            ),
            _Task(
                4219, 0, "09:24", 4, 11, 212_000, 0.70, "work,writing",
                "Draft eight interview questions on payments, idempotency and retries, with "
                "what a strong answer covers.",
                sea=world.ROUTER,
            ),
            _Task(
                4224, 0, "09:48", 6, 18, 301_000, 0.99, "work,messaging,scheduling",
                "Schedule first-round interviews with the top five candidates next week and "
                "send the calendar invitations.",
                sea=world.ROUTER,
            ),
        ),
    ),
    _Chat(
        "newsletter",
        world.HOME,
        (
            _Task(
                4203, 1, "15:05", 7, 16, 262_000, 0.86, "work,writing",
                "Draft the December newsletter for store customers. Lead with the holiday "
                "shipping deadlines, then the gift guide and the longer returns window.",
            ),
        ),
        favorite=True,
    ),
    _Chat(
        "restore",
        world.STOREFRONT,
        (
            _Task(
                4215, 0, "08:31", 24, 39, 1_020_000, 3.35, "work,devops,failed",
                "Restore last night's backup into staging. Verify the row counts of orders, "
                "customers and payments against production.",
                state="failed",
            ),
        ),
    ),
    _Chat(
        "shipping",
        world.HOME,
        (
            _Task(
                4176, 2, "10:30", 16, 44, 1_370_000, 4.49, "work,research,browsing",
                "Research carbon-neutral shipping for the store. Compare three providers: "
                "rates for a 2 lb parcel, delivery times and how each offsets emissions.",
                sea=world.ROUTER, parallel=True, favorite=True,
            ),
        ),
    ),
    _Chat(
        "dinners",
        world.HOME,
        (
            _Task(
                4183, 2, "17:40", 6, 14, 174_000, 0.16, "personal,shopping",
                "Plan a week of dinners for two. Keep each under 40 minutes, reuse "
                "ingredients, and build the grocery order for Monday delivery.",
                model=world.FAST_MODEL,
            ),
        ),
    ),
    _Chat(
        "returns-policy",
        world.HOME,
        (
            _Task(
                4207, 1, "16:05", 5, 9, 143_000, 0.47, "work,writing",
                "Translate the returns policy into Spanish and Portuguese. Keep the legal "
                "terms exact and list every sentence you were unsure about.",
            ),
        ),
    ),
    _Chat(
        "monitor",
        world.HOME,
        (
            _Task(
                4158, 4, "16:45", 8, 22, 286_000, 0.26, "personal,browsing,shopping",
                "Find the best price for a 4K monitor. Compare five stores during the Black "
                "Friday sale, include shipping, and say whether to wait for Monday.",
                model=world.FAST_MODEL,
            ),
        ),
    ),
)


def chat_id(key: str) -> str:
    """Return the id of the chat ``key`` names (``"hiring"``, ``"wallet"``, ...).

    Args:
        key: A chat's key in this module's chat table.

    Returns:
        The 32-digit id its rows carry as ``id`` and its panel as ``data-chat-id``.
    """
    if key == "checkout":
        return world.CHECKOUT_CHAT_ID
    return uuid.uuid5(uuid.NAMESPACE_URL, f"kiss-showcase/chat/{key}").hex


def _row(chat: _Chat, task: _Task) -> dict[str, Any]:
    """Return the per-task fields of *task*'s ``history`` session."""
    hour, minute = map(int, task.clock.split(":"))
    launched = (world.NOW - timedelta(days=task.days_ago)).replace(hour=hour, minute=minute)
    start_ms = int(launched.timestamp() * 1000)
    running = task.state in ("running", "asking")
    row: dict[str, Any] = {
        "id": chat_id(chat.key),
        "task_id": str(task.id),
        "title": task.text,
        "timestamp": launched.timestamp(),
        "has_events": True,
        "failed": task.state == "failed",
        "is_running": running,
        "awaiting_answer": task.state == "asking",
        "tokens": task.tokens,
        "cost": task.cost,
        "steps": task.steps,
        "max_budget": PROJECT_BUDGETS.get(chat.project, MAX_BUDGET),
        "is_favorite": task.favorite,
        "is_pinned": task.pinned,
        "work_dir": chat.work_dir,
        "model": task.model,
        "is_parallel": task.parallel,
        "is_cron": False,
        "startTs": start_ms,
        "endTs": 0 if running else start_ms + task.minutes * 60_000,
        "tags": task.tags,
        "sea": task.sea,
    }
    if chat.machine:
        row["machine"] = chat.machine
        row["machine_url"] = MACHINE_URLS[chat.machine]
    return row


def _chat_summary(chat: _Chat) -> dict[str, Any]:
    """Return *chat*'s ``chat_summaries`` row: the computed summary and what the user set."""
    return {
        "title": chat.title,
        "summary": summarize_chat([task.text for task in chat.tasks]),
        "is_favorite": chat.favorite,
        "is_pinned": chat.pinned,
        "project": chat.project,
    }


def _project(project_id: str, description: str, model: str, days_ago: int) -> dict[str, Any]:
    """Return one row of the ``projects`` event (``persistence._project_row_to_dict``)."""
    names = {pid: (name, work_dir) for pid, name, work_dir in world.PROJECTS}
    name, work_dir = names[project_id]
    settings: dict[str, Any] = {"default_work_dir": work_dir}
    if model:
        settings["default_model"] = model
    if project_id in PROJECT_BUDGETS:
        settings["max_budget"] = PROJECT_BUDGETS[project_id]
    created = (world.NOW - timedelta(days=days_ago)).timestamp()
    return {
        "id": project_id,
        "name": name,
        "description": description,
        "settings": settings,
        "isPinned": False,
        "createdAt": created,
        "updatedAt": created,
    }


@cache
def build() -> dict[str, Any]:
    """Return the area's data, read by ``daemon_history.js`` as ``window.__daemon.data.history``.

    Built once per process (``app_page`` and ``data_run`` both read it);
    callers must not change it.
    """
    machines = [name for name, _address, _what in world.MACHINES]
    return {
        "rows": [_row(chat, task) for chat in _CHATS for task in chat.tasks],
        "chats": {chat_id(chat.key): _chat_summary(chat) for chat in _CHATS},
        "projects": [_project(*project) for project in _PROJECTS],
        "machines": machines,
        "machineLabels": {name: name for name in machines},
        "localMachine": world.MACHINE,
        "workDirs": list(world.WORK_DIRS),
        "allTags": list(ALL_TAGS),
    }
