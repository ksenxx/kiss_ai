# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Cost-tier routing — the one copy of what the autorouter SEAs share.

:mod:`kiss.agents.seas.autorouter.autorouter_sea` and its Amazon Bedrock twin
:mod:`kiss.agents.seas.brautorouter.brautorouter_sea` route each unit of a task
to the cheapest model tier (``small``, ``medium``, ``frontier``) that finishes
it.  A router's file holds what is its own: the candidate list, the model the
routed session runs on, its help text and its SEA class.  Everything the
routers have in common is here, so a fix reaches every router:

* the tiers, cost bands of the catalog price of a reference unit
  (:data:`TIER_MAX_USD`, :func:`model_tier`, :func:`tiers_by_cost`);
* :class:`TierRouter`, one router's candidate list with what reads it: the
  ``model_menu`` and ``pick_model`` tools, the frontier pick
  (:meth:`TierRouter.orchestrator_model`), the list of the router's tools
  (:meth:`TierRouter.tools`) and the body of its ``on_picked_as_model`` hook
  (:meth:`TierRouter.picked_as_model`);
* the tools that read no candidate list: :func:`estimate_cost`,
  :func:`observed_call_costs` and :func:`log_decision`, which appends to the
  ledger ``$KISS_HOME/MODEL_DECISIONS.md`` shared by every task of the
  installation;
* :func:`observed_evidence`, the content of ``$KISS_HOME/AUTOROUTER.md`` a
  router splices into its prompt: a dated table plus bullets on what this
  installation's own task history shows about each model's cost, speed and
  reliability, rewritten from ``$KISS_HOME/history.db`` and the ``events.db``
  beside it outside the routers;
* :func:`derived_prompt`, the autorouter's protocol under the name of a
  router derived from it.

Prices and availability come from :mod:`kiss.core.models.model_info` at call
time, so a menu is always the one this installation can run.  The routing
protocol itself is one string literal, the autorouter's ``SYSTEM_PROMPT``,
which stays in the autorouter's file because a prompt tuner edits it there;
every other router takes it through :func:`derived_prompt`.

The daemon re-executes a SEA file for every task but imports this module
once, so this module reads no file when it loads: a router calls
:func:`observed_evidence` or :func:`derived_prompt` from its own file, and a
refreshed evidence file reaches the next task's prompt.
"""

from __future__ import annotations

import json
import math
import operator
import os
import stat
import statistics
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.db_files import archive_db_path, connect_read_only
from kiss.core import singularity
from kiss.core.brand import HOME_DIR
from kiss.core.config import kiss_home, machine_home
from kiss.core.models.model_info import (
    _callers_entry,
    _guests_registry,
    get_available_models,
    get_default_model,
)
from kiss.core.utils import seed_file_atomically
from kiss.scripts.sync_kiss_notes import SyncError, lock_note, read_note
from kiss.server import access
from kiss.server.agent_state import current_agent

DEFAULT_TOKENS_IN = 200_000
"""Prompt tokens a sub-agent that reads a medium codebase and runs tests uses."""

DEFAULT_TOKENS_OUT = 20_000
"""Completion tokens such a sub-agent produces."""

TIER_MAX_USD: dict[str, float] = {"small": 0.10, "medium": 1.00, "frontier": math.inf}
"""Cost bands, cheapest first: a model belongs to the first tier whose ceiling (USD) covers
its catalog cost for a reference unit of :data:`DEFAULT_TOKENS_IN` prompt and
:data:`DEFAULT_TOKENS_OUT` completion tokens (:func:`model_tier`)."""

TIER_NAMES = tuple(TIER_MAX_USD)
"""The routing tiers, cheapest first."""

Candidates = tuple[tuple[str, str], ...]
"""Ordered ``(model, note)`` candidates, preferred first."""

LEDGER_NAME = "MODEL_DECISIONS.md"
"""File name of the routing ledger inside the KISS home directory (``$KISS_HOME``)."""

LEDGER_HEADER = (
    "# Model routing decisions\n\n"
    "| time (UTC) | task_id | unit | tier | model | reason | outcome |\n"
    "|---|---|---|---|---|---|---|\n"
)
"""Title and table header written when the ledger is created."""

CELL_MAX_CHARS = 120
"""Longest ``unit``, ``reason`` or ``outcome`` cell :func:`log_decision` writes; a longer
one is cut and ends with ``...`` so a ledger row stays one terse line."""

EVIDENCE_NAME = "AUTOROUTER.md"
"""File name, inside the KISS home directory, of the observed model evidence:
a stamp line, a dated table and bullets."""

EVIDENCE_MAX_CHARS = 2500
"""Most characters of the evidence file that reach a prompt (about 700 tokens).
:func:`observed_evidence` cuts a longer file (hand-edited, or merged across machines)
at a line boundary."""

EVIDENCE_CUT = (
    f"_[evidence cut at {EVIDENCE_MAX_CHARS} characters; keep the file within that size]_"
)
"""Line appended in place of the part of an over-long evidence file a prompt drops."""

NO_EVIDENCE = (
    f"_No observed evidence yet: `~/{HOME_DIR}/AUTOROUTER.md` is missing or empty. Route on the "
    "tier order alone until this installation's task history has been measured._"
)
"""What a prompt says in place of the evidence when the file is missing or empty."""

INTRO = "## Model routing protocol (autorouter)\n\nYou are the autorouter."
"""How the autorouter's protocol opens; :func:`derived_prompt` renames the router in it."""

AFTER_EVIDENCE = "\n\n## Hard rules"
"""What follows the evidence in the autorouter's protocol; :func:`derived_prompt` finds the
evidence block by it."""


def evidence_path() -> Path:
    """Return the path of the observed model evidence: ``<KISS home>/AUTOROUTER.md``.

    The KISS home is ``$KISS_HOME`` when set, else the brand's home directory
    (``~/.kiss`` for KISS Sorcar, ``~/.s10s`` for Seamless Loop): the
    directory of ``history.db`` and the ledger, so the evidence measured
    from the task history lives next to that history and travels
    with it.
    """
    return machine_home() / EVIDENCE_NAME


def observed_evidence() -> str:
    """Return the observed-model-evidence Markdown a router splices into its prompt.

    The content of :func:`evidence_path` with surrounding blank lines removed,
    or :data:`NO_EVIDENCE` when the file is missing, unreadable or blank.  A
    file over :data:`EVIDENCE_MAX_CHARS` characters is cut at the last line
    break within the cap (mid-line only when its first line alone exceeds
    the cap) and ends with :data:`EVIDENCE_CUT`, so a hand-edited or
    machine-merged file cannot inflate every prompt.  A router calls this
    when its SEA file loads, which the daemon does for every task the SEA
    runs, so a refreshed file reaches the next task's prompt.

    The file is read under its lock (``sync_kiss_notes.read_note``), which
    a notes sync holds while it rewrites the file in place: it is never
    seen half rewritten.  A file that is not UTF-8, is no regular file or
    stays locked is unreadable.
    """
    try:
        text = (read_note(str(evidence_path())) or "").strip()
    except (OSError, UnicodeError, SyncError):
        text = ""
    if len(text) > EVIDENCE_MAX_CHARS:
        head = text[: EVIDENCE_MAX_CHARS + 1]  # a break right at the cap keeps its line
        kept = head.rpartition("\n")[0] or head[:EVIDENCE_MAX_CHARS]
        text = f"{kept.rstrip()}\n\n{EVIDENCE_CUT}"
    return text or NO_EVIDENCE


def derived_prompt(prompt: str, loaded: str, router: str) -> str:
    """Return the autorouter's protocol for *router*, a router derived from the autorouter.

    :data:`INTRO` (the heading and the opening sentence) names *router* in
    place of the autorouter, and the evidence block holds the evidence file
    as it is now (:func:`observed_evidence`); the rest of the protocol is
    shared word for word.  A derived SEA file calls this when it loads, with
    the ``SYSTEM_PROMPT`` and the ``EVIDENCE`` of the imported autorouter
    module: the loader re-executes the derived file for every task, but the
    daemon imports the autorouter module once, so that module's prompt
    keeps the evidence of the day it was imported.

    Only the evidence block is swapped: the *loaded* text that ends right
    before the last :data:`AFTER_EVIDENCE` heading.  An evidence text that
    repeats a sentence of the protocol, or that heading, rewrites no rule.

    Args:
        prompt: The autorouter's protocol (``autorouter_sea.SYSTEM_PROMPT``).
        loaded: The evidence *prompt* was built with (``autorouter_sea.EVIDENCE``).
        router: The derived SEA's command name.

    Raises:
        ValueError: When *prompt* no longer opens with :data:`INTRO` or its
            evidence block no longer ends right before :data:`AFTER_EVIDENCE`.
    """
    if not prompt.startswith(INTRO):
        raise ValueError(f"autorouter SYSTEM_PROMPT no longer opens with {INTRO!r}")
    before, heading, rest = prompt.removeprefix(INTRO).rpartition(AFTER_EVIDENCE)
    if not heading or not before.endswith(loaded):
        raise ValueError(f"autorouter SYSTEM_PROMPT evidence no longer ends at {AFTER_EVIDENCE!r}")
    body = before.removesuffix(loaded) + observed_evidence() + heading + rest
    return INTRO.replace("autorouter", router) + body


def _priced(
    model: str,
    note: str,
    runnable: set[str],
    tokens_in: int,
    tokens_out: int,
    registered: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one candidate record: the caller's catalog prices, estimated cost and availability.

    *registered* is the registry (``MY_MODELS.json``) as read by a caller that prices many
    models by one reading of it (``_guests_registry``); it is read when the model needs it,
    if omitted.
    """
    info = _callers_entry(model, registered)
    if info is None:
        return {"model": model, "runnable": False, "note": f"{note}; not in the model catalog"}
    cost = (info.input_price_per_1M * tokens_in + info.output_price_per_1M * tokens_out) / 1e6
    return {
        "model": model,
        "input_per_1M": info.input_price_per_1M,
        "output_per_1M": info.output_price_per_1M,
        "estimated_usd": round(cost, 4),
        "runnable": model in runnable,
        "note": note,
    }


def model_tier(model: str, registered: dict[str, Any] | None = None) -> str:
    """Return the tier of *model* decided by its catalog cost, or ``""`` when it is not priced.

    The cost is that of a reference unit of :data:`DEFAULT_TOKENS_IN` prompt
    and :data:`DEFAULT_TOKENS_OUT` completion tokens; the tier is the first
    of :data:`TIER_MAX_USD` whose ceiling covers it.

    Args:
        model: A model name from the catalog.
        registered: The registry (``MY_MODELS.json``) as read by a caller
            that asks about many models by one reading of it
            (:func:`~kiss.core.models.model_info._guests_registry`);
            read when the model needs it, if omitted.
    """
    record = _priced(model, "", set(), DEFAULT_TOKENS_IN, DEFAULT_TOKENS_OUT, registered)
    if "estimated_usd" not in record:
        return ""
    return next(tier for tier, cap in TIER_MAX_USD.items() if record["estimated_usd"] <= cap)


def tiers_by_cost(models: Candidates) -> dict[str, Candidates]:
    """Split *models* into the cost tiers of :func:`model_tier`, keeping their order.

    Args:
        models: A router's candidate list, preferred first.

    Returns:
        Tier name -> the candidates of that tier, for every name of
        :data:`TIER_NAMES`; a candidate missing from the catalog is in none.
    """
    tiers: dict[str, list[tuple[str, str]]] = {tier: [] for tier in TIER_NAMES}
    registered = _guests_registry()
    for model, note in models:
        tier = model_tier(model, registered)
        if tier:
            tiers[tier].append((model, note))
    return {tier: tuple(candidates) for tier, candidates in tiers.items()}


def _candidates(
    models: Candidates, tier: str, tokens_in: int, tokens_out: int, exclude: str
) -> list[dict[str, Any]]:
    """Return the priced candidates of *models* in *tier*, in preference order, minus *exclude*."""
    excluded = set(exclude.replace(",", " ").split())
    runnable = set(get_available_models())
    registered = _guests_registry()
    return [
        _priced(model, note, runnable, tokens_in, tokens_out, registered)
        for model, note in tiers_by_cost(models)[tier]
        if model not in excluded
    ]


@dataclass(frozen=True)
class TierRouter:
    """One router's candidate list with everything that reads it.

    A router's SEA file makes one (``ROUTER = TierRouter("autorouter", MODELS)``)
    and its SEA class hands :meth:`tools` and :meth:`picked_as_model` to the
    SEA contract.  The routers share one protocol, which names the tools and
    their arguments, so they take the tools from here too.
    """

    name: str
    """The command name of the router's SEA (``autorouter``)."""

    models: Candidates
    """Every routing candidate, preferred first; a candidate's tier is :func:`model_tier`."""

    def model_menu(
        self, tokens_in: int = DEFAULT_TOKENS_IN, tokens_out: int = DEFAULT_TOKENS_OUT
    ) -> str:
        """List the candidate models by cost tier with prices, cost estimate and availability.

        A model's tier is decided by its catalog cost for a 200k-in, 20k-out unit:
        small up to $0.10, medium up to $1, frontier above.

        Args:
            tokens_in: Prompt tokens the unit is expected to consume (default 200k).
            tokens_out: Completion tokens the unit is expected to produce (default 20k).

        Returns:
            JSON: tier name -> ordered list of ``{model, input_per_1M, output_per_1M,
            estimated_usd, runnable, note}`` records; ``runnable`` is true when the
            model's provider credential is configured on this installation.
        """
        menu = {
            tier: _candidates(self.models, tier, tokens_in, tokens_out, "") for tier in TIER_NAMES
        }
        return json.dumps(menu, indent=2)

    def pick_model(
        self,
        tier: str,
        tokens_in: int = DEFAULT_TOKENS_IN,
        tokens_out: int = DEFAULT_TOKENS_OUT,
        exclude: str = "",
    ) -> str:
        """Pick the preferred runnable model of a cost tier.

        Args:
            tier: ``small``, ``medium`` or ``frontier``.
            tokens_in: Prompt tokens the unit is expected to consume (default 200k).
            tokens_out: Completion tokens the unit is expected to produce (default 20k).
            exclude: Models that already failed this unit, separated by commas or spaces.

        Returns:
            JSON ``{model, tier, input_per_1M, output_per_1M, estimated_usd, note}`` of
            the first candidate of the tier whose provider credential is configured, or
            an ``Error:`` line when the tier is unknown or has no runnable candidate.
        """
        if tier not in TIER_NAMES:
            return f"Error: unknown tier {tier!r}; use one of {', '.join(TIER_NAMES)}."
        candidates = _candidates(self.models, tier, tokens_in, tokens_out, exclude)
        usable = [candidate for candidate in candidates if candidate["runnable"]]
        if not usable:
            return (
                f"Error: no runnable model in tier {tier!r} (excluded: {exclude or 'none'}); "
                "configure an API key for one of its candidates or route one tier up."
            )
        chosen = dict(usable[0], tier=tier)
        del chosen["runnable"]
        return json.dumps(chosen, indent=2)

    def orchestrator_model(self) -> str:
        """Return the best runnable frontier model.

        The first runnable frontier-cost candidate of :attr:`models`; when none
        is runnable, the best runnable function-calling model in the picker's
        order, and on a keyless install the default model, as any run would
        get.  Routed sessions themselves run on the router's ``ROUTER_MODEL``.

        Returns:
            A model name from the catalog.
        """
        from kiss.server.autocomplete import ranked_function_calling_models

        runnable = set(get_available_models())
        for model, _note in tiers_by_cost(self.models)["frontier"]:
            if model in runnable:
                return model
        ranked = ranked_function_calling_models()
        return ranked[0] if ranked else get_default_model()

    def tools(self) -> list[Callable[..., str]]:
        """Return the routing tools of this router, in the order a run offers them.

        The priced menu and the pick of :attr:`models`, the cost estimate, the
        observed call costs and the ledger.
        """
        return [self.model_menu, self.pick_model, estimate_cost, observed_call_costs, log_decision]

    def picked_as_model(self, work_dir: str) -> str:
        """Hand the pick of this router as a tab's model to the private package, where installed.

        The body of the routers' ``on_picked_as_model`` hook, which the daemon
        runs when the router is picked in the model picker and once per run
        whose model is the router (``sea_commands.run_picked_hook``); it logs
        the returned note.

        Args:
            work_dir: Work directory of the run.

        Returns:
            The note of the private package, which keeps the observed
            model evidence refreshed; ``""`` in a release.
        """
        private_seas = singularity.module("seas")
        if private_seas is None:
            return ""
        note: str = private_seas.router_picked(work_dir, self.name, self.orchestrator_model())
        return note


def estimate_cost(
    model: str, tokens_in: int = DEFAULT_TOKENS_IN, tokens_out: int = DEFAULT_TOKENS_OUT
) -> str:
    """Estimate the USD cost of one run of a model from the local catalog prices.

    Args:
        model: A model name from the catalog (see ``model_menu``).
        tokens_in: Prompt tokens (default 200k).
        tokens_out: Completion tokens (default 20k).

    Returns:
        JSON ``{model, input_per_1M, output_per_1M, estimated_usd}``, or an
        ``Error:`` line when the model is not in the catalog.
    """
    record = _priced(model, "", set(), tokens_in, tokens_out)
    if "estimated_usd" not in record:
        return f"Error: unknown model {model!r}; it is not in the local model catalog."
    return json.dumps(
        {k: record[k] for k in ("model", "input_per_1M", "output_per_1M", "estimated_usd")}
    )


OBSERVED_TASKS = 5000
"""The most tasks :func:`observed_call_costs` reads the events of.

The newest in its window that made a model call.
"""

_IS_LLM_CALL = (
    "CASE WHEN json_valid(event_json) THEN json_extract(event_json, '$.type') END = 'llm_call'"
)
"""SQL that keeps the ``llm_call`` rows of ``events``.

The type is compared decoded: a raw text match would miss an escaped one,
or one written without the space after its colon.  ``CASE`` fixes the
order: ``json_extract`` raises on a row that is not JSON.
"""


def _llm_call_events(history_path: Path, cutoff: float) -> Iterator[tuple[str, str]]:
    """Yield ``(task_id, event_json)`` per ``llm_call`` event of the tasks launched since *cutoff*.

    *history_path* (``history.db``, its events in the ``events.db`` beside
    it) keeps the chats used in the last 30 days; the older ones are in its
    archive (``history.old.db`` with ``events.old.db``), which a longer
    window reaches: it is read after the live database when it exists.
    Both are opened read-only, and nothing is moved between them.  The
    tasks are those of the user the calling code runs for, at most
    :data:`OBSERVED_TASKS` in all: the newest of both databases together
    that made a call, whichever of them holds a task.  A task without a
    call takes the place of none: any number of newer tasks that called
    no model hide no older call.  A task that is in both (a chat on its
    way from one to the other) counts once, and is read where the live one
    is.  Each database is read in one transaction, so in one snapshot: its
    tasks and their events cannot come from two commits of a writer.
    """
    own, own_params = access.caller_rows_sql()
    paths = [p for p in (history_path, Path(archive_db_path(history_path))) if p.exists()]
    seen: set[str] = set()
    newest: list[tuple[float, str, Path]] = []
    with ExitStack() as opened:
        # as_uri() in there escapes the path: a `#`, `?` or `%` in it is not URI syntax
        conns = {
            path: opened.enter_context(closing(connect_read_only(path, timeout=30.0)))
            for path in paths
        }
        for path, conn in conns.items():
            conn.execute("BEGIN")
            # The newest of one database are all of it that the newest of both can hold.
            for task_id, launched in conn.execute(
                f"SELECT id, timestamp FROM task_history WHERE timestamp >= ? {own}"
                "AND EXISTS (SELECT 1 FROM events "
                f"WHERE events.task_id = task_history.id AND {_IS_LLM_CALL}) "
                "ORDER BY timestamp DESC LIMIT ?",
                (cutoff, *own_params, OBSERVED_TASKS),
            ):
                if task_id not in seen:
                    seen.add(task_id)
                    newest.append((launched, task_id, path))
        newest.sort(key=operator.itemgetter(0), reverse=True)
        del newest[OBSERVED_TASKS:]
        for path, conn in conns.items():
            task_ids = [task_id for _, task_id, where in newest if where == path]
            for start in range(0, len(task_ids), 500):
                chunk = task_ids[start : start + 500]
                placeholders = ",".join("?" * len(chunk))
                yield from conn.execute(
                    "SELECT task_id, event_json FROM events "
                    f"WHERE task_id IN ({placeholders}) AND {_IS_LLM_CALL}",
                    chunk,
                )


def observed_call_costs(days: int = 7, model: str = "") -> str:
    """Aggregate the per-call ``llm_call`` events of recent tasks by model.

    Every model call an agent makes is recorded as an ``llm_call`` event
    with the call's own tokens, USD cost and duration
    (``KissAgent._print_llm_call``), in the ``events.db`` beside the task
    rows of ``history.db``.  This reads the events of the tasks
    launched in the last *days* days and reports, per model, what a call
    actually cost on this installation — the observed price to check
    ``estimate_cost``'s catalog estimate against before dispatching.
    A window longer than the 30 days ``history.db`` keeps reaches the
    tasks of the archive as well (:func:`_llm_call_events`).
    The tasks are those of the user the calling code runs for
    (``access.caller_rows_sql``): what another user of the machine ran is
    not that user's to count.

    Args:
        days: Look-back window in days over task launch times (default 7).
        model: Restrict the report to one model name; empty for every model.

    Returns:
        JSON list ordered by total cost, one record per model:
        ``{model, calls, tasks, total_usd, mean_usd_per_call,
        median_usd_per_call, mean_input_tokens, mean_output_tokens,
        cache_read_share, mean_seconds}``; an empty list when no calls
        were recorded in the window.
    """
    db_path = machine_home() / "history.db"
    if not db_path.exists():
        return "[]"
    cutoff = time.time() - max(1, int(days)) * 86400
    per_model: dict[str, dict[str, Any]] = {}
    for task_id, event_json in _llm_call_events(db_path, cutoff):
        try:
            event = json.loads(event_json)
        except (ValueError, RecursionError):  # a number too long for int()
            continue
        name = event.get("model")
        numbers = _call_numbers(event)
        if not name or not isinstance(name, str) or numbers is None:
            continue
        if model and name != model:
            continue
        agg = per_model.get(name) or {"costs": [], "tasks": set(), "sums": (0.0,) * 5}
        sums = tuple(total + number for total, number in zip(agg["sums"], numbers))
        # Prompt tokens (uncached input + cache writes + reads) are summed
        # in the report too: every total stays a finite float, or the row
        # is skipped before it touches any.
        if not all(map(math.isfinite, (*sums, sums[1] + sums[3]))):
            continue
        per_model[name] = agg
        agg["sums"] = sums
        agg["costs"].append(numbers[0])
        agg["tasks"].add(task_id)
    report = []
    for name, agg in per_model.items():
        calls = len(agg["costs"])
        total_usd, input_tokens, output_tokens, cache_read, ms = agg["sums"]
        prompt_tokens = input_tokens + cache_read
        report.append(
            {
                "model": name,
                "calls": calls,
                "tasks": len(agg["tasks"]),
                "total_usd": round(total_usd, 4),
                "mean_usd_per_call": round(total_usd / calls, 6),
                "median_usd_per_call": round(statistics.median(agg["costs"]), 6),
                "mean_input_tokens": round(prompt_tokens / calls),
                "mean_output_tokens": round(output_tokens / calls),
                "cache_read_share": round(cache_read / prompt_tokens, 3) if prompt_tokens else 0.0,
                "mean_seconds": round(ms / calls / 1000, 1),
            }
        )
    report.sort(key=lambda r: r["total_usd"], reverse=True)
    return json.dumps(report, indent=2)


_CALL_FIELDS = ("cost", "input_tokens", "cache_write", "output_tokens", "cache_read", "duration_ms")
"""The numeric fields of an ``llm_call`` event :func:`observed_call_costs` adds up."""


def _call_numbers(event: dict[str, Any]) -> tuple[float, float, float, float, float] | None:
    """Return *event*'s cost, prompt input, output, cache-read tokens and milliseconds.

    The prompt input is ``input_tokens + cache_write`` (Anthropic reports
    cache-creation tokens apart from input).  A missing field is 0; one
    that is not a finite, non-negative number (``null``, a string, a
    boolean, an integer too large for a float) makes the event unusable:
    ``None``, so it is skipped without touching any total.
    """
    numbers = []
    for field in _CALL_FIELDS:
        value = event.get(field, 0)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        try:
            number = float(value)
        except OverflowError:
            return None
        if not (math.isfinite(number) and number >= 0):
            return None
        numbers.append(number)
    cost, input_tokens, cache_write, output_tokens, cache_read, ms = numbers
    return cost, input_tokens + cache_write, output_tokens, cache_read, ms


def ledger_path() -> Path:
    """Return the path of the shared routing ledger: ``<KISS home>/MODEL_DECISIONS.md``.

    The KISS home is ``$KISS_HOME`` when set, else the brand's home directory
    (``~/.kiss`` for KISS Sorcar, ``~/.s10s`` for Seamless Loop): the same
    directory as ``history.db``, so the ledger outlives the task's work
    directory and worktree and every task appends to the same file.
    """
    return kiss_home() / LEDGER_NAME


def _current_task_id() -> str:
    """Return the persisted task id of the task calling this tool, or ``""`` outside a task.

    The id is the ``task_history`` row id in ``history.db`` (the one
    ``/task_update <task_id>`` takes), read off the agent whose task thread
    is the calling thread (``None`` outside a registered task).
    """
    agent = current_agent()
    return agent.last_task_id if agent is not None else ""


def log_decision(unit: str, tier: str, model: str, reason: str, outcome: str = "pending") -> str:
    """Append one routing decision to the shared ledger ``$KISS_HOME/MODEL_DECISIONS.md``.

    Call it when a unit is dispatched (outcome ``pending``) and again once its
    acceptance check has run, with the outcome.  Every row carries the id of
    the task that wrote it (``-`` outside a task), so the rows of one run can
    be told apart from the rest of the installation's routing history and
    traced back to the task in ``history.db``.  A row is one terse line: the
    ``unit``, ``reason`` and ``outcome`` cells are collapsed to single-spaced
    text and cut at :data:`CELL_MAX_CHARS` characters (ending in ``...``).

    Args:
        unit: The unit of work, in a few words.
        tier: ``small``, ``medium`` or ``frontier``.
        model: The model the unit was routed to.
        reason: Why this tier, in one clause: the classifier's answer and confidence,
            or the escalation.
        outcome: ``pending``, or what the acceptance check showed, in one clause
            (default ``pending``).

    Returns:
        The path of the ledger the row was appended to, or an ``Error:`` line for an
        unknown tier, a ledger that is not a regular file, or one that stays locked
        (``sync_kiss_notes.LOCK_SECONDS``) or cannot be written.
    """
    if tier not in TIER_NAMES:
        return f"Error: unknown tier {tier!r}; use one of {', '.join(TIER_NAMES)}."
    path = ledger_path()
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    cells = [
        _terse(cell)
        for cell in (stamp, _current_task_id() or "-", unit, tier, model, reason, outcome)
    ]
    try:
        # Created whole and never rewritten: two first writers that both saw
        # no ledger cannot truncate each other's rows with the header.
        seed_file_atomically(path, LEDGER_HEADER)
        # Opened for reading too, so a named pipe put at the path opens at
        # once instead of waiting forever for a reader; anything that is not
        # a regular file is refused before a byte is written.  No Python
        # opener: its return of the bare descriptor is a point where a Stop
        # would leak it, while ``open`` takes the descriptor in one C call.
        with open(path, "a+", encoding="utf-8") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return f"Error: {path} is not a regular file; the row was not logged."
            # Windows emulates O_APPEND with a seek to the end before each
            # write, so two rows written at once (the sub-agents of one run)
            # overwrote each other there; the lock on the ledger makes the
            # append one step everywhere.  It is the lock sync_kiss_notes
            # merges under, with its deadline, and closing the file releases
            # it: the buffered row is flushed while it is still held.
            lock_note(handle)
            handle.write("| " + " | ".join(cells) + " |\n")
    except (OSError, SyncError) as exc:
        return f"Error: cannot append to {path}: {exc}"
    return f"logged to {path}"


def _terse(cell: str) -> str:
    """Return *cell* as one table cell: single-spaced, ``|`` replaced, cut at the cell cap."""
    text = " ".join(cell.replace("|", "/").split())
    if len(text) > CELL_MAX_CHARS:
        text = text[: CELL_MAX_CHARS - 3].rstrip() + "..."
    return text
