# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The effective configuration a sub-task ran with, as a record and as one line.

Every task's ``task_settings`` event (the persisted display event
:meth:`kiss.agents.sorcar.chat_sorcar_agent.ChatSorcarAgent._task_settings_payload`
builds) carries, besides the model, work directory and budget, the
run-configuration keys :func:`run_config_line` documents: which SEA ran,
whether it is a channel, the tool profile, the caller's timeout, which values were
inherited from the calling agent and which inherited or default values
the SEA pinned to its own.  :func:`run_config_line` renders that record
as the ``ran:`` line every ``run_agent`` / ``run_parallel`` result
starts with, so the calling model sees what its sub-task actually ran
with, and the persisted events can be mined for the configuration
causes of failures.

An explicit argument of the call is never pinned over: it wins, or (for
a ``locked`` key) the call is refused before anything runs
(:data:`kiss.agents.sorcar.sea_settings.PRECEDENCE_RULE`).  So
``pinned`` only ever lists values the caller did not choose itself.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

PROVENANCE_EXPLICIT = "explicit"
PROVENANCE_INHERITED = "inherited"
PROVENANCE_USER = "user"
"""The values of a ``run`` command's ``provenance`` wire field (``{setting key: value}``).

The keys are the ``run()`` keyword / SEA setting names (``model``,
``chat_id``, ``add_to_prompt``, ...).  A key with no entry carries a
persisted setting or the daemon's default.  ``user`` marks the one
value the user set by hand for the task: the ``max_budget`` of the
Task Info line, which no SEA setting, lock or dispatch cap replaces
(:func:`user_budget`).
"""


def valid_budget(raw: object) -> float | None:
    """Return *raw*, a budget as the user's page sent it, in USD.

    Returns:
        The budget, a finite number above zero, or ``None`` for
        anything else (a bool, a text, zero, ``NaN``, an infinity).
    """
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    try:
        value = float(raw)
    except OverflowError:  # an integer too large for a float
        return None
    return value if math.isfinite(value) and value > 0 else None


def user_budget(cmd: Mapping[str, Any]) -> float | None:
    """Return the budget (USD) the user set by hand for the task of the ``run`` command *cmd*.

    Args:
        cmd: The command: its ``maxBudget``, when its ``provenance``
            marks ``max_budget`` as the user's (:data:`PROVENANCE_USER`).

    Returns:
        The budget (:func:`valid_budget`), or ``None`` when the command
        has no such budget or its budget is not the user's own.
    """
    provenance = cmd.get("provenance")
    marked = isinstance(provenance, Mapping) and provenance.get("max_budget") == PROVENANCE_USER
    return valid_budget(cmd.get("maxBudget")) if marked else None


def set_user_budget(cmd: dict[str, Any], budget: float) -> None:
    """Make *budget* (USD) what the user set by hand for the task of the ``run`` command *cmd*.

    The command's other ``provenance`` marks stay.

    Args:
        cmd: The command, changed in place.
        budget: The budget (:func:`valid_budget`).
    """
    provenance = cmd.get("provenance")
    marks = provenance if isinstance(provenance, Mapping) else {}
    cmd["maxBudget"] = budget
    cmd["provenance"] = {**marks, "max_budget": PROVENANCE_USER}


def clear_user_budget(cmd: dict[str, Any]) -> None:
    """Take the budget the user set by hand off the ``run`` command *cmd*, with its mark.

    A budget written on the command later (a SEA's) is then not taken
    for the user's.  A command whose budget is not the user's own
    (:func:`user_budget`) is left as it is.

    Args:
        cmd: The command, changed in place.
    """
    if user_budget(cmd) is None:
        return
    del cmd["maxBudget"]
    cmd["provenance"] = {k: v for k, v in cmd["provenance"].items() if k != "max_budget"}


def without_budget_marks(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return the run record *record* for a task whose budget its user set by hand.

    Such a budget is neither the calling agent's, nor a SEA's, nor a
    default: ``max_budget`` leaves the ``inherited``, ``pinned`` and
    ``defaulted`` marks.

    Args:
        record: A ``task_settings`` payload, or the keys a run's
            configuration adds to one.  Marks of another shape stay.
    """
    cleared = dict(record)
    for key in ("inherited", "pinned", "defaulted"):
        marks = record.get(key)
        if isinstance(marks, Mapping):
            cleared[key] = {k: v for k, v in marks.items() if k != "max_budget"}
        elif isinstance(marks, list):
            cleared[key] = [k for k in marks if k != "max_budget"]
    return cleared


def with_default_budget(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return the run record *record* for a task that runs under the default budget.

    ``max_budget`` is among its ``defaulted`` keys and under no other
    mark (:func:`without_budget_marks`).

    Args:
        record: The keys a run's configuration adds to a ``task_settings`` payload.
    """
    marked = without_budget_marks(record)
    marked["defaulted"] = sorted({*marked.get("defaulted", ()), "max_budget"})
    return marked


def note_pinned(pinned: dict[str, list[Any]], key: str, before: Any, value: Any) -> None:
    """Record that a SEA pinned *key* to *value* in place of the inherited or default *before*.

    Nothing is recorded when there was nothing to replace (``None`` or
    ``""``) or the values agree.  Dict values (``model_config``, which
    may hold an API key) are reduced to their key names, so the record
    can be persisted, broadcast and echoed to the calling model.

    Args:
        pinned: The ``pinned`` record to extend in place.
        key: The setting key.
        before: The value the run would have had without the SEA.
        value: The value the SEA's settings write.
    """
    if before is None or before == "" or before == value:
        return
    pinned[key] = [_recordable(before), _recordable(value)]


def _recordable(value: Any) -> Any:
    """Return *value* for the record: a dict as ``dict(key, key, ...)``, else unchanged."""
    if isinstance(value, Mapping):
        return "dict(" + ", ".join(sorted(str(k) for k in value)) + ")"
    return value


def sea_pinned(
    before: Mapping[str, Any],
    staged: Mapping[str, Any],
    fields: Mapping[str, str],
) -> dict[str, list[Any]]:
    """Return which non-empty command values a SEA pinned to its own.

    Prompt getters (``system_prompt`` and the two suffixes) are not
    settings and never count: a SEA with a ``system_prompt()`` replaces
    the inherited one by design.

    Args:
        before: The ``run`` command as the caller sent it.
        staged: The wire fields the SEA's settings write
            (``{wire field: value}``).
        fields: ``{setting key: wire field}`` (``SETTING_FIELDS``).

    Returns:
        ``{setting key: [before, pinned]}`` for every field in *fields*
        whose command value was neither absent, ``None`` nor ``""`` and
        differs from the staged value (see :func:`note_pinned`).
        Empty when nothing was replaced.
    """
    pinned: dict[str, list[Any]] = {}
    for key, field in fields.items():
        if field in staged:
            note_pinned(pinned, key, before.get(field), staged[field])
    return pinned


def defaulted_keys(
    before: Mapping[str, Any],
    staged: Mapping[str, Any],
    fields: Mapping[str, str],
) -> list[str]:
    """Return the setting keys no source supplies, so the daemon fills them from its defaults.

    Args:
        before: The ``run`` command as the caller sent it, with the
            model the tab remembers from its picker filled in (the
            task runner's ``_apply_sea``), since that model, not the
            daemon default, is what a tab's run without one gets.
        staged: The wire fields the SEA's settings write
            (``{wire field: value}``).
        fields: ``{setting key: wire field}`` (``SETTING_FIELDS``).

    Returns:
        The sorted keys of *fields* whose wire field the SEA does not
        write and whose command value is absent, ``None`` or ``""``.
    """
    return sorted(
        key
        for key, field in fields.items()
        if field not in staged and before.get(field) in (None, "")
    )


def inherited_keys(provenance: Any) -> list[str]:
    """Return the setting keys a ``run`` command's ``provenance`` marks as inherited.

    Args:
        provenance: The command's ``provenance`` wire field (anything
            but a dict counts as empty).
    """
    if not isinstance(provenance, Mapping):
        return []
    return [str(key) for key, mark in provenance.items() if mark == PROVENANCE_INHERITED]


def run_config_line(settings: Mapping[str, Any], alias: str = "") -> str:
    """Render a task's effective configuration as one line.

    Example (``/sh`` run from a task)::

        sh model=gpt-5 tools=bash budget=$1.00 timeout=3600s
        inherited=model,chat_id,max_budget pinned=use_web_tools(True->False)

    A channel's line starts ``slack (channel)``.

    The keys read besides ``model``, ``work_dir`` and ``max_budget``:
    ``sea``, the SEA's name (its file stem), ``""`` for a plain sub-agent;
    ``channel``, ``True`` for a channel (a SEA deriving from ``ChannelSea``;
    shown as ``(channel)``); ``tool_profile``, the effective profile, ``""``
    for the full toolset; ``tool_profile_inferred``, ``True`` when nobody
    named the profile and the run got ``review`` because it is a reviewer
    sub-agent (``tools=review(inferred)``); ``timeout``, the caller's wait
    in seconds, or ``None``; ``inherited``, the setting keys filled from the
    calling agent; ``pinned``, ``{key: [before, pinned]}`` for every
    inherited or default value the SEA's ``settings()`` replaced.  The
    payload's ``defaulted`` list (the keys the daemon filled from its own
    defaults, :func:`defaulted_keys`) is persisted but not rendered.

    Args:
        settings: A ``task_settings`` payload; missing keys, and an
            ``inherited`` or ``pinned`` record of another shape (a
            payload of another version), render as unknown / none.
        alias: The registered command name of a SEA the call reached
            by path, appended as ``(also agent="name")`` so the caller
            learns the shorter spelling; empty for none.

    Returns:
        The line, without a trailing newline.
    """
    sea = str(settings.get("sea") or "") or "sub-agent"
    if settings.get("channel"):
        sea += " (channel)"
    model = str(settings.get("model") or "") or "default"
    tools = str(settings.get("tool_profile") or "") or "full"
    if settings.get("tool_profile_inferred"):
        tools += "(inferred)"
    budget = settings.get("max_budget")
    budget_text = f"${budget:.2f}" if isinstance(budget, int | float) else "none"
    timeout = settings.get("timeout")
    timeout_text = f"{timeout:g}s" if isinstance(timeout, int | float) else "none"
    inherited = settings.get("inherited")
    if isinstance(inherited, str) or not isinstance(inherited, Iterable):
        inherited = None
    inherited_text = ",".join(str(k) for k in inherited) if inherited else "none"
    line = (
        f"{sea} model={model} tools={tools} budget={budget_text} "
        f"timeout={timeout_text} inherited={inherited_text} "
        f"pinned={_changes_text(settings.get('pinned')) or 'none'}"
    )
    return f'{line} (also agent="{alias}")' if alias else line


def _changes_text(changes: Any) -> str:
    """Render a ``{key: [before, after]}`` record as ``key(before->after),...``, ``""`` if empty.

    An entry that is not a two-item list is left out.
    """
    if not isinstance(changes, Mapping) or not changes:
        return ""
    return ",".join(
        f"{key}({_short(change[0])}->{_short(change[1])})"
        for key, change in changes.items()
        if isinstance(change, list | tuple) and len(change) == 2
    )


def _short(value: Any) -> str:
    """Return *value* for the ``pinned`` list: ``""`` as ``empty``, long text cut."""
    text = "empty" if value == "" else str(value)
    return text if len(text) <= 40 else text[:37] + "..."
