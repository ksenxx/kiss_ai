# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Projects: named groups of chats whose settings override the product's.

A project is a row of the ``projects`` table of ``history.db`` and a chat
is in at most one (``chat_summaries.project_id``); the rows are read and
written by ``persistence``.  This module holds what a project's settings
mean:

* ``settings`` keeps only what differs from the settings of the product
  (``config.json`` and the key store), so a key the project does not
  name follows the product's setting, also when that changes later
  (:func:`settings_overrides`);
* a task of a chat in a project runs with those overrides on top of the
  configuration (:func:`config_with`) and reads the project's API keys,
  switches and refusal fallback model instead of the daemon's
  (:func:`overlay_fields`, the values of ``kiss.core.config.run_overlay``);
* a task whose command names no folder or no model takes its project's
  default one before the product's (:func:`run_settings`).

The settings apply to tasks that run on this machine.  A project is its
creator's (``projects.user``, ``""`` for the owner of the machine), and
so are its API keys: a task of somebody the project was shared with
takes its folder, model and switches, never its keys
(:func:`run_settings`).
"""

from __future__ import annotations

import math
import re
from typing import Any

from kiss.agents.sorcar import persistence
from kiss.core import user_context
from kiss.core.secret_redaction import add_secrets
from kiss.core.user_config import API_KEY_ENV_VARS, DEFAULTS

NAME_MAX = 200
"""Characters kept of a project's name."""

DESCRIPTION_MAX = 2000
"""Characters kept of a project's description."""

HISTORY_PROJECT_PAGE = 200
"""Rows in a ``history`` page of one project (``getHistory`` with ``project``).

Larger than a page of the whole history: unfolding a project lists all
its chats, and most projects fit in one page.
"""

CONFIG_KEYS: tuple[str, ...] = (
    "default_work_dir",
    "default_model",
    "refusal_fallback_model",
    "max_budget",
    "use_web_browser",
    "use_memory",
    "compaction",
    "summaries",
    "chrome_bridge",
    "claude_code_use_subscription",
    "codex_use_subscription",
)
"""The settings a project can override, by their ``config.json`` key (see :data:`_PRODUCT_KEYS`)."""

_PRODUCT_KEYS = {"default_work_dir": "work_dir"}
"""The ``config.json`` key of a project setting that goes by another name.

A project's default folder is compared with, typed like and overlaid on
the product's default working directory.
"""

_OVERLAY_FIELDS = {
    "compaction": "tool_output_compaction",
    "summaries": "summaries",
    "claude_code_use_subscription": "claude_code_use_subscription",
    "codex_use_subscription": "codex_use_subscription",
    "refusal_fallback_model": "refusal_fallback_model",
}
"""The ``kiss.core.config.Config`` field a run reads each of these settings from."""

_OWNER_SWITCHES = ("chrome_bridge", "claude_code_use_subscription", "codex_use_subscription")
"""The switches that put something of the machine owner's to use: their Chrome, their plans."""

SOUND_KEYS: tuple[str, ...] = ("send_sound", "finish_sound", "victory_sound")
"""A project's say on the chat sounds: preferences of the page, stored as the page sends them.

``send_sound`` and ``finish_sound`` are the boxes of the page's "Message
sent" and "Chat finished".  ``victory_sound`` is the one box there was
for both: a page reads it for the sound a project does not name
(``media/main.js`` ``projectSound``), and a save that changes one of the
two stores both in its place (``persistence._project_with_changes``).
"""

SOUND_CHOICE_KEYS: tuple[str, ...] = ("send_sound_choice", "finish_sound_choice")
"""The clip a project's chats play for each chat sound: its id in ``media/kissSounds.js``."""

SOUND_VOLUME_KEY = "sound_volume"
"""How loud a project's chats play their sounds: a whole number of percent, 0 to 100."""

NOTIFY_KEYS: tuple[str, ...] = ("notify_finished", "notify_question", "notify_desktop")
"""A project's say on the notices of its chats: preferences of the page, like the sounds.

The page's "Notify when a chat finishes", "Notify when a chat asks a
question" and "Also notify on the desktop" (``media/main.js``
``chatNoticeChoice``).
"""

_CLIP_ID = re.compile(r"[a-z0-9-]{1,32}")
"""What the id of a clip looks like; which clips there are is the page's to know."""


def product_key(key: str) -> str:
    """Return the ``config.json`` key that project setting *key* overrides.

    Args:
        key: A key of :data:`CONFIG_KEYS`.

    Returns:
        *key* itself, but ``work_dir`` for ``default_work_dir``.
    """
    return _PRODUCT_KEYS.get(key, key)


def _typed(key: str, value: object) -> object | None:
    """Return *value* when it has the type config key *key* holds, else ``None``.

    Stricter than ``sanitize_config``, which turns junk into the
    default: a project stores a value only when the user gave one.

    Args:
        key: A key of :data:`CONFIG_KEYS`.
        value: The value a client sent for it.

    Returns:
        A bool for a switch, a finite float for a number, a stripped
        string for a text; ``None`` for anything else.
    """
    default = DEFAULTS[product_key(key)]
    if isinstance(default, bool):
        return value if isinstance(value, bool) else None
    if isinstance(default, int | float):
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        try:
            number = float(value)
        except OverflowError:
            return None
        return number if math.isfinite(number) else None
    return value.strip() if isinstance(value, str) else None


def _page_preferences(raw: dict[str, Any]) -> dict[str, Any]:
    """Return what the settings form *raw* says on the sounds and notices of a project's chats.

    These are preferences of the page: no run reads them, and the page
    sends one only where the project differs from the browser it is
    saved in (``media/projects.js`` ``collectSettings``).

    Args:
        raw: The ``settings`` object a client sent, or a project stores.

    Returns:
        Each key of :data:`SOUND_KEYS` and :data:`NOTIFY_KEYS` that
        holds a bool, each of :data:`SOUND_CHOICE_KEYS` that holds the
        id of a clip, and :data:`SOUND_VOLUME_KEY` when it holds a
        whole number from 0 to 100, as sent; anything else is left out.
    """
    kept: dict[str, Any] = {}
    for key in SOUND_KEYS + NOTIFY_KEYS:
        if isinstance(raw.get(key), bool):
            kept[key] = raw[key]
    for key in SOUND_CHOICE_KEYS:
        clip = raw.get(key)
        if isinstance(clip, str) and _CLIP_ID.fullmatch(clip):
            kept[key] = clip
    volume = raw.get(SOUND_VOLUME_KEY)
    if isinstance(volume, int) and not isinstance(volume, bool) and 0 <= volume <= 100:
        kept[SOUND_VOLUME_KEY] = volume
    return kept


def settings_overrides(
    raw: object, config: dict[str, Any], api_keys: dict[str, str],
) -> dict[str, Any]:
    """Reduce a project's settings form to what differs from the product's settings.

    The page sends what the project overrides already and what the user
    set in its panel; a setting the user left alone is absent
    (``media/projects.js`` ``collectSettings``).  A config key or an API key
    whose value equals the product's is dropped (the two read alike, by
    :func:`_typed`: a model the settings file names between spaces is
    that model), and so is an empty text, an unknown key and a value of
    the wrong type; what is left is what the project overrides.

    Args:
        raw: The ``settings`` object a client sent.
        config: The configuration (``load_config()``).
        api_keys: The key store's values (``get_current_api_keys()``).

    Returns:
        The settings to store: a subset of :data:`CONFIG_KEYS`, what
        the form says on the sounds and notices of the project's chats
        (:func:`_page_preferences`, each kept as sent) and ``api_keys``
        (name to value) when the project has keys of its own.
    """
    if not isinstance(raw, dict):
        return {}
    kept: dict[str, Any] = {}
    for key in CONFIG_KEYS:
        value = _typed(key, raw.get(key))
        product = _typed(key, config.get(product_key(key)))
        if value is not None and value != "" and value != product:
            kept[key] = value
    kept.update(_page_preferences(raw))
    sent_keys = raw.get("api_keys")
    own_keys = {
        name: value.strip()
        for name, value in (sent_keys.items() if isinstance(sent_keys, dict) else ())
        if name in API_KEY_ENV_VARS
        and isinstance(value, str)
        and value.strip() not in ("", api_keys.get(name, ""))
    }
    if own_keys:
        kept["api_keys"] = own_keys
    return kept


def run_project(chat_id: str, named: object = None) -> dict[str, Any] | None:
    """Return the project a run is in.

    The project is the one the run's command names (its ``projectId``:
    the run puts its chat there when it starts, see
    ``TaskRunner._enter_project``), else the one its chat is in.

    Args:
        chat_id: The run's chat (one not stored yet is in no project).
        named: The command's ``projectId`` while the run has not put its
            chat there yet: a project's id, ``""`` for none; anything
            else, or a project that is gone, leaves the chat where it is.

    Returns:
        The project as stored, ``None`` for a run in no project.
    """
    project = persistence._get_project(named) if isinstance(named, str) and named else None
    if project is None and named != "":
        project = persistence._get_project(persistence._chat_project(chat_id))
    return project


def stored_settings(project: dict[str, Any] | None) -> dict[str, Any]:
    """Return what *project* overrides.

    Args:
        project: A project as stored (:func:`run_project`), or ``None``.

    Returns:
        The project's stored settings, ``{}`` for no project.  Typed
        again on the way out (the stored JSON may have been edited by
        hand): a value of the wrong type is left out.
    """
    return settings_overrides(project["settings"], {}, {}) if project else {}


def run_settings(chat_id: str, named: object = None) -> dict[str, Any]:
    """Return what the project of a run overrides, for whoever the calling code runs for.

    That is the guest of the calling context
    (:func:`kiss.core.user_context.current`), else the owner of the
    machine.  The project's API keys are its creator's: a task of
    anybody else runs without them.  The switches that put the owner's
    Chrome or plans to use (:data:`_OWNER_SWITCHES`) count in the
    owner's task in a project of the owner's, and nowhere else.

    Args:
        chat_id: The run's chat.
        named: The command's ``projectId``, as for :func:`run_project`.

    Returns:
        :func:`stored_settings` of the run's project
        (:func:`run_project`) minus what is not the runner's to use:
        ``{}`` for a run in no project, one deleted since it was read
        included.
    """
    project = run_project(chat_id, named)
    if project is None:
        return {}
    # A project deleted since it was read has no creator, which is not the
    # creator "" (the owner of the machine): the run is in no project.
    creator = persistence._project_owners([project["id"]]).get(project["id"])
    if creator is None:
        return {}
    settings = stored_settings(project)
    guest = user_context.current()
    own = creator == (guest.user if guest is not None else "")
    if not own:
        settings.pop("api_keys", None)
    if not own or guest is not None:
        for switch in _OWNER_SWITCHES:
            settings.pop(switch, None)
    return settings


def config_with(config: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    """Return *config* with the config keys project *settings* override.

    A chat of the project runs in ``["work_dir"]`` of the result, and on
    its ``["default_model"]`` unless the chat picked a model of its own.

    Args:
        config: The configuration (``load_config()``).
        settings: A project's stored settings.

    Returns:
        A new dict; *config* is not modified.
    """
    return config | {product_key(key): settings[key] for key in CONFIG_KEYS if key in settings}


def _api_keys(settings: dict[str, Any]) -> dict[str, str]:
    """Return the API keys project *settings* hold (name to value)."""
    keys = settings.get("api_keys")
    return {
        name: value
        for name, value in (keys.items() if isinstance(keys, dict) else ())
        if name in API_KEY_ENV_VARS and isinstance(value, str) and value
    }


def overlay_fields(settings: dict[str, Any]) -> dict[str, Any]:
    """Return the ``Config`` fields a run of a project reads with the project's values.

    Args:
        settings: A project's stored settings.

    Returns:
        The project's API keys under the name of their variable, and the
        settings of :data:`_OVERLAY_FIELDS` it overrides: a switch, or
        the name of its refusal fallback model.
    """
    fields: dict[str, Any] = dict(_api_keys(settings))
    for key, field in _OVERLAY_FIELDS.items():
        value = _typed(key, settings.get(key))
        if value not in (None, ""):
            fields[field] = value
    return fields


def register_keys(settings: dict[str, Any], own: bool = True) -> None:
    """Have the API keys of project *settings* replaced in tool output from now on.

    They are stored in ``history.db``, which a task can query, and are
    in the environment of the commands of the project's tasks; the
    redaction of tool output otherwise knows the key store's values only.

    Args:
        settings: A project's settings, stored or about to be.
        own: Whether the project is of whoever the calling code runs for
            (the one who saves it): the live output of their commands, and
            of nobody else's, waits at an end that may begin one of its keys
            (:func:`kiss.core.secret_redaction.add_secrets`).
    """
    add_secrets(_api_keys(settings), own)


def register_secrets() -> None:
    """Have the API keys of every stored project replaced in tool output (:func:`register_keys`).

    The keys of the projects that whoever the calling code runs for created
    are that caller's own, by the rule of :func:`run_settings`.  Those of
    everybody else's projects are replaced where they stand whole, and no
    live output of the caller's waits for them.
    """
    stored = persistence._list_projects()
    creators = persistence._project_owners([project["id"] for project in stored])
    guest = user_context.current()
    caller = guest.user if guest is not None else ""
    for project in stored:
        register_keys(project["settings"], creators.get(project["id"]) == caller)
