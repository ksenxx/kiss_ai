# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Sorcar agent with both coding tools and browser automation."""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import functools
import html
import logging
import math
import mimetypes
import os
import re
import shlex
import shutil
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Generator, Iterable
from contextlib import closing
from pathlib import Path
from typing import Any, NamedTuple, cast

from kiss.agents.seas.base.base_sea import APP_TOOL_NAMES
from kiss.agents.sorcar import projects
from kiss.agents.sorcar.agent_dispatch import (
    MODEL_SWITCH_LOCK,
    kill_jobs_of,
    live_agent_jobs,
    make_agent_job_tool,
    make_run_agent_tool,
    make_run_parallel_tool,
    settle_lost_jobs,
    task_model_pinned,
    unread_results_note,
)
from kiss.agents.sorcar.commit_message import fallback_commit_message
from kiss.agents.sorcar.container_jobs import ContainerJobs
from kiss.agents.sorcar.decide_tool import decisions_tool_available, make_decide_tool
from kiss.agents.sorcar.docker_manager import DockerManager
from kiss.agents.sorcar.fanout_guard import is_implementation_task
from kiss.agents.sorcar.git_worktree import (
    _PRECOMMIT_FIX_LINES,
    _WORKTREE_SLUG_PREFIX,
    _WORKTREE_SUBDIR,
    GitDirUnwritableError,
    GitWorktree,
    GitWorktreeOps,
    MergeConflictResolver,
    MergeResult,
    _manual_merge_cmd,
    _merge_fix_steps,
    _path_inside,
    _reclaim_process_lock,
    _repo_key,
    _WorktreeCleanupOutcome,
    inside_kiss_worktree,
    repo_lock,
)
from kiss.agents.sorcar.persistence import _load_default_model, _record_model_charge
from kiss.agents.sorcar.project_interpreter import project_interpreter
from kiss.agents.sorcar.relentless_agent import (
    _OFFSET_PUBLISH_LOCK,
    RelentlessAgent,
    _ledger_totals_and_banked,
    _session_usage,
    _UsageLedger,
    publish_usage_offsets,
    resolve_work_dir,
)
from kiss.agents.sorcar.sea_commands import model_seas
from kiss.agents.sorcar.sea_settings import (
    SeaError,
    alias_free_profile,
)
from kiss.agents.sorcar.skills import make_skill_tool
from kiss.agents.sorcar.step_summaries import StepSummaries, small_model_for
from kiss.agents.sorcar.task_classifier import (
    TaskClassification,
    classification_enabled,
    classify_task,
)
from kiss.agents.sorcar.useful_tools import (
    SUBAGENT_DIR_ENV,
    BackgroundJob,
    UsefulTools,
    _absolutize,
    _is_scratch_path,
    wait_instead_of_sleep,
)
from kiss.agents.sorcar.web_use_tool import _OWNERS_TOOLS, WebUseTool
from kiss.core import guard_proxy, guest, user_context
from kiss.core.base import SYSTEM_PROMPT, SYSTEM_PROMPT_LITE
from kiss.core.config import DEFAULT_CONFIG
from kiss.core.kiss_agent import KISSAgent
from kiss.core.kiss_error import BudgetExceededError, KISSError
from kiss.core.kiss_tmp import CONTAINER_TMP_DIR, SUBAGENT_DIR_PREFIX, kiss_tmp_dir
from kiss.core.llm_reply import LLMReply
from kiss.core.locked import locked, locked_call
from kiss.core.memoryfield.tools import MemoryTools
from kiss.core.models.model import Attachment, framework_flags_over, plain_io
from kiss.core.models.model_info import (
    OPENAI_COMPATIBLE_PROVIDERS,
    _match_openai_compatible_provider,
    _native_provider,
    _read_my_models,
    _strip_provider_prefix,
    bedrock_openai_name,
    custom_model_config,
    get_default_model,
)
from kiss.core.models.model_info import model as _model_factory
from kiss.core.printer import Printer
from kiss.core.processes import kill_env_marked, run_capped
from kiss.core.tool_interrupt import call_without_injection
from kiss.core.tool_verdict import Verdict
from kiss.core.utils import finish, rmtree_force, substitute_prompt_args

logger = logging.getLogger(__name__)


BROWSER_TOOL_NAMES: frozenset[str] = frozenset({
    "go_to_url", "click", "type_text", "press_key", "scroll", "screenshot",
    "get_page_content", "evaluate_script", "list_console_messages",
    "list_network_requests", "wait_for", "attach_to_chrome", "use_my_chrome",
    "open_in_user_browser", "show_browser", "close_browser",
})
"""Names of the tools :meth:`WebUseTool.get_tools` returns."""

MEMORY_TOOL_NAMES: frozenset[str] = frozenset({
    "memory_search", "memory_pull", "memory_read", "memory_write", "memory_list",
    "memory_delete", "memory_refresh",
})
"""Names of the tools :meth:`MemoryTools.tools` returns."""

MCP_AUTH_TOOL_NAMES: frozenset[str] = frozenset({
    "connect_mcp_server", "finish_mcp_server_connect",
})
"""Names of the MCP sign-in tools; a profile naming them also gets the
tools of every configured MCP server."""

TOOL_GROUPS: dict[str, frozenset[str]] = {
    # Run commands and read files (and their output).
    "shell": frozenset({"Bash", "bash_job", "Read", "run_commands_parallel"}),
    # Change files — in a git worktree the agent creates and merges itself,
    # with named snapshots of it to roll back to.
    "edit": frozenset({
        "Edit", "Write", "create_worktree", "commit_and_merge", "checkpoint", "rollback",
    }),
    # Drive the Chromium browser.
    "browser": BROWSER_TOOL_NAMES,
    # Persistent memory pages.
    "memory": MEMORY_TOOL_NAMES,
    # Sub-agents: channel/cron/SEA dispatch and the parallel fan-out.
    "agents": frozenset({"run_agent", "agent_job", "run_parallel", "number_of_cores"}),
    # MCP servers: their tools plus the OAuth sign-in pair.
    "mcp": MCP_AUTH_TOOL_NAMES,
    # The apps the user is signed in to: their tools, found and run on demand.
    "apps": APP_TOOL_NAMES,
    # Project and user skills.
    "skills": frozenset({"skill"}),
    # Talk with the user.
    "user": frozenset({"ask_user_question", "talk"}),
    # Typed classification through the decisions model.
    "decide": frozenset({"decide"}),
    # Steer the run itself.
    "control": frozenset({"summary", "set_model"}),
}
"""One tool profile per group of built-in tools.

Groups are the building blocks of composite profiles: a profile name
may join any number of :data:`TOOL_PROFILES` keys with ``+``
(``"shell+edit+browser"``), and :func:`resolve_tool_profile` returns the
union of their tool sets.  The ``mcp`` and ``skills`` groups gate tools
that exist only when servers or skills are configured; the two tools of
the ``apps`` group exist in the runs the daemon starts (it hands a run
their builder, ``run(app_tools=...)``), and look at the apps when called.
"""

TOOL_PROFILES: dict[str, frozenset[str] | None] = {
    # ``None``: every tool the agent can build (today's default).
    "full": None,
    # Reduced reviewer set: it can inspect the tree, run commands (Bash
    # is unrestricted, so this is not a sandbox), browse the web to
    # check facts and documentation, recall memory and speak to the
    # user, but has no file editing, memory writing, agent dispatch or
    # fan-out tools.
    "review": frozenset({
        *TOOL_GROUPS["shell"], *TOOL_GROUPS["browser"], "memory_search",
        "memory_pull", "memory_read", "memory_list", "decide", "summary", "talk",
    }),
    **TOOL_GROUPS,
    # Shell runner that also talks with the user: ``shell`` plus asking
    # and speaking, decide, summary and switching its own model (no file
    # editing, browser, memory, agent dispatch or fan-out).
    "assistant": (
        TOOL_GROUPS["shell"] | TOOL_GROUPS["user"] | TOOL_GROUPS["decide"]
        | TOOL_GROUPS["control"]
    ),
    # Single command runner (the bundled ``/sh`` agent): Bash and nothing else.
    "bash": frozenset({"Bash"}),
    # No built-in tool at all: ``finish`` plus whatever the agent
    # SEA's ``tools()`` supplies (the bundled ``/ask`` agent).
    "none": frozenset(),
}
"""Tool profiles an agent can run with (``finish`` is always added).

Every tool schema is re-sent on every model step, so a reviewer that
carries the editing, channel, cron and fan-out tools pays for ~20
schemas it never calls.  The fan-out engine gives reviewer-marked
children the ``review`` profile; a parent may name a profile explicitly
through ``run_parallel(..., tool_profile=...)``, and a top-level run
through ``run(tool_profile=...)`` (the ``tool_profile`` parameter of
:func:`kiss.server.sorcar.run` / the ``run_agent`` tool, or an agent
script's ``tool_profile`` setting).

A profile name is either one key or several keys joined with ``+``
(``"shell+edit+memory"``); see :func:`resolve_tool_profile`.
"""

PROFILE_SEPARATOR = "+"
"""Joins the parts of a composite tool profile name."""


def canonical_tool_profile(name: str) -> str:
    """Return *name* with every part a :data:`TOOL_PROFILES` key, or raise.

    Args:
        name: A profile name: one key or alias, or several joined with
            ``+``.  Whitespace around a part is ignored; the empty name
            (no profile chosen) is returned unchanged.

    Returns:
        The parts, aliases replaced by their key
        (:data:`~kiss.agents.sorcar.sea_settings.PROFILE_ALIASES`),
        joined with ``+``.

    Raises:
        ValueError: If a part is neither a key nor an alias.  The message
            lists the keys and, when one is spelled closely enough, asks
            whether that was meant.
    """
    canonical = alias_free_profile(name)
    parts = canonical.split(PROFILE_SEPARATOR) if canonical else []
    unknown = [part for part in parts if part not in TOOL_PROFILES]
    if unknown:
        close = difflib.get_close_matches(unknown[0], list(TOOL_PROFILES), n=1, cutoff=0.7)
        hint = f" Did you mean {close[0]!r}?" if close else ""
        raise ValueError(
            f"tool_profile must be one of {', '.join(TOOL_PROFILES)} "
            f"(several joined with '+'), got {name!r}.{hint}"
        )
    return canonical


def endpoint_is_own(
    own_config: dict[str, Any] | None, model_config: dict[str, Any] | None,
) -> bool:
    """Return whether a run given *model_config* has its model's own endpoint.

    A settings-panel custom model runs against the endpoint of its
    ``MY_MODELS.json`` entry.  A run of that model sent elsewhere (its
    configuration names a gateway) has the run's endpoint instead, which
    ``set_model`` carries over to the next model, while a model's own
    goes to no other.  Whoever reads the registry for a run's
    configuration says which it is from that one read: the task runner,
    else :func:`launch_model_config`.

    Args:
        own_config: The model's registry configuration
            (:func:`~kiss.core.models.model_info.custom_model_config`);
            ``None`` when it has no endpoint of its own.
        model_config: The configuration the run is given.

    Returns:
        ``True`` when the model has an endpoint of its own and the run
        names no other.
    """
    return own_config is not None and (model_config or {}).get("base_url") in (
        None, own_config["base_url"],
    )


def launch_model_config(
    model_name: str, model_config: dict[str, Any] | None, stated: bool | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Return the configuration a run of *model_name* given *model_config* has, and whose endpoint.

    One read of the registry gives the run its model's own endpoint
    unless it names another (the task runner's rule) and says whose it
    has.  A run the task runner did not configure is configured here,
    once, ahead of its classifier, which is then asked where the run is
    and during whose round trip the settings panel may delete the
    model's entry or add one: by a driver that classifies itself
    (``ChatSorcarAgent.run``, ``headless.run_sea``), else by
    :meth:`SorcarAgent.run` at its entry.

    Args:
        model_name: The run's resolved model name.
        model_config: The configuration the run is given, or ``None``.
        stated: What the agent whose configuration *model_config* is
            recorded about its endpoint (an in-process child's parent),
            from the earlier read that configured it; ``None``: nobody
            said.  It stands where the run gets *model_config* as it
            is, as the task runner takes a dispatching caller's word.

    Returns:
        ``(model configuration, whether its endpoint is the model's own)``;
        the second is the run's ``_launch_owns_endpoint``.
    """
    own_config = custom_model_config(model_name)
    config = own_config if model_config is None else framework_flags_over(model_config, own_config)
    if stated is not None and model_config is not None and config is model_config:
        return config, stated
    return config, endpoint_is_own(own_config, config)


def classification_chooses_prompt(
    allowed: frozenset[str] | None, append_basic_tools: bool, base_system_prompt: str,
) -> bool:
    """Return whether a run's task classification can affect its system prompt.

    A run that cannot edit files — no built-in toolset (*append_basic_tools*
    off: a script-only SEA such as a channel agent) or a profile without
    the edit tools (``review``, ``shell``, ...) — has no use for the
    coding, testing and research rules of SYSTEM.md: it runs on the
    reduced SYSTEM_LITE.md prompt whatever the task, so classifying the
    task would only cost a model call (a small channel child could pay
    most of its budget for a prompt it has no use for).  A run with the
    caller's own base prompt runs on that one whatever the task.  Every
    run that does classify shares this gate so none pays for a verdict it
    would ignore.

    Args:
        allowed: The run's tool names as :func:`resolve_tool_profile`
            returns them (``None`` for every tool).
        append_basic_tools: Whether the run offers the built-in toolset.
        base_system_prompt: The caller's replacement for both prompts;
            blank for none.

    Returns:
        ``True`` when the verdict chooses between SYSTEM.md and
        SYSTEM_LITE.md, ``False`` when the run's prompt is fixed anyway.
    """
    return not base_system_prompt.strip() and append_basic_tools and (
        allowed is None or bool(allowed & TOOL_GROUPS["edit"])
    )


def resolve_tool_profile(name: str) -> frozenset[str] | None:
    """Return the tool names a (possibly composite) profile *name* allows.

    *name* is one :data:`TOOL_PROFILES` key (or an alias of one) or
    several joined with ``+``; the result is the union of
    their tool sets.  ``None`` means every tool the agent can build: the
    ``full`` profile, alone or as a part of a composite, and the empty
    name (no profile chosen).

    Args:
        name: The profile name, e.g. ``"review"`` or ``"shell+edit+browser"``.

    Returns:
        The allowed tool names, or ``None`` for everything.

    Raises:
        ValueError: If a part is not a :data:`TOOL_PROFILES` key or alias
            (see :func:`canonical_tool_profile`).
    """
    canonical = canonical_tool_profile(name)
    parts = canonical.split(PROFILE_SEPARATOR) if canonical else []
    allowed: frozenset[str] = frozenset()
    for part in parts:
        tools = TOOL_PROFILES[part]
        if tools is None:
            return None
        allowed |= tools
    return None if not parts else allowed


RESTRICTED_PROFILE_NOTE = """

# Restricted tool profile: {profile}
This sub-agent has only these tools plus finish: {tools}. Rules above that
require any tool not listed here (e.g. Write/Edit files, PROGRESS.md,
browser research, memory writes, run_parallel, run_agent) do not apply: do
not attempt them. Report everything in finish(summary_in_html=...).
"""

WEB_TOOLS_OFF_NOTE = """

# Web tools are off
The user disabled web tools in the settings: there is no browser tool
(go_to_url, click, type_text, screenshot, get_page_content, show_browser).
The Web Research rules above do not apply: do not attempt Internet research
through them or through curl/wget substitutes; answer from local files and
your own knowledge, and say so when a fact could be outdated.
"""

MEMORY_DIR_NOT_USED = "{refusal}: the memory of this task is {root}."
"""What a run tells its tab when the ``memory_dir`` of the settings is passed over."""

MEMORY_DIR_NOTE = """

# The memory folder of the settings is not used
{why} Say so in your final answer.
"""

GUEST_NOTE = """

# Guest of this machine
You work for {user}, a guest of this machine, not its owner.
- Your shell commands run in a sandbox. They can write the work dir, the
  scratch dir and the guest's home folder {home} (it is `~` and `$HOME`),
  read the installed programs, and reach the Internet only through an
  HTTP(S) proxy. Read, Write and Edit take the same folders. Nothing else of
  the machine can be read or written: a "Permission denied" or a refusal
  there is final, do not look for a way around it.
- Not available to a guest: Docker, runs on other machines (`machine=`),
  scheduled jobs (cron), agents (SEAs) given as a file path or found in
  the work folder, a browser the user can see (the browser tools drive a
  headless browser of the guest's own), and the git worktree and
  checkpoint tools (there is no `create_worktree`, `commit_and_merge`,
  `checkpoint` or `rollback`: edit the files in place and use git
  yourself).
"""
"""What the system prompt of a guest's agent adds (:func:`_guest_system_prompt`)."""

_NOT_A_GUESTS = ("/MODEL_INFO.json", "/history.db", *_OWNERS_TOOLS)
"""What a guest's system prompt does not name: the machine home's files, the owner's tools."""

_REMARK = re.compile(r"\s?\((?:[^()]|\([^()]*\))*\)")
"""A remark in parentheses, which may hold parentheses itself, with the white space before it."""


def _remark_for_guest(remark: re.Match[str]) -> str:
    """Return *remark* as written, ``''`` when it names what is not a guest's."""
    return "" if any(name in remark.group() for name in _NOT_A_GUESTS) else remark.group()


def _for_guest(text: str) -> str:
    """Return *text* of a system prompt as a guest's agent may be told it.

    Without what names a file of the machine's home (the model catalog,
    the database of every user's tasks: a guest's tools open neither)
    or a browser tool only the owner has (``attach_to_chrome``,
    ``use_my_chrome``, ``show_browser``: a guest's tool list has none):
    a remark in parentheses that names one is left out of its sentence,
    every other line that names one is left out whole.
    """
    text = _REMARK.sub(_remark_for_guest, text)
    return "".join(
        line for line in text.splitlines(keepends=True)
        if not any(name in line for name in _NOT_A_GUESTS)
    )


def _guest_system_prompt(system_prompt: str, ctx: user_context.UserContext) -> str:
    """Return *system_prompt* as the agent of the guest of *ctx* gets it.

    What a guest's agent may be told of it (:func:`_for_guest`), with
    :data:`GUEST_NOTE`, which names the guest and the guest's home.
    """
    return _for_guest(system_prompt) + GUEST_NOTE.format(user=ctx.user, home=ctx.home)


def summary(description: str, rounds_left: int = -1) -> str:
    """Every 10 steps: summarize your steps since the last `summary` call.

    Args:
        description: Natural language summary in 5-10 sentences of
            what the agent did since the last call to `summary`, written
            in Markdown format (use bullet lists for the steps, and
            ``**bold**`` / backtick code spans).
        rounds_left: Planned rounds or review cycles still unfinished,
            including any in progress. Count parallel reviews and their
            fixes as one cycle. Give /eta your current plan, not the
            round limit: 0 for none, -1 if unknown.

    Returns:
        A short confirmation string.
    """
    del description, rounds_left
    return ""


def _summary_rules_section() -> str:
    """Return the section of ``SYSTEM.md`` on the ``summary`` tool, heading to next heading."""
    start = SYSTEM_PROMPT.index("## Periodic Activity Summaries")
    return SYSTEM_PROMPT[start : SYSTEM_PROMPT.index("\n## ", start) + 1]


SUMMARY_RULES = _summary_rules_section()
"""The every-10-steps ``summary`` rule as ``SYSTEM.md`` states it."""

# A Markdown bullet at the left margin, with the indented lines that
# continue it, that names both the tool-result footer and the tool.
_SUMMARY_REMINDER = re.compile(
    r"^- (?=(?:.*\n  )*.*`Steps:`)(?=(?:.*\n  )*.*`summary)(?:.*\n  )*.*\n?",
    re.MULTILINE,
)


def without_summary_rules(prompt: str) -> str:
    """Return system prompt *prompt* without the rules that ask for ``summary`` calls.

    A run with the settings panel's "Show/hide summaries" off has no
    ``summary`` tool, so its prompt must not ask for one.  Two things
    are removed: the ``SYSTEM.md`` section (:data:`SUMMARY_RULES`) and
    every bullet that names both the `` `Steps:` `` footer and the
    `` `summary` `` tool, which is how the SEAs that restate the rule in
    their own prompt word it (``bestrouter`` and the routers derived
    from it, ``merge``, ``git_extract_knowledge``).

    Args:
        prompt: The run's system prompt, the SEA's additions included.

    Returns:
        *prompt* without those rules; unchanged when it has none.
    """
    return _SUMMARY_REMINDER.sub("", prompt.replace(SUMMARY_RULES, ""))


def _without_summary_tool(tools: list) -> list:
    """Return *tools* without a tool named ``summary``, whoever put one there."""
    return [tool for tool in tools if tool.__name__ != "summary"]


def _memory_root_for_run(
    append_basic_tools: bool,
    docker_image: str | None,
    caller_system_instruction: bool = False,
    use_memory_override: bool | None = None,
    profile_has_memory: bool = True,
) -> Path | None:
    """The memory directory this run should use, or None for no memory.

    Memory rides with the built-in toolset, so four gates precede the
    user's ``use_memory`` setting (see :func:`_memory_settings`):

    * ``append_basic_tools=False`` strips the run down to ``finish`` plus
      the caller's tools — promising ``memory_*`` tools in the prompt
      would be a lie.
    * A tool profile without any memory tool (``shell``, ``assistant``,
      ...) would drop them from the toolset anyway; building them,
      running the recall search and appending ``MEMORY_PROTOCOL`` (which
      names them) would cost every step for tools the model cannot call.
    * Docker runs replace Bash/Read/Edit/Write with container-backed
      tools; the memory tools execute in the host process on host paths,
      so registering them would hand a containerized task read/write
      access to host memory outside the ``docker_image`` boundary.
    * A caller-supplied ``model_config["system_instruction"]`` replaces
      the whole composed prompt (``KISSAgent.run`` only ``setdefault``-s
      it), so ``MEMORY_PROTOCOL`` would never reach the model; the tools
      must not be registered without the protocol that governs them.

    The gates are hard invariants — an explicit *use_memory_override*
    never bypasses them.  Past the gates, a boolean override is the
    caller's per-run choice and wins over both the ``KISS_USE_MEMORY``
    environment variable and the stored ``use_memory`` setting; ``None``
    (the default) keeps the :func:`_memory_settings` resolution.

    Args:
        append_basic_tools: Whether the run builds the built-in toolset.
        docker_image: The run's Docker image, if any.
        caller_system_instruction: Whether the caller's ``model_config``
            carries its own ``system_instruction``.
        use_memory_override: Per-run memory toggle — ``True`` enables
            (subject to the gates above), ``False`` disables, ``None``
            falls back to the environment/config default.
        profile_has_memory: Whether the run's tool profile keeps at
            least one memory tool (the full toolset does).

    Returns:
        The memory root when every gate and the effective toggle allow
        it, else None.
    """
    if (
        not append_basic_tools
        or not profile_has_memory
        or docker_image
        or caller_system_instruction
    ):
        return None
    enabled, root = _memory_settings()
    if use_memory_override is not None:
        enabled = use_memory_override
    return root if enabled else None


def _memory_settings() -> tuple[bool, Path]:
    """Return whether persistent agent memory is enabled and where it lives.

    The toggle is the ``use_memory`` key of ``$KISS_HOME/config.json`` (see
    :data:`kiss.core.user_config.DEFAULTS`, default on).  The
    ``KISS_USE_MEMORY`` environment variable, when non-empty, wins over
    the stored value — ``0``/``false``/``no``/``off`` (any case) disable,
    anything else enables — so one process or test can flip memory
    without editing the config file.  Pages live in the config's
    ``memory_dir`` when set, else ``$KISS_HOME/memories``
    (:func:`_memory_dir`).

    Returns:
        ``(enabled, root)`` where *root* is the memory page directory
        (created lazily on first write by
        :class:`kiss.core.memoryfield.pages.MemoryDir`).
    """
    from kiss.core.user_config import load_config

    cfg = load_config()
    env = os.environ.get("KISS_USE_MEMORY", "").strip().lower()
    if env:
        enabled = env not in ("0", "false", "no", "off")
    else:
        enabled = bool(cfg.get("use_memory", True))
    return enabled, _memory_dir(cfg)[0]


def _memory_dir(cfg: dict[str, Any]) -> tuple[Path, str]:
    """Return the memory page directory under the settings *cfg*, and why it is not ``memory_dir``.

    Pages live in ``memory_dir`` when set, else in
    ``$KISS_HOME/memories``.  A guest of the machine
    (:mod:`kiss.core.guest`) has the pages of their own store only:
    ``memory_dir`` is the owner's setting and names the owner's memory.
    It names no folder of another user of the machine that was not
    shared with the owner, and none that holds such a folder
    (:func:`kiss.core.guest.another_users`; the real path decides, so a
    link to one is one): a memory is read and written with the folders
    in it, the memories of its repositories.  The owner's pages are
    then in ``$KISS_HOME/memories`` too.

    Args:
        cfg: The settings, as :func:`kiss.core.user_config.load_config`
            returns them.

    Returns:
        ``(root, refusal)``: the page directory, and ``''`` or why the
        ``memory_dir`` of *cfg* is not it, a sentence without a full
        stop (always ``''`` for a guest and in an installation with one
        user).
    """
    from kiss.core.config import kiss_home

    raw_dir = "" if guest.active() else str(cfg.get("memory_dir", "")).strip()
    named = Path(raw_dir).expanduser()
    refusal = guest.another_users(str(named.absolute()), True) if raw_dir else ""
    return (named if raw_dir and not refusal else kiss_home() / "memories"), refusal


# Commands models reach for out of habit.  Where one is not installed the call
# fails with exit 127 and a step is lost: 248 tasks of 2026-12-06..13 called
# ``rg`` and 65 a bare ``python`` on a host that has neither.
_HABITUAL_COMMANDS = ("rg", "fd", "python")


def _missing_commands() -> list[str]:
    """Name the commands of :data:`_HABITUAL_COMMANDS` that ``PATH`` lacks.

    Returns:
        Those commands, in that order; empty when every one is found.
    """
    return [name for name in _HABITUAL_COMMANDS if shutil.which(name) is None]


def _existing_ancestor(path: Path) -> Path:
    """Return *path* or its nearest ancestor that is an existing directory.

    A path that does not exist yet (a run's work directory the run
    creates, a file the task is about to write) is placed by the
    closest directory that does.  Stops at the filesystem root, which
    the caller must check with ``is_dir()`` when *path* was relative.

    Args:
        path: Any path, existing or not.
    """
    while not path.is_dir() and path.parent != path:
        path = path.parent
    return path


def _in_checkout_of(path: Path, repo: Path) -> bool:
    """Whether *path* lies in the checkout of *repo*, not in a KISS worktree.

    False when *repo* is itself a ``<x>/.kiss-worktrees/kiss_wt-*``
    worktree (a task's worktree isolates its own files) or *path* lies
    in such a worktree of *repo*.  A repository nested in a worktree (a
    clone with its own ``.git``) is a checkout of its own, which the
    enclosing worktree does not isolate.

    Args:
        path: A resolved absolute path.
        repo: The root of the repository owning *path*
            (:meth:`GitWorktreeOps.discover_repo`).
    """
    offset = _path_inside(path, repo)
    if offset is None or inside_kiss_worktree(offset):
        return False
    return not (
        repo.parent.name == _WORKTREE_SUBDIR and repo.name.startswith(_WORKTREE_SLUG_PREFIX)
    )


def _repo_memory_domains(work_dir: str) -> dict[str, str]:
    """The domain memories a run in *work_dir* attaches: the memory of its repository,
    or of the plain folder it is in.

    A repository's memory is the sub-directory of the general memory named
    after the repository's top-level directory (slugified).  The main
    checkout, its sub-directories and its linked worktrees share one name:
    ``git rev-parse --git-common-dir`` points at the main checkout's
    ``.git`` even from a worktree, and that directory's parent is the
    checkout.  When the common dir is not a ``.git`` directory (a
    submodule's ``.git/modules/<name>``, a ``--separate-git-dir`` layout),
    the current checkout's ``--show-toplevel`` names the repository
    instead.  Pages about the repository's code, architecture and
    conventions live there rather than in the general memory of daily work.

    Git is asked as the daemon asks it everywhere
    (:func:`kiss.agents.sorcar.git_worktree._for_whoever`).  Where
    another user of this machine can write the repository
    (:func:`kiss.agents.sorcar.project_files.others_write`), it names
    the memory only as a folder on the way to *work_dir*: the main
    checkout of a linked worktree elsewhere does not, the worktree's own
    top-level does, and a repository whose files send git out of the
    folder attaches no memory.

    Outside any git work tree, the memory is the one of the nearest folder
    that ``/git_extract_knowledge`` indexed as a plain folder and that is
    *work_dir* or above it (:func:`kiss.core.memoryfield.folders.folder_memory_domains`).

    Args:
        work_dir: The run's effective working directory
            (:func:`resolve_work_dir`).  It may not exist yet (the run
            creates it); the nearest existing ancestor decides.  A
            directory in no git work tree and in no indexed folder
            attaches no domain memory.

    Returns:
        ``{memory_name: description}`` for :class:`MemoryTools`'s *domains*.
    """
    from kiss.agents.sorcar import project_files
    from kiss.agents.sorcar.git_worktree import _for_whoever, _git_command
    from kiss.core.memoryfield.folders import folder_memory_domains
    from kiss.core.memoryfield.pages import slugify
    from kiss.core.memoryfield.tools import GENERAL

    cwd = _existing_ancestor(Path(work_dir))
    if not cwd.is_dir():
        return {}
    cmd, env = _git_command(("rev-parse", "--git-common-dir", "--show-toplevel"), cwd)
    try:
        # As every git command the daemon runs by itself: in a guest's sandbox
        # for a guest, who may not work in every folder, and guarded where
        # another user of the machine can write the repository.
        argv, env = _for_whoever(cmd, cwd, env, None)
        result = run_capped(argv, limit=2 * 4096 + 2, timeout=10, env=env)
    except (OSError, ValueError):
        return {}
    # Paths are bytes: decoded as Python decodes file names, so a checkout
    # whose name is not valid UTF-8 is named rather than aborting the run.
    lines = os.fsdecode(result.stdout).splitlines()
    if result.returncode != 0 or len(lines) != 2:
        # Not a repository, or a bare one (no work tree): an indexed folder, if any.
        return folder_memory_domains(cwd)
    common_dir = (cwd / lines[0]).resolve()
    top = Path(lines[1]).resolve()
    repo = common_dir.parent if common_dir.name == ".git" else top
    if project_files.others_write(str(repo / ".git")):
        # Whoever else can write a repository decides where it is and what
        # it is called.  It names this run's memory only as a folder on the
        # way to the work folder, which the user chose by working there.
        here = cwd.resolve()
        on_the_way = [folder for folder in (repo, top) if folder in (here, *here.parents)]
        if not on_the_way:
            return {}
        repo = on_the_way[0]
    name = slugify(repo.name)
    if name == GENERAL:
        name = f"{GENERAL}-repo"  # the general memory's own name is reserved
    return {name: f"memory of the repository {repo}"}


def _generate_commit_message(
    commit_dir: Path,
    user_prompt: str | None = None,
    task_result: str | None = None,
    bill_to: RelentlessAgent | None = None,
) -> str:
    """Generate a commit message for staged changes using an LLM.

    Gets the staged diff and delegates to
    :func:`~kiss.agents.sorcar.commit_message.generate_commit_message_from_diff`.
    When *user_prompt* is provided, it is forwarded so the user's
    task prompt is incorporated into the commit message.  When
    *task_result* is provided, the task's result summary is appended
    to the commit message as well.

    Args:
        commit_dir: The directory containing staged changes.
        user_prompt: The user's task prompt that produced these
            staged changes, or ``None`` when not available.
        task_result: The task's result summary, or ``None`` when
            not available.
        bill_to: The agent the model call's spend is attributed to,
            or ``None``.

    Returns:
        A commit message string.
    """
    from kiss.agents.sorcar.commit_message import generate_commit_message_from_diff

    diff_text = GitWorktreeOps.staged_diff(commit_dir)
    return generate_commit_message_from_diff(
        diff_text, user_prompt=user_prompt, task_result=task_result, bill_to=bill_to,
    )


def auto_commit_changes(
    commit_dir: Path,
    user_prompt: str | None,
    message_fn: Callable[[Path, str | None, str | None], str],
    notify_fn: Callable[[str, str], None] | None = None,
    task_result: str | None = None,
) -> bool:
    """Stage all changes, generate a commit message, and commit.

    Stages once so *message_fn* can compute the diff, runs
    *message_fn* (typically a slow LLM call) to generate the commit
    subject/body, then re-stages immediately before the commit so
    any file that appeared in the worktree during the LLM call
    (e.g. ``PROGRESS.md`` rewrites, macOS ``.DS_Store`` materializing
    after an ``open`` of the report, an editor side-channel saving
    swap files) is included in the same commit.  Without the second
    ``stage_all`` those late-arriving files would be left
    uncommitted, ``_finalize_worktree`` would see them via
    ``has_uncommitted_changes`` and abort the auto-merge with the
    misleading "pre-commit hook may have rejected" warning
    (observed in production on 2026-06-26 07:23:14 for worktree
    ``kiss_wt-1782483430-cb03445c`` even though the repo had no
    custom pre-commit hooks installed).

    Falls back to a generic commit message when *message_fn* raises
    (e.g. the LLM-based generator is unavailable).

    Args:
        commit_dir: Directory whose changes are staged and committed.
        user_prompt: The user's task prompt, woven into the commit
            message (or its fallback), or ``None`` when unavailable.
        message_fn: Callable producing a commit message from
            ``(commit_dir, user_prompt, task_result)``.
        task_result: The task's result summary, appended to the
            commit message (or its fallback) under a ``Result:``
            heading, or ``None`` when unavailable.
        notify_fn: Optional UI callback invoked at two life-cycle
            points so the chat page can render toasts:

            - ``notify_fn("generating", "")`` immediately before
              *message_fn* runs (typically a slow LLM call) so the
              user sees "Generating commit message" while the LLM
              works.
            - ``notify_fn("committed", subject)`` immediately after
              a successful commit, where *subject* is the first
              non-empty line of the committed message.

            Both hooks are SKIPPED when there is nothing to commit
            (no staged diff after the initial ``stage_all``), so the
            chat page never sees a misleading "Generating commit
            message" toast without a follow-up.  When
            ``commit_staged`` returns ``False`` after *message_fn*
            (e.g. a pre-commit hook rejected the commit), or when a
            Stop (``KeyboardInterrupt``) lands during *message_fn* or
            the git commands after it (a slow pre-commit hook),
            ``notify_fn("failed", "")`` is invoked instead so the
            sticky "generating" toast always gets a terminal update.

            All ``notify_fn`` exceptions are swallowed so a broken
            UI hook can never block the commit itself.

    Returns:
        True if a commit was created, False if nothing to commit.
    """
    GitWorktreeOps.stage_all(commit_dir)
    if not GitWorktreeOps.has_staged_changes(commit_dir):
        return False
    try:
        _safe_notify(notify_fn, "generating", "")
        try:
            msg = message_fn(commit_dir, user_prompt, task_result)
        except Exception:
            logger.debug(
                "LLM commit message generation failed; using fallback", exc_info=True,
            )
            msg = fallback_commit_message(user_prompt, task_result)
        GitWorktreeOps.stage_all(commit_dir)
        committed = GitWorktreeOps.commit_staged(commit_dir, msg)
        if committed:
            _safe_notify(notify_fn, "committed", _commit_subject(msg))
        else:
            # Terminal notification for the failure path: without it the
            # sticky "Generating commit message" toast (emitted above)
            # would linger in the chat page forever after e.g. a pre-commit
            # hook rejection.
            _safe_notify(notify_fn, "failed", "")
    except BaseException:
        # A Stop anywhere above (the model call, a slow pre-commit hook):
        # close the sticky "generating" toast before the interrupt
        # propagates.
        _safe_notify(notify_fn, "failed", "")
        raise
    return committed


def _commit_subject(message: str) -> str:
    """Return the first non-empty line of a commit *message*.

    Used as the subject the chat page renders inside the
    "Committed <subject>" toast.  Falls back to an empty string when
    the message has no printable line (defensive: in practice the
    fallback message always starts with ``kiss:``).
    """
    for raw in message.splitlines():
        line = raw.strip()
        if line:
            return line
    return ""


def _safe_notify(
    notify_fn: Callable[[str, str], None] | None,
    stage: str,
    subject: str,
) -> None:
    """Invoke *notify_fn* swallowing any exception.

    Errors in the optional UI hook must never prevent the commit
    itself (and must never poison the surrounding ``except`` block
    that the LLM-failure fallback relies on).
    """
    if notify_fn is None:
        return
    try:
        notify_fn(stage, subject)
    except Exception:
        logger.debug("auto_commit_changes notify_fn raised", exc_info=True)


def _agent_usage(agent: Any) -> tuple[float, int, int]:
    """Return ``(budget_used, total_tokens_used, total_steps)`` for *agent*.

    A :class:`~kiss.agents.sorcar.relentless_agent.RelentlessAgent`
    derives the triple from one append-only usage ledger; it MUST be
    read once through ``usage_snapshot()``, which sums a single ledger
    reference.  Three separate property reads each sum the ledger
    afresh, so a concurrent bank between them tears the triple (the
    OLD budget with the NEW tokens/steps).  The per-attribute fallback
    serves agent-shaped objects whose fields are plain attributes.

    A bare :class:`KISSAgent` also exposes ``usage_snapshot()``, but
    its third element is the SESSION dimension ``step_count`` — not
    the folded ``total_steps`` this reader reports — so it goes
    through the attribute fallback on purpose (its per-field property
    reads are each one atomic snapshot load; only ledger-bearing
    agents need the cross-field snapshot here, because only their
    per-property reads re-sum a concurrently growing ledger).
    """
    snapshot = getattr(agent, "usage_snapshot", None)
    if callable(snapshot) and not isinstance(agent, KISSAgent):
        budget, tokens, steps = cast("tuple[float, int, int]", snapshot())
        return float(budget or 0.0), int(tokens or 0), int(steps or 0)
    return (
        float(getattr(agent, "budget_used", 0.0) or 0.0),
        int(getattr(agent, "total_tokens_used", 0) or 0),
        int(getattr(agent, "total_steps", 0) or 0),
    )


def _subagent_done_event(tab_id: str, task_id: str) -> dict[str, Any]:
    """Build the ``subagentDone`` event closing sub-agent tab *tab_id*.

    The event names no ``connId``, so it reaches every connection; a
    caller addressing one connection adds its scope keys.

    Args:
        tab_id: The sub-agent tab to close.
        task_id: The finished sub-agent's task id (``""`` when it has
            none): a page closes the sub-agent tab showing that task
            when it holds none under *tab_id*.

    Returns:
        The event dict to broadcast.
    """
    return {"type": "subagentDone", "tab_id": tab_id, "task_id": task_id, "tabId": ""}


def _broadcast_subagent_done(
    printer: Any, tab_ids: list[str], task_id: str, model: str = "",
) -> None:
    """Broadcast ``subagentDone`` for each tab id so the frontend
    closes the finished sub-agent's tab.

    A sub-agent that switched models with ``set_model`` also has to hand
    its tab's model picker back to *model* — the model the task was
    launched with — for the same reason a top-level task does.  Errors
    are swallowed (the broadcast is best-effort UI signalling).

    Args:
        printer: The printer to broadcast through.
        tab_ids: The sub-agent's tab plus any tabs viewing it.
        task_id: The sub-agent's task id (``""`` when it has none).
        model: The model the sub-agent was launched with, restored into
            those tabs' pickers.
    """
    broadcast = getattr(printer, "broadcast", None)
    if broadcast is None:
        return
    restore = getattr(printer, "restore_model_pick", None)
    for vid in tab_ids:
        try:
            broadcast(_subagent_done_event(vid, task_id))
            if callable(restore) and model:
                restore(model, vid)
        except Exception:
            pass


def _viewer_tab_ids(printer: Any, task_id: str | None) -> list[str]:
    """Return the tab ids showing *task_id* on some surface, per *printer*'s fan-out registry.

    A ``JsonPrinter`` names them with ``viewer_tab_ids``: its
    subscribers minus the tabs it keeps subscribed for a headless
    client alone (a ``daemon_client`` run's tab every web app closed,
    or the one a sub-agent was dispatched in, see
    ``JsonPrinter.cleanup_tab``), which show nowhere and must not
    parent a spawn.  ``[]`` when the printer has no registry
    (headless, a bare ``Printer``) or when *task_id* is empty.

    Args:
        printer: The run's printer.
        task_id: The persisted task id looked up, or ``""``/``None``.
    """
    viewers = getattr(printer, "viewer_tab_ids", None)
    if not callable(viewers) or not task_id:
        return []
    return [str(v) for v in cast(list[Any], viewers(task_id)) if v]


def _notify_subagent_done(
    printer: Any,
    sub_task_id: str | None,
    sub_tab_id: str,
    model: str = "",
    parent_tab_id: str = "",
) -> None:
    """Tell every tab watching a finished sub-agent that it is over.

    The targets are the tabs a page can hold for the sub-agent — the
    tabs subscribed to *sub_task_id* through the printer's fan-out
    registry and the tab every surface opened for the sub-agent on its
    ``new_tab``, the derived
    ``{parent_tab_id or 'task'}__sub_{sub_task_id}`` — and the
    sub-agent's own synthetic *sub_tab_id*.  The derived id matters
    for a surface whose ``resumeSession`` has not reached the daemon
    when the child ends (a slow page, a remote machine's stream): it
    is not a registered viewer yet, and without this signal its tab
    would stay open until the reply to that resume closes it — later
    than on the surfaces that did receive ``subagentDone``.

    A daemon ends each of the pages' tabs itself (the printer's
    ``end_subagent_view``): it tells the tab and forgets it in one
    step, since no page tells a daemon that it closed a sub-agent's
    tab, and it leaves alone a tab that shows something else by then
    (a chat was resumed into it), which the sub-agent's end would
    otherwise close on every surface.  A tab that is more than a view
    of the sub-agent (the own tab of a multi-task dispatch, a chat's
    tab opened on the sub-agent's task) is told by the daemon too and
    keeps its state, as the synthetic tab does: whoever opened it
    closes it.  The daemon decides each tab under its own lock, as
    the tabs sampled here can show something else by then.  A printer
    with no daemon behind it tells them all.

    What names a tab goes to the pages of that tab's user, and a tab
    that nobody made (the id of a side agent, ``task__sub_…`` until a
    page opens it) is the owner's to a daemon's printer.  So the
    sub-agent of a guest's task (the calling code runs for that
    guest) and one under the tab of another user are told in the tabs
    that watch them and in those that are somebody's, never in a
    derived or a synthetic tab that is nobody's: the owner's pages do
    not learn of that user's task.  That user's pages close the
    sub-agent's tab by the derived id; where it hangs under no tab,
    by the answer to the ``resumeSession`` they open it with, which
    makes it theirs.

    An empty *sub_task_id* (no ``task_history`` row was allocated, so
    no ``new_tab`` was ever broadcast) fans out to the synthetic tab
    only.  Shared by ``run_parallel`` children, ``run_agent``
    dispatches, the merge agent and the task-update agent.

    Args:
        printer: The parent task's printer.
        sub_task_id: The sub-agent's persisted task id, or ``None``.
        sub_tab_id: The sub-agent's synthetic tab id (may be empty).
        model: The model the sub-agent was launched with, restored into
            the watching tabs' pickers.
        parent_tab_id: The ``parent_tab_id`` the sub-agent's ``new_tab``
            named (its ``_subagent_info["parent_tab_id"]``); empty for
            a parentless sub-agent, whose tab is ``task__sub_…``.
    """
    page_tabs = [tab for tab in _viewer_tab_ids(printer, sub_task_id) if tab != sub_tab_id]
    end_view = getattr(printer, "end_subagent_view", None)
    # Whether the sub-agent is another user's than the owner, to a daemon's printer.
    theirs = end_view is not None and bool(
        user_context.current() or printer.tab_user(parent_tab_id)
    )
    if sub_task_id:
        derived = f"{parent_tab_id or 'task'}__sub_{sub_task_id}"
        if derived not in page_tabs and derived != sub_tab_id and (
            not theirs or printer.tab_user(derived)
        ):
            page_tabs.append(derived)
    own_tab = [sub_tab_id] if sub_tab_id else []
    if end_view is None:
        _broadcast_subagent_done(printer, page_tabs + own_tab, sub_task_id or "", model)
        return
    for tab in page_tabs:
        try:
            end_view(tab, sub_task_id, model)
        except Exception:
            pass
    if theirs and not printer.tab_user(sub_tab_id):
        return
    _broadcast_subagent_done(printer, own_tab, sub_task_id or "", model)


class _ClassifierSpend(NamedTuple):
    """One pre-run task classification's complete, immutable spend.

    ``SorcarAgent._classify_task_once`` publishes the WHOLE outcome —
    the retry-stable fold key together with all three spend dimensions
    — as one instance with a single ``STORE_ATTR``, so an
    asynchronously injected stop can only leave the agent with the
    complete outcome or with no outcome at all, never with a torn
    subset (round-6 finding 3: a stop between separate key and spend
    stores made the mandatory fold consume a zero triple and clear the
    transaction, silently dropping real provider spend).
    """

    key: str
    budget: float
    tokens: int
    steps: int
    # ``ClassifierRun.charges``: the spend split by the model that made it.
    charges: tuple[tuple[str, float, int], ...] = ()


def subagent_parent_tab_id_of(parent_agent: Any) -> str:
    """Return the frontend tab id children of *parent_agent* hang off.

    The daemon's helper sub-agents (task update, merge-conflict
    resolver, ``run_agent`` dispatches) stamp this as their
    ``parent_tab_id``; it is :meth:`SorcarAgent._subagent_parent_tab_id`
    when the parent has it, else the parent's raw ``_tab_id`` (a
    duck-typed parent).  A parent that is itself a sub-agent carries a
    synthetic ``_tab_id`` no chat page has, so stamping that raw id
    would make every client drop the child's ``new_tab``.

    Args:
        parent_agent: The agent spawning the child.

    Returns:
        The tab id, or ``""`` when the parent runs headless.
    """
    resolve_tab = getattr(parent_agent, "_subagent_parent_tab_id", None)
    if callable(resolve_tab):
        return str(resolve_tab() or "")
    return str(getattr(parent_agent, "_tab_id", "") or "")


def _persisted_task_id(agent: Any) -> str:
    """Return *agent*'s persisted ``task_history`` row id, or ``""``.

    Only :class:`~kiss.agents.sorcar.chat_sorcar_agent.ChatSorcarAgent`
    and its subclasses persist a row (and expose the ``last_task_id``
    accessor that reads it under the agent's lock), and even they have
    no id before their first ``run``, so every caller must tolerate
    ``""``.

    Args:
        agent: Any agent object, or ``None``.

    Returns:
        The row id, or ``""`` when the agent has none.
    """
    task_id = getattr(agent, "last_task_id", "") if agent is not None else ""
    return task_id if isinstance(task_id, str) else ""


def _executor_usage(agent: Any) -> tuple[float, int, int]:
    """Return the in-flight executor session's ``(budget, tokens, steps)``.

    :class:`~kiss.agents.sorcar.relentless_agent.RelentlessAgent` folds a
    session executor's spend into the agent's totals only when the
    session ends, so mid-session the live spend is visible only on
    ``agent._current_executor``.  The single reader of that executor's
    counters (the executor's step counter is ``step_count``, not
    ``total_steps``, an easy copy to get wrong).

    Args:
        agent: The agent whose live executor to read.

    Returns:
        The executor's spend, or ``(0.0, 0, 0)`` when no session is in
        flight.
    """
    executor = getattr(agent, "_current_executor", None)
    if executor is None:
        return 0.0, 0, 0
    # ONE coherent snapshot (see _session_usage): this function is
    # polled from other threads (the daemon's live usage readers)
    # while the executor thread updates the counters, and three
    # separate property reads could pair one response's tokens with
    # the pre-response cost.
    return _session_usage(executor)


def _live_agent_usage(agent: Any) -> tuple[float, int, int]:
    """Return live ``(budget, tokens, steps)`` for *agent*, including its
    in-flight executor session (see :func:`_executor_usage`).

    A :class:`~kiss.agents.sorcar.relentless_agent.RelentlessAgent`
    answers through ``live_usage_snapshot()``, which counts a session
    that is being banked at this very moment exactly once; the
    attribute-based sum serves agent-shaped objects.
    """
    if isinstance(agent, RelentlessAgent):
        return agent.live_usage_snapshot()
    budget, tokens, steps = _agent_usage(agent)
    live_budget, live_tokens, live_steps = _executor_usage(agent)
    return budget + live_budget, tokens + live_tokens, steps + live_steps


def _attribute_sub_usage(
    agent: RelentlessAgent,
    budget: float,
    tokens: int,
    steps: int,
    epoch: Any = None,
    key: str | None = None,
) -> None:
    """Attribute sub-agents' cost, tokens, and steps to the parent *agent*.

    Without this, sub-agent budgets would be invisible to the parent
    agent's global accounting and UI.  Also updates the printer offsets
    so the live status line in the current sub-session reflects the
    additional spend immediately (the offsets are otherwise
    snapshotted only at session start).

    The delta is committed through the agent's
    :meth:`RelentlessAgent._attribute_usage` — ONE atomic append of an
    immutable record carrying all three dimensions to the agent's
    append-only usage ledger.  No writer can overwrite or lose another
    writer's record: this function is called concurrently by the agent
    thread (a ``talk`` synthesis bank) and by server threads (a
    finished sub-task's attribution from the dispatch job thread, the
    merge-conflict resolver), and it can also cross
    a :meth:`RelentlessAgent._reset` — three separate property stores
    used to let the reset land between them and publish an impossible
    mixed state (zero budget, pre-reset tokens/steps), whereas the
    single record now lands wholly in the old epoch (discarded with
    it) or wholly in the new one.  The append takes no lock, so no
    caller can deadlock here, even after an injected stop.

    Args:
        agent: The parent :class:`RelentlessAgent` receiving the
            attribution.
        budget: USD spend to add.
        tokens: Token count to add.
        steps: Step count to add.
        epoch: The ledger epoch object the commit is bound to (see
            ``RelentlessAgent._attribute_usage``), or ``None`` for the
            agent's current epoch.  A ``run_agent`` dispatch or a side
            channel passes the epoch captured when it started, so a
            concurrent reset can never divert a prior task's spend
            into the new task's ledger.
        key: A stable transaction key for a retryable attribution (a
            retry with the same key counts once), or ``None``.
    """
    agent._attribute_usage(budget, tokens, steps, key=key, epoch=epoch)
    printer: Any = agent.printer
    if printer is not None:
        try:
            # Snapshot and publish under the lock the agent thread's
            # session-start rebase (``_set_printer_offsets``) also takes,
            # so publishes land in snapshot order and the offsets never
            # decrease.
            locked_call(_OFFSET_PUBLISH_LOCK, publish_usage_offsets, agent, printer)
        except Exception:
            # The ledger append above already banked the spend; only the
            # status line's offsets are stale until the next publish.
            logger.debug("usage offset publish failed", exc_info=True)


def _bank_remote_charge(
    agent: RelentlessAgent, charge: int, budget: float, tokens: int, steps: int,
    marked: bool = False,
) -> None:
    """Mark the ``remote_charges`` record *charge* banked, then bank it on *agent*'s ledger.

    The mark carries the ledger totals the charge is banked over
    (:func:`~kiss.agents.sorcar.persistence._mark_remote_charge_banked`)
    and is skipped for a record *marked* before; the record is appended
    under the charge's own key, which the ledger counts once.  The
    caller holds the offsets' publish lock, taken with ``locked_call``:
    it may be a task thread, which a Stop must reach while another
    publisher owns the lock.  The mark and the bank are one step for a
    Stop injected into that thread (``call_without_injection``): raised
    between the two, it left a mark with no bank in a process that
    lives on, whose later usage events reach the marked totals plus
    the charge by other spend, so the orphan recovery of a row killed
    before its final save read the charge as banked.  The step starts
    once the mark has the history's write lock and its transaction
    (:func:`~kiss.agents.sorcar.persistence._write_admission`), so the
    hold adds nothing to the waits for them: a Stop lands in the wait
    for the lock, behind a reader of the history, and in the wait for
    another process's write, between two of the slices SQLite makes it
    in (as in every write of persistence), the charge unmarked either way.
    """
    from kiss.agents.sorcar.persistence import _write_admission

    if marked:
        _attribute_sub_usage(agent, budget, tokens, steps, key=f"remote:{charge}")
        return
    with closing(_write_admission()) as admission:
        next(admission)
        call_without_injection(_mark_and_bank, agent, charge, budget, tokens, steps, admission)


def _mark_and_bank(
    agent: RelentlessAgent, charge: int, budget: float, tokens: int, steps: int,
    admission: Generator[None, tuple[str, tuple[Any, ...]]],
) -> None:
    """:func:`_bank_remote_charge`'s mark and bank, an injected Stop held back by its caller."""
    from kiss.agents.sorcar.persistence import _mark_remote_charge_banked

    _mark_remote_charge_banked(charge, *agent.usage_snapshot(), admission)
    _attribute_sub_usage(agent, budget, tokens, steps, key=f"remote:{charge}")


def side_call_binding(agent: Any) -> tuple[Any, str]:
    """Bind a model call about to be made for *agent*'s task to that task.

    Taken as the call starts and handed to
    :func:`_attribute_side_call_usage`, so a call that returns after the
    task ended (its row saved, or the agent reset for its next task)
    still charges the task it was made for.

    Args:
        agent: The agent whose task the call is made for.

    Returns:
        ``(ledger epoch, persisted row id)``: *agent*'s current usage
        epoch (``None`` for an agent without one) and its row id (``""``
        for none).
    """
    epoch_of = getattr(agent, "_usage_epoch", None)
    return (epoch_of() if callable(epoch_of) else None), _persisted_task_id(agent)


def _attribute_side_call_usage(agent: Any, model: str, budget: float, tokens: int,
                               binding: tuple[Any, str] | None = None,
                               parts: tuple[tuple[str, float, int], ...] = ()) -> None:
    """Charge a model call made for *agent*'s task outside its agent loop, filed under *model*.

    Such a call (the commit message, a ``talk`` synthesis, a ``decide``
    call) is not an agent step and emits no ``llm_call``.  A Sorcar
    agent with a persisted row charges it through
    ``SorcarAgent._charge_side_call_usage``: bound to the task's
    ledger epoch while the row is unfinished, added to the row (and its
    finished ancestors) once it is, and recorded under the row
    (:func:`~kiss.agents.sorcar.persistence._record_model_charge`) so the
    Spend panel files it under *model*, not under the task's own model.
    An agent without a row has no split to file it in: the spend joins
    its ledger (:func:`_attribute_sub_usage`).

    A call that paid two models (a refused generation made once more on
    the refusal fallback model of the settings) is still ONE charge of
    its whole spend under one key, so a Stop leaves the task with all of
    it or with none of it; only the record under the row is one per
    part of *parts*, each under its model.  A record that a Stop or a
    failed write keeps back leaves its part with the task's own model
    in the split, as the one record of a call of one model always did.
    Every attribution is a charge of its own, under a new key: the
    same spend attributed twice is charged twice.

    Args:
        agent: The agent whose task pays.
        model: The model the call ran on.
        budget: Its spend in USD.
        tokens: Its tokens.
        binding: :func:`side_call_binding` taken when the call started,
            or ``None`` for *agent*'s task now.
        parts: *budget* and *tokens* split by the model that made them,
            as ``(model, usd, tokens)`` (``KISSAgent.spend_by_model``);
            empty for a call of *model* alone.
    """
    if budget <= 0 and tokens <= 0:
        return
    epoch, task_id = binding if binding is not None else side_call_binding(agent)
    if task_id:
        # A call of *model* alone is charged as it always was.
        split = {} if not parts or parts == ((model, budget, tokens),) else {"parts": parts}
        agent._charge_side_call_usage(
            budget, tokens, 0, f"side:{uuid.uuid4().hex}",
            epoch=epoch, task_id=task_id, model=model, **split,
        )
    else:
        _attribute_sub_usage(agent, budget, tokens, 0, epoch=epoch)


def _attribute_side_agent_usage(agent: Any, model: str, side_agent: Any,
                                binding: tuple[Any, str] | None = None) -> None:
    """Charge the spend of *side_agent*, which ran a model call for *agent*'s task outside its loop.

    The caller ran *side_agent* on *model*.  A generation without tools
    that its model refuses on content policy is made once more on the
    refusal fallback model of the settings
    (``KISSAgent._run_non_agentic``), so the spend can be two models'.
    The whole spend is ONE side-call charge
    (:func:`_attribute_side_call_usage`), the sum of the parts of one
    usage snapshot (``KISSAgent.spend_by_model``), and each part is
    filed under the model that ran it; a run that stayed on *model* is
    one charge of the agent's totals under *model*.

    Args:
        agent: The agent whose task pays.
        model: The model *side_agent* was run on.
        side_agent: The ``KISSAgent`` that made the call, after its run
            returned or raised.
        binding: :func:`side_call_binding` taken when the call started,
            or ``None`` for *agent*'s task now.
    """
    parts = side_agent.spend_by_model(model)
    _attribute_side_call_usage(
        agent, model, sum(cost for _, cost, _ in parts), sum(used for _, _, used in parts),
        binding, parts,
    )


def _append_late_usage_events(updated: list[tuple[str, int, float, int]]) -> None:
    """Persist a ``usage_info`` with each row's new totals, so a replay shows a late charge.

    Args:
        updated: The finished rows a late charge updated, as
            :func:`~kiss.agents.sorcar.persistence._add_late_task_usage`
            returns them: ``(id, tokens, cost, steps)``.
    """
    from kiss.agents.sorcar.persistence import _append_chat_event, usage_totals_event

    for row in updated:
        _append_chat_event(
            {**usage_totals_event(*row), "ts": int(time.time() * 1000)}, task_id=row[0]
        )


def _first_cleanup_error(
    first: BaseException | None, step: str, exc: BaseException,
) -> BaseException:
    """Log that run-cleanup *step* raised *exc*; return the first exception so far.

    Args:
        first: The first exception an earlier step raised, or ``None``.
        step: The failing step's name.
        exc: Its exception (the current one; logged with its traceback).
    """
    logger.warning("run cleanup step %s raised", step, exc_info=True)
    return exc if first is None else first


def _attribute_tts_usage(agent: Any, usage: dict[str, Any],
                         binding: tuple[Any, str] | None = None) -> None:
    """Attribute a ``talk``-tool TTS synthesis call's spend to *agent*.

    ``synthesize_talk_audio`` runs a throwaway single-shot
    ``TalkSynthesisAgent`` (gpt-audio-1.5, whose audio output bills
    $64/M tokens) whose ``budget_used`` would otherwise vanish from the
    task's accounting — the reported per-task cost would lie low.  Steps
    are NOT attributed: the synthesis is one non-agentic model call, not
    an agent step.  The record is ONE charge of its totals; each part
    of ``by_model`` is filed under its model (a refused synthesis is
    asked once more of the refusal fallback model of the settings), a
    record without the split under ``model``.

    Args:
        agent: The Sorcar agent whose task accounting receives the spend.
        usage: The ``usage_out`` dict filled by ``synthesize_talk_audio``
            (``budget_used`` USD, ``total_tokens_used``, ``model``,
            ``by_model``); empty when the synthesis never issued an API
            call.
        binding: :func:`side_call_binding` taken before the synthesis, or
            ``None`` for *agent*'s task now.
    """
    budget = float(usage.get("budget_used", 0.0) or 0.0)
    tokens = int(usage.get("total_tokens_used", 0) or 0)
    _attribute_side_call_usage(
        agent, str(usage.get("model") or ""), budget, tokens, binding,
        tuple(usage.get("by_model") or ()),
    )


_FACTORY_DEFAULT_BASE_URLS: frozenset[str] = frozenset(
    provider.base_url.rstrip("/") for provider in OPENAI_COMPATIBLE_PROVIDERS
)


_PROVIDER_SPECIFIC_CONFIG_KEYS: dict[str, frozenset[str]] = {
    "openai": frozenset({"reasoning_effort"}),
    "anthropic": frozenset({"thinking"}),
    "gemini": frozenset({"thinking_config"}),
}


def _model_family(model_name: str) -> str:
    """Return the provider family *model_name* routes to in the factory.

    Mirrors the routing order of :func:`kiss.core.models.model_info.model`:
    OpenAI-compatible providers first (a GPT model on Amazon Bedrock runs
    on such an adapter too), then Gemini, then Anthropic.

    Args:
        model_name: A model name, possibly carrying a harbor-style
            ``provider/`` prefix.

    Returns:
        One of ``"openai"``, ``"gemini"``, ``"anthropic"``, or
        ``"other"``.
    """
    name = _strip_provider_prefix(model_name)
    if _match_openai_compatible_provider(name) is not None or bedrock_openai_name(name):
        return "openai"
    if name.startswith("gemini-"):
        return "gemini"
    if name.startswith(("claude-", "bedrock/")):
        return "anthropic"
    return "other"


def _sanitize_model_config_for_switch(
    config: dict[str, Any], old_model_name: str, new_model_name: str,
) -> dict[str, Any]:
    """Drop source-provider request options that the target cannot accept.

    ``set_model`` copies the old adapter's complete ``model_config``
    onto the new one.  Provider-specific request options (Anthropic's
    ``thinking``, Gemini's ``thinking_config``, OpenAI's
    ``reasoning_effort``) survive that copy and
    are then sent as unsupported SDK kwargs by the target adapter, so
    the switch reports success but the next model request fails.  When
    the provider family changes, remove every known provider-specific
    key that does not belong to the target family.  What belongs to the
    endpoint rather than to the model (``use_responses_api``, the
    headers) follows the endpoint instead: see :func:`_endpoint_of`.

    Args:
        config: The config dict to sanitize (mutated in place).
        old_model_name: The model name the config came from.
        new_model_name: The model name the config is being given to.

    Returns:
        The same *config* dict, for chaining.
    """
    new_family = _model_family(new_model_name)
    if new_family == _model_family(old_model_name):
        return config
    for family, keys in _PROVIDER_SPECIFIC_CONFIG_KEYS.items():
        if family == new_family:
            continue
        for key in keys:
            config.pop(key, None)
    return config


def _endpoint_url(model: Any) -> str | None:
    """Return the URL that identifies the endpoint *model* talks to, when a URL does.

    An OpenAI-compatible adapter's ``base_url``.  ``None`` for a native
    adapter, the Amazon Bedrock ones included: a GPT model on Bedrock has
    a ``base_url`` as well, but it follows from the model's own name and
    the AWS region, so its endpoint is the Bedrock route
    (:func:`_endpoint_of`) and no other model is sent to that URL.

    Args:
        model: A model adapter.
    """
    if getattr(model, "bedrock", False):
        return None
    url: str | None = getattr(model, "base_url", None)
    return url


def _endpoint_of(model_name: str, base_url: str | None) -> str | None:
    """Return what identifies the endpoint a model named *model_name* talks to.

    A model with a *base_url* (every OpenAI-compatible adapter has one,
    a ``model_config["base_url"]`` override included) talks to that URL.
    Without one the :func:`~kiss.core.models.model_info.model` factory
    routes it by name: to a registered vendor's default URL, else to a
    native provider.  ``set_model`` compares the two models' endpoints:
    an explicit ``use_responses_api`` and the ``extra_headers`` were
    given for one endpoint and do not travel to another.

    Args:
        model_name: A model name, possibly carrying a harbor-style
            ``provider/`` prefix.
        base_url: The model's API root; ``None`` or empty when its name
            alone routes it.

    Returns:
        The URL without its trailing slashes, else the native provider's
        label (``"Anthropic"``, ``"Bedrock"``, ``"Gemini"``, a CLI's), or
        ``None`` for a name the factory does not route.
    """
    if base_url:
        return base_url.rstrip("/")
    name = _strip_provider_prefix(model_name)
    provider = _match_openai_compatible_provider(name)
    if provider is not None:
        return provider.base_url.rstrip("/")
    return _native_provider(name)


_ATTACHMENT_KINDS: tuple[tuple[str, str], ...] = (
    ("image/", "image(s)"),
    ("application/pdf", "PDF(s)"),
    ("audio/", "audio file(s)"),
    ("video/", "video file(s)"),
)


def _attachment_parts(attachments: list[Attachment]) -> list[str]:
    """Return human-readable per-kind attachment counts (e.g. ``"2 image(s)"``)."""
    parts: list[str] = []
    for prefix, label in _ATTACHMENT_KINDS:
        count = sum(1 for a in attachments if a.mime_type.startswith(prefix))
        if count:
            parts.append(f"{count} {label}")
    return parts


def save_attachments(attachments: list[Attachment], folder: Path) -> list[Path]:
    """Write each attachment to its own new file in *folder*.

    A pasted image reaches the model as inline content only; a tool that
    takes a file path (a messaging channel's ``send_attachment``, an
    image editor) needs it on disk.  Each file is created exclusively
    under a name of its own (``attachment-k3x9q2ab.png``, the suffix
    from the MIME type), so neither a follow-up message's files nor
    another task saving into the same folder can overwrite one whose
    path a prompt already names.

    A guest's folder is in the guest's home, where the guest's programs
    write: the folder is made and each file created so that a symbolic
    link put in the path leads nowhere (:func:`_new_attachment`).

    Args:
        attachments: The files the user attached.
        folder: The directory to write them to (created if missing).

    Returns:
        The paths of the written files, in the order of *attachments*.

    Raises:
        kiss.core.guest.Refused: A guest's *folder* is not in the guest's home.
    """
    guest.make_dirs(folder, "")
    paths: list[Path] = []
    for attachment in attachments:
        suffix = mimetypes.guess_extension(attachment.mime_type) or ".bin"
        fd, name = _new_attachment(folder, suffix)
        with os.fdopen(fd, "wb") as file:
            file.write(attachment.data)
        paths.append(Path(name))
    return paths


def _new_attachment(folder: Path, suffix: str) -> tuple[int, str]:
    """Create a file of its own name for an attachment in *folder*: its descriptor and its path.

    ``tempfile.mkstemp`` for the owner.  A guest's file is opened as
    :func:`kiss.core.guest.open_file` opens one, exclusively, under a
    name as hard to guess.
    """
    if not guest.active():
        return tempfile.mkstemp(prefix="attachment-", suffix=suffix, dir=folder)
    name = str(folder / f"attachment-{uuid.uuid4().hex[:8]}{suffix}")
    return guest.open_file(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, "", 0o600), name


def _guest_mkdir(path: str, mode: int) -> None:
    """``os.mkdir(path, mode)`` in a guest's temp directory, for a sub-agent's private folder.

    The directory is in the guest's home, where the guest's programs
    write: the folder is made inside its parent, never through a
    symbolic link (:func:`kiss.core.guest.make_dir`).

    Raises:
        FileExistsError: The name is taken.
        PermissionError: The folder is not in the guest's home.
    """
    try:
        guest.make_dir(path, "", mode)
    except guest.Refused as e:
        raise PermissionError(str(e)) from e


def _end_jobs(jobs: list[BackgroundJob]) -> None:
    """Have the watchers of *jobs* kill them, and give the watchers 5 s to end.

    5 s is a watcher's own wait for a killed shell to be gone.
    """
    for job in jobs:
        job.kill.set()
    concurrent.futures.wait([job.ended for job in jobs], timeout=5)


#: Every agent of this process that is still referenced, for
#: :meth:`SorcarAgent._live_worktree_branches`.  The lock covers the
#: additions against the iteration of a reader on another thread.
_live_agents: weakref.WeakSet[SorcarAgent] = weakref.WeakSet()
_live_agents_lock = threading.Lock()


class SorcarAgent(RelentlessAgent):
    """Agent with coding tools, browser automation and git-worktree isolation.

    A task starts in the caller's ``work_dir``.  The agent's
    ``create_worktree`` tool moves the work dir into a fresh
    ``<repo>/.kiss-worktrees/kiss_wt-*`` worktree of the repository the
    path belongs to (one worktree per repository, each on its own
    ``kiss/wt-*`` branch; see :mod:`kiss.agents.sorcar.git_worktree`),
    and ``commit_and_merge`` commits every worktree's changes and
    squash-merges each branch into the branch the task started from.
    The write guard (:meth:`_guard_worktree`) refuses ``Write`` /
    ``Edit`` of a tracked checkout path that no worktree isolates, and
    the first ``finish`` with an unmerged worktree is refused once.  A
    worktree the task leaves unmerged is kept for the user's decision:
    the server's merge / discard / leave-as-is bar calls :meth:`merge`,
    :meth:`discard` and :meth:`leave_as_is`, and the next task on the
    same agent retires it first (:meth:`_retire_previous_worktree`).

    Worktrees are not associated with a chat: branch names use a unique
    time + random suffix, and there is no cross-process state
    restoration based on chat session.

    Attributes:
        _wts: The current/pending worktrees keyed by repository root,
            in creation order; empty when idle.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.web_use_tool: WebUseTool | None = None
        # The run's file/shell tools; kept so ``create_worktree``, which
        # moves the work directory mid-run, can re-point them.  Bound by
        # ``_get_tools`` (a Docker run has none) and dropped by
        # ``_release_run_hooks`` so no run sees the previous run's.
        self._useful_tools: UsefulTools | None = None
        # Files written by the current run's tools instances (a test
        # may swap them), for the continuation message.
        self._written_files: set[Path] = set()
        self._wts: dict[Path, GitWorktree] = {}
        with _live_agents_lock:
            _live_agents.add(self)
        # The warning pending for the user (a worktree kept for review,
        # a stash that could not be restored, ...), flushed as one
        # ``warning`` event by ``_flush_warnings``.
        self._merge_conflict_warning: str | None = None
        self._warning_lock: threading.RLock = threading.RLock()
        # Repositories whose worktree setup failed (detached HEAD, no
        # commits, a git failure): the task edits them in place.
        self._unisolated_repos: set[Path] = set()
        # Repository root -> worktree directory of the calling tasks'
        # worktrees (:meth:`inherit_worktrees`); never created here.
        self._inherited_worktrees: dict[Path, Path] = {}
        # One-shot ``finish`` gate: the first ``finish`` with a worktree
        # still pending is refused once with "call commit_and_merge".
        self._worktree_finish_gate_used: bool = False
        # Per-run settings taken from :meth:`run`'s arguments; the
        # defaults are what a run that never reached ``run`` reports.
        self._launch_model_name: str = ""
        # Whether the endpoint the run's model is configured with is that
        # model's own (its ``MY_MODELS.json`` entry's) rather than the
        # run's: recorded when the configuration is put in place, at the
        # launch and by the ``set_model`` tool.
        self._model_owns_endpoint: bool = False
        # That fact for the next run, said by a launcher that read the
        # registry for the run's configuration (the daemon's task runner,
        # a driver through ``launch_model_config``) from that read;
        # ``None``: no launcher said, ``run`` says at its entry
        # (``_reset`` asks for a session started without ``run``).
        self._launch_owns_endpoint: bool | None = None
        self._ask_user_question_callback: Callable[[str], str] | None = None
        self._inherited_tools: list[Callable[..., Any]] = []
        self._tools_hook: (
            Callable[[list[Callable[..., Any]]], list[Callable[..., Any]]] | None
        ) = None
        self._base_system_prompt: str = ""
        self._system_prompt_suffix: str = ""
        # Set by the fan-out engine / task runner on a sub-agent
        # (parent task and tab ids, reviewer marker); None for a
        # top-level agent.  Declared here, not on ChatSorcarAgent,
        # because this class reads it (tool profile, budget share,
        # browser profile, sub-agent tab ids).
        self._subagent_info: dict[str, object] | None = None
        # Frontend tab this agent's events belong to.  The fan-out
        # engine assigns each sub-agent its own synthetic tab id.
        self._tab_id: str = ""
        # Persistent agent memory (kiss.core.memoryfield), built per
        # run by :meth:`run` when the ``use_memory`` config flag (or the
        # KISS_USE_MEMORY environment variable) enables it; None keeps
        # the run memory-free.  :meth:`_get_tools` registers its tools.
        self._memory_tools: MemoryTools | None = None
        # Whether this session's one-time ``finish`` / ``commit_and_merge``
        # rejection for still-running ``run_agent`` jobs has been used
        # (see :meth:`_block_finish_with_live_jobs`).
        self._live_jobs_finish_gate_used = False
        self._live_jobs_merge_gate_used = False
        # Per-run memory toggle (:meth:`run`'s *use_memory*), kept on
        # self so the ``run_parallel`` fan-out — which executes DURING
        # the run — forwards the same override to every sub-agent.
        self._use_memory_override: bool | None = None
        self._use_web_tools: bool = True
        # The settings panel's "Show/hide summaries" as :meth:`run` read
        # it when the run started (``DEFAULT_CONFIG.summaries``: the
        # daemon's setting, or the one of the run's project), so the
        # toolset and the prompt of one run agree.
        self._summaries: bool = True
        # The small model the run's summaries were given to when it started
        # (the ``summary`` cache lever, :func:`small_model_for`): the run
        # then has no ``summary`` tool, no rule that asks for one, and a
        # :class:`StepSummaries` as its ``llm_call_hook``.  "": the run's
        # own model calls the ``summary`` tool.
        self._summary_writer: str = ""
        # The daemon's BrowserTabService (kiss.server.browser_tab) when
        # running under kiss-web: show_browser() then puts the page in
        # the Browser tab on every surface instead of a local window.
        self._live_browser: Any = None
        # What builds the two app tools (``run(app_tools=...)``): the
        # daemon's, for the apps of whoever the run is for.  None (no
        # daemon) leaves the run without them.
        self._app_tools: Callable[[], list[Callable[..., Any]]] | None = None
        self._is_parallel: bool = True
        # The caller's extra tools of the current run (``run(tools=...)``:
        # a SEA's ``tools()`` additions, plus whatever this
        # agent itself inherited as a sub-task).  Kept on self so a
        # ``run_agent`` sub-task dispatched DURING the run can take
        # them over (``task_runner`` reads them off the parent agent).
        self._extra_tools: list[Callable[..., Any]] = []
        # The ``skill`` tool ``run`` built for its work dir while composing
        # the restricted-profile note (``None`` when no skill is configured
        # there), reused by ``_get_tools`` so the skills are discovered
        # once per run.
        self._skill_probe: tuple[str, Callable[[str], str] | None] | None = None
        # The names of every tool the current run offers the model
        # (the executor holds the callables); the worktree guard reads
        # it to know whether ``create_worktree`` is available.
        self._run_tool_names: frozenset[str] = frozenset()
        # The ``appendToPrompt`` suffix of the current run (see
        # ``run(prompt_suffix=...)``), kept on self for the same reason.
        self._prompt_suffix: str = ""
        # The file open in the user's editor when the current run started
        # (``run(current_editor_file=...)``), named in Task Settings.
        self._editor_file: str = ""
        # Background jobs started by ``Bash(background=True)``, kept on
        # the agent (not the per-run UsefulTools) so a follow-up prompt
        # in the same chat can still wait on, tail or kill them.
        self._background_jobs: dict[str, BackgroundJob] = {}
        # The same registry for a container run (``_docker_bash`` reads the
        # attached manager at call time, so one instance serves every run).
        self._container_jobs = ContainerJobs(self._docker_bash)
        # A sub-agent's private folder on the host, from the start of its
        # run to the end (:meth:`_remove_private_dir`): its scratch dir, its
        # job logs and spilled output, the temp directory of its commands.
        # When its commands run in a container, which has a folder of its
        # own for those, this one holds what its tools write on the host.
        self._private_dir: str | None = None
        # Not empty once this run made that folder (:meth:`_make_private_dir`):
        # a path alone may be the folder of another task that drew the name.
        self._private_dir_made: list[None] = []
        # The tool profile ``run()`` was given (canonical;
        # ``ChatSorcarAgent.run`` gives the one it decided on the task),
        # or "" to let _tool_profile() decide from the reviewer marker.
        self._tool_profile_name: str = ""
        # The profile ``run()`` decided for the current run, judged once
        # on the task with its arguments filled in: the
        # restricted-profile note, the system prompt choice and the
        # toolset (``_get_tools``) all follow it.  "" before the first run.
        self._run_profile: str = ""
        # Pre-run task classification state (see
        # :meth:`_classify_task_once`).  ``_classification_attempted``
        # makes the classifier run at most once per task even when a
        # driver pre-seeded the verdict (:meth:`classify_task_for_run`)
        # before :meth:`run` consults it for the system prompt; one
        # immutable ``_classifier_spend`` record holds the classifier's
        # spend until the run's epoch stands (:meth:`_bank_classifier_spend`)
        # and :meth:`_fold_classifier_usage` settles it.
        self._task_classification: TaskClassification | None = None
        self._classification_attempted: bool = False
        # True when the verdict was established by an external driver
        # (the server's task runner via :meth:`classify_task_for_run`)
        # for the CURRENT submission: internal per-run resets then keep
        # the verdict so every subtask of the submission reuses it and
        # the driver's own worktree bookkeeping never disagrees with
        # the agent's.  Cleared by the next classify_task_for_run call.
        self._classification_preseeded: bool = False
        # The UNFOLDED classifier spend: one immutable record carrying
        # the retry-stable fold key AND all three spend dimensions,
        # published with a single store (see :class:`_ClassifierSpend`)
        # — never a partial subset.  The fold appends its ledger record
        # under the record's key BEFORE clearing this field, so a
        # stop-interrupted fold retried later re-appends the SAME key
        # and read-side dedup makes the spend count exactly once.
        self._classifier_spend: _ClassifierSpend | None = None

    def _subagent_budget_share(self, num_tasks: int) -> float | None:
        """Return the ``max_budget`` each parallel sub-agent may spend.

        Splits this task's REMAINING budget — ``max_budget`` minus the
        spend already attributed to this agent minus the live executor
        session's own spend — evenly across *num_tasks* sub-agents PLUS
        one reserved parent share.  Reserving that share leaves the main
        agent enough budget to process the results and finish; importantly,
        even a one-item fan-out cannot consume the parent's entire remainder.

        Args:
            num_tasks: Number of parallel sub-agent tasks about to spawn.

        Returns:
            The per-sub-agent budget share in USD, or ``None`` when this
            agent has no budget context yet (``run``/``_reset`` never
            ran) — the sub-agents then fall back to their default
            budget.

        Raises:
            BudgetExceededError: If the task has no remaining budget.
        """
        raw_max_budget = getattr(self, "max_budget", None)
        if raw_max_budget is None:
            return None
        max_budget = float(raw_max_budget)
        remaining = max_budget - self._live_budget_used()
        if remaining <= 0:
            raise BudgetExceededError(
                f"Agent {self.name} has no remaining budget for parallel "
                f"sub-agents (${max_budget - remaining:.4f} / "
                f"${max_budget:.2f})."
            )
        if num_tasks <= 0:
            return remaining
        return remaining / (num_tasks + 1)

    def _is_reviewer_subagent(self) -> bool:
        """Return whether this agent runs inside a reviewer's sub-tree.

        The fan-out engine stamps ``_subagent_info["reviewer"]`` on a
        child whose task is a review task or whose parent is itself a
        reviewer, so the flag covers the whole sub-tree under a
        reviewer.

        Returns:
            True for a reviewer sub-agent or any of its descendants.
        """
        return bool((self._subagent_info or {}).get("reviewer", False))

    def _subagent_parent_tab_id(self) -> str:
        """Return the frontend tab id sub-agents should call their parent.

        Normally this agent's own ``_tab_id``.  When this agent is
        itself a sub-agent (nested ``run_parallel``, or a ``run_agent``
        dispatch), its ``_tab_id`` is a synthetic id — the fan-out's
        invented one, or the daemon dispatch's ``api-…`` id — which no
        chat page has opened.  Every chat page opens a sub-agent's tab
        under the deterministic id ``{parent_tab_id}__sub_{task_id}``
        (``subagentTabIdFor`` in ``media/main.js``; ``task`` stands in
        for a missing parent), and the daemon replays it under the
        same id, so that id is derived here: a sub-agent that fans out
        right away — before any client's ``resumeSession`` for its tab
        has arrived — has no viewer registered yet, and parenting its
        children under the synthetic id would keep every surface from
        opening their tabs.  Once viewers ARE registered in the
        printer's fan-out registry they are authoritative, for a
        top-level agent as much as for a sub-agent: the registry lists
        the OPEN tabs showing this agent's task (a closed tab is
        unsubscribed at once, see ``_drop_tab_state``), so a chat the
        user closed while it ran and reopened from history under
        another tab id parents later spawns under that new tab — the
        one every surface shows — and a sub-agent of such a chat is
        addressed as ``{new_tab}__sub_{task_id}``.  A sub-agent's own
        synthetic id is never a candidate (a ``run_agent`` dispatch
        registers it as a subscriber too, see ``subscribe_tab``).

        Returns:
            The tab id, or ``""`` when running headless.
        """
        tab_id = self._tab_id
        info = self._subagent_info
        own_task_id = _persisted_task_id(self)
        if not own_task_id:
            return tab_id
        if info is None:
            own = tab_id
        else:
            parent_tab_id = str(info.get("parent_tab_id") or "") or "task"
            own = f"{parent_tab_id}__sub_{own_task_id}"
        viewer_ids = sorted(
            v for v in _viewer_tab_ids(self.printer, own_task_id)
            if v != tab_id or info is None
        )
        if not viewer_ids or own in viewer_ids:
            return own
        return viewer_ids[0]

    def _executor_step(self) -> int:
        """Return the step count of the in-flight executor session (0 when none is).

        The number the model sees in its step footers; the Read dedupe
        notes of the host and container tools cite it.
        """
        return _executor_usage(self)[2]

    def _docker_bash(
        self,
        command: str,
        description: str,
        timeout_seconds: int = 30,
        max_output_chars: int = DEFAULT_CONFIG.tool_output_default_chars,
        until: str = "",
        poll_seconds: float = 5.0,
    ) -> str:
        """Run *command* in the task's container, honouring both limits.

        ``DockerManager.Bash`` honours a timeout and truncates its
        output; both are forwarded so the model can raise the
        30-second cap for a slow build or ask for more than the
        default slice of a large output — the limits the non-docker
        ``UsefulTools.Bash`` exposes.  The ``until`` wait is forwarded
        as well.

        Args:
            command: The bash command to run.
            description: A brief description of the command.
            timeout_seconds: Timeout in seconds for the command.
            max_output_chars: Maximum characters in output before truncation.
            until: A regular expression the command is re-run every
                ``poll_seconds`` until its output matches (see the tool).
            poll_seconds: Seconds between two runs with ``until``.

        Returns:
            The output of the command.

        Raises:
            KISSError: If no docker manager is attached to this agent.
        """
        if self.docker_manager is None:
            raise KISSError("Docker manager not initialized")
        text: str = self.docker_manager.Bash(
            command, description, timeout_seconds, max_output_chars,
            until=until, poll_seconds=poll_seconds,
        )
        return text

    def _tool_profile(self, task: str) -> str:
        """Return the tool profile this agent runs with.

        A profile :meth:`run` was given (``_tool_profile_name``, stored
        canonical) wins.  Otherwise a reviewer
        sub-agent gets the reduced ``review``
        profile when ``DEFAULT_CONFIG.tool_profiles`` is on and its task
        does not ask for changes (:func:`is_implementation_task`), and
        everything else gets ``full``.

        Args:
            task: The task text to judge, arguments filled in and
                without the chat history a chat agent puts before it;
                ``""`` when there is no task yet (:meth:`_get_tools`
                called before any run).

        Returns:
            A :data:`TOOL_PROFILES` key or a ``+``-joined composite of
            keys (see :func:`resolve_tool_profile`).
        """
        if self._tool_profile_name:
            return self._tool_profile_name
        if (
            DEFAULT_CONFIG.tool_profiles
            and self._is_reviewer_subagent()
            and not is_implementation_task(task)
        ):
            return "review"
        return "full"

    def _get_tools(self, taken_names: Iterable[str] = ()) -> list:
        """Build tool list, using DockerTools when docker_manager is active.

        Must be called after docker_manager is set up (i.e., from perform_task,
        not from run() before super().run()).

        The list is cut down to the profile ``run()`` decided
        (``_run_profile``; a direct call before any run decides now with
        :meth:`_tool_profile`), resolved by :func:`resolve_tool_profile`
        so composites such as ``shell+edit+browser`` work: the browser,
        skill, MCP, channel-dispatch and fan-out tools are built only
        where the profile names them, so a ``review`` or ``shell``
        sub-agent's every step carries only the schemas it can use.

        Args:
            taken_names: Names of the tools the run adds beyond the
                built-ins (the caller's and the inherited ones); a
                synthesized MCP tool name among them, or among the
                built-ins actually built, gets a numeric suffix.
        """
        allowed = resolve_tool_profile(self._run_profile or self._tool_profile(""))

        def _stream(text: str) -> None:
            if self.printer:
                self.printer.print(text, type="bash_stream")

        def ask_user_question(question: str) -> str:
            """Ask the user a question and wait for their typed response.

            Use when the agent needs clarification, confirmation, or additional
            information from the user in the middle of a task. The user sees
            the question in the chat window, types their answer, and clicks
            "I'm Done". The agent blocks until the answer is provided.

            Args:
                question: The question to display to the user.

            Returns:
                The user's typed response text.
            """
            from kiss.agents.sorcar import cron_agent

            if cron_agent.is_unattended(self):
                # A cron run (or its sub-task) has no one to answer; a
                # blocked question would only stall until the timeout.
                return (
                    "Error: this task runs unattended (scheduled automation) and "
                    "nobody can answer. Do not ask again: proceed on the most "
                    "reasonable assumption, or report the blocker in your final "
                    "summary and finish."
                )
            if self._ask_user_question_callback is not None:
                return str(self._ask_user_question_callback(question))
            return "(ask_user_question not available in this environment)"

        def talk(language: str, text: str, emotion: str = "") -> str:
            """Speak text aloud to the user through their device speakers.

            Broadcasts a text-to-speech request to every client tab open
            for the running task (across all connected devices); each
            client plays the text on its default speaker system using
            the given language's voice.  Use this to respond aloud when
            the user speaks to the running task.

            Write *text* the way a warm, engaged human actually talks —
            NEVER like a robot reading a report.  Use contractions
            ("I'm", "let's", "that's"), short varied sentences, and
            natural interjections ("Alright,", "Oh nice —", "Hmm,",
            "Okay, so...").  Punctuation drives the delivery: questions
            rise, exclamations add energy, an ellipsis trails off, and
            sentence breaks become natural breathing pauses.  Pick an
            *emotion* that matches the vibe of the moment instead of
            leaving it flat.

            Args:
                language: BCP-47 language tag for the speech voice
                    (e.g. "en-US", "es", "fr-FR").
                text: The text to synthesize and play aloud, written in
                    a natural, conversational, emotionally expressive
                    style (contractions, interjections, punctuation).
                emotion: Optional vibe for the delivery; the client
                    shapes speech rate and pitch to match.  One of
                    "cheerful", "excited", "playful", "curious", "warm",
                    "proud", "calm", "empathetic", "reassuring",
                    "apologetic", "serious", or "sad".  Empty means
                    neutral (the client may still infer a vibe from the
                    punctuation and wording of *text*).

            Returns:
                A confirmation message, or a note that audio playback is
                unavailable in this environment.
            """
            broadcast = getattr(self.printer, "broadcast", None)
            if not callable(broadcast):
                return "(talk not available in this environment)"
            payload: dict[str, Any] = {
                "type": "talk",
                "language": language,
                "text": text,
                "emotion": emotion,
                "talkId": uuid.uuid4().hex,
            }
            from kiss.core.speech_synthesis import synthesize_talk_audio

            tts_usage: dict[str, Any] = {}
            binding = side_call_binding(self)
            try:
                # None on every synthesis failure: talk degrades to text.
                synthesized = synthesize_talk_audio(
                    text, language, emotion, usage_out=tts_usage,
                )
            finally:
                # Also on a Stop (KeyboardInterrupt) that unwinds through
                # here: the synthesis already banked its spend in
                # ``tts_usage`` and the task must still pay for it.
                _attribute_tts_usage(self, tts_usage, binding)
            if synthesized:
                payload["audioB64"], payload["audioMime"] = synthesized
            broadcast(payload)
            return f"Spoke to the user in language {language!r}."

        if self.docker_manager:
            from kiss.agents.sorcar.docker_tools import DockerTools

            docker_tools = DockerTools(
                self._docker_bash, self.docker_manager.read_bytes, step_count=self._executor_step,
            )
            self.docker_manager.stop_event = self._stop_event
            jobs = self._container_jobs
            # The Read dedupe assumes an earlier output is still in the
            # model's context; the executor calls this when it is not.
            self.context_reset_hook = docker_tools.reset_reads

            def Bash(  # noqa: N802
                command: str,
                description: str,
                timeout_seconds: int = 30,
                max_output_chars: int = DEFAULT_CONFIG.tool_output_default_chars,
                background: bool = False,
                on_timeout: str = "kill",
                until: str = "",
                poll_seconds: float = 5.0,
            ) -> str:
                """Runs a bash command in the task's container and returns its output.

                The command starts in the container's working directory;
                in a container kiss started that is the task's work dir,
                bind-mounted at its host path.  A foreground ``sleep N``
                longer than ``timeout_seconds`` is refused; while a
                background job of this task is running, a long sleep
                waits on that job instead.

                Args:
                    command: The bash command to run.
                    description: A brief description of the command.
                    timeout_seconds: Timeout in seconds for the command.
                    max_output_chars: Maximum characters in output before truncation.
                    background: Start the command as a detached background
                        job and return its job id immediately; follow it
                        with ``bash_job`` (wait until it exits or its log
                        matches a regex, tail, kill).
                    on_timeout: ``"kill"`` (default) kills the command at
                        the deadline and returns what it printed;
                        ``"background"`` starts the command as a background
                        job up front and waits ``timeout_seconds`` for it,
                        so a command that outlives the deadline keeps
                        running and is followed with ``bash_job``.
                    until: A regular expression: when given, the command
                        (a cheap read-only check such as ``grep DONE
                        build.log; tail -3 build.log``) is re-run every
                        ``poll_seconds`` until its output matches or
                        ``timeout_seconds`` elapse, in this one call, so a
                        wait for a file, a port or a log line costs one turn
                        however long it takes.  The result is the last run's
                        output plus one line saying whether it matched and
                        after how many runs and seconds.  Not with
                        ``background`` (wait on the job with ``bash_job``).
                    poll_seconds: Seconds between two runs with ``until``
                        (at least 1).

                Returns:
                    The output of the command, or the background job's report.
                """
                if background and until:
                    return ("Error: until cannot be combined with background=True; start the job "
                            "and wait on its log with bash_job(job_id, 'wait', until=...).")
                if background:
                    return jobs.start(command)[1]
                if on_timeout not in ("kill", "background"):
                    return (
                        "Error: on_timeout must be \"kill\" or \"background\", "
                        f"got {on_timeout!r}."
                    )
                # The host's rule: a long foreground sleep waits on the
                # running job instead, or is refused past the deadline.
                # The container, or the bridged environment, says which
                # sleep its shell would run.
                refused, note, rest = wait_instead_of_sleep(
                    command, timeout_seconds, jobs.last_running, jobs.wait,
                    self.docker_manager.sleep_probe,
                )
                if refused is not None:
                    return refused
                # The note follows the result, as on the host: the result's
                # head is what the readers of a job's report parse.  An ``until``
                # poll wins over ``on_timeout="background"``, as on the host.
                if on_timeout == "background" and not until:
                    job_id, started = jobs.start(rest)
                    if job_id is None:
                        return started + note
                    return jobs.bash_job(
                        job_id, "wait", timeout_seconds, 50, max_output_chars,
                    ) + note
                return self._docker_bash(
                    rest, description, timeout_seconds, max_output_chars, until, poll_seconds,
                ) + note

            tools: list = [
                Bash, jobs.bash_job, self.docker_manager.run_commands_parallel,
                docker_tools.Read, docker_tools.Edit, docker_tools.Write,
            ]
        else:
            useful_tools = UsefulTools(
                stream_callback=_stream,
                stop_event=self._stop_event,
                work_dir=self.work_dir,
                jobs=self._background_jobs,
                private_dir=self._private_dir,
                scratch_dir=self._host_scratch_dir(),
            )
            # The Write/Edit a shell rewrite stands for is made through
            # this agent's tool path (ToolRedirect), not by Bash itself;
            # perform_task turns this off for a run without those tools.
            useful_tools.redirect = True
            useful_tools.current_step = self._executor_step
            # A Bash(until=) poll or a bash_job wait ends early once every
            # sub-agent job of this agent has finished with its result
            # unread: what it waits for can only be a child's leftovers.
            useful_tools.idle_children = functools.partial(unread_results_note, self)
            self._useful_tools = useful_tools
            tools = [
                useful_tools.Bash, useful_tools.bash_job,
                useful_tools.run_commands_parallel,
                useful_tools.Read, useful_tools.Edit, useful_tools.Write,
            ]
            # A guest's run edits the tree in place: the worktree and
            # checkpoint tools copy, replace and delete files inside the
            # daemon, in folders the guest's programs write, where a
            # symbolic link put in their way leads to a file of the owner.
            if not guest.active():
                if self._subagent_info is None:
                    # A sub-agent edits its caller's tree in place: its rollback
                    # would also undo the caller's and its siblings' work.
                    tools.extend([useful_tools.checkpoint, useful_tools.rollback])
                tools.extend([self.create_worktree, self.commit_and_merge])
            # The Read dedupe assumes an earlier output is still in the
            # model's context; the executor calls this when it is not.
            self.context_reset_hook = useful_tools.forget_reads
        if (
            (allowed is None or allowed & BROWSER_TOOL_NAMES)
            and self._use_web_tools
        ):
            # Sub-agents run concurrently, so they get a throwaway profile
            # instead of contending for the shared profile's Chromium lock.
            self.web_use_tool = WebUseTool(
                work_dir=self.work_dir,
                ephemeral=self._subagent_info is not None,
                live_browser=self._live_browser,
                scratch_dir=self._host_scratch_dir(),
            )
            tools.extend(self.web_use_tool.get_tools())
        def number_of_cores() -> int:
            """Return the number of CPU cores available on the current machine.

            Useful for choosing how many splits to give
            ``run_commands_parallel`` (``max_workers``) or how many
            tasks to fan out at once.

            Returns:
                The number of CPU cores available to the process,
                falling back to ``1`` when it cannot be determined.
            """
            return os.process_cpu_count() or 1

        def set_model(model_name: str) -> str:
            """Change only this running agent's LLM model dynamically.

            The tabs watching this task show the new model in their
            picker for as long as the task runs, then revert to the
            user's own choice.  The switch is display-only: it changes
            neither the model picked in a tab nor any default model.

            Args:
                model_name: New LLM model name (for example
                    ``"gpt-5.5"``, ``"claude-sonnet-4-8"``,
                    ``"gemini-3.5-flash"``, or a Claude or GPT model on
                    Amazon Bedrock as ``"bedrock/<Bedrock model id>"``).

            Returns:
                A human-readable confirmation string describing the
                change (or a "no change" message when the requested
                model is already active).
            """
            if task_model_pinned():
                return (
                    f"Refused: this daemon pins every task to its model, {self.model_name}; "
                    "continue with it."
                )
            target = self._current_executor
            old_model = getattr(target, "model", None)
            if target is None or old_model is None:
                self.model_name = model_name
                self._show_model_in_picker(model_name)
                return (
                    f"Model deferred-changed to {model_name} "
                    "(no live model yet)."
                )
            if old_model.model_name == model_name:
                return f"Model is already {model_name}; no change."

            new_config: dict[str, Any] = dict(old_model.model_config or {})
            # The effort the old adapter's constructor defaulted, as that
            # adapter recorded it (the registry the default came from may
            # have dropped the model since): a default effort is dropped
            # (the new model gets its own), an explicit one is kept, an
            # explicit ``None`` included.
            default_effort = getattr(old_model, "default_reasoning_effort", None)
            if default_effort is not None and new_config.get("reasoning_effort") == default_effort:
                del new_config["reasoning_effort"]
            _sanitize_model_config_for_switch(
                new_config, old_model.model_name, model_name,
            )
            old_base_url = _endpoint_url(old_model)
            old_api_key = getattr(old_model, "api_key", None)
            # One reading: the model is built by the entry its endpoint is taken from.
            registered = _read_my_models()
            custom = custom_model_config(model_name, registered)
            if custom or self._model_owns_endpoint:
                # A settings-panel custom model (a ``MY_MODELS.json`` entry
                # with its own endpoint) runs against THAT endpoint, as the
                # task runner starts it.  The endpoint, key and headers are
                # the model's own, not the run's, so a different model never
                # inherits them (as a sub-agent does not: see
                # ``agent_dispatch._parent_model_config``) and the native
                # same-family key carry-over below does not apply.  Whether
                # the old model runs on its own endpoint is what the run
                # recorded, not what the registry says now: its entry may
                # have been deleted, or one added under its name, since.
                for key in ("base_url", "api_key", "extra_headers"):
                    new_config.pop(key, None)
                new_config.update(custom or {})
                old_base_url = old_api_key = None
            if old_base_url and "base_url" not in new_config:
                normalized = old_base_url.rstrip("/")
                if normalized in _FACTORY_DEFAULT_BASE_URLS:
                    # Standard provider endpoint: preserve routing (and
                    # crucially the possibly task-specific api_key) only
                    # when the target model routes to the SAME provider
                    # default — otherwise the factory would silently
                    # replace a per-task key with the process-global one.
                    target_provider = _match_openai_compatible_provider(
                        _strip_provider_prefix(model_name)
                    )
                    preserve = (
                        target_provider is not None
                        and target_provider.base_url.rstrip("/") == normalized
                    )
                else:
                    # Custom endpoint: always carry it (and its key) over.
                    preserve = True
                if preserve:
                    new_config["base_url"] = old_base_url
                    if old_api_key is not None:
                        new_config["api_key"] = old_api_key
            if _endpoint_of(old_model.model_name, _endpoint_url(old_model)) != (
                _endpoint_of(model_name, new_config.get("base_url"))
            ):
                # Another endpoint.  An explicit ``use_responses_api`` (it
                # forces or forbids /responses, which not every endpoint
                # serves) and the ``extra_headers`` (credentials among
                # them) were given for the old one: they stay only on it,
                # whatever the two models are named.  A custom model's
                # headers are its own (set above).
                new_config.pop("use_responses_api", None)
                if not custom:
                    new_config.pop("extra_headers", None)
            new_model = _model_factory(
                model_name,
                model_config=new_config or None,
                token_callback=old_model.token_callback,
                thinking_callback=old_model.thinking_callback,
                registered=registered,
            )
            old_family = _model_family(old_model.model_name)
            if (
                old_api_key
                and old_family in ("gemini", "anthropic")
                and old_family == _model_family(model_name)
                and getattr(old_model, "bedrock", False) == getattr(new_model, "bedrock", False)
                and hasattr(new_model, "api_key")
            ):
                # Native same-provider switch (Gemini→Gemini,
                # Claude→Claude): the factory always injects the
                # process-global key, which would silently replace a
                # task-specific one.  Both native adapters build their
                # SDK client from self.api_key inside initialize(), so
                # overriding BEFORE initialize() routes requests with
                # the task's credential.  setattr: the attribute lives
                # on the concrete adapters, not the Model base class
                # (the hasattr guard above ensures it exists).  Claude
                # direct and Claude on Bedrock are one family (same
                # conversation and config) but different credentials
                # (Anthropic key vs Bedrock token): the adapter's
                # ``bedrock`` flag must match too, or the Anthropic key
                # would be sent to Bedrock and vice versa.
                setattr(new_model, "api_key", old_api_key)  # noqa: B010
            new_model.initialize("")
            previous_name = old_model.model_name
            target.switch_model(new_model, model_name, new_config or None)
            # The next session's executor (a continuation, the summarizer)
            # is built from ``self.model_config`` (``_executor_model_config``),
            # so it keeps the routing computed above — the endpoint, key
            # and headers, which the factory strips from the adapter's own
            # ``model_config`` — rather than sending the new name to the
            # launch endpoint.  The executor's per-session defaults
            # (``work_dir``, the first session's ``system_instruction``)
            # are not frozen in unless the launch config set them.
            launch_config = self.model_config or {}
            self._store_model_switch(model_name, bool(custom), {
                key: value for key, value in new_config.items()
                if key in launch_config or key not in ("work_dir", "system_instruction")
            })
            self._show_model_in_picker(model_name)
            return f"Model changed from {previous_name} to {model_name}."

        if self._memory_tools is not None:
            tools.extend(self._memory_tools.tools())
        if allowed is None or "skill" in allowed:
            work_dir = self.work_dir or "."
            if self._skill_probe is not None and self._skill_probe[0] == work_dir:
                skill_tool = self._skill_probe[1]
            else:
                skill_tool = make_skill_tool(work_dir, self)
            if skill_tool is not None:
                tools.append(skill_tool)
        if allowed is None or allowed & MCP_AUTH_TOOL_NAMES:
            try:
                from kiss.agents.sorcar.mcp_oauth import make_mcp_auth_tools

                tools.extend(make_mcp_auth_tools(self.work_dir or "."))
            except Exception:
                logger.warning("MCP sign-in tool setup failed", exc_info=True)
        if self._app_tools is not None:
            # Every app the user is signed in to, behind two tools: the
            # apps' own tools are looked up when the task needs one, so
            # no run carries their definitions.  Building the pair looks
            # at no app; a profile without the ``apps`` group drops it below.
            tools.extend(self._app_tools())
        if allowed is None or "run_agent" in allowed:
            # Scheduled automations (cron) are not a built-in tool: the
            # agent dispatches them via run_agent(agent="cron", ...), which
            # runs kiss.agents.sorcar.cron_agent as a SEA.  Passing
            # self makes each dispatched sub-task's cost/tokens/steps fold
            # into THIS task's accounting, so the end-of-task cost shown
            # to the user includes run_agent sub-tasks.
            tools.append(make_run_agent_tool(self.work_dir or "", self))
            tools.append(make_agent_job_tool(self))
        tools.append(ask_user_question)
        tools.append(talk)
        # Replaces the agent's model, so it must run between turns, never
        # natively inside one (``KISSAgent._native_tools_exposed``).
        set_model.runs_between_turns = True  # type: ignore[attr-defined]
        tools.append(set_model)
        # Typed classification / routing / scoring through OpenRouter's
        # decisions endpoint (Jev).  Offered only when the
        # ``classify_with_decisions`` config key is on and it can
        # actually run: an OpenRouter key is configured and
        # the catalog has the model, otherwise every call would fail and
        # the tool would only cost prompt tokens.  Its spend folds into
        # this task's accounting like ``talk``'s synthesis.
        if decisions_tool_available():
            tools.append(make_decide_tool(self))
        # No-op tool letting the model periodically condense its recent
        # activity.  Chat-page runs react to the persisted
        # ``tool_call`` event by nesting and collapsing the preceding
        # event panels (see ``media/main.js``); outside a chat page the
        # call is a harmless no-op.  The every-10-steps cadence is
        # enforced by the SEA root layer (``BaseSea.tool_call_hook``,
        # ``SUMMARY_DUE_NOTE``); a run without a SEA relies on the
        # SYSTEM.md rule alone.  Not built with the settings panel's
        # "Show/hide summaries" off: the run's prompt then asks for no
        # summary either (``without_summary_rules``), and the root
        # layer, which finds no tool, owes none.  The same holds for a
        # run whose summaries the harness writes (``_summary_writer``).
        if self._summaries and not self._summary_writer:
            tools.append(summary)
        if self._is_parallel and (allowed is None or "run_parallel" in allowed):
            tools.append(make_run_parallel_tool(self.work_dir or "", self))
            tools.append(number_of_cores)
        if allowed is not None:
            tools = [tool for tool in tools if tool.__name__ in allowed]
        # The MCP servers' tools carry server-specific names, so they
        # are kept as a block, unfiltered, wherever the profile names
        # the sign-in pair (the ``mcp`` group).  Built last, so a
        # synthesized name is checked against the run's real toolset
        # (plus the static built-in list, which keeps the names stable
        # across profiles and covers ``finish``, added by the executor).
        # A profile that names the skills and not the ``mcp`` group gets
        # one tool of the block and no server: the one that says which
        # skills of the folder were refused (``refused_project_files``).
        if allowed is None or allowed & (MCP_AUTH_TOOL_NAMES | {"skill"}):
            try:
                from kiss.agents.sorcar.mcp_servers import _RESERVED_TOOL_NAMES, make_mcp_tools

                taken = {tool.__name__ for tool in tools} | set(taken_names)
                tools.extend(make_mcp_tools(
                    self.work_dir or ".", taken | _RESERVED_TOOL_NAMES,
                    servers=allowed is None or bool(allowed & MCP_AUTH_TOOL_NAMES),
                ))
            except Exception:
                logger.warning("MCP tool setup failed", exc_info=True)
        return tools

    @locked(MODEL_SWITCH_LOCK)
    def _store_model_switch(
        self, model_name: str, owns_endpoint: bool, model_config: dict[str, Any] | None,
    ) -> None:
        """Store the model the agent goes on with, its endpoint record and its configuration.

        The model ``set_model`` switched to, or the one a task starts on
        (``ChatSorcarAgent.run``, before the task's row exists).
        In one hold of ``MODEL_SWITCH_LOCK``: a sub-task started on another
        thread (a background ``run_agent`` job, a task update, a merge)
        reads the three under the same lock, so it never takes one
        model's name with the other's endpoint.
        """
        self.model_name = model_name
        self._model_owns_endpoint = owns_endpoint
        self.model_config = model_config

    def _show_model_in_picker(self, model_name: str) -> None:
        """Display *model_name* in the picker of every tab watching this task.

        The override lasts only while the task runs — the daemon puts
        the user's own pick back when the task ends — so this is purely
        a live view of what the agent is running right now.  Purely
        cosmetic, hence best-effort: printers without the capability
        (plain console runs) and transport errors are ignored rather
        than allowed to fail the ``set_model`` tool call.

        The printer resolves the watching tabs itself via its
        transient all-watching-tabs primitive
        (``JsonPrinter._transient_targets``, shared with
        ``broadcast_transient``); the agent only supplies its ids —
        ``_last_task_id`` keeps the fan-out working when the call is
        made off the run thread or near teardown, after the printer's
        thread-local task id has been cleared.  The model pick goes
        through ``broadcast_agent_model_pick`` rather than the plain
        primitive because the printer must also remember each target
        for ``restore_model_pick``.

        Args:
            model_name: The model the agent just switched to.
        """
        show = getattr(self.printer, "broadcast_agent_model_pick", None)
        if not callable(show):
            return
        try:
            show(model_name, self._tab_id, _persisted_task_id(self) or None)
        except Exception:
            logger.warning("model picker update failed", exc_info=True)

    def perform_task(
        self,
        tools: list,
        attachments: list | None = None,
    ) -> str:
        """Execute the task, building docker-aware tools after docker_manager is set.

        Args:
            tools: Extra tools passed by the caller (from run(tools=...)).
            attachments: Optional file attachments for the initial prompt.

        Returns:
            YAML string with 'success' and 'summary' keys.
        """
        # ``run(append_basic_tools=False)`` strips the agent down to
        # ``finish`` (added by ``RelentlessAgent.perform_task``) plus
        # the caller's *tools*: the built-in toolset is never built, so
        # no web profile, MCP server, or run_agent/run_parallel wiring
        # is set up either.
        extra_names = {tool.__name__ for tool in [*tools, *self._inherited_tools]}
        built_in = self._get_tools(extra_names) if self._append_basic_tools else []
        # Tools inherited from the dispatching task come last, and only
        # under names this run does not have yet (the caller may lack a
        # built-in this run has, e.g. ``number_of_cores`` without
        # ``is_parallel``).  Everything after the built-ins is this
        # run's effective extra toolset — what ITS ``run_agent``
        # sub-tasks inherit in turn.
        extra = list(tools)
        names = {tool.__name__ for tool in built_in + extra}
        for tool in self._inherited_tools:
            if tool.__name__ not in names:
                extra.append(tool)
                names.add(tool.__name__)
        if self._summary_writer:
            # The harness writes the summaries (:class:`StepSummaries`):
            # the run has no ``summary`` tool, a caller's or a parent's
            # no more than a built-in one, so the SEA's ``tools()`` finds
            # none to ask calls of.
            extra = _without_summary_tool(extra)
        all_tools = built_in + extra
        if self._tools_hook is not None:
            # The SEA's ``tools()`` sees the whole toolset and returns
            # the run's.  Of two tools with one name (the SEA adding a
            # tool its parent, running the same SEA, passed down) the
            # later one, the SEA's own, stands.  Whatever it kept or
            # added beyond the built-ins is what this run's sub-tasks
            # inherit.
            # What a guest's SEA connects to while it builds its tools is a
            # public address (a connector's agent is made here).
            with guard_proxy.guarded_for_guest():
                by_name = {tool.__name__: tool for tool in self._tools_hook(all_tools)}
            all_tools = list(by_name.values())
            if self._summary_writer:
                # Nor one the hook itself added.
                all_tools = _without_summary_tool(all_tools)
            extra = [tool for tool in all_tools if tool not in built_in]
        self._extra_tools = extra
        self._run_tool_names = frozenset(tool.__name__ for tool in all_tools)
        if self._useful_tools is not None:
            # A shell rewrite is redirected to the Write/Edit it stands
            # for only when this run has those tools to make: a profile
            # without them (bash, shell, review) or a SEA ``tools()``
            # that dropped them keeps the tool applying the rewrite.
            self._useful_tools.redirect = {"Write", "Edit"} <= self._run_tool_names
        # Always install the steering hooks: they are self-guarding
        # no-ops when no follow-up channel exists (a printer without
        # the duck-typed ``drain_pending_user_messages`` bridge), and
        # the server UI's printer bridge must be drained when present.
        self.pre_step_hook = self._drain_pending_user_messages
        self.tool_call_guard = self._guard_tool_call
        self.helper_charge_hook = self._file_helper_charge
        self.late_helper_charge_hook = functools.partial(
            self._charge_late_helper_call, side_call_binding(self)
        )
        self._live_jobs_finish_gate_used = False
        self._live_jobs_merge_gate_used = False
        in_container = isinstance(self.docker_manager, DockerManager)
        try:
            if in_container and self._subagent_info is not None:
                # A sub-agent's private folder is made where its commands
                # run: in the container.
                self.docker_manager.make_private_dir()
            return super().perform_task(all_tools, attachments=attachments)
        finally:
            if in_container:
                self.docker_manager.remove_private_dir()

    def _reset(
        self,
        model_name: str | None,
        max_sub_sessions: int | None,
        max_steps: int | None,
        max_budget: float | None,
        work_dir: str | None,
        docker_image: str | None,
        printer: Printer | None = None,
        verbose: bool | None = None,
        model_config: dict[str, Any] | None = None,
    ) -> None:
        # :meth:`run` resolved the model once for the whole run; a
        # direct ``RelentlessAgent.run`` call (tests) resolves here.
        self._launch_model_name = self._resolve_model_name(model_name)
        # Decided once, by the read that configured the run (the launcher's
        # when it said, else this one): the settings panel may delete the
        # model's registry entry, or add one, at any time after it.
        stated, self._launch_owns_endpoint = self._launch_owns_endpoint, None
        self._model_owns_endpoint = (
            bool(custom_model_config(self._launch_model_name)) if stated is None else stated
        )
        super()._reset(
            model_name=self._launch_model_name,
            max_sub_sessions=max_sub_sessions,
            max_steps=max_steps,
            max_budget=max_budget,
            work_dir=work_dir or ".",
            docker_image=docker_image,
            printer=printer,
            verbose=verbose if verbose is not None else False,
            model_config=model_config,
        )
        # The usage epoch is the run's from here on, so the classifier's
        # spend counts against the budget from the first session.
        self._bank_classifier_spend()

    @staticmethod
    def _resolve_model_name(model_name: str | None) -> str:
        """The model a run asked to use *model_name* actually runs with.

        The caller's model, else the default model, by the chain the
        daemon uses
        (:func:`~kiss.agents.sorcar.persistence._load_default_model`).
        The fallback re-reads the user's config, which another thread
        (a settings save) may change at any time, so a run resolves it
        ONCE — :meth:`run` stores the result in ``_launch_model_name``
        and passes it to the classifier, the memory-root gate and
        ``_reset`` — and ``ChatSorcarAgent.run``, which records the
        run's settings before :meth:`run` executes, resolves first and
        passes the result down as *model_name*.

        The default may name a model-picker SEA (``autorouter``,
        ``bestrouter``; :func:`kiss.agents.sorcar.sea_commands.model_seas`),
        which is not a model: the daemon resolves it into a SEA run
        before any agent sees it, and a run launched without the daemon
        cannot route, so here it counts as no default at all.

        Args:
            model_name: The caller-supplied model name, possibly None.

        Returns:
            The resolved model name.
        """
        if model_name:
            return model_name
        default = _load_default_model()
        return get_default_model() if default in model_seas(default) else default

    def _framework_instructions(self) -> str:
        """The framework's additions, asking for no ``summary`` call the harness makes itself.

        The user's ``AGENTS.md`` is among them and may restate the rule
        of ``SYSTEM.md``: with a :class:`StepSummaries` writing the
        summaries the run has no such tool, so the prompt as sent states
        the rule nowhere (:func:`without_summary_rules`).

        Returns:
            The text to append after the caller's system prompt.
        """
        instructions = super()._framework_instructions()
        return without_summary_rules(instructions) if self._summary_writer else instructions

    def _system_prompt_task_settings(self) -> dict[str, str]:
        """Extend the base settings with this agent's parallel mode, scratch dir and Python.

        Returns:
            The base label → value pairs plus "Parallel mode", "Scratch
            dir" and, when the commands run on this machine (no
            container) and a Python is found, "Interpreter": a fixer and
            its reviewer then name the same one (see
            :mod:`kiss.agents.sorcar.project_interpreter`).
        """
        settings = super()._system_prompt_task_settings()
        settings["Parallel mode"] = (
            "parallel" if self._is_parallel else "sequential"
        )
        settings["Scratch dir"] = self._scratch_dir()
        interpreter = "" if self.docker_image else project_interpreter(self.work_dir)
        if interpreter:
            settings["Interpreter"] = interpreter
        missing = [] if self.docker_image else _missing_commands()
        if missing:
            settings["Commands not on PATH"] = ", ".join(missing)
        return settings

    def _task_settings_section(self) -> str:
        """Extend the section with the file open in the user's editor.

        With the ``order`` cache lever on (``Config.cache_prompt_order``)
        the file is named here, behind everything tasks share, instead of
        in the shared prefix.  Its path is written as it is, not collapsed
        to single spaces like the settings: the model opens the file by
        that name.

        Returns:
            The formatted section.
        """
        section = super()._task_settings_section()
        if self._editor_file and DEFAULT_CONFIG.cache_prompt_order:
            section += f"- File open in the editor: {self._editor_file}\n"
        return section

    def _scratch_dir(self) -> str:
        """The task's scratch directory as the system prompt names it.

        A folder of ``kiss-tmp`` in the temp directory of the machine or
        the container the tools run in, never in the work tree: on this
        machine :meth:`_host_scratch_dir`; in a container the private
        folder made there for a sub-agent, else the task's folder
        (:meth:`_scratch_name`) of
        :data:`~kiss.core.kiss_tmp.CONTAINER_TMP_DIR`, which is also what
        a sub-agent gets for which no private folder was made there: its
        container's ``/tmp`` is not writable, or its commands run through
        an exec bridge, which makes none.
        """
        if not self.docker_image:
            return self._host_scratch_dir()
        folder = getattr(self.docker_manager, "private_dir", None)
        return f"{folder}/" if folder else f"{CONTAINER_TMP_DIR}/{self._scratch_name()}"

    def _host_scratch_dir(self) -> str:
        """The task's scratch directory on this machine, in POSIX form with a trailing slash.

        A sub-agent's is its private folder; any other task's is its
        folder (:meth:`_scratch_name`) of the agents' temp directory
        (:func:`~kiss.core.kiss_tmp.kiss_tmp_dir`), made by whoever
        writes to it first.  The tools that run on this machine keep
        their own files there, the browser's in a container run too.
        """
        if self._private_dir:
            return f"{Path(self._private_dir).as_posix()}/"
        return f"{kiss_tmp_dir().as_posix()}/{self._scratch_name()}"

    def _scratch_name(self) -> str:
        """The task's folder in the agents' temp directory, with its trailing slash.

        A run without a task id (no chat) scratches in the temp directory
        itself (``""``); ``ChatSorcarAgent`` narrows this to ``<task-id>/``.
        """
        return ""

    def _reset_task_classification(self) -> None:
        """Forget the classification state of the run that just ended.

        Called by :meth:`_fold_classifier_usage` in :meth:`run`'s
        cleanup (and by :meth:`classify_task_for_run` before it seeds a
        new verdict) so a stale verdict never leaks into the next task
        on a reused agent instance.  Unfolded classifier spend is
        dropped with the verdict: folding it into an unrelated later
        run would corrupt that run's accounting worse than losing the
        (≤ classifier-cap) telemetry.

        A verdict pre-seeded by :meth:`classify_task_for_run` survives:
        the external driver established it for the current submission,
        and internal resets (one per subtask run) must not discard it.
        """
        if self._classification_preseeded:
            return
        self._classification_attempted = False
        self._task_classification = None
        self._classifier_spend = None

    def classify_task_for_run(
        self,
        model_name: str | None,
        task: str,
        model_config: dict[str, Any] | None = None,
        enabled: bool | None = None,
        tool_profile: str | None = None,
        append_basic_tools: bool = True,
        base_system_prompt: str = "",
    ) -> TaskClassification | None:
        """Classify *task* now and pre-seed the verdict for coming runs.

        For external drivers that classify BEFORE calling :meth:`run`
        (the server's task runner shows a "Classifying task…" phase).
        The pre-seeded verdict is then reused by the run itself (system
        prompt selection) and by every later subtask of the same
        submission, so the driver and the agent can never disagree.
        The seed lasts until the next ``classify_task_for_run`` call on
        this agent.

        A driver that describes the run (*tool_profile* given) gets the
        run's own gate: when the verdict cannot choose the prompt
        (:func:`classification_chooses_prompt`, asked with the profile
        the run will have: the one named, or the one inferred for a
        reviewer's child) the seed is made without a model call.

        Args:
            model_name: The model the run will use, possibly None.
            task: The (already substituted) task prompt about to run.
            model_config: The model configuration the run will use.
            enabled: Per-run override of the persisted
                ``classify_tasks`` setting — the ``classifyTasks`` wire
                field of the ``run`` command (the *auto_classify*
                parameter of :func:`kiss.server.sorcar.run`).  ``True``
                forces classification on, ``False`` skips it (the run
                then behaves exactly as it would without a
                classifier), and ``None`` (the default) follows the
                config.  The ``KISS_DISABLE_TASK_CLASSIFIER``
                environment kill switch wins over any override.
            tool_profile: The run's *tool_profile*, as :meth:`run` takes
                it (``""`` when it names none); recorded as the run's.
                ``None`` (the caller does not describe the run) leaves
                the pre-seed ungated: *enabled* alone decides.
            append_basic_tools: The run's *append_basic_tools*.
            base_system_prompt: The run's *base_system_prompt*.

        Returns:
            The task's classification, or ``None`` when classification
            is disabled, failed or could not choose the prompt.

        Raises:
            ValueError: *tool_profile* names an unknown profile, as in
                :meth:`run`.
        """
        self._classification_preseeded = False
        self._reset_task_classification()
        if tool_profile is not None:
            self._tool_profile_name = canonical_tool_profile(tool_profile)
            if not classification_chooses_prompt(
                resolve_tool_profile(self._tool_profile(task)),
                append_basic_tools,
                base_system_prompt,
            ):
                enabled = False
        verdict = self._classify_task_once(
            self._resolve_model_name(model_name), task, model_config, enabled_override=enabled,
        )
        self._classification_preseeded = True
        return verdict

    def _classify_task_once(
        self,
        model_name: str,
        task: str,
        model_config: dict[str, Any] | None,
        enabled_override: bool | None = None,
    ) -> TaskClassification | None:
        """Classify *task* at most once per run and return the verdict.

        The first call per run (see :meth:`_reset_task_classification`)
        performs the classification — when
        :func:`~kiss.agents.sorcar.task_classifier.classification_enabled`
        allows it — with the same resolved model and model config the
        main run will use, and publishes the classifier's spend as one
        ``_classifier_spend`` record for :meth:`_bank_classifier_spend`
        to bank.  Every later call returns the cached verdict, so a
        driver that classified ahead of :meth:`run`
        (:meth:`classify_task_for_run`) and :meth:`run` (system prompt
        selection) share one classification.

        Args:
            model_name: The run's resolved model name (see
                :meth:`_resolve_model_name`).
            task: The task prompt about to run, with its
                ``{placeholder}`` arguments already substituted so the
                classifier sees the prompt the run will actually execute.
            model_config: The caller-supplied model configuration.
            enabled_override: Per-run override of the persisted
                ``classify_tasks`` config key (see
                :meth:`classify_task_for_run`); ``None`` follows the
                config.

        Returns:
            The task's classification, or ``None`` when classification
            is disabled or failed (the run then behaves exactly as it
            would without a classifier).
        """
        if self._classification_attempted:
            return self._task_classification
        self._classification_attempted = True
        if not classification_enabled(enabled_override):
            return None
        outcome = classify_task(
            task=task,
            model_name=model_name,
            model_config=model_config,
        )
        # ONE immutable publication: the retry-stable fold key and the
        # whole spend triple become visible together with a single
        # store, so an injected stop leaves either the complete outcome
        # or no outcome — never a key paired with a zero triple that
        # the mandatory fold would consume and clear (round-6
        # finding 3).  A stop between the model call returning and
        # this store loses the whole outcome, which is the documented
        # all-or-nothing semantics: an unpublished classification was
        # never committed, so nothing partial can leak into totals.
        self._classifier_spend = _ClassifierSpend(
            f"classifier:{uuid.uuid4().hex}",
            outcome.budget_used,
            outcome.tokens_used,
            outcome.steps,
            outcome.charges,
        )
        self._task_classification = outcome.classification
        if outcome.classification is not None:
            logger.info(
                "Task classified: is_simple=%s", outcome.classification.is_simple,
            )
        return self._task_classification

    def _bank_classifier_spend(self) -> _ClassifierSpend | None:
        """Add the pre-run classifier's spend to the run's ledger, once per key.

        The classifier runs before the run's usage epoch stands, so its
        spend waits in ``_classifier_spend``.  :meth:`_reset` banks it
        as soon as the epoch is the run's: the first session's
        allowance, the task-wide budget check and the live usage
        readers then count it like any other spend of the task.
        :meth:`_fold_classifier_usage` banks it again in the run's
        cleanup, for a run that ended before ``_reset``; the record is
        keyed, so the two appends count once (:class:`_UsageEvent`).

        Returns:
            The record banked, ``None`` when there is none.
        """
        spend = self._classifier_spend
        if spend is not None:
            self._attribute_usage(spend.budget, spend.tokens, spend.steps, key=spend.key)
        return spend

    def _fold_classifier_usage(self, task_id: str | None = None) -> None:
        """Settle the pre-run classifier's spend when the run ends.

        Runs from :meth:`run`'s ``finally``: banks the spend of a run
        that ended before ``_reset`` could (:meth:`_bank_classifier_spend`),
        files it under the models that made it, and clears the
        classification state so a reused agent instance starts its next
        run fresh.

        The fold is one :meth:`RelentlessAgent._attribute_usage`
        ledger append: it runs UNCONDITIONALLY on every unwind path,
        including after a stop-injected ``KeyboardInterrupt`` unwound a
        session bank mid-commit.  The append is lock-free, so it always
        terminates — an earlier lock-based design deadlocked ``run``'s
        mandatory ``finally`` forever on a lock the injection leaked.

        The fold consumes ``_classifier_spend`` — ONE immutable record
        carrying the stable transaction key and the whole spend triple
        (see :class:`_ClassifierSpend`), so it can never observe a
        torn subset of the outcome (round-6 finding 3).  The keyed
        append happens BEFORE the record is cleared, so a stop
        injected anywhere in this method is retry-safe: a stop before
        the append leaves the record intact for a later fold to
        commit; a stop after it leaves it intact too, and the retry's
        same-key re-append deduplicates on read — exactly once either
        way (round-4 finding 2b: the previous unkeyed append-once
        design lost the spend on a pre-append stop and could not be
        retried safely).  :meth:`run`'s ``finally`` republishes the
        totals when the ledger moved, so nothing is reported here.

        After the ledger append, and before the record is cleared, the
        spend is filed under the models that made it
        (:meth:`_file_classifier_charges`, idempotent by key), so a stop
        landing in the filing leaves the record for a retried fold to
        file again.

        Args:
            task_id: The row the run's spend lands on, when the caller
                holds it (``ChatSorcarAgent.run``'s cleanup: a Stop can
                land before the row's id is published as
                ``last_task_id``); ``None`` reads ``last_task_id``.
        """
        spend = self._bank_classifier_spend()
        if spend is not None:
            self._file_classifier_charges(
                spend, _persisted_task_id(self) if task_id is None else task_id,
            )
            self._classifier_spend = None
        self._reset_task_classification()

    def _file_helper_charge(self, model: str, cost: float, tokens: int, key: str) -> None:
        """The run's ``helper_charge_hook``: file a model helper's call under its model.

        A vision bridge description made for a model that cannot see is
        billed into the run's totals (``KISSAgent._bill_helper_usage``)
        but emits no ``llm_call``; this records it under the row
        (:func:`~kiss.agents.sorcar.persistence._record_model_charge`,
        idempotent by *key*) so the Spend panel files it under the
        vision model, not the run's.  Nothing for a run without a row.
        A call that cost nothing but used tokens (a free model) is
        recorded too, as its ``llm_call`` would be.

        Args:
            model: The model the helper call ran on.
            cost: Its spend in USD.
            tokens: Its tokens.
            key: The call's unique key.
        """
        task_id = _persisted_task_id(self)
        if task_id and model and (cost > 0 or tokens > 0):
            _record_model_charge(task_id, model, cost, tokens, key)

    def _charge_late_helper_call(
        self, binding: tuple[Any, str], cost: float, tokens: int, key: str, model: str,
    ) -> None:
        """The run's ``late_helper_charge_hook``: charge a helper call that outlived its session.

        The handler of a natively served call that a forced Stop
        abandoned may still be describing a picture: the description is
        paid, and ends after its session billed for the last time.  It
        is charged like a side call that returns late
        (:meth:`_charge_side_call_usage`, once per *key*): banked on the
        run's ledger while its row is unfinished, added to the row once
        it is, and filed under *model* either way.

        Args:
            binding: :func:`side_call_binding` of the run that installed
                the hook.
            cost: The call's spend in USD.
            tokens: Its tokens.
            key: The call's unique key.
            model: The model the call ran on.
        """
        if cost > 0 or tokens > 0:
            epoch, task_id = binding
            self._charge_side_call_usage(
                cost, tokens, 0, key, epoch=epoch, task_id=task_id, model=model
            )

    def _file_classifier_charges(self, spend: _ClassifierSpend, task_id: str) -> None:
        """Record the folded classifier *spend* under its models for the Spend panel's split.

        The classifier (the ``decide`` call on the decisions model, or
        the LLM fallback on the run's model) emits no ``llm_call``, so
        without this record :func:`~kiss.agents.sorcar.persistence._split_own_share`
        files its spend under the row's model.  One
        :func:`~kiss.agents.sorcar.persistence._record_model_charge` per
        model, as a ``decide`` call gets, only when the
        run has a persisted row.  Each charge has a key derived from the
        record's, and the recording is idempotent by key, so a fold
        retried after a stop records each exactly once; a failure is
        logged, never raised (the row's totals already hold the spend).

        Args:
            spend: The classifier record the fold just banked.
            task_id: The run's persisted row id, or ``""`` for none.
        """
        if not task_id:
            return
        for index, (model, cost, tokens) in enumerate(spend.charges):
            if not model or (cost <= 0 and tokens <= 0):
                continue
            key = f"{spend.key}:{index}"
            try:
                _record_model_charge(task_id, model, cost, tokens, key)
            except Exception:
                logger.warning("classifier spend of %s not filed under %s", task_id, model,
                               exc_info=True)

    def run(  # type: ignore[override]
        self,
        model_name: str | None = None,
        prompt_template: str = "",
        arguments: dict[str, str] | None = None,
        system_prompt: str | None = None,
        tools: list[Callable[..., Any]] | None = None,
        max_steps: int | None = None,
        max_budget: float | None = None,
        model_config: dict[str, Any] | None = None,
        work_dir: str | None = None,
        printer: Printer | None = None,
        max_sub_sessions: int | None = None,
        docker_image: str | None = None,
        web_tools: bool = True,
        is_parallel: bool = True,
        verbose: bool | None = None,
        current_editor_file: str | None = None,
        attachments: list[Attachment] | None = None,
        ask_user_question_callback: Callable[[str], str] | None = None,
        base_system_prompt: str = "",
        append_basic_tools: bool = True,
        inherited_tools: list[Callable[..., Any]] | None = None,
        llm_call_hook: (
            Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None
        ) = None,
        tool_call_hook: Callable[[str, dict[str, Any]], Verdict] | None = None,
        llm_response_hook: Callable[[LLMReply], Verdict] | None = None,
        use_memory: bool | None = None,
        tool_profile: str = "",
        live_browser: Any = None,
        app_tools: Callable[[], list[Callable[..., Any]]] | None = None,
        prompt_suffix: str = "",
        system_prompt_hook: Callable[[str], str] | None = None,
        tools_hook: Callable[[list[Callable[..., Any]]], list[Callable[..., Any]]] | None = None,
        task_begun: bool = False,
        compaction: bool = True,
    ) -> str:
        """Run the assistant agent with coding tools and browser automation.

        A worktree still pending from an earlier run of this agent is
        retired first (:meth:`_retire_previous_worktree`: committed to
        its own branch, never merged), so the task starts in *work_dir*
        and its ``create_worktree`` tool makes a fresh worktree.  The
        warnings left by the retirement are flushed to *printer*.  A
        run that ends with a worktree unmerged leaves its branch marked
        preserved (:meth:`GitWorktreeOps.save_preserve_marker`), so no
        orphan reclaim in another process merges it behind the user's
        back.  An unexpected exception becomes a ``success: false``
        result; a :class:`KISSError` or :class:`SeaError` (a setup
        failure the caller must see as a diagnostic) propagates.

        Args:
            model_name: LLM model to use. Defaults to config value.
            prompt_template: Task prompt template with format placeholders.
            arguments: Dictionary of values to fill prompt_template placeholders.
            system_prompt: system prompt to be appended to the actual system
                prompt.  Also forwarded to every sub-agent spawned via
                ``run_parallel``, appended to each sub-agent's own base
                system prompt — like *base_system_prompt*, so the extra
                instructions constrain the whole task tree.
            tools: List of tools to be added in addition to bash and web tools.
            max_steps: Maximum steps per sub-session. Defaults to 10000.
            max_budget: Maximum budget in USD. Defaults to config value.
            model_config: The model's provider settings (``base_url``,
                ``api_key``, ...) and framework flags.  A run no
                launcher configured (the daemon's task runner does) on
                a ``MY_MODELS.json`` model with an endpoint gets that
                entry's endpoint, key and headers when this is ``None``
                or holds framework flags alone.
            work_dir: Working directory for the agent. Defaults to the current directory.
            printer: Printer instance for output display.
            max_sub_sessions: Maximum continuation sub-sessions. Defaults to config value.
            docker_image: Docker image name to run tools inside a container.
            web_tools: Whether to include browser/web tools. Defaults to True.
                Set to False for terminal-only environments.
            live_browser: The daemon's ``BrowserTabService``; when given,
                ``show_browser()`` opens the page in the Browser tab on
                every surface (forwarded to every sub-agent).  None (no
                daemon) shows a local window instead.
            app_tools: Builds the tools of the ``apps`` group
                (``app_tool_search`` and ``app_tool_call``, which find
                and run the tools of the apps the user is signed in to);
                the run holds them where its tool profile keeps that
                group.  The daemon passes the connectors' builder; None
                (no daemon) leaves the run without app tools, since this
                layer imports no connector.
            prompt_suffix: The caller-supplied text (the daemon's
                ``appendToPrompt`` wire field, e.g. a ``run_agent``
                call's ``add_to_prompt`` option) that the caller has
                ALREADY appended to *prompt_template*; it is not added
                again here.  Recorded as ``_prompt_suffix`` so a ``run_agent``
                sub-task dispatched during the run inherits it as its
                own ``add_to_prompt`` option (see
                ``agent_dispatch.inherit_from_parent``).  Defaults to
                "" (the run has no suffix).
            is_parallel: Whether to include the run_parallel tool. Defaults to True.
                When True, the agent can spawn parallel sub-agents for independent tasks.
            verbose: Whether a run without a *printer* prints to the console.
                Defaults to False.
            current_editor_file: Path to the currently active editor file, appended to prompt.
            attachments: Optional file attachments (images, PDFs) for the initial prompt.
            ask_user_question_callback: Optional callback used by the ask_user_question
                tool to collect a text response from the user.
            base_system_prompt: Custom base system prompt.  When non-blank it
                REPLACES the default ``SYSTEM.md`` system prompt
                (:data:`kiss.core.base.SYSTEM_PROMPT`) for this agent and for
                every sub-agent it spawns via ``run_parallel``.  The
                *system_prompt* suffix, the active-editor-file line, and the
                per-run operational instructions (work dir, PID,
                ``$KISS_HOME/AGENTS.md``) are still appended.  Blank (default)
                keeps the default system prompt.  Appended after the
                historical positional arguments so every one of them
                keeps its position.
            append_basic_tools: Whether :meth:`perform_task` prepends the
                built-in basic toolset (:meth:`_get_tools`: Bash, Read,
                Edit, Write, browser tools, run_agent,
                ask_user_question, talk, set_model, decide,
                run_parallel, ...) to the caller's *tools*.  Defaults
                to True.  When False
                the agent runs with ONLY the ``finish`` tool (added by
                ``RelentlessAgent.perform_task``) and the caller's
                *tools* — *web_tools* and *is_parallel* then have no
                effect, since the tools they toggle are never built.
            inherited_tools: Extra tools taken over from the task that
                dispatched this run (a ``run_agent`` sub-task gets the
                caller's SEA ``tools()``, see ``task_runner``).  Added
                after the built-in toolset and *tools*; one whose name
                this run already has (a
                built-in the caller lacked, or one of *tools*) is
                skipped rather than registered twice.  ``None``
                (default) adds nothing.
            llm_call_hook: Optional hook forwarded to the underlying
                :meth:`kiss.core.kiss_agent.KISSAgent.run` of every
                sub-session this agent runs (see that docstring): called
                before every LLM call with the new messages about to be
                sent, and its return value replaces them.  Applies to
                this agent only, not to ``run_parallel`` sub-agents.
                Defaults to None (no hook).
            tool_call_hook: Optional hook forwarded to the underlying
                :meth:`kiss.core.kiss_agent.KISSAgent.run` of every
                sub-session this agent runs (see that docstring): called
                before every tool call with the tool's name and
                arguments and returns a
                :class:`~kiss.core.tool_verdict.Verdict` (``ALLOW``, or
                ``refuse(text)``: the call is suppressed and the model
                reads *text* as its result; or ``end_run(result)``: the
                run ends with *result*).  Applies to this agent only, not to
                ``run_parallel`` sub-agents.  Defaults to None (no
                hook).
            llm_response_hook: Optional hook forwarded the same way:
                called after every model reply with an
                :class:`~kiss.core.llm_reply.LLMReply` (text, tool calls,
                token usage and cost, model); ``ALLOW`` goes on,
                ``end_run(result)`` ends the run with *result*.  Defaults
                to None (no hook).
            use_memory: Per-run persistent-memory toggle
                (:mod:`kiss.core.memoryfield`).  ``True`` gives the
                run the ``memory_*`` tools and the ``MEMORY_PROTOCOL``
                prompt block, ``False`` withholds them, and ``None``
                (the default) falls back to the ``KISS_USE_MEMORY``
                environment variable / the stored ``use_memory``
                setting (see :func:`_memory_settings`).  A boolean
                never bypasses the hard gates of
                :func:`_memory_root_for_run` (stripped basic tools, a
                tool profile without memory tools, Docker runs, a caller
                ``model_config["system_instruction"]``).  Forwarded to
                every ``run_parallel`` sub-agent, so one override
                governs the whole task tree.
            tool_profile: Name of the tool profile this run's built-in
                toolset is cut down to — a key of :data:`TOOL_PROFILES`
                (the composites ``"full"``, ``"review"``, ``"assistant"``,
                ``"bash"`` or the groups ``"shell"``, ``"edit"``,
                ``"browser"``, ``"memory"``, ``"agents"``, ``"mcp"``,
                ``"apps"``, ``"skills"``, ``"user"``, ``"decide"``,
                ``"control"``),
                several keys joined with ``+`` (``"shell+edit+browser"``
                keeps the union of their tools; see
                :func:`resolve_tool_profile`), or ``""`` (the default)
                to let :meth:`_tool_profile` decide (``full`` for a
                top-level task, ``review`` for a reviewer sub-agent).
                That rule reads the whole prompt as the task: a caller
                that puts other text around the task decides itself
                and passes the verdict (``ChatSorcarAgent.run``, whose
                prompt starts with the chat history).
                Applies to this agent only: ``run_parallel`` children
                pick their own profile.
            system_prompt_hook: The SEA's ``system_prompt`` method
                (:func:`kiss.agents.sorcar.sea_commands.base_system_prompt`):
                called once with the assembled system prompt (base or
                *base_system_prompt*, plus *system_prompt*) and its
                return value is the run's system prompt, verbatim.  Not
                forwarded to sub-agents (their own SEA layers apply
                theirs; they inherit *base_system_prompt* and
                *system_prompt* as given).  ``None`` (default) changes
                nothing.
            tools_hook: The SEA's ``tools`` method
                (:func:`kiss.agents.sorcar.sea_commands.base_tools`):
                called once by :meth:`perform_task` with the built-in
                toolset plus *tools* and *inherited_tools*, and its
                return value is the run's toolset.  ``None`` (default)
                changes nothing.
            task_begun: True when the caller already ran
                :meth:`_begin_task` for this task (``ChatSorcarAgent.run``
                does, before it replaces the chat state the retirement's
                commit message is generated from).
            compaction: Whether the run compacts its context (see
                :meth:`kiss.core.kiss_agent.KISSAgent.run`): False never
                compacts, True (the default) compacts while the global
                Compaction setting (the settings panel's checkbox,
                persisted as ``compaction``) is on.  A ``run_agent`` /
                ``run_parallel`` sub-agent inherits it unless its call
                passes its own.

        Returns:
            YAML string with 'success' and 'summary' keys.

        Raises:
            ValueError: If *tool_profile* is neither ``""`` nor a
                ``+``-joined list of :data:`TOOL_PROFILES` keys.
        """
        # The API keys of the projects are stored in history.db, which a
        # tool of this run can read: they are secrets of its output too.
        projects.register_secrets()
        self._tool_profile_name = canonical_tool_profile(tool_profile)
        self._ask_user_question_callback = ask_user_question_callback
        self._use_web_tools = web_tools
        self._summaries = DEFAULT_CONFIG.summaries
        self._live_browser = live_browser
        self._app_tools = app_tools
        self._use_memory_override = use_memory
        self._is_parallel = is_parallel
        self._append_basic_tools = append_basic_tools
        self._inherited_tools = list(inherited_tools or [])
        self._tools_hook = tools_hook
        self._prompt_suffix = prompt_suffix
        self._editor_file = current_editor_file or ""
        # Stored on self (not just a local) so the ``run_parallel``
        # fan-out — which executes DURING ``super().run`` below — can
        # forward the same base system prompt to every sub-agent.
        self._base_system_prompt = (
            base_system_prompt if base_system_prompt.strip() else ""
        )
        # Stored on self for the same reason: the fan-out forwards the
        # append-only *system_prompt* suffix to every sub-agent, so a
        # run's extra system instructions constrain its whole task
        # tree, exactly like a *base_system_prompt* replacement.
        self._system_prompt_suffix = system_prompt or ""
        if not task_begun:
            self._begin_task(printer)
        # The run's usage epoch starts ahead of the fallible setup below,
        # so a run that ends before ``_reset`` reports its own usage, not
        # the previous run's of a reused agent.  Not earlier: the worktree
        # retirement in ``_begin_task`` bills the previous epoch.  A no-op
        # for ``ChatSorcarAgent``, whose epoch started at row allocation;
        # a plain agent's ``_reset`` swaps once more, an empty ledger (the
        # setup's one spend, the classifier's, waits in ``_classifier_spend``).
        self._begin_run_usage_epoch()
        # Resolved ONCE for the whole run (see _resolve_model_name):
        # the classifier, the memory-root gate and ``_reset`` all get
        # this string, so they cannot disagree about the model.
        model_name = self._launch_model_name = self._resolve_model_name(model_name)
        # Resolved ONCE as well: the repository memory domain, the skill
        # probe of the restricted-profile note and ``_reset`` (hence the
        # toolset) all see the directory the run executes in.
        work_dir = resolve_work_dir(work_dir or ".")
        completed = False
        # The task as the model sees it (arguments substituted): the
        # tool-profile verdict, the classifier and the memory recall
        # all read this one string.
        task_text = substitute_prompt_args(prompt_template, arguments)
        try:
            try:
                if self._launch_owns_endpoint is None:
                    # No launcher configured the run.
                    model_config, self._launch_owns_endpoint = launch_model_config(
                        model_name, model_config,
                    )
                if self._subagent_info is not None:
                    self._make_private_dir()
                # Decided once per run: the restricted-profile note and
                # the toolset both follow this verdict.
                profile = self._run_profile = self._tool_profile(task_text)
                allowed = resolve_tool_profile(profile)
                # With the ``summary`` cache lever the summaries of a run
                # that would have the ``summary`` tool are written for it
                # (:class:`StepSummaries`); decided once per run as well:
                # the toolset, the prompt and the hook below follow it.
                self._summary_writer = (
                    small_model_for(model_name, model_config)
                    if self._summaries
                    and self._append_basic_tools
                    and (allowed is None or "summary" in allowed)
                    else ""
                )
                # A run that cannot edit files runs on SYSTEM_LITE.md
                # without classifying the task (see
                # :func:`classification_chooses_prompt`).  Otherwise the
                # pre-run task classification (idempotent per run: a
                # driver may have pre-seeded the verdict) decides: a
                # task the classifier deems simple — no software
                # development, no Internet search — runs on
                # SYSTEM_LITE.md; everything else (including a failed or
                # disabled classification) keeps the full SYSTEM.md.  A
                # caller-supplied *base_system_prompt* replaces both, so
                # such a run is not classified either.
                if not classification_chooses_prompt(
                    allowed, self._append_basic_tools, self._base_system_prompt,
                ):
                    default_base_prompt = SYSTEM_PROMPT_LITE
                else:
                    classification = self._classify_task_once(
                        model_name, task_text, model_config,
                    )
                    default_base_prompt = (
                        SYSTEM_PROMPT_LITE
                        if classification is not None and classification.is_simple
                        else SYSTEM_PROMPT
                    )
                system_instructions = (
                    (self._base_system_prompt or default_base_prompt)
                    + (system_prompt if system_prompt else "")
                )
                if system_prompt_hook is not None:
                    # The SEA's return is the run's system prompt, as its
                    # ``prompt()`` return is the run's prompt.  Neither is
                    # forwarded to sub-agents: they inherit the caller's
                    # *base_system_prompt* and *system_prompt* and their own
                    # SEA layers shape their prompt (the daemon applies
                    # them), so an appended rule is
                    # stated once per run without any deduplication.
                    system_instructions = system_prompt_hook(system_instructions)
                ctx = user_context.current()
                web_tools_off_note = WEB_TOOLS_OFF_NOTE
                if ctx is not None:
                    system_instructions = _guest_system_prompt(system_instructions, ctx)
                    web_tools_off_note = _for_guest(WEB_TOOLS_OFF_NOTE)
                if not self._summaries or self._summary_writer:
                    # "Show/hide summaries" is off, or the harness writes
                    # them: :meth:`_get_tools` builds no ``summary`` tool,
                    # so neither SYSTEM.md nor the SEA's prompt may ask
                    # for one.
                    system_instructions = without_summary_rules(system_instructions)
                memory_root = _memory_root_for_run(
                    self._append_basic_tools,
                    docker_image,
                    caller_system_instruction=bool(
                        (model_config or {}).get("system_instruction")
                    ),
                    use_memory_override=use_memory,
                    profile_has_memory=allowed is None or bool(allowed & MEMORY_TOOL_NAMES),
                )
                if memory_root is not None:
                    self._memory_tools = MemoryTools(
                        memory_root,
                        domains=_repo_memory_domains(work_dir),
                        # Stamped on every page this run writes.
                        task_id=_persisted_task_id(self),
                    )
                # The two notes below reconcile the base prompt's rules with
                # the toolset this run builds.  No note without a built-in
                # toolset to cut down: a run with ``append_basic_tools=False``
                # has only ``finish`` and the caller's tools, whatever profile
                # it names.  And none under ``plain_io``: the toolset the
                # notes describe varies with the daemon's settings and the
                # run mode, and the system prompt of such a run is the
                # caller's (or the SEA's) alone, as is the editor-file line
                # below (see :func:`kiss.core.models.model.plain_io`).  The
                # memory protocol stays: it governs tools this run registers.
                plain = plain_io(model_config)
                notes = self._append_basic_tools and not plain
                if notes and allowed is not None:
                    # The note lists what :meth:`_get_tools` will build,
                    # never a tool this run cannot have:
                    # the browser needs the settings panel's "Use web
                    # tools", the fan-out needs parallel mode, memory needs
                    # a memory root, the app tools the daemon's builder,
                    # ``decide`` the decisions model,
                    # ``skill`` a configured user or project skill,
                    # ``summary`` the settings panel's "Show/hide
                    # summaries", the worktree tools a host (not
                    # container) run and ``checkpoint`` / ``rollback`` a
                    # top-level host run, none of the four a guest's
                    # run, which has no browser tool of the owner's either.
                    offered = set(allowed)
                    if not self._summaries or self._summary_writer:
                        offered.discard("summary")
                    if docker_image or ctx is not None:
                        offered -= {"create_worktree", "commit_and_merge", "checkpoint", "rollback"}
                    elif self._subagent_info is not None:
                        offered -= {"checkpoint", "rollback"}
                    if not web_tools:
                        offered -= BROWSER_TOOL_NAMES
                    elif ctx is not None:
                        offered -= _OWNERS_TOOLS.keys()
                    if not is_parallel:
                        offered -= {"run_parallel", "number_of_cores"}
                    if memory_root is None:
                        offered -= MEMORY_TOOL_NAMES
                    if app_tools is None:
                        offered -= APP_TOOL_NAMES
                    if not decisions_tool_available():
                        offered.discard("decide")
                    if "skill" in offered:
                        self._skill_probe = (work_dir, make_skill_tool(work_dir, self))
                        if self._skill_probe[1] is None:
                            offered.discard("skill")
                    listed = sorted(offered)
                    if allowed & MCP_AUTH_TOOL_NAMES:
                        listed.append("the tools of every configured MCP server")
                    system_instructions += RESTRICTED_PROFILE_NOTE.format(
                        profile=profile, tools=", ".join(listed),
                    )
                    if not web_tools and allowed & BROWSER_TOOL_NAMES:
                        system_instructions += web_tools_off_note
                elif notes and not web_tools:
                    # The settings panel's "Use web tools" is off: the
                    # browser tools are not built (:meth:`_get_tools`), so
                    # the static Web Research rules above must not send the
                    # model after go_to_url() or a curl substitute.
                    system_instructions += web_tools_off_note
                if self._memory_tools is not None:
                    system_instructions += "\n\n" + self._memory_tools.protocol()
                    system_instructions += self._memory_dir_note(memory_root)
                # The arguments are filled in here, once: what is appended
                # below (a recalled page may quote ``{task}``) is not a
                # template, so the base run is given no arguments.
                prompt = task_text
                if self._memory_tools is not None:
                    # The memory search the protocol used to demand as
                    # the model's first turn, done here for free and
                    # keyed by the whole task text.
                    recalled = self._memory_tools.recall(task_text)
                    if recalled:
                        prompt += "\n\n" + recalled
                if attachments:
                    # Every attachment is saved, also one of a kind the
                    # count below does not name (a text file).
                    prompt += "\n\n# Important"
                    parts = _attachment_parts(attachments)
                    if parts:
                        prompt += (
                            f"\n - User attached {', '.join(parts)}. "
                            f"The files are included in this message as inline content "
                            f"that you can see directly. "
                            f"Do NOT launch a browser, call screenshot(), go_to_url(), "
                            f"or any other browser tool to view these attachments — "
                            f"you already have them."
                        )
                    prompt += "\n - " + self._save_attachments_note(attachments)
                # With the ``order`` cache lever the file is a line of Task
                # Settings (:meth:`_task_settings_section`), behind
                # the cache break: here it made the prompt every task
                # shares differ with the file the user happened to have open.
                if current_editor_file and not plain and not DEFAULT_CONFIG.cache_prompt_order:
                    system_instructions += (
                        "\n\n- The path of the file open in the editor is "
                        f"{current_editor_file}"
                    )
                if self._summary_writer:
                    # The harness writes the summaries, around whatever
                    # hooks the caller passed: before the call that follows
                    # a tenth reply, or with a tenth reply that is the last.
                    summaries = StepSummaries(self, llm_call_hook, llm_response_hook)
                    llm_call_hook, llm_response_hook = summaries, summaries.after_reply
                    own_prompt = (model_config or {}).get("system_instruction")
                    if isinstance(own_prompt, str):
                        # The caller's own system prompt is sent in place of
                        # the one assembled above: it may not ask for the
                        # tool either.
                        model_config = (model_config or {}) | {
                            "system_instruction": without_summary_rules(own_prompt),
                        }
                result = super().run(
                    model_name=model_name,
                    system_prompt=system_instructions,
                    prompt_template=prompt,
                    max_steps=max_steps,
                    max_budget=max_budget,
                    model_config=model_config,
                    work_dir=work_dir,
                    printer=printer,
                    max_sub_sessions=max_sub_sessions,
                    docker_image=docker_image,
                    verbose=verbose,
                    tools=tools or [],
                    attachments=attachments,
                    llm_call_hook=llm_call_hook,
                    tool_call_hook=tool_call_hook,
                    llm_response_hook=llm_response_hook,
                    compaction=compaction,
                )
                completed = True
                return result
            finally:
                # Said for this run alone, also when it ended before
                # ``_reset`` took it.
                self._launch_owns_endpoint = None
                self._finish_run(unwinding=not completed)
        except (KISSError, SeaError):
            # A broken SEA method (its ``system_prompt`` or ``tools``
            # run inside the agent) is a setup failure the caller must
            # see as a diagnostic, not a summarised task result.
            raise
        except Exception as exc:
            # The task's failure and the cleanup's alike: the caller
            # gets a result, not a traceback.  A summary is HTML and the
            # error is plain text: escaped, so that nothing in it is
            # read as markup, with its line breaks kept.
            error = html.escape(f"Task failed with error: {exc}", quote=False)
            failure = finish(False, False, "<p>" + error.replace("\n", "<br/>") + "</p>")
            if printer is None and verbose:
                # A run on its own console shows every result, and
                # nothing printed this one.  A caller's printer is past
                # the task by now: its caller reports the result.
                from kiss.core.print_to_console import ConsolePrinter

                ConsolePrinter().print(failure, type="result")
            return failure

    def _begin_task(self, printer: Printer | None) -> None:
        """Clear the way for a new task before anything of it is recorded.

        Binds *printer* (so the retirement below can notify), resets the
        per-run worktree flags, retires a worktree still pending from an
        earlier run of this agent (committed to its own branch and kept
        for review, never merged: the new task starts in the caller's
        ``work_dir`` and ``create_worktree`` makes it a fresh worktree)
        and flushes the warnings that left.  Called once per task: by
        :meth:`run`, or by ``ChatSorcarAgent.run`` ahead of the chat
        state the retirement's commit message is generated from
        (:meth:`_commit_context`) being replaced by the new task's.

        Args:
            printer: The run's printer, or ``None`` to keep the current one.
        """
        if printer is not None:
            self.set_printer(printer)
        self._unisolated_repos = set()
        self._worktree_finish_gate_used = False
        self._written_files = set()
        if self._wts:
            self._retire_after_task_saved()
        self._flush_warnings(self.printer)

    def _drain_pending_user_messages(self, model: Any) -> None:
        """Append any queued follow-up prompts to *model*'s conversation.

        Called once at the top of every model step (wired in via
        :attr:`kiss.core.kiss_agent.KISSAgent.pre_step_hook`).  Drains
        the run's queued follow-up prompts through the printer's
        duck-typed ``drain_pending_user_messages`` bridge (the server
        keeps them on the task's registered agent state, keyed by the
        calling thread's task id) and pushes each entry into *model*'s
        conversation as a ``user`` role message.  Each entry is
        wrapped as ``User says: <message>. Take the message into
        account and finish your task.`` so the model treats it as a
        mid-task steering instruction rather than a bare trajectory
        line.  The files the user attached to those messages follow
        as one more ``user`` message carrying them.  The bridge
        empties the queue on every drain so the same queued message is
        never injected twice, and emits a durable ``recordOnly`` echo
        for any message whose live echo could not be attributed to a
        task id at queueing time.

        Args:
            model: The live model whose conversation receives the
                queued user messages.
        """
        drain = getattr(self.printer, "drain_pending_user_messages", None)
        if drain is None:
            return
        queued, attachments = drain()
        for msg in queued:
            model.add_message_to_conversation(
                "user",
                f"User says: {msg}. "
                "Take the message into account and finish your task.",
            )
        if attachments:
            model.add_message_to_conversation(
                "user",
                "[files the user attached to the message(s) above] "
                + self._save_attachments_note(attachments),
                attachments=attachments,
            )

    def _save_attachments_note(self, attachments: list[Attachment]) -> str:
        """Save the user's attachments in the scratch dir and name their paths.

        The model sees an attachment inline, but a tool that takes a file
        (Signal's or another channel's ``send_attachment``) needs a path:
        without one the agent cannot forward a pasted image at all.  The
        files go to the ``attachments`` folder of the task's scratch dir
        on this machine, where the channel tools run.

        A file dragged in from the Explorer is a copy of a file on this
        machine (``Attachment.path``): its saved path is followed by
        ``(a copy of <path>)``, and the note says that a request about
        it is about that file, so "fix this file" edits the original.
        The path is only repeated, never read.

        Args:
            attachments: The files the user attached.

        Returns:
            The sentences listing the saved paths, for the model's prompt.
        """
        folder = Path(self._host_scratch_dir()) / "attachments"
        paths = save_attachments(attachments, folder)
        listed = ", ".join(
            f"{saved.as_posix()} (a copy of {att.path})" if att.path else saved.as_posix()
            for saved, att in zip(paths, attachments)
        )
        note = (
            f"The attached files are saved at: {listed}. Pass these paths to any "
            f"tool that needs a file, such as sending an attachment."
        )
        if any(att.path for att in attachments):
            note += (
                " A request about a file marked as a copy is about the original"
                " file at the path it names, not about the copy."
            )
        return note

    def _block_finish_when_user_message_pending(
        self, name: str, args: dict[str, Any],
    ) -> str | None:
        """Reject ``finish`` while a queued user follow-up is undrained.

        The server accepts ``appendUserMessage`` while a model call is
        in flight, but queued messages are drained only by the
        pre-step hook at the TOP of a step.  Without this guard, a
        prompt queued after the last drain would be silently discarded
        when the in-flight response calls ``finish`` — the user sees
        their follow-up echoed in the UI even though the agent never
        saw it.  Blocking the ``finish`` forces one more step, whose
        pre-step drain injects the queued message.

        Args:
            name: The tool name the model is calling.
            args: The tool call arguments (unused).

        Returns:
            ``None`` to allow the call, or a rejection message when
            ``finish`` was attempted with steering input still queued.
        """
        del args
        if name != "finish":
            return None
        has_pending = getattr(self.printer, "has_pending_user_messages", None)
        if has_pending is None or not has_pending():
            return None
        return (
            "Error: finish rejected — the user sent a new message while "
            "you were working. It will be appended to the conversation "
            "at the start of your next step; take it into account "
            "before finishing."
        )

    def _block_finish_with_live_jobs(self, name: str, args: dict[str, Any]) -> str | None:
        """Reject ``finish`` and ``commit_and_merge`` once each while a ``run_agent`` job runs.

        A job is a sub-task the model started with ``wait="false"`` or
        one whose ``run_agent`` call returned at its ``timeout``; its
        result would be lost and the sub-task killed by :meth:`run`'s
        cleanup if the task ended now, and a sub-task inherits its
        caller's worktrees (:meth:`inherit_worktrees`), so a merge now
        would commit without the writes it is still making and remove
        the directory under it.  The first ``finish`` and the first
        ``commit_and_merge`` with live jobs are rejected with their ids
        so the model can wait for or kill them; a second call passes,
        so a model that means it is never trapped.  A job whose
        sub-task was left running by a lost connection is asked after
        first (``settle_lost_jobs``): one that has ended since is no
        longer named.

        Args:
            name: The tool name the model is calling.
            args: The tool call arguments (unused).

        Returns:
            ``None`` to allow the call, or the one-time rejection.
        """
        del args
        if name == "finish":
            gate_used = self._live_jobs_finish_gate_used
        elif name == "commit_and_merge":
            gate_used = self._live_jobs_merge_gate_used
        else:
            return None
        if gate_used:
            return None
        settle_lost_jobs(self)
        live = live_agent_jobs(self)
        if not live:
            return None
        if name == "finish":
            self._live_jobs_finish_gate_used = True
            consequence = "finishing again kills every job still running."
        else:
            self._live_jobs_merge_gate_used = True
            consequence = (
                "merging again removes the worktree under every job still running "
                "and loses what it writes there afterwards."
            )
        now = time.monotonic()
        jobs = ", ".join(
            f"{job.job_id} ({job.name}, running {now - job.started:.0f}s)" for job in live
        )
        return (
            f"Error: {name} rejected — run_agent jobs are still running: {jobs}. "
            f"agent_job(id, 'wait') collects a job's result and 'kill' stops it; "
            f"{consequence}"
        )

    @property
    def _wt(self) -> GitWorktree | None:
        """The pending worktree the work dir is in, else the first one; ``None`` when idle."""
        work_dir = Path(self.work_dir).resolve() if self.work_dir else None
        wts = self.worktrees  # snapshot: the task thread mutates ``_wts``
        for wt in wts:
            if work_dir is not None and _path_inside(work_dir, wt.wt_dir) is not None:
                return wt
        return wts[0] if wts else None

    def _continuation_state(self) -> str:
        """Return the worktree and written-files block of a continuation's first message.

        Names the active worktree directory, that it is still unmerged
        (``commit_and_merge`` is still owed) and the files the task has
        written so far, so the resumed session neither opens with a
        refused main-checkout command nor re-reads what it wrote.
        """
        lines: list[str] = []
        for wt in self.worktrees:
            lines.append(
                f"- Active worktree (unmerged; call commit_and_merge when done): {wt.wt_dir} "
                f"on branch {wt.branch} of {wt.repo_root}; edit files under it, not under "
                f"the main checkout."
            )
        written = sorted(str(p) for p in self._files_written())
        if written:
            shown = written[:40]
            more = f" (+{len(written) - len(shown)} more)" if len(written) > len(shown) else ""
            lines.append("- Files written so far: " + ", ".join(shown) + more)
        if not lines:
            return ""
        return "\n# Current state\n" + "\n".join(lines) + "\n"

    def _files_written(self) -> set[Path]:
        """Return every file the task's Write/Edit tools wrote, across its sessions."""
        if self._useful_tools is not None:
            self._written_files |= self._useful_tools.written_files
        return self._written_files

    @property
    def worktrees(self) -> list[GitWorktree]:
        """Every worktree pending merge/discard, in creation order."""
        return list(self._wts.values())

    # Each derived property reads ONE ``_wt`` snapshot: the task thread
    # removes the entry (a merge, a discard) while a server thread reads
    # the property, so a second lookup for the value could find ``None``.

    @property
    def _repo_root(self) -> Path | None:
        """Git repo root path, or ``None`` if not in a repo."""
        wt = self._wt
        return wt.repo_root if wt is not None else None

    @property
    def _wt_branch(self) -> str | None:
        """Branch name of the current/pending worktree task."""
        wt = self._wt
        return wt.branch if wt is not None else None

    @property
    def _wt_pending(self) -> bool:
        """Whether a worktree task is pending merge/discard."""
        return bool(self._wts)

    @property
    def _wt_dir(self) -> Path | None:
        """Worktree directory path."""
        wt = self._wt
        return wt.wt_dir if wt is not None else None

    @property
    def _wt_work_dir(self) -> Path | None:
        """The task's working directory inside the worktree.

        ``wt_dir`` plus the original work dir's offset from the repo
        root; differs from ``wt_dir`` when the task was launched from a
        subdirectory of the repo.
        """
        wt = self._wt
        return None if wt is None else self._wt_work_dir_of(wt)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _enter_work_dir(self, work_dir: str) -> None:
        """Point this agent and its live tools at *work_dir*.

        Args:
            work_dir: The directory Bash commands run in and relative
                paths resolve against from now on.
        """
        self.work_dir = work_dir
        for tools in (self._useful_tools, self.web_use_tool):
            if tools is not None:
                tools.work_dir = work_dir

    def _wt_for_repo(self, repo: Path) -> GitWorktree | None:
        """This task's worktree of the repository rooted at *repo*, if any."""
        return self._wts.get(repo.resolve())

    def _work_dir_in_checkout_of(self, repo: Path) -> bool:
        """Whether the work dir is inside *repo*'s checkout (not a worktree).

        True for the repository the task was launched in: creating its
        worktree moves the work dir into it.  False for every other
        repository the task touches, and for a work dir that is itself
        inside a worktree (a sub-agent of a worktree task).

        Args:
            repo: A git repository root.
        """
        work_dir = self.work_dir or ""
        return bool(work_dir) and _in_checkout_of(Path(work_dir).resolve(), repo)

    def create_worktree(self, path: str = "") -> str:
        """Create a git worktree for the repository of *path* (default: the work dir).

        Call this once per repository, before the first change (create,
        edit, write, or make a folder) to a Git-tracked file or folder
        of that repository.  The task's edits to the repository then
        land on a private ``kiss/wt-*`` branch checked out under
        ``<repo>/.kiss-worktrees/`` instead of the user's checkout.  For
        the repository containing the work dir the work dir moves into
        the worktree, so relative paths and Bash commands use it from
        then on; for any other repository, edit its files under the
        returned worktree directory (``<repo>/x.py`` becomes
        ``<worktree>/x.py``).  Call ``commit_and_merge`` when the work is
        done: it merges every worktree.  A no-op when the repository
        already has a worktree or *path* is not inside a git repository.

        Args:
            path: A file or directory inside the repository to isolate;
                relative to the work dir.  Empty: the work dir itself.

        Returns:
            The worktree directory and branch (and the new work dir when
            it moved), or the reason no worktree was created (edit the
            files in place then).
        """
        work_dir = self.work_dir or ""
        if self.docker_manager is not None:
            return (
                "No worktree: the task runs in a Docker container, so edit "
                f"the files in {work_dir} directly."
            )
        target = Path(_absolutize(path, work_dir)).resolve() if path else Path(work_dir).resolve()
        anchor = _existing_ancestor(target)
        repo = GitWorktreeOps.discover_repo(anchor) if work_dir or path else None
        # A target inside a worktree is isolated by it when that worktree's
        # repository owns it, not when a repository nested in the worktree
        # (a clone with its own ``.git``) does: that one is its own checkout.
        isolated_by_worktree = repo is None or not _in_checkout_of(target, repo)
        existing = next(
            (wt for wt in self.worktrees
             if isolated_by_worktree and _path_inside(target, wt.wt_dir) is not None),
            self._wt_for_repo(repo) if repo is not None else None,
        )
        if existing is not None and not existing.wt_dir.exists():
            # A claim a retirement could not release: the work is on
            # its branch and the directory removed, but the keep-for-
            # review marker could not be written (:meth:`_keep_for_review`).
            # Retry it now: with the git dir writable again the claim is
            # dropped and a fresh worktree made below; otherwise say what
            # is wrong instead of naming the gone directory as the place
            # to edit.
            if not self._keep_for_review(existing):
                return (
                    f"A worktree is already active for {existing.repo_root} on branch "
                    f"'{existing.branch}', but its directory {existing.wt_dir} is gone and "
                    "the branch's keep-for-review marker cannot be written (see the "
                    f"warning), so no fresh worktree can be made yet. Edit nothing of "
                    f"{existing.repo_root}: ask the user to make its git dir writable, "
                    "then call create_worktree again."
                )
            self._wts.pop(_repo_key(existing), None)
            existing = None
        if existing is not None:
            if _path_inside(Path(work_dir).resolve(), existing.wt_dir) is not None:
                return (
                    f"A worktree is already active: work dir {self._wt_work_dir_of(existing)} "
                    f"on branch '{existing.branch}'. Keep working there."
                )
            return (
                f"A worktree is already active for {existing.repo_root}: {existing.wt_dir} "
                f"on branch '{existing.branch}'. Edit that repository's files there."
            )
        if isolated_by_worktree and inside_kiss_worktree(target):
            return (
                f"No new worktree needed: {target} is already inside the "
                "worktree of the calling task. Edit the files in place; the "
                "calling task commits and merges them."
            )
        if repo is None:
            return (
                f"No worktree: {target if work_dir or path else 'the work dir'} is not "
                "inside a git repository. Edit the files in place, or pass a path "
                "inside the repository to isolate."
            )
        callers = self._isolating_worktree_dir(repo)
        if callers is not None:
            return (
                f"No new worktree needed: the calling task already isolates "
                f"{repo} in the worktree {callers}. Edit that repository's files "
                "there; the calling task commits and merges them."
            )
        moves_work_dir = self._work_dir_in_checkout_of(repo)
        wt_work_dir = self._try_setup_worktree(repo, work_dir if moves_work_dir else str(repo))
        if wt_work_dir is None:
            self._unisolated_repos.add(repo.resolve())
            return (
                f"No worktree could be created for {repo} (detached HEAD, no "
                "commits, or a git failure; see the log). Edit its files in "
                "place."
            )
        # A retry that succeeded: the checkout is no longer edited in place.
        self._unisolated_repos.discard(repo.resolve())
        wt = self._wt_for_repo(repo)
        assert wt is not None
        if moves_work_dir:
            self._enter_work_dir(str(wt_work_dir))
        self._worktree_finish_gate_used = False
        event: dict[str, object] = {
            "type": "worktree_created",
            "worktreeDir": str(wt.wt_dir),
            "branch": wt.branch,
        }
        if moves_work_dir:
            event["worktreeWorkDir"] = str(wt_work_dir)
        self._broadcast_to_watchers(event)
        created = (
            f"Created worktree {wt.wt_dir} on branch '{wt.branch}' "
            f"(from '{wt.original_branch}')."
        )
        if moves_work_dir:
            return (
                f"{created} The work dir is now {wt_work_dir}: relative paths "
                "and Bash commands use it. Call commit_and_merge when the work "
                "is done."
            )
        return (
            f"{created} The work dir is unchanged ({work_dir}): edit the files "
            f"of {repo} under {wt.wt_dir} (absolute paths). Call "
            "commit_and_merge when the work is done."
        )

    @staticmethod
    def _wt_work_dir_of(wt: GitWorktree) -> Path:
        """The task's work directory inside *wt* (its root for a legacy snapshot)."""
        return wt.work_dir or wt.wt_dir

    @staticmethod
    def _share_main_checkout(repo: Path, wt_dir: Path) -> None:
        """Give the worktree just made at *wt_dir* what it shares with the main checkout *repo*.

        Its ``node_modules`` are linked and its ``.venv`` is blocked
        (one Python per worktree); a step that fails is logged and the
        other still runs.
        """
        for share in (GitWorktreeOps.link_node_modules, GitWorktreeOps.block_own_environment):
            try:
                share(repo, wt_dir)
            except OSError:
                logger.warning("Worktree set-up step %s failed", share.__name__, exc_info=True)

    def commit_and_merge(self) -> str:
        """Commit every worktree's changes and merge them into their original branches.

        For each worktree created by ``create_worktree``, commits every
        change on its task branch (with a generated commit message),
        squash-merges the branch into the branch the task started from,
        deletes the branch and removes the worktree; the work dir
        returns to the user's checkout.  A merge conflict is resolved
        by the merge SEA running as a sub-agent; when it cannot, that
        branch is kept and the manual steps are returned.  Call this
        after the work is complete and verified, before ``finish``.

        Returns:
            What was merged, or why a merge did not complete.
        """
        if not self._wts:
            return (
                "No worktree is active for this task (create_worktree was not "
                "called, or its branches were already merged); nothing to commit "
                "or merge."
            )
        from kiss.agents.sorcar.merge_conflict_resolver import resolve_merge_conflict

        messages = []
        for wt in self.worktrees:
            branch = wt.branch
            message = ""
            try:
                message = self._merge_one(wt, conflict_resolver=resolve_merge_conflict)
            finally:
                # A merge that failed (a rejected hook, a conflict the
                # merge agent could not resolve) or was interrupted (the
                # chat panel's per-tool Stop) after the directory was
                # removed leaves the branch pending without a working
                # copy: give it back so the task can fix the problem and
                # retry, instead of editing the user's checkout while the
                # worktree counts as active.
                stranded = self._wt_for_repo(wt.repo_root) is not None and not wt.wt_dir.exists()
                try:
                    reattached = self._reattach_after_failed_merge(wt) if stranded else ""
                except BaseException:
                    # The stop cut the re-attach and nothing is returned:
                    # the merge's message is queued, which alone names
                    # the stash a failed merge kept ("git stash pop").
                    if message:
                        self.add_warning(message)
                    raise
            message += reattached
            merged = self._wt_for_repo(wt.repo_root) is None
            self._broadcast_to_watchers({
                "type": "worktree_result",
                "action": "merge",
                "branch": branch,
                "worktreeDir": str(wt.wt_dir),
                "success": merged,
                "message": message,
            })
            messages.append(message)
        text = "\n\n".join(messages)
        if not self._wts:
            return f"{text} The work dir is {self.work_dir} again."
        return text

    def _reattach_after_failed_merge(self, wt: GitWorktree) -> str:
        """Check *wt* out again after a failed merge removed its directory.

        Git restores tracked files only, so the task's (possibly empty
        or ignored) work subdirectory and the node_modules links are
        recreated the way the initial setup did them; the work dir
        re-enters the worktree when it had been moved there.

        Args:
            wt: The still-pending worktree whose directory is gone.

        Returns:
            Text telling the agent where to continue, to append to the
            merge message.
        """
        try:
            attached = GitWorktreeOps.reattach(wt.repo_root, wt.branch, wt.wt_dir)
        except GitDirUnwritableError:  # no lock to check it out under, as the merge found
            attached = False
        if not attached:
            return (
                f"\n\nThe worktree could not be checked out again; the work is "
                f"on branch '{wt.branch}' for the user to merge or discard. Make no "
                "further edits and finish."
            )
        wt_work_dir = self._wt_work_dir_of(wt)
        try:
            GitWorktreeOps.make_work_dir(wt.repo_root, wt.wt_dir, wt_work_dir)
        except OSError as exc:  # a link on the way to it: no folder is made where it leads
            return (
                f"\n\nThe worktree is checked out again at {wt.wt_dir}, but its work "
                f"folder could not be made ({exc}); the work is on branch '{wt.branch}' "
                "for the user to merge or discard. Make no further edits and finish."
            )
        self._share_main_checkout(wt.repo_root, wt.wt_dir)
        if self._work_dir_in_checkout_of(wt.repo_root):
            self._enter_work_dir(str(wt_work_dir))
            return (
                f"\n\nThe worktree is checked out again at {wt.wt_dir}; the work "
                f"dir is {self.work_dir}. Fix the problem there and call "
                "commit_and_merge again."
            )
        return (
            f"\n\nThe worktree is checked out again at {wt.wt_dir}. Fix the "
            "problem there and call commit_and_merge again."
        )

    def _guard_worktree(self, name: str, args: dict[str, Any]) -> str | None:
        """Worktree guardrail on every tool call.

        * ``Write`` / ``Edit`` of a path inside a git repository's
          checkout that is not git-ignored is refused: when the
          repository is isolated in a worktree the work dir is not in
          (another repository's worktree, or one a calling task made)
          the refusal names the path to use inside the worktree;
          when no worktree isolates it the refusal asks for
          ``create_worktree`` of that repository first.  Paths inside
          a worktree, checkout paths of the work dir's own worktree
          (the tools remap them), git-ignored paths, scratch files (the
          agents' temp directory may itself lie in a checkout) and
          repositories whose worktree setup failed pass.
        * ``rollback`` is refused the same way while the work dir is in
          a repository checkout (see :meth:`_guard_rollback`).
        * The first ``finish`` while a worktree is unmerged is refused
          once, asking for ``commit_and_merge``; a second ``finish``
          passes so the agent is never trapped.

        Args:
            name: The tool being called.
            args: Its arguments.

        Returns:
            The refusal text, or ``None`` to let the call through.
        """
        if name == "finish":
            if not self._wts or self._worktree_finish_gate_used:
                return None
            self._worktree_finish_gate_used = True
            branches = ", ".join(f"'{wt.branch}'" for wt in self.worktrees)
            noun = "worktree" if len(self._wts) == 1 else "worktrees"
            return (
                f"The {noun} on branch {branches} has not been merged. "
                "Call commit_and_merge() first, then finish again (or finish again "
                "as is to leave the branch for the user to merge or discard)."
            )
        if name not in ("Write", "Edit", "rollback"):
            return None
        # A run without the tool (a WorkerSea, a profile without the
        # edit group's worktree tools) or in a Docker container (no
        # worktree can isolate it) edits the tree in place.
        if "create_worktree" not in self._run_tool_names or self.docker_manager is not None:
            return None
        if name == "rollback":
            return self._guard_rollback()
        if not isinstance(args.get("file_path"), str):
            return None
        path = Path(_absolutize(args["file_path"], self.work_dir)).resolve()
        repo = GitWorktreeOps.discover_repo(_existing_ancestor(path))
        if (
            repo is None
            or _is_scratch_path(path, self.work_dir)
            or not _in_checkout_of(path, repo)
            or repo.resolve() in self._unisolated_repos
            or GitWorktreeOps.is_ignored(repo, path)
        ):
            return None
        wt_dir = self._isolating_worktree_dir(repo)
        offset = _path_inside(path, repo)
        if wt_dir is not None and offset is not None:
            if _path_inside(Path(self.work_dir or "").resolve(), wt_dir) is not None:
                # The tools remap a checkout path of the work dir's own
                # worktree into it (``_active_worktree_remap``).
                return None
            return (
                f"Error: {name} of {path} refused: the repository {repo} is "
                f"isolated in the worktree {wt_dir}; {name} {wt_dir / offset} instead."
            )
        call = "create_worktree()" if self._work_dir_in_checkout_of(repo) else (
            f"create_worktree({str(repo)!r})"
        )
        return (
            f"Error: {name} of {path} refused: it is inside the git repository "
            f"{repo} and is not git-ignored. Call {call} first, "
            f"then retry the {name}."
        )

    def _guard_rollback(self) -> str | None:
        """Refuse ``rollback`` while the work dir is in a repository checkout.

        ``rollback`` restores the whole git working tree holding the work
        dir and deletes the files created since the checkpoint, so in the
        user's own checkout it would also undo what the user (or another
        task) changed there meanwhile.  Inside a worktree, outside any
        repository, and in a repository whose worktree setup failed (the
        task edits it in place) the rollback passes.

        Returns:
            The refusal text, or ``None`` to let the call through.
        """
        work_dir = Path(self.work_dir or "").resolve()
        repo = GitWorktreeOps.discover_repo(work_dir)
        if (
            repo is None
            or not _in_checkout_of(work_dir, repo)
            or repo.resolve() in self._unisolated_repos
        ):
            return None
        return (
            f"Error: rollback refused: the work dir {work_dir} is in the checkout of "
            f"the git repository {repo}, where a rollback would also undo the user's "
            "own changes. Call create_worktree() first and take checkpoints there."
        )

    def _isolating_worktree_dir(self, repo: Path) -> Path | None:
        """The worktree directory holding this task's copy of *repo*, if any.

        A worktree this task created for *repo*, a calling task's
        worktree of *repo* (:meth:`inherit_worktrees`), or the worktree
        of *repo* the work dir lies in (a sub-agent of a worktree task
        started without the daemon's inheritance): the one under
        *repo*'s own ``.kiss-worktrees``, whatever other repository's
        worktree *repo* itself may be nested in.

        Args:
            repo: A git repository root.
        """
        own = self._wt_for_repo(repo)
        if own is not None:
            return own.wt_dir
        inherited = self._inherited_worktrees.get(repo.resolve())
        if inherited is not None:
            return inherited
        offset = _path_inside(Path(self.work_dir or "").resolve(), repo / _WORKTREE_SUBDIR)
        slug = offset.parts[0] if offset is not None and offset.parts else ""
        if slug.startswith(_WORKTREE_SLUG_PREFIX):
            return repo / _WORKTREE_SUBDIR / slug
        return None

    def inherit_worktrees(self, worktrees: dict[Path, Path]) -> None:
        """Adopt the calling tasks' worktrees before this agent runs as a sub-agent.

        A sub-agent never creates a worktree for a repository a calling
        task (any ancestor) has already isolated: ``create_worktree``
        points at the ancestor's worktree instead, and the write guard
        maps the repository's checkout paths into it.  The ancestors
        commit and merge those worktrees.

        Args:
            worktrees: Repository root -> worktree directory, as
                :meth:`isolated_repos` of the calling agent returns it.
        """
        self._inherited_worktrees = {
            repo.resolve(): wt_dir for repo, wt_dir in worktrees.items()
        }

    def isolated_repos(self) -> dict[Path, Path]:
        """Repository root -> worktree directory for every repo this task isolates.

        Its own worktrees and the ones it inherited from calling tasks,
        so a sub-agent of a sub-agent still sees the top task's
        worktrees.

        Runs on a sub-task's thread (``task_runner`` reads the parent's
        map at the child's run start) while this agent's own thread
        keeps storing into and popping from ``_wts``: ``list(...)`` is
        one C-level copy under the GIL, so the Python-level loop never
        sees the dict change size.  ``_inherited_worktrees`` is only
        ever replaced wholesale, never mutated.
        """
        return {
            **self._inherited_worktrees,
            **{repo: wt.wt_dir for repo, wt in list(self._wts.items())},
        }

    # ------------------------------------------------------------------
    # Worktree creation
    # ------------------------------------------------------------------

    def _live_worktree_branches(self) -> set[str]:
        """Return the set of ``kiss/wt-*`` branches owned by live agents.

        Union of the worktree branches of every agent of this process
        that is still referenced (*self* among them) and every other
        live agent's branch as tracked by the server's agent-state
        registry, reached through the printer's duck-typed
        ``live_worktree_branches`` bridge.  Excluded from the orphan
        reclaim in :meth:`_try_setup_worktree` so a concurrent live
        agent's active worktree is never adopted, merged, or removed.
        The owner stamp of a worktree names the process, so between two
        agents of one process with no server (a script, a headless run)
        only the agents themselves tell a held worktree from an orphan.
        """
        with _live_agents_lock:
            agents = list(_live_agents)
        branches = {wt.branch for agent in agents for wt in agent.worktrees}
        live = getattr(
            getattr(self, "printer", None), "live_worktree_branches", None,
        )
        if live is not None:
            branches.update(live())
        return branches

    def _try_setup_worktree(self, repo: Path, work_dir_str: str) -> Path | None:
        """Create a worktree branch for the current task.

        Side effect: registers the worktree in ``self._wts`` on success.

        Args:
            repo: Git repo root path.
            work_dir_str: The task's current work directory inside *repo*.

        Returns:
            The worktree-relative work directory, or ``None`` when no
            worktree can be created (detached HEAD, no commits, a git
            dir that takes no lock file, a git failure).
        """
        # The whole baseline snapshot — reading the main tree's
        # checked-out branch and copying its dirty state — must be one
        # consistent read of the SHARED main worktree.  ``repo_lock``
        # only excludes threads of this process; a peer process's
        # merge/reclaim/discard stashes, checks out and resets that same
        # tree under the cross-process flock, so the capture takes the
        # flock too (repo_lock -> flock order, like every other taker).
        # Another tab's merge may hold ``repo_lock`` for minutes while
        # its conflict resolver runs; ``locked_call`` slices the acquire,
        # which keeps this task stoppable.
        try:
            return locked_call(
                repo_lock(repo), self._setup_worktree_locked, repo, work_dir_str,
            )
        except GitDirUnwritableError as exc:
            logger.warning("No worktree for %s: %s", repo, exc)
            return None

    def _setup_worktree_locked(self, repo: Path, work_dir_str: str) -> Path | None:
        """Body of :meth:`_try_setup_worktree`; the caller holds ``repo_lock(repo)``."""
        with _reclaim_process_lock(repo):
            original_branch = GitWorktreeOps.current_branch(repo)
            if original_branch is None:
                logger.warning("Detached HEAD, no worktree for %s", repo)
                return None
            try:
                offset = Path(work_dir_str).resolve().relative_to(repo.resolve())
            except ValueError:  # pragma: no cover
                logger.warning("work_dir not inside repo, no worktree")
                return None
            try:
                GitWorktreeOps.ensure_scratch_merge_driver(repo)
            except Exception:  # pragma: no cover — filesystem permission error
                logger.warning("Failed to install scratch merge driver", exc_info=True)
            # Reclaim before sweep: reclaim may merge and delete orphan
            # branches, and sweep purges leftover config sections whose
            # branches were just removed.  The reclaim's locked body
            # starts with ``prepare_repo`` (the ``.kiss-worktrees/``
            # exclude and the untracked cache), so it is not repeated here.
            # Both spare the live branches: a sibling agent between its
            # ``_finalize_worktree`` and ``_do_merge`` has a branch no
            # worktree lists, and only this set protects it in-process.
            live = self._live_worktree_branches()
            try:
                GitWorktreeOps.reclaim_orphaned_worktrees(repo, exclude_branches=live)
                GitWorktreeOps.sweep_orphaned_state(repo, exclude_branches=live)
            except Exception:  # pragma: no cover — unexpected git failure
                logger.warning("Orphan-worktree maintenance failed", exc_info=True)
            branch = GitWorktreeOps.new_task_branch(repo)
            wt_dir = repo / _WORKTREE_SUBDIR / branch.replace("/", "_")
            if not GitWorktreeOps.create(repo, branch, wt_dir):
                # pragma: no cover — git worktree add failure
                GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                return None
            if not GitWorktreeOps.save_original_branch(repo, branch, original_branch):
                # pragma: no cover — git config failure
                GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                return None
            # Kept from the orphan reclaim until the baseline is recorded: a
            # process that dies meanwhile leaves the user's copied dirty state
            # on the branch, which a reclaim would publish as task work.  A
            # Stop meanwhile removes the worktree itself, as no reclaim would.
            try:
                if not GitWorktreeOps.save_preserve_marker(repo, branch):
                    GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                    return None
                try:
                    dirty_copied = GitWorktreeOps.copy_dirty_state(repo, wt_dir)
                except OSError:
                    logger.warning(
                        "Failed to copy dirty state into worktree", exc_info=True,
                    )
                    GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                    return None
                baseline_commit: str | None = None
                if dirty_copied:
                    GitWorktreeOps.stage_all(wt_dir)
                    if GitWorktreeOps.commit_staged(
                        wt_dir, "kiss: baseline from dirty state", no_verify=True,
                    ):
                        baseline_commit = GitWorktreeOps.head_sha(wt_dir)
                        if not baseline_commit or not GitWorktreeOps.save_baseline_commit(
                            repo, branch, baseline_commit,
                        ):
                            logger.warning("Baseline commit of new worktree could not be recorded")
                            GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                            return None
                    elif GitWorktreeOps.has_uncommitted_changes(wt_dir):
                        logger.warning("Baseline commit failed in new worktree")
                        GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                        return None
                try:
                    GitWorktreeOps.remove_preserve_marker(repo, branch)
                except OSError:
                    # The branch stays preserved, the safe outcome for an orphan.
                    logger.warning("Preserve marker of new worktree not removed", exc_info=True)
            except BaseException:
                GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                raise
            wt_work_dir = wt_dir / offset
            self._wts[repo.resolve()] = GitWorktree(
                repo_root=repo,
                branch=branch,
                original_branch=original_branch,
                wt_dir=wt_dir,
                baseline_commit=baseline_commit,
                work_dir=wt_work_dir,
            )
            try:
                GitWorktreeOps.make_work_dir(repo, wt_dir, wt_work_dir)
            except OSError:  # a link on the way to it: no folder is made where it leads
                logger.warning("Failed to make the work folder of the new worktree", exc_info=True)
                del self._wts[repo.resolve()]
                GitWorktreeOps.cleanup_partial(repo, branch, wt_dir)
                return None
            self._share_main_checkout(repo, wt_dir)
            return wt_work_dir

    def _restore_work_dir_after_teardown(self, wt: GitWorktree) -> None:
        """Point ``work_dir`` back at the parent repository once *wt* is gone.

        The sub-directory offset the task was launched from is kept, so
        a run started in ``<wt>/pkg`` ends in ``<repo>/pkg``.  A
        ``work_dir`` outside *wt* is left alone.

        Args:
            wt: The worktree whose directory was just removed.
        """
        if not self.work_dir:
            return
        try:
            offset = Path(self.work_dir).resolve().relative_to(wt.wt_dir.resolve())
        except ValueError:
            return
        self._enter_work_dir(str(wt.repo_root.resolve() / offset))

    # ------------------------------------------------------------------
    # Commit / merge engine
    # ------------------------------------------------------------------

    def _commit_worktree(self, wt: GitWorktree) -> bool:
        """Commit any uncommitted changes in a worktree.

        Args:
            wt: The worktree to commit.

        Stages all changes once, generates a commit message from the
        staged diff, then commits the already-staged changes.  Falls
        back to a generic commit message when the LLM-based message
        generator is unavailable.  Emits two best-effort UI
        notifications (``"Generating commit message"``, ``"Committed
        <subject>"``) through :meth:`_broadcast_commit_notification`.

        Returns:
            True if a commit was created, False if nothing to commit.
        """
        if not wt.wt_dir.exists():
            return False
        commit_run_id = f"autocommit-{time.time_ns()}"
        user_prompt, task_result = self._commit_context()
        return auto_commit_changes(
            wt.wt_dir,
            user_prompt,
            functools.partial(_generate_commit_message, bill_to=self),
            notify_fn=functools.partial(
                self._broadcast_commit_notification, commit_run_id,
            ),
            task_result=task_result,
        )

    def _commit_context(self) -> tuple[str | None, str | None]:
        """The task text and result a worktree commit message is generated from.

        ``(None, None)`` here: :class:`~kiss.agents.sorcar.chat_sorcar_agent.ChatSorcarAgent`,
        which keeps the chat's last prompt and result summary, overrides it.
        """
        return None, None

    def _broadcast_commit_notification(
        self, notification_id: str, stage: str, subject: str,
    ) -> None:
        """Broadcast a commit life-cycle notification to the chat page.

        Hook used by :func:`~kiss.agents.sorcar.sorcar_agent.auto_commit_changes`.
        Silently no-ops when no printer with a ``broadcast`` method is
        attached, and never raises into the caller.

        Args:
            notification_id: Toast id shared across the stages of ONE
                commit, so the chat page updates the toast in place.
            stage: ``"generating"``, ``"committed"`` or ``"failed"``.
            subject: First non-empty line of the commit message (the
                toast body for ``"committed"``).
        """
        severity = "info"
        if stage == "generating":
            message = "Generating commit message"
        elif stage == "committed":
            message = f"Committed {subject}" if subject else "Committed"
        else:  # "failed", the third and last stage ``auto_commit_changes`` reports
            message = (
                "Commit failed (a pre-commit hook may have "
                "rejected it); the worktree is preserved"
            )
            severity = "warning"
        event: dict[str, object] = {
            "type": "notification",
            "id": notification_id,
            "severity": severity,
            "message": message,
        }
        if stage == "generating":
            event["sticky"] = True
        try:
            self._broadcast_to_watchers(event)
        except Exception:  # pragma: no cover — best-effort UI hook
            logger.debug("commit notification broadcast failed", exc_info=True)

    def _broadcast_to_watchers(
        self, event: dict[str, object], printer: Any = None,
    ) -> None:
        """Broadcast *event* so it reaches this agent's tab.

        The printer's ``broadcast_transient`` primitive resolves every
        tab currently watching the task and stamps one copy per tab,
        falling back to this agent's tab; printers without it get one
        copy stamped with the tab id directly.  Without a
        ``broadcast``-capable printer the event is dropped.

        Args:
            event: The event to route; must not carry ``tabId``.
            printer: The printer to broadcast through; ``None`` uses
                this agent's own ``printer`` attribute.
        """
        if printer is None:
            printer = getattr(self, "printer", None)
        if printer is None or not hasattr(printer, "broadcast"):
            return
        transient = getattr(printer, "broadcast_transient", None)
        if callable(transient):
            transient(event, task_id=_persisted_task_id(self) or None, tab_id=self._tab_id)
        else:
            printer.broadcast({**event, "tabId": self._tab_id})

    def _commit_and_clean_worktree(
        self, wt: GitWorktree,
    ) -> tuple[_WorktreeCleanupOutcome, str]:
        """Commit *wt*'s changes, then remove the worktree and prune.

        After the LLM-driven commit, a single-shot retry runs
        :meth:`GitWorktreeOps.commit_all` with a generic message to
        catch a file appearing between the staging and the commit,
        while the removal waited for ``repo_lock`` (another tab's merge
        holds it for minutes), or right before the removal itself: the
        worktree is found clean under that lock and removed without
        force (:meth:`_remove_if_clean`), so git refuses one with a
        file written since.

        Args:
            wt: The worktree to commit and clean up.

        Returns:
            A ``(outcome, leftover)`` pair.  ``leftover`` is the raw
            ``git status --porcelain`` output when the outcome is
            :attr:`_WorktreeCleanupOutcome.PRESERVED_COMMIT_FAILED`
            (e.g. a pre-commit hook rejection), git's refusal to
            remove a worktree with nothing left to commit (a locked
            one) when it is
            :attr:`_WorktreeCleanupOutcome.PRESERVED_REMOVAL_REFUSED`,
            otherwise ``""``.  The
            worktree directory is removed only on
            :attr:`_WorktreeCleanupOutcome.COMMITTED_AND_REMOVED`; the
            preserved outcome leaves it in place so no work is lost.
        """
        if wt.wt_dir.exists():
            self._commit_worktree(wt)
        lock = repo_lock(wt.repo_root)
        leftover = locked_call(lock, self._remove_if_clean, wt)
        # Only what is still a worktree is committed: in a directory git
        # gave up deleting halfway, its ``.git`` link gone, ``git add``
        # would find the user's checkout around it.
        if leftover and os.path.lexists(wt.wt_dir / ".git"):
            GitWorktreeOps.commit_all(wt.wt_dir, "kiss: commit late-arriving changes")
            leftover = locked_call(lock, self._remove_if_clean, wt)
        if leftover.startswith("git worktree remove failed"):
            return _WorktreeCleanupOutcome.PRESERVED_REMOVAL_REFUSED, leftover
        if leftover:
            return _WorktreeCleanupOutcome.PRESERVED_COMMIT_FAILED, leftover
        self._restore_work_dir_after_teardown(wt)
        return _WorktreeCleanupOutcome.COMMITTED_AND_REMOVED, ""

    @staticmethod
    def _remove_if_clean(wt: GitWorktree) -> str:
        """Remove *wt*'s directory unless it holds uncommitted work.

        The caller holds ``repo_lock(wt.repo_root)``, which the removal
        takes: nothing waits between the check and the removal.  The
        writers of the worktree (Bash, the editors) do not take it, so
        the removal forces nothing (:meth:`GitWorktreeOps.remove_clean`):
        git refuses a worktree with a file written after the check.

        Returns:
            ``""`` once the directory is gone, else what keeps it, the
            directory left as it is: its ``git status --porcelain``
            output, or git's refusal to remove it.
        """
        # Fails closed: a ``git status`` that cannot run reads as a
        # non-empty leftover, never as "all committed".
        leftover = GitWorktreeOps.status_porcelain(wt.wt_dir) if wt.wt_dir.exists() else ""
        return leftover or GitWorktreeOps.remove_clean(wt.repo_root, wt.wt_dir)

    def _finalize_worktree(self, wt: GitWorktree) -> _WorktreeCleanupOutcome:
        """Commit, remove worktree, prune; log why a worktree was preserved.

        Args:
            wt: The worktree to finalize.

        Returns:
            :attr:`_WorktreeCleanupOutcome.COMMITTED_AND_REMOVED` when the
            worktree was cleaned up.
            :attr:`_WorktreeCleanupOutcome.PRESERVED_COMMIT_FAILED` when
            uncommitted changes remain after both the commit and the
            retry — the worktree directory is preserved so no work is
            lost.
        """
        outcome, leftover = self._commit_and_clean_worktree(wt)
        if outcome is _WorktreeCleanupOutcome.PRESERVED_COMMIT_FAILED:
            logger.warning(
                "Worktree has uncommitted changes after commit and retry "
                "(a pre-commit hook rejection, a commit failure, or a "
                "concurrent write); preserving %s\ngit status --porcelain:\n%s",
                wt.wt_dir, leftover,
            )
        elif outcome is _WorktreeCleanupOutcome.PRESERVED_REMOVAL_REFUSED:
            logger.warning("%s; preserving %s", leftover, wt.wt_dir)
        return outcome

    def _do_merge(
        self,
        wt: GitWorktree,
        conflict_resolver: MergeConflictResolver | None = None,
    ) -> tuple[MergeResult, bool, str, str]:
        """Stash, checkout, squash-merge, pop for a worktree branch.

        Serialized under ``repo_lock`` and the cross-process flock so
        concurrent tabs and processes cannot interleave operations on
        the main repository.

        Args:
            wt: The worktree state to merge.
            conflict_resolver: Called as ``(self, wt, user_prompt,
                task_result)`` when the squash merge conflicts, with
                the main tree clean and checked out on the original
                branch, still under the merge locks; it must leave the
                tree clean again unless it returns
                :attr:`MergeResult.SUCCESS` with the merge committed.

        Returns:
            ``(result, resolved_by_agent, stash_warning, cleanup_warning)``
            where *result* is the merge outcome, *resolved_by_agent* is
            True when the merge conflicted and *conflict_resolver*
            completed it, *stash_warning* is non-empty if stash-pop
            failed, and *cleanup_warning* is non-empty when the merge
            succeeded but the task branch could not be deleted.  A dirty
            main tree whose ``git stash push`` failed returns
            :attr:`MergeResult.STASH_FAILED` without touching the repo.
            After :attr:`MergeResult.SUCCESS` *wt* is no longer pending.
        """
        return locked_call(
            repo_lock(wt.repo_root), self._do_merge_locked, wt, conflict_resolver,
        )

    def _do_merge_locked(
        self,
        wt: GitWorktree,
        conflict_resolver: MergeConflictResolver | None,
    ) -> tuple[MergeResult, bool, str, str]:
        """Body of :meth:`_do_merge`; the caller holds ``repo_lock(wt.repo_root)``."""
        original_branch = wt.original_branch
        if original_branch is None:
            return (MergeResult.CHECKOUT_FAILED, False, "", "")
        stash_warning = ""
        cleanup_warning = ""
        resolved_by_agent = False
        with _reclaim_process_lock(wt.repo_root):
            try:
                GitWorktreeOps.ensure_scratch_merge_driver(wt.repo_root)
            except Exception:  # pragma: no cover — filesystem permission error
                logger.warning("Failed to install scratch merge driver", exc_info=True)
            # Resolved here: a stop finds no call between the stash pop
            # and the branch's deletion, each of which is run again.
            key = _repo_key(wt)
            stash_before = GitWorktreeOps.stash_ref(wt.repo_root)
            did_stash: bool | None = False
            merged = ""  # the task branch, once its squash is in
            try:
                did_stash = GitWorktreeOps.stash_if_dirty(wt.repo_root)
                if did_stash is None:
                    return (MergeResult.STASH_FAILED, False, "", "")
                result, resolved_by_agent = self._merge_stashed(
                    wt, original_branch, conflict_resolver,
                )
                if result == MergeResult.SUCCESS:
                    merged = wt.branch
                if did_stash:
                    if result == MergeResult.CHECKOUT_FAILED:
                        if not GitWorktreeOps.stash_pop(wt.repo_root):
                            stash_warning = (
                                "Your uncommitted changes were stashed "
                                "before the failed checkout and could not "
                                "be auto-restored. Run 'git stash pop' to "
                                "recover them."
                            )
                    elif result == MergeResult.SUCCESS:
                        if not GitWorktreeOps.stash_pop(
                            wt.repo_root, wt.branch, wt.baseline_commit,
                        ):
                            stash_warning = (
                                "Your uncommitted changes could not be "
                                "auto-restored after merging the worktree "
                                f"('{wt.branch}'). Run 'git stash pop' to "
                                "recover them."
                            )
                            logger.warning("git stash pop failed after merge of '%s'", wt.branch)
                    else:
                        stash_warning = (
                            "Your uncommitted changes were saved before "
                            "the merge attempt and are safe in "
                            "'git stash'. After resolving the merge, "
                            "run 'git stash pop' to restore them."
                        )
            except BaseException:
                # The runner's stop lands at the first bytecode after
                # whichever git call is in flight (a slow pre-commit
                # hook of the squash commit, say) or inside the
                # resolver, which runs an agent for minutes.  Nothing
                # below runs, so give the user's stashed edits back now.
                # ``stash_if_dirty`` itself may have been interrupted
                # after its ``git stash push``, before it could report
                # True: ``refs/stash`` having moved then proves this
                # merge owns an entry.  A pop above that the stop cut is
                # run again here, after the merge it followed: an entry
                # it had applied is not given back twice.
                owns_stash = bool(did_stash) or (
                    GitWorktreeOps.stash_ref(wt.repo_root) != stash_before
                )
                if owns_stash and not GitWorktreeOps.stash_pop(
                    wt.repo_root, merged, wt.baseline_commit,
                ):
                    self.add_warning(
                        "Your uncommitted changes were stashed before "
                        "the interrupted merge and could not be "
                        "auto-restored. Run 'git stash pop' to "
                        "recover them."
                    )
                raise

            if result == MergeResult.SUCCESS:
                stop: BaseException | None = None
                try:
                    deleted = GitWorktreeOps.delete_branch(wt.repo_root, wt.branch)
                except BaseException as raised:
                    # The stop cut the deletion, the branch perhaps gone.
                    # Nothing is returned then: the warnings are queued,
                    # and the deletion is run again, whole (it is safe
                    # to repeat).
                    stop = raised
                    if stash_warning:
                        self.add_warning(stash_warning)
                    deleted = GitWorktreeOps.delete_branch(wt.repo_root, wt.branch)
                finally:
                    # The task goes with its branch: left pending without
                    # it, a retry would report a merge conflict.
                    self._wts.pop(key, None)
                if not deleted:
                    logger.warning(
                        "Merged branch '%s' could not be deleted; it still exists in %s",
                        wt.branch, wt.repo_root,
                    )
                    cleanup_warning = (
                        f"Merged branch '{wt.branch}' could not be deleted "
                        "and still exists. Run "
                        f"'git branch -D {shlex.quote(wt.branch)}' to "
                        "remove it."
                    )
                if stop is not None:
                    if cleanup_warning:
                        self.add_warning(cleanup_warning)
                    raise stop

        return (result, resolved_by_agent, stash_warning, cleanup_warning)

    def _merge_stashed(
        self,
        wt: GitWorktree,
        original_branch: str,
        conflict_resolver: MergeConflictResolver | None,
    ) -> tuple[MergeResult, bool]:
        """Checkout, squash-merge and resolve for :meth:`_do_merge_locked`.

        Runs with the main tree stashed clean; the caller pops the
        stash afterwards, also when this raises.

        Args:
            wt: The worktree state to merge.
            original_branch: ``wt.original_branch``, known to be set.
            conflict_resolver: See :meth:`_do_merge`.

        Returns:
            ``(result, resolved_by_agent)``: the merge outcome
            (:attr:`MergeResult.CHECKOUT_FAILED` when *original_branch*
            could not be checked out) and whether *conflict_resolver*
            turned a conflict into a success.
        """
        if GitWorktreeOps.current_branch(wt.repo_root) != original_branch:
            ok, err = GitWorktreeOps.checkout(wt.repo_root, original_branch)
            if not ok:
                logger.warning("Cannot checkout '%s': %s", original_branch, err)
                return MergeResult.CHECKOUT_FAILED, False
        user_prompt, task_result = self._commit_context()
        result = GitWorktreeOps.squash_merge(
            wt.repo_root, wt.branch, wt.baseline_commit,
            user_prompt=user_prompt, task_result=task_result, onto=original_branch,
        )
        if result != MergeResult.CONFLICT or conflict_resolver is None:
            return result, False
        result = conflict_resolver(self, wt, user_prompt, task_result)
        return result, result == MergeResult.SUCCESS

    def merge(self, conflict_resolver: MergeConflictResolver | None = None) -> str:
        """Merge every pending task branch into its original branch.

        Every step is idempotent — safe to re-run after a crash.
        Commits any uncommitted changes in each worktree before merging
        it.  If a main working tree has uncommitted changes, they are
        stashed before the merge and restored afterward.  A worktree
        whose merge fails stays pending; the others are still merged.

        Args:
            conflict_resolver: Resolves a merge conflict and completes
                the merge (see :meth:`_do_merge`) instead of this method
                returning the manual-resolution steps.

        Returns:
            One success or error message per worktree, blank-line
            separated.

        Raises:
            RuntimeError: If no worktree task is pending.
        """
        if not self._wts:
            raise RuntimeError("No pending worktree task to merge")
        return "\n\n".join(
            self._merge_one(wt, conflict_resolver) for wt in self.worktrees
        )

    def _merge_one(
        self, wt: GitWorktree, conflict_resolver: MergeConflictResolver | None,
    ) -> str:
        """Merge one pending worktree (see :meth:`merge`); drop it on success.

        Args:
            wt: A pending worktree of this agent.
            conflict_resolver: See :meth:`merge`.

        Returns:
            The success or error message.
        """
        if wt.original_branch is None:
            merge_cmd = _manual_merge_cmd(wt)
            return (
                "Cannot merge: original branch is unknown (likely due to a "
                "crash during setup).  Please specify the target branch "
                "manually:\n"
                f"    git checkout <branch> && {merge_cmd}"
            )

        outcome = self._finalize_worktree(wt)
        if outcome is _WorktreeCleanupOutcome.PRESERVED_REMOVAL_REFUSED:
            return (
                f"Cannot merge: '{wt.branch}' is committed, but git refused to "
                f"remove its worktree. The worktree is preserved at: {wt.wt_dir}\n\n"
                "See why (a locked worktree needs `git worktree unlock` first):\n"
                f"    git worktree remove {shlex.quote(str(wt.wt_dir))}\n\n"
                "Then retry the merge."
            )
        if outcome is not _WorktreeCleanupOutcome.COMMITTED_AND_REMOVED:
            return (
                f"Cannot merge: committing '{wt.branch}' failed "
                "(a pre-commit hook may have rejected the commit). "
                f"The worktree is preserved at: {wt.wt_dir}\n\n"
                "Fix the issue, then commit manually:\n"
                f"    cd {shlex.quote(str(wt.wt_dir))}\n"
                "    git add -A && git commit -m 'agent work'\n\n"
                "Then retry the merge."
            )

        try:
            result, resolved_by_agent, stash_warning, cleanup_warning = self._do_merge(
                wt, conflict_resolver=conflict_resolver,
            )
        except GitDirUnwritableError as exc:
            # The git dir takes no lock file (a link is where it goes):
            # the merge runs under that lock or not at all.
            return (
                f"Cannot merge: {exc}. Nothing was merged; the work is committed "
                f"on branch '{wt.branch}'. Retry the merge once the repository's "
                "git dir takes its lock file again, or discard the branch."
            )
        stash_suffix = ""
        if resolved_by_agent:
            stash_suffix = " The merge agent resolved the conflicts."
        if stash_warning:
            stash_suffix += "\n\n⚠️  " + stash_warning
        if cleanup_warning:
            stash_suffix += "\n\n⚠️  " + cleanup_warning

        if result == MergeResult.CHECKOUT_FAILED:
            return (
                f"Cannot checkout '{wt.original_branch}'.\n"
                "Fix the issue and retry the merge, or discard the branch."
                + stash_suffix
            )

        if result == MergeResult.STASH_FAILED:
            blocking = GitWorktreeOps.status_porcelain(wt.repo_root).strip()
            files = "\n".join("    " + line for line in blocking.splitlines()[:40])
            return (
                "Cannot merge: your uncommitted changes in the main "
                f"repository {wt.repo_root} could not be stashed (git stash push "
                "failed), so the merge was aborted to avoid mixing "
                "them into the merge commit. The worktree branch "
                f"'{wt.branch}' is committed and safe. Blocking files "
                "(git status --porcelain of the main checkout):\n"
                f"{files or '    (none reported)'}\n"
                "Commit or clean up those files, then retry commit_and_merge, "
                "or discard the branch." + stash_suffix
            )

        if result == MergeResult.SUCCESS:
            return f"Successfully merged branch '{wt.branch}'." + stash_suffix

        stash_step = ""
        if stash_warning:
            stash_step = "    git stash pop  # restore your uncommitted changes\n"

        if result == MergeResult.MERGE_FAILED:
            return (
                f"Merge of '{wt.branch}' applied cleanly but the commit "
                "failed (a pre-commit hook may have rejected it). "
                "The branch is kept — retry manually:\n"
                + _merge_fix_steps(wt, _PRECOMMIT_FIX_LINES)
                + "\n" + stash_step + "\nOr discard the branch." + stash_suffix
            )

        return (
            "Merge conflict detected.  Resolve manually:\n"
            + _merge_fix_steps(
                wt,
                "    # resolve conflicts in your editor\n"
                "    git add .\n"
                "    git commit\n",
            )
            + "\n" + stash_step + "\nOr discard the branch."
        )

    def leave_as_is(self) -> str:
        """Detach from the pending worktrees, leaving them untouched on disk.

        Serves the "Do nothing" button of the post-task worktree bar:
        each branch, its worktree directory, and any uncommitted
        changes inside it are left exactly as the task ended.  A
        preserve-for-review marker is persisted on every branch so
        :meth:`GitWorktreeOps.reclaim_orphaned_worktrees` in a future
        process also refuses to silently publish it.

        Returns:
            Messages telling the user where the untouched worktrees are.

        Raises:
            RuntimeError: If no worktree task is pending, or if a
                preserve marker could not be written (that worktree
                stays pending and the bar keeps its controls).
        """
        if not self._wts:
            raise RuntimeError("No pending worktree task to leave as is")
        messages = []
        for wt in self.worktrees:
            if not GitWorktreeOps.save_preserve_marker(wt.repo_root, wt.branch):
                raise RuntimeError(
                    f"Could not record the keep decision for branch "
                    f"'{wt.branch}' (writing the preserve marker to git "
                    "config failed); the worktree is still pending. Retry, "
                    "or merge/discard it instead."
                )
            self._wts.pop(_repo_key(wt), None)
            messages.append(
                f"Left branch '{wt.branch}' and its worktree at "
                f"{wt.wt_dir} as they are. Merge or discard them "
                "manually when you are ready."
            )
        return "\n\n".join(messages)

    def discard(self) -> str:
        """Throw away every pending task branch and worktree.

        The user's checkout keeps its branch; only a checkout of the
        task branch itself is moved back to the branch the task started
        from, so the branch can be deleted.  Every step is idempotent —
        safe to call multiple times.

        Returns:
            One confirmation message per worktree (including a warning
            if checkout to the original branch failed).

        Raises:
            RuntimeError: If no worktree task is pending.
            KISSError: A repository's lock cannot be taken (a link is
                where its file goes, another process keeps it): the
                worktree of that repository is not discarded and stays
                pending, as do those after it; the ones before it are
                discarded.
        """
        if not self._wts:
            raise RuntimeError("No pending worktree task to discard")
        return "\n\n".join(self._discard_one(wt) for wt in self.worktrees)

    def _discard_one(self, wt: GitWorktree) -> str:
        """Discard one pending worktree (see :meth:`discard`).

        Args:
            wt: A pending worktree of this agent.

        Returns:
            The confirmation message.
        """
        return locked_call(repo_lock(wt.repo_root), self._discard_one_locked, wt)

    def _discard_one_locked(self, wt: GitWorktree) -> str:
        """Body of :meth:`_discard_one`; the caller holds ``repo_lock(wt.repo_root)``."""
        checkout_warning = ""
        delete_warning = ""
        with _reclaim_process_lock(wt.repo_root):
            GitWorktreeOps.remove(wt.repo_root, wt.wt_dir)
            self._restore_work_dir_after_teardown(wt)
            # The task never moved the main checkout: the user's branch
            # stays, unless it is the task branch itself (checked out
            # after its worktree was removed), which blocks the delete.
            if wt.original_branch and GitWorktreeOps.current_branch(wt.repo_root) == wt.branch:
                ok, err = GitWorktreeOps.checkout(wt.repo_root, wt.original_branch)
                if not ok:
                    checkout_warning = f"\n⚠️  Could not checkout '{wt.original_branch}': {err}"
            if not GitWorktreeOps.delete_branch(wt.repo_root, wt.branch):
                delete_warning = (
                    f"\n⚠️  Branch '{wt.branch}' could not be deleted "
                    "and still exists.  Switch to a different branch "
                    f"(e.g. 'git checkout <other>') and run "
                    f"'git branch -D {shlex.quote(wt.branch)}' to remove it."
                )
        self._wts.pop(_repo_key(wt), None)
        if delete_warning:
            return f"Partially discarded branch '{wt.branch}'.{checkout_warning}{delete_warning}"
        return f"Discarded branch '{wt.branch}'.{checkout_warning}"

    def _discard_removed_one(self, wt: GitWorktree, tip: str) -> str:
        """Retire the pending *wt*, whose directory is gone, deleting its branch only at *tip*.

        The discard of a worktree found without work (the server's
        ``_discard_if_clean``), which nobody decided on: nothing is
        forced.  A branch that left *tip*, the commit it was verified
        at, or that a worktree checked out again, is kept, and so is
        the worktree's pending entry.

        Args:
            wt: A pending worktree of this agent whose directory was removed.
            tip: The commit its branch was found without work at.

        Returns:
            The confirmation; ``""`` when the worktree stays pending.
        """
        with repo_lock(wt.repo_root), _reclaim_process_lock(wt.repo_root):
            if wt.wt_dir.exists() or not GitWorktreeOps.delete_branch(
                wt.repo_root, wt.branch, tip=tip,
            ):
                return ""
        self._restore_work_dir_after_teardown(wt)
        self._wts.pop(_repo_key(wt), None)
        return f"Discarded branch '{wt.branch}'."

    # ------------------------------------------------------------------
    # Pending worktrees of earlier runs
    # ------------------------------------------------------------------

    def _retire_previous_worktree(self) -> bool:
        """Commit pending worktree changes onto the branch, no merge.

        Called before a new task, a new chat, a stopped or failed task's
        cleanup, or a tab disposal when a worktree of an earlier run is
        still pending: the partial work is committed to its
        ``kiss/wt-*`` branch (recoverable via ``git checkout
        <branch>``), the worktree directory is removed and pruned, and
        the branch is never squash-merged into the user's original
        branch behind their back (a new prompt is not a decision about
        the old task's unmerged work).  When the commit does not happen
        (a hook refusing it) the directory is kept instead, because it
        is then the only copy of the work.

        Returns:
            True when a pending worktree was preserved (or had no
            uncommitted work and was just cleaned up).  False when
            there was nothing to do.  A preserved worktree whose keep
            decision could not be made durable (:meth:`_keep_for_review`)
            still returns True but stays pending (``self._wt`` is still
            set on return).
        """
        if not self._wts:
            return False
        # Undelivered warnings stay: ``add_warning`` appends, so an
        # earlier one (the ``git stash pop`` instructions of an
        # interrupted merge, say) cannot hide this retirement's notice,
        # and dropping it would lose the user's only recovery hint.
        for wt in self.worktrees:
            self._preserve_one_for_review(wt)
        return True

    def _preserve_one_for_review(self, wt: GitWorktree) -> None:
        """Preserve one pending worktree (see :meth:`_retire_previous_worktree`).

        Args:
            wt: A pending worktree of this agent.
        """
        outcome, leftover = self._commit_and_clean_worktree(wt)
        if outcome is _WorktreeCleanupOutcome.PRESERVED_COMMIT_FAILED:
            logger.warning(
                "Worktree '%s' has uncommitted changes after "
                "preserve-for-review (likely a pre-commit hook "
                "rejection); preserving worktree directory %s\n"
                "git status --porcelain:\n%s",
                wt.branch, wt.wt_dir, leftover,
            )
            self.add_warning(
                f"Branch '{wt.branch}' still has uncommitted changes — the "
                f"commit was refused, most likely by a pre-commit hook. Its "
                f"worktree directory {wt.wt_dir} was kept so the work is not "
                f"lost; recover it there. git status --porcelain:\n{leftover}"
            )
        else:
            # Committed either way; a refused removal names what git kept.
            kept = f" Its worktree directory {wt.wt_dir} was kept: {leftover}." if leftover else ""
            self.add_warning(
                f"The unmerged work of the previous task was committed to "
                f"branch '{wt.branch}' (not merged into "
                f"'{wt.original_branch}'). Merge or delete it when you are "
                f"ready.{kept}"
            )
        if self._keep_for_review(wt):
            self._wts.pop(_repo_key(wt), None)
        # Otherwise the worktree is preserved on disk, but the keep
        # decision is not durable yet: keep the claim so a later retry
        # (or an explicit merge/discard) can still make it so.

    def _keep_for_review(self, wt: GitWorktree) -> bool:
        """Make the "keep *wt* for manual review" decision durable.

        The ``kiss-preserve`` marker is the ONLY thing that stops
        :meth:`GitWorktreeOps.reclaim_orphaned_worktrees` — running in
        a fresh process after this one has exited — from squash-merging
        and deleting the parked work, so it fails closed: when the
        ``git config`` write fails the caller must keep ``self._wt``
        and a warning tells the user why the worktree is still pending.

        Args:
            wt: The worktree being kept for review.

        Returns:
            True when the marker is on disk and the in-memory claim may
            be dropped; False when it is not and the claim must stay.
        """
        if GitWorktreeOps.save_preserve_marker(wt.repo_root, wt.branch):
            return True
        logger.warning(
            "Could not record the keep-for-review marker for branch '%s'; "
            "keeping its worktree %s pending on this agent",
            wt.branch, wt.wt_dir,
        )
        self.add_warning(
            f"The keep decision for branch '{wt.branch}' could not be "
            "recorded in git config, so its worktree is still pending on "
            "this tab: merge, discard, or leave it as is explicitly once "
            "git config is writable again."
        )
        return False

    def retire_for_disposal(self) -> bool:
        """Retire the pending worktree because its tab is going away.

        Returns:
            True when this agent no longer holds a worktree claim and
            the caller may drop it; False when the claim is retained
            (the keep decision could not be made durable) and the
            caller must keep this agent reachable so a later disposal
            attempt can retry.
        """
        self._retire_after_task_saved()
        return not self._wts

    def new_chat(self) -> None:
        """Start afresh (the chat page's 'Clear'), preserving any pending worktree.

        The warning the preserve sets is flushed to the attached printer
        now: if the user never runs another task on this agent, no later
        :meth:`run` would flush it.
        """
        self._retire_after_task_saved()
        self._flush_warnings(getattr(self, "printer", None))

    def _retire_after_task_saved(self) -> None:
        """Retire a pending worktree and charge its commit message to the last task.

        Used where the previous task's row is already final (a new
        task, a new chat, a tab disposal): the commit-message model call
        the retirement makes lands on this agent's live counters
        (``bill_to``), which no later save of that row reads, so the
        spend is added to the row and its finished ancestors
        (:func:`~kiss.agents.sorcar.persistence._add_late_task_usage`),
        with a persisted ``usage_info`` carrying each row's new totals
        so a replay shows them, also when the retirement is interrupted
        after the call was billed.  Under the daemon a still-running
        ancestor (the caller of a sub-task whose tab closed) banks the
        spend on its live agent.  A row that is still running is left
        alone: its own final save reads the live counters.
        """
        budget_before, tokens_before, _steps = _agent_usage(self)
        try:
            self._retire_previous_worktree()
        finally:
            budget, tokens, _steps = _agent_usage(self)
            self._charge_last_task(budget - budget_before, tokens - tokens_before)

    def _charge_last_task(self, d_budget: float, d_tokens: int) -> None:
        """Add spend made after the last task's row was saved to that row.

        See :meth:`_retire_after_task_saved`.  The spend is on this
        agent's ledger already, so the row takes it as banked
        (:func:`~kiss.agents.sorcar.persistence._add_late_task_usage`):
        a later snapshot of the ledger carries it and replays nothing.

        Args:
            d_budget: USD to add.
            d_tokens: Tokens to add.
        """
        from kiss.agents.sorcar.persistence import TASK_USAGE_LOCK, _add_late_task_usage

        task_id = _persisted_task_id(self)
        if not task_id or (d_budget <= 0 and d_tokens <= 0):
            return
        printer: Any = getattr(self, "printer", None)
        charge_task_usage = getattr(printer, "charge_task_usage", None)
        if charge_task_usage is not None:
            # The daemon's late-usage policy, which can also reach a
            # running ancestor's live agent.  No live agent of this task
            # is passed: the spend is already on this agent's counters.
            charge_task_usage(None, task_id, d_budget, d_tokens, 0)
            return
        try:
            # Under the lock every final writer holds from its ledger
            # snapshot to its row write: a writer that read the ledger
            # before this mirror would otherwise overwrite it, and a
            # banked mirror leaves no record to replay.
            updated, _running = locked_call(
                TASK_USAGE_LOCK, _add_late_task_usage,
                task_id, d_tokens, d_budget, 0, banked=True,
            )
        except Exception:
            logger.warning("Could not add commit-message spend to task %s", task_id, exc_info=True)
            return
        _append_late_usage_events(updated)
        if updated and printer is not None and hasattr(printer, "broadcast"):
            printer.broadcast({"type": "tasks_updated"})

    # ------------------------------------------------------------------
    # Warnings
    # ------------------------------------------------------------------

    def _memory_dir_note(self, root: Path | None) -> str:
        """Say why this run's memory is not the settings' ``memory_dir``; return the model's note.

        A ``memory_dir`` of the owner's settings that is passed over
        (:func:`_memory_dir`) leaves the run with the pages in *root*.
        The run says why: to its tab at once, as a warning, and to the
        model in a note of the system prompt that asks for it in the
        final answer, which also reaches a run nobody watches.  The
        setting is looked at again for this: each look is judged when
        it is made, the one that chose *root* too.

        Args:
            root: The memory page directory of this run.

        Returns:
            The note to append to the system prompt; ``""`` when the
            settings name no ``memory_dir`` or the one in use.
        """
        from kiss.core.user_config import load_config

        refusal = _memory_dir(load_config())[1]
        if not refusal:
            return ""
        why = MEMORY_DIR_NOT_USED.format(refusal=refusal, root=root)
        self.add_warning(why)
        self._flush_warnings(self.printer)
        return MEMORY_DIR_NOTE.format(why=why)

    def add_warning(self, text: str, *, prepend: bool = False) -> None:
        """Combine *text* with the pending warning atomically.

        Args:
            text: The warning to add.  Joined to the pending warning
                with a newline; becomes the whole warning when none is
                pending.
            prepend: Put *text* before the pending warning instead of
                after it.
        """
        locked_call(self._warning_lock, self._add_warning_locked, text, prepend)

    def _add_warning_locked(self, text: str, prepend: bool) -> None:
        """Body of :meth:`add_warning`; the caller holds ``_warning_lock``."""
        current = self._merge_conflict_warning
        if not current:
            combined = text
        elif prepend:
            combined = f"{text}\n{current}"
        else:
            combined = f"{current}\n{text}"
        self._merge_conflict_warning = combined

    def _flush_warnings(self, printer: Any) -> None:
        """Broadcast and clear the pending warning.

        The take-and-clear happens atomically under ``_warning_lock``
        before the broadcast, so two concurrent flushes never
        broadcast the same warning twice and a warning added
        concurrently survives for the next flush.  A broadcast that
        does not complete puts the warning back, whether the printer
        failed or a Stop ended it (the broadcast waits for the printer's
        delivery lock, where the injected ``KeyboardInterrupt`` lands).
        The take and the put-back each run with the Stop held back, so
        it finds the warning pending or in ``taken``, never in neither.

        Args:
            printer: An object with a ``broadcast(event)`` method, or
                any other value (ignored when ``broadcast`` is absent).
        """
        if printer is None or not hasattr(printer, "broadcast"):
            return
        taken: list[str] = []
        try:
            call_without_injection(locked_call, self._warning_lock, self._take_warning, taken)
            if taken:
                self._broadcast_to_watchers({"type": "warning", "message": taken[0]}, printer)
                taken.clear()
        except Exception:
            logger.debug("warning broadcast failed", exc_info=True)
        finally:
            if taken:
                call_without_injection(self.add_warning, taken[0], prepend=True)

    def _take_warning(self, taken: list[str]) -> None:
        """Move the pending warning, if any, into *taken*; the caller holds ``_warning_lock``."""
        if self._merge_conflict_warning:
            taken.append(self._merge_conflict_warning)
        self._merge_conflict_warning = None

    def _finish_run(self, unwinding: bool) -> None:
        """Release the run's resources, every step regardless of the others.

        The runner's stop injects ``KeyboardInterrupt`` again while the
        task thread is still alive, so a second interrupt can land
        anywhere here, in a step (the bounded job join, a git call, the
        browser shutdown) or between two steps.  The steps are
        therefore literally nested ``try``/``finally`` blocks: every
        bytecode after the first step's call lies inside a ``finally``
        region that runs the remaining steps, so no interrupt can skip
        one (a loop's backedge would be unprotected).  The first
        exception is re-raised after the last step when the run was
        otherwise returning normally (the stop must still be honoured),
        or logged and dropped when the run is already unwinding on an
        exception.

        Order: the browser first (an OS process that would leak for the
        daemon's lifetime), then the run's remaining ``run_agent`` jobs
        (no sub-task outlives its caller; bounded join) and what a
        sub-agent's commands left behind (:meth:`_remove_private_dir`), the preserve
        marker of a worktree left unmerged (so no orphan reclaim in
        another process merges its branch behind the user's back), the
        classifier spend, the per-run hooks, and last the run's final
        word on its spend: a sub-task's fold can land on its own
        thread at any point after the run's last event, so no snapshot
        taken earlier can tell whether that event already carried it
        (the persisted row reads the same totals after ``run`` returns).

        Args:
            unwinding: Whether an exception is already propagating out
                of the run.
        """
        first: BaseException | None = None
        try:
            self._close_browser()
        except BaseException as exc:  # noqa: BLE001 — held, see above
            first = _first_cleanup_error(first, "_close_browser", exc)
        finally:
            try:
                self._kill_remaining_jobs()
            except BaseException as exc:  # noqa: BLE001
                first = _first_cleanup_error(first, "_kill_remaining_jobs", exc)
            finally:
                try:
                    self._mark_unmerged_worktree_preserved()
                except BaseException as exc:  # noqa: BLE001
                    first = _first_cleanup_error(
                        first, "_mark_unmerged_worktree_preserved", exc,
                    )
                finally:
                    try:
                        self._fold_classifier_usage()
                    except BaseException as exc:  # noqa: BLE001
                        first = _first_cleanup_error(first, "_fold_classifier_usage", exc)
                    finally:
                        try:
                            self._release_run_hooks()
                        except BaseException as exc:  # noqa: BLE001
                            first = _first_cleanup_error(first, "_release_run_hooks", exc)
                        finally:
                            try:
                                self._emit_usage_totals()
                            except BaseException as exc:  # noqa: BLE001
                                first = _first_cleanup_error(
                                    first, "_emit_usage_totals", exc,
                                )
        if first is not None and not unwinding:
            raise first

    def _close_browser(self) -> None:
        """Shut down the run's browser tool, dropping it even when the shutdown fails."""
        try:
            if self.web_use_tool:
                self.web_use_tool.close()
        finally:
            self.web_use_tool = None

    def _kill_remaining_jobs(self) -> None:
        """Stop the ``run_agent`` jobs the run neither waited for nor killed.

        Then, whatever that did, what a sub-agent's own commands left
        behind (:meth:`_remove_private_dir`).
        """
        try:
            if kill_jobs_of(self):
                logger.info("stopped run_agent jobs still running at the end of the task")
        finally:
            self._remove_private_dir()

    def _make_private_dir(self) -> None:
        """Make this sub-agent's private folder and publish it on ``_private_dir``.

        The folder is in the agents' temp directory (a resolved path, so
        that the tools compare one).  With a container it is the folder
        of the tools that run on the host; the commands get one of their
        own in there.  The path is published before the folder is made,
        so a Stop that lands as it is made finds the path and
        :meth:`_remove_private_dir` deletes the folder
        (``tempfile.mkdtemp`` returns the path once the folder exists: a
        Stop in between left a folder nobody had the path of).  A path
        the ``mkdir`` failed for is un-published, as it is not this
        run's to delete; a name that is taken is another task's folder,
        and the next name is drawn.  A Stop may also land before the
        ``mkdir``, or before the un-publishing, with a published path
        that is not this run's folder: it is this run's once
        ``_private_dir_made`` holds an item, which the call that makes
        the folder adds.

        Raises:
            OSError: When the folder cannot be made.
        """
        base = kiss_tmp_dir()
        self._private_dir_made = []
        while True:
            path = str(base / f"{SUBAGENT_DIR_PREFIX}{uuid.uuid4().hex[:8]}")
            self._private_dir = path
            try:
                # One call makes the folder and records that it did: a Stop
                # is raised before that call or after it, never in between.
                # A guest's folder is made by Python code, which a Stop can
                # land in: there it is held back until the call has ended.
                if guest.active():
                    call_without_injection(
                        self._private_dir_made.extend, map(_guest_mkdir, (path,), (0o700,)),
                    )
                else:
                    self._private_dir_made.extend(map(os.mkdir, (path,), (0o700,)))
                return
            except OSError as error:
                self._private_dir = None
                if not isinstance(error, FileExistsError):
                    raise

    def _remove_private_dir(self) -> None:
        """End what a sub-agent's commands left running and delete its private folder.

        Its background jobs are killed by their watchers, which get a
        bounded time to; then every process still carrying the folder in
        its environment (:func:`~kiss.core.processes.kill_env_marked`:
        one that left its job's group, a server a foreground command left
        behind); then the folder goes, with the scratch files, job logs,
        spilled output and temp files in it.  Each step runs whatever the
        one before did.  A Stop that lands in the sweep or in the deletion
        (a task's Stop is injected again while its thread lives) does not
        cut them short: both are run again, whole, and the Stop is raised
        once they are done.  A top-level task has no such folder: its jobs
        outlive the run, for the next prompt of the chat.  Nor has a
        sub-agent stopped before it made the folder it had published the
        path of (:meth:`_make_private_dir`): a folder at that path is
        another task's, and nothing of it is touched.
        """
        folder, self._private_dir = self._private_dir, None
        if folder is None or not self._private_dir_made:
            return
        try:
            # The Stop is held back for the step.  Raised as a job's event or
            # future takes its lock, it left that job's watcher blocked for
            # good; raised between two jobs, it left the later ones unasked.
            call_without_injection(_end_jobs, list(self._background_jobs.values()))
        finally:
            stop: KeyboardInterrupt | None = None
            while True:
                try:
                    try:
                        kill_env_marked(f"{SUBAGENT_DIR_ENV}={folder}")
                    finally:
                        try:
                            rmtree_force(folder)
                        except OSError:
                            logger.warning("Could not delete the sub-agent folder %s", folder,
                                           exc_info=True)
                    break
                except KeyboardInterrupt as exc:
                    stop = stop or exc
            if stop is not None:
                raise stop

    def _release_run_hooks(self) -> None:
        """Drop the per-run callbacks so the next run cannot call this run's objects.

        ``context_reset_hook`` is a bound method of this run's
        ``UsefulTools``; left in place it would keep that instance (its
        read cache, stream callback, stop event) alive for the next run
        and be called by a docker run that never installs one.  The
        three hooks of the model loop go too: the progress summaries'
        (``StepSummaries``) remember the session they last wrote for,
        which would keep that session's conversation, model and tools
        on the idle agent.  The run's checkpoints end with it
        (:meth:`UsefulTools.close`).
        """
        self._memory_tools = None
        self._skill_probe = None
        self._ask_user_question_callback = None
        self.pre_step_hook = None
        self.tool_call_guard = None
        self.helper_charge_hook = None
        self.late_helper_charge_hook = None
        self.context_reset_hook = None
        self.llm_call_hook = None
        self.tool_call_hook = None
        self.llm_response_hook = None
        tools, self._useful_tools = self._useful_tools, None
        if tools is not None:
            # Last, with every hook dropped: a Stop landing in its git
            # commands is this step's error and keeps none of them.
            tools.close()

    def _mark_unmerged_worktree_preserved(self) -> None:
        """Record on disk that the pending worktree awaits the user's decision.

        Called when a run ends with ``create_worktree``'s branch still
        unmerged; the marker keeps
        :meth:`GitWorktreeOps.reclaim_orphaned_worktrees` of any later
        process from committing and squash-merging the branch.  When
        the write fails only the in-memory claim protects the branch
        within this process.
        """
        for wt in self.worktrees:
            if not GitWorktreeOps.save_preserve_marker(wt.repo_root, wt.branch):
                logger.warning(
                    "Could not mark branch '%s' as preserved; a reclaim in another "
                    "process may merge it", wt.branch,
                )

    def _charge_side_call_usage(self, budget: float, tokens: int, steps: int, key: str, *,
                                epoch: Any = None, task_id: str = "", model: str = "",
                                parts: tuple[tuple[str, float, int], ...] = ()) -> None:
        """Attribute the spend of a model call made for the run outside its agent loop.

        Such a call (a ``decide`` call, a ``talk`` synthesis, the commit
        message) is charged through :func:`_attribute_side_call_usage`,
        under a key of its own.

        A run with a persisted row and a server printer is charged
        through the printer's ``charge_task_usage`` bridge
        (:func:`~kiss.server.task_update.charge_side_channel_usage`),
        as a dispatched sub-task's spend is: while the row is unfinished
        the spend is banked on the live ledger epoch *epoch* and the
        task's new totals go out as a ``usage_info``; once the row is
        finished (a call that returned after the final save) it is added
        to the row and its finished ancestors with a persisted
        ``usage_info``, so the history and the Spend panel show it.  A
        run with a row but no such printer (a CLI run) gets the same
        row-or-ledger policy from :meth:`_charge_persisted_usage`.
        Without a row the spend goes to the ledger epoch directly.

        A key counts once, where the spend is committed: the ledger
        counts its records by key, and a finished row takes a key in the
        transaction that leaves it as a receipt
        (:func:`~kiss.agents.sorcar.persistence._add_keyed_task_usage`).
        A key the ledger epoch holds is not charged again at all: its
        row may have finished since, from a snapshot of that ledger.
        The bridge decides that itself, under the lock the final save
        holds (:func:`~kiss.server.task_update._key_on_ledger`);
        :meth:`_charge_persisted_usage` does not, so for a run without
        the bridge it is decided here.  A side call emits no
        ``llm_call``, so a row charge also records its *model*, spend
        and tokens under the row
        (:func:`~kiss.agents.sorcar.persistence._record_model_charge`,
        once per key) for the Spend panel's split by model.

        A call that paid two models (*parts*: a refused generation made
        once more on the refusal fallback model of the settings) is one
        charge all the same: *budget* and *tokens* are committed whole
        under *key*, never a part at a time, and only the record under
        the row is one per part, under that part's model and a key
        derived from *key* (``key:<index>``), so a repeated charge
        records each part once.  A part that cost nothing but used
        tokens (a free model) is recorded too, as its ``llm_call``
        would be.  A part whose record is not written (a Stop, or a
        failed write, which is logged) stays with the row's own model
        in the split, as an unwritten record of a call of one model
        does; the charge is whole all the same.

        Args:
            budget: The call's spend in USD.
            tokens: Its tokens.
            steps: Its model calls.
            key: The call's key: a repeated charge counts once.
            epoch: The run's ledger epoch, taken when the call started
                (:func:`side_call_binding`); ``None`` for the current one.
            task_id: The run's persisted row id taken then, or ``""``.
            model: The model the call ran on, or ``""``.
            parts: *budget* and *tokens* split by the model that made
                them, as ``(model, usd, tokens)``; empty for a call of
                *model* alone.
        """
        if task_id:
            charge = getattr(self.printer, "charge_task_usage", None)
            if callable(charge):
                charge(self, task_id, budget, tokens, steps, epoch=epoch, key=key)
            else:
                ledger = epoch if isinstance(epoch, _UsageLedger) else self._usage_ledger_object()
                if not _ledger_totals_and_banked(ledger, key)[3]:
                    self._charge_persisted_usage(task_id, budget, tokens, steps, epoch, key)
            # A call of one model is recorded under the charge's own key,
            # as it always was.
            filings = [(name, cost, used, f"{key}:{index}")
                       for index, (name, cost, used) in enumerate(parts)]
            for name, cost, used, part_key in filings or [(model, budget, tokens, key)]:
                if not name or (cost <= 0 and used <= 0):
                    continue
                try:
                    _record_model_charge(task_id, name, cost, used, part_key)
                except Exception:
                    logger.warning("side call spend of %s not filed under %s", task_id,
                                   name, exc_info=True)
            return
        _attribute_sub_usage(self, budget, tokens, steps, epoch=epoch, key=key)

    def _charge_persisted_usage(self, task_id: str, budget: float, tokens: int, steps: int,
                                epoch: Any, key: str) -> None:
        """Add late spend to the finished row *task_id*, else bank it on the ledger (no daemon).

        The daemon's late-charge policy
        (:func:`~kiss.server.task_update.charge_side_channel_usage`) for
        a run with a persisted row but no server printer (a CLI run),
        held under ``TASK_USAGE_LOCK`` as there: the row's final save
        takes that lock too, so the save cannot land between the row
        check and the bank and leave the spend in a ledger nothing reads
        again.  A finished row gets the spend added, with its finished
        ancestors, each with a persisted ``usage_info`` carrying its new
        totals; an unfinished row (or none) leaves the spend on the
        ledger epoch *epoch*, which the final save reads.  A running
        ancestor's live agent is out of reach without the daemon's
        registry: its share stays on the finished rows, and a keyed
        charge's is recorded for that row's final save to settle
        (:func:`~kiss.agents.sorcar.persistence._add_keyed_task_usage`).
        A failure is logged, never raised, as the daemon's bridge does.

        Args:
            task_id: The run's persisted row id.
            budget: USD spent.
            tokens: Tokens spent.
            steps: Model calls made.
            epoch: The run's ledger epoch, or ``None`` for the current one.
            key: The call's ledger key (see :meth:`_charge_side_call_usage`).
        """
        from kiss.agents.sorcar.persistence import TASK_USAGE_LOCK

        try:
            locked_call(TASK_USAGE_LOCK, self._charge_persisted_usage_locked,
                        task_id, budget, tokens, steps, epoch, key)
        except Exception:
            logger.warning("late spend of task %s not charged", task_id, exc_info=True)

    def _charge_persisted_usage_locked(self, task_id: str, budget: float, tokens: int,
                                       steps: int, epoch: Any, key: str) -> None:
        """The charge of :meth:`_charge_persisted_usage` (``TASK_USAGE_LOCK`` held)."""
        from kiss.agents.sorcar.persistence import (
            _add_keyed_task_usage,
            _add_late_usage,
            _unpublished_keyed_charge,
        )

        if key:
            charged = _add_keyed_task_usage(task_id, key, tokens, budget, steps)
            if charged is None:
                # The finished row took this key before: the caller's second
                # charge.  A Stop may have cut the first between its commit and
                # its events: persist the totals the latest events still miss.
                updated = _unpublished_keyed_charge(task_id, key)[0]
                if not updated:
                    return
            else:
                updated = charged[0]
        else:
            added = _add_late_usage(task_id, tokens, budget, steps)
            if added is None:
                return  # kept for the row, which is sealed away: nothing to bank
            updated = added[0]
        if not updated:
            _attribute_sub_usage(self, budget, tokens, steps, epoch=epoch, key=key)
            return
        _append_late_usage_events(updated)
        printer: Any = getattr(self, "printer", None)
        if printer is not None and hasattr(printer, "broadcast"):
            # The history lists show the rows' new totals.
            printer.broadcast({"type": "tasks_updated"})

    def _guard_tool_call(self, name: str, args: dict[str, Any]) -> str | None:
        """The run's tool-call guard: every reason a call is rejected, first one wins."""
        return (
            self._block_finish_when_user_message_pending(name, args)
            or self._block_finish_with_live_jobs(name, args)
            or self._guard_worktree(name, args)
        )


def _budget_arg(text: str) -> float:
    """Parse and validate a ``--max-budget`` command-line value.

    Plain ``float`` would accept ``nan`` and infinities, and the budget
    checks compare with ``>=`` / ``<= 0`` — a NaN cap makes both
    comparisons false and silently disables budget enforcement, so
    non-finite and non-positive values are rejected here.

    Args:
        text: The raw command-line value.

    Returns:
        The budget as a positive finite float.

    Raises:
        argparse.ArgumentTypeError: If *text* is not a number or is not
            a positive finite value.
    """
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid budget value: {text!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(
            f"budget must be a positive finite number, got {text!r}"
        )
    return value


def _ask_user_in_terminal(question: str) -> str:
    """Print *question* on the terminal and return the user's typed reply.

    Used as the ``ask_user_question_callback`` of :func:`main` so the
    agent's ``ask_user_question`` tool works when the agent runs from a
    shell instead of the kiss-web UI.

    Args:
        question: The question the agent wants the user to answer.

    Returns:
        The line the user typed, or an empty string on end-of-file.
    """
    print(f"\n{question}")
    try:
        return input("> ")
    except EOFError:
        return ""


def main() -> None:
    """Run a :class:`SorcarAgent` on a task given on the command line.

    Installed as the ``sorcar`` console script.  The task comes from
    exactly one of two required, mutually exclusive options: ``-t
    TASK`` runs the given string, and ``-f FILE`` runs the file's
    content as the task.  The agent works in ``$KISS_WORKDIR`` —
    exported by the ``~/.local/bin/sorcar`` wrapper the installer
    writes, so the agent acts on the directory the user
    invoked ``sorcar`` from — falling back to the current directory.
    Exits with status 0 when the agent reports success and 1 otherwise.
    """
    parser = argparse.ArgumentParser(
        prog="sorcar",
        description="Run the KISS SorcarAgent on a task.",
        epilog='example: sorcar -t "Summarize README.md"',
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "-t",
        "--task",
        default=None,
        help="the task for the agent",
    )
    source.add_argument(
        "-f",
        "--file",
        default=None,
        help="file whose content is used as the task",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="",
        help="LLM model name (default: best model for the configured API keys)",
    )
    parser.add_argument(
        "-b",
        "--max-budget",
        type=_budget_arg,
        default=None,
        help="maximum budget in USD for the task",
    )
    parser.add_argument(
        "--work-dir",
        default="",
        help="directory the agent works in (default: $KISS_WORKDIR or the"
        " current directory)",
    )
    args = parser.parse_args()

    if args.file is not None:
        try:
            task = Path(args.file).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            # UnicodeError too: a non-UTF-8 file must surface as the
            # same status-2 usage error as an unreadable one, not as an
            # uncaught UnicodeDecodeError traceback with exit status 1.
            parser.error(f"cannot read task file {args.file!r}: {exc}")
        if not task:
            parser.error(f"task file {args.file!r} is empty")
    else:
        task = args.task.strip()
        if not task:
            parser.error(
                'task must not be empty, e.g.: sorcar -t "Summarize README.md"'
            )

    model_name = args.model or get_default_model()
    if model_name == "No model":
        parser.exit(
            1,
            "sorcar: no model available — set at least one API key"
            " (e.g. ANTHROPIC_API_KEY) in the environment\n",
        )

    work_dir = args.work_dir or os.environ.get("KISS_WORKDIR") or os.getcwd()
    # Interactive terminals get the verbose console printer, which
    # already displays the formatted result at the end of the run —
    # printing the raw YAML again would show it twice.  Piped/redirected
    # stdout gets exactly the raw YAML result and nothing else.
    verbose = sys.stdout.isatty()
    # The daemon's agent class (imported here: its module imports this
    # one).  It allocates the run's ``history.db`` row before the run
    # and, with nobody else persisting the outcome (the daemon does it
    # for its own runs under ``_skip_persistence``), saves the result,
    # verdict, usage and a replayable event stream on that row itself;
    # a skipped save would leave the row's "Agent Failed Abruptly"
    # sentinel behind for every CLI run.
    from kiss.agents.sorcar.chat_sorcar_agent import ChatSorcarAgent
    from kiss.agents.sorcar.daemon_client import CRON_JOB_ENV

    agent = ChatSorcarAgent("Sorcar CLI")
    # The command-line prompt is the user's own, unless the scheduler
    # invoked the CLI as a command job. No daemon stamps this run.
    agent.automatic = False
    agent.is_cron_job = os.environ.get(CRON_JOB_ENV) == "1"
    result = agent.run(
        model_name=model_name,
        prompt_template=task,
        work_dir=work_dir,
        max_budget=args.max_budget,
        verbose=verbose,
        ask_user_question_callback=_ask_user_in_terminal,
    )
    if not verbose:
        print(result)
    for wt in agent.worktrees:
        sys.stderr.write(
            f"sorcar: the task left its work unmerged on branch '{wt.branch}' "
            f"(worktree {wt.wt_dir}); merge or delete it when you are ready.\n"
        )
    # headless imports this module at import time: resolved here, not at the top.
    from kiss.agents.sorcar.headless import _result_success

    raise SystemExit(0 if _result_success(result) else 1)
