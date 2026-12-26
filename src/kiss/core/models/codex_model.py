# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Codex model implementation — uses the ``codex`` CLI as an LLM backend.

This lets you use OpenAI models through a ChatGPT subscription.  With
``codex_use_subscription`` on (the default) the CLI runs in
:func:`codex_cli_env` — the daemon's environment minus ``OPENAI_API_KEY``
/ ``CODEX_API_KEY``, plus the panel's ``CODEX_ACCESS_TOKEN`` — so a turn
bills the ChatGPT plan the user is logged in to (``codex login``) rather
than API tokens, and a CLI logged in with an API key is refused.  Off,
the CLI gets ``CODEX_API_KEY`` (the variable it actually reads) from the
``OPENAI_API_KEY`` the rest of KISS uses.

KISS drives Codex as a plain language model, not as a coding agent: the
model invokes ``codex exec --json`` with every native tool switched off
(:data:`CODEX_LOCKDOWN_ARGS` — read-only sandbox, no shell / exec / web
search / sub-agents / apps / user config with its MCP servers / hooks /
skills / AGENTS.md) and with KISS's system prompt, behind
:data:`CODEX_INSTRUCTIONS_PREAMBLE`, installed through
``model_instructions_file`` in place of Codex's built-in instructions.

KISS-level tools reach the model two ways.  Within a ``KISSAgent`` step
(:meth:`CodexModel.native_tools_exposed`) every tool but ``finish`` is
served to Codex as the ``kiss`` MCP server
(:mod:`kiss.core.models.codex_mcp_bridge`), so Codex calls them natively
during the turn — as many as it likes — and each call runs in the KISS
process through the agent's usual executor; the calls are replayed into
the conversation afterwards so the next, ephemeral turn sees them in its
transcript.  ``finish`` (and every tool, outside an agent step) uses the
text-based ``tool_calls`` protocol
(:meth:`CodexModel.generate_and_process_with_tools`), the same approach
:class:`kiss.core.models.claude_code_model.ClaudeCodeModel` and DeepSeek
R1 in :mod:`kiss.core.models.openai_compatible_model` use.  The JSONL
event stream on stdout carries the answer and the usage.
"""

import base64
import contextlib
import functools
import importlib.metadata
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from typing import IO, TYPE_CHECKING, Any

from kiss.core import stop_signal
from kiss.core.kiss_error import KISSError
from kiss.core.locked import locked
from kiss.core.models.codex_mcp_bridge import ToolBridge, toml_value
from kiss.core.models.model import (
    _STOP_POLL_SECONDS,
    Attachment,
    CLITextModel,
    ThinkingCallback,
    TokenCallback,
    _iter_jsonl,
    environ_without,
    render_tool_call,
    text_call_id,
)
from kiss.core.models.stream_abort import stop_error
from kiss.core.processes import (
    _pipe_readable,
    kill_process_tree,
    popen_process_group,
    run_process_group,
    start_process_group,
)
from kiss.core.tool_interrupt import call_without_injection

if TYPE_CHECKING:
    import tiktoken

logger = logging.getLogger(__name__)


# ``codex exec`` flags that turn the coding agent into a bare model: the
# user's ``config.toml`` (MCP servers, hooks, providers) is not loaded
# (``--ignore-user-config``; auth.json still is), no command execution
# (``shell_tool`` / ``unified_exec``), a read-only sandbox so the
# ``apply_patch`` tool some models carry is rejected, no sub-agents
# (``agents.enabled``), no web search, apps, plugins, hooks, memories,
# image or browser tools, no skill descriptions
# (``skills.max_context_tokens`` at its minimum) and no AGENTS.md
# (``project_doc_max_bytes``).  Verified against codex-cli 0.163.
# ``code_mode_host`` stays on: 0.163 routes MCP tool calls through it, so
# switching it off would cut the ``kiss`` MCP server off too ("code-mode
# host is disabled").  With the shell tools off, the host's JavaScript
# cell reaches nothing but the same tools (no ``require``, ``fetch`` or
# ``process``), so it widens nothing.
# Known residual: the CLI has no switch for skill discovery (only per-skill
# ``[[skills.config]]`` entries), so a ``$name`` in the conversation that
# matches a skill installed on the machine (``~/.agents/skills``,
# ``.agents/skills`` up the repo, ``/etc/codex/skills``) still appends
# that SKILL.md to the request as extra text; it has no tools to act on.
CODEX_LOCKDOWN_ARGS: tuple[str, ...] = (
    "--ephemeral",
    "--ignore-user-config",
    "--sandbox", "read-only",
    "-c", "agents.enabled=false",
    "-c", 'web_search="disabled"',
    "-c", "project_doc_max_bytes=0",
    "-c", "skills.max_context_tokens=1",
    "--disable", "shell_tool",
    "--disable", "unified_exec",
    "--disable", "apps",
    "--disable", "plugins",
    "--disable", "view_image",
    "--disable", "sleep_tool",
    "--disable", "skill_search",
    "--disable", "image_generation",
    "--disable", "computer_use",
    "--disable", "browser_use",
    "--disable", "goals",
    "--disable", "hooks",
    "--disable", "tool_suggest",
    "--disable", "memories",
)

# Opens the instructions file every turn.  The model still sees Codex's
# ``<environment_context>`` (cwd, approval policy, the read-only sandbox):
# without this it refuses to write files through KISS's tools, believing
# the sandbox applies to them.
CODEX_INSTRUCTIONS_PREAMBLE = (
    "You are a model inside the KISS agent framework. Codex's own tools are "
    "disabled: the <environment_context> block (cwd, approval_policy, "
    "sandbox_mode such as read-only, network_access) describes only those "
    "disabled built-in tools and does NOT apply to the tools of the `kiss` "
    "MCP server or to the tools described in this prompt. Those tools are "
    "executed by KISS outside of Codex with full read and write access to "
    "the file system, so use them freely for every file, shell and web "
    "operation.\n\n"
)

# Added to the preamble while the KISS tools are served over MCP: the
# text-based protocol below then describes ``finish`` alone.
CODEX_MCP_TOOLS_NOTE = (
    "Call the `kiss` MCP server's tools directly, as native tools, as often "
    "as the task needs within one turn. Only the tools listed under "
    "'Available Tools' below (`finish`) are called with the JSON "
    "`tool_calls` block described there; emit that block at the end of your "
    "answer when the task is complete.\n\n"
)

# How long Codex waits for one call to a KISS tool.  A KISS tool can run
# for hours (``run_parallel``, a build under ``Bash``); the agent's Stop
# button, not this timeout, is the way to end such a call early.
CODEX_MCP_TOOL_TIMEOUT_SECONDS = 24 * 60 * 60

# How long Codex waits for the proxy that serves the KISS tools to start.
# Its own 30 s end the turn for good (a ``KISSError``) on a machine that
# is slower to start Python: 240 interpreters starting at once took 18 s
# on an 80-core Windows machine, 480 took 33 s.  The bound on a silent
# CLI (``model_config["timeout"]``) covers the wait instead, and the turn
# it ends is retried.
CODEX_MCP_STARTUP_TIMEOUT_SECONDS = 24 * 60 * 60

# A reasoning summary line that is only a bold markdown title.  OpenAI's
# backend sends Codex models' summaries as such titles alone
# (``**Running baseline tests**``); the Thinking panel shows plain text.
_BOLD_TITLE_LINE = re.compile(r"^\*\*([^*\n]+)\*\*$", re.MULTILINE)

# Credentials ``codex exec`` prefers over the ChatGPT login: with
# ``CODEX_API_KEY`` in its environment a turn bills API tokens even when
# the user is logged in to a plan (codex-rs/login/src/auth/manager.rs
# ``load_auth``); older CLIs read ``OPENAI_API_KEY`` the same way.
_API_KEY_ENV_VARS: tuple[str, ...] = ("OPENAI_API_KEY", "CODEX_API_KEY")

SUBSCRIPTION_HINT = (
    "Codex is set to bill your ChatGPT subscription (Settings > Codex): sign "
    "in with ChatGPT from that panel (or run `codex login` on this machine), "
    "paste a Codex access token there, or turn the switch off to use "
    "OPENAI_API_KEY."
)
API_KEY_LOGIN_ERROR = (
    "The codex CLI is logged in with an API key (`codex login --with-api-key`), "
    "which would bill per token. Run `codex logout` and sign in with ChatGPT, "
    "or turn the Codex subscription switch off."
)


def codex_api_key_login() -> bool:
    """Report whether the ``codex`` CLI's saved login is an API key.

    Reads ``auth.json`` under ``CODEX_HOME`` (default ``~/.codex``), the
    file ``codex login`` writes: ``{"auth_mode": "apikey", "OPENAI_API_KEY":
    ...}`` after ``codex login --with-api-key``, ``"auth_mode": "chatgpt"``
    with ``tokens`` after a ChatGPT sign-in.  A file without ``auth_mode``
    (older CLIs) counts as an API-key login whenever it holds a key: the
    CLI picks a saved key over saved tokens.  A missing or unreadable file
    is not an API-key login.  Cheap enough to run before every turn, so a
    ``codex logout`` mid-session takes effect at once.

    Returns:
        ``True`` when a turn with the subscription switch on (which strips
        the key variables) would still bill the saved API key per token.
    """
    home = os.environ.get("CODEX_HOME") or os.path.join(os.path.expanduser("~"), ".codex")
    try:
        with open(os.path.join(home, "auth.json"), encoding="utf-8") as f:
            auth = json.load(f)
    except (OSError, ValueError):
        return False
    if not isinstance(auth, dict):
        return False
    mode = auth.get("auth_mode")
    if mode is not None:
        return bool(mode == "apikey")
    return bool(auth.get("OPENAI_API_KEY"))


# Stderr lines of ``codex login status`` -> the panel's ``authMethod``.
_LOGIN_STATUS_METHODS: tuple[tuple[str, str], ...] = (
    ("Logged in using ChatGPT", "chatgpt"),
    ("Logged in using an API key", "api_key"),
    ("Logged in using personal access token", "access_token"),
    ("Logged in using access token", "access_token"),
    ("Logged in using workload identity", "workload_identity"),
    ("Logged in using Amazon Bedrock", "bedrock"),
)

_ANSI_ESCAPES = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_DEVICE_URL = re.compile(r"https://\S+")
_DEVICE_CODE = re.compile(r"^[A-Z0-9]{4,}-[A-Z0-9]{4,}$")


def codex_cli_env() -> dict[str, str]:
    """Return the environment a ``codex/`` turn runs the CLI in.

    With ``DEFAULT_CONFIG.codex_use_subscription`` on: a copy of
    ``os.environ`` without :data:`_API_KEY_ENV_VARS`, so the CLI falls
    through to the subscription credentials — ``CODEX_ACCESS_TOKEN`` (set
    here from ``DEFAULT_CONFIG`` when the settings panel holds one) or
    the ``codex login`` entry in ``~/.codex/auth.json``.  Off: the
    daemon's environment with ``CODEX_API_KEY`` — the only key variable
    this CLI reads — defaulted from ``OPENAI_API_KEY`` (environment or
    settings panel), so the API key the rest of KISS uses bills the turn.

    Returns:
        The child environment.
    """
    from kiss.core.config import DEFAULT_CONFIG

    return _codex_cli_env_for(
        bool(DEFAULT_CONFIG.codex_use_subscription), DEFAULT_CONFIG.CODEX_ACCESS_TOKEN
    )


def _codex_cli_env_for(use_subscription: bool, access_token: str) -> dict[str, str]:
    """:func:`codex_cli_env` for one reading of the subscription switch and the panel's token.

    The caller reads each exactly once: a settings save on the server
    thread can change them at any time, and an environment built from
    both states of the switch would keep the key variables and add the
    token (the CLI then bills the key).  A caller that also reports the
    two (:func:`codex_auth_status`) reports the switch it passed here
    and the token of the environment returned.
    """
    from kiss.core.config import DEFAULT_CONFIG

    env = environ_without(_API_KEY_ENV_VARS if use_subscription else ())
    if use_subscription:
        if access_token:
            env["CODEX_ACCESS_TOKEN"] = access_token
    elif not env.get("CODEX_API_KEY"):
        api_key = env.get("OPENAI_API_KEY") or DEFAULT_CONFIG.OPENAI_API_KEY
        if api_key:
            env["CODEX_API_KEY"] = api_key
    return env


def _launch_billing() -> tuple[dict[str, str], bool, bool]:
    """Read the environment of a ``codex exec`` launched now and who pays for its turn.

    The one launch-time reading of the billing mode: a turn runs the CLI
    by it (:meth:`CodexModel._prepare_turn_env`) and the model picker
    prices the ``codex/`` models by it (:func:`codex_api_billed`).

    Returns:
        The environment (:func:`codex_cli_env`), whether the subscription
        switch is on, and whether the CLI would bill an API key: a
        ``CODEX_API_KEY`` in its environment, or a key saved by ``codex
        login --with-api-key`` (:func:`codex_api_key_login`) when the
        environment has neither a key variable nor a
        ``CODEX_ACCESS_TOKEN``, which the CLI reads first.
    """
    from kiss.core.config import DEFAULT_CONFIG

    use_subscription = bool(DEFAULT_CONFIG.codex_use_subscription)
    env = _codex_cli_env_for(use_subscription, DEFAULT_CONFIG.CODEX_ACCESS_TOKEN)
    api_billed = bool(env.get("CODEX_API_KEY")) or (
        not env.get("CODEX_ACCESS_TOKEN") and codex_api_key_login()
    )
    return env, use_subscription, api_billed


def codex_api_billed() -> bool:
    """Report whether a ``codex/`` turn launched now would be API spend.

    The launch-time reading (:func:`_launch_billing`).

    Returns:
        ``True`` when the turn would be billed at the prices of its API
        model (:func:`codex_api_model`).  ``False`` when the ChatGPT plan
        would pay, and with the subscription switch on whatever the
        login: a turn a saved API key would pay for is then refused
        (:data:`API_KEY_LOGIN_ERROR`), so nothing is billed.
    """
    _, use_subscription, api_billed = _launch_billing()
    return api_billed and not use_subscription


def codex_api_model(model_name: str) -> str:
    """Return the API model id of the ``codex/`` model *model_name*.

    The name after the prefix, an effort alias as its base
    (``codex/gpt-6-astra-xhigh`` -> ``gpt-6-astra``): the model the CLI
    is launched with (``-m``), and the catalog name an API-billed turn
    is priced under.  ``default`` leaves the model to the CLI's
    configuration, which only the CLI can name
    (:func:`codex_default_model`).

    Args:
        model_name: A ``codex/`` catalog name.

    Returns:
        The model id, without the prefix.
    """
    from kiss.core.models.model_info import _strip_thinking_alias

    return _strip_thinking_alias(model_name).removeprefix("codex/")


def codex_auth_status(timeout: float = 30.0) -> dict[str, Any]:
    """Report how the ``codex`` CLI would authenticate a ``codex/`` turn.

    Runs ``codex login status`` in :func:`codex_cli_env` and
    maps its one-line answer (printed on stderr) to ``loggedIn`` and
    ``authMethod`` — ``chatgpt``, ``api_key``, ``access_token``,
    ``workload_identity``, ``bedrock`` or ``none`` — plus ``installed``
    (the CLI was found), ``useSubscription`` (the switch), ``hasToken``
    (a ``CODEX_ACCESS_TOKEN`` is configured), ``detail`` (the CLI's own
    line) and, when the CLI could not be run or answered something
    unknown, ``error`` with the reason.  The switch is read once and
    the environment of the probe is built first, before the CLI is
    looked for, and the answer names what that environment holds: a
    settings save while the CLI is found and run (it puts a token in
    ``os.environ``, which the probe would inherit) cannot make the
    answer name one setting beside the login state of the other.  Never
    raises: the settings panel shows whatever this returns.

    Args:
        timeout: Seconds to wait for the CLI.

    Returns:
        The status dict.
    """
    from kiss.core.config import DEFAULT_CONFIG

    use_subscription = bool(DEFAULT_CONFIG.codex_use_subscription)
    env = _codex_cli_env_for(use_subscription, DEFAULT_CONFIG.CODEX_ACCESS_TOKEN)
    status: dict[str, Any] = {
        "installed": False,
        "loggedIn": False,
        "authMethod": "none",
        "useSubscription": use_subscription,
        "hasToken": bool(env.get("CODEX_ACCESS_TOKEN")),
    }
    path = find_codex_executable()
    if path is None:
        status["error"] = "Codex CLI ('codex') not found on PATH."
        return status
    status["installed"] = True
    try:
        proc = run_process_group([path, "login", "status"], timeout, env=env)
    except subprocess.TimeoutExpired:
        status["error"] = f"`codex login status` timed out after {timeout:g}s"
        return status
    except OSError as e:
        status["error"] = f"`codex login status` failed: {e}"
        return status
    detail = (proc.stderr.strip() or proc.stdout.strip())[:300]
    status["detail"] = detail
    for prefix, method in _LOGIN_STATUS_METHODS:
        if detail.startswith(prefix):
            status["loggedIn"] = True
            status["authMethod"] = method
            return status
    if not detail.startswith("Not logged in"):
        status["error"] = (
            f"`codex login status` (exit {proc.returncode}) answered: {detail or '(nothing)'}"
        )
    return status


# The device login whose CLI is still alive (polling for the user to
# enter its code): the prompt it printed, the process and the time
# (``time.monotonic()``) the code runs out, or ``None``.
# ``_device_login_lock`` is held for the whole start of a login, so
# calls serialise: the one made while another is waiting for its code
# gets that code.
_device_login_lock = threading.Lock()
_device_login: "tuple[dict[str, Any], subprocess.Popen[str], float] | None" = None

#: How long a device-login code can be entered ("expires in 15 minutes"),
#: which is how long the CLI polls for it and the settings panel for the
#: login.
_DEVICE_CODE_SECONDS = 15 * 60.0

#: How long after that the CLI may take to exit before it is ended.
_DEVICE_LOGIN_EXIT_GRACE_SECONDS = 60.0

#: What is kept of the device-login CLI's stderr: its last lines, which
#: say why it failed.
_STDERR_KEPT_LINES = 20

#: The most of the device-login CLI's output read at once: a longer line
#: is read, and kept, in pieces of this size.
_READ_CHARS = 4096


def codex_device_login(timeout: float = 60.0) -> dict[str, Any]:
    """Start ``codex login --device-auth`` and return what the user must do.

    The CLI prints a verification URL and a one-time code, then keeps
    polling (for up to 15 minutes) until the user has entered the code
    in a browser, at which point it stores the ChatGPT login in
    ``~/.codex/auth.json``.  This returns as soon as the URL and code
    appear — ``{"url": ..., "code": ...}`` — and leaves the CLI polling,
    reaped by a daemon thread when it exits (:func:`_finish_device_login`
    ends one that outlives its code); the settings panel polls
    :func:`codex_auth_status` to learn that the login completed.  On
    failure it returns ``{"error": reason}`` instead.  Runs in
    :func:`codex_cli_env` so no API key is involved.

    One login at a time: while the CLI of an earlier call is still
    alive and its code has not run out, that code is the one the user
    can enter, so a call returns that same prompt instead of starting a
    second CLI (another surface's click, a retry); calls serialise, so
    one made while the earlier CLI is still printing gets its code too,
    when it appears within the call's own *timeout*.

    Args:
        timeout: Seconds to wait for the URL and code to appear, the
            wait for an earlier call that is still starting included.

    Returns:
        ``{"url", "code"}`` or ``{"error"}``.
    """
    global _device_login
    deadline = time.monotonic() + timeout
    if not _device_login_lock.acquire(timeout=max(timeout, 0)):
        return {
            "error": f"`codex login --device-auth` printed no login code within {timeout:g}s: "
            "an earlier login is still starting"
        }
    try:
        if _device_login is not None:
            prompt, proc, expires = _device_login
            # The time first: past it the CLI is its finisher's alone to
            # reap, so the pid the finisher ends is still the CLI's.
            if time.monotonic() < expires and proc.poll() is None:
                return dict(prompt)
            _device_login = None
        path = find_codex_executable()
        if path is None:
            return {"error": "Codex CLI ('codex') not found on PATH."}
        env = codex_cli_env()
        if time.monotonic() >= deadline:
            # The wait for an earlier login, for the CLI to be found or
            # for its environment took the time: a CLI started now
            # would be killed before it could print its code.
            return {
                "error": f"`codex login --device-auth` printed no login code within {timeout:g}s: "
                "no time was left to start it"
            }
        try:
            # The child leads its own process group: the npm ``codex``
            # command is a Node wrapper around the native binary, so
            # killing the wrapper alone would leave the binary (and the
            # pipes) alive, see :func:`kill_process_tree`.
            proc = popen_process_group(
                [path, "login", "--device-auth"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
        except OSError as e:
            return {"error": f"`codex login --device-auth` failed to start: {e}"}
        prompt = {}
        # Both pipes are read on their own threads.  Stderr: the CLI's
        # log lines go there, and a child that fills the pipe (64 KiB)
        # before it prints the code would otherwise block and never
        # print it.  Stdout: a read of the pipe returns only once every
        # holder of its write end is gone, so a descendant that escaped
        # the timeout's group kill into its own session would hold this
        # thread (and the login lock) for as long as it lived; the wait
        # below is for the reader's signal instead, with the deadline,
        # and leaves the pipe to its reader.  Both read on for as long
        # as the CLI polls and keep the prompt and the end of stderr
        # only.
        assert proc.stdout is not None and proc.stderr is not None
        printed = threading.Event()
        stderr_lines: deque[str] = deque(maxlen=_STDERR_KEPT_LINES)
        drain = threading.Thread(
            target=_keep_last_lines,
            args=(proc.stderr, stderr_lines),
            name="codex-device-login-stderr",
            daemon=True,
        )
        try:
            drain.start()
            threading.Thread(
                target=_read_device_prompt,
                args=(proc.stdout, prompt, printed, deadline),
                name="codex-device-login-stdout",
                daemon=True,
            ).start()
            expired = not printed.wait(deadline - time.monotonic())
            if expired or "url" not in prompt or "code" not in prompt:
                kill_process_tree(proc)
                proc.wait()
                drain.join(timeout=_STDERR_DRAIN_GRACE_SECONDS)
                within = f" within {timeout:g}s" if expired else ""
                return {
                    "error": f"`codex login --device-auth` printed no login code{within}: "
                    + ("".join(stderr_lines).strip()[:300] or "(no output)")
                }
            _device_login = (prompt, proc, time.monotonic() + _DEVICE_CODE_SECONDS)
            threading.Thread(
                target=_finish_device_login,
                args=(proc, drain, stderr_lines),
                name="codex-device-login",
                daemon=True,
            ).start()
        except RuntimeError as e:
            # A reader or the finisher could not start (no thread left):
            # the CLI would be nobody's to read or reap, so it ends here.
            _device_login = None
            kill_process_tree(proc)
            proc.wait()
            return {"error": f"`codex login --device-auth` could not be watched: {e}"}
        return dict(prompt)
    finally:
        _device_login_lock.release()


#: How long the device-login threads wait for the stderr drain after the
#: CLI exited: a grandchild that escaped the kill may still hold the pipe.
_STDERR_DRAIN_GRACE_SECONDS = 5.0


def _pieces(stream: IO[str]) -> Iterator[str]:
    """The lines of *stream* until EOF, a line over ``_READ_CHARS`` in pieces of that size."""
    return iter(functools.partial(stream.readline, _READ_CHARS), "")


def _keep_last_lines(stream: IO[str], lines: "deque[str]") -> None:
    """Read *stream* to EOF into *lines*, a bounded deque that keeps the last ones."""
    lines.extend(_pieces(stream))


def _read_device_prompt(
    stream: IO[str], prompt: dict[str, Any], printed: threading.Event, deadline: float
) -> None:
    """Read the device-login CLI's stdout to EOF, storing its URL and code in *prompt*.

    *printed* is set once both are stored, when that is before
    *deadline* (``time.monotonic()``), or at EOF without them: a prompt
    that is complete only after the deadline is too late whenever the
    call that waits for it gets to look, and one complete before it is
    in time however late that call wakes.  What the CLI prints after
    that is read too, so it cannot block on a full pipe while it polls
    for the login, and dropped.
    """
    with stream:
        lines = _pieces(stream)
        for raw in lines:
            line = _ANSI_ESCAPES.sub("", raw).strip()
            url = _DEVICE_URL.search(line)
            if url and "url" not in prompt:
                prompt["url"] = url.group(0)
            elif _DEVICE_CODE.match(line):
                prompt["code"] = line
            if "url" in prompt and "code" in prompt:
                break
        if not ("url" in prompt and "code" in prompt) or time.monotonic() < deadline:
            printed.set()
        for _ in lines:
            pass


def _finish_device_login(
    proc: "subprocess.Popen[str]", drain: threading.Thread, stderr_lines: "deque[str]"
) -> None:
    """Wait for the device-login CLI to exit, log a failure and forget its prompt.

    A CLI still alive ``_DEVICE_LOGIN_EXIT_GRACE_SECONDS`` after its
    code ran out hangs, and is ended here.  Its stdout is read to the
    end meanwhile by the thread :func:`codex_device_login` started, so
    the CLI cannot block on a full pipe while it polls for the login;
    *drain* keeps the end of its stderr in *stderr_lines*.  A login
    started meanwhile (it saw this CLI exited, or its code run out) has
    stored its own prompt, which is left alone.
    """
    global _device_login
    try:
        proc.wait(_DEVICE_CODE_SECONDS + _DEVICE_LOGIN_EXIT_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        kill_process_tree(proc)
        proc.wait()
    with _device_login_lock:
        if _device_login is not None and _device_login[1] is proc:
            _device_login = None
    drain.join(timeout=_STDERR_DRAIN_GRACE_SECONDS)
    if proc.returncode != 0:
        logger.warning(
            "codex login --device-auth exited %s: %s",
            proc.returncode,
            "".join(stderr_lines).strip(),
        )


_UI_CANDIDATE_PATHS: tuple[str, ...] = (
    "/Applications/Codex.app/Contents/Resources/codex",
    "~/Applications/Codex.app/Contents/Resources/codex",
    "~/AppData/Local/Programs/codex/resources/codex.exe",
    "~/AppData/Local/Programs/Codex/resources/codex.exe",
    "/opt/Codex/resources/codex",
    "~/.local/share/Codex/resources/codex",
)


def _find_in_candidate_paths(candidate_paths: Iterable[str]) -> str | None:
    """Return the first executable file found among *candidate_paths*.

    User-home references (``~``) are expanded.  Only files that exist and
    are executable are considered.

    Args:
        candidate_paths: Paths to check, in priority order.

    Returns:
        The expanded absolute path of the first match, or ``None``.
    """
    for candidate in candidate_paths:
        expanded = os.path.expanduser(candidate)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
    return None


def find_codex_executable() -> str | None:
    """Locate a usable ``codex`` binary, searching ``PATH`` then the UI app.

    The standalone ``codex`` CLI (typically installed via Homebrew or npm)
    is preferred when available on ``PATH``.  If it isn't, but the user
    has the Codex desktop UI installed, the binary bundled with the app
    (e.g. ``/Applications/Codex.app/Contents/Resources/codex``) is used as
    a fallback.

    Returns:
        Absolute path to the ``codex`` binary, or ``None`` if neither the
        CLI nor a known Codex UI installation is present.
    """
    return shutil.which("codex") or _find_in_candidate_paths(_UI_CANDIDATE_PATHS)


def _find_codex_cli() -> str:
    """Locate the ``codex`` executable, raising if neither CLI nor UI is found.

    Returns:
        Absolute path to the ``codex`` binary.

    Raises:
        KISSError: If neither the standalone ``codex`` CLI is on ``PATH``
            nor the Codex UI app is installed in a known location.
    """
    path = find_codex_executable()
    if path is None:
        raise KISSError(
            "Codex binary not found on PATH or in any Codex UI installation. "
            "Install the Codex CLI (https://github.com/openai/codex) or the "
            "Codex desktop app."
        )
    return path


#: How long a resolved ``codex/default`` model is reused, and how soon a
#: failed resolution is retried (seconds).
_DEFAULT_MODEL_TTL_SECONDS = 3600.0
_DEFAULT_MODEL_RETRY_SECONDS = 60.0
#: ``(cli path, CODEX_HOME)`` -> ``(expiry on time.monotonic(), model or None)``.
_default_model_cache: dict[tuple[str, str], tuple[float, str | None]] = {}
# Reentrant and taken only through ``locked``: the writer is the task
# thread, where a Stop injected right after a plain ``with``'s
# ``__enter__`` would leave it held for every later ``codex/default`` turn.
_default_model_lock = threading.RLock()


def codex_default_model(env: dict[str, str], timeout: float = 15.0) -> str | None:
    """Return the model ``codex exec`` runs when given no ``-m`` (``codex/default``).

    ``codex exec --json`` never names the model it ran, so the CLI's
    default is asked of ``codex app-server`` (JSON-RPC, one JSON object
    per line on stdio), which answers without a model request: after
    ``initialize`` / ``initialized``, ``model/list`` lists the presets
    and flags the default with ``isDefault`` (``gpt-6.1-sol`` on CLI
    0.163.0).  That flag is the CLI's built-in default: a ``model`` in
    ``config.toml`` does not move it, matching ``codex exec
    --ignore-user-config`` (:data:`CODEX_LOCKDOWN_ARGS`).  Notifications
    and other lines on the server's stdout are skipped.

    The answer is cached per ``(cli path, CODEX_HOME)`` for an hour, a
    failure for a minute.

    Args:
        env: The turn's child environment (:meth:`CodexModel._prepare_turn_env`),
            so the same login and ``CODEX_HOME`` decide.
        timeout: Seconds the whole exchange may take.

    Returns:
        The default model's id, or ``None`` when the CLI is missing,
        fails, answers garbage, names no default or misses the deadline.

    Raises:
        KeyboardInterrupt: The task was stopped during the exchange; the
            server is killed and nothing is cached.
    """
    path = find_codex_executable()
    if path is None:
        return None
    key = (path, env.get("CODEX_HOME", ""))
    cached = _default_model_cache.get(key)
    if cached is not None and cached[0] > time.monotonic():
        return cached[1]
    return _record_default_model(key, _query_default_model(path, env, timeout))


@locked(_default_model_lock)
def _record_default_model(key: tuple[str, str], model: str | None) -> str | None:
    """Cache *model* as *key*'s answer and return it; see :func:`codex_default_model`.

    Args:
        key: ``(cli path, CODEX_HOME)`` the answer was resolved for.
        model: The resolved default, or ``None`` for a failed resolution.

    Returns:
        *model*, or the answer a concurrent turn cached meanwhile when
        *model* is a failure: a late failure must not replace it.
    """
    now = time.monotonic()
    current = _default_model_cache.get(key)
    if model is None and current is not None and current[1] and current[0] > now:
        return current[1]
    ttl = _DEFAULT_MODEL_TTL_SECONDS if model else _DEFAULT_MODEL_RETRY_SECONDS
    _default_model_cache[key] = (now + ttl, model)
    return model


def _query_default_model(path: str, env: dict[str, str], timeout: float) -> str | None:
    """Ask ``path app-server`` for its default model; see :func:`codex_default_model`.

    The server runs until it is killed, which happens in every case: the
    ``Popen`` is held from before the spawn, which runs inside the ``try``,
    so a Stop raised as the spawning call returns finds the server in hand
    (see :func:`~kiss.core.processes.start_process_group`).  Its output is
    read on this thread (:func:`_rpc_lines`), so both pipes are closed
    here too.
    """
    deadline = time.monotonic() + timeout
    initialize = {"clientInfo": {"name": "kiss", "title": "kiss", "version": "0"}}
    proc: subprocess.Popen[bytes] = object.__new__(subprocess.Popen)
    try:
        start_process_group(
            proc,
            [path, "app-server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        lines = _rpc_lines(proc.stdout, deadline)
        _send_rpc(proc.stdin, {"id": 1, "method": "initialize", "params": initialize})
        if _await_rpc_result(lines, 1) is None:
            return None
        _send_rpc(proc.stdin, {"method": "initialized", "params": {}})
        _send_rpc(proc.stdin, {"id": 2, "method": "model/list", "params": {}})
        listing = _await_rpc_result(lines, 2)
    except OSError:  # the server could not be started, or died: a broken pipe
        return None
    finally:
        # Without a pid nothing was started (a Stop or a refusal ahead of
        # the spawn), and only an exception leaves the ``try`` that way.
        if getattr(proc, "pid", None) is not None:  # pragma: no branch
            if proc.returncode is None:  # else its exec failed: reaped by the spawn
                kill_process_tree(proc)
                proc.wait()
            for pipe in (proc.stdin, proc.stdout):
                assert pipe is not None  # both are subprocess.PIPE
                with contextlib.suppress(OSError):
                    pipe.close()
    data = listing.get("data") if isinstance(listing, dict) else None
    for entry in data if isinstance(data, list) else []:
        if isinstance(entry, dict) and entry.get("isDefault") is True:
            model = entry.get("id")
            return model if isinstance(model, str) and model else None
    return None


def _rpc_lines(stdout: IO[bytes], deadline: float) -> Iterator[str]:
    """Yield the lines the app server writes to *stdout* until EOF or *deadline*.

    The pipe is read on the calling thread, each time once it has bytes
    or is at EOF (:func:`~kiss.core.processes._pipe_readable`), so the
    wait obeys the deadline and a Stop, and nothing reads the pipe once
    the caller has given up.  A plain read on a thread of its own stayed
    blocked, and kept the pipe, for as long as a process the server had
    started outside its group held the other end.

    Args:
        stdout: The server's stdout pipe.
        deadline: ``time.monotonic()`` time at which to give up.

    Yields:
        One line at a time, without its line break; the last one also
        when EOF, not a line break, ends it.

    Raises:
        KeyboardInterrupt: The task was stopped while the server was silent.
    """
    pending: deque[bytes] = deque()  # complete lines read, not yet yielded
    tail = b""
    at_eof = False
    while True:
        if stop_signal.stop_requested():
            raise stop_error()
        # Checked before every line, so output without end cannot
        # outlast the deadline, and a reply after it is not taken, even
        # one read in the same chunk as the lines ahead of it.
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        if pending:
            yield pending.popleft().decode("utf-8", "replace")
        elif at_eof:
            return
        # In slices: one wait to the deadline is deaf to a Stop.
        elif _pipe_readable(stdout, min(remaining, _STOP_POLL_SECONDS)):
            chunk = os.read(stdout.fileno(), 65536)
            *lines, tail = (tail + chunk).split(b"\n")
            pending.extend(lines)
            if not chunk:
                at_eof = True
                if tail:
                    pending.append(tail)


def _send_rpc(stdin: IO[bytes], message: dict[str, Any]) -> None:
    """Write one JSON-RPC 2.0 *message* line to the app server."""
    stdin.write((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())
    stdin.flush()


def _await_rpc_result(lines: Iterator[str], rpc_id: int) -> Any:
    """Return the ``result`` of the response to request *rpc_id* among *lines*.

    Lines that are not that response (notifications, log noise, other
    ids) are skipped.

    Returns:
        The result, or ``None`` on an error response or when *lines* ends
        first (EOF or the deadline, see :func:`_rpc_lines`).

    Raises:
        KeyboardInterrupt: The task was stopped while the server was silent.
    """
    for line in lines:
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict) and message.get("id") == rpc_id:
            return message.get("result")
    return None


# GPT-5's tokenizer is tiktoken's ``o200k_base``.  ``tiktoken.get_encoding``
# downloads its ranks, with no timeout, when tiktoken's cache lacks them, so
# they are read from the copy litellm (a dependency of harbor) installs under
# tiktoken's cache key.  The pattern is the one
# ``tiktoken_ext.openai_public.o200k_base`` builds inline.
_O200K_RANKS_FILE = "litellm/litellm_core_utils/tokenizers/fb374d419588a4632f3f557e76b4b70aebbca790"
_O200K_PATTERN = "|".join(
    [
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)


@functools.cache
def _gpt5_encoding() -> "tiktoken.Encoding | None":
    """Build GPT-5's tokenizer from litellm's copy of its ranks, once per process.

    Returns:
        The ``o200k_base`` encoding, or ``None`` when tiktoken, litellm or
        litellm's copy of the ranks is missing or unreadable.
    """
    try:
        import tiktoken

        data = importlib.metadata.distribution("litellm").locate_file(_O200K_RANKS_FILE)
        ranks = {
            base64.b64decode(token): int(rank)
            for token, rank in map(bytes.split, data.read_bytes().splitlines())
        }
        return tiktoken.Encoding(
            "o200k_base", pat_str=_O200K_PATTERN, mergeable_ranks=ranks, special_tokens={}
        )
    except (ImportError, OSError, ValueError) as error:
        logger.warning("No GPT-5 tokenizer (%s): Codex turns are sized by their bytes.", error)
        return None


# tiktoken's regex gives up with a PanicException on a whitespace run of about
# a million characters (its backtracking stack holds a million entries), so the
# text is counted in slices far shorter, at a token or so where a slice cuts.
_TOKENIZER_SLICE_CHARS = 100_000


def _gpt5_token_count(text: str) -> int:
    """Count the GPT-5 tokens of *text*; without the tokenizer, its UTF-8 bytes.

    The bytes bound the count from above: no byte-level BPE token is empty.
    """
    encoding = _gpt5_encoding()
    if encoding is None:
        # surrogatepass: a lone surrogate (a JSON "\ud800") must not fail the sizing.
        return len(text.encode(errors="surrogatepass"))
    return sum(
        len(encoding.encode_ordinary(text[start : start + _TOKENIZER_SLICE_CHARS]))
        for start in range(0, len(text), _TOKENIZER_SLICE_CHARS)
    )


def _write_instructions_file(instructions: str, created: list[str]) -> None:
    """Write *instructions* to a new private temp file, its path appended to *created* first.

    Called with a Stop held back (:func:`call_without_injection`), so
    *created* names the file whatever is raised as the call ends: a Stop
    raised as ``mkstemp`` returned left a file, and its open descriptor,
    that nothing knew of.

    Args:
        instructions: The text of Codex's ``model_instructions_file``.
        created: Receives the path of the file.
    """
    fd, path = tempfile.mkstemp(prefix="kiss-codex-", suffix=".md")
    created.append(path)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(instructions)


@contextlib.contextmanager
def _image_files(images: list[Attachment]) -> Iterator[list[str]]:
    """Hold *images* in private temp files for the duration of the block.

    Codex reads an image's format from its bytes, so the names carry none.

    Args:
        images: The images to hand to ``codex exec -i``, in label order.

    Yields:
        One path per image, in the same order (no file without images).
    """
    if not images:
        yield []
        return
    with tempfile.TemporaryDirectory(prefix="kiss-codex-") as directory:
        paths = [os.path.join(directory, f"image-{n}") for n in range(1, len(images) + 1)]
        for path, image in zip(paths, images):
            with open(path, "wb") as f:
                f.write(image.data)
        yield paths


class CodexModel(CLITextModel):
    """A model that delegates to the OpenAI Codex CLI for LLM completions.

    Model names use the ``codex/`` prefix.  The part after the prefix is
    passed as the ``-m`` flag to the ``codex`` CLI (e.g.
    ``codex/gpt-5-codex`` → ``-m gpt-5-codex``); an effort alias is
    stripped first and selects the effort instead
    (``codex/gpt-6-astra-xhigh`` → ``-m gpt-6-astra -c
    model_reasoning_effort="xhigh"``, see :meth:`_effort_level`).  The
    special name ``codex/default`` invokes the CLI without ``-m``, letting
    Codex use the model configured for the active ChatGPT account.

    Every turn runs ``codex exec`` locked down to a bare model
    (:data:`CODEX_LOCKDOWN_ARGS`) with KISS's ``system_instruction`` as
    its instructions file, in :func:`codex_cli_env`.  Within a
    :meth:`native_tools_exposed` block Codex calls the tools itself over
    MCP; the tools not served there (and every tool outside such a block)
    use text-based prompting: their descriptions are injected into the
    system prompt and the model's text output is parsed for JSON
    ``tool_calls`` blocks.  Embeddings are not available.
    """

    _cli_model_name = "CodexModel"
    _cli_logger = logger
    _attachment_types = ("image/",)
    serves_tools_natively = True

    def __init__(
        self,
        model_name: str,
        model_config: dict[str, Any] | None = None,
        token_callback: TokenCallback | None = None,
        thinking_callback: ThinkingCallback | None = None,
    ):
        """Initialize a CodexModel instance.

        Args:
            model_name: Full model name including ``codex/`` prefix
                (e.g. ``codex/gpt-5-codex``, ``codex/default``).
            model_config: Optional configuration. Recognised keys:
                - ``system_instruction`` (str): Replaces Codex's built-in
                  instructions for the turn (``model_instructions_file``).
                - ``timeout`` (int): Subprocess timeout in seconds (default 300).
                - ``reasoning_effort`` (str): The effort level to run at,
                  passed as ``model_reasoning_effort``; outranks the
                  level of an alias (see :meth:`_effort_level`).
            token_callback: Optional callback invoked with each streamed
                text token.
            thinking_callback: Optional callback invoked with ``True`` when
                a thinking block starts and ``False`` when it ends.
        """
        super().__init__(
            model_name,
            model_config=model_config,
            token_callback=token_callback,
            thinking_callback=thinking_callback,
        )
        self._cli_model = codex_api_model(model_name)
        # The MCP bridge serving the agent's tools, set for the duration
        # of a ``native_tools_exposed`` block.
        self._tool_bridge: ToolBridge | None = None
        # The current turn's child environment, the subscription switch
        # it was built from and whether an API key pays for it, all
        # decided at the top of generate (_prepare_turn_env); the catalog
        # model that prices it (see extract_cost_from_response), set in
        # generate; and
        # whether extract_cost_from_response has logged that this
        # API-billed model has no catalog price.
        self._turn_env: dict[str, str] = {}
        self._use_subscription = False
        self._api_billed = False
        self._priced_model = self._cli_model
        self._warned_unpriced = False

    @contextlib.contextmanager
    def native_tools_exposed(
        self,
        tools_schema: list[dict[str, Any]],
        execute: Callable[[dict[str, Any]], tuple[str, str]],
    ) -> Iterator[None]:
        """Serve *tools_schema* to Codex as the ``kiss`` MCP server within the block.

        Every ``codex exec`` turn run inside the block registers the
        bridge (:meth:`ToolBridge.codex_args`), so Codex calls the tools
        natively through *execute*; the calls it made are replayed into
        the conversation when the turn ends (:meth:`generate`) — and once
        more after the bridge has drained, for a call that was still
        running when a turn failed — and the text-based tools prompt of
        :meth:`generate_and_process_with_tools` then describes only the
        tools *not* served here.

        Args:
            tools_schema: The tools in OpenAI function-calling layout.
            execute: Runs one ``{"name", "arguments"}`` call and returns
                ``(name, result_text)``; called on a bridge thread.
        """
        bridge = ToolBridge(tools_schema, functools.partial(self._execute_for_codex, execute))
        try:
            with bridge:
                self._tool_bridge = bridge
                try:
                    yield
                finally:
                    self._tool_bridge = None
        except BaseException as e:
            # A Stop landing as the bridge's exit is entered skips it whole,
            # before its first step, and the listener would go on serving
            # calls: exit again (nothing is left to do after a complete exit).
            bridge.__exit__(type(e), e, e.__traceback__)
            raise
        finally:
            self._replay_served_calls(bridge)

    def _execute_for_codex(
        self, execute: Callable[[dict[str, Any]], tuple[str, str]], call: dict[str, Any]
    ) -> tuple[str, str]:
        """Run *call* through *execute* and return the result as text Codex can take.

        The result is transformed as every tool result is
        (:meth:`tool_result_text_and_attachments`): a binary payload the
        tool embedded in it is lifted out — the CLI has no way to show
        it, and the raw bytes would only bloat the turn — an image or a
        PDF is replaced by a vision model's description, and the usage
        line is appended.  What cannot be described (an audio clip) is
        noted in the text instead, since the replayed conversation holds
        the text only.

        This runs on the bridge's thread, which records exceptions only:
        a Stop landing in the description (the ``KeyboardInterrupt`` of
        the task's stop event, bound to this thread by *execute*) is
        reported as the error that ends the turn, as *execute* reports
        one landing in the tool.

        Args:
            execute: The agent's tool executor.
            call: ``{"name": ..., "arguments": {...}}``.

        Returns:
            ``(name, result_text)``.

        Raises:
            Exception: What *execute* raised, or what the description's
                limit check raised, or a ``KISSError`` naming the Stop
                that interrupted the description.
        """
        name, result = execute(call)
        try:
            text, attachments = self.tool_result_text_and_attachments({"result": result})
        except Exception:
            raise
        except BaseException as e:
            raise KISSError(f"Tool {name} stopped: {e}") from e
        if attachments:
            text += (
                f"\n\n[{len(attachments)} attachment(s) in this tool result could "
                "not be shown to this model]"
            )
        return name, text

    def _replay_served_calls(self, bridge: ToolBridge) -> None:
        """Append the tools Codex called over MCP through *bridge* to the conversation.

        The next, ephemeral turn only knows what its transcript says, so
        each call and its result precede the answer there — also when
        the turn failed and is retried: the calls did run.  The messages
        take the ordinary tool-call shape (an assistant message with
        ``tool_calls``, a ``tool`` message answering it), so the
        conversation stays valid for an API model a later model switch
        hands it to.  The result is recorded as it was served: it was
        transformed once, in :meth:`_execute_for_codex`.

        Args:
            bridge: The bridge whose answered calls are taken.
        """
        for call in bridge.take_served():
            call_id = text_call_id(call.name, call.arguments)
            self.conversation.append(
                {
                    "role": "assistant",
                    "content": render_tool_call(call.name, call.arguments),
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                    ],
                }
            )
            self.conversation.append(
                {"role": "tool", "tool_call_id": call_id, "content": call.result}
            )

    def _tool_call_in_flight(self) -> bool:
        """Whether Codex is silent because a bridged KISS tool is still running."""
        return self._tool_bridge is not None and self._tool_bridge.calls_in_flight > 0

    def _tool_call_error(self) -> Exception | None:
        """The fatal error a bridged KISS tool raised (a limit hit), ending the turn."""
        return self._tool_bridge.error if self._tool_bridge is not None else None

    def _build_cli_args(self, instructions_file: str, image_files: Iterable[str] = ()) -> list[str]:
        """Build the ``codex exec`` CLI argument list.

        Args:
            instructions_file: Path of the file holding
                :data:`CODEX_INSTRUCTIONS_PREAMBLE` and KISS's system
                instruction, passed as ``model_instructions_file`` so it
                replaces Codex's built-in prompt.
            image_files: Paths of the images the user attached, each
                passed with ``-i``: Codex sends the N-th ahead of the
                prompt as ``[Image #N]``, the label the prompt uses.

        Returns:
            List of CLI arguments.
        """
        cli = _find_codex_cli()
        args = [cli, "exec", "--json", "--skip-git-repo-check", *CODEX_LOCKDOWN_ARGS]
        # TOML, not JSON: json.dumps writes a non-BMP character (an emoji
        # in TMPDIR) as a surrogate pair, which TOML rejects.
        args.extend(["-c", f"model_instructions_file={toml_value(instructions_file)}"])
        # Without a summary setting (``--ignore-user-config`` drops the
        # user's) the CLI emits no ``reasoning`` items, so no thinking shows.
        # "concise", not "detailed": on an API key the backend sent a
        # detailed summary in 4 turns of 24 and a concise one in 24 of 24
        # (on a ChatGPT login 14 of 16 and 8 of 8), the same bold titles.
        args.extend(["-c", 'model_reasoning_summary="concise"'])
        effort = self._effort_level()
        if effort:
            args.extend(["-c", f"model_reasoning_effort={toml_value(effort)}"])
        if self._tool_bridge is not None:
            args.extend(
                self._tool_bridge.codex_args(
                    CODEX_MCP_STARTUP_TIMEOUT_SECONDS, CODEX_MCP_TOOL_TIMEOUT_SECONDS
                )
            )
        if self._cli_model and self._cli_model != "default":
            args.extend(["-m", self._cli_model])
        for image_file in image_files:
            args.extend(["-i", image_file])
        return args

    def _effort_level(self) -> str | None:
        """Return the reasoning effort this turn runs at, or ``None`` for the CLI default.

        An explicit ``reasoning_effort`` in ``model_config`` (the framework's
        key, which ``KISSAgent._turn_effort`` sets for one turn) wins.  Else
        the level of the model name: the catalog entry's ``thinking`` level
        when the name has one, and ``xhigh`` for the ``-xhigh`` alias the
        catalog does not list (``codex/gpt-6-astra-xhigh``), which
        :func:`~kiss.core.models.model_info._strip_thinking_alias` maps to
        its base model for every lookup.  Read at each launch so a per-turn
        override is honoured.

        Returns:
            The level for ``model_reasoning_effort``, or ``None`` when
            nothing selects one.
        """
        from kiss.core.models.model_info import _callers_entry, _strip_thinking_alias

        explicit = self.model_config.get("reasoning_effort")
        if explicit is not None:
            return str(explicit)
        info = _callers_entry(self.model_name)
        if info is not None:
            return info.thinking
        if _strip_thinking_alias(self.model_name) != self.model_name:
            return "xhigh"
        return None

    def _cli_env(self) -> dict[str, str] | None:
        """The CLI's environment: the one :meth:`_prepare_turn_env` built.

        While the tools are served over MCP it also holds the bridge's
        secret (:meth:`ToolBridge.codex_env`), which Codex forwards to
        the proxy it spawns.
        """
        if self._tool_bridge is None:
            return self._turn_env
        return {**self._turn_env, **self._tool_bridge.codex_env()}

    def generate(self) -> tuple[str, Any]:
        """Generate a response using the Codex CLI.

        The Codex CLI emits newline-delimited JSON events to stdout.  Each
        ``item.completed`` event of type ``agent_message`` carries the full
        assistant text for that item; the token callback is invoked once
        per such item.  The terminal ``turn.completed`` event provides the
        usage information and is what makes the turn a finished one.

        Returns:
            tuple[str, Any]: (generated_text, parsed_response).  The
            response is the dict :meth:`_parse_stream_events` builds.

        Raises:
            KISSError: If the CLI could not be started, exited with a
                failure status, ended without ``turn.completed``, or
                emitted a ``turn.failed`` / ``error``
                event — or, with the subscription switch on, is logged
                in with an API key (:data:`API_KEY_LOGIN_ERROR`).  With
                the switch on, the message of the last two (a failure
                the CLI reported as an event, the refused login) ends
                with :data:`SUBSCRIPTION_HINT`.
            TimeoutError: If the CLI produced no complete turn before the
                deadline.  Retryable, unlike ``KISSError``.
            KeyboardInterrupt: If the user stopped the task mid-turn.
        """
        self._rejected_response = None
        self._turn_env = self._prepare_turn_env()
        self._priced_model = self._cli_model
        if self._cli_model == "default" and self._api_billed:
            self._priced_model = codex_default_model(self._turn_env) or self._cli_model
        prompt, images = self._prompt_and_attachments()
        preamble = CODEX_INSTRUCTIONS_PREAMBLE
        if self._tool_bridge is not None:
            preamble += CODEX_MCP_TOOLS_NOTE
        instructions = preamble + (self.system_instruction_text() or "")
        instructions_files: list[str] = []  # the one file, once it exists
        try:
            call_without_injection(_write_instructions_file, instructions, instructions_files)
            with (
                _image_files(list(images.values())) as image_files,
                self._cli_turn(
                    self._build_cli_args(instructions_files[0], image_files), "Codex CLI"
                ) as proc,
            ):
                proc.send_prompt(prompt)
                content, result_json, error_message = self._parse_stream_events(proc.lines())
                if error_message is not None:
                    stderr = proc.stderr_text().strip()
                    raise self._with_subscription_hint(
                        KISSError(
                            f"Codex CLI failed: {error_message}"
                            + (f"\nstderr: {stderr}" if stderr else "")
                        )
                    )
                proc.raise_for_exit()
                if "usage" not in result_json:
                    # Stdout ended before ``turn.completed``: the text so
                    # far may be cut short.  The same plain ``KISSError``
                    # the API transports raise for a stream without its
                    # terminal event.
                    raise KISSError(
                        "Codex CLI ended without a turn.completed event, so its "
                        "answer may be incomplete."
                    )
        finally:
            for path in instructions_files:
                os.unlink(path)
            if self._tool_bridge is not None:
                self._replay_served_calls(self._tool_bridge)

        # The turn completed: its usage is returned in result_json, so the
        # partial-usage slot must not bill it a second time.
        self._rejected_response = None
        self.conversation.append({"role": "assistant", "content": content})
        return content, result_json

    def _prepare_turn_env(self) -> dict[str, str]:
        """Build the turn's child environment and decide its billing, once per turn.

        One reading of the subscription switch (:func:`_launch_billing`,
        which the model picker reads too) shapes the environment
        (:func:`codex_cli_env`), the verdict and the hint a failure of
        this turn carries (:meth:`_with_subscription_hint`), so a
        settings flip during the call cannot make them disagree.  The billing is
        decided here for good: a ``CODEX_API_KEY`` in the child
        environment makes the turn API spend, whatever the switch says
        afterwards.  So does a key saved by ``codex login --with-api-key``
        (:func:`codex_api_key_login`) when the child has neither a key
        variable nor a ``CODEX_ACCESS_TOKEN``, which the CLI reads first.

        Returns:
            The child environment.

        Raises:
            KISSError: When the switch is on but the turn would bill a
                saved API key: ``codex exec`` would spend it per token
                although the panel promises subscription billing.  A
                stored ``codex login --with-api-key`` is the only way to
                hit this; a configured ``CODEX_ACCESS_TOKEN`` makes the
                saved key moot, and a missing login is left to the turn
                itself, whose failure carries :data:`SUBSCRIPTION_HINT`.
        """
        env, self._use_subscription, self._api_billed = _launch_billing()
        if self._use_subscription and self._api_billed:
            raise KISSError(f"{API_KEY_LOGIN_ERROR}\n{SUBSCRIPTION_HINT}")
        return env

    def _with_subscription_hint(self, error: KISSError) -> KISSError:
        """Append :data:`SUBSCRIPTION_HINT` to *error* when the turn ran with the switch on."""
        if not self._use_subscription:
            return error
        # ``args[0]``: ``str(error)`` would prefix "KISS Error:" a second time.
        return KISSError(f"{error.args[0]}\n{SUBSCRIPTION_HINT}")

    def _parse_stream_events(self, lines: Iterable[str]) -> tuple[str, dict[str, Any], str | None]:
        """Parse the JSONL event stream from ``codex exec --json``.

        Recognised events:
            - ``thread.started``: records ``thread_id`` in the result.
            - ``item.completed`` with ``item.type == "agent_message"``:
              text is appended to *content* and forwarded via the token
              callback.
            - ``item.completed`` with ``item.type == "agent_reasoning"``:
              text is forwarded via the token callback wrapped in a
              thinking start/end pair.
            - ``turn.completed``: ``usage`` is recorded in the result,
              which is how :meth:`generate` knows the turn finished.
            - ``error`` / ``turn.failed``: collected into *error_message*.

        Other events (``turn.started``, the start-up notices the locked
        down CLI emits as ``item.type == "error"`` items) are ignored, as
        is a line whose JSON is not an object (progress noise such as
        ``42`` or ``"starting"``).

        Args:
            lines: An iterable of JSON strings (one event per line).

        Returns:
            Tuple of ``(content, result_json, error_message)``.  The
            *error_message* is ``None`` on success.
        """
        content = ""
        # What prices the turn (see extract_cost_from_response), frozen
        # here so the partial-usage response prices the same way: whether
        # an API key paid, decided at launch, the API requests the turn
        # made and, when known, the catalog model the key pays for (only
        # when it is not the name after ``codex/``).  The CLI reports no request count;
        # every tool item (command, file change, MCP call, ...) cost at
        # least one more request after the first, so a turn with one made
        # several, which is all the long-context rule asks.  A turn
        # without one is taken for a single request, though the CLI can
        # make a second its events do not show (it answers a call to a
        # function it does not have by itself).
        result_json: dict[str, Any] = {"api_billed": self._api_billed, "requests": 1}
        if self._priced_model != self._cli_model:
            result_json["priced_model"] = self._priced_model
        error_message: str | None = None

        for event in _iter_jsonl(lines):
            if not isinstance(event, dict):
                continue
            event_type = event.get("type")

            if event_type == "thread.started":
                result_json["thread_id"] = event.get("thread_id", "")
            elif event_type == "item.completed":
                item = event.get("item", {})
                item_type = item.get("type")
                text = item.get("text", "")
                if item_type == "agent_message" and text:
                    content += text
                    self._invoke_token_callback(text)
                elif item_type in ("reasoning", "agent_reasoning") and text:
                    # ``reasoning`` since codex-cli 0.163.0 (ThreadItem's
                    # snake_case tag); ``agent_reasoning`` is the older name.
                    self._emit_as_thinking(_BOLD_TITLE_LINE.sub(r"\1", text))
                elif item_type not in ("agent_message", "agent_reasoning", "reasoning", "error"):
                    result_json["requests"] += 1
            elif event_type == "turn.completed":
                result_json["usage"] = event.get("usage", {})
                # Billed spend from here on: a failure, timeout or Stop
                # before generate() returns still bills it through
                # take_partial_usage_response().
                self._rejected_response = result_json
            elif event_type in ("error", "turn.failed"):
                err = event.get("error") or {}
                error_message = (
                    event.get("message")
                    or (err.get("message") if isinstance(err, dict) else None)
                    or str(event)
                )

        return content, result_json, error_message

    def _text_tools(
        self, function_map: dict[str, Callable[..., Any]]
    ) -> dict[str, Callable[..., Any]]:
        """Leave the tools served over MCP out of the text-based prompt.

        Within a :meth:`native_tools_exposed` block Codex calls those
        natively during the turn (``system_instruction`` reaches it as
        the instructions file), so the prompt describes only the rest
        (``finish``).

        Args:
            function_map: Every tool the framework offers for the turn.
        """
        served = self._tool_bridge.tool_names if self._tool_bridge is not None else frozenset()
        return {name: fn for name, fn in function_map.items() if name not in served}

    def extract_input_output_token_counts_from_response(
        self, response: Any
    ) -> tuple[int, int, int, int]:
        """Extract token counts from the Codex CLI response dict.

        Codex reports ``input_tokens`` (total prompt tokens, including
        cached and cache-written), ``cached_input_tokens`` (subset that
        was cache-served), ``cache_write_input_tokens`` (subset written
        to the prompt cache, mirrored from the Responses API's
        ``input_tokens_details.cache_write_tokens``; absent on older
        CLIs) and ``output_tokens`` (which already includes
        ``reasoning_output_tokens``).  KISS expects ``input_tokens`` to
        exclude both cache buckets, so we subtract them.

        Args:
            response: The dict returned by :meth:`generate`.

        Returns:
            (input_tokens, output_tokens, cache_read_tokens, cache_write_tokens).
        """
        if not isinstance(response, dict):
            return 0, 0, 0, 0
        usage = response.get("usage") or {}
        total_input = usage.get("input_tokens") or 0
        cache_read = usage.get("cached_input_tokens") or 0
        cache_write = usage.get("cache_write_input_tokens") or 0
        non_cached_input = max(total_input - cache_read - cache_write, 0)
        return (
            non_cached_input,
            usage.get("output_tokens") or 0,
            cache_read,
            cache_write,
        )

    def context_tokens_from_response(self, response: Any) -> int:
        """Estimate the context the model works in after the turn.

        ``turn.completed`` sums the usage of every request the turn made,
        and a turn that calls the bridged tools makes several over one
        growing transcript.  With no per-request usage from the CLI, the
        last and largest request is known only within bounds: at least
        the average over ``requests`` (an upper bound on their number,
        see :meth:`_parse_stream_events`) and at most the whole sum
        (exactly the sum for a one-request turn).  Within them the size
        of what the next turn sends decides (the instructions and the
        transcript), so one huge tool result, or several calls made by
        one request, count in full.  That size is counted with GPT-5's
        tokenizer (:func:`_gpt5_token_count`): no ratio of characters or
        bytes to tokens holds for prose and for token-dense text such as
        JSON, CJK, emoji or base64 alike.

        Args:
            response: The dict returned by :meth:`generate`.

        Returns:
            The estimated context size in tokens; 0 without usage.
        """
        total = sum(self.extract_input_output_token_counts_from_response(response))
        if not total or response.get("requests", 1) <= 1:
            return total
        text = CODEX_INSTRUCTIONS_PREAMBLE + (self.system_instruction_text() or "")
        sent = _gpt5_token_count(text + self._build_prompt())
        return min(total, max(total // int(response["requests"]), sent))

    def extract_cost_from_response(self, response: Any) -> float | None:
        """Price the turn at the OpenAI model's rate when the API key pays.

        A turn the ChatGPT plan paid for (the switch was on at launch, or
        no API key was available) keeps the ``codex/*`` catalog price of
        zero (``None`` here).  A turn a ``CODEX_API_KEY`` paid for is
        billed by OpenAI at standard API rates, so its usage is priced
        through :func:`calculate_cost` under the model the response's
        ``priced_model`` names: the one after ``codex/`` (``codex/gpt-5.5``
        -> ``gpt-5.5``), or for ``codex/default`` the CLI's default model
        (:func:`codex_default_model`).  ``codex/default`` whose default
        could not be resolved, and names the catalog cannot price, stay
        at the catalog entry, with a warning once per model instance.

        The long-context tier is a per-request rule, and the CLI reports
        only the sum over the turn's requests, so it applies only to a
        single-request turn (see ``single_request``).  A multi-request
        turn bills at the short-context rates: the sum cannot tell which
        requests crossed the line, and the CLI may compact the transcript
        mid-turn, so even a long first request does not make the later
        ones long.  A request the events do not show (see
        :meth:`_parse_stream_events`) is not counted: two requests the
        stream shows as one are tiered on their sum, at most the long
        rate for a turn that was short.

        Args:
            response: The dict returned by :meth:`generate`.

        Returns:
            The turn's USD cost, or ``None`` to bill the catalog entry.
        """
        from kiss.core.models.model_info import calculate_cost, is_known_model

        if not isinstance(response, dict) or not response.get("api_billed"):
            return None
        model = response.get("priced_model") or self._cli_model
        if not is_known_model(model):
            if not self._warned_unpriced:
                self._warned_unpriced = True
                logger.warning(
                    "%s bills the OpenAI API (codex_use_subscription is off) but "
                    "MODEL_INFO has no price for '%s': its cost is reported as $0.",
                    self.model_name,
                    model,
                )
            return None
        counts = self.extract_input_output_token_counts_from_response(response)
        single_request = response.get("requests", 1) <= 1
        return calculate_cost(model, *counts, single_request=single_request)
