# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""The daemon's side of the AI bridge of KISS Office (protocol "kiss-office-ai", version 1).

KISS Office is shown in a sandboxed frame of the Sorcar page (:mod:`kiss.server.office`).  Its
AI features run on the models of the Sorcar user: the office's page asks the Sorcar page
(``Office.ai`` in ``singularity/office/web/ai.js``), the Sorcar page forwards the question as an
``officeAi`` command, and :func:`handle` answers it with ``officeAiReply`` events on the asking
connection alone.

The bridge carries chats, and speech to be written down, and nothing else.  A chat's request is
a list of messages and tool definitions in the shapes of OpenAI's chat completions.  What
reaches the model is a copy made of the fields named here (:func:`_checked`), so no request
names a file, a URL or a setting of the daemon; a picture or a PDF is a ``data:`` URL.  The
model is the user's default or one of the models the user can pick (:func:`_models`).  A
model-routing SEA of the user's picker (``bestrouter``, ``autorouter``) can be named too: its
protocol is one an agent follows over a task, which a chat is not, so the chat runs on the
model the SEA runs its sessions on.  The tool calls of a reply go back to the page, which runs
them against its own document and asks again: nothing is executed here.

Every chat runs on a thread of its own, at most ``LIMITS["concurrent"]`` per office tab and
``_CHATS_MAX`` in all, for at most ``LIMITS["timeout_seconds"]`` (a request may ask for less).
A refusal is an ``error`` event ``{code, message}`` with one of the codes ``unavailable``,
``too_large``, ``busy``, ``cancelled``, ``model_error``, ``timeout``, ``bad_request`` and
``model_not_allowed``.

Speech is one utterance of at most ``LIMITS["audio_chars"]`` characters of base64.  The
speech-to-text of every voice input of the daemon writes it down in the language it is said in
(:func:`kiss.server.dictation.transcribe_said`), on a thread of its own too: as many of them
run at a time as chats may, per office tab and in all.

Nothing of a request, a reply or a sound is logged or kept.  The history gets what the cost of
a chat needs: one finished task row per user, day and model, which the Spend panel sums
(:func:`_account`).
"""

from __future__ import annotations

import base64
import contextlib
import functools
import hashlib
import json
import logging
import re
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.persistence import _add_late_task_usage, _add_task, _save_task_result
from kiss.agents.sorcar.sea_commands import SeaError, model_seas, sea_settings
from kiss.core import stop_signal
from kiss.core.kiss_agent import stop_reason_of
from kiss.core.kiss_error import OutputCapError
from kiss.core.models.model import Model
from kiss.core.models.model_families import model_supports_images, own_endpoint
from kiss.core.models.model_info import MODEL_INFO, calculate_cost, get_default_model
from kiss.core.models.model_info import model as build_model
from kiss.server import dictation, speech

logger = logging.getLogger(__name__)

LIMITS: dict[str, int] = {
    "request_chars": 8 << 20,
    "messages": 512,
    "tools": 128,
    "concurrent": 8,
    "timeout_seconds": 300,
    "audio_chars": 30 * speech.SAMPLE_RATE * 2 * 4 // 3,
}
"""What bounds a chat: the length of the request's JSON text, its messages and tools, the chats
of one office tab at a time and the seconds a chat may take.  And what bounds an utterance: the
length of its base64 text, which is that of 30 seconds of 16-bit sound at the rate of the
speech-to-text.  The ``ready`` event tells the page."""

_CHATS_MAX = 32
"""How many chats run at a time in all, each on a thread of its own."""

_AGENT_CLIS = ("cc/", "codex/")
"""The models that are an agent's command line on this machine: no chat of a page runs on one."""

_ROUTER = "Router"
"""The vendor of a model-routing SEA in the daemon's list of models (``_offered_models``)."""

_EFFORTS = ("low", "medium", "high")
"""How much a model may reason before it answers (``reasoning_effort`` of the model layer)."""

_ROLES = ("system", "user", "assistant", "tool")
_ID = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_PICTURE = re.compile(r"data:image/(?:png|jpeg|gif|webp);base64,[A-Za-z0-9+/]+={0,2}")
_PDF = re.compile(r"data:application/pdf;base64,[A-Za-z0-9+/]+={0,2}")
_FENCE = re.compile(r"\A```(?:json)?\s*\n(.*)\n```\Z", re.DOTALL)
_JSON_RULE = "Answer with one JSON value and nothing else: no prose and no Markdown fence."
_LABEL = "KISS Office AI"
_CUT_OFF = ("max_tokens", "length", "MAX_TOKENS", "max_output_tokens")
"""The providers' names for a reply that ended at the output cap (``stop_reason_of``)."""
_NO_USAGE = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "total_tokens": 0}
_STOPPED = {
    "cancelled": "The chat was cancelled.",
    "timeout": "The model did not finish in the time the chat was given.",
    "unavailable": "The page that asked is gone.",
}
"""Why a chat was stopped, by the code its last event carries."""

Offered = Callable[[], tuple[list[dict[str, Any]], str]]
"""Returns the models the daemon offers the user and their default (``_refresh_default_model``)."""
Send = Callable[[dict[str, Any], str], None]
"""Sends an event to the connection of the given id alone (``_broadcast_to_conn``)."""
Reply = Callable[..., None]
"""Sends one ``officeAiReply`` event of a request: its ``event`` name and the event's fields."""


class RefusalError(Exception):
    """A request the bridge turns away: a stable code and what to tell the caller."""

    def __init__(self, code: str, message: str) -> None:
        """Create the refusal.

        Args:
            code: One of the codes of the module's docstring.
            message: The reason, as the caller reads it.
        """
        super().__init__(message)
        self.code = code


@dataclass
class _Request:
    """A chat request after its check: what the model is asked, and how."""

    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    config: dict[str, Any]
    as_json: bool
    stream: bool
    seconds: float


@dataclass
class _Chat:
    """A running chat: what stops its model call, and the code its last event then carries."""

    stop: threading.Event = field(default_factory=threading.Event)
    reason: str = "cancelled"


class _Relay:
    """Sends a reply's text on as the model writes it, without the model's reasoning."""

    def __init__(self, reply: Reply, stream: bool) -> None:
        """Create the relay.

        Args:
            reply: Sends an event of the chat.
            stream: Whether the page asked for the text as it comes.
        """
        self._reply = reply
        self._stream = stream
        self._reasoning = False

    def thinking(self, is_start: bool) -> None:
        """Note that the model starts or ends reasoning: what it writes meanwhile is no reply.

        Args:
            is_start: True when a reasoning block starts, False when it ends.
        """
        self._reasoning = is_start

    def token(self, text: str) -> None:
        """Send *text*, a piece of the reply, as a ``text`` event.

        Args:
            text: What the model wrote since the last piece.
        """
        if self._stream and not self._reasoning and text:
            self._reply("text", text=text)


_chats: dict[tuple[str, str, str], _Chat] = {}
"""The running chats, by connection, office tab (``bridge``) and the page's id of the chat."""
_hearing: list[tuple[str, str]] = []
"""The connection and the office tab of every utterance that is being written down."""
_chats_lock = threading.Lock()
"""Held to read and to change ``_chats`` and ``_hearing``."""


def _bad(message: str) -> RefusalError:
    """Return the refusal of a malformed request."""
    return RefusalError("bad_request", message)


def _part(raw: object, role: str) -> dict[str, Any]:
    """Return a content part with the fields a part has: text, or a user's picture or PDF."""
    if isinstance(raw, dict):
        if raw.get("type") == "text" and isinstance(raw.get("text"), str):
            return {"type": "text", "text": raw["text"]}
        picture = raw.get("image_url")
        if raw.get("type") == "image_url" and role == "user" and isinstance(picture, dict):
            url = picture.get("url")
            if isinstance(url, str) and _PICTURE.fullmatch(url):
                return {"type": "image_url", "image_url": {"url": url}}
            raise _bad("A picture is a data URL of a PNG, JPEG, GIF or WebP image.")
        file = raw.get("file")
        if raw.get("type") == "file" and role == "user" and isinstance(file, dict):
            data = file.get("file_data")
            if isinstance(data, str) and _PDF.fullmatch(data):
                return {"type": "file", "file": {"file_data": data}}
            raise _bad("A file is a data URL of a PDF.")
    raise _bad(
        "A content part is text or, in a user's message, a picture (image_url) or a PDF (file)."
    )


def _content(raw: object, role: str) -> str | list[dict[str, Any]]:
    """Return a message's content: its text, or the parts of a user's message with files."""
    if isinstance(raw, str):
        return raw
    if raw is None and role == "assistant":  # a turn of tool calls alone
        return ""
    if not isinstance(raw, list):
        raise _bad("The content of a message is text or a list of parts.")
    parts = [_part(part, role) for part in raw]
    if all(part["type"] == "text" for part in parts):
        return "\n".join(part["text"] for part in parts)
    return parts


def _is_json_object(text: object) -> bool:
    """Whether *text* is the JSON text of an object, as a tool call's arguments are."""
    try:
        return isinstance(text, str) and isinstance(json.loads(text), dict)
    except ValueError:
        return False


def _tool_call(raw: object) -> dict[str, Any]:
    """Return a tool call of an assistant's message with the fields a tool call has."""
    function = raw.get("function") if isinstance(raw, dict) else None
    if isinstance(raw, dict) and isinstance(function, dict):
        call_id, name, arguments = raw.get("id"), function.get("name"), function.get("arguments")
        if (
            isinstance(call_id, str) and call_id
            and isinstance(name, str) and _NAME.fullmatch(name)
            and _is_json_object(arguments)
        ):
            return {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
    raise _bad("A tool call has an id and a function with a name and JSON arguments.")


def _message(raw: object) -> dict[str, Any]:
    """Return a message with the fields a chat message has, and no other."""
    if not isinstance(raw, dict) or raw.get("role") not in _ROLES:
        raise _bad("A message has the role system, user, assistant or tool.")
    role = raw["role"]
    message: dict[str, Any] = {"role": role, "content": _content(raw.get("content"), role)}
    calls = raw.get("tool_calls") or []
    if role == "assistant" and calls:
        if not isinstance(calls, list):
            raise _bad("The tool calls of a message are a list.")
        message["tool_calls"] = [_tool_call(call) for call in calls]
    if role == "tool":
        call_id = raw.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
            raise _bad("A tool's message names the tool call it answers (tool_call_id).")
        message["tool_call_id"] = call_id
    return message


def _tool(raw: object) -> dict[str, Any]:
    """Return a tool definition with the fields a function tool has."""
    function = raw.get("function") if isinstance(raw, dict) else None
    if isinstance(function, dict):
        name = function.get("name")
        description = function.get("description", "")
        parameters = function.get("parameters", {"type": "object", "properties": {}})
        described = isinstance(description, str) and isinstance(parameters, dict)
        if isinstance(name, str) and _NAME.fullmatch(name) and described:
            return {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": parameters},
            }
    raise _bad("A tool is {type: 'function', function: {name, description, parameters}}.")


def _session_model(router: Path) -> str:
    """Return the model the model-routing SEA at *router* runs its sessions on.

    It is the SEA's ``model`` setting, else the catalog's default for the configured keys:
    the model a task picked under the SEA starts on (``_picker_model`` of the task runner).
    ``""`` for a SEA whose settings do not load (a task under it says why): no chat runs on it.
    """
    try:
        return str(sea_settings(router).get("model") or get_default_model())
    except SeaError:
        return ""


def _models(offered: Offered) -> tuple[list[dict[str, Any]], str]:
    """Return what a chat may name as its model now, and the default among it.

    The models are those of the user's picker without the ones that are an agent's command
    line on this machine.  Before them stand the model-routing SEAs of that picker whose
    session model (:func:`_session_model`) is one of these models: such an entry is the
    model's with the SEA's name, the vendor ``Router`` and the model's name as ``runs``.  The
    default is the user's when a chat may name it (a router too), else the catalog's for the
    configured keys, else the first model; ``""`` when there is no model.  The list is made
    anew by every call, so a chat runs on no model that left the user's settings before it
    was asked.  Making it takes the daemon tens of milliseconds, which a chat spends on its
    own thread.

    Args:
        offered: Returns what the daemon offers and its default model.
    """
    entries, default = offered()
    models = {
        str(entry["name"]): entry
        for entry in entries
        if entry["vendor"] != _ROUTER and not str(entry["name"]).startswith(_AGENT_CLIS)
    }
    sessions = {
        name: _session_model(path)
        for entry in entries
        if entry["vendor"] == _ROUTER
        for name, path in model_seas(str(entry["name"])).items()
    }
    routers = [
        {**models[runs], "name": name, "vendor": _ROUTER, "runs": runs}
        for name, runs in sessions.items()
        if runs in models
    ]
    names = [*(str(router["name"]) for router in routers), *models]
    candidates = [name for name in (default, get_default_model()) if name in names]
    return [*routers, *models.values()], (candidates + [*models, ""])[0]


def _models_report(offered: Offered) -> dict[str, Any]:
    """Return the fields of the ``models`` event: each model's name, vendor, prices and reach.

    The prices are in USD per million tokens, ``context`` is the model's window in tokens (0
    when unknown) and ``vision`` says whether it sees pictures.  A router has ``runs``, the
    name of the model whose prices and reach it is listed with: the one its chats run on.
    No endpoint and no key of a custom model is among them.
    """
    models, default = _models(offered)
    report = []
    for entry in models:
        runs = str(entry.get("runs", entry["name"]))
        info = MODEL_INFO.get(runs)
        report.append({
            "name": str(entry["name"]),
            "vendor": entry["vendor"],
            "input": entry["inp"],
            "output": entry["out"],
            "context": info.context_length if info is not None else 0,
            "vision": model_supports_images(runs),
            **({"runs": runs} if "runs" in entry else {}),
        })
    return {"models": report, "default": default}


def _model_name(wanted: object, offered: Offered) -> str:
    """Return the model a request runs on: the one it names, else the user's default.

    A request that names a router, or names nothing while the default is one, runs on the
    router's session model.
    """
    models, default = _models(offered)
    if wanted in (None, ""):
        if not default:
            raise RefusalError(
                "unavailable", "KISS Sorcar has no model to ask: add a key in Settings.",
            )
        wanted = default
    for entry in models:
        if entry["name"] == wanted:
            return str(entry.get("runs", wanted))
    raise RefusalError("model_not_allowed", "The model is not one of the user's in KISS Sorcar.")


def _checked(raw: object, offered: Offered) -> _Request:
    """Return the request *raw* as the model is asked it, or refuse it.

    The messages and tools are copied field by field, so nothing a page adds to them reaches
    the model layer.  ``json`` puts the rule of a JSON answer before the messages,
    ``effort`` says how much the model may reason first, and ``timeout`` (seconds) shortens
    the time the chat may take.

    Args:
        raw: The ``request`` of an ``officeAi`` chat command.
        offered: Returns what the daemon offers and its default model.

    Raises:
        RefusalError: ``bad_request``, ``too_large``, ``model_not_allowed`` or ``unavailable``.
    """
    if not isinstance(raw, dict):
        raise _bad("A chat request is an object.")
    if len(json.dumps(raw, ensure_ascii=False, separators=(",", ":"))) > LIMITS["request_chars"]:
        raise RefusalError(
            "too_large", f"A request has at most {LIMITS['request_chars']} characters.",
        )
    messages, tools = raw.get("messages"), raw.get("tools") or []
    if not isinstance(messages, list) or not messages or not isinstance(tools, list):
        raise _bad("A chat request has a list of messages and may have a list of tools.")
    if len(messages) > LIMITS["messages"] or len(tools) > LIMITS["tools"]:
        raise RefusalError(
            "too_large",
            f"A request has at most {LIMITS['messages']} messages and {LIMITS['tools']} tools.",
        )
    config: dict[str, Any] = {}
    max_tokens, temperature = raw.get("max_tokens"), raw.get("temperature")
    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens < 1:
            raise _bad("max_tokens is a positive whole number.")
        config["max_tokens"] = max_tokens
    if temperature is not None:
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise _bad("temperature is a number from 0 to 2.")
        config["temperature"] = temperature
    effort = raw.get("effort")
    if effort is not None:
        if effort not in _EFFORTS:
            raise _bad("effort is low, medium or high.")
        config["reasoning_effort"] = effort
    seconds = raw.get("timeout", LIMITS["timeout_seconds"])
    if type(seconds) not in (int, float) or not seconds > 0:
        raise _bad("timeout is a positive number of seconds.")
    name = _model_name(raw.get("model"), offered)
    checked = [_message(message) for message in messages]
    as_json = raw.get("json") is True
    if as_json:
        checked.insert(0, {"role": "system", "content": _JSON_RULE})
    return _Request(
        model=name,
        messages=checked,
        tools=[_tool(tool) for tool in tools],
        config={**(own_endpoint(name) or {}), **config},
        as_json=as_json,
        stream=raw.get("stream") is True,
        seconds=min(seconds, LIMITS["timeout_seconds"]),
    )


def _usage(built: Model, response: Any) -> tuple[dict[str, int], float]:
    """Return the tokens and the USD cost of one model *response*, as an agent's call is billed.

    What the provider says it charged comes first; else the catalog's rates for the counted
    tokens, times the factor of the tier the provider served (``KISSAgent._usage_of_response``).

    Args:
        built: The model that answered.
        response: Its response, or the partial one of a call that raised.
    """
    counts = built.extract_input_output_token_counts_from_response(response)
    reported = built.extract_cost_from_response(response)
    if isinstance(reported, int | float):
        cost = float(reported)
    else:
        cost = calculate_cost(built, *counts) * built.cost_multiplier_for_response(response)
    # input, output, cache read, cache write, long cache write, then audio in, audio out,
    # audio cache read and image out where the adapter counts them.
    padded = (*counts, 0, 0, 0, 0, 0)[:9]
    output = padded[1] + padded[6] + padded[8]
    total = sum(padded)
    usage = {
        "input_tokens": total - output,
        "output_tokens": output,
        "cached_tokens": padded[2] + padded[7],
        "total_tokens": total,
    }
    return usage, cost


def _account(user: str, model_name: str, tokens: int, cost: float) -> None:
    """Add the spend of one model call to the history, where the Spend panel sums it.

    The task rows of the history are the daemon's one ledger of model spend.  A chat of the
    office belongs to no task, so its spend goes to a row of its own: one finished row per
    user, local day and model, all of a user in one chat, found again by an id made of the
    three.  The row holds nothing of any request: its tokens and cost are the sums, its
    steps the number of calls, and its text the same label on every row, so that the
    composer's history, which lists the texts of the tasks, gets one line of it and no
    more.

    The row is made empty by a call that finds none, and the spend of every call, that one's
    too, is added to it in one transaction of the database.  The row's id is its key there:
    of the threads and daemons that make it at the same moment (daemons may share a KISS
    home) one inserts it and the others are told that it is there, so no charge depends on
    who made the row.  A failure here is logged and costs the caller nothing: the reply is
    the page's whatever the ledger does.

    Args:
        user: The address of the user the chat ran for (``""`` where nobody is signed in).
        model_name: The model that was asked.
        tokens: The tokens of the call.
        cost: Its cost in USD.
    """
    day = time.strftime("%Y-%m-%d")
    row = hashlib.sha256(f"{_LABEL}\n{user}\n{day}\n{model_name}".encode()).hexdigest()[:32]
    chat = hashlib.sha256(f"{_LABEL}\n{user}".encode()).hexdigest()[:32]
    try:
        if _add_late_task_usage(row, tokens, cost, 1, banked=True)[0]:
            return
        now = int(time.time() * 1000)
        extra: dict[str, object] = {"model": model_name, "user": user, "startTs": now, "endTs": now}
        with contextlib.suppress(sqlite3.IntegrityError):  # the row is there: another made it
            _add_task(_LABEL, chat, extra, row)
            _save_task_result(f"What KISS Office asked {model_name} on {day}.", row, success=True)
        if not _add_late_task_usage(row, tokens, cost, 1, banked=True)[0]:
            logger.warning("The spend of a KISS Office chat was not recorded: its row is gone")
    except Exception:
        logger.warning("The spend of a KISS Office chat was not recorded", exc_info=True)


def _call_out(call: dict[str, Any], index: int) -> dict[str, Any]:
    """Return a tool call the model made, in the shape of a chat message's ``tool_calls``."""
    arguments = call.get("arguments")
    return {
        "id": call.get("id") or f"call_{index}",
        "type": "function",
        "function": {
            "name": call["name"],
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {}),
        },
    }


def _ask(request: _Request, config: dict[str, Any], relay: _Relay, user: str) -> dict[str, Any]:
    """Ask the request's model once and return the ``result`` of the chat's ``done`` event.

    The call streams, so that the thread's stop event ends it (the model layer's stream
    watchdog).  Whatever the call is known to have cost is added to the user's spend, also
    when it raised.  A reply the output cap cut short is returned with the text it holds and
    ``finish: "length"``, whether the adapter returned it or raised it; any other failure is
    raised as the model layer raised it.

    Args:
        request: The checked request.
        config: The model's configuration: the request's, or it without its temperature.
        relay: Takes the text as it is written.
        user: Whom the call is billed to.
    """
    built = build_model(request.model, config, relay.token, relay.thinking)
    adapter = sys.modules.get("kiss.core.models.anthropic_model")
    if adapter is not None and isinstance(built, adapter.AnthropicModel):
        # That adapter takes no temperature (it would log that it ignores one) and makes a
        # model that is not reasoning call a tool whenever it has tools, as an agent's loop
        # wants; a chat leaves the choice to the model, as the other adapters do.
        built.model_config.pop("temperature", None)
        if request.tools:
            built.model_config["tool_choice"] = {"type": "auto"}
    built.initialize("")
    built.conversation = request.messages
    calls: list[dict[str, Any]] = []
    error: BaseException | None = None
    try:
        calls, text, response = built.generate_and_process_with_tools(
            {}, tools_schema=request.tools or None,
        )
    except BaseException as raised:  # a stop is the model layer's KeyboardInterrupt
        error, response = raised, built.take_partial_usage_response()
        text = raised.text if isinstance(raised, OutputCapError) else ""
    usage, cost = _NO_USAGE, 0.0
    if response is not None:
        usage, cost = _usage(built, response)
        _account(user, request.model, usage["total_tokens"], cost)
    logger.debug("KISS Office chat on %s: %s tokens, $%.6f", request.model, usage, cost)
    if error is not None and not text:
        raise error
    cut_off = error is not None or stop_reason_of(response) in _CUT_OFF
    return {
        "message": {
            "role": "assistant",
            "content": text or "",
            "tool_calls": [_call_out(call, index) for index, call in enumerate(calls)],
        },
        "usage": usage,
        "cost": cost,
        "model": request.model,
        "finish": "length" if cut_off else "tool_calls" if calls else "stop",
    }


def _answer(request: _Request, user: str, relay: _Relay) -> dict[str, Any]:
    """Return the ``result`` of a chat: the model's reply to the checked *request*.

    A model that takes no temperature refuses a request that sets one: it is asked once more
    without it.  A reply without text and without tool calls is an error, and so is a reply
    to a ``json`` request that is no JSON text (a Markdown fence around it is taken off).

    Raises:
        RefusalError: ``model_error`` for an empty reply or one that is not the JSON asked for.
    """
    try:
        result = _ask(request, request.config, relay, user)
    except Exception as error:
        if "temperature" not in request.config or "temperature" not in str(error).lower():
            raise
        config = {key: value for key, value in request.config.items() if key != "temperature"}
        result = _ask(request, config, relay, user)
    message = result["message"]
    if not message["content"] and not message["tool_calls"]:
        raise RefusalError(
            "model_error",
            "The model answered nothing; a model that reasons first needs a larger max_tokens.",
        )
    if request.as_json and not message["tool_calls"]:
        text = message["content"].strip()
        fenced = _FENCE.match(text)
        message["content"] = fenced.group(1).strip() if fenced else text
        try:
            json.loads(message["content"])
        except ValueError:
            raise RefusalError("model_error", "The model did not answer with JSON.") from None
    return result


def _stop(chat: _Chat, reason: str) -> None:
    """Stop the model call of *chat*; its last event then carries the code *reason*."""
    chat.reason = reason
    chat.stop.set()


def _stop_chats(conn_id: str, bridge: str, chat_id: str, reason: str) -> None:
    """Stop the running chats of a connection: all, those of one office tab, or one of them.

    Args:
        conn_id: The connection.
        bridge: Its office tab, ``""`` for every tab of the connection.
        chat_id: The page's id of the chat, ``""`` for every chat of the tab.
        reason: The code the chats end with.
    """
    with _chats_lock:
        stopped = [
            chat
            for (conn, tab, one), chat in _chats.items()
            if conn == conn_id and bridge in ("", tab) and chat_id in ("", one)
        ]
    for chat in stopped:
        _stop(chat, reason)


def drop_connection(conn_id: str) -> None:
    """Stop the chats a closed connection asked for: nobody is left to read their replies.

    Args:
        conn_id: The id of the connection that went away.
    """
    _stop_chats(conn_id, "", "", "unavailable")


def _error(code: str, message: str) -> dict[str, Any]:
    """Return the fields of an ``error`` event."""
    return {"error": {"code": code, "message": message}}


def _run_chat(
    key: tuple[str, str, str], chat: _Chat, raw: object, user: str, offered: Offered, reply: Reply,
) -> None:
    """Run a registered chat on its own thread and send its last event.

    The thread publishes the chat's stop event, which a cancel, the chat's time limit and the
    end of the asking connection set: the model layer ends the model's stream on it.  The
    chat is no longer registered when its last event leaves, so the page that reads the event
    may start the next chat at once.

    Args:
        key: The chat's key in the registry.
        chat: Its entry there.
        raw: The ``request`` of the command.
        user: Whom the chat is billed to.
        offered: Returns what the daemon offers and its default model.
        reply: Sends an event of the chat.
    """
    stop_signal.set_thread_stop_event(chat.stop)
    timer: threading.Timer | None = None
    last: tuple[str, dict[str, Any]]
    try:
        request = _checked(raw, offered)
        timer = threading.Timer(request.seconds, _stop, (chat, "timeout"))
        timer.daemon = True
        timer.start()
        if chat.stop.is_set():
            raise KeyboardInterrupt
        last = "done", {"result": _answer(request, user, _Relay(reply, request.stream))}
    except RefusalError as refusal:
        last = "error", _error(refusal.code, str(refusal))
    except KeyboardInterrupt:
        last = "error", _error(chat.reason, _STOPPED[chat.reason])
    except Exception as error:
        last = "error", _error("model_error", str(error).removeprefix("KISS Error: ")[:600])
    finally:
        if timer is not None:
            timer.cancel()
        with _chats_lock:
            _chats.pop(key, None)
    reply(last[0], **last[1])


def _start_chat(
    key: tuple[str, str, str], raw: object, user: str, offered: Offered, reply: Reply,
) -> None:
    """Register the chat *key* and start its thread, or say why it cannot run now."""
    chat = _Chat()
    with _chats_lock:
        of_tab = sum(1 for other in _chats if other[:2] == key[:2])
        if key in _chats:
            refusal = _error("bad_request", "A chat with this id is running.")
        elif of_tab >= LIMITS["concurrent"] or len(_chats) >= _CHATS_MAX:
            refusal = _error("busy", "Too many chats are running; ask again when one has ended.")
        else:
            refusal = {}
            _chats[key] = chat
    if refusal:
        reply("error", **refusal)
        return
    thread = threading.Thread(
        target=_run_chat, args=(key, chat, raw, user, offered, reply),
        name="office-ai-chat", daemon=True,
    )
    try:
        thread.start()
    except RuntimeError:  # the process is out of threads
        with _chats_lock:
            _chats.pop(key, None)
        reply("error", **_error("busy", "The daemon cannot start another chat now."))


def _heard(audio: object) -> dict[str, Any]:
    """Return the fields of a ``heard`` event: what is said in *audio*, written down.

    Args:
        audio: The ``audio`` of the command: base64 of one utterance as 16 kHz mono signed
            16-bit little-endian PCM, at most ``LIMITS["audio_chars"]`` characters.

    Returns:
        ``{"text", "language"}``: the words in the language they were said in (``""`` for a
        sound without speech) and the tag of that language (``""`` when it is not known).

    Raises:
        RefusalError: ``bad_request`` or ``too_large`` when *audio* is not that;
            ``unavailable`` when the speech-to-text is not the sender's to ask
            (:func:`kiss.server.speech.transcription_refusal` says why) and when it did not
            answer: silence is not what was said then.
    """
    if not isinstance(audio, str) or not audio:
        raise _bad("A sound is base64 text.")
    if len(audio) > LIMITS["audio_chars"]:
        raise RefusalError(
            "too_large", f"A sound has at most {LIMITS['audio_chars']} characters of base64."
        )
    try:
        pcm = base64.b64decode(audio, validate=True)
    except ValueError:
        raise _bad("A sound is base64 text.") from None
    if len(pcm) % 2:
        raise _bad("A sound is 16-bit PCM: an even number of bytes.")
    refusal = speech.transcription_refusal()
    if refusal:
        raise RefusalError("unavailable", refusal)
    try:
        heard = dictation.transcribe_said(pcm)
    except Exception as error:  # whatever the model call raised: the page is told
        # Only the error's kind is logged: a provider's message may quote what was said.
        logger.warning(
            "KISS Office: an utterance could not be written down (%s)", type(error).__name__
        )
        raise RefusalError("unavailable", "The speech-to-text did not answer.") from None
    return {"text": heard["text"], "language": heard["language"] or ""}


def _run_transcription(tab: tuple[str, str], audio: object, reply: Reply) -> None:
    """Write a counted utterance down on its own thread and send its one event.

    The utterance is no longer counted when the event leaves, so the page that reads it may
    send the next one at once.

    Args:
        tab: The connection and the office tab that asked, as ``_hearing`` counts them.
        audio: The ``audio`` of the command.
        reply: Sends the event of the request.
    """
    last: tuple[str, dict[str, Any]]
    try:
        last = "heard", _heard(audio)
    except RefusalError as refusal:
        last = "error", _error(refusal.code, str(refusal))
    finally:
        with _chats_lock:
            _hearing.remove(tab)
    reply(last[0], **last[1])


def _start_transcription(tab: tuple[str, str], audio: object, reply: Reply) -> None:
    """Count an utterance of *tab* and start its thread, or say why it cannot be heard now."""
    with _chats_lock:
        busy = _hearing.count(tab) >= LIMITS["concurrent"] or len(_hearing) >= _CHATS_MAX
        if not busy:
            _hearing.append(tab)
    if busy:
        reply("error", **_error("busy", "Too much speech is being written down; say it again."))
        return
    thread = threading.Thread(
        target=_run_transcription, args=(tab, audio, reply),
        name="office-ai-transcribe", daemon=True,
    )
    try:
        thread.start()
    except RuntimeError:  # the process is out of threads
        with _chats_lock:
            _hearing.remove(tab)
        reply("error", **_error("busy", "The daemon cannot write down more speech now."))


def _reply(send: Send, conn_id: str, bridge: str, chat_id: str, event: str, **fields: Any) -> None:
    """Send one ``officeAiReply`` event to the connection that asked."""
    reply = {"type": "officeAiReply", "bridge": bridge, "id": chat_id, "event": event, **fields}
    send(reply, conn_id)


def handle(cmd: dict[str, Any], user: str, offered: Offered, send: Send) -> None:
    """Answer one ``officeAi`` command of a Sorcar page.

    ``op`` is ``hello`` (answered ``ready`` with :data:`LIMITS`), ``models`` (answered
    ``models``: the models a chat may run on and the default), ``chat`` (answered with
    ``text`` events when the request asks to ``stream``, then ``done`` with the result or
    ``error``), ``transcribe`` (answered ``heard`` with the ``text`` and the ``language`` of
    what is said in its ``audio``, or ``error``) or ``cancel`` (no answer of its own: the chat
    it stops answers ``error`` with the code ``cancelled``; without an ``id`` it stops every
    chat of the office tab).  ``bridge`` names the office tab of the page and ``id`` the
    request in that tab; both are echoed.  A command without the id of its connection, or
    with a ``bridge`` or an ``id`` that is none, is dropped: its answer would have nowhere to
    go.

    Args:
        cmd: The command, stamped with its ``connId``.
        user: The address of its sender, whom its chats are billed to.
        offered: Returns the models the daemon offers the sender and their default.
        send: Sends an event to the connection of the given id alone.
    """
    conn_id, bridge, chat_id, op = (cmd.get(key, "") for key in ("connId", "bridge", "id", "op"))
    named = isinstance(bridge, str) and _ID.fullmatch(bridge)
    if not (isinstance(conn_id, str) and conn_id and named):
        return
    if chat_id != "" and not (isinstance(chat_id, str) and _ID.fullmatch(chat_id)):
        return
    reply = functools.partial(_reply, send, conn_id, bridge, chat_id)
    if op == "hello":
        reply("ready", limits=LIMITS)
    elif op == "models":
        reply("models", **_models_report(offered))
    elif op == "cancel":
        _stop_chats(conn_id, bridge, chat_id, "cancelled")
    elif op == "chat" and chat_id:
        _start_chat((conn_id, bridge, chat_id), cmd.get("request"), user, offered, reply)
    elif op == "transcribe" and chat_id:
        _start_transcription((conn_id, bridge), cmd.get("audio"), reply)
    else:
        reply("error", **_error("bad_request", "Unknown request."))
