# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Abstract base class for LLM provider model implementations.

Also contains shared text-based tool calling helpers used by models that
lack native function calling support (e.g. DeepSeek R1, Claude Code CLI),
and — beside :class:`CLITextModel`, the base class of both CLI-backed
transports — the subprocess supervision those two share:
:class:`_CLIProcess` and :class:`_ToolCallFilteredStream`.
"""

import ast
import base64
import codecs
import contextlib
import dataclasses
import functools
import hashlib
import importlib
import inspect
import io
import json
import logging
import math
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import types as types_module
import typing
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import IO, Any, Union, get_args, get_origin

from kiss.core import model_access, singularity, stop_signal, user_context
from kiss.core.context_compaction import ARGUMENT_STUB_PREFIX
from kiss.core.kiss_error import KISSError
from kiss.core.locked import locked_call
from kiss.core.models.heif import (
    HEIF_MIME_TYPES,
    heif_to_jpeg,
    is_heif,
)
from kiss.core.models.stream_abort import (
    DEFAULT_STREAM_STALL_TIMEOUT,
    RequestAbortWatchdog,
    make_pool_abortable,
    stop_aware_events,
    stop_error,
)
from kiss.core.processes import (
    _REAP_GRACE_SECONDS,
    IS_WINDOWS,
    SIGKILL,
    _pipe_readable,
    child_environ,
    exit_status_unreaped,
    exited_unreaped,
    kill_process_group,
    pid_handed_on,
    popen_process_group,
    signal_unreaped_child,
)
from kiss.core.tool_interrupt import call_without_injection, wait_interruptible
from kiss.core.tool_schema import declared_schema, is_unlisted

if typing.TYPE_CHECKING:  # pragma: no cover
    from kiss.core.models.model_info import ModelInfo

logger = logging.getLogger(__name__)

TokenCallback = Callable[[str], None]

ThinkingCallback = Callable[[bool], None]

# What ``json.loads`` raises for text it cannot decode: ``JSONDecodeError``,
# a plain ``ValueError`` at the decoder's integer digit limit, and
# ``RecursionError`` for nesting past its recursion limit.
_UNDECODABLE_JSON = (ValueError, RecursionError)

SUPPORTED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
    "application/pdf",
    "audio/mpeg",
    "audio/wav",
    "audio/x-wav",
    "audio/ogg",
    "audio/webm",
    "audio/flac",
    "audio/aac",
    "audio/mp4",
    "video/mp4",
    "video/webm",
    "video/ogg",
    "video/mpeg",
    "video/quicktime",
}

_RESPONSES_PART_TYPES = {
    "input_text",
    "output_text",
    "input_image",
    "input_file",
    "input_audio",
    "refusal",
}


def _responses_parts_to_chat_parts(parts: list[Any]) -> list[dict[str, Any]]:
    """Convert Responses-API message content parts to Chat-Completions parts.

    ``input_text`` / ``output_text`` become ``text`` parts, ``refusal``
    becomes a ``text`` part, ``input_image`` becomes an ``image_url`` part,
    ``input_file`` becomes a ``file`` part (an uploaded file keeps its
    ``file_id``) and ``input_audio`` passes through (the shapes match).
    Parts already in Chat-Completions shape are passed through unchanged.

    Args:
        parts: Content parts from a Responses-API message item.

    Returns:
        Chat-Completions-format content parts.
    """
    out: list[dict[str, Any]] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in ("input_text", "output_text"):
            out.append({"type": "text", "text": str(part.get("text", ""))})
        elif ptype == "refusal":
            text = str(part.get("refusal", ""))
            if text.strip():
                out.append({"type": "text", "text": text})
        elif ptype == "input_image":
            url = part.get("image_url", "")
            if isinstance(url, str) and url:
                out.append({"type": "image_url", "image_url": {"url": url}})
        elif ptype == "input_file":
            if part.get("file_id") and not part.get("file_data"):
                # An uploaded file, named by its id.
                out.append({"type": "file", "file": {"file_id": part["file_id"]}})
            else:
                out.append(
                    {
                        "type": "file",
                        "file": {
                            "filename": part.get("filename", "attachment.pdf"),
                            "file_data": part.get("file_data", ""),
                        },
                    }
                )
        else:
            out.append(part)
    return out


def responses_items_to_chat_messages(
    conversation: list[Any], out: list[Any] | None = None
) -> list[Any]:
    """Convert OpenAI Responses-API input items to Chat-Completions messages.

    :class:`~kiss.core.models.openai_compatible_model2.OpenAICompatibleModel2`
    stores its conversation as Responses-API ``input`` items (``message``
    items with ``input_text`` / ``output_text`` parts, standalone
    ``function_call`` / ``function_call_output`` / ``reasoning`` items).
    When such a conversation is handed off to another provider's model
    (:func:`hand_off_conversation`, or a model's own normalizer), those
    items must first be translated to the OpenAI Chat Completions format
    that every other model's normalizer understands:

    * ``function_call`` items become ``tool_calls`` entries merged into the
      immediately preceding assistant message (or a fresh assistant message
      when none precedes),
    * ``function_call_output`` items become ``role="tool"`` messages,
    * ``reasoning`` items (hidden provider state) are dropped,
    * ``message`` items keep their role and have their ``input_*`` /
      ``output_*`` content parts converted to Chat-Completions parts.

    Messages already in Chat-Completions (or another provider's) format are
    passed through unchanged, so the conversion is safe to apply to any
    conversation.  Shared message dicts are never mutated (copy-on-write).

    Args:
        conversation: The conversation, possibly containing Responses items.
        out: The converted messages *conversation* continues, which are
            extended in place (calls that open *conversation* join their
            last assistant message); a new list when omitted.

    Returns:
        The conversation with all Responses-API items converted to
        Chat-Completions format: *out*.
    """
    if out is None:
        out = []
    # The assistant message made here to hold calls, once there is one: the
    # next calls are appended to its own list while it is the last message.
    holder: dict[str, Any] = {}
    for item in conversation:
        if not isinstance(item, dict):
            out.append(item)
            continue
        itype = item.get("type")
        role = item.get("role")
        if itype == "function_call":
            args = item.get("arguments")
            tc = _chat_tool_call_entry(
                item.get("call_id", ""),
                item.get("name", ""),
                args if isinstance(args, str) else json.dumps(args or {}),
            )
            prev = out[-1] if out else None
            if prev is holder:
                holder["tool_calls"].append(tc)
            elif isinstance(prev, dict) and prev.get("role") == "assistant":
                holder = out[-1] = {**prev, "tool_calls": [*(prev.get("tool_calls") or []), tc]}
            else:
                holder = {"role": "assistant", "content": "", "tool_calls": [tc]}
                out.append(holder)
            continue
        if itype == "function_call_output":
            output = item.get("output", "")
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id", ""),
                    "content": output if isinstance(output, str) else json.dumps(output),
                }
            )
            continue
        if role is None:
            continue
        content = item.get("content")
        if isinstance(content, list) and any(
            isinstance(p, dict) and p.get("type") in _RESPONSES_PART_TYPES for p in content
        ):
            converted: dict[str, Any] = {
                "role": role,
                "content": _responses_parts_to_chat_parts(content),
            }
            if item.get("tool_calls"):
                converted["tool_calls"] = item["tool_calls"]
            out.append(converted)
            continue
        if itype == "message":
            out.append({"role": role, "content": content})
            continue
        out.append(item)
    return out


def image_mime_type(data: bytes) -> str | None:
    """The image format ``data`` starts with, from its file header.

    A file's extension is not its format: Terminal-Bench ships ``.png``
    files that hold WebP bytes, and a vision API rejects the whole
    request when the declared ``media_type`` and the bytes disagree
    (Anthropic: "The image was specified using the image/png media type,
    but the image appears to be a image/webp image").

    Args:
        data: Raw file bytes (only the first 12 are inspected).

    Returns:
        ``image/png``, ``image/jpeg``, ``image/gif`` or ``image/webp`` when
        the header identifies one of the formats the vision APIs accept;
        ``None`` otherwise.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


@dataclasses.dataclass
class Attachment:
    """A file attachment (image, document, audio, or video) to include in a prompt.

    Attributes:
        data: Raw file bytes.
        mime_type: MIME type string (e.g. "image/jpeg", "application/pdf",
            "audio/mpeg", "video/mp4").
        path: The absolute path of the file the bytes were read from, on
            the machine the task runs on; ``""`` when unknown (a pasted
            image, a file from another machine).
    """

    data: bytes
    mime_type: str
    path: str = ""

    @staticmethod
    def from_bytes(data: bytes, mime_type: str) -> "Attachment":
        """Create an Attachment from raw bytes, labelled by the file header.

        The declared MIME type is ignored whenever the header identifies the
        format: iOS and the browsers disagree about (and sometimes omit) the
        type of a camera photo, and a file's extension can lie (a ``.png``
        holding WebP bytes), which makes a vision API reject the request.
        iPhone camera photos arrive as HEIC, which the OpenAI and Anthropic
        vision APIs reject; such bytes are transcoded to JPEG here so that
        every model sees a format it understands.

        Args:
            data: Raw file bytes.
            mime_type: MIME type reported by the sender, if any; used when
                the header is not one of the recognised image formats.

        Returns:
            An Attachment holding either the original bytes or, for a HEIF
            photo on a host with a HEIF decoder, its JPEG rendition.
        """
        if not is_heif(data):
            return Attachment(data=data, mime_type=image_mime_type(data) or mime_type)
        jpeg = heif_to_jpeg(data)
        if jpeg is not None:
            return Attachment(data=jpeg, mime_type="image/jpeg")
        # Without a decoder the photo still reaches Gemini, the one provider
        # that accepts HEIF natively; a correct label beats a wrong one.
        return Attachment(data=data, mime_type="image/heic")

    def to_base64(self) -> str:
        """Return the file data as a base64-encoded string."""
        return base64.b64encode(self.data).decode("ascii")

    def to_data_url(self) -> str:
        """Return a data: URL suitable for OpenAI image_url fields."""
        return f"data:{self.mime_type};base64,{self.to_base64()}"


# Both sentinels carry a random per-process token.  Tool results routinely
# quote arbitrary text (a Read of this file, grep output, a web page, a
# command's stdout); with a fixed sentinel any such text was rewritten into
# placeholders, and text shaped like a block injected bytes of its choosing
# into the model's context.  Only encode_binary_attachment() in this process
# knows the token, so only the blocks it produced are decoded.
_BINARY_ATTACHMENT_TOKEN = secrets.token_hex(16)
BINARY_ATTACHMENT_OPEN = (
    f"<<KISS_BINARY_ATTACHMENT {_BINARY_ATTACHMENT_TOKEN} mime_type={{mime_type}}>>"
)
BINARY_ATTACHMENT_OPEN_RE = re.compile(
    re.escape(BINARY_ATTACHMENT_OPEN).replace(re.escape("{mime_type}"), r"([^>\s]+)")
)
BINARY_ATTACHMENT_CLOSE = f"<</KISS_BINARY_ATTACHMENT {_BINARY_ATTACHMENT_TOKEN}>>"

# The Read tool may also embed a HEIF photo: parse_binary_attachments() runs
# it through Attachment.from_bytes(), which transcodes it to JPEG.
READ_TOOL_BINARY_MIME_TYPES = set(SUPPORTED_MIME_TYPES) | set(HEIF_MIME_TYPES)


def encode_binary_attachment(mime_type: str, data: bytes) -> str:
    """Encode ``data`` for inline transport inside a tool result string.

    Args:
        mime_type: MIME type label (e.g. ``"image/png"``).
        data: Raw file bytes.

    Returns:
        A sentinel-wrapped base64 payload that
        :func:`parse_binary_attachments` will later decode back into an
        :class:`Attachment`.
    """
    opener = BINARY_ATTACHMENT_OPEN.format(mime_type=mime_type)
    return f"{opener}{Attachment(data, mime_type).to_base64()}{BINARY_ATTACHMENT_CLOSE}"


def parse_binary_attachments(text: str, transcode: bool = True) -> tuple[str, list[Attachment]]:
    """Split a tool result string into plain text + binary attachments.

    Scans ``text`` for ``<<KISS_BINARY_ATTACHMENT ...>>...<<...>>`` blocks
    produced by :func:`encode_binary_attachment` in this process and
    returns the residual plain text (with each block replaced by a short
    ``[attached image/png, N bytes]`` placeholder) along with the decoded
    :class:`Attachment` list.  A block written by any other process, or
    text quoting the sentinel's shape, lacks this process's token and is
    left as it is.

    Args:
        text: Raw tool result content possibly containing sentinel blocks.
        transcode: Whether each attachment is built by
            :meth:`Attachment.from_bytes`, which runs the HEIF converter
            on a HEIC photo.  ``False`` for a caller that keeps the text
            only: the payload is returned as it was embedded.

    Returns:
        ``(plain_text, attachments)``.  If the input has no sentinels,
        returns ``(text, [])`` unchanged.
    """
    attachments: list[Attachment] = []
    out_parts: list[str] = []
    cursor = 0
    for match in BINARY_ATTACHMENT_OPEN_RE.finditer(text):
        open_start, open_end = match.span()
        if open_start < cursor:
            # An opener inside the block just consumed (only possible in
            # text this process assembled from its own sentinels).
            # Skipping it keeps the scan linear: without this, every
            # such opener re-searched for the same closer and re-decoded
            # the overlapping payload, which is quadratic.
            continue
        close_idx = text.find(BINARY_ATTACHMENT_CLOSE, open_end)
        if close_idx == -1:  # pragma: no cover – defensive: malformed sentinel
            break
        mime_type = match.group(1)
        b64_payload = text[open_end:close_idx]
        out_parts.append(text[cursor:open_start])
        cursor = close_idx + len(BINARY_ATTACHMENT_CLOSE)
        try:
            data = base64.b64decode(b64_payload, validate=False)
        except Exception:
            # validate=False still rejects a payload of the wrong length
            # (incorrect padding); keep the surrounding text, drop the block.
            logger.debug("Failed to decode binary attachment", exc_info=True)
            out_parts.append(f"[undecodable {mime_type} attachment dropped]")
            continue
        out_parts.append(f"[attached {mime_type}, {len(data)} bytes]")
        attachments.append(
            Attachment.from_bytes(data, mime_type) if transcode else Attachment(data, mime_type)
        )
    out_parts.append(text[cursor:])
    return "".join(out_parts), attachments


def _tool_result_to_string(result_dict: dict[str, Any]) -> str:
    """Return a provider-safe string for a tool result payload.

    Structured values are JSON encoded consistently across the base,
    Chat-Completions, and Responses implementations.  Values unsupported by
    JSON fall back to ``str`` so attachment parsing always receives text.
    """
    raw_result = result_dict["result"] if "result" in result_dict else str(result_dict)
    if isinstance(raw_result, str):
        return raw_result
    try:
        return json.dumps(raw_result, ensure_ascii=False)
    except TypeError:
        return str(raw_result)


def parse_tool_arguments(arguments: Any) -> dict[str, Any]:
    """Return a tool call's ``arguments`` as a dict.

    Adapters store arguments as dicts, but a conversation handed off from
    an OpenAI-schema model (e.g. via the Sorcar ``set_model`` tool) stores
    them as JSON strings.  A blank string, unparseable JSON, JSON that is
    not an object, or any other value degrades to ``{}``.

    Args:
        arguments: The arguments value (dict, JSON string, or anything else).

    Returns:
        The arguments as a dict.
    """
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str) or not arguments.strip():
        return {}
    try:
        parsed = json.loads(arguments)
    except _UNDECODABLE_JSON:
        logger.debug("Exception caught", exc_info=True)
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _chat_tool_call_entry(call_id: str, name: str, args_json: str) -> dict[str, Any]:
    """Return the Chat Completions ``tool_calls`` entry for one call.

    Args:
        call_id: The provider's call id.
        name: The tool name.
        args_json: The model's argument string, stored verbatim so the
            conversation replays exactly what the model wrote.
    """
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args_json}}


def split_data_url(
    url: str, default_mime: str = "application/octet-stream"
) -> tuple[str, str] | None:
    """Split a base64 ``data:`` URL into its media type and base64 payload.

    Args:
        url: A URL that may be a ``data:<media_type>;base64,<data>`` URL.
        default_mime: The media type to report when the URL omits one.

    Returns:
        A ``(media_type, base64_data)`` tuple, or ``None`` when *url* is
        not a base64 data URL with a non-empty payload.
    """
    if not url.startswith("data:"):
        return None
    header, _, data = url.partition(",")
    if ";base64" not in header or not data:
        return None
    media_type = header[len("data:") :].split(";", 1)[0]
    return media_type or default_mime, data


def pop_max_tokens_and_stop(params: dict[str, Any]) -> tuple[Any, list[Any] | None]:
    """Pop the OpenAI-style output-cap and stop aliases out of *params*.

    ``max_tokens`` and ``max_completion_tokens`` name the same cap; both
    are removed and the first one set wins.  ``stop`` is removed and
    returned as a list (a bare string becomes a one-item list) so the
    caller can store it under the provider's ``stop_sequences`` key.

    Args:
        params: Request parameters, mutated in place.

    Returns:
        ``(max_tokens, stop_sequences)``, each ``None`` when not set.
    """
    max_tokens = params.pop("max_tokens", None)
    max_completion_tokens = params.pop("max_completion_tokens", None)
    if max_tokens is None:
        max_tokens = max_completion_tokens
    stop = params.pop("stop", None)
    if isinstance(stop, str):
        stop = [stop]
    elif not isinstance(stop, list):
        stop = None
    return max_tokens, stop


def iter_assistant_tool_calls(message: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Yield ``(function_name, tool_call_id)`` for every tool call in *message*.

    Recognises both message shapes a conversation can carry — OpenAI
    ``tool_calls`` entries and Anthropic ``tool_use`` content blocks — so
    a conversation handed off between providers (e.g. via the Sorcar
    ``set_model`` tool) is read the same way everywhere.  A missing name
    or id yields ``""``.

    Args:
        message: One assistant message.

    Yields:
        ``(function_name, tool_call_id)`` per tool call, in message order.
    """
    for tc in message.get("tool_calls") or []:
        if isinstance(tc, dict):
            yield (tc.get("function") or {}).get("name", ""), tc.get("id", "")
    content = message.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                yield block.get("name", ""), block.get("id", "")


# The one canonical audio table: MIME type -> the short format string the
# OpenAI SDKs use (``input_audio.format``).  The two other spellings of the
# same knowledge — format -> MIME (Anthropic's Whisper fallback) and
# MIME -> file extension (the Whisper upload filename) — are derived below,
# so a new audio format is added in exactly one place.
_AUDIO_MIME_TO_FORMAT: dict[str, str] = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/ogg": "ogg",
    "audio/webm": "webm",
    "audio/flac": "flac",
    "audio/aac": "aac",
    "audio/mp4": "mp4",
}


# format -> MIME, keeping the FIRST (canonical) MIME for formats that have
# aliases: mp3 -> audio/mpeg (not audio/mp3), wav -> audio/wav.
def _invert_audio_table(mime_to_format: dict[str, str]) -> dict[str, str]:
    """Invert a MIME->format table, keeping the first (canonical) MIME per format."""
    inverted: dict[str, str] = {}
    for mime, fmt in mime_to_format.items():
        inverted.setdefault(fmt, mime)
    return inverted


_AUDIO_FORMAT_TO_MIME: dict[str, str] = _invert_audio_table(_AUDIO_MIME_TO_FORMAT)

# MIME -> filename extension; audio/mp4 bytes conventionally use ``.m4a``.
_AUDIO_MIME_TO_EXT: dict[str, str] = {
    mime: (".m4a" if fmt == "mp4" else f".{fmt}") for mime, fmt in _AUDIO_MIME_TO_FORMAT.items()
}


def _audio_mime_to_format(mime_type: str) -> str:
    """Map an audio MIME type to the short format string expected by OpenAI.

    Args:
        mime_type: An audio MIME type (e.g. "audio/mpeg").

    Returns:
        The short format string (e.g. "mp3"). Falls back to the MIME subtype
        if no explicit mapping exists.
    """
    fallback = mime_type.split("/", 1)[1] if "/" in mime_type else mime_type
    return _AUDIO_MIME_TO_FORMAT.get(mime_type, fallback)


def _audio_format_to_mime(fmt: str) -> str:
    """Map an OpenAI ``input_audio.format`` string to its audio MIME type.

    Args:
        fmt: The short format string (e.g. "mp3"); may be empty.

    Returns:
        The canonical MIME type (e.g. "audio/mpeg"); ``audio/<fmt>`` when no
        explicit mapping exists, and ``audio/mpeg`` for an empty format.
    """
    return _AUDIO_FORMAT_TO_MIME.get(fmt, f"audio/{fmt}" if fmt else "audio/mpeg")


#: Serializes the lazy imports of the provider modules and SDKs.  The
#: ``openai`` package's import graph is cyclic (``openai.resources.chat``,
#: ``openai.resources.responses`` and ``openai.resources.audio`` reach
#: each other through ``openai.types``), which Python's per-module import
#: locks resolve only when ONE thread walks the cycle: two threads
#: entering it from different modules (a task thread building its model
#: while the daemon's prewarm thread imports the other adapter, or a
#: transcription importing the audio resource) trip the import system's
#: deadlock detector and the import fails with ``_DeadlockError``.
#: Re-entrant so an import done under the lock may import another one.
_IMPORT_LOCK = threading.RLock()


def import_provider_module(name: str) -> types_module.ModuleType:
    """Import module *name* under the process-wide provider import lock.

    Every lazy import of a ``kiss.core.models`` provider module or of a
    provider SDK submodule (the package's lazy class attributes, the
    daemon's prewarm, the Responses-API delegate, the audio resource of
    :func:`transcribe_audio`) goes through here so that no two threads
    walk the SDK's import graph at the same time.  Interrupt-safe on a
    task thread (see :func:`kiss.core.locked.locked_call`).

    Args:
        name: Dotted module name, e.g. ``"kiss.core.models.gemini_model"``.

    Returns:
        The imported module.
    """
    return locked_call(_IMPORT_LOCK, importlib.import_module, name)


#: Bound on the whole of one :func:`transcribe_audio` call, SDK retries
#: included: five minutes outlasts any clip a prompt carries, and the SDK's
#: 120 s read timeout only bounds the silence between two bytes, so without
#: this a peer that keeps dripping bytes would hold the request build for good.
_TRANSCRIBE_DEADLINE_SECONDS = 300.0

#: What OpenAI charges per second of audio that ``whisper-1`` transcribes.
#: https://developers.openai.com/api/docs/pricing ("Transcription" table,
#: read 2026-12-03): model "Whisper" (``whisper-1``), estimated cost
#: "$0.006 / minute".  The page gives no rounding rule; the seconds billed
#: are the ``usage.seconds`` of the ``verbose_json`` reply ("Usage
#: statistics for models billed by audio input duration", whole seconds in
#: the API reference's examples: 4 for a ``duration`` of 3.32), else its
#: ``duration``.
WHISPER_USD_PER_SECOND = 0.006 / 60

#: ``open``: the innermost :func:`collect_transcription_fees` list of the thread.
_transcription_fees = threading.local()


def open_transcription_fees() -> list[float] | None:
    """Return the innermost :func:`collect_transcription_fees` list of the calling thread.

    What a thread started to work on the same request (the prompt-cache
    keep-alive) passes to its own :func:`collect_transcription_fees`, so
    that a transcription it pays for is billed with the request's.

    Returns:
        The open collector's list, or None when the thread has none open.
    """
    fees: list[float] | None = getattr(_transcription_fees, "open", None)
    return fees


@contextlib.contextmanager
def collect_transcription_fees(into: list[float] | None = None) -> Iterator[list[float]]:
    """Collect the fee of every :func:`transcribe_audio` call this thread makes meanwhile.

    A transcription is a paid OpenAI call made deep inside the building of
    a request for a model that takes no audio; whoever accounts for that
    request (``KISSAgent.run``) opens a collector around it.  The innermost
    collector open on the calling thread gets the fee; with none open the
    fee is kept nowhere, so nothing accumulates in the process and no fee
    reaches another task.

    Args:
        into: The list of a collector another thread has open
            (:func:`open_transcription_fees`, read on that thread), which
            this thread's fees join; None opens a collector of its own.

    Yields:
        The list each fee (USD) is appended to, and only ever appended
        to (possibly by two threads): its owner bills the fees by their
        position in it.
    """
    outer = getattr(_transcription_fees, "open", None)
    fees: list[float] = [] if into is None else into
    _transcription_fees.open = fees
    try:
        yield fees
    finally:
        _transcription_fees.open = outer


def _record_transcription_fee(transcript: Any) -> None:
    """Hand the fee of one Whisper *transcript* to the thread's open collector, if any.

    Never raises: a reply that does not say how much audio was billed (a
    gateway answering in plain text, a missing or invalid figure) is
    logged and bills nothing.

    Args:
        transcript: The SDK's ``verbose_json`` transcription object, or
            the reply's text when the endpoint did not answer in JSON.
    """
    fees: list[float] | None = getattr(_transcription_fees, "open", None)
    if fees is None:
        return
    reported: tuple[Any, Any] = (
        getattr(getattr(transcript, "usage", None), "seconds", None),
        getattr(transcript, "duration", None),
    )
    for value in reported:
        try:
            seconds = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(seconds) and seconds > 0:
            fees.append(seconds * WHISPER_USD_PER_SECOND)
            return
    logger.warning(
        "The transcription reply reports no usable audio duration (usage.seconds=%r, "
        "duration=%r): its Whisper fee is not billed",
        *map(user_context.log_value, reported),
    )


OPENAI_HOST_URL = "https://api.openai.com/v1"
"""The address of the OpenAI API itself, which ``OPENAI_BASE_URL`` replaces for the SDK."""


def transcribe_audio(
    data: bytes,
    mime_type: str,
    api_key: str | None = None,
    cancel: threading.Event | None = None,
) -> str:
    """Transcribe audio bytes to text using OpenAI's Whisper API.

    This is used as a fallback for model providers that do not support audio
    attachments natively (e.g. Anthropic).  The call runs synchronously while
    a request is being built, so its wait is bounded tightly: 10 s to
    connect, 120 s per attempt, the SDK's own retry of transient failures
    (connection errors, timeouts, 408/409/429 and 5xx) at most twice, and
    :data:`_TRANSCRIBE_DEADLINE_SECONDS` for the whole call.  That is the
    only retry policy; there is no loop here.  A
    :class:`~kiss.core.models.stream_abort.RequestAbortWatchdog` cuts the
    request at that deadline, and as soon as the task is stopped or
    *cancel* is set.

    OpenAI bills the call by the second of audio
    (:data:`WHISPER_USD_PER_SECOND`); the fee goes to the collector the
    calling thread has open (:func:`collect_transcription_fees`).

    Args:
        data: Raw audio file bytes.
        mime_type: MIME type of the audio (e.g. ``"audio/mpeg"``).
        api_key: OpenAI API key.  Falls back to the ``OPENAI_API_KEY``
            environment variable when *None*.
        cancel: An event of the caller's: once it is set no request is
            sent, and the one under way is cut unless its reply came
            first (see Raises) (the prompt-cache keep-alive's, whose
            tool call ended; the task goes on, and the ping is not
            sent: ``ping_cancelled``).

    Returns:
        The transcribed text.

    Raises:
        ValueError: If no API key is available.
        RuntimeError: If the transcription API call fails, or *cancel*
            was set before or during it.
        KeyboardInterrupt: The user pressed Stop before the request, which
            is then not sent, or during it.  A reply that arrives before
            the watchdog cuts the request (it looks every 100 ms) is
            taken, under a Stop and a set *cancel* alike: its fee is
            recorded and its text returned, for the caller to remember
            (``anthropic_model._transcript``; raising would make the
            next request pay for the clip again), which raises the Stop
            once the text is remembered (a ping is dropped:
            ``ping_cancelled``).
    """
    import httpx2

    openai = import_provider_module("openai")
    # ``client.audio`` imports this lazily; done here, under the lock.
    import_provider_module("openai.resources.audio")

    key = api_key or model_access.environment_key("OPENAI_API_KEY")
    if not key:
        raise ValueError("OpenAI API key is required for audio transcription")

    ext = _AUDIO_MIME_TO_EXT.get(mime_type, ".mp3")
    # Given no address the SDK takes OPENAI_BASE_URL, which is the machine's and holds
    # for the machine's key: a guest's own key is sent to OpenAI's own host alone.
    base_url = None if model_access.machine_credentials_usable("openai") else OPENAI_HOST_URL
    client = openai.OpenAI(
        api_key=key, base_url=base_url, timeout=httpx2.Timeout(120.0, connect=10.0), max_retries=2,
    )
    # Abortable pool: a Stop also reaches a request still setting up its
    # connection.  The private client is closed with the call.
    make_pool_abortable(client._client)
    try:
        with (
            client,
            RequestAbortWatchdog(
                client._client,
                _TRANSCRIBE_DEADLINE_SECONDS,
                "transcription-abort-watchdog",
                cancel,
            ),
        ):
            # Read with the watchdog armed: it first looks 100 ms from now, after a
            # fast request has been answered and paid, so a Stop or a *cancel* set
            # by then (before the call, during the setup above) is found here.
            if stop_signal.stop_requested():
                raise stop_error()
            if cancel is not None and cancel.is_set():
                raise RuntimeError("cancelled before it was sent")
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=(f"audio{ext}", data, mime_type),
                # Reports the seconds of audio, which the fee is computed from.
                response_format="verbose_json",
            )
            # The request is paid for: recorded before the watchdog and the
            # client are left, where a Stop can still end this call.
            _record_transcription_fee(transcript)
            # An endpoint that does not answer in JSON gives the SDK plain text.
            text = transcript if isinstance(transcript, str) else transcript.text
    except Exception as exc:
        if stop_signal.stop_requested():
            raise stop_error() from exc
        raise RuntimeError(f"Audio transcription failed: {exc}") from exc
    return str(text).strip()


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    """Return ``obj.key`` or ``obj[key]``, falling back to *default*.

    Provider responses arrive either as pydantic SDK objects (attribute
    access; OpenRouter's extra usage fields such as ``cost`` are pydantic
    extras readable the same way) or as plain dicts (gateway payloads,
    recorded JSON, the Responses-delegate path).

    Args:
        obj: A pydantic object, a dict, or ``None``.
        key: The attribute or mapping key to read.
        default: Returned when *obj* is ``None`` or lacks *key*.

    Returns:
        The field value, or *default*.
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _usd_amount(value: Any) -> float | None:
    """Return *value* as a USD amount, or ``None`` when it is not one.

    A reported cost is added to the run's spend, where ``NaN`` makes
    every later budget comparison false and a negative figure refunds
    the run; an integer beyond the float range does not convert at all.

    Args:
        value: A cost field of a response's ``usage``.

    Returns:
        The amount when *value* is a finite, non-negative number (a
        boolean is not), else ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if 0 <= value <= sys.float_info.max else None


def openrouter_reported_cost(response: Any) -> float | None:
    """Return the USD amount OpenRouter reports it charged for *response*.

    ``usage.cost`` is what OpenRouter charges the user's OpenRouter
    account.  On a BYOK request (``usage.is_byok``: it ran on the user's
    own provider key) that is OpenRouter's fee only, and the provider
    bills ``usage.cost_details.upstream_inference_cost`` to that key, so
    the two are added.  Without BYOK the provider's charge is already
    inside ``cost`` (live replies repeat it as ``upstream_inference_cost``).
    Here, not in the chat adapter, so the decisions adapter reads a reply
    the same way without loading the OpenAI SDK.

    Args:
        response: An OpenRouter reply (chat completion, Responses object,
            final stream chunk, decisions reply) or the dict form of one.

    Returns:
        ``usage.cost``, plus ``upstream_inference_cost`` when
        ``usage.is_byok`` is true, or ``None`` when the response has no
        ``usage.cost`` that is an amount (:func:`_usd_amount`, as is the sum).
    """
    usage = _get_attr_or_key(response, "usage")
    cost = _usd_amount(_get_attr_or_key(usage, "cost"))
    if cost is None or _get_attr_or_key(usage, "is_byok") is not True:
        return cost
    upstream = _get_attr_or_key(_get_attr_or_key(usage, "cost_details"), "upstream_inference_cost")
    return _usd_amount(cost + (_usd_amount(upstream) or 0.0))


# The request header that asks OpenRouter for the routing metadata of a
# reply, where a Responses reply names the provider that served it
# (:func:`openrouter_provider`).
OPENROUTER_METADATA_HEADER = "X-OpenRouter-Metadata"


def openrouter_provider(response: Any) -> str | None:
    """Return the name of the upstream provider OpenRouter served *response* from.

    OpenRouter serves one model id from several providers (``Anthropic``,
    ``Google``, ``Azure``), each with a prompt cache of its own, so a
    cache hit rate has to be read by provider.  A Chat Completions reply
    names it in ``provider``, as does every chunk of its stream.  A
    Responses reply names it only in the routing metadata a request asks
    for with :data:`OPENROUTER_METADATA_HEADER`: the entry of
    ``openrouter_metadata.endpoints.available`` that is ``selected``
    (seen live on 2026-12-19 in a blocking reply and in the response of
    the event that ends a stream).

    Args:
        response: An OpenRouter reply (chat completion, Responses object,
            final stream chunk) or the dict form of one.

    Returns:
        The provider's name, or ``None`` when the response names none.
    """
    provider = _get_attr_or_key(response, "provider")
    if not provider:
        metadata = _get_attr_or_key(response, "openrouter_metadata")
        available = _get_attr_or_key(_get_attr_or_key(metadata, "endpoints"), "available")
        for endpoint in available if isinstance(available, list) else ():
            if _get_attr_or_key(endpoint, "selected") is True:
                provider = _get_attr_or_key(endpoint, "provider")
                break
    return provider if isinstance(provider, str) and provider else None


def _iter_jsonl(lines: Iterable[str]) -> Iterator[Any]:
    """Yield the decoded JSON values of a JSONL event stream, one per line.

    Blank lines and lines that are not valid JSON are skipped: the CLI
    transports interleave their ``--json`` event stream with progress
    noise, and one undecodable line must not end the turn.

    Args:
        lines: The stream's lines (one event per line).

    Yields:
        Each decoded line — an event dict in a well-formed stream.
    """
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except _UNDECODABLE_JSON:
            continue


def normalize_content_blocks(
    content: Any,
    foreign_types: tuple[str, ...],
    convert_foreign: Callable[[dict[str, Any]], dict[str, Any] | None],
    keep_thinking: bool,
) -> list[dict[str, Any]]:
    """Normalize response content blocks to JSON-serializable dicts.

    Text blocks whose text is empty or whitespace-only are dropped: the
    APIs reject them (``text content blocks must contain non-whitespace
    text``).  A dict block whose ``type`` is one of *foreign_types* (the
    other provider's media parts, present after a conversation hand-off)
    is replaced by ``convert_foreign(block)`` or dropped when that returns
    ``None``; every other dict passes through.  SDK objects become dicts:
    ``text`` and ``tool_use`` by their fields, anything else by
    ``model_dump(exclude_none=True)`` or ``str()``.  ``thinking`` and
    ``redacted_thinking`` blocks are hidden provider state that must not
    be replayed to a different provider, so they are dropped unless
    *keep_thinking* (an SDK ``thinking`` object then keeps its
    ``thinking`` text and ``signature``).

    Args:
        content: The content blocks of a response or message (``None``
            for none).
        foreign_types: Block ``type`` values routed through *convert_foreign*.
        convert_foreign: Converts one foreign dict block, ``None`` to drop it.
        keep_thinking: Keep thinking blocks (same-provider replay).

    Returns:
        list[dict[str, Any]]: Normalized content blocks as dictionaries.
    """
    blocks: list[dict[str, Any]] = []
    if content is None:
        return blocks
    for block in content:
        if isinstance(block, dict):
            dict_block_type = block.get("type")
            if dict_block_type in ("thinking", "redacted_thinking") and not keep_thinking:
                continue
            if dict_block_type == "text" and not block.get("text", "").strip():
                continue
            if dict_block_type in foreign_types:
                converted = convert_foreign(block)
                if converted is not None:
                    blocks.append(converted)
                continue
            blocks.append(block)
            continue
        block_type = getattr(block, "type", None)
        if block_type in ("thinking", "redacted_thinking") and not keep_thinking:
            continue
        if block_type == "text":
            text = getattr(block, "text", "")
            if not text.strip():
                continue
            blocks.append({"type": "text", "text": text})
        elif block_type == "tool_use":
            blocks.append(
                {
                    "type": "tool_use",
                    "id": getattr(block, "id", ""),
                    "name": getattr(block, "name", ""),
                    "input": getattr(block, "input", {}) or {},
                }
            )
        elif block_type == "thinking":
            thinking_block: dict[str, Any] = {
                "type": "thinking",
                "thinking": getattr(block, "thinking", ""),
            }
            signature = getattr(block, "signature", None)
            if signature is not None:
                thinking_block["signature"] = signature
            blocks.append(thinking_block)
        elif hasattr(block, "model_dump"):
            blocks.append(block.model_dump(exclude_none=True))
        else:
            text = str(block)
            if not text.strip():
                continue
            blocks.append({"type": "text", "text": text})
    return blocks


def checked_nonempty(normalized: list[Any]) -> list[Any]:
    """Return the normalized conversation, raising when nothing is left to send.

    Every transport drops whitespace-only messages before a request; when
    that leaves no message at all the API would reject the request with an
    opaque error, so the transports raise this one instead.

    Args:
        normalized: The conversation after the transport's normalization.

    Returns:
        *normalized* unchanged.

    Raises:
        KISSError: When *normalized* is empty.
    """
    if not normalized:
        raise KISSError(
            "Cannot generate response: all messages have whitespace-only content "
            "that was filtered out. At least one message with non-whitespace "
            "content is required."
        )
    return normalized


def text_of_parts(parts: list[Any]) -> str:
    """Join the ``text`` of the ``text``-typed parts of a content array.

    Serves both Chat Completions content parts and normalized Anthropic
    content blocks: the ``text`` of every ``{"type": "text", ...}`` dict
    is concatenated and anything else is skipped.

    Args:
        parts: Content parts (dicts with a ``type``).

    Returns:
        The concatenated text.
    """
    return "".join(
        str(part.get("text", "") or "")
        for part in parts
        if isinstance(part, dict) and part.get("type") == "text"
    )


def flatten_content_to_text(content: Any) -> str:
    """Flatten a message ``content`` value into plain text.

    Used by the stateless CLI-backed models (Claude Code, Codex) whose
    prompt is a single text block.  Native content is a plain string, but a
    conversation handed off from another provider's model (e.g. via the
    Sorcar ``set_model`` tool) may carry Anthropic content-block lists or
    OpenAI content-part lists; interpolating those verbatim would dump raw
    dict reprs (including base64 payloads) into the prompt.

    ``text`` block text is kept, ``tool_use`` blocks are rendered as
    ``[Tool Call] name(args)``, ``tool_result`` blocks as their text
    payload, and hidden/binary blocks (``thinking``, images, documents,
    audio) are dropped or replaced by a short placeholder.

    Args:
        content: The message content (string, block list, or other).

    Returns:
        str: The flattened text.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        block_type = block.get("type")
        if block_type in ("thinking", "redacted_thinking"):
            continue
        if block_type == "text":
            parts.append(block.get("text", ""))
        elif block_type == "tool_use":
            parts.append(
                f"[Tool Call] {block.get('name', '')}({json.dumps(block.get('input') or {})})"
            )
        elif block_type == "tool_result":
            parts.append(flatten_content_to_text(block.get("content")))
        elif block_type in ("image", "image_url", "document", "file", "input_audio"):
            parts.append(f"[{block_type} attachment omitted]")
    return "\n".join(p for p in parts if p)


_TEXT_CALL_ID = re.compile(r"call_[0-9a-f]{8}([0-9a-f]{12})")
"""An id :func:`_new_call_id` makes; the group is the digest of the call."""


def _written_call(name: str, arguments: Any) -> str:
    """Return a call as a turn's text holds it, its name and arguments, in canonical JSON."""
    return json.dumps([name, arguments], sort_keys=True)


def _call_digest(written: str) -> str:
    """Return the digest of a call from its :func:`_written_call` text."""
    return hashlib.sha256(written.encode()).hexdigest()[:12]


def _new_call_id(written: str) -> str:
    """Return a new id for the call of a :func:`_written_call` text, ending in its digest."""
    return f"call_{uuid.uuid4().hex[:8]}{_call_digest(written)}"


def text_call_id(name: str, arguments: Any) -> str:
    """Return a new id for a call that a turn's text holds, ending in the call's digest.

    The record of such a call does not keep the arguments as the text
    wrote them: the framework types them by the tool's signature, and a
    compaction stubs them.  The digest still tells which call of the
    text the record is (:func:`_assistant_turn_text`).

    Args:
        name: The tool's name.
        arguments: The call's arguments as the text holds them, a JSON value.

    Returns:
        ``call_`` and twenty hex digits: eight random, twelve of the digest.
    """
    return _new_call_id(_written_call(name, arguments))


def _id_digest(call_id: Any) -> str | None:
    """Return the digest in the id of a text call, ``None`` for the id of any other call."""
    match = _TEXT_CALL_ID.fullmatch(call_id) if isinstance(call_id, str) else None
    return match.group(1) if match else None


def _same_json(one: Any, other: Any) -> bool:
    """Return whether *one* and *other* are one JSON value: ``1``, ``1.0`` and ``true`` are not."""
    try:
        return json.dumps(one, sort_keys=True) == json.dumps(other, sort_keys=True)
    except RecursionError:  # nested past what the encoder follows
        return False


def _argument_stubs(written: Any, stored: Any) -> dict[str, str]:
    """Return the stubs a compaction left in the *stored* arguments of a call, by argument name.

    *written* is the arguments of the same call in its turn's text: a
    stub the text wrote itself (the model copied one back) is no change.
    """
    if not (isinstance(written, dict) and isinstance(stored, dict)):
        return {}
    return {
        key: value
        for key, value in stored.items()
        if isinstance(value, str)
        and value.startswith(ARGUMENT_STUB_PREFIX)
        and written.get(key) != value
    }


def _stub_text_call(content: str, call: dict[str, Any], stubs: dict[str, str]) -> str:
    """Return *content* with the arguments of its text *call* replaced by their *stubs*.

    A stub takes the place of the argument itself, never of the same
    text elsewhere in the turn: the ``<parameter>`` of the ``<invoke>``
    that is the call, or the ``arguments`` of each entry of a JSON
    ``tool_calls`` block that is the call (a turn may write a block
    again; the parser reads the repeats as one call).  Such a block is
    written back as JSON, its text unescaped as a compaction writes it.

    Args:
        content: The turn's text.
        call: One of the calls :func:`_parse_text_based_tool_calls` reads in *content*.
        stubs: The stubs of the call's compacted arguments, by argument name.
    """
    invoke = _first_invoke(content)
    if invoke is not None:
        body = invoke.group(2)
        parameters = _XML_PARAMETER_RE.finditer(body, 0, _end_of_last("</parameter>", body))
        for parameter in reversed(list(parameters)):
            key = parameter.group(1)
            if key in stubs and parameter.group(2) == call["arguments"].get(key):
                start, end = (invoke.start(2) + offset for offset in parameter.span(2))
                content = content[:start] + stubs[key] + content[end:]
        return content
    for start, end, parsed in reversed(_iter_balanced_json_objects(content)):
        entries = [
            entry
            for calls in _iter_tool_calls_lists(parsed)
            for entry in calls
            if entry["name"] == call["name"]
            and _same_json(entry.get("arguments", {}), call["arguments"])
        ]
        for entry in entries:
            entry["arguments"] = entry["arguments"] | stubs
        if entries:
            try:
                block = json.dumps(parsed, ensure_ascii=False)
            except RecursionError:  # nested past what the encoder follows: the block stays
                continue
            # A lone surrogate keeps its JSON escape: no UTF-8 prompt carries it raw.
            block = block.encode("utf-8", "backslashreplace").decode("utf-8")
            content = content[:start] + block + content[end:]
    return content


def _replayed_call_digest(content: str, name: str) -> str | None:
    """Return the digest of the call of *name* that *content* is the rendering of, if it is one.

    Codex's replay of a call it was served is the call's rendering
    (:func:`render_tool_call`) and nothing else: the literals of the
    rendering are the call's arguments as the turn's text holds them.
    """
    opener, closer = f"```python\n{name}(", "\n```"
    if not (content.startswith(opener) and content.endswith(closer)):
        return None
    try:
        # The tool's name need not be a Python name: the call is parsed as one of ``f``.
        call = ast.parse("f(" + content[len(opener) : -len(closer)], mode="eval").body
        keywords = call.keywords if isinstance(call, ast.Call) else []
        arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in keywords}
        return _call_digest(_written_call(name, arguments))
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
        return None


def _assistant_turn_text(message: dict[str, Any], content: str) -> str:
    """Render an assistant *message* of the transcript: its text, then the calls the text lacks.

    The Chat-Completions and Gemini adapters (and converted Responses
    items) keep a call only in ``tool_calls``; it is rendered like an
    Anthropic ``tool_use`` block, ``[Tool Call] name(arguments)``.  The CLI
    adapters' own turns already carry their calls in the text (the raw
    ``{"tool_calls": ...}`` block or ``<invoke>``, or Codex's rendered
    invocation, see :func:`render_tool_call`), so those are not rendered
    twice.  A call is the text's when its id says so (:func:`text_call_id`:
    one call of the text, no more, has the digest in the id), or when the
    text holds a call of its name *and* arguments: prose that mentions
    the tool, or a same-name call with other arguments, records nothing.

    The record of a text call does not keep the arguments as written:
    they are typed by the tool's signature, and a compaction stubs them.
    A stub is put into the text as well, in the place of the argument
    itself (:func:`_stub_text_call`; Codex's rendering is rebuilt from
    the record): the compaction then shrinks what the CLI model reads,
    and the model can copy the stub back.

    Args:
        message: An assistant message in chat format.
        content: The message's flattened text.

    Returns:
        The turn's text, then one ``[Tool Call]`` line per call it lacks.
    """
    calls = message.get("tool_calls") or []
    written = _parse_text_based_tool_calls(content) if calls else []
    lines: list[str] = []
    for call in calls:
        function = call.get("function") or {}
        name = function.get("name", "")
        arguments = function.get("arguments", "")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        try:
            stored = json.loads(arguments)
        except _UNDECODABLE_JSON:
            lines.append(f"[Tool Call] {name}({arguments})")
            continue
        digest = _id_digest(call.get("id"))
        # A digest that two calls of the text share tells neither of them.
        text_calls = [other for other in written if digest and other["id"].endswith(digest)]
        if len(text_calls) == 1:
            stubs = _argument_stubs(text_calls[0]["arguments"], stored)
            if stubs:
                content = _stub_text_call(content, text_calls[0], stubs)
            continue
        if any(
            other["name"] == name and _same_json(other["arguments"], stored) for other in written
        ):
            continue
        if isinstance(stored, dict):
            try:
                rendering = render_tool_call(name, stored)
            except RecursionError:
                # Nesting the decoder accepted can still be too deep for
                # ``repr`` (Linux's 8 MiB main-thread stack lets json.loads
                # finish): no rendering of it can be in the text.
                lines.append(f"[Tool Call] {name}({arguments})")
                continue
            if rendering in content:
                continue
            if digest is not None and _replayed_call_digest(content, name) == digest:
                content = rendering  # Codex's replay of the call, from before a compaction
                continue
        lines.append(f"[Tool Call] {name}({arguments})")
    return "\n".join(part for part in (content, *lines) if part)


def _dialogue_blocks(messages: list[Any]) -> list[str]:
    """Render chat messages as the ``[User]/[Assistant]/[Tool Result]`` transcript, in blocks.

    The CLI transports are stateless across invocations, so a multi-turn
    conversation is flattened into text.  Tool-result messages
    (``role == "tool"``) are rendered as ``[Tool Result]: …`` and an
    assistant turn's calls as ``[Tool Call]`` lines (see
    :func:`_assistant_turn_text`); the messages are separated by a blank
    line.

    The transcript is the blocks joined with nothing between them.  A
    block starts at every assistant message and carries the separator
    in front of it, so a turn of the agent loop (the model's answer and
    the results of its tool calls, however many) appends exactly one
    block and leaves the earlier ones as they were.  That is what a
    prompt cache keyed on content blocks needs (Anthropic's reads back
    at most twenty blocks from a breakpoint): one text block that grows
    with every turn never matches what the turn before wrote.

    Only the last block ends in whitespace: what an earlier one ended
    with opens the block after it.  The Anthropic API reads the last
    text block of a prompt without its trailing whitespace (measured
    2026-11-26), so the cache entry a turn writes is found by the next
    turn only if the block is sent that way once another follows it; a
    tool result that ends in a space (Sorcar's step footer does) or a
    task that ends in a newline otherwise costs every turn a write of
    the whole transcript.

    Args:
        messages: The conversation in chat format
            (:func:`responses_items_to_chat_messages` output).

    Returns:
        The transcript's blocks, none of them empty.
    """
    blocks: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = flatten_content_to_text(msg.get("content", ""))
        if role == "user":
            part = f"[User]: {content}"
        elif role == "assistant":
            part = "[Assistant]: " + _assistant_turn_text(msg, content)
        elif role == "tool":
            part = f"[Tool Result]: {content}"
        else:
            continue
        if not blocks:
            blocks.append(part)
        elif role == "assistant":
            ended = blocks[-1].rstrip()
            trailing = blocks[-1][len(ended) :]
            blocks[-1] = ended
            blocks.append(trailing + "\n\n" + part)
        else:
            blocks[-1] += "\n\n" + part
    return blocks


def _embedded_attachment(block: dict[str, Any]) -> Attachment | None:
    """Decode the file a content block embeds.

    An API adapter keeps an attachment in the content of its message:
    Anthropic as an ``image`` / ``document`` block with a base64 source,
    the OpenAI transports as an ``image_url`` / ``file`` part holding a
    base64 ``data:`` URL.

    Args:
        block: One content block of a message in chat format.

    Returns:
        The file, or ``None`` when *block* embeds none that can be decoded
        (text, a remote URL, an audio part, a block of another shape).
    """
    block_type = block.get("type")
    parsed: tuple[Any, Any] | None = None
    if block_type in ("image", "document"):
        source = block.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            parsed = source.get("media_type"), source.get("data")
    elif block_type in ("image_url", "file"):
        part = block.get(block_type)
        if isinstance(part, dict):
            url = part.get("url" if block_type == "image_url" else "file_data")
            if isinstance(url, str):
                parsed = split_data_url(url)
    if parsed is None or not all(isinstance(field, str) and field for field in parsed):
        return None
    try:
        return Attachment(base64.b64decode(parsed[1]), parsed[0])
    except ValueError:
        return None


def _shown_label(
    attachment: Attachment, shown: dict[str, Attachment], shown_types: tuple[str, ...]
) -> str | None:
    """Record *attachment* in *shown* under its label when the CLI takes its type.

    Args:
        attachment: A file of the conversation.
        shown: The attachments to hand over so far, by label.
        shown_types: The MIME types the CLI takes (see :func:`_name_attachments`).

    Returns:
        The label (``[Image #1]``, the name both CLIs give an image), or
        ``None`` for a type the CLI does not take.
    """
    mime = attachment.mime_type
    if not any(mime == t or (t.endswith("/") and mime.startswith(t)) for t in shown_types):
        return None
    kind = "Image" if mime.startswith("image/") else "Document"
    label = f"[{kind} #{len(shown) + 1}]"
    shown[label] = attachment
    return label


def _label_embedded(
    content: Any, shown: dict[str, Attachment], shown_types: tuple[str, ...]
) -> Any:
    """Return *content* with each embedded file the CLI takes replaced by its label.

    A conversation handed over from an API model holds its files as content
    blocks (:func:`_embedded_attachment`), those a tool returned to Claude
    inside the ``tool_result`` block.  A block whose file the CLI does not
    take, or that cannot be decoded, stays: the flattened text declares it
    omitted.  The blocks of *content* are not changed.

    Args:
        content: A message's content, or that of a ``tool_result`` block.
        shown: The attachments to hand over so far, by label; added to.
        shown_types: The MIME types the CLI takes (see :func:`_name_attachments`).
    """
    if not isinstance(content, list):
        return content
    labelled: list[Any] = []
    for block in content:
        if not isinstance(block, dict):
            labelled.append(block)
        elif block.get("type") == "tool_result":
            nested = _label_embedded(block.get("content"), shown, shown_types)
            labelled.append({**block, "content": nested})
        else:
            attachment = _embedded_attachment(block)
            label = _shown_label(attachment, shown, shown_types) if attachment else None
            labelled.append({"type": "text", "text": label} if label else block)
    return labelled


def _name_attachments(
    messages: list[Any], shown_types: tuple[str, ...]
) -> tuple[list[Any], dict[str, Attachment]]:
    """Name each message's attachments in the text of that message.

    A CLI prompt is text.  An attachment whose type the CLI takes is handed
    over beside the prompt and stands in the text as its label (``[Image
    #1]``, the name both CLIs give an image); any other is declared not
    shown, so a model told that files are attached knows which it received.
    A file another provider's adapter embedded in the content is named in
    the place of its block (:func:`_label_embedded`).

    Args:
        messages: The conversation in chat format
            (:func:`responses_items_to_chat_messages` output).
        shown_types: The MIME types the CLI takes: a full type, or a name
            ending in ``/`` for every subtype of it.

    Returns:
        The messages, one with attachments replaced by a copy whose text
        holds their labels, and the attachments to hand over by label,
        in label order.
    """
    shown: dict[str, Attachment] = {}
    named: list[Any] = []
    for message in messages:
        if isinstance(message.get("content"), list):
            content = _label_embedded(message["content"], shown, shown_types)
            message = {**message, "content": content}
        attachments = message.get("attachments")
        if not attachments:
            named.append(message)
            continue
        lines = [flatten_content_to_text(message.get("content"))]
        hidden: list[str] = []
        for attachment in attachments:
            label = _shown_label(attachment, shown, shown_types)
            if label is not None:
                lines.append(label)
            else:
                hidden.append(f"{attachment.mime_type} ({len(attachment.data)} bytes)")
        if hidden:
            lines.append(
                f"[{len(hidden)} attachment(s) of this message could not be shown "
                f"to this model: {', '.join(hidden)}]"
            )
        named.append({**message, "content": "\n".join(filter(None, lines))})
    return named, shown


def merge_system_texts(configured: str | None, messages: list[dict[str, Any]]) -> str | None:
    """Merge a configured system instruction with conversation system messages.

    Providers whose request carries the system prompt out-of-band (the
    Anthropic ``system`` parameter, Gemini's ``system_instruction`` config
    field) cannot send OpenAI-style ``role="system"`` messages — which
    enter the conversation when it is handed off from an OpenAI-schema
    model, e.g. via the Sorcar ``set_model`` tool — so their text is
    hoisted here instead.  The configured instruction comes first,
    conversation system messages follow in order, duplicates of an
    already-collected text are skipped (compared with any
    :data:`SYSTEM_CACHE_BREAK` marker removed, since a conversation
    handed off from another adapter holds the stripped copy of the
    configured instruction), and content-part lists contribute only
    their ``text`` parts.

    Args:
        configured: The ``model_config["system_instruction"]`` value, if any.
        messages: The conversation messages to scan for ``role="system"``.

    Returns:
        The merged instruction joined with blank lines, or ``None`` when
        neither source contributed any text.
    """
    system_texts: list[str] = [configured] if configured else []
    seen = {strip_system_cache_break(text) for text in system_texts}
    for msg in messages:
        if msg.get("role") != "system":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            content = text_of_parts(content)
        if not isinstance(content, str) or not content.strip():
            continue
        stripped = strip_system_cache_break(content)
        if stripped not in seen:
            seen.add(stripped)
            system_texts.append(content)
    return "\n\n".join(system_texts) if system_texts else None


# Boundary, inside a system instruction, between a part that is
# byte-identical across runs (framework prompt, tool guidance, repository
# conventions) and what follows it.  The text after the last marker is the
# per-run tail (work directory, task settings, deadlines); a marker before
# that one separates two shared parts that change at different rates (the
# framework's prompt, the same for every user of an account, and the
# user's standing instructions).  The Anthropic adapter sends the parts as
# separate ``system`` blocks with an explicit prompt-cache breakpoint on
# each shared one, so every task and sub-agent sharing a prefix reads it
# from the cache instead of paying a full cache write on its first call,
# and the Responses adapter does the same in a leading message; the Claude
# Code adapter makes the shared parts the CLI's system prompt, which the
# CLI caches, and opens the conversation with the tail; every other
# adapter strips the markers.  Callers put a marker on its own line:
# ``prefix + "\n" + SYSTEM_CACHE_BREAK + "\n" + tail``.
SYSTEM_CACHE_BREAK = "<!-- kiss:system-cache-break -->"


def split_system_cache_break(text: str, max_shared: int = 2) -> tuple[list[str], str]:
    """Split a system instruction into its cacheable shared parts and its per-run tail.

    The text in front of each :data:`SYSTEM_CACHE_BREAK` is a part every
    run with the same prefix shares, and the text after the last marker
    is the run's own.  The parts and the tail, concatenated, are the
    instruction without its markers, byte for byte:

    * a blank part is joined to the text that follows it (white space
      alone can carry no cache breakpoint, and dropping it would join
      the words around it);
    * of more than *max_shared* parts, those after the first
      ``max_shared - 1`` are joined into the last one;
    * with *max_shared* 1, or with the ``order`` cache lever off, only
      the first marker separates, as it did before that lever put a
      second one into the prompt: the one shared part is the text in
      front of it, or none when that text is blank.

    Args:
        text: The system instruction, with or without markers.
        max_shared: The most shared parts to return, at least 1.

    Returns:
        ``(shared, tail)``: the non-blank shared parts in order and the
        text after them.  An instruction without a marker is one shared
        part with no tail; a blank one has no shared part.
    """
    from kiss.core.config import DEFAULT_CONFIG

    if SYSTEM_CACHE_BREAK not in text:
        return ([text], "") if text.strip() else ([], text)
    *parts, tail = text.split(SYSTEM_CACHE_BREAK)
    if max_shared == 1 or not DEFAULT_CONFIG.cache_prompt_order:
        parts, tail = parts[:1], "".join(parts[1:]) + tail
    shared: list[str] = []
    blank = ""
    for part in parts:
        if (blank + part).strip():
            shared.append(blank + part)
            blank = ""
        else:
            blank += part
    if len(shared) > max_shared:
        shared = [*shared[: max_shared - 1], "".join(shared[max_shared - 1 :])]
    return shared, blank + tail


def strip_system_cache_break(text: str) -> str:
    """Return *text* with every :data:`SYSTEM_CACHE_BREAK` marker removed.

    Args:
        text: The system instruction, with or without markers.

    Returns:
        The instruction as a single provider-neutral string.
    """
    return text.replace(SYSTEM_CACHE_BREAK, "")


# The text of the follow-up user message that carries attachments a tool
# returned, so the model knows where the bytes came from.
TOOL_RESULT_ATTACHMENT_NOTE = "[attachments from previous tool result(s)]"

# model_config keys the framework itself consumes: they configure this
# framework's behaviour (routing, watchdogs, caching policy, the system
# prompt) and are never request parameters of any provider, so every
# adapter strips them before shaping a request.
FRAMEWORK_ONLY_CONFIG_KEYS = frozenset(
    {
        "system_instruction",
        "use_responses_api",
        "stream_stall_timeout",
        "enable_cache",
        # Whether a turn streams follows from whether a token callback is
        # attached, so every adapter sets this itself.
        "stream",
        # Working directory for CLI-backed agent models (cc/*, codex/*):
        # their subprocess runs with this cwd so native tools act on the
        # task's work tree, not the daemon's.  API adapters ignore it.
        "work_dir",
        # ``True``: the model reads exactly what the agent and its tools
        # say, without the framework's own additions (see ``plain_io``).
        "plain_io",
        # The reasoning effort a run's turns are made at ("low", ...) unless
        # a retry or the routine-turn effort names another: the agent sends
        # it as ``reasoning_effort`` to a model that accepts one
        # (``KISSAgent._turn_effort``).
        "run_effort",
        # ``"fast"``: ask the provider for its faster serving of the same
        # model, at the provider's higher price for it: the Anthropic API's
        # fast mode (``AnthropicModel._create_message_at_run_speed``) and
        # OpenRouter's fast service tier
        # (``OpenAICompatibleModel._config_request_params``).  A model or
        # an endpoint without one is served as without the key.
        "run_speed",
    }
)


def plain_io(model_config: dict[str, Any] | None) -> bool:
    """Return whether *model_config* asks for plain model I/O (``{"plain_io": True}``).

    Under plain I/O the framework adds nothing of its own to what the
    model reads: :class:`~kiss.core.kiss_agent.KISSAgent` appends no
    usage line (``Steps: ..., Context: ..., Budget: ...``) to tool
    results and user messages, and Sorcar sends the caller's system
    prompt (a SEA's ``system_prompt`` return) as it is, without the
    trailers it otherwise appends: the ``# Restricted tool profile`` and
    ``# Web tools are off`` notes and the editor-file line
    (:class:`~kiss.agents.sorcar.sorcar_agent.SorcarAgent`), the
    ``# MOST IMPORTANT INSTRUCTIONS`` block with the work dir and PID,
    the ``# Task Settings`` section and the user's ``AGENTS.md``
    (:class:`~kiss.agents.sorcar.relentless_agent.RelentlessAgent`).
    The memory protocol stays when the run registers the memory tools
    (a SEA turns them off with ``use_memory: false``), and so does the
    way an adapter offers the run's tools: a native tool schema in the
    request, or the ``## Available Tools`` text catalog the CLI-backed
    models (``cc/*``, ``codex/*``) append to the system instruction.
    The printer events and the trajectory keep the usage.  What a run
    that must read
    the same in every mode (a chat tab, a headless evaluation, a training
    episode) sets, so the SEA controls the exact prompt; a SEA sets it
    through its ``model_config`` setting.  A plain-I/O run that keeps the
    default base prompt gets no note reconciling that prompt's rules with
    a restricted toolset: such a run supplies its own prompt.

    Args:
        model_config: The run's model configuration, or ``None``.
    """
    return bool(model_config and model_config.get("plain_io"))


def framework_flags_over(
    model_config: dict[str, Any] | None,
    base: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return the model configuration a run gets from *model_config* on top of *base*.

    A model configuration a run is given (a SEA's ``model_config``
    setting, a client-sent one) replaces the one that would apply
    otherwise, *base* (the settings panel's custom endpoint), so a SEA
    can route its run to an endpoint of its own.  One that names no
    provider setting, only framework flags (``plain_io``:
    :data:`FRAMEWORK_ONLY_CONFIG_KEYS`), has no endpoint to route to:
    its flags are added to *base*, so the custom endpoint stays.

    Args:
        model_config: The configuration the run was given, or ``None``.
        base: The configuration that applies otherwise, or ``None``.
    """
    if base and model_config and set(model_config) <= FRAMEWORK_ONLY_CONFIG_KEYS:
        return {**base, **model_config}
    return model_config


def accepted_request_params(method: Any) -> frozenset[str]:
    """Return the keyword parameter names an SDK request method declares.

    The provider SDKs are generated from the vendors' OpenAPI specs and
    declare every request parameter explicitly with **no** ``**kwargs``,
    so their signatures are the authoritative list of what a request may
    carry — and stay correct across SDK upgrades, unlike a hand-written
    table.

    Args:
        method: The unbound request function of an SDK resource class
            (e.g. ``openai.resources.responses.Responses.create``), so the
            answer does not depend on a client having been built yet.

    Returns:
        The declared parameter names, without ``self``.
    """
    return frozenset(inspect.signature(method).parameters) - {"self"}


def environ_without(names: Collection[str]) -> dict[str, str]:
    """Return the environment of a child of the calling run, without the variables in *names*.

    The daemon's as a child gets it
    (:func:`~kiss.core.processes.child_environ`), with the API keys the
    calling run has of its own (a project's, ``config.run_overlay_env``)
    in place of the daemon's.

    Args:
        names: The variable names to leave out.

    Returns:
        The environment copy, for a CLI child or a command.
    """
    from kiss.core.config import run_overlay_env

    env = child_environ() | run_overlay_env()
    return {name: value for name, value in env.items() if name not in names}


REASONING_PASSBACK_FAMILIES = frozenset({"deepseek"})
"""Model families whose API requires every earlier turn's reasoning back when tools are present."""


class _HelperLedger:
    """What a model's helpers spent on the agent's behalf in one conversation.

    A helper call credits the ledger of the conversation it was started
    in (:meth:`Model.tool_result_text_and_attachments` binds it), so a
    call that ends after its run (a forced Stop abandoned it) lands
    neither on the spend nor among the calls of the next run, which
    reuses the model.  Once its run has billed for the last time
    (:meth:`Model.end_helper_usage`) no run reads the ledger again,
    and a call that ends later is charged where that run said
    (:attr:`late`).
    """

    def __init__(self) -> None:
        # Cumulative (USD, tokens, credited call keys); see Model.helper_usage.
        self.spent: tuple[float, int, frozenset[str]] = (0.0, 0, frozenset())
        # Every credited helper call as (key, model, USD, tokens), for the
        # agent's split of its spend by model; see Model.helper_calls.
        self.calls: tuple[tuple[str, str, float, int], ...] = ()
        # Where a call that ends after the run's last billing is charged;
        # None while the run still bills what is credited here.
        self.late: Callable[[float, int, str, str], None] | None = None
        # Held to credit a call and to end the ledger: a call is on the
        # record its run bills last or is charged late, never both.
        self.lock = threading.RLock()  # reentrant: locked_call needs its owner check

    def credit(
        self, cost: float, tokens: int, key: str, model: str,
    ) -> Callable[[float, int, str, str], None] | None:
        """Add call *key* to the record once; called with :attr:`lock` held.

        The spend in ONE store, then the listing under *model* in one
        more (once per key: a stop between the two loses the listing,
        never adds an unbilled one, and a repeated credit lists it).

        Returns:
            Where the call is to be charged instead (:attr:`late`), for
            a call the record does not hold when its run has billed for
            the last time; ``None`` otherwise.
        """
        spent, used, keys = self.spent
        if key not in keys:
            if self.late is not None:
                return self.late
            self.spent = (spent + cost, used + tokens, keys | {key})
        if model and all(call[0] != key for call in self.calls):
            self.calls = (*self.calls, (key, model, cost, tokens))
        return None


class Model(ABC):
    """Abstract base class for LLM provider implementations."""

    #: The catalog entry the :func:`~kiss.core.models.model_info.model`
    #: factory built this model with; ``None`` on a model built directly.
    #: The model is billed and sized by it for as long as it lives,
    #: whatever becomes of its registration (see
    #: :func:`~kiss.core.models.model_info._name_and_info`).
    info: "ModelInfo | None" = None

    #: The AWS region :attr:`info` was priced for (``None`` on a model
    #: built directly): an in-region Bedrock id costs more in AWS
    #: GovCloud, and its adapter reprices the entry when it builds its
    #: client for another region (see
    #: :func:`~kiss.core.models.model_info.bedrock_rebill_for_region`).
    info_aws_region: str | None = None

    #: Whether :meth:`native_tools_exposed` serves the tools to the model
    #: (Codex, over MCP).  The agent builds the native tool set and its
    #: executor only for a model that does.
    serves_tools_natively = False

    #: Whether each request is sent once.  The Anthropic and OpenAI SDKs send
    #: a request that failed a second time without saying so, as a caller's
    #: ``retry_options`` have the Gemini adapter do, so an error says what
    #: became of the last attempt only.  The agent sets this after a failed
    #: connect, and on the fallback it switches to after repeated ones, until
    #: a step succeeds (:meth:`~kiss.core.kiss_agent.KISSAgent._run_agentic_loop`):
    #: a request that then cannot connect has not reached the provider on an
    #: earlier attempt either, and one whose response is lost reached it once
    #: at most.
    send_once = False

    #: What :attr:`access` holds.
    _access: tuple[str, dict[str, Any] | None] | None = None

    #: What :attr:`built_for` holds.
    _built_for: Any = None

    @property
    def access(self) -> tuple[str, dict[str, Any] | None] | None:
        """The name and the configuration the factory was asked for.

        ``None`` for an adapter built without the factory
        (:func:`~kiss.core.models.model_info.model`).  The factory sets
        it as soon as the model is built, as the caller it read the
        model's key for; :attr:`built_for` is noted with it.
        """
        return self._access

    @access.setter
    def access(self, asked: tuple[str, dict[str, Any] | None]) -> None:
        self._access = asked
        private = singularity.module("multiuser.model_access")
        if private is not None:
            self._built_for = private.built_for(*asked, getattr(self, "api_key", None))

    @property
    def built_for(self) -> Any:
        """Whom the factory built this model for, and whose credentials its requests carry.

        A ``multiuser.model_access.BuiltFor`` on a machine with guests;
        ``None`` on a machine of one user and for an adapter built
        without the factory.  A model keeps the key it was built with,
        and on a machine with guests that key may be the owner's, lent
        to a guest.  So it is noted where the key is taken (when the
        model is built; for an adapter that holds no key, again for
        each client it readies, :meth:`_reuse_client`), and both
        questions asked of the model later go by the note and not by
        what the guest holds by then: whether its next request may
        leave (:meth:`_require_access`), and whose account a provider
        answered a failed one for
        (:func:`kiss.core.user_context.model_error`).
        """
        return self._built_for

    @contextlib.contextmanager
    def native_tools_exposed(
        self,
        tools_schema: list[dict[str, Any]],
        execute: Callable[[dict[str, Any]], tuple[str, str]],
    ) -> Iterator[None]:
        """Make the KISS tools natively callable by the model within the block.

        The default does nothing: most models receive the tools in the
        request itself.  A model whose backend is an agent that accepts
        external tool servers (Codex, via MCP) overrides this to serve
        *tools_schema* through *execute* for the duration of the block;
        :class:`~kiss.core.kiss_agent.KISSAgent` wraps every
        ``generate_and_process_with_tools`` step in it.

        Args:
            tools_schema: The tools in OpenAI function-calling layout
                (``_build_openai_tools_schema``).
            execute: Called with ``{"name": ..., "arguments": {...}}``
                for each tool call; returns ``(name, result_text)``.
        """
        yield

    def __init__(
        self,
        model_name: str,
        model_config: dict[str, Any] | None = None,
        token_callback: TokenCallback | None = None,
        thinking_callback: ThinkingCallback | None = None,
    ):
        """Initialize a Model instance.

        Args:
            model_name: The name/identifier of the model.
            model_config: Optional dictionary of model configuration parameters.
            token_callback: Optional callback invoked with each streamed text token.
            thinking_callback: Optional callback invoked with ``True`` when a
                thinking block starts and ``False`` when it ends.  Used by
                printers to switch between thinking and text display modes.
        """
        self.model_name = model_name
        self.model_config = model_config or {}
        self.token_callback = token_callback
        self.thinking_callback = thinking_callback
        self.usage_info_for_messages: str = ""
        self.conversation: list[Any] = []
        # The server-side context edits the last response reports (Anthropic's
        # ``context_management.applied_edits``); empty for the other providers.
        self.last_context_edits: list[dict[str, Any]] = []
        self.client: Any = None
        # The inputs ``client`` was built from; see _reuse_client.
        self._client_inputs: tuple[Any, ...] | None = None
        # A complete response the adapter refused to use (truncated,
        # incomplete, refused), whose usage the provider reported; see
        # take_partial_usage_response.
        self._rejected_response: Any = None
        # What the model's helpers (the vision bridge's calls, see
        # tool_result_text_and_attachments) spent on the agent's behalf in
        # this conversation; see helper_usage and helper_calls.
        self._helper_ledger = _HelperLedger()
        # Called before a helper makes a paid call on the agent's behalf:
        # KISSAgent installs its limit check here (and hand_off_conversation
        # carries it to a replacement model) so a batch of descriptions
        # stops at the budget cap instead of paying for every attachment.
        self.limit_check: Callable[[], None] | None = None
        # Seconds of event-level silence tolerated before a streamed
        # request is aborted with a retryable TimeoutError.  Read here
        # once for every streaming transport (the key is in
        # FRAMEWORK_ONLY_CONFIG_KEYS, so no adapter forwards it).
        self._stream_stall_timeout = float(
            self.model_config.get("stream_stall_timeout", DEFAULT_STREAM_STALL_TIMEOUT)
        )
        # Whether a thinking block is currently open, so an aborted
        # stream can close it (see _close_thinking_if_open).
        self._thinking_open = False
        # model_config keys already reported as unsupported, so a long run
        # is told once rather than on every step.
        self._reported_unsupported_config_keys: set[str] = set()

    def _reuse_client(self, inputs: tuple[Any, ...], build: Callable[[], Any]) -> None:
        """Keep the SDK client unless the inputs it was built from changed.

        Every SDK client owns an httpx connection pool, and ``KISSAgent``
        reuses the adapter and calls ``initialize()`` per run, so the
        client is built once per set of *inputs* and reused: rebuilding
        it every time would abandon a pool (and its TLS handshakes) to
        the garbage collector.  When *inputs* changed (a new key, endpoint
        or header between turns) the client is rebuilt with *build* and
        the replaced one closed so its pool is released at once.

        Whether the caller may still make this model's calls is asked
        here first (:meth:`_require_access`), so no client is built for
        a caller who may not.  An adapter that holds no key has read
        its credential again for *inputs*, so :attr:`built_for` is taken
        again from them before that (:meth:`_note_reading`).

        Args:
            inputs: Everything *build* reads (API key, endpoint, headers…).
            build: The zero-argument SDK client constructor.

        Raises:
            KISSError: The caller may no longer make this model's calls.
        """
        self._note_reading(inputs)
        self._require_access()
        if self.client is not None and inputs == self._client_inputs:
            return
        replaced = self.client
        self.client = build()
        self._client_inputs = inputs
        if replaced is not None:
            replaced.close()

    def _note_reading(self, read: tuple[Any, ...]) -> None:
        """Take :attr:`built_for` again from what the adapter read to ready a client.

        An adapter that holds no key reads its credential again for
        each client it readies, so its note is of what it last read
        (``multiuser.model_access.read_again``).  A client that signs
        as the other party is closed with the note it was of: what the
        model is asked by is the note of the client it holds.

        Args:
            read: Everything the client is built from.  An adapter of
                Amazon Bedrock that holds no key ends it with the AWS
                settings it read (access key, secret key, session
                token, region): the note goes by the pair in them.
        """
        if self._built_for is None:
            return
        private = singularity.module("multiuser.model_access")
        built = private.read_again(self._built_for, read)
        if built != self._built_for and self.client is not None:
            self.client.close()
            self.client = None
        self._built_for = built

    def _access_refusal(self) -> str:
        """Return why this model may not send its next request, ``""`` when it may.

        On a machine with guests, for a model the factory built
        (:attr:`built_for`): whether whoever is current is the user it
        was built for, and whether the owner still shares what of the
        owner's it sends (``multiuser.model_access.lent_refusal``).
        """
        if self._built_for is None or self._access is None:
            return ""
        private = singularity.module("multiuser.model_access")
        refusal: str = private.lent_refusal(self._built_for, *self._access)
        return refusal

    def _require_access(self) -> None:
        """Raise unless this model may send its next request (:meth:`_access_refusal`).

        Every adapter calls it before a request leaves the machine: a
        turn of the conversation (and each attempt of one that the
        adapter makes itself), an embedding, a decision.  A ping that
        keeps a prompt cache warm asks :meth:`_access_refusal` and is
        dropped instead.  A share that the owner withdraws thereby ends
        a model that was built on it at its next request, in a running
        task too.

        Raises:
            KISSError: The refusal, in the daemon's own words.
        """
        refusal = self._access_refusal()
        if refusal:
            raise KISSError(refusal)

    def system_instruction_text(self) -> str | None:
        """Return ``model_config["system_instruction"]`` as provider-neutral text.

        Strips every :data:`SYSTEM_CACHE_BREAK` marker; only the
        Anthropic adapter, which turns the marker into a prompt-cache
        breakpoint, and the Claude Code adapter, which splits the
        instruction at it, read the raw value.

        Returns:
            The system instruction, or ``None`` when none is configured.
        """
        system_instruction = self.model_config.get("system_instruction")
        if not system_instruction:
            return None
        return strip_system_cache_break(system_instruction)

    def _keep_supported_request_params(
        self,
        params: dict[str, Any],
        supported: Collection[str],
        provider: str,
    ) -> dict[str, Any]:
        """Return the ``model_config`` params *provider* accepts, reporting the rest.

        The one policy every adapter applies to the public
        :attr:`model_config` dict: keys the framework consumes are popped
        by the adapter, portable keys are translated to the provider's own
        spelling, and whatever is left is forwarded *iff* the provider
        declares it.  A key the provider does not declare is dropped with
        a warning naming both — never forwarded into a keyword-only SDK
        call (a ``TypeError`` that is neither retryable nor actionable),
        and never discarded in silence.

        The warning is emitted once per key per model instance.

        Args:
            params: The candidate request parameters, already translated.
            supported: The parameter names the provider accepts, taken
                from the SDK itself (see :func:`accepted_request_params`).
            provider: Human-readable transport name used in the warning.

        Returns:
            The subset of *params* the provider accepts.
        """
        kept = {key: value for key, value in params.items() if key in supported}
        dropped = sorted(
            key
            for key in params
            if key not in kept and key not in self._reported_unsupported_config_keys
        )
        if dropped:
            self._reported_unsupported_config_keys.update(dropped)
            logger.warning(
                "%s does not support model_config key(s) %s; ignoring them.",
                provider,
                ", ".join(dropped),
            )
        return kept

    def _invoke_token_callback(self, token: str) -> None:
        """Invoke the token callback synchronously."""
        if self.token_callback is not None:
            self.token_callback(token)

    def _invoke_thinking_callback(self, is_start: bool) -> None:
        """Invoke the thinking callback synchronously.

        Args:
            is_start: ``True`` when a thinking block starts, ``False`` when it ends.
        """
        self._thinking_open = is_start
        if self.thinking_callback is not None:
            self.thinking_callback(is_start)

    def _close_thinking_if_open(self) -> None:
        """Close an open thinking block, if there is one.

        A stream that is aborted mid-thinking — a user stop, or a stall —
        never reaches the loop's own closing callback, and the printer
        would then render everything afterwards as "thinking" forever.
        Safe to call at any time: it is a no-op when no block is open.
        """
        if self._thinking_open:
            self._invoke_thinking_callback(False)

    def _open_thinking_if_closed(self) -> None:
        """Open a thinking block unless one is already open.

        The streaming loops call this on every reasoning delta, so a
        run of deltas produces exactly one ``thinking_callback(True)``.
        """
        if not self._thinking_open:
            self._invoke_thinking_callback(True)

    @contextlib.contextmanager
    def _watched_events(self, stream: Any, name: str) -> Iterator[Iterator[Any]]:
        """Iterate *stream* under the stop/stall watchdog for one turn.

        Yields the :func:`~kiss.core.models.stream_abort.stop_aware_events`
        generator over *stream* (stall tolerance ``stream_stall_timeout``),
        and however the block ends — normally, by a stop, a stall, a
        transport error or a token callback that raised — closes that
        generator and then any open thinking bracket.

        Closing the generator explicitly is what makes the watchdog safe:
        an abandoned generator runs its cleanup only when the traceback
        holding its frame is released, and until then its daemon thread
        stays armed over a connection that never returns to the pool.

        The bracket is closed here, not after the loop, because the
        ``finally`` is the one exit every outcome shares: a stop, a stall
        and every transport failure all leave the ``with`` body through
        it, and ``KISSAgent`` retries transport failures in the SAME run
        without resetting the printer — which would otherwise render the
        retry's answer as reasoning.  A no-op when the turn ended outside
        a reasoning block.

        Args:
            stream: The SDK stream object to iterate and, if needed, abort.
            name: Watchdog thread name, for readable stack dumps.

        Yields:
            The events of *stream*.
        """
        events = stop_aware_events(stream, stall_timeout=self._stream_stall_timeout, name=name)
        try:
            yield events
        finally:
            # Nested so the bracket closes even when closing the generator
            # itself raises (a Stop delivered during teardown).
            try:
                events.close()
            finally:
                self._close_thinking_if_open()

    def reset_conversation(self) -> None:
        """Reset conversation state for reuse across sub-sessions.

        Clears the conversation history, the usage info and the thinking
        bracket, while keeping the HTTP client and model configuration
        intact.

        The bracket has to go with them: ``KISSAgent._reset`` reuses the
        same adapter instance across runs and binds a *new* printer to
        it, so a block left open by a stream that was aborted
        mid-thinking would make the next task's first thought skip its
        opening ``thinking_callback(True)`` — rendering reasoning as
        ordinary assistant text — or emit a spurious closing ``False``
        into a printer that never opened one.
        """
        self.conversation = []
        self.usage_info_for_messages = ""
        self._thinking_open = False
        # A new ledger: neither the helper spend of the previous run nor
        # its helper calls are the next run's (the agent's mark starts at
        # the new record), a call that run left unfinished included.
        self._helper_ledger = _HelperLedger()

    def rebind_callbacks(
        self,
        token_callback: TokenCallback | None,
        thinking_callback: ThinkingCallback | None,
    ) -> None:
        """Point this model's streaming callbacks at a new printer.

        The hook ``KISSAgent._reset`` calls when it reuses an existing
        adapter instance for a new run.  Only the two attributes are
        rebound; a transport that delegates a turn to a cached sub-model
        (``OpenAICompatibleModel``'s Responses delegate) copies them to
        that delegate at the start of every delegated turn, so the
        delegate never streams into the *previous* run's printer.

        Args:
            token_callback: The new printer's token callback, or ``None``.
            thinking_callback: The new printer's thinking callback, or
                ``None``.
        """
        self.token_callback = token_callback
        self.thinking_callback = thinking_callback

    def _replace_last_assistant_with_tool_calls(
        self, content: str, function_calls: list[dict[str, Any]]
    ) -> None:
        """Replace the last assistant message with one that includes tool calls.

        Used by the text-based tool calling of
        :meth:`generate_and_process_with_tools` (the CLI-backed models),
        where ``generate()`` already appended a plain assistant message and it
        needs to be upgraded to include parsed tool call metadata.

        Args:
            content: The full text content of the assistant message.
            function_calls: Parsed tool calls, each with ``id``, ``name``,
                and ``arguments`` (dict).
        """
        self.conversation[-1] = {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                _chat_tool_call_entry(fc["id"], fc["name"], json.dumps(fc["arguments"]))
                for fc in function_calls
            ],
        }

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(name={self.model_name})"

    __repr__ = __str__

    @abstractmethod
    def initialize(self, prompt: str, attachments: list[Attachment] | None = None) -> None:
        """Initializes the conversation with an initial user prompt.

        Args:
            prompt: The initial user prompt to start the conversation.
            attachments: Optional list of file attachments (images, PDFs, audio,
                video) to include. Provider support varies — unsupported types
                are skipped with a warning.
        """
        pass  # pragma: no cover

    def generate(self) -> tuple[str, Any]:
        """Generates content from the current conversation without tools.

        The default is a tool-less :meth:`generate_and_process_with_tools`
        turn; adapters whose tool-less request differs override it.

        Returns:
            tuple[str, Any]: A tuple of (generated_text, raw_response).
        """
        _, content, response = self.generate_and_process_with_tools({})
        return content, response

    @abstractmethod
    def generate_and_process_with_tools(
        self,
        function_map: dict[str, Callable[..., Any]],
        tools_schema: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], str, Any]:
        """Generates content with tools, processes the response, and adds it to conversation.

        Args:
            function_map: Dictionary mapping function names to callable functions.
            tools_schema: Optional pre-built tool schema list. When provided,
                skips schema rebuilding from function_map (performance optimization).

        Returns:
            tuple[list[dict[str, Any]], str, Any]: A tuple of
                (function_calls, response_text, raw_response).
        """
        pass  # pragma: no cover

    def keep_prompt_cache_warm(
        self,
        function_map: dict[str, Callable[..., Any]],
        tools_schema: list[dict[str, Any]] | None = None,
    ) -> Any | None:
        """Touch the provider's prompt cache so it survives a long tool call.

        Called from a background thread while a tool call that may outlive
        the cache TTL is running (see
        :mod:`kiss.core.prompt_cache_keepalive`).  The conversation ends
        with the assistant turn whose tool calls are in flight and must
        not be modified.  Providers whose cache outlives the longest tool
        call, or that have none, return ``None`` (this default).

        Args:
            function_map: The agent's tools, exactly as passed to
                :meth:`generate_and_process_with_tools`.
            tools_schema: The pre-built tool schema list, exactly as passed
                to :meth:`generate_and_process_with_tools`.

        Returns:
            The raw provider response of the ping (a billed request the
            caller accounts for), or ``None`` when no request was sent.

        Raises:
            ~kiss.core.prompt_cache_keepalive.PingFailedError: The reply
                reports a failure of its own.  It is billed all the same,
                so the error carries it, and it kept nothing warm.
            Exception: Any other failure of the ping, which left no reply
                to account for.
        """
        return None

    def _find_tool_call_ids_from_last_assistant(self) -> list[tuple[str, str]]:
        """Find tool call (name, id) pairs from the last assistant message.

        Searches backwards through the conversation for the most recent
        assistant message containing tool calls and extracts their IDs.
        Also recognises trailing OpenAI Responses-API ``function_call``
        items (present when the conversation was handed off from an
        :class:`~kiss.core.models.openai_compatible_model2.OpenAICompatibleModel2`,
        e.g. via the Sorcar ``set_model`` tool), skipping any that already
        received a ``function_call_output``.

        Returns:
            list[tuple[str, str]]: A list of (function_name, tool_call_id) tuples,
                or an empty list if no assistant message with tool calls is found.
        """
        answered: set[str] = set()
        native: list[tuple[str, str]] = []
        for msg in reversed(self.conversation):
            if not isinstance(msg, dict):
                continue
            itype = msg.get("type")
            if itype == "function_call_output":
                answered.add(str(msg.get("call_id", "")))
                continue
            if itype == "function_call":
                call_id = str(msg.get("call_id", ""))
                if call_id not in answered:
                    native.append((str(msg.get("name", "")), call_id))
                continue
            if itype == "reasoning":
                continue
            if native and msg.get("role") is not None:
                break
            if msg.get("role") == "assistant":
                ids = list(iter_assistant_tool_calls(msg))
                if ids:
                    return ids
                break
        return list(reversed(native))

    def keeps_reasoning_turns(self) -> bool:
        """Return whether the provider keeps only the last reasoning turns under the keep-K policy.

        True when the requests ask the provider to retain the model's
        reasoning for the ``Config.reasoning_keep_turns`` most recent turns
        only (Anthropic's ``clear_thinking`` context edit, OpenAI's
        ``reasoning.context: current_turn``).  The agent then starts a new
        turn every ``Config.reasoning_turn_steps`` steps with a short user
        note, since a message holding only tool results continues the turn
        in progress.  The base adapter sends no such request.
        """
        return False

    def compacts_whole_turns(self) -> bool:
        """Return whether a compaction must remove whole old turns rather than stub texts.

        True for the model families that require every earlier turn's
        reasoning to be passed back when tools are present
        (:data:`REASONING_PASSBACK_FAMILIES`: DeepSeek answers 400
        otherwise, whatever route serves it), so that the only compaction
        allowed takes a turn out entire, reasoning, calls and results
        together (:func:`~kiss.core.context_compaction.plan_turn_removal`).
        The other families get old outputs and arguments stubbed in place.
        """
        from kiss.core.models.model_families import family_of

        return family_of(self.model_name) in REASONING_PASSBACK_FAMILIES

    def clears_tool_uses_in_bulk(self) -> bool:
        """Return whether the agent clears this model's old tool calls rarely and in bulk.

        True for a model whose requests read the conversation from a prompt
        cache that an edit of an earlier message makes the provider write
        again (a Claude model on the Anthropic API; with the ``stub`` cache
        lever also one on Bedrock or through OpenRouter, and GPT-5.6 and
        later): the agent then leaves
        the conversation alone until the context passes
        ``Config.context_edit_trigger_tokens`` and stubs every tool call but
        the last ``Config.context_edit_keep_tool_uses`` at once
        (:meth:`KISSAgent._maybe_clear_tool_uses`).  The base adapter is
        compacted by the thresholds of the Compaction settings.
        """
        return False

    def drop_stale_reasoning(self, rejected: bool = False) -> int:
        """Remove the reasoning an edit of earlier messages invalidated; return how many blocks.

        The agent calls this after it stubbed old tool outputs and arguments
        in the conversation or removed whole turns from it, and with
        *rejected* when the provider rejected a request for reasoning that
        some other edit left behind (:meth:`KISSAgent._run_agentic_loop`).
        The base adapter sends back no reasoning of its own that a provider
        checks against the messages before it, but its conversation can hold
        Claude's, which Claude 5.1 and later sign over those messages
        (:meth:`AnthropicModel.drop_stale_reasoning`): the ``thinking``
        blocks of a session handed over from a Claude model, which the
        adapter leaves out of its requests and a hand-off back sends again,
        and the ``reasoning`` items of a Claude model behind a Responses
        endpoint (OpenRouter's ``format`` of them is ``anthropic-claude-v1``),
        which are sent back as they are.  All of them go: one kept after an
        edited message is a 400, whichever adapter made the edit.

        Args:
            rejected: The provider rejected a request for such reasoning.
                It changes nothing here, where all of it goes; an adapter
                that keeps some learns from it
                (:meth:`AnthropicModel.drop_stale_reasoning`).
        """
        dropped = 0
        kept_items: list[Any] = []
        for item in self.conversation:
            # As the planner of the edit, this reads past an item that is no dict.
            msg = item if isinstance(item, dict) else {}
            if msg.get("type") == "reasoning" and str(msg.get("format")).startswith("anthropic"):
                dropped += 1
                continue
            content = msg.get("content")
            if msg.get("role") == "assistant" and isinstance(content, list):
                msg["content"] = [
                    block for block in content
                    if not (isinstance(block, dict)
                            and block.get("type") in ("thinking", "redacted_thinking"))
                ]
                dropped += len(content) - len(msg["content"])
            kept_items.append(item)
        self.conversation[:] = kept_items
        return dropped

    def keeps_newest_reasoning(self) -> bool:
        """Whether :meth:`drop_stale_reasoning` leaves the newest reply's reasoning in place.

        The agent then does not count that reply's reasoning among the
        tokens a clear removes.  ``False`` for the base adapter, whose
        reasoning the agent does not count at all.
        """
        return False

    def supports_images(self) -> bool:
        """Return whether this model can see the images and PDFs a tool returns.

        Decided from the model name by
        :func:`~kiss.core.models.model_families.model_supports_images`;
        a subclass whose transport knows better may override it.

        Returns:
            True when the attachments of a tool result reach the model as
            pictures; False when :mod:`~kiss.core.models.vision_bridge`
            must describe them in words instead.
        """
        from kiss.core.models.model_families import model_supports_images

        return model_supports_images(self.model_name)

    def tool_result_text_and_attachments(
        self, result_dict: dict[str, Any]
    ) -> tuple[str, list[Attachment]]:
        """Split one tool result into provider-safe text and its attachments.

        The steps every adapter needs, in the one order that works:
        JSON-encode a structured result (a regex cannot be run over a dict),
        lift any binary payload out of the sentinel the tool embedded it in,
        replace an image or a PDF by a vision model's description when
        this model cannot see it (:meth:`supports_images`), and append
        the usage line the framework shows the model.

        Args:
            result_dict: One tool's result payload, as passed to
                :meth:`add_function_results_to_conversation_and_return`.

        Returns:
            The text to put in the tool message, and the attachments the
            tool produced, less the images and PDFs described in the text
            because this model cannot see them (an audio clip stays for
            the adapter's own content parts).

        Raises:
            KISSError: A description pushed the agent past its budget
                (:attr:`limit_check`), so no further one is paid for.
        """
        text, attachments = parse_binary_attachments(_tool_result_to_string(result_dict))
        if attachments and not self.supports_images():
            from kiss.core.models.vision_bridge import describable, describe_attachments

            # Only what the bridge can describe goes through it; an audio
            # clip stays for the adapter, which carries it as its own
            # content part (a model that cannot see may still hear).
            pictures = [a for a in attachments if describable(a)]
            if pictures:
                # Spent on the agent's behalf, outside its billed model
                # calls: each call is credited as it ends, even when a
                # stop ends it (helper_usage), for the agent to bill.  The
                # credit is this conversation's: a call that outlasts it
                # is not the next one's.
                described = describe_attachments(
                    pictures,
                    self.model_name,
                    text,
                    credit=functools.partial(self._credit_helper_usage, ledger=self._helper_ledger),
                    limit_check=self.limit_check,
                )
                text = f"{text}\n\n{described}"
                attachments = [a for a in attachments if not describable(a)]
        if self.usage_info_for_messages:
            text = f"{text}\n\n{self.usage_info_for_messages}"
        return text, attachments

    @staticmethod
    def tool_result_call_id(
        result_dict: dict[str, Any],
        index: int,
        tool_calls: list[tuple[str, str]],
        func_name: str,
        prefix: str = "call",
    ) -> str:
        """Return the id of the tool call one result answers.

        An explicit ``tool_use_id`` in the result wins — it is part of the
        public signature of
        :meth:`add_function_results_to_conversation_and_return`, so it is
        honoured by every adapter rather than by one.  Otherwise results are
        matched to the last assistant message's tool calls by position, and
        an id is synthesised when there is nothing to match.

        Args:
            result_dict: One tool's result payload.
            index: Its position in the result list.
            tool_calls: ``(name, id)`` pairs of the calls being answered.
            func_name: The tool's name, used in a synthesised id.
            prefix: Prefix of a synthesised id (Anthropic uses ``toolu``).

        Returns:
            The tool-call id to answer.
        """
        explicit = result_dict.get("tool_use_id")
        if explicit:
            return str(explicit)
        if index < len(tool_calls):
            return tool_calls[index][1]
        return f"{prefix}_{func_name}_{index}"

    def _deliver_tool_result_attachments(self, attachments: list[Attachment]) -> None:
        """Make bytes a tool returned visible to the model.

        A tool result is a string, so an image or audio clip a tool produced
        cannot live inside the tool message on most transports.  The default
        is to append a follow-up ``user`` message carrying the attachments,
        which every adapter that renders an ``attachments`` key turns into
        real image / file / audio content parts.

        A transport that cannot carry bytes at all must override this and
        *say so* — to the log and to the model — instead of dropping them.

        Args:
            attachments: The attachments lifted out of the tool results.
        """
        self.conversation.append(
            {
                "role": "user",
                "content": TOOL_RESULT_ATTACHMENT_NOTE,
                "attachments": list(attachments),
            }
        )

    def add_function_results_to_conversation_and_return(
        self, function_results: list[tuple[str, dict[str, Any]]]
    ) -> None:
        """Adds function results to the conversation state.

        Each result becomes one ``tool`` message, answering the tool call
        named by its ``tool_use_id`` or matched by position against the last
        assistant message.  Binary payloads are lifted out of the text and
        handed to :meth:`_deliver_tool_result_attachments`, so what a tool
        returned actually reaches the model.  The batch is added whole or
        not at all: a result that raises (a picture is described for a
        model that cannot see once the caller's limits allow it) leaves
        the conversation as it was, so the caller can hand the batch over
        again without answering a call twice.

        Args:
            function_results: List of tuples containing (function_name, result_dict).
        """
        tool_calls = self._find_tool_call_ids_from_last_assistant()
        messages: list[dict[str, Any]] = []
        pending: list[Attachment] = []

        for i, (func_name, result_dict) in enumerate(function_results):
            result_content, attachments = self.tool_result_text_and_attachments(result_dict)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": self.tool_result_call_id(result_dict, i, tool_calls, func_name),
                    "content": result_content,
                }
            )
            pending.extend(attachments)

        self.conversation.extend(messages)
        if pending:
            self._deliver_tool_result_attachments(pending)

    def add_message_to_conversation(
        self, role: str, content: str, attachments: list[Attachment] | None = None
    ) -> None:
        """Adds a message to the conversation state.

        Args:
            role: The role of the message sender (e.g., 'user', 'assistant').
            content: The message content.
            attachments: Files to carry with a ``user`` message; every
                adapter renders them as image / file / audio content
                parts, as it does for the files a tool result returns.
        """
        if role == "user" and self.usage_info_for_messages:  # pragma: no branch
            content = f"{content}\n\n{self.usage_info_for_messages}"
        message: dict[str, Any] = {"role": role, "content": content}
        if attachments:
            message["attachments"] = list(attachments)
        self.conversation.append(message)

    @abstractmethod
    def extract_input_output_token_counts_from_response(
        self, response: Any
    ) -> (
        tuple[int, int, int, int]
        | tuple[int, int, int, int, int]
        | tuple[int, int, int, int, int, int, int]
        | tuple[int, int, int, int, int, int, int, int]
        | tuple[int, int, int, int, int, int, int, int, int]
    ):
        """Extracts token counts from an API response.

        Args:
            response: The raw API response object.

        Returns:
            A 4-tuple ``(input_tokens, output_tokens, cache_read_tokens,
            cache_write_tokens)``, a 5-tuple whose last element is the
            Anthropic one-hour cache-write token count, a 7-tuple whose
            last two elements are the audio input/output token subsets
            of an OpenAI audio-chat response (billed at the model's
            separate audio rates), an 8-tuple whose last element is
            the audio subset of the cache reads (Gemini), or a 9-tuple
            whose last element is the IMAGE subset of the output
            (Gemini image models, billed at the model's image output
            rate).  Audio and image tokens are never also counted in
            the text counts.
        """
        pass  # pragma: no cover

    def extract_cost_from_response(self, response: Any) -> float | None:
        """Return the USD cost the provider itself reported for *response*.

        Providers that state what they charged for a call (OpenRouter's
        ``usage.cost``) override this; the agent bills that figure instead
        of the catalog estimate from
        :func:`kiss.core.models.model_info.calculate_cost`.  The base
        implementation knows of no such field.

        Args:
            response: The raw API response object.

        Returns:
            The billed cost in USD, or ``None`` when the response carries
            no provider-reported cost.
        """
        return None

    def context_tokens_from_response(self, response: Any) -> int | None:
        """Return the size of one API request's context for *response*, when it differs.

        A CLI-backed model's turn may make several API requests over the
        same growing transcript and report only their summed usage; its
        adapter overrides this so the agent tracks the context the model
        works in rather than that sum.  Any other model's call is one
        request, whose token counts already are its context size.

        Args:
            response: The raw API response object.

        Returns:
            The tokens of one request's context, or ``None`` to use the
            call's own token counts.
        """
        return None

    def cost_multiplier_for_response(self, response: Any) -> float:
        """Return the factor the provider's billing of *response* applies to catalog rates.

        Some providers price the same tokens differently by processing
        tier and state in the response which tier served the call
        (OpenAI's ``service_tier``: Flex at half the Standard rate, Fast
        at twice, Ultrafast at six times).  A provider may also leave a
        response unbilled although it reports token counts for it
        (Anthropic: a refusal before any output, outside its billed
        categories), which is a factor of ``0.0``.  The agent multiplies
        the :func:`~kiss.core.models.model_info.calculate_cost` estimate
        by this factor; it is not applied to a provider-reported cost.
        The base implementation knows of no tiers.

        Args:
            response: The raw API response object.

        Returns:
            ``1.0`` unless the provider served a differently priced tier
            or does not bill the response.
        """
        return 1.0

    def take_partial_usage_response(self) -> Any:
        """Return (and consume) usage for a generation that raised, if known.

        A generation call can raise after the provider already answered
        it, and as a rule billed it:
        adapters reject a complete response they cannot use (output
        truncated at the token limit, an ``incomplete`` Responses status,
        a safety refusal) and record it in ``self._rejected_response``
        just before raising (whether a refusal is billed is the
        provider's rule, see :meth:`cost_multiplier_for_response`).
        Adapters that observe usage mid-stream (e.g.
        Claude Code's per-message ``message_delta`` events) override this.
        The returned object suits
        :meth:`extract_input_output_token_counts_from_response`.
        Consuming clears the stored value so the same usage is never
        counted twice.

        Returns:
            A response object carrying the reported usage, or ``None``.
        """
        response = self._rejected_response
        self._rejected_response = None
        return response

    def _credit_helper_usage(
        self,
        cost: float,
        tokens: int,
        key: str,
        model: str = "",
        ledger: _HelperLedger | None = None,
    ) -> None:
        """Add helper call *key*'s spend to :meth:`helper_usage`, once per key.

        The vision bridge reports each description call here as soon as
        the call ends, a stopped call's partial usage included, so the
        spend reaches the agent even when the batch of descriptions never
        returns.  ONE store, and a repeated *key* adds nothing, so a
        caller may retry a credit a stop interrupted without billing it
        twice.  The call is then listed under its *model* in
        :meth:`helper_calls` (:meth:`_HelperLedger.credit`).

        A call that ends after its run billed for the last time
        (:meth:`end_helper_usage`) is charged where that run said
        instead, outside the ledger's lock; a charge that fails is
        logged, never raised into the helper.

        Args:
            cost: USD the call was billed.
            tokens: Tokens the call used.
            key: A key unique to the call.
            model: The model the call ran on; ``""`` lists nothing.
            ledger: The record of the conversation the call was started
                in; ``None`` is the conversation in progress.  The
                record of a conversation that was reset since is read
                by no run any more: its run has billed and ended.
        """
        ledger = ledger or self._helper_ledger
        late = locked_call(ledger.lock, ledger.credit, cost, tokens, key, model)
        if late is None:
            if ledger is not self._helper_ledger:
                logger.warning(
                    "Helper call %s ($%.4f) ended after its run: billed to none", key, cost
                )
            return
        try:
            late(cost, tokens, key, model)
        except Exception:
            user_context.log_failure(
                logger, "Helper call %s ($%.4f) ended after its run and was not charged", key, cost
            )

    def end_helper_usage(self, late: Callable[[float, int, str, str], None]) -> None:
        """Have the helper calls that end from now on charged through *late*.

        For a run's last billing (``KISSAgent._settle_helper_usage``):
        what the record of this conversation holds by now that run
        bills, and a call that ends later, on a handler a forced Stop
        abandoned, has no run left to bill it.

        Args:
            late: Called with the cost, tokens, key and model of each
                such call, possibly twice per key: it must charge a key
                once.
        """
        ledger = self._helper_ledger
        locked_call(ledger.lock, setattr, ledger, "late", late)

    def helper_calls(self) -> tuple[tuple[str, str, float, int], ...]:
        """Return the helper calls credited in this conversation, as ``(key, model, USD, tokens)``.

        The agent files each under its model in the task's split of spend
        by model (``KISSAgent.helper_charge_hook``): the calls emit no
        ``llm_call`` of the agent's.  A call its run did not file (it was
        credited after the run's last billing, or a Stop ended the
        filing) stays with that conversation: the next run, whose totals
        do not hold its spend, never files it.
        """
        return self._helper_ledger.calls

    def helper_usage(self) -> tuple[object, float, int]:
        """Return what this model's helpers spent in this conversation.

        A model that cannot see has a vision model describe the
        attachments of a tool result
        (:meth:`tool_result_text_and_attachments`).  Those calls are made
        on the agent's behalf but outside the model calls the agent bills,
        so their cost and tokens accumulate here (:meth:`_credit_helper_usage`);
        the agent bills the part above the mark it keeps with its totals
        (``KISSAgent._bill_helper_usage``, before every limit check, so
        the budget cap covers them).  The record is never consumed, so
        no interruption can lose or double it.

        Returns:
            ``(epoch, cost_usd, tokens)``: cumulative since the epoch
            began (construction or :meth:`reset_conversation`).
        """
        ledger = self._helper_ledger
        spent, used, _ = ledger.spent
        return (ledger, spent, used)

    @abstractmethod
    def get_embedding(self, text: str, embedding_model: str | None = None) -> list[float]:
        """Generates an embedding vector for the given text.

        Args:
            text: The text to generate an embedding for.
            embedding_model: Optional model name to use for embedding generation.

        Returns:
            list[float]: The embedding vector as a list of floats.
        """
        pass  # pragma: no cover

    def get_embeddings(
        self, texts: list[str], embedding_model: str | None = None
    ) -> list[list[float]]:
        """Generates one embedding vector per text.

        The base implementation calls :meth:`get_embedding` once per text;
        providers with a batch endpoint override it with a single request.

        Args:
            texts: The texts to embed.
            embedding_model: Optional model name to use for embedding generation.

        Returns:
            The embedding vectors, in the order of *texts*.
        """
        return [self.get_embedding(text, embedding_model) for text in texts]

    def set_usage_info_for_messages(self, usage_info: str) -> None:
        """Sets token information to append to messages sent to the LLM.

        Args:
            usage_info: The usage information string to append.
        """
        self.usage_info_for_messages = usage_info

    def _resolve_openai_tools_schema(
        self,
        function_map: dict[str, Callable[..., Any]],
        tools_schema: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Return pre-built tools_schema or build one from function_map.

        Args:
            function_map: Dictionary mapping function names to callable functions.
            tools_schema: Optional pre-built tool schema list. When provided,
                returned as-is (skips schema rebuilding for performance).

        Returns:
            list[dict[str, Any]]: The resolved OpenAI-format tool schema list.
        """
        return (
            tools_schema
            if tools_schema is not None
            else self._build_openai_tools_schema(function_map)
        )

    def _build_openai_tools_schema(
        self, function_map: dict[str, Callable[..., Any]]
    ) -> list[dict[str, Any]]:
        """Builds the OpenAI-compatible tools schema from a function map.

        Args:
            function_map: Dictionary mapping function names to callable functions.

        Returns:
            list[dict[str, Any]]: A list of tool schemas in OpenAI format, one per
            tool not marked :func:`~kiss.core.tool_schema.unlisted`.
        """
        return [
            self._function_to_openai_tool(func)
            for func in function_map.values()
            if not is_unlisted(func)
        ]

    def _function_to_openai_tool(self, func: Callable[..., Any]) -> dict[str, Any]:
        """Converts a Python function to an OpenAI tool schema (:func:`function_to_openai_tool`)."""
        return function_to_openai_tool(func)


def function_to_openai_tool(func: Callable[..., Any]) -> dict[str, Any]:
    """Converts a Python function to an OpenAI tool schema.

    A schema the function declared with
    :func:`~kiss.core.tool_schema.tool_schema` is used as declared;
    otherwise the schema is derived from the signature and docstring.
    What a model is told of a tool, for code that shows a tool's
    definition without a model at hand (a catalog of tools the agent
    looks up on demand).

    Args:
        func: The Python function to convert.

    Returns:
        dict[str, Any]: The tool schema in OpenAI format.
    """
    description, doc, parameters = _tool_summary_and_params(func, func.__name__)
    declared = declared_schema(func)
    if declared is not None:
        return {
            "type": "function",
            "function": {
                "name": func.__name__,
                "description": declared["description"] or description,
                "parameters": declared["parameters"],
            },
        }
    param_descriptions = _parse_docstring_params(doc)

    # Under ``from __future__ import annotations`` (PEP 563) the
    # signature's raw annotations are strings like ``"int"``, which
    # would fall through the type mapping to ``{"type": "string"}``.
    # Resolve them to real types so int/bool/float parameters keep
    # their proper JSON-schema types.
    try:
        hints = typing.get_type_hints(func)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in parameters.items():
        param_type = hints.get(param_name, param.annotation)
        param_schema = _python_type_to_json_schema(param_type)

        if param_name in param_descriptions:
            param_schema["description"] = param_descriptions[param_name]

        properties[param_name] = param_schema

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def hand_off_conversation(old: Model, new: Model, boundary: int = 0) -> int:
    """Continue *old*'s live conversation on *new* (a model switch mid-task).

    Used by :meth:`kiss.core.kiss_agent.KISSAgent.switch_model` (the
    agent's fallback and Sorcar's ``set_model`` tool).
    Responses API items belong to the endpoint that produced them:
    OpenAI rejects another vendor's reasoning items (they lack
    ``summary``) and its item ids.  So when the two models talk to different endpoints
    (``base_url``, which native adapters lack) the conversation is
    converted with :func:`responses_items_to_chat_messages`, which every
    adapter reads; on the same endpoint it is kept verbatim, so an
    OpenAI model keeps another OpenAI model's reasoning items.  The
    usage line appended to messages carries over as well, and so do
    the helper spend record (:meth:`Model.helper_usage`), epoch included,
    so the agent's mark stays valid and nothing is lost or billed twice,
    and the agent's limit check (:attr:`Model.limit_check`).

    Args:
        old: The model the conversation ran on so far.
        new: The freshly initialized model that continues it.
        boundary: An index into *old*'s conversation: the agent's
            ``llm_call_hook`` boundary, from which the messages are new
            to the hook.

    Returns:
        Where *boundary* lands in *new*'s conversation: unchanged when
        the conversation is kept verbatim, else the length of the
        converted prefix (the conversion maps each item to at most one
        message, in order, so the converted tail starts there).
    """
    if getattr(old, "base_url", None) == getattr(new, "base_url", None):
        new.conversation = list(old.conversation)
        landed = boundary
    else:
        new.conversation = responses_items_to_chat_messages(old.conversation[:boundary])
        landed = len(new.conversation)
        responses_items_to_chat_messages(old.conversation[boundary:], new.conversation)
    new.usage_info_for_messages = old.usage_info_for_messages
    new._helper_ledger = old._helper_ledger
    new.limit_check = old.limit_check
    return landed


def _parse_docstring_params(docstring: str) -> dict[str, str]:
    """Parses parameter descriptions from a Google-style ``Args:`` section.

    An entry is ``name: text`` or ``name (type): text`` at the
    section's base indentation; lines indented deeper continue the
    entry and are joined with single spaces, so a description that
    wraps over several lines reaches the model whole.  A blank line
    or a ``Returns:`` / ``Raises:`` / ``Example:`` heading ends the
    section.

    Args:
        docstring: The docstring to parse.

    Returns:
        dict[str, str]: A dictionary mapping parameter names to descriptions.
    """
    param_descriptions: dict[str, str] = {}
    in_args_section = False
    base_indent: int | None = None
    current: str | None = None

    for line in docstring.split("\n"):
        stripped = line.strip()
        if stripped.lower().startswith("args:"):
            in_args_section, base_indent, current = True, None, None
            continue
        if stripped.lower().startswith(("returns:", "raises:", "example:")) or (
            in_args_section and not stripped
        ):
            in_args_section = False
            continue
        if not in_args_section:
            continue
        indent = len(line) - len(line.lstrip())
        if base_indent is None:
            base_indent = indent
        if indent > base_indent and current is not None:
            param_descriptions[current] += " " + stripped
        elif ":" in stripped:
            param_part, desc_part = (part.strip() for part in stripped.split(":", 1))
            current = param_part.split("(")[0].strip()
            param_descriptions[current] = desc_part

    return param_descriptions


def _accepts_string(schema: dict[str, Any] | bool) -> bool:
    """Return whether a value valid under JSON *schema* may be a string.

    An untyped schema accepts anything, as does the boolean schema
    ``true`` (``false`` accepts nothing); a union accepts a string when
    one of its options does.

    Args:
        schema: A parameter's JSON schema.
    """
    if isinstance(schema, bool):
        return schema
    options = schema.get("anyOf", []) + schema.get("oneOf", [])
    types = schema.get("type")
    if types is None:
        return not options or any(_accepts_string(option) for option in options)
    return types == "string" or (isinstance(types, list) and "string" in types)


def _python_type_to_json_schema(python_type: Any) -> dict[str, Any]:
    """Converts a Python type annotation to a JSON schema type.

    Args:
        python_type: The Python type annotation to convert.

    Returns:
        dict[str, Any]: The JSON schema type definition.
    """
    if python_type is inspect.Parameter.empty:
        return {"type": "string"}

    origin = get_origin(python_type)
    args = get_args(python_type)

    if origin is Union or origin is types_module.UnionType:
        non_none_args = [a for a in args if a is not type(None)]
        if len(non_none_args) == 1:
            return _python_type_to_json_schema(non_none_args[0])
        return {"anyOf": [_python_type_to_json_schema(a) for a in non_none_args]}

    # A collection is an object or an array whatever its class (``dict``,
    # ``Mapping[str, int]``; ``list``, ``Sequence[str]``, ``tuple[int, ...]``,
    # ``set``, ``Iterable[int]``), bare (it has no origin then) or
    # parameterised.  ``str`` and the bytes types are sequences too: they
    # stay the string fallback below.
    kind = origin or python_type
    if isinstance(kind, type) and not issubclass(kind, (str, bytes, bytearray)):
        if issubclass(kind, Mapping):
            return {"type": "object"}
        if issubclass(kind, (Sequence, AbstractSet)) or kind in (Iterable, Collection):
            items = [arg for arg in args if arg is not Ellipsis]
            if items and all(item == items[0] for item in items):
                return {"type": "array", "items": _python_type_to_json_schema(items[0])}
            return {"type": "array"}

    type_mapping: dict[type, dict[str, str]] = {
        str: {"type": "string"},
        int: {"type": "integer"},
        float: {"type": "number"},
        bool: {"type": "boolean"},
        type(None): {"type": "null"},
    }

    if python_type in type_mapping:
        return type_mapping[python_type]

    return {"type": "string"}


class CLITextModel(Model):
    """Base class for the stateless CLI-backed models (Claude Code, Codex).

    Both CLIs are coding agents in their own right, but KISS drives them
    as plain language models: every turn runs the CLI with its native
    tools, MCP servers, hooks and project instructions switched off and
    KISS's own system prompt installed in place of the CLI's (``claude
    --tools "" --system-prompt-file`` and ``codex exec`` with its tool
    features disabled and ``model_instructions_file``), so the KISS tool
    loop — and only it — acts on the user's behalf.

    Both transports flatten the conversation into a single text prompt
    (Claude Code takes it as the text blocks of one user message),
    support tool calling only via the text-based ``tool_calls`` JSON
    protocol, and cannot produce embeddings.  That shared plumbing lives
    here; subclasses implement the subprocess invocation and stream
    parsing.
    """

    _cli_model_name = "CLITextModel"
    _cli_logger = logger

    # Set for the duration of a tool-bearing turn by
    # :class:`_ToolCallFilteredStream`; adapters that can end such a turn
    # early at the first complete ``tool_calls`` block consult it.
    _tool_bearing_turn = False

    # The MIME types of the user attachments the adapter's CLI takes (a name
    # ending in ``/``: every subtype); any other attachment is named in the
    # prompt as not shown.
    _attachment_types: tuple[str, ...] = ()

    def _prompt_blocks_and_attachments(
        self, as_transcript: bool = False
    ) -> tuple[list[str], dict[str, Attachment]]:
        """Return the conversation as the prompt sent to the CLI, and the files beside it.

        A one-message conversation is the task text itself; a multi-turn
        conversation is flattened into a ``[User]/[Assistant]/[Tool
        Result]`` transcript.  A conversation handed over from another
        provider's model is read as chat messages first: the Responses
        items of :class:`OpenAICompatibleModel2` are converted by
        :func:`responses_items_to_chat_messages`.  The system instruction
        never rides in the prompt: each adapter hands it to its CLI as the
        real system prompt (see :meth:`_build_cli_args` of the subclasses).
        The files of a message (those a user attached, and those the
        adapter of a handed-over conversation embedded in its content) are
        named in its text (:func:`_name_attachments`); the adapter hands
        its CLI those of :attr:`_attachment_types`.

        Args:
            as_transcript: Send a lone user message as the first block of
                the transcript the next turn will send (``[User]: ...``),
                so that turn's prompt starts with this one's.

        Returns:
            The prompt text, without any system instruction, as the
            blocks whose concatenation it is (:func:`_dialogue_blocks`;
            the task text is one block), and the attachments to hand
            over, by the label the text gives each.
        """
        messages, attachments = _name_attachments(
            responses_items_to_chat_messages(self.conversation), self._attachment_types
        )
        if len(messages) == 1 and not (as_transcript and messages[0]["role"] == "user"):
            return [flatten_content_to_text(messages[0].get("content"))], attachments
        return _dialogue_blocks(messages), attachments

    def _prompt_and_attachments(self) -> tuple[str, dict[str, Attachment]]:
        """Return :meth:`_prompt_blocks_and_attachments` with the prompt as one text."""
        blocks, attachments = self._prompt_blocks_and_attachments()
        return "".join(blocks), attachments

    def _build_prompt(self) -> str:
        """Return the prompt text of :meth:`_prompt_and_attachments`."""
        return self._prompt_and_attachments()[0]

    def initialize(self, prompt: str, attachments: list[Attachment] | None = None) -> None:
        """Initialize the conversation with an initial user prompt.

        Args:
            prompt: The initial user prompt.
            attachments: Files the user attached, kept on the message as
                :meth:`add_message_to_conversation` keeps those of a later
                one (see :meth:`_prompt_and_attachments`).
        """
        message: dict[str, Any] = {"role": "user", "content": prompt}
        if attachments:
            message["attachments"] = list(attachments)
        self.conversation = [message]

    def supports_images(self) -> bool:
        """Return False: the bytes a tool returned are not handed to the CLI.

        Only what the user attached, or a handed-over conversation embeds,
        rides beside the prompt (:meth:`_prompt_and_attachments`); a tool
        result is text of the transcript, so
        :meth:`tool_result_text_and_attachments` has a vision model
        describe its images and PDFs instead of leaving the note of
        :meth:`_deliver_tool_result_attachments`.
        """
        return False

    def _deliver_tool_result_attachments(self, attachments: list[Attachment]) -> None:
        """State that the bytes a tool returned are not shown to the model.

        A tool result is text of the transcript, so an audio clip or a
        video a tool produced (its images and PDFs were described, see
        :meth:`supports_images`) is not handed to the model.  Saying so —
        in the log and in the prompt itself — is what keeps the model from
        reasoning about a file it never received, which is what silently
        dropping the bytes did.

        Args:
            attachments: The attachments lifted out of the tool results.
        """
        described = ", ".join(f"{att.mime_type} ({len(att.data)} bytes)" for att in attachments)
        self._cli_logger.warning(
            "%s cannot show attachments to the model; %s from the tool result were not sent.",
            self._cli_model_name,
            described,
        )
        self.conversation.append(
            {
                "role": "user",
                "content": (
                    f"[{len(attachments)} attachment(s) in the previous tool "
                    f"result could not be shown to this model: {described}]"
                ),
            }
        )

    @contextlib.contextmanager
    def _tools_prompt_installed(
        self, function_map: dict[str, Callable[..., Any]]
    ) -> Iterator[None]:
        """Run one text-based tool turn with the tools prompt installed.

        A *copy* of ``model_config`` whose ``system_instruction`` carries
        the tools prompt is installed, the stream callbacks are wrapped by
        :class:`_ToolCallFilteredStream` (which streams the assistant text
        with the raw ``tool_calls`` block held out of it), and on every
        exit the callbacks are restored first and the original config
        last.

        Args:
            function_map: Dictionary mapping function names to callables.
        """
        tools_prompt = _build_text_based_tools_prompt(function_map)
        original_config = self.model_config
        config = dict(original_config)
        config["system_instruction"] = self._system_with_tools(
            config.get("system_instruction", ""), tools_prompt
        )
        # Built before anything is installed: a Stop landing as the
        # filter's ``__enter__`` returns never reaches its ``__exit__``,
        # so the restoration is owed by this ``finally`` as well.
        filtered = _ToolCallFilteredStream(self)
        self.model_config = config
        try:
            with filtered:
                yield
        finally:
            filtered.restore()
            self.model_config = original_config

    def generate_and_process_with_tools(
        self,
        function_map: dict[str, Callable[..., Any]],
        tools_schema: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], str, Any]:
        """Generate one turn with text-based tool calling.

        The tool descriptions are injected into the system prompt (the
        CLI's own tools are switched off, so these are the only tools the
        model can use), the turn runs through :meth:`generate`, and the
        model's text is parsed for JSON ``tool_calls`` blocks, which are
        returned to the framework for execution.  Thinking tokens and
        text stream to the callbacks as they arrive, minus the raw
        ``tool_calls`` JSON, so the block is never rendered in the chat
        panel.  Adapters shape the turn through :meth:`_text_tools` and
        :meth:`_parse_tool_calls`.

        Args:
            function_map: Dictionary mapping function names to callable functions.
            tools_schema: Ignored — text-based tool calling builds its own prompt.

        Returns:
            Tuple of ``(function_calls, content, response)``.
        """
        with self._tools_prompt_installed(self._text_tools(function_map)):
            content, response = self.generate()
            # Staged until the turn is handed to the caller.  Leaving the
            # block flushes held text to the token callback, which raises
            # KeyboardInterrupt on Stop, and a Stop or a parser error can
            # end the reading of the calls below: the completed turn is
            # then billed through take_partial_usage_response().
            self._rejected_response = response
        function_calls = self._parse_tool_calls(content)
        if function_calls:
            self._decode_text_arguments(function_calls, function_map)
            self._replace_last_assistant_with_tool_calls(content, function_calls)
        self._rejected_response = None
        return function_calls, content, response

    def _decode_text_arguments(
        self,
        function_calls: list[dict[str, Any]],
        function_map: dict[str, Callable[..., Any]],
    ) -> None:
        """Decode, in place, the string arguments of parameters that are not strings.

        An ``<invoke>`` call (see :func:`_parse_xml_tool_call`) carries
        every argument as text, so an integer, boolean, list or object
        parameter receives the JSON text of its value.  Each string
        argument whose parameter the tool's schema does not let be a
        string is replaced by its JSON value when it parses as JSON;
        parameters that accept a string keep their text verbatim
        (``"123"`` typed into a page stays a string).

        Args:
            function_calls: The parsed calls, updated in place.
            function_map: The turn's tools, by name.
        """
        for call in function_calls:
            func = function_map.get(call["name"])
            arguments = call["arguments"]
            if func is None or not isinstance(arguments, dict):
                continue
            schema = self._function_to_openai_tool(func)["function"]["parameters"]
            properties = schema.get("properties", {})
            for name, value in arguments.items():
                if not isinstance(value, str) or _accepts_string(properties.get(name, {})):
                    continue
                try:
                    arguments[name] = json.loads(value)
                except _UNDECODABLE_JSON:
                    continue

    def _system_with_tools(self, system: str, tools_prompt: str) -> str:
        """Return the system instruction of a tool turn.

        Args:
            system: The configured system instruction (``""`` without one).
            tools_prompt: The text that describes the turn's tools.

        Returns:
            *system* with *tools_prompt* after it.
        """
        return (system + "\n\n" + tools_prompt).strip()

    def _text_tools(
        self, function_map: dict[str, Callable[..., Any]]
    ) -> dict[str, Callable[..., Any]]:
        """Return the tools the text-based prompt of a turn should describe.

        Args:
            function_map: Every tool the framework offers for the turn.
        """
        return function_map

    def _parse_tool_calls(self, content: str) -> list[dict[str, Any]]:
        """Return the ``tool_calls`` a finished turn made, parsed from its text.

        Args:
            content: The turn's assistant text.
        """
        return _parse_text_based_tool_calls(content)

    def _emit_as_thinking(self, text: str) -> None:
        """Forward *text* to the token callback wrapped in a thinking block.

        Args:
            text: The text to stream inside a thinking start/end pair.
        """
        self._invoke_thinking_callback(True)
        self._invoke_token_callback(text)
        self._invoke_thinking_callback(False)

    @contextlib.contextmanager
    def _cli_turn(self, args: list[str], label: str) -> Iterator["_CLIProcess"]:
        """Run one CLI turn: start *args*, bound it, and classify how it ended.

        The turn skeleton both adapters share.  Inside the block the
        caller sends the prompt, parses the child's stdout and checks its
        exit status; this wrapper owns the child's lifetime
        (:class:`_CLIProcess`) and the two ways a turn is cut short:

        * output silence longer than ``model_config["timeout"]`` (300 s by
          default), a spawn that takes as long included, becomes the
          retryable :func:`_cli_stall_error`, never a ``KISSError`` that
          would abort the whole task;
        * a user Stop propagates as ``KeyboardInterrupt``.

        However the block ends — those two, a parser or callback error
        that ``KISSAgent`` will retry, or normally — an open thinking
        block is closed, so the printer never renders the retry, the
        "stopped" notice or the next turn's answer as reasoning.

        The child starts in ``model_config["work_dir"]``.  On a machine
        with guests it starts in a new folder of the daemon's own where
        another user can put a file into that one
        (``multiuser.project_files.program_folder``): a program takes
        code and settings from the folder it starts in.  There its
        ``PWD`` names the new folder and it gets no ``OLDPWD``: the
        daemon's own may name the folder the child is kept out of.  The
        new folder is removed when the child has ended.  For a guest it
        is not started.

        Args:
            args: The command line to run.
            label: Human-readable CLI name used in every error message.

        Yields:
            The running child.

        Raises:
            KISSError: When the child may not start in the work folder
                and no folder could be made for it instead, and when
                the turn is a guest's.
        """
        timeout = self.model_config.get("timeout", 300)
        work_dir = self.model_config.get("work_dir") or None
        private = singularity.module("multiuser.project_files")
        apart = private.program_folder(work_dir or "", label) if private is not None else ""
        # A Stop landing as the constructor or ``__enter__`` returns never
        # reaches the ``with`` block's exit: the supervisor registers
        # itself in ``started`` before its child exists, and is closed
        # from here in that case (a second close is a no-op).
        started: list[_CLIProcess] = []
        try:
            env = self._cli_env()
            if apart:
                env = (child_environ() if env is None else env) | {"PWD": apart}
                env.pop("OLDPWD", None)
            with _CLIProcess(
                args,
                label,
                timeout,
                cwd=apart or work_dir,
                env=env,
                waiting_on_caller=self._tool_call_in_flight,
                caller_error=self._tool_call_error,
                started=started,
            ) as proc:
                try:
                    yield proc
                finally:
                    self._close_thinking_if_open()
        except _StreamReadTimeoutError:  # from the block or from the spawn
            raise _cli_stall_error(label, timeout) from None
        finally:
            for cli in started:
                cli.close()
            if apart:
                shutil.rmtree(apart, ignore_errors=True)

    def _tool_call_in_flight(self) -> bool:
        """Return whether the CLI is silent because it waits on a KISS tool.

        A CLI that calls KISS tools natively (Codex over the MCP bridge)
        produces no output while a tool runs, so its silence must not
        count as a stall.  The default — a CLI with no native tool
        channel — is never waiting on the caller.
        """
        return False

    def _tool_call_error(self) -> Exception | None:
        """Return the fatal error a KISS tool the CLI called natively raised, if any.

        The turn is ended and the error raised as soon as the wait loop
        sees it: the CLI itself would talk past the tool's error reply
        for the rest of its turn.  The default never errs.
        """
        return None

    def _cli_env(self) -> dict[str, str] | None:
        """Return the environment for the CLI child, or ``None`` to inherit.

        Adapters whose CLI reads credentials from the environment
        override this (Claude Code drops the API key so a turn bills the
        user's subscription instead).
        """
        return None

    def get_embedding(self, text: str, embedding_model: str | None = None) -> list[float]:
        """Not supported — the CLI transports do not provide embeddings.

        Raises:
            KISSError: Always.
        """
        raise KISSError(f"{self._cli_model_name} does not support embeddings.")


# Longest wait for a child that already closed stdout to exit on its own.
# Bounded by the run's own deadline, so a short timeout stays short.
_EXIT_GRACE_SECONDS = 10.0
# How often an exit wait that must not reap the child (see
# :meth:`_CLIProcess.wait_for_exit`) looks again.
_EXIT_POLL_SECONDS = 0.01
# How often a blocked reader re-checks the thread's stop signal.
_STOP_POLL_SECONDS = 0.1
# The most a pipe holds (the ``pipe-max-size`` Linux allows by default;
# its default size and the pipes of macOS and Windows are smaller), and
# so the most a child that has exited can have left in one.
_PIPE_CAPACITY = 1 << 20


def _cli_stall_error(label: str, timeout: float) -> TimeoutError:
    """Build the retryable stall error for a CLI that stopped producing output.

    ``KISSAgent._run_agentic_loop`` re-raises every :class:`KISSError`
    immediately and retries everything else, so a transient stall must
    NOT be a ``KISSError``: that would abort the whole task where the
    equivalent API-model condition
    (:func:`kiss.core.models.stream_abort.stall_error`) is simply
    retried.

    Args:
        label: Human-readable CLI name for the message.
        timeout: Seconds of output silence the run exceeded.

    Returns:
        The ``TimeoutError`` for the caller to raise.
    """
    return TimeoutError(
        f"{label} timed out: it produced no output for {timeout}s and was "
        f"killed; the run did not finish."
    )


class _StreamReadTimeoutError(Exception):
    """Internal sentinel: the CLI stdout stream stalled past the deadline."""


# The launch line of the ``<name>.cmd`` shim npm writes for a package's
# ``bin`` entry on Windows (the cmd-shim package): the target relative to
# the shim's directory, run directly or through ``node`` (``%_prog%``,
# followed by the flags of a ``#!/usr/bin/env -S node <flags>`` shebang).
_NPM_CMD_SHIM_TARGET = re.compile(r'(?:"%_prog%"((?:\s+-[^\s"]+)*)\s+)?"%dp0%\\([^"]+)"\s+%\*')


def _unwrap_npm_cmd_shim(args: list[str]) -> list[str]:
    """Replace an npm ``.cmd`` shim at ``args[0]`` with the program it runs.

    On Windows ``shutil.which("claude")`` / ``("codex")`` find the batch
    shims npm installs, and ``Popen`` runs a batch file through
    ``cmd.exe``, which re-parses the argument list by its own rules: every
    argument is cut at its first newline (so ``--append-system-prompt``
    kept only the first line of the system prompt and the arguments after
    it were dropped) and ``%VAR%`` references are expanded.  The shim's
    launch line names the real target, so start that instead and leave
    ``cmd.exe`` out of the picture.  Anything that is not such a shim is
    returned unchanged.

    Args:
        args: The command line to run.

    Returns:
        *args* with the shim replaced by ``[target]`` or
        ``[node, <flags>..., target]``.
    """
    exe = args[0]
    if not exe.lower().endswith((".cmd", ".bat")):
        return args
    try:
        match = _NPM_CMD_SHIM_TARGET.search(Path(exe).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return args
    if match is None:
        return args
    shim_dir = os.path.dirname(exe)
    target = os.path.join(shim_dir, match.group(2).replace("\\", os.sep))
    if not os.path.isfile(target):
        return args
    if match.group(1) is None:
        return [target, *args[1:]]
    # The shim prefers the node.exe installed beside it (a Node bundled
    # with npm) over the one on PATH.
    sibling = os.path.join(shim_dir, "node.exe")
    node = sibling if os.path.isfile(sibling) else shutil.which("node")
    if node is None:
        return args
    return [node, *match.group(1).split(), target, *args[1:]]


class _CLIProcess:
    """A CLI child process whose whole lifetime is bounded by a ``with`` block.

    Shared by both CLI-backed adapters, because both need four
    guarantees that :class:`subprocess.Popen` does not give for free:

    * **stderr is drained continuously.**  A CLI that fills the 64 KiB
      stderr pipe with progress or deprecation noise otherwise blocks in
      ``write(2)`` and stops writing stdout too, which is indistinguishable
      from a model stall and costs the entire timeout.
    * **writing the prompt cannot kill the caller.**  Agentic prompts are
      the whole flattened dialogue and routinely exceed the pipe buffer,
      so a child that rejects its arguments and exits breaks the pipe
      mid-write.  The useful diagnosis is the child's exit status and
      stderr, not ``BrokenPipeError``.
    * **stdout is read with a deadline and a stop signal.**  A parked
      reader cannot be rescued cooperatively, so the reader polls and
      raises instead of blocking forever (see :mod:`kiss.core.stop_signal`).
    * **the child is always reaped and its pipes released.**  Leaving
      that to ``Popen.__del__`` leaks a zombie and three descriptors per
      timed-out call, which a long-running daemon eventually pays for
      with ``OSError: [Errno 24] Too many open files``.  The prompt pipe
      is released by :meth:`close` unconditionally: its writer is a
      cancellable non-blocking loop, so a grandchild that inherited the
      pipe and never reads it cannot keep the thread — or the descriptor
      — alive.  An output pipe is released once its reader has ended,
      which it does with the child: at EOF, or once the child has exited
      and what it left in the pipe is read (:meth:`_read_output`), so a
      grandchild that inherited stdout or stderr keeps neither the
      turn, the thread nor the descriptor.

    The reader threads deliberately do nothing but move bytes: parsing
    (and therefore every token/thinking callback) happens on the calling
    thread, so an abandoned reader can never emit a dead run's output
    into the next run's printer.
    """

    def __init__(
        self,
        args: list[str],
        label: str,
        timeout: float,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        waiting_on_caller: Callable[[], bool] | None = None,
        caller_error: Callable[[], Exception | None] | None = None,
        started: "list[_CLIProcess] | None" = None,
    ) -> None:
        """Start *args* and begin draining both of its output pipes.

        Args:
            args: The command line to run.
            label: Human-readable CLI name used in error messages.
            timeout: Seconds of output silence tolerated before the run is
                aborted.  The deadline is refreshed every time the child
                produces a line of stdout (see :meth:`lines`), so a busy
                agentic run is never cut off mid-work while a stalled one
                is detected within *timeout* seconds.
            cwd: Working directory for the child, or ``None`` to inherit
                the caller's.
            env: Environment for the child, or ``None`` to inherit the
                caller's.
            waiting_on_caller: Returns ``True`` while the child is silent
                because it waits on the caller (a tool call it made to the
                caller is still running); an expired deadline is then
                re-armed instead of ending the run.  ``None`` never waits.
            caller_error: Returns the error that ends the run (a tool
                call the child made to the caller hit a fatal limit), or
                ``None``; polled with the stop signal by :meth:`lines`.
                ``None`` never errs.
            started: Appended with this supervisor before the child is
                spawned, so a caller whose Stop lands as the constructor
                or ``__enter__`` returns (the ``with`` block, and so
                :meth:`close`, never starts) can still close it.

        Raises:
            KISSError: If the executable could not be started.
            KeyboardInterrupt: The user pressed Stop during the spawn.
            _StreamReadTimeoutError: The spawn outlasted *timeout*.
        """
        # Closed until the spawn starts: a Stop landing before that leaves
        # a registered supervisor with nothing for close() to end.
        self._closed = True
        # Whether the constructor completed, and whether it gave the start
        # up instead (set under ``_handoff``, see :meth:`_spawn`).
        self._started = False
        self._gave_up = False
        if started is not None:
            started.append(self)
        self._label = label
        self._timeout = timeout
        self._deadline = time.monotonic() + timeout
        self._waiting_on_caller = waiting_on_caller
        self._caller_error = caller_error
        self._stdout_lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_chunks: list[str] = []
        # The stdin writer, once send_prompt() has created it, and the
        # flag that tells it to give up: close() (and a Stop or deadline
        # in send_prompt) set the flag, join the thread, then close stdin.
        # The lock is held by the writer for the whole write and by
        # close() while it closes stdin, so the descriptor can never be
        # closed (and its number reused) under an os.write: a Stop
        # delivered inside Thread.start() leaves a writer that is not yet
        # alive, so nothing to join, but it still runs.
        self._writer: threading.Thread | None = None
        self._writer_cancel = threading.Event()
        self._stdin_lock = threading.RLock()
        # Everything else exists before the child does.  The child is
        # spawned on a helper thread: a Stop injected into this thread
        # (PyThreadState_SetAsyncExc) at the spawn helper's own return
        # would lose the Popen it returns, a child nobody can kill.  From
        # the spawn to the end of __init__ every statement is inside the
        # try that kills it: a Stop at any check point there must not
        # escape a constructor whose ``with`` block, and so close(),
        # never starts.  What ending a start that failed needs is kept on
        # the supervisor, for close() to finish it (_end_failed_start).
        self._readers: list[threading.Thread] = []
        # The readers that took their pipe (see _owns_pipe).
        self._reading: set[threading.Thread] = set()
        self._spawned: list[subprocess.Popen[bytes]] = []
        spawn_error: list[OSError | ValueError] = []
        self._spawn_done = threading.Event()
        self._handoff = threading.RLock()  # reentrant: locked_call needs its owner check
        spawner = threading.Thread(
            target=self._spawn,
            args=(args, cwd, env, self._spawned, spawn_error, self._spawn_done, self._handoff),
            daemon=True,
            name="cli-spawn",
        )
        try:
            self._closed = False
            # A Stop raised as a thread's start or a wait takes the lock
            # of its event leaves that lock held (the stdlib's
            # ``Condition``): the thread then never runs, and the wait
            # for the spawn below and in the abort never returns.
            call_without_injection(spawner.start)
            # In slices: an untimed wait is deaf to a Stop and to the
            # deadline for as long as the spawn itself blocks.
            while not call_without_injection(self._spawn_done.wait, _STOP_POLL_SECONDS):
                if stop_signal.stop_requested():
                    raise stop_error()
                if time.monotonic() >= self._deadline:
                    raise _StreamReadTimeoutError()
            if spawn_error:
                raise KISSError(f"Failed to start {label}: {spawn_error[0]}") from spawn_error[0]
            self._proc = self._spawned[0]
            self._start_reader(self._readers, self._drain_stdout, "stdout")
            self._start_reader(self._readers, self._drain_stderr, "stderr")
            self._started = True
        except BaseException:
            self._end_failed_start()
            raise

    def _end_failed_start(self) -> None:
        """End a start the constructor did not complete; :meth:`close` runs it again.

        The Stop may have landed while the helper was still spawning.
        The start is given up under the handoff lock: a child the helper
        returns from now on is the helper's own to end (see
        :meth:`_spawn`), one it returned before is aborted here, and the
        bounded wait keeps either ahead of the Stop.  Another Stop can
        cut this short at any check point, so every step can be repeated
        and ``_closed`` is set by the last one only: the close
        ``_cli_turn`` makes then finishes the job.
        """
        locked_call(self._handoff, self._give_up_start)
        wait_interruptible(self._spawn_done, _REAP_GRACE_SECONDS, cooperative=False)
        if self._spawned:
            self._proc = self._spawned[0]
            self._abort_start(self._readers)
        self._closed = True

    def _give_up_start(self) -> None:
        """Mark the start given up; runs under the handoff lock of :meth:`_spawn`.

        A child the helper published before is aborted by
        :meth:`_end_failed_start`, one it returns later the helper ends
        itself.
        """
        self._gave_up = True

    def _spawn(
        self,
        args: list[str],
        cwd: str | None,
        env: dict[str, str] | None,
        spawned: list[subprocess.Popen[bytes]],
        spawn_error: list[OSError | ValueError],
        spawn_done: threading.Event,
        handoff: threading.RLock,
    ) -> None:
        """Spawn the child into *spawned* (or ``Popen``'s error into *spawn_error*), then signal.

        ``Popen`` raises ``OSError`` for a command it cannot run and
        ``ValueError`` for arguments it cannot pass on (a NUL byte).

        The child is published under *handoff*, and only while the
        constructor still waits for it: one returned after the
        constructor gave the start up (a Stop landed during the spawn,
        see :meth:`__init__`) would run with no supervisor at all, so it
        is killed, reaped and its pipes closed here instead, before
        *spawn_done* lets the constructor go on.
        """
        try:
            # Its own process group (job object on Windows), so that
            # _signal_tree can take down the tool commands the CLI runs
            # as grandchildren together with it.
            proc = popen_process_group(
                _unwrap_npm_cmd_shim(args),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                env=env,
            )
        except (OSError, ValueError) as e:
            spawn_error.append(e)
        else:
            with handoff:
                published = not self._gave_up
                if published:
                    spawned.append(proc)
            if not published:
                self._proc = proc
                self._abort_start([])
        finally:
            spawn_done.set()

    def __enter__(self) -> "_CLIProcess":
        """Return the running process supervisor."""
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """End the child's lifetime, however the ``with`` block finished."""
        self.close()

    def _abort_start(self, readers: list[threading.Thread]) -> None:
        """Kill, reap and release a child whose start-up did not complete.

        ``Thread.start()`` failing (thread exhaustion) or a Stop landing
        anywhere in ``__init__`` after the spawn means the ``with`` block
        is never entered and ``close()`` never runs, so the child would
        stay alive behind three open pipes; a child the spawn helper
        returned after the constructor gave the start up (see
        :meth:`_spawn`) has no readers and is ended the same way.  Once
        the child is dead a reader that did start reads what it left in
        its pipe and ends (:meth:`_read_output`); as in :meth:`close`,
        an output pipe is closed only after its reader is gone, stdin
        unconditionally.  A reader is recorded before its ``start()``
        (see :meth:`_start_reader`), so the last one may never have
        started: only an alive reader is joined.  The start is given up
        by now, so the readers that took their pipe are final
        (:meth:`_owns_pipe`): a pipe is left to one of those that is
        still alive (its child outlived the kill), which reads the
        descriptor, and any other is closed, also that of a
        reader a Stop inside ``start()`` left spawned and not alive yet.
        Run again after a Stop cut it short (:meth:`_end_failed_start`),
        it signals nothing once the child is reaped: its pid, and so its
        group's id, may belong to a stranger by then (:func:`pid_handed_on`).

        Args:
            readers: The reader threads recorded so far, stdout's first.
        """
        if not pid_handed_on(self._proc):
            self._signal_tree(SIGKILL)
            self._reap(_REAP_GRACE_SECONDS)
        for thread in readers:
            if thread.is_alive():
                thread.join(timeout=_REAP_GRACE_SECONDS)
        owners = dict(zip((self._proc.stdout, self._proc.stderr), readers, strict=False))
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            owner = owners.get(pipe)
            if owner not in self._reading or not owner.is_alive():
                assert pipe is not None  # every pipe is subprocess.PIPE
                with contextlib.suppress(OSError):
                    pipe.close()

    def _start_reader(
        self, readers: list[threading.Thread], target: Callable[[], None], suffix: str
    ) -> None:
        """Start a daemon thread draining one of the child's pipes, recorded in *readers* first.

        The thread is live from the spawn inside ``start()`` on, so it is
        recorded before that: a Stop landing in or right after ``start()``
        must reach :meth:`_abort_start` with the pipe's owner known, or
        the pipe would be closed under a reader that reads its descriptor.
        """
        thread = threading.Thread(target=target, daemon=True, name=f"cli-{suffix}-drain")
        readers.append(thread)
        call_without_injection(thread.start)

    def _owns_pipe(self) -> bool:
        """Take the calling reader's pipe, unless the start was given up.

        A reader may come alive only after :meth:`_abort_start` found it
        not alive and went on to close its pipe; reading then, it would
        read a closed descriptor, whose number may be another file's by
        then.  Taken under the lock the start is given up under, so the abort
        knows every reader that reads, and a later one leaves its pipe to
        the abort.

        Returns:
            Whether the reader may read its pipe.
        """
        with self._handoff:
            if not self._gave_up:
                self._reading.add(threading.current_thread())
            return not self._gave_up

    def _read_output(self, pipe: IO[bytes] | None) -> Iterator[str]:
        """Yield the text of *pipe* as it arrives, until the pipe or the child ends, then close it.

        A pipe is at EOF only once every process holding it has let go,
        and a server a tool command of the child left behind (in the
        child's group or in a session of its own) may hold it, and write
        on it, for as long as it lives.  Read to EOF, that output kept
        the turn of a child that had exited in the caller's parser, each
        line a new lease of the silence deadline, and this reader on its
        pipe after :meth:`close`.  The output therefore also ends once
        the child has exited and what it left in the pipe is read.  The
        exit is looked up before the pipe is: everything the child wrote
        is in the pipe by then, so a pipe found empty holds no more of
        it, and neither does one that is never empty once a pipe's worth
        is read.

        The reader closes the pipe it took (:meth:`_owns_pipe`) when it
        ends: a teardown that found it still alive left the pipe to it
        (:meth:`close`, :meth:`_abort_start`) and does not come back.
        One that found it ended closes the pipe again, which does nothing.

        The wait for output is taken in slices and the bytes are read
        from the descriptor: a buffered read stays in ``read(2)`` until
        EOF.  The text is that of a text-mode pipe (UTF-8, every line
        ending a ``\\n``) with ``errors="replace"``: a hook, plugin or
        shell command the CLI runs can print bytes in any encoding, and
        a reader that raised on one would stop reading.  On stderr the
        child then blocks in ``write(2)`` once the pipe is full and the
        turn is killed as a stall; on stdout everything after the byte
        is dropped and a truncated answer reported as done.

        Args:
            pipe: The child's stdout or stderr.

        Yields:
            The text of each read.
        """
        assert pipe is not None  # every pipe is subprocess.PIPE
        decoder = io.IncrementalNewlineDecoder(
            codecs.getincrementaldecoder("utf-8")("replace"), translate=True
        )
        left = _PIPE_CAPACITY  # bytes still read once the child has exited
        try:
            while left > 0:
                exited = exited_unreaped(self._proc)
                if _pipe_readable(pipe, 0.0 if exited else _STOP_POLL_SECONDS):
                    chunk = os.read(pipe.fileno(), 65536)
                    if not chunk:
                        break
                    if exited:
                        left -= len(chunk)
                    yield decoder.decode(chunk)
                elif exited:
                    break
            yield decoder.decode(b"", final=True)
        finally:
            with contextlib.suppress(OSError):
                pipe.close()

    def _drain_stdout(self) -> None:
        """Move every stdout line into the queue, then post the end-of-output sentinel."""
        try:
            if self._owns_pipe():
                line: list[str] = []  # the pieces of the line still being received
                for text in self._read_output(self._proc.stdout):
                    head, *rest = text.split("\n")
                    line.append(head)
                    for piece in rest:  # each follows a line ending
                        self._stdout_lines.put("".join(line) + "\n")
                        line = [piece]
                if any(line):
                    self._stdout_lines.put("".join(line))
        except (OSError, ValueError):  # pragma: no cover – pipe closed under us
            logger.debug("%s stdout closed while being read", self._label)
        finally:
            self._stdout_lines.put(None)

    def _drain_stderr(self) -> None:
        """Keep the stderr pipe empty so the child never blocks writing to it."""
        try:
            if self._owns_pipe():
                for text in self._read_output(self._proc.stderr):
                    self._stderr_chunks.append(text)
        except (OSError, ValueError):  # pragma: no cover – pipe closed under us
            logger.debug("%s stderr closed while being read", self._label)

    def send_prompt(self, prompt: str) -> None:
        """Write *prompt* to the child's stdin and close it.

        A flattened agent conversation dwarfs the pipe buffer, so the
        write only completes as fast as the child drains it.  Doing it
        inline would park the agent thread inside ``write(2)`` — deaf to
        both the turn deadline and Stop, which are polled only while
        reading the child's *output* — for as long as a CLI stuck in
        start-up, auth or plugin loading leaves stdin unread.  The write
        therefore runs on its own thread and is bounded by exactly the
        same two conditions :meth:`lines` obeys.

        A child that exits before reading breaks the pipe mid-write.
        That is swallowed: the caller reports the child's exit status
        and stderr, which is the failure the user can act on.  The wait
        also ends as soon as the child has exited, whether or not the
        write has: a grandchild that inherited the prompt pipe keeps it
        from breaking, and the reply the child already wrote must not
        wait on a prompt nobody will ever read.  A Stop or the deadline
        cancels the writer before raising, so no thread is left behind.
        Only this loop ends a write at the deadline: a writer that gave
        up by its own clock looked, a moment later, like one that had
        sent everything, and the child answered a truncated prompt.

        Args:
            prompt: The complete prompt text.

        Raises:
            KeyboardInterrupt: The user pressed Stop.
            _StreamReadTimeoutError: The turn outlived its deadline
                before the child accepted the whole prompt.
            Exception: What ``caller_error()`` returned.
        """
        writer = threading.Thread(
            target=self._write_prompt,
            args=(prompt.encode("utf-8"),),
            daemon=True,
            name="cli-stdin-write",
        )
        # Owned before start(): a Stop raised right after start() returns
        # must find the running thread in self._writer so close() joins
        # it before closing stdin.  close() skips the join when start()
        # raised (the thread is not alive), so this cannot abort cleanup.
        self._writer = writer
        call_without_injection(writer.start)
        while True:
            try:
                remaining = self._remaining()
            except BaseException:
                # ``Event.set`` enters a ``Condition``: a Stop raised as it
                # takes that lock would leave it held, and close() block on it.
                call_without_injection(self._writer_cancel.set)
                raise
            writer.join(timeout=min(remaining, _STOP_POLL_SECONDS))
            if not writer.is_alive() or exited_unreaped(self._proc):
                return

    def _raise_for_caller(self) -> None:
        """Raise when the caller's side ends the run: a Stop, or the error it reports.

        The one check of every wait loop of this class (:meth:`send_prompt`,
        :meth:`lines`, :meth:`wait_for_exit`): a tool call the child made
        to the caller can hit a fatal limit while the caller is blocked
        writing the prompt or waiting for the child to wind down, not
        only while it is reading output.

        Raises:
            KeyboardInterrupt: The user pressed Stop.
            Exception: What ``caller_error()`` returned.
        """
        if stop_signal.stop_requested():
            raise stop_error()
        error = self._caller_error() if self._caller_error is not None else None
        if error is not None:
            raise error

    def _remaining(self) -> float:
        """Return the seconds left before the inactivity deadline.

        A passed deadline is reported first; otherwise
        :meth:`_raise_for_caller` gets to raise before the value is
        returned.

        Raises:
            _StreamReadTimeoutError: The deadline has passed.
            KeyboardInterrupt: The user pressed Stop.
            Exception: What ``caller_error()`` returned.
        """
        remaining = self._deadline - time.monotonic()
        if remaining <= 0:
            raise _StreamReadTimeoutError()
        self._raise_for_caller()
        return remaining

    def _write_prompt(self, data: bytes) -> None:
        """Push *data* into the child's stdin, then close it.

        Runs on the writer thread, where nothing can be reported: a
        broken or already-closed pipe means the child died or
        :meth:`close` tore the turn down, and both are diagnosed by the
        caller from the child's exit status.

        The pipe is written through its raw descriptor in non-blocking
        mode, one ``os.write`` at a time, re-checking the cancel flag
        and the child's exit between writes (the turn deadline is
        :meth:`send_prompt`'s to enforce, through the flag).  A
        blocking buffered ``write()`` could be cancelled by nothing
        short of the reader going away — and a grandchild that inherited
        the pipe never reads it — which pinned this thread and the
        descriptor for as long as that grandchild lived.  NO ``select``
        readiness API guards the writes: ``select.select`` raises
        ``ValueError`` for any descriptor >= ``FD_SETSIZE`` (1024),
        which a long-running daemon with many concurrent tasks exceeds
        routinely, and ``select.poll`` does not exist on native Windows
        — either failure mode ends with the "child exited" handler below
        (or the thread dying outside it) silently sending the child an
        empty prompt.  Instead, a full pipe surfaces as
        ``BlockingIOError`` (or, on Windows pipes, a zero-byte write),
        and the writer waits up to :data:`_STOP_POLL_SECONDS` on the
        cancel event — waking early on cancellation — before retrying.

        ``_stdin_lock`` is held from before the descriptor is read until
        the pipe is closed, so :meth:`close` cannot close it between the
        cancel check and the ``os.write``; a writer that only gets the
        lock after :meth:`close` finds the file closed and exits.
        """
        stdin = self._proc.stdin
        assert stdin is not None
        view = memoryview(data)
        with self._stdin_lock:
            try:
                fd = stdin.fileno()
                os.set_blocking(fd, False)
                while view:
                    if self._writer_cancel.is_set() or exited_unreaped(self._proc):
                        break
                    try:
                        written = os.write(fd, view)
                    except BlockingIOError:
                        self._writer_cancel.wait(_STOP_POLL_SECONDS)
                        continue
                    if written == 0:  # pragma: no cover
                        # Not reachable on POSIX: a non-blocking pipe write
                        # either transfers at least one byte or raises
                        # BlockingIOError.  Windows pipes can report a full
                        # buffer as a zero-byte write instead; treat it the
                        # same so the loop never spins hot or stalls.
                        self._writer_cancel.wait(_STOP_POLL_SECONDS)
                        continue
                    view = view[written:]
            except (OSError, ValueError):
                logger.debug("%s exited before reading its prompt", self._label)
            finally:
                with contextlib.suppress(OSError):
                    stdin.close()

    def lines(self) -> Iterator[str]:
        """Yield the child's stdout lines until its output ends (see :meth:`_read_output`).

        Each received line pushes the inactivity deadline out by the full
        configured timeout: the timeout bounds *silence*, not total run
        time, so a CLI agent productively streaming events for hours is
        never cut off mid-work while one that stops producing output is
        detected within ``timeout`` seconds.  Silence while the child
        waits on the caller (``waiting_on_caller()`` is true) re-arms the
        deadline instead of ending the run; an error the caller reports
        (``caller_error()``) ends the run at once.  The deadline is
        consulted only when no output is waiting: the time the caller
        took over the line before is not the child's silence.

        Yields:
            One line of stdout at a time.

        Raises:
            KeyboardInterrupt: The user pressed Stop.
            _StreamReadTimeoutError: The child produced no output for
                ``timeout`` seconds.
            Exception: What ``caller_error()`` returned.
        """
        while True:
            if self._waiting_on_caller is not None and self._waiting_on_caller():
                # Re-armed on every poll, not only once expired: the
                # child must get the full timeout of silence AFTER the
                # tool returned, not whatever was left of a deadline
                # re-armed while the tool ran.
                self._deadline = time.monotonic() + self._timeout
            # ``empty()`` takes the queue's mutex with a plain ``with``: a
            # Stop raised as it is taken would strand the stdout reader.
            if call_without_injection(self._stdout_lines.empty):
                wait = min(self._remaining(), _STOP_POLL_SECONDS)
            else:
                self._raise_for_caller()
                wait = 0.0
            try:
                line = call_without_injection(self._stdout_lines.get, timeout=wait)
            except queue.Empty:
                continue
            if line is None:
                return
            self._deadline = time.monotonic() + self._timeout
            yield line

    def _signal_tree(self, sig: int) -> None:
        """Send *sig* to the child and to every process it started.

        The child may be a launcher (``node codex.js``, or the ``cmd.exe``
        behind a shim :func:`_unwrap_npm_cmd_shim` did not recognise)
        whose grandchild is the real CLI, and the CLI runs its tool
        commands (shells, tests, servers) as grandchildren.  Signalling
        the child alone would leave those running with no owner, holding
        the pipes: the whole process group (job object on Windows) is
        signalled instead, falling back to the child alone when the OS
        could not deliver to the group.  The fallback signals a child
        that still runs and leaves one that has exited unreaped
        (:func:`signal_unreaped_child`): macOS refuses a group that has
        only zombies left (``EPERM``), and ``Popen.send_signal`` polls
        first, so it would collect an exited child here, even one seen
        running a moment before, where a Stop can land between the
        collect and the record (:meth:`_reap`).  The fallback is one
        step, which a Stop is raised after
        (:func:`call_without_injection`).  Windows never reaps: there
        the signal goes through the ``Popen`` handle.

        Args:
            sig: The signal to send (ignored on Windows, which has no
                signals: the tree is terminated outright).
        """
        try:
            kill_process_group(self._proc.pid, sig)
        except ProcessLookupError:
            pass
        except OSError:
            if IS_WINDOWS:  # pragma: no cover — Windows-only branch
                self._proc.send_signal(sig)
            else:
                call_without_injection(signal_unreaped_child, self._proc.pid, sig)

    def _reap(self, grace: float) -> int | None:
        """Wait up to *grace* seconds for the child to exit; a child still running is left.

        ``Popen.wait`` collects the child and records its status in two
        steps, and waits again for a ``KeyboardInterrupt`` only.  A
        forced tool Stop (``ToolCallInterrupted``) raised between the
        two would leave ``returncode`` unset on a child whose pid is
        free again, and the :meth:`close` that ``_cli_turn`` retries
        would signal that id (see :func:`pid_handed_on`).  The wait is
        therefore made in slices a Stop is raised after, not inside
        (:func:`call_without_injection`).

        Args:
            grace: Seconds to wait.

        Returns:
            The exit status, or ``None`` when the child is still running.
        """
        wait_until = time.monotonic() + grace
        while self._proc.returncode is None and (left := wait_until - time.monotonic()) > 0:
            with contextlib.suppress(subprocess.TimeoutExpired):
                call_without_injection(self._proc.wait, min(left, _STOP_POLL_SECONDS))
        return self._proc.returncode

    def wait_for_exit(self) -> int | None:
        """Return the child's exit status, or ``None`` if it is still running.

        A CLI that lingers after closing stdout (flushing telemetry,
        waiting on its own children) must not turn a complete turn into
        an unclassified ``subprocess.TimeoutExpired``.  The wait is
        bounded by whatever is left of the run's deadline, so a short
        configured timeout stays short, and it polls the stop signal and
        the caller's error in :data:`_STOP_POLL_SECONDS` slices like
        :meth:`lines` does: neither a Stop pressed while the child winds
        down nor a tool call of the child that hit a fatal limit
        meanwhile must be answered with a successful turn.

        The status is read without reaping the child (see
        :func:`exit_status_unreaped`): the child's pid is also its
        group's id, which :meth:`close` is yet to signal, and the kernel
        keeps that id reserved for the group only while the child is a
        zombie or a member of the group lives.  Reaped here, the id could
        be handed to another session leader before the SIGKILL.

        Returns:
            The exit status, or ``None`` when the child outlived the wait.

        Raises:
            KeyboardInterrupt: The user pressed Stop during the wait.
            Exception: What ``caller_error()`` returned.
        """
        remaining = max(self._deadline - time.monotonic(), 0.0)
        wait_until = time.monotonic() + min(remaining, _EXIT_GRACE_SECONDS)
        while True:
            self._raise_for_caller()
            status = exit_status_unreaped(self._proc)
            left = wait_until - time.monotonic()
            if status is not None or left <= 0:
                return status
            time.sleep(min(left, _EXIT_POLL_SECONDS))

    def stderr_text(self) -> str:
        """Return everything the child wrote to stderr.

        Returns:
            The accumulated stderr text, after giving its reader a
            moment to finish.
        """
        self._readers[1].join(timeout=_REAP_GRACE_SECONDS)
        return "".join(self._stderr_chunks)

    def raise_for_exit(self) -> None:
        """Raise when the child ended its turn with a failure status.

        The one exit-status policy of both CLI adapters: a clean exit and
        a child that is still winding down (see :meth:`wait_for_exit`)
        are fine; anything else — including death by signal, which is
        reported as a negative status — means the reply the caller
        collected is at best truncated and must not be passed off as a
        finished turn.

        Raises:
            KISSError: With the exit status and the child's stderr.
            KeyboardInterrupt: The user pressed Stop while the child was
                winding down (see :meth:`wait_for_exit`).
            Exception: What ``caller_error()`` returned meanwhile.
        """
        status = self.wait_for_exit()
        if status not in (0, None):
            raise KISSError(f"{self._label} failed (exit {status}): {self.stderr_text().strip()}")

    def _close_stdin(self) -> None:
        """Close the prompt pipe; runs under ``_stdin_lock`` from :meth:`close`."""
        assert self._proc.stdin is not None  # every pipe is subprocess.PIPE
        with contextlib.suppress(OSError):
            self._proc.stdin.close()

    def close(self) -> None:
        """Terminate the child, reap it, and release its pipes.

        The prompt pipe is always released: its writer is told to stop,
        joined if it is alive (it re-checks the flag every
        :data:`_STOP_POLL_SECONDS`; a writer whose ``start()`` raised is
        not alive and has nothing to join), and stdin is closed under
        ``_stdin_lock`` so a writer still inside ``Thread.start()`` when
        the Stop landed cannot write through the closed descriptor
        afterwards (through :func:`locked_call`: this runs on the task
        thread, where a second Stop landing right after the acquire
        would leak a plain ``with``).  An output pipe is closed only once the
        thread moving bytes through it has finished, which it does with
        the child, whoever else holds the pipe (:meth:`_read_output`).
        Only the reader of a child that outlived the SIGKILL (or one
        held up past the grace) is still there after it: it reads the
        pipe's descriptor, so the pipe is left to it, and it closes the
        pipe when it ends.

        The whole group is signalled whatever the child's own state: a
        grandchild may outlive a child that exited on its own or on the
        SIGTERM, and it may ignore SIGTERM, so the grace period is always
        followed by a SIGKILL of the group (a group that is already gone
        only raises ``ProcessLookupError``, which :meth:`_signal_tree`
        swallows).  The child is reaped only after that last signal:
        until then it is at worst a zombie, which keeps its pid reserved
        as the group's id (see :func:`kill_process_group`), so neither
        signal can reach a stranger's group that recycled it.

        A Stop can land at any check point in here (the daemon forces a
        ``KeyboardInterrupt`` into the task thread), so the teardown is
        written to be finished by the retry ``_cli_turn`` makes: the hard
        kill, the reap and the release run in a ``finally`` however the
        grace wait ends; nothing is signalled once the child has been
        reaped, since from then on its pid, and so its group's id, may
        belong to a stranger (POSIX only: see :func:`pid_handed_on`,
        the Windows job is terminated whatever the leader's status);
        and ``_closed`` is set only by a teardown
        that ran to its end, the one state in which a call has nothing
        left to do (a start that never completed is torn down by
        :meth:`_end_failed_start`, here too when a Stop cut that short;
        and it is set until the spawn starts, when there is no child yet).
        """
        if self._closed:
            return
        if not self._started:
            self._end_failed_start()
            return
        proc = self._proc
        try:
            if not pid_handed_on(proc):
                self._signal_tree(signal.SIGTERM)
                grace_over = time.monotonic() + _REAP_GRACE_SECONDS
                while not exited_unreaped(proc) and time.monotonic() < grace_over:
                    time.sleep(_EXIT_POLL_SECONDS)
        finally:
            if not pid_handed_on(proc):
                self._signal_tree(SIGKILL)
                self._reap(_REAP_GRACE_SECONDS)
            call_without_injection(self._writer_cancel.set)  # see send_prompt
            if self._writer is not None and self._writer.is_alive():
                self._writer.join()
            locked_call(self._stdin_lock, self._close_stdin)
            attached = (
                (proc.stdout, self._readers[0]),
                (proc.stderr, self._readers[1]),
            )
            for _pipe, thread in attached:
                thread.join(timeout=_REAP_GRACE_SECONDS)
            for pipe, thread in attached:
                if thread.is_alive():
                    logger.warning("%s left %s attached to its pipe", self._label, thread.name)
                    continue
                assert pipe is not None
                with contextlib.suppress(OSError):
                    pipe.close()
            self._closed = True


# A complete markdown fence opener (``` plus an optional language tag,
# which may be preceded by spaces) separated from the opening brace by
# nothing but whitespace — blank lines and CRLF endings included.  That
# is the shape a model uses to wrap its tool-call JSON in a code block,
# and it matches the whitespace tolerance of the batch stripper this
# streaming filter replaced.  The spaces before the tag are matched
# possessively (``*+``): no tag character is white space, so handing part
# of them to the last run would only repeat a match that failed, once per
# space of a long run.
_FENCE_OPENER_RE = re.compile(r"`{3}[ \t]*+[A-Za-z0-9_+~.-]{0,20}[ \t\r\n]*\Z")
# A trailing run that could still grow into a fence opener followed by a
# brace once the next streaming chunk arrives.
_FENCE_PREFIX_RE = re.compile(r"(?:`{1,2}|`{3}[ \t]*+[A-Za-z0-9_+~.-]{0,20}[ \t\r\n]*)\Z")

# What the next significant character of a JSON prefix may be.
_KEY_OR_CLOSE, _KEY, _COLON, _VALUE, _VALUE_OR_CLOSE, _SCALAR, _NEXT = range(7)
# Characters a number or a literal is made of: ``true``, ``false``,
# ``null`` and the ``NaN``/``Infinity``/``-Infinity`` the decoder accepts.
_SCALAR_CHARS = frozenset("0123456789+-.EIaefilnrstuyN")
_CLOSER = {"{": "}", "[": "]"}
# Nesting depth of the deepest envelope key: ``{"tool_calls": [{"name":
# ..., "arguments": {``.  Keys at that depth or above are the envelope's
# identifiers; keys below it are argument data and may hold anything.
_ENVELOPE_DEPTH = 3


class _JsonPrefix:
    """Check, one character at a time, that text is still the prefix of a JSON value.

    The stream filter holds text back only while it can still become a
    ``tool_calls`` object; the moment a character rules that out the held
    text is prose and must stream.  The check is structural (``{`` wants
    a key or ``}``, a key wants ``:``, a value wants ``,`` or a closer)
    and deliberately loose about scalars: any run of the characters
    numbers and the three literals are made of passes, and the parser
    that runs on the finished object judges those.

    Strings are the one place the check is looser than JSON and the one
    place it is stricter.  A value string may contain raw control
    characters, because the models this filter serves emit literal
    newlines inside long arguments and the scanner parses them with
    ``strict=False``.  A key string of the envelope (nested no deeper
    than :data:`_ENVELOPE_DEPTH`) may not: those keys are identifiers,
    and a prose quote after a stray brace (``print("{")``) would
    otherwise hold the rest of the turn inside an unclosed "key".  Keys
    below the envelope are argument data, which the decoder accepts with
    raw control characters, so they pass here too: a prefix released as
    prose cannot be taken back once the object turns out to be a call.

    ``string_brace`` is the offset (in characters fed) of the first ``{``
    inside the latest string, or ``None``: once the text is ruled out,
    that brace may open a real object the string swallowed.  Closing a
    container clears it: the string then lies inside a finished value
    (a call nested in a wrapper the prose never closes, say), which the
    held text already holds whole.
    """

    def __init__(self) -> None:
        self.open: list[str] = []
        self.string_brace: int | None = None
        self._fed = 0
        self._expect = _VALUE
        self._in_string = False
        self._in_key = False
        self._escaped = False

    def feed(self, char: str) -> bool:
        """Consume *char*.

        Args:
            char: The next character of the text.

        Returns:
            False once the text so far cannot be the prefix of a JSON
            value; the state is meaningless after that.  ``open`` is
            empty again when the value has closed.
        """
        self._fed += 1
        if self._in_string:
            return self._feed_string_char(char)
        if char in " \t\r\n":
            if self._expect == _SCALAR:
                self._expect = _NEXT
            return True
        if self._expect == _SCALAR:
            if char in _SCALAR_CHARS:
                return True
            self._expect = _NEXT
        if self._expect == _NEXT:
            if char == "," and self.open:
                self._expect = _KEY if self.open[-1] == "{" else _VALUE
                return True
            return self._close(char)
        if self._expect in (_KEY, _KEY_OR_CLOSE):
            if char == '"':
                self._in_string = self._in_key = True
                self.string_brace = None
                return True
            return self._expect == _KEY_OR_CLOSE and self._close(char)
        if self._expect == _COLON:
            self._expect = _VALUE
            return char == ":"
        if char == '"':
            self._in_string = True
            self._in_key = False
            self.string_brace = None
        elif char in _CLOSER:
            self.open.append(char)
            self._expect = _KEY_OR_CLOSE if char == "{" else _VALUE_OR_CLOSE
        elif char in _SCALAR_CHARS:
            self._expect = _SCALAR
        else:
            return self._expect == _VALUE_OR_CLOSE and self._close(char)
        return True

    def _feed_string_char(self, char: str) -> bool:
        """Consume one character inside a string; see :meth:`feed`."""
        if char == "{" and self.string_brace is None:
            self.string_brace = self._fed - 1
        if self._escaped:
            self._escaped = False
        elif char == "\\":
            self._escaped = True
        elif char == '"':
            self._in_string = False
            self._expect = _COLON if self._in_key else _NEXT
        elif self._in_key and char < " " and len(self.open) <= _ENVELOPE_DEPTH:
            return False
        return True

    def _close(self, char: str) -> bool:
        """Close the innermost container if *char* is its closer."""
        if not self.open or char != _CLOSER[self.open[-1]]:
            return False
        self.open.pop()
        self._expect = _NEXT
        self.string_brace = None
        return True


class _ToolCallFilteredStream:
    """Stream a turn to the UI with its tool-call JSON held back.

    Text-based tool calling makes the assistant's *visible* text carry
    the ``{"tool_calls": [...]}`` block the framework parses out of it,
    and rendering that blob in the chat panel is noise the user cannot
    act on.  Both CLI adapters therefore install this filter around the
    turn, which keeps streaming text as it arrives — the panel must
    update incrementally, not in one dump when the turn ends — but
    buffers each top-level JSON object until it closes, then drops it if
    it is a tool-call block and emits it otherwise.  The buffering lasts
    only while the text can still become a JSON object (see
    :class:`_JsonPrefix`): a brace in prose releases what it held the
    moment the next character rules JSON out, so one unmatched ``{``
    never parks the rest of the turn.

    A markdown code fence wrapping a suppressed tool call is suppressed
    with it: a fence opener immediately preceding a ``{`` is held back
    until the object resolves, and the matching closing fence is consumed
    after a suppressed call, so the panel never shows the empty wrapper.
    A fence around anything that is *not* a validated tool call streams
    untouched.

    An ``<invoke>`` block of Claude's native call syntax that opens a line
    is held from its ``<invoke name="`` to its ``</invoke>`` the same way;
    when it parses as a call it is dropped with all the text after it,
    which is the model imagining the call's result.

    Thinking tokens are never filtered: they are already displayed apart
    from the answer, and a tool call quoted inside reasoning is content.
    """

    def __init__(self, model: CLITextModel) -> None:
        """Capture *model*'s callbacks so they can be wrapped and restored.

        Args:
            model: The adapter whose stream is being filtered.
        """
        self._model = model
        self._token_callback = model.token_callback
        self._thinking_callback = model.thinking_callback
        self._in_thinking = False
        # Held text is kept in chunks and joined once, when it is let go:
        # appending each token to one string copies the whole block per token.
        self._pending: list[str] = []
        self._json: _JsonPrefix | None = None
        # A possible fence opener: its matched text, then the white space
        # that came after a whole opener, one chunk each.
        self._held_prefix: list[str] = []
        self._fence_open = ""
        self._eat_close = False
        # The possible closing fence so far: its backticks, and its chunks.
        self._close_ticks = 0
        self._close_buf: list[str] = []
        self._invoke: list[str] | None = None
        self._invoke_tail = ""
        self._line_blank = True
        self._invoke_done = False

    def __enter__(self) -> "_ToolCallFilteredStream":
        """Mark the turn as tool-bearing and install the filtering callbacks.

        The mark is what lets an adapter end the turn at the first complete
        ``tool_calls`` block, so that capability is reachable through the
        plain ``generate()`` contract instead of a widened signature only
        one adapter has.  It is set even when nobody is streaming, because
        the early stop matters regardless of who is watching.
        """
        self._model._tool_bearing_turn = True
        if self._token_callback is not None:
            self._model.token_callback = self._on_token
            self._model.thinking_callback = self._on_thinking
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """Release buffered text, restore the callbacks and clear the mark.

        The flush hands held text to the original token callback, which
        in production raises ``KeyboardInterrupt`` once the user has
        pressed Stop; the restoration must still happen, or the reused
        adapter keeps streaming through this dead filter and treats its
        next ordinary turn as tool-bearing.
        """
        try:
            self._flush()
        finally:
            self.restore()

    def restore(self) -> None:
        """Put the captured callbacks back on the adapter and clear the tool-bearing mark."""
        self._model.token_callback = self._token_callback
        self._model.thinking_callback = self._thinking_callback
        self._model._tool_bearing_turn = False

    def _emit(self, text: str) -> None:
        """Send *text* onward, if there is any and anyone is listening."""
        if text and self._token_callback is not None:
            self._token_callback(text)

    def _on_thinking(self, is_start: bool) -> None:
        """Track and forward the thinking bracket."""
        self._in_thinking = is_start
        if self._thinking_callback is not None:
            self._thinking_callback(is_start)

    def _on_token(self, token: str) -> None:
        """Forward a thinking token as-is, or filter a text token."""
        if self._in_thinking:
            self._emit(token)
        else:
            self._feed_invokes(token)

    def _feed_invokes(self, text: str) -> None:
        """Hold ``<invoke>`` blocks out of *text* and pass the rest to :meth:`_feed`.

        A trailing run that may still become ``<invoke name="`` waits in
        ``_invoke_tail`` for the next token.  An opener counts only at
        the start of a line, as in :func:`_parse_xml_tool_call`; a held
        block that does not parse as a call is fed on as text.
        """
        while text and not self._invoke_done:
            if self._invoke is not None:
                # The held chunks have no closer, so one ends in *text*:
                # only it and the 8 characters before it are searched.
                seam = "".join(self._invoke[-8:])[-8:]
                self._invoke.append(text)
                end = (seam + text).find("</invoke>")
                if end < 0:
                    return
                held = "".join(self._invoke)
                end += len(held) - len(seam) - len(text) + len("</invoke>")
                block, text = held[:end], held[end:]
                self._invoke = None
                self._invoke_done = bool(_parse_xml_tool_call(block))
                if not self._invoke_done:
                    self._feed_text(block)
                continue
            text, self._invoke_tail = self._invoke_tail + text, ""
            start = text.find(_XML_INVOKE_OPEN)
            if start < 0:
                keep = next(
                    (
                        n
                        for n in range(len(_XML_INVOKE_OPEN) - 1, 0, -1)
                        if text.endswith(_XML_INVOKE_OPEN[:n])
                    ),
                    0,
                )
                self._feed_text(text[: len(text) - keep])
                self._invoke_tail = text[len(text) - keep :]
                return
            self._feed_text(text[:start])
            if self._line_blank:
                self._invoke = []
                text = text[start:]
            else:
                self._feed_text(text[start])
                text = text[start + 1 :]

    def _feed_text(self, text: str) -> None:
        """Feed *text* to :meth:`_feed`, tracking whether its last line is blank so far."""
        line = text.rpartition("\n")
        if line[1]:
            self._line_blank = not line[2].strip()
        elif line[2].strip():
            self._line_blank = False
        self._feed(text)

    def _feed(self, text: str) -> None:
        """Emit the plain text of *text*, buffering any JSON object in it.

        A ``{`` opens a candidate that is held while :class:`_JsonPrefix`
        still accepts it and released by :meth:`_release` when it closes
        or when a character proves it prose; that character is then
        rescanned as plain text, after any held text :meth:`_reject`
        hands back.  Rescans and the closing-fence eater, armed whenever a
        fenced call is dropped (closed or inside a rejected wrapper),
        continue in this same loop (the rest of a chunk waits on
        ``resume`` while held text is rescanned), so a chunk with
        thousands of false candidates costs no recursion.
        """
        if self._eat_close:
            text = self._eat_closing_fence(text)
        resume: list[tuple[str, int]] = []
        start = index = 0
        while True:
            while index < len(text):
                char = text[index]
                if self._json is None:
                    if char == "{":
                        self._begin_object(text[start:index])
                        start = index
                        self._json = _JsonPrefix()
                        self._json.feed(char)
                elif not self._json.feed(char):
                    self._pending.append(text[start:index])
                    rescan = self._reject()
                    start = index
                    if rescan:
                        resume.append((text, index))
                        text, start, index = rescan, 0, 0
                    elif self._eat_close:
                        text = self._eat_closing_fence(text[index:])
                        start = index = 0
                    continue
                elif not self._json.open:
                    self._pending.append(text[start : index + 1])
                    self._release()
                    start = index + 1
                    if self._eat_close:
                        text = self._eat_closing_fence(text[start:])
                        start = index = 0
                        continue
                index += 1
            if self._json is None:
                self._hold_tail(text[start:])
            else:
                self._pending.append(text[start:])
            if not resume:
                return
            text, index = resume.pop()
            start = index

    def _begin_object(self, before: str) -> None:
        """Emit the text preceding a ``{``, holding back its fence opener.

        A fence opener directly against the brace may be the wrapper of a
        tool call, so it is parked in ``_fence_open`` until the object
        resolves; everything else streams immediately.

        Args:
            before: The depth-0 text between the previous emission point
                and the opening brace.
        """
        combined = "".join(self._held_prefix) + before
        self._held_prefix = []
        match = _FENCE_OPENER_RE.search(combined)
        if match:
            self._fence_open = match.group(0)
            combined = combined[: match.start()]
        else:
            self._fence_open = ""
        self._emit(combined)

    def _hold_tail(self, tail: str) -> None:
        """Emit depth-0 text, holding back a possible partial fence opener.

        The next chunk may complete the opener and its ``{``, so a
        trailing run that could still become a fence opener waits in
        ``_held_prefix`` instead of streaming; it is released the moment
        anything breaks the pattern, or by :meth:`_flush`.  White space
        after a whole opener only lengthens it, so it joins the held
        chunks without the opener being matched again.

        Args:
            tail: The depth-0 text ending the current chunk.
        """
        whole_opener = bool(self._held_prefix) and self._held_prefix[0].startswith("```")
        if whole_opener and not tail.strip(" \t\r\n"):
            self._held_prefix.append(tail)
            return
        combined = "".join(self._held_prefix) + tail
        match = _FENCE_PREFIX_RE.search(combined)
        self._held_prefix = [match.group(0)] if match else []
        self._emit(combined[: match.start()] if match else combined)

    def _eat_closing_fence(self, text: str) -> str:
        """Consume the closing fence of a suppressed fenced tool call.

        Args:
            text: The next chunk of depth-0 text.

        Returns:
            The text left over after the fence — empty while the fence is
            still being consumed, or everything buffered plus the rest of
            *text* when it turns out not to be a closing fence.
        """
        for index, char in enumerate(text):
            if self._close_ticks == 3:
                if char in " \t\r":
                    continue
                leftover = text[index + 1 :] if char == "\n" else text[index:]
            elif char == "`":
                self._close_ticks += 1
                continue
            elif self._close_ticks == 0 and char in " \t\r\n":
                continue
            else:
                leftover = "".join(self._close_buf) + text
            self._eat_close, self._close_ticks, self._close_buf = False, 0, []
            return leftover
        self._close_buf.append(text)
        return ""

    def _reject(self) -> str:
        """Release a candidate a character proved prose; return held text to rescan.

        The candidate may have read the brace of a real object as string
        text: ``Use {"x {"tool_calls": ...}`` holds ``{"x {"`` and fails at
        ``t``, and the post-turn parser, which tries every brace, still
        runs that call.  Such a brace can only sit in the candidate's
        latest string (any later key or value would have ruled it out
        first), so the held text from that string's first ``{`` on is
        scanned again and only the text before it is released.  The
        closing-fence eater is disarmed: what follows the released text
        is that brace, not a fence.

        Returns:
            The held text to scan again, ``""`` when there is none.
        """
        cut = self._json.string_brace if self._json is not None else None
        if cut is None:
            self._release()
            return ""
        held = "".join(self._pending)
        self._pending = [held[:cut]]
        self._release()
        self._eat_close = False
        return held[cut:]

    def _release(self) -> None:
        """Let go of the held candidate: drop a validated tool call, emit the rest.

        Called when the object closes, when a character proves the held
        text is not JSON, and at the end of the turn.  The held text is
        dropped only when it parse-validates as a tool call; malformed
        JSON and ordinary text that merely contains the substring
        ``tool_calls`` are emitted, so no ordinary text is ever
        swallowed.  A suppressed tool call takes its held fence opener
        with it and arms the closing-fence eater; anything else streams
        together with the opener that was held for it.
        """
        block, self._pending = "".join(self._pending), []
        fence, self._fence_open = self._fence_open, ""
        self._json = None
        if _parse_text_based_tool_calls(block):
            self._eat_close = bool(fence)
        else:
            self._emit(fence + block)

    def _flush(self) -> None:
        """Release text the turn ended in the middle of.

        A held possible fence opener is plain text once nothing follows
        it; the pending candidate goes through :meth:`_release`, which
        drops it only when it is a tool call — the early-stop path cuts
        the stream off exactly there.  A partially consumed closing fence
        belongs to the already-suppressed wrapper and is discarded with
        it.
        """
        invoke, self._invoke = self._invoke, None
        tail, self._invoke_tail = self._invoke_tail, ""
        if invoke is not None or tail:
            self._feed("".join(invoke or [tail]))
        held, self._held_prefix = "".join(self._held_prefix), []
        self._emit(held)
        self._release()
        self._eat_close, self._close_ticks, self._close_buf = False, 0, []


def _tool_summary_and_params(
    func: Callable[..., Any], name: str
) -> tuple[str, str, Mapping[str, inspect.Parameter]]:
    """Return the one-line summary, full docstring and parameters of a tool.

    The summary is the first docstring line, or ``Function <name>`` when
    *func* has no docstring; the docstring is ``""`` in that case.  This
    is the single reader of a tool's signature and docstring, shared by
    the OpenAI schema builder and the text-based tools prompt.  The
    parameters are the ones a call can name: ``*args`` and ``**kwargs``
    take no argument under their own name.

    Args:
        func: The tool function.
        name: The name to use in the fallback summary.

    Returns:
        ``(summary, docstring, parameters)``.
    """
    doc = inspect.getdoc(func) or ""
    summary = doc.split("\n")[0] if doc else f"Function {name}"
    parameters = {
        param_name: param
        for param_name, param in inspect.signature(func).parameters.items()
        if param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
    }
    return summary, doc, parameters


def _annotation_name(annotation: Any) -> str:
    """Return the name shown for a parameter annotation in the text tools prompt.

    A class shows its ``__name__``; anything else (a ``list[str]`` alias,
    or the verbatim string of a module under ``from __future__ import
    annotations``) shows its ``str``; an unannotated parameter is ``any``.
    """
    if annotation is inspect.Parameter.empty:
        return "any"
    # Not ``getattr(annotation, "__name__", ...)``: an alias forwards the
    # name of its origin (``list[str].__name__`` is ``"list"``).
    return annotation.__name__ if inspect.isclass(annotation) else str(annotation)


def _build_text_based_tools_prompt(function_map: dict[str, Callable[..., Any]]) -> str:
    """Build a text-based tools description for models without native function calling.

    Args:
        function_map: Dictionary mapping function names to callable functions.

    Returns:
        A formatted prompt string describing available tools and how to call them
        (those marked :func:`~kiss.core.tool_schema.unlisted` are left out),
        or an empty string when that leaves no tool to describe.
    """
    tools_desc = []
    for func_name, func in function_map.items():
        if is_unlisted(func):
            continue
        summary, _doc, parameters = _tool_summary_and_params(func, func_name)
        declared = declared_schema(func)
        if declared is not None:
            # A declared schema reaches this model as it reaches one that
            # takes native tool definitions: whole, nested constraints
            # (an inner object's required fields, enumerations, bounds) included.
            tools_desc.append(
                f"- **{func_name}**: {declared['description'] or summary}\n"
                f"  Parameters (JSON schema): {json.dumps(declared['parameters'])}"
            )
            continue
        params = [
            f"    - {param_name} ({_annotation_name(param.annotation)})"
            for param_name, param in parameters.items()
        ]
        params_str = "\n".join(params) if params else "    (no parameters)"
        tools_desc.append(f"- **{func_name}**: {summary}\n  Parameters:\n{params_str}")
    if not tools_desc:
        return ""

    return f"""
## Available Tools

To call a tool, output a JSON object in the following format:

```json
{{"tool_calls": [{{"name": "tool_name", "arguments": {{"arg1": "value1", "arg2": "value2"}}}}]}}
```

You can call multiple tools at once by including multiple objects in the tool_calls array.

### Tools:
{chr(10).join(tools_desc)}

CRITICAL RULES:
1. When you want to call a tool, output ONLY the JSON object with tool_calls.
2. STOP IMMEDIATELY after outputting the tool_calls JSON. Do NOT continue generating.
3. Do NOT predict, simulate, or hallucinate what the tool results will be.
4. The system will execute the tools and provide actual results in the next message.
5. When you have the final answer, call the `finish` tool with your result.
"""


# The first slice of a candidate :func:`_decode_candidate` decodes, and how
# close to a slice's end a failure may be one of the cut (a literal such as
# ``-Infinity`` is reported at its start).
_FIRST_DECODE_WINDOW = 256
_CUT_TOKEN_MARGIN = 16
# What a cut number may end in.
_NUMBER_CHARS = frozenset("0123456789.eE+-")
# ``json.loads(..., strict=False)`` builds a decoder per call.
_LENIENT_DECODER = json.JSONDecoder(strict=False)


def _decode_candidate(content: str, start: int, end: int) -> Any:
    """Return ``json.loads(content[start:end], strict=False)``, copying only what it reads.

    The candidate is decoded from a slice that doubles while the decode
    fails where a cut can make it fail: at the slice's end, in a string
    the cut left open, or on the digit limit of a number the cut may
    have ended early (``1111e-8999`` cut before its exponent).  The
    decoder reads the same text up to a failure inside a slice as it
    does in the whole candidate, so the result and the error position
    are the whole decode's; a cut slice never parses, the candidate's
    object closing only at *end*.

    Raises:
        json.JSONDecodeError: As the whole decode, with its position.
        ValueError: An integer past the decoder's digit limit.
        RecursionError: Nesting past the decoder's recursion limit.
    """
    size = _FIRST_DECODE_WINDOW
    while True:
        stop = min(end, start + size)
        try:
            return _LENIENT_DECODER.decode(content[start:stop])
        except json.JSONDecodeError as exc:
            cut = exc.pos >= stop - start - _CUT_TOKEN_MARGIN
            if stop == end or not (cut or exc.msg.startswith("Unterminated string")):
                raise
        except ValueError:
            if stop == end or content[stop - 1] not in _NUMBER_CHARS:
                raise
        size *= 2


def _brace_matches(content: str) -> dict[int, tuple[int, bool]]:
    """Pair every ``{`` in *content* with the ``}`` a scan started at it would find.

    A scan that starts at a ``{`` is outside any JSON string, so for a
    brace that a single left-to-right scan of the whole text sees *inside*
    a string, the answer is what the opposite string parity sees from
    there on.  Both parities are therefore tracked at once, each matching
    the braces it sees outside its strings on its own stack.  A backslash
    escapes the quote after it on both (JSON has that only inside
    strings; giving prose the same rule keeps the two parities exact
    complements).  Braces never affect the parity, so an escaped brace
    still counts for the parity that sees it outside a string: a ``\\{``
    in prose is a candidate like any other.

    Args:
        content: The text to scan.

    Returns:
        Mapping of the index of each matched ``{`` to ``(end, quoted)``:
        the index just past its ``}`` and whether the whole-text scan
        sees that ``{`` inside a string.  Two candidates with the same
        ``quoted`` flag see each other's text with the same string parity.
    """
    matches: dict[int, tuple[int, bool]] = {}
    stacks: tuple[list[int], list[int]] = ([], [])
    in_string = False
    escaped = False
    for index, char in enumerate(content):
        if char == "\\" and not escaped:
            escaped = True
            continue
        if char == '"':
            if not escaped:
                in_string = not in_string
        elif char == "{":
            stacks[in_string].append(index)
        elif char == "}" and stacks[in_string]:
            matches[stacks[in_string].pop()] = (index + 1, in_string)
        escaped = False
    return matches


def _iter_balanced_json_objects(
    content: str,
) -> "list[tuple[int, int, Any]]":
    """Find every balanced ``{...}`` substring that parses as valid JSON.

    Every ``{`` is a candidate whose span runs to the ``}`` a scan started
    at that brace pairs it with (see :func:`_brace_matches`), and the
    candidates are taken in text order: one that parses is reported and
    swallows the candidates inside it, one that does not is left out, so
    a stray ``{`` in prose, an unclosed quote or an object that is not
    JSON never hides a later object.  Nested objects, arrays and braces
    inside string values are handled by the pairing.

    A candidate that fails to decode has a valid prefix up to the error
    position: every object the decoder passed in that prefix is valid and
    is reported when its turn comes, while a candidate that starts in the
    prefix and reaches past the error is decoded along the same path and
    fails at the same place, so it is skipped without a decode.  That
    keeps deeply nested malformed text at one decode per failure instead
    of one per nesting level.  The shortcut applies only to candidates
    that see the failed one's text with the same string parity; one that
    starts inside one of its strings is a different text and is tried.

    Each candidate is decoded through :func:`_decode_candidate`, which
    copies no more of its text than the decoder reads: a run of nested
    candidates that each fail at once is then linear, not one copy of
    the rest of the text per candidate.

    Args:
        content: The text to scan.

    Returns:
        A list of ``(start, end_exclusive, parsed)`` tuples in left-to-right
        order, one per successfully parsed top-level balanced object.
    """
    matches = _brace_matches(content)
    results: list[tuple[int, int, Any]] = []
    skip_to = 0
    failed_at = [0, 0]
    for start in sorted(matches):
        end, quoted = matches[start]
        if start < skip_to or (start < failed_at[quoted] < end):
            continue
        try:
            parsed = _decode_candidate(content, start, end)
        except json.JSONDecodeError as exc:
            failed_at[quoted] = start + exc.pos
            continue
        except ValueError:
            # The decoder's integer digit limit: not JSON it can decode,
            # and no error position to shortcut the candidates inside.
            continue
        except RecursionError:
            # Nested deeper than the parser can follow (tens of thousands
            # of levels).  The candidates inside are nearly as deep and
            # each costs a walk to the recursion limit, so they are
            # skipped with it.
            skip_to = end
            continue
        results.append((start, end, parsed))
        skip_to = end
    return results


def _iter_tool_calls_lists(obj: Any) -> "list[list[dict[str, Any]]]":
    """Collect the calls of every ``tool_calls`` list inside *obj*.

    Walks dicts and lists looking for any ``"tool_calls"`` key whose value
    is a list.  This supports both top-level ``{"tool_calls": [...]}``
    objects and tool_calls nested inside an outer wrapper such as
    ``{"outer": {"tool_calls": [...]}}``.  A recognised list is not
    walked into: the calls' ``arguments`` are data, and a document that
    looks like an envelope passed as an argument must not become an
    extra call.  The walk keeps its own stack: ``json.loads`` accepts
    nesting far deeper than the interpreter's recursion limit.

    An entry whose ``name`` is not a string is not a call, and a list
    with no call in it is not collected: this walk is the one judgement
    of whether a JSON object carries a call, shared by the parser
    (:func:`_parse_text_based_tool_calls`), the JSON precedence over a
    native ``<invoke>`` block (:func:`_has_json_call`) and the Claude
    Code early stop, so an empty or invalid envelope neither silences
    the invoke after it nor ends the turn as a call.

    Args:
        obj: A parsed JSON value (dict, list, scalar).

    Returns:
        The calls of each ``tool_calls`` list that holds one, in
        encounter order (depth first, a dict's own list before the ones
        nested in its other values).
    """
    out: list[list[dict[str, Any]]] = []
    stack = [obj]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            tcs = node.get("tool_calls")
            if isinstance(tcs, list):
                calls = [
                    tc for tc in tcs if isinstance(tc, dict) and isinstance(tc.get("name"), str)
                ]
                if calls:
                    out.append(calls)
                stack.extend(reversed([v for k, v in node.items() if k != "tool_calls"]))
            else:
                stack.extend(reversed(node.values()))
        elif isinstance(node, list):
            stack.extend(reversed(node))
    return out


def _parse_text_based_tool_calls(content: str) -> list[dict[str, Any]]:
    """Parse tool calls from text-based model output.

    Uses a brace-balanced JSON scanner (see
    :func:`_iter_balanced_json_objects`) to find every valid JSON object in
    *content*, then collects every nested ``tool_calls`` list.  Duplicates
    (same ``name`` + same ``arguments``) are removed so a single logical
    call emitted multiple times collapses to one entry.  An entry whose
    ``name`` is not a string is not a call.

    This robustly handles reasoning models (e.g. ``cc/opus``) that:

    - emit bare ``{"tool_calls": [...]}`` JSON without code fences,
    - include arguments containing nested objects, arrays, or strings with
      ``[]``/``{}`` characters (e.g. markdown links inside a finish summary),
    - emit several distinct ``tool_calls`` blocks in one response.

    When no JSON call comes before it, the first ``<invoke name="...">``
    block of Claude's native tool-call syntax that opens a line is the
    only call (see :func:`_parse_xml_tool_call`): Claude models driven
    through ``claude --tools ""`` fall back to it despite the JSON
    instructions, and then write invoke after invoke with no results in
    between, so only the first one is a call the model made knowingly.

    Args:
        content: The text content to parse for tool calls.

    Returns:
        A list of function call dictionaries, each containing ``id``,
        ``name``, and ``arguments`` keys.  Returns an empty list if no
        valid tool calls are found.
    """
    function_calls = _parse_xml_tool_call(content)
    if function_calls:
        return function_calls
    seen: set[str] = set()

    for _start, _end, parsed in _iter_balanced_json_objects(content):
        for tcs in _iter_tool_calls_lists(parsed):
            for tc in tcs:
                arguments = tc.get("arguments", {})
                try:
                    written = _written_call(tc["name"], arguments)
                except RecursionError:
                    # Arguments nested deeper than json.dumps can follow
                    # could not be recorded in the conversation either.
                    continue
                if written in seen:
                    continue
                seen.add(written)
                function_calls.append(
                    {"id": _new_call_id(written), "name": tc["name"], "arguments": arguments}
                )

    return function_calls


# Claude's native tool-call syntax, which a Claude model may emit as
# plain text when the CLI exposes no tools: one ``<invoke>`` block that
# opens a line, holding one ``<parameter>`` element per argument.
_XML_INVOKE_OPEN = '<invoke name="'
_XML_INVOKE_OPENER_RE = re.compile(r'^[ \t]*<invoke name="', re.MULTILINE)
_XML_INVOKE_RE = re.compile(
    r'^[ \t]*<invoke name="([^"]+)">(.*?)</invoke>', re.MULTILINE | re.DOTALL
)
_XML_PARAMETER_RE = re.compile(r'<parameter name="([^"]+)">(.*?)</parameter>', re.DOTALL)


def _end_of_last(closer: str, text: str) -> int:
    """Return the offset just past the last *closer* in *text*, 0 when it has none.

    The bound of a search for blocks that end in *closer*: none ends
    past it, and without the bound every opener there scans the rest of
    the text for a closer that is not there (a model looping on an
    unclosed block: 18 s for 8,000 openers).
    """
    end = text.rfind(closer)
    return end + len(closer) if end >= 0 else 0


def _parse_xml_tool_call(content: str) -> list[dict[str, Any]]:
    """Parse the first ``<invoke>`` block of *content* as a tool call.

    The arguments are the raw parameter texts;
    :meth:`CLITextModel._decode_text_arguments` turns the ones the tool
    does not declare as strings into JSON values.

    Args:
        content: The text content to parse.

    Returns:
        A one-element list with the call (``id``, ``name``, ``arguments``),
        or an empty list when *content* has no complete ``<invoke>`` block.
    """
    match = _first_invoke(content)
    if match is None:
        return []
    body = match.group(2)
    name = match.group(1)
    arguments = dict(_XML_PARAMETER_RE.findall(body, 0, _end_of_last("</parameter>", body)))
    return [{"id": text_call_id(name, arguments), "name": name, "arguments": arguments}]


def _first_invoke(content: str) -> re.Match[str] | None:
    """Return the first complete ``<invoke>`` block of *content* that is a call.

    It is not one when a JSON ``tool_calls`` block comes before it: the
    JSON call is the model's, and the invoke is text after it.

    Args:
        content: The text content to search.
    """
    match = _XML_INVOKE_RE.search(content, 0, _end_of_last("</invoke>", content))
    if match is None or _has_json_call(content[: match.start()]):
        return None
    return match


def _has_json_call(content: str) -> bool:
    """Return whether *content* holds a JSON ``tool_calls`` block with a call in it."""
    return any(
        _iter_tool_calls_lists(parsed)
        for _start, _end, parsed in _iter_balanced_json_objects(content)
    )


def _inside_invoke(content: str) -> bool:
    """Return whether *content* ends inside an ``<invoke>`` block that may become the call.

    A JSON call streamed inside the block is one of its arguments, so
    the stream must not stop there.

    Args:
        content: The streamed text so far.
    """
    opener = _XML_INVOKE_OPENER_RE.search(content)
    return (
        opener is not None
        and "</invoke>" not in content[opener.end() :]
        and not _has_json_call(content[: opener.start()])
    )


def _xml_tool_call_end(content: str) -> int:
    """Return the end of the first ``<invoke>`` call of *content*, or ``-1``.

    Args:
        content: The streamed text so far.
    """
    match = _first_invoke(content)
    return match.end() if match else -1


def render_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Render a tool call as the Python-style invocation an agent's trajectory records.

    Args:
        name: The tool's name.
        arguments: The call's keyword arguments.

    Returns:
        The call as ``name(key=value, ...)`` in a ``python`` code fence,
        each value in its ``repr`` form.
    """
    args_str = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
    return f"```python\n{name}({args_str})\n```"
