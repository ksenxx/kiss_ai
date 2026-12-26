# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Builder of the Claude Code CLI ``stream-json`` lines the cc model tests feed it."""

from typing import Any


def _stream_event(event: dict[str, Any]) -> dict[str, Any]:
    return {"type": "stream_event", "event": event}


def _delta(delta: dict[str, Any]) -> dict[str, Any]:
    return _stream_event({"type": "content_block_delta", "delta": delta})


def cc_stream_events(
    texts: list[str],
    thinking: list[str] | None = None,
    signature: str = "",
    usage: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Build the events of one Claude Code turn: an optional thinking block, then text.

    Args:
        texts: The ``text_delta`` chunks of the text block; the final
            ``result`` event carries their concatenation.
        thinking: The ``thinking_delta`` chunks of a leading thinking
            block; ``None`` leaves the block out, ``[]`` (with a
            *signature*) sends a block with no visible thoughts, as
            Opus does.
        signature: The ``signature_delta`` closing the thinking block,
            or ``""`` for none.
        usage: The ``usage`` of the ``result`` event (``{}`` when omitted).

    Returns:
        The decoded stream lines, ending with the ``result`` event.
    """
    events: list[dict[str, Any]] = []
    if thinking is not None:
        events.append(_stream_event({
            "type": "content_block_start",
            "content_block": {"type": "thinking", "thinking": ""},
        }))
        events += [_delta({"type": "thinking_delta", "thinking": t}) for t in thinking]
        if signature:
            events.append(_delta({"type": "signature_delta", "signature": signature}))
        events.append(_stream_event({"type": "content_block_stop"}))
    events.append(_stream_event({
        "type": "content_block_start",
        "content_block": {"type": "text", "text": ""},
    }))
    events += [_delta({"type": "text_delta", "text": t}) for t in texts]
    events.append(_stream_event({"type": "content_block_stop"}))
    events.append({"type": "result", "result": "".join(texts), "usage": usage or {}})
    return events
