# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Telegram poll_messages cursor contract — no mocks.

Runs a real local HTTP server standing in for the Telegram Bot API
(the same pattern as ``test_typing_telegram.py``), points the backend's
``_api_base`` at it, and asserts the exact ``getUpdates`` request that
``poll_messages`` emits plus the cursor it returns:

- ``oldest="0"`` sends no offset (fresh backend) and returns
  ``str(highest update_id + 1)``;
- a digit-string ``oldest`` is sent as the ``getUpdates`` offset;
- no updates -> cursor returned unchanged;
- server error / unreachable host -> ``([], oldest)`` without raising;
- a batch that cannot be read confirms none of its updates;
- two gateways that each watch one chat of the same bot both get their
  messages, each once, whichever of them fetched the update.
"""

from __future__ import annotations

import json
import logging
import threading
from functools import partial
from typing import Any

import pytest

from kiss.agents.third_party_agents._account_inbox import sign_in_id
from kiss.agents.third_party_agents._channel_agent_utils import (
    default_channel_state,
    derive_state_path,
    save_channel_state,
)
from kiss.agents.third_party_agents.telegram.telegram_sea import (
    _MAX_PARKED,
    TelegramAgent,
    TelegramChannelBackend,
    _config,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import tools_by_name
from kiss.tests.agents.third_party_agents.telegram_bot_api import (
    TOKEN,
    BotApiServer,
    configured_backend,
)
from kiss.tests.agents.third_party_agents.telegram_bot_api import (
    telegram_backend as telegram_backend,
)
from kiss.tests.agents.third_party_agents.telegram_bot_api import (
    telegram_receiver as telegram_receiver,
)
from kiss.tests.server.pause import Pause, on_thread

pytestmark = pytest.mark.usefixtures("isolated_kiss_home")


def _update(update_id: int, chat_id: int, message_id: int, text: str) -> dict[str, Any]:
    """Build a minimal Telegram ``getUpdates`` result entry."""
    return {
        "update_id": update_id,
        "message": {
            "message_id": message_id,
            "date": 1700000000,
            "text": text,
            "chat": {"id": chat_id},
            "from": {"id": 777},
        },
    }


def _message(message_id: int, text: str) -> dict[str, str]:
    """Return what a poll hands on for an update of :func:`_update` in chat 42."""
    return {
        "ts": str(message_id),
        "date": "1700000000.0",
        "user": "777",
        "text": text,
        "message_id": str(message_id),
        "chat_id": "42",
    }


def test_oldest_zero_sends_no_offset_and_returns_next_cursor(
    receiver: BotApiServer, backend: TelegramChannelBackend
) -> None:
    """oldest='0' on a fresh backend omits offset; cursor = highest update_id + 1."""
    receiver.updates = [
        _update(100, 42, 1, "hello"),
        _update(101, 42, 2, "world"),
    ]
    messages, new_cursor = backend.poll_messages("42", "0", limit=10)
    assert len(receiver.requests) == 1
    request = receiver.requests[0]
    assert request["path"] == f"/bot{TOKEN}/getUpdates"
    assert "offset" not in request["json"]
    assert new_cursor == "102"
    assert [m["text"] for m in messages] == ["hello", "world"]
    assert messages[0] == {
        "ts": "1",
        "date": "1700000000.0",
        "user": "777",
        "text": "hello",
        "message_id": "1",
        "chat_id": "42",
    }


def test_numeric_oldest_is_sent_as_offset(
    receiver: BotApiServer, backend: TelegramChannelBackend
) -> None:
    """oldest='42' is forwarded as offset=42 in the getUpdates request."""
    receiver.updates = [_update(42, 7, 5, "resumed")]
    messages, new_cursor = backend.poll_messages("", "42", limit=10)
    assert len(receiver.requests) == 1
    assert receiver.requests[0]["json"]["offset"] == 42
    assert new_cursor == "43"
    assert [m["text"] for m in messages] == ["resumed"]


def test_no_updates_returns_cursor_unchanged(
    receiver: BotApiServer, backend: TelegramChannelBackend
) -> None:
    """When Telegram returns no updates, the passed-in cursor comes back verbatim."""
    receiver.updates = []
    messages, new_cursor = backend.poll_messages("42", "42", limit=10)
    assert messages == []
    assert new_cursor == "42"
    assert receiver.requests[0]["json"]["offset"] == 42


def test_server_error_returns_empty_and_cursor_without_raising(
    receiver: BotApiServer, backend: TelegramChannelBackend
) -> None:
    """An HTTP 500 from the Bot API yields ([], oldest) and never raises."""
    receiver.response_status = 500
    messages, new_cursor = backend.poll_messages("42", "42", limit=10)
    assert messages == []
    assert new_cursor == "42"


def test_unreachable_server_returns_empty_and_cursor_without_raising(
    refusing_port: int,
) -> None:
    """An unreachable API host (refused port) yields ([], oldest) and never raises."""
    _config.save({"bot_token": TOKEN})
    backend = TelegramChannelBackend()
    backend._api_base = f"http://127.0.0.1:{refusing_port}"
    messages, new_cursor = backend.poll_messages("42", "7", limit=10)
    assert messages == []
    assert new_cursor == "7"


def test_process_local_cursor_stays_monotonic_with_stale_oldest(
    receiver: BotApiServer, backend: TelegramChannelBackend
) -> None:
    """A stale numeric oldest never rewinds past the in-process _last_update_id."""
    receiver.updates = [_update(200, 42, 9, "first")]
    _, first_cursor = backend.poll_messages("42", "0", limit=10)
    assert first_cursor == "201"
    receiver.updates = []
    receiver.requests.clear()
    _, second_cursor = backend.poll_messages("42", "5", limit=10)
    assert receiver.requests[0]["json"]["offset"] == 201
    assert second_cursor == "5"


def test_non_numeric_oldest_uses_legacy_behavior(
    receiver: BotApiServer, backend: TelegramChannelBackend
) -> None:
    """A non-numeric oldest is ignored for the offset and returned on failure paths."""
    receiver.updates = []
    messages, new_cursor = backend.poll_messages("42", "not-a-number", limit=10)
    assert messages == []
    assert new_cursor == "not-a-number"
    assert "offset" not in receiver.requests[0]["json"]


def test_channel_filter_still_confirms_all_updates(
    receiver: BotApiServer, backend: TelegramChannelBackend
) -> None:
    """Updates for other chats are filtered out but still advance the cursor."""
    receiver.updates = [
        _update(300, 42, 1, "mine"),
        _update(301, 99, 2, "other-chat"),
    ]
    messages, new_cursor = backend.poll_messages("42", "0", limit=10)
    assert [m["text"] for m in messages] == ["mine"]
    assert new_cursor == "302"


def test_unreadable_batch_confirms_none_of_its_updates(
    receiver: BotApiServer, backend: TelegramChannelBackend
) -> None:
    """A batch with a malformed update is asked for again, from its first update.

    The first update used to be noted as seen before the second one
    failed, so the next request of the same backend confirmed it away.
    """
    malformed = _update(11, 42, 2, "no chat")
    del malformed["message"]["chat"]
    receiver.updates = [_update(10, 42, 1, "first"), malformed]
    assert backend.poll_messages("42", "10", limit=10) == ([], "10")
    receiver.updates = [_update(10, 42, 1, "first"), _update(11, 42, 2, "second")]
    messages, cursor = backend.poll_messages("42", "10", limit=10)
    assert [r["json"]["offset"] for r in receiver.requests] == [10, 10]
    assert ([m["text"] for m in messages], cursor) == (["first", "second"], "12")


def _tick(receiver: BotApiServer, chat: str, cursor: str, limit: int = 10) -> tuple[list[str], str]:
    """Poll *chat* the way one gateway tick does, with a fresh backend; return (texts, cursor)."""
    messages, new_cursor = configured_backend(receiver).poll_messages(chat, cursor, limit=limit)
    return [m["text"] for m in messages], new_cursor


def test_two_chat_gateways_share_the_bots_updates(receiver: BotApiServer) -> None:
    """The gateway of chat 99 gets its message although the gateway of chat 42 fetched it.

    Telegram drops an update once any request names a higher offset.
    The gateway of chat 42 moved its cursor past the update of chat 99,
    its next tick confirmed that away, and the other gateway never saw it.
    """
    receiver.confirms = True
    receiver.updates = [_update(10, 99, 1, "for 99"), _update(11, 42, 2, "for 42")]
    assert _tick(receiver, "42", "0") == (["for 42"], "12")
    assert _tick(receiver, "42", "12") == ([], "12")  # confirms both updates away
    assert receiver.updates == []
    assert _tick(receiver, "99", "0") == (["for 99"], "11")
    assert _tick(receiver, "99", "11") == ([], "11")  # handled: no longer kept
    assert _tick(receiver, "42", "12") == ([], "12")
    assert not _config.account_path("inbox.json").exists()


def test_a_poll_hands_on_no_more_than_its_limit_of_kept_messages(receiver: BotApiServer) -> None:
    """Kept messages are handed on a batch at a time, the cursor stopping behind each batch."""
    receiver.confirms = True
    receiver.updates = [_update(n, 99, n, str(n)) for n in range(1, 7)]
    assert _tick(receiver, "42", "0") == ([], "7")
    assert _tick(receiver, "42", "7") == ([], "7")  # confirms the six away
    assert receiver.updates == []
    cursor, batches = "0", []
    for _ in range(4):
        texts, cursor = _tick(receiver, "99", cursor, limit=2)
        batches.append(texts)
    assert (batches, cursor) == ([["1", "2"], ["3", "4"], ["5", "6"], []], "7")
    assert not _config.account_path("inbox.json").exists()


def test_at_the_cap_the_messages_of_chats_no_gateway_watches_go_first(
    receiver: BotApiServer, caplog: pytest.LogCaptureFixture
) -> None:
    """A chat nobody polls cannot push out what a gateway has yet to ask for; a loss is logged.

    The inbox is bounded (a bot is written to by chats no gateway
    watches).  Its cap used to take the oldest messages whatever their
    chat: the one kept for the gateway of chat 99 went once chat 7,
    which no gateway watches, had filled the inbox.
    """
    receiver.confirms = True
    _config.save({"bot_token": TOKEN})
    save_channel_state(
        derive_state_path(TelegramAgent, "Telegram", "default", "99"), default_channel_state()
    )
    inbox = _config.account_path("inbox.json")
    noise = [{"chat_id": "7", "update_id": n, "text": "noise"} for n in range(1, _MAX_PARKED)]
    inbox.write_text(json.dumps([{"chat_id": "99", "update_id": 0, "text": "kept for 99"}, *noise]))
    receiver.updates = [_update(5000, 8, 1, "more noise"), _update(5001, 99, 2, "new for 99")]
    with caplog.at_level(logging.WARNING):
        assert _tick(receiver, "42", "0") == ([], "5002")
    kept = json.loads(inbox.read_text())
    assert [m["update_id"] for m in kept[:2] + kept[-2:]] == [0, 3, 5000, 5001]
    assert len(kept) == _MAX_PARKED
    assert "Dropping the 2 oldest message(s)" in caplog.text
    assert "0 of them of chats a gateway watches" in caplog.text
    assert _tick(receiver, "99", "0") == (["kept for 99", "new for 99"], "5002")
    # With nothing but what gateways watch in it, the oldest of that goes.
    watched = [{"chat_id": "99", "update_id": n, "text": "for 99"} for n in range(_MAX_PARKED)]
    inbox.write_text(json.dumps(watched))
    receiver.updates = [_update(6000, 99, 3, "newest for 99")]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _tick(receiver, "42", "5002") == ([], "6001")
    kept = json.loads(inbox.read_text())
    assert (len(kept), kept[0]["update_id"], kept[-1]["text"]) == (_MAX_PARKED, 1, "newest for 99")
    assert "1 of them of chats a gateway watches" in caplog.text


def test_kept_messages_do_not_outlive_the_bots_sign_in(receiver: BotApiServer) -> None:
    """A clear and the sign-in of another bot remove the kept messages; the same bot keeps them."""
    receiver.confirms = True
    agent = TelegramAgent()
    agent._backend._api_base = receiver.base_url
    tools = tools_by_name(agent)
    for sign_in, kept in (
        (partial(tools["authenticate_telegram"], TOKEN), True),
        (partial(tools["authenticate_telegram"], "999:another-bot"), False),
        (tools["clear_telegram_auth"], False),
    ):
        receiver.updates = [_update(10, 99, 1, "for 99 of the first bot")]
        assert _tick(receiver, "42", "0") == ([], "11")  # keeps it, signed in with TOKEN
        sign_in()
        assert _config.account_path("inbox.json").exists() is kept


def test_a_tick_of_the_replaced_bot_leaves_the_new_bots_inbox_alone(receiver: BotApiServer) -> None:
    """A backend wired for a bot that was replaced since neither keeps nor takes a message.

    Its poll kept what it had fetched for other chats in the inbox of
    the bot that replaced its own, and took that bot's kept messages.
    """
    receiver.confirms = True
    agent = TelegramAgent()
    agent._backend._api_base = receiver.base_url
    tools = tools_by_name(agent)
    tools["authenticate_telegram"](TOKEN)
    stale = TelegramChannelBackend()
    stale._api_base = receiver.base_url
    assert stale.connect() is True
    tools["authenticate_telegram"]("999:another-bot")
    inbox = _config.account_path("inbox.json")
    of_the_new_bot = [{"chat_id": "42", "update_id": 5, "text": "of the new bot"}]
    inbox.write_text(json.dumps(of_the_new_bot))
    receiver.updates = [_update(10, 99, 1, "for 99 of the first bot")]
    assert stale.poll_messages("42", "0") == ([], "0")
    assert json.loads(inbox.read_text()) == of_the_new_bot


def test_a_replacing_bot_is_asked_without_the_earlier_bots_offset(receiver: BotApiServer) -> None:
    """The updates of a bot that replaced another are handed on, from its first one.

    Update ids count per bot.  The cursor and the process-local offset
    of the earlier bot used to be sent for the new one: Telegram dropped
    every update of the new bot below them, unseen.
    """
    receiver.confirms = True
    agent = TelegramAgent()
    agent._backend._api_base = receiver.base_url
    tools = tools_by_name(agent)
    tools["authenticate_telegram"](TOKEN)
    first = sign_in_id(_config)
    receiver.updates = [_update(900, 42, 1, "of the first bot")]
    assert agent._backend.poll_messages("42", "0") == (
        [_message(1, "of the first bot")],
        f"901@{first}",
    )
    tools["authenticate_telegram"]("999:another-bot")
    sign_in = sign_in_id(_config)
    assert sign_in not in ("", first)
    receiver.updates = [_update(1, 42, 2, "of the new bot")]
    for stale in ("901", f"901@{first}"):  # the next tick, with a cursor of the first bot
        gateway = TelegramChannelBackend()
        gateway._api_base = receiver.base_url
        assert gateway.connect() is True
        expected = ([_message(2, "of the new bot")], f"2@{sign_in}")
        assert gateway.poll_messages("42", stale) == expected
        assert "offset" not in receiver.requests[-1]["json"]
    receiver.updates = [_update(1, 42, 2, "of the new bot"), _update(2, 42, 3, "next")]
    assert gateway.poll_messages("42", f"2@{sign_in}") == ([_message(3, "next")], f"3@{sign_in}")
    assert receiver.requests[-1]["json"]["offset"] == 2
    # The agent's own backend forgets the first bot's offset too.
    receiver.updates = [_update(1, 42, 2, "of the new bot")]
    assert agent._backend.poll_messages("42", "0") == (
        [_message(2, "of the new bot")],
        f"2@{sign_in}",
    )
    assert "offset" not in receiver.requests[-1]["json"]


def test_a_replacement_during_a_gateway_connect_leaves_token_and_sign_in_paired(
    receiver: BotApiServer,
) -> None:
    """A gateway's bot token is the one of the sign-in id it records.

    The gateway read the id, then the token: a replacement landing
    between the two left the new bot's token under the earlier id, so
    the earlier bot's cursor was sent to the new bot.  The connect is
    held where it reads the token while the replacement lands.
    """
    agent = TelegramAgent()
    agent._backend._api_base = receiver.base_url
    tools = tools_by_name(agent)
    tools["authenticate_telegram"](TOKEN)
    first = sign_in_id(_config)
    gateway = TelegramChannelBackend()
    gateway._api_base = receiver.base_url
    connecting = threading.Thread(target=gateway.connect)
    replacing = threading.Thread(target=tools["authenticate_telegram"], args=("999:another-bot",))
    with Pause(type(_config).load.__code__, partial(on_thread, connecting)) as hold:
        connecting.start()
        assert hold.paused.wait(10)
        replacing.start()
        replacing.join(10)
        hold.release()
        connecting.join(10)
    assert sign_in_id(_config) != first
    assert (gateway._bot.token, gateway._sign_in) == ("999:another-bot", sign_in_id(_config))


def test_overlapping_gateways_deliver_each_update_once(receiver: BotApiServer) -> None:
    """Two gateways that fetch the same updates before either confirms hand each on once."""
    receiver.confirms = True
    receiver.updates = [_update(10, 99, 1, "for 99"), _update(11, 42, 2, "for 42")]
    assert _tick(receiver, "42", "0") == (["for 42"], "12")
    assert _tick(receiver, "99", "0") == (["for 99"], "12")  # fetched and kept: once
    # A tick that failed keeps its cursor: the message kept for it is handed on again.
    assert _tick(receiver, "42", "0") == (["for 42"], "12")
    assert _tick(receiver, "42", "12") == ([], "12")
    assert _tick(receiver, "99", "12") == ([], "12")
    assert not _config.account_path("inbox.json").exists()


def test_kept_messages_wait_while_telegram_holds_unfetched_updates(receiver: BotApiServer) -> None:
    """A cursor never passes an update its gateway has not fetched.

    The gateway of chat 99 fetches everything and keeps the two messages
    of chat 42.  The gateway of chat 42 fetches one update a tick: it
    hands on a kept message only once it has fetched up to it, so its
    next offset confirms nothing it has not seen.
    """
    receiver.confirms = True
    receiver.updates = [
        _update(25, 99, 1, "a"),
        _update(26, 42, 2, "b"),
        _update(27, 42, 3, "c"),
        _update(28, 99, 4, "d"),
    ]
    assert _tick(receiver, "99", "0") == (["a", "d"], "29")
    ticks = []
    cursor = "0"
    for _ in range(5):
        texts, cursor = _tick(receiver, "42", cursor, limit=1)
        ticks.append((texts, cursor))
    assert ticks == [([], "26"), (["b"], "27"), (["c"], "28"), ([], "29"), ([], "29")]
    assert receiver.updates == []


def test_get_updates_tool_cuts_a_long_result_between_updates(
    receiver: BotApiServer, backend: TelegramChannelBackend
) -> None:
    """The tool's result stays JSON; it used to be cut at 8000 characters, inside a value."""
    receiver.updates = [_update(at, 42, at, "é" * 300) for at in range(100)]
    assert backend.connect() is True
    text = backend.get_updates(limit=100)
    result = json.loads(text)
    kept = len(result["updates"])
    assert len(text) <= 8000 and 0 < kept < 100 and result["truncated"] is True
    assert [u["update_id"] for u in result["updates"]] == list(range(kept))
    assert {u["text"] for u in result["updates"]} == {"é" * 300}
