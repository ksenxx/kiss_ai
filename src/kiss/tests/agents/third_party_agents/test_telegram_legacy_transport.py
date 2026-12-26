# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for the Telegram agent's legacy (non-Muse) transport.

The legacy path used to import ``python-telegram-bot``'s sync ``Bot``,
which no longer exists in any version that runs on Python 3.14 and is
not a project dependency.  These tests drive the whole legacy flow
(``authenticate_telegram`` -> config file -> fresh ``TelegramAgent`` ->
``connect``/``check_telegram_auth``/``_make_backend``) against a local
HTTP emulator of the Bot API, with ``KISS_HOME`` pointed at a temp dir.

Not covered here: the Muse branch of ``_TelegramBot`` (``session is
None``), which needs the Muse daemon; that daemon requires
``socket.SO_PEERCRED`` (Linux) and cannot run on macOS, so the branch
is unreachable in this environment without a test double.  On Linux it
is covered end to end by the ``muse_env`` tests in
``test_muse_auth_tokenx.py`` (a real daemon plus the same kind of Bot
API emulator).

Legacy auth (``KISS_MUSE_AUTH=0``) is pinned for every test process by
``tests/conftest.py``; ``isolated_kiss_home`` puts the config under a
temp ``KISS_HOME``.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from kiss.agents.third_party_agents.telegram.telegram_sea import (
    TelegramAgent,
    TelegramChannelBackend,
    _config,
    _make_backend,
    _TelegramBot,
)
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools
from kiss.tests.agents.third_party_agents.telegram_bot_api import BotApiServer, serve_bot_api
from kiss.tests.conftest import IS_WINDOWS

VALID_TOKEN = "123456:VALID-TOKEN"


@pytest.fixture
def api() -> Iterator[BotApiServer]:
    """Run the Bot API emulator for one test, accepting only ``VALID_TOKEN``."""
    for server in serve_bot_api():
        server.expected_token = VALID_TOKEN
        yield server


def test_authenticate_then_check_and_persist(
    isolated_kiss_home: Path, api: BotApiServer
) -> None:
    """A valid token is validated over HTTP, saved with mode 0600 and reusable."""
    agent = TelegramAgent()
    agent._backend._api_base = api.base_url
    tools = auth_tools(agent)
    assert tools["check_telegram_auth"]().startswith("Not authenticated with Telegram")

    result = json.loads(tools["authenticate_telegram"](f"  {VALID_TOKEN}  "))
    assert result == {
        "ok": True,
        "message": "Telegram token saved and validated.",
        "username": "emu_bot",
        "id": 123456,
    }
    assert json.loads(tools["check_telegram_auth"]()) == {
        "ok": True,
        "username": "emu_bot",
        "first_name": "Emu",
        "id": 123456,
    }

    config_path = isolated_kiss_home / "third_party_agents" / "telegram" / "config.json"
    assert _config.path == config_path
    assert json.loads(config_path.read_text()) == {"bot_token": VALID_TOKEN}
    # NTFS has no POSIX mode bits: chmod(0o600) is a no-op there.
    assert IS_WINDOWS or (config_path.stat().st_mode & 0o777) == 0o600

    # Legacy mode puts the real token in the URL and sends no bearer header.
    get_me = api.requests[0]
    assert get_me["token"] == VALID_TOKEN
    assert "authorization" not in get_me["headers"]

    # A fresh agent (what a kiss-web restart does) picks the token up from disk.
    fresh = TelegramAgent()
    assert fresh._is_authenticated()
    assert isinstance(fresh._backend._bot, _TelegramBot)
    fresh._backend._api_base = api.base_url
    assert fresh._backend.connect() is True
    assert fresh._backend._connection_info == "Authenticated as @emu_bot"
    assert fresh._backend._bot_token() == VALID_TOKEN
    assert fresh._backend._request_headers() == {}

    backend = _make_backend()
    assert isinstance(backend._bot, _TelegramBot)
    assert backend._bot.token == VALID_TOKEN

    assert tools["clear_telegram_auth"]() == "Telegram authentication cleared."
    assert not config_path.exists()
    assert not TelegramAgent()._is_authenticated()


def test_authenticate_rejects_bad_or_empty_token(
    isolated_kiss_home: Path, api: BotApiServer
) -> None:
    """A rejected token is reported as an error and nothing is written."""
    agent = TelegramAgent()
    agent._backend._api_base = api.base_url
    tools = auth_tools(agent)
    assert tools["authenticate_telegram"]("   ") == "bot_token cannot be empty."

    result = json.loads(tools["authenticate_telegram"]("999:WRONG"))
    assert result["ok"] is False
    assert "getMe failed: HTTP 401 Unauthorized" in result["error"]
    assert not _config.path.exists()
    assert not agent._is_authenticated()


def test_connect_reports_failure_and_missing_config(
    isolated_kiss_home: Path, api: BotApiServer
) -> None:
    """``connect`` fails closed for a bad stored token and for no config."""
    backend = TelegramChannelBackend()
    backend._api_base = api.base_url
    assert backend.connect() is False
    assert backend._connection_info == "No Telegram token found."

    _config.save({"bot_token": "999:WRONG"})
    assert backend.connect() is False
    assert backend._connection_info.startswith("Telegram auth failed: Telegram API getMe failed")


def test_make_backend_exits_without_config(
    isolated_kiss_home: Path, capsys: pytest.CaptureFixture
) -> None:
    """Poll-mode startup exits with instructions when no token is stored."""
    with pytest.raises(SystemExit):
        _make_backend()
    assert "Not authenticated. Run: kiss-telegram -t 'authenticate'" in capsys.readouterr().out


def _send_into(send: Callable[[str, str], str], path: str, result: list[str]) -> None:
    """Append what *send* answers for *path* to chat 42 to *result*."""
    result.append(send("42", path))


@pytest.mark.skipif(IS_WINDOWS, reason="no FIFOs on Windows")
def test_uploads_send_regular_files_and_refuse_a_fifo(
    isolated_kiss_home: Path, api: BotApiServer, tmp_path: Path
) -> None:
    """A photo or document is sent from a regular file; a FIFO is refused without waiting.

    Opening a FIFO for reading used to wait, with no timeout, for a
    writer: the tool's thread hung inside ``open``.
    """
    _config.save({"bot_token": VALID_TOKEN})
    backend = TelegramChannelBackend()
    backend._api_base = api.base_url
    assert backend.connect() is True
    regular = tmp_path / "photo.png"
    regular.write_bytes(b"\x89PNG")
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    for send in (backend.send_photo, backend.send_document):
        assert json.loads(send("42", str(regular)))["ok"] is True
        assert api.requests[-1]["headers"]["content-type"].startswith("multipart/form-data")
        before = len(api.requests)
        result: list[str] = []
        # A daemon thread: one hung in open must not hold the test process at exit.
        worker = threading.Thread(target=_send_into, args=(send, str(fifo), result), daemon=True)
        worker.start()
        worker.join(5)
        assert not worker.is_alive()
        assert json.loads(result[0]) == {"ok": False, "error": f"not a regular file: {fifo}"}
        assert len(api.requests) == before


def test_bot_adapter_multipart_and_error_envelopes(
    isolated_kiss_home: Path, api: BotApiServer
) -> None:
    """Uploads go multipart; malformed and error envelopes raise RuntimeError."""
    import io

    import requests

    backend = TelegramChannelBackend()
    backend._api_base = api.base_url
    bot = _TelegramBot(backend, VALID_TOKEN, requests.Session())

    sent = bot.send_message(42, "hi", reply_to_message_id=5)
    assert sent.message_id == 77
    assert json.loads(api.requests[-1]["body"]) == {
        "chat_id": 42,
        "text": "hi",
        "reply_to_message_id": 5,
    }

    photo = bot.send_photo(42, io.BytesIO(b"\x89PNG"), caption="cap")
    assert photo.message_id == 77
    assert api.requests[-1]["headers"]["content-type"].startswith("multipart/form-data")

    with pytest.raises(RuntimeError, match="badJson failed: HTTP 200 $"):
        bot._call("badJson")
    with pytest.raises(RuntimeError, match="errorObject failed: HTTP 500 boom"):
        bot._call("errorObject")
    with pytest.raises(RuntimeError, match="listBody failed: HTTP 200 $"):
        bot._call("listBody")
