# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""iMessage Agent — channel agent with iMessage tools via AppleScript.

macOS only. Uses osascript to send/receive iMessages via the Messages app.
Stores config in ``$KISS_HOME/third_party_agents/imessage/config.json``.

The Messages app and its history are the OS account's, the owner's of the
machine: for a guest (:mod:`kiss.core.guest`) every tool only answers
``chat_db.GUEST_REFUSAL`` (``tools_for_current_user``), ``osascript``
is not started and the database is not opened.

Usage::

    agent = IMessageAgent()
    agent.run(prompt_template="Send 'Hello!' to +14155238886")
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from typing import Any

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    tools_for_current_user,
)
from kiss.agents.third_party_agents.imessage import chat_db
from kiss.core import guest
from kiss.core.config import kiss_home

_IMESSAGE_DIR = kiss_home() / "third_party_agents" / "imessage"
_config = ChannelConfig(_IMESSAGE_DIR, ())

_PLATFORM_ERROR = json.dumps(
    {
        "ok": False,
        "error": "iMessage tools require macOS with the Messages app.",
    }
)


class ImessageSea(ChannelSea):
    """The ``/imessage`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/imessage help``."""
        return (
            "Sends iMessages and attachments and reads conversations through the macOS "
            "Messages app via AppleScript (macOS only); use "
            'run_agent(agent="imessage", task="...") or the `kiss-imessage` CLI.'
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the iMessage channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + IMessageAgent()._get_tools()


def _run_osascript(script: str) -> tuple[str, str]:
    """Run an AppleScript and return (stdout, stderr).

    Raises:
        kiss.core.guest.Refused: For a guest of the machine: the script
            would drive the Messages app of the OS account.
    """
    if guest.active():
        raise guest.Refused(chat_db.GUEST_REFUSAL)
    result = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    return result.stdout.strip(), result.stderr.strip()


def _escape_applescript(value: str) -> str:
    """Escape backslashes and double quotes for an AppleScript string literal."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _chat_db_error(error: Exception) -> str:
    """Return the JSON error for a failed Messages database read.

    A SQLite error usually means the process lacks Full Disk Access, so
    the message says how to grant it.
    """
    message = str(error)
    if isinstance(error, sqlite3.Error):
        message += f". {chat_db.FULL_DISK_ACCESS_HINT}"
    return json.dumps({"ok": False, "error": message})


def _check_service(service: str) -> None:
    """Validate the Messages service name, raising ValueError if unsupported."""
    if service not in ("iMessage", "SMS"):
        raise ValueError(f"Unsupported service: {service!r} (expected 'iMessage' or 'SMS')")


def _build_send_message_script(recipient: str, text: str, service: str = "iMessage") -> str:
    """Build the AppleScript source that sends *text* to *recipient*.

    Args:
        recipient: Phone number or Apple ID email to send to.
        text: Message text.
        service: "iMessage" or "SMS".

    Returns:
        AppleScript source with all interpolated values escaped.
    """
    _check_service(service)
    return f'''tell application "Messages"
    set targetService to 1st service whose service type = {service}
    set targetBuddy to buddy "{_escape_applescript(recipient)}" of targetService
    send "{_escape_applescript(text)}" to targetBuddy
end tell'''


def _build_send_attachment_script(
    recipient: str, file_path: str, service: str = "iMessage"
) -> str:
    """Build the AppleScript source that sends the file at *file_path* to *recipient*.

    Args:
        recipient: Phone number or Apple ID email to send to.
        file_path: Absolute path to the file to send.
        service: "iMessage" or "SMS".

    Returns:
        AppleScript source with all interpolated values escaped.
    """
    _check_service(service)
    return f'''tell application "Messages"
    set targetService to 1st service whose service type = {service}
    set targetBuddy to buddy "{_escape_applescript(recipient)}" of targetService
    send POSIX file "{_escape_applescript(file_path)}" to targetBuddy
end tell'''


class IMessageChannelBackend(ToolMethodBackend):
    """Channel backend for iMessage via AppleScript."""

    def __init__(self) -> None:
        self._enabled: bool = False
        self._connection_info: str = ""
        self._chat_db = chat_db.CHAT_DB

    def get_tool_methods(self) -> list:
        """Return the backend's tools; a guest's only answer that iMessage is the owner's."""
        return tools_for_current_user(super().get_tool_methods(), chat_db.GUEST_REFUSAL)

    def connect(self) -> bool:
        """Check macOS and Messages.app availability; a guest is never connected."""
        if guest.active():
            self._connection_info = chat_db.GUEST_REFUSAL
            return False
        if sys.platform != "darwin":  # pragma: no branch
            self._connection_info = "iMessage requires macOS."
            return False
        try:
            _run_osascript('tell application "Messages" to get name')
            self._enabled = True
            self._connection_info = "iMessage available via Messages.app"
            return True
        except Exception as e:
            self._connection_info = f"iMessage unavailable: {e}"
            return False

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll iMessage via AppleScript (basic implementation)."""
        return [], oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send an iMessage."""
        _run_osascript(_build_send_message_script(channel_id, text))

    def send_imessage(self, recipient: str, text: str, service: str = "iMessage") -> str:
        """Send an iMessage or SMS to a recipient.

        Args:
            recipient: Phone number or Apple ID email to send to.
            text: Message text.
            service: "iMessage" or "SMS". Default: "iMessage".

        Returns:
            JSON string with ok status.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            script = _build_send_message_script(recipient, text, service)
            _, stderr = _run_osascript(script)
            if stderr:  # pragma: no branch
                return json.dumps({"ok": False, "error": stderr})
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_attachment(self, recipient: str, file_path: str, service: str = "iMessage") -> str:
        """Send a file attachment via iMessage.

        Args:
            recipient: Phone number or Apple ID email.
            file_path: Absolute path to the file to send.
            service: "iMessage" or "SMS". Default: "iMessage".

        Returns:
            JSON string with ok status.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            script = _build_send_attachment_script(recipient, file_path, service)
            _, stderr = _run_osascript(script)
            if stderr:  # pragma: no branch
                return json.dumps({"ok": False, "error": stderr})
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_conversations(self, limit: int = 50) -> str:
        """List the most recently active iMessage/SMS conversations, newest first.

        Args:
            limit: Maximum conversations to return. Default: 50.

        Returns:
            JSON string with the conversations: id (pass it to
            list_messages as chat_id), identifier, name, service,
            is_group, participants and last_message_at.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            convos = chat_db.list_conversations(self._chat_db, limit)
            return json.dumps({"ok": True, "conversations": convos}, indent=2)
        except Exception as e:
            return _chat_db_error(e)

    def list_messages(self, chat_id: str = "", since: str = "", limit: int = 50) -> str:
        """List iMessage/SMS messages, oldest first, from the Messages database.

        Args:
            chat_id: Conversation to read: a chat id from list_conversations,
                or a phone number / email for a one-to-one chat. Empty reads
                every conversation.
            since: ISO 8601 date-time, e.g. "2026-11-22T05:00:00Z" or
                "2026-11-21T21:00:00-08:00" (no offset means UTC); only
                messages at or after it are returned. Empty means no limit.
            limit: Maximum messages to return (the newest ones). Default: 50.

        Returns:
            JSON string with the messages: id, date (local time with UTC
            offset), chat_id, chat_identifier, chat_name, sender ("me" for
            your own), is_from_me, service, text, is_reaction (tapbacks)
            and attachments.
        """
        if sys.platform != "darwin":  # pragma: no branch
            return _PLATFORM_ERROR
        try:
            messages = chat_db.list_messages(self._chat_db, chat_id, since, limit)
            return json.dumps({"ok": True, "messages": messages}, indent=2)
        except Exception as e:
            return _chat_db_error(e)


class IMessageAgent(BaseChannelAgent):
    """Channel agent with iMessage tools (macOS only)."""

    def __init__(self) -> None:
        super().__init__("iMessage Agent")
        self._backend = IMessageChannelBackend()
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._enabled = True

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated; never for a guest of the machine."""
        return self._backend._enabled and sys.platform == "darwin" and not guest.active()

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_imessage_auth() -> str:
            """Check if iMessage is available on this system.

            Returns:
                Availability status or instructions.
            """
            if sys.platform != "darwin":  # pragma: no branch
                return _PLATFORM_ERROR
            if not agent._backend._enabled:  # pragma: no branch
                return (
                    "iMessage not configured. Use authenticate_imessage() to enable. "
                    "Requires macOS with Messages.app."
                )
            try:
                stdout, _ = _run_osascript('tell application "Messages" to get name')
                return json.dumps({"ok": True, "app": stdout})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_imessage() -> str:
            """Enable iMessage access on this macOS system.

            Returns:
                Result or error message.
            """
            if sys.platform != "darwin":  # pragma: no branch
                return _PLATFORM_ERROR
            try:
                stdout, _ = _run_osascript('tell application "Messages" to get name')
                _config.save({"enabled": "true"})
                agent._backend._enabled = True
                return json.dumps({"ok": True, "message": f"iMessage enabled via {stdout}."})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def clear_imessage_auth() -> str:
            """Clear the stored iMessage configuration.

            Returns:
                Status message.
            """
            _config.clear()
            agent._backend._enabled = False
            return "iMessage configuration cleared."

        return tools_for_current_user(
            [check_imessage_auth, authenticate_imessage, clear_imessage_auth],
            chat_db.GUEST_REFUSAL,
        )


def main() -> None:
    """Run the IMessageAgent from the command line with chat persistence."""
    channel_main(IMessageAgent, "kiss-imessage")


if __name__ == "__main__":
    main()
