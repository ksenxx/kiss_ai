# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""SMS Agent — channel agent with Twilio SMS tools.

Provides SMS sending/receiving via Twilio. Stores config in
``$KISS_HOME/third_party_agents/sms/config.json``.

Usage::

    agent = SMSAgent()
    agent.run(prompt_template="Send 'Hello!' to +14155238886")
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, urlsplit

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import sign_in_change
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    dump_bounded,
)
from kiss.core.brand import HOME_DIR
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

_SMS_DIR = kiss_home() / "third_party_agents" / "sms"
_config = ChannelConfig(
    _SMS_DIR,
    (
        "account_sid",
        "auth_token",
        "from_number",
    ),
)


logger = logging.getLogger(__name__)

# Most unread messages a poll lists to reach its cursor: the next polls read on in a larger backlog.
_MAX_UNREAD = 5000


def _split_cursor(cursor: str) -> tuple[float, set[str] | None]:
    """Return the timestamp of a poll cursor and the SIDs handed on at that second.

    Twilio's timestamps are whole seconds, so a message can arrive with
    the timestamp of one a poll has handed on.  A cursor is therefore
    ``"<timestamp>:<sid>,<sid>"``: the last second handed on and its
    messages.  The cursor of an older version is the timestamp alone:
    every message of that second counts as handed on.

    Args:
        cursor: A cursor :meth:`SMSChannelBackend.poll_messages`
            returned, or ``"0"``.

    Returns:
        ``(timestamp, SIDs)``; the SIDs are ``None`` for a bare
        timestamp, and the timestamp is 0 when *cursor* holds none.
    """
    stamp, colon, sids = cursor.partition(":")
    try:
        return float(stamp), set(sids.split(",")) if colon else None
    except ValueError:
        return 0.0, None


def _advance_cursor(messages: list[dict[str, Any]], oldest: str) -> str:
    """Return the poll cursor after *messages*, the batch polled from the cursor *oldest*."""
    if not messages:
        return oldest
    after, seen = _split_cursor(oldest)
    last = messages[-1]["ts"]
    sids = [m["sid"] for m in messages if m["ts"] == last]
    if float(last) == after and seen:
        sids = sorted(seen) + sids
    return f"{last}:{','.join(sids)}"


def _timestamp(message: dict[str, Any]) -> float:
    """Return the timestamp of a polled *message* as a number."""
    return float(message["ts"])


def _next_page_token(url: str | None) -> str:
    """Return the ``PageToken`` of the next-page *url* of a Twilio list (``""`` for none)."""
    return parse_qs(urlsplit(url or "").query).get("PageToken", [""])[0]


class SmsSea(ChannelSea):
    """The ``/sms`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/sms help``."""
        return (
            "Sends and lists SMS, MMS and WhatsApp messages and places or lists voice calls "
            "through "
            "a Twilio account (account SID, auth token and from-number stored in "
            f"~/{HOME_DIR}/third_party_agents/sms/config.json); use it with "
            "`run_agent(agent=\"sms\", task=\"Send 'Hello!' to +14155238886\")` or the "
            "`kiss-sms -t '<task>'` CLI (`kiss-sms --channel <number>` runs one inbound poll tick)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the SMS channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + SMSAgent()._get_tools()


class SMSChannelBackend(ToolMethodBackend):
    """Channel backend for Twilio SMS."""

    def __init__(self) -> None:
        self._client: Any = None
        self._from_number: str = ""
        self._sender_lock = threading.Lock()
        self._connection_info: str = ""

    def connect(self) -> bool:
        """Authenticate with Twilio using stored config."""
        cfg = _config.load()
        if not cfg:  # pragma: no branch
            self._connection_info = "No Twilio config found."
            return False
        try:
            from twilio.rest import Client

            self._publish(Client(cfg["account_sid"], cfg["auth_token"]), cfg["from_number"])
            self._client.api.accounts(cfg["account_sid"]).fetch()
            self._connection_info = f"Authenticated with Twilio account {cfg['account_sid']}"
            return True
        except Exception as e:
            self._connection_info = f"Twilio auth failed: {e}"
            return False

    def _sender(self) -> tuple[Any, str]:
        """Return the Twilio client and the number it sends from, as one pair.

        :meth:`_publish` replaces both under the same lock, so one
        account's client never goes with another account's number.
        """
        with self._sender_lock:
            return self._client, self._from_number

    def _publish(self, client: Any, from_number: str) -> None:
        """Make *client* and *from_number* the pair :meth:`_sender` returns, as one step."""
        with self._sender_lock:
            self._client = client
            self._from_number = from_number

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll Twilio for inbound messages.

        Twilio lists messages newest first.  From the initial cursor
        ``"0"`` the newest ``limit`` are the answer: the recent
        messages.  From a later cursor every message since it is listed
        and the *oldest* ``limit`` are returned with a cursor just past
        them, so a backlog of more than one batch is handed on in order
        by the next polls instead of being skipped.  When ``channel_id``
        is non-empty, only messages from that sender are fetched.

        A list of ``_MAX_UNREAD`` messages was cut: older unread
        messages are not in it.  That poll returns no message and the
        cursor ``"<cursor>/<timestamp>"``, the second after the oldest
        one listed.  The next polls list what was sent up to that
        second, hand it on oldest first, and then start again from the
        cursor they have reached, so nothing is skipped.  When the last
        two seconds listed fill a list by themselves, what was sent
        before them is listed and handed on first.

        Args:
            channel_id: The sender's number, or ``""`` for every sender.
            oldest: A cursor this method returned (:func:`_split_cursor`,
                with the timestamp after ``/`` when a list was cut), or ``"0"``.
            limit: Maximum number of messages to return.

        Returns:
            Tuple of (messages oldest first, updated cursor); ``([],
            oldest)`` when Twilio could not be asked.
        """
        client, from_number = self._sender()
        if not client:  # pragma: no branch
            return [], oldest
        try:
            cursor, _, before = oldest.partition("/")
            after, seen = _split_cursor(cursor)
            kwargs: dict[str, Any] = {"to": from_number, "limit": limit}
            if channel_id:
                kwargs["from_"] = channel_id
            if after:
                kwargs["limit"] = _MAX_UNREAD
                kwargs["date_sent_after"] = datetime.fromtimestamp(after, UTC)
            if before:
                kwargs["date_sent_before"] = datetime.fromtimestamp(float(before), UTC)
            listed = client.messages.list(**kwargs)
            messages: list[dict[str, Any]] = []
            for msg in reversed(listed):
                if msg.date_sent is None:
                    continue
                ts = msg.date_sent.timestamp()
                if ts > after or (ts == after and seen is not None and msg.sid not in seen):
                    messages.append(
                        {"ts": str(ts), "user": msg.from_, "text": msg.body, "sid": msg.sid}
                    )
            messages.sort(key=_timestamp)
            if after and messages and len(listed) >= _MAX_UNREAD:
                # The second after the oldest one listed: that second may have been cut too.
                stopped = _timestamp(messages[0]) + 1
                if not before or stopped < float(before):
                    return [], f"{cursor}/{stopped}"
                if stopped - 2 > after:
                    # These seconds fill the list by themselves: what was sent before them first.
                    return [], f"{cursor}/{stopped - 2}"
                logger.warning(
                    "More than %d unread messages were sent within two seconds: "
                    "those of these seconds that the list leaves out are skipped",
                    _MAX_UNREAD,
                )
            batch = messages[:limit]
            if before and len(messages) > limit:
                return batch, f"{_advance_cursor(batch, cursor)}/{before}"
            if before and not batch:
                # Nothing is left up to that second: the next poll starts from it.
                return batch, f"{before}:"
            return batch, _advance_cursor(batch, cursor)
        except Exception:
            return [], oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send an SMS."""
        client, from_number = self._sender()
        if client:  # pragma: no branch
            client.messages.create(to=channel_id, from_=from_number, body=text)

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Check if message is from the bot's number."""
        return bool(msg.get("user", "") == self._from_number)

    def send_sms(self, to: str, body: str) -> str:
        """Send an SMS message via Twilio.

        Args:
            to: Recipient phone number in E.164 format.
            body: Message text (up to 1600 characters).

        Returns:
            JSON string with ok status and message SID.
        """
        client, from_number = self._sender()
        assert client is not None
        try:
            msg = client.messages.create(to=to, from_=from_number, body=body)
            return json.dumps({"ok": True, "sid": msg.sid, "status": msg.status})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_mms(self, to: str, body: str, media_url: str) -> str:
        """Send an MMS message with media via Twilio.

        Args:
            to: Recipient phone number in E.164 format.
            body: Message text.
            media_url: Publicly accessible URL of the media file.

        Returns:
            JSON string with ok status and message SID.
        """
        client, from_number = self._sender()
        assert client is not None
        try:
            msg = client.messages.create(
                to=to, from_=from_number, body=body, media_url=[media_url]
            )
            return json.dumps({"ok": True, "sid": msg.sid})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_messages(
        self,
        to: str = "",
        from_: str = "",
        limit: int = 20,
        page_token: str = "",
    ) -> str:
        """List Twilio messages.

        Args:
            to: Filter by recipient phone number. Optional.
            from_: Filter by sender phone number. Optional.
            limit: Maximum messages to return (at most 1000). Default: 20.
            page_token: The ``next_page_token`` of the previous result,
                for the page after it. Optional.

        Returns:
            JSON string with message list and, when there are more
            messages, ``next_page_token``.
        """
        assert self._client is not None
        try:
            kwargs: dict[str, Any] = {"page_size": min(limit, 1000)}
            if to:  # pragma: no branch
                kwargs["to"] = to
            if from_:  # pragma: no branch
                kwargs["from_"] = from_
            if page_token:
                kwargs["page_token"] = page_token
            messages = self._client.messages.page(**kwargs)
            result = [
                {
                    "sid": m.sid,
                    "from": m.from_,
                    "to": m.to,
                    "body": m.body,
                    "status": m.status,
                    "date_sent": str(m.date_sent) if m.date_sent else "",
                    "direction": m.direction,
                }
                for m in messages
            ]
            listing: dict[str, Any] = {"ok": True, "messages": result}
            next_page_token = _next_page_token(messages.next_page_url)
            if next_page_token:
                listing["next_page_token"] = next_page_token
            return dump_bounded(listing)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_message(self, message_sid: str) -> str:
        """Get details about a specific Twilio message.

        Args:
            message_sid: Message SID (e.g. "SM...").

        Returns:
            JSON string with message details.
        """
        assert self._client is not None
        try:
            msg = self._client.messages(message_sid).fetch()
            return json.dumps(
                {
                    "ok": True,
                    "sid": msg.sid,
                    "from": msg.from_,
                    "to": msg.to,
                    "body": msg.body,
                    "status": msg.status,
                    "date_sent": str(msg.date_sent) if msg.date_sent else "",
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_phone_numbers(self, limit: int = 20) -> str:
        """List Twilio phone numbers on the account.

        Args:
            limit: Maximum numbers to return. Default: 20.

        Returns:
            JSON string with phone number list.
        """
        assert self._client is not None
        try:
            numbers = self._client.incoming_phone_numbers.list(limit=limit)
            result = [
                {
                    "sid": n.sid,
                    "phone_number": n.phone_number,
                    "friendly_name": n.friendly_name,
                    "capabilities": {
                        "sms": n.capabilities.get("sms", False) if n.capabilities else False,
                        "voice": n.capabilities.get("voice", False) if n.capabilities else False,
                    },
                }
                for n in numbers
            ]
            return dump_bounded({"ok": True, "numbers": result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_account_info(self) -> str:
        """Get Twilio account information.

        Returns:
            JSON string with account details.
        """
        assert self._client is not None
        try:
            account = self._client.api.accounts(self._client.username).fetch()
            return json.dumps(
                {
                    "ok": True,
                    "sid": account.sid,
                    "friendly_name": account.friendly_name,
                    "status": account.status,
                    "type": account.type,
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_whatsapp_message(self, to: str, body: str) -> str:
        """Send a WhatsApp message via Twilio.

        Args:
            to: Recipient WhatsApp number in format "whatsapp:+14155238886".
            body: Message text.

        Returns:
            JSON string with ok status and message SID.
        """
        client, from_number = self._sender()
        assert client is not None
        try:
            to_wa = to if to.startswith("whatsapp:") else f"whatsapp:{to}"
            msg = client.messages.create(to=to_wa, from_=f"whatsapp:{from_number}", body=body)
            return json.dumps({"ok": True, "sid": msg.sid})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def create_call(self, to: str, url: str, method: str = "GET") -> str:
        """Create a Twilio voice call.

        Args:
            to: Phone number to call.
            url: TwiML URL for the call instructions.
            method: HTTP method for the URL. Default: "GET".

        Returns:
            JSON string with ok status and call SID.
        """
        client, from_number = self._sender()
        assert client is not None
        try:
            call = client.calls.create(to=to, from_=from_number, url=url, method=method)
            return json.dumps({"ok": True, "sid": call.sid, "status": call.status})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_calls(self, to: str = "", from_: str = "", limit: int = 20) -> str:
        """List recent Twilio calls.

        Args:
            to: Filter by recipient phone number. Optional.
            from_: Filter by caller phone number. Optional.
            limit: Maximum calls to return. Default: 20.

        Returns:
            JSON string with call list.
        """
        assert self._client is not None
        try:
            kwargs: dict[str, Any] = {"limit": limit}
            if to:  # pragma: no branch
                kwargs["to"] = to
            if from_:  # pragma: no branch
                kwargs["from_"] = from_
            calls = self._client.calls.list(**kwargs)
            result = [
                {
                    "sid": c.sid,
                    "from": c.from_,
                    "to": c.to,
                    "status": c.status,
                    "direction": c.direction,
                    "duration": c.duration,
                    "start_time": str(c.start_time) if c.start_time else "",
                }
                for c in calls
            ]
            return dump_bounded({"ok": True, "calls": result})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_call(self, call_sid: str) -> str:
        """Get details about a specific Twilio call.

        Args:
            call_sid: Call SID (e.g. "CA...").

        Returns:
            JSON string with call details.
        """
        assert self._client is not None
        try:
            call = self._client.calls(call_sid).fetch()
            return json.dumps(
                {
                    "ok": True,
                    "sid": call.sid,
                    "from": call.from_,
                    "to": call.to,
                    "status": call.status,
                    "duration": call.duration,
                    "direction": call.direction,
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def cancel_message(self, message_sid: str) -> str:
        """Cancel a queued or scheduled Twilio message.

        Args:
            message_sid: Message SID to cancel.

        Returns:
            JSON string with ok status.
        """
        assert self._client is not None
        try:
            self._client.messages(message_sid).update(status="canceled")
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class SMSAgent(BaseChannelAgent):
    """Channel agent with Twilio SMS tools."""

    def __init__(self) -> None:
        super().__init__("SMS Agent")
        self._backend = SMSChannelBackend()
        cfg = _config.load()
        if cfg:  # pragma: no branch
            try:
                from twilio.rest import Client

                client = Client(cfg["account_sid"], cfg["auth_token"])
                self._backend._publish(client, cfg.get("from_number", ""))
            except Exception:
                pass

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return self._backend._client is not None

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_sms_auth() -> str:
            """Check if Twilio credentials are configured and valid.

            Returns:
                Authentication status or instructions.
            """
            if agent._backend._client is None:  # pragma: no branch
                return (
                    "Not authenticated with Twilio. Use authenticate_sms() to configure.\n"
                    "You need account_sid, auth_token, and from_number from "
                    "https://console.twilio.com/ (Dashboard > Account Info)."
                    + "\n"
                    + portal_handoff("https://console.twilio.com/")
                )
            try:
                result = json.loads(agent._backend.get_account_info())
                if result.get("ok"):  # pragma: no branch
                    return json.dumps(
                        {
                            "ok": True,
                            "account": result.get("friendly_name", ""),
                            "from_number": agent._backend._from_number,
                        }
                    )
                return json.dumps({"ok": False, "error": "Authentication failed."})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_sms(account_sid: str, auth_token: str, from_number: str = "") -> str:
            """Store and validate Twilio credentials.

            Args:
                account_sid: Twilio account SID from console.
                auth_token: Twilio auth token from console.
                from_number: Default from phone number in E.164 format.

            Returns:
                Validation result or error message.
            """
            for val, name in [
                (account_sid, "account_sid"),
                (auth_token, "auth_token"),
                (from_number, "from_number"),
            ]:
                if not val.strip():  # pragma: no branch
                    return f"{name} cannot be empty."
            try:
                from twilio.rest import Client

                client = Client(account_sid.strip(), auth_token.strip())
                client.api.accounts(account_sid.strip()).fetch()
                with sign_in_change(_config):  # saved, then published, as one step
                    _config.save(
                        {
                            "account_sid": account_sid.strip(),
                            "auth_token": auth_token.strip(),
                            "from_number": from_number.strip(),
                        }
                    )
                    agent._backend._publish(client, from_number.strip())
                return json.dumps({"ok": True, "message": "Twilio credentials saved."})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def clear_sms_auth() -> str:
            """Clear the stored Twilio credentials.

            Returns:
                Status message.
            """
            with sign_in_change(_config):
                _config.clear()
                agent._backend._publish(None, "")
            return "SMS authentication cleared."

        return [check_sms_auth, authenticate_sms, clear_sms_auth]


def _make_backend() -> SMSChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = SMSChannelBackend()
    cfg = _config.load()
    if not cfg:  # pragma: no branch
        print("Not authenticated. Run: kiss-sms -t 'authenticate'")
        sys.exit(1)
    from twilio.rest import Client

    backend._publish(Client(cfg["account_sid"], cfg["auth_token"]), cfg.get("from_number", ""))
    return backend


def main() -> None:
    """Run the SMSAgent from the command line with chat persistence."""
    channel_main(
        SMSAgent,
        "kiss-sms",
        channel_name="SMS",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()
