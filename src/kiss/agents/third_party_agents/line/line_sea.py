# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""LINE Agent — channel agent with LINE Messaging API tools.

Provides authenticated access to LINE via channel access token. Uses webhook
queue pattern for receiving messages. Stores config in
``$KISS_HOME/third_party_agents/line/config.json``.

Usage::

    agent = LineAgent()
    agent.run(prompt_template="Send 'Hello!' to user U123456789")
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import sys
import threading
from typing import Any

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import (
    InboxBackend,
    account_inbox,
    drop_account_inbox,
    parked_envelopes,
    saving_sign_in,
    sign_in_change,
    sign_in_id,
)
from kiss.agents.third_party_agents._backend_utils import (
    DeadlineRequestHandler,
    ThreadedHTTPServer,
    announced_length,
    read_body,
    start_http_server,
    stop_http_server,
)
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    channel_main,
    clear_enrollment,
    config_file_lock,
    write_private_file,
)
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_DEFAULT_WEBHOOK_PORT = 18081
_WEBHOOK_READ_TIMEOUT_S = 10.0
_MAX_WEBHOOK_BODY = 1 << 20
# Most received messages kept for a poll; a webhook call beyond it is answered 503.
_MAX_INBOX_MESSAGES = 1000
# Most messages a poll took whose event IDs are remembered, for LINE delivering one again.
_MAX_TAKEN_EVENTS = 1000

_LINE_DIR = kiss_home() / "third_party_agents" / "line"
_LINE_API_BASE = "https://api.line.me"
_config = ChannelConfig(_LINE_DIR, ("channel_access_token",))


class LineSea(ChannelSea):
    """The ``/line`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/line help``."""
        return (
            "Sends text and image push/reply messages, reads profiles and quota and leaves groups "
            "on LINE through the Messaging API with a stored channel access token, receiving "
            "inbound messages via a local webhook queue; use it with "
            '`run_agent(agent="line", task="Send \'Hello!\' to user U123456789")` or the '
            "`kiss-line -t '<task>'` CLI (`kiss-line --channel <id>` runs one inbound poll tick)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the LINE channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + LineAgent()._get_tools()


def _signed_by_line(channel_secret: str, body: bytes, signature: str) -> bool:
    """Return whether *signature* is LINE's ``X-Line-Signature`` header of *body*.

    LINE signs every webhook request with the channel secret: the header
    is Base64(HMAC-SHA256(channel secret, request body)).  Without a
    channel secret nothing can be verified, so nothing is accepted.

    Args:
        channel_secret: The stored channel secret ("" when none is stored).
        body: The raw request body.
        signature: The request's ``X-Line-Signature`` header ("" when absent).
    """
    if not channel_secret:
        return False
    expected = base64.b64encode(hmac.new(channel_secret.encode(), body, hashlib.sha256).digest())
    return hmac.compare_digest(expected, signature.encode())


def _scrub_config_token() -> None:
    """Remove a vault-migrated ``channel_access_token`` from config.json.

    Finishes the Muse migration automatically: the ``channel_secret``
    (an inbound webhook-verification secret that never leaves this
    machine) is kept and the file is deleted when nothing but the
    access token was stored.  What is kept is written back as stored:
    as text, a ``true`` or a number in the secret's place would become
    a string, and so a secret anyone can guess.  The caller holds
    :func:`config_file_lock`, so the file scrubbed is the one it migrated.
    """
    try:
        cfg = json.loads(_config.path.read_text())
    except (OSError, ValueError):
        return
    if not isinstance(cfg, dict) or "channel_access_token" not in cfg:
        return
    kept = {k: v for k, v in cfg.items() if k != "channel_access_token" and v}
    if kept:
        write_private_file(_config.path, json.dumps(kept, indent=2))
    else:
        _config.path.unlink(missing_ok=True)


def _keep_received(messages: list[dict[str, Any]], secret: str) -> bool:
    """Add webhook *messages* to the account's inbox, where they stay until a poll takes them.

    A gateway tick polls once and then runs its tasks with the listener
    still up: what arrives meanwhile is the next tick's.  LINE delivers
    an event again when its answer was lost: a message whose event ID
    the inbox knows, waiting or taken by a poll, is not kept twice.

    Args:
        messages: The text messages of one webhook call.
        secret: The channel secret the call was verified with.

    Returns:
        False when they were not kept and so must not be acknowledged:
        the sign-in was cleared or replaced since the call was verified
        (they are not the new one's), the inbox is full, or its file
        cannot be written.
    """
    try:
        with account_inbox(_config) as inbox:
            if _config.load_secret("channel_secret") != secret:
                return False
            known = {entry.get("event_id") for entry in inbox} - {""}
            new = []
            for message in messages:  # one call may hold an event twice, too
                if message["event_id"] not in known:
                    new.append(message)
                    if message["event_id"]:
                        known.add(message["event_id"])
            waiting = sum(1 for entry in inbox if not entry.get("taken"))
            if waiting + len(new) > _MAX_INBOX_MESSAGES:
                return False
            inbox.extend(new)
    except OSError:
        return False
    return True


def _chat_of(message: dict[str, Any]) -> str:
    """Return the chat of a received *message*: its group, its room, else its sender's DM."""
    return str(message.get("group_id") or message.get("room_id") or message.get("user", ""))


def _release_claim(
    inbox: list[dict[str, Any]], state: dict[str, Any], sign_in: str | None
) -> None:
    """Take the batch claimed in *state* out of *inbox*, leaving the event IDs it had.

    As :func:`.release_claim`: one message goes for each claimed one,
    and a claim made under another sign-in names nothing.  LINE may
    deliver an event again, so the ID of one taken out stays in the
    inbox, marked ``taken`` (the newest :data:`_MAX_TAKEN_EVENTS`).

    Args:
        inbox: The messages of :func:`account_inbox`, changed in place.
        state: A channel-state dict whose ``inbox_claim`` is the batch.
        sign_in: The id the polling backend is wired from, or ``None``.
    """
    claimed = []
    if sign_in is None or state.get("sign_in", "") == sign_in:
        claimed = [json.dumps(m, sort_keys=True) for m in state.get("inbox_claim") or []]
    marks: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []
    for entry in inbox:
        text = json.dumps(entry, sort_keys=True)
        if entry.get("taken"):
            marks.append(entry)
        elif text in claimed:
            claimed.remove(text)
            if entry.get("event_id"):
                marks.append({"event_id": entry["event_id"], "taken": True})
        else:
            left.append(entry)
    inbox[:] = marks[-_MAX_TAKEN_EVENTS:] + left


class _SdkLineApi:
    """LINE Messaging API adapter over the official ``linebot`` SDK.

    The backend talks to one of two duck-typed adapters — this one
    (legacy mode, real token in-process) or :class:`_MuseLineApi`
    (Muse mode, surrogate + daemon boundary) — through the same small
    set of semantic methods, so the tool methods contain no SDK
    imports or mode branches.
    """

    def __init__(self, channel_access_token: str) -> None:
        from linebot.v3.messaging import ApiClient, Configuration, MessagingApi

        self._api = MessagingApi(ApiClient(Configuration(access_token=channel_access_token)))

    def push_text(self, to: str, text: str) -> None:
        """Push one text message to a user, group, or room."""
        from linebot.v3.messaging import PushMessageRequest, TextMessage

        self._api.push_message(PushMessageRequest(to=to, messages=[TextMessage(text=text)]))

    def push_image(self, to: str, image_url: str, preview_url: str) -> None:
        """Push one image message."""
        from linebot.v3.messaging import ImageMessage, PushMessageRequest

        self._api.push_message(
            PushMessageRequest(
                to=to,
                messages=[ImageMessage(originalContentUrl=image_url, previewImageUrl=preview_url)],
            )
        )

    def reply_texts(self, reply_token: str, texts: list[str]) -> None:
        """Reply to an inbound event with text messages."""
        from linebot.v3.messaging import ReplyMessageRequest, TextMessage

        self._api.reply_message(
            ReplyMessageRequest(
                replyToken=reply_token, messages=[TextMessage(text=t) for t in texts]
            )
        )

    def get_profile(self, user_id: str) -> dict[str, Any]:
        """Return a user's profile as a plain dict."""
        profile = self._api.get_profile(user_id)
        return {
            "display_name": profile.display_name,
            "user_id": profile.user_id,
            "picture_url": profile.picture_url or "",
            "status_message": profile.status_message or "",
        }

    def get_quota(self) -> dict[str, Any]:
        """Return the monthly message quota as a plain dict."""
        quota = self._api.get_message_quota()
        return {"type": quota.type, "value": quota.value if hasattr(quota, "value") else None}

    def leave_group(self, group_id: str) -> None:
        """Leave a group."""
        self._api.leave_group(group_id)


class _MuseLineApi:
    """LINE Messaging API adapter that executes at the Muse boundary.

    Sends a surrogate bearer with every REST call; the daemon swaps in
    the real channel access token, so this process never holds it.
    """

    def __init__(self, surrogate: str) -> None:
        from kiss.agents.third_party_agents.muse_auth.client import MuseBoundarySession

        self._api_base = os.environ.get("LINE_API_BASE", _LINE_API_BASE)
        self._surrogate = surrogate
        self._session = MuseBoundarySession("line")

    def _call(self, method: str, path: str, json_body: Any = None) -> dict[str, Any]:
        """Execute one REST call at the boundary, raising on HTTP errors.

        Args:
            method: HTTP method.
            path: API path under ``https://api.line.me``.
            json_body: Optional JSON body.

        Returns:
            The decoded JSON response (``{}`` for empty bodies).

        Raises:
            RuntimeError: On any HTTP error status (mirroring the SDK,
                which raises ``ApiException`` on non-2xx responses).
        """
        resp = self._session.request(
            method,
            f"{self._api_base}{path}",
            headers={"Authorization": f"Bearer {self._surrogate}"},
            json=json_body,
            timeout=30,
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"LINE API {method} {path} failed: HTTP {resp.status_code} {resp.text[:300]}"
            )
        return dict(resp.json()) if resp.content else {}

    def push_text(self, to: str, text: str) -> None:
        """Push one text message to a user, group, or room."""
        self._call(
            "POST",
            "/v2/bot/message/push",
            {"to": to, "messages": [{"type": "text", "text": text}]},
        )

    def push_image(self, to: str, image_url: str, preview_url: str) -> None:
        """Push one image message."""
        self._call(
            "POST",
            "/v2/bot/message/push",
            {
                "to": to,
                "messages": [
                    {
                        "type": "image",
                        "originalContentUrl": image_url,
                        "previewImageUrl": preview_url,
                    }
                ],
            },
        )

    def reply_texts(self, reply_token: str, texts: list[str]) -> None:
        """Reply to an inbound event with text messages."""
        self._call(
            "POST",
            "/v2/bot/message/reply",
            {
                "replyToken": reply_token,
                "messages": [{"type": "text", "text": t} for t in texts],
            },
        )

    def get_profile(self, user_id: str) -> dict[str, Any]:
        """Return a user's profile as a plain dict."""
        data = self._call("GET", f"/v2/bot/profile/{user_id}")
        return {
            "display_name": data.get("displayName", ""),
            "user_id": data.get("userId", ""),
            "picture_url": data.get("pictureUrl", "") or "",
            "status_message": data.get("statusMessage", "") or "",
        }

    def get_quota(self) -> dict[str, Any]:
        """Return the monthly message quota as a plain dict."""
        data = self._call("GET", "/v2/bot/message/quota")
        return {"type": data.get("type", ""), "value": data.get("value")}

    def leave_group(self, group_id: str) -> None:
        """Leave a group."""
        self._call("POST", f"/v2/bot/group/{group_id}/leave")


class LineChannelBackend(InboxBackend):
    """Channel backend for LINE Messaging API.

    The webhook listener keeps the events it verified in the account's
    inbox, which the gateway polls: a polled batch leaves it once the
    runner has parked it in the gateway's state (:meth:`poll_saved`).
    """

    _inbox_config = _config

    def __init__(self) -> None:
        self._api_obj: Any = None
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        self._webhook_server: ThreadedHTTPServer | None = None
        self._webhook_thread: threading.Thread | None = None
        self._connection_info: str = ""

    def _wire_deferred(self) -> None:
        """Run the Muse wiring :class:`LineAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; with no credential the
        adapter stays None and no request leaves.
        """
        if self._api_obj is not None or not self._lazy_muse:
            return
        with self._wire_lock:
            if self._api_obj is None:
                self._wire_muse()

    @property
    def _api(self) -> Any:
        """The Messaging API adapter, wired on first use when deferred (None if no credential)."""
        self._wire_deferred()
        return self._api_obj

    @_api.setter
    def _api(self, api: Any) -> None:
        self._api_obj = api

    def _wire_muse(self) -> bool:
        """Acquire a LINE surrogate and wire the boundary adapter.

        A ``channel_access_token`` still in the legacy config is the
        newest user intent (initial migration, or a rotation done while
        Muse was off): it is enrolled as a bearer credential replacing
        any vault entry, and scrubbed from ``config.json`` (the inbound
        ``channel_secret`` survives) only after the vault holds it.
        No network round trip happens here.

        Returns:
            True when the backend holds a surrogate-backed adapter.
        """
        from kiss.agents.third_party_agents.muse_auth.client import (
            mint_surrogate,
            store_credentials,
        )

        # One file is read, migrated and scrubbed: a sign-in in another
        # agent or process lands whole before it or whole after it.
        with config_file_lock(_config.path):
            token = (_config.load_metadata() or {}).get("channel_access_token", "")
            if token:
                store_credentials("line", {"kind": "bearer", "token": token}, [])
            handle = mint_surrogate("line")
            if handle is None:
                self._connection_info = "No LINE credential in the Muse vault or config."
                return False
            _scrub_config_token()
        self._api = _MuseLineApi(handle.token)
        return True

    def _load_api(self) -> bool:
        """Build the Messaging API adapter from the stored sign-in.

        Returns:
            False, with the reason in ``_connection_info``, when none is stored.
        """
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            return self._wire_muse()
        cfg = _config.load()
        if not cfg:  # pragma: no branch
            self._connection_info = "No LINE config found."
            return False
        self._api = _SdkLineApi(cfg["channel_access_token"])
        return True

    def _prepare_delivery(self) -> bool:
        """Make the backend ready to send: the adapter, and no webhook listener.

        What a delivery (a cron job's result, a forwarded webhook) calls
        instead of :meth:`connect`: pushing needs neither the channel
        secret nor the webhook port, which a gateway may be listening
        on.  Every call reads the stored sign-in: one cleared or
        replaced since the backend was made is not sent with.

        Returns:
            False, with the reason in ``_connection_info``, when no
            sign-in is stored.
        """
        return self._load_api()

    def connect(self) -> bool:
        """Authenticate with LINE and start webhook server."""
        self._sign_in = sign_in_id(_config)  # read first: a later clear makes it stale
        try:
            if not self._prepare_delivery():
                return False
            if not _config.load_secret("channel_secret"):
                self._connection_info = (
                    "No LINE channel secret stored, so webhook events cannot be verified: "
                    "run authenticate_line(channel_access_token=..., channel_secret=...)."
                )
                return False
            self._connection_info = "Connected to LINE"
            if not self._start_webhook_server():  # pragma: no branch
                return False
            return True
        except Exception as e:
            self._connection_info = f"LINE connection failed: {e}"
            return False

    def _start_webhook_server(self, port: int = _DEFAULT_WEBHOOK_PORT) -> bool:
        """Start the webhook HTTP server; it queues only events signed with the channel secret.

        The secret is read from the config for each event, so replacing
        or removing it holds for a running listener.  A body the sender
        did not send whole is refused with 400.
        """

        class Handler(DeadlineRequestHandler):
            # What a sender gets in all to send its request: one that stalls
            # or trickles gives its worker back.
            timeout = _WEBHOOK_READ_TIMEOUT_S

            def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
                length = announced_length(self)
                if length is None or length > _MAX_WEBHOOK_BODY:
                    body = None
                else:
                    body = read_body(self, length)
                if body is None:
                    self.send_response(400)
                    self.end_headers()
                    return
                secret = _config.load_secret("channel_secret")
                if not _signed_by_line(secret, body, self.headers.get("X-Line-Signature", "")):
                    self.send_response(401)
                    self.end_headers()
                    return
                received: list[dict[str, Any]] = []
                try:
                    data = json.loads(body)
                    for event in data.get("events", []):  # pragma: no branch
                        if event.get("type") == "message":  # pragma: no branch
                            msg = event.get("message", {})
                            if msg.get("type") == "text":  # pragma: no branch
                                source = event.get("source", {})
                                received.append(
                                    {
                                        "ts": str(event.get("timestamp", "")),
                                        "user": source.get("userId", ""),
                                        "text": msg.get("text", ""),
                                        "reply_token": event.get("replyToken", ""),
                                        "group_id": source.get("groupId", ""),
                                        "room_id": source.get("roomId", ""),
                                        "event_id": str(event.get("webhookEventId", "")),
                                    }
                                )
                except Exception:
                    pass
                # Acknowledged only once kept: LINE delivers again what is answered otherwise.
                self.send_response(200 if _keep_received(received, secret) else 503)
                self.end_headers()

            def log_message(self, *args: Any) -> None:  # type: ignore[override]
                pass

        self.disconnect()
        self._webhook_server, self._webhook_thread, error = start_http_server(
            ("0.0.0.0", port),
            Handler,
            log=logger,
            started_log="LINE webhook server started on port %d",
            error_prefix="LINE webhook bind failed",
            error_log="Could not start LINE webhook server: %s",
        )
        if error is not None:
            self._connection_info = error
            return False
        return True

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Return up to ``limit`` messages: those still parked in the state, then the inbox's.

        As :meth:`.InboxBackend.poll_messages`, with two differences.
        A message is of the chat it was sent in (:func:`_chat_of`), and
        the messages of other chats than ``channel_id`` (when given) stay
        for the polls of their gateways.  A message that leaves the inbox
        leaves its event ID there (:func:`_release_claim`).
        """
        state = self._channel_state
        parked = parked_envelopes(state, self._sign_in)
        with account_inbox(_config, self._sign_in) as inbox:
            if state is not None:  # the batch of a tick that died after it had saved it
                _release_claim(inbox, state, self._sign_in)
            # A claim names its messages by their content: one without an event ID gets
            # a receipt of its own, so a claim released again takes no identical twin.
            inbox[:] = [
                m
                if m.get("taken") or m.get("event_id") or m.get("receipt")
                else {**m, "receipt": secrets.token_hex(8)}
                for m in inbox
            ]
            matching = [
                m
                for m in inbox
                if not m.get("taken") and (not channel_id or _chat_of(m) == channel_id)
            ]
            taken = matching[: max(limit - len(parked), 0)]
            if state is None:  # nothing parks it: it leaves with the poll
                _release_claim(inbox, {"inbox_claim": taken}, None)
        if state is not None:
            state["inbox_claim"] = taken
            state["pending_envelopes"] = parked[limit:]
            if self._sign_in is not None:
                state["sign_in"] = self._sign_in
        return parked[:limit] + taken, oldest

    def poll_saved(self) -> bool:
        """Take the last poll's batch out of the inbox, once the runner saved it in the state.

        Returns:
            Whether a batch left the inbox: the state is then to be saved again.

        Raises:
            OSError: As :func:`account_inbox`.  The claim stays in the
                state, for the next poll to release.
        """
        state = self._channel_state
        if state is None or not state.get("inbox_claim"):
            return False
        with account_inbox(_config, self._sign_in) as inbox:
            _release_claim(inbox, state, self._sign_in)
        state["inbox_claim"] = []
        return True

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a LINE push message.

        Raises:
            RuntimeError: If the LINE API client is not configured.
        """
        self._connected_api().push_text(channel_id, text)

    def _connected_api(self) -> Any:
        """Return the Messaging API adapter.

        Raises:
            RuntimeError: There is none: no sign-in is stored, or it was cleared.
        """
        api = self._api
        if api is None:
            raise RuntimeError("Not connected to LINE")
        return api

    def disconnect(self) -> None:
        """Stop the embedded webhook server and release backend resources.

        A call LINE was sending when the listener stopped is still
        served: verified and kept for the next tick's poll like one
        that arrived a moment earlier, because LINE sends an event it
        could not deliver again only when its redelivery setting is on.
        Its worker ends within ``_WEBHOOK_READ_TIMEOUT_S`` at the latest.
        """
        self._webhook_server, self._webhook_thread = stop_http_server(
            self._webhook_server, self._webhook_thread
        )

    def push_text_message(self, to: str, text: str) -> str:
        """Send a push text message to a LINE user or group.

        Args:
            to: Target user ID, group ID, or room ID.
            text: Message text (up to 5000 characters).

        Returns:
            JSON string with ok status.
        """
        try:
            self._connected_api().push_text(to, text)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def reply_message(self, reply_token: str, messages_json: str) -> str:
        """Reply to a message using the reply token.

        Args:
            reply_token: Reply token from an inbound message event.
            messages_json: JSON array of message objects. Example:
                '[{"type":"text","text":"Hello!"}]'

        Returns:
            JSON string with ok status.
        """
        try:
            msgs_data = json.loads(messages_json)
            texts = [m.get("text", "") for m in msgs_data if m.get("type") == "text"]
            self._connected_api().reply_texts(reply_token, texts)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_profile(self, user_id: str) -> str:
        """Get a LINE user's profile.

        Args:
            user_id: LINE user ID.

        Returns:
            JSON string with user profile (displayName, pictureUrl, statusMessage).
        """
        try:
            return json.dumps({"ok": True, **self._connected_api().get_profile(user_id)})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_quota(self) -> str:
        """Get the LINE messaging quota for the current month.

        Returns:
            JSON string with quota information.
        """
        try:
            return json.dumps({"ok": True, **self._connected_api().get_quota()})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def leave_group(self, group_id: str) -> str:
        """Leave a LINE group.

        Args:
            group_id: Group ID to leave.

        Returns:
            JSON string with ok status.
        """
        try:
            self._connected_api().leave_group(group_id)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def push_image_message(self, to: str, image_url: str, preview_url: str) -> str:
        """Send a push image message.

        Args:
            to: Target user ID, group ID, or room ID.
            image_url: URL of the full-size image.
            preview_url: URL of the preview image.

        Returns:
            JSON string with ok status.
        """
        try:
            self._connected_api().push_image(to, image_url, preview_url)
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _muse_authenticate(
    backend: LineChannelBackend, channel_access_token: str, channel_secret: str
) -> str:
    """Enroll a LINE channel access token into the Muse vault once LINE accepts it.

    A direct read of the message quota (:func:`probe_credential`)
    checks the token BEFORE anything is stored, so a token LINE rejects
    leaves the previous enrollment and ``config.json`` untouched.  Only
    then does :func:`enroll_credential` store the token as a bearer
    credential (atomically replacing any previous vault entry; the token
    never reaches ``config.json``) together with the inbound
    ``channel_secret`` webhook-verification metadata (or the file's
    removal), under the config lock: a failed metadata write leaves the
    vault untouched, and a refused store puts the old file back, so the
    old token stays paired with the old secret.  A daemon failure after
    the probe is reported without clearing the vault: whichever
    credential it holds is worth keeping.

    Args:
        backend: The agent's LINE backend to (re)wire.
        channel_access_token: LINE channel access token.
        channel_secret: Optional channel secret (inbound verification).

    Returns:
        JSON string with the validation result.
    """
    from kiss.agents.third_party_agents._channel_agent_utils import (
        enroll_credential,
        probe_credential,
    )

    api_base = os.environ.get("LINE_API_BASE", _LINE_API_BASE)
    quota, detail = probe_credential(
        f"{api_base}/v2/bot/message/quota", {"Authorization": f"Bearer {channel_access_token}"}
    )
    if quota is None:
        return json.dumps({"ok": False, "error": f"LINE rejected the token: {detail}"})
    try:
        with sign_in_change(_config):  # a clear removes sign-in and inbox as one step
            # A channel's secret is its own: with another one, the inbox is another bot's.
            with saving_sign_in(_config, ("channel_secret",)):
                enroll_credential(
                    _config.path,
                    {"channel_secret": channel_secret} if channel_secret else None,
                    "line",
                    {"kind": "bearer", "token": channel_access_token},
                )
            if not backend._wire_muse():  # pragma: no cover - credential was just stored
                return json.dumps({"ok": False, "error": backend._connection_info})
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})
    return json.dumps({"ok": True, "message": "LINE credentials saved (Muse-auth)."})


def _muse_sign_in_stored() -> bool:
    """Return whether the vault holds a LINE credential, or the config a token to move there."""
    from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

    return vault_has_credentials("line") or bool(
        (_config.load_metadata() or {}).get("channel_access_token")
    )


class LineAgent(BaseChannelAgent):
    """Channel agent with LINE Messaging API tools."""

    def __init__(self) -> None:
        super().__init__("LINE Agent")
        self._backend = LineChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires its vault surrogate and
            # boundary adapter on first use (see LineChannelBackend._api),
            # so building the tool list (``sea lint``, ``sea docs``, run
            # start) touches no daemon; the real token never enters this
            # process once migrated.
            self._backend._lazy_muse = True
            return
        cfg = _config.load()
        if cfg:  # pragma: no branch
            try:
                self._backend._api = _SdkLineApi(cfg["channel_access_token"])
            except Exception:
                pass

    def _is_authenticated(self) -> bool:
        """Return True if a LINE adapter is built, or a token is in the vault or config."""
        if self._backend._api_obj is not None:
            return True
        return self._backend._lazy_muse and _muse_sign_in_stored()

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_line_auth() -> str:
            """Check if LINE credentials are configured and valid.

            Returns:
                Authentication status or instructions.
            """
            if agent._backend._api is None:  # pragma: no branch
                return (
                    "Not authenticated with LINE. Use authenticate_line(channel_access_token=...) "
                    "to configure. Get a token from https://developers.line.biz/console/\n"
                    "Create a Messaging API channel, then find the Channel access token "
                    "on the channel's 'Messaging API' tab. To receive messages, pass "
                    "channel_secret=... (the 'Basic settings' tab) as well: webhook events "
                    "are verified with it."
                    + "\n"
                    + portal_handoff("https://developers.line.biz/console/")
                )
            try:
                quota = json.loads(agent._backend.get_quota())
                if quota.get("ok"):  # pragma: no branch
                    return json.dumps({"ok": True, "quota": quota})
                return json.dumps({"ok": True, "message": "LINE authenticated."})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_line(channel_access_token: str, channel_secret: str = "") -> str:
            """Store and validate LINE channel credentials.

            Args:
                channel_access_token: LINE channel access token from Developers Console.
                channel_secret: LINE channel secret; needed to receive messages (webhook
                    events are verified with it), not to send them.

            Returns:
                Validation result or error message.
            """
            if not channel_access_token.strip():  # pragma: no branch
                return "channel_access_token cannot be empty."
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            if muse_auth_enabled():
                return _muse_authenticate(
                    agent._backend, channel_access_token.strip(), channel_secret.strip()
                )
            try:
                api = _SdkLineApi(channel_access_token.strip())
                secret = channel_secret.strip()
                with sign_in_change(_config):  # a clear removes sign-in and inbox as one step
                    # A channel's secret is its own: with another one, the inbox is another bot's.
                    with saving_sign_in(_config, ("channel_secret",)):
                        _config.save(
                            {
                                "channel_access_token": channel_access_token.strip(),
                                "channel_secret": secret,
                            }
                        )
                    agent._backend._api = api
                return json.dumps({"ok": True, "message": "LINE credentials saved."})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def clear_line_auth() -> str:
            """Clear the stored LINE credentials.

            Returns:
                Status message.
            """
            # One step for a sign-in made meanwhile: the inbox removed here holds
            # nothing received for it.
            with sign_in_change(_config):
                clear_enrollment(_config.path, "line")
                drop_account_inbox(_config)
                agent._backend._api = None
            return "LINE authentication cleared."

        return [check_line_auth, authenticate_line, clear_line_auth]


def _make_backend() -> LineChannelBackend:
    """Create a backend for channel poll mode.

    Only the stored sign-in is checked here.  The caller's ``connect()``
    or ``_prepare_delivery()`` builds the adapter, once and from the
    sign-in stored then: one built here would outlive a clear or a
    replacement made in between.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    if _muse_sign_in_stored() if muse_auth_enabled() else _config.load():
        return LineChannelBackend()
    print("Not authenticated. Run: kiss-line -t 'authenticate'")
    sys.exit(1)


def main() -> None:
    """Run the LineAgent from the command line with chat persistence."""
    channel_main(
        LineAgent,
        "kiss-line",
        channel_name="LINE",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()
