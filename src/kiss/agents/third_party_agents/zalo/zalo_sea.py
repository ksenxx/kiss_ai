# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Zalo Agent — channel agent with Zalo Official Account API tools.

Provides authenticated access to Zalo OA via access token. Covers both
extensions/zalo/ (OA API) and extensions/zalouser/ (personal). Stores
config in ``$KISS_HOME/third_party_agents/zalo/config.json``.

Usage::

    agent = ZaloAgent()
    agent.run(prompt_template="Get OA info")
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import stat
import sys
import threading
from pathlib import Path
from typing import Any

import requests

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._account_inbox import (
    InboxBackend,
    drop_account_inbox,
    keep_message,
    saving_sign_in,
    sign_in_change,
    sign_in_id,
)
from kiss.agents.third_party_agents._backend_utils import (
    DeadlineRequestHandler,
    ThreadedHTTPServer,
    announced_length,
    drain_request_body,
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
    dump_bounded,
    write_private_file,
)
from kiss.core import guest
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

logger = logging.getLogger(__name__)

_DEFAULT_WEBHOOK_PORT = 18082
_MAX_BODY_BYTES = 1024 * 1024
_MAX_INBOX_MESSAGES = 1000

_ZALO_DIR = kiss_home() / "third_party_agents" / "zalo"
_API_BASE = "https://openapi.zalo.me/v2.0/oa"
_config = ChannelConfig(_ZALO_DIR, ("access_token",))


def _open_for_user(path: str, flags: int) -> int:
    """Open a local file the agent names to upload: the ``opener`` of its source.

    ``os.open`` for the owner; a guest's file (:mod:`kiss.core.guest`) is
    one the guest may read.  The open does not wait: a FIFO at *path*
    opens at once or not at all, so it never holds the tool's thread.
    """
    return guest.open_file(path, flags | getattr(os, "O_NONBLOCK", 0), "")


class ZaloSea(ChannelSea):
    """The ``/zalo`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/zalo help``."""
        return (
            "Sends and receives Zalo Official Account messages through the Zalo OA API with an "
            "access token and an embedded webhook server; use it as "
            'run_agent(agent="zalo", task="...") or the `kiss-zalo` CLI '
            "(`-t <task>` for one task, `--channel <id>` for a poll tick)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Zalo channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + ZaloAgent()._get_tools()


def _signed_by_zalo(oa_secret_key: str, body: bytes, signature: str) -> bool:
    """Return whether *signature* is Zalo's ``X-ZEvent-Signature`` header of *body*.

    Zalo signs every webhook event with the OA secret key: the header is
    ``mac=`` followed by the hex SHA-256 of app id + request body +
    timestamp + OA secret key, where the app id and the timestamp are the
    event's own ``app_id`` and ``timestamp`` fields.  Without an OA
    secret key nothing can be verified, so nothing is accepted; neither
    is a body that is no JSON object or whose fields cannot be encoded.

    Args:
        oa_secret_key: The stored OA secret key ("" when none is stored).
        body: The raw request body.
        signature: The request's ``X-ZEvent-Signature`` header ("" when absent).
    """
    if not oa_secret_key:
        return False
    try:
        event = json.loads(body)
        if not isinstance(event, dict):
            return False
        signed = b"".join(
            [
                str(event.get("app_id", "")).encode(),
                body,
                str(event.get("timestamp", "")).encode(),
                oa_secret_key.encode(),
            ]
        )
    except (ValueError, RecursionError):
        return False
    expected = hashlib.sha256(signed).hexdigest()
    return hmac.compare_digest(expected.encode(), signature.removeprefix("mac=").encode())


def _migrate_legacy_token() -> None:
    """Move an ``access_token`` still in config.json into the Muse vault.

    A token in the legacy config is the newest user intent (initial
    migration, or a rotation done while Muse was off): it is stored as a
    header-kind credential (Zalo sends the token in an ``access_token``
    request header) replacing any vault entry, and only then scrubbed
    from the file.  The ``oa_id`` metadata and the ``oa_secret_key`` (the
    inbound webhook-verification key) are kept and the file is deleted
    when nothing but the token was stored.  What is kept is written back
    as stored: as text, a ``true`` or a number in the key's place would
    become a string, and so a key anyone can guess.

    The read, the store and the scrub are one step for every other
    writer of the config (:func:`config_file_lock`): a save, an
    enrollment or a clear lands whole before the read (and is what gets
    migrated) or whole after the scrub (and survives it).
    """
    from kiss.agents.third_party_agents.muse_auth.client import store_credentials

    # Nothing is made for an account without a config, not its lock file either.
    if not _config.path.exists():
        return
    with config_file_lock(_config.path):
        try:
            cfg = json.loads(_config.path.read_text())
        except (OSError, ValueError, RecursionError):
            return
        if not isinstance(cfg, dict) or "access_token" not in cfg:
            return
        if cfg["access_token"]:
            credential = {"kind": "header", "header": "access_token"}
            store_credentials("zalo", {**credential, "token": str(cfg["access_token"])}, [])
        kept = {k: v for k, v in cfg.items() if k != "access_token" and v}
        # The raw primitives: the lock is held, and it is not reentrant.
        if kept:
            write_private_file(_config.path, json.dumps(kept, indent=2))
        else:
            _config.path.unlink(missing_ok=True)


def _keep_text_message(body: bytes, sign_in: str) -> bool:
    """Keep the text message of a verified webhook event in the account's inbox file.

    A gateway tick polls once and exits; the message waits in the file
    for the poll of a later tick's backend.

    Args:
        body: The request body, a JSON object (:func:`_signed_by_zalo`).
        sign_in: The :func:`sign_in_id` read before the key the event
            was checked with.

    Returns:
        False when the event has a text message that was not kept, and
        so must not be acknowledged: the inbox is full, the sign-in was
        cleared or replaced meanwhile, or the file cannot be written (the
        account was deleted).  True when it was kept or there is nothing
        to keep.
    """
    try:
        data = json.loads(body)
        if data.get("event_name", "") != "user_send_text":
            return True
        message = {
            "ts": str(data.get("timestamp", "")),
            "user": data.get("sender", {}).get("id", ""),
            "text": data.get("message", {}).get("text", ""),
        }
    except Exception:
        return True
    return keep_message(_config, message, _MAX_INBOX_MESSAGES, sign_in)


def _callback_settings(oa_id: str, app_id: str, oa_secret_key: str) -> dict[str, str]:
    """Return the IDs and the webhook key a sign-in stores: as given, else as stored now.

    An empty ID keeps the stored one; an empty key keeps the stored key
    only for the same OA and app.  A sign-in calls this as it is saved,
    under :func:`sign_in_change`: what it keeps is what is stored then
    (a key another sign-in stored while this one's token was checked),
    and the IDs and the key are those of one config: any other save of
    the config waits until both are read (:func:`config_file_lock`).
    When the IDs are another OA's or app's than the stored ones, what was
    received for the stored sign-in goes with it once the new one is
    saved (:func:`saving_sign_in` with :data:`_SIGN_IN_IDENTITY`) instead
    of being handed on as the new one's.

    Args:
        oa_id: The Official Account ID asked for ("" for the stored one).
        app_id: The application ID asked for ("" for the stored one).
        oa_secret_key: The OA secret key asked for ("" for the stored one).

    Returns:
        The non-empty ones of ``oa_id``, ``app_id`` and ``oa_secret_key``.
    """
    with config_file_lock(_config.path):
        stored = _config.load_metadata() or {}
        stored_ids = (stored.get("oa_id", ""), stored.get("app_id", ""))
        ids = (oa_id or stored_ids[0], app_id or stored_ids[1])
        if not oa_secret_key and ids == stored_ids:
            oa_secret_key = _config.load_secret("oa_secret_key")
    settings = {"oa_id": ids[0], "app_id": ids[1], "oa_secret_key": oa_secret_key}
    return {k: v for k, v in settings.items() if v}


# The config keys that tell one Zalo sign-in from another (another OA or app).
_SIGN_IN_IDENTITY = ("oa_id", "app_id")


class ZaloChannelBackend(InboxBackend):
    """Channel backend for Zalo OA API.

    Inbound messages arrive at an embedded webhook server, which keeps
    them in the account's inbox file until a poll takes them
    (:meth:`.InboxBackend.poll_messages`).

    ``_wire_lock`` orders what changes the sign-in of one backend: the
    deferred wiring, a sign-in (stored, then taken over) and a clear
    (removed, then dropped) each run whole under it.
    """

    _inbox_config = _config

    def __init__(self, api_base: str = "") -> None:
        self._api_base_override = api_base
        self._access_token: str = ""
        self._http_obj: Any = requests
        self._muse: bool = False
        self._lazy_muse: bool = False
        self._wire_lock = threading.Lock()
        self._webhook_server: ThreadedHTTPServer | None = None
        self._webhook_thread: threading.Thread | None = None
        self._connection_info: str = ""

    def _wire_deferred(self) -> None:
        """Run the Muse wiring :class:`ZaloAgent` deferred, once, before the first request.

        The agent sets ``_lazy_muse`` instead of wiring at construction,
        so building it for its tool list (``sea lint``, ``sea docs``,
        run start) touches no daemon.  Concurrent first requests wait on
        the lock and share the one surrogate; :meth:`_wire_muse`
        publishes ``_muse`` last, so a request that sees it set sees the
        whole wired state.

        Raises:
            MuseAuthError: When no Zalo credential can be wired, so
                no request leaves on the direct transport without one.
        """
        if not self._lazy_muse or self._muse:
            return
        with self._wire_lock:
            if not self._muse and not self._wire_muse():
                from kiss.agents.third_party_agents.muse_auth.client import MuseAuthError

                raise MuseAuthError(self._connection_info)

    @property
    def _http(self) -> Any:
        """The HTTP session: ``requests`` or the Muse boundary session (wired on first use)."""
        self._wire_deferred()
        return self._http_obj

    @_http.setter
    def _http(self, http: Any) -> None:
        self._http_obj = http

    def _api_base(self) -> str:
        """Return the OA API base URL, resolved at call time.

        Precedence: the constructor override, then ``$ZALO_API_BASE``,
        then the module-level ``_API_BASE`` — read per call so tests
        that repoint the module global after constructing a backend
        still take effect.

        Returns:
            The API base URL string.
        """
        return self._api_base_override or os.environ.get("ZALO_API_BASE") or _API_BASE

    def _headers(self) -> dict[str, str]:
        if self._muse:
            # ``_access_token`` holds a surrogate: the daemon swaps this
            # bearer for the real ``access_token`` header (a header-kind
            # vault credential) at the network boundary.
            return {"Authorization": f"Bearer {self._access_token}"}
        return {"access_token": self._access_token}

    def _wire_muse(self) -> bool:
        """Acquire a Zalo surrogate and wire the boundary session.

        An ``access_token`` still in the legacy config is moved into
        the vault first (:func:`_migrate_legacy_token`).  No network
        round trip happens here.

        Returns:
            True when the backend holds a surrogate and boundary session.
        """
        from kiss.agents.third_party_agents.muse_auth.client import (
            MuseBoundarySession,
            mint_surrogate,
        )

        _migrate_legacy_token()
        handle = mint_surrogate("zalo")
        if handle is None:
            self._connection_info = "No Zalo credential in the Muse vault or config."
            return False
        self._access_token = handle.token
        self._http = MuseBoundarySession("zalo")
        self._muse = True
        return True

    def connect(self) -> bool:
        """Load Zalo config and start webhook server."""
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        self._sign_in = sign_in_id(_config)  # read first: a later replacement makes it stale
        if muse_auth_enabled():
            if not self._wire_muse():
                return False
        else:
            cfg = _config.load()
            if not cfg:  # pragma: no branch
                self._connection_info = "No Zalo config found."
                return False
            self._access_token = cfg["access_token"]
        if not _config.load_secret("oa_secret_key"):
            self._connection_info = (
                "No Zalo OA secret key stored, so webhook events cannot be verified: "
                "run authenticate_zalo(access_token=..., oa_secret_key=...)."
            )
            return False
        self._connection_info = "Zalo OA configured"
        if not self._start_webhook_server():  # pragma: no branch
            return False
        return True

    def _start_webhook_server(self, port: int = _DEFAULT_WEBHOOK_PORT) -> bool:
        """Start the webhook HTTP server; it keeps only events signed with the OA secret key.

        The key is read from the config for each event, so replacing or
        removing it holds for a running listener; the id of the sign-in
        is read before it, and the event is kept under that id, so not
        for a sign-in that replaced the one it was checked for.  An event is answered
        200 only once its message is in the account's inbox file
        (:func:`_keep_text_message`), else 503 so Zalo sends it again.
        A body the sender did not send whole is refused with 400.
        """

        class Handler(DeadlineRequestHandler):  # a sender that stalls or trickles is dropped
            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                length = announced_length(self)
                if length is None or length > _MAX_BODY_BYTES:
                    # No body is read for a length that is malformed or absurd; the
                    # bounded drain lets the sender read the status (drain_request_body).
                    self.send_response(400 if length is None else 413)
                    self.end_headers()
                    drain_request_body(self, length)
                    return
                body = read_body(self, length)
                sign_in = sign_in_id(_config)
                if body is None or not _signed_by_zalo(
                    _config.load_secret("oa_secret_key"),
                    body,
                    self.headers.get("X-ZEvent-Signature", ""),
                ):
                    self.send_response(400 if body is None else 401)
                    self.end_headers()
                    return
                self.send_response(200 if _keep_text_message(body, sign_in) else 503)
                self.end_headers()

            def log_message(self, *args: Any) -> None:  # type: ignore[override]
                pass

        self.disconnect()
        self._webhook_server, self._webhook_thread, error = start_http_server(
            ("0.0.0.0", port),
            Handler,
            log=logger,
            started_log="Zalo webhook server started on port %d",
            error_prefix="Zalo webhook bind failed",
            error_log="Could not start Zalo webhook server: %s",
        )
        if error is not None:
            self._connection_info = error
            return False
        return True

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Zalo text message.

        Raises:
            RuntimeError: If the Zalo API reports a send failure.
        """
        result = json.loads(self.send_text_message(channel_id, text))
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Zalo send failed"))

    def disconnect(self) -> None:
        """Stop the embedded webhook server and release backend resources."""
        self._webhook_server, self._webhook_thread = stop_http_server(
            self._webhook_server, self._webhook_thread
        )

    def send_text_message(self, to_user_id: str, text: str) -> str:
        """Send a text message to a Zalo user.

        Args:
            to_user_id: Zalo user ID.
            text: Message text.

        Returns:
            JSON string with ok status.
        """
        try:
            resp = self._http.post(
                f"{self._api_base()}/message/text",
                headers=self._headers(),
                json={"recipient": {"user_id": to_user_id}, "message": {"text": text}},
                timeout=30,
            )
            data = resp.json()
            if data.get("error") == 0:  # pragma: no branch
                msg_id = data.get("data", {}).get("message_id", "")
                return json.dumps({"ok": True, "message_id": msg_id})
            return json.dumps({"ok": False, "error": data.get("message", "Unknown error")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def send_image_message(self, to_user_id: str, image_url: str, caption: str = "") -> str:
        """Send an image message to a Zalo user.

        Args:
            to_user_id: Zalo user ID.
            image_url: URL of the image to send.
            caption: Optional image caption.

        Returns:
            JSON string with ok status.
        """
        try:
            attachment: dict[str, Any] = {
                "type": "template",
                "payload": {
                    "template_type": "media",
                    "elements": [{"media_type": "image", "url": image_url}],
                },
            }
            msg: dict[str, Any] = {"attachment": attachment}
            if caption:  # pragma: no branch
                msg["text"] = caption
            resp = self._http.post(
                f"{self._api_base()}/message",
                headers=self._headers(),
                json={"recipient": {"user_id": to_user_id}, "message": msg},
                timeout=30,
            )
            data = resp.json()
            return json.dumps(
                {
                    "ok": data.get("error") == 0,
                    "message": data.get("message", ""),
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_follower_profile(self, user_id: str) -> str:
        """Get a Zalo follower's profile.

        Args:
            user_id: Zalo user ID.

        Returns:
            JSON string with user profile.
        """
        try:
            resp = self._http.get(
                f"{self._api_base()}/getprofile",
                headers=self._headers(),
                params={"user_id": user_id},
                timeout=30,
            )
            data = resp.json()
            if data.get("error") == 0:  # pragma: no branch
                return dump_bounded({"ok": True, "profile": data.get("data", {})})
            return json.dumps({"ok": False, "error": data.get("message", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_followers(self, offset: int = 0, count: int = 50) -> str:
        """Get followers of the Zalo OA.

        Args:
            offset: Pagination offset. Default: 0.
            count: Number of followers to return (max 50). Default: 50.

        Returns:
            JSON string with follower list.
        """
        try:
            resp = self._http.get(
                f"{self._api_base()}/getfollowers",
                headers=self._headers(),
                params={"offset": offset, "count": min(count, 50)},
                timeout=30,
            )
            data = resp.json()
            if data.get("error") == 0:  # pragma: no branch
                return dump_bounded({"ok": True, **data.get("data", {})})
            return json.dumps({"ok": False, "error": data.get("message", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_oa_info(self) -> str:
        """Get Zalo Official Account information.

        Returns:
            JSON string with OA info (name, id, description, etc).
        """
        try:
            resp = self._http.get(
                f"{self._api_base()}/getoa",
                headers=self._headers(),
                timeout=30,
            )
            data = resp.json()
            if data.get("error") == 0:  # pragma: no branch
                return dump_bounded({"ok": True, "oa": data.get("data", {})})
            return json.dumps({"ok": False, "error": data.get("message", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_recent_messages(self, offset: int = 0, count: int = 10) -> str:
        """Get recent messages from the OA.

        Args:
            offset: Pagination offset. Default: 0.
            count: Number of messages. Default: 10.

        Returns:
            JSON string with message list.
        """
        try:
            resp = self._http.get(
                f"{self._api_base()}/listrecentchat",
                headers=self._headers(),
                params={"offset": offset, "count": count},
                timeout=30,
            )
            data = resp.json()
            if data.get("error") == 0:  # pragma: no branch
                return dump_bounded({"ok": True, "conversations": data.get("data", {})})
            return json.dumps({"ok": False, "error": data.get("message", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_conversation(self, user_id: str, offset: int = 0, count: int = 20) -> str:
        """Get conversation history with a specific user.

        Args:
            user_id: Zalo user ID.
            offset: Pagination offset. Default: 0.
            count: Number of messages. Default: 20.

        Returns:
            JSON string with conversation messages.
        """
        try:
            resp = self._http.get(
                f"{self._api_base()}/conversation",
                headers=self._headers(),
                params={"user_id": user_id, "offset": str(offset), "count": str(count)},
                timeout=30,
            )
            data = resp.json()
            if data.get("error") == 0:  # pragma: no branch
                return dump_bounded({"ok": True, "messages": data.get("data", {})})
            return json.dumps({"ok": False, "error": data.get("message", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def upload_image(self, file_path: str) -> str:
        """Upload an image file to Zalo.

        Args:
            file_path: Local path to the image file (for a guest of the
                machine, the absolute path of a file the guest may read).

        Returns:
            JSON string with ok status and attachment_id.
        """
        try:
            with open(file_path, "rb", opener=_open_for_user) as f:
                if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                    raise OSError(f"not a regular file: {file_path}")
                resp = self._http.post(
                    f"{self._api_base()}/upload/image",
                    headers=self._headers(),
                    files={"file": (Path(file_path).name, f)},
                    timeout=60,
                )
            data = resp.json()
            if data.get("error") == 0:  # pragma: no branch
                attachment_id = data.get("data", {}).get("attachment_id", "")
                return json.dumps({"ok": True, "attachment_id": attachment_id})
            return json.dumps({"ok": False, "error": data.get("message", "")})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


def _muse_authenticate(
    backend: ZaloChannelBackend, access_token: str, oa_id: str, oa_secret_key: str, app_id: str = ""
) -> str:
    """Enroll a Zalo OA token into the Muse vault once Zalo accepts it.

    A direct ``GET /getoa`` (:func:`probe_credential`) checks the token
    BEFORE anything is stored, so a token Zalo rejects leaves the
    previous enrollment and ``config.json`` untouched.  Only then does
    :func:`enroll_credential` store the token as a header-kind
    credential (Zalo's ``access_token`` request header; the store
    atomically replaces any previous vault entry and the token never
    reaches ``config.json``) together with the ``oa_id`` and
    ``oa_secret_key`` metadata (or the file's removal), under the config
    lock: a failed metadata write leaves the vault untouched, and a
    refused store puts the old file back, so the old token stays paired
    with the old ``oa_id``.  A daemon failure after the probe is reported
    without clearing the vault: whichever credential it holds is worth
    keeping.  The settings that were not given are those stored as the
    enrollment is made (:func:`_callback_settings`), and the backend is
    wired before a clear of the same agent can begin.

    Args:
        backend: The agent's Zalo backend to (re)wire.
        access_token: Zalo OA access token.
        oa_id: Official Account ID; empty keeps the stored one.
        oa_secret_key: OA secret key (inbound verification); empty keeps
            the stored key for the same OA and app.
        app_id: Application ID bound to the signing key; empty keeps the stored one.

    Returns:
        JSON string with the validation result.
    """
    from kiss.agents.third_party_agents._channel_agent_utils import (
        enroll_credential,
        probe_credential,
    )

    oa, _ = probe_credential(f"{backend._api_base()}/getoa", {"access_token": access_token})
    if not (isinstance(oa, dict) and oa.get("error") == 0):
        return json.dumps({"ok": False, "error": "Could not verify credentials."})
    try:
        with backend._wire_lock, sign_in_change(_config):
            settings = _callback_settings(oa_id, app_id, oa_secret_key)
            with saving_sign_in(_config, _SIGN_IN_IDENTITY):
                enroll_credential(
                    _config.path,
                    settings or None,
                    "zalo",
                    {"kind": "header", "header": "access_token", "token": access_token},
                )
            wired = backend._wire_muse()
        if not wired:  # pragma: no cover - credential was just stored
            return json.dumps({"ok": False, "error": backend._connection_info})
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)})
    return json.dumps({"ok": True, "message": "Zalo credentials saved (Muse-auth)."})


class ZaloAgent(BaseChannelAgent):
    """Channel agent with Zalo OA API tools."""

    def __init__(self) -> None:
        super().__init__("Zalo Agent")
        self._backend = ZaloChannelBackend()
        from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

        if muse_auth_enabled():
            # Muse-auth mode: the backend wires its vault surrogate and
            # boundary session on first use (see ZaloChannelBackend._http),
            # so building the tool list (``sea lint``, ``sea docs``, run
            # start) touches no daemon; the real token never enters this
            # process once migrated.
            self._backend._lazy_muse = True
            return
        cfg = _config.load()
        if cfg:  # pragma: no branch
            self._backend._access_token = cfg["access_token"]

    def _is_authenticated(self) -> bool:
        """Return True if a Zalo token is loaded, enrolled in the vault, or in the config."""
        if self._backend._access_token:
            return True
        if not self._backend._lazy_muse:
            return False
        from kiss.agents.third_party_agents.muse_auth.client import vault_has_credentials

        return vault_has_credentials("zalo") or bool(
            (_config.load_metadata() or {}).get("access_token")
        )

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_zalo_auth() -> str:
            """Check if Zalo credentials are configured and valid.

            Returns:
                Authentication status or instructions.
            """
            if not agent._is_authenticated():  # pragma: no branch
                return (
                    "Not authenticated with Zalo. Use authenticate_zalo(access_token=...) "
                    "to configure. Get a token from https://developers.zalo.me/ — "
                    "create an Official Account app and find the access token in its settings. "
                    "To receive messages, pass oa_secret_key=... (the OA secret key of the "
                    "app's webhook settings) as well: webhook events are verified with it."
                    + "\n"
                    + portal_handoff("https://developers.zalo.me/")
                )
            try:
                result = json.loads(agent._backend.get_oa_info())
                if result.get("ok"):  # pragma: no branch
                    oa = result.get("oa", {})
                    return json.dumps(
                        {"ok": True, "name": oa.get("name", ""), "oa_id": oa.get("oa_id", "")}
                    )
                return json.dumps({"ok": False, "error": "Authentication failed."})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_zalo(
            access_token: str, oa_id: str = "", oa_secret_key: str = "", app_id: str = ""
        ) -> str:
            """Store and validate Zalo OA credentials.

            Args:
                access_token: Zalo OA access token from developer portal.
                oa_id: Official Account ID; empty keeps the stored ID.
                oa_secret_key: OA secret key of the app's webhook settings; needed to
                    receive messages (webhook events are verified with it), not to send
                    them. Empty keeps the stored key only for the same OA and app.
                app_id: Application ID; empty keeps the stored ID. Changing either ID
                    without a new key blocks incoming webhooks until a key is given.

            Returns:
                Validation result or error message.
            """
            token = access_token.strip()
            if not token:  # pragma: no branch
                return "access_token cannot be empty."
            asked = (oa_id.strip(), app_id.strip(), oa_secret_key.strip())
            backend = agent._backend
            from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

            if muse_auth_enabled():
                return _muse_authenticate(backend, token, asked[0], asked[2], asked[1])
            # The token is checked on a backend of its own: the agent's backend
            # takes it over only once Zalo accepted it, as the config is saved.
            candidate = ZaloChannelBackend(backend._api_base_override)
            candidate._access_token = token
            try:
                if not json.loads(candidate.get_oa_info()).get("ok"):
                    return json.dumps({"ok": False, "error": "Could not verify credentials."})
                with backend._wire_lock, sign_in_change(_config):
                    settings = _callback_settings(*asked)
                    with saving_sign_in(_config, _SIGN_IN_IDENTITY):
                        _config.save({"access_token": token, "oa_id": "", **settings})
                    backend._access_token = token
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})
            return json.dumps({"ok": True, "message": "Zalo credentials saved."})

        def clear_zalo_auth() -> str:
            """Clear the stored Zalo credentials.

            Returns:
                Status message.
            """
            backend = agent._backend
            with backend._wire_lock, sign_in_change(_config):
                clear_enrollment(_config.path, "zalo")
                drop_account_inbox(_config)
                backend._access_token = ""
                backend._http = requests
                backend._muse = False
            return "Zalo authentication cleared."

        return [check_zalo_auth, authenticate_zalo, clear_zalo_auth]


def _make_backend() -> ZaloChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = ZaloChannelBackend()
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    if muse_auth_enabled():
        if backend._wire_muse():
            return backend
        print("Not authenticated. Run: kiss-zalo -t 'authenticate'")
        sys.exit(1)
    cfg = _config.load()
    if not cfg:  # pragma: no branch
        print("Not authenticated. Run: kiss-zalo -t 'authenticate'")
        sys.exit(1)
    backend._access_token = cfg["access_token"]
    return backend


def main() -> None:
    """Run the ZaloAgent from the command line with chat persistence."""
    channel_main(
        ZaloAgent,
        "kiss-zalo",
        channel_name="Zalo",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()
