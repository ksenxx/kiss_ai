# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests reproducing bugs in irc/feishu/zalo/line agents — no mocks.

Bugs covered:
(A) IRC use_tls persisted as str(bool) so "False" is truthy -> TLS on plain sockets.
(B) IRC PRIVMSG text parsed with lstrip(":") corrupting text starting with ":".
(C) IRC substring check "PRIVMSG" in line misclassifies non-PRIVMSG lines.
(D) IRC send_message silently no-ops when not connected (breaks retry contract).
(E/F) Feishu send_message swallows failures / must raise when unconfigured.
(G) Zalo send_message discards error JSON and never raises.
(H) LINE send_message silently returns when unconfigured / swallows errors.
(I) Zalo/LINE poll_messages ignore channel_id when draining the webhook queue.
(J) LINE webhook listener queued any POSTed event without checking X-Line-Signature.
(K) Zalo webhook listener queued any POSTed event without checking X-ZEvent-Signature.
(L) Moving a LINE/Zalo token to the Muse vault rewrote a non-string stored beside it as text,
    which then passed as the webhook verification key.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pytest

from kiss.agents.third_party_agents._channel_agent_utils import ChannelConfig
from kiss.agents.third_party_agents.feishu.feishu_sea import FeishuChannelBackend
from kiss.agents.third_party_agents.irc.irc_sea import IRCChannelBackend
from kiss.agents.third_party_agents.irc.irc_sea import _config as _irc_config
from kiss.agents.third_party_agents.line.line_sea import LineChannelBackend
from kiss.agents.third_party_agents.line.line_sea import _config as _line_config
from kiss.agents.third_party_agents.muse_auth import __main__ as muse_cli
from kiss.agents.third_party_agents.zalo.zalo_sea import ZaloAgent, ZaloChannelBackend
from kiss.agents.third_party_agents.zalo.zalo_sea import _config as _zalo_config
from kiss.tests.agents.third_party_agents.irc_test_utils import IRCServer, read_lines
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools, loopback_policy
from kiss.tests.agents.third_party_agents.recording_http import (
    RecordingHandler,
    RecordingServer,
    recording_server,
)


class TestIRCBugs:
    """IRC bugs (A)-(D) against a real loopback TCP listener.

    Nothing answers a TLS ClientHello, so a regression of (A) fails
    ``connect`` only after the backend's 30 s handshake timeout.
    """

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path):
        """Clean IRC config, a loopback IRC listener and a backend per test."""
        with closing(IRCServer()) as self.server:
            self.backend = IRCChannelBackend()
            try:
                yield
            finally:
                self.backend.disconnect()

    def test_use_tls_false_connects_plaintext(self) -> None:
        """(A) connect_irc(use_tls=False) must not attempt TLS."""
        result = json.loads(
            self.backend.connect_irc(
                server="127.0.0.1", port=self.server.port, nick="kissbot", use_tls=False
            )
        )
        assert result["ok"] is True, result
        with self.server.accept() as conn:
            assert "NICK kissbot" in read_lines(conn, "NICK")
        cfg = json.loads(_irc_config.path.read_text())
        assert cfg["use_tls"].lower() in ("", "false")

    def test_legacy_str_false_config_connects_plaintext(self) -> None:
        """(A) legacy configs storing use_tls="False" must connect plaintext."""
        _irc_config.save(
            {
                "server": "127.0.0.1",
                "nick": "kissbot",
                "port": str(self.server.port),
                "password": "",
                "use_tls": "False",
            }
        )
        assert self.backend.connect() is True, self.backend._connection_info
        with self.server.accept() as conn:
            assert "NICK kissbot" in read_lines(conn, "NICK")

    def test_privmsg_text_and_command_parsing(self) -> None:
        """(B)+(C) text keeps a single leading ':'; non-PRIVMSG lines ignored."""
        result = json.loads(
            self.backend.connect_irc(
                server="127.0.0.1", port=self.server.port, nick="kissbot", use_tls=False
            )
        )
        assert result["ok"] is True, result
        with self.server.accept() as conn:
            conn.sendall(b":alice!u@h PRIVMSG #ch ::) hello\r\n")
            conn.sendall(b":srv NOTICE kissbot :please use PRIVMSG to chat\r\n")
            # Sentinel PRIVMSG on the same TCP connection: FIFO ordering guarantees
            # the NOTICE was processed before the sentinel is queued, so once the
            # sentinel arrives we know the NOTICE was (correctly) not enqueued.
            conn.sendall(b":bob!u@h PRIVMSG #ch :sentinel\r\n")
            messages: list = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and len(messages) < 2:
                more, _ = self.backend.poll_messages("", "")
                messages.extend(more)
                time.sleep(0.1)
        assert [m["text"] for m in messages] == [":) hello", "sentinel"], messages
        assert messages[0]["user"] == "alice"
        assert messages[0]["target"] == "#ch"
        assert messages[1]["user"] == "bob"


def test_irc_send_message_unconnected_raises() -> None:
    """(D) send_message must raise when not connected so retries work."""
    backend = IRCChannelBackend()
    with pytest.raises(RuntimeError):
        backend.send_message("#ch", "hi")


class TestIRCFreshDaemonTools:
    """A fresh daemon-side agent's IRC tools must really reach the server.

    The ``kiss.server.sorcar.run`` SEA contract builds a FRESH
    ``IRCAgent`` inside the daemon via this module's ``IrcSea().tools([])``.
    That backend starts disconnected, so its messaging tools must
    connect on demand from the persisted config instead of silently
    reporting success while sending nothing.
    """

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path):
        """Clean IRC config and a loopback IRC listener per test."""
        with closing(IRCServer()) as self.server:
            yield

    def test_tools_post_message_connects_on_demand(self) -> None:
        """``IrcSea().tools([])``' fresh backend lazily connects and really sends."""
        from kiss.agents.third_party_agents.irc import irc_sea

        _irc_config.save(
            {
                "server": "127.0.0.1",
                "nick": "kissbot",
                "port": str(self.server.port),
                "password": "",
                "use_tls": "false",
            }
        )
        tools = {t.__name__: t for t in irc_sea.IrcSea().tools([])}
        assert "post_message" in tools, "authenticated backend tools expected"
        backend: IRCChannelBackend = tools["post_message"].__self__
        try:
            result = json.loads(tools["post_message"]("#chan", "from daemon"))
            assert result["ok"] is True, result
            with self.server.accept() as conn:
                assert "PRIVMSG #chan :from daemon" in read_lines(conn, "PRIVMSG"), (
                    "the lazily-connected backend must really send the line"
                )
        finally:
            tools["clear_irc_auth"]()
            backend.disconnect()
        assert backend._reader_thread is None

    def test_fresh_backend_post_message_fails_loudly_without_config(self) -> None:
        """No config: the tool must report an error, never a false ok."""
        backend = IRCChannelBackend()
        backend._nick = "kissbot"
        result = json.loads(backend.post_message("#chan", "hi"))
        assert result["ok"] is False
        assert "Not connected to IRC" in result["error"]


class _JSONResponder(RecordingHandler):
    body: bytes = b"{}"

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        self.record_request(self._read_body(), headers=dict(self.headers))
        self._reply(200, type(self).body.decode())


def _zalo_backend(server: RecordingServer | None = None) -> ZaloChannelBackend:
    """Return an authenticated Zalo backend, pointed at *server* when given."""
    backend = ZaloChannelBackend(api_base=f"{server.base_url}/v2.0/oa" if server else "")
    backend._access_token = "tok"
    return backend


@contextmanager
def _zalo_api(body: bytes) -> Iterator[tuple[ZaloChannelBackend, RecordingServer]]:
    """Serve *body* to every POST; yield a backend whose API base is that server, and the server."""
    handler = type("Handler", (_JSONResponder,), {"body": body})
    with recording_server(handler) as server:
        yield _zalo_backend(server), server


class TestZaloBugs:
    """Zalo bugs (G) send errors swallowed and (I) poll ignores channel_id."""

    def test_send_message_raises_on_api_error(self) -> None:
        """(G) send_message must raise when the Zalo API reports an error."""
        with _zalo_api(b'{"error": 1, "message": "token expired"}') as (backend, _):
            with pytest.raises(RuntimeError, match="token expired"):
                backend.send_message("U1", "hello")

    def test_send_message_success_does_not_raise(self) -> None:
        """(G) send_message succeeds silently when the API accepts the message it was sent."""
        with _zalo_api(b'{"error": 0, "data": {"message_id": "m1"}}') as (backend, server):
            backend.send_message("U1", "hello")
        assert [(r["method"], r["path"], r["body"]) for r in server.requests] == [
            (
                "POST",
                "/v2.0/oa/message/text",
                {"recipient": {"user_id": "U1"}, "message": {"text": "hello"}},
            )
        ]
        assert server.header("access_token") == "tok"

    def test_poll_messages_filters_by_channel_id(self) -> None:
        """(I) poll_messages must only return messages from the given user."""
        backend = _zalo_backend()
        backend._message_queue.put({"ts": "1", "user": "A", "text": "from A"})
        backend._message_queue.put({"ts": "2", "user": "B", "text": "from B"})
        messages, _ = backend.poll_messages("B", "")
        assert [m["user"] for m in messages] == ["B"]

    def test_poll_messages_empty_channel_returns_all(self) -> None:
        """(I) poll_messages with empty channel_id returns everything."""
        backend = _zalo_backend()
        backend._message_queue.put({"ts": "1", "user": "A", "text": "from A"})
        backend._message_queue.put({"ts": "2", "user": "B", "text": "from B"})
        messages, _ = backend.poll_messages("", "")
        assert [m["user"] for m in messages] == ["A", "B"]


class TestLineBugs:
    """LINE bugs (H) silent send failures and (I) poll ignores channel_id."""

    def setup_method(self) -> None:
        self.backend = LineChannelBackend()

    def _put(self, user: str, group_id: str, room_id: str, text: str) -> None:
        self.backend._message_queue.put(
            {
                "ts": "1",
                "user": user,
                "text": text,
                "reply_token": "",
                "group_id": group_id,
                "room_id": room_id,
            }
        )

    def test_send_message_unconfigured_raises(self) -> None:
        """(H) send_message must raise when the LINE API is not configured."""
        with pytest.raises(RuntimeError):
            self.backend.send_message("U1", "hello")

    def test_poll_messages_filters_by_group(self) -> None:
        """(I) poll_messages("G1") returns only messages from group G1."""
        self._put("U1", "", "", "dm")
        self._put("U2", "G1", "", "group msg")
        self._put("U3", "", "R1", "room msg")
        messages, _ = self.backend.poll_messages("G1", "")
        assert [m["text"] for m in messages] == ["group msg"]

    def test_poll_messages_filters_by_user(self) -> None:
        """(I) poll_messages("U1") returns only the DM from user U1."""
        self._put("U1", "", "", "dm")
        self._put("U2", "G1", "", "group msg")
        messages, _ = self.backend.poll_messages("U1", "")
        assert [m["text"] for m in messages] == ["dm"]

    def test_poll_messages_empty_channel_returns_all(self) -> None:
        """(I) poll_messages("") returns all queued messages."""
        self._put("U1", "", "", "dm")
        self._put("U2", "G1", "", "group msg")
        self._put("U3", "", "R1", "room msg")
        messages, _ = self.backend.poll_messages("", "")
        assert [m["text"] for m in messages] == ["dm", "group msg", "room msg"]


_LINE_EVENT = (
    b'{"events":[{"type":"message","timestamp":1,"replyToken":"rt",'
    b'"source":{"userId":"U-allowed"},"message":{"type":"text","text":"run this"}}]}'
)


# The worked example of LINE's "Verify webhook signature" page (developers.line.biz):
# its channel secret, the webhook body the console's Verify button sends, its signature.
_LINE_DOC_SECRET = "8c570fa6dd201bb328f1c1eac23a96d8"
_LINE_DOC_BODY = b'{"destination":"U8e742f61d673b39c7fff3cecb7536ef0","events":[]}'
_LINE_DOC_SIGNATURE = "GhRKmvmHys4Pi8DxkF4+EayaH0OqtJtaZxgTD9fMDLs="


def _line_signature(secret: str, body: bytes) -> str:
    """Return LINE's ``X-Line-Signature`` of *body*: Base64(HMAC-SHA256(channel secret, body))."""
    return base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest()).decode()


def _post_event(port: int, header: str, body: bytes, signature: str | None) -> int:
    """POST *body* to the listener on *port*, *signature* in *header*; return the HTTP status."""
    request = urllib.request.Request(f"http://127.0.0.1:{port}/", data=body, method="POST")
    if signature is not None:
        request.add_header(header, signature)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.status)
    except urllib.error.HTTPError as error:
        return error.code


# What config.json may hold where a secret belongs without being one: nothing, a value that is
# not a JSON string (read or rewritten as text, null, false, true and 7 would be the keys "None",
# "False", "True" and "7"), or a string no key can be made of.
_NO_SECRET = ["absent", "null", "false", "true", "number", "lone surrogate"]
_GUESSED_KEYS = ["", "None", "False", "True", "7"]

# The policy of the Muse daemon the migration tests start (the muse_env fixture reads it); they
# send nothing through the daemon, so no service needs a loopback host.
MUSE_POLICY = loopback_policy()


def _without_secret(token_key: str, secret_key: str) -> list[str]:
    """Return the config.json texts of :data:`_NO_SECRET`: a token, and no usable secret."""
    values = ["", "null", "false", "true", "7", '"\\ud800"']
    secrets = [f', "{secret_key}": {value}' if value else "" for value in values]
    return [f'{{"{token_key}": "tok"{secret}}}' for secret in secrets]


def _hand_edit(config: ChannelConfig, text: str) -> None:
    """Write *text* as the channel's ``config.json``, as an edit by hand would leave it."""
    config.path.parent.mkdir(parents=True, exist_ok=True)
    config.path.write_text(text)


class TestLineWebhookSignature:
    """(J) Only events signed with the stored channel secret reach the message queue.

    A real listener on an ephemeral port takes real HTTP requests.  The
    sender id the gateway's allow-list trusts comes from the event body,
    so an event nobody signed must never be queued.  ``connect()`` itself
    is not called with a secret here: it binds the fixed port 18081.
    """

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path):
        """A backend per test, under a clean home, whose listener is stopped afterwards."""
        self.backend = LineChannelBackend()
        try:
            yield
        finally:
            self.backend.disconnect()

    def _post(self, body: bytes, signature: str | None) -> int:
        """POST *body* to the started listener; return the HTTP status it answers."""
        server = self.backend._webhook_server
        assert server is not None
        return _post_event(server.server_address[1], "X-Line-Signature", body, signature)

    def test_only_events_signed_with_the_channel_secret_are_queued(self) -> None:
        """Unsigned and wrongly signed events get 401; the signed one is delivered."""
        _line_config.save({"channel_access_token": "tok", "channel_secret": _LINE_DOC_SECRET})
        assert self.backend._start_webhook_server(0) is True
        forged = [
            None,
            "",
            _line_signature("guess", _LINE_EVENT),
            _line_signature(_LINE_DOC_SECRET, _LINE_EVENT + b" "),
            "sign\u00e9",
        ]
        assert [self._post(_LINE_EVENT, signature) for signature in forged] == [401] * 5
        assert self.backend.poll_messages("", "")[0] == []
        assert self._post(_LINE_DOC_BODY, _LINE_DOC_SIGNATURE) == 200
        signature = _line_signature(_LINE_DOC_SECRET, _LINE_EVENT)
        assert self._post(_LINE_EVENT, signature) == 200
        # The secret is read per event: replacing or removing it holds for the running listener.
        _line_config.save({"channel_access_token": "tok", "channel_secret": "rotated"})
        assert self._post(_LINE_EVENT, signature) == 401
        assert self._post(_LINE_EVENT, _line_signature("rotated", _LINE_EVENT)) == 200
        _line_config.clear()
        assert self._post(_LINE_EVENT, _line_signature("rotated", _LINE_EVENT)) == 401
        messages, _ = self.backend.poll_messages("", "")
        assert [(m["user"], m["text"]) for m in messages] == [("U-allowed", "run this")] * 2

    @pytest.mark.parametrize(
        "config", _without_secret("channel_access_token", "channel_secret"), ids=_NO_SECRET
    )
    def test_without_a_stored_secret_every_event_is_refused(self, config: str) -> None:
        """No secret, or a stored value that is no string: nothing to verify with, all refused."""
        _hand_edit(_line_config, config)
        assert self.backend._start_webhook_server(0) is True
        assert self._post(_LINE_EVENT, None) == 401
        for guess in _GUESSED_KEYS:
            assert self._post(_LINE_EVENT, _line_signature(guess, _LINE_EVENT)) == 401
        assert self.backend.poll_messages("", "")[0] == []

    def test_moving_the_token_to_the_muse_vault_makes_no_secret(self, muse_env: Path) -> None:
        """Muse-auth rewrites config.json without the token: what was no secret is none after."""
        for by_import in (False, True):  # connect() moves the token, or the import command does
            for config in _without_secret("channel_access_token", "channel_secret"):
                _hand_edit(_line_config, config)
                if by_import:
                    assert muse_cli.main(["import", "line"]) == 0
                assert self.backend.connect() is False
                assert "No LINE channel secret stored" in self.backend.connection_info
                assert "channel_access_token" not in (_line_config.load_metadata() or {})
                assert self.backend._start_webhook_server(0) is True
                for guess in _GUESSED_KEYS:
                    assert self._post(_LINE_EVENT, _line_signature(guess, _LINE_EVENT)) == 401
        assert self.backend.poll_messages("", "")[0] == []


# Zalo publishes the rule, mac = sha256(appId + data + timeStamp + OAsecretKey), but no worked
# example.  The event below has the app id and timestamp of the example in Zalo's documentation,
# the key is made up, and the digest was computed outside Python (sha256sum and openssl agree).
_ZALO_SECRET = "oa-secret-key"
_ZALO_EVENT = (
    b'{"app_id":"360846524940903967","sender":{"id":"U-allowed"},"event_name":"user_send_text",'
    b'"message":{"text":"run this"},"timestamp":"154390853474"}'
)
_ZALO_EVENT_DIGEST = "1042b95513c06d601bb49233bf167657aa0ded157e9d9b193008af84a7443d40"


def _zalo_signature(secret: str, body: bytes) -> str:
    """Return Zalo's ``X-ZEvent-Signature`` of the event *body* under the OA secret key *secret*."""
    event = json.loads(body)
    signed = event["app_id"].encode() + body + event["timestamp"].encode() + secret.encode()
    return "mac=" + hashlib.sha256(signed).hexdigest()


class _ZaloOA(_JSONResponder):
    """Zalo's ``GET /getoa`` for an access token it accepts."""

    body = b'{"error": 0, "data": {"name": "OA"}}'

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        self.do_POST()


class TestZaloWebhookSignature:
    """(K) Only events signed with the stored OA secret key reach the message queue.

    As for LINE: a real listener on an ephemeral port takes real HTTP
    requests, and the sender id the gateway's allow-list trusts comes
    from the event body.
    """

    @pytest.fixture(autouse=True)
    def _isolated(self, isolated_kiss_home: Path):
        """A backend per test, under a clean home, whose listener is stopped afterwards."""
        self.backend = ZaloChannelBackend()
        try:
            yield
        finally:
            self.backend.disconnect()

    def _post(self, body: bytes, signature: str | None) -> int:
        """POST *body* to the started listener; return the HTTP status it answers."""
        server = self.backend._webhook_server
        assert server is not None
        return _post_event(server.server_address[1], "X-ZEvent-Signature", body, signature)

    def test_only_events_signed_with_the_oa_secret_key_are_queued(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The key comes in through authenticate_zalo; only an event signed with it is delivered."""
        with recording_server(_ZaloOA) as zalo:
            monkeypatch.setenv("ZALO_API_BASE", f"{zalo.base_url}/v2.0/oa")
            authenticate = auth_tools(ZaloAgent())["authenticate_zalo"]
            # Without a key the config is what it was before keys existed.
            assert json.loads(authenticate("tok-0"))["ok"] is True
            assert _zalo_config.load() == {"access_token": "tok-0", "oa_id": ""}
            assert json.loads(authenticate("tok", oa_secret_key=_ZALO_SECRET))["ok"] is True
            # A Zalo access token lasts a day: renewing it without the key keeps the key.
            assert json.loads(authenticate("tok-2"))["ok"] is True
        assert _zalo_config.load() == {
            "access_token": "tok-2",
            "oa_id": "",
            "oa_secret_key": _ZALO_SECRET,
        }
        assert self.backend._start_webhook_server(0) is True
        signature = _zalo_signature(_ZALO_SECRET, _ZALO_EVENT)
        assert signature == "mac=" + _ZALO_EVENT_DIGEST
        key = _ZALO_SECRET.encode()
        forged = [
            None,
            "",
            _zalo_signature("guess", _ZALO_EVENT),
            "mac=" + hashlib.sha256(_ZALO_EVENT + key).hexdigest(),
            "mac=" + hmac.new(key, _ZALO_EVENT, hashlib.sha256).hexdigest(),
            "sign\u00e9",
        ]
        assert [self._post(_ZALO_EVENT, mac) for mac in forged] == [401] * 6
        assert self._post(_ZALO_EVENT + b" ", signature) == 401
        # Bodies the check cannot judge: no JSON, no object, an app_id that cannot be encoded.
        for body in (b"not json", b"[]", _ZALO_EVENT.replace(b"360846524940903967", b"\\ud800")):
            assert self._post(body, "mac=" + hashlib.sha256(body + key).hexdigest()) == 401
        assert self.backend.poll_messages("", "")[0] == []
        assert self._post(_ZALO_EVENT, signature) == 200
        assert self._post(_ZALO_EVENT, _ZALO_EVENT_DIGEST) == 200  # the digest without "mac="
        # The key is read per event: replacing or removing it holds for the running listener.
        _zalo_config.save({"access_token": "tok-2", "oa_secret_key": "rotated"})
        assert self._post(_ZALO_EVENT, signature) == 401
        assert self._post(_ZALO_EVENT, _zalo_signature("rotated", _ZALO_EVENT)) == 200
        _zalo_config.clear()
        assert self._post(_ZALO_EVENT, _zalo_signature("rotated", _ZALO_EVENT)) == 401
        messages, _ = self.backend.poll_messages("", "")
        assert [(m["user"], m["text"]) for m in messages] == [("U-allowed", "run this")] * 3

    @pytest.mark.parametrize("muse", [False, True], ids=["legacy", "muse"])
    @pytest.mark.parametrize("changed_id", ["oa_id", "app_id"])
    def test_changing_identity_does_not_reuse_the_signing_key(
        self,
        changed_id: str,
        muse: bool,
        request: pytest.FixtureRequest,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Enroll A, renew A, then enroll B: A's key must not verify B's webhooks."""
        if muse:
            request.getfixturevalue("muse_env")
        identity = {"oa_id": "OA-A"}
        if changed_id == "app_id":
            identity["app_id"] = "360846524940903967"
        with recording_server(_ZaloOA) as zalo:
            monkeypatch.setenv("ZALO_API_BASE", f"{zalo.base_url}/v2.0/oa")
            authenticate = auth_tools(ZaloAgent())["authenticate_zalo"]
            assert json.loads(authenticate("tok-A", oa_secret_key=_ZALO_SECRET, **identity))["ok"]
            assert json.loads(authenticate("tok-A-renewed", **identity))["ok"]
            assert json.loads(authenticate("tok-A-renewed"))["ok"]
            assert _zalo_config.load_secret("oa_secret_key") == _ZALO_SECRET
            assert self.backend._start_webhook_server(0) is True
            assert self._post(_ZALO_EVENT, _zalo_signature(_ZALO_SECRET, _ZALO_EVENT)) == 200
            assert len(self.backend.poll_messages("", "")[0]) == 1
            identity[changed_id] = "B"
            assert json.loads(authenticate("tok-B", **identity))["ok"]
            event_b = _ZALO_EVENT.replace(b"360846524940903967", b"B")
            assert self._post(event_b, _zalo_signature(_ZALO_SECRET, event_b)) == 401
            assert not _zalo_config.load_secret("oa_secret_key")
            stored = _zalo_config.load_metadata()
            assert stored is not None and stored[changed_id] == "B"
            assert "oa_secret_key" not in stored
            assert self.backend.poll_messages("", "")[0] == []
            self.backend.disconnect()
            assert self.backend.connect() is False
            assert "webhook events cannot be verified" in self.backend.connection_info
            assert self.backend._webhook_server is None
            assert json.loads(authenticate("tok-B", oa_secret_key="key-B", **identity))["ok"]
            assert self.backend._start_webhook_server(0) is True
            assert self._post(event_b, _zalo_signature("key-B", event_b)) == 200

    @pytest.mark.parametrize(
        "config", _without_secret("access_token", "oa_secret_key"), ids=_NO_SECRET
    )
    def test_without_a_stored_key_every_event_is_refused(self, config: str) -> None:
        """No key, or a stored value that is no string: all refused, connect() starts nothing."""
        _hand_edit(_zalo_config, config)
        assert self.backend._start_webhook_server(0) is True
        assert self._post(_ZALO_EVENT, None) == 401
        for guess in _GUESSED_KEYS:
            assert self._post(_ZALO_EVENT, _zalo_signature(guess, _ZALO_EVENT)) == 401
        assert self.backend.poll_messages("", "")[0] == []
        gateway = ZaloChannelBackend()
        assert gateway.connect() is False
        assert "No Zalo OA secret key stored" in gateway.connection_info
        assert gateway._webhook_server is None

    def test_moving_the_token_to_the_muse_vault_makes_no_key(self, muse_env: Path) -> None:
        """Muse-auth rewrites config.json without the token: what was no key is none after."""
        for by_import in (False, True):  # connect() moves the token, or the import command does
            for config in _without_secret("access_token", "oa_secret_key"):
                _hand_edit(_zalo_config, config)
                if by_import:
                    assert muse_cli.main(["import", "zalo"]) == 0
                assert self.backend.connect() is False
                assert "No Zalo OA secret key stored" in self.backend.connection_info
                assert "access_token" not in (_zalo_config.load_metadata() or {})
                assert self.backend._start_webhook_server(0) is True
                for guess in _GUESSED_KEYS:
                    assert self._post(_ZALO_EVENT, _zalo_signature(guess, _ZALO_EVENT)) == 401
        assert self.backend.poll_messages("", "")[0] == []

    def test_connect_with_a_stored_key_starts_the_listener(self) -> None:
        """connect() itself starts a live listener and delivers a correctly signed event."""
        _zalo_config.save({"access_token": "tok", "oa_secret_key": _ZALO_SECRET})
        assert self.backend._webhook_server is None
        assert self.backend.connect() is True, self.backend.connection_info
        assert self.backend.connection_info == "Zalo OA configured"
        assert self.backend._webhook_thread is not None and self.backend._webhook_thread.is_alive()
        assert self._post(_ZALO_EVENT, _zalo_signature(_ZALO_SECRET, _ZALO_EVENT)) == 200
        assert self.backend.poll_messages("", "")[0][0]["text"] == "run this"


class TestFeishuBugs:
    """Feishu bug (E): send_message must not swallow failures."""

    def test_send_message_unconfigured_raises(self) -> None:
        """(E) send_message must raise when no client is configured."""
        backend = FeishuChannelBackend()
        with pytest.raises(RuntimeError):
            backend.send_message("chat1", "hello")
