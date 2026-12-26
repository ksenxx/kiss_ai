# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Round-2 integration tests for tlon_sea and phone_sea.

Runs real in-process HTTP servers that record request method/path/body and
return service-shaped JSON. No mocks, patches, or test doubles.

Bugs covered:
- Tlon ``poke`` must follow the Urbit Eyre protocol: PUT to ``/~/channel/{uid}``
  with a JSON array of action objects, an incrementing message id, and the
  configured ship name (RuntimeError when the ship is not configured).
- Tlon ``post_message`` memo author must be the configured ship, not ``"~"``,
  and it, ``list_channels`` and ``get_messages`` must address the
  ``channels`` gall agent (poke app / scry path).
- ``authenticate_tlon`` persists the ``rstrip("/")``-normalised ship URL.
- phone_control ``poll_messages`` must only return SMS from the requested
  ``channel_id`` sender (empty channel_id returns all).
- phone_control: a reply the companion app refuses stays pending, a device
  that answers an error is no sign-in and no data, two SMS of one instant
  get a chat each, and a large result stays JSON.

(The former WhatsApp webhook-verification tests were removed: the WhatsApp
agent now uses the QR-paired whatsapp-mcp bridge and has no Meta webhook.)
"""

from __future__ import annotations

import json
import sys
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import requests

from kiss.agents.third_party_agents._channel_agent_utils import (
    ChannelRunner,
    config_lock_path,
    default_channel_state,
    derive_state_path,
    load_channel_state,
    save_channel_state,
)
from kiss.agents.third_party_agents.phone.phone_sea import (
    PhoneControlAgent,
    PhoneControlChannelBackend,
)
from kiss.agents.third_party_agents.phone.phone_sea import _config as _phone_config
from kiss.agents.third_party_agents.tlon.tlon_sea import TlonAgent, TlonChannelBackend, TlonSea
from kiss.agents.third_party_agents.tlon.tlon_sea import _config as _tlon_config
from kiss.tests.agents.third_party_agents.muse_test_utils import auth_tools
from kiss.tests.agents.third_party_agents.recording_http import (
    EyreHandler,
    PhoneApiHandler,
    RecordingServer,
    recording_server,
)
from kiss.tests.server.pause import CallSeen, Pause


class _PhoneHandler(PhoneApiHandler):
    messages = [
        {"timestamp": 1, "from": "SENDER_A", "body": "from A", "id": "1"},
        {"timestamp": 2, "from": "SENDER_B", "body": "from B", "id": "2"},
    ]


class _SendingPhone(PhoneApiHandler):
    """A companion app with no SMS waiting; ``/api/sms/send`` answers ``send_statuses`` in turn."""

    send_statuses: list[int] = []

    def do_POST(self) -> None:  # noqa: N802
        self.record_request(self._read_body())
        self._json(self.send_statuses.pop(0), {})


class _BusyPhone(PhoneApiHandler):
    """A companion app that refuses every request, with a body that looks like data."""

    def do_GET(self) -> None:  # noqa: N802
        self.record_request(None)
        self._json(503, {"device_name": "busy", "calls": [], "conversations": []})


class _FullPhone(PhoneApiHandler):
    """A companion app with SMS of one instant, an SMS without an id and many conversations."""

    messages = [
        {"timestamp": 5, "from": "SENDER_A", "body": "one", "id": "41"},
        {"timestamp": 5, "from": "SENDER_A", "body": "two", "id": "42"},
        {"timestamp": 6, "from": "SENDER_A", "body": "three"},
    ]

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/api/sms/conversations"):
            self.record_request(None)
            self._json(200, {"conversations": [{"id": n, "snippet": "s" * 90} for n in range(200)]})
        else:
            super().do_GET()


def _use_phone(server: RecordingServer) -> None:
    """Save a phone config that names *server* as the device."""
    _phone_config.save({"device_ip": "127.0.0.1", "device_port": str(server.server_address[1])})


def _channel_requests(server: RecordingServer) -> list[dict[str, Any]]:
    return [r for r in server.requests if r["path"].startswith("/~/channel")]


def _scries(server: RecordingServer) -> list[str]:
    return [r["path"] for r in server.requests if r["path"].startswith("/~/scry/")]


class TestTlonPokeProtocol:
    """Tlon pokes and scries must follow Eyre and address the ``channels`` gall agent."""

    @pytest.fixture(autouse=True)
    def _connected(self, isolated_kiss_home: Path):
        """Recording ship server, isolated config with a ship, connected backend."""
        with recording_server(EyreHandler) as server:
            self.server = server
            _tlon_config.save(
                {"ship_url": server.base_url, "code": "lidlut-tabwed", "ship": "~sampel-palnet"}
            )
            self.backend = TlonChannelBackend()
            assert self.backend.connect() is True
            yield

    def test_poke_uses_eyre_put_with_uid_array_and_ship(self) -> None:
        """poke must PUT a one-element JSON array to /~/channel/{uid}."""
        result = json.loads(self.backend.poke("channels", "channel-action", '{"a": 1}'))
        assert result["ok"] is True
        pokes = _channel_requests(self.server)
        assert pokes, f"no /~/channel request seen: {self.server.requests}"
        req = pokes[-1]
        assert req["method"] == "PUT", f"poke must use PUT, saw {req['method']}"
        assert req["path"].startswith("/~/channel/"), req["path"]
        uid = req["path"][len("/~/channel/") :]
        assert uid, f"poke PUT path has no channel uid segment: {req['path']}"
        body = json.loads(req["body"])
        assert isinstance(body, list) and len(body) == 1, f"body must be a JSON array: {body}"
        action = body[0]
        assert action["action"] == "poke"
        assert action["ship"] == "sampel-palnet", f"ship wrong/missing: {action}"
        assert action["app"] == "channels"
        assert action["mark"] == "channel-action"
        assert action["json"] == {"a": 1}
        assert isinstance(action["id"], int)

    def test_poke_ids_increment_per_connection(self) -> None:
        """Consecutive pokes must carry strictly increasing message ids."""
        self.backend.poke("channels", "channel-action", '{"a": 1}')
        self.backend.poke("channels", "channel-action", '{"a": 2}')
        pokes = _channel_requests(self.server)
        assert len(pokes) == 2, pokes
        id1 = json.loads(pokes[0]["body"])[0]["id"]
        id2 = json.loads(pokes[1]["body"])[0]["id"]
        assert id2 > id1, f"poke ids must increase: {id1} then {id2}"
        uid1 = pokes[0]["path"]
        uid2 = pokes[1]["path"]
        assert uid1 == uid2, f"pokes on one connection must reuse the channel uid: {uid1} {uid2}"

    def test_post_message_author_is_configured_ship(self) -> None:
        """post_message pokes the 'channels' agent with the configured ship as memo author."""
        result = json.loads(self.backend.post_message("~zod/my-group", "chat", "hello"))
        assert result["ok"] is True
        pokes = _channel_requests(self.server)
        assert pokes, f"no poke request seen: {self.server.requests}"
        body = json.loads(pokes[-1]["body"])
        action = body[0] if isinstance(body, list) else body
        assert action["app"] == "channels", f"poked wrong gall agent: {action}"
        memo = action["json"]["channel-action"]["post"]["action"]["add"]["memo"]
        assert memo["author"] == "~sampel-palnet", f"memo author wrong: {memo}"

    def test_list_channels_scries_channels_agent(self) -> None:
        """Group channel listing must scry the 'channels' gall agent."""
        result = json.loads(self.backend.list_channels("~zod/my-group"))
        scries = _scries(self.server)
        assert any(p.startswith("/~/scry/channels/channels/~zod/my-group/light") for p in scries), (
            f"expected scry of channels agent at /channels/..., saw {scries}"
        )
        assert not any("third_party_agents" in p for p in scries), scries
        assert result["ok"] is True

    def test_get_messages_scries_channels_agent(self) -> None:
        """Message fetch must scry the 'channels' gall agent."""
        result = json.loads(self.backend.get_messages("~zod/my-group", "chat", count=5))
        scries = _scries(self.server)
        expected = "/~/scry/channels/channel/~zod/my-group/chat/posts/"
        assert any(p.startswith(expected) for p in scries), f"expected channels scry, saw {scries}"
        assert not any("third_party_agents" in p for p in scries), scries
        assert result["ok"] is True

    def test_authenticate_tlon_persists_normalized_ship_url(self) -> None:
        """authenticate_tlon must save the rstrip('/')-normalized ship_url."""
        base = self.server.base_url
        tools = auth_tools(TlonAgent())
        result = json.loads(tools["authenticate_tlon"](ship_url=base + "/", code="code123"))
        assert result["ok"] is True
        cfg = _tlon_config.load()
        assert cfg is not None
        assert cfg["ship_url"] == base, f"persisted ship_url not normalized: {cfg['ship_url']!r}"


class TestTlonPokeWithoutShip:
    """poke must raise RuntimeError when no ship is configured (legacy config)."""

    @pytest.fixture(autouse=True)
    def _connected(self, isolated_kiss_home: Path):
        """Recording ship server, isolated legacy config (no ship), connected backend."""
        with recording_server(EyreHandler) as server:
            self.server = server
            _tlon_config.save({"ship_url": server.base_url, "code": "lidlut-tabwed"})
            self.backend = TlonChannelBackend()
            assert self.backend.connect() is True, "config without 'ship' must still load"
            yield

    def test_poke_without_ship_raises_runtime_error(self) -> None:
        """poke without a configured ship must raise instead of sending junk."""
        with pytest.raises(RuntimeError):
            self.backend.poke("channels", "channel-action", '{"a": 1}')
        assert not _channel_requests(self.server), "no Eyre request must be sent without a ship"


_CODE = "lidlut-tabwed"


class _GuardedEyre(EyreHandler):
    """A ship that answers scries and pokes only to a session that logged in with its ``code``.

    ``POST /~/login`` with the code sets the cookie the later requests
    must carry, as a ship does; any other code is refused (403), and so
    is every other request without the cookie.  Every scry is answered.
    """

    code = _CODE

    def _eyre(self) -> bool:
        if self.path == "/~/login":
            accepted = self.recorded["body"] == f"password={self.code}"
            self.send_response(204 if accepted else 403)
            if accepted:
                self.send_header("Set-Cookie", "urbauth-~sampel-palnet=0v1.token; Path=/")
            self.end_headers()
        elif "urbauth-" not in self.headers.get("Cookie", ""):
            self._json(403, {"error": "Forbidden", "status": 403})
        elif self.command == "GET" and self.path.startswith("/~/scry/"):
            self._json(200, {"scried": "é" * 2000 if "long" in self.path else self.path})
        else:
            return super()._eyre()
        return True


class _OtherShip(_GuardedEyre):
    """A second ship, with a code of its own."""

    code = "ridlur-figbud"


def _logins(server: RecordingServer) -> int:
    return sum(r["path"] == "/~/login" for r in server.requests)


def _answers_a_login(frame_locals: dict[str, Any]) -> bool:
    """Match the handler that is about to answer a login: a *matching* of :class:`Pause`."""
    return bool(frame_locals["self"].path == "/~/login")


def _log_in(base_url: str, statuses: list[int]) -> None:
    """Thread body: log in to the ship at *base_url* with its code and keep the status."""
    login = requests.post(f"{base_url}/~/login", data={"password": _CODE}, timeout=60)
    statuses.append(login.status_code)


def _stored_ship() -> str:
    """Return the URL of the ship in the stored settings (``""`` when none is stored)."""
    return (_tlon_config.load() or {}).get("ship_url", "")


def _stored_within(ship_url: str, seconds: float) -> bool:
    """Return whether the stored settings name the ship at *ship_url* within *seconds*."""
    deadline = time.monotonic() + seconds
    while _stored_ship() != ship_url:
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def _set_up(backend: TlonChannelBackend, cfg: dict[str, str], _locals: dict[str, Any]) -> bool:
    """Point *backend* at another ship, as a setup does; a *matching* that holds nothing."""
    backend._use_ship(cfg)
    return False


def _answer(tool: Any, kwargs: dict[str, str], answers: list[dict[str, Any]]) -> None:
    """Call *tool* with *kwargs* and keep its decoded JSON answer."""
    answers.append(json.loads(tool(**kwargs)))


def _poke_after(
    start: threading.Barrier, backend: TlonChannelBackend, answers: list[dict[str, Any]]
) -> None:
    """Wait at *start* with the other threads, then send one poke and keep its answer."""
    start.wait(timeout=60)
    answers.append(json.loads(backend.poke("channels", "channel-action", "{}")))


def _run_together(threads: list[threading.Thread], start: threading.Barrier) -> None:
    """Start *threads*, which meet at *start*, and wait a minute in all for them to end.

    When one cannot be started the barrier is aborted: the threads
    already waiting at it end at once instead of waiting it out.
    """
    try:
        for thread in threads:
            thread.start()
    except BaseException:
        start.abort()
        raise
    finally:
        deadline = time.monotonic() + 60
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))


class TestTlonSession:
    """The session of a Tlon backend logs in before its first request and numbers its pokes."""

    @pytest.fixture(autouse=True)
    def _ship(self, isolated_kiss_home: Path):
        with recording_server(_GuardedEyre) as server:
            self.server = server
            self.cfg = {"ship_url": server.base_url, "code": _CODE, "ship": "~sampel-palnet"}
            yield

    def test_a_login_is_judged_by_its_own_request(self) -> None:
        """The ship answers a login from the request that carried it, whatever arrives meanwhile.

        The stand-in read the newest recorded request instead: a scry
        that arrived between a login's recording and its answer had the
        right code refused.
        """
        statuses: list[int] = []
        login = threading.Thread(target=_log_in, args=(self.server.base_url, statuses))
        with Pause(_GuardedEyre._eyre.__code__, _answers_a_login) as answering:
            login.start()
            try:
                assert answering.paused.wait(30)
                scry = requests.get(f"{self.server.base_url}/~/scry/groups", timeout=30)
            finally:
                answering.release()
                login.join(30)
        assert scry.status_code == 403 and self.server.requests[-1]["method"] == "GET"
        assert statuses == [204]

    def test_tools_of_a_stored_ship_log_in_before_their_first_request(self) -> None:
        """The tools built from the stored settings work, and building them asks the ship nothing.

        They used to send their requests on a session that had never
        logged in, which a ship refuses.
        """
        _tlon_config.save(self.cfg)
        tools = {tool.__name__: tool for tool in TlonSea().tools([])}
        assert self.server.requests == []
        # What points the backend at a ship is no tool of the model's.
        assert sorted(set(tools) - set(auth_tools(TlonAgent()))) == [
            "get_messages",
            "get_profile",
            "list_channels",
            "list_groups",
            "poke",
            "post_message",
            "scry",
        ]
        scried = {"scried": "/~/scry/groups/groups/light.json"}
        assert json.loads(tools["list_groups"]()) == {"ok": True, "data": scried}
        assert json.loads(tools["poke"]("channels", "channel-action", '{"a": 1}')) == {"ok": True}
        asked = [(r["method"], r["path"].split("/")[2]) for r in self.server.requests]
        assert asked == [("POST", "login"), ("GET", "scry"), ("PUT", "channel")]
        # A long answer is cut to a preview that is still JSON (it was cut inside a value).
        text = tools["scry"]("groups", "/long")
        assert len(text) <= 8000 and json.loads(text)["truncated"] is True
        # A code the ship refuses is reported by the tool, and asked again by the next call.
        _tlon_config.save({**self.cfg, "code": "changed"})
        stale = {tool.__name__: tool for tool in TlonSea().tools([])}
        for logins in (2, 3):
            assert json.loads(stale["get_profile"]())["error"] == "Tlon login failed: 403"
            assert _logins(self.server) == logins
        _tlon_config.clear()
        cleared = {tool.__name__: tool for tool in TlonAgent()._backend.get_tool_methods()}
        assert json.loads(cleared["get_profile"]())["error"] == "No Tlon config found."

    def test_tools_log_in_to_the_ship_they_were_built_for(self) -> None:
        """Tools built from one ship's settings send it its own code, whatever is stored since.

        The login read the stored code again at the first request, so
        the code of a ship that was set up meanwhile went to the ship
        the tools were built for.
        """
        _tlon_config.save(self.cfg)
        tools = {tool.__name__: tool for tool in TlonSea().tools([])}
        with recording_server(_OtherShip) as other:
            _tlon_config.save({"ship_url": other.base_url, "code": _OtherShip.code, "ship": "zod"})
            assert json.loads(tools["get_profile"]())["ok"] is True
            assert other.requests == []
        assert self.server.requests[0]["body"] == f"password={_CODE}"

    def test_overlapping_setups_leave_the_backend_at_the_stored_ship(self) -> None:
        """A setup stores its settings and points the backend at their ship as one step.

        A second setup of the same agent used to store its settings
        between the two, so the one that pointed the backend last won,
        whichever was stored last.  The first setup is held where it
        points the backend (the test holds the backend's lock): the
        second one, seen asking for the lock of the setups, has stored
        nothing by then and stores nothing until the first is through.
        """
        agent = TlonAgent()
        setup = auth_tools(agent)["authenticate_tlon"]
        setup_lock = agent._setup_lock
        with recording_server(_OtherShip) as other:
            other_cfg = {"ship_url": other.base_url, "code": _OtherShip.code, "ship": "zod"}
            answers: list[dict[str, Any]] = []
            first = threading.Thread(target=_answer, args=(setup, self.cfg, answers))
            second = threading.Thread(target=_answer, args=(setup, other_cfg, answers))
            try:
                with agent._backend._lock:
                    first.start()
                    assert _stored_within(self.server.base_url, 60)
                    with CallSeen(setup.__code__, type(setup_lock).__enter__, setup_lock) as asking:
                        second.start()
                        assert asking.seen.wait(60), "the second setup never asked for the lock"
                    overtaken = _stored_ship() != self.server.base_url
            finally:
                for thread in (first, second):
                    if thread.ident is not None:
                        thread.join(timeout=60)
            assert not first.is_alive() and not second.is_alive()
            assert [answer["ok"] for answer in answers] == [True, True], answers
            assert not overtaken
            assert agent._backend._ship_url == _stored_ship() == other.base_url

    def test_failed_setup_leaves_the_backend_as_it_was(self, refusing_port: int) -> None:
        """A ship that refuses the code is not reported as configured, and replaces no working one.

        The setup used to point the backend at the new ship before it
        asked it, so a refused setup read as configured with nothing stored.
        """
        agent = TlonAgent()
        tools = auth_tools(agent)
        refused = tools["authenticate_tlon"](ship_url=self.server.base_url, code="wrong")
        assert json.loads(refused) == {"ok": False, "error": "Login failed: 403"}
        assert "Not configured" in tools["check_tlon_auth"]() and _tlon_config.load() is None
        assert json.loads(tools["authenticate_tlon"](**self.cfg))["ok"] is True
        unreachable = f"http://127.0.0.1:{refusing_port}"
        assert json.loads(tools["authenticate_tlon"](ship_url=unreachable, code="x"))["ok"] is False
        configured = {"ok": True, "ship_url": self.server.base_url}
        assert json.loads(tools["check_tlon_auth"]()) == configured
        assert _tlon_config.load() == {**self.cfg, "ship": "sampel-palnet"}
        # The session that logged in for the setup is the one the tools use.
        assert json.loads(agent._backend.poke("channels", "channel-action", "{}")) == {"ok": True}
        assert _logins(self.server) == 2

    def test_pokes_that_start_together_share_one_channel(self) -> None:
        """Eight threads' first pokes on a new backend use one channel, the ids 1..8 and one login.

        The channel was made by whichever thread found none, so threads
        that looked at once each made their own (35 of 100 such rounds
        on the old code), and nothing kept the count of the ids and its
        later read for the request together.  The first 40 rounds start
        from a connected backend; the last 10 from one that has not
        logged in, whose threads must log in once between them.  The
        interpreter is told to switch threads as often as it can, which
        makes the interleaving frequent.
        """
        _tlon_config.save(self.cfg)
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            for connect_first in [True] * 40 + [False] * 10:
                self.server.requests.clear()
                backend = TlonAgent()._backend
                if connect_first:
                    assert backend.connect() is True
                start = threading.Barrier(8)
                answers: list[dict[str, Any]] = []
                threads = [
                    threading.Thread(target=_poke_after, args=(start, backend, answers))
                    for _ in range(8)
                ]
                _run_together(threads, start)
                assert not any(thread.is_alive() for thread in threads)
                assert answers == [{"ok": True}] * 8
                pokes = _channel_requests(self.server)
                assert len({r["path"] for r in pokes}) == 1
                assert sorted(json.loads(r["body"])[0]["id"] for r in pokes) == list(range(1, 9))
                assert _logins(self.server) == 1
        finally:
            sys.setswitchinterval(interval)

    def test_a_post_names_one_ship_as_its_addressee_and_its_author(self) -> None:
        """A post that starts as another ship is set up goes to that ship in that ship's name.

        The author was read before the action's ship was: a setup in
        between sent the post to the new ship in the old one's name.
        """
        _tlon_config.save(self.cfg)
        backend = TlonChannelBackend()
        assert backend.connect() is True
        with recording_server(_OtherShip) as other:
            other_cfg = {"ship_url": other.base_url, "code": _OtherShip.code, "ship": "zod"}
            reserving = TlonChannelBackend._next_action.__code__
            with Pause(reserving, partial(_set_up, backend, other_cfg)):
                assert json.loads(backend.post_message("~zod/group", "chat", "hello"))["ok"] is True
            action = json.loads(_channel_requests(other)[-1]["body"])[0]
        memo = action["json"]["channel-action"]["post"]["action"]["add"]["memo"]
        assert (action["ship"], memo["author"]) == ("zod", "~zod")


class TestPhoneControlSenderFilter:
    """poll_messages must only return SMS from the requested channel_id sender."""

    @pytest.fixture(autouse=True)
    def _connected(self, isolated_kiss_home: Path):
        """Recording device server, isolated phone config, connected backend."""
        with recording_server(_PhoneHandler) as server:
            port = server.server_address[1]
            _phone_config.save({"device_ip": "127.0.0.1", "device_port": str(port)})
            self.backend = PhoneControlChannelBackend()
            assert self.backend.connect() is True
            yield

    def test_poll_filters_to_requested_sender(self) -> None:
        """poll_messages('SENDER_A', '') must not return SENDER_B's SMS."""
        messages, _ = self.backend.poll_messages("SENDER_A", "")
        assert len(messages) == 1, f"expected only SENDER_A messages, got {messages}"
        assert messages[0]["user"] == "SENDER_A"
        assert messages[0]["text"] == "from A"

    def test_poll_with_empty_channel_returns_all(self) -> None:
        """poll_messages('', '') keeps returning every sender's SMS."""
        messages, new_oldest = self.backend.poll_messages("", "")
        assert len(messages) == 2, messages
        assert new_oldest == "2"


def test_phone_reply_stays_pending_until_the_device_accepts_it(isolated_kiss_home: Path) -> None:
    """A reply the companion app refuses is retried, kept in the ledger and sent by a later tick."""
    entry = {"channel_id": "+15550001", "thread_ts": "41", "text": "the answer", "created": 1.0}
    state_path = derive_state_path(PhoneControlAgent, "Phone Control", "default", "")
    with recording_server(_SendingPhone) as server:
        _use_phone(server)
        save_channel_state(state_path, {**default_channel_state(), "ledger": [entry]})
        runner = ChannelRunner(PhoneControlChannelBackend(), "", "phone", state_path=state_path)
        _SendingPhone.send_statuses[:] = [503, 503, 200, 503]

        assert runner.run_once() == 0
        assert server.paths("POST") == ["/api/sms/send"] * 2
        assert load_channel_state(state_path)["ledger"] == [entry]

        assert runner.run_once() == 0
        assert load_channel_state(state_path)["ledger"] == []
        sent = [r["body"] for r in server.requests if r["method"] == "POST"]
        assert sent[-1] == {"to": "+15550001", "body": "(recovered reply) the answer"}

        # The tool that sends an SMS says so when the app refuses it.
        backend = PhoneControlAgent()._backend
        assert json.loads(backend.send_sms("+15550001", "hi")) == {
            "ok": False,
            "error": "Phone API error: HTTP 503",
        }


def test_phone_refused_device_is_no_sign_in_and_no_data(
    isolated_kiss_home: Path, refusing_port: int
) -> None:
    """A device that answers an error is not signed in to, and the agent keeps the one it has."""
    with recording_server(_PhoneHandler) as first:
        agent = PhoneControlAgent()
        tools = auth_tools(agent)
        port = first.server_address[1]
        assert json.loads(tools["authenticate_phone"]("127.0.0.1", port))["ok"] is True
        saved = _phone_config.load()

        refused = {"ok": False, "error": "Could not connect to device."}
        with recording_server(_BusyPhone) as busy:
            port = busy.server_address[1]
            assert json.loads(tools["authenticate_phone"]("127.0.0.1", port)) == refused
            # An error answer is not the data that was asked for.
            backend = PhoneControlChannelBackend()
            backend._use_device({"device_ip": "127.0.0.1", "device_port": str(port)})
            for read in (backend.get_device_info, backend.get_call_log):
                assert json.loads(read()) == {"ok": False, "error": "Phone API error: HTTP 503"}
            assert backend.poll_messages("", "7") == ([], "7")
        # A device that is gone: nothing listens on its port (one no other test can take).
        assert json.loads(tools["authenticate_phone"]("127.0.0.1", refusing_port)) == refused

        # A device that answers and cannot be saved (its lock file cannot be opened).
        lock = config_lock_path(_phone_config.path)
        lock.unlink(missing_ok=True)
        lock.mkdir()
        with recording_server(_PhoneHandler) as second:
            port = second.server_address[1]
            assert json.loads(tools["authenticate_phone"]("127.0.0.1", port))["ok"] is False
        lock.rmdir()

        assert _phone_config.load() == saved
        asked = len(first.requests)
        assert json.loads(tools["check_phone_auth"]()) == {
            "ok": True,
            "device": {"device_name": "testphone"},
        }
        assert len(first.requests) == asked + 1


def test_phone_sms_of_one_instant_get_a_chat_each(isolated_kiss_home: Path) -> None:
    """The gateway's chat key of an SMS is its id, its timestamp only when it has none."""
    with recording_server(_FullPhone) as server:
        _use_phone(server)
        backend = PhoneControlChannelBackend()
        assert backend.connect() is True
        messages, cursor = backend.poll_messages("", "")
        assert [(m["ts"], m["thread_ts"], m["id"]) for m in messages] == [
            ("5", "41", "41"),
            ("5", "42", "42"),
            ("6", "6", ""),
        ]
        assert cursor == "6"

        # A result over the size cap is shortened to fewer items, not cut inside the JSON.
        text = backend.list_sms_conversations()
        listed = json.loads(text)
        assert len(text) <= 8000 and listed["ok"] is True and listed["truncated"] is True
        kept = listed["conversations"]
        assert kept == [{"id": n, "snippet": "s" * 90} for n in range(len(kept))]
        assert 10 < len(kept) < 200
