# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of the daemon a release runs: one user, and none of the private features.

A release ships without the private features of a checkout
(:mod:`kiss.core.singularity`).  Its daemon serves one user, the owner,
who is admitted by the local connection or by the remote password.  It
has no command for more users, for sharing, for a chat between users
or for the Baby TV app, and no route that a visitor signs in through.
The daemon of the tests is started as a release runs, with
``KISS_SINGULARITY=0``, so the tests run in every installation.
"""

from __future__ import annotations

import http.client
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from websockets.sync.client import connect as ws_connect
from websockets.sync.connection import Connection

from kiss.agents.sorcar import local_endpoint, machines
from kiss.server import machine_brand
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon

PASSWORD = "0ne-user-passw0rd"
"""The remote password of the daemon."""

PRIVATE_COMMANDS = (
    "getUsers", "setAllowedUsers", "addAllowedUser", "removeAllowedUser",
    "setShare", "getShares", "allowWrite",
    "userChatList", "userChatSend", "userChatGroupCreate", "userChatCallStart",
    "getTaskResult",
)
"""Commands of the private features: users, sharing, the chat, its groups and calls, Baby TV."""

SIGN_IN_ROUTES = ("/api/sign-in/start", "/api/sign-in/poll")
"""The routes through which a visitor signs in to a machine that takes visitors."""

SIGN_IN_HEADER = "X-Kiss-Sign-In"
"""The request header that both routes ask for."""


def serving(root: Path, env: dict[str, str]) -> Iterator[RemoteDaemon]:
    """Run a daemon with the remote password under *root* until the caller is done with it.

    Args:
        root: A folder for the daemon's home; it is the daemon's ``HOME`` too.
        env: More of the daemon's environment.
    """
    daemon = start_remote_daemon(
        root / "kiss-home", password=PASSWORD, env={"HOME": str(root), **env},
    )
    try:
        yield daemon
    finally:
        daemon.stop()


@pytest.fixture(scope="module")
def daemon(tmp_path_factory: pytest.TempPathFactory) -> Iterator[RemoteDaemon]:
    """The daemon of a release, with a remote password."""
    yield from serving(tmp_path_factory.mktemp("one-user"), {"KISS_SINGULARITY": "0"})


@contextmanager
def owners_page(daemon: RemoteDaemon) -> Iterator[Connection]:
    """Connect to *daemon* and sign in with the remote password, as a page of its owner does."""
    endpoint = local_endpoint.read_endpoint(daemon.home / local_endpoint.LOCAL_ENDPOINT_FILE)
    assert endpoint is not None
    with ws_connect(endpoint.url, ssl=local_endpoint.client_ssl_context(endpoint)) as page:
        page.send(json.dumps({"type": "auth", "password": PASSWORD}))
        admitted = json.loads(page.recv(timeout=30.0))
        assert (admitted["type"], admitted["local"]) == ("auth_ok", False), admitted
        yield page


def answer(page: Connection, command: dict[str, Any], *kinds: str) -> dict[str, Any]:
    """Send *command* with the password and return the daemon's next frame of one of *kinds*.

    The frames of other kinds (heartbeats among them) are skipped, for
    30 seconds in all.
    """
    page.send(json.dumps({**command, "password": PASSWORD}))
    deadline = time.monotonic() + 30.0
    while (left := deadline - time.monotonic()) > 0:
        try:
            frame = dict(json.loads(page.recv(timeout=left)))
        except TimeoutError:
            break
        if frame.get("type") in kinds:
            return frame
    raise AssertionError(f"no frame of {kinds} answered {command['type']!r} in 30 s")


def sign_in_status(port: int, path: str) -> tuple[int, str]:
    """Ask the daemon at *port* for the sign-in route *path*: the status and the body.

    The request is the one that starts a visitor's sign-in where the
    route is served: a ``GET`` with the header of the two routes.
    """
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("GET", path, headers={SIGN_IN_HEADER: "start"})
        reply = conn.getresponse()
        return reply.status, reply.read().decode("utf-8", "replace")
    finally:
        conn.close()


def test_the_owner_is_admitted_by_the_password_and_answered(daemon: RemoteDaemon) -> None:
    """A page that knows the remote password signs in and gets its commands answered.

    The ``pong`` names the machine and its brand to the owner, and no user: the
    machine is signed in nowhere.  The machines the page is told of are the
    daemon's own and no other: nothing is registered.
    """
    with owners_page(daemon) as page:
        assert answer(page, {"type": "ping"}, "pong") == {
            "type": "pong", "machine": machines.local_machine_name(),
            "brand": machine_brand.brand_info(), "user": "",
        }
        told = answer(page, {"type": "getMachines"}, "machines", "error")
        assert told["type"] == "machines"
        assert [machine["local"] for machine in told["machines"]] == [True]


def test_a_wrong_password_admits_nobody(daemon: RemoteDaemon) -> None:
    """The password is the one way in from outside: the daemon asks for it and offers no other."""
    endpoint = local_endpoint.read_endpoint(daemon.home / local_endpoint.LOCAL_ENDPOINT_FILE)
    assert endpoint is not None
    with ws_connect(endpoint.url, ssl=local_endpoint.client_ssl_context(endpoint)) as page:
        page.send(json.dumps({"type": "auth", "password": PASSWORD + "?"}))
        assert json.loads(page.recv(timeout=30.0)) == {"type": "auth_required"}


@pytest.mark.parametrize("name", PRIVATE_COMMANDS)
def test_a_command_of_the_private_features_is_unknown(name: str, daemon: RemoteDaemon) -> None:
    """The owner is told that there is no such command, whatever the command carries."""
    with owners_page(daemon) as page:
        refused = answer(page, {"type": name, "tabId": "tab-1", "email": "x@example.com"}, "error")
        assert refused == {"type": "error", "text": f"Unknown command: {name}", "tabId": "tab-1"}


@pytest.mark.parametrize("path", SIGN_IN_ROUTES)
def test_no_visitor_signs_in(path: str, daemon: RemoteDaemon) -> None:
    """The routes of a visitor's sign-in are no routes of this daemon."""
    assert sign_in_status(daemon.port, path)[0] == 404
