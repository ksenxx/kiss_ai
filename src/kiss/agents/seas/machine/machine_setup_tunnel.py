# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``machine_setup_tunnel``: turn on the tunnel of a daemon that this machine cannot dial.

``machine_add user@host`` answers ``<name> is added, but its daemon
answered the enrolment and cannot be dialled at <url>`` when the daemon
runs no tunnel and its port is closed to this machine.  A tunnel is
turned on in the daemon's Settings page, which nobody can open on such
a machine.  The tool does what that page does, as a local client of the
daemon: one ssh login runs :data:`CLIENT` with the daemon's own Python,
which connects to the daemon's local endpoint
(:mod:`kiss.agents.sorcar.local_endpoint`) and sends the page's
commands ``getTunnelStatus``, ``startTunnelLogin`` and
``setTunnelMode``.  No port is forwarded and nothing stays behind.

A tunnel needs somebody signed in to the tunnel server.  The sign-in
is the user's own act in a browser: the tool starts one and returns its
link as text, for the agent to show the user.  Once the daemon has
published its public address, this machine asks that address for the
daemon's page before the tool says that the machine can be added.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.request
from typing import Any

from kiss.agents.seas.machine.machine_remote import FIND_DAEMON, reason, run_script
from kiss.agents.sorcar.local_endpoint import LOCAL_ENDPOINT_FILE
from kiss.agents.sorcar.machines import MachineError, normalize_ssh

PROVIDERS = ("google", "okta")
"""Who the tunnel server signs a user in with (``tunnel_backends.LOGIN_PROVIDERS``)."""

MODE = "kiss-relay"
"""The tunneling mode the tool turns on: the KISS tunnel server, whose address stays the same."""

SIGNED_IN_SECONDS = 30
"""Seconds a sign-in that still waits for its user gets, when the tunnel is to be turned on."""

URL_SECONDS = 120
"""Seconds the daemon gets to publish the address of the tunnel that was turned on."""

ANSWER_SECONDS = 30.0
"""Seconds a published address gets to answer this machine (its name has to spread first)."""

TUNNEL_SECONDS = 480.0
"""Seconds the login may take: the tunnel server's client may be downloaded for a sign-in."""

ANSWER = "tunnel-answer "
"""What the line of :data:`CLIENT`'s answer begins with, among what a login shell may print."""

CLIENT = f"""\
import json, sys, time
from pathlib import Path
from kiss.agents.sorcar import local_endpoint
from kiss.core.user_config import load_config

def ask(ws, command, answer, seconds=30):
    ws.send(json.dumps(command))
    deadline = time.monotonic() + seconds
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the daemon did not answer " + command["type"])
        reply = json.loads(ws.recv(timeout=left))
        if reply.get("type") == answer:
            return reply

def wait_while(ws, status, waiting, seconds):
    deadline = time.monotonic() + seconds
    while waiting(status) and time.monotonic() < deadline:
        time.sleep(2)
        status = ask(ws, {{"type": "getTunnelStatus"}}, "tunnelStatus")
    return status

def signing_in(status):
    return status.get("signInRequired") and status.get("login")

def coming_up(status):
    return not (status.get("url") or status.get("error"))

endpoint, provider, turn_on = sys.argv[1], sys.argv[2], sys.argv[3] == "on"
password = bool(load_config().get("remote_password"))
ws = local_endpoint.connect(Path(endpoint))
status = ask(ws, {{"type": "getTunnelStatus"}}, "tunnelStatus")
login, back = {{}}, ""
if password and turn_on:
    status = wait_while(ws, status, signing_in, {SIGNED_IN_SECONDS})
if not password:
    pass
elif status.get("signInRequired"):
    if not (turn_on and status.get("login")):
        login = ask(ws, {{"type": "startTunnelLogin", "provider": provider}}, "tunnelLogin", 240)
elif turn_on and status.get("account") and (
    not status.get("url") or status.get("mode") == "cloudflare"
):
    before = status.get("mode")
    if before != "{MODE}":
        status = ask(ws, {{"type": "setTunnelMode", "mode": "{MODE}"}}, "tunnelStatus")
    status = wait_while(ws, status, coming_up, {URL_SECONDS})
    if before != "{MODE}" and coming_up(status):
        ask(ws, {{"type": "setTunnelMode", "mode": before}}, "tunnelStatus")
        back = before
told = {{"status": status, "login": login, "password": password, "back": back}}
print("{ANSWER}" + json.dumps(told))
"""
"""The program the daemon's Python reads from its standard input on the other machine.

Its arguments: the daemon's endpoint file, the sign-in provider, and
``on`` to turn the tunnel on (anything else only looks).  A daemon
without a remote ``password`` runs no tunnel: the program then only
asks for the tunnel status.  While nobody is signed in it starts a
sign-in; told ``on`` it first gives a sign-in that waits for its user
:data:`SIGNED_IN_SECONDS` to be approved, and starts none while that
one still waits (a new one would end it).  Told ``on`` with somebody
signed in, and no tunnel up or the free Cloudflare one (whose address
changes at every start), it picks the mode :data:`MODE` and asks for
the status until the tunnel's address is there, a refusal is, or
:data:`URL_SECONDS` are over; a mode that brought no address in that
time is replaced by the one that was in force (``back``), whose tunnel
the daemon then starts again.  Every request gets a time of its own
(30 seconds, four minutes for a sign-in): the daemon also sends this
connection what its tasks do, which is passed over.  Its last line of
output is :data:`ANSWER` and JSON: the last ``status`` before that, the
``login`` reply (empty when no sign-in was started), whether the daemon
has a ``password``, and ``back`` (empty when no mode was put back).
"""

_RUN = (
    FIND_DAEMON
    + '[ -n "$h" ] || exit 7; y=${a%% *}; [ -x "$y" ] || exit 8; '
    f'KISS_HOME="$h" exec "$y" -I - "$h/{LOCAL_ENDPOINT_FILE}" '
)
"""Shell that runs :data:`CLIENT` with the Python of the machine's running daemon.

The provider and ``on`` or ``look`` follow as arguments.  Exit status
7: no daemon runs; 8: the first word of the daemon's command line is no
program (an installed daemon's is the Python of its app, by its full
path; a path with a blank in it is cut short).  ``-I``: nothing of the
login's directory or environment is imported in place of the daemon's
code.
"""


def machine_setup_tunnel(address: str, confirm: bool = False, provider: str = "google") -> str:
    """Look at the tunnel of an SSH machine's daemon; get it signed in and turned on.

    For a ``machine_add`` that answered ``is added, but its daemon
    answered the enrolment and cannot be dialled``.  Without *confirm*
    no setting of the other machine is changed: the result says how its
    tunnel stands, and while nobody is signed in to its tunnel server
    it holds the link of a sign-in the tool started there, which does
    nothing until somebody opens it and signs in.

    Args:
        address: The machine's login, ``user@host`` or ``user@host:port``.
        confirm: True, only after the user agreed (and signed in, when a
            sign-in was needed), turns the tunnel on in the mode
            ``kiss-relay`` and waits for its public address; a mode
            that brings none in two minutes is replaced by the one that
            was in force.
        provider: Who signs the user in: ``google`` or ``okta``.

    Returns:
        How the tunnel stands and what to do next: show the user the
        sign-in link (it is in the result as text), ask for the
        confirmation, call ``machine_add`` again once the public
        address answers, or why no tunnel can be turned on.
    """
    if provider not in PROVIDERS:
        return f"Nothing done: the sign-in provider is google or okta, not '{provider}'."
    try:
        ssh = normalize_ssh(address)
        done = run_script(
            ssh, f"{_RUN}{provider} {'on' if confirm else 'look'}", TUNNEL_SECONDS, CLIENT,
        )
    except MachineError as exc:
        return f"Nothing done: {exc}"
    if done.returncode == 7:
        return (
            f"Nothing done: no Sorcar daemon is running on {ssh}. Use machine_bootstrap_daemon "
            "first."
        )
    if done.returncode == 8:
        return (
            f"Nothing done: the command line of the Sorcar daemon of {ssh} does not tell the "
            "Python that runs it, so its settings cannot be reached over ssh. Its tunnel is "
            "turned on in the Settings page of that machine."
        )
    answers = [line for line in done.stdout.splitlines() if line.startswith(ANSWER)]
    if done.returncode != 0 or not answers:
        return f"Nothing done: the daemon of {ssh} could not be asked: {reason(done)}"
    told = json.loads(answers[-1].removeprefix(ANSWER))
    return _report(
        ssh, confirm, provider, told["status"], told["login"], told["password"], told["back"],
    )


def _report(
    ssh: str, confirm: bool, provider: str, status: dict[str, Any], login: dict[str, str],
    password: bool, back: str,
) -> str:
    """Return what the tool tells of the tunnel of *ssh*.

    Args:
        ssh: The machine's login.
        confirm: Whether the tool was to turn the tunnel on.
        provider: The sign-in provider it was given.
        status: The daemon's last ``tunnelStatus``.
        login: The daemon's ``tunnelLogin`` reply; empty when no sign-in was started.
        password: Whether the daemon has a remote password.
        back: The mode that was put back because :data:`MODE` brought no address; else empty.
    """
    if not password:
        return (
            f"Nothing was changed: the daemon of {ssh} has no remote password, and a daemon "
            "without one runs no tunnel. Its installer sets one, and so does the Settings "
            "page of that machine (Remote password)."
        )
    if login.get("error"):
        return (
            f"Nothing was changed: nobody is signed in to the tunnel server of {ssh}, and a "
            f"sign-in could not be started: {login['error']}"
        )
    if login:
        link = login.get("browserUrl") or (
            f"{login.get('completeUrl') or login.get('url')} "
            f"(the page asks for the code {login.get('code')})"
        )
        return (
            f"The daemon of {ssh} runs no tunnel: nobody is signed in to its tunnel server "
            f"({status.get('server')}). A sign-in with {provider} was started there; it "
            "changes nothing until somebody approves it, and lapses after 15 minutes. The "
            f"sign-in link:\n{link}\n"
            "Put this link as text into an ask_user_question question: the user opens it in a "
            "browser, signs in, and answers when that is done (the answer is also the yes to "
            "turning the tunnel on). Then call this tool again with confirm=True."
        )
    if status.get("signInRequired"):
        return (
            f"Nothing was changed: nobody has signed in to the tunnel server of {ssh} yet, and "
            "the sign-in that was started still waits for its user. Ask the user to finish it "
            "with the link they were shown, or call this tool without confirm for a new link."
        )
    who = f"mode {status.get('mode')}, signed in as {status.get('account') or 'nobody'}"
    url = status.get("url")
    if url:
        silence = _silence(url)
        if silence:
            return (
                f"The daemon of {ssh} has a tunnel at {url} ({who}), which does not answer "
                f"this machine: {silence}. Nothing more was changed."
            )
        return (
            f"The daemon of {ssh} has a tunnel at {url} ({who}), and it answers this machine. "
            "Call machine_add again."
        )
    refusal = status.get("error") or status.get("locked")
    if refusal:
        return f"Nothing was changed: the daemon of {ssh} ({who}) says: {refusal}"
    if not confirm:
        return (
            f"The daemon of {ssh} runs no tunnel ({who}). Nothing was changed. Ask the user "
            f"whether to turn its tunnel on (the KISS tunnel server, mode {MODE}); after a yes "
            "call this tool again with confirm=True."
        )
    why = status.get("loginError")
    return (
        f"The tunnel of {ssh} ({who}) got no public address in {URL_SECONDS} s"
        + (f": {why}" if why else "") + "."
        + (
            f" Its mode was set back to {back}, as it was before. Call this tool again without "
            "confirm to see how that tunnel stands."
            if back else ""
        )
    )


def _silence(url: str) -> str:
    """Return why the public address *url* does not answer this machine; empty when it does.

    The daemon answers a ``GET`` of its address with its page; a tunnel
    server with no tunnel behind the name answers with an error status
    or cuts the connection, and a name that has not spread yet is not
    found.  Asked again every three seconds until
    :data:`ANSWER_SECONDS` are over.  The address is what the other
    machine told: only an ``https://`` one is asked.
    """
    if not url.startswith("https://"):
        return "it is no https:// address and was not asked"
    deadline = time.monotonic() + ANSWER_SECONDS
    while True:
        try:
            with urllib.request.urlopen(url, timeout=10) as answer:
                answer.read(1)
            return ""
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if time.monotonic() > deadline:
                return f"{exc} (asked for {ANSWER_SECONDS:g} s)"
        time.sleep(3)
