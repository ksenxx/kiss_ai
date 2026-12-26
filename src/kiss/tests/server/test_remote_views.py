# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests of terminal and browser tabs on a remote machine.

A real local daemon (:class:`TwoClientHarness`, several real local
connections), a real remote daemon (:mod:`kiss.tests.remote_daemon`)
registered as the machine ``box``, and the real wire: a
``terminalOpen``/``browserOpen`` stamped ``machine: "box"`` runs the
shell, or opens the page, on the remote daemon
(:mod:`kiss.server.remote_views`), whose events come back to this
daemon's clients stamped with the machine.

Not covered here, as they need a failure no real pair of daemons
produces on demand (and test doubles are not used): a write that
fails on a stream the relay thread has not yet seen die
(``RemoteViewStream.send`` raising, ``_refuse`` after a send), the
remote browser failing to launch (a ``browserError`` without a tab),
a frame that is not JSON, a ``browserState`` for a page never
announced, the ``retired`` checks of the commands that follow an open
(an open meeting a stream closed as idle just too late is covered), the
machine answering two opens in reverse order (it runs a connection's
commands in order, and nothing real holds one page's attach while
another's completes), and a machine older than the ``openId`` echo (the
oldest-opener fallback of ``_take_opener``).  The pages a
chat tab's binding brings here (the stream's ``browserList``) are
covered by :mod:`kiss.tests.server.test_remote_bound_tab_browser_pages`.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar import web_stealth
from kiss.agents.sorcar.local_endpoint import LOCAL_ENDPOINT_FILE
from kiss.core.user_config import save_config
from kiss.server.browser_tab import BrowserTabService
from kiss.server.remote_views import RemoteViews, RemoteViewStream, namespaced, split_tab_id
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.conftest import find_free_port
from kiss.tests.remote_daemon import RemoteDaemon, start_remote_daemon
from kiss.tests.server.frame_picture import picture
from kiss.tests.server.pause import Pause, Pauses, noted
from kiss.tests.server.test_terminal_tab_service import session_count
from kiss.tests.server.test_user_browser_relay import Peer
from kiss.tests.server.two_client_harness import Client, TwoClientHarness

_PLAYWRIGHT_CACHE = Path.home() / ".cache" / "ms-playwright"


def _restore_env(key: str, value: str | None) -> None:
    """Set the environment variable *key* back to *value* (``None``: unset)."""
    if value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = value


def _seen_route(event: threading.Event, name: str, fields: dict[str, Any], local: Any) -> bool:
    """Set *event* once a *name* command with *fields* enters ``RemoteViews.route``.

    A :class:`Pause` matching that holds none.  The command entered the
    daemon after the one a test holds took the lock both need, so it is
    relayed after that one whether or not it waits on the lock yet.
    """
    cmd = local["cmd"]
    if cmd.get("type") == name and all(cmd.get(k) == v for k, v in fields.items()):
        event.set()
    return False


def _route_seen(event: threading.Event, name: str, **fields: Any) -> Pause:
    """A :class:`Pause` that holds nothing and sets *event* (:func:`_seen_route`)."""
    return Pause(RemoteViews.route.__code__, partial(_seen_route, event, name, fields))


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        title = "Remote Home" if self.path == "/" else self.path
        body = f"<html><head><title>{title}</title></head><body>{title}</body></html>"
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return


class RemoteViewsTest(TwoClientHarness):
    """One local daemon with two pages, one remote daemon as the machine ``box``."""

    def setUp(self) -> None:
        # Each resource is undone by a cleanup registered as it is acquired:
        # a setup step that fails still releases what came before it.
        super().setUp()
        mach.save_machines([])
        self.addCleanup(mach.save_machines, [])
        self.remote_dir = tempfile.mkdtemp(prefix="remote_views_")
        self.addCleanup(shutil.rmtree, self.remote_dir, ignore_errors=True)
        self.remote_work = Path(self.remote_dir) / "work"
        self.remote_work.mkdir()
        remote_home = Path(self.remote_dir) / "home"
        self.remote = start_remote_daemon(
            remote_home,
            password="pw-remote",
            # Keep the real user's login-shell startup files out of the fixture.
            env={"HOME": str(remote_home)},
        )
        self.addCleanup(self._stop_remote)
        self.a = self.open_client("a")
        self.b = self.open_client("b")
        self._machine_action(
            self.a, 1, action="add", name="box", address=self.remote.url,
            machinePassword="pw-remote",
        )

    def _stop_remote(self) -> None:
        """Stop the remote daemon ``self.remote`` is now (a test may have restarted it)."""
        self.remote.stop()

    # -- helpers -----------------------------------------------------------

    def _views(self) -> Any:
        return self.server._server_api.remote_views

    def _output(self, client: Client, tab_id: str) -> str:
        return "".join(
            str(e.get("data", "")) for e in client.of_type("terminalData", tab_id=tab_id)
        )

    def _show(self, client: Client, tab_id: str) -> None:
        """Tell the daemon *client* shows the tab at 400x300 (frames wanted)."""
        client.send({
            "type": "browserViewport", "tab_id": tab_id, "width": 400, "height": 300,
            "visible": True,
        })

    def _hide(self, client: Client, tab_id: str) -> None:
        client.send({
            "type": "browserViewport", "tab_id": tab_id, "width": 0, "height": 0,
            "visible": False,
        })

    def _viewers(self, tab_id: str) -> set[str]:
        """The local connections the stream of ``box`` streams the page to."""
        stream = self._views()._streams["box"]
        with stream.lock:
            return set(stream.viewers.get(split_tab_id(tab_id)[0], ()))

    @staticmethod
    def _frames(tab_id: str, *clients: Client) -> int:
        """How many frames of the page *clients* got between them."""
        return sum(len(c.of_type("browserFrame", tab_id=tab_id)) for c in clients)

    def _more_frames(self, client: Client, tab_id: str) -> None:
        """Reload the page and wait for *client* to get a fresh frame."""
        before = len(client.of_type("browserFrame", tab_id=tab_id))
        client.send({"type": "browserNavigate", "tab_id": tab_id, "action": "reload", "url": ""})
        self.wait_for(
            lambda: len(client.of_type("browserFrame", tab_id=tab_id)) > before, timeout=60,
            what=f"{client.name}: more frames",
        )

    def _open_terminal(
        self, client: Client, tab_id: str, work_dir: str = "", machine: str = "box",
    ) -> dict[str, Any]:
        if sys.platform == "win32":
            self.skipTest("terminal tabs need a pty")
        client.send({
            "type": "terminalOpen", "tab_id": tab_id, "cols": 100, "rows": 30,
            "workDir": work_dir, "machine": machine,
        })
        return self.wait_event(client, "terminalOpened", timeout=60, tab_id=tab_id)

    def _machine_action(self, client: Client, generation: int, **action: str) -> None:
        """Run a ``machineAction`` of *client* to its error-free answer."""
        client.send({"type": "machineAction", "generation": generation, **action})
        answer = self.wait_event(client, "machines", timeout=60, generation=generation)
        self.assertEqual(answer["error"], "")

    def _shell_home(self, client: Client, tab_id: str) -> str:
        """The ``$HOME`` of the shell behind *tab_id*: the home of the daemon that runs it."""
        client.send({
            "type": "terminalInput", "tab_id": tab_id,
            "data": "printf '<home>%s</home>\\n' \"$HOME\"\n",
        })
        # The typed line is echoed too: it has the ``%s`` the answer has not.
        found = self.wait_for(
            lambda: re.search(r"<home>([^<%]+)</home>", self._output(client, tab_id)),
            timeout=60, what=f"the home of the shell of {tab_id}",
        )
        return str(found.group(1))

    # -- terminal ------------------------------------------------------------

    def test_terminal_runs_on_the_machine_for_its_opener_only(self) -> None:
        a, b = self.a, self.b
        opened = self._open_terminal(a, "term-1", work_dir=str(self.remote_work))
        self.assertEqual(opened["machine"], "box")
        self.assertFalse(opened["attached"])

        a.send({
            "type": "terminalInput", "tab_id": "term-1",
            "data": 'echo marker-$((40+2)) "in=[$(pwd -P)]"; stty size\n',
        })
        # The shell runs in the folder named on the machine.
        marker = f"marker-42 in=[{os.path.realpath(self.remote_work)}]"
        self.wait_for(
            lambda: marker in self._output(a, "term-1")
            and "30 100" in self._output(a, "term-1"),
            timeout=60, what="the remote shell's echo",
        )
        a.send({"type": "terminalResize", "tab_id": "term-1", "cols": 120, "rows": 40})
        a.send({"type": "terminalInput", "tab_id": "term-1", "data": "stty size\n"})
        self.wait_for(lambda: "40 120" in self._output(a, "term-1"), timeout=60, what="resize")
        # Every event of the shell went to the page that opened it.
        self.assertEqual(b.of_type("terminalOpened") + b.of_type("terminalData"), [])
        for ev in a.of_type("terminalData", tab_id="term-1"):
            self.assertEqual(ev["machine"], "box")
        # The local daemon ran no shell of its own.
        self.assertEqual(session_count(self.server._agent_server.terminals), 0)

        a.send({"type": "terminalInput", "tab_id": "term-1", "data": "exit 3\n"})
        exited = self.wait_event(a, "terminalExit", timeout=60, tab_id="term-1")
        self.assertEqual(exited["code"], 3)
        # Closing the tab ends the machine's stream: nothing is left on it.
        a.send({"type": "terminalClose", "tab_id": "term-1"})
        self.wait_for(lambda: not self._views()._streams, timeout=30, what="idle stream closed")

    def test_terminal_on_an_unknown_machine_is_refused_to_the_sender(self) -> None:
        a = self.a
        a.send({
            "type": "terminalOpen", "tab_id": "term-x", "cols": 80, "rows": 24,
            "workDir": "", "machine": "nowhere",
        })
        err = self.wait_event(a, "terminalError", tab_id="term-x")
        self.assertIn("nowhere is not a registered machine", err["text"])
        self.assertEqual(self.b.of_type("terminalError"), [])
        self.assertEqual(self._views()._streams, {})
        # Without a machine the shell is this daemon's, as before; a
        # browser command with a plain id is this daemon's too.
        self._open_terminal(a, "term-local", machine="")
        self.assertEqual(session_count(self.server._agent_server.terminals), 1)
        a.send({"type": "browserViewport", "tab_id": "browser__9", "visible": False})
        a.send({"type": "terminalClose", "tab_id": "term-local"})
        self.wait_for(
            lambda: session_count(self.server._agent_server.terminals) == 0, what="hung up",
        )
        self.assertEqual(self._views()._streams, {})

    def test_losing_the_machine_ends_its_terminal(self) -> None:
        a = self.a
        self._open_terminal(a, "term-lost")
        self.remote.stop()
        err = self.wait_event(a, "terminalError", timeout=60, tab_id="term-lost")
        self.assertIn("lost the connection to box", err["text"])
        self.assertEqual(self._views()._streams, {})
        # A command for the gone terminal is nobody's: not the local daemon's either.
        a.send({"type": "terminalInput", "tab_id": "term-lost", "data": "echo x\n"})
        a.send({"type": "terminalClose", "tab_id": "term-lost"})
        time.sleep(0.3)
        self.assertEqual(session_count(self.server._agent_server.terminals), 0)

    def test_a_dropped_page_s_terminal_is_reclaimed_by_its_reload(self) -> None:
        a = self.a
        self._open_terminal(a, "term-r")
        a.send({"type": "terminalInput", "tab_id": "term-r", "data": "MARK=kept-$$; echo $MARK\n"})
        self.wait_for(lambda: "kept-" in self._output(a, "term-r"), timeout=60, what="echo")
        a.close()
        # The reloaded page claims the shell (within the grace period).
        c = self.open_client("c")
        opened = self._open_terminal(c, "term-r")
        self.assertTrue(opened["attached"])
        c.send({"type": "terminalInput", "tab_id": "term-r", "data": "echo again-$MARK\n"})
        self.wait_for(
            lambda: "again-kept-" in self._output(c, "term-r"), timeout=60, what="reattach",
        )
        c.send({"type": "terminalClose", "tab_id": "term-r"})
        self.wait_for(lambda: not self._views()._streams, timeout=30, what="idle stream closed")

    def test_a_dropped_page_s_terminal_is_hung_up_after_the_grace_period(self) -> None:
        a = self.a
        self._open_terminal(a, "term-g")
        # A second terminal stays open until the daemon stops (close_all).
        self._open_terminal(self.b, "term-kept")
        stream = self._views()._streams["box"]
        a.close()
        self.wait_for(lambda: a.closed, what="page gone")
        # Nobody reclaimed the shell: the grace timer hangs it up (run
        # here directly, the real timer fires after GRACE_SECONDS).
        self._views()._hang_up_detached(stream, "term-g", "no-such-conn")
        self.assertIn("term-g", stream.terminals)  # another connection's claim is kept
        with stream.lock:
            conn_id = stream.terminals["term-g"]
        self._views()._hang_up_detached(stream, "term-g", conn_id)
        self.assertNotIn("term-g", stream.terminals)
        # The stream stays for the other terminal.
        time.sleep(0.3)
        self.assertIs(self._views()._streams.get("box"), stream)

    def test_a_terminal_obeys_the_page_that_opened_it_only(self) -> None:
        """Input, resize and close from another page are ignored (as locally)."""
        a, b = self.a, self.b
        self._open_terminal(a, "term-own")
        b.send({
            "type": "terminalInput", "tab_id": "term-own",
            "data": "echo unexpected-$((7*13))\n",
        })
        b.send({"type": "terminalResize", "tab_id": "term-own", "cols": 10, "rows": 10})
        b.send({"type": "terminalClose", "tab_id": "term-own"})
        # A connection's commands are dispatched one after another: b's
        # answer to a later request proves its three were routed.
        b.send({"type": "getInputHistory"})
        self.wait_event(b, "inputHistory", timeout=60)
        a.send({
            "type": "terminalInput", "tab_id": "term-own",
            "data": "echo mine-$((6*7)); stty size\n",
        })
        # The size comes in a later read than the echo: wait for both.
        self.wait_for(
            lambda: "30 100" in self._output(a, "term-own"), timeout=60, what="a's own size",
        )
        out = self._output(a, "term-own")
        self.assertIn("mine-42", out)
        self.assertNotIn("unexpected-91", out)
        self.assertEqual(a.of_type("terminalExit"), [])
        self.assertEqual(b.of_type("terminalData") + b.of_type("terminalError"), [])
        # Neither daemon treated b's commands as its own.
        self.assertEqual(session_count(self.server._agent_server.terminals), 0)
        self.assertIn("term-own", self._views()._streams["box"].terminals)
        a.send({"type": "terminalClose", "tab_id": "term-own"})
        self.wait_for(lambda: not self._views()._streams, timeout=30, what="idle stream closed")

    def test_the_grace_hang_up_never_kills_a_shell_a_reload_reclaimed(self) -> None:
        """The hang-up's owner check and its ``terminalClose`` are one step.

        The hang-up is held just before it sends (the window a reload's
        ``terminalOpen`` could slip into); the reload's open either waits
        for the close (and starts a fresh shell) or the hang-up finds
        the shell claimed: the reclaimed shell is never closed under
        the page that holds it.
        """
        a = self.a
        self._open_terminal(a, "term-race")
        views, stream = self._views(), self._views()._streams["box"]
        with stream.lock:
            conn_a = stream.terminals["term-race"]
        a.close()
        self.wait_for(lambda: a.closed, what="page gone")
        c = self.open_client("c")
        pause = Pause(
            RemoteViewStream.send.__code__,
            lambda local: local["cmd"].get("type") == "terminalClose",
        )
        reopened = threading.Event()
        with Pauses(pause, _route_seen(reopened, "terminalOpen")):
            hang_up = threading.Thread(
                target=views._hang_up_detached, args=(stream, "term-race", conn_a),
            )
            hang_up.start()
            self.assertTrue(pause.paused.wait(10), "the hang-up reached its send")
            c.send({
                "type": "terminalOpen", "tab_id": "term-race", "cols": 80, "rows": 24,
                "workDir": "", "machine": "box",
            })
            self.assertTrue(reopened.wait(30), "c's open reached its route")
            self.assertFalse(pause.expired)
            pause.release()
            hang_up.join(30)
        opened = self.wait_event(c, "terminalOpened", timeout=60, tab_id="term-race")
        c.send({"type": "terminalInput", "tab_id": "term-race", "data": "echo alive-$((6*7))\n"})
        self.wait_for(
            lambda: "alive-42" in self._output(c, "term-race") or c.of_type("terminalExit"),
            timeout=60, what="c's shell answering",
        )
        self.assertEqual(c.of_type("terminalExit"), [])
        self.assertFalse(opened["attached"])  # the open waited for the hang-up
        c.send({"type": "terminalClose", "tab_id": "term-race"})
        self.wait_for(lambda: not self._views()._streams, timeout=30, what="idle stream closed")

    def test_the_hung_up_shells_exit_never_reaches_the_page_that_reopened_its_tab(self) -> None:
        """The old shell's exit, relayed after the re-open was booked, goes to nobody.

        The hang-up is held right after its ``terminalClose`` (before it
        could retire the idle stream), so the reload's ``terminalOpen``
        is booked on that same stream; the hung-up shell's
        ``terminalExit`` is held at the stream's relay until that
        booking is in, so it is relayed to a stream that has an owner
        for the tab, who must not get it.
        """
        a = self.a
        self._open_terminal(a, "term-again")
        views, stream = self._views(), self._views()._streams["box"]
        with stream.lock:
            conn_a = stream.terminals["term-again"]
        a.close()
        self.wait_for(lambda: a.closed, what="page gone")
        c = self.open_client("c")
        old_exit = Pause(
            RemoteViewStream._relay_terminal.__code__,
            lambda local: local["msg"].get("type") == "terminalExit",
        )
        pause = Pause(RemoteViews.close_if_idle.__code__, lambda local: True)
        with Pauses(old_exit, pause):
            hang_up = threading.Thread(
                target=views._hang_up_detached, args=(stream, "term-again", conn_a),
            )
            hang_up.start()
            self.assertTrue(pause.paused.wait(10), "the hang-up sent its close")
            c.send({
                "type": "terminalOpen", "tab_id": "term-again", "cols": 80, "rows": 24,
                "workDir": "", "machine": "box",
            })
            self.wait_for(
                lambda: "term-again" in stream.terminals, what="c's open booked on the stream",
            )
            self.assertTrue(old_exit.paused.wait(10), "the old shell's exit reached the relay")
            old_exit.release()
            pause.release()
            hang_up.join(30)
        self.assertIs(self._views()._streams.get("box"), stream)  # kept: c's terminal
        opened = self.wait_event(c, "terminalOpened", timeout=60, tab_id="term-again")
        self.assertFalse(opened["attached"])
        c.send({"type": "terminalInput", "tab_id": "term-again", "data": "echo kept-$((6*7))\n"})
        self.wait_for(
            lambda: "kept-42" in self._output(c, "term-again") or c.of_type("terminalExit"),
            timeout=60, what="c's shell answering",
        )
        self.assertEqual(c.of_type("terminalExit"), [])
        c.send({"type": "terminalClose", "tab_id": "term-again"})
        self.wait_for(lambda: not self._views()._streams, timeout=30, what="idle stream closed")

    def test_losing_the_machine_fails_a_pending_browser_open(self) -> None:
        """Every ``browserOpen`` the machine never answered gets one ``browserError``."""
        a, b, c = self.a, self.b, self.open_client("c")
        self._open_terminal(a, "term-keep")  # keeps the stream open
        stream = self._views()._streams["box"]
        # The machine's daemon stops reading: the opens of b and c stay pending.
        os.kill(self.remote.pid, signal.SIGSTOP)
        try:
            for client in (b, c):
                client.send({"type": "browserOpen", "url": "", "machine": "box"})
            self.wait_for(lambda: len(stream.openers) == 2, what="both opens pending")
        finally:
            self.remote.stop()
        self.wait_event(a, "terminalError", timeout=60, tab_id="term-keep")
        for client in (b, c):
            err = self.wait_event(client, "browserError", timeout=60, tab_id="")
            self.assertIn("lost the connection to box", err["text"])
            self.assertEqual(err["machine"], "box")
            self.assertEqual(len(client.of_type("browserError")), 1)
        self.assertEqual(a.of_type("browserError"), [])
        self.assertEqual(self._views()._streams, {})

    def test_an_open_that_twice_meets_a_retiring_stream_is_refused_to_its_sender(self) -> None:
        """A stream retiring under a ``terminalOpen`` is retried once; the second time is refused.

        The window is between ``_stream_for`` handing out the registered
        stream and ``_book`` recording the open on it: the stream is
        closed as idle (``close_if_idle``) at the entry of ``_forward``,
        on both attempts.  The sender must be told (audit 2026-10-16
        server-rest-a F1: it got nothing and its opening tab stayed
        stuck), and the streams that retired are gone.
        """
        a, b, views = self.a, self.b, self._views()
        retired: list[RemoteViewStream] = []

        def retire_under(local: dict[str, Any]) -> bool:
            # Runs on the routing thread as ``_forward`` is entered: the
            # real ``close_if_idle`` retires the stream the command was
            # just handed, before ``_book`` sees it.  Never pauses.
            views.close_if_idle(local["stream"])
            retired.append(local["stream"])
            return False

        with Pause(RemoteViews._forward.__code__, retire_under):
            a.send({
                "type": "terminalOpen", "tab_id": "term-retired", "cols": 80, "rows": 24,
                "workDir": "", "machine": "box",
            })
            err = self.wait_event(a, "terminalError", timeout=60, tab_id="term-retired")
        self.assertIn("lost the connection to box", err["text"])
        self.assertEqual(len(retired), 2)
        self.assertIsNot(retired[0], retired[1])
        self.assertTrue(all(s.retired for s in retired))
        self.assertEqual(views._streams, {})
        self.assertEqual(a.of_type("terminalOpened"), [])
        self.assertEqual(b.of_type("terminalError"), [])
        # The machine is fine: the next open gets a fresh stream and a shell.
        self._open_terminal(a, "term-after")
        a.send({"type": "terminalClose", "tab_id": "term-after"})
        self.wait_for(lambda: not views._streams, timeout=30, what="idle stream closed")

    def test_a_machine_registered_again_or_removed_takes_its_stream_with_it(self) -> None:
        """An open goes to the machine as it is registered now, not to an earlier one's stream.

        The name ``box`` is given to a second daemon while a shell of
        the first one is open: that shell's page is told, and the next
        shell runs on the second daemon.  Once removed, the machine
        takes no open, and its shell ends the same way.
        """
        a, b, views = self.a, self.b, self._views()
        self._open_terminal(a, "term-first")
        first = views._streams["box"]
        home = Path(tempfile.mkdtemp(prefix="remote_views_second_"))
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        second = start_remote_daemon(home, password="pw-second", env={"HOME": str(home)})
        self.addCleanup(second.stop)
        self._machine_action(
            b, 2, action="add", name="box", address=second.url, machinePassword="pw-second",
        )
        self._open_terminal(a, "term-second")
        self.assertEqual(self._shell_home(a, "term-second"), str(home))
        ended = self.wait_event(a, "terminalError", timeout=60, tab_id="term-first")
        self.assertEqual(
            (ended["text"], ended["machine"]), ("box: the machine registry changed", "box"),
        )
        self.assertTrue(first.retired)
        self.assertEqual(views._streams["box"].machine.url, second.url)

        self._machine_action(b, 3, action="remove", name="box")
        a.send({
            "type": "terminalOpen", "tab_id": "term-third", "cols": 80, "rows": 24,
            "workDir": "", "machine": "box",
        })
        refused = self.wait_event(a, "terminalError", timeout=60, tab_id="term-third")
        self.assertIn("box is not a registered machine", refused["text"])
        self.wait_event(a, "terminalError", timeout=60, tab_id="term-second")
        self.assertEqual(views._streams, {})
        self.assertEqual(b.of_type("terminalError"), [])

    def test_a_stream_connected_while_its_machine_left_the_registry_is_not_kept(self) -> None:
        """A registration that changes during a stream's handshake refuses the open it was for.

        The stream is held once connected, before it is registered
        here, and the machine is removed meanwhile: the shell is not
        opened on a machine the registry no longer names, and no
        stream to it stays behind.
        """
        a, b, views = self.a, self.b, self._views()
        connected = Pause(
            threading.Thread.start.__code__,
            lambda local: local["self"].name == "remote-views-box",
        )
        with connected:
            a.send({
                "type": "terminalOpen", "tab_id": "term-raced", "cols": 80, "rows": 24,
                "workDir": "", "machine": "box",
            })
            self.assertTrue(connected.paused.wait(30), "the open never connected a stream")
            self._machine_action(b, 2, action="remove", name="box")
        answer = self.wait_for(
            lambda: [e for e in a.events if e.get("tab_id") == "term-raced"],
            timeout=60, what="the answer to the open",
        )[0]
        self.assertEqual(
            (answer["type"], answer.get("text")),
            ("terminalError", "box: the machine registry changed, try again"),
        )
        self.assertEqual(views._streams, {})

    def test_the_first_stream_to_an_entry_of_an_older_version_is_kept(self) -> None:
        """An entry without a key gets its key at the dial of its first stream: the open is served.

        The registry then holds the entry as that dial enrolled it,
        which is the machine of the stream: nothing changed under it.
        """
        [box] = mach.load_machines()
        mach.save_machines([mach.Machine(name="box", url=box.url, password="pw-remote")])

        opened = self._open_terminal(self.a, "term-old")

        [enrolled] = mach.load_machines()
        self.assertEqual((opened["machine"], enrolled.key), ("box", box.key))
        self.assertEqual(self._views()._streams["box"].machine, enrolled)

    # -- browser -------------------------------------------------------------

    def test_browser_tab_ids(self) -> None:
        self.assertEqual(namespaced("browser__3", "box"), "browser__3@box")
        self.assertEqual(split_tab_id("browser__3@box"), ("browser__3", "box"))
        self.assertEqual(split_tab_id("browser__3"), ("browser__3", ""))

    def _with_headless_remote(self, check: Callable[[str], None], here: bool = False) -> None:
        """Run *check(base_url)* against ``box`` restarted with a headless browser.

        A small HTTP server (titles ``Remote Home`` and the path) is the
        remote browser's home page; the remote daemon inherits the
        environment that makes its browser headless, so it is restarted.
        With *here*, ``box`` is a second daemon of this process instead
        (``self.box``, sharing this daemon's home): its browser service
        can then be held (:class:`Pause`) and called as its agents call it.
        """
        if not _PLAYWRIGHT_CACHE.is_dir():
            self.skipTest("Playwright browsers are not installed")
        # Each acquisition registers its own undo at once: a failure anywhere
        # (the restart, the re-add, *check*) undoes what was done, in reverse.
        with contextlib.ExitStack() as undo:
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            undo.callback(httpd.server_close)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            undo.callback(httpd.shutdown)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            for key, value in (("KISS_HEADLESS", "1"), ("KISS_BROWSER_HOME", base + "/")):
                undo.callback(_restore_env, key, os.environ.get(key))
                os.environ[key] = value
            undo.callback(web_stealth.stop_virtual_display)
            self.remote.stop()
            if here:
                save_config({"remote_password": "pw-remote"})
                self.box = RemoteAccessServer(
                    host="127.0.0.1", port=find_free_port(), work_dir=str(self.remote_work),
                    use_tunnel=False, local_endpoint_file=Path(self.remote_dir) / "box.json",
                )
                undo.callback(self._stop_box)
                asyncio.run_coroutine_threadsafe(self.box.start_async(), self.loop).result(60)
                address = f"https://127.0.0.1:{self.box.port}"
            else:
                self.remote = start_remote_daemon(
                    Path(self.remote_dir) / "home2", password="pw-remote",
                )
                address = self.remote.url
            # The answer to this add, not any earlier ``machines`` push.
            self._machine_action(
                self.a, 2, action="add", name="box", address=address,
                machinePassword="pw-remote",
            )
            check(base)

    def _stop_box(self) -> None:
        """Stop ``self.box``, the second daemon of this process."""
        asyncio.run_coroutine_threadsafe(self.box.stop_async(), self.loop).result(60)

    def _open_page(self, client: Client, url: str) -> str:
        """Open *url* on ``box`` from *client*; the namespaced id of the focused tab."""
        before = len(client.of_type("openBrowserTab", focus=True))
        client.send({"type": "browserOpen", "url": url, "machine": "box"})
        opened = self.wait_for(
            lambda: client.of_type("openBrowserTab", focus=True)[before:], timeout=120,
            what=f"{client.name}: the tab of {url}",
        )
        return str(opened[0]["tab_id"])

    @staticmethod
    def _live_remote_tabs(client: Client) -> set[str]:
        """The remote tabs *client* ends up with, replaying its events in order."""
        live: set[str] = set()
        for ev in list(client.events):
            if ev.get("type") == "browserTabs" and ev.get("remote"):
                live = {str(t["tab_id"]) for t in ev["tabs"]}
            elif ev.get("type") == "openBrowserTab" and ev.get("machine"):
                live.add(str(ev["tab_id"]))
            elif ev.get("type") == "closeBrowserTab" and ev.get("machine"):
                live.discard(str(ev["tab_id"]))
        return live

    def test_browser_page_on_the_machine_is_a_tab_on_every_page_here(self) -> None:
        self._with_headless_remote(self._check_browser)

    def test_concurrent_viewport_and_open_commands_reach_the_machine_in_order(self) -> None:
        self._with_headless_remote(self._check_ordering)

    def _check_ordering(self, base: str) -> None:
        """What a command meant here and when it reaches the machine agree.

        The last viewer's hide is held just before it is sent while
        another page shows the tab: the show must not be overtaken by
        the stale hide (which would stop the frames for the new viewer).
        Then one page's ``browserOpen`` is held likewise while another's
        goes: the focused reply of each page's own open comes back to it.
        """
        a, b = self.a, self.b
        tab_id = self._open_page(a, base + "/")
        self.wait_event(b, "openBrowserTab", timeout=60, tab_id=tab_id)
        self._show(a, tab_id)
        self.wait_event(a, "browserFrame", timeout=60, tab_id=tab_id)
        pause = Pause(
            RemoteViewStream.send.__code__,
            lambda local: local["cmd"].get("type") == "browserViewport"
            and not local["cmd"].get("visible"),
        )
        shown = threading.Event()
        with Pauses(pause, _route_seen(shown, "browserViewport", visible=True)):
            self._hide(a, tab_id)
            self.assertTrue(pause.paused.wait(10), "a's hide reached its send")
            self._show(b, tab_id)
            self.assertTrue(shown.wait(30), "b's show reached its route")
            self.assertFalse(pause.expired)
            pause.release()
        self.wait_event(b, "browserFrame", timeout=60, tab_id=tab_id)
        self.assertEqual(len(self._viewers(tab_id)), 1)
        before = len(b.of_type("browserFrame", tab_id=tab_id))
        b.send({"type": "browserNavigate", "tab_id": tab_id, "action": "reload", "url": ""})
        self.wait_for(
            lambda: len(b.of_type("browserFrame", tab_id=tab_id)) > before, timeout=15,
            what="frames for the new viewer after the stale hide",
        )

        pause = Pause(
            RemoteViewStream.send.__code__,
            lambda local: local["cmd"].get("type") == "browserOpen"
            and str(local["cmd"].get("url", "")).endswith("/pageA"),
        )
        second = threading.Event()
        with Pauses(pause, _route_seen(second, "browserOpen", url=base + "/pageB")):
            a.send({"type": "browserOpen", "url": base + "/pageA", "machine": "box"})
            self.assertTrue(pause.paused.wait(10), "a's open reached its send")
            b.send({"type": "browserOpen", "url": base + "/pageB", "machine": "box"})
            self.assertTrue(second.wait(30), "b's open reached its route")
            self.assertFalse(pause.expired)
            pause.release()
        # The focused reply precedes the page's navigation: the page each
        # reply names is told by the state that follows.
        opened: dict[str, str] = {}
        for client, page in ((a, "/pageA"), (b, "/pageB")):
            focused = self.wait_for(
                lambda: [
                    e for e in client.of_type("openBrowserTab", focus=True)
                    if e["tab_id"] != tab_id
                ],
                timeout=120, what=f"the focused reply to {page}",
            )
            self.assertEqual(len(focused), 1)
            self.assertEqual(focused[0]["machine"], "box")
            opened[page] = focused[0]["tab_id"]
            self.wait_event(
                client, "browserState", timeout=60, tab_id=opened[page], url=base + page,
            )

        # The first page closes while b shows it.  b's page then hides the
        # gone tab as it drops its view, and a show still on its way lands
        # behind the close: neither is booked for a page the stream (kept
        # open by the other two) no longer has.
        a.send({"type": "browserClose", "tab_id": tab_id})
        self.wait_event(b, "closeBrowserTab", timeout=60, tab_id=tab_id)
        self._hide(b, tab_id)
        self._show(b, tab_id)
        self._show(b, opened["/pageB"])  # b's commands are handled in order
        self.wait_for(
            lambda: len(self._viewers(opened["/pageB"])) == 1, timeout=15,
            what="b's later show booked",
        )
        stream = self._views()._streams["box"]
        with stream.lock:
            self.assertNotIn(split_tab_id(tab_id)[0], stream.viewers)

    def test_an_agent_s_page_on_the_machine_takes_no_waiting_open_s_reply(self) -> None:
        self._with_headless_remote(self._check_replies, here=True)

    def _check_replies(self, base: str) -> None:
        """A ``browserOpen`` gets its own reply, whatever the machine announces meanwhile.

        a's open is held inside the machine, before its browser is
        asked, and b's waits behind it.  Meanwhile an agent of the
        machine calls for attention: every page here switches to its
        tab, and neither waiting open is spent on it.  Released, each
        open switches the page that asked, alone, to what it asked for.
        """
        a, b = self.a, self.b
        with Pause(
            BrowserTabService.open.__code__,
            lambda local: str(local.get("url", "")).endswith("/pageA"),
        ) as held:
            a.send({"type": "browserOpen", "url": base + "/pageA", "machine": "box"})
            self.assertTrue(held.paused.wait(60), "a's open reached the machine")
            b.send({"type": "browserOpen", "url": base + "/pageB", "machine": "box"})
            self.wait_for(
                lambda: len(self._views()._streams["box"].openers) == 2, what="both opens waiting",
            )
            self.assertTrue(self.box._agent_server.browser_tabs.open_for_user(base + "/agent"))
            agent_tab = self.wait_event(b, "openBrowserTab", focus=True)["tab_id"]
            self.wait_event(a, "openBrowserTab", focus=True, tab_id=agent_tab)
        for client, page in ((a, "/pageA"), (b, "/pageB")):
            self.wait_for(
                lambda: len(client.of_type("openBrowserTab", focus=True)) == 2, timeout=120,
                what=f"{client.name} switched to its own page",
            )
            agent, own = client.of_type("openBrowserTab", focus=True)
            self.assertEqual(agent["tab_id"], agent_tab)
            self.wait_event(
                client, "browserState", timeout=60, tab_id=own["tab_id"], url=base + page,
            )

    def test_a_losing_candidate_stream_dropped_before_its_close_keeps_the_winners_pages(
        self,
    ) -> None:
        self._with_headless_remote(self._check_losing_candidate)

    def _check_losing_candidate(self, base: str) -> None:
        """A losing candidate neither resurrects a closed page nor closes the winner's pages.

        Hold its socket close and one queued open until the winner has
        closed that page.  Even before the matching queued close is
        relayed, no surface may see the stale open.  Losing the candidate's
        socket must also leave the winner's other page intact.
        """
        a, b, views = self.a, self.b, self._views()
        losers: list[RemoteViewStream] = []

        def not_the_winner(local: dict[str, Any]) -> bool:
            if local["self"] is views._streams.get("box"):
                return False
            losers.append(local["self"])
            return True

        connecting = Pause(RemoteViewStream.__init__.__code__, lambda local: True)
        # The nested holds span at most 360 s of bounded waits below; each
        # outlasts them all, and leaving the block releases every one.
        hold = 600.0
        closing = Pause(RemoteViewStream.close.__code__, not_the_winner, hold)
        stale_open = Pause(
            RemoteViewStream._relay_browser.__code__,
            lambda local: local["self"] in losers and local["kind"] == "openBrowserTab",
            hold,
        )
        stale_close = Pause(
            RemoteViewStream._relay_browser.__code__,
            lambda local: local["self"] in losers and local["kind"] == "closeBrowserTab",
            hold,
        )
        listed = threading.Event()
        answered = Pause(
            RemoteViewStream._relay_snapshot.__code__,
            lambda local: local["self"] in losers and noted(listed, local),
        )
        with Pauses(connecting, closing, stale_open, stale_close, answered):
            a.send({"type": "browserOpen", "url": base + "/", "machine": "box"})
            self.assertTrue(connecting.paused.wait(30), "a's open never connected a stream")
            # b's open connects and registers the winner while a's is held.
            b.send({"type": "browserOpen", "url": base + "/second", "machine": "box"})
            # Within the 60 s a Pause holds a thread: a's connect must still be held.
            second = str(self.wait_event(b, "openBrowserTab", timeout=50, focus=True)["tab_id"])
            winner = views._streams["box"]
            self.assertFalse(connecting.expired, "a's held connect was let go before b won")
            connecting.release()
            self.assertTrue(closing.paused.wait(30), "the loser never reached its close")
            loser = losers[0]
            # The machine tells a stream of its pages once the stream asked
            # for them, as the one in service did.  A stream that was in
            # service until another replaced it asked too: the loser asks
            # as that one did, and has its answer.
            loser.request_pages()
            self.assertTrue(listed.wait(30), "the loser never had the machine's pages")
            # A page opened through the winner now is relayed by both
            # streams (a's own commands queue behind its held open).
            b.send({"type": "browserOpen", "url": base + "/third", "machine": "box"})
            third = str(
                self.wait_for(
                    lambda: [
                        e for e in b.of_type("openBrowserTab", focus=True)
                        if e["tab_id"] != second
                    ],
                    timeout=120, what="the reply to b's second open",
                )[0]["tab_id"]
            )
            self.assertTrue(stale_open.paused.wait(30), "the loser received the page's open")
            b.send({"type": "browserClose", "tab_id": third})
            for client in (a, b):
                self.wait_event(client, "closeBrowserTab", timeout=60, tab_id=third)
            self.assertFalse(stale_open.expired, "the stale open was let go before the close")
            stale_open.release()
            self.assertTrue(stale_close.paused.wait(30), "the loser passed the stale open")
            # ready is a delivery barrier; inspect lifecycle events, not its
            # repairing snapshot, while the loser's matching close is held.
            snapshots = len(b.of_type("browserTabs", remote=True))
            b.ready()
            self.wait_for(
                lambda: len(b.of_type("browserTabs", remote=True)) > snapshots,
                timeout=30, what="the snapshot answering b's ready",
            )
            self.assertFalse(stale_close.expired, "the stale close was let go before the ready")
            lifecycle = [
                e["type"] for e in b.events
                if e.get("tab_id") == third
                and e["type"] in ("openBrowserTab", "closeBrowserTab")
            ]
            self.assertEqual(lifecycle[-1], "closeBrowserTab", lifecycle)
            # The loser's connection drops before its normal close.
            loser._ws.close()
            stale_close.release()
            loser._thread.join(30)
            self.assertFalse(loser._thread.is_alive())
            self.assertFalse(closing.expired, "the loser's close was let go before its drop")
            closing.release()
        self.wait_event(a, "openBrowserTab", timeout=120, focus=True)
        self.assertIs(views._streams.get("box"), winner)
        self.assertIn(split_tab_id(second)[0], winner.browser_tabs)
        self.assertNotIn(split_tab_id(third)[0], winner.browser_tabs)
        for client in (a, b):
            self.assertIn(second, self._live_remote_tabs(client))
            self.assertNotIn(third, self._live_remote_tabs(client))
            self.assertEqual(client.of_type("closeBrowserTab", tab_id=second), [])

    def test_a_reconnecting_page_is_told_the_remote_tabs_as_they_are(self) -> None:
        self._with_headless_remote(self._check_replay)

    def _check_replay(self, base: str) -> None:
        """The ``ready`` snapshot and the closes around it arrive in one order.

        The snapshot's delivery is held after it copied a page that
        another client then closes: the reconnecting page must not end
        up with the closed page (snapshot after close).  And once the
        machine's last page is closed while a page is away, its stream
        gone, the page's ``ready`` still gets an (empty) remote snapshot
        that drops the tab it kept.
        """
        a, b = self.a, self.b
        tab_id = self._open_page(a, base + "/")
        self.wait_event(b, "openBrowserTab", timeout=60, tab_id=tab_id)
        c = self.open_client("c")
        pause = Pause(
            RemoteViews.deliver_to.__code__,
            lambda local: '"browserTabs"' in str(local.get("text", "")),
        )
        closing = threading.Event()
        with Pauses(pause, _route_seen(closing, "browserClose")):
            c.ready()
            self.assertTrue(pause.paused.wait(10), "the replay reached its delivery")
            b.send({"type": "browserClose", "tab_id": tab_id})
            self.assertTrue(closing.wait(30), "b's close reached its route")
            self.assertFalse(pause.expired)
            pause.release()
        self.wait_event(c, "closeBrowserTab", timeout=60, tab_id=tab_id)
        self.wait_event(c, "browserTabs", timeout=30, remote=True)
        self.wait_for(lambda: not self._views()._streams, timeout=30, what="idle stream closed")
        self.assertEqual(self._live_remote_tabs(c), set())
        # b drains its own connection: its close is awaited, not inferred from c's.
        self.wait_event(b, "closeBrowserTab", timeout=60, tab_id=tab_id)
        self.assertEqual(self._live_remote_tabs(b), set())

        # A page away while the last remote page closes and its stream
        # goes: its ready gets an empty remote snapshot.
        again = self._open_page(a, base + "/again")
        self.assertNotEqual(again, tab_id)
        self.wait_event(b, "openBrowserTab", timeout=60, tab_id=again)
        b.close()
        a.send({"type": "browserClose", "tab_id": again})
        self.wait_event(a, "closeBrowserTab", timeout=60, tab_id=again)
        self.wait_for(lambda: not self._views()._streams, timeout=30, what="idle stream closed")
        d = self.open_client("d")
        d.ready()
        snapshot = self.wait_event(d, "browserTabs", timeout=10, remote=True)
        self.assertEqual(snapshot["tabs"], [])

    def _check_browser(self, base: str) -> None:
        a, b = self.a, self.b
        a.send({"type": "browserOpen", "url": base + "/", "machine": "box"})
        focused = self.wait_event(a, "openBrowserTab", timeout=120, focus=True)
        tab_id = str(focused["tab_id"])
        self.assertEqual(split_tab_id(tab_id)[1], "box")
        self.assertEqual(focused["machine"], "box")
        # Every page shows the tab; only the one that asked switches to it.
        self.wait_event(b, "openBrowserTab", timeout=60, tab_id=tab_id, focus=False)
        self.assertEqual(b.of_type("openBrowserTab", focus=True), [])
        state = self.wait_event(b, "browserState", timeout=60, tab_id=tab_id, title="Remote Home")
        self.assertEqual(state["machine"], "box")
        # No local browser was launched.
        self.assertEqual(self.server._agent_server.browser_tabs.open_events(), [])

        # A page connecting now is told the tab, unfocused and stamped,
        # in the remote snapshot.
        c = self.open_client("c")
        c.ready()
        snapshot = self.wait_event(c, "browserTabs", remote=True)
        self.assertEqual([t["tab_id"] for t in snapshot["tabs"]], [tab_id])
        self.assertFalse(snapshot["tabs"][0]["focus"])
        self.assertEqual(snapshot["tabs"][0]["machine"], "box")
        # The local daemon's own snapshot lists no remote tab.
        local = self.wait_for(
            lambda: [e for e in c.of_type("browserTabs") if not e.get("remote")],
            what="the local daemon's own browserTabs",
        )
        self.assertEqual(local[0]["tabs"], [])

        # Frames go to the page showing the tab and nowhere else.
        self._show(b, tab_id)
        frame = self.wait_event(b, "browserFrame", timeout=60, tab_id=tab_id)
        self.assertEqual(frame["machine"], "box")
        self.assertEqual(a.of_type("browserFrame"), [])
        self.assertEqual(c.of_type("browserFrame"), [])
        # The scale of the viewer's screen reaches the machine with its
        # size: the page is streamed there at two pixels per CSS pixel.
        b.send({
            "type": "browserViewport", "tab_id": tab_id, "width": 400, "height": 300,
            "scale": 2, "visible": True,
        })
        self.wait_for(
            lambda: [
                f for f in b.of_type("browserFrame", tab_id=tab_id, width=400, height=300)
                if picture(f).size == (800, 600)
            ],
            timeout=60, what="a frame of 800x600 pixels of the 400x300 page",
        )
        # So does the machine's answer about a finger put down on the page.
        b.send({
            "type": "browserInput", "tab_id": tab_id,
            "event": {"kind": "touch", "id": "finger-1", "x": 10, "y": 10},
        })
        touched = self.wait_event(b, "browserTouch", timeout=60, tab_id=tab_id, id="finger-1")
        self.assertEqual((touched["machine"], touched["scrollsLeft"]), ("box", False))

        # Navigation is forwarded; the new title comes back to everyone.
        a.send({
            "type": "browserNavigate", "tab_id": tab_id, "action": "go", "url": base + "/second",
        })
        self.wait_event(a, "browserState", timeout=60, tab_id=tab_id, title="/second")
        self.wait_event(c, "browserState", timeout=60, tab_id=tab_id, title="/second")
        self.assertEqual(a.of_type("browserTouch") + c.of_type("browserTouch"), [])

        # A second viewer: hiding the tab on one keeps the frames flowing
        # to the other (the machine is told nothing until nobody looks),
        # and so does a viewer's page going away.
        self._show(c, tab_id)
        self.wait_event(c, "browserFrame", timeout=60, tab_id=tab_id)
        self._hide(b, tab_id)
        self._more_frames(c, tab_id)
        self._show(a, tab_id)
        self.wait_event(a, "browserFrame", timeout=60, tab_id=tab_id)
        self.assertEqual(len(self._viewers(tab_id)), 2)
        a.close()
        self.wait_for(
            lambda: len(self._viewers(tab_id)) == 1, what="the dropped page watches no more",
        )
        self._more_frames(c, tab_id)
        # Hiding on the only viewer is forwarded: the frames stop; a
        # page showing the tab again gets frames again.
        self._hide(c, tab_id)
        self.wait_for(lambda: not self._viewers(tab_id), what="nobody watching")
        time.sleep(0.5)
        seen = self._frames(tab_id, b, c)
        time.sleep(1.0)
        self.assertEqual(self._frames(tab_id, b, c), seen)
        before = len(b.of_type("browserFrame", tab_id=tab_id))
        self._show(b, tab_id)
        self.wait_for(
            lambda: len(b.of_type("browserFrame", tab_id=tab_id)) > before, timeout=60,
            what="frames again",
        )
        # The last viewer's page going away stops the cast too.
        d = self.open_client("d")
        self._show(d, tab_id)
        self.wait_event(d, "browserFrame", timeout=60, tab_id=tab_id)
        self._hide(b, tab_id)
        d.close()
        self.wait_for(lambda: not self._viewers(tab_id), what="nobody watching after the drop")
        time.sleep(0.5)
        seen = len(b.of_type("browserFrame", tab_id=tab_id))
        time.sleep(1.0)
        self.assertEqual(len(b.of_type("browserFrame", tab_id=tab_id)), seen)

        # A viewport means here what it means on the machine, whose
        # daemon reads it as this one reads a local page's: without
        # ``visible`` it shows the page, with a size that is no number
        # it hides it.
        b.send({"type": "browserViewport", "tab_id": tab_id, "width": 400, "height": 300})
        self.wait_for(
            lambda: len(b.of_type("browserFrame", tab_id=tab_id)) > seen, timeout=60,
            what="frames for a viewport without `visible`",
        )
        b.send({
            "type": "browserViewport", "tab_id": tab_id, "width": "wide", "height": 300,
            "visible": True,
        })
        self.wait_for(lambda: not self._viewers(tab_id), what="hidden by a size that is no number")

        # Closing from one page closes it on every page, and the idle stream goes.
        c.send({"type": "browserClose", "tab_id": tab_id})
        for client in (b, c):
            self.wait_event(client, "closeBrowserTab", timeout=60, tab_id=tab_id)
        self.wait_for(lambda: not self._views()._streams, timeout=30, what="idle stream closed")
        # A late command for the gone tab is swallowed, not run locally.
        b.send({"type": "browserClose", "tab_id": tab_id})
        time.sleep(0.3)
        self.assertEqual(self.server._agent_server.browser_tabs.open_events(), [])

        # Losing the machine closes its pages on every surface.
        c.send({"type": "browserOpen", "url": base + "/again", "machine": "box"})
        again = str(self.wait_event(c, "openBrowserTab", timeout=120, focus=True)["tab_id"])
        self.wait_event(b, "openBrowserTab", timeout=60, tab_id=again)
        self.remote.stop()
        for client in (b, c):
            self.wait_event(client, "closeBrowserTab", timeout=60, tab_id=again, machine="box")
        self.wait_for(lambda: not self._views()._streams, timeout=30, what="lost stream dropped")


def _own_page(daemon: RemoteDaemon, stack: contextlib.ExitStack) -> Peer:
    """Connect a page of the daemon's own machine, closed when *stack* ends."""
    page = Peer.local(daemon.home / LOCAL_ENDPOINT_FILE)
    stack.callback(page.close)
    return page


def _registered_on(page: Peer) -> str:
    """Ask the daemon of *page* until it names a machine registered on it; return that name."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        page.send({"type": "getMachines"})
        time.sleep(0.2)
        for answer in page.of_kind("machines"):
            for row in answer["machines"]:
                if not row["local"]:
                    return str(row["name"])
    raise AssertionError(f"no machine was registered: {page.of_kind('machines')}")


def _opened_on(page: Peer, machine: str, url: str) -> str:
    """Open *url* in the browser of *machine* from *page*; return the page's id of the tab."""
    page.send({"type": "browserOpen", "url": url, "machine": machine})
    return str(page.wait("openBrowserTab", timeout=120, focus=True, machine=machine)["tab_id"])


def _relayed_tabs(page: Peer) -> set[str]:
    """Return the id of every tab of another machine that *page* was told anything of."""
    return {str(f["tab_id"]) for f in list(page.frames) if f.get("machine") and f.get("tab_id")}


@pytest.mark.skipif(not _PLAYWRIGHT_CACHE.is_dir(), reason="Playwright browsers are not installed")
def test_two_machines_that_show_each_other_s_pages_show_each_page_once(tmp_path: Path) -> None:
    """Each of two machines with a stream to the other shows the other's page, and shows it once.

    ``left`` adds ``right``, which registers ``left`` in turn, and a page of each opens a
    page in the browser of the other: each daemon then has a stream to the other and tells
    its own surfaces what the other's browser shows.  What a daemon tells its surfaces of
    another machine is no page of its own browser.  A stream that took it for one showed it
    back where it came from (``browser__1@left@right``), where the other stream did the
    same: a tab more on every surface of both machines with every trip, without end.
    """
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    env = {"KISS_HEADLESS": "1", "KISS_BROWSER_HOME": base + "/"}
    with contextlib.ExitStack() as stack:
        stack.callback(httpd.server_close)
        stack.callback(httpd.shutdown)
        left = start_remote_daemon(tmp_path / "left", password="pw-mutual", env=env)
        stack.callback(left.stop)
        right = start_remote_daemon(tmp_path / "right", password="pw-mutual", env=env)
        stack.callback(right.stop)
        left_page, right_page = _own_page(left, stack), _own_page(right, stack)
        left_page.send({
            "type": "machineAction", "action": "add", "name": "right",
            "address": right.url, "machinePassword": "pw-mutual",
        })
        assert left_page.wait("machines", action="add")["error"] == ""
        left_name = _registered_on(right_page)

        of_right = _opened_on(left_page, "right", base + "/of-right")
        of_left = _opened_on(right_page, left_name, base + "/of-left")
        assert (of_right, of_left) == ("browser__1@right", f"browser__1@{left_name}")
        # Both streams are open.  A page that moves on is told to the surfaces of the
        # other machine once more, after everything the two opens were told there.
        go = {"type": "browserNavigate", "action": "go", "url": base + "/next"}
        for page, tab_id in ((left_page, of_right), (right_page, of_left)):
            page.send({**go, "tab_id": tab_id})
            page.wait("browserState", timeout=60, tab_id=tab_id, title="/next")
        assert _relayed_tabs(left_page) == {of_right}
        assert _relayed_tabs(right_page) == {of_left}
