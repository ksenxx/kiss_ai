# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Regression tests: tests must never pollute the production ntfy topic.

The web server advertises its Cloudflare quick-tunnel URL by POSTing to
a machine-stable ntfy.sh topic.  Historically ``_get_machine_topic()``
derived that topic from hostname+MAC only, so a test running with an
isolated temporary ``KISS_HOME`` resolved to the *same* topic as the
production daemon, and ``_post_url_if_changed()`` had no per-server
endpoint injection — any test driving the tunnel-restart path made a
real HTTP POST to the real https://ntfy.sh on the production topic,
polluting it with fixture URLs.

These tests pin both fixes:

* topic isolation — a non-default ``KISS_HOME`` salts the identity
  hash, so isolated processes can never compute the production topic,
  while the default-home derivation (and the stored ``ntfy_topic``
  file precedence) stays byte-identical for existing installs;
* endpoint injection — ``RemoteAccessServer(ntfy_base_url=...)`` routes
  the post to a local emulator end-to-end through the real
  tunnel-restart path with a fake ``cloudflared``.
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import socket
import subprocess
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, mock

from kiss.core.user_config import save_config
from kiss.server.web_server import RemoteAccessServer, _get_machine_topic
from kiss.tests.conftest import posix_only, stops_after_stale_readiness
from kiss.tests.server._ntfy_emulator import NtfyServerContext, unroutable_base_url
from kiss.tests.server.conftest import find_free_port, sign_in
from kiss.tests.server.parallel_agent_harness import restore_env


def _production_default_home_topic() -> str:
    """Compute the topic a default-home production daemon derives.

    Mirrors the documented derivation formula for the default
    ``~/.kiss`` home: SHA-256 of ``{hostname}:{MAC}``, truncated.
    """
    identity = f"{platform.node()}:{uuid.getnode()}"
    return "kiss-" + hashlib.sha256(identity.encode()).hexdigest()[:32]


class TestTopicIsolationPerKissHome(unittest.TestCase):
    """Non-default KISS_HOMEs must never yield the production topic."""

    def setUp(self) -> None:
        self._old_kiss_home = os.environ.get("KISS_HOME")
        self._tmp_homes: list[str] = []

    def tearDown(self) -> None:
        if self._old_kiss_home is None:
            os.environ.pop("KISS_HOME", None)
        else:
            os.environ["KISS_HOME"] = self._old_kiss_home
        for d in self._tmp_homes:
            shutil.rmtree(d, ignore_errors=True)

    def _topic_under_temp_home(self) -> str:
        home = tempfile.mkdtemp(prefix="kiss-ntfy-home-")
        self._tmp_homes.append(home)
        os.environ["KISS_HOME"] = home
        return _get_machine_topic()

    def test_isolated_homes_never_compute_production_topic(self) -> None:
        """Two temp KISS_HOMEs differ from the default-home topic and
        from each other."""
        production_topic = _production_default_home_topic()
        topic_a = self._topic_under_temp_home()
        topic_b = self._topic_under_temp_home()
        self.assertNotEqual(topic_a, production_topic)
        self.assertNotEqual(topic_b, production_topic)
        self.assertNotEqual(topic_a, topic_b)

    def test_stored_topic_file_wins(self) -> None:
        """A pre-existing ``KISS_HOME/ntfy_topic`` file overrides the
        derivation, so persisted topics survive the salting change."""
        home = tempfile.mkdtemp(prefix="kiss-ntfy-home-")
        self._tmp_homes.append(home)
        (Path(home) / "ntfy_topic").write_text(
            "kiss-stored-topic-abc123\n", encoding="utf-8",
        )
        os.environ["KISS_HOME"] = home
        self.assertEqual(_get_machine_topic(), "kiss-stored-topic-abc123")

    def test_default_home_derivation_formula_unchanged(self) -> None:
        """With KISS_HOME unset and a faked ``$HOME``, the default-home
        branch still derives the exact historical hostname+MAC hash, so
        every existing production install keeps its topic."""
        fake_home = tempfile.mkdtemp(prefix="kiss-ntfy-fakehome-")
        self._tmp_homes.append(fake_home)
        (Path(fake_home) / ".kiss").mkdir()
        os.environ.pop("KISS_HOME", None)
        # ``Path.home()`` reads ``USERPROFILE`` on Windows and ``HOME``
        # elsewhere; faking only one would read the real ``~/.kiss``.
        with mock.patch.dict(os.environ, {"HOME": fake_home, "USERPROFILE": fake_home}):
            topic = _get_machine_topic()
        self.assertEqual(topic, _production_default_home_topic())


class TestTunnelRestartPostsToInjectedEndpoint(IsolatedAsyncioTestCase):
    """End-to-end leak reproduction through the real restart path.

    A server with an isolated KISS_HOME, tunneling enabled, a fake
    ``cloudflared`` on PATH, and a local ntfy emulator injected must
    deliver its URL post to the emulator — on a topic different from
    the production machine topic.  Before the fix this test failed at
    construction (no ``ntfy_base_url`` parameter existed): the post
    went to the real https://ntfy.sh on the production topic.
    """

    async def asyncSetUp(self) -> None:
        # Each cleanup is registered as its resource is acquired, so a
        # setup that fails half-way releases what it had; the server's
        # own stop (watchdog, then tunnel, reaped) runs first.
        self._kiss_home = tempfile.mkdtemp(prefix="kiss-ntfy-e2e-home-")
        self.addCleanup(shutil.rmtree, self._kiss_home, ignore_errors=True)
        self.addCleanup(restore_env, "KISS_HOME", os.environ.get("KISS_HOME"))
        os.environ["KISS_HOME"] = self._kiss_home
        save_config({"remote_password": "test-pw"})
        sign_in(self._kiss_home)
        self.ntfy = NtfyServerContext()
        self.addCleanup(self.ntfy.stop)
        self._tmpdir = tempfile.mkdtemp(prefix="kiss-ntfy-e2e-bin-")
        self.addCleanup(shutil.rmtree, self._tmpdir, ignore_errors=True)
        self._old_path = os.environ.get("PATH", "")
        self.addCleanup(restore_env, "PATH", self._old_path)
        self.server = RemoteAccessServer(
            host="127.0.0.1",
            port=find_free_port(),
            use_tunnel=False,
            ntfy_base_url=self.ntfy.base_url,
        )
        await self.server.start_async()
        self.addAsyncCleanup(self.server.stop_async)

    async def _restart_dead_tunnel(self) -> None:
        """Run the watchdog's tunnel check on a dead tunnel, a script ``cloudflared`` on PATH."""
        cf = os.path.join(self._tmpdir, "cloudflared")
        with open(cf, "w") as f:
            f.write(
                "#!/bin/bash\n"
                'echo "INF https://isolation-e2e.trycloudflare.com" >&2\n'
                # exec: SIGTERM to the tunnel pid must end the whole
                # fake, not orphan a ``sleep`` child in its session.
                "exec sleep 60\n"
            )
        os.chmod(cf, 0o755)
        os.environ["PATH"] = self._tmpdir + ":" + self._old_path

        dead: subprocess.Popen[str] = subprocess.Popen(["true"], text=True)
        # Reaped even when the wait below times out (a no-op once it has exited).
        self.addCleanup(dead.wait, 30)
        self.addCleanup(dead.kill)
        dead.wait(timeout=30)
        self.server._tunnel_proc = dead
        self.server.use_tunnel = True

        await self.server._check_and_restart_tunnel()

        self.assertEqual(
            self.server._active_url,
            "https://isolation-e2e.trycloudflare.com",
        )

    @posix_only("the fake cloudflared is a #! shell script")
    async def test_post_lands_on_emulator_not_production_topic(self) -> None:
        """The restart-path post reaches the injected emulator on the
        isolated (non-production) topic."""
        await self._restart_dead_tunnel()
        self.assertEqual(len(self.ntfy.posts), 1)
        topic, body, _headers = self.ntfy.posts[0]
        self.assertEqual(
            body,
            "https://isolation-e2e.trycloudflare.com"
            f" ({platform.node().strip()})",
        )
        self.assertEqual(topic, _get_machine_topic())
        self.assertNotEqual(topic, _production_default_home_topic())

    @posix_only("the fake cloudflared is a #! shell script")
    async def test_post_ntfy_did_not_take_is_made_by_a_later_check(self) -> None:
        """ntfy unreachable while the tunnel URL is published: the post is
        not recorded as made, and a later watchdog check delivers it, once."""
        self.server._ntfy_base_url = unroutable_base_url()
        await self._restart_dead_tunnel()
        self.assertEqual(self.ntfy.posts, [])
        self.server._ntfy_base_url = self.ntfy.base_url
        await self.server._check_and_restart_tunnel()
        await self.server._check_and_restart_tunnel()
        self.assertEqual(len(self.ntfy.posts), 1)
        self.assertIn("https://isolation-e2e.trycloudflare.com", self.ntfy.posts[0][1])


class TestEmulatorEndpoints(unittest.TestCase):
    """The emulator's own endpoints never race other tests or hang a teardown."""

    def test_unroutable_port_refuses_and_stays_reserved(self) -> None:
        """Connects are refused and no other socket can take the port meanwhile
        (a bound-then-closed port could be bound by any test)."""
        port = int(unroutable_base_url().rsplit(":", 1)[1])
        with self.assertRaises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", port), timeout=5).close()
        with socket.socket() as rival, self.assertRaises(OSError):
            rival.bind(("127.0.0.1", port))

    def test_stop_returns_when_the_announced_connection_is_gone(self) -> None:
        """``stop`` ends the serving loop without waiting for a new client."""
        ntfy = NtfyServerContext()
        port = ntfy.server.server_address[1]
        self.assertTrue(stops_after_stale_readiness(port, ntfy.stop))


if __name__ == "__main__":
    unittest.main()
