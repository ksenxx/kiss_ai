# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The promptlet daemon fixture keeps its home while a thread of its daemon runs.

A private start cancelled at its deadline leaves the TLS ``to_thread``
worker running, and the worker resolves the brand home when it gets
there.  Held at its entry while the fixture tore down, it used to find
the environment restored and wrote the certificate files into the home
the fixture had given back.
"""

from __future__ import annotations

import os
import threading
import unittest

from kiss.core import tls_certs
from kiss.server.web_server import _create_ssl_context
from kiss.tests.persistence_helpers import drain_leftover_workers
from kiss.tests.server.pause import Pause, any_call
from kiss.tests.server.promptlet_harness import TricksEndpoint, TricksHome


class _HeldStart(TricksEndpoint):
    """A served home whose start and thread join give up while the TLS worker is held."""

    __test__ = False  # run by TestCancelledStart, with the worker held
    # The start's worker is a thread its submission already started: two seconds
    # are ample for it to reach the function it is held in.
    start_timeout = 2
    join_timeout = 0.2

    def runTest(self) -> None:  # noqa: N802 — unittest.TestCase API
        """Fail: the start is to time out in ``setUp``."""
        raise AssertionError("the daemon started although its TLS worker was held")


class TestCancelledStart(TricksHome):
    """The outer home stands for the one a fixture gives the environment back to."""

    def test_home_and_environment_stay_until_the_tls_worker_ends(self) -> None:
        served = _HeldStart()
        result = unittest.TestResult()
        with Pause(_create_ssl_context.__code__, any_call) as held:
            served.run(result)
            self.addCleanup(drain_leftover_workers, 30.0)
            self.assertTrue(held.paused.is_set(), "the start ended before its TLS worker ran")
            [(_, start_error)] = result.errors
            self.assertIn("TimeoutError", start_error)
            [(_, teardown_failure)] = result.failures
            self.assertIn("one of its workers is still running", teardown_failure)
            self.assertEqual(os.environ["KISS_HOME"], str(served.kiss_dir))
            self.assertFalse(served.loop.is_closed())
        for worker in threading.enumerate():
            if worker.name.startswith("tricks-daemon"):
                worker.join(30)  # released, the TLS worker ends
                self.assertFalse(worker.is_alive(), "the released TLS worker never ended")
        self.assertFalse(held.expired)
        self.assertTrue((served.kiss_dir / "tls" / tls_certs.CA_CERT_FILE).is_file())
        self.assertFalse((self.kiss_dir / "tls").exists())
        drain_leftover_workers(30.0)
        self.assertTrue(served.loop.is_closed(), "the fixture left its loop open")
        self.assertEqual(os.environ["KISS_HOME"], str(self.kiss_dir))
        self.assertFalse(served.home.exists())
