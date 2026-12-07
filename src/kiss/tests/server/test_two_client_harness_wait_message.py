# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E: a ``wait_event`` of the two-client harness that times out says what the client got.

A suite that waits for one event of a real daemon (a browser tab's
state with a page's title, say) and never gets it used to fail with
``last=[]`` and nothing else, though the client held the answer: the
same event saying something else, or an error in its place.  The
message now counts the events the client received by type and shows the
last few of the awaited type and the last few errors, long values cut.

The events here are a real daemon's refusals of a terminal on a machine
nobody registered: they need no shell and no browser.
"""

from __future__ import annotations

from kiss.tests.server.two_client_harness import Client, TwoClientHarness

_MACHINE = "m" * 300
"""A machine nobody registered, with a name longer than the message shows of a value."""


class WaitEventMessageTest(TwoClientHarness):
    """What a timed-out :meth:`TwoClientHarness.wait_event` reports."""

    def _refuse(self, client: Client, tab_id: str) -> None:
        """Have the daemon refuse *client* the terminal *tab_id* (a ``terminalError``)."""
        client.send({
            "type": "terminalOpen", "tab_id": tab_id, "cols": 80, "rows": 24,
            "workDir": "", "machine": _MACHINE,
        })
        refusal = self.wait_event(client, "terminalError", tab_id=tab_id)
        self.assertEqual(refusal["text"], f"{_MACHINE} is not a registered machine")

    def _timeout(self, client: Client, event_type: str, **fields: str) -> tuple[str, str, str]:
        """The message of a wait for an event that does not come, in its three parts.

        The wait's own part ends with what its last look found: nothing
        (``[]``), or ``None`` when a busy host let the 0.2 s pass before
        the first look.  Either is right, so it is checked here and left out.
        """
        with self.assertRaises(AssertionError) as caught:
            self.wait_event(client, event_type, timeout=0.2, **fields)
        waited, _, got = str(caught.exception).partition(f"; {client.name} received ")
        waited, _, last = waited.partition("; last=")
        self.assertIn(last, ("[]", "None"))
        counts, _, rest = got.partition(f"; its last {event_type} events: ")
        same, _, errors = rest.partition("; its last errors: ")
        return waited, counts + " | " + same, errors

    def test_a_wait_that_times_out_says_what_the_client_got(self) -> None:
        a = self.open_client("a")
        b = self.open_client("b")
        for i in range(6):
            self._refuse(a, f"term-{i}")

        # The awaited event came, for other tabs: the last five are shown,
        # the long text cut, and they are not listed again as errors.
        waited, got, errors = self._timeout(a, "terminalError", tab_id="term-9")
        self.assertEqual(waited, "timed out waiting for a: terminalError {'tab_id': 'term-9'}")
        counts, _, same = got.partition(" | ")
        self.assertEqual(counts, "{'terminalError': 6}")
        for i in range(6):
            self.assertEqual(f"'tab_id': 'term-{i}'" in same, i >= 1, same)
        self.assertIn("'text': '" + "m" * 200 + "...'", same)
        self.assertNotIn("m" * 201, same)
        self.assertEqual(errors, "[]")

        # Another event never came: the last three errors say why.
        waited, got, errors = self._timeout(a, "terminalOpened")
        self.assertEqual(waited, "timed out waiting for a: terminalOpened ")
        self.assertEqual(got, "{'terminalError': 6} | []")
        for i in range(6):
            self.assertEqual(f"'tab_id': 'term-{i}'" in errors, i >= 3, errors)

        # A client that got nothing says so.
        waited, got, errors = self._timeout(b, "terminalError")
        self.assertEqual(waited, "timed out waiting for b: terminalError ")
        self.assertEqual((got, errors), ("{} | []", "[]"))
