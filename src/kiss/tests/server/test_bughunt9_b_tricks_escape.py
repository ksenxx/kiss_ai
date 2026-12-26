# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E test: TRICKS_JSON must be ``</``-escaped in the remote HTML page.

A trick body (user-editable via INJECTIONS.md) containing the literal
string ``</script>`` must not appear raw inside the inline ``<script>``
block that assigns ``window.__TRICKS__`` — a raw ``</script>`` would
terminate the script element early, leaving ``window.__TRICKS__``
undefined and rendering the rest of the JSON as page text.  The
adjacent ``TIPS_JSON`` substitution already applies the
``.replace("</", "<\\/")`` escaping; this test pins the same protection
for ``TRICKS_JSON``.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from kiss.core.user_config import save_config
from kiss.server.web_server import RemoteAccessServer
from kiss.tests.server.conftest import https_get
from kiss.tests.server.parallel_agent_harness import restore_env

_TRICK_WITH_SCRIPT = 'Add </script><b>pwned</b> to the page. Then fix it.'

_FAKE_INJECTIONS = "## Trick\n\n" + _TRICK_WITH_SCRIPT + "\n"


class TestTricksJsonEscaped(IsolatedAsyncioTestCase):
    """Serve ``/`` with a ``</script>`` trick and inspect the inline JSON."""

    async def asyncSetUp(self) -> None:
        # The session-shared config.json is restored by the autouse
        # ``_isolated_shared_config`` fixture.
        save_config({"remote_password": ""})

        tmp = tempfile.mkdtemp(prefix="kiss_tricks_test_")
        self.addCleanup(shutil.rmtree, tmp, True)
        kiss_dir = Path(tmp) / ".kiss"
        kiss_dir.mkdir()
        fake_path = kiss_dir / "fake_INJECTIONS.md"
        fake_path.write_text(_FAKE_INJECTIONS)
        (kiss_dir / "MY_INJECTION.md").write_text("")
        work_dir = Path(tmp) / "work"
        work_dir.mkdir()
        for name, value in (
            ("KISS_HOME", str(kiss_dir)),
            ("KISS_INJECTIONS_PATH", str(fake_path)),
        ):
            self.addCleanup(restore_env, name, os.environ.get(name))
            os.environ[name] = value

        self.server = RemoteAccessServer(
            host="127.0.0.1", port=0, work_dir=str(work_dir),
        )
        self.addAsyncCleanup(self.server.stop_async)
        await self.server.start_async()

    async def test_tricks_json_has_no_raw_script_close(self) -> None:
        """The __TRICKS__ JSON blob must contain no raw ``</`` sequence."""
        status, body = await https_get(self.server.port, "/")
        self.assertEqual(status, 200)
        marker = "window.__TRICKS__ = "
        self.assertIn(marker, body)
        line = next(ln for ln in body.splitlines() if marker in ln)
        blob = line.split(marker, 1)[1]
        end = blob.rindex(";</script>")
        payload = blob[:end]
        self.assertNotIn("</", payload)
        tricks = json.loads(payload.replace("<\\/", "</"))
        self.assertIn(_TRICK_WITH_SCRIPT, tricks)
