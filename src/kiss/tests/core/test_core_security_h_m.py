# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Security fixes: RC-file permissions and shell-quoting (H3).

Core-only tests (depending only on ``kiss.core``) moved here from
``kiss.tests.server.test_server_security_h_m``; the non-core tests remain there.
"""

from __future__ import annotations

import os
import random
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kiss.core import config as config_module
from kiss.core import user_config as vc
from kiss.core.user_config import API_KEY_ENV_VARS


@unittest.skipIf(sys.platform == "win32", "POSIX-only: file modes, sources the RC with bash")
class TestH3RcFilePermissionsAndQuoting(unittest.TestCase):
    """``save_api_key`` writes 0600 files and shell-quotes the value.

    The key itself lives in the canonical ``$KISS_HOME/api_keys.env``;
    the RC only gains a hook that sources it, so sourcing the RC must
    still round-trip every value exactly.  The home is a real temp dir,
    so the real RC selection and config refresh run.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)
        self._home_patch = mock.patch.dict(
            os.environ,
            {
                "HOME": str(self.home),
                "KISS_HOME": str(self.home / ".kiss"),
                "SHELL": "/bin/bash",
            },
        )
        self._home_patch.start()
        self._saved_keys = {k: getattr(config_module.DEFAULT_CONFIG, k) for k in API_KEY_ENV_VARS}

    def tearDown(self) -> None:
        for key, value in self._saved_keys.items():
            setattr(config_module.DEFAULT_CONFIG, key, value)
        self._home_patch.stop()
        self._tmp.cleanup()

    def _sourced(self, key_name: str) -> str:
        """Return ``$key_name`` as a fresh bash sees it after sourcing ``~/.bashrc``.

        The variable (and ``BASH_ENV``) is removed from the child's
        environment, so the value can only come from the saved files.
        """
        env = {k: v for k, v in os.environ.items() if k not in (key_name, "BASH_ENV")}
        proc = subprocess.run(
            ["bash", "-c", f'source "$1" && printf "%s" "${key_name}"', "bash",
             str(self.home / ".bashrc")],
            capture_output=True, text=True, timeout=10, env=env,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        return proc.stdout

    def test_store_and_rc_are_mode_0600_after_write(self) -> None:
        """Key store and hooked RC must be created 0600, not 0644."""
        vc.save_api_key("OPENAI_API_KEY", "sk-secret-12345")
        store = self.home / ".kiss" / "api_keys.env"
        self.assertTrue(store.exists())
        self.assertEqual(stat.S_IMODE(store.stat().st_mode), 0o600)
        rc = self.home / ".bashrc"
        self.assertTrue(rc.exists())
        mode = stat.S_IMODE(rc.stat().st_mode)
        self.assertEqual(mode, 0o600,
                         f"RC file mode should be 0600, got {oct(mode)}")

    def test_rc_file_mode_preserved_when_overwriting_existing_key(self) -> None:
        """A pre-existing entry update keeps file mode at 0600 (or stricter)."""
        vc.save_api_key("OPENAI_API_KEY", "old-key")
        vc.save_api_key("OPENAI_API_KEY", "new-key")
        rc = self.home / ".bashrc"
        mode = stat.S_IMODE(rc.stat().st_mode)
        self.assertFalse(mode & 0o077,
                         f"RC mode {oct(mode)} leaks group/other read bits")
        self.assertEqual(self._sourced("OPENAI_API_KEY"), "new-key")

    def test_value_with_double_quote_is_quoted_safely(self) -> None:
        """A key value containing `"` must not break out of its quotes."""
        marker = self.home / "h3-pwned"
        evil = f'a"b$IFS$(echo pwned > {shlex.quote(str(marker))})c'
        vc.save_api_key("OPENAI_API_KEY", evil)
        rc_text = (self.home / ".bashrc").read_text()
        self.assertEqual(self._sourced("OPENAI_API_KEY"), evil,
                         f"Value did not round-trip; rc was:\n{rc_text}")
        self.assertFalse(marker.exists(), "Command substitution executed during source!")

    def test_value_with_backslash_round_trips(self) -> None:
        """A key value with backslashes must round-trip exactly."""
        evil = "a\\b\\$\\\"c"
        vc.save_api_key("ANTHROPIC_API_KEY", evil)
        self.assertEqual(self._sourced("ANTHROPIC_API_KEY"), evil)

    def test_fuzz_random_shell_metachars(self) -> None:
        """50 random values containing shell metachars must round-trip."""
        rng = random.Random(0xC0FFEE)
        alphabet = list("\"'`$\\;|&<>(){}*?[]!#%^~ \tabc1")
        for _ in range(50):
            value = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40)))
            vc.save_api_key("OPENAI_API_KEY", value)
            got = self._sourced("OPENAI_API_KEY")
            self.assertEqual(got, value, f"round-trip failed for {value!r} → {got!r}")
