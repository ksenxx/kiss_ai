# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Cross-process race: legacy-RC key migration vs. concurrent key deletion.

``_migrate_legacy_rc_keys()`` used to make its migrate-or-not decision
(read the canonical store, scan/source the shell RCs) under only the
process-local ``_config_lock``; the cross-process sidecar flock was
acquired only later, around the store edit that is now
``_edit_api_keys_env_file_locked()``, when the stale snapshot was
already committed to.  A second process sharing the
same ``$KISS_HOME`` could therefore complete a full ``save_api_key(key,
"")`` deletion — canonical store scrubbed under the sidecar flock, RC
assignment removed under the RC flock — inside that window, after which
the migrating process wrote its stale RC observation back into the
canonical store, resurrecting the key the user just deleted.

Reproduction (all real, no mocks): two subprocesses share an isolated
``HOME``/``KISS_HOME``.  The ``.bashrc`` assembles the key indirectly
(``export GEMINI_API_KEY="${V}-value"``) so the textual scan must skip
it (``_shell_words``) and the migration falls into the
RC-*sourcing* path, whose duration is the real race window.  B starts
first and announces it is waiting; then A starts, and its RC touches a
sentinel (A has committed to its snapshot).  B waits for the sentinel
and runs the complete public deletion; an audit hook on ``fcntl.flock``
marks its first probe of the store's lock ("attempted") and a second
probe ("contended": the store lock is polled without blocking, so a
second probe means the first found it held).  A's RC waits, bounded
well inside the migration's sourcing timeout, for the attempt and then
for either the contention or B's "deleted" marker, and records the
overlap only when it saw them while still being sourced: a test whose
deletion began only after the migration does not pass.  Before the fix
the deletion finished inside the window and A then wrote
``GEMINI_API_KEY=legacy-value`` back into the store B had just
scrubbed; with the fix B's deletion contends for A's lock and waits for
the migration.  A second key the RC exports, never deleted, must be
migrated: it proves A really sourced the RC.  The store is read as the
product reads it (``key_store.read``: the keys are sealed in
``api_keys.env.kpq``).

The fix holds the canonical store's sidecar flock across the whole
read-scan-source-write migration transaction, and across
``save_api_key``'s whole store-edit-plus-RC-scrub critical section, so
the two operations serialize in either order: migration first — the
deletion then removes the migrated key; deletion first — the migration
finds nothing to import.  Either way the key stays deleted.

Branch coverage: the fix adds no new branches — it widens the span of
existing lock acquisitions so that the store edit,
``_edit_api_keys_env_file_locked``, runs only inside a caller-held
``_config_lock`` + store-flock section (the former standalone wrapper
that took those locks itself had no callers and was removed).  That
locked helper is covered here (via ``load_api_keys``/``save_api_key``)
and by the pre-existing ``test_user_config.py`` suites, which drive
every store-edit branch through it.
"""

from __future__ import annotations

import contextlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import TestCase

from kiss.core import key_store
from kiss.tests.conftest import posix_only, source_pinned_env

# The race window is a bash ``~/.bashrc`` sourced through ``/bin/bash``
# with ``touch``/``sleep`` inside it: a POSIX-shell mechanism.  Windows
# has no shell RC to migrate from (and ``Path.home()`` ignores ``HOME``).
pytestmark = posix_only("legacy shell-RC key migration sources ~/.bashrc via bash")

_MIGRATOR = r"""
from kiss.core.user_config import load_api_keys
load_api_keys()
"""

_DELETER = r"""
import fcntl, os, pathlib, sys, time
from kiss.core.user_config import api_keys_env_path, save_api_key
ready, sentinel, attempted, contended, deleted = sys.argv[1:6]
store = api_keys_env_path()
sidecar = store.with_name("." + store.name + ".kiss.lock")
probes = []

def mark_store_lock_probes(event, args):
    if event != "fcntl.flock" or not args[1] & fcntl.LOCK_EX:
        return
    try:
        if not os.path.samestat(os.fstat(args[0]), os.stat(sidecar)):
            return
    except OSError:
        return
    probes.append(args[1])
    pathlib.Path(attempted if len(probes) == 1 else contended).touch()

sys.addaudithook(mark_store_lock_probes)
pathlib.Path(ready).touch()
deadline = time.monotonic() + 30
while not os.path.exists(sentinel):
    if time.monotonic() > deadline:
        sys.exit(2)
    time.sleep(0.005)
save_api_key("GEMINI_API_KEY", "")
pathlib.Path(deleted).touch()
"""

# How many 50 ms polls A's RC makes for B's lock attempt, and then for its
# contention or completed deletion: 4 s at most, inside the 5 s after which
# the migration gives up sourcing an RC (``_MIGRATION_TIMEOUT_S``).
_RC_ATTEMPT_POLLS = 60
_RC_OUTCOME_POLLS = 20


def _reap(proc: subprocess.Popen[str]) -> None:
    """Kill *proc* if it still runs, reap it (bounded) and close its pipes."""
    if proc.poll() is None:
        proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)
    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            pipe.close()


class TestMigrationCannotResurrectDeletedKey(TestCase):
    """A completed cross-process deletion must survive a racing migration."""

    def setUp(self) -> None:
        # A blank in the path: every path the RC names must be quoted.
        self.tmpdir = Path(tempfile.mkdtemp(prefix="migration race "))
        self.addCleanup(shutil.rmtree, self.tmpdir, ignore_errors=True)

    def _start(self, program: str, env: dict[str, str], *args: Path) -> subprocess.Popen[str]:
        """Start ``python -c program args``; it is killed and reaped before the tmpdir goes."""
        proc = subprocess.Popen(
            [sys.executable, "-c", program, *map(str, args)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.addCleanup(_reap, proc)
        return proc

    def _finish(self, proc: subprocess.Popen[str], name: str) -> None:
        """Wait for *proc* (bounded) and assert it succeeded."""
        out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, f"{name} failed:\n{out}\n{err}")

    def test_racing_delete_is_not_resurrected(self) -> None:
        home = self.tmpdir / "home"
        kiss_home = self.tmpdir / "kiss"
        home.mkdir()
        kiss_home.mkdir()
        ready = self.tmpdir / "deleter-ready"
        sentinel = self.tmpdir / "sourcing-started"
        attempted, contended = self.tmpdir / "lock-attempted", self.tmpdir / "lock-contended"
        deleted = self.tmpdir / "deleted"
        overlap = self.tmpdir / "overlap-seen"
        q = {
            name: shlex.quote(str(path))
            for name, path in [
                ("sentinel", sentinel),
                ("attempted", attempted),
                ("contended", contended),
                ("deleted", deleted),
                ("overlap", overlap),
            ]
        }
        # Indirect assembly forces the sourcing path (textual scan skips
        # expansion-dependent values); the sentinel and the waits hold
        # process A inside its snapshot window while B deletes.
        (home / ".bashrc").write_text(
            f"touch {q['sentinel']}\n"
            f"i=0; while [ ! -e {q['attempted']} ] && [ $i -lt {_RC_ATTEMPT_POLLS} ];"
            " do sleep 0.05; i=$((i+1)); done\n"
            f"i=0; while [ ! -e {q['contended']} ] && [ ! -e {q['deleted']} ]"
            f" && [ $i -lt {_RC_OUTCOME_POLLS} ]; do sleep 0.05; i=$((i+1)); done\n"
            f"if [ -e {q['attempted']} ]"
            f" && {{ [ -e {q['contended']} ] || [ -e {q['deleted']} ]; }};"
            f" then touch {q['overlap']}; fi\n"
            "V=legacy\n"
            'export GEMINI_API_KEY="${V}-value"\n'
            'export OPENAI_API_KEY="${V}-control"\n',
            encoding="utf-8",
        )
        env = source_pinned_env(HOME=str(home), KISS_HOME=str(kiss_home), SHELL="/bin/bash")
        env.pop("GEMINI_API_KEY", None)
        env.pop("OPENAI_API_KEY", None)

        deleter = self._start(_DELETER, env, ready, sentinel, attempted, contended, deleted)
        deadline = time.monotonic() + 30
        while not ready.exists():
            self.assertIsNone(deleter.poll(), "the deleter exited before it was ready")
            self.assertLess(time.monotonic(), deadline, "the deleter never got ready")
            time.sleep(0.01)
        migrator = self._start(_MIGRATOR, env)
        self._finish(migrator, "migrator")
        self._finish(deleter, "deleter")

        self.assertTrue(
            overlap.exists(), "the deletion never reached the store lock while A sourced its RC"
        )
        store_text = key_store.read(kiss_home)
        self.assertIn("OPENAI_API_KEY", store_text, "the migrator never sourced the RC")
        self.assertNotIn(
            "GEMINI_API_KEY",
            store_text,
            f"deleted key was resurrected into the canonical store: {store_text!r}",
        )
        rc_text = (home / ".bashrc").read_text(encoding="utf-8")
        self.assertNotIn("export GEMINI_API_KEY", rc_text)
