# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The Muse-auth daemon exits once the ``KISS_HOME`` it serves is deleted.

Bug report: tasks that ran tests or servers with ``KISS_HOME`` pointing
inside their worktree (``<worktree>/tmp/khome``) left a detached
``muse_auth.daemon`` behind.  Every 300 s its serve loop swept the vault
scratch files, and ``Vault._vault_dir`` re-created
``<KISS_HOME>/muse_auth/vault`` — inside the worktree directory that had
already been removed, resurrecting it as an unregistered husk under
``.kiss-worktrees/``.

The daemon now checks its state directory on every pass of the accept
loop (0.5 s) and stops when it is gone.  This test spawns the real daemon
through ``ensure_daemon``, deletes the whole ``KISS_HOME`` and verifies
the daemon process exits and nothing re-creates the directory.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from kiss.agents.third_party_agents.muse_auth._common import muse_auth_dir, socket_path
from kiss.agents.third_party_agents.muse_auth.client import ensure_daemon, revoke
from kiss.agents.third_party_agents.muse_auth.vault import CredentialVault
from kiss.tests.agents.third_party_agents.muse_test_utils import (
    _daemon_pid,
    _running_since,
    wait_until,
)

MUSE_POLICY = {"defaults": {"read": "allow", "write": "ask"}}


def _listener() -> tuple[int, str | None] | None:
    """Return the listening daemon's pid and start time, or None when nobody listens.

    The start time tells the daemon from a later process the kernel gives its pid.
    """
    pid = _daemon_pid()
    return None if pid is None else (pid, _running_since(pid))


def _exited(daemon: tuple[int, str | None]) -> bool:
    """Return whether the process *daemon* names (pid, start time) has exited."""
    pid, started = daemon
    return _running_since(pid) != started


def test_daemon_exits_when_its_home_is_deleted(muse_env: Path) -> None:
    ensure_daemon()
    daemon = _listener()
    assert daemon is not None, "no daemon is listening after ensure_daemon()"
    assert muse_auth_dir().is_dir()

    shutil.rmtree(muse_env)

    assert wait_until(lambda: _exited(daemon), timeout=10.0), (
        "the daemon kept running after its KISS_HOME was deleted"
    )
    assert not socket_path().exists(), "the daemon left its socket behind"
    # The daemon process is gone, so nothing can re-create the home.
    assert not muse_env.exists(), "something re-created the deleted KISS_HOME"


def test_vault_reads_and_sweeps_do_not_recreate_a_deleted_home(muse_env: Path) -> None:
    """Only a store creates the vault folder; reads, clears and sweeps leave a deleted home gone."""
    vault = CredentialVault()
    vault.store("svc", {"kind": "bearer", "token": "t"}, [])
    shutil.rmtree(muse_env)
    vault.sweep_stale_pending()
    assert vault.generation("svc") == ""
    assert not vault.has_credentials("svc")
    assert vault.enrolled_hosts("svc") == ()
    vault.clear("svc")
    assert not muse_env.exists(), "a vault read re-created the deleted KISS_HOME"
    vault.store("svc", {"kind": "bearer", "token": "t"}, [])
    assert vault.has_credentials("svc")
    assert (muse_auth_dir() / "vault").stat().st_mode & 0o777 == 0o700


def test_daemon_exits_when_a_successor_takes_its_socket_path(muse_env: Path) -> None:
    """A home removed and made again at once, a successor serving it, is the successor's.

    The daemon looked only for its state directory, there again before
    its next look: it ran on beside the successor, nobody able to reach it.
    """
    ensure_daemon()
    daemon = _listener()
    assert daemon is not None
    shutil.rmtree(muse_env)
    muse_auth_dir().mkdir(mode=0o700, parents=True)  # back before the daemon's next look
    socket_path().unlink(missing_ok=True)  # a socket under /tmp is not in the home
    ensure_daemon()  # spawns the successor
    successor = _listener()
    assert successor not in (None, daemon)
    assert wait_until(lambda: _exited(daemon), timeout=10.0), (
        "the daemon kept running after a successor took its socket path"
    )
    assert _listener() == successor, "the daemon took its successor's socket down"


def test_client_recovers_right_after_home_is_recreated(muse_env: Path) -> None:
    """Delete ``KISS_HOME``, recreate it, and use the client at once.

    With a long ``KISS_HOME`` path the socket lives in ``/tmp`` and
    survives the deletion, so ``ensure_daemon`` can still reach the old
    daemon during the half-second before it notices its state directory
    is gone.  ``ensure_daemon`` restores the directory before reusing
    any daemon, so the old one either keeps serving (it sees the
    directory again) or has already left and a fresh one is spawned —
    either way the call succeeds instead of dying under the request.
    """
    ensure_daemon()
    for _ in range(5):
        shutil.rmtree(muse_env)
        muse_env.mkdir()
        # A real daemon op (enrolled_services() answers from disk and
        # never touches the daemon).
        assert revoke("nothing-enrolled") == 0
        assert muse_auth_dir().is_dir(), "ensure_daemon did not restore the state dir"
