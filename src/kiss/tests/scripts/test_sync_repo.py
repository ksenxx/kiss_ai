# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests for ``scripts/sync-repo.sh``.

``./sorcar-cloud`` no longer copies the project folder to the remote host: it
syncs both checkouts through ``origin``, so a deployment can commit and push
like any clone and an agent's work on the server comes back to the laptop.
The tests below run the real script over three real repositories -- a bare
``origin.git``, a clone standing in for the laptop, and a folder standing in
for the server -- with a fake ``ssh`` on ``PATH`` that executes the remote
half locally.

What has to hold after a sync, and is asserted here: both working trees hold
the same commit on every branch, uncommitted work on either side survives as
a commit, a branch that only one side has appears on the other, a branch that
diverged is merged, and one that cannot be merged is reported instead of
being lost or forced.
"""

from __future__ import annotations

import base64
import contextlib
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from kiss.tests.conftest import posix_only

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "sync-repo.sh"

pytestmark = posix_only("runs the bash sync-repo.sh with a bash ssh stand-in")

_FAKE_SSH = """#!/bin/bash
# Stand-in for ssh: run the command locally, keeping stdin (the script the
# driver pipes to "bash -s") attached.  The options in front of the target
# (-A for the agent forwarding) are recorded, one call per line, then dropped.
# FAKE_SSH_AFTER, when set, runs once the remote command has returned: what
# happens on the laptop while the deploy is between its passes.
printf '%s\\n' "$*" >> @LOG@
while [[ "${1:-}" == -* ]]; do
    if [[ "$1" == -o ]]; then shift 2; else shift; fi
done
shift                       # drop the user@host argument
# FAKE_SSH_HANG, when set, names a file this stand-in writes its own pid to
# before it becomes a sleep that never returns: a connection that stays up.
status=0
bash -c "$*" || status=$?
[[ -z "${FAKE_SSH_AFTER:-}" ]] || bash -c "$FAKE_SSH_AFTER"
if [[ -n "${FAKE_SSH_HANG:-}" ]]; then
    exec >/dev/null 2>&1
    echo $$ > "$FAKE_SSH_HANG.new" && mv "$FAKE_SSH_HANG.new" "$FAKE_SSH_HANG"
    exec sleep 90
fi
exit "$status"
"""

# What the test machine's environment may set that changes what the script
# does or what git records: the script's own options, the stand-in's hooks,
# and git's identity, configuration, transport and prompt overrides.
_INHERITED_OPTIONS = ("SORCAR_", "SYNC_", "FAKE_SSH_", "GIT_AUTHOR_", "GIT_COMMITTER_",
                      "GIT_CONFIG", "GIT_SSH", "GIT_HTTP_", "GIT_ALLOW_PROTOCOL",
                      "GIT_PROTOCOL_FROM_USER", "GIT_PROXY_COMMAND", "GIT_ASKPASS",
                      "SSH_ASKPASS", "GIT_TERMINAL_PROMPT")


def _limit_file_size() -> None:
    """In the child, before exec: no file may grow past 64 KiB (a full disk)."""
    import resource  # here: Windows has none, and skips this module
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))


def _running(proc: subprocess.Popen) -> bool:
    """Return whether *proc* has not exited, without reaping it.

    The tests never reap a session leader before _stop_group: while it is
    unreaped (a zombie at worst) its number stays its group's, so killing that
    group cannot hit a stranger that reused the number.
    """
    return proc.returncode is None and os.waitid(
        os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None


def _exited(proc: subprocess.Popen, seconds: float) -> bool:
    """Return whether *proc* exits within *seconds*, leaving it unreaped."""
    deadline = time.monotonic() + seconds
    while _running(proc) and time.monotonic() < deadline:
        time.sleep(0.1)
    return not _running(proc)


def _stop_group(proc: subprocess.Popen) -> None:
    """Kill the process group *proc* leads, if *proc* is not reaped yet, and reap it.

    The group is killed before its leader is reaped, so what the leader left
    running goes too even when the leader itself has already exited.  A group
    of which only the exited leader is left has nothing to kill, which macOS
    says with a ``PermissionError``.
    """
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
    for pipe in (proc.stdout, proc.stderr):
        if pipe:
            pipe.close()


def _lock_attempters(lock: Path, *roots: int) -> set[int]:
    """Return the descendants of *roots* that failed to take *lock* and wait to retry.

    The helper opens the lock file, then sleeps only after a failed
    non-blocking flock: the file open in a process asleep in nanosleep is
    such an attempt, seen in /proc.
    """
    listing = subprocess.run(["ps", "-A", "-o", "pid=,ppid="],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    processes = [tuple(map(int, line.split())) for line in listing.splitlines()]
    family, grown = set(roots), True
    while grown:                        # a child may be listed before its parent
        grown = False
        for pid, ppid in processes:
            if ppid in family and pid not in family:
                family.add(pid)
                grown = True
    waiting = set()
    for pid in family - set(roots):
        proc_dir = Path(f"/proc/{pid}")
        with contextlib.suppress(OSError):  # it may end while we look
            files = {os.readlink(fd) for fd in (proc_dir / "fd").iterdir()}
            asleep = "nanosleep" in (proc_dir / "wchan").read_text()
            if asleep and os.path.realpath(lock) in files:
                waiting.add(pid)
    return waiting


def _gone(pid: int) -> bool:
    """Return whether no live process has the number *pid* (a zombie is not live)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    with contextlib.suppress(OSError):     # /proc, where there is one, shows a zombie
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    return False


class SyncRepoTest(unittest.TestCase):
    """The laptop's checkout and the deployment must end up identical."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.origin = self.tmp / "origin.git"
        self.local = self.tmp / "laptop"
        self.remote = self.tmp / "server" / "project"
        bindir = self.tmp / "bin"
        bindir.mkdir()
        fake_ssh = bindir / "ssh"
        self.ssh_log = self.tmp / "ssh-args.txt"
        fake_ssh.write_text(_FAKE_SSH.replace("@LOG@", shlex.quote(str(self.ssh_log))))
        fake_ssh.chmod(0o755)
        self.env = {name: value for name, value in os.environ.items()
                    if not name.startswith(_INHERITED_OPTIONS)}
        self.env["PATH"] = f"{bindir}:{self.env['PATH']}"
        # A sandbox HOME keeps the developer's ~/.gitconfig out of the way.
        self.env["HOME"] = str(self.tmp / "home")
        (self.tmp / "home").mkdir()
        self.env["GIT_CONFIG_NOSYSTEM"] = "1"
        self.env["GIT_CONFIG_GLOBAL"] = os.devnull
        self.env["GIT_TERMINAL_PROMPT"] = "0"

        self.git(self.tmp, "init", "-q", "--bare", "-b", "main", str(self.origin))
        self.git(self.tmp, "clone", "-q", str(self.origin), str(self.local))
        self.git(self.local, "config", "user.name", "Laptop")
        self.git(self.local, "config", "user.email", "laptop@example.com")
        self.write(self.local, "README.md", "hello\n")
        self.write(self.local, ".gitignore", "ignored.txt\n")
        self.commit(self.local, "first commit")
        self.git(self.local, "push", "-q", "-u", "origin", "main")

    # --- helpers ----------------------------------------------------------
    def git(self, repo: Path, *args: str) -> str:
        """Run git in *repo* and return its stripped stdout."""
        done = subprocess.run(
            ["git", "-C", str(repo), *args], env=self.env,
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(done.returncode, 0, f"git {args}: {done.stderr}")
        return done.stdout.strip()

    def write(self, repo: Path, name: str, text: str) -> None:
        """Write *text* to *name* inside *repo*, creating parents."""
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def commit(self, repo: Path, message: str) -> str:
        """Commit everything in *repo* and return the new commit's sha."""
        self.git(repo, "add", "-A")
        self.git(repo, "commit", "-q", "-m", message)
        return self.git(repo, "rev-parse", "HEAD")

    def sync(self, branch: str = "main",
             **overrides: str) -> subprocess.CompletedProcess[str]:
        """Run the real script the way ./sorcar-cloud runs it."""
        return subprocess.run(
            ["bash", str(_SCRIPT), "user@server", str(self.local),
             str(self.remote), branch],
            env={**self.env, **overrides}, capture_output=True, text=True,
            timeout=600,
        )

    def sync_ok(self, branch: str = "main",
                **overrides: str) -> subprocess.CompletedProcess[str]:
        """Run the script and require it to succeed."""
        done = self.sync(branch, **overrides)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done

    def tip(self, repo: Path, ref: str) -> str:
        """Return the commit *ref* points at in *repo*."""
        return self.git(repo, "rev-parse", ref)

    def branches(self, repo: Path) -> set[str]:
        """Return the local branch names of *repo*."""
        return set(self.git(
            repo, "for-each-ref", "--format=%(refname:lstrip=2)",
            "refs/heads").split())

    def assert_in_sync(self, *branches: str) -> None:
        """Both checkouts and origin must agree on every named branch."""
        for branch in branches:
            ref = f"refs/heads/{branch}"        # a tag of the same name is not it
            local = self.tip(self.local, ref)
            self.assertEqual(self.tip(self.remote, ref), local,
                             f"{branch} differs between the two checkouts")
            self.assertEqual(self.tip(self.origin, ref), local,
                             f"{branch} differs on origin")
        self.assertEqual(self.git(self.local, "status", "--porcelain"), "")
        self.assertEqual(self.git(self.remote, "status", "--porcelain"), "")

    # --- tests ------------------------------------------------------------
    def test_first_deploy_creates_the_remote_checkout(self) -> None:
        """An empty folder on the server becomes a clone of this branch."""
        self.write(self.local, "src/app.py", "print('hi')\n")
        self.write(self.local, "ignored.txt", "build noise\n")

        self.sync_ok()

        self.assertTrue((self.remote / ".git").is_dir())
        self.assertEqual((self.remote / "src" / "app.py").read_text(),
                         "print('hi')\n")
        self.assertEqual(self.git(self.remote, "symbolic-ref", "--short", "HEAD"),
                         "main")
        # The uncommitted file travelled as a commit; the ignored one did not.
        self.assertFalse((self.remote / "ignored.txt").exists())
        self.assertTrue((self.local / "ignored.txt").exists())
        self.assert_in_sync("main")

    def test_second_run_changes_nothing(self) -> None:
        """A deploy with nothing to carry is a no-op, not a new commit."""
        self.sync_ok()
        before = self.tip(self.local, "main")

        self.sync_ok()

        self.assertEqual(self.tip(self.local, "main"), before)
        self.assert_in_sync("main")

    def test_work_done_on_the_server_comes_back(self) -> None:
        """An agent's commits and leftover edits reach the laptop."""
        self.sync_ok()
        self.write(self.remote, "server_work.py", "# written on the server\n")
        self.commit(self.remote, "work from the agent")
        self.write(self.remote, "still_editing.py", "# not committed there\n")

        self.sync_ok()

        self.assertTrue((self.local / "server_work.py").exists())
        self.assertTrue((self.local / "still_editing.py").exists())
        self.assert_in_sync("main")

    def test_both_sides_moved_on_is_merged(self) -> None:
        """Commits made on both machines end up on both machines."""
        self.sync_ok()
        self.write(self.remote, "on_server.txt", "server\n")
        self.commit(self.remote, "server side")
        self.write(self.local, "on_laptop.txt", "laptop\n")
        self.commit(self.local, "laptop side")

        self.sync_ok()

        for repo in (self.local, self.remote):
            self.assertTrue((repo / "on_server.txt").exists(), repo)
            self.assertTrue((repo / "on_laptop.txt").exists(), repo)
        self.assert_in_sync("main")

    def test_a_conflict_on_the_deployed_branch_stops_the_deploy(self) -> None:
        """Neither side's commit may be dropped, forced away or glossed over."""
        self.sync_ok()
        self.write(self.remote, "README.md", "written on the server\n")
        server_tip = self.commit(self.remote, "server edit")
        self.write(self.local, "README.md", "written on the laptop\n")
        laptop_tip = self.commit(self.local, "laptop edit")

        done = self.sync()

        output = done.stdout + done.stderr
        self.assertNotEqual(done.returncode, 0, output)
        self.assertIn("conflicting changes", output)
        self.assertIn("git merge origin/main", output)   # what to do about it
        # Both commits still exist, each on its own machine, both trees clean.
        self.assertEqual(self.tip(self.local, "main"), laptop_tip)
        self.assertEqual(self.tip(self.remote, "main"), server_tip)
        self.assertEqual(self.git(self.local, "status", "--porcelain"), "")
        self.assertEqual(self.git(self.remote, "status", "--porcelain"), "")

    def test_a_conflict_elsewhere_does_not_stop_the_deploy(self) -> None:
        """A branch nobody is deploying may lag behind, but must be named."""
        self.git(self.local, "checkout", "-q", "-b", "side")
        self.write(self.local, "side.txt", "start\n")
        self.commit(self.local, "side start")
        self.git(self.local, "push", "-q", "-u", "origin", "side")
        self.git(self.local, "checkout", "-q", "main")
        self.sync_ok()
        # Both machines change the same line of the same file on "side".
        self.git(self.remote, "checkout", "-q", "side")
        self.write(self.remote, "side.txt", "server\n")
        server_tip = self.commit(self.remote, "side on the server")
        self.git(self.remote, "checkout", "-q", "main")
        self.git(self.local, "checkout", "-q", "side")
        self.write(self.local, "side.txt", "laptop\n")
        laptop_tip = self.commit(self.local, "side on the laptop")
        self.git(self.local, "checkout", "-q", "main")

        done = self.sync_ok()

        output = done.stdout + done.stderr
        self.assertIn("side", output)
        self.assertIn("not in sync", output)
        # Each machine keeps its own commit on the branch that could not be
        # merged, and origin keeps the one that got there first.
        self.assertEqual(self.tip(self.local, "side"), laptop_tip)
        self.assertEqual(self.tip(self.remote, "side"), server_tip)
        self.assertEqual(self.tip(self.origin, "side"), laptop_tip)
        self.assert_in_sync("main")

    def test_a_local_only_branch_is_mirrored_everywhere(self) -> None:
        """A branch that only the laptop has appears on origin and the server."""
        self.git(self.local, "branch", "feature-x")
        self.git(self.local, "checkout", "-q", "feature-x")
        self.write(self.local, "feature.txt", "new idea\n")
        self.commit(self.local, "the idea")
        self.git(self.local, "checkout", "-q", "main")

        self.sync_ok()

        self.assertIn("feature-x", self.branches(self.remote))
        self.assert_in_sync("main", "feature-x")

    def test_a_rejected_side_branch_does_not_block_the_deployed_branch(self) -> None:
        """An archival branch must not make a valid deployment impossible.

        Git servers can reject one historical ref (for example, because it
        contains an oversized blob).  Sending that ref and the checked-out
        deployment branch in one push lets the rejection reject both.  The
        branch being deployed must travel independently; auxiliary failures
        remain warnings.
        """
        hook = self.origin / "hooks" / "pre-receive"
        hook.write_text(
            "#!/bin/bash\n"
            "while read -r old new ref; do\n"
            "  [ \"$ref\" != refs/heads/unpushable ] || exit 1\n"
            "done\n"
        )
        hook.chmod(0o755)
        self.git(self.local, "branch", "unpushable")
        self.write(self.local, "deploy-me.txt", "new main content\n")

        done = self.sync_ok()

        self.assertIn("could not be pushed", (done.stdout + done.stderr).lower())
        self.assertEqual((self.remote / "deploy-me.txt").read_text(), "new main content\n")
        self.assertNotIn("unpushable", self.branches(self.remote))
        self.assert_in_sync("main")

    def test_a_rejected_branch_is_not_retried_in_the_same_deploy(self) -> None:
        """A permanent rejection must not make pass three repeat a slow push.

        The third pass exists to collect work the server pushed.  Retrying a
        local ref that origin already rejected in pass one cannot collect
        anything; on a large historical branch it only adds another long,
        silent upload to every deployment.
        """
        rejected = self.tmp / "rejected-pushes"
        hook = self.origin / "hooks" / "pre-receive"
        hook.write_text(
            "#!/bin/bash\n"
            f"echo attempted >> {shlex.quote(str(rejected))}\n"
            "while read -r old new ref; do\n"
            "  [ \"$ref\" != refs/heads/unpushable ] || exit 1\n"
            "done\n"
        )
        hook.chmod(0o755)
        self.git(self.local, "branch", "unpushable")

        done = self.sync_ok()

        self.assertIn("could not be pushed", (done.stdout + done.stderr).lower())
        self.assertEqual(rejected.read_text().splitlines(), ["attempted"])
        self.assertNotIn("unpushable", self.branches(self.remote))
        self.assert_in_sync("main")

    def test_a_branch_only_origin_has_is_created_on_both(self) -> None:
        """Somebody else's branch lands in both checkouts."""
        # Pushing a ref without creating it locally is what another machine
        # having a branch looks like from here.
        self.git(self.local, "push", "-q", "origin", "main:refs/heads/hotfix")
        self.assertNotIn("hotfix", self.branches(self.local))

        self.sync_ok()

        self.assertIn("hotfix", self.branches(self.local))
        self.assertIn("hotfix", self.branches(self.remote))
        self.assert_in_sync("main", "hotfix")

    def test_a_branch_nobody_has_checked_out_is_synced_too(self) -> None:
        """Divergence on a branch that is not in any working tree is merged."""
        self.git(self.local, "checkout", "-q", "-b", "topic")
        self.write(self.local, "topic.txt", "topic\n")
        self.commit(self.local, "topic start")
        self.git(self.local, "push", "-q", "-u", "origin", "topic")
        self.git(self.local, "checkout", "-q", "main")
        self.sync_ok()
        # The server advances "topic" while both machines have "main" checked
        # out, so the merge on the laptop has to happen off to the side.
        self.git(self.remote, "checkout", "-q", "topic")
        self.write(self.remote, "from_server.txt", "server\n")
        self.commit(self.remote, "topic on the server")
        self.git(self.remote, "checkout", "-q", "main")
        self.git(self.local, "checkout", "-q", "topic")
        self.write(self.local, "from_laptop.txt", "laptop\n")
        self.commit(self.local, "topic on the laptop")
        self.git(self.local, "checkout", "-q", "main")

        self.sync_ok()

        self.assert_in_sync("main", "topic")
        files = self.git(self.local, "ls-tree", "--name-only", "topic")
        self.assertIn("from_server.txt", files)
        self.assertIn("from_laptop.txt", files)
        # The throw-away worktree used for that merge (on the server, where
        # "topic" was the one that had diverged) is gone again on both sides.
        for repo in (self.local, self.remote):
            self.assertEqual(
                [line for line in self.git(repo, "worktree", "list").splitlines()
                 if str(repo) not in line], [], repo)

    def test_the_agents_worktree_branches_stay_local(self) -> None:
        """kiss/wt-* branches belong to a running task, not to origin."""
        self.git(self.local, "branch", "kiss/wt-1234-abcd")

        done = self.sync_ok()

        self.assertIn("kiss/wt-1234-abcd", done.stdout + done.stderr)
        self.assertNotIn("kiss/wt-1234-abcd", self.branches(self.remote))
        self.assertEqual(
            self.git(self.origin, "for-each-ref", "--format=%(refname:short)",
                     "refs/heads/kiss"), "")

    def test_an_emptied_checkout_stops_the_deploy(self) -> None:
        """A folder that lost its files must not commit that loss to origin."""
        self.write(self.local, "a.txt", "a\n")
        self.write(self.local, "b.txt", "b\n")
        self.write(self.local, "c.txt", "c\n")
        self.commit(self.local, "three files")
        self.sync_ok()
        good = self.tip(self.origin, "main")
        for name in ("README.md", ".gitignore", "a.txt", "b.txt", "c.txt"):
            (self.remote / name).unlink()

        done = self.sync()

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("Refusing to commit", done.stdout + done.stderr)
        self.assertEqual(self.tip(self.origin, "main"), good)

    def test_a_folder_full_of_files_is_adopted_not_deleted(self) -> None:
        """The first sync over an old file-copy deploy keeps its edits."""
        # What the previous sorcar-cloud left behind: the files, no .git.
        self.remote.mkdir(parents=True)
        for name in ("README.md", ".gitignore"):
            shutil.copy(self.local / name, self.remote / name)
        (self.remote / "README.md").write_text("edited on the server\n")
        (self.remote / "left_behind.txt").write_text("only on the server\n")

        self.sync_ok()

        self.assertEqual((self.remote / "README.md").read_text(),
                         "edited on the server\n")
        self.assertEqual((self.local / "README.md").read_text(),
                         "edited on the server\n")
        self.assertTrue((self.local / "left_behind.txt").exists())
        self.assert_in_sync("main")

    def test_deploying_another_branch_moves_the_server_checkout(self) -> None:
        """Switching branches keeps what the server was still working on."""
        self.sync_ok()
        self.write(self.remote, "unsaved.txt", "still editing on main\n")
        self.git(self.local, "checkout", "-q", "-b", "release")
        self.write(self.local, "release.txt", "shipping\n")
        self.commit(self.local, "release notes")

        self.sync_ok("release")

        self.assertEqual(
            self.git(self.remote, "symbolic-ref", "--short", "HEAD"), "release")
        self.assertTrue((self.remote / "release.txt").exists())
        # The unsaved file was committed on main before the switch, so it is
        # still on the laptop's main and nothing was thrown away.
        self.assertIn("unsaved.txt",
                      self.git(self.local, "ls-tree", "--name-only", "main"))
        self.assert_in_sync("main", "release")

    def test_replacing_every_file_is_still_refused(self) -> None:
        """Adding files must not buy permission to delete the old ones."""
        self.write(self.local, "a.txt", "a\n")
        self.write(self.local, "b.txt", "b\n")
        self.commit(self.local, "two more files")
        self.sync_ok()
        good = self.tip(self.origin, "main")
        for name in ("README.md", ".gitignore", "a.txt", "b.txt"):
            (self.remote / name).unlink()
        for name in ("w.txt", "x.txt", "y.txt", "z.txt"):
            (self.remote / name).write_text("new\n")

        done = self.sync()

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("Refusing to commit", done.stdout + done.stderr)
        self.assertEqual(self.tip(self.origin, "main"), good)

    def test_a_detached_head_with_edits_is_refused(self) -> None:
        """Work on a detached HEAD could not reach origin, so say so."""
        self.sync_ok()
        self.git(self.local, "checkout", "-q", "--detach", "HEAD")
        self.write(self.local, "wandering.txt", "on no branch\n")

        done = self.sync()

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("detached HEAD", done.stdout + done.stderr)
        self.assertTrue((self.local / "wandering.txt").exists())

    def test_a_detached_head_on_the_server_is_refused(self) -> None:
        """An agent's edits must not become a commit no branch points at."""
        self.sync_ok()
        self.git(self.remote, "checkout", "-q", "--detach", "HEAD")
        self.write(self.remote, "agent_work.txt", "written on the server\n")

        done = self.sync()

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("detached HEAD", done.stdout + done.stderr)
        self.assertEqual((self.remote / "agent_work.txt").read_text(),
                         "written on the server\n")

    def test_commits_only_a_detached_head_holds_are_rescued(self) -> None:
        """Leaving that HEAD behind would make them unreachable.

        A committed detached HEAD is clean, so nothing stops the deploy --
        and the deploy then checks out the branch it was asked for.  With
        no branch pointing at those commits, nothing does: they stop being
        reachable and git eventually collects them.  Somebody's work would
        be gone with no branch, no push and no warning saying where.  A
        branch is created for them instead, and travels like any other.
        """
        self.sync_ok()
        self.git(self.remote, "checkout", "-q", "--detach", "HEAD")
        self.write(self.remote, "agent_work.txt", "written on the server\n")
        self.git(self.remote, "add", "-A")
        self.git(self.remote, "-c", "user.name=Agent",
                 "-c", "user.email=agent@example.com",
                 "commit", "-q", "-m", "work an agent committed detached")
        orphan = self.tip(self.remote, "HEAD")

        done = self.sync_ok()

        self.assertIn("detached HEAD held", done.stdout + done.stderr)
        rescued = [b for b in self.branches(self.remote)
                   if b.startswith("sorcar-rescued-")]
        self.assertEqual(len(rescued), 1)
        # On the server, on origin and back on the laptop.
        self.assertEqual(self.tip(self.remote, rescued[0]), orphan)
        self.assertEqual(self.tip(self.origin, rescued[0]), orphan)
        self.assertEqual(self.tip(self.local, rescued[0]), orphan)
        # And the deployment is on the branch it was asked for.
        self.assertEqual(self.git(self.remote, "rev-parse", "--abbrev-ref", "HEAD"),
                         "main")

    def test_a_detached_head_a_branch_already_has_is_left_alone(self) -> None:
        """Nothing is at risk there, so no branch is invented for it."""
        self.sync_ok()
        self.git(self.remote, "checkout", "-q", "--detach", "main")

        self.sync_ok()

        self.assertEqual([b for b in self.branches(self.remote)
                          if b.startswith("sorcar-rescued-")], [])

    def test_a_local_tag_naming_another_commit_does_not_stop_the_deploy(self) -> None:
        """The branches are what a deploy needs; the tag is its owner's business."""
        self.git(self.local, "tag", "v1")
        self.git(self.local, "push", "-q", "origin", "v1")
        # The same name on another commit here, which is what makes fetching
        # origin's tags fail.
        self.write(self.local, "later.txt", "later\n")
        self.commit(self.local, "a second commit")
        self.git(self.local, "tag", "-f", "v1")
        moved = self.tip(self.local, "v1")

        done = self.sync_ok()

        # The tagged fetch really did fail, and the deploy carried on anyway.
        self.assertIn("tags were not fetched", done.stdout + done.stderr)
        self.assertEqual(self.tip(self.local, "main"), self.tip(self.remote, "main"))
        # The local tag was not moved, and origin's was not moved either.
        self.assertEqual(self.tip(self.local, "v1"), moved)
        self.assertNotEqual(self.tip(self.origin, "v1"), moved)

    def test_a_quote_in_the_author_name_survives_the_ssh_line(self) -> None:
        """The remote command line is built, not interpolated by hope."""
        self.sync_ok()
        self.write(self.remote, "agent_work.txt", "left uncommitted\n")

        self.sync_ok(SORCAR_GIT_NAME="Bob O'Brien",
                     SORCAR_GIT_EMAIL="bob@example.com")

        self.assertEqual(self.git(self.remote, "log", "-1", "--format=%an"),
                         "Bob O'Brien")
        self.assertTrue((self.local / "agent_work.txt").exists())
        self.assert_in_sync("main")

    def ssh_calls(self) -> list[str]:
        """Return every ssh command line issued so far, options first."""
        if not self.ssh_log.exists():
            return []
        return self.ssh_log.read_text().splitlines()

    @staticmethod
    def ssh_options(line: str) -> list[str]:
        """Return the options of one logged call to the deployment host."""
        return line.split(" user@server ", 1)[0].split()

    def insteadof(self, base: str) -> str:
        """Return the server checkout's ``url.<base>.insteadOf``, or ''."""
        done = subprocess.run(
            ["git", "-C", str(self.remote), "config", "--get-all",
             f"url.{base}.insteadOf"],
            env=self.env, capture_output=True, text=True, timeout=120)
        return done.stdout.strip()

    def test_without_the_key_the_agent_is_forwarded_and_ssh_urls_are_not_forced(self) -> None:
        """SORCAR_SKIP_SSH_COPY=1 (the default): the sync ssh call carries -A,
        and the server is not told to turn https URLs into ssh ones."""
        done = self.sync_ok()

        self.assertEqual(
            [line for line in self.ssh_calls() if "-A" in self.ssh_options(line)],
            [line for line in self.ssh_calls() if "--sync" in line],
            done.stdout + done.stderr)
        # A stalled connection is given up, here and in the server's git.
        self.assertTrue(all("ServerAliveInterval=15" in self.ssh_options(line)[1::2]
                            and "SORCAR_GIT_STALL_SECONDS=60" in line
                            for line in self.ssh_calls() if "--sync" in line))
        self.assertEqual(self.insteadof("git@github.com:"), "")
        self.assertEqual(self.insteadof("https://github.com/"), "")
        self.assert_in_sync("main")

    def test_the_https_rewrite_a_keyless_deploy_made_survives_a_keyless_sync(self) -> None:
        """./rsorcar points git@github.com: at https once the token is on the
        server; the next keyless sync drops a stale ssh rewrite, not that."""
        self.sync_ok()
        self.git(self.remote, "config", "url.https://github.com/.insteadOf",
                 "git@github.com:")
        self.git(self.remote, "config", "url.git@github.com:.insteadOf",
                 "https://github.com/")

        self.sync_ok()

        self.assertEqual(self.insteadof("https://github.com/"), "git@github.com:")
        self.assertEqual(self.insteadof("git@github.com:"), "")

    def test_with_the_key_copied_ssh_urls_are_forced_and_no_agent_is_forwarded(self) -> None:
        """SORCAR_SKIP_SSH_COPY=0: no -A, https URLs become ssh ones on the
        server, and the rewrite the keyless default makes goes away."""
        self.sync_ok()
        self.git(self.remote, "config", "url.https://github.com/.insteadOf",
                 "git@github.com:")

        self.sync_ok(SORCAR_SKIP_SSH_COPY="0")

        self.assertFalse([line for line in self.ssh_calls() if "-A" in self.ssh_options(line)
                          and "SYNC_SSH_KEY_COPIED=1" in line])
        self.assertTrue([line for line in self.ssh_calls()
                         if "SYNC_SSH_KEY_COPIED=1" in line])
        self.assertEqual(self.insteadof("git@github.com:"), "https://github.com/")
        self.assertEqual(self.insteadof("https://github.com/"), "")
        self.assert_in_sync("main")

    def sync_remote_half(self, remotes: str, **overrides: str) -> subprocess.CompletedProcess[str]:
        """Run the server half alone, as a keyless deploy's ssh session runs it.

        *remotes* is the "name<TAB>url" list the driver sends; the fake ssh
        serves ``git@github.com:/<path>`` from this machine's disk, which
        stands in for a forwarded agent that GitHub accepts.
        """
        env = {**self.env, "SYNC_SSH_KEY_COPIED": "0",
               "SYNC_REMOTES_B64": base64.b64encode(remotes.encode()).decode()}
        env.pop("SSH_AUTH_SOCK", None)      # this machine's agent is not the test's
        env.update(overrides)
        return subprocess.run(
            ["bash", str(_SCRIPT), "--sync", str(self.remote), "main"],
            env=env, capture_output=True, text=True, timeout=600)

    def test_with_the_agent_forwarded_an_https_origin_is_fetched_over_ssh(self) -> None:
        """A private https origin needs no token on a fresh keyless server:
        for the session the forwarded agent carries it over ssh, and the
        rewrite that does so is not written into the repository."""
        done = self.sync_remote_half(f"origin\thttps://github.com/{self.origin}\n",
                                     SSH_AUTH_SOCK="/tmp/forwarded-agent.sock")

        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual((self.remote / "README.md").read_text(), "hello\n")
        self.assertTrue([line for line in self.ssh_calls()
                         if "git@github.com git-upload-pack" in line])
        self.assertEqual(self.git(self.remote, "remote", "get-url", "origin"),
                         f"https://github.com/{self.origin}")
        self.assertEqual(self.insteadof("git@github.com:"), "")
        self.assertEqual(self.insteadof("https://github.com/"), "")

    def test_without_a_forwarded_agent_an_https_origin_stays_https(self) -> None:
        """No agent in the session: https is left to the token, and a
        server without one cannot fetch — the rewrite to ssh is not made."""
        # https is refused by git itself, so the test never reaches the network.
        done = self.sync_remote_half(f"origin\thttps://github.com/{self.origin}\n",
                                     GIT_ALLOW_PROTOCOL="file:ssh")

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("Cannot fetch from origin", done.stdout + done.stderr)
        self.assertIn("transport 'https' not allowed", done.stdout + done.stderr)
        self.assertFalse([line for line in self.ssh_calls()
                          if "git-upload-pack" in line])

    def test_a_single_branch_clone_still_learns_every_branch(self) -> None:
        """A narrow fetch refspec must not hide origin's other branches."""
        self.git(self.local, "config", "remote.origin.fetch",
                 "+refs/heads/main:refs/remotes/origin/main")
        self.git(self.local, "push", "-q", "origin", "main:refs/heads/elsewhere")

        self.sync_ok()

        self.assertIn("elsewhere", self.branches(self.local))
        self.assertIn("elsewhere", self.branches(self.remote))

    def test_a_branch_busy_in_another_worktree_is_reported(self) -> None:
        """A running task's branch is left alone, and the deploy goes on."""
        busy = self.tmp / "busy-worktree"
        self.git(self.local, "worktree", "add", "-q", "-b", "busy", str(busy))
        (busy / "task.txt").write_text("a task is working here\n")
        self.git(busy, "add", "-A")
        self.git(busy, "commit", "-q", "-m", "task work")

        done = self.sync_ok()

        self.assertIn("another worktree", done.stdout + done.stderr)
        self.assertEqual(
            self.git(self.origin, "for-each-ref", "--format=%(refname:short)",
                     "refs/heads/busy"), "")
        self.assertNotIn("busy", self.branches(self.remote))
        self.assert_in_sync("main")

    def test_a_folder_that_is_not_a_repository_is_refused(self) -> None:
        """``--sync`` without a branch is for an existing checkout only."""
        plain = self.tmp / "not-a-repo"
        plain.mkdir()

        done = subprocess.run(
            ["bash", str(_SCRIPT), "--sync", str(plain)],
            env=self.env, capture_output=True, text=True, timeout=120)

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("not a git repository", done.stdout + done.stderr)

    def test_a_repository_without_origin_is_refused(self) -> None:
        """There is nothing to sync through without an origin."""
        lonely = self.tmp / "lonely"
        self.git(self.tmp, "init", "-q", str(lonely))

        done = subprocess.run(
            ["bash", str(_SCRIPT), "--sync", str(lonely)],
            env=self.env, capture_output=True, text=True, timeout=120)

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("no 'origin' remote", done.stdout + done.stderr)

    def test_a_repository_in_the_middle_of_a_merge_is_refused(self) -> None:
        """Deploying on top of a half-finished merge would make a mess."""
        self.sync_ok()
        self.write(self.local, "README.md", "laptop\n")
        self.commit(self.local, "laptop edit")
        self.git(self.local, "checkout", "-q", "-b", "other", "HEAD~1")
        self.write(self.local, "README.md", "other\n")
        self.commit(self.local, "other edit")
        merge = subprocess.run(
            ["git", "-C", str(self.local), "merge", "main"],
            env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(merge.returncode, 0, "the merge should conflict")

        done = self.sync()

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("middle of a merge", done.stdout + done.stderr)

        # A conflicted cherry-pick leaves no MERGE_HEAD, only conflict
        # markers that a commit would publish.
        self.git(self.local, "merge", "--abort")
        good = self.tip(self.origin, "main")
        pick = subprocess.run(
            ["git", "-C", str(self.local), "cherry-pick", "main"],
            env=self.env, capture_output=True, text=True, timeout=120)
        self.assertNotEqual(pick.returncode, 0, "the cherry-pick should conflict")

        done = self.sync()

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("middle of a merge", done.stdout + done.stderr)
        self.assertEqual(self.tip(self.origin, "main"), good)

    def test_an_ignored_file_in_the_way_stops_the_switch(self) -> None:
        """Ignored files are never committed, so overwriting one loses it."""
        self.git(self.local, "checkout", "-q", "-b", "alt")
        self.write(self.local, "ignored.txt", "tracked on alt\n")
        self.git(self.local, "add", "-f", "ignored.txt")
        self.git(self.local, "commit", "-q", "-m", "alt tracks ignored.txt")
        self.git(self.local, "checkout", "-q", "main")
        self.sync_ok()
        self.write(self.remote, "ignored.txt", "only on the server\n")

        done = self.sync("alt")

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("Cannot check out alt", done.stdout + done.stderr)
        self.assertEqual((self.remote / "ignored.txt").read_text(),
                         "only on the server\n")

        # A fast-forward of the checked-out branch keeps it too.
        self.git(self.local, "merge", "-q", "alt")

        done = self.sync()

        self.assertNotEqual(done.returncode, 0)
        self.assertEqual((self.remote / "ignored.txt").read_text(),
                         "only on the server\n")

        # And so does a merge, once the server has a commit of its own.
        self.write(self.remote, "remote.txt", "server work\n")
        self.commit(self.remote, "server work")

        done = self.sync()

        self.assertNotEqual(done.returncode, 0)
        self.assertEqual((self.remote / "ignored.txt").read_text(),
                         "only on the server\n")

    def test_an_unborn_branch_beside_real_ones_is_refused(self) -> None:
        """An orphan checkout is not a first deploy: main must not be reset."""
        self.sync_ok()
        self.write(self.remote, "unpublished.txt", "server work\n")
        self.git(self.remote, "add", "-A")
        self.git(self.remote, "commit", "-q", "-m", "not pushed yet")
        unpublished = self.tip(self.remote, "main")
        self.git(self.remote, "switch", "-q", "--orphan", "blank")

        done = self.sync()

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("no commit yet", done.stdout + done.stderr)
        self.assertEqual(self.tip(self.remote, "main"), unpublished)

    def test_a_file_that_cannot_be_restored_stops_the_adoption(self) -> None:
        """A directory where origin has a file must not become its deletion."""
        (self.remote / "README.md").mkdir(parents=True)
        (self.remote / "README.md" / "content").write_text("in the way\n")
        good = self.tip(self.origin, "main")

        for _attempt in range(2):           # and the refusal is not forgotten
            done = self.sync()

            self.assertNotEqual(done.returncode, 0)
            self.assertIn("could not be written", done.stdout + done.stderr)
            self.assertEqual(self.tip(self.origin, "main"), good)
        self.assertEqual(self.branches(self.remote), set())

        # A file put there after the refusal is the server's own work.
        shutil.rmtree(self.remote / "README.md")
        self.write(self.remote, "README.md", "the server's\n")

        self.sync_ok()

        self.assertEqual((self.remote / "README.md").read_text(), "the server's\n")
        self.assert_in_sync("main")

    def test_a_restore_cut_short_is_finished_by_the_next_deploy(self) -> None:
        """A half-written file must not be published as an edit of it."""
        big = "x" * 262144 + "\n"
        self.write(self.local, "zzzz.dat", big)
        self.commit(self.local, "a big file")
        self.git(self.local, "push", "-q", "origin", "main")

        done = subprocess.run(
            ["bash", str(_SCRIPT), "user@server", str(self.local),
             str(self.remote), "main"],
            env=self.env, capture_output=True, text=True, timeout=600,
            preexec_fn=_limit_file_size)

        self.assertNotEqual(done.returncode, 0)
        self.assertFalse((self.remote / "zzzz.dat").exists())
        self.sync_ok()
        self.assertEqual((self.remote / "zzzz.dat").read_text(), big)
        self.assertEqual(self.git(self.origin, "cat-file", "-s", "main:zzzz.dat"),
                         str(len(big)))

    @unittest.skipUnless(Path("/proc/self/wchan").exists(), "sees a lock attempt in /proc")
    def test_an_agent_holding_the_repository_lock_is_waited_for(self) -> None:
        """A merge an agent is in the middle of must not be committed."""
        self.write(self.local, "staged_by_agent.txt", "half a merge\n")
        before = self.tip(self.local, "main")
        import fcntl  # here: Windows has none, and skips this module
        lock_path = self.local / ".git" / "kiss-reclaim.lock"
        with open(lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run = subprocess.Popen(
                ["bash", str(_SCRIPT), "user@server", str(self.local),
                 str(self.remote), "main"],
                env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, start_new_session=True)
            self.addCleanup(_stop_group, run)
            cancelled = subprocess.Popen(
                ["bash", str(_SCRIPT), "--sync", str(self.local)],
                env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True)
            self.addCleanup(_stop_group, cancelled)
            # Each sync's helper, found while its parent lives, is then tracked by pid.
            waiting: set[int] = set()
            cancelled_waiting: set[int] = set()
            deadline = time.monotonic() + 120
            while True:
                waiting |= _lock_attempters(lock_path, run.pid)
                cancelled_waiting |= _lock_attempters(lock_path, cancelled.pid)
                if waiting and cancelled_waiting:
                    break
                self.assertLess(time.monotonic(), deadline, "a sync never waited for the lock")
                self.assertTrue(_running(run) and _running(cancelled),
                                "a sync did not wait for the lock")
                time.sleep(0.1)
            self.assertEqual(self.tip(self.local, "main"), before)
            # A sync stopped while it waits leaves nothing waiting behind it.
            cancelled.terminate()
            self.assertTrue(_exited(cancelled, 10), "the cancelled sync did not stop")
            deadline = time.monotonic() + 10
            while not all(map(_gone, cancelled_waiting)):
                self.assertLess(time.monotonic(), deadline, "the cancelled sync's wait lives on")
                time.sleep(0.1)
            self.assertTrue(_running(run), "the sync did not wait for the lock")
            self.assertFalse(any(map(_gone, waiting)), "the waiting sync's helper gave up")
        out, _ = run.communicate(timeout=600)

        self.assertEqual(run.returncode, 0, out)
        self.assertTrue((self.remote / "staged_by_agent.txt").exists())
        self.assert_in_sync("main")

    def test_work_pushed_while_the_server_synced_is_deployed_too(self) -> None:
        """Pass three must not leave the deployment behind origin."""
        marker = self.tmp / "wrote-late"
        mark = shlex.quote(str(marker))
        late = (f"[ -e {mark} ] || {{ touch {mark}; "
                f"echo late > {shlex.quote(str(self.local / 'late.txt'))}; }}")

        done = self.sync_ok(FAKE_SSH_AFTER=late)

        self.assertIn("syncing user@server again", done.stdout + done.stderr)
        self.assertEqual((self.remote / "late.txt").read_text(), "late\n")
        self.assert_in_sync("main")

        # Nor a push from somewhere else, which this checkout only fetches.
        other = self.tmp / "other"
        self.git(self.tmp, "clone", "-q", str(self.origin), str(other))
        marker.unlink()
        elsewhere = (f"[ -e {mark} ] || {{ touch {mark}; cd {shlex.quote(str(other))} && "
                     "echo x > elsewhere.txt && git add -A && "
                     "git -c user.name=O -c user.email=o@e commit -qm x && "
                     "git push -q origin main; }")

        self.sync_ok(FAKE_SSH_AFTER=elsewhere)

        self.assertTrue((self.remote / "elsewhere.txt").exists())
        self.assert_in_sync("main")

        # The remote's output goes to the log the caller appends to, which
        # keeps what it had, and the driver's own status line stays out; a
        # commit subject that looks like that line is not taken for it.
        self.write(self.local, "status.txt", "x\n")
        self.commit(self.local, "SORCAR_DEPLOYED_COMMIT=deadbeef")
        log = self.tmp / "deploy.log"
        log.write_text("earlier\n")
        with open(log, "a") as out:
            subprocess.run(
                ["bash", str(_SCRIPT), "user@server", str(self.local),
                 str(self.remote), "main"],
                env=self.env, stdout=out, stderr=subprocess.STDOUT,
                timeout=600, check=True)
        text = log.read_text()
        self.assertTrue(text.startswith("earlier\n"), text)
        self.assertIn(f"{self.remote} is in sync with origin", text)
        self.assertNotIn("SORCAR_DEPLOYED_COMMIT=", text.replace(
            "SORCAR_DEPLOYED_COMMIT=deadbeef", ""))
        self.assert_in_sync("main")

    def test_a_tag_named_like_the_branch_changes_nothing(self) -> None:
        """``main`` stays ``main`` when a tag is called ``main`` too."""
        self.git(self.local, "tag", "main")
        self.write(self.local, "work.txt", "uncommitted\n")

        self.sync_ok("")                # the branch defaults to the checkout's

        self.assertEqual(self.branches(self.local), {"main"})
        self.assertEqual(self.branches(self.remote), {"main"})
        self.assertTrue((self.remote / "work.txt").exists())
        self.assert_in_sync("main")

    def diverge_side(self) -> None:
        """Give ``side`` a commit on origin and another here, both of ``f.txt``."""
        self.git(self.local, "checkout", "-q", "-b", "side")
        self.write(self.local, "f.txt", "origin's\n")
        self.commit(self.local, "origin's side")
        self.git(self.local, "push", "-q", "origin", "side")
        self.git(self.local, "reset", "-q", "--hard", "main")
        self.write(self.local, "f.txt", "laptop's\n")
        self.commit(self.local, "laptop's side")
        self.git(self.local, "checkout", "-q", "main")

    @unittest.skipIf(sys.platform == "darwin",
                     "macOS's mktemp makes its folder in the user's temp folder if TMPDIR has none")
    def test_no_folder_to_merge_in_is_no_merge(self) -> None:
        """No folder to merge in is no merge, not a merge somewhere else."""
        self.diverge_side()

        done = self.sync(TMPDIR=str(self.tmp / "missing"))

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("Cannot create a folder to merge side", done.stdout + done.stderr)

    def test_an_interrupted_side_merge_leaves_no_worktree(self) -> None:
        """The throw-away worktree goes even when the deploy is killed in it."""
        self.diverge_side()
        started = self.tmp / "merge-started"
        # A merge driver is a real point to hold the merge at.
        self.git(self.local, "config", "merge.hold.driver",
                 f"touch {shlex.quote(str(started))}; sleep 60; false")
        (self.local / ".git" / "info" / "attributes").write_text("f.txt merge=hold\n")
        tmpdir = self.tmp / "tmpdir"
        tmpdir.mkdir()
        run = subprocess.Popen(
            ["bash", str(_SCRIPT), "user@server", str(self.local),
             str(self.remote), "main"],
            env={**self.env, "TMPDIR": str(tmpdir)}, start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(_stop_group, run)
        deadline = time.monotonic() + 120
        while not started.exists() and _running(run) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertTrue(started.exists(), "the side merge never started")

        os.killpg(run.pid, signal.SIGTERM)
        self.assertTrue(_exited(run, 60), "the terminated deploy did not stop")

        self.assertEqual(self.git(self.local, "worktree", "list").count("\n"), 0)
        self.assertEqual(list(tmpdir.iterdir()), [])

    def test_a_stalled_origin_ends_the_sync(self) -> None:
        """A server that accepts the connection and then says nothing."""
        silent = socket.socket()
        silent.bind(("127.0.0.1", 0))
        silent.listen(16)                   # the kernel accepts; nobody answers
        port = silent.getsockname()[1]
        try:
            # Over https, over the real ssh (not this test's stand-in), and
            # over git://, which only the cap on the whole command ends.
            for scheme, path in (("http", self.env["PATH"]), ("ssh", os.environ["PATH"]),
                                 ("git", self.env["PATH"])):
                self.git(self.local, "remote", "set-url", "origin",
                         f"{scheme}://127.0.0.1:{port}/origin.git")
                done = subprocess.run(
                    ["bash", str(_SCRIPT), "--sync", str(self.local)],
                    env={**self.env, "PATH": path, "SORCAR_GIT_STALL_SECONDS": "3",
                         "SORCAR_SYNC_COMMAND_SECONDS": "60" if scheme != "git" else "3"},
                    capture_output=True, text=True, timeout=120)

                self.assertNotEqual(done.returncode, 0)
                self.assertIn("Cannot fetch from origin", done.stdout + done.stderr)
        finally:
            silent.close()

        # A remote command that never returns, its connection still up.
        self.git(self.local, "remote", "set-url", "origin", str(self.origin))
        started = time.monotonic()
        pid_file = self.tmp / "hung-ssh.pid"
        done = self.sync(FAKE_SSH_HANG=str(pid_file), SORCAR_SYNC_COMMAND_SECONDS="15")

        self.assertNotEqual(done.returncode, 0)
        self.assertIn("ssh was stopped after 15 s", done.stdout + done.stderr)
        self.assertLess(time.monotonic() - started, 75)
        self.assertTrue(_gone(int(pid_file.read_text())), "the stopped ssh lives on")

        # A deploy that is cancelled stops it too, long before the cap.
        pid_file.unlink()
        driver = subprocess.Popen(
            ["bash", str(_SCRIPT), "user@server", str(self.local), str(self.remote), "main"],
            env={**self.env, "FAKE_SSH_HANG": str(pid_file)}, start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(_stop_group, driver)
        deadline = time.monotonic() + 120
        while not pid_file.exists():
            self.assertLess(time.monotonic(), deadline, "the ssh never hung")
            self.assertTrue(_running(driver), "the deploy ended before its ssh hung")
            time.sleep(0.1)
        hung_ssh = int(pid_file.read_text())
        driver.terminate()
        # Reaped, as its caller does: the script's watchdog takes a zombie for alive.
        driver.wait(timeout=30)
        deadline = time.monotonic() + 10
        while not _gone(hung_ssh):
            if time.monotonic() > deadline:
                os.kill(hung_ssh, signal.SIGKILL)   # alive, so the number is still its own
                self.fail("the hung ssh outlived the cancelled deploy")
            time.sleep(0.1)


def test_the_cleanup_ends_what_an_exited_leader_left_running() -> None:
    """_stop_group kills a session whose leader has exited and left a child behind."""
    leader = subprocess.Popen(["bash", "-c", "sleep 60 & echo $!"], stdout=subprocess.PIPE,
                              text=True, start_new_session=True)
    try:
        assert leader.stdout is not None
        child = int(leader.stdout.readline())
        assert _exited(leader, 30) and not _gone(child)
    finally:
        _stop_group(leader)
    deadline = time.monotonic() + 10
    while not _gone(child):
        assert time.monotonic() < deadline, "the leader's child outlived the cleanup"
        time.sleep(0.1)


if __name__ == "__main__":
    unittest.main()
