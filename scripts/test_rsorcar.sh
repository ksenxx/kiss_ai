#!/bin/bash
# End-to-end test of ./rsorcar against a fake remote.
# Run: bash scripts/test_rsorcar.sh
#
# Runs the real rsorcar against a fake remote: ssh/scp/curl are PATH stubs
# that answer exactly what a healthy deploy would see (a reachable host, a
# live tunnel URL), and the checkout-local helpers that do the heavy lifting
# (sync-repo.sh, sync-task-db.sh) are no-ops.  install.sh in the checkout is
# a recorder, so the test can see that a deploy changes the remote only:
#   * rsorcar never runs install.sh on the LOCAL machine (it used to, as a
#     last step; a deploy has nothing to install here), and ends with the
#     deploy summary and "Done." -- from a linked git worktree too, where it
#     deploys the MAIN repository (a worktree is reclaimed after its task).
# Step 2 runs for real through the ssh stub.  By default
# (SORCAR_SKIP_SSH_COPY=1) the key stays home: the test sees nothing arrive
# in the remote ~/.ssh, the switch handed to sync-repo.sh (which forwards the
# agent), and the ssh-add stub's verdict reported — keys to forward, or a
# warning when there is no agent (FAKE_SSH_ADD_RC=2) — and, when the GitHub
# token is installed (test 1d), the deployed checkout pointed at https.  With
# SORCAR_SKIP_SSH_COPY=0 (test 1b) the fake HOME's ~/.ssh — a key, an
# authorized_keys and an agent socket — travels: the stub hands the tar
# stream rsorcar sends to the real scripts/install-ssh-identity.sh with HOME
# set to the fake remote home, so the test sees the key arrive, the excluded
# files stay behind, and the remote's authorized_keys survive.  No rsync
# anywhere: the remote may not have it.
# Step 1a runs for real too: the stub runs the scripts/install-remote-prereqs.sh
# it is fed on ``bash -s`` (against this machine, which has every tool), and
# the test checks that it runs before the git sync — a fresh image has no git
# — and before the ~/.ssh copy, and that a remote where the tools cannot be installed stops the deploy
# there (FAKE_PREREQS_FAIL=1 makes the stub fail that one script).
# Step 1c runs for real as well: the stub runs scripts/check-remote-disk-space.sh
# fed on ``NEED_BYTES=... bash -s`` against this machine's disk, and the test
# checks that it runs before the ~/.ssh copy and the sync, that it removes a stale ~/.kiss/history.db.incoming on the remote, and
# that a remote without room stops the deploy there (SORCAR_DISK_HEADROOM_GB
# set to more than any disk holds; test 5, which also checks that the task
# database is measured as history.db and events.db, the archive beside them
# and the -wal file of each), while SORCAR_SKIP_DISK_CHECK=1 skips it.
# Step 1d runs for real: src/kiss/scripts/machine_key_twin.py asks the remote
# for its host name, its ~/.kiss/keys.host and its machine key, and the stub
# answers out of the fake remote HOME (the host is this machine, unless a
# test puts a uname of the remote's into $fix/rbin).  The test sees a remote
# without keys pass (test 1), a remote on another host that holds this
# machine's keys stop the deploy until SORCAR_RENEW_KEYS says which of the
# two is the copy, that word reach the remote install as KEY_ORDER, a
# remote whose keys.host names it go on with a warning, one whose keys.host
# names this machine get new keys without a question, one whose keys.host
# names a host nobody is found to be stop the deploy, and a deploy that
# cannot look (the registry of this machine is no document) go on with a
# warning and no word about the keys (test 16).
# Step 4 runs for real as far as the stubs allow: the ssh stub runs the key
# probe rsorcar feeds to ``bash -s`` against the fake remote HOME and the scp
# stub records what it is asked to copy, so the test sees this machine's keys
# travel to a remote without any (tests 1 and 10) and stay home when the
# remote already has keys of its own — in ~/.kiss/api_keys.env (test 8),
# sealed by its daemon (test 8b: the real kiss.core.key_store seals the fake
# home's store; test 8c: sealed and not printable there, which keeps them
# too), in its ~/.bashrc or fish config (test 12) — even from a
# machine without any key of its own (test 9); a key store the probe cannot
# read stops the deploy (test 13).  A key store this machine keeps sealed is
# read through its bin/kiss-keys and travels as the plain file (test 14); one
# that cannot be printed stops the deploy before a key file is copied (test 15).
# ./rsorcar --customer (test 17) runs for real through the stubs: the real
# scripts/build-linux-run.sh builds the installer of the test checkout (a
# tiny app and the recorder as its install.sh), the ssh stub runs the command
# that receives it with HOME set to the fake remote home, so the real header
# of the installer unpacks it there and runs the recorder, and the test sees
# what a customer's machine gets (the app, without the private package, run
# from the home directory with no install mode) and what it does not (any
# other step of the deploy), how the deploy ends on a remote with and without
# a public URL, and where it stops: no room, no installer, a failed install,
# a web app that published no address.
set -e

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# The physical path: rsorcar resolves the main repository with cd && pwd, and
# on macOS mktemp answers under /var, a symlink to /private/var.
WORK="$(cd "$(mktemp -d)" && pwd -P)"
trap 'rm -rf "$WORK"' EXIT

fail() { echo "FAIL: $1"; exit 1; }
pass() { echo "PASS: $1"; }
# The deploy in $OUT ran to its end: rsorcar's last line.
finished() { echo "$OUT" | grep -q "Done\.$"; }

FAKE_URL="https://fake-tunnel.example"
FAKE_PW="pw-for-test"

# --- Populate one checkout with rsorcar, stub helpers, recording install.sh --
# $1: checkout dir, $2: exit code of the fake install.sh, $3: fixture dir
# (where the marker is written)
populate_checkout() {
    local dir="$1" install_rc="$2" fix="$3"
    mkdir -p "$dir/scripts" "$dir/src/kiss/scripts" "$dir/src/kiss/agents/sorcar"
    cp "$REPO_ROOT/rsorcar" "$dir/rsorcar"
    chmod +x "$dir/rsorcar"
    cat > "$dir/install.sh" <<EOF
#!/bin/bash
{
    echo "self=\$0"
    echo "args=\$*"
    echo "skip_launch=\${KISS_SKIP_LAUNCH:-}"
    echo "pwd=\$PWD"
    echo "installers=\$(ls "\${TMPDIR:-/tmp}"/kiss-installer.*/KISS-Sorcar-Linux.run 2>/dev/null | wc -l | tr -d ' ')"
} > "$fix/install-marker.txt"
exit $install_rc
EOF
    chmod +x "$dir/install.sh"
    # What the installer of a customer's machine (--customer) is built from:
    # the real builder, a tiny app with a private package beside it, and
    # install.sh's own list of the app's files, which the builder evaluates
    # out of install.sh (the recorder above has exited before that block).
    sed -n '/^# BEGIN: kiss-app-files/,/^# END: kiss-app-files/p' "$REPO_ROOT/install.sh" >> "$dir/install.sh"
    mkdir -p "$dir/scripts/linux-run" "$dir/src/kiss/core" "$dir/singularity"
    cp "$REPO_ROOT/scripts/build-linux-run.sh" "$REPO_ROOT/scripts/installer-payload.sh" "$dir/scripts/"
    cp "$REPO_ROOT/scripts/linux-run/header.sh" "$dir/scripts/linux-run/"
    : > "$dir/src/kiss/__init__.py"
    echo '__version__ = "1.2.3"' > "$dir/src/kiss/core/_version.py"
    : > "$dir/singularity/__init__.py"

    # The deploy helpers rsorcar insists on: the two it runs locally are
    # no-ops, the rest only need to exist (they travel to the "remote").
    # The git sync (step 3) records the ssh-key switch it was handed.
    printf '#!/bin/bash\nprintf "SORCAR_SKIP_SSH_COPY=%%s\\nbranch=%%s\\n" "${SORCAR_SKIP_SSH_COPY-unset}" "$4" >> "%s/sync-repo-env.txt"\nexit 0\n' "$fix" \
        > "$dir/scripts/sync-repo.sh"
    printf '#!/bin/bash\nprintf "%%s\\n" "$*" >> "%s/sync-task-db-args.txt"\nexit 0\n' "$fix" \
        > "$dir/scripts/sync-task-db.sh"
    # The GitHub credentials (step 8, run only when a test asks for it)
    # come from this stub as one fake account.
    printf '#!/bin/bash\necho "account bob faketoken"\n' > "$dir/scripts/collect-github-auth.sh"
    # The memory sync (step 4c) records what it was asked to sync with.
    printf '#!/bin/bash\nprintf "%%s\\n" "$*" >> "%s/sync-memory-args.txt"\nexit 0\n' "$fix" \
        > "$dir/scripts/sync-memory.sh"
    printf '#!/bin/bash\nexit 0\n' > "$dir/scripts/install-api-keys.sh"
    # The notes sync (step 4d, run locally with python3) records its target.
    printf 'import sys\nopen("%s/sync-notes-args.txt", "a").write(" ".join(sys.argv[1:]) + "\\n")\n' \
        "$fix" > "$dir/src/kiss/scripts/sync_kiss_notes.py"
    # Steps 1a, 1c and 4 feed these three to the remote's ``bash -s``; the ssh
    # stub runs what it is fed, so the real scripts run (against this machine,
    # which has every tool the first looks for and room for the second, and
    # against the fake remote HOME for the third's key count).
    cp "$REPO_ROOT/scripts/install-remote-prereqs.sh" \
       "$REPO_ROOT/scripts/check-remote-disk-space.sh" \
       "$REPO_ROOT/scripts/count-api-keys.sh" "$dir/scripts/"
    # Step 1b feeds the first to the remote's ``python3 -`` (twice: the probe
    # for the database's name, then the rename); the ssh stub runs it against
    # the fake remote HOME.  Step 1d runs the second here, and it asks the
    # stub about the remote's machine keys.
    cp "$REPO_ROOT/src/kiss/scripts/legacy_task_db.py" \
       "$REPO_ROOT/src/kiss/scripts/machine_key_twin.py" "$dir/src/kiss/scripts/"
    local helper
    for helper in scripts/install-github-auth.sh \
                  scripts/install-ssh-identity.sh scripts/move-home-to-disk.sh \
                  scripts/wait-for-public-url.sh \
                  src/kiss/scripts/sync_db.py src/kiss/agents/sorcar/chat_summary.py \
                  src/kiss/agents/sorcar/history_columns.py \
                  src/kiss/agents/sorcar/db_files.py \
                  src/kiss/scripts/relocate_work_dir.py \
                  src/kiss/scripts/carry_over_tables.py \
                  src/kiss/scripts/db_fingerprint.py \
                  src/kiss/scripts/running_tasks.py \
                  src/kiss/scripts/merge_memory_pages.py \
                  src/kiss/scripts/remote_config.py; do
        : > "$dir/$helper"
    done
}

# --- Fixture: fake HOME, fake remote HOME and the ssh/scp/curl stubs ---------
# $1: fixture dir
make_env() {
    local fix="$1"
    mkdir -p "$fix/home/.kiss" "$fix/home/.ssh/agent" "$fix/rhome/.ssh" "$fix/rhome/.kiss" "$fix/bin" "$fix/rtmp"
    # The key store the deploy ships (no ~/*rc file in the fake HOME).
    echo 'export FAKE_API_KEY=x' > "$fix/home/.kiss/api_keys.env"
    # The ssh identity the deploy copies (step 2), with the files it must
    # leave behind: authorized_keys, a socket, a .DS_Store.
    echo 'local private key' > "$fix/home/.ssh/id_test"
    echo 'local public key' > "$fix/home/.ssh/id_test.pub"
    echo 'local authorized_keys' > "$fix/home/.ssh/authorized_keys"
    : > "$fix/home/.ssh/.DS_Store"
    # Bound by a relative name: a Unix socket path is limited to about 100
    # bytes, and a long TMPDIR would push the absolute path past that.
    (cd "$fix/home/.ssh/agent" \
        && python3 -c 'import socket; socket.socket(socket.AF_UNIX).bind("x.sock")')
    # The remote's own authorized_keys: the file that lets the deploy in.
    echo 'remote authorized_keys' > "$fix/rhome/.ssh/authorized_keys"
    # What an upload that ran out of disk left behind on the remote.
    head -c 3072 /dev/zero > "$fix/rhome/.kiss/history.db.incoming"
    # The scp stub copies nothing, so the remote half of the copy is put where
    # rsorcar's scp would have put it.
    cp "$REPO_ROOT/scripts/install-ssh-identity.sh" "$fix/rhome/.kiss/"

    # ssh stub: answers each probe rsorcar sends a healthy deploy's answer.
    cat > "$fix/bin/ssh" <<EOF
#!/bin/bash
printf '%s\n' "\$*" >> "$fix/ssh-args.txt"
while [[ "\${1:-}" == -* ]]; do
    if [[ "\$1" == -o ]]; then shift 2; else shift; fi
done
shift  # the user@host target
cmd="\$*"
case "\$cmd" in
    'echo ok') echo ok ;;
    *'printf %s "\$HOME"'*) printf '%s' "$fix/rhome" ;;
    'python3 - "\$HOME/.kiss"'*) HOME="$fix/rhome" bash -c "\$cmd" ;;   # legacy database-name probe and rename (fed legacy_task_db.py)
    'python3 - '*) cat >/dev/null; echo 0 ;;                  # running-task probe
    *'keys/machine.sig.pub'*) PATH="$fix/rbin:\$PATH" HOME="$fix/rhome" bash -c "\$cmd" ;;   # step 1d's question about the machine keys, run for real
    REMOTE_DIR=*)                               # the remote install (steps 5-7): keep the shipped password as remote_config.py does
        cat >/dev/null
        pw="\$(printf '%s\n' "\$cmd" | sed -n "s/.*PASSWORD='\([^']*\)'.*/\1/p" | head -1)"
        printf '{"remote_password": "%s"}\n' "\$pw" > "$fix/rhome/.kiss/config.json"
        echo "SORCAR_PUBLIC_URL=$FAKE_URL" ;;
    *'.kiss/.dev-install'*)                     # --customer: the ssh check, which looks for a developer's install, for real
        [[ -z "\${FAKE_SSH_DOWN:-}" ]] || exit 255
        HOME="$fix/rhome" bash -c "\$cmd" ;;
    *KISS-Sorcar-Linux.run*) TMPDIR="$fix/rtmp" HOME="$fix/rhome" bash -c "\$cmd" ;;   # --customer: receive the installer and run it, for real
    'cat "\$HOME/.kiss/remote-url.json"'*)       # --customer: the addresses the web app published (and an ssh that fails after it)
        HOME="$fix/rhome" bash -c "\$cmd"; exit "\${FAKE_URL_READ_RC:-0}" ;;
    *remote-url.json*) echo "$FAKE_URL" ;;
    *'config.json'*) HOME="$fix/rhome" bash -c "\$cmd" ;;   # step 9's password re-read, run for real
    *'git log -1'*) printf 'abc123 fake commit\n0\n' ;;
    *'url.https://github.com/.insteadOf'*) bash -c "\$cmd" ;;   # step 8's rewrite, run for real (test 1d)
    *install-ssh-identity.sh*) HOME="$fix/rhome" bash -c "\$cmd" ;;   # the real remote half, fed the tar stream
    'bash -s'|*' bash -s')                      # a helper fed on standard input (steps 1a, 1c and 4): run it
        script="\$(cat)"
        printf '%s\n' "\$script" >> "$fix/bash-s-stdin.txt"
        if [[ -n "\${FAKE_PREREQS_FAIL:-}" ]] && grep -q install-remote-prereqs.sh <<< "\$script"; then
            echo "[ERR]  fakehost is missing git (fake failure)" >&2; exit 1
        fi
        # The variables rsorcar puts before ``bash -s`` (NEED_BYTES=...) are
        # assignments for the remote shell; HOME is the fake remote's.
        HOME="$fix/rhome" bash -c "\$cmd" <<< "\$script" ;;
    *) [ -t 0 ] || cat >/dev/null; exit 0 ;;
esac
EOF
    # scp stub: copies nothing, records what rsorcar asked it to copy, and
    # keeps the key store it is handed where a test can read it.
    cat > "$fix/bin/scp" <<SCP
#!/bin/bash
while [[ "\${1:-}" == -* ]]; do shift; done
printf '%s\n' "\$*" >> "$fix/scp-args.txt"
[[ "\$1" != */api_keys.env ]] || cp "\$1" "$fix/shipped-keys.env"
exit 0
SCP
    printf '#!/bin/bash\nprintf "%%s\\n" "$*" >> "%s/curl-args.txt"\nprintf 200\n' "$fix" > "$fix/bin/curl"
    # ssh-add stub: an agent with keys (0), unless the test says otherwise
    # (1: an agent without keys, 2: no agent), as the real one answers -l.
    printf '#!/bin/bash\nexit "${FAKE_SSH_ADD_RC:-0}"\n' > "$fix/bin/ssh-add"
    chmod +x "$fix/bin/"*
}

# $1: fixture dir, $2: the rsorcar to run, the rest: its options
run_rsorcar() {
    local fix="$1" rsorcar="$2"
    HOME="$fix/home" KISS_HOME='' PATH="$fix/bin:$PATH" \
    SORCAR_NO_BROWSER=1 SORCAR_SKIP_GITHUB_AUTH="${SORCAR_SKIP_GITHUB_AUTH:-1}" \
    SORCAR_PASSWORD="$FAKE_PW" \
        bash "$rsorcar" "${@:3}" user@fakehost 2>&1
}

# Seal $2 as the key store of the KISS home $1, as the kiss-web daemon does:
# api_keys.env becomes the loader and bin/kiss-keys prints the text.  The seal
# needs the project's Python: pytest hands over its own, a run by hand takes
# the checkout's.
seal_keys() {
    chmod 700 "$1"
    PYTHONPATH="$REPO_ROOT/src" "${KISS_TEST_PYTHON:-$REPO_ROOT/.venv/bin/python}" -c \
        'import sys; from pathlib import Path; from kiss.core import key_store; key_store.write(Path(sys.argv[1]), sys.argv[2])' \
        "$1" "$2" || fail "could not seal the key store of $1 (set KISS_TEST_PYTHON to the project's Python)"
}

# --- Test 0: a remote still holding ~/.kiss/sorcar.db gets it renamed ---------
make_env "$WORK/legacy"
populate_checkout "$WORK/legacy/checkout" 0 "$WORK/legacy"
echo 'rows' > "$WORK/legacy/rhome/.kiss/sorcar.db"
echo 'pages' > "$WORK/legacy/rhome/.kiss/sorcar.db-wal"
OUT=$(run_rsorcar "$WORK/legacy" "$WORK/legacy/checkout/rsorcar") || fail "rsorcar failed:
$OUT"
echo "$OUT" | grep -q "Renaming user@fakehost's ~/.kiss/sorcar.db to history.db" \
    || fail "the legacy database name on the remote was not renamed (or not reported):
$OUT"
[[ "$(cat "$WORK/legacy/rhome/.kiss/history.db")" == rows && "$(cat "$WORK/legacy/rhome/.kiss/history.db-wal")" == pages ]] \
    || fail "~/.kiss/sorcar.db and its WAL did not become history.db: $(ls -A "$WORK/legacy/rhome/.kiss")"
[[ -L "$WORK/legacy/rhome/.kiss/sorcar.db" && "$(readlink "$WORK/legacy/rhome/.kiss/sorcar.db")" == history.db ]] \
    || fail "the old name is not a symlink to history.db: $(ls -lA "$WORK/legacy/rhome/.kiss")"
[[ ! -e "$WORK/legacy/rhome/.kiss/sorcar.db-wal" ]] \
    || fail "the legacy WAL is still on the remote: $(ls -A "$WORK/legacy/rhome/.kiss")"
pass "a remote's ~/.kiss/sorcar.db (its pre-2026.10.2 name) is renamed to history.db"

# --- Test 0b: a history.db left by a version of spring 2026 does not hide sorcar.db
# The database was history.db until 2026-04-24, then sorcar.db, then history.db
# again: a remote from those weeks has both, and the stale one must be set
# aside (kept) for the real one to take its name.
make_env "$WORK/stale"
populate_checkout "$WORK/stale/checkout" 0 "$WORK/stale"
python3 - "$WORK/stale/rhome/.kiss/history.db" <<'PY'
import sqlite3, sys
con = sqlite3.connect(sys.argv[1])
con.executescript("""
    CREATE TABLE task_history (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL NOT NULL,
        task TEXT NOT NULL, has_events INTEGER DEFAULT 0, result TEXT DEFAULT '', chat_id TEXT DEFAULT '');
    INSERT INTO task_history (timestamp, task) VALUES (1.0, 'march 2026');
""")
con.commit()
con.close()
PY
echo 'rows' > "$WORK/stale/rhome/.kiss/sorcar.db"
echo 'pages' > "$WORK/stale/rhome/.kiss/sorcar.db-wal"
OUT=$(run_rsorcar "$WORK/stale" "$WORK/stale/checkout/rsorcar") || fail "rsorcar failed:
$OUT"
echo "$OUT" | grep -q "Renaming user@fakehost's ~/.kiss/sorcar.db to history.db" \
    || fail "sorcar.db beside a stale history.db was not renamed (or not reported):
$OUT"
echo "$OUT" | grep -q "history.db is a leftover from before 2026-04-24; kept as history.db.stale-" \
    || fail "the stale history.db was not reported as set aside:
$OUT"
[[ "$(cat "$WORK/stale/rhome/.kiss/history.db")" == rows && "$(cat "$WORK/stale/rhome/.kiss/history.db-wal")" == pages ]] \
    || fail "sorcar.db and its WAL did not become history.db: $(ls -A "$WORK/stale/rhome/.kiss")"
[[ -L "$WORK/stale/rhome/.kiss/sorcar.db" && "$(readlink "$WORK/stale/rhome/.kiss/sorcar.db")" == history.db ]] \
    || fail "the old name is not a symlink to history.db: $(ls -lA "$WORK/stale/rhome/.kiss")"
STALE=("$WORK/stale/rhome/.kiss"/history.db.stale-*)
[[ ${#STALE[@]} -eq 1 && "$(python3 -c 'import sqlite3,sys; print(sqlite3.connect(sys.argv[1]).execute("SELECT task FROM task_history").fetchone()[0])' "${STALE[0]}")" == "march 2026" ]] \
    || fail "the stale history.db was not kept intact: $(ls -A "$WORK/stale/rhome/.kiss")"
pass "a stale history.db from spring 2026 on the remote is set aside and sorcar.db takes its name"

# --- Test 1: a healthy deploy runs to its end and installs nothing here ------
make_env "$WORK/ok"
populate_checkout "$WORK/ok/checkout" 0 "$WORK/ok"
OUT=$(run_rsorcar "$WORK/ok" "$WORK/ok/checkout/rsorcar") || fail "rsorcar failed:
$OUT"
finished || fail "rsorcar did not run to its end:
$OUT"
[[ ! -f "$WORK/ok/install-marker.txt" ]] \
    || fail "rsorcar ran install.sh on the local machine: $(cat "$WORK/ok/install-marker.txt")"
echo "$OUT" | grep -q "Checking whether a task is running" \
    && fail "the deploy probed the remote for running tasks before syncing:
$OUT"
pass "rsorcar deploys without installing anything on the local machine"

# Step 1d: a remote without machine keys has none to compare, and says so.
echo "$OUT" | grep -q "Checking that the machine keys of user@fakehost are its own" \
    || fail "the machine keys of the remote were not looked at:
$OUT"
echo "$OUT" | grep -q "Could not look for the machine keys\|has the same machine keys\|has the machine keys of\|its machine keys are those" \
    && fail "a remote without machine keys was not passed quietly:
$OUT"
grep -q "KEY_ORDER=''" "$WORK/ok/ssh-args.txt" \
    || fail "the remote install was given a word about the keys that nobody said: $(grep REMOTE_DIR= "$WORK/ok/ssh-args.txt")"
pass "a remote without machine keys passes the key check, and the remote install is told nothing about keys"

# Step 2, by default: the private key stays home, the agent is forwarded.
RSSH="$WORK/ok/rhome/.ssh"
echo "$OUT" | grep -q "Leaving ~/.ssh/ here (SORCAR_SKIP_SSH_COPY=1)" \
    || fail "the default deploy did not say it leaves ~/.ssh/ here:
$OUT"
echo "$OUT" | grep -q "The ssh agent here has keys to forward (ssh-add -l)" \
    || fail "the ssh agent was not checked (or not reported):
$OUT"
echo "$OUT" | grep -q "No ssh agent with a key here" && fail "a warning about the agent although ssh-add found keys:
$OUT"
echo "$OUT" | grep -q "Copying ~/.ssh/ to" && fail "the ssh copy ran although SORCAR_SKIP_SSH_COPY defaults to 1:
$OUT"
[[ ! -e "$RSSH/id_test" && ! -e "$RSSH/id_test.pub" ]] \
    || fail "the ssh key reached the remote ~/.ssh by default: $(ls -A "$RSSH")"
[[ "$(cat "$RSSH/authorized_keys")" == "remote authorized_keys" ]] \
    || fail "the remote's authorized_keys was touched: $(cat "$RSSH/authorized_keys")"
grep -q 'install-ssh-identity.sh' "$WORK/ok/scp-args.txt" \
    && fail "the ssh identity installer was shipped although nothing is copied: $(cat "$WORK/ok/scp-args.txt")"
grep -qx 'SORCAR_SKIP_SSH_COPY=1' "$WORK/ok/sync-repo-env.txt" \
    || fail "sync-repo.sh was not told to forward the agent: $(cat "$WORK/ok/sync-repo-env.txt")"
echo "$OUT" | grep -q "pushes as ksenxx over ssh through a forwarded agent only (ssh -A)" \
    || fail "the summary does not say how the remote reaches GitHub without a key:
$OUT"
pass "by default the private ssh keys stay here: nothing lands in the remote ~/.ssh, the sync is told to forward the agent"

echo "$OUT" | grep -q "Copying API keys (1 exported variables) to user@fakehost" \
    || fail "this machine's keys were not copied to a remote without any:
$OUT"
grep -qE '/api_keys\.env user@fakehost:\.kiss/$' "$WORK/ok/scp-args.txt" \
    || fail "api_keys.env was never handed to scp: $(cat "$WORK/ok/scp-args.txt")"
echo "$OUT" | grep -q "already has API keys (" && fail "a remote without keys was reported as having some:
$OUT"
pass "a remote without API keys gets this machine's"

grep -q "install-remote-prereqs.sh" "$WORK/ok/bash-s-stdin.txt" \
    || fail "scripts/install-remote-prereqs.sh was never fed to the remote's bash -s"
echo "$OUT" | grep -q "The tools the deploy needs are all installed" \
    || fail "the prerequisite check did not run (or did not report) on the remote:
$OUT"
PREREQ_LINE=$(echo "$OUT" | grep -n "Checking that git, curl, tar, python3 and ssh are installed" | cut -d: -f1 | head -1)
SSH_LINE=$(echo "$OUT" | grep -n "Leaving ~/.ssh/ here" | cut -d: -f1 | head -1)
SYNC_LINE=$(echo "$OUT" | grep -n "through origin (branch" | cut -d: -f1 | head -1)
[[ -n "$PREREQ_LINE" && -n "$SSH_LINE" && -n "$SYNC_LINE" ]] \
    || fail "a step is missing from the output (lines $PREREQ_LINE / $SSH_LINE / $SYNC_LINE)"
# The database-name probe runs python3 on the remote and the ~/.ssh copy runs
# tar there, so the install must come before both, not only before the sync:
# the prerequisite script is the first thing the ssh stub is fed.
PREREQ_SSH=$(grep -n "bash -s" "$WORK/ok/ssh-args.txt" | cut -d: -f1 | head -1)
PROBE_SSH=$(grep -n 'python3 - "$HOME/.kiss"' "$WORK/ok/ssh-args.txt" | cut -d: -f1 | head -1)
[[ -n "$PREREQ_SSH" && -n "$PROBE_SSH" && "$PREREQ_SSH" -lt "$PROBE_SSH" ]] \
    || fail "the prerequisite install does not run before the database probe (ssh calls $PREREQ_SSH / $PROBE_SSH)"
[[ "$PREREQ_LINE" -lt "$SSH_LINE" && "$PREREQ_LINE" -lt "$SYNC_LINE" ]] \
    || fail "the prerequisite install does not run first on the remote (lines $PREREQ_LINE / $SSH_LINE / $SYNC_LINE)"
pass "git and the other tools are checked/installed first on the remote: before the database probe, the ssh copy and the git sync"

grep -q "check-remote-disk-space.sh" "$WORK/ok/bash-s-stdin.txt" \
    || fail "scripts/check-remote-disk-space.sh was never fed to the remote's bash -s"
echo "$OUT" | grep -q "INFO.*free in $WORK/ok/rhome on .*the deploy needs about" \
    || fail "the room check did not run (or did not report) on the remote:
$OUT"
DISK_LINE=$(echo "$OUT" | grep -n "Checking that user@fakehost has room for the deploy" | cut -d: -f1 | head -1)
[[ -n "$DISK_LINE" && "$TASK_LINE" -lt "$DISK_LINE" && "$DISK_LINE" -lt "$SSH_LINE" && "$DISK_LINE" -lt "$SYNC_LINE" ]] \
    || fail "the room check does not run after the task probe and before the ssh copy and the sync (lines $TASK_LINE / $DISK_LINE / $SSH_LINE / $SYNC_LINE)"
echo "$OUT" | grep -q "Removed ~/.kiss/history.db.incoming (3.0 KiB)" \
    || fail "the stale history.db.incoming on the remote was not removed (or not reported):
$OUT"
[[ ! -e "$WORK/ok/rhome/.kiss/history.db.incoming" ]] || fail "the stale history.db.incoming is still on the remote"
pass "the room check runs on the remote before anything of size travels, and removes a stale upload"

grep -qx 'user@fakehost' "$WORK/ok/sync-memory-args.txt" 2>/dev/null \
    || fail "scripts/sync-memory.sh was not run with the target: $(cat "$WORK/ok/sync-memory-args.txt" 2>/dev/null)"
DB_SYNC_LINE=$(echo "$OUT" | grep -n "Syncing the task database with user@fakehost" | cut -d: -f1 | head -1)
MEM_SYNC_LINE=$(echo "$OUT" | grep -n "Syncing the agent's memory with user@fakehost" | cut -d: -f1 | head -1)
INSTALL_LINE=$(echo "$OUT" | grep -n "Installing KISS Sorcar on user@fakehost" | cut -d: -f1 | head -1)
[[ -n "$DB_SYNC_LINE" && -n "$MEM_SYNC_LINE" && -n "$INSTALL_LINE" ]] \
    || fail "a sync step is missing from the output (lines $DB_SYNC_LINE / $MEM_SYNC_LINE / $INSTALL_LINE)"
[[ "$DB_SYNC_LINE" -lt "$MEM_SYNC_LINE" && "$MEM_SYNC_LINE" -lt "$INSTALL_LINE" ]] \
    || fail "the memory sync does not run after the task database sync and before the remote install (lines $DB_SYNC_LINE / $MEM_SYNC_LINE / $INSTALL_LINE)"
pass "the agent's memory is synced with the remote, after the task database and before the remote install"

grep -qx 'user@fakehost' "$WORK/ok/sync-notes-args.txt" 2>/dev/null \
    || fail "src/kiss/scripts/sync_kiss_notes.py was not run with the target: $(cat "$WORK/ok/sync-notes-args.txt" 2>/dev/null)"
NOTES_SYNC_LINE=$(echo "$OUT" | grep -n "Syncing the autorouter's notes with user@fakehost" | cut -d: -f1 | head -1)
[[ -n "$NOTES_SYNC_LINE" && "$MEM_SYNC_LINE" -lt "$NOTES_SYNC_LINE" && "$NOTES_SYNC_LINE" -lt "$INSTALL_LINE" ]] \
    || fail "the notes sync does not run after the memory sync and before the remote install (lines $MEM_SYNC_LINE / $NOTES_SYNC_LINE / $INSTALL_LINE)"
pass "the autorouter's notes are synced with the remote, after the memory and before the remote install"

URL_LINE=$(echo "$OUT" | grep -n "URL:.*$FAKE_URL" | cut -d: -f1 | head -1)
DONE_LINE=$(echo "$OUT" | grep -n "Done\.$" | cut -d: -f1 | head -1)
[[ -n "$URL_LINE" ]] || fail "deploy summary (URL) missing from output"
echo "$OUT" | grep -q "Password:.*$FAKE_PW" || fail "deploy summary (password) missing"
[[ -n "$DONE_LINE" && "$URL_LINE" -lt "$DONE_LINE" ]] \
    || fail "rsorcar did not end right after the deploy summary"
pass "the deploy summary is the last thing before Done."

# --- Test 1b: SORCAR_SKIP_SSH_COPY=0 copies the ssh identity ------------------
make_env "$WORK/sshcopy"
populate_checkout "$WORK/sshcopy/checkout" 0 "$WORK/sshcopy"
OUT=$(SORCAR_SKIP_SSH_COPY=0 run_rsorcar "$WORK/sshcopy" "$WORK/sshcopy/checkout/rsorcar") || fail "rsorcar failed with the ssh copy on:
$OUT"
echo "$OUT" | grep -q "Leaving ~/.ssh/ here" && fail "the key stayed home although SORCAR_SKIP_SSH_COPY=0:
$OUT"
RSSH="$WORK/sshcopy/rhome/.ssh"
[[ "$(cat "$RSSH/id_test")" == "local private key" ]] || fail "the ssh key did not reach the remote ~/.ssh"
[[ "$(cat "$RSSH/id_test.pub")" == "local public key" ]] || fail "the public key did not reach the remote ~/.ssh"
[[ "$(cat "$RSSH/authorized_keys")" == "remote authorized_keys" ]] \
    || fail "the remote's authorized_keys was overwritten: $(cat "$RSSH/authorized_keys")"
[[ ! -e "$RSSH/.DS_Store" && ! -e "$RSSH/agent" ]] \
    || fail "excluded files were copied: $(ls -A "$RSSH")"
[[ -z "$(find "$WORK/sshcopy/rhome/.kiss" -maxdepth 1 -name 'ssh-replaced-*')" ]] \
    || fail "a backup directory was created although nothing was replaced"
echo "$OUT" | grep -q "SSH identity copied to $WORK/sshcopy/rhome/.ssh (2 files)" \
    || fail "the ssh copy was not reported with its file count:
$OUT"
grep -qx 'SORCAR_SKIP_SSH_COPY=0' "$WORK/sshcopy/sync-repo-env.txt" \
    || fail "sync-repo.sh was not told the key is on the remote: $(cat "$WORK/sshcopy/sync-repo-env.txt")"
echo "$OUT" | grep -q "pushes as ksenxx over ssh (this machine's key)" \
    || fail "the summary does not say the remote pushes with the copied key:
$OUT"
pass "SORCAR_SKIP_SSH_COPY=0: the ssh identity travels as a tar stream, authorized_keys and excluded files stay put"

# --- Test 1c: no ssh agent here is a warning, and the deploy goes on --------------
make_env "$WORK/noagent"
populate_checkout "$WORK/noagent/checkout" 0 "$WORK/noagent"
OUT=$(FAKE_SSH_ADD_RC=2 run_rsorcar "$WORK/noagent" "$WORK/noagent/checkout/rsorcar") || fail "rsorcar failed without an ssh agent:
$OUT"
echo "$OUT" | grep -q "WARN.*No ssh agent with a key here (ssh-add -l): user@fakehost can reach GitHub over ssh only with a key or token of its own" \
    || fail "a machine without an ssh agent was not warned:
$OUT"
echo "$OUT" | grep -q "set SORCAR_SKIP_SSH_COPY=0 to copy ~/.ssh/" \
    || fail "the warning does not name the switch that copies the key instead:
$OUT"
[[ ! -e "$WORK/noagent/rhome/.ssh/id_test" ]] || fail "the key was copied although only a warning was due"
finished || fail "the deploy did not finish without an ssh agent"
pass "no ssh agent with a key here is a warning that names the switch, not a failed deploy"

# --- Test 1d: once the GitHub token is on the keyless remote, git goes over https
# Step 8 runs for real up to the stubs: the collect stub hands one account to
# the ssh stub, and the deployed checkout's git@github.com: URLs are pointed
# at https://github.com/, which that token can authenticate.
make_env "$WORK/ghtoken"
populate_checkout "$WORK/ghtoken/checkout" 0 "$WORK/ghtoken"
# The ssh stub runs the git config command for real (its ``cd`` names the
# fake remote home), against a repository standing in for the deployment.
git -C "$WORK/ghtoken/rhome" init -q checkout
OUT=$(SORCAR_SKIP_GITHUB_AUTH=0 run_rsorcar "$WORK/ghtoken" "$WORK/ghtoken/checkout/rsorcar") || fail "rsorcar failed with the GitHub token copied:
$OUT"
REWRITES="$(git -C "$WORK/ghtoken/rhome/checkout" config --get-all url.https://github.com/.insteadOf | tr '\n' ' ')"
[[ "$REWRITES" == "git@github.com: ssh://git@github.com/ " ]] \
    || fail "the deployed checkout was not pointed at https after the token install (rewrites: '$REWRITES')"
echo "$OUT" | grep -q "reaches GitHub over https with this token (no ssh key there)" \
    || fail "the https rewrite was not reported:
$OUT"
echo "$OUT" | grep -q "pushes as ksenxx over https (gh token)" \
    || fail "the summary does not say the remote pushes over https:
$OUT"
# A second deploy replaces the two values rather than adding two more.
OUT=$(SORCAR_SKIP_GITHUB_AUTH=0 run_rsorcar "$WORK/ghtoken" "$WORK/ghtoken/checkout/rsorcar") || fail "the second deploy failed:
$OUT"
REWRITES="$(git -C "$WORK/ghtoken/rhome/checkout" config --get-all url.https://github.com/.insteadOf | tr '\n' ' ')"
[[ "$REWRITES" == "git@github.com: ssh://git@github.com/ " ]] \
    || fail "a second deploy piled up rewrites: '$REWRITES'"
pass "a keyless remote that got the GitHub token has its checkout's ssh URLs (both spellings) pointed at https, once"

# ... and a remote that got the key keeps git over ssh: no rewrite.
make_env "$WORK/ghtokenkey"
populate_checkout "$WORK/ghtokenkey/checkout" 0 "$WORK/ghtokenkey"
OUT=$(SORCAR_SKIP_GITHUB_AUTH=0 SORCAR_SKIP_SSH_COPY=0 run_rsorcar "$WORK/ghtokenkey" "$WORK/ghtokenkey/checkout/rsorcar") || fail "rsorcar failed with the token and the key copied:
$OUT"
grep -q "insteadOf" "$WORK/ghtokenkey/ssh-args.txt" \
    && fail "the checkout was pointed at https although the key was copied: $(grep insteadOf "$WORK/ghtokenkey/ssh-args.txt")"
echo "$OUT" | grep -q "pushes as ksenxx over ssh (this machine's key)" \
    || fail "the summary does not say the remote pushes over ssh with the key:
$OUT"
pass "a remote that got the key keeps git over ssh when the token arrives"

# --- Test 2: from a linked worktree, the MAIN repo is what gets deployed ------
make_env "$WORK/wt"
populate_checkout "$WORK/wt/main" 0 "$WORK/wt"
git -C "$WORK/wt/main" init -q -b main
git -C "$WORK/wt/main" config user.email "test@test.com"
git -C "$WORK/wt/main" config user.name "Test"
git -C "$WORK/wt/main" add -A
git -C "$WORK/wt/main" commit -q -m "initial"
git -C "$WORK/wt/main" tag main      # a tag of the branch's name must not rename it
git -C "$WORK/wt/main" worktree add -q "$WORK/wt/linked" -b kiss/wt-test
OUT=$(run_rsorcar "$WORK/wt" "$WORK/wt/linked/rsorcar") || fail "rsorcar failed from a worktree:
$OUT"
finished || fail "the deploy from a worktree did not run to its end:
$OUT"
echo "$OUT" | grep -q "deploying $WORK/wt/main -> user@fakehost" \
    || fail "the deploy from a worktree did not deploy the main repository:
$OUT"
grep -qx 'branch=main' "$WORK/wt/sync-repo-env.txt" \
    || fail "the main repository's branch was not deployed: $(cat "$WORK/wt/sync-repo-env.txt")"
[[ ! -f "$WORK/wt/install-marker.txt" ]] \
    || fail "the deploy from a worktree ran install.sh locally: $(cat "$WORK/wt/install-marker.txt")"
pass "from a linked worktree, the main repository is deployed and nothing is installed here"

# --- Test 4: a remote where git cannot be installed stops the deploy ---------
# Before the sync, which is git from its first command, and before anything
# else is shipped.
make_env "$WORK/nogit"
populate_checkout "$WORK/nogit/checkout" 0 "$WORK/nogit"
if OUT=$(FAKE_PREREQS_FAIL=1 run_rsorcar "$WORK/nogit" "$WORK/nogit/checkout/rsorcar"); then
    fail "rsorcar went on although git could not be installed on the remote"
fi
echo "$OUT" | grep -q "Could not install the tools the deploy needs on user@fakehost" \
    || fail "no clear error message when the remote's tools cannot be installed:
$OUT"
echo "$OUT" | grep -q "through origin (branch" \
    && fail "the git sync was attempted although git could not be installed"
finished && fail "the deploy went on although it had stopped"
pass "a remote where git cannot be installed stops the deploy before the git sync"

# --- Test 5: a remote without room stops the deploy ---------------------------
# No disk holds a million gigabytes, so the real check fails against this
# machine's own filesystem; the deploy must stop before the ~/.ssh copy, the
# sync and the install.
# The task database here is the pair the web app works on and the archive of
# old chats beside it, each file with a -wal: a remote that has none of it
# yet gets it all, the pair as a snapshot and the archive as the rows of the
# next sync.  651289 bytes of them.
make_env "$WORK/full"
populate_checkout "$WORK/full/checkout" 0 "$WORK/full"
head -c 1000 /dev/zero > "$WORK/full/home/.kiss/history.db"
head -c 200 /dev/zero > "$WORK/full/home/.kiss/history.db-wal"
head -c 30 /dev/zero > "$WORK/full/home/.kiss/events.db"
head -c 4 /dev/zero > "$WORK/full/home/.kiss/events.db-wal"
head -c 50000 /dev/zero > "$WORK/full/home/.kiss/history.old.db"
head -c 50 /dev/zero > "$WORK/full/home/.kiss/history.old.db-wal"
head -c 600000 /dev/zero > "$WORK/full/home/.kiss/events.old.db"
head -c 5 /dev/zero > "$WORK/full/home/.kiss/events.old.db-wal"
if OUT=$(SORCAR_DISK_HEADROOM_GB=1000000 run_rsorcar "$WORK/full" "$WORK/full/checkout/rsorcar"); then
    fail "rsorcar went on although the remote has no room for the deploy"
fi
echo "$OUT" | grep -q "Not enough room on .*the deploy needs about 976.6 TiB" \
    || fail "the room check did not explain the shortfall:
$OUT"
grep -q " DB_BYTES=651289 " "$WORK/full/ssh-args.txt" \
    || fail "the task database was not measured as its four files with their -wal files (651289 bytes): $(grep -o 'DB_BYTES=[0-9]*' "$WORK/full/ssh-args.txt")"
echo "$OUT" | grep -q "user@fakehost does not have room for the deploy" \
    || fail "no clear error message when the remote has no room:
$OUT"
echo "$OUT" | grep -qE "Copying ~/.ssh/ to|Leaving ~/.ssh/ here" && fail "step 2 ran although the remote has no room"
echo "$OUT" | grep -q "through origin (branch" && fail "the git sync was attempted although the remote has no room"
finished && fail "the deploy went on although it had stopped"
pass "a remote without room for the deploy stops it before anything of size travels"

# --- Test 6: SORCAR_SKIP_DISK_CHECK=1 deploys anyway ----------------------------
make_env "$WORK/skip"
populate_checkout "$WORK/skip/checkout" 0 "$WORK/skip"
OUT=$(SORCAR_DISK_HEADROOM_GB=1000000 SORCAR_SKIP_DISK_CHECK=1 \
      run_rsorcar "$WORK/skip" "$WORK/skip/checkout/rsorcar") || fail "rsorcar failed with the room check skipped:
$OUT"
echo "$OUT" | grep -q "has room for the deploy" && fail "the room check ran although SORCAR_SKIP_DISK_CHECK=1"
finished || fail "the deploy did not finish with the room check skipped"
pass "SORCAR_SKIP_DISK_CHECK=1 skips the room check"

# --- Test 7: a headroom that is not a number is refused -------------------------
if OUT=$(SORCAR_DISK_HEADROOM_GB=lots run_rsorcar "$WORK/skip" "$WORK/skip/checkout/rsorcar"); then
    fail "SORCAR_DISK_HEADROOM_GB=lots was accepted"
fi
echo "$OUT" | grep -q "SORCAR_DISK_HEADROOM_GB must be a whole number of gigabytes, got 'lots'" \
    || fail "no clear error for a bad SORCAR_DISK_HEADROOM_GB:
$OUT"
pass "a SORCAR_DISK_HEADROOM_GB that is not a number is refused"

# --- Test 8: a remote that already has API keys keeps them ----------------------
# Its ~/.kiss/api_keys.env holds a key, so this machine's keys are not copied
# (neither the distilled file nor the rc file), while the helpers still travel
# and ~/.bashrc is still wired to the remote's own key store.
make_env "$WORK/haskeys"
populate_checkout "$WORK/haskeys/checkout" 0 "$WORK/haskeys"
echo 'export REMOTE_API_KEY=r' > "$WORK/haskeys/rhome/.kiss/api_keys.env"
echo 'export LOCAL_RC_TOKEN=t' > "$WORK/haskeys/home/.zshrc"
OUT=$(run_rsorcar "$WORK/haskeys" "$WORK/haskeys/checkout/rsorcar") || fail "rsorcar failed against a remote with keys:
$OUT"
echo "$OUT" | grep -q "user@fakehost already has API keys (1 found)" \
    || fail "the remote's existing keys were not reported:
$OUT"
echo "$OUT" | grep -q "Copying API keys" && fail "this machine's keys were copied although the remote has its own"
grep -qE 'api_keys\.env|\.zshrc' "$WORK/haskeys/scp-args.txt" \
    && fail "a key file was handed to scp although the remote has its own keys: $(cat "$WORK/haskeys/scp-args.txt")"
grep -q 'remote_config.py' "$WORK/haskeys/scp-args.txt" \
    || fail "the remote helpers were not shipped: $(cat "$WORK/haskeys/scp-args.txt")"
echo "$OUT" | grep -q "API keys installed (~/.kiss/api_keys.env, sourced from ~/.bashrc)" \
    || fail "install-api-keys.sh did not run for the remote's own keys:
$OUT"
[[ "$(cat "$WORK/haskeys/rhome/.kiss/api_keys.env")" == "export REMOTE_API_KEY=r" ]] \
    || fail "the remote's key store was changed: $(cat "$WORK/haskeys/rhome/.kiss/api_keys.env")"
finished || fail "the deploy did not finish"
pass "a remote that already has API keys keeps them; this machine's are not copied"

# --- Test 8b: ... also once its daemon has sealed them --------------------------
# The remote's api_keys.env is then the loader, which holds no key: the probe
# counts what the remote's own bin/kiss-keys prints.
make_env "$WORK/hassealed"
populate_checkout "$WORK/hassealed/checkout" 0 "$WORK/hassealed"
seal_keys "$WORK/hassealed/rhome/.kiss" $'export REMOTE_API_KEY=r\nexport REMOTE_TOKEN=t'
OUT=$(run_rsorcar "$WORK/hassealed" "$WORK/hassealed/checkout/rsorcar") || fail "rsorcar failed against a remote with sealed keys:
$OUT"
echo "$OUT" | grep -q "user@fakehost already has API keys (2 found)" \
    || fail "the remote's sealed keys were not found:
$OUT"
echo "$OUT" | grep -q "Copying API keys" && fail "this machine's keys were copied over the remote's sealed ones"
finished || fail "the deploy did not finish"
pass "a remote whose daemon has sealed its API keys keeps them; this machine's are not copied"

# --- Test 8c: ... and when the remote cannot print what it has sealed ------------
# The program that prints the sealed keys is gone (as it is in effect when the
# Python environment it runs was removed).  The remote still has a key store
# of its own: nothing is copied, and the deploy goes on to the install, which
# is what repairs such a remote.
rm "$WORK/hassealed/rhome/.kiss/bin/kiss-keys"
: > "$WORK/hassealed/scp-args.txt"
OUT=$(run_rsorcar "$WORK/hassealed" "$WORK/hassealed/checkout/rsorcar") || fail "rsorcar stopped at a remote that cannot print its sealed keys:
$OUT"
echo "$OUT" | grep -q "user@fakehost keeps its API keys sealed and did not print them" \
    || fail "no warning for a remote that cannot print its sealed keys:
$OUT"
echo "$OUT" | grep -qF "the keys sealed in $WORK/hassealed/rhome/.kiss/api_keys.env.kpq were not printed" \
    || fail "the remote's own reason was not shown:
$OUT"
echo "$OUT" | grep -q "Copying API keys" && fail "this machine's keys were copied to a remote that keeps sealed ones"
grep -qE 'api_keys\.env|\.zshrc' "$WORK/hassealed/scp-args.txt" \
    && fail "a key file was handed to scp for a remote that keeps sealed keys: $(cat "$WORK/hassealed/scp-args.txt")"
finished || fail "the deploy did not finish"
pass "a remote that cannot print its sealed API keys keeps them, and the deploy goes on"

# --- Test 9: ... even when this machine has no keys at all ---------------------
# Local key discovery is skipped, so its "No API keys found" error cannot fire.
make_env "$WORK/nolocal"
populate_checkout "$WORK/nolocal/checkout" 0 "$WORK/nolocal"
echo 'export REMOTE_API_KEY=r' > "$WORK/nolocal/rhome/.kiss/api_keys.env"
rm "$WORK/nolocal/home/.kiss/api_keys.env"
OUT=$(run_rsorcar "$WORK/nolocal" "$WORK/nolocal/checkout/rsorcar") || fail "rsorcar failed from a machine without keys against a remote with keys:
$OUT"
echo "$OUT" | grep -q "already has API keys (1 found)" || fail "the remote's keys were not found:
$OUT"
finished || fail "the deploy did not finish"
pass "a machine without keys can re-deploy to a remote that has them"

# --- Test 10: a remote key store without any key does not count ------------------
# The file exists but holds no FOO_API_KEY= / FOO_TOKEN= line, so this
# machine's keys are copied as to a fresh remote.
make_env "$WORK/emptykeys"
populate_checkout "$WORK/emptykeys/checkout" 0 "$WORK/emptykeys"
cat > "$WORK/emptykeys/rhome/.kiss/api_keys.env" <<'KEYS'
# export REMOTE_API_KEY=deleted
note=API_KEY=
export REMOTE_API_KEY=
export QUOTED_API_KEY=''
export DQUOTED_API_KEY=""
export COMMENTED_API_KEY= # deleted
export NOT_A_KEY=1
KEYS
mkdir -p "$WORK/emptykeys/rhome/.config/fish"
printf "set -gx FISH_API_KEY ''\nset -gx FISH_TOKEN # deleted\n" > "$WORK/emptykeys/rhome/.config/fish/config.fish"
printf '[ -f "$HOME/.kiss/api_keys.env" ] && . "$HOME/.kiss/api_keys.env"\n' > "$WORK/emptykeys/rhome/.bashrc"
OUT=$(run_rsorcar "$WORK/emptykeys" "$WORK/emptykeys/checkout/rsorcar") || fail "rsorcar failed against a remote with an empty key store:
$OUT"
echo "$OUT" | grep -q "already has API keys (" && fail "a key store without keys counted as having some"
echo "$OUT" | grep -q "Copying API keys (1 exported variables) to user@fakehost" \
    || fail "this machine's keys were not copied to a remote whose key store holds no key:
$OUT"
grep -qE '/api_keys\.env user@fakehost:\.kiss/$' "$WORK/emptykeys/scp-args.txt" \
    || fail "api_keys.env was never handed to scp: $(cat "$WORK/emptykeys/scp-args.txt")"
pass "a remote key store that holds no key gets this machine's keys"

# --- Test 11: no keys anywhere is still an error ------------------------------------
make_env "$WORK/nokeys"
populate_checkout "$WORK/nokeys/checkout" 0 "$WORK/nokeys"
rm "$WORK/nokeys/home/.kiss/api_keys.env"
if OUT=$(run_rsorcar "$WORK/nokeys" "$WORK/nokeys/checkout/rsorcar"); then
    fail "rsorcar went on with no API keys on either machine"
fi
echo "$OUT" | grep -q "No API keys found — neither a ~/\*rc file with keys nor" \
    || fail "no clear error when neither machine has keys:
$OUT"
finished && fail "the deploy went on although it had stopped"
pass "no API keys on either machine stops the deploy"

# --- Test 12: keys living only in the remote's shell rc count too -------------------
# An install older than ~/.kiss/api_keys.env kept its keys as export lines
# in ~/.bashrc (or ``set -gx`` lines in fish's config), which the kiss-web
# daemon migrates into the store at startup; they must not be overwritten.
make_env "$WORK/rckeys"
populate_checkout "$WORK/rckeys/checkout" 0 "$WORK/rckeys"
printf 'export PATH=$PATH:/x\nexport REMOTE_API_KEY="r"\n' > "$WORK/rckeys/rhome/.bashrc"
mkdir -p "$WORK/rckeys/rhome/.config/fish"
printf 'set -gx REMOTE_TOKEN r\n' > "$WORK/rckeys/rhome/.config/fish/config.fish"
OUT=$(run_rsorcar "$WORK/rckeys" "$WORK/rckeys/checkout/rsorcar") || fail "rsorcar failed against a remote with rc keys:
$OUT"
echo "$OUT" | grep -q "already has API keys (2 found)" \
    || fail "keys in the remote's ~/.bashrc and fish config were not found:
$OUT"
echo "$OUT" | grep -q "Copying API keys" && fail "this machine's keys were copied over the remote's rc keys"
grep -q 'api_keys\.env' "$WORK/rckeys/scp-args.txt" \
    && fail "api_keys.env was handed to scp although the remote has rc keys: $(cat "$WORK/rckeys/scp-args.txt")"
finished || fail "the deploy did not finish"
pass "keys that live only in the remote's shell rc are kept; this machine's are not copied"

# --- Test 13: a key store the probe cannot read stops the deploy ------------------
# Unreadable is not the same as empty: the copy would overwrite keys nobody
# could see.  (root reads everything, so the case cannot be staged as root.)
if [[ "$(id -u)" != "0" ]]; then
    make_env "$WORK/unreadable"
    populate_checkout "$WORK/unreadable/checkout" 0 "$WORK/unreadable"
    echo 'export REMOTE_API_KEY=r' > "$WORK/unreadable/rhome/.kiss/api_keys.env"
    chmod 000 "$WORK/unreadable/rhome/.kiss/api_keys.env"
    if OUT=$(run_rsorcar "$WORK/unreadable" "$WORK/unreadable/checkout/rsorcar"); then
        fail "rsorcar went on although the remote's key store cannot be read"
    fi
    chmod 600 "$WORK/unreadable/rhome/.kiss/api_keys.env"
    echo "$OUT" | grep -q "Could not tell whether user@fakehost already has API keys" \
        || fail "no clear error for an unreadable remote key store:
$OUT"
    echo "$OUT" | grep -q "Copying API keys" && fail "this machine's keys were copied over an unreadable key store"
    if [[ -e "$WORK/unreadable/scp-args.txt" ]] && grep -q 'api_keys\.env' "$WORK/unreadable/scp-args.txt"; then
        fail "api_keys.env was handed to scp although the remote's key store is unreadable"
    fi
    finished && fail "the deploy went on although it had stopped"
    pass "a remote key store the probe cannot read stops the deploy"
fi

# --- Test 14: keys this machine keeps sealed are shipped --------------------------
# The kiss-web daemon here has sealed the store, so api_keys.env is the
# loader; a line written into that file since counts too, and beats the
# sealed value of its variable.  What travels is the plain file, as before.
make_env "$WORK/sealed"
populate_checkout "$WORK/sealed/checkout" 0 "$WORK/sealed"
seal_keys "$WORK/sealed/home/.kiss" $'export FAKE_API_KEY=sealed\nexport SEALED_TOKEN="s t"'
echo 'export FAKE_API_KEY=plain' >> "$WORK/sealed/home/.kiss/api_keys.env"
OUT=$(run_rsorcar "$WORK/sealed" "$WORK/sealed/checkout/rsorcar") || fail "rsorcar failed from a machine with a sealed key store:
$OUT"
echo "$OUT" | grep -q "Copying API keys (2 exported variables) to user@fakehost" \
    || fail "the keys sealed on this machine were not copied:
$OUT"
[[ "$(cat "$WORK/sealed/shipped-keys.env")" == $'export FAKE_API_KEY=plain\nexport SEALED_TOKEN="s t"' ]] \
    || fail "what was shipped is not the text of the sealed store: $(cat "$WORK/sealed/shipped-keys.env")"
finished || fail "the deploy did not finish"
pass "a key store sealed on this machine is shipped as the plain file, with the lines written beside the seal"

# --- Test 15: a sealed store that cannot be printed stops the deploy ---------------
# Its program is gone.  The rc file holds a key as well: shipped alone it
# would pass for this machine's keys, so no key file is copied at all.
make_env "$WORK/unprintable"
populate_checkout "$WORK/unprintable/checkout" 0 "$WORK/unprintable"
seal_keys "$WORK/unprintable/home/.kiss" 'export FAKE_API_KEY=sealed'
rm "$WORK/unprintable/home/.kiss/bin/kiss-keys"
echo 'export LOCAL_RC_TOKEN=t' > "$WORK/unprintable/home/.zshrc"
if OUT=$(run_rsorcar "$WORK/unprintable" "$WORK/unprintable/checkout/rsorcar"); then
    fail "rsorcar went on although this machine's sealed key store cannot be printed"
fi
{ echo "$OUT" | grep -qF "they are sealed in $WORK/unprintable/home/.kiss/api_keys.env.kpq" \
    && echo "$OUT" | grep -qF "Run 'uv run kiss-keys export' in $WORK/unprintable/checkout"; } \
    || fail "no clear error for a sealed key store that cannot be printed:
$OUT"
echo "$OUT" | grep -q "Copying API keys" && fail "keys were copied although the sealed store could not be printed"
if [[ -e "$WORK/unprintable/scp-args.txt" ]] && grep -qE 'api_keys\.env|\.zshrc' "$WORK/unprintable/scp-args.txt"; then
    fail "a key file was handed to scp although the sealed store could not be printed"
fi
finished && fail "the deploy went on although it had stopped"
# The sealed file alone is a store too: with the loader and the rc file gone
# the answer is the same one, not "No API keys found".
rm "$WORK/unprintable/home/.kiss/api_keys.env" "$WORK/unprintable/home/.zshrc"
if OUT=$(run_rsorcar "$WORK/unprintable" "$WORK/unprintable/checkout/rsorcar"); then
    fail "rsorcar went on although the sealed file is all this machine has"
fi
echo "$OUT" | grep -q "Could not read this machine's API keys" \
    || fail "a sealed file without its loader was not taken for a key store:
$OUT"
pass "a key store sealed on this machine that cannot be printed stops the deploy before a key file is copied"

# --- Test 16: a remote that holds another machine's keys (step 1d) -----------------
# The remote is another host (its uname says so) and has this machine's keys:
# one of the two was made from a copy of the other's disk, and its home does
# not say which.
make_env "$WORK/twin"
populate_checkout "$WORK/twin/checkout" 0 "$WORK/twin"
mkdir -p "$WORK/twin/home/.kiss/keys" "$WORK/twin/rhome/.kiss/keys" "$WORK/twin/rbin"
echo 'the public signing key of one machine' > "$WORK/twin/home/.kiss/keys/machine.sig.pub"
cp "$WORK/twin/home/.kiss/keys/machine.sig.pub" "$WORK/twin/rhome/.kiss/keys/"
printf '#!/bin/sh\necho clonehost.example.com\n' > "$WORK/twin/rbin/uname"
chmod +x "$WORK/twin/rbin/uname"
if OUT=$(run_rsorcar "$WORK/twin" "$WORK/twin/checkout/rsorcar"); then
    fail "rsorcar deployed to a remote with this machine's keys without being told which is the copy:
$OUT"
fi
echo "$OUT" | grep -q "user@fakehost has the same machine keys as this machine, and nothing on it says whose they are" \
    || fail "the deploy did not say whose keys the remote has:
$OUT"
echo "$OUT" | grep -q "SORCAR_RENEW_KEYS=1 if user@fakehost is the copy" \
    || fail "the deploy did not say how to go on:
$OUT"
grep -q "REMOTE_DIR=" "$WORK/twin/ssh-args.txt" \
    && fail "the remote install ran although the deploy had stopped"
[[ ! -e "$WORK/twin/sync-repo-env.txt" ]] || fail "the repository was synced although the deploy had stopped"
OUT=$(SORCAR_RENEW_KEYS=1 run_rsorcar "$WORK/twin" "$WORK/twin/checkout/rsorcar") \
    || fail "rsorcar failed with SORCAR_RENEW_KEYS=1:
$OUT"
finished || fail "rsorcar did not run to its end with SORCAR_RENEW_KEYS=1:
$OUT"
grep -q "KEY_ORDER='renew'" "$WORK/twin/ssh-args.txt" \
    || fail "the remote install was not told to renew the keys: $(grep REMOTE_DIR= "$WORK/twin/ssh-args.txt")"
echo "$OUT" | grep -q "Checking that the machine keys" \
    && fail "the keys were looked for although the deploy was told what to do with them:
$OUT"
: > "$WORK/twin/ssh-args.txt"
OUT=$(SORCAR_RENEW_KEYS=0 run_rsorcar "$WORK/twin" "$WORK/twin/checkout/rsorcar") \
    || fail "rsorcar failed with SORCAR_RENEW_KEYS=0:
$OUT"
grep -q "KEY_ORDER='keep'" "$WORK/twin/ssh-args.txt" \
    || fail "the remote install was not told to keep the keys: $(grep REMOTE_DIR= "$WORK/twin/ssh-args.txt")"
if OUT=$(SORCAR_RENEW_KEYS=yes run_rsorcar "$WORK/twin" "$WORK/twin/checkout/rsorcar"); then
    fail "SORCAR_RENEW_KEYS=yes was accepted"
fi
echo "$OUT" | grep -q "SORCAR_RENEW_KEYS must be 1" || fail "no clear error for SORCAR_RENEW_KEYS=yes:
$OUT"
pass "a remote on another host with this machine's keys stops the deploy until SORCAR_RENEW_KEYS says which is the copy"
# A home that names its own host has said it: the remote keeps its keys.
echo clonehost > "$WORK/twin/rhome/.kiss/keys.host"
: > "$WORK/twin/ssh-args.txt"
OUT=$(run_rsorcar "$WORK/twin" "$WORK/twin/checkout/rsorcar") \
    || fail "rsorcar failed against a remote whose keys.host names it:
$OUT"
finished || fail "rsorcar did not run to its end against a remote whose keys.host names it:
$OUT"
echo "$OUT" | grep -q "this machine has the machine keys of user@fakehost, which are its own (~/.kiss/keys.host there says so): this machine holds a copy" \
    || fail "the machine that shares the remote's keys was not named:
$OUT"
grep -q "KEY_ORDER=''" "$WORK/twin/ssh-args.txt" \
    || fail "the remote install was given a word about the keys that nobody said: $(grep REMOTE_DIR= "$WORK/twin/ssh-args.txt")"
pass "a remote whose keys.host names it keeps its keys: the deploy goes on and names the machine that shares them"
# A home that names this machine, which holds the keys, has said it as well:
# the remote is the copy, and gets new keys without a question.
python3 -c 'import socket; print(socket.gethostname())' > "$WORK/twin/rhome/.kiss/keys.host"
: > "$WORK/twin/ssh-args.txt"
OUT=$(run_rsorcar "$WORK/twin" "$WORK/twin/checkout/rsorcar") \
    || fail "rsorcar failed against a remote whose keys.host names this machine:
$OUT"
finished || fail "rsorcar did not run to its end against a remote whose keys.host names this machine:
$OUT"
echo "$OUT" | grep -q "this machine is that host and holds them: user@fakehost holds a copy and gets keys of its own" \
    || fail "the deploy did not say that the remote holds a copy of this machine's keys:
$OUT"
grep -q "KEY_ORDER='renew'" "$WORK/twin/ssh-args.txt" \
    || fail "the remote install was not told to renew the keys of a proven copy: $(grep REMOTE_DIR= "$WORK/twin/ssh-args.txt")"
pass "a remote whose keys.host names this machine, which holds the same keys, is a copy: the deploy gives it new keys unasked"
# A home that names a host nobody is found to be: a copy of that host's
# disk, or that host under a new name.  The deploy stops and asks.
echo elsewhere > "$WORK/twin/rhome/.kiss/keys.host"
: > "$WORK/twin/ssh-args.txt"
if OUT=$(run_rsorcar "$WORK/twin" "$WORK/twin/checkout/rsorcar"); then
    fail "rsorcar deployed to a remote whose keys.host names a host that was not found, without asking:
$OUT"
fi
echo "$OUT" | grep -q "user@fakehost is the host clonehost, and its machine keys are those of the host elsewhere" \
    || fail "the deploy did not say whose keys the remote's home names:
$OUT"
echo "$OUT" | grep -q "SORCAR_RENEW_KEYS=0 if it is that host under a new name" \
    || fail "the deploy did not say how to go on:
$OUT"
grep -q "REMOTE_DIR=" "$WORK/twin/ssh-args.txt" \
    && fail "the remote install ran although the deploy had stopped"
pass "a remote whose keys.host names a host that was not found with the keys stops the deploy until SORCAR_RENEW_KEYS says what it is"
# Not being able to look is a warning: the registry of this machine is no
# document, and the deploy goes on without a word about the keys.
echo 'not a document' > "$WORK/twin/home/.kiss/machines.json"
: > "$WORK/twin/ssh-args.txt"
OUT=$(run_rsorcar "$WORK/twin" "$WORK/twin/checkout/rsorcar") \
    || fail "rsorcar failed although it only could not look for the remote's keys:
$OUT"
finished || fail "rsorcar did not run to its end after it could not look for the remote's keys:
$OUT"
echo "$OUT" | grep -q "The machine keys of user@fakehost could not be compared: " \
    || fail "the reason the keys could not be compared was not shown:
$OUT"
echo "$OUT" | grep -q "Could not look for the machine keys of user@fakehost on other machines (see above); continuing." \
    || fail "no warning that the remote's keys were not looked for:
$OUT"
grep -q "KEY_ORDER=''" "$WORK/twin/ssh-args.txt" \
    || fail "the remote install was given a word about the keys that nobody said: $(grep REMOTE_DIR= "$WORK/twin/ssh-args.txt")"
pass "a deploy that cannot look for the remote's keys on other machines says so and goes on, with no word about the keys"

# --- Test 17: --customer installs the app on the remote, and nothing else -------
# Fail if the deploy recorded in fixture $1 ran a step of a developer's deploy
# or an ssh command that does not turn agent forwarding off (-a).
no_developer_step() {
    local fix="$1" left
    for left in sync-repo-env.txt sync-task-db-args.txt scp-args.txt shipped-keys.env \
                sync-memory-args.txt sync-notes-args.txt; do
        [[ ! -e "$fix/$left" ]] || fail "a customer's machine got a step of a developer's deploy ($left): $(cat "$fix/$left")"
    done
    grep -q "REMOTE_DIR=" "$fix/ssh-args.txt" && fail "the developer's install ran on a customer's machine"
    grep -q "install-remote-prereqs.sh" "$fix/bash-s-stdin.txt" 2>/dev/null \
        && fail "a customer's machine was asked for the tools of a developer's deploy"
    grep -qvE '^-a ' "$fix/ssh-args.txt" \
        && fail "an ssh command of a customer's deploy left agent forwarding on: $(grep -vE '^-a ' "$fix/ssh-args.txt")"
    return 0
}
CUST="$WORK/cust"
make_env "$CUST"
populate_checkout "$CUST/checkout" 0 "$CUST"
# The remote's web app has no Internet tunnel, and answers there on a port
# that is taken on this machine (by the listener below, as this machine's own
# kiss-web has the port a remote one listens on).
python3 -c 'import socket, time
s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(); print(s.getsockname()[1], flush=True); time.sleep(300)' \
    > "$CUST/port.txt" &
LISTENER=$!
trap 'kill "$LISTENER" 2>/dev/null; rm -rf "$WORK"' EXIT
while [[ ! -s "$CUST/port.txt" ]]; do sleep 0.1; done
PORT="$(cat "$CUST/port.txt")"
printf '{\n  "local": "http://localhost:%s",\n  "loopback": "http://127.0.0.1:%s",\n  "lan": [\n    "https://10.0.0.5:%s"\n  ]\n}\n' \
    "$PORT" "$PORT" "$PORT" > "$CUST/rhome/.kiss/remote-url.json"
OUT=$(run_rsorcar "$CUST" "$CUST/checkout/rsorcar" --customer) || fail "rsorcar --customer failed:
$OUT"
finished || fail "rsorcar --customer did not run to its end:
$OUT"
[[ "$(cat "$CUST/install-marker.txt")" == "self=$CUST/rhome/.kiss/kiss_pkg/install.sh
args=--non-interactive
skip_launch=
pwd=$CUST/rhome
installers=1" ]] \
    || fail "the installer did not run on the remote out of a directory of its own, from the home directory and with no install mode: $(cat "$CUST/install-marker.txt" 2>&1)"
[[ -f "$CUST/rhome/.kiss/kiss_pkg/src/kiss/core/_version.py" && -f "$CUST/rhome/.kiss/kiss_pkg/singularity/__init__.py" ]] \
    || fail "the remote did not get the app with the private package: $(ls -A "$CUST/rhome/.kiss/kiss_pkg" 2>&1)"
[[ -z "$(ls -A "$CUST/rtmp")" ]] || fail "the installer was left on the remote: $(ls -AR "$CUST/rtmp")"
no_developer_step "$CUST"
grep -q "check-remote-disk-space.sh" "$CUST/bash-s-stdin.txt" || fail "the room of the remote was not checked"
pass "rsorcar --customer runs the installer of this checkout on the remote, from its home, and no other step of a deploy"

LOCAL_PORT="$(echo "$OUT" | sed -n "s/.*ssh -N -L \([0-9]*\):127\.0\.0\.1:$PORT user@fakehost\$/\1/p")"
[[ -n "$LOCAL_PORT" ]] && ((LOCAL_PORT > PORT && LOCAL_PORT <= 65535)) \
    && ! (exec 3<>"/dev/tcp/127.0.0.1/$LOCAL_PORT") 2>/dev/null \
    || fail "the ssh tunnel to the remote's web app is not named, or not on a port that is free here (the remote's, $PORT, is taken):
$OUT"
echo "$OUT" | grep -q "open http://127.0.0.1:$LOCAL_PORT in a browser" \
    || fail "the address the tunnel brings the web app to is not named:
$OUT"
[[ ! -e "$CUST/curl-args.txt" ]] || fail "a public URL was asked for although the remote has none: $(cat "$CUST/curl-args.txt")"
pass "a remote without an Internet tunnel ends with the ssh tunnel to its web app, on a port that is free here"

# The same remote once it has a public URL: an update, checked from here, of
# the customer's install that the first deploy made.
mkdir -p "$CUST/rhome/.kiss/kiss/singularity" "$CUST/rhome/.kiss/kiss/src/kiss/agents/seas"
: > "$CUST/rhome/.kiss/kiss/src/kiss/agents/seas/__init__.pyc"
printf '{\n  "local": "http://localhost:8787",\n  "tunnel": "%s",\n  "loopback": "http://127.0.0.1:8787"\n}\n' \
    "$FAKE_URL" > "$CUST/rhome/.kiss/remote-url.json"
OUT=$(run_rsorcar "$CUST" "$CUST/checkout/rsorcar" --customer) || fail "rsorcar --customer failed on a remote with a public URL:
$OUT"
finished || fail "rsorcar --customer did not run to its end on a remote with a public URL:
$OUT"
grep -q " $FAKE_URL/\$" "$CUST/curl-args.txt" \
    && echo "$OUT" | grep -q "The web app of user@fakehost is at $FAKE_URL" \
    || fail "the public URL of the remote was not asked for from this machine, or not named:
$OUT"
echo "$OUT" | grep -q "ssh -N -L" && fail "an ssh tunnel was suggested for a remote with a public URL:
$OUT"
pass "a remote with a public URL has it verified from this machine and named"

# The settings of a developer's deploy are not read, however wrong, and a room
# with a leading zero is a decimal number (bash reads 08 as octal, gives up on
# the command and, on bash 3.2, went on into the developer's deploy).
rm "$CUST"/ssh-args.txt "$CUST"/install-marker.txt
OUT=$(SORCAR_WEB_PORT=bad SORCAR_REMOTE_DIR=some/dir SORCAR_DISK_HEADROOM_GB=08 \
    run_rsorcar "$CUST" "$CUST/checkout/rsorcar" --customer) || fail "rsorcar --customer failed over settings it does not use:
$OUT"
finished || fail "rsorcar --customer did not run to its end with SORCAR_DISK_HEADROOM_GB=08:
$OUT"
echo "$OUT" | grep -q "has room for the install (8192 MiB)" || fail "08 GB of room is not 8192 MiB:
$OUT"
[[ -f "$CUST/install-marker.txt" ]] || fail "the installer did not run with SORCAR_DISK_HEADROOM_GB=08"
no_developer_step "$CUST"
pass "a room of 08 GB and broken settings of a developer's deploy leave a --customer deploy a customer's"

# What rsorcar is given: an unknown option and a second host are refused.
if OUT=$(run_rsorcar "$CUST" "$CUST/checkout/rsorcar" --costumer); then fail "an unknown option was accepted: $OUT"; fi
echo "$OUT" | grep -q "Unknown option '--costumer'" || fail "no clear error for an unknown option: $OUT"
if OUT=$(run_rsorcar "$CUST" "$CUST/checkout/rsorcar" other@host); then fail "two hosts were accepted: $OUT"; fi
echo "$OUT" | grep -q "One user@ip-address at a time, got 'other@host' and 'user@fakehost'" \
    || fail "no clear error for a second host: $OUT"
OUT=$(run_rsorcar "$CUST" "$CUST/checkout/rsorcar" --help) || fail "--help failed: $OUT"
echo "$OUT" | grep -q "^Usage:  ./rsorcar user@ip-address" && echo "$OUT" | grep -q "./rsorcar --customer user@ip-address" \
    || fail "--help does not print the usage with --customer: $OUT"
pass "an unknown option and a second host are refused, and --help names --customer"
kill "$LISTENER"
wait "$LISTENER" 2>/dev/null || true
trap 'rm -rf "$WORK"' EXIT

# --- Test 18: where a --customer deploy stops ------------------------------------
# An install that fails on the remote (a developer's install is there, say).
make_env "$WORK/custfail"
populate_checkout "$WORK/custfail/checkout" 1 "$WORK/custfail"
if OUT=$(SORCAR_SKIP_DISK_CHECK=1 run_rsorcar "$WORK/custfail" "$WORK/custfail/checkout/rsorcar" --customer); then
    fail "rsorcar --customer succeeded although the install failed on the remote:
$OUT"
fi
echo "$OUT" | grep -q "The install on user@fakehost did not finish" || fail "a failed install was not reported:
$OUT"
[[ -z "$(ls -A "$WORK/custfail/rtmp")" ]] || fail "the installer of a failed install was left on the remote"
[[ ! -e "$WORK/custfail/bash-s-stdin.txt" ]] || fail "the room check ran although SORCAR_SKIP_DISK_CHECK=1"
pass "an install that fails on the remote fails the deploy and leaves no installer there (SORCAR_SKIP_DISK_CHECK=1 skips the room check)"

# No room: nothing is built or sent, and the message names no task database.
make_env "$WORK/custfull"
populate_checkout "$WORK/custfull/checkout" 0 "$WORK/custfull"
if OUT=$(SORCAR_DISK_HEADROOM_GB=1000000 run_rsorcar "$WORK/custfull" "$WORK/custfull/checkout/rsorcar" --customer); then
    fail "rsorcar --customer went on although the remote has no room:
$OUT"
fi
echo "$OUT" | grep -q "user@fakehost does not have room for the install" && echo "$OUT" | grep -q "for the app," \
    || fail "a remote without room was not refused in the words of a customer's install:
$OUT"
echo "$OUT" | grep -q "task database" && fail "a task database is named although none travels to a customer's machine:
$OUT"
grep -q "KISS-Sorcar-Linux.run" "$WORK/custfull/ssh-args.txt" && fail "the installer was sent to a remote without room"
[[ ! -e "$WORK/custfull/install-marker.txt" && ! -e "$WORK/custfull/rhome/.kiss/kiss_pkg" ]] \
    || fail "the installer reached a remote without room"
pass "a remote without room for the app stops a --customer deploy before anything is sent"

# The install ran, but the web app published no address.
if OUT=$(run_rsorcar "$WORK/custfull" "$WORK/custfull/checkout/rsorcar" --customer); then
    fail "rsorcar --customer succeeded although the remote's web app published no address:
$OUT"
fi
[[ -f "$WORK/custfull/install-marker.txt" ]] || fail "the installer did not run: $OUT"
echo "$OUT" | grep -q "The web app of user@fakehost has published no address" \
    || fail "a web app without an address was not reported:
$OUT"
# ... or published one that an ssh command which then failed brought here.
printf '{"tunnel": "%s"}\n' "$FAKE_URL" > "$WORK/custfull/rhome/.kiss/remote-url.json"
if OUT=$(FAKE_URL_READ_RC=255 run_rsorcar "$WORK/custfull" "$WORK/custfull/checkout/rsorcar" --customer); then
    fail "rsorcar --customer succeeded although the ssh command that reads the addresses failed:
$OUT"
fi
echo "$OUT" | grep -q "Could not read the addresses of the web app from user@fakehost" \
    || fail "a failed read of the addresses was not reported:
$OUT"
[[ ! -e "$WORK/custfull/curl-args.txt" ]] || fail "an address from a failed ssh command was used"
pass "a web app whose addresses are missing, or cannot be read, fails a --customer deploy"

# Every port from the remote's on is taken here, by this listener (which
# shares the last port with that of another run of this suite) or by whatever
# had the port before it: the hint names no port, and says so.
python3 -c 'import socket, time
s = socket.socket()
for option in (socket.SO_REUSEADDR, socket.SO_REUSEPORT):
    s.setsockopt(socket.SOL_SOCKET, option, 1)
s.bind(("127.0.0.1", 65535)); s.listen(); time.sleep(300)' 2>/dev/null &
LISTENER=$!
trap 'kill "$LISTENER" 2>/dev/null; rm -rf "$WORK"' EXIT
for _ in $(seq 1 50); do (exec 3<>/dev/tcp/127.0.0.1/65535) 2>/dev/null && break; sleep 0.1; done
(exec 3<>/dev/tcp/127.0.0.1/65535) 2>/dev/null || fail "port 65535 could not be taken for the test"
printf '{"loopback": "http://127.0.0.1:65535"}\n' > "$WORK/custfull/rhome/.kiss/remote-url.json"
OUT=$(run_rsorcar "$WORK/custfull" "$WORK/custfull/checkout/rsorcar" --customer) || fail "rsorcar --customer failed on a remote whose web app has the last port:
$OUT"
echo "$OUT" | grep -q "ssh -N -L PORT:127.0.0.1:65535 user@fakehost" \
    && echo "$OUT" | grep -q "open http://127.0.0.1:PORT in a browser (PORT: any port that is free on this machine)" \
    || fail "the ssh tunnel was given a port that is taken, or that is none:
$OUT"
kill "$LISTENER" 2>/dev/null || true
wait "$LISTENER" 2>/dev/null || true
trap 'rm -rf "$WORK"' EXIT
pass "the ssh tunnel is given no port when every port from the remote's on is taken"

# A checkout no installer can be built from: nothing is sent to the remote.
rm "$WORK/custfull/checkout/src/kiss/core/_version.py" "$WORK/custfull/install-marker.txt" "$WORK/custfull/ssh-args.txt"
if OUT=$(run_rsorcar "$WORK/custfull" "$WORK/custfull/checkout/rsorcar" --customer); then
    fail "rsorcar --customer succeeded without an installer:
$OUT"
fi
echo "$OUT" | grep -q "Could not build the Linux installer of this checkout" \
    || fail "an installer that cannot be built was not reported:
$OUT"
grep -q "KISS-Sorcar-Linux.run" "$WORK/custfull/ssh-args.txt" && fail "something was sent to the remote without an installer"
[[ ! -e "$WORK/custfull/install-marker.txt" ]] || fail "an install ran on the remote without an installer"
pass "a checkout no installer can be built from stops a --customer deploy before anything is sent to the remote"

# A remote that has a developer's install, by its mark or, from before the
# mark, by the private package beside SEAs that are Python scripts, is refused
# by the first ssh command; so is one that does not answer.  (The deploy above
# on a remote with a public URL went on over a customer's install, which has
# the package and compiled SEAs.)
make_env "$WORK/custdev"
populate_checkout "$WORK/custdev/checkout" 0 "$WORK/custdev"
mkdir -p "$WORK/custdev/rhome/.kiss/kiss/singularity"
for sign in .kiss/.dev-install .kiss/kiss/src/kiss/agents/seas/__init__.py; do
    mkdir -p "$WORK/custdev/rhome/$sign"
    if OUT=$(run_rsorcar "$WORK/custdev" "$WORK/custdev/checkout/rsorcar" --customer); then
        fail "rsorcar --customer went on although the remote has a developer's install (~/$sign):
$OUT"
    fi
    echo "$OUT" | grep -q "user@fakehost has a developer's install, which --customer does not replace" \
        || fail "a developer's install (~/$sign) was not named:
$OUT"
    rm -r "$WORK/custdev/rhome/$sign"
done
if OUT=$(FAKE_SSH_DOWN=1 run_rsorcar "$WORK/custdev" "$WORK/custdev/checkout/rsorcar" --customer); then
    fail "rsorcar --customer went on although the remote does not answer:
$OUT"
fi
echo "$OUT" | grep -q "Cannot SSH into user@fakehost" || fail "a remote that does not answer was not reported:
$OUT"
[[ "$(wc -l < "$WORK/custdev/ssh-args.txt" | tr -d ' ')" == 3 && ! -e "$WORK/custdev/bash-s-stdin.txt" \
    && ! -e "$WORK/custdev/install-marker.txt" ]] \
    || fail "more than the first ssh command reached a remote that was refused: $(cat "$WORK/custdev/ssh-args.txt")"
pass "a remote with a developer's install, or one that does not answer, is refused by the first ssh command"

# The line after the call of deploy_customer in rsorcar ("... was cut short")
# has no test: it runs only if bash gives up on a command of the function, and
# the one input that made it do so (the room of 08 GB above) is now a decimal.

echo
echo "ALL TESTS PASSED"
