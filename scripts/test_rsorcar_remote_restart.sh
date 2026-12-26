#!/bin/bash
# End-to-end test of the remote half of ./rsorcar: the restart decision and
# the uv that builds the Python environment.
# Run: bash scripts/test_rsorcar_remote_restart.sh
#
# Runs the script rsorcar feeds the remote's ``bash -s`` (steps 5-7, the
# heredoc between ``<<'REMOTE'`` and ``REMOTE``) for real, in a fake remote:
# HOME is a scratch directory with the files step 4 ships there, the
# checkout is a scratch repository with a recorder install.sh, and uv,
# cloudflared, systemctl, loginctl, pkill and the public-URL wait are PATH
# stubs (systemctl records every call it gets, and a stop it is asked for
# stops kiss-web unless the test has it fail).  The real
# src/kiss/scripts/running_tasks.py answers the running-task probe out of a
# real history.db.  What is checked:
#   * a task running on the remote (a row without end time, writing events
#     now) leaves kiss-web untouched: no stop, no restart, the published URL
#     kept, the deploy going on to its end and succeeding; the same when the
#     remote's database is split in two, the events in events.db (test 1b);
#   * no running task: kiss-web is restarted and the old URL dropped;
#   * FORCE_RESTART=1, a web app that is not running, or LIVE_TASK_WINDOW=0
#     restart it even with a task running;
#   * a database the probe cannot read is not read as "nothing is running":
#     kiss-web is left as it is, with a warning;
#   * an old uv first on PATH that cannot build the environment does not end
#     the deploy: ~/.cargo/bin/uv builds it;
#   * with no uv on PATH, ~/.cargo/bin/uv builds it and none is downloaded;
#     when that uv fails, it is not run a second time;
#   * the machine keys (step 7c), with the real
#     src/kiss/scripts/renew_machine_keys.py on a home whose key store the
#     real kiss.core.key_store sealed: a home whose keys.host names another
#     host keeps its keys, with a warning, until the deploy says that it is
#     a copy (KEY_ORDER=renew), and then gets keys of its own between the
#     stop and the start of kiss-web, and its sealed API keys open with
#     them; a web app left running keeps its keys, with a warning, and the
#     word to keep them is taken all the same; one that did not stop keeps
#     them as well; a renewal that fails ends the deploy with status 1 and
#     kiss-web started again, and the next deploy finishes it, although the
#     key store does not open meanwhile;
#     KEY_ORDER=renew renews the keys of a home that names this host; a
#     deployed branch without the script says that the word is not followed.
set -e

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(cd "$(mktemp -d)" && pwd -P)"
trap 'rm -rf "$WORK"' EXIT

fail() { echo "FAIL: $1"; exit 1; }
pass() { echo "PASS: $1"; }

# The remote script, as rsorcar ships it.
awk '/bash -s" <<'"'"'REMOTE'"'"'$/ {inside=1; next} /^REMOTE$/ {inside=0} inside' \
    "$REPO_ROOT/rsorcar" > "$WORK/remote.sh"
grep -q "7d. Wait for the local endpoint" "$WORK/remote.sh" \
    || fail "could not extract the remote script from rsorcar"

# --- One fake remote: $1 is the fixture dir, $2 the age in seconds of the
# newest event of the one task in its history.db ("" for a finished task,
# "corrupt" for a database that cannot be read), $3 "split" for a database
# the web app has split in two, the events in events.db (without it: one
# file, as an earlier release left it).
make_remote() {
    local fix="$1" age="$2" layout="${3:-}"
    mkdir -p "$fix/home/.kiss" "$fix/home/.local/bin" "$fix/bin" \
             "$fix/kiss/.venv/bin" "$fix/kiss/src/kiss/core"
    git -C "$fix/kiss" init -q
    printf '#!/bin/bash\necho "install.sh $*" >> "%s/install.log"\n' "$fix" > "$fix/kiss/install.sh"
    echo "def load_api_keys(): pass" > "$fix/kiss/src/kiss/core/user_config.py"
    printf '#!/bin/bash\nexit 0\n' > "$fix/kiss/.venv/bin/kiss-web"
    printf '#!/bin/bash\nexit 0\n' > "$fix/kiss/.venv/bin/python"
    chmod +x "$fix/kiss/install.sh" "$fix/kiss/.venv/bin/"*
    # What step 4 ships into ~/.kiss.
    cp "$REPO_ROOT/src/kiss/scripts/running_tasks.py" "$fix/home/.kiss/"
    printf 'import sys\nopen(sys.argv[1], "w").write("{}")\n' > "$fix/home/.kiss/remote_config.py"
    printf '#!/bin/bash\necho "SORCAR_PUBLIC_URL=https://fake.example"\n' \
        > "$fix/home/.kiss/wait-for-public-url.sh"
    # The URL the running web app published; a restart drops it.
    echo '{"url": "https://old.example"}' > "$fix/home/.kiss/remote-url.json"
    if [[ "$age" == corrupt ]]; then
        printf 'SQLite format 3\0' > "$fix/home/.kiss/history.db"
        head -c 512 /dev/zero >> "$fix/home/.kiss/history.db"
    else
        python3 - "$fix/home/.kiss/history.db" "$age" "$layout" <<'PY'
import os, sqlite3, sys, time
con = sqlite3.connect(sys.argv[1])
con.executescript(
    "CREATE TABLE task_history(id TEXT PRIMARY KEY, timestamp REAL, task TEXT,"
    " end_ts INTEGER, result TEXT);"
    "CREATE TABLE events(task_id TEXT, seq INTEGER, event_json TEXT, timestamp REAL);")
now = time.time()
if sys.argv[2]:
    con.execute("INSERT INTO task_history VALUES ('T1', ?, 'a task', 0, 'Agent Failed Abruptly')", (now,))
    con.execute("INSERT INTO events VALUES ('T1', 0, '{}', ?)", (now - float(sys.argv[2]),))
else:
    con.execute("INSERT INTO task_history VALUES ('T1', ?, 'a task', ?, 'done')", (now, int(now)))
    con.execute("INSERT INTO events VALUES ('T1', 0, '{}', ?)", (now,))
con.commit()
if sys.argv[3] == "split":
    # What the web app makes of it: the events in events.db, and in
    # history.db an index under their name (db_files.TRIPWIRE_DDL).
    con.execute("ATTACH DATABASE ? AS events_db",
                (os.path.join(os.path.dirname(sys.argv[1]), "events.db"),))
    con.executescript(
        "CREATE TABLE events_db.events AS SELECT * FROM events; DROP TABLE events;"
        "CREATE INDEX events ON task_history(id) WHERE id IS NULL;")
PY
    fi
    # PATH stubs.  systemctl records what it is asked and answers is-active
    # with FAKE_SERVICE_RC (0: kiss-web is running) until a stop has stopped
    # kiss-web, and again once a restart has started it.  A stop fails, and
    # leaves kiss-web running, when FAKE_STOP_FAILS is set.
    cat > "$fix/bin/systemctl" <<EOF
#!/bin/bash
echo "\$*" >> "$fix/systemctl.log"
case "\$*" in
    *is-active*)
        [ ! -e "$fix/stopped" ] || exit 3
        exit "\${FAKE_SERVICE_RC:-0}" ;;
    *" stop "*)
        [ -z "\${FAKE_STOP_FAILS:-}" ] || exit 1
        : > "$fix/stopped" ;;
    *" restart "*) rm -f "$fix/stopped" ;;
esac
exit 0
EOF
    for tool in uv cloudflared loginctl pkill; do
        printf '#!/bin/bash\nexit 0\n' > "$fix/bin/$tool"
    done
    chmod +x "$fix/bin/"*
}

# $1: fixture dir; the rest: extra VAR=value settings for the remote script.
run_remote() {
    local fix="$1"; shift
    env -i HOME="$fix/home" PATH="$fix/bin:$PATH" USER="${USER:-tester}" \
        REMOTE_DIR="$fix/kiss" WEB_PORT=8000 PASSWORD=pw LOCAL_NTFY_TOPIC='' \
        LIVE_TASK_WINDOW=300 FORCE_RESTART='' "$@" bash "$WORK/remote.sh" 2>&1
}

restarted() { grep -q "restart kiss-web.service" "$1/systemctl.log" 2>/dev/null; }
stopped() { grep -q "stop kiss-web.service" "$1/systemctl.log" 2>/dev/null; }

# --- Test 1: a running task leaves kiss-web alone, and the deploy succeeds ---
make_remote "$WORK/busy" 5
OUT=$(run_remote "$WORK/busy") || fail "the remote script failed with a task running:
$OUT"
restarted "$WORK/busy" && fail "kiss-web was restarted with a task running:
$OUT"
stopped "$WORK/busy" && fail "kiss-web was stopped with a task running:
$OUT"
echo "$OUT" | grep -q "'1' task(s) are running on this host; kiss-web is left running" \
    || fail "the deploy did not say why kiss-web was left running:
$OUT"
echo "$OUT" | grep -q "task T1 (last event [0-9]*s ago)" \
    || fail "the running task was not listed:
$OUT"
[[ -f "$WORK/busy/home/.kiss/remote-url.json" ]] \
    || fail "the running web app's published URL was dropped"
grep -q "install.sh --non-interactive --dev" "$WORK/busy/install.log" \
    || fail "install.sh did not run as a developer's install on the remote: $(cat "$WORK/busy/install.log" 2>/dev/null)"
echo "$OUT" | grep -q "SORCAR_PUBLIC_URL=https://fake.example" \
    || fail "the deploy did not go on to the public URL after leaving kiss-web running:
$OUT"
pass "a task running on the remote keeps kiss-web as it is; the deploy still installs and succeeds"

# --- Test 1b: the same on a database split in two ------------------------------
# The heartbeat of the running task is in events.db; history.db has no events.
make_remote "$WORK/busy-split" 5 split
OUT=$(run_remote "$WORK/busy-split") || fail "the remote script failed with a task running in a split database:
$OUT"
restarted "$WORK/busy-split" && fail "kiss-web was restarted with a task running in a split database:
$OUT"
echo "$OUT" | grep -q "'1' task(s) are running on this host; kiss-web is left running" \
    || fail "the task running in a split database was not seen:
$OUT"
pass "a task running on a remote whose database is split in two (history.db, events.db) keeps kiss-web as it is"

# --- Test 2: nothing running: kiss-web is restarted ---------------------------
make_remote "$WORK/idle" ""
OUT=$(run_remote "$WORK/idle") || fail "the remote script failed with nothing running:
$OUT"
restarted "$WORK/idle" || fail "kiss-web was not restarted although nothing is running:
$OUT
$(cat "$WORK/idle/systemctl.log")"
[[ ! -e "$WORK/idle/home/.kiss/remote-url.json" ]] \
    || fail "the old published URL survived the restart"
echo "$OUT" | grep -q "is left running" && fail "a restart was reported as skipped:
$OUT"
pass "with no task running, kiss-web is restarted and the old URL dropped"

# --- Test 3: FORCE_RESTART=1 restarts over a running task --------------------
make_remote "$WORK/force" 5
OUT=$(run_remote "$WORK/force" FORCE_RESTART=1) || fail "the remote script failed with FORCE_RESTART=1:
$OUT"
restarted "$WORK/force" || fail "FORCE_RESTART=1 did not restart kiss-web:
$OUT"
pass "SORCAR_FORCE_RESTART=1 restarts kiss-web even with a task running"

# --- Test 4: a web app that is not running has no task to protect -------------
make_remote "$WORK/down" 5
OUT=$(run_remote "$WORK/down" FAKE_SERVICE_RC=3) || fail "the remote script failed with kiss-web down:
$OUT"
restarted "$WORK/down" || fail "a kiss-web that was not running was not started:
$OUT"
pass "a kiss-web that is not running is started whatever the database says"

# --- Test 5: LIVE_TASK_WINDOW=0 turns the check off -----------------------------
make_remote "$WORK/nowindow" 5
OUT=$(run_remote "$WORK/nowindow" LIVE_TASK_WINDOW=0) || fail "the remote script failed with LIVE_TASK_WINDOW=0:
$OUT"
restarted "$WORK/nowindow" || fail "LIVE_TASK_WINDOW=0 did not restart kiss-web:
$OUT"
pass "SORCAR_LIVE_TASK_WINDOW=0 restarts without looking"

# --- Test 6: a database the probe cannot read is not "nothing running" ---------
make_remote "$WORK/unreadable" corrupt
OUT=$(run_remote "$WORK/unreadable") || fail "the remote script failed on an unreadable database:
$OUT"
restarted "$WORK/unreadable" && fail "kiss-web was restarted although the probe had no answer:
$OUT"
echo "$OUT" | grep -q "WARNING: could not tell whether a task is running on this host" \
    || fail "no warning about the unreadable database:
$OUT"
pass "an unreadable database leaves kiss-web as it is, with a warning"

# --- Test 7: an old uv first on PATH does not end the deploy -------------------
# The first uv on PATH answers as uv 0.5.0 does in this project: it finds the
# Python, and ``sync`` ends with "Failed to parse `uv.lock`" (a newer uv wrote
# the lock file).  As the only uv, its error ends the deploy; with a uv in
# ~/.cargo/bin, which is not on PATH, that one builds the environment.
make_remote "$WORK/olduv" ""
cat > "$WORK/olduv/bin/uv" <<EOF
#!/bin/bash
echo "old uv \$*" >> "$WORK/olduv/uv.log"
[ "\$1" = sync ] || exit 0
echo 'error: Failed to parse \`uv.lock\`' >&2
exit 2
EOF
OUT=$(run_remote "$WORK/olduv") && fail "the remote script succeeded with a uv that cannot sync:
$OUT"
echo "$OUT" | grep -q 'Failed to parse `uv.lock`' || fail "the only uv's error was not shown:
$OUT"
mkdir -p "$WORK/olduv/home/.cargo/bin"
printf '#!/bin/bash\necho "new uv $*" >> "%s/uv.log"\n' "$WORK/olduv" \
    > "$WORK/olduv/home/.cargo/bin/uv"
chmod +x "$WORK/olduv/home/.cargo/bin/uv"
: > "$WORK/olduv/uv.log"
OUT=$(run_remote "$WORK/olduv") || fail "the remote script failed with an old uv first on PATH:
$OUT"
[ "$(paste -sd, "$WORK/olduv/uv.log")" = "old uv sync,new uv sync" ] \
    || fail "~/.cargo/bin/uv did not build it after the old uv: $(cat "$WORK/olduv/uv.log")"
pass "after an old uv first on PATH has failed, ~/.cargo/bin/uv builds the environment"

# --- Test 8: the only uv is ~/.cargo/bin/uv, which is not on PATH --------------
# PATH is this test's without the directories that hold a uv, and a download
# would end the deploy: curl is a stub that fails as curl does offline.
make_remote "$WORK/cargo" ""
rm "$WORK/cargo/bin/uv"
mkdir -p "$WORK/cargo/home/.cargo/bin"
printf '#!/bin/bash\necho "cargo uv $*" >> "%s/uv.log"\n' "$WORK/cargo" \
    > "$WORK/cargo/home/.cargo/bin/uv"
printf '#!/bin/bash\necho "curl $*" >> "%s/curl.log"\nexit 6\n' "$WORK/cargo" \
    > "$WORK/cargo/bin/curl"
chmod +x "$WORK/cargo/home/.cargo/bin/uv" "$WORK/cargo/bin/curl"
NO_UV_PATH="$WORK/cargo/bin"
IFS=: read -ra PATH_DIRS <<< "$PATH"
for dir in "${PATH_DIRS[@]}"; do
    [ -x "$dir/uv" ] || NO_UV_PATH="$NO_UV_PATH:$dir"
done
OUT=$(run_remote "$WORK/cargo" PATH="$NO_UV_PATH") \
    || fail "the remote script failed with ~/.cargo/bin/uv as the only uv:
$OUT"
[ "$(cat "$WORK/cargo/uv.log" 2>/dev/null)" = "cargo uv sync" ] \
    || fail "~/.cargo/bin/uv did not build the environment: $(cat "$WORK/cargo/uv.log" 2>&1)"
[ ! -e "$WORK/cargo/curl.log" ] \
    || fail "a uv was downloaded although ~/.cargo/bin has one: $(cat "$WORK/cargo/curl.log")"
pass "with no uv on PATH, ~/.cargo/bin/uv builds the environment and none is downloaded"
# When that uv fails, the deploy ends: the uv to try instead would be the same one.
printf '#!/bin/bash\necho "cargo uv $*" >> "%s/uv.log"\nexit 2\n' "$WORK/cargo" \
    > "$WORK/cargo/home/.cargo/bin/uv"
: > "$WORK/cargo/uv.log"
OUT=$(run_remote "$WORK/cargo" PATH="$NO_UV_PATH") \
    && fail "the remote script succeeded although its only uv failed:
$OUT"
[ "$(paste -sd, "$WORK/cargo/uv.log")" = "cargo uv sync" ] \
    || fail "the uv that had failed was run again: $(paste -sd, "$WORK/cargo/uv.log")"
pass "a ~/.cargo/bin/uv that has failed as the uv on PATH is not run a second time"

# --- The machine keys (step 7c) ---------------------------------------------------
# with_keys gives a fixture of make_remote what that step works on.  $1: the
# fixture; $2: the host its ~/.kiss/keys.host names ("" for a home that
# names none).  The checkout gets the real renew_machine_keys.py, and its
# .venv/bin/python runs that script in the project's environment (pytest
# hands over its own Python, a run by hand takes the checkout's) and notes
# the call where systemctl notes its own; whatever else that python is asked
# still succeeds.  The home gets machine keys and a key store that the real
# kiss.core.key_store seals with them.
KISS_PYTHON="${KISS_TEST_PYTHON:-$REPO_ROOT/.venv/bin/python}"
with_keys() {
    local fix="$1" names="$2"
    mkdir -p "$fix/kiss/src/kiss/scripts"
    cp "$REPO_ROOT/src/kiss/scripts/renew_machine_keys.py" "$fix/kiss/src/kiss/scripts/"
    cat > "$fix/kiss/.venv/bin/python" <<EOF
#!/bin/bash
case "\$*" in
    "-m kiss.scripts.renew_machine_keys"*)
        echo "\${*:2}" >> "$fix/systemctl.log"
        PYTHONPATH="$REPO_ROOT/src" exec "$KISS_PYTHON" "\$@" ;;
esac
exit 0
EOF
    chmod 700 "$fix/home/.kiss"
    in_home "$fix" 'key_store.write(home, "export FAKE_API_KEY=sealed\n")' \
        || fail "could not seal the key store of $fix (set KISS_TEST_PYTHON to the project's Python)"
    [ -z "$names" ] || echo "$names" > "$fix/home/.kiss/keys.host"
}
# Run the Python statement $2 on ``home``, the machine home of the fixture $1.
in_home() {
    HOME="$1/home" KISS_HOME='' PYTHONPATH="$REPO_ROOT/src" "$KISS_PYTHON" -c \
        "from kiss.core import key_store
from kiss.core.config import machine_home
from kiss.core.machine_keys import machine_keys
home = machine_home()
$2"
}
# The machine keys of the fixture $1 (a checksum of the public one), and the
# text of its key store as its own bin/kiss-keys prints it.
key_of() { cksum < "$1/home/.kiss/keys/machine.sig.pub"; }
api_keys_of() { env -i HOME="$1/home" sh "$1/home/.kiss/bin/kiss-keys" export 2>&1; }
# What was done to kiss-web and to the keys of the fixture $1, in order.
done_to() {
    grep -E 'stop|restart|renew_machine_keys' "$1/systemctl.log" \
        | sed 's/^--user //; s/^kiss\.scripts\.//' | paste -sd, -
}
THIS_HOST="$(hostname | cut -d. -f1 | tr '[:upper:]' '[:lower:]')"

# --- Test 9: a home with another host's machine keys gets its own -----------------
make_remote "$WORK/copy" ""
with_keys "$WORK/copy" other-host
BEFORE="$(key_of "$WORK/copy")"
# Told nothing, the host keeps them: it may have been given another name.
OUT=$(run_remote "$WORK/copy") || fail "the remote script failed on a home that names another host:
$OUT"
echo "$OUT" | grep -q "WARNING: the machine keys of this host are those of the host other-host (keys.host in $WORK/copy/home/.kiss says so) and stay as they are" \
    || fail "no warning that the home names another host:
$OUT"
[ "$(key_of "$WORK/copy")" = "$BEFORE" ] && [ "$(cat "$WORK/copy/home/.kiss/keys.host")" = other-host ] \
    || fail "the keys or the home of a host that was told nothing were changed"
: > "$WORK/copy/systemctl.log"
# Told that it is a copy, it gets its own.
OUT=$(run_remote "$WORK/copy" KEY_ORDER=renew) || fail "the remote script failed on a copy that is to get keys of its own:
$OUT"
echo "$OUT" | grep -q "The machine keys of this host were replaced by new ones: the deploy asked for new ones" \
    || fail "the renewal of the machine keys was not reported:
$OUT"
[ "$(done_to "$WORK/copy")" = "stop kiss-web.service,renew_machine_keys renew,restart kiss-web.service" ] \
    || fail "the keys were not renewed between the stop and the start of kiss-web: $(done_to "$WORK/copy")"
KEPT=("$WORK/copy/home/.kiss"/keys.replaced-*)
[ "$(key_of "$WORK/copy")" != "$BEFORE" ] && [ "$(cksum < "${KEPT[0]}/machine.sig.pub")" = "$BEFORE" ] \
    || fail "the keys were not replaced, or the old ones not kept: $(ls "$WORK/copy/home/.kiss")"
[ "$(api_keys_of "$WORK/copy")" = "export FAKE_API_KEY=sealed" ] \
    || fail "the sealed API keys do not open with the new machine keys: $(api_keys_of "$WORK/copy")"
[ "$(cat "$WORK/copy/home/.kiss/keys.host")" = "$THIS_HOST" ] \
    || fail "the home does not name this host after the renewal: $(cat "$WORK/copy/home/.kiss/keys.host")"
pass "a home that names another host keeps its machine keys until the deploy says it is a copy, and then gets its own while kiss-web is stopped; its sealed API keys open with them"

# --- Test 10: a web app left running keeps its machine keys -----------------------
make_remote "$WORK/copybusy" 5
with_keys "$WORK/copybusy" other-host
BEFORE="$(key_of "$WORK/copybusy")"
OUT=$(run_remote "$WORK/copybusy" KEY_ORDER=renew) || fail "the remote script failed on a busy copy:
$OUT"
echo "$OUT" | grep -q "WARNING: the machine keys of this host are not replaced while kiss-web is running (the deploy asked for new ones)" \
    || fail "no warning that the keys of a host with a task running are to be renewed:
$OUT"
[ "$(key_of "$WORK/copybusy")" = "$BEFORE" ] && [ "$(cat "$WORK/copybusy/home/.kiss/keys.host")" = other-host ] \
    || fail "the keys or the home of a host with a task running were changed"
[ "$(done_to "$WORK/copybusy")" = "renew_machine_keys --running renew" ] \
    || fail "kiss-web was not left alone: $(done_to "$WORK/copybusy")"
# The user's word that the keys are this host's is taken all the same.
OUT=$(run_remote "$WORK/copybusy" KEY_ORDER=keep) || fail "the remote script failed with KEY_ORDER=keep:
$OUT"
echo "$OUT" | grep -q "machine keys" && fail "a host told to keep its machine keys was warned about them:
$OUT"
[ "$(key_of "$WORK/copybusy")" = "$BEFORE" ] && [ "$(cat "$WORK/copybusy/home/.kiss/keys.host")" = "$THIS_HOST" ] \
    || fail "KEY_ORDER=keep did not keep the keys and make the home name this host"
pass "a web app that is left running keeps its machine keys, with a warning; told to keep them, its home names this host"

# --- Test 11: a web app that did not stop keeps its machine keys ------------------
# The stop fails and kiss-web is still active after it: it holds the keys it
# started with, and new ones would not be the ones it goes on using.
make_remote "$WORK/stuck" ""
with_keys "$WORK/stuck" other-host
BEFORE="$(key_of "$WORK/stuck")"
OUT=$(run_remote "$WORK/stuck" KEY_ORDER=renew FAKE_STOP_FAILS=1) || fail "the remote script failed on a web app that did not stop:
$OUT"
echo "$OUT" | grep -q "WARNING: the machine keys of this host are not replaced while kiss-web is running (the deploy asked for new ones)" \
    || fail "no warning that the keys of a web app that did not stop are not renewed:
$OUT"
[ "$(key_of "$WORK/stuck")" = "$BEFORE" ] && [ "$(cat "$WORK/stuck/home/.kiss/keys.host")" = other-host ] \
    || fail "the keys or the home of a host whose web app did not stop were changed"
[ "$(done_to "$WORK/stuck")" = "stop kiss-web.service,renew_machine_keys --running renew,restart kiss-web.service" ] \
    || fail "the key script was not told that kiss-web is still running: $(done_to "$WORK/stuck")"
pass "a web app that did not stop keeps its machine keys, with a warning"

# --- Test 12: a renewal that fails, and the deploy after it -----------------------
# The new keys are made already, and another account could have read one.
make_remote "$WORK/cut" ""
with_keys "$WORK/cut" other-host
in_home "$WORK/cut" 'machine_keys(home / "keys.renewed")' || fail "could not make the new keys"
chmod 644 "$WORK/cut/home/.kiss/keys.renewed/machine.kem"
BEFORE="$(key_of "$WORK/cut")"
STATUS=0
OUT=$(run_remote "$WORK/cut") || STATUS=$?
[ "$STATUS" = 1 ] || fail "the remote script ended with status $STATUS, not 1, although the keys could not be renewed:
$OUT"
echo "$OUT" | grep -q "The machine keys in $WORK/cut/home/.kiss: .*keys.renewed/machine.kem is open to other accounts" \
    || fail "the reason the keys were not renewed was not shown:
$OUT"
echo "$OUT" | grep -q "ERROR: the machine keys of this host could not be renewed" \
    || fail "the failed renewal was not reported as the end of the deploy:
$OUT"
echo "$OUT" | grep -q "Traceback" && fail "a traceback instead of a reason:
$OUT"
[ "$(done_to "$WORK/cut")" = "stop kiss-web.service,renew_machine_keys,restart kiss-web.service" ] \
    || fail "kiss-web was not started again after the failed renewal: $(done_to "$WORK/cut")"
[ "$(key_of "$WORK/cut")" = "$BEFORE" ] && [ "$(cat "$WORK/cut/home/.kiss/keys.host")" = other-host ] \
    || fail "keys that could not be renewed were changed, or the home names another host than before"
pass "a renewal that fails ends the deploy as failed, with kiss-web started again on the keys it had"
# The worst a cut leaves: the key store is sealed to the new keys, the old
# ones are in place, and the store does not open.  The next deploy gets past
# it and finishes the renewal with the keys that were made.
chmod 600 "$WORK/cut/home/.kiss/keys.renewed/machine.kem"
in_home "$WORK/cut" 'key_store.renew(home, machine_keys(home / "keys", make=False), machine_keys(home / "keys.renewed"))' \
    || fail "could not carry the key store over"
MADE="$(cksum < "$WORK/cut/home/.kiss/keys.renewed/machine.sig.pub")"
api_keys_of "$WORK/cut" >/dev/null && fail "the key store of a renewal that was cut short still opens"
OUT=$(run_remote "$WORK/cut" KEY_ORDER=keep) || fail "the remote script failed on a home whose renewal was cut short:
$OUT"
echo "$OUT" | grep -q "The machine keys of this host were replaced by new ones: an earlier renewal was cut short" \
    || fail "the renewal was not finished:
$OUT"
[ "$(key_of "$WORK/cut")" = "$MADE" ] || fail "the renewal was not finished with the keys it had made"
[ "$(api_keys_of "$WORK/cut")" = "export FAKE_API_KEY=sealed" ] \
    || fail "the sealed API keys do not open after the renewal was finished: $(api_keys_of "$WORK/cut")"
pass "a renewal that was cut short is finished by the next deploy, whatever it is told, and the key store opens again"

# --- Test 13: KEY_ORDER=renew renews keys the home calls its own ------------------
make_remote "$WORK/order" ""
with_keys "$WORK/order" "$THIS_HOST"
BEFORE="$(key_of "$WORK/order")"
OUT=$(run_remote "$WORK/order" KEY_ORDER=renew) || fail "the remote script failed with KEY_ORDER=renew:
$OUT"
echo "$OUT" | grep -q "The machine keys of this host were replaced by new ones: the deploy asked for new ones" \
    || fail "the renewal the deploy asked for was not reported:
$OUT"
[ "$(key_of "$WORK/order")" != "$BEFORE" ] && [ "$(api_keys_of "$WORK/order")" = "export FAKE_API_KEY=sealed" ] \
    || fail "KEY_ORDER=renew did not renew the keys, or the sealed API keys do not open"
pass "KEY_ORDER=renew gives a home that names this host new machine keys"

# --- Test 14: a deployed branch without the script --------------------------------
make_remote "$WORK/oldbranch" ""
OUT=$(run_remote "$WORK/oldbranch" KEY_ORDER=renew) || fail "the remote script failed on a branch without the key script:
$OUT"
echo "$OUT" | grep -q "WARNING: the deployed branch has no src/kiss/scripts/renew_machine_keys.py: SORCAR_RENEW_KEYS is not followed" \
    || fail "no warning that the word about the keys is not followed:
$OUT"
restarted "$WORK/oldbranch" || fail "kiss-web was not restarted on a branch without the key script"
pass "a deployed branch without the key script restarts kiss-web and says that SORCAR_RENEW_KEYS is not followed"

echo
echo "ALL TESTS PASSED"
