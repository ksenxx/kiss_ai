#!/bin/bash
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
#
# Re-run ./install.sh --dev once the kiss-web daemon has no in-flight task, so
# the daemon restarts on the freshly installed code without killing anything.
# (A developer's install: this script is run from a checkout, which a
# customer's install would delete.)
#
#   scripts/reinstall-kiss-web-when-idle.sh           # launch the detached job and return
#   scripts/reinstall-kiss-web-when-idle.sh --worker  # the job body (started by the above)
#
# Why a detached job: install.sh refuses to restart kiss-web while a task is in
# flight, and a Sorcar task that runs install.sh is itself in flight, so the
# restart must happen from a process that outlives the task and does not belong
# to the daemon's process group / service.
#
# Why ONE-SHOT matters: on 2026-10-28 an ad-hoc copy of this loop was started
# with `launchctl submit`, which tells launchd to keep the program alive.  Every
# time the worker finished, launchd restarted it; it waited for an idle daemon,
# reinstalled, restarted kiss-web, exited, and was restarted again -- nine
# installs in four minutes.  The macOS branch below therefore loads a plist with
# KeepAlive=false (and the worker boots its own label out when it exits); the
# Linux branch uses `systemd-run --collect`, a transient unit that runs once.
#
# Environment (all optional):
#   KISS_REINSTALL_POLL_SECONDS      seconds between idle probes (default 5)
#   KISS_REINSTALL_DEADLINE_SECONDS  give up after this long without an idle window (default 14400)
#   KISS_REINSTALL_LABEL             job label / unit name (default kiss-reinstall-<epoch>-<pid>)
#   KISS_REINSTALL_LOGDIR            the job's log directory, handed on to the job (default
#                                    reinstall-kiss-web in the agents' temp directory)
#   KISS_REINSTALL_LOGROOT           set for the job by the launcher: the agents' temp directory
#                                    that holds the default log directory
#   KISS_HOME                        the daemon's state directory, handed on to the job
#
# The worker logs to <OS temp dir>/kiss-tmp/reinstall-kiss-web/<label>.log (the
# agents' temp directory, never the checkout) and keeps each install.sh
# transcript next to it.  It exits 0 once install.sh reports
# "kiss-web is up" or "already serves this runtime", or that the running
# kiss-web took the update over ("it installs the update itself"), retries
# after "restart deferred", and gives up (non-zero) on any other outcome or at
# the deadline.
set -u

# Make $1 a directory of the user's own, mode 700, when it is missing, and say
# whether it is one: not another user's, not a link, and not one that others
# can write to (what is in it may be theirs).  One they could only enter is
# closed to them.
own_dir() {
    mkdir -m 700 "$1" 2>/dev/null
    [ -d "$1" ] && [ ! -L "$1" ] && [ -O "$1" ] || return 1
    case "$(ls -ld "$1")" in
        ?????w*|????????w*) return 1 ;;
    esac
    chmod 700 "$1"
}

# The agents' temp directory, <OS temp dir>/kiss-tmp, as kiss.core.kiss_tmp
# makes it: the user's own (own_dir), and kiss-tmp-<uid> where that name is
# taken by something else (in a /tmp several users share, what is written
# there could be read or redirected).  Fails when both are.  A command of a
# sub-agent has the sub-agent's private folder in that directory as its
# TMPDIR: the directory is then the one the folder is in, which stays when
# the sub-agent ends.
kiss_tmp_dir() {
    local base="${TMPDIR:-/tmp}" dir parent
    base="${base%/}"
    parent="${base%/*}"
    case "${base##*/}:${parent##*/}" in
        kiss-sub-*:kiss-tmp*) base="${parent%/*}" ;;
    esac
    for dir in "$base/kiss-tmp" "$base/kiss-tmp-$(id -u)"; do
        if own_dir "$dir"; then
            printf '%s\n' "$dir"
            return 0
        fi
    done
    echo "reinstall-kiss-web-when-idle: $dir is not a directory of your own; point TMPDIR at one" >&2
    return 1
}

SCRIPT="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
POLL_SECONDS="${KISS_REINSTALL_POLL_SECONDS:-5}"
DEADLINE_SECONDS="${KISS_REINSTALL_DEADLINE_SECONDS:-14400}"
# A positive number of seconds (fractions too) below a billion, and a whole
# number of seconds: anything else would make sleep fail at once (a busy
# loop of probes) or never return ("inf").  ".5" is sleep's "0.5", and the
# deadline is decimal also with leading zeros ("08").
[[ "$POLL_SECONDS" == .* ]] && POLL_SECONDS="0$POLL_SECONDS"
if ! [[ "$POLL_SECONDS" =~ ^[0-9]{1,9}(\.[0-9]+)?$ && "$POLL_SECONDS" =~ [1-9] ]] \
        || ! [[ "$DEADLINE_SECONDS" =~ ^[0-9]{1,9}$ ]]; then
    echo "reinstall-kiss-web-when-idle: KISS_REINSTALL_POLL_SECONDS must be a positive number and" \
        "KISS_REINSTALL_DEADLINE_SECONDS a whole number of seconds" \
        "(got '$POLL_SECONDS' and '$DEADLINE_SECONDS')" >&2
    exit 2
fi
DEADLINE_SECONDS=$((10#$DEADLINE_SECONDS))
LABEL="${KISS_REINSTALL_LABEL:-kiss-reinstall-$(date +%s)-$$}"
LOGDIR="${KISS_REINSTALL_LOGDIR:-}"
# The agents' temp directory that holds the default log directory, checked
# again whenever the job opens its log; empty for a directory the caller named.
LOGROOT="${KISS_REINSTALL_LOGROOT:-}"
if [ -z "$LOGDIR" ]; then
    LOGROOT="$(kiss_tmp_dir)" || exit 1
    LOGDIR="$LOGROOT/reinstall-kiss-web"
fi
LOG="$LOGDIR/$LABEL.log"

ts() { date -u +%FT%TZ; }

# Everything the detached job needs, as NAME=VALUE entries.
JOB_ENV=(
    "HOME=$HOME"
    "PATH=$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
    "KISS_REINSTALL_LABEL=$LABEL"
    "KISS_REINSTALL_LOGDIR=$LOGDIR"
    "KISS_REINSTALL_LOGROOT=$LOGROOT"
    "KISS_REINSTALL_POLL_SECONDS=$POLL_SECONDS"
    "KISS_REINSTALL_DEADLINE_SECONDS=$DEADLINE_SECONDS"
)
# The caller's state directory, when it names one: the job's idle probe and
# its install.sh go by it, and a launchd or systemd job does not inherit the
# caller's environment.
[ -z "${KISS_HOME:-}" ] || JOB_ENV+=("KISS_HOME=$KISS_HOME")

xml_escape() { sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }

# macOS: a one-shot launchd job in the user's GUI domain.  RunAtLoad starts it
# as soon as it is bootstrapped; KeepAlive=false means launchd never restarts
# it.  The job gets ppid 1 and its own process group, so restarting the
# com.kiss.web-server agent does not kill it.
launch_with_launchd() {
    local plist="$LOGDIR/$LABEL.plist" domain="gui/$(id -u)" entry
    {
        echo '<?xml version="1.0" encoding="UTF-8"?>'
        echo '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">'
        echo '<plist version="1.0"><dict>'
        echo "  <key>Label</key><string>$(printf '%s' "$LABEL" | xml_escape)</string>"
        echo '  <key>ProgramArguments</key><array>'
        echo '    <string>/bin/bash</string>'
        echo "    <string>$(printf '%s' "$SCRIPT" | xml_escape)</string>"
        echo '    <string>--worker</string>'
        echo '  </array>'
        echo '  <key>RunAtLoad</key><true/>'
        echo '  <key>KeepAlive</key><false/>'
        echo '  <key>EnvironmentVariables</key><dict>'
        echo '    <key>KISS_REINSTALL_LAUNCHD</key><string>1</string>'
        for entry in "${JOB_ENV[@]}"; do
            echo "    <key>${entry%%=*}</key><string>$(printf '%s' "${entry#*=}" | xml_escape)</string>"
        done
        echo '  </dict>'
        echo '</dict></plist>'
    } >"$plist"
    launchctl bootout "$domain/$LABEL" 2>/dev/null
    launchctl bootstrap "$domain" "$plist"
}

# Linux: a transient systemd user unit; --collect removes it once it has run.
launch_with_systemd() {
    systemd-run --user --unit="$LABEL" --collect "${JOB_ENV[@]/#/--setenv=}" /bin/bash "$SCRIPT" --worker
}

# Neither launchd nor systemd: a new session via setsid, which the daemon's
# process-group kill cannot reach.  stderr stays attached so a failing setsid
# is heard; the worker moves its own output to its log as its first act.
launch_with_setsid() {
    setsid -f env "${JOB_ENV[@]}" /bin/bash "$SCRIPT" --worker </dev/null >/dev/null
}

launch() {
    mkdir -p "$LOGDIR"
    if [ "$(uname)" = "Darwin" ]; then
        launch_with_launchd || return 1
    elif command -v systemd-run >/dev/null 2>&1; then
        launch_with_systemd || return 1
    elif command -v setsid >/dev/null 2>&1; then
        launch_with_setsid || return 1
    else
        echo "reinstall-kiss-web-when-idle: need launchctl (macOS), systemd-run or setsid to detach the job" >&2
        return 1
    fi
    echo "Detached job $LABEL will re-run install.sh once kiss-web is idle; log: $LOG"
}

# Unload our own launchd label so `launchctl list` does not accumulate
# finished one-shot jobs.  launchd answers with SIGTERM, which is fine: this
# runs as the very last thing on exit.
unload_launchd_label() {
    if [ "${KISS_REINSTALL_LAUNCHD:-}" = "1" ]; then
        launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null
    fi
}

# True when the daemon that published endpoint file $1 reports no task in
# flight.  The probe runs under the python of the app in the daemon's state
# directory (named after it: ~/.s10s/s10s; "kiss" in older installs and under
# a $KISS_HOME without a leading dot), which has the probe's dependencies.
daemon_is_idle() {
    local home="${1%/*}" name python
    name="${home##*/}"
    python="$home/${name#.}/.venv/bin/python"
    [ -x "$python" ] || python="$home/kiss/.venv/bin/python"
    [ -x "$python" ] || python=python3
    KISS_SORCAR_LOCAL="$1" KISS_ACTIVE_TASKS_STRICT=1 \
        "$python" "$REPO/scripts/check-kiss-web-active-tasks.py" >/dev/null 2>&1
}

# True when no kiss-web daemon of this user reports a task in flight.  A daemon
# publishes its endpoint in its state directory: ~/.kiss, a white-label
# brand's own (~/.s10s) or $KISS_HOME, and install.sh restarts it whichever
# that is.  So the daemon of each of them is asked, once.
kiss_web_is_idle() {
    local endpoint custom="${KISS_HOME:+$KISS_HOME/sorcar-local.json}"
    for endpoint in "$HOME"/.[!.]*/sorcar-local.json; do
        [ -f "$endpoint" ] || continue
        [ "$endpoint" -ef "$custom" ] && custom=""
        daemon_is_idle "$endpoint" || return 1
    done
    [ ! -f "$custom" ] || daemon_is_idle "$custom"
}

# Send the worker's output to its log, making the log directory when it is
# missing: a temp directory can be emptied while the job waits for hours (by
# a cleaner of the system, or by hand).  The agents' temp directory is made
# again as the user's own; a link or another user's directory that took its
# name is not written through.
open_log() {
    if [ -n "$LOGROOT" ] && ! own_dir "$LOGROOT"; then
        echo "reinstall-kiss-web-when-idle: $LOGROOT is not a directory of your own any more" >&2
        return 1
    fi
    mkdir -p "$LOGDIR" && exec >>"$LOG" 2>&1
}

# Wait $POLL_SECONDS, but not past the deadline $1 (in epoch seconds); fail,
# saying so, when sleep does (a poll that did not wait would be a busy loop).
pause_until() {
    local left=$(( $1 - $(date +%s) )) seconds="$POLL_SECONDS"
    [ "$left" -gt 0 ] || return 0
    [ "$((10#${POLL_SECONDS%%.*}))" -lt "$left" ] || seconds="$left"
    sleep "$seconds" && return 0
    echo "=== $(ts) sleep $seconds failed; giving up."
    return 1
}

worker() {
    local deadline=$(( $(date +%s) + DEADLINE_SECONDS )) idle_streak=0 attempt=0 runlog rc
    export KISS_NONINTERACTIVE=1
    trap unload_launchd_label EXIT
    open_log || return 1
    echo "=== $(ts) worker started (pid $$, pgid $(ps -o pgid= -p $$ | tr -d ' '), label $LABEL)"
    while [ "$(date +%s)" -lt "$deadline" ]; do
        if kiss_web_is_idle; then
            idle_streak=$((idle_streak + 1))
        else
            idle_streak=0
        fi
        if [ "$idle_streak" -lt 3 ]; then
            pause_until "$deadline" || return 1
            continue
        fi
        attempt=$((attempt + 1))
        open_log || return 1
        runlog="$LOGDIR/$LABEL.install-$attempt.log"
        echo "=== $(ts) kiss-web idle for 3 polls; running install.sh (attempt $attempt)"
        ( cd "$REPO" && /bin/bash ./install.sh --non-interactive --dev </dev/null ) >"$runlog" 2>&1
        rc=$?
        echo "=== $(ts) install.sh exit=$rc, transcript: $runlog"
        if grep -aq "kiss-web is up" "$runlog" || grep -aq "already serves this runtime" "$runlog"; then
            echo "=== $(ts) kiss-web restarted on the new code; done."
            return 0
        fi
        # A move to another Python line that a running kiss-web takes over:
        # it installs the update itself once no task is in flight.
        if [ "$rc" -eq 0 ] && grep -aq "it installs the update itself" "$runlog"; then
            echo "=== $(ts) kiss-web took the update over and installs it once idle; done."
            return 0
        fi
        if grep -aq "restart deferred" "$runlog"; then
            echo "=== $(ts) tasks became active again; waiting for an idle window and retrying."
            idle_streak=0
            pause_until "$deadline" || return 1
            continue
        fi
        echo "=== $(ts) install.sh ended without a restart status (exit=$rc); giving up."
        [ "$rc" -ne 0 ] && return "$rc"
        return 1
    done
    echo "=== $(ts) deadline reached without an idle window; giving up."
    return 2
}

if [ "${1:-}" = "--worker" ]; then
    worker
else
    launch
fi
