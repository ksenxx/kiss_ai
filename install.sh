#!/bin/bash
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# Install KISS Sorcar: the kiss-web daemon, its webapp and the sorcar CLI.
#
# One installer for macOS, Linux and Windows.  On Windows it runs in Git
# Bash (Git for Windows), the shell the agent's own shell tool uses
# there; the venv's programs are then ``.venv/Scripts/*.exe``, not
# ``.venv/bin/*`` (VENV_BIN below).  The Mac package
# (scripts/build-macos-pkg.sh), the Windows setup program
# (scripts/build-windows-exe.sh) and the Linux installer
# (scripts/build-linux-run.sh) all unpack a copy of the sources and
# run this script.
#
# It needs no administrator password, no compiler, no Homebrew and no
# git (a tree without git history installs too), and it asks nothing:
# what a machine lacks (uv, Python, Chromium, cloudflared) is downloaded
# into the home directory.
#
# Two kinds of install:
#
#   ./install.sh          a customer's.  Only the binaries of KISS Sorcar
#                         stay on the machine: every Python module of the
#                         app is byte-compiled, the bundled SEAs too, and
#                         once the app is installed the source code is
#                         deleted -- the tree this script is run from and
#                         the copies an installer made (~/.kiss/kiss_ai,
#                         ~/.kiss/kiss_pkg).  See "Development and
#                         customer installs" below.
#   ./install.sh --dev    a developer's.  The checkout is kept as it is,
#                         the SEAs are installed as Python scripts, and the
#                         state directory is marked as a developer's (the
#                         file .dev-install): /sync_history_and_memory
#                         copies the task history and the memory between
#                         the machines that carry that mark and no others.
#
# A machine that has a developer's install is not given a customer's
# unasked: there ./install.sh stops before it installs or deletes
# anything and names the two ways on, ./install.sh --dev and
# ./install.sh --customer.
#
# What ends up on the machine:
#
#   ~/.kiss/kiss/                 the app directory: $KISS_HOME/<its name without
#                                 the dot> (~/.s10s/s10s for a brand home)
#     pyproject.toml, uv.lock     the project uv builds the venv from
#     src/kiss/**/*.pyc           the KISS Sorcar library, byte-compiled;
#                                 the ``.py`` sources are not installed
#     src/kiss/core/_version.py   the one source file of every install: the
#                                 version, which hatchling reads as text
#     with --dev only, kept as Python scripts (COMPILE_KEEP_SOURCE):
#     src/kiss/agents/seas/**.py  the bundled SEAs
#     src/kiss/**/*_sea.py        channel and cron SEAs
#     (and the /cron agent and the files sync_db and the memory sync
#     ship to a remote; a customer's install has them as ``.pyc``, each
#     SEA with a ``.declarations.json`` beside it that holds what the
#     app reads from a SEA's source)
#     src/kiss/webapp/media/  the webapp frontend kiss-web serves
#     singularity/                the private features, from a checkout that
#                                 has them (kiss.core.singularity; a release
#                                 has none): its Python packages without
#                                 their tests, byte-compiled like the
#                                 library, their SEAs kept as scripts
#                                 with --dev
#     .venv/                      the Python environment (``uv sync``)
#   ~/.local/bin/sorcar           the CLI (``uv run --directory ~/.kiss/kiss sorcar``;
#                                 on Windows also ``sorcar.cmd``)
#   ~/.local/bin/cloudflared      the public tunnel of the webapp
#   ~/.local/bin/rsorcar, sorcar-docker  with --dev only: launchers of the
#                                 checkout's scripts of those names
#
# Steps:
#   [1/5] Copy the project files into ~/.kiss/kiss (the library, the
#         SEAs and the webapp's ``media`` frontend; no tests).
#   [2/5] Build the Python environment with uv (installed when there is
#         none that can build it), and a development checkout's own
#         anew when it is on a Python line the app is not built on
#         (rebuild_checkout_venv).
#   [3/5] Byte-compile the library with the venv's own interpreter and
#         delete the compiled sources (see COMPILE_KEEP_SOURCE below).
#   [4/5] Install the ``sorcar`` CLI, Playwright's Chromium and cloudflared.
#   [5/5] Refresh ~/.kiss/MODEL_INFO.json, run the post-install hooks
#         (each brand hook's git checkout is first reset to its upstream,
#         so the branding steps run the brand's latest code) and
#         set the remote-access password; repeat steps 1-5 into every
#         other brand home on the machine (a ``~/.<brand>`` with
#         post-install hooks, or the home the existing service runs
#         from); start the kiss-web daemon -- the brand's app, not the
#         stock one, when there is a brand home: the one the service
#         runs from, else the first one installed -- then open the webapp as
#         a standalone app (kiss-app: a desktop launcher plus a Chromium
#         app-mode window; the browser when that is not possible) and,
#         for a VS Code user, retire the VS Code extension:
#         uninstall it, open the notice that VS Code is no longer
#         supported in their VS Code window, print it, and have the web
#         app show it (see "Retire the VS Code extension" below).
#   A customer's install then deletes the source code (remove_source_code).
#
# The daemon is started in the directory this script is run from ($HOME
# for a run from inside ~/.kiss: the curl bootstrap's clone, the app, and
# for a run from inside a tree that the run deletes; see
# daemon_work_dir).  That is only its process's current directory: its
# tasks run in the default working directory of Settings (config.json
# ``work_dir``), which a first installation sets to the home directory.
#
# Usage:
#   ./install.sh                  a customer's install; at a terminal: Ctrl-C
#                                 twice aborts the install
#   ./install.sh --dev            a developer's install: the source code stays
#   ./install.sh --customer       a customer's install also where the machine
#                                 has a developer's (has_dev_install), which
#                                 it replaces
#   ./install.sh --non-interactive  an automated caller: the run detaches from
#                                 the terminal's signals (see below)
#   ./install.sh --restart-only   install nothing; only (re)start kiss-web from
#                                 the app already in $KISS_HOME, serving the
#                                 directory it is run from -- how kiss-web
#                                 finishes a restart a run deferred
#   ./install.sh --deferred-update=PID  not for a terminal: the run that
#                                 kiss-web (process PID) makes of the whole
#                                 update a run left to it (one that moves
#                                 the app to another Python line), with no
#                                 task in flight and none admitted until it
#                                 ends
#
# Environment:
#   KISS_HOME            state directory (default ~/.kiss); the app goes in
#                        $KISS_HOME/<name without the leading dot> (~/.s10s/s10s),
#                        $KISS_HOME/kiss when the name has no leading dot
#   KISS_NONINTERACTIVE  same as --non-interactive
#   KISS_DEV_INSTALL     same as --dev (kiss-web's Update button sets it on
#                        a development install)
#   KISS_SKIP_LAUNCH     do not start kiss-web or open the webapp, and leave
#                        no update to a running kiss-web to make
#   KISS_NO_REVEAL       do not show the app's launcher in the file manager
#                        once the webapp's window is open
#   KISS_WEB_PORT        port of the kiss-web daemon (default 8787)
#   KISS_CODE_CLI        the one editor CLI to retire the VS Code extension
#                        with (default: code, code-insiders, cursor and
#                        code-server on PATH); empty for none
#   _KISS_BRAND_PASS     set by this script on the nested run it makes
#                        into another brand home (see step [5/5])
#
# The first run sets a random remote-access password (stored as
# ``remote_password`` in $KISS_HOME/config.json, where the Settings page
# shows it); every later run keeps it, so an update never invalidates
# the password your devices know.  It is printed in a box of ``*`` at
# the end of every run, on the terminal only, never in the log.  For a
# new one, run ``$KISS_HOME/kiss/.venv/bin/python -m
# kiss.core.remote_password --rotate``.
#
# Re-running the script updates the app in place: the app directory is
# rebuilt from the checkout this script lives in, the venv is re-synced
# and the daemon is restarted -- never while it reports tasks in flight:
# the restart is then deferred, and the daemon finishes it by itself once
# its tasks are done (record_deferred_restart).  An update that moves the
# app to another Python line would break a daemon that keeps running:
# a running daemon makes that update itself, once no task is in flight
# and with none admitted meanwhile (leave_update_to_kiss_web).
# The daemon's Update button and the curl bootstrap (scripts/install.sh)
# both run this script from the ``~/.kiss/kiss_ai`` checkout.

# The remote webapp's Terminal tab is a shell the kiss-web daemon forks
# (src/kiss/server/terminal_tab.py); so are the daemon's Update button
# and a Sorcar task's shell tool.  On Linux the daemon is the systemd
# user service ``kiss-web.service``, and a service's children stay in
# its control group however they detach: ``setsid`` (the perl re-exec
# below) changes the session, never the cgroup.  ``systemctl --user stop
# kiss-web.service`` — which the runtime setup at the end of this script
# runs to bring up the rebuilt daemon — SIGTERMs *every* process of that
# group (systemd's ``KillMode=control-group``), so the script killed
# itself: "Terminated" twice, then ``handle_interrupt`` reading the
# second signal as a confirmed abort.
#
# ``systemd-run --user --scope`` moves a process into a transient scope
# unit of its own: systemd-run registers the scope for its own pid and
# ``exec``s the payload in place, so the pid, the controlling terminal,
# stdio and every open fd stay as they are — the same trick
# web_server.py uses to keep cloudflared alive across a restart.
# ``_KISS_HOST_SERVICE`` names the service the script escaped from; the
# re-exec'd copy sees it and does not loop, and the runtime setup uses
# it to warn that the terminal closes with the daemon.  Any failure (no
# systemd, no user manager) falls through to the previous behaviour.
#
# scripts/install.sh, the curl bootstrap that holds the update lock and
# waits for this script, carries the identical block (a test keeps the
# two the same): were it left behind in the group, the stop below would
# hang until systemd gave up on it and SIGKILLed it, dropping the lock
# mid-install.  Piped in by ``curl ... | bash`` it has no ``$0`` file
# to re-run, hence the ``bash -s`` branch.
# BEGIN: kiss-service-cgroup-escape  (tests extract this block verbatim)
systemd_service_cgroup() {
    # Print the ``*.service`` unit owning this process's control group
    # per cgroup file $1 (default /proc/self/cgroup), or nothing.  Only
    # the last path component counts, and ``user@UID.service`` never
    # (every user process sits under it; a cgroup v1 controller line can
    # end there); a transient scope ends in ``.scope``.
    sed -n '\|/user@[^/]*\.service$|d; s|.*/\([^/]*\.service\)$|\1|p' \
        "${1:-/proc/self/cgroup}" 2>/dev/null | head -n 1
}
if [ -z "${_KISS_HOST_SERVICE:-}" ] && command -v systemd-run >/dev/null 2>&1 \
    && { [ -f "$0" ] || [ ! -t 0 ]; }; then
    _kiss_host_service="$(systemd_service_cgroup)"
    if [ -n "$_kiss_host_service" ] \
        && systemd-run --user --scope --quiet --collect -- true 2>/dev/null; then
        export _KISS_HOST_SERVICE="$_kiss_host_service"
        if [ -f "$0" ]; then
            exec systemd-run --user --scope --quiet --collect \
                --description="install.sh (moved out of $_kiss_host_service)" \
                -- bash "$0" "$@"
        fi
        # The script is stdin (``curl ... | bash``).  Bash reads a pipe
        # one byte at a time and seeks a file back to where it stopped
        # before running any command, so everything after this block is
        # still unread there: the new bash carries on right after it.
        exec systemd-run --user --scope --quiet --collect \
            --description="install.sh (moved out of $_kiss_host_service)" \
            -- bash -s -- "$@"
    fi
    unset _kiss_host_service
fi
# END: kiss-service-cgroup-escape
#
# ---------------------------------------------------------------------------
# Interactive mode (the default at a terminal)
# ---------------------------------------------------------------------------
# The script asks no question in either mode.  The tool the install
# cannot proceed without (uv) is installed when missing, and an
# already-installed tool is used as-is — this script never upgrades
# third-party software.  The mode only decides how the run treats the
# terminal: an interactive run stays attached to it (Ctrl-C twice
# aborts, see ``handle_interrupt``), a non-interactive one moves into a
# session of its own first (the re-exec below) so that no terminal
# signal can cut it short.
#
# ``_KISS_INTERACTIVE`` is 0 when
#
# * ``--non-interactive`` is passed or ``KISS_NONINTERACTIVE`` is set —
#   what an automated caller does; or
# * ``/dev/tty`` cannot be opened, i.e. there is no terminal
#   (cron, CI, a daemon), including inside the detached re-exec below.
# BEGIN: kiss-interactive-mode
_KISS_INTERACTIVE=1
if [ -n "${KISS_NONINTERACTIVE:-}" ]; then
    _KISS_INTERACTIVE=0
fi
for _kiss_arg in "$@"; do
    if [ "$_kiss_arg" = "--non-interactive" ]; then
        _KISS_INTERACTIVE=0
    fi
done
unset _kiss_arg
if [ "$_KISS_INTERACTIVE" = 1 ] && ! { : </dev/tty; } 2>/dev/null; then
    _KISS_INTERACTIVE=0
fi
# END: kiss-interactive-mode
#
# BEGIN: kiss-new-session-reexec  (tests extract this block verbatim)
if [ -z "${_KISS_NEW_SESSION:-}" ] && [ "${_KISS_INTERACTIVE:-0}" != 1 ] && command -v perl >/dev/null 2>&1; then
    # Probe POSIX::setsid availability before committing to the re-exec —
    # if perl is present but the POSIX module fails to load (custom
    # micro-perl builds), fall through to the trap-only path.
    if perl -e 'use POSIX qw(setsid); exit 0' >/dev/null 2>&1; then
        export _KISS_NEW_SESSION=1
        # ``exec`` replaces the current bash with perl so a stray SIGINT to
        # the original terminal's process group hits perl (which ignores it)
        # rather than this bash (which would default-terminate).  The
        # heredoc is the perl program; ``$0`` and ``$@`` are passed as
        # positional args so the child can re-exec ``bash <script> <args>``.
        exec /usr/bin/env perl - "$0" "$@" <<'KISS_PERL_REEXEC'
use strict;
use warnings;
use POSIX ();

my $script = shift @ARGV;

# Parent: ignore every terminal-driven signal so that even if the
# original PTY injects ``\x03`` (SIGINT) or closes (SIGHUP), or
# something kills our pgrp with SIGTERM, the waitpid loop below
# continues undisturbed until the install child finishes.  Ignored
# BEFORE the fork: set after it, a signal sent once the child runs
# could still kill this parent first.  The child restores what it
# inherited (bash cannot trap a signal ignored at its start) only once
# it has left the original session, so no group signal reaches it first.
my %inherited = map { $_ => ($SIG{$_} // "DEFAULT") } qw(INT TERM HUP QUIT);
$SIG{$_} = "IGNORE" for keys %inherited;

my $pid = fork();
die "kiss-install: fork failed: $!\n" unless defined $pid;

if ($pid == 0) {
    # Child: create a brand-new session with no controlling terminal so
    # the kernel cannot deliver terminal-driven signals (SIGINT from
    # ``\x03``, SIGHUP from PTY close) to this process or any of its
    # descendants.  POSIX::setsid only fails with EPERM for a process
    # group leader; we just forked so we are not the leader.
    POSIX::setsid() or die "kiss-install: setsid failed: $!\n";
    # Reopen STDIN from /dev/null.  The detached session has no
    # controlling TTY anyway, but explicit /dev/null prevents any
    # accidental read() blocking on the dead inherited FD.  STDOUT and
    # STDERR are inherited unchanged so the user still sees progress
    # in the original terminal.
    open(STDIN, "<", "/dev/null") or die "kiss-install: reopen stdin: $!\n";
    $SIG{$_} = $inherited{$_} for keys %inherited;
    exec { "bash" } "bash", $script, @ARGV
        or die "kiss-install: exec bash failed: $!\n";
}

my $status;
while (1) {
    my $w = waitpid($pid, 0);
    if ($w == $pid) { $status = $?; last; }
    # waitpid returns -1 with EINTR if a signal interrupted it even
    # though we asked the kernel to ignore those signals (very rare —
    # only on some platforms for SIGCHLD races).  Just retry.
    next if $w == -1 && $!{EINTR};
    # ECHILD = the child already reaped (shouldn't happen given we did
    # not set $SIG{CHLD} = "IGNORE", but be defensive).
    if ($w == -1) { $status = 0; last; }
}

if (($status & 0xff) == 0) {
    # Normal exit — forward exit code.
    exit($status >> 8);
} else {
    # Killed by signal — surface as 128+signum so callers can tell.
    exit(128 + ($status & 0x7f));
}
KISS_PERL_REEXEC
    fi
fi
# END: kiss-new-session-reexec

# `pipefail` is required so any internal pipeline whose tail is `tee` (or
# any always-zero command, like the ``tar | tar`` copy below) propagates a
# non-zero exit from its body instead of returning the tail's status.
set -eo pipefail

# A CDPATH of the caller's shell makes ``cd`` print the directory it found
# there: every "$(cd ... && pwd)" below would then hold two lines.
unset CDPATH

# On Windows the home directory is the user's profile: that is where the
# app keeps its state (Python's ``Path.home()``), while Git Bash can take
# HOME from elsewhere (HOMEDRIVE and HOMEPATH name a network drive on a
# PC that belongs to a domain).
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        [ -z "${USERPROFILE:-}" ] || HOME="$(cygpath -u "$USERPROFILE")"
        export HOME
        ;;
esac

# ---------------------------------------------------------------------------
# A Mac without Apple's developer tools
#
# On a Mac that has neither Xcode nor the Command Line Tools,
# /usr/bin/git, /usr/bin/python3, install_name_tool, make, cc and some
# seventy other commands are stubs.  Running one does not just fail: it
# opens the system dialog 'The "git" command requires the command line
# developer tools. Would you like to install the tools now?'.  This
# script asks git for the checkout's files, and uv runs /usr/bin/python3
# (interpreter discovery) and install_name_tool (after it installs a
# managed Python, astral-sh/uv#14893) on its own, so an install on such
# a Mac opened that dialog several times.
#
# The stubs look the tools up in the active developer directory, and
# DEVELOPER_DIR overrides it (xcode-select(1)).  Pointed at a directory
# that does not exist, a stub prints "xcrun: error: missing DEVELOPER_DIR
# path" and exits 1 at once, with no dialog: every caller here already
# treats that as "the tool is not there".  The directory named is where
# the Command Line Tools install themselves, so the stubs start working
# without another change the day the user installs them.
#
# ``xcode-select -p`` alone does not tell: it repeats a DEVELOPER_DIR it
# inherits (the kiss-web daemon exports the same one, see
# kiss/core/macos_developer_tools.py, and its Update button runs this
# script), hence the test that the directory is there.
#
# scripts/install.sh carries the identical block (a test keeps the two
# the same): it runs git before it hands over to this script.
# BEGIN: kiss-macos-developer-tools  (tests extract this block verbatim)
macos_developer_tools_missing() {
    # True on a Mac with neither Xcode nor the Command Line Tools.
    local dir
    [ "$(uname -s)" = Darwin ] || return 1
    dir="$(xcode-select -p 2>/dev/null)" || return 0
    [ ! -d "$dir" ]
}
if macos_developer_tools_missing; then
    export DEVELOPER_DIR=/Library/Developer/CommandLineTools
fi
# END: kiss-macos-developer-tools

# ``--restart-only``: kiss-web finishing the restart an earlier run
# deferred because tasks were in flight (record_deferred_restart).  The
# app is installed already; the run only (re)starts the daemon from it.
# Read before the update lock below, which such a run waits for.
# ``--deferred-update=PID``: kiss-web, process PID, making the whole
# update an earlier run left to it (leave_update_to_kiss_web).  A flag and
# never a variable of the environment: the daemon this run starts must
# not inherit it.
# ``--dev``: a developer's install, which keeps the source code; without
# it the install is a customer's (see "Development and customer
# installs"), and ``--customer`` asks for that one by name.  _KISS_MODE
# is empty or the one of the two that was given (the last, of several),
# as the nested runs of this script get it.  KISS_DEV_INSTALL in the
# environment says the same as ``--dev``: kiss-web's Update button sets
# it, because the bootstrap of a clone made before the flag existed hands
# no argument over.  It is read here and removed, so that nothing this
# run starts (the daemon, the shells of its tasks) inherits it and
# installs a development build unasked.
_KISS_RESTART_ONLY=0
unset _KISS_DEFERRED_UPDATE
_KISS_DEFERRED_UPDATE=""
_KISS_MODE=""
[ -z "${KISS_DEV_INSTALL:-}" ] || _KISS_MODE="--dev"
unset KISS_DEV_INSTALL
for _kiss_arg in "$@"; do
    case "$_kiss_arg" in
        --restart-only) _KISS_RESTART_ONLY=1 ;;
        --deferred-update=*) _KISS_DEFERRED_UPDATE="${_kiss_arg#*=}" ;;
        --dev|--customer) _KISS_MODE="$_kiss_arg" ;;
    esac
done
unset _kiss_arg

# ---------------------------------------------------------------------------
# Cross-process update lock — the same lock as install.sh and
# scripts/install.sh.
#
# Two installers at once (this script and install.sh, or two runs of this
# script) would race each other's copy into ~/.kiss/kiss, uv sync and
# daemon restart.  scripts/install.sh holds the lock for its whole
# lifetime and exports KISS_UPDATE_LOCK_HELD=1 before handing over to an
# installer; callers that run this script directly get the same
# protection here.
#
# The lock is a kernel advisory lock (flock(2)) on $HOME/.kiss/.update.lock
# -- $HOME, not $KISS_HOME, because the resources it protects (the
# checkout under ~/.kiss/kiss_ai, ~/.local/bin/sorcar) follow $HOME.  Bash keeps the file open on fd 9 for its whole lifetime; perl
# (already required by the re-exec above; flock(1) is not on macOS) locks
# that very open file description, so the lock persists after perl exits
# and the kernel drops it when this process dies, however it dies -- no
# EXIT trap, no stale lock to break.  The pid in the file only feeds the
# refusal message.  fd 9 must not leak into long-lived children (the
# kiss-web daemon, anything a step leaves behind): every launch line
# below closes it with ``9>&-``.
#
# Placement matters: this block sits AFTER the new-session re-exec above, so
# the lock is taken (and its pid recorded) by the detached bash that does
# the work — the parent ``exec``s perl and never reaches this line — and
# after ``set -eo pipefail`` because the tests that exercise the re-exec
# block paste everything up to that line into a harness run under the
# real ``$HOME``, which must never take a real lock.
# ---------------------------------------------------------------------------
# BEGIN: kiss-update-lock
_kiss_lock_file="$HOME/.kiss/.update.lock"

acquire_update_lock() {
    local holder attempt
    mkdir -p "$HOME/.kiss"
    exec 9>>"$_kiss_lock_file"
    if ! perl -e 'use Fcntl qw(:flock); open(my $f, ">&=", 9) or exit 2; exit(flock($f, LOCK_EX | LOCK_NB) ? 0 : 1)'; then
        # The winner writes its pid right after locking; give it a moment.
        # Until then the file still names the previous run's (dead) holder:
        # the kernel released that lock on exit but nothing clears the pid.
        for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
            holder=$(cat "$_kiss_lock_file" 2>/dev/null || true)
            [ -n "$holder" ] && kill -0 "$holder" 2>/dev/null && break
            sleep 0.05
        done
        if [ "$_KISS_RESTART_ONLY" != 1 ] && [ -z "$_KISS_DEFERRED_UPDATE" ]; then
            echo "another KISS update is already running (pid ${holder:-unknown}); exiting." >&2
            exit 1
        fi
        # A deferred restart waits instead: the run that deferred it may
        # still be finishing.  Any run holding the lock leaves an app on
        # disk to restart onto, and a daemon it restarted meanwhile is left
        # running (restart_kiss_web_locked compares fingerprints).  So does
        # an update left to kiss-web: the daemon took its record, and a
        # run that gave up here would leave nothing to make it from.
        echo "   Waiting for the KISS update running as pid ${holder:-unknown} to finish..."
        perl -e 'use Fcntl qw(:flock); open(my $f, ">&=", 9) or exit 2; exit(flock($f, LOCK_EX) ? 0 : 1)' \
            || exit 1
    fi
    echo "$$" > "$_kiss_lock_file"
    export KISS_UPDATE_LOCK_HELD=1
}

if [ -z "${KISS_UPDATE_LOCK_HELD:-}" ]; then
    acquire_update_lock
fi
# The marker's only consumer is the lock decision above: this script hands
# over to no further installer, so drop it now.  Left exported it would
# leak into every long-lived child (the kiss-web daemon), whose OWN later
# update runs would then skip acquire_update_lock entirely — with the
# original lock long gone.
unset KISS_UPDATE_LOCK_HELD
# END: kiss-update-lock

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

# ---------------------------------------------------------------------------
# Development and customer installs
#
# ``./install.sh --dev`` is a developer's install: the source code stays
# where it is, the SEAs are installed as Python scripts, and the state
# directory gets the file DEV_INSTALL_MARK, by which the app knows a
# developer's machine (kiss.core.config.dev_install): the
# /sync_history_and_memory SEA copies the task history and the memory
# between the machines that have that file, and to or from no other.
#
# Without ``--dev`` the install is a customer's, and only the binaries of
# KISS Sorcar stay on the machine: every Python module of the app is
# byte-compiled (COMPILE_KEEP_SOURCE), and the run ends by deleting the
# source code (remove_source_code): the tree it is run from and the
# copies an installer made.  A tree that holds work of the user's is kept,
# with a warning (unsaved_work).
#
# A developer's install is not turned into a customer's unasked: where
# a state directory the run installs into has one (has_dev_install), a
# run without ``--dev`` stops before it installs or deletes anything.
# Every tool of a developer's that was installed before ``--dev``
# existed runs this script without it, in a checkout that such a run
# would delete.  ``--customer`` is the customer's install asked for by
# name: it replaces the developer's.
#
# A ``--restart-only`` run installs nothing and is neither: the daemon of
# a version from before ``--dev`` starts it without the flag.  It deletes
# the tree only where the customer's run that left the restart to it put
# the file REMOVE_AFTER_RESTART_MARK.
# ---------------------------------------------------------------------------
# BEGIN: kiss-install-mode  (tests extract this block verbatim)
DEV_INSTALL_MARK=".dev-install"
REMOVE_AFTER_RESTART_MARK=".remove-after-restart"

dev_install() {
    # Whether this run is a developer's install (``--dev``).
    [ "${_KISS_MODE:-}" = --dev ]
}

has_dev_install() {
    # Whether state directory $1 has a developer's install already: one
    # that ``--dev`` made (DEV_INSTALL_MARK), or one from before that
    # flag existed, when every install was a developer's -- its library
    # is compiled and its SEAs are scripts -- that was made as a
    # developer makes one: from a checkout of the user's, as this run is,
    # and not from a copy an installer made (installer_owns).
    local app
    [ ! -e "$1/$DEV_INSTALL_MARK" ] || return 0
    app="$(app_dir_of "$1")"
    [ -e "$PROJECT_DIR/.git" ] && ! installer_owns "$PROJECT_DIR" \
        && [ -e "$app/src/kiss/__init__.pyc" ] \
        && [ -e "$app/src/kiss/agents/seas/__init__.py" ]
}

removes_source() {
    # Whether the tree this script is run from is deleted once the
    # install this run belongs to is done.
    if [ "${_KISS_RESTART_ONLY:-0}" = 1 ]; then
        [ -f "$PROJECT_DIR/$REMOVE_AFTER_RESTART_MARK" ]
    else
        ! dev_install
    fi
}
# END: kiss-install-mode

BIN_DIR="$HOME/.local/bin"
LOG_DIR="$HOME/.kiss"
LOG_FILE="$LOG_DIR/install.log"
# Name of the state directory under $HOME the build being installed uses
# when $KISS_HOME is unset: ``home_dir`` of the brand overlay
# (.brand/brand.json, see copy_brand_overlay below) when there is one,
# else of the checkout's own media/brand.json -- ``.kiss`` for stock KISS
# Sorcar.  The same key drives kiss.core.config.kiss_home(), so the
# installer puts the app, the progress file and MODEL_INFO.json where the
# installed product reads them.  Anything but a single path component
# falls back to .kiss.
brand_field() {
    # Print string field $1 of brand.json $2, or without $2 of the
    # checkout's brand.json (the .brand/ overlay first); nothing when no
    # file defines it.
    local file files=("$PROJECT_DIR/.brand/brand.json" "$PROJECT_DIR/src/kiss/webapp/media/brand.json")
    [ -z "${2:-}" ] || files=("$2")
    for file in "${files[@]}"; do
        [ -f "$file" ] || continue
        tr -d '\n\r' < "$file" | sed -n "s/.*\"$1\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p"
        return 0
    done
}
brand_home_dir_name() {
    local name
    name="$(brand_field home_dir)"
    case "$name" in
        ""|.|..|*/*|*\\*) echo ".kiss" ;;
        *) echo "$name" ;;
    esac
}
BRAND_HOME_DIR_NAME="$(brand_home_dir_name)"
BRAND_PRODUCT_NAME="$(brand_field product_name)"
BRAND_PRODUCT_NAME="${BRAND_PRODUCT_NAME:-KISS Sorcar}"
# The state directory ($KISS_HOME, else ~/<home_dir>).  The app and the
# progress file below must land here, not in a hard-coded $HOME/.kiss, or
# a custom-KISS_HOME install never sees them.  A relative KISS_HOME is one
# of the directory this script is run from: tar and uv are sent to other
# directories, and the daemon runs in yet another.  On Windows a home
# that begins with a drive letter or a backslash is left as it is spelled,
# as it always was (also one rooted on the current drive, ``\x``).
anchor_kiss_home() {
    case "$KISS_HOME" in
        /*) return 0 ;;
        \\*|[A-Za-z]:[\\/]*)
            case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) return 0 ;; esac ;;
    esac
    KISS_HOME="$PWD/$KISS_HOME"
}
[ -z "${KISS_HOME:-}" ] || anchor_kiss_home
KISS_HOME_DIR="${KISS_HOME:-$HOME/$BRAND_HOME_DIR_NAME}"
# The current directory the kiss-web daemon is started in: where this
# script was run from, unless that is inside a state directory -- the
# daemon's own update runs the curl bootstrap from its clone,
# ~/.kiss/kiss_ai, and the retired VS Code extension's Update button did
# the same -- or inside the tree of this script when the install deletes
# it (removes_source).  Those runs start it in $HOME instead.  The
# directory its tasks run in is not this one but the stored ``work_dir``
# (the home directory until the user chooses another in Settings).
daemon_work_dir() {
    # Physical paths: a symlinked $HOME (macOS /var -> /private/var) must
    # still match.
    local here stock state tree
    here="$(pwd -P)"
    stock="$(cd "$HOME/.kiss" 2>/dev/null && pwd -P)" || stock="$HOME/.kiss"
    state="$(cd "$KISS_HOME_DIR" 2>/dev/null && pwd -P)" || state="$KISS_HOME_DIR"
    tree="$stock"
    ! removes_source || tree="$(cd "$PROJECT_DIR" && pwd -P)"
    case "$here/" in
        "$stock/"*|"$state/"*|"$tree/"*) echo "$HOME" ;;
        *) echo "$PWD" ;;
    esac
}
USER_PWD="$(daemon_work_dir)"
# Current install step, for anything watching the install (the daemon's
# update log tails this script; ``cat`` the file to see where a detached
# run is).  Line 1 is this script's pid, line 2 the step text.  The EXIT
# trap below removes the file when the install ends.
PROGRESS_FILE="$KISS_HOME_DIR/.install-progress"
# Where the app is installed: the directory of the state directory named
# after it without the leading dot, ~/.kiss/kiss for stock KISS Sorcar
# and ~/.s10s/s10s for a brand whose home is ~/.s10s (a state directory
# not named that way, KISS_HOME=/opt/sorcar, keeps the stock name,
# /opt/sorcar/kiss).  Everything the runtime needs lives here (project
# files, byte-compiled library, SEAs, frontend, venv); ``~/.kiss/kiss_ai``
# next to it is the checkout the curl bootstrap clones and is not touched.
app_dir_of() {
    # Print the app directory of state directory $1.
    local name="${1%/}"
    name="${name##*/}"
    case "$name" in
        ..) echo "$1/kiss" ;;
        .?*) echo "$1/${name#.}" ;;
        *) echo "$1/kiss" ;;
    esac
}
APP_DIR="$(app_dir_of "$KISS_HOME_DIR")"
# Every failure of this run, one line each (``warn``, ``fail`` and the
# EXIT trap), for the daemon that runs afterwards: kiss-web shows the
# file's lines as a notification in the web app (see
# kiss/server/install_problems.py).  A run starts afresh; a run with no
# failure leaves no file, so a previous run's problems are not reported
# again once an update succeeds.  A ``--restart-only`` run keeps them:
# they are the deferred run's, for the daemon it restarts to report.
PROBLEMS_FILE="$KISS_HOME_DIR/.install-problems"

mkdir -p "$BIN_DIR" "$LOG_DIR" "$KISS_HOME_DIR"
[ "$_KISS_RESTART_ONLY" = 1 ] || rm -f "$PROBLEMS_FILE"
export PATH="$BIN_DIR:$PATH"

# BEGIN: kiss-install-problems  (tests extract this block verbatim)
record_problem() {
    # Append failure $1 to PROBLEMS_FILE (best effort: an unwritable state
    # directory must not fail the install).
    [ -n "${PROBLEMS_FILE:-}" ] || return 0
    printf '%s\n' "$1" >> "$PROBLEMS_FILE" 2>/dev/null || true
}
warn() {
    # Print "   WARNING: $*" and record it; the install carries on.
    echo "   WARNING: $*"
    record_problem "WARNING: $*"
}
fail() {
    # Print "   ERROR: $*", record it and stop the install.
    echo "   ERROR: $*"
    record_problem "ERROR: $*"
    FAILED=1
    exit 1
}
# END: kiss-install-problems

# ---------------------------------------------------------------------------
# Signal handling (as in install.sh)
#
# ``uv sync`` and the Playwright download can sit silent for tens of
# seconds — long enough for a stray signal (a backgrounded shell, a
# sleeping laptop, a closed terminal tab) to kill the script just as it
# was about to make progress.  Trap SIGINT/SIGTERM at the bash level so a
# single stray signal prints a diagnostic instead of silently
# terminating; a *second* signal within 3 s is honored as a real abort.
#
# The trap alone is not enough: the signal is delivered to the entire
# foreground process group, so a wrapped child that does not trap SIGINT
# itself dies at once, which makes the ``wait`` in ``run_with_heartbeat``
# return non-zero and ``set -e`` abort the install.  Hence
# ``run_with_heartbeat`` spawns the wrapped command inside a subshell that
# sets ``trap '' INT TERM`` and then ``exec``s the binary: a signal
# *ignored* at exec time stays ignored in the new process.  A confirmed
# double-Ctrl+C in ``handle_interrupt`` kills the tracked child explicitly.
# ---------------------------------------------------------------------------
LAST_SIGNAL_TS=0
# PID of the wrapped command currently running under ``run_with_heartbeat``
# — used by ``handle_interrupt`` to forcibly stop it on a confirmed
# double-interrupt (since the child ignores SIGINT by design).
CURRENT_CMD_PID=""
# PID of that command's heartbeat subshell, stopped alongside it on abort
# so it does not outlive the script by up to one HEARTBEAT_INTERVAL.
CURRENT_HB_PID=""
# The notice goes to stderr: the trap runs after whatever foreground
# command the signal hit, and when that command's stdout was a file
# (``list_app_files > "$list"``) the notice would otherwise land in it.
handle_interrupt() {
    local now
    now=$(date +%s)
    if [ $((now - LAST_SIGNAL_TS)) -lt 3 ]; then
        echo ""
        echo "   Second interrupt received — aborting install."
        if [ -n "$CURRENT_CMD_PID" ]; then
            # The wrapped command ignores SIGINT (``trap '' INT TERM`` in
            # its subshell), so SIGINT alone would do nothing.  Send
            # SIGTERM, give it a moment to clean up, then SIGKILL.
            kill -TERM "$CURRENT_CMD_PID" 2>/dev/null || true
            sleep 1
            kill -KILL "$CURRENT_CMD_PID" 2>/dev/null || true
        fi
        if [ -n "$CURRENT_HB_PID" ]; then
            kill "$CURRENT_HB_PID" 2>/dev/null || true
        fi
        echo "   Re-run 'bash $0' to resume; the Python environment is preserved."
        exit 130
    fi
    LAST_SIGNAL_TS=$now
    echo ""
    echo "   ⚠ Interrupt received but ignored — uv and Playwright can sit"
    echo "      silent for 30-60 s while they download or extract.  Press"
    echo "      Ctrl+C again within 3 s to really abort."
} >&2

# Re-route stdout/stderr to the log file when the controlling terminal
# closes (SIGHUP).  This matters when the script runs in a terminal the
# kiss-web daemon hosts (the webapp's Terminal tab): restarting the daemon
# in step [5/5] closes that terminal, first writing ``\x03`` (Ctrl+C) to
# the PTY (caught by ``handle_interrupt`` above) and then closing the PTY
# (SIGHUP).  Without this trap the SIGHUP kills bash mid-step.
# Every fd still on the dead PTY is moved off it: stdin to /dev/null and
# the saved terminal (fd 3, the password box's) to /dev/null as well,
# because once the terminal's shell has exited the PTY is revoked and
# any use of it fails with EBADF (macOS) or EIO: a child started with
# that stdin dies at once (``kiss-app`` in step [5/5]: ``Fatal Python
# error: init_sys_streams``), and ``echo >&3`` fails, which ``set -e``
# turns into a failed install.  ``TERMINAL_GONE`` tells the end of the
# script that the password box had nowhere to go.  ``|| true`` keeps
# ``set -e`` from killing the script if the re-route itself fails.
# BEGIN: kiss-hup-trap  (tests extract this block verbatim)
TERMINAL_GONE=0
handle_hup() {
    exec </dev/null >>"$LOG_FILE" 2>&1 3>/dev/null || true
    if [ "$TERMINAL_GONE" = 1 ]; then
        return 0
    fi
    TERMINAL_GONE=1
    echo ""
    echo "   ⚠ Controlling terminal closed (SIGHUP) — continuing with"
    echo "      output redirected to $LOG_FILE only."
}
trap handle_hup HUP
# END: kiss-hup-trap
trap handle_interrupt INT TERM

# Print a step banner and publish the step to PROGRESS_FILE (see there).
# Publishing is best-effort: an unwritable $KISS_HOME must not fail the
# install.
CURRENT_STEP="starting"
report_step() {
    echo ">>> $1"
    CURRENT_STEP="$1"
    publish_step "$1"
}
publish_step() {
    # Write, then rename: a poll must never read a truncated file, which
    # would look like the install had ended.
    { printf '%s\n%s\n' "$$" "$1" > "$PROGRESS_FILE.tmp" \
        && mv -f "$PROGRESS_FILE.tmp" "$PROGRESS_FILE"; } 2>/dev/null || true
}
# KISS_WEB_RESTART_LOCK_HELD names the kiss-web restart lock this script
# holds, if any (acquire_kiss_web_restart_lock below); released here so an
# aborted run does not leave the daemon locked out of restarting.
KISS_WEB_RESTART_LOCK_HELD=""
# BEGIN: kiss-exit-trap  (tests extract this block verbatim)
on_exit() {
    # The EXIT trap: a run that stops with a status (``set -e`` on an
    # unexpected failure, an abort) that ``fail`` did not already record
    # is recorded with the step it was in.
    local rc=$1
    if [ "$rc" -ne 0 ] && [ -z "${FAILED:-}" ]; then
        record_problem "ERROR: the install stopped with status $rc during: $CURRENT_STEP"
    fi
    rm -f "$PROGRESS_FILE" "$PROGRESS_FILE.tmp"
    [ -z "$KISS_WEB_RESTART_LOCK_HELD" ] || release_kiss_web_restart_lock "$KISS_WEB_RESTART_LOCK_HELD"
    # A run that ends while it builds the checkout's own environment
    # anew puts the one it moved aside back (rebuild_checkout_venv).
    [ -z "${CHECKOUT_VENV_MOVED:-}" ] || restore_checkout_venv || true
}
trap 'on_exit $?' EXIT
# END: kiss-exit-trap

# Run "$@" while printing a heartbeat every HEARTBEAT_INTERVAL seconds so
# the user can tell the install is still working.  Without this ``uv sync``
# can sit silent for ~1 min and look hung.  Exit code is forwarded from
# the wrapped command.
HEARTBEAT_INTERVAL="${KISS_HEARTBEAT_INTERVAL:-15}"
run_with_heartbeat() {
    local label="$1"
    shift
    local start
    start=$(date +%s)
    # Run the command inside a subshell that ignores SIGINT/SIGTERM, then
    # ``exec`` the real binary.  POSIX says SIG_IGN survives exec, so the
    # command and every descendant inherit "ignore" for INT/TERM — a stray
    # signal delivered to this script's terminal process group can no
    # longer kill them.  The trap above remains the only way to actually
    # stop the install (double-Ctrl+C).
    ( trap '' INT TERM; exec "$@" ) 9>&- &
    local cmd_pid=$!
    CURRENT_CMD_PID=$cmd_pid
    # Heartbeat loop runs in its own subshell so a failing ``sleep`` (rare)
    # cannot abort the parent script under ``set -e``.  The parent's
    # cleanup at end-of-function stops it with SIGTERM; the TERM trap
    # takes the current ``sleep`` down with it.  Without the trap bash
    # would die but leave that ``sleep`` (a foreground child blocked for
    # up to HEARTBEAT_INTERVAL seconds) orphaned after every wrapped
    # command.  A stray SIGINT cannot reach this subshell: bash starts
    # background jobs with SIGINT ignored, and the wrapped command stays
    # alive via its own SIG_IGN above.
    (
        set +e
        hb_sleep_pid=""
        trap 'kill "$hb_sleep_pid" 2>/dev/null; wait "$hb_sleep_pid" 2>/dev/null; exit 0' TERM
        while kill -0 "$cmd_pid" 2>/dev/null; do
            sleep "$HEARTBEAT_INTERVAL" &
            hb_sleep_pid=$!
            wait "$hb_sleep_pid"
            if kill -0 "$cmd_pid" 2>/dev/null; then
                local elapsed=$(( $(date +%s) - start ))
                printf "   … %s still running (%ds elapsed)\n" "$label" "$elapsed"
            fi
        done
    ) 9>&- &
    local hb_pid=$!
    CURRENT_HB_PID=$hb_pid
    # Use ``+e`` so a non-zero exit from the wrapped command is returned to
    # the caller instead of aborting the whole script — callers need to
    # inspect the exit code.  ``wait`` itself
    # can also return early under signal delivery; loop until the child
    # is actually gone so a stray signal during this exact instant cannot
    # leave the caller seeing a bogus non-zero rc while the child keeps
    # running.
    set +e
    local rc
    while :; do
        wait "$cmd_pid"
        rc=$?
        # ``wait`` returns >128 when interrupted by a trapped signal but
        # the child is still alive.  Detect that case and keep waiting.
        if [ $rc -gt 128 ] && kill -0 "$cmd_pid" 2>/dev/null; then
            continue
        fi
        break
    done
    set -e
    CURRENT_CMD_PID=""
    CURRENT_HB_PID=""
    kill "$hb_pid" 2>/dev/null || true
    wait "$hb_pid" 2>/dev/null || true
    return $rc
}

# The platform: Darwin, Linux or Windows.  Git Bash reports its MSYS
# runtime (``MINGW64_NT-10.0-26100``), as do MSYS2 and Cygwin shells.
OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS" in
    Darwin|Linux) ;;
    MINGW*|MSYS*|CYGWIN*) OS=Windows ;;
    *)  fail "Unsupported OS: $OS" ;;
esac

case "$ARCH" in
    x86_64|aarch64|arm64) ;;
    *)  fail "Unsupported architecture: $ARCH" ;;
esac

if ! command -v curl &>/dev/null && ! command -v wget &>/dev/null; then
    fail "curl or wget is required but neither was found. Please install one of them first."
fi

# Git Bash hands a path to a Windows program (uv, Python) in Windows
# spelling, except a path that holds an apostrophe: that one it passes on
# as it is, and the program does not find it.
if [ "$OS" = Windows ]; then
    case "$HOME$PROJECT_DIR" in
        *\'*) fail "${BRAND_PRODUCT_NAME:-KISS Sorcar} cannot be installed from or into a folder whose name holds an apostrophe ($HOME, $PROJECT_DIR)." ;;
    esac
fi

# ---------------------------------------------------------------------------
# Runtime setup (as in install.sh, with the app directory as the project)
# ---------------------------------------------------------------------------
# The daemon is restarted under the same rules as install.sh: never while
# the running daemon reports tasks in flight, and not at all when it is
# healthy and already runs this exact runtime (that keeps its public
# tunnel URL).
# BEGIN: kiss-runtime-setup
# kiss-web always listens on 8787; the override exists for the tests.
KISS_WEB_PORT="${KISS_WEB_PORT:-8787}"

# BEGIN: kiss-platform  (tests extract this block verbatim)
on_windows() {
    # True in Git Bash (or an MSYS2 or Cygwin shell) on Windows.
    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*) return 0 ;;
    esac
    return 1
}

# Where a venv keeps its programs: ``bin`` on macOS and Linux, ``Scripts``
# on Windows (as ``python.exe``, ``kiss-web.exe``; Git Bash runs and tests
# ``Scripts/python`` as that file, so no suffix is spelled out here).
if on_windows; then VENV_BIN=Scripts; else VENV_BIN=bin; fi

shell_path() {
    # Filter: a line a native program printed, as this shell reads it.
    # Python on Windows ends its lines with CR LF and prints paths as
    # ``C:\Users\me``; Git Bash wants no CR and ``/c/Users/me``.  $1 =
    # ``text`` leaves the spelling alone (the line is not a path).
    if ! on_windows; then
        cat
    elif [ "${1:-}" = text ]; then
        tr -d '\r'
    else
        tr -d '\r' | cygpath -u -f -
    fi
}

# The Python lines the app's environment is built on: the ones
# pyproject.toml asks for (``requires-python``) that uv.lock has a wheel
# of every compiled dependency for (a test checks the lock file against
# this range).  Left to itself uv takes the newest CPython there is,
# downloading it on a machine that has no Python of its own, and on a
# line younger than the lock file it has to build pydantic-core, pyyaml,
# aiohttp and others from source, which takes a C and a Rust compiler.
APP_PYTHON_RANGE=">=3.15,<3.16"

python_line_in_range() {
    # Whether $1 is a CPython line of APP_PYTHON_RANGE (``3.15`` of
    # ``>=3.15,<3.16``).  The range itself is not one.
    local minor low high
    case "$1" in
        3.*) minor="${1#3.}" ;;
        *) return 1 ;;
    esac
    case "$minor" in
        ''|*[!0-9]*) return 1 ;;
    esac
    low="${APP_PYTHON_RANGE#>=3.}"
    low="${low%%,*}"
    high="${APP_PYTHON_RANGE##*<3.}"
    [ "$minor" -ge "$low" ] && [ "$minor" -lt "$high" ]
}

# What starts a uv command of the checkout's own project (the read of
# its lock file, the build of its environment): ``env``, without what
# the shell this script is run from tells uv about a project of its
# own.  UV_PROJECT names that project, and uv takes it over the
# --directory of a command (UV_WORKING_DIR where a command has none);
# UV_PROJECT_ENVIRONMENT and UV_PYTHON name its environment and the
# Python of it; UV_LOCKED, UV_FROZEN and UV_NO_SOURCES say how its lock
# file is taken, and uv refuses UV_LOCKED and (uv 0.11) UV_NO_SOURCES
# beside --frozen, on most versions with a value of 0 as well.  Every
# other command runs with the caller's settings as they are: a
# UV_LOCKED is the caller's say on the app's lock file too, and a hook
# may need the caller's UV_PYTHON.  ``env`` becomes the uv, so the pid
# run_with_heartbeat keeps for the interrupt handler is the uv's.
CHECKOUT_UV=(env -u UV_PROJECT -u UV_WORKING_DIR -u UV_PROJECT_ENVIRONMENT -u UV_PYTHON
             -u UV_LOCKED -u UV_FROZEN -u UV_NO_SOURCES)
# END: kiss-platform

fetch() {
    # Download URL $1 into file $2, or to stdout without $2: with curl, or
    # with wget on a machine that has no curl (Ubuntu's desktop ships
    # wget alone).
    if command -v curl &>/dev/null; then
        curl -LsSf ${2:+-o "$2"} "$1"
    else
        wget -q -O "${2:--}" "$1"
    fi
}

uv_has_app_python() {
    # Whether uv ($1) has a Python of APP_PYTHON_RANGE on this machine or
    # can download one.  uv carries the list of the Pythons it downloads:
    # one released before the first CPython of the range finds none
    # ("No interpreter found"), and ``uv sync`` fails with it.  Asked
    # without the caller's project, as what builds the environment is:
    # uv 0.13 fails every command, these two as well, while UV_PROJECT
    # names a directory that is not there ("Project directory ... does
    # not exist"; uv 0.11 warned), and a uv that builds the environment
    # would be passed over for one to download.
    local uv=("${CHECKOUT_UV[@]}" "$1")
    "${uv[@]}" python find --no-project "$APP_PYTHON_RANGE" >/dev/null 2>&1 && return 0
    [ -n "$("${uv[@]}" python list --only-downloads "$APP_PYTHON_RANGE" 2>/dev/null)" ]
}

uv_reads_app_lock() {
    # Whether uv ($1) reads the lock file the app's environment is built
    # from, the checkout's uv.lock.  A uv older than the one that wrote
    # the file may not: uv 0.5.18 and older fail on the entry of a
    # project whose version is dynamic, as this one's ("Failed to parse
    # `uv.lock`", "missing field `version`"), and ``uv sync`` fails with
    # it.  Such a uv does have a Python of the range once any uv has
    # installed one (they keep theirs in one directory), so
    # uv_has_app_python holds for it.  What an old uv cannot read
    # depends on what the file holds, so the uv is asked to read it:
    # ``uv export --frozen`` does that and nothing else.  It starts no
    # Python, uses no network and writes nothing into the checkout, in
    # about 20 ms (uv's cache is in the checkout where the caller's
    # UV_CACHE_DIR is a relative path, as for every uv run there).  A
    # checkout without a lock file has none to read; uv then writes the
    # app's.
    [ -f "$PROJECT_DIR/uv.lock" ] || return 0
    "${CHECKOUT_UV[@]}" "$1" export --frozen --directory "$PROJECT_DIR" >/dev/null 2>&1
}

ensure_uv() {
    # Print the path of a uv that can build the app's environment: the
    # first of the uv on PATH, ~/.local/bin/uv and ~/.cargo/bin/uv that
    # has a Python for it and reads its lock file.  The current uv is
    # installed into ~/.local/bin when there is none.
    local candidate wgetrc
    for candidate in "$(command -v uv 2>/dev/null || true)" \
                     "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
        if [ -n "$candidate" ] && [ -x "$candidate" ] && uv_has_app_python "$candidate" \
                && uv_reads_app_lock "$candidate"; then
            echo "$candidate"
            return 0
        fi
    done
    echo "   Installing uv (https://astral.sh/uv)..." >&2
    if on_windows; then
        UV_NO_MODIFY_PATH=1 powershell -NoProfile -ExecutionPolicy Bypass \
            -Command 'irm https://astral.sh/uv/install.ps1 | iex' >&2 < /dev/null || return 1
    else
        # Without curl, uv's installer downloads uv with a bare ``wget``,
        # which prints a line of progress for every 50 KB, hundreds of
        # lines: it gets a wgetrc that says ``verbose = off`` after the
        # user's own settings (a proxy, say).
        wgetrc="$(mktemp)" || return 1
        [ ! -f "${WGETRC:-$HOME/.wgetrc}" ] || cat "${WGETRC:-$HOME/.wgetrc}" > "$wgetrc"
        printf '\nverbose = off\n' >> "$wgetrc"
        fetch https://astral.sh/uv/install.sh | UV_NO_MODIFY_PATH=1 WGETRC="$wgetrc" sh >&2 \
            || { rm -f "$wgetrc"; return 1; }
        rm -f "$wgetrc"
    fi
    [ -x "$HOME/.local/bin/uv" ] || return 1
    echo "$HOME/.local/bin/uv"
}

add_local_bin_to_shell_rc() {
    # Put ~/.local/bin (uv, sorcar, cloudflared) on PATH in the login
    # shell's rc file, once.  On Windows that file is Git Bash's; the
    # user's own PATH, which cmd, PowerShell and the daemon read, is kept
    # in the registry (install_sorcar_cli adds the directory there).
    local rc line
    case "${SHELL:-}" in
        */zsh|*/zsh-5) rc="$HOME/.zshrc" ;;
        */fish) rc="$HOME/.config/fish/config.fish" ;;
        *) rc="$HOME/.bashrc" ;;
    esac
    if [ "$rc" = "$HOME/.config/fish/config.fish" ]; then
        line='fish_add_path "$HOME/.local/bin"'
        grep -Eqs 'fish_add_path.*(\$HOME|~)/\.local/bin' "$rc" && return 0
    else
        line='export PATH="$HOME/.local/bin:$PATH"'
        grep -Eqs 'PATH.*(\$HOME|~)/\.local/bin' "$rc" && return 0
    fi
    if [ -s "$rc" ] && [ -n "$(tail -c1 "$rc")" ]; then
        line=$'\n'"$line"
    fi
    if mkdir -p "$(dirname "$rc")" && echo "$line" >> "$rc"; then
        echo "   Added ~/.local/bin to PATH in $rc"
    else
        warn "could not add ~/.local/bin to PATH in $rc"
    fi
}

install_cloudflared() {
    # cloudflared serves the public tunnel URL of the web app.  Best
    # effort: the latest GitHub release, into ~/.local/bin (a .tgz for
    # macOS, the program itself for Linux and Windows; Cloudflare builds
    # no Windows program for ARM, where the x64 one runs emulated).
    local arch bin_dir="$HOME/.local/bin" file=cloudflared
    local url="https://github.com/cloudflare/cloudflared/releases/latest/download"
    command -v cloudflared &>/dev/null && return 0
    [ -x "$bin_dir/cloudflared" ] && return 0
    case "$(uname -m)" in
        x86_64|amd64) arch=amd64 ;;
        arm64|aarch64) arch=arm64 ;;
        *) echo "   cloudflared: unsupported architecture $(uname -m); skipped"; return 0 ;;
    esac
    echo "   Installing cloudflared..."
    mkdir -p "$bin_dir"
    if [ "$(uname -s)" = "Darwin" ]; then
        fetch "$url/cloudflared-darwin-$arch.tgz" | tar xzf - -C "$bin_dir" \
            || warn "cloudflared download failed; the web app will have no public URL"
    else
        if on_windows; then
            file=cloudflared.exe
            url="$url/cloudflared-windows-amd64.exe"
        else
            url="$url/cloudflared-linux-$arch"
        fi
        fetch "$url" "$bin_dir/$file" \
            || { rm -f "$bin_dir/$file"; warn "cloudflared download failed; the web app will have no public URL"; }
    fi
    [ -f "$bin_dir/$file" ] && chmod 755 "$bin_dir/$file"
    return 0
}

kiss_web_port_open() {
    (exec 3<>"/dev/tcp/127.0.0.1/$KISS_WEB_PORT") 2>/dev/null
}

kiss_web_fingerprint() {
    # Digest of the kiss-web launcher bytes, the work dir, and the newest
    # mtime of the bundled modules — the ``.pyc`` files too, which every
    # install writes afresh, so an updated library never matches the
    # running daemon's fingerprint.
    "$1/.venv/$VENV_BIN/python" - "$1" "$2" <<'EOF' | shell_path text
import hashlib, os, sys
project, workdir = sys.argv[1], sys.argv[2]
digest = hashlib.sha256()
launcher = ("Scripts", "kiss-web.exe") if os.name == "nt" else ("bin", "kiss-web")
with open(os.path.join(project, ".venv", *launcher), "rb") as f:
    digest.update(f.read())
digest.update(workdir.encode())
latest = 0


def walk(directory):
    global latest
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return
    for entry in entries:
        if entry.name in ("__pycache__", "tests"):
            continue
        if entry.is_dir(follow_symlinks=False):
            walk(entry.path)
        elif entry.is_file(follow_symlinks=False) and entry.name.endswith((".py", ".pyc")):
            try:
                latest = max(latest, entry.stat().st_mtime_ns)
            except OSError:
                pass


walk(os.path.join(project, "src", "kiss"))
digest.update(str(latest).encode())
print(digest.hexdigest())
EOF
}

kiss_web_is_idle() {
    # True when no daemon reachable through any of the endpoint files $@
    # reports tasks in flight (scripts/check-kiss-web-active-tasks.py:
    # exit 0 = absent, refused or idle; 1 = busy, unknown, or a daemon
    # too old to answer).  A busy daemon that finishes a deferred restart
    # by itself names the file it reads it from (the probe prints it):
    # KISS_WEB_RESTART_PENDING, empty otherwise.  The callers stop or
    # restart an idle daemon next, so it is asked to admit no task for
    # that long: one it admitted after its answer would be ended with it.
    local python="$1" endpoint
    shift
    KISS_WEB_RESTART_PENDING=""
    for endpoint in "$@"; do
        KISS_WEB_RESTART_PENDING="$(KISS_SORCAR_LOCAL="$endpoint" KISS_ACTIVE_TASKS_STRICT=1 \
            KISS_ACTIVE_TASKS_HOLD=15 \
            "$python" "$PROJECT_DIR/scripts/check-kiss-web-active-tasks.py" | shell_path)" || return 1
    done
}

kiss_web_pid() {
    # Print the pid of the daemon that wrote the endpoint file $1.
    sed -n 's/.*"pid": *\([0-9][0-9]*\).*/\1/p' "$1" 2>/dev/null | head -n 1
}

kiss_web_for_update() {
    # Ask every kiss-web reachable through the endpoint files ${@:2}
    # (Python $1) whether an update can be left to it: a daemon that
    # finishes a deferred restart by itself names the file it reads it
    # from, busy or idle.  With one such daemon running,
    # KISS_WEB_UPDATE_RECORD is that file and KISS_WEB_UPDATE_PID the
    # daemon's pid, which its endpoint file names; both are empty when no
    # daemon runs.  Status 1 when a daemon runs that the update can
    # neither be left to nor made beside: one that names no file or no
    # pid or cannot be asked, or a second daemon, another process (the
    # barrier of one does not hold back the tasks of the other).
    local python="$1" endpoint pending pid
    shift
    KISS_WEB_UPDATE_RECORD=""
    KISS_WEB_UPDATE_PID=""
    for endpoint in "$@"; do
        pending="$(KISS_SORCAR_LOCAL="$endpoint" KISS_ACTIVE_TASKS_STRICT=1 KISS_ACTIVE_TASKS_HANDOVER=1 \
            "$python" "$PROJECT_DIR/scripts/check-kiss-web-active-tasks.py" | shell_path)" \
            || [ -n "$pending" ] || return 1
        [ -n "$pending" ] || continue
        pid="$(kiss_web_pid "$endpoint" || true)"
        [ -n "$pid" ] || return 1
        [ -z "$KISS_WEB_UPDATE_PID" ] || [ "$KISS_WEB_UPDATE_PID" = "$pid" ] || return 1
        KISS_WEB_UPDATE_RECORD="$pending"
        KISS_WEB_UPDATE_PID="$pid"
    done
}

# Basename, in a state directory, of the update of its app that a run
# left to kiss-web (leave_update_to_kiss_web): a script, the installer of
# the record that hands the update over.  The install that builds the
# app anew removes it.
UPDATE_PENDING_FILE=".kiss-web.update-pending"

deferred_update_home() {
    # Print the state directory whose whole update the record in file $1
    # leaves to kiss-web (leave_update_to_kiss_web); nothing for the
    # record of a restart, for one whose update is made (its script is
    # gone) and without a record.  Python $2 reads the JSON.
    "$2" -c 'import json, os, sys
script = json.load(open(sys.argv[1]))["installer"]
if os.path.basename(script) == sys.argv[2] and os.path.isfile(script):
    print(os.path.dirname(script))' "$1" "$UPDATE_PENDING_FILE" 2>/dev/null | shell_path || true
}

record_deferred_restart() {
    # Record in file $1, the daemon's (its restartPendingFile), the
    # restart deferred for state dir $3 and work dir $4: once no task is
    # in flight, kiss-web runs installer $5 (this script when not given)
    # with --restart-only, KISS_HOME $3, from $4
    # (kiss.server.deferred_restart).  Python $2 reads and writes the
    # JSON; the rename keeps the daemon from reading half a file.  The
    # file holds one record: one that leaves the whole update of another
    # state dir to the daemon is not replaced (status 1), or that update
    # would never be made.  Nor is a directory where the file belongs:
    # ``mv`` would put the record inside it.
    local other
    [ ! -d "$1" ] || return 1
    other="$(deferred_update_home "$1" "$2")"
    [ -z "$other" ] || [ "$other" -ef "$3" ] || return 1
    "$2" -c 'import json, sys; print(json.dumps(dict(installer=sys.argv[1], home=sys.argv[2], workdir=sys.argv[3])))' \
        "${5:-$PROJECT_DIR/install.sh}" "$3" "$4" > "$1.tmp" && mv -f "$1.tmp" "$1"
}

leave_update_to_kiss_web() {
    # Leave the whole update of state dir $3 to the running kiss-web
    # whose record file is $1 (Python $2, work dir $4): write the script
    # that makes it and record it as the installer of a deferred restart
    # (record_deferred_restart).  kiss-web runs that installer once no
    # task is in flight and admits none until the run ends, which a run
    # from a terminal cannot arrange.  The script runs this script with
    # --deferred-update and the pid of the process that started it, so
    # the run can tell that the kiss-web it finds is the one that makes
    # it.  The script is written first: the record names it.
    local home script
    home="$(cd "$3" && pwd)" || return 1
    script="$home/$UPDATE_PENDING_FILE"
    [ ! -d "$script" ] || return 1
    # The update is of the kind this run is (``--dev`` or a customer's),
    # whatever the environment of the kiss-web that makes it says.
    printf '%s\n' '#!/bin/bash' \
        '# The update of the app of this directory that install.sh left to kiss-web,' \
        '# which runs it once no task is in flight (leave_update_to_kiss_web).' \
        'unset KISS_DEV_INSTALL' \
        "$(printf 'exec "$BASH" %q --non-interactive --deferred-update="$PPID"%s' "$PROJECT_DIR/install.sh" "${_KISS_MODE:+ $_KISS_MODE}")" \
        > "$script.tmp" && mv -f "$script.tmp" "$script" \
        && record_deferred_restart "$1" "$2" "$home" "$4" "$script"
}

kiss_web_endpoints() {
    # Print the endpoint file of the daemon of every state directory
    # ${@:2} and of every other state directory the daemon owning the
    # port may publish its endpoint in: a brand switch or another
    # KISS_HOME moves the state directory, so that daemon may be
    # reachable only through an old one (previous_kiss_web_homes, which
    # Python $1 serves on Windows).  Status 1, with nothing printed,
    # when those cannot be told.
    local home homes python="$1"
    shift
    homes="$(previous_kiss_web_homes "$python")" || return 1
    for home in "$@" "$HOME/.kiss" "${KISS_HOME:-$HOME/${BRAND_HOME_DIR_NAME:-.kiss}}"; do
        echo "$home/sorcar-local.json"
    done
    while IFS= read -r home; do
        [ -z "$home" ] || echo "$home/sorcar-local.json"
    done <<< "$homes"
}

kiss_web_is_idle_anywhere() {
    # kiss_web_is_idle (Python $1) for the daemon of state directory $2,
    # wherever it publishes its endpoint (kiss_web_endpoints).  Status 2,
    # with no daemon asked, when those places cannot be told.
    local endpoint endpoints candidates=()
    KISS_WEB_RESTART_PENDING=""
    endpoints="$(kiss_web_endpoints "$1" "$2")" || return 2
    while IFS= read -r endpoint; do
        candidates+=("$endpoint")
    done <<< "$endpoints"
    kiss_web_is_idle "$1" "${candidates[@]}"
}

python_line_of() {
    # Print the line (``3.14``) of the Python $1; nothing, and a failure,
    # when it does not answer.
    "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null | shell_path text
}

app_leaves_python_line() {
    # Whether the app in $1 has an environment on a Python line that
    # APP_PYTHON_RANGE does not have (``3.14`` under ``>=3.15,<3.16``):
    # an update builds it anew on a line of the range.  An app whose
    # Python does not answer, or that has none, leaves no line.
    local line
    line="$(python_line_of "$1/.venv/$VENV_BIN/python")" || return 1
    [ -n "$line" ] && ! python_line_in_range "$line"
}

installed_homes() {
    # Print the state directories this run installs an app into: its own
    # and, unless it is a brand pass itself, every other brand home.
    echo "$KISS_HOME_DIR"
    [ -n "${_KISS_BRAND_PASS:-}" ] || other_brand_homes
}

python_of_leaving_app() {
    # Print the Python of the first app this run installs into
    # (installed_homes) whose environment leaves its Python line
    # (app_leaves_python_line); nothing when every app stays on its line.
    local home app
    while IFS= read -r home; do
        app="$(app_dir_of "$home")"
        if app_leaves_python_line "$app"; then
            echo "$app/.venv/$VENV_BIN/python"
            return 0
        fi
    done < <(installed_homes)
}

kiss_web_for_update_anywhere() {
    # kiss_web_for_update (Python $1), with what it sets, for the daemons
    # of every state directory this run installs into (installed_homes),
    # wherever they publish their endpoints (kiss_web_endpoints); status
    # 1 also when those places cannot be told.
    local line listed homes=() endpoints=()
    while IFS= read -r line; do
        homes+=("$line")
    done < <(installed_homes)
    listed="$(kiss_web_endpoints "$1" "${homes[@]}")" || return 1
    while IFS= read -r line; do
        endpoints+=("$line")
    done <<< "$listed"
    kiss_web_for_update "$1" "${endpoints[@]}"
}

service_kiss_home() {
    # Print the KISS_HOME the existing kiss-web unit/plist sets, if any.
    local unit="$HOME/.config/systemd/user/kiss-web.service"
    local plist="$HOME/Library/LaunchAgents/com.kiss.web-server.plist"
    [ -f "$unit" ] && sed -n 's/^Environment=KISS_HOME=//p' "$unit" | unit_unescape
    [ -f "$plist" ] && sed -n '/<key>KISS_HOME<\/key>/{n;s/.*<string>\(.*\)<\/string>.*/\1/p;}' "$plist" | xml_unescape
    return 0
}

stored_remote_password() {
    # Print the ``remote_password`` of the state directory $1 as the app
    # at $2 reads it (empty when none is stored or it cannot be read);
    # never stores one.
    KISS_HOME="$1" "$2/.venv/$VENV_BIN/python" -m kiss.core.remote_password --show 2>/dev/null 9>&- \
        | shell_path text || true
}

home_relative() {
    # Print path $1 with a leading $HOME shortened to ``~``.  Not a
    # pattern substitution: bash 3.2 (macOS) prints its ``\~`` replacement
    # literally and bash 5 tilde-expands a bare ``~`` back to $HOME.
    local home="${HOME%/}"
    case "$1" in
        "$home") printf '~\n' ;;
        "$home"/*) printf '~%s\n' "${1#"$home"}" ;;
        *) printf '%s\n' "$1" ;;
    esac
}

other_brand_homes() {
    # Print, one per line, every state directory on this machine other
    # than $KISS_HOME_DIR that a white-label brand keeps: a ``$HOME/.<name>``
    # whose post-install.d/ holds an executable hook, and the home the
    # existing service runs from (service_kiss_home) when it exists.
    local dir hook seen=$'\n'"${KISS_HOME_DIR%/}"$'\n'
    {
        for dir in "$HOME"/.*/; do
            dir="${dir%/}"
            case "${dir##*/}" in .|..) continue ;; esac
            for hook in "$dir"/post-install.d/*; do
                if [ -f "$hook" ] && [ -x "$hook" ]; then
                    echo "$dir"
                    break
                fi
            done
        done
        service_kiss_home
    } | while IFS= read -r dir; do
        dir="${dir%/}"
        [ -n "$dir" ] && [ -d "$dir" ] || continue
        case "$seen" in *$'\n'"$dir"$'\n'*) continue ;; esac
        seen="$seen$dir"$'\n'
        echo "$dir"
    done
}

# BEGIN: kiss-brand-checkout  (tests extract this block verbatim)
hook_checkout_dir() {
    # Print the git checkout a post-install hook runs its brand from, or
    # nothing.  A brand's installer writes its hook as a one-line
    # ``exec <script> <args>`` stub (s10s: ``exec /path/s10s/scripts/
    # install.sh --from-kiss-install``); the checkout is the work tree
    # that script sits in.  A hook that execs nothing, or a script
    # outside any git work tree (a copied file), gives nothing.  The
    # script word is split off with the shell's own rules (a brand
    # installer writes it with ``printf %q``, so a path with a space is
    # backslash-escaped or quoted): the hook is executed in full a
    # moment later, so evaluating its command line here adds nothing.
    local hook="$1" line script dir
    line="$(grep -m 1 '^exec[[:space:]]' "$hook" 2>/dev/null || true)"
    [ -n "$line" ] || return 0
    script="$(set -f; eval "set -- ${line#exec}" 2>/dev/null && printf '%s' "$1")"
    case "$script" in
        /*) ;;
        *) return 0 ;;
    esac
    dir="$(dirname "$script")"
    [ -d "$dir" ] || return 0
    git -C "$dir" rev-parse --show-toplevel 2>/dev/null || true
}

update_brand_checkout() {
    # Bring the git checkout a post-install hook runs from up to date
    # before the hook runs, so every install carries the brand's latest
    # code.  The upstream is fetched and the checkout rebased onto it,
    # local edits stashed around the rebase (git's autostash), so the
    # brand's unpushed commits and work in progress ride along on top
    # of the latest code.  When that rebase cannot complete (a conflict),
    # the checkout is forced to the upstream anyway: the local commits
    # are kept on a ``brand-update-backup-<time>`` branch and the edits
    # in a stash entry, both named in the warning, and the work tree is
    # reset hard to the upstream.  A checkout with no upstream, or one
    # that cannot be fetched (offline, no remote), is left as it is with
    # a warning; the hook then runs the code already there.
    #
    # Replaying the local commits needs a committer identity, which an
    # end user's machine often lacks (no user.name/user.email, an empty
    # passwd name): git would then refuse the rebase and the commits
    # would land on the backup branch for no reason.  Such a machine
    # gets a placeholder identity for the rebase command alone; the
    # authorship of the commits is untouched.
    local hook="$1" dir upstream before after backup ident=""
    dir="$(hook_checkout_dir "$hook")"
    [ -n "$dir" ] || return 0
    upstream="$(git -C "$dir" rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)"
    if [ -z "$upstream" ]; then
        warn "brand checkout $dir tracks no upstream branch; running its current code"
        return 0
    fi
    echo "   Updating brand checkout $dir from $upstream..."
    if ! git -C "$dir" fetch --force --prune "${upstream%%/*}" < /dev/null; then
        warn "could not fetch $upstream for brand checkout $dir; running its current code"
        return 0
    fi
    before="$(git -C "$dir" rev-parse --short HEAD 2>/dev/null || true)"
    git -C "$dir" var GIT_COMMITTER_IDENT > /dev/null 2>&1 \
        || ident="-c user.name=kiss-install -c user.email=kiss-install@localhost"
    # shellcheck disable=SC2086  # $ident holds separate -c options
    if ! git -C "$dir" $ident rebase --quiet --autostash '@{u}' < /dev/null; then
        git -C "$dir" rebase --abort < /dev/null 2>/dev/null || true
        backup="brand-update-backup-$(date +%Y%m%d-%H%M%S)"
        git -C "$dir" branch -f "$backup" HEAD < /dev/null
        if [ -n "$(git -C "$dir" status --porcelain 2>/dev/null)" ]; then
            git -C "$dir" stash push --quiet --include-untracked \
                -m "install.sh: local edits before the forced update to $upstream" < /dev/null
        fi
        if ! git -C "$dir" reset --hard '@{u}' < /dev/null; then
            warn "could not reset brand checkout $dir to $upstream; running its current code"
            return 0
        fi
        warn "brand checkout $dir did not rebase onto $upstream cleanly; forced to $upstream, the local commits are on branch $backup and the local edits, if any, in the latest stash entry"
    elif [ -n "$(git -C "$dir" diff --name-only --diff-filter=U 2>/dev/null)" ]; then
        # The commits rebased, but re-applying the autostashed edits
        # conflicted: git still exits 0, leaves conflict markers in the
        # work tree and keeps the edits as a regular stash entry.  The
        # hook must not run a file with markers in it.
        git -C "$dir" reset --hard --quiet HEAD < /dev/null
        warn "brand checkout $dir rebased onto $upstream but its local edits did not re-apply cleanly; they are kept in the latest stash entry"
    fi
    after="$(git -C "$dir" rev-parse --short HEAD 2>/dev/null || true)"
    if [ "$before" = "$after" ]; then
        echo "   Brand checkout $dir is up to date ($after)."
    else
        echo "   Brand checkout $dir updated $before -> $after."
    fi
}
# END: kiss-brand-checkout

previous_kiss_web_homes() {
    # State directories of the daemon the existing service runs: the
    # KISS_HOME its unit/plist sets, and its runtime's own default home;
    # on Windows the one of the kiss-web that starts at logon, which
    # Python $1 reads (kiss/server/windows_install.py).
    # A busy daemon left by an earlier install under another home must
    # still be asked before it is replaced: status 1 when Windows does
    # not tell which one starts at logon, so that a daemon that is not
    # found is not taken for none.
    local unit="$HOME/.config/systemd/user/kiss-web.service"
    local plist="$HOME/Library/LaunchAgents/com.kiss.web-server.plist" bin python logon
    service_kiss_home
    # The first word of ExecStart is the launcher (older units pass
    # ``--workdir``); its sibling python knows the runtime's own home.
    for bin in "$([ -f "$unit" ] && sed -n 's/^ExecStart=\([^ ]*\).*/\1/p' "$unit" | unit_unescape)" \
               "$([ -f "$plist" ] && sed -n '/<key>ProgramArguments<\/key>/{n;n;s/.*<string>\(.*\)<\/string>.*/\1/p;}' "$plist" | xml_unescape)"; do
        python="${bin%/*}/python"
        [ -n "$bin" ] && [ -x "$python" ] \
            && env -u KISS_HOME "$python" -c 'from kiss.core.config import kiss_home; print(kiss_home())' 2>/dev/null
    done
    # Only an answer tells that none starts at logon.  The module of an
    # older app has no such command (status 2, of its command line): its
    # daemon cannot be told either, until an install replaces the module.
    if on_windows && [ -x "$1" ]; then
        logon="$("$1" -m kiss.server.windows_install daemon-home < /dev/null)" || return 1
        [ -z "$logon" ] || printf '%s\n' "$logon" | shell_path || return 1
    fi
    return 0
}

acquire_kiss_web_restart_lock() {
    # Take the restart lock $1 ({"pid":…,"token":…}, created exclusively)
    # so two installers (the daemon's Update button and a terminal run,
    # say) never restart the daemon at the same time; a lock whose owner
    # is dead is broken.  A lock without a readable owner is left alone
    # for 2 minutes (the file is created before the identity is written),
    # a live owner for 10 minutes.
    local owner
    if ( set -o noclobber; echo "{\"pid\":$$,\"token\":\"install-$$\"}" > "$1" ) 2>/dev/null; then
        KISS_WEB_RESTART_LOCK_HELD="$1"
        return 0
    fi
    owner="$(sed -n 's/.*"pid":[[:space:]]*\([0-9][0-9]*\).*/\1/p' "$1" 2>/dev/null)"
    if [ -z "$owner" ]; then
        [ -n "$(find "$1" -mmin +2 2>/dev/null)" ] || return 1
    elif kill -0 "$owner" 2>/dev/null; then
        [ -n "$(find "$1" -mmin +10 2>/dev/null)" ] || return 1
    fi
    rm -f "$1"
    ( set -o noclobber; echo "{\"pid\":$$,\"token\":\"install-$$\"}" > "$1" ) 2>/dev/null || return 1
    KISS_WEB_RESTART_LOCK_HELD="$1"
}

release_kiss_web_restart_lock() {
    # Remove lock $1 if this script holds it (also run from the EXIT trap,
    # so an interrupted restart never leaves the next installer locked out).
    grep -qs "\"token\":\"install-$$\"" "$1" && rm -f "$1"
    KISS_WEB_RESTART_LOCK_HELD=""
    return 0
}

stop_stray_kiss_web() {
    # A kiss-web outside the service (an old direct spawn) would keep the
    # port and make the new daemon crash-loop.  Best effort: lsof or
    # fuser name the process on the port; where neither is installed (a
    # minimal container) the endpoint file $1, when given, names the
    # daemon that wrote it.  Only processes that are kiss-web are touched.
    local pid pids=""
    if command -v lsof &>/dev/null; then
        pids="$(lsof -t -iTCP:"$KISS_WEB_PORT" -sTCP:LISTEN 2>/dev/null || true)"
    elif command -v fuser &>/dev/null; then
        pids="$(fuser "$KISS_WEB_PORT/tcp" 2>/dev/null || true)"
    elif [ -n "${1:-}" ]; then
        pids="$(kiss_web_pid "$1" || true)"
    fi
    for pid in $pids; do
        case "$(ps -o command= -p "$pid" 2>/dev/null)" in
            *kiss-web*|*kiss.server*) kill "$pid" 2>/dev/null || true ;;
        esac
    done
}

kiss_web_hosts_this_shell() {
    # True when the kiss-web daemon is an ancestor of this script: the
    # webapp's Terminal tab, a task's shell tool, the Update button.  On
    # Linux the cgroup escape at the top already named the host service;
    # elsewhere (macOS) the parent chain is walked, as launchd keeps no
    # such record.  Restarting the daemon closes that terminal.
    [ "${_KISS_HOST_SERVICE:-}" = "kiss-web.service" ] && return 0
    [ "$(uname -s)" = "Darwin" ] || return 1
    local pid=$$ hops=0
    while [ "$pid" -gt 1 ] 2>/dev/null && [ "$hops" -lt 32 ]; do
        case "$(ps -o command= -p "$pid" 2>/dev/null)" in
            *kiss-web*|*kiss.server*) return 0 ;;
        esac
        pid="$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')"
        [ -n "$pid" ] || return 1
        hops=$((hops + 1))
    done
    return 1
}

kiss_web_service_file() {
    # Print the file the user's service manager has kiss-web registered
    # from, as the manager itself tells it: launchd's ``path`` of service
    # $1 (macOS), systemd's ``FragmentPath`` of kiss-web.service
    # (elsewhere).  Nothing when it knows no such service or does not say.
    local shown
    if [ "$(uname -s)" = "Darwin" ]; then
        shown="$(launchctl print "$1" 2>/dev/null)" || return 0
        # Not through a pipe: ``sed`` quits at the first match, and a
        # writer still at it would die of SIGPIPE (status 141, pipefail).
        sed -n -e '/^[[:space:]]*path = /{' -e 's/^[[:space:]]*path = //p' -e 'q' -e '}' <<< "$shown"
    else
        systemctl --user show --value -p FragmentPath kiss-web.service 2>/dev/null || true
    fi
}

kiss_web_service_is_anothers() {
    # True, with a warning, when the kiss-web of the user's service manager
    # is not this $HOME's: the manager has it registered from a file other
    # than $1, the one this install writes (launchd service $2 on macOS).
    # The manager is the account's, whatever $HOME says, and the idle probe
    # asks only the daemons that publish under this $HOME.  So an install
    # run with another $HOME (a sandbox, a test of this script) found
    # nothing busy and stopped the account's kiss-web with every task it
    # ran (demo2, 2026-12-21); the unit it writes is not one the manager
    # reads, so there is no kiss-web of its own for it to restart.
    local ours="$1" registered
    registered="$(kiss_web_service_file "${2:-}")"
    [ -n "$registered" ] || return 1
    if [ "$registered" = "$ours" ] || [ "$registered" -ef "$ours" ]; then
        return 1
    fi
    warn "kiss-web was not restarted: this account's kiss-web service is registered from $registered, not from $ours (HOME is $HOME), so it is not this install's to stop. It was left as it is."
    return 0
}

restart_kiss_web_launch_agent() {
    # Boot service $1 (gui/<uid>/<label>) out of launchd, register plist
    # $3 in domain $2 afresh and start it.  ``launchctl bootout`` only asks
    # the daemon to exit and returns at once; until the old process is
    # gone the label stays registered, so an immediate ``bootstrap`` is
    # refused ("Bootstrap failed: 5: Input/output error") and the
    # ``kickstart`` after it finds no service.  Done naively, the daemon
    # ended up booted out and never re-registered, and the caller's
    # start wait ran its full ${KISS_WEB_START_TIMEOUT}s for a kiss-web
    # nobody had started — what looked like a hang after
    # "WARNING: launchctl kickstart failed".
    local service="$1" domain="$2" plist="$3" waited=0 attempt
    launchctl bootout "$service" 2>/dev/null || true
    # Wait for launchd to drop the registration (the old daemon exited).
    if launchctl print "$service" &>/dev/null; then
        echo "   Waiting for the old kiss-web to exit..."
        while launchctl print "$service" &>/dev/null; do
            if [ "$waited" -ge "${KISS_WEB_DRAIN_TIMEOUT:-30}" ]; then
                # Fail closed: keep the registration launchd still holds (the plist it read,
                # not the one just written) and restart its process.
                warn "the old kiss-web has not exited after ${waited}s; restarting it in place."
                stop_stray_kiss_web
                launchctl kickstart -k "$service" || warn "launchctl kickstart failed"
                KISS_WEB_OLD_RUNTIME=1
                return 0
            fi
            sleep 1
            waited=$((waited + 1))
        done
    fi
    stop_stray_kiss_web
    # ``launchctl disable`` / ``unload -w`` from an earlier life would make
    # every bootstrap fail with "Service is disabled".
    launchctl enable "$service" 2>/dev/null || true
    # launchd can refuse the first bootstrap right after a removal.
    for attempt in 1 2 3 4; do
        launchctl bootstrap "$domain" "$plist" 2>/dev/null && break
        if [ "$attempt" -lt 4 ]; then sleep 1; fi
    done
    if ! launchctl print "$service" &>/dev/null; then
        # The legacy loader registers (and re-enables) the plist too.
        launchctl load -w "$plist" 2>/dev/null || true
        if ! launchctl print "$service" &>/dev/null; then
            warn "launchctl could not register $plist; run 'launchctl bootstrap $domain $plist' by hand."
            return 0
        fi
    fi
    # RunAtLoad already started the service with the bootstrap; this
    # starts it if that did not happen and is a no-op when it is running.
    launchctl kickstart "$service" || warn "launchctl kickstart failed"
}

xml_escape() {
    # sed rather than ${s//&/&amp;}: bash 5.2 reads an unquoted & in a
    # replacement as the matched text.
    printf '%s' "$1" | sed 's/&/\&amp;/g; s/</\&lt;/g; s/>/\&gt;/g; s/"/\&quot;/g; s/'"'"'/\&apos;/g'
}

unit_escape() {
    # The trailing "x" survives $(…)'s newline stripping and is removed.
    local s
    s="$(printf '%sx' "$1" | sed 's/\\/\\\\/g; s/%/%%/g')"
    s="${s%x}"
    printf '%s' "${s//$'\n'/\\n}"
}

unit_unescape() {
    sed 's/%%/%/g; s/\\\\/\\/g'
}

xml_unescape() {
    sed 's/&lt;/</g; s/&gt;/>/g; s/&quot;/"/g; s/&apos;/'"'"'/g; s/&amp;/\&/g'
}

write_kiss_web_plist() {
    # Write LaunchAgent $1 running kiss-web $2 in work dir $3 with logs
    # under $4.  ProcessType Interactive: without it launchd coalesces the
    # timers of the daemon's whole process tree, and a 20 ms wait takes
    # 120-170 ms.  The daemon resolves
    # its state dir from $KISS_HOME, so a KISS_HOME set for this install
    # must reach the service too.
    local plist="$1" kiss_web="$2" workdir="$3" home="$4" kiss_home_entry=""
    if [ -n "${KISS_HOME:-}" ]; then
        kiss_home_entry=$'\n        <key>KISS_HOME</key>\n        <string>'"$(xml_escape "$KISS_HOME")"'</string>'
    fi
    mkdir -p "$(dirname "$plist")"
    cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.kiss.web-server</string>
    <key>ProgramArguments</key>
    <array>
        <string>$(xml_escape "$kiss_web")</string>
    </array>
    <key>WorkingDirectory</key>
    <string>$(xml_escape "$workdir")</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ThrottleInterval</key>
    <integer>5</integer>
    <key>ProcessType</key>
    <string>Interactive</string>
    <key>StandardOutPath</key>
    <string>$(xml_escape "$home")/kiss-web-stdout.log</string>
    <key>StandardErrorPath</key>
    <string>$(xml_escape "$home")/kiss-web-stderr.log</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>$(xml_escape "/opt/homebrew/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin")</string>$kiss_home_entry
    </dict>
</dict>
</plist>
EOF
}

write_kiss_web_unit() {
    # Write systemd user unit $1 running kiss-web $2 in work dir $3 with
    # logs under $4.
    local unit="$1" kiss_web="$2" workdir="$3" home="$4" kiss_home_line=""
    if [ -n "${KISS_HOME:-}" ]; then
        kiss_home_line="Environment=KISS_HOME=$(unit_escape "$KISS_HOME")"$'\n'
    fi
    mkdir -p "$(dirname "$unit")"
    cat > "$unit" <<EOF
[Unit]
Description=${BRAND_PRODUCT_NAME:-KISS Sorcar} Remote Web Server
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=$(unit_escape "$kiss_web")
WorkingDirectory=$(unit_escape "$workdir")
Restart=always
RestartSec=5
Environment=PATH=$(unit_escape "$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin")
${kiss_home_line}StandardOutput=append:$(unit_escape "$home")/kiss-web-stdout.log
StandardError=append:$(unit_escape "$home")/kiss-web-stderr.log

[Install]
WantedBy=default.target
EOF
}

# ---------------------------------------------------------------------------
# Retire the VS Code extension
# ---------------------------------------------------------------------------
# The product left VS Code: its extension is gone from the repository and
# will never be updated.  Its users still land here, through the old
# extension's Update button (a VS Code terminal running this script) or
# the daemon's own update, so this run tells them where the product lives
# now -- in the terminal, in a file opened in their VS Code window and as
# a notice in the web app -- and takes the stale extension out of the
# editor.
VSCODE_EXTENSION_ID="ksenxx.kiss-sorcar"
# Under the daemon's home; kiss.server.vscode_retired turns a fresh flag
# into the web app's notice.
VSCODE_RETIRED_FLAG=".vscode-retired"
VSCODE_NOTICE_FILE="VSCODE-EXTENSION-REMOVED.txt"

vscode_extension_dirs() {
    # Print every installed copy of the retired extension: VS Code and
    # VS Code Insiders, their remote servers, Cursor and code-server.
    local dir ext
    for dir in "$HOME/.vscode-server/extensions" "$HOME/.vscode-server-insiders/extensions" \
               "$HOME/.vscode/extensions" "$HOME/.vscode-insiders/extensions" \
               "$HOME/.cursor/extensions" "$HOME/.local/share/code-server/extensions"; do
        for ext in "$dir/$VSCODE_EXTENSION_ID"-*; do
            [ ! -d "$ext" ] || printf '%s\n' "$ext"
        done
    done
}

vscode_user_detected() {
    # True for a VS Code user: this shell runs in a VS Code terminal (the
    # retired extension's Update button ran this script there), or a copy
    # of that extension is installed.
    [ "${TERM_PROGRAM:-}" = vscode ] && return 0
    [ -n "${VSCODE_IPC_HOOK_CLI:-}${VSCODE_GIT_IPC_HANDLE:-}" ] && return 0
    [ -n "$(vscode_extension_dirs)" ]
}

flag_vscode_retired() {
    # Have the web app of the daemon whose home is $1 show its "VS Code
    # extension removed" notice: the daemon sends it to every page while
    # the flag is fresh.  Only an installed copy of the extension earns
    # it; a VS Code terminal alone is any developer's shell.
    [ -n "$(vscode_extension_dirs)" ] || return 0
    mkdir -p "$1"
    date -u '+%Y-%m-%dT%H:%M:%SZ' > "$1/$VSCODE_RETIRED_FLAG"
}

find_code_clis() {
    # Print the editor CLIs that can uninstall the extension and open a
    # file in the editor: code, code-insiders, cursor and code-server on
    # PATH (a VS Code terminal puts the ``code`` of its own window there,
    # a Remote-SSH one included), and on macOS the CLI inside the app
    # bundle when ``code`` is not on PATH.  ``KISS_CODE_CLI`` names the
    # one CLI to use instead (tests point it at a stub).
    local name path
    if [ -n "${KISS_CODE_CLI+x}" ]; then
        [ -z "$KISS_CODE_CLI" ] || printf '%s\n' "$KISS_CODE_CLI"
        return 0
    fi
    for name in code code-insiders cursor code-server; do
        path="$(command -v "$name" 2>/dev/null || true)"
        [ -z "$path" ] || printf '%s\n' "$path"
    done
    if [ "$OS" = Darwin ] && ! command -v code >/dev/null 2>&1; then
        for path in "/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code" \
                    "$HOME/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"; do
            [ ! -x "$path" ] || printf '%s\n' "$path"
        done
    fi
}

vscode_window_reachable() {
    # Whether ``code --reuse-window FILE`` would land in a window the user
    # is looking at: this script runs in a VS Code terminal, or VS Code is
    # running on this machine.  Otherwise the CLI would launch the editor
    # just to show the notice.
    [ "${TERM_PROGRAM:-}" = vscode ] && return 0
    [ -n "${VSCODE_IPC_HOOK_CLI:-}" ] && return 0
    command -v pgrep >/dev/null 2>&1 || return 1
    case "$OS" in
        Darwin) pgrep -f "Visual Studio Code.app" >/dev/null 2>&1 ;;
        Linux) pgrep -x code >/dev/null 2>&1 || pgrep -f "/share/code/code" >/dev/null 2>&1 ;;
        *) return 1 ;;
    esac
}

retire_vscode_extension() {
    # Uninstall every installed copy of the extension through the editor
    # CLIs, open the notice as a file in the running VS Code window (the
    # old extension's Update terminal closes with this script, taking the
    # box below with it), and leave the ``.extension-updated`` marker that
    # extension reloads its window on, so the uninstall takes effect now
    # instead of at the next editor restart.  Prints the lines of the
    # terminal notice box.
    local cli notice_file="$KISS_HOME_DIR/$VSCODE_NOTICE_FILE" had_extension=0
    local url="http://127.0.0.1:${KISS_WEB_PORT:-8787}" product="$BRAND_PRODUCT_NAME"
    # The product the user runs is the brand's when this run restarted a
    # brand home's daemon (step [5/5]): its hook has branded that app, so
    # the notice names what the user saw in VS Code, as the web app's
    # notice from that daemon does.
    if [ -n "${RESTART_HOME:-}" ]; then
        product="$(brand_field product_name "$(app_dir_of "$RESTART_HOME")/src/kiss/webapp/media/brand.json")"
        product="${product:-$BRAND_PRODUCT_NAME}"
    fi
    [ -z "$(vscode_extension_dirs)" ] || had_extension=1
    if [ "$had_extension" = 1 ]; then
        while IFS= read -r cli; do
            [ -n "$cli" ] || continue
            "$cli" --uninstall-extension "$VSCODE_EXTENSION_ID" >/dev/null 2>&1 3>&- 9>&- < /dev/null || true
        done < <(find_code_clis)
    fi
    {
        echo "$product has left VS Code."
        echo ""
        echo "The $product VS Code extension has been removed and will never be updated."
        if [ "$had_extension" = 1 ] && [ -z "$(vscode_extension_dirs)" ]; then
            echo "This update uninstalled it; VS Code may ask to reload its window."
        elif [ "$had_extension" = 1 ]; then
            echo "Uninstall it from the Extensions view of VS Code ($VSCODE_EXTENSION_ID)."
        fi
        echo ""
        echo "Use the web app instead: $url"
        echo "It opens in its own window after every update (a launcher is in your"
        echo "applications menu), and the sorcar CLI is unchanged."
    } > "$notice_file"
    if vscode_window_reachable; then
        # The first CLI; no ``| head`` (its early exit would SIGPIPE the
        # producer under pipefail).
        cli="$(find_code_clis)"
        cli="${cli%%$'\n'*}"
        # Detached: a CLI with no window to talk to must not hold the
        # install; ``3>&-`` keeps the saved terminal out of the editor.
        [ -z "$cli" ] || (nohup "$cli" --reuse-window "$notice_file" >/dev/null 2>&1 3>&- 9>&- < /dev/null &)
    fi
    [ "$had_extension" = 0 ] || date -u '+%Y-%m-%dT%H:%M:%SZ' > "$KISS_HOME_DIR/.extension-updated"
    echo "VS Code is no longer supported by $product."
    echo "The VS Code extension has been removed and will never be updated."
    if [ "$had_extension" = 1 ] && [ -n "$(vscode_extension_dirs)" ]; then
        echo "Uninstall it from the Extensions view of VS Code ($VSCODE_EXTENSION_ID)."
    fi
    echo "Use the web app instead: $url"
}

print_vscode_notice() {
    # The VS Code extension is gone: retire it and tell its users where
    # the product lives now, on the terminal (fd 3) and in the log, and
    # as the last install step so an old extension's progress toast
    # shows it too.
    local line lines=()
    while IFS= read -r line; do lines+=("$line"); done < <(retire_vscode_extension)
    print_box "${lines[@]}" >&3
    print_box "${lines[@]}" >> "$LOG_FILE"
    publish_step "${lines[*]}"
}

# The app directory kiss-web was confirmed to run from by
# restart_kiss_web_locked (empty when the restart was deferred or failed,
# or when launchd restarted the old registration instead:
# KISS_WEB_OLD_RUNTIME, restart_kiss_web_launch_agent).
KISS_WEB_SERVES=""
KISS_WEB_OLD_RUNTIME=""

retire_legacy_app_dir() {
    # Remove the installer's files from $1/kiss, the app directory of
    # state directory $1 from before the app was named after its home
    # (~/.s10s/kiss, now ~/.s10s/s10s), once kiss-web runs from the new
    # one, $2.  Anything else in it (a task's .kiss.artifacts, say) is
    # left to the user.  Nothing to do for the stock ~/.kiss/kiss.
    local legacy="$1/kiss" app="$2"
    [ "$legacy" != "$app" ] && [ ! -L "$legacy" ] && [ -d "$legacy/src/kiss" ] \
        && [ ! -e "$legacy/.git" ] || return 0
    if [ "$KISS_WEB_SERVES" != "$app" ]; then
        echo "   The old app directory $legacy is removed once kiss-web runs from $app."
        return 0
    fi
    rm -rf "$legacy/src" "$legacy/.venv" "$legacy/pyproject.toml" "$legacy/uv.lock" \
        "$legacy/README.md" "$legacy/LICENSE" "$legacy/.python-version"
    if rmdir "$legacy" 2>/dev/null; then
        echo "   Removed the old app directory $legacy (the app is in $app now)."
    else
        echo "   Removed the old app from $legacy (the app is in $app now); what else it holds is yours to remove."
    fi
}

absorb_problems() {
    # Take over the problems a nested pass recorded in brand home $1,
    # each line prefixed with the home, so the daemon this run starts
    # reports them (that home's daemon may never run).
    local file="$1/.install-problems" line
    [ -s "$file" ] || return 0
    while IFS= read -r line; do
        [ -z "$line" ] || record_problem "$(home_relative "$1"): $line"
    done < "$file"
    rm -f "$file"
}

move_problems_to() {
    # Record this run's problems in state directory $1 from now on, the
    # ones so far included.
    local file="$1/.install-problems"
    [ "$file" = "$PROBLEMS_FILE" ] && return 0
    if [ -s "$PROBLEMS_FILE" ]; then
        { cat "$PROBLEMS_FILE" >> "$file" && rm -f "$PROBLEMS_FILE"; } 2>/dev/null || true
    fi
    PROBLEMS_FILE="$file"
}

start_kiss_web_daemon() {
    # Register kiss-web from kiss_project $1 as the user's service
    # (launchd on macOS, systemd on Linux, a program started at logon on
    # Windows, a detached process elsewhere) serving work dir $2, and
    # (re)start it when that is safe.
    local project="$1" workdir="$2" kiss_web="$1/.venv/$VENV_BIN/kiss-web"
    local python="$1/.venv/$VENV_BIN/python" home lock
    if [ ! -x "$kiss_web" ]; then
        echo "   kiss-web not built in $project; not starting the daemon."
        return 0
    fi
    home="$("$python" -c 'from kiss.core.config import kiss_home; print(kiss_home())' | shell_path)" || return 0
    mkdir -p "$home"
    lock="$home/.kiss-web.restart.lock"
    if ! acquire_kiss_web_restart_lock "$lock"; then
        echo "   Another installer is restarting kiss-web; leaving it to that."
        return 0
    fi
    restart_kiss_web_locked "$project" "$workdir" "$home"
    release_kiss_web_restart_lock "$lock"
}

# Set once this run leaves a restart of kiss-web undone that it should
# have made (restart_kiss_web_locked): tasks are in flight, or the
# daemon could not be asked.
KISS_WEB_RESTART_DEFERRED=""

restart_kiss_web_locked() {
    # The decision and restart of start_kiss_web_daemon, under the lock:
    # kiss_project $1, work dir $2, state dir $3.
    local project="$1" workdir="$2" home="$3" kiss_web="$1/.venv/$VENV_BIN/kiss-web"
    local python="$1/.venv/$VENV_BIN/python" endpoint fingerprint stamp waited=0 asked=0
    endpoint="$home/sorcar-local.json"
    fingerprint="$(kiss_web_fingerprint "$project" "$workdir")" || return 0
    if [ "$(cat "$home/.kiss-web.fingerprint" 2>/dev/null)" = "$fingerprint" ] \
        && [ -f "$endpoint" ] && kiss_web_port_open; then
        echo "   kiss-web already serves this runtime; leaving it running."
        KISS_WEB_SERVES="$project"
        return 0
    fi
    # Every candidate is probed before anything is stopped.
    kiss_web_is_idle_anywhere "$python" "$home" || asked=$?
    # A restart that is not made here is made later from this script,
    # by kiss-web or by the user: a customer's install keeps the source
    # code until then (KISS_WEB_RESTART_DEFERRED, see the end of this
    # script).
    [ "$asked" = 0 ] || KISS_WEB_RESTART_DEFERRED=1
    if [ "$asked" = 2 ]; then
        warn "kiss-web was not restarted: Windows did not tell which kiss-web starts at logon (the reason is above), and that one may be running tasks. Run the install again."
        return 0
    elif [ "$asked" != 0 ]; then
        # Not from a --restart-only run: that is the daemon's own attempt,
        # and a record would have it retry at once, in a loop.
        if [ -n "$KISS_WEB_RESTART_PENDING" ] && [ "${_KISS_RESTART_ONLY:-0}" != 1 ] \
            && record_deferred_restart "$KISS_WEB_RESTART_PENDING" "$python" "$home" "$workdir"; then
            echo "   kiss-web has tasks in flight; restart deferred: kiss-web restarts itself onto this build once they finish."
        else
            echo "   kiss-web has tasks in flight; restart deferred (re-run this script once they finish)."
        fi
        return 0
    fi
    # "Up" below means the new daemon rewrote its endpoint file after this
    # stamp; the pause keeps that comparison valid on a bash whose ``-nt``
    # has whole-second resolution (macOS).
    stamp="$home/.kiss-web.restart-stamp"
    : > "$stamp"
    sleep 1
    if [ "$(uname -s)" = "Darwin" ]; then
        local uid plist="$HOME/Library/LaunchAgents/com.kiss.web-server.plist"
        uid="$(id -u)"
        if kiss_web_service_is_anothers "$plist" "gui/$uid/com.kiss.web-server"; then
            rm -f "$stamp"
            return 0
        fi
        write_kiss_web_plist "$plist" "$kiss_web" "$workdir" "$home"
        echo "   Restarting the kiss-web LaunchAgent..."
        if [ "${_KISS_INTERACTIVE:-}" = 1 ] && kiss_web_hosts_this_shell; then
            echo "   kiss-web hosts this terminal, so it closes with the daemon;"
            echo "   the install carries on and its remaining output is in $LOG_FILE."
        fi
        restart_kiss_web_launch_agent "gui/$uid/com.kiss.web-server" "gui/$uid" "$plist"
    elif [ "$(uname -s)" = "Linux" ] && systemctl --user show-environment &>/dev/null; then
        local unit="$HOME/.config/systemd/user/kiss-web.service"
        write_kiss_web_unit "$unit" "$kiss_web" "$workdir" "$home"
        # Asked after the reload: a unit of this $HOME that the manager
        # reads takes the name from one installed for every user.
        systemctl --user daemon-reload || true
        if kiss_web_service_is_anothers "$unit"; then
            rm -f "$stamp"
            return 0
        fi
        echo "   Restarting the kiss-web systemd user service..."
        # A shell kiss-web hosts (the webapp's Terminal tab) dies with the
        # daemon; this script survives it (see kiss-service-cgroup-escape)
        # and ``handle_hup`` sends the rest of its output to the log.
        if [ "${_KISS_INTERACTIVE:-}" = 1 ] && kiss_web_hosts_this_shell; then
            echo "   kiss-web hosts this terminal, so it closes with the daemon;"
            echo "   the install carries on and its remaining output is in $LOG_FILE."
        fi
        systemctl --user enable kiss-web.service &>/dev/null || true
        # The dying daemon hangs up its terminal, whose shell forwards the
        # SIGHUP to this script's whole process group; ignoring it in the
        # stop client keeps the stop blocking until the old daemon is gone.
        (trap '' HUP; exec systemctl --user stop kiss-web.service 2>/dev/null) || true
        stop_stray_kiss_web
        systemctl --user start kiss-web.service || warn "systemctl start failed"
        loginctl enable-linger "$(id -un)" 2>/dev/null || true
    elif on_windows; then
        # Windows has no per-user service manager: the app's own module
        # stops the kiss-web holding the port, registers kiss-web to
        # start at every logon and starts this one without a console
        # window (kiss/server/windows_install.py).
        echo "   Restarting kiss-web (it also starts at every logon)..."
        "$python" -m kiss.server.windows_install restart-daemon \
            --workdir "$workdir" --port "$KISS_WEB_PORT" < /dev/null \
            || warn "kiss-web could not be started"
    else
        echo "   Starting kiss-web as a detached background process..."
        stop_stray_kiss_web "$endpoint"
        # ``exec`` so no shell lingers holding this script's output open;
        # ``3>&-`` keeps the saved terminal (the password box's fd) and
        # ``9>&-`` the update lock out of the daemon.  The closes are a
        # separate ``exec``: ``exec CMD 9>&-`` leaks bash 3.2's (macOS)
        # undo copy of fd 9 into CMD, which then holds the lock.
        # The daemon gets a session of its own (``setsid``): it shuts down
        # on SIGHUP, which the terminal this install runs in sends its
        # session when it closes.  A perl without the POSIX module starts
        # it in this session.
        (cd "$workdir" && exec 3>&- 9>&- && exec perl -e 'eval { require POSIX; POSIX::setsid() }; exec { $ARGV[0] } @ARGV' "$kiss_web" >> "$home/kiss-web-stdout.log" 2>> "$home/kiss-web-stderr.log" < /dev/null) &
    fi
    while [ "$waited" -lt "${KISS_WEB_START_TIMEOUT:-90}" ]; do
        if [ "$endpoint" -nt "$stamp" ] && kiss_web_port_open; then
            echo "$fingerprint" > "$home/.kiss-web.fingerprint"
            rm -f "$stamp"
            # The restart on record is made.  An update a run left to
            # kiss-web stays on record: the new daemon makes it.
            [ -n "$(deferred_update_home "$home/.kiss-web.restart-pending" "$python")" ] \
                || rm -f "$home/.kiss-web.restart-pending"
            echo "   kiss-web is up (${waited}s): http://localhost:$KISS_WEB_PORT"
            [ -n "$KISS_WEB_OLD_RUNTIME" ] || KISS_WEB_SERVES="$project"
            return 0
        fi
        sleep 1
        waited=$((waited + 1))
    done
    rm -f "$stamp"
    warn "kiss-web did not come up within ${waited}s; see $home/kiss-web-stderr.log"
}
# END: kiss-runtime-setup

# ---------------------------------------------------------------------------
# The app directory
# ---------------------------------------------------------------------------
# BEGIN: kiss-app-files  (tests extract this block verbatim)
# Python files that a developer's install (``--dev``) installs as scripts
# rather than byte-compiled: glob patterns (bash ``case`` syntax, ``*``
# also matches ``/``) matched against the path relative to the app
# directory.  Every other ``*.py`` of the app is replaced by its ``.pyc``
# in step [3/5].
#
# The ones that every install keeps: a customer's has no other.
CUSTOMER_KEEP_SOURCE=(
    # Read as text by the webapp's version check (web_server._parse_version_py)
    # and by hatchling for the project version.
    "src/kiss/core/_version.py"
    # Programs of the private package that it starts by their ``.py`` path
    # (page_sweep.py, build_preview.py), and the check that SDLC writes
    # into a project's repository as text (gitrules.py).
    "singularity/multiuser/page_zero.py"
    "singularity/sdlc/build_redact.py"
    "singularity/sdlc/gitcheck.py"
)
# A customer's install loads the SEAs from their ``.pyc``
# (write_sea_declarations), and the modules below that are shipped to
# another machine belong to a SEA that does nothing there
# (/sync_history_and_memory).
COMPILE_KEEP_SOURCE=(
    "${CUSTOMER_KEEP_SOURCE[@]}"
    # The bundled SEAs: ``run_agent``, the ``sea`` CLI and the webapp
    # load them from their ``.py`` path (sea_commands.py, sea_lint.py).
    "src/kiss/agents/seas/*"
    # The SEAs of the private package, loaded the same way.
    "singularity/seas/*"
    # Channel SEAs (agents/third_party_agents/*/<channel>_sea.py) and the
    # cron prompt SEA (agents/sorcar/cron_prompt_sea.py): loaded by path too.
    "*_sea.py"
    # The ``/cron`` built-in command (BUILTIN_COMMANDS in sea_commands.py):
    # a SEA script like the others, located through its module name.
    "src/kiss/agents/sorcar/cron_agent.py"
    # kiss.scripts.sync_db ships its own source (``__file__``) and these
    # four modules' to the remote machine it synchronizes the database with.
    "src/kiss/scripts/sync_db.py"
    "src/kiss/agents/sorcar/chat_summary.py"
    "src/kiss/agents/sorcar/history_columns.py"
    "src/kiss/scripts/carry_over_tables.py"
    "src/kiss/agents/sorcar/db_files.py"
    # The /sync_history_and_memory SEA ships this module's source with its
    # memory_delta.py to the remote (peer_sync.MERGE_PAGES_PATH), and
    # scripts/sync-memory.sh runs it as a script.
    "src/kiss/scripts/merge_memory_pages.py"
)

keep_source() {
    # True when the app-relative path $1 stays a script: it is in
    # COMPILE_KEEP_SOURCE, or for a customer's install in
    # CUSTOMER_KEEP_SOURCE.
    local pattern patterns=("${COMPILE_KEEP_SOURCE[@]}")
    dev_install || patterns=("${CUSTOMER_KEEP_SOURCE[@]}")
    for pattern in "${patterns[@]}"; do
        # shellcheck disable=SC2254
        case "$1" in $pattern) return 0 ;; esac
    done
    return 1
}

project_is_git_checkout() {
    # True when $PROJECT_DIR is a git checkout of its own and git runs.
    # ``.git`` is looked for first: a tree without one that merely sits
    # inside some other repository (the Mac package's payload in a home
    # directory kept under version control) is in a work tree too, and
    # ``git ls-files`` lists none of its files.
    [ -e "$PROJECT_DIR/.git" ] \
        && (cd "$PROJECT_DIR" && git rev-parse --is-inside-work-tree >/dev/null 2>&1)
}

list_tree() {
    # Print the files of the checkout under its directory $1.  A git
    # checkout lists its tracked files, each name as it is on disk (git
    # would quote one with a letter outside ASCII); a tree without git
    # history (a tarball, the Mac package's payload) falls back to find.
    (
        cd "$PROJECT_DIR"
        if project_is_git_checkout; then
            git -c core.quotePath=false ls-files "$1"
        else
            find "$1" \( -name __pycache__ -o -name node_modules -o -name out \) -prune \
                -o -type f ! -name '*.pyc' ! -name .DS_Store -print
        fi
    )
}

list_app_files() {
    # Print, relative to the checkout, every file the app needs: the
    # project files uv builds the venv from, and the kiss package without
    # its tests and without the webapp's JS tooling (package.json, eslint,
    # the jsdom tests) — only the ``media`` frontend, which kiss-web serves.
    # From a checkout that has the private package (``singularity/``, see
    # kiss.core.singularity) the app gets it too: the Python packages in
    # it (its modules, its SEAs, its parts of the frontend) without the
    # tests, the JS tooling (the files at the top of its ``webapp``
    # that are not Python) and its part of the showcase, which only the
    # checkout's ``scripts/`` load.  A folder of it that is no Python package is
    # a project of its own and stays behind: the tunnel server, the
    # office suite, the documents.  A release has no such folder.
    local path top
    for path in pyproject.toml uv.lock README.md LICENSE; do
        [ -f "$PROJECT_DIR/$path" ] && echo "$path"
    done
    list_tree src/kiss | while IFS= read -r path; do
        case "$path" in
            src/kiss/tests/*) ;;
            src/kiss/webapp/media/*) echo "$path" ;;
            src/kiss/webapp/*) ;;
            *) echo "$path" ;;
        esac
    done
    if [ -f "$PROJECT_DIR/singularity/__init__.py" ]; then
        list_tree singularity | while IFS= read -r path; do
            top="${path#singularity/}"
            top="${top%%/*}"
            case "$path" in
                singularity/tests/*|singularity/webapp/test/*|singularity/showcase/*) ;;
                singularity/webapp/*/*|singularity/webapp/*.py) echo "$path" ;;
                singularity/webapp/*) ;;
                singularity/*/*)
                    if [ -f "$PROJECT_DIR/singularity/$top/__init__.py" ]; then
                        echo "$path"
                    fi ;;
                *) echo "$path" ;;
            esac
        done
    fi
}

# What copy_app_files replaces in $APP_DIR: all of the app but its
# environment.  The private package is named first.
APP_ENTRIES=(singularity src pyproject.toml uv.lock README.md LICENSE)

copy_app_files() {
    # Rebuild the project files, ``src`` and the private package of
    # $APP_DIR from the checkout.  The venv is kept (``uv sync`` reuses
    # it); the rest is replaced so a file removed upstream does not linger
    # (the private package of an app last installed from a checkout that
    # had one goes when this checkout has none).
    #
    # A kiss-web that runs from $APP_DIR reads these files meanwhile
    # (macOS and Linux leave it up during an update): a script of the
    # page and its private parts with every request for one, a module
    # that it has not imported yet.  So the files are copied to a folder
    # beside them and moved into place, a rename each, once all of them
    # are there: none is found half written, and a copy that fails
    # leaves the app as it was.  One process makes the renames, one
    # after the other, so a tree is missing for the time of a few
    # system calls.  The private package goes first and its successor
    # comes last: the released files of one app never lie beside the
    # private parts of the other, and a kiss-web that finds the private
    # package missing reads again (kiss.server.helpers.read_media).  On
    # Windows no kiss-web runs by now (stop_running_app), and a folder
    # with a file that some program holds open is not renamed there:
    # the files are replaced where they are.
    local list="$KISS_HOME_DIR/.install-files" count
    local incoming="$APP_DIR/.incoming" outgoing="$APP_DIR/.outgoing" into="$APP_DIR"
    mkdir -p "$APP_DIR"
    list_app_files > "$list"
    count="$(wc -l < "$list" | tr -d ' ')"
    if [ "$count" -eq 0 ]; then
        echo "   ERROR: no files to install found under $PROJECT_DIR/src/kiss"
        record_problem "ERROR: no files to install found under $PROJECT_DIR/src/kiss"
        rm -f "$list"
        return 1
    fi
    # What a run that was killed left of the two folders goes first.
    rm -rf "$incoming" "$outgoing"
    if on_windows; then
        (cd "$APP_DIR" && rm -rf "${APP_ENTRIES[@]}")
    else
        into="$incoming"
        mkdir "$incoming" "$outgoing" || { rm -f "$list"; return 1; }
    fi
    (cd "$PROJECT_DIR" && tar cf - -T "$list") | (cd "$into" && tar xf -) || {
        rm -rf "$list" "$incoming" "$outgoing"
        return 1
    }
    rm -f "$list"
    # The checkout's commit, shown next to the version in the Settings
    # panel (web_server._read_commit).  A tree without git history keeps
    # the ``_commit.txt`` it ships (the Mac package's payload has one; a
    # tarball has none).
    if [ -e "$PROJECT_DIR/.git" ]; then
        git -C "$PROJECT_DIR" rev-parse --short HEAD > "$into/src/kiss/core/_commit.txt" \
            2>/dev/null || rm -f "$into/src/kiss/core/_commit.txt"
    fi
    if [ "$into" = "$incoming" ]; then
        perl -e '
            sub move {
                my ($from, $to) = @_;
                return unless -e $from || -l $from;
                rename($from, $to) or die "$from: $!\n";
            }
            my ($app, $incoming, $outgoing, $private, @entries) = @ARGV;
            move("$app/$private", "$outgoing/$private");
            for my $entry (@entries) {
                move("$app/$entry", "$outgoing/$entry");
                move("$incoming/$entry", "$app/$entry");
            }
            move("$incoming/$private", "$app/$private");
        ' "$APP_DIR" "$incoming" "$outgoing" "${APP_ENTRIES[@]}" || return 1
        rm -rf "$incoming" "$outgoing"
    fi
    echo "   Copied $count files to $APP_DIR"
}

# A white-label brand keeps its own versions of these frontend files in
# the checkout's ``.brand/`` directory; the app gets them in place of the
# stock files.
BRAND_OVERLAY_FILES=(brand.json brand.css kiss-icon.svg kiss-icon.png welcome-logo.png welcome-logo-dark.png)
BRAND_MEDIA_REL="src/kiss/webapp/media"

copy_brand_overlay() {
    local overlay="$PROJECT_DIR/.brand" f
    [ -d "$overlay" ] || return 0
    echo "   Applying brand overlay from $overlay..."
    for f in "${BRAND_OVERLAY_FILES[@]}"; do
        [ -f "$overlay/$f" ] || continue
        cp -f "$overlay/$f" "$APP_DIR/$BRAND_MEDIA_REL/$f" || return 1
        echo "      $BRAND_MEDIA_REL/$f"
    done
}

app_uv_sync() {
    # ``uv sync`` (uv $1) of the project in $2 into the environment $3 on
    # Python $4, with the options ${@:5}.  The environment and the Python
    # are said here: a UV_PROJECT_ENVIRONMENT or a UV_PYTHON of the
    # caller's shell, set for projects of its own, would name others.
    UV_PROJECT_ENVIRONMENT="$3" run_with_heartbeat "uv sync" "$1" sync --directory "$2" \
        --python "$4" "${@:5}"
}

stage_python_environment() {
    # Build the app's environment once with uv ($1), from the checkout,
    # on a Python of APP_PYTHON_RANGE, in a directory of its own in the
    # state directory, and throw it away.  For an update that moves the
    # app to another Python line: uv removes an environment of another
    # line before it builds the new one, so what can fail for reasons
    # outside this machine -- the download of the new CPython, of every
    # wheel and of what builds the project -- is done here first and is
    # in uv's cache when the old environment goes.
    # The directory is this step's own, made by mktemp, and its name
    # (not its path: the state directory can be spelled another way the
    # next time) is written down in the file $made while it exists:
    # what a run that was killed during this step left behind is the
    # directory that file names, and no other is ever removed.  Without
    # that file nothing is built: its directory could not be told apart.
    local stage rc=0 made="$KISS_HOME_DIR/.python-staging"
    stage="$(cat "$made" 2>/dev/null || true)"
    case "$stage" in
        */*) ;;
        .python-staging.??????) rm -rf "$KISS_HOME_DIR/$stage" ;;
    esac
    stage="$(mktemp -d "$KISS_HOME_DIR/.python-staging.XXXXXX")" || return 1
    if ! echo "${stage##*/}" > "$made"; then
        rmdir "$stage"
        return 1
    fi
    app_uv_sync "$1" "$PROJECT_DIR" "$stage/venv" "$APP_PYTHON_RANGE" --frozen || rc=1
    rm -rf "$stage"
    rm -f "$made"
    return "$rc"
}

build_app_venv() {
    # Build the Python environment of $APP_DIR with uv ($1).
    local pin
    echo "   Installing Python dependencies in $APP_DIR..."
    # An app directory keeps the line its venv was built on, the pin
    # written below, while the range has that line.  Anything else (no
    # file, the range of a build that failed, a line the range has left
    # behind as on an app built before the range moved) gives way to the
    # range, and uv builds the venv anew on a line of it.
    pin="$(cat "$APP_DIR/.python-version" 2>/dev/null || true)"
    python_line_in_range "$pin" || pin="$APP_PYTHON_RANGE"
    echo "$pin" > "$APP_DIR/.python-version"
    app_uv_sync "$1" "$APP_DIR" "$APP_DIR/.venv" "$pin" || return 1
    # Pin the interpreter line uv chose: the ``.pyc`` files written below
    # load only on that line, so a later ``uv run`` must not switch it.
    "$APP_DIR/.venv/$VENV_BIN/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' \
        | shell_path text > "$APP_DIR/.python-version"
}

checkout_in_state_dir() {
    # Whether the checkout this script is run from is in a state
    # directory: the stock ~/.kiss or one this run installs an app into
    # (installed_homes).  It is then an app directory, whose environment
    # is build_app_venv's, or the bootstrap's clone ~/.kiss/kiss_ai,
    # where an old install left one that nothing runs from.  Each path
    # is taken as it is spelled and as it is physically: the clone can
    # be a link to another disk, and $HOME one too (macOS /var ->
    # /private/var).
    local checkout home physical path
    checkout="$(cd "$PROJECT_DIR" 2>/dev/null && pwd -P)" || checkout="$PROJECT_DIR"
    while IFS= read -r home; do
        home="${home%/}"
        [ -n "$home" ] || continue
        physical="$(cd "$home" 2>/dev/null && pwd -P)" || physical="$home"
        for path in "$PROJECT_DIR" "$checkout"; do
            case "$path/" in
                "$home/"*|"$physical/"*) return 0 ;;
            esac
        done
    done < <(echo "$HOME/.kiss"; installed_homes)
    return 1
}

CHECKOUT_VENV_MARK="Moved aside by install.sh, which builds this checkout's environment anew and puts this one back when that fails."

marked_by_install() {
    # Whether the environment $1 holds the file that
    # rebuild_checkout_venv puts into the one it moves aside:
    # ``.moved-by-install``, a file of its own (no link) with that line.
    # Any other entry of the name is somebody else's, and is neither
    # written nor removed.
    local mark="$1/.moved-by-install"
    [ -f "$mark" ] && [ ! -L "$mark" ] && grep -qxF -- "$CHECKOUT_VENV_MARK" "$mark" 2>/dev/null
}

restore_checkout_venv() {
    # Put the environment that rebuild_checkout_venv moved aside back in
    # its place, instead of the one that was begun there since.  It is
    # whole (build_checkout_venv), so nothing is asked of either.
    # Nothing to do when none is aside: a ``.venv.replaced`` without the
    # file that function puts into the one it moves is somebody else's.
    # A ``.venv`` with that file was not begun since.  Where the file
    # system does not rename the old one (a checkout in a layer of a
    # container's image), ``mv`` copies it aside and then removes it,
    # and one that is ended meanwhile leaves the file in both: which
    # of the two is whole is not known here, and both stay.
    local venv="$PROJECT_DIR/.venv" old="$PROJECT_DIR/.venv.replaced"
    marked_by_install "$old" || return 0
    if marked_by_install "$venv"; then
        warn "the Python environment of $PROJECT_DIR is in $venv and in $old, one of them whole (as a rule the one with more files) and the other a part of it: an install was ended while it copied it aside (its file system does not rename it). Keep the whole one as $venv, delete the other, and run the install again."
        return 1
    fi
    if rm -rf "$venv" && mv "$old" "$venv"; then
        rm -f "$venv/.moved-by-install"
        return 0
    fi
    warn "the Python environment of $PROJECT_DIR is in $old and could not be put back in its place; the next install tries again."
    return 1
}

build_checkout_venv() {
    # With uv ($1), build the checkout's environment in the place of the
    # old one, which is now ``.venv.replaced`` and keeps its packages in
    # $2 (``lib/python3.14``), from the lock file as it is (--frozen:
    # the install writes nothing else into the checkout).  As soon as
    # the new one is there it gets two links: ``.replaced``, to the old
    # one, and through it one to those packages, at the path by which
    # the programs that run from them import what they have not
    # imported yet, beside its own ``lib/python3.15`` (on Windows that
    # path does not name the line, and there are none).  Links, so that
    # the old one stays whole: a uv that builds the environment anew at
    # ``uv sync`` removes what is in it.  The new one has to be on a
    # line of the range.  The old one then takes the place of the link
    # to it: from that rename on the new environment is the checkout's,
    # and nothing is left to do.
    local venv="$PROJECT_DIR/.venv" old="$PROJECT_DIR/.venv.replaced"
    "${CHECKOUT_UV[@]}" "$1" venv -q --directory "$PROJECT_DIR" --python "$APP_PYTHON_RANGE" \
        "$venv" || return 1
    if [ -d "$old/$2" ]; then
        ln -s ../.venv.replaced "$venv/.replaced" && ln -s "../.replaced/$2" "$venv/$2" || return 1
    fi
    run_with_heartbeat "uv sync" "${CHECKOUT_UV[@]}" UV_PROJECT_ENVIRONMENT="$venv" "$1" sync \
        --directory "$PROJECT_DIR" --python "$APP_PYTHON_RANGE" --frozen || return 1
    python_line_in_range "$(python_line_of "$venv/$VENV_BIN/python")" || return 1
    rm -f "$venv/.replaced" && mv "$old" "$venv/.replaced"
}

rebuild_checkout_venv() {
    # Build the environment of the checkout this script is run from anew
    # with uv ($1), when it is on a Python line APP_PYTHON_RANGE does not
    # have.  A development checkout (``git clone``, then ``./install.sh``)
    # keeps a ``.venv`` of its own, for its tests and ``uv run``: an
    # update that moves the app to another line would leave it on the
    # old one, where the project no longer runs.  Left as they are,
    # without a word: a checkout in a state directory
    # (checkout_in_state_dir), one without an environment or whose
    # Python does not answer (app_leaves_python_line), and a ``.venv``
    # that is a link: the environment is another checkout's.  The pass
    # for another brand's home leaves it to the run that started it: the
    # checkout is the same, and only that run knows every home it
    # installs into.
    # uv would remove the old environment and then build the new one.
    # Here the old one is moved aside first, as ``.venv.replaced``
    # (git does not list it: uv's own ``.gitignore`` is in it) and with
    # a file ``.moved-by-install`` in it that says so, by which the name
    # is known to be this function's (marked_by_install); an entry of
    # either name that is somebody else's is in the way, and stays.  The
    # old one is aside only while this goes on, and is put back when
    # anything fails (restore_checkout_venv): by this function, by the
    # exit trap when the run is ended meanwhile (CHECKOUT_VENV_MOVED
    # says that this run moves one aside), and by the next run after
    # one that was killed.  No program that runs from the old one is
    # looked for, and nothing in the old one is deleted but that file:
    # it ends up inside the new one, as ``.venv/.replaced``, where its
    # packages are what such a program finds at their path
    # (build_checkout_venv; for the moment it takes to make each of the
    # two environments the checkout's, they are not there), until the
    # developer deletes it.
    # The uv of this install can be inside the old one, and is gone
    # with it.
    # A failure is a warning, and the app is installed all the same.
    # So is a ``.python-version`` of the checkout that asks for another
    # Python: uv is asked which one a command of the checkout takes when
    # none is named, as the developer's ``uv run`` there will.
    local venv="$PROJECT_DIR/.venv" old="$PROJECT_DIR/.venv.replaced" line python takes why=""
    local mark="$venv/.moved-by-install"
    [ -z "${_KISS_BRAND_PASS:-}" ] && [ ! -L "$venv" ] && ! checkout_in_state_dir || return 0
    restore_checkout_venv || return 0
    app_leaves_python_line "$PROJECT_DIR" || return 0
    line="$(python_line_of "$venv/$VENV_BIN/python")" || return 0
    echo "   Rebuilding the environment of the checkout $PROJECT_DIR on Python $APP_PYTHON_RANGE..."
    if [ -e "$old" ] || [ -L "$old" ]; then
        why="$old is in the way; move it elsewhere and run the install again"
    elif { [ -e "$mark" ] || [ -L "$mark" ]; } && ! marked_by_install "$venv"; then
        why="$mark is in the way; move it elsewhere and run the install again"
    else
        CHECKOUT_VENV_MOVED=1
        if ! echo "$CHECKOUT_VENV_MARK" > "$mark" || ! mv "$venv" "$old"; then
            # Where a ``mv`` that copies has left a part of the copy,
            # the file stays in the old one, which that part does not
            # replace then (restore_checkout_venv).
            [ -e "$old" ] || rm -f "$mark" || true
            why="it could not be moved aside (on Windows, a program that runs from it holds it); run the install again once that is settled"
        elif ! command -v "$1" >/dev/null 2>&1; then
            why="the uv of this install is inside it; run the install again with a uv outside it first on PATH"
        elif ! build_checkout_venv "$1" "lib/python$line"; then
            why="uv failed to build it (its messages are in $LOG_FILE); run the install again once what they report is settled"
        fi
        CHECKOUT_VENV_MOVED=""
        [ -z "$why" ] || restore_checkout_venv || return 0
    fi
    if [ -n "$why" ]; then
        warn "the Python environment of $PROJECT_DIR was not built anew on Python $APP_PYTHON_RANGE, which the project now needs, and is as it was: $why."
        return 0
    fi
    rm -f "$venv/.replaced/.moved-by-install" || true
    echo "   The environment it replaces is in $venv/.replaced, for the programs that still run from it: that directory can be deleted once they are closed."
    [ -f "$PROJECT_DIR/.python-version" ] || return 0
    python="$("${CHECKOUT_UV[@]}" "$1" python find --directory "$PROJECT_DIR" 2>/dev/null | shell_path)" \
        && line="$(python_line_of "$python")" || line=""
    takes="takes Python $line"
    [ -n "$line" ] || takes="finds no Python"
    python_line_in_range "$line" \
        || warn "the .python-version file of $PROJECT_DIR does not ask for the Python $APP_PYTHON_RANGE its environment is now built on (uv $takes by it): a 'uv run' or 'uv sync' that names no Python does not use the environment there until that file names a Python of the range or is removed."
}

write_sea_declarations() {
    # A customer's install: write beside every SEA script among the
    # sources $2 (one path a line; the SEAs of COMPILE_KEEP_SOURCE) the
    # file that holds what the app reads from a SEA's source -- that it
    # is hidden, the channel it serves -- before compile_app_library
    # deletes that source (sea_settings.write_declarations, run by
    # Python $1 without a ``__pycache__`` of its own left behind).
    local path seas=()
    while IFS= read -r path; do
        case "$path" in
            *_sea.py|*/src/kiss/agents/sorcar/cron_agent.py) seas+=("$path") ;;
        esac
    done <<< "$2"
    [ "${#seas[@]}" -gt 0 ] || return 0
    KISS_HOME="$KISS_HOME_DIR" "$1" -B -c 'import sys
from kiss.agents.sorcar.sea_settings import write_declarations
for source in sys.argv[1:]:
    write_declarations(source)' "${seas[@]}"
}

compile_app_library() {
    # Byte-compile the library with the venv's own interpreter (a ``.pyc``
    # loads only on the Python line that wrote it) and delete the compiled
    # sources.  ``-b`` writes ``foo.pyc`` beside ``foo.py``, where Python
    # imports it once ``foo.py`` is gone; ``unchecked-hash`` keeps Python
    # from looking for a source to validate it against.  The files that
    # stay as scripts (keep_source) lose their ``.pyc`` instead.
    # The private package, where the app has one, is compiled with it.
    # A tree that cannot be walked fails the step: its sources would stay.
    local python="$APP_DIR/.venv/$VENV_BIN/python" path rel sources
    local compiled=0 scripts=0 trees=("$APP_DIR/src")
    if [ -d "$APP_DIR/singularity" ]; then
        trees+=("$APP_DIR/singularity")
    fi
    "$python" -m compileall -q -f -b --invalidation-mode unchecked-hash "${trees[@]}" || return 1
    find "${trees[@]}" -name __pycache__ -type d -prune -exec rm -rf {} + || return 1
    sources="$(find "${trees[@]}" -name '*.py' -type f)" || return 1
    dev_install || write_sea_declarations "$python" "$sources" || return 1
    while IFS= read -r path; do
        [ -n "$path" ] || continue
        rel="${path#"$APP_DIR"/}"
        if keep_source "$rel"; then
            rm -f "${path%.py}.pyc"
            scripts=$((scripts + 1))
        else
            rm -f "$path"
            compiled=$((compiled + 1))
        fi
    done <<< "$sources"
    echo "   Byte-compiled $compiled modules; $scripts Python scripts kept as source"
}
# END: kiss-app-files

# ---------------------------------------------------------------------------
# Deleting the source code (a customer's install)
# ---------------------------------------------------------------------------
# BEGIN: kiss-source-removal  (tests extract this block verbatim)
# The copies of the source code that an installer makes for itself: the
# clone of the curl bootstrap (scripts/install.sh) and the payload that
# the Linux, Mac and Windows installers unpack.  Each replaces its
# directory as a whole, and so does a customer's install.
SOURCE_COPIES=("$HOME/.kiss/kiss_ai" "$HOME/.kiss/kiss_pkg")

installer_owns() {
    # Whether directory $1 is one of SOURCE_COPIES.  A symbolic link of
    # that name is the user's, and so is the directory it names.
    local copy
    for copy in "${SOURCE_COPIES[@]}"; do
        [ -L "$copy" ] || [ ! "$1" -ef "$copy" ] || return 0
    done
    return 1
}

unsaved_work() {
    # Print, one a line, why deleting the source tree in directory $1
    # would lose work that is nowhere else.  A git checkout: it has
    # changes that are not committed, files whose changes git was told
    # not to look for (``git update-index --assume-unchanged`` and
    # ``--skip-worktree`` keep an edit out of ``git status``), stashes,
    # commits that no remote branch and no tag has, or worktrees of
    # other branches; one that does not answer every one of these
    # questions is taken to have some.  A tree without history of its
    # own: a checkout that begins further up tracks files in it.
    local tree="$1" changed watched stashed unpushed worktrees
    if [ ! -e "$tree/.git" ]; then
        [ -z "$(git -C "$tree" ls-files 2>/dev/null | head -n 1)" ] \
            || echo "it holds files of a git checkout that begins further up"
    elif [ ! -d "$tree/.git" ]; then
        echo "it is a worktree of another checkout"
    elif ! { changed="$(git -C "$tree" status --porcelain --untracked-files=no)" \
            && watched="$(git -C "$tree" ls-files -v)" \
            && stashed="$(git -C "$tree" stash list)" \
            && unpushed="$(git -C "$tree" log -n 1 --format=%h --branches HEAD --not --remotes --tags)" \
            && worktrees="$(git -C "$tree" worktree list --porcelain)"; } 2>/dev/null; then
        echo "git could not be asked what it holds"
    else
        [ -z "$changed" ] || echo "it has changes that are not committed"
        # ``ls-files -v`` marks such a file with a lower-case letter or S.
        ! grep -q '^[a-zS] ' <<< "$watched" \
            || echo "it has files whose changes git was told not to look for"
        [ -z "$stashed" ] || echo "it has stashed changes"
        [ -z "$unpushed" ] || echo "it has commits that are on no remote"
        [ "$(grep -c '^worktree ' <<< "$worktrees")" -le 1 ] \
            || echo "it has worktrees of other branches"
    fi
}

install_path_in() {
    # Print the first of the directories this install needs -- the home
    # directory, the state directories, the app, the directory of the
    # CLI -- that is directory $1 or inside it; nothing when none is.
    # Physical paths, as in daemon_work_dir.
    local tree needed physical
    tree="$(cd "$1" 2>/dev/null && pwd -P)" || return 0
    while IFS= read -r needed; do
        physical="$(cd "$needed" 2>/dev/null && pwd -P)" || continue
        case "$physical/" in
            "${tree%/}/"*)
                echo "$needed"
                return 0 ;;
        esac
    done < <(printf '%s\n' "$HOME" "$LOG_DIR" "$BIN_DIR" "$APP_DIR"; installed_homes)
}

remove_source_tree() {
    # Delete the copy of the source code in directory $1.  A checkout of
    # the user's loses the files git tracks, its history, the Python
    # environment and every ``__pycache__``, then each directory that is
    # left empty: what else the user keeps there stays.  A tree without
    # git history (an unpacked archive) has no list of its files, and a
    # copy an installer made (installer_owns) is the installer's: the
    # directory goes with all that is in it, but for the uninstaller
    # that the Windows setup program keeps in its payload's directory
    # (scripts/windows-exe/installer.nsi).  Nothing is deleted from a
    # tree that holds a directory this install needs (install_path_in)
    # or work of the user's (unsaved_work): a warning says which, and
    # the tree stays.
    local tree needed work
    # The physical path: find does not enter a directory that it is
    # given as a link.
    tree="$(cd "$1" 2>/dev/null && pwd -P)" || return 0
    needed="$(install_path_in "$tree")"
    if [ -n "$needed" ]; then
        warn "the source code in $tree was not deleted: that directory is or holds $needed, which this install needs. Delete the source code yourself."
        return 0
    fi
    work="$(unsaved_work "$tree")"
    if [ -n "$work" ]; then
        warn "the source code in $tree was not deleted, which could lose work of yours: ${work//$'\n'/, }. Delete the directory yourself once nothing in it is needed, or run './install.sh --dev' to keep the source code."
        return 0
    fi
    if [ -d "$tree/.git" ] && ! installer_owns "$tree"; then
        (cd "$tree" && git ls-files -z | xargs -0 rm -f --) \
            && rm -rf "$tree/.git" "$tree/.venv" \
            && find "$tree" -name __pycache__ -type d -prune -exec rm -rf {} + \
            && find "$tree" -type d -empty -delete
    else
        find "$tree" -mindepth 1 -maxdepth 1 ! -name uninstall.exe -exec rm -rf {} + \
            && { rmdir "$tree" 2>/dev/null || true; }
    fi || {
        warn "the source code in $tree could not be deleted in full (the reason is above). Delete it yourself."
        return 0
    }
    if [ -e "$tree" ]; then
        echo "   Deleted the source code in $tree; what else was in that directory is still there."
    else
        echo "   Deleted $tree"
    fi
}

remove_source_code() {
    # The end of a customer's install: delete the source code of KISS
    # Sorcar from this machine -- the tree this script is run from and
    # the copies an installer made (SOURCE_COPIES; a symbolic link of
    # such a name is the user's, and what it names is left alone).  From
    # the home directory: the one this script was started in may be
    # among what goes.
    local tree
    report_step "Deleting the source code..."
    cd "$HOME" 2>/dev/null || cd /
    rm -f "$PROJECT_DIR/$REMOVE_AFTER_RESTART_MARK"
    remove_source_tree "$PROJECT_DIR"
    for tree in "${SOURCE_COPIES[@]}"; do
        if [ ! -L "$tree" ]; then
            [ "$tree" -ef "$PROJECT_DIR" ] || remove_source_tree "$tree"
        elif [ -e "$tree" ] && [ ! "$tree" -ef "$PROJECT_DIR" ]; then
            warn "$tree is a link to another directory, not a copy an installer made: nothing was deleted there. Delete the source code in it yourself, if it holds any."
        fi
    done
}
# END: kiss-source-removal

# BEGIN: kiss-stop-running-app  (tests extract this block verbatim)
stop_running_app() {
    # Windows only: stop the kiss-web that runs from $APP_DIR, before its
    # files are replaced.  Windows keeps the files of a running program
    # locked (``uv sync`` fails on ``.venv\Scripts\kiss-web.exe``: "being
    # used by another process"), so there the daemon cannot stay up
    # during an update as it does on macOS and Linux; step [5/5] starts
    # the new one.  Never with tasks in flight, and not past a kiss-web
    # that does not stop (the app's module says why): the install ends
    # there, and nothing was touched.
    local python="$APP_DIR/.venv/$VENV_BIN/python"
    [ -x "$python" ] && kiss_web_port_open || return 0
    kiss_web_is_idle "$python" "$KISS_HOME_DIR/sorcar-local.json" \
        || fail "${BRAND_PRODUCT_NAME:-KISS Sorcar} is running tasks, and Windows cannot update a running app. Run the install again when they are done."
    "$python" -m kiss.server.windows_install stop-daemon \
        --port "$KISS_WEB_PORT" --app "$APP_DIR" < /dev/null \
        || fail "kiss-web could not be stopped (the reason is above), and Windows cannot update a running app. End the program that listens on port $KISS_WEB_PORT and run the install again."
}
# END: kiss-stop-running-app

cmd_path() {
    # Path $1 as a ``.cmd`` file names it: in Windows spelling, with the
    # profile directory as %USERPROFILE%.  cmd reads a ``.cmd`` file in
    # the console's code page, in which a profile name outside ASCII
    # (José) written here as UTF-8 would name another directory.
    local path profile
    path="$(cygpath -w "$1")"
    profile="$(cygpath -w "$HOME")"
    case "$path" in
        "$profile"\\*) path="%USERPROFILE%${path#"$profile"}" ;;
    esac
    printf '%s' "$path"
}

install_sorcar_cli() {
    # The ``sorcar`` CLI wrapper, bound to $APP_DIR through uv ($1).  On
    # Windows that bash script serves Git Bash, and ``sorcar.cmd`` beside
    # it does the same for cmd and PowerShell.  The user's PATH there
    # gets $BIN_DIR and, for a Git that is not on it (one installed for
    # Git Bash only, or the setup program's), the directory of ``git``:
    # the daemon runs git, and is started with that PATH.
    local git_cmd=""
    if on_windows; then
        [ ! -f /cmd/git.exe ] || git_cmd="$(cygpath -w /cmd)"
        printf '%s\r\n' '@echo off' \
            "rem Installed by ${BRAND_PRODUCT_NAME:-KISS Sorcar} install.sh" \
            'set "KISS_WORKDIR=%CD%"' \
            "\"$(cmd_path "$1")\" run --directory \"$(cmd_path "$APP_DIR")\" sorcar %*" \
            > "$BIN_DIR/sorcar.cmd" || warn "could not install the sorcar CLI at $BIN_DIR/sorcar.cmd"
        # shellcheck disable=SC2086  # $git_cmd is one path or nothing
        "$APP_DIR/.venv/$VENV_BIN/python" -m kiss.server.windows_install add-path \
            "$(cygpath -w "$BIN_DIR")" ${git_cmd:+"$git_cmd"} < /dev/null \
            || warn "could not add $BIN_DIR to your PATH"
    fi
    if printf '%s\n' '#!/bin/bash' \
            "# Installed by ${BRAND_PRODUCT_NAME:-KISS Sorcar} install.sh" \
            'export KISS_WORKDIR="$PWD"' \
            "exec \"$1\" run --directory \"$APP_DIR\" sorcar \"\$@\"" > "$BIN_DIR/sorcar.tmp" \
            && chmod 755 "$BIN_DIR/sorcar.tmp" && mv -f "$BIN_DIR/sorcar.tmp" "$BIN_DIR/sorcar"; then
        echo "   Installed the sorcar CLI at $BIN_DIR/sorcar"
    else
        warn "could not install the sorcar CLI at $BIN_DIR/sorcar"
    fi
    add_local_bin_to_shell_rc
}

# BEGIN: kiss-repo-launchers  (tests extract this block verbatim)
REPO_SCRIPT_LAUNCHER_MARK="# Installed by install.sh — launcher for"

remove_repo_script_launcher() {
    # Remove the launcher of the checkout's $1 script that an earlier
    # install left in $BIN_DIR (install_repo_script_launcher).  A file
    # of that name without the launcher's line is somebody else's, and
    # stays.
    local launcher="$BIN_DIR/$1"
    grep -qsF -- "$REPO_SCRIPT_LAUNCHER_MARK" "$launcher" || return 0
    rm -f "$launcher"
    echo "   Removed $launcher, a launcher of a checkout's script"
}

install_repo_script_launcher() {
    # A launcher in $BIN_DIR for the checkout's $1 script (rsorcar,
    # sorcar-docker): a wrapper, not a symlink or copy, so the script sees
    # its own directory as the checkout.
    local name="$1"
    local target="$PROJECT_DIR/$name"
    if [ ! -f "$target" ]; then
        warn "$target not found — skipping $name launcher."
        return 0
    fi
    {
        echo '#!/bin/bash'
        echo "$REPO_SCRIPT_LAUNCHER_MARK $target"
        echo "# Wrapper (not a symlink/copy): the real script must see its own"
        echo "# directory as the KISS Sorcar checkout."
        # %q: the path as a shell literal, never re-expanded by the launcher.
        printf 'exec bash %q "$@"\n' "$target"
    } > "$BIN_DIR/$name"
    chmod +x "$BIN_DIR/$name"
    echo "   Installed $BIN_DIR/$name -> $target"
}

update_repo_script_launchers() {
    # The launchers of the checkout's scripts are a developer's: a
    # customer's install has no checkout for them to start, and removes
    # the ones an earlier install left.
    local name
    for name in rsorcar sorcar-docker; do
        if dev_install; then
            install_repo_script_launcher "$name"
        else
            remove_repo_script_launcher "$name"
        fi
    done
}
# END: kiss-repo-launchers

install_playwright_chromium() {
    # Playwright's Chromium for the browser tools, through uv ($1).
    echo "   Installing Playwright Chromium..."
    if ! run_with_heartbeat "playwright install" "$1" run --directory "$APP_DIR" python -m playwright install chromium; then
        warn "Playwright Chromium install failed; run '$APP_DIR/.venv/$VENV_BIN/python -m playwright install chromium' later."
    elif [ "$(uname -s)" = "Linux" ]; then
        # Chromium's system libraries need root (install-deps calls sudo
        # itself); only try when that cannot stall on a password prompt.
        if [ "$(id -u)" = 0 ] || sudo -n true 2>/dev/null; then
            (cd "$APP_DIR" && "$1" run python -m playwright install-deps chromium) \
                || warn "Chromium system libraries not installed (playwright install-deps failed)."
        else
            echo "   Chromium system libraries: run 'sudo $APP_DIR/.venv/$VENV_BIN/python -m playwright install-deps chromium' if the browser fails to start."
        fi
    fi
}

# Tee stdout+stderr to the install log AND the terminal.  A process
# substitution, not a ``{ … } | tee`` pipeline: bash resets trapped
# signals to their default disposition inside a pipeline's subshells, so
# the INT/TERM/HUP traps above would be dead for the whole install body;
# the script also keeps its own pid (the lock, the progress file and the
# daemon's updater all name it) and ``set -e`` keeps seeing the script's
# exit status.  The tee child ignores
# INT/TERM/HUP so a stray terminal signal cannot cut the log short, and
# closes the lock fd so it never keeps the update lock alive.
# fd 3 keeps the terminal: the remote-access password is printed there
# at the end, and must not land in the log.  A nested brand-home pass
# (``_KISS_BRAND_PASS``, step [5/5]) writes to the outer run's tee
# instead: its own tee would put every line in the log twice.
# BEGIN: kiss-log-tee  (tests extract this block verbatim)
exec 3>&1
if [ -z "${_KISS_BRAND_PASS:-}" ]; then
    exec > >(trap '' INT TERM HUP; exec 9>&-; exec tee -a "$LOG_FILE") 2>&1
else
    exec 2>&1
fi
# END: kiss-log-tee

{
    echo "=== ${BRAND_PRODUCT_NAME:-KISS Sorcar} App Install ==="
    echo "Date: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    echo "Checkout: $PROJECT_DIR"
    echo "App directory: $APP_DIR"
    echo "OS: $OS ($ARCH)"
    if [ "$_KISS_INTERACTIVE" = 1 ]; then
        echo "Mode: interactive (Ctrl-C twice aborts)"
    else
        echo "Mode: non-interactive"
    fi
    if [ "$_KISS_RESTART_ONLY" = 1 ]; then
        :
    elif dev_install; then
        echo "Install: a developer's (--dev); the source code stays in $PROJECT_DIR"
    else
        echo "Install: a customer's; the source code in $PROJECT_DIR is deleted when the app is installed ('./install.sh --dev' keeps it)"
    fi
    echo ""

    if [ ! -d "$PROJECT_DIR/src/kiss" ]; then
        fail "$PROJECT_DIR/src/kiss not found; run this script from a KISS Sorcar checkout."
    fi

    # --restart-only: what the deferred run's step [5/5] left undone, the
    # daemon restart onto the app it installed; nothing else runs but the
    # deleting of the source code that a customer's run left to it.
    if [ "$_KISS_RESTART_ONLY" = 1 ]; then
        report_step "Restarting kiss-web onto the app in $APP_DIR..."
        start_kiss_web_daemon "$APP_DIR" "$USER_PWD" \
            || warn "kiss-web was not restarted; start it with '$APP_DIR/.venv/$VENV_BIN/kiss-web'."
        retire_legacy_app_dir "$KISS_HOME_DIR" "$APP_DIR"
        if removes_source && [ -z "$KISS_WEB_RESTART_DEFERRED" ]; then
            remove_source_code
        fi
        exit 0
    fi

    # A developer's install is not turned into a customer's unasked (see
    # "Development and customer installs"), in none of the state
    # directories this run installs into: the pass for a brand's home
    # that stopped there would leave this run to delete the checkout.
    # No app and no source code is touched yet.
    if dev_install; then
        rm -f "$PROJECT_DIR/$REMOVE_AFTER_RESTART_MARK"
    elif [ "$_KISS_MODE" != --customer ]; then
        while IFS= read -r home; do
            ! has_dev_install "$home" \
                || fail "$home has a developer's install, and an install without --dev is a customer's: it would replace that one and delete the source code in $PROJECT_DIR. Nothing was installed or deleted. Run './install.sh --dev' to update the developer's install, or './install.sh --customer' to replace it with a customer's."
        done < <(installed_homes)
    fi

    # An update that moves an app to another Python line.  uv removes an
    # environment of another line before it builds the new one, and step
    # [3/5] leaves ``.pyc`` files that only the new line loads: a kiss-web
    # still running on the old line (macOS and Linux leave it up during
    # an update) would find neither its packages nor a module it has not
    # imported yet.  So the new environment is built once first, with
    # nothing touched (stage_python_environment), and then the app is
    # replaced only where no kiss-web can admit a task: none runs, or
    # this run is the one a kiss-web makes for itself, with no task in
    # flight and none admitted until it ends.  That is the run the
    # kiss-web found here started (--deferred-update names the process
    # that did): one that another process started, or a daemon that has
    # been restarted since, holds no task back for it.  Any other run
    # that finds a kiss-web leaves the update to it
    # (leave_update_to_kiss_web), busy or idle -- an idle one may start
    # a task the moment after it is asked -- or stops here where it
    # cannot: the daemon is too old to make it or does not answer, two
    # daemons run, or KISS_SKIP_LAUNCH keeps the daemon out of this
    # run's hands (a brand pass has it set).
    OLD_PYTHON="$(python_of_leaving_app)"
    if [ -n "$OLD_PYTHON" ]; then
        report_step "Preparing the move to Python $APP_PYTHON_RANGE..."
        if ! UV="$(ensure_uv)"; then
            fail "uv is not available and could not be installed (https://astral.sh/uv)."
        fi
        if ! stage_python_environment "$UV"; then
            fail "the Python environment of the update could not be built; $APP_DIR is unchanged"
        fi
        if [ "$OS" != Windows ]; then
            STOP_KISS_WEB="${BRAND_PRODUCT_NAME:-KISS Sorcar} is running and would not survive the move to another Python line, and this run cannot leave the update to it. Stop kiss-web (Linux: systemctl --user stop kiss-web.service; macOS: launchctl bootout gui/$(id -u)/com.kiss.web-server; otherwise end the kiss-web process) and run the install again."
            if ! kiss_web_for_update_anywhere "$OLD_PYTHON"; then
                fail "$STOP_KISS_WEB"
            fi
            if [ -n "$KISS_WEB_UPDATE_PID" ] && [ "$KISS_WEB_UPDATE_PID" != "$_KISS_DEFERRED_UPDATE" ]; then
                if [ -n "${KISS_SKIP_LAUNCH:-}" ] || ! leave_update_to_kiss_web \
                        "$KISS_WEB_UPDATE_RECORD" "$OLD_PYTHON" "$KISS_HOME_DIR" "$USER_PWD"; then
                    fail "$STOP_KISS_WEB"
                fi
                echo "   kiss-web is running and would not survive the move to another Python line:"
                echo "   it installs the update itself once no task is in flight, and starts none meanwhile"
                echo "   (its progress: ${KISS_WEB_UPDATE_RECORD%/*}/update.log)."
                exit 0
            fi
        fi
        echo ""
    fi

    if [ "$OS" = Windows ]; then
        stop_running_app
    fi

    report_step "[1/5] Copying ${BRAND_PRODUCT_NAME:-KISS Sorcar} to $APP_DIR..."
    copy_app_files
    copy_brand_overlay
    echo ""

    report_step "[2/5] Building the Python environment..."
    if ! UV="$(ensure_uv)"; then
        fail "uv is not available and could not be installed (https://astral.sh/uv)."
    fi
    echo "   Using uv at $UV"
    if ! build_app_venv "$UV"; then
        if [ "$OS" = Windows ]; then
            fail "uv sync failed in $APP_DIR (close every program that runs from it, a sorcar in a terminal for one, and run the install again)"
        fi
        fail "uv sync failed in $APP_DIR"
    fi
    # A customer's install deletes the checkout, environment and all.
    ! dev_install || rebuild_checkout_venv "$UV"
    echo ""

    report_step "[3/5] Byte-compiling the library..."
    if ! compile_app_library; then
        fail "byte-compiling the app in $APP_DIR failed"
    fi
    # The app is built anew: an update of it that a run left to kiss-web
    # is made.
    rm -f "$KISS_HOME_DIR/$UPDATE_PENDING_FILE"
    echo ""

    report_step "[4/5] Installing the sorcar CLI, Playwright Chromium and cloudflared..."
    install_sorcar_cli "$UV"
    update_repo_script_launchers
    install_playwright_chromium "$UV"
    install_cloudflared
    echo ""

    report_step "[5/5] Finishing the setup..."
    # An installed KISS Sorcar (a project root without .git, as $APP_DIR)
    # reads its model catalog from $KISS_HOME/MODEL_INFO.json
    # (kiss.core.models.model_info._select_catalog_path); refresh that copy
    # from the bundled file on every install.  User overrides live in
    # ~/.kiss/MY_MODELS.json and are never touched.
    MODEL_INFO_SRC="$PROJECT_DIR/src/kiss/core/models/MODEL_INFO.json"
    MODEL_INFO_DST="$KISS_HOME_DIR/MODEL_INFO.json"
    if [ -f "$MODEL_INFO_SRC" ]; then
        cp "$MODEL_INFO_SRC" "$MODEL_INFO_DST"
        echo "   Copied MODEL_INFO.json to $MODEL_INFO_DST"
    else
        warn "$MODEL_INFO_SRC not found; skipped the $KISS_HOME_DIR copy"
    fi

    # A developer's install says so in its state directory (see
    # "Development and customer installs"): the app reads the file.
    if dev_install; then
        echo "install.sh --dev wrote this file: $KISS_HOME_DIR has a developer's install of ${BRAND_PRODUCT_NAME:-KISS Sorcar}." \
            > "$KISS_HOME_DIR/$DEV_INSTALL_MARK" \
            || warn "could not write $KISS_HOME_DIR/$DEV_INSTALL_MARK: this machine is taken for a customer's (no /sync_history_and_memory)."
    else
        rm -f "$KISS_HOME_DIR/$DEV_INSTALL_MARK"
    fi

    # Post-install hooks: every executable in $KISS_HOME_DIR/post-install.d/
    # runs now, with the app on disk and before the daemon restart, so a
    # layer that patches the installed files (a white-label brand) is
    # applied before the daemon serves them.  Hooks run in name order
    # with KISS_HOME and KISS_APP_DIR set and no stdin; a failing hook is
    # reported and the install still completes.  A hook that runs a
    # brand's installer out of a git checkout gets that checkout pulled
    # to its upstream first (update_brand_checkout), so the brand steps
    # it performs are the brand's latest.
# BEGIN: kiss-post-install-hooks  (tests extract this block verbatim)
    for hook in "$KISS_HOME_DIR"/post-install.d/*; do
        [ -f "$hook" ] && [ -x "$hook" ] || continue
        update_brand_checkout "$hook"
        echo "   Running post-install hook $hook..."
        hook_rc=0
        KISS_HOME="$KISS_HOME_DIR" KISS_APP_DIR="$APP_DIR" "$hook" < /dev/null || hook_rc=$?
        if [ "$hook_rc" != 0 ]; then
            warn "post-install hook $hook exited with status $hook_rc"
        fi
    done
# END: kiss-post-install-hooks

    # The remote-access password, stored as ``remote_password`` in
    # $KISS_HOME_DIR/config.json (the Settings page shows it); the daemon
    # checks it on every command a browser from another device sends.
    # kiss.core.remote_password keeps the stored one and draws a random
    # one only when none is stored yet, so an update never changes the
    # password.  It is also shown in the box at the end of this script.
    PREVIOUS_PASSWORD="$(stored_remote_password "$KISS_HOME_DIR" "$APP_DIR")"
    REMOTE_PASSWORD="$(KISS_HOME="$KISS_HOME_DIR" "$APP_DIR/.venv/$VENV_BIN/python" -m kiss.core.remote_password 9>&- | shell_path text)" \
        || { REMOTE_PASSWORD=""; warn "could not set the remote-access password."; }
    if [ -z "$REMOTE_PASSWORD" ]; then
        :
    elif [ "$REMOTE_PASSWORD" = "$PREVIOUS_PASSWORD" ] && [ -n "${_KISS_BRAND_PASS:-}" ]; then
        echo "   Kept the remote-access password of $KISS_HOME_DIR (shown in its Settings)."
    elif [ "$REMOTE_PASSWORD" = "$PREVIOUS_PASSWORD" ]; then
        echo "   Kept the existing remote-access password (shown at the end)."
    elif [ -n "${_KISS_BRAND_PASS:-}" ]; then
        echo "   Set a new remote-access password for $KISS_HOME_DIR (shown in its Settings)."
    else
        echo "   Set a new remote-access password (shown at the end)."
    fi

    # The Chrome extension of the "Drive my Chrome" setting, as files in
    # a folder of the home directory named after $KISS_HOME_DIR
    # (~/kiss_chrome_extension for ~/.kiss), or in
    # $KISS_HOME_DIR/chrome_extension when $KISS_HOME_DIR is not directly
    # in the home directory: chrome_bridge.extension_dir decides, and
    # Settings names the folder for Chrome's "Load unpacked".  The folder
    # of an earlier install, $KISS_HOME_DIR/chrome_extension, becomes a
    # link to it.  The daemon writes the files when it starts,
    # but an update can leave the old daemon running (tasks in flight,
    # KISS_SKIP_LAUNCH), so the installer writes them itself.
    KISS_HOME="$KISS_HOME_DIR" "$APP_DIR/.venv/$VENV_BIN/python" -c \
        'from kiss.agents.sorcar.chrome_bridge import install_extension; install_extension()' 9>&- \
        || warn "could not install the Chrome extension files for $KISS_HOME_DIR (Settings names their folder)."

    # Other brand homes.  A white-label brand (Seamless Loop, say) keeps
    # its own state directory ~/.<brand> with its own app copy in
    # ~/.<brand>/<brand> and a post-install hook that re-brands it, and its
    # kiss-web service runs from there (KISS_HOME in the unit/plist).
    # Installing only into $KISS_HOME_DIR would leave that app stale and
    # the restart below would switch the daemon to this one: so this
    # checkout is installed into every other brand home as well, by a
    # nested non-interactive run of this script -- steps 1-5 into that
    # home's app directory, its MODEL_INFO.json, hooks and password.
    # ``_KISS_BRAND_PASS`` makes the nested run skip this discovery (no
    # recursion), the password box, the VS Code notice and the deleting
    # of the source code; KISS_SKIP_LAUNCH keeps it from touching the
    # daemon or a browser.  It is an install of the kind this one is
    # (``--dev`` or a customer's).  A failed nested pass is a warning;
    # this install still completes.
    #
    # The daemon is then the brand's, not this stock app: the home the
    # existing service runs from when that is one of those homes and its
    # app is there, else -- for an install into the stock ~/.kiss -- the
    # first brand home the nested pass installed into (its hook has
    # branded that app by now).  A brand on the machine is what the user
    # chose to run; the stock app stays installed next to it and comes
    # back once the brand's hook is removed (its own installer's revert)
    # and the service definition no longer names that home.  An install
    # into a brand's or a custom home starts its own daemon unless the
    # service runs from another brand home.
    RESTART_HOME=""
    if [ -z "${_KISS_BRAND_PASS:-}" ]; then
        first_brand_home=""
        while IFS= read -r brand_home; do
            [ -n "$brand_home" ] || continue
            report_step "Installing into brand home $(home_relative "$brand_home")..."
            if KISS_HOME="$brand_home" KISS_SKIP_LAUNCH=1 KISS_UPDATE_LOCK_HELD=1 _KISS_BRAND_PASS=1 \
                    bash "$PROJECT_DIR/install.sh" --non-interactive ${_KISS_MODE:+"$_KISS_MODE"} \
                    ${_KISS_DEFERRED_UPDATE:+"--deferred-update=$_KISS_DEFERRED_UPDATE"} \
                    < /dev/null 9>&-; then
                echo "   Installed into brand home $brand_home"
                [ -n "$first_brand_home" ] || first_brand_home="$brand_home"
            else
                warn "the install into brand home $brand_home failed (status $?); this install carries on."
            fi
            absorb_problems "$brand_home"
        done < <(other_brand_homes)
        service_home="$(service_kiss_home | head -n 1)"
        service_home="${service_home%/}"
        if [ -n "$service_home" ] && [ "$service_home" != "${KISS_HOME_DIR%/}" ] \
            && [ -x "$(app_dir_of "$service_home")/.venv/$VENV_BIN/kiss-web" ]; then
            RESTART_HOME="$service_home"
            RESTART_WHY="The kiss-web service runs from brand home $RESTART_HOME; restarting that app."
        elif [ "${KISS_HOME_DIR%/}" = "$HOME/.kiss" ] && [ -n "$first_brand_home" ]; then
            RESTART_HOME="$first_brand_home"
            RESTART_WHY="Brand home $RESTART_HOME is installed and branded; starting the daemon from that app, not from $APP_DIR."
        fi
    fi

    # The web app's "VS Code extension removed" notice, from the home of
    # the daemon this run (re)starts; a nested brand pass starts none.
    [ -n "${_KISS_BRAND_PASS:-}" ] || flag_vscode_retired "${RESTART_HOME:-$KISS_HOME_DIR}"
    # So are this run's problems: recorded from here on, and the ones so
    # far moved, into that home, before its daemon comes up and reads them.
    [ -z "$RESTART_HOME" ] || move_problems_to "$RESTART_HOME"

    # The daemon is started in the directory this script was run from
    # (see daemon_work_dir).
    if [ -z "${KISS_SKIP_LAUNCH:-}" ]; then
        if [ -n "$RESTART_HOME" ]; then
            echo "   $RESTART_WHY"
            restart_app="$(app_dir_of "$RESTART_HOME")"
            # That home's password is the one the restarted daemon asks for.
            brand_password="$(stored_remote_password "$RESTART_HOME" "$restart_app")"
            [ -z "$brand_password" ] || REMOTE_PASSWORD="$brand_password"
            KISS_HOME="$RESTART_HOME" start_kiss_web_daemon "$restart_app" "$USER_PWD" \
                || warn "kiss-web was not restarted; start it with '$restart_app/.venv/$VENV_BIN/kiss-web'."
            retire_legacy_app_dir "$RESTART_HOME" "$restart_app"
        else
            start_kiss_web_daemon "$APP_DIR" "$USER_PWD" \
                || warn "kiss-web was not restarted; start it with '$APP_DIR/.venv/$VENV_BIN/kiss-web'."
            retire_legacy_app_dir "$KISS_HOME_DIR" "$APP_DIR"
        fi
    else
        echo "   KISS_SKIP_LAUNCH set; not starting the kiss-web daemon."
    fi
    echo ""

    if [ -n "${_KISS_BRAND_PASS:-}" ]; then
        echo "=== Brand home $KISS_HOME_DIR: app install complete ==="
    else
        echo "=== App install complete ==="
        echo "Date: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
        # The app the daemon now runs from: a brand home's when one was
        # restarted above, though this run installed $APP_DIR too.
        echo "App directory: ${restart_app:-$APP_DIR}"
        echo "CLI: $BIN_DIR/sorcar"
        echo ""
        echo "API keys are set in the webapp's settings; the remote-access password is printed below."
    fi
}

print_box() {
    # Print the lines $@ framed in ``*``, as wide as the longest line.
    local line width=0 stars
    for line in "$@"; do
        [ ${#line} -le "$width" ] || width=${#line}
    done
    stars="$(printf '%*s' "$((width + 6))" '' | tr ' ' '*')"
    echo ""
    echo "$stars"
    for line in "$@"; do
        printf '*  %-*s  *\n' "$width" "$line"
    done
    echo "$stars"
}

print_password_box() {
    # The remote-access password ($1) framed in ``*``, on the terminal (fd 3,
    # the stdout saved before the log tee) so it never lands in the log.
    # With the terminal gone (``handle_hup``) there is nowhere to show it
    # but the log, which must not have it: say where to find it instead.
    if [ "$TERMINAL_GONE" = 1 ]; then
        echo ""
        echo "The remote-access password was not shown because the terminal closed;"
        echo "it is in the web app's Settings."
        return 0
    fi
    print_box "Remote access password:  $1" \
        "Type it in the web app on another device; it is also shown in Settings." >&3
}

if [ -z "${_KISS_BRAND_PASS:-}" ]; then
    echo ""
    echo "Log saved to $LOG_FILE"
fi

# BEGIN: kiss-browser-helpers  (tests extract this block verbatim)
machine_is_remote() {
    # An SSH session, or Linux without a display, has no browser to open.
    [ -n "${SSH_CONNECTION:-}${SSH_TTY:-}${SSH_CLIENT:-}" ] && return 0
    [ "$OS" = "Linux" ] && [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && return 0
    return 1
}

open_in_browser() {
    case "$OS" in
        Darwin)
            open "$1" >/dev/null 2>&1 3>&- 9>&-
            ;;
        Linux)
            command -v xdg-open >/dev/null 2>&1 || return 1
            # ``3>&-``: the saved terminal (the password box's fd) must not
            # stay open in a browser that outlives the installer.
            (nohup xdg-open "$1" >/dev/null 2>&1 3>&- 9>&- &)
            ;;
        Windows)
            # What Explorer does with a URL: the default browser opens it.
            rundll32 url.dll,FileProtocolHandler "$1" >/dev/null 2>&1
            ;;
        *)
            return 1
            ;;
    esac
}
# END: kiss-browser-helpers

# ---------------------------------------------------------------------------
# Open the webapp
# ---------------------------------------------------------------------------
# Step [5/5] started the kiss-web daemon (or left a healthy one running).
# Wait for the daemon's URL file, then open the Local URL
# (http://127.0.0.1:PORT, plain HTTP on loopback) as a standalone app
# window: kiss-app (next to kiss-web in the app's venv) registers the
# desktop launcher (an app in ~/Applications on macOS, a menu entry on
# Linux, a Start Menu shortcut on Windows), opens the webapp in a
# Chromium app-mode window and then shows the launcher's folder in the
# file manager, so the user sees where the app is.  Without kiss-app,
# or if it fails, the URL opens in the default browser.  On a remote
# machine (an SSH session, or Linux without a display) there is no
# window to open here, so the cloudflared URL is printed for the user to
# open on their own device.
# ``KISS_SKIP_LAUNCH`` skips this too, and so does the run kiss-web starts
# to make a deferred update (_KISS_DEFERRED_UPDATE).
[ -n "${KISS_SKIP_LAUNCH:-}${_KISS_DEFERRED_UPDATE:-}" ] \
    || report_step "Waiting for the kiss-web daemon to open the webapp..."
# BEGIN: kiss-open-webapp
KISS_WEBAPP_WAIT_SECS="${KISS_WEBAPP_WAIT_SECS:-120}"

find_kiss_web() {
    # kiss-web lives in the app's venv; a development checkout may carry
    # its own.  Any copy will do: the URLs come from remote-url.json.
    local candidate
    for candidate in \
        "$APP_DIR/.venv/$VENV_BIN/kiss-web" \
        "$(command -v kiss-web 2>/dev/null || true)" \
        "$PROJECT_DIR/.venv/$VENV_BIN/kiss-web"; do
        if [ -n "$candidate" ] && [ -x "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

find_kiss_app() {
    # The kiss-app of the daemon serving state directory $1: the one in
    # that home's app venv (a brand's app when a brand daemon was
    # restarted), else the one next to kiss-web $2.
    local candidate
    for candidate in "$(app_dir_of "$1")/.venv/$VENV_BIN/kiss-app" "${2%/*}/kiss-app"; do
        if [ -x "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

url_file_field() {
    # Print the string value of key $2 in the daemon's remote-url.json ($1),
    # a flat object written with one ``"key": "value"`` pair per line.
    sed -n "s/^[[:space:]]*\"$2\":[[:space:]]*\"\([^\"]*\)\".*/\1/p" "$1" | head -n 1
}

open_webapp() {
    # The state directory of the daemon that was (re)started: the brand
    # home when the daemon is a brand's (RESTART_HOME, step [5/5]).  Its
    # URL file names the webapp; its kiss-app, run with that home, owns
    # the window's profile and the desktop launcher.
    local app_home="${RESTART_HOME:-${KISS_HOME:-$HOME/${BRAND_HOME_DIR_NAME:-.kiss}}}"
    local url_file="$app_home/remote-url.json"
    local remote=0 kiss_web="" tunnel="" loopback="" waited=0
    machine_is_remote && remote=1
    echo ""
    echo "Waiting for the kiss-web daemon..."
    while :; do
        [ -n "$kiss_web" ] || kiss_web="$(find_kiss_web || true)"
        # The daemon writes the file once its tunnel is settled: with
        # the tunnel's URL, or without one when it runs no tunnel
        # (nobody signed in, no password, or cloudflared failed).
        if [ -n "$kiss_web" ] && [ -s "$url_file" ]; then
            tunnel="$(url_file_field "$url_file" tunnel)"
            loopback="$(url_file_field "$url_file" loopback)"
            break
        fi
        if [ "$waited" -ge "$KISS_WEBAPP_WAIT_SECS" ]; then
            echo "   The kiss-web daemon did not come up within ${KISS_WEBAPP_WAIT_SECS}s."
            echo "   Once it is running, print the webapp URL with:"
            # kiss-web is usually not on PATH: name the binary if found.
            echo "       '${kiss_web:-kiss-web}' --url"
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
        if [ $((waited % 60)) -eq 0 ]; then
            echo "   ... still waiting (${waited}s)"
        fi
    done

    if [ "$remote" = 1 ] && [ -n "$tunnel" ]; then
        echo ""
        echo "This machine is remote; open the webapp on your own device at:"
        echo "    $tunnel"
        return 0
    fi
    if [ "$remote" = 1 ]; then
        echo ""
        echo "The kiss-web daemon is running, but it has no Internet tunnel yet."
        echo "From a device on this machine's network, open the webapp at:"
        # The ``lan`` array, one quoted URL per line.
        sed -n '/"lan":/,/]/s/^[[:space:]]*"\(https:[^"]*\)".*/    \1/p' "$url_file"
        echo "To reach it from anywhere, sign in there under Settings >"
        echo "\"Access my machine from the Internet\"; then KISS_HOME='$app_home' '$kiss_web' --url prints the public URL."
        return 0
    fi
    if [ -z "$loopback" ]; then
        # Older daemons wrote only the localhost URL.
        loopback="$(url_file_field "$url_file" local)"
        loopback="${loopback/localhost/127.0.0.1}"
    fi
    echo ""
    local kiss_app
    kiss_app="$(find_kiss_app "$app_home" "$kiss_web" || true)"
    if [ -n "$kiss_app" ]; then
        echo "Opening the webapp in its own window at $loopback"
        local launcher=1
        KISS_HOME="$app_home" "$kiss_app" --install-launcher || {
            launcher=0
            warn "The desktop launcher was not installed; start the app with 'KISS_HOME=$app_home $kiss_app'."
        }
        # kiss-app starts the browser detached and returns once it is
        # up; non-zero means no Chromium-family browser, or one that
        # died at once (no display, say).
        if KISS_HOME="$app_home" "$kiss_app" --url "$loopback" --wait 0; then
            # After the window: the launcher's folder in the file
            # manager (Finder on macOS), so the user sees where the
            # app is and can pin it.  Not with KISS_NO_REVEAL: the Mac
            # package sets it, because macOS holds ``open -R`` of the
            # new app bundle against the application the install runs
            # under and asks the user whether "Installer" may modify
            # apps on the Mac.
            [ "$launcher" = 0 ] || [ -n "${KISS_NO_REVEAL:-}" ] \
                || KISS_HOME="$app_home" "$kiss_app" --reveal-launcher \
                || warn "Could not show the desktop launcher's folder."
            return 0
        fi
        warn "The standalone window did not open; using the browser instead."
    fi
    echo "Opening the webapp at $loopback"
    if ! open_in_browser "$loopback"; then
        echo "   Could not open a browser; open the URL above yourself."
    fi
}

if [ -z "${KISS_SKIP_LAUNCH:-}" ] && [ -z "${_KISS_DEFERRED_UPDATE:-}" ]; then
    open_webapp || true
fi
# END: kiss-open-webapp

# The end of the run, as one command: bash has read all of it before the
# first line of it runs, and this script may be among what that deletes.
{
    # A customer's install deletes the source code (see "Development and
    # customer installs"), once nothing more is read from it.  The pass
    # for another brand's home leaves that to the run that started it.
    # While a restart of kiss-web is still to be made from this script,
    # the tree stays, with the file that has the restart delete it.
    if ! dev_install && [ -z "${_KISS_BRAND_PASS:-}" ]; then
        if [ -z "$KISS_WEB_RESTART_DEFERRED" ]; then
            remove_source_code
        elif : > "$PROJECT_DIR/$REMOVE_AFTER_RESTART_MARK"; then
            echo "The source code in $PROJECT_DIR stays until kiss-web is restarted; that restart deletes it."
        else
            warn "the source code in $PROJECT_DIR is not deleted when kiss-web is restarted. Delete it yourself then."
        fi
    fi

    # Last of all, so it is the first thing the user sees looking back.  A
    # nested brand-home pass prints neither: the outer run shows its own
    # password box (the restarted daemon's) and the notice once.  Nor does
    # the run kiss-web starts to make a deferred update.
    if [ -z "${_KISS_BRAND_PASS:-}" ] && [ -z "${_KISS_DEFERRED_UPDATE:-}" ]; then
        [ -z "${REMOTE_PASSWORD:-}" ] || print_password_box "$REMOTE_PASSWORD"
        ! vscode_user_detected || print_vscode_notice
    fi
}
