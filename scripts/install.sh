#!/bin/bash
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# Leave the kiss-web daemon's systemd control group before anything
# else, so that the ``systemctl --user stop kiss-web.service`` the root
# install.sh runs at its end does not kill this bootstrap: the daemon's
# own Terminal tab, Update button and task shells all run in that group.
# The block is the root install.sh's, byte for byte (a test checks); the
# full explanation is there.  It sits before ``set -e``: when the script
# is piped in, the re-exec'd bash resumes right after the block.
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
set -e

# On a Mac with neither Xcode nor the Command Line Tools, /usr/bin/git is
# a stub that opens the "install the command line developer tools" dialog
# when it is run.  With DEVELOPER_DIR pointed at the (missing) directory
# those tools install into, it fails at once instead and no dialog opens.
# The block is the root install.sh's, byte for byte (a test checks); the
# full explanation is there.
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

# Capture the user's shell PWD *before* any ``cd``: ./install.sh at the end
# runs from it, so the kiss-web daemon it starts serves this directory.
USER_PWD="$PWD"

# Returns 0 only if git is actually runnable. On macOS, /usr/bin/git is a stub
# that exits non-zero with an xcrun or xcode-select message when the Command
# Line Tools are not installed, so `command -v git` is not sufficient.  (The
# block above keeps that run from opening the install dialog.)
have_working_git() {
  command -v git &> /dev/null || return 1
  local out
  out=$(git --version 2>&1) || return 1
  case "$out" in
    *"no developer tools were found"*|*"xcode-select"*|*"command line tools"*|*"CommandLineTools"*)
      return 1
      ;;
  esac
  return 0
}

install_git() {
  if have_working_git; then
    return 0
  fi
  echo "git not found (or not runnable) in PATH; attempting to install git..."
  case "$(uname -s)" in
    Darwin)
      # Only with a Homebrew that is already there.  ``xcode-select
      # --install`` and Homebrew's own installer both bring up the
      # installer of Apple's developer tools, which nobody asked for:
      # without git the download below fetches a zip of the repository.
      if command -v brew &> /dev/null; then
        brew install git
      else
        echo "Continuing without git: KISS Sorcar is downloaded as a zip archive instead."
      fi
      ;;
    Linux)
      if command -v apt-get &> /dev/null; then
        sudo apt-get update && sudo apt-get install -y git
      elif command -v dnf &> /dev/null; then
        sudo dnf install -y git
      elif command -v yum &> /dev/null; then
        sudo yum install -y git
      elif command -v pacman &> /dev/null; then
        sudo pacman -Sy --noconfirm git
      elif command -v zypper &> /dev/null; then
        sudo zypper install -y git
      elif command -v apk &> /dev/null; then
        sudo apk add git
      else
        echo "No supported package manager found; cannot install git automatically."
      fi
      ;;
    *)
      echo "Unsupported OS for automatic git install."
      ;;
  esac
  have_working_git
}

# A transfer that stalls fails instead of holding the update lock (below)
# forever: under 1 KiB/s for a minute ends a git transfer or a download.
# The handover to ./install.sh drops the git limits again.
export GIT_HTTP_LOW_SPEED_LIMIT=1024 GIT_HTTP_LOW_SPEED_TIME=60

# Download the repository as main.zip into the current directory: with
# curl, or with wget on a machine that has no curl (Ubuntu's desktop ships
# wget alone).  An HTTP error fails the download.
download_archive() {
  local url=https://github.com/ksenxx/kiss_ai/archive/refs/heads/main.zip
  if command -v curl &> /dev/null; then
    curl -L -o main.zip -f --connect-timeout 30 --speed-limit 1024 --speed-time 60 --retry 2 "$url"
  else
    wget -q -O main.zip --tries=3 --timeout=60 "$url" &
    end_slow_download "$!" main.zip
  fi
}

# Wait for the download of pid $1 into the file $2, and end it when the
# file grows by less than 1 KiB/s over KISS_DOWNLOAD_STALL_SECONDS (default
# 60) seconds, as curl's --speed-limit above does: wget's --timeout only
# ends a read that gets no byte at all, so a trickle never ends.
end_slow_download() {
  local window="${KISS_DOWNLOAD_STALL_SECONDS:-60}" waited=0 last=0 size
  while kill -0 "$1" 2>/dev/null; do
    sleep 1
    waited=$((waited + 1))
    [ "$waited" -ge "$window" ] || continue
    size=$(wc -c 2>/dev/null < "$2" || echo 0)
    if [ $((size - last)) -lt $((window * 1024)) ]; then
      echo "The download is slower than 1 KiB/s; giving up." >&2
      kill "$1" 2>/dev/null
    fi
    waited=0 last=$size
  done
  wait "$1"
}

# Drop the stash entry of the commit $1.  Another worktree of the clone may
# stash between finding the entry and dropping it, which moves the entry
# along: an entry dropped in its place is stored back.
drop_stash() {
  local entry dropped
  entry="$(git stash list --format='%gd %H' | sed -n "s| $1\$||p" | head -n 1)"
  [ -n "$entry" ] || return 0
  dropped="$(git stash drop "$entry" | sed -n 's|.* (\([0-9a-f]*\))$|\1|p')"
  if [ -n "$dropped" ] && [ "$dropped" != "$1" ]; then
    git stash store -m "$(git log -1 --format=%s "$dropped")" "$dropped" \
      || echo "WARNING: stash $dropped was dropped; 'git stash store $dropped' restores it." >&2
    drop_stash "$1"
  fi
}

# True when the checkout in the current directory has a change git status
# lists, or when its status cannot be read (it may then have any).
has_local_edits() {
  local status
  status="$(git status --porcelain)" || return 0
  [ -n "$status" ]
}

# Put a fresh copy of the repository at ~/.kiss/kiss_ai: cloned (or
# downloaded and unpacked) into a directory of this run's own beside it, and
# moved into place only once it is complete.  A transfer that fails, or a
# run that is interrupted, leaves the old tree as it was; the next run
# removes what such a run left, the directories that carry the mark file
# .kiss-install-staging (no other run is in there: this one holds the
# update lock).  A Git checkout that is replaced may hold local edits,
# commits or stashes, so it is kept as ~/.kiss/kiss_ai.replaced-<time>.
replace_checkout() {
  local kept left
  for left in "$HOME"/.kiss/kiss_ai.new.*; do
    [ ! -f "$left/.kiss-install-staging" ] || rm -rf "$left"
  done
  _kiss_staging="$HOME/.kiss/kiss_ai.new.$$"
  mkdir "$_kiss_staging"
  : > "$_kiss_staging/.kiss-install-staging"
  trap 'rm -rf "$_kiss_staging"' EXIT
  if have_working_git; then
    git clone https://github.com/ksenxx/kiss_ai.git "$_kiss_staging/kiss_ai"
  else
    (cd "$_kiss_staging" && download_archive && unzip -q main.zip && mv kiss_ai-main kiss_ai)
  fi
  if [ ! -f "$_kiss_staging/kiss_ai/install.sh" ]; then
    echo "The new copy of KISS Sorcar has no install.sh; ~/.kiss/kiss_ai is left as it was." >&2
    exit 1
  fi
  if [ -e "$HOME/.kiss/kiss_ai/.git" ]; then
    kept="$HOME/.kiss/kiss_ai.replaced-$(date -u +%Y%m%dT%H%M%SZ)"
    while [ -e "$kept" ]; do kept="$kept+"; done
    mv "$HOME/.kiss/kiss_ai" "$kept"
    echo "The checkout it replaces is kept in $kept."
  else
    rm -rf "$HOME/.kiss/kiss_ai"
  fi
  mv "$_kiss_staging/kiss_ai" "$HOME/.kiss/kiss_ai"
  rm -rf "$_kiss_staging"
  trap - EXIT
}

# ---------------------------------------------------------------------------
# Cross-process update lock.
#
# Two installers on one ~/.kiss/kiss_ai tree -- the daemon's Update button
# and a terminal run of this script, say -- race each other's git reset,
# uv sync and daemon restart.  The lock is a kernel advisory lock
# (flock(2)) on $HOME/.kiss/.update.lock: the tree it protects
# (~/.kiss/kiss_ai) follows $HOME, so the lock does too, deliberately NOT
# $KISS_HOME.
#
# Bash keeps the lock file open on fd 9 for its whole lifetime, including
# the ./install.sh it hands over to at the end; perl (a hard dependency of
# ./install.sh, shipped by macOS and Linux -- flock(1) is not on macOS)
# takes the lock on that very open file description, so it persists after
# perl exits and the kernel releases it when this process dies, however it
# dies.  There is no stale state to recover, hence nothing to break.  The
# pid in the file is informational (for the refusal message).
#
# fd 9 must not leak into long-lived children (the daemon ./install.sh
# restarts): every launch line closes it with ``9>&-``, and the
# handover to ./install.sh below does too -- KISS_UPDATE_LOCK_HELD=1 tells
# that nested run an ancestor already holds the lock, so it neither locks
# again nor is refused.
# ---------------------------------------------------------------------------
KISS_UPDATE_LOCK_FILE="$HOME/.kiss/.update.lock"

acquire_update_lock() {
  local holder attempt
  mkdir -p "$HOME/.kiss"
  exec 9>>"$KISS_UPDATE_LOCK_FILE"
  if ! perl -e 'use Fcntl qw(:flock); open(my $f, ">&=", 9) or exit 2; exit(flock($f, LOCK_EX | LOCK_NB) ? 0 : 1)'; then
    # The winner writes its pid right after locking; give it a moment.
    # Until then the file still names the previous run's (dead) holder:
    # the kernel released that lock on exit but nothing clears the pid.
    for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
      holder=$(cat "$KISS_UPDATE_LOCK_FILE" 2>/dev/null || true)
      [ -n "$holder" ] && kill -0 "$holder" 2>/dev/null && break
      sleep 0.05
    done
    echo "another KISS update is already running (pid ${holder:-unknown}); exiting." >&2
    exit 1
  fi
  echo "$$" > "$KISS_UPDATE_LOCK_FILE"
  # A stray INT/TERM/HUP must not drop the lock while ./install.sh is
  # still running underneath: bash runs the trap (and exits) only once
  # its foreground child has returned.  HUP matters most: closing the
  # terminal this runs in delivers SIGHUP to this bash while the
  # detached installer (the root install.sh's new-session re-exec, whose
  # perl parent waits for it) keeps running — without the trap the lock
  # died with this process and a second updater could start mid-install.
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  export KISS_UPDATE_LOCK_HELD=1
}

if [ -z "${KISS_UPDATE_LOCK_HELD:-}" ]; then
  acquire_update_lock
fi

install_git || true

mkdir -p ~/.kiss
cd ~/.kiss
# ``-e``: in a linked worktree of another clone .git is a file.
if [ -e ~/.kiss/kiss_ai/.git ]; then
  cd ~/.kiss/kiss_ai
  # Try a fast-forward pull; if the branch diverged (e.g. upstream was
  # force-pushed), stash any local edits and reset to upstream.  The
  # stash is popped back at the very end of this script, AFTER the
  # ./install.sh handover — ./install.sh knows nothing about this stash,
  # so restoring it is this script's job or the edits silently vanish
  # into ``git stash list``, and popping only after the install keeps the
  # build running on a pristine tree.
  if ! git pull --ff-only; then
    echo "git pull --ff-only failed; attempting to reset to upstream..."
    # Clones made while releases still shipped the VS Code extension
    # track src/kiss/agents/vscode/kiss-sorcar.vsix, and old installers left
    # it rebuilt (stale bytes), skip-worktree pinned, or with unmerged
    # stages.  Any of those bricks the recovery: the pin hides the dirt
    # from ``git status`` (nothing is stashed) and then fails ``git
    # reset --hard`` with "Entry ... not uptodate"; a stale copy in the
    # stash conflicts on pop.  Clear the pin and restore HEAD's bytes
    # first; once HEAD is at a release without the vsix, drop whatever
    # index entry (stale or unmerged) still names it instead -- the
    # ignored file on disk is then harmless.  All no-ops on a clean clone.
    git update-index --no-skip-worktree -- src/kiss/agents/vscode/kiss-sorcar.vsix 2>/dev/null || true
    git checkout HEAD -- src/kiss/agents/vscode/kiss-sorcar.vsix 2>/dev/null \
      || git rm -q -f --cached --ignore-unmatch -- src/kiss/agents/vscode/kiss-sorcar.vsix 2>/dev/null || true
    # A tree whose status cannot be read counts as one with local edits,
    # and the reset runs only once none is left outside the stash.
    # _kiss_stashed holds the stash this run made (its commit, found by a
    # message no other stash has), so that exactly that one is restored at
    # the end: another worktree of the clone shares the stash list.
    _kiss_stashed=
    _kiss_stash_failed=
    if has_local_edits; then
      _kiss_stash_message="scripts/install.sh auto-stash $$ $(date -u +%Y%m%dT%H%M%SZ)"
      if git stash push --include-untracked -m "$_kiss_stash_message"; then
        _kiss_stashed="$(git stash list --format='%H %gs' \
          | sed -n "s|^\([0-9a-f]*\) On [^:]*: $_kiss_stash_message\$|\1|p" | head -n 1)"
      fi
      if has_local_edits; then
        _kiss_stash_failed=1
      fi
    fi
    # The reset is destructive, so it runs only when it is provably safe
    # and meaningful: local edits secured (or none), a FRESH fetch
    # succeeded (an offline reset would rewind to a stale cached
    # upstream, discarding local commits for nothing), and an upstream
    # actually exists.
    # ``--force`` on the fetch is what keeps this bootstrap backward
    # compatible with pre-rewrite installs (v2026.9.0 and earlier):
    # each release rewrites the public history and re-points every
    # existing tag (purge_public_history in scripts/release.sh), so on
    # such a clone a plain ``--tags`` fetch dies with "would clobber
    # existing tag", the reset below would be skipped, and the handover
    # would re-run the OLD checkout's install.sh — the update would
    # silently never happen.  This tree is a managed install mirror of
    # the public repo, so re-pointing its local tags is always correct.
    if [ -n "$_kiss_stash_failed" ]; then
      echo "WARNING: could not stash local changes; skipping the reset to keep them safe."
    elif ! git fetch --tags --prune --force origin; then
      echo "WARNING: git fetch failed (offline?); continuing with the current checkout."
    elif git rev-parse --abbrev-ref '@{upstream}' &>/dev/null; then
      # ``--keep``: a local edit made since the stash (during the fetch, say)
      # to a file the reset changes fails it rather than being thrown away.
      git reset --keep '@{upstream}' \
        || echo "WARNING: reset to upstream failed; continuing with current checkout."
    else
      echo "WARNING: no upstream tracking branch; continuing with current checkout."
    fi
  fi
else
  # No checkout yet, or a copy unpacked from the zip archive: a fresh copy.
  replace_checkout
fi
cd ~/.kiss/kiss_ai
# The checkout can exist while its root install.sh is missing or not a
# regular file (deleted locally, or a stray directory took its name): a
# clean ``git pull --ff-only`` above is a no-op that restores neither, and
# the handover below would then run a script that is not there.  Restore it
# from HEAD when git can, otherwise reclone the tree from scratch.
if [ ! -f install.sh ]; then
  if [ -e .git ] && have_working_git; then
    echo "install.sh missing from the checkout; restoring it from git HEAD..."
    rm -rf install.sh
    git checkout HEAD -- install.sh 2>/dev/null || true
  fi
  if [ ! -f install.sh ]; then
    echo "install.sh still missing; recloning ~/.kiss/kiss_ai..."
    cd ~/.kiss
    replace_checkout
    cd ~/.kiss/kiss_ai
    # The stash, if any, stays with the replaced checkout.
    _kiss_stashed=
  fi
fi
_kiss_install_rc=0
# Hand over from the directory the user ran the one-liner in (not the
# checkout): ./install.sh starts the kiss-web daemon serving its cwd.
# ``exec 9>&-`` on its own, not ``exec bash ... 9>&-``: bash 3.2 (macOS)
# leaks its undo copy of fd 9 into the exec'd program, which then holds
# the lock -- and so would every daemon it leaves behind.
# The arguments of this script are ./install.sh's: ``| bash -s -- --dev``
# makes a developer's install, which keeps this clone; without ``--dev``
# the install is a customer's, and ./install.sh deletes the clone when
# the app is installed.
_kiss_install_sh="$PWD/install.sh"
(cd "$USER_PWD" 2>/dev/null || cd "$HOME"; exec 9>&-
  unset GIT_HTTP_LOW_SPEED_LIMIT GIT_HTTP_LOW_SPEED_TIME
  exec bash "$_kiss_install_sh" "$@") || _kiss_install_rc=$?
# Restore the local edits stashed by the diverged-pull recovery above, now
# that the install ran on a pristine tree: that stash commit is applied, and
# its entry dropped.  A conflicted apply keeps the entry, so nothing is ever
# lost — the user resolves at leisure.
if [ -n "${_kiss_stashed:-}" ]; then
  if git stash apply "$_kiss_stashed"; then
    drop_stash "$_kiss_stashed"
  else
    echo "WARNING: could not restore stashed local edits; they remain in 'git stash list'." >&2
  fi
fi
exit "$_kiss_install_rc"
