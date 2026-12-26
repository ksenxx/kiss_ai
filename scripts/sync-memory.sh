#!/bin/bash
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
#
# Sync the agent's persistent memory (~/.kiss/memories, or the ``memory_dir``
# set in ~/.kiss/config.json) between this machine and a remote host in *both*
# directions, so the agent on either machine remembers what the agent on the
# other learned.
#
# Usage:  scripts/sync-memory.sh user@ip-address
#
# Called by ./rsorcar on every deploy (step 4c); also useful on its own to
# bring two memories together without redeploying.
#
# The memory is a flat directory of Markdown pages (kiss.core.memoryfield), each
# with a frontmatter ``updated`` timestamp, plus a ``*.sqlite3`` vector index
# that is a cache keyed by page content; its domain memories (the memory of a
# repository, for example) are such directories nested one level down and
# travel with it.  A deleted page leaves a tombstone (``.tombstones/<name>``,
# holding the time of the deletion), which travels too.  Two passes, in this
# order:
#
#   1. remote -> here.  The remote's pages and tombstones travel as a tar
#      stream over the ssh connection itself (a fresh cloud image has no
#      rsync) into a scratch directory here, and
#      src/kiss/scripts/merge_memory_pages.py folds them into this machine's
#      memory: a page this machine lacks is added, a page both have keeps
#      whichever copy was updated last, a page the remote deleted after it
#      was last written is deleted here as well.
#   2. here -> remote.  The mirror image: this machine's pages -- by now the
#      union of both -- go to a scratch directory under the remote's ~/.kiss,
#      and the same script, copied into it first, folds them into the remote's
#      memory with the remote's system python3 (the project's environment is
#      not built yet when ./rsorcar runs this).
#
# What this never does:
#
#   * delete a page nobody deleted -- a page that exists on one machine ends
#     up on both, unless the other machine deleted it after its last change;
#   * copy the index: it is rebuilt incrementally by the next agent that opens
#     the memory, from the pages themselves;
#   * write a page in place: every page lands by an atomic rename, so an agent
#     reading the memory meanwhile sees a whole page, old or new;
#   * pick between two copies of a page that were changed at the same moment
#     with different content: that is a conflict, each machine keeps its own
#     copy, and the page is named so a person can decide.  "The same moment"
#     is the same second when the two machines' clocks agree; when they do
#     not, the opening probe measures the difference and any two changes
#     closer together than that are a conflict too, so a clock running ahead
#     cannot make an older edit overwrite a newer one.  A page edited by hand
#     -- which moves the file's modification time but not its ``updated``
#     stamp -- is the newer copy by that modification time.
#
# A pass that could not finish leaves both memories as they were, says so, and
# makes the script exit non-zero.  Needs python3 and tar here and on the remote.
set -euo pipefail

info() { printf '\033[0;32m[INFO]\033[0m  %s\n' "$*"; }
step() { printf '\033[0;34m[STEP]\033[0m  %s\n' "$*"; }
warn() { printf '\033[1;33m[WARN]\033[0m  %s\n' "$*"; }
die()  { printf '\033[0;31m[ERR]\033[0m  %s\n' "$*" >&2; exit 1; }

# Quote a value for the remote shell: a path may hold a space or an
# apostrophe, which would otherwise break -- or extend -- the command line.
# Everything is wrapped in single quotes, and a single quote inside ends the
# quoting, escapes itself and starts it again.
shquote() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

TARGET="${1:-}"
[[ -n "$TARGET" ]] || die "Usage: $0 user@ip-address"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MERGE="$(dirname "$SCRIPT_DIR")/src/kiss/scripts/merge_memory_pages.py"
[[ -f "$MERGE" ]] || die "$MERGE is missing — nothing can be merged."

KISS_DIR="${KISS_HOME:-$HOME/.kiss}"

# Every ssh call, the cleanup's included, gives up on a host that stops
# answering (about 100 s) instead of waiting for it forever, as
# src/kiss/scripts/sync_db.py's SSH_DEADLINES do, and never asks for a
# password or a host key: a sync runs unattended (rsorcar has checked the
# login by then), and a question nobody answers would hold it forever.
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30
     -o ServerAliveCountMax=3)

# What one machine says about itself, one item per line: the reading of its
# clock (seconds since the epoch), its kiss directory (where pass 2 makes its
# scratch directory), and its memory -- the ``memory_dir`` of its config.json
# when set, else ``memories`` in the kiss directory
# (kiss.agents.sorcar.sorcar_agent decides the same way).  Every path is
# canonical (symlinks and ``.`` components resolved).  A relative memory_dir
# is printed as it is.  A path holding a line break would read as another
# path, one line short: it is refused (status 1).  Run here with this
# machine's kiss directory, and on the remote with its own.
MEMORY_DIRS_PY='import json, os, sys, time
kiss_dir = os.path.realpath(sys.argv[1])
memory_dir = ""
try:
    with open(os.path.join(kiss_dir, "config.json")) as f:
        memory_dir = str(json.load(f).get("memory_dir", "") or "").strip()
except Exception:
    pass
memory_dir = os.path.expanduser(memory_dir) if memory_dir else os.path.join(kiss_dir, "memories")
if os.path.isabs(memory_dir):
    memory_dir = os.path.realpath(memory_dir)
for path in (kiss_dir, memory_dir):
    if "\n" in path or "\r" in path:
        sys.exit(f"The path {path!r} holds a line break; set memory_dir to one without.")
print(time.time())
print(kiss_dir)
print(memory_dir)'

# How far apart the two clocks are, in whole seconds, from the remote's
# reading and the local time before and after the probe that fetched it.
# The reading was taken somewhere within the round trip, so the offset is
# known to within half of it; the merge gets the largest value it may have,
# rounded up, so that two changes it orders are always farther apart than
# the clocks are.  Clocks that agree within that uncertainty plus the one
# second the stamps resolve count as one clock (0): the ordinary case of two
# machines on network time, where every stamp is comparable as it is.  The
# merge treats two changes closer together than this as the same moment (a
# conflict), never as an order, because the stamps may have come from
# either clock.
CLOCK_SKEW_PY='import math, sys, time
before, remote = float(sys.argv[1]), float(sys.argv[2])
after = time.time()
offset, uncertainty = abs(remote - (before + after) / 2), (after - before) / 2
print(0 if offset <= uncertainty + 1 else math.ceil(offset + uncertainty))'

LOCAL_MEM="$(python3 -c "$MEMORY_DIRS_PY" "$KISS_DIR" | sed -n 3p)" \
    || die "Could not tell where this machine keeps its memory."
# A relative memory_dir is relative to the working directory of whichever
# process opens the memory, which nothing here can know.
[[ "$LOCAL_MEM" == /* ]] \
    || die "This machine keeps its memory in '$LOCAL_MEM', which is not an absolute path; set memory_dir in $KISS_DIR/config.json to one."
PROBE_STARTED="$(python3 -c 'import time; print(time.time())')"
REMOTE_ANSWER="$("${SSH[@]}" "$TARGET" "python3 -c $(shquote "$MEMORY_DIRS_PY") \"\$HOME/.kiss\"")" \
    || die "Could not ask $TARGET where it keeps its memory."
REMOTE_CLOCK="${REMOTE_ANSWER%%$'\n'*}"
REMOTE_REST="${REMOTE_ANSWER#*$'\n'}"
REMOTE_KISS_DIR="${REMOTE_REST%%$'\n'*}"
REMOTE_MEM="${REMOTE_REST#*$'\n'}"
[[ "$REMOTE_ANSWER" == *$'\n'*$'\n'* && "$REMOTE_MEM" != *$'\n'* \
   && "$REMOTE_CLOCK" =~ ^[0-9]+(\.[0-9]+)?$ && "$REMOTE_KISS_DIR" == /* ]] \
    || die "Could not tell where $TARGET keeps its memory (answer: '$REMOTE_ANSWER')."
[[ "$REMOTE_MEM" == /* ]] \
    || die "$TARGET keeps its memory in '$REMOTE_MEM', which is not an absolute path; set memory_dir in its ~/.kiss/config.json to one."
TOLERANCE="$(python3 -c "$CLOCK_SKEW_PY" "$PROBE_STARTED" "$REMOTE_CLOCK")"
if (( TOLERANCE > 0 )); then
    warn "The clock on $TARGET is about ${TOLERANCE}s off this machine's; two changes to a page closer together than that cannot be ordered and count as a conflict."
fi

TMP_DIR="$(mktemp -d)"
# The scratch directory the remote made for pass 2 of this run, once it has:
# a transfer cut short must not leave it behind.  It is this run's own
# (``mktemp -d``), so that two syncs sending to one machine at the same time
# each unpack, merge and remove their own pages, never the other's, and each
# run their own copy of the merge script.
REMOTE_STAGING=""
# Set by a pass that did not do what it set out to do.  Such a run has not
# synced the two machines, and must not report that it has.
INCOMPLETE=0
# Pages that were changed (or deleted) at the same moment on both machines
# with different outcomes, for the closing message: each pass names and
# counts those the other did not (a page in conflict in pass 1 is again in
# pass 2, unless it was changed in between).
CONFLICTS=0
CONFLICT_NAMES=$'\n'
if (( TOLERANCE > 0 )); then
    SAME_MOMENT="within ${TOLERANCE}s of each other (the clocks differ by that much)"
else
    SAME_MOMENT="in the same second"
fi

incomplete() {
    warn "$@"
    INCOMPLETE=1
}

cleanup() {
    if [[ -n "$REMOTE_STAGING" ]]; then
        "${SSH[@]}" "$TARGET" "rm -rf $(shquote "$REMOTE_STAGING")" >/dev/null 2>&1 \
            || warn "Could not remove $TARGET:$REMOTE_STAGING — delete it by hand."
    fi
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

# Print the merge script's report: its first line is the count summary, every
# further line the name of a page each machine keeps its own copy of.  What
# does not start with that summary is no report (status 1), whatever the
# script's exit status was: an empty script merges nothing and fails nothing.
# $1: the report, $2: which memory received the pages.
report_merge() {
    local summary="${1%%$'\n'*}" conflicts="" name
    local counts='^added [0-9]+ updated [0-9]+ kept [0-9]+ conflicts [0-9]+ removed [0-9]+$'
    [[ "$summary" =~ $counts ]] || return 1
    [[ "$1" == *$'\n'* ]] && conflicts="${1#*$'\n'}"
    info "$2: $summary."
    while IFS= read -r name; do
        [[ -n "$name" && "$CONFLICT_NAMES" != *$'\n'"$name"$'\n'* ]] || continue
        CONFLICT_NAMES+="$name"$'\n'
        CONFLICTS=$((CONFLICTS + 1))
        printf '         both machines changed (or one deleted) %s %s; each keeps its own copy.\n' \
            "$name" "$SAME_MOMENT"
    done <<< "$conflicts"
    return 0
}

# ---------------------------------------------------------------------------
# Pass 1: remote -> here
# ---------------------------------------------------------------------------
pull_from_remote() {
    local rc=0 report
    "${SSH[@]}" "$TARGET" "test -d $(shquote "$REMOTE_MEM")" || rc=$?
    case $rc in
        0) ;;
        1) info "No memory on $TARGET yet ($REMOTE_MEM) — nothing to bring back."; return 0 ;;
        *) incomplete "Could not look for $TARGET's memory (ssh exited $rc) — nothing brought back."
           return 0 ;;
    esac
    step "Bringing $TARGET's memory pages here ..."
    mkdir -p "$TMP_DIR/incoming"
    if ! "${SSH[@]}" "$TARGET" "tar -cf - --exclude='*.sqlite3*' -C $(shquote "$REMOTE_MEM") ." \
            | tar -xf - -C "$TMP_DIR/incoming"; then
        incomplete "Could not fetch the memory pages from $TARGET — nothing brought back."
        return 0
    fi
    if ! report="$(python3 "$MERGE" --tolerance "$TOLERANCE" "$TMP_DIR/incoming" "$LOCAL_MEM")" \
            || ! report_merge "$report" "This machine's memory"; then
        incomplete "Could not merge $TARGET's pages into $LOCAL_MEM —" \
                   "no page here was lost; the next sync finishes the job."
    fi
}

# ---------------------------------------------------------------------------
# Pass 2: here -> remote
# ---------------------------------------------------------------------------
push_to_remote() {
    local report made pages script
    if [[ ! -d "$LOCAL_MEM" ]]; then
        info "No memory on this machine ($LOCAL_MEM) — nothing to send to $TARGET."
        return 0
    fi
    step "Sending this machine's memory pages to $TARGET ..."
    made="$("${SSH[@]}" "$TARGET" "mkdir -p \"\$HOME/.kiss\" && chmod 700 \"\$HOME/.kiss\" \
        && mktemp -d $(shquote "$REMOTE_KISS_DIR/memories.incoming.XXXXXX")")" || made=""
    # Only what the remote says it made for this run is ever removed there.
    if [[ "$made" == "$REMOTE_KISS_DIR"/memories.incoming.?????? ]]; then
        REMOTE_STAGING="$made"
    fi
    # The merge script goes into that directory, beside the one the pages are
    # unpacked into, over the ssh connection like everything else.  At one
    # place for every run (~/.kiss), a second sync's copy emptied it just as
    # the first sync ran it.
    script="$REMOTE_STAGING/$(basename "$MERGE")"
    pages="$REMOTE_STAGING/pages"
    if [[ -z "$REMOTE_STAGING" ]] \
            || ! "${SSH[@]}" "$TARGET" "mkdir $(shquote "$pages") && cat > $(shquote "$script")" < "$MERGE"; then
        incomplete "Could not copy $(basename "$MERGE") to $TARGET — nothing sent."
        return 0
    fi
    # COPYFILE_DISABLE keeps macOS's tar from adding a ._page of extended
    # attributes for every page, --no-xattrs from putting the attributes into
    # headers GNU tar warns about on the remote.  The merge runs only once both
    # ends of the transfer succeeded: a tar here that could not read a page
    # still ends its archive well, and the remote must not merge that part.
    if ! COPYFILE_DISABLE=1 tar -cf - --no-xattrs --exclude='*.sqlite3*' -C "$LOCAL_MEM" . \
            | "${SSH[@]}" "$TARGET" "tar -xf - -C $(shquote "$pages")"; then
        incomplete "Could not send this machine's pages to $TARGET — nothing merged there."
        return 0
    fi
    if ! report="$("${SSH[@]}" "$TARGET" \
            "python3 $(shquote "$script") --tolerance $TOLERANCE $(shquote "$pages") $(shquote "$REMOTE_MEM")")" \
            || ! report_merge "$report" "$TARGET's memory"; then
        incomplete "Could not merge this machine's pages into $TARGET:$REMOTE_MEM —" \
                   "no page there was lost; the next sync finishes the job."
    fi
}

pull_from_remote
push_to_remote

if (( INCOMPLETE )); then
    die "The memories here and on $TARGET are not in sync yet (see the warnings above)."
fi
if (( CONFLICTS )); then
    warn "Both passes ran; $CONFLICTS page(s) conflicted (named above) and were left as they are."
else
    # No claim that the machines now match: a page written on either one
    # during the run is merged by the next sync.
    info "Merged the memories here and on $TARGET both ways."
fi
