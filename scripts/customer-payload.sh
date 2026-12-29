#!/bin/bash
# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# Make what /kssync sends a customer's machine that keeps no source code.
#
#   scripts/customer-payload.sh FOLDER
#
# Writes FOLDER/payload.tar.gz, the files install.sh installs as they are
# in this checkout, the private package among them (the enterprise apps,
# and the sign-in with Google or Okta), and prints the commit it holds.
# FOLDER exists and is empty.
#
# /kssync (kiss.agents.seas.kssync.reinstall) runs this script of the
# checkout it has just synced, and pipes the archive into the machine's
# ssh login.  What a customer is sent is said here, by the commit that
# is sent, and nowhere in /kssync itself: the daemon that runs /kssync
# loaded its code before the sync brought that commit, so a rule kept
# there is the one of the commit before.  On 2026-12-27 such a daemon,
# whose rule left the private package out, sent two customers the commit
# that puts the package in their installs, without the package.
set -euo pipefail

die() {
    echo "customer-payload.sh: $*" >&2
    exit 1
}

[ $# -eq 1 ] || die "usage: scripts/customer-payload.sh FOLDER"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# stage_payload: shared with the installers of the three systems.
# shellcheck source=scripts/installer-payload.sh
. "$PROJECT_DIR/scripts/installer-payload.sh"
# After the file is sourced, which starts every payload without the
# private package: an installer is a public download.
PRIVATE_PACKAGE=1

cd "$1"
stage_payload "$PWD/payload"
# COPYFILE_DISABLE: no "._name" files for extended attributes.
(cd payload && COPYFILE_DISABLE=1 tar -cf - --format ustar .) | gzip > payload.tar.gz
cat payload/src/kiss/core/_commit.txt
