# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end check that release.sh purges excluded paths from public history.

Runs ``scripts/test_release_purge.sh``, which builds throwaway git repositories
with real bare "public" remotes, publishes unfiltered history into them, runs
``purge_public_history`` from ``scripts/release.sh``, and inspects the result.
"""

from kiss.tests.conftest import posix_only
from kiss.tests.scripts.shell_suite import run_suite

pytestmark = posix_only("runs the bash purge suite from scripts/release.sh")


def test_release_purges_excluded_paths_from_public_history() -> None:
    """The purge suite must pass: no excluded path may survive in public history."""
    run_suite("test_release_purge.sh", timeout=900)
