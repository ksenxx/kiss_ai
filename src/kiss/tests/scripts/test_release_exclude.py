# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end check of release.sh's public history: excluded paths stay out.

Runs ``scripts/test_release_exclude.sh``, which builds a throwaway git
repository with a real bare "public" remote, sources the functions of
``scripts/release.sh``, and verifies that public main consists of one
"Release X" commit per release and nothing else (no development commits),
that every path in ``scripts/exclude.json`` stays out of every public commit,
that ``release_needed`` publishes exactly when the public tip is not that
release chain holding origin's current tree, and that a public repo of
another shape is converted by one leased atomic push that re-points its tags.
The public tree must work without what was excluded: its ``pyproject.toml``
lists no console script of an excluded module, and a file of it that imports
an excluded module stops the release.
"""

from kiss.tests.conftest import posix_only
from kiss.tests.scripts.shell_suite import run_suite

pytestmark = posix_only("runs the bash release exclude suite from scripts/")


def test_public_history_excludes_paths() -> None:
    """The exclude suite must pass end to end."""
    out = run_suite("test_release_exclude.sh")
    assert "in-sync detection: filtered tree matches the public tree" in out
