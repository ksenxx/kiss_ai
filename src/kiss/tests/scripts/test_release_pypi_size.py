# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end check that the PyPI upload of release.sh stays under 100 MiB.

Runs ``scripts/test_release_pypi_size.sh``, which builds the real sdist and
wheel of HEAD minus ``scripts/exclude.json`` (as the release does) and checks
their size and contents (only the wheel's packages, never benchmark results,
papers, reports, node_modules or an excluded path), then sources
``scripts/release.sh`` and drives ``publish_to_pypi`` against a stub ``uv`` to
prove an oversize sdist aborts before anything is uploaded and that the build
runs on the committed tree minus the excluded paths.
"""

from kiss.tests.conftest import posix_only
from kiss.tests.scripts.shell_suite import run_suite

pytestmark = posix_only("runs the bash release PyPI size suite from scripts/")


def test_pypi_distributions_fit_and_oversize_aborts_upload() -> None:
    """The PyPI size suite must pass end to end."""
    out = run_suite("test_release_pypi_size.sh")
    assert "oversize sdist aborts publish_to_pypi before uv publish" in out
