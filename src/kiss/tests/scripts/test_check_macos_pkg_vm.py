# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end test of how ``scripts/check-macos-pkg-vm.sh`` waits for its virtual Mac.

The real script needs tart and a macOS image, so ``tart`` and ``ssh`` are
commands of the test on ``PATH``: a virtual Mac that gets an address and
then stops, and an SSH service that never answers or whose login never
ends.  The wait for SSH was ``until vm_run true; do sleep 5; done`` and never
ended.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from kiss.tests.conftest import posix_only

SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "check-macos-pkg-vm.sh"

TART = """#!/bin/bash
echo "$*" >> "$TART_LOG"
case "$1" in
    ip) echo 192.0.2.7 ;;
esac
"""


@posix_only("runs the bash check-macos-pkg-vm.sh")
@pytest.mark.parametrize("ssh", ["exit 255", "exec sleep 600"], ids=["refused", "hangs"])
def test_a_virtual_mac_that_stops_before_ssh_ends_the_check(ssh: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        for name, text in (("tart", TART), ("ssh", f"#!/bin/bash\n{ssh}\n")):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        package = root / "KISS-Sorcar.pkg"
        package.write_text("")
        log = root / "tart.log"
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": tmp, "TART_LOG": str(log),
               "CHECK_KEY": "sk-test"}
        # The output pipes stay open, and the run times out, while an ssh of the script runs.
        result = subprocess.run(
            ["bash", str(SCRIPT), "an-image", "CHECK_KEY", str(package)],
            env=env, capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 1, result.stdout + result.stderr
        assert "stopped before its SSH service came up" in result.stderr
        # The virtual Mac is removed on the way out.
        assert "delete" in log.read_text().split()
