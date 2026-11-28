# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: a failed HEIF converter never feeds the next candidate.

``heif_to_jpeg`` tries up to four host converters in turn and hands them all
the *same* output path.  ``ffmpeg`` and ImageMagick write JPEG data
incrementally, so a converter that dies (non-zero exit, or a kill by the
conversion timeout) can leave a truncated file on that shared path.  Unless
the path is cleared before the next candidate runs, a later converter that
exits ``0`` without writing anything makes the leftover bytes look like a
successful conversion, and the truncated image is shipped to a vision API as
the user's photo.

The converters here are real executables on a real ``PATH``: each test writes
small Python programs named after the entries of ``_CONVERTERS`` and prepends
their directory to ``PATH``, so ``shutil.which`` resolves them exactly the way
it resolves the host's own tools.  Stand-ins are provided for *every* name in
``_CONVERTERS`` so the outcome does not depend on which decoders happen to be
installed on the machine running the suite.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import signal
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from kiss.core.models.heif import _CONVERTERS, heif_to_jpeg
from kiss.core.processes import pid_alive
from kiss.tests.conftest import IS_WINDOWS, install_cli_script, posix_only

_JPEG_SOI = b"\xff\xd8\xff"

# A one-pixel grey JPEG, the smallest real output a converter could produce.
_TINY_JPEG = bytes.fromhex(
    "ffd8ffdb004300ff"
    "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
    "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
    "ffffffffffffffffffffffffffffffc2000b080001000101011100ffc4001400"
    "01000000000000000000000000000000ffda0008010100000131ffd9"
)


def _script(path: Path, body: str) -> None:
    """Write the Python statements ``body`` as an executable program at ``path``."""
    install_cli_script(path, f"#!{sys.executable}\nimport sys\n" + body)


def _dst_of(argv_template: tuple[str, ...]) -> str:
    """Return the Python expression for the output path of one converter.

    Each ``_CONVERTERS`` entry formats ``{dst}`` into exactly one argument, so
    the destination is the ``sys.argv`` entry at that index.
    """
    index = next(i for i, arg in enumerate(argv_template) if "{dst}" in arg)
    return f"sys.argv[{index + 1}]"


def _writes_then_exits(dst: str, data: bytes, status: int) -> str:
    """Stand-in body that writes ``data`` to the path ``dst`` and exits ``status``."""
    return f"open({dst}, 'wb').write({data!r})\nsys.exit({status})\n"


def _fake_converter_dir(
    tmp_path: Path, bodies: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Install a stand-in for every known converter and put it first on PATH.

    Args:
        tmp_path: Directory to create the ``bin`` folder in.
        bodies: Python body per converter name; names left out exit 0 silently
            without producing any output file.
        monkeypatch: Fixture used to prepend the folder to ``PATH``.

    Returns:
        The directory holding the stand-in executables.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool, _ in _CONVERTERS:
        _script(bin_dir / tool, bodies.get(tool, "sys.exit(0)\n"))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return bin_dir


def test_partial_output_of_a_failed_converter_is_not_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A truncated file from a crashed converter is discarded, not shipped."""
    sips_dst = _dst_of(dict(_CONVERTERS)["sips"])
    bodies = {
        # Writes a partial JPEG (correct SOI, no EOI) and then dies, exactly
        # like a converter killed part-way through encoding.
        "sips": _writes_then_exits(sips_dst, _JPEG_SOI + b" truncated", 1),
    }
    _fake_converter_dir(tmp_path, bodies, monkeypatch)

    assert heif_to_jpeg(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64) is None


def test_a_later_converter_still_supplies_the_jpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clearing the shared path does not break the fallback chain."""
    sips_dst = _dst_of(dict(_CONVERTERS)["sips"])
    convert_dst = _dst_of(dict(_CONVERTERS)["heif-convert"])
    bodies = {
        "sips": _writes_then_exits(sips_dst, _JPEG_SOI + b" truncated", 1),
        "heif-convert": _writes_then_exits(convert_dst, _TINY_JPEG, 0),
    }
    _fake_converter_dir(tmp_path, bodies, monkeypatch)

    jpeg = heif_to_jpeg(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64)
    assert jpeg == _TINY_JPEG
    assert jpeg is not None and jpeg.startswith(_JPEG_SOI)


def test_all_converters_exiting_without_output_yields_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every candidate exiting 0 with no file at all still means failure."""
    _fake_converter_dir(tmp_path, {}, monkeypatch)

    assert heif_to_jpeg(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64) is None


def test_an_empty_output_file_is_treated_as_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A zero-byte result is not a conversion, and is cleared for the next try."""
    sips_dst = _dst_of(dict(_CONVERTERS)["sips"])
    convert_dst = _dst_of(dict(_CONVERTERS)["heif-convert"])
    bodies = {
        "sips": _writes_then_exits(sips_dst, b"", 0),
        "heif-convert": _writes_then_exits(convert_dst, _TINY_JPEG, 0),
    }
    _fake_converter_dir(tmp_path, bodies, monkeypatch)

    assert heif_to_jpeg(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64) == _TINY_JPEG


def test_a_converter_that_cannot_be_executed_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An OSError from exec is a converter failure, not a crash of the caller."""
    bin_dir = _fake_converter_dir(tmp_path, {}, monkeypatch)
    # Present on PATH and marked executable, but not a runnable program: the
    # kernel refuses it with OSError rather than a non-zero exit status.  On
    # Windows ``shutil.which`` prefers ``.exe`` over the ``.cmd`` shim, and a
    # non-PE ``.exe`` is refused with ``WinError 193``.
    garbage = bin_dir / ("sips.exe" if IS_WINDOWS else "sips")
    garbage.write_bytes(b"\x7fELF garbage")
    garbage.chmod(0o755)
    convert_dst = _dst_of(dict(_CONVERTERS)["heif-convert"])
    _script(bin_dir / "heif-convert", _writes_then_exits(convert_dst, _TINY_JPEG, 0))

    assert heif_to_jpeg(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64) == _TINY_JPEG


def _exited(pid: int) -> bool:
    """Whether *pid* has exited: gone, or a zombie its reaper has not collected yet.

    The reaper may collect it between the two probes: the read then
    fails for a process that is gone, so the first probe decides again.
    One being collected shows as ``X`` for a moment.
    """
    if not pid_alive(pid):
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:  # collected since the probe above, or no ``/proc`` (macOS)
        return not pid_alive(pid)
    return stat.rpartition(")")[2].split()[0] in ("Z", "X")


@posix_only("the delegate dies with the converter's POSIX process group")
def test_a_stop_during_conversion_kills_the_converter_and_its_delegate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Stop that interrupts a running converter takes its delegate process down too.

    A converter may be a wrapper that hands the decoding to a child of
    its own.  Plain ``subprocess.run`` killed only the wrapper when the
    task's Stop landed, and the delegate kept running after the task was
    gone.  The conversion runs in its own process group, which the Stop
    kills whole.
    """
    marker = tmp_path / "delegate.pid"
    wrapper = textwrap.dedent(
        f"""
        import subprocess, time
        delegate = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        open({str(marker)!r}, "w").write(str(delegate.pid))
        while True:  # a heartbeat keeps communicate() polling, so the Stop lands at once
            sys.stderr.write(".")
            sys.stderr.flush()
            time.sleep(0.05)
        """
    )
    _fake_converter_dir(tmp_path, {"sips": wrapper}, monkeypatch)
    outcome: dict[str, object] = {}

    def convert() -> None:
        try:
            outcome["result"] = heif_to_jpeg(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 64)
        except BaseException as exc:
            outcome["error"] = exc

    worker = threading.Thread(target=convert, daemon=True, name="stopped-conversion")
    worker.start()
    deadline = time.monotonic() + 30
    while not (marker.exists() and marker.read_text()) and time.monotonic() < deadline:
        time.sleep(0.01)
    delegate_pid = int(marker.read_text())
    try:
        assert worker.ident is not None
        injected = ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(worker.ident), ctypes.py_object(KeyboardInterrupt)
        )
        assert injected == 1
        worker.join(timeout=30)
        assert not worker.is_alive()
        assert isinstance(outcome.get("error"), KeyboardInterrupt), outcome
        deadline = time.monotonic() + 10
        while not _exited(delegate_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert _exited(delegate_pid), "the converter's delegate outlived the Stop"
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(delegate_pid, signal.SIGKILL)
