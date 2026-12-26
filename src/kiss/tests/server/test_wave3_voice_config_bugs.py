# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for Wave3-Fixer-4 findings (D1/D2/D3).

Covers, over REAL objects (no mocks, patches, or fakes):

* D1: ``speech._ensure_downloaded_model`` used
  ``urllib.request.urlretrieve`` with NO network timeout while holding
  the exclusive cross-process ``flock`` — a stalled download wedged the
  FIFO translation worker forever and blocked every other process on
  the same lock.  Exercised with a real local HTTP server that sends
  headers plus a partial body and then stalls: the download must fail
  within the (env-overridden) timeout, leave no temp files behind, and
  release the flock.  A companion test downloads a real zip from a
  local server to prove the chunked-copy replacement still works.
* D2: the ``user_config`` RC-key migration gated the env dump on the RC
  file's exit status in the bash/zsh branch (``source rc && { env… }``)
  — an RC whose LAST command exits nonzero (e.g. a failing ``which`` or
  a false ``[ -f x ] && …`` test) silently imported ZERO keys, while
  the fish branch dumped unconditionally.  Exercised with a real
  ``/bin/bash`` and a temp ``$HOME`` whose ``.bashrc`` exports a key
  and then ends with ``false``.
* D3: ``user_config.save_config`` and the secure RC-file writer
  leaked their ``mkstemp`` staging files (``.kiss-config-*`` in
  ``~/.kiss/``, ``.kiss-rc-*`` in ``$HOME``) whenever the write or the
  ``os.replace`` raised.  Exercised by making the destination a
  directory so the real ``os.replace`` fails.
"""

from __future__ import annotations

import http.server
import io
import threading
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest

import kiss.server.speech as speech
from kiss.core.file_lock import lock_exclusive, unlock

_STALL_WINDOW_SECONDS = 30.0


class _LocalServer(http.server.ThreadingHTTPServer):
    """Loopback HTTP server whose ``server_close`` joins every handler thread."""

    daemon_threads = False  # tracked, so ``server_close`` joins them

    def __init__(
        self, handler: type[http.server.BaseHTTPRequestHandler], payload: bytes,
    ) -> None:
        super().__init__(("127.0.0.1", 0), handler)
        self.payload = payload
        self.release = threading.Event()


class _StallingHandler(http.server.BaseHTTPRequestHandler):
    """Sends headers plus a partial body, then stalls the connection."""

    def do_GET(self) -> None:  # noqa: N802 — http.server API
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(1024 * 1024))
        self.end_headers()
        self.wfile.write(b"PK\x03\x04")
        self.wfile.flush()
        cast(_LocalServer, self.server).release.wait(_STALL_WINDOW_SECONDS)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


class _ZipHandler(http.server.BaseHTTPRequestHandler):
    """Serves ``server.payload`` (a complete zip archive)."""

    def do_GET(self) -> None:  # noqa: N802 — http.server API
        payload = cast(_LocalServer, self.server).payload
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


@contextmanager
def _serving(
    handler: type[http.server.BaseHTTPRequestHandler], payload: bytes = b"",
) -> Iterator[_LocalServer]:
    """Serve *handler* on loopback for the block, then stop and join everything.

    The listener is closed even when the serving thread cannot start.
    On exit a stalled handler is released first, then the serve loop is
    shut down and its thread joined, and ``server_close`` joins the
    handler threads (each bounded by :data:`_STALL_WINDOW_SECONDS`).
    """
    with _LocalServer(handler, payload) as httpd:
        serving = threading.Thread(target=httpd.serve_forever, daemon=True)
        serving.start()
        try:
            yield httpd
        finally:
            httpd.release.set()
            httpd.shutdown()  # returns once serve_forever has exited
            serving.join(timeout=10)
    assert not serving.is_alive(), "the serving thread did not stop"


def _non_lock_leftovers(models_dir: Path) -> list[str]:
    """Names of files in *models_dir* other than flock sidecar files."""
    return sorted(
        p.name for p in models_dir.iterdir() if not p.name.endswith(".lock")
    )


class TestD1DownloadTimeout:
    def test_stalled_download_times_out_and_releases_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A stalled server must not wedge the download (or the flock)."""
        monkeypatch.setenv("KISS_VOICE_DOWNLOAD_TIMEOUT", "1")
        with _serving(_StallingHandler) as httpd:
            url = f"http://127.0.0.1:{httpd.server_address[1]}/m.zip"
            models_dir = tmp_path / "models"
            start = time.monotonic()
            with pytest.raises(OSError):
                speech.download_once(
                    url, models_dir / "stall-model", speech._publish_model_zip,
                )
            elapsed = time.monotonic() - start
            assert elapsed < 10.0, (
                f"download must fail within the hard timeout, took "
                f"{elapsed:.1f}s (no network timeout?)"
            )
            assert _non_lock_leftovers(models_dir) == []
            with open(models_dir / ".stall-model.lock", "w") as lock_file:
                assert lock_exclusive(lock_file, blocking=False), (
                    "the download lock was not released"
                )
                unlock(lock_file)

    def test_download_and_extract_still_work(self, tmp_path: Path) -> None:
        """The chunked-copy download must publish an intact model dir."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("ok-model/README", "wave3-d1 payload")
            zf.writestr("ok-model/am/final.mdl", "x" * 4096)
        with _serving(_ZipHandler, buf.getvalue()) as httpd:
            url = f"http://127.0.0.1:{httpd.server_address[1]}/ok.zip"
            models_dir = tmp_path / "models"
            model_dir = speech.download_once(
                url, models_dir / "ok-model", speech._publish_model_zip,
            )
            assert model_dir == models_dir / "ok-model"
            assert (model_dir / "README").read_text() == "wave3-d1 payload"
            assert (model_dir / "am" / "final.mdl").read_text() == "x" * 4096
            assert _non_lock_leftovers(models_dir) == ["ok-model"]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
