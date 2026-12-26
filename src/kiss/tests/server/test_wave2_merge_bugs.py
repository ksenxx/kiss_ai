# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for Wave2-Fixer-7 finding F13 (real directories, no mocks).

F13 ``file_index.FileIndex.scan`` must enforce its ``_SCAN_FILES_CAP``
    entry cap for directory entries too, not only for files.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kiss.server import file_index
from kiss.server.file_index import _SCAN_FILES_CAP, FileIndex


class TestScanFilesCapCoversDirectories:
    def test_directory_heavy_tree_respects_cap(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A tree dominated by directories is listed in full under the cap,
        and truncated to the cap (directory entries included) above it."""
        wd = tmp_path / "ws"
        wd.mkdir()
        (wd / "only.py").write_text("x")
        for i in range(5500):
            (wd / f"d{i:04d}").mkdir()

        paths = FileIndex.scan(str(wd)).paths

        # 5500 directories + 1 file exceed the old 5000 cap; with the cap at
        # _SCAN_FILES_CAP (1,000,000) every entry is returned.
        assert len(paths) == 5501
        assert len(paths) <= _SCAN_FILES_CAP

        monkeypatch.setattr(file_index, "_SCAN_FILES_CAP", 100)
        capped = FileIndex.scan(str(wd)).paths
        assert len(capped) == 100
        assert capped[0] == "only.py"
        assert all(p.endswith("/") for p in capped[1:]), "directory entries count towards the cap"

    def test_small_tree_lists_files_and_dirs(self, tmp_path: Path) -> None:
        wd = tmp_path / "ws"
        (wd / "sub").mkdir(parents=True)
        (wd / "f.txt").write_text("x")
        (wd / "sub" / "g.txt").write_text("x")

        paths = FileIndex.scan(str(wd)).paths

        assert "f.txt" in paths
        assert "sub/" in paths
        assert "sub/g.txt" in paths
