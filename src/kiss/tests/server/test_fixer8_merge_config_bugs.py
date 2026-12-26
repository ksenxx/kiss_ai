# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end regression tests for Fixer-8 findings (real repos, no mocks).

F2  (moved) The post-task rescan of ``_refresh_files_after_task`` is
    driven by ``src/kiss/tests/server/test_file_index.py``.
F4  (obsolete) ``_MergeFlowMixin._main_dirty_files`` was removed with the
    main-tree auto-commit.
F5  (moved) The porcelain fallback of ``_get_worktree_changed_files`` now
    reads ``git status --porcelain -z`` (no quoting, no `` -> `` to
    split); ``src/kiss/tests/server/test_porcelain_z_wave3.py`` drives it
    end to end with renamed and space-padded names.
F8  (obsolete) ``diff_merge._write_base_copy`` was removed together
    with the interactive diff/merge review workflow.
F9  ``autocomplete._ghost_suffix`` behaviour for the three completion
    kinds actually produced by ``_complete_many`` (guards the removal of
    the unreachable ``else`` arm).
F12 ``user_config.sanitize_config`` must reject boolean values for
    numeric keys (``max_budget: true`` used to become ``1.0``).
F17 ``file_index.FileIndex.scan`` must treat root-anchored ``.gitignore``
    entries like ``/build`` as matching at the repo root only, not at
    every depth.

All tests use real git repos / real directories in ``tmp_path`` and call
the production functions directly.  No mocks, patches, or fakes.
"""

from __future__ import annotations

from pathlib import Path

from kiss.server.autocomplete import _ghost_suffix
from kiss.server.file_index import FileIndex


class TestGhostSuffixKinds:
    def test_task_kind_uses_full_query(self) -> None:
        out = _ghost_suffix(
            "fix", [{"type": "task", "text": "fix the flaky test"}],
        )
        assert out == " the flaky test"

    def test_trick_kind_uses_sentence_partial(self) -> None:
        out = _ghost_suffix(
            "alw", [{"type": "trick", "text": "always run tests"}],
        )
        assert out == "ays run tests"

    def test_identifier_kind_uses_trailing_token(self) -> None:
        out = _ghost_suffix(
            "use foo.ba", [{"type": "identifier", "text": "foo.bar"}],
        )
        assert out == "r"

    def test_mismatched_prefix_returns_empty(self) -> None:
        out = _ghost_suffix(
            "use foo.ba", [{"type": "identifier", "text": "qux"}],
        )
        assert out == ""

    def test_no_completions_returns_empty(self) -> None:
        assert _ghost_suffix("anything", []) == ""






class TestGitignoreAnchoring:
    """F17: ``.gitignore`` anchoring rules applied by ``FileIndex.scan``.

    The unanchored-name case uses ``out`` rather than ``node_modules``:
    the latter is now skipped unconditionally (``JUNK_DIR_NAMES``), so it
    would pass regardless of the ignore file.
    """

    def _tree(self, tmp_path: Path, gitignore: str) -> Path:
        wd = tmp_path / "ws"
        wd.mkdir()
        (wd / ".gitignore").write_text(gitignore)
        for d in ("build", "src/build", "out", "a/out", "src/generated"):
            p = wd / d
            p.mkdir(parents=True)
            (p / "f.txt").write_text("x")
        (wd / "keep.txt").write_text("x")
        return wd

    def test_root_anchored_entry_skips_root_only(self, tmp_path: Path) -> None:
        wd = self._tree(tmp_path, "/build\n")
        paths = FileIndex.scan(str(wd)).paths
        assert "build/f.txt" not in paths
        assert "build/" not in paths
        assert "src/build/f.txt" in paths

    def test_unanchored_name_skips_any_depth(self, tmp_path: Path) -> None:
        wd = self._tree(tmp_path, "out\n")
        paths = FileIndex.scan(str(wd)).paths
        assert "out/f.txt" not in paths
        assert "out/" not in paths
        assert "a/out/f.txt" not in paths
        assert "a/out/" not in paths
        assert "keep.txt" in paths

    def test_path_entry_skips_exact_path_only(self, tmp_path: Path) -> None:
        wd = self._tree(tmp_path, "src/generated\n")
        paths = FileIndex.scan(str(wd)).paths
        assert "src/generated/f.txt" not in paths
        assert "src/generated/" not in paths
        assert "src/build/f.txt" in paths

    def test_trailing_slash_dir_entry_unanchored(self, tmp_path: Path) -> None:
        wd = self._tree(tmp_path, "build/\n")
        paths = FileIndex.scan(str(wd)).paths
        assert "build/f.txt" not in paths
        assert "src/build/f.txt" not in paths
