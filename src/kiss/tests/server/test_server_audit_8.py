# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Tests for server audit round 8: redundancies, inconsistencies, bugs.

Covers dead re-exports in server.py.  The bash flush timer case lives in
``test_server_tabs.py::TestBashFlushTimerTabId``.
"""

from __future__ import annotations


class TestNoMisleadingReExportComment:
    """server.py should not have misleading noqa: F401 re-export comments."""

    def test_server_all_does_not_expose_diff_merge_names(self) -> None:
        """Verify __all__ in server.py does not list diff_merge symbols."""
        from kiss.server import server

        public_names = getattr(server, "__all__", [])
        assert "_cleanup_merge_data" not in public_names
        assert "_git" not in public_names
        assert "_merge_data_dir" not in public_names
