# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""What the machine's log gets of a SEA method that failed: for a guest, the kind of error alone.

The launcher (:mod:`kiss.agents.sorcar.sea_commands`) logs a SEA method
that raised, and an optional hook that it disables, with the text of the
error and its traceback.  A SEA runs inside a task: when the task is a
guest's of the machine, the text of an error can quote what the method
read of that guest's (a line of a file, a memory page), and the log is
the machine's.  The owner's log is as it was.
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import sea_commands
from kiss.agents.sorcar.sea_settings import SeaError
from kiss.core import user_context
from kiss.core.user_context import UserContext

READ = "a line the method read"


class _Sea:
    """A SEA with a hook its class calls optional and a method, both failing over what they read."""

    optional_hooks = ("tool_call_hook",)
    path = Path("failing_sea.py")

    def tool_call_hook(self, name: str, arguments: dict[str, Any]) -> None:
        """Fail over what the hook read."""
        raise ValueError(f"{name} cannot take {READ!r}")

    def settings(self, current: dict[str, Any]) -> dict[str, Any]:
        """Fail over what the method read."""
        raise KeyError(READ)


def _written(record: Any) -> str:
    """Return all that the log holds of *record*: its message and its traceback."""
    trace = "".join(traceback.format_exception(*record.exc_info)) if record.exc_info else ""
    return f"{record.getMessage()}\n{trace}"


@pytest.mark.parametrize("for_a_guest", [False, True])
def test_a_failing_sea_method_is_logged_by_its_kind_for_a_guest(
    for_a_guest: bool, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The owner's log has the error's text and traceback; a guest's the method and the kind."""
    ctx = UserContext("alice@example.com", tmp_path / "store", tmp_path / "home")
    sea = _Sea()
    with caplog.at_level("WARNING", "kiss.sea_commands"), user_context.use(
        ctx if for_a_guest else None
    ):
        passed_over = sea_commands._hook(
            "tool_call_hook", sea.tool_call_hook, lambda label, value: value, "Bash", {}
        )
        with pytest.raises(SeaError, match=READ):
            sea_commands._call(sea.settings, {})

    assert passed_over is None
    hook, method = [record for record in caplog.records if record.name == "kiss.sea_commands"]
    # What failed is named either way: the label is the launcher's, not the method's words.
    assert "tool_call_hook() of SEA 'failing_sea.py' raised" in hook.getMessage()
    assert "disabled for the rest of the run" in hook.getMessage()
    assert method.getMessage().startswith("settings() of SEA 'failing_sea.py' raised")
    if for_a_guest:
        assert (hook.exc_info, method.exc_info) == (None, None)
        assert READ not in _written(hook) + _written(method)
        assert hook.getMessage().endswith("<SeaError of a guest's task>")
        assert method.getMessage().endswith("<KeyError of a guest's task>")
    else:
        assert hook.exc_info and method.exc_info
        assert READ in _written(hook) and READ in _written(method)
