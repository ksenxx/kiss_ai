# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``sea docs``: the generated vocabulary tables and the pages that carry them.

The tables are rendered from the code (``SETTING_TYPES``, ``kind_defaults()``,
``OPTION_TYPES``, ``bundled_commands()``); the tests check each table
against that code, the marker rewrite on a scratch page, the ``--check``
mode, and that the bundled pages are current (the gate ``uv run check``
runs).  The last test guards the ``run_agent`` tool description: every
option key must be named in the text the model reads.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.agent_dispatch import OPTION_TYPES, make_run_agent_tool
from kiss.agents.sorcar.sea_cli import main
from kiss.agents.sorcar.sea_commands import bundled_commands, evaluate_sea
from kiss.agents.sorcar.sea_docs import (
    GENERATED_FILES,
    REPO_ROOT,
    PageError,
    bases_table,
    channel_table,
    commands_table,
    options_table,
    publish_rewrite,
    render,
    settings_table,
    update_file,
)
from kiss.agents.sorcar.sea_lint import fix_sea
from kiss.agents.sorcar.sea_settings import (
    CHANNEL_BEHAVIOURS,
    DISPATCHER_SETTINGS,
    PRECEDENCE_RULE,
    SETTING_TYPES,
    SeaError,
    base_class_defaults,
    wire_field,
)
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import replace_waiting_for_readers
from kiss.tests.conftest import posix_only, source_pinned_env
from kiss.tests.server.pause import LineStep, Pause, noted_on


def rows(table: str) -> dict[str, list[str]]:
    """Parse a generated Markdown table into ``{first cell: cells}``."""
    out: dict[str, list[str]] = {}
    for line in table.splitlines()[2:]:
        cells = [cell.strip() for cell in line.strip("|").split(" | ")]
        out[cells[0].strip("`")] = cells
    return out


def test_settings_table_lists_every_key_with_its_wire_field() -> None:
    table = rows(settings_table())
    assert list(table) == list(SETTING_TYPES)
    assert table["max_budget"][1] == "`int \\| float`" and table["timeout"][1] == "`int \\| float`"
    assert table["auto_classify"][2] == "`classifyTasks`"
    for key in DISPATCHER_SETTINGS:
        assert table[key][2] == "—"
    for key in SETTING_TYPES:
        if key not in DISPATCHER_SETTINGS:
            assert table[key][2] == f"`{wire_field(key)}`"
        assert table[key][3].endswith(".")


def test_bases_table_states_each_base_class_without_machine_paths() -> None:
    table = rows(bases_table())
    assert list(table) == list(base_class_defaults()) == ["BaseSea", "WorkerSea", "ChannelSea"]
    assert table["BaseSea"][1] == "nothing"
    assert "`auto_classify=False`" in table["WorkerSea"][1]
    assert "use_worktree" not in table["WorkerSea"][1]
    assert "`work_dir='<home>/channel_work'`" in table["ChannelSea"][1]
    assert str(Path.home()) not in bases_table()


def test_channel_table_lists_every_behaviour_with_its_enforcer() -> None:
    table = rows(channel_table())
    assert list(table) == [name for name, _what in CHANNEL_BEHAVIOURS]
    for name, what in CHANNEL_BEHAVIOURS:
        assert table[name][1] == what
        assert "(`" in what and what.endswith(").")  # names the enforcing module
    assert "`<home>/channel_work`" in table["scratch directory"][1]
    assert "`inherit: true` option is refused" in table["no inheritance"][1]
    assert "<home>" not in str(Path.home())


def test_options_table_covers_option_types() -> None:
    table = rows(options_table())
    assert list(table) == list(OPTION_TYPES)
    assert "channel workspace" in table["workspace"][2]
    assert "never inherits" in table["inherit"][2]
    # The tool's own arguments and the script-describing keys are not options.
    assert not {"model", "tool_profile", "max_budget", "timeout"} & set(table)
    assert not {"kind", "channel", "extends", "locked", "hidden"} & set(table)


def test_commands_table_lists_every_bundled_command_once() -> None:
    table = rows(commands_table())
    assert list(table) == ["/" + name for name in sorted(bundled_commands(private=False))]
    assert table["/sh"][1] == "`agents/seas/sh/sh_sea.py`"
    assert table["/cron"][1] == "`agents/sorcar/cron_agent.py`"
    assert table["/sh"][2].count(". ") == 0 and table["/sh"][2].endswith(".")


def test_render_rewrites_only_marked_blocks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    page = tmp_path / "page.md"
    page.write_text(
        "# Title\n\nprose stays\n\n<!-- sea-docs: bases -->\nold\n<!-- /sea-docs -->\n\n"
        "<!-- sea-docs: options -->\n<!-- /sea-docs -->\n\ntail\n",
        encoding="utf-8",
    )
    assert main(["docs", "--check", str(page)]) == 1
    assert capsys.readouterr().out == f"stale: {page}\n"

    assert main(["docs", str(page)]) == 0
    assert capsys.readouterr().out == f"updated: {page}\n"
    text = page.read_text(encoding="utf-8")
    assert text.startswith(
        "# Title\n\nprose stays\n\n<!-- sea-docs: bases -->\n| Base class | Lays | Use |"
    )
    assert "old\n" not in text and text.endswith("<!-- /sea-docs -->\n\ntail\n")
    assert f"<!-- sea-docs: options -->\n{options_table()}\n<!-- /sea-docs -->" in text
    assert render(text) == text

    assert main(["docs", "--check", str(page)]) == 0
    assert capsys.readouterr().out == ""

    with pytest.raises(KeyError):
        render("<!-- sea-docs: nonsense -->\n<!-- /sea-docs -->")


def test_a_write_cut_short_leaves_the_page_as_it_was(tmp_path: Path) -> None:
    """``sea docs`` swaps the regenerated page in whole.

    Written in place, a write that did not finish (an interrupt, a full
    disk) left a truncated page.  Here the process may write 4 KiB to a
    file, less than the page, so the write fails midway.
    """
    pytest.importorskip("resource")  # POSIX: the limit that cuts the write short
    page = tmp_path / "page.md"
    old = "<!-- sea-docs: channel -->\nold\n<!-- /sea-docs -->\n" + "tail\n" * 4000
    page.write_text(old, encoding="utf-8")
    script = (
        "import resource, sys\n"
        "from kiss.agents.sorcar.sea_cli import main\n"
        "hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (4096, hard))\n"
        "main(['docs', sys.argv[1]])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, str(page)],
        capture_output=True,
        text=True,
        timeout=120,
        env=source_pinned_env(),  # this checkout's sea_docs, not another install's
    )
    assert done.returncode == 1 and "File too large" in done.stderr, done.stderr
    assert page.read_text(encoding="utf-8") == old
    assert list(tmp_path.iterdir()) == [page], "the staged copy was left behind"


def test_an_unclosed_block_is_reported_and_the_page_left_as_it_is(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A block that lost its closing marker is no table to regenerate.

    Audit S10-12: it was read as running to the closing marker of the next block, so the
    prose after it and that block were replaced by the one table.
    """
    page = tmp_path / "page.md"
    old = (
        "Intro\n<!-- sea-docs: channel -->\nold 1\nUSER WRITTEN PROSE\n"
        "<!-- sea-docs: options -->\nold 2\n<!-- /sea-docs -->\nEnd\n"
    )
    # The last page has one block, and no closing marker at all.
    for text, line in ((old, 2), ("<!-- sea-docs: channel -->\nold 1\nEnd\n", 1)):
        page.write_text(text, encoding="utf-8")
        for argv in (["docs", "--check", str(page)], ["docs", str(page)]):
            assert main(argv) == 1
            assert capsys.readouterr().out == (
                f"error: {page}: line {line}: this sea-docs block has no closing marker\n"
            )
            assert page.read_text(encoding="utf-8") == text
    with pytest.raises(PageError, match="line 2: "):
        render(old)


def _saves(page: Path, text: str | None, _locals: dict[str, Any]) -> bool:
    """Save *text* to *page* (``None`` removes it) on the entering thread; never hold it."""
    if text is None:
        page.unlink()
    else:
        page.write_bytes(text.encode("utf-8"))  # as ``sea docs`` writes it
    return False


def _removes(folder: Path, _locals: dict[str, Any]) -> bool:
    """Remove *folder* and what it holds on the entering thread; never hold it."""
    shutil.rmtree(folder)
    return False


def test_a_page_saved_while_its_tables_are_rendered_is_not_overwritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``sea docs`` does not undo a save or a removal made while it rendered the tables, or
    once the new page was staged for the swap.

    Audit S10-3: the page read before the rendering (which runs every bundled SEA) was
    written back whatever the file held by then.  Review S10-R2: the page was read again
    before the new one was staged, not before it was swapped in.
    """
    page = tmp_path / "page.md"
    old = "<!-- sea-docs: channel -->\nold\n<!-- /sea-docs -->\n"
    current = f"<!-- sea-docs: channel -->\n{channel_table()}\n<!-- /sea-docs -->\n"
    saved = old + "NEW USER LINE\n"
    for moment in (render.__code__, replace_waiting_for_readers.__code__):
        for meanwhile in (saved, None):
            page.write_text(old, encoding="utf-8")
            with Pause(moment, partial(_saves, page, meanwhile)):
                assert main(["docs", str(page)]) == 1
            assert capsys.readouterr().out == (
                f"error: {page}: saved or removed while its tables were rendered; run again\n"
            )
            assert (page.read_text(encoding="utf-8") if page.exists() else None) == meanwhile
            assert list(tmp_path.iterdir()) == [page] * page.exists(), "a staged copy is left"
        # A second ``sea docs`` that published the same tables meanwhile is no change to undo.
        page.write_text(old, encoding="utf-8")
        with Pause(moment, partial(_saves, page, current)):
            assert main(["docs", str(page)]) == 0
        assert capsys.readouterr().out == f"updated: {page}\n"
        assert page.read_text(encoding="utf-8") == current
    # A page removed with its folder is reported the same, and no folder comes back.
    (folder := tmp_path / "gone").mkdir()
    (page := folder / "page.md").write_text(old, encoding="utf-8")
    with Pause(render.__code__, partial(_removes, folder)):
        assert main(["docs", str(page)]) == 1
    assert capsys.readouterr().out == (
        f"error: {page}: saved or removed while its tables were rendered; run again\n"
    )
    assert not folder.exists()


def _does(action: Callable[[], object], _locals: dict[str, Any]) -> bool:
    """Run *action* on the entering thread; never hold it."""
    action()
    return False


def _retargets(link: Path, other: Path, named: Path) -> None:
    """Point *link* at *other* and save one more line to the file it *named*."""
    link.unlink()
    link.symlink_to(other)
    with open(named, "a", encoding="utf-8") as file:
        file.write("# saved\n")


def _publishes(path: Path, data: bytes) -> None:
    """Save *data* to *path* and make the file executable."""
    path.write_bytes(data)
    path.chmod(0o755)


def _becomes_a_pipe(path: Path) -> None:
    """Put a named pipe where the file *path* was."""
    path.unlink()
    os.mkfifo(path)


def _rewrite_into(rewrite: Callable[[Path], object], path: Path, outcome: list[object]) -> None:
    """Thread body: record what *rewrite* of *path* returns, or the refusal it raises."""
    try:
        outcome.append(rewrite(path))
    except (PageError, SeaError) as exc:
        outcome.append(exc)


_STALE_PAGE = "<!-- sea-docs: channel -->\nold\n<!-- /sea-docs -->\n"
_STALE_SCRIPT = (
    "from kiss.agents.seas.base.base_sea import BaseSea\n\n\n"
    "class Sea(BaseSea):\n"
    "    def settings(self, settings):\n"
    "        return settings | {'classify_tasks': False}\n"
)


@posix_only("a link pointed elsewhere, a mode and a named pipe")
@pytest.mark.parametrize(
    ("name", "stale", "rewrite", "refusal"),
    [
        ("page.md", _STALE_PAGE, partial(update_file, check=False, tables={}), PageError),
        ("edit_sea.py", _STALE_SCRIPT, fix_sea, SeaError),
    ],
)
def test_a_rewrite_is_checked_against_the_very_file_it_replaces(
    tmp_path: Path, name: str, stale: str, rewrite: Callable[[Path], object],
    refusal: type[Exception],
) -> None:
    """``sea docs`` and ``sea lint --fix`` replace the file they read, and only as it was read.

    Review S10-RR3: the check before the swap read the path again while the swap replaced
    the file the path named at first, so a link pointed elsewhere meanwhile had the save
    made to that file undone.  S10-RR5: a file that already held the rewrite (another
    command's) was replaced all the same, with the mode it had before; so was one whose
    mode alone had changed.  S10-RR6: a named pipe put there was read with a plain
    ``open``, which waits for a writer for good.
    """
    path, other, link = tmp_path / name, tmp_path / f"other-{name}", tmp_path / f"link-{name}"
    staged = replace_waiting_for_readers.__code__  # the rewrite is staged, the swap is next
    path.write_text(stale, encoding="utf-8")
    rewrite(path)
    fresh = path.read_bytes()
    assert fresh != stale.encode()
    # The link is followed once: the file read is the one checked, wherever the link points.
    for file in (path, other):
        file.write_text(stale, encoding="utf-8")
    link.symlink_to(path)
    with Pause(staged, partial(_does, partial(_retargets, link, other, path))):
        with pytest.raises(refusal):
            rewrite(link)
    assert path.read_text(encoding="utf-8") == stale + "# saved\n"
    assert other.read_text(encoding="utf-8") == stale
    # Published by another command meanwhile: left as it is, its new mode included.
    path.write_text(stale, encoding="utf-8")
    path.chmod(0o644)
    with Pause(staged, partial(_does, partial(_publishes, path, fresh))):
        rewrite(path)
    assert path.read_bytes() == fresh and stat.S_IMODE(path.stat().st_mode) == 0o755
    # A mode changed meanwhile is a save like any other.
    path.write_text(stale, encoding="utf-8")
    path.chmod(0o644)
    with Pause(staged, partial(_does, partial(path.chmod, 0o755))):
        with pytest.raises(refusal):
            rewrite(path)
    assert path.read_text(encoding="utf-8") == stale
    assert stat.S_IMODE(path.stat().st_mode) == 0o755
    # A named pipe is no file to read: refused without waiting for a writer.
    outcome: list[object] = []
    worker = threading.Thread(target=_rewrite_into, args=(rewrite, path, outcome), daemon=True)
    with Pause(staged, partial(_does, partial(_becomes_a_pipe, path))):
        worker.start()
        worker.join(10)
        waited = worker.is_alive()
        if waited:  # a writer that opens and closes the pipe ends the read
            os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
            worker.join(10)
    assert not waited, "the rewrite waited for a writer of the pipe"
    assert isinstance(outcome[0], refusal) and stat.S_ISFIFO(path.stat().st_mode)
    assert sorted(tmp_path.iterdir()) == sorted([path, other, link]), "a staged copy is left"


def _updates(page: Path, table: str, outcomes: dict[str, object]) -> None:
    """Thread body: regenerate *page* with *table* for its block; record the outcome."""
    try:
        outcomes[table] = update_file(page, False, {"channel": table})
    except PageError as exc:
        outcomes[table] = exc


def test_two_sea_docs_of_one_page_do_not_publish_over_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of two ``sea docs`` that regenerate one page at once, with different tables, one
    publishes and the other is told the page was saved meanwhile; a command that never
    ends its swap is waited for a bounded time.

    Review S10-RR4: the second command's check and swap ran between the first one's check
    and its swap; the first then replaced the newer page with its older tables, and both
    said ``updated``.  The first command is held before every line of its swap in turn.
    """
    page = tmp_path / "page.md"
    step = 0
    while True:
        page.write_text(_STALE_PAGE, encoding="utf-8")
        outcomes: dict[str, object] = {}
        held = LineStep(step, replace_waiting_for_readers.__code__)
        first = threading.Thread(
            target=held.run, args=(partial(_updates, page, "first", outcomes),), daemon=True
        )
        second = threading.Thread(target=_updates, args=(page, "second", outcomes), daemon=True)
        read = threading.Event()  # the second has read the page and starts its publish
        try:
            first.start()
            assert held.held.wait(30)
            swapped = "\nfirst\n" in page.read_text(encoding="utf-8")
            with Pause(publish_rewrite.__code__, partial(noted_on, second, read)):
                second.start()
                assert read.wait(30), "the second sea docs never got to its publish"
        finally:
            held.release()
            for thread in (first, second):
                if thread.ident is not None:
                    thread.join(60)
        assert not first.is_alive() and not second.is_alive() and not held.expired
        published = sorted(table for table, outcome in outcomes.items() if outcome is True)
        text = page.read_text(encoding="utf-8")
        if swapped:  # the second read the page the first had published, and regenerated that
            assert published == ["first", "second"] and "\nsecond\n" in text
        else:  # the second read the page before the first's swap: told it was saved meanwhile
            assert len(published) == 1 and f"\n{published[0]}\n" in text, (step, outcomes)
            (refused,) = (outcome for outcome in outcomes.values() if outcome is not True)
            assert isinstance(refused, PageError), (step, outcomes)
        if not held.reached:
            break
        step += 1
    monkeypatch.setattr("kiss.agents.sorcar.sea_docs.PUBLISH_LOCK_SECONDS", 0.2)
    page.write_text(_STALE_PAGE, encoding="utf-8")
    with exclusive_file_lock(kiss_home() / "sea-publish.lock"):
        with pytest.raises(PageError, match="locked by another sea command while"):
            update_file(page, False, {"channel": "third"})
    assert page.read_text(encoding="utf-8") == _STALE_PAGE


def test_bundled_pages_are_current() -> None:
    """The gate ``uv run check`` runs: the committed tables match the code."""
    for rel in GENERATED_FILES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "<!-- sea-docs: precedence -->" in text
        assert render(text) == text, f"{rel} is stale: run `uv run sea docs`"
        assert text.count(PRECEDENCE_RULE) == 1, f"{rel} must state the rule once, generated"


def test_readme_example_tool_that_fails_on_a_locked_database_leaves_it_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SQLite example of the server README, run as written against a real lock."""
    text = (REPO_ROOT / "src/kiss/server/README.md").read_text(encoding="utf-8")
    start = text.index("# task_manager/task_manager_sea.py\n")
    example: dict[str, Any] = {}
    monkeypatch.setenv("KISS_HOME", str(tmp_path))  # where the example keeps its database
    exec(text[start : text.index("\n```", start)], example)
    assert json.loads(example["list_tasks"]()) == {"tasks": [], "count": 0}
    reader = sqlite3.connect(tmp_path / "task_manager.db")
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM tasks").fetchall()  # a read lock: no commit gets through
    # The error stays referenced, as a caller that reports it keeps it.
    with pytest.raises(sqlite3.OperationalError, match="locked") as locked:
        example["add_task"]("first")
    reader.close()
    assert json.loads(example["add_task"]("second"))["added"]["title"] == "second"
    assert json.loads(example["complete_task"](1)) == {"completed": 1}
    assert [task["title"] for task in json.loads(example["list_tasks"](True))["tasks"]] == [
        "second",
    ]
    assert locked.type is sqlite3.OperationalError


def readme_example(first_line: str) -> dict[str, Any]:
    """Run the server README's Python example that starts with *first_line*; its globals."""
    text = (REPO_ROOT / "src/kiss/server/README.md").read_text(encoding="utf-8")
    start = text.index(first_line)
    example: dict[str, Any] = {}
    exec(text[start : text.index("\n```", start)], example)
    return example


def test_readme_weather_example_help_shows_a_command_that_names_a_city() -> None:
    """The quick-start SEA of the server README, as written: the task is the city."""
    weather = readme_example("# weather/weather_sea.py")["WeatherSea"]()
    assert evaluate_sea([weather], "").prompt == (
        "Look up the current weather in San Francisco and report it."
    )
    # What its help shows typed after the command is looked up as the city.
    (city,) = re.findall(r"`/weather (.+?)`", weather.description())
    assert city == "Paris"
    assert evaluate_sea([weather], city).prompt == (
        "Look up the current weather in Paris and report it."
    )


def test_readme_strict_sh_example_does_not_call_its_rm_filter_read_only() -> None:
    """The inheritance example of the server README, as written: it stops ``rm ``, not writes."""
    strict = readme_example("# strict_sh/strict_sh_sea.py")["StrictShSea"]()
    hook = evaluate_sea([strict], "ls").tool_call_hook
    assert hook("Bash", {"command": "printf x > victim.txt"}).allowed
    refused = hook("Bash", {"command": "rm victim.txt"})
    assert not refused.allowed
    # A write gets through, so neither its help nor its refusal may promise a read-only run.
    assert "read-only" not in strict.description() + refused.text


def test_run_agent_description_names_every_option(tmp_path: Path) -> None:
    doc = make_run_agent_tool(str(tmp_path)).__doc__ or ""
    missing = [key for key in OPTION_TYPES if f"``{key}``" not in doc]
    assert missing == [], f"run_agent docstring does not mention options {missing}"
    assert "{channels}" not in doc
