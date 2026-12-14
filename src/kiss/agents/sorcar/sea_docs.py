# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""``sea docs``: render the SEA vocabulary tables from the code that defines them.

The precedence rule, the settings keys, the base classes, the
``run_agent`` options and the bundled commands each have one source of
truth in the code (:data:`~kiss.agents.sorcar.sea_settings.PRECEDENCE_RULE`,
:data:`~kiss.agents.sorcar.sea_settings.SETTING_TYPES`,
:func:`~kiss.agents.sorcar.sea_settings.base_class_defaults`,
:data:`~kiss.agents.sorcar.agent_dispatch.OPTION_TYPES`,
:func:`~kiss.agents.sorcar.sea_commands.bundled_commands`, without the
SEAs of an installation's private package: the pages name none of
them).  The Markdown pages that describe them carry marked blocks::

    <!-- sea-docs: settings -->
    ...generated table...
    <!-- /sea-docs -->

``sea docs`` rewrites every block in :data:`GENERATED_FILES` (``uv run
check`` runs it, like ``generate-api-docs``); ``sea docs --check`` only
reports the blocks that are out of date and exits ``1``.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import functools
import json
import os
import re
import stat
from pathlib import Path, PurePath
from typing import NamedTuple

from kiss.agents.sorcar.agent_dispatch import OPTION_DOCS, OPTION_TYPES
from kiss.agents.sorcar.sea_commands import (
    base_settings,
    bundled_commands,
    load_sea,
    own_settings,
    sea_description,
)
from kiss.agents.sorcar.sea_settings import (
    BASE_CLASS_DOCS,
    CHANNEL_BEHAVIOURS,
    DISPATCHER_SETTINGS,
    PRECEDENCE_RULE,
    SETTING_DOCS,
    SETTING_TYPES,
    base_class_defaults,
    locked_conflicts,
    wire_field,
)
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.utils import atomic_write_bytes

REPO_ROOT = Path(__file__).resolve().parents[4]
"""The checkout that holds the generated pages (``src/kiss/agents/sorcar`` is four levels down)."""

GENERATED_FILES = (
    "website/kisssorcar.github.io/docs/sea-commands.md",
    "website/kisssorcar.github.io/docs/cli.md",
    "src/kiss/server/README.md",
)
"""Pages (relative to :data:`REPO_ROOT`) whose ``sea-docs`` blocks are regenerated."""

_OPENING = r"<!-- sea-docs: [\w-]+ -->\n"

BLOCK = re.compile(
    rf"(<!-- sea-docs: ([\w-]+) -->\n)((?:(?!{_OPENING}).)*?)(<!-- /sea-docs -->)", re.S
)
"""A generated block: its opening marker line (group 1, naming the table in group 2), the
table (group 3) and the closing marker (group 4).  The table holds no opening marker: a block
that lost its closing marker does not run on to the next block's."""


class PageError(Exception):
    """Why ``sea docs`` leaves a page as it is (the message, for the user)."""


def type_name(expected: type | tuple[type, ...]) -> str:
    """Render a :data:`SETTING_TYPES` value (``int`` or ``(int, float)``) as ``int \\| float``.

    The pipe is escaped because the name sits in a Markdown table cell.
    """
    return " \\| ".join(
        t.__name__ for t in (expected if isinstance(expected, tuple) else (expected,))
    )


def precedence_block() -> str:
    """The one precedence rule and one worked example, as a quoted paragraph."""
    return f"> {PRECEDENCE_RULE}\n>\n> {precedence_example()}"


def precedence_example() -> str:
    """One example of the rule, computed from the bundled ``/sh`` SEA so it cannot drift.

    States what ``/sh`` declares (its ``settings()`` as written), the
    call its lock refuses with the exact error
    :func:`~kiss.agents.sorcar.sea_settings.locked_conflicts` produces,
    and a call an unlocked key lets through.

    Raises:
        ValueError: When ``/sh`` is not bundled or no longer locks
            ``tool_profile``; pick another example SEA then.
    """
    name = "sh"
    path = bundled_commands(private=False).get(name)
    if path is None:
        raise ValueError(f"/{name} is not a bundled command; the precedence example needs one")
    sea = load_sea(path)
    declared = own_settings(sea)
    refused = locked_conflicts(base_settings([sea]), {"tool_profile": "review"})
    if not refused:
        raise ValueError(f"/{name} no longer locks tool_profile; the precedence example needs one")
    return (
        f"For example, `/{name}` declares `{json.dumps(declared)}`, so "
        f'`run_agent(agent="{name}", task=..., tool_profile="review")` is refused with '
        f"`Error: {name}: {refused}`, while "
        f'`run_agent(agent="{name}", task=..., model="gpt-5")` runs it with that model: '
        f"`model` is not locked, so the explicit argument wins."
    )


def settings_table() -> str:
    """The ``settings()`` keys: key, type, wire field, meaning."""
    rows = ["| Key | Type | `run` wire field | Meaning |", "|---|---|---|---|"]
    for key, expected in SETTING_TYPES.items():
        field = "—" if key in DISPATCHER_SETTINGS else f"`{wire_field(key)}`"
        rows.append(f"| `{key}` | `{type_name(expected)}` | {field} | {SETTING_DOCS[key]} |")
    return "\n".join(rows)


def bases_table() -> str:
    """The base classes: name, the settings each lays under the subclass's keys, when to use it.

    A path under the Sorcar home is rendered as ``<home>/...`` with forward
    slashes so the generated page does not depend on the machine (or OS) it
    was built on.
    """
    rows = ["| Base class | Lays | Use |", "|---|---|---|"]
    for name, values in base_class_defaults().items():
        sets = (
            ", ".join(f"`{key}={portable_default(value)!r}`" for key, value in values.items())
            or "nothing"
        )
        rows.append(f"| `{name}` | {sets} | {BASE_CLASS_DOCS[name]} |")
    return "\n".join(rows)


def channel_table() -> str:
    """The behaviours of deriving from ``ChannelSea``: name, what it does and where it is
    enforced."""
    rows = ["| Behaviour | What deriving from `ChannelSea` does |", "|---|---|"]
    for name, what in CHANNEL_BEHAVIOURS:
        rows.append(f"| {name} | {what} |")
    return "\n".join(rows)


def portable_default(value: object) -> object:
    """A base-class default as the docs show it: a path under the Sorcar home becomes
    ``<home>/...``.

    Args:
        value: One default from ``base_class_defaults()``.

    Returns:
        The value unchanged, or the ``<home>``-relative POSIX form of a path under ``kiss_home()``.
    """
    home = PurePath(str(kiss_home()))
    if isinstance(value, str) and PurePath(value).is_relative_to(home):
        return "<home>/" + PurePath(value).relative_to(home).as_posix()
    return value


def options_table() -> str:
    """The ``run_agent`` / ``run_parallel`` ``options`` keys: key, type, meaning."""
    rows = ["| Option | Type | Meaning |", "|---|---|---|"]
    for key, expected in OPTION_TYPES.items():
        doc = OPTION_DOCS.get(key) or SETTING_DOCS[key]
        rows.append(f"| `{key}` | `{type_name(expected)}` | {doc} |")
    return "\n".join(rows)


def commands_table() -> str:
    """The bundled commands, the private package's left out: name, script (relative to
    ``src/kiss``) and the first sentence of ``description()``."""
    package = (REPO_ROOT / "src" / "kiss").resolve()
    rows = ["| Command | Script | Description |", "|---|---|---|"]
    for name, script in sorted(bundled_commands(private=False).items()):
        try:
            text = sea_description(load_sea(script))
        except Exception as exc:  # a broken bundled script is a lint finding, not a docs crash
            text = f"(broken: {exc})"
        first = re.split(r"(?<=[.!?])\s", text.strip().split("\n")[0], maxsplit=1)[0].replace(
            "|", "\\|"
        )
        rel = script.resolve()
        if rel.is_relative_to(package):
            rel = rel.relative_to(package)
        rows.append(f"| `/{name}` | `{rel.as_posix()}` | {first} |")
    return "\n".join(rows)


TABLES = {
    "precedence": precedence_block,
    "settings": settings_table,
    "bases": bases_table,
    "channel": channel_table,
    "options": options_table,
    "commands": commands_table,
}
"""Block name -> renderer."""


def render(text: str, tables: dict[str, str] | None = None) -> str:
    """Return *text* with every ``sea-docs`` block regenerated.

    Args:
        text: A Markdown page.
        tables: ``block name -> rendered table``, filled as blocks are
            met; the pages of one :func:`run` share a dict so each
            table is rendered once (``commands`` executes every bundled
            SEA).  ``None`` renders this page on its own.

    Raises:
        KeyError: a block names an unknown table.
        PageError: an opening marker has no closing one before the next
            opening marker or the end of *text*: what follows it is not
            known to be a generated table.
    """
    rendered = {} if tables is None else tables
    for opening in re.finditer(_OPENING, text):
        if not BLOCK.match(text, opening.start()):
            line = text.count("\n", 0, opening.start()) + 1
            raise PageError(f"line {line}: this sea-docs block has no closing marker")
    return BLOCK.sub(functools.partial(_replace_block, rendered), text)


def _replace_block(tables: dict[str, str], match: re.Match[str]) -> str:
    """Return the block *match* with its table from *tables*, rendered on first use."""
    name = match.group(2)
    if name not in tables:
        tables[name] = TABLES[name]()
    return f"{match.group(1)}{tables[name]}\n{match.group(4)}"


def update_file(path: Path, check: bool, tables: dict[str, str]) -> bool:
    """Regenerate the blocks of *path*; return whether it was (or would be) changed.

    Args:
        path: A Markdown page with ``sea-docs`` blocks.
        check: ``True`` only compares, ``False`` writes the page, swapped
            in whole (:func:`publish_rewrite`): a write cut short leaves
            the page as it was, not truncated.
        tables: The rendered-table memo shared across pages (:func:`render`).

    Raises:
        PageError: A block is not closed (:func:`render`), or the page
            was saved, removed or replaced while its tables were
            rendered (which runs every bundled SEA) or the new page
            staged (:func:`publish_rewrite`): writing the page as read
            before would undo that.  The page is left as it is.
    """
    original = read_original(path)
    # As ``Path.read_text`` reads it: every line ending is a ``\n``.
    old = original.data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    new = render(old, tables)
    if new != old and not check:
        try:
            publish_rewrite(original, new.encode("utf-8"))
        except RewriteConflictError as exc:
            raise PageError(f"{exc} while its tables were rendered; run again") from exc
    return new != old


PUBLISH_LOCK_SECONDS = 30.0
"""How long a rewrite waits for another ``sea`` command that is publishing one
(:func:`publish_rewrite`)."""

_READ_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_BINARY", 0)
    | getattr(os, "O_NONBLOCK", 0)  # a named pipe nobody writes to opens at once
    | getattr(os, "O_NOFOLLOW", 0)  # a link put where the file was is not the file
)


class RewriteConflictError(Exception):
    """Why a rewrite was not published (:func:`publish_rewrite`): the start of a message."""


class _PublishedError(Exception):
    """The file already holds the rewrite: nothing is swapped in (:func:`publish_rewrite`)."""


class Original(NamedTuple):
    """A regular file as it was read to be rewritten in place (:func:`read_original`)."""

    path: Path
    """Where the file is: a link to it was followed once, when the file was read."""
    identity: tuple[int, int, int]
    """Its device, inode and mode."""
    data: bytes


def read_original(path: Path) -> Original:
    """Return the file *path* names as it is now, to be rewritten by :func:`publish_rewrite`.

    A link is followed here and nowhere later: the file that was read
    is the one checked and replaced, wherever the link points by then.

    Raises:
        OSError: The file cannot be read, or (``EINVAL``) is a pipe, a
            device or a folder.
    """
    return _read(Path(os.path.realpath(path)))


def _read(real: Path) -> Original:
    """Return the regular file at *real* itself, opened without waiting and examined as
    opened."""
    with open(os.open(real, _READ_FLAGS), "rb") as file:
        status = os.fstat(file.fileno())
        if not stat.S_ISREG(status.st_mode):
            raise OSError(errno.EINVAL, "not a regular file", str(real))
        return Original(real, (status.st_dev, status.st_ino, status.st_mode), file.read())


def publish_rewrite(original: Original, data: bytes) -> None:
    """Replace the file read as *original* with *data*, swapped in whole
    (:func:`kiss.core.utils.atomic_write_bytes`), unless it is no longer that file.

    The file is read again before *data* is staged and right before the
    swap (:func:`_refuse_a_changed_file`), both under a lock that every
    ``sea`` command publishing a rewrite takes: of two that rewrite one
    file, the second reads what the first published.  A file that
    already holds *data* is left as it is, its mode included.  A program
    that takes no such lock (an editor) can still save between the last
    read and the swap, and is replaced.

    Raises:
        RewriteConflictError: The file was saved, removed or replaced, or its
            mode changed, since it was read; or another command held the
            lock for :data:`PUBLISH_LOCK_SECONDS`.  The file is left as
            it is.
    """
    guard = functools.partial(_refuse_a_changed_file, original, data)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(
                exclusive_file_lock(kiss_home() / "sea-publish.lock", timeout=PUBLISH_LOCK_SECONDS)
            )
        except TimeoutError as exc:
            raise RewriteConflictError("locked by another sea command") from exc
        with contextlib.suppress(_PublishedError):
            guard()  # before staging too: a file removed with its folder has none to stage in
            atomic_write_bytes(original.path, data, follow_symlink=False, guard=guard)


def _refuse_a_changed_file(original: Original, data: bytes) -> None:
    """Raise unless the file is still as it was read: :class:`_PublishedError` when it holds *data*
    by now, :class:`RewriteConflictError` when it is anything else.

    The guard of the swap (:func:`kiss.core.utils.atomic_write_bytes`): called with *data*
    staged, right before it replaces the file.
    """
    try:
        current: Original | None = _read(original.path)
    except OSError:
        current = None
    if current is not None and current.data == data:
        raise _PublishedError
    if current != original:
        raise RewriteConflictError("saved or removed")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach the ``sea docs`` arguments to *parser*."""
    parser.add_argument("files", nargs="*", help="pages to regenerate; default: the bundled docs")
    parser.add_argument(
        "--check", action="store_true", help="report stale blocks instead of rewriting them"
    )


def run(args: argparse.Namespace) -> int:
    """Execute ``sea docs`` with parsed *args* (:func:`add_arguments`).

    Returns:
        ``0`` when every page is up to date (after writing), ``1`` when
        ``--check`` found stale blocks, a page named on the command
        line does not exist (each is reported as ``missing: <path>``)
        or a page was left as it is (``error: <path>: <why>``, a
        :class:`PageError`).
    """
    if args.files:
        files = [Path(f) for f in args.files]
    else:  # an installed package lacks the website: skip the default pages it does not have
        files = [path for path in (REPO_ROOT / rel for rel in GENERATED_FILES) if path.exists()]
    missing = [path for path in files if not path.exists()]
    for path in missing:
        print(f"missing: {path}")
    tables: dict[str, str] = {}
    failed = bool(missing)
    for path in files:
        if path in missing:
            continue
        try:
            stale = update_file(path, args.check, tables)
        except PageError as exc:
            print(f"error: {path}: {exc}")
            failed = True
            continue
        if stale:
            print(("stale: " if args.check else "updated: ") + str(path))
            failed = failed or args.check
    return int(failed)
