# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Installed extensions and plugins, and what the agent takes from each.

A *package* is a Gemini CLI extension (a folder with
``gemini-extension.json``, installed as ``$KISS_HOME/extensions/<name>/``)
or a Claude Code plugin (a folder in the plugin layout, its
``.claude-plugin/plugin.json`` optional, installed as
``$KISS_HOME/plugins/<name>/``).  The agent takes two things from a
package, each through a mechanism it has already:

* **Instructions** — its skills, commands, sub-agents and (an
  extension's) context file become skills of the ``skill`` tool
  (:func:`package_skills`), named ``<package>:<part>``, the context
  ``<package>``; :func:`load_part` is what the tool returns for one
  that is no ``SKILL.md`` skill.
* **MCP servers** — started with the user's own
  (:func:`package_servers`).  A package's server does not inherit the
  daemon's environment, which holds the user's API keys: it gets the
  few variables every program needs (``HOME``, ``PATH``), the
  package's settings (its ``.env``) and what its definition names.

Hooks, LSP servers, themes and the like are not used
(:attr:`Package.unused` names them).  Only the two folders above are
read: what another client installed (``~/.gemini/extensions``,
``~/.claude/plugins``) never passed Sorcar's check, and a package can
start programs.

Every agent start reads the installed packages.  So reading one is
bounded — :data:`_MAX_PARTS` definitions of at most
:data:`_MAX_FILE_BYTES` each, found among :data:`_MAX_ENTRIES` folder
entries :data:`_MAX_DEPTH` folders deep, :data:`_MAX_SERVERS` servers,
the definitions parsed for :data:`_MAX_STEPS` steps, the server files
for as many and the servers' variables written out for as many — and
nothing in a package folder is an error there: a file that is
missing, of another type or written to deceive defines nothing, and a
folder that is no package is skipped.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import logging
import os
import re
import shlex
import stat
import tomllib
from collections import ChainMap
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path, PurePath
from typing import Any, NamedTuple

from kiss.agents.sorcar import project_files
from kiss.agents.sorcar.mcp_servers import MCPServerConfig, _parse_server_entry
from kiss.agents.sorcar.skills import (
    _MAX_DESCRIPTION,
    _PARSED_CHARS_PER_STEP,
    ReadBudget,
    Skill,
    _description,
    _entry_name,
    _read_regular_file,
    _skill_content,
    _sorted_entries,
    collapse_whitespace,
    parse_frontmatter,
)
from kiss.core.config import machine_home
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.processes import child_environ

logger = logging.getLogger(__name__)

KINDS = ("extension", "plugin")
INSTALL_RECORD = ".kiss-install.json"
SETTINGS_FILE = ".env"
#: ``fullmatch``: a usable package name (it names the install folder and
#: comes before the ``:`` of the package's skills).
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")

_MAX_PARTS = 500  #: the definitions read of one package
_MAX_ENTRIES = 10_000  #: the folder entries read of one package: the files an installed one has
_MAX_FILE_BYTES = 1024 * 1024  #: a larger file defines nothing
_MAX_DEPTH = 8  #: the folders, one inside the other, read for commands and sub-agents
_MAX_SERVERS = 50  #: the MCP servers taken from one package
#: The steps reading the definitions of one package's parts may take,
#: as many its server files, and as many writing out the variables of
#: its servers and following the paths they name
#: (:class:`~kiss.agents.sorcar.skills.ReadBudget`): at the parsers'
#: slowest, 14 microseconds a step, a second and a half.  Of 300
#: published packages the largest takes 31,000 (177 skills, 150,000
#: characters of frontmatter), every other less than 7,000.
_MAX_STEPS = 100_000
_TEXT_CHARS_PER_STEP = 512  #: the characters of a Markdown text that one step pays for
#: How long a task waits for a delete that is looking for its package, and an install to
#: put its package in place (:func:`packages_lock`).
LOCK_SECONDS = 5.0

_FOLDERS = {"extension": "extensions", "plugin": "plugins"}
#: Where a package's manifest is, relative to its folder; the first found is read.
MANIFESTS = {
    "extension": ("gemini-extension.json",),
    "plugin": (".claude-plugin/plugin.json", "plugin.json"),
}
_ROOT_VARIABLE = {"extension": "extensionPath", "plugin": "CLAUDE_PLUGIN_ROOT"}
_WORK_DIR_VARIABLE = {"extension": "workspacePath", "plugin": "CLAUDE_PROJECT_DIR"}

#: What Sorcar does not use of a package: the words for it, then the
#: files and the manifest keys (a plugin's also under ``experimental``)
#: that show the package has some.
_UNUSED: dict[str, tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]] = {
    "extension": (
        ("hooks", ("hooks/hooks.json",), ()),
        ("policies", ("policies",), ()),
        ("themes", (), ("themes",)),
        ("tool exclusions", (), ("excludeTools",)),
        ("settings prompts", (), ("settings",)),
    ),
    "plugin": (
        ("hooks", ("hooks/hooks.json",), ("hooks",)),
        ("LSP servers", (".lsp.json",), ("lspServers",)),
        ("output styles", ("output-styles",), ("outputStyles",)),
        ("monitors", ("monitors",), ("monitors",)),
        ("themes", ("themes",), ("themes",)),
        ("workflows", ("workflows",), ("workflows",)),
        ("programs in bin", ("bin",), ()),
        ("settings prompts", (), ("userConfig",)),
    ),
}
_BUNDLE_SUFFIXES = (".mcpb", ".dxt")

#: A variable reference: ``${...}`` (group 1) or ``$NAME`` (group 2).
_REFERENCE = re.compile(r"\$\{([^{}]*)\}|\$([A-Za-z_]\w*)", re.ASCII)
_ENV_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
#: A character no part name holds (Gemini CLI's rule for a command's name).
_UNSAFE_IN_NAME = re.compile(r"[^A-Za-z0-9_.-]")
#: A word of a command line that reads the same unquoted: what
#: ``shlex.quote`` leaves bare, and a variable reference.
_BARE_WORD = re.compile(r"[\w@%+=:,./${}-]+", re.ASCII)
#: Where the path that a string of a server's definition names may end
#: before the string does: where a variable begins that nothing has
#: set, at the colon of a list of paths, at a quote, and with the
#: shell's word.
_ENDS = tuple(re.compile(end) for end in (r"\$", ":", "[\"'`]", "[\\s\"'`;&|<>]"))
#: The most characters of a path: no system opens a longer one.
_MAX_PATH_CHARS = 4096
#: The symbolic links on the way of one path: Linux follows as many and refuses a path of more.
_MAX_LINKS = 40
#: What stands between the names of a path: ``/``, and on Windows ``\`` as well.
_SEPARATORS = re.compile(f"[{re.escape(os.sep + (os.altsep or ''))}]")
_BLANK = re.compile(r"\s")
#: The keys of a server's entry that say which of its tools the agent
#: gets: what they hold is not handed to the server.
_TOOL_FILTERS = ("includeTools", "excludeTools")


class PackageError(Exception):
    """A folder is no usable package; ``str(error)`` is one sentence for the user."""


@dataclass(frozen=True)
class Server:
    """An MCP server a package defines.

    Attributes:
        name: The server's name in the package.
        transport: ``"stdio"``, ``"http"`` or ``"sse"``.
        line: What it runs or connects to, as the package writes it
            (variables not substituted): the command and its arguments
            as one shell line for stdio, the URL for http and sse.
        entry: The definition as an entry of Sorcar's ``mcpServers``
            files (``command``, ``args``, ``env``, ``cwd``, ``url``,
            ``type``, ``headers``, ``includeTools``, ``excludeTools``),
            variables not substituted.
        variables: The environment variables the definition names
            (in its command, arguments, ``env`` values, ``cwd``, URL
            or headers), sorted, each once: what is looked up in the
            package's ``.env`` and then in the daemon's environment
            when the server is started.  The package's own variables
            (``extensionPath``, ``CLAUDE_PLUGIN_ROOT``) are none of
            them; a plugin's ``${user_config.KEY}`` is ``KEY``.
    """

    name: str
    transport: str
    line: str
    entry: dict[str, Any]
    variables: tuple[str, ...] = ()


@dataclass(frozen=True)
class Package:
    """An extension or a plugin, as its folder defines it.

    Attributes:
        kind: ``"extension"`` or ``"plugin"``.
        name: The manifest's name; the install folder is named after it.
        root: The package's folder.
        description: One line, ``""`` when the manifest has none.
        version: ``""`` when the manifest has none.
        skills: Its skills, commands, sub-agents and context, as the
            ``skill`` tool gets them.
        servers: Its MCP servers.
        unused: What it holds that Sorcar does not use, as words for a
            sentence (``"hooks"``, ``"LSP servers"``).
    """

    kind: str
    name: str
    root: Path
    description: str
    version: str
    skills: tuple[Skill, ...]
    servers: tuple[Server, ...]
    unused: tuple[str, ...]


class _Manifest(NamedTuple):
    """A package's folder and manifest, before anything else of it is read."""

    kind: str
    name: str
    root: Path
    path: Path  #: the manifest file (of a plugin without one: where it would be)
    data: dict[str, Any]  #: the manifest; empty for a plugin without one


class _Definition(NamedTuple):
    """Where a skill, command or sub-agent of a package is defined."""

    part: str  #: ``"skill"``, ``"command"`` or ``"agent"``
    name: str  #: its name inside the package
    path: Path  #: the file that defines it; the manifest for a command written out there
    description: Any = None  #: what a plugin manifest's ``commands`` map says of it
    text: str | None = None  #: its text, when the manifest writes it out


def packages_dir(kind: str) -> Path:
    """Return the folder the packages of *kind* are installed in.

    Args:
        kind: ``"extension"`` or ``"plugin"``.

    Returns:
        ``$KISS_HOME/extensions`` or ``$KISS_HOME/plugins``.
    """
    return machine_home() / _FOLDERS[kind]


def packages_lock(kind: str) -> Path:
    """Return the lock file of the folder the packages of *kind* are installed in.

    Whoever takes a package out of that folder holds it from looking
    the package up to moving it (a delete), and so does whoever makes
    in a package what its definitions call for (a plugin's data
    folder), from reading them again to making it: what is made is in
    the package that was read, not in one installed under its name
    since.  An install holds it for the one rename that puts its
    package in place: a folder that is not there reads as a plugin
    without a manifest, so who reads a plugin again under the lock
    finds no package of the name, or the new one whole.

    Args:
        kind: ``"extension"`` or ``"plugin"``.

    Returns:
        ``$KISS_HOME/extensions.lock`` or ``$KISS_HOME/plugins.lock``,
        for :func:`~kiss.core.file_lock.exclusive_file_lock`.
    """
    return Path(f"{packages_dir(kind)}.lock")


def _is_part_file(path: Path) -> bool:
    """Whether *path* is a regular file of at most :data:`_MAX_FILE_BYTES`."""
    try:
        status = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(status.st_mode) and status.st_size <= _MAX_FILE_BYTES


def _read_text(path: Path) -> str | None:
    """Return the UTF-8 text of the file *path*; ``None`` when it is no part file or no text.

    The bound of :data:`_MAX_FILE_BYTES` is kept by the read itself, so a
    file replaced by a larger one after a look at its size is none too.

    Nor is there a text where a symbolic link is on the way to the
    file and another user can write where it leads
    (:func:`project_files.others_write_by_link
    <kiss.agents.sorcar.project_files.others_write_by_link>`): they
    would name the programs and write the settings of the caller's
    tasks.  Asked once the file was read, so the answer holds for what
    the reading took: of a folder that is handed on meanwhile too.
    """
    try:
        text = _read_regular_file(path, limit=_MAX_FILE_BYTES)
    except (OSError, UnicodeDecodeError):
        return None
    if project_files.others_write_by_link(path):
        led = project_files.OTHERS_WRITE.format(folder=project_files.LINKED)
        logger.debug("nothing is read from %s: %s", path, led)
        return None
    return text


def _read_parsed(path: Path, budget: ReadBudget) -> str | None:
    """Return the text of the TOML or JSON file *path*, its parsing paid from *budget*.

    A step pays for :data:`~kiss.agents.sorcar.skills._PARSED_CHARS_PER_STEP`
    characters.  ``None`` when the file has no text (:func:`_read_text`)
    or needs more steps than the budget has left.
    """
    text = _read_text(path)
    if text is not None:
        budget.steps -= len(text) // _PARSED_CHARS_PER_STEP
    return text if budget.steps >= 0 else None


def _load_json(path: Path, budget: ReadBudget | None = None) -> Any:
    """Return the JSON value of the file *path*, parsed on *budget* if any; ``None`` for none."""
    text = _read_text(path) if budget is None else _read_parsed(path, budget)
    try:
        return None if text is None else json.loads(text)
    except (ValueError, RecursionError):
        return None


def _listed(value: Any) -> list[Any]:
    """Return the items of a manifest key that takes one value or a list of them."""
    return value if isinstance(value, list) else [value]


def _is_path(text: str) -> bool:
    """Whether the file system takes *text* as a path: it holds no NUL and no lone surrogate.

    JSON writes both as escapes (``\\u0000``, ``\\ud800``), and a
    file-system call raises ``ValueError`` for either.
    """
    try:
        return b"\0" not in os.fsencode(text)
    except UnicodeEncodeError:
        return False


def _declared(root: Path, value: Any) -> list[Path]:
    """Return the paths inside *root* that a manifest key names (one path or a list).

    A manifest writes a path relative to its package (``./extra/a.md``).
    One that has a drive or a root (on Windows ``\\Users`` and ``D:x``
    too, which are not absolute but lead out of *root*), climbs out
    with ``..`` or is none the file system takes (:func:`_is_path`)
    names nothing, and no key names more than :data:`_MAX_PARTS`.
    """
    return [
        root / item
        for item in _listed(value)[:_MAX_PARTS]
        if isinstance(item, str) and item and _is_path(item)
        and not PurePath(item).anchor and ".." not in PurePath(item).parts
    ]


def _read_manifest(kind: str, root: Path, name: str = "") -> _Manifest:
    """Read the manifest of the *kind* package in the folder *root*.

    Args:
        kind: ``"extension"`` or ``"plugin"``.
        root: The package's folder.
        name: The name of a plugin whose manifest gives none; the
            folder's name when empty.

    Raises:
        PackageError: The folder has no ``gemini-extension.json`` (an
            extension must), its manifest is not a JSON object or
            gives an extension no name, or the name cannot name a
            folder (:data:`NAME_RE`).
    """
    path = next(filter(os.path.lexists, (root / file for file in MANIFESTS[kind])), None)
    if path is None and kind == "extension":
        raise PackageError(
            "The folder has no gemini-extension.json, so it is not a Gemini CLI extension."
        )
    data = {} if path is None else _load_json(path)
    if not isinstance(data, dict):
        raise PackageError(f"The {kind}'s manifest is not a JSON object of at most 1 MiB.")
    declared = data.get("name")
    if isinstance(declared, str) and declared:
        name = declared
    elif kind == "extension":
        raise PackageError("gemini-extension.json gives the extension no name.")
    name = name or root.name
    if not NAME_RE.fullmatch(name):
        raise PackageError(
            f"The {kind}'s name {name[:80]!r} cannot name its folder: a name is at most 64 "
            "letters, digits, '.', '_' and '-', the first a letter or a digit."
        )
    return _Manifest(kind, name, root, path or root / MANIFESTS[kind][0], data)


def _part_name(*segments: str) -> str:
    """Return the part name of the path *segments*: joined by ``:``, each unsafe character ``_``."""
    return ":".join(_UNSAFE_IN_NAME.sub("_", segment) for segment in segments)


def _entries(folder: Path, budget: Iterator[None]) -> Iterator[os.DirEntry[str]]:
    """Return the entries of *folder* in name order, as far as its package's *budget* goes.

    Each entry read takes one of the budget, which all the folders of a
    package share: whatever they hold or link to, reading the package
    ends.  A folder that cannot be listed has no entries.
    """
    try:
        with os.scandir(folder) as found:
            return iter(sorted((entry for entry, _ in zip(found, budget)), key=_entry_name))
    except OSError:
        return iter(())


def _below(
    part: str, folder: Path, suffix: str, budget: Iterator[None], depth: int = _MAX_DEPTH,
) -> Iterator[_Definition]:
    """Yield a *part* for each *suffix* file below *folder*, named by its path there.

    ``commands/git/commit.md`` is the command ``git:commit``.  Entries
    are read in name order, *depth* folders deep; a symbolic link to a
    folder is not followed (it may lead back into the walk).
    """
    pending: list[tuple[tuple[str, ...], Iterator[os.DirEntry[str]]]] = [
        ((), _entries(folder, budget)),
    ]
    while pending:
        segments, entries = pending[-1]
        entry = next(entries, None)
        if entry is None:
            pending.pop()
        elif entry.is_dir(follow_symlinks=False):
            if len(pending) < depth:
                pending.append(((*segments, entry.name), _entries(Path(entry.path), budget)))
        else:
            stem, extension = os.path.splitext(entry.name)
            if extension == suffix:
                yield _Definition(part, _part_name(*segments, stem), Path(entry.path))


def _at(part: str, path: Path, suffix: str, budget: Iterator[None]) -> Iterator[_Definition]:
    """Yield the *part* the declared file *path* is, or those below the folder it is."""
    if os.path.isdir(path):  # not ``Path.is_dir``: before Python 3.14 it raises PermissionError
        yield from _below(part, path, suffix, budget)
    else:
        yield _Definition(part, _part_name(path.stem), path)


def _skills_in(folder: Path, budget: Iterator[None]) -> Iterator[_Definition]:
    """Yield a skill for each folder directly inside *folder* (``<name>/SKILL.md``)."""
    for entry in _entries(folder, budget):
        yield _Definition("skill", _part_name(entry.name), Path(entry.path) / "SKILL.md")


def _mapped_commands(manifest: _Manifest) -> Iterator[_Definition]:
    """Yield the commands of a plugin manifest whose ``commands`` is a map; none of any other.

    Each entry is under the command's name; it names the command's file
    (``source``) or writes its text out (``content``), and may describe
    it (``description``).
    """
    commands = manifest.data.get("commands")
    for key, entry in commands.items() if isinstance(commands, dict) else ():
        if not key or not isinstance(entry, dict):
            continue
        name, description, content = _part_name(key), entry.get("description"), entry.get("content")
        sources = _declared(manifest.root, entry.get("source"))
        if sources:
            yield _Definition("command", name, sources[0], description)
        elif isinstance(content, str):
            yield _Definition("command", name, manifest.path, description, content)


def _definitions(manifest: _Manifest) -> Iterator[_Definition]:
    """Yield where the parts of *manifest*'s package are defined, the winner of a name first.

    Skills, then commands, then sub-agents.  An extension has them in
    ``skills/<name>/SKILL.md``, ``commands/**/*.toml`` and
    ``agents/*.md`` (a file whose name starts with ``_`` is none).  A
    plugin has them in ``skills/<name>/SKILL.md``, ``commands/**/*.md``
    and ``agents/**/*.md``; its manifest may add skill folders
    (``skills``: a skill's folder, or a folder of them) and replace the
    other two (``commands``, ``agents``), and a plugin with neither
    ``skills/`` nor the key is one skill when ``SKILL.md`` is at its
    root.  All told, :data:`_MAX_ENTRIES` folder entries are read.
    """
    kind, name, root, _, data = manifest
    budget = itertools.repeat(None, _MAX_ENTRIES)
    yield from _skills_in(root / "skills", budget)
    if kind == "extension":
        yield from _below("command", root / "commands", ".toml", budget)
        for agent in _below("agent", root / "agents", ".md", budget, depth=1):
            if not agent.name.startswith("_"):
                yield agent
        return
    for folder in _declared(root, data.get("skills")):
        if _is_part_file(folder / "SKILL.md"):
            own = name if folder == root else _part_name(folder.name)
            yield _Definition("skill", own, folder / "SKILL.md")
        else:
            yield from _skills_in(folder, budget)
    if "skills" not in data and not os.path.lexists(root / "skills"):
        yield _Definition("skill", name, root / "SKILL.md")
    commands, agents = data.get("commands"), data.get("agents")
    if commands is None:
        yield from _below("command", root / "commands", ".md", budget)
    elif isinstance(commands, dict):
        yield from _mapped_commands(manifest)
    else:
        for path in _declared(root, commands):
            yield from _at("command", path, ".md", budget)
    if agents is None:
        yield from _below("agent", root / "agents", ".md", budget)
    else:
        for path in _declared(root, agents):
            yield from _at("agent", path, ".md", budget)


def _read_definition(path: Path, budget: ReadBudget) -> tuple[Any, str] | None:
    """Return ``(description, text)`` as the definition file *path* writes them.

    A ``.toml`` file is a Gemini CLI command (``description`` and
    ``prompt``); any other is Markdown, its description in the
    frontmatter.  Reading takes steps of *budget*: those of the TOML
    (:func:`_read_parsed`) or of the frontmatter block, and one for
    each :data:`_TEXT_CHARS_PER_STEP` characters of a Markdown text.

    Returns:
        The pair, the description as written (any type, ``None`` for
        none); ``None`` when *path* is no part file, defines nothing, or
        is reached through a link into a place another user can write
        (as :func:`_read_text` has it, asked once the file was read).
    """
    if path.suffix != ".toml":
        parsed = parse_frontmatter(path, budget, limit=_MAX_FILE_BYTES)
        if parsed is None or project_files.others_write_by_link(path):
            return None
        budget.steps -= len(parsed[1]) // _TEXT_CHARS_PER_STEP
        return parsed[0].get("description"), parsed[1]
    try:
        command = tomllib.loads(_read_parsed(path, budget) or "")
    except (ValueError, RecursionError):
        return None
    prompt = command.get("prompt")
    return (command.get("description"), prompt) if isinstance(prompt, str) else None


def _one_line(value: Any) -> str:
    """Return the manifest string *value* as one line of a bounded length; ``""`` for any other."""
    return collapse_whitespace(value)[:_MAX_DESCRIPTION] if isinstance(value, str) else ""


def _context_files(manifest: _Manifest) -> list[Path]:
    """Return the context files an extension has: its ``contextFileName``, one name or a list.

    ``GEMINI.md`` when the manifest gives no name; a plugin has none.
    A file named twice is one file.
    """
    if manifest.kind != "extension":
        return []
    names = manifest.data.get("contextFileName")
    if not isinstance(names, list):
        names = names or "GEMINI.md"
    paths = dict.fromkeys(_declared(manifest.root, names))
    return [path for path in paths if _is_part_file(path)]


def _chosen(manifest: _Manifest) -> Iterator[tuple[_Definition, str, str]]:
    """Yield each part of *manifest*'s package: its definition, description and text.

    Of two definitions with one name the first of :func:`_definitions`
    that has a text and a description (as written, else the first
    paragraph of the text) is the part.  Their files are read for
    :data:`_MAX_STEPS` steps: the definition that needs more is none,
    nor is any after it.
    """
    chosen: set[str] = set()
    budget = ReadBudget(_MAX_STEPS)
    for definition in itertools.islice(_definitions(manifest), _MAX_PARTS):
        if definition.name in chosen:
            continue
        text = definition.text
        read = _read_definition(definition.path, budget) if text is None else (None, text)
        if budget.steps < 0:
            logger.debug(
                "the %s %s takes too long to read: no part from %s on",
                manifest.kind, manifest.name, definition.path,
            )
            return
        if read is None:
            continue
        description = _description(definition.description or read[0], read[1])
        if description:
            chosen.add(definition.name)
            yield definition, description, read[1]


def _parts(manifest: _Manifest) -> tuple[Skill, ...]:
    """Return what the ``skill`` tool gets from *manifest*'s package.

    Its skills, commands and sub-agents (:func:`_chosen`), each
    ``<package>:<name>``.  Then an extension's context, the skill
    ``<package>``, described by the manifest, where a context file of
    it is loaded: one that a link leads to where another user can
    write is not (:func:`_read_text`).
    """
    kind, name, root, _, data = manifest
    parts = {
        f"{name}:{definition.name}": Skill(
            f"{name}:{definition.name}", description, str(definition.path), kind,
            definition.part, str(root),
        )
        for definition, description, _ in _chosen(manifest)
    }
    context = [
        path for path in _context_files(manifest)
        if not project_files.others_write_by_link(path)
    ]
    if context:
        description = _one_line(data.get("description")) or f"Instructions of the {kind} {name}."
        parts[name] = Skill(name, description, str(context[0]), kind, "context", str(root))
    return tuple(parts.values())


def _command_line(words: Iterable[str]) -> str:
    """Return *words* as one shell line, each quoted where it must be, variable references bare."""
    return " ".join(word if _BARE_WORD.fullmatch(word) else shlex.quote(word) for word in words)


def _server(kind: str, name: str, raw: Any) -> Server | None:
    """Return the MCP server the package entry *raw* defines; ``None`` when Sorcar can run none.

    An extension writes Gemini CLI's keys: ``httpUrl`` is a streamable
    HTTP server's ``url``, a ``url`` without ``type`` an SSE server's,
    and ``trust`` is not for a package to say.  What stays is what an
    entry of Sorcar's own files holds, each value of the type it has
    there.
    """
    if not isinstance(raw, dict):
        return None
    entry = dict(raw)
    if kind == "extension":
        if entry.get("httpUrl"):
            entry.update(url=entry["httpUrl"], type="http")
        elif entry.get("url") and not entry.get("type"):
            entry["type"] = "sse"
    try:
        config = _parse_server_entry(name, entry)
    except RecursionError:  # a value nested deeper than ``str`` writes out
        config = None
    if config is None:
        return None
    entry = config.to_json()
    line = config.url
    if config.transport == "stdio":
        line = _command_line((config.command, *config.args))
        if isinstance(raw.get("cwd"), str) and raw["cwd"]:
            entry["cwd"] = raw["cwd"]
    read: dict[str, bool] = {}
    handed = {key: value for key, value in entry.items() if key not in _TOOL_FILTERS}
    _expand_entry(handed, _expander(kind, Path(), "", {}, read, ReadBudget(_MAX_STEPS)))
    return Server(name, config.transport, line, entry, tuple(sorted(read)))


def _mcp_file(path: Path, budget: ReadBudget) -> Any:
    """Return the servers a ``.mcp.json``-style file holds: its ``mcpServers``, else all of it."""
    data = _load_json(path, budget)
    wrapped = data.get("mcpServers") if isinstance(data, dict) else None
    return wrapped if isinstance(wrapped, dict) else data


def _servers(manifest: _Manifest) -> tuple[Server, ...]:
    """Return the MCP servers of *manifest*'s package.

    An extension defines them in its manifest's ``mcpServers``.  A
    plugin defines them in ``.mcp.json`` and in its manifest's
    ``mcpServers`` (a map, the path of a JSON file, or a list of
    both), a later definition of a name replacing an earlier one.
    At most :data:`_MAX_SERVERS` maps and files are read (an item of
    the list is one of either, a list in it neither), the files for
    :data:`_MAX_STEPS` steps (800,000 characters, all told), and as
    many servers taken.
    """
    kind, _, root, _, data = manifest
    maps: list[Any] = []
    budget = ReadBudget(_MAX_STEPS)
    if kind == "plugin":
        maps.append(_mcp_file(root / ".mcp.json", budget))
    for item in _listed(data.get("mcpServers"))[:_MAX_SERVERS]:
        if isinstance(item, str):
            maps.extend(
                _mcp_file(path, budget) for path in _declared(root, item) if path.suffix == ".json"
            )
        maps.append(item)
    entries: dict[str, Any] = {}
    for servers in maps:
        if isinstance(servers, dict):
            entries.update(servers)
    found = (_server(kind, name, raw) for name, raw in entries.items())
    return tuple(itertools.islice((server for server in found if server), _MAX_SERVERS))


def _unused(manifest: _Manifest) -> tuple[str, ...]:
    """Return the words for what *manifest*'s package holds that Sorcar does not use."""
    kind, _, root, _, data = manifest
    experimental = data.get("experimental")
    keys = {**experimental, **data} if isinstance(experimental, dict) else data
    words = [
        word for word, files, names in _UNUSED[kind]
        if any(keys.get(name) for name in names)
        or any(os.path.lexists(root / file) for file in files)
    ]
    if any(
        isinstance(item, str) and item.lower().endswith(_BUNDLE_SUFFIXES)
        for item in _listed(data.get("mcpServers"))
    ):
        words.append("MCP bundles")
    return tuple(words)


def _package(manifest: _Manifest) -> Package:
    """Return the package *manifest* is of.

    Raises:
        PackageError: A plugin's folder holds nothing Sorcar uses.
    """
    kind, name, root, _, data = manifest
    package = Package(
        kind, name, root, _one_line(data.get("description")), _one_line(data.get("version")),
        _parts(manifest), _servers(manifest), _unused(manifest),
    )
    if kind == "plugin" and not package.skills and not package.servers:
        only = f" (only {', '.join(package.unused)})" if package.unused else ""
        raise PackageError(
            f"The plugin {name} holds nothing Sorcar uses{only}: "
            "no skill, command, sub-agent or MCP server."
        )
    return package


def load_package(kind: str, root: Path, name: str = "") -> Package:
    """Read the package in the folder *root*, installed or staged.

    Args:
        kind: ``"extension"`` or ``"plugin"``.
        root: The package's folder.
        name: The name of a plugin whose manifest gives none (its
            marketplace entry's); the folder's name when empty.

    Returns:
        The package.

    Raises:
        PackageError: An extension has no ``gemini-extension.json``; a
            manifest is not a JSON object, or gives an extension no
            name; the name cannot name a folder (:data:`NAME_RE`); a
            plugin's folder holds nothing Sorcar uses.
    """
    return _package(_read_manifest(kind, root, name))


def _installed(kind: str) -> Iterator[_Manifest]:
    """Yield the manifest of each package installed in :func:`packages_dir`, by name.

    A folder there is a package when its manifest reads and names the
    folder: the installer names a folder after its package, and the
    name is how a package is found again (to delete it, to say where
    its settings file is).  So the staging folder of an install in
    progress is none: its name starts with ``.``, which no package's
    does (:data:`NAME_RE`), and so is a file, which holds nothing
    (nor a link that leads nowhere, or around in a loop).

    The installer makes folders, never links.  A folder that is a
    symbolic link, or that a link of :func:`packages_dir` leads to, is
    somebody's own doing, and where another user can write the place
    (:func:`project_files.others_write
    <kiss.agents.sorcar.project_files.others_write>`) it is none: they
    would write the skills and name the programs of the caller's
    tasks.  Its manifest is not read.  A package that is one is asked
    about again as each of its files is read (:func:`_read_text`).
    """
    store = packages_dir(kind)
    linked = store.is_symlink()
    for entry in _sorted_entries(store):
        if (linked or entry.is_symlink()) and project_files.others_write(entry.path):
            led = project_files.OTHERS_WRITE.format(folder=project_files.LINKED)
            logger.debug("no %s in %s: %s", kind, entry.path, led)
            continue
        if not os.path.isdir(entry.path):
            continue
        try:
            manifest = _read_manifest(kind, Path(entry.path), entry.name)
        except PackageError as error:
            logger.debug("no %s in %s: %s", kind, entry.path, error)
            continue
        if manifest.name == entry.name:
            yield manifest
        else:
            logger.debug("the %s %s is in a folder of another name", kind, manifest.name)


def installed_packages(kind: str) -> list[Package]:
    """Return the installed packages of *kind*, by name.

    Args:
        kind: ``"extension"`` or ``"plugin"``.

    Returns:
        The package of each folder of :func:`packages_dir` that is one
        and is named after it; any other folder is skipped.
    """
    packages = []
    for manifest in _installed(kind):
        try:
            packages.append(_package(manifest))
        except PackageError as error:
            logger.debug("no %s in %s: %s", kind, manifest.root, error)
    return packages


def package_skills() -> dict[str, Skill]:
    """Return every part of every installed package, by skill name.

    Returns:
        The skills, commands, sub-agents and contexts of the
        extensions, then those of the plugins over them.
    """
    return {
        skill.name: skill
        for kind in KINDS for manifest in _installed(kind) for skill in _parts(manifest)
    }


def _variables(kind: str, root: str | Path, work_dir: str) -> dict[str, str]:
    """Return the package variables of the *kind* package in *root*, by the name in ``${...}``.

    The work dir's variable stands for itself while *work_dir* is
    empty, the caller knowing none: a reference to it stays as written.
    """
    project = _WORK_DIR_VARIABLE[kind]
    variables = {
        _ROOT_VARIABLE[kind]: str(root),
        project: os.path.abspath(work_dir) if work_dir else f"${{{project}}}",
    }
    if kind == "extension":
        variables.update({"/": os.sep, "pathSeparator": os.sep})
    else:
        variables["CLAUDE_PLUGIN_DATA"] = os.path.join(root, ".data")
    return variables


def _resolve(
    variables: dict[str, str], values: Mapping[str, str] | None, kind: str,
    read: dict[str, bool], match: re.Match[str],
) -> str:
    """Return what the variable reference *match* stands for; itself when nothing says.

    A package variable stands for its value.  In a server definition
    (*values* given, see :func:`_values`) an environment variable —
    ``${NAME}``, ``${NAME:-default}``, an extension's ``$NAME``, a
    plugin's ``${user_config.NAME}`` — stands for its value there,
    else for the reference's default; *read* gets its name, and
    whether every reference to it found a value.
    """
    braced, bare = match.groups()
    if braced in variables:
        return variables[braced]
    if values is None or (bare and kind != "extension"):
        return match.group()
    name, has_default, default = (bare or braced).partition(":-")
    if kind == "plugin":
        name = name.removeprefix("user_config.")
    if not _ENV_NAME.fullmatch(name):
        return match.group()
    value = values.get(name, default if has_default else None)
    read[name] = value is not None and read.get(name, True)
    return match.group() if value is None else value


def substitute(skill: Skill, text: str, work_dir: str = "") -> str:
    """Return *text*, written in the package of *skill*, with the package variables written out.

    An extension's ``${extensionPath}``, ``${workspacePath}``, ``${/}``
    and ``${pathSeparator}``; a plugin's ``${CLAUDE_PLUGIN_ROOT}``,
    ``${CLAUDE_PLUGIN_DATA}``, ``${CLAUDE_PROJECT_DIR}`` and, in a
    skill, ``${CLAUDE_SKILL_DIR}``.  Anything else stays as written:
    the text goes to the model, which gets no environment variable.

    Args:
        skill: A part of an installed package.
        text: Text of that part.
        work_dir: The directory the agent works in; when empty, the
            work dir's variable stays as written.

    Returns:
        The text with the variables replaced by their values.
    """
    variables = _variables(skill.source, skill.root, work_dir)
    if skill.source == "plugin" and skill.part == "skill":
        variables["CLAUDE_SKILL_DIR"] = str(skill.directory)
    return _REFERENCE.sub(partial(_resolve, variables, None, skill.source, {}), text)


def _settings(root: Path) -> dict[str, str]:
    """Return the settings of the package in *root*: the ``KEY=VALUE`` lines of its ``.env``.

    A line may start with ``export`` and may quote its value; a quoted
    value ends at its closing quote, any other at a `` #`` comment.  A
    line of any other form (a comment, an empty one) sets nothing.
    """
    settings: dict[str, str] = {}
    for line in (_read_text(root / SETTINGS_FILE) or "").splitlines():
        key, equals, value = line.strip().removeprefix("export ").partition("=")
        key, value = key.strip(), value.strip()
        if equals and _ENV_NAME.fullmatch(key):
            closing = value.find(value[0], 1) if value[:1] in ("'", '"') else -1
            settings[key] = value[1:closing] if closing > 0 else value.partition(" #")[0].rstrip()
    return settings


def _values(kind: str, data: dict[str, Any], settings: dict[str, str]) -> ChainMap[str, str]:
    """Return where an environment variable of a *kind* package's server is looked up, in order.

    In the package's ``.env`` (*settings*), then in the daemon's
    environment, then, for a plugin, among the values its manifest
    (*data*) gives its options for when nothing sets them
    (``userConfig.<KEY>.default``): a string, a number or a flag as
    JSON writes it, a list of strings joined by commas.  The
    environment is copied (:func:`~kiss.core.processes.child_environ`,
    which a task that leaves its workspace meanwhile does not make
    fail): ``os.environ`` decodes a value each time it is asked for it,
    and a definition may name one variable a hundred thousand times.
    """
    options = data.get("userConfig") if kind == "plugin" else None
    defaults: dict[str, str] = {}
    for key, option in options.items() if isinstance(options, dict) else ():
        default = option.get("default") if isinstance(option, dict) else None
        if isinstance(default, list) and all(isinstance(item, str) for item in default):
            default = ",".join(default)
        elif isinstance(default, (bool, int, float)):
            default = json.dumps(default)
        if isinstance(default, str):
            defaults[key] = default
    return ChainMap(settings, child_environ(), defaults)


def _written_out(
    budget: ReadBudget, resolve: Callable[[re.Match[str]], str], match: re.Match[str],
) -> str:
    """Return what the variable reference *match* stands for (*resolve*), paid from *budget*.

    A step for every :data:`_PARSED_CHARS_PER_STEP` characters it
    stands for.  Once the budget is used up a reference is still
    looked up (*resolve* notes which variables a definition reads) but
    stays as written, so that a definition never grows past what the
    budget pays for: a default of a megabyte, referred to a thousand
    times, is not written out a thousand times.
    """
    value = resolve(match)
    if budget.steps < 0:
        return match.group()
    budget.steps -= len(value) // _PARSED_CHARS_PER_STEP
    return value


def _expander(
    kind: str, root: Path, work_dir: str, values: Mapping[str, str], read: dict[str, bool],
    budget: ReadBudget,
) -> Callable[[str], str]:
    """Return the function that writes out the variables of a server definition's string.

    What they stand for is paid from *budget* (:func:`_written_out`);
    *read* gets the name of each environment variable (:func:`_resolve`).
    """
    resolve = partial(_resolve, _variables(kind, root, work_dir), values, kind, read)
    return partial(_REFERENCE.sub, partial(_written_out, budget, resolve))


def _expand_entry(entry: dict[str, Any], expand: Callable[[str], str]) -> dict[str, Any]:
    """Return the server *entry* with every string of it expanded.

    An entry of :class:`Server` is flat: each value a string, a list
    of strings, a map of strings or a flag.
    """
    expanded: dict[str, Any] = {}
    for key, value in entry.items():
        if isinstance(value, str):
            value = expand(value)
        elif isinstance(value, list):
            value = [expand(item) for item in value]
        elif isinstance(value, dict):
            value = {name: expand(item) for name, item in value.items()}
        expanded[key] = value
    return expanded


def _configs(manifest: _Manifest, work_dir: str) -> Iterator[MCPServerConfig]:
    """Yield each MCP server of *manifest*'s installed package as the agent in *work_dir* runs it.

    The variables of its definition are written out, within the steps
    a package has (:data:`_MAX_STEPS`, one for every 8 characters a
    variable stands for): a server whose definition needs more is
    none, nor is any after it.  A stdio server does not inherit the
    daemon's environment: it gets the values of the package's ``.env``
    under its own ``env``, and runs in its ``cwd`` (taken from
    *work_dir* when relative), else in *work_dir*; its ``package`` is
    the package's folder, where its program is.  A plugin's also
    gets the plugin's variables, which Claude Code exports to it
    (``CLAUDE_PLUGIN_ROOT``, ``CLAUDE_PLUGIN_DATA``,
    ``CLAUDE_PROJECT_DIR``).
    """
    kind, name, root, _, data = manifest
    servers = _servers(manifest)
    if not servers:  # nothing to read the settings and the environment for
        return
    settings = _settings(root)
    budget = ReadBudget(_MAX_STEPS)
    expand = _expander(kind, root, work_dir, _values(kind, data, settings), {}, budget)
    exported = _variables(kind, root, work_dir) if kind == "plugin" else {}
    for server in servers:
        entry = _expand_entry(server.entry, expand)
        if budget.steps < 0:
            logger.debug(
                "the %s %s takes too long to write out: no server from %s on",
                kind, name, server.name,
            )
            return
        config = _parse_server_entry(server.name, entry)
        if config is None:  # a command that is empty once its variables are written out
            continue
        if config.transport == "stdio":
            config = replace(
                config, inherit_env=False, package=str(root),
                cwd=os.path.abspath(os.path.join(work_dir, entry.get("cwd", ""))),
                env=tuple({**exported, **settings, **dict(config.env)}.items()),
            )
        yield config


def _installed_configs(manifest: _Manifest, work_dir: str) -> list[MCPServerConfig]:
    """Return the MCP servers of *manifest*'s installed package; a plugin's get their data folder.

    Claude Code creates the folder (``CLAUDE_PLUGIN_DATA``) when it is
    first named.  The caller holds the lock a delete takes its package
    out under (:func:`packages_lock`) from the read of *manifest* on,
    so the folder is made in the plugin installed now, and that folder
    alone: a plugin that is gone is not made again (a folder that is
    no plugin, in the way of the next install of the name).  A folder
    that cannot be made leaves the servers without one.
    """
    configs = list(_configs(manifest, work_dir))
    folder = manifest.root / ".data"
    if manifest.kind == "plugin" and not os.path.lexists(folder) and any(
        config.transport == "stdio" for config in configs
    ):
        with contextlib.suppress(OSError):
            os.mkdir(folder)
    return configs


def package_servers(work_dir: str) -> dict[str, MCPServerConfig]:
    """Return every MCP server of every installed package, for ``load_mcp_servers``.

    The variables of each definition are written out: the package's
    own, and the environment variables it names, looked up in the
    package's ``.env``, then in the daemon's environment, then among
    the defaults a plugin's manifest gives its options
    (``userConfig.<KEY>.default``).  A stdio server is started without
    that environment, in *work_dir* unless its definition names a
    ``cwd``.  Writing the variables out is paid from the steps a
    package has (:data:`_MAX_STEPS`, one for every 8 characters a
    variable stands for): a server whose definition needs more is not
    returned, nor is any after it of its package.  The packages of a
    kind are read under one hold of the lock a delete takes its
    package out under (:func:`packages_lock`), so each server is of
    the package installed then, its settings too; a lock that stays
    held for :data:`LOCK_SECONDS` gives no server of the kind.

    Args:
        work_dir: The directory the agent works in.

    Returns:
        The servers by name: the extensions' by package name, then the
        plugins'; the first definition of a name is the server.
    """
    work_dir = os.path.abspath(work_dir)
    servers: dict[str, MCPServerConfig] = {}
    for kind in KINDS:
        try:
            with exclusive_file_lock(packages_lock(kind), timeout=LOCK_SECONDS):
                for manifest in _installed(kind):
                    for config in _installed_configs(manifest, work_dir):
                        servers.setdefault(config.name, config)
        except OSError as error:  # the lock stayed held, or cannot be made
            logger.debug("no %s servers: %s", kind, error)
    return servers


def _manifest_data(package: Package) -> dict[str, Any]:
    """Return the manifest of *package* as it is now; empty when it no longer reads."""
    try:
        return _read_manifest(package.kind, package.root, package.name).data
    except PackageError:  # rewritten since the package was read
        return {}


def _declared_settings(data: dict[str, Any]) -> list[str]:
    """Return the environment variables an extension's manifest *data* declares as ``settings``."""
    names = [
        setting.get("envVar")
        for setting in _listed(data.get("settings")) if isinstance(setting, dict)
    ]
    return [name for name in names if isinstance(name, str) and _ENV_NAME.fullmatch(name)]


def missing_variables(package: Package) -> list[str]:
    """Return the environment variables *package*'s servers need and nothing sets.

    A variable a server definition names is missing when it is set
    neither in the package's ``.env`` nor in the daemon's environment
    and has no default: the reference's own, or the one a plugin's
    manifest gives the option (``userConfig.<KEY>.default``).  A
    setting an extension declares (``settings[].envVar``) and no
    definition names reaches its stdio servers through the ``.env``
    only, so it is missing when the ``.env`` does not set it.

    Args:
        package: An installed or a staged package.

    Returns:
        The names, sorted.
    """
    if not package.servers:
        return []
    kind, root = package.kind, package.root
    settings = _settings(root)
    data = _manifest_data(package)
    read: dict[str, bool] = {}
    expand = _expander(kind, root, "", _values(kind, data, settings), read, ReadBudget(_MAX_STEPS))
    for server in package.servers:
        _expand_entry(server.entry, expand)
    if kind == "extension" and any(s.transport == "stdio" for s in package.servers):
        for name in _declared_settings(data):
            read.setdefault(name, name in settings)
    return sorted(name for name, found in read.items() if not found)


@dataclass(frozen=True)
class _Folder:
    """The folder of a package, for reading which of its paths a string names.

    A package is checked in the folder it is unpacked in and then moved
    to the one it is installed in: a path into either is a path of the
    package.

    Attributes:
        root: The folder the package is in, absolute.
        names: The names of that folder and of the one the package is
            installed in: each as it is given, and as the system
            resolves it (its symbolic links followed).
        ways: For each of *names*, the names on its way from the top
            of the file system: as it is written, and as the system
            resolves it.
        nested: Whether one of the two folders holds the other.  A
            path into both then has two meanings, where it leads now
            and where it leads once the package is installed: no path
            of such a package is followed (:func:`_named`).
    """

    root: Path
    names: tuple[str, ...]
    ways: tuple[tuple[list[str], list[str]], ...]
    nested: bool


def _way(path: str) -> list[str]:
    """Return the names on the way of the absolute *path*, as paths are compared."""
    return [name for name in _SEPARATORS.split(os.path.normcase(path)) if name]


def _folder(package: Package) -> _Folder:
    """Return the folder of *package* (:class:`_Folder`)."""
    root = os.path.abspath(package.root)
    installed = os.path.abspath(packages_dir(package.kind) / package.name)
    own = dict.fromkeys((root, os.path.realpath(root)))
    place = dict.fromkeys((installed, os.path.realpath(installed)))
    names = dict.fromkeys((*own, *place))
    ways = ((_way(name), _way(os.path.realpath(name))) for name in names)
    # A folder holds another that is written from it by more than ``.``.
    apart = {None, os.curdir}
    nested = any({_relative(a, b), _relative(b, a)} - apart for a in own for b in place)
    return _Folder(Path(root), tuple(names), tuple(ways), nested)


def _relative(top: str, path: str) -> str | None:
    """Return the path *path* as it is written from the folder *top*, ``"."`` for *top* itself.

    Both are absolute and hold no ``..``.  ``None`` for a path that is
    not in the folder.
    """
    top, path = top.rstrip(os.sep) + os.sep, path.rstrip(os.sep) + os.sep
    if not os.path.normcase(path).startswith(os.path.normcase(top)):
        return None
    return path[len(top):-1] or os.curdir


def _inside(folder: _Folder, text: str, budget: ReadBudget) -> Path | None:
    """Return the file or folder of the package in *folder* that the path *text* leads to.

    The path is followed name by name, as the system follows it: a
    ``..`` is a step back from where the way has led (after a file
    too, where the system would stop), and a symbolic link leads where
    it says (a way of more than :data:`_MAX_LINKS` links leads
    nowhere).  The way is in the package from where its names are
    those of the package's folder (:class:`_Folder`): it has then led
    to that folder as the system resolves it, and what it meets from
    there on is looked up in the folder the package is in.  So a path
    through a link that leads out of the package is none of its
    paths; one through a link to another folder of it is returned by
    the names it has there; and a path into the folder the package is
    installed in, written or reached through a link of the package, is
    the same path into the folder it is in.  Below a name that is not
    there the way goes on as its names say.

    Only what is in the package is looked at.  Outside it the names
    are taken as they are written: nothing that a definition names
    there is touched, not a share on another machine, a device, or a
    folder that is mounted when it is named.  So in the path as it is
    written, whatever names come before those of the package's folder
    are taken to lead to it: they may be a link to the top of the file
    system (``/proc/self/root``).  Once a link of the package has been
    followed, the names of the folder count only with none before
    them: a link leads where it says, and one to a folder elsewhere
    leads out of the package whatever that folder is called.  A path
    that leads into the package without the names of its folder
    (through a symbolic link elsewhere) is not followed.

    Args:
        folder: The package's folder.
        text: The path.
        budget: What following it is paid from: a step for the path
            and for each link that is followed, one for every
            :data:`_PARSED_CHARS_PER_STEP` characters of either, and
            one for every as many folders that a name which is looked
            up is deep in the package.

    Returns:
        The path below ``folder.root``, with no link on its way;
        ``None`` for a path that is relative (a server's is taken from
        the work dir), leads elsewhere or nowhere, or is longer than
        any the system opens (:data:`_MAX_PATH_CHARS`), and once the
        budget is used up.
    """
    budget.steps -= 1 + len(text) // _PARSED_CHARS_PER_STEP
    if budget.steps < 0 or not os.path.isabs(text):
        return None
    # The names of where the way has led; how many of them lead to the package's folder (0
    # while the way is outside it); how many there are when the last of them is not there (0
    # while each is); the links followed.
    way: list[str] = []
    top = gone = links = 0
    # A path below the folder is put together as text: ``os.path.join`` starts a path anew at
    # a name that is a drive (``D:``), outside the package.
    root = str(folder.root)
    left = _SEPARATORS.split(text)[::-1]  # the names still to follow, the next one last
    while left and budget.steps >= 0:
        name = left.pop()
        if name in ("", os.curdir):
            continue
        if name == os.pardir:
            del way[-1:]
            if len(way) < top:
                top = 0
            if len(way) < gone:
                gone = 0
            continue
        if not top:
            way.append(os.path.normcase(name))
            for names, resolved in folder.ways:
                if names == (way if links else way[-len(names):]):
                    way, top = list(resolved), len(resolved)
                    break
            continue
        way.append(name)
        if gone:
            continue
        # A look at a name: the system reads every name on the way to it.
        budget.steps -= (len(way) - top) // _PARSED_CHARS_PER_STEP
        here = os.sep.join((root, *way[top:]))
        try:
            if not stat.S_ISLNK(os.lstat(here).st_mode):
                continue
            target = os.readlink(here)
        except (OSError, ValueError):  # not there, or a name that no file system takes
            gone = len(way)
            continue
        links += 1
        if links > _MAX_LINKS:
            return None
        budget.steps -= 1 + len(target) // _PARSED_CHARS_PER_STEP
        way.pop()
        if os.path.isabs(target):
            way, top = [], 0
        left.extend(reversed(_SEPARATORS.split(target)))
    if not top or budget.steps < 0:
        return None
    path = os.sep.join((root, *way[top:]))
    return Path(path) if len(path) <= _MAX_PATH_CHARS else None


def _named_in(text: str, folder: _Folder, budget: ReadBudget) -> Iterator[tuple[Path, bool]]:
    """Yield ``(path, found)`` for each path of the package in *folder* that *text* names.

    *text* is a string of a server's definition, its variables written
    out.  A path starts where the folder of the package stands in it,
    by any of its names (:class:`_Folder`).  It ends with the string;
    or before that where a variable begins that nothing sets, at the
    colon of a list of paths, and in a shell line at a quote or with
    the shell's word (:data:`_ENDS`).  Each of these readings that
    exists is found.  When none does, one is yielded as not found: the
    one that ends with the shell's word when a blank comes before the
    folder, else the one that ends with the string.
    """
    blank = _BLANK.search(text)
    for place in folder.names:
        at = text.find(place)
        while at >= 0 and budget.steps >= 0:
            start = at + len(place)
            whole = text[start:]
            readings = [whole, *(end.split(whole, 1)[0] for end in _ENDS)]
            if blank and blank.start() < at:
                readings.reverse()
            led = (_inside(folder, place + reading, budget) for reading in dict.fromkeys(readings))
            paths = [path for path in led if path is not None]
            found = [path for path in paths if os.path.lexists(path)]
            for path in found:
                yield path, True
            if paths and not found:
                yield paths[0], False
            at = text.find(place, start)


def _named(package: Package) -> Iterator[tuple[str, Path, bool]]:
    """Yield ``(server name, path, found)`` for what *package*'s stdio servers name inside it.

    A string of a definition (its command, an argument, its ``cwd``,
    a value of its ``env``) is read as the server's start hands it
    over, its variables written out (:func:`_resolve`), and names a
    path where the folder of the package stands in it
    (:func:`_named_in`): after ``${extensionPath}``, or written out.
    What a shell would go on to write out in such a string (``~``, a
    plugin's ``$HOME``) is not read.  A path that is not there is
    yielded as not found when the command, an argument or the ``cwd``
    names it, but not in the data folder of a plugin, which the start
    creates.  The ``cwd``, a command, an argument or a value of
    ``env`` is also a path as a whole, the last three taken from the
    ``cwd`` when that is inside the package: found when it exists,
    however the folder is written in it (``//``, ``name/../``).  A
    path counts by where it leads: it is followed as the system
    follows it, and one that leaves the package is none.  Only what
    is in the package is looked at, so a path that leads into it
    without the names of its folder (through a symbolic link
    elsewhere) is not followed (:func:`_inside`).

    Writing the variables out and following the paths takes steps
    (:data:`_MAX_STEPS`).  When a package's definitions need more, any
    file of it could be one they name: every file and folder at its
    top is yielded as found.  A package in a folder that holds the one
    it is installed in, or is held by it, has no steps: a path into
    both folders has two meanings (:class:`_Folder`), so none is
    followed.
    """
    if not any(server.transport == "stdio" for server in package.servers):
        return
    kind = package.kind
    folder = _folder(package)
    values = _values(kind, _manifest_data(package), _settings(folder.root))
    made = _variables(kind, folder.root, "").get("CLAUDE_PLUGIN_DATA")
    budget = ReadBudget(-1 if folder.nested else _MAX_STEPS)
    expand = _expander(kind, folder.root, "", values, {}, budget)
    for server in package.servers:
        if server.transport != "stdio":
            continue
        entry = _expand_entry(server.entry, expand)
        words = [entry["command"], *entry.get("args", ())]
        settings = entry.get("env", {}).values()
        cwd = entry.get("cwd", "")
        for position, text in enumerate((*words, cwd, *settings)):
            for path, found in _named_in(text, folder, budget):
                # A value of ``env`` is often a folder the program makes.
                needed = position <= len(words) and not (made and _relative(made, str(path)))
                if found or needed:
                    yield server.name, path, found
        # A string that is a path as a whole: the ``cwd``, and a command, an argument or a
        # value, which is taken from the ``cwd``.
        base = _inside(folder, cwd, budget)
        whole = [
            _inside(folder, os.path.join(base or "", text), budget) for text in (*words, *settings)
        ]
        for below in (base, *whole):
            if below is not None and os.path.lexists(below):
                yield server.name, below, True
        if budget.steps < 0:
            for top in _sorted_entries(folder.root):
                yield server.name, Path(top.path), True
            return


def server_files(package: Package) -> tuple[list[tuple[str, Path]], list[tuple[str, str]]]:
    """Return the files and folders of *package* that its stdio servers' definitions name.

    What a server's command, each of its arguments, its ``cwd`` and
    each value of its ``env`` name, the variables written out as the
    server's start writes them: a path where the package's folder
    stands in the string, as a variable or written out, whole
    (``${extensionPath}/support dir/server.sh``) or inside the string
    (``--config=${extensionPath}/c.json``), and a relative command,
    argument or value taken from a ``cwd`` that is inside the package.
    The folder a staged package is installed in is the package's
    folder too.  Symbolic links in the package are followed: what
    counts is where a path leads, and one that leaves the package is
    left out.  Nothing that a definition names outside the package's
    folder is looked at.  The definitions are read and written out
    once for the two lists, within one budget of steps.

    Args:
        package: An installed or a staged package.

    Returns:
        Two lists.  The first: ``(server name, path)`` for each such
        file or folder that exists, in the servers' order, each once.
        The paths are absolute and inside the package's folder.  Of a
        package whose definitions take more steps to read than a
        package has (:data:`_MAX_STEPS`: a step a path and for every 8
        characters of one or of what a variable stands for), every
        file and folder at its top: each could be one they name.  The
        same of a package in a folder that holds the one it is
        installed in or is held by it, where a path into both has two
        meanings.  The second: what :func:`missing_files` returns.
    """
    found: dict[tuple[str, Path], None] = {}
    missing: dict[tuple[str, str], None] = {}
    for name, path, there in _named(package):
        if there:
            found[name, path] = None
        else:
            missing[name, PurePath(os.path.relpath(path, package.root)).as_posix()] = None
    return list(found), list(missing)


def missing_files(package: Package) -> list[tuple[str, str]]:
    """Return the files *package*'s stdio servers name inside it that are not there.

    A command, an argument or a ``cwd`` names a file of the package
    where the package's folder stands in it
    (``${extensionPath}/dist/server.js``,
    ``${CLAUDE_PLUGIN_ROOT}/server.py``), as :func:`server_files` reads
    it; a package often ships without one that it builds.  What a
    plugin names in its data folder is made when the server runs, and
    is not missing.

    Args:
        package: An installed or a staged package.

    Returns:
        ``(server name, path relative to the package's folder)`` for
        each such file that does not exist, in the servers' order.
        None of a package whose paths are not followed because one of
        its two folders holds the other (:func:`server_files`).
    """
    return server_files(package)[1]


def _manifest_of(skill: Skill) -> _Manifest | None:
    """Return the manifest of the package the part *skill* is of, as it is now; ``None`` if gone."""
    try:
        return _read_manifest(skill.source, Path(skill.root), skill.name.partition(":")[0])
    except PackageError:
        return None


def part_files(skill: Skill) -> list[Path]:
    """Return the files the text of *skill* is read from when the agent loads it.

    Args:
        skill: A part of a package, or a skill of none.

    Returns:
        In the order they are read: the ``SKILL.md`` of a package's
        skill, the file of a command or a sub-agent (the manifest, for
        a command written out there), every context file of a context
        as the manifest names them now.  None for a skill of no package.
    """
    if not skill.root:
        return []
    if skill.part != "context":
        return [Path(skill.path)]
    manifest = _manifest_of(skill)
    return [] if manifest is None else _context_files(manifest)


def _texts(skill: Skill) -> list[str]:
    """Return the text of the part *skill* as its package holds it now; none when it is gone.

    One text, but for a context: an extension may name several files.
    The manifest and the part's file are read under one hold of the
    lock a delete takes the package out under (:func:`packages_lock`),
    so both are of the package installed then; the part is gone unless
    that package still has it (:func:`_chosen`), of its kind and at the
    path it was found at, or when the lock stays held for
    :data:`LOCK_SECONDS`.
    """
    name = skill.name.partition(":")[2]
    try:
        with exclusive_file_lock(packages_lock(skill.source), timeout=LOCK_SECONDS):
            manifest = _manifest_of(skill)
            if manifest is None:
                return []
            if skill.part == "context":
                files = _context_files(manifest)
                return [text for text in map(_read_text, files) if text is not None]
            for definition, _, text in _chosen(manifest):
                if definition.name == name:
                    found = (definition.part, str(definition.path)) == (skill.part, skill.path)
                    return [text] if found else []
    except OSError as error:  # the lock stayed held, or cannot be made
        logger.debug("the %s %s is not read: %s", skill.source, skill.name, error)
    return []


def _preface(skill: Skill) -> str:
    """Return the sentences that tell the agent what the part *skill* is."""
    package, _, name = skill.name.partition(":")
    owner = f"of the {skill.source} {package}"
    if skill.part == "command":
        return (
            f"This is the command /{skill.name} {owner}. In it, $ARGUMENTS, $1, $2 (and so on) "
            "and {{args}} stand for what the user asked for. !`cmd` and !{cmd} stand for the "
            "output of the shell command cmd: run it with the shell tool when that output is "
            "needed. @path and @{path} stand for the content of the file at path."
        )
    if skill.part == "agent":
        return (
            f"These are the instructions of the sub-agent {name} {owner}. Carry them out, or "
            "hand them with the task to a sub-agent."
        )
    return (
        f"These are the standing instructions {owner}. In them, @path stands for the content "
        f"of the file at path, a relative one inside the {skill.source} directory."
    )


def load_part(skill: Skill, work_dir: str = "") -> str:
    """Return what the ``skill`` tool returns for a part that is no ``SKILL.md`` skill.

    The part's text as its file holds it now, the package variables
    written out (:func:`substitute`), under sentences that say what the
    part is and how its placeholders read.  Sorcar runs none of a
    command's shell placeholders itself.

    Args:
        skill: A package's command, sub-agent or context.
        work_dir: The directory the agent works in; when empty, the
            work dir's variable stays as written.

    Returns:
        The structured content, or an error message when the part's
        file has become unreadable.
    """
    texts = _texts(skill)
    if not texts:
        return f"Error: skill file is no longer readable: {skill.path}"
    lines = [_preface(skill), ""]
    for text in texts:
        lines += [substitute(skill, text, work_dir).strip(), ""]
    lines.append(f"{skill.source.capitalize()} directory: {skill.root}")
    return _skill_content(skill.name, lines)
