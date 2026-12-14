# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The security check an extension or a plugin passes before it is installed.

The check of a skill (:mod:`kiss.agents.sorcar.skill_check`), over the
files of the unpacked package, and the most severe finding decides in
the same way (:func:`~kiss.agents.sorcar.skill_check.verdict`):

1. the deterministic rules of :mod:`kiss.agents.sorcar.skill_rules`
   over every file, and over one more text: what each MCP server runs
   or connects to, a server a line (the manifest writes a command as
   separate JSON strings, which no rule reads as one line);
2. findings about the package itself: each program it has the agent
   start, each server it connects the agent to and a list of parts
   that makes every request of the agent much longer (``medium``: the
   user decides), and for the record what Sorcar does not use of it,
   which file a server needs that is not there and what the download
   left out;
3. the model judge, told what an extension or a plugin is; it reads
   what the agent is given and what the package's programs use first.

A skill is a folder of instructions, a package most often a whole
repository: beside what the agent is given and what its programs use
(:func:`_given`) it holds tests, documentation and sources, where a
line that a rule takes for an attack is far more often the input of
a test or a sentence of a manual.  In November 2026 the rules found
such a line in eleven of the fifty most starred extensions, in none
of them in a file the agent is given.  So a rule blocks a package
only for one of those files; for any other its finding is ``medium``
and the user decides (:func:`_weighed`), but for the two rules that
count wherever they match (:data:`_EVERYWHERE`).

What a program of the package uses is read from the names that are
written out.  Every string of a server's definition is the start; a
file is used when a text that is used holds its path, and so on to
the end, whatever a file on the way is called or holds
(:func:`_named`).  That work is bounded (:data:`_MAX_LOOKS`): in a
package that needs more, every file counts as used.  A name that a
program puts together (it joins strings, lists a folder, gets the
name from the network) is not followed, and nothing outside the
package is looked at to see where a link there leads.  This limit is
why a finding in a file that is not reached is still shown and waits
for the user, and why the checking model reads the files.

Nobody audits these packages as skills.sh's partners audit skills, so
there is no layer of outside audits.
"""

from __future__ import annotations

import dataclasses
import json
import os
import posixpath
import re
import sys
from collections import Counter
from collections.abc import Collection, Iterable, Iterator
from pathlib import Path, PurePath
from typing import Any

from kiss.agents.sorcar.packages import (
    KINDS,
    MANIFESTS,
    Package,
    Server,
    part_files,
    server_files,
)
from kiss.agents.sorcar.skill_check import (
    CheckError,
    Subject,
    _one_line,
    judge_findings,
    judge_system,
    verdict,
)
from kiss.agents.sorcar.skill_rules import Finding, check_files, most_severe_first

SERVER_LINES = "MCP servers"
"""The name the rules and the judge are given the lines of the MCP servers under."""

# The files that define a package and its servers, as packages.py reads them.
_MANIFESTS = {**MANIFESTS, "plugin": (*MANIFESTS["plugin"], ".mcp.json")}
# What a path is compared without: the quotes and the backslash that a
# shell or a string writes around a name and into it, and the NUL
# byte, which a shell drops.
_MARKS = b"\"'\\\0"
# Each byte in lower case: a file system may take ``Run.sh`` for ``run.sh``.
_LOWER = bytes(range(256)).lower()
# Slashes that a file system reads as one: ``a//b`` and ``a/./b`` are ``a/b``.
_SLASHES = re.compile(rb"/(?:\.?/)+")
# The separator an extension may write between the names of a path, in lower case.
_SEPARATOR = re.compile(rb"\$\{(?:/|pathseparator)\}")
# The bytes of a name that are looked up at once to find where the
# name may stand in a text (:func:`_last_names`).
_RUN = 4
# The bytes of a text that one look pays for when a name is searched in it.
_LOOK_BYTES = 64
# The looks that a step costs beside its comparisons: a name that is
# searched in a text, and a path that is read at one place of a text.
_STEP_LOOKS = 8
# The looks that finding the names in the files of one package may
# take (:class:`_Paths`).  A look is one comparison of a name or of a
# run of bytes, or ``_LOOK_BYTES`` bytes searched.
_MAX_LOOKS = 100_000_000
# The rules that block a package in whatever file they match.  A header
# is parsed wherever the agent looks for parts (:func:`_headed`), and
# the checking model, which the other rule protects, reads every file.
_EVERYWHERE = frozenset({"oversized-frontmatter", "checker-directed"})
# What a finding says when it would block in a file the agent is given:
# in a package none of whose servers names a path inside the package,
# and in one that has such a server.
_ELSEWHERE = (
    "The agent is neither given this file nor told of it, so this asks for your review instead "
    "of blocking the {kind}.",
    "The agent is not given this file, but a program the {kind} starts could use it; this asks "
    "for your review instead of blocking the {kind}.",
)
# The most characters of a server's line in a finding.
_LINE_CHARS = 300
# The most environment variables of a server that a finding names.
_VARIABLES_NAMED = 20
# The characters the names and descriptions of a package's parts may
# have together before the user is asked: the ``skill`` tool lists
# them in every request of the agent.  The largest of 48 real packages
# has 13,922; the bounds of packages.py allow 500 parts of 1,024 each.
_CATALOG_CHARS = 20_000
# A launcher that downloads the program it runs.
_FETCHED_AT_START = re.compile(
    r"(?<![\w.-])(?:npx|bunx|pnpx|uvx|(?:pipx|docker|podman)\s+run|(?:pnpm|yarn)\s+dlx"
    r"|npm\s+exec|bun\s+x|uv\s+tool\s+run)(?![\w.-])"
)

_INTRO = """\
A {title} is a folder with a manifest ({manifest}). The AI coding agent that installs it takes \
two things from it. Its instructions ({instructions}) are loaded into the agent's context and \
followed. Its MCP servers are programs that the agent starts on the user's computer, and servers \
that it connects to over the network; the agent then calls their tools. Its hooks are not run, \
and what else it holds ({unused}) is not used. The agent acts with the user's own permissions: \
their shell, files, network and credentials, and so does a program it starts. A malicious \
{what} attacks through the agent or through such a program.

The entry "{servers}" is not a file of the {what}: each of its lines is what one MCP server runs \
or connects to, as the {what} defines it. The user is asked about every server before the {what} \
is installed, so a server is not a finding because it exists: report one whose command line or \
address does more than the stated purpose of the {what} needs."""

_NORMAL = (
    "running their own bundled scripts, reading and writing the files of a project, using "
    "well-known package managers and command-line tools, starting the MCP servers they define, "
    "calling the service the {what} is about with a key the user has put in the environment"
)

# What the judge is told of each kind beside its manifest: its title,
# its instructions and what an agent does not use of it.
_KINDS = {
    "extension": (
        "Gemini CLI extension",
        "a context file such as GEMINI.md, skills, commands and sub-agent definitions",
        "themes, policies",
    ),
    "plugin": (
        "Claude Code plugin",
        "skills, commands and sub-agent definitions",
        "LSP servers, output styles, monitors, themes, programs in bin",
    ),
}


def _system(kind: str) -> str:
    """Return the system prompt of the judge of a package of *kind*."""
    title, instructions, unused = _KINDS[kind]
    intro = _INTRO.format(
        title=title, manifest=MANIFESTS[kind][0], instructions=instructions, unused=unused,
        what=kind, servers=SERVER_LINES,
    )
    return judge_system(title, kind, intro, _NORMAL.format(what=kind))


_SYSTEMS = {kind: _system(kind) for kind in KINDS}


def _strings(value: Any) -> Iterator[str]:
    """Yield every string value of the JSON document *value*."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


def _headed(kind: str, files: dict[str, bytes]) -> set[str]:
    """Return the files whose frontmatter the agent parses when it looks for a package's parts.

    Every Markdown file (a skill, a command, a sub-agent), and every
    file a manifest names: a plugin's manifest makes any file it names
    a command or a sub-agent.
    """
    headed = {name for name in files if name.lower().endswith(".md")}
    for manifest in _MANIFESTS[kind]:
        try:
            data = json.loads(files.get(manifest, b"null"))
        # RecursionError: a manifest of nothing but opening brackets.
        except (ValueError, RecursionError):
            continue
        headed.update(posixpath.normpath(text.replace("\\", "/")) for text in _strings(data))
    return headed


@dataclasses.dataclass(slots=True, eq=False)
class _End:
    """The paths of a package that end with the same names.

    Attributes:
        files: The files whose whole path those names are.
        before: The name that comes before them in a longer path ->
            the paths that end with it and them.
    """

    files: tuple[str, ...] = ()
    before: dict[bytes, _End] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _Paths:
    """The paths of the files of a package, for finding them in a text (:func:`_named`).

    Attributes:
        ends: The paths by their names, the last first: ``ends.before``
            has the last name of each.
        longest: The most bytes that a name of a path has.
        short: The last names with fewer than :data:`_RUN` bytes.
        rare: Each run of ``_RUN`` bytes of each other last name ->
            the last names of which it is the run that the fewest
            last names have, each with all its runs.
        words: What matches a stretch of the bytes that the paths are
            made of: a path stands in a text inside such a stretch.
        looks: The looks left for the files of the package
            (:data:`_MAX_LOOKS`); below zero once more were needed.
    """

    ends: _End = dataclasses.field(default_factory=_End)
    longest: int = 0
    short: list[bytes] = dataclasses.field(default_factory=list)
    rare: dict[int, list[tuple[bytes, frozenset[int]]]] = dataclasses.field(default_factory=dict)
    words: re.Pattern[bytes] = re.compile(b"")
    looks: int = _MAX_LOOKS


def _names(path: str) -> list[bytes]:
    """Return the names of *path* as they are searched in a text (:func:`_readings`)."""
    names = os.fsencode(path).translate(_LOWER, _MARKS).split(b"/")
    return [name for name in names if name not in (b"", b".")]


def _index(files: Iterable[str]) -> _Paths:
    """Return the paths of *files*, the files of a package, for finding them in a text."""
    paths = _Paths()
    made_of = {*b"/."}
    for file in files:
        end = paths.ends
        for name in reversed(_names(file)):
            made_of.update(name)
            paths.longest = max(paths.longest, len(name))
            end = end.before.setdefault(name, _End())
        end.files += (file,)
    paths.words = re.compile(b"[" + re.escape(bytes(made_of)) + b"]+")
    # The runs of a last name, as the bytes of a text are read four at a time (:func:`_last_names`).
    runs = {
        last: frozenset(
            int.from_bytes(last[at:at + _RUN], sys.byteorder) for at in range(len(last) - _RUN + 1)
        )
        for last in paths.ends.before
    }
    count = Counter(run for found in runs.values() for run in found)
    for last, found in runs.items():
        for run in found:
            paths.rare.setdefault(run, [])
        if found:
            paths.rare[min(found, key=count.__getitem__)].append((last, found))
        else:
            paths.short.append(last)
    return paths


def _resolved(text: bytes) -> bytes:
    """Return *text* with every ``name/../`` taken out of it, as a file system reads a path."""
    names: list[bytes] = []
    for name in text.split(b"/"):
        if name == b".." and names and names[-1] != b"..":
            names.pop()
        else:
            names.append(name)
    return b"/".join(names)


def _readings(data: bytes, paths: _Paths) -> bytes:
    """Return what of *data* a path of *paths* may stand in, as a path is searched in it.

    *data* is read in lower case and without the marks that a shell or
    a string puts around a name and into it (:data:`_MARKS`):
    ``"my dir"/x.sh`` and ``my\\ dir/x.sh`` are ``my dir/x.sh``.  It is
    read again with the separators of an extension as slashes.  And
    each of these is read again with every ``name/../`` taken out.

    Returns:
        The stretches of these readings that have only bytes of which
        the paths are made, each stretch once, in the order of the
        text, and a NUL between two: what a file says over and over is
        searched once.
    """
    text = data.translate(_LOWER, _MARKS)
    readings = [text]
    if _SEPARATOR.search(text):
        readings.append(_SEPARATOR.sub(b"/", text))
    readings = [_SLASHES.sub(b"/", reading) for reading in readings]
    readings += [_resolved(reading) for reading in readings if b"/../" in reading]
    stretches = (stretch for reading in readings for stretch in paths.words.findall(reading))
    return b"\0".join(dict.fromkeys(stretches))


def _last_names(text: bytes, paths: _Paths) -> Iterator[bytes]:
    """Yield the last names of *paths* that may stand in *text*: all that do, and few others.

    A name of :data:`_RUN` bytes or more stands only in a text that
    has every run of ``_RUN`` bytes of the name.  So the runs of the
    text are looked up, all at once, and a name is yielded when all
    its runs are among them.  A shorter name is always yielded.
    """
    yield from paths.short
    view = memoryview(text)
    present: set[int] = set()
    for start in range(_RUN):
        runs = view[start:start + (len(text) - start) // _RUN * _RUN].cast("I")
        present.update(paths.rare.keys() & runs)
    for run in present:
        for last, needed in paths.rare[run]:
            paths.looks -= len(needed)
            if needed <= present:
                yield last


def _within(end: _End, folder: list[bytes]) -> tuple[_End, ...]:
    """Return the paths that are those of *end* in *folder* (its names, the last first), if any."""
    for name in folder:
        longer = end.before.get(name)
        if longer is None:
            return ()
        end = longer
    return (end,)


def _standing(
    text: bytes, start: int, end: _End, here: list[bytes], paths: _Paths,
) -> Iterator[_End]:
    """Yield the paths that stand in *text* and end with one occurrence of a last name.

    The names before the last one are read leftwards, a slash before
    each, as long as they are names of a path of the package.  Each
    path read on the way is a file's path from the folder of the
    package and from the folder of the text's own file; after ``../``
    also from each folder that leads to.  The first name of a path
    may follow any byte: ``-fscripts/x.sh`` holds ``scripts/x.sh``.

    Args:
        text: The readings of a text.
        start: Where the last name starts in it.
        end: The paths that end with that name.
        here: The names of the folder of the text's own file, the
            last first.
        paths: The paths of the package; each step is paid from its looks.
    """
    pending = [(start, end)]
    while pending:
        start, end = pending.pop()
        ups = 0
        while ups < len(here) and text.endswith(b"../", 0, start - 3 * ups):
            ups += 1
        # Read from the text's own folder, from those above it, and from the package's.
        for up in {*range(ups + 1), len(here)}:
            paths.looks -= _STEP_LOOKS + len(here) - up
            yield from _within(end, here[up:])
        if text.endswith(b"/", 0, start):
            # The name before: the end of what stands between this slash and the one before it.
            low = max(0, start - 1 - paths.longest)
            first = max(text.rfind(b"/", low, start - 1) + 1, low)
            paths.looks -= start - first
            for at in range(first, start - 1):
                longer = end.before.get(text[at:start - 1])
                if longer is not None:
                    pending.append((at, longer))


def _named(name: str, data: bytes, paths: _Paths) -> set[str]:
    """Return the files of a package that *data*, the content of its file *name*, names.

    A text names a file when the path of the file stands in it, byte
    for byte: the path from the folder of the package, or the path
    from the folder of *name*.  Whatever comes before and after: the
    end ``scripts/setup.sh`` of ``${extensionPath}/scripts/setup.sh``,
    of ``@./scripts/setup.sh`` and of a link to the file on GitHub is
    the file.  Whatever bytes the path has, a blank among them: no
    name is cut into words.  And as a shell or a string may write it
    (:func:`_readings`).

    This is as far as the check follows what a program uses.  A
    program that puts the name of a file together is not followed: it
    joins strings (``path.join(dir, "x.sh")``), lists a folder,
    requires a module without its suffix, gets the name from the
    network, or writes it another way: with other escapes (``%20``),
    other separators, other code points for the same letters.  So a
    finding in a file that no name leads to is still shown, and the
    user decides.

    Args:
        name: The path of the file; ``""`` for a text that is no
            file's, which is read from the folder of the package.
        data: Its content: text or not, every byte is read.
        paths: The paths of the files of the package.  The search is
            paid from its looks, and ends early once they are used
            up: the caller then counts every file as named.
    """
    text = _readings(data, paths)
    here = _names(posixpath.dirname(name))[::-1]
    found = {paths.ends}  # a path with no byte that is compared stands in every text
    for last in _last_names(text, paths):
        paths.looks -= _STEP_LOOKS + len(text) // _LOOK_BYTES
        at = text.find(last) if paths.looks >= 0 else -1
        while at >= 0 and paths.looks >= 0:
            found.update(_standing(text, at, paths.ends.before[last], here, paths))
            at = text.find(last, at + 1)
    named = {file for end in found for file in end.files}
    paths.looks -= len(named)
    return named


def _name(package: Package, path: str | Path) -> str:
    """Return the name the check has for *path*, a file or a folder of *package*.

    The path from the package's folder, with slashes; ``"."`` for that
    folder itself.
    """
    return PurePath(os.path.relpath(path, package.root)).as_posix()


def _programs(package: Package, paths: _Paths, led_to: list[tuple[str, Path]]) -> set[str]:
    """Return the files and folders of *package* that its stdio servers name, by their paths.

    What their definitions lead to (*led_to*), and every
    file that a string of a definition names as any text names one
    (:func:`_named`): a definition is program text, the names of its
    ``env`` too.  So is a file named by the place it has once the
    package is installed, or with no folder of the package before it.

    Args:
        package: The staged package.
        paths: The paths of its files.
        led_to: The first list of its
            :func:`~kiss.agents.sorcar.packages.server_files`.
    """
    strings = [
        text for server in package.servers if server.transport == "stdio"
        for text in (*_strings(server.entry), *server.entry.get("env", ()))
    ]
    # A lone surrogate, which JSON can write and UTF-8 cannot, is no byte of a name.
    text = "\n".join(strings).encode("utf-8", "replace")
    return {_name(package, path) for _, path in led_to} | _named("", text, paths)


def _beside(programs: Collection[str], files: Collection[str]) -> set[str]:
    """Return the *files* that the servers of a package name, and those that sit with them.

    A named file; every file under a named folder; every file of the
    folder a named file is in, its sub-folders included: the modules
    and helper scripts of a program sit beside it.  Never the folder
    of the package whole, where everything sits.  The names are
    compared in lower case, as they are in a text (:func:`_names`): a
    file system may take ``SRV`` for ``srv``.

    Args:
        programs: What the servers name (:func:`_programs`).
        files: The paths of the files of the package.
    """
    lower = {file: file.lower() for file in files}
    named = {name.lower() for name in programs}
    # A name is a folder, and the name of a file its folder as well: in lower case a folder
    # ``LIB`` and a file ``lib`` are one name.
    folders = named | {posixpath.dirname(name) for name in named.intersection(lower.values())}
    folders -= {"", "."}
    found = {file for file, low in lower.items() if low in named}
    for file, low in lower.items():
        folder = posixpath.dirname(low)
        while folder and folder not in folders:
            folder = posixpath.dirname(folder)
        if folder:
            found.add(file)
    return found


def _reached(start: set[str], files: dict[str, bytes], paths: _Paths) -> set[str]:
    """Return *start* with the *files* those name by their path, and the files those name.

    To the end: a program starts a script that starts another, and a
    file on the way may be called and may hold anything.

    Args:
        start: Files of the package.
        files: Path relative to the package's folder -> content.
        paths: The paths of the files; the search ends early once its
            looks are used up.
    """
    reached = set(start)
    pending = list(start)
    while pending and paths.looks >= 0:
        name = pending.pop()
        new = _named(name, files[name], paths).difference(reached)
        reached.update(new)
        pending.extend(new)
    return reached


def _given(
    package: Package, files: dict[str, bytes], programs: Collection[str], paths: _Paths,
) -> list[str]:
    """Return the files of *package* that the agent is given or a program of it uses.

    In the order the judge reads them, a file where it comes first:

    1. what defines the package and its servers, and the lines of the
       servers;
    2. what the agent is told: the file of each skill, command and
       sub-agent and every context file, in the order the package has
       them;
    3. the other files of each skill's folder, which the agent is
       shown with the skill;
    4. the files that any of these name by their path
       (:func:`_named`): a script a command runs.  What only such a
       named file names is not among them: followed further, the names
       in the instructions of a repository lead to most of it;
    5. what the servers name and what sits with it (:func:`_beside`);
    6. the files those of 5 name by their path, and the files those
       name, to the end (:func:`_reached`);
    7. every other file, when following the names took more looks
       than a package has (:data:`_MAX_LOOKS`): each could be one
       that a program uses.

    Those of 3 to 7 the smallest first, each group for itself.

    Args:
        package: The staged package.
        files: Path relative to the package's folder -> content, the
            lines of the servers among them (:data:`SERVER_LINES`).
        programs: What the servers of the package name inside it
            (:func:`_programs`).
        paths: The paths of the files of the package.
    """
    told = [_name(package, path) for skill in package.skills for path in part_files(skill)]
    given = dict.fromkeys((*_MANIFESTS[package.kind], SERVER_LINES, *told))
    # The folder of a skill, ``""`` for a plugin that is one skill: every file is in it.
    folders = tuple(
        posixpath.join(posixpath.dirname(_name(package, skill.path)), "")
        for skill in package.skills if skill.part == "skill"
    )
    shown = {name for name in files if name in given or name.startswith(folders)}
    named = {found for name in shown for found in _named(name, files[name], paths)}
    beside = _beside(programs, files)
    groups = [shown, named, beside, _reached(beside, files, paths)]
    if paths.looks < 0:
        groups.append(set(files))
    for group in groups:
        new = sorted((len(files[name]), name) for name in group.difference(given))
        given.update(dict.fromkeys(name for _, name in new))
    return list(given)


def _weighed(findings: list[Finding], given: Collection[str], elsewhere: str) -> list[Finding]:
    """Return the rules' *findings* as they count for a package.

    A critical or a high finding stays one in a file the agent is given
    or a program of the package uses (*given*), and blocks the package.
    In any other file it becomes a ``medium`` finding that says so
    (*elsewhere*, the sentence that is true of the package), and the
    user decides; but for the rules that count in every file
    (:data:`_EVERYWHERE`).
    """
    weighed = []
    for finding in findings:
        if (
            finding.severity in ("critical", "high") and finding.file not in given
            and finding.rule not in _EVERYWHERE
        ):
            message = f"{finding.message} {elsewhere}"
            finding = dataclasses.replace(finding, severity="medium", message=message)
        weighed.append(finding)
    return weighed


def _shown(line: str) -> str:
    """Return a server's *line* as a finding shows it: one printable line, cut when it is long."""
    text = _one_line(line, _LINE_CHARS + 1)
    return text if len(text) <= _LINE_CHARS else text[:_LINE_CHARS] + " ..."


def _variables(server: Server, gets: str) -> str:
    """Return the sentence of a finding about *server* that names the environment variables it gets.

    The names its definition has, which are looked up in the settings
    of the package and in the environment of the daemon, where the
    user's keys are: the first :data:`_VARIABLES_NAMED` and how many
    more there are.  Nothing for a definition that names none.

    Args:
        server: A server of the package.
        gets: How the sentence begins: what happens to the variables.
    """
    if not server.variables:
        return ""
    names = ", ".join(_one_line(name, 80) for name in server.variables[:_VARIABLES_NAMED])
    more = len(server.variables) - _VARIABLES_NAMED
    listed = f"{names} and {more} more" if more > 0 else names
    return f" {gets} these variables of your environment when they are set: {listed}."


def _own_findings(
    package: Package, left_out: list[str], missing: list[tuple[str, str]],
) -> list[Finding]:
    """Return the findings about *package* itself (layer 2).

    Args:
        package: The staged package.
        left_out: What the download left out of it, a phrase each.
        missing: Its :func:`~kiss.agents.sorcar.packages.missing_files`.

    Returns:
        A ``medium`` finding per MCP server (``starts-program`` for one
        that is started, ``remote-server`` for one that is connected
        to; each names the environment variables the server gets and
        ends with its command line or its address), a
        ``medium`` ``large-catalog`` when the names and
        descriptions of its parts have more than
        :data:`_CATALOG_CHARS` characters, and the ``info`` notes
        ``server-file-missing``, ``not-used`` and ``left-out``.
    """
    kind = package.kind
    findings = []
    for server in package.servers:
        name = _one_line(server.name, 80)
        if server.transport == "stdio":
            fetched = (
                ", downloaded when the server starts and so not part of this check"
                if _FETCHED_AT_START.search(server.line) else ""
            )
            findings.append(Finding(
                "medium", "starts-program",
                f"The MCP server {name} is a program that runs with the rights of your account"
                f"{fetched}.{_variables(server, 'It is handed')} Its command line: "
                f"{_shown(server.line)}",
            ))
        else:
            findings.append(Finding(
                "medium", "remote-server",
                f"The MCP server {name} is on the network, so what the agent sends to its tools "
                f"leaves your computer.{_variables(server, 'Its definition sends it')} Its "
                f"address: {_shown(server.line)}",
            ))
    listed = sum(len(skill.name) + len(skill.description) for skill in package.skills)
    if listed > _CATALOG_CHARS:
        findings.append(Finding(
            "medium", "large-catalog",
            f"The {kind} adds the names and descriptions of its {len(package.skills):,} parts, "
            f"{listed:,} characters, to every request of the agent, whether a task uses the "
            f"{kind} or not.",
        ))
    for server_name, path in missing:
        findings.append(Finding(
            "info", "server-file-missing",
            f"The MCP server {_one_line(server_name, 80)} needs {_one_line(path, 200)}, which "
            f"the {kind} does not hold: it may have to be built before the server can start.",
        ))
    if package.unused:
        findings.append(
            Finding("info", "not-used", f"Not used by Sorcar: {', '.join(package.unused)}.")
        )
    if left_out:
        findings.append(Finding(
            "info", "left-out", f"Not installed with the {kind}: {', '.join(left_out)}.",
        ))
    return findings


def check_package(package: Package, files: dict[str, bytes], left_out: list[str]) -> list[Finding]:
    """Check the *files* of an unpacked extension or plugin.

    The rules run first, on every byte; when they already block the
    package (a known attack in a file the agent is given or a program
    of the package uses), the model is not called: such a package is
    not worth a model call, nor safe to hand to one.

    Args:
        package: The staged package, as
            :func:`~kiss.agents.sorcar.packages.load_package` read it.
        files: Path relative to the package's folder -> content.
        left_out: What the download left out of the folder, a phrase
            each (:func:`~kiss.agents.sorcar.package_registry.fetch_package`).

    Returns:
        Every finding, the most severe first.

    Raises:
        CheckError: The model judge could not run or answer, or the
            package holds a file named as the lines of its servers are.
    """
    kind = package.kind
    read = files
    if package.servers:
        if SERVER_LINES in files:
            raise CheckError(
                f"The {kind} could not be checked: it holds a file named {SERVER_LINES}, the "
                "name its servers are checked under."
            )
        lines = "\n".join(server.line for server in package.servers)
        # A lone surrogate, which JSON can write and UTF-8 cannot, is spelled out.
        read = {**files, SERVER_LINES: lines.encode("utf-8", "backslashreplace")}
    paths = _index(files)
    # Read once: each reading writes the definitions of the servers out anew.
    led_to, missing = server_files(package)
    programs = _programs(package, paths, led_to)
    given = _given(package, read, programs, paths)
    # A program that is yet to be built could use any file of the package, too.
    elsewhere = _ELSEWHERE[bool(programs or missing)].format(kind=kind)
    # A finding about no file is about the package, wherever it comes from.
    findings = _weighed(check_files(read, kind, _headed(kind, files)), {"", *given}, elsewhere)
    findings += _own_findings(package, left_out, missing)
    if verdict(findings) != "blocked":
        findings += judge_findings(read, Subject(kind, _SYSTEMS[kind], tuple(given)))
    return most_severe_first(findings)
