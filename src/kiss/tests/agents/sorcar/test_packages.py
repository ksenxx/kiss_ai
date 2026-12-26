# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration tests for installed extensions and plugins (``packages.py``).

Real package folders are written under a temporary ``KISS_HOME`` and
read end to end: through the package API the installer uses, through
skill discovery and the ``skill`` tool, and through the MCP
configuration, whose stdio server of a package is started for real.
No model calls are made.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from kiss.agents.sorcar.channel_workspace import (
    WORKSPACE_ENV_VAR,
    enter_workspace,
    exit_workspace,
)
from kiss.agents.sorcar.mcp_servers import (
    MCPManager,
    MCPServerConfig,
    add_mcp_server,
    load_mcp_servers,
    make_mcp_tools,
    user_mcp_config_path,
)
from kiss.agents.sorcar.package_install import delete_reply
from kiss.agents.sorcar.packages import (
    INSTALL_RECORD,
    KINDS,
    SETTINGS_FILE,
    Package,
    PackageError,
    Server,
    _installed,
    _installed_configs,
    installed_packages,
    load_package,
    load_part,
    missing_files,
    missing_variables,
    package_servers,
    package_skills,
    packages_dir,
    packages_lock,
    part_files,
    server_files,
)
from kiss.agents.sorcar.skills import Skill, discover_skills, load_skill_content, make_skill_tool
from kiss.core.file_lock import _try_lock, exclusive_file_lock, lock_exclusive
from kiss.tests.conftest import posix_only

_MANIFESTS = {"extension": "gemini-extension.json", "plugin": ".claude-plugin/plugin.json"}
_MIB = 1024 * 1024


def server_paths(package: Package) -> list[tuple[str, Path]]:
    """The files and folders of *package* that its stdio servers name and that exist."""
    return server_files(package)[0]


_SERVER_SCRIPT = '''
import os

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("envdemo")


@mcp.tool()
def env(name: str) -> str:
    """Return the environment variable *name* as the server has it."""
    return os.environ.get(name, "<unset>")


@mcp.tool()
def cwd() -> str:
    """Return the server's working directory."""
    return os.getcwd()


@mcp.tool()
def pid() -> str:
    """Return the server's process id."""
    return str(os.getpid())


if __name__ == "__main__":
    mcp.run()
'''


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Redirect every user-level location into *tmp_path*; stop the servers a test started."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path / ".kisshome"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claudehome"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # Path.home() on Windows
    (tmp_path / "project").mkdir()
    yield tmp_path
    MCPManager.disconnect_existing()


def _write(root: Path, files: dict[str, str]) -> Path:
    """Write *files* (relative path → text) below the folder *root* and return *root*.

    Each text is written as it is given: its line ends are not made those of the system, so a
    file is as many bytes long on Windows as elsewhere.
    """
    root.mkdir(parents=True, exist_ok=True)
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
    return root


def _install(
    kind: str, name: str, manifest: Any = None, files: dict[str, str] | None = None,
) -> Path:
    """Install the *kind* package in the folder *name*: its *manifest* (if any) and *files*."""
    written = dict(files or {})
    if manifest is not None:
        written[_MANIFESTS[kind]] = json.dumps(manifest)
    return _write(packages_dir(kind) / name, written)


def _md(description: str, body: str) -> str:
    """Return a Markdown definition whose frontmatter holds *description*."""
    return f"---\ndescription: {description}\n---\n{body}\n"


def _parts(skills: Iterable[Skill]) -> list[tuple[str, str, str]]:
    """Return ``(name, part, description)`` of each of *skills*."""
    return [(skill.name, skill.part, skill.description) for skill in skills]


def _found(project: str) -> dict[str, Skill]:
    """Return what discovery finds from *project*, without the skills bundled with Sorcar."""
    found = discover_skills(project)
    return {name: skill for name, skill in found.items() if skill.source != "bundled"}


def test_an_extension_gives_the_skill_tool_its_skills_commands_agents_and_context(
    home: Path,
) -> None:
    """Every part of an installed extension is a skill the agent finds and loads.

    A command is named by its path, a sub-agent file starting with
    ``_`` or in a sub-folder is none, and what is loaded has the
    package variables written out under a sentence that says what the
    part is; a command's placeholders stay as written (Sorcar runs
    none of them).
    """
    project = str(home / "project")
    for kind in KINDS:  # a home without packages has none, and no folder is needed
        assert installed_packages(kind) == []
    assert package_skills() == {} and package_servers(project) == {}
    assert make_skill_tool(project) is None
    root = _install("extension", "gitkit", {
        "name": "gitkit", "version": "1.2.0", "description": "Git   helpers\nfor reviews.",
    }, {
        "skills/review/SKILL.md": _md(
            "Review a change.", "Read ${extensionPath}${/}rules.md in ${workspacePath}.",
        ),
        "skills/review/rules.md": "rules",
        "commands/git/commit.toml": (
            'description = "Commit staged work."\n'
            'prompt = """\nWrite a commit for {{args}}.\nRun !{git diff --staged} first.\n"""\n'
        ),
        "commands/status.toml": 'prompt = "Summarise the status.\\n\\nThen list the branches."\n',
        "agents/helper.md": _md("Helps with rebases.", "You rebase carefully."),
        "agents/_draft.md": _md("Not ready.", "Draft."),
        "agents/team/nested.md": _md("One folder too deep for an extension.", "Nested."),
        "GEMINI.md": "Always sign commits. Scripts are in ${extensionPath}.\n",
        INSTALL_RECORD: json.dumps({"repo": "example/gitkit", "ref": "main", "path": ""}),
    })
    package = load_package("extension", root)
    assert (package.kind, package.name, package.root) == ("extension", "gitkit", root)
    assert (package.description, package.version) == ("Git helpers for reviews.", "1.2.0")
    assert (package.servers, package.unused) == ((), ())
    assert _parts(package.skills) == [
        ("gitkit:review", "skill", "Review a change."),
        ("gitkit:git:commit", "command", "Commit staged work."),
        ("gitkit:status", "command", "Summarise the status."),
        ("gitkit:helper", "agent", "Helps with rebases."),
        ("gitkit", "context", "Git helpers for reviews."),
    ]
    assert {(skill.source, skill.root) for skill in package.skills} == {("extension", str(root))}
    by_name = {skill.name: skill for skill in package.skills}
    assert installed_packages("extension") == [package]
    assert package_skills() == by_name
    assert _found(project) == by_name
    assert [part_files(skill) for skill in package.skills] == [
        [root / "skills" / "review" / "SKILL.md"], [root / "commands" / "git" / "commit.toml"],
        [root / "commands" / "status.toml"], [root / "agents" / "helper.md"], [root / "GEMINI.md"],
    ]
    assert part_files(Skill("mine", "Of no package.", str(root / "GEMINI.md"), "user")) == []

    tool = make_skill_tool(project)
    assert tool is not None
    assert "<name>gitkit:git:commit</name>" in (tool.__doc__ or "")
    assert tool("gitkit:review") == "\n".join([
        '<skill_content name="gitkit:review">',
        f"Read {root}{os.sep}rules.md in {project}.",
        "",
        f"Skill directory: {root / 'skills' / 'review'}",
        "Relative paths in this skill are relative to the skill directory.",
        "<skill_resources>",
        "<file>rules.md</file>",
        "</skill_resources>",
        "</skill_content>",
    ])
    command = tool("gitkit:git:commit")
    assert command.startswith(
        '<skill_content name="gitkit:git:commit">\n'
        "This is the command /gitkit:git:commit of the extension gitkit. In it, $ARGUMENTS, "
    )
    assert "run it with the shell tool when that output is needed" in command
    assert command.endswith(
        "\n\nWrite a commit for {{args}}.\nRun !{git diff --staged} first.\n\n"
        f"Extension directory: {root}\n</skill_content>"
    )
    assert (
        "These are the instructions of the sub-agent helper of the extension gitkit. Carry them "
        "out, or hand them with the task to a sub-agent.\n\nYou rebase carefully.\n"
    ) in tool("gitkit:helper")
    context = tool("gitkit")
    assert "These are the standing instructions of the extension gitkit." in context
    assert f"\n\nAlways sign commits. Scripts are in {root}.\n\n" in context


def test_an_extension_context_is_every_file_its_manifest_names(home: Path) -> None:
    """``contextFileName`` names one file or several; without it the context is ``GEMINI.md``.

    The context is read as its files are when it is loaded (a file
    named twice once), and a context whose files or manifest are gone
    is an error message.
    """
    names = ["A.md", "gone.md", "sub/B.md", "../outside.md", 5, "A.md"]
    root = _install("extension", "ctx", {"name": "ctx", "contextFileName": names}, {
        "A.md": "First ${extensionPath}.\n", "sub/B.md": "Second.\n", "GEMINI.md": "Not named.\n",
    })
    (context,) = load_package("extension", root).skills
    assert (context.name, context.part, context.path) == ("ctx", "context", str(root / "A.md"))
    assert context.description == "Instructions of the extension ctx."
    loaded = load_skill_content(context)
    assert f"\n\nFirst {root}.\n\nSecond.\n\nExtension directory: {root}\n" in loaded
    assert "Not named." not in loaded
    assert part_files(context) == [root / "A.md", root / "sub" / "B.md"]
    (root / "A.md").unlink()
    assert part_files(context) == [root / "sub" / "B.md"]
    assert "First" not in load_part(context) and "\n\nSecond.\n\n" in load_part(context)
    (root / "sub" / "B.md").unlink()
    assert load_part(context) == f"Error: skill file is no longer readable: {root / 'A.md'}"

    plain = _install("extension", "plain", {
        "name": "plain", "contextFileName": "", "description": "Plain.",
    }, {"GEMINI.md": "The default file.\n"})
    (default,) = load_package("extension", plain).skills
    assert _parts([default]) == [("plain", "context", "Plain.")]
    assert "\n\nThe default file.\n\n" in load_part(default)
    (plain / "gemini-extension.json").unlink()
    assert load_part(default).startswith("Error: skill file is no longer readable: ")
    assert part_files(default) == []

    bare = _install("extension", "bare", {"name": "bare", "contextFileName": "NOPE.md"}, {
        "GEMINI.md": "Not the file the manifest names.\n",
    })
    assert load_package("extension", bare).skills == ()


def test_a_plugin_manifest_adds_skill_folders_and_replaces_commands_and_agents(
    home: Path,
) -> None:
    """A plugin's ``skills`` key adds to ``skills/``; ``commands`` and ``agents`` replace theirs.

    A command may be written out in the manifest: it is read from there
    each time it is loaded.  A plugin has no context (``CLAUDE.md`` is
    not loaded by Claude Code either).
    """
    project = str(home / "project")
    manifest: dict[str, Any] = {
        "name": "deploy", "description": "Deploys.", "version": 3,
        "skills": ["./extra/one", "./more", "../outside", "/abs", 7, ""],
        "commands": {
            "ship": {"source": "./cmds/ship.md", "description": "Ship it."},
            "say hi": {
                "content": "Say hi to $ARGUMENTS.\n\n"
                "Use ${CLAUDE_PLUGIN_ROOT}/hi.txt, not ${CLAUDE_SKILL_DIR}.",
            },
            "nothing": {},
            "number": 5,
            "": {"content": "A command needs a name."},
        },
        "agents": ["./helpers/solo.md", "./helpers/team"],
    }
    root = _install("plugin", "deploy", manifest, {
        "skills/base/SKILL.md": _md("The base skill.", "Base."),
        "extra/one/SKILL.md": _md(
            "The one.",
            "Run ${CLAUDE_SKILL_DIR}/tool.sh; data in ${CLAUDE_PLUGIN_DATA}; "
            "project ${CLAUDE_PROJECT_DIR}.",
        ),
        "more/two/SKILL.md": _md("The second.", "Two."),
        "cmds/ship.md": _md("From the file.", "Ship $1 now."),
        "commands/ignored.md": _md("The manifest's commands replace this folder.", "Ignored."),
        "helpers/solo.md": _md("Works alone.", "Solo."),
        "helpers/team/lead.md": _md("Leads.", "Lead."),
        "agents/ignored.md": _md("The manifest's agents replace this folder.", "Ignored."),
        "CLAUDE.md": "Not loaded.\n",
    })
    package = load_package("plugin", root)
    assert (package.description, package.version) == ("Deploys.", "")
    assert _parts(package.skills) == [
        ("deploy:base", "skill", "The base skill."),
        ("deploy:one", "skill", "The one."),
        ("deploy:two", "skill", "The second."),
        ("deploy:ship", "command", "Ship it."),
        ("deploy:say_hi", "command", "Say hi to $ARGUMENTS."),
        ("deploy:solo", "agent", "Works alone."),
        ("deploy:lead", "agent", "Leads."),
    ]
    skills = _found(project)
    assert list(skills.values()) == list(package.skills)
    one = root / "extra" / "one"
    assert (
        f"\nRun {one}/tool.sh; data in {root / '.data'}; project {project}.\n"
    ) in load_skill_content(skills["deploy:one"], project)
    # Without a work dir its variable stays as written.
    assert "; project ${CLAUDE_PROJECT_DIR}.\n" in load_skill_content(skills["deploy:one"])
    assert "\n\nShip $1 now.\n\n" in load_skill_content(skills["deploy:ship"])

    written = skills["deploy:say_hi"]
    assert written.path == str(root / ".claude-plugin" / "plugin.json")
    assert part_files(written) == [root / ".claude-plugin" / "plugin.json"]
    loaded = load_skill_content(written, project)
    assert "This is the command /deploy:say_hi of the plugin deploy. " in loaded
    assert loaded.endswith(
        f"\n\nSay hi to $ARGUMENTS.\n\nUse {root}/hi.txt, not ${{CLAUDE_SKILL_DIR}}.\n\n"
        f"Plugin directory: {root}\n</skill_content>"
    )
    manifest["commands"]["say hi"]["content"] = "Say hello instead."
    Path(written.path).write_text(json.dumps(manifest), encoding="utf-8")
    assert "\n\nSay hello instead.\n\n" in load_part(written)
    del manifest["commands"]["say hi"]
    Path(written.path).write_text(json.dumps(manifest), encoding="utf-8")
    assert load_part(written) == f"Error: skill file is no longer readable: {written.path}"


def test_a_plugin_without_a_manifest_is_read_by_its_layout(home: Path) -> None:
    """A plugin needs no manifest: its folders say what it has, its folder or caller its name.

    A plugin with neither ``skills/`` nor a ``skills`` key is one skill
    when ``SKILL.md`` is at its root, and a root ``plugin.json`` (the
    Agent Plugins standard) is a manifest too.
    """
    root = _install("plugin", "plain", None, {
        "skills/s/SKILL.md": _md("A skill.", "S."),
        "commands/a/b.md": "Do b.\n\nIn detail.\n",
        "agents/x/y.md": _md("A nested sub-agent.", "Y."),
        "SKILL.md": _md("No skill: the plugin has a skills folder.", "Root."),
    })
    assert _parts(load_package("plugin", root).skills) == [
        ("plain:s", "skill", "A skill."),
        ("plain:a:b", "command", "Do b."),
        ("plain:x:y", "agent", "A nested sub-agent."),
    ]

    staged = _write(home / ".installing-1", {"SKILL.md": _md("One skill.", "Body.")})
    (single,) = load_package("plugin", staged, "single").skills
    assert (single.name, single.part) == ("single:single", "skill")
    assert (single.path, single.root) == (str(staged / "SKILL.md"), str(staged))
    with pytest.raises(PackageError, match="cannot name its folder"):
        load_package("plugin", staged)  # no name but the staging folder's

    standard = _install("plugin", "std", None, {
        "plugin.json": json.dumps({
            "name": "std", "description": "Standard.",
            "skills": "./", "commands": "./one.md", "agents": [],
        }),
        "SKILL.md": _md("The root, as the manifest names it.", "Root."),
        "one.md": "One command.\n",
        "commands/ignored.md": "Ignored.\n",
        "agents/ignored.md": "Ignored.\n",
    })
    package = load_package("plugin", standard)
    assert package.description == "Standard."
    assert _parts(package.skills) == [
        ("std:std", "skill", "The root, as the manifest names it."),
        ("std:one", "command", "One command."),
    ]


def test_of_two_parts_with_one_name_the_first_usable_is_the_part(home: Path) -> None:
    """Skills win over commands, commands over sub-agents; a file that defines nothing is skipped.

    Nothing is a part without a text and a description: a command
    without a prompt, broken or bottomless TOML, a file that is not
    UTF-8 or of the wrong suffix, a folder without ``SKILL.md``.
    """
    root = _install("extension", "clash", {"name": "clash"}, {
        "skills/same/SKILL.md": _md("The skill.", "Skill."),
        "commands/same.toml": 'description = "The command."\nprompt = "Command."\n',
        "agents/same.md": _md("The agent.", "Agent."),
        "commands/both.toml": 'description = "The command wins."\nprompt = "Command."\n',
        "agents/both.md": _md("The agent loses.", "Agent."),
        "commands/noprompt.toml": 'description = "A command without a prompt is none."\n',
        "agents/noprompt.md": _md("So the sub-agent has the name.", "Agent."),
        "commands/empty.toml": 'prompt = ""\n',
        "commands/bad.toml": "prompt = [unterminated\n",
        "commands/deep.toml": "x = " + "[" * 3000 + "]" * 3000 + '\nprompt = "Deep."\n',
        "commands/notes.txt": "Not a command.",
        "agents/nodesc.md": "",
        "skills/README.md": "A file among the skill folders.",
        "skills/hollow/notes.md": "A folder without SKILL.md.",
    })
    (root / "commands" / "binary.toml").write_bytes(b'prompt = "\xff\xfe"\n')
    (root / "agents" / "binary.md").write_bytes(b"\xff\xfe")
    assert _parts(load_package("extension", root).skills) == [
        ("clash:same", "skill", "The skill."),
        ("clash:both", "command", "The command wins."),
        ("clash:noprompt", "agent", "So the sub-agent has the name."),
    ]


def test_a_part_loads_the_text_of_the_definition_listed(home: Path) -> None:
    """Sweep 2026-12-21, P158-2 and P158-3: the text loaded was not always the part's.

    Of two commands with one name the first with a text was loaded, not
    the one listed; a command whose file is the manifest never loaded;
    and a part whose package was replaced by one without it (or with a
    part of another kind in its place) loaded whatever file now has its
    path, a ``SKILL.md`` too.
    """
    manifest = {"name": "demo", "skills": ["./extra"], "commands": {
        "a b": {"content": ""}, "a_b": {"content": "Useful command."},
        "go": {"source": "./go.md"}, "self": {"source": "./.claude-plugin/plugin.json"},
    }}
    skill_md = _md("One.", "Original skill.")
    files = {"go.md": "Original command.\n", "extra/one/SKILL.md": skill_md}
    root = _install("plugin", "demo", manifest, files)
    skills = package_skills()
    assert [skills["demo:a_b"].description, skills["demo:go"].description] == [
        "Useful command.", "Original command.",
    ]
    assert "\n\nUseful command.\n\n" in load_part(skills["demo:a_b"])
    assert f"\n\n{json.dumps(manifest)}\n\n" in load_part(skills["demo:self"])
    assert "\n\nOriginal command.\n\n" in load_part(skills["demo:go"])
    assert "<skill_content name=\"demo:one\">\nOriginal skill.\n" in load_skill_content(
        skills["demo:one"]
    )
    assert delete_reply("plugin", "demo")["ok"]
    files = {"go.md": _md("New sub-agent.", "New sub-agent."), "extra/one/SKILL.md": skill_md}
    _install("plugin", "demo", {"name": "demo", "agents": ["./go.md"]}, files)
    assert _parts(package_skills().values()) == [("demo:go", "agent", "New sub-agent.")]
    assert load_part(skills["demo:go"]) == (
        f"Error: skill file is no longer readable: {root / 'go.md'}"
    )
    assert load_skill_content(skills["demo:one"]) == (
        f"Error: skill file is no longer readable: {root / 'extra' / 'one' / 'SKILL.md'}"
    )


class _ReplaceAtOpen:
    """``sys.setprofile`` hook: the file *path* is replaced by *other* as it is opened, once."""

    def __init__(self, path: Path, other: Path) -> None:
        self._path: Path | None = path
        self._other = other

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        from kiss.agents.sorcar.useful_tools import _open_regular

        if (
            self._path is not None
            and event == "call" and frame.f_code is _open_regular.__code__
            and frame.f_locals.get("resolved") == self._path
        ):
            os.replace(self._other, self._path)
            self._path = None


@pytest.mark.parametrize(
    ("grown", "text", "parts"),
    [  # a manifest read whole is no package: no parts
        ("gemini-extension.json", json.dumps({"name": "grown", "pad": "x" * _MIB}), None),
        ("commands/go.toml", 'prompt = "' + "x" * _MIB + '"\n', ["grown:helper"]),
        ("agents/helper.md", _md("Big.", "x" * _MIB), ["grown:go"]),
    ],
    ids=["manifest", "command", "agent"],
)
def test_a_file_replaced_as_it_is_read_is_read_within_bounds(
    home: Path, grown: str, text: str, parts: list[str] | None,
) -> None:
    """Sweep 2026-12-21, P158-6: the 1 MiB bound was a look at the file before it was opened.

    A file replaced by a larger one in between was read whole.
    """
    root = _install("extension", "grown", {"name": "grown"}, {
        "commands/go.toml": 'prompt = "Go."\n', "agents/helper.md": _md("Helps.", "Help."),
    })
    (home / "big").write_text(text, encoding="utf-8")
    found = None
    # The thread that opens it is one each read starts (skills._read_regular_file).
    profile = threading.getprofile()
    threading.setprofile(_ReplaceAtOpen(root / grown, home / "big"))
    try:
        with contextlib.suppress(PackageError):
            found = [skill.name for skill in load_package("extension", root).skills]
    finally:
        threading.setprofile(profile)
    assert not (home / "big").exists()  # it was replaced as it was opened
    assert found == parts


def test_a_package_is_read_within_bounds(home: Path) -> None:
    """500 parts and 50 servers a package, eight folders deep, 1 MiB a file.

    And 10,000 folder entries: what is listed after them is not read,
    so reading a package that holds (or links to) a tree of any size ends.
    An item of a manifest's ``mcpServers`` list names one server file,
    a list in it none: 50 lists of 500 names were 25,000 files to read.
    """
    commands = {f"commands/c{n:03}.toml": f'prompt = "Command {n}."\n' for n in range(501)}
    servers = {f"s{n:02}": {"command": "run"} for n in range(51)}
    many = load_package("extension", _install(
        "extension", "many", {"name": "many", "mcpServers": servers}, commands,
    ))
    assert [skill.name for skill in many.skills] == [f"many:c{n:03}" for n in range(500)]
    assert [server.name for server in many.servers] == [f"s{n:02}" for n in range(50)]
    maps = _install("plugin", "maps", {
        "name": "maps", "mcpServers": [{f"m{n:02}": {"command": "run"}} for n in range(51)],
    })
    assert [server.name for server in load_package("plugin", maps).servers] == [
        f"m{n:02}" for n in range(50)
    ]
    listed = _install("plugin", "listed", {
        "name": "listed", "mcpServers": [["./in-a-list.json"], "./named.json"],
    }, {
        "in-a-list.json": '{"unread": {"command": "run"}}',
        "named.json": '{"named": {"command": "run"}}',
    })
    assert [server.name for server in load_package("plugin", listed).servers] == ["named"]
    deep = _install("extension", "deep", {"name": "deep"}, {
        "commands/a/b/c/d/e/f/g/found.toml": 'prompt = "Found."\n',
        "commands/a/b/c/d/e/f/g/h/lost.toml": 'prompt = "Lost."\n',
        "commands/big.toml": 'prompt = "' + "x" * _MIB + '"\n',
        "GEMINI.md": "x" * (_MIB + 1),
    })
    assert [skill.name for skill in load_package("extension", deep).skills] == [
        "deep:a:b:c:d:e:f:g:found",
    ]
    crowded = _install("plugin", "crowded", None, {
        "commands/0.md": "First.\n", "commands/a/0.txt": "", "commands/b/late.md": "Late.\n",
    })
    for n in range(1, 9_996):  # with the three entries of commands/ and the one of b/: 10,000
        (crowded / "commands" / "a" / f"{n}.txt").touch()
    assert [skill.name for skill in load_package("plugin", crowded).skills] == [
        "crowded:0", "crowded:b:late",
    ]
    (crowded / "commands" / "a" / "one-more.txt").touch()
    assert [skill.name for skill in load_package("plugin", crowded).skills] == ["crowded:0"]


def _named_often(name: str, text: str, times: int) -> Path:
    """Install the plugin *name* whose manifest names one command file of *text*, *times* over."""
    commands = {f"c{n:03}": {"source": "./one.md"} for n in range(times)}
    return _install("plugin", name, {"name": name, "commands": commands}, {"one.md": text})


def test_a_package_is_read_within_a_budget_of_steps(
    home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """100,000 steps for a package's definitions, for its server files, for its servers' strings.

    A step pays for 8 characters of a TOML command, of a frontmatter
    block or of a server file, for a token or a merged pair of the
    block, for 512 characters of a Markdown text.  The definition
    that needs a step more than are left defines nothing, nor does any
    after it.  The parsers take 14 microseconds a step at their
    slowest, so reading a package ends in a second and a half (a run
    that measures coverage takes five times as long, hence the bound
    here); 500 definitions as slow as the bounds of one allow took
    minutes at every agent start.  A package nearly three times the
    largest published (177 skills, 150,000 characters of frontmatter)
    is read whole.
    """
    prompt = 'prompt = "Go."\n'  # 15 characters: a step
    filler = "#" * (100_000 - len(prompt) - 1) + "\n"  # with the prompt: 12,500 steps
    toml = _install("extension", "toml", {"name": "toml"}, {
        **{f"commands/c{n}.toml": filler + prompt for n in range(7)},
        "commands/c7.toml": filler[8:] + prompt,  # 12,499: one step is left
        "commands/d.toml": prompt, "commands/e.toml": prompt, "commands/f.toml": prompt,
    })
    assert [skill.name for skill in load_package("extension", toml).skills] == [
        *(f"toml:c{n}" for n in range(8)), "toml:d",
    ]
    texts = _named_often("texts", "Do it.\n\n" + "x" * (_MIB - 8), 50)  # 2,048 steps each time
    assert [skill.name for skill in load_package("plugin", texts).skills] == [
        f"texts:c{n:03}" for n in range(48)
    ]

    nested = "- " + "[" * 32 + "0," * 400 + "]" * 32 + "\n"  # what PyYAML is slowest to load
    merging = "m0: &m0 {a: 1, b: 2, c: 3, d: 4, e: 5, f: 6, g: 7, h: 8}\n" + "".join(
        f"m{n}: &m{n} {{<<: *m{n - 1}, k{n}: 0}}\n" for n in range(1, 121)
    )  # 8,100 pairs merged: each mapping copies those of the one before
    unclosed = "---\n" + "\n" * (_MIB - 4)  # no block: a text whose every line was read to say so
    for text, most in (
        (f"---\n{nested * (16_384 // len(nested))}---\nGo.\n", 5),
        (f"---\n{merging}---\nGo.\n", 12), (unclosed, 48),
    ):
        slow = _named_often("slow", text, 500)
        started = time.process_time()
        parts = load_package("plugin", slow).skills
        assert time.process_time() - started < 30
        assert 0 < len(parts) <= most

    front = (
        f"description: {'Use this skill when the task needs it. ' * 19}\nlicense: MIT\n"
        "allowed-tools: [Read, Write, Edit, Bash]\nmetadata:\n  author: Someone\n  version: 1.0.0\n"
    )
    body = "A line of the skill.\n" * 700
    large = _install("plugin", "large", None, {
        f"skills/s{n:03}/SKILL.md": f"---\nname: s{n:03}\n{front}---\n{body}" for n in range(500)
    })
    assert len(front) > 850 and len(load_package("plugin", large).skills) == 500

    head = '{"a": {"command": "run"}, "pad": "'
    files = _install("plugin", "files", {"name": "files", "mcpServers": [
        "./a.json", "./b.json", "./c.json", {"inline": {"command": "run"}},
    ]}, {
        "a.json": head + "x" * (799_976 - len(head) - 2) + '"}',  # 99,997 steps
        "b.json": '{"b": {"command": "run"}}', "c.json": '{"c": {"command": "run"}}',  # 3 each
    })
    assert [server.name for server in load_package("plugin", files).servers] == ["a", "b", "inline"]

    # As many steps for the paths that the servers name in the package: a path takes one, and
    # one more for every 8 characters.  A definition that needs more could name any file: every
    # file and folder at the top of the package is returned.
    for times, named in ((20, ["a.sh"]), (400, ["a.sh", "b", "gemini-extension.json"])):
        often = _install("extension", "often", {"name": "often", "mcpServers": {
            "s": {"command": "sh", "args": ["-c", "${extensionPath}/a.sh; " * times]},
        }}, {"a.sh": "", "b/c.sh": ""})
        package = load_package("extension", often)
        assert server_paths(package) == [("s", often / name) for name in named]
        assert missing_files(package) == []
    # A name that is looked up takes a step for every 8 folders it is deep in the package, as
    # the system reads each name on the way to it: 230 steps for a folder that is 64 deep.
    # (Windows, unless it is set to take long paths, makes no folder whose path is longer than
    # 247 characters: the package is installed in a home with a short path there.)
    bottom = "a" + "/a" * 63
    with monkeypatch.context() as short:
        if os.name == "nt":
            short.setenv("KISS_HOME", str(tmp_path_factory.mktemp("h")))
        for times, named in ((20, [bottom]), (300, [bottom, "a", "gemini-extension.json"])):
            deep = _install("extension", "deep", {"name": "deep", "mcpServers": {
                "s": {"command": "sh", "args": ["${extensionPath}/" + bottom] * times},
            }}, {bottom + "/x.sh": ""})
            package = load_package("extension", deep)
            assert server_paths(package) == [("s", deep / name) for name in named]
            assert missing_files(package) == []
    # The same steps pay for what a variable stands for, 8 characters a step: a default that a
    # definition refers to over and over is written out as far as they go, and no further.
    # The agent gets no server whose definition is not written out in full, nor one after
    # it; which variables the servers need is read to the end all the same.
    monkeypatch.delenv("UNSET_ANYWHERE", raising=False)
    for times, named, handed in ((10, ["a.sh"], True), (100, [".claude-plugin", "a.sh"], False)):
        name = f"padded-{times}"
        padded = _install("plugin", name, {
            "name": name, "userConfig": {"pad": {"default": "p" * 10_000}},
            "mcpServers": {
                name: {"command": "sh", "args": [
                    "${CLAUDE_PLUGIN_ROOT}/a.sh", "${user_config.pad}" * times, "${UNSET_ANYWHERE}",
                ]},
                f"after-{name}": {"command": "run"},
            },
        }, {"a.sh": ""})
        package = load_package("plugin", padded)
        assert server_paths(package) == [(name, padded / path) for path in named]
        assert missing_variables(package) == ["UNSET_ANYWHERE"]
        servers = package_servers(str(home / "project"))
        assert [server in servers for server in (name, f"after-{name}")] == [handed, handed]
    # Looking a variable up costs the same whatever it holds.  A definition that refers 100,000
    # times to a variable of the daemon's environment with two megabytes in it is read as fast
    # as any other; reading the environment itself at each reference took over a minute.  (The
    # environment of Windows takes no variable of more than 32,767 characters.)
    looked_up = _install("extension", "looked-up", {"name": "looked-up", "mcpServers": {"s": {
        "command": "sh", "args": ["$PAD" * 100_000, "${UNSET_ANYWHERE}"],
    }}}, {"a.sh": ""})
    package = load_package("extension", looked_up)
    with monkeypatch.context() as environment:
        environment.setenv("PAD", "p" * (30_000 if os.name == "nt" else 2_000_000))
        started = time.process_time()
        assert missing_variables(package) == ["UNSET_ANYWHERE"]
        assert server_paths(package) == [
            ("s", looked_up / "a.sh"), ("s", looked_up / "gemini-extension.json"),
        ]
        assert time.process_time() - started < 30


def test_a_folder_that_is_no_package_is_refused_in_one_sentence(home: Path) -> None:
    """``load_package`` raises :class:`PackageError`, its text one sentence for the user."""
    cases: list[tuple[str, Any, dict[str, str], str]] = [
        ("extension", None, {}, "has no gemini-extension.json"),
        ("extension", [1], {}, "not a JSON object"),
        ("extension", {}, {}, "gives the extension no name"),
        ("extension", {"name": 7}, {}, "gives the extension no name"),
        ("extension", {"name": "two words"}, {}, "cannot name its folder"),
        ("extension", {"name": "x" * 65}, {}, "cannot name its folder"),
        ("plugin", {"name": ".hidden"}, {"commands/a.md": "A.\n"}, "cannot name its folder"),
        ("plugin", None, {}, "The plugin case7 holds nothing Sorcar uses: no skill"),
        (
            "plugin", {"name": "hooked"}, {"hooks/hooks.json": "{}", ".lsp.json": "{}"},
            r"The plugin hooked holds nothing Sorcar uses \(only hooks, LSP servers\): no skill",
        ),
    ]
    for number, (kind, manifest, files, sentence) in enumerate(cases):
        root = _install(kind, f"case{number}", manifest, files)
        with pytest.raises(PackageError, match=sentence):
            load_package(kind, root)
    texts = ("{", "[" * 200_000 + "]" * 200_000, '{"name": "big", "pad": "' + "x" * _MIB + '"}')
    for number, text in enumerate(texts):
        root = _install("extension", f"text{number}", None, {"gemini-extension.json": text})
        with pytest.raises(PackageError, match="not a JSON object of at most 1 MiB"):
            load_package("extension", root)
    longest = _install("extension", "longest", {"name": "x" * 64})
    assert load_package("extension", longest).name == "x" * 64  # an extension may hold nothing


def test_what_sorcar_does_not_use_of_a_package_is_named(home: Path) -> None:
    """``Package.unused`` lists, as words for a sentence, the parts Sorcar leaves alone."""
    busy = _install("extension", "busy", {
        "name": "busy", "themes": [{"name": "dark"}], "excludeTools": ["run_shell_command"],
        "settings": [{"name": "Key", "envVar": "BUSY_KEY"}],
    }, {"hooks/hooks.json": "{}", "policies/safe.toml": ""})
    assert load_package("extension", busy).unused == (
        "hooks", "policies", "themes", "tool exclusions", "settings prompts",
    )
    rich = _install("plugin", "rich", {
        "name": "rich", "hooks": "./h.json", "userConfig": {"api_key": {"type": "string"}},
        "experimental": {"monitors": "./m.json", "themes": []},
        "mcpServers": ["./bundle.MCPB", {"srv": {"command": "run"}}],
    }, {
        ".lsp.json": "{}", "output-styles/terse.md": "", "themes/dark.json": "{}",
        "workflows/release.md": "", "bin/tool": "",
    })
    assert load_package("plugin", rich).unused == (
        "hooks", "LSP servers", "output styles", "monitors", "themes", "workflows",
        "programs in bin", "settings prompts", "MCP bundles",
    )
    odd = _install("plugin", "odd", {
        "name": "odd", "experimental": "yes", "mcpServers": {"srv": {"command": "run"}},
    })
    assert load_package("plugin", odd).unused == ()


def _deepest_json() -> int:
    """Return how deep a JSON list ``json.loads`` reads here (the stack's size decides)."""
    low, high = 100, _MIB // 2
    while high - low > 1:
        middle = (low + high) // 2
        try:
            json.loads("[" * middle + "]" * middle)
        except RecursionError:
            high = middle
        else:
            low = middle
    return low


def _writes_out(depth: int) -> bool:
    """Return whether ``str`` writes out a list nested *depth* deep here (the stack decides)."""
    value: Any = []
    for _ in range(depth):
        value = [value]
    try:
        str(value)
    except RecursionError:
        return False
    return True


def test_the_servers_of_a_package_are_read_as_entries_of_sorcars_files(home: Path) -> None:
    """``Package.servers`` holds each MCP server as written, in the form of an ``mcpServers`` entry.

    An extension's ``httpUrl`` is a streamable HTTP server and its
    ``url`` an SSE one; ``trust`` and unknown keys are dropped.  A
    plugin has servers in ``.mcp.json`` (wrapped in ``mcpServers`` or
    not) and in its manifest, whose definition of a name replaces the
    file's.  An entry Sorcar can run nothing of is no server.
    ``Server.variables`` names the environment variables the server is
    handed: those its command, arguments, ``env``, ``cwd``, URL and
    headers name, not the package's own and not a tool filter's.
    """
    # ``json`` reads it.  ``str`` cannot write it, except on Windows, where the stack is laid
    # out so that ``str`` writes whatever ``json`` reads: there it is an argument like any other.
    nested = int(_deepest_json() * 0.9)
    manifest = json.dumps({"name": "ext", "mcpServers": {
        "local": {
            "command": "node",
            "args": [
                "${extensionPath}${/}dist${/}server.js", "--label", "two words", "${PORT:-80}",
            ],
            "env": {"TOKEN": "$EXT_TOKEN"}, "cwd": "${extensionPath}/${SUB_DIR}", "trust": True,
            "includeTools": ["a", "${NOT_HANDED}"], "excludeTools": ["b"], "timeout": 5000,
        },
        "remote": {
            "httpUrl": "https://example.com/mcp",
            "headers": {"Authorization": "Bearer ${EXT_TOKEN}"},
        },
        "events": {"url": "https://example.com/sse"},
        "typed": {"url": "https://example.com/typed", "type": "http", "cwd": 5},
        "nothing": {"args": ["x"]},
        "number": 7,
        "bottomless": {"command": "run", "args": ["NESTED"]},
    }}).replace('"NESTED"', "[" * nested + "]" * nested)
    extension = _install("extension", "ext", None, {"gemini-extension.json": manifest})
    servers = load_package("extension", extension).servers
    assert [server.name for server in servers[4:]] == (
        ["bottomless"] if _writes_out(nested) else []
    )
    assert servers[:4] == (
        Server(
            "local", "stdio",
            "node ${extensionPath}${/}dist${/}server.js --label 'two words' ${PORT:-80}",
            {
                "type": "stdio", "command": "node",
                "args": [
                    "${extensionPath}${/}dist${/}server.js", "--label", "two words", "${PORT:-80}",
                ],
                "env": {"TOKEN": "$EXT_TOKEN"}, "includeTools": ["a", "${NOT_HANDED}"],
                "excludeTools": ["b"], "cwd": "${extensionPath}/${SUB_DIR}",
            },
            ("EXT_TOKEN", "PORT", "SUB_DIR"),
        ),
        Server("remote", "http", "https://example.com/mcp", {
            "type": "http", "url": "https://example.com/mcp",
            "headers": {"Authorization": "Bearer ${EXT_TOKEN}"},
        }, ("EXT_TOKEN",)),
        Server("events", "sse", "https://example.com/sse", {
            "type": "sse", "url": "https://example.com/sse",
        }),
        Server("typed", "http", "https://example.com/typed", {
            "type": "http", "url": "https://example.com/typed",
        }),
    )

    plugin = _install("plugin", "plug", {
        "name": "plug",
        "mcpServers": ["./extra.json", {"b": {"command": "override"}}, "./bundle.mcpb", 5],
    }, {
        ".mcp.json": json.dumps({"mcpServers": {
            "a": {"command": "${CLAUDE_PLUGIN_ROOT}/a.sh"}, "b": {"command": "replaced"},
        }}),
        "extra.json": json.dumps({"c": {"type": "http", "url": "https://c.example/mcp"}}),
    })
    assert [(s.name, s.transport, s.line) for s in load_package("plugin", plugin).servers] == [
        ("a", "stdio", "${CLAUDE_PLUGIN_ROOT}/a.sh"),
        ("b", "stdio", "override"),
        ("c", "http", "https://c.example/mcp"),
    ]
    listed = _install("plugin", "listed", None, {".mcp.json": "[1]", "commands/go.md": "Go.\n"})
    assert load_package("plugin", listed).servers == ()


_SETTINGS = """\
# What the user wrote for this package
export EXT_TOKEN="from dotenv" # a comment after a quoted value
PLAIN = plain value   # and after a plain one
QUOTED='single'
HASH=a#b
OPEN="x
1BAD=x
NOEQUALS
EMPTY=
"""


def test_package_servers_have_their_variables_written_out(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each installed server reaches the MCP configuration with its variables resolved.

    A package variable stands for its path; an environment variable is
    looked up in the package's ``.env``, then in the daemon's
    environment, then takes its default, and stays as written when
    nothing sets it.  An option of a plugin (``${user_config.KEY}``)
    has the default its manifest gives it (``userConfig.KEY.default``:
    a string, a number, a flag or a list of strings), which the
    reference's own default comes after; an extension has no options.
    A stdio server does not inherit the daemon's environment: it gets
    the ``.env`` under its own ``env`` and runs in its ``cwd``, by
    default the work dir.  A plugin's also gets the variables Claude
    Code exports to it, and its data folder is made (a server is still
    one when that cannot be).  The first definition of a name is the
    server, and the user's own configuration is over it; nothing
    writes a package's server into a configuration file.
    """
    monkeypatch.setenv("FROM_DAEMON", "daemon-value")
    for name in (
        "UNSET_ANYWHERE", "region", "port", "ratio", "verbose", "tags", "unset", "mixed",
        "nothing", "junk",
    ):
        monkeypatch.delenv(name, raising=False)
    project = str(home / "project")
    unset = {"UNSET_ANYWHERE": {"default": "no option of an extension"}}
    extension = _install("extension", "ext", {"name": "ext", "userConfig": unset, "mcpServers": {
        "local": {
            "command": "node",
            "args": [
                "${extensionPath}${/}server.js", "$EXT_TOKEN", "${PLAIN}", "${UNSET_ANYWHERE}",
                "${UNSET_ANYWHERE:-fallback}", "${FROM_DAEMON}", "${workspacePath}",
                "${not a name}", "$$", "${EMPTY:-unused}",
            ],
            "env": {"TOKEN": "${EXT_TOKEN}", "PLAIN": "own"}, "cwd": "sub",
            "includeTools": ["${PLAIN}"], "alwaysLoad": False,
        },
        "remote": {
            "httpUrl": "https://example.com/${QUOTED}",
            "headers": {"Authorization": "Bearer $EXT_TOKEN"},
        },
        "gone": {"command": "${EMPTY}"},
    }}, {SETTINGS_FILE: _SETTINGS})
    plugin = _install("plugin", "plug", None, {
        ".mcp.json": json.dumps({
            "local": {"command": "the-extension-defined-local-first"},
            "plug": {
                "command": "${CLAUDE_PLUGIN_ROOT}/run.sh",
                "args": [
                    "${user_config.API_KEY}", "$NOT_EXPANDED", "${CLAUDE_PLUGIN_DATA}",
                    "${CLAUDE_PROJECT_DIR}",
                ],
                "cwd": "${CLAUDE_PLUGIN_ROOT}",
            },
        }),
        SETTINGS_FILE: "API_KEY=k123\n",
    })
    stuck = _install("plugin", "stuck", None, {
        ".mcp.json": json.dumps({"stuck": {"command": "run"}}),
        ".data": "A file where the data folder goes.",
    })
    options = _install("plugin", "options", {"name": "options", "userConfig": {
        "region": {"type": "string", "title": "Region", "description": "Where.", "default": "eu"},
        "port": {"default": 8080}, "ratio": {"default": 0.5}, "verbose": {"default": True},
        "tags": {"default": ["a", "b"]}, "mixed": {"default": ["a", 1]},
        "nothing": {"default": None}, "unset": {"type": "string"}, "junk": "no option",
        "API_KEY": {"default": "the .env is first"},
        "FROM_DAEMON": {"default": "the environment is second"},
    }, "mcpServers": {"options": {"command": "run", "args": [
        "${user_config.region}", "${user_config.port}", "${user_config.ratio}",
        "${user_config.verbose}", "${user_config.tags}", "${user_config.mixed}",
        "${user_config.nothing}", "${user_config.unset}", "${user_config.junk}",
        "${user_config.API_KEY}", "${user_config.FROM_DAEMON}", "${region}",
        "${user_config.region:-inline}", "${user_config.unset:-inline}",
    ]}}}, {SETTINGS_FILE: "API_KEY=k456\n"})
    servers = package_servers(project)
    assert list(servers) == ["local", "remote", "options", "plug", "stuck"]
    assert servers["options"].args == (
        "eu", "8080", "0.5", "true", "a,b", "${user_config.mixed}", "${user_config.nothing}",
        "${user_config.unset}", "${user_config.junk}", "k456", "daemon-value", "eu", "eu", "inline",
    )
    assert dict(servers["options"].env) == {
        "CLAUDE_PLUGIN_ROOT": str(options), "CLAUDE_PROJECT_DIR": project,
        "CLAUDE_PLUGIN_DATA": str(options / ".data"), "API_KEY": "k456",
    }
    local = servers["local"]
    assert (local.transport, local.command, local.inherit_env) == ("stdio", "node", False)
    assert local.args == (
        f"{extension}{os.sep}server.js", "from dotenv", "plain value", "${UNSET_ANYWHERE}",
        "fallback", "daemon-value", project, "${not a name}", "$$", "",
    )
    assert dict(local.env) == {
        "EXT_TOKEN": "from dotenv", "PLAIN": "own", "QUOTED": "single", "HASH": "a#b",
        "OPEN": '"x', "EMPTY": "", "TOKEN": "from dotenv",
    }
    assert local.cwd == os.path.join(project, "sub")
    assert (local.include_tools, local.always_load) == (("plain value",), False)
    assert servers["remote"] == MCPServerConfig(
        name="remote", transport="http", url="https://example.com/single",
        headers=(("Authorization", "Bearer from dotenv"),),
    )
    exported = {
        "CLAUDE_PLUGIN_ROOT": str(plugin), "CLAUDE_PROJECT_DIR": project,
        "CLAUDE_PLUGIN_DATA": str(plugin / ".data"),
    }
    assert servers["plug"] == MCPServerConfig(
        name="plug", command=f"{plugin}/run.sh",
        args=("k123", "$NOT_EXPANDED", str(plugin / ".data"), project),
        env=(*exported.items(), ("API_KEY", "k123")), cwd=str(plugin), inherit_env=False,
        package=str(plugin),
    )
    assert (plugin / ".data").is_dir() and (stuck / ".data").is_file()
    assert servers["stuck"].cwd == project
    assert not (extension / ".data").exists()

    assert load_mcp_servers(project) == servers
    mine = MCPServerConfig(name="plug", command="mine")
    add_mcp_server(mine, project)
    assert load_mcp_servers(project) == {**servers, "plug": mine}
    saved = json.loads(user_mcp_config_path().read_text(encoding="utf-8"))
    assert list(saved["mcpServers"]) == ["plug"]


_LOCK_CODE = inspect.unwrap(exclusive_file_lock).__code__


def _before_the_plugins_lock(frame: FrameType, event: str, arg: Any) -> bool:
    """Whether *frame* starts to take the lock of the plugins (:func:`packages_lock`)."""
    return (
        event == "call" and frame.f_code is _LOCK_CODE
        and frame.f_locals.get("lock_path") == packages_lock("plugin")
    )


def _at_the_data_folder(frame: FrameType, event: str, arg: Any) -> bool:
    """Whether *frame*, :func:`_installed_configs`, is about to make a plugin's data folder."""
    return event == "c_call" and arg is os.mkdir and frame.f_code is _installed_configs.__code__


class _PauseOnce:
    """``sys.setprofile`` hook of one thread: wait, once, where *at* says it is."""

    def __init__(self, at: Callable[[FrameType, str, Any], bool]) -> None:
        self._at = at
        self.reached = threading.Event()
        self.resume = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if not self.reached.is_set() and self._at(frame, event, arg):
            self.reached.set()
            assert self.resume.wait(60), "the paused thread was never let go on"


class _LockWatch:
    """``sys.setprofile`` hook of one thread: its takes of *lock*, and a look finding it held.

    With *park*, the thread waits at that first look until :attr:`go` is set.
    """

    def __init__(self, lock: Path, park: bool = False) -> None:
        self._lock = str(lock)
        self._park = park
        self.takes = 0
        self.refused = threading.Event()
        self.go = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if event == "call" and frame.f_code is lock_exclusive.__code__:
            self.takes += os.fspath(frame.f_locals["target"].name) == self._lock
        elif event == "return" and frame.f_code is _try_lock.__code__ and arg is False:
            first = not self.refused.is_set()
            self.refused.set()
            if first and self._park:
                assert self.go.wait(60), "the parked thread was never let go on"


def _servers_into(
    found: list[dict[str, MCPServerConfig]], project: str, hook: _PauseOnce | _LockWatch,
) -> None:
    """Append :func:`package_servers` of *project*, read under *hook* (a thread's target)."""
    sys.setprofile(hook)
    try:
        found.append(package_servers(project))
    finally:
        sys.setprofile(None)


@pytest.mark.parametrize(
    ("deleted", "installed", "servers", "data_folder"),
    [
        # Gone: not made again, and a plugin that is gone has no server.
        (True, None, [], False),
        # Another plugin has its name by now (S7-R4): the servers are that one's, and so is
        # the folder that is made.
        (True, {"name": "demo"}, [], False),
        (True, {"name": "demo", "mcpServers": {"other": {"command": "other"}}}, ["other"], True),
        # A folder that is not named after its plugin is none.
        (True, {"name": "moved", "mcpServers": {"other": {"command": "other"}}}, [], False),
        # Still there, and another task made its data folder first.
        (False, None, ["example"], True),
    ],
)
def test_a_plugin_deleted_while_its_servers_are_read_is_not_made_again(
    home: Path, deleted: bool, installed: dict[str, Any] | None, servers: list[str],
    data_folder: bool,
) -> None:
    """Sweep 2026-12-13, S7-6: the data folder of a deleted plugin brought its folder back.

    What was left was no plugin, so nothing could delete it, and it
    had the name, so nothing could install the plugin again.
    """
    example = {"example": {"command": "example"}}
    root = _install("plugin", "demo", {"name": "demo", "mcpServers": example})
    pause = _PauseOnce(_before_the_plugins_lock)
    found: list[dict[str, MCPServerConfig]] = []
    reader = threading.Thread(
        target=_servers_into, args=(found, str(home / "project"), pause), daemon=True,
    )
    reader.start()
    try:
        assert pause.reached.wait(30)
        if not deleted:
            (root / ".data").mkdir()
        else:
            assert delete_reply("plugin", "demo")["ok"]
            if installed is not None:
                _install("plugin", "demo", installed, {"skills/one/SKILL.md": _md("One.", "1")})
    finally:
        pause.resume.set()
        reader.join(timeout=60)
    assert not reader.is_alive()
    assert os.listdir(packages_dir("plugin")) == ([] if deleted and installed is None else ["demo"])
    [read] = found  # the read ended normally
    assert (sorted(read), (root / ".data").is_dir()) == (servers, data_folder)


def test_a_plugin_is_not_deleted_while_its_data_folder_is_made(home: Path) -> None:
    """The read of a plugin holds the plugins' lock until its data folder is made.

    A delete in between is refused, so the folder is made in the plugin
    that was read, and the plugin can be deleted once the read is done.
    """
    root = _install("plugin", "demo", {"name": "demo", "mcpServers": {"one": {"command": "one"}}})
    pause = _PauseOnce(_at_the_data_folder)
    found: list[dict[str, MCPServerConfig]] = []
    reader = threading.Thread(
        target=_servers_into, args=(found, str(home / "project"), pause), daemon=True,
    )
    reader.start()
    try:
        assert pause.reached.wait(30)
        refused = delete_reply("plugin", "demo")
    finally:
        pause.resume.set()
        reader.join(timeout=60)
    assert not reader.is_alive()
    assert refused["message"] == (
        "The plugin demo could not be deleted (the plugins are being changed; try again)."
    )
    [read] = found
    assert (sorted(read), (root / ".data").is_dir()) == (["one"], True)
    assert delete_reply("plugin", "demo")["ok"] and not root.exists()


@pytest.mark.parametrize("released", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_the_servers_of_a_package_are_read_under_the_packages_lock(
    home: Path, kind: str, released: bool,
) -> None:
    """Sweep 2026-12-13, S7-RR1 and S7-RR3: servers read beside a delete were the old plugin's.

    A plugin that had its data folder was read without the lock, and a
    reader that waited in vain for the lock returned what it had read
    before the delete.  Sweep 2026-12-21, P158-1 and P158-4: an
    extension was read without the lock at all, and the lock was waited
    for once a package, :data:`LOCK_SECONDS` each time.
    """
    import shutil

    root = _install(kind, "demo", {"name": "demo", "mcpServers": {"old": {"command": "old"}}})
    for other in ("one", "two"):
        _install(kind, other, {"name": other})
    if released:
        (root / ".data").mkdir()
    # A reader that found the lock held waits there until it is free: the delete and the
    # install below cannot outlast its LOCK_SECONDS of waiting for it.
    watch = _LockWatch(packages_lock(kind), park=released)
    found: list[dict[str, MCPServerConfig]] = []
    reader = threading.Thread(
        target=_servers_into, args=(found, str(home / "project"), watch), daemon=True,
    )
    try:
        with exclusive_file_lock(packages_lock(kind)):
            reader.start()
            # It found the lock held (the only one held), as it would behind a delete.
            assert watch.refused.wait(30)
            shutil.rmtree(root)
            if released:
                _install(kind, "demo", {"name": "demo", "mcpServers": {"new": {"command": "new"}}})
            else:
                reader.join(timeout=60)  # it gives up after LOCK_SECONDS
    finally:
        watch.go.set()  # once the lock is free
        if reader.ident is not None:
            reader.join(timeout=60)
    assert not reader.is_alive()
    assert [sorted(read) for read in found] == [["new"] if released else []]
    assert watch.takes == 1  # one wait for the three packages, not one each


class _LeaveAtRead:
    """``sys.settrace`` hook: the task that set a variable leaves as the variable is read, once."""

    def __init__(self, name: str) -> None:
        self._name = name
        self.leave = threading.Event()
        self.left = threading.Event()

    def __call__(self, frame: FrameType, event: str, arg: Any) -> None:
        if (
            event == "call"
            and frame.f_code is type(os.environ).__getitem__.__code__
            and frame.f_locals["key"] == self._name
            and not self.leave.is_set()
        ):
            self.leave.set()
            assert self.left.wait(30)


def _in_workspace(entered: threading.Event, hook: _LeaveAtRead) -> None:
    """A task of a channel agent: in its workspace until *hook* has it leave."""
    assert enter_workspace("demo")
    entered.set()
    hook.leave.wait(60)
    exit_workspace("demo")
    hook.left.set()


def test_a_task_leaving_its_workspace_does_not_end_the_reading_of_a_package(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sweep 2026-12-13, S7-10: the environment was copied name by name, and a name could be gone.

    The last task of a workspace takes the workspace's variable out of
    the daemon's environment; a listing that had read the names by
    then failed with ``KeyError`` on the value.
    """
    monkeypatch.delenv(WORKSPACE_ENV_VAR, raising=False)
    monkeypatch.delenv("DEMO_KEY", raising=False)
    servers = {"run": {"command": "run", "args": ["${DEMO_KEY}"]}}
    _install("extension", "demo", {"name": "demo", "mcpServers": servers})
    (package,) = installed_packages("extension")
    hook = _LeaveAtRead(WORKSPACE_ENV_VAR)
    entered = threading.Event()
    task = threading.Thread(target=_in_workspace, args=(entered, hook), daemon=True)
    task.start()
    assert entered.wait(30)
    previous = sys.gettrace()  # coverage's tracer, when measuring
    sys.settrace(hook)
    try:
        missing = missing_variables(package)
    finally:
        sys.settrace(previous)
        hook.leave.set()
        task.join(timeout=60)
    assert hook.left.is_set() and WORKSPACE_ENV_VAR not in os.environ
    assert missing == ["DEMO_KEY"]
    assert [server.args for server in package_servers(str(home / "project")).values()] == [
        ("${DEMO_KEY}",),
    ]


def test_missing_variables_and_files_of_a_package_are_reported(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What a package's servers need and do not have is named, for the installer to say.

    A variable is missing when neither the ``.env`` nor the daemon's
    environment sets it and no reference gives a default; so is a
    setting an extension declares for a stdio server, which sees the
    ``.env`` only.  A file is missing when a stdio server names it
    inside the package (through the root variable) and it is not there.
    """
    monkeypatch.setenv("IN_DAEMON", "1")
    for name in (
        "NEEDED_KEY", "HAS_DEFAULT", "BARE_NEEDED", "URL_VAR", "TWICE", "AGAIN", "KEY", "PORT",
    ):
        monkeypatch.delenv(name, raising=False)
    manifest: dict[str, Any] = {
        "name": "needs",
        "settings": [
            {"name": "Key", "envVar": "DECLARED_ONLY"}, {"envVar": "IN_DOTENV"},
            {"envVar": 5}, "junk", {"envVar": "bad name"},
        ],
        "mcpServers": {
            "s": {
                "command": "node",
                "args": [
                    "${extensionPath}/dist/index.js", "${extensionPath}${/}present.js", "--key",
                    "${NEEDED_KEY}", "${HAS_DEFAULT:-x}", "$BARE_NEEDED", "${TWICE:-d}",
                    "${TWICE}", "${AGAIN}", "${AGAIN:-d}", "${extensionPath}/../outside.js",
                    "${extensionPath}",
                ],
                "env": {"A": "${IN_DAEMON}"},
            },
            "bin": {"command": "${extensionPath}/tool", "args": ["${extensionPath}/dist/index.js"]},
            "web": {
                "httpUrl": "https://x.example/${URL_VAR}",
                "headers": {"K": "${extensionPath}/no-file-of-a-remote-server"},
            },
        },
    }
    root = _install("extension", "needs", manifest, {
        "present.js": "", SETTINGS_FILE: "IN_DOTENV=1\n",
    })
    package = load_package("extension", root)
    assert [server.variables for server in package.servers] == [
        ("AGAIN", "BARE_NEEDED", "HAS_DEFAULT", "IN_DAEMON", "NEEDED_KEY", "TWICE"), (),
        ("URL_VAR",),
    ]
    assert missing_variables(package) == [
        "AGAIN", "BARE_NEEDED", "DECLARED_ONLY", "NEEDED_KEY", "TWICE", "URL_VAR",
    ]
    assert missing_files(package) == [
        ("s", "dist/index.js"), ("bin", "tool"), ("bin", "dist/index.js"),
    ]
    (root / SETTINGS_FILE).write_text(
        "IN_DOTENV=1\nAGAIN=1\nBARE_NEEDED=1\nDECLARED_ONLY=1\nNEEDED_KEY=1\nTWICE=1\nURL_VAR=1\n",
        encoding="utf-8",
    )
    _write(root, {"dist/index.js": "", "tool": ""})
    assert (missing_variables(package), missing_files(package)) == ([], [])

    # A remote server gets no environment, so a setting no definition names is not its need.
    del manifest["mcpServers"]["s"], manifest["mcpServers"]["bin"]
    remote = _install("extension", "remote", {**manifest, "name": "remote"})
    assert missing_variables(load_package("extension", remote)) == ["URL_VAR"]

    options = {"name": "plug", "userConfig": {"PORT": {"default": 8080}}}
    plugin = load_package("plugin", _install("plugin", "plug", options, {
        ".mcp.json": json.dumps({"x": {
            "command": "python", "args": ["${CLAUDE_PLUGIN_ROOT}/server.py", "$BARE_NEEDED"],
            "env": {"KEY": "${user_config.KEY}", "PORT": "${user_config.PORT}"},
        }}),
    }))
    assert [server.variables for server in plugin.servers] == [("KEY", "PORT")]
    assert missing_variables(plugin) == ["KEY"]  # the manifest gives PORT its default
    assert missing_files(plugin) == [("x", "server.py")]
    _write(plugin.root, {".claude-plugin/plugin.json": "[]"})  # rewritten since it was read
    assert missing_variables(plugin) == ["KEY", "PORT"]


def test_the_paths_a_server_names_in_its_package_are_found(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``server_paths`` is what a stdio server uses of its package, ``missing_files`` what it lacks.

    A path starts where the folder of the package stands in a string:
    as a variable, or written out.  An argument is one path however
    many blanks it has; in a shell line a path ends at a quote or with
    the shell's word, in a list of paths at the colon: the reading that
    exists is the one named.  A relative command, argument or value of
    the environment is taken from a ``cwd`` inside the package, and
    from no other.  What leaves the package, and what a remote
    server's definition holds, is none.  The folder a package is
    installed in is its folder while it is still unpacked elsewhere;
    where one of the two folders holds the other a path into both has
    two meanings, and any file could be the one named.  A path is
    followed to its end however long it is written, and is none when
    where it leads is longer than any path the system opens.
    """
    root = _install("extension", "paths", {"name": "paths", "mcpServers": {
        "blank": {"command": "sh", "args": [
            "${extensionPath}/support dir/server.sh", "--config=${extensionPath}${/}c.json",
            "${extensionPath}/c.json", "${extensionPath}/missing dir/x.sh",
            "${extensionPath}/../outside.sh", "${extensionPath}x",
        ]},
        "shell": {"command": "sh", "args": [
            "-c",
            'cd "${extensionPath}/support dir" && ${extensionPath}/run.sh --flag; '
            "node ${extensionPath}/dist/gone.js --port 3",
            "${extensionPath}/run.sh --stdio",
        ]},
        "relative": {
            "command": "./bin/start", "args": ["tools/worker.js", "--label", "two words", ".."],
            "cwd": "${extensionPath}/",
        },
        "elsewhere": {"command": "run.sh", "args": ["tools/worker.js"], "cwd": "sub"},
        "nowhere": {"command": "run.sh", "args": ["c.json"]},
        "remote": {"httpUrl": "https://x.example/mcp", "headers": {"K": "${extensionPath}/c.json"}},
    }}, {
        "support dir/server.sh": "", "c.json": "{}", "run.sh": "", "bin/start": "",
        "tools/worker.js": "",
    })
    package = load_package("extension", root)
    paths = [
        ("blank", root / "support dir" / "server.sh"), ("blank", root / "c.json"),
        ("shell", root / "support dir"), ("shell", root / "run.sh"),
        ("relative", root), ("relative", root / "bin" / "start"),
        ("relative", root / "tools" / "worker.js"),
    ]
    missing = [("blank", "missing dir/x.sh"), ("shell", "dist/gone.js")]
    assert (server_paths(package), missing_files(package)) == (paths, missing)
    monkeypatch.chdir(root.parent)  # a folder given relative to the current one
    relative = load_package("extension", Path("paths"))
    assert (server_paths(relative), missing_files(relative)) == (paths, missing)

    data = _install("plugin", "plug", None, {
        ".mcp.json": json.dumps({"x": {
            "command": "python",
            "args": [
                "${CLAUDE_PLUGIN_ROOT}/server.py", "${CLAUDE_PLUGIN_DATA}/cache.py",
                "${CLAUDE_PLUGIN_DATA}/made-later.db", "main.py",
            ],
            "cwd": "${CLAUDE_PLUGIN_ROOT}/srv",
        }}),
        "server.py": "", ".data/cache.py": "", "srv/main.py": "",
    })
    plugin = load_package("plugin", data)
    assert server_paths(plugin) == [
        ("x", data / "server.py"), ("x", data / ".data" / "cache.py"), ("x", data / "srv"),
        ("x", data / "srv" / "main.py"),
    ]
    assert missing_files(plugin) == []

    # The folder written out: in the command, in an argument (a ``$`` may be a name's own), as
    # the ``cwd`` and in the environment, where a folder that is not there is the program's to
    # make.  And written the long way round: through a folder beside it, up and back down, with
    # a separator too many; the folder above the package is none of its paths.  And after other
    # names: they may be a link to the top of the file system, and nothing outside the package
    # is looked at to see.
    place = packages_dir("extension") / "literal"
    # What stands before the path of the folder: a separator too many, and a link to the top of
    # the file system.  Before a drive of Windows a separator makes the path a relative one, so
    # there: nothing, and the prefix of a path that is passed on as it is written.
    extra, top = ("", "\\\\?\\") if place.drive else ("/", "/proc/self/root")
    literal = load_package("extension", _install("extension", "literal", {
        "name": "literal", "mcpServers": {
            "written": {
                "command": f"{place}/bin/start",
                "args": [f"--config={place}/c$1.json", f"{place}/gone.js", "main.js"],
                "cwd": f"{place}/srv",
                "env": {"LIBS": f"{place}/lib:{place}/made-later", "MAIN": "main.js"},
            },
            "round": {
                "command": f"{extra}{place.parent}/./x/../literal//bin/start",
                "args": [f"{place}/../literal/srv/main.js", f"{place}//lib/util.js"],
                "cwd": f"{place}/..",
            },
            "after": {"command": "../bin/start", "cwd": f"{top}{place}/srv"},
        },
    }, {"bin/start": "", "c$1.json": "{}", "srv/main.js": "", "lib/util.js": ""}))
    assert server_paths(literal) == [
        ("written", place / "bin" / "start"), ("written", place / "c$1.json"),
        ("written", place / "srv"), ("written", place / "lib"),
        ("written", place / "srv" / "main.js"), ("round", place / "srv" / "main.js"),
        ("round", place / "lib" / "util.js"), ("round", place / "bin" / "start"),
        ("after", place / "srv"), ("after", place / "bin" / "start"),
    ]
    assert missing_files(literal) == [("written", "gone.js")]

    # A package is checked where it is unpacked and then moved: a path into the folder it is
    # installed in is that path into the folder it is in.
    moved = packages_dir("extension") / "staged"
    unpacked = _write(home / "unpacked", {
        "gemini-extension.json": json.dumps({"name": "staged", "mcpServers": {
            "placed": {"command": "sh", "args": ["${KISS_HOME}/extensions/staged/worker.sh"]},
            "from": {
                "command": "node", "args": ["index.js", f"{moved}/gone.js"], "cwd": f"{moved}/srv",
            },
        }}),
        "worker.sh": "", "srv/index.js": "",
    })
    staged = load_package("extension", unpacked)
    assert server_paths(staged) == [
        ("placed", unpacked / "worker.sh"), ("from", unpacked / "srv"),
        ("from", unpacked / "srv" / "index.js"),
    ]
    assert missing_files(staged) == [("from", "gone.js")]

    # One of the two folders may hold the other.  Unpacked in ``<install place>/stage``, the
    # ``cwd`` of ``outer`` is the package's folder now and its ``stage`` folder once it is
    # installed, and ``x.js`` one file or another.  With the install place inside the folder the
    # package is in, the command of ``inner`` is a file that is not there now and the package's
    # ``x.js`` then.  A path into both folders has two meanings, so no reading of the
    # definitions is taken: any file could be one they name, and none is said to be missing.
    place = packages_dir("extension") / "nested"
    within = _write(place / "stage", {
        "gemini-extension.json": json.dumps({"name": "nested", "mcpServers": {
            "outer": {"command": "node", "args": ["x.js"], "cwd": f"{place}/stage"},
            "inner": {"command": f"{place}/stage/kept/extensions/nested/x.js"},
        }}),
        "x.js": "", "stage/x.js": "",
    })
    with monkeypatch.context() as around:
        for kept in (None, within / "kept"):
            if kept:
                around.setenv("KISS_HOME", str(kept))
            nested = load_package("extension", within)
            assert server_paths(nested) == [
                ("outer", within / name) for name in ("gemini-extension.json", "stage", "x.js")
            ], kept
            assert missing_files(nested) == [], kept

    # A path of more than 4,096 characters is followed like any other: a program opens it with
    # its ``..`` taken out.  Read to the 4,096th character, the first of these named a folder
    # ``ab`` that was missing; the second leads to a path of 180,000 names, which no system
    # opens, and took three seconds to follow.
    chain = "--dir=${extensionPath}" + "/ab/.." * 1_000 + "/sub"
    lengthy = _install("extension", "lengthy", {"name": "lengthy", "mcpServers": {
        "chain": {"command": "node", "args": [chain]},
        "names": {"command": "node", "args": ["${extensionPath}" + "/x" * 180_000]},
    }}, {"sub/index.js": ""})
    package = load_package("extension", lengthy)
    started = time.process_time()
    assert server_paths(package) == [("chain", lengthy / "sub")]
    assert missing_files(package) == []
    assert time.process_time() - started < 2


@posix_only("symbolic links")
def test_a_path_through_a_symbolic_link_is_where_the_link_leads(home: Path) -> None:
    """A server is handed a path and follows its links: so does what its package is asked.

    A path that leaves the package through a link is none of its
    paths, as an argument and as the ``cwd`` a command is taken from;
    one that stays is the file it leads to, by the name it has there.
    A ``..`` after a link is a step back from where the link leads,
    wherever the way has been before: in a folder outside the package,
    or in the package and out of it again.  In a package that is
    unpacked in one folder and named by the one it is installed in,
    the links are those of the folder it is in, and one that leads to
    the folder it is installed in stays in it.  A package's folder is
    known by the name it is given and by the one the system resolves
    that to.  No other path is looked at: one that a definition writes
    through a link outside the package (or to a share on another
    machine) is none, as a command and as a ``cwd``.  A link leads
    where it says: one to a folder elsewhere leads out of the package
    even when the path of that folder ends with the names of the
    package's.  A way of more links than the system follows leads
    nowhere, and following a link is paid from the steps a package
    has.
    """
    outside = _write(home / "outside", {"server.py": ""})
    for name, folder, root in (
        ("linked", packages_dir("extension") / "linked", "${extensionPath}"),
        ("moved", home / "unpacked", str(packages_dir("extension") / "moved")),
    ):
        way = home / f"way-to-{name}"
        os.symlink(packages_dir("extension") / name, way)
        elsewhere = _write(Path(f"{home}/elsewhere{packages_dir('extension') / name}"), {
            "real/server.py": "",
        })
        _write(folder, {
            "gemini-extension.json": json.dumps({"name": name, "mcpServers": {
                "out": {"command": "python", "args": [f"{root}/out/server.py"]},
                "from": {"command": "./server.py", "cwd": f"{root}/out"},
                "in": {"command": "python", "args": [f"{root}/alias/server.py"]},
                "back": {"command": "python", "args": [f"{root}/out/../server.py"]},
                "deep": {"command": "python", "args": [f"{root}/far/../server.py"]},
                "own": {"command": "python", "args": [f"{root}/placed/server.py"]},
                "again": {"command": f"{root}/far/../../../{name}/real/server.py"},
                "detour": {"command": "python", "args": [f"/usr/..{root}/out/../server.py"]},
                "like": {"command": "python", "args": [f"{root}/like/server.py"]},
                "by": {"command": f"{way}/real/server.py"},
                "under": {"command": "./server.py", "cwd": f"{way}/real"},
            }}),
            "server.py": "", "real/server.py": "", "real/deep/note.txt": "",
        })
        os.symlink(outside, folder / "out")
        os.symlink("real", folder / "alias")
        os.symlink("real/deep", folder / "far")
        os.symlink(packages_dir("extension") / name / "real", folder / "placed")
        os.symlink(elsewhere / "real", folder / "like")
        package = load_package("extension", folder)
        program = folder / "real" / "server.py"
        assert server_paths(package) == [
            (server, program) for server in ("in", "deep", "own", "again")
        ], name
        assert missing_files(package) == [], name

    # The folder a package is installed in is itself a link: the folder it leads to is the
    # package's too, as a whole path and inside an argument.  A ``..`` out of the package is a
    # step back from that folder, not in the name the link has.
    kept = _write(home / "kept", {
        "gemini-extension.json": json.dumps({"name": "spelled", "mcpServers": {
            "whole": {"command": f"{home}/kept/server.py"},
            "within": {"command": "node", "args": [f"--config={home}/kept/c.json"]},
            "up": {"command": "${extensionPath}/../kept/server.py"},
            "beside": {"command": "${extensionPath}/../spelled/server.py"},
        }}),
        "server.py": "", "c.json": "{}",
    })
    spelled = packages_dir("extension") / "spelled"
    os.symlink(kept, spelled)
    package = load_package("extension", spelled)
    assert server_paths(package) == [
        ("whole", spelled / "server.py"), ("within", spelled / "c.json"),
        ("up", spelled / "server.py"),
    ]
    assert missing_files(package) == []

    # A link that leads to itself leads nowhere.  A link whose way is 1,000 characters long (as
    # long a one as macOS makes) takes 125 steps to follow: a definition that names it 800 times
    # needs more steps than a package has, and could name any file.
    top = ["gemini-extension.json", "long", "real", "ring"]
    for times, named in ((40, ["real/server.py"]), (800, ["real/server.py", *top])):
        winding = _write(packages_dir("extension") / f"winding-{times}", {
            "gemini-extension.json": json.dumps({"name": f"winding-{times}", "mcpServers": {
                "ring": {"command": "python", "args": ["${extensionPath}/ring/server.py"]},
                "long": {"command": "python", "args": ["${extensionPath}/long/server.py"] * times},
            }}),
            "real/server.py": "",
        })
        os.symlink("ring", winding / "ring")
        os.symlink("./" * 500 + "real", winding / "long")
        package = load_package("extension", winding)
        assert server_paths(package) == [("long", winding / path) for path in named]
        assert missing_files(package) == []


def test_folders_that_are_no_packages_never_break_discovery(home: Path) -> None:
    """Skill discovery and the MCP configuration skip what is no package, at every agent start.

    A stray file, a broken manifest, a folder that is not named after
    its package, the staging folder of an install in progress and a
    plugin that holds nothing are skipped; the packages beside them are
    read, until their own manifest goes too.
    """
    project = str(home / "project")
    good = {"name": "good", "mcpServers": {"good": {"command": "run"}}}
    parts = {"commands/go.toml": 'prompt = "Go."\n'}
    _install("extension", "good", good, parts)
    _install("extension", ".installing-7", {"name": "staged"}, parts)
    _install("extension", "renamed", {"name": "another"}, parts)
    _install("extension", "broken", None, {"gemini-extension.json": "{"})
    for kind in KINDS:
        _write(packages_dir(kind), {"notes.txt": "Not a folder."})
    _install("plugin", "fine", None, {"commands/go.md": "Go.\n"})
    _install("plugin", "hooks-only", None, {"hooks/hooks.json": "{}"})
    _install("plugin", "bad name!", None, {"commands/go.md": "Go.\n"})

    assert [package.name for package in installed_packages("extension")] == ["good"]
    assert [package.name for package in installed_packages("plugin")] == ["fine"]
    assert list(_found(project)) == ["good:go", "fine:go"]
    assert list(load_mcp_servers(project)) == ["good"]
    (packages_dir("extension") / "good" / "gemini-extension.json").unlink()
    assert installed_packages("extension") == []
    assert list(_found(project)) == ["fine:go"]
    assert load_mcp_servers(project) == {}


@posix_only("a symbolic link needs a privilege on Windows")
def test_a_file_or_a_looping_link_among_packages_is_never_read_as_one(home: Path) -> None:
    """Sweep 2026-12-21, P158-7: only a folder is probed as a package; no link hides the rest.

    A file was read as a manifest-less plugin on every agent start; a
    link that loops, listed before a package, must not cost that
    package its parts and servers.
    """
    project = str(home / "project")
    _write(packages_dir("plugin"), {"notes.txt": "Not a folder."})
    os.symlink("aaa", packages_dir("plugin") / "aaa")
    _install("plugin", "demo", {"name": "demo", "mcpServers": {"demo": {"command": "run"}}}, {
        "commands/go.md": "Go.\n",
    })
    assert [manifest.name for manifest in _installed("plugin")] == ["demo"]
    assert list(_found(project)) == ["demo:go"]
    assert list(load_mcp_servers(project)) == ["demo"]


@pytest.mark.skipif(sys.platform != "win32", reason="a path with no drive or no root is Windows'")
def test_a_declared_path_with_a_drive_or_a_root_names_nothing(home: Path) -> None:
    """Sweep 2026-12-21, P158-5: ``\\dir\\x.md`` and ``D:x.md`` lead out of the package.

    Neither is absolute, so both were joined to the package's folder,
    and the first of a command's sources was the file outside it.
    """
    outside = _write(home / "outside", {"x.md": "Outside.\n"}) / "x.md"
    sources = [
        "\\" + str(outside.relative_to(outside.anchor)), f"{outside.drive}x.md", "./cmds/go.md",
    ]
    root = _install("plugin", "demo", {"name": "demo", "commands": {"go": {"source": sources}}}, {
        "cmds/go.md": "Go.\n",
    })
    skills = package_skills()
    assert skills["demo:go"].path == str(root / "cmds" / "go.md")
    assert "\n\nGo.\n\n" in load_part(skills["demo:go"])


def test_a_declared_path_no_file_system_takes_names_nothing(home: Path) -> None:
    """A lone surrogate or a NUL in a path a manifest declares breaks no agent's start.

    JSON writes both as escapes, and a file-system call raises
    ``ValueError`` for either: such a path is none, and what the
    manifest names beside it is read.
    """
    project = str(home / "project")
    unusable = ("\ud800", "a\0b")
    for number, bad in enumerate(unusable):
        _install("extension", f"ext{number}", {
            "name": f"ext{number}", "contextFileName": [f"{bad}.md", "GEMINI.md"],
        }, {"GEMINI.md": "Context.\n"})
        _install("plugin", f"plug{number}", {
            "name": f"plug{number}", "skills": [bad, "./extra"], "agents": bad,
            "commands": {"lost": {"source": f"{bad}.md"}, "kept": {"source": "./cmds/go.md"}},
            "mcpServers": [f"{bad}.json", {f"kept{number}": {"command": "run"}}],
        }, {"extra/one/SKILL.md": _md("One.", "One."), "cmds/go.md": "Go.\n"})
        _install("plugin", f"only{number}", {"name": f"only{number}", "commands": f"{bad}.md"}, {
            ".mcp.json": json.dumps({f"only{number}": {
                "command": "run", "args": ["${CLAUDE_PLUGIN_ROOT}/" + bad], "cwd": bad,
            }}),
        })
    assert list(_found(project)) == [
        "ext0", "ext1", "plug0:one", "plug0:kept", "plug1:one", "plug1:kept",
    ]
    assert list(load_mcp_servers(project)) == ["only0", "only1", "kept0", "kept1"]
    for bad, package in zip(unusable, installed_packages("plugin")):  # only0 and only1
        assert (missing_files(package), server_paths(package)) == ([(package.name, bad)], [])


def _run_into(outcome: list[Any], call: Callable[[], Any]) -> None:
    """Append what *call* returns to *outcome* (the target of a thread)."""
    outcome.append(call())


@posix_only("FIFOs and a symbolic link to a folder")
def test_a_fifo_or_a_link_loop_in_a_package_blocks_no_discovery(home: Path) -> None:
    """A FIFO named like a part, a context or a manifest is skipped at once.

    Opening a FIFO with no writer blocks for ever, and every agent's
    tool setup reads the packages.  A symbolic link to a folder is not
    followed: it may lead back into the walk.
    """
    root = _install("extension", "pipes", {"name": "pipes"}, {
        "commands/good.toml": 'prompt = "Good."\n',
    })
    fifos = [
        root / "commands" / "blocked.toml", root / "agents" / "blocked.md",
        root / "skills" / "blocked" / "SKILL.md", root / "GEMINI.md",
        packages_dir("extension") / "fifo-manifest" / "gemini-extension.json",
    ]
    for fifo in fifos:
        fifo.parent.mkdir(parents=True, exist_ok=True)
        os.mkfifo(fifo)
    os.symlink(root / "commands", root / "commands" / "loop")
    blocked = Skill("pipes:blocked", "d", str(fifos[0]), "extension", "command", str(root))
    outcome: list[Any] = []
    for call in (package_skills, functools.partial(load_part, blocked)):
        worker = threading.Thread(target=_run_into, args=(outcome, call), daemon=True)
        worker.start()
        worker.join(timeout=20)
        try:
            assert not worker.is_alive(), f"blocked opening a FIFO after {outcome}"
        finally:
            # A writer releases a blocked open; one that comes and goes, until the worker ends,
            # each FIFO it reaches after a first pass (that writer's open fails while no one
            # reads that FIFO yet).
            deadline = time.monotonic() + 30
            while worker.is_alive() and time.monotonic() < deadline:
                for fifo in fifos:
                    with contextlib.suppress(OSError):
                        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
                worker.join(timeout=0.05)
    assert _parts(outcome[0].values()) == [("pipes:good", "command", "Good.")]
    assert outcome[1] == f"Error: skill file is no longer readable: {fifos[0]}"


def test_a_package_server_runs_without_the_daemons_environment(
    home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stdio server of an installed package is started for real, in a clean environment.

    It sees the MCP SDK's default variables, the package's ``.env`` and
    its entry's ``env``, not a variable only the daemon has (the user's
    API keys are there), and the agent gets the tools its entry's
    ``includeTools`` and ``excludeTools`` leave.  Changing those keeps
    the connection; the same entry in the project's own file is another
    server, which does inherit the daemon's environment.
    """
    monkeypatch.setenv("DAEMON_SECRET", "sk-not-for-packages")
    project = home / "project"
    entry: dict[str, Any] = {
        "command": sys.executable, "args": ["${extensionPath}${/}server.py"],
        "env": {"OWN": "own-${FROM_DOTENV}"}, "excludeTools": ["pid"],
    }
    root = _install("extension", "envdemo", {"name": "envdemo", "mcpServers": {"envdemo": entry}}, {
        "server.py": _SERVER_SCRIPT, SETTINGS_FILE: "FROM_DOTENV=dotenv-value\n",
    })
    # A server that cannot start, its folder a name no file system takes, costs no other.
    _install("extension", "lost", {"name": "lost", "mcpServers": {
        "lost": {"command": sys.executable, "cwd": "\ud800"},
    }})
    tools = {tool.__name__: tool for tool in make_mcp_tools(str(project))}
    assert set(tools) == {"envdemo_env", "envdemo_cwd"}
    seen = {
        name: tools["envdemo_env"](name=name)
        for name in ("DAEMON_SECRET", "FROM_DOTENV", "OWN", "PATH")
    }
    assert seen == {
        "DAEMON_SECRET": "<unset>", "FROM_DOTENV": "dotenv-value", "OWN": "own-dotenv-value",
        "PATH": os.environ["PATH"],
    }
    assert os.path.samefile(tools["envdemo_cwd"](), project)

    pids = []
    for filters in (
        {"includeTools": ["pid", "cwd"], "excludeTools": ["cwd"]}, {"includeTools": ["pid(any)"]},
    ):
        del entry["excludeTools"]
        entry.update(filters)
        _install("extension", "envdemo", {"name": "envdemo", "mcpServers": {"envdemo": entry}})
        (only,) = make_mcp_tools(str(project))
        assert only.__name__ == "envdemo_pid"
        pids.append(only())
    assert pids[0] == pids[1]

    (project / ".mcp.json").write_text(json.dumps({"mcpServers": {"envdemo": {
        "command": sys.executable, "args": [str(root / "server.py")],
        "env": {"FROM_DOTENV": "dotenv-value", "OWN": "own-dotenv-value"},
    }}}), encoding="utf-8")
    tools = {tool.__name__: tool for tool in make_mcp_tools(str(project))}
    assert set(tools) == {"envdemo_env", "envdemo_cwd", "envdemo_pid"}
    assert tools["envdemo_env"](name="DAEMON_SECRET") == "sk-not-for-packages"
    assert tools["envdemo_pid"]() != pids[0]
