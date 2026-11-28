# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Sweep 2026-10-30 (S11): a SKILL.md whose frontmatter YAML cannot be built must not break tools.

``yaml.safe_load`` resolves a plain scalar that looks like a date into a
``datetime``: an impossible one (``2025-02-30``, an hour of 25) raises
``ValueError``, as does an integer longer than Python's 4300-digit
conversion limit, and a deeply nested block raises ``RecursionError``.
None of these is a ``yaml.YAMLError``, so ``parse_frontmatter`` let them
escape through ``discover_skills`` into ``make_skill_tool``, which every
Sorcar task calls while it assembles its tools: one user-authored skill
on the discovery path made every task fail at start.  The frontmatter of
such a file now counts as empty metadata, like any other malformed block.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar.skills import make_skill_tool, parse_frontmatter

_UNBUILDABLE_FRONTMATTER = [
    "updated: 2025-02-30",
    "started: 2024-01-01 25:00:00",
    "count: " + "1" * 5000,
    "nested: " + "[" * 3000 + "]" * 3000,
]
_IDS = ["impossible-date", "impossible-hour", "over-long-int", "deep-nesting"]


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project directory with user-level skill homes isolated under *tmp_path*."""
    monkeypatch.setenv("KISS_HOME", str(tmp_path / ".kisshome"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claudehome"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    work_dir = tmp_path / "project"
    good = work_dir / ".kiss" / "skills" / "good"
    good.mkdir(parents=True)
    (good / "SKILL.md").write_text("---\ndescription: A good skill\n---\nGood body.\n")
    return work_dir


def _write_bad_skill(work_dir: Path, frontmatter: str) -> None:
    bad = work_dir / ".claude" / "skills" / "bad"
    bad.mkdir(parents=True)
    (bad / "SKILL.md").write_text(f"---\n{frontmatter}\n---\nBad skill body.\n")


@pytest.mark.parametrize("frontmatter", _UNBUILDABLE_FRONTMATTER, ids=_IDS)
def test_unbuildable_frontmatter_is_empty_metadata(tmp_path: Path, frontmatter: str) -> None:
    """``parse_frontmatter`` returns empty metadata and the body instead of raising."""
    path = tmp_path / "SKILL.md"
    path.write_text(f"---\n{frontmatter}\n---\nThe body.\n")
    assert parse_frontmatter(path) == ({}, "The body.\n")


@pytest.mark.parametrize("frontmatter", _UNBUILDABLE_FRONTMATTER, ids=_IDS)
def test_one_bad_skill_does_not_break_the_skill_tool(project: Path, frontmatter: str) -> None:
    """The tool is built, lists both skills, and loads the bad one by its body."""
    _write_bad_skill(project, frontmatter)
    tool = make_skill_tool(str(project))
    assert tool is not None
    assert "<name>good</name>" in (tool.__doc__ or "")
    assert "<name>bad</name>" in (tool.__doc__ or "")
    assert "Bad skill body." in tool("bad")
    assert "Good body." in tool("good")


@pytest.mark.parametrize("description, shown", [
    ("*l5", "Bad skill body."), ("{tree: *l5}", "Bad skill body."), ("2026-11-10", "2026-11-10"),
    ("0x" + "F" * 5000, "Bad skill body."),
], ids=["list", "mapping", "date", "hex-int"])
def test_an_alias_tree_is_not_a_description(project: Path, description: str, shown: str) -> None:
    """A ``description`` of lists sharing lists is not written out as text (audit 2026-11-10).

    These 300 bytes of YAML are 2.8 million characters as text, nine
    times more per level: the description is a scalar's (a date is
    one, as before), else the body's.  So is one no text can be made
    of: YAML loads a hexadecimal integer of any length, and ``str`` of
    it past the interpreter's 4300-digit limit raised ``ValueError``
    out of ``make_skill_tool`` (sweep 2026-11-11).
    """
    levels = ['l0: &l0 ["a","a","a","a","a","a","a","a","a"]']
    levels += [f"l{n}: &l{n} [{','.join([f'*l{n - 1}'] * 9)}]" for n in range(1, 6)]
    _write_bad_skill(project, "\n".join([*levels, f"description: {description}"]))
    tool = make_skill_tool(str(project))
    assert tool is not None
    assert f"<name>bad</name>\n<description>{shown}</description>" in (tool.__doc__ or "")


def test_a_merge_key_bomb_is_empty_metadata_at_once(tmp_path: Path) -> None:
    """Audit 2026-11-21 S13/F4: ``<<: [*m, *m]`` doubles a mapping at each level, and
    ``safe_load`` wrote the pairs out: 20 levels (620 bytes) took a second of CPU and 73 MiB,
    each further level twice that, wherever skills are discovered.  The loader refuses a
    block past a budget of merged pairs; the merges metadata would write still load."""
    levels = ["description: A harmless short description", "m0: &m0 {key: value}"]
    levels += [f"m{n}: &m{n} {{<<: [*m{n - 1}, *m{n - 1}]}}" for n in range(1, 21)]
    path = tmp_path / "SKILL.md"
    path.write_text("---\n" + "\n".join(levels) + "\n---\nThe body.\n")
    started = time.process_time()
    assert parse_frontmatter(path) == ({}, "The body.\n")
    assert time.process_time() - started < 0.5
    path.write_text("---\nbase: &base {license: MIT}\nmeta: {<<: *base, name: demo}\n"
                    "both: {<<: [*base, {name: two}]}\n---\nBody.\n")
    assert parse_frontmatter(path) == ({
        "base": {"license": "MIT"}, "meta": {"license": "MIT", "name": "demo"},
        "both": {"license": "MIT", "name": "two"}}, "Body.\n")


def test_a_block_longer_or_deeper_than_metadata_is_empty_metadata_at_once(tmp_path: Path) -> None:
    """A block is parsed up to 16,384 characters and 32 flow collections, one in the other.

    The YAML parser takes 4 to 10 ms for a thousand characters, and six times that when
    they nest flow collections by the hundred: a megabyte of those in one command of an
    installed extension or plugin held every agent start for 50 seconds.
    """
    path = tmp_path / "SKILL.md"
    bomb = "bomb: [" + ("[" * 400 + "]" * 400 + ",") * 100 + "]"
    for block in (bomb, "long: " + "x" * 16_378, "deep: " + "[" * 33 + "]" * 33):
        path.write_text(f"---\n{block}\n---\nThe body.\n")
        started = time.process_time()
        assert parse_frontmatter(path) == ({}, "The body.\n")
        assert time.process_time() - started < 0.5
    deepest: Any = []
    for _ in range(31):
        deepest = [deepest]
    longest = "x" * 16_306
    path.write_text(f"---\nlong: {longest}\ndeep: {'[' * 32}{']' * 32}\n---\nBody.\n")
    assert parse_frontmatter(path) == ({"long": longest, "deep": deepest}, "Body.\n")
