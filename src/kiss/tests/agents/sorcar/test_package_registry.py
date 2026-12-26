# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""End-to-end tests: the search of extensions and plugins, and the download of one.

Each test calls what the Extensions and Plugins tabs call
(``package_registry.search`` and ``fetch_package``) against a local HTTP
server that stands in for geminicli.com, for GitHub's raw files, its
repository search and its archive host
(:mod:`kiss.tests.agents.sorcar.skill_registry_server`).  The catalogues
and the tarballs are built in the test.
"""

from __future__ import annotations

import json
import os
import tarfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kiss.agents.sorcar import package_registry
from kiss.agents.sorcar.package_registry import fetch_package
from kiss.agents.sorcar.skill_registry import RegistryError
from kiss.tests.agents.sorcar.skill_registry_server import (
    Registry,
    Reply,
    json_reply,
    member,
    serve_registry,
    tarball,
)

CATALOG = "/extensions.json"
MARKET = "/raw/{}/HEAD/.claude-plugin/marketplace.json"
GITHUB_SEARCH = "/api/search/repositories?q={}&sort=stars&order=desc&per_page=50"
SHA = "faf5305385de8afed9468904e8639be737aff39e"


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[Registry]:
    """A server that is every host a search asks, with no catalogue fetched yet."""
    package_registry._catalogues.clear()
    with serve_registry() as registry:
        monkeypatch.setenv("KISS_EXTENSIONS_CATALOG_URL", registry.url + CATALOG)
        monkeypatch.setenv("KISS_GITHUB_RAW_URL", registry.url + "/raw/")
        monkeypatch.setenv("KISS_GITHUB_API_URL", registry.url + "/api")
        monkeypatch.setenv("KISS_SKILLS_ARCHIVE_URL", registry.url)
        # Spaces or commas between them; a word that is no repository is left out.
        monkeypatch.setenv("KISS_PLUGIN_MARKETPLACES", "acme/market, ../etc other/market")
        yield registry


def listed(repo: str, name: str, stars: object, described: str = "", about: str = "") -> Any:
    """One entry of the gallery's catalogue."""
    return {
        "url": f"https://github.com/{repo}", "fullName": repo, "extensionName": name,
        "stars": stars, "extensionDescription": described, "repoDescription": about,
    }


def search(kind: str, query: str, **limits: float) -> list[dict[str, Any]]:
    """Return the rows a search finds; the tests of a sentence about them ask for both."""
    return package_registry.search(kind, query, **limits)[0]


def places(rows: list[dict[str, Any]]) -> list[tuple[str, str, str, str]]:
    """What each of *rows* installs: (name, repository, version, folder)."""
    return [(row["name"], row["repo"], row["ref"], row["path"]) for row in rows]


def names(rows: list[dict[str, Any]]) -> list[str]:
    return [row["name"] for row in rows]


def failure(kind: str, query: str) -> str:
    """Search and return the sentence the search fails with."""
    with pytest.raises(RegistryError) as raised:
        search(kind, query)
    return str(raised.value)


def test_extension_search_matches_every_word_and_lists_the_most_starred_first(
    registry: Registry,
) -> None:
    registry.replies[CATALOG] = json_reply([
        listed("acme/pdf-tools", "pdf", 40, "Reads  PDF\nfiles.", "ignored"),
        listed("zeta/reader", "reader", 900, "", "Tools for PDF and EPUB " + "x" * 400),
        listed("acme/notes", "notes", 7, "Keeps notes."),
        listed("ACME/PDF-Tools", "copy", 5000, "The same repository twice: pdf tools."),
        listed("acme/unstarred", "unstarred", "many", "pdf tools without a count"),
        # None of these can be installed: no GitHub repository, no usable name, no entry.
        listed("gitlab.com/acme/pdf", "pdf-elsewhere", 1, "pdf tools"),
        listed("acme/nameless", "", 2, "pdf tools"),
        listed("acme/spaced", "PDF Tools", 3, "pdf tools"),
        "pdf tools", None,
    ])
    found, note = package_registry.search("extension", "  Tools PDF ")
    assert note == ""  # the catalogue answered: these are all there are
    assert found == [
        {
            "id": "extension:zeta/reader:::reader", "name": "reader",
            "description": ("Tools for PDF and EPUB " + "x" * 400)[:300],
            "source": "zeta/reader", "url": "https://github.com/zeta/reader", "stars": 900,
            "repo": "zeta/reader", "ref": "", "path": "",
        },
        {
            "id": "extension:acme/pdf-tools:::pdf", "name": "pdf",
            "description": "Reads PDF files.", "source": "acme/pdf-tools",
            "url": "https://github.com/acme/pdf-tools", "stars": 40, "repo": "acme/pdf-tools",
            "ref": "", "path": "",
        },
        {
            "id": "extension:acme/unstarred:::unstarred", "name": "unstarred",
            "description": "pdf tools without a count", "source": "acme/unstarred",
            "url": "https://github.com/acme/unstarred", "stars": None,
            "repo": "acme/unstarred", "ref": "", "path": "",
        },
    ]
    # A row is the caller's own: what it adds to one is not in the next search.
    found[0]["installed"] = True
    assert "installed" not in search("extension", "reader")[0]
    # A query under two characters lists them all, and so does none.
    for query in ("", " p "):
        assert names(search("extension", query)) == ["reader", "pdf", "notes", "unstarred"]
    assert search("extension", "nothing like it") == []
    # Two hundred characters of a query are read: the word after them is not looked for.
    assert names(search("extension", "notes".ljust(200) + "epub")) == ["notes"]
    assert search("extension", "notes".ljust(196) + "epub") == []
    assert registry.paths == [CATALOG]  # fetched once for the eight searches


def test_catalogue_is_kept_for_an_hour_and_through_a_failed_refresh(registry: Registry) -> None:
    registry.replies[CATALOG] = json_reply(
        [listed(f"acme/ext-{n}", f"ext-{n}", n) for n in range(60)],
    )
    most = [f"ext-{n}" for n in range(59, 9, -1)]
    assert names(search("extension", "")) == most  # cut after the fifty most starred
    catalogue = package_registry._catalogues[registry.url + CATALOG]
    # An hour later the gallery is down: the copy is used, and it is not asked again at once.
    catalogue.due = 0.0
    registry.replies[CATALOG] = Reply(b"down", 503)
    assert names(search("extension", "")) == most
    assert names(search("extension", "ext-7")) == ["ext-7"]
    assert registry.paths == [CATALOG] * 2
    # A minute later it is back, with another catalogue.
    catalogue.due = 0.0
    registry.replies[CATALOG] = json_reply([listed("acme/new", "new", 1)])
    assert names(search("extension", "")) == ["new"]
    assert registry.paths == [CATALOG] * 3


def test_without_the_catalogue_github_search_is_asked(registry: Registry) -> None:
    asked = GITHUB_SEARCH.format("pdf+tools+topic%3Agemini-cli-extension")
    registry.replies[asked] = json_reply({"items": [
        {"full_name": "acme/pdf-tools", "name": "pdf-tools", "description": "Reads PDF files.",
         "stargazers_count": 40},
        {"full_name": "acme/.github", "name": ".github", "stargazers_count": 9},  # no name to use
        {"full_name": "not a repository", "name": "pdf"},
        "pdf",
    ]})
    unreadable = "geminicli.com sent a reply that could not be read."
    # No catalogue at all, one that is no JSON, one that is no list.
    for canned in (None, Reply(b"<html>"), json_reply({"extensions": []})):
        if canned:
            registry.replies[CATALOG] = canned
        found, note = package_registry.search("extension", "pdf tools")
        assert note == (
            "The catalogue of extensions did not answer: these are the repositories GitHub's "
            "search finds."
        )
        assert found == [{
            "id": "extension:acme/pdf-tools:::pdf-tools", "name": "pdf-tools",
            "description": "Reads PDF files.", "source": "acme/pdf-tools",
            "url": "https://github.com/acme/pdf-tools", "stars": 40, "repo": "acme/pdf-tools",
            "ref": "", "path": "",
        }]
    assert registry.paths == [CATALOG, asked] * 3
    # Without a query GitHub is asked for the topic alone.  It does not know it: both failed.
    assert failure("extension", "") == (
        "Neither the catalogue of extensions nor GitHub's search answered: " + unreadable
    )
    assert registry.paths[-1] == GITHUB_SEARCH.format("topic%3Agemini-cli-extension")
    registry.replies[registry.paths[-1]] = json_reply({"items": 5})
    registry.replies[CATALOG] = Reply(b"busy", 429)
    assert failure("extension", "") == (
        "Neither the catalogue of extensions nor GitHub's search answered: geminicli.com is "
        "limiting requests; try again in a minute."
    )


def plugin(name: str, source: object, **more: object) -> dict[str, object]:
    """One entry of a marketplace."""
    return {"name": name, "source": source, **more}


def test_plugin_search_reads_every_form_of_source(registry: Registry) -> None:
    registry.replies[MARKET.format("acme/market")] = json_reply({
        "name": "acme", "metadata": {"pluginRoot": "./plugins"},
        "plugins": [
            plugin("relative", "./tools/relative/"),
            plugin("root", "."),
            plugin("bare", "bare-folder", description="Under  the\nplugin root."),
            plugin("pinned", {"source": "github", "repo": "other/pinned", "ref": "v2", "sha": SHA}),
            plugin("tagged", {"source": "github", "repo": "other/tagged", "ref": "refs/tags/v2"}),
            plugin("whole", {"source": "url", "url": "https://github.com/other/whole.git"}),
            plugin("ssh", {"source": "url", "url": "git@github.com:other/ssh.git", "path": "p"}),
            plugin("subdir", {"source": "git-subdir", "url": "other/mono", "path": "./a/b",
                              "ref": "main"}),
            # None of these is a folder of a GitHub repository that may be asked for.
            plugin("npm", {"source": "npm", "package": "@acme/x"}),
            plugin("command", {"source": "command", "command": "xcrun agent plugin path"}),
            plugin("elsewhere", {"source": "url", "url": "https://gitlab.com/other/whole.git"}),
            plugin("a-page", {"source": "url", "url": "https://github.com/other/whole/tree/main"}),
            plugin("parent", "./../outside"),
            plugin("option", {"source": "git-subdir", "url": "other/mono", "path": "-rf"}),
            plugin("bad-ref", {"source": "github", "repo": "other/x", "ref": "../../etc"}),
            plugin("ref-object", {"source": "github", "repo": "other/x", "ref": {"a": 1}}),
            plugin("no-source", None),
            plugin("bad name", "./tools/bad"),
            "relative",
        ],
    })
    registry.replies[MARKET.format("other/market")] = json_reply({"plugins": [
        plugin("bare", "bare-folder"),  # no plugin root here: the folder lies at the top
    ]})
    found = search("plugin", "")
    assert places(found) == [
        ("relative", "acme/market", "", "tools/relative"),
        ("root", "acme/market", "", ""),
        ("bare", "acme/market", "", "plugins/bare-folder"),
        ("pinned", "other/pinned", SHA, ""),
        ("tagged", "other/tagged", "refs/tags/v2", ""),
        ("whole", "other/whole", "", ""),
        ("ssh", "other/ssh", "", "p"),
        ("subdir", "other/mono", "main", "a/b"),
        ("bare", "other/market", "", "bare-folder"),
    ]
    assert found[2] == {
        "id": "plugin:acme/market::plugins/bare-folder:bare", "name": "bare",
        "description": "Under the plugin root.", "source": "acme/market/plugins/bare-folder",
        "url": "https://github.com/acme/market/tree/HEAD/plugins/bare-folder", "stars": None,
        "repo": "acme/market", "ref": "", "path": "plugins/bare-folder",
    }
    assert (found[7]["source"], found[7]["url"]) == (
        "other/mono/a/b", "https://github.com/other/mono/tree/main/a/b",
    )
    assert (found[3]["source"], found[3]["url"]) == ("other/pinned", "https://github.com/other/pinned")
    assert len({row["id"] for row in found}) == len(found)


def test_plugin_search_orders_by_name_then_marketplace_and_keeps_the_first_copy(
    registry: Registry,
) -> None:
    registry.replies[MARKET.format("acme/market")] = json_reply({"plugins": [
        plugin("zebra", "./zebra", description="Reviews code."),
        plugin("code-review", "./code-review", displayName="Reviewer"),
        plugin("alpha", "./alpha", category="code", tags=["quality", 7], keywords=["review"]),
        plugin("shared", {"source": "github", "repo": "other/shared", "sha": SHA}),
    ]})
    registry.replies[MARKET.format("other/market")] = json_reply({"plugins": [
        plugin("review-code", "./review-code"),
        plugin(
            "shared", {"source": "github", "repo": "Other/Shared", "ref": "v1"}, tags="code review",
        ),
        plugin("beta", "./beta", description="CODE REVIEW for teams"),
    ]})
    # Named by the query first; then the first marketplace's, by name; then the second's.
    found = search("plugin", "Review code")
    assert names(found) == ["code-review", "review-code", "alpha", "zebra", "beta", "shared"]
    assert found[5]["ref"] == "v1"  # only the second marketplace says that it reviews code
    assert names(search("plugin", "reviewer")) == ["code-review"]
    # Both list it, whatever the case of its repository: the earlier one's copy stands for it.
    assert places(search("plugin", "other/shared")) == [("shared", "other/shared", SHA, "")]
    # A short query: the marketplaces one after the other, each in the order of its file.
    short = search("plugin", "x")
    assert names(short) == ["zebra", "code-review", "alpha", "shared", "review-code", "beta"]
    assert short[3]["ref"] == SHA  # the earlier marketplace's copy of the same plugin
    # Each marketplace was fetched once; the repository that was a query was asked what it holds.
    assert registry.paths == [
        MARKET.format("acme/market"), MARKET.format("other/market"),
        MARKET.format("other/shared"), "/raw/other/shared/HEAD/.claude-plugin/plugin.json",
    ]


def test_marketplace_that_cannot_be_read_is_left_out_unless_none_can(
    registry: Registry, monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry.replies[MARKET.format("other/market")] = json_reply({"plugins": [plugin("beta", ".")]})
    found, note = package_registry.search("plugin", "")  # the first marketplace answers 404
    assert names(found) == ["beta"]
    assert note == "1 of the 2 marketplaces did not answer, so plugins may be missing."
    package_registry._catalogues.clear()
    registry.replies[MARKET.format("other/market")] = json_reply({"plugins": "none"})
    assert failure("plugin", "") == "GitHub answered with an error (HTTP 404)."
    registry.replies[MARKET.format("acme/market")] = json_reply(["no object"])
    assert failure("plugin", "beta") == "GitHub sent a reply that could not be read."
    # A variable that names no repository: no marketplace is asked, and the search says so.
    monkeypatch.setenv("KISS_PLUGIN_MARKETPLACES", " , ../etc invalid ")
    none = (
        "No plugin marketplace is configured: KISS_PLUGIN_MARKETPLACES names no GitHub repository."
    )
    own = "/raw/acme/direct/HEAD/.claude-plugin/plugin.json"
    registry.replies[own] = json_reply({"name": "direct"})
    asked = len(registry.paths)
    assert failure("plugin", "beta") == none
    found, note = package_registry.search("plugin", "acme/direct")
    assert places(found) == [("direct", "acme/direct", "", "")]
    assert note == f"Only the repository acme/direct was asked. {none}"
    assert registry.paths[asked:] == [MARKET.format("acme/direct"), own]
    # Empty or unset, the variable means Anthropic's three marketplaces.
    monkeypatch.setenv("KISS_PLUGIN_MARKETPLACES", "")
    assert failure("plugin", "") == "GitHub answered with an error (HTTP 404)."
    monkeypatch.delenv("KISS_PLUGIN_MARKETPLACES")
    assert failure("plugin", "") == "GitHub answered with an error (HTTP 404)."
    assert registry.paths[asked + 2:] == 2 * [MARKET.format(f"anthropics/{repo}") for repo in (
        "claude-plugins-official", "claude-plugins-community", "knowledge-work-plugins",
    )]


def test_repository_as_the_query_is_asked_itself_and_comes_first(registry: Registry) -> None:
    registry.replies[CATALOG] = json_reply([
        listed("acme/solo", "old-name", 12, "As the gallery knew it."),
        listed("zeta/solo", "acme-fan", 99, "Works with acme/solo."),
    ])
    manifest = "/raw/acme/solo/HEAD/gemini-extension.json"
    registry.replies[manifest] = json_reply({"name": "solo", "description": "One extension."})
    for query in ("acme/solo", "https://github.com/acme/solo", "git@github.com:acme/solo.git",
                  "https://www.github.com/acme/solo/tree/main/docs"):
        found = search("extension", query)
        assert (found[0]["name"], found[0]["description"], found[0]["stars"]) == (
            "solo", "One extension.", None,
        ), query
    # The repository's own row stands for it; the gallery's other match follows.
    assert names(search("extension", "acme/solo")) == ["solo", "acme-fan"]
    # A manifest that names nothing usable, and a repository without one, give no row.
    for canned in (json_reply({"name": "no name"}), json_reply(["solo"]), Reply(b"", 404)):
        registry.replies[manifest] = canned
        assert names(search("extension", "acme/solo")) == ["acme-fan", "old-name"]
    # What follows a short address is not looked at as part of a repository.
    paths = len(registry.paths)
    assert search("extension", "acme/solo/docs") == []
    assert len(registry.paths) == paths
    registry.replies[manifest] = Reply(b"busy", 500)
    assert failure("extension", "acme/solo") == "GitHub answered with an error (HTTP 500)."

    # For plugins the repository is a marketplace, or else one plugin.
    registry.replies[MARKET.format("acme/market")] = json_reply({"plugins": [
        plugin("solo", {"source": "github", "repo": "acme/solo"}),
        plugin("listed", "./listed"),
    ]})
    own = "/raw/acme/solo/HEAD/.claude-plugin/plugin.json"
    registry.replies[own] = json_reply({"name": "solo", "description": "One plugin."})
    found = search("plugin", "acme/solo")
    assert [(row["name"], row["description"]) for row in found] == [("solo", "One plugin.")]
    assert registry.paths[-4:] == [
        MARKET.format("acme/solo"), own, MARKET.format("acme/market"),
        MARKET.format("other/market"),
    ]
    registry.replies[MARKET.format("acme/solo")] = json_reply({"plugins": [
        plugin("two", "./plugins/two"), plugin("one", "./plugins/one"),
    ]})
    assert places(search("plugin", "https://github.com/acme/solo.git")) == [
        ("two", "acme/solo", "", "plugins/two"), ("one", "acme/solo", "", "plugins/one"),
    ]
    assert search("plugin", "acme/none") == []


def test_rows_of_the_repository_asked_stand_when_no_catalogue_answers(registry: Registry) -> None:
    down = Reply(b"down", 503)
    registry.replies[CATALOG] = down  # and GitHub's search does not know the topic (HTTP 404)
    for market in ("acme/market", "other/market"):
        registry.replies[MARKET.format(market)] = down
    registry.replies["/raw/acme/direct/HEAD/gemini-extension.json"] = json_reply({"name": "direct"})
    registry.replies["/raw/acme/direct/HEAD/.claude-plugin/plugin.json"] = json_reply(
        {"name": "direct"},
    )
    failed = {
        "extension": "Neither the catalogue of extensions nor GitHub's search answered: "
                     "geminicli.com answered with an error (HTTP 503).",
        "plugin": "GitHub answered with an error (HTTP 503).",
    }
    for kind, error in failed.items():
        found, note = package_registry.search(kind, "acme/direct")
        assert places(found) == [("direct", "acme/direct", "", "")], kind
        assert note == f"Only the repository acme/direct was asked. {error}", kind
        # A repository that says nothing of itself leaves the catalogues' failure as the answer.
        assert failure(kind, "acme/none") == error, kind


def held(release: threading.Event, *plugins: dict[str, object]) -> Reply:
    """A marketplace of *plugins* whose reply is kept back until *release* is set."""
    return Reply(json.dumps({"plugins": plugins}).encode(), hold=release)


def search_into(found: list[list[str]]) -> None:
    """Search every plugin with the time a search has, as another thread does."""
    found.append(names(search("plugin", "")))


def asked_of(registry: Registry, count: int) -> list[str]:
    """Return what the server was asked for, once that is *count* requests."""
    deadline = time.monotonic() + 30
    while len(registry.paths) < count and time.monotonic() < deadline:
        time.sleep(0.01)
    return registry.paths


def test_search_ends_at_one_deadline_with_what_it_has_by_then(
    registry: Registry, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KISS_PLUGIN_MARKETPLACES", "acme/market slow/market late/market")
    own = "/raw/acme/solo/HEAD/.claude-plugin/plugin.json"
    slow, late = MARKET.format("slow/market"), MARKET.format("late/market")
    registry.replies[own] = json_reply({"name": "solo"})
    for market in ("acme", "slow", "late"):
        registry.replies[MARKET.format(f"{market}/market")] = json_reply({"plugins": [
            plugin(market, f"./{market}", description="Works with acme/solo."),
        ]})
    slow_plugin = plugin("slow", "./slow", description="For acme/solo.")
    # One event a phase: a handler of the first phase still on its way to its wait is not
    # held again by the second; the finally releases every held reply and search.
    release, again = threading.Event(), threading.Event()
    registry.replies[slow] = held(release, slow_plugin)
    patients: list[threading.Thread] = []
    try:
        started = time.monotonic()
        found, note = package_registry.search("plugin", "acme/solo", seconds=2.0)
        took = time.monotonic() - started
        # The repository and the first marketplace answered; the second one had what was left
        # of the two seconds (not the 20 a silent server has), and the third was not asked.
        assert names(found) == ["solo", "acme"]
        assert note == "2 of the 3 marketplaces did not answer, so plugins may be missing."
        assert 1.9 < took < 15.0
        asked = [MARKET.format("acme/solo"), own, MARKET.format("acme/market"), slow]
        assert registry.paths == asked

        # A marketplace that another search is fetching is waited for until the deadline, too.
        everything: list[list[str]] = []
        patient = threading.Thread(target=search_into, args=(everything,), daemon=True)
        patient.start()
        patients.append(patient)  # only a started thread, which the cleanup can join
        assert asked_of(registry, 5) == [*asked, slow]  # the other search is fetching it
        started = time.monotonic()
        assert names(search("plugin", "", seconds=0.5)) == ["acme"]
        assert 0.4 < time.monotonic() - started < 15.0
        # So is the entry an install looks for (sweep 2026-12-13, S7-9: it waited without an
        # end of its own, for as long as the other thread's fetch took).
        started = time.monotonic()
        entry = package_registry.entry_manifest("slow/market", "", "slow", "slow", seconds=0.5)
        assert entry == {}
        assert 0.4 < time.monotonic() - started < 15.0
        assert registry.paths == [*asked, slow]
        release.set()
        patients[-1].join(timeout=60)
        assert everything == [["acme", "slow", "late"]]
        assert registry.paths == [*asked, slow, late]

        # With a copy of that marketplace from an hour ago, the copy is the answer by then.
        package_registry._catalogues[registry.url + slow].due = 0.0
        registry.replies[slow] = held(again, slow_plugin)
        patient = threading.Thread(target=search_into, args=(everything,), daemon=True)
        patient.start()
        patients.append(patient)
        assert asked_of(registry, 7) == [*asked, slow, late, slow]
        assert names(search("plugin", "", seconds=0.5)) == ["acme", "slow", "late"]
        entry = package_registry.entry_manifest("slow/market", "", "slow", "slow", seconds=0.5)
        assert entry == {"name": "slow", "description": "For acme/solo."}
        again.set()
        patients[-1].join(timeout=60)
        assert everything[1:] == [["acme", "slow", "late"]]
    finally:
        release.set()
        again.set()
        for patient in patients:
            patient.join(timeout=60)
    assert not any(patient.is_alive() for patient in patients)


def test_a_search_with_less_than_a_clock_tick_left_asks_no_server(registry: Registry) -> None:
    # Windows ends the wait of a socket or of a lock at a tick of its clock, up to one tick
    # (1/64 s) before the time asked for: what a marketplace that timed out then leaves of a
    # search's time went to a request for the next one, which nothing answers in it.
    registry.replies[MARKET.format("acme/market")] = json_reply({"plugins": [plugin("a", "./a")]})
    with pytest.raises(RegistryError, match="it took too long to answer"):
        search("plugin", "", seconds=0.015)
    assert registry.paths == []


def tree(folder: Path) -> dict[str, bytes]:
    """The files under *folder*: path relative to it -> content."""
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*")) if path.is_file()
    }


def linked(name: str, target: str) -> tarfile.TarInfo:
    """A symbolic link *name* of the repository that names *target*."""
    return member("repo-main/" + name, tarfile.SYMTYPE, target)


def test_fetch_unpacks_one_folder_and_says_what_it_left_out(
    registry: Registry, tmp_path: Path,
) -> None:
    registry.archives[f"acme/tools@{SHA}"] = tarball(
        {
            "README.md": b"# tools\n",
            "plugins/x/.claude-plugin/plugin.json": b'{"name": "x"}',
            "plugins/x/skills/hello/SKILL.md": b"Hello.\n",
            "plugins/x/bin/run.sh": b"#!/bin/sh\n",
            "plugins/x/bad\\name.md": b"x",
            "plugins/y/notes.md": b"another plugin\n",
        },
        (
            member("repo-main/plugins/x/empty", tarfile.DIRTYPE),
            # Links to files of the folder are copies of them.
            linked("plugins/x/AGENTS.md", "skills/hello/SKILL.md"),
            linked("plugins/x/skills/hello/run", "../../bin/run.sh"),
            # Links to anything else are left out: a folder, a file outside the folder or
            # the archive, another link, nothing at all, a name nobody can check.
            linked("plugins/x/shared", "skills"),
            linked("plugins/x/outside.md", "../y/notes.md"),
            linked("plugins/x/passwd", "/etc/passwd"),
            linked("plugins/x/chain.md", "AGENTS.md"),
            linked("plugins/x/dangling.md", "missing.md"),
            linked("plugins/x/odd.md", "skills/a\x00b"),
            member("repo-main/plugins/x/hard.md", tarfile.LNKTYPE, "repo-main/README.md"),
            member("repo-main/plugins/x/pipe", tarfile.FIFOTYPE),
            linked("plugins/x/bad\u202ename", "bin/run.sh"),
        ),
    )
    folder, left_out = fetch_package("acme/tools", SHA, "plugins/x", tmp_path, "plugin")
    assert folder == tmp_path / "package"
    assert left_out == [
        "6 symbolic links", "2 entries that are no plain files", "2 files with unsafe names",
    ]
    assert tree(folder) == {
        ".claude-plugin/plugin.json": b'{"name": "x"}', "AGENTS.md": b"Hello.\n",
        "bin/run.sh": b"#!/bin/sh\n", "skills/hello/SKILL.md": b"Hello.\n",
        "skills/hello/run": b"#!/bin/sh\n",
    }
    assert not any(path.is_symlink() for path in folder.rglob("*"))
    assert os.access(folder / "skills" / "hello" / "run", os.X_OK)
    assert os.name == "nt" or not os.access(folder / "AGENTS.md", os.X_OK)
    assert sorted(os.listdir(tmp_path)) == ["archive.tar.gz", "package"]
    assert registry.paths == [f"/acme/tools/tar.gz/{SHA}"]


def test_fetch_unpacks_a_whole_repository_without_its_large_files(
    registry: Registry, tmp_path: Path,
) -> None:
    files = {"gemini-extension.json": b'{"name": "x"}', "model.bin": bytes(5 * 1024 * 1024 + 1)}
    registry.archives["acme/tools"] = tarball(files)
    folder, left_out = fetch_package("acme/tools", "", "", tmp_path)
    assert tree(folder) == {"gemini-extension.json": b'{"name": "x"}'}
    assert left_out == ["1 file over 5 MB"]
    assert registry.paths == ["/acme/tools/tar.gz/HEAD"]


REFUSED = [
    ("not a repository", "", ""), ("acme/..", "", ""), ("acme/tools", "-rf", ""),
    ("acme/tools", "/etc", ""), ("acme/tools", "a/../b", ""), ("acme/tools", "v1 x", ""),
    ("acme/tools", "v" * 201, ""), ("acme/tools", "", "../x"), ("acme/tools", "", "/x"),
    ("acme/tools", "", "./x"), ("acme/tools", "", "x/"), ("acme/tools", "", "-x"),
    ("acme/tools", "", "a b"), ("acme/tools", "", "/".join("d" * 33)),
]


@pytest.mark.parametrize(("repo", "ref", "path"), REFUSED)
def test_fetch_asks_for_nothing_but_a_repository_a_version_and_a_folder(
    registry: Registry, tmp_path: Path, repo: str, ref: str, path: str,
) -> None:
    with pytest.raises(RegistryError) as raised:
        fetch_package(repo, ref, path, tmp_path)
    assert str(raised.value) == "Not a GitHub repository, a version of it and a folder in it."
    assert (registry.paths, os.listdir(tmp_path)) == ([], [])


def refusal(registry: Registry, tmp_path: Path, archive: bytes | None, path: str = "") -> str:
    """Serve *archive* as ``acme/tools`` at v9; return why its folder *path* is not unpacked."""
    if archive is not None:
        registry.archives["acme/tools@v9"] = archive
    directory = tmp_path / str(len(registry.paths))
    directory.mkdir()
    with pytest.raises(RegistryError) as raised:
        fetch_package("acme/tools", "v9", path, directory, "plugin")
    # Whatever was unpacked before the refusal is in the folder the caller removes.
    assert set(os.listdir(directory)) <= {"archive.tar.gz", "package"}
    return str(raised.value)


def test_fetch_refuses_what_it_cannot_find_or_bound(registry: Registry, tmp_path: Path) -> None:
    assert refusal(registry, tmp_path, None) == (
        "The repository acme/tools, or its version v9, was not found on GitHub."
    )
    one = {"a.md": b"x"}
    assert refusal(registry, tmp_path, tarball(one), "plugins/none") == (
        "The repository acme/tools has no files in the folder plugins/none."
    )
    assert refusal(registry, tmp_path, tarball({})) == "The repository acme/tools has no files."
    assert refusal(registry, tmp_path, b"not a tarball") == (
        "The plugin's archive could not be unpacked."
    )
    outside = member("/etc/cron.d/evil", tarfile.REGTYPE)
    assert refusal(registry, tmp_path, tarball(one, (outside,))) == (
        "The plugin's archive holds an unsafe entry."
    )
    too_large = (
        "The plugin is too large to install (more than 10,000 files, 100 MB in all or 32 folders "
        "inside one another)."
    )
    many = {f"d{n % 100}/f{n}.md": b"" for n in range(10_001)}
    assert refusal(registry, tmp_path, tarball(many)) == too_large
    # A link is a file like the one it names: here one 33 folders down.
    deep = linked("d/" * 33 + "link.md", "../" * 33 + "a.md")
    assert refusal(registry, tmp_path, tarball(one, (deep,))) == too_large
