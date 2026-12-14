# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The catalogues and GitHub archives behind the Extensions and Plugins tabs.

An extension is a Gemini CLI extension, listed in the catalogue of its
gallery (``geminicli.com/extensions.json``); a plugin is a Claude Code
plugin, listed in the ``marketplace.json`` of Anthropic's marketplaces
on GitHub.  A query that names a repository is also asked of that
repository.  The files of either come out of the repository's archive
at codeload.github.com, as a skill's do.  A plugin whose folder has no
manifest has the entry of its marketplace as one
(:func:`entry_manifest`).  Every address is read from the environment
at call time (``KISS_EXTENSIONS_CATALOG_URL``, ``KISS_GITHUB_RAW_URL``,
``KISS_GITHUB_API_URL``, ``KISS_PLUGIN_MARKETPLACES``,
``KISS_SKILLS_ARCHIVE_URL``), so a test serves them from a local HTTP
server.

The catalogues and the archives are untrusted, and are read with the
bounded, timed code of :mod:`~kiss.agents.sorcar.skill_registry`.  A
row is built only from a repository, a version, a folder and a name
that each match a pattern, so no address and no path is built from
anything else; an entry of another shape is left out.
"""

from __future__ import annotations

import functools
import logging
import math
import operator
import os
import re
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kiss.agents.sorcar.packages import NAME_RE
from kiss.agents.sorcar.skill_registry import (
    _ARCHIVE_ERRORS,
    _DOWNLOAD_SECONDS,
    _MAX_FILE_BYTES,
    _MAX_SKILL_DEPTH,
    _SOURCE_RE,
    RegistryError,
    _block_deadline,
    _BoundedGzip,
    _download,
    _get_json,
    _listed,
    _members,
    _open,
    _Unpack,
    _unpack,
    downloads_within,
)

logger = logging.getLogger(__name__)

SEARCH_LIMIT = 50
"""The most rows :func:`search` returns."""
SEARCH_SECONDS = 45.0
"""The seconds all the downloads of one :func:`search` have together.

A search asks several addresses one after the other (the repository
its query names, then the catalogue or each marketplace: five with
Anthropic's three marketplaces), and a server may be silent for 20
seconds before each read.  The daemon that forwards a search to a
machine waits longer than this for the answer: its window is this
and a margin (``_SKILL_REPLY_SECONDS`` of
:mod:`kiss.server.sidebar_panels`)."""

# A catalogue is fetched again after an hour, or a minute after a
# refresh failed (the copy held is used meanwhile).
_CACHE_SECONDS = 3600.0
_RETRY_SECONDS = 60.0
# The gallery's catalogue is 1.8 MB, the largest marketplace 1.6 MB.
_MAX_CATALOG_BYTES = 16 * 1024 * 1024
# The one folder that is written: a whole repository for an extension.
_MAX_PACKAGE_FILES = 10_000
_MAX_PACKAGE_BYTES = 100 * 1024 * 1024
# A description is one line of a row.
_DESCRIPTION_CHARS = 300
# What is read of a query: every word of it is looked for in every
# package of a catalogue.
_QUERY_CHARS = 200
_MARKETPLACES = (
    "anthropics/claude-plugins-official anthropics/claude-plugins-community "
    "anthropics/knowledge-work-plugins"
)
# What a search says of rows that are not all there are.
_FROM_GITHUB = (
    "The catalogue of extensions did not answer: these are the repositories GitHub's search "
    "finds."
)
_MARKETPLACES_LEFT_OUT = "{} of the {} marketplaces did not answer, so plugins may be missing."
_REPOSITORY_ALONE = "Only the repository {} was asked. {}"
# What a search of plugins fails with when there is no marketplace to ask.
_NO_MARKETPLACE = (
    "No plugin marketplace is configured: KISS_PLUGIN_MARKETPLACES names no GitHub repository."
)
# A commit, tag or branch: never ``..``, never a leading ``-`` or ``/``.
_REF_RE = re.compile(r"(?![-/])(?!.*\.\.)[A-Za-z0-9._/@+-]{0,200}")
# One part of a folder's path in a repository; never ``.`` or ``..``.
_SEGMENT_RE = re.compile(r"(?!\.{1,2}$)[A-Za-z0-9._][A-Za-z0-9._-]{0,99}")
# A repository as its address on GitHub (``web``), as git's SSH address
# or as ``owner/repo``; ``rest`` is what follows the repository.
_GITHUB_RE = re.compile(
    r"(?P<web>https?://(?:www\.)?github\.com/)?(?:git@github\.com:)?"
    r"(?P<repo>[^/\s]+/[^/\s]+?)(?:\.git)?(?P<rest>/.*)?"
)
# What a lenient unpack leaves out, as (one of them, several of them).
_LEFT_OUT = {
    "link": ("symbolic link", "symbolic links"),
    "special": ("entry that is no plain file", "entries that are no plain files"),
    "name": ("file with an unsafe name", "files with unsafe names"),
    "large": (f"file over {_MAX_FILE_BYTES >> 20} MB", f"files over {_MAX_FILE_BYTES >> 20} MB"),
}

# One package of a catalogue: the lower-case text a query is looked for
# in, its search row and, for a plugin, what its marketplace says of it
# beside where it is (:func:`entry_manifest`).
_Entry = tuple[str, dict[str, Any], dict[str, Any]]


@dataclass
class _Catalogue:
    """One catalogue as it was last fetched.

    Attributes:
        lock: Held while it is fetched, so that two searches fetch it once.
        entries: Its packages.
        due: When it is fetched again (``time.monotonic()``); minus
            infinity before the first fetch.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    entries: list[_Entry] = field(default_factory=list)
    due: float = -math.inf


# Address -> the catalogue there.  The addresses are the gallery's and
# the configured marketplaces', so there are a handful.
_catalogues: dict[str, _Catalogue] = {}
_catalogues_lock = threading.Lock()


def _catalog_url() -> str:
    """Return the address of the extension catalogue (``KISS_EXTENSIONS_CATALOG_URL``)."""
    return os.environ.get("KISS_EXTENSIONS_CATALOG_URL") or "https://geminicli.com/extensions.json"


def _raw_url() -> str:
    """Return the base URL of GitHub's raw files (``KISS_GITHUB_RAW_URL`` replaces it)."""
    return (os.environ.get("KISS_GITHUB_RAW_URL") or "https://raw.githubusercontent.com").rstrip("/")


def _api_url() -> str:
    """Return the base URL of GitHub's API (``KISS_GITHUB_API_URL`` replaces it)."""
    return (os.environ.get("KISS_GITHUB_API_URL") or "https://api.github.com").rstrip("/")


def marketplaces() -> list[str]:
    """Return the repositories whose ``marketplace.json`` lists the plugins, in search order.

    ``KISS_PLUGIN_MARKETPLACES`` replaces Anthropic's three: GitHub
    repositories (``owner/repo``) separated by spaces or commas.  A
    word that is no repository is left out; a value without any
    repository leaves none to ask, which a search says.
    """
    named = re.split(r"[\s,]+", os.environ.get("KISS_PLUGIN_MARKETPLACES") or _MARKETPLACES)
    return [repo for repo in named if _SOURCE_RE.fullmatch(repo)]


def _text(value: Any) -> str:
    """Return *value* when it is a string, else ``""``."""
    return value if isinstance(value, str) else ""


def _github_repo(address: str, exact: bool) -> str:
    """Return the ``owner/repo`` that *address* names on GitHub, ``""`` when it names none.

    Args:
        address: ``owner/repo``, ``https://github.com/owner/repo`` or
            ``git@github.com:owner/repo``, each with or without ``.git``.
        exact: Refuse a web address that goes on after the repository
            (a page or a folder of it), as the other two forms always are.
    """
    found = _GITHUB_RE.fullmatch(address.strip())
    if found is None or (found["rest"] not in (None, "/") and (exact or not found["web"])):
        return ""
    return found["repo"] if _SOURCE_RE.fullmatch(found["repo"]) else ""


def _folder(path: str) -> str | None:
    """Return the folder *path* of a repository without its ``./`` and empty parts.

    Returns:
        The path with ``/`` between its parts, ``""`` for the
        repository's root; ``None`` when a part is ``..`` or is not
        made of letters, digits, ``.``, ``_`` and ``-`` (never a
        leading ``-``), or the path is deeper than a package may be.
    """
    parts = [part for part in path.split("/") if part not in ("", ".")]
    if len(parts) > _MAX_SKILL_DEPTH or not all(_SEGMENT_RE.fullmatch(part) for part in parts):
        return None
    return "/".join(parts)


def placed(repo: Any, ref: Any, path: Any) -> bool:
    """Return whether the three name a place a package is downloaded from.

    Args:
        repo: A GitHub repository, ``owner/repo``.
        ref: A commit, tag or branch of it, ``""`` for its default branch.
        path: A folder in it as :func:`search` writes one (``/``
            between its parts, no ``.`` or ``..``), ``""`` for its root.
    """
    return (
        isinstance(repo, str) and isinstance(ref, str) and isinstance(path, str)
        and bool(_SOURCE_RE.fullmatch(repo)) and bool(_REF_RE.fullmatch(ref))
        and _folder(path) == path
    )


def origin(repo: str, ref: str, path: str) -> tuple[str, str]:
    """Return what a row shows as the origin of a package, and its page on GitHub.

    Args:
        repo: Its GitHub repository, ``owner/repo``.
        ref: The commit, tag or branch it is installed from, ``""``
            for the default branch.
        path: Its folder in the repository, ``""`` for the root.

    Returns:
        ``(source, url)``: ``owner/repo`` and the repository's page,
        for a package in a folder ``owner/repo/path`` and the page of
        that folder.
    """
    page = f"https://github.com/{repo}"
    return (f"{repo}/{path}", f"{page}/tree/{ref or 'HEAD'}/{path}") if path else (repo, page)


def _row(
    kind: str, name: str, description: Any, repo: str, ref: str = "", path: str = "",
    stars: Any = None,
) -> dict[str, Any]:
    """Return the search row of the package *name* in the folder *path* of *repo* at *ref*.

    Args:
        kind: ``"extension"`` or ``"plugin"``.
        name: The package's name, which :data:`NAME_RE` matches.
        description: What a catalogue says about it; shown as one
            line, ``""`` when it is no string.
        repo: Its GitHub repository, ``owner/repo``.
        ref: The commit, tag or branch to install, ``""`` for the
            default branch.
        path: Its folder in the repository, ``""`` for the root.
        stars: The repository's stars; ``None`` unless an integer.
    """
    source, url = origin(repo, ref, path)
    return {
        "id": f"{kind}:{repo}:{ref}:{path}:{name}",
        "name": name,
        "description": " ".join(_text(description).split())[:_DESCRIPTION_CHARS],
        "source": source,
        "url": url,
        "stars": stars if type(stars) is int else None,
        "repo": repo,
        "ref": ref,
        "path": path,
    }


def _entry(row: dict[str, Any], manifest: dict[str, Any], *texts: Any) -> _Entry:
    """Return the catalogue entry of *row*, a plugin's with its *manifest*.

    A query is looked for in the row's name, repository and *texts*; a
    text that is a list (a plugin's tags) counts with each of its strings.
    """
    words = [row["name"], row["repo"], row["url"]]
    for text in texts:
        words += [_text(item) for item in text] if isinstance(text, list) else [_text(text)]
    return "\n".join(words).lower(), row, manifest


def _stars(entry: _Entry) -> int:
    """Sort key of the extension catalogue: the most starred first."""
    return -(entry[1]["stars"] or 0)


def _extension_entries(document: Any) -> list[_Entry]:
    """Return the extensions of the gallery's catalogue *document*, the most starred first.

    One entry per repository.  Left out: an entry whose repository is
    no GitHub ``owner/repo`` or whose extension has no usable name,
    neither of which can be installed.

    Raises:
        RegistryError: The catalogue is no list.
    """
    if not isinstance(document, list):
        raise RegistryError("geminicli.com sent a reply that could not be read.")
    entries: dict[str, _Entry] = {}
    for item in document:
        if not isinstance(item, dict):
            continue
        repo, name = _text(item.get("fullName")), _text(item.get("extensionName"))
        if not (_SOURCE_RE.fullmatch(repo) and NAME_RE.fullmatch(name)):
            continue
        described, repository = item.get("extensionDescription"), item.get("repoDescription")
        row = _row("extension", name, _text(described) or repository, repo, stars=item.get("stars"))
        entries.setdefault(row["url"].lower(), _entry(row, {}, described, repository))
    return sorted(entries.values(), key=_stars)


def _plugin_location(marketplace: str, root: str, source: Any) -> tuple[str, str, str] | None:
    """Return where the plugin whose marketplace entry has *source* is downloaded from.

    Args:
        marketplace: The repository of the marketplace.
        root: The marketplace's ``metadata.pluginRoot``, ``""`` without one.
        source: The entry's ``source``: a path in the marketplace's
            repository (``./plugins/x``, ``.``, or a bare name under
            *root*), or an object of the form ``github``, ``url`` or
            ``git-subdir``.

    Returns:
        ``(repo, ref, path)``; ``None`` for a source that is not a
        folder of a GitHub repository (``npm``, ``archive``,
        ``command``, another host) or names an unsafe version or path.
    """
    if isinstance(source, str):
        relative = source == "." or source.startswith("./")
        path = _folder(source if relative else f"{root}/{source}")
        return None if path is None else (marketplace, "", path)
    if not isinstance(source, dict):
        return None
    form = source.get("source")
    if form == "github":
        repo = _github_repo(_text(source.get("repo")), exact=True)
    elif form in ("url", "git-subdir"):
        repo = _github_repo(_text(source.get("url")), exact=True)
    else:
        return None
    ref = source.get("sha") or source.get("ref") or ""
    path = _folder(_text(source.get("path")))
    if not repo or path is None or not (isinstance(ref, str) and _REF_RE.fullmatch(ref)):
        return None
    return repo, ref, path


def _marketplace_entries(marketplace: str, document: Any) -> list[_Entry]:
    """Return the plugins the ``marketplace.json`` *document* lists, in the file's order.

    Left out: an entry without a usable name, and one that cannot be
    downloaded from GitHub (:func:`_plugin_location`).

    Args:
        marketplace: The repository of the marketplace.
        document: Its ``.claude-plugin/marketplace.json``.

    Raises:
        RegistryError: The document has no list of plugins.
    """
    metadata = document.get("metadata") if isinstance(document, dict) else None
    root = _text(metadata.get("pluginRoot")) if isinstance(metadata, dict) else ""
    entries = []
    for item in _listed(document, "plugins", "GitHub"):
        name = _text(item.get("name"))
        location = _plugin_location(marketplace, root, item.get("source"))
        if location and NAME_RE.fullmatch(name):
            row = _row("plugin", name, item.get("description"), *location)
            manifest = {key: value for key, value in item.items() if key != "source"}
            entries.append(_entry(
                row, manifest, item.get("displayName"), item.get("description"),
                item.get("category"), item.get("tags"), item.get("keywords"),
            ))
    return entries


def _catalogue(url: str, service: str, read: Callable[[Any], list[_Entry]]) -> list[_Entry]:
    """Return the packages of the catalogue at *url*, which is fetched at most once an hour.

    A thread that finds another one fetching it waits for that one, as
    long as its own downloads may take
    (:func:`~kiss.agents.sorcar.skill_registry.downloads_within`), and
    never longer than one download may.

    Args:
        url: The address of the catalogue, a JSON document.
        service: What to call its server in an error.
        read: Turns the document into its packages.

    Raises:
        RegistryError: The catalogue could not be fetched or read, or
            another thread was still fetching it when this one's time
            was over, and no earlier copy of it is held.
    """
    with _catalogues_lock:
        catalogue = _catalogues.setdefault(url, _Catalogue())
    left = min(_block_deadline.get() - time.monotonic(), _DOWNLOAD_SECONDS)
    if not catalogue.lock.acquire(timeout=max(left, 0.0)):
        if catalogue.due == -math.inf:
            raise RegistryError(f"{service} could not be reached (it took too long to answer).")
        return catalogue.entries
    try:
        now = time.monotonic()
        if now >= catalogue.due:
            try:
                catalogue.entries = read(_get_json(url, service, _MAX_CATALOG_BYTES))
                catalogue.due = now + _CACHE_SECONDS
            except RegistryError:
                if catalogue.due == -math.inf:
                    raise
                catalogue.due = now + _RETRY_SECONDS
        return catalogue.entries
    finally:
        catalogue.lock.release()


def _matching(entries: list[_Entry], words: list[str]) -> list[dict[str, Any]]:
    """Return the rows of *entries* whose text holds every one of *words*."""
    return [row for text, row, _ in entries if all(word in text for word in words)]


def _github_extensions(query: str) -> list[dict[str, Any]]:
    """Return the repositories GitHub finds for *query* under the topic of an extension.

    The most starred first.  The name of a row is the repository's:
    the extension's own is in a manifest this search does not read.

    Raises:
        RegistryError: GitHub could not be asked.
    """
    fields = urllib.parse.urlencode({
        "q": f"{query} topic:gemini-cli-extension".strip(), "sort": "stars", "order": "desc",
        "per_page": SEARCH_LIMIT,
    }, errors="replace")  # half a surrogate pair, which no URL carries, is sent as "?"
    reply = _get_json(f"{_api_url()}/search/repositories?{fields}", "GitHub")
    rows = []
    for item in _listed(reply, "items", "GitHub"):
        repo, name = _text(item.get("full_name")), _text(item.get("name"))
        if _SOURCE_RE.fullmatch(repo) and NAME_RE.fullmatch(name):
            stars = item.get("stargazers_count")
            rows.append(_row("extension", name, item.get("description"), repo, stars=stars))
    return rows


def _extensions(query: str, words: list[str]) -> tuple[list[dict[str, Any]], str]:
    """Return the catalogue's extensions that match *words*, the most starred first.

    Without the catalogue (it cannot be fetched and no copy is held),
    GitHub's search is asked for *query* instead.

    Returns:
        The rows, and the sentence that says so when they are GitHub's
        (``""`` for the catalogue's).

    Raises:
        RegistryError: Neither answered.
    """
    try:
        entries = _catalogue(_catalog_url(), "geminicli.com", _extension_entries)
    except RegistryError as failed:
        logger.debug("no extension catalogue (%s): asking GitHub's search", failed)
        try:
            return _github_extensions(query), _FROM_GITHUB
        except RegistryError as error:
            raise RegistryError(
                f"Neither the catalogue of extensions nor GitHub's search answered: {failed}"
            ) from error
    return _matching(entries, words), ""


def _marketplace(repo: str) -> list[_Entry]:
    """Return the plugins that the marketplace in the repository *repo* lists.

    Raises:
        RegistryError: Its ``marketplace.json`` could not be fetched or
            read and no earlier copy of it is held.
    """
    url = f"{_raw_url()}/{repo}/HEAD/.claude-plugin/marketplace.json"
    return _catalogue(url, "GitHub", functools.partial(_marketplace_entries, repo))


def _plugins(words: list[str]) -> tuple[list[dict[str, Any]], str]:
    """Return the marketplaces' plugins that match *words*.

    Those whose name holds every word first, then by marketplace, then
    by name; without words, in the order of the marketplaces and of
    their files.  A marketplace that cannot be fetched is left out.

    Returns:
        The rows, and the sentence that says how many marketplaces
        were left out (``""`` when none was).

    Raises:
        RegistryError: No marketplace is configured, or none of them
            could be fetched.
    """
    found: list[tuple[bool, int, str, dict[str, Any]]] = []
    failed: list[RegistryError] = []
    repos = marketplaces()
    if not repos:
        raise RegistryError(_NO_MARKETPLACE)
    for order, repo in enumerate(repos):
        try:
            entries = _marketplace(repo)
        except RegistryError as error:
            logger.debug("marketplace %s left out: %s", repo, error)
            failed.append(error)
            continue
        for row in _matching(entries, words):
            named = all(word in row["name"].lower() for word in words)
            found.append((not named, order, row["name"], row))
    if failed and len(failed) == len(repos):
        raise failed[0]
    if words:
        found.sort(key=operator.itemgetter(0, 1, 2))
    note = _MARKETPLACES_LEFT_OUT.format(len(failed), len(repos)) if failed else ""
    return [item[3] for item in found], note


def _asked_marketplace(repo: str) -> list[_Entry] | None:
    """Return the plugins that the marketplace in *repo* lists now; ``None`` when *repo* has none.

    Read from the repository each time, as a query that names it is
    answered: it need not be a configured marketplace.

    Raises:
        RegistryError: GitHub could not be asked, or the file has no
            list of plugins.
    """
    document = _optional_json(f"{_raw_url()}/{repo}/HEAD/.claude-plugin/marketplace.json")
    return None if document is None else _marketplace_entries(repo, document)


def declaring_marketplace(
    package: str, kind: str, repo: str, ref: str, path: str, name: str,
) -> str:
    """Return the marketplace that the search row with the id *package* was found in.

    Args:
        package: The ``id`` of a row of :func:`search`.
        kind: ``"extension"`` or ``"plugin"``.
        repo: The row's ``repo``, *ref* its ``ref``, *path* its
            ``path`` and *name* its ``name``.

    Returns:
        The repository of the marketplace a query named and the row
        was read from; ``""`` for any other row, and for an id that is
        not that of the row at this place.
    """
    place, _, marketplace = package.rpartition(":")
    if place != f"{kind}:{repo}:{ref}:{path}:{name}" or not _SOURCE_RE.fullmatch(marketplace):
        return ""
    return marketplace


def entry_manifest(
    repo: str, ref: str, path: str, name: str, marketplace: str = "",
    seconds: float = SEARCH_SECONDS,
) -> dict[str, Any]:
    """Return what a marketplace says of the plugin *name* in the folder *path* of *repo* at *ref*.

    A plugin without a ``plugin.json`` has the entry of its marketplace
    as its manifest: the entry then names its skills, commands,
    sub-agents and MCP servers.

    Args:
        repo: The plugin's GitHub repository, ``owner/repo``.
        ref: The commit, tag or branch of its row, ``""`` for the
            default branch.
        path: Its folder in the repository, ``""`` for the root.
        name: Its name.
        marketplace: The marketplace its search row was found in
            (:func:`declaring_marketplace`), ``""`` for a row that
            names none.
        seconds: How long the marketplaces may take to answer, all
            together, as those of a :func:`search` may: one not
            reached by then is not asked.

    Returns:
        The entry *marketplace* has now for the plugin at that place:
        what another marketplace says of it, or said when another
        search was answered, is not what the row was found as.
        Without *marketplace*, the entry of the first configured
        marketplace that lists the plugin there.  Either without the
        entry's ``source``; ``{}`` when no marketplace that can be
        asked lists it.
    """
    place = (repo, ref, path, name)
    with downloads_within(seconds):
        for asked in [marketplace] if marketplace else marketplaces():
            try:
                entries = (_asked_marketplace(asked) or []) if marketplace else _marketplace(asked)
            except RegistryError as error:
                logger.debug("marketplace %s not asked for a manifest: %s", asked, error)
                continue
            for _, row, manifest in entries:
                if (row["repo"], row["ref"], row["path"], row["name"]) == place:
                    return manifest
    return {}


def _optional_json(url: str) -> Any:
    """Return the JSON document at *url* of GitHub's raw files, ``None`` when there is none.

    Raises:
        RegistryError: GitHub could not be asked, or answered with
            anything but the document or HTTP 404.
    """
    try:
        return _get_json(url, "GitHub", _MAX_CATALOG_BYTES)
    except RegistryError as error:
        if error.status == 404:
            return None
        raise


def _manifest_rows(kind: str, repo: str, manifest: Any) -> list[dict[str, Any]]:
    """Return the row of the package whose *manifest* lies at the root of *repo*.

    No row for a manifest that is no object or has no usable name.
    """
    name = _text(manifest.get("name")) if isinstance(manifest, dict) else ""
    if not NAME_RE.fullmatch(name):
        return []
    return [_row(kind, name, manifest.get("description"), repo)]


def _repository_rows(kind: str, repo: str) -> list[dict[str, Any]]:
    """Return the packages of *kind* that the repository *repo* itself says it holds.

    An extension is the repository with a ``gemini-extension.json``.
    For plugins the repository is a marketplace (every plugin its
    ``marketplace.json`` lists) or, without that file, one plugin
    (``.claude-plugin/plugin.json``).  A repository with none of these
    files gives no row.  The ``id`` of a marketplace's row ends with
    *repo*: the marketplace need not be a configured one, and the
    install of a plugin without a manifest of its own asks it for the
    plugin's entry (:func:`declaring_marketplace`).

    Raises:
        RegistryError: GitHub could not be asked.
    """
    base = f"{_raw_url()}/{repo}/HEAD/"
    if kind == "extension":
        return _manifest_rows(kind, repo, _optional_json(base + "gemini-extension.json"))
    entries = _asked_marketplace(repo)
    if entries is not None:
        return [{**row, "id": f"{row['id']}:{repo}"} for _, row, _ in entries]
    return _manifest_rows(kind, repo, _optional_json(base + ".claude-plugin/plugin.json"))


def search(
    kind: str, query: str, seconds: float = SEARCH_SECONDS,
) -> tuple[list[dict[str, Any]], str]:
    """Return the extensions or plugins found for *query*.

    A query matches a package when each of its words occurs in the
    package's name, descriptions or repository (for a plugin also in
    its category, tags and keywords), whatever the case.  Extensions
    come the most starred first, plugins with those named by the query
    first.  A query under two characters lists the most starred
    extensions, or the first marketplace's plugins.  A query that is a
    repository (``owner/repo`` or its address on GitHub) is also asked
    of that repository, whose packages come first; they are the answer
    when no catalogue can be asked.

    Args:
        kind: ``"extension"`` or ``"plugin"``.
        query: What the user typed; its first 200 characters are read.
        seconds: How long the search may download, all its requests
            together.  What it has by then is the answer: a
            marketplace it did not reach is left out.

    Returns:
        At most :data:`SEARCH_LIMIT` rows ``{"id", "name",
        "description", "source", "url", "stars", "repo", "ref",
        "path"}``, one per package: its repository ``owner/repo``, the
        commit, tag or branch to install (``""``: the default branch)
        and its folder there (``""``: the root), which
        :func:`fetch_package` takes; ``source`` and ``url`` say where
        that is; ``stars`` is ``None`` when unknown; ``id`` is unique
        among the rows, and ends with the marketplace when the row is
        of a plugin listed by the marketplace that *query* names
        (:func:`declaring_marketplace`).
        And with them a sentence for the user when
        they are not all there may be (``""`` otherwise): marketplaces
        were left out, GitHub's search stood in for the catalogue of
        extensions, or only the repository the query names was asked.

    Raises:
        RegistryError: The repository the query names could not be
            asked, or no catalogue could and that repository gave no row.
    """
    query = query.strip()[:_QUERY_CHARS]
    words = query.lower().split() if len(query) >= 2 else []
    repo = _github_repo(query, exact=False)
    with downloads_within(seconds):
        rows = _repository_rows(kind, repo) if repo else []
        try:
            listed, note = _extensions(query, words) if kind == "extension" else _plugins(words)
            rows += listed
        except RegistryError as error:
            if not rows:
                raise
            note = _REPOSITORY_ALONE.format(repo, error)
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        # An extension is its repository, whatever a stale catalogue calls it.
        name = row["name"] if kind == "plugin" else ""
        unique.setdefault((row["repo"].lower(), row["path"], name), row)
    return [dict(row) for row in list(unique.values())[:SEARCH_LIMIT]], note


def _top_folder(path: Path, what: str) -> str:
    """Return the one folder at the top of the archive at *path*, ``""`` for an empty archive.

    GitHub names it after the repository and the version.
    """
    with _BoundedGzip(path) as stream, _open(stream) as archive:
        first = next(_members(archive, stream, what), None)
    return first.name.split("/", 1)[0] if first else ""


def fetch_package(
    repo: str, ref: str, path: str, directory: Path, what: str = "package",
) -> tuple[Path, list[str]]:
    """Download the repository *repo* and unpack its folder *path*.

    Args:
        repo: The GitHub repository, ``owner/repo``.
        ref: The commit, tag or branch to download, ``""`` for the
            default branch.
        path: The package's folder in the repository, ``""`` for all
            of it.
        directory: An existing directory of the caller's; the archive
            is downloaded into it and the folder unpacked beside it.
        what: The word for the package in an error ("extension").

    Returns:
        The unpacked folder, ``directory / "package"``, and what was
        left out of it, a phrase each ("3 symbolic links", "1 file
        over 5 MB"): a file over 5 MB, an entry that is no plain file
        or directory, an unsafe file name.  A symbolic link to a file
        of the folder is written as a copy of that file.

    Raises:
        RegistryError: *repo*, *ref* or *path* is not what its name
            says, the repository could not be downloaded or has no
            file in the folder, or the folder holds more than 10,000
            files, 100 MB in all or 32 folders inside one another.
    """
    if not placed(repo, ref, path):
        raise RegistryError("Not a GitHub repository, a version of it and a folder in it.")
    archive = _download(repo, ref, directory)
    package = directory / "package"
    rules = _Unpack(what, _MAX_PACKAGE_FILES, _MAX_PACKAGE_BYTES, lenient=True)
    try:
        folder = "/".join(filter(None, (_top_folder(archive, what), path)))
        left_out = _unpack(archive, folder, package, rules)
        empty = not any(package.iterdir())
    except _ARCHIVE_ERRORS as error:
        raise RegistryError(f"The {what}'s archive could not be unpacked.") from error
    if empty:
        where = f" in the folder {path}" if path else ""
        raise RegistryError(f"The repository {repo} has no files{where}.")
    return package, [
        f"{left_out[key]} {words[left_out[key] > 1]}"
        for key, words in _LEFT_OUT.items() if left_out[key]
    ]
