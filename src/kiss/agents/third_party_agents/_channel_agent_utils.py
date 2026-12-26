# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Shared helpers for channel agent backends and local config persistence."""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import sys
import time as _time
from collections.abc import Callable, Collection, Iterable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import yaml

from kiss.agents.seas.base.base_sea import BaseSea
from kiss.agents.sorcar.channel_workspace import (
    current_workspace,
    use_workspace,
    use_workspace_in_process,
)
from kiss.agents.sorcar.my_chrome import use_my_chrome
from kiss.agents.third_party_agents import channel_accounts
from kiss.agents.third_party_agents._device_auth import sign_in_callback
from kiss.core import guard_proxy, user_context
from kiss.core.brand import HOME_DIR
from kiss.core.config import kiss_home
from kiss.core.file_lock import exclusive_file_lock, lock_exclusive, unlock
from kiss.core.utils import atomic_write_text

logger = logging.getLogger(__name__)

SILENCE_TOKENS = frozenset({"[SILENT]", "NO_REPLY"})


def summary_for_reply(result: str) -> str | None:
    """Extract the automatic reply text from a task-result YAML string.

    Implements Hermes-style silence tokens: when the agent's summary is
    exactly ``[SILENT]`` or ``NO_REPLY`` (optionally wrapped in HTML
    tags by the daemon's HTML conversion), the automatic reply is
    suppressed.

    Args:
        result: YAML string with 'success' and 'summary' keys, as
            returned by ``run_agent_via_kiss_web``.

    Returns:
        The reply text, or ``None`` when the summary is a silence token.
    """
    try:
        result_yaml = yaml.safe_load(result)
    except yaml.YAMLError:
        result_yaml = None
    summary = (result_yaml.get("summary", "") if isinstance(result_yaml, dict) else "") or result
    if re.sub(r"<[^>]+>", "", summary).strip() in SILENCE_TOKENS:
        return None
    return summary


_CONTINUATIONS = frozenset({"next_page_token", "page_token", "next_cursor"})
"""The keys under which the result of a tool that lists by pages names the page that follows."""


def _cut(
    root: dict[str, Any], holder: Any, key: Any, least: int, limit: int, indent: int | None
) -> None:
    """Cut the string or list ``holder[key]`` to the longest prefix with which *root* fits.

    Args:
        root: The whole result, which contains *holder*.
        holder: The dict or list that holds the value to cut.
        key: The value's key or index in *holder*.
        least: The shortest prefix to keep, even if *root* still does not fit.
        limit: The maximum length of the encoded *root*.
        indent: The ``json.dumps`` indent.
    """
    value = holder[key]
    low, high = least, len(value) - 1
    while low < high:
        middle = (low + high + 1) // 2
        holder[key] = value[:middle]
        if len(json.dumps(root, indent=indent)) <= limit:
            low = middle
        else:
            high = middle - 1
    holder[key] = value[:low]


def _shorten(root: dict[str, Any], holder: Any, limit: int, indent: int | None) -> bool:
    """Shorten the largest string or collection in *holder*, in place.

    A string or a list of several items is cut to the longest prefix
    with which *root* fits (a list keeps its first item); a collection
    of one item is shortened inside.  The ``id`` of a record is never
    cut, nor is a record emptied: a prefix of an id names nothing.

    Args:
        root: The whole result, which contains *holder*.
        holder: A dict or list of decoded JSON values.
        limit: The maximum length of the encoded *root*.
        indent: The ``json.dumps`` indent.

    Returns:
        Whether anything was removed.
    """
    keys = range(len(holder)) if isinstance(holder, list) else list(holder)
    for _, key in sorted(((len(json.dumps(holder[k])), k) for k in keys), reverse=True):
        value = holder[key]
        if (holder is root and key in _CONTINUATIONS) or key == "id":
            continue  # a part of a continuation continues nothing, a part of an id names nothing
        if isinstance(value, str) and value:
            _cut(root, holder, key, 0, limit, indent)
            return True
        if isinstance(value, list) and len(value) > 1:
            _cut(root, holder, key, 1, limit, indent)
            return True
        if isinstance(value, (list, dict)) and _shorten(root, value, limit, indent):
            return True
    return False


def dump_bounded(payload: dict[str, Any], limit: int = 8000, indent: int | None = 2) -> str:
    """Serialize a tool result to JSON text of at most *limit* characters.

    Slicing the encoded text cuts inside a JSON token and drops whatever
    follows (a continuation token, the closing braces).  This shortens
    the values instead (:func:`_shorten`) until the text fits and marks
    the result ``"truncated": true``.  A continuation
    (:data:`_CONTINUATIONS`) is never cut, and a page that lost items is
    returned without it: it names what follows the whole page, so it
    would skip them.  Such a page is one to ask for again in smaller
    pieces (:func:`fitting`).  A result that is too long with all of
    that cut (a continuation or the id of a record takes the room) is
    answered with an error of its own.  *payload* is not modified.

    Args:
        payload: The result to serialize.
        limit: The maximum length of the returned text.
        indent: The ``json.dumps`` indent.

    Returns:
        Valid JSON text.
    """
    text = json.dumps(payload, indent=indent)
    if len(text) <= limit:
        return text
    shortened = {**json.loads(text), "truncated": True}
    lengths = {key: len(value) for key, value in shortened.items() if isinstance(value, list)}
    text = json.dumps(shortened, indent=indent)
    while len(text) > limit and _shorten(shortened, shortened, limit, indent):
        text = json.dumps(shortened, indent=indent)
    if any(len(shortened[key]) < length for key, length in lengths.items()):
        for key in _CONTINUATIONS:
            shortened.pop(key, None)
        text = json.dumps(shortened, indent=indent)
    if len(text) > limit:
        return json.dumps({"ok": False, "error": f"The result does not fit in {limit} characters."})
    return text


def fitting(payload: dict[str, Any], key: str, limit: int = 8000, indent: int | None = 2) -> int:
    """Return how many items of the page ``payload[key]`` a result of *limit* characters holds.

    A tool that lists by pages asks for a page of that many items when
    its page holds more: the shorter page comes with a continuation of
    its own, where :func:`dump_bounded` would cut the page and leave
    the continuation out.

    Args:
        payload: A tool result.
        key: The key of its list of items; a result without it (an error) has none.
        limit: The maximum length of the encoded result.
        indent: The ``json.dumps`` indent.

    Returns:
        The length of the longest prefix of the list with which
        *payload* fits; 1 when not even its first item fits.
    """
    if key not in payload or len(json.dumps(payload, indent=indent)) <= limit:
        return len(payload.get(key, ()))
    page = dict(payload)
    _cut(page, page, key, 1, limit, indent)
    return len(page[key])


_NON_TOOL_METHODS = frozenset(
    {
        "connect",
        "find_channel",
        "find_user",
        "join_channel",
        "poll_messages",
        "send_message",
        "send_typing",
        "is_from_bot",
        "strip_bot_mention",
        "disconnect",
        "get_tool_methods",
        "poll_thread_messages",
        "ack_message",
        "reply_route",
        "bind_channel_state",
        "poll_saved",
        # The read-only reader of kiss.agents.third_party_agents.recent_messages.
        "recent_messages",
        # The chat page's methods of kiss.agents.third_party_agents.chat_apps.
        "chat_conversations",
        "chat_messages",
        "chat_send",
    }
)


class ToolMethodBackend:
    """Mixin that exposes public backend methods as agent tools.

    Public methods are discovered dynamically and filtered to exclude
    channel protocol and infrastructure methods.

    Provides sensible defaults for all infrastructure methods so that
    channel backends only need to override methods with non-trivial
    behaviour (e.g. Slack's ``find_channel`` which queries the API).
    """

    _connection_info: str = ""

    @property
    def connection_info(self) -> str:
        """Human-readable connection status string."""
        return self._connection_info

    def find_channel(self, name: str) -> str | None:
        """Return *name* as the channel ID.

        Override for platforms that resolve names via an API call.

        Args:
            name: Channel name or identifier.

        Returns:
            The channel identifier, or ``None`` if *name* is empty.
        """
        return name if name else None

    def find_user(self, username: str) -> str | None:
        """Return *username* as the user ID.

        Override for platforms that resolve usernames via an API call.

        Args:
            username: Username or identifier.

        Returns:
            The user identifier, or ``None`` if *username* is empty.
        """
        return username if username else None

    def join_channel(self, channel_id: str) -> None:
        """No-op.  Override for platforms that require joining a channel.

        Args:
            channel_id: Channel identifier.
        """

    def disconnect(self) -> None:
        """No-op.  Override for platforms that need connection cleanup."""

    def is_from_bot(self, msg: dict[str, Any]) -> bool:
        """Return ``False``.  Override for platforms that can identify bot messages.

        Args:
            msg: Message dict from :meth:`poll_messages`.

        Returns:
            Whether the message was sent by the bot itself.
        """
        return False

    def strip_bot_mention(self, text: str) -> str:
        """Return *text* unchanged.  Override for platforms with bot @-mentions.

        Args:
            text: Raw message text.

        Returns:
            Text with bot mentions removed.
        """
        return text

    def send_typing(self, channel_id: str, thread_ts: str = "") -> None:
        """No-op.  Override for platforms with typing indicators.

        Args:
            channel_id: Channel identifier.
            thread_ts: Optional thread timestamp the indicator applies to.
        """

    def get_tool_methods(self) -> list:
        """Return the backend's public tool methods.

        Returns:
            List of bound callable methods intended for LLM tool use.
        """
        return [
            getattr(self, name)
            for name in sorted(dir(self))
            if not name.startswith("_")
            and name not in _NON_TOOL_METHODS
            and callable(getattr(self, name))
        ]


# What reading a JSON file raises for the file as it is on disk: it cannot be
# read; it is not UTF-8, not JSON, or holds an integer past Python's digit
# limit (each a ``ValueError``); it nests deeper than the parser goes.
_UNREADABLE_JSON = (OSError, ValueError, RecursionError)


def load_json_config(path: Path, required_keys: tuple[str, ...]) -> dict[str, str] | None:
    """Load a JSON config file containing string values.

    Args:
        path: Config file path.
        required_keys: Keys that must be present and non-empty.

    Returns:
        Loaded string dictionary, or ``None`` if the file is missing,
        malformed, not a dict, or lacks a required key.
    """
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except _UNREADABLE_JSON:
        return None
    if not isinstance(data, dict):
        return None
    if any(not data.get(key) for key in required_keys):
        return None
    result: dict[str, str] = {}
    for key, value in data.items():
        result[str(key)] = "" if value is None else str(value)
    return result


def config_lock_path(path: Path) -> Path:
    """Return the path of the lock file of the config file at *path*.

    Args:
        path: The config file.

    Returns:
        Its ``<name>.lock`` sibling, which :func:`config_file_lock` locks.

    Raises:
        ValueError: When it is a link and the bound account is not
            ``default`` (:func:`.channel_accounts.not_a_link`).
    """
    return channel_accounts.not_a_link(path.parent / (path.name + ".lock"))


@contextlib.contextmanager
def config_file_lock(path: Path) -> Iterator[None]:
    """Serialize read-modify-write cycles on a config file.

    Acquires an exclusive file lock on a ``<name>.lock`` sibling
    of *path*, shared by every config writer across threads AND
    processes: :func:`save_json_config` and :func:`clear_json_config`
    take it around each write, and read-modify-write helpers (the
    Muse-auth secret scrubbers) hold it across their whole
    read-compare-replace cycle, making that cycle a true compare-and-
    swap — a newer value another writer lands can only arrive before
    the cycle's read (so the comparison sees it) or after its write
    (so it survives), never in between.  :func:`enroll_credential`
    holds it across a whole vault enrollment the same way.

    The lock is NOT reentrant across separate opens, even in one
    thread: code already holding this lock must write with the raw
    primitives (:func:`write_private_file`, ``Path.unlink``), never via
    :func:`save_json_config`/:func:`clear_json_config`.

    Args:
        path: The config file whose writers must be serialized.

    Yields:
        None while the lock is held.

    Raises:
        ValueError: When the lock file is a link and the bound account
            is not ``default`` (:func:`.channel_accounts.open_beside`).
    """
    with channel_accounts.open_beside(config_lock_path(path)) as lock_file:
        lock_exclusive(lock_file)
        try:
            yield
        finally:
            unlock(lock_file)


def write_private_file(path: Path, content: str) -> None:
    """Write *content* to *path* atomically with owner-only permissions.

    Delegates to :func:`kiss.core.utils.atomic_write_text` with
    ``mode=0o600``: the content is staged in a uniquely named sibling
    file (created ``0o600`` by :func:`tempfile.mkstemp`) and renamed
    over *path*, so concurrent readers never observe a torn file,
    concurrent writers never clobber each other's temp file, and secret
    content is never even briefly world-readable.  On Windows the
    rename waits out a concurrent reader holding *path* open, where a
    bare ``os.replace`` raises ``PermissionError``.

    Args:
        path: Destination file path.
        content: Full text content to persist.
    """
    atomic_write_text(path, content, mode=0o600)


def save_json_config(path: Path, data: dict[str, str]) -> None:
    """Save a JSON config file atomically with restricted permissions.

    Takes :func:`config_file_lock`, so the write serializes against
    concurrent read-modify-write cycles (the Muse-auth scrubbers);
    never call this while already holding that lock.

    Args:
        path: Config file path.
        data: String dictionary to persist.
    """
    with config_file_lock(path):
        write_private_file(path, json.dumps(data, indent=2))


def probe_credential(
    url: str, headers: dict[str, str], params: dict[str, str] | None = None
) -> tuple[Any, str]:
    """Check a new credential with one direct ``GET``, before anything stores it.

    A Muse-auth enrollment probes the credential first, so one the
    service rejects leaves the previous enrollment and config as they
    were.  The request bypasses ambient proxy/netrc settings and never
    follows a redirect (the credential must not reach another origin).

    Args:
        url: A read endpoint that answers an accepted credential.
        headers: The request headers (carrying a header credential).
        params: Query parameters (carrying a URL credential), if any.

    Returns:
        ``(decoded JSON body, "")`` on HTTP 200, else ``(None, detail)``
        where *detail* never contains the credential.
    """
    import requests

    session = requests.Session()
    session.trust_env = False
    try:
        with session:
            resp = session.get(
                url, params=params, headers=headers, timeout=30, allow_redirects=False
            )
            if resp.status_code != 200:
                return None, f"HTTP {resp.status_code}"
            return resp.json(), ""
    except Exception as e:
        return None, f"{type(e).__name__} while validating the credential"


def clear_json_config(path: Path) -> None:
    """Delete a JSON config file if it exists.

    Takes :func:`config_file_lock` (see :func:`save_json_config`);
    never call this while already holding that lock.

    Args:
        path: Config file path.
    """
    with config_file_lock(path):
        if path.exists():
            path.unlink()


def save_refreshed_tokens(
    path: Path, refresh_token: str, tokens: dict[str, str]
) -> dict[str, str] | None:
    """Save the *tokens* that a refresh grant answered into the config they were refreshed from.

    A gateway, a tool of an agent or the status probe has a token that
    is about to expire refreshed, and the provider answers a while
    later.  By then the account may have been signed out or deleted
    (:func:`delete_named_account`, Slack's ``_remove_workspace``), or
    signed in anew.  Written there, the answer would bring the deleted
    account back, its folder and its credential, or replace the newer
    sign-in.  So the tokens go only into a config that still holds
    *refresh_token*, the one the grant was made with, and for a config
    that is gone nothing is made, not its lock file either.

    :func:`state_changes` is held for the look and the write, so the
    deletion of the account comes before both or after both, and
    :func:`config_file_lock`, so a sign-in or a clear does.  No request
    to the provider is made under either.

    Args:
        path: The config file of the bound account.
        refresh_token: The refresh token the grant was made with.
        tokens: The keys the grant renews (``access_token``,
            ``refresh_token``, ``expires_at``).

    Returns:
        The config as it is stored now: with *tokens* when they were
        saved, else what another refresh or sign-in stored, and
        ``None`` when no sign-in is stored any more.
    """
    with state_changes():
        if not path.exists():
            return None
        with config_file_lock(path):
            stored = load_json_config(path, ("access_token",))
            if stored is not None and stored.get("refresh_token") == refresh_token:
                stored.update(tokens)
                write_private_file(path, json.dumps(stored, indent=2))
            return stored


def enroll_credential(
    path: Path,
    metadata: dict[str, str] | None,
    service: str,
    credential: dict[str, Any] | None,
    hosts: tuple[str, ...] = (),
    insecure_hosts: tuple[str, ...] = (),
    scopes: tuple[str, ...] = (),
) -> None:
    """Store a Muse vault credential and its ``config.json`` metadata as one enrollment.

    The connector's :func:`config_file_lock` is held across both steps,
    so competing enrollments in any process (and every other config
    writer) serialize: one enrollment's metadata never ends up next to
    another's credential.  The metadata is written first, so a failure
    to take the lock or to write the file leaves the vault untouched.
    If anything fails or is interrupted (a Stop) after that, the vault's
    credential generation decides: unchanged means the store did not
    land, so the previous file is put back (no other writer can have
    replaced it while the lock was held); changed means it landed even
    if its reply was lost, so the new metadata stays.

    Args:
        path: The connector's ``config.json``.
        metadata: The non-secret settings to write, or ``None`` to
            delete the file.
        service: The Muse vault service name.
        credential: The credential to store; ``None`` for a
            configuration without a secret, which drops the one the
            vault holds.
        hosts: Origins the credential may be injected into.
        insecure_hosts: The subset of *hosts* allowed over plain HTTP.
        scopes: The scopes the credential was granted.
    """
    from kiss.agents.third_party_agents.muse_auth.client import (
        clear_credentials,
        credential_generation,
        store_credentials,
    )

    with config_file_lock(path):
        try:
            previous: str | None = path.read_text()
        except FileNotFoundError:
            previous = None
        generation = credential_generation(service)
        try:
            _replace_config(path, None if metadata is None else json.dumps(metadata, indent=2))
            if credential is None:
                clear_credentials(service, generation)
            else:
                store_credentials(
                    service, credential, list(scopes), hosts=hosts, insecure_hosts=insecure_hosts
                )
        except BaseException:
            if not _vault_moved_on(service, generation):
                _replace_config(path, previous)
            raise


def _vault_moved_on(service: str, generation: str) -> bool:
    """Return whether *service*'s vault credential is no longer *generation*.

    A daemon that cannot be asked counts as "no": the failure that left
    it unreachable most likely kept the store from landing too.
    """
    from kiss.agents.third_party_agents.muse_auth.client import credential_generation

    try:
        return credential_generation(service) != generation
    except Exception:
        return False


def _replace_config(path: Path, text: str | None) -> None:
    """Write *text* to *path* privately, or delete *path* when *text* is ``None``."""
    if text is None:
        path.unlink(missing_ok=True)
    else:
        write_private_file(path, text)


def clear_enrollment(path: Path, service: str) -> None:
    """Delete a connector's ``config.json`` and its Muse vault credential as one clear.

    With Muse-auth on it is :func:`enroll_credential` with nothing to
    store, whose :func:`config_file_lock` is held across both removals:
    a sign-in in another thread or process lands whole before the clear
    (and is cleared whole) or whole after it (and stays whole), never
    its metadata without its credential.  A clear that fails at either
    step (the file cannot be removed, or the vault cannot be asked
    because no daemon can be started) raises with the sign-in whole:
    the vault is asked only once the file is gone, and the file is put
    back when the vault still holds the credential.  The clear names
    the credential generation read under the lock: the daemon may run
    it after its caller is gone and the lock is free again, and a
    sign-in stored by then stays.  While Muse-auth is off only the file
    is removed, under the same lock.

    Args:
        path: The connector's ``config.json``.
        service: The Muse vault service name.
    """
    from kiss.agents.third_party_agents.muse_auth._common import muse_auth_enabled

    if muse_auth_enabled():
        enroll_credential(path, None, service, None)
        return
    with config_file_lock(path):
        path.unlink(missing_ok=True)


class ChannelConfig:
    """Encapsulates the 4-function config persistence pattern used by channel agents.

    Replaces the repeated ``_config_path`` / ``_load_config`` / ``_save_config`` /
    ``_clear_config`` boilerplate in each channel agent module.

    Args:
        channel_dir: Directory for this channel (e.g. ``~/.kiss/third_party_agents/discord``).
        required_keys: Keys that must be present and non-empty for a valid config.
        subdir: For a second config of a channel (Discord's webhook), the
            folder of its file inside each account's folder; ``""`` for the
            channel's own config.
    """

    def __init__(
        self, channel_dir: Path, required_keys: tuple[str, ...], subdir: str = ""
    ) -> None:
        self._channel_dir = channel_dir
        self.required_keys = required_keys
        self._subdir = subdir
        self._kiss_relative_dir: Path | None = None
        # The homes a channel dir may have been built under: the current
        # one (the bundled agents' ``kiss_home() / ...`` constants), the
        # brand's default, and the stock ``~/.kiss`` that channel modules
        # outside this package spell out literally.
        for home in (kiss_home(), Path.home() / HOME_DIR, Path.home() / ".kiss"):
            try:
                self._kiss_relative_dir = channel_dir.relative_to(home)
                break
            except ValueError:
                continue

    @property
    def path(self) -> Path:
        """Config file path, resolved lazily so ``KISS_HOME`` is honoured.

        Channel dirs under a KISS home (the current one at construction
        time, the brand's default or the stock ``~/.kiss``) are rebased
        onto the current ``kiss_home()`` on every access, so a
        ``KISS_HOME`` set later is honoured (the test suite points it at a
        fresh per-process temp dir, isolating config state between
        parallel test runs and protecting the user's real configs) and a
        white-label brand's home is used for every channel.  Inside a
        guest context ``kiss_home()`` is the guest's store, so every
        user has their own file; a channel dir outside every KISS home
        would be one file for all users, so a guest's is kept in the
        store under the dir's name.

        That is the file of the account ``default``.  Code bound to
        another account
        (:func:`~kiss.agents.sorcar.channel_workspace.current_workspace`)
        gets that account's file, in ``accounts/<account>/`` of the same
        dir (:meth:`account_path`).

        Raises:
            ValueError: When the bound account is no account name, or a
                link is on the way to its file.
        """
        return self.account_path(self._subdir, "config.json")

    def account_path(self, *parts: str) -> Path:
        """Return the path of a file or folder the bound account keeps in this channel's dir.

        Every file of an account is named through here: its configs,
        the state of its gateway, the store of a program it runs.

        Args:
            *parts: The names from the account's folder down to the file;
                none for the folder itself.

        Returns:
            The path in the channel's dir for the account ``default``,
            in ``accounts/<account>/`` of it for another one
            (:func:`channel_accounts.path`).

        Raises:
            ValueError: When the bound account is no account name, or a
                link is on the way from the channel's dir to the path.
        """
        if self._kiss_relative_dir is not None:
            channel_dir = kiss_home() / self._kiss_relative_dir
        elif user_context.current() is not None:
            channel_dir = kiss_home() / "third_party_agents" / self._channel_dir.name
        else:
            channel_dir = self._channel_dir
        return channel_accounts.path(channel_dir, *parts)

    def load(self) -> dict[str, str] | None:
        """Load the config, returning ``None`` if missing or invalid.

        Returns:
            Loaded string dictionary, or ``None``.
        """
        return load_json_config(self.path, self.required_keys)

    def load_metadata(self) -> dict[str, str] | None:
        """Load the config without enforcing the required keys.

        Muse-auth migration scrubs the secret key out of ``config.json``
        while non-secret settings (``base_url``, ``channel_model_name``,
        ...) survive; :meth:`load` would report such a file as invalid,
        but metadata readers still need those settings.

        Returns:
            The stored string dictionary, or ``None`` when the file is
            missing or not a JSON object.
        """
        try:
            data = json.loads(self.path.read_text())
        except _UNREADABLE_JSON:
            return None
        if not isinstance(data, dict):
            return None
        return {str(k): str(v) for k, v in data.items()}

    def load_secret(self, key: str) -> str:
        """Return the secret stored under *key*, or ``""`` when there is none.

        For a secret that stays in ``config.json`` (an inbound
        webhook-verification key).  Only a JSON string is a secret:
        :meth:`load_metadata` would turn ``null`` or ``false`` into the
        texts ``"None"`` and ``"False"``, keys anyone can guess.

        Args:
            key: The config key of the secret.

        Returns:
            The stored string; ``""`` for a missing or unreadable file,
            a missing key, a value that is not a string, or a string no
            key can be made of (an escaped lone surrogate).
        """
        try:
            value = json.loads(self.path.read_text(encoding="utf-8")).get(key)
            if not isinstance(value, str):
                return ""
            value.encode()
        except (*_UNREADABLE_JSON, AttributeError):
            return ""
        return value

    def save(self, data: dict[str, str]) -> None:
        """Save *data* to the config file with restricted permissions.

        Args:
            data: String dictionary to persist.
        """
        save_json_config(self.path, data)

    def clear(self) -> None:
        """Delete the config file if it exists."""
        clear_json_config(self.path)

    def scrub_secrets(self, secret_keys: tuple[str, ...]) -> None:
        """Remove vault-migrated secret keys from ``config.json``.

        Finishes a Muse-auth migration automatically: non-secret
        metadata keys survive (readable via :meth:`load_metadata`) and
        the file is deleted when nothing but the secrets was stored.

        The whole read-filter-write cycle runs under
        :func:`config_file_lock`, so a concurrent :meth:`save` can never
        land between the read and the write and be overwritten by the
        stale filtered copy.  The lock is not reentrant, hence the raw
        :func:`write_private_file` / ``unlink`` calls inside the block.

        Args:
            secret_keys: Keys holding real credentials (e.g. ``("token",)``).
        """
        with config_file_lock(self.path):
            self.scrub_secrets_locked(secret_keys)

    def scrub_secrets_locked(self, secret_keys: tuple[str, ...]) -> None:
        """:meth:`scrub_secrets` for a caller that already holds :func:`config_file_lock`.

        A migration that reads the config, stores its secret in the
        vault and scrubs it holds the lock across all three steps, so
        the file it scrubs is the file it migrated: a concurrent save or
        enrollment lands whole before the read or whole after the scrub.

        Args:
            secret_keys: Keys holding real credentials (e.g. ``("token",)``).
        """
        try:
            cfg = json.loads(self.path.read_text())
        except _UNREADABLE_JSON:
            return
        if not isinstance(cfg, dict) or not any(k in cfg for k in secret_keys):
            return
        kept = {str(k): str(v) for k, v in cfg.items() if k not in secret_keys and v}
        _replace_config(self.path, json.dumps(kept, indent=2) if kept else None)


_BREAKER_FAILURE_LIMIT = 5
_BREAKER_PAUSE_SECONDS = 900.0
_MAX_THREADS_PER_TICK = 20
_THREAD_PAGE_SIZE = 100
_THREAD_MAX_AGE_SECONDS = 7 * 24 * 3600.0


def _ts_float(value: Any) -> float:
    """Parse a message timestamp as a float, returning ``0.0`` on failure.

    Args:
        value: Timestamp string (or any value) to parse.

    Returns:
        The timestamp as a float, or ``0.0`` when unparseable.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _thread_replies(
    poll_thread: Callable[..., Any], channel_id: str, thread_ts: str, oldest: str
) -> list[dict[str, Any]]:
    """Return the replies of a thread from *oldest* on, read a page at a time.

    A backend returns the oldest replies from *oldest* on, as many as it
    is asked for, and the cursor past them; fewer only when the thread
    has no more.  What a service itself cuts short of that is the
    backend's to read on (Slack names the next page in its answer, and
    its backend follows it): how many replies one answer of the service
    holds says nothing about the end of the thread.  A full page may
    have been cut: the read goes on from its cursor until a page is not
    full or its cursor did not move.  So a reply past the first page is
    found, however many bot posts and ignored replies come before it.

    Args:
        poll_thread: The backend's ``poll_thread_messages``.
        channel_id: Channel ID containing the thread.
        thread_ts: The thread parent timestamp.
        oldest: Where to start: a timestamp of the thread, or ``"0"``.

    Returns:
        The replies of every page, in the order they were returned.
    """
    replies: list[dict[str, Any]] = []
    while True:
        page, cursor = poll_thread(channel_id, thread_ts, oldest, limit=_THREAD_PAGE_SIZE)
        replies += page
        if len(page) < _THREAD_PAGE_SIZE or not cursor or cursor == oldest:
            return replies
        oldest = cursor


def _message_ts(msg: dict[str, Any]) -> float:
    """Sort key: a message's ``ts`` field as a float.

    Args:
        msg: Message dict from ``poll_messages``/``poll_thread_messages``.

    Returns:
        The message timestamp as a float, ``0.0`` when unparseable.
    """
    return _ts_float(msg.get("ts", ""))


def default_channel_state() -> dict[str, Any]:
    """Return a fresh channel-state dict with the canonical schema.

    Returns:
        A state dict with empty ``threads``/``ledger``/``approved_users``/
        ``pending_pairing``/``pending_envelopes``/``inbox_claim``
        collections and zeroed ``failures``/``paused_until`` counters.
    """
    return {
        "threads": {},
        "ledger": [],
        "failures": 0,
        "paused_until": 0.0,
        "approved_users": [],
        "pending_pairing": {},
        "cursor": "0",
        "thread_rotation": 0,
        "pending_envelopes": [],
        "inbox_claim": [],
    }


def _pending_envelope(entry: dict[str, Any]) -> dict[str, Any]:
    """Return the stored form of one parked envelope of a destructive-read backend.

    ``ts``, ``user`` and ``text`` always; ``chat`` (the chat it was
    written in, when that is not the sender's direct chat: a group) as a
    string and ``own`` (written by the account's owner from another device)
    as ``True`` only when present, so an envelope is delivered to the right
    chat and its sender judged right on a later tick; ``thread_ts`` when
    the backend gave one, so a later tick finds the thread (and the chat
    session stored under it) that the first one did.

    Args:
        entry: A parked envelope whose ``text`` is a string.
    """
    stored: dict[str, Any] = {
        "ts": str(entry.get("ts", "")),
        "user": str(entry.get("user", "")),
        "text": entry["text"],
    }
    chat = entry.get("chat")
    if isinstance(chat, str) and chat:
        stored["chat"] = chat
    if entry.get("own") is True:
        stored["own"] = True
    thread_ts = entry.get("thread_ts")
    if isinstance(thread_ts, str):
        stored["thread_ts"] = thread_ts
    return stored


def _finite_float(value: Any, default: float = 0.0) -> float:
    """Coerce *value* to a finite float, rejecting bools, NaN, and inf.

    Args:
        value: Candidate value from an untrusted state file.
        default: Value to return when *value* is not a finite number.

    Returns:
        ``float(value)`` when it is a finite int/float, else *default*.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        result = float(value)
    except OverflowError:  # an integer past the float range
        return default
    return result if math.isfinite(result) else default


def _normalize_thread_entry(entry: Any) -> dict[str, Any] | None:
    """Validate one ``threads`` entry from an untrusted state file.

    Args:
        entry: Candidate thread-state value.

    Returns:
        A normalized ``{"chat_id", "last_reply_ts", "updated_at"}``
        dict, or ``None`` when *entry* is not a dict at all.
    """
    if not isinstance(entry, dict):
        return None
    chat_id = entry.get("chat_id", "")
    last_reply_ts = entry.get("last_reply_ts", "")
    return {
        "chat_id": chat_id if isinstance(chat_id, str) else "",
        "last_reply_ts": last_reply_ts if isinstance(last_reply_ts, str) else "",
        "updated_at": _finite_float(entry.get("updated_at", 0.0)),
    }


def _normalize_ledger_entry(entry: Any) -> dict[str, Any] | None:
    """Validate one ``ledger`` entry from an untrusted state file.

    Args:
        entry: Candidate ledger value.

    Returns:
        A normalized entry with string ``channel_id``/``thread_ts``/
        ``text``, a finite float ``created`` and the ``route`` the
        backend gave for the reply when it is a dict of strings, or
        ``None`` when *entry* is not a dict with all three string keys.
    """
    if not isinstance(entry, dict):
        return None
    keys = ("channel_id", "thread_ts", "text")
    if any(not isinstance(entry.get(key), str) for key in keys):
        return None
    normalized = {key: entry[key] for key in keys}
    normalized["created"] = _finite_float(entry.get("created", 0.0))
    route = entry.get("route")
    if isinstance(route, dict) and all(isinstance(x, str) for kv in route.items() for x in kv):
        normalized["route"] = route
    return normalized


def _normalize_state(data: dict[str, Any]) -> dict[str, Any]:
    """Validate a loaded state dict field by field against the schema.

    Every canonical field and nested entry is checked for the expected
    type and value range; anything invalid (wrong type, NaN/inf floats,
    a pause that ends at no date, negative counters, malformed nested
    entries) is replaced with the safe default so a schema-invalid but
    JSON-valid file can never crash or corrupt a tick.

    Args:
        data: Raw dict parsed from the state file.

    Returns:
        A fully normalized state dict with the canonical schema.
    """
    state = default_channel_state()
    threads = data.get("threads")
    if isinstance(threads, dict):
        for key, entry in threads.items():
            normalized = _normalize_thread_entry(entry)
            if normalized is not None:
                state["threads"][str(key)] = normalized
    ledger = data.get("ledger")
    if isinstance(ledger, list):
        state["ledger"] = [
            e for e in (_normalize_ledger_entry(item) for item in ledger) if e is not None
        ]
    failures = data.get("failures")
    if isinstance(failures, int) and not isinstance(failures, bool) and failures >= 0:
        state["failures"] = failures
    paused_until = _finite_float(data.get("paused_until", 0.0))
    # A tick names the end of a pause as a date: a time the platform has none for is no pause.
    with contextlib.suppress(OverflowError, OSError):
        _time.ctime(paused_until)
        state["paused_until"] = paused_until
    approved = data.get("approved_users")
    if isinstance(approved, list):
        state["approved_users"] = [u for u in approved if isinstance(u, str)]
    pending = data.get("pending_pairing")
    if isinstance(pending, dict):
        for user_id, info in pending.items():
            if isinstance(info, dict) and isinstance(info.get("code"), str):
                ts = _finite_float(info.get("ts", 0.0))
                state["pending_pairing"][str(user_id)] = {"code": info["code"], "ts": ts}
    cursor = data.get("cursor")
    if isinstance(cursor, str) and cursor:
        state["cursor"] = cursor
    envelopes = data.get("pending_envelopes")
    if isinstance(envelopes, list):
        state["pending_envelopes"] = [
            _pending_envelope(e)
            for e in envelopes
            if isinstance(e, dict) and isinstance(e.get("text"), str)
        ]
    claim = data.get("inbox_claim")
    if isinstance(claim, list):  # as the inbox holds them: they are looked for there
        state["inbox_claim"] = [m for m in claim if isinstance(m, dict)]
    sign_in = data.get("sign_in")
    if isinstance(sign_in, str):  # the sign-in the parked envelopes were received for
        state["sign_in"] = sign_in
    channel = data.get("channel")
    if isinstance(channel, str):  # the gateway's channel, as its ticks record it
        state["channel"] = channel
    rotation = data.get("thread_rotation")
    if isinstance(rotation, int) and not isinstance(rotation, bool) and rotation >= 0:
        state["thread_rotation"] = rotation
    return state


def load_channel_state(path: Path) -> dict[str, Any]:
    """Load persistent channel-runner state from *path*.

    Missing, unreadable, or malformed files yield a fresh default
    state; loaded dicts are validated and normalized field by field
    (see :func:`_normalize_state`) so every canonical key is always
    present with the expected type, even when the file is JSON-valid
    but schema-invalid.

    The state is read before the deletion of its account starts or
    after it ended, never while it is under way (:func:`state_changes`).

    Args:
        path: State file path.

    Returns:
        The channel state dict.
    """
    with state_changes():
        return _read_channel_state(path)


def _read_channel_state(path: Path) -> dict[str, Any]:
    """Return the state in *path* as :func:`load_channel_state` does, under the caller's lock."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except _UNREADABLE_JSON:
            logger.exception("Failed to read channel state %s", path)
            data = None
        if isinstance(data, dict):
            return _normalize_state(data)
    return default_channel_state()


def _load_gateway_state(
    path: Path, workspace: str, channel: str, lock: Any
) -> dict[str, Any] | None:
    """Load the state of a gateway's tick, which holds *lock*, with *channel* recorded in it.

    A state that does not record the channel yet is saved with it in
    the same hold of :func:`state_changes`.  So the state of every tick
    under way names its exact channel, by which
    :func:`forgetting_channel_state` tells the file to be its
    workspace's where the file's name cannot.  A tick that reaches
    here after its workspace was deleted gets nothing: its lock file
    went with the workspace, or the deletion could not tell the file
    to be the workspace's and gave the workspace a folder of its own
    (:func:`_own_state_dir`), so the file is no state of the workspace
    any more.

    Args:
        path: State file path.
        workspace: The gateway's workspace.
        channel: The channel of the gateway, as it was given to
            :func:`derive_state_path`.
        lock: The open lock file of *path* that the tick holds.

    Returns:
        The channel state dict, or ``None`` when the workspace was
        deleted since the tick locked *lock*.
    """
    with state_changes():
        lock_path = path.with_suffix(".lock")
        if not _is_file_at(lock, lock_path) or _own_state_dir(path.parent, workspace).is_dir():
            return None
        state = _read_channel_state(path)
        if state.get("channel") != channel:
            state["channel"] = channel
            write_private_file(path, json.dumps(state, indent=2))
    return state


def save_channel_state(path: Path, state: dict[str, Any], lock: Any = None) -> None:
    """Persist channel state atomically with restricted permissions.

    Writes to a uniquely named temporary sibling file (via
    :func:`tempfile.mkstemp`, which creates it ``0o600``), then renames
    it over *path* so readers never observe a partially written state
    and concurrent writers never clobber each other's temp file.

    A gateway's tick and the pairing admin save under the lock of the
    state file (:func:`channel_state_lock`) and pass the lock file they
    hold.  The state is then saved only while that is still the lock
    file of *path*.  One that is gone was deleted with its account
    (:func:`delete_named_account`, :func:`forgetting_channel_state`)
    while its holder was at work, and a save would bring the deleted
    account's state back, in its folder made anew, for an account
    added again under the same name.  No such deletion comes between
    the look at the lock file and the write (:func:`state_changes`).

    Args:
        path: State file path.
        state: The channel state dict to persist.
        lock: The open lock file of *path* that the caller holds;
            ``None`` for a caller that holds none (a state written
            before any gateway runs).
    """
    with state_changes():
        if lock is None or _is_file_at(lock, path.with_suffix(".lock")):
            write_private_file(path, json.dumps(state, indent=2))
        else:
            logger.warning("State not saved, its account was deleted meanwhile: %s", path)


@contextlib.contextmanager
def state_changes(deadline: float | None = None) -> Iterator[None]:
    """Hold the lock that orders what is done with gateway states and the deletions of accounts.

    A tick holds the lock of its state file for its whole run, the
    launched agent's included, so the deletion of its account cannot
    wait for that lock.  This one is held for a single read, a single
    save, the making of a lock file, the look whether a locked lock
    file is still in its place, or the whole deletion of an account,
    from the check that starts it to its last removal, the sign-in and
    the vault entry included (:func:`delete_named_account`, Slack's
    ``_remove_workspace``).  So a tick starts before a deletion or
    after it, never in the middle, where it would find a part of the
    account gone and another still there.  A save that finds its lock
    file in place is written before a deletion starts, and one that
    comes after the deletion finds the lock file gone.  A state read
    before a deletion is its holder's to save only while the holder's
    lock file, which was there before the read, is in place, and the
    deletion takes that file; a state read after it has nothing of the
    deleted account.  A lock file is made before a deletion starts,
    and goes with it, or once it has ended, never in a folder that is
    being removed.

    It is not reentrant: nothing that is called while it is held
    takes it (a ``clear_*_auth`` tool, :func:`forgetting_channel_state`).

    Args:
        deadline: The ``time.monotonic()`` at which the wait for the
            lock is given up; ``None`` waits without limit.

    Raises:
        TimeoutError: When the lock is still held at *deadline*.
    """
    lock_path = kiss_home() / "third_party_agents" / "channel_state.lock"
    timeout = None if deadline is None else deadline - _time.monotonic()
    with exclusive_file_lock(lock_path, timeout=timeout):
        yield


def _is_file_at(open_file: Any, path: Path) -> bool:
    """Return whether *open_file* is still the file at *path*, not one deleted or replaced."""
    try:
        return os.path.samefile(open_file.fileno(), path)
    except OSError:
        return False


class AccountDeletedError(FileNotFoundError):
    """The account that a gateway tick or an account's inbox works on was deleted meanwhile."""


_tick_lock: ContextVar[tuple[Any, Path] | None] = ContextVar("kiss_gateway_tick_lock", default=None)
"""The open lock file of the gateway tick that runs here and its path; ``None`` outside a tick."""


def tick_account_deleted() -> bool:
    """Return whether the account of the gateway tick that runs here was deleted since it started.

    The lock file the tick holds went with the account
    (:func:`delete_named_account`); what is at its path now, if
    anything, is of an account added again under the same name.  The
    name tells the two apart no more, so what a tick does by the name
    of its account (its inbox, a launch, a send) it does behind this
    check.  The caller holds :func:`state_changes`.

    Returns:
        ``False`` outside a tick, and in a tick that keeps no state.
    """
    held = _tick_lock.get()
    return held is not None and not _is_file_at(*held)


def check_tick_account() -> None:
    """End the gateway tick that runs here when its account was deleted since it started.

    The lock of :func:`state_changes` is held for the look alone
    (:func:`tick_account_deleted`), not for the step that follows it,
    and is not taken outside a tick, where there is nothing to look at.

    Raises:
        AccountDeletedError: When the account was deleted.
    """
    if _tick_lock.get() is None:
        return
    with state_changes():
        if tick_account_deleted():
            raise AccountDeletedError("The account of this gateway tick was deleted")


_STATE_CHANGES_PATIENCE_SECONDS = 10.0


@contextlib.contextmanager
def channel_state_lock(
    state_path: Path, blocking: bool, patience: float = _STATE_CHANGES_PATIENCE_SECONDS
) -> Iterator[Any | None]:
    """Acquire the per-channel file lock guarding a state file.

    The same lock serializes the runner's tick (non-blocking: an
    overlapping tick skips) and the pairing admin's read-modify-write
    (polled with a deadline via :func:`_channel_state_lock_with_deadline`),
    so an approval can never be overwritten by a stale in-memory save.

    Args:
        state_path: The state file whose sibling ``.lock`` file to lock.
        blocking: Whether to wait for the lock or give up immediately
            when it is held (the tick and the admin, which polls).
        patience: Without *blocking*, the most seconds to wait in all
            for the lock of :func:`state_changes`, which is held for a
            step of another gateway or the deletion of an account, not
            for a tick: an unrelated holder that is stuck costs that
            long, not the whole wait for it.

    Yields:
        The open lock file object while the lock is held, or ``None``
        when it is not: *blocking* is ``False`` and another process
        holds it or kept the lock of :func:`state_changes` for
        *patience* seconds, or the lock file was deleted with its
        account after it was opened here (a lock on a file that is no
        longer at its path keeps no one out).

    Raises:
        ValueError: When the lock file is a link and the bound account
            is not ``default`` (:func:`.channel_accounts.open_beside`).
    """
    lock_path = state_path.with_suffix(".lock")
    deadline = None if blocking else _time.monotonic() + patience
    with contextlib.ExitStack() as opened:
        fp, held = None, False
        try:
            with state_changes(deadline):  # no lock file is made while an account is being deleted
                fp = opened.enter_context(channel_accounts.open_beside(lock_path))
            if lock_exclusive(fp, blocking=blocking):
                # Nor looked for: a deletion moves it to another name and back.
                with state_changes(deadline):
                    held = _is_file_at(fp, lock_path)
        except TimeoutError:  # the lock of state_changes was not to be had by the deadline
            pass
        yield fp if held else None


_ADMIN_LOCK_TIMEOUT_SECONDS = 30.0
_ADMIN_LOCK_POLL_SECONDS = 0.25
_SEND_RETRY_DELAY_SECONDS = 1.0


@contextlib.contextmanager
def _channel_state_lock_with_deadline(state_path: Path, timeout: float) -> Iterator[Any]:
    """Hold the channel state lock, giving up after *timeout* seconds.

    The tick holds the state lock for its whole duration, including the
    launched agent's run, which has no upper bound.  A blocking acquire
    would therefore make ``--approve`` / ``--list-pending`` appear hung
    for hours; this polls the non-blocking lock against a monotonic
    deadline and exits with an actionable message instead.  No attempt
    for the lock starts once the deadline has passed: the sleep before
    the last one is cut to what is left of *timeout*.  An attempt that
    started in time keeps the lock it takes, however late a waiter that
    was kept from running takes it: the deadline bounds the wait, and
    the lock keeps the tick out whenever it was taken.

    Args:
        state_path: The state file whose sibling ``.lock`` file to lock.
        timeout: Seconds to keep retrying before giving up.

    Yields:
        The open lock file while the lock is held.

    Raises:
        SystemExit: Nonzero when the lock is still held at the deadline.
    """
    deadline = _time.monotonic() + timeout
    while (patience := deadline - _time.monotonic()) > 0:
        with channel_state_lock(state_path, blocking=False, patience=patience) as lock_fp:
            if lock_fp is not None:
                yield lock_fp
                return
        _time.sleep(max(0.0, min(_ADMIN_LOCK_POLL_SECONDS, deadline - _time.monotonic())))
    print(
        f"Error: the channel tick is still running (state lock held for "
        f"{timeout:.0f}s); retry once the current run finishes"
    )
    sys.exit(1)


def sanitize_state_component(name: str) -> str:
    """Sanitize a workspace/channel name for use in a state file name.

    Args:
        name: Raw component (workspace, channel, or agent name).

    Returns:
        *name* with every non-alphanumeric run replaced by ``_``, or
        ``"default"`` when the result would be empty.
    """
    return re.sub(r"[^A-Za-z0-9]+", "_", name) or "default"


def derive_state_path(
    agent_cls: type, agent_label: str, workspace: str, channel: str
) -> Path:
    """Derive the persistent state-file path for a channel poller.

    When the agent's defining module has a module-level ``_config``
    :class:`ChannelConfig` (the convention followed by the channel
    adapters), the state file lives next to that adapter's
    ``config.json``; otherwise it falls back to a per-agent directory
    under ``$KISS_HOME/third_party_agents/channel_state/``.  The state
    of a named account (:mod:`.channel_accounts`) is in the account's
    folder in both cases, so it goes when the account is deleted; only
    a module that keeps its accounts itself (Slack) has no such folder
    and keeps every workspace's state in the fallback directory, from
    which :func:`forgetting_channel_state` takes a deleted workspace's.

    The file name combines a readable (sanitized, truncated) prefix
    with a stable hash digest of the *raw* workspace and channel
    strings, so distinct ``(workspace, channel)`` pairs whose sanitized
    forms coincide (e.g. ``a-b``/``c/d`` vs ``a_b``/``c?d``) can never
    share a state file.

    Args:
        agent_cls: The channel agent class.
        agent_label: Human-readable agent name used for the fallback
            directory (e.g. ``"Slack"``).
        workspace: Workspace identifier.
        channel: Channel name being polled.

    Returns:
        The state file path.
    """
    module = sys.modules.get(agent_cls.__module__)
    cfg = getattr(module, "_config", None) if module is not None else None
    file_name = _state_file_name(workspace, channel)
    if isinstance(cfg, ChannelConfig):
        return cfg.account_path(file_name)
    if current_workspace() != channel_accounts.DEFAULT:
        # Imported here: the probe's module imports this one.
        from kiss.agents.third_party_agents import auth_status

        path = auth_status.account_path(module, file_name)
        if path is not None:
            return path
    state_dir = _shared_state_dir(agent_label or agent_cls.__name__)
    own = _own_state_dir(state_dir, workspace)
    return (own if own.is_dir() else state_dir) / file_name


def has_gateway_state(config: ChannelConfig, channel: str) -> bool:
    """Tell whether a gateway of the bound account has saved a state for *channel*.

    Such a chat is one a gateway asks the account's inbox for
    (:func:`._account_inbox.trim_inbox`).

    Args:
        config: The config of a channel that keeps its gateways' states
            in the account's folder (:func:`derive_state_path`).
        channel: The chat, as a gateway of it is given it.

    Returns:
        Whether the state file is there.
    """
    return config.account_path(_state_file_name(current_workspace(), channel)).exists()


GATEWAY_FILE_PREFIX = "channel_state_"
"""What the name of a gateway's state file starts with, and of the lock file beside it."""


def _state_file_name(workspace: str, channel: str) -> str:
    """Return the name of the state file of the gateway of *channel* of *workspace*."""
    return (
        f"{_state_file_prefix(workspace)}{sanitize_state_component(channel)[:24]}_"
        f"{_state_digest(workspace, channel)}.json"
    )


def _state_file_prefix(workspace: str) -> str:
    """Return what the name of every state file of *workspace* starts with."""
    return f"{GATEWAY_FILE_PREFIX}{sanitize_state_component(workspace)[:24]}_"


def _state_digest(workspace: str, channel: str) -> str:
    """Return the digest in the name of the state file of *channel* of *workspace*."""
    return hashlib.sha256(f"{workspace}\x00{channel}".encode()).hexdigest()[:10]


def _shared_state_dir(agent_label: str) -> Path:
    """Return the folder of the state files of a channel that has no folder per account."""
    slug = sanitize_state_component(agent_label)
    return kiss_home() / "third_party_agents" / "channel_state" / slug


def _own_state_dir(state_dir: Path, workspace: str) -> Path:
    """Return the folder in *state_dir* that holds the state of *workspace* alone, once it exists.

    Its name is the digest of the workspace's exact name, so it is no
    other workspace's (:func:`forgetting_channel_state` makes it).
    """
    return state_dir / f"workspace_{hashlib.sha256(workspace.encode()).hexdigest()[:16]}"


def _check_removable(locks: Iterable[Path]) -> None:
    """Raise what would stop the removal of one of the lock files *locks*, all left in place.

    Each file is moved to a name beside it and back.  What stops that
    stops its removal too: a folder that may not be changed, and on
    Windows a file that a program holds open, which can be neither
    moved nor removed (a tick of a gateway holds its lock file open
    for its whole run).  A deletion that starts with this check ends
    here, before anything is cleared, or meets no such file.

    Only lock files are moved.  They hold nothing, so a check that is
    cut short between the two moves (the program is killed) loses
    nothing: a tick makes its lock file anew.  The state files are in
    the same folders, and no program holds one open while a deletion
    runs (:func:`state_changes`).

    The caller holds :func:`state_changes`: no tick makes, opens or
    looks for its lock file while a file is at its other name.

    Raises:
        OSError: When a file cannot be moved.
    """
    for path in locks:
        aside = path.with_suffix(".aside")
        path.replace(aside)
        aside.replace(path)


@contextlib.contextmanager
def forgetting_channel_state(
    agent_label: str, workspace: str, others: Collection[str]
) -> Iterator[None]:
    """Delete the gateway state of a workspace once the block has removed its sign-in.

    For a channel that has no folder per account (Slack).  The state
    files of all workspaces of such a channel are in
    one folder (:func:`derive_state_path`), and a file's name starts
    with its workspace's name, sanitized and cut at 24 characters,
    which the name of another workspace's file may start with as well.
    Deleted are the files that are this workspace's for certain: those
    whose name starts like no file of *others*, and those whose digest
    is the one of this workspace and the file's channel.  That is the
    channel the state records (:func:`_load_gateway_state`, so every
    tick under way has recorded it), or for a state written before
    ticks recorded it the channel in the file's name, which is the
    exact channel only where sanitizing changed nothing.  Kept are
    those whose digest is the one of another workspace and the
    recorded channel.  When a file that may be this workspace's is
    left, the workspace
    gets a folder of its own for its state from now on: one added again
    under the same name never reads what the deleted one left (its
    pending replies, its approved senders, its cursor).  A workspace
    that was never deleted keeps its state file where it is.

    Before the block runs, the lock files that are to go are shown to
    be removable (:func:`_check_removable`): the deletion ends there,
    with the sign-in and every state in place, or goes through.  The
    block removes the sign-in, so a gateway that is started meanwhile
    finds none to work with.  Then the files go, the lock files before
    the state files.  A tick of the workspace that is under way holds
    one of the lock files open, finds it gone when it saves, and saves
    nothing (:func:`save_channel_state`).  When the block raises, no
    file is removed.

    The caller holds :func:`state_changes` around the whole.

    Args:
        agent_label: The channel's name as :func:`derive_state_path`
            is given it (``"Slack"``).
        workspace: The deleted workspace.
        others: The channel's other workspaces: their files are kept.

    Raises:
        OSError: When a lock file that is to go cannot be moved
            (nothing is removed), or a lock file, a state file or the
            workspace's own folder cannot be removed.
    """
    state_dir = _shared_state_dir(agent_label)
    own = _own_state_dir(state_dir, workspace)
    prefix = _state_file_prefix(workspace)
    kept = tuple(_state_file_prefix(other) for other in others)
    left = False
    doomed = list(own.glob("*"))
    for path in state_dir.glob(f"{prefix}*"):
        named, _, digest = path.stem.removeprefix(prefix).rpartition("_")
        channel = _read_channel_state(path.with_suffix(".json")).get("channel", named)
        if not path.name.startswith(kept) or digest == _state_digest(workspace, channel):
            doomed.append(path)
        elif all(digest != _state_digest(other, channel) for other in others):
            left = True
    _check_removable(path for path in doomed if path.suffix == ".lock")
    yield
    for path in doomed:
        if path.suffix == ".lock":
            path.unlink()
    for path in doomed:
        if path.suffix != ".lock":
            path.unlink()
    if left:
        own.mkdir(exist_ok=True)
    elif own.is_dir():
        own.rmdir()


def delete_named_account(folder: Path, clear: Callable[[], Any], service: str) -> Any:
    """Delete a named account as one step for its gateways: sign-in, folder and vault entry.

    :func:`state_changes` is held from before the sign-in is cleared
    until the vault entry is gone, so a tick of a gateway starts before
    the deletion or after it, and one that starts after it finds
    nothing of the account, no credential in the vault either.

    A tick that is under way holds the lock file of its state open.
    The lock files of the account's gateways are first shown to be
    removable (:func:`_check_removable`): where a file that is held
    open cannot be removed (Windows), the deletion ends there, before
    anything is cleared, and is asked for again when the tick has
    ended.  Then *clear* runs.  When it leaves the sign-in or fails,
    nothing was changed for the tick, which saves its state at its
    end.  Once the sign-in is cleared, the folder goes with all that
    is in it, the state of the gateways and their lock files included:
    the tick finds its lock file gone when it saves, and saves nothing
    (:func:`save_channel_state`), so the folder is not made anew with
    the deleted account's state.  Last goes the vault entry, which the
    tool leaves while Muse-auth is off: a sign-in that another program
    saved before the folder went is deleted whole.

    Args:
        folder: The account's folder (``.../accounts/<account>``), in
            which the state files of its gateways are
            (:func:`derive_state_path`).
        clear: The ``clear_*_auth`` tool of the account's agent.
        service: The vault service of the account.

    Returns:
        What *clear* answered: a :class:`NotDone` when it left the
        sign-in, and nothing more is removed then.

    Raises:
        OSError: When a lock file cannot be moved (nothing is cleared),
            or the folder or a file in it cannot be removed.
    """
    from kiss.agents.third_party_agents.muse_auth.client import (
        clear_credentials,
        vault_has_credentials,
    )

    with state_changes():
        _check_removable(list(folder.glob(f"{GATEWAY_FILE_PREFIX}*.lock")))
        answer = clear()
        if not isinstance(answer, NotDone):
            shutil.rmtree(folder)  # it is there: the tool took the lock of a file in it
            if vault_has_credentials(service):
                clear_credentials(service)
        return answer


def channel_override_config(agent_cls: type) -> dict[str, str] | None:
    """Return the persisted config metadata of an agent class's module.

    Reads the module-level :class:`ChannelConfig` without enforcing its
    required keys: a Muse-scrubbed ``config.json`` keeps its channel
    model/budget overrides even after the secret key is gone.

    Args:
        agent_cls: The channel agent class whose module holds ``_config``.

    Returns:
        The stored string dictionary, or ``None`` when the module has no
        :class:`ChannelConfig` or the file is missing/invalid.
    """
    module = sys.modules.get(agent_cls.__module__)
    module_config = getattr(module, "_config", None) if module is not None else None
    return module_config.load_metadata() if isinstance(module_config, ChannelConfig) else None


def resolve_channel_overrides(
    cfg: dict[str, str] | None,
    model_name: str | None,
    max_budget: float | None,
    default_model: str,
    default_budget: float,
) -> tuple[str, float]:
    """Apply per-channel model/budget overrides from an adapter config.

    ``None`` (or an empty model string) means the flag was genuinely
    omitted on the command line: only then does a ``channel_model_name``
    / ``channel_max_budget`` config value apply, falling back to the
    given defaults.  An explicitly passed value always wins — even when
    it happens to equal the default (bad config budgets that do not
    parse as a positive finite float are ignored).

    Args:
        cfg: The adapter's loaded config dict, or ``None``.
        model_name: Model name from the CLI, or ``None`` when ``-m``
            was omitted.
        max_budget: Budget from the CLI, or ``None`` when ``-b`` was
            omitted.
        default_model: Model to use when neither ``-m`` nor a config
            override supplies one.
        default_budget: Budget to use when neither ``-b`` nor a config
            override supplies one.

    Returns:
        The effective ``(model_name, max_budget)`` pair.
    """
    if not model_name:
        override_model = str((cfg or {}).get("channel_model_name", "") or "")
        model_name = override_model or default_model
    if max_budget is None:
        max_budget = default_budget
        raw = (cfg or {}).get("channel_max_budget", "")
        if raw:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                value = 0.0
            if math.isfinite(value) and value > 0:
                max_budget = value
    return model_name, max_budget


LAUNCH_KWARG_NAMES = frozenset(
    {
        "model_name",
        "work_dir",
        "max_budget",
        "model_config",
        "web_tools",
        "is_parallel",
        "cron_job",
        "user_initiated",
    }
)
"""The keyword parameters of ``run_agent_via_kiss_web``."""


def filter_launch_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only the kwargs understood by ``run_agent_via_kiss_web``.

    Channel agent ``run()`` shims historically accepted the wider
    ``SorcarAgent.run`` keyword surface (``system_prompt``,
    ``_skip_persistence``, ...).  Tasks now always execute on the
    kiss-web daemon through :func:`kiss.server.sorcar.run`, whose API
    supports only the launcher parameters; everything else is dropped.

    Args:
        kwargs: Arbitrary ``run()`` keyword arguments.

    Returns:
        The subset of *kwargs* accepted by
        :func:`~kiss.agents.third_party_agents._kiss_web_launcher.run_agent_via_kiss_web`.
    """
    return {k: v for k, v in kwargs.items() if k in LAUNCH_KWARG_NAMES}


def agent_sea_path(agent_cls: type) -> str:
    """Return the SEA file path for a channel agent class.

    The ``kiss.server.sorcar.run`` API configures the run from the SEA
    named by ``sea_path``: a file defining a subclass of
    :class:`~kiss.agents.seas.base.base_sea.BaseSea` whose ``tools``
    method returns the tool callables.  For channel agents that file is
    the agent's OWN defining module: each agent module defines a SEA
    class whose ``tools`` builds a fresh agent from the credentials
    persisted under the KISS home and adds its authentication and
    backend tools.

    Args:
        agent_cls: The channel agent class (e.g. ``SlackAgent``).

    Returns:
        The absolute path of the module defining *agent_cls*, or ``""``
        when that module defines no :class:`BaseSea` subclass (e.g.
        ``BaseChannelAgent`` itself or test-local classes).
    """
    module = sys.modules.get(agent_cls.__module__)
    if module is None or not any(
        isinstance(value, type) and issubclass(value, BaseSea) and value is not BaseSea
        and value.__module__ == module.__name__
        for value in vars(module).values()
    ):
        return ""
    return str(getattr(module, "__file__", "") or "")


def _guarded_tool(tool: Callable[..., Any]) -> Callable[..., Any]:
    """Return *tool* as a guest's run holds it: it connects to public addresses only.

    A connector tool runs inside the daemon, so a server address a guest
    typed (a homeserver, a webhook, a base URL) would be reached from
    the machine itself.  :func:`kiss.core.guard_proxy.guarded` refuses a
    local, private or own address at the moment a socket connects, on
    the thread that calls the tool; a thread the connector starts must
    enter the guard itself.

    Args:
        tool: A connector tool (a function or bound method).

    Returns:
        A function with *tool*'s name, docstring and signature.
    """

    @functools.wraps(tool)
    def guarded_tool(*args: Any, **kwargs: Any) -> Any:
        with guard_proxy.guarded():
            return tool(*args, **kwargs)

    return guarded_tool


def _account_tool(workspace: str, tool: Callable[..., Any]) -> Callable[..., Any]:
    """Return *tool* as the agent of the account *workspace* holds it: it works on that account.

    A connector reads its config file and its vault entry through the
    account the calling code is bound to
    (:func:`~kiss.agents.sorcar.channel_workspace.current_workspace`).
    The tool binds the account of its agent on every call, so it works
    on that account on whatever thread and at whatever time the run
    calls it.

    Args:
        workspace: The account of the agent the tool belongs to.
        tool: A connector tool (a function or bound method).

    Returns:
        A function with *tool*'s name, docstring and signature, and
        with the ``__self__`` of a bound method: it is still that
        backend's tool to whoever asks.
    """

    @functools.wraps(tool)
    def account_tool(*args: Any, **kwargs: Any) -> Any:
        with use_workspace(workspace):
            return tool(*args, **kwargs)

    if hasattr(tool, "__self__"):
        account_tool.__self__ = tool.__self__  # type: ignore[attr-defined]
    return account_tool


class NotDone(str):
    """A tool's answer that says the tool did not do its work.

    It reads like any other answer.  A caller that ran the tool for
    what it does tells from the type that it is not done: a
    ``clear_*_auth`` tool that leaves the sign-in where it is (it
    refuses, or it cannot delete what it should) answers with one, and
    :func:`~kiss.agents.third_party_agents.auth_status.forget_account`
    then keeps the account.
    """


def tools_for_current_user(tools: list, refusal: str) -> list:
    """Return *tools* for the owner, and stand-ins that only answer *refusal* for a guest.

    For a connector that is the owner's alone (it works on the account
    or the files of the machine's own user): a guest's run is offered
    the same tools, and each one says why it does nothing.

    Args:
        tools: A connector's tools (authentication or backend tools).
        refusal: The sentence a guest reads instead of a tool's answer.
    """
    if user_context.current() is None:
        return tools
    return [_refusing(tool, refusal) for tool in tools]


def _refusing(tool: Callable[..., Any], refusal: str) -> Callable[..., NotDone]:
    """Return a stand-in with *tool*'s name, docstring and signature that only answers *refusal*.

    Args:
        tool: A connector tool; it is never called.
        refusal: The answer, whatever the stand-in is given: a
            :class:`NotDone`, as the tool's work is not done.
    """

    @functools.wraps(tool)
    def refused(*args: Any, **kwargs: Any) -> NotDone:
        return NotDone(refusal)

    return refused


class BaseChannelAgent:
    """Base class for channel agents.

    A channel agent is **not** an executable agent itself: every task
    is submitted to the kiss-web daemon through the public API
    :func:`kiss.server.sorcar.run` (via
    :func:`~kiss.agents.third_party_agents._kiss_web_launcher.run_agent_via_kiss_web`),
    and the daemon builds and executes its own chat agent with the
    standard tools (bash, file editing, browser automation).  The
    channel agent instance is the *carrier* of channel identity: the
    :attr:`sea_path` naming the module whose SEA ``tools()`` the
    daemon runs to build the channel tools, the :attr:`workspace`
    (the account) those tools authenticate under, the :attr:`channel_system_prompt`
    guidance, and the run totals the launcher writes back
    (:attr:`budget_used`, :attr:`total_tokens_used`).

    Subclasses must set ``self._backend`` (a ``ToolMethodBackend``
    instance), override :meth:`_is_authenticated` and
    :meth:`_get_auth_tools`, and define a SEA class in their own
    module::

        class SlackAgent(BaseChannelAgent): ...

        class SlackSea(ChannelSea):
            def tools(self, tools):
                return tools + SlackAgent()._get_tools()

    A connector that works on the one identity of the machine's user
    (iMessage on the Mac user's Messages) sets :attr:`one_account`: no
    agent of it is built for another account than ``default``.
    """

    _backend: Any

    channel_system_prompt: str = ""

    one_account: str = ""
    """Why the connector has one account on this machine, as a sentence for the user.

    The Connectors window shows it as it is; the connector's CLI adds
    what to run instead (:func:`channel_main`).  ``""`` for a connector
    that can hold several accounts.
    """

    def __init__(self, name: str = "", workspace: str = "") -> None:
        self.name = name
        # The account the agent works on: the one it is built for, else
        # the one the building code is bound to (a run's ``workspace``
        # option, a CLI's ``--workspace``), ``"default"`` outside a binding.
        self.workspace = workspace or current_workspace()
        if self.one_account and self.workspace != channel_accounts.DEFAULT:
            raise ValueError(self.one_account)
        self.budget_used: float = 0.0
        self.total_tokens_used: int = 0

    @property
    def sea_path(self) -> str:
        """Path of the module whose SEA ``tools()`` supplies this agent's tools.

        Passed to the daemon as the run's ``sea_path``.
        ``""`` when the agent's defining module has no SEA class (plain
        carriers such as ``KissWebChatAgent`` add no channel tools).
        """
        return agent_sea_path(type(self))

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated and ready for use.

        Subclasses must override this.
        """
        return False

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions.

        Subclasses must override this.
        """
        return []

    def _get_tools(self) -> list:
        """Assemble the channel tool list: auth tools + backend tools.

        The standard agent tools (bash, file editing, browser) are
        supplied by the daemon-built agent, not by this instance.  A
        channel that is not signed in holds ``use_my_chrome`` instead of
        its backend tools: a sign-in ends on a page of the service, and
        the agent completes that page itself in the user's own Chrome
        (see :mod:`kiss.core.browser_handoff`) instead of asking the
        user to.  A signed-in channel never holds it: its agent may be
        answering a message a third party sent (the gateway), and what
        such a message says must not reach the user's browser.

        A guest's channel (:mod:`kiss.core.user_context`) never holds
        ``use_my_chrome``, which drives the owner's browser: it holds
        ``sign_in_callback`` instead, the way a sign-in that ends on a
        ``localhost`` address is completed from another machine, and
        every one of its tools connects to public addresses only
        (:func:`_guarded_tool`), as does the sign-in check made here.

        The tools are built for the agent's account (:attr:`workspace`)
        and each of them works on it whenever it is called
        (:func:`_account_tool`).

        Returns:
            Combined list of channel tool callables.
        """
        with use_workspace(self.workspace):
            with guard_proxy.guarded_for_guest():
                tools: list = list(self._get_auth_tools())
                signed_in = self._is_authenticated()
            if signed_in:
                tools.extend(self._backend.get_tool_methods())
        tools = [_account_tool(self.workspace, tool) for tool in tools]
        if user_context.current() is not None:
            return [_guarded_tool(tool) for tool in (*tools, sign_in_callback)]
        if not signed_in:
            tools.append(use_my_chrome)
        return tools

    def run(self, prompt_template: str = "", **kwargs: Any) -> str:
        """Run a task through :func:`kiss.server.sorcar.run`.

        Submits the task to the kiss-web daemon via
        :func:`~kiss.agents.third_party_agents._kiss_web_launcher.run_agent_via_kiss_web`,
        which supplies this agent's channel tools through the API's
        ``sea_path`` contract (:attr:`sea_path` — the agent
        module whose SEA ``tools()`` the daemon runs), appends
        :attr:`channel_system_prompt` to the prompt, and records the
        cost and token totals.  Keyword arguments outside the launcher's
        parameter surface are dropped (see :func:`filter_launch_kwargs`).

        Args:
            prompt_template: The task prompt.
            **kwargs: Launcher keyword arguments (``model_name``,
                ``work_dir``, ``max_budget``, ``model_config``,
                ``web_tools``, ``is_parallel``, ``cron_job``, ``user_initiated``).

        Returns:
            YAML string with 'success' and 'summary' keys.
        """
        from kiss.agents.third_party_agents._kiss_web_launcher import (
            run_agent_via_kiss_web,
        )

        return run_agent_via_kiss_web(
            self, prompt_template, **filter_launch_kwargs(kwargs)
        )


class ChannelRunner:
    """One-shot channel message runner.

    Connects to a backend, retrieves recent messages, filters to
    allowed users, skips messages the bot has already replied to, and
    runs a kiss-web daemon task for each pending message.

    When *state_path* is set, Hermes-gateway behaviours are enabled on
    top: a non-blocking per-channel tick lock (overlapping cron ticks
    exit immediately), a circuit breaker that pauses the channel after
    repeated transport failures, an at-least-once delivery ledger with
    redelivery of replies lost mid-send, per-thread daemon-chat
    continuity, thread-continuation processing of user follow-ups, and
    optional DM pairing of unknown senders.  With ``state_path=None``
    behaviour is exactly the stateless legacy behaviour.
    """

    def __init__(
        self,
        backend: Any,
        channel_name: str,
        agent_name: str,
        sea_path: str = "",
        model_name: str = "",
        max_budget: float = 5.0,
        work_dir: str = "",
        allow_users: list[str] | None = None,
        workspace: str = "default",
        state_path: Path | None = None,
        dm_pairing: bool = False,
        cli_name: str = "",
    ) -> None:
        self._backend = backend
        self._channel_name = channel_name
        self._agent_name = agent_name
        self._sea_path = sea_path
        self._model_name = model_name
        self._max_budget = max_budget
        self._work_dir = work_dir or str(kiss_home() / "channel_work")
        self._allow_users = set(allow_users) if allow_users else None
        self._workspace = workspace or "default"
        self._poll_thread_fn = getattr(backend, "poll_thread_messages", None)
        self._state_path = state_path
        self._dm_pairing = dm_pairing
        self._cli_name = cli_name
        self._state: dict[str, Any] | None = None
        self._lock: Any = None  # the open lock file of the state, while a tick holds it

    def run_once(self) -> int:
        """Check for pending messages, process them, and exit.

        Connects to the backend, joins the configured channel, retrieves
        recent messages, filters to allowed users, skips messages the bot
        has already replied to, and runs a kiss-web daemon task for
        each pending message.  Each message is processed synchronously.

        With a ``state_path`` the tick additionally takes the channel
        tick lock (returning ``0`` immediately when another tick holds
        it), short-circuits while the circuit breaker has the channel
        paused, redelivers pending ledger replies, processes thread
        continuations, and resets the failure counter on success.

        Returns:
            Number of messages processed (including thread
            continuations).  ``0`` when the tick lock is held elsewhere,
            the account was deleted since the tick locked it, or the
            channel is paused.

        Raises:
            RuntimeError: If connection or channel lookup fails.
        """
        if self._state_path is None:
            return self._run_tick()
        with channel_state_lock(self._state_path, blocking=False) as lock_fp:
            if lock_fp is None:
                logger.info(
                    "Another tick holds the lock for %s; skipping", self._state_path
                )
                return 0
            self._lock = lock_fp
            bound = _tick_lock.set((lock_fp, self._state_path.with_suffix(".lock")))
            try:
                state = _load_gateway_state(
                    self._state_path, self._workspace, self._channel_name, lock_fp
                )
                if state is None:
                    logger.info("The account of %s was deleted; skipping", self._state_path)
                    return 0
                self._state = state
                paused_until = float(self._state.get("paused_until", 0.0) or 0.0)
                if paused_until > _time.time():
                    logger.warning(
                        "Channel paused until %s by the circuit breaker; skipping tick",
                        _time.ctime(paused_until),
                    )
                    return 0
                try:
                    processed = self._run_tick()
                except Exception:
                    self._record_transport_failure()
                    raise
                self._state["failures"] = 0
                self._save_state()
                return processed
            finally:
                _tick_lock.reset(bound)
                self._state = self._lock = None

    def _run_tick(self) -> int:
        """Connect, redeliver pending replies, and process new messages.

        With persistent state the poll starts from the persisted
        ``cursor`` (so platforms with cursor contracts such as
        Telegram's ``getUpdates`` offset never re-serve handled
        messages across cron ticks), stale thread entries are pruned,
        and the backend's returned cursor is stored back into the state
        only after every message *and every thread continuation* of the
        tick has been handled — a tick that fails mid-way, or whose
        continuation pass reported a thread-poll or launch failure,
        keeps the old cursor so nothing is lost and the failed
        follow-up is retried on the next tick.

        Returns:
            Number of messages processed (top-level messages plus
            thread continuations).

        Raises:
            RuntimeError: If connection or channel lookup fails.
        """
        if not self._backend.connect():
            raise RuntimeError(f"Failed to connect: {self._backend.connection_info}")
        logger.info("Connected: %s", self._backend.connection_info)
        try:
            # The backend read its configuration again as it connected: it may
            # be that of an account added since under the deleted one's name.
            self._check_account()
            channel_id = ""
            if self._channel_name:
                channel_id = self._backend.find_channel(self._channel_name) or ""
                if not channel_id:
                    raise RuntimeError(f"Channel not found: {self._channel_name!r}")
                self._backend.join_channel(channel_id)
                logger.info("Joined channel: %s (%s)", self._channel_name, channel_id)

            self._redeliver_pending()
            self._prune_stale_threads()
            oldest = "0"
            if self._state is not None:
                oldest = str(self._state.get("cursor", "0") or "0")
            bind_state = getattr(self._backend, "bind_channel_state", None)
            if bind_state is not None and self._state is not None:
                # Destructive-read backends (Signal) park consumed
                # envelopes they cannot return this tick (foreign
                # senders, overflow past the limit) in the shared state
                # dict under "pending_envelopes" instead of losing them.
                bind_state(self._state)
            self._check_account()
            messages, new_cursor = self._backend.poll_messages(channel_id, oldest, limit=50)
            if bind_state is not None and self._state is not None:
                # Persist queue changes immediately: the rest of the
                # tick launches agent tasks that can run for minutes,
                # and a crash would lose envelopes that the destructive
                # poll already consumed server-side.  Those it returned
                # stay parked too, first in the queue, each until it is
                # settled: a tick that is stopped or dies has the rest
                # of its batch returned by the next poll.
                parked = self._state.get("pending_envelopes", [])
                self._state["pending_envelopes"] = [*messages, *parked]
                self._save_state()
                # The batch is in the state file now: a backend that had
                # it in a file of its own until then (the account's
                # inbox) takes it out there, and the state forgets where.
                poll_saved = getattr(self._backend, "poll_saved", None)
                if poll_saved is not None and poll_saved():
                    self._save_state()

            processed = 0
            allow = self._effective_allow()
            for msg in messages:
                processed += self._process_message(channel_id, msg, allow)
                if self._retire(msg):  # settled without a reply: skipped, or answered by the agent
                    self._save_state()

            continued, continuations_ok = self._process_thread_continuations(channel_id)
            processed += continued
            if (
                continuations_ok
                and self._state is not None
                and isinstance(new_cursor, str)
                and new_cursor
            ):
                self._state["cursor"] = new_cursor
            return processed
        except AccountDeletedError:
            logger.warning("Tick ended, its account was deleted: %s", self._state_path)
            return 0
        finally:
            self._disconnect_backend()

    def _check_account(self) -> None:
        """End the tick when its account was deleted since the tick took its lock.

        Called before each step that works by the name of the account
        or with what the tick has read of it: a poll, a launch, a send
        (:func:`tick_account_deleted`).  The lock of
        :func:`state_changes` is held for the look alone, not for the
        step: an account that goes right after the look is found gone
        at the next one.

        Raises:
            AccountDeletedError: When the account was deleted.
        """
        if self._lock is not None:
            check_tick_account()

    def _retire(self, msg: dict[str, Any]) -> bool:
        """Take the settled message *msg* out of the batch that a destructive poll parked.

        The message being settled is the first of the batch.  One that
        left it with the save that recorded its reply
        (:meth:`_send_reply`) is not taken out again: no later message
        goes in its place.

        Returns:
            Whether the message was parked: the state is then to be saved.
        """
        parked = self._state.get("pending_envelopes") if self._state is not None else None
        if not parked or parked[0] is not msg:
            return False
        del parked[0]
        return True

    def _process_message(
        self, channel_id: str, msg: dict[str, Any], allow: set[str] | None
    ) -> bool:
        """Settle one polled message; return whether an agent task ran for it.

        Args:
            channel_id: Channel the message came from.
            msg: Message dict from ``poll_messages``.
            allow: The effective allow set, ``None`` when everyone may write.
        """
        if self._backend.is_from_bot(msg):
            return False
        user_id = msg.get("user", "")
        if allow is not None and user_id not in allow:
            self._maybe_send_pairing(channel_id, msg, user_id)
            return False
        if self._has_bot_reply(channel_id, msg):
            return False
        self._handle_message(channel_id, msg)
        self._ack_message(channel_id, msg)
        return True

    def _save_state(self) -> None:
        """Persist the loaded state to the state file, if any.

        Every runner save happens while :meth:`run_once` holds the
        channel's tick lock (the state is only loaded inside the locked
        section), and the pairing admin takes the same lock in blocking
        mode, so a save can never overwrite a concurrent admin
        approval.  The save is given that lock: once the account of
        the gateway was deleted, nothing is saved
        (:func:`save_channel_state`).
        """
        if self._state_path is not None and self._state is not None:
            save_channel_state(self._state_path, self._state, self._lock)

    def _record_transport_failure(self) -> None:
        """Count a transport failure; pause the channel after too many.

        After ``_BREAKER_FAILURE_LIMIT`` consecutive failures the
        channel is paused for ``_BREAKER_PAUSE_SECONDS`` (any
        successful tick resets the counter).
        """
        if self._state is None:
            return
        failures = int(self._state.get("failures", 0) or 0) + 1
        self._state["failures"] = failures
        if failures >= _BREAKER_FAILURE_LIMIT:
            self._state["paused_until"] = _time.time() + _BREAKER_PAUSE_SECONDS
            logger.error(
                "Channel paused for %.0fs after %d consecutive transport "
                "failures; to resume, delete the 'paused_until' key in %s "
                "or wait for the pause to expire",
                _BREAKER_PAUSE_SECONDS,
                failures,
                self._state_path,
            )
        self._save_state()

    def _effective_allow(self) -> set[str] | None:
        """Return the effective allow set: the allow list, plus the approved users of pairing.

        With DM pairing enabled the allow set is always closed: the
        union of the configured allow list (possibly empty) and the
        state's ``approved_users``, so with no static ``--allow-users``
        only approved senders pass and everyone else gets the pairing
        flow.  Without pairing the allow list is exact: an approval is
        pairing's, and one a sender got while an earlier gateway of the
        chat had pairing on lets nobody into a gateway set up for the
        listed senders only (it stays in the state for a gateway with
        pairing).  Without either, ``None`` (everyone allowed) is
        returned, matching the legacy behaviour.

        Returns:
            The effective allow set, or ``None`` when everyone is
            allowed.
        """
        if not self._dm_pairing:
            return None if self._allow_users is None else set(self._allow_users)
        approved: set[str] = set()
        if self._state is not None:
            approved = {str(u) for u in self._state.get("approved_users", [])}
        return (self._allow_users or set()) | approved

    def _pairing_reply_text(self, code: str) -> str:
        """Build the pairing reply naming the approval CLI command.

        The suggested command is complete and shell-usable: it includes
        ``--channel`` (when the runner monitors a named channel) and
        ``--workspace`` (when not ``default``), e.g.
        ``kiss-telegram --channel mychan --approve ab12cd34``.

        Args:
            code: The one-time pairing code.

        Returns:
            The reply text sent to the unapproved sender.
        """
        parts = [self._cli_name or "the channel CLI"]
        if self._channel_name:
            parts.append(f"--channel {self._channel_name}")
        if self._workspace != "default":
            parts.append(f"--workspace {self._workspace}")
        parts.append(f"--approve {code}")
        return (
            "You're not authorized to use this bot yet. "
            f"Ask the admin to approve you with: {' '.join(parts)}"
        )

    def _maybe_send_pairing(
        self, channel_id: str, msg: dict[str, Any], user_id: str
    ) -> None:
        """Send a one-time pairing code to an unapproved sender.

        A sender with a pending code is skipped silently so repeated
        messages do not spam the thread.  No-op unless DM pairing is
        enabled and persistent state is loaded.

        Args:
            channel_id: Channel the message arrived in.
            msg: The unapproved sender's message dict.
            user_id: The sender's user identifier.
        """
        if not self._dm_pairing or self._state is None or not user_id:
            return
        pending = self._state.setdefault("pending_pairing", {})
        if user_id in pending:
            return
        code = secrets.token_hex(4)
        pending[user_id] = {"code": code, "ts": _time.time()}
        self._save_state()
        thread_ts = msg.get("thread_ts", msg.get("ts", ""))
        self._send_reply(channel_id, self._pairing_reply_text(code), thread_ts, msg)

    def _has_bot_reply(self, channel_id: str, msg: dict[str, Any]) -> bool:
        """Check if the bot has already replied to a message's thread.

        Uses ``poll_thread_messages`` if the backend supports it.
        Returns ``False`` when thread polling is unavailable or the
        message has no replies.

        Args:
            channel_id: Channel ID containing the message.
            msg: Message dict from poll_messages.

        Returns:
            True if the bot has already replied in the thread.
        """
        if msg.get("reply_count", 0) == 0:
            return False
        return self._bot_replied_in_thread(channel_id, msg)

    def _bot_replied_in_thread(self, channel_id: str, msg: dict[str, Any]) -> bool:
        """Poll a message's thread and check whether the bot has posted there.

        Unlike :meth:`_has_bot_reply` there is no ``reply_count``
        shortcut: the *msg* dict is a snapshot from before the agent
        task ran, so its counters cannot reflect a reply the agent just
        posted with its channel tools.

        Args:
            channel_id: Channel ID containing the message.
            msg: Message dict from poll_messages.

        Returns:
            True if the bot has posted in the message's thread.  False
            when thread polling is unavailable or fails.
        """
        if self._poll_thread_fn is None:
            return False
        msg_ts = msg.get("ts", "")
        if not msg_ts:
            return False
        try:
            replies = _thread_replies(self._poll_thread_fn, channel_id, msg_ts, "0")
            return any(self._backend.is_from_bot(r) for r in replies)
        except Exception:
            logger.debug("Error checking thread replies for %s", msg_ts, exc_info=True)
            return False

    def _bot_posted_after(
        self, channel_id: str, thread_ts: str, snapshot_ts: float, oldest: str = "0"
    ) -> bool:
        """Check whether the bot posted in a thread after a snapshot time.

        Used by continuation runs to honor the prompt's promise that a
        reply the agent posts itself suppresses the automatic summary:
        the thread is re-polled after the task and any bot message
        newer than the pre-launch snapshot means the agent already
        answered.

        Args:
            channel_id: Channel ID containing the thread.
            thread_ts: The thread parent timestamp.
            snapshot_ts: Newest bot-message timestamp observed before
                the task was launched.
            oldest: Where to read the thread from: a timestamp no post
                made after the launch can be older than.

        Returns:
            True if a bot message newer than *snapshot_ts* exists.
            False when thread polling is unavailable or fails.
        """
        if self._poll_thread_fn is None:
            return False
        try:
            replies = _thread_replies(self._poll_thread_fn, channel_id, thread_ts, oldest)
        except Exception:
            logger.debug("Error re-polling thread %s", thread_ts, exc_info=True)
            return False
        return any(
            self._backend.is_from_bot(r) and _message_ts(r) > snapshot_ts
            for r in replies
        )

    def _prompt_context(self, channel_id: str, thread_ts: str) -> str:
        """Build the channel-context suffix appended to task prompts.

        Args:
            channel_id: Channel the message arrived in.
            thread_ts: Thread timestamp the reply will be posted to.

        Returns:
            The context suffix, or ``""`` when the runner has no agent
            script (no channel tools reach the daemon-built agent).
        """
        if not self._sea_path:
            return ""
        context = (
            f"\n\n[Channel context: you are answering a message in "
            f"channel {channel_id!r}, thread {thread_ts!r}."
        )
        if self._poll_thread_fn is not None:
            # Only thread-polling backends can detect the agent's
            # own reply and suppress the automatic summary.
            context += (
                " If you post a reply there yourself with the "
                "channel messaging tools, no automatic summary "
                "reply is sent.]"
            )
        else:
            context += (
                " A summary of this task is posted to the thread "
                "automatically when you finish, so do not post "
                "one yourself.]"
            )
        context += (
            " [If no reply is warranted, finish with a summary of "
            "exactly [SILENT] and no reply is sent.]"
        )
        return context

    def _stored_chat_id(self, thread_ts: str) -> str:
        """Return the daemon chat id recorded for a thread, or ``""``.

        Args:
            thread_ts: Thread timestamp.

        Returns:
            The stored chat id, or ``""`` when unknown.
        """
        if self._state is None:
            return ""
        entry = self._state.get("threads", {}).get(thread_ts)
        if not isinstance(entry, dict):
            return ""
        return str(entry.get("chat_id", "") or "")

    def _store_thread_state(
        self, thread_ts: str, chat_id: str, last_reply_ts: str
    ) -> None:
        """Record a thread's daemon chat id and last handled timestamp.

        Args:
            thread_ts: Thread timestamp keying the state entry.
            chat_id: Daemon chat id to resume for follow-ups.
            last_reply_ts: Timestamp of the newest user message handled.
        """
        if self._state is None or not thread_ts:
            return
        self._state.setdefault("threads", {})[thread_ts] = {
            "chat_id": chat_id,
            "last_reply_ts": last_reply_ts,
            "updated_at": _time.time(),
        }
        self._save_state()

    def _notify_typing(self, channel_id: str, thread_ts: str) -> None:
        """Best-effort typing indicator before launching an agent task.

        Args:
            channel_id: Channel to indicate typing in.
            thread_ts: Thread the indicator applies to.
        """
        try:
            self._backend.send_typing(channel_id, thread_ts)
        except Exception:
            logger.debug("send_typing failed", exc_info=True)

    def _launch_task(
        self, channel_id: str, thread_ts: str, prompt: str, last_reply_ts: str
    ) -> str:
        """Run one daemon task with per-thread chat continuity.

        Uses a :class:`~kiss.agents.third_party_agents._kiss_web_launcher.KissWebChatAgent`
        carrier: when the state has a chat id recorded for the thread
        it is resumed (so a threaded conversation continues the same
        daemon chat), and after the run the resulting chat id and
        *last_reply_ts* are stored back into the state.  A best-effort
        typing indicator is sent right before the launch.  The task is
        a reply to a person's message, not itself a scheduled job,
        though the tick that starts it usually is one. The gateway
        starts it automatically, so its history row still belongs
        behind the Chats list's Cron filter.

        Args:
            channel_id: Channel the message arrived in.
            thread_ts: Thread timestamp keying the chat session.
            prompt: The full task prompt.
            last_reply_ts: Timestamp of the newest user message handled.

        Returns:
            YAML result string from the daemon run.
        """
        from kiss.agents.third_party_agents._kiss_web_launcher import (
            KissWebChatAgent,
            run_agent_via_kiss_web,
        )

        self._check_account()  # no typing notice by the name of an account that is gone
        agent = KissWebChatAgent(self._agent_name, sea_path=self._sea_path)
        agent.workspace = self._workspace
        chat_id = self._stored_chat_id(thread_ts)
        if chat_id:
            agent.resume_chat_by_id(chat_id)
        self._notify_typing(channel_id, thread_ts)
        Path(self._work_dir).mkdir(parents=True, exist_ok=True)
        result = run_agent_via_kiss_web(
            agent,
            prompt,
            model_name=self._model_name,
            max_budget=self._max_budget,
            work_dir=self._work_dir,
            cron_job=False,
        )
        self._store_thread_state(thread_ts, agent.chat_id, last_reply_ts)
        return result

    def _ack_message(self, channel_id: str, msg: dict[str, Any]) -> None:
        """Tell the backend a message has been fully handled.

        Backends whose poll is not cursor-based (e.g. email's UNSEEN
        search, which re-serves every still-unread message on each
        tick) implement an optional ``ack_message(channel_id, msg)``
        hook to mark the message consumed so it is not redelivered.
        Backends without the hook rely on their poll cursor and need no
        ack.  Ack failures are logged, never raised: the message was
        already handled and a reply sent, so failing the tick would
        only cause the redelivery the ack exists to prevent.

        Args:
            channel_id: Channel the message came from.
            msg: The handled message dict from ``poll_messages``.
        """
        ack = getattr(self._backend, "ack_message", None)
        if ack is None:
            return
        try:
            ack(channel_id, msg)
        except Exception:
            logger.warning("ack_message failed for ts=%s", msg.get("ts", ""), exc_info=True)

    def _handle_message(self, channel_id: str, msg: dict[str, Any]) -> None:
        """Run one agent task for an inbound message.

        The agent is launched as a kiss-web registered agent via
        :func:`run_agent_via_kiss_web` (``_cmd_run``) so the task is
        live-visible and interactable from any connected chat
        page while it runs.  The channel tools come from the
        runner's SEA (the agent module's SEA ``tools()``,
        passed as the ``kiss.server.sorcar.run`` ``sea_path``); after the
        run the task summary is posted to the message's thread unless
        the agent already replied there itself.  With persistent state
        the thread's daemon chat id is resumed and stored so later
        follow-ups continue the same chat.
        """
        text = self._backend.strip_bot_mention(msg.get("text", ""))
        thread_ts = msg.get("thread_ts", msg.get("ts", ""))
        session_key = f"{channel_id}:{msg.get('ts', '')}"

        prompt = text + self._prompt_context(channel_id, thread_ts)
        try:
            result = self._launch_task(
                channel_id, thread_ts, prompt, str(msg.get("ts", ""))
            )
            if not self._bot_replied_in_thread(channel_id, msg):
                summary = summary_for_reply(result)
                if summary is None:
                    logger.info("Silence token; no reply sent for %s", session_key)
                else:
                    self._send_reply(channel_id, summary, thread_ts, msg)
        except AccountDeletedError:
            raise
        except Exception as e:
            logger.error("Agent error for %s: %s", session_key, e, exc_info=True)
            self._send_reply(channel_id, f"Error processing your message: {e}", thread_ts, msg)

    def _select_thread_followups(
        self,
        replies: list[dict[str, Any]],
        thread_ts: str,
        last_reply_ts: str,
    ) -> list[dict[str, Any]]:
        """Select user follow-up messages that need a continuation run.

        A follow-up is a non-bot, allow-list-passing, non-empty reply
        (other than the thread parent) newer than *last_reply_ts* — the
        persisted marker of the newest user message already handled.
        Deduplication happens **only** on that marker: a follow-up that
        arrived while the previous task was still running (and thus is
        older than the bot's eventual answer) is still selected, never
        dropped.

        Args:
            replies: Messages from ``poll_thread_messages``.
            thread_ts: The thread parent timestamp (excluded).
            last_reply_ts: Timestamp of the newest user message already
                handled for this thread.

        Returns:
            The matching messages sorted by timestamp.
        """
        last = _ts_float(last_reply_ts)
        allow = self._effective_allow()
        selected: list[dict[str, Any]] = []
        for reply in replies:
            if self._backend.is_from_bot(reply):
                continue
            ts = str(reply.get("ts", ""))
            if not ts or ts == thread_ts:
                continue
            if allow is not None and reply.get("user", "") not in allow:
                continue
            if _ts_float(ts) <= last:
                continue
            if not str(reply.get("text", "")).strip():
                continue
            selected.append(reply)
        selected.sort(key=_message_ts)
        return selected

    def _prune_stale_threads(self) -> None:
        """Drop thread entries not updated for 7 days from the state.

        Runs on every tick that has persistent state, independent of
        whether the backend supports thread polling.  Staleness is
        judged by the entry's ``updated_at`` wall-clock stamp (written
        by :meth:`_store_thread_state`), never by platform message IDs,
        which are not comparable to Unix time.
        """
        if self._state is None:
            return
        threads = self._state.get("threads", {})
        now = _time.time()
        stale = [
            thread_ts
            for thread_ts, entry in threads.items()
            if now - _finite_float(entry.get("updated_at", 0.0)) > _THREAD_MAX_AGE_SECONDS
        ]
        if stale:
            for thread_ts in stale:
                del threads[thread_ts]
            self._save_state()

    def _threads_to_process(self) -> list[str]:
        """Return the thread timestamps to poll for continuations.

        At most 20 threads are polled per tick, ordered most recently
        updated first.  When more threads exist, a rotation offset
        persisted in the state advances by 20 each tick so older active
        threads are never starved forever.

        Returns:
            Thread timestamps to poll for continuations.
        """
        if self._state is None:
            return []
        threads = self._state.get("threads", {})

        def updated_at(thread_ts: str) -> float:
            entry = threads[thread_ts]
            return _finite_float(entry.get("updated_at", 0.0)) if isinstance(entry, dict) else 0.0

        ordered = sorted(threads, key=updated_at, reverse=True)
        if len(ordered) <= _MAX_THREADS_PER_TICK:
            return ordered
        offset = int(self._state.get("thread_rotation", 0) or 0) % len(ordered)
        selected = [
            ordered[(offset + i) % len(ordered)] for i in range(_MAX_THREADS_PER_TICK)
        ]
        self._state["thread_rotation"] = (offset + _MAX_THREADS_PER_TICK) % len(ordered)
        self._save_state()
        return selected

    def _process_thread_continuations(self, channel_id: str) -> tuple[int, bool]:
        """Run continuation tasks for new user replies in known threads.

        For every thread recorded in the state (capped per tick), polls
        the thread for user follow-ups newer than the bot's last reply,
        concatenates their texts into one follow-up prompt, resumes the
        thread's stored daemon chat, and replies in the thread through
        the ledger-backed :meth:`_send_reply` (honoring silence
        tokens).

        A thread is read from its ``last_reply_ts`` on, every page of
        it (:func:`_thread_replies`): a long thread's new replies are
        not on its first page.

        Retry semantics: a failed continuation launch posts a
        best-effort error reply to the thread but never advances the
        thread's ``last_reply_ts``, and :meth:`_select_thread_followups`
        deduplicates only on that marker — never on bot posts — so the
        same follow-up is selected and retried on the next tick despite
        the error reply.  The marker advances once the answer is
        settled, in the save that records the reply to send in the
        ledger (or in one of its own when there is none to send): a
        tick that is stopped between the task and that save runs the
        follow-up again, instead of losing its answer.

        Args:
            channel_id: Channel the threads live in.

        Returns:
            A ``(processed, all_success)`` pair: the number of
            continuation tasks run, and whether every thread poll and
            continuation launch succeeded.  ``all_success`` is ``False``
            when any thread poll or launch failed; the caller then keeps
            the old poll cursor so the tick is retried.  These failures
            are deliberately not counted as circuit-breaker transport
            failures.
        """
        if self._state is None or self._poll_thread_fn is None:
            return 0, True
        processed = 0
        all_success = True
        for thread_ts in self._threads_to_process():
            entry = self._state.get("threads", {}).get(thread_ts)
            if not isinstance(entry, dict):
                continue
            marker = str(entry.get("last_reply_ts", ""))
            self._check_account()
            try:
                replies = _thread_replies(
                    self._poll_thread_fn, channel_id, thread_ts, marker or "0"
                )
            except Exception:
                logger.debug("Thread poll failed for %s", thread_ts, exc_info=True)
                all_success = False
                continue
            followups = self._select_thread_followups(replies, thread_ts, marker)
            if not followups:
                continue
            text = "\n\n".join(
                self._backend.strip_bot_mention(str(m.get("text", "")))
                for m in followups
            )
            last_ts = str(followups[-1].get("ts", ""))
            prompt = text + self._prompt_context(channel_id, thread_ts)
            bot_snapshot = max(
                (_message_ts(r) for r in replies if self._backend.is_from_bot(r)),
                default=0.0,
            )
            try:
                result = self._launch_task(channel_id, thread_ts, prompt, marker)
            except AccountDeletedError:
                raise
            except Exception as e:
                logger.error(
                    "Continuation error for %s: %s", thread_ts, e, exc_info=True
                )
                self._send_reply(
                    channel_id, f"Error processing your message: {e}", thread_ts
                )
                all_success = False
                continue
            summary = summary_for_reply(result)
            suppressed = summary is not None and self._bot_posted_after(
                channel_id, thread_ts, bot_snapshot, oldest=last_ts
            )
            self._state["threads"][thread_ts]["last_reply_ts"] = last_ts  # saved below
            if summary is None:
                logger.info("Silence token; no reply sent for thread %s", thread_ts)
                self._save_state()
            elif suppressed:
                logger.info(
                    "Agent replied in thread %s itself; automatic summary suppressed",
                    thread_ts,
                )
                self._save_state()
            else:
                self._send_reply(channel_id, summary, thread_ts)
            processed += 1
        return processed, all_success

    def _send_reply(
        self, channel_id: str, text: str, thread_ts: str, settles: dict[str, Any] | None = None
    ) -> None:
        """Send a reply message with at-least-once delivery semantics.

        When persistent state is loaded the reply is first recorded in
        the delivery ledger, then sent (retrying once on transient
        failure); on success the ledger entry is removed.  A reply that
        could not be sent stays in the ledger and is redelivered on the
        next tick with a ``(recovered reply)`` prefix.  Without state
        this is exactly the legacy retry-once send.

        The save that records the reply also takes the message it
        settles out of the batch a destructive poll parked
        (:meth:`_retire`): a tick that is stopped in the send has the
        reply redelivered by the next one, which is not handed the
        message again and so runs no second task for it.

        Args:
            channel_id: Channel to post to.
            text: Message text.
            thread_ts: Thread timestamp for threading.
            settles: The polled message that this reply settles, if any.
        """
        entry: dict[str, Any] | None = None
        if self._state is not None:
            entry = {
                "channel_id": channel_id,
                "thread_ts": thread_ts,
                "text": text,
                "created": _time.time(),
            }
            route = self._reply_route(channel_id, thread_ts, {})
            if route:
                entry["route"] = route
            self._state.setdefault("ledger", []).append(entry)
            if settles is not None:
                self._retire(settles)
            self._save_state()
        sent = self._send_with_retry(channel_id, text, thread_ts)
        if sent and entry is not None and self._state is not None:
            ledger = self._state.get("ledger", [])
            if entry in ledger:
                ledger.remove(entry)
            self._save_state()

    def _reply_route(
        self, channel_id: str, thread_ts: str, stored: dict[str, str]
    ) -> dict[str, str]:
        """Return the backend's route of a reply, handing back one an earlier process *stored*.

        A backend whose ``thread_ts`` does not tell a later process
        where the reply goes (email: the polled mail may be gone by
        then) implements an optional ``reply_route(channel_id,
        thread_ts, stored)``.  The route is kept in the ledger entry of
        the reply and handed back before the reply is sent again.

        Args:
            channel_id: Channel of the reply.
            thread_ts: Thread of the reply.
            stored: The route of the reply's ledger entry, or ``{}``.

        Returns:
            The route to keep; ``{}`` for a backend without the hook.
        """
        hook = getattr(self._backend, "reply_route", None)
        return hook(channel_id, thread_ts, stored) if hook is not None else {}

    def _send_with_retry(self, channel_id: str, text: str, thread_ts: str) -> bool:
        """Send a message, retrying once on transient failure.

        Args:
            channel_id: Channel to post to.
            text: Message text.
            thread_ts: Thread timestamp for threading.

        Returns:
            Whether the send succeeded.

        Raises:
            AccountDeletedError: When the account of the tick was deleted:
                nothing is sent, or nothing more after a first attempt
                that failed (:meth:`_check_account`).
        """
        for attempt in range(2):
            self._check_account()
            try:
                self._backend.send_message(channel_id, text, thread_ts)
                return True
            except Exception:
                if attempt == 0:
                    logger.warning("Reply failed, retrying...", exc_info=True)
                    _time.sleep(_SEND_RETRY_DELAY_SECONDS)
                else:
                    logger.error("Reply failed after retry", exc_info=True)
        return False

    def _redeliver_pending(self) -> None:
        """Redeliver ledger entries whose original send never succeeded.

        Each pending entry is resent with a ``(recovered reply)``
        prefix (Hermes-style honest at-least-once semantics) and
        removed from the ledger on success; entries that still fail
        stay for the next tick.  The entries written under another
        sign-in than the backend's (``state["sign_in"]``, which the polls
        of a sign-in-bound backend record) are dropped instead: they are
        not resent through the sign-in that replaced it.
        """
        if self._state is None:
            return
        sign_in = getattr(self._backend, "_sign_in", None)
        ledger = self._state.get("ledger", [])
        if ledger and isinstance(sign_in, str) and self._state.get("sign_in", sign_in) != sign_in:
            logger.warning(
                "Dropping %d undelivered reply(ies): they were written for a sign-in "
                "that was replaced since",
                len(ledger),
            )
            self._state["ledger"] = []
            self._save_state()
            return
        for entry in list(ledger):
            text = "(recovered reply) " + str(entry.get("text", ""))
            channel_id = str(entry.get("channel_id", ""))
            thread_ts = str(entry.get("thread_ts", ""))
            self._reply_route(channel_id, thread_ts, entry.get("route", {}))
            sent = self._send_with_retry(channel_id, text, thread_ts)
            if sent:
                ledger = self._state.get("ledger", [])
                if entry in ledger:
                    ledger.remove(entry)
                self._save_state()

    def _disconnect_backend(self) -> None:
        """Best-effort backend cleanup hook."""
        try:
            self._backend.disconnect()
        except Exception:
            logger.warning("Backend disconnect failed", exc_info=True)


def _handle_pairing_admin(
    agent_cls: type,
    agent_label: str,
    workspace: str,
    channel: str,
    approve_code: str,
    list_pending: bool,
) -> None:
    """Handle the ``--approve CODE`` / ``--list-pending`` admin flags.

    ``--list-pending`` prints every pending ``user_id:code`` pair for
    the channel's state and returns.  ``--approve`` moves the pending
    user whose code matches into ``approved_users``, prints the user
    id, and returns; when no pending code matches it prints an error
    and exits nonzero.  Both flags require ``--channel`` (the state is
    per-channel).

    The entire read-modify-write runs under the channel's state lock,
    so an approval issued while a tick is running waits for the tick
    to finish instead of being overwritten by the runner's stale
    in-memory save.  The wait is bounded (``_ADMIN_LOCK_TIMEOUT_SECONDS``):
    a tick that is mid-launch can hold the lock for the whole agent
    run, so past the deadline the command exits nonzero asking the
    operator to retry rather than hanging.

    Args:
        agent_cls: The channel agent class (for state-path derivation).
        agent_label: Human-readable channel name (e.g. ``"Slack"``).
        workspace: Workspace identifier.
        channel: Channel name whose state to operate on.
        approve_code: The pairing code to approve, or ``""``.
        list_pending: Whether to list pending pairing requests.

    Raises:
        SystemExit: Nonzero when ``--channel`` is missing or no pending
            request matches *approve_code*.
    """
    if not channel:
        print("Error: --approve and --list-pending require --channel")
        sys.exit(1)
    state_path = derive_state_path(agent_cls, agent_label, workspace, channel)
    with _channel_state_lock_with_deadline(state_path, _ADMIN_LOCK_TIMEOUT_SECONDS) as lock:
        state = load_channel_state(state_path)
        pending = state.get("pending_pairing", {})
        if list_pending:
            for user_id, info in sorted(pending.items()):
                code = info.get("code", "") if isinstance(info, dict) else ""
                print(f"{user_id}:{code}")
            return
        for user_id, info in list(pending.items()):
            if isinstance(info, dict) and info.get("code") == approve_code:
                approved = state.setdefault("approved_users", [])
                if user_id not in approved:
                    approved.append(user_id)
                del pending[user_id]
                save_channel_state(state_path, state, lock)
                print(f"Approved user: {user_id}")
                return
    print(f"Error: no pending pairing request with code {approve_code!r}")
    sys.exit(1)


def _handle_account_admin(agent_cls: type, list_accounts: bool, delete_account: str) -> None:
    """Handle the ``--list-workspaces`` / ``--delete-workspace WS`` admin flags.

    ``--list-workspaces`` prints the accounts of the connector that are
    signed in, one per line and ``default`` first, or ``No accounts are
    connected.``  ``--delete-workspace WS`` forgets the sign-in of the
    account WS on this machine (its files and its vault entry; the
    account at the service is not touched) and prints ``Account 'WS'
    deleted.``

    Args:
        agent_cls: The channel agent class.
        list_accounts: Whether to list the connected accounts.
        delete_account: The account to forget, or ``""``.

    Raises:
        SystemExit: Nonzero when *delete_account* is no account name,
            nothing is stored for it, or the connector refused to
            forget it (the reason is printed).
    """
    # Imported here: the probe's module imports this one.
    from kiss.agents.third_party_agents import auth_status

    enrolled = auth_status.vault_services()
    if list_accounts:
        accounts = auth_status.agent_accounts(agent_cls, enrolled)
        print("\n".join(accounts) if accounts else "No accounts are connected.")
        return
    try:
        if not auth_status.has_account(agent_cls, delete_account, enrolled):
            print(f"Account {delete_account!r} not found.")
            sys.exit(1)
        refusal = auth_status.forget_account(agent_cls, delete_account)
    except (ValueError, OSError) as exc:
        refusal = str(exc)
    if refusal:
        print(f"Error: {refusal}")
        sys.exit(1)
    print(f"Account {delete_account!r} deleted.")


def channel_main(
    agent_cls: type,
    cli_name: str,
    *,
    channel_name: str = "",
    make_backend: Callable[..., Any] | None = None,
) -> None:
    """Standard CLI entry point shared by all channel agents.

    Handles argument parsing and either one-shot poll mode (when
    ``--channel`` is given) or interactive mode (when ``-t`` is given).
    Each channel agent's ``main()`` delegates to this function.

    Poll mode persists Hermes-gateway state (thread chat continuity,
    delivery ledger, circuit breaker, pairing) in a per-channel state
    file next to the adapter's ``config.json`` (or under
    ``$KISS_HOME/third_party_agents/channel_state/`` for adapters
    without a module-level ``_config``), honors per-channel
    ``channel_model_name`` / ``channel_max_budget`` config overrides
    when ``-m`` / ``-b`` are not passed, and supports the pairing admin
    flags ``--pairing``, ``--approve CODE``, and ``--list-pending``.
    ``--quiet`` makes a poll tick print nothing unless it processed at
    least one message, so a tick scheduled as a cron command job (an
    always-on gateway) is silent when there is nothing to report.

    ``--workspace WS`` names the account of the connector the process
    works on (:mod:`.channel_accounts`; ``default`` when it is not
    given): the task ``-t`` launches runs with that workspace, and a
    poll tick reads that account's sign-in and keeps its state in that
    account's folder.  A name that is no account name ends the process
    with one sentence, except for a connector that keeps its accounts
    itself (its module defines ``accounts()``: Slack's workspaces); so
    does another account than ``default`` of a connector that has one
    (:attr:`BaseChannelAgent.one_account`).
    ``--list-workspaces`` prints the connected accounts and
    ``--delete-workspace WS`` forgets one
    (:func:`_handle_account_admin`).

    Args:
        agent_cls: The channel Agent class to instantiate (e.g. ``SlackAgent``).
        cli_name: CLI command name for the usage message (e.g. ``"kiss-slack"``).
        channel_name: Human-readable channel name (e.g. ``"Slack"``).
            Used in status messages and agent naming.
        make_backend: Factory that creates and configures a backend for
            poll mode.  May accept a ``workspace`` keyword argument; if
            so, the ``--workspace`` CLI value is forwarded.  Should call
            ``sys.exit(1)`` if required config is missing.
            Pass ``None`` to disable poll mode.
    """
    from kiss.agents.third_party_agents._channel_cli import _build_arg_parser
    from kiss.core.user_config import load_api_keys, load_api_keys_readonly

    # Import the canonical key store before any backend or connector
    # code runs: a direct CLI invocation does not inherit the kiss-web
    # daemon's environment, so ``KISS_MUSE_AUTH`` (the Muse-auth
    # opt-out) and channel tokens in ``$KISS_HOME/api_keys.env`` must
    # reach ``os.environ`` before the first ``muse_auth_enabled()``
    # check or credential migration — not when the API server happens
    # to start later.  A read-only $KISS_HOME (the store's lock file cannot be
    # created) must neither stop the CLI nor drop a canonical
    # KISS_MUSE_AUTH=0 opt-out: fall back to the lock-free,
    # write-free import.
    try:
        load_api_keys()
    except OSError:
        load_api_keys_readonly()

    if len(sys.argv) <= 1:  # pragma: no branch
        parts = [f"Usage: {cli_name} [-m MODEL] [-e ENDPOINT] [-b BUDGET]"]
        parts.append("[-w PWD] [-t TASK] [-f FILE]")
        parts.append("[--workspace WS] [--list-workspaces] [--delete-workspace WS]")
        if make_backend is not None:
            parts.append("[--channel CH]")
            parts.append("[--pairing] [--quiet] [--approve CODE] [--list-pending]")
        print(" ".join(parts))
        sys.exit(1)

    parser = _build_arg_parser()
    parser.add_argument(
        "--workspace",
        default="default",
        help="The account of the connector to work on (default: 'default')",
    )
    parser.add_argument(
        "--list-workspaces",
        action="store_true",
        default=False,
        help="List the connected accounts and exit",
    )
    parser.add_argument(
        "--delete-workspace",
        default="",
        metavar="WS",
        help="Forget the sign-in of the account WS on this machine and exit",
    )
    if make_backend is not None:
        parser.add_argument("--channel", default="", help="Channel/chat to monitor for messages")
        parser.add_argument(
            "--allow-users",
            default="",
            help="Comma-separated usernames or user IDs to allow",
        )
        parser.add_argument(
            "--pairing",
            action="store_true",
            default=False,
            help="Enable DM pairing: unapproved senders get a one-time approval code",
        )
        parser.add_argument(
            "--quiet",
            action="store_true",
            default=False,
            help="Print nothing unless the poll tick processed at least one message",
        )
        parser.add_argument(
            "--approve",
            default="",
            metavar="CODE",
            help="Approve the pending user whose pairing code is CODE (requires --channel)",
        )
        parser.add_argument(
            "--list-pending",
            action="store_true",
            default=False,
            help="List pending pairing requests for --channel and exit",
        )
    args = parser.parse_args()

    module = sys.modules.get(agent_cls.__module__)
    one_account: str = getattr(agent_cls, "one_account", "")
    try:
        if one_account and args.workspace != channel_accounts.DEFAULT:
            raise ValueError(f"{one_account} Run it without --workspace.")
        if not callable(getattr(module, "accounts", None)):
            channel_accounts.checked(args.workspace)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    # A channel CLI works on one account for as long as it runs: its
    # poll loop, its worker threads and the threads its backend starts
    # all read that account's sign-in.
    use_workspace_in_process(args.workspace)
    try:
        if args.list_workspaces or args.delete_workspace:
            _handle_account_admin(agent_cls, args.list_workspaces, args.delete_workspace)
        else:
            _run_channel_cli(agent_cls, cli_name, channel_name, make_backend, args)
    finally:
        use_workspace_in_process("")


def _run_channel_cli(
    agent_cls: type,
    cli_name: str,
    channel_name: str,
    make_backend: Callable[..., Any] | None,
    args: argparse.Namespace,
) -> None:
    """Run what a channel CLI's arguments ask for: a pairing flag, one poll tick, or a task.

    The process works on the account ``args.workspace``
    (:func:`channel_main` bound it), so the backend, the state file and
    the agent built here are that account's.

    Args:
        agent_cls: The channel Agent class.
        cli_name: CLI command name (e.g. ``"kiss-slack"``).
        channel_name: Human-readable channel name (e.g. ``"Slack"``).
        make_backend: The poll-mode backend factory of
            :func:`channel_main`, or ``None``.
        args: The parsed arguments.
    """
    import inspect

    from kiss.agents.third_party_agents._channel_cli import _build_run_kwargs, _print_run_stats

    workspace: str = args.workspace
    channel: str = getattr(args, "channel", "")
    if make_backend is not None:
        approve_code = str(args.approve or "")
        list_pending = bool(args.list_pending)
        if approve_code or list_pending:
            _handle_pairing_admin(
                agent_cls,
                channel_name,
                workspace,
                channel,
                approve_code,
                list_pending,
            )
            return
    if make_backend is not None and channel:
        sig = inspect.signature(make_backend)
        if "workspace" in sig.parameters:
            backend = make_backend(workspace=workspace)
        else:
            backend = make_backend()
        quiet = bool(args.quiet)
        allow_users_raw = [u.strip() for u in args.allow_users.split(",") if u.strip()]
        allow_users: list[str] | None = None
        if allow_users_raw:
            allow_users = []
            for raw in allow_users_raw:
                resolved = backend.find_user(raw)
                if resolved:
                    if resolved != raw and not quiet:
                        print(f"  Resolved user {raw!r} -> {resolved}")
                    allow_users.append(resolved)
                else:
                    allow_users.append(raw)
            allow_users = allow_users or None
        from kiss.core import config as core_config
        from kiss.core.models.model_info import get_default_model

        cfg = channel_override_config(agent_cls)
        model_name, max_budget = resolve_channel_overrides(
            cfg,
            args.model_name,
            args.max_budget,
            get_default_model(),
            core_config.DEFAULT_CONFIG.max_budget,
        )
        runner = ChannelRunner(
            backend=backend,
            channel_name=channel,
            agent_name=f"{channel_name} Background Agent",
            sea_path=agent_sea_path(agent_cls),
            model_name=model_name,
            max_budget=max_budget,
            work_dir=args.work_dir,
            allow_users=allow_users,
            workspace=workspace,
            state_path=derive_state_path(agent_cls, channel_name, workspace, channel),
            dm_pairing=getattr(args, "pairing", False),
            cli_name=cli_name,
        )
        if not quiet:
            print(f"Checking {channel_name} channel for pending messages...")
        count = runner.run_once()
        if count or not quiet:
            print(f"Processed {count} message(s).")
        return

    sig = inspect.signature(agent_cls)
    if "workspace" in sig.parameters:
        agent = agent_cls(workspace=workspace)
    else:
        agent = agent_cls()
    run_kwargs = _build_run_kwargs(args)
    prompt = run_kwargs.pop("prompt_template", "")

    from kiss.agents.third_party_agents._kiss_web_launcher import (
        run_agent_via_kiss_web,
    )

    start_time = _time.time()
    run_agent_via_kiss_web(agent, prompt, user_initiated=True, **run_kwargs)
    elapsed = _time.time() - start_time

    _print_run_stats(agent, elapsed)
