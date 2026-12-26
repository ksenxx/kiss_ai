# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Model information: pricing and context lengths for supported LLM providers.

``fc=False`` marks a model with unreliable function calling (use for
non-agentic tasks only).
"""

import contextlib
import copy
import functools
import inspect
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from kiss.core import config as config_module
from kiss.core import model_access, user_context
from kiss.core.brand import HOME_DIR
from kiss.core.file_lock import exclusive_file_lock
from kiss.core.kiss_error import KISSError
from kiss.core.models.model import Model, ThinkingCallback, TokenCallback
from kiss.core.utils import (
    atomic_write_text,
    read_bytes_waiting_for_writer,
    seed_file_atomically,
)

logger = logging.getLogger(__name__)

# One long-prompt price tier: ``(min_prompt_tokens, {price field: USD per
# 1M tokens})``.  It applies to a request whose prompt (input, cache-read
# and cache-write tokens) is strictly longer than ``min_prompt_tokens``;
# see :func:`calculate_cost`.
PromptTier = tuple[int, dict[str, float]]


class ModelInfo:
    """Container for model metadata including pricing and capabilities."""

    def __init__(
        self,
        context_length: int,
        input_price_per_million: float,
        output_price_per_million: float,
        is_function_calling_supported: bool,
        is_embedding_supported: bool,
        is_generation_supported: bool,
        cache_read_price_per_million: float | None = None,
        cache_write_price_per_million: float | None = None,
        cache_write_1h_price_per_million: float | None = None,
        thinking: str | None = None,
        fallback: str | None = None,
        extended_thinking: bool | None = None,
        adaptive_thinking: bool | None = None,
        audio_input_price_per_million: float | None = None,
        audio_output_price_per_million: float | None = None,
        image_output_price_per_million: float | None = None,
        alias_of: str | None = None,
        use_responses_api: bool | None = None,
        is_decisions_supported: bool = False,
        prompt_tiers: tuple[PromptTier, ...] = (),
        openrouter_fallback: str | None = None,
    ):
        self.context_length = context_length
        self.input_price_per_1M = input_price_per_million
        self.output_price_per_1M = output_price_per_million
        self.is_function_calling_supported = is_function_calling_supported
        self.is_embedding_supported = is_embedding_supported
        self.is_generation_supported = is_generation_supported
        # Typed-decision model (OpenRouter /api/alpha/decisions): answers
        # noul/choice/score questions instead of generating text.
        self.is_decisions_supported = is_decisions_supported
        self.cache_read_price_per_1M = cache_read_price_per_million
        self.cache_write_price_per_1M = cache_write_price_per_million
        self.cache_write_1h_price_per_1M = cache_write_1h_price_per_million
        self.audio_input_price_per_1M = audio_input_price_per_million
        self.audio_output_price_per_1M = audio_output_price_per_million
        self.image_output_price_per_1M = image_output_price_per_million
        self.thinking = thinking
        self.fallback = fallback
        # The same model on OpenRouter, written by ``update_models.py``;
        # see get_fallback_model.
        self.openrouter_fallback = openrouter_fallback
        self.extended_thinking = extended_thinking
        self.adaptive_thinking = adaptive_thinking
        self.alias_of = alias_of
        self.use_responses_api = use_responses_api
        # Long-prompt price tiers (OpenRouter ``pricing.overrides``); see
        # _parse_prompt_tiers and calculate_cost.
        self.prompt_tiers = prompt_tiers
        # The ``MY_MODELS.json`` entry a custom model (a name the catalog
        # does not list) was loaded from; ``None`` for a catalog model (set
        # by _load_catalog_file; see _loaded_model_info).
        self.registry_entry: dict[str, Any] | None = None
        # The catalog's own entry of a catalog name that ``MY_MODELS.json``
        # overrides (the name itself, or the base a generated alias mirrors):
        # what a caller kept from the registry's endpoint under the name is
        # billed and sized by; ``None`` for every other model (set by
        # _load_catalog_file; see _loaded_model_info).
        self.catalog_own: ModelInfo | None = None
        # True for a catalog name whose catalog value is no usable entry,
        # so that the entry of ``MY_MODELS.json`` under the name stands in
        # for it: without that entry the name is no model (set by
        # _load_catalog_file; see _callers_entry).
        self.rescued = False
        # Set on an entry that a custom model of ``MY_MODELS.json`` (an
        # entry with an endpoint) shaped when the table was loaded, as an
        # entry of its own or as the base mirrored onto a generated alias:
        # the registry key of that custom model and what its entry stated
        # apart from the endpoint (see _statement and _endpoint_withheld).
        self.loaded_endpoint: tuple[str, dict[str, Any]] | None = None
        # Set on a Bedrock profile whose ``claude-*`` entry the registry
        # overrides: this entry with its prices measured against the
        # catalog's own ``claude-*`` entry instead (see
        # _keep_catalog_measured and _callers_entry).
        self.catalog_measured: ModelInfo | None = None


PACKAGE_MODEL_INFO_PATH = Path(__file__).parent / "MODEL_INFO.json"

USER_MY_MODELS_PATH = config_module.machine_home() / "MY_MODELS.json"


def user_model_info_path() -> Path:
    """Return the user-local catalog path ``$KISS_HOME/MODEL_INFO.json``.

    ``KISS_HOME`` defaults to the brand's home (``~/.kiss``).  ``install.sh``
    seeds this file from the bundled catalog on every install/update, and
    the settings panel's "Update Models" button refreshes it in place via
    ``kiss.scripts.update_models --model-info``.  An *installed* KISS
    Sorcar reads its model catalog from here (see
    :func:`_select_catalog_path`); a development checkout keeps reading
    the bundled :data:`PACKAGE_MODEL_INFO_PATH`.
    """
    return config_module.machine_home() / "MODEL_INFO.json"


def _is_installed_package(package_file: Path | None = None) -> bool:
    """Return True when this package runs from an installed (non-git) copy.

    "Installed" means the app directory ``install.sh`` builds
    (``$KISS_HOME/kiss/src/kiss/...``), which ships without a ``.git``
    marker at its project root.  A development checkout — including the
    ``~/.kiss/kiss_ai`` clone the installer builds from — has ``.git``
    (a directory, or a file in a git worktree) at the root and keeps
    using the bundled catalog, so a stale ``~/.kiss/MODEL_INFO.json``
    can never shadow the checkout's own source of truth.

    Args:
        package_file: The ``model_info.py`` location to classify;
            defaults to this very file.  Parameterized so tests can
            exercise both verdicts against real temp trees.

    Returns:
        True when the project root four levels above the package file
        exists and carries no ``.git`` entry.
    """
    file = Path(__file__) if package_file is None else package_file
    parents = file.resolve().parents
    # .../<root>/src/kiss/core/models/model_info.py -> parents[4] == <root>
    if len(parents) < 5:
        return False
    root = parents[4]
    return not (root / ".git").exists()


def _select_catalog_path(
    env_value: str,
    installed: bool,
    user_path: Path,
    package_path: Path,
) -> Path:
    """Choose which ``MODEL_INFO.json`` file backs ``MODEL_INFO``.

    Precedence:

    1. ``env_value`` (the ``KISS_MODEL_INFO_PATH`` environment variable,
       set by ``update_models.py --model-info`` so the updater reads the
       exact catalog it rewrites) — when it names an existing file.  A
       non-existing override falls back to the bundled catalog, which
       lets the updater bootstrap a brand-new target file.
    2. The user-local copy (``~/.kiss/MODEL_INFO.json``) — only when the
       package is *installed* (see :func:`_is_installed_package`) and
       the copy exists.
    3. The bundled :data:`PACKAGE_MODEL_INFO_PATH`.

    Args:
        env_value: Value of ``KISS_MODEL_INFO_PATH`` (may be empty).
        installed: Whether the package runs from an installed bundle.
        user_path: The user-local catalog location.
        package_path: The bundled catalog location.

    Returns:
        The catalog path to read.
    """
    if env_value:
        override = Path(env_value).expanduser()
        if override.exists():
            return override
        return package_path
    if installed and user_path.exists():
        return user_path
    return package_path


MY_MODELS_DEFAULT_CONTENT = (
    json.dumps(
        {
            "_documentation": [
                "MY_MODELS.json — your personal model registry.",
                "",
                "Entries here OVERRIDE matching keys in the bundled MODEL_INFO.json,",
                "and entries whose key does not appear in the bundled file are ADDED.",
                "Any top-level key starting with '_' is treated as a comment and is",
                "skipped by the loader (use it for documentation or to keep an",
                "example entry inert).",
                "",
                "Per-model schema:",
                "  context_length         (int)   max input+output tokens",
                "  input_price_per_1M     (float) USD per 1M input tokens",
                "  output_price_per_1M    (float) USD per 1M output tokens",
                "  fc       (bool, default true)  function-calling supported",
                "  emb      (bool, default false) embedding model",
                "  gen      (bool, default true)  text generation supported",
                "  dec      (bool, default false) OpenRouter decisions model answering",
                "      noul/choice/score questions via /api/alpha/decisions",
                "  thinking (str,  optional)      reasoning_effort sent by default, e.g. 'xhigh'",
                "  use_responses_api (bool, optional) route via the OpenAI v2",
                "      Responses API (/v1/responses) instead of Chat Completions",
                "",
                "To activate the example below, remove the leading '_example/'",
                "from its key and adjust the values.",
            ],
            "_example/my-org/my-custom-model": {
                "context_length": 128000,
                "input_price_per_1M": 0.0,
                "output_price_per_1M": 0.0,
                "fc": True,
                "emb": False,
                "gen": True,
            },
        },
        indent=2,
    )
    + "\n"
)


def _seed_my_models_file() -> None:
    """Create ``~/.kiss/MY_MODELS.json`` from the inline default if absent.

    Never overwrites an existing file — user edits survive every
    restart.  Silently swallows :class:`OSError` so a read-only HOME or
    missing parent does not break ``MODEL_INFO`` import.

    A reader that caught the file mid-seed used to get ``""``, which
    :func:`_read_my_models` turns into ``{}`` — every user-defined model
    silently missing for the life of that process.
    """
    try:
        seed_file_atomically(USER_MY_MODELS_PATH, MY_MODELS_DEFAULT_CONTENT)
    except OSError:
        logger.debug("Exception caught", exc_info=True)


class _Registry(dict[str, dict[str, Any]]):
    """The model entries of ``MY_MODELS.json`` by one reading, and the shares asked beside it.

    What a guest of the machine reads of a name is decided by the
    registry and by what the owner shared with them
    (:func:`kiss.core.model_access.custom_model_usable`), and one lookup
    asks about a share more than once.  The owner may change it
    meanwhile, so each answer is kept with the reading it was first
    asked beside (:func:`_may_use`): what is decided by one reading of
    the registry is decided by one state of each share.

    Attributes:
        shared: Whether a custom model is a guest's to use, by guest and
            by the name it is listed under.
    """

    def __init__(self, entries: dict[str, dict[str, Any]]) -> None:
        super().__init__(entries)
        self.shared: dict[tuple[str, str], bool] = {}


def _read_my_models() -> dict[str, dict[str, Any]]:
    """Return parsed model entries from ``~/.kiss/MY_MODELS.json``.

    Auto-seeds the file with :data:`MY_MODELS_DEFAULT_CONTENT` on first
    read.  Returns an empty dict when:

    * The file is missing AND cannot be seeded (read-only FS).
    * The file is unreadable, is not valid UTF-8, or contains malformed
      JSON (``UnicodeDecodeError`` and ``json.JSONDecodeError`` are both
      ``ValueError`` subclasses).
    * The top-level value is not a JSON object.

    The entries are those of :func:`_model_entries`.
    """
    return _model_entries(_read_my_models_file() or {})


def _model_entries(raw: dict[str, Any]) -> _Registry:
    """Return the model entries of *raw*, the parsed ``MY_MODELS.json`` object.

    Filters out any key starting with ``_`` (documentation / inert
    example entries) and any value that is not a JSON object, so
    documentation lists and stray scalars never reach the model table.
    """
    return _Registry({
        name: entry
        for name, entry in raw.items()
        if not name.startswith("_") and isinstance(entry, dict)
    })


MY_MODELS_LOCK_TIMEOUT = 30.0
"""Longest wait for another process's ``.MY_MODELS.json.kiss.lock``.

The cross-process ``flock`` blocks in C; a holder wedged in a debugger
or on a stalled filesystem would otherwise pin the asyncio executor
thread running ``saveMyModel`` / ``deleteMyModel`` for good, and every
later edit queued on :data:`_MY_MODELS_EDIT_LOCK` behind it.  A
legitimate holder rewrites a small JSON file in milliseconds, so a wait
past this bound is a wedged holder: the ``TimeoutError`` is the edit's
error.
"""

_MY_MODELS_EDIT_LOCK = threading.Lock()
"""Serializes read-modify-write edits of ``~/.kiss/MY_MODELS.json``.

Guards the settings panel's custom-model CRUD (:func:`save_custom_model`
/ :func:`delete_custom_model`) so two concurrent ``saveMyModel`` /
``deleteMyModel`` commands (two settings panels closing together) cannot
both read the same snapshot and silently drop each other's edit.  Every
holder additionally takes the cross-process flock
(:func:`_my_models_flock`) — the thread lock alone cannot exclude
another daemon sharing the same home directory, and a single process
must never flock the sidecar through two descriptors at once.
"""


def _registry_file() -> Path:
    """Return the file an edit of ``MY_MODELS.json`` reads and replaces.

    The registry, or the file it names when it is a symlink to one (a
    registry kept in a dotfiles checkout): the link stays, the file
    takes the edit.
    """
    path = USER_MY_MODELS_PATH
    if path.is_symlink():
        real = Path(os.path.realpath(path))
        if real.is_file():
            return real
    return path


@contextlib.contextmanager
def _my_models_flock() -> Iterator[Path]:
    """Hold the cross-process flock guarding ``MY_MODELS.json`` edits.

    A :mod:`kiss.core.file_lock` lock on a sidecar ``.MY_MODELS.json.kiss.lock`` next
    to the registry, so two *processes* sharing one home directory
    cannot both read the same snapshot and silently drop each other's
    model.  The sidecar is flocked rather than the registry itself
    because the registry is atomically ``os.replace``-d: a lock on the
    old inode would not exclude a writer that opens the new one.  Same
    technique as ``user_config._api_keys_store_flock``.

    A registry that is a symlink to a file is edited in that file
    (:func:`_registry_file`), so the sidecar stands next to it: two
    homes linking one registry take one lock, not one each.

    Callers must already hold :data:`_MY_MODELS_EDIT_LOCK`.

    Yields:
        The file the edit reads and replaces.  Resolved once, so an edit
        never reads one file and replaces another under the first one's
        lock (:func:`_write_my_models_file` refuses a registry that is
        another file by then).

    Raises:
        TimeoutError: another process held the sidecar for longer than
            :data:`MY_MODELS_LOCK_TIMEOUT`.
    """
    path = _registry_file()
    lock_path = path.with_name("." + path.name + ".kiss.lock")
    with exclusive_file_lock(lock_path, timeout=MY_MODELS_LOCK_TIMEOUT):
        yield path


_CUSTOM_MODEL_DEFAULTS: dict[str, Any] = {
    "context_length": 128000,
    "input_price_per_1M": 0.0,
    "output_price_per_1M": 0.0,
}
"""Loader-required keys seeded into a settings-panel-created entry.

:func:`_build_model_info_entry` raises ``KeyError`` on an entry missing
any of these and :func:`_load_catalog_file` then skips the entry, so
every entry the settings panel creates carries them.
"""


def _read_my_models_bytes(path: Path) -> bytes:
    """Return what the registry file *path* holds (auto-seeded), ``b""`` when it cannot be read.

    An edit reads the file its lock guards (:func:`_my_models_flock`).
    A replace in flight (:func:`_write_my_models_file` in another thread
    or process) is waited out: on Windows the open fails for its
    duration, and a reader that took that for a corrupt file ran a
    custom model against the default provider.  A named pipe there is
    unreadable too: opened plainly, it held the import (and an edit,
    under its locks) for good.
    """
    _seed_my_models_file()
    try:
        return read_bytes_waiting_for_writer(path, regular_only=True)
    except OSError:
        logger.debug("Unreadable %s", path, exc_info=True)
        return b""


def _parse_my_models(data: bytes) -> dict[str, Any] | None:
    """Return the JSON object the registry bytes *data* hold, ``None`` when they hold none.

    Unlike :func:`_read_my_models`, keeps ``_``-prefixed documentation
    keys and non-dict values so a rewrite preserves them byte-for-value.
    ``None`` for a file that is unreadable (no bytes), corrupt, or not a
    JSON object — the CRUD writers refuse to touch such a file, because
    "recovering" it by rewriting would silently destroy whatever the
    user's hand-edited registry still holds.  A registry nested deeper
    than JSON is decoded is corrupt.
    """
    try:
        raw = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        logger.debug("Unreadable or corrupt MY_MODELS.json", exc_info=True)
        return None
    return raw if isinstance(raw, dict) else None


def _read_my_models_file() -> dict[str, Any] | None:
    """Return the full parsed ``MY_MODELS.json`` object: see :func:`_parse_my_models`."""
    return _parse_my_models(_read_my_models_bytes(USER_MY_MODELS_PATH))


class _RegistryChangedError(Exception):
    """``MY_MODELS.json`` is no longer the file an edit read (:func:`_refuse_changed_registry`)."""


_MY_MODELS_CHANGED_ERROR = (
    f"~/{HOME_DIR}/MY_MODELS.json was changed by another program during this edit, "
    "which was not applied; reopen the settings and try again"
)


def _refuse_changed_registry(path: Path, read: bytes) -> None:
    """Raise unless *path* is still the registry's file and holds *read*, what its edit read.

    The guard of an edit's write (:func:`atomic_write_text`): called with
    the new registry staged, right before it replaces *path*.  A registry
    that became a link since, or whose link names another file by now (a
    dotfile manager's switch), is edited under another sidecar than the
    one this edit holds; one saved by hand since holds what the edit
    never read.  One deleted since, or unreadable now, is changed too:
    it is not seeded again (:func:`_read_my_models_bytes`), which would
    take the deletion for the default file the edit read.
    """
    if _registry_file() != path:
        raise _RegistryChangedError
    try:
        now = read_bytes_waiting_for_writer(path, regular_only=True)
    except OSError as err:
        raise _RegistryChangedError from err
    if now != read:
        raise _RegistryChangedError


def _write_my_models_file(path: Path, raw: dict[str, Any], read: bytes) -> str | None:
    """Atomically replace the registry file *path* with *raw*, unless it changed since it was read.

    Staged in a sibling temp file and ``os.replace``-d into position so
    a concurrent reader (catalog load, another settings panel) never
    observes a truncated file.  *path* is the file the edit's lock
    guards (:func:`_my_models_flock`) and *read* the bytes the edit read
    there.  The name *path* is what is replaced: a link put there since
    is not followed to a registry whose lock the edit does not hold.

    Returns:
        ``None`` once *raw* is published, else why it was not
        (:func:`_refuse_changed_registry`): *path* is left as it is.
    """
    try:
        atomic_write_text(
            path,
            json.dumps(raw, indent=2) + "\n",
            follow_symlink=False,
            guard=functools.partial(_refuse_changed_registry, path, read),
        )
    except _RegistryChangedError:
        return _MY_MODELS_CHANGED_ERROR
    return None


def list_custom_models(
    registered: dict[str, dict[str, Any]] | None = None
) -> list[dict[str, str]]:
    """Return the user's custom models for the settings panel.

    One row per non-``_`` model entry in ``~/.kiss/MY_MODELS.json``,
    each with the four fields the settings panel edits — ``name``,
    ``endpoint``, ``api_key`` and ``headers`` (missing or non-string
    values read as ``""``) — sorted by name for a stable UI order.

    Args:
        registered: The registry as the caller read it; read here when
            omitted.
    """
    if registered is None:
        registered = _read_my_models()
    rows: list[dict[str, str]] = []
    for name, entry in sorted(registered.items()):
        rows.append(
            {
                "name": name,
                "endpoint": _entry_str(entry, "endpoint"),
                "api_key": _entry_str(entry, "api_key"),
                "headers": _entry_str(entry, "headers"),
            }
        )
    return rows


def _entry_str(entry: dict[str, Any], key: str) -> str:
    """Return ``entry[key]`` when it is a string, else ``""``."""
    value = entry.get(key, "")
    return value if isinstance(value, str) else ""


def _edited_fields(entry: Any) -> dict[str, str]:
    """Return the fields of *entry* the settings panel edits, as its boxes show them.

    Trimmed, with line breaks as a textarea reports them (``\\n``).
    """
    entry = entry if isinstance(entry, dict) else {}
    return {
        key: _entry_str(entry, key).replace("\r\n", "\n").replace("\r", "\n").strip()
        for key in ("endpoint", "api_key", "headers")
    }


_MY_MODELS_CORRUPT_ERROR = (
    f"~/{HOME_DIR}/MY_MODELS.json is unreadable or not a JSON object; "
    "fix or remove the file by hand"
)


def _seed_new_custom_entry(name: str) -> dict[str, Any]:
    """Return the loader-required keys for a brand-new *name* entry.

    A name that resolves to a catalog model (exactly, through a harbor
    prefix such as ``openai/gpt-6.1-sol``, as a ``bedrock/<id>``
    profile of a ``claude-*`` entry, or as an ``-xhigh`` alias the
    catalog does not list, which has no level; the one rule of
    :func:`_lookup_model_info`) copies THAT model's context length,
    ``thinking`` level, capability flags, transport flag, fallbacks,
    thinking overrides and prices, cache prices included and scaled by
    a Bedrock profile's premium (see :func:`bedrock_price_factor`) —
    seeding the generic :data:`_CUSTOM_MODEL_DEFAULTS` over e.g.
    ``gpt-5.6-sol`` would replace its real 500K context and per-token
    prices with 128K and $0, silently breaking budget accounting for
    the bundled model, and a row without the level would stop
    requesting the model's reasoning effort after the next start.
    """
    info = _lookup_model_info(name)
    if info is None:
        return dict(_CUSTOM_MODEL_DEFAULTS)
    # Every field the loader reads (see :func:`_build_model_info_entry`),
    # audio and image prices included: the loader replaces the catalog
    # entry with this one, so a dropped field would bill audio/image
    # tokens at the text rates, turn a decisions-only or embedding model
    # into a generation one, and drop the Responses transport from the
    # entry and (see :func:`_sync_alias_transport_flags`) its aliases.
    entry: dict[str, Any] = {
        "context_length": info.context_length,
        "thinking": info.thinking,
        "fc": info.is_function_calling_supported,
        "emb": info.is_embedding_supported,
        "gen": info.is_generation_supported,
        "dec": info.is_decisions_supported,
        "use_responses_api": info.use_responses_api,
        "fallback": info.fallback,
        "openrouter_fallback": info.openrouter_fallback,
        "extended_thinking": info.extended_thinking,
        "adaptive_thinking": info.adaptive_thinking,
    }
    entry.update({field: getattr(info, field) for field in _PER_1M_PRICE_FIELDS})
    if info.prompt_tiers:
        entry["prompt_tiers"] = [
            {"min_prompt_tokens": threshold, **prices} for threshold, prices in info.prompt_tiers
        ]
    return {key: value for key, value in entry.items() if value is not None}


def save_custom_model(
    name: str,
    endpoint: str = "",
    api_key: str = "",
    headers: str = "",
    original_name: str = "",
    original: dict[str, str] | None = None,
) -> str | None:
    """Add or update a custom model entry in ``~/.kiss/MY_MODELS.json``.

    An **add** (*original_name* empty) refuses a name that already has
    an entry — the settings panel presents Add and Edit as distinct
    operations, so a colliding Add must not silently overwrite.  An
    **edit** (*original_name* == *name*) merges into the existing entry,
    so hand-written keys such as ``thinking`` or real prices survive an
    endpoint change.  A **rename** (*original_name* != *name*) moves the
    entry, refusing a target name that already exists — otherwise one
    Save would destroy two records at once.  A brand-new entry is
    seeded with the loader-required keys (see
    :func:`_seed_new_custom_entry`).  An empty ``endpoint`` /
    ``api_key`` / ``headers`` value removes that key from the entry.

    Args:
        name: The model name (the JSON key).
        endpoint: OpenAI-compatible base URL for the model.
        api_key: API key sent to the endpoint.
        headers: Extra HTTP headers, ``Key: Value`` one per line.
        original_name: The entry's exact key before an edit ("" for
            adds).  Not trimmed: a hand-authored key with surrounding
            whitespace must keep matching itself, or a Save would
            duplicate it under the trimmed name.
        original: For an edit, the ``endpoint`` / ``api_key`` /
            ``headers`` the edit began from (trimmed).  When the entry
            holds other values by now (another window saved it
            meanwhile), or is gone (deleted or renamed), the edit is
            refused instead of putting the older values back.
            ``None``: not checked, and an entry gone is added again.

    Returns:
        An error message when the request is unusable (including a
        sidecar lock another process still held after
        :data:`MY_MODELS_LOCK_TIMEOUT`, and a registry that changed
        while it was edited), else ``None``.

    Raises:
        OSError: When the registry file cannot be written.
    """
    name = name.strip()
    if not name:
        return "Custom model name must not be empty"
    if name.startswith("_"):
        return "Custom model name must not start with '_'"
    if original_name.startswith("_"):
        # ``_``-prefixed keys are reserved documentation/inert entries;
        # a (crafted) originalName must not be able to move or destroy
        # them through the rename path.
        return "Original model name must not start with '_'"
    try:
        with _MY_MODELS_EDIT_LOCK, _my_models_flock() as path:
            read = _read_my_models_bytes(path)
            raw = _parse_my_models(read)
            if raw is None:
                return _MY_MODELS_CORRUPT_ERROR
            if original is not None and (
                original_name not in raw
                or _edited_fields(original) != _edited_fields(raw[original_name])
            ):
                return (
                    f"The custom model '{original_name}' was changed or removed elsewhere "
                    "while it was edited; cancel this edit and edit it again"
                )
            if original_name not in raw:
                # The edited entry vanished (deleted by another window):
                # fall through to plain add semantics.
                original_name = ""
            if original_name != name and name in raw:
                if original_name:
                    return f"A custom model named '{name}' already exists"
                return (
                    f"A custom model named '{name}' already exists; "
                    "use its Edit button to change it"
                )
            entry: dict[str, Any] | None = None
            if original_name:
                moved = raw.pop(original_name)
                if isinstance(moved, dict):
                    entry = moved
            if entry is None:
                entry = _seed_new_custom_entry(name)
            for key, value in (
                ("endpoint", endpoint.strip()),
                ("api_key", api_key.strip()),
                ("headers", headers.strip()),
            ):
                if value:
                    entry[key] = value
                else:
                    entry.pop(key, None)
            raw[name] = entry
            return _write_my_models_file(path, raw, read)
    except TimeoutError as e:
        return str(e)


def delete_custom_model(name: str) -> str | None:
    """Remove the custom model entry *name* from ``~/.kiss/MY_MODELS.json``.

    A name with no entry is a no-op (the file is not rewritten).
    ``_``-prefixed keys (documentation / inert entries, never listed by
    :func:`list_custom_models`) are refused, so a crafted
    ``deleteMyModel`` cannot destroy them.

    Args:
        name: The model name (the JSON key) to remove.

    Returns:
        An error message when the request is unusable (including a
        sidecar lock another process still held after
        :data:`MY_MODELS_LOCK_TIMEOUT`, and a registry that changed
        while it was edited), else ``None``.

    Raises:
        OSError: When the registry file cannot be written.
    """
    if name.startswith("_"):
        return "Custom model name must not start with '_'"
    try:
        with _MY_MODELS_EDIT_LOCK, _my_models_flock() as path:
            read = _read_my_models_bytes(path)
            raw = _parse_my_models(read)
            if raw is None:
                return _MY_MODELS_CORRUPT_ERROR
            if name not in raw:
                return None
            del raw[name]
            return _write_my_models_file(path, raw, read)
    except TimeoutError as e:
        return str(e)


def _trimmed_name(model_name: str, my_models: dict[str, Any]) -> str:
    """Return *model_name* without the spaces around it, unless the registry holds it as given.

    Spaces around a name are not part of it: untrimmed, the name matched
    no entry (no effort, no prices) and was sent to the provider as it
    stood.  A ``MY_MODELS.json`` key written by hand with spaces around
    it is that model's name, which the picker lists as it stands:
    trimmed, it matched no entry either, and a call sent to its endpoint
    had no price.

    The one rule of :func:`custom_model_config`, which routes a call by
    the name, and :func:`model`, which prices the call under it: a name
    only one of them trimmed went to the default provider at the prices
    of the registered endpoint.

    The registry is the caller's reading of it (:func:`_usable_entry`):
    a key on an endpoint that a guest of the machine is kept from is not
    there for them, so the name is trimmed as on the machine without
    that entry, and neither the spelling that comes back nor the model
    it names tells them that the owner wrote such a key.

    Args:
        model_name: A model name as a caller gave it.
        my_models: The registry as the caller read it.

    Returns:
        The name both look the model up under.
    """
    return model_name if _usable_entry(my_models, model_name) is not None else model_name.strip()


def _registered_endpoint(
    model_name: str, my_models: dict[str, dict[str, Any]]
) -> tuple[str, dict[str, Any]] | None:
    """Return the registry key and entry whose endpoint *model_name* runs on.

    The one rule of :func:`custom_model_config`, which routes a call by
    it, and :func:`_loaded_model_info`, which prices the call by it: the
    entry of the name itself, else the entry of the base that a generated
    ``-{level}`` thinking alias has.

    Args:
        model_name: A model name.
        my_models: The registry as the caller read it.

    Returns:
        ``None`` when neither name is registered or the entry has no
        ``endpoint``.
    """
    listed = model_name
    entry = my_models.get(model_name)
    if entry is None:
        # By the marker the table was loaded with: whether the caller is kept
        # from the endpoint found here is what decides the marker they read.
        listed = _strip_thinking_alias(model_name, my_models, loaded=True)
        entry = my_models.get(listed) if listed != model_name else None
    if entry is None or not _entry_str(entry, "endpoint"):
        return None
    return listed, entry


def custom_model_config(
    model_name: str, registered: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Return the ``model_config`` stored for *model_name*, if any.

    Looks the name up in ``~/.kiss/MY_MODELS.json`` and, when the entry
    carries an ``endpoint``, builds the ``model_config`` dict the
    :func:`model` factory routes on: ``base_url`` plus optional
    ``api_key`` and ``extra_headers`` (parsed from the entry's
    ``Key: Value`` lines).  This is what makes a settings-panel custom
    model actually run against its own endpoint — the task runner
    consults it for the selected model before falling back to the
    global custom-endpoint config.

    A generated ``-{level}`` thinking alias without an entry of its own
    (``gpt-6-astra-high`` when only ``gpt-6-astra`` is registered) runs
    against its BASE's endpoint: the alias is billed at the base's prices
    (:func:`_sync_alias_transport_flags` mirrors them onto it), so it must
    call the endpoint those prices belong to, not the default provider
    at the catalog's rates.  An alias the user registered explicitly is
    looked up by its own name only (explicit wins).

    Args:
        model_name: The model name to look up (the JSON key, or a
            generated thinking alias of one), spaces around it aside
            (:func:`_trimmed_name`).
        registered: The registry as the caller read it; read here when
            omitted.

    Returns:
        The ``model_config`` dict, or ``None`` when the name has no
        entry, the entry has no endpoint, or the caller is a guest of
        the machine who is kept from the model
        (:func:`_endpoint_withheld`) and for whom the name is no alias
        of a custom model they may use (:func:`_alias_base_endpoint`).
        What a guest is returned is the owner's, lent from here on
        (:func:`kiss.core.user_context.handed_out`).
    """
    from kiss.core.user_config import _parse_custom_headers

    if registered is None:
        registered = _read_my_models()
    entry = _callers_endpoint(_trimmed_name(model_name, registered), registered)
    if entry is None:
        return None
    result: dict[str, Any] = {"base_url": _entry_str(entry, "endpoint")}
    api_key = _entry_str(entry, "api_key")
    if api_key:
        result["api_key"] = api_key
    parsed = _parse_custom_headers(_entry_str(entry, "headers"))
    if parsed:
        result["extra_headers"] = parsed
    return user_context.handed_out(result)


def _callers_endpoint(model_name: str, registered: dict[str, Any]) -> dict[str, Any] | None:
    """Return the registry entry whose endpoint the caller's request for *model_name* goes to.

    The entry the registry runs the name on (:func:`_registered_endpoint`)
    or, for a guest of the machine who is kept from it
    (:func:`_endpoint_withheld`), the one the name runs on without that
    entry (:func:`_alias_base_endpoint`).  What routes a request
    (:func:`custom_model_config`) and what tells whether two names run
    as one model
    (:func:`kiss.core.models.model_families._model_and_effort`) read
    this, so both go by the caller's reading of the name.

    Args:
        model_name: A model name.
        registered: The registry as the caller read it.

    Returns:
        The entry, or ``None`` where the request goes to the provider.
    """
    if _endpoint_withheld(model_name, registered):
        return _alias_base_endpoint(model_name, registered)
    found = _registered_endpoint(model_name, registered)
    return None if found is None else found[1]


def _alias_base_endpoint(model_name: str, registered: dict[str, Any]) -> dict[str, Any] | None:
    """Return the entry whose endpoint *model_name* runs on for a caller kept from what it was.

    A name that only an entry the caller is kept from makes a model (it
    is on an endpoint under that very name, or the registry alone held
    it when the table was loaded and has dropped it since: the two read
    alike) is, for them, what it is on the machine without that entry: the
    ``-xhigh`` alias its suffix says (:func:`_strip_thinking_alias`),
    which runs where its base does when the base is a custom model they
    may use.  That is the rule of :func:`_registered_endpoint`, by the
    caller's own reading of the registry: the entry under the very name
    decides first, and one the caller reads there is what the owner has
    stated of the name since, without an endpoint, which makes it the
    provider's model for everybody, whatever it marks it an alias of.

    Args:
        model_name: A model name the caller is kept from an endpoint of
            (:func:`_endpoint_withheld`).
        registered: The registry as the caller read it.

    Returns:
        The base's entry, or ``None`` where the request goes to the
        provider: the registry states the name itself by now, the
        caller reads the catalog's own model under it
        (:func:`_callers_entry`), the name is no alias for them, or its
        base runs on no endpoint they may use.
    """
    if (
        _usable_entry(registered, model_name) is not None
        or _callers_entry(model_name, registered) is not None
    ):
        return None
    base = _strip_thinking_alias(model_name, registered)
    entry = _usable_entry(registered, base) if base != model_name else None
    return entry if entry is not None and _entry_str(entry, "endpoint") else None


_ENDPOINT_FIELDS = ("endpoint", "api_key", "headers")
"""The keys of a registry entry that say where its model is run (:func:`save_custom_model`)."""


def _statement(entry: dict[str, Any]) -> dict[str, Any]:
    """Return what a registry *entry* states of its model apart from where it is run.

    The entry without :data:`_ENDPOINT_FIELDS`: the prices, the context
    length and the capabilities.  They are the endpoint's while the entry
    has one, and the owner's statement about the provider's model once
    the settings panel has taken the endpoint away, which removes those
    keys and nothing else.

    Args:
        entry: A registry entry.
    """
    return {key: value for key, value in entry.items() if key not in _ENDPOINT_FIELDS}


def _may_use(registered: dict[str, Any] | None, name: str) -> bool:
    """Report whether whoever is current may use the custom model listed under *name*.

    What :func:`kiss.core.model_access.custom_model_usable` answers,
    asked once per guest and name beside one reading of the registry
    (:class:`_Registry`) and remembered there; asked each time where
    there is no such reading, and for the owner and the one user, whom
    it answers without reading anything.

    Args:
        registered: The registry as the caller read it, if it did.
        name: The name the custom model is listed under.
    """
    ctx = user_context.current()
    if ctx is None or not isinstance(registered, _Registry):
        return model_access.custom_model_usable(name)
    key = (ctx.user, name)
    if key not in registered.shared:
        registered.shared[key] = model_access.custom_model_usable(name)
    return registered.shared[key]


def _usable_entry(registered: dict[str, Any], name: str) -> dict[str, Any] | None:
    """Return the registry's entry under *name*, unless it is a custom model kept from the caller.

    An entry with an ``endpoint`` is a custom model of the machine's
    owner.  To a guest of the machine it is not shared with
    (:func:`_may_use`) it reads as absent: the name is priced, sized and
    routed as if the registry did not hold it.

    Args:
        registered: The registry as the caller read it.
        name: The exact key.
    """
    entry = registered.get(name)
    if (
        entry is not None
        and _entry_str(entry, "endpoint")
        and not _may_use(registered, name)
    ):
        return None
    return entry


def _loaded_entry_withheld(model_name: str, registered: dict[str, Any]) -> bool:
    """Report whether the entry *model_name* was loaded with is one the caller may not read.

    The endpoint the loaded entry was built from
    (:attr:`ModelInfo.loaded_endpoint`) counts once the registry has
    dropped that model or states something else of it: the loaded entry
    holds the endpoint's prices and sizes until the next start.  While
    the registry states what it stated then (:func:`_statement`), the
    loaded entry is what the registry says of the name now: an entry
    whose endpoint the settings panel took away is no custom model any
    more, it is the owner's statement about the provider's model, for
    everybody at once, as it is after a restart.  An alias that was
    loaded as its base's is the base's no longer once the registry
    holds an entry of the alias itself, with an endpoint or without:
    the base's endpoint is not where a request for it goes, so that
    endpoint's prices are not what it costs.

    An entry that only the registry gave the name
    (:func:`_registry_alone`), with an endpoint or without, counts once
    the registry has dropped the name, for whoever is not given it:
    deleted, the name is to them what it is on an endpoint they are kept
    from, in its route as in its price, so the two cannot be told apart.

    Args:
        model_name: A model name.
        registered: The registry as the caller read it.
    """
    info = MODEL_INFO.get(model_name)
    if info is None:
        return False
    if _registry_alone(info) and model_name not in registered:
        return not _may_use(registered, model_name)
    if info.loaded_endpoint is None:
        return False
    key, stated = info.loaded_endpoint
    entry = registered.get(key)
    own = registered.get(model_name) if key != model_name else None
    return not _may_use(registered, key) and (
        entry is None
        or _statement(entry) != stated
        or own is not None
    )


def _endpoint_withheld(model_name: str, registered: dict[str, Any]) -> bool:
    """Report whether the caller is kept from an endpoint of the owner's that *model_name* is of.

    Asked each time the name is routed (:func:`custom_model_config`) or
    looked up (:func:`_callers_entry`), so the answer follows the
    registry and the shares as they are now, and the route and the
    prices of a name are decided alike.  Two endpoints count.  The one
    the registry runs the name on NOW (:func:`_registered_endpoint`):
    it alone decides while it stands under the very name, so an endpoint
    the owner shares under a name is that caller's, whatever the name
    was loaded as.  And the one its loaded entry was built from
    (:func:`_loaded_entry_withheld`): to a caller kept from the base's
    endpoint, an alias that was loaded as its base's is the provider's
    model until the next start once the registry states it without an
    endpoint.  A name the registry alone held and has dropped reads as
    on an endpoint to whoever is not given it (the same function).  On
    a machine of one user nobody is kept from anything.

    Args:
        model_name: A model name.
        registered: The registry as the caller read it.

    Returns:
        True when the caller may not use one of the two: the name is the
        model the catalog holds (:func:`_callers_entry`) and their
        request for it goes to the provider, or, where the catalog holds
        none, the name is what it is without the entry
        (:func:`_alias_base_endpoint`).
    """
    found = _registered_endpoint(model_name, registered)
    if found is not None:
        usable = _may_use(registered, found[0])
        if not usable or found[0] == model_name:
            return not usable
    return _loaded_entry_withheld(model_name, registered)


def _claude_entry_withheld(model_name: str, registered: dict[str, Any]) -> bool:
    """Report whether the caller reads another entry than the loaded one for a Bedrock name's model.

    The prices of a Bedrock profile are measured against the entry of
    the ``claude-*`` model behind it (:func:`_apply_bedrock_premium`),
    the one the table was loaded with.  A guest who does not read that
    entry (:func:`_callers_entry`: they are kept from an endpoint under
    the ``claude-*`` name, or the registry alone held the name and has
    dropped it) reads the profile as measured against the catalog's own.

    Args:
        model_name: A model name.
        registered: The registry as the caller read it.

    Returns:
        True for a ``bedrock/`` name of a Claude model whose loaded
        ``claude-*`` entry is not what the caller reads under that name.
    """
    claude = bedrock_claude_name(model_name, loaded=True)
    return claude is not None and _callers_entry(claude, registered) is not MODEL_INFO.get(claude)


_PER_1M_PRICE_FIELDS = (
    "input_price_per_1M",
    "output_price_per_1M",
    "cache_read_price_per_1M",
    "cache_write_price_per_1M",
    "cache_write_1h_price_per_1M",
    "audio_input_price_per_1M",
    "audio_output_price_per_1M",
    "image_output_price_per_1M",
)
"""Every per-1M-token price of an entry (JSON key and :class:`ModelInfo` attribute)."""


def _require_number(key: str, value: Any) -> None:
    """Raise unless *value* is a JSON number :func:`_is_price` accepts (a boolean is not).

    The same predicate applies to every price and to the context
    length: a negative price would bill a negative cost, an infinite
    one (``1e309``) or ``NaN`` a ``NaN`` cost, an integer beyond the
    float range (``10**400``) passes ``isinstance`` but raises
    ``OverflowError`` in the cache-price derivation
    (:func:`_normalize_entry`), which runs after the loader's
    try/except and would abort the whole catalog import, and a finite
    figure outside the price range overflows in that derivation or in
    :func:`calculate_cost` (see :data:`_MAX_PRICE`).

    Args:
        key: The entry field, named in the error.
        value: The field's value.

    Raises:
        TypeError: When *value* is not a number.
        ValueError: When it is negative, infinite, ``NaN`` or outside
            the price range.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{key} must be a number, got {value!r}")
    if not _is_price(value):
        raise ValueError(
            f"{key} must be a finite, non-negative number "
            f"(0 or {_MIN_PRICE:g} to {_MAX_PRICE:g}), got {value!r}"
        )


def _build_model_info_entry(entry: dict[str, Any]) -> ModelInfo:
    """Build a :class:`ModelInfo` from one JSON object.

    Recognised keys (all optional except ``context_length``,
    ``input_price_per_1M``, ``output_price_per_1M``):

    * ``fc`` — function-calling support (default ``True``).
    * ``emb`` — embedding model (default ``False``).
    * ``gen`` — generation support (default ``True``).
    * ``dec`` — decisions model (default ``False``): answers typed
      ``noul`` / ``choice`` / ``score`` questions through OpenRouter's
      ``/api/alpha/decisions`` endpoint and is built as
      :class:`~kiss.core.models.decisions_model.DecisionsModel` by the
      :func:`model` factory.  Such entries have ``gen``/``fc``/``emb``
      false, so they never appear in the agent model picker.
    * ``thinking`` — the reasoning effort level the adapters send for the
      entry unless ``model_config`` overrides it (default ``None``: none
      sent). On a base entry it is the highest accepted level capped at
      ``high``; the generated ``-{level}`` aliases carry the other levels.
    * ``cache_read_price_per_1M`` / ``cache_write_price_per_1M`` /
      ``cache_write_1h_price_per_1M`` — explicit cache pricing
      overrides (default ``None``; otherwise reconstructed from
      ``_apply_cache_pricing``).
    * ``prompt_tiers`` — long-prompt price tiers (default none); see
      :func:`_parse_prompt_tiers`.
    * ``comment`` — free-form annotation, ignored by the loader (kept so
      ``update_models.py`` can persist ``"NEW"`` markers).
    * ``extended_thinking`` — tri-state override for whether the
      Anthropic ``thinking`` request param (and the
      ``interleaved-thinking-2025-05-14`` beta header) is attached.
      ``True`` forces on, ``False`` forces off, ``None`` defers to the
      adapter's prefix heuristic.
    * ``adaptive_thinking`` — tri-state override for whether Anthropic
      thinking is requested with
      ``{"type": "adaptive", "display": "summarized"}`` (required by
      Claude 4.6+ / fable / sonnet-5 which reject ``"enabled"``; the
      explicit ``display: summarized`` is mandatory because the API
      default ``"omitted"`` returns empty signature-only thinking)
      instead of ``{"type": "enabled", "budget_tokens": ...}``.
      ``None`` defers to
      :func:`kiss.core.models.anthropic_model._uses_adaptive_thinking`.
    * ``use_responses_api`` — tri-state transport choice for
      OpenAI-compatible models.  ``True`` makes the :func:`model` factory
      build an ``OpenAICompatibleModel2`` (the ``/v1/responses`` v2
      transport, live-verified by ``scripts/update_responses_api_support``),
      ``False`` or ``None`` keeps the Chat Completions v1 transport.  A
      caller's ``model_config["use_responses_api"]`` always overrides it.

    The context length and every price must be finite, non-negative
    JSON numbers within the price range (an optional price may also be
    absent or ``null``): a string price would otherwise pass here and
    raise later in arithmetic, at import for the whole catalog or in
    every cost lookup of the entry, and a negative, infinite or
    out-of-range one would bill a negative or ``NaN`` cost or abort the
    catalog import (see :func:`_require_number`).  ``alias_of``, ``fallback``,
    ``openrouter_fallback`` and ``thinking`` must be strings (or absent or
    ``null``): :func:`_strip_thinking_alias` returns the first as a model
    name, at import for a ``-{level}`` key, :func:`get_fallback_model` the
    second and the third, and the adapters look the last up among their
    effort levels and send it.

    Raises:
        KeyError: When a required key is missing.
        TypeError: When the context length or a price is not a number,
            or ``alias_of``, ``fallback``, ``openrouter_fallback`` or
            ``thinking`` is not a string.
        ValueError: When one is negative, infinite, ``NaN`` or outside
            the price range.
    """
    for key in ("context_length", *_PER_1M_PRICE_FIELDS):
        if key in _CUSTOM_MODEL_DEFAULTS or entry.get(key) is not None:  # required, or given
            _require_number(key, entry[key])
    for key in ("alias_of", "fallback", "openrouter_fallback", "thinking"):
        if entry.get(key) is not None and not isinstance(entry[key], str):
            raise TypeError(f"{key} must be a string, got {entry[key]!r}")
    return ModelInfo(
        context_length=entry["context_length"],
        input_price_per_million=entry["input_price_per_1M"],
        output_price_per_million=entry["output_price_per_1M"],
        is_function_calling_supported=entry.get("fc", True),
        is_embedding_supported=entry.get("emb", False),
        is_generation_supported=entry.get("gen", True),
        cache_read_price_per_million=entry.get("cache_read_price_per_1M"),
        cache_write_price_per_million=entry.get("cache_write_price_per_1M"),
        cache_write_1h_price_per_million=entry.get("cache_write_1h_price_per_1M"),
        thinking=entry.get("thinking"),
        fallback=entry.get("fallback"),
        extended_thinking=entry.get("extended_thinking"),
        adaptive_thinking=entry.get("adaptive_thinking"),
        audio_input_price_per_million=entry.get("audio_input_price_per_1M"),
        audio_output_price_per_million=entry.get("audio_output_price_per_1M"),
        image_output_price_per_million=entry.get("image_output_price_per_1M"),
        alias_of=entry.get("alias_of"),
        use_responses_api=entry.get("use_responses_api"),
        is_decisions_supported=entry.get("dec", False),
        prompt_tiers=_parse_prompt_tiers(entry.get("prompt_tiers")),
        openrouter_fallback=entry.get("openrouter_fallback"),
    )


# Catalog prices a ``prompt_tiers`` entry may replace (USD per 1M tokens):
# all but the image output price, which no listing tiers.
PROMPT_TIER_PRICE_FIELDS = tuple(
    field for field in _PER_1M_PRICE_FIELDS if field != "image_output_price_per_1M"
)


# The range of a positive catalog price (USD per 1M tokens) and of a
# context length; zero is free.  Costs multiply and divide prices (a
# rule's multiple of the input price, the cached-audio rate ``audio *
# cache_read / input``), so a figure near either end of the float range
# overflows to ``inf`` there and every cost of the entry is ``NaN``
# (``0 tokens * inf``).  The catalog's own prices span 0.002 to 120.
_MIN_PRICE = 1e-12
_MAX_PRICE = 1e12


def _is_price(value: Any) -> bool:
    """Return True when *value* is a JSON number that is zero or within the price range."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    return value == 0 or _MIN_PRICE <= value <= _MAX_PRICE


def _parse_prompt_tiers(raw: Any) -> tuple[PromptTier, ...]:
    """Return the valid long-prompt price tiers of a catalog entry, in order.

    ``prompt_tiers`` mirrors OpenRouter's ``pricing.overrides``
    (imported by ``update_models.py``): a list of objects, each with an
    integer ``min_prompt_tokens`` and any of
    :data:`PROMPT_TIER_PRICE_FIELDS`.  A tier applies when a request's
    prompt is strictly longer than ``min_prompt_tokens``; when several
    apply, later tiers win per field, and a field no applying tier sets
    keeps the entry's own price.  A malformed tier (unknown key, missing
    or non-positive threshold, negative or non-numeric price) is skipped
    with a warning rather than failing the whole catalog, which is read
    at import time.

    Args:
        raw: The entry's ``prompt_tiers`` value (``None`` when absent).

    Returns:
        ``(min_prompt_tokens, {field: price})`` pairs in catalog order.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list):
        logger.warning("Ignoring non-list prompt_tiers %r", raw)
        return ()
    tiers: list[PromptTier] = []
    for tier in raw:
        threshold = tier.get("min_prompt_tokens") if isinstance(tier, dict) else None
        prices = (
            {k: v for k, v in tier.items() if k != "min_prompt_tokens"}
            if isinstance(tier, dict)
            else {}
        )
        if (
            not isinstance(threshold, int)
            or isinstance(threshold, bool)
            or threshold <= 0
            or not prices
            or any(k not in PROMPT_TIER_PRICE_FIELDS or not _is_price(v) for k, v in prices.items())
        ):
            logger.warning("Ignoring malformed prompt tier %r", tier)
            continue
        tiers.append((threshold, {k: float(v) for k, v in prices.items()}))
    return tuple(tiers)


_CATALOG_READ_ATTEMPTS = 5
_CATALOG_RETRY_SECONDS = 0.05


def _read_model_info_json(path: Path) -> dict[str, Any]:
    """Read a ``MODEL_INFO.json`` catalog, tolerating a concurrent rewrite.

    This runs at **import time** (``MODEL_INFO`` is a module-level
    constant), so an unguarded ``json.loads`` turns any transient
    unreadability into a raw ``JSONDecodeError`` traceback out of
    ``import kiss.core.models.model_info`` — the subagent or CLI process
    dies instead of running.  ``update_models.py`` now publishes the
    catalog atomically, but an external tool (a checkout, an editor, an
    older kiss) can still truncate it — or leave behind syntactically
    valid JSON that is not a table at all — so the read retries briefly
    and then fails with a message that names the file.  So does a named
    pipe at *path*, which a plain ``open`` would wait on for good.

    Args:
        path: The catalog file to read.

    Returns:
        The decoded catalog object.

    Raises:
        KISSError: When the catalog is still unreadable, unparseable or
            not a JSON object after :data:`_CATALOG_READ_ATTEMPTS`
            attempts.
    """
    last: Exception | None = None
    for attempt in range(_CATALOG_READ_ATTEMPTS):
        try:
            decoded = json.loads(
                read_bytes_waiting_for_writer(path, regular_only=True).decode("utf-8")
            )
            if not isinstance(decoded, dict):
                # `dict(None)` / `dict(42)` raise TypeError, which would
                # escape this handler and reach the importer unclassified.
                raise ValueError(f"expected a JSON object, got {type(decoded).__name__}")
            return decoded
        except (OSError, ValueError) as e:
            logger.debug("Exception caught", exc_info=True)
            last = e
            if attempt + 1 < _CATALOG_READ_ATTEMPTS:
                time.sleep(_CATALOG_RETRY_SECONDS)
    raise KISSError(f"Could not read the model catalog at {path}: {last}") from last


# Catalog fields a generated ``-{level}`` thinking alias shares with its
# base: an alias sends requests to the same provider model over the same
# transport, so it is billed at the base's prices and has the same
# context window and capabilities.
_ALIAS_MIRRORED_FIELDS = (
    "use_responses_api",
    "context_length",
    "fc",
    "emb",
    "gen",
    "dec",
    *_PER_1M_PRICE_FIELDS,
    "prompt_tiers",
)


def _sync_alias_transport_flags(raw: dict[str, Any], user_keys: set[str]) -> None:
    """Mirror a user-overridden base's shared catalog fields onto its aliases.

    Generated ``-{level}`` thinking aliases ship with a copy of their
    base's ``use_responses_api`` flag, context length, capability flags
    and prices.  When ``MY_MODELS.json`` overrides only the base entry,
    the bundled alias copies would otherwise keep the old values and
    silently bypass the user's transport choice, context window (what
    the agent budgets compaction on) and prices whenever an alias name
    is selected.
    Each field in :data:`_ALIAS_MIRRORED_FIELDS` is copied from the base,
    or removed from the alias when the base lacks it (so derived cache
    prices are recomputed from the base's input price).  Aliases the user
    overrode explicitly are left untouched (explicit wins).

    Args:
        raw: The merged catalog mapping, mutated in place.
        user_keys: Catalog keys that came from ``MY_MODELS.json``.
    """
    for name, entry in raw.items():
        if name in user_keys or not isinstance(entry, dict):
            continue
        base_name = entry.get("alias_of")
        if not base_name or base_name not in user_keys:
            continue
        base = raw.get(base_name)
        if not isinstance(base, dict):
            continue
        for field in _ALIAS_MIRRORED_FIELDS:
            if base.get(field) is None:
                entry.pop(field, None)
            else:
                entry[field] = base[field]


def _catalog_under_registry(raw: dict[str, Any], user_keys: set[str]) -> dict[str, ModelInfo]:
    """Return the catalog's own entries of the names the registry overrides.

    A ``MY_MODELS.json`` entry under the name of a catalog model replaces
    that model's entry, and the prices of each generated alias of it
    without a registry entry of its own
    (:func:`_sync_alias_transport_flags`).  Where the entry has an
    ``endpoint``, those are the endpoint's prices; a caller the endpoint
    is withheld from (:func:`custom_model_config`) reaches the provider
    the name routes to instead, which charges what the catalog says: the
    entries returned here, read before the merge replaces them.

    Args:
        raw: The catalog as read, before the registry is merged into it.
        user_keys: The registry keys the merge applies.

    Returns:
        The catalog's own entry by model name.  A catalog value that is
        no entry, or one that cannot be built, is left out: the registry
        entry rescued the name, and there is nothing else to bill it by.
    """
    found: dict[str, ModelInfo] = {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        base = entry.get("alias_of")
        if name not in user_keys and not (isinstance(base, str) and base in user_keys):
            continue
        try:
            found[name] = _build_model_info_entry(entry)
        except (KeyError, TypeError, ValueError):
            continue
    return found


def _catalog_with_stated_aliases(
    raw: dict[str, Any], user_entries: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Return the catalog that a caller kept from the registry's endpoints is billed by.

    The catalog as read, but for a generated alias that the registry
    gives an endpoint of its own while it states the alias's base without
    one.  What the registry states of a provider's model without an
    endpoint is the machine's, for everybody, and on a machine without
    that endpoint it is mirrored onto the alias
    (:func:`_sync_alias_transport_flags`).  So it is here: a caller kept
    from the alias's endpoint reads the alias as that machine does, not
    at the catalog's prices beside a base at the stated ones.

    Args:
        raw: The catalog as read, before the registry is merged into it.
        user_entries: The registry entries the merge applies.

    Returns:
        What :func:`_catalog_under_registry` reads the catalog's own
        entries from.  The entries of *raw* are not changed.
    """
    stated = {
        key: entry for key, entry in user_entries.items() if not _entry_str(entry, "endpoint")
    }
    # Only an alias is mirrored onto.  A catalog value under such a name that
    # is no alias entry (no table, a marker that is no name) is not read here:
    # the registry entry rescues the name (see _catalog_under_registry).
    on_endpoints = {
        name: dict(entry)
        for name, entry in raw.items()
        if name in user_entries
        and name not in stated
        and isinstance(entry, dict)
        and isinstance(entry.get("alias_of"), str)
    }
    mirrored = {**on_endpoints, **stated}
    _sync_alias_transport_flags(mirrored, set(stated))
    return {**raw, **{name: mirrored[name] for name in on_endpoints}}


def _loaded_endpoints(
    raw: dict[str, Any], registered: dict[str, dict[str, Any]]
) -> dict[str, tuple[str, dict[str, Any]]]:
    """Return the custom model of the registry that shapes each entry the table loads.

    A registry entry with an ``endpoint`` (a custom model) is the loaded
    entry of its own name and, mirrored by
    :func:`_sync_alias_transport_flags`, of each generated alias of it
    that the registry has no entry for.  The loaded entry keeps that
    model's prices and sizes until the next start, whatever the registry
    holds by then: :func:`_endpoint_withheld` tells by what is returned
    here whether they are still what the registry states.

    Args:
        raw: The catalog with the registry merged into it.
        registered: The registry entries the merge applied, as read.

    Returns:
        Name to its :attr:`ModelInfo.loaded_endpoint`, for the names a
        custom model shapes.
    """
    shaped: dict[str, tuple[str, dict[str, Any]]] = {}
    for name, entry in raw.items():
        key = name if name in registered else entry.get("alias_of")
        if isinstance(key, str) and key in registered and _entry_str(registered[key], "endpoint"):
            shaped[name] = (key, _statement(registered[key]))
    return shaped


def _load_model_info() -> dict[str, ModelInfo]:
    """Load ``MODEL_INFO`` from JSON, applying cache-pricing defaults.

    The catalog file is chosen by :func:`_select_catalog_path`:
    ``KISS_MODEL_INFO_PATH`` (when set and existing), else the
    user-local ``~/.kiss/MODEL_INFO.json`` on installed copies, else the
    bundled :data:`PACKAGE_MODEL_INFO_PATH`.  A non-bundled catalog that
    turns out unreadable, corrupt, or schema-invalid (valid JSON whose
    entries lack required fields) falls back to the bundled one so a
    damaged user copy can never brick every KISS process at import time.
    ``~/.kiss/MY_MODELS.json`` (auto-seeded on first read) is then
    merged on top: matching keys override the catalog entry, and
    brand-new keys are added.  Generated thinking aliases of a
    user-overridden base then re-mirror the base's ``use_responses_api``
    flag and prices (see :func:`_sync_alias_transport_flags`).
    """
    catalog_path = _select_catalog_path(
        os.environ.get("KISS_MODEL_INFO_PATH", "").strip(),
        _is_installed_package(),
        user_model_info_path(),
        PACKAGE_MODEL_INFO_PATH,
    )
    try:
        return _load_catalog_file(catalog_path)
    except (KISSError, KeyError, TypeError, ValueError):
        if catalog_path == PACKAGE_MODEL_INFO_PATH:
            raise
        logger.warning(
            "Model catalog %s is unreadable or invalid; falling back to the bundled %s",
            catalog_path,
            PACKAGE_MODEL_INFO_PATH,
            exc_info=True,
        )
        return _load_catalog_file(PACKAGE_MODEL_INFO_PATH)


def _alias_override(
    entry: dict[str, Any], alias_of: object, thinking: object
) -> dict[str, Any]:
    """Return the registry *entry* of a name the catalog lists as an alias, as the table loads it.

    An override of a generated thinking alias (``gpt-5.6-sol-xhigh``
    with its own endpoint) stays an alias at the alias's level: its
    endpoint knows the base model id only (see
    :func:`_strip_thinking_alias`), and the settings panel writes the
    override without the marker (older panels also without the
    ``thinking`` level).

    Args:
        entry: The registry's entry under the name.
        alias_of: The base the catalog lists the name as an alias of, if any.
        thinking: The level the catalog lists the alias at.
    """
    if alias_of and not entry.get("alias_of"):
        return {"thinking": thinking, **entry, "alias_of": alias_of}
    return entry


def _load_catalog_file(catalog_path: Path) -> dict[str, ModelInfo]:
    """Read *catalog_path*, merge ``MY_MODELS.json``, and build the table.

    Args:
        catalog_path: The ``MODEL_INFO.json`` file to load.

    Returns:
        The complete name → :class:`ModelInfo` mapping.

    A ``MY_MODELS.json`` entry that does not conform to the schema is
    skipped with a warning *before* the merge, so it neither replaces
    the bundled entry of the same name nor (through
    :func:`_sync_alias_transport_flags`) strips the prices of that
    entry's thinking aliases.  Only a hand-edited or foreign-written
    registry can hold such an entry (the settings panel seeds
    :data:`_CUSTOM_MODEL_DEFAULTS`), and the hot-add path
    :func:`_lookup_model_info` already treats it as "unknown model".

    Raises:
        KISSError: When the catalog is unreadable or not a JSON object.
        KeyError, TypeError, ValueError: When a *catalog*
            entry does not conform to the catalog schema (e.g. a required
            field is missing or has the wrong type).
    """
    raw = _read_model_info_json(catalog_path)
    user_entries = _read_my_models()
    as_read = dict(user_entries)  # the loop below completes the entry of an alias
    built: dict[str, ModelInfo] = {}
    for name in list(user_entries):
        # The catalog value is validated only when built below: a user
        # entry may shadow a malformed one (a list, a string), which must
        # not abort the import that a valid user entry would rescue.
        catalog_entry = raw.get(name)
        if not isinstance(catalog_entry, dict):
            catalog_entry = {}
        user_entries[name] = _alias_override(
            user_entries[name], catalog_entry.get("alias_of"), catalog_entry.get("thinking")
        )
        try:
            built[name] = _build_model_info_entry(user_entries[name])
        except (KeyError, TypeError, ValueError):
            logger.warning("Ignoring malformed MY_MODELS.json entry %r", name, exc_info=True)
            del user_entries[name]
        else:
            if name not in raw:
                built[name].registry_entry = user_entries[name]
    catalog_own = _catalog_under_registry(
        _catalog_with_stated_aliases(raw, user_entries), set(user_entries)
    )
    for name, info in built.items():
        info.rescued = name in raw and name not in catalog_own
    raw.update(user_entries)
    # Mutates only non-user aliases, so the user entries built above stay current.
    _sync_alias_transport_flags(raw, set(user_entries))
    table = {
        name: built[name] if name in built else _build_model_info_entry(entry)
        for name, entry in raw.items()
    }
    for name, own in catalog_own.items():
        table[name].catalog_own = own
    endpoints = _loaded_endpoints(raw, {key: as_read[key] for key in user_entries})
    for name, shaped_by in endpoints.items():
        table[name].loaded_endpoint = shaped_by
    return table


_OPENAI_PREFIXES = ("gpt", "text-embedding", "o1", "o3", "o4", "codex", "computer-use")


@dataclass(frozen=True)
class OpenAICompatibleProvider:
    """A factory-routed OpenAI-compatible Chat Completions vendor endpoint.

    This registry entry is the single source of truth for everything the
    framework needs to know about a vendor: how model names route to it,
    which credentials it uses, and — critically — its verified protocol
    capabilities, so transport decisions (e.g. whether ``tools`` +
    ``reasoning_effort`` survive on the same Chat Completions request) are
    config-driven instead of hardcoded host allowlists scattered around the
    code base.

    Attributes:
        name: Short unique vendor id (e.g. ``"openrouter"``).
        label: Human-readable provider name shown in the model picker and
            the history badges (e.g. ``"OpenRouter"``).  Kept here so the
            UI label is derived from the registry rather than restated in
            a hand-written table next to it.
        host: Unique host substring used to look up capabilities from a
            model's ``base_url`` (substring match, so tests can point at a
            local capture server whose URL embeds the host as a path
            segment).
        base_url: The vendor's OpenAI-compatible API root used by the
            ``model()`` factory.
        prefixes: Model-name prefixes that route to this vendor.
        excludes: Model-name prefixes that must NOT route here even though
            they match ``prefixes`` (they are handled by later, non-OpenAI
            branches of the factory).
        api_key_name: Attribute name on ``config.DEFAULT_CONFIG`` holding
            the vendor's API key.
        tools_accept_reasoning_effort: Whether the vendor's Chat Completions
            endpoint accepts ``tools`` + ``reasoning_effort`` on the same
            request. ``True`` = verified live to accept (effort is kept),
            ``False`` = verified live to reject (effort is stripped from
            tool-bearing requests), ``None`` = unverified — the transport
            keeps the effort optimistically and learns the verdict from the
            vendor's actual response at runtime (adaptive probe).
        delegate_tools_to_responses: Whether tool-bearing requests carrying
            ``reasoning_effort`` should be transported via the vendor's
            ``/v1/responses`` endpoint instead of Chat Completions.
        responses_item_id_prefixes: ``(item type, id prefix)`` pairs the
            vendor's ``/v1/responses`` endpoint enforces on replayed input
            items (verified live for OpenAI: ``Invalid 'input[N].id':
            ... Expected an ID that begins with 'fc'``).  An item without
            its prefix was issued by another vendor before a model
            hand-off: a ``reasoning`` item is dropped, since only the
            vendor that issued it can replay it, and any other item loses
            its ``id``.  Empty = the vendor accepts foreign ids.
    """

    name: str
    label: str
    host: str
    base_url: str
    prefixes: tuple[str, ...]
    excludes: tuple[str, ...]
    api_key_name: str
    tools_accept_reasoning_effort: bool | None
    delegate_tools_to_responses: bool
    responses_item_id_prefixes: tuple[tuple[str, str], ...] = ()


OPENAI_COMPATIBLE_PROVIDERS: tuple[OpenAICompatibleProvider, ...] = (
    OpenAICompatibleProvider(
        name="openrouter",
        label="OpenRouter",
        host="openrouter.ai",
        base_url="https://openrouter.ai/api/v1",
        prefixes=("openrouter/",),
        excludes=(),
        api_key_name="OPENROUTER_API_KEY",
        tools_accept_reasoning_effort=True,
        delegate_tools_to_responses=False,
    ),
    OpenAICompatibleProvider(
        name="openai",
        label="OpenAI",
        host="api.openai.com",
        base_url="https://api.openai.com/v1",
        prefixes=_OPENAI_PREFIXES,
        excludes=("codex/",),
        api_key_name="OPENAI_API_KEY",
        tools_accept_reasoning_effort=False,
        delegate_tools_to_responses=True,
        responses_item_id_prefixes=(
            ("reasoning", "rs"),
            ("function_call", "fc"),
            ("message", "msg"),
        ),
    ),
)


def openai_compatible_provider_for_base_url(
    base_url: str,
) -> OpenAICompatibleProvider | None:
    """Return the registered vendor whose host appears in *base_url*.

    Substring matching (rather than exact URL equality) lets wire tests
    point a model at a local capture server whose URL embeds the vendor
    host as a path segment, and tolerates trailing slashes or versioned
    path variants.  Host names are case-insensitive, so the match is too.

    Args:
        base_url: The model's API root URL.

    Returns:
        The matching :class:`OpenAICompatibleProvider`, or None when the
        endpoint is unknown (custom gateway).
    """
    url = base_url.lower()
    for provider in OPENAI_COMPATIBLE_PROVIDERS:
        if provider.host in url:
            return provider
    return None


_NATIVE_PROVIDERS: tuple[tuple[str, str, str | None], ...] = (
    ("cc/", "Claude Code CLI", None),
    ("codex/", "Codex CLI", None),
    ("claude-", "Anthropic", "ANTHROPIC_API_KEY"),
    ("bedrock/", "Bedrock", None),
    ("gemini-", "Gemini", "GEMINI_API_KEY"),
)
"""Providers that are not OpenAI-compatible, as ``(prefix, label, key)``.

The counterpart of :data:`OPENAI_COMPATIBLE_PROVIDERS` for the five
vendors the :func:`model` factory routes with their own SDK or CLI.  A
``None`` key means the credential is not a single API key: a local
executable for the CLIs, the AWS credentials of
:func:`bedrock_credentials_configured` for Bedrock.  Together the two
tables are the complete routing table: :func:`model` dispatches and
:func:`get_model_provider` labels by this one through
:func:`_native_provider`.
"""


def _native_provider(model_name: str) -> str | None:
    """Return the label of the :data:`_NATIVE_PROVIDERS` row that routes *model_name*.

    Args:
        model_name: A model name without a harbor-style provider prefix.

    Returns:
        The provider label (e.g. ``"Gemini"``), or ``None`` when no
        native prefix matches.
    """
    for prefix, label, _api_key_name in _NATIVE_PROVIDERS:
        if model_name.startswith(prefix):
            return label
    return None


def bedrock_credentials_configured() -> bool:
    """Whether Amazon Bedrock credentials are available.

    Either a bearer token (``AWS_BEARER_TOKEN_BEDROCK``) or an access key
    pair (``AWS_ACCESS_KEY_ID`` + ``AWS_SECRET_ACCESS_KEY``) configures
    Bedrock directly.  Otherwise the ``AnthropicBedrock`` client signs
    with boto3's default credential chain at request time, so a chain
    source found by :func:`_ambient_aws_credentials_configured` (a
    web-identity token as on EKS/IRSA, ECS container credentials, a
    profile in the shared ``~/.aws`` files, ...) counts too.  Only the
    EC2 instance-metadata source goes undetected: its probe is a network
    round-trip per call.  The chain is the machine's: it counts for a
    guest of the machine only where the owner shared Bedrock with them
    (:func:`kiss.core.model_access.machine_credentials_usable`).

    Returns:
        True when one of the credential forms is available.
    """
    keys = config_module.DEFAULT_CONFIG
    return (
        bool(keys.AWS_BEARER_TOKEN_BEDROCK)
        or bool(keys.AWS_ACCESS_KEY_ID and keys.AWS_SECRET_ACCESS_KEY)
        or (
            model_access.machine_credentials_usable("bedrock")
            and _ambient_aws_credentials_configured()
        )
    )


_AWS_LOCAL_CREDENTIAL_METHODS = frozenset(
    {"env", "shared-credentials-file", "config-file", "ec2-credentials-file", "boto-config"}
)
"""botocore credential providers (by ``METHOD``) whose ``load()`` only reads
the environment and local files: no process is spawned and no network
request is made, so the model picker may call them on every render."""

_AWS_PROFILE_PROVIDER_KEYS: dict[str, tuple[str, ...]] = {
    "assume-role": ("role_arn",),
    "sso": ("sso_account_id", "sso_role_name"),
    "custom-process": ("credential_process",),
    "login": ("login_session",),
}
"""Profile keys that switch on botocore's profile-based network/process
providers (by ``METHOD``): the keys each provider's ``load()`` tests
before it runs a process or calls STS/SSO.  Only that gate is checked
here; a profile the gate admits but that is otherwise incomplete fails
at request time with botocore's own error instead of hiding the models."""


def _aws_web_identity_setting(profile: dict[str, Any], key: str, env_var: str) -> str | None:
    """Return a web-identity setting the way botocore resolves it.

    The environment wins when the variable is set at all (an exported
    empty value counts as set), then the selected profile.

    Args:
        profile: The selected profile's configuration.
        key: The profile key (``web_identity_token_file``, ``role_arn``).
        env_var: The environment variable that overrides it.

    Returns:
        The setting's value, or None when neither source has it.
    """
    if env_var in os.environ:
        return os.environ[env_var]
    value = profile.get(key)
    return None if value is None else str(value)


def _aws_provider_outcome(provider: Any, profile: dict[str, Any]) -> bool | None:
    """What boto3's credential chain does when it reaches *provider*.

    Args:
        provider: One of the resolver's providers, in chain order.
        profile: The selected profile's configuration.

    Returns:
        True when the provider yields credentials, False when the chain
        aborts there (botocore raises for a malformed source, or for a
        web-identity token without a role ARN), None when the chain moves
        on to the next provider.
    """
    method = provider.METHOD
    if method in _AWS_LOCAL_CREDENTIAL_METHODS:
        try:
            return True if provider.load() else None
        except Exception:
            # botocore raises PartialCredentialsError, ConfigParseError,
            # KeyError (a half-written legacy file) or a date ParserError
            # (AWS_CREDENTIAL_EXPIRATION) here; the client hits the same.
            return False
    if method == "container-role":
        # The endpoint itself is not validated (botocore only allows a
        # few hosts): a bad value fails at request time with its error.
        return (
            True
            if os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
            or os.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI")
            else None
        )
    if method == "assume-role-with-web-identity":
        token_file = _aws_web_identity_setting(
            profile, "web_identity_token_file", "AWS_WEB_IDENTITY_TOKEN_FILE"
        )
        if not token_file:
            return None
        role_arn = _aws_web_identity_setting(profile, "role_arn", "AWS_ROLE_ARN")
        return bool(role_arn) and Path(token_file).is_file()
    if method == "assume-role" and "web_identity_token_file" in profile:
        return None  # botocore leaves that profile to the web-identity provider
    keys = _AWS_PROFILE_PROVIDER_KEYS.get(method, ())
    # ``iam-role`` (EC2 instance metadata) has no keys: never probed.
    return True if any(key in profile for key in keys) else None


_AWS_RACY_WINDOW_NS = 3_000_000_000
"""A credential chain is kept for reuse only when the files it was built
from were last changed at least this long before they were read.  A file
changed again within one tick of its timestamps (2 seconds on FAT, a
timer tick on an older Linux) may keep its size and times; a younger
file is read again by every call until it has settled."""

_AwsFileReading = tuple[int, int, int, int, int, int] | None


@dataclass(frozen=True)
class _AwsChain:
    """What botocore built for the default credential chain, with all it built it from.

    Attributes:
        mapping: ``os.environ`` itself: the providers read the mapping
            they were built with.
        environ: The variables of that mapping then.
        files: The readings (:func:`_aws_file_reading`) of the shared
            config and credentials files then, by the path botocore's
            configuration names each by.
        built: The selected profile and the providers, in chain order;
            ``None`` for a configuration botocore refuses.
    """

    mapping: Any
    environ: dict[str, str]
    files: dict[str, _AwsFileReading]
    built: tuple[dict[str, Any], list[Any]] | None


_aws_chain: _AwsChain | None = None
"""The credential chain :func:`_aws_credential_chain` built last, if its
files had settled (:data:`_AWS_RACY_WINDOW_NS`)."""


def _aws_file_reading(path: str) -> _AwsFileReading:
    """Return what tells the content of the AWS file *path* from any other, without reading it.

    The path is expanded as botocore expands the path of an INI file
    (variables, then ``~``).  An edit changes the size or the times (the
    change time cannot be set by a program; Windows keeps none, so an
    edit there that leaves the size and puts the modification time back
    is not told), a replacement the inode.
    The file is opened for the reading, as botocore opens it to read
    it: a network file system answers for an open file with what the
    server has now, and for a path with what it remembers of it.

    Args:
        path: The path as botocore's configuration names it.

    Returns:
        The file's type and permissions, device, inode, size,
        modification time and change time; ``None`` when nothing can be
        opened there, where botocore reads no setting either.
    """
    try:
        # A pipe put there must not hold the model list until it is written to.
        fd = os.open(
            os.path.expanduser(os.path.expandvars(path)),
            os.O_RDONLY | getattr(os, "O_NONBLOCK", 0),
        )
    except OSError:
        return None
    try:
        status = os.fstat(fd)
    finally:
        os.close(fd)
    return (
        status.st_mode,
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


def _aws_credential_chain() -> tuple[dict[str, Any], list[Any]] | None:
    """Return the selected profile and the providers of boto3's default credential chain.

    botocore builds the chain exactly as the ``AnthropicBedrock`` client
    will see it (profile selection through ``AWS_PROFILE``, the
    ``AWS_SHARED_CREDENTIALS_FILE``/``AWS_CONFIG_FILE`` overrides, its
    own INI parsing).  The session is built without botocore's handlers
    for API calls (over a hundred registrations, most of what a session
    costs to build): none of them runs unless a client makes a request,
    and none is made here.

    Building the chain is most of what a Bedrock check costs, and every
    model list asks for one.  What botocore builds depends on the
    process environment and on the shared config and credentials files
    alone, so the chain built last is returned while the environment is
    the same, variable by variable, and both files read the same
    (:func:`_aws_file_reading`).  It is built again once either
    differs, and by every call while one of the files is too young for
    its reading to tell a second change (:data:`_AWS_RACY_WINDOW_NS`).
    The environment and the readings are taken before botocore reads
    either, so what changes while the chain is built differs from them
    at the next call; a chain built while the environment changed is
    not kept, so a variable set back later does not meet it again.

    Returns:
        ``(profile, providers)``, the providers in chain order; ``None``
        when the configuration is unusable (a missing ``AWS_PROFILE``
        profile, an unparsable file).
    """
    global _aws_chain
    import botocore.credentials
    import botocore.exceptions
    import botocore.session

    environ = dict(os.environ)
    kept = _aws_chain
    if (
        kept is not None
        and kept.mapping is os.environ
        and kept.environ == environ
        and all(_aws_file_reading(path) == reading for path, reading in kept.files.items())
    ):
        return kept.built
    session = botocore.session.Session(include_builtin_handlers=False)
    settled = time.time_ns() - _AWS_RACY_WINDOW_NS
    # Each of the two names has a default, so each is a path (botocore's types do not say).
    files = {
        path: _aws_file_reading(path)
        for path in (
            str(session.get_config_variable("config_file")),
            str(session.get_config_variable("credentials_file")),
        )
    }
    built: tuple[dict[str, Any], list[Any]] | None
    try:
        built = (
            session.get_scoped_config(),
            botocore.credentials.create_credential_resolver(session).providers,
        )
    except botocore.exceptions.BotoCoreError:  # ProfileNotFound, ConfigParseError
        built = None
    if dict(os.environ) == environ and all(
        reading is None or max(reading[4:]) < settled for reading in files.values()
    ):
        _aws_chain = _AwsChain(os.environ, environ, files, built)
    return built


def _ambient_aws_credentials_configured() -> bool:
    """Whether boto3's default credential chain has a usable source.

    The providers of the chain (:func:`_aws_credential_chain`) are
    walked in its order, stopping where the chain would: the ones that
    only read files or the environment are asked to load, which they do
    from the files as they are now; the network ones are judged by their
    configuration alone (see :func:`_aws_provider_outcome`).  The EC2
    instance-metadata provider is skipped: it costs a network round-trip
    per picker render.

    Returns:
        True when a non-network credential source is present; False when
        none is, or when the configuration is unusable (a missing
        ``AWS_PROFILE`` profile, a half-set key pair, an unparsable file).
    """
    chain = _aws_credential_chain()
    if chain is None:
        return False
    profile, providers = chain
    for provider in providers:
        outcome = _aws_provider_outcome(provider, profile)
        if outcome is not None:
            return outcome
    return False


def _match_openai_compatible_provider(
    model_name: str,
) -> OpenAICompatibleProvider | None:
    """Return the registered vendor that *model_name* routes to, if any.

    Args:
        model_name: Model name after provider-prefix stripping.

    Returns:
        The matching :class:`OpenAICompatibleProvider`, or None when the
        name is handled by a non-OpenAI-compatible factory branch.
    """
    for provider in OPENAI_COMPATIBLE_PROVIDERS:
        if model_name.startswith(provider.prefixes) and not model_name.startswith(
            provider.excludes
        ):
            return provider
    return None


def _load_model_class(class_name: str, error_message: str) -> Any:
    """Return a lazily-imported model class from :mod:`kiss.core.models`.

    The underlying :class:`ImportError` is chained onto the
    :class:`KISSError` and quoted in its message, because it is not
    always "the SDK is absent": an ``ImportError`` raised from *inside*
    an installed SDK (the missing-``brotli`` regression made ``urllib3``
    do exactly that) would otherwise be reported as a package the user
    has already installed, with the real traceback discarded.

    Args:
        class_name: Class attribute name (e.g. ``"GeminiModel"``).
        error_message: KISSError message raised when the class failed to import.

    Returns:
        The model class.

    Raises:
        KISSError: If the class (or its SDK) could not be imported.
    """
    import kiss.core.models as models

    try:
        return getattr(models, class_name)
    except ImportError as e:
        raise KISSError(f"{error_message} (import failed: {e})") from e


def _openai_compatible(
    model_name: str,
    base_url: str,
    api_key: str,
    model_config: dict[str, Any] | None,
    token_callback: TokenCallback | None,
    thinking_callback: ThinkingCallback | None = None,
    use_responses_api: bool = False,
    registered: dict[str, Any] | None = None,
) -> Model:
    """Build the OpenAI-compatible adapter for one factory-routed model.

    Args:
        model_name: The model id (possibly carrying an ``openrouter/`` prefix).
        base_url: The vendor's OpenAI-compatible API root.
        api_key: Bearer token for the endpoint.
        model_config: Optional model parameters, forwarded verbatim.
        token_callback: Called with each streamed text token.
        thinking_callback: Called when a thinking block starts/ends.
        use_responses_api: When True, build ``OpenAICompatibleModel2`` — the
            v2 transport that sends every request to ``/v1/responses`` —
            instead of the Chat Completions v1 adapter.
        registered: The registry as :func:`model` read it: the adapter
            takes the id it sends and its default effort from that reading.

    Returns:
        The constructed model adapter.

    Raises:
        KISSError: If the OpenAI SDK is not installed.
    """
    cls = _load_model_class(
        "OpenAICompatibleModel2" if use_responses_api else "OpenAICompatibleModel",
        "OpenAI SDK not installed. Install 'openai' to use this model.",
    )
    return cls(  # type: ignore[no-any-return]
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        model_config=model_config,
        token_callback=token_callback,
        thinking_callback=thinking_callback,
        registered=registered,
    )


def _decisions_model(
    model_name: str,
    model_config: dict[str, Any] | None,
    token_callback: TokenCallback | None,
    thinking_callback: ThinkingCallback | None,
) -> Model:
    """Build the OpenRouter decisions adapter for a ``"dec": true`` catalog entry.

    ``model_config["base_url"]`` (the API root; requests go to
    ``{base_url}/alpha/decisions``) and ``model_config["api_key"]`` override
    the OpenRouter defaults, mirroring the override contract of the
    OpenAI-compatible branch; both keys are consumed here and not forwarded.

    Args:
        model_name: The catalog name (``openrouter/~typesafe/jev-latest``).
        model_config: Optional settings; see
            :class:`~kiss.core.models.decisions_model.DecisionsModel`.
        token_callback: Called with the JSON answers text by ``generate()``.
        thinking_callback: Accepted for interface parity.

    Returns:
        The constructed :class:`~kiss.core.models.decisions_model.DecisionsModel`.
    """
    from kiss.core.models.decisions_model import OPENROUTER_DECISIONS_BASE_URL, DecisionsModel

    config = dict(model_config or {})
    base_url = config.pop("base_url", OPENROUTER_DECISIONS_BASE_URL)
    # A key-less override of the endpoint gets the key of THAT host
    # (or the placeholder), never the OpenRouter key by default.
    api_key = config.pop("api_key", "") or (
        config_module.DEFAULT_CONFIG.OPENROUTER_API_KEY
        if base_url == OPENROUTER_DECISIONS_BASE_URL
        else _endpoint_api_key(base_url)
    )
    return DecisionsModel(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        model_config=config or None,
        token_callback=token_callback,
        thinking_callback=thinking_callback,
    )


MODEL_INFO: dict[str, ModelInfo] = _load_model_info()

_ANTHROPIC_OPENROUTER_PREFIXES = ("openrouter/anthropic/", "openrouter/~anthropic/")
_ANTHROPIC_CACHE_PREFIXES = ("claude-", "bedrock/") + _ANTHROPIC_OPENROUTER_PREFIXES
# Anthropic bills cache hits at 0.1x the base input price, except on the
# families below: Fable 5.2 / Mythos 5.2 read at 0.025x ($0.20/MTok on an
# $8 base), Fable 5.1 / Mythos 5.1 at 0.025x ($0.25/MTok on a $10 base),
# Opus 5.5 / 5.6 at 0.05x ($0.20/MTok on a $4 base) and Sonnet 5.5 / 5.6
# at 0.05x ($0.10/MTok on a $2 base).  Fable 5 / Opus 5 / Sonnet 5
# (without the .5 or .1) are plain 0.1x models, so the prefixes carry the
# minor version: https://platform.claude.com/docs/en/about-claude/pricing
_ANTHROPIC_CACHE_READ_MULTIPLIERS = (
    (
        (
            "claude-fable-5-1",
            "claude-fable-5.1",
            "claude-mythos-5-1",
            "claude-mythos-5.1",
            "claude-fable-5-2",
            "claude-fable-5.2",
            "claude-mythos-5-2",
            "claude-mythos-5.2",
        ),
        0.025,
    ),
    (
        (
            "claude-opus-5-5",
            "claude-opus-5.5",
            "claude-sonnet-5-5",
            "claude-sonnet-5.5",
            "claude-opus-5-6",
            "claude-opus-5.6",
            "claude-sonnet-5-6",
            "claude-sonnet-5.6",
        ),
        0.05,
    ),
)
# Claude Haiku 5.5 is priced by prompt length: prompts over 100K tokens
# (input + cache read + cache write) bill the whole request at 5x every rate
# ($0.10/$0.50 -> $0.50/$2.50; 5m write $0.125 -> $0.625; 1h write $0.20 ->
# $1; read $0.01 -> $0.05):
# https://platform.claude.com/docs/en/models/haiku-5-5/overview
# Every other Claude model bills long prompts at its standard rates.  Claude
# Sonnet 4.5 had a tier above 200K tokens (2x input and cache, 1.5x output)
# while OpenRouter's ``anthropic/claude-sonnet-4.5`` listing published it
# (``min_prompt_tokens: 200000`` override); on 2026-12-12 the listing is flat,
# AWS lists no "Long Context" row for the model and Amazon Bedrock, the one
# endpoint OpenRouter serves it from, rejects a prompt over 200K tokens.  A
# listing that publishes such a tier states it in the entry's ``prompt_tiers``.
_ANTHROPIC_LONG_CONTEXT_FAMILIES = (
    "claude-haiku-5-5",
    "claude-haiku-5.5",
    "claude-haiku-latest",
)
_OPENAI_OPENROUTER_PREFIXES = ("openrouter/openai/", "openrouter/~openai/")
_GOOGLE_OPENROUTER_PREFIXES = ("openrouter/google/", "openrouter/~google/")

_XHIGH_SUFFIX = "-xhigh"

_LEVEL_ALIAS_SUFFIXES = ("-max", "-high", "-medium", "-low")

_CLAUDE_ROUTE_PREFIXES = ("cc/",) + _ANTHROPIC_OPENROUTER_PREFIXES


def _claude_suffix_level(model_name: str) -> str:
    """Return the effort level the Claude 5+ model name *model_name* ends in, ``""`` for none.

    Read off the name alone (a direct ``claude-*`` id, its ``cc/`` or
    ``openrouter/anthropic/`` route, or a ``bedrock/`` Claude id);
    whether an entry makes the name a model id of its own is
    :func:`claude_alias_level`'s to say.
    """
    from kiss.core.models.anthropic_model import _parse_claude_version

    split = _split_bedrock_name(model_name)
    if split is not None:
        base, level = split[1], split[2][1:]
    else:
        bare = model_name
        for prefix in _CLAUDE_ROUTE_PREFIXES:
            bare = bare.removeprefix(prefix)
        level = next(
            (s[1:] for s in (_XHIGH_SUFFIX, *_LEVEL_ALIAS_SUFFIXES) if bare.endswith(s)), ""
        )
        base = bare[: -len(level) - 1] if level else bare
    version = _parse_claude_version(base.replace(".", "-"))
    return level if version is not None and version[1] >= 5 else ""


def claude_alias_level(
    model_name: str, registered: dict[str, Any] | None = None, loaded: bool = False
) -> str:
    """Return the effort level the ``-{level}`` suffix of a Claude 5+ model name names.

    No Claude model id ends in an effort level, and every Claude model
    from generation 5 on accepts all five levels, so on such a name (a
    direct ``claude-*`` id, its ``cc/`` or ``openrouter/anthropic/``
    route, or a ``bedrock/`` Claude id) the suffix is a KISS effort
    alias, listed in the catalog or not: a new Claude model, or a
    machine whose catalog predates the model's aliases, still runs
    ``claude-opus-5-7-high`` as ``claude-opus-5-7`` at effort ``high``.
    Older models have partial ladders and are all in the catalog, which
    lists exactly the aliases they accept; a name registered as a model
    id of its own (one :func:`_strip_thinking_alias` leaves as it is)
    is no alias either.

    Args:
        model_name: A model name, with or without a route prefix.
        registered: The ``MY_MODELS.json`` content; read when ``None``.
        loaded: As for :func:`_strip_thinking_alias`.

    Returns:
        The level (``"low"`` ... ``"max"``), or ``""`` when the name is
        no Claude 5+ name, carries no level suffix, or is registered.
    """
    level = _claude_suffix_level(model_name)
    if level and _strip_thinking_alias(model_name, registered, loaded) == model_name:
        return ""
    return level


def _sent_without_entry(name: str) -> str:
    """Return what the level-suffixed model name *name* is sent as when no entry stands under it.

    No vendor model id ends in ``-xhigh``, and no Claude model id from
    generation 5 on ends in any effort level
    (:func:`_claude_suffix_level`): such a suffix comes off.  Any other
    suffixed name may be a model id of its own
    (``openrouter/openai/o3-mini-high``) and stays as it is.
    """
    level = _claude_suffix_level(name)
    return name.removesuffix(f"-{level}" if level else _XHIGH_SUFFIX)


def _strip_thinking_alias(
    bare: str, registered: dict[str, Any] | None = None, loaded: bool = False
) -> str:
    """Strip a synthetic ``-{thinking_level}`` alias suffix from a model name.

    ``-xhigh`` / ``-max`` / ``-high`` / ``-medium`` / ``-low`` are
    KISS-internal alias suffixes (see ``update_models.py``) that map onto
    the same provider model id as their base entry (``-max`` is the top of
    the OpenAI, Anthropic and Moonshot/Kimi scales, ``-xhigh`` the level
    below it on the first two).
    Provider pricing tables and endpoints only know the base names, so
    every pricing lookup and outbound request must consult the base name.

    The suffixes collide with real upstream model names (e.g.
    ``openrouter/openai/o3-mini-high``) and with ``MY_MODELS.json``
    endpoint models registered under such a name (a router that reads
    the effort off the name, e.g. ``s10s-scout-xhigh``, which is the
    name its endpoint expects), so one is stripped only
    when ``bare`` is EXACTLY a catalog key carrying the ``alias_of``
    marker that ``update_models.py`` writes on every generated alias; in
    that case the marker's recorded base key is returned verbatim (a
    custom alias the settings panel renamed still names the base it was
    made for, whatever its suffix). Callers
    must therefore pass the full catalog key (including any
    ``openrouter/`` prefix) BEFORE removing routing prefixes — fuzzy
    suffix-tail matching is deliberately avoided so an unrelated catalog
    alias can never rewrite a similarly-named custom model. Returning the
    input unchanged when no alias matches keeps callers simple.  Only a
    bundled catalog entry is judged by the entry that was loaded: a name
    of ``MY_MODELS.json`` alone, or of no loaded entry at all, is an
    alias while the registry, as it is now, holds the marker under it
    (a custom alias may have been added or deleted since the start, or
    its name given to another model, or a literal's name to an alias).
    ``-xhigh`` needs no entry: no vendor model ends in it, so it comes
    off a name that has none (``codex/gpt-6-astra-xhigh``).  Nor does
    any level on a Claude name from generation 5 on
    (:func:`_sent_without_entry`): ``claude-opus-5-7-high`` is
    ``claude-opus-5-7``, listed in the catalog or not.

    The marker is the caller's.  Where the registry gives a catalog alias
    an endpoint and another base, a guest of the machine who is kept
    from that endpoint (:func:`_endpoint_withheld`) sends the catalog's
    own base to the provider, which is the model they are billed for
    (:attr:`ModelInfo.catalog_own`); a custom alias of the registry alone
    is no alias for a guest kept from it (:func:`_usable_entry`), and a
    name the catalog holds nothing usable for (:attr:`ModelInfo.rescued`)
    is one of the registry alone for a guest kept from the entry it was
    loaded with (:func:`_marked_entry`).

    Args:
        bare: A model name, possibly ending in a thinking-level suffix.
        registered: The registry as read by a caller that takes several
            answers from one reading (:func:`model`); read here, when a
            custom model's name needs it, if omitted.
        loaded: Answer by the marker the table was loaded with, whoever
            asks: what :func:`_registered_endpoint` finds the endpoint
            of an alias by, before it is known whether the caller is
            kept from it.

    Returns:
        The alias's recorded base catalog key when ``bare`` is a generated
        alias, ``bare`` without the suffix when it has no entry and the
        suffix is ``-xhigh`` or any level of a Claude 5+ name, otherwise
        ``bare`` unchanged.
    """
    if not bare.endswith((_XHIGH_SUFFIX, *_LEVEL_ALIAS_SUFFIXES)):
        return bare
    info = MODEL_INFO.get(bare)
    if info is not None and info.registry_entry is None:
        seen = info if loaded else _marked_entry(bare, info, registered)
        if seen is not None:
            return seen.alias_of or bare
        if not info.rescued:
            return _sent_without_entry(bare)
    if registered is None:
        registered = _read_my_models()
    entry = _usable_entry(registered, bare)
    if entry is None:
        return _sent_without_entry(bare)
    alias_of = entry.get("alias_of")
    return alias_of if alias_of and isinstance(alias_of, str) else bare


def gemini_top_thinking_level(model_name: str, registered: dict[str, Any] | None = None) -> str:
    """Return the highest ``thinking_level`` the Gemini model *model_name* accepts.

    The Gemini adapter sends it for ``xhigh`` and ``max``, which have no
    Gemini level of their own.  ``xhigh`` when the catalog lists an
    ``-xhigh`` alias of the model (``update_models.py`` writes one for a
    model that answered at ``xhigh``, e.g. ``gemini-4-neon``), else
    ``high``: Gemini refuses ``xhigh`` with HTTP 400 on the models that
    lack it.  The alias is looked up as every entry is
    (:func:`_lookup_model_info`), so one added to ``MY_MODELS.json``
    since the start counts for the adapter as it does for the sub-agent
    dispatch check.

    Args:
        model_name: A direct Gemini model name, with or without a
            thinking-level alias suffix.
        registered: The registry as the caller read it; read here, for a
            name the catalog does not list, when omitted.
    """
    base = _strip_thinking_alias(model_name, registered)
    top = _lookup_model_info(f"{base}{_XHIGH_SUFFIX}", registered)
    return "xhigh" if top is not None and top.thinking == "xhigh" else "high"


def run_effort(info: ModelInfo | None, model_config: dict[str, Any] | None) -> str:
    """Return the reasoning effort the turns of a run are made at, or ``""`` when it names none.

    The ``run_effort`` of the model configuration (a SEA's, as ``/eta``
    sets ``low``), which outranks the configuration's own
    ``reasoning_effort`` and the level of the model's name.  It applies
    only to a model whose entry carries a ``thinking`` level (one that
    accepts an effort parameter).  The one rule of the agent that sends
    the effort (``KISSAgent._turn_effort``) and of the sub-agent
    dispatch check that compares it
    (:func:`~kiss.core.models.model_families.same_model_and_effort`).

    Args:
        info: The entry the model is built with, or ``None``.
        model_config: The model configuration of the run, if any.
    """
    if info is None or not info.thinking or not model_config:
        return ""
    return str(model_config.get("run_effort") or "")


def _marked_entry(
    name: str, info: ModelInfo, registered: dict[str, Any] | None
) -> ModelInfo | None:
    """Return the entry whose ``alias_of`` marker the caller reads under the catalog name *name*.

    The loaded entry *info*, unless the registry made the marker it
    holds, or may hold another by now: it overrides the catalog's entry
    with another base, stands in where the catalog holds nothing
    usable, or was loaded from an endpoint.  That marker is the
    caller's (:func:`_callers_entry`): a guest of the machine who is
    kept from the entry's endpoint reads the catalog's own, or none,
    and one whose request goes to an endpoint the name has been given
    since reads the one its entry there states
    (:func:`_entry_stated_now`).

    Args:
        name: A model name the catalog lists.
        info: The entry the table was loaded with under it.
        registered: The registry as the caller read it; read when the
            caller's entry needs it, if omitted.
    """
    own = info.catalog_own
    if (
        info.rescued
        or info.loaded_endpoint is not None
        or (own is not None and own.alias_of != info.alias_of)
    ):
        return _callers_entry(name, registered)
    return info


def _entry_base_name(name: str, info: ModelInfo | None) -> str:
    """Return *name* without its effort alias suffix, as the entry *info* under it marks it.

    :func:`_strip_thinking_alias` for an entry at hand: an entry is
    priced by its own ``alias_of`` marker, whatever the table holds
    under the name for whoever asks.  The catalog's own entry of an
    alias that the registry gives another base
    (:attr:`ModelInfo.catalog_own`) is the catalog's base.  Without an
    entry, the one whoever asks reads under the name
    (:func:`_strip_thinking_alias`).

    Args:
        name: The name the entry stands under.
        info: The entry, or ``None`` when the caller holds none.
    """
    if info is None:
        return _strip_thinking_alias(name)
    if info.alias_of and name.endswith((_XHIGH_SUFFIX, *_LEVEL_ALIAS_SUFFIXES)):
        return info.alias_of
    return name


# GPT-6 point releases (``gpt-6.1-sol``, ``gpt-6.2-astra``): every one
# OpenAI has published bills cached input at 5% of the input rate, where
# ``gpt-6-*`` bills 10% (https://developers.openai.com/api/docs/pricing,
# 2026-11-18: gpt-6.2-astra $8 / $0.40, gpt-6.2-sol $2 / $0.10,
# gpt-6.1-sol $2 / $0.10, gpt-6.1-terra $1 / $0.05), and has the 272K
# long-context tier of the GPT-6 line.  The catalog entry of a direct
# OpenAI model holds only its input and output price, so a point release
# the page does not list yet is priced by the same rule from the day the
# updater adds it (gpt-6.2 was matched by neither rule on its release day).
_GPT6_POINT_RELEASE = re.compile(r"gpt-6\.\d+-")

# Rolling "latest" aliases (OpenRouter ``~openai`` passthroughs) that track
# GPT-5.6/GPT-6 snapshots and therefore share their cache and long-context
# pricing rules (their catalog rates match the versioned counterparts, as
# of 2026-11-18: astra -> gpt-6.2-astra, luna -> gpt-6-luna, sol ->
# gpt-6.2-sol, terra -> gpt-6.1-terra).  ``gpt-latest`` is the
# pre-September-2026 spelling of ``gpt-sol-latest``, kept for user-local
# catalog copies that predate the rename.  ``gpt-mini-latest`` is NOT here:
# it tracks gpt-5.4-mini, which has free cache writes and no long-context
# tier (it does share the 0.10x cache-read discount).
_OPENAI_ROLLING_LATEST = (
    "gpt-latest",
    "gpt-astra-latest",
    "gpt-luna-latest",
    "gpt-sol-latest",
    "gpt-terra-latest",
)


def _openai_charges_cache_writes(bare: str) -> bool:
    """Return True when the OpenAI model bills prompt-cache writes above the input rate.

    OpenAI models before the GPT-5.6 family have no cache-write fee: a
    token written to the cache is billed as the input token it is.  For
    GPT-5.6 models and later model families (including GPT-6), cache writes
    are billed at 1.25x the uncached input token rate and reported in
    ``prompt_tokens_details.cache_write_tokens`` (Chat Completions) /
    ``input_tokens_details.cache_write_tokens`` (Responses).  Verified at
    https://developers.openai.com/api/docs/guides/prompt-caching and the
    OpenAI pricing page (gpt-6-astra $12.50, gpt-5.6-sol $6.25, -terra
    $2.50, -luna $0.25 per MTok cache write = exactly 1.25x their input
    prices).  ``-pro`` variants publish no cache pricing, so they have no
    write fee either.  The rolling :data:`_OPENAI_ROLLING_LATEST` aliases track
    GPT-5.6/GPT-6 snapshots (their catalog rates match the versioned
    counterparts), so they bill writes too; ``gpt-mini-latest`` tracks
    gpt-5.4-mini and has no write fee.

    Args:
        bare: An OpenAI model name without any provider prefix.

    Returns:
        True when cache-write tokens are billed at 1.25x the input price.
    """
    return bare.startswith(("gpt-5.6", "gpt-6") + _OPENAI_ROLLING_LATEST) and "-pro" not in bare


def _openai_cache_read_multiplier(bare: str) -> float:
    """Return the cached-input price multiplier for an OpenAI model.

    OpenAI bills prompt-cache reads at a per-model fraction of the base input
    price (cache writes are free before the GPT-5.6 family; see
    :func:`_openai_charges_cache_writes`). The multipliers below match
    OpenAI's published pricing: GPT-5.x and GPT-6.x are 0.10x when a
    cached-input price is published (gpt-6-astra: $1.00 cached vs $10.00
    input) except the GPT-6 point releases at 0.05x
    (:data:`_GPT6_POINT_RELEASE`; gpt-6.1-sol: $0.10 cached
    vs $2.00 input, gpt-6.1-terra: $0.05 cached vs $1.00 input;
    https://developers.openai.com/api/docs/models/gpt-6.1-sol and
    https://developers.openai.com/api/docs/models/gpt-6.1-terra, both
    "priced at 5% of the uncached input token rate"; gpt-6.2-astra: $0.40
    cached vs $8.00 input, gpt-6.2-sol: $0.10 vs $2.00, pricing page of
    2026-11-18),
    GPT-4.1 and o3/o4-mini are 0.25x, while GPT-4o, GPT-4,
    GPT-3.5, o1 and o3-mini are 0.50x. GPT-5 ``pro`` variants currently show
    no cached-input discount, so cached tokens are charged at the full input
    price rather than silently undercounted.

    Args:
        bare: An OpenAI model name without any provider prefix (e.g.
            ``gpt-5.4``, ``o3-mini``, ``gpt-4o``).

    Returns:
        The fraction of the base input price charged for cached read tokens.
    """
    if "-pro" in bare:
        return 1.0
    # The rolling "latest" aliases track GPT-5.x/6.x snapshots, so they
    # share the tracked snapshot's discount (see
    # :data:`_OPENAI_ROLLING_LATEST`): gpt-astra-latest / gpt-sol-latest /
    # gpt-terra-latest track gpt-6.2-astra / gpt-6.2-sol / gpt-6.1-terra
    # (0.05x), the others 0.10x.  Their
    # ``openrouter/~openai/*`` catalog entries carry OpenRouter's published
    # rate, which wins over this fallback (:func:`_apply_cache_pricing`).
    if bare.startswith(("gpt-astra-latest", "gpt-sol-latest", "gpt-terra-latest")):
        return 0.05
    if bare.startswith(_OPENAI_ROLLING_LATEST + ("gpt-mini-latest",)):
        return 0.10
    if _GPT6_POINT_RELEASE.match(bare):
        return 0.05
    if bare.startswith(("gpt-5", "gpt-6")) or "chat-latest" in bare:
        return 0.10
    if bare.startswith("gpt-image-1-mini"):
        return 0.10
    if bare.startswith("gpt-image"):
        return 0.25
    if bare.startswith("gpt-4.1"):
        return 0.25
    if bare.startswith(("o1", "o3-mini")):
        return 0.50
    if bare.startswith(("o3", "o4")):
        return 0.25
    return 0.50


def _openai_bare_name(name: str, info: ModelInfo | None = None) -> str | None:
    """Return the bare OpenAI model name for cache pricing, or ``None``.

    Recognizes directly-routed OpenAI models (``gpt-*``, ``o1``/``o3``/
    ``o4``, ``computer-use``), OpenRouter passthrough OpenAI models
    (``openrouter/openai/*`` and ``openrouter/~openai/*``) and the GPT
    models on Amazon Bedrock (``bedrock/us.openai.gpt-*``, which bill
    OpenAI's cache rule on the profile's own input price: GPT-6 Astra
    reads at $1.00 and writes at $12.50 on the ``global.`` profile, $1.10
    and $13.75 on a geographic one, and GPT-5.5 and older have no write
    fee: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html).
    Embeddings, the
    open-weight ``gpt-oss`` models, and subscription ``codex/`` models are
    excluded (they have no per-token cache discount in this table).

    Args:
        name: The MODEL_INFO key.
        info: The entry that is priced under *name*, when the caller
            holds it: the effort alias is the one that entry marks
            (:func:`_entry_base_name`).  Without it, the one whoever
            asks reads under the name (:func:`_strip_thinking_alias`).

    Returns:
        The OpenAI model name without provider prefix, or ``None`` if ``name``
        is not an OpenAI cache-eligible model.
    """
    name = _entry_base_name(name, info)
    if name.startswith(BEDROCK_PREFIX):
        return bedrock_openai_name(name)
    if name.startswith(_OPENAI_OPENROUTER_PREFIXES):
        name = name.split("/", 2)[2]
    elif not name.startswith(_OPENAI_PREFIXES) or name.startswith(("text-embedding", "codex/")):
        return None
    return None if name.startswith("gpt-oss") else name


BEDROCK_PREFIX = "bedrock/"
"""Model-name prefix that routes a Claude or OpenAI GPT model through Amazon Bedrock."""

# The vendor segment of a Bedrock Claude id; a cross-region inference
# profile prefix (``global.``, ``us.``, ``eu.``, ``apac.``, ``jp.``,
# ``au.``, ...) may precede it.
_BEDROCK_VENDOR_SEGMENT = "anthropic."
# The vendor segment of a Bedrock OpenAI id (``us.openai.gpt-6-astra``).
_BEDROCK_OPENAI_SEGMENT = "openai."
# The effort alias suffixes of an OpenAI id: the catalog's Bedrock ladder
# stops at ``-xhigh`` (``max`` is unverified on Bedrock), and ``-max`` ends
# real OpenAI model names (``gpt-5.1-codex-max``).
_BEDROCK_OPENAI_LEVEL_SUFFIXES = (_XHIGH_SUFFIX, "-high", "-medium", "-low")
# Bedrock version suffixes: ``-v1:0`` (dated ids) or ``-v1`` (undated ids).
_BEDROCK_VERSION_SUFFIX_RE = re.compile(r"-v\d+(?::\d+)?$")
# The ``-<date>`` snapshot segment of a dated Claude id.
_CLAUDE_DATE_SUFFIX_RE = re.compile(r"-\d{8}$")


def _bedrock_profile_id(bedrock_id: str) -> str:
    """Return the model or inference-profile id of *bedrock_id*.

    Bedrock accepts the id itself or its ARN
    (``arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-4-6-v1``);
    the id is the ARN's last path segment.
    """
    return bedrock_id.rsplit("/", 1)[-1]


def _split_bedrock_id(model_name: str, level_suffixes: tuple[str, ...]) -> tuple[str, str] | None:
    """Split ``bedrock/<id>[-<level>]`` into ``(<id>, <level>)``.

    The optional effort alias suffix, one of *level_suffixes*, comes off
    the id.  Returns None when the name is not a Bedrock name.
    """
    if not model_name.startswith(BEDROCK_PREFIX):
        return None
    bedrock_id = model_name[len(BEDROCK_PREFIX) :]
    for suffix in level_suffixes:
        if bedrock_id.endswith(suffix):
            return bedrock_id[: -len(suffix)], suffix
    return bedrock_id, ""


def _split_bedrock_name(model_name: str) -> tuple[str, str, str] | None:
    """Split ``bedrock/<id>[-<level>]`` into ``(<id>, <claude name>, <level>)``.

    The optional effort alias suffix (``-high``, ``-xhigh``, ...) comes
    off the id; the ARN envelope, the cross-region prefix, the
    ``anthropic.`` vendor segment and the ``-v<n>[:<m>]`` version come off
    the Claude name, so ``bedrock/us.anthropic.claude-opus-4-6-v1:0-high``
    gives ``("us.anthropic.claude-opus-4-6-v1:0", "claude-opus-4-6", "-high")``.
    Returns None when the name is not a Bedrock name or its id is not a
    Claude id.
    """
    split = _split_bedrock_id(model_name, (_XHIGH_SUFFIX, *_LEVEL_ALIAS_SUFFIXES))
    if split is None:
        return None
    bedrock_id, level = split
    profile_id = _bedrock_profile_id(bedrock_id)
    vendor = profile_id.find(_BEDROCK_VENDOR_SEGMENT + "claude-")
    if vendor < 0:
        return None
    claude = _BEDROCK_VERSION_SUFFIX_RE.sub("", profile_id[vendor + len(_BEDROCK_VENDOR_SEGMENT) :])
    return bedrock_id, claude, level


def _split_bedrock_openai_name(model_name: str) -> tuple[str, str, str] | None:
    """Split ``bedrock/<id>[-<level>]`` into ``(<id>, <gpt name>, <level>)``.

    The optional effort alias suffix comes off the id; the ARN envelope,
    the cross-region prefix and the ``openai.`` vendor segment come off
    the GPT name, so ``bedrock/us.openai.gpt-6-astra-xhigh`` gives
    ``("us.openai.gpt-6-astra", "gpt-6-astra", "-xhigh")``.  Returns None
    when the name is not a Bedrock name or its id is not an OpenAI GPT id.
    The open-weight ``openai.gpt-oss-*`` ids are not: Bedrock serves them
    no Responses API, and OpenAI's own API (hence the ``gpt-*`` catalog)
    does not serve them at all.
    """
    split = _split_bedrock_id(model_name, _BEDROCK_OPENAI_LEVEL_SUFFIXES)
    if split is None:
        return None
    bedrock_id, level = split
    profile_id = _bedrock_profile_id(bedrock_id)
    vendor = profile_id.find(_BEDROCK_OPENAI_SEGMENT + "gpt-")
    if vendor < 0:
        return None
    gpt = profile_id[vendor + len(_BEDROCK_OPENAI_SEGMENT) :]
    if gpt.startswith("gpt-oss"):
        return None
    return bedrock_id, gpt, level


def _claude_catalog_key(
    claude: str, level: str, registered: dict[str, Any] | None = None, loaded: bool = False
) -> str | None:
    """Return the ``claude-*`` catalog key for *claude* + *level*: dated, else undated.

    The first of the two that the caller has an entry under
    (:func:`_callers_entry`): a custom model of the registry alone that
    a guest of the machine is kept from is no key for that guest, who is
    answered by the next one, as on the machine without it.

    Args:
        claude: The ``claude-*`` name of a Bedrock id, without its level.
        level: The effort alias suffix of the id, or ``""``.
        registered: The registry as the caller read it; read once, when
            a candidate needs it, if omitted.
        loaded: Answer by the table as it was loaded, whoever asks: what
            the entries are measured by while the table is built.
    """
    undated = _CLAUDE_DATE_SUFFIX_RE.sub("", claude)
    for candidate in (claude + level, undated + level):
        info = MODEL_INFO.get(candidate)
        if info is None:
            continue
        if loaded or not _read_per_caller(info):
            return candidate
        if registered is None:
            registered = _read_my_models()
        if _callers_entry(candidate, registered) is not None:
            return candidate
    return None


def bedrock_claude_name(model_name: str, loaded: bool = False) -> str | None:
    """Return the ``claude-*`` name behind a ``bedrock/`` name.

    Bedrock ids carry a cross-region prefix, the ``anthropic.`` vendor
    segment and a version suffix the catalog does not: the name behind
    ``bedrock/us.anthropic.claude-opus-4-6-v1:0`` is ``claude-opus-4-6``
    and behind ``bedrock/anthropic.claude-haiku-4-5-20251001-v1:0-high``
    it is ``claude-haiku-4-5-20251001-high``.  The catalog key is
    preferred (dated, else undated, so a dated id whose catalog entry is
    undated resolves to that entry and its effort aliases); an id the
    catalog does not know keeps its dated name, which the Anthropic
    adapter's version heuristics (thinking, effort, output cap) and the
    pricing rules still understand.  The key is one the caller has an
    entry under (:func:`_claude_catalog_key`): a guest of the machine
    who is kept from a custom model of the registry alone is answered as
    on the machine without it.

    Args:
        model_name: Any model name.
        loaded: Answer by the table as it was loaded, whoever asks.

    Returns:
        The ``claude-*`` name, or None when *model_name* is not a
        ``bedrock/`` name or its id is not a Claude id.
    """
    split = _split_bedrock_name(model_name)
    if split is None:
        return None
    _, claude, level = split
    return _claude_catalog_key(claude, level, loaded=loaded) or claude + level


def bedrock_openai_name(model_name: str) -> str | None:
    """Return the ``gpt-*`` name behind a ``bedrock/`` name.

    A Bedrock OpenAI id is the name OpenAI's own API uses behind a
    cross-region prefix and the ``openai.`` vendor segment: the name
    behind ``bedrock/us.openai.gpt-6-astra`` is ``gpt-6-astra`` and behind
    ``bedrock/global.openai.gpt-5.6-sol-high`` it is the effort alias
    ``gpt-5.6-sol-high``.

    Args:
        model_name: Any model name.

    Returns:
        The ``gpt-*`` name, or None when *model_name* is not a
        ``bedrock/`` name or its id is not an OpenAI GPT id.
    """
    split = _split_bedrock_openai_name(model_name)
    return None if split is None else split[1] + split[2]


def bedrock_catalog_name(model_name: str, registered: dict[str, Any] | None = None) -> str | None:
    """Return the catalog key a ``bedrock/`` name is priced as.

    For an OpenAI GPT id, the ``gpt-*`` key (see
    :func:`bedrock_openai_name`), an effort alias only for a level suffix
    of the Bedrock ladder: ``bedrock/us.openai.gpt-6-astra-max`` is not
    ``gpt-6-astra-max``.  For a Claude id, the ``claude-*`` key
    when the catalog has one (see
    :func:`bedrock_claude_name`); otherwise the OpenRouter twin of the
    undated name, which lists Claude models the direct catalog has
    dropped (Opus 4.1 exists only as ``openrouter/anthropic/claude-opus-4.1``,
    so ``bedrock/anthropic.claude-opus-4-1-20250805-v1:0`` is priced by
    that entry); otherwise a ``bedrock/`` entry of another profile of the
    same model that holds the base rate (see :func:`_bedrock_sibling_key`).
    The key is one the caller has an entry under (:func:`_callers_entry`,
    :func:`_claude_catalog_key`): a custom model of the registry alone
    that a guest of the machine is kept from is no key for that guest,
    nor is a ``gpt-*`` model an alias because an entry they are kept
    from says so.  Their Bedrock id is priced as on the machine without
    such entries.

    Args:
        model_name: Any model name.
        registered: The registry as the caller read it; read when the
            key needs it when omitted.

    Returns:
        The catalog key, or None when *model_name* is not a ``bedrock/``
        name or names a model no catalog entry describes.
    """
    openai = _split_bedrock_openai_name(model_name)
    if openai is not None:
        gpt = openai[1] + openai[2]
        info = _callers_entry(gpt, registered)
        # ``-max`` is no level suffix here (_BEDROCK_OPENAI_LEVEL_SUFFIXES), so
        # an id that ends in it would reach the ``gpt-*`` alias by its name.
        return None if info is None or (info.alias_of and not openai[2]) else gpt
    split = _split_bedrock_name(model_name)
    if split is None:
        return None
    _, claude, level = split
    key = _claude_catalog_key(claude, level, registered)
    if key is not None:
        return key
    undated = _CLAUDE_DATE_SUFFIX_RE.sub("", claude) + level
    twin = openrouter_twin(undated, registered)
    # An effort suffix resolves only to an entry that carries it (as for
    # ``claude-*`` keys): a bare twin would silently drop the level.
    if twin is not None and twin.endswith(level):
        return twin
    return _bedrock_sibling_key(undated, registered)


def _bedrock_sibling_key(undated: str, registered: dict[str, Any] | None = None) -> str | None:
    """Return a ``bedrock/`` catalog key holding the base prices of *undated*.

    The catalog may list a Claude model only under a Bedrock profile
    (Sonnet 4 only as ``bedrock/global.anthropic.claude-sonnet-4-20250514-v1:0``,
    Claude 3 Haiku only as ``bedrock/us.anthropic.claude-3-haiku-20240307-v1:0``).
    Another profile of that model (its in-region id, say) is priced by
    such an entry when the entry carries the base rate, i.e. its own
    premium factor is 1.0 (a ``global.`` profile, or any commercial-region
    profile of a model older than Claude 4.5; no AWS GovCloud profile,
    which costs 1.2x in every generation): the caller then applies the
    premium of the profile actually used exactly once.  The profile is
    one the caller has an entry under (:func:`_callers_entry`), as every
    key of :func:`bedrock_catalog_name` is.

    Args:
        undated: The undated ``claude-*`` name plus effort suffix.
        registered: The registry as the caller read it; read when a
            profile needs it, if omitted.

    Returns:
        The sibling's catalog key, or None when there is none.
    """
    for key in MODEL_INFO:
        split = _split_bedrock_name(key)
        if (
            split is not None
            and _CLAUDE_DATE_SUFFIX_RE.sub("", split[1]) + split[2] == undated
            and bedrock_price_factor(key) == 1.0
            and _callers_entry(key, registered) is not None
        ):
            return key
    return None


def bedrock_model_id(model_name: str) -> str:
    """Return the id sent as ``model`` to Bedrock for a ``bedrock/`` name.

    The ``bedrock/`` prefix and a trailing effort alias suffix are
    removed; everything else (cross-region prefix, vendor segment,
    version) is Bedrock's own and kept.

    Args:
        model_name: A ``bedrock/...`` model name.

    Returns:
        The Bedrock model or inference-profile id.
    """
    split = _split_bedrock_name(model_name) or _split_bedrock_openai_name(model_name)
    if split is not None:
        return split[0]
    return model_name[len(BEDROCK_PREFIX) :]


# Bedrock bills Claude 4.5 and later 10% above the ``global.`` profile
# rate (which the ``claude-*`` catalog entries hold) when called through a
# geographic (``us.``/``eu.``/``apac.``/``jp.``/``au.``) or in-region
# (``anthropic.``) profile: every price in the "Geo and In-region
# Cross-region Inference" table at https://aws.amazon.com/bedrock/pricing/
# is exactly 1.1x the global one (Opus 4.6 $5.50/$27.50, cache read
# $0.55; Haiku 5.5 long context $0.55/$2.75).  Opus 4.1 and older cost
# the same on every profile.  OpenAI GPT models carry the same premium
# over OpenAI's list rates, which their ``gpt-*`` entries and ``global.``
# profiles hold (GPT-6 Astra $10/$50 global, $11/$55 geo and in-region,
# cache read $1.10, cache write $13.75:
# https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-astra.html).
_BEDROCK_GEO_PRICE_FACTOR = 1.1
_BEDROCK_GEO_MIN_GENERATION = (4, 5)
# GPT-5.5 and GPT-5.4 are sold at ONE on-demand rate, the 1.1x one: their
# model cards price a single row ($5.50 / $33.00 and $2.75 / $16.50, cache
# read $0.55 and $0.275) and the AWS price list holds no ``global`` usage
# type for them, although both list a ``global.openai.*`` inference id
# (model-card-openai-gpt-55.html, model-card-openai-gpt-54.html and the
# price list of us-east-1, read 2026-12-02).  The newer GPT models have a
# cheaper Global row (GPT-5.6 Terra $2.00 global, $2.20 geo and in-region).
_BEDROCK_OPENAI_ONE_RATE = ("gpt-5.5", "gpt-5.4")
# AWS GovCloud (US) has rates of its own.  Claude costs 1.2x the ``global.``
# rate there, in every generation and on every figure: the price list of
# us-gov-west-1 (published 2026-12-01) has Fable 5.2 at $9.60 / $48.00,
# cache read $0.24, writes $12.00 and $19.20; Haiku 5.5 at $0.12 / $0.60
# and $0.60 / $3.00 over 100K prompt tokens; Sonnet 4.5 at $3.60 / $18.00;
# Claude 3 Haiku at $0.30 / $1.50, which costs $0.25 / $1.25 on every
# commercial profile.  OpenAI GPT costs 1.32x OpenAI's list rate there,
# which is 1.2x the commercial in-region rate: the price list of
# us-gov-west-1 (offer ``AmazonBedrock``, not
# ``AmazonBedrockFoundationModels``; version 20261204184017, the same
# figures in every version since 2026-09-30) has GPT-5.6 Terra at
# $2.64 / $15.84, cache read $0.264, cache write $3.30, and $5.28 /
# $23.76 / $0.528 / $6.60 over 272K input tokens, against $2.00 / $12.00
# list; GPT-5.6 Luna at $0.264 / $1.584; GPT-5.4 at $3.30 / $19.80, cache
# read $0.33 (usage types ``UGW1-openai.gpt-5.6-terra-mantle-input-
# tokens-standard`` and the like:
# https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-gov-west-1/index.json).
# The model cards of the same day print 1.35x instead
# (model-card-openai-gpt-56-terra.html: $2.70 / $16.20; GPT-5.4 $3.375 /
# $20.25).  The price list is the one followed, here as for every other
# Bedrock rate: it names the usage types of the bill, while the cards
# are prose that has lagged before (the GPT-5.6 Sol card kept a
# promotion that had ended).  Go back to 1.35 only on a GovCloud invoice
# or a price list that says so.
_BEDROCK_GOVCLOUD_CLAUDE_FACTOR = 1.2
_BEDROCK_GOVCLOUD_OPENAI_FACTOR = 1.32
_BEDROCK_GOVCLOUD_PROFILE_PREFIX = "us-gov."
_BEDROCK_GOVCLOUD_ARN_PREFIX = "arn:aws-us-gov:"
_BEDROCK_GOVCLOUD_REGION_PREFIX = "us-gov-"


def _claude_generation(claude: str) -> tuple[int, int]:
    """Return the ``(major, minor)`` version in an undated ``claude-*`` name.

    ``claude-opus-4-6`` gives ``(4, 6)``, ``claude-3-7-sonnet`` ``(3, 7)``
    and ``claude-sonnet-4`` ``(4, 0)``: the first run of numeric segments.
    """
    numbers: list[int] = []
    for token in claude.split("-"):
        if token.isdigit():
            numbers.append(int(token))
        elif numbers:
            break
    return (numbers[0] if numbers else 0, numbers[1] if len(numbers) > 1 else 0)


def _bedrock_in_govcloud(bedrock_id: str, aws_region: str | None = None) -> bool:
    """Whether a request for *bedrock_id* is served, and billed, by AWS GovCloud (US).

    A ``us-gov.`` cross-region profile and an ARN of the ``aws-us-gov``
    partition name GovCloud themselves.  An in-region id
    (``anthropic.claude-*``, ``openai.gpt-*``) names no region: its
    request goes to the region its client is built for, GovCloud when
    that is ``us-gov-*``.

    Args:
        bedrock_id: A Bedrock model or inference-profile id, or its ARN.
        aws_region: The region the request goes to; the configured one
            (``AWS_REGION``, which the Bedrock adapters build their
            client from) when omitted.
    """
    profile_id = _bedrock_profile_id(bedrock_id)
    if profile_id.startswith(_BEDROCK_GOVCLOUD_PROFILE_PREFIX) or bedrock_id.startswith(
        _BEDROCK_GOVCLOUD_ARN_PREFIX
    ):
        return True
    if bedrock_id.startswith("arn:") or not profile_id.startswith(
        (_BEDROCK_VENDOR_SEGMENT, _BEDROCK_OPENAI_SEGMENT)
    ):
        return False
    if aws_region is None:
        aws_region = config_module.DEFAULT_CONFIG.AWS_REGION
    return aws_region.strip().lower().startswith(_BEDROCK_GOVCLOUD_REGION_PREFIX)


def bedrock_price_factor(model_name: str, aws_region: str | None = None) -> float:
    """Return the factor a ``bedrock/`` name's prices carry over its direct entry.

    In AWS GovCloud (US) (see :func:`_bedrock_in_govcloud`), 1.2 for a
    Claude model and 1.32 for an OpenAI GPT model
    (:data:`_BEDROCK_GOVCLOUD_CLAUDE_FACTOR`,
    :data:`_BEDROCK_GOVCLOUD_OPENAI_FACTOR`).  In the commercial regions,
    1.1 for a geographic or in-region profile of a Claude 4.5-or-later
    model or of an OpenAI GPT model (see
    :data:`_BEDROCK_GEO_PRICE_FACTOR`), and for every profile of the GPT
    models sold at one rate (:data:`_BEDROCK_OPENAI_ONE_RATE`); 1.0 for
    any other ``global.`` profile, an older Claude model, and any name
    that is not a Bedrock Claude or GPT id.

    Args:
        model_name: Any model name.
        aws_region: The region an in-region id is called in; the
            configured one when omitted.

    Returns:
        The multiplier to apply to every per-1M price of the catalog entry.
    """
    openai = _split_bedrock_openai_name(model_name)
    split = openai or _split_bedrock_name(model_name)
    if split is None:
        return 1.0
    if _bedrock_in_govcloud(split[0], aws_region):
        if openai is not None:
            return _BEDROCK_GOVCLOUD_OPENAI_FACTOR
        return _BEDROCK_GOVCLOUD_CLAUDE_FACTOR
    is_global = _bedrock_profile_id(split[0]).startswith("global.")
    if openai is not None:
        if is_global and openai[1] not in _BEDROCK_OPENAI_ONE_RATE:
            return 1.0
        return _BEDROCK_GEO_PRICE_FACTOR
    if is_global:
        return 1.0
    generation = _claude_generation(_CLAUDE_DATE_SUFFIX_RE.sub("", split[1]))
    return _BEDROCK_GEO_PRICE_FACTOR if generation >= _BEDROCK_GEO_MIN_GENERATION else 1.0


def _scaled_prices(info: ModelInfo, factor: float) -> ModelInfo:
    """Return *info* with every per-1M price multiplied by *factor*.

    *info* itself when *factor* is 1; otherwise a shallow copy with the
    registered (non-None) prices and its prompt-tier prices scaled
    (rounded past float noise, so $6.25 x 1.1 is stored as 6.875, not
    6.875000000000001), so the catalog entry is never mutated.
    """
    if factor == 1.0:
        return info
    scaled = copy.copy(info)
    for field in _PER_1M_PRICE_FIELDS:
        price = getattr(info, field)
        if price is not None:
            setattr(scaled, field, round(price * factor, 9))
    scaled.prompt_tiers = tuple(
        (threshold, {field: round(price * factor, 9) for field, price in prices.items()})
        for threshold, prices in info.prompt_tiers
    )
    return scaled


def _derived_price(inp: float, multiplier: float) -> float:
    """Return ``inp * multiplier`` as a clean per-1M price.

    Rounded to nine decimals, as :func:`_scaled_prices` rounds, so a
    derived rate reads as the published figure (Bedrock's US Sonnet 5.5
    cache read is $0.11, not 0.11000000000000001).
    """
    return round(inp * multiplier, 9)


def _provider_cache_defaults(
    name: str, inp: float, info: ModelInfo | None = None
) -> tuple[float, float | None, float | None] | None:
    """Return the published ``(read, write_5m, write_1h)`` cache prices for *name*.

    Encodes each provider's prompt-caching rule as multiples of the base
    input price *inp*.  ``write_5m`` is the default-lifetime write rate
    and ``write_1h`` the long-lifetime one (Anthropic's 1-hour writes at
    2x, OpenAI's 12-hour ``prompt_cache_options.ttl`` writes at 2.5x);
    ``write_1h`` is ``None`` for providers without a long-lifetime tier.
    Both are ``None`` for a model without a cache-write fee (OpenAI
    before GPT-5.6, Gemini): a token its provider reports as written to
    the cache is an input token like any other, which
    :func:`calculate_cost` bills at the input price (the adapters take
    the written tokens out of the input count, so a price of zero would
    leave them unbilled).
    Returns ``None`` for providers without a documented cache discount.

    Args:
        name: The MODEL_INFO key.
        inp: The model's input price per 1M tokens.
        info: The entry the prices are derived for, if the caller holds
            it (see :func:`_openai_bare_name`).
    """
    if name.startswith(_ANTHROPIC_CACHE_PREFIXES) and bedrock_openai_name(name) is None:
        claude = bedrock_claude_name(name, loaded=True) or name.rsplit("/", 1)[-1]
        read_mult = 0.1
        for families, multiplier in _ANTHROPIC_CACHE_READ_MULTIPLIERS:
            if claude.startswith(families):
                read_mult = multiplier
        return _derived_price(inp, read_mult), _derived_price(inp, 1.25), _derived_price(inp, 2.0)
    bare = _openai_bare_name(name, info)
    if bare is not None:
        read = _derived_price(inp, _openai_cache_read_multiplier(bare))
        if not _openai_charges_cache_writes(bare):
            return read, None, None
        # 30-minute writes (the default) cost 1.25x input, 12-hour writes
        # 2.5x: https://developers.openai.com/api/docs/guides/prompt-caching
        # (Bedrock has the 30-minute lifetime only, so a ``bedrock/`` entry
        # never bills the 12-hour rate.)
        return read, _derived_price(inp, 1.25), _derived_price(inp, 2.5)
    if name.startswith("gemini-") or (
        name.startswith(_GOOGLE_OPENROUTER_PREFIXES)
        and name.rsplit("/", 1)[-1].startswith("gemini-")
    ):
        # OpenRouter passes Google's 0.1x cache-read rate through unchanged
        # (e.g. google/gemini-3.1-pro-preview: $2.00 input, $0.20 cache read).
        # Only Gemini: Google's open-weight Gemma models on OpenRouter are
        # served by third parties that publish no cache discount.  Gemini 4
        # discounts cached input by 95% instead (ai.google.dev/gemini-api/
        # docs/pricing, 2026-12-01: Carbon and Argon $4.00 -> $0.20, Hydrogen
        # $1.50 -> $0.075), and so does Gemini Helium, Hydrogen's successor
        # whose id has no "4" (2026-12-18: $1.50 -> $0.075); the updater adds
        # new Gemini models without a cache price, so the rule has to know it.
        discounted_95 = ("gemini-4-", "gemini-helium")
        read_mult = 0.05 if name.rsplit("/", 1)[-1].startswith(discounted_95) else 0.1
        return _derived_price(inp, read_mult), None, None
    return None


def _apply_cache_pricing(name: str, info: ModelInfo) -> None:
    """Populate ``info``'s cache read/write prices from provider pricing rules.

    Cache-read tokens are billed at a fraction of the base input price and
    cache-write tokens at a (possibly different) multiple, matching each
    provider's published prompt-caching pricing
    (:func:`_provider_cache_defaults`).  An explicit catalog
    ``cache_read_price_per_1M`` marks the entry as carrying published
    prices: ``update_models.py`` writes ``cache_read_price_per_1M`` /
    ``cache_write_price_per_1M`` for every ``openrouter/*`` model from
    OpenRouter's per-model ``pricing.input_cache_read`` /
    ``pricing.input_cache_write``, and a write price OpenRouter omits
    stays ``None`` (billed at the input price by ``calculate_cost``)
    rather than taking a provider default.  Only the Anthropic 1h-write
    tier, which OpenRouter never publishes, is always derived.  A direct
    provider entry (e.g. a MY_MODELS.json override) that sets only a
    read price still gets the provider's write rule.  Entries
    with no published prices get the full provider rule; providers
    without a documented cache discount are left as ``None`` so
    ``calculate_cost`` falls back to the full input price (a conservative
    over-estimate).

    A price derived here also gets derived for each ``prompt_tiers`` tier
    that sets its own input price but not that price (OpenRouter
    publishes no 12-hour OpenAI write rate, so a long-prompt tier never
    lists one): the rule applies to the tier's input price, as it does
    to the base input price.  A published price a tier omits keeps the
    base value, which is OpenRouter's rule.

    Args:
        name: The MODEL_INFO key.
        info: The ModelInfo to mutate in place.
    """
    if not info.is_generation_supported:
        return
    defaults = _provider_cache_defaults(name, info.input_price_per_1M, info)
    if defaults is None:
        return
    read, write, write_1h = defaults
    published = info.cache_read_price_per_1M is not None
    derived: list[int] = []
    if not published:
        info.cache_read_price_per_1M = read
        derived.append(0)
    if (
        write is not None
        and info.cache_write_price_per_1M is None
        and not (published and name.startswith("openrouter/"))
    ):
        info.cache_write_price_per_1M = write
        derived.append(1)
    if info.cache_write_1h_price_per_1M is None and write_1h is not None:
        info.cache_write_1h_price_per_1M = write_1h
        derived.append(2)
    if derived and info.prompt_tiers:
        info.prompt_tiers = _with_derived_tier_prices(name, info, derived)


_CACHE_PRICE_FIELDS = (
    "cache_read_price_per_1M",
    "cache_write_price_per_1M",
    "cache_write_1h_price_per_1M",
)


def _with_derived_tier_prices(
    name: str, info: ModelInfo, derived: list[int]
) -> tuple[PromptTier, ...]:
    """Add the rule-derived cache prices to each tier that sets an input price.

    Args:
        name: The MODEL_INFO key.
        info: The entry of *name*, whose prompt tiers are completed.
        derived: Indexes into :data:`_CACHE_PRICE_FIELDS` (and into
            :func:`_provider_cache_defaults`'s result) of the prices
            :func:`_apply_cache_pricing` derived for the base entry.

    Returns:
        The tiers, each one that sets ``input_price_per_1M`` completed
        with the derived prices it does not set itself.
    """
    completed: list[PromptTier] = []
    for threshold, prices in info.prompt_tiers:
        tier_input = prices.get("input_price_per_1M")
        rule = _provider_cache_defaults(name, tier_input, info) if tier_input is not None else None
        if rule is not None:
            prices = dict(prices)
            for index in derived:
                field, price = _CACHE_PRICE_FIELDS[index], rule[index]
                if field not in prices and price is not None:
                    prices[field] = price
        completed.append((threshold, prices))
    return tuple(completed)


def _registry_alone(info: ModelInfo) -> bool:
    """Report whether nothing but the registry's entry stands under the name *info* is loaded for.

    The catalog does not list the name (:attr:`ModelInfo.registry_entry`)
    or holds nothing usable for it (:attr:`ModelInfo.rescued`).
    """
    return info.registry_entry is not None or info.rescued


def _shaped_by_registry(info: ModelInfo) -> bool:
    """Report whether the registry made the loaded entry *info* what it is.

    True for a catalog name the registry overrides
    (:attr:`ModelInfo.catalog_own`), for an alias loaded as a custom
    model's (:attr:`ModelInfo.loaded_endpoint`) and for a name that only
    the registry gives an entry (:func:`_registry_alone`), with an
    endpoint or without: what the owner states of a provider's model
    today may be on an endpoint tomorrow.  A caller kept from an
    endpoint under the name reads ``catalog_own`` instead of *info*: the
    catalog's own entry of the first two, nothing of the last.
    """
    return (
        info.catalog_own is not None or info.loaded_endpoint is not None or _registry_alone(info)
    )


def _catalogs_claude_entry(model_name: str) -> ModelInfo | None:
    """Return the catalog's own entry of the ``claude-*`` model behind a ``bedrock/`` name.

    Under the dated key, else the undated one (as
    :func:`_claude_catalog_key`): the first that the catalog itself
    holds an entry under, which is what the name is measured by on the
    machine without the registry.  A key that only the registry gives an
    entry (:func:`_registry_alone`) is passed over.

    Args:
        model_name: Any model name.

    Returns:
        The entry, or None when *model_name* is no ``bedrock/`` name of a
        Claude model or the catalog holds no entry of that model.
    """
    split = _split_bedrock_name(model_name)
    if split is None:
        return None
    _, claude, level = split
    for candidate in (claude + level, _CLAUDE_DATE_SUFFIX_RE.sub("", claude) + level):
        info = MODEL_INFO.get(candidate)
        own = info.catalog_own if info is not None and _shaped_by_registry(info) else info
        if own is not None:
            return own
    return None


def _apply_bedrock_premium(name: str, info: ModelInfo, shipped: bool = False) -> None:
    """Reprice a registry ``bedrock/`` entry seeded at the global rate.

    Before the geographic premium was accounted for,
    :func:`_seed_new_custom_entry` copied the ``claude-*`` prices verbatim
    into a ``bedrock/`` registry entry.  An entry of a geographic or
    in-region profile whose input and output prices still equal its
    ``claude-*`` entry's is such a seed (no such profile is billed at the
    global rate) and is scaled in place by :func:`bedrock_price_factor`.
    A hand-written or already-scaled entry differs from the catalog
    entry and is left alone.

    Args:
        name: The MODEL_INFO key.
        info: The ModelInfo to mutate in place.
        shipped: *info* is the catalog's own entry of a name the registry
            overrides (:attr:`ModelInfo.catalog_own`), measured against
            the catalog's own ``claude-*`` entry: the registry's prices
            for that name say nothing about what the catalog ships.  So
            is every entry that a caller kept from an endpoint under the
            ``claude-*`` name reads (:attr:`ModelInfo.catalog_measured`,
            :func:`_lookup_model_info`): that endpoint may be priced like
            this profile, which would then be taken for a seed and scaled
            a second time.  A ``claude-*`` name that only the registry
            gives an entry is no measure for them
            (:func:`_catalogs_claude_entry`).
    """
    factor = bedrock_price_factor(name)
    if factor == 1.0:
        return
    # The direct ``claude-*`` entry only (not :func:`bedrock_catalog_name`,
    # whose OpenRouter-twin fallback uses a helper defined further down
    # this module while the loop below runs at import).
    if shipped:
        catalog = _catalogs_claude_entry(name)
    else:
        catalog = MODEL_INFO.get(bedrock_claude_name(name, loaded=True) or "")
    if catalog is None or catalog is info:
        return
    if (info.input_price_per_1M, info.output_price_per_1M) != (
        catalog.input_price_per_1M,
        catalog.output_price_per_1M,
    ):
        return
    scaled = _scaled_prices(info, factor)
    for field in _PER_1M_PRICE_FIELDS:
        setattr(info, field, getattr(scaled, field))
    info.prompt_tiers = scaled.prompt_tiers


def _normalize_entry(name: str, info: ModelInfo, shipped: bool = False) -> None:
    """Apply the load-time price rules to one catalog entry (in place).

    Provider cache prices (:func:`_apply_cache_pricing`), then the
    Bedrock geographic premium (:func:`_apply_bedrock_premium`, which
    *shipped* is for): run for every entry at import, for the catalog's
    own entry of a name the registry overrides, for the copy of a
    Bedrock profile kept beside it (:func:`_keep_catalog_measured`), and
    for a registry entry looked up after start.
    """
    _apply_cache_pricing(name, info)
    _apply_bedrock_premium(name, info, shipped)


def _keep_catalog_measured(name: str, info: ModelInfo) -> None:
    """Keep a copy of a Bedrock profile's entry to measure against the catalog's own model.

    :func:`_apply_bedrock_premium` measures a profile against its
    ``claude-*`` entry.  Where the registry shaped that entry
    (:func:`_shaped_by_registry`), the profile's loaded prices depend on
    an entry that a guest of the machine does not read while they are
    kept from an endpoint under the ``claude-*`` name.  Such a guest
    reads the copy kept here (:func:`_callers_entry`), which is measured
    against the catalog's own ``claude-*`` entry.

    Args:
        name: The MODEL_INFO key.
        info: Its loaded entry, not normalized yet.
    """
    if bedrock_price_factor(name) != 1.0:
        direct = MODEL_INFO.get(bedrock_claude_name(name, loaded=True) or "")
        if direct is not None and _shaped_by_registry(direct):
            info.catalog_measured = copy.copy(info)


for _name, _info in MODEL_INFO.items():
    _keep_catalog_measured(_name, _info)
    _normalize_entry(_name, _info)
    for _kept in (_info.catalog_own, _info.catalog_measured):
        if _kept is not None:
            _normalize_entry(_name, _kept, shipped=True)


def _strip_provider_prefix(model_name: str) -> str:
    """Strip harbor-style provider prefixes that duplicate KISS's own routing.

    Harbor (and other frameworks) pass model names as ``provider/model``
    (e.g. ``openai/gpt-5.4``, ``anthropic/claude-opus-4-6``,
    ``google/gemini-2.5-pro``).  KISS already routes by the model name
    itself (``gpt-*`` → OpenAI, ``claude-*`` → Anthropic, etc.), so the
    provider prefix is redundant and must be stripped.

    A prefix that KISS uses for its own routing (``openrouter/``) is NOT
    stripped: the ``model()`` dispatch chain handles it.  Nor is the
    ``openai/`` of ``openai/gpt-oss-*``: OpenAI's API does not serve its
    open-weight models, so the bare name must not route there.

    Args:
        model_name: Model name, possibly with a ``provider/`` prefix.

    Returns:
        The model name with redundant provider prefix stripped.
    """
    strip_prefixes = ("openai/", "anthropic/", "google/")
    for prefix in strip_prefixes:
        if model_name.startswith(prefix):
            bare = model_name[len(prefix) :]
            if bare.startswith(("claude-", "gemini-")) or (
                bare.startswith(_OPENAI_PREFIXES) and not bare.startswith("gpt-oss")
            ):
                return bare
    return model_name


def _guests_registry() -> dict[str, Any] | None:
    """Return the registry by one reading of it, for what lists many models for a guest.

    :func:`_callers_entry` reads the registry for each name a custom
    model shaped when a guest of the machine asks.  What asks it about
    many names at once (a list, a ranking) reads the registry here
    once and hands it on with each name.  ``None`` when nobody is
    current (:func:`kiss.core.user_context.current`): the machine's
    owner, the one user, whom :func:`_callers_entry` answers without
    the registry.
    """
    return _read_my_models() if user_context.current() is not None else None


def _entry_stated_now(name: str, info: ModelInfo, registered: dict[str, Any]) -> ModelInfo | None:
    """Return the entry the next start loads for the registry's model under the catalog name *name*.

    For a caller whose request for *name* goes to the endpoint the
    registry holds under that very name, while the table was loaded with
    another endpoint's entry under it (an alias mirrors its base's,
    :func:`_sync_alias_transport_flags`) that the caller may not read.
    The prices and sizes are those the registry states for the endpoint
    the request is sent to, and the name stays the alias the catalog
    lists it as (:func:`_alias_override`; the marker and the level of
    the loaded entry are the catalog's).

    Args:
        name: The model name.
        info: The entry the table was loaded with under it.
        registered: The registry as the caller read it, which holds *name*.

    Returns:
        The entry, or ``None`` for a malformed one: no model is known
        under the name, as when such an entry is looked up after the
        start (:func:`_lookup_model_info`).
    """
    entry = _alias_override(registered[name], info.alias_of, info.thinking)
    try:
        built = _build_model_info_entry(entry)
    except (KeyError, TypeError, ValueError):
        return None
    _normalize_entry(name, built, _claude_entry_withheld(name, registered))
    return built


def _read_per_caller(info: ModelInfo) -> bool:
    """Report whether whoever is current may read another entry than the loaded *info*.

    A guest of the machine, of a name the registry shaped
    (:func:`_shaped_by_registry`) or of a Bedrock profile measured
    against such a name (:attr:`ModelInfo.catalog_measured`): what
    :func:`_callers_entry` reads the registry for.
    """
    return user_context.current() is not None and (
        _shaped_by_registry(info) or info.catalog_measured is not None
    )


def _callers_entry(name: str, registered: dict[str, Any] | None = None) -> ModelInfo | None:
    """Return the entry the table was loaded with under *name*, as whoever is current reads it.

    The loaded entry, for everybody, while the name is on no endpoint of
    ``MY_MODELS.json`` that the caller is kept from: the catalog's, what
    the registry states of a provider's model, or a custom model the
    caller may use.  A guest of the machine who is kept from an endpoint
    under the name (:func:`_endpoint_withheld`) reads the catalog's own
    entry instead (:attr:`ModelInfo.catalog_own`), which is what their
    request, sent to the provider, is charged; a custom model of the
    registry alone is not there for them.  A Bedrock profile's prices are
    measured against its ``claude-*`` entry: a guest kept from an
    endpoint under that name reads the profile as measured against the
    catalog's own ``claude-*`` entry
    (:attr:`ModelInfo.catalog_measured`).  So a guest who is kept from
    every custom model the table was loaded with reads it as the same
    machine loads it without them; one who may use some of them is
    answered name by name.  Nobody is kept from anything on a machine of
    one user, nor is the owner of one that has guests: with nobody
    current (:func:`kiss.core.user_context.current`) the loaded entry is
    the answer and the registry is not read.

    What lists, ranks and estimates by the table (the model picker, the
    routers) reads this, and with it a custom model the registry has
    dropped since the table was loaded, as ever;
    :func:`_loaded_model_info` is what a model is looked up and built by.

    Args:
        name: A model name.
        registered: The registry as the caller read it
            (:func:`_read_my_models`, :func:`_guests_registry`); read
            here when omitted and needed.

    Returns:
        The :class:`ModelInfo`, or ``None``: the table has no such name,
        or the caller is kept from the custom model it is.
    """
    info = MODEL_INFO.get(name)
    # Nobody current is asked first, here: a model list asks of each of its
    # several hundred names three times, and nothing more of them for the owner.
    if info is None or user_context.current() is None or not _read_per_caller(info):
        # Also a catalog name the registry gave an endpoint after the table
        # was loaded: its loaded entry is the catalog's own.
        return info
    by_registry = _shaped_by_registry(info)
    if registered is None:
        registered = _read_my_models()
    if _endpoint_withheld(name, registered):
        # Nothing, for a name of the registry alone.  A profile the registry did
        # not shape is the loaded one, as measured against the catalog's own
        # ``claude-*`` entry.
        return info.catalog_own if by_registry else info.catalog_measured
    if _loaded_entry_withheld(name, registered):
        # On an endpoint of its own that the caller may use: the entry the name
        # was loaded with is another endpoint's, which they may not read.
        return _entry_stated_now(name, info, registered)
    if info.catalog_measured is not None and _claude_entry_withheld(name, registered):
        return info.catalog_measured
    return info


def _loaded_model_info(
    name: str, registered: dict[str, Any] | None = None, unchanged: bool = False
) -> ModelInfo | None:
    """Return the entry *name* was loaded with, unless its registration is gone.

    An entry loaded from ``MY_MODELS.json`` alone is a custom model, which
    the settings panel may delete or rename while the daemon runs.  It
    counts only while the registry, read as it is NOW, still holds the
    name: the loaded table kept a removed model selectable until the next
    start, and a task then ran it against the vendor its name routes to.
    An entry of the catalog, overridden by the registry or not, is the
    one loaded at start; where the registry, as it is NOW, gives the name
    to an endpoint that is withheld from the caller
    (:func:`_registered_endpoint`,
    :func:`kiss.core.model_access.custom_model_usable`), it is the
    catalog's own (:func:`_catalog_under_registry`): the call goes to the
    provider the name routes to, which does not charge the prices the
    registry states for the endpoint.

    The answer is the one for whoever is current (:func:`_callers_entry`,
    which decides by :func:`_endpoint_withheld`): the catalog's own entry
    is also what a guest of the machine reads who was kept from the
    endpoint the entry was loaded from, once the registry has dropped
    that model or states something else of it.

    The panel can also edit the model, or give its name to another one (a
    delete, then a rename onto it).  What the name is registered as is
    then the new entry, so a caller that answers by the entry (its
    prices, context length, transport) asks for an *unchanged* one and
    reads a changed one from the registry, as it does a model added
    after start (:func:`_lookup_model_info`): the loaded entry paired
    the new model's endpoint with the old one's prices.

    A guest of the machine reads the registry without the custom models
    they are kept from (:func:`_usable_entry`).  So a name the registry
    stated without an endpoint when the table was loaded, and has put on
    such an endpoint since, is gone for that guest as it is for everybody
    once the statement is deleted: whether the owner made it a custom
    model or deleted it does not show.

    Args:
        name: A model name.
        registered: The registry as read by a caller that walks the table
            (:func:`_read_my_models`); read here when omitted.
        unchanged: Count a custom model only while the registry holds
            the very entry it was loaded from.

    Returns:
        The :class:`ModelInfo` the caller is priced and sized by, or ``None``.
    """
    info = MODEL_INFO.get(name)
    if info is not None and info.registry_entry is not None:
        if registered is None:
            registered = _read_my_models()
        entry = _usable_entry(registered, name)
        if entry is None or (unchanged and entry != info.registry_entry):
            return None
    return _callers_entry(name, registered)


def is_known_model(model_name: str) -> bool:
    """Whether *model_name* has catalog or ``MY_MODELS.json`` metadata (pricing, context).

    Args:
        model_name: Name of the model (with or without provider prefix).

    Returns:
        True when the catalog or the registry, as it is now, holds the
        name: :func:`calculate_cost` then prices the name.  A model built
        while it was held stays priced by the entry it was built with
        (:func:`_name_and_info`).
    """
    return _lookup_model_info(model_name) is not None


def get_model_prices(
    model_name: str, registered: dict[str, Any] | None = None
) -> tuple[float, float]:
    """Return the input and output price of *model_name*, in USD per 1M tokens.

    The base rates of the entry :func:`calculate_cost` bills the name by
    (the one rule of :func:`_lookup_model_info`: the loaded catalog, else
    ``MY_MODELS.json`` as it is now), so a price shown for a model is the
    price a run on it pays.  They are the caller's: a guest of the machine
    who is kept from an endpoint its owner registered under the name gets
    the prices of the provider's model, which their request is charged.

    Args:
        model_name: Name of the model (with or without provider prefix).
        registered: The registry (``MY_MODELS.json``) as read by a caller
            that prices many models by one reading of it
            (:func:`_guests_registry`); read when the name needs it when
            omitted.

    Returns:
        ``(input, output)``; ``(0.0, 0.0)`` for a model without pricing.
    """
    info = _lookup_model_info(model_name, registered)
    if info is None:
        return 0.0, 0.0
    return info.input_price_per_1M or 0.0, info.output_price_per_1M or 0.0


def _unlisted_alias_base(model_name: str, registered: dict[str, Any] | None = None) -> str:
    """Return the name an effort alias the catalog does not list is sent as.

    ``-xhigh`` comes off any name that is not a model id of its own
    (:func:`_strip_thinking_alias`).  A ``bedrock/<id>-<level>`` name
    loses any level: :func:`bedrock_model_id` sends ``<id>`` whatever the
    level, whether or not the catalog lists that alias
    (``bedrock/us.openai.gpt-5.4-high`` goes out as ``us.openai.gpt-5.4``,
    which Bedrock serves), so the request is the base profile's and so is
    its price.

    Args:
        model_name: A name with no entry of its own.
        registered: The registry as the caller read it; read by
            :func:`_strip_thinking_alias` when omitted.

    Returns:
        The base name, or *model_name* itself when it is no such alias.
    """
    base = _strip_thinking_alias(model_name, registered)
    if base != model_name:
        return base
    split = _split_bedrock_name(model_name) or _split_bedrock_openai_name(model_name)
    if split is not None and split[2]:
        return BEDROCK_PREFIX + split[0]
    return model_name


def _registered_profile(model_name: str, registered: dict[str, Any]) -> str | None:
    """Return the Bedrock profile of the registry that the effort alias *model_name* runs as.

    A ``bedrock/<id>-<level>`` alias with no entry of its own is sent as
    ``<id>`` (:func:`_unlisted_alias_base`).  Where the registry holds
    that profile, its entry states what a request to it costs and how
    long it may be.  The ``claude-*`` or ``gpt-*`` alias that a Bedrock
    name is otherwise priced as (:func:`bedrock_catalog_name`) holds the
    provider's list rate: by it the alias cost another price than the
    profile it was sent as.

    A profile on an endpoint of its own is the alias's only when the
    alias is sent there too, which is by :func:`_strip_thinking_alias`
    (:func:`_registered_endpoint`): any other level suffix goes to
    Bedrock itself, which does not charge the endpoint's prices.

    Args:
        model_name: A name the table was not loaded with.
        registered: The registry as the caller read it.

    Returns:
        The profile's name, or ``None``: the name is no ``bedrock/`` one,
        the registry holds it itself (explicit wins), it is no alias, the
        registry holds no entry of its base that the caller may use
        (:func:`_usable_entry`), or that entry's endpoint is not where
        the alias is sent.
    """
    if (
        not model_name.startswith(BEDROCK_PREFIX)
        or _usable_entry(registered, model_name) is not None
    ):
        return None
    profile = _unlisted_alias_base(model_name, registered)
    entry = _usable_entry(registered, profile) if profile != model_name else None
    if entry is None:
        return None
    routed = _strip_thinking_alias(model_name, registered) == profile
    return profile if routed or not _entry_str(entry, "endpoint") else None


def _priced_alias_target(
    model_name: str, entry: dict[str, Any], registered: dict[str, Any]
) -> ModelInfo | None:
    """Return the registry entry of the model that the unpriced alias *model_name* is sent as.

    An effort alias the registry holds with an endpoint and an
    ``alias_of`` marker goes out to that endpoint as the model the
    marker names (:func:`_strip_thinking_alias`).  Where its entry
    states no price and the registry prices that model on the same
    endpoint, the request costs what that entry says.  Any other rule
    prices the alias's name, not what was sent: the list rate of the
    ``claude-*`` key a ``bedrock/`` name is priced as, or of a
    harbor-stripped name.

    The entry is built from the registry as it is now, as a model added
    since the start is (:func:`_lookup_model_info`), so a marked model
    that the catalog lists too is priced as registered, not as shipped.
    It is marked as the model sent, whose long-prompt tier is the
    alias's (:func:`_long_context_uplift`), and states no ``thinking``
    level or ``openrouter_fallback``, which are the marked model's own.

    Args:
        model_name: A name whose own registry entry cannot be built.
        entry: That entry.
        registered: The registry as the caller read it.

    Returns:
        The entry, or ``None``: the alias's entry names no endpoint
        (Bedrock or the provider itself is sent the name's own model),
        it is no alias, or the registry holds no entry of the marked
        model on that endpoint that states its prices.
    """
    endpoint = _entry_str(entry, "endpoint")
    sent = _strip_thinking_alias(model_name, registered) if endpoint else model_name
    target = _usable_entry(registered, sent) if sent != model_name else None
    if target is None or _entry_str(target, "endpoint") != endpoint:
        return None
    try:
        info = _build_model_info_entry(target)
    except (KeyError, TypeError, ValueError):
        return None
    _normalize_entry(sent, info, _claude_entry_withheld(sent, registered))
    info.alias_of = sent
    info.thinking = None
    info.openrouter_fallback = None
    return info


def _lookup_model_info(
    model_name: str, registered: dict[str, Any] | None = None, aws_region: str | None = None
) -> ModelInfo | None:
    """Return the catalog entry for *model_name*, or ``None`` when unknown.

    The one lookup rule shared by :func:`calculate_cost`,
    :func:`get_fallback_model` and :func:`get_max_context_length`: the
    name is tried as given, then in its harbor-stripped form (see
    :func:`_strip_provider_prefix`), so callers may pass either; a
    ``bedrock/`` name is priced as its ``claude-*`` catalog key (see
    :func:`bedrock_catalog_name`), without that key's
    ``openrouter_fallback``, which is the direct model's: a Bedrock name
    has the twin :func:`openrouter_twin` derives, listed or not.

    A name outside the loaded catalog is looked up in ``MY_MODELS.json``
    as it is NOW: the catalog is built once at import, so a settings-panel
    custom model saved later would otherwise be unknown to the running
    daemon (no pricing, no context length) until a restart.  Bundled
    entries are never shadowed this way; a registry edit of a bundled
    name takes effect on the next start, as before.  A custom model
    loaded at import is unknown again once the registry drops its name,
    and is the registry's entry once that is no longer the one it was
    loaded from (:func:`_loaded_model_info`); a model built on it keeps
    the entry it was built with (:func:`_name_and_info`).  A prefixed name
    registered under itself (``openai/gpt-6-astra`` for a gateway that
    uses that id) is priced by its own entry, hot-added or loaded, not
    by the bundled entry of its stripped form, as the :func:`model`
    factory keeps that name for the adapter that bills under it.

    A name with no entry of its own that :func:`_unlisted_alias_base`
    maps to another (``codex/gpt-6-astra-xhigh`` or
    ``bedrock/us.openai.gpt-5.4-high``, effort aliases the catalog does
    not list) is that base model: every adapter sends the
    base id, so the run is sized and billed by the base's entry.  The
    base's ``thinking`` level is left out, as the catalog lists no
    level for the alias (a custom entry seeded from it must not ask
    for the base's), and so is its ``openrouter_fallback``: the alias's
    twin keeps the level where OpenRouter lists it (see
    :func:`openrouter_twin`).  So is an alias of a Bedrock profile the
    registry holds (:func:`_registered_profile`), although the catalog
    lists the ``claude-*`` alias it would otherwise be priced as, and an
    alias whose own entry states no price but sends its endpoint a model
    the registry prices there (:func:`_priced_alias_target`).

    Args:
        model_name: Name of the model (with or without provider prefix).
        registered: The registry as read by a caller that takes several
            answers from one reading (:func:`model`); read here when
            omitted.
        aws_region: The AWS region an in-region ``bedrock/`` id is priced
            for (see :func:`bedrock_price_factor`); the configured one
            when omitted.

    Returns:
        The matching :class:`ModelInfo`, or ``None``.
    """
    info = _loaded_model_info(model_name, registered, unchanged=True)
    if info is not None:
        return info
    # One reading for what follows: the key a Bedrock id is priced as included.
    my_models = _read_my_models() if registered is None else registered
    bare = bedrock_catalog_name(model_name, my_models) or _strip_provider_prefix(model_name)
    info = _loaded_model_info(bare, my_models, unchanged=True)
    # A custom model the caller is kept from is not in the registry for them.
    key = model_name if _usable_entry(my_models, model_name) is not None else bare
    entry = _usable_entry(my_models, key) if info is None or key == model_name else None
    if entry is not None:
        try:
            built: ModelInfo | None = _build_model_info_entry(entry)
        except (KeyError, TypeError, ValueError):
            built = None
        if built is not None:
            # Same normalization the import-time catalog gets, so a
            # hot-added custom model bills cache hits at the
            # provider's discount instead of the full input price
            # until the next restart.
            _normalize_entry(key, built, _claude_entry_withheld(key, my_models))
            if key == model_name:
                # An entry registered under the name itself holds the
                # prices that name pays (a seeded ``bedrock/`` entry is
                # scaled already).
                return built
            info = built
    if entry is not None and key == model_name:
        # The name's own entry states no price: one that does was returned above.
        target = _priced_alias_target(model_name, entry, my_models)
        if target is not None:
            return target
    profile = _registered_profile(model_name, my_models)
    if info is None or profile is not None:
        # A registered entry that cannot be built stays unknown.
        base = profile or (
            model_name if entry is not None else _unlisted_alias_base(model_name, my_models)
        )
        if base == model_name:
            return None
        info = _lookup_model_info(base, my_models, aws_region)
        if info is not None and (info.thinking is not None or info.openrouter_fallback):
            info = copy.copy(info)
            info.thinking = None
            info.openrouter_fallback = None
        return info
    if info.openrouter_fallback and model_name.startswith(BEDROCK_PREFIX):
        info = copy.copy(info)
        info.openrouter_fallback = None
    # Resolved through the ``claude-*`` key: a geographic or in-region
    # Bedrock profile pays Bedrock's premium over that entry.
    return _scaled_prices(info, bedrock_price_factor(model_name, aws_region))


def bedrock_rebill_for_region(model: Model, aws_region: str) -> None:
    """Price *model* for the AWS region its client is being built for.

    A model is billed by the entry it was built with, which
    :func:`model` priced for the region configured at that moment (an
    in-region Bedrock id pays AWS GovCloud's rates when that region is
    ``us-gov-*``, see :func:`_bedrock_in_govcloud`).  The Bedrock
    adapters read the region again each time they build or reuse their
    client, so a region saved in between would leave the client in one
    AWS partition and the prices in the other.  They call this with the
    region the client is built from: when it changes what the name
    costs, the entry is looked up again for that region.  Any other
    model keeps its entry: a profile id or an ARN names its geography
    itself, and a model :func:`model` did not build is looked up by name
    when it is billed.

    Args:
        model: A ``bedrock/`` model.
        aws_region: The region its client is built from.
    """
    built_for = model.info_aws_region
    name = model.model_name
    if built_for is None or bedrock_price_factor(name, built_for) == bedrock_price_factor(
        name, aws_region
    ):
        return
    info = _lookup_model_info(name, aws_region=aws_region)
    if info is not None:
        model.info = info
        model.info_aws_region = aws_region


def _name_and_info(model: str | Model) -> tuple[str, ModelInfo | None]:
    """Return the name of *model* and the entry it is billed and sized by.

    A registry edit is not a Stop.  A model that is running when the
    settings panel deletes or renames its entry, or while
    ``MY_MODELS.json`` cannot be read, still returns answers the provider
    charges for, at the prices of the endpoint it was built for: it keeps
    the entry the :func:`model` factory routed it by (:attr:`Model.info`)
    for as long as it lives, on whichever thread it runs.  A name is
    looked up in the registration as it is now, so a deleted model is
    unknown to new work at once, although a model built on it may still
    be referenced.

    Args:
        model: A model name (with or without provider prefix), or a model.

    Returns:
        The name, and its :class:`ModelInfo` or ``None`` when unknown.  A
        model without an entry (built directly, or under a name unknown
        then) is looked up by its name.
    """
    if isinstance(model, str):
        return model, _lookup_model_info(model)
    # Duck-typed model stand-ins may predate the attribute.
    info: ModelInfo | None = getattr(model, "info", None)
    if info is None:
        info = _lookup_model_info(model.model_name)
    return model.model_name, info


def _is_registered_endpoint_model(
    model_name: str, registered: dict[str, Any] | None = None
) -> bool:
    """Return whether *model_name* is EXACTLY a ``MY_MODELS.json`` model with an endpoint.

    Read live (as :func:`_lookup_model_info` reads the registry), so a
    model added after the daemon started counts.

    Args:
        model_name: The full name as passed to the :func:`model` factory.
        registered: The registry as the caller read it; read here when omitted.

    Returns:
        ``True`` when the registry holds that key with an ``endpoint``
        the caller may use (:func:`_usable_entry`).
    """
    if registered is None:
        registered = _read_my_models()
    entry = _usable_entry(registered, model_name)
    return entry is not None and bool(_entry_str(entry, "endpoint"))


def _wants_responses_api(info: ModelInfo | None, model_config: dict[str, Any] | None) -> bool:
    """Decide whether the factory should build the v2 (Responses API) adapter.

    The caller's ``model_config["use_responses_api"]`` wins in either
    direction when present.  Otherwise the decision is the model's catalog
    ``use_responses_api`` flag, written by
    ``scripts/update_responses_api_support.py`` only after the model passed a
    live probe through ``/v1/responses`` (plain generation, plus a tool
    round-trip for function-calling models).  Generated ``-{level}`` thinking
    aliases carry the flag themselves (the alias entry mirrors its base), so
    the catalog entry suffices.

    Args:
        info: The model's catalog entry, or None for an unknown model.
        model_config: The caller-supplied model configuration, if any.

    Returns:
        True when the model should be built as ``OpenAICompatibleModel2``.
    """
    if model_config is not None:
        flag = model_config.get("use_responses_api")
        if flag is not None:
            return bool(flag)
    return info is not None and info.use_responses_api is True


def _registered_provider_for_exact_base_url(
    base_url: str,
) -> OpenAICompatibleProvider | None:
    """Return the vendor whose default endpoint IS *base_url* exactly.

    Exact match (modulo a trailing slash), not the substring match of
    :func:`openai_compatible_provider_for_base_url`: a wire-test capture
    server whose URL merely embeds a vendor host as a path segment is a
    custom gateway with unknown ``/v1/responses`` support, and must not
    inherit the catalog's live-verified transport flag.

    Args:
        base_url: The ``model_config["base_url"]`` override.

    Returns:
        The matching provider, or None for custom gateways.
    """
    normalized = base_url.rstrip("/")
    for provider in OPENAI_COMPATIBLE_PROVIDERS:
        if normalized == provider.base_url.rstrip("/"):
            return provider
    return None


def _builds_responses_adapter(
    model_name: str,
    info: ModelInfo | None,
    registered: dict[str, Any],
    model_config: dict[str, Any] | None,
) -> bool:
    """Decide whether an OpenAI-compatible model is built as the Responses (v2) adapter.

    The one transport rule of the :func:`model` factory, which the
    sub-agent dispatch check reads too (the two APIs spell the effort
    differently, see
    :func:`~kiss.core.models.model_families.same_model_and_effort`).

    An explicit config flag always decides the transport.  Without an
    endpoint of the caller's (``base_url``) the catalog's live-verified
    flag decides (:func:`_wants_responses_api`).  With one, that flag
    applies only when the override IS the default endpoint of the SAME
    vendor the model name routes to (e.g. a model switch that carries
    the provider base_url along to preserve a per-task API key): the
    probe verified that exact model/endpoint pair.  Any other endpoint
    (a custom gateway, or a different vendor's default URL) has
    unverified /v1/responses support for this model and stays on the v1
    adapter; that holds for a ``MY_MODELS.json`` entry of a
    vendor-routed name too, whose seeded flag is a copy of the catalog's
    (see :func:`_seed_new_custom_entry`).  A name no vendor routes has no
    catalog but its own entry, so that entry's flag, written by the user
    for the endpoint it names, decides there.

    Args:
        model_name: The name as :func:`model` resolved it.
        info: Its registration; ``None`` for an unknown name.
        registered: The registry as the caller read it.
        model_config: The caller-supplied model configuration, if any.
    """
    if not model_config or "base_url" not in model_config:
        return _wants_responses_api(info, model_config)
    flag = model_config.get("use_responses_api")
    if flag is not None:
        return bool(flag)
    vendor = _match_openai_compatible_provider(model_name)
    own_endpoint = vendor is None and _is_registered_endpoint_model(model_name, registered)
    if own_endpoint and info is not None:
        return bool(info.use_responses_api)
    return (
        vendor is not None
        and _registered_provider_for_exact_base_url(model_config["base_url"]) is vendor
        and _wants_responses_api(info, None)
    )


KEYLESS_ENDPOINT_TOKEN = "no-key"
"""Bearer token sent to a ``base_url`` override when no API key is configured.

The OpenAI SDK refuses an empty key at client construction (``Missing
credentials``), while key-less local servers (ollama, vLLM, llama.cpp)
accept and ignore any bearer value.
"""


def _endpoint_api_key(base_url: str) -> str:
    """Return the bearer token for a ``base_url`` override that names no ``api_key``.

    A registered vendor's own host (the URL's parsed hostname, never a
    path segment or look-alike host) gets that vendor's configured key.
    Every other endpoint (a local server, a gateway) gets
    :data:`KEYLESS_ENDPOINT_TOKEN`: a secret is only ever sent to the
    host it was configured for, never guessed from a model name.

    Args:
        base_url: The ``model_config["base_url"]`` override.

    Returns:
        A non-empty bearer token.
    """
    hostname = urlsplit(base_url).hostname or ""
    for vendor in OPENAI_COMPATIBLE_PROVIDERS:
        if hostname == vendor.host:
            key = getattr(config_module.DEFAULT_CONFIG, vendor.api_key_name, "")
            return str(key) or KEYLESS_ENDPOINT_TOKEN
    return KEYLESS_ENDPOINT_TOKEN


def model(
    model_name: str,
    model_config: dict[str, Any] | None = None,
    token_callback: TokenCallback | None = None,
    thinking_callback: ThinkingCallback | None = None,
    registered: dict[str, Any] | None = None,
) -> Model:
    """Get a model instance based on model name prefix.

    Args:
        model_name: The name of the model (with provider prefix if applicable).
            Accepts harbor-style ``provider/model`` names (e.g.
            ``openai/gpt-5.4``, ``anthropic/claude-opus-4-6``) — the
            redundant provider prefix is stripped automatically, unless
            the full name is a registered model (a ``MY_MODELS.json``
            custom model such as ``openai/gpt-5-custom``) and the
            stripped one is not.
            ``bedrock/<Bedrock model or inference-profile id>`` (e.g.
            ``bedrock/us.anthropic.claude-opus-4-6-v1:0``,
            ``bedrock/us.openai.gpt-6-astra``) runs the Claude or
            OpenAI GPT model through Amazon Bedrock.
        model_config: Optional dictionary of model configuration parameters.
            If it contains "base_url", routing is bypassed and an
            OpenAI-compatible adapter is built with that base_url and
            optional "api_key" (absent: see :func:`_endpoint_api_key`).
            "use_responses_api" selects the transport for OpenAI-compatible
            models: True builds the v2 Responses-API adapter
            (OpenAICompatibleModel2), False forces the Chat Completions v1
            adapter, and when absent the model's catalog ``use_responses_api``
            flag (live-verified by ``scripts/update_responses_api_support``)
            decides — for a "base_url" override the catalog flag is honored
            only when the URL is exactly a registered vendor's default
            endpoint (custom gateways stay on v1).
            For a catalog entry flagged ``"dec": true`` (OpenRouter
            decisions models such as ``openrouter/~typesafe/jev-latest``)
            a :class:`~kiss.core.models.decisions_model.DecisionsModel` is
            built instead; "base_url" then names the API root whose
            ``/alpha/decisions`` endpoint is called, and "questions" is the
            question set its ``generate()`` asks.
        token_callback: Optional callback invoked with each streamed text token.
        thinking_callback: Optional callback invoked with ``True`` when a
            thinking block starts and ``False`` when it ends.
        registered: The registry as read by a caller that took the
            "base_url" of *model_config* from it
            (:func:`custom_model_config`): the model is then built by
            the entry that endpoint is of, whatever the registry says
            of the name by now.  Read here when omitted.

    Returns:
        Model: An appropriate Model instance for the specified model.

    Raises:
        KISSError: If the model name is not recognized.
    """
    # One reading of the registry decides the name, the route and the
    # entry of the model: an edit that lands meanwhile cannot leave a
    # gateway's id billed at the prices of its bundled twin.
    if registered is None:
        registered = _read_my_models()
    model_name = _trimmed_name(model_name, registered)
    bare = _strip_provider_prefix(model_name)
    if (
        bare != model_name
        and not (
            model_config
            and model_config.get("base_url")
            and _is_registered_endpoint_model(model_name, registered)
        )
        and (
            _lookup_model_info(bare, registered) is not None
            or _lookup_model_info(model_name, registered) is None
        )
    ):
        # A harbor-style ``openai/gpt-6-astra`` is the bundled
        # ``gpt-6-astra`` — unless that exact name is a ``MY_MODELS.json``
        # model with its own endpoint and the call routes to an endpoint:
        # then the name is the id that gateway expects and the entry's
        # prices are what it charges, so neither is replaced by the
        # bundled entry's.
        model_name = bare
    # Read once: the region an in-region Bedrock id is priced for is the
    # one recorded with the entry (see bedrock_rebill_for_region).
    aws_region = config_module.DEFAULT_CONFIG.AWS_REGION
    info = _lookup_model_info(model_name, registered, aws_region)
    # What _build_model asks model_access about, as it is before an adapter
    # takes its own fields out of the configuration (see Model.built_for).
    access = (model_name, None if model_config is None else dict(model_config))
    built = _build_model(
        model_name, info, registered, model_config, token_callback, thinking_callback
    )
    # What the model is billed and sized by from here on (see _name_and_info).
    built.info = info
    built.info_aws_region = aws_region
    built.access = access
    return built


_BINDING_FIELDS = ("base_url", "api_key", "bedrock")
"""The adapters' constructor parameters that say where a model's requests go, and as whom."""
_CLIENT_FIELDS = ("client", "_client_inputs", "_http_client", "_built_for")
"""What goes with an adapter's SDK client: the client, what it was built from, Gemini's pool,
and the note of whose credential it sends (``Model.built_for``)."""
_NAME_FIELDS = ("info", "info_aws_region", "_api_model_name", "_catalog_model_name")
"""What an adapter made of its model's name when it was built: the catalog entry, the id sent."""


def _keep_client(
    model: Model,
    info: ModelInfo | None,
    aws_region: str | None,
    inputs: tuple[Any, ...],
    build: Callable[[], Any],
) -> None:
    """``Model._reuse_client`` of a model that sends through another's client: it keeps that client.

    An adapter that reads its account settings again before every
    request (GPT on Bedrock: region and credentials) would otherwise
    leave the client for one built from what the settings name by now.
    The request then goes where that client sends it, so the model is
    billed by the entry it was bound with (*info*, *aws_region*), not
    by the prices of the region the adapter just read.  A model whose
    adapter dropped the client (to abort a request) builds one as any
    model does.  So does one whose adapter has read the other party's
    credential by now (``Model._note_reading``): the client it was
    handed is closed, and the one it builds goes back in its place
    (:func:`share_client`).  Either way it asks first whether its
    request may leave (``Model._require_access``), as the model it is
    bound like does.
    """
    model._note_reading(inputs)
    model._require_access()
    if model.client is None:
        model.client, model._client_inputs = build(), inputs
    else:
        model.info, model.info_aws_region = info, aws_region


def share_client(source: Model, target: Model) -> None:
    """Have *target* send through the SDK client *source* holds, in whatever state that is.

    The client fixes what no request names again: the endpoint's URL,
    the key or token, the default headers (a gateway's own), the
    proxies.  No client is shared as well: an OpenAI-compatible adapter
    that aborted a request has closed its client, and the model handed
    that state builds a new one from its own fields, as after an abort
    of its own.

    The note of whose credential the client sends goes with it
    (``Model.built_for``): a model that readied a client of its own
    may have taken the note again from what its adapter read for that
    client, and *target* is asked by the note of the client it holds.

    Args:
        source: The model whose client is used from now on.
        target: A model of the same adapter class.
    """
    for field in _CLIENT_FIELDS:
        if hasattr(source, field):
            setattr(target, field, getattr(source, field))


def bound_like(live: Model, model_name: str, model_config: dict[str, Any]) -> Model:
    """Return a model named *model_name* whose requests go where *live*'s go, as *live* sends them.

    For a call made on behalf of the task *live* runs by another model
    of its provider (a progress summary): the adapter class, the
    endpoint, the credential and the SDK client are read from *live*
    itself.  Nothing is looked up for the new model, as :func:`model`
    would: not the routing of its name, not the registry, not the
    settings, not the environment, which may name another endpoint or
    account by now.  The caller returns the client when its call is
    done (:func:`share_client`).

    A model of *live*'s own name sends the id and is billed by the
    entry *live* was built with, whatever the registry says of that
    name by now; another name is resolved as its adapter resolves any
    name, and looked up when it is billed (:func:`_name_and_info`).

    The new model sends *live*'s credential, so it is *live*'s to send
    for: it carries what the factory noted on *live*
    (``Model.built_for``, which goes with the client) and asks before
    each request what *live* asks, under *live*'s name.

    Args:
        live: The model that makes the task's calls.
        model_name: The name the new model sends, of the same provider.
        model_config: The new model's configuration; what of it routes
            a request is the caller's to take from *live*'s.
    """
    accepted = inspect.signature(type(live).__init__).parameters
    binding = {field: getattr(live, field) for field in _BINDING_FIELDS if field in accepted}
    twin = type(live)(model_name=model_name, model_config=model_config, **binding)
    twin.send_once = live.send_once
    twin._access = live._access
    share_client(live, twin)
    if model_name == live.model_name:
        for field in _NAME_FIELDS:
            if hasattr(live, field):
                setattr(twin, field, getattr(live, field))
    twin._reuse_client = functools.partial(  # type: ignore[method-assign]
        _keep_client, twin, twin.info, twin.info_aws_region
    )
    return twin


def _build_model(
    model_name: str,
    info: ModelInfo | None,
    registered: dict[str, Any],
    model_config: dict[str, Any] | None,
    token_callback: TokenCallback | None,
    thinking_callback: ThinkingCallback | None,
) -> Model:
    """Build the adapter *model_name* routes to: the dispatch of :func:`model`.

    Args:
        model_name: The name as :func:`model` resolved it.
        info: Its registration as it is now; ``None`` for an unknown name.
        registered: The registry as :func:`model` read it.
        model_config: As for :func:`model`.
        token_callback: As for :func:`model`.
        thinking_callback: As for :func:`model`.

    Returns:
        Model: The adapter instance.

    Raises:
        KISSError: If no route takes the name, or the caller is a guest
            of the machine who has no key for the call
            (:func:`kiss.core.model_access.model_refusal`): no adapter
            is built then, so no SDK looks for a key of its own.
    """
    refusal = model_access.model_refusal(model_name, model_config)
    if refusal:
        raise KISSError(refusal)
    if info is not None and info.is_decisions_supported:
        # Typed-decision models (``"dec": true``) speak a different
        # protocol from every text transport below, so the catalog flag
        # decides before any prefix routing or base_url override.
        return _decisions_model(model_name, model_config, token_callback, thinking_callback)
    if model_config and "base_url" in model_config:
        base_url = model_config["base_url"]
        api_key = model_config.get("api_key") or _endpoint_api_key(base_url)
        filtered = {k: v for k, v in model_config.items() if k not in ("base_url", "api_key")}
        return _openai_compatible(
            model_name,
            base_url,
            api_key,
            filtered or None,
            token_callback,
            thinking_callback,
            use_responses_api=_builds_responses_adapter(model_name, info, registered, model_config),
            registered=registered,
        )
    keys = config_module.DEFAULT_CONFIG
    provider = _match_openai_compatible_provider(model_name)
    if provider is not None:
        return _openai_compatible(
            model_name,
            provider.base_url,
            getattr(keys, provider.api_key_name),
            model_config,
            token_callback,
            thinking_callback,
            use_responses_api=_builds_responses_adapter(model_name, info, registered, model_config),
            registered=registered,
        )
    native = _native_provider(model_name)
    if native == "Gemini":
        cls = _load_model_class(
            "GeminiModel",
            "Google GenAI SDK not installed. Install 'google-genai' to use Gemini models.",
        )
        return cls(  # type: ignore[no-any-return]
            model_name=model_name,
            api_key=keys.GEMINI_API_KEY,
            model_config=model_config,
            token_callback=token_callback,
            thinking_callback=thinking_callback,
        )
    if native == "Bedrock" and bedrock_openai_name(model_name) is not None:
        # An OpenAI GPT id (``bedrock/us.openai.gpt-6-astra``) speaks
        # OpenAI's Responses API on Bedrock's runtime endpoint, with the
        # credentials of the Claude route below.
        cls = _load_model_class(
            "BedrockOpenAIModel",
            "OpenAI SDK not installed. Install 'openai' to use GPT models on Amazon Bedrock.",
        )
        return cls(  # type: ignore[no-any-return]
            model_name=model_name,
            api_key=keys.AWS_BEARER_TOKEN_BEDROCK,
            model_config=model_config,
            token_callback=token_callback,
            thinking_callback=thinking_callback,
        )
    if native in ("Anthropic", "Bedrock"):
        # Any other ``bedrock/<id>`` is the same Claude adapter over the Anthropic
        # SDK's Bedrock client: a bearer token (``AWS_BEARER_TOKEN_BEDROCK``)
        # takes the api_key slot; without one the adapter signs with the
        # AWS access key pair (or the ambient boto3 credential chain).
        bedrock = native == "Bedrock"
        cls = _load_model_class(
            "AnthropicModel",
            "Anthropic SDK not installed. Install 'anthropic' to use Claude models.",
        )
        return cls(  # type: ignore[no-any-return]
            model_name=model_name,
            api_key=keys.AWS_BEARER_TOKEN_BEDROCK if bedrock else keys.ANTHROPIC_API_KEY,
            model_config=model_config,
            token_callback=token_callback,
            thinking_callback=thinking_callback,
            bedrock=bedrock,
        )
    if native in ("Claude Code CLI", "Codex CLI"):
        # The CLI-backed models: KISS drives both as plain models with
        # their native tools switched off (see their modules).
        class_name = "CodexModel" if native == "Codex CLI" else "ClaudeCodeModel"
        cls = _load_model_class(class_name, f"{class_name} could not be loaded.")
        return cls(  # type: ignore[no-any-return]
            model_name=model_name,
            model_config=model_config,
            token_callback=token_callback,
            thinking_callback=thinking_callback,
        )
    raise KISSError(f"Unknown model name: {model_name}")


def get_available_models() -> list[str]:
    """Return model names for which an API key is configured and generation is supported.

    A custom model the registry has dropped since start is left out, and
    each name is judged by the entry the caller is answered with as the
    registry states it now (:func:`_current_model_info`).

    Returns:
        list[str]: Sorted list of model name strings that have a configured API key
            and support text generation.
    """
    configured = _configured_providers()
    registered = _read_my_models()
    return sorted(
        name
        for name in MODEL_INFO
        if configured.get(get_model_provider(name), False)
        and (info := _current_model_info(name, registered)) is not None
        and info.is_generation_supported
    )


def _current_model_info(name: str, registered: dict[str, Any] | None) -> ModelInfo | None:
    """Return the entry the loaded name *name* stands for in the registry *registered*.

    ``None`` for a custom model the registry has dropped since start
    (:func:`_loaded_model_info`); the registry's entry for one it has
    edited, or whose name it gave to another model: a selection by the
    loaded entry's flags or prices offered a reused name as the model it
    no longer is (:func:`_lookup_model_info`).  Without a registry
    (the one user, :func:`_guests_registry`) a catalog model is the
    loaded entry, and no registry is read for it.
    """
    info = _loaded_model_info(name, registered)
    loaded = MODEL_INFO.get(name)
    one_users_catalog_model = (
        registered is None and loaded is not None and loaded.registry_entry is None
    )
    if info is None or one_users_catalog_model:
        return info
    return _lookup_model_info(name, registered)


def _configured_providers() -> dict[str, bool]:
    """Return, per provider label, whether its credential is present.

    Built from the same two routing tables :func:`get_model_provider` uses,
    so a vendor added to :data:`OPENAI_COMPATIBLE_PROVIDERS` shows up in
    the model picker without any further registration.

    Returns:
        Mapping of provider label to whether it is usable right now — an
        API key for HTTP providers, the executable on ``PATH`` for the
        subscription CLIs, whose login is the machine's
        (:func:`kiss.core.model_access.machine_credentials_usable`).
    """
    import shutil

    from kiss.core.models.codex_model import find_codex_executable

    return {
        "Claude Code CLI": (
            model_access.machine_credentials_usable("claude code cli")
            and shutil.which("claude") is not None
        ),
        "Codex CLI": (
            model_access.machine_credentials_usable("codex cli")
            and find_codex_executable() is not None
        ),
        "Bedrock": bedrock_credentials_configured(),
        **_api_key_providers(),
    }


def _api_key_providers() -> dict[str, bool]:
    """Return, per label of a provider that takes an API key, whether the key is present.

    What :func:`_configured_providers` says of every label but the ones
    without a key of their own (Bedrock, the subscription CLIs), for the
    cost of reading the configuration: no file, no ``PATH``, no AWS
    credential chain.
    """
    keys = config_module.DEFAULT_CONFIG
    configured: dict[str, bool] = {}
    for provider in OPENAI_COMPATIBLE_PROVIDERS:
        configured[provider.label] = bool(getattr(keys, provider.api_key_name, ""))
    for _prefix, label, api_key_name in _NATIVE_PROVIDERS:
        if api_key_name is not None:
            configured[label] = bool(getattr(keys, api_key_name, ""))
    return configured


_PROVIDER_LABELS_KEPT = 4096
"""How many names :func:`get_model_provider` keeps the label of: several
times the catalog, so a daemon asked about made-up names keeps no more."""

_provider_labels: tuple[object, object, dict[str, str]] = (None, None, {})
"""The labels :func:`get_model_provider` has found, by model name, after
the two routing tables it found them in."""


def get_model_provider(model_name: str) -> str:
    """Return the human-readable provider label that routes *model_name*.

    This is the single routing lookup: the label comes from the
    :data:`OPENAI_COMPATIBLE_PROVIDERS` registry and
    :data:`_NATIVE_PROVIDERS` — the same tables :func:`model` dispatches
    on — so a newly registered vendor is labelled correctly here, and in
    every caller, without any further edit.  The order mirrors
    :func:`model`: registered OpenAI-compatible vendors first (their
    ``excludes`` are what keep ``codex/`` out), then the native SDK/CLI
    providers.

    A model list asks this of every name of the catalog.  Both tables
    are tuples of immutable rows, so tables that route a name elsewhere
    are other objects: a label is kept, by name, while both tables are
    the objects it was found in.

    Args:
        model_name: A ``MODEL_INFO`` key.

    Returns:
        str: The provider label (e.g. ``"OpenAI"``, ``"Anthropic"``,
            ``"OpenRouter"``), or ``"Unknown"`` if no route matches.
    """
    global _provider_labels
    kept = _provider_labels
    if kept[0] is not OPENAI_COMPATIBLE_PROVIDERS or kept[1] is not _NATIVE_PROVIDERS:
        kept = _provider_labels = (OPENAI_COMPATIBLE_PROVIDERS, _NATIVE_PROVIDERS, {})
    label = kept[2].get(model_name)
    if label is None:
        provider = _match_openai_compatible_provider(model_name)
        label = (
            provider.label if provider is not None else _native_provider(model_name) or "Unknown"
        )
        if len(kept[2]) < _PROVIDER_LABELS_KEPT:
            kept[2][model_name] = label
    return label


def _output_price(model_name: str, registered: dict[str, Any] | None = None) -> float:
    """Return the output price the caller is charged for *model_name* (a sort key).

    A custom model the caller is kept from (:func:`_callers_entry`)
    ranks at nothing, and so does a name the table lacks for a caller
    who could be kept from it: the two do not differ for them.

    Args:
        model_name: A model name.
        registered: The registry as read by a caller that ranks many
            names by one reading of it (:func:`_guests_registry`); read
            when the name needs it, if omitted.

    Raises:
        KeyError: The loaded table has no such name and the caller could
            use a custom model of that name (the owner, as ever).
    """
    info = _callers_entry(model_name, registered)
    if info is None and _may_use(registered, model_name):
        raise KeyError(model_name)
    return info.output_price_per_1M if info is not None else 0.0


_ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5-medium"
_ANTHROPIC_FAST_MODEL = "claude-haiku-5-5"


def registered_bedrock_model(
    cheapest: bool, registered: dict[str, Any] | None = None
) -> str | None:
    """Return the ``bedrock/`` model to use by default, if any.

    The candidates are the catalog's ``bedrock/<id>`` entries: the ids
    the model updater listed in its AWS region plus any the user added
    under Settings → Custom Models (and has not removed since, see
    :func:`_current_model_info`).  Preferred is a Bedrock id of the
    Anthropic default model (:data:`_ANTHROPIC_DEFAULT_MODEL`) or, for
    the fast model, of :data:`_ANTHROPIC_FAST_MODEL`, the cheapest of its
    ids first (the ``global.`` profile, billed at the first-party rate; a
    geographic one costs 10% more, one in AWS GovCloud 20% more).  Without
    such an id the entries are
    ranked by output price: the most expensive is the strongest (the
    default model), the cheapest the fast model.

    Args:
        cheapest: Pick the fast model instead of the default model.
        registered: The registry as the caller read it; when omitted,
            read here for a guest of the machine only (the one user is
            answered by the table, :func:`_guests_registry`).

    Returns:
        The model name, or None when no ``bedrock/`` model is registered.
    """
    if registered is None:
        registered = _guests_registry()
    prices = {}
    for name, loaded in MODEL_INFO.items():
        # The loaded entry is the answer when nobody is current: what cannot
        # generate is left out before the registry is asked about it.
        if name.startswith(BEDROCK_PREFIX) and (
            registered is not None or loaded.is_generation_supported
        ):
            info = _current_model_info(name, registered)
            if info is not None and info.is_generation_supported:
                prices[name] = info.output_price_per_1M
    if not prices:
        return None
    names = sorted(prices)
    twin = _ANTHROPIC_FAST_MODEL if cheapest else _ANTHROPIC_DEFAULT_MODEL
    twins = [name for name in names if bedrock_catalog_name(name, registered) == twin]
    if twins:
        return min(twins, key=prices.__getitem__)
    return min(names, key=prices.__getitem__) if cheapest else max(names, key=prices.__getitem__)


_DEFAULT_PROVIDER_PRIORITY = (
    "Anthropic",
    "OpenAI",
    "Gemini",
    "OpenRouter",
    "Bedrock",
    "Claude Code CLI",
    "Codex CLI",
)
"""Provider labels in the order :func:`get_default_model` and
:func:`get_fast_model` prefer them: every label of
:func:`_configured_providers`, so an install whose only credential is
for one provider never gets ``"No model"`` while that provider's models
are offered."""


_DEFAULT_MODELS = {
    "Anthropic": _ANTHROPIC_DEFAULT_MODEL,
    "OpenAI": "gpt-6.2-sol-medium",
    "Gemini": "gemini-4-neon-medium",
    "OpenRouter": "openrouter/anthropic/claude-opus-5.5-medium",
    "Claude Code CLI": "cc/opus",
    "Codex CLI": "codex/default",
}
_FAST_MODELS = {
    "Anthropic": _ANTHROPIC_FAST_MODEL,
    "OpenAI": "gpt-6-luna-medium",
    "Gemini": "gemini-4-hydrogen-medium",
    "OpenRouter": "openrouter/anthropic/claude-haiku-5.5-medium",
    "Claude Code CLI": "cc/haiku",
    "Codex CLI": "codex/gpt-6-luna",
}
"""The default model and the cheap/fast model of each provider label but
Bedrock, whose models are the registered ones (:func:`_provider_model`)."""


def _provider_model(label: str, cheapest: bool) -> str:
    """Return the default model of the provider *label*, or its cheap/fast one.

    Bedrock's is chosen among the registered ``bedrock/`` models
    (:func:`registered_bedrock_model`).  That walks the whole table, so
    it is asked only of the provider a caller has come to.

    Args:
        label: A provider label, as :func:`get_model_provider` returns it.
        cheapest: Return the fast model instead of the default model.

    Returns:
        The model name; ``""`` when the provider has none here (no
        ``bedrock/`` model registered, another OpenAI-compatible vendor,
        a name no provider routes).
    """
    if label == "Bedrock":
        return registered_bedrock_model(cheapest) or ""
    return (_FAST_MODELS if cheapest else _DEFAULT_MODELS).get(label, "")


def _model_for_first_configured_provider(cheapest: bool) -> str:
    """Return the model of the first provider with a configured credential.

    Providers are checked in :data:`_DEFAULT_PROVIDER_PRIORITY` order
    against :func:`_configured_providers`; one without a model
    (:func:`_provider_model`: no ``bedrock/`` model registered) is
    skipped.  The ones that take an API key are told by the
    configuration (:func:`_api_key_providers`); what it costs to tell
    the others (the AWS credential chain, a search of ``PATH``) is
    spent once the order comes to one of them.

    Args:
        cheapest: Return the provider's fast model instead of its
            default model.

    Returns:
        The chosen model name, or ``"No model"`` when nothing is configured.
    """
    configured = _api_key_providers()
    for label in _DEFAULT_PROVIDER_PRIORITY:
        if label not in configured:
            configured = _configured_providers()
        if configured.get(label) and (choice := _provider_model(label, cheapest)):
            return choice
    return "No model"


def get_fast_model() -> str:
    """Return a cheap/fast model based on which API keys are available.

    Priority: Anthropic → OpenAI → Gemini → OpenRouter → Bedrock (the
    Bedrock id of the Anthropic fast model, see
    :func:`registered_bedrock_model`) → Claude Code CLI → Codex CLI.

    Returns:
        A fast model name for the first available provider.
    """
    return _model_for_first_configured_provider(cheapest=True)


def get_fast_model_for(model_name: str) -> str:
    """Return the cheap/fast model of the provider the name *model_name* routes to.

    The provider is read from the name alone
    (:func:`get_model_provider`): a ``bedrock/`` name gets the Bedrock
    id of the fast model, an ``openrouter/`` name OpenRouter's (a Claude
    model, whatever vendor the name is of), a ``cc/`` or ``codex/`` name
    the CLI's.  A helper call made for a task on *model_name* then needs
    no credential but that provider's.  Whether the task really runs
    there (the name may be registered at an endpoint of its own) and
    whether its content may be sent to that model is the caller's to
    decide (:func:`kiss.agents.sorcar.step_summaries.usable_small_model`).

    Args:
        model_name: A model name.

    Returns:
        A fast model name; ``""`` when the provider has no fast model
        here (another OpenAI-compatible vendor, a name no provider
        routes) or no configured credential.
    """
    label = get_model_provider(_strip_provider_prefix(model_name))
    return _provider_model(label, cheapest=True) if _configured_providers().get(label) else ""


def get_default_model() -> str:
    """Return the best default model based on which API keys are configured.

    Priority order: Anthropic > OpenAI > Gemini > OpenRouter > Bedrock (the
    Bedrock id of the Anthropic default model, see
    :func:`registered_bedrock_model`) > Claude Code CLI > Codex CLI.
    Falls back to ``"No model"`` if no keys are set.
    """
    return _model_for_first_configured_provider(cheapest=False)


def _sent_to_bedrock(model: str | Model) -> bool:
    """Return whether the ``bedrock/`` model *model* goes to Bedrock itself.

    Bedrock is sent the profile the name spells (:func:`bedrock_model_id`),
    whatever marker an entry of ``MY_MODELS.json`` under the name carries;
    an endpoint is sent the marked model (:func:`_strip_thinking_alias`).
    A model that was built says what it sends, for as long as it lives; a
    name goes where the registry as it is now routes it
    (:func:`_registered_endpoint`).

    Args:
        model: A ``bedrock/`` model name, or a model built on one.
    """
    if isinstance(model, str):
        return _registered_endpoint(model, _read_my_models()) is None
    return getattr(model, "_api_model_name", None) == bedrock_model_id(model.model_name)


def _long_context_uplift(
    model_name: str, info: ModelInfo | None = None, model: str | Model | None = None
) -> tuple[int, float, float] | None:
    """Return ``(threshold, input_multiplier, output_multiplier)`` for long prompts.

    OpenAI and Google both price long-context requests as a uniform
    uplift over each model's own short-context rates: prompts above the
    threshold bill the FULL request at ``input_multiplier`` x the input
    and cache rates and ``output_multiplier`` x the output rate.

    Verified against the OpenAI pricing page
    (https://developers.openai.com/api/docs/pricing: gpt-6-astra
    $10/$1/$12.50/$50 -> $20/$2/$25/$75, gpt-6-sol $2/$0.20/$2.50/$10 ->
    $4/$0.40/$5/$15, gpt-6.1-sol $2/$0.10/$2.50/$10 -> $4/$0.20/$5/$15,
    gpt-6.1-terra $1/$0.05/$1.25/$5 -> $2/$0.10/$2.50/$7.50 (model page:
    "Prompts with more than 272K input tokens are priced at 2x input and
    cache rates and 1.5x output for the full request"),
    gpt-6.2-astra $8/$0.40/$10/$40 -> $16/$0.80/$20/$60, gpt-6.2-sol
    $2/$0.10/$2.50/$10 -> $4/$0.20/$5/$15 (page of 2026-11-18; every
    GPT-6 point release, :data:`_GPT6_POINT_RELEASE`),
    gpt-6-luna $0.10/$0.01/$0.125/$0.50 ->
    $0.20/$0.02/$0.25/$0.75, gpt-5.6-sol $5/$0.50/$6.25/$30 ->
    $10/$1/$12.50/$45, and likewise terra/luna/5.5/5.4 at exactly
    2x/1.5x, including gpt-5.5-pro and gpt-5.4-pro $30/$180 ->
    $60/$270; gpt-5.4-mini/nano have no long-context tier) and https://ai.google.dev/gemini-api/docs/pricing
    (gemini-3.1-pro-preview $2/$12/$0.20 -> $4/$18/$0.40 over 200K
    prompt tokens; OpenRouter publishes the same ``min_prompt_tokens:
    200000`` override, and the one of its ``gemini-2.5-pro-preview``,
    which those entries carry as ``prompt_tiers``.  Google's own
    ``gemini-2.5-pro`` has had no such tier since 2026-12-01: its
    requests are served and billed as gemini-3.8-flash, flat at
    $0.75/$3.75).  Gemini 4
    Argon prices its whole 1M window flat ($4/$20/$0.20), and so does
    OpenRouter's rolling ``~google/gemini-pro-latest`` now that it tracks
    Argon (no ``overrides`` in its listing), so neither carries an
    uplift; nor do the per-image-priced ``gemini-3-pro-image`` models,
    whose context cannot reach the threshold.  The rolling
    :data:`_OPENAI_ROLLING_LATEST` aliases track
    those same GPT-5.6/GPT-6 snapshots and inherit the uplift;
    ``gpt-mini-latest`` tracks gpt-5.4-mini, which has no long-context
    tier.

    One Claude model is priced by prompt length, Claude Haiku 5.5
    (:data:`_ANTHROPIC_LONG_CONTEXT_FAMILIES`): prompts over 100K tokens
    bill at 5x every rate, $0.10/$0.50 -> $0.50/$2.50 with cache
    read/write scaled the same way (OpenRouter publishes the same
    ``min_prompt_tokens: 100000`` override).  Every other Claude model
    bills long prompts at its standard rates, Claude Sonnet 4.5 included
    since OpenRouter's listing dropped its ``min_prompt_tokens: 200000``
    override (2026-12-12).

    Multipliers (not absolute prices) are returned so OpenRouter
    passthrough entries, whose base prices follow OpenRouter's own
    listings rather than the provider's direct rates, scale from their
    own catalog prices instead of inheriting direct-OpenAI dollar
    amounts.

    Args:
        model_name: The MODEL_INFO key (with or without provider prefix).
        info: The entry *model_name* is billed by, when the caller holds
            it: an effort alias is then the model its entry records
            (:func:`_entry_base_name`), which is what an endpoint is
            sent.  Bedrock itself is sent the profile the name spells,
            whatever the marker of a ``MY_MODELS.json`` entry names: a
            model that goes there is tiered by its own name
            (:func:`_sent_to_bedrock`).
        model: The model the call was made on, when the caller holds
            it; *model_name* is asked otherwise.

    Returns:
        ``(prompt-token threshold, input/cache multiplier, output
        multiplier)``, or ``None`` when the model has no long-context
        tier.
    """
    base = _entry_base_name(model_name, info)
    if (
        model_name.startswith(BEDROCK_PREFIX)
        and base != BEDROCK_PREFIX + bedrock_model_id(model_name)
        and _sent_to_bedrock(model_name if model is None else model)
    ):
        base = model_name
    bare = bedrock_claude_name(base) or bedrock_openai_name(base) or _strip_provider_prefix(base)
    if bare.startswith(
        _OPENAI_OPENROUTER_PREFIXES + _GOOGLE_OPENROUTER_PREFIXES + _ANTHROPIC_OPENROUTER_PREFIXES
    ):
        bare = bare.split("/", 2)[2]
    if bare.startswith(_ANTHROPIC_LONG_CONTEXT_FAMILIES):
        return 100_000, 5.0, 5.0
    if (
        bare.startswith(
            ("gpt-6-", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.5")
            + _OPENAI_ROLLING_LATEST
        )
        or _GPT6_POINT_RELEASE.match(bare)
        or (bare.startswith("gpt-5.4") and "-mini" not in bare and "-nano" not in bare)
    ):
        return 272_000, 2.0, 1.5
    if bare.startswith("gemini-3.1-pro"):
        return 200_000, 2.0, 1.5
    return None


def calculate_cost(
    model_name: str | Model,
    num_input_tokens: int,
    num_output_tokens: int,
    num_cache_read_tokens: int = 0,
    num_cache_write_tokens: int = 0,
    num_cache_write_1h_tokens: int = 0,
    num_audio_input_tokens: int = 0,
    num_audio_output_tokens: int = 0,
    num_audio_cache_read_tokens: int = 0,
    num_image_output_tokens: int = 0,
    *,
    single_request: bool = True,
    cache_read_only: bool = False,
) -> float:
    """Calculates the cost in USD for the given token counts.

    Args:
        model_name: Name of the model (with or without provider prefix),
            or the model itself, priced by the entry it was built with
            (see :func:`_name_and_info`).
        num_input_tokens: Number of non-cached TEXT input tokens (audio
            input tokens already split out).
        num_output_tokens: Number of TEXT output tokens (audio output
            tokens already split out).
        num_cache_read_tokens: Number of tokens read from cache.
        num_cache_write_tokens: Number of standard/5-minute cache-write tokens.
        num_cache_write_1h_tokens: Number of long-lifetime cache-write
            tokens (Anthropic one-hour, OpenAI twelve-hour writes).
        num_audio_input_tokens: Number of AUDIO input tokens (the
            ``prompt_tokens_details.audio_tokens`` subset of an OpenAI
            audio-chat response), billed at the model's audio input
            rate when registered, otherwise at the text input rate.
        num_audio_output_tokens: Number of AUDIO output tokens
            (``completion_tokens_details.audio_tokens``), billed at the
            model's audio output rate when registered, otherwise at the
            text output rate.
        num_audio_cache_read_tokens: Number of AUDIO tokens read from
            cache (Gemini's ``cache_tokens_details`` AUDIO share), billed
            at the audio input rate discounted like text cache reads
            (``audio_input * cache_read / input``), which is Google's
            published cached-audio price on every Gemini model with an
            audio premium.
        num_image_output_tokens: Number of IMAGE output tokens (Gemini's
            ``candidates_tokens_details`` IMAGE share), billed at the
            model's image output rate when registered, otherwise at the
            text output rate.
        single_request: ``False`` when the counts are the sum over
            several API requests (a CLI turn that ran its tools
            natively).  The long-context tier is a per-request rule
            (the entry's ``prompt_tiers``, else
            :func:`_long_context_uplift`); a sum cannot tell one
            300K-token request from thirty 10K-token ones, so no tier is
            applied to it and every token bills at the short-context
            rates.
        cache_read_only: Return only the share of that cost the tokens
            read from cache (text and audio) account for, at the rates
            the whole request is priced at.  For a provider tier that
            discounts cached input differently from the rest (Gemini
            Flex on the models whose cached price it leaves alone).

    A catalog entry with ``prompt_tiers`` (OpenRouter's published
    long-prompt prices, see :func:`_parse_prompt_tiers`) is priced by
    them alone; :func:`_long_context_uplift` covers the entries without,
    except decisions-only entries (``dec`` without ``gen``, e.g.
    ``openrouter/openai/gpt-6-luna-decisions``): their flat listed price
    is not the generation model's tiered one.

    Returns:
        float: Cost in USD.

    Raises:
        KISSError: If positive usage is reported for a model without pricing.
    """
    model = model_name
    model_name, info = _name_and_info(model)
    total_tokens = (
        num_input_tokens
        + num_output_tokens
        + num_cache_read_tokens
        + num_cache_write_tokens
        + num_cache_write_1h_tokens
        + num_audio_input_tokens
        + num_audio_output_tokens
        + num_audio_cache_read_tokens
        + num_image_output_tokens
    )
    if info is None:
        if total_tokens > 0:
            raise KISSError(
                f"Cannot calculate budget for unknown model '{model_name}'. "
                "Add the model to MODEL_INFO or configure explicit pricing."
            )
        return 0.0
    prompt_tokens = (
        total_tokens - num_output_tokens - num_audio_output_tokens - num_image_output_tokens
    )
    prices: dict[str, float | None] = {
        field: getattr(info, field) for field in PROMPT_TIER_PRICE_FIELDS
    }
    if single_request:
        for threshold, tier_prices in info.prompt_tiers:
            if prompt_tokens > threshold:
                prices.update(tier_prices)
    input_price = prices["input_price_per_1M"] or 0.0
    output_price = prices["output_price_per_1M"] or 0.0
    cr_price = prices["cache_read_price_per_1M"]
    if cr_price is None:
        cr_price = input_price
    cw_price = prices["cache_write_price_per_1M"]
    if cw_price is None:
        cw_price = input_price
    cw1h_price = prices["cache_write_1h_price_per_1M"]
    if cw1h_price is None:
        cw1h_price = cw_price
    # Audio rates are tiered like text (OpenRouter's Gemini Pro overrides
    # double ``audio`` above 200K prompt tokens); unset, they follow the
    # (tiered, uplifted) text rate.
    explicit_audio_in = prices["audio_input_price_per_1M"]
    explicit_audio_out = prices["audio_output_price_per_1M"]
    decisions_only = info.is_decisions_supported and not info.is_generation_supported
    uplift = (
        _long_context_uplift(model_name, info, model)
        if single_request and not info.prompt_tiers and not decisions_only
        else None
    )
    if uplift is not None and prompt_tokens > uplift[0]:
        _, input_mult, output_mult = uplift
        input_price *= input_mult
        output_price *= output_mult
        cr_price *= input_mult
        cw_price *= input_mult
        cw1h_price *= input_mult
        if explicit_audio_in is not None:
            explicit_audio_in *= input_mult
        if explicit_audio_out is not None:
            explicit_audio_out *= output_mult
    audio_in_price = explicit_audio_in if explicit_audio_in is not None else input_price
    audio_out_price = explicit_audio_out if explicit_audio_out is not None else output_price
    image_out_price = (
        info.image_output_price_per_1M
        if info.image_output_price_per_1M is not None
        else output_price
    )
    audio_cr_price = audio_in_price * cr_price / input_price if input_price > 0 else cr_price
    input_cost = num_input_tokens * input_price
    output_cost = num_output_tokens * output_price
    cache_read_cost = num_cache_read_tokens * cr_price
    if cache_read_only:
        return (cache_read_cost + num_audio_cache_read_tokens * audio_cr_price) / 1_000_000
    return (
        input_cost
        + output_cost
        + cache_read_cost
        + num_cache_write_tokens * cw_price
        + num_cache_write_1h_tokens * cw1h_price
        + num_audio_input_tokens * audio_in_price
        + num_audio_output_tokens * audio_out_price
        + num_audio_cache_read_tokens * audio_cr_price
        + num_image_output_tokens * image_out_price
    ) / 1_000_000


def get_fallback_model(model_name: str) -> str | None:
    """Return the registered fallback model for *model_name*, or ``None``.

    Consulted by :meth:`kiss.core.kiss_agent.KISSAgent._try_switch_to_fallback`
    when a non-retryable provider error (model not available, credit
    balance too low, etc.) is raised.  Looks up the model both under its
    raw name and under its harbor-stripped form so callers may pass either.

    Args:
        model_name: The model name reported by the agent.

    Returns:
        The fallback model name declared in ``MODEL_INFO.json`` (or
        ``MY_MODELS.json``) via the ``"fallback"`` key; when none is
        declared and the OpenRouter key is configured, the same model on
        OpenRouter: the entry's ``"openrouter_fallback"`` (written by
        ``update_models.py`` for every Anthropic, OpenAI and Gemini model
        OpenRouter serves) while the catalog still has that model, else
        the twin :func:`openrouter_twin` finds; ``None`` when none of
        them exists or the model is unknown.
    """
    # A guest's answer takes one reading of the registry, not one for each entry asked about.
    registered = _guests_registry()
    info = _lookup_model_info(model_name, registered)
    if info is None:
        return None
    if info.fallback:
        return info.fallback
    if not getattr(config_module.DEFAULT_CONFIG, "OPENROUTER_API_KEY", ""):
        return None
    twin = info.openrouter_fallback
    if twin and _loaded_model_info(twin, registered) is not None:
        return twin
    return openrouter_twin(model_name, registered)


def declared_fallback(model_name: str) -> str | None:
    """Return the ``fallback`` the catalog declares for *model_name*, if any.

    Unlike :func:`get_fallback_model` this never falls through to the
    OpenRouter twin, so callers can tell a fallback the user chose (which
    lives wherever the user's ``model_config`` points) from the implicit
    cross-provider twin (the entry's ``openrouter_fallback`` included).

    Args:
        model_name: The model name reported by the agent.

    Returns:
        The declared fallback model name, or ``None`` when the entry
        declares none or the model is unknown.
    """
    info = _lookup_model_info(model_name)
    return info.fallback if info is not None and info.fallback else None


def _twin_key(name: str) -> str:
    """Normalise a model name for twin matching: ``claude-fable-5-1`` == ``claude-fable-5.1``."""
    return name.lower().replace(".", "-")


def openrouter_twin(model_name: str, registered: dict[str, Any] | None = None) -> str | None:
    """Return the ``openrouter/<vendor>/<model>`` catalog entry serving the same model.

    A direct-provider name (no ``/``, e.g. ``claude-fable-5-1``) is matched
    against the last path segment of every ``openrouter/`` catalog key with
    dots and dashes treated alike (``openrouter/anthropic/claude-fable-5.1``).
    Used as the automatic fallback when the direct provider rejects the
    request for a billing or availability reason: the same model keeps
    running, only the billing route changes.

    A generated ``-{level}`` effort alias (``claude-opus-5-5-medium``,
    ``gpt-6.1-sol-medium``) is matched by its base id; the twin keeps the
    same level when OpenRouter's side has a matching generated alias
    (``openrouter/openai/gpt-6.1-sol-medium``,
    ``openrouter/anthropic/claude-opus-5.5-max``) and falls back to the
    bare twin when OpenRouter's side has none at that level.  The twin
    and its alias are entries the caller reads (:func:`_callers_entry`):
    a custom alias of the registry that a guest of the machine is kept
    from is no twin for that guest.

    Args:
        model_name: A model name from the catalog.
        registered: The registry as the caller read it; read here when
            omitted.

    Returns:
        The OpenRouter catalog key, or ``None`` when *model_name* already
        names a routed model (contains ``/``) or has no twin.
    """
    # Harbor-style ``anthropic/`` / ``openai/`` / ``google/`` prefixes are
    # dropped first so the alias lookup below sees the exact catalog key;
    # a name that still has a ``/`` (``openrouter/...``, a custom
    # ``org/model``) has no twin.  The alias lookup needs the exact key,
    # which is why the alias is resolved only after the redundant prefix
    # is gone.  A ``bedrock/`` name has the twin of its ``claude-*``
    # catalog key, or is priced by an OpenRouter entry already (which is
    # then its twin).
    catalog = bedrock_catalog_name(model_name, registered)
    if catalog is not None and catalog.startswith("openrouter/"):
        return catalog
    bare_alias = catalog or _strip_provider_prefix(model_name)
    if "/" in bare_alias:
        return None
    bare = _strip_thinking_alias(bare_alias, registered)
    level_suffix = bare_alias[len(bare) :] if bare != bare_alias else ""
    wanted = _twin_key(bare)
    for key in MODEL_INFO:
        if not key.startswith("openrouter/") or "/~" in key:
            continue
        twin = _twin_key(key.rsplit("/", 1)[-1]) == wanted
        if twin and _loaded_model_info(key, registered) is not None:
            if level_suffix:
                # The alias as the registry has it now: a custom one
                # deleted or given to another model since is no twin.
                leveled = _current_model_info(key + level_suffix, registered)
                if leveled is not None and leveled.alias_of == key:
                    return key + level_suffix
            return key
    return None


def get_max_context_length(model_name: str | Model) -> int:
    """Returns the maximum context length supported by the model.

    Args:
        model_name: Name of the model (with or without provider prefix),
            or the model itself (see :func:`_name_and_info`).
    Returns:
        int: Maximum context length in tokens.
    """
    model_name, info = _name_and_info(model_name)
    if info is None:
        raise KISSError(f"Model '{model_name}' not found in MODEL_INFO")
    return info.context_length


def get_cache_discount(model_name: str | Model) -> float | None:
    """Return the model's cache-read price as a share of its input price, or ``None``.

    Args:
        model_name: Name of the model (with or without provider prefix),
            or the model itself (see :func:`_name_and_info`).

    Returns:
        ``cache_read_price_per_1M / input_price_per_1M`` (0.05 for an
        Anthropic model, 0.1 for an OpenAI one), or ``None`` for an
        unknown model or one without both prices.
    """
    info = _name_and_info(model_name)[1]
    if info is None or not info.input_price_per_1M or info.cache_read_price_per_1M is None:
        return None
    return info.cache_read_price_per_1M / info.input_price_per_1M


def get_cache_write_ratio(model_name: str | Model) -> float | None:
    """Return how many cache reads one cache write of the model costs, or ``None``.

    Args:
        model_name: Name of the model (with or without provider prefix),
            or the model itself (see :func:`_name_and_info`).

    Returns:
        ``cache_write_price_per_1M / cache_read_price_per_1M`` (50 for
        Claude Fable 5.2 and 5.1, 25 for Opus and Sonnet 5.5, 12.5 for the
        other Claude models), or ``None`` for an unknown model or one
        without both prices.
    """
    info = _name_and_info(model_name)[1]
    if info is None or not info.cache_read_price_per_1M or info.cache_write_price_per_1M is None:
        return None
    return info.cache_write_price_per_1M / info.cache_read_price_per_1M
