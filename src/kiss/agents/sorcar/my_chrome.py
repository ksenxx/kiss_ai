# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""The user's own Chrome for agents: the call path, the sign-in opener and the tool.

The bridge extension (:mod:`kiss.agents.sorcar.chrome_bridge`) lets an
agent act in the Chrome the user is signed in with.  Everything that
uses it goes through this module:

* :func:`call` runs one action in the user's Chrome.  That is the
  Chrome of the machine the user sits at: a task that runs on another
  machine reaches it through the relay the kiss-web daemon registers
  with :func:`set_relay`; with no relay for the task it is the Chrome
  connected to this machine's bridge (:func:`call_here`).
* :func:`open_here` opens a sign-in page as a tab of the Chrome
  connected to this machine's bridge, which the agent then works
  itself (the daemon's opener behind
  :func:`kiss.core.browser_handoff.open_for_user` tries it).
* :func:`use_my_chrome` is the agent tool: ``WebUseTool`` offers it to
  every agent with browser tools, and a channel agent holds it while
  its service is not signed in.

The bridge module is imported where it is used: it pulls in the
WebSocket server, which the modules importing this one (the browser
tool, every channel agent) must not pay for at import.

That Chrome is the machine owner's.  Code that runs for a guest of the
machine (:mod:`kiss.core.user_context`) gets none of it: :func:`call`
and :func:`call_here` raise, :func:`open_here` opens nothing and the
tool answers with its refusal.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from kiss.core import guest
from kiss.core.browser_handoff import MY_CHROME, NOT_OPENED, Opened
from kiss.core.kiss_tmp import kiss_tmp_dir

if TYPE_CHECKING:
    from kiss.agents.sorcar.chrome_bridge import ChromeBridge

logger = logging.getLogger(__name__)

NOT_FOR_A_GUEST = "it drives the Chrome of the machine's owner"
"""Why ``use_my_chrome`` is not for a guest of the machine: the second half of its refusal."""

# How long a call waits for the extension when the bridge has no
# connection yet: the extension's service worker retries every 3 s while
# awake, so a bridge this call just started is usually found within this.
_CONNECT_WAIT_SECS = 5.0
# The longest one action may hold the calling task.
_MAX_WAIT_SECS = 120.0
# The extension answers open_tab once the page has loaded, or after 15 s.
_OPEN_WAIT_SECS = 30.0

# The actions and the arguments each one needs, in the order they are checked.
ACTIONS: dict[str, tuple[str, ...]] = {
    "list_tabs": (),
    "open_tab": ("url",),
    "navigate": ("tab_id", "url"),
    "activate_tab": ("tab_id",),
    "close_tab": ("tab_id",),
    "evaluate": ("tab_id", "script"),
    "screenshot": ("tab_id",),
    "snapshot": ("tab_id",),
    "click": ("tab_id", "uid"),
    "type_text": ("tab_id", "uid", "text"),
}

# Each argument: its name in the extension's protocol, and what the
# error asks for when it is missing.
_ARGS: dict[str, tuple[str, str]] = {
    "tab_id": ("tabId", "tab_id (from list_tabs or open_tab)"),
    "url": ("url", "a url"),
    "script": ("script", "a script"),
    "uid": ("uid", "a uid (from a snapshot)"),
    "text": ("text", "text"),
}


class NotRelayed(Exception):  # noqa: N818 - a routing answer, not an error
    """The calling task's user sits at no other machine: the Chrome is this machine's."""


class BridgeNotStartedError(Exception):
    """This machine's bridge could not start; the message says why."""


# Registered by the kiss-web daemon: runs an action in the Chrome of the
# machine the calling task's user sits at.
_relay: Callable[[str, dict[str, Any], float], Any] | None = None


def set_relay(relay: Callable[[str, dict[str, Any], float], Any] | None) -> None:
    """Register the daemon's way to the Chrome of the user's machine (``None`` unregisters it).

    Args:
        relay: Called by :func:`call` with the action, its arguments
            and the timeout; returns the extension's result as
            :func:`call_here` does.  It raises :class:`NotRelayed` for a
            task whose user sits at this machine, and
            ``ChromeBridgeError`` when the action failed or no Chrome
            is connected on the user's machine.
    """
    global _relay
    _relay = relay


def _refuse_guest() -> None:
    """Raise when the calling code runs for a guest of the machine.

    Raises:
        guest.Refused: In a guest context.
    """
    if guest.active():
        raise guest.Refused(f"my Chrome is not for a guest of this machine: {NOT_FOR_A_GUEST}")


def _call_on(bridge: ChromeBridge, action: str, args: dict[str, Any], timeout: float) -> Any:
    """Run *action* in the Chrome connected to *bridge*, which is neither started nor waited for.

    The tab an action worked in is handed to this machine's Browser
    tab service, which shows it on every KISS surface
    (:func:`kiss.agents.sorcar.chrome_mirror.show`); the action's
    answer is the extension's, whatever becomes of that.

    Raises:
        ChromeBridgeError: No extension is connected, or the action failed.
    """
    from kiss.agents.sorcar import chrome_mirror  # deferred: websockets import cost

    result, origin = bridge.call_from(action, args, timeout)
    chrome_mirror.show(bridge, origin, action, args, result)
    return result


def call_here(action: str, args: dict[str, Any], timeout: float) -> Any:
    """Run *action* in the Chrome connected to this machine's bridge.

    The bridge is started on first use, and a bridge without a
    connection is given a few seconds for the extension to find it.
    The tab the action worked in is shown (:func:`_call_on`).

    Args:
        action: A key of :data:`ACTIONS`.
        args: The action's arguments, under the extension's names.
        timeout: Seconds to wait for the extension's answer.

    Returns:
        The extension's decoded JSON result.

    Raises:
        BridgeNotStartedError: The bridge cannot start.
        ChromeBridgeError: No extension is connected (the message says
            where to load it from), or the action failed.
        guest.Refused: The calling code runs for a guest.
    """
    _refuse_guest()
    from kiss.agents.sorcar import chrome_bridge  # deferred: websockets import cost

    try:
        bridge = chrome_bridge.ChromeBridge.instance()
    except chrome_bridge.ChromeBridgeError as e:
        raise BridgeNotStartedError(str(e)) from e
    if not bridge.extension_connected:
        # Started by this very call (daemon setting off, or a CLI run):
        # the extension finds the new config on its next retry.
        bridge.wait_for_extension(_CONNECT_WAIT_SECS)
    return _call_on(bridge, action, args, timeout)


def call(action: str, args: dict[str, Any], timeout: float) -> Any:
    """Run *action* in the user's Chrome: on the machine they sit at, else on this one.

    Args:
        action: A key of :data:`ACTIONS`.
        args: The action's arguments, under the extension's names.
        timeout: Seconds to wait for the extension's answer.

    Returns:
        The extension's decoded JSON result.

    Raises:
        BridgeNotStartedError: This machine's bridge cannot start.
        ChromeBridgeError: As :func:`call_here` raises it, here or on
            the user's machine.
        guest.Refused: The calling code runs for a guest.
    """
    _refuse_guest()
    relay = _relay
    if relay is not None:
        try:
            return relay(action, args, timeout)
        except NotRelayed:
            pass
    return call_here(action, args, timeout)


def _is_web_page(url: str) -> bool:
    """Whether *url* is an ``http(s)`` page (a file of this machine is no page of another's)."""
    try:
        return urlsplit(url).scheme.lower() in ("http", "https")
    except ValueError:
        return False


def open_here(url: str) -> Opened:
    """Open *url* as a tab of the Chrome connected to this machine's bridge.

    Nothing is started and nothing is waited for: a sign-in page goes
    to the user's Chrome only where the extension is connected already,
    through the bridge that was found connected (one shut down since,
    or whose extension left, opens no tab).

    Args:
        url: The page.

    Returns:
        ``(MY_CHROME, <tab id>)``, or ``(NOT_OPENED, 0)`` when *url* is
        no web page, no extension is connected, the tab did not open or
        the calling code runs for a guest.
    """
    from kiss.agents.sorcar import chrome_bridge  # deferred: websockets import cost

    if guest.active() or not _is_web_page(url):
        return NOT_OPENED, 0
    bridge = chrome_bridge.connected_bridge()
    if bridge is None:
        return NOT_OPENED, 0
    try:
        tab = _call_on(bridge, "open_tab", {"url": url}, _OPEN_WAIT_SECS)
    except chrome_bridge.ChromeBridgeError as e:
        logger.warning("my chrome: cannot open %s: %s", url, e)
        return NOT_OPENED, 0
    return MY_CHROME, int(tab["id"])


def format_result(action: str, result: Any) -> str:
    """Render the result of an action for the agent.

    Args:
        action: The action that produced *result*.
        result: The extension's decoded JSON result.

    Returns:
        Human/agent-readable one-block text: one line per tab for
        list_tabs, a confirmation for tab actions, the JSON for evaluate.
    """
    if action == "list_tabs":
        tabs = result if isinstance(result, list) else []
        if not tabs:
            return "The user's Chrome reports no open tabs."
        lines = [
            f"id={t.get('id')} {'[active] ' if t.get('active') else ''}"
            f"{t.get('title', '')} — {t.get('url', '')}"
            for t in tabs[:50]
        ]
        if len(tabs) > 50:
            lines.append(f"… and {len(tabs) - 50} more tabs")
        return "\n".join(lines)
    if action in ("open_tab", "navigate", "activate_tab") and isinstance(result, dict):
        return (
            f"Done: tab id={result.get('id')} — {result.get('title', '')} — {result.get('url', '')}"
        )
    if action == "close_tab":
        return "Tab closed."
    if result is None:
        return "undefined"
    if isinstance(result, (dict, list)):
        return json.dumps(result, indent=1)
    return str(result)


def save_shot(data_url: Any, shot_dir: str) -> str:
    """Decode a screenshot data URL from the extension into a file of *shot_dir*.

    Args:
        data_url: The extension's screenshot result.
        shot_dir: The directory the PNG goes to (created if missing).

    Returns:
        A sentence naming the saved file, or "Error ..." for a payload
        that is no PNG data URL.
    """
    if not isinstance(data_url, str) or not data_url.startswith("data:image/png;base64,"):
        return (
            "Error: the extension returned an unexpected screenshot payload: "
            f"{str(data_url)[:120]}"
        )
    try:
        png = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    except Exception as e:  # noqa: BLE001 - a buggy/compromised extension must not crash the tool
        return f"Error: the extension returned an undecodable screenshot payload: {e}"
    Path(shot_dir).mkdir(parents=True, exist_ok=True)
    while True:
        out = Path(shot_dir, f"chrome-shot-{time.time_ns()}.png")
        try:
            # Exclusive: a save that read the same clock tick has the name, so take the next.
            with out.open("xb") as file:
                file.write(png)
        except FileExistsError:
            continue
        return f"Screenshot saved to {out.as_posix()} ({out.stat().st_size} bytes)."


def _wait_secs(timeout: Any) -> float | None:
    """Return an agent's *timeout* as seconds within 1 .. :data:`_MAX_WAIT_SECS`.

    The agent's timeout must not park the task for hours, and a
    deadline already past would drop the extension's connection while
    Chrome still runs the action.

    Returns:
        The bounded seconds; ``None`` for what is no number of seconds
        (NaN is one no wait takes).
    """
    try:
        seconds = float(timeout)
    except OverflowError:  # an integer no float holds: beyond one of the bounds
        seconds = math.inf if timeout > 0 else -math.inf
    except (TypeError, ValueError):
        return None
    return None if math.isnan(seconds) else min(max(seconds, 1.0), _MAX_WAIT_SECS)


def run_action(
    action: str,
    tab_id: int,
    url: str,
    script: str,
    uid: int,
    text: str,
    timeout: float,
    shot_dir: str,
) -> str:
    """Run one ``use_my_chrome`` action and render its result for the agent.

    Args:
        action: The action; an unknown one is answered with the list.
        tab_id: Target tab id.
        url: Target URL for open_tab/navigate.
        script: JavaScript for evaluate.
        uid: Element number from a snapshot.
        text: Replacement value for type_text.
        timeout: Seconds to wait for the extension's answer, bounded to
            1 .. 120 (:func:`_wait_secs`); one that is no number of
            seconds is answered with an error, and nothing is sent.
        shot_dir: Where a screenshot is saved.

    Returns:
        The action result, or "Error ..." explaining what to do; for a
        guest of the machine the refusal, whatever the action.
    """
    from kiss.agents.sorcar import chrome_bridge  # deferred: websockets import cost

    if guest.active():
        return f"Error: use_my_chrome is not for a guest of this machine: {NOT_FOR_A_GUEST}."
    needed = ACTIONS.get(action)
    if needed is None:
        return f"Error: unknown action '{action}'. Use one of: {', '.join(ACTIONS)}."
    given: dict[str, Any] = {
        "tab_id": tab_id,
        "url": url,
        "script": script,
        "uid": uid,
        "text": text,
    }
    args: dict[str, Any] = {}
    for name in needed:
        wire_name, wanted = _ARGS[name]
        # An empty text is a value (it clears the field); the rest must be given.
        if not given[name] and name != "text":
            return f"Error: action '{action}' needs {wanted}."
        args[wire_name] = given[name]
    seconds = _wait_secs(timeout)
    if seconds is None:
        return f"Error: the timeout must be a number of seconds, not {timeout!r}."
    try:
        result = call(action, args, seconds)
    except BridgeNotStartedError as e:
        return f"Error starting the Chrome bridge: {e}"
    except chrome_bridge.ChromeBridgeError as e:
        return f"Error using my Chrome: {e}"
    if action == "screenshot":
        return save_shot(result, shot_dir)
    return format_result(action, result)


def use_my_chrome(
    action: str,
    tab_id: int = 0,
    url: str = "",
    script: str = "",
    uid: int = 0,
    text: str = "",
    timeout: int = 30,
) -> str:
    """Drive the user's everyday Chrome through the bridge Chrome extension.

    This is the way into the browser the user is actually logged into
    (their default-profile Chrome with Gmail, SSO, passkeys): Chrome
    since v136 ignores --remote-debugging-port on the default profile,
    so attach_to_chrome cannot reach it, but the bridge extension can.
    The user loads the extension once (chrome://extensions → Developer
    mode → Load unpacked → the directory named in this tool's error
    while no extension is connected); this tool then talks to it
    over a token-gated loopback WebSocket.  The daemon
    serves that socket from start-up when the "Drive my Chrome"
    setting is on; otherwise the first call starts it and may wait a
    few seconds for the extension to find it.  A task that runs on
    another machine than the one the user sits at reaches the Chrome
    of the user's machine.

    Every tab an action works in is also shown live in a Browser tab
    on every KISS surface, where the user can watch, click and type,
    also from a device that cannot see that Chrome; while somebody
    watches, Chrome shows its "debugging this browser" bar on the tab.
    Closing the Browser tab leaves the Chrome tab open.

    Actions:
        "list_tabs": every tab as "id=<id> [active] <title> — <url>".
        "open_tab": open url in a new tab, wait for load, return its id.
        "navigate": point tab_id at url, wait for load.
        "activate_tab": bring tab_id to the front.
        "close_tab": close tab_id.
        "evaluate": run script in tab_id's page and return the result
            (must be JSON-serializable; return a string when in doubt).
            Uses the page's main world where the site's CSP allows it,
            so page variables and fetch() with the site's session work.
        "screenshot": capture tab_id's viewport; returns the path of
            the saved PNG (in the scratch dir).
        "snapshot": list the visible interactive elements of tab_id's
            page as a compact numbered list, e.g.
            '[3] <button> "Save"'. The numbers (uids) are the handles
            for click and type_text; every snapshot re-assigns them,
            so re-snapshot after the page changes.
        "click": click element uid in tab_id (from a snapshot).
            Scrolls it into view and dispatches the full pointer/mouse
            event sequence so React and other frameworks see a real
            click.
        "type_text": replace the value of the input/textarea/
            contenteditable element uid in tab_id with text,
            dispatching the input/change events frameworks listen for.

    The normal rhythm is: snapshot, click/type_text by uid, snapshot
    again. Use evaluate for anything the snapshot cannot express.

    Args:
        action: One of the actions listed above.
        tab_id: Target tab id from list_tabs/open_tab (not needed for
            list_tabs/open_tab).
        url: Target URL for open_tab/navigate.
        script: JavaScript for evaluate.
        uid: Element number from snapshot, for click/type_text.
        text: Replacement value for type_text (empty clears the field).
        timeout: Seconds to wait for the extension's answer (1 to 120); a
            late answer is waited for up to 10 s longer.

    Returns:
        The action result, or "Error ..." explaining what to do (e.g.
        how to install the extension when none is connected).

    WARNING: this acts with the full authority of the user's logged-in
    sessions.  Only use it when the user asked for it, and prefer
    reading over acting."""
    return run_action(action, tab_id, url, script, uid, text, timeout, str(kiss_tmp_dir()))
