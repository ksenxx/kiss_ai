# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here

"""Sharing in the web app, in a real Chromium: what jsdom cannot show.

The "…" menu of a task, of a chat and of a project the daemon says is
the user's own has a Share line, which opens a dialog inside the open
menu (``openShareDialog`` in ``media/main.js``): a box for the address
of a user over the users of the machine, the access to give, Share and
Close, and the users the item is shared with.  jsdom has no popovers,
no layout and no keyboard, so this module tests, on the page the daemon
serves (``main.css``, ``remote-codex.css`` and ``main.js`` with the
shipped body) and with the daemon's events fed by the test:

* Share keeps its menu open and puts the dialog in place of the menu's
  lines, with the keyboard in the box, in each of the three menus and
  at a desktop's and a phone's size, inside the window;
* an address of the "Shared with" list has its two controls beside it,
  and one too long for that has them under it;
* the keys typed in the box are the box's: the arrows walk the listed
  users instead of the menu's lines, Enter takes the marked user and
  then shares, and Tab goes round the dialog instead of closing the
  menu;
* Escape in the dialog and its Close button close the dialog and the
  menu that held it, and the keyboard is back on the "…" button;
* a press outside closes the menu and the dialog with it, and the menu
  opened again shows its lines;
* a window that changes size keeps the menu that holds the dialog (a
  phone's keyboard does that), placed anew inside the window;
* the list the daemon sends while the dialog is open waits for the menu
  to close, while the daemon's ``shares`` answer repaints the dialog;
* a chat another user shared read-only takes no key and no press: the
  notice stands over the disabled text box; shared in full, it takes
  a message;
* the Sharing row of the Filter and group menu sends its choice as the
  ``scope`` of ``getHistory``.

What the dialog sends and paints for each answer, the marks on shared
rows, the owner-only lines and the tab's state are tested in jsdom
(``webapp/test/sharing.test.js``, ``sharedTab.test.js``,
``historySharingFilter.test.js``).  No daemon runs here: the commands
``getShares`` and ``setShare`` and the ``scope`` filter are another
module's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from playwright.sync_api import Browser, BrowserContext, Locator, Page, expect, sync_playwright

from kiss.server.web_server import _SHARE_PAGE_LIGHT_VARS_CSS, _THEME_VARS_CSS
from kiss.tests.webapp.test_history_failed_red_cross import _build_test_page, _sample_sessions

_MEDIA = Path(__file__).resolve().parents[2] / "webapp" / "media"

ALICE = "alice@example.com"
BOB = "bob@example.com"
CAROL = "carol@example.com"
USERS = [ALICE, BOB, CAROL, "dave@example.org"]

_PHONE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1"
)

_MORE = ":scope > .sidebar-item-more"
_MENU = ":scope > .sidebar-item-actions"
_SHARE = ":scope > .sidebar-item-actions > .sidebar-item-share"
_FORM = ":scope > .sidebar-item-actions > .sidebar-share-form"
_BOX = f'{_FORM} input[name="grantee"]'

_SHARE_COMMANDS_JS = (
    "() => window.__postedMessages"
    ".filter(m => m.type === 'getShares' || m.type === 'setShare')"
)
_FOCUS_JS = """() => {
  const el = document.activeElement;
  if (el.matches('input[type="radio"]')) return 'mode:' + el.value;
  if (el.matches('input[name="grantee"]')) return 'box';
  if (el.matches('.sidebar-share-row-mode')) return 'access:' + el.dataset.grantee;
  if (el.matches('.sidebar-share-remove')) return 'remove:' + el.dataset.grantee;
  if (el.matches('.sidebar-item-share')) return 'Share line';
  if (el.matches('.sidebar-item-more')) return 'menu button';
  return el.textContent.trim() || el.tagName;
}"""

# The generations of the lists the page asked the daemon for.
_LIST_REQUESTS_JS = (
    "() => window.__postedMessages.filter(m => m.type === 'getHistory').map(m => m.generation)"
)
# Whether the menu of *row* is inside the window.
_MENU_INSIDE_JS = """row => {
  const box = row.querySelector(':scope > .sidebar-item-actions').getBoundingClientRect();
  return box.left >= 0 && box.top >= 0 && box.right <= innerWidth && box.bottom <= innerHeight;
}"""

# Resolves in the browser's next frame.  A window that changed size is
# told so (`resize`) at the start of a frame, before the frame's
# callbacks: after this, the page has dealt with its new size.
_NEXT_FRAME_JS = "() => new Promise(resolve => requestAnimationFrame(() => resolve(true)))"

# How far the open menu of *row* reaches outside the window, by side
# (nothing when it is inside), and what of it is on show.
_MENU_LOOK_JS = """row => {
  const menu = row.querySelector(':scope > .sidebar-item-actions');
  const box = menu.getBoundingClientRect();
  const out = {};
  if (box.left < 0) out.left = -box.left;
  if (box.top < 0) out.top = -box.top;
  if (box.right > innerWidth) out.right = box.right - innerWidth;
  if (box.bottom > innerHeight) out.bottom = box.bottom - innerHeight;
  const shown = Array.from(menu.children)
    .filter(child => getComputedStyle(child).display !== 'none')
    .map(child => child.classList[0]);
  return {
    open: menu.matches(':popover-open'), out, shown,
    width: box.width, left: box.left, right: box.right,
  };
}"""

# The left and the right edge of the sidebar.
_SIDEBAR_JS = """() => {
  const side = document.getElementById('sidebar').getBoundingClientRect();
  return {left: side.left, right: side.right};
}"""


def _session(chat_id: str, task_id: str, title: str, **marks: Any) -> dict[str, Any]:
    """A finished one-task chat as the daemon lists it, with its sharing *marks*.

    The daemon lists the id of a task as a string (``_coerce_id`` in
    ``kiss.server.server``), and looks a shared task up by the string
    the page sends back.
    """
    done = _sample_sessions()[2]
    return {
        **done,
        "id": chat_id,
        "task_id": task_id,
        "title": title,
        "preview": title,
        "timestamp": done["timestamp"] - int(task_id),
        **marks,
    }


def sample_rows() -> list[dict[str, Any]]:
    """The chats of the list: two of the user's own (one shared with two
    users) and two that other users shared, read-only and in full."""
    own = {"access": "owner", "shared_by": ""}
    return [
        _session("chat-own", "1", "Write the quarterly report", **own, shared_with=0),
        _session("chat-out", "2", "Plan the product launch", **own, shared_with=2),
        _session("chat-read", "3", "Review the budget", access="read", shared_by=ALICE,
                 shared_with=0),
        _session("chat-full", "4", "Fix the login bug", access="full", shared_by=BOB,
                 shared_with=0),
    ]


def sample_projects() -> list[dict[str, Any]]:
    """The projects of the list: the user's own, shared with one user,
    and two that another user shared, read-only and in full."""
    base = {"description": "", "settings": {}, "isPinned": False, "createdAt": 1700000000,
            "updatedAt": 1700000000}
    return [
        {**base, "id": "p-own", "name": "Paper", "access": "owner", "sharedBy": "",
         "sharedWith": 1},
        {**base, "id": "p-read", "name": "Archive", "access": "read", "sharedBy": ALICE,
         "sharedWith": 0},
        {**base, "id": "p-full", "name": "Lab", "access": "full", "sharedBy": ALICE,
         "sharedWith": 0},
    ]


def open_page(
    browser: Browser,
    width: int = 1280,
    height: int = 800,
    *,
    light: bool = False,
    phone: bool = False,
) -> tuple[BrowserContext, Page]:
    """Open the page as the daemon serves it, with the sample chats and projects listed.

    The shipped body with ``main.css``, the two palettes the daemon
    inlines, ``remote-codex.css`` and ``main.js``; no daemon answers,
    the test feeds the events (``window.__post``) and reads what the
    page sends (``window.__postedMessages``).

    Args:
        browser: The Chromium to open the page in.
        width: The window's width.
        height: The window's height.
        light: Whether the page wears the light palette.
        phone: Whether the browser says it is a phone (the page then
            lays itself out for touch, with the Chats list in a drawer).

    Returns:
        ``(context, page)``; the caller closes the context.
    """
    options: dict[str, Any] = {"viewport": {"width": width, "height": height}}
    if phone:
        options.update(user_agent=_PHONE_UA, is_mobile=True, has_touch=True)
    context = browser.new_context(**options)
    page = context.new_page()
    styles = (
        f"<style>{_THEME_VARS_CSS}{_SHARE_PAGE_LIGHT_VARS_CSS}</style>"
        f"<style>{(_MEDIA / 'remote-codex.css').read_text(encoding='utf-8')}</style>"
    )
    page.set_content(_build_test_page().replace("</head>", styles + "</head>", 1),
                     wait_until="load")
    assert page.evaluate("() => window.__iifeError") is None
    # The keyboard model the page's menus share; chat.html loads it
    # before main.js, which looks it up when a menu opens.
    page.add_script_tag(path=str(_MEDIA / "contentContextMenu.js"))
    page.evaluate(
        "light => {"
        " document.getElementById('app').style.display = '';"
        " document.getElementById('kiss-server-loading').style.display = 'none';"
        " document.body.classList.toggle('light-theme', light);"
        " document.getElementById('sidebar').classList.add('open');"
        " }",
        light,
    )
    post(page, {"type": "projects", "projects": sample_projects(), "chatProjects": {}})
    asked = page.evaluate(_LIST_REQUESTS_JS)
    post(page, {"type": "history", "sessions": sample_rows(), "offset": 0,
                "generation": asked[-1] if asked else 0})
    expect(page.locator("#history-list .history-chat-group")).to_have_count(len(sample_rows()))
    # A chat is listed folded: unfold every one, as a user who looks at
    # its tasks does.
    page.evaluate(
        "() => document.querySelectorAll("
        "'#history-list .history-chat-group.collapsed .history-chat-collapse')"
        ".forEach(fold => fold.click())"
    )
    return context, page


def post(page: Page, event: dict[str, Any]) -> None:
    """Give the page *event* as the daemon would."""
    page.evaluate("event => window.__post(event)", event)


def task_row(page: Page, chat_id: str) -> Locator:
    """The task panel of the one task of chat *chat_id*."""
    return page.locator(
        f'#history-list .history-chat-group[data-chat-id="{chat_id}"] .running-item'
    )


def chat_header(page: Page, chat_id: str) -> Locator:
    """The header of the chat panel of *chat_id*."""
    return page.locator(
        f'#history-list .history-chat-group[data-chat-id="{chat_id}"] > .history-chat-header'
    )


def project_header(page: Page, project_id: str) -> Locator:
    """The header of the panel of project *project_id*."""
    return page.locator(
        f'#history-list .history-project[data-project-id="{project_id}"] > .history-project-header'
    )


def open_dialog(row: Locator) -> Locator:
    """Open the menu of *row* and press its Share line; the dialog's form."""
    row.locator(_MORE).click()
    row.locator(_SHARE).click()
    form = row.locator(_FORM)
    expect(form).to_be_visible()
    return form


def answer(
    page: Page,
    shares: list[dict[str, str]],
    users: list[str] | None = None,
    error: str = "",
) -> None:
    """The daemon's ``shares`` answer to the last command of the dialog.

    Args:
        page: The page whose dialog is open.
        shares: Who the item is shared with: ``{"grantee", "mode"}`` each.
        users: The users the item can be shared with (default ``USERS``).
        error: Why the daemon refused the command; ``""`` when it did not.
    """
    command = page.evaluate(_SHARE_COMMANDS_JS)[-1]
    event: dict[str, Any] = {
        "type": "shares",
        "kind": command["kind"],
        "id": command["id"],
        "token": command["token"],
        "shares": shares,
        "users": USERS if users is None else users,
    }
    if error:
        event["error"] = error
    post(page, event)


def _menu_look(row: Locator) -> dict[str, Any]:
    """Whether the menu of *row* is open, where it reaches outside the window, and its lines."""
    look: dict[str, Any] = row.evaluate(_MENU_LOOK_JS)
    return look


def _listed_users(form: Locator) -> list[str]:
    """The users listed under the dialog's box, top to bottom."""
    users: list[str] = form.locator(".sidebar-share-user").all_text_contents()
    return users


@pytest.fixture(scope="module")
def _browser():
    """One headless Chromium for every test of the module."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            yield browser
        finally:
            browser.close()


@pytest.mark.parametrize(
    ("kind", "item", "size", "phone"),
    [
        ("task", "2", (1280, 800), False),
        ("chat", "chat-out", (1280, 800), False),
        ("project", "p-own", (1280, 800), False),
        ("task", "2", (390, 844), True),
        ("chat", "chat-out", (390, 844), True),
        ("project", "p-own", (390, 844), True),
    ],
)
def test_share_opens_its_dialog_inside_the_open_menu(_browser, kind, item, size, phone) -> None:
    """Share of a task's, a chat's and a project's menu keeps the menu
    open and puts the dialog in place of its lines, inside the window
    and inside the width of the sidebar at a desktop's and a phone's
    size, with the keyboard in the box; the daemon is asked who the item
    is shared with, and its answer lists the users and the shares, with
    which the menu still fits."""
    context, page = open_page(_browser, *size, phone=phone)
    try:
        row = {
            "task": task_row(page, "chat-out"),
            "chat": chat_header(page, "chat-out"),
            "project": project_header(page, "p-own"),
        }[kind]
        row.locator(_MORE).click()
        lines = _menu_look(row)
        assert lines["open"] and lines["out"] == {}, lines
        assert "sidebar-item-share" in lines["shown"], lines

        row.locator(_SHARE).click()
        form = row.locator(_FORM)
        expect(form).to_be_visible()
        expect(form.locator(".sidebar-share-title")).to_have_text(f"Share {kind}")
        look = _menu_look(row)
        assert look["open"] and look["out"] == {}, look
        assert look["shown"] == ["sidebar-inline-form"], look
        assert page.evaluate(_FOCUS_JS) == "box"
        asked = page.evaluate(_SHARE_COMMANDS_JS)
        assert [(c["type"], c["kind"], c["id"]) for c in asked] == [("getShares", kind, item)]
        note = form.locator(".sidebar-share-note")
        expect(note).to_have_text("Loading...")
        # On a machine nobody else uses, the box says so in full.
        answer(page, [], users=[])
        expect(note).to_have_text("No other users yet")
        assert note.evaluate("note => note.scrollWidth <= note.clientWidth"), "the note is cut"

        answer(page, [{"grantee": ALICE, "mode": "read"}, {"grantee": BOB, "mode": "full"}])
        assert _listed_users(form) == USERS
        expect(form.locator(".sidebar-share-grantee")).to_have_text([ALICE, BOB])
        grown = _menu_look(row)
        assert grown["open"] and grown["out"] == {}, grown
        # The card is as wide as the dialog likes to be (300px in its
        # frame) where the sidebar is wide enough, a phone's drawer;
        # else as wide as the sidebar lets it, 8px from either edge.
        side = page.evaluate(_SIDEBAR_JS)
        assert grown["width"] == min(310, side["right"] - side["left"] - 16), (grown, side)
        assert side["left"] <= grown["left"] and grown["right"] <= side["right"], (grown, side)
        # Every control of the dialog is inside the menu's card.
        boxes = form.evaluate(
            "form => { const card = form.parentElement.getBoundingClientRect();"
            " return Array.from(form.querySelectorAll('input, select, button'), el => {"
            "   const r = el.getBoundingClientRect();"
            "   return r.left >= card.left - 0.5 && r.right <= card.right + 0.5; }); }"
        )
        assert all(boxes), boxes
    finally:
        context.close()


# Each row of the dialog's "Shared with" list: whether its two controls
# (the access and the cross) stand beside the address or under it, on
# how many lines the address is written, and whether the row is inside
# the dialog.
_SHARE_ROWS_JS = """form => {
  const card = form.getBoundingClientRect();
  return Array.from(form.querySelectorAll('.sidebar-share-row'), row => {
    const address = row.querySelector('.sidebar-share-grantee');
    const text = address.getBoundingClientRect();
    const controls = row.querySelector('.sidebar-share-row-controls').getBoundingClientRect();
    const line = parseFloat(getComputedStyle(address).lineHeight);
    return {
      controls: controls.top >= text.bottom - 0.5 ? 'under' : 'beside',
      lines: Math.round(text.height / line),
      inside: text.left >= card.left && controls.right <= card.right + 0.5
        && text.right <= card.right + 0.5,
    };
  });
}"""


@pytest.mark.parametrize(
    ("size", "phone", "controls"),
    [
        ((1920, 1080), False, "beside"),
        ((1280, 800), False, "under"),
        ((390, 844), True, "beside"),
    ],
)
def test_a_long_address_takes_its_line_and_its_controls_go_under_it(
    _browser, size, phone, controls,
) -> None:
    """In the list of the users an item is shared with, an address has
    its access and its cross beside it, on one line; an address too long
    for that takes the line to itself, written out in full on as many
    lines as it needs, with the two controls under it.  In a dialog at
    its full width (a phone's drawer, the sidebar of a wide window) an
    everyday address has them beside it; in the sidebar of a laptop's
    window, which the dialog stays inside, it has them under it.  In the
    list of users to choose from, a long address is cut short and says
    the whole of itself to the pointer that rests on it."""
    long = "a.very.long.first.name.and.surname@a-long-department.example-university.edu"
    context, page = open_page(_browser, *size, phone=phone)
    try:
        form = open_dialog(chat_header(page, "chat-out"))
        answer(page, [{"grantee": long, "mode": "full"}, {"grantee": ALICE, "mode": "read"}],
               users=[long, ALICE, BOB])
        expect(form.locator(".sidebar-share-grantee")).to_have_text([long, ALICE])
        rows = form.evaluate(_SHARE_ROWS_JS)
        assert rows[0]["controls"] == "under" and rows[0]["lines"] >= 2, rows
        assert rows[1] == {"controls": controls, "lines": 1, "inside": True}, rows
        assert rows[0]["inside"], rows
        listed = form.locator(".sidebar-share-user").first
        expect(listed).to_have_attribute("title", long)
        cut = listed.evaluate("option => option.scrollWidth > option.clientWidth")
        assert cut, "the listed address is cut short at the list's edge"
    finally:
        context.close()


def test_keys_in_the_dialog_are_the_dialogs(_browser) -> None:
    """Typing in the box filters the users; Down and Up walk the listed
    users and not the lines of the menu; Enter takes the marked user's
    address and the next Enter shares with it in the mode chosen; Tab
    and Shift+Tab go round the dialog's controls and the menu stays
    open."""
    context, page = open_page(_browser)
    try:
        row = task_row(page, "chat-own")
        form = open_dialog(row)
        answer(page, [])
        box = row.locator(_BOX)
        expect(form.locator(".sidebar-share-list")).to_have_text("Not shared with anyone yet")

        page.keyboard.type("exa")
        assert _listed_users(form) == USERS
        page.keyboard.press("Backspace")
        page.keyboard.press("Backspace")
        page.keyboard.press("Backspace")
        page.keyboard.type(".com")
        assert _listed_users(form) == [ALICE, BOB, CAROL]
        marked = form.locator('.sidebar-share-user[aria-selected="true"]')
        expect(marked).to_have_text(ALICE)
        page.keyboard.press("ArrowDown")
        page.keyboard.press("ArrowDown")
        expect(marked).to_have_text(CAROL)
        page.keyboard.press("ArrowUp")
        expect(marked).to_have_text(BOB)
        assert page.evaluate(_FOCUS_JS) == "box", "the arrows did not walk the menu's lines"
        # Home and End move the caret in the box, not the keyboard to a line.
        page.keyboard.press("Home")
        page.keyboard.press("End")
        assert page.evaluate(_FOCUS_JS) == "box"
        page.keyboard.press("Enter")
        expect(box).to_have_value(BOB)
        assert len(page.evaluate(_SHARE_COMMANDS_JS)) == 1, "the first Enter only took the address"

        # Tab goes round: the box, the two modes (one stop: a radio
        # group), Share, Close, and the box again; Shift+Tab goes back.
        walked = []
        for _ in range(4):
            page.keyboard.press("Tab")
            walked.append(page.evaluate(_FOCUS_JS))
        assert walked == ["mode:read", "Share", "Close", "box"], walked
        page.keyboard.press("Shift+Tab")
        assert page.evaluate(_FOCUS_JS) == "Close"
        page.keyboard.press("Shift+Tab")
        page.keyboard.press("Shift+Tab")
        assert page.evaluate(_FOCUS_JS) == "mode:read"
        # Down on the mode picks Full, as on every radio group.
        page.keyboard.press("ArrowDown")
        assert page.evaluate(_FOCUS_JS) == "mode:full"
        assert _menu_look(row)["open"], "Tab and the arrows left the menu open"

        page.keyboard.press("Enter")
        sent = page.evaluate(_SHARE_COMMANDS_JS)[-1]
        assert (sent["type"], sent["kind"], sent["id"], sent["grantee"], sent["mode"]) == (
            "setShare", "task", "1", BOB, "full",
        )
        expect(form.locator("button[type=submit]")).to_be_disabled()
        answer(page, [{"grantee": BOB, "mode": "full"}])
        expect(form.locator("button[type=submit]")).to_be_enabled()
        expect(box).to_have_value("")
        expect(form.locator(".sidebar-share-grantee")).to_have_text([BOB])
        # With a share listed, the round takes in its access and its cross.
        # The list of users is no stop, though it scrolls under the
        # empty box (four users in three lines): it is walked from the box.
        box.focus()
        walked = []
        for _ in range(6):
            page.keyboard.press("Tab")
            walked.append(page.evaluate(_FOCUS_JS))
        assert walked == [
            "mode:full", "Share", "Close", f"access:{BOB}", f"remove:{BOB}", "box",
        ], walked
    finally:
        context.close()


def test_closing_the_dialog_closes_its_menu(_browser) -> None:
    """Escape in the dialog and its Close button close the dialog and
    the menu that held it, and give the keyboard back to the "…"
    button; the Chats panel stays.  The menu opened again shows its
    lines, and its Share opens the dialog anew, empty."""
    context, page = open_page(_browser)
    try:
        row = chat_header(page, "chat-own")
        form = open_dialog(row)
        answer(page, [])
        page.keyboard.type("al")
        page.keyboard.press("Escape")
        expect(form).to_have_count(0)
        assert not _menu_look(row)["open"], "Escape closed the menu with its dialog"
        assert page.evaluate(_FOCUS_JS) == "menu button"
        assert page.evaluate("document.getElementById('sidebar').classList.contains('open')")
        # Enter on the "…" button opens the menu, which shows its lines.
        page.keyboard.press("Enter")
        look = _menu_look(row)
        assert look["open"] and "sidebar-item-share" in look["shown"], look
        assert "sidebar-inline-form" not in look["shown"], look
        row.locator(_SHARE).click()
        expect(row.locator(_BOX)).to_have_value("")
        expect(row.locator(_BOX)).to_be_focused()
        form.get_by_role("button", name="Close").click()
        expect(form).to_have_count(0)
        assert not _menu_look(row)["open"], "Close closed the menu with its dialog"
        assert page.evaluate(_FOCUS_JS) == "menu button"
        assert page.evaluate("document.getElementById('sidebar').classList.contains('open')")
    finally:
        context.close()


def test_a_press_outside_closes_the_menu_and_its_dialog(_browser) -> None:
    """A press outside the menu closes it, and the dialog goes with it:
    the menu opened again shows its lines, and the dialog opened again
    is a new one, which asks the daemon again."""
    context, page = open_page(_browser)
    try:
        row = project_header(page, "p-own")
        form = open_dialog(row)
        answer(page, [{"grantee": ALICE, "mode": "read"}])
        page.keyboard.type("bob")
        page.locator("#history-search").click()
        assert not _menu_look(row)["open"]
        expect(form).to_have_count(0)

        row.locator(_MORE).click()
        look = _menu_look(row)
        assert look["open"] and "sidebar-inline-form" not in look["shown"], look
        row.locator(_SHARE).click()
        expect(row.locator(_BOX)).to_have_value("")
        asked = page.evaluate(_SHARE_COMMANDS_JS)
        assert [c["type"] for c in asked] == ["getShares", "getShares"]
        assert asked[0]["token"] != asked[1]["token"]
        # The answer to the dialog that was closed says nothing in the new one.
        post(page, {"type": "shares", "kind": "project", "id": "p-own", "token": asked[0]["token"],
                    "shares": [{"grantee": CAROL, "mode": "full"}], "users": USERS})
        expect(row.locator(f"{_FORM} .sidebar-share-grantee")).to_have_count(0)
    finally:
        context.close()


def test_a_resized_window_keeps_the_menu_that_holds_the_dialog(_browser) -> None:
    """A row's menu closes when the window changes size, but not the one
    that holds the dialog (the keyboard of a phone, coming up for the
    box, changes the window's size): it is placed anew inside the
    window, with what was typed.  That holds for a window so short that
    it no longer shows the row the menu hangs from: the menu's card is
    then as tall as the window lets it be, and scrolls."""
    context, page = open_page(_browser, 390, 844, phone=True)
    try:
        row = task_row(page, "chat-own")
        open_dialog(row)
        answer(page, [{"grantee": ALICE, "mode": "read"}])
        row.locator(_BOX).fill("car")
        for height in (520, 300):
            page.set_viewport_size({"width": 390, "height": height})
            # The page places the menu when the browser tells it of the
            # new size, which is after the size changed.
            page.wait_for_function(_MENU_INSIDE_JS, arg=row.element_handle(), timeout=5000)
            look = _menu_look(row)
            assert look["open"] and look["out"] == {}, (height, look)
            expect(row.locator(_BOX)).to_have_value("car")
        below = row.locator(_MORE).evaluate(
            "more => more.getBoundingClientRect().top > innerHeight"
        )
        assert below, "the 300px window does not show the row's button"
        page.set_viewport_size({"width": 390, "height": 520})
        page.wait_for_function("() => innerHeight === 520")
        page.evaluate(_NEXT_FRAME_JS)
        # A menu without the dialog still closes.
        page.keyboard.press("Escape")
        row.locator(_MORE).click()
        look = _menu_look(row)
        assert look["open"] and "sidebar-inline-form" not in look["shown"], look
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_function(
            "() => !document.querySelector('#history-list .sidebar-item-actions:popover-open')"
        )
    finally:
        context.close()


def test_the_list_waits_for_the_menu_while_the_answer_paints_the_dialog(_browser) -> None:
    """A list the daemon sends while the dialog is open is held back, as
    by every open menu, so the dialog is not rebuilt under the user; the
    daemon's answer to Share paints the dialog at once.  The list lands
    when the dialog is closed, which closes the menu, with the new mark
    of the row."""
    context, page = open_page(_browser)
    try:
        row = task_row(page, "chat-own")
        form = open_dialog(row)
        answer(page, [])
        row.locator(_BOX).fill(ALICE)
        page.keyboard.press("Enter")
        # The daemon stored the share: its nudge makes the page ask for
        # the list, and the list says the task is shared with one user.
        asked = len(page.evaluate(_LIST_REQUESTS_JS))
        post(page, {"type": "tasks_updated"})
        requests = page.evaluate(_LIST_REQUESTS_JS)
        assert len(requests) == asked + 1, "the nudge made the page ask for its list"
        rows = [
            {**r, "shared_with": 1} if r["id"] == "chat-own" else r
            for r in sample_rows()
        ]
        post(page, {"type": "history", "sessions": rows, "offset": 0,
                    "generation": requests[-1]})
        answer(page, [{"grantee": ALICE, "mode": "read"}])
        expect(form.locator(".sidebar-share-grantee")).to_have_text([ALICE])
        expect(form).to_be_visible()
        assert _menu_look(row)["open"]
        mark = task_row(page, "chat-own").locator(":scope > .sidebar-item-shared")
        expect(mark).to_be_hidden()

        form.get_by_role("button", name="Close").click()
        expect(mark).to_be_visible()
        expect(mark).to_have_attribute("aria-label", "Shared with 1 user")
    finally:
        context.close()


# Drags a PDF over the composer and drops it there, as the browser does
# with a file from the desktop; tells whether the composer lit up under
# it and which files are attached afterwards.
_DROP_FILE_JS = """name => {
  const box = document.getElementById('input-container');
  const dataTransfer = new DataTransfer();
  dataTransfer.items.add(new File(['bytes'], name, {type: 'application/pdf'}));
  const drag = {bubbles: true, cancelable: true, dataTransfer};
  box.dispatchEvent(new DragEvent('dragover', drag));
  const lit = box.classList.contains('drag-over');
  box.dispatchEvent(new DragEvent('drop', drag));
  const names = document.querySelectorAll('#file-chips .file-chip > span:not(.fc-icon, .fc-rm)');
  return {lit, attached: Array.from(names, name => name.textContent)};
}"""


def _tab_id(page: Page) -> str:
    """The id of the page's first tab."""
    tab: str = page.evaluate("() => window.__postedMessages.find(m => m.type === 'ready').tabId")
    return tab


def _share_becomes(page: Page, tab: str, chat_id: str, mode: str) -> None:
    """Give the page the daemon's frames after ALICE changed her share of a chat to *mode*.

    The ``status`` of *tab*, which shows chat *chat_id*, says what its
    user may do now; the page asks for its list again (every ``status``
    makes it), and the list says the same of the chat's row.
    """
    post(page, {"type": "status", "tabId": tab, "running": False, "access": mode,
                "sharedBy": ALICE})
    rows = [{**row, "access": mode} if row["id"] == chat_id else row for row in sample_rows()]
    post(page, {"type": "history", "sessions": rows, "offset": 0,
                "generation": page.evaluate(_LIST_REQUESTS_JS)[-1]})


def test_a_read_only_chat_takes_no_key_and_no_press(_browser) -> None:
    """The chat another user shared read-only says so over its text box,
    which takes no key; Send takes no press, and a file dropped on the
    composer is not attached.  The composer folded to its row of buttons
    (a phone folds it while a task runs) still says so.  Shared in full,
    the same chat says who shared it and takes a file and a message.
    A share that changes while the chat is open is followed at once, by
    the text box, the notice and the chat's row of the Chats panel."""
    context, page = open_page(_browser)
    try:
        tab = _tab_id(page)
        replay = {"type": "task_events", "tabId": tab, "events": [], "task": "Review the budget",
                  "chat_id": "chat-read"}
        post(page, {**replay, "access": "read", "sharedBy": ALICE})
        notice = page.locator("#share-notice")
        box = page.locator("#task-input")
        mark = chat_header(page, "chat-read").locator(":scope > .sidebar-item-shared")
        expect(notice).to_be_visible()
        expect(notice).to_have_text(f"Shared by {ALICE}: read-only")
        expect(mark).to_have_attribute("aria-label", f"Shared by {ALICE}, read-only")
        expect(box).to_be_disabled()
        expect(page.locator("#send-btn")).to_be_disabled()
        above = page.evaluate(
            "() => document.getElementById('share-notice').getBoundingClientRect().bottom"
            " <= document.getElementById('task-input').getBoundingClientRect().top"
        )
        assert above, "the notice stands over the text box"
        sent = "() => window.__postedMessages.filter(m => m.type === 'submit').length"
        box.click(force=True)
        page.keyboard.type("hello")
        page.keyboard.press("Enter")
        page.locator("#send-btn").click(force=True)
        expect(box).to_have_value("")
        assert page.evaluate(sent) == 0
        # The more-actions menu offers no attachment and no promptlet.
        page.locator("#more-btn").click()
        expect(page.locator("#upload-btn")).to_be_disabled()
        expect(page.locator("#tricks-btn")).to_be_disabled()
        page.keyboard.press("Escape")
        assert page.evaluate(_DROP_FILE_JS, "refused.pdf") == {"lit": False, "attached": []}
        handle = page.locator("#input-drawer-btn")
        handle.click()
        expect(box).to_be_hidden()
        expect(notice).to_be_visible()
        handle.click()
        expect(box).to_be_visible()

        _share_becomes(page, tab, "chat-read", "full")
        expect(notice).to_have_text(f"Shared by {ALICE}")
        expect(box).to_be_enabled()
        expect(mark).to_have_attribute("aria-label", f"Shared by {ALICE}, full access")
        expect(mark).to_be_visible()
        assert page.evaluate(_DROP_FILE_JS, "taken.pdf") == {"lit": True, "attached": ["taken.pdf"]}
        expect(page.locator("#file-chips .file-chip:not(.pending)")).to_have_count(1)
        box.click()
        page.keyboard.type("hello")
        page.keyboard.press("Enter")
        assert page.evaluate(sent) == 1

        # Read-only again, under the user's hands: the box closes over
        # what is typed in it, and Enter sends none of it.
        page.keyboard.type("and more")
        _share_becomes(page, tab, "chat-read", "read")
        expect(notice).to_have_text(f"Shared by {ALICE}: read-only")
        expect(box).to_be_disabled()
        expect(box).to_have_value("and more")
        expect(mark).to_have_attribute("aria-label", f"Shared by {ALICE}, read-only")
        expect(mark).to_be_visible()
        page.keyboard.press("Enter")
        assert page.evaluate(sent) == 1
    finally:
        context.close()


def test_the_sharing_filter_sends_its_choice_as_the_scope(_browser) -> None:
    """The Sharing row of the Filter and group menu offers All, Owner
    and Shared by others; the choice is the ``scope`` of the list the
    page asks for, and the row shows it."""
    context, page = open_page(_browser)
    try:
        scopes = (
            "() => window.__postedMessages.filter(m => m.type === 'getHistory').map(m => m.scope)"
        )
        assert set(page.evaluate(scopes)) == {""}
        page.click("#history-filter-btn")
        row = page.locator('#history-filter-menu > .fg-row[data-fg="sharing"]')
        expect(row.locator(".fg-row-name")).to_have_text("Sharing")
        expect(row.locator(".fg-row-value")).to_have_text("All")
        row.click()
        options = page.locator("#fg-sharing > .fg-option")
        expect(options).to_have_text(["All", "Owner", "Shared by others"])
        options.nth(2).click()
        expect(row.locator(".fg-row-value")).to_have_text("Shared by others")
        assert page.evaluate(scopes)[-1] == "shared"
        options.nth(1).click()
        expect(row.locator(".fg-row-value")).to_have_text("Owner")
        assert page.evaluate(scopes)[-1] == "mine"
        expect(page.locator("#history-filter-btn")).to_have_attribute(
            "aria-label", "Filter and group (1 filter on)"
        )
        options.nth(0).click()
        assert page.evaluate(scopes)[-1] == ""
    finally:
        context.close()
