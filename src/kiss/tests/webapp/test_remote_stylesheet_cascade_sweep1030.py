# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
# ruff: noqa: F811  (module fixtures imported from
#   kiss.tests.webapp.remote_static_page are used by param name)
"""End-to-end cascade tests of the remote page's stylesheets.

These tests render the REAL page returned by
:func:`kiss.server.web_server._build_html` (``media/chat.html`` with
``main.css``, ``remote-codex.css``, the inlined palettes and
``brand.css``) in headless Chromium and read what the browser computes:

* The Machine row of the Filter and group menu ships ``hidden``
  (chat.html) and stays hidden until a remote machine is registered;
  the row's own ``display`` must not undo the attribute.
* The sign-in panel's box wears the frame of the password view's box
  without its shadow (it lies in a row of the chat pane), and the
  restart question the frame of the settings' other inline box.
* What used to be a dialog lies in the flow of the page: the sign-in
  panel in a window too short for it stays inside the window and
  scrolls to its controls, the restart question scrolls with the
  settings it is part of, and the settings' Close button takes the
  press wherever the settings are scrolled.
* The icons of a history row's menu read in the theme's secondary text
  step at rest and in its foreground under the pointer, a favourite in
  the theme's favourite colour and a copied button in the theme's ok
  colour.
* The settings panel has the theme's widget-border hairline under it
  and no elevation.
* The Schedule row editor's Save button is the form's
  primary button, not the red button of the delete confirmation it
  shares a class with.
* The elements whose classes meet in main.js (a promptlet row, the
  prompt toast's field, a strip tab, the Stop button, the folder
  picker's buttons) render as the winning rules say.
* The states the remote skin restyles still show: the composer's
  pending question and dragged file, the voice button's recording and
  transcribing colours, the Filter and group button's fill under the
  pointer and while its menu is open and its dot while a filter is on,
  the Stop button's hover and a focused settings field.

The static server never answers the websocket, so main.js keeps the
page in its shipped state (no machine registered).  No mocks, patches
or fakes: a real HTTP server serves the real assets to a real browser.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from playwright.sync_api import Browser, Page

from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.webapp.remote_static_page import browser, remote_url  # noqa: F401

# main.js reveals #app only after the websocket handshake, which never
# happens against a static server: every attempt fails, the shim says
# so in a message on the window, and main.js veils #app again with an
# inline `display: none`.  The listener, added after main.js's own,
# takes that style off before the dispatch of that message returns, so
# #app is laid out by its own stylesheets (a column on a phone, the
# grid of the desktop page: remote-codex.css) and what opens in its
# flow is measured where the page puts it.  No MutationObserver is told
# of a change before then, so none of the page's finds #app veiled: the
# guard of a panel that fills the window (media/panelExpand.js) would
# give the window back.  The veil itself and the password view stay
# away under !important rules.
_PREPARE_JS = """
() => {
  const style = document.createElement('style');
  style.textContent = `
    #kiss-server-loading { display: none !important; }
    #auth-modal { display: none !important; }
  `;
  document.head.appendChild(style);
  const app = document.getElementById('app');
  const unveil = () => { if (app.style.display) app.style.display = ''; };
  window.addEventListener('message', unveil);
  unveil();
}
"""

# The frame of a box, as computed.
_FRAME_JS = """
(sel) => {
  const cs = getComputedStyle(document.querySelector(sel));
  return {
    background: cs.backgroundColor,
    border: [cs.borderTopWidth, cs.borderTopStyle, cs.borderTopColor].join(' '),
    radius: cs.borderTopLeftRadius,
    shadow: cs.boxShadow,
  };
}
"""

# A chat's header with its fold button and a history row as
# renderHistory builds them (the row a `.sidebar-item .running-item`
# with its "…" button and that button's menu of action buttons, each
# holding its 12px icon), the row's menu open.
_ROW_BUILD_JS = """
() => {
  const icon = '<svg width="12" height="12"></svg>';
  const header = document.createElement('div');
  header.id = 'probe-header';
  header.className = 'history-chat-header';
  header.innerHTML =
    '<button class="sidebar-item-collapse history-chat-collapse">' + icon + '</button>';
  const row = document.createElement('div');
  row.id = 'probe-row';
  row.className = 'sidebar-item running-item';
  row.innerHTML =
    '<button class="sidebar-item-more">' + icon + '</button>' +
    '<div class="sidebar-item-actions" popover="auto">' +
    '<button class="sidebar-item-favorite">' + icon + '</button>' +
    '<button class="sidebar-item-favorite favorited">' + icon + '</button>' +
    '<button class="sidebar-item-pin">' + icon + '</button>' +
    '<button class="sidebar-item-pin pinned">' + icon + '</button>' +
    '<button class="sidebar-item-copy">' + icon + '</button>' +
    '<button class="sidebar-item-copy copied">' + icon + '</button>' +
    '</div>';
  document.getElementById('history-list').append(header, row);
  row.querySelector('.sidebar-item-actions').showPopover();
}
"""

# The colours of that row's buttons and of the header's fold button,
# next to the palette names resolved in the same place.
_ROW_COLOURS_JS = """
() => {
  const row = document.getElementById('probe-row');
  const probe = (value) => {
    const el = document.createElement('span');
    el.style.color = value;
    row.appendChild(el);
    const colour = getComputedStyle(el).color;
    el.remove();
    return colour;
  };
  const colour = (sel) => getComputedStyle(row.querySelector(sel)).color;
  return {
    fg: probe('var(--fg)'),
    dim: probe('var(--dim)'),
    faint: probe('var(--faint)'),
    favorite: probe('var(--favorite)'),
    ok: probe('var(--status-ok)'),
    favoriteBtn: colour('.sidebar-item-favorite:not(.favorited)'),
    favorited: colour('.sidebar-item-favorite.favorited'),
    pinBtn: colour('.sidebar-item-pin:not(.pinned)'),
    pinned: colour('.sidebar-item-pin.pinned'),
    copyBtn: colour('.sidebar-item-copy:not(.copied)'),
    copied: colour('.sidebar-item-copy.copied'),
    collapseBtn: getComputedStyle(
      document.querySelector('#probe-header > .sidebar-item-collapse')).color,
  };
}
"""

# The settings panel's frame as computed: the border under it, the
# widths of its other three, its shadow and how it is positioned.
_SETTINGS_FRAME_JS = """
() => {
  const cs = getComputedStyle(document.getElementById('settings-panel'));
  return {
    under: [cs.borderBottomWidth, cs.borderBottomStyle, cs.borderBottomColor].join(' '),
    otherSides: [cs.borderTopWidth, cs.borderRightWidth, cs.borderLeftWidth],
    shadow: cs.boxShadow,
    position: cs.position,
  };
}
"""


@pytest.fixture
def page(browser: Browser, remote_url: str) -> Iterator[Page]:
    """The remote page at a desktop width, #app shown."""
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    pg = context.new_page()
    try:
        goto_retrying_network_change(pg, remote_url, wait_until="load")
        pg.wait_for_selector("#history-filter-btn", state="attached")
        pg.evaluate(_PREPARE_JS)
        yield pg
    finally:
        context.close()


# The rows of the Filter and group menu, by the setting they open.
_FILTER_ROW = '#history-filter-menu > .fg-row[data-fg="{}"]'.format

_MACHINE_ROW_JS = """
(sel) => {
  const row = document.querySelector(sel);
  const r = row.getBoundingClientRect();
  return {hidden: row.hidden, display: getComputedStyle(row).display,
          width: r.width, height: r.height};
}
"""


def _machine_row(page: Page) -> dict[str, Any]:
    """The Machine row's ``hidden`` flag, display and box."""
    row: dict[str, Any] = page.evaluate(_MACHINE_ROW_JS, _FILTER_ROW("machine"))
    return row


def test_machine_filter_stays_hidden_until_a_machine_is_registered(page: Page) -> None:
    """With the Filter and group menu open and no remote machine
    registered, the Machine row takes no room; once main.js clears
    ``hidden`` (a machine was registered) it lays out like the SEA row
    of the same menu."""
    page.click("#history-filter-btn")
    page.wait_for_selector("#history-filter-menu", state="visible")
    sea = page.locator(_FILTER_ROW("sea")).bounding_box()
    assert sea and sea["width"] > 0 and sea["height"] > 0, sea

    row = _machine_row(page)
    assert row["hidden"] is True, row
    assert row["display"] == "none", row
    assert row["width"] == 0 and row["height"] == 0, row

    page.locator(_FILTER_ROW("machine")).evaluate("row => { row.hidden = false; }")
    row = _machine_row(page)
    assert row["display"] != "none", row
    assert row["width"] > 0 and row["height"] == pytest.approx(sea["height"]), row


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_sign_in_box_wears_the_password_box_frame_without_its_shadow(
    page: Page, theme: str
) -> None:
    """The sign-in panel reuses the password view's box, so on the
    remote page it gets the same frame: its background, the hairline
    of glass and its corner.  One thing differs on purpose: the
    password view's box, alone on the page, is a raised card, and the
    sign-in box lies in a row of the chat pane, where nothing is raised.
    The restart question is a box of the settings' form: it wears the
    frame of the form's other inline box (the help of "Drive my
    Chrome"), a field's hairline on the field surface, no shadow."""
    _themed(page, theme)
    signin = page.evaluate(_FRAME_JS, "#signin-modal .auth-modal-content")
    password = page.evaluate(_FRAME_JS, "#auth-modal .auth-modal-content")
    shadows = signin.pop("shadow"), password.pop("shadow")
    assert signin == password, (signin, password)
    assert shadows[0] == "none" != shadows[1], shadows
    assert password["border"] == f"1px solid {_colour(page, 'var(--glass-border)')}", password
    assert password["radius"] != "0px", password
    question = page.evaluate(_FRAME_JS, "#server-reset-confirm-modal")
    assert question == page.evaluate(_FRAME_JS, "#cfg-chrome-bridge-help"), question
    assert question["background"] == _colour(page, "var(--surface2)"), question
    assert question["border"] == f"1px solid {_colour(page, 'var(--border-input)')}", question
    assert question["shadow"] == "none" and question["radius"] != "0px", question


# A frame of the daemon, handed to main.js the way transport.js does.
_DAEMON_SAYS_JS = "(ev) => window.dispatchEvent(new MessageEvent('message', {data: ev}))"

# A panel of the chat pane takes and gives its room in steps (main.js
# moveRow animates the row it stands in): the row `id` names is at
# rest when it is not animated.
_ROW_AT_REST_JS = "(id) => !document.getElementById(id).getAnimations().length"

# Of the controls `sels` name, those that scrolling cannot bring inside
# the window and under the pointer.
_UNREACHABLE_JS = """
(sels) => sels.filter((sel) => {
  const el = document.querySelector(sel);
  el.scrollIntoView({block: 'nearest'});
  const r = el.getBoundingClientRect();
  const hit = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);
  return r.top < 0 || r.bottom > innerHeight || !el.contains(hit);
})
"""


# Where the sign-in panel lies in the window: the panel's row, its box,
# the strip over it, the transcript, composer and switcher under it,
# each as [top, bottom], and how much of the panel's content its row
# scrolls.
_SIGNIN_PANEL_JS = """
() => {
  const span = (sel) => {
    const r = document.querySelector(sel).getBoundingClientRect();
    return [r.top, r.bottom].map(Math.round);
  };
  const panel = document.getElementById('signin-modal');
  return {
    window: innerHeight, panel: span('#signin-modal'),
    box: span('#signin-modal .auth-modal-content'),
    transcript: span('#output'), composer: span('#input-area'), strip: span('#top-strip'),
    nav: span('#phone-nav'),
    scrolls: panel.scrollHeight - panel.clientHeight,
  };
}
"""


def test_sign_in_panel_in_a_short_window_stays_inside_it_and_scrolls_to_its_buttons(
    page: Page, remote_url: str
) -> None:
    """With its paste row open the sign-in panel's box is taller than a
    phone held sideways (568x320, the text three steps up at 16px).
    The panel is the first row of the chat pane, in the flow of the page:
    it stays inside the window, under the strip and over the transcript
    and the composer, which stay there too, and scrolls its box: the provider
    button at its top and "Not now" at its bottom can both be brought
    under the pointer.  "Not now" closes it, and the transcript has its
    room back."""
    for _ in range(3):
        page.click('[data-font-step="1"]')
    page.set_viewport_size({"width": 568, "height": 320})
    page.evaluate(_DAEMON_SAYS_JS, {
        "type": "signin", "title": "Sign in",
        "providers": [{"id": "google", "label": "Login with Google"}],
    })
    with page.expect_popup():
        page.click("#signin-modal-buttons button")
    # The page to sign in on: one this server has.
    page.evaluate(_DAEMON_SAYS_JS, {
        "type": "signinUrl", "provider": "google",
        "url": remote_url.replace("index.html", "media/brand.css"),
    })
    page.wait_for_selector("#signin-modal-paste", state="visible")
    page.wait_for_function(_ROW_AT_REST_JS, arg="chat-panels")
    got = page.evaluate(_SIGNIN_PANEL_JS)
    panel, transcript, composer, strip = (
        got[key] for key in ("panel", "transcript", "composer", "strip")
    )
    assert got["box"][1] - got["box"][0] > got["window"] == 320, got
    assert got["scrolls"] > 0, got
    assert 0 == strip[0] < strip[1] <= panel[0] < panel[1] <= transcript[0], got
    assert transcript[0] < transcript[1] <= composer[0] < composer[1] == got["nav"][0], got
    assert got["nav"] == [320 - 44, 320], got
    assert page.evaluate(_UNREACHABLE_JS, [
        "#signin-modal-buttons button", "#signin-modal-paste-input",
        "#signin-modal-paste-btn", "#signin-modal-later",
    ]) == []
    page.click("#signin-modal-later")
    page.wait_for_selector("#signin-modal", state="hidden")
    page.wait_for_function(_ROW_AT_REST_JS, arg="chat-panels")
    # The transcript moved back up by the row's height.
    back = page.evaluate(_SIGNIN_PANEL_JS)["transcript"]
    assert abs(transcript[0] - (panel[1] - panel[0]) - back[0]) <= 1, (got, back)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_history_row_buttons_use_the_theme_colours(page: Page, theme: str) -> None:
    """The fold button of a chat's header and the icons of a history
    row's menu read in the theme's secondary text step at rest, an
    icon in the foreground under the pointer; a favourite turns the
    favourite colour, a set pin the foreground and a copied button the
    ok colour."""
    _themed(page, theme)
    page.evaluate(_ROW_BUILD_JS)
    got = page.evaluate(_ROW_COLOURS_JS)
    for key in ("favoriteBtn", "pinBtn", "copyBtn", "collapseBtn"):
        assert got[key] == got["dim"], (key, got)
    assert got["favorited"] == got["favorite"], got
    assert got["pinned"] == got["fg"], got
    assert got["copied"] == got["ok"], got
    assert len({got["fg"], got["dim"], got["faint"], got["favorite"], got["ok"]}) == 5, got
    page.hover("#probe-row .sidebar-item-copy:not(.copied)")
    hovered = page.evaluate(_ROW_COLOURS_JS)
    assert hovered["copyBtn"] == got["fg"], hovered
    assert hovered["favoriteBtn"] == got["dim"], hovered


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_settings_panel_has_the_widget_hairline_and_no_elevation(page: Page, theme: str) -> None:
    """The settings panel is a row of the chat pane: on the remote page
    the hairline under it is the theme's widget border, its other sides
    have no border, and nothing lifts it off the page (no shadow, not
    laid over the page)."""
    _themed(page, theme)
    got = page.evaluate(_SETTINGS_FRAME_JS)
    assert got["under"] == f"1px solid {_colour(page, 'var(--border-widget)')}", got
    assert got["otherSides"] == ["0px", "0px", "0px"], got
    assert got["shadow"] == "none", got
    assert got["position"] not in ("fixed", "absolute"), got


# A colour of the palette, resolved where the sidebar rows live.
_PALETTE_JS = """
(value) => {
  const el = document.createElement('span');
  el.style.color = value;
  document.getElementById('history-list').appendChild(el);
  const colour = getComputedStyle(el).color;
  el.remove();
  return colour;
}
"""

# A button's text, border and background colours as computed.
_BUTTON_JS = """
(sel) => {
  const cs = getComputedStyle(document.querySelector(sel));
  return {color: cs.color, border: cs.borderTopColor, background: cs.backgroundColor};
}
"""

# The Schedule row editor's Save button as main.js builds it
# (the delete confirmation's class for its shape plus its own) next to
# a delete confirmation's Yes button.
_INLINE_FORM_JS = """
() => {
  const wrap = document.createElement('div');
  wrap.innerHTML =
    '<div class="sidebar-inline-form"><div class="sidebar-inline-form-buttons">' +
    '<button id="probe-save" class="sidebar-confirm-yes sidebar-inline-form-save">' +
    'Save</button><button class="sidebar-confirm-no">Cancel</button></div></div>' +
    '<button id="probe-delete" class="sidebar-confirm-yes">Yes, delete</button>';
  document.getElementById('history-list').appendChild(wrap);
}
"""


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_inline_form_save_is_the_primary_button_not_the_delete_red(
    page: Page, theme: str
) -> None:
    """The inline form's Save button shares the delete confirmation's
    class for its shape, but it is not destructive: it is the form's
    primary button (the primary fill and text, the primary hover fill
    under the pointer), while "Yes, delete" keeps the error red on the
    raised surface and takes a faint red wash under the pointer."""
    _themed(page, theme)  # hover colours settle at once
    page.evaluate(_INLINE_FORM_JS)
    error = _colour(page, "var(--error)")
    primary = {
        "color": _colour(page, "var(--primary-fg)"),
        "border": "rgba(0, 0, 0, 0)",
        "background": _colour(page, "var(--primary-bg)"),
    }
    assert primary["color"] != error
    assert page.evaluate(_BUTTON_JS, "#probe-save") == primary
    destructive = {
        "color": error,
        "border": _colour(page, "color-mix(in srgb, var(--error) 45%, transparent)"),
        "background": _colour(page, "var(--surface2)"),
    }
    assert page.evaluate(_BUTTON_JS, "#probe-delete") == destructive
    page.hover("#probe-save")
    save = page.evaluate(_BUTTON_JS, "#probe-save")
    assert save == dict(primary, background=_colour(page, "var(--primary-hover-bg)")), save
    page.hover("#probe-delete")
    delete = page.evaluate(_BUTTON_JS, "#probe-delete")
    wash = _colour(page, "color-mix(in srgb, var(--error) 12%, transparent)")
    assert delete == dict(destructive, background=wash), delete
    # Cancel is the secondary button: its hover takes the neutral fill
    # and the stronger frame; a spent (disabled) delete does not react
    # to the pointer.
    page.hover(".sidebar-confirm-no")
    cancel = page.evaluate(_BUTTON_JS, ".sidebar-confirm-no")
    assert cancel == {
        "color": _colour(page, "var(--fg)"),
        "border": _colour(page, "var(--border-hover)"),
        "background": _colour(page, "var(--hover)"),
    }, cancel
    page.evaluate("() => { document.getElementById('probe-delete').disabled = true; }")
    spent = page.evaluate(_BUTTON_JS, "#probe-delete")
    page.hover("#probe-delete", force=True)
    assert page.evaluate(_BUTTON_JS, "#probe-delete") == spent


# Elements whose classes meet in main.js, as computed: a promptlet row
# (`sidebar-item tricks-item`, its editor `editing`) with its copy
# button, the text box of a question asked in place, built as main.js
# builds it (`inline-question-input explorer-input`), a tab of the
# strip, the Stop button and the folder picker's buttons.
_MET_CLASSES_JS = """
() => {
  const wrap = document.createElement('div');
  wrap.innerHTML =
    '<div id="probe-trick" class="sidebar-item tricks-item">' +
    '<span class="sidebar-item-text">a promptlet</span>' +
    '<button id="probe-copy" class="sidebar-item-copy"></button></div>' +
    '<div id="probe-trick-edit" class="sidebar-item tricks-item editing"></div>' +
    '<div class="inline-question">' +
    '<div class="inline-question-text">a question</div>' +
    '<input id="probe-prompt" class="inline-question-input explorer-input">' +
    '<div class="inline-question-actions"></div></div>' +
    '<div class="folder-picker-actions">' +
    '<button id="probe-cancel" class="folder-picker-cancel">Cancel</button>' +
    '<button id="probe-select" class="folder-picker-select">Select Folder</button>' +
    '</div>' +
    '<span id="probe-primary" style="background: var(--primary-bg)"></span>' +
    '<span id="probe-raised" style="background: var(--surface2)"></span>';
  document.getElementById('history-list').appendChild(wrap);
  const tab = document.createElement('button');
  tab.className = 'chat-tab';
  tab.id = 'probe-tab';
  document.getElementById('tab-list').appendChild(tab);
  const cs = (sel) => getComputedStyle(document.querySelector(sel));
  const pick = (sel, props) => Object.fromEntries(props.map(p => [p, cs(sel)[p]]));
  const out = {
    trick: pick('#probe-trick', ['padding', 'cursor', 'borderRadius', 'whiteSpace', 'gap']),
    trickEditing: cs('#probe-trick-edit').cursor,
    prompt: cs('#probe-prompt').height,
    tab: cs('#probe-tab').padding,
    stop: cs('#stop-btn').borderTopStyle,
    select: pick('#probe-select', ['borderTopColor', 'backgroundColor', 'padding']),
    cancel: pick('#probe-cancel', ['borderTopColor', 'backgroundColor', 'padding']),
    primary: cs('#probe-primary').backgroundColor,
    raised: cs('#probe-raised').backgroundColor,
    copyCursor: cs('#probe-copy').cursor,
  };
  tab.remove();
  wrap.remove();
  return out;
}
"""


def test_met_classes_render_as_the_winning_rules_say(page: Page) -> None:
    """Where two classes meet on one element, the later equally specific
    rule wins: a promptlet row is laid out as a sidebar item, the text
    box of a question as an explorer input, the strip's tabs as the chat
    page's, the Stop button has no border, the folder picker's Select
    button takes the primary fill and its Cancel the raised secondary
    one, and a promptlet row's copy button keeps the pointer."""
    got = page.evaluate(_MET_CLASSES_JS)
    frame = page.evaluate(_PALETTE_JS, "var(--border-input)")
    assert got["trick"] == {
        "padding": "6px 10px 3.5px", "cursor": "pointer", "borderRadius": "8px",
        "whiteSpace": "nowrap", "gap": "6px",
    }, got
    assert got["trickEditing"] == "default", got
    assert got["prompt"] == "20px", got
    assert got["tab"] == "2px 8px", got
    assert got["stop"] == "none", got
    assert got["select"] == {
        "borderTopColor": "rgba(0, 0, 0, 0)", "backgroundColor": got["primary"],
        "padding": "6px 12px",
    }, got
    assert got["cancel"] == {
        "borderTopColor": frame, "backgroundColor": got["raised"], "padding": "6px 12px",
    }, got
    assert got["primary"] != got["raised"], got
    assert got["copyCursor"] == "pointer", got


# The daemon's word that the task of the chat on screen runs.
_TASK_RUNS_JS = """
() => window.dispatchEvent(new MessageEvent('message', {data: {
  type: 'status', tabId: window._testApi.getActiveTabId(), running: true, startTs: Date.now(),
}}))
"""

# The scrolling section of the settings panel.
_SETTINGS_SCROLLER = "#settings-panel > .sidebar-section"

# Where the settings are scrolled to and how far they still scroll;
# what they show (the scroller's box), the restart question, the row of
# its button over it and what follows it in the settings' form, each as
# [left, top, right, bottom]; and whether a press at the middle of the
# question and of its button lands on them.
_RESTART_QUESTION_JS = """
(scroller) => {
  const rect = (el) => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom].map(Math.round);
  };
  const takesPress = (el) => {
    const r = el.getBoundingClientRect();
    return el.contains(document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2));
  };
  const section = document.querySelector(scroller);
  const question = document.getElementById('server-reset-confirm-modal');
  return {
    scrollTop: section.scrollTop,
    room: section.scrollHeight - section.clientHeight - section.scrollTop,
    view: rect(section),
    question: rect(question), row: rect(question.previousElementSibling),
    next: rect(question.nextElementSibling),
    questionTakesPress: takesPress(question),
    resetTakesPress: takesPress(document.getElementById('cfg-server-reset-btn')),
  };
}
"""

# The "Voice and Speech" section of the settings unfolded, as a press on
# its header leaves it: the settings are then long enough to scroll by
# more than a hundred pixels in a short window.
_UNFOLD_VOICE_AND_SPEECH_JS = """
() => { document.getElementById('voice-speech-body').hidden = false; }
"""


def test_restart_question_scrolls_with_the_settings_and_covers_nothing(page: Page) -> None:
    """In a short window the settings overflow their panel and scroll.
    The question "Reset Server" asks while a task runs opens in their
    flow, right under the row of its button, and all of it is scrolled
    into view: what follows it moves down by its height, and its button
    still takes a press.  A wheel over the question scrolls the
    settings, and the question goes with them.  Cancel folds it, and
    what followed it is back under the row."""
    page.set_viewport_size({"width": 1280, "height": 480})
    page.evaluate(_UNFOLD_VOICE_AND_SPEECH_JS)
    page.click("#settings-row")
    page.wait_for_selector("#settings-panel.open")
    # The settings take their room in steps, and until they have it the
    # transcript still covers their foot: a press there is the
    # transcript's.
    page.wait_for_function(_ROW_AT_REST_JS, arg="settings-panel")
    page.evaluate(_TASK_RUNS_JS)
    folded = page.evaluate(_RESTART_QUESTION_JS, _SETTINGS_SCROLLER)
    gap = folded["next"][1] - folded["row"][3]
    page.click("#cfg-server-reset-btn")
    page.wait_for_selector("#server-reset-confirm-modal", state="visible")
    asked = page.evaluate(_RESTART_QUESTION_JS, _SETTINGS_SCROLLER)
    row, question = asked["row"], asked["question"]
    assert row[3] <= question[1] <= row[3] + 16, asked
    assert row[0] == question[0] and row[2] == question[2], asked
    # Not only the button that takes the focus: the text and both buttons show.
    assert asked["view"][1] <= question[1] and question[3] <= asked["view"][3], asked
    assert asked["next"][1] - row[3] >= gap + question[3] - question[1], (folded, asked)
    assert asked["resetTakesPress"] and asked["questionTakesPress"], asked
    assert asked["room"] >= 100, asked
    page.mouse.move((question[0] + question[2]) / 2, (question[1] + question[3]) / 2)
    page.mouse.wheel(0, 100)
    page.wait_for_function(
        "([scroller, top]) => document.querySelector(scroller).scrollTop >= top + 100",
        arg=[_SETTINGS_SCROLLER, asked["scrollTop"]],
    )
    scrolled = page.evaluate(_RESTART_QUESTION_JS, _SETTINGS_SCROLLER)
    assert scrolled["question"][1] == pytest.approx(question[1] - 100, abs=1), (asked, scrolled)
    assert scrolled["row"][1] == pytest.approx(row[1] - 100, abs=1), (asked, scrolled)
    page.click("#server-reset-confirm-cancel")
    page.wait_for_selector("#server-reset-confirm-modal", state="hidden")
    back = page.evaluate(_RESTART_QUESTION_JS, _SETTINGS_SCROLLER)
    assert back["next"][1] - back["row"][3] == gap, (folded, back)


# The settings panel open with the subpanel of the remote password
# unfolded, the password's eye toggle (setupSecretInput, a positioned
# button in the scrolling section) scrolled up level with the two
# buttons of the panel's corner: the one that makes the settings fill
# the window (media/panelExpand.js) and, beside it, Close.  For each of
# the two: whether the toggle is level with it and reaches under it
# there, the point of a press meant for the button (the middle of what
# the two share, else the middle of the button) and whether the button
# is what the browser hits there.
_CORNER_AND_PASSWORD_TOGGLE_JS = """
(scroller) => {
  document.getElementById('settings-panel').classList.add('open');
  document.getElementById('internet-access-toggle').click();
  const close = document.getElementById('settings-panel-close');
  const eye = document.getElementById('cfg-remote-password-toggle');
  const section = document.querySelector(scroller);
  const c = close.getBoundingClientRect();
  const before = eye.getBoundingClientRect();
  section.scrollTop += (before.top + before.bottom - c.top - c.bottom) / 2;
  const e = eye.getBoundingClientRect();
  const press = button => {
    const b = button.getBoundingClientRect();
    const left = Math.max(b.left, e.left), right = Math.min(b.right, e.right);
    const top = Math.max(b.top, e.top), bottom = Math.min(b.bottom, e.bottom);
    const overlap = right - left > 2 && bottom - top > 2;
    const x = overlap ? (left + right) / 2 : (b.left + b.right) / 2;
    const y = overlap ? (top + bottom) / 2 : (b.top + b.bottom) / 2;
    return {
      x, y, overlap, level: Math.abs(e.top + e.bottom - b.top - b.bottom) <= 2,
      hit: button.contains(document.elementFromPoint(x, y)),
    };
  };
  return {
    close: press(close),
    expand: press(document.querySelector('#settings-panel > .kiss-expand-btn')),
  };
}
"""

# Whether the left panel is out of the way as the window's width has
# it: docked beside the chat pane in a wide window; in a narrow one,
# where it is a drawer, slid out of the page.  main.js follows the
# width a moment after the window changed (the listener of its media
# query), and the drawer then slides across the place of Close: the
# class of the wide layout alone says nothing of a window that has
# just narrowed.
_LEFT_PANEL_AWAY_JS = """
() => matchMedia('(min-width: 900px)').matches
  ? document.body.classList.contains('remote-desktop')
  : !document.body.classList.contains('remote-desktop')
    && document.getElementById('sidebar').getBoundingClientRect().right <= 0
"""

_SETTINGS_STATE_JS = """
() => ({
  open: document.getElementById('settings-panel').classList.contains('open'),
  fills: document.getElementById('settings-panel').classList.contains('kiss-expanded'),
  type: document.getElementById('cfg-remote-password').type,
})
"""


@pytest.mark.parametrize(("size", "under_corner"), [((1280, 600), False), ((375, 667), True)])
def test_settings_close_button_stays_reachable_over_the_scrolled_settings(
    page: Page, size: tuple[int, int], under_corner: bool
) -> None:
    """The settings scroll under the two buttons of their panel's
    corner: the button that makes them fill the window and, beside it,
    Close.  On a phone the remote-password eye toggle, a positioned
    button, comes under the button of the corner: without a stacking
    level on that button the toggle would paint over it, and the press
    meant for it would unmask the password instead.  The toggle passes
    beside Close, and in a wide pane the settings' column stops short
    of both.  Either way each button takes its press: the one makes
    the settings fill the window and brings them back, Close closes
    them, with the password still masked.  The panel changes its form
    in the browser's next frame, as a blend of the window's two
    pictures (panelExpand.js), and a press made during the blend goes
    to the root element: each step waits for the form it asked for,
    and the last press for the blend's end."""
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.wait_for_function(_LEFT_PANEL_AWAY_JS)
    page.evaluate(_UNFOLD_VOICE_AND_SPEECH_JS)
    got = page.evaluate(_CORNER_AND_PASSWORD_TOGGLE_JS, _SETTINGS_SCROLLER)
    close, expand = got["close"], got["expand"]
    assert close["level"] and expand["level"], got
    assert expand["overlap"] is under_corner and not close["overlap"], got
    assert close["hit"] and expand["hit"], got
    page.wait_for_function(_ROW_AT_REST_JS, arg="settings-panel")
    page.mouse.click(expand["x"], expand["y"])
    page.wait_for_selector("#settings-panel.kiss-expanded", state="attached")
    assert page.evaluate(_SETTINGS_STATE_JS) == {"open": True, "fills": True, "type": "password"}
    page.click("#settings-panel > .kiss-expand-btn")
    page.wait_for_selector("#settings-panel:not(.kiss-expanded)", state="attached")
    assert page.evaluate(_SETTINGS_STATE_JS) == {"open": True, "fills": False, "type": "password"}
    page.wait_for_function("() => !document.documentElement.matches(':active-view-transition')")
    page.mouse.click(close["x"], close["y"])
    assert page.evaluate(_SETTINGS_STATE_JS) == {"open": False, "fills": False, "type": "password"}


# The composer box's border colour, ring and background as computed.
_COMPOSER_JS = """
() => {
  const cs = getComputedStyle(document.getElementById('input-container'));
  return {border: cs.borderTopColor, ring: cs.boxShadow, background: cs.backgroundColor};
}
"""

# Add or remove a class of the element `sel` names.
_SET_CLASS_JS = "([sel, name, on]) => document.querySelector(sel).classList.toggle(name, on)"


def _themed(page: Page, theme: str) -> None:
    """Switch the page to `theme`, state colours settling at once.

    Motion is turned off first: the stylesheet's durations are 0 under
    ``prefers-reduced-motion`` only.  A frame drawn after the switch and
    before that started the switch's own colour transitions at their
    full length, and a colour read right then was still the light
    theme's.
    """
    page.emulate_media(reduced_motion="reduce")
    if theme == "dark":
        page.evaluate("() => document.body.classList.remove('light-theme')")


def _colour(page: Page, value: str) -> str:
    """The colour `value` computes to in the page's palette."""
    colour: str = page.evaluate(_PALETTE_JS, value)
    return colour


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_composer_shows_a_pending_question_and_a_dragged_file(page: Page, theme: str) -> None:
    """While an ask_user question waits for its answer the composer is
    outlined in red, focused or not (the answer is typed into it); a
    file dragged over it gives it the accent frame and wash, focused
    or not."""
    _themed(page, theme)
    rest = page.evaluate(_COMPOSER_JS)
    page.evaluate(_SET_CLASS_JS, ["body", "ask-answering", True])
    asking = page.evaluate(_COMPOSER_JS)
    assert asking["border"] == _colour(page, "color-mix(in srgb, var(--red) 60%, transparent)")
    ring = _colour(page, "color-mix(in srgb, var(--red) 30%, transparent)")
    assert asking["ring"] == f"{ring} 0px 0px 0px 1px" != rest["ring"], (rest, asking)
    page.focus("#task-input")
    assert page.evaluate(_COMPOSER_JS) == asking
    page.evaluate(_SET_CLASS_JS, ["body", "ask-answering", False])
    page.evaluate(_SET_CLASS_JS, ["#input-container", "drag-over", True])
    dragging = page.evaluate(_COMPOSER_JS)
    assert dragging["border"] == _colour(page, "var(--accent)"), dragging
    assert dragging["background"] != rest["background"], (rest, dragging)
    page.evaluate("() => document.activeElement.blur()")
    blurred = page.evaluate(_COMPOSER_JS)
    assert blurred["border"] == dragging["border"], blurred
    assert blurred["background"] == dragging["background"], blurred


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_voice_button_shows_recording_and_transcribing(page: Page, theme: str) -> None:
    """A listening voice button is filled and reads in the strong
    foreground; while a round records it turns the theme's red and
    while it transcribes the warning colour, the fill unchanged."""
    _themed(page, theme)
    page.evaluate(_SET_CLASS_JS, ["#voice-btn", "active", True])
    listening = page.evaluate(_BUTTON_JS, "#voice-btn")
    assert listening["color"] == _colour(page, "var(--fg-strong)"), listening
    rounds = (("voice-triggered", "var(--red)"), ("voice-transcribing", "var(--warning)"))
    for state, colour in rounds:
        page.evaluate(_SET_CLASS_JS, ["#voice-btn", state, True])
        got = page.evaluate(_BUTTON_JS, "#voice-btn")
        assert got["color"] == _colour(page, colour) != listening["color"], (state, got)
        assert got["background"] == listening["background"], (state, got)
        # A round outlives the listening it started in (trigger turned off).
        page.evaluate(_SET_CLASS_JS, ["#voice-btn", "active", False])
        assert page.evaluate(_BUTTON_JS, "#voice-btn")["color"] == got["color"], state
        page.evaluate(_SET_CLASS_JS, ["#voice-btn", "active", True])
        page.evaluate(_SET_CLASS_JS, ["#voice-btn", state, False])


# The dot the Filter and group button wears while a filter is on.
_DOT_JS = """
(sel) => {
  const cs = getComputedStyle(document.querySelector(sel), '::after');
  return {content: cs.content, background: cs.backgroundColor, width: cs.width};
}
"""


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_filter_button_fills_on_hover_and_while_open_and_wears_a_dot(
    page: Page, theme: str
) -> None:
    """The Filter and group button is a ghost icon button: no fill at
    rest, the icon-button wash under the pointer and, pointer or not,
    while its menu is open.  Once an option of the menu narrows the list
    it wears a dot in the accent colour, which stays when the menu is
    closed and the button is back at rest."""
    _themed(page, theme)
    button = "#history-filter-btn"
    rest = page.evaluate(_BUTTON_JS, button)
    assert rest["background"] == "rgba(0, 0, 0, 0)", rest
    assert rest["color"] == _colour(page, "var(--dim)"), rest
    assert page.evaluate(_DOT_JS, button)["content"] == "none"
    page.hover(button)
    hovered = page.evaluate(_BUTTON_JS, button)
    assert hovered["background"] == _colour(page, "var(--hover-strong)"), hovered
    assert hovered["color"] == _colour(page, "var(--fg)"), hovered

    page.click(button)
    page.wait_for_selector("#history-filter-menu", state="visible")
    page.mouse.move(0, 0)
    assert page.evaluate(_BUTTON_JS, button) == hovered

    page.click(_FILTER_ROW("status"))
    page.click("#fg-status > .fg-option >> nth=0")
    dot = page.evaluate(_DOT_JS, button)
    assert dot == {"content": '""', "background": _colour(page, "var(--accent)"), "width": "6px"}
    page.click(button)
    page.wait_for_selector("#history-filter-menu", state="hidden")
    page.mouse.move(0, 0)
    assert page.evaluate(_BUTTON_JS, button) == rest
    assert page.evaluate(_DOT_JS, button) == dot


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_stop_button_takes_a_red_wash_under_the_pointer(page: Page, theme: str) -> None:
    """The Stop button (shown while a task runs) is Send's circle in
    neutral glass around a red square, and under the pointer its fill
    turns to a wash of that red."""
    _themed(page, theme)
    page.evaluate("() => { document.getElementById('stop-btn').style.display = 'flex'; }")
    rest = page.evaluate(_BUTTON_JS, "#stop-btn")
    assert rest["background"] == _colour(page, "var(--hover-strong)"), rest
    assert rest["color"] == _colour(page, "var(--red)"), rest
    page.hover("#stop-btn")
    page.wait_for_timeout(300)  # the fill's transition
    hover = page.evaluate(_BUTTON_JS, "#stop-btn")
    wash = _colour(page, "color-mix(in srgb, var(--red) 18%, transparent)")
    assert hover["background"] == wash != rest["background"], (rest, hover)
    assert hover["color"] == rest["color"], (rest, hover)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_focused_settings_field_takes_the_accent_border(page: Page, theme: str) -> None:
    """A settings field is framed by the field border (the theme's input
    border with the share of the ink that shows it at 3:1); focused, the
    frame turns the accent like its outline."""
    _themed(page, theme)
    page.evaluate(_SET_CLASS_JS, ["#settings-panel", "open", True])
    # The sections of the select and of the textarea start folded.
    page.click("#voice-speech-toggle")
    page.click("#custom-models-toggle")
    for field in ("#cfg-max-budget", "#cfg-voice-auto-submit", "#cfg-custom-headers"):
        frame = _colour(page, "var(--border-field)")
        assert page.evaluate(_BUTTON_JS, field)["border"] == frame, field
        assert frame != _colour(page, "var(--border-input)"), field
        page.focus(field)
        assert page.evaluate(_BUTTON_JS, field)["border"] == _colour(page, "var(--accent)"), field


# The promptlets panel, open, holding a row and an open in-place editor
# as main.js builds them.
_PROMPTLET_ROWS_JS = """
() => {
  document.getElementById('tricks-panel').classList.add('open');
  document.getElementById('tricks-list').innerHTML =
    '<div id="probe-row" class="sidebar-item tricks-item">' +
    '<span class="sidebar-item-text">a promptlet</span></div>' +
    '<div id="probe-editor" class="sidebar-item tricks-item editing">' +
    '<textarea class="tricks-edit-input"></textarea></div>';
}
"""


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_open_promptlet_editor_does_not_wash_under_the_pointer(page: Page, theme: str) -> None:
    """A promptlet row is washed under the pointer (a click injects it);
    the row holding its open editor is not."""
    _themed(page, theme)
    page.evaluate(_PROMPTLET_ROWS_JS)
    rest = page.evaluate(_BUTTON_JS, "#probe-editor")["background"]
    page.hover("#probe-row")
    assert page.evaluate(_BUTTON_JS, "#probe-row")["background"] == _colour(page, "var(--hover)")
    page.hover("#probe-editor")
    assert page.evaluate(_BUTTON_JS, "#probe-editor")["background"] == rest
