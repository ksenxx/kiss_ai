# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests of the Projects page in a real browser (``media/projects.js``).

* A new project that is saved, or cancelled, closes the Projects tab and
  takes the content window off the screen; the top strip then offers the
  saved project after ``Default``, the choice of a chat in no project.
* The pin of a project's panel looks like the pin of a project's page in
  Claude Code Desktop: a 28px ghost icon button with a 10px corner, no
  border and no fill until the pointer is over it, holding a 20px pushpin
  in the text's colour, an outline while the project is not pinned and
  solid while it is, named "Pin project" / "Unpin project".  On a phone
  the button answers a finger 4px outside its drawing (a 36px target).
* The form of a new project takes no edit while its create is on its way,
  and a second Save creates nothing.  When the connection drops before the
  daemon's answer, the form says so and takes edits again; the create is
  not sent a second time.
* Save stores what the user set: a setting left alone that another
  connection changed meanwhile keeps following the product's settings,
  and a project given the folder of the Settings sheet stores none.
* A settings form (the Settings sheet, a project's panel) sets the max
  budget, the default model and the default working directory in one row,
  the last two one widget at one width, and its check boxes two to a
  row; the list a button opens lies under it, inside that row, on a
  desktop and on a phone.
* A project's panel has the groups "Sounds" and "Notifications", folded
  like its groups of keys.  They show what this browser plays and tells
  of until the project has its own choice: the sound of a chat that
  finished, the volume, a box, saved with the project, are the project's
  when the page is loaded again, and what the project left alone still
  follows the Settings sheet.  On a desktop, a tablet and a phone their
  rows lie inside the panel, the controls of a row side by side.
* What the page shows and hides fades: the New project panel and the
  button it replaces, a group that unfolds, the error line, the question
  before a delete, the panel of a deleted project.  The page's state and
  its layout change at once: what leaves gives up its room with the
  press and fades where it stood, and the blocks that the change moved
  glide to their places, a phone's page that scrolls to the New project
  panel with them.  A page that has projects never draws the line of an
  empty page; nothing fades or glides where motion is unwanted.
* A project deleted over another connection is out of the page at once:
  the model list that was open in its panel is closed and back in the
  composer, and what fades where the panel stood names no project.
* A save the daemon refuses shows its error line above whatever the user
  types in meanwhile: the list of addresses that is open under a
  description glides down with it, and a tap in the description puts
  the caret there.
* With a registered machine in the top strip, New project makes the
  project on that machine: its panel names the machine and shows that
  machine's settings as the defaults, and that machine's daemon stores
  it.  The Chats list names the machine under the project's name, and
  a chat of that machine is dragged into the project and out of it.
  Once the project has a folder of its own, the strip of a chat in it
  is locked on that folder.

Real ``RemoteAccessServer`` + headless Chromium; the projects are stored
by the daemon, those of the registered machine by a second daemon
(:mod:`kiss.tests.remote_daemon`).  ``test/projectsPage.test.js`` and
``test/projectsPageMachine.test.js`` cover the page's logic.
"""

from __future__ import annotations

import contextlib
import functools
import json
import sys
import time

import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import expect

from kiss.agents.sorcar import local_endpoint
from kiss.agents.sorcar import machines as mach
from kiss.agents.sorcar.persistence import _delete_project
from kiss.core.config import DEFAULT_CONFIG
from kiss.server.commands import _PROJECTS_PUBLISH_LOCK, _CommandsMixin
from kiss.tests.conftest import (
    goto_retrying_network_change,
    mark_version_seen,
    pick_in_strip,
    reload_retrying_network_change,
)
from kiss.tests.remote_daemon import forget_machines, start_remote_daemon
from kiss.tests.server.test_explorer_scm_commands import (
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
    inside_dir,  # noqa: F401  (fixture used by param name)
    sign_in_as_owner,
)
from kiss.tests.webapp.test_chat_presence import BEFORE_START_JS
from kiss.tests.webapp.test_history_chat_move import _drag
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

_NEW = ".projects-new-slot .project-panel"
_NO_CONTENT_TAB_JS = "() => !window._testApi.openTabs().some(t => t.isContentTab)"
_PANE_OPEN_JS = "() => document.body.classList.contains('content-pane-open')"
# Whether nothing of the Projects page is on its way: no fade and no glide runs in it.
_PAGE_RESTS_JS = (
    "() => !document.querySelector('.projects-tab-view').getAnimations({subtree: true}).length"
)
_HEADER_PROJECTS_JS = """() => ({
  hidden: document.getElementById('chat-project-wrap').hidden,
  options: Array.from(document.getElementById('chat-project').options, o => o.textContent),
  label: document.querySelector('#chat-project-wrap .strip-select-label').textContent,
})"""
_PANEL_ID_JS = """(name) => Array.from(
  document.querySelectorAll('.projects-list .project-panel')
).find(p => p.querySelector('.project-name').value === name).dataset.projectId"""
# Whether the page lists a project named *name*.
_LISTED_JS = """(name) => Array.from(
  document.querySelectorAll('.projects-list .project-name')
).some(input => input.value === name)"""
# What a panel's form holds: its fields (the keys, which are secrets, left
# out), the model and the folder of its two list buttons, its pin and how
# many of its key groups are unfolded.
_FORM_JS = """(panel) => ({
  fields: Array.from(
    panel.querySelectorAll('input:not([data-key]), textarea'),
    field => (field.type === 'checkbox' ? field.checked : field.value),
  ),
  picks: Array.from(
    panel.querySelectorAll('.pick-field-btn'),
    button => [button.dataset.kind, button.dataset.value, button.textContent],
  ),
  pinned: panel.querySelector('.project-pin-btn').getAttribute('aria-pressed'),
  unfolded: panel.querySelectorAll('.config-subpanel-body:not([hidden])').length,
})"""
# The class of every control of a panel the browser lets the user work.
_ENABLED_JS = """(panel) => Array.from(
  panel.querySelectorAll('input, textarea, select, button')
).filter(control => !control.disabled).map(control => control.className)"""
# What the page says in a panel whose save was out when the connection dropped.
_UNCONFIRMED = (
    "The server connection dropped before this save was confirmed. "
    "Once it is back, save again if the project is not listed as you saved it."
)
# The colour a token paints, read off an element that wears it.
_TOKEN_JS = """(token) => {
  const probe = document.body.appendChild(document.createElement('i'));
  probe.style.color = 'var(' + token + ')';
  const colour = getComputedStyle(probe).color;
  probe.remove();
  return colour;
}"""
_PIN_LOOK_JS = """(pin) => {
  const style = getComputedStyle(pin);
  const box = pin.getBoundingClientRect();
  const icon = pin.querySelector('svg').getBoundingClientRect();
  const name = pin.parentElement.querySelector('.project-name').getBoundingClientRect();
  return {
    size: [box.width, box.height],
    icon: [icon.width, icon.height],
    radius: style.borderRadius,
    border: style.borderTopWidth,
    fill: style.backgroundColor,
    held: style.backgroundImage !== 'none',
    ink: style.color,
    shown: Array.from(pin.querySelectorAll('path'))
      .filter(p => getComputedStyle(p).display !== 'none')
      .map(p => p.getAttribute('class')),
    names: [pin.getAttribute('aria-label'), pin.title],
    clearOfName: box.left >= name.right,
  };
}"""
# Where a settings form puts its defaults and its check boxes: the box of the
# row of defaults, the boxes of that row's three controls, and how many cells
# each line of the grid of check boxes holds.
_FORM_LAYOUT_JS = """(form) => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, right: r.right, bottom: r.bottom, width: r.width, height: r.height};
  };
  const row = form.querySelector('.config-defaults-row');
  const lines = [];
  for (const cell of form.querySelector('.config-toggles').children) {
    const r = cell.getBoundingClientRect();
    const last = lines[lines.length - 1];
    if (last && r.top < last.bottom) {
      last.cells += 1;
      last.bottom = Math.max(last.bottom, r.bottom);
    } else lines.push({cells: 1, bottom: r.bottom});
  }
  return {
    row: box(row),
    controls: Array.from(
      row.querySelectorAll(':scope > .config-label'),
      cell => box(cell.querySelector('input, button')),
    ),
    toggles: lines.map(line => line.cells),
  };
}"""
# Where the open list lies: its box, the box of the button it is open for,
# the box of the row of defaults that button is in and the size of the screen.
_LIST_PLACE_JS = """(button) => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, right: r.right, top: r.top, bottom: r.bottom, width: r.width};
  };
  return {
    list: box(document.getElementById('model-dropdown')),
    button: box(button),
    row: box(button.closest('.config-defaults-row')),
    screen: {right: window.innerWidth, bottom: window.innerHeight},
  };
}"""
# Where the open folder dialog lies for the list button it is open for:
# its role, whether it follows the row of defaults that button is in,
# in the same project panel, how far under that row its box starts, and
# what would make it a dialog over the page.
_PICKER_PLACE_JS = """(button) => {
  const picker = document.getElementById('folder-picker');
  const row = button.closest('.config-defaults-row');
  return {
    role: picker.getAttribute('role'),
    followsRow: picker.previousElementSibling === row,
    samePanel: picker.closest('.project-panel') === button.closest('.project-panel'),
    under: picker.getBoundingClientRect().top - row.getBoundingClientRect().bottom,
    position: getComputedStyle(picker).position,
    modal: document.querySelectorAll('[aria-modal]').length,
  };
}"""
# Whether a touch 3px outside the pin's top left corner lands on the pin.
_NEAR_MISS_JS = """(pin) => {
  const box = pin.getBoundingClientRect();
  return document.elementFromPoint(box.left - 3, box.top - 3) === pin;
}"""


def _note_projects_answer(answers, payload):
    """Keep in *answers* the frames of the daemon's *payload* that answer a page's ``getProjects``.

    That answer alone names the chats' projects; the ``projects`` event of a change does not.
    Frames that queued for the page come as one, a bundle, and the answer may be one of them.
    """
    for text in local_endpoint.bundle_frames(payload):
        try:
            frame = json.loads(text)
        except ValueError:
            continue
        if isinstance(frame, dict) and frame.get("type") == "projects" and "chatProjects" in frame:
            answers.append(frame)


def _watch_socket(answers, socket):
    """Note in *answers* the daemon's answers to ``getProjects`` over *socket*, a page's."""
    socket.on("framereceived", functools.partial(_note_projects_answer, answers))


def _open_page(browser, harness, owner: bool = False, /, **context_options):  # noqa: F811
    """A page of the daemon that has the answers to what it asks on its own; ``(context, page)``.

    A page that connects sends ``ready`` and then ``getProjects``, and is on
    screen before the daemon, which handles the commands of a connection one
    after another, has got to them.  A test that went on from there would be
    ahead of the page's own traffic: ``getProjects`` takes the lock a project
    is stored under, so with a test holding that lock to keep a create on its
    way it would wait for the lock, and the page's ``saveProject`` behind it
    would not reach the daemon.  An *owner*'s page may leave the daemon's
    folder.
    """
    context = browser.new_context(ignore_https_errors=True, **context_options)
    try:
        mark_version_seen(context)
        if owner:
            sign_in_as_owner(context, harness)
        page = context.new_page()
        answers: list[dict] = []
        page.on("websocket", functools.partial(_watch_socket, answers))
        goto_retrying_network_change(page, harness.base_url + "/")
        page.wait_for_selector("#input-drawer-btn", state="visible", timeout=30000)
        page.wait_for_function("() => !!(window._testApi && window._testApi.getActiveTabId())")
        deadline = time.monotonic() + 30
        while not answers:
            assert time.monotonic() < deadline, "the daemon did not answer the page's getProjects"
            page.wait_for_timeout(25)
    except BaseException:
        context.close()
        raise
    return context, page


def _wait_for_connect_focus(page):
    """Block until the composer has the keyboard this connection gives it, retries included.

    The daemon answers ``ready`` with ``focusInput``: the page puts the
    keyboard in the composer at once and again 100 and 300 ms later, unless a
    content view has it.  A locked form has not (the browser takes the focus
    off a button that is disabled), so a key typed at it right after any of
    the three would land in the composer.  A 350 ms timer the page sets once
    the composer has the focus ends after the two retries.
    """
    page.wait_for_function("() => document.activeElement === document.getElementById('task-input')")
    page.evaluate("() => new Promise(resolve => setTimeout(resolve, 350))")


# The window's pictures of before and after the page came or left have blended (main.js
# blendPane): until then the window answers no press, and animations that a test slows
# while they blend keep it so.
_BLEND_OVER_JS = "() => !document.documentElement.matches(':active-view-transition')"


def _open_projects(page):
    """Press the sidebar's Projects row; a phone's sidebar, a swipe away, is slid in first."""
    row = page.locator("#projects-row")
    # A sidebar on its way out is still on screen, and gone before the press.
    page.wait_for_function("() => !document.getElementById('sidebar').getAnimations().length")
    if not row.is_visible():
        page.evaluate("() => document.getElementById('sidebar').classList.add('open')")
    row.click()
    page.wait_for_selector(".projects-tab-view .projects-new-btn", state="visible")
    page.wait_for_function(_BLEND_OVER_JS)


def _save_new_project(page, name):
    """Create project *name* through the New project panel; the page closes on the answer."""
    _open_projects(page)
    page.click(".projects-new-btn")
    page.fill(f"{_NEW} .project-name", name)
    page.click(f"{_NEW} .project-save")
    page.wait_for_function(_NO_CONTENT_TAB_JS)
    page.wait_for_function(_BLEND_OVER_JS)


def _shown(page, button):
    """The model or the folder the list button *button* shows, written out."""
    value, text = page.eval_on_selector(button, "el => [el.dataset.value, el.textContent]")
    assert text == value
    return value


def _open_list(page, button):
    """Press the list button *button*; its list is open under it."""
    page.click(button)
    page.wait_for_selector(f"{button} + #model-dropdown.open", state="visible")


def _pick_folder(page, button, folder):
    """Give the default-folder button *button* the folder *folder* through "Choose ...".

    "Choose ..." is a row of the button's list: it opens the folder dialog
    in the flow of the button's panel, under the row of the button.
    """
    _open_list(page, button)
    page.locator("#model-list .model-item", has_text="Choose ...").click()
    page.wait_for_selector("#folder-picker:not([hidden])", timeout=15000)
    place = page.eval_on_selector(button, _PICKER_PLACE_JS)
    # The row keeps its distance (12px) from what follows it.
    assert 0 <= place.pop("under") <= 16, place
    assert place == {
        "role": "region", "followsRow": True, "samePanel": True, "position": "static", "modal": 0,
    }
    page.fill("#folder-picker .folder-picker-input", folder)
    page.click("#folder-picker .folder-picker-select")
    page.wait_for_selector("#folder-picker", state="hidden", timeout=15000)
    assert _shown(page, button) == folder


def _open_settings(page):
    """Open the Settings sheet and wait for the daemon's settings in it.

    The sheet is what is looked at: its row of the Chats panel, one
    swipe away on a phone, is pressed by the page.
    """
    page.evaluate("() => document.getElementById('settings-row').click()")
    page.wait_for_selector("#settings-panel.open .config-defaults-row", state="visible")
    page.wait_for_function("() => !!document.getElementById('cfg-default-work-dir').dataset.value")


def _assert_form_layout(page, form, toggle_lines, phone=False):
    """The settings form *form* is laid out as every settings form is.

    Its max budget, default model and default working directory stand in
    one row, the last two one widget at one width; a *phone*'s sheet has
    no room for the three side by side (a model's name of 24 letters
    would show its first dozen): there the budget and the model share a
    line, the model with most of it, and the working directory has the
    next line to itself.  Its check boxes stand two to a row,
    *toggle_lines* naming how many each line holds; and the list of
    either button opens under the button, inside that row and on the
    screen.
    """
    layout = page.eval_on_selector(form, _FORM_LAYOUT_JS)
    row = layout["row"]
    budget, model, folder = layout["controls"]
    assert abs(budget["bottom"] - model["bottom"]) <= 1, "the first two boxes stand on one line"
    assert row["left"] <= budget["left"] and budget["right"] <= model["left"]
    if phone:
        assert model["right"] <= row["right"] + 0.5 and model["width"] >= 2 * budget["width"]
        assert folder["bottom"] >= model["bottom"] + folder["height"], "the third under them"
        assert abs(folder["left"] - row["left"]) <= 0.5, "from the row's left edge"
        assert abs(folder["right"] - row["right"]) <= 0.5, "to its right edge"
    else:
        assert abs(folder["bottom"] - model["bottom"]) <= 1, "the three boxes stand on one line"
        assert model["right"] <= folder["left"] and folder["right"] <= row["right"] + 0.5
        assert abs(model["width"] - folder["width"]) <= 1, "one widget at one width"
    assert abs(model["height"] - folder["height"]) <= 1
    assert layout["toggles"] == toggle_lines
    for kind in ("model", "folder"):
        button = f'{form} .pick-field-btn[data-kind="{kind}"]'
        _open_list(page, button)
        place = page.eval_on_selector(button, _LIST_PLACE_JS)
        list_box, row, screen = place["list"], place["row"], place["screen"]
        # From the button's left edge, pulled left as far as it takes to end
        # in the row, and never left of the row.
        room = row["right"] - list_box["width"]
        assert abs(list_box["left"] - max(row["left"], min(place["button"]["left"], room))) <= 1
        assert list_box["right"] <= row["right"] + 0.5, f"the {kind} list ends in the row"
        assert list_box["top"] >= place["button"]["bottom"], "under its button"
        assert list_box["left"] >= 0 and list_box["right"] <= screen["right"], "on the screen"
        assert list_box["bottom"] <= screen["bottom"], "down to its last row"
        page.keyboard.press("Escape")
        page.wait_for_selector("#model-dropdown:not(.open)", state="attached")


def _stored_projects(harness):  # noqa: F811
    """Every project the daemon stores, read over a connection of its own."""
    return _request(harness, {"type": "getProjects"}, "projects")["projects"]


def _wait_for_stored_settings(harness, name, settings):  # noqa: F811
    """Block until the daemon stores exactly *settings* for the project named *name*."""
    deadline = time.monotonic() + 30
    while True:
        stored = [p["settings"] for p in _stored_projects(harness) if p["name"] == name]
        if stored == [settings]:
            return
        assert time.monotonic() < deadline, f"the daemon stores {stored}, not {settings}"
        time.sleep(0.05)


def _save_settings(harness, **config):  # noqa: F811
    """Change the product's settings over a connection of its own, as another page does."""
    _request(harness, {"type": "saveConfig", "config": config}, "configData")


def _wait_for_create_at_the_daemon():
    """Block until a daemon thread is in ``saveProject``, waiting for the lock the test holds."""
    code = _CommandsMixin._cmd_save_project.__code__
    deadline = time.monotonic() + 30
    while not any(frame.f_code is code for frame in sys._current_frames().values()):
        assert time.monotonic() < deadline, "the create never reached the daemon"
        time.sleep(0.01)


async def _drop_page_sockets(harness):  # noqa: F811
    """Close the daemon's end of every page's socket, as a lost link does; the page reconnects."""
    for socket in list(harness.server._printer._remote_clients):
        await socket.close()


def test_new_project_saved_or_cancelled_closes_tab_and_content_window(
    browser, harness, inside_dir,  # noqa: F811
):
    """Cancel and Save of a new project both leave the chat alone on screen."""
    context, page = _open_page(browser, harness, True, viewport={"width": 1400, "height": 900})
    try:
        assert page.evaluate("() => document.body.classList.contains('remote-desktop')")
        before = page.evaluate(_HEADER_PROJECTS_JS)["options"]

        _open_projects(page)
        assert page.evaluate(_PANE_OPEN_JS), "the page opens in the content window"
        page.click(".projects-new-btn")
        # The button gives way to the panel it opened (its picture fades);
        # the page opened next (_open_projects waits for the button) shows
        # it again.
        assert page.is_visible(f"{_NEW} .project-name")
        page.wait_for_selector(".projects-new-btn", state="hidden")
        page.fill(f"{_NEW} .project-name", "Never saved")
        page.click(f"{_NEW} .project-cancel")
        page.wait_for_function(_NO_CONTENT_TAB_JS)
        assert not page.evaluate(_PANE_OPEN_JS), "Cancel takes the content window away"
        assert page.evaluate(_HEADER_PROJECTS_JS)["options"] == before, "nothing was stored"

        # The same once the panel's folder and model were set, Cancel pressed
        # with the model list still open under the panel's button: the list
        # is the one of the button under the text box, which opens it again.
        _open_projects(page)
        page.click(".projects-new-btn")
        _pick_folder(page, f"{_NEW} .project-workdir", str(inside_dir / "plain"))
        model = f"{_NEW} .project-model"
        _open_list(page, model)
        picked = page.locator("#model-list .model-item .model-item-name").last.inner_text()
        page.locator("#model-list .model-item").last.click()
        page.wait_for_selector("#model-dropdown:not(.open)", state="attached")
        assert _shown(page, model) == picked.replace("\u200e", "")
        _open_list(page, model)
        # The list of every model reaches down over Cancel: searched down
        # to no row, it leaves the button free.
        page.fill("#model-search", "no such model")
        page.wait_for_function("() => !document.querySelector('#model-list .model-item')")
        page.click(f"{_NEW} .project-cancel")
        page.wait_for_function(_NO_CONTENT_TAB_JS)
        assert not page.evaluate(_PANE_OPEN_JS), "Cancel takes the content window away"
        assert page.locator("#model-dropdown.open").count() == 0, "and closes the list"
        page.click("#model-btn")
        page.wait_for_selector("#model-dropdown.open", state="visible")
        page.keyboard.press("Escape")
        page.wait_for_selector("#model-dropdown:not(.open)", state="attached")
        assert page.evaluate(_HEADER_PROJECTS_JS)["options"] == before, "nothing was stored"

        _save_new_project(page, "Closes on save")
        assert not page.evaluate(_PANE_OPEN_JS), "Save takes the content window away"
        page.wait_for_function(
            "() => Array.from(document.getElementById('chat-project').options,"
            " o => o.textContent).includes('Closes on save')"
        )
        header = page.evaluate(_HEADER_PROJECTS_JS)
        assert not header["hidden"]
        assert header["options"][0] == "Default", "a chat in no project is in Default"
        assert header["label"] == "Default"
        assert "No project" not in header["options"]
    finally:
        context.close()


def test_project_pin_looks_like_claude_code_desktops(browser, harness):  # noqa: F811
    """The pin's rest, hover, held and pinned looks, and its names."""
    context, page = _open_page(browser, harness, viewport={"width": 1400, "height": 900})
    try:
        _save_new_project(page, "Pinned look")
        _open_projects(page)
        page.wait_for_selector(".projects-list .project-panel")
        panel = f'.project-panel[data-project-id="{page.evaluate(_PANEL_ID_JS, "Pinned look")}"]'
        pin = page.locator(f"{panel} .project-pin-btn")
        pin.scroll_into_view_if_needed()
        text_colour = page.evaluate(_TOKEN_JS, "--fg")
        hover_fill = page.evaluate(_TOKEN_JS, "--hover")

        assert pin.evaluate(_PIN_LOOK_JS) == {
            "size": [28, 28], "icon": [20, 20], "radius": "10px", "border": "0px",
            "fill": "rgba(0, 0, 0, 0)", "held": False, "ink": text_colour,
            "shown": ["project-pin-outline"], "names": ["Pin project", "Pin project"],
            "clearOfName": True,
        }
        pin.hover()
        page.wait_for_function(
            "([pin, fill]) => getComputedStyle(pin).backgroundColor === fill",
            arg=[pin.element_handle(), hover_fill],
        )
        page.mouse.down()
        assert pin.evaluate(_PIN_LOOK_JS)["held"], "the fill is laid on twice while held"
        page.mouse.up()
        # The press is stored by the daemon, whose answer paints the pin.
        page.wait_for_selector(f'{panel} .project-pin-btn[aria-pressed="true"]')
        pinned = pin.evaluate(_PIN_LOOK_JS)
        assert pinned["shown"] == ["project-pin-solid"]
        assert pinned["names"] == ["Unpin project", "Unpin project"]
        assert pinned["size"] == [28, 28] and pinned["ink"] == text_colour
        assert not pin.evaluate(_NEAR_MISS_JS), "a pointer must be on the button"
    finally:
        context.close()


def test_project_pin_has_a_finger_sized_target_on_a_phone(browser, harness):  # noqa: F811
    """A phone's page glides to the New project panel, where a touch just outside the
    28px drawing still presses the pin."""
    context, page = _open_page(
        browser, harness, viewport={"width": 393, "height": 852}, device_scale_factor=3,
        is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    try:
        _open_projects(page)
        # The page scrolls to the panel that came by a glide (slowed, to be
        # seen), and to where the panel lies: taller than the view, its top
        # ends at the top of the view.  What glides takes no press.
        _slow_animations(context, page, 0.2)
        watched = {"button": ".projects-new-btn", "new": _NEW, "intro": ".projects-intro"}
        page.evaluate(_WATCH_DRAWN_JS, watched)
        frames = _frames(page, ".projects-new-btn", ["new"], ["button"])
        _assert_glides(frames, "intro", "New project")
        under = page.evaluate(
            "([panel, view]) => document.querySelector(panel).getBoundingClientRect().top"
            " - document.querySelector(view).getBoundingClientRect().top",
            [_NEW, ".projects-tab-view"],
        )
        assert abs(under) <= 0.5, under
        pin = page.locator(f"{_NEW} .project-pin-btn")
        pin.scroll_into_view_if_needed()
        assert pin.evaluate(_PIN_LOOK_JS)["size"] == [28, 28], "the drawing keeps its size"
        assert pin.evaluate(_NEAR_MISS_JS)
    finally:
        context.close()


def test_a_page_that_fails_to_open_leaves_no_context_behind(browser, harness):  # noqa: F811
    """A context whose page cannot be made is closed, not left in the shared browser."""
    before = len(browser.contexts)
    with pytest.raises(PlaywrightError, match="Invalid timezone"):
        _open_page(browser, harness, timezone_id="NotAnActualTimezone/NoSuchPlace")
    assert len(browser.contexts) == before


def test_new_project_form_takes_no_edit_while_its_create_is_on_its_way(
    browser, harness,  # noqa: F811
):
    """A mouse and a keyboard change nothing on the form of a pending create; one project is made.

    The create is held at the daemon by the lock it stores a project
    under, so the form is pending for as long as the test needs.
    """
    context, page = _open_page(browser, harness, viewport={"width": 1400, "height": 900})
    try:
        _wait_for_connect_focus(page)
        _open_projects(page)
        page.click(".projects-new-btn")
        page.fill(f"{_NEW} .project-name", "Held create")
        page.fill(f"{_NEW} .project-description", "As sent")
        panel = page.locator(_NEW)
        # The daemon stores a project under this lock: while the test holds it,
        # the create stays on its way.
        with _PROJECTS_PUBLISH_LOCK:
            page.click(f"{_NEW} .project-save")
            page.wait_for_selector(f"{_NEW} .project-save:disabled")
            sent = panel.evaluate(_FORM_JS)
            assert panel.evaluate(_ENABLED_JS) == ["config-update-btn project-cancel"]
            # Every kind of control is clicked, typed into or picked from, Save too.
            for selector in (".project-name", ".project-description", ".project-max-budget"):
                page.click(f"{_NEW} {selector}", force=True)
                page.keyboard.type("9")
            # Neither button of the form opens its list, the way to the folder dialog.
            for selector in (".project-workdir", ".project-model"):
                page.click(f"{_NEW} {selector}", force=True)
                page.keyboard.press("ArrowDown")
                page.keyboard.press("Enter")
                assert page.locator("#model-dropdown.open").count() == 0
            for selector in (
                'input[data-setting="use_memory"]', ".project-pin-btn",
                ".config-subpanel-toggle >> nth=0", ".project-save",
            ):
                page.click(f"{_NEW} {selector}", force=True)
            assert panel.evaluate(_FORM_JS) == sent, "the form is as it was sent"
            assert page.locator("#folder-picker:not([hidden])").count() == 0
            assert page.input_value("#task-input") == "", "what was typed went nowhere else"
        # The daemon's answer closes the page: one project, as the form was sent.
        page.wait_for_function(_NO_CONTENT_TAB_JS)
        made = [p for p in _stored_projects(harness) if p["name"].startswith("Held create")]
        assert [(p["name"], p["description"], p["settings"], p["isPinned"]) for p in made] == [
            ("Held create", "As sent", {}, False)
        ]
    finally:
        context.close()


def test_new_project_form_is_released_when_the_connection_drops_before_the_answer(
    browser, harness,  # noqa: F811
):
    """A create whose answer is lost with the connection gives the form back and is not re-sent."""
    context, page = _open_page(browser, harness, viewport={"width": 1400, "height": 900})
    try:
        _open_projects(page)
        page.click(".projects-new-btn")
        page.fill(f"{_NEW} .project-name", "Answer lost")
        with _PROJECTS_PUBLISH_LOCK:
            page.click(f"{_NEW} .project-save")
            page.wait_for_selector(f"{_NEW} .project-save:disabled")
            _wait_for_create_at_the_daemon()
            harness.run(_drop_page_sockets(harness))
            # No answer can come any more: the form says so and takes edits again.
            page.wait_for_selector(f"{_NEW} .project-save:enabled")
            assert page.locator(f"{_NEW} .project-error").inner_text() == _UNCONFIRMED
            assert page.input_value(f"{_NEW} .project-name") == "Answer lost"
        # The daemon made the project all the same.  The page, connected again,
        # lists it under the form, which the user still has.
        page.wait_for_function(_LISTED_JS, arg="Answer lost")
        assert page.locator(f"{_NEW} .project-error").is_visible()
        page.fill(f"{_NEW} .project-name", "Second try")
        page.click(f"{_NEW} .project-save")
        page.wait_for_function(_NO_CONTENT_TAB_JS)
        names = [p["name"] for p in _stored_projects(harness)]
        assert (names.count("Answer lost"), names.count("Second try")) == (1, 1)
    finally:
        context.close()


def test_a_setting_left_alone_is_not_stored_when_another_connection_changed_it(
    browser, harness, monkeypatch,  # noqa: F811
):
    """Save stores what the user set, not this page's older copy of the product's settings."""
    # The daemon applies saved settings to this process too: undone with the test.
    for name in (
        "max_budget", "claude_code_use_subscription", "codex_use_subscription",
        "tool_output_compaction",
    ):
        monkeypatch.setattr(DEFAULT_CONFIG, name, getattr(DEFAULT_CONFIG, name))
    before = _request(harness, {"type": "getConfig"}, "configData")["config"]
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(
            _save_settings, harness,
            max_budget=before["max_budget"], compaction=before["compaction"],
        )
        _save_settings(harness, max_budget=25, compaction=True)
        context, page = _open_page(browser, harness, viewport={"width": 1400, "height": 900})
        cleanup.callback(context.close)
        _open_projects(page)
        page.click(".projects-new-btn")
        page.wait_for_function(
            "() => document.querySelector('.projects-new-slot .project-max-budget').value === '25'"
        )
        page.fill(f"{_NEW} .project-name", "Follows the product")
        page.uncheck(f'{_NEW} input[data-setting="use_memory"]')
        # Another connection changes the product's settings; this page is not told.
        _save_settings(harness, max_budget=99, compaction=False)
        assert page.input_value(f"{_NEW} .project-max-budget") == "25"
        page.click(f"{_NEW} .project-save")
        page.wait_for_function(_NO_CONTENT_TAB_JS)
        stored = [
            p["settings"] for p in _stored_projects(harness) if p["name"] == "Follows the product"
        ]
        assert stored == [{"use_memory": False}], "the budget and Compaction follow the product"


def test_a_project_given_the_folder_of_the_settings_sheet_stores_none(
    browser, harness, inside_dir,  # noqa: F811
):
    """A project's folder is stored while it is another than the Settings sheet's default."""
    context, page = _open_page(browser, harness, True, viewport={"width": 1400, "height": 900})
    try:
        _save_new_project(page, "Own folder")
        _open_projects(page)
        page.wait_for_function(_LISTED_JS, arg="Own folder")
        panel = f'.project-panel[data-project-id="{page.evaluate(_PANEL_ID_JS, "Own folder")}"]'
        folder = f"{panel} .project-workdir"
        # A project without a folder shows the default of the Settings sheet,
        # written out; nothing on the page says "Same as".
        default = _shown(page, "#cfg-default-work-dir")
        assert default == str(harness.work_dir)
        assert _shown(page, folder) == default
        assert "same as" not in page.inner_text(".projects-tab-view").lower()

        own = str(inside_dir / "plain")
        _pick_folder(page, folder, own)
        page.click(f"{panel} .project-save")
        _wait_for_stored_settings(harness, "Own folder", {"default_work_dir": own})

        # The default heads no list of its own: it is a folder among the
        # others, after the project's.  Picked and saved, it is no setting
        # of the project, whose panel shows it as before.
        _open_list(page, folder)
        rows = page.locator("#model-list .model-item")
        assert rows.evaluate_all("rows => rows.map(row => row.title)")[:2] == [own, default]
        rows.nth(1).click()
        page.wait_for_selector("#model-dropdown:not(.open)", state="attached")
        page.click(f"{panel} .project-save")
        _wait_for_stored_settings(harness, "Own folder", {})
        assert _shown(page, folder) == default
    finally:
        context.close()


def test_settings_forms_set_their_defaults_in_one_row_and_their_check_boxes_two_to_a_row(
    browser, harness,  # noqa: F811
):
    """The Settings sheet and a project's panel, on a desktop and on a
    phone, whose sheet gives the working directory a line of its own."""
    phone = dict(
        viewport={"width": 393, "height": 852}, device_scale_factor=3,
        is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    for options in ({"viewport": {"width": 1400, "height": 900}}, phone):
        context, page = _open_page(browser, harness, **options)
        try:
            # Either form holds five check boxes: the two sound
            # switches stand with the sounds they play, in the "Sounds"
            # of the sheet and of the panel.
            _open_settings(page)
            _assert_form_layout(page, "#settings-panel", [2, 2, 1], phone=options is phone)
            page.click("#settings-panel-close")
            page.wait_for_selector("#settings-panel .config-defaults-row", state="hidden")
            _open_projects(page)
            page.click(".projects-new-btn")
            page.locator(f"{_NEW} .config-toggles").scroll_into_view_if_needed()
            _assert_form_layout(page, _NEW, [2, 2, 1], phone=options is phone)
        finally:
            context.close()


# What the "Sounds" and the "Notifications" of a panel show: each group's
# title and whether it is unfolded, what its fields hold, by their setting,
# the volume as it is written out, and the line under "Also notify on the
# desktop".
_CHAT_GROUPS_JS = """(panel) => {
  const groups = Array.from(panel.querySelectorAll('.config-subpanel')).slice(0, 2);
  const fields = {};
  for (const group of groups) {
    for (const field of group.querySelectorAll('[data-setting]')) {
      fields[field.dataset.setting] = field.type === 'checkbox' ? field.checked : field.value;
    }
  }
  const note = panel.querySelector('.project-desktop-note');
  return {
    groups: groups.map(group => {
      const toggle = group.querySelector('.config-subpanel-toggle');
      return [toggle.textContent.trim(), toggle.getAttribute('aria-expanded')];
    }),
    fields,
    volume: panel.querySelector('.project-volume-value').textContent,
    note: note.hidden ? '' : note.textContent,
  };
}"""
# What the browser says of notifications of the system once it has been
# asked: whether this site may show them, 'none' where the browser has none.
# Read after a request of the test's own has been answered: the browser has
# then answered the page's, which went first, and holds what the page reads.
_BROWSERS_ANSWER_JS = """async () => {
  if (!window.Notification) return 'none';
  await Notification.requestPermission();
  return Notification.permission;
}"""
# The line under a ticked "Also notify on the desktop", by that answer.
_DESKTOP_NOTES = {
    "granted": "The browser allows this site to notify you.",
    "denied": "The browser blocks the notifications of this site: allow them in its site settings.",
    "default": (
        "The browser has not been told whether this site may notify you: "
        "tick the box again to be asked."
    ),
    "none": "This browser has no notifications of the system.",
}
# The keys under which the browser keeps what it plays and tells of.
_KEPT_CHOICES_JS = "() => Object.keys(localStorage).filter(key => /Sound|Notif/.test(key))"
# What a browser that has made no choice plays and tells of.
_BROWSERS_CHOICES = {
    "sound_volume": "100",
    "send_sound": True, "send_sound_choice": "classic",
    "finish_sound": True, "finish_sound_choice": "classic",
    "notify_finished": True, "notify_question": True, "notify_desktop": False,
}
# Where the fields of a panel's unfolded "Sounds" and "Notifications" lie:
# the box of the panel and how far its content is wider than it, the slider
# of the volume and the figure beside it, the controls of each row of
# "Sounds" (its box, its list, its button), and the lines of "Notifications".
_CHAT_GROUPS_PLACE_JS = """(panel) => {
  const box = el => {
    const r = el.getBoundingClientRect();
    return {left: r.left, right: r.right, top: r.top, bottom: r.bottom};
  };
  const [sounds, notices] = panel.querySelectorAll('.config-subpanel-body');
  return {
    panel: box(panel),
    overflow: panel.scrollWidth - panel.clientWidth,
    lines: [
      Array.from(sounds.querySelectorAll('.config-sensitivity-row > *'), box),
      ...Array.from(sounds.querySelectorAll('.config-sound-row'), row =>
        Array.from(row.children, box),
      ),
      ...Array.from(notices.querySelectorAll('.config-checkbox'), line => [box(line)]),
    ],
  };
}"""


def _unfold(page, panel, title):
    """Press the header of the group *title* of *panel*, which is folded, and see it unfold."""
    toggle = page.locator(f"{panel} .config-subpanel-toggle", has_text=title)
    toggle.click()
    assert toggle.get_attribute("aria-expanded") == "true"


def _listed_panel(page, name):
    """The selector of the panel of the saved project *name*, once the Projects page lists it."""
    _open_projects(page)
    page.wait_for_function(_LISTED_JS, arg=name)
    return f'.project-panel[data-project-id="{page.evaluate(_PANEL_ID_JS, name)}"]'


def test_a_projects_sounds_and_notifications_are_its_own_once_saved(
    browser, harness,  # noqa: F811
):
    """"Sounds" and "Notifications" of a panel: the browser's choices, then the project's."""
    context, page = _open_page(browser, harness, viewport={"width": 1280, "height": 900})
    try:
        _save_new_project(page, "Own sounds")
        panel = _listed_panel(page, "Own sounds")
        # The two groups head the others, folded; a project that has made
        # no choice shows what this browser plays and tells of.
        shown = page.evaluate(_CHAT_GROUPS_JS, page.locator(panel).element_handle())
        assert shown == {
            "groups": [["Sounds", "false"], ["Notifications", "false"]],
            "fields": _BROWSERS_CHOICES, "volume": "100%", "note": "",
        }
        assert not page.is_visible(f'{panel} [data-setting="sound_volume"]')
        assert not page.is_visible(f'{panel} [data-setting="notify_finished"]')

        # The project is given a sound, a volume and three boxes of its own.
        _unfold(page, panel, "Sounds")
        page.select_option(f'{panel} [data-setting="finish_sound_choice"]', label="Bell")
        page.fill(f'{panel} [data-setting="sound_volume"]', "40")
        page.uncheck(f'{panel} [data-setting="send_sound"]')
        _unfold(page, panel, "Notifications")
        page.uncheck(f'{panel} [data-setting="notify_finished"]')
        # "Also notify on the desktop", ticked, has the browser asked: the
        # line under the box says what it answered.
        page.check(f'{panel} [data-setting="notify_desktop"]')
        answer = _DESKTOP_NOTES[page.evaluate(_BROWSERS_ANSWER_JS)]
        page.wait_for_function(
            "([panel, answer]) => document.querySelector(panel + ' .project-desktop-note')"
            ".textContent === answer",
            arg=[panel, answer],
        )
        page.click(f"{panel} .project-save")
        own = {
            "finish_sound_choice": "bell", "sound_volume": 40, "send_sound": False,
            "notify_finished": False, "notify_desktop": True,
        }
        _wait_for_stored_settings(harness, "Own sounds", own)

        # The page loaded again shows the project's choices, in groups that
        # are folded again, and the browser's where the project has none.
        reload_retrying_network_change(page)
        page.wait_for_selector("#task-input", state="visible", timeout=30000)
        panel = _listed_panel(page, "Own sounds")
        kept = {**_BROWSERS_CHOICES, **own, "sound_volume": "40"}
        assert page.evaluate(_CHAT_GROUPS_JS, page.locator(panel).element_handle()) == {
            "groups": [["Sounds", "false"], ["Notifications", "false"]],
            "fields": kept, "volume": "40%", "note": answer,
        }
        # The browser's own choices are what they were, and the project
        # follows the one it left alone: unticked in the Settings sheet,
        # it is unticked in the panel, and nothing more is the project's.
        assert page.evaluate(_KEPT_CHOICES_JS) == []
        _open_settings(page)
        page.click("#notifications-toggle")
        page.uncheck("#cfg-notify-question")
        page.click("#settings-panel-close")
        shown = page.evaluate(_CHAT_GROUPS_JS, page.locator(panel).element_handle())
        assert shown["fields"] == {**kept, "notify_question": False}
        assert page.evaluate(_KEPT_CHOICES_JS) == ["kissNotifyQuestion"]
        _wait_for_stored_settings(harness, "Own sounds", own)
    finally:
        context.close()


def test_sounds_and_notifications_lie_inside_a_panel_on_desktop_tablet_and_phone(
    browser, harness,  # noqa: F811
):
    """The rows of the two groups, unfolded, in the three layouts of the page."""
    tablet = dict(viewport={"width": 820, "height": 1180}, has_touch=True)
    phone = dict(
        viewport={"width": 393, "height": 852}, device_scale_factor=3,
        is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    desktop = dict(viewport={"width": 1280, "height": 900})
    for width, options in ((1280, desktop), (820, tablet), (393, phone)):
        context, page = _open_page(browser, harness, **options)
        try:
            _open_projects(page)
            page.click(".projects-new-btn")
            _unfold(page, _NEW, "Sounds")
            _unfold(page, _NEW, "Notifications")
            place = page.evaluate(_CHAT_GROUPS_PLACE_JS, page.locator(_NEW).element_handle())
            assert place["overflow"] <= 0, f"{width}px: the panel scrolls sideways"
            # The volume and its figure, a sound's box, list and button,
            # and each box of "Notifications".
            assert [len(line) for line in place["lines"]] == [2, 3, 3, 1, 1, 1]
            for line in place["lines"]:
                assert line[0]["left"] >= place["panel"]["left"], f"{width}px: {line}"
                assert line[-1]["right"] <= place["panel"]["right"] + 0.5, f"{width}px: {line}"
                for cell, after in zip(line, line[1:]):
                    assert cell["right"] <= after["left"] + 0.5, f"{width}px: side by side"
                    assert cell["top"] < after["bottom"] and after["top"] < cell["bottom"], (
                        f"{width}px: in one row"
                    )
                for cell in line:
                    assert cell["right"] > cell["left"] and cell["bottom"] > cell["top"]
        finally:
            context.close()


# From now on, in every frame: the time of the page's animations (a slowed
# page counts it slower), how many animations run in the Projects page and,
# of each of the elements named, the opacity it is drawn with, its `hidden`
# and the top of what it holds; null for one that is not displayed or not
# in the page.
_WATCH_DRAWN_JS = """selectors => {
  const frames = window.__seen = [];
  const held = document.createRange();
  const look = () => {
    const view = document.querySelector('.projects-tab-view');
    const frame = {
      time: document.timeline.currentTime,
      moving: view ? view.getAnimations({subtree: true}).length : 0,
    };
    for (const [name, selector] of Object.entries(selectors)) {
      const el = document.querySelector(selector);
      if (el) held.selectNodeContents(el);
      frame[name] = el && el.getClientRects().length
        ? [Number(getComputedStyle(el).opacity), el.hidden, held.getBoundingClientRect().top]
        : null;
    }
    frames.push(frame);
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}"""
# What a project deleted elsewhere has left on the page: its picture in the
# list (whether it is closed off, how many of its parts a script or a form
# could go by, how many rows of the model list it holds, its box), the
# model list (whether it is open, whether it is back where the composer
# opens it), and whether the panel *under* it takes presses on its way.
_LEFT_BEHIND_JS = """(under) => {
  const picture = document.querySelector('.projects-list > [aria-hidden="true"]');
  const list = document.getElementById('model-dropdown');
  const box = picture && picture.getBoundingClientRect();
  return {
    picture: picture && {
      inert: picture.inert,
      named: [picture, ...picture.querySelectorAll('*')].filter(part =>
        ['id', 'name', 'for', 'data-project-id'].some(name => part.hasAttribute(name)),
      ).length,
      rows: picture.querySelectorAll('.model-item').length,
      box: [box.left, box.top, box.width, box.height],
    },
    list: list && [
      list.classList.contains('open'),
      list.parentNode === document.getElementById('model-btn').parentNode,
    ],
    under: getComputedStyle(document.querySelector(under)).pointerEvents,
  };
}"""
# How much more the Projects page scrolls over than its column is high: what
# hangs out of the column adds to it, and so does a column that ends above the
# end of its window (the page scrolls over its window at least).
_SCROLLS_OVER_JS = (
    "() => document.querySelector('.projects-tab-view').scrollHeight"
    " - document.querySelector('.projects-page-inner').offsetHeight"
)


# From now on, after every frame the page drew: the top of the text box *selector*, the
# top of the autocomplete's layer that lies over it, and whether the list of addresses
# in that layer is open.  Read in a task of its own, when the callbacks of the frame
# have all run: what the frame shows.
_WATCH_LIST_JS = """selector => {
  const frames = window.__listSeen = [];
  const box = document.querySelector(selector);
  const note = () => {
    const layer = document.querySelector('.kiss-ta-layer:not([data-leaving])');
    frames.push({
      box: box.getBoundingClientRect().top,
      layer: layer.getBoundingClientRect().top,
      open: !layer.querySelector('.kiss-ta-list').hidden,
    });
  };
  const look = () => {
    setTimeout(note);
    requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}"""


def _slow_animations(context, page, rate):
    """Run what *page* animates at *rate* of its speed: a busy machine draws it too.

    Not while the window blends its panes (``blendPane`` of main.js, a view
    transition) or an animation waits to begin: one that waits when the rate
    changes begins far ahead of the slowed time (22 s were seen), and the
    window, which answers no press during a blend, answers none until then.
    """
    page.wait_for_function(
        "() => !document.documentElement.matches(':active-view-transition')"
        " && !document.getAnimations().some(animation => animation.pending)"
    )
    cdp = context.new_cdp_session(page)
    cdp.send("Animation.enable")
    cdp.send("Animation.setPlaybackRate", {"playbackRate": rate})


def _frames(page, press, come, leave):
    """Click *press*, scrolled into view; the frames of the watch from the one before the click
    until the watched elements *come* are there, those of *leave* gone and nothing on its way."""
    page.locator(press).first.scroll_into_view_if_needed()
    since = page.evaluate(
        "new Promise(resolve => requestAnimationFrame(() => resolve(window.__seen.length)))"
    )
    page.click(press)
    page.wait_for_function(
        "([since, come, leave]) => {"
        "  const last = window.__seen.length > since && window.__seen.at(-1);"
        "  return last && !last.moving && !leave.some(name => last[name])"
        "    && come.every(name => last[name] && last[name][0] === 1);"
        "}",
        arg=[since, come, leave],
    )
    return page.evaluate("since => window.__seen.slice(since - 1)", since)


def _assert_glides(frames, name, press):
    """The watched block *name* came to a new place over *frames* in steps.

    No step is longer than a glide goes in the time of its frame: a glide
    takes 180 ms and is at its fastest, 4.55 times its mean speed, when it
    sets out.  A block that jumps goes its whole way in one frame.
    """
    drawn = [(frame["time"], frame[name][2]) for frame in frames]
    way = drawn[-1][1] - drawn[0][1]
    assert abs(way) > 3, (press, name, way)
    for (before, was), (now, top) in zip(drawn, drawn[1:]):
        step = (top - was) / way
        assert -0.01 <= step <= 0.05 + 4.6 * (now - before) / 180, (press, name, drawn)


def test_what_the_page_shows_and_hides_fades(browser, harness):  # noqa: F811
    """The New project panel, a group, the error line, the delete question and a deleted
    panel come and leave by a fade, and the blocks they move glide to their places; a
    frame a hair before the start of a fade or a glide draws what that sets out from."""
    context, page = _open_page(browser, harness, viewport={"width": 1280, "height": 900})
    try:
        for name in ("Fades", "Stays", "Last"):
            _save_new_project(page, name)
        ids = {project["name"]: project["id"] for project in _stored_projects(harness)}
        panel, under, last = (
            f'.project-panel[data-project-id="{ids[name]}"]' for name in ("Fades", "Stays", "Last")
        )
        ending = f"{last} .config-subpanel:has(+ .project-error)"  # the last group of the page
        _slow_animations(context, page, 0.2)
        page.evaluate(_WATCH_DRAWN_JS, {
            "empty": ".projects-empty", "button": ".projects-new-btn", "new": _NEW,
            "group": f"{_NEW} .config-subpanel-body", "new actions": f"{_NEW} .project-actions",
            "list": ".projects-list", "panel": panel, "error": f"{panel} .project-error",
            "question": f"{panel} .project-confirm", "actions": f"{panel} .project-actions",
            "picture": ".projects-list > [aria-hidden]", "under": under,
            "last group": f"{ending} .config-subpanel-body", "buttons": f"{last} .project-actions",
            "last": last,
        })
        # A page that has projects never draws the line of an empty one, and
        # its panels stay where they came.
        _open_projects(page)
        page.wait_for_function(
            "() => !window.__seen.at(-1).moving"
            " && window.__seen.filter(frame => frame.under).length > 30"
        )
        opening = page.evaluate("window.__seen")
        assert not any(frame["empty"] for frame in opening), "the line of an empty page is drawn"
        page.evaluate(BEFORE_START_JS)
        for name in ("panel", "under"):
            assert len({frame[name][2] for frame in opening if frame[name]}) == 1, f"{name} moved"
        assert (
            page.text_content(".projects-empty")
            == "No projects yet. Press New project to make one."
        )
        # A form without a name is not saved: Save shows the error line.
        page.fill(f"{panel} .project-name", "")
        group = f"{_NEW} .config-subpanel-toggle"
        delete, shift = f"{panel} .project-delete", ["actions", "under"]
        # (the button pressed, what it shows, what it hides, the blocks that this moves)
        steps = [
            (".projects-new-btn", ["new"], ["button"], ["list"]),
            (group, ["group"], [], ["new actions", "list"]),
            (group, [], ["group"], ["new actions", "list"]),
            (delete, ["question"], [], shift),
            (f"{panel} .project-delete-no", [], ["question"], shift),
            (f"{panel} .project-save", ["error"], [], shift),
            (f"{panel} .project-cancel", [], ["error"], shift),
            (delete, ["question"], [], shift),
            (f"{panel} .project-cancel", [], ["question"], shift),
            (delete, ["question"], [], shift),
        ]
        for press, come, leave, moved in steps:
            frames = _frames(page, press, come, leave)
            for name in come + leave:
                drawn = [frame[name] for frame in frames if frame[name]]
                faded = [opacity for opacity, _, _ in drawn]
                assert min(faded) < 1 and faded == sorted(faded, reverse=name in leave), (
                    press, name, drawn,
                )
                # What leaves is hidden for the page, and out of its flow, with
                # the press: only its picture stays, where the element stood.
                if name in leave:
                    for opacity, hidden, top in drawn:
                        assert hidden or opacity == 1, (press, name, drawn)
                        assert abs(top - drawn[0][2]) <= 0.5, (press, name, drawn)
            for name in moved:
                _assert_glides(frames, name, press)
        # A deleted project's panel is out of the list with the daemon's answer:
        # what fades where it stood is a picture of it, which the panel under
        # it glides over into the place that is now its own.  The page, with
        # two panels left under that place, does not scroll.
        frames = _frames(page, f"{panel} .project-delete-yes", [], ["panel"])
        stood = frames[0]["panel"][2]
        pictures = [frame["picture"] for frame in frames if frame["picture"]]
        faded = [opacity for opacity, _, _ in pictures]
        assert min(faded) < 1 and faded == sorted(faded, reverse=True), pictures
        assert all(abs(top - stood) <= 0.5 for _, _, top in pictures), (stood, pictures)
        gone = next(frame for frame in frames if not frame["panel"])
        assert gone["picture"], "a frame shows neither the panel nor its picture"
        assert not any(frame["panel"] and frame["picture"] for frame in frames), "a frame of both"
        _assert_glides(frames, "under", "delete")
        assert abs(frames[-1]["under"][2] - stood) <= 0.5
        # A group that folds at the page's end lets the page come down by one
        # glide: the group fades where the screen had it, and the buttons under
        # it stay (what is on its way out of the flow adds nothing to scroll
        # over).  So does the last panel, deleted there: the page comes down
        # over its picture.
        at_end = "() => document.querySelector('.projects-tab-view').scrollTo(0, 1e6)"
        page.click(f"{ending} .config-subpanel-toggle")
        page.wait_for_function(_PAGE_RESTS_JS)
        page.evaluate(at_end)
        frames = _frames(page, f"{ending} .config-subpanel-toggle", [], ["last group"])
        _assert_glides(frames, "list", "fold at the end")
        for name in ("buttons", "last group"):
            stays = [frame[name][2] for frame in frames if frame[name]]
            assert max(stays) - min(stays) <= 0.5, (name, stays)
        page.click(f"{last} .project-delete")
        page.wait_for_function(_PAGE_RESTS_JS)
        page.evaluate(at_end)
        frames = _frames(page, f"{last} .project-delete-yes", [], ["last"])
        _assert_glides(frames, "list", "delete at the end")
        stays = [frame["picture"][2] - frames[0]["last"][2] for frame in frames if frame["picture"]]
        assert stays and max(map(abs, stays)) <= 0.5, stays
        assert page.evaluate("window.__before") == []
        # Where motion is unwanted a group is there, and gone, at once: nothing
        # fades, nothing glides.  (The sidebar's list of chats, a project
        # shorter, has come to rest first.)
        page.wait_for_function(
            "() => !document.getAnimations().some(animation => animation.playState === 'running')"
        )
        page.emulate_media(reduced_motion="reduce")
        for come, leave in ((["group"], []), ([], ["group"])):
            frames = _frames(page, group, come, leave)
            assert not any(frame["moving"] for frame in frames), frames
            shown = [frame["group"] for frame in frames if frame["group"]]
            assert all(opacity == 1 and not hidden for opacity, hidden, _ in shown), shown
            assert len({frame["new actions"][2] for frame in frames}) == 2, frames
        assert page.evaluate("document.getAnimations().length") == 0
    finally:
        context.close()


def test_a_project_deleted_elsewhere_leaves_its_picture_and_frees_the_model_list(
    browser, harness,  # noqa: F811
):
    """A project deleted over another connection while its model list is open is out of
    the page at once; what fades where its panel stood names no project and holds no list.
    Such pictures add nothing to what the page scrolls over, in a short page either."""
    context, page = _open_page(browser, harness, viewport={"width": 1280, "height": 900})
    try:
        # Two panels under the one that leaves: the page has no need to scroll.
        for name in ("Deleted elsewhere", "Under it", "Last"):
            _save_new_project(page, name)
        panel = _listed_panel(page, "Deleted elsewhere")
        under = f'.project-panel[data-project-id="{page.evaluate(_PANEL_ID_JS, "Under it")}"]'
        # Twenty times slower: the picture is there to be looked at for two seconds.
        _slow_animations(context, page, 0.05)
        _open_list(page, f'{panel} .pick-field-btn[data-kind="model"]')
        stood = page.eval_on_selector(
            panel, "el => (b => [b.left, b.top, b.width, b.height])(el.getBoundingClientRect())"
        )
        project = page.get_attribute(panel, "data-project-id")
        _request(harness, {"type": "deleteProject", "projectId": project}, "projects")
        page.wait_for_selector(panel, state="detached")
        left = page.evaluate(_LEFT_BEHIND_JS, under)
        assert left["picture"], "no picture of the panel"
        assert all(abs(now - was) <= 0.5 for now, was in zip(left["picture"].pop("box"), stood))
        assert left == {
            "picture": {"inert": True, "named": 0, "rows": 0},
            "list": [False, True],
            "under": "none",
        }
        # The picture has faded: the panel under it is in its place, and pressed again.
        page.wait_for_function(_PAGE_RESTS_JS)
        assert page.locator(".projects-list > [aria-hidden]").count() == 0
        box = page.eval_on_selector(
            under, "el => [el.getBoundingClientRect().top, getComputedStyle(el).pointerEvents]"
        )
        assert abs(box[0] - stood[1]) <= 0.5 and box[1] == "auto", box
        # Every project goes, the page at its top: all but the oldest, the last
        # panel first, then the oldest.  The pictures of the first hang under the
        # end of the page's column, which cuts them off there: they add nothing to
        # what the page scrolls over.  The column of the page that is left then,
        # shorter than its window, reaches down to the window's end: the picture
        # is seen as far down as the window goes.
        page.evaluate("() => document.querySelector('.projects-tab-view').scrollTo(0, 0)")
        stored = [project["id"] for project in reversed(_stored_projects(harness))]
        for batch in (stored[:-1], stored[-1:]):
            for gone in batch:
                _request(harness, {"type": "deleteProject", "projectId": gone}, "projects")
            page.wait_for_selector(
                f'.projects-list [data-project-id="{batch[-1]}"]', state="detached"
            )
            assert page.evaluate(_SCROLLS_OVER_JS) == 0
        # A project made over another connection arrives on the page the user looks
        # at: its panel fades in (at a twentieth of the speed, for over two seconds).
        made = {"name": "Made elsewhere", "description": "", "settings": {}}
        _request(
            harness, {"type": "saveProject", "requestId": "elsewhere", "project": made}, "projects"
        )
        page.wait_for_function(_LISTED_JS, arg="Made elsewhere")
        arrived = ".projects-list .project-panel[data-project-id]"
        assert page.eval_on_selector(arrived, "el => Number(getComputedStyle(el).opacity)") < 1
    finally:
        context.close()


def test_a_refused_save_takes_the_list_of_addresses_along_with_its_description(
    browser, harness,  # noqa: F811
):
    """The error line of a save the daemon refuses comes above a description whose list of
    addresses is open: the list is under the description in every frame of the glide, and
    the description's last line is the description's own then, not a list left behind."""
    context, page = _open_page(
        browser, harness, viewport={"width": 393, "height": 852}, device_scale_factor=3,
        is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    try:
        for name in ("Refused", "Typed in"):
            _save_new_project(page, name)
        refused, typed = (_listed_panel(page, name) for name in ("Refused", "Typed in"))
        description = f"{typed} .project-description"
        page.evaluate("() => window.TextAutocomplete.setPeople(['aa@b.test', 'az@b.test'])")
        # The save waits at the daemon for the lock a project is stored under.  Another
        # process deletes the project meanwhile: the daemon refuses the save.
        with _PROJECTS_PUBLISH_LOCK:
            page.click(f"{refused} .project-save")
            _wait_for_create_at_the_daemon()
            assert _delete_project(page.get_attribute(refused, "data-project-id"))
            # The description lies in the upper half of the window (its list opens under
            # it), and the place of the error line, before the buttons of the panel
            # above, is in view: the page does not scroll to make up for the line.
            page.eval_on_selector(
                f"{refused} .config-subpanel:has(+ .project-error)",
                "el => el.scrollIntoView({block: 'start'})",
            )
            page.tap(description)
            page.keyboard.type("@a")
            page.wait_for_function(
                "() => document.querySelectorAll('.kiss-ta-list:not([hidden]) .ac-item').length"
                " === 2"
            )
            # The list has been open for a while, and the sidebar is away: the end of
            # their own ways tells the list nothing while the description glides.
            page.wait_for_function(
                "() => !['.kiss-ta-layer', '#sidebar'].some(part =>"
                " document.querySelector(part).getAnimations({subtree: true}).length)"
            )
            _slow_animations(context, page, 0.2)
            page.evaluate(_WATCH_LIST_JS, description)
            page.wait_for_function("() => window.__listSeen.length > 2")
            # A phone has no pointer that rests over the page: the browser tells of none
            # that the page moves under (the mouse of the presses above is out of the way).
            page.mouse.move(1, 1)
        page.wait_for_selector(f"{refused} .project-error", state="visible")
        page.wait_for_function(_PAGE_RESTS_JS)
        seen = page.evaluate("window.__listSeen.length")
        page.wait_for_function("seen => window.__listSeen.length > seen + 2", arg=seen)
        frames = page.evaluate("window.__listSeen")
        assert frames[-1]["box"] - frames[0]["box"] > 8, "the error line moved no description"
        left = [f for f in frames if not f["open"] or abs(f["layer"] - f["box"]) > 0.5]
        # What lies on the last line of the description, where a list left behind hangs.
        last_line = page.eval_on_selector(
            description,
            "el => (at => document.elementFromPoint(at.left + 24, at.bottom - 4) === el)"
            "(el.getBoundingClientRect())",
        )
        assert (left[:3], len(left), last_line) == ([], 0, True), len(frames)
    finally:
        context.close()


# What a project's panel says of its machine: the machine it is of, the line that names it
# (drawn, over the project's name) and the budget it shows.
_PANEL_MACHINE_JS = """(panel) => {
  const line = panel.querySelector('.project-machine');
  const drawn = line.getBoundingClientRect();
  return {
    machine: panel.dataset.machine,
    line: line.textContent,
    overTheName: drawn.height > 0
      && drawn.bottom <= panel.querySelector('.project-name').getBoundingClientRect().top,
    budget: panel.querySelector('.project-max-budget').value,
  };
}"""
# How the Chats list names the machine of a project's panel: the line's text, where it lies
# against the project's name and inside the panel's header, whether it is drawn as the line
# under a chat's title is, and what the panel's menu ends with.
_LISTED_MACHINE_JS = """(panel) => {
  const header = panel.querySelector(':scope > .history-project-header');
  const box = el => el.getBoundingClientRect();
  const look = el => getComputedStyle(el).fontSize + ' ' + getComputedStyle(el).color;
  const line = header.querySelector('.history-project-machine');
  const title = header.querySelector('.history-project-title');
  const chatLine = document.querySelector('#history-list .history-chat-header > .sidebar-item-sub');
  return {
    text: line.textContent,
    under: box(line).top - box(title).bottom,
    left: box(line).left - box(title).left,
    inside: box(line).height > 0 && box(line).bottom <= box(header).bottom + 0.5,
    asUnderAChat: look(line) === look(chatLine),
    menuEnds: header.querySelector('.sidebar-item-actions').lastElementChild.textContent,
  };
}"""


# Whether the strip's folder drop-down is locked (disabled) on the folder given.
_STRIP_LOCKED_ON_JS = """(folder) => {
  const select = document.getElementById('chat-workdir');
  return select.disabled && select.value === folder;
}"""


@pytest.fixture
def box(harness, tmp_path):  # noqa: F811
    """A second daemon registered here as machine ``box``; yields its default folder.

    Its settings are its own (that folder, a budget of 7), and it has one chat.
    """
    folder = tmp_path / "box-work"
    folder.mkdir()
    with contextlib.ExitStack() as cleanup:
        cleanup.callback(forget_machines)
        daemon = start_remote_daemon(
            tmp_path / "box-home", password="pw-box",
            seed=[{"chat_id": "box-chat-1", "task": "Box task one", "result": "done"}],
            config={"work_dir": str(folder), "max_budget": 7},
        )
        cleanup.callback(daemon.stop)
        forget_machines()
        mach.add_and_introduce("box", daemon.url, "pw-box")
        yield str(folder)


def _box_projects(harness):  # noqa: F811
    """What box's daemon stores, asked through this daemon: its projects and their chats."""
    reply = _request(harness, {"type": "getProjects", "machine": "box"}, "projects")
    assert reply.get("machine") == "box" and "error" not in reply, reply
    return reply


def _wait_for_box_chats(harness, chats):  # noqa: F811
    """Block until box's daemon has exactly *chats* (chat id to project id) in its projects."""
    deadline = time.monotonic() + 30
    while True:
        stored = _box_projects(harness)["chatProjects"]
        if stored == chats:
            return
        assert time.monotonic() < deadline, f"box stores {stored}, not {chats}"
        time.sleep(0.1)


def test_a_project_is_made_on_the_machine_the_strip_shows_and_takes_that_machines_chats(
    browser, harness, box, tmp_path,  # noqa: F811
):
    """New project, with a registered machine in the top strip, makes the project there.

    Its panel names the machine and shows that machine's settings as the
    defaults; that machine's daemon stores the project and this one does
    not.  The Chats list names the machine under the project's name, set as
    the line under a chat's title, and a chat of that machine is dragged
    into the project and out of it, which that machine stores.  Once the
    project has a folder of its own, the strip of a chat in it is locked
    on that folder.
    """
    context, page = _open_page(browser, harness, viewport={"width": 1400, "height": 900})
    try:
        errors: list[object] = []
        page.on("pageerror", functools.partial(errors.append))
        pick_in_strip(page, "chat-machine", "box")
        _open_projects(page)
        page.click(".projects-new-btn")
        # box's settings come with its answer: its default folder and its budget.
        page.wait_for_function(
            f"folder => document.querySelector('{_NEW} .project-workdir').dataset.value === folder",
            arg=box,
        )
        assert page.eval_on_selector(_NEW, _PANEL_MACHINE_JS) == {
            "machine": "box", "line": "box", "overTheName": True, "budget": "7",
        }
        page.fill(f"{_NEW} .project-name", "On box")
        page.click(f"{_NEW} .project-save")
        page.wait_for_function(_NO_CONTENT_TAB_JS)
        page.wait_for_function(_BLEND_OVER_JS)

        # box stores the project, with no setting of its own: its defaults stay box's.
        (stored,) = _box_projects(harness)["projects"]
        assert stored["name"] == "On box"
        assert not {"max_budget", "default_work_dir", "default_model"} & stored["settings"].keys()
        assert "On box" not in [project["name"] for project in _stored_projects(harness)]

        # The Chats list: the machine under the project's name, as under a chat's title.
        panel = page.locator(f'#history-list .history-project[data-project-id="{stored["id"]}"]')
        expect(panel).to_have_attribute("data-machine", "box")
        listed = panel.evaluate(_LISTED_MACHINE_JS)
        assert 0 <= listed.pop("under") <= 4, "the line lies right under the name"
        assert abs(listed.pop("left")) <= 1, "from the name's left edge"
        assert listed == {"text": "box", "inside": True, "asUnderAChat": True, "menuEnds": "box"}

        # The chat of box into the project, and out of it by the bar under the list.
        chat = page.locator(
            '#history-list .history-chat-group[data-chat-id="box-chat-1"] > .history-chat-header'
        )
        _drag(page, chat, panel.locator(":scope > .history-project-header"), panel)
        _wait_for_box_chats(harness, {"box-chat-1": stored["id"]})
        panel.locator(".history-project-collapse").click()
        bar = page.locator(".history-drop-bar")
        _drag(page, chat, bar, bar)
        _wait_for_box_chats(harness, {})
        expect(panel.locator(".history-chat-group")).to_have_count(0)

        # Another connection gives the project a folder of its own: the chat on screen,
        # put in the project, runs there, and the strip's folder is locked on it.
        train = tmp_path / "box-train"
        train.mkdir()
        project = {**stored, "settings": {"default_work_dir": str(train)}}
        change = {"project": project, "changed": ["settings.default_work_dir"]}
        _request(harness, {"type": "saveProject", "machine": "box", **change}, "projectSaved")
        pick_in_strip(page, "chat-project", stored["id"])
        page.wait_for_function(_STRIP_LOCKED_ON_JS, arg=str(train))
        assert not errors, errors
    finally:
        context.close()
