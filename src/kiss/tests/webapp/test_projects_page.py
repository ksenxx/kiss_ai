# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""E2E tests of the Projects page in a real browser (``media/projects.js``).

* A new project that is saved, or cancelled, closes the Projects tab and
  takes the content window off the screen; the chat header then offers the
  saved project after ``Default``, the choice of a chat in no project.
* The pin of a project's panel looks like the pin of a project's page in
  Claude Code Desktop: a 28px ghost icon button with an 8px corner, no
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

Real ``RemoteAccessServer`` + headless Chromium; the projects are stored
by the daemon.  ``test/projectsPage.test.js`` covers the page's logic.
"""

from __future__ import annotations

import functools
import json
import sys
import time

from kiss.core.config import DEFAULT_CONFIG
from kiss.server.commands import _PROJECTS_PUBLISH_LOCK, _CommandsMixin
from kiss.tests.conftest import goto_retrying_network_change, mark_version_seen
from kiss.tests.server.test_explorer_scm_commands import (
    _request,
    harness,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_phone_machine_dropdown import _IPHONE_UA
from kiss.tests.webapp.test_workspace_sections import (
    browser,  # noqa: F401  (module fixture used by param name)
)

_NEW = ".projects-new-slot .project-panel"
_NO_CONTENT_TAB_JS = "() => !window._testApi.openTabs().some(t => t.isContentTab)"
_PANE_OPEN_JS = "() => document.body.classList.contains('content-pane-open')"
_HEADER_PROJECTS_JS = """() => ({
  hidden: document.getElementById('chat-project-wrap').hidden,
  options: Array.from(document.getElementById('chat-project').options, o => o.textContent),
  label: document.querySelector('#chat-project-wrap .chat-header-select-label').textContent,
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
    """Keep in *answers* the frame *payload* of the daemon that answers a page's ``getProjects``.

    That answer alone names the chats' projects; the ``projects`` event of a change does not.
    """
    try:
        frame = json.loads(payload)
    except ValueError:
        return
    if isinstance(frame, dict) and frame.get("type") == "projects" and "chatProjects" in frame:
        answers.append(frame)


def _watch_socket(answers, socket):
    """Note in *answers* the daemon's answers to ``getProjects`` over *socket*, a page's."""
    socket.on("framereceived", functools.partial(_note_projects_answer, answers))


def _open_page(browser, harness, **context_options):  # noqa: F811
    """A page of the daemon that has the answers to what it asks on its own; ``(context, page)``.

    A page that connects sends ``ready`` and then ``getProjects``, and is on
    screen before the daemon, which handles the commands of a connection one
    after another, has got to them.  A test that went on from there would be
    ahead of the page's own traffic: ``getProjects`` takes the lock a project
    is stored under, so with a test holding that lock to keep a create on its
    way it would wait for the lock, and the page's ``saveProject`` behind it
    would not reach the daemon.
    """
    context = browser.new_context(ignore_https_errors=True, **context_options)
    mark_version_seen(context)
    # A phone's one-time swipe hint, a toast over the sidebar, was read before.
    context.add_init_script("localStorage.setItem('kiss-swipe-hint-dismissed', '1')")
    page = context.new_page()
    answers: list[dict] = []
    page.on("websocket", functools.partial(_watch_socket, answers))
    goto_retrying_network_change(page, harness.base_url + "/")
    page.wait_for_selector("#task-input", state="visible", timeout=30000)
    page.wait_for_function("() => !!(window._testApi && window._testApi.getActiveTabId())")
    deadline = time.monotonic() + 30
    while not answers:
        assert time.monotonic() < deadline, "the daemon did not answer the page's getProjects"
        page.wait_for_timeout(25)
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


def _open_projects(page):
    """Press the sidebar's Projects row; a phone's sidebar, a swipe away, is slid in first."""
    row = page.locator("#projects-row")
    if not row.is_visible():
        page.evaluate("() => document.getElementById('sidebar').classList.add('open')")
    row.click()
    page.wait_for_selector(".projects-tab-view .projects-new-btn", state="visible")


def _save_new_project(page, name):
    """Create project *name* through the New project panel; the page closes on the answer."""
    _open_projects(page)
    page.click(".projects-new-btn")
    page.fill(f"{_NEW} .project-name", name)
    page.click(f"{_NEW} .project-save")
    page.wait_for_function(_NO_CONTENT_TAB_JS)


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

    The sheet is what is looked at: its button, two swipes away on a
    phone, is pressed by the page.
    """
    page.evaluate("() => document.getElementById('settings-btn').click()")
    page.wait_for_selector("#settings-panel.open .config-defaults-row", state="visible")
    page.wait_for_function("() => !!document.getElementById('cfg-default-work-dir').dataset.value")


def _assert_form_layout(page, form, toggle_lines):
    """The settings form *form* is laid out as every settings form is.

    Its max budget, default model and default working directory stand in
    one row, the last two one widget at one width; its check boxes stand
    two to a row, *toggle_lines* naming how many each line holds; and the
    list of either button opens under the button, inside that row and on
    the screen.
    """
    layout = page.eval_on_selector(form, _FORM_LAYOUT_JS)
    row = layout["row"]
    budget, model, folder = layout["controls"]
    bottoms = [control["bottom"] for control in layout["controls"]]
    assert max(bottoms) - min(bottoms) <= 1, "the three boxes stand on one line"
    assert row["left"] <= budget["left"] and budget["right"] <= model["left"]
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
    browser, harness,  # noqa: F811
):
    """Cancel and Save of a new project both leave the chat alone on screen."""
    context, page = _open_page(browser, harness, viewport={"width": 1400, "height": 900})
    try:
        assert page.evaluate("() => document.body.classList.contains('remote-desktop')")
        before = page.evaluate(_HEADER_PROJECTS_JS)["options"]

        _open_projects(page)
        assert page.evaluate(_PANE_OPEN_JS), "the page opens in the content window"
        page.click(".projects-new-btn")
        # The button gives way to the panel it opened; the page opened next
        # (_open_projects waits for the button) shows it again.
        assert page.is_visible(f"{_NEW} .project-name")
        assert not page.is_visible(".projects-new-btn")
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
        _pick_folder(page, f"{_NEW} .project-workdir", str(harness.plain_dir))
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
            "size": [28, 28], "icon": [20, 20], "radius": "8px", "border": "0px",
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
    """On a phone a touch just outside the 28px drawing still presses the pin."""
    context, page = _open_page(
        browser, harness, viewport={"width": 393, "height": 852}, device_scale_factor=3,
        is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    try:
        _open_projects(page)
        page.click(".projects-new-btn")
        pin = page.locator(f"{_NEW} .project-pin-btn")
        pin.scroll_into_view_if_needed()
        assert pin.evaluate(_PIN_LOOK_JS)["size"] == [28, 28], "the drawing keeps its size"
        assert pin.evaluate(_NEAR_MISS_JS)
    finally:
        context.close()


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
    _save_settings(harness, max_budget=25, compaction=True)
    context, page = _open_page(browser, harness, viewport={"width": 1400, "height": 900})
    try:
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
    finally:
        _save_settings(harness, max_budget=before["max_budget"], compaction=before["compaction"])
        context.close()


def test_a_project_given_the_folder_of_the_settings_sheet_stores_none(
    browser, harness,  # noqa: F811
):
    """A project's folder is stored while it is another than the Settings sheet's default."""
    context, page = _open_page(browser, harness, viewport={"width": 1400, "height": 900})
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

        own = str(harness.plain_dir)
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
    """The Settings sheet and a project's panel, on a desktop and on a phone."""
    phone = dict(
        viewport={"width": 393, "height": 852}, device_scale_factor=3,
        is_mobile=True, has_touch=True, user_agent=_IPHONE_UA,
    )
    for options in ({"viewport": {"width": 1400, "height": 900}}, phone):
        context, page = _open_page(browser, harness, **options)
        try:
            # A project's form holds seven check boxes; the Settings
            # sheet five of them: its two sound switches stand with the
            # sounds they play, in its Sounds sub panel.
            _open_settings(page)
            _assert_form_layout(page, "#settings-panel", [2, 2, 1])
            page.click("#settings-panel-close")
            page.wait_for_selector("#settings-panel .config-defaults-row", state="hidden")
            _open_projects(page)
            page.click(".projects-new-btn")
            page.locator(f"{_NEW} .config-toggles").scroll_into_view_if_needed()
            _assert_form_layout(page, _NEW, [2, 2, 2, 1])
        finally:
            context.close()
