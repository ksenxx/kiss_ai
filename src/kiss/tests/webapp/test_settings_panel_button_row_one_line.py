# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Integration test: the settings action buttons sit on one line.

Regression: the settings action buttons once lacked
``white-space: nowrap`` and could shrink until multi-word labels wrapped
onto a second line, making the row 46px tall with ragged, half-height
neighbours.  The current row contains "Tips", "Update", "Reset Server",
and "Update Models" (Git Commit moved to the composer's "..." menu).

The fix has two halves, both exercised here:

* ``remote-codex.css`` widens ``--settings-panel-w`` past the one-line
  requirement, so on desktop the row fits without wrapping at all.
* ``main.css`` marks the buttons ``white-space: nowrap; flex: 0 0 auto``
  and lets ``.config-update-row`` ``flex-wrap``, so a label can never
  break mid-text — a too-narrow panel (a phone's, as wide as its
  window) pushes whole buttons onto the next line instead.

The same rendering checks that a checkbox sits on the first line of its
label, however many lines the label wraps to.

Everything is measured in a real headless Chromium against the real
``media/main.css``, the real ``media/remote-codex.css`` and the real
``<div id="settings-panel" …>`` markup from ``media/chat.html``, laid
out as a row of ``#app`` the way the remote page lays it out, under the
same ``--theme-*`` variables that ``web_server._build_html()`` injects
into the remote page.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from playwright.sync_api import ViewportSize, sync_playwright

_MEDIA_DIR = (
    Path(__file__).resolve().parents[3] / "kiss" / "webapp" / "media"
)
_MAIN_CSS = _MEDIA_DIR / "main.css"
_REMOTE_CSS = _MEDIA_DIR / "remote-codex.css"
_HTML = _MEDIA_DIR / "chat.html"

#: Ids of the four buttons of ``.config-update-row``, in DOM order.
_BUTTON_IDS = (
    "tips-btn",
    "cfg-update-btn",
    "cfg-server-reset-btn",
    "cfg-update-models-btn",
)

#: Desktop mode only applies at >= 900px wide (see remote-codex.css).
_DESKTOP_VIEWPORT = ViewportSize(width=1440, height=900)

#: A phone, where the settings panel is as wide as the window.
_PHONE_VIEWPORT = ViewportSize(width=390, height=844)

#: That phone zoomed in to 250%: the checkbox labels, one line each on
#: the phone itself, run to several lines.
_ZOOMED_PHONE_VIEWPORT = ViewportSize(width=156, height=338)


def _extract_settings_panel_markup() -> str:
    """Return the literal ``<div id="settings-panel" …>…</div>`` block.

    Balances ``<div>`` / ``</div>`` pairs in the shipped ``chat.html``
    from the panel's opening tag to its matching close tag so the test
    lays out the very same DOM the user sees.
    """
    src = _HTML.read_text(encoding="utf-8")
    match = re.search(r'<div id="settings-panel"[^>]*>', src)
    assert match, "settings-panel div not found in chat.html"
    start = match.start()
    i = match.end()
    depth = 1
    div_open = re.compile(r"<div\b", re.IGNORECASE)
    div_close = re.compile(r"</div>", re.IGNORECASE)
    while depth > 0:
        nxt_open = div_open.search(src, i)
        nxt_close = div_close.search(src, i)
        assert nxt_close, "unbalanced <div> for settings-panel"
        if nxt_open and nxt_open.start() < nxt_close.start():
            depth += 1
            i = nxt_open.end()
        else:
            depth -= 1
            i = nxt_close.end()
    return src[start:i].replace("{{VERSION_SUFFIX}}", "")


def _build_remote_page(body_class: str = "remote-chat remote-desktop") -> str:
    """Build the standalone remote page that renders the settings panel.

    Inlines both real stylesheets in load order, puts *body_class* on
    ``<body>`` exactly like the remote webapp does
    (``remote-chat remote-desktop`` for the docked desktop layout,
    plain ``remote-chat`` for a phone), and re-declares
    the ``--theme-*`` variables (notably the 16px base font that all
    ``rem`` sizes derive from) with the same values
    ``web_server._build_html()`` injects.  The panel is a child of
    ``#app``, as in ``chat.html``: a row of the chat pane.  No
    JavaScript beyond opening the panel, so the measurements isolate
    layout from runtime behaviour.

    Args:
        body_class: Class attribute for ``<body>``.

    Returns:
        The complete HTML string.
    """
    panel = _extract_settings_panel_markup()
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <style>
    :root {{
      --theme-font-size: 16px;
      --theme-font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI',
        Roboto, 'Helvetica Neue', Arial, sans-serif;
      --theme-editor-background: #1e1e1e;
      --theme-editor-foreground: #cccccc;
      --theme-input-background: #3c3c3c;
      --theme-input-foreground: #cccccc;
      --theme-input-border: #3c3c3c;
      --theme-sideBar-background: #252526;
      --theme-panel-border: #80808059;
      --theme-descriptionForeground: #8b8b8b;
      --theme-textLink-foreground: #3794ff;
    }}
    html, body {{ height: 100%; margin: 0; padding: 0; }}
  </style>
  <style>{_MAIN_CSS.read_text(encoding="utf-8")}</style>
  <style>{_REMOTE_CSS.read_text(encoding="utf-8")}</style>
  <title>settings action row layout test</title>
</head>
<body class="{body_class}">
  <div id="app">
  {panel}
  </div>
  <script>
    document.getElementById('settings-panel').classList.add('open');
  </script>
</body>
</html>
"""


_MEASURE_JS = """
(ids) => {
  const panel = document.getElementById('settings-panel');
  const panelStyle = getComputedStyle(panel);
  const panelRect = panel.getBoundingClientRect();
  const rowRect = document
    .getElementById(ids[0])
    .closest('.config-update-row')
    .getBoundingClientRect();
  const buttons = ids.map((id) => {
    const el = document.getElementById(id);
    const label = el.querySelector('span');
    const style = getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    return {
      id: id,
      text: label.textContent.trim(),
      top: Math.round(rect.top),
      right: rect.right,
      height: rect.height,
      whiteSpace: style.whiteSpace,
      // A label that fits on one line reports the same scroll and
      // client width; a wrapped one is taller than one line box.
      labelScrollWidth: label.scrollWidth,
      labelClientWidth: label.clientWidth,
      labelHeight: label.getBoundingClientRect().height,
      labelLineHeight: parseFloat(getComputedStyle(label).lineHeight) ||
        label.getBoundingClientRect().height,
    };
  });
  return {
    panelWidth: panelRect.width,
    panelContentRight: panelRect.right - parseFloat(panelStyle.paddingRight),
    // The column the form is laid out in ends where its rows end.
    columnRight: rowRect.right,
    rowHeight: rowRect.height,
    buttons: buttons,
    // Per checkbox on show: the lines its label runs to, and how far the
    // box's centre is from the centre of the label's first line.
    checkboxes: Array.from(panel.querySelectorAll('.config-checkbox'))
      .filter((label) => label.offsetParent)
      .map((label) => {
        const walker = document.createTreeWalker(label, NodeFilter.SHOW_TEXT);
        let text = walker.nextNode();
        while (!text.textContent.trim()) text = walker.nextNode();
        const range = document.createRange();
        range.selectNodeContents(text);
        const lines = Array.from(range.getClientRects());
        const box = label.querySelector('input').getBoundingClientRect();
        return {
          lines: new Set(lines.map((r) => Math.round(r.top))).size,
          offCentre: box.top + box.height / 2 - (lines[0].top + lines[0].height / 2),
        };
      }),
  };
}
"""


def _measure_action_row(viewport: ViewportSize, body_class: str) -> dict:
    """Lay the settings panel out in Chromium and measure its action row.

    Args:
        viewport: Size of the browser viewport to render at.
        body_class: Class attribute for ``<body>``, which selects the
            desktop or the mobile layout.

    Returns:
        The panel geometry plus a per-button record for each of the
        action buttons (see ``_MEASURE_JS``).
    """
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            context = browser.new_context(viewport=viewport)
            page = context.new_page()
            page.set_content(_build_remote_page(body_class), wait_until="load")
            page.wait_for_selector("#cfg-server-reset-btn")
            result = page.evaluate(_MEASURE_JS, list(_BUTTON_IDS))
            context.close()
        finally:
            browser.close()
    assert isinstance(result, dict)
    return result


@pytest.fixture(scope="module")
def _measurements():
    """Measure the action row in the settings panel of the desktop page."""
    return _measure_action_row(_DESKTOP_VIEWPORT, "remote-chat remote-desktop")


@pytest.fixture(scope="module")
def _phone_measurements():
    """Measure the action row in the settings panel of a phone, as wide as its window."""
    return _measure_action_row(_PHONE_VIEWPORT, "remote-chat")


def test_all_action_buttons_share_one_line(_measurements) -> None:
    """Tips / Update / Reset Server / Update Models share a row.

    Every button's top edge has to land at the same y; a wrapped row
    would push the later buttons down.
    """
    tops = {b["id"]: b["top"] for b in _measurements["buttons"]}
    assert len(set(tops.values())) == 1, (
        "The settings action buttons are not on the same line — top "
        f"edges: {tops}.  Panel width is "
        f"{_measurements['panelWidth']}px; widen --settings-panel-w."
    )


def test_action_button_labels_do_not_wrap(_measurements) -> None:
    """No button label may break onto a second line.

    Checks both the declared ``white-space`` and the rendered geometry:
    a wrapped label overflows its box horizontally and grows past a
    single line box vertically.
    """
    for button in _measurements["buttons"]:
        assert button["whiteSpace"] == "nowrap", (
            f"{button['text']!r} allows wrapping "
            f"(white-space: {button['whiteSpace']}) — its label can "
            "break mid-text when the panel is narrow."
        )
        assert button["labelScrollWidth"] <= button["labelClientWidth"], (
            f"{button['text']!r} is squeezed: label needs "
            f"{button['labelScrollWidth']}px but only has "
            f"{button['labelClientWidth']}px."
        )
        assert button["labelHeight"] <= button["labelLineHeight"] * 1.5, (
            f"{button['text']!r} wrapped onto a second line: label is "
            f"{button['labelHeight']}px tall for a "
            f"{button['labelLineHeight']}px line box."
        )


def test_action_row_fits_inside_the_desktop_form(_measurements) -> None:
    """The row must fit the column of the form, not overflow it.

    Guards the other half of the fix: ``--settings-panel-w`` has to be
    wide enough that nowrap buttons stay inside the column the settings
    are laid out in, which itself ends inside the panel's 16px padding,
    instead of spilling past its edge.
    """
    last = _measurements["buttons"][-1]
    assert last["right"] <= _measurements["columnRight"] + 0.5, (
        f"{last['text']!r} ends at x={last['right']:.1f} but the "
        f"form's column ends at "
        f"x={_measurements['columnRight']:.1f} — the button row "
        "overflows the settings form."
    )
    assert _measurements["columnRight"] <= _measurements["panelContentRight"] + 0.5, (
        f"the form's column ends at x={_measurements['columnRight']:.1f}, past "
        f"the panel's content box at x={_measurements['panelContentRight']:.1f}."
    )


def test_action_row_is_a_single_button_tall(_measurements) -> None:
    """The row must be exactly one uniform button tall.

    With wrapped labels the row grew to 46px and its buttons ended up
    ragged (30px for the one-word labels, 46px for the two-word ones),
    so this checks both that the buttons agree on a height and that the
    row is no taller than one of them.
    """
    heights = {b["text"]: b["height"] for b in _measurements["buttons"]}
    shortest = min(heights.values())
    assert max(heights.values()) == pytest.approx(shortest, abs=0.5), (
        f"The action buttons have ragged heights {heights} — the taller "
        "ones are two text lines tall."
    )
    assert _measurements["rowHeight"] == pytest.approx(shortest, abs=0.5), (
        f"The action row is {_measurements['rowHeight']}px tall but a "
        f"single-line button is {shortest}px — the row spans more than "
        "one line."
    )


def test_narrow_sheet_keeps_buttons_inside_and_labels_unwrapped(
    _phone_measurements,
) -> None:
    """On a phone, labels stay intact and every button remains contained.

    ``main.css`` lays the panel out on a phone and on the desktop
    alike.  Depending on available font metrics, ``flex-wrap`` may
    keep the three buttons on one row or move whole buttons to another;
    it must never wrap inside a label or overflow the panel.
    """
    buttons = _phone_measurements["buttons"]
    for button in buttons:
        assert button["labelScrollWidth"] <= button["labelClientWidth"], (
            f"{button['text']!r} is squeezed on a narrow sheet: label "
            f"needs {button['labelScrollWidth']}px but has "
            f"{button['labelClientWidth']}px — it wrapped mid-text "
            "instead of moving to the next line."
        )
        assert button["labelHeight"] <= button["labelLineHeight"] * 1.5, (
            f"{button['text']!r} wrapped onto a second text line on a "
            f"narrow sheet: label is {button['labelHeight']}px tall for "
            f"a {button['labelLineHeight']}px line box."
        )
        assert button["right"] <= _phone_measurements["panelContentRight"] + 0.5, (
            f"{button['text']!r} ends at x={button['right']:.1f}, past "
            "the sheet's content box at "
            f"x={_phone_measurements['panelContentRight']:.1f} — nowrap "
            "buttons must wrap, not overflow."
        )


def test_checkboxes_sit_on_the_first_line_of_their_labels() -> None:
    """A checkbox is centred on the first line of its label, not on the
    whole paragraph: on a zoomed-in phone, where a label runs to
    several lines, its box is level with the label's first words, as
    the box of a one-line label is."""
    boxes = _measure_action_row(_ZOOMED_PHONE_VIEWPORT, "remote-chat")["checkboxes"]
    assert max(box["lines"] for box in boxes) >= 3, (
        f"no label wraps, so nothing is exercised: {boxes}"
    )
    for box in boxes:
        assert abs(box["offCentre"]) <= 1.5, (
            f"a checkbox sits {box['offCentre']:.1f}px off the first line "
            f"of its label: {boxes}"
        )
