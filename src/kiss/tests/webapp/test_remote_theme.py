# ruff: noqa: F811  (module fixtures imported from other test modules)
"""The remote webapp paints with Claude Code Desktop's dark / light
palette and the Claude apps' fallback font stacks only.

``web_server.py`` inlines the two palettes as ``--theme-*`` variables
(dark on ``:root``, light on ``html.light-theme,
body.remote-chat.light-theme``) together with the font stacks;
``media/remote-codex.css`` maps every semantic colour name onto
those variables, with the dark palette's value as the fallback; the
code blocks take ``highlight-dark.css`` / ``highlight-light.css``
(the app's five syntax hues) instead of GitHub's themes.

The built-page tests check what the server sends; the live test serves
the page through the production ``RemoteAccessServer`` into a real
Chromium and reads the computed colours and fonts in both themes, the
colour of every highlight.js scope among them, the main.css tokens
<body> re-derives from the swapped palette, and what each element
renders once the dark palette's colour variables are removed.

A press on an appearance button is a view transition (``main.js``
``revealRemoteTheme``, ``main.css`` ``theme-reveal``).  The reveal
tests press the buttons of the real page in the desktop and the phone
profile of ``scripts/ui_smoothness`` and read, frame by frame, what
the page shows: the new look opens over the old one in a circle that
grows from the pressed button, a press during a reveal ends in its own
look, and the look is there at once where it cannot be revealed
(reduced motion, a browser without view transitions or without their
types, a hidden page) and after a press that changes no colour.  A
view transition of the page that is no reveal keeps the browser's
cross-fade.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import sync_playwright

from kiss.server.web_server import (
    _app_shell_urls,
    _brand_css_asset_names,
    _build_html,
    _build_share_page,
)
from kiss.tests.conftest import goto_retrying_network_change
from kiss.tests.webapp.test_chat_smoothness import (
    _harness,
    page_url,  # noqa: F401  (module fixture used by param name)
    playwright,  # noqa: F401  (module fixture used by param name)
)
from kiss.tests.webapp.test_codex_task_panel_style import live_remote_server
from kiss.tests.webapp.test_mobile_swipe_screens import _swipe_left, _wait_screen

# The theme-independent font variables, declared once on :root for both
# themes, so the light block does not repeat them.
FONT_VARS = {"--theme-font-size", "--theme-font-family", "--theme-editor-font-family"}

# highlight.js scope class -> the colour of the matching syntax role:
# the theme's body colour, its five syntax hues (keyword, function /
# type, number, string, comment) and the diff green and red.
DARK_SCOPE_COLOURS = {
    ".hljs-keyword": "#6cb6ff",          # keyword
    ".hljs-title.function_": "#a9b8ff",  # function name
    ".hljs-title.class_": "#a9b8ff",     # type name
    ".hljs-variable": "#e7edf3",         # variable: body colour
    ".hljs-attr": "#e7edf3",             # attribute name: body colour
    ".hljs-number": "#7ee2c8",           # number
    ".hljs-string": "#5fd4e6",           # string
    ".hljs-regexp": "#5fd4e6",           # regular expression
    ".hljs-comment": "#7d8a99",          # comment
    ".hljs-addition": "#4cc38a",         # inserted line
    ".hljs-deletion": "#ff5a5a",         # deleted line
}
LIGHT_SCOPE_COLOURS = {
    ".hljs-keyword": "#1d5fc4",
    ".hljs-title.function_": "#5b4fc4",
    ".hljs-title.class_": "#5b4fc4",
    ".hljs-variable": "#0b0f14",
    ".hljs-attr": "#0b0f14",
    ".hljs-number": "#0f766e",
    ".hljs-string": "#0b7285",
    ".hljs-regexp": "#0b7285",
    ".hljs-comment": "#5d6977",
    ".hljs-addition": "#2d8a4e",
    ".hljs-deletion": "#e5484d",
}


def test_remote_page_inlines_fonts_and_both_palettes() -> None:
    """The built remote page carries the Claude apps' fallback font
    stacks at 13px, the dark palette's ``:root`` block and the light
    block keyed on ``body.remote-chat.light-theme``."""
    page = _build_html()
    assert (
        "--theme-font-family: system-ui, -apple-system, "
        '"Segoe UI", Roboto, Helvetica, Arial, sans-serif;'
    ) in page
    assert (
        "--theme-editor-font-family: ui-monospace, SFMono-Regular, "
        'Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", '
        "monospace;"
    ) in page
    assert "--theme-font-size: 13px;" in page
    # One size variable: nothing reads a separate editor size.
    assert "--theme-editor-font-size" not in page
    assert "html.light-theme,\n    body.remote-chat.light-theme {" in page
    root_pos = page.index(":root {")
    light_pos = page.index("body.remote-chat.light-theme {")
    assert root_pos < light_pos, "the light block must follow :root to win"
    assert page.count("--theme-editor-background: #0b0f14;") == 1
    # The light palette paints an off-white canvas and its
    # full-contrast variant a white one; each block is inlined once.
    assert page.count("--theme-editor-background: #f8fafc;") == 1
    assert page.count("--theme-editor-background: #ffffff;") == 1
    assert page.count("body.remote-chat.light-theme {") == 1
    assert page.count("body.remote-chat.light-theme.high-contrast {") == 1
    assert "highlight-github" not in page
    # Light is the default theme, so the page ships light-themed markup
    # and main.js only has to swap in the dark sheet for dark-savers.
    assert '<body class="remote-chat light-theme">' in page
    assert re.search(r'id="hljs-theme" href="/media/highlight-light\.css\?v=', page)
    assert '"dark": "/media/highlight-dark.css?v=' in page


def test_app_shell_precaches_both_highlight_sheets() -> None:
    """The service worker's app shell includes the light sheet main.js
    swaps in, so the theme toggle works offline too."""
    urls = _app_shell_urls(_brand_css_asset_names())
    assert any(u.startswith("/media/highlight-dark.css?v=") for u in urls)
    assert any(u.startswith("/media/highlight-light.css?v=") for u in urls)
    assert not any("highlight-github" in u for u in urls)


def _rgb(colour: str) -> str:
    """The ``rgb(r, g, b)`` spelling a computed style gives a 6-digit hex *colour*."""
    red, green, blue = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgb({red}, {green}, {blue})"


def test_share_page_inlines_both_highlight_sheets() -> None:
    page = _build_share_page("t", "<div></div>")
    assert ".hljs { color: #e7edf3; }" in page
    assert ".hljs { color: #0b0f14; }" in page
    assert "highlight-github" not in page


_PROBE_JS = """() => {
  const cs = (sel, prop) => getComputedStyle(document.querySelector(sel))[prop];
  return {
    light: document.body.classList.contains('light-theme'),
    bodyBg: cs('body', 'backgroundColor'),
    bodyFg: cs('body', 'color'),
    fontFamily: cs('body', 'fontFamily'),
    fontSize: cs('body', 'fontSize'),
    inputFont: cs('#task-input', 'fontFamily'),
    codeFont: cs('#probe-code', 'fontFamily'),
    preBg: cs('#probe-pre', 'backgroundColor'),
    codeBg: cs('#probe-code', 'backgroundColor'),
    keyword: cs('#probe-code .hljs-keyword', 'color'),
    // The content pane's tab row (desktop split layout) paints nothing
    // of its own: the canvas and its aurora show through it.
    tabBar: cs('#content-tab-bar', 'backgroundColor'),
    composer: cs('#input-container', 'backgroundColor'),
    send: cs('#send-btn', 'backgroundColor'),
    sendFg: cs('#send-btn', 'color'),
    sidebar: cs('#sidebar', 'backgroundColor'),
    link: cs('#probe-link', 'color'),
    // main.css :root tokens <body> re-derives from the swapped palette.
    hover: cs('#probe-hover', 'backgroundColor'),
    hoverStrong: cs('#probe-hover-strong', 'backgroundColor'),
    scopes: Object.fromEntries([...document.querySelectorAll('#probe-code [data-scope]')]
      .map(e => [e.dataset.scope, getComputedStyle(e).color])),
    hljsHref: document.getElementById('hljs-theme').getAttribute('href'),
  };
}"""

# Injects a highlighted code block with one span per highlight.js scope
# of *scopes* (``.hljs-title.function_`` -> class="hljs-title function_").
_INJECT_JS = """(scopes) => {
  document.getElementById('auth-modal').style.display = 'none';
  const out = document.getElementById('output');
  const div = document.createElement('div');
  div.className = 'msg assistant';
  // The production class combination: main.js renders assistant text
  // as .txt and adds .md-body after the Markdown pass.
  div.innerHTML = '<div class="txt md-body"><p><a id="probe-link" href="#">link</a>'
    + '<span id="probe-hover" style="background-color: var(--hover)">h</span>'
    + '<span id="probe-hover-strong" style="background-color: var(--hover-strong)">h</span></p>'
    + '<pre id="probe-pre"><code id="probe-code" class="hljs language-python">'
    + '<span class="hljs-keyword">def</span> f(): <span class="hljs-string">"s"</span> '
    + scopes.map(s => '<span data-scope="' + s + '" class="'
      + s.slice(1).split('.').join(' ') + '">x</span>').join(' ')
    + '</code></pre></div>';
  out.appendChild(div);
  return true;
}"""

# The font stacks web_server.py injects (_FONT_VARS_CSS): the Claude
# apps' fallbacks, the system sans for the UI and the system monospace
# for code.
UI_FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
MONO_FONT = (
    "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "
    '"Liberation Mono", "Courier New", monospace'
)

# True once the theme's colour transitions (the Send button's fill among
# them) have run to their end.
_SETTLED_JS = "!document.getAnimations().some(a => a instanceof CSSTransition)"

# The custom properties the applying rules matching <html> (and not
# <body>) declare, resolved the way the browser resolves them: a token whose
# value under <body> differs from its value on <html> is derived from a
# variable the light theme swaps (``themed``).  <html> never carries
# ``light-theme``, so <body> must re-derive such a token: ``stale``
# lists the ones <body> still inherits with <html>'s dark value.
_REDERIVED_JS = """() => {
  const html = document.documentElement;
  const rules = [];
  const walk = (list) => {
    for (const r of list) {
      if (r.selectorText !== undefined && html.matches(r.selectorText)
          && !document.body.matches(r.selectorText)) rules.push(r);
      // Skip the blocks that do not apply: an @media that does not
      // match (reduced motion...), an @supports whose condition this
      // browser does not meet (one that cannot blur...).
      const off = (r instanceof CSSMediaRule && !matchMedia(r.conditionText).matches)
        || (r instanceof CSSSupportsRule && !CSS.supports(r.conditionText));
      if (r.cssRules && !off) walk(r.cssRules);
    }
  };
  for (const sheet of document.styleSheets) walk(sheet.cssRules);
  const root = getComputedStyle(html);
  const body = getComputedStyle(document.body);
  const probe = document.body.appendChild(document.createElement('div'));
  const themed = [], stale = [];
  for (const r of rules) {
    for (const name of r.style) {
      if (!name.startsWith('--') || name.startsWith('--theme-')) continue;
      probe.style.setProperty(name, r.style.getPropertyValue(name));
      const atRoot = root.getPropertyValue(name);
      if (getComputedStyle(probe).getPropertyValue(name) !== atRoot) {
        themed.push(name);
        if (body.getPropertyValue(name) === atRoot) stale.push(name);
      }
      probe.style.removeProperty(name);
    }
  }
  probe.remove();
  return {themed, stale};
}"""

# Removes the dark palette's colour variables (the fonts stay) from the
# inlined block that paints <html>, or sets each to *sentinel* when one
# is given, and returns the elements of <body> whose colour,
# background, border or outline moved.  Removed in the dark theme,
# nothing may move: every --theme-* fallback literal is the dark value.
# Set to a sentinel in the light theme, nothing may move either: the
# light block declares every colour, so none falls through to <html>.
_FALLBACK_JS = """([fonts, sentinel]) => {
  const palette = [...document.styleSheets].flatMap(s => [...s.cssRules])
    .find(r => r.selectorText !== undefined
      && document.documentElement.matches(r.selectorText)
      && r.style.getPropertyValue('--theme-editor-background'));
  const freeze = document.head.appendChild(document.createElement('style'));
  freeze.textContent = '*, *::before, *::after '
    + '{ transition: none !important; animation: none !important; }';
  const snap = () => [...document.querySelectorAll('body, body *')].map(e => {
    const c = getComputedStyle(e);
    return [e.tagName + '#' + e.id + '.' + e.getAttribute('class'), c.color, c.backgroundColor,
      c.borderTopColor, c.outlineColor];
  });
  const themed = snap();
  const saved = [...palette.style].filter(n => n.startsWith('--theme-') && !fonts.includes(n))
    .map(n => [n, palette.style.getPropertyValue(n)]);
  saved.forEach(([n]) => sentinel === null ? palette.style.removeProperty(n)
    : palette.style.setProperty(n, sentinel));
  const fallback = snap();
  saved.forEach(([n, v]) => palette.style.setProperty(n, v));
  freeze.remove();
  return {
    removed: saved.length,
    moved: themed.map((row, i) => [row, fallback[i]])
      .filter(([a, b]) => a.join() !== b.join()),
  };
}"""


def _font_families(stack: str) -> list[str]:
    """Split a ``font-family`` value into comparable family names.

    Computed styles come back re-serialised by the engine, with the
    quotes normalised.  Comparing the lists of names keeps the test
    about which families are requested, not about how Chromium spells
    them.
    """
    return [name.strip().strip('"') for name in stack.split(",")]


def _glass(colour: str) -> tuple[int, int, int, float]:
    """A computed mix of colours as its palette colour and its share.

    A panel of glass is a palette colour mixed with ``transparent``
    (main.css ``--glass-bg``, ``--glass-raised``), which Chromium
    computes to ``color(srgb r g b / a)`` with channels from 0 to 1;
    a mix of two opaque colours has no ``/ a``.

    Returns:
        The colour's 8-bit red, green and blue, and its alpha (1 for
        an opaque mix).
    """
    red, green, blue, *alpha = (float(n) for n in re.findall(r"\d+(?:\.\d+)?", colour))
    return round(red * 255), round(green * 255), round(blue * 255), alpha[0] if alpha else 1.0


@pytest.mark.timeout(180)
def test_live_remote_page_uses_theme_colours_and_fonts(tmp_path: Path) -> None:
    """Served page + real Chromium: the light palette by default, the
    dark palette after the theme toggle, the injected font stacks
    throughout, and the code block recoloured by the matching highlight
    sheet."""
    with live_remote_server(tmp_path) as port:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--ignore-certificate-errors"])
            try:
                page = browser.new_page(
                    ignore_https_errors=True, viewport={"width": 1400, "height": 900}
                )
                goto_retrying_network_change(page, f"https://127.0.0.1:{port}/", wait_until="load")
                page.wait_for_selector("#output", state="attached")
                page.evaluate(_INJECT_JS, list(DARK_SCOPE_COLOURS))
                # The theme sheet (code block background), the colour
                # transitions of the page's controls (#send-btn's fill among
                # them) and the highlight.js sheet, a separate <link> whose
                # href is swapped per theme (keyword colour), all settle
                # independently: wait for every one of them before probing.
                page.wait_for_function(
                    "() => getComputedStyle(document.getElementById('probe-pre'))"
                    ".backgroundColor === 'rgb(237, 242, 247)' && "
                    "getComputedStyle(document.querySelector('#probe-code .hljs-keyword'))"
                    ".color === 'rgb(29, 95, 196)' && " + _SETTLED_JS,
                    timeout=10000,
                )
                light = page.evaluate(_PROBE_JS)
                rederived = page.evaluate(_REDERIVED_JS)
                light_fallback = page.evaluate(
                    _FALLBACK_JS, [sorted(FONT_VARS), "rgb(1, 2, 3)"]
                )
                page.evaluate("() => document.getElementById('theme-btn').click()")
                page.wait_for_function(
                    "() => getComputedStyle(document.getElementById('probe-pre'))"
                    ".backgroundColor === 'rgb(18, 24, 32)' && "
                    "getComputedStyle(document.getElementById('send-btn'))"
                    ".backgroundColor === 'rgb(77, 159, 255)' && "
                    "getComputedStyle(document.querySelector('#probe-code .hljs-keyword'))"
                    ".color === 'rgb(108, 182, 255)' && " + _SETTLED_JS,
                    timeout=10000,
                )
                dark = page.evaluate(_PROBE_JS)
                fallback = page.evaluate(_FALLBACK_JS, [sorted(FONT_VARS), None])
                page.evaluate("() => document.getElementById('theme-btn').click()")
                page.wait_for_function(
                    "() => document.body.classList.contains('light-theme') && "
                    "getComputedStyle(document.getElementById('send-btn'))"
                    ".backgroundColor === 'rgb(31, 111, 229)' && "
                    "getComputedStyle(document.querySelector('#probe-code .hljs-keyword'))"
                    ".color === 'rgb(29, 95, 196)' && " + _SETTLED_JS,
                    timeout=10000,
                )
                back = page.evaluate(_PROBE_JS)
            finally:
                browser.close()

    # The dark palette: editor.background #0b0f14, editor.foreground
    # #e7edf3, editorGroupHeader.tabsBackground #0b0f14, input.background
    # #1a212b, button.background #4d9fff with button.foreground #0b0f14,
    # sideBar.background #121820, textLink.foreground #4d9fff, keyword
    # token #6cb6ff, textCodeBlock.background #121820.  The tab row is
    # clear over the canvas, the composer is the input colour as raised
    # glass (90%) and the side bar its own colour as glass (72%).
    assert dark["light"] is False, dark
    assert dark["bodyBg"] == "rgb(11, 15, 20)", dark
    assert dark["bodyFg"] == "rgb(231, 237, 243)", dark
    assert dark["tabBar"] == "rgba(0, 0, 0, 0)", dark
    assert _glass(dark["composer"]) == (26, 33, 43, 0.9), dark
    assert dark["send"] == "rgb(77, 159, 255)", dark
    assert dark["sendFg"] == "rgb(11, 15, 20)", dark
    assert _glass(dark["sidebar"]) == (18, 24, 32, 0.72), dark
    assert dark["link"] == "rgb(77, 159, 255)", dark
    # list.hoverBackground #ffffff13, toolbar.hoverBackground #ffffff1a.
    assert dark["hover"] == "rgba(255, 255, 255, 0.075)", dark
    assert dark["hoverStrong"] == "rgba(255, 255, 255, 0.1)", dark
    assert dark["keyword"] == "rgb(108, 182, 255)", dark
    assert dark["preBg"] == "rgb(18, 24, 32)", dark
    assert "highlight-dark.css?v=" in dark["hljsHref"], dark
    assert dark["scopes"] == {
        scope: _rgb(colour) for scope, colour in DARK_SCOPE_COLOURS.items()
    }, dark

    # The light palette: #f8fafc / #0b0f14, tabs #f8fafc, input #ffffff,
    # button #1f6fe5 with #ffffff, sideBar #f1f5f9, link #1f6fe5 with a
    # fifth of the text colour mixed in (main.css: the palette's blue is
    # under 4.5:1 on a tinted ground), keyword #1d5fc4, code block #edf2f7.
    assert light["light"] is True, light
    assert light["bodyBg"] == "rgb(248, 250, 252)", light
    assert light["bodyFg"] == "rgb(11, 15, 20)", light
    assert light["tabBar"] == "rgba(0, 0, 0, 0)", light
    assert _glass(light["composer"]) == (255, 255, 255, 0.9), light
    assert light["send"] == "rgb(31, 111, 229)", light
    assert light["sendFg"] == "rgb(255, 255, 255)", light
    assert _glass(light["sidebar"]) == (241, 245, 249, 0.72), light
    assert _glass(light["link"]) == (27, 92, 187, 1.0), light
    # The re-derived hover tokens: #0b0f140d and #0b0f140f.
    assert light["hover"] == "rgba(11, 15, 20, 0.05)", light
    assert light["hoverStrong"] == "rgba(11, 15, 20, 0.06)", light
    assert light["keyword"] == "rgb(29, 95, 196)", light
    assert light["preBg"] == "rgb(237, 242, 247)", light
    assert "highlight-light.css?v=" in light["hljsHref"], light
    assert light["scopes"] == {
        scope: _rgb(colour) for scope, colour in LIGHT_SCOPE_COLOURS.items()
    }, light

    # The Markdown <pre> paints the code block's surface; the highlighted
    # <code> inside it adds no background of its own in either theme.
    assert dark["codeBg"] == light["codeBg"] == "rgba(0, 0, 0, 0)", (dark, light)

    # Fonts do not depend on the theme: the system sans stack at 13px
    # for the UI and the composer, the system monospace stack for code.
    for probe in (dark, light):
        assert _font_families(probe["fontFamily"]) == _font_families(UI_FONT), probe
        assert _font_families(probe["inputFont"]) == _font_families(UI_FONT), probe
        assert probe["fontSize"] == "13px", probe
        assert _font_families(probe["codeFont"]) == _font_families(MONO_FONT), probe

    # Every main.css :root token derived from a swapped variable (the
    # content-tab menu's --hover among them) is re-derived on <body>.
    assert {"--hover", "--hover-strong"} <= set(rederived["themed"]), rederived
    assert rederived["stale"] == [], rederived
    # The dark fallbacks equal the dark palette on every element, and
    # the light block overrides every colour the dark palette sets.
    assert fallback["removed"] == light_fallback["removed"] >= 59, (fallback, light_fallback)
    assert fallback["moved"] == [], fallback["moved"][:10]
    assert light_fallback["moved"] == [], light_fallback["moved"][:10]

    # Toggling back restores the light palette exactly.
    assert back["light"] is True, back
    assert back["bodyBg"] == light["bodyBg"], back
    assert back["send"] == light["send"], back
    assert back["hljsHref"] == light["hljsHref"], back


# The appearance buttons of the strip under the right panel (a phone:
# under its Info card) and the dark palette's canvas.
THEME, CONTRAST, AUTO = "#theme-btn", "#contrast-btn", "#theme-auto-btn"
DARK_CANVAS = "rgb(11, 15, 20)"

# Note from now on, after every frame and at the end of every press on
# an appearance button (this listener runs after the page's own, in
# the task of the press), how the page looks and what view transition
# runs on it.
WATCH_APPEARANCE_JS = """() => {
  const root = document.documentElement;
  const seen = window.__appearance = {frames: [], presses: []};
  const look = () => {
    const parts = document.getAnimations().filter(
      animation => String(animation.effect?.pseudoElement).startsWith('::view-transition'));
    const reveal = parts.find(part => part.effect.pseudoElement === '::view-transition-old(root)');
    const keyframes = reveal ? reveal.effect.getKeyframes() : [];
    const old = getComputedStyle(root, '::view-transition-old(root)');
    const group = getComputedStyle(root, '::view-transition-group(root)');
    // The hole in the old picture, written as the circle it is: the shape goes to the
    // hole's left end ("move to") and round it in two arcs "of" its radius.
    const circle = shape => {
      const [, left, y, radius] = shape.match(/move to (\\S+)px (\\S+)px, arc by .* of (\\S+)px/);
      return `circle(${radius}px at ${Number(left) + Number(radius)}px ${y}px)`;
    };
    return {
      palette: (document.body.classList.contains('light-theme') ? 'light' : 'dark')
        + (document.body.classList.contains('high-contrast') ? ' high' : ''),
      auto: document.getElementById('theme-auto-btn').getAttribute('aria-pressed'),
      tint: document.querySelector('meta[name="theme-color"]').content,
      code: document.getElementById('hljs-theme').href.match(/highlight-(\\w+)/)[1],
      runs: root.matches(':active-view-transition'),
      parts: parts.length,
      reveal: reveal ? {
        lasts: reveal.effect.getComputedTiming().endTime,
        easing: keyframes[0].easing,
        from: circle(keyframes[0].clipPath),
        to: circle(keyframes[keyframes.length - 1].clipPath),
        now: circle(old.clipPath),
        still: [group.animationName, old.mixBlendMode, root.matches(':active-view-transition')
          && getComputedStyle(root).viewTransitionName],
      } : null,
    };
  };
  for (const button of document.querySelectorAll('#theme-btn, #contrast-btn, #theme-auto-btn')) {
    button.addEventListener(
      'click', () => seen.presses.push({frame: seen.frames.length, ...look()}));
  }
  const tick = () => { seen.frames.push(look()); requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}"""

# True once press number `count` is over: the two frames after it were
# noted and no view transition runs.
SETTLED_PRESS_JS = """count => {
  const {frames, presses} = window.__appearance;
  return presses.length === count && frames.length > presses[count - 1].frame + 1
    && !frames[frames.length - 1].runs;
}"""

# What a browser that cannot reveal the new look is without.
LACKS = {
    "view transitions": "() => delete Document.prototype.startViewTransition",
    "view transition types": "() => delete window.ViewTransitionTypeSet",
}

# Run a view transition that is no reveal (it has no type), as another
# part of the page may; return the animations the browser gives the
# old and the new picture of the page.
OTHER_TRANSITION_JS = """async () => {
  const transition = document.startViewTransition(() => {});
  await transition.ready;
  const names = ['old', 'new'].map(side => getComputedStyle(
    document.documentElement, `::view-transition-${side}(root)`).animationName);
  transition.skipTransition();
  await transition.finished;
  return names;
}"""

# The motion tokens of main.css as the page computes them, and the window's size.
TOKENS_JS = """() => {
  const tokens = getComputedStyle(document.documentElement);
  return {
    slide: parseFloat(tokens.getPropertyValue('--dur-slide')) * 1000,
    ease: tokens.getPropertyValue('--ease').trim(),
    width: innerWidth,
    height: innerHeight,
  };
}"""


# The element that has the keyboard, what the composer holds, the part of that which is
# selected, and whether a view transition runs.
COMPOSER_JS = """() => {
  const field = document.getElementById('task-input');
  return [
    document.activeElement.id,
    field.value,
    field.value.slice(field.selectionStart, field.selectionEnd),
    document.documentElement.matches(':active-view-transition'),
  ];
}"""


def _circle(clip: str) -> tuple[float, ...]:
    """Return the radius and the centre (x, y) of a ``circle(R at X Y)`` clip path, in px."""
    return tuple(float(number) for number in re.findall(r"\d+(?:\.\d+)?", clip))


def _watch_the_buttons(session: Any) -> None:
    """Bring the appearance buttons on screen (a phone: its Info card) and start the watch."""
    if session.touch:
        # Lift at rest: otherwise headless Chromium on Windows takes the
        # first tap on the button to stop the fling instead of clicking.
        _swipe_left(session.cdp, rest=True)
        _wait_screen(session.page, "info")
    # Playwright's own check that a press would reach the button, without the press.
    session.page.click(THEME, trial=True)
    session.page.evaluate(WATCH_APPEARANCE_JS)


def _settled(session: Any, presses: int) -> dict[str, Any]:
    """Wait until press number *presses* is over; return what the watch noted so far."""
    session.page.wait_for_function(SETTLED_PRESS_JS, arg=presses)
    return cast(dict[str, Any], session.page.evaluate("() => window.__appearance"))


def _press(session: Any, button: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Press *button* with the mouse or the finger and wait until what it started is over.

    Returns:
        The page at the end of the press's own task, and after every frame from then on.
    """
    count = session.page.evaluate("() => window.__appearance.presses.length")
    session.press(button)
    seen = _settled(session, count + 1)
    press = seen["presses"][count]
    return press, seen["frames"][press["frame"] :]


def _start_a_reveal(session: Any) -> None:
    """Press the Theme button and wait for a frame that shows its reveal.

    The watch may have no frame yet.
    """
    session.press(THEME)
    session.page.wait_for_function(
        "() => !!window.__appearance.frames.at(-1)?.reveal", timeout=5000
    )


def _press_under_a_reveal(session: Any, selector: str) -> None:
    """Press the Theme button and, once a frame shows its reveal, the middle of *selector*.

    The mouse or the finger, both times.
    """
    _start_a_reveal(session)
    session.press(selector)


def _transition_parts(session: Any) -> list[str]:
    """Return the view-transition pseudo-elements the page's root element has right now."""
    root = session.cdp.send("DOM.getDocument", {"depth": 1})["root"]
    html = next(node for node in root["children"] if node["nodeName"] == "HTML")
    return [part["pseudoType"] for part in html.get("pseudoElements", [])]


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_press_reveals_the_new_look_in_a_circle_that_opens_from_the_button(
    playwright: Any, page_url: str, profile: str
) -> None:
    """Dark is on the page a frame after the press, seen through a circle that only grows."""
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        _watch_the_buttons(session)
        tokens = session.page.evaluate(TOKENS_JS)
        x, y = session.center(THEME)
        press, frames = _press(session, THEME)
        left = _transition_parts(session)
        # The page takes presses again: the way back is revealed as well.
        _, back = _press(session, THEME)
        other = session.page.evaluate(OTHER_TRANSITION_JS)
    finally:
        session.close()

    assert session.errors == []
    # The press's own task and the frame after it leave the light look
    # alone; the next frame has the dark one, with the status bar's tint
    # and the colours of code in step.
    assert (press["palette"], frames[0]["palette"]) == ("light", "light")
    assert (frames[1]["palette"], frames[1]["tint"], frames[1]["code"]) == (
        "dark", DARK_CANVAS, "dark",
    )
    # It is seen through a circle around the middle of the button that
    # opens as far as the window's farthest corner, in --dur-slide and
    # with --ease; nothing else of the transition is animated ...
    reveal = frames[1]["reveal"]
    reach = math.hypot(max(x, tokens["width"] - x), max(y, tokens["height"] - y))
    assert _circle(reveal["from"]) == pytest.approx((0, x, y), abs=0.5)
    assert _circle(reveal["to"]) == pytest.approx((reach, x, y), abs=0.5)
    assert reveal["easing"] == tokens["ease"]
    assert reveal["lasts"] == pytest.approx(tokens["slide"]) and tokens["slide"] > 0
    assert frames[1]["parts"] == 1
    # ... over the light look, which stays still and is not blended with it.
    assert reveal["still"] == ["none", "normal", "none"]
    # The circle only grows, and nothing of the transition is left behind.
    radii = [_circle(frame["reveal"]["now"])[0] for frame in frames if frame["reveal"]]
    assert radii == sorted(radii) and radii[-1] <= reach + 0.5
    assert not frames[-1]["runs"] and left == []
    assert (back[1]["palette"], back[-1]["runs"]) == ("light", False) and back[1]["reveal"]
    # A view transition that is no reveal fades the old picture into the new one.
    assert "fade-out" in other[0] and "fade-in" in other[1], other


@pytest.mark.parametrize("profile", ["desktop", "phone"])
def test_a_press_during_a_reveal_ends_in_its_own_look(
    playwright: Any, page_url: str, profile: str
) -> None:
    """High contrast, pressed while dark opens, ends that reveal and is revealed itself."""
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        _watch_the_buttons(session)
        # At a quarter of the speed (the browser's own control, the one of
        # its developer tools) a busy machine gets its second press in.
        session.cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.25})
        x, y = session.center(CONTRAST)
        # A page that is being revealed takes a press as it does at rest.
        _press_under_a_reveal(session, CONTRAST)
        seen = _settled(session, 2)
        # Two more presses, in one task: the browser gives the first one's
        # reveal up before it began.
        session.page.evaluate(
            "() => ['theme-btn', 'contrast-btn'].forEach(id => document.getElementById(id).click())"
        )
        end = _settled(session, 4)["frames"][-1]
        # Each button twice, in one task: the second press undoes the
        # first, whose look has not reached the page yet.
        session.page.evaluate(
            """() => ['theme-btn', 'theme-btn', 'contrast-btn', 'contrast-btn'].forEach(
              id => document.getElementById(id).click())"""
        )
        undone = _settled(session, 8)["frames"][-1]
        # A click that a script puts on the root is nobody's press.
        strays = session.page.evaluate(
            """() => {
              document.documentElement.click();
              return window.__appearance.presses.length;
            }"""
        )
        kept = session.page.evaluate(
            "() => Object.keys(localStorage).sort().map(key => localStorage.getItem(key))"
        )
    finally:
        session.close()

    assert session.errors == []
    first, second = seen["presses"]
    # The second press came while dark was opening: the frame before it shows the circle.
    assert (first["palette"], second["palette"]) == ("light", "dark")
    assert seen["frames"][second["frame"] - 1]["reveal"]
    # Dark at high contrast opens from the second button, to its end.
    after = seen["frames"][second["frame"] :]
    assert after[1]["palette"] == "dark high"
    assert _circle(after[1]["reveal"]["from"])[1:] == pytest.approx((x, y), abs=0.5)
    assert (after[-1]["palette"], after[-1]["runs"]) == ("dark high", False)
    # The pair in one task ends in the look of its second press as well.
    assert (end["palette"], end["runs"]) == ("light", False)
    # A button pressed twice leaves the look, and the saved choice, as they were.
    assert (undone["palette"], undone["runs"], strays) == ("light", False, 8)
    assert "light" in kept and "low" in kept and "dark" not in kept and "high" not in kept, kept


def test_a_press_during_a_reveal_acts_as_it_does_at_rest(playwright: Any, page_url: str) -> None:
    """The composer pressed while a look opens takes the keyboard and the caret; "..." opens.

    The page is live under the picture of the old look: the root
    element is out of the transition once the page has changed, and
    the picture takes no press.  The caret goes where the press was,
    behind the text, not where the keyboard left it; a drag over the
    text selects it and presses nothing, not the Clear button it is
    let go over; the hole goes on opening meanwhile.  The desktop has
    the composer beside the appearance buttons; a phone has neither
    it nor the "..." button on its Info card.
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        _watch_the_buttons(session)
        session.cdp.send("Animation.setPlaybackRate", {"playbackRate": 0.25})
        # The caret is left ahead of the text.
        session.press("#task-input")
        session.type("kept")
        session.key("Home")
        _press_under_a_reveal(session, "#task-input")
        session.type("x")
        typed = session.page.evaluate(COMPOSER_JS)
        _settled(session, 1)
        # From the composer's left end to its right one, where its Clear button lies.
        left, top, width, height = session.box("#task-input")
        ends = [left + 2, top + height / 2, left + width - 2, top + height / 2]
        over = session.page.evaluate("([x, y]) => document.elementFromPoint(x, y).id", ends[2:])
        _start_a_reveal(session)
        session.drag(*ends, 100)
        dragged = session.page.evaluate(COMPOSER_JS)
        _settled(session, 2)
        _press_under_a_reveal(session, "#more-btn")
        menu = session.page.evaluate(
            "() => document.getElementById('more-btn').getAttribute('aria-expanded')"
        )
        _settled(session, 3)
        # The Theme button again, while its own reveal runs: the look it left comes back.
        _press_under_a_reveal(session, THEME)
        end = _settled(session, 5)["frames"][-1]
    finally:
        session.close()

    assert session.errors == []
    assert typed == ["task-input", "keptx", "", True]
    assert (over, dragged) == ("input-clear-btn", ["task-input", "keptx", "keptx", True])
    # One press, one answer: the menu is open.
    assert menu == "true"
    assert (end["palette"], end["runs"]) == ("dark", False)


@pytest.mark.parametrize("profile", ["desktop", "phone"])
@pytest.mark.parametrize("without", ["motion", *LACKS])
def test_the_new_look_is_there_at_once_where_it_cannot_be_revealed(
    playwright: Any, page_url: str, profile: str, without: str
) -> None:
    """Reduced motion, or a browser without typed view transitions: the press flips the page."""
    session = _harness("session").Session(playwright, page_url, profile)
    try:
        _watch_the_buttons(session)
        if without == "motion":
            session.page.emulate_media(reduced_motion="reduce")
        else:
            session.page.evaluate(LACKS[without])
        press, frames = _press(session, THEME)
    finally:
        session.close()

    assert session.errors == []
    assert (press["palette"], press["tint"], press["code"]) == ("dark", DARK_CANVAS, "dark")
    assert not press["runs"] and not any(frame["runs"] for frame in frames)


def test_a_press_that_changes_no_colour_is_not_revealed(playwright: Any, page_url: str) -> None:
    """Auto mode off, and on again over the hour's palette: the button changes, at once."""
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        _watch_the_buttons(session)
        # Auto mode on: the page wears the hour's palette from here on.
        _, worn = _press(session, AUTO)
        still = [_press(session, AUTO), _press(session, AUTO)]
    finally:
        session.close()

    assert session.errors == []
    palette = worn[-1]["palette"]
    assert [(press["auto"], press["palette"], press["runs"]) for press, _ in still] == [
        ("false", palette, False), ("true", palette, False),
    ]
    assert not any(frame["runs"] for _, quiet in still for frame in quiet)


def test_a_press_on_a_hidden_page_changes_the_look_at_once(playwright: Any, page_url: str) -> None:
    """A page is hidden while it is being left: a press that arrives then flips it in its task.

    Headless Chromium calls a page visible in every other state (a tab
    behind another one, a minimised window).
    """
    session = _harness("session").Session(playwright, page_url, "desktop")
    try:
        session.page.evaluate(
            """() => document.addEventListener('visibilitychange', () => {
              document.getElementById('theme-btn').click();
              sessionStorage.setItem('hidden press', JSON.stringify(
                [document.hidden, document.body.classList.contains('light-theme')]));
            })"""
        )
        session.page.reload()
        left = json.loads(session.page.evaluate("() => sessionStorage.getItem('hidden press')"))
    finally:
        session.close()

    assert session.errors == []
    assert left == [True, False]
