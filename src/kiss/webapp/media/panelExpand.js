// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// A panel that fills the whole window (window.PanelExpand).
//
// `PanelExpand.attach(el, {label, header})` gives the element `el` a
// button in its top right corner: the last button of the row the
// selector `header` finds where the panel has a header row, a button
// over the corner of the element itself where it has none.  It is a
// big button (main.css sizes it), but one of the row's small icon
// buttons in the short header of a sub panel of the right sidebar,
// which stays as short as it is without it.  A press makes the panel
// fill the window of the app, over everything else, and turns the
// button into the big close button of the same corner; that button,
// Escape and `PanelExpand.close()` bring the panel back.  One panel
// fills the window at a time: expanding another closes the first.
//
// The panel is never moved in the document, so nothing in it is built
// again and no listener is lost.  It wears the class `kiss-expanded`
// (main.css fixes it over the window), <body> wears
// `kiss-panel-expanded`, and every element between the two wears
// `kiss-expand-path`, which takes away what would hold a fixed box
// back or cut it (a drawer's transform, a containment, a layer of its
// own).  What holds the panel may be inert (a drawer that is closed):
// it is not while the panel fills the window, and is again
// afterwards.  The window is given back when the page takes the panel
// away while it fills the window (the tab closed, say),
// stops displaying what holds it, or makes that inert (a drawer
// closed behind it).
//
// `PanelExpand.watch(rules)` follows the page: every element a rule
// selects, now or later, gets its button, and the button stays the
// last one of its row whatever the page does to the row (builds it
// again, adds a button, shows another row in its place).  The rules
// of the app's own panels are at the end of this file.

(function (global) {
  'use strict';

  // Every byte between these two marks must run in the jsdom suites
  // (test/panelExpand.coverage.js).
  // panelExpand-coverage:start
  const doc = global.document;

  // The classes: of the panel that fills the window, of <body> and of
  // the panel's ancestors meanwhile, of the panel and those ancestors
  // while they are let go, of the button, of a button over the corner
  // of its panel, and of the panel such a button is in.
  const EXPANDED = 'kiss-expanded';
  const BODY = 'kiss-panel-expanded';
  const PATH = 'kiss-expand-path';
  const SETTLING = 'kiss-expand-settling';
  const BUTTON = 'kiss-expand-btn';
  const CORNER = 'kiss-expand-corner';
  const HOST = 'kiss-expand-host';

  // What a panel hears, and the page with it (the event bubbles), when
  // it fills the window and when it is back: `detail.expanded`.
  const EVENT = 'kiss-panel-expand';

  // The attributes the page hides an element or makes it inert with.
  const HIDERS = ['class', 'style', 'hidden', 'inert'];

  // The two drawings of the button, two arrows on one diagonal each:
  // they part (expand) and, turned round, they meet (collapse the
  // panel that fills the window); main.css shows the one of the
  // button's state.
  const DRAWING =
    'viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" ' +
    'aria-hidden="true"';
  const ICONS =
    '<svg class="kiss-expand-open" ' +
    DRAWING +
    '><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/>' +
    '<line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>' +
    '<svg class="kiss-expand-shut" ' +
    DRAWING +
    '><polyline points="4 14 10 14 10 20"/><polyline points="20 10 14 10 14 4"/>' +
    '<line x1="14" y1="10" x2="21" y2="3"/><line x1="3" y1="21" x2="10" y2="14"/></svg>';

  // What is known of an element that has a button: `{button, label,
  // header}`.
  const PANELS = new WeakMap();

  // The panel that fills the window: `{el, panel, path, scrolls,
  // lifted}`, null when none does.
  let current = null;

  // The rules the page is followed with (`watch`).
  const rules = [];

  /** Name the button of `panel` for what a press does now. */
  function paint(panel, expanded) {
    const text = (expanded ? 'Close expanded ' : 'Expand ') + panel.label;
    panel.button.setAttribute('aria-expanded', String(expanded));
    panel.button.setAttribute('aria-label', text);
    panel.button.dataset.tooltip = text;
  }

  /**
   * Put the button of `panel` where it belongs in the panel `el`,
   * unless it is there: last in the panel's header row, over the
   * panel's corner when it has no such row.  The row is the last
   * element the selector `panel.header` finds in the panel: of the
   * rows that head a panel side by side, or one over the other, the
   * one that ends at its top right corner.  The keyboard stays on a
   * button that is moved.
   */
  function place(el, panel) {
    const {button} = panel;
    const rows = panel.header ? el.querySelectorAll(panel.header) : [];
    const row = rows.length ? rows[rows.length - 1] : null;
    button.classList.toggle(CORNER, !row);
    el.classList.toggle(HOST, !row);
    if (row ? row.lastElementChild === button : button.parentElement === el) {
      return;
    }
    const focused = doc.activeElement === button;
    (row || el).appendChild(button);
    if (focused) button.focus({preventScroll: true});
  }

  /** `el` and every element that holds it, <body> the last. */
  function holders(el) {
    const found = [];
    for (let up = el; up !== doc.documentElement; up = up.parentElement) {
      found.push(up);
    }
    return found;
  }

  /**
   * Whether the page does not show `el`: it is not in the page's
   * body, or it or something that holds it is not displayed.
   */
  function away(el) {
    if (!doc.body.contains(el) || el === doc.body) return true;
    return holders(el).some(
      up => global.getComputedStyle(up).display === 'none',
    );
  }

  /** `el` and what holds it, as far as the page made them inert. */
  function inertOf(el) {
    return holders(el).filter(up => up.hasAttribute('inert'));
  }

  /**
   * Whether `box` shows its end, give or take the pixel a zoomed page
   * rounds its sizes by.
   */
  function atEnd(box) {
    return box.scrollTop + box.clientHeight >= box.scrollHeight - 1;
  }

  /**
   * Where every box of `el` stands that can scroll, itself included
   * (at its start too), and whether it follows its end: it is
   * scrolled, and as far as it goes (a transcript that follows what
   * comes).  A box at its start does not, however little more than it
   * shows it holds.  A box that holds no more than it shows has no
   * place to be put back to: it is left to the page.
   */
  function scrollsOf(el) {
    const found = new Map();
    for (const box of [el, ...el.querySelectorAll('*')]) {
      if (
        box.scrollHeight <= box.clientHeight &&
        box.scrollWidth <= box.clientWidth
      ) {
        continue;
      }
      found.set(box, {
        top: box.scrollTop,
        left: box.scrollLeft,
        end: box.scrollTop > 0 && atEnd(box),
      });
    }
    return found;
  }

  /** Tell `el`, and the page, that it fills the window or is back. */
  function tell(el, expanded) {
    el.dispatchEvent(
      new global.CustomEvent(EVENT, {bubbles: true, detail: {expanded}}),
    );
  }

  /**
   * Give the window back.  The panel is where and how it was: what
   * was inert is inert again, every box that could scroll is scrolled
   * as it was (one that followed its end shows its end again where
   * that went on meanwhile), and with `focus` the keyboard is on the
   * panel's button.
   */
  function shut(focus) {
    const {el, panel, path, scrolls, lifted} = current;
    const held = [el, ...path];
    current = null;
    guard.disconnect();
    // What the classes held in place is where the page has it at once
    // (main.css runs no transition on what settles): a drawer that is
    // closed is not seen sliding away.  The page's box is read so that
    // the styles without the classes hold before the transitions are
    // back.
    for (const node of held) node.classList.add(SETTLING);
    el.classList.remove(EXPANDED);
    for (const up of path) up.classList.remove(PATH);
    doc.body.classList.remove(BODY);
    doc.body.getBoundingClientRect();
    for (const node of held) node.classList.remove(SETTLING);
    for (const up of lifted) up.setAttribute('inert', '');
    paint(panel, false);
    tell(el, false);
    for (const [box, was] of scrolls) {
      box.scrollTop = was.top;
      if (was.end && !atEnd(box)) box.scrollTop = box.scrollHeight;
      box.scrollLeft = was.left;
    }
    if (focus) panel.button.focus({preventScroll: true});
  }

  /**
   * The page changed the panel that fills the window or what holds
   * it: the window is given back when the page shows the panel no
   * more or has made it inert.
   */
  function onGuard() {
    if (away(current.el) || inertOf(current.el).length) shut(false);
  }

  // Watches the panel that fills the window, its ancestors and <body>,
  // and only while one does: `shut` disconnects it, which drops what
  // it has not told yet.
  const guard = new global.MutationObserver(onGuard);

  /**
   * Whether the keyboard is in the panel that fills the window, or
   * nowhere: closing then leaves it on the panel's button.  A focus
   * the page has put elsewhere stays where it is.
   */
  function keyboardInPanel() {
    const at = doc.activeElement;
    return !at || at === doc.body || current.el.contains(at);
  }

  /** The nearest element with a button that is `el` or holds it. */
  function panelOf(el) {
    let up = el;
    while (up && !PANELS.has(up)) up = up.parentElement;
    return up;
  }

  /**
   * Make a panel fill the window, in the place of the one that does:
   * that one gives the window back first, whatever becomes of this
   * one.  Nothing more happens for a panel that fills the window
   * already and for one the page does not show (a tab that is not
   * the active one).  What holds the panel may be inert, a drawer
   * that is closed: it is not while the panel fills the window.
   *
   * @param {Element} target An element `attach` gave a button, or an
   *     element in one: the nearest panel that holds it fills the
   *     window.  A pane of a tab strip that is not on show is put on
   *     show first, by a press on its tab.
   */
  function expand(target) {
    const el = panelOf(target);
    if (!el) return;
    const tab =
      target.hidden &&
      [...doc.querySelectorAll('[role="tab"]')].find(
        t => t.getAttribute('aria-controls') === target.id,
      );
    if (tab) tab.click();
    if (current) {
      if (current.el === el) return;
      shut(false);
    }
    if (away(el)) return;
    const panel = PANELS.get(el);
    // What `away` let through is under <body>: the way up ends there.
    const path = holders(el).slice(1, -1);
    const lifted = inertOf(el);
    for (const up of lifted) up.removeAttribute('inert');
    current = {el, panel, path, scrolls: scrollsOf(el), lifted};
    el.classList.add(EXPANDED);
    for (const up of path) up.classList.add(PATH);
    doc.body.classList.add(BODY);
    paint(panel, true);
    for (const node of [el, doc.body, ...path]) {
      guard.observe(node, {attributes: true, attributeFilter: HIDERS});
    }
    tell(el, true);
  }

  /**
   * Give the window back, with the keyboard on the button of the panel
   * that filled it when it was in that panel.
   *
   * @param {Element} [within] Only when the panel that fills the
   *     window is this element or inside it.
   */
  function close(within) {
    if (!current || (within && !within.contains(current.el))) return;
    shut(keyboardInPanel());
  }

  /** A press on the button of the panel `el`. */
  function onPress(el) {
    if (current && current.el === el) shut(true);
    else expand(el);
  }

  /**
   * Give `el` its button, once: a second call returns the same
   * button, back in its place when the page had dropped it.
   *
   * @param {Element} el The panel.
   * @param {{label?: string|function(Element): string,
   *     header?: string}} [options]
   *     `label` names the panel in the button's name and tooltip
   *     ("Expand Users"), or is a function that gives the name for
   *     the panel; the panel's `aria-label` by default.  `header` is
   *     a selector that finds the row of the panel's own buttons in
   *     the panel, where the button goes last (the last row it finds,
   *     see `place`).  Without one, and while the panel has no such
   *     row, the button lies over the panel's top right corner.
   * @returns {HTMLButtonElement} The button.
   */
  function attach(el, options) {
    const known = PANELS.get(el);
    if (known) {
      place(el, known);
      return known.button;
    }
    const opts = options || {};
    const button = doc.createElement('button');
    const label =
      typeof opts.label === 'function' ? opts.label(el) : opts.label;
    const panel = {
      button,
      label: label || el.getAttribute('aria-label') || 'panel',
      header: opts.header || null,
    };
    button.type = 'button';
    button.className = BUTTON;
    button.innerHTML = ICONS;
    button.addEventListener('click', () => onPress(el));
    PANELS.set(el, panel);
    paint(panel, false);
    place(el, panel);
    return button;
  }

  /** The elements `selector` finds in `root`, `root` itself included. */
  function matchesIn(root, selector) {
    const found = [...root.querySelectorAll(selector)];
    if (root.matches(selector)) found.push(root);
    return found;
  }

  /** Give every element of `root` that a rule selects its button. */
  function sweep(root) {
    for (const rule of rules) {
      for (const el of matchesIn(root, rule.selector)) attach(el, rule);
    }
  }

  /**
   * The page changed: what came gets its buttons, and every panel
   * something came to, went from or was hidden or shown in has its
   * button where it belongs again (the row it was in was built again,
   * got one more button, or another row heads the panel now).  The
   * window is given back when the panel that filled it is gone.
   */
  function onPage(records) {
    const seen = new Set();
    for (const record of records) {
      for (const node of record.addedNodes) {
        if (node.nodeType === 1) sweep(node);
      }
      // The panels that hold what changed: each element once.
      let up = record.target;
      while (up && !seen.has(up)) {
        seen.add(up);
        up = up.parentElement;
      }
    }
    for (const el of seen) {
      if (PANELS.has(el)) place(el, PANELS.get(el));
    }
    if (current && !current.el.isConnected) shut(false);
  }

  // Watches the page for what comes, goes, and is hidden or shown,
  // from the first `watch`.
  const follower = new global.MutationObserver(onPage);

  /**
   * Follow the page with `more` rules besides the ones it is followed
   * with: every element a rule selects, now or later, gets a button.
   *
   * @param {Array<{selector: string, label?: string|function(Element):
   *     string, header?: string}>} more `selector` finds the panels;
   *     `label` and `header` are the options `attach` gives each of
   *     them its button with.
   */
  function watch(more) {
    rules.push(...more);
    follower.observe(doc.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['hidden'],
    });
    sweep(doc.body);
  }

  /**
   * Escape gives the window back, unless something used that key
   * first (an inline form of the panel, a picker: the page's handlers
   * run before this one and say so with `preventDefault`), an input
   * method takes it for the text it composes, or a popover is open:
   * it lies over the panel, and the browser closes it with the key.
   */
  function onKey(e) {
    if (!current || e.key !== 'Escape' || e.defaultPrevented) return;
    if (e.isComposing || e.keyCode === 229 || popoverOpen()) return;
    e.preventDefault();
    shut(true);
  }

  global.addEventListener('keydown', onKey);

  global.PanelExpand = {
    attach,
    expand,
    close,
    watch,
    /**
     * The panel that fills the window, null when none does.
     *
     * @returns {Element|null} The element.
     */
    expanded() {
      return current && current.el;
    },
  };

  /**
   * The name of a sub panel of the right sidebar: what it is labelled
   * with, or the words of its header.
   */
  function sectionName(section) {
    return (
      section.getAttribute('aria-label') ||
      section.querySelector('.meta-section-toggle').textContent.trim()
    );
  }

  // The app's panels.  A tabbed sub panel of the right sidebar has
  // one button: it fills the window with the pane on show under the
  // tab strip, so the tabs switch there as they do in the sidebar
  // (`expand` of a pane shows that pane in its sub panel).  The chat
  // view (the transcript over the composer, under the strip of the
  // sub-agents' tabs) has no element of its own: #app shows it alone
  // while it wears the class (main.css).  The content pane (the
  // files, the browser, the terminal and the apps, each in a tab) is
  // headed by its row of tabs, which it takes along: the tabs switch
  // and close in the window it fills as they do beside the chat.
  // @@singularity:userchat-note@@
  // What opens in
  // the flow of the page fills the window too: the settings and the
  // promptlets, whose button stands in the corner beside their own
  // "x" (main.css); the folder picker, wherever it opens, in the row
  // of its title; the sign-in panel; and the tips, a custom element
  // that shows the button through the slot of its header
  // (media/tips.js).
  watch([
    {
      selector: '#meta-panel > .meta-section',
      header: ':scope > .meta-section-hdr',
      label: sectionName,
    },
    {selector: '#sidebar', header: '.sidebar-expand-row', label: 'chats'},
    {selector: '#app', label: 'chat'},
    {
      selector: '#content-pane',
      header: ':scope > #content-tab-bar',
      label: 'contents',
    },
    // @@singularity:userchat-view@@
    {selector: '#settings-panel', label: 'settings'},
    {selector: '#tricks-panel', label: 'promptlets'},
    {
      selector: '#folder-picker',
      header: '.folder-picker-hdr',
      label: 'folder picker',
    },
    {selector: '#signin-modal', label: 'sign-in'},
    {selector: 'kiss-tips-panel', label: 'tips'},
  ]);
  // panelExpand-coverage:end

  /**
   * Whether a popover is open (a row menu of the Chats panel, the help
   * of a settings box).  A browser from before 2024 has no popovers,
   * and a query for an open one would throw there.  Nor has jsdom,
   * which is why this function is outside the marks above: the query
   * runs in a real browser only
   * (src/kiss/tests/webapp/test_panel_expand.py).
   */
  function popoverOpen() {
    return (
      typeof global.HTMLElement.prototype.showPopover === 'function' &&
      doc.querySelector(':popover-open') !== null
    );
  }
})(window);
