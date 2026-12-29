// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

/* global customElements */

(function () {
  'use strict';

  // The page this file was loaded into.  A watch is told of a change
  // after the script that made it has ended: a window that was closed
  // meanwhile has no global `document` any more, and still this one.
  const doc = document;

  // Every colour, radius and duration is a design token that main.css
  // defines on :root (remote-codex.css re-derives the theme-dependent
  // ones on body.remote-chat, so the light theme of the remote page
  // flows through as well).  Custom properties inherit into the shadow
  // root, so this one stylesheet follows both page themes.  The
  // fallbacks are the dark palette's values.
  const PANEL_CSS =
    // The tips are a region in the flow of the page, never a window
    // over it: the host is a box of what holds it and as wide as it.
    // Under the row of the Tips button it is a block of the Settings'
    // column; at the top of the chat pane it is a row of #chat-panels,
    // a flex column that shrinks its children when the window is short
    // (main.css), and it passes the squeeze on to the region.  It keeps
    // the distance of the button's row to what follows.  The page
    // resets the margin of its every element (main.css `*`), the host
    // among them, and a rule of the page beats a :host one unless that
    // one is !important.
    ':host {' +
    '  display: flex;' +
    '  flex: 0 1 auto;' +
    '  flex-direction: column;' +
    '  min-height: 0;' +
    '  margin-bottom: var(--space-3, 12px) !important;' +
    '}' +
    // A row of the chat pane keeps the pane's inset on every side.
    ':host(.tips-pane-row) {' +
    '  margin: var(--space-3, 12px) var(--space-4, 16px) !important;' +
    '}' +
    // The region is a hairline box on the field surface, like the
    // question and the help that unfold in the Settings (main.css
    // .config-question).  Its height is fixed, so paging to a longer or
    // a shorter tip moves neither its buttons nor the page under it.
    // It is a scroller, so a short window may shrink it: its body
    // scrolls, and once that is down to a few lines (.tips-body) the
    // region scrolls as one, its buttons a turn of the wheel away.
    '.tips-panel {' +
    '  display: flex;' +
    '  flex-direction: column;' +
    '  box-sizing: border-box;' +
    '  height: min(360px, 50vh);' +
    '  overflow: auto;' +
    '  border: 1px solid var(--border-input, #ffffff26);' +
    '  border-radius: var(--radius-lg, 8px);' +
    '  background: var(--surface2, #1a212b);' +
    '  color: var(--fg, #e7edf3);' +
    '  font-family: var(--font-ui, system-ui, -apple-system, "Segoe UI",' +
    '    Roboto, Helvetica, Arial, sans-serif);' +
    '  font-size: var(--theme-font-size, 13px);' +
    '  line-height: 1.5;' +
    '}' +
    '.tips-header {' +
    '  display: flex;' +
    '  align-items: center;' +
    '  gap: var(--space-2, 8px);' +
    '  padding: var(--space-3, 12px) var(--space-3, 12px)' +
    '    var(--space-3, 12px) var(--space-4, 16px);' +
    '}' +
    '.tips-icon {' +
    '  display: inline-flex;' +
    '  flex: none;' +
    '  align-items: center;' +
    '  justify-content: center;' +
    '  width: 26px;' +
    '  height: 26px;' +
    '  border-radius: var(--radius-md, 6px);' +
    '  color: var(--icon, #b8c4d0);' +
    '  background: var(--hover-strong, #ffffff1a);' +
    '}' +
    '.tips-icon svg { width: 16px; height: 16px; }' +
    '.tips-title {' +
    '  flex: 1;' +
    '  font-weight: 600;' +
    '  font-size: var(--fs-lg, 1.1em);' +
    '}' +
    '.tips-counter {' +
    '  padding: 1px var(--space-1-5, 6px);' +
    '  border-radius: var(--radius-sm, 4px);' +
    '  background: var(--hover-strong, #ffffff1a);' +
    '  color: var(--dim, #93a1b0);' +
    '  font-size: var(--fs-sm, 0.85em);' +
    '  font-weight: 500;' +
    '  font-variant-numeric: tabular-nums;' +
    '}' +
    '.tips-close {' +
    '  display: inline-flex;' +
    '  align-items: center;' +
    '  justify-content: center;' +
    '  width: 30px;' +
    '  height: 30px;' +
    '  padding: 0;' +
    '  border: none;' +
    '  border-radius: var(--radius-md, 6px);' +
    '  background: none;' +
    '  color: var(--dim, #93a1b0);' +
    '  font-size: 26px;' +
    '  line-height: 1;' +
    '  cursor: pointer;' +
    '}' +
    '.tips-close:hover {' +
    '  color: var(--fg, #e7edf3);' +
    '  background: var(--hover-strong, #ffffff1a);' +
    '}' +
    // A hairline under the header doubles as the reading progress:
    // the bar, in the text colour, grows with the tip index.
    '.tips-progress {' +
    '  flex: none;' +
    '  height: 2px;' +
    '  background: var(--border, #ffffff1a);' +
    '}' +
    '.tips-progress-bar {' +
    '  height: 100%;' +
    '  background: var(--fg, #e7edf3);' +
    '  transition: width var(--dur-slow, 0.2s) var(--ease, ease-out);' +
    '}' +
    // Three lines of the tip stay when the region is squeezed.
    '.tips-body {' +
    '  flex: 1 1 auto;' +
    '  min-height: 4.5em;' +
    '  padding: var(--space-4, 16px) var(--space-5, 20px);' +
    '  overflow: auto;' +
    '  overflow-wrap: anywhere;' +
    '  font-size: var(--fs-lg, 1.1em);' +
    '}' +
    '.tips-body > :first-child { margin-top: 0; }' +
    '.tips-body > :last-child { margin-bottom: 0; }' +
    '.tips-body h1, .tips-body h2, .tips-body h3, .tips-body h4 {' +
    '  margin: 0 0 var(--space-2, 8px);' +
    '  color: var(--fg, #e7edf3);' +
    '  font-weight: 600;' +
    '  line-height: 1.3;' +
    '}' +
    '.tips-body h1, .tips-body h2 { font-size: var(--fs-xl, 1.25em); }' +
    '.tips-body h3, .tips-body h4 { font-size: var(--fs-lg, 1.1em); }' +
    '.tips-body p, .tips-body ul, .tips-body ol {' +
    '  margin: 0 0 var(--space-2-5, 10px);' +
    '}' +
    '.tips-body ul, .tips-body ol { padding-left: var(--space-5, 20px); }' +
    '.tips-body li { margin: var(--space-0-5, 2px) 0; }' +
    '.tips-body a { color: var(--accent, #4d9fff); text-decoration: none; }' +
    '.tips-body a:hover { text-decoration: underline; }' +
    '.tips-body strong { color: var(--fg, #e7edf3); font-weight: 600; }' +
    '.tips-body blockquote {' +
    '  margin: var(--space-2, 8px) 0;' +
    '  padding: var(--space-1, 4px) 0 var(--space-1, 4px) var(--space-3, 12px);' +
    '  border-left: 2px solid var(--border-input, #ffffff26);' +
    '  color: var(--dim, #93a1b0);' +
    '}' +
    // Code as the transcript sets it: a block on the code surface with
    // a hairline and a 10px corner, inline code a small chip in the
    // palette's code colour.
    '.tips-body pre, .tips-body code {' +
    '  font-family: var(--font-mono, ui-monospace, SFMono-Regular, Menlo,' +
    '    Monaco, Consolas, "Liberation Mono", "Courier New", monospace);' +
    '}' +
    '.tips-body pre {' +
    '  margin: var(--space-2, 8px) 0;' +
    '  padding: var(--space-2-5, 10px) var(--space-3, 12px);' +
    '  border: 1px solid var(--border, #ffffff1a);' +
    '  border-radius: var(--radius-xl, 10px);' +
    '  background: var(--code-bg, #121820);' +
    '  overflow-x: auto;' +
    '  white-space: pre-wrap;' +
    '  font-size: var(--fs-md, 0.9em);' +
    '  line-height: 1.45;' +
    '}' +
    '.tips-body code {' +
    '  padding: 1px var(--space-1, 4px);' +
    '  border: 1px solid var(--border-soft, #ffffff14);' +
    '  border-radius: var(--radius-sm, 4px);' +
    '  background: var(--hover, #ffffff13);' +
    '  color: var(--code-inline-fg, #5fd4e6);' +
    '  font-size: var(--fs-inline-code, 0.9em);' +
    '}' +
    '.tips-body pre code {' +
    '  padding: 0;' +
    '  border: none;' +
    '  background: none;' +
    '  color: inherit;' +
    '  font-size: inherit;' +
    '}' +
    // A table is a rounded hairline frame with a hairline between rows
    // and columns and no shading.
    '.tips-body table {' +
    '  margin: var(--space-2, 8px) 0;' +
    '  border: 1px solid var(--border, #ffffff1a);' +
    '  border-radius: var(--radius-lg, 8px);' +
    '  border-collapse: separate;' +
    '  border-spacing: 0;' +
    '  overflow: hidden;' +
    '}' +
    '.tips-body th, .tips-body td {' +
    '  padding: var(--space-1, 4px) var(--space-2, 8px);' +
    '  border: 0 solid var(--border, #ffffff1a);' +
    '  text-align: left;' +
    '}' +
    '.tips-body :is(th, td) + :is(th, td) { border-left-width: 1px; }' +
    '.tips-body tr + tr > :is(th, td),' +
    '.tips-body thead + tbody > tr:first-child > td { border-top-width: 1px; }' +
    '.tips-body th { font-weight: 600; }' +
    '.tips-body hr {' +
    '  margin: var(--space-3, 12px) 0;' +
    '  border: none;' +
    '  border-top: 1px solid var(--border, #ffffff1a);' +
    '}' +
    '.tips-code { position: relative; }' +
    '.tips-copy {' +
    '  position: absolute;' +
    '  top: var(--space-1-5, 6px);' +
    '  right: var(--space-1-5, 6px);' +
    '  padding: 1px var(--space-2, 8px);' +
    '  border: 1px solid var(--border-input, #ffffff26);' +
    '  border-radius: var(--radius-md, 6px);' +
    '  background: var(--surface2, #1a212b);' +
    '  color: var(--dim, #93a1b0);' +
    '  font: inherit;' +
    '  font-size: var(--fs-sm, 0.85em);' +
    '  font-weight: 500;' +
    '  cursor: pointer;' +
    '}' +
    // The button floats over the code, so its fill under the pointer is
    // the hover wash pre-mixed over the opaque button surface.
    '.tips-copy:hover {' +
    '  color: var(--fg, #e7edf3);' +
    '  border-color: var(--border-hover, #e7edf34d);' +
    '  background: color-mix(in srgb, var(--fg, #e7edf3) 7%,' +
    '    var(--surface2, #1a212b));' +
    '}' +
    '.tips-footer {' +
    '  display: flex;' +
    '  flex-wrap: wrap;' +
    '  align-items: center;' +
    '  gap: var(--space-2, 8px);' +
    '  padding: var(--space-3, 12px) var(--space-4, 16px);' +
    '  border-top: 1px solid var(--border, #ffffff1a);' +
    '}' +
    '.tips-prev, .tips-next {' +
    '  display: inline-flex;' +
    '  align-items: center;' +
    '  gap: var(--space-1, 4px);' +
    '  min-height: 26px;' +
    '  padding: var(--space-1, 4px) var(--space-3, 12px);' +
    '  border: 1px solid transparent;' +
    '  border-radius: var(--radius-lg, 8px);' +
    '  font: inherit;' +
    '  font-size: var(--fs-base, 1em);' +
    '  font-weight: 500;' +
    '  cursor: pointer;' +
    '  transition:' +
    '    background var(--dur-base, 0.15s) var(--ease, ease-out),' +
    '    border-color var(--dur-base, 0.15s) var(--ease, ease-out);' +
    '}' +
    // Previous is the secondary button: the raised surface in an
    // outline.
    '.tips-prev {' +
    '  border-color: var(--border-input, #ffffff26);' +
    '  background: var(--surface2, #1a212b);' +
    '  color: var(--fg, #e7edf3);' +
    '}' +
    '.tips-prev:hover:enabled {' +
    '  border-color: var(--border-hover, #e7edf34d);' +
    '  background: var(--hover, #ffffff13);' +
    '}' +
    // Next is the primary button: the palette's solid blue fill.
    '.tips-next {' +
    '  margin-left: auto;' +
    '  background: var(--primary-bg, #4d9fff);' +
    '  color: var(--primary-fg, #0b0f14);' +
    '}' +
    '.tips-next:hover:enabled {' +
    '  background: var(--primary-hover-bg, #7ab8ff);' +
    '}' +
    '.tips-prev:disabled, .tips-next:disabled {' +
    '  opacity: 0.4;' +
    '  cursor: default;' +
    '}' +
    '.tips-optout {' +
    '  display: flex;' +
    '  flex: 1;' +
    '  align-items: center;' +
    '  justify-content: center;' +
    '  gap: var(--space-1-5, 6px);' +
    '  color: var(--dim, #93a1b0);' +
    '  font-size: var(--fs-md, 0.9em);' +
    '  cursor: pointer;' +
    '  user-select: none;' +
    '}' +
    '.tips-optout input { margin: 0; accent-color: var(--accent, #4d9fff); }' +
    // Phones: the paging buttons keep the first row, the checkbox
    // moves to a row of its own instead of squeezing the labels.
    '@media (width <= 480px) {' +
    '  .tips-optout { flex: 1 1 100%; order: 1; justify-content: flex-start; }' +
    '}' +
    // Under a finger each button keeps its drawn size and gets a box
    // around it (::before) that takes its presses over 44px each way
    // at least, as the page gives its own small buttons ("Touch
    // targets" in main.css), and the row of the checkbox grows to
    // that height. The 30px close and 28px expand buttons need a
    // 15px gap for their press boxes to meet without overlapping.
    // The header supplies 8px of it.
    '@media (pointer: coarse) {' +
    '  .tips-close, .tips-prev, .tips-next { position: relative; }' +
    '  :is(.tips-close, .tips-copy, .tips-prev, .tips-next)::before {' +
    '    content: "";' +
    '    position: absolute;' +
    '    inset: min(0px, (100% - var(--touch-min, 44px)) / 2);' +
    '  }' +
    '  .tips-close { margin-right: 7px; }' +
    '  .tips-optout { min-height: var(--touch-min, 44px); }' +
    '}' +
    '.tips-close:focus-visible, .tips-prev:focus-visible,' +
    '.tips-next:focus-visible, .tips-copy:focus-visible,' +
    '.tips-optout input:focus-visible {' +
    '  outline: 1px solid var(--ring-focus, #4d9fff);' +
    '  outline-offset: 1px;' +
    '}' +
    // The tips that fill the window (media/panelExpand.js gives the
    // host the class and fixes it over the window): the region is as
    // tall as the window, without the frame it has in its row, and its
    // own "x" waits until the tips are back there: the close button
    // of the window stands in its place.  (Against the !important
    // margins of the host, a rule of the page cannot win.)
    ':host(.kiss-expanded) { margin: 0 !important; }' +
    ':host(.kiss-expanded) .tips-panel {' +
    '  height: 100%;' +
    '  border: 0;' +
    '  border-radius: 0;' +
    '}' +
    ':host(.kiss-expanded) .tips-close { display: none; }';

  // Lightbulb, 16x16 stroke icon (no external asset).
  const TIP_ICON_SVG =
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor"' +
    ' stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"' +
    ' aria-hidden="true">' +
    '<path d="M6 13h4M6.5 15h3"/>' +
    '<path d="M8 1.5a4.5 4.5 0 0 0-2.6 8.2c.4.3.6.7.6 1.1V11h4v-.2' +
    'c0-.4.2-.8.6-1.1A4.5 4.5 0 0 0 8 1.5z"/>' +
    '</svg>';

  // The page remembers the user's "don't show tips automatically"
  // choice under this localStorage key so the auto-open on cfg.show is
  // skipped even before the daemon has persisted the choice.
  const OPT_OUT_KEY = 'kissTipsOptOut';

  // The product version whose tips this browser has already auto-opened.
  // The remote server serves many devices and cannot tell which of them
  // saw the tips, so it sends `show: true` with the running `version`
  // and each browser remembers the last version it showed here: the
  // tips come back once per device after every update.
  const SEEN_VERSION_KEY = 'kissTipsSeenVersion';

  /**
   * Whether the user opted out of the automatic tips: in this browser,
   * or on the daemon (`cfg.optOut`), whose persisted choice also holds
   * on another device or after this site's data was cleared.
   */
  function readOptOut() {
    const cfg = window.__TIPS__;
    if (cfg && cfg.optOut === true) return true;
    try {
      return window.localStorage.getItem(OPT_OUT_KEY) === '1';
    } catch {
      return false;
    }
  }

  function readSeenVersion() {
    try {
      return window.localStorage.getItem(SEEN_VERSION_KEY);
    } catch {
      return null;
    }
  }

  // The version the tips last opened for by themselves on this page.
  // The browser may keep nothing (no storage, a full one) and the
  // daemon sends the tips again at every reconnect: the ones the user
  // closed stay closed until the page is loaded again.
  let shownVersion = null;

  function writeSeenVersion(version) {
    shownVersion = version;
    try {
      window.localStorage.setItem(SEEN_VERSION_KEY, version);
    } catch {
      // No storage: the tips simply reopen on the next page load.
    }
  }

  /**
   * Whether the asset guard (assetLoadGuard.js) counts a document that
   * did not load.  It loads the page again when a script or stylesheet
   * of a document fails, or does not arrive for a minute, while the
   * document parses, and keeps the count of those documents in the
   * tab's sessionStorage until one has parsed with all of its assets.
   */
  function guardCounts() {
    try {
      return (
        window.sessionStorage.getItem('sorcar-asset-reloads') !== null ||
        window.sessionStorage.getItem('sorcar-asset-stalls') !== null
      );
    } catch {
      // No storage: the guard reloads no document.
      return false;
    }
  }

  // Set once this document goes, or is asked to go, while the guard
  // counts it: it opens no tips by itself any more (shouldAutoShow).
  let givenUp = false;

  /**
   * Give back the version this document marked as seen when it goes
   * while the guard counts it: the tips it opened by themselves were
   * shown to nobody, and the document that takes its place opens them.
   */
  function giveVersionBack() {
    if (!guardCounts()) return;
    givenUp = true;
    if (shownVersion !== null && readSeenVersion() === shownVersion) {
      window.localStorage.removeItem(SEEN_VERSION_KEY);
    }
  }

  // `beforeunload` comes as the guard asks for the next document:
  // WebKit sends no `pagehide` to a document whose parser still waits
  // for a script.  `pagehide` is for a browser that sends the other
  // one to no page.
  window.addEventListener('beforeunload', giveVersionBack);
  window.addEventListener('pagehide', giveVersionBack);

  /**
   * Persist the "don't show tips automatically" choice.
   *
   * Stores it in localStorage for this browser and dispatches the
   * `kiss-tips-opt-out` CustomEvent on `window` with
   * `detail = {type: 'tipsOptOut', optOut: <boolean>}`.  main.js relays
   * that detail to the daemon as a `tipsOptOut` message so the choice
   * survives updates (the daemon then stops opening the tips for new
   * versions).  The page's copy of the daemon's flag follows the choice
   * until the next `tipsData` brings the persisted one.
   */
  function writeOptOut(optOut) {
    const cfg = window.__TIPS__;
    if (cfg) cfg.optOut = !!optOut;
    try {
      if (optOut) window.localStorage.setItem(OPT_OUT_KEY, '1');
      else window.localStorage.removeItem(OPT_OUT_KEY);
    } catch {
      // Storage may be unavailable (private mode); the daemon's copy
      // is the durable one.
    }
    window.dispatchEvent(
      new CustomEvent('kiss-tips-opt-out', {
        detail: {type: 'tipsOptOut', optOut: !!optOut},
      }),
    );
  }

  /** The text of the code block a tips Copy button sits next to. */
  function codeBlockText(btn) {
    const code = btn.parentElement.querySelector('pre code');
    return code ? code.textContent : '';
  }

  /** Paint a tips Copy button: "Copy" when idle, else the outcome. */
  function paintCopyButton(btn, ok) {
    btn.textContent = ok === null ? 'Copy' : ok ? 'Copied!' : 'Failed';
  }

  // The id of the open tips: the Tips button names it (aria-controls).
  const TIPS_ID = 'tips-region';

  /**
   * The tips that show, or null.  The ones that are leaving the page
   * (KissTipsPanel.leave) are closed for it: only their picture is
   * still there.
   */
  function shownTips() {
    return doc.querySelector('kiss-tips-panel:not([data-leaving])');
  }

  /**
   * Tell the Tips button of the Settings whether the tips show: it
   * toggles them, wherever they are.
   */
  function syncTipsButton() {
    const btn = doc.getElementById('tips-btn');
    if (!btn) return;
    btn.setAttribute('aria-expanded', shownTips() ? 'true' : 'false');
  }

  // How the rows of the Settings glide to where the tips put them
  // (glide): as long as the stylesheet's slow changes (--dur-slow).
  // It fills backwards: a busy page draws a frame a hair before the
  // start the browser gave the glide, and a row is where it sets out
  // from in that frame, not where it ends.
  const GLIDE = {duration: 200, easing: 'ease-out', fill: 'backwards'};
  // The glides under way: they end before the next ones set out, and
  // each is let go when it is over (onGlideOver): none keeps the row
  // it moved, tips that have left since among them.
  const glides = new Set();

  /**
   * A glide (the target of *event*) has run to its end or was
   * cancelled: it is let go.
   */
  function onGlideOver(event) {
    glides.delete(event.target);
  }

  /**
   * The boxes that move when tips unfold or fold among the rows of
   * *form* in the Settings *settings*: those rows, and what stands
   * beside the form and beside every box around it up to the section
   * that scrolls.  None of them is inside another.
   */
  function rowsOf(form, settings) {
    const rows = Array.from(form.children);
    for (
      let box = form;
      box.parentElement !== settings;
      box = box.parentElement
    )
      for (const beside of box.parentElement.children)
        if (beside !== box) rows.push(beside);
    return rows;
  }

  /** How far down the window each of *rows* is drawn now. */
  function topsOf(rows) {
    return rows.map(row => row.getBoundingClientRect().top);
  }

  /**
   * The *rows* were drawn at *tops* and have been laid out anew since
   * (the tips came or left, the Settings scrolled to show them): each
   * one that is seen in *settings* before or after glides from where
   * it was to where it is, by a slide, which needs no layout.  They
   * are there at once where motion is unwanted, and in a page that
   * has no presence helper (main.js).
   */
  function glide(rows, tops, settings) {
    for (const slide of glides) slide.cancel();
    glides.clear();
    const presence = window.KissPresence;
    if (!presence || presence.atOnce(settings)) return;
    const view = settings.getBoundingClientRect();
    rows.forEach((row, at) => {
      const box = row.getBoundingClientRect();
      const by = tops[at] - box.top;
      const seen =
        Math.min(tops[at], box.top) < view.bottom &&
        Math.max(tops[at], box.top) + box.height > view.top;
      if (!seen || Math.abs(by) < 1) return;
      const slide = row.animate({translate: [`0 ${by}px`, '0 0']}, GLIDE);
      slide.onfinish = onGlideOver;
      slide.oncancel = onGlideOver;
      glides.add(slide);
    });
  }

  /**
   * Take *el* out of the flow of its rows, drawn where it stands: the
   * rows close over its place while its picture fades there.
   */
  function liftOut(el) {
    const box = el.getBoundingClientRect();
    const frame = el.offsetParent;
    const edge = frame.getBoundingClientRect();
    el.style.cssText =
      'position: absolute;' +
      `left: ${box.left - edge.left - frame.clientLeft + frame.scrollLeft}px;` +
      `top: ${box.top - edge.top - frame.clientTop + frame.scrollTop}px;` +
      `width: ${box.width}px; height: ${box.height}px;`;
  }

  class KissTipsPanel extends HTMLElement {
    constructor() {
      super();
      this._tips = [];
      this._tipsAssigned = false;
      this._index = 0;
      // The control whose press opened the tips (the Tips button), set
      // before they are mounted: they take the focus and hand it back
      // to it.  Null for the tips the daemon opens.
      this.opener = null;
      const root = this.attachShadow({mode: 'open'});
      const style = doc.createElement('style');
      style.textContent = PANEL_CSS;
      root.appendChild(style);

      const panel = doc.createElement('div');
      panel.className = 'tips-panel';
      panel.setAttribute('role', 'region');
      panel.setAttribute('aria-label', 'Tips');

      const header = doc.createElement('div');
      header.className = 'tips-header';
      const icon = doc.createElement('span');
      icon.className = 'tips-icon';
      icon.innerHTML = TIP_ICON_SVG;
      const title = doc.createElement('span');
      title.className = 'tips-title';
      title.textContent = 'Tips';
      this._counter = doc.createElement('span');
      this._counter.className = 'tips-counter';
      this._close = doc.createElement('button');
      this._close.className = 'tips-close';
      this._close.type = 'button';
      this._close.setAttribute('aria-label', 'Close tips');
      this._close.textContent = '\u00d7';
      header.appendChild(icon);
      header.appendChild(title);
      header.appendChild(this._counter);
      header.appendChild(this._close);
      // The button that makes the tips fill the window is a child of
      // this element (media/panelExpand.js): it shows here, the last
      // button of the header.
      header.appendChild(doc.createElement('slot'));

      const progress = doc.createElement('div');
      progress.className = 'tips-progress';
      this._progressBar = doc.createElement('div');
      this._progressBar.className = 'tips-progress-bar';
      progress.appendChild(this._progressBar);

      this._body = doc.createElement('div');
      this._body.className = 'tips-body';

      const footer = doc.createElement('div');
      footer.className = 'tips-footer';
      this._prev = doc.createElement('button');
      this._prev.className = 'tips-prev';
      this._prev.type = 'button';
      this._prev.textContent = 'Previous';
      this._next = doc.createElement('button');
      this._next.className = 'tips-next';
      this._next.type = 'button';
      this._next.textContent = 'Next';
      const optOutLabel = doc.createElement('label');
      optOutLabel.className = 'tips-optout';
      this._optOut = doc.createElement('input');
      this._optOut.type = 'checkbox';
      this._optOut.className = 'tips-optout-input';
      this.showOptOut();
      optOutLabel.appendChild(this._optOut);
      optOutLabel.appendChild(
        doc.createTextNode("Don't show tips automatically"),
      );
      footer.appendChild(this._prev);
      footer.appendChild(optOutLabel);
      footer.appendChild(this._next);

      panel.appendChild(header);
      panel.appendChild(progress);
      panel.appendChild(this._body);
      panel.appendChild(footer);
      root.appendChild(panel);
      this._returnFocus = null;

      this._prev.addEventListener('click', () => this._step(-1));
      this._next.addEventListener('click', () => this._step(1));
      this._close.addEventListener('click', () => this.close());
      this._optOut.addEventListener('change', () => {
        writeOptOut(this._optOut.checked);
      });
      this._onKeyDown = event => this._handleKeyDown(event);
    }

    /**
     * Move `delta` tips (-1 / +1), clamped to the list, the new tip
     * shown from its top.  The focus stays in the tips, so the arrows
     * and Escape go on answering: on a control of the old tip (its
     * Copy button, a link), which goes with it, or on a paging button
     * that reached its end (a disabled control takes no key), it moves
     * to the paging button of this direction, or the other one when
     * that one is disabled.
     */
    _step(delta) {
      const target = this._index + delta;
      if (target < 0 || target >= this._tips.length) return;
      const inTip = this._body.contains(this.shadowRoot.activeElement);
      this._index = target;
      this._update();
      this._body.scrollTop = 0;
      const focused = this.shadowRoot.activeElement;
      if (inTip || (focused && focused.disabled)) {
        const ahead = delta < 0 ? this._prev : this._next;
        const back = delta < 0 ? this._next : this._prev;
        (ahead.disabled ? back : ahead).focus();
      }
    }

    /**
     * A key pressed inside the tips: Escape closes them, the Left and
     * Right arrows page through them.  They cover nothing, so a key
     * pressed anywhere else is the page's, and Tab moves through them
     * and on like through any content.  Runs in the capture phase on
     * ``window``, ahead of the page's own ``document`` capture handlers
     * (main.js closes the topmost sheet on Escape there): the Escape
     * that closes the tips goes no further, so the Settings they are
     * unfolded in stay open.  While the tips fill the window (the
     * page marks them ``kiss-expanded``: panelExpand.js), Escape is
     * left to the page, which gives the window back first.  That is
     * asked of panelExpand.js where the page has it: a press that
     * makes them fill the window may still wait for its frame, and the
     * asking makes it first.
     */
    _handleKeyDown(event) {
      if (!event.composedPath().includes(this)) return;
      if (event.key === 'Escape') {
        const expand = window.PanelExpand;
        const fills = expand
          ? expand.expanded() === this
          : this.classList.contains('kiss-expanded');
        if (fills) return;
        event.preventDefault();
        event.stopPropagation();
        this.close();
      } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
        event.preventDefault();
        this._step(event.key === 'ArrowLeft' ? -1 : 1);
      }
    }

    /**
     * Close the tips.  A focus the close would strand (inside them, or
     * already on <body>: Safari does not focus a clicked button) goes
     * back to what opened them; a focus that has moved on to the page
     * stays where it is.  The focus goes back without scrolling the
     * page to it: the reader of the transcript stays where they are.
     */
    close() {
      const active = doc.activeElement;
      // Inside them: in their shadow tree (the focus is on the host
      // then) or on a child the page shows through their slot (the
      // button that makes them fill the window: panelExpand.js).
      const stranded = this.contains(active) || active === doc.body;
      const target = this._returnFocus;
      this.leave();
      if (stranded && target && target !== doc.body && doc.contains(target)) {
        target.focus({preventScroll: true});
      }
    }

    /**
     * Leave the page.  The tips are closed for it at once (shownTips):
     * they give their id up, and nothing of them can be reached.  Their
     * picture fades (KissPresence.remove of main.js) and they are
     * removed then; at once in a page without that helper.  Unfolded
     * in the Settings that are on screen, the picture fades out of the
     * flow while the rows glide over its place.
     */
    leave() {
      this.removeAttribute('id');
      const presence = window.KissPresence;
      const settings = this.offsetParent && this.closest('#settings-panel');
      const rows = settings ? rowsOf(this.parentElement, settings) : [];
      const tops = topsOf(rows);
      if (settings) liftOut(this);
      if (presence) presence.remove(this);
      else this.remove();
      if (settings) glide(rows, tops, settings);
      syncTipsButton();
    }

    /**
     * Show the opt-out as it is now (readOptOut): when the tips open,
     * and when the daemon sends its choice again while they are open
     * (another device may have changed it).  The user chose nothing
     * here, so nothing is stored or relayed.
     */
    showOptOut() {
      this._optOut.checked = readOptOut();
    }

    set tips(list) {
      this._tips = Array.isArray(list) ? list : [];
      this._tipsAssigned = true;
      this._index = 0;
      this._update();
    }

    connectedCallback() {
      if (!this._tipsAssigned) {
        this.remove();
        return;
      }
      window.addEventListener('keydown', this._onKeyDown, true);
      syncTipsButton();
      // Closing hands the focus back to the button that opened the
      // tips, else to what had it when the daemon's tips came up.
      this._returnFocus = this.opener || doc.activeElement;
      if (this.opener) {
        // The press asked for the tips: all of them come into view in
        // the Settings, which scroll, and the focus moves into them.
        // The daemon's tips take no focus: typing goes on in the page.
        this.scrollIntoView({block: 'nearest'});
        this._close.focus();
      }
    }

    disconnectedCallback() {
      window.removeEventListener('keydown', this._onKeyDown, true);
      syncTipsButton();
    }

    _update() {
      const total = this._tips.length;
      const text = total > 0 ? this._tips[this._index] : '';
      const md = window.marked;
      if (md && typeof md.parse === 'function') {
        this._body.innerHTML = md.parse(text);
      } else {
        const pre = doc.createElement('pre');
        pre.textContent = text;
        this._body.replaceChildren(pre);
      }
      this._addCopyButtons();
      this._counter.textContent =
        total > 0 ? this._index + 1 + ' / ' + total : '';
      this._progressBar.style.width =
        total > 0 ? ((this._index + 1) / total) * 100 + '%' : '0%';
      this._prev.disabled = this._index <= 0;
      this._next.disabled = this._index >= total - 1;
    }

    _addCopyButtons() {
      for (const pre of this._body.querySelectorAll('pre')) {
        if (!pre.querySelector('code')) continue;
        const wrapper = doc.createElement('div');
        wrapper.className = 'tips-code';
        pre.parentNode.insertBefore(wrapper, pre);
        wrapper.appendChild(pre);
        const btn = doc.createElement('button');
        btn.className = 'tips-copy';
        btn.type = 'button';
        btn.textContent = 'Copy';
        btn.setAttribute('aria-label', 'Copy code to clipboard');
        // Looked up at call time: chat.html loads panelCopy.js first,
        // but a page that ships tips.js alone (tests) must still show
        // its tips, with a Copy button that does nothing.
        const pc = window.PanelCopy;
        if (pc) {
          pc.wireCopyButton(btn, () => codeBlockText(btn), paintCopyButton);
        }
        wrapper.appendChild(btn);
      }
    }
  }

  customElements.define('kiss-tips-panel', KissTipsPanel);

  // The watch of the Settings that tips unfold in (onSettingsChanged).
  // It is made when tips first unfold there, not when the page loads:
  // the watches of one change are told in the order they were made,
  // and the page's own (main.js rowWatch), which decides whether the
  // Settings stay drawn while they close, has to be told before it.
  let settingsWatch = null;

  /**
   * The Settings (the target of *records*) changed their classes.  Tips
   * unfolded in Settings that closed (main.js drops their `open` class)
   * fold, like the question and the help unfolded there (main.js
   * resetInlineConfirms): the Settings never reopen on tips left
   * unfolded.  Settings that the page keeps drawn while they close
   * are on screen for the tips (KissTipsPanel.leave): their picture
   * fades out of the flow, and no row moves late in what is still seen.
   */
  function onSettingsChanged(records) {
    const settings = records[0].target;
    const unfolded = shownTips();
    if (
      unfolded &&
      settings.contains(unfolded) &&
      !settings.classList.contains('open')
    ) {
      unfolded.leave();
    }
  }

  /**
   * Mount the tips in the flow of the page: right after the row of the
   * Tips button when its press opens them (`opener`), else as a row of
   * the host at the top of the chat pane (chat.html #chat-panels;
   * <body> on a page without it).  Under the button they fade in
   * (KissPresence.come of main.js) while the rows of the Settings
   * glide to where the tips, and the scroll that shows all of them,
   * put them; a row of the chat pane comes as the stylesheet has its
   * panels come.
   */
  function showTipsPanel(tips, opener) {
    const el = doc.createElement('kiss-tips-panel');
    el.id = TIPS_ID;
    el.tips = tips;
    if (opener) {
      el.opener = opener;
      const row = opener.closest('.config-update-row');
      const settings = opener.closest('#settings-panel');
      const rows = rowsOf(row.parentElement, settings);
      const tops = topsOf(rows);
      row.after(el);
      // The tips ride with the row they unfold under.
      tops.push(tops[rows.indexOf(row)] + el.offsetTop - row.offsetTop);
      rows.push(el);
      if (window.KissPresence) window.KissPresence.come(el);
      glide(rows, tops, settings);
      if (!settingsWatch) {
        settingsWatch = new MutationObserver(onSettingsChanged);
        settingsWatch.observe(settings, {
          attributes: true,
          attributeFilter: ['class'],
        });
      }
    } else {
      el.className = 'tips-pane-row';
      (doc.getElementById('chat-panels') || doc.body).appendChild(el);
    }
    return el;
  }

  function configuredTips() {
    const cfg = window.__TIPS__;
    return cfg && Array.isArray(cfg.tips) ? cfg.tips : [];
  }

  /**
   * Wire the Tips button of the Settings: a press unfolds the tips
   * under its row, or folds the open ones wherever they are; the button
   * says which (aria-expanded) and names them (aria-controls).
   */
  function wireTipsButton() {
    const btn = doc.getElementById('tips-btn');
    if (!btn) return;
    btn.setAttribute('aria-controls', TIPS_ID);
    syncTipsButton();
    btn.addEventListener('click', () => {
      const open = shownTips();
      if (open) open.close();
      else showTipsPanel(configuredTips(), btn);
    });
  }

  wireTipsButton();

  /**
   * Whether to open the tips now without a click.  `cfg.show` is the
   * daemon's verdict (yes unless the user opted out), the opt-out
   * checkbox overrides it, and `cfg.version`, when the daemon sends
   * one, limits the auto-open to once per version per browser profile
   * (per page where the browser keeps nothing: shownVersion).  A
   * document that the asset guard replaces opens none (givenUp).
   */
  function shouldAutoShow(cfg) {
    if (!cfg || !cfg.show || readOptOut() || givenUp) return false;
    if (configuredTips().length === 0) return false;
    if (shownTips()) return false;
    if (!cfg.version) return true;
    return cfg.version !== shownVersion && readSeenVersion() !== cfg.version;
  }

  /**
   * Install the tips bootstrap `{tips, show, version, optOut}` and open
   * the tips when due.  Called at load with the config the remote
   * page embeds, and again from main.js for every `tipsData` event the
   * daemon sends on `ready`.
   */
  function applyTipsConfig(cfg) {
    window.__TIPS__ = cfg;
    const open = shownTips();
    if (open) open.showOptOut();
    // Windows of the profile that load at the same moment check and
    // claim a version one at a time: the first opens the tips, the
    // others find the version seen.  Without locks (a page not served
    // securely, or one whose site data is blocked, where the request is
    // refused) each window checks on its own.
    if (cfg && cfg.version && navigator.locks) {
      navigator.locks
        .request('kiss-tips-auto-open', () => autoShow(cfg))
        .catch(e => {
          if (e && e.name === 'SecurityError') autoShow(cfg);
        });
    } else {
      autoShow(cfg);
    }
  }

  /** Open the tips for *cfg* when due and it is still the page's config. */
  function autoShow(cfg) {
    if (window.__TIPS__ !== cfg || !shouldAutoShow(cfg)) return;
    showTipsPanel(cfg.tips);
    if (cfg.version) writeSeenVersion(cfg.version);
  }

  window.__kissApplyTipsConfig = applyTipsConfig;
  applyTipsConfig(window.__TIPS__);
})();
