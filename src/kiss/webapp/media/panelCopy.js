// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
/* global module */
'use strict';

(function (root) {
  const PANEL_COPY_SVG =
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" ' +
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" ' +
    'stroke-linejoin="round" aria-hidden="true">' +
    '<rect x="9" y="9" width="13" height="13" rx="2"/>' +
    '<path d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1"/></svg>';
  const PANEL_CHECK_SVG =
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" ' +
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" ' +
    'stroke-linejoin="round" aria-hidden="true">' +
    '<polyline points="20 6 9 17 4 12"/></svg>';
  const PANEL_FAIL_SVG =
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" ' +
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" ' +
    'stroke-linejoin="round" aria-hidden="true">' +
    '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>';
  const PANEL_STOP_SVG =
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" ' +
    'stroke="currentColor" stroke-width="2" stroke-linejoin="round" ' +
    'aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="1"/>' +
    '</svg>';

  const SKIP_CLASSES = [
    'panel-copy-btn',
    'panel-stop-btn',
    'steer-actions',
    'steer-edit-box',
    'steer-edit-note',
    'collapse-preview',
    'panel-ts',
    'panel-time',
  ];

  /**
   * Whether *el* is panel chrome every text walker leaves out: the copy
   * and stop buttons, a waiting message's Edit, Force and Delete
   * buttons, its editor and the note of an edit that was not saved, the
   * collapsed preview, the timestamp and elapsed labels (SKIP_CLASSES).
   * Shared with main.js's collapsed-preview text.
   *
   * @param {?Node} el A node; anything without a classList is content.
   * @returns {boolean} True for chrome.
   */
  function shouldSkip(el) {
    if (!el || !el.classList) return false;
    for (let i = 0; i < SKIP_CLASSES.length; i++) {
      if (el.classList.contains(SKIP_CLASSES[i])) return true;
    }
    return false;
  }

  // HTML's text-level tags, and INS / DEL.  Such an element continues
  // the line it is in (a file link, a highlighted token, a diff
  // highlight, an argument's value); any other element is a block on
  // lines of its own.
  const INLINE_TAG_RE = new RegExp(
    '^(?:A|ABBR|B|BDI|BDO|CITE|CODE|DATA|DEL|DFN|EM|I|INS|KBD|MARK|Q|RP|RT|' +
      'RUBY|S|SAMP|SMALL|SPAN|STRONG|SUB|SUP|TIME|U|VAR)$',
  );

  /**
   * Whether the element *el* is inline (INLINE_TAG_RE): it continues
   * the text it is in, where any other element is a block.  Shared with
   * main.js's collapsed-preview text; share.js, which a shared page
   * loads without this file, has a copy of the list.
   *
   * @param {Element} el An element.
   * @returns {boolean} True for an inline element.
   */
  function isInline(el) {
    return INLINE_TAG_RE.test(el.tagName);
  }

  /**
   * The text a panel's copy button takes from *node*: an element's
   * `data-raw-text` verbatim when it has one (the source of rendered
   * Markdown), else the text of its children with the panel chrome
   * (SKIP_CLASSES) left out.  A block element starts a line of its
   * own, and so does the element after it; an inline element
   * (INLINE_TAG_RE) otherwise continues the line it is in.
   *
   * @param {?Node} node The panel, or a node inside it.
   * @returns {string} The text (untrimmed; the copy path normalises it).
   */
  function getRawText(node) {
    if (!node) return '';
    if (node.nodeType === 3) return node.textContent || '';
    if (node.nodeType !== 1) return '';
    if (shouldSkip(node)) return '';
    if (
      node.dataset &&
      Object.prototype.hasOwnProperty.call(node.dataset, 'rawText')
    ) {
      return node.dataset.rawText || '';
    }
    let out = '';
    // Whether the last element added was a block: its line has ended.
    let afterBlock = false;
    for (let i = 0; i < node.childNodes.length; i++) {
      const child = node.childNodes[i];
      const t = getRawText(child);
      if (!t) continue;
      if (child.nodeType === 1) {
        const block = !isInline(child);
        if (
          out.length > 0 &&
          (block || afterBlock) &&
          !out.endsWith('\n') &&
          !t.startsWith('\n')
        ) {
          out += '\n';
        }
        afterBlock = block;
      }
      out += t;
    }
    return out;
  }

  // Tags that read as a paragraph-level block: a blank line separates
  // them in the copied text.
  const PARA_TAGS = {
    P: 1,
    H1: 1,
    H2: 1,
    H3: 1,
    H4: 1,
    H5: 1,
    H6: 1,
    UL: 1,
    OL: 1,
    PRE: 1,
    BLOCKQUOTE: 1,
    TABLE: 1,
  };
  // Tags that read as one line of their own: a single newline
  // separates them.
  const LINE_TAGS = {
    DIV: 1,
    LI: 1,
    TR: 1,
    DT: 1,
    DD: 1,
    DL: 1,
    SECTION: 1,
    ARTICLE: 1,
    HEADER: 1,
    FOOTER: 1,
    ASIDE: 1,
    MAIN: 1,
    FIGURE: 1,
    FIGCAPTION: 1,
    DETAILS: 1,
    SUMMARY: 1,
    ADDRESS: 1,
  };

  /**
   * Convert a rendered DOM subtree into readable plain text — what
   * the panel LOOKS like, not its HTML source.  Block elements become
   * line / paragraph breaks, `<li>` items get "- " or "N. " markers
   * (nested lists indent two spaces per level), `<pre>` text keeps
   * its own line breaks and inner spacing (only whitespace at block
   * edges is trimmed; the copy path additionally collapses runs of
   * 3+ newlines), images reduce to their alt text, table cells are
   * joined with " | ", and the chrome elements copy always skips
   * (SKIP_CLASSES) are left out.  Used by the Result panel so its
   * copy button copies formatted text instead of the summary's raw
   * HTML.
   *
   * @param {Element} root The rendered element to serialize.
   * @returns {string} The formatted plain text (untrimmed; callers
   *     normalise it).
   */
  function formattedTextFromNode(root) {
    // markerEnd: the length of `out` right after a list marker, while
    // its item has written nothing else yet.
    const st = {out: '', markerEnd: -1};

    function breakLine(want) {
      // An item's first block (a paragraph-wrapped "loose" item) goes
      // on the marker's line, as the browser shows it.
      if (!st.out || st.out.length === st.markerEnd) return;
      st.out = withoutTrailingBlanks(st.out);
      let have = 0;
      for (
        let i = st.out.length - 1;
        i >= 0 && st.out.charAt(i) === '\n';
        i--
      ) {
        have++;
      }
      while (have < want) {
        st.out += '\n';
        have++;
      }
    }

    function addText(text, pre) {
      if (pre) {
        st.out += text;
        return;
      }
      let t = String(text).replace(/\s+/g, ' ');
      if (!t) return;
      if (st.out === '' || /\s$/.test(st.out)) t = t.replace(/^ /, '');
      st.out += t;
    }

    function walk(node, ctx) {
      if (node.nodeType === 3) {
        addText(node.textContent || '', ctx.pre);
        return;
      }
      if (node.nodeType !== 1) return;
      if (shouldSkip(node)) return;
      const tag = node.tagName;
      if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'TEMPLATE') return;
      if (tag === 'BR') {
        st.out += '\n';
        return;
      }
      if (tag === 'IMG') {
        addText(node.getAttribute('alt') || '', false);
        return;
      }
      if (tag === 'HR') {
        breakLine(1);
        st.out += '---';
        breakLine(1);
        return;
      }
      const para = PARA_TAGS[tag] === 1;
      const line = LINE_TAGS[tag] === 1;
      // A nested list first in its item is not that item's first block
      // on the marker's line: the browser shows the child items below
      // the (otherwise empty) parent marker, so their markers never
      // join it on one line.
      if (tag === 'UL' || tag === 'OL') st.markerEnd = -1;
      if (para) breakLine(2);
      else if (line) breakLine(1);
      let childCtx = ctx;
      if (tag === 'PRE') {
        childCtx = {pre: true, lists: ctx.lists};
      } else if (tag === 'UL') {
        childCtx = {pre: ctx.pre, lists: ctx.lists.concat([{ordered: false}])};
      } else if (tag === 'OL') {
        // The numbers the browser shows: a reversed list counts down,
        // from its item count unless a start is given.
        const reversed = node.hasAttribute('reversed');
        let start = parseInt(node.getAttribute('start') || '', 10);
        if (!isFinite(start)) {
          start = reversed
            ? Array.from(node.children).filter(c => c.tagName === 'LI').length
            : 1;
        }
        childCtx = {
          pre: ctx.pre,
          lists: ctx.lists.concat([
            {ordered: true, n: start, step: reversed ? -1 : 1},
          ]),
        };
      } else if (tag === 'LI') {
        const depth = ctx.lists.length;
        let indent = '';
        for (let i = 1; i < depth; i++) indent += '  ';
        const top = depth > 0 ? ctx.lists[depth - 1] : null;
        let marker = '- ';
        if (top && top.ordered) {
          const value = parseInt(node.getAttribute('value') || '', 10);
          if (isFinite(value)) top.n = value;
          marker = top.n + '. ';
          top.n += top.step;
        }
        st.out += indent + marker;
        st.markerEnd = st.out.length;
      } else if (
        (tag === 'TD' || tag === 'TH') &&
        node.previousElementSibling
      ) {
        st.out = withoutTrailingBlanks(st.out) + ' | ';
      }
      for (let i = 0; i < node.childNodes.length; i++) {
        walk(node.childNodes[i], childCtx);
      }
      if (tag === 'LI') st.markerEnd = -1;
      if (para) breakLine(2);
      else if (line) breakLine(1);
    }

    walk(root, {pre: false, lists: []});
    return st.out;
  }

  /**
   * *text* without the spaces and tabs it ends with, looked for from
   * its end.  A pattern (`/[ \t]+$/`) looks for them from every blank
   * of the text: through a long run that ends none (an indented
   * sample, a column of fixed-width output) from each blank of that
   * run to its end, the square of its length in steps.
   */
  function withoutTrailingBlanks(text) {
    let end = text.length;
    while (text.charAt(end - 1) === ' ' || text.charAt(end - 1) === '\t') end--;
    return text.slice(0, end);
  }

  /**
   * What takes the place of *run*, a whole run of spaces and tabs at
   * *at* in *text* (the callback of String.replace): nothing when a
   * line ends with it.  Each run is looked at once, which a pattern
   * for "blanks, then a line break" does not do (withoutTrailingBlanks).
   */
  function unlessLineEnd(run, at, text) {
    return text.charAt(at + run.length) === '\n' ? '' : run;
  }

  function normalise(text) {
    return String(text == null ? '' : text)
      .replace(/[ \t]+/g, unlessLineEnd)
      .replace(/\n{3,}/g, '\n\n')
      .replace(/^\n+|\n+$/g, '');
  }

  /**
   * Copy `text` to the clipboard through a hidden textarea and
   * document.execCommand('copy') — the fallback for contexts where the
   * async clipboard API is unavailable or rejected. Shared by every
   * same-page copy control (main.js, tips.js and this module).
   *
   * @param {string} text What to place on the clipboard.
   * @param {Document} [doc] Owner document; defaults to the page's.
   * @returns {boolean} True when the copy command reported success.
   */
  function fallbackCopyText(text, doc) {
    const d = doc || document;
    const ta = d.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    // Selecting the textarea focuses it and takes the document
    // selection: both go back to what they are now (a text field with
    // its own selection, the tips sheet's field inside its shadow root)
    // once the command has run, else typing after a copy from the
    // composer or a terminal goes nowhere and a copy from a preview
    // drops its highlighted text.
    let focused = d.activeElement;
    while (focused && focused.shadowRoot && focused.shadowRoot.activeElement) {
      focused = focused.shadowRoot.activeElement;
    }
    const tag = String((focused && focused.tagName) || '').toLowerCase();
    const field = tag === 'input' || tag === 'textarea';
    const win = d.defaultView;
    const sel = !field && win && win.getSelection ? win.getSelection() : null;
    const ranges = [];
    for (let i = 0; sel && i < sel.rangeCount; i++) {
      ranges.push(sel.getRangeAt(i).cloneRange());
    }
    d.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = d.execCommand('copy');
    } catch (_err) {
      // a refused copy command: ok stays false
    } finally {
      d.body.removeChild(ta);
      if (focused && focused !== d.body && focused.isConnected) {
        const start = focused.selectionStart;
        const end = focused.selectionEnd;
        const direction = focused.selectionDirection;
        focused.focus({preventScroll: true});
        if (field) {
          try {
            focused.setSelectionRange(start, end, direction);
          } catch (_err) {
            // number / email inputs have no selection API; theirs is kept
          }
        }
      }
      if (sel && ranges.length) {
        sel.removeAllRanges();
        ranges.forEach(r => sel.addRange(r));
      }
    }
    return ok;
  }

  // The copy asked for most recently, over every control of the page:
  // an earlier copy whose async write rejects after a later one must
  // not fall back over it (see copyText).
  let copySeq = 0;

  /**
   * Copy `text` to the clipboard: the async clipboard API first, then
   * `fallbackCopyText` when the API is missing, throws or rejects.  A
   * write that rejects only after a newer copy was asked for resolves
   * false instead of falling back: the fallback would replace the newer
   * text on the clipboard while the newer control shows it as copied.
   * Every same-page copy control (main.js, tips.js, this module and
   * the content context menu of the parent document) goes through
   * here; contentContextMenu.js keeps a copy of its own for the
   * sandboxed preview iframe, where this module is not loaded.
   *
   * @param {string} text What to place on the clipboard.
   * @param {Document} [doc] Owner document; defaults to the page's.
   * @returns {Promise<boolean>} Resolves true when either path succeeded.
   */
  function copyText(text, doc) {
    const d = doc || document;
    const seq = ++copySeq;
    const win =
      d.defaultView || (typeof window !== 'undefined' ? window : null);
    const nav = win ? win.navigator : null;
    if (
      !nav ||
      !nav.clipboard ||
      typeof nav.clipboard.writeText !== 'function'
    ) {
      return Promise.resolve(fallbackCopyText(text, d));
    }
    let written;
    try {
      written = nav.clipboard.writeText(text);
    } catch (_err) {
      return Promise.resolve(fallbackCopyText(text, d));
    }
    return Promise.resolve(written).then(
      () => true,
      () => (seq === copySeq ? fallbackCopyText(text, d) : false),
    );
  }

  /**
   * Make *btn* copy *text* on click and show the outcome on it for
   * 1.5 s: a check mark (`copied`) or, when both the async clipboard
   * and the execCommand fallback failed, a cross with a "Copy failed"
   * title (`copy-failed`), so the failure is never silent.  The button
   * gets the copy glyph now and back after the flash, with the title
   * it had when wired.  The click neither bubbles nor acts as a
   * default (a row's button must not open its row).  Every copy
   * control of the page (panels, sidebar rows, id chips, the
   * remote-URL bar, the tips sheet) goes through here.
   *
   * @param {HTMLButtonElement} btn The button.
   * @param {string|function(): string} text What the click copies, or
   *     a function yielding it at click time.
   * @param {function(HTMLButtonElement, boolean|null): void} [render]
   *     Paints the button instead of the glyphs: called with `true`
   *     after a successful copy, `false` after a failed one, and `null`
   *     now and when the flash reverts.
   */
  function wireCopyButton(btn, text, render) {
    const doc = btn.ownerDocument || document;
    const idleTitle = btn.title;
    function paintGlyph(ok) {
      if (ok === null) {
        btn.innerHTML = PANEL_COPY_SVG;
        btn.classList.remove('copied', 'copy-failed');
        if (idleTitle) btn.title = idleTitle;
        else btn.removeAttribute('title');
        return;
      }
      btn.innerHTML = ok ? PANEL_CHECK_SVG : PANEL_FAIL_SVG;
      btn.classList.toggle('copied', ok);
      btn.classList.toggle('copy-failed', !ok);
      btn.title = ok
        ? 'Copied'
        : 'Copy failed: select the text and copy it with the keyboard';
    }
    function paint(ok) {
      if (render) render(btn, ok);
      else paintGlyph(ok);
    }
    paint(null);
    // The revert timer is tracked per button and restarted on every
    // copy: a bare setTimeout let a rapid second click's flash be cut
    // short by the first click's stale timer.
    let flashTimer = null;
    // Each click takes a new generation; only the latest click's
    // clipboard outcome reaches the button, so a slow first copy that
    // fails cannot overwrite the check mark of a faster second one.
    let copyGen = 0;
    function revert() {
      flashTimer = null;
      paint(null);
    }
    function flash(ok, gen) {
      if (gen !== copyGen) return;
      paint(ok);
      if (flashTimer) clearTimeout(flashTimer);
      flashTimer = setTimeout(revert, 1500);
    }
    btn.addEventListener('click', e => {
      e.stopPropagation();
      e.preventDefault();
      const gen = ++copyGen;
      const value = typeof text === 'function' ? text() : text;
      copyText(String(value == null ? '' : value), doc).then(ok =>
        flash(ok, gen),
      );
    });
  }

  function addCopyButton(panelEl) {
    if (!panelEl || panelEl.querySelector(':scope > .panel-copy-btn')) return;
    panelEl.classList.add('copyable');
    const doc = panelEl.ownerDocument || document;
    const btn = doc.createElement('button');
    btn.type = 'button';
    btn.className = 'panel-copy-btn';
    btn.title = 'Copy panel text';
    btn.setAttribute('aria-label', 'Copy panel text');
    wireCopyButton(btn, panelText);
    panelEl.appendChild(btn);

    function panelText() {
      return normalise(getRawText(panelEl));
    }
  }

  /**
   * Add the per-panel Stop button to a tool-call panel, immediately
   * left of its copy button.
   *
   * The button exists on every tool-call panel; the stylesheet shows
   * it only while the panel's tool call is running (a `.tc` with
   * `data-start-ms` and no `data-time-done`, the same marks the
   * elapsed-time ticker uses), so it disappears by itself when the
   * tool result arrives or the task ends.  A click calls *onStop* and
   * puts the button in the `stopping` state; the state clears after
   * *resetMs* (default 5 s) so a tool that ignores the interrupt can
   * be asked again.
   *
   * @param {Element} panelEl The `.tc` tool-call panel.
   * @param {function(): void} onStop Sends the interrupt request.
   * @param {number} [resetMs] How long a click stays in the
   *     `stopping` state.
   * @returns {HTMLButtonElement|null} The button, or null when the
   *     panel already has one.
   */
  function addStopButton(panelEl, onStop, resetMs) {
    if (!panelEl || panelEl.querySelector(':scope > .panel-stop-btn'))
      return null;
    const doc = panelEl.ownerDocument || document;
    const btn = doc.createElement('button');
    btn.type = 'button';
    btn.className = 'panel-stop-btn';
    btn.title = 'Stop this tool call';
    btn.setAttribute('aria-label', 'Stop this tool call');
    btn.innerHTML = PANEL_STOP_SVG;
    let resetTimer = null;
    function clearStopping() {
      resetTimer = null;
      btn.classList.remove('stopping');
      btn.disabled = false;
    }
    btn.addEventListener('click', e => {
      e.stopPropagation();
      e.preventDefault();
      if (btn.classList.contains('stopping')) return;
      btn.classList.add('stopping');
      btn.disabled = true;
      if (resetTimer) clearTimeout(resetTimer);
      resetTimer = setTimeout(
        clearStopping,
        typeof resetMs === 'number' ? resetMs : 5000,
      );
      onStop();
    });
    btn._kissClearStopping = function () {
      if (resetTimer) clearTimeout(resetTimer);
      clearStopping();
    };
    panelEl.appendChild(btn);
    return btn;
  }

  // panelts-coverage:start
  function formatEventTs(ts) {
    const n = Number(ts);
    if (!isFinite(n) || n <= 0) return '';
    const d = new Date(n);
    if (!isFinite(d.getTime())) return '';
    const day = d.toLocaleDateString([], {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
    });
    const time = d.toLocaleTimeString([], {
      hour: 'numeric',
      minute: '2-digit',
      second: '2-digit',
    });
    return day + ' ' + time;
  }

  function ensurePanelFoot(panelEl) {
    const doc = panelEl.ownerDocument || document;
    let bar = null;
    for (let i = panelEl.children.length - 1; i >= 0; i--) {
      const c = panelEl.children[i];
      if (c.classList && c.classList.contains('panel-time')) {
        bar = c;
        break;
      }
    }
    if (!bar) {
      bar = doc.createElement('div');
      bar.className = 'panel-time';
      panelEl.appendChild(bar);
    }
    if (!panelEl._kissPanelFootObs) {
      const found = bar;
      const obs = new doc.defaultView.MutationObserver(() => {
        if (
          found.parentNode === panelEl &&
          found !== panelEl.lastElementChild
        ) {
          panelEl.appendChild(found);
        }
      });
      obs.observe(panelEl, {childList: true});
      panelEl._kissPanelFootObs = obs;
    }
    return bar;
  }

  function addPanelTimestamp(panelEl, ts) {
    if (!panelEl) return null;
    const label = formatEventTs(ts);
    if (!label) return null;
    const existing = panelEl.querySelector(':scope > .panel-time > .panel-ts');
    if (existing) return existing;
    const bar = ensurePanelFoot(panelEl);
    const doc = panelEl.ownerDocument || document;
    const span = doc.createElement('span');
    span.className = 'panel-ts';
    span.textContent = label;
    span.title = new Date(Number(ts)).toLocaleString();
    bar.insertBefore(span, bar.firstChild);
    return span;
  }
  // panelts-coverage:end

  function formatCallCost(cost) {
    const n = Number(cost);
    if (!isFinite(n) || n < 0) return '';
    if (n === 0) return '$0';
    if (n < 0.0001) return '<$0.0001';
    return '$' + n.toFixed(4);
  }

  /**
   * Show the USD cost of the model call(s) a thoughts panel holds, right
   * after the panel's time label (an ``llm_call`` event).  Idempotent:
   * a later call for the same panel replaces the text.  *calls* (default
   * 1) is how many model calls *cost* sums, for the tooltip.
   */
  function setPanelCost(panelEl, cost, model, calls) {
    if (!panelEl) return null;
    const label = formatCallCost(cost);
    if (!label) return null;
    const n = Number(calls) > 1 ? Number(calls) : 1;
    const bar = ensurePanelFoot(panelEl);
    const doc = panelEl.ownerDocument || document;
    let span = bar.querySelector(':scope > .panel-cost');
    if (!span) {
      span = doc.createElement('span');
      span.className = 'panel-cost';
      const ts = bar.querySelector(':scope > .panel-ts');
      if (ts && ts.nextSibling) bar.insertBefore(span, ts.nextSibling);
      else if (ts) bar.appendChild(span);
      else bar.insertBefore(span, bar.firstChild);
    }
    span.textContent = label;
    span.title =
      (n > 1
        ? 'Cost of the ' + n + ' model calls in this panel'
        : 'Cost of this model call') + (model ? ' (' + model + ')' : '');
    return span;
  }

  // getRawText, fallbackCopyText, formatEventTs and formatCallCost are
  // exported for the tests only; the app reaches them through the
  // other entries.
  const api = {
    shouldSkip: shouldSkip,
    isInline: isInline,
    getRawText: getRawText,
    formattedTextFromNode: formattedTextFromNode,
    wireCopyButton: wireCopyButton,
    addCopyButton: addCopyButton,
    addStopButton: addStopButton,
    fallbackCopyText: fallbackCopyText,
    copyText: copyText,
    formatEventTs: formatEventTs,
    ensurePanelFoot: ensurePanelFoot,
    addPanelTimestamp: addPanelTimestamp,
    formatCallCost: formatCallCost,
    setPanelCost: setPanelCost,
  };

  if (root && typeof root === 'object') {
    root.PanelCopy = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : null);
