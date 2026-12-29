// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Helpers shared by the suites of the side panel's sections
// (metaPanelSections*.test.js): a chat page with its section bodies
// laid out, and how a section, its body and its separator stand.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  byId,
  send,
  click,
  stubRaf,
  fakeMatchMedia,
} = require('./simplify2_harness');

// A third panel, added the way chat.html documents it: one more
// section (a body and, as it folds, a fold button that names what a
// press does) plus its resizer.
const EXTRA_SECTION =
  '<section class="meta-section" id="meta-section-extra">' +
  '<div class="meta-section-top">' +
  '<button type="button" class="meta-section-toggle" aria-expanded="true" ' +
  'aria-controls="meta-extra-body" aria-label="Collapse Extra" ' +
  'data-tooltip="Collapse Extra" data-folds="Collapse Extra" ' +
  'data-unfolds="Show Extra"></button></div>' +
  '<div id="meta-extra-body" class="meta-section-body"><p>extra</p></div>' +
  '</section>' +
  '<div class="meta-section-resizer" role="separator" aria-orientation="horizontal" ' +
  'aria-label="Resize the Extra section" tabindex="0"></div>';

const pages = [];
// How tall layOutSectionBodies lays out the body of a folded section:
// the one line it still shows.
const FOLDED_BODY_HEIGHT = 40;

/**
 * Lay out the section bodies, which jsdom does not: a body that shares
 * the panel is *height* px tall, a dragged one as tall as its fixed
 * flex-basis, as in a panel with room for both, and the body of a
 * folded section (`flex: none`) as tall as its one line.  Every other
 * element keeps jsdom's empty geometry.
 */
function layOutSectionBodies(win, height) {
  const proto = win.Element.prototype;
  const jsdomRect = proto.getBoundingClientRect;
  proto.getBoundingClientRect = function () {
    if (!this.classList.contains('meta-section-body'))
      return jsdomRect.call(this);
    const {flexGrow, flexBasis} = this.style;
    const h =
      flexBasis === 'auto'
        ? FOLDED_BODY_HEIGHT
        : flexGrow === '0'
          ? parseFloat(flexBasis)
          : height;
    return {top: 0, bottom: h, height: h, left: 0, right: 300, width: 300};
  };
}

/**
 * Boot a chat page.  *storage* pre-seeds localStorage before main.js
 * runs (so a stored collapse state or height is restored at boot);
 * `url: null` opens an OPAQUE origin, where jsdom's localStorage throws
 * SecurityError exactly as a browser's does; *extraSection* adds a
 * third section the way chat.html documents it; *preparePanel* can
 * supply a page variant before the scripts attach their controls;
 * *bodyHeight* lays the bodies out that tall (layOutSectionBodies) instead of
 * leaving them jsdom's 0px.
 */
function makePage(opts) {
  const {
    storage = {},
    url = 'https://localhost/',
    extraSection = false,
    preparePanel,
    tips = undefined,
    bodyHeight = 0,
  } = opts || {};
  // jsdom has no ResizeObserver: record the observers so a test can
  // fire a panel resize by hand.
  const observers = [];
  function beforeScripts(win) {
    pages.push(win);
    const panel = win.document.getElementById('meta-panel');
    if (extraSection) panel.insertAdjacentHTML('beforeend', EXTRA_SECTION);
    if (preparePanel) preparePanel(panel);
    if (url) {
      for (const [k, v] of Object.entries(storage))
        win.localStorage.setItem(k, v);
    }
    stubRaf(win);
    win.ResizeObserver = class {
      constructor(fn) {
        this.fn = fn;
        observers.push(this);
      }
      observe(target) {
        this.target = target;
      }
    };
    fakeMatchMedia(win, true);
    if (bodyHeight) layOutSectionBodies(win, bodyHeight);
    // The page embeds the daemon's tips bootstrap (with the running
    // version) before main.js runs; *tips* stands in for it.
    if (tips !== undefined) win.__TIPS__ = tips;
  }
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    url,
    beforeScripts,
    extraScripts: ['marked.min.js'],
    sourceUrl: 'metasections-main.js',
  });
  return {win, posted, observers};
}

function toggleOf(section) {
  return section.querySelector('.meta-section-toggle');
}

/** The .meta-section-resizer right after *section*. */
function resizerAfter(section) {
  const r = section.nextElementSibling;
  assert.ok(r && r.classList.contains('meta-section-resizer'));
  return r;
}

function sections(win) {
  return Array.from(
    win.document.querySelectorAll('#meta-panel > .meta-section'),
  );
}

/**
 * A foldable section's state: its class, what its fold button says
 * (aria-expanded) and what the button and its tooltip are named for,
 * the press that comes next (the button's data-unfolds while the
 * section is folded, its data-folds otherwise).
 */
function assertExpanded(section, expanded) {
  assert.strictEqual(
    section.classList.contains('collapsed'),
    !expanded,
    section.id + ' collapsed class',
  );
  const toggle = toggleOf(section);
  assert.strictEqual(
    toggle.getAttribute('aria-expanded'),
    String(expanded),
    section.id + ' aria-expanded',
  );
  const name = expanded ? toggle.dataset.folds : toggle.dataset.unfolds;
  assert.ok(name, section.id + ' names its next press');
  assert.deepStrictEqual(
    [toggle.getAttribute('aria-label'), toggle.dataset.tooltip],
    [name, name],
    section.id + ' fold button name',
  );
}

/**
 * A section that cannot fold, as the Apps: it has no fold button and
 * is not `collapsed`.
 */
function assertNeverFolds(section) {
  assert.strictEqual(
    toggleOf(section),
    null,
    section.id + ' has no fold button',
  );
  assert.ok(
    !section.classList.contains('collapsed'),
    section.id + ' is not folded',
  );
}

/**
 * A body's share of free space (3 or 1), its dragged height in px, or
 * 'folded' for the body of a folded section, which is as tall as what
 * it still shows (`flex: none`).
 */
function bodyLayout(body) {
  const {flexGrow, flexShrink, flexBasis} = body.style;
  if (flexBasis === 'auto') {
    assert.deepStrictEqual([flexGrow, flexShrink], ['0', '0']);
    return 'folded';
  }
  assert.strictEqual(flexShrink, '1');
  if (flexGrow === '0') return flexBasis;
  assert.strictEqual(flexBasis, '0px');
  return Number(flexGrow);
}

function assertResizer(r, state) {
  const actual = r.hidden
    ? 'hidden'
    : r.classList.contains('static')
      ? 'static'
      : 'handle';
  assert.strictEqual(actual, state, r.getAttribute('aria-label') + ' state');
  assert.strictEqual(
    r.getAttribute('aria-disabled'),
    state === 'handle' ? 'false' : 'true',
  );
  assert.strictEqual(r.tabIndex, state === 'handle' ? 0 : -1);
}

/**
 * Show *html* as the progress of the page's running task: the task
 * starts, the reader opens its Task Info line in the chat (the
 * progress is asked of the daemon only while that line is open) and
 * the daemon answers the poll.
 */
function showTaskUpdate(wv, html) {
  const win = wv.win;
  send(win, {type: 'configData', config: {}, apiKeys: {}});
  send(win, {type: 'status', running: true});
  send(win, {type: 'setTaskText', text: 'the task'});
  send(win, {type: 'clear', chat_id: 'chat-1'});
  click(win, win.document.querySelector('#output > #task-info > .tc-h'));
  const poll = wv.posted.filter(m => m.type === 'getTaskUpdate').pop();
  assert.ok(poll, 'a getTaskUpdate poll must have fired');
  send(win, {
    type: 'taskUpdate',
    tabId: poll.tabId,
    token: poll.token,
    taskId: 'task-1',
    exists: true,
    sig: 'sig-1',
    content: html,
    error: '',
    running: false,
    cost: 0,
    updatedAt: 0,
  });
}

/**
 * Register chat tab *tabId* (its status known, so the next running
 * status counts as a start) and start a task in it, the way the daemon
 * does for a prompt the user submits.
 */
function startOnChat(win, tabId) {
  send(win, {
    type: 'tabs_state',
    tabs: [{tabId, chatId: 'chat-' + tabId, title: tabId, workDir: '/ws'}],
  });
  send(win, {type: 'task_events', tabId, task: 'the task', events: []});
  send(win, {type: 'status', running: true, tabId, startTs: 1});
}

module.exports = {
  pages,
  makePage,
  el: byId,
  toggleOf,
  resizerAfter,
  sections,
  assertExpanded,
  assertNeverFolds,
  bodyLayout,
  assertResizer,
  showTaskUpdate,
  startOnChat,
};
