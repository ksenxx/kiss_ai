// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Helpers shared by the suites of the side panel's sections
// (metaPanelSections*.test.js): a chat page with its section bodies
// laid out, and how a section, its body, its tabs and the separator
// after it stand.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  click,
  stubRaf,
  fakeMatchMedia,
  flushMicrotasks,
} = require('./simplify2_harness');

// A third panel, added the way chat.html documents it: one more
// section (header with a toggle, a body) plus its resizer.
const EXTRA_SECTION =
  '<section class="meta-section" id="meta-section-extra">' +
  '<div class="sidebar-hdr meta-section-hdr">' +
  '<button type="button" class="meta-section-toggle" aria-expanded="true" ' +
  'aria-controls="meta-extra-body"><span>Extra</span></button></div>' +
  '<div id="meta-extra-body" class="meta-section-body"><p>extra</p></div>' +
  '</section>' +
  '<div class="meta-section-resizer" role="separator" aria-orientation="horizontal" ' +
  'aria-label="Resize the Extra section" tabindex="0"></div>';

const pages = [];

/**
 * Lay out the section bodies, which jsdom does not: a body that shares
 * the panel is *height* px tall and a dragged one as tall as its fixed
 * flex-basis, as in a panel with room for both.  Every other element
 * keeps jsdom's empty geometry.
 */
function layOutSectionBodies(win, height) {
  const proto = win.Element.prototype;
  const jsdomRect = proto.getBoundingClientRect;
  proto.getBoundingClientRect = function () {
    if (!this.classList.contains('meta-section-body'))
      return jsdomRect.call(this);
    const h =
      this.style.flexGrow === '0' ? parseFloat(this.style.flexBasis) : height;
    return {top: 0, bottom: h, height: h, left: 0, right: 300, width: 300};
  };
}

/**
 * Boot a chat page.  *storage* pre-seeds localStorage before main.js
 * runs (so a stored collapse state or height is restored at boot);
 * `url: null` opens an OPAQUE origin, where jsdom's localStorage throws
 * SecurityError exactly as a browser's does; *extraSection* adds a
 * third section the way chat.html documents it; *bodyHeight* lays the
 * section bodies out that tall (layOutSectionBodies) instead of
 * leaving them jsdom's 0px.
 */
function makePage(opts) {
  const {
    storage = {},
    url = 'https://localhost/',
    extraSection = false,
    tips = undefined,
    bodyHeight = 0,
  } = opts || {};
  // jsdom has no ResizeObserver: record the observers so a test can
  // fire a panel resize by hand.
  const observers = [];
  function beforeScripts(win) {
    pages.push(win);
    if (extraSection)
      win.document
        .getElementById('meta-panel')
        .insertAdjacentHTML('beforeend', EXTRA_SECTION);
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

function el(win, id) {
  return win.document.getElementById(id);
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

/** The sections that fold together: every one but the pinned Recommendations. */
function foldable(win) {
  return sections(win).filter(
    s => !s.classList.contains('meta-section-pinned'),
  );
}

/** A section's state: its class and, where it has a toggle, what that says. */
function assertExpanded(section, expanded) {
  assert.strictEqual(
    section.classList.contains('collapsed'),
    !expanded,
    section.id + ' collapsed class',
  );
  const toggle = toggleOf(section);
  if (toggle)
    assert.strictEqual(
      toggle.getAttribute('aria-expanded'),
      expanded ? 'true' : 'false',
      section.id + ' aria-expanded',
    );
}

/**
 * A body's layout from its inline flex: 'equal' (an equal share,
 * flex-grow 1, basis 0) or '<px>' (a dragged height).
 */
function bodyLayout(body) {
  if (body.style.flexGrow === '1') {
    assert.strictEqual(body.style.flexBasis, '0px');
    return 'equal';
  }
  assert.strictEqual(body.style.flexGrow, '0');
  return body.style.flexBasis;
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

/**
 * Take the panel's first section (#meta-users), the workspace's (Apps
 * · Explorer · Source Control) and Connectors · Schedule · Spend out
 * of the stack (the `hidden` attribute, which the page watches to
 * re-apply the layout), leaving only Skills · Extensions · Plugins:
 * the page itself keeps Recommendations hidden until its machine has
 * answered.
 * (Skills · Extensions · Plugins is the section left because it is
 * the same, with its one body, on the released page and on the whole
 * product, whose #meta-users has three panes.)
 */
async function hideGlobalSections(win) {
  for (const id of ['meta-users', 'meta-explorer', 'meta-apps'])
    el(win, id).hidden = true;
  await flushMicrotasks();
}

/** The tabs of a tabbed section, in the order of its strip. */
function tabsOf(section) {
  return Array.from(section.querySelectorAll('.meta-tabs > .meta-tab'));
}

/**
 * *tab* is the picked one of its section: the strip's selected tab
 * and its one Tab stop, its pane alone on show, and of what names a
 * pane (data-pane: a header button, a search row) only what names
 * that one.
 */
function assertTabPicked(win, tab) {
  const section = tab.closest('.meta-section');
  const paneId = tab.getAttribute('aria-controls');
  for (const other of tabsOf(section)) {
    const picked = other === tab;
    assert.strictEqual(
      other.getAttribute('aria-selected'),
      String(picked),
      other.id + ' aria-selected',
    );
    assert.strictEqual(other.tabIndex, picked ? 0 : -1, other.id + ' tabindex');
    assert.strictEqual(
      el(win, other.getAttribute('aria-controls')).hidden,
      !picked,
      other.id + ' pane',
    );
  }
  for (const part of section.querySelectorAll('[data-pane]'))
    assert.strictEqual(
      part.hidden,
      part.dataset.pane !== paneId,
      part.id + ' shows with ' + part.dataset.pane,
    );
}

module.exports = {
  pages,
  makePage,
  el,
  toggleOf,
  resizerAfter,
  sections,
  foldable,
  assertExpanded,
  bodyLayout,
  assertResizer,
  showTaskUpdate,
  startOnChat,
  hideGlobalSections,
  tabsOf,
  assertTabPicked,
};
