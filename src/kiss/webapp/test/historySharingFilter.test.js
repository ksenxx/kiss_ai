// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of the Sharing row of the Chats panel's
// Filter and group menu (media/chat.html, media/main.js): All, Owner
// or Shared by others.  The daemon applies the choice: it travels as
// `scope` ('', 'mine', 'shared') in every getHistory the page sends,
// the first page, a search and the pages a scroll asks for; a change
// refetches page one and leaves the rows on show until the answer
// replaces them (the daemon alone knows who may see what); the view
// under a scope is neither painted from nor written to the page-one
// cache.
//
// The rows of an unfolded project carry the scope too
// (historyProjects.test.js), and the choice says whose projects the
// list shows: Owner the user's own, Shared by others those another
// user shared with them.  The list changes with the daemon's answer,
// its rows and its projects together.

'use strict';

const assert = require('assert');
const {makePage, send, ofType} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {
  visibleTitles,
  lastGetHistory,
  finishedSession,
  sendHistory,
  filterRowValue,
  filterOptions,
  tickedFilterOptions,
  pressFilterOption,
} = require('./history_helpers');

const windows = [];
const {test, report} = makeRunner({windows});

const CACHE_KEY = 'sorcar-history-page1';

const MINE = finishedSession(1, 'my task', {access: 'owner', shared_by: ''});
const THEIRS = finishedSession(2, 'her task', {
  access: 'read',
  shared_by: 'alice@example.com',
});

/** A page with the Chats panel open (a closed panel refetches nothing). */
function openPage() {
  const page = makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['projects.js'],
    sourceUrl: 'sharing-main.js',
  });
  windows.push(page.win);
  page.win.document.getElementById('sidebar').classList.add('open');
  return page;
}

/** A project as the daemon lists it for the user: `marks` say whose it is. */
function project(id, name, marks) {
  const created = 1_700_000_000;
  return Object.assign(
    {
      id,
      name,
      description: '',
      settings: {},
      isPinned: false,
      createdAt: created,
      updatedAt: created,
    },
    marks,
  );
}

const PAPER = project('p1', 'Paper', {access: 'owner', sharedBy: '', sharedWith: 0});
const SITE = project('p2', 'Site', {
  access: 'full',
  sharedBy: 'alice@example.com',
  sharedWith: 0,
});

/** The names of the projects the list shows, sorted. */
function listedProjects(win) {
  return Array.from(
    win.document.querySelectorAll('#history-list .history-project-title'),
    t => t.textContent,
  ).sort();
}

/** The fold button of the listed project `id`. */
function foldButton(win, id) {
  return win.document.querySelector(
    '.history-project[data-project-id="' + id + '"] .history-project-collapse',
  );
}

/** Answer the page's last request for the rows of project `id` with `sessions`. */
function sendProjectRows(win, posted, id, sessions) {
  const req = ofType(posted, 'getHistory')
    .filter(m => m.project === id)
    .pop();
  send(win, {
    type: 'history',
    project: id,
    offset: 0,
    limit: req.limit,
    generation: req.generation,
    sessions,
  });
}

/** Whether the Filter and group button marks a filter as on. */
function filtered(win) {
  return win.document
    .getElementById('history-filter-btn')
    .classList.contains('is-filtered');
}

test('the choice travels as the scope of a refetch and the daemon decides the rows', () => {
  const {win, posted} = openPage();
  sendHistory(win, posted, [MINE, THEIRS]);
  assert.deepStrictEqual(filterOptions(win, 'sharing'), ['All', 'Owner', 'Shared by others']);
  assert.deepStrictEqual(tickedFilterOptions(win, 'sharing'), ['All']);
  assert.deepStrictEqual([filtered(win), filterRowValue(win, 'sharing')], [false, 'All']);
  assert.strictEqual(lastGetHistory(posted), undefined, 'no request yet');

  pressFilterOption(win, 'sharing', 'Shared by others');
  let req = lastGetHistory(posted);
  assert.deepStrictEqual(
    [req.scope, req.offset, req.query, req.tag, req.machine, req.workDir],
    ['shared', 0, '', '', '', ''],
  );
  assert.deepStrictEqual(tickedFilterOptions(win, 'sharing'), ['Shared by others']);
  assert.deepStrictEqual(
    [filtered(win), filterRowValue(win, 'sharing')],
    [true, 'Shared by others'],
  );
  // The page hides no row on its own account: what the daemon answers
  // is the view.
  assert.deepStrictEqual(visibleTitles(win), ['her task', 'my task']);
  sendHistory(win, posted, [THEIRS]);
  assert.deepStrictEqual(visibleTitles(win), ['her task']);

  pressFilterOption(win, 'sharing', 'Owner');
  req = lastGetHistory(posted);
  assert.deepStrictEqual([req.scope, req.offset], ['mine', 0]);
  assert.deepStrictEqual([filtered(win), filterRowValue(win, 'sharing')], [true, 'Owner']);
  sendHistory(win, posted, [MINE]);
  assert.deepStrictEqual(visibleTitles(win), ['my task']);

  pressFilterOption(win, 'sharing', 'All');
  req = lastGetHistory(posted);
  assert.deepStrictEqual([req.scope, req.offset], ['', 0]);
  assert.deepStrictEqual([filtered(win), filterRowValue(win, 'sharing')], [false, 'All']);
  sendHistory(win, posted, [MINE, THEIRS]);
  assert.deepStrictEqual(visibleTitles(win), ['her task', 'my task']);
});

test('the scope rides on a search and on the pages a scroll asks for', () => {
  const {win, posted} = openPage();
  pressFilterOption(win, 'sharing', 'Shared by others');
  const search = win.document.getElementById('history-search');
  search.value = 'parser';
  search.dispatchEvent(new win.Event('input', {bubbles: true}));
  let req = lastGetHistory(posted);
  assert.deepStrictEqual([req.query, req.scope, req.offset], ['parser', 'shared', 0]);

  // A full page: the list believes that more rows exist, and a scroll
  // to its end asks for them under the same scope.
  const page = [];
  for (let i = 0; i < 50; i++) {
    page.push(finishedSession(i + 10, 'task ' + i, {access: 'read', shared_by: 'a@x.org'}));
  }
  sendHistory(win, posted, page);
  const list = win.document.getElementById('history-list');
  Object.defineProperty(list, 'scrollHeight', {value: 1000, configurable: true});
  Object.defineProperty(list, 'clientHeight', {value: 500, configurable: true});
  list.scrollTop = 600;
  list.dispatchEvent(new win.Event('scroll'));
  req = lastGetHistory(posted);
  assert.deepStrictEqual([req.query, req.scope, req.offset], ['parser', 'shared', 50]);

  // A refresh (task news) asks for the view again, under its scope.
  const before = ofType(posted, 'getHistory').length;
  sendHistory(win, posted, [], {offset: 50});
  send(win, {type: 'tasks_updated'});
  assert.ok(ofType(posted, 'getHistory').length > before, 'the news refetches');
  req = lastGetHistory(posted);
  assert.deepStrictEqual([req.query, req.scope, req.offset], ['parser', 'shared', 0]);
});

test('a view under a scope is not the plain view the next visit paints from storage', () => {
  const {win, posted} = openPage();
  sendHistory(win, posted, [MINE, THEIRS]);
  const plainView = win.localStorage.getItem(CACHE_KEY);
  assert.deepStrictEqual(
    JSON.parse(plainView).sessions.map(s => s.title),
    ['my task', 'her task'],
  );
  pressFilterOption(win, 'sharing', 'Shared by others');
  sendHistory(win, posted, [THEIRS]);
  assert.deepStrictEqual(visibleTitles(win), ['her task']);
  assert.strictEqual(win.localStorage.getItem(CACHE_KEY), plainView);
});

test('the choice lists whose projects: the user’s own, those others shared, or all', () => {
  const {win, posted} = openPage();
  // Her project holds no chat yet, so every row the user sees is theirs.
  send(win, {type: 'projects', projects: [PAPER, SITE], chatProjects: {}});
  sendHistory(win, posted, [MINE]);
  assert.deepStrictEqual(listedProjects(win), ['Paper', 'Site']);

  // The projects stay, as the rows do, until the daemon has answered;
  // an answer that holds the very rows on show still changes them.
  pressFilterOption(win, 'sharing', 'Owner');
  assert.deepStrictEqual(listedProjects(win), ['Paper', 'Site']);
  sendHistory(win, posted, [MINE]);
  assert.deepStrictEqual(listedProjects(win), ['Paper']);
  assert.deepStrictEqual(visibleTitles(win), ['my task']);

  pressFilterOption(win, 'sharing', 'Shared by others');
  sendHistory(win, posted, []);
  assert.deepStrictEqual(listedProjects(win), ['Site']);
  assert.deepStrictEqual(visibleTitles(win), []);

  pressFilterOption(win, 'sharing', 'All');
  sendHistory(win, posted, [MINE]);
  assert.deepStrictEqual(listedProjects(win), ['Paper', 'Site']);

  // A daemon that knows no sharing marks no project and applies no
  // scope: its projects stay listed, as its rows do.
  send(win, {type: 'projects', projects: [project('p3', 'Notes')], chatProjects: {}});
  for (const choice of ['Owner', 'Shared by others']) {
    pressFilterOption(win, 'sharing', choice);
    sendHistory(win, posted, [MINE]);
    assert.deepStrictEqual(listedProjects(win), ['Notes'], choice);
  }
});

test('a project the choice leaves out folds, and the user’s chat in it is listed by its day', () => {
  const {win, posted} = openPage();
  // Her chat is in her project, and so is one the user started there:
  // that one is the user's own.
  const hers = finishedSession(2, 'her task', {
    access: 'full',
    shared_by: 'alice@example.com',
  });
  const mineInHers = finishedSession(3, 'my task in her project', {
    access: 'owner',
    shared_by: '',
  });
  const inPaper = finishedSession(4, 'paper task', {access: 'owner', shared_by: ''});
  send(win, {
    type: 'projects',
    projects: [PAPER, SITE],
    chatProjects: {'chat-2': 'p2', 'chat-3': 'p2', 'chat-4': 'p1'},
  });
  sendHistory(win, posted, [MINE, hers, mineInHers, inPaper]);
  foldButton(win, 'p2').click();
  sendProjectRows(win, posted, 'p2', [hers, mineInHers]);
  assert.deepStrictEqual(visibleTitles(win), [
    'her task',
    'my task',
    'my task in her project',
  ]);

  // Owner, the rows of her unfolded project arriving ahead of the
  // list's: her project goes, and the user's chat in it stays on show.
  pressFilterOption(win, 'sharing', 'Owner');
  sendProjectRows(win, posted, 'p2', [mineInHers]);
  sendHistory(win, posted, [MINE, mineInHers, inPaper]);
  assert.deepStrictEqual(listedProjects(win), ['Paper']);
  assert.deepStrictEqual(visibleTitles(win), ['my task', 'my task in her project']);

  // Shared by others, the list's rows arriving first: the user's
  // unfolded project goes, and its late rows are not wanted.
  foldButton(win, 'p1').click();
  sendProjectRows(win, posted, 'p1', [inPaper]);
  assert.deepStrictEqual(visibleTitles(win), [
    'my task',
    'my task in her project',
    'paper task',
  ]);
  pressFilterOption(win, 'sharing', 'Shared by others');
  sendHistory(win, posted, [hers]);
  sendProjectRows(win, posted, 'p1', []);
  assert.deepStrictEqual(listedProjects(win), ['Site']);
  assert.deepStrictEqual(visibleTitles(win), []);

  // All again: both are listed, folded, and neither asks for its rows.
  const from = posted.length;
  pressFilterOption(win, 'sharing', 'All');
  sendHistory(win, posted, [MINE, hers, mineInHers, inPaper]);
  assert.deepStrictEqual(listedProjects(win), ['Paper', 'Site']);
  assert.deepStrictEqual(
    ['p1', 'p2'].map(id => foldButton(win, id).getAttribute('aria-expanded')),
    ['false', 'false'],
  );
  assert.deepStrictEqual(
    ofType(posted.slice(from), 'getHistory').map(m => m.project || ''),
    [''],
  );
  assert.deepStrictEqual(visibleTitles(win), ['my task']);
});

report('historySharingFilter');
