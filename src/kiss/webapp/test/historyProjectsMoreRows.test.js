// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) test of the project panels of the Chats list
// (historyProjects.test.js) for the pages of a project's rows: a panel
// whose page was a full one ends with "Show more chats", a refresh asks
// for every row the panel holds, and the WORKDIR filter narrows a
// project's rows as it does the list's.

'use strict';

const assert = require('assert');
const {send, click, byId} = require('./simplify2_harness');
const {makeRunner} = require('./ui_antipattern_harness');
const {pressFilterOption, selectFilter} = require('./history_helpers');
const {
  windows,
  PAGE,
  PAPER,
  openList,
  projectRequests,
  projectGeneration,
  pageRequest,
  sendStream,
  sendProjectPage,
  answerRequest,
  rowsOf,
  pageOf,
  rowCount,
  moreRows,
  panelOf,
  press,
  shape,
} = require('./historyProjects_helpers');

const {test, report} = makeRunner({windows});

test('a panel whose page was a full one ends with "Show more chats"; a refresh asks for every row it holds', () => {
  const first = pageOf('a', 1000);
  const second = pageOf('b', 800);
  const inPaper = {c1: 'p1', c2: 'p1'};
  for (const row of first.concat(second)) inPaper[row.id] = 'p1';
  const {win, posted} = openList([PAPER], inPaper, []);
  // A project is listed while there is no task at all.
  assert.deepStrictEqual(shape(win), ['sep:Projects', 'project:p1']);
  // Group by: Chat has nothing to list then; Project brings the panel back.
  pressFilterOption(win, 'group', 'Chat');
  assert.strictEqual(
    byId(win, 'history-list').textContent.trim(),
    'No chats yetPress New and type a task.',
  );
  pressFilterOption(win, 'group', 'Project');
  assert.deepStrictEqual(shape(win), ['sep:Projects', 'project:p1']);
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', first);
  const body = panelOf(win, 'p1').querySelector('.history-project-body');
  assert.strictEqual(moreRows(win, 'p1').textContent, 'Show more chats');
  assert.strictEqual(body.lastElementChild, moreRows(win, 'p1'), 'after the chats');
  assert.strictEqual(rowCount(win, 'p1'), PAGE);

  // It asks for the page after the rows held.  A full page keeps the
  // button, and the keyboard on it.
  let from = posted.length;
  moreRows(win, 'p1').focus();
  click(win, moreRows(win, 'p1'));
  assert.deepStrictEqual(projectRequests(posted, from), [
    pageRequest(posted, 'p1', '', PAGE, PAGE),
  ]);
  sendProjectPage(win, posted, 'p1', second, PAGE);
  assert.strictEqual(rowCount(win, 'p1'), 2 * PAGE);
  assert.strictEqual(win.document.activeElement, moreRows(win, 'p1'));
  assert.strictEqual(
    panelOf(win, 'p1').querySelector('.history-project-body').lastElementChild,
    moreRows(win, 'p1'),
    'still after the chats',
  );
  // A page that does not continue the rows held (it was asked for
  // twice, or before they were replaced) is dropped.
  sendProjectPage(win, posted, 'p1', second, PAGE);
  sendProjectPage(win, posted, 'p1', second, 3 * PAGE);
  assert.strictEqual(rowCount(win, 'p1'), 2 * PAGE);

  // A refresh asks for every row held, in one page: the same rows
  // leave the list as it is, with what "Show more chats" added.
  from = posted.length;
  send(win, {type: 'tasks_updated'});
  assert.deepStrictEqual(projectRequests(posted, from), [
    pageRequest(posted, 'p1', '', 0, 2 * PAGE),
  ]);
  const chat = win.document.querySelector('.history-chat-group[data-chat-id="b-0"]');
  assert.ok(chat);
  sendProjectPage(win, posted, 'p1', first.concat(second), 0, 2 * PAGE);
  assert.strictEqual(
    win.document.querySelector('.history-chat-group[data-chat-id="b-0"]'),
    chat,
  );
  assert.ok(moreRows(win, 'p1'));

  // A page with fewer rows than were asked for is the last: the button
  // goes, and the keyboard focus it held with it.
  moreRows(win, 'p1').focus();
  click(win, moreRows(win, 'p1'));
  sendProjectPage(win, posted, 'p1', rowsOf('c2', 600, 1), 2 * PAGE);
  assert.strictEqual(rowCount(win, 'p1'), 2 * PAGE + 1);
  assert.strictEqual(moreRows(win, 'p1'), null);
  assert.ok(!byId(win, 'history-list').contains(win.document.activeElement));

  // A refresh that brings other rows replaces the rows held.
  send(win, {type: 'tasks_updated'});
  sendProjectPage(win, posted, 'p1', rowsOf('c1', 1000, 2), 0, 2 * PAGE + 1);
  assert.deepStrictEqual(shape(win), [
    'sep:Projects',
    'project:p1{chat:c1[task 1000,task 999]}',
  ]);

  // The WORKDIR filter narrows a project's rows as it does the list's.
  sendStream(win, posted, [], {workDirs: ['/work/ws', '/work/other']});
  from = posted.length;
  const unfiltered = projectGeneration(posted, 'p1', 0, 2 * PAGE + 1);
  selectFilter(win, 'hf-workdir', '/work/other');
  assert.deepStrictEqual(projectRequests(posted, from), [
    pageRequest(posted, 'p1', '/work/other', 0, PAGE),
  ]);
  sendProjectPage(win, posted, 'p1', []);
  assert.deepStrictEqual(shape(win), ['sep:Projects', 'project:p1{No matching chats}']);
  // The answer to a request of the view before the filter, coming
  // late, is not this view's: the panel keeps this view's rows.
  send(win, {
    type: 'history',
    project: 'p1',
    offset: 0,
    limit: PAGE,
    generation: unfiltered,
    sessions: rowsOf('c1', 1000, 2),
  });
  assert.strictEqual(rowCount(win, 'p1'), 0);

  // The filter lifted, the project's rows are asked for anew and are
  // back.
  from = posted.length;
  selectFilter(win, 'hf-workdir', '');
  assert.deepStrictEqual(projectRequests(posted, from), [
    pageRequest(posted, 'p1', '', 0, PAGE),
  ]);
  sendProjectPage(win, posted, 'p1', rowsOf('c1', 1000, 2));
  assert.strictEqual(rowCount(win, 'p1'), 2);
  // A refresh that brings none: a project with no chat says so, where
  // no filter is on.
  send(win, {type: 'tasks_updated'});
  sendProjectPage(win, posted, 'p1', []);
  assert.deepStrictEqual(shape(win), ['sep:Projects', 'project:p1{No chats yet}']);

  // The last project gone, with no task at all: nothing to list.
  send(win, {type: 'projects', projects: [], chatProjects: {}});
  assert.strictEqual(
    byId(win, 'history-list').textContent.trim(),
    'No chats yetPress New and type a task.',
  );
});

test("task news neither starves a project's page nor drops a Show more chats on its way", () => {
  const first = pageOf('a', 1000);
  const second = pageOf('b', 800);
  const inPaper = {c1: 'p1', c2: 'p1'};
  for (const row of first.concat(second)) inPaper[row.id] = 'p1';
  const {win, posted} = openList([PAPER], inPaper, []);
  // The unfold's page is on its way while news comes, round after
  // round, and the list's own page is answered first every time.
  let from = posted.length;
  press(win, 'p1', 'history-project-collapse');
  const asked = projectRequests(posted, from)[0];
  for (let round = 0; round < 4; round++) {
    send(win, {type: 'tasks_updated'});
    sendStream(win, posted, []);
  }
  assert.deepStrictEqual(projectRequests(posted, from), [asked], 'the news waits for the page');
  answerRequest(win, asked, first);
  assert.strictEqual(rowCount(win, 'p1'), PAGE, 'BUG: the page of an older refresh was dropped');
  // The news folded into it asks again once it is in.
  assert.deepStrictEqual(projectRequests(posted, from).slice(1), [
    pageRequest(posted, 'p1', '', 0, PAGE),
  ]);
  sendProjectPage(win, posted, 'p1', first);

  // "Show more chats" on its way when news comes: the refresh after it
  // asks for the rows it brings too.
  from = posted.length;
  click(win, moreRows(win, 'p1'));
  const showMore = projectRequests(posted, from)[0];
  from = posted.length;
  send(win, {type: 'tasks_updated'});
  sendStream(win, posted, []);
  assert.deepStrictEqual(projectRequests(posted, from), []);
  answerRequest(win, showMore, second);
  assert.strictEqual(rowCount(win, 'p1'), 2 * PAGE);
  assert.deepStrictEqual(projectRequests(posted, from), [
    pageRequest(posted, 'p1', '', 0, 2 * PAGE),
  ]);
  sendProjectPage(win, posted, 'p1', first.concat(second), 0, 2 * PAGE);
  assert.strictEqual(rowCount(win, 'p1'), 2 * PAGE, 'BUG: the rows Show more added are gone');

  // A page lost with the connection holds no refresh after it.
  click(win, moreRows(win, 'p1'));
  send(win, {type: 'daemonStatus', connected: false});
  from = posted.length;
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'tasks_updated'});
  assert.deepStrictEqual(projectRequests(posted, from), [
    pageRequest(posted, 'p1', '', 0, 2 * PAGE),
  ]);
});

test('news after a page waited past the stall asks for the rows that page reaches to', () => {
  const first = pageOf('a', 1000);
  const second = pageOf('b', 800);
  const more = pageOf('c', 600);
  const inPaper = {c1: 'p1', c2: 'p1'};
  for (const row of first.concat(second, more)) inPaper[row.id] = 'p1';
  const {win, posted} = openList([PAPER], inPaper, [], {
    beforeScripts: w => {
      const base = w.Date.now();
      w.skewMs = 0;
      w.Date.now = () => base + w.skewMs;
    },
  });
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', first);
  let from = posted.length;
  click(win, moreRows(win, 'p1'));
  const slow = projectRequests(posted, from)[0];
  win.skewMs = 31000;
  from = posted.length;
  send(win, {type: 'tasks_updated'});
  assert.deepStrictEqual(projectRequests(posted, from), [
    pageRequest(posted, 'p1', '', 0, 2 * PAGE),
  ], 'BUG: the stalled Show more is not asked for again');
  const retry = projectRequests(posted, from)[0];
  // Each reply echoes its own request's generation, in the order asked.
  // The slow page comes first; a Show more pressed at once is on its
  // way when the refresh's rows come.  They are the given-up ask's, so
  // news after them still waits for that Show more.
  answerRequest(win, slow, second);
  assert.strictEqual(rowCount(win, 'p1'), 2 * PAGE);
  from = posted.length;
  click(win, moreRows(win, 'p1'));
  const third = projectRequests(posted, from)[0];
  answerRequest(win, retry, first.concat(second));
  from = posted.length;
  send(win, {type: 'tasks_updated'});
  sendStream(win, posted, []);
  assert.deepStrictEqual(projectRequests(posted, from), [],
    'BUG: the given-up ask\u2019s reply settled the Show more after it');
  answerRequest(win, third, more);
  assert.strictEqual(rowCount(win, 'p1'), 3 * PAGE);
  assert.deepStrictEqual(projectRequests(posted, from), [
    pageRequest(posted, 'p1', '', 0, 3 * PAGE),
  ]);
});

test('a lost Show more neither keeps its Show more chats nor holds later news', () => {
  const first = pageOf('a', 1000);
  const inPaper = {};
  for (const row of first) inPaper[row.id] = 'p1';
  const {win, posted} = openList([PAPER], inPaper, [], {
    beforeScripts: w => {
      const base = w.Date.now();
      w.skewMs = 0;
      w.Date.now = () => base + w.skewMs;
    },
  });
  press(win, 'p1', 'history-project-collapse');
  sendProjectPage(win, posted, 'p1', first);
  // The Show more's page is lost; the refresh past the stall asks for
  // the rows it reached to, and the same rows come back, fewer than
  // asked for: the project has no more.
  click(win, moreRows(win, 'p1'));
  win.skewMs = 31000;
  let from = posted.length;
  send(win, {type: 'tasks_updated'});
  const retry = projectRequests(posted, from)[0];
  assert.strictEqual(retry.limit, 2 * PAGE);
  answerRequest(win, retry, first);
  assert.strictEqual(rowCount(win, 'p1'), PAGE);
  assert.strictEqual(
    moreRows(win, 'p1'),
    null,
    'BUG: a short page left Show more chats',
  );
  // The retry's reply settles the ask the lost page was part of: the
  // next news asks for the rows at once.
  from = posted.length;
  send(win, {type: 'tasks_updated'});
  sendStream(win, posted, []);
  assert.deepStrictEqual(
    projectRequests(posted, from),
    [pageRequest(posted, 'p1', '', 0, PAGE + 1)],
    'BUG: the lost page held the news after its retry',
  );
});

report('historyProjectsMoreRows');
