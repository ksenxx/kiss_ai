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
  generation,
  pageRequest,
  sendStream,
  sendProjectPage,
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
    'No conversations yet',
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
  const unfiltered = generation(posted);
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
    'No conversations yet',
  );
});

report('historyProjectsMoreRows');
