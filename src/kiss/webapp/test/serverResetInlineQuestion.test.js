// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The settings panel's "Reset Server" button: with a task running it
// asks in place, under the row of its button (#server-reset-confirm-modal,
// an inline question: a labelled group, nothing modal, Cancel focused);
// OK posts exactly one `serverReset` command, Cancel and Escape post
// none, and each answer hands the focus back to the button; a second
// click while the question is open neither closes nor re-stacks it,
// closing Settings takes the question back, and with no running task
// (or a task that has since stopped) the reset goes out at once without
// a question and without an in-page confirmation toast.  That reset
// says that nobody was asked (`confirmed: false`): a daemon that runs
// a task of another window answers `server_reset_confirm`, and the
// page asks then, where the button still is.

'use strict';

const assert = require('assert');
const {makePage, send, waitFor, pickMachine} = require('./simplify2_harness.js');
const {MACHINES} = require('./settings_helpers');

function clickInWindow(win, id) {
  const el = win.document.getElementById(id);
  assert.ok(el, `element #${id} must exist`);
  el.dispatchEvent(new win.MouseEvent('click', {bubbles: true}));
}

function getQuestion(win) {
  return win.document.getElementById('server-reset-confirm-modal');
}

function isQuestionOpen(win) {
  const question = getQuestion(win);
  return !!(question && !question.hidden);
}

function focused(win) {
  return win.document.activeElement && win.document.activeElement.id;
}

/** The resets the page posted, as objects of this realm (the page's
 *  own are of its window's). */
function resets(posted) {
  return posted.filter(m => m.type === 'serverReset').map(m => ({...m}));
}

function pageWithRunningTask() {
  const page = makePage();
  send(page.win, {
    type: 'status',
    tabId: page.win._testApi.getActiveTabId(),
    running: true,
    startTs: Date.now(),
  });
  return page;
}

function testMarkup() {
  const {win} = makePage();
  const settingsPanel = win.document.getElementById('settings-panel');
  assert.ok(settingsPanel, '#settings-panel must exist');
  const question = getQuestion(win);
  assert.ok(question, 'settings panel must contain the reset question');
  assert.ok(settingsPanel.contains(question), 'the question is in Settings');
  const row = win.document
    .getElementById('cfg-server-reset-btn')
    .closest('.config-update-row');
  assert.strictEqual(
    row.nextElementSibling,
    question,
    'the question follows the row of the button that asks it',
  );
  assert.ok(win.document.getElementById('server-reset-confirm-ok'));
  assert.ok(win.document.getElementById('server-reset-confirm-cancel'));
  assert.strictEqual(isQuestionOpen(win), false, 'closed by default');
  assert.strictEqual(question.getAttribute('role'), 'group');
  assert.strictEqual(question.hasAttribute('aria-modal'), false);
  const title = win.document.getElementById(
    question.getAttribute('aria-labelledby'),
  );
  assert.strictEqual(title.textContent.trim(), 'Restart the server?');
  assert.ok(question.contains(title), 'the question is named by its title');
  win.close();
}

async function testOkPostsOneReset() {
  const {win, posted} = pageWithRunningTask();
  clickInWindow(win, 'cfg-server-reset-btn');
  await waitFor(
    () => isQuestionOpen(win),
    'click must open the question under the button row',
  );
  assert.strictEqual(
    focused(win),
    'server-reset-confirm-cancel',
    'the safe answer takes the focus',
  );
  assert.strictEqual(
    resets(posted).length,
    0,
    'the page must NOT post serverReset until the user clicks OK',
  );
  clickInWindow(win, 'server-reset-confirm-ok');
  await waitFor(() => !isQuestionOpen(win), 'OK must close the question');
  assert.deepStrictEqual(
    resets(posted),
    [{type: 'serverReset', confirmed: true}],
    'OK posts exactly one reset, which says that the user agreed',
  );
  assert.strictEqual(focused(win), 'cfg-server-reset-btn');
  win.close();
}

// With no running agent (here: one that has stopped) the click resets
// at once, with neither the question nor an in-page toast.
async function testStoppedTaskResetsAtOnce() {
  const {win, posted} = pageWithRunningTask();
  send(win, {
    type: 'status',
    tabId: win._testApi.getActiveTabId(),
    running: false,
  });
  clickInWindow(win, 'cfg-server-reset-btn');
  await waitFor(
    () => resets(posted).length === 1,
    'click after the agent stops must post serverReset at once',
  );
  assert.strictEqual(
    isQuestionOpen(win),
    false,
    'a click after the agent stopped must NOT open the question',
  );
  assert.strictEqual(
    win.document.querySelectorAll('.kiss-notification').length,
    0,
    'the page must NOT render any in-page confirmation toast',
  );
  assert.deepStrictEqual(
    resets(posted),
    [{type: 'serverReset', confirmed: false}],
    'the reset says that nobody was asked',
  );
  win.close();
}

// A task that another window runs is none of this page's to know: the
// daemon answers the unasked reset with `server_reset_confirm`, and the
// page asks then as it does for a task of its own.
async function testDaemonAsksForATaskOfAnotherWindow() {
  const {win, posted} = makePage();
  clickInWindow(win, 'settings-row');
  clickInWindow(win, 'cfg-server-reset-btn');
  assert.strictEqual(isQuestionOpen(win), false, 'no task here: no question');
  send(win, {type: 'server_reset_confirm'});
  assert.strictEqual(isQuestionOpen(win), true, 'the daemon has it asked');
  assert.strictEqual(focused(win), 'server-reset-confirm-cancel');
  assert.strictEqual(resets(posted).length, 1, 'nothing more was posted');
  clickInWindow(win, 'server-reset-confirm-ok');
  assert.strictEqual(isQuestionOpen(win), false, 'OK closes the question');
  assert.deepStrictEqual(resets(posted), [
    {type: 'serverReset', confirmed: false},
    {type: 'serverReset', confirmed: true},
  ]);
  win.close();
}

// The daemon's answer finds the button gone: Settings were closed, or
// turned to another machine (whose settings have no "Reset Server"),
// since the click.  No question opens where it has no button.
async function testDaemonAnswerWithoutTheButtonAsksNothing() {
  const {win, posted} = makePage();
  send(win, {type: 'machines', machines: MACHINES});
  clickInWindow(win, 'settings-row');
  clickInWindow(win, 'cfg-server-reset-btn');
  clickInWindow(win, 'settings-panel-close');
  send(win, {type: 'server_reset_confirm'});
  assert.strictEqual(isQuestionOpen(win), false, 'closed Settings ask nothing');
  clickInWindow(win, 'settings-row');
  assert.strictEqual(isQuestionOpen(win), false, 'nor do they once reopened');
  clickInWindow(win, 'cfg-server-reset-btn');
  pickMachine(win, 'gpu-box');
  send(win, {type: 'server_reset_confirm'});
  assert.strictEqual(isQuestionOpen(win), false, 'nor those of gpu-box');
  assert.deepStrictEqual(resets(posted), [
    {type: 'serverReset', confirmed: false},
    {type: 'serverReset', confirmed: false},
  ]);
  win.close();
}

// A task submitted whose run the daemon has not announced yet is about
// to run: Reset Server still asks (P261-3).
async function testSubmittedTaskAsks() {
  const {win, posted} = makePage();
  win.document.getElementById('task-input').value = 'a task';
  win.document.getElementById('send-btn').click();
  assert.ok(posted.some(m => m.type === 'submit'), 'the task was submitted');
  clickInWindow(win, 'cfg-server-reset-btn');
  assert.strictEqual(
    isQuestionOpen(win),
    true,
    'a submitted task not yet announced must still be asked about',
  );
  assert.strictEqual(resets(posted).length, 0, 'nothing reset yet');
  win.close();
}

async function testDoubleClickThenOk() {
  const {win, posted} = pageWithRunningTask();
  clickInWindow(win, 'cfg-server-reset-btn');
  await waitFor(() => isQuestionOpen(win), 'first click opens the question');
  clickInWindow(win, 'cfg-server-reset-btn');
  assert.strictEqual(
    isQuestionOpen(win),
    true,
    'second click must NOT close or re-stack the question',
  );
  // The task ends while the question is up: a further click still
  // belongs to the open question, or it would reset at once and OK
  // would reset again.
  send(win, {
    type: 'status',
    tabId: win._testApi.getActiveTabId(),
    running: false,
  });
  clickInWindow(win, 'cfg-server-reset-btn');
  assert.strictEqual(isQuestionOpen(win), true, 'the question stays open');
  assert.strictEqual(resets(posted).length, 0, 'the open question still asks');
  clickInWindow(win, 'server-reset-confirm-ok');
  await waitFor(() => !isQuestionOpen(win), 'OK must close the question');
  assert.strictEqual(
    resets(posted).length,
    1,
    'double-click + OK must produce exactly ONE serverReset post',
  );
  win.close();
}

// A cancelled question must leave no confirmation listener behind:
// reopening it and clicking OK posts exactly one reset, not one per
// earlier Cancel.
async function testCancelThenOkPostsOneReset() {
  const {win, posted} = pageWithRunningTask();
  clickInWindow(win, 'cfg-server-reset-btn');
  await waitFor(() => isQuestionOpen(win), 'first click opens the question');
  clickInWindow(win, 'server-reset-confirm-cancel');
  await waitFor(() => !isQuestionOpen(win), 'Cancel must close the question');
  assert.strictEqual(resets(posted).length, 0, 'Cancel posts no reset');
  assert.strictEqual(
    focused(win),
    'cfg-server-reset-btn',
    'Cancel hands the focus back to the button that asked',
  );
  clickInWindow(win, 'cfg-server-reset-btn');
  await waitFor(
    () => isQuestionOpen(win),
    'a fresh click after Cancel must re-open the question',
  );
  clickInWindow(win, 'server-reset-confirm-ok');
  await waitFor(() => !isQuestionOpen(win), 'OK must close the question');
  assert.strictEqual(
    resets(posted).length,
    1,
    'OK after a Cancel must produce exactly ONE serverReset post',
  );
  win.close();
}

// Escape inside the question is its Cancel: the question folds back,
// the Settings panel it sits in stays open and nothing is posted.
async function testEscapeTakesTheQuestionBack() {
  const {win, posted} = pageWithRunningTask();
  clickInWindow(win, 'settings-row');
  clickInWindow(win, 'cfg-server-reset-btn');
  await waitFor(() => isQuestionOpen(win), 'click opens the question');
  win.document.activeElement.dispatchEvent(
    new win.KeyboardEvent('keydown', {
      key: 'Escape',
      bubbles: true,
      cancelable: true,
    }),
  );
  assert.strictEqual(isQuestionOpen(win), false, 'Escape takes it back');
  assert.ok(
    win.document.getElementById('settings-panel').classList.contains('open'),
    'the Settings panel stays open',
  );
  assert.strictEqual(resets(posted).length, 0, 'Escape posts no reset');
  assert.strictEqual(focused(win), 'cfg-server-reset-btn');
  win.close();
}

// A question left open must not still be there when Settings reopens.
async function testClosingSettingsTakesTheQuestionBack() {
  const {win, posted} = pageWithRunningTask();
  clickInWindow(win, 'settings-row');
  clickInWindow(win, 'cfg-server-reset-btn');
  await waitFor(() => isQuestionOpen(win), 'click opens the question');
  clickInWindow(win, 'settings-panel-close');
  assert.strictEqual(isQuestionOpen(win), false, 'closing Settings folds it');
  clickInWindow(win, 'settings-row');
  assert.strictEqual(isQuestionOpen(win), false, 'and it stays folded');
  assert.strictEqual(resets(posted).length, 0, 'nothing was posted');
  win.close();
}

// The Settings that turn to another machine with the chat header have
// no "Reset Server" (the button is this daemon's): its question must
// not stay open among that machine's settings, where its answer would
// restart this daemon.  The help of a settings box folds with it.
async function testTurningToAnotherMachineTakesTheQuestionBack() {
  const {win, posted} = pageWithRunningTask();
  const doc = win.document;
  send(win, {type: 'machines', machines: MACHINES});
  clickInWindow(win, 'settings-row');
  clickInWindow(win, 'cfg-server-reset-btn');
  await waitFor(() => isQuestionOpen(win), 'click opens the question');
  const help = doc.getElementById('cfg-chrome-bridge-help');
  doc.querySelector('.config-help-btn').click();
  assert.strictEqual(help.hidden, false, 'the help is unfolded too');
  pickMachine(win, 'gpu-box');
  assert.ok(
    doc.getElementById('settings-panel').classList.contains('for-machine'),
    'the open Settings are gpu-box\u2019s now',
  );
  assert.strictEqual(isQuestionOpen(win), false, 'the question folds');
  assert.strictEqual(help.hidden, true, 'and so does the help');
  assert.strictEqual(resets(posted).length, 0, 'nothing was posted');
  win.close();
}

async function main() {
  testMarkup();
  await testOkPostsOneReset();
  await testStoppedTaskResetsAtOnce();
  await testDaemonAsksForATaskOfAnotherWindow();
  await testDaemonAnswerWithoutTheButtonAsksNothing();
  await testSubmittedTaskAsks();
  await testDoubleClickThenOk();
  await testCancelThenOkPostsOneReset();
  await testEscapeTakesTheQuestionBack();
  await testClosingSettingsTakesTheQuestionBack();
  await testTurningToAnotherMachineTakesTheQuestionBack();
  console.log('serverResetInlineQuestion: all passed.');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
