// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Shared page builder and drop-down helpers of the work-directory suites
// (chatWorkDirSelect.test.js, chatMachineWorkDirs.test.js): a remote-chat
// page over a recording transport plus readers and a picker for the
// `#chat-workdir` select, the model of the top strip's folder
// drop-down (the page shows its button, never the select).

'use strict';

const assert = require('assert');
const harness = require('./simplify2_harness');

// Every window built by makePage, so that main.js's timers (the
// elapsed-time ticker, the daemon-status spinner, the completions-load
// timeout) do not keep the node process alive once the tests are done.
const openWindows = [];

/**
 * Build a remote-chat jsdom page running panelCopy.js + api.js + main.js
 * over a recording transport.  `desktop` enables the remote desktop
 * layout (the activity bar's Explorer / Source Control views), which
 * main.js gates on the `(min-width: 900px)` media query.  `lists`
 * gives the drop-downs of the top strip their lists
 * (media/searchSelect.js, as chat.html does): a press on a drop-down's
 * button opens its list.  A list follows its select through a
 * MutationObserver, whose records are delivered once the code that
 * changed the select has returned, which for a synchronous test
 * (runTests) is after its window is closed: such a test closes the
 * list it opened, so that nothing is left to repaint then.
 *
 * @returns {{win: object, posted: Array<object>, setLive: Function}}
 *   `setLive` is the switch of the page's connection (simplify2_harness).
 */
function makePage(opts) {
  const {desktop = false, lists = false} = opts || {};
  const page = harness.makePage({
    bodyClass: 'remote-chat',
    // Named for chatDefaults.coverage.js, which measures the folder
    // code chatWorkDirSelect.test.js and chatMachineWorkDirs.test.js run.
    sourceUrl: 'chatdefaults-main.js',
    extraScripts: lists ? ['searchSelect.js'] : [],
    beforeScripts(win) {
      openWindows.push(win);
      if (desktop) {
        harness.stubRaf(win);
        harness.fakeMatchMedia(win, true);
      }
    },
  });
  return {win: page.win, posted: page.posted, setLive: page.setLive};
}

/** Close every window makePage built. */
function closeWindows() {
  while (openWindows.length) openWindows.pop().close();
}

const {send, byId, ofType: msgs} = harness;

// Messages are created inside the JSDOM realm, whose Object prototype is
// not Node's, so structural equality goes through JSON.
function assertJsonEqual(actual, expected) {
  assert.strictEqual(JSON.stringify(actual), JSON.stringify(expected));
}

// pick()'s argument for the "Choose ..." entry (the id of its option).
const CHOOSE = 'chat-workdir-choose';

// The left-to-right mark at each end of an entry as the drop-down
// shows it (an option's `label`; its text and value stay bare): a
// phone lays the shown path out right to left to cut its beginning,
// and the marks keep the leading "/" in front (renderChatWorkDir).
const LRM = '\u200e';

/** The labels of the drop-down's options, in order. */
function optionLabels(win) {
  return Array.from(byId(win, 'chat-workdir').options, o => o.textContent);
}

/**
 * The directory the drop-down shows as current ('' = none).  What it
 * shows is the label of its button: the selected entry of the select,
 * which is never shown, as the list words it (the option's `label`:
 * its text, whole, between two left-to-right marks), whatever
 * repainted the select.
 */
function currentDir(win) {
  const select = byId(win, 'chat-workdir');
  const option = select.options[select.selectedIndex];
  assert.strictEqual(
    option.label,
    LRM + option.textContent + LRM,
    'the selected entry is shown between left-to-right marks',
  );
  assert.strictEqual(
    harness.stripLabel(win, 'chat-workdir'),
    option.label,
    'the label shows the selected entry',
  );
  return select.value;
}

/**
 * Pick *value* (a directory, or CHOOSE for "Choose ...") in the
 * drop-down the way a user does: the option becomes the selected one
 * and the select fires `change` -- which a real select only does for
 * a different option, so picking the selected one is asserted against.
 */
function pick(win, value) {
  const select = byId(win, 'chat-workdir');
  const option =
    value === CHOOSE
      ? byId(win, CHOOSE)
      : Array.from(select.options).find(o => o.value === value);
  assert.ok(option, 'the drop-down lists ' + value);
  assert.ok(!option.selected, value + ' is not the selected option already');
  assert.ok(!option.disabled, value + ' can be picked');
  option.selected = true;
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** The text of every error notification on screen. */
function errorNotifications(win) {
  return Array.from(
    win.document.querySelectorAll('.kiss-notification-error'),
    el => el.textContent,
  );
}

/** Record a window built without makePage, so closeWindows closes it too. */
function trackWindow(win) {
  openWindows.push(win);
}

/**
 * Run `tests`, `[name, fn]` pairs of synchronous tests, in order: print
 * `ok - name`, or `not ok - name` and the error, close every recorded
 * window after each test, print the tally and exit with 1 when any test
 * failed.
 */
function runTests(tests) {
  let failed = 0;
  for (const [name, fn] of tests) {
    try {
      fn();
      console.log('ok - ' + name);
    } catch (e) {
      failed += 1;
      console.log('not ok - ' + name);
      console.log(e && e.stack ? e.stack : String(e));
    } finally {
      closeWindows();
    }
  }
  console.log(`\n${tests.length - failed} passed, ${failed} failed`);
  if (failed) process.exit(1);
}

/** The Explorer's top-level folder rows, in DOM order. */
function rootRows(win) {
  return Array.from(
    win.document.querySelectorAll('#explorer-tree > .explorer-row.is-root'),
  );
}

/** The folders the page asked the daemon to check before taking them. */
function workDirChecks(posted) {
  return msgs(posted, 'listDir').filter(m =>
    String(m.token).startsWith('workdir:'),
  );
}

/**
 * A project as the daemon's `projects` event lists it, created and last
 * updated 1000 s before `nowSec` (the suite's clock, in seconds).
 */
function project(id, name, settings, nowSec) {
  return {
    id,
    name,
    description: '',
    settings: settings || {},
    isPinned: false,
    createdAt: nowSec - 1000,
    updatedAt: nowSec - 1000,
  };
}

/** Pick project `id` ('' for none) in the chat's project select. */
function pickProject(win, id) {
  const select = byId(win, 'chat-project');
  select.value = id;
  select.dispatchEvent(new win.Event('change', {bubbles: true}));
}

/** Type *text* in the composer and press Send. */
function pressSend(win, text) {
  harness.typeInto(win, byId(win, 'task-input'), text);
  harness.click(win, byId(win, 'send-btn'));
}

/** Send *text* from the composer; the one `submit` the page posted for it. */
function submitPrompt(win, posted, text) {
  const before = msgs(posted, 'submit').length;
  pressSend(win, text);
  const sent = msgs(posted, 'submit');
  assert.strictEqual(sent.length, before + 1, 'one submit is posted');
  assert.strictEqual(sent[before].prompt, text);
  return sent[before];
}

/** Answer a pending workdir check, asserting it is scoped to the requested folder. */
function answerWorkDirCheck(win, posted, dir, error) {
  const checks = workDirChecks(posted).filter(m => m.path === dir);
  const req = checks[checks.length - 1];
  assert.ok(req, 'a workdir: listDir check for ' + dir + ' was sent');
  assert.strictEqual(req.workDir, dir, 'the check is scoped to the folder');
  if (error) {
    send(win, {type: 'dirListing', token: req.token, path: dir, error});
    return req;
  }
  send(win, {
    type: 'dirListing',
    token: req.token,
    path: dir,
    root: dir,
    entries: [],
  });
  return req;
}

/** Answer the last listDir for *p* (stamped *machine*, '' for none). */
function answerListing(win, posted, p, machine, entries) {
  const reqs = msgs(posted, 'listDir').filter(
    m => m.path === p && (m.machine || '') === machine,
  );
  const req = reqs[reqs.length - 1];
  assert.ok(
    req,
    `a listDir for ${p} on '${machine || 'this machine'}' was sent`,
  );
  const reply = {
    type: 'dirListing',
    token: req.token,
    path: p,
    root: req.workDir,
    entries,
  };
  if (machine) reply.machine = machine;
  send(win, reply);
  return req;
}

module.exports = {
  answerListing,
  rootRows,
  answerWorkDirCheck,
  workDirChecks,
  project,
  pickProject,
  pressSend,
  submitPrompt,
  makePage,
  closeWindows,
  send,
  byId,
  msgs,
  assertJsonEqual,
  CHOOSE,
  LRM,
  optionLabels,
  currentDir,
  pick,
  errorNotifications,
  trackWindow,
  runTests,
};
