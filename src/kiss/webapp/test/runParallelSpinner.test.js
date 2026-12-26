// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The composer's wait spinner stays on while a parent task fans out
// through run_parallel.
//
// Each sub-agent announcement (`new_tab` + `openSubagentTab`) opens a
// background tab while the user stays on the running parent.  The
// spinner (main.js showSpinner(): `#wait-spinner.active` 250 ms after it
// is armed) must be visible on the parent after the fan-out opened its
// tabs, again after the user visits an idle sub-agent tab and comes
// back, and gone once the parent stops.  The page runs on the real
// webapp transport, booted the way the daemon drives it.

/* global require, console, process */

'use strict';

const assert = require('assert');
const {clickTab, send, sleep} = require('./simplify2_harness');
const {makeWebappClient} = require('./transport_page_helpers');
const {bootParallelRun, finishFanOut} = require('./subagent_tab_helpers');

// Past showSpinner()'s 250 ms delay: a spinner armed before the wait
// has come on by its end (both run on Node's timers, in arming order).
const SPINNER_SETTLE_MS = 400;

async function spinnerActive(win) {
  await sleep(SPINNER_SETTLE_MS);
  return win.document
    .getElementById('wait-spinner')
    .classList.contains('active');
}

async function testSpinnerSurvivesFanOut() {
  const client = makeWebappClient();
  const {win, parentId, subTabIds} = bootParallelRun(2, client, {replay: true});
  assert.ok(
    await spinnerActive(win),
    'the running parent must show the wait spinner after its sub-agent tabs open',
  );

  send(win, {type: 'status', running: false, tabId: subTabIds[0]});
  clickTab(win, subTabIds[0]);
  assert.ok(
    !(await spinnerActive(win)),
    'an idle sub-agent tab shows no spinner',
  );
  clickTab(win, parentId);
  assert.ok(
    await spinnerActive(win),
    'switching back to the running parent must bring the spinner back',
  );

  finishFanOut(win, subTabIds);
  send(win, {type: 'status', running: false, tabId: parentId});
  assert.ok(!(await spinnerActive(win)), 'the stopped parent shows no spinner');
  win.close();
  console.log(
    '  ok - the wait spinner follows the running parent through a fan-out',
  );
}

testSpinnerSurvivesFanOut().then(
  () => console.log('runParallelSpinner: all tests passed'),
  err => {
    console.error(err);
    process.exit(1);
  },
);
