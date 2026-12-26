// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Runs suites in child processes whose pages would read a hostile clock
// (hostile_clock_preload.js), for the suites that name which ones
// (suitesUnderHostileClock.test.js).

'use strict';

const assert = require('assert');
const path = require('path');
const {spawn} = require('child_process');

const PRELOAD = path.join(__dirname, 'hostile_clock_preload.js');
// Under run-all.js's own ten minutes for this suite.
const CHILD_TIMEOUT_MS = 9.5 * 60 * 1000;

/** Run `suite` under the hostile clock; resolves with `{suite, code, out}`. */
function run(suite) {
  return new Promise(resolve => {
    const child = spawn(
      process.execPath,
      [...process.execArgv, '-r', PRELOAD, path.join(__dirname, suite)],
      {
        stdio: ['ignore', 'pipe', 'pipe'],
        timeout: CHILD_TIMEOUT_MS,
        killSignal: 'SIGKILL',
      },
    );
    let out = '';
    // A child that could not be started (no pid: EAGAIN, EMFILE, ...)
    // emits 'error' and may have no pipes: a failure of its suite, not
    // of the runner.  A started one always ends with 'close'.
    child.stdout?.on('data', chunk => (out += chunk));
    child.stderr?.on('data', chunk => (out += chunk));
    child.on('error', err => {
      if (!child.pid) resolve({suite, code: 1, out: `${out}${err}\n`});
    });
    child.on('close', code => resolve({suite, code, out}));
  });
}

/**
 * Run every suite of `suites` under the hostile clock, all at once, and
 * say so under the name `label`; rejects when one of them fails.
 */
async function runUnderHostileClock(suites, label) {
  for (const {suite, code, out} of await Promise.all(suites.map(run))) {
    assert.strictEqual(code, 0, `${suite} depends on the host clock:\n${out}`);
    console.log(`ok - ${suite} passes under a hostile clock`);
  }
  console.log(label + ': all passed');
}

module.exports = {runUnderHostileClock};
