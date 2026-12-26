// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The suites below assert day separators, "N minutes ago" labels and the
// page's wall-clock windows (the 15 s launch window, the 5 s close shield,
// the 30 s history flight, the 10 s rename, star and pin overlays, the
// transport shim's overlay, lockout and reload budgets, the 1.5 s of a
// swipe, the time a live sub-agent panel took).  They used to date
// their fixtures from Node's clock and let the page read its own, so they
// failed whenever the two readings fell on different sides of a boundary: a
// run across local midnight filed "today" under Yesterday, a render 16 s
// after its fixture made a 45 s old task "1 minute ago", a 16 s stall
// expired the launch window.  Each now freezes its pages' clock at the
// instant its fixtures are dated from; here each runs in a child process
// whose pages would otherwise read a hostile clock
// (hostile_clock_suites.js, hostile_clock_preload.js).

'use strict';

const assert = require('assert');
const {spawnSync} = require('child_process');
const {runUnderHostileClock} = require('./hostile_clock_suites');

// A child process with every descriptor taken (EMFILE) cannot start a
// suite: the runner must reject with the suite's name and the error,
// not crash on the unhandled 'error' of a child that never started.
// The descriptors are let go right after the spawn, so the rejection
// can be reported.
const NO_DESCRIPTORS = `
  const fs = require('fs');
  const {runUnderHostileClock} = require(${JSON.stringify(
    require.resolve('./hostile_clock_suites'),
  )});
  const held = [];
  try {
    for (;;) held.push(fs.openSync('/dev/null', 'r'));
  } catch (e) {}
  const done = runUnderHostileClock(['historyGroups.test.js'], 'probe');
  for (const fd of held) fs.closeSync(fd);
  done.then(
    () => process.exit(0),
    err => {
      console.log(String(err.message).split('\\n').slice(0, 2).join(' | '));
      process.exit(3);
    },
  );
`;

/** The runner reports a suite it could not start as that suite's failure. */
function testSpawnFailure() {
  if (process.platform === 'win32') return; // no ulimit
  const res = spawnSync(
    '/bin/sh',
    [
      '-c',
      'ulimit -n 64 && exec "$0" -e "$1"',
      process.execPath,
      NO_DESCRIPTORS,
    ],
    {encoding: 'utf8', timeout: 60 * 1000, killSignal: 'SIGKILL'},
  );
  const out = res.stdout + res.stderr;
  assert.strictEqual(res.status, 3, out);
  assert.match(out, /historyGroups\.test\.js depends on the host clock/);
  assert.match(out, /EMFILE/);
  console.log('ok - a suite that cannot start fails, the runner survives');
}

testSpawnFailure();

const SUITES = [
  'historyGroups.test.js',
  'historyProjects.test.js',
  'historyProjectsMoreRows.test.js',
  'audit1012_media_mobile_swipe.test.js',
  'remoteMobileClass.test.js',
  'tabGroupsTwoRows.test.js',
  'sidebarChatModeDrawerAndComposer.test.js',
  'subagentReportNoTabSwitch.test.js',
  'historyTaskLaunchedAgo.test.js',
  'historyTagsChatLaunched.test.js',
  'historyTagsChatLaunchedLine.test.js',
  'launchTabSwitch.test.js',
  'audit1020_launch_rearm.test.js',
  'audit1101_W6_browser_pointer_order.test.js',
  'mainJsDaemonReconnectRaces.test.js',
  'historyRefreshSingleFlight.test.js',
  'historyRenameSurvivesRebuild.test.js',
  'historyChatFavorite.test.js',
  'historyPinned.test.js',
  'historyFavoriteFastPath_sweep1026.test.js',
  'remotePasswordBypass.test.js',
  'subagentPanelElapsed.test.js',
  'historyTaskActionsRow.test.js',
];

runUnderHostileClock(SUITES, 'suitesUnderHostileClock').catch(err => {
  console.error(err);
  process.exit(1);
});
