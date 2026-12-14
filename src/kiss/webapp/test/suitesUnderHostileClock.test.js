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

const {runUnderHostileClock} = require('./hostile_clock_suites');

const SUITES = [
  'historyGroups.test.js',
  'historyProjects.test.js',
  'historyProjectsMoreRows.test.js',
  'audit1012_media_mobile_swipe.test.js',
  'historyTaskLaunchedAgo.test.js',
  'historyTagsChatLaunched.test.js',
  'historyTagsChatLaunchedLine.test.js',
  'launchTabSwitch.test.js',
  'mainJsDaemonReconnectRaces.test.js',
  'historyRefreshSingleFlight.test.js',
  'historyRenameSurvivesRebuild.test.js',
  'historyChatFavorite.test.js',
  'historyPinned.test.js',
  'historyFavoriteFastPath_sweep1026.test.js',
  'remotePasswordBypass.test.js',
  'subagentPanelElapsed.test.js',
];

runUnderHostileClock(SUITES, 'suitesUnderHostileClock').catch(err => {
  console.error(err);
  process.exit(1);
});
