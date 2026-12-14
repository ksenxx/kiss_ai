// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of the panels that fill the window: every byte of
// every code line of media/panelExpand.js between its two marks must
// have run, so an untaken arm of a `?:`, `||` or `&&` and an early
// return never taken fail the gate as an untested line does.
//
// The two functional suites are run in turn and their coverage is
// added up: test/panelExpand.test.js drives the file on a small page
// of its own, test/panelExpandPage.test.js on the real page
// (chat.html with main.js).  The marks leave out one function,
// `popoverOpen`: its query for an open popover cannot run in jsdom,
// which has no popovers (src/kiss/tests/webapp/test_panel_expand.py
// presses Escape over an open one in a real browser).

/* global require */

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: ['panelExpand.test.js', 'panelExpandPage.test.js'],
  mark: 'panelExpand',
  label: 'panel expand',
  everyByte: true,
  targets: [{file: 'panelExpand.js', sourceUrl: 'panel-expand.js'}],
});
