// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate of the Machines pane: every byte of every code line of
// media/machinesPane.js (the list of machines, the
// questions of a reboot and of a removal, the form that adds a machine
// and the examples of the /machine command) must have run in
// test/machinesPane.test.js, so an untaken arm of a `?:`, `||` or `&&`
// and an early return never taken fail the gate as an untested line
// does.

/* global require */

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'machinesPane.test.js',
  mark: 'machinesPane',
  label: 'machines pane',
  everyByte: true,
  targets: [
    {
      file: 'machines/machinesPane.js',
      app: true,
      sourceUrl: 'machines-pane.js',
      wholeFile: true,
    },
  ],
});
