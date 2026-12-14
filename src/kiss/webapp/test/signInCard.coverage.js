// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires every byte of every line of
// media/signInCard.js (the card with the page and the one-time code of
// a sign-in with Google or Okta) to run in the functional jsdom suite
// test/signInCard.test.js.
//
// The card is what a user reads the address and the code from that
// sign a machine in: a branch of it that never ran is an untested
// claim about what that user is shown.

/* global require */

'use strict';

const {gateRegions} = require('./coverage_gate');

gateRegions({
  testFile: 'signInCard.test.js',
  mark: 'signInCard',
  label: 'sign-in card',
  everyByte: true,
  targets: [
    {file: 'signInCard.js', sourceUrl: 'sign-in-card.js', wholeFile: true},
  ],
});
