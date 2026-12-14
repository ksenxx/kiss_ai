// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Coverage gate: requires 100% line coverage of the WHOLE of
// media/transport.js and media/assetLoadGuard.js (not a fenced region) when
// running test/remotePasswordBypass.test.js together with
// test/transportReloadOnNewDaemon.test.js (the shim's GET /api/daemon
// reload check, whose pages have a fetch),
// test/transportAuthBatch_sweep1030.test.js (a failed Unlock reconnect,
// frames held behind an unconfirmed batch),
// test/transportHeldFrames_wave3.test.js (a once-only frame posted while
// the socket is down),
// test/transportHeldFramesEveryCommand_wave3.test.js (every command
// that travels in a re-sent batch),
// test/transportFramePassword.test.js (the per-frame password, a frame
// with no fields) and
// test/terminalTabView.test.js (a terminal's keystrokes, sent on the
// live connection or not at all), plus every branch except the spec-unreachable
// `location.reload()` catch (transport_coverage_gate.js).  run-all.js
// runs these suites through this gate only.

'use strict';

const {gateTransport} = require('./transport_coverage_gate');

gateTransport([
  'remotePasswordBypass.test.js',
  'transportReloadOnNewDaemon.test.js',
  'transportAuthBatch_sweep1030.test.js',
  'transportHeldFrames_wave3.test.js',
  'transportHeldFramesEveryCommand_wave3.test.js',
  'transportFramePassword.test.js',
  'terminalTabView.test.js',
]);
