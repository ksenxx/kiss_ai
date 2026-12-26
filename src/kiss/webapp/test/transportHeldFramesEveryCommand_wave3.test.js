// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// Every command of media/api.js is one media/transport.js holds back
// for a pong, one main.js gives up when the connection drops, or one
// that travels in each re-sent batch (transportHeldFrames_wave3.test.js
// tests each kind): the three lists of transportHeldFrames_helpers.js
// are the commands of api.js, each once.

const assert = require('assert');
const {SORCAR_API_COMMANDS} = require('./sorcarApi_helpers').loadSorcarApi();
const {makeRunner} = require('./ui_antipattern_harness');
const {openNextSocket} = require('./transport_page_helpers');
const {
  ONCE_FRAMES,
  GIVEN_UP_FRAMES,
  REPLAYABLE,
  newPage,
  sentTypes,
} = require('./transportHeldFrames_helpers');

const {test, report} = makeRunner();

async function main() {
  await test(
    'every command of media/api.js is delivered one way or the other: ' +
      'the replayable ones travel, in order, in each re-sent batch',
    async () => {
      assert.deepStrictEqual(
        [
          ...new Set(ONCE_FRAMES.map(f => f.type)),
          ...GIVEN_UP_FRAMES.map(f => f.type),
          ...REPLAYABLE,
        ].sort(),
        [...SORCAR_API_COMMANDS].sort(),
        'a command of api.js is in exactly one of the three lists',
      );
      const {window, sockets, timers, transport} = newPage();
      sockets[0].fireOpen();
      sockets[0].fireMessage({type: 'auth_ok'});
      sockets[0].readyState = window.WebSocket.CLOSING;
      for (const type of REPLAYABLE) transport.postMessage({type});
      sockets[0].fireClose();
      const second = openNextSocket(sockets, timers, 0);
      second.fireOpen();
      second.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(sentTypes(second), [...REPLAYABLE, 'ping']);
      second.fireClose(); // died before the pong: the batch is owed again
      const third = openNextSocket(sockets, timers, 1);
      third.fireOpen();
      third.fireMessage({type: 'auth_ok'});
      assert.deepStrictEqual(sentTypes(third), [...REPLAYABLE, 'ping']);
      window.close();
    },
  );

  report('transportHeldFramesEveryCommand_wave3');
}

main();
