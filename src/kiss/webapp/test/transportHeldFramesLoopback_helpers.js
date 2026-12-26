// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// The tests every frame of a kind gets (the kinds, and one frame of
// every command of each, are in transportHeldFrames_helpers.js), and
// the page they run on: one of the real shim that connects over a
// real WebSocket to a daemon's end on a loopback port
// (transportLoopback_helpers.js), with the WebSocket and the timers
// jsdom gives it.  What went out is what the daemon's end heard: a
// test waits for that, each wait bounded.
//
// After a drop these tests tell the page that the network is back
// (`online`), on which it connects at once: by itself it would wait
// for half a second and more, twice as long each time.

const assert = require('assert');
const {waitFor} = require('./simplify2_harness');
const {newAuthDom, bootShim} = require('./transport_page_helpers');
const {
  startDaemon,
  stopDaemon,
  sendFrame,
  beginClose,
  cut,
} = require('./transportLoopback_helpers');

// The longest a test waits for what comes next: a connection made anew
// (the shim waits 0.5 to 1 s before the first, twice that before the
// second), a frame, or the end of a wait of the shim.
const WAIT_MS = 10000;

// A frame of the daemon that the shim hands on to the page, so that a
// test knows when it has arrived.
const NOTE = {type: 'status', running: false};

// A frame the page sends at once over the connection that is up
// (`postLive`), so that a test knows when everything the page sent
// before it has arrived: a connection keeps the order.
const MARK = {type: 'mark'};

/**
 * Run `scenario(daemon, page)` on a page of the real shim that connects
 * over a real WebSocket to a daemon's end of its own, which holds the
 * `auth_ok` back when `holdsAuth`; `page.told` is what the page heard
 * of its connection (`daemonStatus`), in order, `page.notes` the NOTE
 * frames that reached it and `page.window` its window.  With a
 * `clock`, `Date.now()` of the page reads `clock.now`, which only the
 * scenario moves (`page.clock`).  The page and the daemon's end end
 * with the scenario, whatever it did, and so does what a set-up that
 * failed had started.
 */
async function onConnectedPage(holdsAuth, scenario, clock) {
  const daemon = await startDaemon();
  let window = null;
  try {
    daemon.holdsAuth = holdsAuth;
    window = newAuthDom(`http://127.0.0.1:${daemon.port}/`).window;
    if (clock) window.Date.now = () => clock.now;
    const told = [];
    const notes = [];
    window.addEventListener('message', e => {
      if (e.data.type === 'daemonStatus') told.push(e.data.connected);
      if (e.data.type === NOTE.type) notes.push(e.data);
    });
    bootShim(window);
    const transport = window.acquireTransport();
    await scenario(daemon, {window, told, notes, clock, transport});
  } finally {
    window?.close();
    stopDaemon(daemon);
  }
}

/** Wait until the page heard `count` times of its connection. */
function toldTimes(told, count) {
  return waitFor(
    () => told.length >= count,
    `word ${count} of the connection`,
    WAIT_MS,
  );
}

/** Wait until the page answered the closing handshake `beginClose` began on `conn`. */
function closing(conn) {
  return waitFor(
    () => conn.closingAt > 0,
    'the closing handshake of the page',
    WAIT_MS,
  );
}

/** The frame types `conn` carried after its auth frame, the MARKs of a test left out. */
function types(conn) {
  return conn.frames
    .slice(1)
    .map(frame => frame.type)
    .filter(type => type !== MARK.type);
}

/**
 * The frame types the page sent over `conn`, the connection it has,
 * after the auth frame: all of them so far.  The page sends a MARK
 * behind them, and when the daemon's end has heard that, nothing the
 * page sent before is still on its way.
 */
async function carried(conn, transport) {
  const heard = conn.frames.length;
  assert.ok(transport.postLive(MARK), 'the connection of the page is up');
  await waitFor(
    () => conn.frames.slice(heard).some(frame => frame.type === MARK.type),
    'the mark of the test',
    WAIT_MS,
  );
  return types(conn);
}

/** Every frame of `type` the page sent, over all its connections to `daemon`. */
function sent(daemon, type) {
  return daemon.connections
    .flatMap(conn => conn.frames)
    .filter(frame => frame.type === type);
}

/** Cut `conn`, the connection the page has, and wait until the page heard that it is gone. */
async function drop(conn, told) {
  const words = told.length;
  cut(conn);
  await toldTimes(told, words + 1);
  assert.strictEqual(told.at(-1), false, 'the page heard of the drop');
}

/**
 * The connection the page makes in place of the one that dropped, once
 * the page heard that it is up.  The page is told that the network is
 * back (`online`) and connects at once.
 */
async function nextConnection(daemon, {window, told}) {
  const words = told.length;
  const made = daemon.connections.length;
  window.dispatchEvent(new window.Event('online'));
  await toldTimes(told, words + 1);
  assert.strictEqual(told.at(-1), true, 'the page is connected again');
  assert.strictEqual(daemon.connections.length, made + 1, 'over one more connection');
  return daemon.connections.at(-1);
}

/**
 * Send the pong that `conn` waits for, and wait until the daemon's end
 * heard the frame of `type` that it lets through.
 */
async function confirm(conn, type) {
  sendFrame(conn, {type: 'pong'});
  await waitFor(
    () => types(conn).includes(type),
    `${type}, after the pong`,
    WAIT_MS,
  );
}

/**
 * `frame` is posted while the socket is CLOSING (the daemon's end began
 * the close handshake; `onclose` has not fired, so main.js has not
 * heard of the drop), the next connection dies before its pong and the
 * third gets one.
 */
async function postedWhileClosing(frame, daemon, page) {
  const {told, transport} = page;
  // The pongs are the test's to send.
  daemon.mute = true;
  await toldTimes(told, 1);
  const first = daemon.connections[0];
  beginClose(first);
  await closing(first);
  transport.postMessage(frame);
  assert.deepStrictEqual(told, [true], 'main.js has not heard of the drop');
  await drop(first, told);
  const second = await nextConnection(daemon, page);
  // Not in the batch: the ping alone asks for the pong.
  assert.deepStrictEqual(await carried(second, transport), ['ping']);
  // The daemon would have acted; the pong never came.
  await drop(second, told);
  const third = await nextConnection(daemon, page);
  assert.deepStrictEqual(await carried(third, transport), ['ping']);
  await confirm(third, frame.type);
  assert.deepStrictEqual(await carried(third, transport), ['ping', frame.type]);
  assert.deepStrictEqual(types(first), []);
  // One user action is one command, as posted.
  assert.deepStrictEqual(sent(daemon, frame.type), [frame]);
}

/**
 * `frame` is still queued when main.js hears that the connection is
 * gone, and the user asks again once the next one is up.
 */
async function queuedAtDrop(frame, daemon, page) {
  const {told, transport} = page;
  await toldTimes(told, 1);
  const first = daemon.connections[0];
  beginClose(first);
  await closing(first);
  transport.postMessage(frame); // main.js has not heard of the drop
  await drop(first, told);
  assert.deepStrictEqual(told, [true, false]);
  const second = await nextConnection(daemon, page);
  assert.deepStrictEqual(
    await carried(second, transport),
    [],
    'it was given up',
  );
  transport.postMessage(frame); // the user asks again
  assert.deepStrictEqual(await carried(second, transport), [frame.type]);
  assert.deepStrictEqual(
    sent(daemon, frame.type),
    [frame],
    'the one request main.js still awaits',
  );
}

/**
 * `frame` is posted under the reconnecting banner, twice: the next
 * connection gets its pong the first time, and dies before it the
 * second.
 */
async function postedUnderBanner(frame, daemon, page) {
  const {told, transport} = page;
  // The pongs are the test's to send.
  daemon.mute = true;
  await toldTimes(told, 1);
  await drop(daemon.connections[0], told); // main.js hears of the drop: the banner
  transport.postMessage(frame);
  const second = await nextConnection(daemon, page);
  assert.deepStrictEqual(
    await carried(second, transport),
    ['ping'],
    'held back',
  );
  await confirm(second, frame.type);
  assert.deepStrictEqual(await carried(second, transport), [
    'ping',
    frame.type,
  ]);
  // The same again, but this time the pong never comes.
  await drop(second, told);
  transport.postMessage(frame);
  const third = await nextConnection(daemon, page);
  assert.deepStrictEqual(
    await carried(third, transport),
    ['ping'],
    'held back',
  );
  await drop(third, told); // main.js: "not completed. Try again ..."
  const fourth = await nextConnection(daemon, page);
  assert.deepStrictEqual(
    await carried(fourth, transport),
    [],
    'nothing is owed',
  );
  assert.deepStrictEqual(
    sent(daemon, frame.type),
    [frame],
    'the one a pong let through',
  );
}

/**
 * One test per frame of `list`, each a command a re-sent batch must
 * never carry.
 */
async function testOnceFrames(test, list) {
  for (const frame of list) {
    await test(
      `${frame.type}${frame.action ? ':' + frame.action : ''} posted while ` +
        'the socket is CLOSING (main.js has not heard of the drop yet) ' +
        'never joins a re-sent batch: it goes out once, after a pong',
      () => onConnectedPage(false, postedWhileClosing.bind(null, frame)),
    );
  }
}

/**
 * One test per frame of `list`, each a request main.js gives up when
 * it hears that the connection is gone.
 */
async function testGivenUpFrames(test, list) {
  for (const frame of list) {
    await test(
      `${frame.type} still queued when main.js hears that the connection ` +
        'is gone (it gives the request up there and then) is never sent; ' +
        'the one the user makes once it is back is delivered, once',
      () => onConnectedPage(false, queuedAtDrop.bind(null, frame)),
    );
  }
}

/**
 * One test per frame of `list`, each a request main.js gives up that
 * waits for its pong when it is posted while the daemon is unreachable.
 */
async function testHeldGivenUpFrames(test, list) {
  for (const frame of list) {
    await test(
      `${frame.type} posted under the reconnecting banner goes out once, ` +
        'after the pong of the next connection; when that connection dies ' +
        'before its pong main.js gives the request up, and so does the shim',
      () => onConnectedPage(false, postedUnderBanner.bind(null, frame)),
    );
  }
}

module.exports = {
  WAIT_MS,
  NOTE,
  onConnectedPage,
  toldTimes,
  closing,
  types,
  testOnceFrames,
  testGivenUpFrames,
  testHeldGivenUpFrames,
};
