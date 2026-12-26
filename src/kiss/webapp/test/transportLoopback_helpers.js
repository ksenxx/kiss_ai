// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The daemon's end of a page's connection, for the suites that drive
// media/transport.js over a real WebSocket: an endpoint on a loopback
// port that answers as the daemon does (`auth_ok` to the `auth` frame,
// `pong` to a `ping`) and keeps what each connection carried and when.
// A test holds an answer back (`daemon.holdsAuth`, `daemon.mute`),
// sends a frame of its own (`sendFrame`), cuts a connection (`cut`) or
// leaves one in its closing handshake (`beginClose`).
//
// The page of such a suite is the one of transport_page_helpers.js
// (`newAuthDom` at `http://127.0.0.1:<daemon.port>/`, `bootShim`), with
// the WebSocket and the timers jsdom gives it.

'use strict';

const assert = require('assert');
const crypto = require('crypto');
const http = require('http');

// What the key of a WebSocket handshake is hashed with (RFC 6455).
const HANDSHAKE_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';

/** The WebSocket frame that carries `text` from a server to its client. */
function textFrame(text) {
  const payload = Buffer.from(text);
  assert.ok(payload.length < 65536, 'a frame of a test is short');
  const head =
    payload.length < 126
      ? [0x81, payload.length]
      : [0x81, 126, payload.length >> 8, payload.length & 0xff];
  return Buffer.concat([Buffer.from(head), payload]);
}

/** Send `frame` to the page over the connection `conn`. */
function sendFrame(conn, frame) {
  conn.socket.write(textFrame(JSON.stringify(frame)));
  conn.sentAt = Date.now();
}

/** The page said `frame` over `conn`: keep it, and answer as the daemon does. */
function heard(daemon, conn, frame) {
  conn.frames.push(frame);
  if (frame.type === 'auth' && !daemon.holdsAuth) sendFrame(conn, {type: 'auth_ok'});
  if (frame.type === 'ping') {
    conn.pingedAt.push(Date.now());
    if (!daemon.mute) sendFrame(conn, {type: 'pong'});
  }
}

/**
 * Take the whole frames off the front of what `conn` received
 * (`conn.pending`): the daemon hears each text frame, and a close frame
 * ends the connection.
 */
function readFrames(daemon, conn) {
  for (;;) {
    const data = conn.pending;
    if (data.length < 2) return;
    let length = data[1] & 0x7f;
    let start = 2;
    if (length === 126) {
      if (data.length < 4) return;
      length = data.readUInt16BE(2);
      start = 4;
    } else if (length === 127) {
      if (data.length < 10) return;
      length = Number(data.readBigUInt64BE(2));
      start = 10;
    }
    // A client masks what it sends: four bytes of mask, then the payload.
    const end = start + 4 + length;
    if (data.length < end) return;
    const payload = Buffer.from(data.subarray(start + 4, end));
    for (let i = 0; i < length; i++) payload[i] ^= data[start + (i % 4)];
    conn.pending = data.subarray(end);
    const opcode = data[0] & 0x0f;
    if (opcode === 0x8) {
      if (conn.holdsClose) {
        // The page's answer to the handshake `beginClose` began.
        conn.closingAt = Date.now();
      } else {
        conn.closedAt = conn.closedAt || Date.now();
        conn.socket.end(Buffer.from([0x88, 0x00]));
      }
      return;
    }
    if (opcode === 0x1) heard(daemon, conn, JSON.parse(payload.toString()));
  }
}

/** Shake hands with the page that asked for a WebSocket on `socket`. */
function accept(daemon, request, socket) {
  const key = crypto
    .createHash('sha1')
    .update(request.headers['sec-websocket-key'] + HANDSHAKE_GUID)
    .digest('base64');
  socket.write(
    'HTTP/1.1 101 Switching Protocols\r\n' +
      'Upgrade: websocket\r\n' +
      'Connection: Upgrade\r\n' +
      `Sec-WebSocket-Accept: ${key}\r\n\r\n`,
  );
  const conn = {
    socket,
    frames: [],
    pingedAt: [],
    sentAt: 0,
    closedAt: 0,
    holdsClose: false,
    closingAt: 0,
    pending: Buffer.alloc(0),
  };
  daemon.connections.push(conn);
  socket.on('data', chunk => {
    conn.pending = Buffer.concat([conn.pending, chunk]);
    readFrames(daemon, conn);
  });
  socket.on('close', () => {
    conn.closedAt = conn.closedAt || Date.now();
  });
  // A connection the page reset: its 'close' follows.
  socket.on('error', () => {});
}

/**
 * Start the daemon's end on a loopback port.
 *
 * @param {number} [port] The port to listen on (a free one by default).
 * @returns {Promise<object>} The daemon: its `port`; `connections`, one
 *   for each WebSocket a page opened, in order, with the `frames` it
 *   carried (parsed), the times of its pings (`pingedAt`), when the
 *   last frame was sent over it (`sentAt`), when it ended (`closedAt`,
 *   0 while it is there) and when the page answered a closing
 *   handshake that `beginClose` began (`closingAt`, 0 before); and the
 *   two answers a test holds back: `holdsAuth` (no `auth_ok`) and
 *   `mute` (no `pong`).  Rejected with the error of a port that
 *   cannot be listened on.
 */
function startDaemon(port = 0) {
  const daemon = {
    server: http.createServer(),
    port: 0,
    connections: [],
    holdsAuth: false,
    mute: false,
  };
  daemon.server.on('upgrade', (request, socket) => accept(daemon, request, socket));
  return new Promise((resolve, reject) => {
    daemon.server.once('error', reject);
    daemon.server.listen(port, '127.0.0.1', () => {
      daemon.server.off('error', reject);
      daemon.port = daemon.server.address().port;
      resolve(daemon);
    });
  });
}

/**
 * Begin the closing handshake of `conn` and keep the connection: the
 * socket of the page is CLOSING from its answer on (`conn.closingAt`)
 * until the test cuts the connection.
 */
function beginClose(conn) {
  conn.holdsClose = true;
  conn.socket.write(Buffer.from([0x88, 0x00]));
}

/** Cut the connection `conn` as a network that went away does. */
function cut(conn) {
  conn.socket.destroy();
}

/** Stop `daemon`: cut what is left of its connections and free its port. */
function stopDaemon(daemon) {
  daemon.connections.forEach(cut);
  daemon.server.close();
}

module.exports = {startDaemon, stopDaemon, sendFrame, beginClose, cut};
