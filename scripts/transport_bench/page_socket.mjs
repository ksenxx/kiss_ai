// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The WebSocket client of the benchmark's Node pages.
//
// Node's own WebSocket inflates a compressed message on its thread
// pool: two more thread wake-ups per frame, 0.1 to 0.4 ms that no
// browser page pays (a browser inflates in place), and that would be
// booked as latency of the daemon.  This client offers what a browser
// offers (permessage-deflate with context takeover), inflates in
// place with the one inflate stream a browser keeps for a
// connection, masks what it sends and sends it uncompressed, as the
// protocol allows.  It has the handlers a page sets on a WebSocket:
// onopen, onmessage({data}), onerror({message}), onclose({code}).

import crypto from 'node:crypto';
import net from 'node:net';
import tls from 'node:tls';
import zlib from 'node:zlib';

const TEXT = 1;
const CLOSE = 8;
const PING = 9;
const PONG = 10;
// What a sender cuts off the end of a compressed message (RFC 7692, 7.2.1).
const TAIL = Buffer.from([0x00, 0x00, 0xff, 0xff]);

export class Socket {
  /** Dial *url* (ws:// or wss://), naming *origin* when it is not ''. */
  constructor(url, origin) {
    const {protocol, hostname, port, pathname} = new URL(url);
    this.chunks = [];
    this.size = 0;
    this.need = 1;
    this.upgraded = false;
    this.message = [];
    this.compressed = false;
    // The connection's inflate stream.  Node's zlib has no call that
    // inflates a chunk in place and keeps the stream: _processChunk
    // without a callback does, except that it closes the stream's
    // handle when it is done.  So the handle's close does nothing, and
    // inflate() gives the stream its handle back.  (A new stream per
    // message with the earlier text as its dictionary costs 30 to
    // 60 µs per small message of an idle connection, this 10 to 15.)
    this.inflater = zlib.createInflateRaw();
    this.handle = this.inflater._handle;
    this.handle.close = () => {};
    this.code = 1006;
    // The daemon's certificate is self-signed.
    const options = {host: hostname, port: Number(port), rejectUnauthorized: false};
    const request = [
      `GET ${pathname} HTTP/1.1`,
      `Host: ${hostname}:${port}`,
      'Upgrade: websocket',
      'Connection: Upgrade',
      `Sec-WebSocket-Key: ${crypto.randomBytes(16).toString('base64')}`,
      'Sec-WebSocket-Version: 13',
      'Sec-WebSocket-Extensions: permessage-deflate; client_max_window_bits',
    ];
    if (origin) request.push(`Origin: ${origin}`);
    const dialled = () => this.sock.write(request.join('\r\n') + '\r\n\r\n');
    this.sock =
      protocol === 'wss:' ? tls.connect(options, dialled) : net.connect(options, dialled);
    this.sock.setNoDelay(true);
    this.sock.on('data', chunk => this.feed(chunk));
    this.sock.on('error', err => this.onerror && this.onerror(err));
    this.sock.on('close', () => this.onclose && this.onclose({code: this.code}));
  }

  /** Take in what arrived; handle every frame that is now complete. */
  feed(chunk) {
    this.chunks.push(chunk);
    this.size += chunk.length;
    if (this.size < this.need) return;
    let data = this.chunks.length === 1 ? chunk : Buffer.concat(this.chunks);
    if (!this.upgraded) data = this.upgrade(data);
    let at = 0;
    while (this.upgraded) {
      const length = this.frameLength(data, at);
      if (at + length > data.length) {
        this.need = length;
        break;
      }
      const short = data[at + 1] & 0x7f;
      const head = short === 127 ? 10 : short === 126 ? 4 : 2;
      this.frame(data[at], data.subarray(at + head, at + length));
      at += length;
    }
    data = data.subarray(at);
    this.chunks = data.length ? [data] : [];
    this.size = data.length;
  }

  /** The bytes of *data* after the upgrade's answer; *data* itself while the answer is short. */
  upgrade(data) {
    const end = data.indexOf('\r\n\r\n');
    if (end < 0) {
      this.need = data.length + 1;
      return data;
    }
    const status = data.subarray(0, data.indexOf('\r\n')).toString('latin1');
    if (!status.startsWith('HTTP/1.1 101 ')) {
      this.sock.destroy(new Error('upgrade refused: ' + status));
      return Buffer.alloc(0);
    }
    this.upgraded = true;
    if (this.onopen) this.onopen();
    return data.subarray(end + 4);
  }

  /** The length of the frame at *at*, header included; more than is there while it is unknown. */
  frameLength(data, at) {
    const have = data.length - at;
    if (have < 2) return have + 1;
    const short = data[at + 1] & 0x7f;
    if (short < 126) return 2 + short;
    if (short === 126) return have < 4 ? have + 1 : 4 + data.readUInt16BE(at + 2);
    return have < 10 ? have + 1 : 10 + Number(data.readBigUInt64BE(at + 2));
  }

  /** Handle one frame: its first byte and its payload (a server masks nothing). */
  frame(first, payload) {
    const opcode = first & 0x0f;
    if (opcode === PING) return this.write(PONG, payload);
    if (opcode === PONG) return;
    if (opcode === CLOSE) {
      if (payload.length >= 2) this.code = payload.readUInt16BE(0);
      this.sock.end();
      return;
    }
    if (opcode !== 0) this.compressed = (first & 0x40) !== 0;
    this.message.push(payload);
    if (!(first & 0x80)) return;
    let data = this.message.length === 1 ? payload : Buffer.concat(this.message);
    this.message = [];
    if (this.compressed) data = this.inflate(data);
    if (this.onmessage) this.onmessage({data: data.toString()});
  }

  /**
   * Inflate one message; what the earlier ones held is its window.
   * A short answer is the stream's own buffer: it holds the message
   * until the next one is inflated.
   */
  inflate(data) {
    try {
      return this.inflater._processChunk(
        Buffer.concat([data, TAIL]),
        zlib.constants.Z_SYNC_FLUSH,
      );
    } finally {
      this.inflater._handle = this.handle;
      // _processChunk listens for an error anew at every call.
      this.inflater.removeAllListeners('error');
    }
  }

  /** Send one masked frame. */
  write(opcode, payload) {
    const length = payload.length;
    const head = length < 126 ? 6 : length < 65536 ? 8 : 14;
    const frame = Buffer.allocUnsafe(head + length);
    frame[0] = 0x80 | opcode;
    if (length < 126) frame[1] = 0x80 | length;
    else if (length < 65536) {
      frame[1] = 0x80 | 126;
      frame.writeUInt16BE(length, 2);
    } else {
      frame[1] = 0x80 | 127;
      frame.writeBigUInt64BE(BigInt(length), 2);
    }
    const mask = crypto.randomBytes(4);
    mask.copy(frame, head - 4);
    for (let i = 0; i < length; i++) frame[head + i] = payload[i] ^ mask[i & 3];
    this.sock.write(frame);
  }

  /** Send *text* as one message. */
  send(text) {
    this.write(TEXT, Buffer.from(text));
  }

  /** Say goodbye and hang up. */
  close() {
    this.write(CLOSE, Buffer.alloc(0));
    this.sock.end();
  }
}
