// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// A page of the benchmark: one WebSocket to a kiss-web daemon that
// speaks the page's side of the wire protocol as media/transport.js
// does (the `auth` frame, the parts of a big frame joined, the slices
// of a transcript gathered, one JSON event per frame), on V8 like the
// page it stands for, through a
// WebSocket client that inflates in place as a browser does
// (page_socket.mjs).
//
//   node page_viewer.mjs <ws url> <origin | -> <password>
//
// A loopback page names its `origin` (the daemon admits it without a
// password); `-` sends none, as a page behind TLS does, which logs in
// with the password.  The driver (run_bench.py) writes one JSON
// command per line on stdin and reads one JSON answer per line:
//
//   {"op":"connects","count":K}   K fresh connections, one after the
//       other: the nanoseconds from the dial to the first `pong`.
//   {"op":"open"}                 the connection every later op uses.
//   {"op":"send","cmd":{...}}     send a command; no answer.
//   {"op":"rr","cmd":{...},"reply":"pong","count":N,"match":{...}}
//       N round trips, one after the other: nanoseconds of each, and
//       the `error` of the last reply.  A reply has the type `reply`
//       and the fields of `match`.
//   {"op":"await","match":{...}}  answer once a frame has the fields
//       of `match`.
//   {"op":"collect","id":"...","n":N}
//       answer `armed` at once and `collect` once the N events of a
//       stream have arrived (bench_sea.py stamps them): per event the
//       nanoseconds from its stamp to this page's handler (`spans`),
//       the nanoseconds between the arrivals of every two events
//       that follow each other (`gaps`), `total` from the first
//       event's stamp to the last one's arrival, and whether they
//       came in order.
//   {"op":"replay","cmd":{...}}   send a `resumeSession` and wait for
//       the tab's `task_events`: nanoseconds, events and characters.
//   {"op":"quit"}
//
// Times are CLOCK_MONOTONIC nanoseconds, which every process of the
// machine shares.

import readline from 'node:readline';

import {Socket} from './page_socket.mjs';

const [url, origin, password] = process.argv.slice(2);
const now = () => process.hrtime.bigint();
const answer = obj => process.stdout.write(JSON.stringify(obj) + '\n');
const BUNDLE_HEAD = '{"type": "bundle"}\n';

/** One connection: authenticated, its frames joined and parsed. */
class Page {
  constructor() {
    this.parts = [];
    // The transcript whose slices are gathered: its id, the events
    // and the characters that came so far.
    this.sliced = null;
    this.events = [];
    this.chars = 0;
    this.listeners = new Set();
  }

  /** The frame *data* whole, or null while parts of it are still to come. */
  join(data) {
    if (data.indexOf('{"type": "part"') !== 0) return data;
    const part = JSON.parse(data);
    if (part.seq !== this.parts.length) {
      this.parts = [];
      if (part.seq !== 0) return null;
    }
    this.parts.push(part.data);
    if (part.more === true) return null;
    const whole = this.parts.join('');
    this.parts = [];
    return whole;
  }

  /**
   * The whole frame *msg* (it came as *chars* characters) with the
   * characters it took, or null for a slice of a transcript and for a
   * frame whose slices were not gathered (transport.js, `_joinSlice`).
   */
  gather(msg, chars) {
    const last = msg.type !== 'slice';
    if (last && msg.sliced === undefined) return [msg, chars];
    const id = last ? msg.sliced : msg.id;
    if (id !== this.sliced) {
      this.sliced = last ? null : id;
      this.events = [];
      this.chars = 0;
      if (last) return null;
    }
    for (const event of msg.events) this.events.push(event);
    this.chars += chars;
    if (!last) return null;
    delete msg.sliced;
    msg.events = this.events;
    this.sliced = null;
    this.events = [];
    return [msg, this.chars];
  }

  /** Dial, log in and ping; resolve with the nanoseconds to the pong. */
  open() {
    return new Promise((resolve, reject) => {
      const started = now();
      const ws = new Socket(url, origin === '-' ? '' : origin);
      this.ws = ws;
      ws.onopen = () =>
        ws.send(
          JSON.stringify({
            type: 'auth', password, parts: true, bundle: true, slices: true,
          }),
        );
      ws.onerror = event => reject(new Error('socket error ' + event.message));
      ws.onclose = event => reject(new Error('closed ' + event.code));
      ws.onmessage = event => {
        const whole = this.join(event.data);
        if (whole === null) return;
        // The frames of a burst come as one, a line each (transport.js).
        const frames = whole.startsWith(BUNDLE_HEAD)
          ? whole.slice(BUNDLE_HEAD.length).split('\n')
          : [whole];
        for (const text of frames) {
          const gathered = this.gather(JSON.parse(text), text.length);
          if (gathered === null) continue;
          const [msg, chars] = gathered;
          if (msg.type === 'heartbeat') continue;
          if (msg.type === 'auth_ok') this.send({type: 'ping'});
          else if (msg.type === 'pong') resolve(Number(now() - started));
          for (const listener of this.listeners) listener(msg, chars);
        }
      };
    });
  }

  /** Send *cmd*; a page that logged in with a password stamps it on every frame. */
  send(cmd) {
    this.ws.send(JSON.stringify(password ? {password, ...cmd} : cmd));
  }

  /** Resolve with the first frame *accepts* returns true for. */
  next(accepts) {
    return new Promise(resolve => {
      const listener = (msg, chars) => {
        if (!accepts(msg)) return;
        this.listeners.delete(listener);
        resolve({msg, chars});
      };
      this.listeners.add(listener);
    });
  }
}

const page = new Page();

async function connects(count) {
  const spans = [];
  for (let i = 0; i < count; i++) {
    const fresh = new Page();
    spans.push(await fresh.open());
    fresh.ws.onclose = null;
    fresh.ws.close();
  }
  return spans;
}

/** Whether *msg* has every field of *match*. */
function matches(msg, match) {
  for (const key in match) if (msg[key] !== match[key]) return false;
  return true;
}

async function roundTrips(cmd, match, count) {
  const spans = [];
  let error = '';
  for (let i = 0; i < count; i++) {
    const started = now();
    const got = page.next(msg => matches(msg, match));
    page.send(cmd);
    error = (await got).msg.error || '';
    spans.push(Number(now() - started));
  }
  return {spans, error};
}

function collect(id, n) {
  const prefix = id + ':';
  const spans = new Array(n);
  const gaps = [];
  let count = 0;
  let ordered = true;
  let first = 0n;
  let last = 0n;
  const listener = msg => {
    if (msg.type !== 'text_delta' || !msg.text.startsWith(prefix)) return;
    const at = now();
    const fields = msg.text.split(':', 3);
    const stamp = BigInt(fields[2]);
    if (Number(fields[1]) !== count) ordered = false;
    spans[count] = Number(at - stamp);
    if (count === 0) first = stamp;
    else gaps.push(Number(at - last));
    last = at;
    count += 1;
    if (count < n) return;
    page.listeners.delete(listener);
    answer({op: 'collect', id, ordered, spans, gaps, total: Number(at - first)});
  };
  page.listeners.add(listener);
  answer({op: 'armed', id});
}

async function replay(cmd) {
  const started = now();
  const got = page.next(
    msg => msg.type === 'task_events' && msg.tabId === cmd.tabId,
  );
  page.send(cmd);
  const {msg, chars} = await got;
  return {ns: Number(now() - started), events: msg.events.length, chars};
}

async function obey(line) {
  const req = JSON.parse(line);
  if (req.op === 'connects')
    answer({op: 'connects', spans: await connects(req.count)});
  else if (req.op === 'open') answer({op: 'open', ns: await page.open()});
  else if (req.op === 'send') page.send(req.cmd);
  else if (req.op === 'rr') {
    const match = {type: req.reply, ...req.match};
    answer({op: 'rr', ...(await roundTrips(req.cmd, match, req.count))});
  } else if (req.op === 'await') {
    await page.next(msg => matches(msg, req.match));
    answer({op: 'await'});
  }
  else if (req.op === 'collect') collect(req.id, req.n);
  else if (req.op === 'replay') answer({op: 'replay', ...(await replay(req.cmd))});
  else if (req.op === 'quit') process.exit(0);
}

let queue = Promise.resolve();
readline.createInterface({input: process.stdin}).on('line', line => {
  queue = queue.then(() => obey(line)).catch(err => {
    answer({op: 'error', error: String(err && err.message)});
    process.exit(1);
  });
});
