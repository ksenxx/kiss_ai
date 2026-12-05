// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Shared helpers of the suites that drive the user chat's view
// (media/userChat.js): a jsdom page with the real panelCopy.js,
// userChatEmoji.js, userChatFormat.js and userChat.js, a view opened
// on it, the events of the daemon as DESIGN 4.4 writes them, and what
// a user does to the view (press, type, keys, drop, paste).
//
// What jsdom lacks is stood in for here, the way the other suites of
// this directory do it, and each stand-in records what the view did
// with it:
//
// - a clock the test moves (`advance`): setTimeout, setInterval and
//   Date.now of the page;
// - URL.createObjectURL / revokeObjectURL (`urls`, `revoked`);
// - IntersectionObserver (`observers`: call an observer's `callback`
//   with the records it is to see);
// - ResizeObserver (`resizers`: `resize` tells the observers of an
//   element that its box changed);
// - navigator.clipboard (`copied`);
// - createImageBitmap, parked until the test settles it (`decodes`);
// - navigator.mediaDevices and MediaRecorder (`media`);
// - the sizes of elements, which jsdom never lays out (`layout`).
//
// An exception inside one of the view's listeners does not reach the
// test by itself (jsdom reports it to its console), so every helper
// that dispatches an event fails the test when one was reported.
'use strict';

// Dates are written for where the reader is: the suites read them in UTC.
process.env.TZ = 'UTC';

const fs = require('fs');
const path = require('path');
const {JSDOM, VirtualConsole} = require('jsdom');

const MEDIA = path.join(__dirname, '..', 'media');

// The page's user, the other member, and their conversation.
const ME = 'me@x.org';
const PEER = 'kim@y.org';
const CONVERSATION = 7;
// The page's clock starts here: Thursday 3 December 2026, 21:00 UTC.
const T0 = Date.UTC(2026, 11, 3, 21, 0, 0);
// The timers of a view that waits for nothing else: its wait for
// midnight, when it names the days of its lists anew.
const IDLE_TIMERS = 1;

/** The text of a media file, named `sourceUrl` for the coverage gate. */
function media(name, sourceUrl) {
  const src = fs.readFileSync(path.join(MEDIA, name), 'utf8');
  return sourceUrl ? src + '\n//# sourceURL=' + sourceUrl : src;
}

/** A value made in the page as one of this realm, for deepStrictEqual. */
function plain(value) {
  return JSON.parse(JSON.stringify(value));
}

/** Let promises and what they start settle (a file read takes a few turns). */
async function flush() {
  for (let turn = 0; turn < 8; turn++) {
    await new Promise(resolve => setImmediate(resolve));
  }
}

/** The page's clock: its timers run when the test moves it. */
function installClock(page) {
  const win = page.win;
  const timers = new Map();
  let nextId = 0;
  const arm = (fn, ms, every, args) => {
    nextId++;
    timers.set(nextId, {fn, args, at: page.now + (ms || 0), every});
    return nextId;
  };
  page.timers = timers;
  win.setTimeout = (fn, ms, ...args) => arm(fn, ms, 0, args);
  win.setInterval = (fn, ms, ...args) => arm(fn, ms, ms, args);
  win.clearTimeout = id => timers.delete(id);
  win.clearInterval = id => timers.delete(id);
  win.Date.now = () => page.now;
}

/** Stand-ins for URL.createObjectURL and revokeObjectURL. */
function installUrls(page) {
  page.urls = new Map();
  page.revoked = [];
  page.win.URL.createObjectURL = blob => {
    const url = 'blob:chat/' + (page.urls.size + 1);
    page.urls.set(url, blob);
    return url;
  };
  page.win.URL.revokeObjectURL = url => page.revoked.push(url);
}

/** A stand-in for IntersectionObserver that sees what the test says. */
function installObserver(page) {
  page.observers = [];
  page.win.IntersectionObserver = class {
    constructor(callback, options) {
      this.callback = callback;
      this.options = options;
      this.observed = new Set();
      this.disconnected = false;
      page.observers.push(this);
    }
    observe(el) {
      this.observed.add(el);
    }
    unobserve(el) {
      this.observed.delete(el);
    }
    disconnect() {
      this.observed.clear();
      this.disconnected = true;
    }
  };
}

/**
 * A stand-in for ResizeObserver that reports what the test says
 * (`resize`).  It says nothing by itself: every box of jsdom has the
 * size 0, which a browser does not report either.
 */
function installResizer(page) {
  page.resizers = [];
  page.win.ResizeObserver = class {
    constructor(callback) {
      this.callback = callback;
      this.observed = new Set();
      this.disconnected = false;
      page.resizers.push(this);
    }
    observe(el) {
      this.observed.add(el);
    }
    unobserve(el) {
      this.observed.delete(el);
    }
    disconnect() {
      this.observed.clear();
      this.disconnected = true;
    }
  };
}

/** A stand-in for navigator.clipboard: `mode` is ok or fail. */
function installClipboard(page, mode) {
  page.copied = [];
  const clipboard = {
    writeText(text) {
      if (mode === 'fail') return page.win.Promise.reject(new Error('denied'));
      page.copied.push(text);
      return page.win.Promise.resolve();
    },
  };
  Object.defineProperty(page.win.navigator, 'clipboard', {
    value: clipboard,
    configurable: true,
  });
}

/** A stand-in for createImageBitmap that parks every call (`decodes`). */
function installDecoder(page) {
  page.decodes = [];
  page.win.createImageBitmap = blob =>
    new page.win.Promise((resolve, reject) => {
      page.decodes.push({blob, resolve, reject});
    });
}

/** A stand-in for a MediaStream of `count` tracks. */
function newStream(win, count) {
  const tracks = [];
  for (let n = 0; n < count; n++) {
    const target = new win.EventTarget();
    tracks.push({
      stopped: false,
      stop() {
        this.stopped = true;
      },
      addEventListener(type, listener) {
        target.addEventListener(type, listener);
      },
      /** The browser ended the track (the user stopped sharing). */
      end() {
        target.dispatchEvent(new win.Event('ended'));
      },
    });
  }
  return {tracks, getTracks: () => tracks};
}

/**
 * Stand-ins for navigator.mediaDevices and MediaRecorder.  Every
 * request for a microphone, camera or screen is parked in
 * `media.asked` until the test grants or refuses it.  `recorder` is
 * true, false (the browser has none) or 'throws' (it cannot record
 * the stream); `display` says whether the screen can be shared.
 * A recorder keeps the `options` it was made with; `media.formats`
 * lists the types it can write (null: every type) and
 * `media.mimeType` is the type it says it writes.
 */
function installMedia(page, recorder, display) {
  const win = page.win;
  const mediaState = {
    asked: [],
    recorders: [],
    formats: null,
    mimeType: 'audio/webm;codecs=opus',
    /** Grant the oldest request: the stream of `tracks` tracks it gets. */
    grant(tracks) {
      const stream = newStream(win, tracks || 1);
      mediaState.asked.shift().resolve(stream);
      return stream;
    },
    /** Refuse the oldest request with a DOMException called `name`. */
    refuse(name) {
      const err = Object.assign(new Error(name), {name});
      mediaState.asked.shift().reject(err);
    },
  };
  page.media = mediaState;
  const ask = (kind, constraints) =>
    new win.Promise((resolve, reject) => {
      mediaState.asked.push({kind, constraints, resolve, reject});
    });
  const devices = {getUserMedia: constraints => ask('user', constraints)};
  if (display) devices.getDisplayMedia = c => ask('display', c);
  Object.defineProperty(win.navigator, 'mediaDevices', {
    value: devices,
    configurable: true,
  });
  if (!recorder) return;
  win.MediaRecorder = class extends win.EventTarget {
    static isTypeSupported(type) {
      return !mediaState.formats || mediaState.formats.includes(type);
    }
    constructor(stream, options) {
      super();
      if (recorder === 'throws') {
        throw Object.assign(new Error('cannot record'), {
          name: 'NotSupportedError',
        });
      }
      this.stream = stream;
      this.options = options;
      this.state = 'inactive';
      this.mimeType = mediaState.mimeType;
      this.slice = 0;
      mediaState.recorders.push(this);
    }
    start(slice) {
      this.state = 'recording';
      this.slice = slice;
    }
    /**
     * As a browser does: the rest of the recording, then `stop`,
     * later; a recorder that is not recording refuses.
     */
    stop() {
      if (this.state === 'inactive') {
        throw Object.assign(new Error('not recording'), {
          name: 'InvalidStateError',
        });
      }
      this.state = 'inactive';
      Promise.resolve().then(() => {
        this.emit('');
        this.dispatchEvent(new win.Event('stop'));
      });
    }
    /** A slice of the recording is ready ('' is an empty one). */
    emit(bytes) {
      const ev = new win.Event('dataavailable');
      ev.data = new win.Blob(bytes ? [bytes] : []);
      this.dispatchEvent(ev);
    }
  };
}

/**
 * A page for the chat view.  Options, all optional:
 *
 * - `hljs`: load the real highlight.min.js first (code is coloured);
 * - `observer: false`: a browser without IntersectionObserver;
 * - `resizer: false`: a browser without ResizeObserver;
 * - `clipboard`: 'ok' (default), 'fail' (writes are refused) or 'none'
 *   (a browser without navigator.clipboard);
 * - `decoder: false`: a browser without createImageBitmap;
 * - `recorder`: true (default), false or 'throws' (see installMedia);
 * - `display: false`: a browser that cannot share the screen;
 * - `platform`: navigator.platform (jsdom's is '');
 * - `before(win)`: called before the view's scripts are loaded.
 *
 * @returns {object} The page: `win`, `doc`, `now` (the clock, in ms),
 *     `errors` (exceptions jsdom reported) and what the stand-ins
 *     record (see the top of this file).
 */
function makePage(options) {
  const o = options || {};
  const errors = [];
  const virtualConsole = new VirtualConsole();
  virtualConsole.on('jsdomError', err => errors.push(err));
  const dom = new JSDOM('<!DOCTYPE html><body></body>', {
    runScripts: 'outside-only',
    pretendToBeVisual: true,
    url: 'https://machine.example/',
    virtualConsole,
  });
  const win = dom.window;
  const page = {win, doc: win.document, now: T0, errors};
  installClock(page);
  installUrls(page);
  if (o.observer !== false) installObserver(page);
  if (o.resizer !== false) installResizer(page);
  if (o.clipboard !== 'none') installClipboard(page, o.clipboard || 'ok');
  if (o.decoder !== false) installDecoder(page);
  installMedia(
    page,
    o.recorder === undefined ? true : o.recorder,
    o.display !== false,
  );
  if (o.platform) {
    Object.defineProperty(win.navigator, 'platform', {value: o.platform});
  }
  if (o.before) o.before(win);
  if (o.hljs) win.eval(media('highlight.min.js'));
  win.eval(media('panelCopy.js'));
  win.eval(media('userChatEmoji.js', 'userchat-emoji.js'));
  win.eval(media('userChatFormat.js', 'userchat-format.js'));
  win.eval(media('userChat.js', 'userchat-view.js'));
  return page;
}

/** Fail the test when a listener of the page threw. */
function check(page) {
  if (!page.errors.length) return;
  const err = page.errors.shift();
  throw err.detail || err;
}

/**
 * Move the page's clock on by `ms`, running the timers that fall due
 * on the way, each at its own time and in the order of their times.
 */
function advance(page, ms) {
  const end = page.now + ms;
  for (;;) {
    let next = null;
    for (const [id, timer] of page.timers) {
      if (timer.at <= end && (!next || timer.at < next.timer.at)) {
        next = {id, timer};
      }
    }
    if (!next) break;
    page.now = Math.max(page.now, next.timer.at);
    if (next.timer.every) next.timer.at += next.timer.every;
    else page.timers.delete(next.id);
    next.timer.fn(...next.timer.args);
  }
  page.now = end;
  check(page);
}

/**
 * Give an element the sizes a browser would lay it out with: any of
 * scrollHeight, clientHeight, offsetTop, offsetHeight, offsetWidth,
 * and `rect` (what getBoundingClientRect answers).
 */
function layout(el, sizes) {
  for (const [name, value] of Object.entries(sizes)) {
    if (name === 'rect') el.getBoundingClientRect = () => value;
    else Object.defineProperty(el, name, {value, configurable: true});
  }
}

/**
 * The box of `el` has another size (give it with `layout` first):
 * the ResizeObservers that observe the element are told, as a browser
 * tells them, with a record that names the element.
 */
function resize(page, el) {
  for (const observer of page.resizers) {
    if (observer.observed.has(el)) observer.callback([{target: el}], observer);
  }
}

/** Dispatch `ev` at `target` and fail when a listener threw. */
function dispatch(page, target, ev) {
  target.dispatchEvent(ev);
  check(page);
  return ev;
}

/** Press a control: a click, as the mouse, a touch or Enter on it makes. */
function press(page, target) {
  target.click();
  check(page);
}

/**
 * A key goes down on `target`.  `init` holds the rest of the event
 * (shiftKey, ctrlKey, metaKey, altKey, code, isComposing).
 *
 * @returns {KeyboardEvent} The event, to ask whether it was consumed.
 */
function key(page, target, name, init) {
  const ev = new page.win.KeyboardEvent(
    'keydown',
    Object.assign({key: name, bubbles: true, cancelable: true}, init),
  );
  return dispatch(page, target, ev);
}

/** A key comes up on `target` (the caret may have moved). */
function keyUp(page, target, name) {
  const ev = new page.win.KeyboardEvent('keyup', {key: name, bubbles: true});
  return dispatch(page, target, ev);
}

/**
 * Type into a text box as a user does: `text` becomes its content,
 * the caret stands after it (or at `caret`), and the box says so.
 */
function type(page, input, text, caret) {
  const at = caret === undefined ? text.length : caret;
  input.focus();
  input.value = text;
  input.setSelectionRange(at, at);
  dispatch(page, input, new page.win.Event('input', {bubbles: true}));
}

/** A file as the page's own File object. */
function fileOf(page, name, type, content) {
  return new page.win.File([content], name, {type});
}

/** Pick `files` with a composer's hidden file input. */
function choose(page, input, files) {
  Object.defineProperty(input, 'files', {value: files, configurable: true});
  dispatch(page, input, new page.win.Event('change', {bubbles: true}));
}

/** Paste `files` into a text box (none: a paste of text only). */
function paste(page, input, files) {
  const ev = new page.win.Event('paste', {bubbles: true, cancelable: true});
  ev.clipboardData = {files};
  return dispatch(page, input, ev);
}

/**
 * A drag event (`dragover`, `dragleave` or `drop`) at `target`
 * carrying `files`; `types` is what the drag says it holds (default:
 * `['Files']`), `related` where a dragleave goes to.
 */
function drag(page, target, name, files, types, related) {
  const ev = new page.win.Event(name, {bubbles: true, cancelable: true});
  ev.dataTransfer = {files: files || [], types: types || ['Files']};
  ev.relatedTarget = related || null;
  return dispatch(page, target, ev);
}

/**
 * The page's document goes to the background (`hidden` true) or comes
 * back, as when the user switches browser tabs.
 */
function setDocumentHidden(page, hidden) {
  Object.defineProperty(page.doc, 'hidden', {
    value: hidden,
    configurable: true,
  });
  dispatch(page, page.doc, new page.win.Event('visibilitychange'));
}

/**
 * A Message as the daemon sends it (DESIGN 3.2 and 9.1): from the
 * peer, a minute after the message before it, never changed since it
 * was sent (`rev` 1), with its empty lists as null, as the tunnel
 * server writes them.  `fields` overrides any of it.
 */
function message(id, fields) {
  return Object.assign(
    {
      id,
      conversation: CONVERSATION,
      sender: PEER,
      ts: T0 - 3600000 + id * 60000,
      text: 'message ' + id,
      thread: 0,
      replies: 0,
      last_reply: 0,
      edited: 0,
      deleted: 0,
      rev: 1,
      client_id: '',
      files: null,
      reactions: null,
      previews: null,
    },
    fields,
  );
}

/** The daemon's answer to userChatOpen; `fields` overrides any of it. */
function opened(fields) {
  return Object.assign(
    {
      type: 'userChatOpened',
      peer: PEER,
      conversation: CONVERSATION,
      members: [ME, PEER],
      messages: [],
      more: false,
      read: Object.freeze({}),
      limits: {fileBytes: 26214400, textChars: 40000, filesPerMessage: 10},
    },
    fields,
  );
}

/** A userChatEvent of `kind` (message, edit, delete, react) about `m`. */
function chatEvent(kind, m) {
  return {
    type: 'userChatEvent',
    conversation: m.conversation,
    members: [ME, PEER],
    kind,
    message: m,
  };
}

/** The daemon's answer to userChatHistory; `fields` overrides any of it. */
function history(fields) {
  return Object.assign(
    {
      type: 'userChatHistory',
      conversation: CONVERSATION,
      thread: 0,
      before: 0,
      messages: [],
      more: false,
      read: Object.freeze({}),
    },
    fields,
  );
}

/**
 * A view on `page`, in the document, as main.js makes one for a tab.
 * Options: `online` (default true), `shown: false` to leave the tab
 * in the background, `opened: false` to leave userChatOpen unanswered,
 * and anything of `opened()` (messages, more, read, limits, ...) for
 * the answer; its `peer` (default PEER) is the view's too.
 *
 * @returns {object} The chat: `view`, `sent` (the commands the view
 *     sent, oldest first), `page`, and the elements of its two panes
 *     (`main`, `thread`: `el`, `scroll`, `list`, `input`, `jump`).
 */
function openChat(page, options) {
  const o = options || {};
  const fields = Object.assign({}, o);
  const sent = [];
  // The chunks finishUploads has not answered yet (`take` empties `sent`).
  const chunks = [];
  const view = page.win.UserChatView.create({
    me: ME,
    peer: o.peer || PEER,
    send: msg => {
      sent.push(msg);
      if (msg.type === 'userChatUpload') chunks.push(msg);
    },
    online: o.online !== false,
  });
  for (const name of ['online', 'shown', 'opened']) delete fields[name];
  page.doc.body.appendChild(view.el);
  const pane = selector => {
    const el = view.el.querySelector(selector);
    return {
      el,
      scroll: el.querySelector('.uc-scroll'),
      list: el.querySelector('.uc-list'),
      input: el.querySelector('.uc-input'),
      jump: el.querySelector('.uc-jump'),
    };
  };
  const chat = {
    view,
    sent,
    page,
    main: pane('.uc-main'),
    thread: pane('.uc-thread'),
    nextFile: 100,
    chunks,
  };
  if (o.shown !== false) view.shown();
  if (o.opened !== false) view.event(opened(fields));
  check(page);
  return chat;
}

/** The commands a view sent since the last take, oldest first. */
function take(chat) {
  return plain(chat.sent.splice(0));
}

/** The rows of a pane's list ('main' or 'thread'), top to bottom. */
function rows(chat, pane) {
  return Array.from(chat[pane || 'main'].list.querySelectorAll('.uc-row'));
}

/** What the rows of a pane say: the text of each message, top to bottom. */
function texts(chat, pane) {
  return rows(chat, pane).map(row => row.querySelector('.uc-body').textContent);
}

/** The row of the message of id `id` in a pane, or null. */
function rowOf(chat, id, pane) {
  return chat[pane || 'main'].list.querySelector(`[data-key="m${id}"]`);
}

/** The button of act `act` inside `el` (a row, a composer, the view). */
function button(el, act) {
  return el.querySelector(`[data-act="${act}"]`);
}

/**
 * Play the daemon for the uploads of a view: acknowledge each chunk
 * it has sent, in order, and after a last chunk say the file is
 * stored (ids from 100 on), until the view sends no more chunks.
 *
 * @returns {Promise<Array<object>>} The File objects stored, in order.
 */
async function finishUploads(chat) {
  const stored = [];
  await flush();
  while (chat.chunks.length) {
    const cmd = chat.chunks.shift();
    chat.view.event({
      type: 'userChatUploadAck',
      uploadId: cmd.uploadId,
      seq: cmd.seq,
    });
    if (cmd.last) {
      const file = {
        id: chat.nextFile++,
        name: cmd.name,
        type: cmd.mime,
        size: cmd.size,
        meta: plain(cmd.meta),
      };
      stored.push(file);
      chat.view.event({
        type: 'userChatUploaded',
        uploadId: cmd.uploadId,
        file,
      });
    }
    await flush();
  }
  check(chat.page);
  return stored;
}

/**
 * Play the daemon for a download: the bytes of file `id` as
 * userChatFile chunks of `size` bytes (default: one chunk).
 */
async function serveFile(chat, id, bytes, size) {
  const data = Buffer.from(bytes);
  const step = size || Math.max(1, data.length);
  for (let seq = 0, at = 0; seq === 0 || at < data.length; seq++, at += step) {
    chat.view.event({
      type: 'userChatFile',
      file: id,
      seq,
      data: data.subarray(at, at + step).toString('base64'),
      last: at + step >= data.length,
    });
  }
  await flush();
  check(chat.page);
}

module.exports = {
  ME,
  PEER,
  CONVERSATION,
  T0,
  IDLE_TIMERS,
  makePage,
  openChat,
  check,
  advance,
  flush,
  layout,
  resize,
  dispatch,
  press,
  key,
  keyUp,
  type,
  fileOf,
  choose,
  paste,
  drag,
  setDocumentHidden,
  message,
  opened,
  chatEvent,
  history,
  plain,
  take,
  rows,
  texts,
  rowOf,
  button,
  finishUploads,
  serveFile,
};
