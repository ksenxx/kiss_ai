// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// E2E tests for the files of the user chat's view (media/userChat.js):
// how a file of a message is shown (a picture, a player, a text with
// its first lines, a card), fetched in chunks and saved; that only the
// types of the allow-list are shown in the page and that nothing a
// sender chose becomes markup; how files are attached (the button, a
// drop, a paste), measured, uploaded chunk by chunk behind the
// daemon's acknowledgements, limited and sent with a message; and
// what a reconnect and the closing of the tab do to the uploads and
// downloads under way.  The real modules run in a jsdom page
// (userChat_helpers.js), driven through UserChatView.create, the
// view's `event`, `reconnect` and `dispose`, and the DOM.
//
// Three things a browser does and jsdom does not are stood in for
// here, beside the stand-ins of the helpers:
//
// - saving a file: the press on an `<a download>` is recorded and
//   goes nowhere (`watchSaves`); jsdom would report a navigation it
//   cannot do;
// - playing: a browser loads a media element, and plays one that says
//   `autoplay`, once it has a source, whether it is in the page or
//   not; every element given a source is recorded (`watchPlayers`);
// - a file that can no longer be read (`goneFile`).
//
// Not asserted, because jsdom cannot show it: the focus on a player
// once it took the place of its button (jsdom does not take a media
// element with controls for focusable).

const assert = require('assert');
const {
  ME,
  PEER,
  CONVERSATION,
  T0,
  IDLE_TIMERS,
  makePage,
  openChat,
  advance,
  flush,
  dispatch,
  press,
  key,
  fileOf,
  choose,
  paste,
  drag,
  message,
  opened,
  chatEvent,
  plain,
  take,
  rows,
  rowOf,
  button,
  finishUploads,
  serveFile,
} = require('./userChat_helpers');

// Bytes of a file in one userChatUpload (DESIGN 4.4).
const CHUNK = 196608;

// The types the page shows, and as what; any other is only saved.
const LISTED = {
  'image/png': 'image',
  'image/jpeg': 'image',
  'image/gif': 'image',
  'image/webp': 'image',
  'image/avif': 'image',
  'image/bmp': 'image',
  'audio/mpeg': 'audio',
  'audio/mp4': 'audio',
  'audio/aac': 'audio',
  'audio/ogg': 'audio',
  'audio/wav': 'audio',
  'audio/x-wav': 'audio',
  'audio/webm': 'audio',
  'audio/flac': 'audio',
  'video/mp4': 'video',
  'video/webm': 'video',
  'video/ogg': 'video',
  'video/quicktime': 'video',
};

// What a hostile sender names a file, or writes into one.
const EVIL = '<img src=x onerror=alert(1)><script>alert(2)</script>';

/** A file of a message as the daemon names it (DESIGN 3.2). */
function stored(id, name, type, fields) {
  return Object.assign({id, name, type, size: 3, meta: {}}, fields);
}

/**
 * A chat whose one message, of the peer, holds `files`.  What the
 * view sent to open it is taken already.
 */
function chatWith(page, files, options) {
  const chat = openChat(
    page,
    Object.assign({messages: [message(1, {files})]}, options),
  );
  take(chat);
  return chat;
}

/** The card of file `id` in a pane's list ('main' or 'thread'). */
function card(chat, id, pane) {
  return chat[pane || 'main'].list.querySelector(`.uc-file[data-file="${id}"]`);
}

/** The picture in full that is open over the view, or null. */
function lightbox(chat) {
  return chat.view.el.querySelector('.uc-lightbox');
}

/** The command that asks the daemon for file `id`. */
function download(id) {
  return {type: 'userChatDownload', conversation: CONVERSATION, file: id};
}

/** The browser tells the view that `box` came on screen (or did not). */
function see(page, box, onScreen) {
  page.observers[0].callback([
    {target: box, isIntersecting: onScreen !== false},
  ]);
}

/** One userChatFile of the daemon: `bytes` as chunk `seq` of file `id`. */
function chunk(chat, id, seq, bytes, last) {
  chat.view.event({
    type: 'userChatFile',
    file: id,
    seq,
    data: Buffer.from(bytes).toString('base64'),
    last: Boolean(last),
  });
}

/** `count` bytes that differ from place to place. */
function bytesOf(count) {
  const bytes = Buffer.alloc(count);
  for (let i = 0; i < count; i++) bytes[i] = (i + (i >> 8)) % 251;
  return bytes;
}

/** The type and the bytes of the Blob behind an object URL of the page. */
async function blobAt(page, url) {
  const blob = page.urls.get(url);
  return {type: blob.type, bytes: Buffer.from(await blob.arrayBuffer())};
}

/**
 * Stand in for the browser's download: every `<a download>` that is
 * pressed is recorded (the name it saves under, its address, whether
 * it was in the page and hidden) and goes nowhere.
 */
function watchSaves(page) {
  const saves = [];
  const record = ev => {
    const a = ev.target;
    if (a.tagName !== 'A' || !a.hasAttribute('download')) return;
    ev.preventDefault();
    saves.push({
      name: a.download,
      url: a.href,
      inPage: a.isConnected,
      hidden: a.hidden,
    });
  };
  page.doc.addEventListener('click', record, true);
  return saves;
}

/**
 * Stand in for what jsdom lacks of a media element: a browser loads
 * one, and plays it when it says `autoplay`, as soon as it has a
 * source, whether it is in the page or not.  For `makePage({before})`:
 * `players` gets every media element that is given a source.
 */
function watchPlayers(win, players) {
  const proto = win.HTMLMediaElement.prototype;
  const src = Object.getOwnPropertyDescriptor(proto, 'src');
  Object.defineProperty(proto, 'src', {
    configurable: true,
    get: src.get,
    set(url) {
      src.set.call(this, url);
      players.push(this);
    },
  });
}

/**
 * A file the browser can name but no longer read (it was deleted or
 * locked after it was picked): reading any part of it fails.
 */
function goneFile(page, name, type) {
  const file = fileOf(page, name, type, 'gone');
  const fail = () => page.win.Promise.reject(new Error('NotReadableError'));
  file.slice = () => ({arrayBuffer: fail, text: fail});
  return file;
}

/**
 * A file whose bytes from place `from` on can no longer be read (the
 * disk it is on was taken out while it was uploaded).
 */
function fadingFile(page, name, type, content, from) {
  const file = fileOf(page, name, type, content);
  const slice = file.slice.bind(file);
  const fail = () => page.win.Promise.reject(new Error('NotReadableError'));
  file.slice = (start, end) =>
    start >= from ? {arrayBuffer: fail, text: fail} : slice(start, end);
  return file;
}

/** The composer of a pane and the parts of it the tests use. */
function composer(chat, pane) {
  const el = chat[pane || 'main'].el.querySelector('.uc-composer');
  return {
    el,
    files: el.querySelector('.uc-file-input'),
    chips: el.querySelector('.uc-chips'),
    notice: el.querySelector('.uc-notice'),
    attach: button(el, 'attach'),
    send: button(el, 'send'),
  };
}

/** What the chips of a composer say: [name, state] of each, in order. */
function chips(chat, pane) {
  return Array.from(composer(chat, pane).chips.children, chip => [
    chip.querySelector('.uc-chip-name').textContent,
    chip.querySelector('.uc-chip-info').textContent,
  ]);
}

/** The names on the chips of a composer, in order. */
function names(chat, pane) {
  return chips(chat, pane).map(chip => chip[0]);
}

/** Take the chip called `name` off a composer with its remove button. */
function remove(chat, name, pane) {
  const at = names(chat, pane).indexOf(name);
  const chip = composer(chat, pane).chips.children[at];
  press(chat.page, button(chip, 'unattach'));
}

/** The daemon has chunk `cmd` of an upload. */
function ack(chat, cmd) {
  chat.view.event({
    type: 'userChatUploadAck',
    uploadId: cmd.uploadId,
    seq: cmd.seq,
  });
}

/** The daemon stored the file of upload `cmd` as file `id`: the File. */
function store(chat, cmd, id) {
  const file = stored(id, cmd.name, cmd.mime, {size: cmd.size, meta: cmd.meta});
  chat.view.event({type: 'userChatUploaded', uploadId: cmd.uploadId, file});
  return file;
}

/**
 * Play the daemon until the uploads of a view rest: every chunk it
 * sent is acknowledged and the file of a last chunk is stored (ids
 * from 100 on).  The commands are taken, so this goes together with
 * `take` (the helpers' finishUploads reads `chat.sent` by index and
 * does not).
 *
 * @returns {Promise<Map<string, object>>} The Files stored, by name.
 */
async function finish(chat) {
  const files = new Map();
  for (;;) {
    await flush();
    const commands = take(chat);
    if (!commands.length) return files;
    for (const cmd of commands) {
      assert.strictEqual(cmd.type, 'userChatUpload');
      ack(chat, cmd);
      if (cmd.last) files.set(cmd.name, store(chat, cmd, chat.nextFile++));
    }
  }
}

// ---- Showing ---------------------------------------------------------

async function testPictureKeepsItsShapeAndLoadsWhenItComesOnScreen() {
  const page = makePage();
  const picture = bytesOf(10);
  const chat = chatWith(page, [
    stored(9, 'cat.png', 'image/png', {size: 2048, meta: {w: 640, h: 480}}),
    stored(10, 'dog.gif', 'image/gif'),
  ]);
  const box = card(chat, 9).querySelector('.uc-image');
  // The room of the picture is free in its shape before it is here,
  // and the stylesheet knows the width it is never wider than.
  assert.strictEqual(card(chat, 9).className, 'uc-file uc-file-image');
  assert.strictEqual(box.tagName, 'BUTTON');
  assert.ok(box.classList.contains('uc-sized'));
  assert.strictEqual(
    box.style.getPropertyValue('--uc-ratio'),
    String(640 / 480),
  );
  assert.strictEqual(box.style.getPropertyValue('--uc-w'), '640px');
  assert.strictEqual(box.title, 'cat.png');
  assert.strictEqual(box.getAttribute('aria-label'), 'Image cat.png');
  assert.strictEqual(box.querySelector('img'), null);
  // A picture whose size the sender did not name has no shape to keep.
  const unsized = card(chat, 10).querySelector('.uc-image');
  assert.ok(!unsized.classList.contains('uc-sized'));
  assert.strictEqual(unsized.style.getPropertyValue('--uc-ratio'), '');
  assert.strictEqual(unsized.style.getPropertyValue('--uc-w'), '');

  // The view watches its pictures from 300px below the screen on, and
  // fetches nothing before one comes that near.
  const observer = page.observers[0];
  assert.strictEqual(page.observers.length, 1);
  assert.deepStrictEqual(plain(observer.options), {rootMargin: '300px'});
  assert.deepStrictEqual([...observer.observed], [box, unsized]);
  see(page, box, false);
  assert.deepStrictEqual(take(chat), []);
  assert.ok(observer.observed.has(box));

  see(page, box);
  assert.deepStrictEqual(take(chat), [download(9)]);
  assert.deepStrictEqual([...observer.observed], [unsized]);
  assert.ok(box.classList.contains('uc-loading'));
  assert.strictEqual(box.getAttribute('aria-busy'), 'true');

  await serveFile(chat, 9, picture);
  const img = box.querySelector('img');
  assert.strictEqual(box.children.length, 1);
  assert.strictEqual(img.alt, 'cat.png');
  assert.ok(!box.classList.contains('uc-loading'));
  assert.strictEqual(box.hasAttribute('aria-busy'), false);
  assert.deepStrictEqual(await blobAt(page, img.src), {
    type: 'image/png',
    bytes: picture,
  });
  assert.strictEqual(unsized.querySelector('img'), null);
  assert.deepStrictEqual(take(chat), []);
}

async function testPictureLoadsAtOnceWhereNothingTellsWhatIsOnScreen() {
  // A browser without IntersectionObserver.
  const page = makePage({observer: false});
  const chat = openChat(page, {
    messages: [message(1, {files: [stored(9, 'cat.png', 'image/png')]})],
  });
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatOpen', peer: PEER},
    download(9),
    {type: 'userChatRead', conversation: CONVERSATION, message: 1},
  ]);
  const box = card(chat, 9).querySelector('.uc-image');
  assert.ok(box.classList.contains('uc-loading'));
  await serveFile(chat, 9, 'png');
  const url = box.querySelector('img').src;
  assert.strictEqual(page.urls.get(url).type, 'image/png');
  // Closing the tab lets the picture go there too.
  chat.view.dispose();
  assert.deepStrictEqual(page.revoked, [url]);
}

async function testPressedPictureOpensInFull() {
  const page = makePage();
  const saves = watchSaves(page);
  const chat = chatWith(page, [stored(9, 'cat.png', 'image/png')]);
  const box = card(chat, 9).querySelector('.uc-image');
  see(page, box);
  await serveFile(chat, 9, 'png');
  take(chat);
  const url = box.querySelector('img').src;

  box.focus();
  press(page, box);
  const back = lightbox(chat);
  const dialog = back.querySelector('[role="dialog"]');
  assert.strictEqual(dialog.getAttribute('aria-modal'), 'true');
  assert.strictEqual(dialog.getAttribute('aria-label'), 'cat.png');
  assert.strictEqual(
    dialog.querySelector('.uc-file-name').textContent,
    'cat.png',
  );
  const full = dialog.querySelector('img.uc-lightbox-image');
  assert.strictEqual(full.alt, 'cat.png');
  assert.strictEqual(full.src, url);
  const close = button(dialog, 'popupClose');
  assert.strictEqual(close.getAttribute('aria-label'), 'Close');
  assert.strictEqual(page.doc.activeElement, close);
  // The bytes were here: nothing is fetched, no second URL is made.
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(page.urls.size, 1);

  // Its download button saves the picture, and the picture stays open.
  const save = button(dialog, 'popupSave');
  assert.strictEqual(save.getAttribute('aria-label'), 'Download cat.png');
  save.focus();
  press(page, save);
  assert.deepStrictEqual(saves, [
    {name: 'cat.png', url, inPage: true, hidden: true},
  ]);
  assert.strictEqual(lightbox(chat), back);
  assert.strictEqual(page.doc.activeElement, save);

  // Escape closes it, and so do the close button and a press beside
  // the picture; each time the focus is back on the picture pressed.
  const escape = key(page, save, 'Escape');
  assert.strictEqual(escape.defaultPrevented, true);
  assert.strictEqual(lightbox(chat), null);
  assert.strictEqual(page.doc.activeElement, box);

  press(page, box);
  press(page, button(lightbox(chat), 'popupClose'));
  assert.strictEqual(lightbox(chat), null);
  assert.strictEqual(page.doc.activeElement, box);

  press(page, box);
  chat.main.input.focus();
  press(page, lightbox(chat));
  assert.strictEqual(lightbox(chat), null);
  assert.strictEqual(page.doc.activeElement, box);
  assert.strictEqual(page.urls.size, 1);
}

async function testPicturePressedWhileItLoadsOpensOnceItIsHere() {
  const page = makePage();
  const chat = chatWith(page, [stored(9, 'cat.png', 'image/png')]);
  const box = card(chat, 9).querySelector('.uc-image');
  // It came on screen and was pressed before its bytes came: the box
  // waits for them twice, to show the picture and to open it in full.
  see(page, box);
  press(page, box);
  assert.deepStrictEqual(take(chat), [download(9)]);
  assert.strictEqual(lightbox(chat), null);

  await serveFile(chat, 9, 'png');
  const img = box.querySelector('img');
  assert.strictEqual(box.querySelectorAll('img').length, 1);
  assert.strictEqual(lightbox(chat).querySelector('img').src, img.src);
  assert.strictEqual(page.urls.size, 1);
  assert.ok(!box.classList.contains('uc-loading'));
}

async function testPictureOfAMessageDeletedWhileItLoadsDoesNotOpen() {
  const page = makePage();
  const chat = chatWith(page, [stored(9, 'cat.png', 'image/png')]);
  const box = card(chat, 9).querySelector('.uc-image');
  see(page, box);
  press(page, box);
  // The message is deleted before the bytes come: nothing is left to
  // open the picture from, so it does not come up over the list.
  chat.view.event(
    chatEvent('delete', message(1, {text: '', deleted: T0, files: null})),
  );
  await serveFile(chat, 9, 'png');
  assert.strictEqual(lightbox(chat), null);
  assert.strictEqual(chat.view.el.querySelector('.uc-backdrop'), null);
}

async function testFullPictureOfADeletedMessageGivesTheFocusToTheTextBox() {
  const page = makePage();
  const chat = chatWith(page, [stored(9, 'cat.png', 'image/png')]);
  const box = card(chat, 9).querySelector('.uc-image');
  see(page, box);
  await serveFile(chat, 9, 'png');
  press(page, box);
  // The message is deleted under the open picture: the box it was
  // opened from is gone when it closes.
  chat.view.event(
    chatEvent('delete', message(1, {text: '', deleted: T0, files: null})),
  );
  assert.strictEqual(card(chat, 9), null);
  press(page, button(lightbox(chat), 'popupClose'));
  assert.strictEqual(lightbox(chat), null);
  assert.strictEqual(page.doc.activeElement, chat.main.input);
}

async function testSoundAndFilmArePlayersLoadedAtTheFirstPress() {
  const players = [];
  const page = makePage({before: win => watchPlayers(win, players)});
  const chat = chatWith(page, [
    stored(5, 'song.mp3', 'audio/mpeg', {size: 2048, meta: {duration: 65}}),
    stored(6, 'film.mp4', 'video/mp4', {size: 3 * 1024 * 1024}),
  ]);
  const song = card(chat, 5);
  const film = card(chat, 6);
  const play = song.querySelector('.uc-player');
  assert.strictEqual(song.className, 'uc-file uc-file-audio');
  assert.strictEqual(play.tagName, 'BUTTON');
  assert.strictEqual(play.getAttribute('aria-label'), 'Play song.mp3');
  assert.strictEqual(
    play.querySelector('.uc-file-name').textContent,
    'song.mp3',
  );
  // The length the sender named, and the size.
  assert.strictEqual(
    play.querySelector('.uc-file-info').textContent,
    '1:05 · 2.0 KB',
  );
  assert.strictEqual(film.className, 'uc-file uc-file-video');
  assert.strictEqual(film.querySelector('.uc-file-info').textContent, '3.0 MB');
  // Nothing is fetched, or watched for, before a press.
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(page.observers[0].observed.size, 0);

  press(page, play);
  assert.deepStrictEqual(take(chat), [download(5)]);
  assert.ok(play.classList.contains('uc-loading'));
  assert.strictEqual(play.getAttribute('aria-busy'), 'true');
  assert.deepStrictEqual(players, []);
  await serveFile(chat, 5, 'mp3 bytes');
  // The player stands where the button was, before the download button.
  const audio = song.firstElementChild;
  assert.strictEqual(audio.tagName, 'AUDIO');
  assert.strictEqual(audio.className, 'uc-media');
  assert.strictEqual(song.querySelector('.uc-player'), null);
  assert.strictEqual(audio.nextElementSibling, button(song, 'save'));
  assert.strictEqual(audio.controls, true);
  assert.strictEqual(audio.autoplay, true);
  assert.strictEqual(audio.hasAttribute('playsinline'), true);
  assert.strictEqual(audio.getAttribute('aria-label'), 'song.mp3');
  assert.deepStrictEqual(await blobAt(page, audio.src), {
    type: 'audio/mpeg',
    bytes: Buffer.from('mp3 bytes'),
  });

  press(page, film.querySelector('.uc-player'));
  assert.deepStrictEqual(take(chat), [download(6)]);
  await serveFile(chat, 6, 'mp4 bytes');
  const video = film.firstElementChild;
  assert.strictEqual(video.tagName, 'VIDEO');
  assert.strictEqual(video.controls, true);
  assert.strictEqual(video.autoplay, true);
  assert.strictEqual(page.urls.get(video.src).type, 'video/mp4');
  assert.deepStrictEqual(players, [audio, video]);
}

async function testPlayerPressedTwiceWhileItLoadsPlaysOnce() {
  const players = [];
  const page = makePage({before: win => watchPlayers(win, players)});
  const chat = chatWith(page, [stored(5, 'song.mp3', 'audio/mpeg')]);
  const play = card(chat, 5).querySelector('.uc-player');
  press(page, play);
  press(page, play);
  assert.deepStrictEqual(take(chat), [download(5)]);
  await serveFile(chat, 5, 'mp3');
  // One player, the one in the page: a second one would play unseen.
  assert.deepStrictEqual(players, [card(chat, 5).querySelector('audio')]);
  assert.strictEqual(card(chat, 5).querySelectorAll('audio').length, 1);
}

async function testPlayerWhoseThreadWasClosedDoesNotPlay() {
  const players = [];
  const page = makePage({before: win => watchPlayers(win, players)});
  const chat = chatWith(page, [stored(5, 'song.mp3', 'audio/mpeg')]);
  press(page, button(rowOf(chat, 1), 'thread'));
  press(page, card(chat, 5, 'thread').querySelector('.uc-player'));
  // The thread is closed before the sound came: nothing plays there.
  press(page, button(chat.thread.el, 'threadClose'));
  take(chat);
  await serveFile(chat, 5, 'mp3');
  assert.deepStrictEqual(players, []);
  // Its bytes are here now: the player of the main list plays at once.
  press(page, card(chat, 5).querySelector('.uc-player'));
  assert.deepStrictEqual(players, [card(chat, 5).querySelector('audio')]);
  assert.deepStrictEqual(take(chat), []);
}

async function testTextFileShowsItsFirstLinesAndAllOfItOnDemand() {
  const page = makePage();
  const text = 'one\ntwo\nthree\nfour\n';
  const chat = chatWith(page, [
    stored(7, 'notes.txt', 'text/plain', {
      size: text.length,
      meta: {preview: 'one\ntwo'},
    }),
  ]);
  const file = card(chat, 7);
  const toggle = button(file, 'expand');
  const code = file.querySelector('pre.uc-snippet > code.hljs');
  assert.strictEqual(file.className, 'uc-file uc-file-text');
  assert.strictEqual(
    file.querySelector('.uc-file-name').textContent,
    'notes.txt',
  );
  assert.strictEqual(
    file.querySelector('.uc-file-info').textContent,
    'Text · 19 B',
  );
  assert.strictEqual(toggle.textContent, 'Show all');
  assert.strictEqual(toggle.getAttribute('aria-expanded'), 'false');
  assert.strictEqual(code.textContent, 'one\ntwo');
  assert.deepStrictEqual(take(chat), []);

  press(page, toggle);
  assert.deepStrictEqual(take(chat), [download(7)]);
  assert.ok(file.classList.contains('uc-loading'));
  assert.strictEqual(file.getAttribute('aria-busy'), 'true');
  await serveFile(chat, 7, text);
  assert.strictEqual(code.textContent, text);
  assert.strictEqual(code.children.length, 0);
  assert.ok(file.classList.contains('uc-expanded'));
  assert.ok(!file.classList.contains('uc-loading'));
  assert.strictEqual(file.hasAttribute('aria-busy'), false);
  assert.strictEqual(toggle.textContent, 'Show less');
  assert.strictEqual(toggle.getAttribute('aria-expanded'), 'true');
  // A text is shown as text of the page, never from an URL.
  assert.strictEqual(page.urls.size, 0);

  press(page, toggle);
  assert.strictEqual(code.textContent, 'one\ntwo');
  assert.ok(!file.classList.contains('uc-expanded'));
  assert.strictEqual(toggle.textContent, 'Show all');
  assert.strictEqual(toggle.getAttribute('aria-expanded'), 'false');

  // The text is here: it is shown again, and in the thread's card of
  // the same file, without another download.
  press(page, toggle);
  assert.strictEqual(code.textContent, text);
  assert.strictEqual(toggle.textContent, 'Show less');
  press(page, button(rowOf(chat, 1), 'thread'));
  const inThread = card(chat, 7, 'thread');
  assert.strictEqual(inThread.querySelector('code').textContent, 'one\ntwo');
  press(page, button(inThread, 'expand'));
  assert.strictEqual(inThread.querySelector('code').textContent, text);
  assert.deepStrictEqual(
    take(chat).filter(cmd => cmd.type === 'userChatDownload'),
    [],
  );
}

/**
 * Found in two real browsers: the card of a file of two lines offered
 * "Show all", which showed the same two lines.
 */
function testTextFileShownWholeOffersNothingMore() {
  const page = makePage();
  const eight = '1\n2\n3\n4\n5\n6\n7\n8';
  const text = (id, size, preview) =>
    stored(id, id + '.txt', 'text/plain', {size, meta: {preview}});
  const chat = chatWith(page, [
    // The first lines are all of the file, counted in bytes.
    text(1, 10, 'Milk\nEggs\n'),
    text(2, 12, 'café déjà'),
    // All but the end of its last line, which the first lines leave out.
    text(3, 16, eight),
    // A file that goes on, and first lines that say more than the
    // file holds.
    text(4, 18, eight),
    text(5, 3, 'four'),
    // No first lines: the file was not read, or says so itself.
    stored(6, '6.txt', 'text/plain', {size: 1}),
    stored(7, '7.txt', 'text/plain', {size: 2, meta: {preview: 42}}),
  ]);
  for (const [id, shown] of [[1, 'Milk\nEggs\n'], [2, 'café déjà'], [3, eight]]) {
    assert.strictEqual(button(card(chat, id), 'expand'), null, 'file ' + id);
    assert.strictEqual(card(chat, id).querySelector('code').textContent, shown);
    assert.ok(button(card(chat, id), 'save'), 'file ' + id);
  }
  for (const id of [4, 5, 6, 7]) {
    const toggle = button(card(chat, id), 'expand');
    assert.strictEqual(toggle.textContent, 'Show all', 'file ' + id);
  }
  assert.deepStrictEqual(take(chat), []);
}

async function testSnippetShowsItsTitleAndLanguageAndIsColoured() {
  const page = makePage({hljs: true});
  const source = 'def f():\n    return 1\n\nprint(f())\n';
  const keywords = code =>
    Array.from(code.querySelectorAll('.hljs-keyword'), k => k.textContent);
  const chat = chatWith(page, [
    stored(7, 'parser.py', 'text/plain', {
      size: source.length,
      meta: {
        snippet: {title: 'The parser', language: 'python'},
        preview: 'def f():\n    return 1',
      },
    }),
    stored(8, 'snippet.txt', 'text/plain', {
      meta: {snippet: {title: '', language: 'plaintext'}, preview: 'def f():'},
    }),
    stored(11, 'odd.xyz', 'application/octet-stream', {
      meta: {snippet: {title: 'Odd', language: 'klingon'}, preview: 'def f():'},
    }),
    stored(12, 'tool.py', 'application/octet-stream', {
      meta: {preview: 'def f():\n    return 1'},
    }),
    stored(13, 'data', 'application/json', {meta: {preview: '{"a": null}'}}),
    stored(14, 'config.toml', '', {meta: {preview: 'a = true'}}),
  ]);
  const file = card(chat, 7);
  const code = file.querySelector('code');
  assert.strictEqual(
    file.querySelector('.uc-file-name').textContent,
    'The parser',
  );
  assert.strictEqual(
    file.querySelector('.uc-file-info').textContent,
    'Python · ' + source.length + ' B',
  );
  assert.strictEqual(code.textContent, 'def f():\n    return 1');
  assert.deepStrictEqual(keywords(code), ['def', 'return']);

  // Without a title it goes by its file's name; plain text, and a
  // language the page does not know, have no colours.
  const untitled = card(chat, 8);
  assert.strictEqual(
    untitled.querySelector('.uc-file-name').textContent,
    'snippet.txt',
  );
  assert.strictEqual(
    untitled.querySelector('.uc-file-info').textContent,
    'Plain text · 3 B',
  );
  assert.strictEqual(untitled.querySelector('code').children.length, 0);
  // A snippet is a text whatever the type of its file.
  const odd = card(chat, 11);
  assert.strictEqual(odd.className, 'uc-file uc-file-text');
  assert.strictEqual(odd.querySelector('.uc-file-name').textContent, 'Odd');
  assert.strictEqual(
    odd.querySelector('.uc-file-info').textContent,
    'Text · 3 B',
  );
  assert.strictEqual(odd.querySelector('code').textContent, 'def f():');
  assert.strictEqual(odd.querySelector('code').children.length, 0);
  // A code or data file is no snippet: it goes by its name, and is
  // coloured as the language that the end of its name or its type
  // stands for, when the page has colours for that.
  const infos = [12, 13, 14].map(id => [
    card(chat, id).querySelector('.uc-file-name').textContent,
    card(chat, id).querySelector('.uc-file-info').textContent,
    card(chat, id).querySelector('code').children.length > 0,
  ]);
  assert.deepStrictEqual(infos, [
    ['tool.py', 'Python · 3 B', true],
    ['data', 'JSON · 3 B', true],
    ['config.toml', 'Text · 3 B', false],
  ]);
  assert.deepStrictEqual(keywords(card(chat, 12)), ['def', 'return']);

  press(page, button(file, 'expand'));
  await serveFile(chat, 7, source);
  assert.strictEqual(code.textContent, source);
  assert.deepStrictEqual(keywords(code), ['def', 'return']);
  press(page, button(file, 'expand'));
  assert.strictEqual(code.textContent, 'def f():\n    return 1');
  assert.deepStrictEqual(keywords(code), ['def', 'return']);
}

async function testVeryLongTextIsCutWithANote() {
  const page = makePage();
  const most = 200000;
  const chat = chatWith(page, [
    stored(7, 'long.txt', 'text/plain', {size: most + 1}),
    stored(8, 'fits.txt', 'text/plain', {size: most}),
  ]);
  // A text whose sender named no first lines shows none.
  assert.strictEqual(card(chat, 7).querySelector('code').textContent, '');
  press(page, button(card(chat, 7), 'expand'));
  await serveFile(chat, 7, 'a'.repeat(most) + 'b');
  assert.strictEqual(
    card(chat, 7).querySelector('code').textContent,
    'a'.repeat(most) + '\n… download the file to see the rest',
  );
  press(page, button(card(chat, 8), 'expand'));
  await serveFile(chat, 8, 'a'.repeat(most));
  assert.strictEqual(
    card(chat, 8).querySelector('code').textContent,
    'a'.repeat(most),
  );
}

function testOtherFileIsACardWithNameKindAndSize() {
  const page = makePage();
  // The kind is what follows the last dot of the name, when something does.
  const kinds = [
    ['report.pdf', 'PDF'],
    ['archive.tar.gz', 'GZ'],
    ['backup.verylongextension', 'VERYLONG'],
    ['Makefile', 'File'],
    ['.bashrc', 'File'],
    ['notes.', 'File'],
  ];
  const chat = chatWith(
    page,
    kinds.map(([name], n) =>
      stored(20 + n, name, 'application/octet-stream', {size: 1234567}),
    ),
  );
  kinds.forEach(([name, kind], n) => {
    const file = card(chat, 20 + n);
    assert.strictEqual(file.className, 'uc-file uc-file-file', name);
    assert.strictEqual(file.querySelector('.uc-file-name').textContent, name);
    assert.strictEqual(
      file.querySelector('.uc-file-info').textContent,
      kind + ' · 1.2 MB',
      name,
    );
    // Its one control is the download button.
    assert.deepStrictEqual(
      Array.from(file.querySelectorAll('button')),
      [button(file, 'save')],
      name,
    );
  });
  assert.deepStrictEqual(take(chat), []);
}

async function testDownloadButtonSavesAFileUnderItsName() {
  const page = makePage();
  const saves = watchSaves(page);
  // [id, name, type, the type of the bytes behind the saved address]
  const files = [
    [9, 'cat.png', 'image/png', 'image/png'],
    [5, 'song.mp3', 'audio/mpeg', 'audio/mpeg'],
    [7, 'notes.txt', 'text/plain', 'application/octet-stream'],
    [3, 'report.pdf', 'application/pdf', 'application/octet-stream'],
  ];
  const chat = chatWith(
    page,
    files.map(([id, name, type]) => stored(id, name, type)),
  );
  for (const [id, name, , type] of files) {
    const save = button(card(chat, id), 'save');
    const bytes = Buffer.from('bytes of ' + name);
    assert.strictEqual(save.getAttribute('aria-label'), 'Download ' + name);
    assert.strictEqual(save.title, 'Download ' + name);
    press(page, save);
    assert.deepStrictEqual(take(chat), [download(id)], name);
    assert.ok(save.classList.contains('uc-loading'), name);
    assert.strictEqual(save.getAttribute('aria-busy'), 'true', name);
    assert.deepStrictEqual(saves, [], name);

    await serveFile(chat, id, bytes);
    assert.ok(!save.classList.contains('uc-loading'), name);
    const [saved] = saves.splice(0);
    assert.deepStrictEqual(
      saved,
      {name, url: saved.url, inPage: true, hidden: true},
      name,
    );
    assert.deepStrictEqual(await blobAt(page, saved.url), {type, bytes}, name);
    // The link was in the page for the press only.
    assert.strictEqual(page.doc.querySelector('a[download]'), null, name);

    // The bytes are here: the next press saves at once, from the same
    // address.
    press(page, save);
    assert.deepStrictEqual(saves.splice(0), [saved], name);
    assert.deepStrictEqual(take(chat), [], name);
  }
  assert.strictEqual(page.urls.size, files.length);
  // What was fetched for the save shows the picture when it comes on
  // screen: nothing is fetched twice.
  const box = card(chat, 9).querySelector('.uc-image');
  see(page, box);
  assert.strictEqual(page.urls.get(box.querySelector('img').src).size, 16);
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(page.urls.size, files.length);
}

// ---- Safety ----------------------------------------------------------

async function testOnlyTheListedTypesAreShownInThePage() {
  const page = makePage();
  const saves = watchSaves(page);
  // A listed type as it is, and as a sender may write it: [the type
  // of the file, what it is shown as, the type of the bytes shown].
  const shown = Object.entries(LISTED).map(([type, kind]) => [
    type,
    kind,
    type,
  ]);
  shown.push(
    ['IMAGE/PNG; charset=binary', 'image', 'image/png'],
    ['Audio/Mpeg', 'audio', 'audio/mpeg'],
    [' video/mp4 ;codecs="avc1.42E01E"', 'video', 'video/mp4'],
  );
  // Types that are not listed, whatever they start with or resemble:
  // [the type of the file, the card it gets].
  const saved = [
    ['image/svg+xml', 'file'],
    ['IMAGE/SVG+XML; charset=utf-8', 'file'],
    ['image/tiff', 'file'],
    ['image/x-icon', 'file'],
    ['image/pngx', 'file'],
    ['image/', 'file'],
    ['audio/midi', 'file'],
    ['video/x-flv', 'file'],
    ['application/pdf', 'file'],
    ['application/xhtml+xml', 'file'],
    ['multipart/x-mixed-replace', 'file'],
    ['', 'file'],
    ['text/html', 'text'],
    ['Text/HTML; charset=utf-8', 'text'],
    ['text/xml', 'text'],
    ['text/javascript', 'text'],
    // Code and data are text by their type or by the end of their
    // name (a browser calls a `.ts` file a film).  HTML and SVG are
    // neither, whatever they are called: [type, card, name].
    ['application/json', 'text'],
    ['application/xml', 'text'],
    ['video/mp2t', 'text', 'main.ts'],
    ['', 'text', 'Tool.PY'],
    ['video/mp2t', 'file'],
    ['', 'file', 'page.html'],
    ['', 'file', '.json'],
    ['image/svg+xml', 'file', 'art.svg'],
    ['application/xhtml+xml', 'file', 'page.xhtml'],
  ];
  const nameOf = n => saved[n][2] || 'saved' + n;
  const chat = chatWith(
    page,
    shown
      .map(([type], n) => stored(1 + n, 'shown' + n, type))
      .concat(saved.map(([type], n) => stored(100 + n, nameOf(n), type))),
  );

  for (const [n, [written, kind, type]] of shown.entries()) {
    const file = card(chat, 1 + n);
    assert.strictEqual(file.className, 'uc-file uc-file-' + kind, written);
    if (kind === 'image') see(page, file.querySelector('.uc-image'));
    else press(page, file.querySelector('.uc-player'));
    await serveFile(chat, 1 + n, 'bytes');
    const el = file.querySelector(kind === 'image' ? 'img' : kind);
    assert.ok(el, written);
    // The bytes shown have the listed type, not what the sender wrote.
    assert.strictEqual(page.urls.get(el.src).type, type, written);
  }

  const active = 'img, audio, video, iframe, object, embed, script, svg svg';
  const hostile = '<svg onload="alert(1)"><script>alert(2)</script></svg>';
  for (const [n, [written, kind]] of saved.entries()) {
    const file = card(chat, 100 + n);
    assert.strictEqual(file.className, 'uc-file uc-file-' + kind, written);
    assert.strictEqual(file.querySelector('.uc-image, .uc-player'), null);
    press(page, button(file, 'save'));
    await serveFile(chat, 100 + n, hostile);
    // Its bytes are saved as bytes of no type, which a browser never
    // renders, and nothing in the page shows them.
    const [save] = saves.splice(0);
    assert.strictEqual(save.name, nameOf(n), written);
    assert.deepStrictEqual(
      await blobAt(page, save.url),
      {type: 'application/octet-stream', bytes: Buffer.from(hostile)},
      written,
    );
    assert.strictEqual(file.querySelector(active), null, written);
    if (kind !== 'text') continue;
    // A text of any kind, HTML too, is shown as what it says.
    press(page, button(file, 'expand'));
    await flush();
    const code = file.querySelector('code');
    assert.strictEqual(code.textContent, hostile, written);
    assert.strictEqual(code.children.length, 0, written);
  }
  assert.deepStrictEqual(
    take(chat).filter(cmd => cmd.type !== 'userChatDownload'),
    [],
  );
}

async function testHostileNamesTitlesAndFirstLinesAreOnlyText() {
  const page = makePage({hljs: true});
  const chat = chatWith(page, [
    stored(1, EVIL + '.png', 'image/png'),
    stored(2, EVIL + '.mp3', 'audio/mpeg', {meta: {duration: 5}}),
    stored(3, EVIL + '.html', 'text/html', {meta: {preview: EVIL}}),
    stored(4, 's.txt', 'text/plain', {
      meta: {snippet: {title: EVIL, language: 'html'}, preview: EVIL},
    }),
    stored(5, EVIL + '.bin', 'application/octet-stream'),
  ]);
  const files = rowOf(chat, 1).querySelector('.uc-files');
  const made = 'img, script, iframe, object, embed, a, [onerror]';
  // Each name stands in its card as it was written, and none of them
  // made an element.
  assert.deepStrictEqual(
    Array.from(files.querySelectorAll('.uc-file-name'), n => n.textContent),
    [EVIL + '.mp3', EVIL + '.html', EVIL, EVIL + '.bin'],
  );
  assert.strictEqual(files.querySelector(made), null);
  const box = card(chat, 1).querySelector('.uc-image');
  assert.strictEqual(box.title, EVIL + '.png');
  assert.strictEqual(box.getAttribute('aria-label'), 'Image ' + EVIL + '.png');
  assert.strictEqual(
    card(chat, 2).querySelector('.uc-player').getAttribute('aria-label'),
    'Play ' + EVIL + '.mp3',
  );
  assert.strictEqual(
    button(card(chat, 5), 'save').getAttribute('aria-label'),
    'Download ' + EVIL + '.bin',
  );
  // The first lines are text, coloured or not: highlight.js's markup
  // of them becomes spans and nothing else.
  for (const id of [3, 4]) {
    const code = card(chat, id).querySelector('code');
    assert.strictEqual(code.textContent, EVIL);
    assert.strictEqual(code.querySelector(':not(span)'), null);
  }
  assert.ok(card(chat, 4).querySelector('code span'));

  // And so is all of the text.
  for (const id of [3, 4]) {
    press(page, button(card(chat, id), 'expand'));
    await serveFile(chat, id, EVIL + '\n' + EVIL);
    const code = card(chat, id).querySelector('code');
    assert.strictEqual(code.textContent, EVIL + '\n' + EVIL);
    assert.strictEqual(code.querySelector(':not(span)'), null);
  }

  // The picture, once here, is the one image of the row; in full its
  // name is text too.
  see(page, box);
  await serveFile(chat, 1, 'png');
  assert.strictEqual(files.querySelectorAll('img').length, 1);
  assert.strictEqual(box.querySelector('img').alt, EVIL + '.png');
  press(page, box);
  const full = lightbox(chat);
  assert.strictEqual(
    full.querySelector('.uc-file-name').textContent,
    EVIL + '.png',
  );
  assert.strictEqual(full.querySelectorAll('img').length, 1);
  assert.strictEqual(full.querySelector('script, [onerror]'), null);
  // The player is named, not made, by its file's name.
  press(page, card(chat, 2).querySelector('.uc-player'));
  await serveFile(chat, 2, 'mp3');
  assert.strictEqual(
    card(chat, 2).querySelector('audio').getAttribute('aria-label'),
    EVIL + '.mp3',
  );
  assert.strictEqual(files.querySelector('script, iframe, [onerror]'), null);
}

function testMetaOfTheWrongKindDoesNoHarm() {
  const page = makePage();
  const chat = chatWith(page, [
    stored(1, 'a.png', 'image/png', {meta: {w: 'wide', h: 300}}),
    stored(2, 'b.png', 'image/png', {meta: {w: -640, h: 480}}),
    stored(3, 'c.png', 'image/png', {meta: {w: 640, h: 0}}),
    stored(4, 'd.png', 'image/png', {meta: 'not an object'}),
    stored(5, 'e.mp3', 'audio/mpeg', {meta: {duration: -5}}),
    stored(6, 'f.mp3', 'audio/mpeg', {meta: {duration: 'long'}}),
    stored(7, 'g.txt', 'text/plain', {meta: {snippet: 'yes', preview: {a: 1}}}),
    stored(8, 'h.bin', 'application/octet-stream', {meta: {snippet: 7}}),
    stored(9, 'i.txt', 'text/plain', {
      meta: {snippet: {title: {x: 1}, language: {id: 'python'}}, preview: 42},
    }),
    stored(10, 'j.txt', 'text/plain', {meta: null}),
    stored(11, 'k.bin', '', {meta: []}),
  ]);
  const said = (id, part) => card(chat, id).querySelector(part).textContent;
  // A size that is no size keeps no room free.
  for (const id of [1, 2, 3, 4]) {
    const box = card(chat, id).querySelector('.uc-image');
    assert.ok(!box.classList.contains('uc-sized'), 'file ' + id);
    assert.strictEqual(box.style.getPropertyValue('--uc-ratio'), '');
  }
  // A length that is no length is not shown.
  assert.strictEqual(said(5, '.uc-file-info'), '3 B');
  assert.strictEqual(said(6, '.uc-file-info'), '3 B');
  // A snippet that is no object is a text by its file's name; first
  // lines that are no text are shown as the text they make.
  assert.strictEqual(said(7, '.uc-file-name'), 'g.txt');
  assert.strictEqual(said(7, '.uc-file-info'), 'Text · 3 B');
  assert.strictEqual(said(7, 'code'), '[object Object]');
  assert.strictEqual(card(chat, 8).className, 'uc-file uc-file-text');
  assert.strictEqual(said(8, '.uc-file-name'), 'h.bin');
  assert.strictEqual(said(8, 'code'), '');
  assert.strictEqual(said(9, '.uc-file-name'), '[object Object]');
  assert.strictEqual(said(9, '.uc-file-info'), 'Text · 3 B');
  assert.strictEqual(said(9, 'code'), '42');
  assert.strictEqual(said(10, 'code'), '');
  assert.strictEqual(card(chat, 11).className, 'uc-file uc-file-file');
  assert.strictEqual(said(11, '.uc-file-info'), 'BIN · 3 B');
  assert.strictEqual(rowOf(chat, 1).querySelectorAll('.uc-file').length, 11);
}

// ---- Downloading -----------------------------------------------------

async function testChunksArePutTogetherInOrder() {
  const page = makePage();
  const saves = watchSaves(page);
  const picture = bytesOf(10);
  const chat = chatWith(page, [
    stored(9, 'cat.png', 'image/png', {size: 10}),
    stored(3, 'data.bin', 'application/octet-stream', {size: 10}),
    stored(4, 'empty.bin', 'application/octet-stream', {size: 0}),
  ]);
  // Three chunks of 4, 4 and 2 bytes.
  const box = card(chat, 9).querySelector('.uc-image');
  see(page, box);
  await serveFile(chat, 9, picture, 4);
  assert.deepStrictEqual(await blobAt(page, box.querySelector('img').src), {
    type: 'image/png',
    bytes: picture,
  });

  // A chunk that comes again is left out.
  const save = button(card(chat, 3), 'save');
  press(page, save);
  chunk(chat, 3, 0, 'abc');
  chunk(chat, 3, 0, 'abc');
  chunk(chat, 3, 1, 'def');
  chunk(chat, 3, 0, 'abc');
  chunk(chat, 3, 1, 'def');
  assert.ok(save.classList.contains('uc-loading'));
  assert.deepStrictEqual(saves, []);
  chunk(chat, 3, 2, 'ghij', true);
  assert.strictEqual(saves.length, 1);
  assert.strictEqual(
    (await blobAt(page, saves[0].url)).bytes.toString(),
    'abcdefghij',
  );
  // So is one that comes after the last.
  chunk(chat, 3, 3, 'klm', true);
  press(page, save);
  assert.strictEqual(saves[1].url, saves[0].url);
  assert.strictEqual(page.urls.get(saves[1].url).size, 10);

  // An empty file is one empty chunk.
  press(page, button(card(chat, 4), 'save'));
  await serveFile(chat, 4, '');
  assert.strictEqual(saves[2].name, 'empty.bin');
  assert.strictEqual(page.urls.get(saves[2].url).size, 0);
  assert.deepStrictEqual(take(chat), [download(9), download(3), download(4)]);
}

async function testChunkThatSkipsAheadFailsTheDownload() {
  const page = makePage();
  const saves = watchSaves(page);
  const chat = chatWith(page, [stored(9, 'cat.png', 'image/png')]);
  const box = card(chat, 9).querySelector('.uc-image');
  const save = button(card(chat, 9), 'save');
  // Two elements wait for the one download.
  see(page, box);
  press(page, save);
  assert.deepStrictEqual(take(chat), [download(9)]);
  chunk(chat, 9, 0, 'ab');
  chunk(chat, 9, 2, 'ef', true);
  for (const node of [box, save]) {
    assert.ok(node.classList.contains('uc-load-failed'));
    assert.ok(!node.classList.contains('uc-loading'));
    assert.strictEqual(node.hasAttribute('aria-busy'), false);
  }
  // What the broken download still brings is not put together.
  chunk(chat, 9, 1, 'cd');
  chunk(chat, 9, 2, 'ef', true);
  await flush();
  assert.strictEqual(box.querySelector('img'), null);
  assert.strictEqual(page.urls.size, 0);
  assert.deepStrictEqual(saves, []);
  assert.deepStrictEqual(take(chat), []);

  // The next press asks again, from the first chunk, for the element
  // pressed: the picture is shown, and opened in full as a press does.
  press(page, box);
  assert.deepStrictEqual(take(chat), [download(9)]);
  assert.ok(!box.classList.contains('uc-load-failed'));
  assert.ok(box.classList.contains('uc-loading'));
  assert.ok(save.classList.contains('uc-load-failed'));
  await serveFile(chat, 9, 'abcdef', 2);
  const img = box.querySelector('img');
  assert.strictEqual((await blobAt(page, img.src)).bytes.toString(), 'abcdef');
  assert.strictEqual(lightbox(chat).querySelector('img').src, img.src);
  assert.deepStrictEqual(saves, []);
}

async function testChunkThatIsNotBase64FailsTheDownload() {
  const page = makePage();
  const saves = watchSaves(page);
  const chat = chatWith(page, [
    stored(3, 'data.bin', 'application/octet-stream'),
  ]);
  const save = button(card(chat, 3), 'save');
  press(page, save);
  take(chat);
  chunk(chat, 3, 0, 'abc');
  chat.view.event({
    type: 'userChatFile',
    file: 3,
    seq: 1,
    data: '*** not base64 ***',
    last: true,
  });
  await flush();
  assert.ok(save.classList.contains('uc-load-failed'));
  assert.ok(!save.classList.contains('uc-loading'));
  assert.deepStrictEqual(saves, []);
  assert.strictEqual(page.urls.size, 0);

  press(page, save);
  assert.deepStrictEqual(take(chat), [download(3)]);
  assert.ok(!save.classList.contains('uc-load-failed'));
  await serveFile(chat, 3, 'abcdef', 3);
  assert.strictEqual(
    (await blobAt(page, saves[0].url)).bytes.toString(),
    'abcdef',
  );
}

async function testFileThatGrowsOverTheLimitFailsTheDownload() {
  const page = makePage();
  const saves = watchSaves(page);
  const chat = chatWith(
    page,
    [
      stored(3, 'fits.bin', 'application/octet-stream'),
      stored(4, 'grows.bin', 'application/octet-stream'),
    ],
    {limits: {fileBytes: 8, textChars: 40000, filesPerMessage: 10}},
  );
  // As large as a file may be.
  press(page, button(card(chat, 3), 'save'));
  await serveFile(chat, 3, '12345678', 4);
  assert.strictEqual(page.urls.get(saves[0].url).size, 8);

  // One byte more, whatever the file's own size said: given up at the
  // chunk that brings it, though more would come.
  const save = button(card(chat, 4), 'save');
  press(page, save);
  chunk(chat, 4, 0, '1234');
  chunk(chat, 4, 1, '5678');
  assert.ok(save.classList.contains('uc-loading'));
  chunk(chat, 4, 2, '9');
  assert.ok(save.classList.contains('uc-load-failed'));
  assert.ok(!save.classList.contains('uc-loading'));
  chunk(chat, 4, 3, '0', true);
  await flush();
  assert.strictEqual(saves.length, 1);
}

async function testErrorOfTheDaemonFailsTheDownload() {
  const page = makePage();
  const saves = watchSaves(page);
  const chat = chatWith(page, [
    stored(3, 'gone.bin', 'application/octet-stream'),
    stored(4, 'here.bin', 'application/octet-stream'),
    stored(5, 'idle.bin', 'application/octet-stream'),
  ]);
  const failure = file => ({
    type: 'userChatError',
    text: 'The file is no longer there.',
    code: 'not_found',
    conversation: CONVERSATION,
    file,
  });
  const save = button(card(chat, 3), 'save');
  press(page, save);
  press(page, button(card(chat, 4), 'save'));
  await serveFile(chat, 4, 'here');
  take(chat);

  chat.view.event(failure(3));
  assert.ok(save.classList.contains('uc-load-failed'));
  assert.ok(!save.classList.contains('uc-loading'));
  assert.strictEqual(save.hasAttribute('aria-busy'), false);
  // An error about a file that is here, one nobody asked for and one
  // the view has never seen changes nothing.
  chat.view.event(failure(4));
  chat.view.event(failure(5));
  chat.view.event(failure(404));
  assert.deepStrictEqual(
    Array.from(chat.view.el.querySelectorAll('.uc-load-failed')),
    [save],
  );
  press(page, button(card(chat, 4), 'save'));
  assert.deepStrictEqual(
    saves.map(s => s.name),
    ['here.bin', 'here.bin'],
  );
  // The mark is on the file; nothing is said under the composer.
  assert.strictEqual(composer(chat).notice.hidden, true);
  assert.deepStrictEqual(take(chat), []);

  // The next press asks again.
  press(page, save);
  assert.deepStrictEqual(take(chat), [download(3)]);
  assert.ok(!save.classList.contains('uc-load-failed'));
  assert.ok(save.classList.contains('uc-loading'));
  await serveFile(chat, 3, 'back');
  assert.strictEqual(saves[2].name, 'gone.bin');
}

async function testSamePictureInBothPanesIsFetchedOnce() {
  const page = makePage();
  const chat = chatWith(page, [stored(9, 'cat.png', 'image/png')]);
  press(page, button(rowOf(chat, 1), 'thread'));
  take(chat);
  const inMain = card(chat, 9).querySelector('.uc-image');
  const inThread = card(chat, 9, 'thread').querySelector('.uc-image');
  assert.notStrictEqual(inMain, inThread);
  see(page, inMain);
  see(page, inThread);
  assert.deepStrictEqual(take(chat), [download(9)]);
  assert.ok(inMain.classList.contains('uc-loading'));
  assert.ok(inThread.classList.contains('uc-loading'));

  await serveFile(chat, 9, 'png');
  const url = inMain.querySelector('img').src;
  assert.strictEqual(inThread.querySelector('img').src, url);
  assert.ok(!inMain.classList.contains('uc-loading'));
  assert.ok(!inThread.classList.contains('uc-loading'));
  assert.strictEqual(page.urls.size, 1);

  // A card made when the bytes are here has its picture at once, and
  // is not watched for.
  press(page, button(chat.thread.el, 'threadClose'));
  press(page, button(rowOf(chat, 1), 'thread'));
  const again = card(chat, 9, 'thread').querySelector('.uc-image');
  assert.notStrictEqual(again, inThread);
  assert.strictEqual(again.querySelector('img').src, url);
  assert.ok(!page.observers[0].observed.has(again));
  assert.deepStrictEqual(
    take(chat).filter(cmd => cmd.type === 'userChatDownload'),
    [],
  );
}

async function testChunkOfAFileNobodyAskedForIsIgnored() {
  const page = makePage();
  const chat = chatWith(page, [stored(9, 'cat.png', 'image/png')]);
  const box = card(chat, 9).querySelector('.uc-image');
  // The picture is not on screen yet; file 404 is no file of the view.
  chunk(chat, 9, 0, 'early', true);
  chunk(chat, 404, 0, 'whose', true);
  await flush();
  assert.strictEqual(box.querySelector('img'), null);
  assert.strictEqual(page.urls.size, 0);
  assert.deepStrictEqual(take(chat), []);
  // Asked for later, it is fetched as a whole.
  see(page, box);
  assert.deepStrictEqual(take(chat), [download(9)]);
  await serveFile(chat, 9, 'png');
  assert.strictEqual(
    (await blobAt(page, box.querySelector('img').src)).bytes.toString(),
    'png',
  );
}

// ---- Attaching -------------------------------------------------------

function testAttachButtonOpensTheFilePickerOfItsPane() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)]});
  press(page, button(rowOf(chat, 1), 'thread'));
  const pickers = [];
  for (const pane of ['main', 'thread']) {
    const c = composer(chat, pane);
    assert.strictEqual(c.files.type, 'file');
    assert.strictEqual(c.files.multiple, true);
    assert.strictEqual(c.files.hidden, true);
    assert.strictEqual(c.attach.getAttribute('aria-label'), 'Attach files');
    // A press on the hidden input is what opens the browser's picker.
    c.files.addEventListener('click', () => pickers.push(pane));
  }
  press(page, composer(chat).attach);
  assert.deepStrictEqual(pickers, ['main']);
  press(page, composer(chat, 'thread').attach);
  assert.deepStrictEqual(pickers, ['main', 'thread']);

  // What is picked there is attached to that composer.
  const zip = fileOf(page, 'a.zip', 'application/zip', 'a');
  choose(page, composer(chat, 'thread').files, [zip]);
  assert.deepStrictEqual(names(chat, 'thread'), ['a.zip']);
  assert.deepStrictEqual(names(chat), []);
  choose(page, composer(chat).files, [zip, zip]);
  assert.deepStrictEqual(names(chat), ['a.zip', 'a.zip']);
  // A change of another control of the view is no pick.
  const change = new page.win.Event('change', {bubbles: true});
  dispatch(page, chat.main.input, change);
  assert.deepStrictEqual(names(chat), ['a.zip', 'a.zip']);
  assert.deepStrictEqual(names(chat, 'thread'), ['a.zip']);
}

async function testEachFileIsAChipThatShowsItsState() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const c = composer(chat);
  assert.strictEqual(c.chips.hidden, true);
  choose(page, c.files, [
    fileOf(page, EVIL + '.png', 'image/png', 'png'),
    fileOf(page, 'data.zip', 'application/zip', bytesOf(2 * CHUNK)),
  ]);
  assert.strictEqual(c.chips.hidden, false);
  const [picture, data] = c.chips.children;
  const bar = data.querySelector('progress');
  // A chip names its file, as text, and has a button to take it off.
  assert.strictEqual(
    picture.querySelector('.uc-chip-name').textContent,
    EVIL + '.png',
  );
  assert.strictEqual(picture.querySelector('img, script'), null);
  assert.strictEqual(
    button(picture, 'unattach').getAttribute('aria-label'),
    'Remove ' + EVIL + '.png',
  );
  // The picture is being measured; the other file is on its way.
  assert.deepStrictEqual(chips(chat), [
    [EVIL + '.png', 'Preparing…'],
    ['data.zip', '0%'],
  ]);
  assert.strictEqual(picture.querySelector('progress').hidden, true);
  assert.strictEqual(bar.hidden, false);
  assert.strictEqual(bar.max, 1);
  assert.strictEqual(bar.value, 0);

  await flush();
  const [first] = take(chat);
  ack(chat, first);
  assert.deepStrictEqual(chips(chat)[1], ['data.zip', '50%']);
  assert.strictEqual(bar.value, 0.5);
  await flush();
  const [second] = take(chat);
  ack(chat, second);
  assert.deepStrictEqual(chips(chat)[1], ['data.zip', '100%']);
  assert.strictEqual(bar.value, 1);
  assert.strictEqual(bar.hidden, false);
  // Stored: the chip says the size.
  store(chat, second, 100);
  assert.deepStrictEqual(chips(chat)[1], ['data.zip', '384 KB']);
  assert.strictEqual(bar.hidden, true);
  assert.ok(!data.classList.contains('uc-chip-failed'));

  // Failed: the chip says why.
  page.decodes[0].reject(new Error('not a picture'));
  await flush();
  const [pictureChunk] = take(chat);
  assert.deepStrictEqual(chips(chat)[0], [EVIL + '.png', '0%']);
  chat.view.event({
    type: 'userChatError',
    text: 'The chat is out of space.',
    code: 'quota',
    conversation: CONVERSATION,
    uploadId: pictureChunk.uploadId,
  });
  assert.deepStrictEqual(chips(chat)[0], [
    EVIL + '.png',
    'The chat is out of space.',
  ]);
  assert.ok(picture.classList.contains('uc-chip-failed'));
  assert.strictEqual(picture.querySelector('progress').hidden, true);
}

function testDroppedFilesGoToThePaneTheyFellOn() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)]});
  press(page, button(rowOf(chat, 1), 'thread'));
  take(chat);
  const root = chat.view.el;
  const zip = name => fileOf(page, name, 'application/zip', 'zip');
  assert.strictEqual(
    root.querySelector('.uc-drop').textContent,
    'Drop the files here to attach them',
  );

  // Something else than files is dragged over the view: not its concern.
  const text = drag(page, chat.main.list, 'dragover', [], ['text/plain']);
  assert.strictEqual(text.defaultPrevented, false);
  assert.ok(!root.classList.contains('uc-dropping'));

  // Files: the view says that they can be dropped, until they leave it.
  const over = drag(page, chat.main.list, 'dragover', [zip('a.zip')]);
  assert.strictEqual(over.defaultPrevented, true);
  assert.ok(root.classList.contains('uc-dropping'));
  drag(page, chat.main.list, 'dragleave', [], ['Files'], chat.thread.el);
  assert.ok(root.classList.contains('uc-dropping'));
  drag(page, chat.thread.el, 'dragleave', [], ['Files'], page.doc.body);
  assert.ok(!root.classList.contains('uc-dropping'));
  drag(page, chat.main.list, 'dragover', [zip('a.zip')]);
  drag(page, chat.main.list, 'dragleave');
  assert.ok(!root.classList.contains('uc-dropping'));

  // Dropped on the conversation: files of its next message.
  drag(page, chat.main.list, 'dragover', [zip('a.zip'), zip('b.zip')]);
  const drop = drag(page, chat.main.list, 'drop', [zip('a.zip'), zip('b.zip')]);
  assert.strictEqual(drop.defaultPrevented, true);
  assert.ok(!root.classList.contains('uc-dropping'));
  assert.deepStrictEqual(names(chat), ['a.zip', 'b.zip']);
  assert.deepStrictEqual(names(chat, 'thread'), []);
  assert.strictEqual(page.doc.activeElement, chat.main.input);

  // Dropped on the thread: files of the next reply.
  drag(page, chat.thread.list, 'dragover', [zip('c.zip')]);
  drag(page, chat.thread.list, 'drop', [zip('c.zip')]);
  assert.ok(!root.classList.contains('uc-dropping'));
  assert.deepStrictEqual(names(chat, 'thread'), ['c.zip']);
  assert.deepStrictEqual(names(chat), ['a.zip', 'b.zip']);
  assert.strictEqual(page.doc.activeElement, chat.thread.input);

  // A drop of something else is left to the browser.
  const other = drag(page, chat.main.input, 'drop', [], ['text/plain']);
  assert.strictEqual(other.defaultPrevented, false);
  assert.deepStrictEqual(names(chat), ['a.zip', 'b.zip']);
}

function testPastedFilesAreAttachedAndPastedTextIsTheTextBoxs() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)]});
  press(page, button(rowOf(chat, 1), 'thread'));
  const png = fileOf(page, 'image.png', 'image/png', 'png');
  const zip = fileOf(page, 'a.zip', 'application/zip', 'zip');

  const files = paste(page, chat.main.input, [png, zip]);
  assert.strictEqual(files.defaultPrevented, true);
  assert.deepStrictEqual(names(chat), ['image.png', 'a.zip']);
  // A paste of text is the text box's own.
  const text = paste(page, chat.main.input, []);
  assert.strictEqual(text.defaultPrevented, false);
  assert.deepStrictEqual(names(chat), ['image.png', 'a.zip']);

  const reply = paste(page, chat.thread.input, [zip]);
  assert.strictEqual(reply.defaultPrevented, true);
  assert.deepStrictEqual(names(chat, 'thread'), ['a.zip']);
  assert.deepStrictEqual(names(chat), ['image.png', 'a.zip']);

  // A paste anywhere else in the view attaches nothing.
  const stray = paste(page, rowOf(chat, 1), [png]);
  assert.strictEqual(stray.defaultPrevented, false);
  assert.deepStrictEqual(names(chat), ['image.png', 'a.zip']);
  assert.deepStrictEqual(names(chat, 'thread'), ['a.zip']);
}

// ---- Uploading -------------------------------------------------------

async function testUploadGoesOutInChunksEachAfterTheAckOfTheOneBefore() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const bytes = bytesOf(2 * CHUNK + CHUNK / 2);
  choose(page, composer(chat).files, [
    fileOf(page, 'data.zip', 'application/zip', bytes),
  ]);
  await flush();
  const [first, ...more] = take(chat);
  /** Chunk `seq` of the upload as DESIGN 4.4 writes it. */
  const expected = (seq, last) => ({
    type: 'userChatUpload',
    conversation: CONVERSATION,
    uploadId: first.uploadId,
    name: 'data.zip',
    mime: 'application/zip',
    size: bytes.length,
    meta: {},
    seq,
    data: bytes.subarray(seq * CHUNK, (seq + 1) * CHUNK).toString('base64'),
    last,
  });
  assert.match(first.uploadId, /^u-[0-9a-f]{16}$/);
  assert.deepStrictEqual(first, expected(0, false));
  assert.deepStrictEqual(more, []);

  // Without its acknowledgement nothing more goes out, however long
  // that takes, and whatever else is acknowledged: another upload's
  // chunk, a chunk that was not sent yet.
  advance(page, 60000);
  chat.view.event({
    type: 'userChatUploadAck',
    uploadId: 'u-0000000000000000',
    seq: 0,
  });
  chat.view.event({
    type: 'userChatUploadAck',
    uploadId: first.uploadId,
    seq: 1,
  });
  await flush();
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(chips(chat), [['data.zip', '0%']]);

  ack(chat, first);
  await flush();
  const [second, ...none] = take(chat);
  assert.deepStrictEqual(second, expected(1, false));
  assert.deepStrictEqual(none, []);
  assert.deepStrictEqual(chips(chat), [['data.zip', '40%']]);
  // The same acknowledgement again sends nothing twice.
  ack(chat, first);
  await flush();
  assert.deepStrictEqual(take(chat), []);

  // Nor does one that comes twice before the next chunk is read.
  ack(chat, second);
  ack(chat, second);
  await flush();
  const third = take(chat);
  assert.deepStrictEqual(third, [expected(2, true)]);
  assert.deepStrictEqual(chips(chat), [['data.zip', '80%']]);

  ack(chat, third[0]);
  await flush();
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(chips(chat), [['data.zip', '100%']]);
  store(chat, third[0], 100);
  assert.deepStrictEqual(chips(chat), [['data.zip', '480 KB']]);
  // An acknowledgement that comes after the file is stored is nothing.
  ack(chat, third[0]);
  await flush();
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(chips(chat), [['data.zip', '480 KB']]);
}

async function testFileOfOneChunkAnEmptyFileAndAFileOfNoType() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const exact = bytesOf(CHUNK);
  choose(page, composer(chat).files, [
    fileOf(page, 'exact.zip', 'application/zip', exact),
    fileOf(page, 'empty', '', ''),
    fileOf(page, 'clip.webm', 'audio/webm;codecs=opus', 'webm'),
  ]);
  await flush();
  const sent = take(chat);
  // A file of exactly one chunk is one chunk, the last.
  assert.strictEqual(sent[0].data, exact.toString('base64'));
  assert.deepStrictEqual(
    sent.map(cmd => [cmd.name, cmd.mime, cmd.size, cmd.seq, cmd.last]),
    [
      ['exact.zip', 'application/zip', CHUNK, 0, true],
      // A file without a type is bytes; an empty one is an empty chunk.
      ['empty', 'application/octet-stream', 0, 0, true],
      // The parameters of a type are not part of it.
      ['clip.webm', 'audio/webm', 4, 0, true],
    ],
  );
  assert.strictEqual(sent[1].data, '');
  assert.strictEqual(new Set(sent.map(cmd => cmd.uploadId)).size, 3);
  assert.deepStrictEqual(chips(chat), [
    ['exact.zip', '0%'],
    ['empty', '0%'],
    ['clip.webm', '0%'],
  ]);
  for (const cmd of sent) ack(chat, cmd);
  await flush();
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(chips(chat), [
    ['exact.zip', '100%'],
    ['empty', '0%'],
    ['clip.webm', '100%'],
  ]);
  sent.forEach((cmd, n) => store(chat, cmd, 100 + n));
  assert.deepStrictEqual(chips(chat), [
    ['exact.zip', '192 KB'],
    ['empty', '0 B'],
    ['clip.webm', '4 B'],
  ]);
}

async function testPictureIsMeasuredBeforeItsUpload() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const png = fileOf(page, 'pic.png', 'image/png', 'png bytes');
  const svg = fileOf(page, 'art.svg', 'image/svg+xml', '<svg/>');
  choose(page, composer(chat).files, [png, svg]);
  // Only a picture the page shows is measured.
  assert.strictEqual(page.decodes.length, 1);
  assert.strictEqual(page.decodes[0].blob, png);
  await flush();
  assert.deepStrictEqual(
    take(chat).map(cmd => [cmd.name, cmd.mime, cmd.meta]),
    [['art.svg', 'image/svg+xml', {}]],
  );
  assert.deepStrictEqual(chips(chat)[0], ['pic.png', 'Preparing…']);

  // Its size goes with it, and the measured bitmap is let go.
  let closed = 0;
  page.decodes[0].resolve({width: 640, height: 480, close: () => closed++});
  await flush();
  assert.deepStrictEqual(
    take(chat).map(cmd => [cmd.name, cmd.mime, cmd.meta, cmd.seq, cmd.last]),
    [['pic.png', 'image/png', {w: 640, h: 480}, 0, true]],
  );
  assert.strictEqual(closed, 1);
  assert.deepStrictEqual(chips(chat)[0], ['pic.png', '0%']);
  // The time it had for that has run out by now: nothing starts again.
  assert.strictEqual(page.timers.size, IDLE_TIMERS);
  advance(page, 10000);
  await flush();
  assert.deepStrictEqual(take(chat), []);
}

async function testMeasuringThatFailsOrNeverAnswersDoesNotHoldTheUploadUp() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  choose(page, composer(chat).files, [
    fileOf(page, 'broken.png', 'image/png', 'not a png'),
    fileOf(page, 'slow.gif', 'image/gif', bytesOf(CHUNK + 1)),
  ]);
  page.decodes[0].reject(new Error('not a picture'));
  await flush();
  assert.deepStrictEqual(
    take(chat).map(cmd => [cmd.name, cmd.meta, cmd.seq]),
    [['broken.png', {}, 0]],
  );

  // The second is given ten seconds.
  advance(page, 9999);
  await flush();
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(chips(chat)[1], ['slow.gif', 'Preparing…']);
  advance(page, 1);
  await flush();
  const [first] = take(chat);
  assert.deepStrictEqual(
    [first.name, first.meta, first.seq, first.last],
    ['slow.gif', {}, 0, false],
  );
  assert.deepStrictEqual(chips(chat)[1], ['slow.gif', '0%']);
  // The answer that comes after all starts nothing again; its bitmap
  // is let go, and the chunk that follows names the same meta as the
  // first did.
  let closed = 0;
  page.decodes[1].resolve({width: 1, height: 1, close: () => closed++});
  await flush();
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(closed, 1);
  ack(chat, first);
  await flush();
  assert.deepStrictEqual(
    take(chat).map(cmd => [cmd.name, cmd.meta, cmd.seq, cmd.last]),
    [['slow.gif', {}, 1, true]],
  );
}

async function testBrowserThatCannotMeasureUploadsAPictureAtOnce() {
  // A browser without createImageBitmap.
  const page = makePage({decoder: false});
  const chat = openChat(page);
  take(chat);
  choose(page, composer(chat).files, [
    fileOf(page, 'pic.png', 'image/png', 'png'),
  ]);
  assert.deepStrictEqual(chips(chat), [['pic.png', '0%']]);
  await flush();
  assert.deepStrictEqual(
    take(chat).map(cmd => [cmd.name, cmd.mime, cmd.meta, cmd.last]),
    [['pic.png', 'image/png', {}, true]],
  );
  assert.strictEqual(page.timers.size, IDLE_TIMERS);
}

async function testTextFileBringsItsFirstLines() {
  const page = makePage();
  // A message of this chat holds as many files as the list below.
  const chat = openChat(page, {
    limits: {fileBytes: 26214400, textChars: 40000, filesPerMessage: 12},
  });
  take(chat);
  const lines = Array.from({length: 10}, (_line, n) => 'line ' + (n + 1));
  // [name, type, the text, the first lines that go with it]
  const texts = [
    ['ten.txt', 'text/plain', lines.join('\n'), lines.slice(0, 8).join('\n')],
    ['two.md', 'text/markdown', 'one\ntwo', 'one\ntwo'],
    ['empty.txt', 'text/plain', '', ''],
    // Of a text without line ends the first 2048 bytes are read, and
    // halved until what goes with the file fits 2048 bytes as JSON:
    // `{"preview":"…"}` is 14 bytes more than its text.
    ['fits.csv', 'text/csv', 'y'.repeat(2034), 'y'.repeat(2034)],
    ['over.csv', 'text/csv', 'z'.repeat(2035), 'z'.repeat(1017)],
    ['long.txt', 'text/plain', 'x'.repeat(5000), 'x'.repeat(1024)],
    // A quote takes two bytes as JSON, an é two as UTF-8.
    ['quotes.txt', 'text/plain', '"'.repeat(5000), '"'.repeat(512)],
    ['wide.txt', 'text/plain', 'é'.repeat(5000), 'é'.repeat(512)],
    // Code and data are text whatever their type: by the type, or by
    // the end of the name (a browser calls a `.ts` file a film).
    ['data', 'application/json', '{"a": 1}', '{"a": 1}'],
    ['main.ts', 'video/mp2t', 'let x = 1;', 'let x = 1;'],
    ['Tool.PY', 'application/octet-stream', 'x = 1', 'x = 1'],
    // HTML is not: no line of it goes with the file.
    ['page.html', 'application/octet-stream', '<p>hi</p>', undefined],
  ];
  choose(
    page,
    composer(chat).files,
    texts.map(([name, type, text]) => fileOf(page, name, type, text)),
  );
  assert.deepStrictEqual(chips(chat)[0], ['ten.txt', 'Preparing…']);
  // Three of them go up at a time: the daemon is played to the last.
  await finishUploads(chat);
  const sent = new Map(take(chat).map(cmd => [cmd.name, cmd]));
  assert.strictEqual(sent.size, texts.length);
  for (const [name, type, text, preview] of texts) {
    const cmd = sent.get(name);
    assert.deepStrictEqual(cmd.meta, plain({preview}), name);
    assert.ok(Buffer.byteLength(JSON.stringify(cmd.meta)) <= 2048, name);
    assert.strictEqual(cmd.mime, type, name);
    assert.strictEqual(cmd.seq, 0, name);
    // The file itself goes whole.
    assert.strictEqual(Buffer.from(cmd.data, 'base64').toString(), text, name);
  }
}

async function testSnippetBringsItsTitleLanguageAndFirstLines() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const c = composer(chat);
  const lines = Array.from({length: 10}, (_line, n) => 'x = ' + n);
  press(page, button(c.el, 'snippet'));
  const dialog = chat.view.el.querySelector('.uc-dialog');
  const [title, language, text] = dialog.querySelectorAll('.uc-field-input');
  title.value = 'The parser';
  language.value = 'python';
  text.value = lines.join('\n');
  press(page, button(dialog, 'confirm'));
  assert.deepStrictEqual(chips(chat), [['The parser.py', 'Preparing…']]);
  await flush();
  const [upload] = take(chat);
  assert.deepStrictEqual(
    [upload.name, upload.mime, upload.size, upload.meta, upload.last],
    [
      'The parser.py',
      'text/plain',
      text.value.length,
      {
        snippet: {title: 'The parser', language: 'python'},
        preview: lines.slice(0, 8).join('\n'),
      },
      true,
    ],
  );

  // Sent, it is shown as the snippet it is.
  ack(chat, upload);
  const file = store(chat, upload, 100);
  press(page, c.send);
  const sent = card(chat, 100);
  assert.strictEqual(sent.className, 'uc-file uc-file-text');
  assert.strictEqual(
    sent.querySelector('.uc-file-name').textContent,
    'The parser',
  );
  assert.strictEqual(
    sent.querySelector('.uc-file-info').textContent,
    'Python · ' + file.size + ' B',
  );
  assert.strictEqual(
    sent.querySelector('code').textContent,
    lines.slice(0, 8).join('\n'),
  );
}

async function testRemovingAChipCancelsAnUnfinishedUpload() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const c = composer(chat);
  choose(page, c.files, [
    fileOf(page, 'done.zip', 'application/zip', 'a'),
    fileOf(page, 'going.zip', 'application/zip', bytesOf(CHUNK + 1)),
    fileOf(page, 'measured.png', 'image/png', 'png'),
    fileOf(page, 'read.zip', 'application/zip', 'b'),
  ]);
  // Taken off while its first chunk is read: cancelled, never sent.
  remove(chat, 'read.zip');
  assert.strictEqual(page.doc.activeElement, chat.main.input);
  await flush();
  const [unread, done, going, ...more] = take(chat);
  assert.strictEqual(unread.type, 'userChatUploadCancel');
  assert.match(unread.uploadId, /^u-[0-9a-f]{16}$/);
  assert.deepStrictEqual(
    [done, going].map(cmd => [cmd.type, cmd.name, cmd.seq]),
    [
      ['userChatUpload', 'done.zip', 0],
      ['userChatUpload', 'going.zip', 0],
    ],
  );
  assert.deepStrictEqual(more, []);
  assert.strictEqual(
    new Set([unread.uploadId, done.uploadId, going.uploadId]).size,
    3,
  );
  assert.deepStrictEqual(names(chat), [
    'done.zip',
    'going.zip',
    'measured.png',
  ]);
  ack(chat, done);
  store(chat, done, 100);

  // Taken off while it goes out: cancelled; what the daemon still
  // says of it is nothing.
  chat.main.input.blur();
  remove(chat, 'going.zip');
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatUploadCancel', uploadId: going.uploadId},
  ]);
  assert.strictEqual(page.doc.activeElement, chat.main.input);
  ack(chat, going);
  store(chat, going, 101);
  await flush();
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(names(chat), ['done.zip', 'measured.png']);

  // Taken off while it is measured: cancelled; the measure that comes
  // later, and the end of the time it had, start nothing.
  remove(chat, 'measured.png');
  const [unmeasured, ...rest] = take(chat);
  assert.strictEqual(unmeasured.type, 'userChatUploadCancel');
  assert.deepStrictEqual(rest, []);
  assert.strictEqual(page.timers.size, IDLE_TIMERS);
  page.decodes[0].resolve({width: 1, height: 1, close() {}});
  advance(page, 10000);
  await flush();
  assert.deepStrictEqual(take(chat), []);

  // A finished one has nothing to cancel.
  assert.strictEqual(c.chips.hidden, false);
  remove(chat, 'done.zip');
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(names(chat), []);
  assert.strictEqual(c.chips.hidden, true);
}

async function testErrorOfTheDaemonFailsAnUpload() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const c = composer(chat);
  const failure = (uploadId, text) => ({
    type: 'userChatError',
    text,
    code: 'quota',
    conversation: CONVERSATION,
    uploadId,
  });
  choose(page, c.files, [
    fileOf(page, 'big.zip', 'application/zip', bytesOf(CHUNK + 1)),
    fileOf(page, 'ok.zip', 'application/zip', 'a'),
  ]);
  await flush();
  const [big, ok] = take(chat);
  ack(chat, ok);
  store(chat, ok, 100);

  chat.view.event(failure(big.uploadId, 'The chat is out of space.'));
  assert.deepStrictEqual(chips(chat), [
    ['big.zip', 'The chat is out of space.'],
    ['ok.zip', '1 B'],
  ]);
  assert.ok(c.chips.children[0].classList.contains('uc-chip-failed'));
  assert.ok(!c.chips.children[1].classList.contains('uc-chip-failed'));
  // The message cannot go with a file that failed.
  assert.strictEqual(c.send.disabled, true);
  // What the daemon still acknowledges of it sends nothing more.
  ack(chat, big);
  await flush();
  assert.deepStrictEqual(take(chat), []);
  // An error about a stored file, and one about no upload of the
  // view, change nothing.
  chat.view.event(failure(ok.uploadId, 'Too late.'));
  chat.view.event(failure('u-0000000000000000', 'Whose?'));
  assert.deepStrictEqual(chips(chat), [
    ['big.zip', 'The chat is out of space.'],
    ['ok.zip', '1 B'],
  ]);

  // Taken off, there is nothing of it to cancel, and the rest can go.
  remove(chat, 'big.zip');
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(c.send.disabled, false);
}

async function testThreeFilesOfAPageGoUpAtOnceAndTheOthersWaitTheirTurn() {
  const page = makePage();
  const chat = openChat(page);
  // Another chat of the same page: the daemon counts the files of a
  // page, whichever of its chats they are attached in.
  const other = openChat(page, {peer: 'carol@example.com'});
  take(chat);
  take(other);
  const c = composer(chat);
  const zip = name => fileOf(page, name, 'application/zip', bytesOf(CHUNK + 1));
  const began = cmds => cmds.map(cmd => [cmd.name, cmd.seq]);
  choose(page, c.files, ['a.zip', 'b.zip', 'c.zip', 'd.zip', 'e.zip'].map(zip));
  choose(page, composer(other).files, [zip('f.zip')]);
  await flush();
  // Three go out.  The daemon hears nothing of the others, which wait.
  const [a, b, third, ...more] = take(chat);
  assert.deepStrictEqual(began([a, b, third]), [
    ['a.zip', 0],
    ['b.zip', 0],
    ['c.zip', 0],
  ]);
  assert.deepStrictEqual(more, []);
  assert.deepStrictEqual(take(other), []);
  assert.deepStrictEqual(chips(chat), [
    ['a.zip', '0%'],
    ['b.zip', '0%'],
    ['c.zip', '0%'],
    ['d.zip', 'Waiting…'],
    ['e.zip', 'Waiting…'],
  ]);
  assert.deepStrictEqual(chips(other), [['f.zip', 'Waiting…']]);
  const waiting = c.chips.children[3];
  assert.ok(waiting.classList.contains('uc-chip-waiting'));
  assert.strictEqual(waiting.querySelector('progress').hidden, true);
  // The message cannot go before its files.
  assert.strictEqual(c.send.disabled, true);

  // A chunk the daemon took makes room for nothing: its file is
  // still on its way.
  ack(chat, a);
  await flush();
  const [rest, ...none] = take(chat);
  assert.deepStrictEqual([rest.name, rest.seq, rest.last], ['a.zip', 1, true]);
  assert.deepStrictEqual(none, []);
  // The file stored does, for the one that has waited longest...
  ack(chat, rest);
  store(chat, rest, 100);
  await flush();
  assert.deepStrictEqual(began(take(chat)), [['d.zip', 0]]);
  assert.deepStrictEqual(chips(chat).slice(3), [
    ['d.zip', '0%'],
    ['e.zip', 'Waiting…'],
  ]);
  // ...and so does a file that failed...
  chat.view.event({
    type: 'userChatError',
    text: 'The chat is out of space.',
    code: 'quota',
    conversation: CONVERSATION,
    uploadId: b.uploadId,
  });
  await flush();
  assert.deepStrictEqual(began(take(chat)), [['e.zip', 0]]);
  // ...and one that is taken off, here for the file of the other chat.
  remove(chat, 'c.zip');
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatUploadCancel', uploadId: third.uploadId},
  ]);
  await flush();
  assert.deepStrictEqual(began(take(other)), [['f.zip', 0]]);
  assert.deepStrictEqual(chips(other), [['f.zip', '0%']]);

  // A file that waits is taken off without a word to the daemon,
  // which has nothing of it.
  choose(page, composer(other).files, [zip('g.zip'), zip('h.zip')]);
  await flush();
  assert.deepStrictEqual(chips(other).slice(1), [
    ['g.zip', 'Waiting…'],
    ['h.zip', 'Waiting…'],
  ]);
  remove(other, 'g.zip');
  await flush();
  assert.deepStrictEqual(take(other), []);
  // A chat that is closed gives its places up: its two files on
  // their way are cancelled, and the one that waits elsewhere begins.
  chat.view.dispose();
  assert.deepStrictEqual(
    take(chat).map(cmd => cmd.type),
    ['userChatUploadCancel', 'userChatUploadCancel'],
  );
  await flush();
  assert.deepStrictEqual(began(take(other)), [['h.zip', 0]]);
}

async function testFileTheDaemonHasNoRoomForYetBeginsAgain() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const c = composer(chat);
  // What the daemon says of a first chunk while it still holds three
  // files of the page: one that was taken off while the daemon sent
  // it on counts there until that has ended.
  const refusal = cmd => ({
    type: 'userChatError',
    text: 'Three files are being uploaded already; wait for one to finish.',
    code: 'rate',
    command: 'userChatUpload',
    conversation: CONVERSATION,
    uploadId: cmd.uploadId,
  });
  choose(page, c.files, [
    fileOf(page, 'late.zip', 'application/zip', bytesOf(CHUNK + 1)),
    fileOf(page, 'other.zip', 'application/zip', 'a'),
  ]);
  await flush();
  const [first, other] = take(chat);

  // The file did not fail: it waits...
  chat.view.event(refusal(first));
  assert.deepStrictEqual(chips(chat), [
    ['late.zip', 'Waiting…'],
    ['other.zip', '0%'],
  ]);
  assert.ok(!c.chips.children[0].classList.contains('uc-chip-failed'));
  // ...and begins again a second later, from its first chunk.
  advance(page, 999);
  await flush();
  assert.deepStrictEqual(take(chat), []);
  advance(page, 1);
  await flush();
  assert.deepStrictEqual(take(chat), [first]);
  assert.deepStrictEqual(chips(chat)[0], ['late.zip', '0%']);

  // Refused once more, it begins as soon as another file ends, and
  // the second it was to wait starts nothing again.
  chat.view.event(refusal(first));
  assert.strictEqual(page.timers.size, IDLE_TIMERS + 1);
  ack(chat, other);
  store(chat, other, 100);
  await flush();
  assert.deepStrictEqual(take(chat), [first]);
  assert.strictEqual(page.timers.size, IDLE_TIMERS);

  // Taken by the daemon, it goes on.  The tunnel server's refusal of
  // a file that was taken is a failure as any other.
  ack(chat, first);
  await flush();
  const [second] = take(chat);
  assert.deepStrictEqual([second.seq, second.last], [1, true]);
  chat.view.event(refusal(second));
  assert.deepStrictEqual(chips(chat)[0], [
    'late.zip',
    'Three files are being uploaded already; wait for one to finish.',
  ]);
  assert.ok(c.chips.children[0].classList.contains('uc-chip-failed'));
}

async function testFileThatCannotBeReadFailsItsUpload() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const c = composer(chat);
  choose(page, c.files, [
    goneFile(page, 'gone.zip', 'application/zip'),
    goneFile(page, 'gone.txt', 'text/plain'),
    goneFile(page, 'gone.png', 'image/png'),
  ]);
  page.decodes[0].reject(new Error('NotReadableError'));
  await flush();
  assert.deepStrictEqual(chips(chat), [
    ['gone.zip', 'The file could not be read.'],
    ['gone.txt', 'The file could not be read.'],
    ['gone.png', 'The file could not be read.'],
  ]);
  for (const chip of c.chips.children) {
    assert.ok(chip.classList.contains('uc-chip-failed'));
  }
  // Nothing of them went out, and nothing is to cancel.
  assert.deepStrictEqual(take(chat), []);
  remove(chat, 'gone.txt');
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(page.timers.size, IDLE_TIMERS);
}

async function testFileThatStopsBeingReadableIsDroppedByTheDaemon() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  choose(page, composer(chat).files, [
    fadingFile(page, 'big.zip', 'application/zip', bytesOf(CHUNK + 1), CHUNK),
  ]);
  await flush();
  const [first] = take(chat);
  assert.deepStrictEqual([first.seq, first.last], [0, false]);
  ack(chat, first);
  await flush();
  // The second chunk cannot be read: the daemon is told to drop the
  // first, which it holds for this upload.
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatUploadCancel', uploadId: first.uploadId},
  ]);
  assert.deepStrictEqual(chips(chat), [
    ['big.zip', 'The file could not be read.'],
  ]);

  // A file taken off before its read fails is cancelled once, by the
  // removal, and its failure shows nowhere.
  choose(page, composer(chat).files, [
    goneFile(page, 'gone.zip', 'application/zip'),
  ]);
  remove(chat, 'gone.zip');
  await flush();
  const cancels = take(chat);
  assert.deepStrictEqual(
    cancels.map(cmd => cmd.type),
    ['userChatUploadCancel'],
  );
  assert.notStrictEqual(cancels[0].uploadId, first.uploadId);
  assert.deepStrictEqual(names(chat), ['big.zip']);
  assert.strictEqual(composer(chat).notice.hidden, true);
}

async function testFilesOfASentMessageAreShownFromTheBytesThatAreHere() {
  const players = [];
  const page = makePage({before: win => watchPlayers(win, players)});
  const chat = openChat(page);
  take(chat);
  const c = composer(chat);
  const picture = bytesOf(1000);
  // More lines than a card shows at first.
  const notes = Array.from({length: 10}, (_, i) => 'line ' + i).join('\n');
  choose(page, c.files, [
    fileOf(page, 'pic.png', 'image/png', picture),
    fileOf(page, 'notes.txt', 'text/plain', notes),
    fileOf(page, 'song.mp3', 'audio/mpeg', 'mp3'),
  ]);
  page.decodes[0].resolve({width: 4, height: 2, close() {}});
  const files = await finish(chat);
  const ids = ['pic.png', 'notes.txt', 'song.mp3'].map(n => files.get(n).id);
  press(page, c.send);
  const [send] = take(chat);
  assert.deepStrictEqual(send.files, ids);

  // The picture is there at once, in its shape, from the bytes that
  // were uploaded.
  const row = rows(chat)[0];
  const box = row.querySelector('.uc-image');
  const img = box.querySelector('img');
  assert.ok(box.classList.contains('uc-sized'));
  assert.strictEqual(box.style.getPropertyValue('--uc-ratio'), '2');
  assert.deepStrictEqual(await blobAt(page, img.src), {
    type: 'image/png',
    bytes: picture,
  });
  assert.strictEqual(page.observers[0].observed.size, 0);
  // The text opens, and the sound plays, at the press.
  const text = row.querySelector('.uc-file-text');
  press(page, button(text, 'expand'));
  await flush();
  assert.ok(text.classList.contains('uc-expanded'));
  assert.strictEqual(text.querySelector('code').textContent, notes);
  press(page, row.querySelector('.uc-player'));
  assert.deepStrictEqual(players, [row.querySelector('audio')]);
  assert.deepStrictEqual(take(chat), []);

  // The message as the server has it keeps the files' elements: the
  // picture is not loaded again, the sound is not interrupted.
  const audio = row.querySelector('audio');
  chat.view.event(
    chatEvent(
      'message',
      message(1, {
        sender: ME,
        text: '',
        client_id: send.clientId,
        files: ids.map(id => Array.from(files.values()).find(f => f.id === id)),
      }),
    ),
  );
  assert.strictEqual(rowOf(chat, 1), row);
  assert.strictEqual(row.querySelector('.uc-image img'), img);
  assert.strictEqual(row.querySelector('audio'), audio);
  assert.deepStrictEqual(
    take(chat).filter(cmd => cmd.type === 'userChatDownload'),
    [],
  );
  assert.strictEqual(page.urls.size, 2);
}

// ---- Limits ----------------------------------------------------------

async function testLimitsRefuseAFileBeforeAnythingIsSent() {
  const page = makePage();
  const chat = openChat(page, {
    limits: {fileBytes: 1000, textChars: 40000, filesPerMessage: 3},
  });
  take(chat);
  const c = composer(chat);
  const zip = (name, size) =>
    fileOf(page, name, 'application/zip', bytesOf(size));
  assert.strictEqual(c.notice.getAttribute('role'), 'alert');
  assert.strictEqual(c.notice.hidden, true);

  // One byte too large: the composer says so, in text.
  choose(page, c.files, [zip('<b>big</b>.zip', 1001)]);
  assert.strictEqual(c.notice.hidden, false);
  assert.strictEqual(
    c.notice.textContent,
    '<b>big</b>.zip is 1001 B. The largest file a message can hold is 1000 B.',
  );
  assert.strictEqual(c.notice.children.length, 0);
  assert.deepStrictEqual(names(chat), []);
  assert.strictEqual(c.chips.hidden, true);
  await flush();
  assert.deepStrictEqual(take(chat), []);

  // As large as a file may be: attached, and the sentence goes.
  choose(page, c.files, [zip('fits.zip', 1000)]);
  assert.deepStrictEqual(names(chat), ['fits.zip']);
  assert.strictEqual(c.notice.hidden, true);
  assert.strictEqual(c.notice.textContent, '');

  // In one pick the file that is refused is named although the next
  // one is attached.
  choose(page, c.files, [zip('huge.zip', 2048), zip('small.zip', 1)]);
  assert.deepStrictEqual(names(chat), ['fits.zip', 'small.zip']);
  assert.strictEqual(c.notice.hidden, false);
  assert.strictEqual(
    c.notice.textContent,
    'huge.zip is 2.0 KB. The largest file a message can hold is 1000 B.',
  );

  // One file more than a message holds.
  choose(page, c.files, [zip('third.zip', 1), zip('fourth.zip', 1)]);
  assert.deepStrictEqual(names(chat), ['fits.zip', 'small.zip', 'third.zip']);
  assert.strictEqual(c.notice.hidden, false);
  assert.strictEqual(c.notice.textContent, 'A message holds at most 3 files.');
  // Nothing of a refused file was sent.
  await flush();
  assert.deepStrictEqual(
    take(chat).map(cmd => [cmd.type, cmd.name]),
    [
      ['userChatUpload', 'fits.zip'],
      ['userChatUpload', 'small.zip'],
      ['userChatUpload', 'third.zip'],
    ],
  );

  // With one taken off there is room for it.
  remove(chat, 'fits.zip');
  choose(page, c.files, [zip('fourth.zip', 1)]);
  assert.deepStrictEqual(names(chat), ['small.zip', 'third.zip', 'fourth.zip']);
  assert.strictEqual(c.notice.hidden, true);
}

async function testNothingCanBeAttachedBeforeTheChatIsOpen() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  take(chat);
  const c = composer(chat);
  const zip = fileOf(page, 'a.zip', 'application/zip', 'zip');
  let pickers = 0;
  c.files.addEventListener('click', () => pickers++);
  assert.strictEqual(c.attach.disabled, true);
  press(page, c.attach);
  assert.strictEqual(pickers, 0);

  // A drop and a paste need no button: they are refused in words.
  drag(page, chat.main.list, 'drop', [zip]);
  assert.strictEqual(c.notice.hidden, false);
  assert.strictEqual(c.notice.textContent, 'The chat is not open yet.');
  paste(page, chat.main.input, [zip]);
  assert.strictEqual(c.notice.textContent, 'The chat is not open yet.');
  assert.deepStrictEqual(names(chat), []);
  await flush();
  assert.deepStrictEqual(take(chat), []);

  // Once it is open the same drop is attached, and the sentence goes.
  chat.view.event(opened());
  assert.strictEqual(c.attach.disabled, false);
  drag(page, chat.main.list, 'drop', [zip]);
  assert.deepStrictEqual(names(chat), ['a.zip']);
  assert.strictEqual(c.notice.hidden, true);
  press(page, c.attach);
  assert.strictEqual(pickers, 1);
}

// ---- Sending ---------------------------------------------------------

async function testSendWaitsForEveryFileAndNamesThemInChipOrder() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const c = composer(chat);
  assert.strictEqual(c.send.disabled, true);
  choose(page, c.files, [
    fileOf(page, 'first.zip', 'application/zip', 'a'),
    fileOf(page, 'second.zip', 'application/zip', 'b'),
  ]);
  assert.strictEqual(c.send.disabled, true);
  await flush();
  const [first, second] = take(chat);
  // The second file is stored before the first.
  ack(chat, second);
  store(chat, second, 200);
  assert.strictEqual(c.send.disabled, true);
  // Acknowledged is not stored.
  ack(chat, first);
  assert.strictEqual(c.send.disabled, true);
  store(chat, first, 201);
  assert.strictEqual(c.send.disabled, false);
  // A file is stored once: what is said of it again changes nothing.
  store(chat, first, 999);

  press(page, c.send);
  const [send, ...more] = take(chat);
  assert.deepStrictEqual(send, {
    type: 'userChatSend',
    conversation: CONVERSATION,
    text: '',
    files: [201, 200],
    thread: 0,
    clientId: send.clientId,
  });
  assert.deepStrictEqual(more, []);
  // The chips are gone; the message shows its files in that order.
  assert.deepStrictEqual(names(chat), []);
  assert.strictEqual(c.chips.hidden, true);
  assert.strictEqual(c.send.disabled, true);
  assert.deepStrictEqual(
    Array.from(rows(chat)[0].querySelectorAll('.uc-file'), f => f.dataset.file),
    ['201', '200'],
  );
}

// ---- A reconnect -----------------------------------------------------

async function testReconnectStartsUnfinishedUploadsOver() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  const c = composer(chat);
  choose(page, c.files, [
    fileOf(page, 'done.zip', 'application/zip', 'a'),
    fileOf(page, 'going.zip', 'application/zip', bytesOf(2 * CHUNK)),
    fileOf(page, 'measured.png', 'image/png', 'png'),
  ]);
  await flush();
  const [done, going] = take(chat);
  ack(chat, done);
  store(chat, done, 100);
  ack(chat, going);
  await flush();
  const [second] = take(chat);
  assert.strictEqual(second.seq, 1);
  assert.deepStrictEqual(chips(chat), [
    ['done.zip', '1 B'],
    ['going.zip', '50%'],
    ['measured.png', 'Preparing…'],
  ]);

  // The connection is back: the upload that was going out is given up
  // under its id...
  chat.view.reconnect();
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatOpen', peer: PEER},
    {type: 'userChatUploadCancel', uploadId: going.uploadId},
  ]);
  assert.deepStrictEqual(chips(chat), [
    ['done.zip', '1 B'],
    ['going.zip', '0%'],
    ['measured.png', 'Preparing…'],
  ]);
  // ...and starts over, from its first chunk, under a new one.
  await flush();
  const [again, ...more] = take(chat);
  assert.match(again.uploadId, /^u-[0-9a-f]{16}$/);
  assert.notStrictEqual(again.uploadId, going.uploadId);
  assert.deepStrictEqual(
    again,
    Object.assign({}, going, {uploadId: again.uploadId}),
  );
  assert.deepStrictEqual(more, []);
  // What the daemon acknowledges of the old one is not for it.
  ack(chat, going);
  ack(chat, second);
  await flush();
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(chips(chat)[1], ['going.zip', '0%']);

  chat.view.event(opened());
  ack(chat, again);
  await flush();
  const [last] = take(chat);
  assert.deepStrictEqual(
    last,
    Object.assign({}, second, {uploadId: again.uploadId, last: true}),
  );
  ack(chat, last);
  store(chat, last, 101);
  // The one that was being measured goes on as it was.
  page.decodes[0].resolve({width: 2, height: 1, close() {}});
  await flush();
  const [png] = take(chat);
  assert.deepStrictEqual([png.name, png.meta], ['measured.png', {w: 2, h: 1}]);
  ack(chat, png);
  store(chat, png, 102);
  // The finished one stayed finished: all three go with the message.
  press(page, c.send);
  assert.deepStrictEqual(take(chat)[0].files, [100, 101, 102]);
}

async function testReconnectWhileAChunkIsReadSendsItOnceUnderTheNewId() {
  const page = makePage();
  const chat = openChat(page);
  take(chat);
  choose(page, composer(chat).files, [
    fileOf(page, 'going.zip', 'application/zip', 'zip'),
  ]);
  // Its first chunk is still being read when the connection is back.
  chat.view.reconnect();
  const [, cancel] = take(chat);
  assert.strictEqual(cancel.type, 'userChatUploadCancel');
  await flush();
  const sent = take(chat);
  assert.deepStrictEqual(
    sent.map(cmd => [cmd.type, cmd.name, cmd.seq, cmd.last]),
    [['userChatUpload', 'going.zip', 0, true]],
  );
  assert.notStrictEqual(sent[0].uploadId, cancel.uploadId);
  // Its chip takes the upload off under the id it has now.
  remove(chat, 'going.zip');
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatUploadCancel', uploadId: sent[0].uploadId},
  ]);
}

async function testReconnectAsksForUnfinishedDownloadsAgain() {
  const page = makePage();
  const saves = watchSaves(page);
  const chat = chatWith(page, [
    stored(3, 'going.bin', 'application/octet-stream'),
    stored(4, 'here.bin', 'application/octet-stream'),
    stored(5, 'failed.bin', 'application/octet-stream'),
    stored(6, 'idle.bin', 'application/octet-stream'),
  ]);
  const save = button(card(chat, 3), 'save');
  press(page, button(card(chat, 4), 'save'));
  await serveFile(chat, 4, 'here');
  press(page, button(card(chat, 5), 'save'));
  chunk(chat, 5, 1, 'skips ahead');
  press(page, save);
  chunk(chat, 3, 0, 'abc');
  take(chat);
  saves.splice(0);

  // Only the download that was under way is asked for again.
  chat.view.reconnect();
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatOpen', peer: PEER},
    download(3),
  ]);
  assert.ok(save.classList.contains('uc-loading'));
  // It comes from its first chunk: what came before does not count.
  await serveFile(chat, 3, 'abcdef', 3);
  assert.deepStrictEqual(
    saves.map(s => s.name),
    ['going.bin'],
  );
  assert.strictEqual(
    (await blobAt(page, saves[0].url)).bytes.toString(),
    'abcdef',
  );
  assert.ok(!save.classList.contains('uc-loading'));
}

// ---- The tab is closed -----------------------------------------------

async function testDisposeCancelsUploadsAndLetsTheFilesGo() {
  const page = makePage();
  const saves = watchSaves(page);
  const chat = chatWith(page, [
    stored(9, 'cat.png', 'image/png'),
    stored(5, 'song.mp3', 'audio/mpeg'),
    stored(3, 'data.bin', 'application/octet-stream'),
  ]);
  const c = composer(chat);
  const zip = fileOf(page, 'late.zip', 'application/zip', 'zip');
  // A picture and a sound are here, a download is under way...
  see(page, card(chat, 9).querySelector('.uc-image'));
  await serveFile(chat, 9, 'png');
  press(page, card(chat, 5).querySelector('.uc-player'));
  await serveFile(chat, 5, 'mp3');
  press(page, button(card(chat, 3), 'save'));
  chunk(chat, 3, 0, 'ab');
  take(chat);
  // ...and three uploads: stored, going out, being measured.
  choose(page, c.files, [
    fileOf(page, 'done.zip', 'application/zip', 'a'),
    fileOf(page, 'going.zip', 'application/zip', bytesOf(CHUNK + 1)),
    fileOf(page, 'measured.png', 'image/png', 'png'),
  ]);
  await flush();
  const [done, going] = take(chat);
  ack(chat, done);
  store(chat, done, 100);
  const urls = [...page.urls.keys()];
  assert.strictEqual(urls.length, 2);
  assert.deepStrictEqual(page.revoked, []);
  assert.strictEqual(page.observers[0].disconnected, false);
  assert.strictEqual(page.timers.size, IDLE_TIMERS + 1);

  chat.view.dispose();
  // The unfinished uploads are cancelled, the stored one is left.
  const [cancelled, unmeasured, ...more] = take(chat);
  assert.deepStrictEqual(cancelled, {
    type: 'userChatUploadCancel',
    uploadId: going.uploadId,
  });
  assert.strictEqual(unmeasured.type, 'userChatUploadCancel');
  assert.notStrictEqual(unmeasured.uploadId, done.uploadId);
  assert.notStrictEqual(unmeasured.uploadId, going.uploadId);
  assert.deepStrictEqual(more, []);
  // Every address the view made is given back, nothing is watched,
  // no timer is left.
  assert.deepStrictEqual(page.revoked, urls);
  assert.strictEqual(page.observers[0].disconnected, true);
  assert.strictEqual(page.observers[0].observed.size, 0);
  assert.strictEqual(page.timers.size, 0);

  // What comes about the files later does nothing.
  ack(chat, going);
  store(chat, going, 101);
  page.decodes[0].resolve({width: 1, height: 1, close() {}});
  chunk(chat, 3, 1, 'cd', true);
  chat.view.reconnect();
  await flush();
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(saves, []);
  assert.strictEqual(page.urls.size, 2);
  // And the view hears no press, drop, paste or pick any more.
  press(page, button(card(chat, 3), 'save'));
  press(page, button(c.chips.children[0], 'unattach'));
  drag(page, chat.main.list, 'drop', [zip]);
  paste(page, chat.main.input, [zip]);
  choose(page, c.files, [zip]);
  await flush();
  assert.deepStrictEqual(names(chat), [
    'done.zip',
    'going.zip',
    'measured.png',
  ]);
  assert.deepStrictEqual(take(chat), []);
  // Closing it twice gives nothing back twice.
  chat.view.dispose();
  assert.deepStrictEqual(page.revoked, urls);
  assert.deepStrictEqual(take(chat), []);
}

(async () => {
  await testPictureKeepsItsShapeAndLoadsWhenItComesOnScreen();
  await testPictureLoadsAtOnceWhereNothingTellsWhatIsOnScreen();
  await testPressedPictureOpensInFull();
  await testPicturePressedWhileItLoadsOpensOnceItIsHere();
  await testPictureOfAMessageDeletedWhileItLoadsDoesNotOpen();
  await testFullPictureOfADeletedMessageGivesTheFocusToTheTextBox();
  await testSoundAndFilmArePlayersLoadedAtTheFirstPress();
  await testPlayerPressedTwiceWhileItLoadsPlaysOnce();
  await testPlayerWhoseThreadWasClosedDoesNotPlay();
  await testTextFileShowsItsFirstLinesAndAllOfItOnDemand();
  testTextFileShownWholeOffersNothingMore();
  await testSnippetShowsItsTitleAndLanguageAndIsColoured();
  await testVeryLongTextIsCutWithANote();
  testOtherFileIsACardWithNameKindAndSize();
  await testDownloadButtonSavesAFileUnderItsName();
  await testOnlyTheListedTypesAreShownInThePage();
  await testHostileNamesTitlesAndFirstLinesAreOnlyText();
  testMetaOfTheWrongKindDoesNoHarm();
  await testChunksArePutTogetherInOrder();
  await testChunkThatSkipsAheadFailsTheDownload();
  await testChunkThatIsNotBase64FailsTheDownload();
  await testFileThatGrowsOverTheLimitFailsTheDownload();
  await testErrorOfTheDaemonFailsTheDownload();
  await testSamePictureInBothPanesIsFetchedOnce();
  await testChunkOfAFileNobodyAskedForIsIgnored();
  testAttachButtonOpensTheFilePickerOfItsPane();
  await testEachFileIsAChipThatShowsItsState();
  testDroppedFilesGoToThePaneTheyFellOn();
  testPastedFilesAreAttachedAndPastedTextIsTheTextBoxs();
  await testUploadGoesOutInChunksEachAfterTheAckOfTheOneBefore();
  await testFileOfOneChunkAnEmptyFileAndAFileOfNoType();
  await testPictureIsMeasuredBeforeItsUpload();
  await testMeasuringThatFailsOrNeverAnswersDoesNotHoldTheUploadUp();
  await testBrowserThatCannotMeasureUploadsAPictureAtOnce();
  await testTextFileBringsItsFirstLines();
  await testSnippetBringsItsTitleLanguageAndFirstLines();
  await testRemovingAChipCancelsAnUnfinishedUpload();
  await testErrorOfTheDaemonFailsAnUpload();
  await testThreeFilesOfAPageGoUpAtOnceAndTheOthersWaitTheirTurn();
  await testFileTheDaemonHasNoRoomForYetBeginsAgain();
  await testFileThatCannotBeReadFailsItsUpload();
  await testFileThatStopsBeingReadableIsDroppedByTheDaemon();
  await testFilesOfASentMessageAreShownFromTheBytesThatAreHere();
  await testLimitsRefuseAFileBeforeAnythingIsSent();
  await testNothingCanBeAttachedBeforeTheChatIsOpen();
  await testSendWaitsForEveryFileAndNamesThemInChipOrder();
  await testReconnectStartsUnfinishedUploadsOver();
  await testReconnectWhileAChunkIsReadSendsItOnceUnderTheNewId();
  await testReconnectAsksForUnfinishedDownloadsAgain();
  await testDisposeCancelsUploadsAndLetsTheFilesGo();
  console.log('userChatFiles.test.js passed');
})().catch(err => {
  console.error(err);
  process.exit(1);
});
