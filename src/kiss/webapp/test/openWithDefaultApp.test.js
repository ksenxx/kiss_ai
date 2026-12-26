// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (jsdom) tests for a clicked link to a file whose content
// no tab shows (media/main.js against the real chat.html).  The daemon
// answers the click's openFile with the file's error flagged
// `unsupported` (with its size, type and /file/ link), and the page
// opens a tab that says what the file is, with its actions:
//  1. on the daemon's own machine an "Open with Default App" button
//     has the daemon open the file (`openWithDefaultApp`), whose
//     error shows only when the daemon answers that nothing opened;
//     an answer no request waits for is ignored;
//  2. Download saves it from its /file/ link; for a file of a
//     registered machine (whose links the page cannot reach) it asks
//     for the file's bytes (`openFile` with `download`) and offers
//     them as a download link; the tab's reload asks the same way;
//     no Open button is offered off the daemon's machine, and no
//     Download for a file its link cannot answer whole;
//  3. a video or a sound file plays from its link, one of a registered
//     machine is described, and one the browser cannot play falls back
//     to the description; a player whose link died asks for the file
//     again and plays on where it was, once until a player plays, and
//     the tab says that it stopped when no reload of it brings the
//     file (its own request, or the reload clicked in its place);
//  4. a reply without a click's token is the error it says, and a
//     reload that finds the file turned binary describes it;
//  5. a download or a reload that fails says why while its tab is on
//     screen, and bytes that arrive late repaint their own tab.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  click,
  ofType,
  plain,
  stubMonaco,
  stubDesktop,
} = require('./simplify2_harness.js');
const {contentTabs} = require('./subagent_tab_helpers');

const WD = '/ws/proj';
// A picture no browser tab draws: described, never drawn as an <img>.
const FILE = WD + '/out/scan.tiff';
const ERROR = 'Cannot display binary file: out/scan.tiff';
const LOCAL = 'https://localhost:8787/';
const BYTES = 'iVBORw0KGgo=';
const LINK = '/file/tok/scan.tiff';
const NO_PREVIEW = 'There is no preview for this type of file.';
const NO_LINK = ' It is also too large to download here.';
const STOPPED = 'It stopped loading. Reload it to play it again.';

/**
 * A connected page at *url* whose daemon said whether it can start a
 * program, with a transcript link to out/scan.tiff (a file of the
 * registered *machine*, when one is named).  *split* makes it the
 * desktop remote page, whose content pane sits beside the chat.
 */
function page(url, opensBrowser, machine, split) {
  const made = makePage({
    url,
    bodyClass: split ? 'remote-chat' : '',
    beforeScripts: win => {
      stubMonaco(win);
      if (split) stubDesktop(win);
      win.URL.createObjectURL = () => 'blob:fake';
      win.URL.revokeObjectURL = () => {};
    },
  });
  send(made.win, {type: 'daemonStatus', connected: true});
  send(made.win, {
    type: 'configData',
    config: {work_dir: WD},
    apiKeys: {},
    opensBrowser,
  });
  const link = made.win.document.createElement('span');
  link.className = 'kiss-filelink';
  link.dataset.path = 'out/scan.tiff';
  if (machine) link.setAttribute('data-path-machine', machine);
  made.win.document.getElementById('output').appendChild(link);
  const tab = made.win._testApi.getActiveTabId();
  return Object.assign(made, {link, tab, stamp: machine ? {machine} : {}});
}

/**
 * Click the link and answer its openFile as the daemon does for a file
 * no tab can show, *fields* on top.  Returns the request, which must
 * be the one the click made (a link off screen makes none).
 */
function clickAndRefuse(ctx, fields) {
  const before = ofType(ctx.posted, 'openFile').length;
  click(ctx.win, ctx.link);
  const made = ofType(ctx.posted, 'openFile').slice(before);
  assert.strictEqual(made.length, 1, 'the click asks for the file once');
  const request = made[0];
  send(ctx.win, {
    type: 'fileContent',
    path: FILE,
    name: 'scan.tiff',
    tabId: request.tabId,
    token: request.token,
    error: ERROR,
    unsupported: true,
    size: 2048,
    mime: 'image/tiff',
    url: LINK,
    ...ctx.stamp,
    ...fields,
  });
  return request;
}

/** The daemon's answer to the openWithDefaultApp numbered *token*. */
function answer(ctx, opened, token) {
  send(ctx.win, {type: 'openWithDefaultAppResult', opened, path: FILE, token});
}

/** The message of the file-open-error toast ('' when none is up); closes it. */
function takeToast(win) {
  const toast = win.document.querySelector(
    '.kiss-notification[data-notification-id="file-open-error"]',
  );
  if (!toast) return '';
  click(win, toast.querySelector('.kiss-notification-close'));
  return toast.querySelector('.kiss-notification-message').textContent;
}

/**
 * The browser's report that the parts of *player* stopped coming
 * (MEDIA_ERR_NETWORK), which jsdom, playing nothing, never makes: a
 * link really lost is that of Chromium's player, in
 * tests/webapp/test_content_tab_file_links.py.
 */
function lose(ctx, player) {
  Object.defineProperty(player, 'error', {
    value: {code: 2},
    configurable: true,
  });
  player.dispatchEvent(new ctx.win.Event('error'));
}

/** The players in the shown view. */
function players(ctx) {
  return shownView(ctx).querySelectorAll('.content-media');
}

/** The link and the position of each player in the shown view. */
function playing(ctx) {
  return Array.from(players(ctx), p => [p.getAttribute('src'), p.currentTime]);
}

/**
 * The shown player loses its link *seconds* into the file; the
 * page's last request for a file afterwards.
 */
function loseAt(ctx, seconds) {
  players(ctx)[0].currentTime = seconds;
  lose(ctx, players(ctx)[0]);
  return ofType(ctx.posted, 'openFile').pop();
}

/**
 * Back in the chat, click the link again and answer its openFile with
 * *fields*: the file's tab is on screen then.  Returns the request's
 * token.
 */
function openAgain(ctx, fields) {
  ctx.win._testApi.switchToTab(ctx.tab);
  ctx.link = ctx.win.document.querySelector('#output .kiss-filelink');
  return clickAndRefuse(ctx, fields).token;
}

/** The daemon's answer *reply* to the reload *request*. */
function answerReload(ctx, request, reply) {
  send(ctx.win, {
    type: 'fileContent',
    tabId: request.tabId,
    token: request.token,
    ...ctx.stamp,
    ...reply,
  });
}

/** The page's requests for a file's bytes. */
function downloads(ctx) {
  return ofType(ctx.posted, 'openFile').filter(m => m.download);
}

/**
 * The daemon's answer to the download numbered *token*: scan.tiff's
 * bytes, *fields* on top.
 */
function sendBytes(ctx, token, fields) {
  send(ctx.win, {
    type: 'fileContent',
    path: FILE,
    name: 'scan.tiff',
    tabId: ctx.tab,
    token,
    binary: true,
    download: true,
    mime: 'image/tiff',
    size: 8,
    base64: BYTES,
    ...ctx.stamp,
    ...fields,
  });
}

/** The content view on screen (the one the content area shows). */
function shownView(ctx) {
  const views = ctx.win.document.querySelectorAll('.content-tab-view');
  return Array.from(views).find(view => view.style.display !== 'none');
}

/** The content view of the tab of the file at *path*, shown or not. */
function viewOf(ctx, path) {
  const tab = contentTabs(ctx.win).find(t => t.contentPath === path);
  return ctx.win.document.querySelector(
    '.content-tab-view[data-tab-id="' + tab.id + '"]',
  );
}

/** Bring the content tab of the file at *path* on screen. */
function showTab(ctx, path) {
  const tab = contentTabs(ctx.win).find(t => t.contentPath === path);
  ctx.win._testApi.switchToTab(tab.id);
}

/**
 * The texts of the file-info card of *view* (the shown one's by
 * default): name, meta, note, action labels.
 */
function cardTexts(ctx, view) {
  const info = (view || shownView(ctx)).querySelector('.content-file-info');
  return [
    info.querySelector('.content-file-info-name').textContent,
    info.querySelector('.content-file-info-meta').textContent,
    info.querySelector('.content-file-info-note').textContent,
    Array.from(info.querySelectorAll('.content-file-info-btn')).map(
      b => b.textContent,
    ),
  ];
}

/** The shown card's action labelled *label*. */
function action(ctx, label) {
  return Array.from(
    shownView(ctx).querySelectorAll('.content-file-info-btn'),
  ).find(b => b.textContent === label);
}

/** Click the reload button of the content view on screen; its request. */
function reload(ctx) {
  click(ctx.win, shownView(ctx).querySelector('.content-refresh-btn'));
  return ofType(ctx.posted, 'openFile').pop();
}

/**
 * Two reloads of the shown view that bring no file: one answered
 * with the error *reply*, one whose answer a dropped connection
 * swallows.  Returns the toast of the first.
 */
function failReloads(ctx, reply) {
  answerReload(ctx, reload(ctx), reply);
  const toast = takeToast(ctx.win);
  reload(ctx);
  send(ctx.win, {type: 'daemonStatus', connected: false});
  send(ctx.win, {type: 'daemonStatus', connected: true});
  return toast;
}

function testTheDaemonOpensTheFileOnItsOwnMachine() {
  const ctx = page(LOCAL, true);
  const request = clickAndRefuse(ctx);
  assert.deepStrictEqual(plain(request), {
    type: 'openFile',
    path: 'out/scan.tiff',
    workDir: WD,
    tabId: ctx.tab,
    token: 'open:1',
  });
  // The tab says what the file is; nothing is opened before the user asks.
  assert.strictEqual(contentTabs(ctx.win).length, 1);
  assert.deepStrictEqual(cardTexts(ctx), [
    'scan.tiff',
    '2.0 KB \u00b7 image/tiff',
    NO_PREVIEW,
    ['Download', 'Open with Default App'],
  ]);
  assert.strictEqual(shownView(ctx).querySelector('img'), null, 'not drawn');
  assert.strictEqual(ofType(ctx.posted, 'openWithDefaultApp').length, 0);
  assert.strictEqual(takeToast(ctx.win), '');
  click(ctx.win, action(ctx, 'Open with Default App'));
  assert.deepStrictEqual(plain(ofType(ctx.posted, 'openWithDefaultApp')), [
    {path: FILE, tabId: ctx.tab, token: 'app:1', type: 'openWithDefaultApp'},
  ]);
  answer(ctx, true, 'app:1');
  // Answers no request waits for: to one already answered, to a token
  // never issued, and without a token.
  answer(ctx, false, 'app:1');
  answer(ctx, false, 'app:9');
  answer(ctx, false, undefined);
  assert.strictEqual(takeToast(ctx.win), '', 'it opened: nothing to say');
  // The daemon opened nothing (a program, no application for the type).
  click(ctx.win, action(ctx, 'Open with Default App'));
  answer(ctx, false, 'app:2');
  assert.strictEqual(takeToast(ctx.win), ERROR);
  // An answer that was on its way when the connection dropped is lost
  // with it: the request is forgotten, a straggler says nothing.
  click(ctx.win, action(ctx, 'Open with Default App'));
  send(ctx.win, {type: 'daemonStatus', connected: false});
  send(ctx.win, {type: 'daemonStatus', connected: true});
  answer(ctx, false, 'app:3');
  assert.strictEqual(takeToast(ctx.win), '');
  // An answer that finds another chat on screen says nothing there:
  // the file was this chat's.
  click(ctx.win, action(ctx, 'Open with Default App'));
  ctx.win._testApi.createNewTab();
  answer(ctx, false, 'app:4');
  assert.strictEqual(takeToast(ctx.win), '');
  assert.strictEqual(ofType(ctx.posted, 'openWithDefaultApp').length, 4);
  assert.strictEqual(downloads(ctx).length, 0);
  ctx.win.close();
  console.log('  ok - on its own machine the daemon opens the file on request');
}

function testDownloadSavesTheFile() {
  const pages = [
    page('https://box.example/', true),
    page(LOCAL, false),
    page(LOCAL, true, 'gpu-box'),
  ];
  for (const ctx of pages) {
    const machine = ctx.stamp.machine || '';
    clickAndRefuse(ctx);
    const [tab] = contentTabs(ctx.win);
    assert.deepStrictEqual(
      [tab.contentPath, tab.ownerBrowseMachine],
      [FILE, machine],
    );
    assert.deepStrictEqual(cardTexts(ctx)[3], ['Download'], 'no Open here');
    const save = action(ctx, 'Download');
    if (!machine) {
      // This daemon's link downloads the file.
      assert.deepStrictEqual(
        [save.tagName, save.getAttribute('href'), save.download],
        ['A', LINK + '?download=1', 'scan.tiff'],
      );
    } else {
      // A registered machine's link is out of reach: its bytes are
      // asked for, and offered as a download link.
      assert.strictEqual(save.tagName, 'BUTTON');
      click(ctx.win, save);
      const asked = downloads(ctx);
      assert.deepStrictEqual(
        asked.map(m => [m.path, m.tabId, m.token, m.machine]),
        [[FILE, ctx.tab, 'reload:1', machine]],
      );
      sendBytes(ctx, 'reload:1');
      const link = action(ctx, 'Download');
      assert.deepStrictEqual(
        [link.tagName, link.getAttribute('href'), link.download],
        ['A', 'blob:fake', 'scan.tiff'],
      );
      assert.strictEqual(cardTexts(ctx)[2], 'Ready to save.');
      // The reload asks for the bytes again, and shows them the same way.
      const again = reload(ctx);
      assert.deepStrictEqual(
        [again.token, again.download, again.machine],
        ['reload:2', true, machine],
      );
      sendBytes(ctx, 'reload:2');
      assert.strictEqual(cardTexts(ctx)[2], 'Ready to save.');
      assert.strictEqual(shownView(ctx).querySelector('img'), null);
    }
    assert.strictEqual(contentTabs(ctx.win).length, 1);
    assert.strictEqual(ofType(ctx.posted, 'openWithDefaultApp').length, 0);
    assert.strictEqual(takeToast(ctx.win), '');
    ctx.win.close();
  }
  // A file past its cap says so, in a size people read.
  const ctx = page('https://box.example/', true);
  clickAndRefuse(ctx, {tooLarge: true, size: 5 * 1024 * 1024, mime: ''});
  assert.deepStrictEqual(cardTexts(ctx).slice(1, 3), [
    '5.0 MB \u00b7 unknown type',
    'Too large to show here.',
  ]);
  openAgain(ctx, {size: 1});
  assert.strictEqual(cardTexts(ctx)[1], '1 byte \u00b7 image/tiff');
  openAgain(ctx, {size: 300 * 1024 * 1024 * 1024});
  assert.strictEqual(cardTexts(ctx)[1], '300 GB \u00b7 image/tiff');
  // A file its link cannot answer whole has no download to offer.
  openAgain(ctx, {noDownload: true});
  assert.deepStrictEqual(cardTexts(ctx).slice(2), [
    NO_PREVIEW + NO_LINK,
    [],
  ]);
  openAgain(ctx, {noDownload: true, tooLarge: true});
  assert.strictEqual(cardTexts(ctx)[2], 'Too large to show here.' + NO_LINK);
  // Bytes that are here are saved all the same.
  sendBytes(ctx, '', {noDownload: true});
  assert.deepStrictEqual(cardTexts(ctx).slice(2), [
    'Ready to save.',
    ['Download'],
  ]);
  // A picture a tab shows comes without `download`, and is drawn.
  send(ctx.win, {
    type: 'fileContent',
    path: WD + '/dot.png',
    name: 'dot.png',
    tabId: ctx.tab,
    binary: true,
    mime: 'image/png',
    base64: BYTES,
  });
  assert.ok(ctx.win.document.querySelector('img.content-image'));
  ctx.win.close();
  console.log('  ok - Download saves the file, from its link or its bytes');
}

function testVideosAndSoundsPlayFromTheirLinks() {
  const ctx = page(LOCAL, true);
  // What the page leaves uncaught, whatever fails below: nothing.
  const uncaught = [];
  ctx.win.addEventListener('error', e => uncaught.push(e.message));
  const clip = {
    error: undefined,
    unsupported: undefined,
    binary: true,
    path: WD + '/clip.mp4',
    name: 'clip.mp4',
    mime: 'video/mp4',
    size: 4096,
    url: '/file/v/clip.mp4',
  };
  clickAndRefuse(ctx, clip);
  const video = shownView(ctx).querySelector('video.content-media');
  assert.deepStrictEqual(
    [video.getAttribute('src'), video.controls, video.preload],
    ['/file/v/clip.mp4', true, 'metadata'],
  );
  // A codec the browser lacks: the tab describes the file instead.
  video.dispatchEvent(new ctx.win.Event('error'));
  assert.strictEqual(shownView(ctx).querySelector('video'), null);
  assert.deepStrictEqual(cardTexts(ctx), [
    'clip.mp4',
    '4.0 KB \u00b7 video/mp4',
    'This browser cannot play it.',
    ['Download', 'Open with Default App'],
  ]);
  // A late error of a player already replaced changes nothing.
  video.dispatchEvent(new ctx.win.Event('error'));
  assert.strictEqual(
    shownView(ctx).querySelectorAll('.content-file-info').length,
    1,
  );
  const song = {
    ...clip,
    path: WD + '/song.mp3',
    name: 'song.mp3',
    mime: 'audio/mpeg',
    url: '/file/a/song.mp3',
  };
  assert.strictEqual(openAgain(ctx, song), 'open:2');
  const audio = shownView(ctx).querySelector('audio.content-media');
  assert.strictEqual(audio.getAttribute('src'), '/file/a/song.mp3');
  // Its parts stop coming (the daemon restarted: its links are gone).
  // The file is asked for again, and plays on where it was.
  audio.currentTime = 42;
  lose(ctx, audio);
  const again = ofType(ctx.posted, 'openFile').pop();
  assert.deepStrictEqual(
    [again.path, again.token, 'download' in again],
    [song.path, 'reload:1', false],
  );
  answerReload(ctx, again, {...song, url: '/file/b/song.mp3'});
  assert.deepStrictEqual(playing(ctx), [['/file/b/song.mp3', 42]]);
  // Lost again before it played: not asked for twice, the tab says so.
  lose(ctx, players(ctx)[0]);
  assert.strictEqual(ofType(ctx.posted, 'openFile').pop(), again);
  assert.deepStrictEqual([players(ctx).length, cardTexts(ctx)[2]], [0, STOPPED]);
  // The tab's reload starts it over; once it plays, a lost link is
  // asked for again.
  answerReload(ctx, reload(ctx), {...song, url: '/file/c/song.mp3'});
  assert.strictEqual(players(ctx)[0].currentTime, 0);
  players(ctx)[0].dispatchEvent(new ctx.win.Event('playing'));
  assert.strictEqual(loseAt(ctx, 7).token, 'reload:3');
  // The file is gone by then, and the user has brought the video's tab
  // forward.  The song's tab, behind it, says that it stopped (no
  // toast: it is not on screen), and its Download asks for the bytes
  // instead of following the dead link.
  const gone = {path: song.path, name: 'song.mp3', error: 'File not found'};
  showTab(ctx, clip.path);
  answerReload(ctx, ofType(ctx.posted, 'openFile').pop(), gone);
  assert.strictEqual(takeToast(ctx.win), '');
  const behind = viewOf(ctx, song.path);
  assert.notStrictEqual(behind, shownView(ctx), 'the song is behind');
  assert.deepStrictEqual(
    [behind.querySelectorAll('.content-media').length, cardTexts(ctx, behind).slice(2)],
    [0, [STOPPED, ['Download', 'Open with Default App']]],
  );
  const download = Array.from(
    behind.querySelectorAll('.content-file-info-btn'),
  ).find(b => b.textContent === 'Download');
  assert.strictEqual(download.tagName, 'BUTTON');
  // Opened again from the chat, the file starts at its beginning:
  // where the lost player was is for the answer to its own request.
  assert.strictEqual(openAgain(ctx, {...song, url: '/file/d/song.mp3'}), 'open:3');
  assert.deepStrictEqual(playing(ctx), [['/file/d/song.mp3', 0]]);
  // So it does when the open is answered before that request, whose
  // late answer then finds no taker.
  const late = loseAt(ctx, 9);
  assert.strictEqual(openAgain(ctx, {...song, url: '/file/e/song.mp3'}), 'open:4');
  answerReload(ctx, late, {...song, url: '/file/f/song.mp3'});
  assert.deepStrictEqual(playing(ctx), [['/file/e/song.mp3', 0]]);
  // A dropped connection swallows the answer: the tab says that it
  // stopped, and the reload of the next connection starts it over.
  loseAt(ctx, 11);
  send(ctx.win, {type: 'daemonStatus', connected: false});
  assert.deepStrictEqual([players(ctx).length, cardTexts(ctx)[2]], [0, STOPPED]);
  send(ctx.win, {type: 'daemonStatus', connected: true});
  answerReload(ctx, reload(ctx), {...song, url: '/file/g/song.mp3'});
  assert.deepStrictEqual(playing(ctx), [['/file/g/song.mp3', 0]]);
  // A link lost while the daemon is out of reach is not asked for.
  send(ctx.win, {type: 'daemonStatus', connected: false});
  const asked = ofType(ctx.posted, 'openFile').length;
  loseAt(ctx, 13);
  assert.deepStrictEqual(
    [ofType(ctx.posted, 'openFile').length, players(ctx).length, cardTexts(ctx)[2]],
    [asked, 0, STOPPED],
  );
  // A player that fails once more while its request is on its way
  // says that it stopped at once.  The answer, a file that is gone,
  // is the toast of the tab on screen, and so is that of its reload;
  // a reload whose answer the connection swallows says nothing: the
  // tab says that it stopped once.
  send(ctx.win, {type: 'daemonStatus', connected: true});
  answerReload(ctx, reload(ctx), {...song, url: '/file/h/song.mp3'});
  const last = loseAt(ctx, 15);
  lose(ctx, players(ctx)[0]);
  assert.deepStrictEqual([players(ctx).length, cardTexts(ctx)[2]], [0, STOPPED]);
  answerReload(ctx, last, gone);
  assert.strictEqual(takeToast(ctx.win), gone.error);
  assert.strictEqual(failReloads(ctx, gone), gone.error);
  assert.strictEqual(
    shownView(ctx).querySelectorAll('.content-file-info').length,
    1,
  );
  // The tab's reload, clicked while the lost player's request is on
  // its way, takes that request's place: its answer finds no taker.
  // A reload that brings no file leaves the sentence that the file
  // stopped loading; one that brings it starts the file over.
  answerReload(ctx, reload(ctx), {...song, url: '/file/i/song.mp3'});
  let lost = loseAt(ctx, 17);
  let manual = reload(ctx);
  answerReload(ctx, lost, gone);
  assert.strictEqual(takeToast(ctx.win), '');
  assert.deepStrictEqual(playing(ctx), [['/file/i/song.mp3', 17]]);
  answerReload(ctx, manual, gone);
  assert.strictEqual(takeToast(ctx.win), gone.error);
  assert.deepStrictEqual(playing(ctx), []);
  assert.deepStrictEqual(cardTexts(ctx).slice(2), [
    STOPPED,
    ['Download', 'Open with Default App'],
  ]);
  assert.strictEqual(action(ctx, 'Download').tagName, 'BUTTON');
  answerReload(ctx, reload(ctx), {...song, url: '/file/j/song.mp3'});
  lost = loseAt(ctx, 19);
  manual = reload(ctx);
  answerReload(ctx, lost, {...song, url: '/file/k/song.mp3'});
  assert.deepStrictEqual(playing(ctx), [['/file/j/song.mp3', 19]]);
  answerReload(ctx, manual, {...song, url: '/file/l/song.mp3'});
  assert.deepStrictEqual(playing(ctx), [['/file/l/song.mp3', 0]]);
  // A lost player that fails once more while that reload is on its
  // way says that it stopped at once; the reload still starts the
  // file over.
  loseAt(ctx, 20);
  manual = reload(ctx);
  lose(ctx, players(ctx)[0]);
  assert.deepStrictEqual([players(ctx).length, cardTexts(ctx)[2]], [0, STOPPED]);
  answerReload(ctx, manual, {...song, url: '/file/q/song.mp3'});
  assert.deepStrictEqual(playing(ctx), [['/file/q/song.mp3', 0]]);
  // A player that works is left alone by a reload that brings no
  // file, and its lost link is asked for again.  A dropped connection
  // then swallows the answer of the reload clicked in that request's
  // place: the sentence is left, in a tab the user is not looking at.
  assert.strictEqual(failReloads(ctx, gone), gone.error);
  loseAt(ctx, 21);
  assert.deepStrictEqual(playing(ctx), [['/file/q/song.mp3', 21]]);
  reload(ctx);
  ctx.win._testApi.switchToTab(ctx.tab);
  send(ctx.win, {type: 'daemonStatus', connected: false});
  assert.deepStrictEqual(playing(ctx), []);
  assert.strictEqual(cardTexts(ctx)[2], STOPPED);
  send(ctx.win, {type: 'daemonStatus', connected: true});
  // The player of a lost player's request has a link that works: it
  // is left alone as well.
  openAgain(ctx, {...song, url: '/file/m/song.mp3'});
  answerReload(ctx, loseAt(ctx, 23), {...song, url: '/file/n/song.mp3'});
  assert.strictEqual(failReloads(ctx, gone), gone.error);
  assert.deepStrictEqual(playing(ctx), [['/file/n/song.mp3', 23]]);
  assert.strictEqual(shownView(ctx).querySelector('.content-file-info'), null);
  // Once it plays, a lost link is asked for again.  A lost player
  // plays nothing, whatever it reports: when it fails once more the
  // tab says that it stopped, and the answer that brings the file
  // after all plays on where it was.
  players(ctx)[0].dispatchEvent(new ctx.win.Event('playing'));
  const kept = loseAt(ctx, 25);
  players(ctx)[0].dispatchEvent(new ctx.win.Event('playing'));
  lose(ctx, players(ctx)[0]);
  assert.deepStrictEqual(playing(ctx), []);
  assert.strictEqual(cardTexts(ctx)[2], STOPPED);
  answerReload(ctx, kept, {...song, url: '/file/o/song.mp3'});
  assert.deepStrictEqual(playing(ctx), [['/file/o/song.mp3', 25]]);
  // The reload of a player that has not played since starts the file
  // over like any other, and its lost link is asked for again.
  answerReload(ctx, reload(ctx), {...song, url: '/file/p/song.mp3'});
  assert.deepStrictEqual(playing(ctx), [['/file/p/song.mp3', 0]]);
  loseAt(ctx, 27);
  assert.deepStrictEqual(playing(ctx), [['/file/p/song.mp3', 27]]);
  assert.deepStrictEqual(uncaught, []);
  ctx.win.close();
  // A registered machine's video: its link is out of reach.
  const remote = page(LOCAL, true, 'gpu-box');
  clickAndRefuse(remote, clip);
  assert.strictEqual(shownView(remote).querySelector('video'), null);
  assert.deepStrictEqual(cardTexts(remote).slice(2), [
    'Files of another machine cannot be streamed; download it to play it.',
    ['Download'],
  ]);
  remote.win.close();
  console.log('  ok - videos and sounds play from their links');
}

function testRepliesWithoutAClickAndReloads() {
  const ctx = page(LOCAL, true);
  // A reply without a click's token (a path sent as a prompt) is the
  // error it was, and opens no tab.
  clickAndRefuse(ctx, {token: undefined});
  assert.strictEqual(takeToast(ctx.win), ERROR);
  assert.strictEqual(contentTabs(ctx.win).length, 0);
  // A file a tab shows reloads without asking for a download, and a
  // reload that finds the file turned binary describes it in its tab.
  const notes = {
    type: 'fileContent',
    path: WD + '/notes.txt',
    name: 'notes.txt',
  };
  send(ctx.win, {...notes, tabId: ctx.tab, content: 'notes\n'});
  const again = reload(ctx);
  assert.deepStrictEqual(
    [again.token, 'download' in again],
    ['reload:1', false],
  );
  send(ctx.win, {
    ...notes,
    tabId: again.tabId,
    token: 'reload:1',
    error: 'Cannot display binary file: notes.txt',
    unsupported: true,
    size: 3,
    mime: 'text/plain',
    url: '/file/n/notes.txt',
  });
  const kept = contentTabs(ctx.win);
  assert.strictEqual(kept.length, 1);
  assert.strictEqual(kept[0].contentPath, WD + '/notes.txt');
  assert.deepStrictEqual(cardTexts(ctx).slice(0, 2), [
    'notes.txt',
    '3 bytes \u00b7 text/plain',
  ]);
  assert.strictEqual(takeToast(ctx.win), '');
  assert.deepStrictEqual(
    [ofType(ctx.posted, 'openWithDefaultApp'), downloads(ctx)],
    [[], []],
  );
  ctx.win.close();
  console.log('  ok - replies without a click toast, reloads describe');
}

function testAFailedDownloadOrReloadSaysWhy() {
  // The file's tab is the tab on screen, and the daemon's reply names
  // the chat that owns it.  A registered machine's file keeps its
  // Download button whatever its size: its bytes come another way.
  const ctx = page(LOCAL, true, 'gpu-box');
  clickAndRefuse(ctx, {noDownload: true});
  assert.deepStrictEqual(cardTexts(ctx).slice(2), [NO_PREVIEW, ['Download']]);
  const failed = {
    type: 'fileContent',
    path: FILE,
    name: 'scan.tiff',
    tabId: ctx.tab,
    error: 'File too large to display: ' + FILE,
    ...ctx.stamp,
  };
  click(ctx.win, action(ctx, 'Download'));
  send(ctx.win, {...failed, token: downloads(ctx).pop().token});
  assert.strictEqual(takeToast(ctx.win), failed.error);
  // The card stays, and the reload after a failed download is a plain one.
  const again = reload(ctx);
  assert.strictEqual('download' in again, false);
  send(ctx.win, {...failed, token: again.token});
  assert.strictEqual(takeToast(ctx.win), failed.error);
  // Bytes that arrive after their tab closed reopen nothing.
  click(ctx.win, action(ctx, 'Download'));
  click(
    ctx.win,
    ctx.win.document.querySelector('.content-tab .chat-tab-close'),
  );
  sendBytes(ctx, downloads(ctx).pop().token);
  assert.strictEqual(contentTabs(ctx.win).length, 0);
  // A failure that finds another chat on screen says nothing there.
  clickAndRefuse(ctx);
  click(ctx.win, action(ctx, 'Download'));
  ctx.win._testApi.createNewTab();
  send(ctx.win, {...failed, token: downloads(ctx).pop().token});
  assert.strictEqual(takeToast(ctx.win), '');
  ctx.win.close();
  console.log('  ok - a failed download or reload says why in its tab');
}

function testALateDownloadRepaintsItsOwnTab() {
  // The split layout: the chat stays the active tab beside the pane.
  const ctx = page(LOCAL, true, 'gpu-box', true);
  clickAndRefuse(ctx);
  click(ctx.win, action(ctx, 'Download'));
  const asked = downloads(ctx).pop();
  // The user opens another file of the chat before the bytes arrive.
  clickAndRefuse(ctx, {path: WD + '/next.bin', name: 'next.bin'});
  sendBytes(ctx, asked.token);
  assert.strictEqual(cardTexts(ctx)[0], 'next.bin');
  // The bytes are in scan.tiff's tab, behind it.
  const [scan] = contentTabs(ctx.win);
  click(
    ctx.win,
    ctx.win.document.querySelector(
      '#content-tab-list .chat-tab[data-tab-id="' + scan.id + '"]',
    ),
  );
  assert.deepStrictEqual(cardTexts(ctx).slice(0, 3), [
    'scan.tiff',
    '8 bytes \u00b7 image/tiff',
    'Ready to save.',
  ]);
  ctx.win.close();
  console.log('  ok - a late download repaints its own tab, not the pane');
}

testTheDaemonOpensTheFileOnItsOwnMachine();
testDownloadSavesTheFile();
testVideosAndSoundsPlayFromTheirLinks();
testRepliesWithoutAClickAndReloads();
testAFailedDownloadOrReloadSaysWhy();
testALateDownloadRepaintsItsOwnTab();
console.log('openWithDefaultApp.test.js: all tests passed');
