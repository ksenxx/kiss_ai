// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Drag and drop in the chat page (media/dragDrop.js and the drag and
// drop code of media/main.js), as a person meets it:
//
// * what a mouse can drag: a row of the Explorer (the selected rows
//   with it), a file of Source Control, a file link of a transcript,
//   the tab of an open file, a picture of a transcript or of the
//   picture viewer;
// * what the composer says while something it takes is dragged;
// * what the chat does with a drop, on its transcript as much as on
//   its composer: a file becomes an attachment (one of the Explorer is
//   fetched from the daemon and keeps its path), a folder puts its
//   absolute path into the message at the caret, a picture or a link
//   of another page is attached or goes in as its address;
// * where else a drop lands: on a folder of the Explorer (its own
//   rows move, or are copied with Ctrl or Alt; files and folders of
//   the computer and pictures of the page are uploaded), on a
//   terminal (paths are typed into its shell), and nowhere else, so
//   that a file let go beside a drop zone never replaces the page;
//   a tab that is not on show opens under a drag that rests on it;
// * the "Add to Chat" item of the Explorer's menus, which does what
//   the drop does for whoever does not drag.
//
// jsdom has neither a DataTransfer nor a drag: the tests dispatch the
// events a browser dispatches, each carrying a plain object with the
// members of a DataTransfer the page uses.  The daemon is the test:
// it reads what the page posted and answers.

'use strict';

const assert = require('assert');
const http = require('http');
const harness = require('./simplify2_harness');
const ui = require('./ui_antipattern_harness');

const {send, click, byId, sleep, ofType, typeInto, waitFor, PNG_B64, plain} =
  harness;
const {WD, all, showApp, pinWorkspace, explorerRow, runMenuItem, toast} = ui;
const {question, questionButton, overwriteId} = ui;
const {answerListing} = require('./workdir_helpers');

const windows = [];
const {test, report} = ui.makeRunner({windows});

const TYPE = 'application/x-kiss-items';
const PNG_URL = 'data:image/png;base64,' + PNG_B64;

/**
 * A chat page with the Explorer's menus; `errors` collects what the
 * page throws in a listener (jsdom never rethrows it into the test).
 */
function makePage(before) {
  const errors = [];
  const {win, posted} = harness.makePage({
    bodyClass: 'remote-chat',
    extraScripts: [
      'marked.min.js',
      'contentContextMenu.js',
      'treeContextMenu.js',
      'terminalTab.js',
    ],
    sourceUrl: {
      'main.js': 'dragdrop-main.js',
      'dragDrop.js': 'dragdrop-module.js',
    },
    beforeScripts(w) {
      windows.push(w);
      harness.stubRaf(w);
      harness.fakeMatchMedia(w, true);
      ui.forbidNativeDialogs(w);
      w.addEventListener('error', e => errors.push(e.error || e.message));
      harness.stubMonaco(w);
      // What jsdom lacks of a browser: an address for the bytes a tab
      // shows, and `fetch` (Node's, its bytes as a Blob of the page).
      w.URL.createObjectURL = () => 'blob:shown';
      w.URL.revokeObjectURL = () => {};
      w.fetch = async url => {
        const response = await fetch(url);
        const bytes = await response.arrayBuffer();
        const type = response.headers.get('content-type') || '';
        return {ok: response.ok, blob: async () => new w.Blob([bytes], {type})};
      };
      if (before) before(w);
    },
  });
  return {
    win,
    posted,
    errors,
    box: byId(win, 'input-container'),
    inp: byId(win, 'task-input'),
    out: byId(win, 'output'),
    hint: win.document.querySelector('#input-text-wrap > .drop-hint'),
    tabId: win._testApi.getActiveTabId(),
  };
}

/** What a drag carries, as far as a page can see it. */
function transfer(init) {
  const data = {};
  const dt = {
    types: [],
    files: [],
    items: [],
    effectAllowed: 'uninitialized',
    dropEffect: 'none',
    image: null,
    setData(type, value) {
      data[type] = String(value);
      if (!dt.types.includes(type)) dt.types.push(type);
    },
    getData: type => data[type] || '',
    setDragImage(el) {
      dt.image = el;
    },
  };
  return Object.assign(dt, init);
}

/**
 * The drag of files and folders of the computer: *entries* are
 * {name, text, type, dir}, or give the `file` itself, or the `entry`
 * a browser has for a folder (folderEntry).  A folder is listed as a
 * file that cannot be read and as an item whose entry is a directory.
 */
function fromComputer(win, entries) {
  const files = entries.map(
    e => e.file || new win.File([e.text || ''], e.name, {type: e.type || ''}),
  );
  return transfer({
    types: ['Files'],
    files,
    items: entries.map((e, i) => ({
      kind: 'file',
      getAsFile: () => files[i],
      webkitGetAsEntry: () =>
        e.entry || {isDirectory: !!e.entry || !!e.dir, name: e.name},
    })),
  });
}

/**
 * The entry a browser has for a dropped folder.  It hands out its
 * *children* (entries: folderEntry, fileEntry) *batch* at a time and
 * none the last time; without children it cannot be listed.
 */
function folderEntry(name, children, batch) {
  return {
    isDirectory: true,
    name,
    createReader() {
      const left = (children || []).slice();
      return {
        readEntries(done, failed) {
          if (children) done(left.splice(0, batch || 100));
          else failed(new Error('not allowed'));
        },
      };
    },
  };
}

/** The entry a browser has for *file*, a file of a dropped folder. */
function fileEntry(file) {
  return {isDirectory: false, name: file.name, file: done => done(file)};
}

/** A file larger than a drop uploads; only its size is ever asked. */
function hugeFile(name) {
  return {name, size: 25 * 1024 * 1024};
}

/** The page's upload number *count* (from 1), once it is sent. */
async function upload(posted, count) {
  const sent = () =>
    ofType(posted, 'fsAction').filter(m => m.action === 'upload');
  await waitFor(() => sent().length >= count, 'upload ' + count + ' is sent');
  assert.strictEqual(sent().length, count, 'one upload at a time');
  return sent()[count - 1];
}

/** Answer the Explorer action *sent* as the daemon does, with *reply*. */
function answerAction(win, sent, reply) {
  send(win, Object.assign({type: 'fsResult', token: sent.token}, reply));
}

/** Dispatch the drag event *type* on *target*, as a browser does. */
function fire(win, target, type, dt, more) {
  const ev = new win.Event(type, {bubbles: true, cancelable: true});
  ev.dataTransfer = dt;
  Object.assign(ev, more);
  target.dispatchEvent(ev);
  return ev;
}

/** Press a pointer on *target*: what a drag begins with. */
function press(win, target, pointerType) {
  target.dispatchEvent(
    new win.PointerEvent('pointerdown', {
      bubbles: true,
      pointerId: 1,
      pointerType: pointerType || 'mouse',
    }),
  );
}

/**
 * The `mousedown` of a press on *target*: all WebKit sends of the press
 * that follows a drag, and what a browser makes up after a finger's tap.
 */
function mouseDown(win, target) {
  target.dispatchEvent(new win.MouseEvent('mousedown', {bubbles: true}));
}

/** Press the mouse on *el* and start to drag it; what the drag carries. */
function dragFrom(win, el) {
  press(win, el);
  const dt = transfer();
  fire(win, el, 'dragstart', dt);
  return dt;
}

/**
 * Bring the drag of *dt* over *target* and let go.  A browser drops
 * only where the `dragover` was taken and named an effect.
 * @returns {{over: Event, effect: string, drop: ?Event}}
 */
function dropOn(win, target, dt, more) {
  const over = fire(win, target, 'dragover', dt, more);
  const effect = dt.dropEffect;
  const taken = over.defaultPrevented && effect !== 'none';
  return {
    over,
    effect,
    drop: taken ? fire(win, target, 'drop', dt, more) : null,
  };
}

/** The chips of the composer: [{name, title, pending, error}]. */
function chips(win) {
  return all(win, '#file-chips .file-chip').map(chip => ({
    name: chip.querySelector('.fc-rm').previousElementSibling.textContent,
    title: chip.title,
    pending: chip.classList.contains('pending'),
    error: chip.classList.contains('error'),
  }));
}

/** The names of the chips of the composer. */
function chipNames(win) {
  return chips(win).map(chip => chip.name);
}

/** Wait until the composer holds *count* chips, none still on its way. */
function chipsSettle(win, count) {
  return waitFor(
    () => chips(win).length === count && chips(win).every(c => !c.pending),
    count + ' chips, each read',
  );
}

/** What the notice *id* of the page says; '' when there is none. */
function notice(win, id) {
  const el = toast(win, id);
  return el ? el.querySelector('.kiss-notification-message').textContent : '';
}

/** What the page last told the user of a drop; '' for nothing. */
function said(win) {
  return notice(win, 'drop-notice');
}

/** The requests for dropped files the page sent, oldest first. */
function fileRequests(posted) {
  return ofType(posted, 'openFile').filter(m => /^drop-\d+$/.test(m.token));
}

/** Answer the newest request for a dropped file with *reply*. */
function answerFile(win, posted, reply) {
  const req = fileRequests(posted).pop();
  assert.ok(req, 'the page asked for the dropped file');
  send(
    win,
    Object.assign(
      {type: 'fileContent', token: req.token, tabId: req.tabId},
      reply,
    ),
  );
  return req;
}

/** The item of a file or a folder of this machine at *path*. */
function pathItem(path, dir, more) {
  const name = path.slice(path.lastIndexOf('/') + 1);
  return Object.assign(
    {kind: 'path', path, name, dir, machine: '', workDir: WD, tabId: ''},
    more,
  );
}

const ENTRIES = [
  {name: 'docs', path: WD + '/docs', isDir: true},
  {name: 'my notes', path: WD + '/my notes', isDir: true},
  {name: 'a.txt', path: WD + '/a.txt', isDir: false},
  {name: 'b.png', path: WD + '/b.png', isDir: false},
];

/** A page whose Explorer lists ENTRIES under WD. */
function explorerPage(before) {
  const page = makePage(before);
  ui.openExplorer(page.win, page.posted, ENTRIES);
  return page;
}

/** A drop in the chat leaves Explorer open without opening a file tab. */
function assertOnlyExplorerTab(win) {
  const view = byId(win, 'explorer-app').closest('.kapp-tab-view');
  assert.deepStrictEqual(
    all(win, '.chat-tab.content-tab').map(tab => tab.dataset.tabId),
    [view.dataset.tabId],
    'Explorer is the only content tab',
  );
}

/** A page whose Source Control lists a changed and a deleted file. */
function scmPage() {
  const page = makePage();
  pinWorkspace(page.win);
  showApp(page.win, 'source-control');
  send(page.win, {
    type: 'gitStatus',
    token: ofType(page.posted, 'gitStatus').pop().token,
    workDir: WD,
    repo: WD,
    branch: 'main',
    changes: [
      {path: 'a.py', absPath: WD + '/a.py', status: 'M', group: 'changes'},
      {
        path: 'gone.py',
        absPath: WD + '/gone.py',
        status: 'D',
        group: 'changes',
      },
    ],
  });
  return page;
}

/**
 * Show the picture *path* in the transcript, as a tool's result; its
 * bytes are *b64*, a small picture's by default.
 */
function showPicture(page, path, b64) {
  send(page.win, {
    type: 'tool_result',
    name: 'screenshot',
    content: 'saved',
    images: [{path, mime: 'image/png', b64: b64 || PNG_B64}],
    tabId: page.tabId,
  });
  return all(page.win, '#output img.tr-img').pop();
}

/**
 * Drag the Explorer's row of *path* (the selected rows with it) onto
 * *target*, the composer's box by default, and let go.
 */
function dropRow(page, path, target) {
  const row = explorerRow(page.win, path);
  const dt = dragFrom(page.win, row);
  const dropped = dropOn(page.win, target || page.inp, dt);
  fire(page.win, row, 'dragend', dt);
  return dropped;
}

/** The error chips of the composer, as they read. */
function errorChips(win) {
  return chips(win)
    .filter(chip => chip.error)
    .map(chip => chip.name);
}

async function main() {
  await test('a mouse drags a row of the Explorer, a finger does not', () => {
    const {win, errors} = explorerPage();
    const row = explorerRow(win, WD + '/a.txt');
    press(win, row.querySelector('.explorer-name'), 'touch');
    assert.strictEqual(row.draggable, false, 'a finger scrolls the list');
    press(win, win.document.body);
    press(win, row.querySelector('.explorer-name'));
    assert.strictEqual(row.draggable, true);
    const dt = transfer();
    fire(win, row, 'dragstart', dt);
    assert.deepStrictEqual(plain(win.KissDrag.dragged()), [
      pathItem(WD + '/a.txt', false),
    ]);
    assert.ok(dt.getData(TYPE), 'the drag says it is one of the app');
    assert.strictEqual(dt.getData('text/plain'), WD + '/a.txt');
    assert.strictEqual(dt.effectAllowed, 'copyMove');
    assert.strictEqual(dt.image, null, 'one thing: the browser draws its row');
    fire(win, row, 'dragend', dt);
    assert.strictEqual(win.KissDrag.dragged(), null);
    // WebKit sends no `pointerdown` for the press that follows a drag:
    // the `mousedown` of that press makes its row draggable.
    const docs = explorerRow(win, WD + '/docs');
    mouseDown(win, docs);
    assert.strictEqual(docs.draggable, true);
    // The mouse events a browser makes up after a finger's tap do not.
    const picture = explorerRow(win, WD + '/b.png');
    press(win, picture, 'touch');
    mouseDown(win, picture);
    assert.strictEqual(picture.draggable, false);
    // The box a name is edited in keeps its text selection.
    runMenuItem(win, row, 'Rename...');
    press(win, row.querySelector('input'));
    assert.strictEqual(row.draggable, false);
    assert.deepStrictEqual(errors, []);
  });

  await test('the selected rows are dragged together, under a pill', async () => {
    const {win, errors} = explorerPage();
    const docs = explorerRow(win, WD + '/docs');
    const file = explorerRow(win, WD + '/a.txt');
    click(win, docs);
    file.dispatchEvent(
      new win.MouseEvent('click', {bubbles: true, ctrlKey: true}),
    );
    const dt = dragFrom(win, file);
    assert.deepStrictEqual(plain(win.KissDrag.dragged()), [
      pathItem(WD + '/docs', true),
      pathItem(WD + '/a.txt', false),
    ]);
    assert.strictEqual(
      dt.getData('text/plain'),
      WD + '/docs\n' + WD + '/a.txt',
    );
    assert.strictEqual(dt.image.className, 'kiss-drag-label');
    assert.strictEqual(dt.image.textContent, '2 items');
    assert.ok(dt.image.isConnected, 'in the page while the drag starts');
    await sleep(5);
    assert.ok(!dt.image.isConnected, 'and gone right after');
    fire(win, file, 'dragend', dt);
    // A row outside the selection is dragged alone.
    const other = explorerRow(win, WD + '/b.png');
    dragFrom(win, other);
    assert.deepStrictEqual(plain(win.KissDrag.dragged()), [
      pathItem(WD + '/b.png', false),
    ]);
    assert.deepStrictEqual(errors, []);
  });

  await test('a file of Source Control is dragged, a deleted one is not', () => {
    const {win, errors} = scmPage();
    const [changed, deleted] = all(win, '.scm-row');
    dragFrom(win, changed);
    assert.strictEqual(changed.draggable, true);
    assert.deepStrictEqual(plain(win.KissDrag.dragged()), [
      pathItem(WD + '/a.py', false, {workDir: ''}),
    ]);
    fire(win, changed, 'dragend', transfer());
    const dt = dragFrom(win, deleted);
    assert.deepStrictEqual(dt.types, [], 'no bytes to bring');
    assert.strictEqual(win.KissDrag.dragged(), null);
    assert.deepStrictEqual(errors, []);
  });

  await test('the tab of an open file is dragged, the tab of a chat is not', async () => {
    const page = makePage();
    const {win, errors, tabId} = page;
    send(win, {
      type: 'fileContent',
      tabId,
      path: WD + '/a.txt',
      name: 'a.txt',
      content: 'hello',
      version: 'v1',
    });
    await sleep(0);
    const tab = win.document.querySelector('.chat-tab.content-tab');
    dragFrom(win, tab);
    assert.strictEqual(tab.draggable, true);
    const [item] = plain(win.KissDrag.dragged());
    assert.strictEqual(item.path, WD + '/a.txt');
    assert.strictEqual(item.dir, false);
    fire(win, tab, 'dragend', transfer());
    const chat = all(win, '.chat-tab').find(el => el.dataset.tabId === tabId);
    const dt = dragFrom(win, chat);
    assert.deepStrictEqual(dt.types, []);
    assert.deepStrictEqual(errors, []);
  });

  await test('pictures are dragged: of a transcript, of the viewer', async () => {
    const page = makePage();
    const {win, errors, tabId} = page;
    const shot = showPicture(page, '/w/shot.png');
    let dt = transfer();
    fire(win, shot, 'dragstart', dt);
    assert.deepStrictEqual(plain(win.KissDrag.dragged()), [
      {kind: 'media', url: PNG_URL, name: 'shot.png'},
    ]);
    assert.deepStrictEqual(dt.types, [TYPE], 'a picture has no path to type');
    fire(win, shot, 'dragend', dt);
    // One whose file the transcript does not name.
    fire(win, showPicture(page, ''), 'dragstart', transfer());
    assert.strictEqual(win.KissDrag.dragged()[0].name, 'image.png');
    // One that was not fetched yet has no bytes to bring.
    send(win, {
      type: 'tool_result',
      name: 'screenshot',
      content: 'saved',
      images: [
        {path: '/w/late.png', mime: 'image/png', lazy: {taskId: 't', index: 0}},
      ],
      tabId,
    });
    dt = transfer();
    fire(win, all(win, '#output img.tr-img').pop(), 'dragstart', dt);
    assert.deepStrictEqual(dt.types, []);
    // The viewer's picture is the file its tab shows.
    send(win, {
      type: 'fileContent',
      path: WD + '/dot.png',
      name: 'dot.png',
      tabId,
      binary: true,
      mime: 'image/png',
      base64: PNG_B64,
    });
    await sleep(0);
    fire(
      win,
      win.document.querySelector('img.content-image'),
      'dragstart',
      transfer(),
    );
    const [item] = plain(win.KissDrag.dragged());
    assert.strictEqual(item.kind, 'path');
    assert.strictEqual(item.path, WD + '/dot.png');
    assert.deepStrictEqual(errors, []);
  });

  await test('a file link of a transcript is dragged', async () => {
    const {win, errors} = makePage(w => harness.answerCheckPaths(w));
    send(win, {type: 'prompt', text: 'crash at ' + WD + '/a.txt:42 today'});
    await waitFor(
      () => win.document.querySelector('.kiss-filelink[data-path]'),
      'the path becomes a link',
    );
    const link = win.document.querySelector('.kiss-filelink[data-path]');
    const dt = dragFrom(win, link);
    assert.strictEqual(link.draggable, true);
    const [item] = plain(win.KissDrag.dragged());
    assert.strictEqual(item.path, WD + '/a.txt', 'without the line number');
    assert.strictEqual(item.dir, null, 'a link may name a folder');
    assert.strictEqual(dt.getData('text/plain'), WD + '/a.txt');
    assert.deepStrictEqual(errors, []);
  });

  await test("any other drag is the browser's own", () => {
    const {win, out, errors} = explorerPage();
    dragFrom(win, explorerRow(win, WD + '/a.txt'));
    assert.ok(win.KissDrag.dragged(), 'a drag that never said it ended');
    // A selection of text is dragged: its `dragstart` is a text node's.
    const words = out.appendChild(win.document.createTextNode('words'));
    const dt = transfer();
    fire(win, words, 'dragstart', dt);
    assert.deepStrictEqual(dt.types, []);
    assert.strictEqual(
      win.KissDrag.dragged(),
      null,
      'the old drag is forgotten',
    );
    fire(
      win,
      out.appendChild(win.document.createElement('p')),
      'dragstart',
      dt,
    );
    assert.deepStrictEqual(dt.types, []);
    assert.deepStrictEqual(errors, []);
  });

  await test('the composer says what a drop of the drag does', () => {
    let timers;
    const page = explorerPage(w => {
      timers = harness.recordTimers(w, 1000);
    });
    const {win, box, inp, hint, errors} = page;
    const body = win.document.body;
    const file = explorerRow(win, WD + '/a.txt');
    const docs = explorerRow(win, WD + '/docs');
    const notes = explorerRow(win, WD + '/my notes');
    /** Drag *row* (with the selection it is in) and read the hint. */
    function hintWhileDragging(row) {
      const dt = dragFrom(win, row);
      const text = hint.textContent;
      assert.ok(box.classList.contains('drop-ready'));
      fire(win, row, 'dragend', dt);
      assert.strictEqual(hint.textContent, '');
      assert.ok(!box.classList.contains('drop-ready'));
      return text;
    }
    assert.strictEqual(hintWhileDragging(file), 'Drop to attach');
    assert.strictEqual(
      hintWhileDragging(docs),
      'Drop to insert the folder path',
    );
    click(win, docs);
    notes.dispatchEvent(
      new win.MouseEvent('click', {bubbles: true, ctrlKey: true}),
    );
    assert.strictEqual(
      hintWhileDragging(notes),
      'Drop to insert the folder paths',
    );
    file.dispatchEvent(
      new win.MouseEvent('click', {bubbles: true, ctrlKey: true}),
    );
    assert.strictEqual(
      hintWhileDragging(file),
      'Drop to attach the files and insert the folder paths',
    );
    // Files of the computer come over the window; a drag that says
    // nothing for a second is gone (it left the window, or was let go
    // outside it).
    const os = fromComputer(win, [{name: 'x.txt', text: 'x'}]);
    fire(win, body, 'dragenter', os);
    assert.strictEqual(hint.textContent, 'Drop to attach');
    fire(win, body, 'dragover', os);
    harness.fireTimers(timers);
    assert.strictEqual(hint.textContent, '');
    assert.ok(!box.classList.contains('drop-ready'));
    // The address of a link or a picture of another page.
    const link = transfer();
    link.setData('text/uri-list', 'https://example.com/a');
    fire(win, body, 'dragenter', link);
    assert.strictEqual(hint.textContent, 'Drop to add to the message');
    harness.fireTimers(timers);
    // Text alone is the browser's to drop: the composer says nothing.
    const text = transfer();
    text.setData('text/plain', 'words');
    fire(win, body, 'dragenter', text);
    assert.strictEqual(hint.textContent, '');
    // Nor does a box that takes no message.
    inp.disabled = true;
    fire(win, body, 'dragenter', os);
    assert.strictEqual(hint.textContent, '');
    assert.ok(!box.classList.contains('drop-ready'));
    assert.deepStrictEqual(errors, []);
  });

  await test('files of the computer dropped on the chat are attached', async () => {
    const {win, posted, box, inp, out, hint, errors} = makePage();
    const os = fromComputer(win, [
      {name: 'notes.txt', text: 'hello', type: 'text/plain'},
      {name: 'data.bin', text: 'x'},
    ]);
    fire(win, inp, 'dragenter', os);
    assert.ok(box.classList.contains('drag-over'), 'the composer lights up');
    assert.strictEqual(hint.textContent, 'Drop to attach');
    const onBox = dropOn(win, inp, os);
    assert.strictEqual(onBox.effect, 'copy');
    assert.ok(onBox.drop.defaultPrevented, 'the page does not open the file');
    assert.ok(!box.classList.contains('drag-over'));
    assert.ok(!box.classList.contains('drop-ready'));
    assert.strictEqual(hint.textContent, '');
    await chipsSettle(win, 2);
    assert.deepStrictEqual(chipNames(win), ['notes.txt', 'data.bin']);
    // The transcript takes a drop for the composer.
    const more = fromComputer(win, [{name: 'c.csv', text: 'a,b'}]);
    assert.strictEqual(dropOn(win, out, more).effect, 'copy');
    await chipsSettle(win, 3);
    // A folder of the computer has no bytes and, to a page, no path.
    const folder = fromComputer(win, [
      {name: 'photos', dir: true},
      {name: 'd.txt', text: 'd'},
    ]);
    dropOn(win, inp, folder);
    await chipsSettle(win, 4);
    assert.deepStrictEqual(chipNames(win).slice(2), ['c.csv', 'd.txt']);
    assert.match(said(win), /where a folder of your computer is \(photos\)/);
    assert.match(said(win), /Drag the folder from the Explorer/);
    assert.strictEqual(inp.value, '');
    // A file of no bytes is refused: it would not be sent.
    dropOn(win, inp, fromComputer(win, [{name: 'empty.txt'}]));
    await waitFor(() => errorChips(win).length, 'the empty file is refused');
    assert.deepStrictEqual(errorChips(win), ['empty.txt: the file is empty']);
    typeInto(win, inp, 'read these');
    click(win, byId(win, 'send-btn'));
    await waitFor(() => ofType(posted, 'submit').length, 'the message is sent');
    assert.deepStrictEqual(
      plain(
        ofType(posted, 'submit')
          .pop()
          .attachments.map(a => a.name),
      ),
      ['notes.txt', 'data.bin', 'c.csv', 'd.txt'],
    );
    assert.deepStrictEqual(errors, []);
  });

  await test('a file of the Explorer is fetched, attached and sent with its path', async () => {
    const {win, posted, inp, errors} = explorerPage();
    const row = explorerRow(win, WD + '/b.png');
    const dt = dragFrom(win, row);
    assert.strictEqual(dropOn(win, inp, dt).effect, 'copy');
    fire(win, row, 'dragend', dt);
    assert.deepStrictEqual(chips(win), [
      {name: 'b.png', title: '', pending: true, error: false},
    ]);
    const req = fileRequests(posted).pop();
    assert.strictEqual(req.path, WD + '/b.png');
    assert.strictEqual(req.workDir, WD);
    assert.strictEqual(req.download, true, 'the bytes, whatever the type');
    assert.strictEqual(req.machine, undefined, "of the daemon's own machine");
    answerFile(win, posted, {
      path: WD + '/b.png',
      name: 'b.png',
      binary: true,
      mime: 'image/png',
      base64: PNG_B64,
      download: true,
    });
    await chipsSettle(win, 1);
    assert.deepStrictEqual(chips(win), [
      {name: 'b.png', title: WD + '/b.png', pending: false, error: false},
    ]);
    assertOnlyExplorerTab(win);
    typeInto(win, inp, 'crop this picture');
    click(win, byId(win, 'send-btn'));
    await waitFor(() => ofType(posted, 'submit').length, 'the message is sent');
    assert.deepStrictEqual(plain(ofType(posted, 'submit').pop().attachments), [
      {
        name: 'b.png',
        mimeType: 'image/png',
        data: PNG_B64,
        path: WD + '/b.png',
      },
    ]);
    assert.deepStrictEqual(errors, []);
  });

  await test('what the daemon answers for a dropped file decides what the chat gets', async () => {
    let timers;
    const page = explorerPage(w => {
      timers = harness.recordTimers(w, 60000);
    });
    const {win, posted, inp, errors} = page;
    // A text file comes as text; where the daemon names no type, the
    // file's name does.
    dropRow(page, WD + '/a.txt');
    answerFile(win, posted, {
      path: WD + '/a.txt',
      name: 'a.txt',
      content: 'hello',
      mime: 'application/octet-stream',
    });
    await chipsSettle(win, 1);
    // A file too large to attach goes in as its path, and the page says so.
    dropRow(page, WD + '/b.png');
    answerFile(win, posted, {
      path: WD + '/b.png',
      error: 'File too large to display: 30.0 MB',
    });
    await waitFor(() => inp.value, 'the path is in the message');
    assert.strictEqual(inp.value, WD + '/b.png');
    assert.match(
      said(win),
      /^b\.png is too large to attach\. Its path was put/,
    );
    await chipsSettle(win, 1);
    // So does an empty file, whose bytes would not be sent.
    for (const reply of [{content: ''}, {binary: true, base64: ''}]) {
      inp.value = '';
      dropRow(page, WD + '/a.txt');
      answerFile(win, posted, Object.assign({path: WD + '/a.txt'}, reply));
      await waitFor(() => inp.value, 'the path is in the message');
      assert.strictEqual(inp.value, WD + '/a.txt');
      assert.strictEqual(
        said(win),
        'a.txt is empty. Its path was put in the message instead.',
      );
      await chipsSettle(win, 1);
    }
    // Any other failure is said on a chip of its own.
    dropRow(page, WD + '/a.txt');
    answerFile(win, posted, {path: WD + '/a.txt', error: 'Permission denied'});
    await waitFor(() => errorChips(win).length === 1, 'the refusal is shown');
    // No answer within a minute; the answer that comes after all is dropped.
    dropRow(page, WD + '/a.txt');
    harness.fireTimers(timers);
    await waitFor(() => errorChips(win).length === 2, 'given up');
    answerFile(win, posted, {
      path: WD + '/a.txt',
      name: 'a.txt',
      content: 'late',
    });
    // The connection drops while a file is on its way.
    dropRow(page, WD + '/a.txt');
    send(win, {type: 'daemonStatus', connected: false});
    await waitFor(() => errorChips(win).length === 3, 'given up');
    assert.deepStrictEqual(errorChips(win), [
      'a.txt: Permission denied',
      'a.txt: the daemon did not answer',
      'a.txt: the connection to the daemon dropped',
    ]);
    await chipsSettle(win, 4);
    assert.deepStrictEqual(chips(win)[0], {
      name: 'a.txt',
      title: WD + '/a.txt',
      pending: false,
      error: false,
    });
    assertOnlyExplorerTab(win);
    assert.deepStrictEqual(errors, []);
  });

  await test('a folder of the Explorer puts its path into the message at the caret', async () => {
    const page = explorerPage();
    const {win, posted, inp, out, errors} = page;
    const ctrl = {bubbles: true, ctrlKey: true};
    typeInto(win, inp, 'look at');
    inp.setSelectionRange(7, 7);
    assert.strictEqual(dropRow(page, WD + '/docs').effect, 'copy');
    assert.strictEqual(inp.value, 'look at ' + WD + '/docs');
    assert.strictEqual(win.document.activeElement, inp, 'ready to type on');
    // Between two words, a space on each side; a path that holds a
    // space is quoted.  The transcript takes the drop too.
    typeInto(win, inp, 'ab');
    inp.setSelectionRange(1, 1);
    dropRow(page, WD + '/my notes', out);
    assert.strictEqual(inp.value, 'a "' + WD + '/my notes" b');
    assert.deepStrictEqual(chips(win), []);
    // Folders and a file together: the paths, and the file attached.
    typeInto(win, inp, '');
    click(win, explorerRow(win, WD + '/docs'));
    explorerRow(win, WD + '/my notes').dispatchEvent(
      new win.MouseEvent('click', ctrl),
    );
    explorerRow(win, WD + '/a.txt').dispatchEvent(
      new win.MouseEvent('click', ctrl),
    );
    dropRow(page, WD + '/docs');
    assert.strictEqual(inp.value, WD + '/docs "' + WD + '/my notes"');
    assert.deepStrictEqual(chipNames(win), ['a.txt']);
    answerFile(win, posted, {
      path: WD + '/a.txt',
      name: 'a.txt',
      content: 'hello',
    });
    await chipsSettle(win, 1);
    assert.deepStrictEqual(errors, []);
  });

  await test('a dropped link names a file or a folder: the daemon says which', async () => {
    const page = makePage(w => harness.answerCheckPaths(w));
    const {win, posted, inp, errors} = page;
    send(win, {
      type: 'prompt',
      text: 'see ' + WD + '/docs and ' + WD + '/a.txt',
    });
    await waitFor(
      () => all(win, '.kiss-filelink[data-path]').length === 2,
      'both paths become links',
    );
    const [folder, file] = all(win, '.kiss-filelink[data-path]');
    let dt = dragFrom(win, folder);
    dropOn(win, inp, dt);
    fire(win, folder, 'dragend', dt);
    assert.deepStrictEqual(
      chipNames(win),
      ['docs'],
      'on its way, for all the page knows',
    );
    // The daemon resolved the link: a folder, at this path.
    answerFile(win, posted, {
      path: WD + '/my docs',
      isDirectory: true,
      content: 'a.txt\n',
    });
    await waitFor(() => inp.value, 'the path is in the message');
    assert.strictEqual(inp.value, '"' + WD + '/my docs"');
    await chipsSettle(win, 0);
    dt = dragFrom(win, file);
    dropOn(win, inp, dt);
    fire(win, file, 'dragend', dt);
    answerFile(win, posted, {
      path: WD + '/a.txt',
      name: 'a.txt',
      content: 'hello',
    });
    await chipsSettle(win, 1);
    assert.deepStrictEqual(chips(win), [
      {name: 'a.txt', title: WD + '/a.txt', pending: false, error: false},
    ]);
    assert.deepStrictEqual(errors, []);
  });

  await test('what arrives late lands in the chat it was dropped on', async () => {
    const timers = [];
    const page = explorerPage(w => harness.captureTimers(w, timers));
    const {win, posted, inp, tabId, errors} = page;
    win._testApi.createNewTab();
    const other = win._testApi.getActiveTabId();
    harness.clickTab(win, tabId);
    typeInto(win, inp, 'see');
    dropRow(page, WD + '/a.txt');
    dropRow(page, WD + '/b.png');
    const [first, second] = fileRequests(posted).slice(-2);
    harness.clickTab(win, other);
    assert.deepStrictEqual(chips(win), [], 'another chat is on screen');
    const replied = timers.length; // the requests' own timers are older
    send(win, {
      type: 'fileContent',
      token: first.token,
      path: WD + '/a.txt',
      name: 'a.txt',
      content: 'hello',
    });
    send(win, {
      type: 'fileContent',
      token: second.token,
      path: WD + '/b.png',
      error: 'File too large to display: 30.0 MB',
    });
    // a.txt is read while this chat is on screen: its reading deadline
    // ends before the switch back.
    const reading = () => timers.slice(replied).filter(t => t.ms === 60 * 1000);
    await waitFor(
      () => reading().length && reading().every(t => t.cleared),
      'a.txt read in the background',
    );
    assert.deepStrictEqual(chips(win), [], 'not for this chat');
    assert.strictEqual(inp.value, '');
    harness.clickTab(win, tabId);
    await chipsSettle(win, 1);
    assert.deepStrictEqual(chipNames(win), ['a.txt']);
    assert.strictEqual(inp.value, 'see ' + WD + '/b.png');
    const tooLarge = req =>
      send(win, {
        type: 'fileContent',
        token: req.token,
        path: WD + '/b.png',
        error: 'File too large to display: 30.0 MB',
      });
    // A file whose chip was removed while it was on its way leaves
    // nothing in the message.
    typeInto(win, inp, '');
    dropRow(page, WD + '/b.png');
    const removed = fileRequests(posted).pop();
    click(win, all(win, '#file-chips .fc-rm').pop());
    typeInto(win, inp, 'unrelated');
    tooLarge(removed);
    await sleep(20);
    assert.strictEqual(inp.value, 'unrelated');
    assert.deepStrictEqual(chipNames(win), ['a.txt']);
    // A question that came meanwhile parked the message the file was
    // dropped on: the path joins that message, not the answer.
    typeInto(win, inp, 'see');
    dropRow(page, WD + '/b.png');
    const parked = fileRequests(posted).pop();
    send(win, {type: 'askUser', question: 'Which one?', tabId});
    assert.strictEqual(inp.value, '', 'the message is parked');
    typeInto(win, inp, 'yes');
    tooLarge(parked);
    await sleep(20);
    assert.strictEqual(inp.value, 'yes');
    send(win, {type: 'askUserDone', tabId});
    assert.strictEqual(inp.value, 'yes\nsee ' + WD + '/b.png');
    // Dropped on the answer to one question, it arrives during
    // another that asks the same words: that answer is not its.
    typeInto(win, inp, '');
    const ask = questionId =>
      send(win, {type: 'askUser', question: 'Which one?', questionId, tabId});
    ask('one');
    dropRow(page, WD + '/b.png');
    const onFirst = fileRequests(posted).pop();
    send(win, {type: 'askUserDone', tabId});
    ask('two');
    typeInto(win, inp, 'second answer');
    tooLarge(onFirst);
    await sleep(20);
    assert.strictEqual(inp.value, 'second answer');
    send(win, {type: 'askUserDone', tabId});
    assert.strictEqual(inp.value, 'second answer\n' + WD + '/b.png');
    // "+" carries the draft, and the file on its way, to a new chat:
    // the path follows them there.
    typeInto(win, inp, 'my prompt');
    send(win, {type: 'setTaskText', text: 'a task', tabId});
    dropRow(page, WD + '/b.png');
    const carried = fileRequests(posted).pop();
    click(win, byId(win, 'new-chat-btn'));
    assert.notStrictEqual(win._testApi.getActiveTabId(), tabId);
    tooLarge(carried);
    await sleep(20);
    assert.strictEqual(inp.value, 'my prompt ' + WD + '/b.png');
    assert.deepStrictEqual(chipNames(win), ['a.txt']);
    // A file view on screen when it arrives (stacked, it is the tab on
    // screen): the path is the chat's, there when the user is back.
    win.document.body.classList.remove('remote-desktop');
    const chatId = win._testApi.getActiveTabId();
    typeInto(win, inp, 'viewed');
    dropRow(page, WD + '/b.png');
    const behindView = fileRequests(posted).pop();
    send(win, {
      type: 'fileContent',
      tabId: chatId,
      path: WD + '/notes.md',
      name: 'notes.md',
      content: '# Notes',
      version: 'v1',
    });
    assert.notStrictEqual(win._testApi.getActiveTabId(), chatId);
    tooLarge(behindView);
    await sleep(20);
    harness.clickTab(win, chatId);
    assert.strictEqual(inp.value, 'viewed ' + WD + '/b.png');
    assert.deepStrictEqual(errors, []);
  });

  await test('pictures and links are attached, or go in as their address', async () => {
    const stalled = [];
    const server = http.createServer((req, res) => {
      if (req.url === '/stall.png') return stalled.push(res);
      const found = req.url === '/pic.png';
      res.writeHead(found ? 200 : 404, {'content-type': 'image/png'});
      res.end(found ? Buffer.from(PNG_B64, 'base64') : '');
    });
    // Closed in the `finally` whatever fails first, the listen included.
    try {
      await new Promise((resolve, reject) => {
        server.once('error', reject);
        server.listen(0, '127.0.0.1', resolve);
      });
      const site = 'http://127.0.0.1:' + server.address().port;
      let timers;
      const page = makePage(w => {
        timers = harness.recordTimers(w, 60000);
      });
      const {win, inp, out, errors} = page;
      /** Drop on the composer what the drag of another page carries. */
      function dropFromPage(data) {
        const dt = transfer();
        Object.entries(data).forEach(([type, v]) => dt.setData(type, v));
        return dropOn(win, inp, dt);
      }
      // A picture of the transcript is attached by a drop on the
      // composer; let go where it was picked up, it is not.
      const shot = showPicture(page, '/w/shot.png');
      const dt = transfer();
      fire(win, shot, 'dragstart', dt);
      const back = dropOn(win, out, dt);
      assert.ok(back.over.defaultPrevented);
      assert.strictEqual(back.effect, 'none');
      assert.strictEqual(dropOn(win, inp, dt).effect, 'copy');
      fire(win, shot, 'dragend', dt);
      await chipsSettle(win, 1);
      // A picture of another page comes as its markup, which names
      // its address; the address list holds the link around it.
      dropFromPage({
        'text/html':
          '<a href="https://example.com/"><img src="' + PNG_URL + '"></a>',
        'text/uri-list': 'https://example.com/',
      });
      await chipsSettle(win, 2);
      dropFromPage({
        'text/html': '<img src="' + site + '/pic.png">',
        'text/uri-list': site + '/pic.png',
      });
      await chipsSettle(win, 3);
      assert.deepStrictEqual(chipNames(win), [
        'shot.png',
        'image.png',
        'pic.png',
      ]);
      assert.strictEqual(inp.value, '');
      // What the page may not fetch goes in as its address.
      dropFromPage({
        'text/html': '<video src="' + site + '/gone.mp4"></video>',
        'text/uri-list': site + '/gone.mp4',
      });
      await waitFor(() => inp.value, 'the address is in the message');
      assert.strictEqual(inp.value, site + '/gone.mp4');
      assert.match(said(win), /does not let this page fetch the file/);
      await chipsSettle(win, 3);
      // So does one whose name cannot be read off its address.
      typeInto(win, inp, '');
      dropFromPage({
        'text/html': '<img src="' + site + '/100%.png">',
        'text/uri-list': site + '/100%.png',
      });
      assert.deepStrictEqual(chipNames(win).slice(3), ['file.bin']);
      await waitFor(() => inp.value, 'the address is in the message');
      assert.strictEqual(inp.value, site + '/100%.png');
      await chipsSettle(win, 3);
      // Links go in as they are: every address of the list, its
      // comment lines left out.  Markup whose picture has no address
      // of its own says nothing.
      typeInto(win, inp, '');
      dropFromPage({
        'text/html': '<img src="/rel.png">',
        'text/uri-list':
          '# two links\r\nhttps://a.example/x\r\n\r\nhttps://b.example/y',
      });
      assert.strictEqual(inp.value, 'https://a.example/x https://b.example/y');
      // An address of the app's own site that another page names is
      // not fetched for it (the app, unlike that page, could read it
      // as the user): it goes in as text, at once.
      typeInto(win, inp, '');
      const own = win.location.origin + '/api/jobs';
      dropFromPage({
        'text/html': '<img src="' + own + '">',
        'text/uri-list': own,
      });
      assert.strictEqual(inp.value, own);
      assert.strictEqual(chips(win).length, 3);
      // What is no address at all cannot be fetched: it goes in as it is.
      typeInto(win, inp, '');
      dropFromPage({
        'text/html': '<img src="http://[">',
        'text/uri-list': 'http://[',
      });
      await waitFor(() => inp.value, 'the text is in the message');
      assert.strictEqual(inp.value, 'http://[');
      await chipsSettle(win, 3);
      // An address that holds its bytes is a file.
      typeInto(win, inp, '');
      dropFromPage({'text/uri-list': 'data:text/plain,hello%20world'});
      await chipsSettle(win, 4);
      assert.strictEqual(chipNames(win)[3], 'file.txt');
      // What cannot be read is said on a chip.
      dropFromPage({'text/uri-list': 'blob:nowhere'});
      dropFromPage({'text/uri-list': 'data:image/png;base64,%'});
      await waitFor(() => errorChips(win).length === 2, 'both are given up');
      assert.deepStrictEqual(errorChips(win).sort(), [
        'file.bin: it could not be read',
        'image.png: it could not be read',
      ]);
      await chipsSettle(win, 6);
      // A site that never sends the picture is given up on in time.
      typeInto(win, inp, '');
      dropFromPage({
        'text/html': '<img src="' + site + '/stall.png">',
        'text/uri-list': site + '/stall.png',
      });
      await waitFor(() => stalled.length, 'the site is asked');
      harness.fireTimers(timers);
      await waitFor(() => inp.value, 'the address is in the message');
      assert.strictEqual(inp.value, site + '/stall.png');
      await chipsSettle(win, 6);
      assert.deepStrictEqual(errors, []);
    } finally {
      server.close(); // no new connection, then none left open
      server.closeAllConnections();
    }
  });

  await test('a drop lands where something takes it, and nowhere else', () => {
    const page = explorerPage();
    const {win, box, inp, out, errors} = page;
    const body = win.document.body;
    const os = fromComputer(win, [{name: 'x.txt', text: 'x'}]);
    // Beside the chat nothing takes a file: it is refused there, so it
    // does not replace the page.
    assert.ok(fire(win, body, 'dragover', os).defaultPrevented);
    assert.strictEqual(os.dropEffect, 'none');
    assert.ok(fire(win, body, 'drop', os).defaultPrevented);
    assert.deepStrictEqual(chips(win), []);
    // Over the chat, and away again: the composer is lit, then not.
    fire(win, out, 'dragover', os);
    assert.ok(box.classList.contains('drag-over'));
    fire(win, body, 'dragover', os);
    assert.ok(!box.classList.contains('drag-over'));
    // Text alone is the browser's to drop.
    const text = transfer();
    text.setData('text/plain', 'words');
    assert.ok(!fire(win, inp, 'dragover', text).defaultPrevented);
    assert.ok(!fire(win, inp, 'drop', text).defaultPrevented);
    // Any other text box takes the path of a dragged row as typed;
    // beside it the row is refused.  A file is of no use to a text box.
    const row = explorerRow(win, WD + '/a.txt');
    const dt = dragFrom(win, row);
    const field = body.appendChild(win.document.createElement('textarea'));
    assert.ok(!fire(win, field, 'dragover', dt).defaultPrevented);
    assert.ok(fire(win, body, 'dragover', dt).defaultPrevented);
    assert.strictEqual(dt.dropEffect, 'none');
    assert.ok(fire(win, field, 'dragover', os).defaultPrevented);
    assert.strictEqual(os.dropEffect, 'none');
    fire(win, row, 'dragend', dt);
    // A drop zone of its own has spoken first: the page leaves it be.
    const zone = body.appendChild(win.document.createElement('div'));
    zone.addEventListener('dragover', e => {
      e.preventDefault();
      e.dataTransfer.dropEffect = 'link';
    });
    zone.addEventListener('drop', e => e.preventDefault());
    fire(win, zone, 'dragover', os);
    assert.strictEqual(os.dropEffect, 'link');
    fire(win, zone, 'drop', os);
    assert.deepStrictEqual(chips(win), []);
    assert.deepStrictEqual(errors, []);
  });

  await test('rows of the Explorer are moved, or copied, by a drop on a folder', () => {
    let timers;
    const page = explorerPage(w => {
      timers = harness.recordTimers(w, 700);
    });
    const {win, posted, errors} = page;
    const row = p => explorerRow(win, WD + p);
    click(win, row('/docs'));
    answerListing(win, posted, WD + '/docs', '', [
      {name: 'inner', path: WD + '/docs/inner', isDir: true},
      {name: 'c.txt', path: WD + '/docs/c.txt', isDir: false},
    ]);
    /**
     * Drag the row of *from* over the row of *to* and let go; the
     * effect the drag was told and the request the drop made of the
     * daemon (null: none).
     */
    function dragOnto(from, to, keys) {
      const before = ofType(posted, 'fsAction').length;
      const source = from
        ? row(from)
        : win.document.querySelector('.explorer-row.is-root');
      const dt = dragFrom(win, source);
      const over = fire(win, row(to), 'dragover', dt, keys);
      const effect = dt.dropEffect;
      const lit = all(win, '.explorer-row.drop-target').map(
        r => r.dataset.explorerPath,
      );
      if (over.defaultPrevented && effect !== 'none')
        fire(win, row(to), 'drop', dt, keys);
      fire(win, source, 'dragend', dt);
      assert.strictEqual(all(win, '.explorer-row.drop-target').length, 0);
      const sent = ofType(posted, 'fsAction').slice(before);
      return {effect, lit, sent: sent.length ? plain(sent[0]) : null};
    }
    // A file onto a folder moves into it.
    let did = dragOnto('/a.txt', '/docs');
    assert.strictEqual(did.effect, 'move');
    assert.deepStrictEqual(did.lit, [WD + '/docs']);
    assert.strictEqual(did.sent.action, 'move');
    assert.strictEqual(did.sent.path, WD + '/a.txt');
    assert.strictEqual(did.sent.dest, WD + '/docs');
    // A file's row stands for the folder that lists it; Ctrl copies.
    did = dragOnto('/b.png', '/docs/c.txt', {ctrlKey: true});
    assert.strictEqual(did.effect, 'copy');
    assert.deepStrictEqual(did.lit, [WD + '/docs']);
    assert.strictEqual(did.sent.action, 'copy');
    assert.strictEqual(did.sent.dest, WD + '/docs');
    // Where it is already it only copies, with Alt as with Ctrl.
    assert.deepStrictEqual(dragOnto('/docs/c.txt', '/docs'), {
      effect: 'none',
      lit: [],
      sent: null,
    });
    assert.strictEqual(
      dragOnto('/docs/c.txt', '/docs', {altKey: true}).sent.action,
      'copy',
    );
    // Out of its folder, onto a row of the folder above.
    did = dragOnto('/docs/c.txt', '/a.txt');
    assert.strictEqual(did.sent.action, 'move');
    assert.strictEqual(did.sent.dest, WD);
    // A folder goes neither into itself nor into a folder inside it,
    // and the top-level folder is no entry to move.
    assert.strictEqual(dragOnto('/docs', '/docs').effect, 'none');
    assert.strictEqual(dragOnto('/docs', '/docs/inner').effect, 'none');
    assert.strictEqual(dragOnto('', '/docs').effect, 'none');
    // A folded folder opens under a drag that rests on it.
    const folded = row('/my notes');
    const dt = dragFrom(win, row('/a.txt'));
    // A drag that leaves the window before then opens nothing.
    fire(win, folded, 'dragover', dt);
    fire(win, folded, 'dragleave', dt);
    harness.fireTimers(timers);
    assert.strictEqual(folded.getAttribute('aria-expanded'), 'false');
    assert.ok(!folded.classList.contains('drop-target'));
    assert.strictEqual(page.hint.textContent, '');
    fire(win, folded, 'dragover', dt);
    assert.strictEqual(folded.getAttribute('aria-expanded'), 'false');
    harness.fireTimers(timers);
    assert.strictEqual(folded.getAttribute('aria-expanded'), 'true');
    fire(win, row('/a.txt'), 'dragend', dt);
    // A file of the user's computer is not moved there: it is copied
    // in (uploaded), and the folder shows that it takes it.
    const os = fromComputer(win, [{name: 'x.txt', text: 'x'}]);
    fire(win, row('/docs'), 'dragover', os);
    assert.strictEqual(os.dropEffect, 'copy');
    assert.ok(row('/docs').classList.contains('drop-target'));
    assert.deepStrictEqual(errors, []);
  });

  await test('"Add to Chat" does what the drop does, without a drag', async () => {
    const page = explorerPage();
    const {win, posted, inp, errors} = page;
    const row = p => explorerRow(win, WD + p);
    runMenuItem(win, row('/docs'), 'Add to Chat');
    assert.strictEqual(inp.value, WD + '/docs');
    runMenuItem(win, row('/a.txt'), 'Add to Chat');
    answerFile(win, posted, {
      path: WD + '/a.txt',
      name: 'a.txt',
      content: 'hello',
    });
    await chipsSettle(win, 1);
    // The item of several selected rows adds them all.
    click(win, row('/my notes'));
    row('/b.png').dispatchEvent(
      new win.MouseEvent('click', {bubbles: true, ctrlKey: true}),
    );
    runMenuItem(win, row('/b.png'), 'Add to Chat');
    assert.strictEqual(inp.value, WD + '/docs "' + WD + '/my notes"');
    answerFile(win, posted, {
      path: WD + '/b.png',
      name: 'b.png',
      base64: PNG_B64,
      mime: 'image/png',
    });
    await chipsSettle(win, 2);
    assert.deepStrictEqual(chipNames(win), ['a.txt', 'b.png']);
    assert.deepStrictEqual(errors, []);
  });

  await test('what a drop carries is read as the browser gives it', async () => {
    const page = explorerPage();
    const {win, inp, errors} = page;
    const file = name => new win.File(['x'], name);
    // An older Firefox lists the types in a DOMStringList.
    dropOn(
      win,
      inp,
      transfer({types: {0: 'Files', length: 1}, files: [file('one.txt')]}),
    );
    // Chromium at times leaves 'Files' out; an item may give its file
    // only when asked, or give none.
    const asked = transfer({
      types: ['text/plain'],
      items: [
        {kind: 'file', getAsFile: () => file('two.txt')},
        {kind: 'file', getAsFile: () => null},
        {kind: 'string'},
      ],
    });
    assert.strictEqual(dropOn(win, inp, asked).effect, 'copy');
    await chipsSettle(win, 2);
    // A picture of another browser listed as a file without bytes,
    // beside its address: the address says more.
    const empty = transfer({
      types: ['Files'],
      files: [new win.File([], 'pic.png')],
    });
    empty.setData('text/uri-list', PNG_URL);
    dropOn(win, inp, empty);
    await chipsSettle(win, 3);
    assert.deepStrictEqual(chipNames(win), ['one.txt', 'two.txt', 'image.png']);
    // Another page may put anything under the app's type: that is no
    // drag of this window, neither without one under way nor beside one.
    const foreign = transfer();
    foreign.setData(TYPE, 'drag-1');
    assert.ok(!fire(win, inp, 'dragover', foreign).defaultPrevented);
    const row = explorerRow(win, WD + '/a.txt');
    const own = dragFrom(win, row);
    foreign.setData(TYPE, 'drag-0');
    assert.strictEqual(dropOn(win, inp, foreign).effect, 'copy');
    fire(win, row, 'dragend', own);
    await chipsSettle(win, 3);
    assert.strictEqual(inp.value, '');
    // A dragged row taken out of the page ends its drag untold; the
    // first drag of another window (a frame) is not that drag.
    const fresh = explorerPage();
    const gone = explorerRow(fresh.win, WD + '/a.txt');
    dragFrom(fresh.win, gone);
    gone.remove();
    const frame = explorerPage();
    const other = dragFrom(frame.win, explorerRow(frame.win, WD + '/b.png'));
    assert.strictEqual(fresh.win.KissDrag.read(other).items.length, 0);
    assert.deepStrictEqual(errors, []);
  });

  await test('files of the computer dropped on the Explorer are uploaded into the folder there', async () => {
    const {win, posted, errors} = explorerPage();
    const top = win.document.querySelector('.explorer-row.is-root');
    const listings = () => ofType(posted, 'listDir').length;
    const dt = fromComputer(win, [
      {name: 'x.txt', text: 'hello'},
      {name: 'empty.bin'},
    ]);
    // The row of a file stands for the folder that lists it.
    const file = explorerRow(win, WD + '/a.txt');
    assert.ok(fire(win, file, 'dragover', dt).defaultPrevented);
    assert.strictEqual(dt.dropEffect, 'copy');
    assert.ok(top.classList.contains('drop-target'));
    fire(win, file, 'drop', dt);
    assert.ok(!top.classList.contains('drop-target'));
    let sent = await upload(posted, 1);
    assert.deepStrictEqual(
      [sent.path, sent.name, sent.data, sent.overwrite, sent.workDir],
      [WD, 'x.txt', 'aGVsbG8=', false, WD],
    );
    assert.strictEqual(said(win), 'Uploading 1 of 2: x.txt');
    // One at a time: the next goes once this one is answered for, and
    // the tree lists them when the last is.
    const before = listings();
    answerAction(win, sent, {ok: true, path: WD + '/x.txt'});
    sent = await upload(posted, 2);
    assert.deepStrictEqual([sent.name, sent.data], ['empty.bin', '']);
    assert.strictEqual(listings(), before);
    answerAction(win, sent, {ok: true, path: WD + '/empty.bin'});
    assert.strictEqual(said(win), 'Uploaded 2 files to repo.');
    assert.ok(listings() > before, 'the tree lists what came');
    // Beside the rows, the one folder the tree shows takes the drop,
    // and opens to show what it got.
    click(win, top);
    assert.strictEqual(top.getAttribute('aria-expanded'), 'false');
    const beside = fromComputer(win, [{name: 'y.txt', text: 'y'}]);
    const tree = byId(win, 'explorer-tree');
    assert.strictEqual(dropOn(win, tree, beside).effect, 'copy');
    sent = await upload(posted, 3);
    assert.strictEqual(sent.path, WD);
    answerAction(win, sent, {ok: true, path: WD + '/y.txt'});
    assert.strictEqual(said(win), 'Uploaded 1 file to repo.');
    assert.strictEqual(top.getAttribute('aria-expanded'), 'true');
    // The connection drops while a file is on its way: that one is
    // given up and the batch goes on with the next.
    dropOn(win, tree, fromComputer(win, [{name: 'p.txt'}, {name: 'q.txt'}]));
    await upload(posted, 4);
    send(win, {type: 'daemonStatus', connected: false});
    sent = await upload(posted, 5);
    assert.strictEqual(sent.name, 'q.txt');
    answerAction(win, sent, {ok: true, path: WD + '/q.txt'});
    assert.strictEqual(said(win), 'Uploaded 1 of 2 files to repo.');
    assert.deepStrictEqual(errors, []);
  });

  await test('an upload asks before it replaces a file, and says what it left out', async () => {
    const {win, posted, errors} = explorerPage();
    const top = win.document.querySelector('.explorer-row.is-root');
    const dt = fromComputer(win, [
      {name: 'a.txt', text: 'new'},
      {name: 'big.bin', file: hugeFile('big.bin')},
      {name: 'gone.txt', file: {name: 'gone.txt', size: 4}},
      {name: 'no.txt', text: 'n'},
    ]);
    dropOn(win, top, dt);
    // a.txt is in the way: that is asked in its row, and the others
    // go on meanwhile.  One over the limit is not sent; one that
    // cannot be read any more is said so.
    let sent = await upload(posted, 1);
    answerAction(win, sent, {error: 'a.txt already exists', exists: true});
    const asked = question(win, overwriteId('', WD, 'a.txt'));
    assert.strictEqual(asked.parentNode, explorerRow(win, WD + '/a.txt'));
    assert.match(asked.textContent, /named 'a.txt' already exists/);
    sent = await upload(posted, 2);
    assert.strictEqual(sent.name, 'no.txt');
    assert.strictEqual(
      notice(win, 'sidebar-action-error'),
      "Could not upload 'gone.txt'.",
    );
    answerAction(win, sent, {error: 'Permission denied'});
    assert.strictEqual(
      notice(win, 'sidebar-action-error'),
      'Permission denied',
    );
    assert.strictEqual(
      said(win),
      'Uploaded 0 of 4 files to repo. Too large (over 24 MB): big.bin.',
    );
    // "Replace": the file is read again and sent to take the place,
    // and the tree, which has listed the others, lists once more.
    answerListing(win, posted, WD, '', ENTRIES);
    click(win, questionButton(asked, 'Replace'));
    sent = await upload(posted, 3);
    assert.deepStrictEqual(
      [sent.name, sent.data, sent.overwrite],
      ['a.txt', 'bmV3', true],
    );
    const before = ofType(posted, 'listDir').length;
    answerAction(win, sent, {ok: true, path: WD + '/a.txt'});
    assert.ok(ofType(posted, 'listDir').length > before);
    assert.deepStrictEqual(errors, []);
  });

  await test('a dropped folder is uploaded with the folders in it', async () => {
    const {win, posted, errors} = explorerPage();
    const docs = explorerRow(win, WD + '/docs');
    const file = name => fileEntry(new win.File([name], name));
    const photos = folderEntry(
      'photos',
      [file('a.png'), folderEntry('2024', [file('b.png')]), file('c.png')],
      2,
    );
    const dt = fromComputer(win, [
      {name: 'photos', entry: photos},
      {name: 'sealed', entry: folderEntry('sealed', null)},
      {name: 'x.txt', text: 'x'},
    ]);
    dropOn(win, docs, dt);
    // The files beside the folders first, then those of each folder,
    // the nearer ones first, each under the folders it was in.
    const names = [];
    for (let n = 1; n <= 4; n++) {
      const sent = await upload(posted, n);
      assert.strictEqual(sent.path, WD + '/docs');
      names.push(sent.name);
      answerAction(win, sent, {ok: true, path: WD + '/docs/' + sent.name});
    }
    assert.deepStrictEqual(names, [
      'x.txt',
      'photos/a.png',
      'photos/c.png',
      'photos/2024/b.png',
    ]);
    assert.strictEqual(
      said(win),
      'Uploaded 4 files to docs. Could not be read: sealed.',
    );
    assert.strictEqual(docs.getAttribute('aria-expanded'), 'true');
    // A folder that holds no file sends nothing, and says so.
    const asked = ofType(posted, 'fsAction').length;
    const blank = folderEntry('blank', [folderEntry('inner', [])]);
    dropOn(win, docs, fromComputer(win, [{name: 'blank', entry: blank}]));
    await waitFor(() => /^Nothing/.test(said(win)), 'the summary');
    assert.strictEqual(
      said(win),
      'Nothing to upload: the folder holds no files.',
    );
    assert.strictEqual(ofType(posted, 'fsAction').length, asked);
    // One drop uploads 200 files at most, and says so of the rest.
    const many = folderEntry(
      'many',
      Array.from({length: 201}, (_, i) => fileEntry(hugeFile('f' + i))),
    );
    dropOn(win, docs, fromComputer(win, [{name: 'many', entry: many}]));
    await waitFor(() => /^Uploaded 0 of 200/.test(said(win)), 'the summary');
    assert.strictEqual(
      said(win),
      'Uploaded 0 of 200 files to docs. Too large (over 24 MB): many/f0, ' +
        'many/f1, many/f2 and 197 more. Only the first 200 files were taken.',
    );
    // So it is of 201 files dropped as they are.
    const flat = Array.from({length: 201}, (_, i) => ({
      name: 'g' + i,
      file: hugeFile('g' + i),
    }));
    dropOn(win, docs, fromComputer(win, flat));
    await waitFor(
      () => /g0, g1, g2 and 197 more/.test(said(win)),
      'the summary',
    );
    assert.match(said(win), /Only the first 200 files were taken\.$/);
    // Asked for itself, a folder says whether it holds more than asked.
    const some = await win.KissDrag.filesIn(photos, 2);
    assert.deepStrictEqual(
      [plain(some.files.map(f => f.path)), some.more],
      [['photos/a.png', 'photos/c.png'], true],
    );
    assert.deepStrictEqual(errors, []);
  });

  await test('a picture of the page is uploaded by a drop on a folder of the Explorer', async () => {
    const page = explorerPage();
    const {win, posted, errors} = page;
    const docs = explorerRow(win, WD + '/docs');
    const shot = showPicture(page, '/tmp/shot.png');
    let dt = dragFrom(win, shot);
    assert.strictEqual(dropOn(win, docs, dt).effect, 'copy');
    fire(win, shot, 'dragend', dt);
    const sent = await upload(posted, 1);
    assert.deepStrictEqual(
      [sent.path, sent.name, sent.data],
      [WD + '/docs', 'shot.png', PNG_B64],
    );
    answerAction(win, sent, {ok: true, path: WD + '/docs/shot.png'});
    assert.strictEqual(said(win), 'Uploaded 1 file to docs.');
    // One whose bytes cannot be had is named.
    const torn = showPicture(page, '/tmp/torn.png', '@@@');
    dt = dragFrom(win, torn);
    dropOn(win, docs, dt);
    fire(win, torn, 'dragend', dt);
    await waitFor(() => /torn/.test(said(win)), 'the summary');
    assert.strictEqual(
      said(win),
      'Uploaded 0 files to docs. Could not be read: torn.png.',
    );
    assert.deepStrictEqual(errors, []);
  });

  await test('beside the rows of two top-level folders, no folder takes an upload', () => {
    const {win, errors} = explorerPage(w => {
      w.localStorage.setItem('kiss-explorer-roots', '["/other/ws"]');
    });
    assert.strictEqual(all(win, '.explorer-row.is-root').length, 2);
    const dt = fromComputer(win, [{name: 'x.txt', text: 'x'}]);
    const did = dropOn(win, byId(win, 'explorer-tree'), dt);
    assert.ok(did.over.defaultPrevented, 'refused, not left to the browser');
    assert.strictEqual(did.effect, 'none');
    assert.strictEqual(all(win, '.drop-target').length, 0);
    // A row still says which folder is meant.
    fire(win, explorerRow(win, WD + '/docs'), 'dragover', dt);
    assert.strictEqual(dt.dropEffect, 'copy');
    assert.deepStrictEqual(errors, []);
  });

  await test('what is dropped on a terminal is typed into its shell as a path', async () => {
    let xterm;
    const page = makePage(w => {
      xterm = harness.installXtermStub(w);
    });
    const {win, posted, errors} = page;
    const quoted = {name: "it's", path: WD + "/it's", isDir: false};
    ui.openExplorer(win, posted, ENTRIES.concat(quoted));
    const row = p => explorerRow(win, WD + p);
    click(win, byId(win, 'terminal-btn'));
    await harness.flushMicrotasks();
    const view = win.document.querySelector('.terminal-view');
    const term = xterm.terminals[0];
    /** Drag *el* onto the terminal and let go; the effect it was told. */
    function onto(el) {
      const dt = dragFrom(win, el);
      const over = fire(win, view, 'dragover', dt);
      const lit = view.classList.contains('drop-target');
      if (over.defaultPrevented && dt.dropEffect !== 'none')
        fire(win, view, 'drop', dt);
      fire(win, el, 'dragend', dt);
      assert.ok(!view.classList.contains('drop-target'));
      return {effect: dt.dropEffect, lit};
    }
    // Opening the terminal focused it already: the drop must focus it again.
    const focused = term.focused;
    assert.deepStrictEqual(onto(row('/a.txt')), {effect: 'copy', lit: true});
    assert.deepStrictEqual(term.pasted, [WD + '/a.txt ']);
    assert.ok(term.focused > focused, 'the shell is ready to be typed into');
    // The selected rows together, each a word of the command line.
    click(win, row('/my notes'));
    const ctrl = {bubbles: true, ctrlKey: true};
    row("/it's").dispatchEvent(new win.MouseEvent('click', ctrl));
    onto(row("/it's"));
    assert.strictEqual(
      term.pasted[1],
      "'" + WD + "/my notes' '" + WD + "/it'\\''s' ",
    );
    // A picture has no path, and a file of the computer none a page knows.
    const shot = showPicture(page, '/tmp/shot.png');
    assert.deepStrictEqual(onto(shot), {effect: 'none', lit: false});
    const os = fromComputer(win, [{name: 'x.txt', text: 'x'}]);
    assert.strictEqual(dropOn(win, view, os).effect, 'none');
    // A shell that has ended takes nothing.
    const tabId = view.closest('.terminal-tab-view').dataset.tabId;
    send(win, {type: 'terminalExit', tab_id: tabId, code: 0});
    onto(row('/a.txt'));
    assert.strictEqual(term.pasted.length, 2);
    assert.deepStrictEqual(errors, []);
  });

  await test('a tab that is not on show opens under a drag that rests on it', async () => {
    let timers;
    const page = makePage(w => {
      timers = harness.recordTimers(w, 700);
    });
    const {win, errors, tabId} = page;
    // The tabs of two files: the one opened last is on show.
    for (const name of ['a.txt', 'b.txt']) {
      const path = WD + '/' + name;
      send(win, {type: 'fileContent', tabId, path, name, content: name});
      await sleep(0);
    }
    const tabs = () => all(win, '.chat-tab.content-tab');
    const shown = () =>
      tabs().map(tab => tab.getAttribute('aria-selected') === 'true');
    const lit = () => tabs().map(tab => tab.classList.contains('drop-target'));
    assert.deepStrictEqual(shown(), [false, true]);
    const os = fromComputer(win, [{name: 'x.txt', text: 'x'}]);
    // The tab on show has nothing to open.
    fire(win, tabs()[1], 'dragover', os);
    assert.deepStrictEqual(lit(), [false, false]);
    // The other shows where the drag is going, and takes no drop itself.
    const over = fire(win, tabs()[0], 'dragover', os);
    assert.ok(over.defaultPrevented);
    assert.strictEqual(os.dropEffect, 'none');
    assert.deepStrictEqual(lit(), [true, false]);
    fire(win, tabs()[0], 'drop', os);
    assert.deepStrictEqual(lit(), [false, false]);
    // A drag that moves on before the wait is over opens nothing.
    fire(win, tabs()[0], 'dragover', os);
    fire(win, tabs()[1], 'dragover', os);
    harness.fireTimers(timers);
    assert.deepStrictEqual(shown(), [false, true]);
    // A drag that leaves the window before then opens nothing.
    fire(win, tabs()[0], 'dragover', os);
    fire(win, tabs()[0], 'dragleave', os);
    harness.fireTimers(timers);
    assert.deepStrictEqual(shown(), [false, true]);
    assert.deepStrictEqual(lit(), [false, false]);
    assert.strictEqual(page.hint.textContent, '');
    // Rested on, the tab opens; a move from the next tab onto it is no
    // leave of the window.
    fire(win, tabs()[1], 'dragenter', os);
    fire(win, tabs()[0], 'dragenter', os);
    fire(win, tabs()[1], 'dragleave', os);
    fire(win, tabs()[0], 'dragover', os);
    assert.strictEqual(page.hint.textContent, 'Drop to attach');
    harness.fireTimers(timers);
    assert.deepStrictEqual(shown(), [true, false]);
    // The tab that is dragged does not open under its own drag.
    const dragged = tabs()[1];
    const own = dragFrom(win, dragged);
    fire(win, dragged, 'dragover', own);
    assert.deepStrictEqual(lit(), [false, false]);
    fire(win, dragged, 'dragend', own);
    assert.deepStrictEqual(errors, []);
  });

  await test('a file is sent without its path to a machine it is not on', async () => {
    const page = explorerPage();
    const {win, posted, inp, tabId, errors} = page;
    dropRow(page, WD + '/b.png');
    answerFile(win, posted, {
      path: WD + '/b.png',
      name: 'b.png',
      binary: true,
      mime: 'image/png',
      base64: PNG_B64,
      download: true,
    });
    await chipsSettle(win, 1);
    // The chat runs on another machine since: the path names nothing there.
    send(win, {
      type: 'machines',
      machines: [
        {name: 'here', local: true, status: 'reachable'},
        {name: 'box', label: 'Box', status: 'reachable', address: 'ssh me@box'},
      ],
      checkedAt: 1,
    });
    send(win, {type: 'tabMachine', tabId, machine: 'box'});
    typeInto(win, inp, 'crop this picture');
    click(win, byId(win, 'send-btn'));
    await waitFor(() => ofType(posted, 'submit').length, 'the message is sent');
    assert.deepStrictEqual(plain(ofType(posted, 'submit').pop().attachments), [
      {name: 'b.png', mimeType: 'image/png', data: PNG_B64},
    ]);
    assert.deepStrictEqual(errors, []);
  });

  await test('a picture that is a file of the machine is sent with its path', async () => {
    // What a preview shows of a picture it names by file path: the
    // bytes are in the page, and the page knows the file they are.
    const {win, posted, inp, errors} = makePage();
    const dt = transfer();
    const chart = {
      kind: 'media',
      url: PNG_URL,
      name: 'chart.png',
      path: WD + '/out/chart.png',
      machine: '',
    };
    win.KissDrag.start({dataTransfer: dt}, [chart], '');
    assert.strictEqual(dropOn(win, inp, dt).effect, 'copy');
    fire(win, win.document, 'dragend', dt);
    await chipsSettle(win, 1);
    assert.deepStrictEqual(plain(chips(win)), [
      {
        name: 'chart.png',
        title: WD + '/out/chart.png',
        pending: false,
        error: false,
      },
    ]);
    typeInto(win, inp, 'redraw this chart');
    click(win, byId(win, 'send-btn'));
    await waitFor(() => ofType(posted, 'submit').length, 'the message is sent');
    assert.deepStrictEqual(plain(ofType(posted, 'submit').pop().attachments), [
      {
        name: 'chart.png',
        mimeType: 'image/png',
        data: PNG_B64,
        path: WD + '/out/chart.png',
      },
    ]);
    assert.deepStrictEqual(errors, []);
  });
}

main().then(() => report('dragDrop'));
