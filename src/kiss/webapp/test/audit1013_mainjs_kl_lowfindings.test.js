// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Audit 2026-10-13 (reports K and L on media/main.js), the low findings:
//
// * an in-place sidebar form had no in-flight guard: a repeated Enter
//   sent a second identical request, which the daemon refused as a
//   duplicate, and that refusal was painted over the first request's
//   success;
// * its saving state never cleared when the connection dropped before
//   the reply, and a save sent while disconnected waited for a reply
//   that could never come (both found on the Schedule and Machines `+`
//   forms, since removed, and tested here on the form that is left,
//   the Schedule row editor);
// * the Machines / Apps refresh buttons (and the Recommendations one,
//   since removed) started their spin on a click made while already
//   disconnected (the request is never answered on its own);
// * the folder picker stayed on "Loading..." when the connection
//   dropped before its listing arrived: nothing re-listed on reconnect;
// * a double-click on an Explorer file row sent two openFile requests
//   and the second reply tore down and rebuilt the just-created editor;
// * the remote-URL bar's copy button re-implemented wireCopyButton's
//   copy-then-flash-a-check-mark pattern with its own timer.
//
// Round 2 (the reviewer's findings on the first round):
//
// * the double-click fix compared version stamps only: a reply with
//   the same `<mtime_ns>:<size>` but different bytes, or for a tab
//   whose editor had failed (Monaco fallback), was dropped instead of
//   re-rendered (a report is the file's own view now: the reply that
//   shows it reuses the open tab);
// * the Schedule editor's in-flight guard lived in the DOM only: the
//   poll's rebuild re-enabled Save before the update was answered;
// * a `history` reply's relabel repaint replayed the cached `machines`
//   reply, its `action` included, which the retry of a refused action
//   took as its own answer (found on the `+` form's add, since removed;
//   tested here on a row's removal).
'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  sleep,
  click,
  byId,
  stubRaf,
  stubMonaco,
  fakeMatchMedia,
  fakeIntervals,
  stubClipboard,
  captureTimers,
  ofType,
} = require('./simplify2_harness');
const {
  makeRunner,
  key,
  openExplorer,
  explorerRow,
  runMenuItem,
  WD,
} = require('./ui_antipattern_harness');
const {
  writeReport,
  reportRequests,
  answerReport,
} = require('./subagent_tab_helpers');

const {test, report} = makeRunner();

/**
 * Build the page; `opts.noMonaco` leaves window.monaco unset (the
 * CDN loader path runs) and the returned `monaco` can be installed
 * later by the test.  `created` records every editor built with the
 * lines it was asked to reveal (simplify2_harness.stubMonaco).
 */
function makePage(opts) {
  opts = opts || {};
  let copied;
  let created;
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    extraScripts: [
      'marked.min.js',
      'contentContextMenu.js',
      'treeContextMenu.js',
    ],
    sourceUrl: 'audit1013-kl-main.js',
    beforeScripts(win) {
      stubRaf(win);
      // The sidebar poll is recorded, never run.
      fakeIntervals(win);
      fakeMatchMedia(win, true);
      copied = stubClipboard(win).writes;
      created = stubMonaco(win, !opts.noMonaco);
    },
  });
  return {win, posted, copied, created, monaco: created.monaco};
}

/** The content tab views on screen or hidden (one per open file). */
function contentViews(win) {
  return win.document.querySelectorAll('#content-tab-area .content-tab-view');
}

/** Deliver a fileContent reply for a text file read from disk. */
function openText(win, path, content, version, line) {
  send(win, {
    type: 'fileContent',
    path,
    name: path.slice(path.lastIndexOf('/') + 1),
    content,
    version,
    line,
  });
}

/** Press Enter in a form input: sidebarInlineForm submits the form. */
function pressEnter(win, input) {
  key(win, input, 'Enter');
}

function saveButton(form) {
  return form.querySelector('.sidebar-inline-form-save');
}

async function main() {
  await test('the refresh buttons neither send nor spin while disconnected', () => {
    const {win, posted} = makePage();
    send(win, {type: 'cronJobs', jobs: []});
    send(win, {type: 'daemonStatus', connected: false});
    posted.length = 0;
    const buttons = [
      byId(win, 'meta-machines-refresh'),
      byId(win, 'meta-apps-refresh'),
    ];
    for (const btn of buttons) {
      click(win, btn);
      assert.ok(!btn.disabled && !btn.classList.contains('spinning'), btn.id);
    }
    assert.deepStrictEqual(posted, [], 'nothing goes out while disconnected');
    send(win, {type: 'daemonStatus', connected: true});
    posted.length = 0;
    for (const btn of buttons) {
      click(win, btn);
      assert.ok(btn.disabled && btn.classList.contains('spinning'), btn.id);
    }
    // The Machines button pings the machines; the Apps button asks
    // for every panel again (requestSidebarPanels) with the re-probe.
    assert.deepStrictEqual(
      ofType(posted, 'getMachines').map(m => m.refresh),
      [true, undefined],
    );
    assert.strictEqual(ofType(posted, 'getRecommendations').length, 1);
    assert.deepStrictEqual(
      ofType(posted, 'getAppsStatus').map(m => m.refresh),
      [true],
    );
    win.close();
  });

  await test('the folder picker lists its folder again on reconnect', () => {
    const {win, posted} = makePage();
    // The picker opens from the context menu of the working directory's
    // row in the Explorer.
    openExplorer(win, posted, []);
    runMenuItem(win, explorerRow(win, WD), 'Add Folder to Explorer...');
    const picker = byId(win, 'folder-picker');
    assert.ok(picker && !picker.hidden, 'the picker is open');
    const pickerListings = () =>
      ofType(posted, 'listDir').filter(m =>
        String(m.token).startsWith('picker:'),
      );
    const first = pickerListings();
    assert.strictEqual(first.length, 1);
    const list = picker.querySelector('.folder-picker-list');
    assert.match(list.textContent, /Loading/);
    // The connection drops before the reply, then comes back.
    send(win, {type: 'daemonStatus', connected: false});
    send(win, {type: 'daemonStatus', connected: true});
    const after = pickerListings();
    assert.strictEqual(after.length, 2, 'the reconnect re-lists the folder');
    assert.strictEqual(after[1].path, first[0].path);
    assert.notStrictEqual(after[1].token, first[0].token);
    // The dead request's reply (should it ever come) is ignored; the
    // fresh one fills the list.
    send(win, {
      type: 'dirListing',
      token: first[0].token,
      path: WD,
      entries: [{name: 'stale', isDir: true}],
    });
    assert.match(list.textContent, /Loading/);
    send(win, {
      type: 'dirListing',
      token: after[1].token,
      path: WD,
      entries: [{name: 'sub', isDir: true}],
    });
    assert.strictEqual(list.querySelectorAll('.folder-picker-item').length, 1);
    assert.strictEqual(
      list.querySelector('.folder-picker-item span').textContent,
      'sub',
    );
    // A closed picker asks for nothing on a later reconnect.
    posted.length = 0;
    picker.querySelector('.folder-picker-cancel').click();
    assert.ok(picker.hidden);
    send(win, {type: 'daemonStatus', connected: false});
    send(win, {type: 'daemonStatus', connected: true});
    assert.strictEqual(pickerListings().length, 0);
    win.close();
  });

  await test('a second fileContent reply with the same version stamp reveals the line instead of rebuilding the editor', async () => {
    const {win, created} = makePage();
    send(win, {
      type: 'configData',
      config: {work_dir: '/ws/repo'},
      apiKeys: {},
    });
    const open = (content, version, line) =>
      openText(win, '/ws/repo/notes.txt', content, version, line);
    // window.monaco is preinstalled (rAF stubbed), so the editor lands
    // on the next microtask: `sleep(0)` is the exact wait everywhere here.
    open('one\ntwo\nthree', '1:13');
    await sleep(0);
    assert.strictEqual(created.length, 1, 'the first reply creates the editor');
    // A double-click's second reply: the same bytes on disk.
    open('one\ntwo\nthree', '1:13', 2);
    await sleep(0);
    assert.strictEqual(created.length, 1, 'the second reply keeps the editor');
    assert.ok(
      created[0].revealed.includes(2),
      'and jumps to the requested line',
    );
    assert.strictEqual(
      win._testApi.openTabs().filter(t => t.isContentTab).length,
      1,
    );
    // The file changed on disk since: a fresh copy replaces the view.
    open('one\ntwo\nthree\nfour', '2:18');
    await sleep(0);
    assert.strictEqual(created.length, 2, 'changed bytes re-render');
    assert.strictEqual(created[1].value, 'one\ntwo\nthree\nfour');
    win.close();
  });

  await test('a reply with the same version stamp but other bytes replaces the view', async () => {
    const {win, created} = makePage();
    send(win, {type: 'configData', config: {work_dir: '/ws'}, apiKeys: {}});
    // The stamp is mtime + size: a same-sized rewrite whose mtime was
    // restored (cp -p, a tool preserving metadata) keeps it.
    openText(win, '/ws/a.txt', 'before', '7:6');
    await sleep(0);
    assert.strictEqual(created.length, 1);
    openText(win, '/ws/a.txt', 'after!', '7:6', 1);
    await sleep(0);
    assert.strictEqual(created.length, 2, 'different bytes re-render');
    assert.strictEqual(created[1].value, 'after!');
    assert.strictEqual(contentViews(win).length, 1, 'still one tab');
    // The same bytes under a new stamp (the file was touched): the
    // editor stays and the tab adopts the stamp, so a save is not
    // refused as a conflict with the touch.
    openText(win, '/ws/a.txt', 'after!', '8:6', 1);
    await sleep(0);
    assert.strictEqual(created.length, 2, 'same bytes keep the editor');
    assert.ok(created[1].revealed.includes(1));
    win.close();
  });

  await test('reopening a file whose Monaco load failed retries the editor', async () => {
    const {win, created, monaco} = makePage({noMonaco: true});
    send(win, {type: 'configData', config: {work_dir: '/ws'}, apiKeys: {}});
    openText(win, '/ws/b.py', 'print(1)\n', '100:8');
    const loader = win.document.head.querySelector(
      'script[src*="vs/loader.js"]',
    );
    assert.ok(loader, 'the CDN loader is requested');
    loader.dispatchEvent(new win.Event('error'));
    await sleep(0);
    const view = contentViews(win)[0];
    assert.ok(
      view.querySelector('.content-code-fallback'),
      'the read-only fallback shows the text',
    );
    assert.strictEqual(created.length, 0);
    // Monaco is reachable again (the CDN came back); opening the same
    // unchanged file must build the editor this time.
    win.monaco = monaco;
    openText(win, '/ws/b.py', 'print(1)\n', '100:8');
    await sleep(0);
    assert.strictEqual(created.length, 1, 'the reopen creates the editor');
    assert.strictEqual(contentViews(win).length, 1);
    assert.ok(!contentViews(win)[0].querySelector('.content-code-fallback'));
    win.close();
  });

  await test('a Markdown file open in a tab keeps its editable preview when it is shown as a report', async () => {
    const {win, posted} = makePage();
    send(win, {type: 'configData', config: {work_dir: '/ws/a'}, apiKeys: {}});
    const file = '/ws/a/reports/test.md';
    const text = '# Title\n\nbody';
    writeReport(win, file, text);
    // The file is opened (editable: it carries a stamp) before the task
    // finishes; task_done then asks the daemon for it as the task's
    // report, and the reply is the same file in the same tab.
    openText(win, file, text, '5:13');
    await sleep(0);
    assert.ok(contentViews(win)[0].querySelector('.content-mode-btn'));
    send(win, {type: 'task_done', success: true});
    answerReport(win, reportRequests(posted)[0], text, {version: '5:13'});
    await sleep(0);
    assert.strictEqual(
      contentViews(win).length,
      1,
      'the report reuses the tab',
    );
    assert.ok(
      contentViews(win)[0].querySelector('iframe.content-html-frame'),
      'the report is the preview of the file',
    );
    assert.ok(
      contentViews(win)[0].querySelector('.content-mode-btn'),
      'the report is the file itself: its Edit source toggle stays',
    );
    // Opening the unchanged file again keeps the editable preview.
    openText(win, file, text, '5:13');
    await sleep(0);
    assert.strictEqual(contentViews(win).length, 1);
    assert.ok(
      contentViews(win)[0].querySelector('.content-mode-btn'),
      'the Edit source toggle is still there',
    );
    win.close();
  });

  await test('Schedule editor: one update per save, across a repeated Enter and the poll; a refusal or a drop releases it; a save while disconnected is refused with a note', () => {
    const {win, posted} = makePage();
    const list = byId(win, 'meta-schedule-list');
    const jobs = [
      {id: 'a', name: 'Digest', schedule: 'every 5m', what: 'x', enabled: true},
    ];
    send(win, {type: 'cronJobs', jobs});
    const editor = () => list.children[0].querySelector('form');
    click(win, list.querySelector('[aria-label="Edit the job"]'));
    editor().elements.schedule.value = 'every 2h';
    posted.length = 0;
    pressEnter(win, editor().elements.schedule);
    pressEnter(win, editor().elements.schedule);
    click(win, saveButton(editor()));
    const updates = ofType(posted, 'cronAction');
    assert.strictEqual(updates.length, 1, 'exactly one update goes out');
    assert.strictEqual(updates[0].action, 'update');
    assert.strictEqual(updates[0].schedule, 'every 2h');
    assert.ok(
      saveButton(editor()).disabled,
      'Save is disabled while the update is in flight',
    );
    // The poll rebuilds the editor: the update is still unanswered.
    send(win, {type: 'cronJobs', jobs});
    assert.strictEqual(editor().elements.schedule.value, 'every 2h');
    assert.ok(saveButton(editor()).disabled, 'still in flight after the poll');
    pressEnter(win, editor().elements.schedule);
    assert.strictEqual(ofType(posted, 'cronAction').length, 1, 'no resend');
    // The refusal re-arms it, the typed values kept.
    send(win, {type: 'cronJobs', jobs, action: 'update', error: 'no'});
    assert.ok(!saveButton(editor()).disabled);
    assert.strictEqual(editor().elements.schedule.value, 'every 2h');
    assert.strictEqual(byId(win, 'meta-schedule-status').textContent, 'no');
    pressEnter(win, editor().elements.schedule);
    assert.strictEqual(ofType(posted, 'cronAction').length, 2);
    assert.ok(saveButton(editor()).disabled);
    // So does a dropped connection (no reply is coming).
    send(win, {type: 'daemonStatus', connected: false});
    assert.ok(!saveButton(editor()).disabled, 'released by the drop');
    // Disconnected: the save is refused on the status line, nothing
    // is sent, the typed values stay.
    pressEnter(win, editor().elements.schedule);
    assert.strictEqual(ofType(posted, 'cronAction').length, 2);
    assert.match(
      byId(win, 'meta-schedule-status').textContent,
      /^Not connected/,
    );
    assert.ok(!saveButton(editor()).disabled);
    // Back: the reconnect's own re-render keeps the draft, Save works.
    send(win, {type: 'daemonStatus', connected: true});
    send(win, {type: 'cronJobs', jobs});
    assert.strictEqual(editor().elements.schedule.value, 'every 2h');
    assert.ok(!saveButton(editor()).disabled);
    pressEnter(win, editor().elements.schedule);
    assert.strictEqual(ofType(posted, 'cronAction').length, 3);
    send(win, {type: 'cronJobs', jobs, action: 'update'});
    assert.strictEqual(editor(), null, 'the acknowledgement closes it');
    win.close();
  });

  await test('Machines: a relabel repaint does not replay a refused removal as the answer to its retry', () => {
    const {win, posted} = makePage();
    const list = byId(win, 'meta-machines-list');
    const machines = [{name: 'gpu', address: 'me@gpu', status: 'reachable'}];
    send(win, {type: 'machines', machines, checkedAt: 1});
    const confirmDelete = () => list.querySelector('.sidebar-confirm-yes');
    posted.length = 0;
    click(win, list.querySelector('.sidebar-item-delete'));
    click(win, confirmDelete());
    // The removal is refused, and the user's second Delete is in flight.
    send(win, {
      type: 'machines',
      machines,
      checkedAt: 2,
      action: 'remove',
      name: 'gpu',
      error: 'busy',
    });
    click(win, confirmDelete());
    assert.strictEqual(ofType(posted, 'machineAction').length, 2);
    assert.ok(confirmDelete().disabled);
    // A history reply relabels the machine: the Machines list repaints
    // from the cached reply, which must not count as a second answer.
    send(win, {
      type: 'history',
      sessions: [],
      offset: 0,
      generation: 1,
      machineLabels: {gpu: 'gpu.local'},
    });
    assert.strictEqual(
      list.querySelector('.sidebar-panel-name').textContent,
      'gpu.local',
      'the list was repainted',
    );
    assert.ok(confirmDelete().disabled, 'the retry is still in flight');
    click(win, confirmDelete());
    assert.strictEqual(
      ofType(posted, 'machineAction').length,
      2,
      'no third removal',
    );
    send(win, {
      type: 'machines',
      machines: [],
      checkedAt: 3,
      action: 'remove',
      name: 'gpu',
    });
    assert.strictEqual(
      list.children.length,
      0,
      "the retry's answer removes the row",
    );
    win.close();
  });

  await test('the remote-URL bar copy button is a wireCopyButton', async () => {
    const {win, copied} = makePage();
    send(win, {
      type: 'remote_url',
      url: 'https://words.trycloudflare.com',
    });
    const btn = win.document.querySelector('.remote-url-copy');
    assert.ok(btn, 'the bar has its copy button');
    // The icons as the DOM serializes them (self-closing tags expand).
    const probe = win.document.createElement('span');
    probe.innerHTML = win.PanelCopy.PANEL_COPY_SVG;
    const copySvg = probe.innerHTML;
    probe.innerHTML = win.PanelCopy.PANEL_CHECK_SVG;
    const checkSvg = probe.innerHTML;
    assert.strictEqual(btn.innerHTML, copySvg);
    assert.strictEqual(btn.getAttribute('aria-label'), 'Copy URL to clipboard');
    const timers = captureTimers(win);
    click(win, btn);
    await sleep(0);
    assert.deepStrictEqual(copied, ['https://words.trycloudflare.com']);
    assert.strictEqual(btn.innerHTML, checkSvg);
    assert.ok(btn.classList.contains('copied'));
    // The 1500 ms revert timer is fired instead of waited for.
    timers.find(t => t.ms === 1500).cb();
    assert.strictEqual(btn.innerHTML, copySvg);
    assert.ok(!btn.classList.contains('copied'));
    win.close();
  });

  report('audit1013_mainjs_kl_lowfindings');
  process.exit(0);
}

main();
