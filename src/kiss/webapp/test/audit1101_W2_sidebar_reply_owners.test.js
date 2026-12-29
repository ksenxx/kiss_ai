// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) regressions for the 2026-11-01 audit of
// media/main.js (W2, lines 7600-15200): a reply, or a menu item left
// open, must act on the form, clipboard, repository and chat it was
// made for, not on whatever is current when it lands.
//
// * F1: the acknowledgment of a Schedule editor's save closes or
//   re-arms the editor instance that sent it.  An editor cancelled with
//   its save in flight and the one saved in its place both await a
//   reply: the first reply answers the first (the daemon echoes the
//   action and the job it named), so a success for the old editor
//   keeps the new one waiting, and the new one's refusal brings its
//   draft back,
// * F2: a `move` reply consumes the Cut it answers only on the machine
//   it ran on: the same path Cut on another machine survives,
// * F3: a Source Control commit menu left open while the sidebar moves
//   to another machine or working directory still acts on the
//   repository it was opened on,
// * F4: a New File reply that lands after a chat switch opens the
//   editor for the chat that created the file, and a closed creator
//   gets no editor at all.
// * Round 2 (F3): a save keeps its owner across machine changes.  The
//   subpanels moved away (which closes the editor) and back before the
//   reply came: the job, edited and saved again, has a second save in
//   flight with the same action and job, and the reply to the first
//   (its late success) must not close the editor of the second -- the
//   second's refusal then brings its draft back.  Saves are keyed by
//   the machine they went to, and a reply for a machine no longer
//   shown retires its save without touching the form on show.

'use strict';

const assert = require('assert');
const {
  WD,
  SHA_A,
  makePage: makeHarnessPage,
  makeRunner,
  send,
  click,
  key,
  byId,
  showApp,
  ofType,
  menuItem,
  all,
  question,
  questionButton,
  questionInput,
  rightClick,
  openExplorer,
  explorerRow,
  openScm,
  runMenuItem,
  pinWorkspace,
} = require('./ui_antipattern_harness');

// The runner closes the pages a test built when it has ended.
const pages = [];
const {test, report} = makeRunner({windows: pages});

function makePage() {
  const page = makeHarnessPage();
  pages.push(page.win);
  return page;
}

function job(id) {
  return {
    id,
    name: 'Job ' + id,
    schedule: 'every 5m',
    what: 'draft ' + id,
    kind: 'prompt',
    enabled: true,
    running: false,
  };
}

function saveBtn(form) {
  return form.querySelector('.sidebar-inline-form-save');
}

function submit(win, form) {
  click(win, saveBtn(form));
}

function cancel(win, form) {
  click(win, form.querySelector('.sidebar-confirm-no'));
}

function rows(win, id) {
  return byId(win, id).querySelectorAll('.sidebar-panel-row');
}

/** Open the editor of the Schedule row at *index* and return its form. */
function editJob(win, index) {
  click(
    win,
    rows(win, 'meta-schedule-list')[index].querySelector('.sidebar-item-edit'),
  );
  return byId(win, 'meta-schedule-list').querySelector('form');
}

/** gpu-box's forwarded `cronJobs` reply listing *jobs*, *fields* on top. */
function gpuJobs(jobs, fields) {
  return Object.assign(
    {
      type: 'cronJobs',
      forwarded: true,
      machine: 'gpu-box',
      jobs,
      action: '',
      error: '',
    },
    fields,
  );
}

/** The `tabs_state` entries of the chats *ids*, all in the workspace. */
function tabsOf(...ids) {
  return ids.map(id => ({tabId: id, chatId: 'chat-' + id, workDir: WD}));
}

function setupMachines(win) {
  send(win, {
    type: 'machines',
    machines: [
      {name: 'local', local: true, status: 'reachable'},
      {name: 'gpu-box', status: 'reachable'},
    ],
  });
}

/** Bind the active tab to gpu-box (the sidebar follows) and answer its listing. */
function bindGpuBox(win, posted, entries) {
  send(win, {
    type: 'tabMachine',
    tabId: win._testApi.getActiveTabId(),
    machine: 'gpu-box',
  });
  send(win, {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: WD,
    recentWorkDirs: [{path: WD, ts: 1}],
    error: '',
  });
  if (entries) {
    const req = ofType(posted, 'listDir')
      .filter(m => m.path === WD && m.machine === 'gpu-box')
      .pop();
    assert.ok(req, 'the Explorer lists gpu-box');
    send(win, {
      type: 'dirListing',
      token: req.token,
      path: WD,
      root: WD,
      entries,
      machine: 'gpu-box',
    });
  }
}

async function main() {
  await test("F1: an earlier job editor's success keeps the newer editor waiting", () => {
    const {win, posted} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    showApp(win, 'schedule');
    const jobs = [job('a'), job('b')];
    send(win, {type: 'cronJobs', jobs});
    const list = byId(win, 'meta-schedule-list');
    click(
      win,
      rows(win, 'meta-schedule-list')[0].querySelector('.sidebar-item-edit'),
    );
    let form = list.querySelector('form');
    form.elements.what.value = 'save A';
    submit(win, form);
    assert.strictEqual(ofType(posted, 'cronAction').pop().jobId, 'a');
    cancel(win, form);
    click(
      win,
      rows(win, 'meta-schedule-list')[1].querySelector('.sidebar-item-edit'),
    );
    form = list.querySelector('form');
    form.elements.what.value = 'save B';
    submit(win, form);
    assert.strictEqual(ofType(posted, 'cronAction').pop().jobId, 'b');
    assert.ok(
      saveBtn(form).disabled,
      "B's Save is disabled while its update is in flight",
    );
    // A's update went through: it says nothing about B.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
    });
    form = list.querySelector('form');
    assert.ok(form, "BUG: A's acknowledgment closed B's editor");
    assert.strictEqual(form.elements.what.value, 'save B');
    assert.ok(saveBtn(form).disabled, 'B still awaits its own reply');
    // B's update was refused: its editor is re-armed with the draft.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'b',
      error: 'B rejected',
    });
    form = list.querySelector('form');
    assert.ok(form, "B's refusal re-opens its editor");
    assert.strictEqual(form.elements.what.value, 'save B', 'with its draft');
    assert.ok(!saveBtn(form).disabled, 'Save works again');
    assert.strictEqual(
      byId(win, 'meta-schedule-status').textContent,
      'B rejected',
    );
    // Its retry closes it.
    submit(win, form);
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'b',
      error: '',
    });
    assert.strictEqual(
      list.querySelector('form'),
      null,
      'its own success closes it',
    );
  });

  await test('F1: the same job saved, cancelled, re-opened and saved again', () => {
    const {win, posted} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    showApp(win, 'schedule');
    const jobs = [job('a')];
    send(win, {type: 'cronJobs', jobs});
    const list = byId(win, 'meta-schedule-list');
    click(
      win,
      rows(win, 'meta-schedule-list')[0].querySelector('.sidebar-item-edit'),
    );
    let form = list.querySelector('form');
    form.elements.what.value = 'first draft';
    submit(win, form);
    cancel(win, form);
    click(
      win,
      rows(win, 'meta-schedule-list')[0].querySelector('.sidebar-item-edit'),
    );
    form = list.querySelector('form');
    form.elements.what.value = 'second draft';
    submit(win, form);
    assert.strictEqual(ofType(posted, 'cronAction').length, 2);
    // The first save's success answers the first form (the daemon
    // answers in the order asked): the second keeps waiting.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
    });
    form = list.querySelector('form');
    assert.ok(
      form,
      "BUG: the first save's success closed the re-opened editor",
    );
    assert.ok(saveBtn(form).disabled);
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: 'nope',
    });
    form = list.querySelector('form');
    assert.ok(form, 'the refusal re-arms the editor');
    assert.strictEqual(form.elements.what.value, 'second draft');
    assert.ok(!saveBtn(form).disabled);
  });

  await test('F1: job update replies arriving out of order answer their own editors', () => {
    const {win, posted} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    showApp(win, 'schedule');
    const jobs = [job('slow'), job('quick')];
    send(win, {type: 'cronJobs', jobs});
    const list = byId(win, 'meta-schedule-list');
    for (const [index, id] of ['slow', 'quick'].entries()) {
      const form = editJob(win, index);
      form.elements.what.value = 'save ' + id;
      submit(win, form);
      if (id === 'slow') cancel(win, form);
    }
    assert.deepStrictEqual(
      ofType(posted, 'cronAction').map(m => m.jobId),
      ['slow', 'quick'],
    );
    // The daemon answers cron actions independently: quick's reply
    // (its success) comes first and closes the editor that sent it.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'quick',
      error: '',
    });
    assert.strictEqual(
      list.querySelector('form'),
      null,
      "quick's success closes its editor",
    );
    // slow's refusal answers an editor that was cancelled: none reopens.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'slow',
      error: 'slow refused',
    });
    assert.strictEqual(
      list.querySelector('form'),
      null,
      'the cancelled editor stays closed',
    );
    assert.strictEqual(
      byId(win, 'meta-schedule-status').textContent,
      'slow refused',
    );
  });

  await test('2026-11-04 W2 F1: a form is locked while its save is in flight', () => {
    const {win, posted} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    showApp(win, 'schedule');
    send(win, {type: 'cronJobs', jobs: [job('a')]});
    const list = byId(win, 'meta-schedule-list');
    click(win, list.querySelector('.sidebar-item-edit'));
    let form = list.querySelector('form');
    form.elements.what.value = 'submitted prompt';
    submit(win, form);
    assert.strictEqual(ofType(posted, 'cronAction').pop().what, 'submitted prompt');
    // Typed into a live field meanwhile, the newer text would never be
    // sent, and the success closing the form would discard it.
    for (const field of form.querySelectorAll('[name]'))
      assert.ok(field.disabled, field.name + ' is locked while saving');
    assert.ok(form.querySelector('.sidebar-confirm-no').disabled === false);
    // The poll's rebuild keeps the form locked; a refusal unlocks it
    // with the submitted values.
    send(win, {type: 'cronJobs', jobs: [job('a')]});
    form = list.querySelector('form');
    assert.ok(form.elements.what.disabled, 'still locked after a poll');
    send(win, {type: 'cronJobs', jobs: [job('a')], action: 'update', jobId: 'a', error: 'refused'});
    form = list.querySelector('form');
    assert.ok(!form.elements.what.disabled, 'a refusal unlocks the fields');
    assert.ok(!saveBtn(form).disabled);
    assert.strictEqual(form.elements.what.value, 'submitted prompt');
    // Sent again, a disconnect unlocks it too: no reply is coming.
    submit(win, form);
    assert.ok(form.elements.what.disabled && saveBtn(form).disabled);
    send(win, {type: 'daemonStatus', connected: false});
    for (const field of form.querySelectorAll('[name]'))
      assert.ok(!field.disabled, 'a disconnect unlocks ' + field.name);
    assert.ok(!saveBtn(form).disabled);
  });

  await test("F1: a save in flight at a machine change is not answered by the next machine's reply", () => {
    const {win, posted} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    setupMachines(win);
    showApp(win, 'schedule');
    send(win, {type: 'cronJobs', jobs: [job('a')]});
    const list = byId(win, 'meta-schedule-list');
    let form = editJob(win, 0);
    form.elements.what.value = 'home draft';
    submit(win, form);
    assert.ok(saveBtn(form).disabled);
    // The subpanels move to gpu-box, which has a job of the same id:
    // the update in flight went to this daemon, and the editor of this
    // daemon's job is closed.
    bindGpuBox(win, posted, null);
    send(win, gpuJobs([job('a')]));
    assert.strictEqual(
      list.querySelector('form'),
      null,
      'the editor closed with the move',
    );
    form = editJob(win, 0);
    assert.ok(!saveBtn(form).disabled, "gpu-box's editor is not saving");
    form.elements.what.value = 'gpu draft';
    submit(win, form);
    const sent = ofType(posted, 'cronAction').pop();
    assert.strictEqual(sent.machine, 'gpu-box');
    // gpu-box's own reply closes the editor (the save in flight to
    // this daemon must not have been matched instead).
    send(win, gpuJobs([job('a')], {action: 'update', jobId: 'a'}));
    assert.strictEqual(
      list.querySelector('form'),
      null,
      "gpu-box's success closes the editor",
    );
  });

  await test('F3 (round 2): an update saved, left for another machine, returned to and saved again keeps both owners', () => {
    const {win, posted} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    setupMachines(win);
    showApp(win, 'schedule');
    const jobs = [job('a')];
    send(win, {type: 'cronJobs', jobs});
    const list = byId(win, 'meta-schedule-list');
    let form = editJob(win, 0);
    form.elements.what.value = 'old draft';
    submit(win, form);
    assert.strictEqual(ofType(posted, 'cronAction').length, 1);
    const id = win._testApi.getActiveTabId();
    // Away to gpu-box (its jobs answer) and back to this daemon
    // before the update was answered.
    bindGpuBox(win, posted, null);
    send(win, gpuJobs([]));
    send(win, {type: 'tabMachine', tabId: id, machine: ''});
    send(win, {type: 'cronJobs', jobs, action: '', error: ''});
    assert.strictEqual(
      list.querySelector('form'),
      null,
      'the editor closed with the move',
    );
    // The job is edited and saved again.
    form = editJob(win, 0);
    assert.ok(!saveBtn(form).disabled, 'Save works');
    form.elements.what.value = 'new draft';
    submit(win, form);
    const sent = ofType(posted, 'cronAction');
    assert.strictEqual(sent.length, 2);
    assert.strictEqual(sent[1].what, 'new draft');
    assert.ok(saveBtn(form).disabled);
    // The first update's late success answers the first editor, not
    // this one.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
    });
    form = list.querySelector('form');
    assert.ok(form, "BUG: the old reply closed the new save's editor");
    assert.ok(saveBtn(form).disabled, 'still awaiting its own reply');
    // The second update's refusal brings its draft back.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: 'new draft refused',
    });
    form = list.querySelector('form');
    assert.ok(form, 'the refused draft is back');
    assert.strictEqual(form.elements.what.value, 'new draft');
    assert.ok(!saveBtn(form).disabled, 'for a fix');
    assert.strictEqual(
      byId(win, 'meta-schedule-status').textContent,
      'new draft refused',
    );
  });

  await test('F3 (round 2): a job update answered while its machine is not shown settles its own save only', () => {
    const {win, posted} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    setupMachines(win);
    showApp(win, 'schedule');
    const jobs = [job('a')];
    send(win, {type: 'cronJobs', jobs});
    const list = byId(win, 'meta-schedule-list');
    let form = editJob(win, 0);
    form.elements.what.value = 'w';
    submit(win, form);
    const id = win._testApi.getActiveTabId();
    bindGpuBox(win, posted, null);
    send(win, gpuJobs([job('g')]));
    // This daemon's reply lands while gpu-box is shown: not painted,
    // but its save is answered.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
    });
    assert.deepStrictEqual(
      Array.from(list.querySelectorAll('.sidebar-panel-name'), n => n.textContent),
      ['Job g'],
      "gpu-box's jobs stay on show",
    );
    // Back on this daemon the job is edited and saved again: only
    // this second update is awaited, so its reply closes the editor.
    send(win, {type: 'tabMachine', tabId: id, machine: ''});
    send(win, {type: 'cronJobs', jobs, action: '', error: ''});
    form = editJob(win, 0);
    submit(win, form);
    assert.strictEqual(ofType(posted, 'cronAction').length, 2);
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
    });
    assert.strictEqual(
      list.querySelector('form'),
      null,
      'the second update closes its editor',
    );
  });

  await test('F1: a disconnect releases the pending saves', () => {
    const {win} = makePage();
    send(win, {type: 'daemonStatus', connected: true});
    showApp(win, 'schedule');
    const jobs = [job('a')];
    send(win, {type: 'cronJobs', jobs});
    const list = byId(win, 'meta-schedule-list');
    const form = editJob(win, 0);
    form.elements.what.value = 'w';
    submit(win, form);
    assert.ok(saveBtn(form).disabled);
    send(win, {type: 'daemonStatus', connected: false});
    assert.ok(!saveBtn(form).disabled, 'Save works again while away');
    send(win, {type: 'daemonStatus', connected: true});
    submit(win, form);
    // Only the second update is awaited: the first's reply never came.
    send(win, {
      type: 'cronJobs',
      jobs,
      action: 'update',
      jobId: 'a',
      error: '',
    });
    assert.strictEqual(
      list.querySelector('form'),
      null,
      'the re-sent update closes it',
    );
  });

  await test('F2: a move reply spends the Cut of its own machine only', () => {
    const {win, posted} = makePage();
    setupMachines(win);
    const entries = [
      {name: 'a.txt', path: WD + '/a.txt', isDir: false},
      {name: 'dest', path: WD + '/dest', isDir: true},
    ];
    openExplorer(win, posted, entries);
    runMenuItem(win, explorerRow(win, WD + '/a.txt'), 'Cut');
    runMenuItem(win, explorerRow(win, WD + '/dest'), 'Paste');
    const move = ofType(posted, 'fsAction').pop();
    assert.strictEqual(move.action, 'move');
    assert.strictEqual(
      move.machine,
      undefined,
      'the move runs on this machine',
    );
    // Before its reply the tree shows gpu-box, whose a.txt is Cut.
    bindGpuBox(win, posted, entries);
    runMenuItem(win, explorerRow(win, WD + '/a.txt'), 'Cut');
    rightClick(win, explorerRow(win, WD + '/dest'));
    assert.ok(!menuItem(win, 'Paste').classList.contains('disabled'));
    send(win, {
      type: 'fsResult',
      token: move.token,
      path: WD + '/dest/a.txt',
      action: 'move',
      ok: true,
    });
    rightClick(win, explorerRow(win, WD + '/dest'));
    assert.ok(
      !menuItem(win, 'Paste').classList.contains('disabled'),
      "BUG: this machine's move reply cleared the Cut of the same path on gpu-box",
    );
    click(win, menuItem(win, 'Paste'));
    const paste = ofType(posted, 'fsAction').pop();
    assert.strictEqual(paste.action, 'move');
    assert.strictEqual(
      paste.machine,
      'gpu-box',
      'the Paste moves the gpu-box entry',
    );
  });

  await test('F3: a commit menu left open acts on the machine it was opened on', () => {
    const {win, posted} = makePage();
    setupMachines(win);
    const row = openScm(win, posted);
    rightClick(win, row);
    bindGpuBox(win, posted, null);
    click(win, menuItem(win, 'Checkout (Detached)'));
    const req = ofType(posted, 'gitAction').pop();
    assert.strictEqual(req.sha, SHA_A);
    assert.strictEqual(
      req.machine,
      undefined,
      'BUG: the local commit was checked out on gpu-box',
    );
    assert.strictEqual(req.workDir, WD);
  });

  await test('F3: a commit menu left open acts on the repository it was opened on', () => {
    const {win, posted} = makePage();
    const row = openScm(win, posted);
    rightClick(win, row);
    pinWorkspace(win, '/ws/other');
    click(win, menuItem(win, 'Cherry Pick'));
    const req = ofType(posted, 'gitAction').pop();
    assert.strictEqual(req.sha, SHA_A);
    assert.strictEqual(
      req.workDir,
      WD,
      'BUG: the cherry-pick went to the new working directory',
    );
  });

  await test("F3: a commit menu's prompt picked after the move is not asked, so no branch goes to the new working directory", () => {
    // The question would have to be asked under a commit of a graph that
    // is about to show another repository: a notice says why it is not.
    // (Asked before the move it is under its commit, and its branch goes
    // to the commit's repository: ui_antipattern_review_fixes R1-1.)
    const {win, posted} = makePage();
    const row = openScm(win, posted);
    rightClick(win, row);
    pinWorkspace(win, '/ws/other');
    click(win, menuItem(win, 'Create Branch...'));
    assert.strictEqual(question(win, 'git-create-branch'), null, 'not asked');
    assert.strictEqual(all(win, '.inline-question').length, 0);
    const notices = all(win, '.kiss-notification');
    assert.strictEqual(notices.length, 1, 'a notice says why');
    assert.strictEqual(
      notices[0].querySelector('.kiss-notification-message').textContent,
      'Source Control no longer shows the repository of commit ' +
        SHA_A.slice(0, 7) +
        '.',
    );
    assert.strictEqual(
      ofType(posted, 'gitAction').length,
      0,
      'BUG: a branch was created without a name being asked for',
    );
  });

  await test('F4: a late New File reply opens the editor for the chat that made it', () => {
    const {win, posted} = makePage();
    openExplorer(win, posted, []);
    const owner = win._testApi.getActiveTabId();
    runMenuItem(win, explorerRow(win, WD), 'New File...');
    const input = win.document.querySelector('input.explorer-input');
    input.value = 'late.txt';
    key(win, input, 'Enter');
    const req = ofType(posted, 'fsAction').pop();
    assert.strictEqual(req.tabId, owner);
    win._testApi.createNewTab();
    const current = win._testApi.getActiveTabId();
    assert.notStrictEqual(current, owner);
    send(win, {
      type: 'fsResult',
      token: req.token,
      tabId: owner,
      action: 'newFile',
      path: WD + '/late.txt',
      ok: true,
    });
    const open = ofType(posted, 'openFile').pop();
    assert.ok(open, 'the new file is opened');
    assert.strictEqual(
      open.tabId,
      owner,
      'BUG: the editor was asked for the current chat',
    );
    assert.strictEqual(
      open.background,
      true,
      'without leaving the current chat',
    );
  });

  await test('F4: a closed creator gets no editor', () => {
    const {win, posted} = makePage();
    openExplorer(win, posted, []);
    const owner = win._testApi.getActiveTabId();
    runMenuItem(win, explorerRow(win, WD), 'New File...');
    const input = win.document.querySelector('input.explorer-input');
    input.value = 'closed-owner.txt';
    key(win, input, 'Enter');
    const req = ofType(posted, 'fsAction').pop();
    win._testApi.createNewTab();
    const current = win._testApi.getActiveTabId();
    send(win, {
      type: 'tabs_state',
      tabs: [{tabId: current, chatId: 'chat-b', workDir: WD, title: 'B'}],
    });
    assert.ok(
      !win._testApi.openTabs().some(t => t.id === owner),
      'A is closed',
    );
    const before = ofType(posted, 'openFile').length;
    send(win, {
      type: 'fsResult',
      token: req.token,
      tabId: owner,
      action: 'newFile',
      path: WD + '/closed-owner.txt',
      ok: true,
    });
    assert.strictEqual(
      ofType(posted, 'openFile').length,
      before,
      'BUG: a closed chat opened an editor',
    );
  });

  await test('F4: a New File reply for the chat on screen opens the editor there', () => {
    const {win, posted} = makePage();
    openExplorer(win, posted, []);
    const owner = win._testApi.getActiveTabId();
    runMenuItem(win, explorerRow(win, WD), 'New File...');
    const input = win.document.querySelector('input.explorer-input');
    input.value = 'now.txt';
    key(win, input, 'Enter');
    const req = ofType(posted, 'fsAction').pop();
    send(win, {
      type: 'fsResult',
      token: req.token,
      tabId: owner,
      action: 'newFile',
      path: WD + '/now.txt',
      ok: true,
    });
    const open = ofType(posted, 'openFile').pop();
    assert.strictEqual(open.tabId, owner);
    assert.strictEqual(
      open.background,
      undefined,
      'a foreground open, as before',
    );
  });

  await test('F5: a deferred Explorer action belongs to the chat its menu was opened in', () => {
    // Find in Folder (a prompt), New File (an inline input) and Delete
    // (a confirmation) send their request after the user answers; a
    // chat switch in between must not re-own the request.
    const {win, posted} = makePage();
    openExplorer(win, posted, [
      {name: 'src', path: WD + '/src', isDir: true},
      {name: 'foo.py', path: WD + '/foo.py', isDir: false},
    ]);
    const owner = win._testApi.getActiveTabId();
    runMenuItem(win, explorerRow(win, WD + '/src'), 'Find in Folder...');
    const findQuestion = question(win, 'find-in-folder');
    assert.strictEqual(
      findQuestion.parentNode,
      explorerRow(win, WD + '/src'),
      "Find in Folder asks in the folder's row",
    );
    const find = questionInput(findQuestion);
    runMenuItem(win, explorerRow(win, WD), 'New File...');
    const newFile = win.document.querySelector(
      'input.explorer-input:not(.inline-question-input)',
    );
    runMenuItem(win, explorerRow(win, WD + '/foo.py'), 'Delete');
    const deleteQuestion = question(win, 'fs-delete');
    assert.strictEqual(
      deleteQuestion.parentNode,
      explorerRow(win, WD + '/foo.py'),
      "Delete asks in the file's row",
    );
    assert.strictEqual(all(win, '.kiss-notification').length, 0);
    const del = questionButton(deleteQuestion, 'Delete');
    win._testApi.createNewTab();
    const current = win._testApi.getActiveTabId();
    assert.notStrictEqual(current, owner);
    find.value = 'TODO';
    key(win, find, 'Enter');
    newFile.value = 'later.txt';
    key(win, newFile, 'Enter');
    click(win, del);
    const sent = ofType(posted, 'fsAction');
    assert.deepStrictEqual(
      sent.map(m => m.action),
      ['findInFolder', 'newFile', 'delete'],
    );
    for (const req of sent) {
      assert.strictEqual(
        req.tabId,
        owner,
        'BUG: ' + req.action + ' was sent as the chat active at submit time',
      );
    }
    // The search result opens for the owner (in the background).
    send(win, {
      type: 'fsResult',
      token: sent[0].token,
      tabId: sent[0].tabId,
      action: 'findInFolder',
      text: 'foo.py:1: TODO',
      count: 1,
    });
    const result = win._testApi
      .openTabs()
      .find(t => t.isContentTab && t.title === 'Search: TODO');
    assert.ok(result, 'the search result tab opened');
    assert.strictEqual(result.rootId, owner, 'in the owning chat');
    assert.strictEqual(win._testApi.getActiveTabId(), current);
  });

  await test('F6: a result landing after a chat switch opens in the background', () => {
    // Stacked layout: a search asked in chat A whose reply lands once
    // chat B is on screen opens its tab in A's group without taking the
    // screen from B (as a file of a background task does); the same
    // reply with A still on screen shows it, and so does one asked for
    // on A's result while that is on screen, whichever chat it was
    // reached from.
    const page = makeHarnessPage({narrow: true});
    pages.push(page.win);
    const {win, posted} = page;
    // The Explorer is open in the side panel, a drawer here, and a row
    // of a closed drawer is out of reach (inert): it asks nothing.
    const openDrawer = () => {
      if (!byId(win, 'meta-panel').classList.contains('open'))
        click(win, byId(win, 'meta-drawer-btn'));
    };
    const owner = win._testApi.getActiveTabId();
    openExplorer(win, posted, [{name: 'src', path: WD + '/src', isDir: true}]);
    assert.strictEqual(
      win._testApi.getActiveTabId(),
      owner,
      'the Explorer opens beside the chat, in no tab',
    );
    const search = (query = 'TODO') => {
      openDrawer();
      runMenuItem(win, explorerRow(win, WD + '/src'), 'Find in Folder...');
      const input = questionInput(question(win, 'find-in-folder'));
      input.value = query;
      key(win, input, 'Enter');
      return ofType(posted, 'fsAction').pop();
    };
    const reply = req =>
      send(win, {
        type: 'fsResult',
        token: req.token,
        tabId: req.tabId,
        action: 'findInFolder',
        text: 'src/a.py:1: TODO',
        count: 1,
      });
    const late = search();
    win._testApi.createNewTab();
    const current = win._testApi.getActiveTabId();
    reply(late);
    const result = win._testApi
      .openTabs()
      .find(t => t.isContentTab && t.title === 'Search: TODO');
    assert.ok(result, 'the result tab opened');
    assert.strictEqual(result.rootId, owner, "in A's group");
    assert.strictEqual(
      win._testApi.getActiveTabId(),
      current,
      "BUG: chat A's late result took the screen from chat B",
    );
    win._testApi.switchToTab(owner);
    reply(search());
    assert.strictEqual(
      win._testApi.getActiveTabId(),
      result.id,
      'a result for the chat on screen shows',
    );
    win._testApi.switchToTab(current);
    win._testApi.switchToTab(result.id);
    reply(search('FIXME'));
    const shown = win._testApi
      .openTabs()
      .find(t => t.id === win._testApi.getActiveTabId());
    assert.strictEqual(
      shown.title,
      'Search: FIXME',
      "a result asked for on A's result, reached from chat B, shows",
    );
  });

  // Audit 2026-11-11 (W1): F4's rule for every result a sidebar reply
  // opens.  A commit's patch or a file's diff asked for by a chat that
  // closed (here: on another surface) before the reply came opens no
  // tab: it used to open one owned by a tab that no longer exists.
  await test('a result whose chat closed opens no tab', () => {
    const replies = [
      {text: 'patch content'},
      {mode: 'diff', path: 'a.txt', original: 'old', modified: 'new'},
    ];
    for (const reply of replies) {
      const {win, posted} = makePage();
      send(win, {type: 'daemonStatus', connected: true});
      win._testApi.endLaunch();
      send(win, {type: 'tabs_state', tabs: tabsOf('a1', 'b1')});
      win._testApi.switchToTab('a1');
      runMenuItem(win, openScm(win, posted), 'Open Changes');
      const req = ofType(posted, 'gitShow').pop();
      assert.strictEqual(req.tabId, 'a1', 'setup: chat A asked');
      send(win, {type: 'tabs_state', tabs: tabsOf('b1')});
      assert.ok(
        !win._testApi.openTabs().some(t => t.id === 'a1'),
        'A is closed',
      );
      send(
        win,
        Object.assign(
          {
            type: 'gitShow',
            token: req.token,
            tabId: req.tabId,
            repo: WD,
            sha: req.sha,
          },
          reply,
        ),
      );
      assert.strictEqual(
        win._testApi.openTabs().filter(t => t.isContentTab).length,
        0,
        'BUG: a closed chat opened a result tab (' +
          (reply.mode || 'patch') +
          ')',
      );
    }
  });

  // Audit 2026-11-11 (W1): a file menu left open while another chat
  // takes the screen (a tab activated or closed from another surface
  // does not dismiss it) opens its file for the chat it was opened in,
  // as the menu's New File and Compare items already did; an owner
  // closed meanwhile opens nothing.  The three items used to open the
  // file for whichever chat was on screen at the click.  The keyboard
  // stays in the menu meanwhile: the composer used to take the focus,
  // so Enter submitted its draft instead of running the menu's item.
  await test('a file menu left open opens for the chat it was opened in', () => {
    const twoChats = () => {
      const page = makePage();
      send(page.win, {type: 'daemonStatus', connected: true});
      page.win._testApi.endLaunch();
      send(page.win, {type: 'tabs_state', tabs: tabsOf('a1', 'b1')});
      page.win._testApi.switchToTab('a1');
      return page;
    };
    const change = {path: 'f1.py', status: 'M', group: 'changes'};
    // Each opener leaves one menu item ready to be clicked on chat A.
    const openers = {
      'Explorer file': (win, posted) => {
        openExplorer(win, posted, [{name: 'a.txt'}]);
        rightClick(win, explorerRow(win, WD + '/a.txt'));
        return menuItem(win, 'Open to the Side');
      },
      'Explorer selection': (win, posted) => {
        openExplorer(win, posted, [{name: 'a.txt'}, {name: 'b.txt'}]);
        for (const name of ['a.txt', 'b.txt'])
          explorerRow(win, WD + '/' + name).dispatchEvent(
            new win.MouseEvent('click', {bubbles: true, ctrlKey: true}),
          );
        rightClick(win, explorerRow(win, WD + '/a.txt'));
        return menuItem(win, 'Open to the Side');
      },
      'Source Control file': (win, posted) => {
        openScm(win, posted);
        send(win, {
          type: 'gitStatus',
          token: ofType(posted, 'gitStatus').pop().token,
          workDir: WD,
          repo: WD,
          branch: 'main',
          changes: [change],
          worktrees: [
            {
              path: WD,
              name: 'repo',
              head: SHA_A,
              branch: 'main',
              detached: false,
              current: true,
              changes: [change],
            },
          ],
        });
        rightClick(
          win,
          win.document.querySelector(
            '.scm-row[data-scm-path="' + WD + '/f1.py"]',
          ),
        );
        return menuItem(win, 'Open File');
      },
    };
    const menuOpen = win => !byId(win, 'sidebar-context-menu').hidden;
    const menuHasKeys = win =>
      byId(win, 'sidebar-context-menu').contains(win.document.activeElement);
    for (const [name, open] of Object.entries(openers)) {
      // Another chat takes the screen; the owner stays open.
      let {win, posted} = twoChats();
      let item = open(win, posted);
      assert.ok(item, name + ': setup: the item is offered');
      let before = ofType(posted, 'openFile').length;
      win._testApi.switchToTab('b1');
      assert.ok(menuOpen(win), name + ': setup: the menu stayed open');
      assert.ok(menuHasKeys(win), name + ': BUG: the composer took the keys');
      click(win, item);
      const owners = ofType(posted, 'openFile')
        .slice(before)
        .map(m => m.tabId);
      assert.ok(owners.length > 0, name + ': the file is asked for');
      assert.ok(
        owners.every(id => id === 'a1'),
        name + ': BUG: the file was opened for the chat on screen: ' + owners,
      );

      // The owner closed on another surface: nothing opens.
      ({win, posted} = twoChats());
      item = open(win, posted);
      before = ofType(posted, 'openFile').length;
      send(win, {type: 'tabs_state', tabs: tabsOf('b1')});
      assert.ok(menuOpen(win), name + ': setup: the menu stayed open');
      assert.ok(menuHasKeys(win), name + ': BUG: the composer took the keys');
      click(win, item);
      assert.strictEqual(
        ofType(posted, 'openFile').length,
        before,
        name + ': BUG: a closed chat opened a file',
      );
    }
  });

  report('audit1101_W2_sidebar_reply_owners');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
