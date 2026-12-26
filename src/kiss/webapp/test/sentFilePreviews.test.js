// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// A message sent with files shows them in the user's own panel.  The
// daemon names them on the event that echoes the message: `images`
// (pictures with their bytes; a replay sends a handle, fetched with
// `getReplayImage` once the picture is shown) and `files` (name and
// type of any other file).  A message typed into a running task has
// them on its `prompt` echo and shows them in its Message panel; a new
// task has them on an `attachments` event (the tab that started it
// gets it twice: at once, and when the task is recorded) and shows
// them in the Task panel that heads its transcript: live, in a hidden
// tab, replayed, loaded in pieces, spliced in as a neighbour, exported.

const assert = require('assert');
const harness = require('./simplify2_harness');
const {send, click, ofType, lastMsg, PNG_B64} = harness;
const {paste, typeAndEnter, settle} = require('./attachment_helpers');
const {shareWithTasks} = require('./share_helpers');

const TASK = 'task-7';
const PNG = {path: 'shot.png', mime: 'image/png', b64: PNG_B64};
const GIF = {path: 'anim.gif', mime: 'image/gif', b64: 'R0lGODlhAQABAAAAACw='};
const PDF = {name: 'spec.pdf', mime: 'application/pdf'};
const TXT = {name: 'notes.txt', mime: 'text/plain'};

/** The data: URL the page gives the embedded picture *im*. */
function dataUrl(im) {
  return 'data:' + im.mime + ';base64,' + im.b64;
}

/** The handle a replay of *taskId* sends in place of the picture *im*. */
function lazy(im, index, taskId) {
  return {path: im.path, mime: im.mime, lazy: {taskId: taskId || TASK, index}};
}

/** A task's `attachments` event: a screenshot and a PDF, or *fields*. */
function attachments(fields) {
  const sent = {type: 'attachments', images: [PNG], files: [PDF]};
  return Object.assign(sent, fields);
}

/** The echo of a message typed into a running task, with *fields*. */
function steerEcho(text, fields) {
  return Object.assign({type: 'prompt', steer: true, text}, fields);
}

/** A line of command output: the plainest event of a transcript. */
function output(fields) {
  return Object.assign({type: 'system_output', text: 'working\n'}, fields);
}

/**
 * The events of TASK, sent with *shot* and a PDF, into which a message
 * was typed with *anim*: the pictures themselves, or a replay's handles.
 */
function taskEvents(shot, anim) {
  return [
    attachments({images: [shot]}),
    {type: 'prompt', text: 'Read the spec'},
    steerEcho('and this one', {promptIds: ['p-1'], images: [anim]}),
    output(),
  ];
}

/**
 * Before the page's scripts: IntersectionObservers, put in *observers*,
 * that record what they watch and see nothing by themselves (a test
 * says when a picture is shown).
 */
function recordObservers(win, observers) {
  harness.stubRaf(win);
  win.IntersectionObserver = class {
    constructor(callback, options) {
      Object.assign(this, {callback, options, targets: new Set()});
      observers.push(this);
    }
    observe(el) {
      this.targets.add(el);
    }
    unobserve(el) {
      this.targets.delete(el);
    }
    disconnect() {
      this.targets.clear();
    }
  };
}

/**
 * A chat page with synchronous frames, its main.js named for the
 * coverage gate (sentFilePreviews.coverage.js).  `errors` collects
 * whatever the page throws.
 */
function openPage(beforeScripts) {
  const page = harness.makePage({
    beforeScripts: beforeScripts || harness.stubRaf,
    sourceUrl: 'sentfiles-main.js',
  });
  page.errors = [];
  page.win.addEventListener('error', e => page.errors.push(e.message));
  page.tabId = harness.readyTabId(page.posted);
  page.O = harness.output(page.win);
  return page;
}

/** End a scenario: the page threw nothing while it ran. */
function pass(page, what) {
  assert.deepStrictEqual(page.errors, [], 'the page threw');
  page.win.close();
  console.log('  ok - ' + what);
}

/** The daemon announces the task *text* to the tab that submitted it. */
function announceTask(win, tabId, text) {
  send(win, {type: 'setTaskText', text, tabId});
  send(win, {type: 'clear', tabId});
}

/** What that tab gets next, before the task has a row. */
function startTask(win, tabId, text) {
  const early = {tabId, taskId: '', early: true};
  send(win, {type: 'status', running: true, tabId});
  send(win, Object.assign({type: 'system_prompt', text: 'sys'}, early));
  send(win, Object.assign({type: 'prompt', text}, early));
}

/**
 * A tab submits *text*: the announcement, the `attachments` event
 * *sent* of a task sent with files, and the start of the task.
 */
function submitTask(win, tabId, text, sent) {
  announceTask(win, tabId, text);
  if (sent) send(win, Object.assign({tabId}, sent));
  startTask(win, tabId, text);
}

/** The daemon's replay of TASK into *tabId*. */
function replay(win, tabId, events) {
  const task = {chat_id: 'chat-1', task_id: TASK, task: 'Read the spec'};
  send(win, Object.assign({type: 'task_events', tabId, events}, task));
}

/** A page that shows TASK, still running, after a reload. */
function reloadedPage(beforeScripts) {
  const page = openPage(beforeScripts);
  send(page.win, {type: 'status', running: true, tabId: page.tabId});
  replay(page.win, page.tabId, taskEvents(lazy(PNG, 0), lazy(GIF, 1)));
  return page;
}

function blocks(root) {
  return Array.from(root.querySelectorAll('.sent-files'));
}

/** The Task panel that heads the transcript or exported section *root*. */
function taskPanel(root) {
  return root.querySelector(':scope > .ev.task-panel');
}

function messages(root) {
  return Array.from(root.querySelectorAll('.ev.user-msg'));
}

function buttons(panel) {
  const all = panel.querySelectorAll('.steer-actions button');
  return Array.from(all).map(b => b.textContent);
}

/**
 * What *panel* shows of the files it was sent with: one block right
 * under the panel's text, holding the pictures (`imgs`, their captions
 * `caps`) and one chip per other file (`chips`, the labels).  A chip
 * is the document icon and a name, without the composer's remove cross.
 */
function sentFiles(panel) {
  const block = panel.querySelector(':scope > .sent-files');
  assert.ok(block, 'the panel shows the files it was sent with');
  assert.strictEqual(blocks(panel).length, 1, 'the files are shown once');
  assert.strictEqual(
    block.previousElementSibling,
    panel.querySelector(':scope > .task-panel-text'),
    'the files sit right under the text',
  );
  const chips = Array.from(block.querySelectorAll(':scope > .file-chip'));
  for (const chip of chips) {
    assert.strictEqual(chip.children.length, 2, 'an icon and a name');
    assert.ok(chip.firstElementChild.matches('span.fc-icon'));
    assert.strictEqual(chip.firstElementChild.textContent, '\u{1F4C4}');
    assert.strictEqual(chip.querySelector('.fc-rm'), null, 'no remove cross');
  }
  const imgs = ':scope > .tr-images > .tr-img-box > img.tr-img';
  const caps = block.querySelectorAll('.tr-img-box > .tr-img-cap');
  return {
    imgs: Array.from(block.querySelectorAll(imgs)),
    caps: Array.from(caps).map(cap => cap.textContent),
    chips: chips.map(chip => chip.lastElementChild.textContent),
  };
}

/**
 * Assert that *panel* shows the screenshot, as *src* (null: not
 * fetched yet), and the PDF's chip.  Returns the picture.
 */
function assertShotAndPdf(panel, src) {
  const {imgs, caps, chips} = sentFiles(panel);
  assert.strictEqual(imgs.length, 1, 'one picture');
  assert.strictEqual(imgs[0].getAttribute('src'), src);
  assert.deepStrictEqual(caps, ['shot.png']);
  assert.deepStrictEqual(chips, ['spec.pdf']);
  return imgs[0];
}

/** The replay handle of a picture still to be fetched: `<task id>#<index>`. */
function handleOf(img) {
  assert.strictEqual(img.className, 'tr-img tr-img-lazy');
  return img.dataset.replayTask + '#' + img.dataset.replayIndex;
}

/** Scroll past the top: the daemon answers with the task above. */
function loadTaskAbove(page, taskId, events) {
  const {win, posted, tabId, O} = page;
  O.scrollTop = 0;
  harness.wheel(win, O, -50, 10);
  const asked = harness.getAdjacent(posted).pop();
  assert.ok(asked, 'the overscroll asks for the task above');
  const task = {task: 'Task ' + taskId, task_id: taskId, events};
  const where = {tabId, direction: 'prev', adjacent_to: asked.taskId};
  send(win, Object.assign({type: 'adjacent_task_events'}, where, task));
  const above = O.querySelector(`.adjacent-task[data-task-id="${taskId}"]`);
  assert.ok(above, 'the task above is on the page');
  return above;
}

/**
 * The page "Save chat" writes when the daemon lists *tasks*, as a
 * fragment.  The daemon's answer that it stored the page ends the
 * export, so the chat may be saved again.
 */
function savedPage(page, tasks) {
  const exported = shareWithTasks(page, tasks);
  assert.ok(exported, 'the chat is exported');
  const stored = {ok: true, path: '/tmp/chat.html', tabId: exported.tabId};
  send(page.win, Object.assign({type: 'share_done'}, stored));
  const saved = page.win.document.createElement('template');
  saved.innerHTML = exported.html;
  return saved.content;
}

// (a1) The tab that starts a task gets the files with the task's
// announcement and again when the task is recorded: its Task panel
// shows them once.
function testA1NewTaskShowsItsFilesOnce() {
  const page = openPage();
  const {win, tabId, O} = page;
  announceTask(win, tabId, 'Read the spec');
  const panels = Array.from(O.children);
  assert.deepStrictEqual(blocks(O), [], 'no file is named yet');

  send(win, attachments({tabId}));
  assert.deepStrictEqual(Array.from(O.children), panels, 'no panel is added');
  startTask(win, tabId, 'Read the spec');
  const panel = taskPanel(O);
  assert.strictEqual(panel, O.querySelector('.ev'), 'it heads the transcript');
  const img = assertShotAndPdf(panel, dataUrl(PNG));
  click(win, img);
  assert.ok(img.classList.contains('tr-img-full'), 'a click enlarges it');
  click(win, img);
  assert.ok(!img.classList.contains('tr-img-full'), 'a second one shrinks it');
  click(win, img);

  // The recorded event is the first of the task's that names its id.
  const shown = O.innerHTML;
  send(win, attachments({tabId, taskId: TASK}));
  assert.strictEqual(O.innerHTML, shown, 'the recorded event changes nothing');
  send(win, {type: 'system_prompt', text: 'sys', tabId, taskId: TASK});
  send(win, {type: 'prompt', text: 'Read the spec', tabId, taskId: TASK});
  send(win, output({tabId, taskId: TASK}));
  assert.ok(O.textContent.includes('working'), 'the task streams on');
  assert.strictEqual(assertShotAndPdf(taskPanel(O), dataUrl(PNG)), img);
  assert.ok(img.classList.contains('tr-img-full'), 'as the user left it');
  assert.strictEqual(blocks(O).length, 1, 'only the Task panel shows files');
  pass(page, '(a1) a new task shows its files once, in its Task panel');
}

// (a2) The same events fill the Task panel of a tab that is not on
// screen; here the recorded event follows the first that name the task.
function testA2HiddenTabShowsItsFilesWhenOpened() {
  const page = openPage();
  const {win, O} = page;
  const tabId = harness.twoTabs(win).first;
  submitTask(win, tabId, 'Read the spec', attachments());
  send(win, {type: 'system_prompt', text: 'sys', tabId, taskId: TASK});
  send(win, {type: 'prompt', text: 'Read the spec', tabId, taskId: TASK});
  send(win, attachments({tabId, taskId: TASK}));
  assert.deepStrictEqual(blocks(win.document), [], 'not the tab on screen');
  harness.clickTab(win, tabId);
  assertShotAndPdf(taskPanel(O), dataUrl(PNG));
  assert.strictEqual(blocks(O).length, 1, 'only the Task panel shows files');
  pass(page, '(a2) a hidden tab shows its files once it is on screen');
}

// (a3) A page that only follows the task gets the recorded event alone.
function testA3ViewerShowsTheRecordedFiles() {
  const page = openPage();
  const {win, tabId, O} = page;
  send(win, {type: 'setTaskText', text: 'Read the spec', tabId});
  send(win, {type: 'clear', chat_id: 'chat-1', tabId});
  send(win, {type: 'status', running: true, tabId});
  send(win, attachments({tabId, taskId: TASK}));
  send(win, output({tabId, taskId: TASK}));
  assert.ok(O.textContent.includes('working'), 'the task streams on');
  assertShotAndPdf(taskPanel(O), dataUrl(PNG));
  assert.strictEqual(blocks(O).length, 1, 'only the Task panel shows files');
  pass(page, '(a3) a viewer shows the files of the recorded event');
}

// (a4) A screenshot pasted into the composer and a file attached
// through "…" > Attach files, for a message to the running task: the
// page sends them, and the daemon's echo shows them.
async function testA4MessageForARunningTaskShowsItsFiles() {
  // The file pickers the page opens: the test picks in the user's stead.
  const pickers = [];
  const page = openPage(w => {
    harness.stubRaf(w);
    const clickInput = w.HTMLInputElement.prototype.click;
    w.HTMLInputElement.prototype.click = function () {
      if (this.type !== 'file') return clickInput.call(this);
      pickers.push(this);
    };
  });
  const {win, posted, tabId, O} = page;
  submitTask(win, tabId, 'Fix the login bug');
  const png = new Uint8Array([137, 80, 78, 71]);
  paste(win, new win.File([png], 'shot.png', {type: 'image/png'}));
  click(win, win.document.getElementById('more-btn'));
  click(win, win.document.getElementById('upload-btn'));
  assert.strictEqual(pickers.length, 1, 'Attach files opens a file picker');
  Object.defineProperty(pickers[0], 'files', {
    value: [new win.File(['%PDF'], 'spec.pdf', {type: 'application/pdf'})],
  });
  pickers[0].dispatchEvent(new win.Event('change'));
  const ready = '#file-chips .file-chip:not(.pending):not(.error)';
  await settle(() => win.document.querySelectorAll(ready).length === 2);
  typeAndEnter(win, 'use these');
  await settle(() => lastMsg(posted, 'appendUserMessage'));
  const sent = lastMsg(posted, 'appendUserMessage');
  const [shot, spec] = sent.attachments;
  assert.deepStrictEqual(
    [shot.name, shot.mimeType, shot.data, spec.name, spec.mimeType],
    ['shot.png', 'image/png', 'iVBORw==', 'spec.pdf', 'application/pdf'],
    'the message is sent with both files',
  );
  // The echo names what was sent, as JsonPrinter.sent_file_previews does.
  const images = [{path: shot.name, mime: shot.mimeType, b64: shot.data}];
  const files = [{name: spec.name, mime: spec.mimeType}];
  const echo = {tabId, promptIds: ['p-1'], images, files};
  send(win, steerEcho(sent.prompt, echo));
  const [msg] = messages(O);
  const text = msg.querySelector('.task-panel-text').textContent;
  assert.strictEqual(text, 'use these');
  assertShotAndPdf(msg, 'data:image/png;base64,iVBORw==');
  assert.deepStrictEqual(blocks(O), blocks(msg), 'the Task panel shows none');
  pass(page, '(a4) a message typed into a running task shows its files');
}

// (b1) After a reload the pictures are handles: nothing is fetched
// until a picture is shown, and the daemon's answer fills it.
function testB1ReplayFetchesThePicturesWhenShown() {
  const observers = [];
  const page = reloadedPage(win => recordObservers(win, observers));
  const {win, posted, tabId, O} = page;
  const shot = assertShotAndPdf(taskPanel(O), null);
  const typed = sentFiles(messages(O)[0]);
  assert.deepStrictEqual([typed.caps, typed.chips], [['anim.gif'], []]);
  const pictures = [shot, typed.imgs[0]];
  assert.deepStrictEqual(pictures.map(handleOf), [TASK + '#0', TASK + '#1']);
  assert.deepStrictEqual(ofType(posted, 'getReplayImage'), [], 'not unseen');

  const shows = o => o.options && o.options.rootMargin === '400px';
  const seen = pictures.map(target => ({isIntersecting: true, target}));
  const observer = observers.find(shows);
  const watched = () => pictures.map(img => observer.targets.has(img));
  assert.deepStrictEqual(watched(), [true, true], 'both pictures are watched');
  observer.callback(seen);
  assert.deepStrictEqual(watched(), [false, false], 'a shown one is not');
  const asked = ofType(posted, 'getReplayImage');
  assert.deepStrictEqual(
    asked.map(m => [m.taskId, m.index, m.tabId]),
    [0, 1].map(index => [TASK, index, tabId]),
  );
  [PNG, GIF].forEach((im, i) => {
    const answer = {token: asked[i].token, mime: im.mime, b64: im.b64};
    send(win, Object.assign({type: 'replayImage'}, answer));
  });
  assert.deepStrictEqual(
    pictures.map(img => [img.className, img.getAttribute('src')]),
    [PNG, GIF].map(im => ['tr-img', dataUrl(im)]),
  );
  pass(page, '(b1) a replay shows the pictures, fetched when they are shown');
}

// (b2) A finished task loaded in pieces: the first piece carries the
// `attachments` event with the task's settings.
function testB2LazyFirstPieceShowsTheTaskFiles() {
  const page = openPage();
  const {win, tabId, O} = page;
  replay(win, tabId, [
    attachments({images: [lazy(PNG, 0)]}),
    {type: 'task_settings', settings: {model: 'm', work_dir: '/w'}},
    {type: 'lazy_gap', of: 'tool_call', ts: 1794000001000},
    {type: 'trajectory', count: 3, lazy: {taskId: TASK, upto: 33}},
    {type: 'result', text: 'done', summary: '<p>Done.</p>', success: true},
    {type: 'lazy_steps', steps: 2},
  ]);
  const stub = O.querySelector(':scope > .trajectory');
  assert.ok(stub.classList.contains('lazy-unloaded'), 'a piece, not the task');
  const img = assertShotAndPdf(taskPanel(O), null);
  assert.strictEqual(handleOf(img), TASK + '#0');
  assert.strictEqual(blocks(O).length, 1, 'only the Task panel shows files');
  pass(page, '(b2) a lazily loaded first piece shows the task files');
}

// (b3) A task spliced in above the one on screen opens with its own
// Task panel and its own files; a task sent without files shows none.
function testB3NeighbouringTaskShowsItsOwnFiles() {
  const page = openPage();
  page.win._testApi.hideWelcome();
  harness.showHistoryTask(page.win, page.posted);
  const files = attachments({images: [lazy(PNG, 0, '41')]});
  const older = loadTaskAbove(page, '41', [files, output()]);
  const img = assertShotAndPdf(taskPanel(older), null);
  assert.strictEqual(handleOf(img), '41#0');
  const oldest = loadTaskAbove(page, '40', [output()]);
  assert.ok(taskPanel(oldest), 'a task sent without files has its panel');
  assert.deepStrictEqual(blocks(page.O), blocks(older), 'no other has any');
  pass(page, '(b3) a neighbouring task shows its own files');
}

// (c) "Save chat": every exported task shows its files, the pictures
// embedded; so do a typed message and a sub-agent's section.
function testCSavedChatShowsTheFiles() {
  const page = reloadedPage();
  const notes = {type: 'attachments', files: [TXT]};
  const subagents = [
    {task_id: 'sub-1', parent_task_id: TASK, task: 'Sub 1', events: [notes]},
    {task_id: 'sub-2', parent_task_id: TASK, task: 'Sub 2'},
  ];
  // The share reply brings the pictures themselves.
  const events = [null, ...taskEvents(PNG, GIF)];
  const older = [
    {type: 'attachments', files: [PDF]},
    steerEcho('an older message', {promptIds: ['p-0'], images: [GIF]}),
  ];
  const saved = savedPage(page, [
    {task: 'Older task', task_id: 'task-6', events: older},
    {task: 'Read the spec', task_id: TASK, events, subagents},
  ]);
  const own = '.share-task:not(.share-subagent)';
  const [first, live, extra] = saved.querySelectorAll(own);
  assert.strictEqual(extra, undefined, 'one section per task of the chat');
  assert.deepStrictEqual(sentFiles(taskPanel(first)).chips, ['spec.pdf']);
  assertShotAndPdf(taskPanel(live), dataUrl(PNG));
  // A message's picture: replayed from the reply (the older task) or,
  // not fetched by the page yet, embedded from it (the task on screen).
  for (const section of [first, live]) {
    const [anim, ...more] = sentFiles(messages(section)[0]).imgs;
    assert.deepStrictEqual(more, [], 'one picture');
    assert.strictEqual(anim.getAttribute('src'), dataUrl(GIF));
    assert.strictEqual(blocks(section).length, 2, 'the task, the message');
  }
  const [sub1, sub2] = saved.querySelectorAll('.share-subagent');
  assert.deepStrictEqual(sentFiles(taskPanel(sub1)).chips, ['notes.txt']);
  assert.ok(taskPanel(sub2), 'a sub-agent sent without files has its panel');
  assert.deepStrictEqual(blocks(sub2), []);
  pass(page, '(c) the saved chat shows the files of tasks and messages');
}

// (c2) "Save chat" in a task's first moments, when the daemon's list
// holds no event of the task on screen: the saved task shows the files
// the screen does, and the list's own once the list names them.
function testC2TaskThatJustStartedIsSavedWithItsFiles() {
  const page = openPage();
  const {win, tabId} = page;
  submitTask(win, tabId, 'Read the spec', attachments());
  const row = {task: 'Read the spec', task_id: TASK};
  // The task is not listed yet; then it is, with nothing recorded.
  for (const tasks of [[], [Object.assign({events: []}, row)]]) {
    const sections = savedPage(page, tasks).querySelectorAll('.share-task');
    assert.strictEqual(sections.length, 1, 'the task is saved once');
    assertShotAndPdf(taskPanel(sections[0]), dataUrl(PNG));
  }
  // Its files are recorded: the saved task shows the list's.
  const notes = {type: 'attachments', files: [TXT]};
  const listed = [Object.assign({events: [notes]}, row)];
  const named = savedPage(page, listed).querySelectorAll('.share-task');
  assert.strictEqual(named.length, 1, 'the task is saved once');
  const {imgs, chips} = sentFiles(taskPanel(named[0]));
  assert.deepStrictEqual([imgs, chips], [[], ['notes.txt']]);

  // A task sent without files is saved without any.
  submitTask(win, tabId, 'Fix the login bug');
  const [plain] = savedPage(page, []).querySelectorAll('.share-task');
  assert.ok(taskPanel(plain), 'the task has its panel');
  assert.deepStrictEqual(blocks(plain), [], 'which shows no file');
  pass(page, '(c2) a task that just started is saved with its files');
}

// (d) A message that waits in the queue keeps its previews through
// the end of the wait; a deleted one goes with them.
function testDQueuedMessageKeepsItsPreviews() {
  const page = openPage();
  const {win, tabId, O} = page;
  submitTask(win, tabId, 'Fix the login bug');
  const withFiles = {tabId, queued: true, images: [PNG], files: [PDF]};
  for (const id of ['p-read', 'p-drop'])
    send(win, steerEcho(id, Object.assign({promptIds: [id]}, withFiles)));
  const [read, drop] = messages(O);
  for (const msg of [read, drop]) {
    assertShotAndPdf(msg, dataUrl(PNG));
    assert.deepStrictEqual(buttons(msg), ['Edit', 'Force', 'Delete'], 'it waits');
    assert.ok(msg.lastElementChild.matches('.steer-actions'), 'at the end');
  }
  const kept = blocks(read);

  send(win, {type: 'steer_settled', promptIds: ['p-read'], tabId});
  assert.deepStrictEqual(buttons(read), [], 'read: the buttons go');
  assertShotAndPdf(read, dataUrl(PNG));
  assert.deepStrictEqual(blocks(read), kept, 'the previews stay');
  assert.deepStrictEqual(buttons(drop), ['Edit', 'Force', 'Delete'], 'it still waits');

  const deleted = {promptIds: ['p-drop'], deleted: true, tabId};
  send(win, Object.assign({type: 'steer_settled'}, deleted));
  assert.deepStrictEqual(messages(O), [read], 'the deleted message is gone');
  assert.deepStrictEqual(blocks(O), kept, 'with its previews');
  pass(page, '(d) a queued message keeps its previews until it is deleted');
}

// (e) Nothing is added for a message or a task sent without files,
// nor for an event that finds no Task panel to fill.
function testENoFilesNoBlock() {
  const page = openPage();
  const {win, tabId, O} = page;
  const fresh = O.innerHTML;
  send(win, attachments({tabId}));
  assert.strictEqual(O.innerHTML, fresh, 'no task on screen: nothing to fill');
  submitTask(win, tabId, 'Read the spec', attachments());
  assert.strictEqual(blocks(O).length, 1, 'a task sent with files shows them');

  // The next task of the chat is sent without files.
  submitTask(win, tabId, 'Fix the login bug');
  send(win, {type: 'attachments', tabId, images: [], files: []});
  send(win, {type: 'attachments', tabId, taskId: TASK});
  send(win, {type: 'prompt', text: 'Fix the login bug', tabId, taskId: TASK});
  send(win, steerEcho('no files', {tabId, taskId: TASK, promptIds: ['p-1']}));
  assert.ok(taskPanel(O), 'the task has its panel');
  assert.strictEqual(messages(O).length, 1, 'the message has its panel');
  assert.deepStrictEqual(blocks(O), [], 'neither shows files');
  pass(page, '(e) no files, no block');
}

// (f) A chip names its file; a file without a name shows its type, and
// one the daemon says nothing about is a "file".
function testFChipLabels() {
  const page = openPage();
  const {win, tabId, O} = page;
  const files = [PDF, {mime: 'text/csv'}, {}, null];
  submitTask(win, tabId, 'Read these', {type: 'attachments', files});
  const {imgs, chips} = sentFiles(taskPanel(O));
  assert.deepStrictEqual(imgs, [], 'no picture was sent');
  assert.deepStrictEqual(chips, ['spec.pdf', 'text/csv', 'file', 'file']);
  pass(page, '(f) a chip shows the name, else the type, else "file"');
}

async function main() {
  testA1NewTaskShowsItsFilesOnce();
  testA2HiddenTabShowsItsFilesWhenOpened();
  testA3ViewerShowsTheRecordedFiles();
  await testA4MessageForARunningTaskShowsItsFiles();
  testB1ReplayFetchesThePicturesWhenShown();
  testB2LazyFirstPieceShowsTheTaskFiles();
  testB3NeighbouringTaskShowsItsOwnFiles();
  testCSavedChatShowsTheFiles();
  testC2TaskThatJustStartedIsSavedWithItsFiles();
  testDQueuedMessageKeepsItsPreviews();
  testENoFilesNoBlock();
  testFChipLabels();
  console.log('sentFilePreviews: all tests passed');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
