// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end (JSDOM) test for review-vscode.md #10: sendMessage() parked a
// submit behind the module-global `awaitingAttachments` latch while an
// attachment was still converting.  Attachments -- and their conversion
// promises -- are per tab (saveCurrentTab stores `tab.attachments`), so the
// latch set by tab A's pending HEIC made tab B's Enter return silently:
// B's prompt (and its own, already-decoded photo) were never sent.
//
// Tab A pastes a HEIC whose decode is parked on a createImageBitmap the
// test controls (JSDOM has no image decoder, so the test supplies the
// browser API the page would normally get), types a prompt and presses
// Enter.  Tab B pastes a PNG, types a prompt and presses Enter twice: the
// first Enter must submit once its own attachment has landed and the
// second must be deduplicated within B only.  Finally A's decode fails:
// A's parked submit is dropped (its photo is gone), A's latch clears, and a
// later Enter in A sends.
//
// Audit 2026-12 (W6-4): the send that waits for its photo acts, once the
// photo is there, as an Enter pressed at that moment.  It looked at the
// check of a folder picked in the header only before the wait: a folder
// picked during the wait was not waited for, and an Enter the check held
// did not end the wait, so the photo's arrival sent the newer draft to
// the folder being left, or after the check had refused the folder.
//
// Review of that fix (W6-R1, W6-R2): the wait still sent by itself after
// a check that had refused the folder, timed out or been superseded with
// no second Enter, and the check's answer sent a prompt whose photo had
// failed meanwhile, the error chip gone with it.  The send that waits
// is the check's from the moment the folder is picked
// (folderCheckOwnsTheWaitingSend).

'use strict';

const assert = require('assert');
const {
  makePage,
  paste,
  typeAndEnter,
  submits,
  settle,
  watchNextRead,
  failDecode,
  chipPending,
  removeChip,
} = require('./attachment_helpers');
const {
  clickTab,
  send,
  pickMachine,
  recordTimers,
  fireTimers,
  sendTabsState,
  openRunningTask,
} = require('./simplify2_harness');
const {
  pick,
  answerWorkDirCheck,
  project,
  pickProject,
} = require('./workdir_helpers');
const {MACHINES} = require('./settings_helpers');

const NOW = Date.now() / 1000;
// The daemon's settings: the chat is in /work/one, the others can be picked.
const TWO_FOLDERS = {
  work_dir: '/work/one',
  recent_work_dirs: [
    {path: '/work/one', ts: NOW},
    {path: '/work/two', ts: NOW - 60},
    {path: '/work/three', ts: NOW - 120},
  ],
};

/**
 * A page whose chat, in /work/one, waits to send `draft A` until its
 * photo is converted (the decode is parked).
 */
async function waitingSend() {
  const page = makePage('audit0902-attachlatch-main.js');
  const {win, decodes} = page;
  win._testApi.endLaunch();
  send(win, {type: 'configData', config: TWO_FOLDERS, apiKeys: {}});
  const heic = new win.File([new Uint8Array([1, 2, 3])], 'A.heic', {
    type: 'image/heic',
  });
  paste(win, heic);
  await settle(() => decodes.length >= 1);
  typeAndEnter(win, 'draft A');
  return page;
}

/**
 * The same, with /work/two picked in the header since: the daemon has
 * not answered the check.
 */
async function waitingSendAndPick() {
  const page = await waitingSend();
  pick(page.win, '/work/two');
  return page;
}

/** What `page` has submitted so far, as [prompt, folder] pairs. */
function sent(page) {
  return submits(page.posted).map(m => [m.prompt, m.workDir]);
}

async function folderPickedDuringTheWait() {
  // The photo arrives first.  A later Enter waits for the check and is
  // the tab's send from then on: nothing goes out with the photo, and
  // the check's answer sends the draft to the folder picked.
  let page = await waitingSendAndPick();
  typeAndEnter(page.win, 'task for two');
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(sent(page), [], 'nothing to the folder being left');
  answerWorkDirCheck(page.win, page.posted, '/work/two');
  await settle();
  assert.deepStrictEqual(sent(page), [['task for two', '/work/two']]);
  page.win.close();

  // The check's answer first: the Enter it held goes on to wait for the
  // photo itself, and goes out once.
  page = await waitingSendAndPick();
  typeAndEnter(page.win, 'task for two');
  answerWorkDirCheck(page.win, page.posted, '/work/two');
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(sent(page), [['task for two', '/work/two']]);
  page.win.close();

  // The check's answer first, and another machine is picked for the
  // chat before the photo arrives: the Enter was for this machine, so
  // nothing goes to the other one and the draft stays in the box.
  page = await waitingSendAndPick();
  send(page.win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  typeAndEnter(page.win, 'task for two');
  answerWorkDirCheck(page.win, page.posted, '/work/two');
  pickMachine(page.win, 'gpu-box');
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(sent(page), [], 'BUG: sent to another machine');
  assert.strictEqual(
    page.win.document.getElementById('task-input').value,
    'task for two',
  );
  page.win.close();

  // The check refuses the folder first: the draft stays in the box, and
  // the photo's arrival sends nothing.
  page = await waitingSendAndPick();
  typeAndEnter(page.win, 'task for two');
  answerWorkDirCheck(page.win, page.posted, '/work/two', 'No such directory');
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(sent(page), [], 'a refused folder sends nothing');
  const box = page.win.document.getElementById('task-input');
  assert.strictEqual(box.value, 'task for two', 'the draft stays');
  page.win.close();

  // No second Enter: the send whose photo arrives during the check waits
  // for the check's answer, like an Enter pressed then.
  page = await waitingSendAndPick();
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(sent(page), [], 'the send waits for the folder');
  answerWorkDirCheck(page.win, page.posted, '/work/two');
  await settle();
  assert.deepStrictEqual(sent(page), [['draft A', '/work/two']]);
  page.win.close();
}

async function folderCheckOwnsTheWaitingSend() {
  const box = page => page.win.document.getElementById('task-input');

  // W6-R2, one Enter and a folder the daemon refuses, before or after
  // the photo is there: nothing goes to the folder being left, and the
  // draft, edited meanwhile or not, is the user's to send.
  for (const draft of ['draft A', 'edited for two']) {
    const page = await waitingSendAndPick();
    const photoFirst = draft === 'draft A';
    if (photoFirst) removeChip(page.win, 'A.heic');
    else box(page).value = draft;
    await settle();
    answerWorkDirCheck(page.win, page.posted, '/work/two', 'No such directory');
    if (!photoFirst) removeChip(page.win, 'A.heic');
    await settle();
    assert.deepStrictEqual(sent(page), [], 'a refused folder ends the send');
    typeAndEnter(page.win, draft);
    assert.deepStrictEqual(sent(page), [[draft, '/work/one']]);
    page.win.close();
  }

  // The same for a check the daemon does not answer, and for one that a
  // second pick supersedes: that pick's answer sends nothing either.
  let page = await waitingSend();
  const timers = recordTimers(page.win, 10000);
  pick(page.win, '/work/two');
  fireTimers(timers);
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(sent(page), [], 'a check given up ends the send');
  page.win.close();
  page = await waitingSendAndPick();
  pick(page.win, '/work/three');
  answerWorkDirCheck(page.win, page.posted, '/work/three');
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(sent(page), [], 'a superseded check ends the send');
  assert.strictEqual(box(page).value, 'draft A', 'the draft stays');
  page.win.close();

  // The folder is taken before the photo is there: the send waits for
  // the photo again and goes to that folder.
  page = await waitingSendAndPick();
  answerWorkDirCheck(page.win, page.posted, '/work/two');
  assert.deepStrictEqual(sent(page), [], 'the photo is waited for');
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(sent(page), [['draft A', '/work/two']]);
  page.win.close();

  // W6-R1: the photo fails while the check keeps the send, the one
  // that waited or a second Enter's.  The folder's answer sends nothing
  // without it: the prompt and the error stay for an Enter that sees it.
  for (const prompt of ['draft A', 'task for two']) {
    page = await waitingSendAndPick();
    if (prompt !== 'draft A') typeAndEnter(page.win, prompt);
    await failDecode(page.decodes, 0, 'A failed');
    answerWorkDirCheck(page.win, page.posted, '/work/two');
    await settle();
    assert.deepStrictEqual(sent(page), [], 'no send without the photo');
    assert.strictEqual(box(page).value, prompt);
    const chips = page.win.document.getElementById('file-chips');
    assert.match(chips.textContent, /A failed/, 'the error stays');
    typeAndEnter(page.win, prompt);
    assert.deepStrictEqual(sent(page), [[prompt, '/work/two']]);
    page.win.close();
  }

  // A message for a running task is that task's, whatever folder is
  // picked meanwhile: its wait goes on and it goes out with the photo.
  page = await waitingSend();
  const tabId = page.win._testApi.getActiveTabId();
  send(page.win, {type: 'status', running: true, tabId});
  pick(page.win, '/work/two');
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(
    page.posted.filter(m => m.type === 'appendUserMessage').map(m => m.prompt),
    ['draft A'],
  );

  // A registered machine's check outlives the tab its folder was picked
  // in: it goes on to ask the machine, with no send of that tab to keep.
  send(page.win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  page.win._testApi.createNewTab();
  const picker = page.win._testApi.getActiveTabId();
  sendTabsState(page.win, [{tabId}, {tabId: picker}]);
  pickMachine(page.win, 'gpu-box');
  send(page.win, {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/ws',
    recentWorkDirs: [
      {path: '/gpu/ws', ts: NOW},
      {path: '/gpu/data', ts: NOW - 60},
    ],
  });
  pick(page.win, '/gpu/data');
  sendTabsState(page.win, [{tabId}]);
  assert.strictEqual(page.win._testApi.getActiveTabId(), tabId, 'closed');
  const check = page.posted
    .filter(m => m.type === 'listDir' && m.machine === 'gpu-box')
    .find(m => String(m.token).startsWith('workdir:'));
  send(page.win, {
    type: 'dirListing',
    token: check.token,
    machine: 'gpu-box',
    path: '/gpu/data',
    entries: [],
  });
  assert.deepStrictEqual(
    page.posted.filter(m => m.type === 'setWorkDir').map(m => m.workDir),
    ['/gpu/data'],
  );
  page.win.close();
}

/**
 * Review of W4-1 (W4-R2): a prompt that waits for a registered machine
 * to take the folder picked there (its `set` answer) is a send of its
 * photos too.  One that fails, before that answer or after it, keeps
 * the prompt in the box with its error chip: the machine's answer sent
 * the bare prompt and cleared the error.
 */
async function machineFolderWaitsWithThePhotos() {
  for (const failsFirst of [true, false]) {
    const page = makePage('audit0902-attachlatch-main.js');
    const {win, posted, decodes} = page;
    win._testApi.endLaunch();
    send(win, {type: 'configData', config: TWO_FOLDERS, apiKeys: {}});
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    pickMachine(win, 'gpu-box');
    const dirs = {
      type: 'machineWorkDirs',
      machine: 'gpu-box',
      workDir: '/gpu/ws',
      recentWorkDirs: [
        {path: '/gpu/ws', ts: NOW},
        {path: '/gpu/data', ts: NOW - 60},
      ],
    };
    send(win, dirs);
    pick(win, '/gpu/data');
    const check = posted.filter(m => m.type === 'listDir').pop();
    send(win, {
      type: 'dirListing',
      token: check.token,
      machine: 'gpu-box',
      path: '/gpu/data',
      entries: [],
    });
    const asked = posted.filter(m => m.type === 'setWorkDir').pop();
    assert.strictEqual(asked.machine, 'gpu-box', 'the machine is asked');
    const heic = new win.File([new Uint8Array([1, 2, 3])], 'A.heic', {
      type: 'image/heic',
    });
    paste(win, heic);
    await settle(() => decodes.length >= 1);
    typeAndEnter(win, 'what is in this image?');
    if (failsFirst) await failDecode(decodes, 0, 'A failed');
    send(win, {...dirs, workDir: '/gpu/data', set: true, token: asked.token});
    if (!failsFirst) await failDecode(decodes, 0, 'A failed');
    await settle();
    assert.deepStrictEqual(sent(page), [], 'BUG: sent without its photo');
    const box = win.document.getElementById('task-input');
    assert.strictEqual(box.value, 'what is in this image?', 'the draft stays');
    assert.ok(win.document.querySelector('.file-chip.error'), 'and the error');
    win.close();
  }
}

/** A page whose chat follows the default folder /work/one, and its box. */
function pageInWorkOne() {
  const page = makePage('audit0902-attachlatch-main.js');
  page.win._testApi.endLaunch();
  send(page.win, {type: 'configData', config: TWO_FOLDERS, apiKeys: {}});
  page.box = page.win.document.getElementById('task-input');
  return page;
}

/** Paste a PNG; the returned predicate is true once the page has read it. */
function pastePng(win) {
  const read = watchNextRead(win);
  paste(
    win,
    new win.File([new Uint8Array([137, 80, 78, 71])], 'local.png', {
      type: 'image/png',
    }),
  );
  return read;
}

/**
 * Second review of W4-R1 (W4-RR1): the send a folder check released
 * waits for its photo, a PNG the page is still reading, as the Enter it
 * was.  Another machine becomes the chat's meanwhile (the pick of
 * another surface) and a folder is picked there: that folder's check
 * took the send over as one for the new machine, and the machine's
 * answer sent the prompt and the local file there with no second Enter.
 */
async function machinePickedWhileThePhotoIsRead() {
  const page = pageInWorkOne();
  const {win, posted, box} = page;
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  pick(win, '/work/two');
  const read = pastePng(win);
  typeAndEnter(win, 'task for this machine');
  answerWorkDirCheck(win, posted, '/work/two');
  send(win, {type: 'machineChanged', machine: 'gpu-box'});
  const dirs = {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/ws',
    recentWorkDirs: [
      {path: '/gpu/ws', ts: NOW},
      {path: '/gpu/data', ts: NOW - 60},
    ],
  };
  send(win, dirs);
  pick(win, '/gpu/data');
  await settle(read);
  const check = posted.filter(m => m.type === 'listDir').pop();
  send(win, {
    type: 'dirListing',
    token: check.token,
    machine: 'gpu-box',
    path: '/gpu/data',
    entries: [],
  });
  const asked = posted.filter(m => m.type === 'setWorkDir').pop();
  send(win, {...dirs, workDir: '/gpu/data', set: true, token: asked.token});
  await settle();
  assert.deepStrictEqual(sent(page), [], 'BUG: sent to the machine picked since');
  assert.strictEqual(box.value, 'task for this machine', 'the draft stays');
  // It is the user's to send where the chat is headed now.
  typeAndEnter(win, 'task for this machine');
  assert.deepStrictEqual(
    submits(posted).map(m => [m.machine, m.machineWorkDir, m.attachments.length]),
    [['gpu-box', '/gpu/data', 1]],
  );
  win.close();
}

/**
 * Second review of W4-R1 (W4-RR2): the chat follows the default folder
 * again (/work/one picked after /work/two), and the send its check
 * released waits for the PNG.  A Settings save on another surface makes
 * /work/three the default meanwhile: the prompt went there, a folder
 * nobody had picked or seen at Enter.  It stays in the box; with no such
 * change it goes to /work/one, and a message for a running task is that
 * task's, whatever the folder.
 */
async function defaultFolderMovedWhileThePhotoIsRead() {
  const moved = {type: 'workDirChanged', workDir: '/work/three'};
  for (const moves of [false, true]) {
    const page = pageInWorkOne();
    const {win, posted, box} = page;
    pick(win, '/work/two');
    answerWorkDirCheck(win, posted, '/work/two');
    pick(win, '/work/one');
    const read = pastePng(win);
    typeAndEnter(win, 'task for one');
    answerWorkDirCheck(win, posted, '/work/one');
    if (moves) send(win, moved);
    await settle(read);
    assert.deepStrictEqual(
      sent(page),
      moves ? [] : [['task for one', '/work/one']],
      'BUG: sent to a folder that became the default during the wait',
    );
    assert.strictEqual(box.value, moves ? 'task for one' : '');
    win.close();
  }

  const {win, posted} = pageInWorkOne();
  openRunningTask(win, posted, 'A task');
  const read = pastePng(win);
  typeAndEnter(win, 'more for the task');
  send(win, moved);
  await settle(read);
  assert.deepStrictEqual(
    posted.filter(m => m.type === 'appendUserMessage').map(m => m.prompt),
    ['more for the task'],
  );
  win.close();
}

/**
 * A chat of gpu-box in a project there that has a folder of its own
 * runs in that folder, whatever gpu-box's own is: the send that waits
 * for its PNG goes out though gpu-box's folder moved meanwhile (the
 * pick of another surface), and names the project's folder.
 */
async function projectChatOfAMachineKeepsItsFolder() {
  const {win, posted} = pageInWorkOne();
  send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  pickMachine(win, 'gpu-box');
  const dirs = {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/ws',
  };
  send(win, dirs);
  send(win, {
    type: 'projects',
    machine: 'gpu-box',
    forwarded: true,
    projects: [
      project('g1', 'Training', {default_work_dir: '/gpu/train'}, NOW),
    ],
    chatProjects: {},
  });
  pickProject(win, 'g1');
  const read = pastePng(win);
  typeAndEnter(win, 'train it');
  send(win, {...dirs, workDir: '/gpu/data'});
  await settle(read);
  assert.deepStrictEqual(
    submits(posted).map(m => [m.prompt, m.machineWorkDir]),
    [['train it', '/gpu/train']],
  );
  win.close();
}

/**
 * Second review (W6-RR1, W6-RR2): the send that waits for its photo
 * keeps the route of its Enter.  A folder picked on another machine
 * since, or the late listing of a folder picked there before, is not
 * for it: that folder's check took the send over and retargeted it,
 * or kept it in the box when the other machine refused the folder.
 */
async function waitingSendKeepsItsRoute() {
  const dirs = {
    type: 'machineWorkDirs',
    machine: 'gpu-box',
    workDir: '/gpu/ws',
    recentWorkDirs: [
      {path: '/gpu/ws', ts: NOW},
      {path: '/gpu/data', ts: NOW - 60},
    ],
  };
  /** gpu-box lists /gpu/data (the check *req*) and answers the set. */
  function machineAnswers(page, req, answer) {
    send(page.win, {
      type: 'dirListing',
      token: req.token,
      machine: 'gpu-box',
      path: '/gpu/data',
      entries: [],
    });
    const asked = page.posted.filter(m => m.type === 'setWorkDir').pop();
    send(page.win, {...dirs, set: true, token: asked.token, ...answer});
  }
  const lastCheck = page => page.posted.filter(m => m.type === 'listDir').pop();

  // Enter here, then gpu-box and a folder of it are picked: the machine
  // takes the folder, and the photo's arrival sends nothing there.
  let page = await waitingSend();
  send(page.win, {type: 'machines', machines: MACHINES, checkedAt: 1});
  pickMachine(page.win, 'gpu-box');
  send(page.win, dirs);
  pick(page.win, '/gpu/data');
  machineAnswers(page, lastCheck(page), {workDir: '/gpu/data'});
  removeChip(page.win, 'A.heic');
  await settle();
  assert.deepStrictEqual(sent(page), [], 'BUG: retargeted to gpu-box');
  assert.strictEqual(
    page.win.document.getElementById('task-input').value,
    'draft A',
  );
  page.win.close();

  // A folder of gpu-box is picked, then this machine and Enter: the
  // late listing and the machine's refusal, before the Enter or after
  // it, leave the send for this machine alone.
  for (const listingFirst of [true, false]) {
    page = makePage('audit0902-attachlatch-main.js');
    const {win, decodes} = page;
    win._testApi.endLaunch();
    send(win, {type: 'configData', config: TWO_FOLDERS, apiKeys: {}});
    send(win, {type: 'machines', machines: MACHINES, checkedAt: 1});
    pickMachine(win, 'gpu-box');
    send(win, dirs);
    pick(win, '/gpu/data');
    const req = lastCheck(page);
    pickMachine(win, '');
    if (listingFirst) machineAnswers(page, req, {error: 'refused'});
    paste(win, new win.File([new Uint8Array([1])], 'A.heic', {type: 'image/heic'}));
    await settle(() => decodes.length >= 1);
    typeAndEnter(win, 'local send');
    if (!listingFirst) machineAnswers(page, req, {error: 'refused'});
    removeChip(win, 'A.heic');
    await settle();
    assert.deepStrictEqual(sent(page), [['local send', '/work/one']]);
    win.close();
  }
}

async function main() {
  // The sourceURL is what the .coverage.js gate of this suite keys on.
  const {win, posted, decodes} = makePage('audit0902-attachlatch-main.js');
  win._testApi.endLaunch();
  const tabA = win._testApi.getActiveTabId();

  // Tab A: a camera HEIC, parked in the decoder.
  const heic = new win.File([new Uint8Array([1, 2, 3])], 'IMG_0001.HEIC', {
    type: 'image/heic',
  });
  paste(win, heic);
  await settle(() => decodes.length >= 1);
  assert.strictEqual(decodes.length, 1, 'the HEIC reached the decoder');
  typeAndEnter(win, 'prompt for A');
  assert.strictEqual(submits(posted).length, 0, 'A waits for its photo');

  // Tab B: a PNG (base64 via FileReader, no decode needed), Enter twice.
  win._testApi.createNewTab();
  const tabB = win._testApi.getActiveTabId();
  assert.notStrictEqual(tabB, tabA);
  const png = new win.File([new Uint8Array([137, 80, 78, 71])], 'shot.png', {
    type: 'image/png',
  });
  paste(win, png);
  typeAndEnter(win, 'prompt for B');
  typeAndEnter(win, 'prompt for B');
  await settle(() => submits(posted).some(m => m.tabId === tabB));
  const fromB = submits(posted).filter(m => m.tabId === tabB);
  assert.strictEqual(
    fromB.length,
    1,
    `tab B's Enter was ${fromB.length === 0 ? 'silently dropped while tab A waited for its HEIC' : 'submitted more than once'} (${fromB.length} submits)`,
  );
  assert.strictEqual(fromB[0].prompt, 'prompt for B');
  assert.strictEqual(fromB[0].attachments.length, 1, 'B sent its photo');
  assert.strictEqual(fromB[0].attachments[0].name, 'shot.png');
  assert.strictEqual(submits(posted).length, 1, 'A still waits');

  // A's decode fails: its parked submit is dropped (the photo is gone,
  // sending without it is the silent loss to avoid), never sent for B.
  await failDecode(decodes, 0, 'undecodable HEIC');
  assert.strictEqual(submits(posted).length, 1, 'no submit from A yet');

  // Back on A: the latch must be clear, so a plain Enter sends.
  clickTab(win, tabA);
  assert.strictEqual(win._testApi.getActiveTabId(), tabA);
  const chips = win.document.getElementById('file-chips');
  assert.match(
    chips.textContent,
    /undecodable HEIC/,
    'A shows why its photo was dropped',
  );
  typeAndEnter(win, 'prompt for A again');
  await settle(() => submits(posted).some(m => m.tabId === tabA));
  const fromA = submits(posted).filter(m => m.tabId === tabA);
  assert.strictEqual(
    fromA.length,
    1,
    `A could not send after the wait (${fromA.length})`,
  );
  assert.strictEqual(fromA[0].prompt, 'prompt for A again');
  assert.strictEqual(fromA[0].attachments.length, 0);

  // Switching tabs during the wait abandons the submit (it no longer
  // matches what the user sees) but keeps the tab's attachment for later.
  // The wait ends while A is on screen with a draft in its composer: the
  // continuation must send nothing at all (C's prompt, or A's draft in
  // its place, with A's empty attachment list) and leave A's draft alone.
  win._testApi.createNewTab();
  const tabC = win._testApi.getActiveTabId();
  const png3 = new win.File([new Uint8Array([137, 80, 78, 71, 1])], 'c.png', {
    type: 'image/png',
  });
  const cRead = watchNextRead(win);
  paste(win, png3);
  typeAndEnter(win, 'prompt for C');
  clickTab(win, tabA);
  assert.strictEqual(win._testApi.getActiveTabId(), tabA);
  const inp = win.document.getElementById('task-input');
  inp.value = 'UNSENT A DRAFT';
  const sentBefore = submits(posted).length;
  await settle(cRead);
  assert.strictEqual(
    submits(posted).length,
    sentBefore,
    'a submit whose tab was switched away from must not be sent, ' +
      "neither as C's prompt nor as the draft of the tab on screen",
  );
  assert.strictEqual(inp.value, 'UNSENT A DRAFT', "A's draft survives");
  clickTab(win, tabC);
  assert.strictEqual(win._testApi.getActiveTabId(), tabC);
  assert.strictEqual(chipPending(win, 'c.png'), false, 'C kept its photo');
  typeAndEnter(win, 'prompt for C again');
  await settle(() => submits(posted).some(m => m.tabId === tabC));
  const fromC = submits(posted).filter(m => m.tabId === tabC);
  assert.strictEqual(fromC.length, 1, 'C sends once its user is back');
  assert.strictEqual(fromC[0].prompt, 'prompt for C again');
  assert.strictEqual(fromC[0].attachments.length, 1, 'C kept its photo');
  assert.strictEqual(fromC[0].attachments[0].name, 'c.png');
  clickTab(win, tabA);
  assert.strictEqual(win._testApi.getActiveTabId(), tabA);
  assert.strictEqual(inp.value, 'UNSENT A DRAFT', "A's draft is back");

  // Same-tab deduplication still holds with a pending attachment: a burst
  // of Enters while a photo is still being read submits exactly once.
  const png2 = new win.File([new Uint8Array([137, 80, 78, 71, 13])], 'b.png', {
    type: 'image/png',
  });
  paste(win, png2);
  typeAndEnter(win, 'burst');
  typeAndEnter(win, 'burst');
  typeAndEnter(win, 'burst');
  await settle(() => submits(posted).some(m => m.prompt === 'burst'));
  const bursts = submits(posted).filter(m => m.prompt === 'burst');
  assert.strictEqual(
    bursts.length,
    1,
    `a burst of Enters in one tab submitted ${bursts.length} times`,
  );
  assert.strictEqual(bursts[0].tabId, tabA);
  assert.strictEqual(bursts[0].attachments.length, 1);
  assert.strictEqual(bursts[0].attachments[0].name, 'b.png');

  // Audit 2026-11-11 (W1): a tab closed on another surface during the
  // wait and listed again under the same id is another tab.  The parked
  // submit compared ids only, so it sent the draft typed into the new
  // tab (without the photo it had waited for) and emptied its composer.
  const regA = {tabId: 'reg-a', chatId: 'chat-reg-a', title: 'a'};
  const regB = {tabId: 'reg-b', chatId: 'chat-reg-b', title: 'b'};
  send(win, {type: 'tabs_state', tabs: [regA, regB]});
  win._testApi.switchToTab('reg-a');
  assert.strictEqual(win._testApi.getActiveTabId(), 'reg-a');
  const png4 = new win.File([new Uint8Array([137, 80, 78, 71, 2])], 'd.png', {
    type: 'image/png',
  });
  const dRead = watchNextRead(win);
  paste(win, png4);
  typeAndEnter(win, 'parked prompt');
  const sentParked = submits(posted).length;
  send(win, {type: 'tabs_state', tabs: [regB]});
  assert.ok(
    !win._testApi.openTabs().some(t => t.id === 'reg-a'),
    'setup: the waiting tab was closed elsewhere',
  );
  send(win, {type: 'tabs_state', tabs: [regA, regB]});
  win._testApi.switchToTab('reg-a');
  assert.strictEqual(win._testApi.getActiveTabId(), 'reg-a');
  inp.value = 'DRAFT OF THE NEW TAB';
  await settle(dRead);
  assert.strictEqual(
    submits(posted).length,
    sentParked,
    "BUG: a closed tab's parked submit sent the draft of the tab that took its id: " +
      JSON.stringify(submits(posted).slice(sentParked).map(m => m.prompt)),
  );
  assert.strictEqual(inp.value, 'DRAFT OF THE NEW TAB', 'the new draft stays');
  win.close();
  await folderPickedDuringTheWait();
  await folderCheckOwnsTheWaitingSend();
  await machineFolderWaitsWithThePhotos();
  await machinePickedWhileThePhotoIsRead();
  await defaultFolderMovedWhileThePhotoIsRead();
  await projectChatOfAMachineKeepsItsFolder();
  await waitingSendKeepsItsRoute();
  console.log(
    'audit0902_fix_attachment_latch_per_tab: all tests passed',
  );
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
