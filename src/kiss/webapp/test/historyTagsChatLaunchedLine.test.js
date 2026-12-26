// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The "... ago" line of a collapsible chat panel of the task-history
// list (historyTagsChatLaunched.test.js), tested against the real
// chat.html + main.js + panelCopy.js in JSDOM: where it stands in the
// menu of the chat's header, and what it reads.

'use strict';

const assert = require('assert');
const {loadHistory, makeSession: session} = require('./history_helpers');
const {HOUR_MS, makePage, groups} = require('./historyTagsChatLaunched_helpers');
const {TRAILING_STRIP_CLASSES} = require('./pageVariant_helpers');

function testChatLastLaunchedLine() {
  const {win} = makePage();
  const now = win.Date.now();
  const stamped = now - 3 * HOUR_MS;
  loadHistory(win, [
    // Newest row first, as the daemon sends them; both rows of chat-a
    // carry the chat's stamp.
    session({
      id: 'chat-a',
      task_id: 'task-a2',
      startTs: now - 5 * HOUR_MS,
      timestamp: Math.floor((now - 5 * HOUR_MS) / 1000),
      chat_last_launched: stamped,
    }),
    session({
      id: 'chat-a',
      task_id: 'task-a1',
      startTs: now - 30 * HOUR_MS,
      timestamp: Math.floor((now - 30 * HOUR_MS) / 1000),
      chat_last_launched: stamped,
    }),
    // An older daemon: no stamp, so the newest row loaded decides.
    session({
      id: 'chat-b',
      task_id: 'task-b2',
      startTs: now - 26 * HOUR_MS,
      timestamp: Math.floor((now - 26 * HOUR_MS) / 1000),
    }),
    session({
      id: 'chat-b',
      task_id: 'task-b1',
      startTs: now - 50 * HOUR_MS,
      timestamp: Math.floor((now - 50 * HOUR_MS) / 1000),
    }),
    // Neither a stamp nor a usable row instant: the line stays empty.
    session({id: 'chat-c', task_id: 'task-c', startTs: 0, timestamp: null}),
    // Epoch zero is a real launch instant (imported databases carry it).
    session({id: 'chat-d', task_id: 'task-d', startTs: 0, timestamp: 0}),
  ]);
  const gs = groups(win);
  assert.strictEqual(gs.length, 4, 'one chat panel per chat');
  const byChat = {};
  gs.forEach(g => {
    byChat[g.dataset.chatId] = g;
  });
  // The label follows the buttons of the header's action strip (the
  // chat's favourite star and its pin, the rename pencil, "Move to
  // project" and the delete control: the trash button and its hidden
  // Delete / Cancel strip), where a task panel shows its age label;
  // then the chat's machine and what a build of the page adds after it
  // (pageVariant_helpers.js), hidden for this chat.
  const lineA = byChat['chat-a'].querySelector(
    ':scope > .history-chat-header > .history-chat-actions > .history-chat-launched',
  );
  assert.ok(lineA, 'the chat panel has a launched label in its action strip');
  const strip = Array.from(lineA.parentNode.children).map(el => el.className);
  assert.deepStrictEqual(
    strip,
    [
      'sidebar-item-favorite history-chat-favorite',
      'sidebar-item-pin history-chat-pin',
      'sidebar-item-edit history-chat-rename',
      'sidebar-item-edit history-chat-move',
      'sidebar-item-delete',
      'sidebar-item-confirm',
      'history-chat-launched',
      'sidebar-item-machine sidebar-item-machine-local history-chat-machine',
      ...TRAILING_STRIP_CLASSES,
    ],
    'star, pin, rename pencil, move to project, delete control, the label, then the machine',
  );
  for (const trailing of Array.from(lineA.parentNode.children).slice(
    strip.length - TRAILING_STRIP_CLASSES.length,
  )) {
    assert.strictEqual(trailing.hidden, true, trailing.className);
  }
  assert.strictEqual(
    byChat['chat-a'].querySelector(':scope > .history-chat-header')
      .nextElementSibling,
    byChat['chat-a'].querySelector(':scope > .history-chat-body'),
    'the header sits directly above the task rows',
  );
  const labelA = lineA.querySelector('.sidebar-item-launched');
  assert.strictEqual(labelA.textContent, '3 hours ago');
  // chat_last_launched is the newest task's LAUNCH; without a
  // chat_last_finished stamp (an older daemon) the tooltip must not
  // claim the task finished then: it is the bare date.
  assert.strictEqual(
    labelA.title,
    new Date(stamped).toLocaleString(),
    'a bare launch stamp gets a neutral tooltip',
  );
  assert.strictEqual(
    byChat['chat-b'].querySelector(
      '.history-chat-launched .sidebar-item-launched',
    ).textContent,
    '1 day ago',
    'without a stamp the newest row loaded decides',
  );
  assert.strictEqual(
    byChat['chat-c'].querySelector('.history-chat-launched').children.length,
    0,
    'no usable instant renders no label',
  );
  const labelD = byChat['chat-d'].querySelector(
    '.history-chat-launched .sidebar-item-launched',
  );
  assert.ok(labelD, 'an epoch-zero launch instant renders a label');
  assert.strictEqual(labelD.dataset.launchTs, '0');
  assert.ok(/^\d+ years ago$/.test(labelD.textContent), labelD.textContent);

  // The chat panel starts folded: the line stays visible (it is not
  // part of the body the chevron folds).
  assert.ok(byChat['chat-a'].classList.contains('collapsed'), 'chat folded');
  assert.strictEqual(
    win.getComputedStyle(byChat['chat-a'].querySelector('.history-chat-body'))
      .display,
    'none',
    'the folded body is hidden',
  );
  assert.notStrictEqual(
    win.getComputedStyle(lineA).display,
    'none',
    'the launched line stays visible when the chat is folded',
  );
  assert.strictEqual(
    win.getComputedStyle(
      byChat['chat-c'].querySelector('.history-chat-launched'),
    ).display,
    'none',
    'an empty line takes no room',
  );

  // A refresh with a newer stamp moves the line forward; a stale
  // page does not move it back.  The daemon now also stamps the
  // newest task's completion: the line counts from it and says so.
  loadHistory(win, [
    session({
      id: 'chat-a',
      task_id: 'task-a3',
      startTs: now - 2 * HOUR_MS,
      endTs: now - HOUR_MS,
      timestamp: Math.floor((now - 2 * HOUR_MS) / 1000),
      chat_last_launched: now - 2 * HOUR_MS,
      chat_last_finished: now - HOUR_MS,
    }),
  ]);
  const lineA2 = groups(win)
    .find(g => g.dataset.chatId === 'chat-a')
    .querySelector('.history-chat-launched .sidebar-item-launched');
  assert.strictEqual(lineA2.textContent, '1 hour ago');
  assert.strictEqual(
    lineA2.title,
    'Finished ' + new Date(now - HOUR_MS).toLocaleString(),
    'a finished newest task: tooltip says Finished',
  );
  win.close();
  console.log(
    '  ok - chat panels show a "... ago" line without "last launched"',
  );
}

try {
  testChatLastLaunchedLine();
  console.log('All historyTagsChatLaunchedLine tests passed.');
} catch (e) {
  console.error(e);
  process.exit(1);
}
