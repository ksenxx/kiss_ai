// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end tests for the "+" button reusing a chat that is still new.
//
// A new chat is a root chat tab no task has touched: it shows the
// welcome, has no daemon chat id, nothing running, pending or unacked.
// "+" (openNewChat) keeps the chat on screen when it is still new, brings
// an existing new chat forward (one opened earlier here, or in another
// browser and mirrored by the registry) when the chat on screen has a
// conversation, and only opens a tab when no new chat exists.  The chat
// left behind is retired when idle, as before; its composer draft moves
// to the new chat unless that chat has a draft of its own.

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  click,
  byId,
  stubRaf,
  tabIds: chatIds,
} = require('./simplify2_harness');
const {paste, settle, chipPending} = require('./attachment_helpers');
const {activeTabId: activeId} = require('./subagent_tab_helpers');

function makePage() {
  return makeChatPage({
    bodyClass: 'remote-chat',
    beforeScripts: stubRaf,
    extraScripts: ['contentContextMenu.js'],
  });
}

function clickPlus(win) {
  click(win, byId(win, 'new-chat-btn'));
}

function composer(win) {
  return win.document.getElementById('task-input');
}

/** A daemon echo that gives the tab on screen a task. */
function useActiveChat(win, text) {
  send(win, {type: 'setTaskText', text: text || 'first task'});
}

// The registry snapshot every browser mirrors: the tabs here plus
// *extra* entries (a new chat opened in another browser has no chat id).
function snapshot(win, extra) {
  const tabs = win._testApi
    .openTabs()
    .filter(t => !t.isContentTab && !t.isSubagentTab)
    .map(t => ({tabId: t.id, title: t.title}));
  send(win, {type: 'tabs_state', tabs: tabs.concat(extra)});
}

function testPlusOnNewChatKeepsIt() {
  const {win, posted} = makePage();
  const boot = activeId(win);
  posted.length = 0;

  clickPlus(win);

  assert.strictEqual(activeId(win), boot, 'the new chat on screen stays');
  assert.deepStrictEqual(chatIds(win), [boot], 'no second tab opens');
  assert.ok(
    !posted.some(m => m.type === 'newChat'),
    'nothing is registered with the daemon',
  );
  assert.strictEqual(
    win.document.getElementById('welcome').style.display,
    '',
    'the welcome stays up',
  );
  win.close();
  console.log('  ok - + on a chat that is still new keeps it');
}

function testPlusOnNewChatKeepsItsDraft() {
  const {win} = makePage();
  const boot = activeId(win);
  assert.strictEqual(composer(win).value, '', 'the composer boots empty');
  composer(win).value = 'half-typed prompt';

  clickPlus(win);

  assert.strictEqual(activeId(win), boot);
  assert.strictEqual(composer(win).value, 'half-typed prompt');
  win.close();
  console.log('  ok - + on a new chat keeps the draft in place');
}

function testPlusOnUsedChatOpensATabWhenNoneIsNew() {
  const {win, posted} = makePage();
  const boot = activeId(win);
  useActiveChat(win);
  posted.length = 0;

  clickPlus(win);

  const fresh = activeId(win);
  assert.notStrictEqual(fresh, boot, 'a tab opens');
  assert.strictEqual(
    win._testApi.openTabs().find(t => t.id === fresh).title,
    'new chat',
  );
  assert.ok(
    posted.some(m => m.type === 'newChat' && m.tabId === fresh),
    'the tab is registered with the daemon',
  );
  assert.deepStrictEqual(
    chatIds(win),
    [fresh],
    'the idle chat left behind is retired',
  );
  win.close();
  console.log('  ok - + on a used chat opens a tab when no chat is new');
}

function testPlusOnUsedChatBringsAnExistingNewChatForward() {
  const {win, posted} = makePage();
  const boot = activeId(win);
  useActiveChat(win, 'boot task');
  // Register the boot tab so a later snapshot can retire it, and
  // mirror a new chat opened in another browser.
  snapshot(win, [{tabId: 'other-browser-new', title: 'new chat'}]);
  assert.deepStrictEqual(chatIds(win), [boot, 'other-browser-new']);
  assert.strictEqual(activeId(win), boot, 'the mirrored tab stays behind');
  posted.length = 0;

  clickPlus(win);

  assert.strictEqual(
    activeId(win),
    'other-browser-new',
    'the existing new chat comes forward',
  );
  assert.ok(
    !posted.some(m => m.type === 'newChat'),
    'no second new chat is registered',
  );
  assert.deepStrictEqual(
    chatIds(win),
    ['other-browser-new'],
    'the idle chat left behind is retired',
  );
  assert.strictEqual(
    win.document.getElementById('welcome').style.display,
    '',
    'the new chat shows the welcome',
  );
  win.close();
  console.log('  ok - + on a used chat brings an existing new chat forward');
}

function testPlusMovesTheDraftToTheNewChatBroughtForward() {
  const {win} = makePage();
  useActiveChat(win);
  snapshot(win, [{tabId: 'spare', title: 'new chat'}]);
  composer(win).value = 'carry me';

  clickPlus(win);

  assert.strictEqual(activeId(win), 'spare');
  assert.strictEqual(composer(win).value, 'carry me', 'the draft moved');
  assert.deepStrictEqual(
    chatIds(win),
    ['spare'],
    'the draft moved, so the chat left behind had nothing to keep',
  );
  win.close();
  console.log('  ok - + moves the draft into the new chat it brings forward');
}

/** The names on the composer's attachment chips. */
function chipNames(win) {
  return Array.from(
    win.document.querySelectorAll('#file-chips .file-chip'),
    c => c.textContent.replace(/\u00d7$/, '').trim(),
  );
}

/** Paste a small PNG named *name* into the composer and wait for its chip. */
async function attachPng(win, name) {
  paste(
    win,
    new win.File([new Uint8Array([137, 80, 78, 71])], name, {
      type: 'image/png',
    }),
  );
  await settle(() => !chipPending(win, name));
}

// The draft "+" carries over is the text AND the attachments: a chat
// left behind with an unsent image must not take it down with its tab.
async function testPlusCarriesTheAttachmentsWithTheDraft() {
  const {win} = makePage();
  const boot = activeId(win);
  useActiveChat(win);
  await attachPng(win, 'draft.png');
  composer(win).value = 'describe it';
  assert.deepStrictEqual(chipNames(win), ['draft.png']);

  clickPlus(win);

  const fresh = activeId(win);
  assert.notStrictEqual(fresh, boot);
  assert.strictEqual(composer(win).value, 'describe it', 'the text moved');
  assert.deepStrictEqual(
    chipNames(win),
    ['draft.png'],
    'BUG - the attachment did not move with the draft',
  );
  assert.deepStrictEqual(
    chatIds(win),
    [fresh],
    'the chat left behind is retired',
  );
  // The chip is the new chat's own: it survives a switch away and back.
  snapshot(win, [{tabId: 'spare', title: 'new chat'}]);
  win._testApi.switchToTab('spare');
  assert.deepStrictEqual(chipNames(win), []);
  win._testApi.switchToTab(fresh);
  assert.deepStrictEqual(chipNames(win), ['draft.png']);

  // An attachment without text is a draft too: the chat keeps it when
  // "+" brings forward a new chat that has its own draft...
  useActiveChat(win, 'second task');
  win._testApi.switchToTab('spare');
  composer(win).value = 'spare draft';
  win._testApi.switchToTab(fresh);
  composer(win).value = '';
  clickPlus(win);
  assert.strictEqual(activeId(win), 'spare');
  assert.strictEqual(composer(win).value, 'spare draft');
  assert.deepStrictEqual(chipNames(win), []);
  assert.deepStrictEqual(
    chatIds(win),
    [fresh, 'spare'],
    'BUG - the chat holding an unsent attachment was retired',
  );
  // ...and the attachment moves with the text into a new chat without one.
  composer(win).value = '';
  win._testApi.switchToTab(fresh);
  assert.deepStrictEqual(chipNames(win), ['draft.png']);
  clickPlus(win);
  assert.strictEqual(activeId(win), 'spare');
  assert.deepStrictEqual(chipNames(win), ['draft.png'], 'the chip moved');
  assert.deepStrictEqual(chatIds(win), ['spare']);
  win.close();
  console.log('  ok - + carries the attachments with the draft');
}

function testPlusKeepsTheNewChatsOwnDraftAndTheChatLeftBehind() {
  const {win} = makePage();
  const boot = activeId(win);
  // Draft something in the boot chat, open a new chat with "+" (the
  // draft moves along), then come back and give the boot chat a task
  // and a second draft.
  composer(win).value = 'spare draft';
  useActiveChat(win);
  clickPlus(win);
  const spare = activeId(win);
  assert.notStrictEqual(spare, boot);
  assert.strictEqual(composer(win).value, 'spare draft');
  // The boot chat was idle and its draft moved, so it was retired;
  // open it again from the Chats panel path with a task of its own.
  send(win, {type: 'tabs_state', tabs: [{tabId: spare, title: 'new chat'}]});
  win._testApi.createNewTab();
  const second = activeId(win);
  useActiveChat(win, 'second task');
  composer(win).value = 'second draft';

  clickPlus(win);

  assert.strictEqual(activeId(win), spare, 'the new chat comes forward');
  assert.strictEqual(
    composer(win).value,
    'spare draft',
    'the new chat keeps its own draft',
  );
  assert.deepStrictEqual(
    chatIds(win).sort(),
    [second, spare].sort(),
    'the chat left behind keeps its draft, so it stays open',
  );
  win.close();
  console.log(
    '  ok - + leaves a drafted chat open when the new chat has a draft',
  );
}

function testPlusSkipsAChatWhoseStatusIsUnknown() {
  const {win} = makePage();
  const boot = activeId(win);
  useActiveChat(win);
  // A chat mirrored WITH a chat id ran a task somewhere: never a new chat.
  snapshot(win, [{tabId: 'ran-elsewhere', title: 'deploy', chatId: 'c-9'}]);

  clickPlus(win);

  const fresh = activeId(win);
  assert.notStrictEqual(fresh, 'ran-elsewhere');
  assert.notStrictEqual(fresh, boot);
  assert.ok(chatIds(win).includes('ran-elsewhere'), 'the used chat stays');
  win.close();
  console.log('  ok - + never reuses a chat that ran a task elsewhere');
}

function testPlusSkipsAChatWithAPendingPrompt() {
  const {win} = makePage();
  const boot = activeId(win);
  // Submit from the boot chat: the prompt is unacked until the daemon
  // echoes it, so the chat is busy and not new.
  composer(win).value = 'run this';
  win.document
    .getElementById('send-btn')
    .dispatchEvent(new win.MouseEvent('click', {bubbles: true}));

  clickPlus(win);

  const fresh = activeId(win);
  assert.notStrictEqual(fresh, boot, 'a submitted chat is not reused');
  assert.ok(chatIds(win).includes(boot), 'a submitted chat is not retired');
  win.close();
  console.log('  ok - + never reuses a chat whose prompt is in flight');
}

// W3 audit 2026-12-13: "+" on a sub-agent's tab moved that tab's draft
// and then retired the whole group, the parent's own unsent draft with
// it.  A draft in any tab of the group keeps the group.
function testPlusFromASubagentKeepsTheParentsDraft() {
  for (const spare of [[], [{tabId: 'spare', title: 'new chat'}]]) {
    const {win, posted} = makePage();
    const parent = activeId(win);
    useActiveChat(win, 'parent task');
    snapshot(win, spare);
    send(win, {
      type: 'openSubagentTab',
      tab_id: 'sub-1',
      parent_tab_id: parent,
      description: 'sub work',
      task_id: 'task-9',
      isSubagentTab: true,
    });
    composer(win).value = 'the parent keeps this';
    win._testApi.switchToTab('sub-1');
    send(win, {type: 'status', tabId: 'sub-1', running: false});
    composer(win).value = 'carry me';
    posted.length = 0;

    clickPlus(win);

    assert.strictEqual(composer(win).value, 'carry me', 'its draft moved');
    assert.ok(
      !posted.some(m => m.type === 'closeTab'),
      'BUG - the group was retired with the draft of its parent',
    );
    win._testApi.switchToTab(parent);
    assert.strictEqual(composer(win).value, 'the parent keeps this');
    win.close();
  }
  console.log("  ok - + on a sub-agent's tab keeps the parent's own draft");
}

// W3 audit 2026-12-13: while a chat asks a question its composer is the
// answer box, and the prompt typed before waits beside it with its
// files.  "+" took the answer along as the new chat's prompt, and the
// files with it.  All three stay with the chat that asks.
async function testPlusLeavesAnAnswerWithItsQuestion() {
  for (const spare of [[], [{tabId: 'spare', title: 'new chat'}]]) {
    const {win} = makePage();
    const asking = activeId(win);
    useActiveChat(win, 'asking task');
    snapshot(win, spare);
    composer(win).value = 'parked prompt';
    await attachPng(win, 'parked.png');
    send(win, {type: 'askUser', tabId: asking, question: 'Which one?'});
    composer(win).value = 'my answer';

    clickPlus(win);

    assert.notStrictEqual(activeId(win), asking, 'a new chat is on screen');
    assert.strictEqual(composer(win).value, '', 'BUG - the answer is a prompt');
    assert.deepStrictEqual(chipNames(win), [], 'BUG - the files left');
    win._testApi.switchToTab(asking);
    assert.strictEqual(composer(win).value, 'my answer');
    // Answered elsewhere: the prompt is back under it, with its file.
    send(win, {type: 'askUserDone', tabId: asking});
    assert.strictEqual(composer(win).value, 'my answer\nparked prompt');
    assert.deepStrictEqual(chipNames(win), ['parked.png']);
    win.close();
  }
  console.log('  ok - + leaves an answer, its parked prompt and files behind');
}

async function main() {
  testPlusOnNewChatKeepsIt();
  testPlusOnNewChatKeepsItsDraft();
  testPlusOnUsedChatOpensATabWhenNoneIsNew();
  testPlusOnUsedChatBringsAnExistingNewChatForward();
  testPlusMovesTheDraftToTheNewChatBroughtForward();
  await testPlusCarriesTheAttachmentsWithTheDraft();
  testPlusKeepsTheNewChatsOwnDraftAndTheChatLeftBehind();
  testPlusSkipsAChatWhoseStatusIsUnknown();
  testPlusSkipsAChatWithAPendingPrompt();
  testPlusFromASubagentKeepsTheParentsDraft();
  await testPlusLeavesAnAnswerWithItsQuestion();
  console.log('\n11 passed, 0 failed');
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
