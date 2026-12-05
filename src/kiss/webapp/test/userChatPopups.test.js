// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// E2E tests for the pop-ups and the thread pane of the user chat's
// view (media/userChat.js): the emoji picker (for a reaction and for a
// composer), the dialog that asks before a message is deleted, the
// dialog that makes a snippet, copying a message's text, the thread
// pane from its opening to its closing, and what presses and keys do
// in general while one of these is open.  The real modules run in a
// jsdom page (userChat_helpers.js), driven through
// UserChatView.create, the view's `event` and `dispose`, and the DOM.

const assert = require('assert');
const {
  ME,
  PEER,
  CONVERSATION,
  makePage,
  openChat,
  flush,
  layout,
  dispatch,
  press,
  key,
  type,
  fileOf,
  choose,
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
} = require('./userChat_helpers');

// The categories of the emoji picker, in the order of its tabs.
const CATEGORIES = [
  'Smileys & Emotion',
  'People & Body',
  'Animals & Nature',
  'Food & Drink',
  'Travel & Places',
  'Activities',
  'Objects',
  'Symbols',
  'Flags',
];
// How far under one another `sectioned` puts the titles of the categories.
const SECTION_PX = 400;

/** The element that has the focus. */
function focused(page) {
  return page.doc.activeElement;
}

/**
 * Press `target` with a pointer as a browser does (a click of jsdom
 * leaves the focus alone): the focus goes to the nearest thing
 * around `target` that takes it, or off to the page when nothing
 * there does; then comes the click.
 */
function pointAt(page, target) {
  const doc = page.doc;
  doc.activeElement.blur();
  for (let node = target; node !== doc.body; node = node.parentElement) {
    node.focus();
    if (doc.activeElement === node) break;
  }
  press(page, target);
}

/** The emoji picker of a chat while it is open, else null. */
function pickerOf(chat) {
  return chat.view.el.querySelector('.uc-picker');
}

/** The search box of the open picker. */
function searchOf(chat) {
  return pickerOf(chat).querySelector('.uc-picker-search');
}

/** The box of the open picker that holds the emoji and scrolls. */
function gridOf(chat) {
  return pickerOf(chat).querySelector('.uc-picker-grid');
}

/**
 * For makePage's `before`: the titles in the picker's grid stand
 * SECTION_PX under one another, the first at its top (jsdom lays
 * nothing out).
 */
function sectioned(win) {
  Object.defineProperty(win.HTMLElement.prototype, 'offsetTop', {
    configurable: true,
    get() {
      const titles = this.parentNode.querySelectorAll('.uc-picker-title');
      const at = Array.prototype.indexOf.call(titles, this);
      return Math.max(0, at) * SECTION_PX;
    },
  });
}

/** The user scrolls the open picker's grid to `top`. */
function scrollGrid(chat, top) {
  gridOf(chat).scrollTop = top;
  dispatch(chat.page, gridOf(chat), new chat.page.win.Event('scroll'));
}

/**
 * The categories whose tabs of the open picker say that they are
 * pressed.  Every other tab says that it is not.
 */
function pressedTabs(chat) {
  const tabs = Array.from(pickerOf(chat).querySelectorAll('.uc-picker-tab'));
  const state = tab => tab.getAttribute('aria-pressed');
  const pressed = tabs.filter(tab => state(tab) === 'true');
  const others = tabs.filter(tab => state(tab) === 'false');
  assert.strictEqual(pressed.length + others.length, tabs.length);
  return pressed.map(tab => tab.title);
}

/** The titles the open picker shows over its emoji, top to bottom. */
function titles(chat) {
  return Array.from(
    pickerOf(chat).querySelectorAll('.uc-picker-title'),
    title => title.textContent,
  );
}

/** The emoji buttons of the open picker, in order. */
function cells(chat) {
  return Array.from(pickerOf(chat).querySelectorAll('.uc-picker-cell'));
}

/** The emoji the open picker shows, in order. */
function chars(chat) {
  return cells(chat).map(cell => cell.textContent);
}

/** The open picker's button of the emoji `char`. */
function cell(chat, char) {
  return cells(chat).find(c => c.textContent === char);
}

/**
 * The emoji of the open picker that the Tab key stops at.  Every
 * other emoji says that the key passes it by.
 */
function tabStops(chat) {
  const all = cells(chat);
  const stops = all.filter(c => c.getAttribute('tabindex') === '0');
  const passed = all.filter(c => c.getAttribute('tabindex') === '-1');
  assert.strictEqual(stops.length + passed.length, all.length);
  return stops;
}

/** The reactions a row shows: [emoji, count, whether it is the user's]. */
function pills(row) {
  return Array.from(
    row.querySelectorAll('.uc-reaction:not(.uc-reaction-add)'),
    pill => [
      pill.querySelector('.uc-reaction-emoji').textContent,
      pill.querySelector('.uc-reaction-count').textContent,
      pill.getAttribute('aria-pressed'),
    ],
  );
}

/** The command that puts the user's reaction on a message, or takes it off. */
function react(id, emoji, on) {
  return {
    type: 'userChatReact',
    conversation: CONVERSATION,
    message: id,
    emoji,
    on,
  };
}

/** A chat of two messages of the peer, with nothing sent left to take. */
function twoMessages(page) {
  const chat = openChat(page, {messages: [message(1), message(2)]});
  take(chat);
  return chat;
}

/** A chat whose second message is the user's own ("mine"). */
function withOwnMessage(page, fields) {
  const own = message(2, Object.assign({sender: ME, text: 'mine'}, fields));
  const chat = openChat(page, {messages: [message(1), own]});
  take(chat);
  return chat;
}

/** The dialog of a chat while one is open, else null. */
function dialogOf(chat) {
  return chat.view.el.querySelector('.uc-dialog');
}

/** The button of the open dialog that is called `name`. */
function named(chat, name) {
  return Array.from(dialogOf(chat).querySelectorAll('button')).find(
    b => b.textContent === name,
  );
}

/** The title that names the open dialog (its aria-labelledby). */
function dialogTitle(chat) {
  const dialog = dialogOf(chat);
  const title = chat.page.doc.getElementById(
    dialog.getAttribute('aria-labelledby'),
  );
  assert.ok(dialog.contains(title));
  return title.textContent;
}

/** The fields of the open snippet dialog. */
function snippetFields(chat) {
  const dialog = dialogOf(chat);
  return {
    title: dialog.querySelector('input'),
    language: dialog.querySelector('select'),
    text: dialog.querySelector('textarea'),
    error: dialog.querySelector('.uc-dialog-error'),
  };
}

/**
 * Make a snippet with the snippet button of a pane's composer: fill
 * the dialog in and confirm it.
 */
function addSnippet(chat, pane, title, language, text) {
  const page = chat.page;
  press(page, button(chat[pane].el, 'snippet'));
  const fields = snippetFields(chat);
  type(page, fields.title, title);
  fields.language.value = language;
  dispatch(
    page,
    fields.language,
    new page.win.Event('change', {bubbles: true}),
  );
  type(page, fields.text, text);
  press(page, named(chat, 'Add to the message'));
}

/** The names on the chips of the files a pane's composer holds. */
function chips(chat, pane) {
  return Array.from(
    chat[pane].el.querySelectorAll('.uc-chip-name'),
    name => name.textContent,
  );
}

/** What the view says in passing, in its status line. */
function said(chat) {
  const say = chat.view.el.querySelector('.uc-say');
  assert.strictEqual(say.getAttribute('role'), 'status');
  return say.textContent;
}

/**
 * What the buttons of a row's bar do, in order.  The ones in
 * brackets carry the class of those that the stylesheet leaves to
 * the menu of a narrow bar.
 */
function barOf(row) {
  return Array.from(row.querySelectorAll('.uc-bar button'), b =>
    b.classList.contains('uc-bar-rest') ? `(${b.dataset.act})` : b.dataset.act,
  );
}

/** The menu of a message's bar while it is open, else null. */
function menuOf(chat) {
  return chat.view.el.querySelector('.uc-menu');
}

/** The items of the open menu, in order. */
function items(chat) {
  return Array.from(menuOf(chat).querySelectorAll('[role="menuitem"]'));
}

/**
 * Open the menu of message `id` with the More button of its bar and
 * choose the item called `name`: the menu closes.
 */
function chooseFromMenu(chat, id, name) {
  press(chat.page, button(rowOf(chat, id), 'more'));
  press(
    chat.page,
    items(chat).find(item => item.textContent === name),
  );
  assert.strictEqual(menuOf(chat), null, name);
}

/** `value` and all it holds, read-only: what a view wrote into it would reach the next test. */
function frozen(value) {
  if (value && typeof value === 'object') Object.values(value).forEach(frozen);
  return Object.freeze(value);
}

// A conversation whose first message has a thread of two replies,
// written before the newest message of the conversation (9).  The
// tests share these messages, so they are read-only.
const ROOT = frozen(message(1, {replies: 2, last_reply: message(4).ts}));
const REPLIES = frozen([
  message(3, {thread: 1}),
  message(4, {thread: 1, sender: ME, text: 'my reply'}),
]);
const THREAD = frozen([ROOT].concat(REPLIES));
const OWN = frozen(message(2, {sender: ME, text: 'mine'}));

/** A chat with a thread under its first message; nothing sent is left to take. */
function threadChat(page) {
  const chat = openChat(page, {messages: [ROOT, OWN, message(9)]});
  take(chat);
  return chat;
}

/** The command that asks for the page of the thread of `root` before `before`. */
function threadPage(root, before) {
  return {
    type: 'userChatHistory',
    conversation: CONVERSATION,
    before,
    thread: root,
  };
}

/**
 * The daemon's answer with a page of the thread of `root`.  It says
 * that the user has read the newest message of the conversation (9),
 * in an object of its own: the view keeps it and writes to it.
 */
function threadAnswer(root, messages, fields) {
  const read = {[ME]: 9};
  return history(Object.assign({thread: root, messages, read}, fields));
}

/**
 * Open the thread of message `id` with its "Reply in thread" button
 * and answer with `messages`: the root, then its replies.
 */
function openThread(chat, id, messages) {
  press(chat.page, button(rowOf(chat, id), 'thread'));
  assert.deepStrictEqual(take(chat), [threadPage(id, 0)]);
  chat.view.event(threadAnswer(id, messages));
}

/**
 * The event that follows the event of a reply sent or deleted: the
 * root `m` of its thread, changed for the time `rev`, counts
 * `replies` replies, the last of them written at `last`.
 */
function rootEvent(m, rev, replies, last) {
  return chatEvent(
    'edit',
    Object.assign({}, m, {rev, replies, last_reply: last}),
  );
}

/** Close the open thread with its close button. */
function closeThread(chat) {
  press(chat.page, button(chat.thread.el, 'threadClose'));
}

/** The line under the root of the open thread ("2 replies"); '' when it has none. */
function repliesLine(chat, root) {
  const next = rowOf(chat, root, 'thread').nextElementSibling;
  return next && next.classList.contains('uc-divider') ? next.textContent : '';
}

/** What the thread link of a message of the main list says; '' when it has none. */
function repliesLink(chat, id) {
  const link = rowOf(chat, id).querySelector('.uc-thread-link');
  return link ? link.firstChild.textContent : '';
}

/** What stands over the first message of a pane. */
function topOf(chat, pane) {
  return chat[pane].list.querySelector('.uc-top');
}

function testReactButtonOpensThePicker() {
  const page = makePage();
  const chat = twoMessages(page);
  assert.strictEqual(pickerOf(chat), null);
  press(page, button(rowOf(chat, 1), 'pick'));

  // A dialog with a name, and a search box that has the focus.
  const picker = pickerOf(chat);
  assert.strictEqual(picker.getAttribute('role'), 'dialog');
  assert.strictEqual(picker.getAttribute('aria-label'), 'Emoji');
  const search = searchOf(chat);
  assert.strictEqual(search.type, 'search');
  assert.strictEqual(search.placeholder, 'Search emoji');
  assert.strictEqual(search.getAttribute('aria-label'), 'Search emoji');
  assert.strictEqual(search.value, '');
  assert.strictEqual(focused(page), search);

  // A tab per category, named by it and showing its first emoji.
  const categories = plain(page.win.UserChatEmoji.categories());
  assert.deepStrictEqual(
    categories.map(category => category.name),
    CATEGORIES,
  );
  assert.deepStrictEqual(
    Array.from(picker.querySelectorAll('.uc-picker-tab'), tab => [
      tab.textContent,
      tab.title,
      tab.getAttribute('aria-label'),
    ]),
    categories.map(c => [c.emoji[0].char, c.name, c.name]),
  );

  // Every emoji of every category, under the category's title.
  assert.deepStrictEqual(
    Array.from(gridOf(chat).children, node =>
      node.classList.contains('uc-picker-title')
        ? node.textContent
        : Array.from(node.children, c => c.textContent),
    ),
    categories.flatMap(c => [c.name, c.emoji.map(e => e.char)]),
  );
  const first = cells(chat)[0];
  assert.strictEqual(first.textContent, '😀');
  assert.strictEqual(first.title, ':grinning:');
  assert.strictEqual(first.getAttribute('aria-label'), 'grinning');
  const smiling = cell(chat, '🙂');
  assert.strictEqual(smiling.title, ':slightly_smiling_face:');
  assert.strictEqual(
    smiling.getAttribute('aria-label'),
    'slightly smiling face',
  );
  // Opening it sends nothing.
  assert.deepStrictEqual(take(chat), []);
}

function testPickedEmojiBecomesAReaction() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [
      message(1, {
        reactions: [
          {emoji: '👍', users: [ME, PEER]},
          {emoji: '😀', users: [ME]},
        ],
      }),
      message(2),
    ],
  });
  take(chat);

  // The react button of the bar: the emoji is shown at once.
  const second = rowOf(chat, 2);
  press(page, button(second, 'pick'));
  press(page, cell(chat, '🎉'));
  assert.strictEqual(pickerOf(chat), null);
  assert.deepStrictEqual(take(chat), [react(2, '🎉', true)]);
  assert.deepStrictEqual(pills(second), [['🎉', '1', 'true']]);
  assert.ok(second.contains(focused(page)));

  // The button after the pills opens the picker for its message.  An
  // emoji the user had reacted with is taken off: the peer's stays.
  const first = rowOf(chat, 1);
  press(page, first.querySelector('.uc-reaction-add'));
  press(page, cell(chat, '👍'));
  assert.deepStrictEqual(take(chat), [react(1, '👍', false)]);
  assert.deepStrictEqual(pills(first), [
    ['👍', '1', 'false'],
    ['😀', '1', 'true'],
  ]);
  // The last reaction with an emoji takes its pill away.
  press(page, first.querySelector('.uc-reaction-add'));
  press(page, cell(chat, '😀'));
  assert.deepStrictEqual(take(chat), [react(1, '😀', false)]);
  assert.deepStrictEqual(pills(first), [['👍', '1', 'false']]);
}

function testComposerEmojiGoesToTheCaret() {
  const page = makePage();
  const chat = twoMessages(page);
  const input = chat.main.input;
  const emoji = button(chat.main.el, 'emoji');
  const send = button(chat.main.el, 'send');

  // Into an empty box: there is something to send now.
  assert.strictEqual(send.disabled, true);
  press(page, emoji);
  assert.strictEqual(focused(page), searchOf(chat));
  press(page, cell(chat, '🎉'));
  assert.strictEqual(pickerOf(chat), null);
  assert.strictEqual(input.value, '🎉');
  assert.strictEqual(focused(page), input);
  assert.strictEqual(send.disabled, false);

  // In place of the selection, the caret after it.
  type(page, input, 'hello world');
  input.setSelectionRange(6, 11);
  take(chat);
  press(page, emoji);
  press(page, cell(chat, '😀'));
  assert.strictEqual(input.value, 'hello 😀');
  assert.strictEqual(input.selectionStart, 8);
  assert.strictEqual(input.selectionEnd, 8);
  assert.strictEqual(focused(page), input);

  // At the caret, with nothing selected.
  input.setSelectionRange(0, 0);
  press(page, emoji);
  press(page, cell(chat, '👍'));
  assert.strictEqual(input.value, '👍hello 😀');
  assert.strictEqual(input.selectionStart, 2);
  // An emoji for the text box is not a reaction to anything.
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(pills(rowOf(chat, 1)), []);
}

function testSearchShowsWhatItFinds() {
  const page = makePage();
  const chat = twoMessages(page);
  const emoji = page.win.UserChatEmoji;
  press(page, button(rowOf(chat, 1), 'pick'));
  const search = searchOf(chat);
  const all = cells(chat).length;

  // The emoji called exactly so first, then the others it finds.
  type(page, search, 'grin');
  assert.deepStrictEqual(titles(chat), ['Results']);
  assert.deepStrictEqual(
    chars(chat),
    plain(emoji.search('grin', 64)).map(e => e.char),
  );
  const found = cells(chat)[0];
  assert.strictEqual(found.textContent, '😁');
  assert.strictEqual(found.title, ':grin:');

  // Spaces around what was typed do not count: the results stay.
  type(page, search, '  grin ');
  assert.strictEqual(cells(chat)[0], found);
  // Capitals find the same.
  type(page, search, 'GRIN');
  assert.strictEqual(chars(chat)[0], '😁');
  assert.strictEqual(chars(chat).length, emoji.search('grin', 64).length);

  // An emoji is called what was typed of it: its other name here.
  type(page, search, 'satisfied');
  assert.strictEqual(cells(chat)[0].textContent, '😆');
  assert.strictEqual(cells(chat)[0].title, ':satisfied:');
  assert.strictEqual(cells(chat)[0].getAttribute('aria-label'), 'satisfied');

  // At most 64 of them.
  assert.ok(emoji.search('e', 1000).length > 64);
  type(page, search, 'e');
  assert.deepStrictEqual(titles(chat), ['Results']);
  assert.deepStrictEqual(
    chars(chat),
    plain(emoji.search('e', 64)).map(e => e.char),
  );
  assert.strictEqual(chars(chat).length, 64);

  // None.
  type(page, search, 'no such emoji');
  assert.deepStrictEqual(titles(chat), []);
  assert.deepStrictEqual(chars(chat), []);
  const none = gridOf(chat).firstChild;
  assert.ok(none.classList.contains('uc-picker-none'));
  assert.strictEqual(gridOf(chat).textContent, 'No emoji is called that.');

  // An empty box, or one of spaces, shows the categories again.
  type(page, search, '   ');
  assert.deepStrictEqual(titles(chat), CATEGORIES);
  assert.strictEqual(cells(chat).length, all);
  assert.deepStrictEqual(take(chat), []);
}

function testCategoryTabScrollsToItsTitle() {
  const page = makePage({before: sectioned});
  const chat = twoMessages(page);
  press(page, button(rowOf(chat, 1), 'pick'));
  const search = searchOf(chat);
  const grid = gridOf(chat);
  const tabs = pickerOf(chat).querySelectorAll('.uc-picker-tab');
  // The pressed tab is that of the category at the top of the grid.
  assert.deepStrictEqual(pressedTabs(chat), ['Smileys & Emotion']);
  assert.strictEqual(grid.children[6].textContent, 'Food & Drink');
  assert.strictEqual(tabs[3].title, 'Food & Drink');
  press(page, tabs[3]);
  assert.strictEqual(grid.scrollTop, 3 * SECTION_PX);
  assert.deepStrictEqual(pressedTabs(chat), ['Food & Drink']);
  assert.ok(pickerOf(chat));

  // The user scrolls the grid: a category is at its top from the
  // pixel before its title on (a browser may put the grid a part of
  // a pixel short of where a tab sent it).
  scrollGrid(chat, 2 * SECTION_PX - 2);
  assert.deepStrictEqual(pressedTabs(chat), ['People & Body']);
  scrollGrid(chat, 2 * SECTION_PX - 1);
  assert.deepStrictEqual(pressedTabs(chat), ['Animals & Nature']);
  scrollGrid(chat, 9 * SECTION_PX);
  assert.deepStrictEqual(pressedTabs(chat), ['Flags']);
  // A list of messages that is scrolled is not the picker's.
  dispatch(page, chat.main.scroll, new page.win.Event('scroll'));
  assert.deepStrictEqual(pressedTabs(chat), ['Flags']);

  // While a search is shown no tab is pressed, scrolled or not.
  type(page, search, 'grin');
  assert.deepStrictEqual(pressedTabs(chat), []);
  scrollGrid(chat, 99);
  assert.deepStrictEqual(pressedTabs(chat), []);

  // A tab ends a search: the categories are back, at the tab's title.
  press(page, tabs[0]);
  assert.strictEqual(search.value, '');
  assert.deepStrictEqual(titles(chat), CATEGORIES);
  assert.strictEqual(grid.scrollTop, 0);
  assert.deepStrictEqual(pressedTabs(chat), ['Smileys & Emotion']);

  // So does emptying the search box, where the grid stands then.
  type(page, search, 'grin');
  grid.scrollTop = SECTION_PX;
  type(page, search, '');
  assert.deepStrictEqual(pressedTabs(chat), ['People & Body']);

  // Opened again the picker is at its top.
  key(page, search, 'Escape');
  press(page, button(rowOf(chat, 1), 'pick'));
  assert.deepStrictEqual(pressedTabs(chat), ['Smileys & Emotion']);
  assert.deepStrictEqual(take(chat), []);
}

function testKeysInTheSearchBox() {
  const page = makePage();
  const chat = twoMessages(page);
  press(page, button(rowOf(chat, 1), 'pick'));
  const search = searchOf(chat);

  // What is typed, and the caret's keys, are the box's own.
  assert.strictEqual(key(page, search, 'g').defaultPrevented, false);
  assert.strictEqual(key(page, search, 'ArrowLeft').defaultPrevented, false);
  assert.strictEqual(key(page, search, 'ArrowUp').defaultPrevented, false);
  assert.strictEqual(focused(page), search);

  // Down goes to the first emoji.
  const down = key(page, search, 'ArrowDown');
  assert.strictEqual(down.defaultPrevented, true);
  assert.strictEqual(focused(page), cells(chat)[0]);

  // With nothing found there is nothing to go to, or to pick.
  type(page, search, 'no such emoji');
  assert.strictEqual(key(page, search, 'ArrowDown').defaultPrevented, false);
  assert.strictEqual(key(page, search, 'Enter').defaultPrevented, false);
  assert.strictEqual(focused(page), search);
  assert.ok(pickerOf(chat));
  assert.deepStrictEqual(take(chat), []);

  // Enter picks the first emoji found.
  type(page, search, 'tada');
  const enter = key(page, search, 'Enter');
  assert.strictEqual(enter.defaultPrevented, true);
  assert.strictEqual(pickerOf(chat), null);
  assert.deepStrictEqual(take(chat), [react(1, '🎉', true)]);
  assert.deepStrictEqual(pills(rowOf(chat, 1)), [['🎉', '1', 'true']]);
}

function testArrowKeysMoveAmongTheEmoji() {
  const page = makePage();
  const chat = twoMessages(page);
  press(page, button(rowOf(chat, 1), 'pick'));
  const search = searchOf(chat);
  const all = cells(chat);

  // By one, and by a row of eight.
  all[0].focus();
  const moves = [
    ['ArrowRight', 1],
    ['ArrowDown', 9],
    ['ArrowLeft', 8],
    ['ArrowUp', 0],
  ];
  for (const [name, at] of moves) {
    const ev = key(page, focused(page), name);
    assert.strictEqual(ev.defaultPrevented, true, name);
    assert.strictEqual(focused(page), all[at], name);
  }

  // Up from the first row, and left of the first emoji, is the search box.
  all[5].focus();
  key(page, all[5], 'ArrowUp');
  assert.strictEqual(focused(page), search);
  all[0].focus();
  key(page, all[0], 'ArrowLeft');
  assert.strictEqual(focused(page), search);

  // Past the end is the last emoji.
  const last = all[all.length - 1];
  all[all.length - 3].focus();
  key(page, all[all.length - 3], 'ArrowDown');
  assert.strictEqual(focused(page), last);
  const right = key(page, last, 'ArrowRight');
  assert.strictEqual(right.defaultPrevented, true);
  assert.strictEqual(focused(page), last);

  // Any other key on an emoji, and an arrow on a tab, is not the grid's.
  assert.strictEqual(key(page, last, 'x').defaultPrevented, false);
  assert.strictEqual(focused(page), last);
  const tab = pickerOf(chat).querySelector('.uc-picker-tab');
  tab.focus();
  assert.strictEqual(key(page, tab, 'ArrowRight').defaultPrevented, false);
  assert.strictEqual(focused(page), tab);
  assert.ok(pickerOf(chat));
}

function testEscapeClosesThePicker() {
  const page = makePage();
  const chat = twoMessages(page);
  const opener = button(rowOf(chat, 1), 'pick');

  // The focus goes back to the button that opened it.
  press(page, opener);
  const escape = key(page, searchOf(chat), 'Escape');
  assert.strictEqual(escape.defaultPrevented, true);
  assert.strictEqual(pickerOf(chat), null);
  assert.strictEqual(focused(page), opener);

  // The message changed meanwhile and its buttons were made again:
  // the focus goes to its row.
  press(page, opener);
  chat.view.event(
    chatEvent('react', message(1, {reactions: [{emoji: '👍', users: [PEER]}]})),
  );
  assert.strictEqual(opener.isConnected, false);
  assert.ok(pickerOf(chat));
  key(page, searchOf(chat), 'Escape');
  assert.strictEqual(pickerOf(chat), null);
  assert.strictEqual(focused(page), rowOf(chat, 1));

  // From anywhere in the picker; a composer's button gets the focus back.
  const emoji = button(chat.main.el, 'emoji');
  press(page, emoji);
  cells(chat)[3].focus();
  key(page, cells(chat)[3], 'Escape');
  assert.strictEqual(pickerOf(chat), null);
  assert.strictEqual(focused(page), emoji);
  assert.strictEqual(chat.main.input.value, '');
  assert.deepStrictEqual(take(chat), []);
}

function testPressOutsideClosesThePicker() {
  const page = makePage();
  const chat = twoMessages(page);
  const opener = button(rowOf(chat, 1), 'pick');

  // A press inside it, on what does nothing, leaves it open.
  press(page, opener);
  press(page, pickerOf(chat).querySelector('.uc-picker-title'));
  press(page, searchOf(chat));
  assert.ok(pickerOf(chat));

  // A press outside closes it; the focus is left where the press put it.
  press(page, rowOf(chat, 2).querySelector('.uc-body'));
  assert.strictEqual(pickerOf(chat), null);
  assert.notStrictEqual(focused(page), opener);

  // A press on the button that opened it closes it, and does not
  // open it again; the next press does.  The focus, which was in the
  // picker, is on that button: not every browser puts it there.
  press(page, opener);
  assert.ok(pickerOf(chat));
  press(page, opener.querySelector('.uc-icon'));
  assert.strictEqual(pickerOf(chat), null);
  assert.strictEqual(focused(page), opener);
  press(page, opener);
  assert.ok(pickerOf(chat));

  // A press on another control closes it and is that control's: the
  // picker is now the other message's.
  press(page, button(rowOf(chat, 2), 'pick'));
  assert.ok(pickerOf(chat));
  press(page, cell(chat, '🎉'));
  assert.deepStrictEqual(take(chat), [react(2, '🎉', true)]);
  assert.deepStrictEqual(pills(rowOf(chat, 1)), []);
}

function testTabStaysInsideThePicker() {
  const page = makePage();
  const chat = twoMessages(page);
  press(page, button(rowOf(chat, 1), 'pick'));
  const search = searchOf(chat);
  const all = cells(chat);
  const last = all[all.length - 1];

  // The grid is one stop of the Tab key, the picker's last: its
  // first emoji.  From the first control to it, and back.
  assert.deepStrictEqual(tabStops(chat), [all[0]]);
  const back = key(page, search, 'Tab', {shiftKey: true});
  assert.strictEqual(back.defaultPrevented, true);
  assert.strictEqual(focused(page), all[0]);
  const tab = key(page, all[0], 'Tab');
  assert.strictEqual(tab.defaultPrevented, true);
  assert.strictEqual(focused(page), search);

  // Between the two the browser moves the focus itself.
  assert.strictEqual(key(page, search, 'Tab').defaultPrevented, false);
  const inner = key(page, all[0], 'Tab', {shiftKey: true});
  assert.strictEqual(inner.defaultPrevented, false);
  assert.ok(pickerOf(chat));

  // The stop is the emoji that had the focus last: where an arrow
  // key went, or where anything else put the focus.
  all[0].focus();
  key(page, all[0], 'ArrowRight');
  assert.deepStrictEqual(tabStops(chat), [all[1]]);
  last.focus();
  assert.deepStrictEqual(tabStops(chat), [last]);
  key(page, last, 'Tab');
  assert.strictEqual(focused(page), search);
  key(page, search, 'Tab', {shiftKey: true});
  assert.strictEqual(focused(page), last);

  // Other emoji are shown: the stop is the first of them.
  type(page, search, 'grin');
  assert.deepStrictEqual(tabStops(chat), [cells(chat)[0]]);
  key(page, search, 'ArrowDown');
  key(page, focused(page), 'ArrowRight');
  assert.deepStrictEqual(tabStops(chat), [cells(chat)[1]]);

  // With nothing found the last control is the last tab.
  type(page, search, 'no such emoji');
  assert.deepStrictEqual(tabStops(chat), []);
  const tabs = pickerOf(chat).querySelectorAll('.uc-picker-tab');
  tabs[tabs.length - 1].focus();
  key(page, tabs[tabs.length - 1], 'Tab');
  assert.strictEqual(focused(page), search);

  // All emoji again, and a picker that is opened again: the first.
  type(page, search, '');
  assert.deepStrictEqual(tabStops(chat), [cells(chat)[0]]);
  cells(chat)[20].focus();
  assert.deepStrictEqual(tabStops(chat), [cells(chat)[20]]);
  key(page, focused(page), 'Escape');
  press(page, button(rowOf(chat, 1), 'pick'));
  assert.deepStrictEqual(tabStops(chat), [cells(chat)[0]]);
}

function testPickerIsPlacedByItsOpener() {
  const page = makePage();
  const chat = twoMessages(page);
  const opener = button(rowOf(chat, 1), 'pick');
  // The picker is made at its first use: it has its size from then on.
  press(page, opener);
  const picker = pickerOf(chat);
  key(page, searchOf(chat), 'Escape');
  layout(picker, {offsetHeight: 380, offsetWidth: 336});
  layout(chat.view.el, {rect: {top: 100, left: 50, width: 900, height: 700}});

  // [the opener's top and left on the page, the picker's top and left
  // in the view].  The opener is 28px high; the gap is 4px, and 8px
  // are kept free at the edges of the view.
  const places = [
    // Room above: its bottom is 4px over the opener, its left the opener's.
    [600, 200, '116px', '150px'],
    // Exactly room above.
    [492, 200, '8px', '150px'],
    // One pixel less: below, but not past the bottom edge.
    [491, 200, '312px', '150px'],
    // Below: its top is 4px under the opener.
    [150, 200, '82px', '150px'],
    // Not past the right edge, nor the left one.
    [600, 900, '116px', '556px'],
    [600, 52, '116px', '8px'],
  ];
  for (const [top, left, wantTop, wantLeft] of places) {
    layout(opener, {rect: {top, bottom: top + 28, left}});
    press(page, opener);
    const what = `opener at ${top}, ${left}`;
    assert.strictEqual(pickerOf(chat), picker, what);
    assert.strictEqual(
      picker.style.getPropertyValue('--uc-top'),
      wantTop,
      what,
    );
    assert.strictEqual(
      picker.style.getPropertyValue('--uc-left'),
      wantLeft,
      what,
    );
    key(page, searchOf(chat), 'Escape');
  }

  // A view smaller than the picker: at its top left corner.
  layout(chat.view.el, {rect: {top: 0, left: 0, width: 300, height: 300}});
  layout(opener, {rect: {top: 250, bottom: 278, left: 100}});
  press(page, opener);
  assert.strictEqual(picker.style.getPropertyValue('--uc-top'), '8px');
  assert.strictEqual(picker.style.getPropertyValue('--uc-left'), '8px');
}

function testPickerStartsEmptyEachTime() {
  const page = makePage();
  const chat = twoMessages(page);
  press(page, button(rowOf(chat, 1), 'pick'));
  type(page, searchOf(chat), 'grin');
  gridOf(chat).scrollTop = 300;
  key(page, searchOf(chat), 'Escape');

  // Opened again, by another button: no search, all emoji, from the top.
  press(page, button(chat.main.el, 'emoji'));
  assert.strictEqual(searchOf(chat).value, '');
  assert.deepStrictEqual(titles(chat), CATEGORIES);
  assert.strictEqual(gridOf(chat).scrollTop, 0);
  assert.strictEqual(focused(page), searchOf(chat));

  // Scrolled without a search: from the top again.
  gridOf(chat).scrollTop = 300;
  key(page, searchOf(chat), 'Escape');
  press(page, button(rowOf(chat, 2), 'pick'));
  assert.strictEqual(gridOf(chat).scrollTop, 0);
  assert.deepStrictEqual(titles(chat), CATEGORIES);
}

function testNoReactionToAMessageThatIsGone() {
  const page = makePage();
  const chat = twoMessages(page);

  // Deleted while the picker was open.
  press(page, button(rowOf(chat, 1), 'pick'));
  chat.view.event(
    chatEvent('delete', message(1, {text: '', deleted: page.now})),
  );
  assert.ok(rowOf(chat, 1).classList.contains('uc-deleted'));
  press(page, cell(chat, '🎉'));
  assert.strictEqual(pickerOf(chat), null);
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(pills(rowOf(chat, 1)), []);
  assert.strictEqual(focused(page), rowOf(chat, 1));

  // No longer in the list: the conversation was loaded again and its
  // newest page does not reach back to the message.
  press(page, button(rowOf(chat, 2), 'pick'));
  chat.view.event({type: 'userChatResync'});
  chat.view.event(opened({messages: [message(60), message(61)], more: true}));
  assert.strictEqual(rowOf(chat, 2), null);
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatOpen', peer: PEER},
    {type: 'userChatRead', conversation: CONVERSATION, message: 61},
  ]);
  press(page, cell(chat, '🎉'));
  assert.strictEqual(pickerOf(chat), null);
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(texts(chat), ['message 60', 'message 61']);
  // Neither the button that opened the picker nor its row is there to
  // go back to: the focus goes to the conversation's text box.
  assert.strictEqual(focused(page), chat.main.input);
}

function testDeleteAsksFirst() {
  const page = makePage();
  const chat = withOwnMessage(page);
  // Only the user's own message can be deleted.
  assert.strictEqual(button(rowOf(chat, 1), 'delete'), null);
  press(page, button(rowOf(chat, 2), 'delete'));

  const dialog = dialogOf(chat);
  assert.ok(dialog.parentNode.classList.contains('uc-backdrop'));
  assert.strictEqual(dialog.getAttribute('role'), 'dialog');
  assert.strictEqual(dialog.getAttribute('aria-modal'), 'true');
  assert.strictEqual(dialogTitle(chat), 'Delete this message?');
  assert.strictEqual(
    dialog.querySelector('.uc-dialog-text').textContent,
    'It is deleted for kim too, and it cannot be brought back.',
  );
  const buttons = Array.from(dialog.querySelectorAll('button'));
  assert.deepStrictEqual(
    buttons.map(b => b.textContent),
    ['Cancel', 'Delete'],
  );
  assert.ok(buttons[1].classList.contains('uc-btn-danger'));
  // The harmless answer has the focus.
  assert.strictEqual(focused(page), buttons[0]);

  // Nothing is deleted before the answer.
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(texts(chat), ['message 1', 'mine']);
}

function testDialogClosesWithoutDeleting() {
  const page = makePage();
  const chat = withOwnMessage(page);
  const opener = button(rowOf(chat, 2), 'delete');

  // A press inside the dialog, on what does nothing, leaves it open.
  press(page, opener);
  press(page, dialogOf(chat).querySelector('.uc-dialog-text'));
  assert.ok(dialogOf(chat));

  // Cancel: the focus goes back to where it came from.
  press(page, named(chat, 'Cancel'));
  assert.strictEqual(dialogOf(chat), null);
  assert.strictEqual(focused(page), opener);

  // Escape.
  press(page, opener);
  const escape = key(page, focused(page), 'Escape');
  assert.strictEqual(escape.defaultPrevented, true);
  assert.strictEqual(dialogOf(chat), null);
  assert.strictEqual(focused(page), opener);

  // A press on what is behind the dialog.
  press(page, opener);
  assert.notStrictEqual(focused(page), opener);
  press(page, chat.view.el.querySelector('.uc-backdrop'));
  assert.strictEqual(chat.view.el.querySelector('.uc-backdrop'), null);
  assert.strictEqual(focused(page), opener);

  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(texts(chat), ['message 1', 'mine']);
  assert.ok(!rowOf(chat, 2).classList.contains('uc-deleted'));
}

function testDeleteSendsAndShowsTheTombstone() {
  const page = makePage();
  const chat = withOwnMessage(page, {
    reactions: [{emoji: '👍', users: [PEER]}],
    previews: [{url: 'https://a.example/', title: 'A'}],
  });
  const row = rowOf(chat, 2);
  assert.deepStrictEqual(pills(row), [['👍', '1', 'false']]);
  press(page, button(row, 'delete'));
  press(page, named(chat, 'Delete'));

  assert.strictEqual(dialogOf(chat), null);
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatDelete', conversation: CONVERSATION, message: 2},
  ]);
  // At once: the tombstone, and nothing of the message left with it.
  assert.ok(row.classList.contains('uc-deleted'));
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'This message was deleted.',
  ]);
  assert.deepStrictEqual(pills(row), []);
  assert.strictEqual(row.querySelector('.uc-preview'), null);
  assert.strictEqual(row.querySelector('.uc-bar').children.length, 0);
  // The button that opened the dialog is gone with the rest: the row
  // has the focus.
  assert.strictEqual(focused(page), row);

  // The event of the deletion changes nothing more.
  chat.view.event(
    chatEvent('delete', message(2, {sender: ME, text: '', deleted: page.now})),
  );
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'This message was deleted.',
  ]);
  assert.deepStrictEqual(take(chat), []);
}

function testTabIsTrappedInTheDialog() {
  const page = makePage();
  const chat = withOwnMessage(page);
  press(page, button(rowOf(chat, 2), 'delete'));
  const cancel = named(chat, 'Cancel');
  const confirm = named(chat, 'Delete');

  confirm.focus();
  const tab = key(page, confirm, 'Tab');
  assert.strictEqual(tab.defaultPrevented, true);
  assert.strictEqual(focused(page), cancel);
  const back = key(page, cancel, 'Tab', {shiftKey: true});
  assert.strictEqual(back.defaultPrevented, true);
  assert.strictEqual(focused(page), confirm);

  // Between the two the browser moves the focus itself.
  assert.strictEqual(key(page, cancel, 'Tab').defaultPrevented, false);
  const inner = key(page, confirm, 'Tab', {shiftKey: true});
  assert.strictEqual(inner.defaultPrevented, false);
  assert.ok(dialogOf(chat));
  assert.deepStrictEqual(take(chat), []);
}

function testMessageDeletedMeanwhileIsNotDeletedAgain() {
  const page = makePage();
  const chat = withOwnMessage(page);

  // Deleted elsewhere while the dialog asked.
  press(page, button(rowOf(chat, 2), 'delete'));
  chat.view.event(
    chatEvent('delete', message(2, {sender: ME, text: '', deleted: page.now})),
  );
  assert.ok(dialogOf(chat));
  press(page, named(chat, 'Delete'));
  assert.strictEqual(dialogOf(chat), null);
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(focused(page), rowOf(chat, 2));

  // No longer in the list: the conversation was loaded again and its
  // newest page does not reach back to the message.
  chat.view.event(
    chatEvent('message', message(3, {sender: ME, text: 'another'})),
  );
  press(page, button(rowOf(chat, 3), 'delete'));
  chat.view.event({type: 'userChatResync'});
  chat.view.event(opened({messages: [message(60), message(61)], more: true}));
  assert.strictEqual(rowOf(chat, 3), null);
  take(chat);
  press(page, named(chat, 'Delete'));
  assert.strictEqual(dialogOf(chat), null);
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(texts(chat), ['message 60', 'message 61']);
  // Its row is gone too: the focus goes to the conversation's text box.
  assert.strictEqual(focused(page), chat.main.input);
}

function testSnippetButtonOpensTheDialog() {
  const page = makePage();
  const chat = twoMessages(page);
  press(page, button(chat.main.el, 'snippet'));

  const dialog = dialogOf(chat);
  assert.strictEqual(dialog.getAttribute('role'), 'dialog');
  assert.strictEqual(dialog.getAttribute('aria-modal'), 'true');
  assert.strictEqual(dialogTitle(chat), 'Create a snippet');
  // Three fields, each named by its label.
  assert.deepStrictEqual(
    Array.from(dialog.querySelectorAll('label'), label => [
      label.querySelector('.uc-field-name').textContent,
      label.control.tagName,
    ]),
    [
      ['Title (optional)', 'INPUT'],
      ['Language', 'SELECT'],
      ['Text', 'TEXTAREA'],
    ],
  );
  const fields = snippetFields(chat);
  assert.strictEqual(fields.title.type, 'text');
  assert.strictEqual(fields.title.maxLength, 120);
  assert.strictEqual(fields.title.value, '');
  assert.strictEqual(fields.text.value, '');
  assert.strictEqual(focused(page), fields.title);

  // Every language a snippet can be in, plain text first and chosen.
  const languages = plain(page.win.UserChatFormat.languages());
  assert.deepStrictEqual(
    Array.from(fields.language.options, o => [o.value, o.textContent]),
    languages.map(l => [l.id, l.label]),
  );
  assert.strictEqual(languages.length, 22);
  assert.deepStrictEqual(languages[0], {
    id: 'plaintext',
    label: 'Plain text',
    ext: 'txt',
  });
  assert.strictEqual(fields.language.value, 'plaintext');

  // Nothing to complain about yet; the two ways out.
  assert.strictEqual(fields.error.hidden, true);
  assert.strictEqual(fields.error.getAttribute('role'), 'alert');
  assert.deepStrictEqual(
    Array.from(dialog.querySelectorAll('button'), b => b.textContent),
    ['Cancel', 'Add to the message'],
  );
  assert.ok(
    named(chat, 'Add to the message').classList.contains('uc-btn-primary'),
  );
  assert.deepStrictEqual(take(chat), []);
}

async function testSnippetWithoutTextIsRefused() {
  const page = makePage();
  const chat = twoMessages(page);
  press(page, button(chat.main.el, 'snippet'));
  const fields = snippetFields(chat);
  type(page, fields.title, 'notes');

  // No text, then nothing but spaces: the dialog says what it needs
  // and the text has the focus.
  for (const text of ['', ' \n\t ']) {
    type(page, fields.text, text);
    fields.title.focus();
    press(page, named(chat, 'Add to the message'));
    assert.ok(dialogOf(chat), JSON.stringify(text));
    assert.strictEqual(fields.error.hidden, false);
    assert.strictEqual(
      fields.error.textContent,
      'Type or paste the text of the snippet.',
    );
    assert.strictEqual(focused(page), fields.text);
  }
  await flush();
  assert.deepStrictEqual(chips(chat, 'main'), []);
  assert.deepStrictEqual(take(chat), []);

  // With a text it is taken.
  type(page, fields.text, 'x = 1');
  press(page, named(chat, 'Add to the message'));
  assert.strictEqual(dialogOf(chat), null);
  assert.deepStrictEqual(chips(chat, 'main'), ['notes.txt']);
}

async function testSnippetBecomesATextFile() {
  const page = makePage();
  const chat = twoMessages(page);
  const text = 'def name():\n    return "José"\n';
  const opener = button(chat.main.el, 'snippet');
  addSnippet(chat, 'main', ' notes ', 'python', text);

  // The dialog is gone, the focus is back in the composer, and the
  // file is on the message being written.
  assert.strictEqual(dialogOf(chat), null);
  assert.strictEqual(focused(page), opener);
  assert.deepStrictEqual(chips(chat, 'main'), ['notes.py']);

  // It uploads like any file: as text, with what a reader shows of
  // it before it has the bytes.
  const stored = await finishUploads(chat);
  const meta = {snippet: {title: 'notes', language: 'python'}, preview: text};
  const [upload] = take(chat);
  assert.match(upload.uploadId, /^u-[0-9a-f]{16}$/);
  assert.deepStrictEqual(upload, {
    type: 'userChatUpload',
    conversation: CONVERSATION,
    uploadId: upload.uploadId,
    name: 'notes.py',
    mime: 'text/plain',
    size: Buffer.byteLength(text),
    meta,
    seq: 0,
    data: Buffer.from(text).toString('base64'),
    last: true,
  });
  assert.strictEqual(upload.size, text.length + 1);

  // Stored, it goes out with the message.
  assert.strictEqual(stored.length, 1);
  press(page, button(chat.main.el, 'send'));
  const [send] = take(chat);
  assert.deepStrictEqual(send, {
    type: 'userChatSend',
    conversation: CONVERSATION,
    text: '',
    files: [stored[0].id],
    thread: 0,
    clientId: send.clientId,
  });
  assert.deepStrictEqual(chips(chat, 'main'), []);
}

async function testSnippetFileNames() {
  const page = makePage();
  const chat = twoMessages(page);
  // [title as typed, language, the file's name].
  const cases = [
    // No title.
    ['', 'plaintext', 'snippet.txt'],
    ['   ', 'bash', 'snippet.sh'],
    // The language's extension, once.
    ['query', 'sql', 'query.sql'],
    ['Main.PY', 'python', 'Main.PY'],
    ['notes.txt', 'markdown', 'notes.txt.md'],
    // A name is not a path.
    [' src/lib\\util ', 'javascript', 'src-lib-util.js'],
    // Markup in a title is text.
    [
      '<img src=x onerror=alert(1)>',
      'html',
      '<img src=x onerror=alert(1)>.html',
    ],
  ];
  for (const [title, language, name] of cases) {
    addSnippet(chat, 'main', title, language, 'x');
    assert.strictEqual(dialogOf(chat), null, name);
  }
  assert.deepStrictEqual(
    chips(chat, 'main'),
    cases.map(c => c[2]),
  );
  assert.strictEqual(chat.main.el.querySelector('.uc-chips img'), null);
  // Each goes up as text, under its title as typed (without the
  // spaces around it) and its language; three of them at a time.
  await finishUploads(chat);
  assert.deepStrictEqual(
    take(chat).map(cmd => [cmd.type, cmd.name, cmd.mime, cmd.meta.snippet]),
    cases.map(([title, language, name]) => [
      'userChatUpload',
      name,
      'text/plain',
      {title: title.trim(), language},
    ]),
  );
}

async function testCancelledSnippetAttachesNothing() {
  const page = makePage();
  const chat = twoMessages(page);
  const opener = button(chat.main.el, 'snippet');

  press(page, opener);
  type(page, snippetFields(chat).text, 'x = 1');
  press(page, named(chat, 'Cancel'));
  assert.strictEqual(dialogOf(chat), null);
  assert.strictEqual(focused(page), opener);

  // Escape leaves it too; the next dialog starts empty.
  press(page, opener);
  assert.strictEqual(snippetFields(chat).text.value, '');
  type(page, snippetFields(chat).text, 'y = 2');
  key(page, snippetFields(chat).text, 'Escape');
  assert.strictEqual(dialogOf(chat), null);
  assert.strictEqual(focused(page), opener);

  await flush();
  assert.deepStrictEqual(chips(chat, 'main'), []);
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(button(chat.main.el, 'send').disabled, true);
}

function testSnippetTheComposerDoesNotTakeStaysInTheDialog() {
  const page = makePage();
  const limits = {fileBytes: 26214400, textChars: 40000, filesPerMessage: 2};
  const chat = openChat(page, {messages: [message(1)], limits});
  take(chat);
  addSnippet(chat, 'main', 'one', 'plaintext', 'x');
  addSnippet(chat, 'main', 'two', 'plaintext', 'x');

  // The message is full: a third snippet is not taken, and not lost.
  const text = 'a text that took a while to type';
  addSnippet(chat, 'main', 'three', 'python', text);
  assert.ok(dialogOf(chat));
  const full = snippetFields(chat);
  assert.strictEqual(full.error.hidden, false);
  assert.strictEqual(
    full.error.textContent,
    'A message holds at most 2 files.',
  );
  assert.strictEqual(full.title.value, 'three');
  assert.strictEqual(full.language.value, 'python');
  assert.strictEqual(full.text.value, text);
  assert.deepStrictEqual(chips(chat, 'main'), ['one.txt', 'two.txt']);
  press(page, named(chat, 'Cancel'));

  // The chat went away while the dialog was open: the same.  Once it
  // is back the snippet is taken.
  const other = openChat(page, {messages: [message(1)]});
  const opener = button(other.main.el, 'snippet');
  press(page, opener);
  const fields = snippetFields(other);
  type(page, fields.text, 'x = 1');
  other.view.event({type: 'userChatResync'});
  other.view.event({
    type: 'userChatError',
    peer: PEER,
    code: 'unavailable',
    text: 'The chat server cannot be reached.',
  });
  press(page, named(other, 'Add to the message'));
  assert.ok(dialogOf(other));
  assert.strictEqual(fields.error.hidden, false);
  assert.strictEqual(fields.error.textContent, 'The chat is not open yet.');
  assert.strictEqual(fields.text.value, 'x = 1');
  assert.deepStrictEqual(chips(other, 'main'), []);
  other.view.event(opened({messages: [message(1)]}));
  press(page, named(other, 'Add to the message'));
  assert.strictEqual(dialogOf(other), null);
  assert.deepStrictEqual(chips(other, 'main'), ['snippet.txt']);
  assert.strictEqual(focused(page), opener);
}

async function testCopyWritesTheTextAsTyped() {
  const page = makePage();
  const text = '*bold* <b>&amp;</b> `code`\n> quoted';
  const chat = openChat(page, {messages: [message(1, {text}), message(2)]});
  take(chat);
  assert.strictEqual(said(chat), '');
  press(page, button(rowOf(chat, 1), 'copy'));
  await flush();
  assert.deepStrictEqual(page.copied, [text]);
  assert.strictEqual(said(chat), 'Copied the text.');

  // Said once more for the next copy, not twice.
  press(page, button(rowOf(chat, 2), 'copy'));
  await flush();
  assert.deepStrictEqual(page.copied, [text, 'message 2']);
  assert.strictEqual(said(chat), 'Copied the text.');
  assert.strictEqual(chat.view.el.querySelectorAll('.uc-toast').length, 1);
  assert.deepStrictEqual(take(chat), []);
}

async function testCopyThatIsRefusedSaysSo() {
  // The clipboard refuses, or the browser has none: jsdom has no
  // other way to copy either.
  for (const clipboard of ['fail', 'none']) {
    const page = makePage({clipboard});
    const chat = twoMessages(page);
    press(page, button(rowOf(chat, 1), 'copy'));
    await flush();
    assert.strictEqual(said(chat), 'The text could not be copied.', clipboard);
  }
}

function testBarMarksWhatItLeavesToTheMenu() {
  const page = makePage();
  const bytes = 'application/octet-stream';
  const file = id => ({id, name: 'a.bin', type: bytes, size: 3, meta: {}});
  const chat = openChat(page, {
    messages: [
      ROOT,
      OWN,
      message(5, {text: '', files: [file(8)]}),
      message(6, {text: '', deleted: page.now}),
    ],
  });
  take(chat);

  // The stylesheet shows a wide view all buttons but More.  A narrow
  // view gets the first ones and More, which opens a menu of the
  // ones in brackets.
  const words = ['(quote)', '(copy)'];
  assert.deepStrictEqual(
    [1, 2, 5, 6].map(id => barOf(rowOf(chat, id))),
    [
      ['pick', 'thread', ...words, '(unread)', 'more'],
      ['pick', 'thread', ...words, '(unread)', '(edit)', '(delete)', 'more'],
      ['pick', 'thread', '(unread)', 'more'],
      // A deleted message has no bar.
      [],
    ],
  );
  const more = button(rowOf(chat, 1), 'more');
  assert.ok(more.classList.contains('uc-bar-more'));
  assert.strictEqual(more.getAttribute('aria-label'), 'More actions');
  assert.strictEqual(more.title, 'More actions');
  assert.strictEqual(more.getAttribute('aria-haspopup'), 'menu');
  assert.strictEqual(more.hasAttribute('aria-expanded'), false);
  assert.ok(more.querySelector('svg'));

  // A reply without text has one button in the thread pane: nothing
  // is left for a menu, and there is no More button.
  const bare = message(4, {thread: 1, text: '', files: [file(9)]});
  openThread(chat, 1, [ROOT, REPLIES[0], bare]);
  assert.deepStrictEqual(barOf(rowOf(chat, 3, 'thread')), [
    'pick',
    ...words,
    'more',
  ]);
  assert.deepStrictEqual(barOf(rowOf(chat, 4, 'thread')), ['pick']);
}

function testMoreButtonOpensTheMenu() {
  const page = makePage();
  const chat = withOwnMessage(page);
  const more = button(rowOf(chat, 2), 'more');
  layout(chat.view.el, {rect: {top: 100, left: 50, width: 900, height: 700}});
  layout(more, {rect: {top: 600, bottom: 628, left: 800}});
  assert.strictEqual(menuOf(chat), null);
  press(page, more);

  // A menu with a name.  Its items are called what the buttons that
  // the bar leaves to it are called; the first one has the focus.
  const menu = menuOf(chat);
  assert.strictEqual(menu.getAttribute('role'), 'menu');
  assert.strictEqual(menu.getAttribute('aria-label'), 'More actions');
  assert.deepStrictEqual(
    Array.from(menu.children, item => [
      item.tagName,
      item.type,
      item.getAttribute('role'),
      item.textContent,
    ]),
    [
      'Quote in a reply',
      'Copy the text',
      'Mark unread from here',
      'Edit',
      'Delete',
    ].map(name => ['BUTTON', 'button', 'menuitem', name]),
  );
  assert.strictEqual(focused(page), items(chat)[0]);
  assert.strictEqual(more.getAttribute('aria-expanded'), 'true');
  // It is put by its button as the emoji picker is: here, over it.
  assert.strictEqual(menu.style.getPropertyValue('--uc-top'), '496px');
  assert.strictEqual(menu.style.getPropertyValue('--uc-left'), '750px');

  // The More button of another message closes it and opens that
  // message's menu: the peer's has neither Edit nor Delete.
  const other = button(rowOf(chat, 1), 'more');
  press(page, other);
  assert.strictEqual(chat.view.el.querySelectorAll('.uc-menu').length, 1);
  assert.deepStrictEqual(
    items(chat).map(item => item.textContent),
    ['Quote in a reply', 'Copy the text', 'Mark unread from here'],
  );
  assert.strictEqual(more.hasAttribute('aria-expanded'), false);
  assert.strictEqual(other.getAttribute('aria-expanded'), 'true');
  assert.deepStrictEqual(take(chat), []);
}

function testKeysOfTheMenu() {
  const page = makePage();
  const chat = withOwnMessage(page);
  const more = button(rowOf(chat, 2), 'more');
  press(page, more);
  const menu = menuOf(chat);
  const all = items(chat);

  // The arrows move among the items and round the ends of the menu;
  // Home and End go to its first and its last item.
  const moves = [
    ['ArrowDown', 1],
    ['ArrowUp', 0],
    ['ArrowUp', 4],
    ['ArrowDown', 0],
    ['End', 4],
    ['Home', 0],
  ];
  for (const [name, at] of moves) {
    const ev = key(page, focused(page), name);
    assert.strictEqual(ev.defaultPrevented, true, name);
    assert.strictEqual(focused(page), all[at], name);
  }
  // Any other key is not the menu's.
  assert.strictEqual(key(page, all[0], 'x').defaultPrevented, false);
  assert.strictEqual(focused(page), all[0]);

  // Tab stays inside the menu.
  const back = key(page, all[0], 'Tab', {shiftKey: true});
  assert.strictEqual(back.defaultPrevented, true);
  assert.strictEqual(focused(page), all[4]);
  key(page, all[4], 'Tab');
  assert.strictEqual(focused(page), all[0]);

  // A press on the edge of the menu, which is no item, leaves the
  // keys with it: the arrows go on from its ends.
  pointAt(page, menu);
  assert.strictEqual(focused(page), menu);
  key(page, menu, 'ArrowUp');
  assert.strictEqual(focused(page), all[4]);
  pointAt(page, menu);
  key(page, menu, 'ArrowDown');
  assert.strictEqual(focused(page), all[0]);

  // Escape closes the menu: the focus is back on its button, which
  // no longer says that its menu is open.
  const escape = key(page, all[0], 'Escape');
  assert.strictEqual(escape.defaultPrevented, true);
  assert.strictEqual(menuOf(chat), null);
  assert.strictEqual(focused(page), more);
  assert.strictEqual(more.hasAttribute('aria-expanded'), false);

  // So does a press on its button, and a press outside the menu,
  // which leaves the focus where it put it.
  press(page, more);
  press(page, more);
  assert.strictEqual(menuOf(chat), null);
  assert.strictEqual(focused(page), more);
  press(page, more);
  pointAt(page, rowOf(chat, 1).querySelector('.uc-body'));
  assert.strictEqual(menuOf(chat), null);
  assert.strictEqual(focused(page), rowOf(chat, 1));
  assert.deepStrictEqual(take(chat), []);
}

async function testMenuItemPressesTheButtonOfTheBar() {
  const page = makePage();
  const chat = withOwnMessage(page);
  const input = chat.main.input;
  const editing = chat.main.el.querySelector('.uc-edit-bar');

  // What was copied is said, and the focus is on the More button.
  chooseFromMenu(chat, 2, 'Copy the text');
  await flush();
  assert.deepStrictEqual(page.copied, ['mine']);
  assert.strictEqual(said(chat), 'Copied the text.');
  assert.strictEqual(focused(page), button(rowOf(chat, 2), 'more'));

  // The message is unread: its bar is made again, and the focus is
  // on the More button of that one.
  chooseFromMenu(chat, 2, 'Mark unread from here');
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatRead', conversation: CONVERSATION, message: 1},
  ]);
  assert.strictEqual(focused(page), button(rowOf(chat, 2), 'more'));

  // A quote and an edit go to the text box.
  chooseFromMenu(chat, 2, 'Quote in a reply');
  assert.strictEqual(input.value, page.win.UserChatFormat.quote('mine'));
  assert.strictEqual(focused(page), input);
  chooseFromMenu(chat, 2, 'Edit');
  assert.strictEqual(editing.hidden, false);
  assert.strictEqual(input.value, 'mine');
  key(page, input, 'Escape');
  assert.strictEqual(editing.hidden, true);

  // The deletion is asked about first, as ever.
  chooseFromMenu(chat, 2, 'Delete');
  assert.strictEqual(dialogTitle(chat), 'Delete this message?');
  assert.deepStrictEqual(take(chat), []);
  press(page, named(chat, 'Delete'));
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatDelete', conversation: CONVERSATION, message: 2},
  ]);
}

function testMenuOfAMessageThatChangedMeanwhile() {
  const page = makePage();
  const chat = withOwnMessage(page);
  const editing = chat.main.el.querySelector('.uc-edit-bar');
  const own = {sender: ME, text: 'mine'};

  // A reaction came while the menu was open, and the buttons of the
  // bar were made again: an item presses the button that is there
  // now.  The More button is another one too: the row has the focus.
  press(page, button(rowOf(chat, 2), 'more'));
  const reactions = [{emoji: '👍', users: [PEER]}];
  chat.view.event(
    chatEvent('react', message(2, Object.assign({reactions}, own))),
  );
  assert.ok(menuOf(chat));
  key(page, focused(page), 'Escape');
  assert.strictEqual(focused(page), rowOf(chat, 2));
  press(page, button(rowOf(chat, 2), 'more'));
  chat.view.event(chatEvent('react', message(2, own)));
  press(page, items(chat)[3]);
  assert.strictEqual(menuOf(chat), null);
  assert.strictEqual(editing.hidden, false);
  key(page, chat.main.input, 'Escape');

  // Deleted while its menu was open: the message has no button left
  // to press.
  press(page, button(rowOf(chat, 2), 'more'));
  chat.view.event(
    chatEvent('delete', message(2, {sender: ME, text: '', deleted: page.now})),
  );
  press(page, items(chat)[3]);
  assert.strictEqual(menuOf(chat), null);
  assert.strictEqual(editing.hidden, true);
  assert.strictEqual(focused(page), rowOf(chat, 2));
  assert.deepStrictEqual(take(chat), []);
}

function testReplyInThreadOpensThePane() {
  const page = makePage();
  const chat = threadChat(page);
  assert.strictEqual(chat.thread.el.hidden, true);
  assert.ok(!chat.view.el.classList.contains('uc-threaded'));
  press(page, button(rowOf(chat, 1), 'thread'));

  // Beside the list at once: the root on top, its replies asked for.
  assert.strictEqual(chat.thread.el.hidden, false);
  assert.ok(chat.view.el.classList.contains('uc-threaded'));
  assert.deepStrictEqual(take(chat), [threadPage(1, 0)]);
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1']);
  assert.strictEqual(repliesLine(chat, 1), '2 replies');
  assert.strictEqual(topOf(chat, 'thread').textContent, 'Loading the replies…');
  assert.strictEqual(focused(page), chat.thread.input);

  // The answer fills it.
  chat.view.event(threadAnswer(1, THREAD));
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'message 3',
    'my reply',
  ]);
  assert.strictEqual(repliesLine(chat, 1), '2 replies');
  assert.strictEqual(topOf(chat, 'thread').textContent, '');
  // A thread has no threads of its own.
  assert.strictEqual(button(chat.thread.el, 'thread'), null);
  // The conversation beside it is as it was.
  assert.deepStrictEqual(texts(chat), ['message 1', 'mine', 'message 9']);
  assert.deepStrictEqual(take(chat), []);
}

function testRepliesLinkOpensThePane() {
  const page = makePage();
  const chat = threadChat(page);
  assert.strictEqual(repliesLink(chat, 1), '2 replies');
  assert.strictEqual(repliesLink(chat, 2), '');
  press(page, rowOf(chat, 1).querySelector('.uc-thread-link'));
  assert.deepStrictEqual(take(chat), [threadPage(1, 0)]);
  assert.strictEqual(chat.thread.el.hidden, false);
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1']);
  assert.strictEqual(focused(page), chat.thread.input);
}

function testReplyIsSentWithItsThread() {
  const page = makePage();
  const chat = threadChat(page);
  openThread(chat, 1, THREAD);
  type(page, chat.thread.input, 'a reply');
  const enter = key(page, chat.thread.input, 'Enter');
  assert.strictEqual(enter.defaultPrevented, true);
  const [typing, send] = take(chat);
  assert.deepStrictEqual(typing, {
    type: 'userChatTyping',
    conversation: CONVERSATION,
  });
  assert.deepStrictEqual(send, {
    type: 'userChatSend',
    conversation: CONVERSATION,
    text: 'a reply',
    files: [],
    thread: 1,
    clientId: send.clientId,
  });

  // Shown at once, in the thread and nowhere else.
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'message 3',
    'my reply',
    'a reply',
  ]);
  const unsent = rows(chat, 'thread')[3];
  assert.ok(unsent.classList.contains('uc-unsent'));
  assert.strictEqual(chat.thread.input.value, '');
  assert.deepStrictEqual(texts(chat), ['message 1', 'mine', 'message 9']);
  assert.strictEqual(repliesLink(chat, 1), '2 replies');

  // Its event: it is sent.  The event of the root, which follows,
  // counts it in both panes.
  const reply = message(10, {
    sender: ME,
    text: 'a reply',
    thread: 1,
    client_id: send.clientId,
  });
  chat.view.event(chatEvent('message', reply));
  assert.strictEqual(rows(chat, 'thread')[3], unsent);
  assert.ok(!unsent.classList.contains('uc-unsent'));
  assert.strictEqual(repliesLine(chat, 1), '2 replies');
  chat.view.event(rootEvent(ROOT, 2, 3, reply.ts));
  assert.strictEqual(repliesLine(chat, 1), '3 replies');
  assert.strictEqual(repliesLink(chat, 1), '3 replies');
  assert.strictEqual(
    rowOf(chat, 1).querySelector('.uc-thread-last').textContent,
    'Last reply ' + page.win.UserChatFormat.time(reply.ts),
  );
  assert.deepStrictEqual(texts(chat), ['message 1', 'mine', 'message 9']);
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatRead', conversation: CONVERSATION, message: 10},
  ]);
}

function testOnlyTheThreadsRepliesShowInIt() {
  const page = makePage();
  const chat = threadChat(page);
  openThread(chat, 1, THREAD);

  // A reply to another message, and a message of the conversation.
  chat.view.event(chatEvent('message', message(10, {thread: 2})));
  chat.view.event(rootEvent(OWN, 2, 1, message(10).ts));
  chat.view.event(chatEvent('message', message(11, {text: 'top level'})));
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'message 3',
    'my reply',
  ]);
  const main = ['message 1', 'mine', 'message 9', 'top level'];
  assert.deepStrictEqual(texts(chat), main);
  assert.strictEqual(repliesLink(chat, 2), '1 reply');
  // A reply to this thread that comes in is shown and counted in it:
  // testThreadPaneCountsTheReplies (the List suite).
}

function testEventAboutTheRootShowsInBothPanes() {
  const page = makePage();
  const chat = threadChat(page);
  openThread(chat, 1, THREAD);

  const edited = Object.assign({}, ROOT, {text: 'changed', edited: page.now});
  chat.view.event(chatEvent('edit', edited));
  assert.strictEqual(texts(chat)[0], 'changed (edited)');
  assert.strictEqual(texts(chat, 'thread')[0], 'changed (edited)');

  const reactions = [{emoji: '👍', users: [PEER]}];
  chat.view.event(chatEvent('react', Object.assign({}, edited, {reactions})));
  assert.deepStrictEqual(pills(rowOf(chat, 1)), [['👍', '1', 'false']]);
  assert.deepStrictEqual(pills(rowOf(chat, 1, 'thread')), [
    ['👍', '1', 'false'],
  ]);

  // The user's reaction to the root, picked in the thread: in both at once.
  press(page, button(rowOf(chat, 1, 'thread'), 'pick'));
  press(page, cell(chat, '🎉'));
  assert.deepStrictEqual(take(chat), [react(1, '🎉', true)]);
  const both = [
    ['👍', '1', 'false'],
    ['🎉', '1', 'true'],
  ];
  assert.deepStrictEqual(pills(rowOf(chat, 1)), both);
  assert.deepStrictEqual(pills(rowOf(chat, 1, 'thread')), both);
  assert.strictEqual(repliesLine(chat, 1), '2 replies');
  assert.strictEqual(repliesLink(chat, 1), '2 replies');
}

function testOpeningTheOpenThreadOnlyFocusesItsComposer() {
  const page = makePage();
  const chat = threadChat(page);
  openThread(chat, 1, THREAD);
  type(page, chat.thread.input, 'typing');
  take(chat);

  chat.main.input.focus();
  press(page, button(rowOf(chat, 1), 'thread'));
  assert.strictEqual(focused(page), chat.thread.input);
  chat.main.input.focus();
  press(page, rowOf(chat, 1).querySelector('.uc-thread-link'));
  assert.strictEqual(focused(page), chat.thread.input);

  // Nothing is asked for again, and nothing typed is lost.
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(chat.thread.input.value, 'typing');
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'message 3',
    'my reply',
  ]);
}

function testOpeningAnotherThreadReplacesIt() {
  const page = makePage();
  const chat = threadChat(page);
  press(page, button(rowOf(chat, 1), 'thread'));
  take(chat);
  press(page, button(rowOf(chat, 2), 'thread'));
  assert.deepStrictEqual(take(chat), [threadPage(2, 0)]);
  assert.strictEqual(chat.thread.el.hidden, false);
  assert.deepStrictEqual(texts(chat, 'thread'), ['mine']);
  // Nobody replied to this one: no line of replies.
  assert.strictEqual(repliesLine(chat, 2), '');
  assert.strictEqual(focused(page), chat.thread.input);

  // The answer for the thread that was left comes late: it is not
  // this thread's.
  chat.view.event(threadAnswer(1, THREAD));
  assert.deepStrictEqual(texts(chat, 'thread'), ['mine']);
  assert.strictEqual(topOf(chat, 'thread').textContent, 'Loading the replies…');

  const root = Object.assign({}, OWN, {replies: 1, last_reply: message(5).ts});
  chat.view.event(threadAnswer(2, [root, message(5, {thread: 2})]));
  assert.deepStrictEqual(texts(chat, 'thread'), ['mine', 'message 5']);
  assert.strictEqual(repliesLine(chat, 2), '1 reply');
  assert.deepStrictEqual(take(chat), []);
}

function testClosingTheThreadHidesThePane() {
  const page = makePage();
  const chat = threadChat(page);
  openThread(chat, 1, THREAD);
  closeThread(chat);
  assert.strictEqual(chat.thread.el.hidden, true);
  assert.ok(!chat.view.el.classList.contains('uc-threaded'));
  assert.deepStrictEqual(texts(chat, 'thread'), []);
  // The focus is back on the message the thread hangs on.
  assert.strictEqual(focused(page), rowOf(chat, 1));
  assert.deepStrictEqual(take(chat), []);

  // An answer that comes after its thread was closed is nobody's.
  press(page, button(rowOf(chat, 1), 'thread'));
  closeThread(chat);
  chat.view.event(threadAnswer(1, THREAD));
  assert.strictEqual(chat.thread.el.hidden, true);
  assert.deepStrictEqual(texts(chat, 'thread'), []);
}

function testClosingAThreadWhoseRootLeftTheList() {
  const page = makePage();
  const newest = {messages: [message(5), message(6)], more: true};
  const chat = openChat(page, newest);
  press(page, button(chat.main.el, 'older'));
  chat.view.event(
    history({before: 5, messages: [message(1), message(2)], read: {[ME]: 6}}),
  );
  take(chat);
  openThread(chat, 1, [message(1)]);

  // The conversation is loaded again: its newest page does not reach
  // back to the root, whose thread stays open and is asked for again.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(opened(Object.assign({read: {[ME]: 6}}, newest)));
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatOpen', peer: PEER},
    threadPage(1, 0),
  ]);
  assert.deepStrictEqual(texts(chat), ['message 5', 'message 6']);
  assert.strictEqual(chat.thread.el.hidden, false);

  // Closed, the focus goes to the conversation's text box.
  closeThread(chat);
  assert.strictEqual(chat.thread.el.hidden, true);
  assert.strictEqual(focused(page), chat.main.input);
}

function testEscapeInTheThreadClosesIt() {
  const page = makePage();
  const chat = threadChat(page);
  const thread = chat.thread;
  // Without a thread, Escape is nobody's.
  assert.strictEqual(
    key(page, chat.main.input, 'Escape').defaultPrevented,
    false,
  );

  // In its text box.
  openThread(chat, 1, THREAD);
  const escape = key(page, thread.input, 'Escape');
  assert.strictEqual(escape.defaultPrevented, true);
  assert.strictEqual(thread.el.hidden, true);
  assert.strictEqual(focused(page), rowOf(chat, 1));

  // On one of its messages, and on one of its buttons.
  openThread(chat, 1, THREAD);
  key(page, rowOf(chat, 3, 'thread'), 'Escape');
  assert.strictEqual(thread.el.hidden, true);
  openThread(chat, 1, THREAD);
  key(page, button(thread.el, 'threadClose'), 'Escape');
  assert.strictEqual(thread.el.hidden, true);

  // After a press on its header, which is no control: the pane takes
  // the focus of such a press, so the key still comes to the view.
  openThread(chat, 1, THREAD);
  pointAt(page, thread.el.querySelector('.uc-header'));
  assert.strictEqual(focused(page), thread.el);
  key(page, focused(page), 'Escape');
  assert.strictEqual(thread.el.hidden, true);
  assert.strictEqual(focused(page), rowOf(chat, 1));

  // Escape in the conversation beside it, and any other key in the
  // thread, leaves it open.
  openThread(chat, 1, THREAD);
  assert.strictEqual(
    key(page, chat.main.input, 'Escape').defaultPrevented,
    false,
  );
  assert.strictEqual(
    key(page, rowOf(chat, 2), 'Escape').defaultPrevented,
    false,
  );
  assert.strictEqual(key(page, thread.input, 'a').defaultPrevented, false);
  assert.strictEqual(thread.el.hidden, false);
  assert.deepStrictEqual(take(chat), []);
}

function testEscapeClosesOnlyTheTopThing() {
  const page = makePage();
  const chat = threadChat(page);
  const thread = chat.thread;
  openThread(chat, 1, THREAD);

  // A pop-up that was opened in the thread goes first.
  const opener = button(rowOf(chat, 4, 'thread'), 'pick');
  press(page, opener);
  key(page, searchOf(chat), 'Escape');
  assert.strictEqual(pickerOf(chat), null);
  assert.strictEqual(thread.el.hidden, false);
  assert.strictEqual(focused(page), opener);

  // So do the suggestions of its text box...
  type(page, thread.input, '@');
  const suggestions = thread.el.querySelector('.uc-suggest');
  assert.strictEqual(suggestions.hidden, false);
  key(page, thread.input, 'Escape');
  assert.strictEqual(suggestions.hidden, true);
  assert.strictEqual(thread.el.hidden, false);

  // ...and an edit under way in it.
  press(page, button(rowOf(chat, 4, 'thread'), 'edit'));
  const editing = thread.el.querySelector('.uc-edit-bar');
  assert.strictEqual(editing.hidden, false);
  key(page, thread.input, 'Escape');
  assert.strictEqual(editing.hidden, true);
  assert.strictEqual(thread.el.hidden, false);

  // Then the thread itself.
  key(page, thread.input, 'Escape');
  assert.strictEqual(thread.el.hidden, true);
}

function testThreadKeepsWhatWasTypedAndNotSent() {
  const page = makePage();
  const chat = threadChat(page);
  const input = chat.thread.input;
  openThread(chat, 1, THREAD);
  type(page, input, 'half a thought');
  take(chat);
  closeThread(chat);

  // Another thread has its own text; the first one's is back with it,
  // and what the text box suggested for the other is gone.
  openThread(chat, 2, [OWN]);
  assert.strictEqual(input.value, '');
  type(page, input, '@k');
  const suggestions = chat.thread.el.querySelector('.uc-suggest');
  assert.strictEqual(suggestions.hidden, false);
  openThread(chat, 1, THREAD);
  assert.strictEqual(input.value, 'half a thought');
  assert.strictEqual(suggestions.hidden, true);
  assert.strictEqual(button(chat.thread.el, 'send').disabled, false);

  // Sent, not answered, closed: the unsent reply is back with its
  // thread, before the thread's page is; the text box is empty now.
  key(page, input, 'Enter');
  const [send] = take(chat);
  assert.strictEqual(send.type, 'userChatSend');
  closeThread(chat);
  press(page, button(rowOf(chat, 1), 'thread'));
  assert.deepStrictEqual(take(chat), [threadPage(1, 0)]);
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'half a thought',
  ]);
  assert.strictEqual(input.value, '');
  chat.view.event(threadAnswer(1, THREAD));
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'message 3',
    'my reply',
    'half a thought',
  ]);
  const unsent = rows(chat, 'thread')[3];
  assert.ok(unsent.classList.contains('uc-unsent'));
  assert.strictEqual(
    unsent.querySelector('.uc-sending').textContent,
    'Sending…',
  );

  // Its event comes while the thread is closed: the reply is sent, and
  // is no longer kept as unsent.
  closeThread(chat);
  const reply = message(10, {
    sender: ME,
    text: 'half a thought',
    thread: 1,
    client_id: send.clientId,
  });
  chat.view.event(chatEvent('message', reply));
  chat.view.event(rootEvent(ROOT, 2, 3, reply.ts));
  assert.strictEqual(repliesLink(chat, 1), '3 replies');
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatRead', conversation: CONVERSATION, message: 10},
  ]);
  press(page, button(rowOf(chat, 1), 'thread'));
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1']);
  chat.view.event(threadAnswer(1, THREAD.concat(reply), {read: {[ME]: 10}}));
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'message 3',
    'my reply',
    'half a thought',
  ]);
  assert.strictEqual(chat.thread.list.querySelector('.uc-unsent'), null);
}

async function testClosingTheThreadTakesItsFilesOff() {
  const page = makePage();
  const chat = threadChat(page);
  const picker = chat.thread.el.querySelector('.uc-file-input');
  const notice = chat.thread.el.querySelector('.uc-notice');
  const bytes = 'application/octet-stream';
  openThread(chat, 1, THREAD);

  // An upload under way is cancelled; what the composer said about it
  // is taken back; the text stays.
  choose(page, picker, [fileOf(page, 'a.bin', bytes, 'abc')]);
  await flush();
  const [first] = take(chat);
  assert.strictEqual(first.type, 'userChatUpload');
  assert.deepStrictEqual(chips(chat, 'thread'), ['a.bin']);
  type(page, chat.thread.input, 'with a file');
  key(page, chat.thread.input, 'Enter');
  assert.strictEqual(notice.hidden, false);
  assert.strictEqual(
    notice.textContent,
    'Wait for the files to finish uploading.',
  );
  take(chat);
  closeThread(chat);
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatUploadCancel', uploadId: first.uploadId},
  ]);
  openThread(chat, 1, THREAD);
  assert.deepStrictEqual(chips(chat, 'thread'), []);
  assert.strictEqual(notice.hidden, true);
  assert.strictEqual(notice.textContent, '');
  assert.strictEqual(chat.thread.input.value, 'with a file');

  // A file that is on the server already is taken off as well; there
  // is nothing to cancel.
  choose(page, picker, [fileOf(page, 'b.bin', bytes, 'abc')]);
  await flush();
  const [second] = take(chat);
  chat.view.event({
    type: 'userChatUploadAck',
    uploadId: second.uploadId,
    seq: 0,
  });
  chat.view.event({
    type: 'userChatUploaded',
    uploadId: second.uploadId,
    file: {id: 100, name: 'b.bin', type: bytes, size: 3, meta: {}},
  });
  assert.deepStrictEqual(chips(chat, 'thread'), ['b.bin']);
  closeThread(chat);
  assert.deepStrictEqual(take(chat), []);
  openThread(chat, 1, THREAD);
  assert.deepStrictEqual(chips(chat, 'thread'), []);
}

function testClosingTheThreadEndsAnEdit() {
  const page = makePage();
  const chat = threadChat(page);
  const input = chat.thread.input;
  const editing = chat.thread.el.querySelector('.uc-edit-bar');
  openThread(chat, 1, THREAD);
  type(page, input, 'half a thought');
  press(page, button(rowOf(chat, 4, 'thread'), 'edit'));
  assert.strictEqual(editing.hidden, false);
  assert.strictEqual(input.value, 'my reply');
  type(page, input, 'my reply, changed');
  take(chat);
  closeThread(chat);

  // The change is not saved, and what was typed before the edit is
  // what the thread keeps.
  assert.deepStrictEqual(take(chat), []);
  openThread(chat, 1, THREAD);
  assert.strictEqual(editing.hidden, true);
  assert.strictEqual(input.value, 'half a thought');
  assert.strictEqual(chat.thread.list.querySelector('.uc-editing'), null);
  assert.strictEqual(button(chat.thread.el, 'snippet').disabled, false);
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'message 3',
    'my reply',
  ]);
}

async function testClosingTheThreadCancelsItsRecording() {
  const page = makePage();
  const chat = threadChat(page);
  openThread(chat, 1, THREAD);
  press(page, button(chat.thread.el, 'record'));
  const stream = page.media.grant();
  await flush();
  const recording = chat.thread.el.querySelector('.uc-rec');
  assert.strictEqual(recording.hidden, false);
  page.media.recorders[0].emit('sound');
  closeThread(chat);
  await flush();

  // The microphone is let go and the clip is not attached.
  assert.strictEqual(stream.tracks[0].stopped, true);
  assert.strictEqual(recording.hidden, true);
  openThread(chat, 1, THREAD);
  await flush();
  assert.deepStrictEqual(chips(chat, 'thread'), []);
  assert.strictEqual(button(chat.thread.el, 'record').disabled, false);
  assert.deepStrictEqual(take(chat), []);

  // A recording of the conversation's own composer goes on.
  press(page, button(chat.main.el, 'record'));
  const other = page.media.grant();
  await flush();
  closeThread(chat);
  await flush();
  assert.strictEqual(other.tracks[0].stopped, false);
  assert.strictEqual(chat.main.el.querySelector('.uc-rec').hidden, false);
}

function testDeletingAReplyInTheThread() {
  const page = makePage();
  const chat = threadChat(page);
  openThread(chat, 1, THREAD);
  const row = rowOf(chat, 4, 'thread');
  press(page, button(row, 'delete'));
  assert.strictEqual(dialogTitle(chat), 'Delete this message?');
  press(page, named(chat, 'Delete'));
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatDelete', conversation: CONVERSATION, message: 4},
  ]);
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'message 3',
    'This message was deleted.',
  ]);
  assert.strictEqual(focused(page), row);
  assert.strictEqual(chat.thread.el.hidden, false);
  // Its event and the root's count one reply less in both panes:
  // testDeletedReplyIsUncountedByTheEventOfItsRoot (the View suite).
}

async function testThreadComposerHasItsOwnPopups() {
  const page = makePage();
  const chat = threadChat(page);
  const input = chat.thread.input;
  openThread(chat, 1, THREAD);

  // An emoji for the thread's text box.
  press(page, button(chat.thread.el, 'emoji'));
  press(page, cell(chat, '🎉'));
  assert.strictEqual(input.value, '🎉');
  assert.strictEqual(chat.main.input.value, '');
  assert.strictEqual(focused(page), input);

  // A snippet for the thread's next reply.
  addSnippet(chat, 'thread', 'in thread', 'plaintext', 'x');
  assert.deepStrictEqual(chips(chat, 'thread'), ['in thread.txt']);
  assert.deepStrictEqual(chips(chat, 'main'), []);
  assert.strictEqual(focused(page), button(chat.thread.el, 'snippet'));

  const [file] = await finishUploads(chat);
  key(page, input, 'Enter');
  const send = take(chat).pop();
  assert.deepStrictEqual(send, {
    type: 'userChatSend',
    conversation: CONVERSATION,
    text: '🎉',
    files: [file.id],
    thread: 1,
    clientId: send.clientId,
  });
}

function testPressOnADisabledControlDoesNothing() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  const snippet = button(chat.main.el, 'snippet');
  assert.strictEqual(snippet.disabled, true);
  // A press on the drawing inside a disabled button comes to the view.
  press(page, snippet.querySelector('.uc-icon'));
  assert.strictEqual(dialogOf(chat), null);

  // Once the chat is open the same press opens the dialog.
  chat.view.event(opened());
  assert.strictEqual(snippet.disabled, false);
  press(page, snippet.querySelector('.uc-icon'));
  assert.strictEqual(dialogTitle(chat), 'Create a snippet');
}

function testPressWithoutAnActionDoesNothing() {
  const page = makePage();
  const chat = threadChat(page);
  const targets = [
    rowOf(chat, 1).querySelector('.uc-body'),
    rowOf(chat, 1),
    chat.view.el.querySelector('.uc-header'),
    chat.main.list,
    chat.view.el,
  ];
  for (const target of targets) press(page, target);
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(pickerOf(chat), null);
  assert.strictEqual(dialogOf(chat), null);
  assert.strictEqual(chat.thread.el.hidden, true);
}

function testKeysAreThePopupsWhileOneIsOpen() {
  const page = makePage();
  const chat = withOwnMessage(page);
  const editing = chat.main.el.querySelector('.uc-edit-bar');
  type(page, chat.main.input, 'not now');
  take(chat);

  // A dialog: Enter in the text box behind it sends nothing, the
  // letter that edits a message does not.
  press(page, button(rowOf(chat, 2), 'delete'));
  assert.strictEqual(
    key(page, chat.main.input, 'Enter').defaultPrevented,
    false,
  );
  assert.strictEqual(key(page, rowOf(chat, 2), 'e').defaultPrevented, false);
  assert.deepStrictEqual(take(chat), []);
  assert.strictEqual(chat.main.input.value, 'not now');
  assert.strictEqual(editing.hidden, true);
  assert.ok(dialogOf(chat));
  press(page, named(chat, 'Cancel'));

  // The picker: an arrow key on a message moves nothing.
  press(page, button(rowOf(chat, 1), 'pick'));
  assert.strictEqual(
    key(page, rowOf(chat, 1), 'ArrowDown').defaultPrevented,
    false,
  );
  assert.strictEqual(focused(page), searchOf(chat));
  key(page, searchOf(chat), 'Escape');

  // With the pop-up gone the keys are the view's again.
  assert.strictEqual(key(page, rowOf(chat, 2), 'e').defaultPrevented, true);
  assert.strictEqual(editing.hidden, false);
}

function testKeysOfAnInputMethodAreNotTheViews() {
  const page = makePage();
  const chat = threadChat(page);
  // A key that an input method takes for the text it is composing
  // says so.  Safari ends the composition before the Enter or the
  // Escape that confirms it or gives it up comes down, and marks that
  // key with the key code 229 alone.
  for (const composing of [{isComposing: true}, {keyCode: 229}]) {
    // In the snippet dialog, Escape gives the composition up, not the
    // dialog and what was typed into it.
    press(page, button(chat.main.el, 'snippet'));
    const text = snippetFields(chat).text;
    type(page, text, 'にほんご');
    const kept = key(page, text, 'Escape', composing);
    assert.strictEqual(kept.defaultPrevented, false);
    assert.ok(dialogOf(chat));
    assert.strictEqual(text.value, 'にほんご');
    key(page, text, 'Escape');
    assert.strictEqual(dialogOf(chat), null);

    // In the picker's search box, Enter and the arrows choose among
    // the input method's words, not among the emoji.
    press(page, button(rowOf(chat, 1), 'pick'));
    const search = searchOf(chat);
    type(page, search, 'smile');
    for (const name of ['Enter', 'ArrowDown', 'Escape']) {
      const ev = key(page, search, name, composing);
      assert.strictEqual(ev.defaultPrevented, false, name);
    }
    const back = Object.assign({shiftKey: true}, composing);
    assert.strictEqual(key(page, search, 'Tab', back).defaultPrevented, false);
    assert.ok(pickerOf(chat));
    assert.strictEqual(focused(page), search);
    assert.deepStrictEqual(take(chat), []);
    key(page, search, 'Escape');

    // In the thread's text box, Escape does not close the thread.
    openThread(chat, 1, THREAD);
    type(page, chat.thread.input, 'にほんご');
    const open = key(page, chat.thread.input, 'Escape', composing);
    assert.strictEqual(open.defaultPrevented, false);
    assert.strictEqual(chat.thread.el.hidden, false);
    key(page, chat.thread.input, 'Escape');
    assert.strictEqual(chat.thread.el.hidden, true);
    take(chat);
  }
}

function testPressOnAPopupsTextKeepsItsKeys() {
  const page = makePage();
  const chat = withOwnMessage(page);
  const opener = button(rowOf(chat, 2), 'delete');

  // A press on the dialog's sentence takes the focus off Cancel, but
  // not out of the dialog: Tab still goes to its controls, either way.
  press(page, opener);
  const sentence = dialogOf(chat).querySelector('p');
  pointAt(page, sentence);
  assert.ok(dialogOf(chat).contains(focused(page)));
  assert.deepStrictEqual(take(chat), []);
  const back = key(page, focused(page), 'Tab', {shiftKey: true});
  assert.strictEqual(back.defaultPrevented, true);
  assert.strictEqual(focused(page), named(chat, 'Delete'));
  pointAt(page, sentence);
  const tab = key(page, focused(page), 'Tab');
  assert.strictEqual(tab.defaultPrevented, true);
  assert.strictEqual(focused(page), named(chat, 'Cancel'));

  // And Escape still closes it.
  pointAt(page, sentence);
  key(page, focused(page), 'Escape');
  assert.strictEqual(dialogOf(chat), null);
  assert.strictEqual(focused(page), opener);
  assert.deepStrictEqual(take(chat), []);

  // The same in the emoji picker, after a press on a category's title.
  press(page, button(rowOf(chat, 1), 'pick'));
  pointAt(page, pickerOf(chat).querySelector('.uc-picker-title'));
  assert.ok(pickerOf(chat).contains(focused(page)));
  key(page, focused(page), 'Escape');
  assert.strictEqual(pickerOf(chat), null);
  assert.strictEqual(focused(page), button(rowOf(chat, 1), 'pick'));
}

function testClosedTabHasNoPopup() {
  const page = makePage();
  const chat = twoMessages(page);
  press(page, button(rowOf(chat, 1), 'pick'));
  assert.ok(pickerOf(chat));
  chat.view.dispose();
  assert.strictEqual(pickerOf(chat), null);
  // The view no longer listens: nothing opens one again.
  press(page, button(rowOf(chat, 1), 'pick'));
  assert.strictEqual(pickerOf(chat), null);
}

async function testPopupTakesThePlaceOfTheOpenOne() {
  const page = makePage();
  const picture = {id: 9, name: 'a.png', type: 'image/png', size: 3, meta: {}};
  const chat = openChat(page, {messages: [message(1, {files: [picture]})]});
  take(chat);

  // The picture is wanted in full; while its bytes are on their way
  // the emoji picker is opened.
  press(page, rowOf(chat, 1).querySelector('.uc-image'));
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatDownload', conversation: CONVERSATION, file: 9},
  ]);
  press(page, button(chat.main.el, 'emoji'));
  assert.ok(pickerOf(chat));

  // The bytes are here: the picture in full is the one pop-up now.
  await serveFile(chat, 9, 'abc');
  assert.strictEqual(pickerOf(chat), null);
  const popups = chat.view.el.querySelectorAll('.uc-picker, .uc-backdrop');
  assert.strictEqual(popups.length, 1);
  assert.ok(popups[0].classList.contains('uc-lightbox'));
  assert.ok(popups[0].contains(focused(page)));
}

function testEachViewHasItsOwnPopups() {
  const page = makePage();
  const one = withOwnMessage(page);
  const two = withOwnMessage(page);
  press(page, button(rowOf(one, 2), 'delete'));
  press(page, button(rowOf(two, 2), 'delete'));

  // Two dialogs on one page, each named by its own title.
  assert.strictEqual(dialogTitle(one), 'Delete this message?');
  assert.strictEqual(dialogTitle(two), 'Delete this message?');
  assert.notStrictEqual(
    dialogOf(one).getAttribute('aria-labelledby'),
    dialogOf(two).getAttribute('aria-labelledby'),
  );

  // An answer to one is not an answer to the other.
  press(page, named(two, 'Delete'));
  assert.strictEqual(dialogOf(two), null);
  assert.ok(dialogOf(one));
  assert.deepStrictEqual(take(one), []);
  assert.deepStrictEqual(take(two), [
    {type: 'userChatDelete', conversation: CONVERSATION, message: 2},
  ]);
}

(async () => {
  testReactButtonOpensThePicker();
  testPickedEmojiBecomesAReaction();
  testComposerEmojiGoesToTheCaret();
  testSearchShowsWhatItFinds();
  testCategoryTabScrollsToItsTitle();
  testKeysInTheSearchBox();
  testArrowKeysMoveAmongTheEmoji();
  testEscapeClosesThePicker();
  testPressOutsideClosesThePicker();
  testTabStaysInsideThePicker();
  testPickerIsPlacedByItsOpener();
  testPickerStartsEmptyEachTime();
  testNoReactionToAMessageThatIsGone();
  testDeleteAsksFirst();
  testDialogClosesWithoutDeleting();
  testDeleteSendsAndShowsTheTombstone();
  testTabIsTrappedInTheDialog();
  testMessageDeletedMeanwhileIsNotDeletedAgain();
  testSnippetButtonOpensTheDialog();
  await testSnippetWithoutTextIsRefused();
  await testSnippetBecomesATextFile();
  await testSnippetFileNames();
  await testCancelledSnippetAttachesNothing();
  testSnippetTheComposerDoesNotTakeStaysInTheDialog();
  await testCopyWritesTheTextAsTyped();
  await testCopyThatIsRefusedSaysSo();
  testBarMarksWhatItLeavesToTheMenu();
  testMoreButtonOpensTheMenu();
  testKeysOfTheMenu();
  await testMenuItemPressesTheButtonOfTheBar();
  testMenuOfAMessageThatChangedMeanwhile();
  testReplyInThreadOpensThePane();
  testRepliesLinkOpensThePane();
  testReplyIsSentWithItsThread();
  testOnlyTheThreadsRepliesShowInIt();
  testEventAboutTheRootShowsInBothPanes();
  testOpeningTheOpenThreadOnlyFocusesItsComposer();
  testOpeningAnotherThreadReplacesIt();
  testClosingTheThreadHidesThePane();
  testClosingAThreadWhoseRootLeftTheList();
  testEscapeInTheThreadClosesIt();
  testEscapeClosesOnlyTheTopThing();
  testThreadKeepsWhatWasTypedAndNotSent();
  await testClosingTheThreadTakesItsFilesOff();
  testClosingTheThreadEndsAnEdit();
  await testClosingTheThreadCancelsItsRecording();
  testDeletingAReplyInTheThread();
  await testThreadComposerHasItsOwnPopups();
  testPressOnADisabledControlDoesNothing();
  testPressWithoutAnActionDoesNothing();
  testKeysAreThePopupsWhileOneIsOpen();
  testKeysOfAnInputMethodAreNotTheViews();
  testPressOnAPopupsTextKeepsItsKeys();
  testClosedTabHasNoPopup();
  await testPopupTakesThePlaceOfTheOpenOne();
  testEachViewHasItsOwnPopups();
  console.log('userChatPopups.test.js passed');
})().catch(err => {
  console.error(err);
  process.exit(1);
});
