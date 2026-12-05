// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// E2E tests for the user chat's view (media/userChat.js): what it
// says to the daemon and how it takes the daemon's answers and
// events.  The conversation is opened, reloaded and given up on; the
// answers and the events come in any order and more than once; a
// message is sent, settled, failed and sent again; a change the
// server refuses is taken back; of two copies of a message the newer
// one stays, and the root of a thread says how many replies it has;
// the header says who the peer is, the daemon is told how far the
// user has read, and a view that was closed does nothing any more.
// The real modules run in a jsdom page (userChat_helpers.js), driven
// through UserChatView.create, the view's `event`, `users`, `shown`,
// `hidden`, `reconnect` and `dispose`, and the DOM.

const assert = require('assert');
const {
  ME,
  PEER,
  CONVERSATION,
  T0,
  makePage,
  openChat,
  check,
  advance,
  dispatch,
  layout,
  press,
  key,
  type,
  fileOf,
  choose,
  setDocumentHidden,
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
} = require('./userChat_helpers');

const OPEN = {type: 'userChatOpen', peer: PEER};
const TYPING = {type: 'userChatTyping', conversation: CONVERSATION};
// How tall the tests that lay a list out make each of its children.
const ROW_PX = 50;

/**
 * A pane's list as it reads, top to bottom: the text of each message
 * and, in brackets, each line between them (a day, "New", a thread's
 * count).
 */
function lines(chat, pane) {
  return Array.from(chat[pane || 'main'].list.children)
    .slice(1)
    .map(node =>
      node.classList.contains('uc-row')
        ? node.querySelector('.uc-body').textContent
        : '[' + node.textContent + ']',
    );
}

/**
 * The notice in place of the main list: its title, its text and
 * whether it has a "Try again"; null while the list is shown.
 */
function blankOf(chat) {
  const blank = chat.view.el.querySelector('.uc-blank');
  assert.strictEqual(
    chat.main.el.classList.contains('uc-blanked'),
    !blank.hidden,
  );
  if (blank.hidden) return null;
  const text = blank.querySelector('.uc-blank-text');
  return {
    title: blank.querySelector('.uc-blank-title').textContent,
    text: text ? text.textContent : '',
    retry: Boolean(button(blank, 'reopen')),
  };
}

const LOADING = {title: 'Loading messages…', text: '', retry: false};
const NO_ANSWER = {
  title: 'No answer',
  text: 'The machine did not answer. Check the connection and try again.',
  retry: true,
};

/** A userChatError of `code` that names what failed with `names`. */
function failure(code, text, names) {
  return Object.assign({type: 'userChatError', text, code}, names);
}

/**
 * The userChatError for the page of a thread (0: the main list)
 * before `before` (0: the newest page), which could not be read.
 */
function noPage(thread, before) {
  return failure('unavailable', 'The chat server cannot be reached.', {
    conversation: CONVERSATION,
    command: 'userChatHistory',
    thread,
    before,
  });
}

/** A `read` event: `user` has read up to message `id`. */
function readEvent(user, id, conversation) {
  return {
    type: 'userChatEvent',
    conversation: conversation || CONVERSATION,
    members: [ME, PEER],
    kind: 'read',
    read: {user, message: id},
  };
}

/** The userChatRead the view sends for message `id`. */
function readUpTo(id) {
  return {type: 'userChatRead', conversation: CONVERSATION, message: id};
}

/** The userChatHistory the view sends for a page of a thread, or of the main list. */
function historyOf(thread, before) {
  return {
    type: 'userChatHistory',
    conversation: CONVERSATION,
    before: before || 0,
    thread,
  };
}

/**
 * The daemon's answer to the userChatHistory of a thread's newest
 * page: the root and its replies; the user has read up to `mark`.
 */
function threadPage(thread, messages, mark) {
  return history({thread, messages, read: {[ME]: mark}});
}

/**
 * The root of a thread as the server has it after its change number
 * `rev`: `replies` replies, the last of them written at `last`.
 */
function rootOf(id, rev, replies, last) {
  return message(id, {rev, replies, last_reply: last});
}

/**
 * Type `text` into a pane's composer and press Enter.
 *
 * @returns {object} The userChatSend the view sent.
 */
function send(chat, text, pane) {
  const input = chat[pane || 'main'].input;
  type(chat.page, input, text);
  key(chat.page, input, 'Enter');
  const commands = take(chat);
  const command = commands.pop();
  assert.strictEqual(command.type, 'userChatSend');
  assert.deepStrictEqual(commands, commands.length ? [TYPING] : []);
  return command;
}

/** The message of a userChatSend as the server stores it under `id`. */
function stored(command, id, fields) {
  return message(
    id,
    Object.assign(
      {
        sender: ME,
        text: command.text,
        thread: command.thread,
        client_id: command.clientId,
      },
      fields,
    ),
  );
}

/** The daemon's answer to a userChatSend: the message `m` it became. */
function sentAnswer(command, m) {
  return {
    type: 'userChatSent',
    conversation: CONVERSATION,
    clientId: command.clientId,
    message: m,
  };
}

/** The row of a message that is not sent yet, by its userChatSend. */
function unsentRow(chat, command, pane) {
  return chat[pane || 'main'].list.querySelector(
    `[data-key="c${command.clientId}"]`,
  );
}

/** What stands under an unsent message: "Sending…", or why it failed. */
function stateOf(row) {
  return row.querySelector('.uc-state').textContent;
}

/** The reactions a row shows: the emoji and the count of each. */
function reactionsOf(row) {
  return Array.from(row.querySelectorAll('.uc-reaction[data-emoji]')).map(
    pill =>
      pill.dataset.emoji +
      ' ' +
      pill.querySelector('.uc-reaction-count').textContent,
  );
}

/** What the main list says of a message's thread: "2 replies"; '' for none. */
function repliesOf(chat, id) {
  const link = rowOf(chat, id).querySelector('.uc-thread-link');
  return link ? link.firstChild.textContent : '';
}

/** What stands under the main composer; '' when nothing does. */
function noticeOf(chat, pane) {
  const notice = chat[pane || 'main'].el.querySelector('.uc-notice');
  return notice.hidden ? '' : notice.textContent;
}

/** The header's line about the peer: the dot, its tooltip, the words. */
function presenceOf(chat) {
  const dot = chat.view.el.querySelector('.uc-dot');
  const status = chat.view.el.querySelector('.uc-status');
  return {
    online: dot.classList.contains('uc-online'),
    dot: dot.title,
    status: status.textContent,
    typing: status.classList.contains('uc-typing'),
  };
}

/** The peer's typing notice as the daemon passes it on. */
function typingOf(user, conversation) {
  return {
    type: 'userChatTyping',
    conversation: conversation || CONVERSATION,
    user,
  };
}

/**
 * A `users` event of the daemon: the page's user is online, the peer
 * as `online` says; left out, the peer is not listed.
 */
function usersEvent(online) {
  const users = [{email: ME, owner: true, online: true, lastLogin: 1764800000}];
  if (online !== undefined) {
    users.push({email: PEER, owner: false, online, lastLogin: 1764800000});
  }
  return {type: 'users', me: ME, isOwner: true, chat: true, users};
}

/** The userChatError for a change of message `id` the server refused. */
function refused(id) {
  return failure('forbidden', 'The server said no to ' + id + '.', {
    conversation: CONVERSATION,
    message: id,
  });
}

/** The user presses the first reaction under message `id`. */
function react(chat, id) {
  const pill = rowOf(chat, id).querySelector('.uc-reaction[data-emoji]');
  press(chat.page, pill);
}

/** The user edits message `id` of the main list to `text`. */
function edit(chat, id, text) {
  press(chat.page, button(rowOf(chat, id), 'edit'));
  type(chat.page, chat.main.input, text);
  key(chat.page, chat.main.input, 'Enter');
}

/** The user deletes message `id` of a pane and says yes to the question. */
function remove(chat, id, pane) {
  press(chat.page, button(rowOf(chat, id, pane), 'delete'));
  press(chat.page, button(chat.view.el, 'confirm'));
}

/**
 * The daemon's event reaches every view of the page as main.js
 * passes it: the same object to each, which no view may change for
 * the next one.
 */
function feed(views, ev) {
  const before = plain(ev);
  for (const view of views) view.event(ev);
  assert.deepStrictEqual(plain(ev), before);
}

/** What the main list of a view says, top to bottom. */
function bodiesOf(view) {
  return Array.from(view.el.querySelectorAll('.uc-main .uc-row .uc-body')).map(
    node => node.textContent,
  );
}

/** Everything the view shows, to see that nothing changed. */
function snapshot(chat) {
  return chat.view.el.innerHTML;
}

/**
 * The daemon sends `ev` twice.  The second time changes nothing and
 * sends nothing.
 *
 * @returns {Array<object>} What the view sent the first time.
 */
function twice(chat, ev) {
  chat.view.event(plain(ev));
  const commands = take(chat);
  const shown = snapshot(chat);
  chat.view.event(plain(ev));
  assert.strictEqual(snapshot(chat), shown, ev.kind);
  assert.deepStrictEqual(take(chat), [], ev.kind);
  return commands;
}

/** Open the thread of message `id`: the view asks for its newest page. */
function openThread(chat, id) {
  press(chat.page, button(rowOf(chat, id), 'thread'));
  const commands = take(chat);
  assert.deepStrictEqual(commands, [historyOf(id)]);
}

/**
 * For makePage's `before`: every element stands ROW_PX below the
 * sibling before it, as the children of a list do (jsdom lays
 * nothing out).
 */
function stacked(win) {
  Object.defineProperty(win.HTMLElement.prototype, 'offsetTop', {
    configurable: true,
    get() {
      const at = Array.prototype.indexOf.call(this.parentNode.children, this);
      return at * ROW_PX;
    },
  });
}

/**
 * Give a pane's list the sizes of a browser: `height` of it is on
 * screen, and it is as long as its children, ROW_PX each.
 */
function layoutList(pane, height) {
  layout(pane.scroll, {clientHeight: height});
  Object.defineProperty(pane.scroll, 'scrollHeight', {
    configurable: true,
    get: () => pane.list.children.length * ROW_PX,
  });
}

/** The user scrolls a pane's list to `top`. */
function scrollTo(page, pane, top) {
  pane.scroll.scrollTop = top;
  dispatch(page, pane.scroll, new page.win.Event('scroll'));
}

// ---- Opening ---------------------------------------------------------------

function testCreateAsksForTheConversation() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  assert.deepStrictEqual(take(chat), [OPEN]);
  // Until the answer comes the list's place says that it is loading.
  assert.deepStrictEqual(blankOf(chat), LOADING);
  assert.strictEqual(button(chat.view.el, 'send').disabled, true);

  chat.view.event(
    opened({
      messages: [message(1), message(2, {sender: ME, text: 'hi *you*'})],
    }),
  );
  assert.strictEqual(blankOf(chat), null);
  assert.deepStrictEqual(texts(chat), ['message 1', 'hi you']);
  assert.strictEqual(
    rows(chat)[1].querySelector('.uc-body strong').textContent,
    'you',
  );
  // The newest message is on screen: the daemon is told it was read.
  assert.deepStrictEqual(take(chat), [readUpTo(2)]);
  // The answer came: nothing is waited for any more.
  advance(page, 60000);
  assert.strictEqual(blankOf(chat), null);
  assert.deepStrictEqual(take(chat), []);
}

function testAnswerOfAnotherChatIsIgnored() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  chat.view.event(opened({peer: 'other@z.org', messages: [message(1)]}));
  assert.deepStrictEqual(texts(chat), []);
  assert.deepStrictEqual(blankOf(chat), LOADING);
  // Nor does it end the wait for the view's own answer.
  advance(page, 20000);
  assert.deepStrictEqual(blankOf(chat), NO_ANSWER);
}

function testFieldsTheDaemonLeavesOutOfTheAnswer() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  take(chat);
  chat.view.event({
    type: 'userChatOpened',
    peer: PEER,
    conversation: CONVERSATION,
    members: null,
    messages: null,
    read: null,
    limits: null,
  });
  // No messages, and none before them.
  assert.strictEqual(blankOf(chat), null);
  assert.deepStrictEqual(lines(chat), []);
  assert.strictEqual(button(chat.main.list, 'older'), null);
  // The limits are the tunnel server's defaults: 40,000 characters.
  type(page, chat.main.input, 'x'.repeat(40001));
  key(page, chat.main.input, 'Enter');
  assert.deepStrictEqual(take(chat), [TYPING]);
  assert.strictEqual(
    noticeOf(chat),
    'This message is 40,001 characters long. ' +
      'The longest a message can be is 40,000.',
  );
  // The members are the two users: the peer can be mentioned.
  const command = send(chat, '@kim hello');
  assert.strictEqual(command.conversation, CONVERSATION);
  assert.strictEqual(noticeOf(chat), '');
  const mention = rows(chat)[0].querySelector('.uc-mention');
  assert.strictEqual(mention.textContent, '@kim');
  assert.strictEqual(mention.title, PEER);
}

function testAnswerWithoutReadMarksLeavesEverythingUnread() {
  const page = makePage();
  const chat = openChat(page, {
    read: null,
    messages: [message(1, {sender: ME}), message(2), message(3)],
  });
  // The line stands over the first message of the peer.
  assert.deepStrictEqual(lines(chat), [
    '[Today]',
    'message 1',
    '[New]',
    'message 2',
    'message 3',
  ]);
  assert.deepStrictEqual(take(chat), [OPEN, readUpTo(3)]);
}

function testFieldsTheDaemonLeavesOutOfAMessage() {
  const page = makePage();
  const size = page.win.UserChatFormat.size;
  const bare = {id: 3, conversation: CONVERSATION, sender: PEER, ts: T0 - 9e4};
  const full = message(4, {
    files: [
      {id: 9},
      {
        id: 10,
        name: 'Photo.PNG',
        type: 'IMAGE/PNG; charset=binary',
        size: 2048,
        meta: {w: 4, h: 2},
      },
    ],
    reactions: [
      {emoji: '👍', users: null},
      {emoji: '🎉', users: [PEER, ME]},
    ],
    previews: [{url: 'https://example.org/', title: 'Example'}],
  });
  const chat = openChat(page, {messages: [bare, full]});

  // What a message lacks reads as empty: a row with a name and a time.
  const [first, second] = rows(chat);
  assert.strictEqual(first.dataset.key, 'm3');
  assert.strictEqual(first.querySelector('.uc-sender').textContent, 'kim');
  assert.strictEqual(first.querySelector('.uc-body').textContent, '');
  assert.strictEqual(first.className, 'uc-row');
  for (const part of ['files', 'previews', 'reactions', 'summary', 'state']) {
    assert.strictEqual(first.querySelector('.uc-' + part).children.length, 0);
  }

  // A file without a name, a type or a size is a card to download.
  const [card, image] = second.querySelectorAll('.uc-file');
  assert.strictEqual(card.className, 'uc-file uc-file-file');
  assert.strictEqual(card.querySelector('.uc-file-name').textContent, 'file');
  assert.strictEqual(
    card.querySelector('.uc-file-info').textContent,
    'File · ' + size(0),
  );
  // A type is read without its parameters, whatever its case.
  assert.strictEqual(image.className, 'uc-file uc-file-image');
  assert.strictEqual(image.querySelector('.uc-image').title, 'Photo.PNG');
  // A reaction without its users has none.
  assert.deepStrictEqual(reactionsOf(second), ['👍 0', '🎉 2']);
  assert.deepStrictEqual(
    Array.from(second.querySelectorAll('.uc-reaction[data-emoji]')).map(pill =>
      pill.getAttribute('aria-pressed'),
    ),
    ['false', 'true'],
  );
  assert.strictEqual(
    second.querySelector('.uc-preview-title').textContent,
    'Example',
  );

  // A message without `rev` is one of a tunnel server that does not
  // number the changes.  Its copies are taken in the order they come
  // in; none of them takes the place of a copy that has a `rev`.
  const late = Object.assign({}, bare, {text: 'edited', edited: T0});
  chat.view.event(chatEvent('edit', late));
  chat.view.event(chatEvent('edit', Object.assign({}, late, {id: 4})));
  assert.deepStrictEqual(texts(chat), ['edited (edited)', 'message 4']);
}

// Each code of DESIGN 4.4 and what the view calls it; a code it does
// not know has a plain title.  The daemon has two sentences for
// `unavailable` (the tunnel server cannot be reached, it has no chat
// yet): the title is true over both.
const OPEN_FAILURES = [
  ['signed_out', 'Chat is switched off'],
  ['unavailable', 'The chat is not available'],
  ['forbidden', 'Not allowed'],
  ['not_found', 'Not found'],
  ['too_large', 'Too large'],
  ['quota', 'Out of space'],
  ['rate', 'Too many requests'],
  ['invalid', 'Not accepted'],
  ['teapot', 'The chat could not be opened'],
  [undefined, 'The chat could not be opened'],
];

function testOpenThatFailsSaysWhy() {
  for (const [code, title] of OPEN_FAILURES) {
    const page = makePage();
    const chat = openChat(page, {opened: false});
    const text = 'The daemon says ' + code + '.';
    type(page, chat.main.input, 'a draft');
    assert.deepStrictEqual(take(chat), [OPEN], code);

    chat.view.event(failure(code, text, {peer: PEER}));
    assert.deepStrictEqual(blankOf(chat), {title, text, retry: true}, code);
    assert.strictEqual(button(chat.view.el, 'reopen').textContent, 'Try again');
    assert.strictEqual(chat.main.input.value, 'a draft');
    assert.strictEqual(button(chat.main.el, 'send').disabled, true);
    assert.strictEqual(button(chat.main.el, 'attach').disabled, true);
    // The failure is the answer: no "No answer" follows it.
    advance(page, 20000);
    assert.deepStrictEqual(blankOf(chat), {title, text, retry: true}, code);

    press(page, button(chat.view.el, 'reopen'));
    assert.deepStrictEqual(take(chat), [OPEN], code);
    assert.deepStrictEqual(blankOf(chat), LOADING);
    assert.strictEqual(page.doc.activeElement, chat.main.input);
    assert.strictEqual(chat.main.input.value, 'a draft');

    chat.view.event(opened({messages: [message(1)]}));
    assert.strictEqual(blankOf(chat), null);
    assert.deepStrictEqual(texts(chat), ['message 1']);
    assert.strictEqual(chat.main.input.value, 'a draft');
    assert.strictEqual(button(chat.main.el, 'send').disabled, false);
    assert.strictEqual(button(chat.main.el, 'attach').disabled, false);
  }
}

function testOpenFailureWithoutATextAndOfAnotherChat() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  chat.view.event({type: 'userChatResync'});
  // The failure of another chat's open is not this view's.
  chat.view.event(failure('forbidden', 'Not yours.', {peer: 'other@z.org'}));
  assert.deepStrictEqual(blankOf(chat), LOADING);
  // A daemon that gives no sentence still gets one shown.
  chat.view.event({type: 'userChatError', code: 'unavailable', peer: PEER});
  assert.deepStrictEqual(blankOf(chat), {
    title: 'The chat is not available',
    text: 'Something went wrong.',
    retry: true,
  });
  // The other chat's failure does not take this view's notice away.
  chat.view.event(failure('forbidden', 'Not yours.', {peer: 'other@z.org'}));
  assert.strictEqual(blankOf(chat).text, 'Something went wrong.');
  // The failure was the answer to the first of two opens: the other
  // answer is still waited for, and does not come in time.
  advance(page, 20000);
  assert.deepStrictEqual(blankOf(chat), NO_ANSWER);
  // It comes late.  Both opens have their answer now: the next one
  // is waited for by itself, and its answer ends the wait.
  const answer = opened({messages: [message(1)], read: {[ME]: 1}});
  chat.view.event(answer);
  chat.view.event({type: 'userChatResync'});
  chat.view.event(answer);
  advance(page, 20000);
  assert.strictEqual(blankOf(chat), null);
}

function testWhatTheDaemonSaysIsShownAsText() {
  const page = makePage();
  const markup = '<img src=x onerror="window.hacked=1"><b>bold</b>';
  const chat = openChat(page, {opened: false});
  // Why the open failed.
  chat.view.event(failure('forbidden', markup, {peer: PEER}));
  assert.strictEqual(blankOf(chat).text, markup);
  press(page, button(chat.view.el, 'reopen'));
  chat.view.event(opened({messages: [message(1)], read: {[ME]: 1}}));
  take(chat);
  // Why a message was not sent, and why a change was refused.
  const command = send(chat, 'hello');
  chat.view.event(
    failure('invalid', markup, {
      conversation: CONVERSATION,
      clientId: command.clientId,
    }),
  );
  assert.strictEqual(
    unsentRow(chat, command).querySelector('.uc-send-error').textContent,
    'Not sent. ' + markup,
  );
  chat.view.event(
    failure('invalid', markup, {conversation: CONVERSATION, message: 1}),
  );
  assert.strictEqual(noticeOf(chat), markup);
  assert.strictEqual(chat.view.el.querySelector('img, b'), null);
  assert.strictEqual(page.win.hacked, undefined);
}

function testOpenThatIsNeverAnsweredTimesOut() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  type(page, chat.main.input, 'a draft');
  take(chat);
  advance(page, 19999);
  assert.deepStrictEqual(blankOf(chat), LOADING);
  advance(page, 1);
  assert.deepStrictEqual(blankOf(chat), NO_ANSWER);
  assert.strictEqual(button(chat.main.el, 'send').disabled, true);

  const blank = chat.view.el.querySelector('.uc-blank');
  press(page, button(blank, 'reopen'));
  assert.deepStrictEqual(take(chat), [OPEN]);
  assert.deepStrictEqual(blankOf(chat), LOADING);
  assert.strictEqual(page.doc.activeElement, chat.main.input);
  // The second try is waited for as long as the first.
  advance(page, 19999);
  assert.deepStrictEqual(blankOf(chat), LOADING);
  advance(page, 1);
  assert.deepStrictEqual(blankOf(chat), NO_ANSWER);
  assert.strictEqual(chat.main.input.value, 'a draft');
  assert.deepStrictEqual(take(chat), []);
}

function testAnswerThatComesAfterTheTimeOutIsTaken() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  const late = opened({messages: [message(1)], read: {[ME]: 1}});
  advance(page, 20000);
  assert.deepStrictEqual(blankOf(chat), NO_ANSWER);
  // The user asks again, and then the first answer comes after all.
  // It is shown, and it is not the answer to the second open, which
  // is waited for as long as any: 20 seconds from its asking.
  press(page, button(chat.view.el, 'reopen'));
  advance(page, 1000);
  chat.view.event(late);
  assert.deepStrictEqual(texts(chat), ['message 1']);
  advance(page, 18999);
  assert.strictEqual(blankOf(chat), null);
  advance(page, 1);
  assert.deepStrictEqual(blankOf(chat), NO_ANSWER);
  chat.view.event(late);
  assert.strictEqual(blankOf(chat), null);
  take(chat);

  // Every open has its answer now, late as it came, and one more
  // that nobody asked for counts for nothing: the next open is
  // waited for by itself, and its answer ends the wait.
  chat.view.event(late);
  chat.view.event({type: 'userChatResync'});
  chat.view.event(
    opened({messages: [message(1), message(2)], read: {[ME]: 1}}),
  );
  advance(page, 20000);
  assert.strictEqual(blankOf(chat), null);
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2']);
  assert.deepStrictEqual(take(chat), [OPEN, readUpTo(2)]);
}

function testFailedOpenDropsTheEventsKeptForIt() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  chat.view.event(chatEvent('message', message(5, {text: 'as written'})));
  chat.view.event(failure('unavailable', 'Try later.', {peer: PEER}));
  press(page, button(chat.view.el, 'reopen'));
  // The page of the second try was read after the event was written,
  // and after the edit that followed it: the event must not undo it.
  chat.view.event(
    opened({messages: [message(5, {text: 'as edited', edited: T0})]}),
  );
  assert.deepStrictEqual(texts(chat), ['as edited (edited)']);
}

// ---- Reloading -------------------------------------------------------------

function testResyncReloadsAndKeepsTheDraft() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(1), message(2, {sender: ME})],
    read: {[ME]: 2},
  });
  assert.deepStrictEqual(take(chat), [OPEN]);
  type(page, chat.main.input, 'half a thought');
  assert.deepStrictEqual(take(chat), [TYPING]);

  chat.view.event({type: 'userChatResync'});
  assert.deepStrictEqual(take(chat), [OPEN]);
  // The list stays while the fresh page is on its way.
  assert.strictEqual(blankOf(chat), null);
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2']);

  chat.view.event(
    opened({
      messages: [
        message(2, {sender: ME, text: 'two, edited', edited: T0}),
        message(3),
      ],
      read: {[ME]: 2},
    }),
  );
  // The fresh page is the list now: what it does not hold is gone.
  assert.deepStrictEqual(lines(chat), [
    '[Today]',
    'two, edited (edited)',
    '[New]',
    'message 3',
  ]);
  assert.deepStrictEqual(take(chat), [readUpTo(3)]);
  assert.strictEqual(chat.main.input.value, 'half a thought');
  assert.strictEqual(button(chat.main.el, 'send').disabled, false);

  // The limits are those of the newest answer: the draft is too long
  // for them now, and stays in the box.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(
    opened({
      messages: [message(3)],
      read: {[ME]: 3},
      limits: {fileBytes: 26214400, textChars: 10, filesPerMessage: 10},
    }),
  );
  key(page, chat.main.input, 'Enter');
  assert.deepStrictEqual(take(chat), [OPEN]);
  assert.strictEqual(
    noticeOf(chat),
    'This message is 14 characters long. ' +
      'The longest a message can be is 10.',
  );
  assert.strictEqual(chat.main.input.value, 'half a thought');
}

function testReloadThatIsNeverAnsweredTimesOut() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)]});
  type(page, chat.main.input, 'half a thought');
  take(chat);
  chat.view.event({type: 'userChatResync'});
  advance(page, 20000);
  assert.deepStrictEqual(blankOf(chat), NO_ANSWER);
  assert.strictEqual(button(chat.main.el, 'send').disabled, true);
  assert.strictEqual(chat.main.input.value, 'half a thought');

  press(page, button(chat.view.el, 'reopen'));
  assert.deepStrictEqual(blankOf(chat), LOADING);
  chat.view.event(opened({messages: [message(1), message(2)]}));
  assert.strictEqual(blankOf(chat), null);
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2']);
  assert.strictEqual(chat.main.input.value, 'half a thought');
  assert.deepStrictEqual(take(chat), [OPEN, OPEN, readUpTo(2)]);
}

function testAnswerThatNamesAnotherConversationStartsOver() {
  const page = makePage();
  const reply = message(2, {thread: 1});
  const root = rootOf(1, 2, 1, reply.ts);
  const chat = openChat(page, {messages: [root], read: {[ME]: 2}});
  take(chat);
  openThread(chat, 1);
  // While a reload is on its way a message comes in, which the user
  // reads.  Then the answer names another conversation: the machine
  // signed in to another tunnel server, where the chat with the peer
  // is not the same one.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(chatEvent('message', message(23)));
  const elsewhere = message(1, {conversation: 8, text: 'elsewhere'});
  chat.view.event(opened({conversation: 8, messages: [elsewhere]}));
  // Nothing the view knew is of this conversation: not its messages,
  // not its thread, not how far the user has read.
  assert.deepStrictEqual(texts(chat), ['elsewhere']);
  assert.strictEqual(repliesOf(chat, 1), '');
  assert.strictEqual(chat.thread.el.hidden, true);
  assert.deepStrictEqual(take(chat), [
    OPEN,
    readUpTo(23),
    {type: 'userChatRead', conversation: 8, message: 1},
  ]);
  // What still comes of the old conversation is not the view's.
  chat.view.event(chatEvent('message', message(24)));
  chat.view.event(threadPage(1, [root, reply], 2));
  assert.deepStrictEqual(texts(chat), ['elsewhere']);
  assert.deepStrictEqual(take(chat), []);
}

function testReconnectSendsTheUnsentAgain() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  const held = send(chat, 'the page holds me');
  const lost = send(chat, 'the page does not');
  const failed = send(chat, 'I failed');
  chat.view.event(
    failure('rate', 'Slow down.', {
      conversation: CONVERSATION,
      clientId: failed.clientId,
    }),
  );
  type(page, chat.main.input, 'half a thought');
  take(chat);

  chat.view.reconnect();
  assert.deepStrictEqual(take(chat), [OPEN]);
  assert.strictEqual(blankOf(chat), null);
  chat.view.event(
    opened({messages: [message(1), stored(held, 2)], read: {[ME]: 1}}),
  );
  // The one the page holds is settled; the one it does not hold is
  // sent again as it was first sent; the failed one waits for the user.
  assert.deepStrictEqual(take(chat), [lost, readUpTo(2)]);
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'the page holds me',
    'the page does not',
    'I failed',
  ]);
  assert.strictEqual(rowOf(chat, 2).className, 'uc-row uc-own');
  assert.strictEqual(stateOf(unsentRow(chat, lost)), 'Sending…');
  assert.ok(unsentRow(chat, failed).classList.contains('uc-failed'));
  assert.strictEqual(chat.main.input.value, 'half a thought');

  // A second answer to the same open sends nothing again.
  chat.view.event(
    opened({messages: [message(1), stored(held, 2)], read: {[ME]: 2}}),
  );
  assert.deepStrictEqual(take(chat), []);
  chat.view.event(sentAnswer(lost, stored(lost, 3)));
  assert.deepStrictEqual(take(chat), [readUpTo(3)]);

  // A reload that is not a reconnect sends nothing again, and a page
  // that holds the failed one after all settles it.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(
    opened({
      messages: [
        message(1),
        stored(held, 2),
        stored(lost, 3),
        stored(failed, 4),
      ],
      read: {[ME]: 3},
    }),
  );
  assert.deepStrictEqual(take(chat), [OPEN, readUpTo(4)]);
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'the page holds me',
    'the page does not',
    'I failed',
  ]);
  assert.strictEqual(chat.main.list.querySelector('.uc-unsent'), null);
}

function testReconnectAsksForTheOpenThreadAndSendsItsUnsentAgain() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(1), message(2)],
    read: {[ME]: 2},
  });
  take(chat);
  // A reply left unsent in a thread that was closed since...
  openThread(chat, 1);
  chat.view.event(threadPage(1, [message(1)], 2));
  const closed = send(chat, 'reply to one', 'thread');
  assert.strictEqual(closed.thread, 1);
  press(page, button(chat.thread.el, 'threadClose'));
  // ...and one in the thread that is open.
  openThread(chat, 2);
  chat.view.event(threadPage(2, [message(2)], 2));
  const open = send(chat, 'reply to two', 'thread');

  chat.view.reconnect();
  assert.deepStrictEqual(take(chat), [OPEN]);
  chat.view.event(
    opened({messages: [message(1), message(2)], read: {[ME]: 2}}),
  );
  assert.deepStrictEqual(take(chat), [historyOf(2), open, closed]);
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 2', 'reply to two']);

  // The thread's fresh page holds the reply: it is settled, once.
  const reply = stored(open, 3);
  chat.view.event(threadPage(2, [rootOf(2, 2, 1, reply.ts), reply], 2));
  assert.deepStrictEqual(lines(chat, 'thread'), [
    '[Today]',
    'message 2',
    '[1 reply]',
    'reply to two',
  ]);
  assert.strictEqual(chat.thread.list.querySelector('.uc-unsent'), null);
  assert.strictEqual(repliesOf(chat, 2), '1 reply');
  assert.deepStrictEqual(take(chat), [readUpTo(3)]);

  // The answer for the reply of the closed thread settles it there:
  // when the thread is opened again the reply is shown once, as sent.
  const other = stored(closed, 4);
  const root = rootOf(1, 2, 1, other.ts);
  chat.view.event(sentAnswer(closed, other));
  chat.view.event(chatEvent('edit', root));
  assert.strictEqual(repliesOf(chat, 1), '1 reply');
  assert.deepStrictEqual(take(chat), [readUpTo(4)]);
  press(page, button(chat.thread.el, 'threadClose'));
  openThread(chat, 1);
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1']);
  chat.view.event(threadPage(1, [root, other], 4));
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1', 'reply to one']);
  assert.strictEqual(chat.thread.list.querySelector('.uc-unsent'), null);
}

function testReconnectLetsTheNextKeyAnnounceTyping() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  type(page, chat.main.input, 'a');
  assert.deepStrictEqual(take(chat), [TYPING]);
  advance(page, 1000);
  type(page, chat.main.input, 'ab');
  assert.deepStrictEqual(take(chat), []);
  // The notice sent before the connection was lost may be lost too.
  chat.view.reconnect();
  type(page, chat.main.input, 'abc');
  assert.deepStrictEqual(take(chat), [OPEN, TYPING]);
}

function testReconnectForgetsTheOpenThatWasOnItsWay() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  // The answer to the first open is lost with the connection: the
  // one answer that comes is the last one to wait for.
  chat.view.reconnect();
  assert.deepStrictEqual(take(chat), [OPEN, OPEN]);
  assert.deepStrictEqual(blankOf(chat), LOADING);
  chat.view.event(chatEvent('message', message(2)));
  chat.view.event(opened({messages: [message(1)]}));
  advance(page, 20000);
  assert.strictEqual(blankOf(chat), null);
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2']);
}

function testReloadKeepsThePlaceOfAListScrolledUp() {
  const page = makePage();
  const numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const chat = openChat(page, {
    messages: numbers.map(id => message(id)),
    read: {[ME]: 10},
  });
  take(chat);
  // Twelve children (the top, the day, ten messages), four on screen;
  // the user scrolls up until message 5 is the first one on screen.
  layoutList(chat.main, 4 * ROW_PX);
  scrollTo(page, chat.main, 6 * ROW_PX);
  assert.strictEqual(rowOf(chat, 5).offsetTop, 0);

  // The fresh page starts at message 4 and ends with a new one.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(
    opened({
      messages: numbers
        .slice(3)
        .concat(11)
        .map(id => message(id)),
      more: true,
      read: {[ME]: 10},
    }),
  );
  // As far from the end as before; the new message (and the line
  // over it) came after the end.
  const scroll = chat.main.scroll;
  assert.strictEqual(scroll.scrollHeight, 11 * ROW_PX);
  assert.strictEqual(scroll.scrollHeight - scroll.scrollTop, 6 * ROW_PX);
  // The end is not on screen: the new message is not read.
  assert.deepStrictEqual(take(chat), [OPEN]);
}

function testFirstOpenGoesToTheNewLine() {
  const page = makePage({before: stacked});
  const chat = openChat(page, {opened: false});
  const numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  take(chat);
  layoutList(chat.main, 4 * ROW_PX);
  chat.view.event(
    opened({messages: numbers.map(id => message(id)), read: {[ME]: 4}}),
  );
  // The line stands over message 5, a little below the top of the
  // screen; the end of the list is not on screen, so nothing is read.
  const line = chat.main.list.querySelector('.uc-new');
  assert.strictEqual(line.nextSibling, rowOf(chat, 5));
  assert.strictEqual(chat.main.scroll.scrollTop, line.offsetTop - 40);
  assert.deepStrictEqual(take(chat), []);
  // The user reads on to the end.
  scrollTo(page, chat.main, chat.main.scroll.scrollHeight - 4 * ROW_PX);
  assert.deepStrictEqual(take(chat), [readUpTo(10)]);

  // A reload does not go back to the line: the list stays at its end.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(
    opened({
      messages: numbers.concat(11).map(id => message(id)),
      read: {[ME]: 4},
    }),
  );
  assert.strictEqual(chat.main.scroll.scrollTop, chat.main.scroll.scrollHeight);
  assert.deepStrictEqual(take(chat), [OPEN, readUpTo(11)]);
}

function testFirstOpenWithTheNewLineNearTheEndReadsEverything() {
  const page = makePage({before: stacked});
  const chat = openChat(page, {opened: false});
  take(chat);
  layoutList(chat.main, 4 * ROW_PX);
  chat.view.event(
    opened({
      messages: [1, 2, 3, 4, 5, 6].map(id => message(id)),
      read: {[ME]: 4},
    }),
  );
  // The line and the two messages under it fit on the screen with
  // the end of the list.
  assert.deepStrictEqual(lines(chat).slice(-3), [
    '[New]',
    'message 5',
    'message 6',
  ]);
  assert.deepStrictEqual(take(chat), [readUpTo(6)]);
}

// ---- Order and duplicates --------------------------------------------------

function testMessagesAreShownInTheOrderTheyWereWrittenIn() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(1), message(2, {sender: ME})],
    read: {[ME]: 2},
  });
  take(chat);
  // Three messages whose events come in another order than the one
  // they were written in; one is the user's, sent from a phone.
  const mine = {sender: ME, client_id: 'm-from-a-phone'};
  assert.deepStrictEqual(twice(chat, chatEvent('message', message(5))), [
    readUpTo(5),
  ]);
  assert.deepStrictEqual(twice(chat, chatEvent('message', message(3))), []);
  assert.deepStrictEqual(
    twice(chat, chatEvent('message', message(4, mine))),
    [],
  );
  assert.deepStrictEqual(
    rows(chat).map(row => row.dataset.key),
    ['m1', 'm2', 'm3', 'm4', 'm5'],
  );
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'message 2',
    'message 3',
    'message 4',
    'message 5',
  ]);

  // What is done to them later reaches each one where it stands.
  const edit = Object.assign({text: 'four, edited', edited: T0}, mine);
  twice(chat, chatEvent('edit', message(4, edit)));
  twice(
    chat,
    chatEvent(
      'react',
      message(1, {reactions: [{emoji: '👍', users: [ME, PEER]}]}),
    ),
  );
  twice(chat, chatEvent('delete', message(3, {text: '', deleted: T0})));
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'message 2',
    'This message was deleted.',
    'four, edited (edited)',
    'message 5',
  ]);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 2']);
  assert.strictEqual(rowOf(chat, 3).className, 'uc-row uc-deleted');

  // A message that was deleted before its event was read comes in as
  // what is left of it, and is shown as a deleted one.
  twice(chat, chatEvent('message', message(6, {text: '', deleted: T0})));
  assert.strictEqual(texts(chat)[5], 'This message was deleted.');
  assert.strictEqual(rowOf(chat, 6).className, 'uc-row uc-deleted');
}

function testWhatIsNotTheViewsOwnIsIgnored() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(1), message(2, {sender: ME})],
    read: {[ME]: 2},
  });
  take(chat);
  const shown = snapshot(chat);
  const there = {conversation: 8};
  const file = {id: 99, name: 'a.txt', type: 'text/plain', size: 1, meta: {}};
  const events = [
    // Another conversation of the same user.
    chatEvent('message', message(3, there)),
    chatEvent('edit', message(2, {conversation: 8, sender: ME, text: 'no'})),
    chatEvent('delete', message(1, {conversation: 8, text: '', deleted: T0})),
    chatEvent(
      'react',
      message(1, {
        conversation: 8,
        reactions: [{emoji: '👍', users: [PEER]}],
      }),
    ),
    readEvent(ME, 0, 8),
    typingOf(PEER, 8),
    {
      type: 'userChatSent',
      conversation: 8,
      clientId: 'm-0011223344556677',
      message: message(4, {conversation: 8, sender: ME}),
    },
    history({conversation: 8, messages: [message(9, there)]}),
    failure('forbidden', 'Not a member.', {conversation: 8}),
    failure('forbidden', 'Not the sender.', {conversation: 8, message: 2}),
    // The sends, uploads and downloads of another view.
    failure('rate', 'Slow down.', {
      conversation: 8,
      clientId: 'm-0011223344556677',
    }),
    {type: 'userChatUploadAck', uploadId: 'u-0011223344556677', seq: 0},
    {type: 'userChatUploaded', uploadId: 'u-0011223344556677', file},
    failure('too_large', 'Too big.', {uploadId: 'u-0011223344556677'}),
    {type: 'userChatFile', file: 99, seq: 0, data: 'QQ==', last: true},
    failure('not_found', 'No such file.', {conversation: 8, file: 99}),
    // What the page asked for itself, and what nobody knows.
    {type: 'userChatConversations', conversations: []},
    failure('signed_out', 'Chat is switched off.', {}),
    {type: 'userChatSomethingNew', conversation: CONVERSATION},
  ];
  for (const ev of events) {
    chat.view.event(ev);
    assert.strictEqual(snapshot(chat), shown, JSON.stringify(ev));
  }
  // The read mark of the other conversation was not taken either:
  // nothing here is read again.
  chat.view.shown();
  assert.deepStrictEqual(take(chat), []);
}

function testEventsBeforeTheFirstAnswerShowAfterIt() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  // The view does not know its conversation yet.
  chat.view.event(chatEvent('message', message(2)));
  chat.view.event(chatEvent('message', message(9, {conversation: 8})));
  chat.view.event(
    chatEvent('react', message(1, {reactions: [{emoji: '👍', users: [ME]}]})),
  );
  assert.deepStrictEqual(texts(chat), []);
  assert.deepStrictEqual(blankOf(chat), LOADING);

  // The page was read before any of them was written.
  chat.view.event(opened({messages: [message(1)], read: {[ME]: 1}}));
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2']);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 1']);
  assert.deepStrictEqual(take(chat), [OPEN, readUpTo(2)]);
}

function testWhatComesWhileAPageIsOnItsWayShowsAtOnceAndStays() {
  const page = makePage();
  const first = message(2, {thread: 1});
  const second = message(5, {thread: 1});
  const root = rootOf(1, 2, 1, first.ts);
  const before = [root, message(3, {sender: ME})];
  const chat = openChat(page, {messages: before, read: {[ME]: 3}});
  take(chat);
  // A thread is opened, and then the daemon says that the
  // conversation must be loaded again: three pages are on their way.
  openThread(chat, 1);
  chat.view.event({type: 'userChatResync'});
  const top = chat.thread.list.firstChild;
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1']);
  assert.strictEqual(top.textContent, 'Loading the replies…');
  // Meanwhile a message and a reply are written, a message is
  // edited and the root gets a reaction.
  const edited = {sender: ME, text: 'three, edited', edited: T0, rev: 2};
  const liked = {rev: 4, reactions: [{emoji: '👍', users: [PEER]}]};
  chat.view.event(chatEvent('message', message(4)));
  chat.view.event(chatEvent('edit', message(3, edited)));
  chat.view.event(chatEvent('message', second));
  chat.view.event(
    chatEvent('react', Object.assign(rootOf(1, 4, 2, second.ts), liked)),
  );
  const main = ['message 1', 'three, edited (edited)', 'message 4'];
  assert.deepStrictEqual(texts(chat), main);
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1', 'message 5']);
  assert.strictEqual(repliesOf(chat, 1), '2 replies');

  // The pages were read before any of that was written: the one the
  // thread asked for first, the main list's, the thread's again.
  chat.view.event(threadPage(1, [root, first], 3));
  chat.view.event(opened({messages: before, read: {[ME]: 3}}));
  chat.view.event(threadPage(1, [root, first], 3));
  assert.deepStrictEqual(texts(chat), main);
  assert.deepStrictEqual(lines(chat, 'thread'), [
    '[Today]',
    'message 1',
    '[2 replies]',
    'message 2',
    'message 5',
  ]);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1, 'thread')), ['👍 1']);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 1']);
  assert.strictEqual(repliesOf(chat, 1), '2 replies');
  assert.strictEqual(top.textContent, '');
  // What came in was read when it came, and is not read again.
  assert.deepStrictEqual(take(chat), [
    OPEN,
    readUpTo(4),
    readUpTo(5),
    historyOf(1),
  ]);
}

function testEventKeptBeforeAReloadDoesNotUndoItsPage() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  // A message comes in while the open is on its way.  Then the
  // daemon says that it may have missed events: here, the edit of
  // that message.
  chat.view.event(chatEvent('message', message(5, {text: 'as written'})));
  chat.view.event({type: 'userChatResync'});
  // The first page was read before the message was written, the
  // second one after its edit.
  const edited = message(5, {text: 'as edited', edited: T0, rev: 2});
  chat.view.event(opened({messages: [message(4)], read: {[ME]: 4}}));
  chat.view.event(opened({messages: [message(4), edited], read: {[ME]: 4}}));
  assert.deepStrictEqual(texts(chat), ['message 4', 'as edited (edited)']);
  assert.deepStrictEqual(take(chat), [OPEN, OPEN, readUpTo(5)]);
}

function testSecondOfTwoOpensThatIsNeverAnsweredTimesOut() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  advance(page, 5000);
  chat.view.event({type: 'userChatResync'});
  advance(page, 1000);
  chat.view.event(opened({messages: [message(1)], read: {[ME]: 1}}));
  assert.strictEqual(blankOf(chat), null);
  // The answer that is still to come never does: 20 seconds after
  // it was asked for, the view says so instead of waiting for ever.
  advance(page, 18999);
  assert.strictEqual(blankOf(chat), null);
  advance(page, 1);
  assert.deepStrictEqual(blankOf(chat), NO_ANSWER);

  press(page, button(chat.view.el, 'reopen'));
  chat.view.event(
    opened({messages: [message(1), message(2)], read: {[ME]: 1}}),
  );
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2']);
  assert.deepStrictEqual(take(chat), [OPEN, OPEN, OPEN, readUpTo(2)]);
}

function testEventsAboutOlderMessagesShowWithTheirPage() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(5), message(6)],
    more: true,
    read: {[ME]: 6},
  });
  take(chat);
  // A change to a message older than the list shows is kept for the
  // page that will bring the message.
  const three = message(3, {text: 'three, edited', edited: T0, rev: 2});
  chat.view.event(chatEvent('edit', three));
  assert.deepStrictEqual(texts(chat), ['message 5', 'message 6']);

  press(page, button(chat.main.list, 'older'));
  assert.deepStrictEqual(take(chat), [historyOf(0, 5)]);
  assert.strictEqual(
    chat.main.list.firstChild.textContent,
    'Loading earlier messages…',
  );
  // While that page is on its way a change to an older message
  // shows no more than before; a new message does.
  chat.view.event(
    chatEvent('edit', message(4, {text: 'four, edited', edited: T0, rev: 2})),
  );
  chat.view.event(chatEvent('message', message(7)));
  assert.deepStrictEqual(texts(chat), ['message 5', 'message 6', 'message 7']);
  assert.deepStrictEqual(take(chat), [readUpTo(7)]);

  // Answers the list did not ask for: another conversation's, another
  // page, a thread's.  They show nothing.
  const waiting = snapshot(chat);
  const others = [
    history({conversation: 8, before: 5, messages: [message(2)]}),
    history({before: 6, messages: [message(2)]}),
    history({before: 5, thread: 5, messages: [message(2)]}),
  ];
  for (const answer of others) {
    chat.view.event(answer);
    assert.strictEqual(snapshot(chat), waiting);
  }

  // The page was read after the edit of message 3 and before the
  // edit of message 4.
  const page2 = history({
    before: 5,
    messages: [three, message(4)],
    read: {[ME]: 7},
  });
  chat.view.event(page2);
  assert.deepStrictEqual(texts(chat), [
    'three, edited (edited)',
    'four, edited (edited)',
    'message 5',
    'message 6',
    'message 7',
  ]);
  // It was the first page: there is nothing earlier to ask for.
  assert.strictEqual(button(chat.main.list, 'older'), null);
  // The same answer again is not asked for any more.
  const done = snapshot(chat);
  chat.view.event(page2);
  assert.strictEqual(snapshot(chat), done);
  assert.deepStrictEqual(take(chat), []);
}

function testEventsAboutOlderRepliesShowWithTheirPage() {
  const page = makePage();
  const replies = [3, 4, 5, 6].map(id => message(id, {thread: 1}));
  const root = message(1, {replies: 4, last_reply: replies[3].ts});
  const chat = openChat(page, {
    messages: [root, message(2, {replies: 1, last_reply: T0 - 60000})],
    read: {[ME]: 9},
  });
  take(chat);
  openThread(chat, 1);
  chat.view.event(
    history({
      thread: 1,
      messages: [root, replies[2], replies[3]],
      more: true,
      read: {[ME]: 9},
    }),
  );
  press(page, button(chat.thread.list, 'older'));
  assert.deepStrictEqual(take(chat), [historyOf(1, 5)]);

  // An older reply of this thread is edited, and one of another
  // thread, which is nothing this pane shows.
  const three = {thread: 1, text: 'three, edited', edited: T0, rev: 2};
  chat.view.event(chatEvent('edit', message(3, three)));
  chat.view.event(
    chatEvent('edit', message(9, {thread: 2, text: 'no', edited: T0})),
  );
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'message 5',
    'message 6',
  ]);
  // The page was read before the edit.  Like every page of a
  // thread it brings the root as well.
  chat.view.event(
    history({
      thread: 1,
      before: 5,
      messages: [root, replies[0], replies[1]],
      read: {[ME]: 9},
    }),
  );
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'three, edited (edited)',
    'message 4',
    'message 5',
    'message 6',
  ]);
  assert.strictEqual(button(chat.thread.list, 'older'), null);
  assert.deepStrictEqual(take(chat), []);
}

function testEarlierPageOfAThreadDoesNotUndoItsRoot() {
  const page = makePage();
  const replies = [3, 4, 5, 6].map(id => message(id, {thread: 1}));
  const root = rootOf(1, 5, 4, replies[3].ts);
  const chat = openChat(page, {messages: [root], read: {[ME]: 9}});
  take(chat);
  openThread(chat, 1);
  chat.view.event(
    history({
      thread: 1,
      messages: [root, replies[2], replies[3]],
      more: true,
      read: {[ME]: 9},
    }),
  );
  press(page, button(chat.thread.list, 'older'));
  assert.deepStrictEqual(take(chat), [historyOf(1, 5)]);
  // While the earlier page is on its way the root is edited and a
  // reply is written.  Every page of a thread brings its root: this
  // one was read before either happened.
  const edited = {text: 'one, edited', edited: T0, rev: 6};
  const counted = {replies: 5, last_reply: message(7).ts, rev: 7};
  chat.view.event(chatEvent('edit', Object.assign({}, root, edited)));
  chat.view.event(chatEvent('message', message(7, {thread: 1})));
  chat.view.event(chatEvent('edit', Object.assign({}, root, edited, counted)));
  chat.view.event(
    history({
      thread: 1,
      before: 5,
      messages: [root, replies[0], replies[1]],
      read: {[ME]: 9},
    }),
  );
  assert.deepStrictEqual(lines(chat, 'thread'), [
    '[Today]',
    'one, edited (edited)',
    '[5 replies]',
    'message 3',
    'message 4',
    'message 5',
    'message 6',
    'message 7',
  ]);
  assert.deepStrictEqual(texts(chat), ['one, edited (edited)']);
  assert.strictEqual(repliesOf(chat, 1), '5 replies');
  assert.deepStrictEqual(take(chat), []);
}

function testFailedHistoryRequestSaysSoAndCanBeAskedAgain() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(5), message(6)],
    more: true,
    read: {[ME]: 7},
  });
  take(chat);
  // The first page of a thread fails: the thread says so itself, and
  // a reply that came meanwhile stays under the root, counted on it.
  openThread(chat, 6);
  const top = chat.thread.list.firstChild;
  const counted = rootOf(6, 2, 1, message(7).ts);
  chat.view.event(chatEvent('message', message(7, {thread: 6})));
  chat.view.event(chatEvent('edit', counted));
  chat.view.event(noPage(6, 0));
  assert.strictEqual(
    noticeOf(chat, 'thread'),
    'The chat server cannot be reached.',
  );
  assert.strictEqual(noticeOf(chat), '');
  assert.deepStrictEqual(
    Array.from(top.children, node => node.textContent),
    ['The replies could not be loaded.', 'Try again'],
  );
  assert.deepStrictEqual(lines(chat, 'thread'), [
    '[Today]',
    'message 6',
    '[1 reply]',
    'message 7',
  ]);
  assert.strictEqual(repliesOf(chat, 6), '1 reply');
  // "Try again" asks for the page again; its button goes, so the
  // focus moves to the thread's first row.
  press(page, button(top, 'rethread'));
  assert.deepStrictEqual(take(chat), [historyOf(6)]);
  assert.strictEqual(top.textContent, 'Loading the replies…');
  assert.strictEqual(page.doc.activeElement, rowOf(chat, 6, 'thread'));
  // A reload asks for the thread too, and its top line says so.  Of
  // the two requests on their way the first fails: the page of the
  // other is shown when it comes, and nothing is said to be missing.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(
    opened({messages: [message(5), counted], more: true, read: {[ME]: 7}}),
  );
  assert.deepStrictEqual(take(chat), [OPEN, historyOf(6)]);
  assert.strictEqual(top.textContent, 'Loading the replies…');
  chat.view.event(noPage(6, 0));
  assert.strictEqual(top.children.length, 2);
  chat.view.event(threadPage(6, [counted, message(7, {thread: 6})], 7));
  assert.strictEqual(top.textContent, '');

  // An earlier page fails: it can be asked for again, and a change
  // that came for it meanwhile shows with the page that comes then.
  press(page, button(chat.main.list, 'older'));
  chat.view.event(
    chatEvent('edit', message(4, {text: 'four, edited', edited: T0})),
  );
  chat.view.event(noPage(0, 5));
  assert.deepStrictEqual(texts(chat), ['message 5', 'message 6']);
  press(page, button(chat.main.list, 'older'));
  assert.deepStrictEqual(take(chat), [historyOf(0, 5), historyOf(0, 5)]);
  chat.view.event(
    history({
      before: 5,
      messages: [message(4, {text: 'four, edited', edited: T0})],
      read: {[ME]: 7},
    }),
  );
  assert.deepStrictEqual(texts(chat), [
    'four, edited (edited)',
    'message 5',
    'message 6',
  ]);
}

function testOnlyTheFailureOfAHistoryRequestEndsIt() {
  const page = makePage();
  const reply = id => message(id, {thread: 6});
  const root = rootOf(6, 5, 4, reply(10).ts);
  const liked = message(7, {reactions: [{emoji: '👍', users: [PEER]}]});
  const chat = openChat(page, {
    messages: [root, liked],
    more: true,
    read: {[ME]: 10},
  });
  const tops = () =>
    [chat.main, chat.thread].map(pane => pane.list.firstChild.textContent);
  const refusal = (text, command) =>
    failure('rate', text, {conversation: CONVERSATION, message: 7, command});
  take(chat);
  openThread(chat, 6);
  chat.view.event(
    history({
      thread: 6,
      messages: [root, reply(9), reply(10)],
      more: true,
      read: {[ME]: 10},
    }),
  );
  // Both panes wait for an earlier page.
  press(page, button(chat.main.list, 'older'));
  press(page, button(chat.thread.list, 'older'));
  assert.deepStrictEqual(take(chat), [historyOf(0, 6), historyOf(6, 9)]);
  const waiting = tops();
  assert.deepStrictEqual(waiting, Array(2).fill('Loading earlier messages…'));

  // Meanwhile the user adds a reaction, which the server refuses: it
  // is taken back.
  react(chat, 7);
  chat.view.event(refusal('Too many requests.', 'userChatReact'));
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 7)), ['👍 1']);
  assert.strictEqual(noticeOf(chat), 'Too many requests.');
  // A read mark that could not be stored names a message too, and is
  // no change of it to take back.
  react(chat, 7);
  chat.view.event(refusal('Not stored.', 'userChatRead'));
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 7)), ['👍 2']);
  assert.strictEqual(noticeOf(chat), 'Not stored.');
  // An older daemon does not say which command failed (a typing
  // notice, say): the failure is said, and that is all.  The failure
  // of a page nobody waits for is not even said.
  chat.view.event(failure('rate', 'Slow down.', {conversation: CONVERSATION}));
  chat.view.event(noPage(5, 9));
  chat.view.event(noPage(0, 9));
  assert.strictEqual(noticeOf(chat), 'Slow down.');
  assert.deepStrictEqual(tops(), waiting);

  // The page of the thread fails: the thread alone stops waiting,
  // and says so.
  chat.view.event(noPage(6, 9));
  assert.strictEqual(
    noticeOf(chat, 'thread'),
    'The chat server cannot be reached.',
  );
  assert.strictEqual(noticeOf(chat), 'Slow down.');
  assert.ok(button(chat.thread.list, 'older'));
  assert.strictEqual(tops()[0], waiting[0]);
  // The page of the main list did not fail: it is shown when it comes.
  chat.view.event(
    history({before: 6, messages: [message(5)], read: {[ME]: 10}}),
  );
  assert.deepStrictEqual(texts(chat), ['message 5', 'message 6', 'message 7']);
}

function testAnswerForAThreadThatIsNotOpenAnyMoreIsIgnored() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(1), message(2)],
    read: {[ME]: 4},
  });
  const one = threadPage(1, [message(1), message(3, {thread: 1})], 4);
  const two = threadPage(2, [message(2), message(4, {thread: 2})], 4);
  take(chat);
  // The thread is closed before its page comes.
  openThread(chat, 1);
  press(page, button(chat.thread.el, 'threadClose'));
  const closed = snapshot(chat);
  chat.view.event(one);
  assert.strictEqual(snapshot(chat), closed);
  // Another thread is opened: the page of the first is not its own.
  openThread(chat, 1);
  openThread(chat, 2);
  chat.view.event(one);
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 2']);
  chat.view.event(two);
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 2', 'message 4']);
  // The same answer once more is not one the pane asked for.
  const shown = snapshot(chat);
  chat.view.event(two);
  assert.strictEqual(snapshot(chat), shown);
  assert.deepStrictEqual(take(chat), []);
}

function testPageOfAThreadBringsItsRootUpToDate() {
  const page = makePage();
  const reply = message(7, {thread: 1});
  const root = message(1, {replies: 1, last_reply: reply.ts});
  const chat = openChat(page, {
    messages: [message(1), message(2)],
    read: {[ME]: 7},
  });
  take(chat);
  // The main list's page was read before the reply was written; the
  // thread's page knows of it.  This daemon leaves the read marks
  // out of the answer: they stay as they are.
  openThread(chat, 1);
  chat.view.event(history({thread: 1, messages: [root, reply], read: null}));
  assert.strictEqual(repliesOf(chat, 1), '1 reply');
  assert.deepStrictEqual(take(chat), []);

  // After a reload the main list no longer holds the root: the
  // thread's page does not put it there.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(
    opened({messages: [message(5), message(6)], more: true, read: {[ME]: 7}}),
  );
  assert.deepStrictEqual(take(chat), [OPEN, historyOf(1)]);
  chat.view.event(threadPage(1, [root, reply], 7));
  assert.deepStrictEqual(texts(chat), ['message 5', 'message 6']);
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1', 'message 7']);
}

function testReloadEndsTheWaitForAnEarlierPage() {
  const page = makePage();
  // Messages 1 and 2 stand before the page the list holds; message 3
  // has four replies, the thread's newest page holds two of them.
  const replies = [4, 5, 6, 7].map(id => message(id, {thread: 3}));
  const root = message(3, {replies: 4, last_reply: replies[3].ts});
  const newest = {
    messages: [root, message(8), message(9)],
    more: true,
    read: {[ME]: 9},
  };
  const newestReplies = history({
    thread: 3,
    messages: [root, replies[2], replies[3]],
    more: true,
    read: {[ME]: 9},
  });
  const chat = openChat(page, newest);
  take(chat);
  openThread(chat, 3);
  chat.view.event(newestReplies);
  // Both panes wait for an earlier page when the daemon says that
  // the conversation must be loaded again.
  press(page, button(chat.main.list, 'older'));
  press(page, button(chat.thread.list, 'older'));
  assert.deepStrictEqual(take(chat), [historyOf(0, 3), historyOf(3, 6)]);
  chat.view.event({type: 'userChatResync'});
  chat.view.event(opened(newest));
  assert.deepStrictEqual(take(chat), [OPEN, historyOf(3)]);
  // The main list can be asked for its earlier page again; the
  // thread waits for its newest page now.
  assert.ok(button(chat.main.list, 'older'));

  // The pages asked for before the reload come after all: nobody
  // waits for them any more.
  const waiting = snapshot(chat);
  const main = history({
    before: 3,
    messages: [message(1), message(2)],
    read: {[ME]: 9},
  });
  const thread = history({
    thread: 3,
    before: 6,
    messages: [root, replies[0], replies[1]],
    read: {[ME]: 9},
  });
  chat.view.event(main);
  chat.view.event(thread);
  assert.strictEqual(snapshot(chat), waiting);

  // Asked for again, they are taken.
  chat.view.event(newestReplies);
  press(page, button(chat.main.list, 'older'));
  press(page, button(chat.thread.list, 'older'));
  assert.deepStrictEqual(take(chat), [historyOf(0, 3), historyOf(3, 6)]);
  chat.view.event(main);
  chat.view.event(thread);
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'message 2',
    'message 3',
    'message 8',
    'message 9',
  ]);
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 3',
    'message 4',
    'message 5',
    'message 6',
    'message 7',
  ]);
  assert.deepStrictEqual(take(chat), []);
}

function testEarlierPageKeepsThePlaceOfAListScrolledUp() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [5, 6, 7, 8, 9, 10].map(id => message(id)),
    more: true,
    read: {[ME]: 10},
  });
  take(chat);
  // Eight children (the top, the day, six messages), four on screen;
  // the user scrolls up to the top, which asks for the page before.
  layoutList(chat.main, 4 * ROW_PX);
  scrollTo(page, chat.main, 0);
  assert.deepStrictEqual(take(chat), [historyOf(0, 5)]);
  chat.view.event(
    history({
      before: 5,
      messages: [message(3), message(4)],
      more: true,
      read: {[ME]: 10},
    }),
  );
  // The two messages came in above: what was on screen still is.
  assert.strictEqual(chat.main.scroll.scrollTop, 2 * ROW_PX);
  assert.ok(button(chat.main.list, 'older'));

  // A list at its end stays at its end.
  scrollTo(page, chat.main, 6 * ROW_PX);
  press(page, button(chat.main.list, 'older'));
  assert.deepStrictEqual(take(chat), [historyOf(0, 3)]);
  chat.view.event(
    history({before: 3, messages: [message(2)], read: {[ME]: 10}}),
  );
  assert.strictEqual(chat.main.scroll.scrollTop, chat.main.scroll.scrollHeight);
}

// ---- Sending ---------------------------------------------------------------

function testSendIsShownAtOnceAndSettledOnce() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  type(page, chat.main.input, 'hello there');
  // Enter sends: it does not break the line as well.
  const enter = key(page, chat.main.input, 'Enter');
  assert.strictEqual(enter.defaultPrevented, true);
  const [typing, command] = take(chat);
  assert.deepStrictEqual(typing, TYPING);
  assert.match(command.clientId, /^m-[0-9a-f]{16}$/);
  assert.deepStrictEqual(command, {
    type: 'userChatSend',
    conversation: CONVERSATION,
    text: 'hello there',
    files: [],
    thread: 0,
    clientId: command.clientId,
  });
  // The message stands after the others, as one not sent yet.
  const row = unsentRow(chat, command);
  assert.deepStrictEqual(texts(chat), ['message 1', 'hello there']);
  assert.strictEqual(row.className, 'uc-row uc-own uc-unsent');
  assert.strictEqual(row.querySelector('.uc-sending').textContent, 'Sending…');
  assert.strictEqual(stateOf(row), 'Sending…');
  assert.strictEqual(row.querySelector('.uc-bar').children.length, 0);
  assert.strictEqual(chat.main.input.value, '');

  // The answer makes its row the row of the stored message.
  const m = stored(command, 2);
  chat.view.event(sentAnswer(command, m));
  assert.strictEqual(rowOf(chat, 2), row);
  assert.strictEqual(unsentRow(chat, command), null);
  assert.strictEqual(row.className, 'uc-row uc-own');
  assert.strictEqual(row.querySelector('.uc-sending'), null);
  assert.strictEqual(stateOf(row), '');
  assert.ok(button(row, 'edit'));
  assert.deepStrictEqual(take(chat), [readUpTo(2)]);

  // The event of the same message and the answer once more add
  // nothing.
  const shown = snapshot(chat);
  chat.view.event(chatEvent('message', m));
  chat.view.event(sentAnswer(command, m));
  assert.strictEqual(snapshot(chat), shown);
  assert.deepStrictEqual(take(chat), []);
}

function testEventOfASentMessageSettlesItBeforeItsAnswer() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  const command = send(chat, 'hello');
  const row = unsentRow(chat, command);
  const m = stored(command, 2);
  chat.view.event(chatEvent('message', m));
  assert.strictEqual(rowOf(chat, 2), row);
  assert.strictEqual(row.className, 'uc-row uc-own');
  assert.deepStrictEqual(texts(chat), ['message 1', 'hello']);

  // The peer reacts before the answer to the send is here.  The
  // answer was written first: it must not take the reaction away.
  const liked = Object.assign({}, m, {
    rev: 2,
    reactions: [{emoji: '🎉', users: [PEER]}],
  });
  chat.view.event(chatEvent('react', liked));
  chat.view.event(sentAnswer(command, m));
  assert.deepStrictEqual(reactionsOf(row), ['🎉 1']);
  assert.deepStrictEqual(texts(chat), ['message 1', 'hello']);
  assert.deepStrictEqual(take(chat), [readUpTo(2)]);

  // An answer that was read after a change no event has told of
  // yet (the user edited the message on a phone) is the newest copy.
  const edited = {text: 'hello, world', edited: T0, rev: 3};
  chat.view.event(sentAnswer(command, Object.assign({}, liked, edited)));
  assert.deepStrictEqual(reactionsOf(row), ['🎉 1']);
  assert.deepStrictEqual(texts(chat), ['message 1', 'hello, world (edited)']);
}

function testUnsentMessagesStandAfterTheOthersUntilTheyAreSettled() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  const first = send(chat, 'first');
  const second = send(chat, 'second');
  assert.notStrictEqual(first.clientId, second.clientId);
  // A message of the peer was written between the two.
  chat.view.event(chatEvent('message', message(3)));
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'message 3',
    'first',
    'second',
  ]);
  // The answer for the second comes first.  Its message names no
  // client id; the answer itself does.
  chat.view.event(sentAnswer(second, stored(second, 4, {client_id: ''})));
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'message 3',
    'second',
    'first',
  ]);
  chat.view.event(sentAnswer(first, stored(first, 2)));
  assert.deepStrictEqual(
    rows(chat).map(row => row.dataset.key),
    ['m1', 'm2', 'm3', 'm4'],
  );
  assert.deepStrictEqual(texts(chat), [
    'message 1',
    'first',
    'message 3',
    'second',
  ]);
  assert.strictEqual(chat.main.list.querySelector('.uc-unsent'), null);
  assert.deepStrictEqual(take(chat), [readUpTo(3), readUpTo(4)]);
}

function testSettledMessageStaysTheOneTabReaches() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  const command = send(chat, 'hello');
  const row = unsentRow(chat, command);
  row.focus();
  check(page);
  assert.deepStrictEqual(
    rows(chat).map(r => r.tabIndex),
    [-1, 0],
  );
  // A message of the peer comes in before the answer does and
  // stands below the settled message.
  chat.view.event(chatEvent('message', message(3)));
  chat.view.event(sentAnswer(command, stored(command, 2)));
  assert.strictEqual(rowOf(chat, 2), row);
  assert.deepStrictEqual(
    rows(chat).map(r => r.tabIndex),
    [-1, 0, -1],
  );
}

function testSendThatFailsIsTriedAgainOrDropped() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  const command = send(chat, 'hello');
  const row = unsentRow(chat, command);
  const refusal = failure('rate', 'Slow down a little.', {
    conversation: CONVERSATION,
    clientId: command.clientId,
  });
  chat.view.event(refusal);
  assert.strictEqual(row.className, 'uc-row uc-own uc-unsent uc-failed');
  const why = row.querySelector('.uc-send-error');
  assert.strictEqual(why.textContent, 'Not sent. Slow down a little.');
  assert.strictEqual(why.getAttribute('role'), 'alert');
  assert.deepStrictEqual(
    Array.from(row.querySelectorAll('.uc-state button')).map(
      b => b.textContent,
    ),
    ['Try again', 'Delete'],
  );
  // The failure is told at the message, not under the composer.
  assert.strictEqual(noticeOf(chat), '');

  // "Try again" sends the same command once more.
  press(page, button(row, 'resend'));
  assert.deepStrictEqual(take(chat), [command]);
  assert.strictEqual(unsentRow(chat, command), row);
  assert.strictEqual(row.className, 'uc-row uc-own uc-unsent');
  assert.strictEqual(stateOf(row), 'Sending…');

  // It fails again, and the daemon has no sentence for it.
  chat.view.event({
    type: 'userChatError',
    code: 'unavailable',
    conversation: CONVERSATION,
    clientId: command.clientId,
  });
  assert.strictEqual(
    row.querySelector('.uc-send-error').textContent,
    'Not sent. Something went wrong.',
  );
  // "Delete" drops the message.
  press(page, button(row, 'discard'));
  assert.deepStrictEqual(texts(chat), ['message 1']);
  assert.strictEqual(page.doc.activeElement, chat.main.input);
  assert.deepStrictEqual(take(chat), []);

  // A failure of a message the view does not hold changes nothing.
  const shown = snapshot(chat);
  chat.view.event(refusal);
  chat.view.event(
    failure('rate', 'Slow down.', {
      conversation: CONVERSATION,
      clientId: 'm-0011223344556677',
    }),
  );
  assert.strictEqual(snapshot(chat), shown);
  // The server stored the dropped message after all: it is shown.
  chat.view.event(sentAnswer(command, stored(command, 2)));
  assert.deepStrictEqual(texts(chat), ['message 1', 'hello']);
  assert.strictEqual(rowOf(chat, 2).className, 'uc-row uc-own');
}

function testFailedReplyWaitsInItsThread() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  openThread(chat, 1);
  chat.view.event(threadPage(1, [message(1)], 1));
  const command = send(chat, 'a reply', 'thread');
  assert.strictEqual(command.thread, 1);
  const full = failure('quota', 'Out of space.', {
    conversation: CONVERSATION,
    clientId: command.clientId,
  });
  // The thread is closed when the failure comes.
  press(page, button(chat.thread.el, 'threadClose'));
  chat.view.event(full);
  openThread(chat, 1);
  chat.view.event(threadPage(1, [message(1)], 1));
  const row = unsentRow(chat, command, 'thread');
  assert.strictEqual(
    row.querySelector('.uc-send-error').textContent,
    'Not sent. Out of space.',
  );
  press(page, button(row, 'resend'));
  assert.deepStrictEqual(take(chat), [command]);
  assert.strictEqual(stateOf(row), 'Sending…');

  chat.view.event(full);
  press(page, button(row, 'discard'));
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1']);
  assert.strictEqual(page.doc.activeElement, chat.thread.input);
  assert.deepStrictEqual(take(chat), []);
}

async function testMessageWithAFileNamesItByItsId() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  const picker = chat.main.el.querySelector('.uc-file-input');
  choose(page, picker, [fileOf(page, 'notes.txt', 'text/plain', 'hello')]);
  const [file] = await finishUploads(chat);
  take(chat);
  const command = send(chat, 'see the notes');
  assert.deepStrictEqual(command.files, [file.id]);
  const row = unsentRow(chat, command);
  assert.strictEqual(
    row.querySelector('.uc-file-name').textContent,
    'notes.txt',
  );
  // The connection is lost before the answer comes: the message is
  // sent again with the same file.
  chat.view.reconnect();
  chat.view.event(opened({messages: [message(1)], read: {[ME]: 1}}));
  assert.deepStrictEqual(take(chat), [OPEN, command]);
}

function testReconnectThatFailsSendsTheUnsentAfterTheRetry() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  const command = send(chat, 'hello');
  chat.view.reconnect();
  chat.view.event(failure('unavailable', 'Try later.', {peer: PEER}));
  assert.deepStrictEqual(take(chat), [OPEN]);
  press(page, button(chat.view.el, 'reopen'));
  chat.view.event(opened({messages: [message(1)], read: {[ME]: 1}}));
  assert.deepStrictEqual(take(chat), [OPEN, command]);
  assert.deepStrictEqual(texts(chat), ['message 1', 'hello']);
  assert.strictEqual(stateOf(unsentRow(chat, command)), 'Sending…');

  // The connection is lost again and the open fails again.  When
  // the connection is back the view asks by itself, in place of the
  // failure it showed.
  chat.view.reconnect();
  chat.view.event(failure('unavailable', 'Try later.', {peer: PEER}));
  assert.strictEqual(blankOf(chat).retry, true);
  chat.view.reconnect();
  assert.deepStrictEqual(blankOf(chat), LOADING);
  // This time the message had reached the server: it is not sent
  // once more.
  chat.view.event(
    opened({messages: [message(1), stored(command, 2)], read: {[ME]: 1}}),
  );
  assert.deepStrictEqual(take(chat), [OPEN, OPEN, readUpTo(2)]);
  assert.deepStrictEqual(texts(chat), ['message 1', 'hello']);
  assert.strictEqual(chat.main.list.querySelector('.uc-unsent'), null);
}

// ---- Changes shown at once and taken back ------------------------------------

function testChangeTheServerRefusesIsTakenBack() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [
      message(1, {reactions: [{emoji: '👍', users: [PEER]}]}),
      message(2, {sender: ME}),
      message(3, {sender: ME}),
    ],
    read: {[ME]: 3},
  });
  take(chat);

  react(chat, 1);
  assert.deepStrictEqual(take(chat), [
    {
      type: 'userChatReact',
      conversation: CONVERSATION,
      message: 1,
      emoji: '👍',
      on: true,
    },
  ]);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 2']);
  chat.view.event(refused(1));
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 1']);
  assert.strictEqual(noticeOf(chat), 'The server said no to 1.');

  edit(chat, 2, 'two, edited');
  assert.deepStrictEqual(take(chat), [
    {
      type: 'userChatEdit',
      conversation: CONVERSATION,
      message: 2,
      text: 'two, edited',
    },
  ]);
  assert.strictEqual(texts(chat)[1], 'two, edited (edited)');
  assert.strictEqual(noticeOf(chat), '');
  chat.view.event(refused(2));
  assert.strictEqual(texts(chat)[1], 'message 2');
  assert.strictEqual(noticeOf(chat), 'The server said no to 2.');

  remove(chat, 3);
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatDelete', conversation: CONVERSATION, message: 3},
  ]);
  assert.strictEqual(texts(chat)[2], 'This message was deleted.');
  chat.view.event(refused(3));
  assert.strictEqual(texts(chat)[2], 'message 3');
  assert.ok(!rowOf(chat, 3).classList.contains('uc-deleted'));
  assert.ok(button(rowOf(chat, 3), 'delete'));
  assert.strictEqual(noticeOf(chat), 'The server said no to 3.');

  // A refusal with nothing to take back only says so.
  chat.view.event(refused(1));
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2', 'message 3']);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 1']);
  assert.strictEqual(noticeOf(chat), 'The server said no to 1.');
}

function testRefusalGoesBackToWhatTheServerLastSaid() {
  const page = makePage();
  const liked = [{emoji: '👍', users: [PEER]}];
  const chat = openChat(page, {
    messages: [message(1, {sender: ME, reactions: liked})],
    read: {[ME]: 1},
  });
  take(chat);
  // An edit is confirmed by its event.  A reaction made after it is
  // refused: only the reaction goes.
  const edited = message(1, {
    sender: ME,
    text: 'one, edited',
    edited: T0,
    reactions: liked,
  });
  edit(chat, 1, 'one, edited');
  chat.view.event(chatEvent('edit', edited));
  react(chat, 1);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 2']);
  chat.view.event(refused(1));
  assert.deepStrictEqual(texts(chat), ['one, edited (edited)']);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 1']);

  // Two changes are under way when one of them is refused: the
  // message is as the server last said, and the event of the change
  // that was accepted brings that one back.
  react(chat, 1);
  edit(chat, 1, 'one, edited twice');
  assert.deepStrictEqual(texts(chat), ['one, edited twice (edited)']);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 2']);
  chat.view.event(refused(1));
  assert.deepStrictEqual(texts(chat), ['one, edited (edited)']);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 1']);
  const both = Object.assign({}, edited, {
    reactions: [{emoji: '👍', users: [PEER, ME]}],
  });
  chat.view.event(chatEvent('react', both));
  assert.deepStrictEqual(texts(chat), ['one, edited (edited)']);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 2']);
}

function testReloadForgetsWhatCouldBeTakenBack() {
  const page = makePage();
  const liked = [{emoji: '👍', users: [PEER]}];
  const chat = openChat(page, {
    messages: [message(1, {reactions: liked})],
    read: {[ME]: 1},
  });
  take(chat);
  react(chat, 1);
  // The list is loaded again: its page is what the server says now.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(
    opened({
      messages: [
        message(1, {text: 'one, edited', edited: T0, reactions: liked}),
      ],
      read: {[ME]: 1},
    }),
  );
  // The refusal of the reaction comes after the page: there is
  // nothing older to go back to.
  chat.view.event(refused(1));
  assert.deepStrictEqual(texts(chat), ['one, edited (edited)']);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 1)), ['👍 1']);
  assert.strictEqual(noticeOf(chat), 'The server said no to 1.');
}

// ---- Copies of a message, and what a thread counts ---------------------------

function testOlderCopyOfAMessageDoesNotTakeThePlaceOfANewerOne() {
  const page = makePage();
  const secret = message(1, {text: 'secret old text'});
  const once = message(2, {rev: 2, reactions: [{emoji: '👍', users: [PEER]}]});
  const both = [{emoji: '👍', users: [PEER, ME]}];
  const chat = openChat(page, {
    messages: [secret, message(2, {rev: 3, reactions: both})],
    read: {[ME]: 2},
  });
  take(chat);
  // Message 1 is deleted.  Its `message` event, read before that,
  // comes after the `delete`; so does an event of message 2 that was
  // read before the second reaction.
  chat.view.event(
    chatEvent('delete', message(1, {text: '', deleted: T0, rev: 2})),
  );
  chat.view.event(chatEvent('message', secret));
  chat.view.event(chatEvent('react', once));
  assert.deepStrictEqual(texts(chat), [
    'This message was deleted.',
    'message 2',
  ]);
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 2)), ['👍 2']);

  // An older copy says nothing about a change the user made since:
  // when the server refuses the change it is still taken back.
  react(chat, 2);
  chat.view.event(chatEvent('react', once));
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 2)), ['👍 1']);
  chat.view.event(refused(2));
  assert.deepStrictEqual(reactionsOf(rowOf(chat, 2)), ['👍 2']);
  take(chat);

  // An own message: the answer to its send, its edit, and only then
  // the event of the message as it was sent.
  const command = send(chat, 'first');
  const first = stored(command, 3);
  chat.view.event(sentAnswer(command, first));
  chat.view.event(
    chatEvent(
      'edit',
      stored(command, 3, {text: 'changed', edited: T0, rev: 2}),
    ),
  );
  chat.view.event(chatEvent('message', first));
  assert.strictEqual(texts(chat)[2], 'changed (edited)');
  assert.deepStrictEqual(take(chat), [readUpTo(3)]);
}

function testEventDoesNotUndoWhatANewerPageKnows() {
  const page = makePage();
  const last = id => message(id, {thread: 1}).ts;
  const chat = openChat(page, {
    messages: [rootOf(1, 3, 2, last(3)), message(5)],
    read: {[ME]: 5},
  });
  take(chat);
  // While a reload is on its way reply 2 is deleted and message 5
  // edited: the events, the root's among them, show as they come.
  chat.view.event({type: 'userChatResync'});
  chat.view.event(
    chatEvent('delete', message(2, {thread: 1, text: '', deleted: T0, rev: 2})),
  );
  chat.view.event(chatEvent('edit', rootOf(1, 4, 1, last(3))));
  chat.view.event(
    chatEvent('edit', message(5, {text: 'five, edited', edited: T0, rev: 2})),
  );
  // The page was read after all of that, and after what came next:
  // reply 4 and a second edit, whose events are still to come.
  const again = message(5, {text: 'edited twice', edited: T0, rev: 3});
  chat.view.event(
    opened({messages: [rootOf(1, 5, 2, last(4)), again], read: {[ME]: 5}}),
  );
  assert.strictEqual(repliesOf(chat, 1), '2 replies');
  assert.deepStrictEqual(texts(chat), ['message 1', 'edited twice (edited)']);
  chat.view.event(chatEvent('message', message(4, {thread: 1})));
  chat.view.event(chatEvent('edit', rootOf(1, 5, 2, last(4))));
  chat.view.event(chatEvent('edit', again));
  assert.strictEqual(repliesOf(chat, 1), '2 replies');
  assert.deepStrictEqual(texts(chat), ['message 1', 'edited twice (edited)']);
  assert.deepStrictEqual(take(chat), [OPEN]);
}

function testOlderPageDoesNotUndoANewerOne() {
  const page = makePage();
  const reply = id => message(id, {thread: 1});
  const older = rootOf(1, 2, 1, reply(2).ts);
  const newer = rootOf(1, 3, 2, reply(3).ts);
  const answer = messages => opened({messages, read: {[ME]: 4}});
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 4}});
  take(chat);
  // The first page of a thread is on its way when the daemon asks
  // for a reload, twice.  Of the two answers the one that was read
  // last comes first: its copies stay, and so does its message 4.
  openThread(chat, 1);
  chat.view.event({type: 'userChatResync'});
  chat.view.event({type: 'userChatResync'});
  chat.view.event(answer([newer, message(4)]));
  chat.view.event(answer([older]));
  assert.strictEqual(repliesOf(chat, 1), '2 replies');
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 4']);
  assert.deepStrictEqual(take(chat), [OPEN, OPEN, historyOf(1), historyOf(1)]);

  // The thread's page was asked for three times.  The first answer
  // was read before the second reply was written, the next one after
  // it: the thread shows both replies, under the root the main list
  // shows, whatever comes after that.
  const thread = [
    '[Today]',
    'message 1',
    '[2 replies]',
    'message 2',
    'message 3',
  ];
  chat.view.event(threadPage(1, [older, reply(2)], 4));
  chat.view.event(threadPage(1, [newer, reply(2), reply(3)], 4));
  assert.deepStrictEqual(lines(chat, 'thread'), thread);
  chat.view.event(threadPage(1, [older, reply(2)], 4));
  assert.deepStrictEqual(lines(chat, 'thread'), thread);
  assert.strictEqual(repliesOf(chat, 1), '2 replies');
  assert.deepStrictEqual(take(chat), []);
}

/** Every order of the items of a list. */
function orders(list) {
  if (list.length < 2) return [list];
  return list.flatMap((item, at) =>
    orders(list.filter((_item, n) => n !== at)).map(rest =>
      [item].concat(rest),
    ),
  );
}

function testEveryOrderOfDeliveryEndsInTheNewestCopies() {
  const page = makePage();
  const time = page.win.UserChatFormat.time;
  const peers = message(4, {thread: 1});
  const read = {[ME]: 9};
  const ends = new Set();
  for (const order of orders([0, 1, 2, 3, 4])) {
    const chat = openChat(page, {messages: [message(1), message(2)], read});
    take(chat);
    openThread(chat, 1);
    const command = send(chat, 'a reply', 'thread');
    // What the server said, oldest first.  The user replied to
    // message 1 (which counts its changes: 2), then the peer did (3),
    // then the user deleted the own reply on a phone (4), and
    // message 2 was edited.
    const own = stored(command, 3);
    const gone = stored(command, 3, {text: '', deleted: T0, rev: 2});
    const last = rootOf(1, 4, 1, peers.ts);
    const edited = message(2, {text: 'two, edited', edited: T0, rev: 2});
    const copies = [
      opened({messages: [rootOf(1, 2, 1, own.ts), message(2)], read}),
      sentAnswer(command, own),
      chatEvent('edit', rootOf(1, 3, 2, peers.ts)),
      threadPage(1, [last, gone, peers], 9),
      opened({messages: [last, edited], read}),
    ];
    // Two answers to an open and the thread's page are on their way.
    chat.view.event({type: 'userChatResync'});
    chat.view.event({type: 'userChatResync'});
    for (const at of order) chat.view.event(copies[at]);
    const summary = rowOf(chat, 1).querySelector('.uc-summary');
    ends.add(
      JSON.stringify([
        lines(chat),
        summary.textContent,
        lines(chat, 'thread'),
      ]),
    );
    chat.view.dispose();
    chat.view.el.remove();
  }
  // All 120 orders end in the one state the newest copies make.
  assert.deepStrictEqual(Array.from(ends, JSON.parse), [
    [
      ['[Today]', 'message 1', 'two, edited (edited)'],
      '1 replyLast reply ' + time(peers.ts),
      [
        '[Today]',
        'message 1',
        '[1 reply]',
        'This message was deleted.',
        'message 4',
      ],
    ],
  ]);
}

function testReplyIsCountedByTheEventOfItsRoot() {
  const page = makePage();
  const time = page.win.UserChatFormat.time;
  const known = message(2, {thread: 1});
  const chat = openChat(page, {
    messages: [rootOf(1, 2, 1, known.ts), message(3)],
    read: {[ME]: 3},
  });
  take(chat);
  assert.strictEqual(repliesOf(chat, 1), '1 reply');
  assert.strictEqual(repliesOf(chat, 3), '');
  // The events of the reply the page knew of come late: the reply's
  // own, then its root's, as after every reply.
  twice(chat, chatEvent('message', known));
  twice(chat, chatEvent('edit', rootOf(1, 2, 1, known.ts)));
  assert.strictEqual(repliesOf(chat, 1), '1 reply');

  // A reply written in the same millisecond as the one before it.
  // The view does not count: its root says how many there are.
  const next = message(4, {thread: 1, ts: known.ts});
  assert.deepStrictEqual(twice(chat, chatEvent('message', next)), [
    readUpTo(4),
  ]);
  assert.strictEqual(repliesOf(chat, 1), '1 reply');
  twice(chat, chatEvent('edit', rootOf(1, 3, 2, next.ts)));
  assert.strictEqual(repliesOf(chat, 1), '2 replies');
  assert.strictEqual(
    rowOf(chat, 1).querySelector('.uc-thread-last').textContent,
    'Last reply ' + time(next.ts),
  );
  // The first reply to a message that had none, sent from another
  // device of this user.
  const phone = {thread: 3, sender: ME, client_id: 'm-from-a-phone'};
  twice(chat, chatEvent('message', message(5, phone)));
  assert.strictEqual(repliesOf(chat, 3), '');
  twice(chat, chatEvent('edit', rootOf(3, 2, 1, message(5).ts)));
  assert.strictEqual(repliesOf(chat, 3), '1 reply');
  // A reply is no row of the main list.
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 3']);
}

function testOwnReplyIsCountedByTheEventOfItsRootToo() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  openThread(chat, 1);
  chat.view.event(threadPage(1, [message(1)], 1));
  const command = send(chat, 'a reply', 'thread');
  const reply = stored(command, 2);
  // Neither the answer to the send nor the reply's own event counts
  // it; the event of its root does.
  chat.view.event(sentAnswer(command, reply));
  chat.view.event(chatEvent('message', reply));
  assert.strictEqual(repliesOf(chat, 1), '');
  chat.view.event(chatEvent('edit', rootOf(1, 2, 1, reply.ts)));
  assert.strictEqual(repliesOf(chat, 1), '1 reply');
  assert.deepStrictEqual(lines(chat, 'thread'), [
    '[Today]',
    'message 1',
    '[1 reply]',
    'a reply',
  ]);
  assert.deepStrictEqual(take(chat), [readUpTo(2)]);

  // The same for a reply whose thread was closed before the server
  // had it, when its events come before the answer.
  const later = send(chat, 'another reply', 'thread');
  press(page, button(chat.thread.el, 'threadClose'));
  const other = stored(later, 3);
  const root = rootOf(1, 3, 2, other.ts);
  chat.view.event(chatEvent('message', other));
  chat.view.event(chatEvent('edit', root));
  chat.view.event(sentAnswer(later, other));
  assert.strictEqual(repliesOf(chat, 1), '2 replies');
  assert.deepStrictEqual(take(chat), [readUpTo(3)]);
  // Opened again, the thread does not show it as unsent.
  openThread(chat, 1);
  assert.deepStrictEqual(texts(chat, 'thread'), ['message 1']);
  chat.view.event(threadPage(1, [root, reply, other], 3));
  assert.deepStrictEqual(texts(chat, 'thread'), [
    'message 1',
    'a reply',
    'another reply',
  ]);
  assert.strictEqual(chat.thread.list.querySelector('.uc-unsent'), null);
  assert.strictEqual(repliesOf(chat, 1), '2 replies');
}

function testDeletedReplyIsUncountedByTheEventOfItsRoot() {
  const page = makePage();
  const fields = id => ({thread: 1, sender: id === 4 ? ME : PEER});
  const reply = id => message(id, fields(id));
  const gone = id =>
    message(id, Object.assign({text: '', deleted: T0, rev: 2}, fields(id)));
  const root = (rev, replies) =>
    rootOf(1, rev, replies, replies ? reply(5).ts : 0);
  const chat = openChat(page, {
    messages: [root(5, 4), message(6)],
    read: {[ME]: 6},
  });
  take(chat);
  // The thread is not open.  A reply is deleted: the view does not
  // count, the event of the root that follows says how many are left.
  twice(chat, chatEvent('delete', gone(2)));
  assert.strictEqual(repliesOf(chat, 1), '4 replies');
  twice(chat, chatEvent('edit', root(6, 3)));
  assert.strictEqual(repliesOf(chat, 1), '3 replies');

  // The thread's page was read after reply 3 was deleted too.  The
  // events of that deletion come after it.
  openThread(chat, 1);
  chat.view.event(
    threadPage(1, [root(7, 2), gone(2), gone(3), reply(4), reply(5)], 5),
  );
  twice(chat, chatEvent('delete', gone(3)));
  twice(chat, chatEvent('edit', root(7, 2)));
  assert.strictEqual(repliesOf(chat, 1), '2 replies');

  // The user deletes the own reply: it is gone at once and counts
  // one less when the event of its root says so.
  remove(chat, 4, 'thread');
  assert.deepStrictEqual(take(chat), [
    {type: 'userChatDelete', conversation: CONVERSATION, message: 4},
  ]);
  twice(chat, chatEvent('delete', gone(4)));
  assert.strictEqual(repliesOf(chat, 1), '2 replies');
  twice(chat, chatEvent('edit', root(8, 1)));
  assert.strictEqual(repliesOf(chat, 1), '1 reply');
  assert.deepStrictEqual(lines(chat, 'thread'), [
    '[Today]',
    'message 1',
    '[1 reply]',
    'This message was deleted.',
    'This message was deleted.',
    'This message was deleted.',
    'message 5',
  ]);

  // The peer deletes the last one while the thread is open.
  twice(chat, chatEvent('delete', gone(5)));
  twice(chat, chatEvent('edit', root(9, 0)));
  const deleted = [
    '[Today]',
    'message 1',
    'This message was deleted.',
    'This message was deleted.',
    'This message was deleted.',
    'This message was deleted.',
  ];
  assert.strictEqual(repliesOf(chat, 1), '');
  assert.deepStrictEqual(lines(chat, 'thread'), deleted);

  // What the daemon had sent long ago is delivered once more: the
  // reply as it was written, its root with four replies.  Neither
  // comes back.
  chat.view.event(chatEvent('message', reply(5)));
  chat.view.event(chatEvent('edit', root(5, 4)));
  assert.strictEqual(repliesOf(chat, 1), '');
  assert.deepStrictEqual(lines(chat, 'thread'), deleted);
  // A reply whose `message` event is read after its deletion comes
  // as a deleted one: it is shown so and is no reply to count.
  chat.view.event(chatEvent('message', gone(7)));
  assert.strictEqual(repliesOf(chat, 1), '');
  assert.deepStrictEqual(lines(chat, 'thread'), deleted.concat(deleted[2]));
}

// ---- The header ------------------------------------------------------------

function testHeaderSaysWhetherThePeerIsOnline() {
  const page = makePage();
  const online = {online: true, dot: 'Online', status: 'Online', typing: false};
  const offline = {
    online: false,
    dot: 'Offline',
    status: 'Offline',
    typing: false,
  };
  const chat = openChat(page, {online: true});
  assert.strictEqual(
    chat.view.el.querySelector('.uc-header .uc-peer').textContent,
    PEER,
  );
  assert.deepStrictEqual(presenceOf(chat), online);
  chat.view.users(usersEvent(false));
  assert.deepStrictEqual(presenceOf(chat), offline);
  chat.view.users(usersEvent(true));
  assert.deepStrictEqual(presenceOf(chat), online);
  // A user the event does not list is offline.
  chat.view.users(usersEvent());
  assert.deepStrictEqual(presenceOf(chat), offline);
  chat.view.users(usersEvent(true));
  chat.view.users({type: 'users', me: '', isOwner: false, chat: false});
  assert.deepStrictEqual(presenceOf(chat), offline);
  // A view made for a user who is offline says so from the start.
  const other = openChat(makePage(), {online: false, opened: false});
  assert.deepStrictEqual(presenceOf(other), offline);
  // None of it asks anything of the daemon.
  assert.deepStrictEqual(take(chat), [OPEN]);
}

function testHeaderSaysThatThePeerIsTyping() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  const online = {online: true, dot: 'Online', status: 'Online', typing: false};
  const typing = {
    online: true,
    dot: 'Online',
    status: 'kim is typing…',
    typing: true,
  };
  take(chat);
  // Not for the user's own typing elsewhere, nor for another
  // conversation.
  chat.view.event(typingOf(ME));
  chat.view.event(typingOf(PEER, 8));
  assert.deepStrictEqual(presenceOf(chat), online);

  // For five seconds after the peer's notice.
  chat.view.event(typingOf(PEER));
  assert.deepStrictEqual(presenceOf(chat), typing);
  advance(page, 4999);
  assert.deepStrictEqual(presenceOf(chat), typing);
  advance(page, 1);
  assert.deepStrictEqual(presenceOf(chat), online);

  // Another notice keeps the line alive.
  chat.view.event(typingOf(PEER));
  advance(page, 3000);
  chat.view.event(typingOf(PEER));
  advance(page, 4999);
  assert.deepStrictEqual(presenceOf(chat), typing);
  advance(page, 1);
  assert.deepStrictEqual(presenceOf(chat), online);

  // The message that was typed ends it at once; a message of the
  // user's own does not.
  chat.view.event(typingOf(PEER));
  chat.view.event(
    chatEvent('message', message(2, {sender: ME, client_id: 'm-phone'})),
  );
  assert.deepStrictEqual(presenceOf(chat), typing);
  chat.view.event(chatEvent('message', message(3)));
  assert.deepStrictEqual(presenceOf(chat), online);
  advance(page, 5000);
  assert.deepStrictEqual(presenceOf(chat), online);

  // The words are about the typing even when the dot is grey.
  chat.view.users(usersEvent(false));
  chat.view.event(typingOf(PEER));
  assert.deepStrictEqual(presenceOf(chat), {
    online: false,
    dot: 'Offline',
    status: 'kim is typing…',
    typing: true,
  });
  advance(page, 5000);
  assert.strictEqual(presenceOf(chat).status, 'Offline');
  assert.deepStrictEqual(take(chat), [readUpTo(2), readUpTo(3)]);
}

function testReplyInAThreadEndsTheTypingLine() {
  const page = makePage();
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  take(chat);
  // In a thread the view has not open no pane takes the reply: what
  // the peer typed is sent all the same.
  chat.view.event(typingOf(PEER));
  assert.strictEqual(presenceOf(chat).typing, true);
  chat.view.event(chatEvent('message', message(2, {thread: 1})));
  assert.strictEqual(presenceOf(chat).status, 'Online');
  assert.deepStrictEqual(take(chat), [readUpTo(2)]);
  // In the thread that is open.
  openThread(chat, 1);
  chat.view.event(threadPage(1, [message(1), message(2, {thread: 1})], 1));
  chat.view.event(typingOf(PEER));
  assert.strictEqual(presenceOf(chat).typing, true);
  chat.view.event(chatEvent('message', message(3, {thread: 1})));
  assert.strictEqual(presenceOf(chat).status, 'Online');
}

// ---- Read state ------------------------------------------------------------

function testReadIsToldOnceForTheNewestMessage() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [message(1), message(2)],
    read: {[ME]: 1},
  });
  assert.deepStrictEqual(take(chat), [OPEN, readUpTo(2)]);
  // Not again for the same message, whatever happens.
  chat.view.shown();
  setDocumentHidden(page, true);
  setDocumentHidden(page, false);
  scrollTo(page, chat.main, 0);
  chat.view.event(
    chatEvent('react', message(2, {reactions: [{emoji: '👍', users: [PEER]}]})),
  );
  assert.deepStrictEqual(take(chat), []);
  // For the next message, when it comes.
  chat.view.event(chatEvent('message', message(3)));
  assert.deepStrictEqual(take(chat), [readUpTo(3)]);

  // How far the peer has read is shown nowhere.
  const shown = snapshot(chat);
  chat.view.event(readEvent(PEER, 3));
  assert.strictEqual(snapshot(chat), shown);
  assert.deepStrictEqual(take(chat), []);
}

function testNewLineStaysWhereTheUnreadBegin() {
  const page = makePage();
  // The user has never read this conversation, and its tab is in
  // the background.
  const chat = openChat(page, {
    shown: false,
    messages: [message(1), message(2)],
    read: {},
  });
  chat.view.event(chatEvent('message', message(3)));
  assert.deepStrictEqual(lines(chat), [
    '[Today]',
    '[New]',
    'message 1',
    'message 2',
    'message 3',
  ]);
  assert.deepStrictEqual(take(chat), [OPEN]);
}

function testReadEventMovesTheReadMark() {
  const page = makePage();
  // The tab is in the background: nothing is read here.
  const chat = openChat(page, {
    shown: false,
    messages: [message(1), message(2)],
    read: {[ME]: 0},
  });
  // The user reads the conversation on a phone.
  chat.view.event(readEvent(ME, 2));
  chat.view.shown();
  assert.deepStrictEqual(take(chat), [OPEN]);
  chat.view.event(chatEvent('message', message(3)));
  assert.deepStrictEqual(take(chat), [readUpTo(3)]);

  // The same while the list is loaded again: the mark of the event
  // is newer than the one of the page that comes after it.
  chat.view.hidden();
  chat.view.event(chatEvent('message', message(4)));
  chat.view.event({type: 'userChatResync'});
  chat.view.event(readEvent(ME, 4));
  chat.view.event(
    opened({
      messages: [1, 2, 3, 4].map(id => message(id)),
      read: {[ME]: 3},
    }),
  );
  chat.view.shown();
  assert.deepStrictEqual(take(chat), [OPEN]);
}

// ---- The view --------------------------------------------------------------

function testViewIsBuiltForItsPeer() {
  const page = makePage();
  const chat = openChat(page);
  const root = chat.view.el;
  const initial = page.win.UserChatFormat.initial(PEER);
  assert.strictEqual(root.className, 'uc-view');
  assert.strictEqual(root.parentNode, page.doc.body);

  // The conversation: who it is with, its messages, its text box.
  assert.strictEqual(
    chat.main.el.getAttribute('aria-label'),
    'Conversation with ' + PEER,
  );
  assert.strictEqual(
    root.querySelector('.uc-face .uc-avatar').textContent,
    initial,
  );
  assert.strictEqual(
    root.querySelector('.uc-status').getAttribute('aria-live'),
    'polite',
  );
  assert.strictEqual(
    root.querySelector('.uc-blank').getAttribute('role'),
    'status',
  );
  assert.strictEqual(chat.main.list.getAttribute('role'), 'log');
  assert.strictEqual(chat.main.list.getAttribute('aria-live'), 'polite');
  assert.strictEqual(
    chat.main.list.getAttribute('aria-label'),
    'Messages with ' + PEER,
  );
  assert.strictEqual(chat.main.input.placeholder, 'Message kim');
  assert.strictEqual(chat.main.jump.hidden, true);
  assert.strictEqual(
    chat.main.list.firstChild.textContent,
    'This is the start of your conversation with ' + PEER + '.',
  );

  // The thread pane waits beside it.
  assert.strictEqual(chat.thread.el.hidden, true);
  assert.strictEqual(chat.thread.el.getAttribute('aria-label'), 'Thread');
  assert.strictEqual(
    chat.thread.el.querySelector('.uc-peer').textContent,
    'Thread',
  );
  assert.strictEqual(
    button(chat.thread.el, 'threadClose').getAttribute('aria-label'),
    'Close the thread',
  );
  assert.strictEqual(chat.thread.list.getAttribute('role'), 'log');
  assert.strictEqual(chat.thread.list.getAttribute('aria-label'), 'Replies');
  assert.strictEqual(chat.thread.input.placeholder, 'Reply in the thread');
  assert.strictEqual(chat.thread.jump.hidden, true);

  // What is said in passing, and where files can be dropped.
  assert.strictEqual(
    root.querySelector('.uc-say').getAttribute('role'),
    'status',
  );
  const drop = root.querySelector('.uc-drop');
  assert.strictEqual(drop.getAttribute('aria-hidden'), 'true');
  assert.strictEqual(drop.textContent, 'Drop the files here to attach them');
}

function testPeersAddressIsShownAsText() {
  const page = makePage();
  const peer = '<img src=x onerror="window.hacked=1"><b>kim</b>@y.org';
  const name = page.win.UserChatFormat.name(peer);
  const view = page.win.UserChatView.create({
    me: ME,
    peer,
    send: () => {},
    online: true,
  });
  const root = view.el;
  page.doc.body.appendChild(root);
  view.shown();
  view.event(opened({peer, members: [ME, peer]}));
  view.event(typingOf(peer));
  // Wherever the view names the peer, the address is text.
  assert.strictEqual(root.querySelector('.uc-main .uc-peer').textContent, peer);
  assert.strictEqual(
    root.querySelector('.uc-status').textContent,
    name + ' is typing…',
  );
  assert.strictEqual(
    root.querySelector('.uc-main').getAttribute('aria-label'),
    'Conversation with ' + peer,
  );
  assert.strictEqual(
    root.querySelector('.uc-main .uc-list').firstChild.textContent,
    'This is the start of your conversation with ' + peer + '.',
  );
  assert.strictEqual(
    root.querySelector('.uc-main .uc-input').placeholder,
    'Message ' + name,
  );
  assert.strictEqual(root.querySelector('img, b'), null);
  assert.strictEqual(page.win.hacked, undefined);
}

function testNotepadIsTheUsersChatWithThemself() {
  const page = makePage();
  const chat = openChat(page, {
    peer: ME,
    members: [ME],
    messages: [message(1, {sender: ME, text: 'buy milk'})],
    read: {[ME]: 1},
  });
  const root = chat.view.el;
  const header = () => {
    const status = root.querySelector('.uc-status');
    return {
      title: root.querySelector('.uc-main .uc-peer').textContent,
      dot: !root.querySelector('.uc-dot').hidden,
      status: status.textContent,
      typing: status.classList.contains('uc-typing'),
    };
  };
  const notes = {
    title: 'Notes',
    dot: false,
    status: 'Only you can read them',
    typing: false,
  };
  assert.deepStrictEqual(take(chat), [{type: 'userChatOpen', peer: ME}]);
  assert.deepStrictEqual(texts(chat), ['buy milk']);
  // Nobody else is in it: the header shows no presence, and neither a
  // `users` event nor a typing notice changes what it says.
  assert.deepStrictEqual(header(), notes);
  chat.view.users(usersEvent(true));
  chat.view.event(typingOf(ME));
  assert.deepStrictEqual(header(), notes);
  // The words are a notepad's.
  assert.strictEqual(chat.main.el.getAttribute('aria-label'), 'Notepad');
  assert.strictEqual(chat.main.list.getAttribute('aria-label'), 'Your notes');
  assert.strictEqual(chat.main.input.placeholder, 'Write a note');
  assert.strictEqual(
    chat.main.list.firstChild.textContent,
    'This is the start of your notes.',
  );
  // Typing tells nobody; Enter stores the note as it sends a message.
  type(page, chat.main.input, 'call Kim');
  assert.deepStrictEqual(take(chat), []);
  key(page, chat.main.input, 'Enter');
  const [command] = take(chat);
  assert.deepStrictEqual(command, {
    type: 'userChatSend',
    conversation: CONVERSATION,
    text: 'call Kim',
    files: [],
    thread: 0,
    clientId: command.clientId,
  });
  assert.deepStrictEqual(texts(chat), ['buy milk', 'call Kim']);
  // A note is deleted for nobody else.
  press(page, button(rowOf(chat, 1), 'delete'));
  assert.strictEqual(
    root.querySelector('.uc-dialog-text').textContent,
    'It cannot be brought back.',
  );
}

function testTwoViewsOnOnePageKeepToTheirOwn() {
  const page = makePage();
  const lee = 'lee@z.org';
  const chat = openChat(page, {messages: [message(1)], read: {[ME]: 1}});
  const sent = [];
  const view = page.win.UserChatView.create({
    me: ME,
    peer: lee,
    send: msg => sent.push(msg),
    online: false,
  });
  const views = [chat.view, view];
  const there = {conversation: 8, sender: lee};
  page.doc.body.appendChild(view.el);
  // No two elements of the page have the same id.
  const ids = Array.from(page.doc.querySelectorAll('[id]')).map(el => el.id);
  assert.ok(ids.length > 0);
  assert.strictEqual(new Set(ids).size, ids.length);

  // main.js passes every event to every view.
  feed(
    views,
    opened({
      peer: lee,
      conversation: 8,
      members: [ME, lee],
      messages: [message(1, Object.assign({text: 'from lee'}, there))],
      read: {[ME]: 1},
    }),
  );
  feed(views, chatEvent('message', message(2)));
  feed(views, chatEvent('message', message(2, there)));
  feed(views, typingOf(lee, 8));
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2']);
  assert.deepStrictEqual(bodiesOf(view), ['from lee', 'message 2']);
  assert.strictEqual(presenceOf(chat).status, 'Online');
  assert.strictEqual(
    view.el.querySelector('.uc-status').textContent,
    'lee is typing…',
  );
  // Only the tab on screen reads.
  assert.deepStrictEqual(take(chat), [OPEN, readUpTo(2)]);
  assert.deepStrictEqual(plain(sent.splice(0)), [
    {type: 'userChatOpen', peer: lee},
  ]);

  // The page comes back from the background: the view of the tab on
  // screen reads what came meanwhile, the other one when its tab is
  // shown.
  setDocumentHidden(page, true);
  feed(views, chatEvent('message', message(3)));
  feed(views, chatEvent('message', message(3, there)));
  setDocumentHidden(page, false);
  assert.deepStrictEqual(take(chat), [readUpTo(3)]);
  assert.deepStrictEqual(sent, []);
  chat.view.hidden();
  view.shown();
  assert.deepStrictEqual(plain(sent.splice(0)), [
    {type: 'userChatRead', conversation: 8, message: 3},
  ]);

  // One tab is closed: the other view goes on.
  chat.view.dispose();
  setDocumentHidden(page, true);
  feed(views, chatEvent('message', message(4)));
  feed(views, chatEvent('message', message(4, there)));
  setDocumentHidden(page, false);
  assert.deepStrictEqual(texts(chat), ['message 1', 'message 2', 'message 3']);
  assert.deepStrictEqual(bodiesOf(view).slice(-1), ['message 4']);
  assert.deepStrictEqual(take(chat), []);
  assert.deepStrictEqual(plain(sent), [
    {type: 'userChatRead', conversation: 8, message: 4},
  ]);
}

// ---- dispose ---------------------------------------------------------------

function testDisposeEndsTheWaitForAnAnswer() {
  const page = makePage();
  const chat = openChat(page, {opened: false});
  take(chat);
  chat.view.dispose();
  advance(page, 20000);
  assert.deepStrictEqual(blankOf(chat), LOADING);
  // The answer comes after all: it is not taken.
  chat.view.event(opened({messages: [message(1)]}));
  assert.deepStrictEqual(blankOf(chat), LOADING);
  assert.deepStrictEqual(texts(chat), []);
  assert.deepStrictEqual(take(chat), []);
}

function testDisposedViewDoesNothing() {
  const page = makePage();
  const chat = openChat(page, {
    messages: [
      message(1, {reactions: [{emoji: '👍', users: [PEER]}]}),
      message(2, {sender: ME}),
    ],
    read: {[ME]: 2},
  });
  // A draft, a message not read yet (the page is in the background),
  // the peer typing, a dialog open and a reload on its way.
  type(page, chat.main.input, 'a draft');
  setDocumentHidden(page, true);
  chat.view.event(chatEvent('message', message(3)));
  chat.view.event(typingOf(PEER));
  press(page, button(rowOf(chat, 2), 'delete'));
  assert.ok(chat.view.el.querySelector('.uc-dialog'));
  chat.view.event({type: 'userChatResync'});
  take(chat);

  chat.view.dispose();
  // What was open over the view is closed.
  assert.strictEqual(chat.view.el.querySelector('.uc-dialog'), null);
  const shown = snapshot(chat);

  // The clock: neither the typing line nor the reload is waited for.
  advance(page, 5000);
  assert.strictEqual(presenceOf(chat).status, 'kim is typing…');
  advance(page, 15000);
  assert.strictEqual(blankOf(chat), null);
  // The daemon.
  chat.view.event(opened({messages: [message(9)]}));
  chat.view.event(chatEvent('message', message(4)));
  chat.view.event({type: 'userChatResync'});
  chat.view.event(typingOf(PEER));
  chat.view.users(usersEvent(false));
  // The page.
  setDocumentHidden(page, false);
  chat.view.shown();
  chat.view.hidden();
  chat.view.reconnect();
  // The user, while the tab's element is still in the page.
  press(page, button(chat.main.el, 'send'));
  const enter = key(page, chat.main.input, 'Enter');
  assert.strictEqual(enter.defaultPrevented, false);
  react(chat, 1);
  press(page, button(rowOf(chat, 1), 'thread'));
  type(page, chat.main.input, 'more of the draft');
  // Closing it twice.
  chat.view.dispose();

  assert.strictEqual(snapshot(chat), shown);
  advance(page, 60000);
  assert.strictEqual(snapshot(chat), shown);
  assert.deepStrictEqual(take(chat), []);
}

(async () => {
  testCreateAsksForTheConversation();
  testAnswerOfAnotherChatIsIgnored();
  testFieldsTheDaemonLeavesOutOfTheAnswer();
  testAnswerWithoutReadMarksLeavesEverythingUnread();
  testFieldsTheDaemonLeavesOutOfAMessage();
  testOpenThatFailsSaysWhy();
  testOpenFailureWithoutATextAndOfAnotherChat();
  testWhatTheDaemonSaysIsShownAsText();
  testOpenThatIsNeverAnsweredTimesOut();
  testAnswerThatComesAfterTheTimeOutIsTaken();
  testFailedOpenDropsTheEventsKeptForIt();
  testResyncReloadsAndKeepsTheDraft();
  testReloadThatIsNeverAnsweredTimesOut();
  testAnswerThatNamesAnotherConversationStartsOver();
  testReconnectSendsTheUnsentAgain();
  testReconnectAsksForTheOpenThreadAndSendsItsUnsentAgain();
  testReconnectLetsTheNextKeyAnnounceTyping();
  testReconnectForgetsTheOpenThatWasOnItsWay();
  testReloadKeepsThePlaceOfAListScrolledUp();
  testFirstOpenGoesToTheNewLine();
  testFirstOpenWithTheNewLineNearTheEndReadsEverything();
  testMessagesAreShownInTheOrderTheyWereWrittenIn();
  testWhatIsNotTheViewsOwnIsIgnored();
  testEventsBeforeTheFirstAnswerShowAfterIt();
  testWhatComesWhileAPageIsOnItsWayShowsAtOnceAndStays();
  testEventKeptBeforeAReloadDoesNotUndoItsPage();
  testSecondOfTwoOpensThatIsNeverAnsweredTimesOut();
  testEventsAboutOlderMessagesShowWithTheirPage();
  testEventsAboutOlderRepliesShowWithTheirPage();
  testEarlierPageOfAThreadDoesNotUndoItsRoot();
  testFailedHistoryRequestSaysSoAndCanBeAskedAgain();
  testOnlyTheFailureOfAHistoryRequestEndsIt();
  testAnswerForAThreadThatIsNotOpenAnyMoreIsIgnored();
  testPageOfAThreadBringsItsRootUpToDate();
  testReloadEndsTheWaitForAnEarlierPage();
  testEarlierPageKeepsThePlaceOfAListScrolledUp();
  testSendIsShownAtOnceAndSettledOnce();
  testEventOfASentMessageSettlesItBeforeItsAnswer();
  testUnsentMessagesStandAfterTheOthersUntilTheyAreSettled();
  testSettledMessageStaysTheOneTabReaches();
  testSendThatFailsIsTriedAgainOrDropped();
  testFailedReplyWaitsInItsThread();
  await testMessageWithAFileNamesItByItsId();
  testReconnectThatFailsSendsTheUnsentAfterTheRetry();
  testChangeTheServerRefusesIsTakenBack();
  testRefusalGoesBackToWhatTheServerLastSaid();
  testReloadForgetsWhatCouldBeTakenBack();
  testOlderCopyOfAMessageDoesNotTakeThePlaceOfANewerOne();
  testEventDoesNotUndoWhatANewerPageKnows();
  testOlderPageDoesNotUndoANewerOne();
  testEveryOrderOfDeliveryEndsInTheNewestCopies();
  testReplyIsCountedByTheEventOfItsRoot();
  testOwnReplyIsCountedByTheEventOfItsRootToo();
  testDeletedReplyIsUncountedByTheEventOfItsRoot();
  testHeaderSaysWhetherThePeerIsOnline();
  testHeaderSaysThatThePeerIsTyping();
  testReplyInAThreadEndsTheTypingLine();
  testReadIsToldOnceForTheNewestMessage();
  testNewLineStaysWhereTheUnreadBegin();
  testReadEventMovesTheReadMark();
  testViewIsBuiltForItsPeer();
  testPeersAddressIsShownAsText();
  testNotepadIsTheUsersChatWithThemself();
  testTwoViewsOnOnePageKeepToTheirOwn();
  testDisposeEndsTheWaitForAnAnswer();
  testDisposedViewDoesNothing();
  console.log('userChatView.test.js passed');
})().catch(err => {
  console.error(err);
  process.exit(1);
});
