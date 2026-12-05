// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The user chat: a direct-message conversation between this page's
// user and another user of the machine, shown in an editor tab.  The
// messages live on the tunnel server; the daemon relays them
// (kiss/server, the `userChat*` commands and events).  The text of a
// message is laid out by userChatFormat.js, the emoji come from
// userChatEmoji.js and the look is userChat.css.  When the peer is
// the page's own user the conversation is that user's notepad: nobody
// else is in it, so the view says nothing of presence or typing and
// sends no typing notice; messages, files, edits, deletions and
// reactions work as in any conversation.
//
//   const view = UserChatView.create({
//     me: 'a@x.org',               // this page's user
//     peer: 'b@y.org',             // the other member (`me`: the notepad)
//     send: msg => api.send(msg),  // sends one command to the daemon
//     online: true,                // whether the peer is online now
//   });
//   view.el           the root element, for the tab to hold
//   view.event(ev)    every daemon event whose type starts with
//                     `userChat`; what is not this view's is ignored
//   view.users(ev)    every `users` event (the peer's presence)
//   view.shown()      the tab became the visible one
//   view.hidden()     it stopped being the visible one
//   view.reconnect()  the websocket is back: open again and reload
//   view.dispose()    the tab was closed
//
// How the view keeps its messages:
//
// - Every message that comes in is copied (`normal`): a list the
//   server left out reads as empty.  A message is never changed in
//   place, so a row is laid out again exactly when its message is
//   another object than the one it shows, or when it names a day
//   ("Last reply Yesterday") and a new day began.
// - The view has one store of messages (`known`), by id.  The server
//   numbers the changes of a message (`rev`), and every copy it
//   sends, in an event, in a page, in the answer to a send, goes
//   through `learn`, which keeps the one with the higher number: a
//   copy that comes late undoes nothing, whatever order the copies
//   come in.  The replies of a thread are not counted here: the
//   newest copy of its root says how many there are.
// - A pane (the main list, the thread) holds no copies of its own.
//   It shows a window of the store, in id order: the root of its
//   thread and the messages of its list from `low` up, which is
//   where the pages it asked for begin.  The root of an open thread
//   is the same message in both panes.
// - A message the user sends is shown at once, after the others, as
//   an unsent one under its `client_id`.  The answer to the send
//   (`userChatSent`) and the event of the same message
//   (`userChatEvent`) both settle it, whichever comes first.  After a
//   reconnect the unsent ones the fresh page does not hold are sent
//   again under the same `client_id`, which the tunnel server takes
//   for the same message.
// - Events and the answers to the view's own commands come in any
//   order, and are taken as they come.  Only the events that come
//   before the first answer to an open are kept (`held`) for after
//   it: until then the view does not know which conversation is its
//   own.
// - An edit, a delete and a reaction show at once too, from a copy
//   of the message with the change (`changed`) that is shown in
//   place of the store's until the server says something of the
//   message or an error takes the change back.
// - A file is uploaded in chunks, the next one only after the daemon
//   acknowledged the last, and as many files of the page at once as
//   the daemon takes (the others wait their turn).  A file is
//   downloaded when it is wanted: an image when its message is on
//   screen, a sound or a film at the first press of its player,
//   anything else at its download button.
//
// Safety: message text, file names and previews reach the page as
// text nodes only.  A file is shown in the page only when its type is
// one of INLINE (images, sounds, films; never SVG, never HTML), from
// an object URL of a Blob made with that type; every other file is an
// `application/octet-stream` Blob behind a download link.  The object
// URLs are revoked when the view is disposed.

(function (global) {
  'use strict';

  const doc = global.document;
  const F = global.UserChatFormat;
  const E = global.UserChatEmoji;

  // Bytes of a file in one userChatUpload (the daemon's limit).
  const CHUNK_BYTES = 196608;
  // Files of a page that are uploaded at once (the daemon's limit).
  const UPLOADS_AT_ONCE = 3;
  // An upload the daemon had no room for yet begins again this much later.
  const UPLOAD_RETRY_MS = 1000;
  // A typing notice goes out at most this often...
  const TYPING_EVERY_MS = 3000;
  // ...and the peer's is shown this long after the last one.
  const TYPING_SHOWN_MS = 5000;
  // Silence after userChatOpen for this long is shown as a failure.
  const OPEN_TIMEOUT_MS = 20000;
  // How long an upload waits for its picture to be measured.
  const META_DEADLINE_MS = 10000;
  // The longest recording, in seconds.
  const CLIP_SECONDS = 300;
  // Messages of one sender this close together share one name.
  const GROUP_GAP_MS = 5 * 60 * 1000;
  // This near an end of a list counts as being at it.
  const NEAR_PX = 40;
  // The text box grows up to this height.
  const MAX_INPUT_PX = 240;
  // What a text file's `meta.preview` holds of it at most.
  const PREVIEW_BYTES = 2048;
  const PREVIEW_LINES = 8;
  // The tunnel server stores at most this much `meta`, encoded.
  const META_BYTES = 2048;
  const SUGGESTIONS = 8;
  const PICKER_COLUMNS = 8;
  // The tunnel server's defaults, for a daemon that names none.
  const DEFAULT_LIMITS = {
    fileBytes: 26214400,
    textChars: 40000,
    filesPerMessage: 10,
  };

  // The types shown in the page, and as what.  Everything else,
  // SVG and HTML included, is only ever downloaded.
  const INLINE = new Map([
    ['image/png', 'image'],
    ['image/jpeg', 'image'],
    ['image/gif', 'image'],
    ['image/webp', 'image'],
    ['image/avif', 'image'],
    ['image/bmp', 'image'],
    ['audio/mpeg', 'audio'],
    ['audio/mp4', 'audio'],
    ['audio/aac', 'audio'],
    ['audio/ogg', 'audio'],
    ['audio/wav', 'audio'],
    ['audio/x-wav', 'audio'],
    ['audio/webm', 'audio'],
    ['audio/flac', 'audio'],
    ['video/mp4', 'video'],
    ['video/webm', 'video'],
    ['video/ogg', 'video'],
    ['video/quicktime', 'video'],
  ]);

  /** One row of TEXT_FILES as the pairs of its map. */
  function textFileRow([language, ...names]) {
    return names.map(name => [name, language]);
  }

  // Code and data: files that are text whatever their type says (a
  // browser calls a `.ts` file a film, and most code nothing at all).
  // A row is the language its text is coloured as (an id of
  // UserChatFormat.languages(), '' for none), then the ends of names
  // and the types that stand for it.  HTML and SVG are not here: no
  // name makes a text of them.
  const TEXT_FILES = new Map(
    [
      ['json', '.json', 'application/json'],
      ['javascript', '.js', '.mjs', '.cjs', '.jsx', 'application/javascript'],
      ['typescript', '.ts', '.tsx'],
      ['python', '.py'],
      ['go', '.go'],
      ['rust', '.rs'],
      ['c', '.c', '.h'],
      ['cpp', '.cc', '.cpp', '.cxx', '.hh', '.hpp'],
      ['csharp', '.cs'],
      ['java', '.java'],
      ['kotlin', '.kt'],
      ['swift', '.swift'],
      ['ruby', '.rb'],
      ['php', '.php'],
      ['bash', '.sh', '.bash', '.zsh', 'application/x-sh'],
      ['yaml', '.yaml', '.yml', 'application/yaml'],
      ['markdown', '.md', '.markdown'],
      ['sql', '.sql', 'application/sql'],
      ['css', '.css'],
      ['diff', '.diff', '.patch'],
      ['', '.toml', '.ini', '.xml', '.csv', '.tsv', '.log', '.txt'],
      ['', 'application/toml', 'application/xml'],
    ].flatMap(textFileRow),
  );

  // What an error of each code is called; the daemon's own sentence
  // goes under it.  `unavailable` has two: the tunnel server cannot be
  // reached, or it is one that has no chat yet.
  const ERROR_TITLES = new Map([
    ['signed_out', 'Chat is switched off'],
    ['unavailable', 'The chat is not available'],
    ['forbidden', 'Not allowed'],
    ['not_found', 'Not found'],
    ['too_large', 'Too large'],
    ['quota', 'Out of space'],
    ['rate', 'Too many requests'],
    ['invalid', 'Not accepted'],
  ]);

  // The drawings of the buttons, made for this file: the inside of a
  // 24 x 24 <svg> drawn with a round 2px stroke.
  const ICONS = {
    link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>',
    number:
      '<path d="M10 6h10M10 12h10M10 18h10"/><path d="M4 4.5l1.5-.5v4M4 8h3M4 15.5c.5-1 2.5-1 2.5.3 0 1-2.5 1.7-2.5 3.2h3"/>',
    bullet:
      '<path d="M9 6h11M9 12h11M9 18h11"/><circle cx="4.5" cy="6" r="1"/><circle cx="4.5" cy="12" r="1"/><circle cx="4.5" cy="18" r="1"/>',
    quote: '<path d="M5 5v14"/><path d="M10 8h9M10 12h9M10 16h6"/>',
    code: '<path d="M8 7l-5 5 5 5M16 7l5 5-5 5"/>',
    codeblock:
      '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M10 9l-3 3 3 3M14 9l3 3-3 3"/>',
    attach: '<path d="M12 5v14M5 12h14"/>',
    emoji:
      '<circle cx="12" cy="12" r="9"/><path d="M8.5 14.5a4.5 4.5 0 0 0 7 0"/><path d="M9 9.5v.5M15 9.5v.5"/>',
    mention:
      '<circle cx="12" cy="12" r="4"/><path d="M16 8v5a2.5 2.5 0 0 0 5 0v-1a9 9 0 1 0-3.5 7.1"/>',
    snippet:
      '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M10.5 12.5l-2 2 2 2M13.5 12.5l2 2-2 2"/>',
    mic: '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
    video:
      '<rect x="3" y="6" width="12" height="12" rx="2"/><path d="M15 10.5l6-3.5v10l-6-3.5z"/>',
    screen:
      '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>',
    send: '<path d="M4 20l17-8L4 4l3 8z"/><path d="M7 12h7"/>',
    react:
      '<circle cx="11" cy="13" r="8"/><path d="M8 15a3.8 3.8 0 0 0 6 0"/><path d="M8.5 10.5v.5M13.5 10.5v.5"/><path d="M19 2v6M16 5h6"/>',
    thread: '<path d="M4 5h16v11H9l-5 4z"/>',
    edit: '<path d="M4 20l1-4L16 5l3 3L8 19z"/><path d="M14 7l3 3"/>',
    trash:
      '<path d="M4 7h16M10 7V4h4v3M6 7l1 13h10l1-13"/><path d="M10 11v6M14 11v6"/>',
    unread:
      '<path d="M4 6h10M4 12h16M4 18h16"/><circle cx="19" cy="6" r="2.5" fill="currentColor"/>',
    copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
    close: '<path d="M6 6l12 12M18 6L6 18"/>',
    download: '<path d="M12 4v11M7 11l5 5 5-5M5 20h14"/>',
    play: '<path d="M7 4l13 8-13 8z"/>',
    check: '<path d="M5 12.5l5 5 9-11"/>',
    file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
    down: '<path d="M12 5v14M6 13l6 6 6-6"/>',
    more: '<circle cx="5" cy="12" r="1"/><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/>',
  };

  // The parts of a message's row that are filled in, top to bottom.
  const ROW_SLOTS = [
    'meta',
    'body',
    'files',
    'previews',
    'reactions',
    'summary',
    'state',
  ];

  // Views made so far: the ids of a view's elements start with it.
  let views = 0;

  // ---- Elements --------------------------------------------------------

  /** A new element with a class and a text, either of which may be ''. */
  function el(tag, className, text) {
    const node = doc.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  /** One of ICONS as an element (a constant drawing, never message text). */
  function icon(name) {
    const span = el('span', 'uc-icon');
    span.innerHTML =
      '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      ICONS[name] +
      '</svg>';
    return span;
  }

  /** A button that shows a drawing; `label` names it and is its tooltip. */
  function iconButton(className, act, label, name) {
    const b = el('button', className);
    b.type = 'button';
    b.dataset.act = act;
    b.dataset.focus = act;
    b.setAttribute('aria-label', label);
    b.title = label;
    b.appendChild(icon(name));
    return b;
  }

  /** A button that shows its name. */
  function textButton(className, act, text) {
    const b = el('button', className, text);
    b.type = 'button';
    b.dataset.act = act;
    b.dataset.focus = act;
    return b;
  }

  /**
   * Make `nodes` the element children of `parent`, in that order.
   * The children that go are taken out first, and of the others only
   * the ones that are out of place are moved: a film that plays keeps
   * playing, and a row keeps the focus, while a message is added
   * below it or a line over it goes.
   */
  function sync(parent, nodes) {
    const stay = new Set(nodes);
    for (const child of Array.from(parent.children)) {
      if (!stay.has(child)) child.remove();
    }
    nodes.forEach((node, n) => {
      if (parent.children[n] !== node) {
        parent.insertBefore(node, parent.children[n] || null);
      }
    });
  }

  // ---- Messages --------------------------------------------------------

  /** A file as the view keeps it: every field present. */
  function normalFile(file) {
    return {
      id: file.id,
      name: file.name || 'file',
      type: (file.type || '').toLowerCase().split(';')[0].trim(),
      size: file.size || 0,
      meta: file.meta || {},
    };
  }

  /** A reaction as the view keeps it. */
  function normalReaction(reaction) {
    return {emoji: reaction.emoji, users: reaction.users || []};
  }

  /**
   * A message as the view keeps it: a copy with every field present,
   * whatever the server left out (an empty list comes as null from
   * it; a server that does not number the changes of a message sends
   * no `rev`).
   */
  function normal(m) {
    return {
      id: m.id,
      sender: m.sender,
      ts: m.ts,
      text: m.text || '',
      thread: m.thread || 0,
      replies: m.replies || 0,
      last_reply: m.last_reply || 0,
      edited: m.edited || 0,
      deleted: m.deleted || 0,
      rev: m.rev || 0,
      client_id: m.client_id || '',
      files: (m.files || []).map(normalFile),
      reactions: (m.reactions || []).map(normalReaction),
      previews: m.previews || [],
      failed: '',
    };
  }

  /** Order by id: the order the messages were written in. */
  function byId(a, b) {
    return a.id - b.id;
  }

  /**
   * Whether a pane shows message `m`: the root of its thread, and
   * the messages of its list from `low` up.
   */
  function shows(pane, m) {
    return m.id === pane.root || (m.thread === pane.root && m.id >= pane.low);
  }

  /**
   * The messages of a pane as shown: the ones of the store it shows,
   * each as a change of the user's not confirmed yet made it, by id,
   * then the unsent ones.
   */
  function ordered(v, pane) {
    const list = [];
    for (const m of v.known.values()) {
      if (shows(pane, m)) list.push(v.changed.get(m.id) || m);
    }
    return list.sort(byId).concat(pane.pending);
  }

  /** The key of a message's row: its id, or its client id while unsent. */
  function keyOf(m) {
    return m.id ? 'm' + m.id : 'c' + m.client_id;
  }

  /**
   * Every list of unsent messages: the main one, the open thread's,
   * and those of threads that were closed with some left.
   */
  function pendingLists(v) {
    return [v.main.pending, v.thread.pending].concat(
      Array.from(v.thread.kept.values()),
    );
  }

  /** The unsent message of a client id: its list and place, or null. */
  function findPending(v, clientId) {
    for (const list of pendingLists(v)) {
      const at = list.findIndex(p => p.client_id === clientId);
      if (at >= 0) return {list, at};
    }
    return null;
  }

  /**
   * The server has message `m`: the unsent one it was is dropped and
   * its row, where a pane shows one, becomes the row of `m`.
   */
  function settle(v, m) {
    const found = m.client_id && findPending(v, m.client_id);
    if (!found) return;
    found.list.splice(found.at, 1);
    for (const pane of [v.main, v.thread]) {
      const row = pane.rows.get('c' + m.client_id);
      if (!row) continue;
      pane.rows.delete('c' + m.client_id);
      pane.rows.set('m' + m.id, row);
      if (pane.current === 'c' + m.client_id) pane.current = 'm' + m.id;
    }
  }

  /** Whether the user can see the view now. */
  function watching(v) {
    return v.visible && !doc.hidden;
  }

  /** Whether a list is scrolled to its end. */
  function atBottom(scroll) {
    return (
      scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < NEAR_PX
    );
  }

  /** Scroll a pane to its newest message and keep it there. */
  function toBottom(pane) {
    pane.stick = true;
    pane.fresh = 0;
    pane.scroll.scrollTop = pane.scroll.scrollHeight;
  }

  /**
   * Tell the server how far the user has read: up to the newest
   * message there is, while the view is on screen and at its end.
   * Not after "Mark unread", until the view is shown again.
   */
  function maybeRead(v) {
    if (!v.ready || !watching(v) || v.holdRead || !v.main.stick) return;
    if (v.newest <= (v.read[v.me] || 0)) return;
    setRead(v, v.me, v.newest);
    v.send({
      type: 'userChatRead',
      conversation: v.conversation,
      message: v.newest,
    });
  }

  /**
   * User `user` has read up to message `id`: an event says so, or
   * the user did it here.  A read mark has no number that tells
   * which of two is the newer, so the mark is kept apart as well
   * (`marks`): it counts for more than the mark of an answer to an
   * open that was on its way when this one was set.
   */
  function setRead(v, user, id) {
    v.read[user] = id;
    v.marks[user] = id;
  }

  /** The first message of the peer above the user's read mark, or 0. */
  function firstUnread(v) {
    const mark = v.read[v.me] || 0;
    for (const m of ordered(v, v.main)) {
      if (m.id > mark && m.sender !== v.me) return m.id;
    }
    return 0;
  }

  // ---- A message's row ---------------------------------------------------

  /** The row of a message, empty: its parts are filled by fillRow. */
  function newRow() {
    const row = {el: el('div', 'uc-row'), msg: null, fileIds: null, slots: {}};
    row.el.tabIndex = -1;
    row.el.setAttribute('role', 'article');
    const s = row.slots;
    s.gutter = el('div', 'uc-gutter');
    const content = el('div', 'uc-content');
    for (const name of ROW_SLOTS) {
      s[name] = el('div', 'uc-' + name);
      content.appendChild(s[name]);
    }
    s.bar = el('div', 'uc-bar');
    s.bar.setAttribute('role', 'toolbar');
    s.bar.setAttribute('aria-label', 'Message actions');
    // The rail keeps the bar of a row at the list's upper edge inside
    // the list (userChat.css).
    const rail = el('div', 'uc-rail');
    rail.appendChild(s.bar);
    row.el.append(s.gutter, content, rail);
    return row;
  }

  /** The avatar of a user: the first letter of the address. */
  function avatar(address) {
    const node = el('span', 'uc-avatar', F.initial(address));
    node.setAttribute('aria-hidden', 'true');
    return node;
  }

  /** The text of a message with its "(edited)" mark, or its tombstone. */
  function bodyNodes(v, m) {
    if (m.deleted)
      return [el('div', 'uc-tombstone', 'This message was deleted.')];
    const nodes = [];
    let host = null;
    if (m.text) {
      const text = F.render(m.text, {members: v.members, me: v.me});
      const last = text.lastChild;
      host = last && last.tagName === 'P' ? last : text;
      nodes.push(text);
    }
    if (m.edited) {
      const mark = el('span', 'uc-edited', '(edited)');
      mark.title = 'Edited ' + F.stamp(m.edited);
      if (host) host.append(' ', mark);
      else nodes.push(mark);
    }
    return nodes;
  }

  /** One link preview: site, title, description; the sender can remove it. */
  function previewNode(v, m, preview, n) {
    const card = el('div', 'uc-preview');
    if (preview.site)
      card.appendChild(el('div', 'uc-preview-site', preview.site));
    const url = String(preview.url || '');
    const title = el(
      /^https?:\/\//i.test(url) ? 'a' : 'div',
      'uc-preview-title',
      preview.title || url,
    );
    if (title.tagName === 'A') {
      title.setAttribute('href', url);
      title.setAttribute('target', '_blank');
      title.setAttribute('rel', 'noopener noreferrer');
    }
    card.appendChild(title);
    if (preview.description) {
      card.appendChild(el('div', 'uc-preview-text', preview.description));
    }
    if (m.sender === v.me) {
      const remove = iconButton(
        'uc-icon-btn uc-preview-remove',
        'unpreview',
        'Remove this preview',
        'close',
      );
      remove.dataset.index = String(n);
      remove.dataset.focus = 'unpreview' + n;
      card.appendChild(remove);
    }
    return card;
  }

  /** One reaction: the emoji and how many; pressed when it is the user's. */
  function reactionNode(v, reaction) {
    const pill = el('button', 'uc-reaction');
    pill.type = 'button';
    pill.dataset.act = 'react';
    pill.dataset.emoji = reaction.emoji;
    pill.dataset.focus = 'react' + reaction.emoji;
    const mine = reaction.users.includes(v.me);
    pill.setAttribute('aria-pressed', String(mine));
    const who = reaction.users.map(F.name).join(', ');
    const code = E.nameOf(reaction.emoji);
    pill.title =
      who + ' reacted with ' + (code ? ':' + code + ':' : reaction.emoji);
    pill.setAttribute('aria-label', pill.title);
    pill.append(
      el('span', 'uc-reaction-emoji', reaction.emoji),
      el('span', 'uc-reaction-count', String(reaction.users.length)),
    );
    return pill;
  }

  /** The reactions of a message, and a button to add one. */
  function reactionNodes(v, m) {
    if (!m.reactions.length) return [];
    const nodes = m.reactions.map(r => reactionNode(v, r));
    nodes.push(
      iconButton(
        'uc-reaction uc-reaction-add',
        'pick',
        'Add a reaction',
        'react',
      ),
    );
    return nodes;
  }

  /**
   * "3 replies, last reply 9:41 PM": opens the thread.  A last reply
   * that was not today has its day too, as the date lines call it.
   */
  function summaryNodes(v, pane, m) {
    if (pane !== v.main || !m.replies) return [];
    const b = textButton(
      'uc-thread-link',
      'thread',
      m.replies + (m.replies === 1 ? ' reply' : ' replies'),
    );
    const now = Date.now();
    const ms = m.last_reply;
    const day = F.dayKey(ms) === F.dayKey(now) ? '' : F.day(ms, now) + ' at ';
    const last = el('span', 'uc-thread-last', 'Last reply ' + day + F.time(ms));
    last.title = F.stamp(ms);
    b.appendChild(last);
    return [b];
  }

  /** "Sending..." under an unsent message, or why it failed and what to do. */
  function stateNodes(m) {
    if (m.id) return [];
    if (!m.failed) return [el('span', 'uc-sending', 'Sending…')];
    const why = el('span', 'uc-send-error', 'Not sent. ' + m.failed);
    why.setAttribute('role', 'alert');
    return [
      why,
      textButton('uc-btn', 'resend', 'Try again'),
      textButton('uc-btn', 'discard', 'Delete'),
    ];
  }

  /**
   * The buttons over a message: what can be done with it.  Those
   * after the first ones carry a class of their own: on a narrow
   * view and for a finger the stylesheet shows the More button in
   * their place, which opens a menu of them (openMenu).  A bar that
   * has none of them has no More button.
   */
  function barNodes(v, pane, m) {
    if (!m.id || m.deleted) return [];
    const b = 'uc-icon-btn';
    const rest = b + ' uc-bar-rest';
    const nodes = [iconButton(b, 'pick', 'Add a reaction', 'react')];
    if (pane === v.main) {
      nodes.push(iconButton(b, 'thread', 'Reply in thread', 'thread'));
    }
    const first = nodes.length;
    if (m.text) {
      nodes.push(
        iconButton(rest, 'quote', 'Quote in a reply', 'quote'),
        iconButton(rest, 'copy', 'Copy the text', 'copy'),
      );
    }
    if (pane === v.main) {
      nodes.push(iconButton(rest, 'unread', 'Mark unread from here', 'unread'));
    }
    if (m.sender === v.me) {
      nodes.push(
        iconButton(rest, 'edit', 'Edit', 'edit'),
        iconButton(rest, 'delete', 'Delete', 'trash'),
      );
    }
    if (nodes.length > first) {
      const more = iconButton(
        b + ' uc-bar-more',
        'more',
        'More actions',
        'more',
      );
      more.setAttribute('aria-haspopup', 'menu');
      nodes.push(more);
    }
    return nodes;
  }

  /**
   * Lay a row out for message `m`.  The files keep their elements
   * while they are the same files, so a picture is not loaded again
   * and a player is not interrupted when a reaction comes in.  The
   * control that had the focus has it again afterwards, or the row.
   */
  function fillRow(v, pane, row, m) {
    const s = row.slots;
    const active = doc.activeElement;
    const inside = row.el.contains(active);
    row.msg = m;
    row.el.className =
      'uc-row' +
      (m.sender === v.me ? ' uc-own' : '') +
      (m.deleted ? ' uc-deleted' : '') +
      (m.id ? '' : ' uc-unsent') +
      (m.failed ? ' uc-failed' : '');
    row.el.dataset.key = keyOf(m);
    const time = el('span', 'uc-gutter-time', F.time(m.ts));
    s.gutter.replaceChildren(avatar(m.sender), time);
    const sender = el('span', 'uc-sender', F.name(m.sender));
    sender.title = m.sender;
    const at = el('time', 'uc-time', F.time(m.ts));
    at.title = F.stamp(m.ts);
    at.setAttribute('datetime', new Date(m.ts).toISOString());
    s.meta.replaceChildren(sender, at);
    s.body.replaceChildren(...bodyNodes(v, m));
    const fileIds = m.files.map(f => f.id).join(',');
    if (fileIds !== row.fileIds) {
      row.fileIds = fileIds;
      s.files.replaceChildren(...m.files.map(f => fileNode(v, f)));
    }
    s.previews.replaceChildren(
      ...m.previews.map((p, n) => previewNode(v, m, p, n)),
    );
    s.reactions.replaceChildren(...reactionNodes(v, m));
    s.summary.replaceChildren(...summaryNodes(v, pane, m));
    s.state.replaceChildren(...stateNodes(m));
    s.bar.replaceChildren(...barNodes(v, pane, m));
    if (!inside || row.el.contains(doc.activeElement)) return;
    const again = Array.from(row.el.querySelectorAll('[data-focus]')).find(
      node => node.dataset.focus === active.dataset.focus,
    );
    (again || row.el).focus();
  }

  // ---- A pane: the main list, the thread ---------------------------------

  /** Whether `m` goes under the name of the message before it. */
  function groups(pane, prev, m) {
    return (
      prev.sender === m.sender &&
      !(pane.root && prev.id === pane.root) &&
      !prev.deleted &&
      !m.deleted &&
      m.ts - prev.ts < GROUP_GAP_MS &&
      F.dayKey(prev.ts) === F.dayKey(m.ts)
    );
  }

  /** The line between two days, or over the unread messages. */
  function divider(pane, key, label) {
    let node = pane.dividers.get(key);
    if (!node) {
      node = el('div', key === 'unread' ? 'uc-divider uc-new' : 'uc-divider');
      node.setAttribute('role', 'separator');
      node.appendChild(el('span', 'uc-divider-label'));
      pane.dividers.set(key, node);
    }
    node.firstChild.textContent = label;
    return node;
  }

  /**
   * What stands over the first message: more to load, the start, or
   * that a thread's replies could not be loaded, with a way to ask
   * again.  It is made again only when it says something else, so its
   * button keeps the focus while messages come in.
   */
  function paintTop(v, pane) {
    const top = pane.topEl;
    let state = pane === v.main ? 'start' : '';
    if (pane.loading) state = pane.asked ? 'loading' : 'replies';
    else if (pane.failed) state = 'failed';
    else if (pane.more) state = 'more';
    if (top.dataset.state === state) return;
    top.dataset.state = state;
    top.replaceChildren();
    if (state === 'loading') {
      top.textContent = 'Loading earlier messages…';
    } else if (state === 'replies') {
      top.textContent = 'Loading the replies…';
    } else if (state === 'failed') {
      top.append(
        el('span', 'uc-top-text', 'The replies could not be loaded.'),
        textButton('uc-btn', 'rethread', 'Try again'),
      );
    } else if (state === 'more') {
      top.appendChild(textButton('uc-btn', 'older', 'Load earlier messages'));
    } else if (state === 'start') {
      top.textContent = v.words.start;
    }
  }

  /** Make the row of `key` the one the Tab key reaches in its pane. */
  function setCurrent(pane, key) {
    for (const [k, row] of pane.rows) row.el.tabIndex = k === key ? 0 : -1;
  }

  /** "2 new messages": shown while the list is scrolled away from them. */
  function paintJump(pane) {
    pane.jumpEl.hidden = pane.stick || !pane.fresh;
    pane.jumpEl.lastChild.textContent =
      pane.fresh + (pane.fresh === 1 ? ' new message' : ' new messages');
  }

  /**
   * Show a pane's messages: the rows in order with the day lines, the
   * unread line and the thread's count between them.  Rows whose
   * message is unchanged are left alone, but for one with replies
   * when a new day began: its summary names the day of the last reply.
   * The focus of a row that is no longer shown goes to the row the Tab
   * key reaches, or to the text box when there is no row.
   */
  function paint(v, pane) {
    const now = Date.now();
    const today = F.dayKey(now);
    const active = doc.activeElement;
    const held = pane.listEl.contains(active) && active.closest('.uc-row');
    const nodes = [pane.topEl];
    const shown = new Set();
    let prev = null;
    paintTop(v, pane);
    for (const m of ordered(v, pane)) {
      const key = keyOf(m);
      let grouped = Boolean(prev) && groups(pane, prev, m);
      if (!prev || F.dayKey(prev.ts) !== F.dayKey(m.ts)) {
        nodes.push(divider(pane, 'd' + F.dayKey(m.ts), F.day(m.ts, now)));
      }
      if (pane === v.main && m.id && m.id === v.unreadFrom) {
        nodes.push(divider(pane, 'unread', 'New'));
        grouped = false;
      }
      let row = pane.rows.get(key);
      if (!row) {
        row = newRow();
        pane.rows.set(key, row);
      }
      if (row.msg !== m || (m.replies && pane.day !== today)) {
        fillRow(v, pane, row, m);
      }
      row.el.classList.toggle('uc-grouped', grouped);
      row.el.classList.toggle('uc-editing', m.id === pane.composer.editing);
      nodes.push(row.el);
      if (m.id === pane.root && m.replies) {
        const count = m.replies + (m.replies === 1 ? ' reply' : ' replies');
        nodes.push(divider(pane, 'replies', count));
      }
      shown.add(key);
      prev = m;
    }
    pane.day = today;
    for (const key of Array.from(pane.rows.keys())) {
      if (!shown.has(key)) pane.rows.delete(key);
    }
    setCurrent(
      pane,
      shown.has(pane.current) || !prev ? pane.current : keyOf(prev),
    );
    // The unread line that goes over another message is taken out
    // first: sync puts it back, and no row is moved for it.
    const line = pane.dividers.get('unread');
    if (line && line.nextElementSibling !== nodes[nodes.indexOf(line) + 1]) {
      line.remove();
    }
    sync(pane.listEl, nodes);
    if (held && !held.isConnected) {
      const stop = pane.listEl.querySelector('.uc-row[tabindex="0"]');
      (stop || pane.composer.input).focus();
    }
    if (pane.stick) toBottom(pane);
    paintJump(pane);
  }

  /** Show both panes again (a change that may touch either). */
  function paintAll(v) {
    paint(v, v.main);
    if (v.thread.root) paint(v, v.thread);
  }

  /**
   * A day may have ended since a list was shown: its date lines and
   * the days of its last replies are called what they are now.  Each
   * list is asked, for one may have been shown alone since.  Nothing
   * is done on the day of the last showing, or before the first one.
   */
  function newDay(v) {
    const today = F.dayKey(Date.now());
    if (v.main.day && v.main.day !== today) paint(v, v.main);
    if (v.thread.root && v.thread.day !== today) paint(v, v.thread);
  }

  /** Wait for the next midnight of the reader's clock. */
  function waitForMidnight(v) {
    const now = Date.now();
    const midnight = new Date(now);
    midnight.setHours(24, 0, 0, 0);
    v.dayTimer = setTimeout(onMidnight, midnight.getTime() - now, v);
  }

  /** It is midnight: name the days anew and wait for the next one. */
  function onMidnight(v) {
    newDay(v);
    waitForMidnight(v);
  }

  /**
   * Ask for the page of messages before the ones a pane shows.  A
   * pane whose page brought no message has none to ask before.
   */
  function loadOlder(v, pane) {
    const before = pane.low;
    if (!pane.more || pane.loading || !v.ready || before === Infinity) return;
    pane.loading = true;
    pane.asked = before;
    v.send({
      type: 'userChatHistory',
      conversation: v.conversation,
      before,
      thread: pane.root,
    });
    paint(v, pane);
  }

  /** Ask for the newest page of the open thread (again, after a failure). */
  function askThread(v) {
    const t = v.thread;
    t.loading = true;
    t.failed = false;
    t.asked = 0;
    v.send({
      type: 'userChatHistory',
      conversation: v.conversation,
      before: 0,
      thread: t.root,
    });
  }

  // ---- What the daemon says ----------------------------------------------

  /** Show a notice in place of the main list: loading, or a failure. */
  function showState(v, title, text, retry) {
    const state = v.stateEl;
    state.replaceChildren(el('div', 'uc-blank-title', title));
    if (text) state.appendChild(el('div', 'uc-blank-text', text));
    if (retry) state.appendChild(textButton('uc-btn', 'reopen', 'Try again'));
    state.hidden = false;
    v.main.el.classList.add('uc-blanked');
  }

  /**
   * Ask the daemon for the conversation and its newest messages;
   * `opens` counts the answers still to come.  What was kept for an
   * answer so far is dropped, the events (`held`) and the read marks
   * that were set (`marks`): the page asked for now is read after
   * they were written, and may know of a later change whose event
   * the daemon missed.
   */
  function open(v) {
    clearTimeout(v.openTimer);
    v.openTimer = setTimeout(openTimedOut, OPEN_TIMEOUT_MS, v);
    v.opens++;
    v.held = [];
    v.marks = {};
    if (!v.ready) showState(v, 'Loading messages…', '', false);
    v.send({type: 'userChatOpen', peer: v.peer});
  }

  /**
   * The chat cannot be used now: say why in place of the messages,
   * with a way to ask again.  What is typed and attached stays.
   */
  function unavailable(v, title, text) {
    v.ready = false;
    showState(v, title, text, true);
    paintComposers(v);
  }

  /**
   * An answer to an open is here: the conversation, or why it cannot
   * be opened.  The daemon answers in the order it was asked, so this
   * is the answer to the oldest open that has none, and the wait ends
   * with the last answer that was to come.  An answer nobody asked
   * for counts for nothing.
   */
  function answered(v) {
    v.opens = Math.max(0, v.opens - 1);
    if (!v.opens) clearTimeout(v.openTimer);
  }

  /**
   * No answer to userChatOpen in 20 seconds.  The answer may still
   * come, and is the answer to that open when it does: it stays one
   * of the answers to come.  Only a reconnect forgets them, for they
   * are lost with the connection.
   */
  function openTimedOut(v) {
    unavailable(
      v,
      'No answer',
      'The machine did not answer. Check the connection and try again.',
    );
  }

  /** Send every unsent message that has not failed again. */
  function resendPending(v) {
    for (const list of pendingLists(v)) {
      for (const m of list) {
        if (!m.failed) sendMessage(v, m);
      }
    }
  }

  /** The command that sends a message (again: the client id is the same). */
  function sendMessage(v, m) {
    v.send({
      type: 'userChatSend',
      conversation: v.conversation,
      text: m.text,
      files: m.files.map(f => f.id),
      thread: m.thread,
      clientId: m.client_id,
    });
  }

  /**
   * Take copy `raw` of a message from the server, whatever brought
   * it: an event, the answer to a send, a page.  This is the one
   * place that decides between two copies of a message.  The server
   * numbers the changes of a message (`rev`), and a copy may come in
   * after one that was read later (an event after the page that
   * knows of it, a page after an event), so a copy older than the
   * one the store has is not taken.  Of two with the same number the
   * later one stays: they say the same, and a server that numbers
   * nothing is taken in the order it is heard.  A copy that is taken
   * is what the server says of the message: a change of the user's
   * that was shown before the server confirmed it is shown no more.
   *
   * @returns {object} The copy, as the view keeps one.
   */
  function learn(v, raw) {
    const m = normal(raw);
    const had = v.known.get(m.id);
    v.newest = Math.max(v.newest, m.id);
    settle(v, m);
    if (had && had.rev > m.rev) return m;
    v.known.set(m.id, m);
    v.changed.delete(m.id);
    return m;
  }

  /**
   * Take the copies of a page of messages.  Every page of a thread
   * brings the root again, as it was when the page was read.
   */
  function store(v, messages) {
    for (const raw of messages || []) learn(v, raw);
  }

  /**
   * Where the list of a pane begins once page `ev` of it is here: at
   * the lowest message of the page (the root of a thread is none of
   * its list), for an earlier page that brought no message where the
   * list began before, and at the very start for a list that has no
   * message at all.
   */
  function startOf(pane, ev) {
    let low = ev.before || Infinity;
    for (const m of ev.messages || []) {
      if (m.id !== pane.root && m.id < low) low = m.id;
    }
    return low === Infinity && !ev.more ? 0 : low;
  }

  /**
   * The answer to an open names another conversation than the one
   * the view held (the machine signed in to another tunnel server,
   * say): the store and the read marks are of one conversation, and
   * nothing in them is of this one.  The thread that was open is not
   * one of it either.  A view that held no conversation yet has
   * nothing to forget.
   */
  function startOver(v) {
    closeThread(v);
    v.known = new Map();
    v.newest = 0;
    v.marks = {};
  }

  /**
   * userChatOpened: the conversation, the newest page of its main
   * list, the limits.  Every answer is taken, whenever it comes: its
   * copies go into the store, and the main list begins where its
   * page does, so what the list showed of earlier pages is shown no
   * more.  The page says what the server has: a change of the user's
   * that is not confirmed yet is no longer shown over it.  A read
   * mark that was set since the open was sent (`marks`) is newer
   * than the answer's.
   */
  function onOpened(v, ev) {
    if (ev.peer !== v.peer) return;
    const main = v.main;
    const first = !v.ready;
    const fromEnd = main.scroll.scrollHeight - main.scroll.scrollTop;
    answered(v);
    if (ev.conversation !== v.conversation) startOver(v);
    v.conversation = ev.conversation;
    v.members = ev.members || [v.me, v.peer];
    v.limits = ev.limits || DEFAULT_LIMITS;
    v.read = Object.assign({}, ev.read, v.marks);
    v.changed = new Map();
    v.ready = true;
    v.stateEl.hidden = true;
    main.el.classList.remove('uc-blanked');
    store(v, ev.messages);
    main.low = startOf(main, ev);
    main.more = Boolean(ev.more);
    main.loading = false;
    main.asked = -1;
    v.unreadFrom = firstUnread(v);
    paint(v, main);
    if (!main.stick) {
      main.scroll.scrollTop = main.scroll.scrollHeight - fromEnd;
    } else if (first && v.unreadFrom) {
      const line = main.dividers.get('unread');
      main.scroll.scrollTop = Math.max(0, line.offsetTop - NEAR_PX);
      main.stick = atBottom(main.scroll);
    }
    if (v.thread.root) {
      askThread(v);
      paint(v, v.thread);
    }
    paintComposers(v);
    attachClip(v);
    // The events that came before the view knew its conversation.
    for (const kept of v.held.splice(0)) onChatEvent(v, kept);
    if (v.resend) resendPending(v);
    v.resend = false;
    maybeRead(v);
  }

  /**
   * userChatHistory: an earlier page, or a thread's messages.  The
   * copies of every page of the conversation are taken, whoever
   * asked for it and whenever it comes.  The newest page of the open
   * thread says where the list of the thread begins whenever it
   * comes, as the answer to an open does for the main list.  An
   * earlier page says so only while its pane waits for it: the same
   * page once more, or one whose wait a reload ended, moves nothing.
   * The read marks of a page are not taken: the events keep them up
   * to date, and a page that was read before one of those would take
   * a mark back.
   */
  function onHistory(v, ev) {
    if (ev.conversation !== v.conversation) return;
    const thread = ev.thread || 0;
    const pane = thread ? v.thread : v.main;
    const placed =
      thread === pane.root && (!ev.before || ev.before === pane.asked);
    const height = pane.scroll.scrollHeight;
    store(v, ev.messages);
    if (placed) {
      pane.low = startOf(pane, ev);
      pane.more = Boolean(ev.more);
      pane.loading = false;
      pane.failed = false;
      pane.asked = -1;
    }
    paintAll(v);
    if (placed && ev.before && !pane.stick) {
      pane.scroll.scrollTop += pane.scroll.scrollHeight - height;
    }
    maybeRead(v);
  }

  /**
   * A message of the peer came into a pane: when the user is not
   * looking at the end of the list it counts as new there.  The
   * unread line of the main list goes over the first such message,
   * and moves to this one when the user has read past the line since.
   */
  function arrived(v, pane, m) {
    if (m.sender === v.me) return;
    if (watching(v) && pane.stick) return;
    pane.fresh++;
    if (pane !== v.main) return;
    if (!v.unreadFrom || (v.read[v.me] || 0) >= v.unreadFrom) {
      v.unreadFrom = m.id;
    }
  }

  /**
   * A message as the server had it when an event or the answer to a
   * send was written, new or changed (`kind` is message, edit, delete
   * or react).  The store takes it whether a pane shows it or not: a
   * message older than the pages a pane asked for shows when its page
   * is here.  One of the peer that the view did not know and that a
   * pane shows is new there.  The replies of a thread are not
   * counted here: the event of the root that follows a reply's says
   * how many there are.  What the peer sends ends the typing line,
   * in a thread that is not open too, which no pane shows.
   */
  function incoming(v, kind, raw) {
    const fresh = kind === 'message' && !v.known.has(raw.id);
    const m = learn(v, raw);
    const pane = m.thread ? v.thread : v.main;
    if (kind === 'message' && m.sender !== v.me) stopTyping(v);
    if (fresh && shows(pane, m)) arrived(v, pane, m);
    paintAll(v);
    maybeRead(v);
  }

  /**
   * userChatEvent: something was written in a conversation.  Before
   * the first answer to an open the view does not know which
   * conversation is its own: the event is kept (`held`) for after
   * that answer.
   */
  function onChatEvent(v, ev) {
    if (!v.conversation) {
      v.held.push(ev);
      return;
    }
    if (ev.conversation !== v.conversation) return;
    if (ev.kind === 'read') setRead(v, ev.read.user, ev.read.message);
    else incoming(v, ev.kind, ev.message);
  }

  /**
   * userChatSent: the answer to this page's send, a copy of the
   * message like any other.  It names the client id of the unsent
   * message it settles, which its message may leave out.
   */
  function onSent(v, ev) {
    if (ev.conversation !== v.conversation) return;
    const m = Object.assign({}, ev.message, {client_id: ev.clientId});
    incoming(v, 'message', m);
  }

  /** The peer stopped typing, or sent what was typed. */
  function stopTyping(v) {
    clearTimeout(v.typingTimer);
    v.typing = false;
    paintHeader(v);
  }

  /** userChatTyping: the peer is typing; said for a few seconds. */
  function onTyping(v, ev) {
    if (ev.conversation !== v.conversation || ev.user === v.me) return;
    clearTimeout(v.typingTimer);
    v.typing = true;
    v.typingTimer = setTimeout(stopTyping, TYPING_SHOWN_MS, v);
    paintHeader(v);
  }

  /**
   * The header: who the peer is, online or not, typing or not.  The
   * notepad's says none of that: nobody else is in it (build).
   */
  function paintHeader(v) {
    if (v.notes) return;
    v.dotEl.classList.toggle('uc-online', v.online);
    v.dotEl.title = v.online ? 'Online' : 'Offline';
    let status = v.online ? 'Online' : 'Offline';
    if (v.typing) status = F.name(v.peer) + ' is typing…';
    v.statusEl.textContent = status;
    v.statusEl.classList.toggle('uc-typing', v.typing);
  }

  /**
   * Show a change to a message before the server confirms it: `m`,
   * the message as it is shown, with the change, in place of the
   * store's copy.  The store keeps what the server last said, which
   * is shown again when the server refuses the change.
   */
  function change(v, m, patch) {
    v.changed.set(m.id, Object.assign({}, m, patch));
    paintAll(v);
  }

  /**
   * A page of history will not come: the error names the request by
   * its `thread` (0: the main list) and its `before`.  The pane that
   * still waits for that page waits no more and says why under its
   * composer.  The first page of a thread says so in the thread
   * itself, with a way to ask again.  The failure of a page nobody
   * waits for is nothing to say.
   */
  function pageFailed(v, ev, text) {
    const thread = ev.thread || 0;
    const pane = thread ? v.thread : v.main;
    if (thread !== pane.root || ev.before !== pane.asked) return;
    pane.loading = false;
    pane.asked = -1;
    pane.failed = !ev.before;
    paintAll(v);
    notice(pane.composer, text);
  }

  /**
   * A command of the conversation failed that asks for no page: the
   * user is told, and no pane stops waiting for its page.  A change
   * of a message that was shown before the server confirmed it (an
   * edit, a deletion, a reaction) is taken back: the message is shown
   * as the server last said.  A read mark names a message too,
   * without changing it.
   */
  function commandFailed(v, ev, text) {
    if (ev.command !== 'userChatRead' && v.changed.delete(ev.message)) {
      paintAll(v);
    }
    notice(v.main.composer, text);
  }

  /**
   * userChatError: what failed is named by the fields it carries,
   * and in a conversation by `command`, the type of the command that
   * failed (a daemon older than that field names none).
   */
  function onError(v, ev) {
    const text = ev.text || 'Something went wrong.';
    if (ev.uploadId !== undefined) {
      const u = v.uploads.get(ev.uploadId);
      if (u && u.state === 'uploading' && !u.seq && ev.code === 'rate') {
        waitAgain(u);
      } else {
        uploadFailed(v, u, text);
      }
    } else if (ev.file !== undefined) {
      downloadFailed(v, v.files.get(ev.file));
    } else if (ev.clientId !== undefined) {
      const found = findPending(v, ev.clientId);
      if (!found) return;
      found.list[found.at] = Object.assign({}, found.list[found.at], {
        failed: text,
      });
      paintAll(v);
    } else if (ev.peer !== undefined) {
      if (ev.peer !== v.peer) return;
      answered(v);
      unavailable(
        v,
        ERROR_TITLES.get(ev.code) || 'The chat could not be opened',
        text,
      );
    } else if (ev.conversation === v.conversation) {
      if (ev.command === 'userChatHistory') pageFailed(v, ev, text);
      else commandFailed(v, ev, text);
    }
  }

  /** One daemon event; what is not this view's is ignored. */
  function handleEvent(v, ev) {
    if (v.disposed) return;
    switch (ev.type) {
      case 'userChatOpened':
        onOpened(v, ev);
        break;
      case 'userChatHistory':
        onHistory(v, ev);
        break;
      case 'userChatSent':
        onSent(v, ev);
        break;
      case 'userChatEvent':
        onChatEvent(v, ev);
        break;
      case 'userChatResync':
        open(v);
        break;
      case 'userChatTyping':
        onTyping(v, ev);
        break;
      case 'userChatUploadAck':
        onUploadAck(v, ev);
        break;
      case 'userChatUploaded':
        onUploaded(v, ev);
        break;
      case 'userChatFile':
        onFile(v, ev);
        break;
      case 'userChatError':
        onError(v, ev);
        break;
      default:
        break;
    }
  }

  // ---- Files: showing and downloading ------------------------------------

  // The longest text a snippet shows in the page; the rest is in the
  // download.
  const MAX_SHOWN_CHARS = 200000;

  /**
   * The language a text file is coloured as: what the end of its
   * name stands for in TEXT_FILES, or else its type; '' for any other
   * `text/*`.  Undefined for a file that is not text.  A dot that
   * begins a name ends nothing.
   */
  function textLanguage(name, type) {
    const dot = name.lastIndexOf('.');
    const end = dot > 0 ? name.slice(dot).toLowerCase() : '';
    const known = TEXT_FILES.has(end) ? end : type;
    if (TEXT_FILES.has(known)) return TEXT_FILES.get(known);
    return type.startsWith('text/') ? '' : undefined;
  }

  /**
   * What a file is shown as: image, audio, video, text or file.  The
   * same is asked of a file before it is uploaded (`prepare`), by its
   * name, type and `meta`.
   */
  function kindOf(file) {
    const inline = INLINE.get(file.type);
    if (inline) return inline;
    const text =
      file.meta.snippet || textLanguage(file.name, file.type) !== undefined;
    return text ? 'text' : 'file';
  }

  /** What the view knows of a file: its bytes once they are here. */
  function entryOf(v, file) {
    let entry = v.files.get(file.id);
    if (!entry) {
      entry = {
        file,
        state: 'idle',
        parts: [],
        next: 0,
        bytes: 0,
        blob: null,
        url: '',
        text: null,
        wants: [],
      };
      v.files.set(file.id, entry);
    }
    return entry;
  }

  /** The entry of the file an element inside its card stands for. */
  function entryAt(v, node) {
    return v.files.get(Number(node.closest('.uc-file').dataset.file));
  }

  /**
   * The object URL of a file whose bytes are here.  The Blob has the
   * file's type only when that type is shown in the page (INLINE);
   * any other file is opaque bytes, which a browser saves and never
   * renders.
   */
  function urlOf(v, entry) {
    if (!entry.url) {
      const type = INLINE.has(entry.file.type)
        ? entry.file.type
        : 'application/octet-stream';
      entry.url = URL.createObjectURL(new Blob([entry.blob], {type}));
      v.urls.push(entry.url);
    }
    return entry.url;
  }

  /** The bytes of one base64 chunk; null when it is not base64. */
  function bytesOf(data) {
    try {
      const binary = global.atob(data || '');
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      return bytes;
    } catch (_err) {
      return null;
    }
  }

  /** A button that saves a file. */
  function saveButton(file) {
    const b = iconButton(
      'uc-icon-btn uc-file-save',
      'save',
      'Download ' + file.name,
      'download',
    );
    b.dataset.focus = 'save' + file.id;
    return b;
  }

  /** Put the picture of an image file into its box. */
  function showImage(v, box, entry) {
    const img = el('img');
    img.alt = entry.file.name;
    img.src = urlOf(v, entry);
    box.replaceChildren(img);
  }

  /** An image: a box that takes its picture once it is on screen. */
  function buildImage(v, node, entry) {
    const file = entry.file;
    const box = el('button', 'uc-image');
    box.type = 'button';
    box.dataset.act = 'zoom';
    box.dataset.focus = 'zoom' + file.id;
    box.title = file.name;
    box.setAttribute('aria-label', 'Image ' + file.name);
    const w = Number(file.meta.w);
    const h = Number(file.meta.h);
    if (w > 0 && h > 0) {
      // The stylesheet keeps the room of the picture free before it is
      // here: as wide as the list lets it be, in the picture's shape,
      // and no larger than the picture is.
      box.classList.add('uc-sized');
      box.style.setProperty('--uc-ratio', String(w / h));
      box.style.setProperty('--uc-w', w + 'px');
    }
    node.append(box, saveButton(file));
    if (entry.state === 'ready') showImage(v, box, entry);
    else if (v.seen) v.seen.observe(box);
    else want(v, entry, box, 'show');
  }

  /** A sound or a film: a button that loads it and becomes its player. */
  function buildPlayer(v, node, entry) {
    const file = entry.file;
    const b = el('button', 'uc-player');
    b.type = 'button';
    b.dataset.act = 'play';
    b.dataset.focus = 'play' + file.id;
    b.setAttribute('aria-label', 'Play ' + file.name);
    const seconds = Number(file.meta.duration);
    const length = seconds > 0 ? F.duration(seconds) + ' · ' : '';
    b.append(
      icon('play'),
      el('span', 'uc-file-name', file.name),
      el('span', 'uc-file-info', length + F.size(file.size)),
    );
    node.append(b, saveButton(file));
  }

  /** The name, kind and size of a file, with what `more` adds. */
  function fileHead(file, title, kind, more) {
    const head = el('div', 'uc-file-head');
    head.append(
      icon('file'),
      el('span', 'uc-file-name', title),
      el('span', 'uc-file-info', kind + ' · ' + F.size(file.size)),
      ...more,
      saveButton(file),
    );
    return head;
  }

  /**
   * The language of a text file, as highlight.js and the user call
   * it: the one a snippet names, or the one any other file stands for
   * by its name or type.
   */
  function languageOf(file) {
    const id = file.meta.snippet
      ? String(Object(file.meta.snippet).language || '')
      : textLanguage(file.name, file.type);
    return F.languages().find(l => l.id === id) || {id: '', label: 'Text'};
  }

  /**
   * Whether the first lines of a text file, which its card shows, are
   * all of it: they have as many bytes as the file, or lack only the
   * end of its last line (the sender puts lines there, not their
   * ends).
   */
  function shownWhole(file) {
    const preview = file.meta.preview;
    if (typeof preview !== 'string') return false;
    const rest = file.size - new global.TextEncoder().encode(preview).length;
    return rest === 0 || rest === 1;
  }

  /**
   * A text file or a snippet: its first lines, which the sender put
   * into `meta.preview`, and, unless they are all of it, a button
   * that loads and shows all of it.
   */
  function buildText(v, node, entry) {
    const file = entry.file;
    const title = String(Object(file.meta.snippet).title || file.name);
    const more = [];
    if (!shownWhole(file)) {
      const toggle = textButton('uc-btn uc-file-toggle', 'expand', 'Show all');
      toggle.dataset.focus = 'expand' + file.id;
      toggle.setAttribute('aria-expanded', 'false');
      more.push(toggle);
    }
    node.appendChild(fileHead(file, title, languageOf(file).label, more));
    const pre = el('pre', 'uc-snippet');
    const code = el('code', 'hljs');
    F.highlight(code, String(file.meta.preview || ''), languageOf(file).id);
    pre.appendChild(code);
    node.appendChild(pre);
  }

  /** Any other file: its name, type and size, and a download button. */
  function buildCard(v, node, entry) {
    const file = entry.file;
    const dot = file.name.lastIndexOf('.');
    const kind =
      (dot > 0 && file.name.slice(dot + 1, dot + 9).toUpperCase()) || 'File';
    node.appendChild(fileHead(file, file.name, kind, []));
  }

  const FILE_BUILDERS = {
    image: buildImage,
    audio: buildPlayer,
    video: buildPlayer,
    text: buildText,
    file: buildCard,
  };

  /** The card of one file of a message. */
  function fileNode(v, file) {
    const kind = kindOf(file);
    const node = el('div', 'uc-file uc-file-' + kind);
    node.dataset.file = String(file.id);
    FILE_BUILDERS[kind](v, node, entryOf(v, file));
    return node;
  }

  /** Images that came on screen: load them. */
  function onSeen(v, records) {
    for (const record of records) {
      if (!record.isIntersecting) continue;
      v.seen.unobserve(record.target);
      want(v, entryAt(v, record.target), record.target, 'show');
    }
  }

  /**
   * Save a file whose bytes are here, under its name.  The link that
   * is pressed for it stands outside the view: the view would take
   * the press for one beside its open pop-up, and close that.
   */
  function save(v, entry) {
    const a = el('a');
    a.href = urlOf(v, entry);
    a.download = entry.file.name;
    a.hidden = true;
    doc.body.appendChild(a);
    a.click();
    a.remove();
  }

  /**
   * Put the player of a sound or a film in place of its button.  Not
   * when the button has left the page since it was pressed (a second
   * press was served before, its thread was closed, its message was
   * deleted): a player that is not in the page plays all the same.
   */
  function play(v, node, entry) {
    if (!node.isConnected) return;
    const file = entry.file;
    const media = el(INLINE.get(file.type), 'uc-media');
    media.controls = true;
    media.autoplay = true;
    media.setAttribute('playsinline', '');
    media.setAttribute('aria-label', file.name);
    media.src = urlOf(v, entry);
    node.replaceWith(media);
    media.focus();
  }

  /** Show all of a text file in its card, or its first lines again. */
  function showText(v, card, entry, all) {
    const file = entry.file;
    const code = card.querySelector('code');
    const toggle = card.querySelector('.uc-file-toggle');
    let text = String(file.meta.preview || '');
    if (all) {
      text = entry.text.slice(0, MAX_SHOWN_CHARS);
      if (entry.text.length > MAX_SHOWN_CHARS) {
        text += '\n… download the file to see the rest';
      }
    }
    code.replaceChildren();
    F.highlight(code, text, languageOf(file).id);
    card.classList.toggle('uc-expanded', all);
    toggle.textContent = all ? 'Show less' : 'Show all';
    toggle.setAttribute('aria-expanded', String(all));
  }

  /** The text of a file is here: keep it and show it. */
  function textRead(v, card, entry, text) {
    entry.text = text;
    showText(v, card, entry, true);
  }

  /** Do with a file's bytes what an element asked them for. */
  function fulfil(v, entry, node, what) {
    switch (what) {
      case 'show':
        showImage(v, node, entry);
        break;
      case 'zoom':
        showImage(v, node, entry);
        if (node.isConnected) openLightbox(v, entry, node);
        break;
      case 'play':
        play(v, node, entry);
        break;
      case 'expand':
        entry.blob.text().then(text => textRead(v, node, entry, text));
        break;
      default:
        save(v, entry);
    }
  }

  /**
   * `node` wants the bytes of a file for `what` (show, zoom, play,
   * expand or save): at once when they are here, else once the
   * download, started here unless it runs already, has brought them.
   */
  function want(v, entry, node, what) {
    if (entry.state === 'ready') {
      fulfil(v, entry, node, what);
      return;
    }
    entry.wants.push({node, what});
    node.classList.remove('uc-load-failed');
    node.classList.add('uc-loading');
    node.setAttribute('aria-busy', 'true');
    if (entry.state === 'loading') return;
    entry.state = 'loading';
    entry.parts = [];
    entry.next = 0;
    entry.bytes = 0;
    v.send({
      type: 'userChatDownload',
      conversation: v.conversation,
      file: entry.file.id,
    });
  }

  /** The elements waiting for a file, no longer marked as waiting. */
  function takeWants(entry) {
    const wants = entry.wants.splice(0);
    for (const w of wants) {
      w.node.classList.remove('uc-loading');
      w.node.removeAttribute('aria-busy');
    }
    return wants;
  }

  /** A download failed: its elements say so and take another press. */
  function downloadFailed(v, entry) {
    if (!entry || entry.state !== 'loading') return;
    entry.state = 'failed';
    entry.parts = [];
    for (const w of takeWants(entry)) w.node.classList.add('uc-load-failed');
  }

  /**
   * userChatFile: the next chunk of a download.  A chunk that was
   * seen already is ignored; one that skips ahead, is not base64 or
   * takes the file over the size limit fails the download.
   */
  function onFile(v, ev) {
    const entry = v.files.get(ev.file);
    if (!entry || entry.state !== 'loading' || ev.seq < entry.next) return;
    const part = bytesOf(ev.data);
    entry.bytes += part ? part.length : 0;
    if (!part || ev.seq > entry.next || entry.bytes > v.limits.fileBytes) {
      downloadFailed(v, entry);
      return;
    }
    entry.parts.push(part);
    entry.next++;
    if (!ev.last) return;
    entry.state = 'ready';
    entry.blob = new Blob(entry.parts);
    entry.parts = [];
    for (const w of takeWants(entry)) fulfil(v, entry, w.node, w.what);
  }

  /** Ask again for every download the lost connection cut off. */
  function restartDownloads(v) {
    for (const entry of v.files.values()) {
      if (entry.state !== 'loading') continue;
      entry.parts = [];
      entry.next = 0;
      entry.bytes = 0;
      v.send({
        type: 'userChatDownload',
        conversation: v.conversation,
        file: entry.file.id,
      });
    }
  }

  // ---- Files: attaching and uploading ------------------------------------

  /** An id no other upload or message of this user has. */
  function newId(prefix) {
    const bytes = new Uint8Array(8);
    crypto.getRandomValues(bytes);
    const hex = Array.from(bytes, b => b.toString(16).padStart(2, '0'));
    return prefix + '-' + hex.join('');
  }

  /** The bytes of a buffer in base64. */
  function base64(buffer) {
    const bytes = new Uint8Array(buffer);
    let binary = '';
    for (let i = 0; i < bytes.length; i += 0x8000) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    }
    return global.btoa(binary);
  }

  /** How many bytes `meta` takes on the tunnel server. */
  function encodedLength(meta) {
    return new global.TextEncoder().encode(JSON.stringify(meta)).length;
  }

  /** Show an upload's chip as its state is now. */
  function paintChip(u) {
    const [info, bar] = [u.chip.children[2], u.chip.children[3]];
    u.chip.className = 'uc-chip uc-chip-' + u.state;
    const done = u.size ? u.offset / u.size : 0;
    bar.value = done;
    bar.hidden = u.state !== 'uploading';
    if (u.state === 'preparing') info.textContent = 'Preparing…';
    else if (u.state === 'waiting') info.textContent = 'Waiting…';
    else if (u.state === 'uploading') {
      info.textContent = Math.round(100 * done) + '%';
    } else if (u.state === 'failed') info.textContent = u.error;
    else info.textContent = F.size(u.size);
  }

  /** The chip of an upload: name, progress, a button to take it off. */
  function newChip(u) {
    const chip = el('div', 'uc-chip');
    chip.dataset.upload = u.id;
    const bar = el('progress', 'uc-chip-bar');
    bar.max = 1;
    const remove = iconButton(
      'uc-icon-btn',
      'unattach',
      'Remove ' + u.name,
      'close',
    );
    chip.append(
      icon('file'),
      el('span', 'uc-chip-name', u.name),
      el('span', 'uc-chip-info'),
      bar,
      remove,
    );
    return chip;
  }

  /**
   * Why a composer's next message takes no further file ('' when it
   * does).  The clip being recorded for it has its place already.
   */
  function full(v, c) {
    const most = v.limits.filesPerMessage;
    const held = c.uploads.length + (v.rec && v.rec.composer === c ? 1 : 0);
    return held < most ? '' : 'A message holds at most ' + most + ' files.';
  }

  /**
   * Attach a file to a composer's next message and start its upload,
   * unless the limits the daemon named forbid it.
   */
  function attach(v, c, blob, name, meta) {
    const limits = v.limits;
    if (!v.ready) {
      notice(c, 'The chat is not open yet.');
      return;
    }
    const refusal = full(v, c);
    if (refusal) {
      notice(c, refusal);
      return;
    }
    if (blob.size > limits.fileBytes) {
      notice(
        c,
        name +
          ' is ' +
          F.size(blob.size) +
          '. The largest file a message can hold is ' +
          F.size(limits.fileBytes) +
          '.',
      );
      return;
    }
    const u = {
      id: newId('u'),
      composer: c,
      blob,
      name,
      mime: (blob.type || 'application/octet-stream').split(';')[0],
      size: blob.size,
      meta,
      seq: 0,
      offset: 0,
      end: 0,
      state: 'preparing',
      file: null,
      error: '',
      timer: 0,
      chip: null,
    };
    u.chip = newChip(u);
    c.uploads.push(u);
    v.uploads.set(u.id, u);
    notice(c, '');
    paintComposer(v, c);
    prepare(v, u);
  }

  /**
   * Attach every file of a list (a pick, a drop, a paste).  Why a
   * file of the list was refused stays said under the composer when
   * a later one of the list is attached.
   */
  function attachAll(v, c, files) {
    let refusal = '';
    for (const file of Array.from(files)) {
      attach(v, c, file, file.name, {});
      refusal = c.noticeEl.textContent || refusal;
    }
    if (refusal) notice(c, refusal);
  }

  /**
   * Fill in what a reader shows of a file before it has its bytes: a
   * picture's size, a text's first lines.  The upload begins when
   * that is known, or after META_DEADLINE_MS for a picture the
   * browser does not finish measuring; it begins without it when the
   * picture cannot be measured or the text cannot be read.
   */
  function prepare(v, u) {
    const kind = kindOf({name: u.name, type: u.mime, meta: u.meta});
    if (kind === 'image' && global.createImageBitmap) {
      u.timer = setTimeout(begin, META_DEADLINE_MS, v, u);
      global.createImageBitmap(u.blob).then(
        bitmap => measured(v, u, bitmap),
        () => begin(v, u),
      );
    } else if (kind === 'text') {
      u.blob
        .slice(0, PREVIEW_BYTES)
        .text()
        .then(
          text => previewed(v, u, text),
          () => begin(v, u),
        );
    } else {
      begin(v, u);
    }
  }

  /**
   * A picture was measured: its size goes into `meta`, unless the
   * upload went out without it meanwhile (every chunk of an upload
   * names the same `meta`).
   */
  function measured(v, u, bitmap) {
    if (u.state === 'preparing') {
      u.meta = Object.assign({}, u.meta, {w: bitmap.width, h: bitmap.height});
    }
    bitmap.close();
    begin(v, u);
  }

  /**
   * The start of a text was read: its first lines go into `meta`,
   * cut down until `meta` fits what the tunnel server stores.
   */
  function previewed(v, u, text) {
    let preview = text.split('\n').slice(0, PREVIEW_LINES).join('\n');
    let meta = Object.assign({}, u.meta, {preview});
    while (preview && encodedLength(meta) > META_BYTES) {
      preview = preview.slice(0, preview.length >> 1);
      meta = Object.assign({}, u.meta, {preview});
    }
    u.meta = meta;
    begin(v, u);
  }

  /**
   * An upload was prepared (once): it waits for its turn, which is at
   * once while fewer than UPLOADS_AT_ONCE files of the page are sent.
   */
  function begin(v, u) {
    if (u.state !== 'preparing') return;
    clearTimeout(u.timer);
    u.state = 'waiting';
    paintChip(u);
    beginWaiting();
  }

  /**
   * Send the first chunk of the uploads that wait, those attached
   * first in a view first, while the daemon takes more files of the
   * page: it refuses the first chunk of a file beyond UPLOADS_AT_ONCE,
   * whichever views of the page the files are attached in.
   */
  function beginWaiting() {
    let room = UPLOADS_AT_ONCE;
    for (const v of live) {
      for (const u of v.uploads.values()) {
        if (u.state === 'uploading') room--;
      }
    }
    for (const v of live) {
      for (const u of v.uploads.values()) {
        if (room <= 0) return;
        if (u.state !== 'waiting') continue;
        room--;
        clearTimeout(u.timer);
        u.state = 'uploading';
        paintChip(u);
        sendChunk(v, u);
      }
    }
  }

  /**
   * The daemon had no room for the first chunk of an upload: a file
   * that was taken off while the daemon sent it on counts there
   * until that has ended.  The upload waits again, and begins once
   * more UPLOAD_RETRY_MS later, or when another one ends before.
   */
  function waitAgain(u) {
    u.state = 'waiting';
    paintChip(u);
    u.timer = setTimeout(beginWaiting, UPLOAD_RETRY_MS);
  }

  /** Read the next chunk of an upload and send it. */
  function sendChunk(v, u) {
    const id = u.id;
    u.end = Math.min(u.size, u.offset + CHUNK_BYTES);
    u.blob
      .slice(u.offset, u.end)
      .arrayBuffer()
      .then(
        buffer => chunkRead(v, u, id, buffer),
        () => chunkUnread(v, u, id),
      );
  }

  /**
   * A chunk could not be read: the upload fails, and the daemon drops
   * the chunks it has of it (it has none before the first).  Nothing
   * happens when the upload was taken off or started over meanwhile.
   */
  function chunkUnread(v, u, id) {
    if (u.id !== id || u.state !== 'uploading') return;
    if (u.seq) v.send({type: 'userChatUploadCancel', uploadId: id});
    uploadFailed(v, u, 'The file could not be read.');
  }

  /**
   * A chunk was read: send it, unless the upload was taken off or
   * started over (under another id) meanwhile.
   */
  function chunkRead(v, u, id, buffer) {
    if (u.id !== id || u.state !== 'uploading') return;
    v.send({
      type: 'userChatUpload',
      conversation: v.conversation,
      uploadId: u.id,
      name: u.name,
      mime: u.mime,
      size: u.size,
      meta: u.meta,
      seq: u.seq,
      data: base64(buffer),
      last: u.end >= u.size,
    });
  }

  /**
   * userChatUploadAck: the daemon has the chunk; the next one goes
   * out only now, so a slow link is never sent more than it took.
   */
  function onUploadAck(v, ev) {
    const u = v.uploads.get(ev.uploadId);
    if (!u || u.state !== 'uploading' || ev.seq !== u.seq) return;
    u.offset = u.end;
    u.seq++;
    paintChip(u);
    if (u.offset < u.size) sendChunk(v, u);
  }

  /**
   * userChatUploaded: the file is on the server.  Its bytes are here
   * already, so showing it in the sent message downloads nothing.
   */
  function onUploaded(v, ev) {
    const u = v.uploads.get(ev.uploadId);
    if (!u || u.state !== 'uploading') return;
    u.state = 'done';
    u.file = normalFile(ev.file);
    const entry = entryOf(v, u.file);
    entry.state = 'ready';
    entry.blob = u.blob;
    paintChip(u);
    paintComposer(v, u.composer);
    beginWaiting();
  }

  /** An upload failed: its chip says why until it is taken off. */
  function uploadFailed(v, u, text) {
    if (!u || u.state === 'done') return;
    clearTimeout(u.timer);
    u.state = 'failed';
    u.error = text;
    paintChip(u);
    paintComposer(v, u.composer);
    beginWaiting();
  }

  /** Take an upload off its composer; the daemon drops what it has. */
  function removeUpload(v, u) {
    if (u.state === 'preparing' || u.state === 'uploading') {
      v.send({type: 'userChatUploadCancel', uploadId: u.id});
    }
    clearTimeout(u.timer);
    u.state = 'cancelled';
    v.uploads.delete(u.id);
    u.composer.uploads.splice(u.composer.uploads.indexOf(u), 1);
    paintComposer(v, u.composer);
    beginWaiting();
  }

  /**
   * The connection was lost: every upload under way starts over
   * under a new id (the daemon may or may not have kept the old one,
   * which is cancelled).
   */
  function restartUploads(v) {
    for (const u of Array.from(v.uploads.values())) {
      if (u.state !== 'uploading') continue;
      v.send({type: 'userChatUploadCancel', uploadId: u.id});
      v.uploads.delete(u.id);
      u.id = newId('u');
      u.chip.dataset.upload = u.id;
      v.uploads.set(u.id, u);
      u.seq = 0;
      u.offset = 0;
      paintChip(u);
      sendChunk(v, u);
    }
  }

  // ---- Recording a clip ----------------------------------------------------

  const CLIP_NAMES = {
    audio: 'Audio clip',
    video: 'Video clip',
    screen: 'Screen recording',
  };
  // What a recording is taken to be when the recorder names no type.
  const CLIP_TYPES = {
    audio: 'audio/webm',
    video: 'video/webm',
    screen: 'video/webm',
  };
  // The types asked of the recorder, the first one it can write: the
  // page plays all of them (INLINE).  Left to itself a browser may
  // write one the page does not play (Chrome: Matroska).
  const CLIP_FORMATS = {
    audio: ['audio/webm', 'audio/mp4', 'audio/ogg'],
    video: ['video/webm', 'video/mp4'],
    screen: ['video/webm', 'video/mp4'],
  };
  // The most bits a second of a clip takes: what browsers record a
  // sound and a film with sound at when they are not told.
  const CLIP_BITS = {audio: 128000, video: 2628000, screen: 2628000};
  const CLIP_EXTENSIONS = new Map([
    ['audio/webm', 'webm'],
    ['video/webm', 'webm'],
    ['audio/mp4', 'm4a'],
    ['video/mp4', 'mp4'],
    ['audio/ogg', 'ogg'],
    ['video/x-matroska', 'mkv'],
  ]);
  const RECORD_ERRORS = new Map([
    ['NotAllowedError', 'The browser did not allow the recording.'],
    ['NotFoundError', 'No microphone or camera was found.'],
  ]);

  /** Stop every track of a stream: the microphone light goes out. */
  function stopTracks(stream) {
    for (const track of stream.getTracks()) track.stop();
  }

  /**
   * What the recording bar holds while the browser is asked for the
   * microphone (`waiting`) and while it records (`recording`): what
   * is recorded, the time, a look at what a film takes, the ways out.
   */
  function recordingNodes(rec, state) {
    const recording = state === 'recording';
    const label = recording ? CLIP_NAMES[rec.kind] : 'Waiting for permission…';
    const time = el('span', 'uc-rec-time');
    time.setAttribute('role', 'timer');
    const nodes = [el('span', 'uc-rec-label', label), time];
    if (recording && rec.kind !== 'audio') {
      const video = el('video', 'uc-rec-preview');
      video.muted = true;
      video.autoplay = true;
      video.setAttribute('playsinline', '');
      video.srcObject = rec.stream;
      nodes.push(video);
    }
    nodes.push(
      textButton('uc-btn', 'recCancel', 'Cancel'),
      textButton('uc-btn uc-btn-primary', 'recDone', 'Done'),
    );
    return nodes;
  }

  /**
   * Show the recording bar of a composer as the recording is now.
   * The bar is made again when it changes between nothing, waiting
   * and recording; the focus stays on the button that had it, or
   * goes to the text box when the bar is gone.
   */
  function paintRecording(v, c) {
    const rec = v.rec;
    const bar = c.recEl;
    let state = '';
    if (rec && rec.composer === c) {
      state = rec.recorder ? 'recording' : 'waiting';
    }
    bar.hidden = !state;
    if (bar.dataset.state !== state) {
      const active = doc.activeElement;
      const act = bar.contains(active) && active.dataset.act;
      bar.dataset.state = state;
      bar.replaceChildren(...(state ? recordingNodes(rec, state) : []));
      if (act) {
        (bar.querySelector('[data-act="' + act + '"]') || c.input).focus();
      }
    }
    if (!state) return;
    bar.children[1].textContent =
      F.duration(rec.seconds) + ' / ' + F.duration(CLIP_SECONDS);
  }

  /**
   * Start recording a clip of `kind` (audio, video or screen) for a
   * composer's next message, unless that message is full: a clip is
   * never refused once it is made.
   */
  function record(v, c, kind) {
    const devices = navigator.mediaDevices;
    const refusal = full(v, c);
    notice(c, refusal);
    if (refusal) return;
    const rec = {
      kind,
      composer: c,
      stream: null,
      recorder: null,
      parts: [],
      bytes: 0,
      cut: false,
      startedAt: 0,
      seconds: 0,
      timer: 0,
      keep: true,
    };
    v.rec = rec;
    paintComposers(v);
    const asked =
      kind === 'screen'
        ? devices.getDisplayMedia({video: true, audio: true})
        : devices.getUserMedia({audio: true, video: kind === 'video'});
    asked.then(
      stream => recordingStarted(v, rec, stream),
      err => recordingRefused(v, rec, err),
    );
  }

  /**
   * What the recorder of a clip is asked for: a type the page plays,
   * when the browser can write one, and a bit rate at which
   * CLIP_SECONDS fit into a file a message can hold (a tenth of the
   * file is left for a recorder that overshoots).
   */
  function recorderOptions(v, kind) {
    const fits = Math.floor((v.limits.fileBytes * 72) / (10 * CLIP_SECONDS));
    const options = {bitsPerSecond: Math.min(CLIP_BITS[kind], fits)};
    const type = CLIP_FORMATS[kind].find(t =>
      global.MediaRecorder.isTypeSupported(t),
    );
    if (type) options.mimeType = type;
    return options;
  }

  /** The browser gave a stream: record it, unless nobody waits for it. */
  function recordingStarted(v, rec, stream) {
    if (v.rec !== rec) {
      stopTracks(stream);
      return;
    }
    rec.stream = stream;
    // A recorder that cannot record the stream says so when it is
    // made or when it is started.
    try {
      rec.recorder = new global.MediaRecorder(
        stream,
        recorderOptions(v, rec.kind),
      );
      rec.recorder.start(1000);
    } catch (err) {
      stopTracks(stream);
      recordingRefused(v, rec, err);
      return;
    }
    rec.recorder.addEventListener('dataavailable', ev =>
      recordingSliced(v, rec, ev.data),
    );
    rec.recorder.addEventListener('stop', () => recordingStopped(v, rec));
    for (const track of stream.getTracks()) {
      track.addEventListener('ended', () => stopRecording(v, true));
    }
    rec.startedAt = Date.now();
    rec.timer = setInterval(recordingTick, 500, v, rec);
    paintRecording(v, rec.composer);
  }

  /**
   * A slice of the recording.  The clip must fit into a message: the
   * first slice that would make it larger than a file may be ends the
   * recording, and that slice and what follows it are left out.
   */
  function recordingSliced(v, rec, data) {
    if (rec.cut || !data.size) return;
    if (rec.bytes + data.size <= v.limits.fileBytes) {
      rec.bytes += data.size;
      rec.parts.push(data);
      return;
    }
    rec.cut = true;
    if (rec.recorder.state !== 'inactive') rec.recorder.stop();
  }

  /** The browser gave no stream, or cannot record it: say why. */
  function recordingRefused(v, rec, err) {
    if (v.rec !== rec) return;
    v.rec = null;
    paintComposers(v);
    notice(
      rec.composer,
      RECORD_ERRORS.get(err.name) || 'The recording could not start.',
    );
  }

  /** Twice a second while recording: the time, and the limit. */
  function recordingTick(v, rec) {
    rec.seconds = Math.floor((Date.now() - rec.startedAt) / 1000);
    paintRecording(v, rec.composer);
    if (rec.seconds >= CLIP_SECONDS) stopRecording(v, true);
  }

  /**
   * End the recording under way; `keep` it as an attachment or not.
   * A recorder that is stopping already (it was told to, or its
   * tracks ended) still has the rest of the recording to hand over:
   * the recording ends when it says that it stopped.
   */
  function stopRecording(v, keep) {
    const rec = v.rec;
    if (!rec) return;
    rec.keep = keep;
    clearInterval(rec.timer);
    if (!rec.recorder) recordingStopped(v, rec);
    else if (rec.recorder.state !== 'inactive') rec.recorder.stop();
  }

  /**
   * The recorder stopped: the clip becomes a file of the next message,
   * now or, when the chat cannot be used at the moment, as soon as it
   * is open again (onOpened).
   */
  function recordingStopped(v, rec) {
    if (v.rec !== rec) return;
    v.rec = null;
    clearInterval(rec.timer);
    if (rec.stream) stopTracks(rec.stream);
    paintComposers(v);
    if (!rec.keep || !rec.parts.length) return;
    const type = rec.recorder.mimeType.split(';')[0] || CLIP_TYPES[rec.kind];
    v.clip = {
      composer: rec.composer,
      blob: new Blob(rec.parts, {type}),
      name: CLIP_NAMES[rec.kind] + '.' + (CLIP_EXTENSIONS.get(type) || 'webm'),
      meta: {clip: rec.kind, duration: rec.seconds},
      cut: rec.cut,
    };
    if (v.ready) attachClip(v);
    else notice(rec.composer, 'The clip is attached when the chat is open.');
  }

  /** Attach the clip that was recorded last (once). */
  function attachClip(v) {
    const clip = v.clip;
    v.clip = null;
    if (!clip) return;
    attach(v, clip.composer, clip.blob, clip.name, clip.meta);
    if (!clip.cut) return;
    notice(
      clip.composer,
      'The recording ended at ' +
        F.size(v.limits.fileBytes) +
        ', the largest file a message can hold.',
    );
  }

  // ---- Pop-ups: the emoji picker, a menu, a dialog, a picture in full ----

  // How near a pop-up comes to the control that opened it, and to the
  // edge of the view.
  const POPUP_GAP_PX = 4;
  const POPUP_EDGE_PX = 8;
  // The most emoji a search of the picker shows.
  const PICKER_RESULTS = 64;
  // How far each arrow key moves in the picker's grid.
  const PICKER_STEPS = {
    ArrowLeft: -1,
    ArrowRight: 1,
    ArrowUp: -PICKER_COLUMNS,
    ArrowDown: PICKER_COLUMNS,
  };

  /**
   * Put a pop-up by the control that opened it: over it when there is
   * room, under it otherwise, and inside the view either way.  The
   * stylesheet reads the two numbers; on a narrow view it ignores
   * those of the emoji picker and shows it as a sheet at the bottom.
   */
  function place(v, box, opener) {
    const host = v.el.getBoundingClientRect();
    const by = opener.getBoundingClientRect();
    const over = by.top - host.top - box.offsetHeight - POPUP_GAP_PX;
    const under = Math.min(
      by.bottom - host.top + POPUP_GAP_PX,
      host.height - box.offsetHeight - POPUP_EDGE_PX,
    );
    const left = Math.min(
      by.left - host.left,
      host.width - box.offsetWidth - POPUP_EDGE_PX,
    );
    const top = over >= POPUP_EDGE_PX ? over : under;
    box.style.setProperty('--uc-left', Math.max(POPUP_EDGE_PX, left) + 'px');
    box.style.setProperty('--uc-top', Math.max(POPUP_EDGE_PX, top) + 'px');
  }

  /**
   * Close the open pop-up, if any; `refocus` what opened it.  When
   * that does not take the focus (it has left the view, or the
   * stylesheet does not show it: a button that a narrow bar leaves
   * to its menu), the pop-up's fallback gets it, and after that the
   * conversation's text box.  The button of a menu no longer says
   * that its menu is open.
   */
  function closePopup(v, refocus) {
    const popup = v.popup;
    if (!popup) return;
    v.popup = null;
    popup.el.remove();
    popup.opener.removeAttribute('aria-expanded');
    if (!refocus) return;
    for (const node of [popup.opener, popup.fallback, v.main.composer.input]) {
      node.focus();
      if (doc.activeElement === node) return;
    }
  }

  /**
   * Show a pop-up, in place of the one that is open.  `popup.el` goes
   * into the view; a press outside `popup.box` closes it; when it
   * closes, the focus goes back to `popup.opener`, or to
   * `popup.fallback` when the opener does not take it, or to the
   * conversation's text box when neither does.  The box takes the focus
   * of a press on what is not a control of it (its text), so that
   * the keys stay with the pop-up.
   */
  function openPopup(v, popup) {
    closePopup(v, false);
    v.popup = popup;
    popup.box.tabIndex = -1;
    v.el.appendChild(popup.el);
  }

  /** One emoji of the picker; the Tab key passes it by (setStop). */
  function pickerCell(emoji) {
    const cell = el('button', 'uc-picker-cell', emoji.char);
    cell.type = 'button';
    cell.tabIndex = -1;
    cell.dataset.act = 'choose';
    cell.dataset.char = emoji.char;
    cell.title = ':' + emoji.name + ':';
    cell.setAttribute('aria-label', emoji.name.replace(/_/g, ' '));
    return cell;
  }

  /**
   * Make `cell` the one emoji of the picker that the Tab key stops
   * at (none when no emoji is shown): the grid is a single stop of
   * that key, and the arrow keys move within it.
   */
  function setStop(picker, cell) {
    if (picker.stop) picker.stop.tabIndex = -1;
    picker.stop = cell;
    if (cell) cell.tabIndex = 0;
  }

  /**
   * Say which category the top of the picker's grid shows: its tab
   * is the pressed one.  That is the last category whose title is at
   * the top or over it; none while a search is shown.  The pixel
   * under the top counts as the top: a browser may put the grid a
   * part of a pixel short of where a tab sent it.
   */
  function markCategory(picker) {
    const top = picker.grid.scrollTop + 1;
    const titles = picker.grid.querySelectorAll('.uc-picker-title');
    const over = Array.from(titles).filter(title => title.offsetTop <= top);
    const at = picker.query ? -1 : over.length - 1;
    for (const tab of picker.tabs.children) {
      const pressed = Number(tab.dataset.index) === at;
      tab.setAttribute('aria-pressed', String(pressed));
    }
  }

  /**
   * Show the emoji `query` finds in the picker; all of them for ''.
   * The Tab key stops at the first one shown.
   */
  function fillPicker(picker, query) {
    if (picker.query === query) return;
    picker.query = query;
    const sections = query
      ? [{name: 'Results', emoji: E.search(query, PICKER_RESULTS)}]
      : E.categories();
    const nodes = [];
    for (const section of sections.filter(s => s.emoji.length)) {
      const cells = el('div', 'uc-picker-cells');
      cells.append(...section.emoji.map(pickerCell));
      nodes.push(el('div', 'uc-picker-title', section.name), cells);
    }
    if (!nodes.length) {
      nodes.push(el('div', 'uc-picker-none', 'No emoji is called that.'));
    }
    picker.grid.replaceChildren(...nodes);
    setStop(picker, picker.grid.querySelector('.uc-picker-cell'));
    markCategory(picker);
  }

  /** The emoji picker of a view, made at its first use. */
  function pickerOf(v) {
    if (v.picker) return v.picker;
    const box = el('div', 'uc-picker');
    box.setAttribute('role', 'dialog');
    box.setAttribute('aria-label', 'Emoji');
    const search = el('input', 'uc-picker-search');
    search.type = 'search';
    search.placeholder = 'Search emoji';
    search.setAttribute('aria-label', 'Search emoji');
    const tabs = el('div', 'uc-picker-tabs');
    E.categories().forEach((category, n) => {
      const tab = el('button', 'uc-picker-tab', category.emoji[0].char);
      tab.type = 'button';
      tab.dataset.act = 'category';
      tab.dataset.index = String(n);
      tab.title = category.name;
      tab.setAttribute('aria-label', category.name);
      tabs.appendChild(tab);
    });
    const grid = el('div', 'uc-picker-grid');
    box.append(search, tabs, grid);
    v.picker = {el: box, box, search, tabs, grid, query: null};
    return v.picker;
  }

  /**
   * Open the emoji picker by `opener`.  The emoji picked becomes a
   * reaction to the message of id `message` or, when `composer` is
   * given, text of that composer.
   */
  function openPicker(v, opener, fallback, message, composer) {
    const picker = pickerOf(v);
    Object.assign(picker, {opener, fallback, message, composer});
    picker.search.value = '';
    fillPicker(picker, '');
    setStop(picker, picker.grid.querySelector('.uc-picker-cell'));
    openPopup(v, picker);
    place(v, picker.box, opener);
    picker.grid.scrollTop = 0;
    markCategory(picker);
    picker.search.focus();
  }

  /**
   * Open the menu of a message's bar by its More button, which says
   * that it is open: an item for each button that the bar of `row`
   * leaves to the menu, called what that button is called.  The row
   * is kept and not its buttons, which are made again whenever the
   * message is painted.
   */
  function openMenu(v, opener, row) {
    const box = el('div', 'uc-menu');
    box.setAttribute('role', 'menu');
    box.setAttribute('aria-label', opener.title);
    for (const button of row.querySelectorAll('.uc-bar-rest')) {
      const item = textButton('uc-menu-item', 'item', button.title);
      item.setAttribute('role', 'menuitem');
      item.dataset.item = button.dataset.act;
      box.appendChild(item);
    }
    openPopup(v, {el: box, box, opener, fallback: row});
    opener.setAttribute('aria-expanded', 'true');
    place(v, box, opener);
    box.firstChild.focus();
  }

  /**
   * Open a dialog over the view: its name, what `body` holds, Cancel
   * and a button called `ok` that calls `popup.confirm(v, popup)`.
   * `popup` brings `opener`, `fallback`, `confirm` and whatever
   * `confirm` needs.
   */
  function openDialog(v, popup, title, body, ok, okClass) {
    const back = el('div', 'uc-backdrop');
    const box = el('div', 'uc-dialog');
    const name = el('h2', 'uc-dialog-title', title);
    name.id = v.id + '-dialog';
    box.setAttribute('role', 'dialog');
    box.setAttribute('aria-modal', 'true');
    box.setAttribute('aria-labelledby', name.id);
    const buttons = el('div', 'uc-dialog-buttons');
    buttons.append(
      textButton('uc-btn', 'popupClose', 'Cancel'),
      textButton('uc-btn ' + okClass, 'confirm', ok),
    );
    box.append(name, ...body, buttons);
    back.appendChild(box);
    openPopup(v, Object.assign(popup, {el: back, box}));
  }

  /** A named field of a dialog. */
  function field(name, control) {
    const label = el('label', 'uc-field');
    label.append(el('span', 'uc-field-name', name), control);
    return label;
  }

  /**
   * The snippet dialog was confirmed: its text becomes a file of the
   * composer's next message, named after its title and language.
   * When the composer does not take the file (the message is full,
   * the chat is not open), the dialog stays, with the text, and says
   * what the composer says.
   */
  function addSnippet(v, popup) {
    const c = popup.composer;
    const held = c.uploads.length;
    const text = popup.text.value;
    if (!text.trim()) {
      popup.error.textContent = 'Type or paste the text of the snippet.';
      popup.error.hidden = false;
      popup.text.focus();
      return;
    }
    const language = F.languages().find(l => l.id === popup.language.value);
    const title = popup.title.value.trim();
    const base = (title || 'snippet').replace(/[\\/]/g, '-');
    const ext = '.' + language.ext;
    attach(
      v,
      c,
      new Blob([text], {type: 'text/plain'}),
      base.toLowerCase().endsWith(ext) ? base : base + ext,
      {snippet: {title, language: language.id}},
    );
    if (c.uploads.length > held) {
      closePopup(v, true);
      return;
    }
    popup.error.textContent = c.noticeEl.textContent;
    popup.error.hidden = false;
  }

  /** Open the dialog that makes a snippet for a composer's next message. */
  function openSnippet(v, c, opener) {
    const title = el('input', 'uc-field-input');
    title.type = 'text';
    title.maxLength = 120;
    const language = el('select', 'uc-field-input');
    for (const l of F.languages()) {
      const option = el('option', '', l.label);
      option.value = l.id;
      language.appendChild(option);
    }
    const text = el('textarea', 'uc-field-input uc-field-text');
    text.rows = 10;
    text.setAttribute('spellcheck', 'false');
    const error = el('div', 'uc-dialog-error');
    error.setAttribute('role', 'alert');
    error.hidden = true;
    openDialog(
      v,
      {
        opener,
        fallback: c.input,
        confirm: addSnippet,
        composer: c,
        title,
        language,
        text,
        error,
      },
      'Create a snippet',
      [
        field('Title (optional)', title),
        field('Language', language),
        field('Text', text),
        error,
      ],
      'Add to the message',
      'uc-btn-primary',
    );
    title.focus();
  }

  /** The message of an id as a pane shows it now, if one does. */
  function findMessage(v, id) {
    const m = v.known.get(id);
    return m && (shows(v.main, m) || shows(v.thread, m))
      ? v.changed.get(id) || m
      : undefined;
  }

  /** The deletion was confirmed: the message becomes a tombstone. */
  function deleteMessage(v, popup) {
    const m = findMessage(v, popup.message);
    closePopup(v, true);
    if (!m || m.deleted) return;
    change(v, m, {
      deleted: Date.now(),
      text: '',
      files: [],
      reactions: [],
      previews: [],
    });
    v.send({
      type: 'userChatDelete',
      conversation: v.conversation,
      message: m.id,
    });
  }

  /** Ask before deleting message `m`; Cancel has the focus. */
  function askDelete(v, m, opener, fallback) {
    openDialog(
      v,
      {opener, fallback, confirm: deleteMessage, message: m.id},
      'Delete this message?',
      [el('p', 'uc-dialog-text', v.words.deleted)],
      'Delete',
      'uc-btn-danger',
    );
    v.popup.box.querySelector('button').focus();
  }

  /** Show an image file in full, over the view. */
  function openLightbox(v, entry, node) {
    const name = entry.file.name;
    const back = el('div', 'uc-backdrop uc-lightbox');
    const box = el('div', 'uc-lightbox-box');
    box.setAttribute('role', 'dialog');
    box.setAttribute('aria-modal', 'true');
    box.setAttribute('aria-label', name);
    const img = el('img', 'uc-lightbox-image');
    img.alt = name;
    img.src = urlOf(v, entry);
    const bar = el('div', 'uc-lightbox-bar');
    const close = iconButton('uc-icon-btn', 'popupClose', 'Close', 'close');
    bar.append(
      el('span', 'uc-file-name', name),
      iconButton('uc-icon-btn', 'popupSave', 'Download ' + name, 'download'),
      close,
    );
    box.append(bar, img);
    back.appendChild(box);
    openPopup(v, {
      el: back,
      box,
      opener: node,
      fallback: v.main.composer.input,
      entry,
    });
    close.focus();
  }

  // ---- The composer ------------------------------------------------------

  // How the key that goes with a shortcut is written here.
  const MOD_KEY = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl+';

  // The formatting buttons: [what it does, its name, its key after
  // Ctrl or ⌘, the letter it shows ('' for a drawing of ICONS)].
  const FORMATS = [
    ['bold', 'Bold', 'B', 'B'],
    ['italic', 'Italic', 'I', 'I'],
    ['underline', 'Underline', 'U', 'U'],
    ['strike', 'Strikethrough', 'Shift+X', 'S'],
    ['link', 'Link', 'Shift+U', ''],
    ['number', 'Numbered list', 'Shift+7', ''],
    ['bullet', 'Bulleted list', 'Shift+8', ''],
    ['quote', 'Quote', 'Shift+9', ''],
    ['code', 'Code', 'Shift+C', ''],
    ['codeblock', 'Code block', 'Alt+Shift+C', ''],
  ];
  // The key of each, as comboOf names it -> what it does.
  const FORMAT_KEYS = new Map(FORMATS.map(f => [f[2].toLowerCase(), f[0]]));
  // What the formats that go around the selection put before and
  // after it; the others are a link and the kinds of line.
  const WRAPS = {
    bold: ['*', '*'],
    italic: ['_', '_'],
    underline: ['__', '__'],
    strike: ['~', '~'],
    code: ['`', '`'],
    codeblock: ['```\n', '\n```'],
  };
  // The buttons that record: [what, the button's name, its drawing].
  const RECORDERS = [
    ['audio', 'Record an audio clip', 'mic'],
    ['video', 'Record a video clip', 'video'],
    ['screen', 'Record the screen', 'screen'],
  ];
  // The keys after which the caret of a text box may be elsewhere.
  const CARET_KEYS = new Set([
    'ArrowLeft',
    'ArrowRight',
    'ArrowUp',
    'ArrowDown',
    'Home',
    'End',
  ]);
  // What a key does to the message whose row has the focus: the act
  // of the button of its bar that is pressed.
  const ROW_KEYS = {
    r: 'pick',
    t: 'thread',
    q: 'quote',
    c: 'copy',
    u: 'unread',
    e: 'edit',
    Delete: 'delete',
    Backspace: 'delete',
  };

  /** Whether this browser can record a clip of `kind`. */
  function canRecord(kind) {
    const devices = navigator.mediaDevices;
    if (!global.MediaRecorder || !devices) return false;
    return kind !== 'screen' || Boolean(devices.getDisplayMedia);
  }

  /** The composer of a pane: the text box and everything around it. */
  function newComposer(v, pane, name, label) {
    const c = {
      id: v.id + '-' + name,
      pane,
      el: el('div', 'uc-composer'),
      editEl: el('div', 'uc-edit-bar'),
      input: el('textarea', 'uc-input'),
      suggestEl: el('div', 'uc-suggest'),
      chipsEl: el('div', 'uc-chips'),
      recEl: el('div', 'uc-rec'),
      noticeEl: el('div', 'uc-notice'),
      fileEl: el('input', 'uc-file-input'),
      sendEl: iconButton('uc-icon-btn uc-send', 'send', 'Send', 'send'),
      addEls: [
        iconButton('uc-icon-btn', 'attach', 'Attach files', 'attach'),
        iconButton('uc-icon-btn', 'snippet', 'Create a snippet', 'snippet'),
      ],
      uploads: [],
      editing: null,
      draft: '',
      suggest: null,
    };
    c.editEl.append(
      el('span', 'uc-edit-label', 'Editing a message'),
      textButton('uc-btn', 'editCancel', 'Cancel'),
    );
    c.editEl.hidden = true;
    const formats = el('div', 'uc-toolbar');
    formats.setAttribute('role', 'toolbar');
    formats.setAttribute('aria-label', 'Formatting');
    for (const [id, text, keys, letter] of FORMATS) {
      const b = letter
        ? textButton('uc-icon-btn uc-letter uc-letter-' + id, 'format', letter)
        : iconButton('uc-icon-btn', 'format', text, id);
      b.dataset.format = id;
      b.dataset.focus = 'format-' + id;
      b.title = text + ' (' + MOD_KEY + keys + ')';
      b.setAttribute('aria-label', text);
      formats.appendChild(b);
    }
    c.input.rows = 1;
    c.input.placeholder = label;
    c.input.setAttribute('aria-label', label);
    c.input.setAttribute('aria-controls', c.id + '-suggest');
    c.suggestEl.id = c.id + '-suggest';
    c.suggestEl.setAttribute('role', 'listbox');
    c.suggestEl.setAttribute('aria-label', 'Suggestions');
    c.suggestEl.hidden = true;
    c.chipsEl.hidden = true;
    c.recEl.hidden = true;
    c.recEl.dataset.state = '';
    c.noticeEl.setAttribute('role', 'alert');
    c.noticeEl.hidden = true;
    c.fileEl.type = 'file';
    c.fileEl.multiple = true;
    c.fileEl.hidden = true;
    for (const [kind, text, drawing] of RECORDERS.filter(r =>
      canRecord(r[0]),
    )) {
      const b = iconButton('uc-icon-btn', 'record', text, drawing);
      b.dataset.kind = kind;
      b.dataset.focus = 'record-' + kind;
      c.addEls.push(b);
    }
    const actions = el('div', 'uc-actions');
    actions.append(
      c.addEls[0],
      iconButton('uc-icon-btn', 'emoji', 'Emoji', 'emoji'),
      iconButton('uc-icon-btn', 'mention', 'Mention someone', 'mention'),
      ...c.addEls.slice(1),
      c.sendEl,
    );
    const box = el('div', 'uc-box');
    box.append(c.editEl, formats, c.input, c.chipsEl, c.recEl, actions);
    c.el.append(c.suggestEl, box, c.noticeEl, c.fileEl);
    return c;
  }

  /** Say something under a composer's text box; '' takes it away. */
  function notice(c, text) {
    c.noticeEl.textContent = text;
    c.noticeEl.hidden = !text;
  }

  /** Say something in passing: shown for a moment, and read out. */
  function say(v, text) {
    v.sayEl.replaceChildren(el('span', 'uc-toast', text));
  }

  /** Make a text box as tall as its text, up to MAX_INPUT_PX. */
  function grow(c) {
    c.input.style.height = 'auto';
    c.input.style.height = Math.min(c.input.scrollHeight, MAX_INPUT_PX) + 'px';
  }

  /** Whether a composer's Send would send, or save, something now. */
  function sendable(v, c) {
    if (!v.ready) return false;
    if (c.editing) return true;
    const some = c.uploads.length > 0 || c.input.value.trim() !== '';
    return some && c.uploads.every(u => u.state === 'done');
  }

  /** A composer's Send button: what it does now, and whether it can. */
  function paintSend(v, c) {
    const label = c.editing ? 'Save the changes' : 'Send';
    c.sendEl.disabled = !sendable(v, c);
    c.sendEl.title = label;
    c.sendEl.setAttribute('aria-label', label);
  }

  /**
   * Show a composer as it is now: its files, the recording, the edit
   * under way, and which of its buttons can be pressed.
   */
  function paintComposer(v, c) {
    const editing = Boolean(c.editing);
    const busy = editing || !v.ready || Boolean(v.rec);
    for (const u of c.uploads) paintChip(u);
    sync(
      c.chipsEl,
      c.uploads.map(u => u.chip),
    );
    c.chipsEl.hidden = editing || !c.uploads.length;
    c.editEl.hidden = !editing;
    paintRecording(v, c);
    for (const b of c.addEls) b.disabled = busy;
    paintSend(v, c);
  }

  /** Show both composers as they are now. */
  function paintComposers(v) {
    paintComposer(v, v.main.composer);
    paintComposer(v, v.thread.composer);
  }

  /** The text and the selection of a composer's text box. */
  function editOf(c) {
    return {
      value: c.input.value,
      start: c.input.selectionStart,
      end: c.input.selectionEnd,
    };
  }

  /**
   * Put a text and a selection into a composer's text box.  What was
   * suggested for the text as it was is not for this one.
   */
  function applyEdit(v, c, edit) {
    closeSuggest(c);
    c.input.value = edit.value;
    c.input.setSelectionRange(edit.start, edit.end);
    c.input.focus();
    grow(c);
    paintSend(v, c);
  }

  /** Put `text` in place of characters `start` to `end` of a text box. */
  function replaceText(v, c, text, start, end) {
    c.input.setRangeText(text, start, end, 'end');
    c.input.focus();
    grow(c);
    paintSend(v, c);
  }

  /** The edit a formatting button or key makes. */
  function formatted(id, edit) {
    const around = WRAPS[id];
    if (around) return F.wrap(edit, around[0], around[1]);
    return id === 'link' ? F.link(edit) : F.prefixLines(edit, id);
  }

  /**
   * The name of a shortcut's key as FORMATS writes it, in lower case
   * and without the Ctrl: `shift+x`, `alt+shift+c`, `shift+7`.  A
   * digit, and a letter pressed with Alt (which types something else
   * on a Mac), is named by its place on the keyboard.
   */
  function comboOf(ev) {
    const placed = /^(?:Digit|Key)(.)$/.exec(ev.code);
    const byPlace = placed && (ev.altKey || ev.code.startsWith('Digit'));
    return (
      (ev.altKey ? 'alt+' : '') +
      (ev.shiftKey ? 'shift+' : '') +
      (byPlace ? placed[1] : ev.key).toLowerCase()
    );
  }

  // ---- Suggestions: emoji after a colon, members after an @ ---------------

  /** Take the list of suggestions of a composer away. */
  function closeSuggest(c) {
    c.suggest = null;
    c.suggestEl.hidden = true;
    c.suggestEl.replaceChildren();
    c.input.removeAttribute('aria-activedescendant');
  }

  /** One suggestion of the list. */
  function optionNode(c, item, n) {
    const node = el('div', 'uc-option');
    node.id = c.id + '-option' + n;
    node.setAttribute('role', 'option');
    node.setAttribute('aria-selected', String(n === c.suggest.active));
    node.dataset.act = 'suggest';
    node.dataset.index = String(n);
    node.append(
      el('span', 'uc-option-glyph', item.glyph),
      el('span', 'uc-option-label', item.label),
      el('span', 'uc-option-about', item.about),
    );
    return node;
  }

  /** Show the suggestions of a composer, the active one marked. */
  function paintSuggest(c) {
    const s = c.suggest;
    c.suggestEl.hidden = false;
    c.suggestEl.replaceChildren(
      ...s.items.map((item, n) => optionNode(c, item, n)),
    );
    c.input.setAttribute('aria-activedescendant', c.id + '-option' + s.active);
  }

  /**
   * Whom an `@` followed by `query` can name: the members, the peer
   * first, by the name before the `@` of their address when no other
   * member has the same, and the two words for everybody.
   */
  function mentionChoices(v, query) {
    const people = v.members
      .filter(address => address !== v.me)
      .concat(v.me)
      .map(address => {
        const short = F.name(address);
        const alone = v.members.every(
          a => a === address || F.name(a) !== short,
        );
        return {
          name: alone ? short : address,
          about: address,
          keys: [short, address],
        };
      });
    const words = [
      {name: 'here', about: 'Everyone who is online', keys: ['here']},
      {
        name: 'channel',
        about: 'Everyone in this conversation',
        keys: ['channel'],
      },
    ];
    return people
      .concat(words)
      .filter(who => who.keys.some(key => key.toLowerCase().startsWith(query)))
      .map(who => ({
        glyph: '',
        label: '@' + who.name,
        about: who.about,
        insert: '@' + who.name + ' ',
      }));
  }

  /** The emoji a colon followed by `query` can become. */
  function emojiChoices(query) {
    return E.search(query, SUGGESTIONS).map(emoji => ({
      glyph: emoji.char,
      label: ':' + emoji.name + ':',
      about: '',
      insert: ':' + emoji.name + ': ',
    }));
  }

  /**
   * Suggest how to finish what is typed before the caret of a
   * composer: `:ta` gives emoji (from two letters on), `@k` the
   * members, by name or by address (`@k@y`).  The suggestion that was
   * marked stays marked while the same is being finished.
   */
  function suggest(v, c) {
    const caret = c.input.selectionStart;
    const typed = /(?:^|\s)([:@])([\w.+@-]*)$/.exec(
      c.input.value.slice(Math.max(0, caret - 80), caret),
    );
    const query = typed ? typed[2].toLowerCase() : '';
    let items = [];
    if (typed && typed[1] === '@') items = mentionChoices(v, query);
    else if (query.length > 1) items = emojiChoices(query);
    if (!items.length) {
      closeSuggest(c);
      return;
    }
    const start = caret - query.length - 1;
    const was = c.suggest;
    const same = was && was.start === start && was.query === query;
    c.suggest = {start, query, items, active: same ? was.active : 0};
    paintSuggest(c);
  }

  /**
   * Put suggestion `n` in place of what was typed of it: the `:` or
   * `@` and the letters after it, wherever the caret is by now (a
   * selection made with the keyboard or a touch moves it unheard).
   */
  function pickSuggestion(v, c, n) {
    const s = c.suggest;
    const end = s.start + s.query.length + 1;
    closeSuggest(c);
    replaceText(v, c, s.items[n].insert, s.start, end);
  }

  // ---- Editing, sending, reacting ----------------------------------------

  /** The pane an element is in. */
  function paneAt(v, node) {
    return v.thread.el.contains(node) ? v.thread : v.main;
  }

  /** The message of the row an element is in. */
  function messageAt(v, node) {
    const key = node.closest('.uc-row').dataset.key;
    return paneAt(v, node).rows.get(key).msg;
  }

  /**
   * Start editing message `m` in a composer: its text takes the
   * place of what was typed there, which comes back when the edit
   * ends.
   */
  function startEdit(v, c, m) {
    if (!c.editing) c.draft = c.input.value;
    c.editing = m.id;
    closeSuggest(c);
    notice(c, '');
    paintComposer(v, c);
    paint(v, c.pane);
    applyEdit(v, c, {value: m.text, start: m.text.length, end: m.text.length});
  }

  /** End the edit of a composer; what was typed before is back. */
  function endEdit(v, c) {
    const draft = c.draft;
    c.editing = null;
    c.draft = '';
    paintComposer(v, c);
    paint(v, c.pane);
    applyEdit(v, c, {value: draft, start: draft.length, end: draft.length});
  }

  /**
   * Save the edit of a composer as `text`.  Nothing is sent when the
   * text is the same; a message left with neither text nor files is
   * one to delete, which is asked first.
   */
  function saveEdit(v, c, text) {
    const id = c.editing;
    const m = findMessage(v, id);
    endEdit(v, c);
    if (m && (m.deleted || m.text === text)) return;
    if (m && !text && !m.files.length) {
      askDelete(v, m, c.input, c.input);
      return;
    }
    if (m) change(v, m, {text, edited: Date.now()});
    v.send({
      type: 'userChatEdit',
      conversation: v.conversation,
      message: id,
      text,
    });
  }

  /** Why a composer cannot send `text` now; '' when it can. */
  function refusal(v, c, text) {
    const count = Array.from(text).length;
    const most = v.limits.textChars;
    if (!v.ready) return 'The chat is not open yet.';
    if (count > most) {
      return (
        'This message is ' +
        count.toLocaleString('en-US') +
        ' characters long. The longest a message can be is ' +
        most.toLocaleString('en-US') +
        '.'
      );
    }
    if (c.editing) return '';
    if (c.uploads.some(u => u.state === 'failed')) {
      return 'Take the file that failed off the message, then send.';
    }
    if (c.uploads.some(u => u.state !== 'done')) {
      return 'Wait for the files to finish uploading.';
    }
    return '';
  }

  /**
   * Send what a composer holds, or save its edit.  The message is
   * shown at once, after the others of its pane, as an unsent one.
   */
  function submit(v, c) {
    const text = F.outgoing(c.input.value);
    const why = refusal(v, c, text);
    notice(c, why);
    if (why) return;
    if (c.editing) {
      saveEdit(v, c, text);
      return;
    }
    if (!text && !c.uploads.length) return;
    const m = normal({
      id: 0,
      sender: v.me,
      ts: Date.now(),
      text,
      thread: c.pane.root,
      client_id: newId('m'),
      files: c.uploads.map(u => u.file),
    });
    for (const u of c.uploads) v.uploads.delete(u.id);
    c.uploads = [];
    c.input.value = '';
    c.pane.pending.push(m);
    c.pane.stick = true;
    v.typedAt = 0;
    closeSuggest(c);
    grow(c);
    paintComposer(v, c);
    paint(v, c.pane);
    sendMessage(v, m);
  }

  /**
   * The user typed: the peer is told, at most every TYPING_EVERY_MS.
   * The notepad has nobody to tell.
   */
  function typed(v, c) {
    const now = Date.now();
    if (v.notes || !v.ready || c.editing || !c.input.value.trim()) return;
    if (now - v.typedAt < TYPING_EVERY_MS) return;
    v.typedAt = now;
    v.send({type: 'userChatTyping', conversation: v.conversation});
  }

  /** The reactions of a message once the user's `emoji` is on it or off. */
  function reacted(v, m, emoji, on) {
    const list = m.reactions.map(r =>
      r.emoji === emoji ? {emoji, users: r.users.filter(u => u !== v.me)} : r,
    );
    if (on && !list.some(r => r.emoji === emoji)) list.push({emoji, users: []});
    return list
      .map(r =>
        on && r.emoji === emoji ? {emoji, users: r.users.concat(v.me)} : r,
      )
      .filter(r => r.users.length);
  }

  /** Put the user's reaction `emoji` on a message, or take it off. */
  function toggleReaction(v, m, emoji) {
    const on = !m.reactions.some(
      r => r.emoji === emoji && r.users.includes(v.me),
    );
    change(v, m, {reactions: reacted(v, m, emoji, on)});
    v.send({
      type: 'userChatReact',
      conversation: v.conversation,
      message: m.id,
      emoji,
      on,
    });
  }

  // ---- The thread pane ---------------------------------------------------

  /**
   * Close the thread pane.  What is typed there and its unsent
   * messages are kept for when the thread is opened again; files not
   * sent yet are taken off.
   */
  function closeThread(v) {
    const t = v.thread;
    const c = t.composer;
    const root = t.root;
    if (!root) return;
    if (v.rec && v.rec.composer === c) stopRecording(v, false);
    for (const u of c.uploads.slice()) removeUpload(v, u);
    if (c.editing) endEdit(v, c);
    if (t.pending.length) t.kept.set(root, t.pending);
    if (c.input.value) t.drafts.set(root, c.input.value);
    else t.drafts.delete(root);
    closeSuggest(c);
    notice(c, '');
    t.root = 0;
    t.low = Infinity;
    t.pending = [];
    t.rows = new Map();
    t.dividers = new Map();
    t.loading = false;
    t.asked = -1;
    t.listEl.replaceChildren();
    t.el.hidden = true;
    v.el.classList.remove('uc-threaded');
    const row = v.main.rows.get('m' + root);
    (row ? row.el : v.main.composer.input).focus();
  }

  /**
   * Open the thread of message `m` in the thread pane.  Until its
   * first page is here the pane shows the root and the replies that
   * come from now on, the user's own among them: the ones the view
   * knows already may not be all there are before them.
   */
  function openThread(v, m) {
    const t = v.thread;
    const c = t.composer;
    if (t.root !== m.id) {
      closeThread(v);
      t.root = m.id;
      t.low = v.newest + 1;
      t.pending = t.kept.get(m.id) || [];
      t.kept.delete(m.id);
      t.stick = true;
      t.fresh = 0;
      t.more = false;
      t.el.hidden = false;
      v.el.classList.add('uc-threaded');
      c.input.value = t.drafts.get(m.id) || '';
      askThread(v);
      paint(v, t);
      paintComposer(v, c);
      grow(c);
    }
    c.input.focus();
  }

  // ---- What the user does --------------------------------------------------

  /** A press on a picture, a player or a download button: its file is fetched for it. */
  function wantFile(v, node) {
    want(v, entryAt(v, node), node, node.dataset.act);
  }

  // What a press on a control does.  The control names its act in
  // `data-act`; `node` is the control.
  const ACTIONS = {
    older(v, node) {
      const pane = paneAt(v, node);
      loadOlder(v, pane);
      if (pane.loading) pane.listEl.querySelector('.uc-row').focus();
    },
    rethread(v) {
      askThread(v);
      paint(v, v.thread);
      v.thread.listEl.querySelector('.uc-row').focus();
    },
    reopen(v) {
      open(v);
      v.main.composer.input.focus();
    },
    jump(v, node) {
      const pane = paneAt(v, node);
      toBottom(pane);
      paintJump(pane);
      pane.composer.input.focus();
      maybeRead(v);
    },
    react(v, node) {
      toggleReaction(v, messageAt(v, node), node.dataset.emoji);
    },
    pick(v, node) {
      const row = node.closest('.uc-row');
      openPicker(v, node, row, messageAt(v, node).id, null);
    },
    emoji(v, node) {
      const c = paneAt(v, node).composer;
      openPicker(v, node, c.input, 0, c);
    },
    category(v, node) {
      const picker = v.popup;
      picker.search.value = '';
      fillPicker(picker, '');
      const title = picker.grid.children[2 * Number(node.dataset.index)];
      picker.grid.scrollTop = title.offsetTop;
      markCategory(picker);
    },
    choose(v, node) {
      const picker = v.popup;
      const c = picker.composer;
      const m = findMessage(v, picker.message);
      closePopup(v, true);
      if (c)
        replaceText(
          v,
          c,
          node.dataset.char,
          c.input.selectionStart,
          c.input.selectionEnd,
        );
      else if (m && !m.deleted) toggleReaction(v, m, node.dataset.char);
    },
    more(v, node) {
      openMenu(v, node, node.closest('.uc-row'));
    },
    item(v, node) {
      // The menu's fallback is its row, whose bar has the button now.
      const button = v.popup.fallback.querySelector(
        '.uc-bar [data-act="' + node.dataset.item + '"]',
      );
      closePopup(v, true);
      if (button) button.click();
    },
    thread(v, node) {
      openThread(v, messageAt(v, node));
    },
    threadClose(v) {
      closeThread(v);
    },
    quote(v, node) {
      const c = paneAt(v, node).composer;
      const text = F.quote(messageAt(v, node).text) + c.input.value;
      applyEdit(v, c, {value: text, start: text.length, end: text.length});
    },
    copy(v, node) {
      global.PanelCopy.copyText(messageAt(v, node).text).then(ok =>
        say(v, ok ? 'Copied the text.' : 'The text could not be copied.'),
      );
    },
    unread(v, node) {
      const m = messageAt(v, node);
      const list = ordered(v, v.main);
      const at = list.indexOf(m);
      let mark = v.main.more ? m.id - 1 : 0;
      if (at > 0) mark = list[at - 1].id;
      v.holdRead = true;
      v.unreadFrom = m.id;
      setRead(v, v.me, mark);
      v.send({
        type: 'userChatRead',
        conversation: v.conversation,
        message: mark,
      });
      paint(v, v.main);
      say(v, 'Marked as unread from here.');
    },
    edit(v, node) {
      startEdit(v, paneAt(v, node).composer, messageAt(v, node));
    },
    editCancel(v, node) {
      endEdit(v, paneAt(v, node).composer);
    },
    delete(v, node) {
      askDelete(v, messageAt(v, node), node, node.closest('.uc-row'));
    },
    confirm(v) {
      v.popup.confirm(v, v.popup);
    },
    popupClose(v) {
      closePopup(v, true);
    },
    popupSave(v) {
      save(v, v.popup.entry);
    },
    unpreview(v, node) {
      const m = messageAt(v, node);
      const gone = Number(node.dataset.index);
      const previews = m.previews.filter((_preview, n) => n !== gone);
      change(v, m, {previews});
      v.send({
        type: 'userChatEdit',
        conversation: v.conversation,
        message: m.id,
        previews,
      });
    },
    resend(v, node) {
      const found = findPending(v, messageAt(v, node).client_id);
      const m = Object.assign({}, found.list[found.at], {failed: ''});
      found.list[found.at] = m;
      paintAll(v);
      sendMessage(v, m);
    },
    discard(v, node) {
      const pane = paneAt(v, node);
      const found = findPending(v, messageAt(v, node).client_id);
      found.list.splice(found.at, 1);
      // The focus goes to the text box before its row leaves the list:
      // on the way through another row it would make that row the one
      // the Tab key stops at.
      pane.composer.input.focus();
      paintAll(v);
    },
    zoom: wantFile,
    play: wantFile,
    save: wantFile,
    expand(v, node) {
      const card = node.closest('.uc-file');
      const entry = entryAt(v, node);
      if (card.classList.contains('uc-expanded'))
        showText(v, card, entry, false);
      else if (entry.text !== null) showText(v, card, entry, true);
      else want(v, entry, card, 'expand');
    },
    attach(v, node) {
      paneAt(v, node).composer.fileEl.click();
    },
    unattach(v, node) {
      const u = v.uploads.get(node.closest('.uc-chip').dataset.upload);
      removeUpload(v, u);
      u.composer.input.focus();
    },
    mention(v, node) {
      const c = paneAt(v, node).composer;
      const caret = c.input.selectionStart;
      const spaced = /\S$/.test(c.input.value.slice(0, caret));
      replaceText(v, c, spaced ? ' @' : '@', caret, c.input.selectionEnd);
      suggest(v, c);
    },
    snippet(v, node) {
      openSnippet(v, paneAt(v, node).composer, node);
    },
    record(v, node) {
      const c = paneAt(v, node).composer;
      record(v, c, node.dataset.kind);
      if (v.rec) c.recEl.querySelector('button').focus();
    },
    recCancel(v) {
      stopRecording(v, false);
    },
    recDone(v) {
      stopRecording(v, true);
    },
    send(v, node) {
      submit(v, paneAt(v, node).composer);
    },
    format(v, node) {
      const c = paneAt(v, node).composer;
      applyEdit(v, c, formatted(node.dataset.format, editOf(c)));
    },
    suggest(v, node) {
      pickSuggestion(v, paneAt(v, node).composer, Number(node.dataset.index));
    },
  };

  // The root element of every view -> the view, for what it hears.
  const VIEWS = new WeakMap();
  // The views that are open, for what the page as a whole does.
  const live = new Set();

  /** The key was the view's: nothing else is to act on it. */
  function consume(ev) {
    ev.preventDefault();
    ev.stopPropagation();
  }

  /**
   * Whether a key is one that an input method takes for the text it
   * is composing: such a key is not the view's.  Safari ends the
   * composition before the Enter or the Escape that confirms it or
   * gives it up comes down, and marks that key with the key code 229
   * alone.
   */
  function composing(ev) {
    return ev.isComposing || ev.keyCode === 229;
  }

  /**
   * A press anywhere in the view.  One outside the open pop-up closes
   * it.  On the control that opened it the press does no more than
   * that, and the focus goes to that control: not every browser puts
   * it on a button that is pressed.
   */
  function onClick(ev) {
    const v = VIEWS.get(ev.currentTarget);
    const popup = v.popup;
    if (popup && !popup.box.contains(ev.target)) {
      const own = popup.opener.contains(ev.target);
      closePopup(v, own || popup.el.contains(ev.target));
      if (own) return;
    }
    const node = ev.target.closest('[data-act]');
    if (node && !node.disabled) ACTIONS[node.dataset.act](v, node);
  }

  /**
   * Tab at an end of a pop-up goes to its other end, not out of it.
   * Its box, which has the focus after a press on its text, is both
   * ends.  A button the key passes by (an emoji of the picker but
   * for one, see setStop) is no end.
   */
  function trapTab(popup, ev) {
    const stops = popup.el.querySelectorAll(
      'button:not([tabindex="-1"]), input, select, textarea',
    );
    const first = stops[0];
    const last = stops[stops.length - 1];
    const ends = [popup.box, ev.shiftKey ? first : last];
    if (!ends.includes(ev.target)) return;
    consume(ev);
    (ev.shiftKey ? last : first).focus();
  }

  /**
   * An arrow key in the emoji picker moves among the emoji (up from
   * the first row is the search box); down or Enter in the search box
   * goes to, or picks, the first emoji found.
   */
  function pickerKey(picker, ev) {
    const cells = Array.from(picker.grid.querySelectorAll('.uc-picker-cell'));
    const at = cells.indexOf(ev.target);
    const step = PICKER_STEPS[ev.key];
    if (ev.target === picker.search) {
      if (!cells.length || (ev.key !== 'ArrowDown' && ev.key !== 'Enter'))
        return;
      consume(ev);
      if (ev.key === 'Enter') cells[0].click();
      else cells[0].focus();
    } else if (at >= 0 && step) {
      consume(ev);
      (cells[Math.min(at + step, cells.length - 1)] || picker.search).focus();
    }
  }

  /**
   * A key in the menu of a message's bar: the arrows move among its
   * items and round its ends, Home and End go to the first and the
   * last item.  From the box, which has the focus after a press on
   * its edge, the arrows go on from the ends.
   */
  function menuKey(popup, ev) {
    const items = Array.from(popup.box.children);
    const at = items.indexOf(ev.target);
    const moves = {
      ArrowDown: (at + 1) % items.length,
      ArrowUp: (Math.max(at, 0) + items.length - 1) % items.length,
      Home: 0,
      End: items.length - 1,
    };
    if (!(ev.key in moves)) return;
    consume(ev);
    items[moves[ev.key]].focus();
  }

  /**
   * A key while a pop-up is open.  A key an input method takes for
   * the text it is composing is not the pop-up's.
   */
  function popupKey(v, popup, ev) {
    if (composing(ev)) return;
    if (ev.key === 'Escape') {
      consume(ev);
      closePopup(v, true);
    } else if (ev.key === 'Tab') {
      trapTab(popup, ev);
    } else if (popup === v.picker) {
      pickerKey(popup, ev);
    } else if (popup.box.classList.contains('uc-menu')) {
      menuKey(popup, ev);
    }
  }

  /**
   * A key while the suggestions of a composer are shown: the arrows
   * move the mark, Enter and Tab take the marked one, Escape takes
   * the list away.
   *
   * @returns {boolean} Whether the key was for the list.
   */
  function suggestKey(v, c, ev) {
    const s = c.suggest;
    const step = {ArrowDown: 1, ArrowUp: -1}[ev.key];
    if (step) {
      s.active = (s.active + step + s.items.length) % s.items.length;
      paintSuggest(c);
    } else if (ev.key === 'Enter' || ev.key === 'Tab') {
      pickSuggestion(v, c, s.active);
    } else if (ev.key === 'Escape') {
      closeSuggest(c);
    } else {
      return false;
    }
    consume(ev);
    return true;
  }

  /** Up in an empty text box: edit the user's last message of the pane. */
  function editLast(v, c, ev) {
    const own = ordered(v, c.pane).filter(
      m => m.id && m.sender === v.me && !m.deleted,
    );
    if (!own.length) return;
    consume(ev);
    startEdit(v, c, own[own.length - 1]);
  }

  /**
   * Enter in a composer sends.  With Shift it breaks the line, which
   * in a list or a quote starts the next item (the text box breaks
   * any other line itself).
   */
  function enterKey(v, c, ev) {
    const edit = ev.shiftKey ? F.newline(editOf(c)) : null;
    if (ev.shiftKey && !edit) return;
    consume(ev);
    if (edit) applyEdit(v, c, edit);
    else submit(v, c);
  }

  /**
   * A key in a composer's text box.  A key an input method takes for
   * the text it is composing is not the composer's.
   */
  function composerKey(v, c, ev) {
    const mod = ev.ctrlKey || ev.metaKey;
    const format = mod && FORMAT_KEYS.get(comboOf(ev));
    if (composing(ev) || (c.suggest && suggestKey(v, c, ev))) return;
    if (ev.key === 'Enter') {
      enterKey(v, c, ev);
    } else if (ev.key === 'Escape' && c.editing) {
      consume(ev);
      endEdit(v, c);
    } else if (ev.key === 'ArrowUp' && !c.input.value && !c.editing) {
      editLast(v, c, ev);
    } else if (format) {
      consume(ev);
      applyEdit(v, c, formatted(format, editOf(c)));
    }
  }

  /**
   * A key on a message's row: the arrows, Home and End move among the
   * rows of its pane, a letter of ROW_KEYS presses that button of the
   * message's bar, as a capital too (Caps Lock).
   */
  function rowKey(v, rowEl, ev) {
    const rows = Array.from(
      paneAt(v, rowEl).listEl.querySelectorAll('.uc-row'),
    );
    const at = rows.indexOf(rowEl);
    const moves = {
      ArrowUp: at - 1,
      ArrowDown: at + 1,
      Home: 0,
      End: rows.length - 1,
    };
    const act = ROW_KEYS[ev.key] || ROW_KEYS[ev.key.toLowerCase()];
    const button =
      act && rowEl.querySelector('.uc-bar [data-act="' + act + '"]');
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (ev.key in moves) {
      consume(ev);
      (rows[moves[ev.key]] || rowEl).focus();
    } else if (button) {
      consume(ev);
      button.click();
    }
  }

  /**
   * A key anywhere in the view.  Escape in the thread pane closes it,
   * unless it gives up the text an input method is composing.
   */
  function onKeydown(ev) {
    const v = VIEWS.get(ev.currentTarget);
    const node = ev.target;
    if (v.popup) popupKey(v, v.popup, ev);
    else if (node.classList.contains('uc-input')) {
      composerKey(v, paneAt(v, node).composer, ev);
    } else if (node.classList.contains('uc-row')) rowKey(v, node, ev);
    if (ev.key !== 'Escape' || ev.defaultPrevented || composing(ev)) return;
    if (!v.thread.el.contains(node)) return;
    consume(ev);
    closeThread(v);
  }

  /** Something was typed: in a composer's text box, or in the picker's search. */
  function onInput(ev) {
    const v = VIEWS.get(ev.currentTarget);
    const node = ev.target;
    if (node.classList.contains('uc-input')) {
      const c = paneAt(v, node).composer;
      grow(c);
      paintSend(v, c);
      suggest(v, c);
      typed(v, c);
    } else if (node.classList.contains('uc-picker-search')) {
      fillPicker(v.popup, node.value.trim());
    }
  }

  /**
   * The caret of a text box may be elsewhere (a press in it, an arrow
   * key let go): what it is in the middle of now may be finished.
   */
  function onCaret(ev) {
    const v = VIEWS.get(ev.currentTarget);
    if (!ev.target.classList.contains('uc-input')) return;
    if (ev.type === 'keyup' && !CARET_KEYS.has(ev.key)) return;
    suggest(v, paneAt(v, ev.target).composer);
  }

  /** Files were chosen with the attach button. */
  function onChange(ev) {
    const v = VIEWS.get(ev.currentTarget);
    const node = ev.target;
    if (!node.classList.contains('uc-file-input')) return;
    attachAll(v, paneAt(v, node).composer, node.files);
    node.value = '';
  }

  /** Files were pasted into a composer's text box (text is the box's own). */
  function onPaste(ev) {
    const v = VIEWS.get(ev.currentTarget);
    const node = ev.target;
    if (!node.classList.contains('uc-input')) return;
    if (!ev.clipboardData.files.length) return;
    ev.preventDefault();
    attachAll(v, paneAt(v, node).composer, ev.clipboardData.files);
  }

  /** Whether what is dragged over the view holds files. */
  function carriesFiles(ev) {
    return Array.from(ev.dataTransfer.types).includes('Files');
  }

  /** Files are dragged over the view: it says they can be dropped. */
  function onDragOver(ev) {
    if (!carriesFiles(ev)) return;
    ev.preventDefault();
    ev.currentTarget.classList.add('uc-dropping');
  }

  /** What was dragged over the view left it. */
  function onDragLeave(ev) {
    if (ev.currentTarget.contains(ev.relatedTarget)) return;
    ev.currentTarget.classList.remove('uc-dropping');
  }

  /** Files were dropped: they go to the composer of the pane they fell on. */
  function onDrop(ev) {
    const v = VIEWS.get(ev.currentTarget);
    if (!carriesFiles(ev)) return;
    ev.preventDefault();
    v.el.classList.remove('uc-dropping');
    const c = paneAt(v, ev.target).composer;
    attachAll(v, c, ev.dataTransfer.files);
    c.input.focus();
  }

  /**
   * The focus came to a row, or into one: Tab comes back to that row.
   * It came to an emoji of the picker: Tab comes back to that emoji.
   */
  function onFocusIn(ev) {
    const v = VIEWS.get(ev.currentTarget);
    const rowEl = ev.target.closest('.uc-row');
    if (ev.target.classList.contains('uc-picker-cell'))
      setStop(v.picker, ev.target);
    if (!rowEl) return;
    const pane = paneAt(v, rowEl);
    pane.current = rowEl.dataset.key;
    setCurrent(pane, pane.current);
  }

  /** The focus left a text box: its suggestions go. */
  function onFocusOut(ev) {
    const v = VIEWS.get(ev.currentTarget);
    const node = ev.target;
    if (node.classList.contains('uc-input')) {
      closeSuggest(paneAt(v, node).composer);
    }
  }

  /** A press on a suggestion must not take the focus from the text box. */
  function onMouseDown(ev) {
    if (ev.target.closest('.uc-suggest')) ev.preventDefault();
  }

  /**
   * A list was scrolled: at its end it follows new messages again,
   * near its start the page before is asked for.  While the view is
   * hidden nothing is read off a list (it has no size then).  The
   * emoji of the picker were scrolled: the tab of the category that
   * is at their top now is the pressed one.
   */
  function onScroll(ev) {
    const v = VIEWS.get(ev.currentTarget);
    const pane = [v.main, v.thread].find(p => p.scroll === ev.target);
    if (ev.target.classList.contains('uc-picker-grid')) markCategory(v.picker);
    if (!pane || !v.visible) return;
    pane.top = pane.scroll.scrollTop;
    pane.stick = atBottom(pane.scroll);
    if (pane.stick) pane.fresh = 0;
    paintJump(pane);
    if (pane.top < NEAR_PX) loadOlder(v, pane);
    maybeRead(v);
  }

  /**
   * A picture has loaded or a film has told its size: it takes its
   * room only now, and its list grew under the user's eyes.  A list
   * that was at its end is put at its end again.
   */
  function onMediaSized(ev) {
    const pane = paneAt(VIEWS.get(ev.currentTarget), ev.target);
    if (pane.stick) toBottom(pane);
  }

  /**
   * The page is on screen again: what came meanwhile counts as read,
   * and a day that ended while its timers ran late is caught up with.
   */
  function onVisibility() {
    for (const v of live) {
      newDay(v);
      maybeRead(v);
    }
  }

  // What a view hears on its root element: [event, function, whether
  // on the way down (a scroll and the news of a picture or a film do
  // not come back up)].
  const LISTENERS = [
    ['click', onClick, false],
    ['click', onCaret, false],
    ['keyup', onCaret, false],
    ['keydown', onKeydown, false],
    ['input', onInput, false],
    ['change', onChange, false],
    ['paste', onPaste, false],
    ['dragover', onDragOver, false],
    ['dragleave', onDragLeave, false],
    ['drop', onDrop, false],
    ['focusin', onFocusIn, false],
    ['focusout', onFocusOut, false],
    ['mousedown', onMouseDown, false],
    ['scroll', onScroll, true],
    ['load', onMediaSized, true],
    ['loadedmetadata', onMediaSized, true],
  ];

  doc.addEventListener('visibilitychange', onVisibility);

  // ---- The view ------------------------------------------------------------

  // How far below the screen a picture is when its file is fetched.
  const SEEN_MARGIN = '300px';

  /**
   * The box of a list has another size (the draft grew, files were
   * attached, a keyboard opened): a list that was at its end is put
   * at its end again.
   */
  function onResized(v, records) {
    for (const record of records) {
      const pane = paneAt(v, record.target);
      if (pane.stick) toBottom(pane);
    }
  }

  /**
   * A pane: a list of messages that scrolls and its composer.
   * `host` is its element, `label` what its list is called, `name`
   * and `prompt` the name and the placeholder of its composer.
   * The element takes the focus of a press on what is no control of
   * the pane (its header), so that the keys stay with the view:
   * Escape closes the thread after such a press too.
   */
  function newPane(v, host, label, name, prompt) {
    const pane = {
      el: host,
      root: 0,
      low: Infinity,
      pending: [],
      rows: new Map(),
      dividers: new Map(),
      current: '',
      day: '',
      scroll: el('div', 'uc-scroll'),
      listEl: el('div', 'uc-list'),
      topEl: el('div', 'uc-top'),
      jumpEl: el('button', 'uc-jump'),
      stick: true,
      fresh: 0,
      top: 0,
      more: false,
      loading: false,
      failed: false,
      asked: -1,
      composer: null,
    };
    host.tabIndex = -1;
    pane.listEl.setAttribute('role', 'log');
    pane.listEl.setAttribute('aria-live', 'polite');
    pane.listEl.setAttribute('aria-label', label);
    pane.scroll.appendChild(pane.listEl);
    if (v.resized) v.resized.observe(pane.scroll);
    pane.jumpEl.type = 'button';
    pane.jumpEl.dataset.act = 'jump';
    pane.jumpEl.hidden = true;
    pane.jumpEl.append(icon('down'), el('span', 'uc-jump-label'));
    pane.composer = newComposer(v, pane, name, prompt);
    return pane;
  }

  /**
   * The words of a view that depend on whom the conversation is with:
   * another user, or nobody (the notepad).
   */
  function wording(v) {
    if (v.notes) {
      return {
        title: 'Notes',
        status: 'Only you can read them',
        list: 'Your notes',
        pane: 'Notepad',
        box: 'Write a note',
        start: 'This is the start of your notes.',
        deleted: 'It cannot be brought back.',
      };
    }
    const name = F.name(v.peer);
    return {
      title: v.peer,
      status: '',
      list: 'Messages with ' + v.peer,
      pane: 'Conversation with ' + v.peer,
      box: 'Message ' + name,
      start: 'This is the start of your conversation with ' + v.peer + '.',
      deleted:
        'It is deleted for ' + name + ' too, and it cannot be brought back.',
    };
  }

  /**
   * Make the elements of a view: the conversation, the thread pane
   * beside it.  The notepad's header has no presence dot, and its
   * status line says who reads the notes instead of who is online.
   */
  function build(v) {
    const root = el('div', 'uc-view');
    const mainEl = el('section', 'uc-pane uc-main');
    const threadEl = el('aside', 'uc-pane uc-thread');
    const header = el('header', 'uc-header');
    const face = el('span', 'uc-face');
    const who = el('div', 'uc-who');
    const threadHeader = el('header', 'uc-header');
    const drop = el('div', 'uc-drop', 'Drop the files here to attach them');
    v.el = root;
    v.dotEl = el('span', 'uc-dot');
    v.dotEl.hidden = v.notes;
    v.statusEl = el('div', 'uc-status', v.words.status);
    v.stateEl = el('div', 'uc-blank');
    v.sayEl = el('div', 'uc-say');
    v.main = newPane(v, mainEl, v.words.list, 'main', v.words.box);
    v.thread = newPane(v, threadEl, 'Replies', 'thread', 'Reply in the thread');
    v.thread.kept = new Map();
    v.thread.drafts = new Map();
    face.append(avatar(v.peer), v.dotEl);
    who.append(el('div', 'uc-peer', v.words.title), v.statusEl);
    header.append(face, who);
    v.statusEl.setAttribute('aria-live', 'polite');
    v.stateEl.setAttribute('role', 'status');
    v.stateEl.hidden = true;
    v.sayEl.setAttribute('role', 'status');
    mainEl.setAttribute('aria-label', v.words.pane);
    mainEl.append(
      header,
      v.stateEl,
      v.main.scroll,
      v.main.jumpEl,
      v.main.composer.el,
    );
    threadHeader.append(
      el('div', 'uc-peer', 'Thread'),
      iconButton('uc-icon-btn', 'threadClose', 'Close the thread', 'close'),
    );
    threadEl.setAttribute('aria-label', 'Thread');
    threadEl.hidden = true;
    threadEl.append(
      threadHeader,
      v.thread.scroll,
      v.thread.jumpEl,
      v.thread.composer.el,
    );
    drop.setAttribute('aria-hidden', 'true');
    root.append(mainEl, threadEl, v.sayEl, drop);
    VIEWS.set(root, v);
    for (const [type, listener, down] of LISTENERS) {
      root.addEventListener(type, listener, down);
    }
  }

  /**
   * The chat with one user, as UserChatView.create returns it.  The
   * page keeps it for as long as its tab is open.
   */
  class UserChat {
    /**
     * Make the view and ask the daemon for the conversation
     * (`userChatOpen`).
     *
     * @param {{me: string, peer: string, send: function(Object): void,
     *     online: boolean}} options The page's user, the other user
     *     (the page's user again for the notepad), the function that
     *     sends one command to the daemon, and whether the other user
     *     is online now.
     */
    constructor(options) {
      views++;
      this.id = 'uc' + views;
      this.me = options.me;
      this.peer = options.peer;
      this.notes = options.peer === options.me;
      this.words = wording(this);
      this.send = options.send;
      this.online = options.online === true;
      this.visible = false;
      this.disposed = false;
      this.ready = false;
      this.resend = false;
      this.conversation = 0;
      this.members = [options.me, options.peer];
      this.limits = DEFAULT_LIMITS;
      this.read = {};
      this.newest = 0;
      this.unreadFrom = 0;
      this.holdRead = false;
      this.typing = false;
      this.typedAt = 0;
      this.openTimer = 0;
      this.typingTimer = 0;
      this.dayTimer = 0;
      this.opens = 0;
      this.held = [];
      this.known = new Map();
      this.changed = new Map();
      this.marks = {};
      this.files = new Map();
      this.uploads = new Map();
      this.urls = [];
      this.rec = null;
      this.clip = null;
      this.popup = null;
      this.picker = null;
      this.seen =
        typeof IntersectionObserver === 'function'
          ? new IntersectionObserver(records => onSeen(this, records), {
              rootMargin: SEEN_MARGIN,
            })
          : null;
      this.resized =
        typeof ResizeObserver === 'function'
          ? new ResizeObserver(records => onResized(this, records))
          : null;
      build(this);
      live.add(this);
      paintHeader(this);
      paintComposers(this);
      waitForMidnight(this);
      open(this);
    }

    /**
     * Take one event of the daemon.  The page passes every event
     * whose type starts with `userChat` to every open view; a view
     * ignores what is not about its conversation.
     *
     * @param {{type: string}} ev The event as the daemon sent it.
     */
    event(ev) {
      handleEvent(this, ev);
    }

    /**
     * Take a `users` event of the daemon: the header shows whether
     * the other user is online.
     *
     * @param {{users: Array<{email: string, online: boolean}>}} ev The
     *     event; a user it does not list is offline.
     */
    users(ev) {
      if (this.disposed) return;
      const peer = (ev.users || []).find(user => user.email === this.peer);
      this.online = Boolean(peer && peer.online);
      paintHeader(this);
    }

    /**
     * The view's tab became the visible one: the lists go back to
     * where they were, and what is on screen now counts as read.  A
     * day that ended while its timer ran late is caught up with.
     */
    shown() {
      if (this.disposed) return;
      this.visible = true;
      this.holdRead = false;
      newDay(this);
      for (const pane of [this.main, this.thread]) {
        if (pane.stick) toBottom(pane);
        else pane.scroll.scrollTop = pane.top;
        paintJump(pane);
        grow(pane.composer);
      }
      maybeRead(this);
    }

    /**
     * The view's tab stopped being the visible one: messages that
     * come in from now on are new, not read.
     */
    hidden() {
      this.visible = false;
    }

    /**
     * The websocket is back.  The conversation is opened and loaded
     * again, the messages the daemon never answered are sent again,
     * and uploads and downloads that were under way start over.
     * What is typed and attached stays.
     */
    reconnect() {
      if (this.disposed) return;
      this.resend = true;
      this.typedAt = 0;
      this.opens = 0;
      open(this);
      restartUploads(this);
      restartDownloads(this);
    }

    /**
     * The view's tab was closed.  Timers stop, a recording ends and
     * its microphone or camera is let go, unfinished uploads are
     * cancelled, the object URLs of the files are revoked, and the
     * view no longer listens to anything; calls after this one do
     * nothing.
     */
    dispose() {
      if (this.disposed) return;
      const rec = this.rec;
      this.disposed = true;
      this.visible = false;
      this.rec = null;
      live.delete(this);
      clearTimeout(this.openTimer);
      clearTimeout(this.typingTimer);
      clearTimeout(this.dayTimer);
      if (rec) {
        clearInterval(rec.timer);
        if (rec.stream) stopTracks(rec.stream);
      }
      for (const u of this.uploads.values()) {
        clearTimeout(u.timer);
        if (u.state === 'preparing' || u.state === 'uploading') {
          this.send({type: 'userChatUploadCancel', uploadId: u.id});
        }
        u.state = 'cancelled';
      }
      beginWaiting();
      if (this.seen) this.seen.disconnect();
      if (this.resized) this.resized.disconnect();
      closePopup(this, false);
      for (const [type, listener, down] of LISTENERS) {
        this.el.removeEventListener(type, listener, down);
      }
      for (const url of this.urls) URL.revokeObjectURL(url);
      this.urls = [];
    }
  }

  global.UserChatView = {
    /**
     * Make the chat view of one conversation.
     *
     * @param {{me: string, peer: string, send: function(Object): void,
     *     online: boolean}} options `me` is the address of this page's
     *     user, `peer` the other member's, `send` sends one command
     *     object (`{type: 'userChatOpen', ...}`) to the daemon, and
     *     `online` says whether the peer is online now.
     * @returns {UserChat} The view: `el` is its root element; `event`,
     *     `users`, `shown`, `hidden`, `reconnect` and `dispose` are
     *     what the page calls.
     */
    create(options) {
      return new UserChat(options);
    },
  };
})(window);
