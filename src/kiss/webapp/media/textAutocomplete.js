// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The autocomplete of every text box but the composer's
// (window.TextAutocomplete).
//
// The composer of a chat has its own (main.js): grey ghost text that
// continues what is typed, the lists "@" and "/" open, and a button
// that turns the ghost text off.  This file gives the other boxes
// where free text is typed (a search, a name, a description, a
// message) the same, with no code in what owns a box:
//
// - The box that takes the keyboard is served while it keeps it,
//   whichever script made it and whenever.  Nothing is added to the
//   box or around it: what is shown floats over the page in one layer
//   of this file's own, so no form, list or row is built differently.
// - Ghost text: what the daemon's `complete` command continues the
//   text with (the tasks, promptlets and words of the user: the
//   command the composer asks), grey after the text.  Tab takes it,
//   and so does a swipe to the right on a touch screen; Escape and
//   any other key drop it.
// - "@" completes the e-mail address of a user (`setPeople`), not a
//   file: "@jo" lists the addresses that hold "jo", "jo@ex" the ones
//   that start with it.  The arrows move in the list, Tab and Enter
//   take an address, Escape closes the list.
// - The button over the right end of the box turns the ghost text
//   off and on again: the composer's button, with its icon and its
//   words.  The choice is kept per kind of box (localStorage,
//   `kissAutocomplete:<kind>`), for this browser and all its windows,
//   as the composer's is under `kissAutocomplete`: a search stays
//   quiet while the names of new chats are still completed.  The kind
//   is what the box says in `data-autocomplete`, else its id, its
//   first class or its name.  The list "@" opens is asked for by name
//   and stays, as the composer's lists do.
//
// Which boxes: a <textarea> and an <input> of type text or search.
// None for a box that takes digits, an address or a name a machine
// reads (its `inputmode`, `autocapitalize="off"`, or what it is
// called: NOT_TEXT), nor for one the app lists below (NOT_SERVED):
// a box marked `data-autocomplete="<kind>"` is served whatever these
// rules say, its setting kept under that kind.  A box that looks
// something up (a search, a filter: LOOKUP) takes free text with
// `autocapitalize="off"` too, whatever its label says: what is looked
// for is kept in small letters there, and the label may name what is
// looked through in a user's words.
// And for nobody: none for a box that cannot be typed in, that
// holds a secret (`data-key`), that is marked `data-autocomplete="off"`
// by itself or by an element around it, or that is in a popover or a
// <dialog> (the browser paints those over everything else, this
// file's layer included, and Tab must not take ghost text
// nobody sees).  A box that is marked so while it is served is served
// no longer.
//
// A served box is offered nothing while it shows a list of its own
// (it points at an option of it with `aria-activedescendant`, as a
// combobox does), while it is locked (`readOnly`) and while a tenth
// of it or more is out of view, when this file's layer is not shown:
// its keys are its own then.
//
// The button is pressed, not tabbed to: the layer is no part of the
// page's forms, and a stop on the way out of a box would take the
// keyboard from the boxes that save when it leaves them.  From the
// keyboard, Ctrl+Space in the box does what a press of the button
// does, wherever the button shows (its tooltip says so).  The
// keyboard is never held: Tab takes what is offered, Escape sends it
// away, and with nothing offered every other key is the page's.

(function (global) {
  'use strict';

  // Every byte between these two marks must run in the jsdom suites
  // (test/textAutocomplete.coverage.js).
  // textAutocomplete-coverage:start
  const doc = global.document;

  // A kind's setting is kept under this prefix and the kind's name:
  // 'off' once the button turned its ghost text off.
  const SETTING = 'kissAutocomplete:';
  // What a request calls its tab, with a number: the daemon echoes it
  // on the reply, and no chat tab is called so, so the composer takes
  // the reply for nobody's.
  const ASKER = 'text-autocomplete-';
  // How long the typing rests before the daemon is asked, in ms, and
  // how far a finger goes to the right to take the ghost text, in px:
  // the composer's.
  const REST = 300;
  const SWIPE = 30;
  // How many addresses a list shows at most.
  const MOST = 8;

  // What a box that takes no free text is called (its id, its name,
  // its placeholder, its label): a secret, a key, the address of a
  // page or of a person, a login, a path.
  const NOT_TEXT =
    /(^|[^a-z])(pass(word|phrase|code)|token|secret|credentials?|key|url|https?|endpoint|address|login|path)([^a-z]|$)/i;
  // What a box that looks something up says it is (its type, its id,
  // its name, its placeholder): free text is typed in one, whatever
  // its `autocapitalize` and its label say.  The label tells nothing
  // of such a box: it may name, in a user's words, what is looked
  // through.
  const LOOKUP = /(^|[^a-z])(search|filter)([^a-z]|$)/i;
  // The boxes of the app that take no free text and say so in no
  // other way: the composer has its own autocomplete (main.js), the
  // others take the code or the address a sign-in ended on and the
  // name of a model.
  const NOT_SERVED =
    '#task-input, #signin-modal-paste-input, #cfg-custom-model-name';

  // The composer's button (chat.html): struck through while off.
  const ICON =
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l2.2 6.8L21 12l-6.8 2.2L12 21l-2.2-6.8L3 12l6.8-2.2z"/><line class="autocomplete-off-mark" x1="4" y1="4" x2="20" y2="20"/></svg>';
  // A person: the icon of an address in a list, here and in the
  // composer's.
  const PERSON =
    '<svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0116 0"/></svg>';
  // The keys of a list, as under the composer's.
  const KEYS =
    '<span><kbd>\u2191\u2193</kbd> navigate</span><span><kbd>Tab</kbd> accept</span><span><kbd>Esc</kbd> dismiss</span>';

  // What makes the copy of a box's text lie exactly under the text.
  const COPIED = [
    'font-family',
    'font-size',
    'font-style',
    'font-variant',
    'font-weight',
    'font-stretch',
    'font-kerning',
    'font-feature-settings',
    'font-variation-settings',
    'line-height',
    'letter-spacing',
    'word-spacing',
    'text-transform',
    'text-indent',
    'text-align',
    'text-rendering',
    'tab-size',
    'direction',
    'padding-top',
    'padding-right',
    'padding-bottom',
    'padding-left',
    'border-top-width',
    'border-right-width',
    'border-bottom-width',
    'border-left-width',
  ];

  // The addresses "@" completes, sorted, each once (setPeople).
  let people = [];
  // Sends a `complete` command to the daemon (connect).
  let ask = null;
  // The box that has the keyboard and what is shown for it; null
  // while no box is served.
  let served = null;
  // How many boxes were served so far: the number of the next one.
  let count = 0;
  // The one finger on the screen: where it went down and the ghost
  // text shown then ({x, y, ghost}); null while none or several are.
  let finger = null;

  /** A new element of the class *name* that says *text*. */
  function make(tag, name, text) {
    const node = doc.createElement(tag);
    node.className = name;
    node.textContent = text || '';
    return node;
  }

  // The layer over the box that is served: the copy of its text the
  // ghost text follows, the button, the list of addresses.
  const layer = make('div', 'kiss-ta-layer');
  const mirror = make('div', 'kiss-ta-ghost');
  const button = make('button', 'kiss-ta-btn');
  const list = make('div', 'kiss-ta-list');
  mirror.setAttribute('aria-hidden', 'true');
  button.type = 'button';
  button.tabIndex = -1;
  button.setAttribute('aria-keyshortcuts', 'Control+Space');
  button.innerHTML = ICON;
  list.setAttribute('role', 'listbox');
  list.setAttribute('aria-label', 'People');
  list.hidden = true;
  layer.hidden = true;
  layer.append(mirror, button, list);

  // Tells when the served box opens or closes a list of its own, is
  // locked or unlocked, or takes more or less text: what it is offered
  // follows (refresh).
  const locks = new global.MutationObserver(refresh);
  // Tells when the page changes while a box is served: what is added,
  // taken away or set otherwise anywhere may move the box, or mark it
  // as nobody's to serve (onChanged).
  const changes = new global.MutationObserver(onChanged);
  // Whether the layer follows the served box in the next frame (onMoved).
  let following = false;

  /**
   * Say who the users are: the addresses "@" completes, here and in
   * the composer.  Nobody until the page says so, and nobody on a
   * machine that has no list of users: "@" then opens no list.  The
   * box that has the keyboard is offered them at once.
   *
   * @param {Array<string>} addresses The e-mail addresses.
   */
  function setPeople(addresses) {
    const known = new Set();
    for (const address of addresses || []) {
      const text = String(address).trim();
      if (text.indexOf('@') > 0) known.add(text);
    }
    people = Array.from(known).sort();
    if (!served) return;
    listPeople();
    freshGhost(); // a list that opens takes the ghost text's place
  }

  // A character of a word that can be (a part of) an address.
  const WORD_CHAR = /[\w.%+@-]/;

  /**
   * The addresses the word at the caret can become.  A word that
   * starts with "@" is the start or a part of an address ("@jo",
   * "@example"), one that holds an "@" further on the start of one
   * ("jo@ex").  A word that is an address already needs none.
   *
   * @param {string} text The text of a box.
   * @param {number} caret Where its caret is.
   * @param {number} [spare] How many characters the box takes on top
   *     of its text: an address that needs more in the word's place
   *     is none the word can become (a part of an address is no
   *     address).  As many as it takes when not given.
   * @returns {?{start: number, end: number, word: string,
   *     query: string, people: Array<string>}} Where the word starts
   *     and ends (an address takes its place), the word, what of an
   *     address is typed, in lower case, and the addresses, the ones
   *     that start with it first; null when the word holds no "@" or
   *     is no address's.
   */
  function mention(text, caret, spare = Infinity) {
    // Back from the caret a character at a time: a pattern that ends
    // in `*$` tries every start of a long word that a delimiter
    // follows (a pasted token, then a space), the square of its
    // length in steps, at every keystroke.
    let start = caret;
    while (start > 0 && WORD_CHAR.test(text[start - 1])) start--;
    const before = text.slice(start, caret);
    if (before.indexOf('@') < 0) return null;
    const after = /^[\w.%+@-]*/.exec(text.slice(caret))[0];
    const typed = before.toLowerCase();
    const named = typed.charAt(0) === '@';
    const query = named ? typed.slice(1) : typed;
    const most = spare + before.length + after.length;
    const starts = [];
    const holds = [];
    for (const address of people) {
      const at = address.toLowerCase().indexOf(query);
      if (at === 0 && address.length === query.length) return null;
      if (address.length > most) continue;
      if (at === 0) starts.push(address);
      else if (at > 0 && named && /^[a-z0-9]/.test(query)) holds.push(address);
    }
    const found = starts.concat(holds).slice(0, MOST);
    if (!found.length) return null;
    return {
      start: caret - before.length,
      end: caret + after.length,
      word: before + after,
      query: query,
      people: found,
    };
  }

  /**
   * Give the module its way to the daemon.
   *
   * @param {function({query: string, tabId: string}): void} send
   *     Sends a `complete` command (api.complete of the page).  The
   *     daemon answers with a `ghost` event that echoes both fields.
   */
  function connect(send) {
    ask = send;
  }

  /** What a box's setting is kept under when it names no kind itself. */
  function kindOf(box) {
    return box.id || box.classList[0] || box.name || box.tagName.toLowerCase();
  }

  /**
   * Whether the ghost text of a kind of box is on: it is until the
   * button turns it off, and in a browser that keeps no setting.
   */
  function enabled(kind) {
    try {
      return global.localStorage.getItem(SETTING + kind) !== 'off';
    } catch (_e) {
      return true;
    }
  }

  /**
   * Whether *box* is nobody's to serve: it holds a secret, is marked
   * off by itself or by an element around it, is in a popover or a
   * <dialog>, or an element around it was closed off (`inert`: so
   * the page says that a part of it leaves, KissPresence of
   * media/main.js, or is out of reach).  The browser takes the
   * keyboard from a box that was closed off only with its next
   * frame: served until then, its layer would still take a press
   * and a key for a box that is on its way out.
   */
  function barred(box) {
    return (
      box.hasAttribute('data-key') ||
      box.closest('[popover], dialog, [data-autocomplete="off"], [inert]') !==
        null
    );
  }

  /** Whether *box* is a text box this file serves (see the top). */
  function claims(box) {
    const text =
      box.tagName === 'TEXTAREA' ||
      (box.tagName === 'INPUT' && /^(text|search)$/.test(box.type));
    if (!text || box.readOnly || barred(box)) return false;
    if (box.dataset.autocomplete) return true;
    const lowered = /^(off|none)$/.test(box.getAttribute('autocapitalize'));
    const lookup = LOOKUP.test(
      [box.type, box.id, box.name, box.placeholder].join(' '),
    );
    const label = lookup ? '' : box.getAttribute('aria-label');
    return !(
      box.matches(NOT_SERVED) ||
      (lowered && !lookup) ||
      /^(email|url|numeric|decimal|tel)$/.test(box.getAttribute('inputmode')) ||
      NOT_TEXT.test([box.id, box.name, box.placeholder, label].join(' '))
    );
  }

  /**
   * Whether this file's layer is not shown although a box is served:
   * too little of the box is in view (onSeen).
   */
  function away() {
    return layer.classList.contains('kiss-ta-away');
  }

  /**
   * Whether the box is offered nothing for now and its keys are its
   * own: it shows a list of its own, it was locked since it took the
   * keyboard (the editor of a message, while the message is saved),
   * or this file's layer is not shown.
   */
  function busy(box) {
    return box.readOnly || box.hasAttribute('aria-activedescendant') || away();
  }

  /** How many characters the box takes on top of its text. */
  function room(box) {
    return box.maxLength < 0 ? Infinity : box.maxLength - box.value.length;
  }

  /**
   * The first *size* UTF-16 units of *text*, one fewer when the cut
   * would split a surrogate pair: half an emoji is no text a name or
   * a save can hold.
   */
  function head(text, size) {
    const cut = text.slice(0, size);
    return /[\uD800-\uDBFF]$/.test(cut) && cut.length < text.length
      ? cut.slice(0, -1)
      : cut;
  }

  /**
   * Whether the text of the served box is one to continue: the ghost
   * text of its kind is on, no list is open, Escape did not send the
   * ghost text away since the last keystroke, the caret ends a text
   * of two characters or more, and the box takes more.
   */
  function continuable() {
    const box = served.box;
    return (
      enabled(served.kind) &&
      list.hidden &&
      !served.dismissed &&
      !busy(box) &&
      box.selectionStart === box.value.length &&
      box.value.replace(/\s/g, '').length >= 2 &&
      room(box) > 0
    );
  }

  /**
   * Lay the layer over the served box, the copy of its text as the
   * box lays its own out (beside its scroll bar, scrolled as far),
   * and the list under the box from its left end; over it, or from
   * its right end, where the window has more room there.
   */
  function lay() {
    const box = served.box;
    const at = box.getBoundingClientRect();
    layer.style.left = at.left + 'px';
    layer.style.top = at.top + 'px';
    layer.style.width = at.width + 'px';
    layer.style.height = at.height + 'px';
    mirror.style.width = box.clientWidth + served.borders + 'px';
    mirror.scrollTop = box.scrollTop;
    mirror.scrollLeft = box.scrollLeft;
    list.classList.toggle(
      'kiss-ta-above',
      at.top > global.innerHeight - at.bottom,
    );
    list.classList.toggle(
      'kiss-ta-end',
      at.left > global.innerWidth - at.right,
    );
    placeButton(at);
  }

  /**
   * Show the served box's ghost text: grey after an unseen copy of
   * the box's text, over the box.
   */
  function paint() {
    mirror.textContent = '';
    mirror.append(
      make('span', '', served.box.value),
      make('span', 'ghost-text', served.ghost),
    );
    place();
  }

  /** Take the ghost text off the box, and the request on its way back. */
  function dropGhost() {
    clearTimeout(served.timer);
    served.ghost = '';
    paint();
  }

  /**
   * The ghost text of the served box, dropped first when it does not
   * continue the box's text any more: the caret left the end, a list
   * opened, the box is offered nothing since (it was locked: a press
   * of Tab or a swipe comes too late), or the page put another text
   * in the box since the daemon answered (a repaint,
   * `box.value = ...`, tells nobody).
   */
  function freshGhost() {
    const box = served.box;
    if (served.ghost && !(box.value === served.query && continuable())) {
      dropGhost();
    }
    return served.ghost;
  }

  /**
   * The rest is over: ask the daemon how the text goes on, unless it
   * is none to continue any more (a list opened meanwhile, the caret
   * left the end).
   */
  function send() {
    if (continuable()) ask({query: served.box.value, tabId: served.id});
  }

  /** The text changed: what was offered is gone, the next is asked for. */
  function request() {
    dropGhost();
    if (ask && continuable()) served.timer = setTimeout(send, REST);
  }

  /** Mark the row of the list the keys are on. */
  function mark(row, index) {
    row.classList.toggle('sel', index === served.pick);
    row.setAttribute('aria-selected', String(index === served.pick));
  }

  /** Move the mark to row *index* of the list, or to its nearest row. */
  function select(index) {
    const rows = list.querySelectorAll('.ac-item');
    served.pick = Math.max(0, Math.min(index, rows.length - 1));
    rows.forEach(mark);
    rows[served.pick].scrollIntoView({block: 'nearest'});
  }

  /** Add the row of *address* to the list, what is typed of it in bold. */
  function addRow(address, index) {
    const query = served.span.query;
    const from = address.toLowerCase().indexOf(query);
    const row = make('div', 'ac-item');
    const icon = make('span', 'ac-icon');
    const text = make('span', 'ac-text');
    row.setAttribute('role', 'option');
    row.dataset.text = address;
    icon.innerHTML = PERSON;
    text.append(
      address.slice(0, from),
      make('strong', 'ac-hl', address.slice(from, from + query.length)),
      address.slice(from + query.length),
    );
    row.append(icon, text);
    if (!index) row.appendChild(make('span', 'ac-hint', 'tab'));
    list.appendChild(row);
  }

  /**
   * The word at the caret of the served box with the addresses that
   * fit in its place; null when there is none, after Escape, and
   * while the box is offered nothing.
   */
  function fitting() {
    const box = served.box;
    if (busy(box) || served.dismissed) return null;
    return mention(box.value, box.selectionStart, room(box));
  }

  /**
   * List the addresses the word at the caret of the served box can
   * become, one of them marked; no list when there is none.
   *
   * @returns {boolean} Whether the list is for the word the list
   *     before it was for.
   */
  function listPeople() {
    const was = served.span;
    const marked = was && was.people[served.pick];
    const found = fitting();
    served.span = found;
    list.hidden = !found;
    list.textContent = '';
    if (!found) return false;
    const keys = make('div', 'ac-footer');
    keys.innerHTML = KEYS;
    list.appendChild(make('div', 'ac-section', 'People'));
    found.people.forEach(addRow);
    list.appendChild(keys);
    // The mark stays on its address while the list is for the same
    // word (the users were sent again, the caret was put where it
    // was); another word's list is marked at its first address, as is
    // one that lost the marked address.
    const same =
      !!was &&
      was.start === found.start &&
      was.word === found.word &&
      was.query === found.query;
    select(same ? found.people.indexOf(marked) : 0);
    return same;
  }

  /**
   * Put *text* in place of the served box's text from *start* to
   * *end*, as far as the box takes it, the caret after it, and tell
   * the page as a keystroke does.
   */
  function put(start, end, text) {
    const box = served.box;
    const kept = box.value.length - (end - start);
    const fits =
      box.maxLength < 0 ? text : head(text, Math.max(0, box.maxLength - kept));
    box.setRangeText(fits, start, end, 'end');
    box.dispatchEvent(new global.Event('input', {bubbles: true}));
  }

  /** Take the ghost text: it is the box's text now. */
  function takeGhost() {
    const end = served.box.value.length;
    put(end, end, served.ghost);
  }

  /**
   * Take *address* for the word the list completes, as the box has
   * that word now.  None is taken for a word the page changed since
   * the list opened, before the caret or after it (a repaint,
   * `box.value = ...`, tells nobody: the list is the new text's from
   * then on, or closes), for an address that word cannot become any
   * more, and in a box that is offered nothing since (a press on
   * what it was offered before it was locked comes too late).  A
   * message goes on after a space; a name or a search ends with the
   * address.
   */
  function take(address) {
    const same = listPeople();
    const box = served.box;
    const span = served.span;
    if (!same || span.people.indexOf(address) < 0) return;
    const prose = box.tagName === 'TEXTAREA';
    const gap = prose && !/^\s/.test(box.value.slice(span.end)) ? ' ' : '';
    put(span.start, span.end, address + gap);
  }

  /**
   * Escape: the list and the ghost text go, and what the daemon has
   * yet to answer stays away until the next keystroke.
   */
  function dismiss() {
    served.dismissed = true;
    list.hidden = true;
    dropGhost();
  }

  /**
   * Say on the button what a press of it does, in the composer's
   * words, and in its tooltip which keys do the same; off, it is
   * struck through.
   */
  function paintButton() {
    const on = enabled(served.kind);
    const label = on ? 'Turn off autocomplete' : 'Turn on autocomplete';
    button.classList.toggle('is-off', !on);
    button.dataset.tooltip = label + ' (Ctrl+Space)';
    button.setAttribute('aria-label', label);
  }

  /**
   * The setting of the served box's kind changed, by the button or in
   * another window: the button follows; turned off, the ghost text
   * goes, and turned on, it is asked for at once.  The list of
   * addresses stays.
   */
  function applySetting() {
    paintButton();
    request();
  }

  /** Hide the layer: no box is served. */
  function hideLayer() {
    layer.hidden = true;
  }

  /**
   * Hide the layer with *hide*: at once for all the page reads of it,
   * while a picture of it fades out where it stands (leavePicture).
   */
  function leave(hide) {
    leavePicture();
    hide();
  }

  /** *el* was just shown: it fades in where the page has its presence helper. */
  function come(el) {
    if (global.KissPresence) global.KissPresence.come(el);
  }

  /** The box lost the keyboard, or left the page: nothing is shown. */
  function close() {
    if (!served) return;
    clearTimeout(served.timer);
    served = null;
    leave(hideLayer);
    list.hidden = true;
    locks.disconnect();
    changes.disconnect();
    unfollow();
  }

  /**
   * Serve *box*, which has the keyboard, when it is a box to serve:
   * the layer is the last of the page again (over what was added
   * since, a notification included; raise) and copies how the box
   * sets its text.
   */
  function serve(box) {
    close();
    if (!claims(box)) return;
    const style = global.getComputedStyle(box);
    count += 1;
    served = {
      box: box,
      kind: box.dataset.autocomplete || kindOf(box),
      id: ASKER + count,
      // The ghost text and the text of the box it continues, the
      // request that waits for the typing to rest, and whether Escape
      // sent the next answer away.
      ghost: '',
      query: '',
      timer: 0,
      dismissed: false,
      // The word the list completes (mention) and the marked row.
      span: null,
      pick: 0,
      // The widths of the box's left and right borders together.
      borders:
        parseFloat(style.borderLeftWidth) + parseFloat(style.borderRightWidth),
    };
    for (const name of COPIED) {
      mirror.style.setProperty(name, style.getPropertyValue(name));
    }
    mirror.classList.toggle('kiss-ta-line', box.tagName === 'INPUT');
    raise();
    layer.hidden = false;
    paintButton();
    paint();
    locks.observe(box, {
      attributeFilter: ['aria-activedescendant', 'readonly', 'maxlength'],
    });
    changes.observe(doc, {
      subtree: true,
      childList: true,
      attributes: true,
      characterData: true,
    });
    follow(box);
    come(layer);
  }

  /** An element took the keyboard. */
  function onFocusIn(e) {
    serve(e.target);
  }

  /**
   * What the served box is offered follows its text and whether it is
   * offered anything (busy): the list for the word at its caret, and
   * the ghost text the daemon is asked for next.
   */
  function refresh() {
    listPeople();
    request();
  }

  /**
   * The text of the served box changed.  Heard before the box's own
   * listeners, whatever they keep from the page; a list of its own
   * that the box opens for the text is heard of right after (locks).
   */
  function onInput(e) {
    if (!served || e.target !== served.box) return;
    served.dismissed = false;
    refresh();
  }

  /**
   * What a key press is called here: the key's name, "Ctrl+" before
   * it when Control alone is held with it, and nothing when any other
   * modifier is.
   */
  function chord(e) {
    if (e.shiftKey || e.altKey || e.metaKey) return '';
    return (e.ctrlKey ? 'Ctrl+' : '') + e.key;
  }

  /**
   * A key in the served box, heard before the box's own listeners.
   * Ctrl+Space is the button's wherever the button shows.  The
   * arrows, Tab and Enter are the list's while it is open, Tab takes
   * the ghost text, Escape sends both away, and the page gets none of
   * these.  Any other key drops the ghost text and is the page's, as
   * is every other key held with a modifier, one an input method
   * takes for the text it composes, and every key of a box that is
   * offered nothing (busy).
   */
  function onKeyDown(e) {
    if (!served || e.target !== served.box || away()) return;
    if (e.isComposing || e.keyCode === 229) return;
    const key = chord(e);
    if (key !== 'Ctrl+ ' && busy(served.box)) return;
    const listed = !list.hidden;
    if (key === 'Ctrl+ ') {
      toggle();
    } else if (listed && (key === 'ArrowDown' || key === 'ArrowUp')) {
      select(served.pick + (key === 'ArrowDown' ? 1 : -1));
    } else if (listed && (key === 'Tab' || key === 'Enter')) {
      take(served.span.people[served.pick]);
    } else if (key === 'Tab' && freshGhost()) {
      takeGhost();
    } else if (key === 'Escape') {
      const shown = listed || served.ghost;
      dismiss();
      if (!shown) return;
    } else {
      if (e.key !== 'Tab') dropGhost();
      return;
    }
    e.preventDefault();
    e.stopPropagation();
  }

  /**
   * The caret moved without a keystroke (a click, an arrow key): the
   * list follows the word it is in now, and ghost text goes once the
   * caret no longer ends the text.
   */
  function onSelectionChange() {
    if (!served) return;
    if (!list.hidden) listPeople();
    freshGhost();
  }

  /** The daemon's `ghost` answer to the served box's last request. */
  function onMessage(e) {
    const ev = e.data;
    if (!served || (e.source && e.source !== global)) return;
    if (!ev || ev.type !== 'ghost' || ev.tabId !== served.id) return;
    const box = served.box;
    if (ev.query !== box.value || !continuable()) return;
    const offer = String(ev.suggestion || '');
    // A box of one line takes the first line of what is offered.
    const line = box.tagName === 'INPUT' ? offer.split('\n')[0] : offer;
    served.ghost = head(line, room(box));
    served.query = box.value;
    paint();
    // No keystroke brings the daemon's answer: it fades in.
    if (served.ghost) come(mirror.lastChild);
  }

  /** The setting changed in another window of this browser. */
  function onStorage(e) {
    if (served && e.key === SETTING + served.kind) applySetting();
  }

  /**
   * The button, or Ctrl+Space in the box: turn the ghost text of the
   * served box's kind off, or on again.
   */
  function toggle() {
    try {
      global.localStorage.setItem(
        SETTING + served.kind,
        enabled(served.kind) ? 'off' : 'on',
      );
    } catch (_e) {
      // This browser keeps no setting: the ghost text stays on.
    }
    applySetting();
  }

  /**
   * A press on the layer (its button, a row of its list) is the
   * layer's alone: heard before the page's listeners and kept from
   * all that come after this file's, so what the page closes on a
   * press outside it (a list of models, a menu, a sheet of settings)
   * stays open, and the keyboard stays in the box.  The click turns
   * the ghost text off or on, or takes the address of the row.
   */
  function onPress(e) {
    if (!served || !e.composedPath().includes(layer)) return;
    e.stopImmediatePropagation();
    if (e.type === 'mousedown') e.preventDefault();
    if (e.type !== 'click') return;
    const row = e.target.closest('.ac-item');
    if (row) take(row.dataset.text);
    else if (button.contains(e.target)) toggle();
  }

  /**
   * A finger went down.  A swipe is one finger's: a second one on the
   * screen (a pinch, a rest of the palm) ends what the first began.
   */
  function onTouchStart(e) {
    const touch = e.touches[0];
    finger =
      e.touches.length === 1
        ? {x: touch.clientX, y: touch.clientY, ghost: served && served.ghost}
        : null;
  }

  /**
   * A finger left the served box: a swipe to the right takes the ghost
   * text and is the box's alone: its default prevented, it is no swipe
   * of the page (mobileSwipe.js, which still hears the lift and lets
   * go of the card the finger drew along).  The swipe is
   * that of the one finger that went down, over the ghost text shown
   * since then: the lift of another finger moved nothing, and a ghost
   * text that came under the finger was not what it swiped at.
   */
  function onTouchEnd(e) {
    const from = finger;
    finger = null;
    if (!from || !served || e.target !== served.box) return;
    if (!freshGhost() || served.ghost !== from.ghost) return;
    const dx = e.changedTouches[0].clientX - from.x;
    const dy = e.changedTouches[0].clientY - from.y;
    if (dx < SWIPE || dx < Math.abs(dy)) return;
    e.preventDefault();
    takeGhost();
  }

  /** Whether a change of the page is one outside this file's layer. */
  function elsewhere(record) {
    return !layer.contains(record.target);
  }

  /**
   * The page changed while a box is served.  A box that was marked as
   * nobody's to serve is served no longer, and what waited to be sent
   * of it is not; else, unless this file's layer alone changed, the
   * box may lie elsewhere now.
   */
  function onChanged(records) {
    if (barred(served.box)) close();
    else if (records.some(elsewhere)) onMoved();
  }

  /**
   * The page may have moved the served box: the box's text or a pane
   * around it scrolled, the window was resized, the page changed, a
   * picture came in, the pointer went over something that grows
   * under it, an animation began or ended (no one event tells them
   * all).  The layer follows in the next frame, once for all that
   * happened until then.
   */
  function onMoved() {
    if (!served || following) return;
    following = true;
    global.requestAnimationFrame(settle);
  }

  /**
   * The frame after the page moved: the layer lies over the box
   * again, and looks again in the next frame while the box moves on:
   * it lay elsewhere in this frame, or an animation carries it
   * (gliding: the first frame of a glide shows the box where it was).
   * A layer that is away is not shown and follows nothing: onSeen
   * lays it over the box that is back in view.
   */
  function settle() {
    following = false;
    if (!served || away()) return;
    const was = layer.style.cssText;
    place();
    if (layer.style.cssText !== was || gliding()) onMoved();
  }

  global.addEventListener('focusin', onFocusIn, true);
  global.addEventListener('focusout', close, true);
  global.addEventListener('keydown', onKeyDown, true);
  global.addEventListener('input', onInput, true);
  global.addEventListener('pointerdown', onPress, true);
  global.addEventListener('mousedown', onPress, true);
  global.addEventListener('click', onPress, true);
  global.addEventListener('message', onMessage);
  global.addEventListener('storage', onStorage);
  global.addEventListener('touchstart', onTouchStart, {
    capture: true,
    passive: true,
  });
  global.addEventListener('touchend', onTouchEnd, true);
  for (const moved of [
    'scroll',
    'resize',
    'load',
    'pointerover',
    'pointerout',
    'transitionstart',
    'transitionend',
    'animationstart',
    'animationend',
  ]) {
    global.addEventListener(moved, onMoved, true);
  }
  doc.addEventListener('selectionchange', onSelectionChange);

  global.TextAutocomplete = {
    setPeople: setPeople,
    mention: mention,
    connect: connect,
    // The icon of an address in a list, for the composer's.
    personIcon: PERSON,
  };
  // textAutocomplete-coverage:end

  // What follows needs the layout and the animations of a real
  // browser, which jsdom has none of: where an element is, what is
  // under a point, how much of a box is in view, a picture that fades
  // (src/kiss/tests/webapp/test_text_autocomplete.py measures it in
  // Chromium).

  // The button's side at most, in px (the composer's), and at least.
  const SIDE = 24;
  const SMALL = 14;
  // How much of the served box must be in view for the layer to show:
  // all but a sliver (an edge of the box under the border of its pane,
  // or a part of a pixel the browser rounds away, takes no layer from
  // a box that is all there to the eye).
  const IN_VIEW = 0.9;

  // Tells how much of the served box is in view: none of a box that
  // left the page or is not displayed, a part of one that scrolled
  // under the edge of its list.
  const seen =
    typeof global.IntersectionObserver === 'function'
      ? new global.IntersectionObserver(onSeen, {threshold: [0, IN_VIEW]})
      : null;

  /**
   * The layer floats over the page and nothing cuts it: while less of
   * the box it lies over is in view than IN_VIEW says, it is not
   * shown, and the box is offered nothing (busy).
   */
  function onSeen(entries) {
    const last = entries[entries.length - 1];
    const gone = last.intersectionRatio < IN_VIEW;
    if (!served || last.target !== served.box || gone === away()) return;
    if (gone) {
      leave(sendAway);
    } else {
      layer.classList.remove('kiss-ta-away');
      come(layer);
    }
    // Puts the layer where the box is now (settle left it meanwhile).
    refresh();
  }

  /** Hide the layer while too little of the served box is in view. */
  function sendAway() {
    layer.classList.add('kiss-ta-away');
  }

  /**
   * Whether the elements around *box* cut so much of it off that the
   * layer is not to show (IN_VIEW): a list that scrolled the box
   * under its edge, a panel that folded over it.  The observer tells
   * the same, but only after the frame is drawn (onSeen).  An element
   * cuts the box when it lets nothing overflow it and the box is laid
   * out in it: the element a box of `position: absolute` is placed in
   * is its `offsetParent`, a box of `position: fixed` is in none, and
   * an element that makes no block of its own cuts nothing.  The
   * elements' outer edges are taken, and a box that has no area is
   * cut only where it lies beyond one of them, so that no box the
   * observer has in view is called cut.
   */
  function cut(box) {
    const at = box.getBoundingClientRect();
    let left = at.left;
    let top = at.top;
    let right = at.right;
    let bottom = at.bottom;
    for (let el = box; el;) {
      const position = global.getComputedStyle(el).position;
      if (position === 'fixed') break;
      el = position === 'absolute' ? el.offsetParent : el.parentElement;
      if (!el || el === doc.body) break;
      const style = global.getComputedStyle(el);
      if (style.display === 'inline' || style.display === 'contents') continue;
      const its = el.getBoundingClientRect();
      if (style.overflowX !== 'visible') {
        left = Math.max(left, its.left);
        right = Math.min(right, its.right);
      }
      if (style.overflowY !== 'visible') {
        top = Math.max(top, its.top);
        bottom = Math.min(bottom, its.bottom);
      }
    }
    const whole = at.width * at.height;
    const inside = Math.max(0, right - left) * Math.max(0, bottom - top);
    return right < left || bottom < top || inside < IN_VIEW * whole;
  }

  /**
   * Put the layer where the served box is (lay), unless the box was
   * just cut off there (cut) or is not drawn at all (it left the
   * page, a panel around it is not displayed, and it is measured at
   * the window's corner): the layer does not go on with a box that
   * left its list, over whatever the page shows where the box is laid
   * out now.  It stays where the box was last seen, and leaves there
   * once the observer tells that the box is gone (onSeen).  Every way
   * to the layer's place goes through here: a frame after the page
   * moved (settle), and what repaints the layer (paint).  A browser
   * that cannot tell what is in view lays the layer wherever the box
   * is.
   */
  function place() {
    const box = served.box;
    if (seen && (!box.getClientRects().length || cut(box))) return;
    lay();
  }

  /**
   * Whether an animation is on its way on the served box or on what
   * holds it: the box may be drawn elsewhere in the next frame
   * although the page tells nothing then (a glide a script started
   * fires no event, and none of its frames changes the page).  A
   * browser that cannot list its animations follows the box by what
   * the page tells alone.
   */
  function gliding() {
    return Boolean(doc.getAnimations) && doc.getAnimations().some(carries);
  }

  /**
   * Whether *animation* is a glide of the served box or of what holds
   * it: one that runs and ends.  One that never ends (the app's
   * backdrop drifts for as long as a task runs, a pulse) is none: the
   * layer would look again in every frame for as long as it runs.
   */
  function carries(animation) {
    const effect = animation.effect;
    return (
      animation.playState === 'running' &&
      effect.getComputedTiming().endTime !== Infinity &&
      effect.target.contains(served.box)
    );
  }

  /**
   * The layer is about to be hidden (leave): its picture stays where
   * it stands, a copy of all it shows (the ghost text, the button, the
   * open list) that fades out and is gone (KissPresence.remove of
   * media/main.js, which loads after this file and is therefore
   * looked up here; the helper closes the copy off from the pointer,
   * the keyboard and a screen reader, and nothing in it has an id).
   * The layer itself is free at once: what it is told from then on (a
   * box to lie over, a text to show, a list to close) changes nothing
   * of the picture, and it comes to its next box from nothing.  The
   * picture sets out as the layer is seen, scrolled as far: where the
   * layer or its ghost text still fade in, their copies go on from
   * there (KissPresence.follow), and the list does not fade in again
   * as one that opens does.  It is the last of the page, as the layer
   * was when it came (raise).  No picture on a page without the
   * helper, where nothing may animate, and of a layer that is not
   * shown.
   */
  function leavePicture() {
    const presence = global.KissPresence;
    if (!presence || presence.atOnce(layer) || layer.hidden || away()) return;
    const picture = layer.cloneNode(true);
    const [text, , rows] = picture.children;
    picture.setAttribute('aria-hidden', 'true');
    rows.style.opacity = global.getComputedStyle(list).opacity;
    rows.style.animation = 'none';
    doc.body.appendChild(picture);
    text.scrollTop = mirror.scrollTop;
    text.scrollLeft = mirror.scrollLeft;
    rows.scrollTop = list.scrollTop;
    presence.follow(text.lastChild, mirror.lastChild);
    presence.follow(picture, layer);
    presence.remove(picture);
  }

  /**
   * Make the layer the last of the page, but for the pictures it left
   * at the page's end (leavePicture): they stay after it, so that a
   * page that looks for the layer or a part of it finds the layer's
   * own first.
   */
  function raise() {
    let last = doc.body.lastElementChild;
    while (last && last.matches('.kiss-ta-layer[data-leaving]')) {
      last = last.previousElementSibling;
    }
    if (last === layer) return;
    doc.body.insertBefore(layer, last ? last.nextSibling : doc.body.firstChild);
  }

  /**
   * Watch how much of *box* is in view while it is served.  A box
   * that takes the keyboard cut off (cut) has no layer until it is in
   * view: place laid none over it.
   */
  function follow(box) {
    layer.classList.toggle('kiss-ta-away', seen !== null && cut(box));
    if (seen) seen.observe(box);
  }

  /** The box is served no longer. */
  function unfollow() {
    if (seen) seen.disconnect();
  }

  /** Whether the copy of the box's text reaches into *spot* of the window. */
  function textIn(spot) {
    const range = doc.createRange();
    range.selectNodeContents(mirror.firstChild);
    if (typeof range.getClientRects !== 'function') return false;
    for (const rect of range.getClientRects()) {
      if (
        rect.right > spot.left &&
        rect.left < spot.right &&
        rect.bottom > spot.top &&
        rect.top < spot.bottom
      )
        return true;
    }
    return false;
  }

  /** The button or link at a point of the window, else whatever is there. */
  function controlAt(x, y) {
    if (typeof doc.elementFromPoint !== 'function') return null;
    const top = doc.elementFromPoint(x, y);
    return top && (top.closest('button, a, [role="button"]') || top);
  }

  /**
   * Put the button over the right end of the served box, *at* in the
   * window: in the middle of a box of one line, in the top corner of
   * a taller one, left of the box's scroll bar and of what the page
   * keeps over the box's end (a button that clears a search).  The
   * ghost text is cut where the button starts.  Where the box's own
   * text reaches under it, the button moves out, over the box's
   * corner, or under it at the top of the window.
   */
  function placeButton(at) {
    const box = served.box;
    const side = Math.max(SMALL, Math.min(SIDE, at.height - 4));
    const top =
      box.tagName === 'INPUT' ? (at.height - side) / 2 : box.clientTop + 2;
    let right = at.width - box.clientLeft - box.clientWidth + 2;
    // The button itself is no answer to what is under its place.
    button.style.pointerEvents = 'none';
    for (let tries = 0; tries < 3; tries += 1) {
      const over = controlAt(
        at.right - right - side / 2,
        at.top + top + side / 2,
      );
      if (!over || over === box) break;
      const its = over.getBoundingClientRect();
      // Something that covers the box (a menu) is in nobody's way.
      if (its.left <= at.left || its.width > at.width / 2) break;
      // For a finger the control takes its presses in a box that
      // begins before its rect (its ::before, "Touch targets" of
      // main.css): the button stands before that.
      const reach = parseFloat(global.getComputedStyle(over, '::before').left);
      right = at.right - its.left - Math.min(0, reach || 0) + 2;
    }
    button.style.pointerEvents = '';
    const spot = {
      left: at.right - right - side,
      right: at.right - right,
      top: at.top + top,
      bottom: at.top + top + side,
    };
    const out = textIn(spot);
    // The corner of the copy that lies under the button, down to the
    // button's lower edge; all of the height of a box of one line.
    const cutX = at.width - right - side + 'px';
    const cutY = (box.tagName === 'INPUT' ? at.height : top + side) + 'px';
    mirror.style.clipPath = out
      ? ''
      : `polygon(0 0, ${cutX} 0, ${cutX} ${cutY}, 100% ${cutY}, 100% 100%, 0 100%)`;
    button.style.width = side + 'px';
    button.style.height = side + 'px';
    button.style.right = (out ? 0 : right) + 'px';
    button.style.top = (out ? (at.top < side ? at.height : -side) : top) + 'px';
  }
})(window);
