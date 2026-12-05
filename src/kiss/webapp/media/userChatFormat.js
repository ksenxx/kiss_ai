// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The text side of the user chat (userChat.js): message text to DOM
// nodes, the edits the composer's formatting buttons and keys make,
// and how times, sizes and names are written.  Every function here
// is a function of its arguments: nothing is kept, nothing is sent.
//
//   UserChatFormat.render(text, ctx)   -> the <div class="uc-text"> of a
//       message; ctx = {members: ['a@x.org', 'b@y.org'], me: 'a@x.org'}
//   UserChatFormat.outgoing(text)      -> what to send for what was typed
//   UserChatFormat.wrap(edit, open, close), .prefixLines(edit, kind),
//   .link(edit), .newline(edit)        -> the edit a button or key makes;
//       an edit is {value, start, end}, a text box's text and selection
//   UserChatFormat.quote(text)         -> the text as a block quote
//   UserChatFormat.languages()         -> the languages of a snippet
//   UserChatFormat.highlight(el, code, language) -> fill a <code>
//   UserChatFormat.time(ms), .day(ms, now), .dayKey(ms), .stamp(ms),
//   .size(bytes), .duration(seconds), .name(address), .initial(address)
//
// The markup is the one Slack accepts: *bold* (and **bold**),
// _italic_, __underline__, ~strike~, `code`, ``` fenced code with an
// optional language, "> " quotes, "- " and "1. " lists nested by their
// indentation, bare http(s) and mailto links, [label](link),
// :shortcode: emoji, typed emoticons, @mentions of the members, and a
// message that starts with "/me ".  A message of nothing but emoji is
// shown larger.
//
// Safety: message text never becomes markup.  Every node is made with
// createElement / createTextNode, a link gets an href only when it is
// an http, https or mailto address, and what highlight.js returns is
// read token by token (highlight) instead of being assigned as HTML.
// The parser reads a message in time proportional to its length
// whatever it holds, and it never recurses deeper than the nesting
// limits below.

(function (global) {
  'use strict';

  // A quote in a quote in a quote...: deeper "> " are shown as typed.
  const MAX_QUOTE_DEPTH = 4;
  // Lists in lists: a deeper item joins the deepest list there is.
  const MAX_LIST_DEPTH = 6;
  // The most emoji a message of only emoji may hold to be shown larger.
  const MAX_JUMBO = 23;
  // The longest emoticon of the table (">:-(").
  const MAX_EMOTICON = 4;
  const SHRUG = '¯\\_(ツ)_/¯';

  // The languages of a snippet: [id, label, file extension, other
  // names].  The id is highlight.js's; every name here is taken for a
  // language after an opening code fence.
  const LANGUAGES = [
    ['plaintext', 'Plain text', 'txt', 'text'],
    ['bash', 'Shell', 'sh', 'shell', 'zsh'],
    ['c', 'C', 'c'],
    ['cpp', 'C++', 'cpp', 'c++', 'cc'],
    ['csharp', 'C#', 'cs', 'c#'],
    ['css', 'CSS', 'css'],
    ['diff', 'Diff', 'diff', 'patch'],
    ['go', 'Go', 'go', 'golang'],
    ['html', 'HTML', 'html', 'xml'],
    ['java', 'Java', 'java'],
    ['javascript', 'JavaScript', 'js', 'jsx'],
    ['json', 'JSON', 'json'],
    ['kotlin', 'Kotlin', 'kt'],
    ['markdown', 'Markdown', 'md'],
    ['php', 'PHP', 'php'],
    ['python', 'Python', 'py'],
    ['ruby', 'Ruby', 'rb'],
    ['rust', 'Rust', 'rs'],
    ['sql', 'SQL', 'sql'],
    ['swift', 'Swift', 'swift'],
    ['typescript', 'TypeScript', 'ts', 'tsx'],
    ['yaml', 'YAML', 'yaml', 'yml'],
  ];
  const LANGUAGE_NAMES = new Set(
    LANGUAGES.flatMap(entry => [entry[0]].concat(entry.slice(2))),
  );

  const SPACE = /\s/;
  const WORD = /[\p{L}\p{N}_]/u;
  const ACTION = /^\/me\s+(?=\S)/;
  const FENCE = '```';
  const QUOTE = /^>(?: |$|(?=>))/;
  const BULLET = /^(\s*)[-*•]\s+(\S.*)$/;
  const NUMBERED = /^(\s*)(\d{1,9})[.)]\s+(\S.*)$/;
  // :name:, with the skin tone that may follow it: at one place, and
  // everywhere in a word.
  const SHORTCODE = /:([a-z0-9_+-]+):(?::(skin-tone-[2-6]):)?/iy;
  const SHORTCODES = /:([a-z0-9_+-]+):(?::(skin-tone-[2-6]):)?/gi;
  // The hand or the person a skin tone colours, with the selector the
  // tone takes the place of.
  const TONE_BASE = /^(\p{Emoji_Modifier_Base})\uFE0F?/u;
  // A label without brackets, then an http(s) or mailto address whose
  // own parentheses pair up.
  const LABELLED =
    /\[([^[\]]+)\]\(((?:https?:\/\/|mailto:)(?:[^\s()]|\([^\s()]*\))+)\)/iy;
  const BARE_LINK = /(?:https?:\/\/|mailto:)[^\s<>"]+/iy;
  const LINK = /^(?:https?:\/\/|mailto:)\S+$/i;
  // What may end a sentence after an address without belonging to it.
  const LINK_TRAILING = '.,;:!?\'"';
  // An "@" after one of these is part of an address, not a mention.
  const MENTION_BEFORE = /[\p{L}\p{N}_.@-]/u;
  // A name followed by one of these is the start of a longer name.
  const MENTION_AFTER = /^(?:[\p{L}\p{N}_@-]|\.[\p{L}\p{N}])/u;
  const STYLE_TAGS = {
    '*': 'strong',
    '**': 'strong',
    _: 'em',
    __: 'u',
    '~': 's',
    '~~': 's',
  };
  // One emoji as a reader counts them: a flag, a keycap, or a
  // pictograph with its modifiers and whatever it is joined to.
  const EMOJI_UNIT =
    /\p{Regional_Indicator}{2}|[#*0-9]\ufe0f?\u20e3|\p{Extended_Pictographic}[\ufe0f\p{Emoji_Modifier}\u{e0020}-\u{e007f}]*(?:\u200d\p{Extended_Pictographic}[\ufe0f\p{Emoji_Modifier}]*)*/gu;
  // highlight.js's output: its spans, the five entities it writes, text.
  const HIGHLIGHT_TOKEN =
    /<span class="([^"]*)">|<\/span>|&(amp|lt|gt|quot|#x27);|[^<&]+|[<&]/g;
  const ENTITIES = {amp: '&', lt: '<', gt: '>', quot: '"', '#x27': "'"};
  // The prefix of a line of each kind, its indentation captured.
  const LINE_PREFIX = {
    quote: /^()> ?/,
    bullet: /^(\s*)[-*•] /,
    number: /^(\s*)\d+[.)] /,
  };
  // A list item or a quote up to the caret: indentation, marker, text.
  const OPEN_ITEM = /^(\s*)([-*•>]|\d+[.)]) (.*)$/;

  // ---- Names, times and sizes -----------------------------------------

  /**
   * The name a user is shown by: the part of the address before the `@`.
   *
   * @param {string} address The user's e-mail address.
   * @returns {string} The name.
   */
  function name(address) {
    return address.split('@')[0];
  }

  /**
   * The letter of a user's avatar.
   *
   * @param {string} address The user's e-mail address.
   * @returns {string} Its first character in upper case; `?` for an
   *     empty address.
   */
  function initial(address) {
    return Array.from(address.toUpperCase())[0] || '?';
  }

  /**
   * The clock time of a message, as the reader's locale writes it.
   *
   * @param {number} ms Unix milliseconds.
   * @returns {string} E.g. `9:41 PM`.
   */
  function time(ms) {
    return new Date(ms).toLocaleTimeString([], {
      hour: 'numeric',
      minute: '2-digit',
    });
  }

  /**
   * The date and time of a message in full, for a tooltip.
   *
   * @param {number} ms Unix milliseconds.
   * @returns {string} The reader's locale's date and time.
   */
  function stamp(ms) {
    return new Date(ms).toLocaleString();
  }

  /**
   * The calendar day a time falls on where the reader is: two times
   * have the same key exactly when no date divider belongs between
   * them.
   *
   * @param {number} ms Unix milliseconds.
   * @returns {string} `year-month-day` in local time.
   */
  function dayKey(ms) {
    const d = new Date(ms);
    return d.getFullYear() + '-' + (d.getMonth() + 1) + '-' + d.getDate();
  }

  /**
   * The label of a date divider.
   *
   * @param {number} ms Unix milliseconds of a message of that day.
   * @param {number} now Unix milliseconds of the present.
   * @returns {string} `Today`, `Yesterday`, or the weekday and date,
   *     with the year when it is not this one.
   */
  function day(ms, now) {
    const key = dayKey(ms);
    if (key === dayKey(now)) return 'Today';
    const yesterday = new Date(now);
    yesterday.setDate(yesterday.getDate() - 1);
    if (key === dayKey(yesterday.getTime())) return 'Yesterday';
    const d = new Date(ms);
    const parts = {weekday: 'long', month: 'long', day: 'numeric'};
    if (d.getFullYear() !== new Date(now).getFullYear()) parts.year = 'numeric';
    return d.toLocaleDateString([], parts);
  }

  /**
   * The size of a file in the largest unit that keeps it above one.
   *
   * @param {number} bytes The size in bytes.
   * @returns {string} E.g. `512 B`, `1.2 MB`, `25 MB`.
   */
  function size(bytes) {
    if (bytes < 1024) return bytes + ' B';
    const units = ['KB', 'MB', 'GB'];
    let n = bytes / 1024;
    let unit = 0;
    while (Math.round(n) >= 1024 && unit < units.length - 1) {
      n /= 1024;
      unit++;
    }
    const tenths = Math.round(n * 10) / 10;
    return (
      (tenths < 10 ? tenths.toFixed(1) : String(Math.round(n))) +
      ' ' +
      units[unit]
    );
  }

  /**
   * The length of a recording as minutes and seconds.
   *
   * @param {number} seconds The length in seconds.
   * @returns {string} E.g. `1:05`.
   */
  function duration(seconds) {
    const whole = Math.max(0, Math.round(seconds));
    return Math.floor(whole / 60) + ':' + String(whole % 60).padStart(2, '0');
  }

  // ---- Code ------------------------------------------------------------

  /**
   * The languages a snippet can be written in, plain text first.
   *
   * @returns {Array<{id: string, label: string, ext: string}>} Each
   *     with highlight.js's id, the name to show and the extension of
   *     its files.
   */
  function languages() {
    return LANGUAGES.map(entry => ({
      id: entry[0],
      label: entry[1],
      ext: entry[2],
    }));
  }

  /** Whether the word after an opening code fence names a language. */
  function isLanguage(word) {
    return (
      LANGUAGE_NAMES.has(word.toLowerCase()) ||
      Boolean(word && global.hljs && global.hljs.getLanguage(word))
    );
  }

  /**
   * Put `code` in a `<code>` element, coloured by the page's
   * highlight.js when it is loaded and knows the language, as plain
   * text otherwise.  highlight.js returns markup; it is read token by
   * token here and only `<span class>` elements and text are made of
   * it, so nothing in the code can become an element of the page.
   *
   * @param {HTMLElement} el The empty `<code>` element.
   * @param {string} code The code.
   * @param {string} language The language's name; '' for none.
   */
  function highlight(el, code, language) {
    const hljs = global.hljs;
    if (!language || !hljs || !hljs.getLanguage(language)) {
      el.textContent = code;
      return;
    }
    const doc = el.ownerDocument;
    const html = hljs.highlight(code, {language, ignoreIllegals: true}).value;
    let node = el;
    for (const token of html.matchAll(HIGHLIGHT_TOKEN)) {
      if (token[1] !== undefined) {
        const span = doc.createElement('span');
        span.className = token[1];
        node.appendChild(span);
        node = span;
      } else if (token[0] === '</span>') {
        if (node !== el) node = node.parentNode;
      } else {
        node.appendChild(
          doc.createTextNode(token[2] ? ENTITIES[token[2]] : token[0]),
        );
      }
    }
  }

  /** Append a code block of `code` in `language` to `parent`. */
  function appendCode(parent, code, language) {
    const doc = parent.ownerDocument;
    const pre = doc.createElement('pre');
    pre.className = 'uc-code';
    const el = doc.createElement('code');
    el.className = 'hljs';
    highlight(el, code, language);
    pre.appendChild(el);
    parent.appendChild(pre);
  }

  // ---- Inline text -----------------------------------------------------

  /** A `<span>` holding one emoji; its tooltip is what was typed. */
  function emojiSpan(doc, char, typed) {
    const span = doc.createElement('span');
    span.className = 'uc-emoji';
    span.title = typed;
    span.textContent = char;
    return span;
  }

  /** An `<a>` to `url`, which the caller knows to be http(s) or mailto. */
  function anchor(doc, url) {
    const a = doc.createElement('a');
    a.className = 'uc-link';
    a.setAttribute('href', url);
    a.setAttribute('target', '_blank');
    a.setAttribute('rel', 'noopener noreferrer');
    return a;
  }

  /**
   * What can follow an `@`, longest first: every member by address
   * and, when no other member has the same, by the name before the
   * `@`; then the words that mean everybody.
   */
  function mentionNames(members, me) {
    const names = [];
    const locals = members.map(m => name(m.toLowerCase()));
    members.forEach((address, n) => {
      const key = address.toLowerCase();
      const entry = {
        label: '@' + locals[n],
        title: address,
        own: key === me.toLowerCase(),
      };
      names.push(Object.assign({key}, entry));
      if (locals.indexOf(locals[n]) === locals.lastIndexOf(locals[n])) {
        names.push(Object.assign({key: locals[n]}, entry));
      }
    });
    for (const word of ['channel', 'everyone', 'here']) {
      names.push({
        key: word,
        label: '@' + word,
        title: 'Everyone in this conversation',
        own: true,
      });
    }
    return names.sort((a, b) => b.key.length - a.key.length);
  }

  /** The emoticon that is the whole word starting at `i`, if any. */
  function emoticonAt(doc, s, i, end) {
    let j = i;
    while (j < end && j - i < MAX_EMOTICON && !SPACE.test(s[j])) j++;
    if (j < s.length && !SPACE.test(s[j])) return null;
    const typed = s.slice(i, j);
    const char = global.UserChatEmoji.emoticon(typed);
    return char ? {node: emojiSpan(doc, char, typed), end: j} : null;
  }

  /** `code` or ```code``` starting at `i`: nothing inside is markup. */
  function codeSpan(doc, s, i, end) {
    const fence = s.startsWith(FENCE, i) ? FENCE : '`';
    const inner = i + fence.length;
    const close = s.indexOf(fence, inner);
    if (close <= inner || close + fence.length > end) return null;
    const node = doc.createElement('code');
    node.className = 'uc-code-inline';
    node.textContent = s.slice(inner, close);
    return {node, end: close + fence.length};
  }

  /** [label](address) starting at `i`; the label may be styled. */
  function labelledLink(doc, s, i, end, names) {
    LABELLED.lastIndex = i;
    const m = LABELLED.exec(s);
    if (!m || LABELLED.lastIndex > end) return null;
    const node = anchor(doc, m[2]);
    inline(node, s, i + 1, i + 1 + m[1].length, names, true);
    return {node, end: i + m[0].length};
  }

  /**
   * `url` without the punctuation of the sentence around it: a final
   * full stop, comma, ... and a closing parenthesis the address does
   * not open itself.
   */
  function trimLink(url) {
    let opens = 0;
    let closes = 0;
    for (const c of url) {
      if (c === '(') opens++;
      else if (c === ')') closes++;
    }
    let n = url.length;
    while (n > 0) {
      const c = url[n - 1];
      if (c === ')' && closes > opens) closes--;
      else if (!LINK_TRAILING.includes(c)) break;
      n--;
    }
    return url.slice(0, n);
  }

  /** A bare http(s) or mailto address starting at `i`. */
  function autolink(doc, s, i, start, end) {
    if (i > start && WORD.test(s[i - 1])) return null;
    BARE_LINK.lastIndex = i;
    const m = BARE_LINK.exec(s);
    if (!m) return null;
    const url = trimLink(m[0].slice(0, end - i));
    if (!LINK.test(url)) return null;
    const node = anchor(doc, url);
    node.textContent = url;
    return {node, end: i + url.length};
  }

  /**
   * The emoji of the shortcode `code` in the skin tone of the
   * shortcode `toneCode` (none when it is not given); '' when no
   * emoji is called `code`.  The tone goes right after the hand or
   * the person it colours; an emoji that takes no tone is followed by
   * the tone's own square, as in Slack.
   */
  function emojiOf(code, toneCode) {
    const emoji = global.UserChatEmoji;
    const char = emoji.find(code);
    const tone = toneCode ? emoji.find(toneCode) : '';
    if (!char || !tone) return char;
    return TONE_BASE.test(char)
      ? char.replace(TONE_BASE, '$1' + tone)
      : char + tone;
  }

  /** :shortcode: starting at `i`, with the skin tone that follows it. */
  function shortcode(doc, s, i, end) {
    SHORTCODE.lastIndex = i;
    const m = SHORTCODE.exec(s);
    if (!m || SHORTCODE.lastIndex > end) return null;
    const char = emojiOf(m[1], m[2]);
    if (!char) return null;
    return {node: emojiSpan(doc, char, m[0]), end: i + m[0].length};
  }

  /** @name starting at `i`, when the name is one of `names`. */
  function mention(doc, s, i, start, end, names) {
    if (i > start && MENTION_BEFORE.test(s[i - 1])) return null;
    for (const who of names) {
      const stop = i + 1 + who.key.length;
      if (stop > end || s.slice(i + 1, stop).toLowerCase() !== who.key) {
        continue;
      }
      if (MENTION_AFTER.test(s.slice(stop, Math.min(stop + 2, end)))) continue;
      const node = doc.createElement('span');
      node.className = who.own ? 'uc-mention uc-mention-own' : 'uc-mention';
      node.title = who.title;
      node.textContent = who.label;
      return {node, end: stop};
    }
    return null;
  }

  /**
   * Where the `marker` that closes a style is, at or after `from`:
   * it follows text, ends a word, and, when it is one character, does
   * not touch another of its kind (that one belongs to a pair).  The
   * end of the range ends a word too, unless the marker that follows
   * it is of the same kind: a style does not nest in itself, so a run
   * of underscores is one style and not one per pair.
   */
  function closer(s, marker, from, end) {
    const n = marker.length;
    let k = s.indexOf(marker, from);
    while (k >= 0 && k + n <= end) {
      const after = s[k + n];
      if (
        !SPACE.test(s[k - 1]) &&
        (k + n === end ? after !== marker[0] : !WORD.test(after)) &&
        (n === 2 || (s[k - 1] !== marker && after !== marker))
      ) {
        return k;
      }
      k = s.indexOf(marker, k + 1);
    }
    return -1;
  }

  /**
   * *bold*, _italic_, __underline__ or ~strike~ starting at `i`.  The
   * marker opens a style only at the start of a word, as the start of
   * the range is.  A marker for which the rest of the range has no
   * closer is noted in `dead`: no later one of its kind can find a
   * closer there either, which keeps the parser from reading the rest
   * of the line once per marker.
   */
  function styled(doc, s, i, start, end, names, inLink, dead) {
    const marker = s[i + 1] === s[i] ? s[i] + s[i] : s[i];
    const inner = i + marker.length;
    if (
      dead.has(marker) ||
      (i > start && WORD.test(s[i - 1])) ||
      inner >= end ||
      SPACE.test(s[inner])
    ) {
      return null;
    }
    const close = closer(s, marker, inner + 1, end);
    if (close < 0) {
      dead.add(marker);
      return null;
    }
    const node = doc.createElement(STYLE_TAGS[marker]);
    inline(node, s, inner, close, names, inLink);
    return {node, end: close + marker.length};
  }

  /** The shrug of "/shrug" starting at `i`: its underscores are text. */
  function shrug(doc, s, i, end) {
    if (!s.startsWith(SHRUG, i) || i + SHRUG.length > end) return null;
    return {node: doc.createTextNode(SHRUG), end: i + SHRUG.length};
  }

  /** The construct that starts at `i`: its node and where it ends. */
  function construct(doc, s, i, start, end, names, inLink, dead) {
    if (i === 0 || SPACE.test(s[i - 1])) {
      const face = emoticonAt(doc, s, i, end);
      if (face) return face;
    }
    switch (s[i]) {
      case '`':
        return codeSpan(doc, s, i, end);
      case '[':
        // Never inside a link: a label holds no bracket.
        return labelledLink(doc, s, i, end, names);
      case ':':
        return shortcode(doc, s, i, end);
      case '@':
        return mention(doc, s, i, start, end, names);
      case '*':
      case '_':
      case '~':
        return styled(doc, s, i, start, end, names, inLink, dead);
      case 'h':
      case 'H':
      case 'm':
      case 'M':
        return inLink ? null : autolink(doc, s, i, start, end);
      case '¯':
        return shrug(doc, s, i, end);
      default:
        return null;
    }
  }

  /**
   * Append the nodes of `s[start:end]`, one line of a message or the
   * inside of a style or of a link's label (`inLink`), to `parent`.
   * For a style, an address and a mention a word starts at `start` and
   * ends at `end`: the markers around the range are not its text.
   */
  function inline(parent, s, start, end, names, inLink) {
    const doc = parent.ownerDocument;
    const dead = new Set();
    let from = start;
    let i = start;
    while (i < end) {
      const found = construct(doc, s, i, start, end, names, inLink, dead);
      if (!found) {
        i++;
        continue;
      }
      if (from < i) parent.appendChild(doc.createTextNode(s.slice(from, i)));
      parent.appendChild(found.node);
      i = from = found.end;
    }
    if (from < end) parent.appendChild(doc.createTextNode(s.slice(from, end)));
  }

  // ---- Blocks ----------------------------------------------------------

  /** Append `lines` as one paragraph, a `<br>` between two lines. */
  function appendParagraph(parent, lines, names) {
    if (!lines.length) return;
    const doc = parent.ownerDocument;
    const p = doc.createElement('p');
    lines.forEach((line, n) => {
      if (n) p.appendChild(doc.createElement('br'));
      inline(p, line, 0, line.length, names, false);
    });
    parent.appendChild(p);
  }

  /**
   * Append the code block whose opening fence is on line `i`; `rest`
   * is that line after the fence.  The block ends at the next fence,
   * or with the text when there is none.  What follows the closing
   * fence on its line is left in `lines` for the caller to read next.
   *
   * @returns {number} The index of the next line to read.
   */
  function appendFence(parent, lines, i, rest) {
    let language = '';
    const code = [];
    let line = rest;
    let j = i;
    if (!rest.includes(FENCE) && i + 1 < lines.length) {
      if (isLanguage(rest.trim())) language = rest.trim().toLowerCase();
      else if (rest.trim()) code.push(rest);
      j = i + 1;
      line = lines[j];
    }
    for (;;) {
      const close = line.indexOf(FENCE);
      if (close >= 0) {
        if (close > 0) code.push(line.slice(0, close));
        const after = line.slice(close + FENCE.length);
        appendCode(parent, code.join('\n'), language);
        if (!after.trim()) return j + 1;
        lines[j] = after;
        return j;
      }
      code.push(line);
      j++;
      if (j === lines.length) break;
      line = lines[j];
    }
    appendCode(parent, code.join('\n'), language);
    return j;
  }

  /**
   * Append the quote that starts on line `i`: its lines without their
   * "> ", read as a message of their own.
   *
   * @returns {number} The index of the next line to read.
   */
  function appendQuote(parent, lines, i, names, depth) {
    const inner = [];
    let j = i;
    while (j < lines.length && QUOTE.test(lines[j])) {
      inner.push(lines[j].replace(LINE_PREFIX.quote, ''));
      j++;
    }
    const quote = parent.ownerDocument.createElement('blockquote');
    appendBlocks(quote, inner, names, depth + 1);
    parent.appendChild(quote);
    return j;
  }

  /** The list item a line is: indentation, kind, number, text. */
  function listItem(line) {
    const bullet = BULLET.exec(line);
    if (bullet) {
      return {
        indent: bullet[1].replace(/\t/g, '    ').length,
        ordered: false,
        start: 1,
        text: bullet[2],
      };
    }
    const numbered = NUMBERED.exec(line);
    if (!numbered) return null;
    return {
      indent: numbered[1].replace(/\t/g, '    ').length,
      ordered: true,
      start: Number(numbered[2]),
      text: numbered[3],
    };
  }

  /** Start a list for `item` inside `host`. */
  function openList(host, item) {
    const el = host.ownerDocument.createElement(item.ordered ? 'ol' : 'ul');
    if (item.ordered && item.start !== 1) {
      el.setAttribute('start', String(item.start));
    }
    host.appendChild(el);
    return {indent: item.indent, ordered: item.ordered, el, host};
  }

  /**
   * Append the list that starts on line `i`.  `open` holds the lists
   * being filled, the outermost first: an item indented further than
   * the innermost starts a list inside that one's last item, an item
   * of the other kind at the same indentation starts a new list in
   * its place.
   *
   * @returns {number} The index of the next line to read.
   */
  function appendList(parent, lines, i, names) {
    const doc = parent.ownerDocument;
    const open = [];
    let j = i;
    for (; j < lines.length; j++) {
      const item = listItem(lines[j]);
      if (!item) break;
      while (open.length && open[open.length - 1].indent > item.indent) {
        open.pop();
      }
      let top = open[open.length - 1];
      if (top && item.indent > top.indent && open.length < MAX_LIST_DEPTH) {
        top = openList(top.el.lastChild, item);
        open.push(top);
      } else if (
        !top ||
        (item.indent === top.indent && item.ordered !== top.ordered)
      ) {
        const host = top ? top.host : parent;
        open.pop();
        top = openList(host, item);
        open.push(top);
      }
      const li = doc.createElement('li');
      inline(li, item.text, 0, item.text.length, names, false);
      top.el.appendChild(li);
    }
    return j;
  }

  /**
   * Append the blocks of `lines` to `parent`: code blocks, quotes
   * (`depth` deep so far), lists, and paragraphs of everything else,
   * which a blank line separates.
   */
  function appendBlocks(parent, lines, names, depth) {
    let paragraph = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      const fence = line.trimStart().startsWith(FENCE);
      const quote = depth < MAX_QUOTE_DEPTH && QUOTE.test(line);
      if (fence || quote || listItem(line) || !line.trim()) {
        appendParagraph(parent, paragraph, names);
        paragraph = [];
      }
      if (fence) {
        i = appendFence(parent, lines, i, line.trimStart().slice(FENCE.length));
      } else if (quote) {
        i = appendQuote(parent, lines, i, names, depth);
      } else if (listItem(line)) {
        i = appendList(parent, lines, i, names);
      } else {
        if (line.trim()) paragraph.push(line);
        i++;
      }
    }
    appendParagraph(parent, paragraph, names);
  }

  /** `word` with its shortcodes, or the emoticon it is, as emoji. */
  function expandWord(word) {
    return (
      global.UserChatEmoji.emoticon(word) ||
      word.replace(
        SHORTCODES,
        (typed, code, tone) => emojiOf(code, tone) || typed,
      )
    );
  }

  /**
   * The emoji of a message that holds nothing else: between one and
   * MAX_JUMBO of them, typed as emoji, shortcodes or emoticons.
   *
   * @returns {string} The emoji and the spaces between them; '' for a
   *     message that holds anything else.
   */
  function emojiOnly(text) {
    const expanded = text.split(/(\s+)/).map(expandWord).join('').trim();
    const count = (expanded.match(EMOJI_UNIT) || []).length;
    if (count < 1 || count > MAX_JUMBO) return '';
    return expanded.replace(EMOJI_UNIT, '').trim() ? '' : expanded;
  }

  /**
   * The DOM of a message's text.
   *
   * @param {string} text The text as it was sent.
   * @param {{members: Array<string>, me: string}} ctx The addresses of
   *     the conversation's members, which an `@` can name, and the
   *     reader's own, whose mentions are set apart.
   * @returns {HTMLElement} A `<div class="uc-text">`; it also has the
   *     class `uc-action` for a "/me" message and `uc-jumbo` for a
   *     message of nothing but emoji.
   */
  function render(text, ctx) {
    const doc = global.document;
    const root = doc.createElement('div');
    root.className = 'uc-text';
    const action = ACTION.test(text);
    const body = action ? text.replace(ACTION, '') : text;
    if (action) root.classList.add('uc-action');
    const emoji = emojiOnly(body);
    if (emoji) {
      root.classList.add('uc-jumbo');
      const p = doc.createElement('p');
      p.textContent = emoji;
      root.appendChild(p);
      return root;
    }
    const names = mentionNames(ctx.members, ctx.me);
    appendBlocks(root, body.split(/\r\n?|\n/), names, 0);
    return root;
  }

  // ---- The composer's edits --------------------------------------------

  /**
   * What is sent for what was typed: the text without the white space
   * around it, and "/shrug" turned into the shrug after its text.
   *
   * @param {string} text The composer's text.
   * @returns {string} The message text; '' when there is nothing.
   */
  function outgoing(text) {
    const typed = text.trim();
    const shrugged = /^\/shrug(?:\s+([\s\S]*))?$/.exec(typed);
    if (!shrugged) return typed;
    return shrugged[1] ? shrugged[1] + ' ' + SHRUG : SHRUG;
  }

  /**
   * Put `open` and `close` around the selection, or take them away
   * when they are around it already (a formatting button pressed
   * twice).
   *
   * @param {{value: string, start: number, end: number}} edit The text
   *     and its selection.
   * @param {string} open What goes before the selection.
   * @param {string} close What goes after it.
   * @returns {{value: string, start: number, end: number}} The new
   *     text, the same characters selected.
   */
  function wrap(edit, open, close) {
    const before = edit.value.slice(0, edit.start);
    const selected = edit.value.slice(edit.start, edit.end);
    const after = edit.value.slice(edit.end);
    if (before.endsWith(open) && after.startsWith(close)) {
      return {
        value:
          before.slice(0, before.length - open.length) +
          selected +
          after.slice(close.length),
        start: edit.start - open.length,
        end: edit.end - open.length,
      };
    }
    return {
      value: before + open + selected + close + after,
      start: edit.start + open.length,
      end: edit.end + open.length,
    };
  }

  /** Where the line holding position `at` of `value` starts. */
  function lineStart(value, at) {
    return at === 0 ? 0 : value.lastIndexOf('\n', at - 1) + 1;
  }

  /** `line` with the prefix of `kind`, the `n`-th line of the selection. */
  function addPrefix(line, kind, n) {
    if (kind === 'quote') return '> ' + line;
    const bare = line
      .replace(LINE_PREFIX.bullet, '$1')
      .replace(LINE_PREFIX.number, '$1');
    const indent = /^\s*/.exec(bare)[0];
    const marker = kind === 'bullet' ? '- ' : n + 1 + '. ';
    return indent + marker + bare.slice(indent.length);
  }

  /**
   * Make every line the selection touches a quote, a bulleted item or
   * a numbered item, or plain lines again when all of them are of
   * that kind already.
   *
   * @param {{value: string, start: number, end: number}} edit The text
   *     and its selection.
   * @param {string} kind `quote`, `bullet` or `number`.
   * @returns {{value: string, start: number, end: number}} The new
   *     text, the changed lines selected.
   */
  function prefixLines(edit, kind) {
    const from = lineStart(edit.value, edit.start);
    const stop = edit.value.indexOf('\n', edit.end);
    const to = stop < 0 ? edit.value.length : stop;
    const lines = edit.value.slice(from, to).split('\n');
    const prefix = LINE_PREFIX[kind];
    const changed = lines.every(line => prefix.test(line))
      ? lines.map(line => line.replace(prefix, '$1'))
      : lines.map((line, n) => addPrefix(line, kind, n));
    const block = changed.join('\n');
    return {
      value: edit.value.slice(0, from) + block + edit.value.slice(to),
      start: from,
      end: from + block.length,
    };
  }

  /**
   * Make the selection a link: a selected address becomes the target
   * with the caret where its label goes, any other selection becomes
   * the label with a target to type over.
   *
   * @param {{value: string, start: number, end: number}} edit The text
   *     and its selection.
   * @returns {{value: string, start: number, end: number}} The new
   *     text and selection.
   */
  function link(edit) {
    const selected = edit.value.slice(edit.start, edit.end);
    const isLink = LINK.test(selected);
    const text = isLink
      ? '[](' + selected + ')'
      : '[' + selected + '](https://)';
    const at = isLink ? edit.start + 1 : edit.start + selected.length + 3;
    return {
      value:
        edit.value.slice(0, edit.start) + text + edit.value.slice(edit.end),
      start: at,
      end: isLink ? at : at + 'https://'.length,
    };
  }

  /**
   * What a line break does inside a list or a quote: the next line
   * starts with the next marker, and a break on an item without text
   * ends the list instead.
   *
   * @param {{value: string, start: number, end: number}} edit The text
   *     and its selection.
   * @returns {{value: string, start: number, end: number}|null} The
   *     new text and caret; null when the caret is in neither, where
   *     a line break is just that.
   */
  function newline(edit) {
    const from = lineStart(edit.value, edit.start);
    const item = OPEN_ITEM.exec(edit.value.slice(from, edit.start));
    if (!item) return null;
    const after = edit.value.slice(edit.end);
    if (!item[3]) {
      return {value: edit.value.slice(0, from) + after, start: from, end: from};
    }
    const number = /^(\d+)(.)$/.exec(item[2]);
    const marker = number ? Number(number[1]) + 1 + number[2] : item[2];
    const added = '\n' + item[1] + marker + ' ';
    const at = edit.start + added.length;
    return {
      value: edit.value.slice(0, edit.start) + added + after,
      start: at,
      end: at,
    };
  }

  /**
   * A message's text as a block quote, to answer under.
   *
   * @param {string} text The text to quote.
   * @returns {string} Every line after "> ", and a line break.
   */
  function quote(text) {
    return (
      text
        .split('\n')
        .map(line => '> ' + line)
        .join('\n') + '\n'
    );
  }

  global.UserChatFormat = {
    render,
    highlight,
    outgoing,
    wrap,
    prefixLines,
    link,
    newline,
    quote,
    languages,
    name,
    initial,
    time,
    stamp,
    dayKey,
    day,
    size,
    duration,
  };
})(window);
