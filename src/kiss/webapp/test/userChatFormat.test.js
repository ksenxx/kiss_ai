// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// Dates are written for where the reader is: the suite reads them in UTC.
process.env.TZ = 'UTC';

// E2E tests for the text side of the user chat (userChatFormat.js): the
// DOM a message's text becomes (Slack's markup, code blocks, quotes,
// lists, links, emoji, mentions), that nothing in a message becomes
// markup of the page, the edits of the composer's buttons and keys, and
// how names, times and sizes are written.  The real userChatEmoji.js
// and userChatFormat.js are eval'd into a bare jsdom window, after the
// real highlight.min.js where a test colours code.  The one stand-in
// is a `window.hljs` that answers with hostile markup: it is the input
// of the function under test there (highlight).

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const {JSDOM} = require('jsdom');

const MEDIA = path.join(__dirname, '..', 'media');
const SHRUG = '¯\\_(ツ)_/¯';

// The members of the conversation in most tests, and the reader.
const CTX = {
  members: ['alice@x.org', 'bob@y.org', 'bob.smith@y.org', 'me@x.org'],
  me: 'me@x.org',
};

/** The text of a media file, named `sourceUrl` for the coverage gate. */
function media(name, sourceUrl) {
  const src = fs.readFileSync(path.join(MEDIA, name), 'utf8');
  return sourceUrl ? src + '\n//# sourceURL=' + sourceUrl : src;
}

/**
 * A bare page with the real userChatEmoji.js and userChatFormat.js,
 * loaded after the real highlight.min.js when `withHljs` is set.
 */
function makePage(withHljs) {
  const dom = new JSDOM('<!DOCTYPE html><body></body>', {
    runScripts: 'outside-only',
  });
  const win = dom.window;
  if (withHljs) win.eval(media('highlight.min.js'));
  win.eval(media('userChatEmoji.js', 'userchat-emoji.js'));
  win.eval(media('userChatFormat.js', 'userchat-format.js'));
  return win;
}

/** The `<div class="uc-text">` that `text` renders to on `win`. */
function render(win, text, ctx) {
  return win.UserChatFormat.render(text, ctx || CTX);
}

/** Assert what each `[text, markup]` renders to: the inside of its div. */
function assertRenders(win, cases, ctx) {
  for (const [text, expected] of cases) {
    assert.strictEqual(
      render(win, text, ctx).innerHTML,
      expected,
      JSON.stringify(text),
    );
  }
}

/** A value made in the page as one of this realm, for deepStrictEqual. */
function plain(value) {
  return JSON.parse(JSON.stringify(value));
}

/** How many elements deep the deepest element inside `el` is. */
function deepest(el) {
  let most = 0;
  for (const node of el.querySelectorAll('*')) {
    let depth = 0;
    for (let up = node; up !== el; up = up.parentNode) depth++;
    most = Math.max(most, depth);
  }
  return most;
}

/** The names of the elements inside `el`, each once, sorted. */
function tags(el) {
  const names = Array.from(el.querySelectorAll('*'), child => child.tagName);
  return Array.from(new Set(names)).sort();
}

// ---- The markup the parser makes ----------------------------------------

/** A link to `url` around `inner` (the address itself by default). */
function anchor(url, inner) {
  const href = url.replace(/&/g, '&amp;');
  return (
    `<a class="uc-link" href="${href}" target="_blank" ` +
    `rel="noopener noreferrer">${inner || href}</a>`
  );
}

/** One emoji, typed as `typed`. */
function emojiSpan(char, typed) {
  return `<span class="uc-emoji" title="${typed}">${char}</span>`;
}

/** A mention of the member `address`, the reader's `own` or not. */
function mentionSpan(label, address, own) {
  const cls = own ? 'uc-mention uc-mention-own' : 'uc-mention';
  return `<span class="${cls}" title="${address}">@${label}</span>`;
}

/** A code span. */
function codeSpan(text) {
  return `<code class="uc-code-inline">${text}</code>`;
}

/** A code block that is not coloured. */
function codeBlock(text) {
  return `<pre class="uc-code"><code class="hljs">${text}</code></pre>`;
}

// ---- Edits ---------------------------------------------------------------

/**
 * The edit a marked text stands for: `a{b}c` is the text `abc` with
 * `b` selected, `a{}c` the text `ac` with the caret after `a`.
 */
function sel(marked) {
  return {
    value: marked.replace('{', '').replace('}', ''),
    start: marked.indexOf('{'),
    end: marked.indexOf('}') - 1,
  };
}

/** An edit as `sel` takes it: its text with the selection in braces. */
function show(edit) {
  return (
    edit.value.slice(0, edit.start) +
    '{' +
    edit.value.slice(edit.start, edit.end) +
    '}' +
    edit.value.slice(edit.end)
  );
}

// ---- Inline markup -------------------------------------------------------

function testStyles() {
  const win = makePage();
  assert.strictEqual(
    render(win, 'plain *bold* text').outerHTML,
    '<div class="uc-text"><p>plain <strong>bold</strong> text</p></div>',
  );
  assertRenders(win, [
    ['**bold too**', '<p><strong>bold too</strong></p>'],
    [
      '_italic_ and __underlined__',
      '<p><em>italic</em> and <u>underlined</u></p>',
    ],
    [
      '~struck~ and ~~struck too~~',
      '<p><s>struck</s> and <s>struck too</s></p>',
    ],
    // Next to punctuation, around several words, in any script.
    [
      '(*a*), *b c*. _é_ ~日本~',
      '<p>(<strong>a</strong>), <strong>b c</strong>. <em>é</em> <s>日本</s></p>',
    ],
    // Styles in styles.
    [
      '*bold _italic ~struck `code`~_*',
      `<p><strong>bold <em>italic <s>struck ${codeSpan('code')}</s></em></strong></p>`,
    ],
    [
      '**a *b* c** and __a _b_ c__',
      '<p><strong>a <strong>b</strong> c</strong> and <u>a <em>b</em> c</u></p>',
    ],
    // A style that starts and ends where the one around it does.
    [
      '_*a*_ *_a_* _~a~_ ~_a_~ __*a*__ **_a_**',
      '<p><em><strong>a</strong></em> <strong><em>a</em></strong> ' +
        '<em><s>a</s></em> <s><em>a</em></s> <u><strong>a</strong></u> ' +
        '<strong><em>a</em></strong></p>',
    ],
    // A lone marker inside a style is text.
    ['*a * b*', '<p><strong>a * b</strong></p>'],
    // A style ends on the line it starts on.
    ['*a\nb*', '<p>*a<br>b*</p>'],
  ]);
}

function testMarkersThatAreNotMarkup() {
  const win = makePage();
  for (const text of [
    // Inside a word.
    'snake_case_name, 2*3*4 and a~b~c',
    'x *a*b and _a_b',
    // Followed by a space it opens nothing, after one it closes nothing.
    'a * b* and *c *',
    'x * ** _ __ ~ ~~',
    // No closer.
    '*bold and _italic and ~struck',
    // A single marker next to a double one is not its closer.
    '*a** and __a_',
  ]) {
    assert.strictEqual(
      render(win, text).innerHTML,
      '<p>' + text + '</p>',
      JSON.stringify(text),
    );
  }
  assertRenders(win, [
    // Two markers open and close the style; the third one is text.
    ['***x***', '<p><strong>*x</strong>*</p>'],
    ['___x___', '<p><u>_x_</u></p>'],
    // A style does not nest in itself: a run of underscores is one
    // underline, and a pair right before the closing pair is text.
    ['__________', '<p><u>______</u></p>'],
    ['__a __b____', '<p><u>a __b__</u></p>'],
  ]);
}

function testCodeSpans() {
  const win = makePage();
  assertRenders(win, [
    [
      '`code *not bold* :tada: @bob http://x.org`',
      '<p>' + codeSpan('code *not bold* :tada: @bob http://x.org') + '</p>',
    ],
    [
      'a ```three `ticks` _x_``` b',
      '<p>a ' + codeSpan('three `ticks` _x_') + ' b</p>',
    ],
    ['`a` and `b`', `<p>${codeSpan('a')} and ${codeSpan('b')}</p>`],
    // Nothing between two, or no second one.
    ['an empty `` pair', '<p>an empty `` pair</p>'],
    ['an `open one', '<p>an `open one</p>'],
    // A span that the end of a style cuts.
    ['*a `b* c`', '<p><strong>a `b</strong> c`</p>'],
  ]);
}

function testTheShrugStaysAsTyped() {
  const win = makePage();
  assertRenders(win, [
    ['well ' + SHRUG + ' then', '<p>well ' + SHRUG + ' then</p>'],
    ['*' + SHRUG + '*', '<p><strong>' + SHRUG + '</strong></p>'],
    ['a lone ¯ is text', '<p>a lone ¯ is text</p>'],
    // An italic opened right before it ends at its first underscore.
    ['_' + SHRUG, '<p><em>¯\\</em>(ツ)_/¯</p>'],
  ]);
  // What "/shrug" sends is shown as it was sent.
  const sent = win.UserChatFormat.outgoing('/shrug oh well');
  assert.strictEqual(
    render(win, sent).innerHTML,
    '<p>oh well ' + SHRUG + '</p>',
  );
}

function testActionMessage() {
  const win = makePage();
  assert.strictEqual(
    render(win, '/me waves *hard*').outerHTML,
    '<div class="uc-text uc-action"><p>waves <strong>hard</strong></p></div>',
  );
  // "/me" with nothing after it, or as the start of a word, is text.
  for (const text of ['/me', '/me   ', '/meow', 'x /me waves']) {
    assert.strictEqual(
      render(win, text).outerHTML,
      '<div class="uc-text"><p>' + text + '</p></div>',
      JSON.stringify(text),
    );
  }
}

// ---- Blocks --------------------------------------------------------------

function testCodeBlocks() {
  const win = makePage();
  assertRenders(win, [
    // The word after the fence is the language, in any case, not code...
    ['```js\nlet a = 1;\n```', codeBlock('let a = 1;')],
    ['```JS\nlet a = 1;\n```', codeBlock('let a = 1;')],
    // ...unless it names none: then it is the first line of the code.
    ['```foo\nbar\n```', codeBlock('foo\nbar')],
    ['```js let a;\nb\n```', codeBlock('js let a;\nb')],
    // Nothing in a block is markup; its indentation and blank lines stay.
    [
      '```\n*a* :tada:\n  @bob > x\n\n- y\n```',
      codeBlock('*a* :tada:\n  @bob &gt; x\n\n- y'),
    ],
    // A block on one line, with text after it, and two of them.
    [
      '```code``` and *text*',
      codeBlock('code') + '<p> and <strong>text</strong></p>',
    ],
    ['```a``` ```b```', codeBlock('a') + codeBlock('b')],
    // Text before the closing fence is code, text after it is not.
    ['```\na\nb``` after', codeBlock('a\nb') + '<p> after</p>'],
    // A fence that is never closed holds the rest of the message.
    ['```\nopen\nto the end', codeBlock('open\nto the end')],
    ['```js', codeBlock('js')],
    // Between two paragraphs.
    [
      'before\n```\ncode\n```\nafter',
      '<p>before</p>' + codeBlock('code') + '<p>after</p>',
    ],
  ]);
}

function testCodeBlockLanguagesWithHighlightJs() {
  const win = makePage(true);
  assertRenders(win, [
    [
      '```js\nlet a = "<b>";\n```',
      codeBlock(
        '<span class="hljs-keyword">let</span> a = ' +
          '<span class="hljs-string">"&lt;b&gt;"</span>;',
      ),
    ],
    // A language that only highlight.js knows is one too.
    [
      '```lua\nlocal x = 1\n```',
      codeBlock(
        '<span class="hljs-keyword">local</span> x = ' +
          '<span class="hljs-number">1</span>',
      ),
    ],
    // A word neither knows is code, and code without a language is plain.
    ['```foo\nlet a = 1;\n```', codeBlock('foo\nlet a = 1;')],
    ['```\nlet a = 1;\n```', codeBlock('let a = 1;')],
  ]);
}

function testQuotes() {
  const win = makePage();
  assertRenders(win, [
    [
      '> quoted *text*\n> second line\nafter',
      '<blockquote><p>quoted <strong>text</strong><br>second line</p>' +
        '</blockquote><p>after</p>',
    ],
    // A quote is read as a message of its own: lists and code in it.
    [
      '> - item\n> - other\n> ```\n> code\n> ```',
      '<blockquote><ul><li>item</li><li>other</li></ul>' +
        codeBlock('code') +
        '</blockquote>',
    ],
    // Quotes in quotes, with or without a space between the marks.
    [
      '> a\n>> b\n> > c',
      '<blockquote><p>a</p><blockquote><p>b<br>c</p></blockquote></blockquote>',
    ],
    // Four deep at most: deeper marks are shown as typed.
    [
      '>>>> d\n>>>>> e\n>>>>>> f',
      '<blockquote><blockquote><blockquote><blockquote>' +
        '<p>d<br>&gt; e<br>&gt;&gt; f</p>' +
        '</blockquote></blockquote></blockquote></blockquote>',
    ],
    // A mark without a space after it is text, and ">:(" an emoticon.
    ['>text\n>:( grr', `<p>&gt;text<br>${emojiSpan('😠', '>:(')} grr</p>`],
    // A mark alone is an empty line of a quote.
    ['>\n> a', '<blockquote><p>a</p></blockquote>'],
  ]);
}

function testLists() {
  const win = makePage();
  const eight = Array.from(
    {length: 8},
    (_, depth) => ' '.repeat(depth) + '- ' + (depth + 1),
  );
  assertRenders(win, [
    ['- a\n* b\n• c', '<ul><li>a</li><li>b</li><li>c</li></ul>'],
    ['1. a\n2) b', '<ol><li>a</li><li>b</li></ol>'],
    // A numbered list starts at its first number.
    ['3. a\n4. b', '<ol start="3"><li>a</li><li>b</li></ol>'],
    // An item holds inline markup.
    [
      '- *a* :tada:\n- http://x.org',
      `<ul><li><strong>a</strong> ${emojiSpan('🎉', ':tada:')}</li>` +
        `<li>${anchor('http://x.org')}</li></ul>`,
    ],
    // Nested by indentation: two spaces, then four spaces or a tab.
    ['- a\n  - b\n- c', '<ul><li>a<ul><li>b</li></ul></li><li>c</li></ul>'],
    ['- a\n    - b\n\t- c', '<ul><li>a<ul><li>b</li><li>c</li></ul></li></ul>'],
    ['- a\n  5. b', '<ul><li>a<ol start="5"><li>b</li></ol></li></ul>'],
    // Back out past two levels, and to an indentation between two.
    [
      '- a\n  - b\n    - c\n- d',
      '<ul><li>a<ul><li>b<ul><li>c</li></ul></li></ul></li><li>d</li></ul>',
    ],
    [
      '- a\n    - b\n  - c',
      '<ul><li>a<ul><li>b</li></ul><ul><li>c</li></ul></li></ul>',
    ],
    // The other kind at the same level starts a new list in its place.
    [
      '- a\n1. b\n- c',
      '<ul><li>a</li></ul><ol><li>b</li></ol><ul><li>c</li></ul>',
    ],
    [
      '- a\n  1. b\n  - c',
      '<ul><li>a<ol><li>b</li></ol><ul><li>c</li></ul></li></ul>',
    ],
    // Six lists deep at most: a deeper item joins the sixth, whatever
    // its kind; the other kind at the sixth level starts a list there.
    [
      eight.concat('      1. 9', '     1. 10').join('\n'),
      '<ul><li>1<ul><li>2<ul><li>3<ul><li>4<ul><li>5<ul>' +
        '<li>6</li><li>7</li><li>8</li><li>9</li></ul>' +
        '<ol><li>10</li></ol>' +
        '</li></ul></li></ul></li></ul></li></ul></li></ul>',
    ],
    // An item less indented than the first starts a list of its own.
    ['  - a\n- b', '<ul><li>a</li></ul><ul><li>b</li></ul>'],
    // A marker without text, or without a space, is no item.
    ['- \n-x\n1.x\n1234567890. x', '<p>- <br>-x<br>1.x<br>1234567890. x</p>'],
    // A list ends at a blank line and at text.
    [
      'a\n- b\n\n- c\nd',
      '<p>a</p><ul><li>b</li></ul><ul><li>c</li></ul><p>d</p>',
    ],
  ]);
}

function testParagraphs() {
  const win = makePage();
  assertRenders(win, [
    [
      'one\ntwo\n\nthree\n   \nfour',
      '<p>one<br>two</p><p>three</p><p>four</p>',
    ],
    ['  indented *text*', '<p>  indented <strong>text</strong></p>'],
    ['', ''],
    ['\n \n', ''],
    // Lines that another program ended with a carriage return.
    [
      'one\r\ntwo\r\n\r\n- a\r\n- b\rlast',
      '<p>one<br>two</p><ul><li>a</li><li>b</li></ul><p>last</p>',
    ],
  ]);
}

// ---- Links ---------------------------------------------------------------

function testBareLinks() {
  const win = makePage();
  const x = anchor('http://x.org');
  const wiki = anchor('https://en.wikipedia.org/wiki/A_(b)');
  assertRenders(win, [
    [
      'http://x.org and https://y.org/b?q=1&r=2#f and mailto:a@b.org',
      `<p>${x} and ${anchor('https://y.org/b?q=1&r=2#f')} and ` +
        `${anchor('mailto:a@b.org')}</p>`,
    ],
    [
      'HTTP://X.ORG and Mailto:A@B.ORG',
      `<p>${anchor('HTTP://X.ORG')} and ${anchor('Mailto:A@B.ORG')}</p>`,
    ],
    // The punctuation of the sentence around an address is not its own.
    [
      'see http://x.org, http://x.org. "http://x.org" or http://x.org?!',
      `<p>see ${x}, ${x}. "${x}" or ${x}?!</p>`,
    ],
    // Nor is a closing parenthesis the address does not open itself.
    [
      '(https://x.org/a) and https://en.wikipedia.org/wiki/A_(b) and ' +
        '(see https://en.wikipedia.org/wiki/A_(b)).',
      `<p>(${anchor('https://x.org/a')}) and ${wiki} and (see ${wiki}).</p>`,
    ],
    // An address ends at "<", ">" and a quotation mark.
    ['<http://x.org> http://x.org<b>', `<p>&lt;${x}&gt; ${x}&lt;b&gt;</p>`],
    // Inside a word it is none, and a scheme alone is none.  (What is
    // left of an address always starts with the letters of its scheme,
    // so the `n > 0` of trimLink's loop cannot be false.)
    [
      'xhttp://a.b and foo_https://a.b',
      '<p>xhttp://a.b and foo_https://a.b</p>',
    ],
    [
      'http:// and https://. and mailto: and hello mom',
      '<p>http:// and https://. and mailto: and hello mom</p>',
    ],
    // In a style, also right inside its markers.
    [
      '*http://x.org* _http://x.org_ ~see http://x.org~',
      `<p><strong>${x}</strong> <em>${x}</em> <s>see ${x}</s></p>`,
    ],
    // A marker inside an address belongs to the address.
    [
      'http://x.org/a_b_c and http://x.org/*a*',
      `<p>${anchor('http://x.org/a_b_c')} and ${anchor('http://x.org/*a*')}</p>`,
    ],
  ]);
}

function testLabelledLinks() {
  const win = makePage();
  const x = anchor('http://x.org');
  assertRenders(win, [
    [
      '[label](https://x.org) and [mail](mailto:a@b.org)',
      `<p>${anchor('https://x.org', 'label')} and ` +
        `${anchor('mailto:a@b.org', 'mail')}</p>`,
    ],
    // The label is styled as text is; the address may hold parentheses.
    [
      '[*bold* _it_ `c` :tada: @bob](http://y.org/p_(q))',
      '<p>' +
        anchor(
          'http://y.org/p_(q)',
          `<strong>bold</strong> <em>it</em> ${codeSpan('c')} ` +
            `${emojiSpan('🎉', ':tada:')} ${mentionSpan('bob', 'bob@y.org')}`,
        ) +
        '</p>',
    ],
    // An address in a label is text of the label, not a second link.
    [
      '[http://a.b my *mailto:c@d.e*](http://f.g)',
      '<p>' +
        anchor('http://f.g', 'http://a.b my <strong>mailto:c@d.e</strong>') +
        '</p>',
    ],
    ['_[l](http://x.org)_', `<p><em>${anchor('http://x.org', 'l')}</em></p>`],
    // Of brackets in brackets the innermost pair is the label.
    ['[a [b](http://x.org)]', `<p>[a ${anchor('http://x.org', 'b')}]</p>`],
    // No label, no address, or a space between the two: not a link.
    [
      '[](http://x.org) [x]() [x](http://) [x] (http://x.org)',
      `<p>[](${x}) [x]() [x](http://) [x] (${x})</p>`,
    ],
    // A link that the end of a style cuts.
    ['*a [b* c](http://x.org)', `<p><strong>a [b</strong> c](${x})</p>`],
  ]);
  // The attributes of a link, as the page sees them.
  const link = render(win, '[a](https://x.org/?b=1&c=2)').querySelector('a');
  assert.deepStrictEqual(
    Array.from(link.attributes, attr => [attr.name, attr.value]),
    [
      ['class', 'uc-link'],
      ['href', 'https://x.org/?b=1&c=2'],
      ['target', '_blank'],
      ['rel', 'noopener noreferrer'],
    ],
  );
}

function testOnlyHttpAndMailtoAddressesBecomeLinks() {
  const win = makePage();
  for (const text of [
    '[x](javascript:alert(1))',
    '[x](JAVASCRIPT:alert(1))',
    '[x]( javascript:alert(1))',
    '[x](data:text/html,<script>alert(1)</script>)',
    '[x](vbscript:msgbox(1))',
    '[x](file:///etc/passwd)',
    'javascript:alert(1)',
    'vbscript:msgbox(1)',
    'data:text/html;base64,PHNjcmlwdD4=',
    'ftp://x.org/a',
  ]) {
    const el = render(win, text);
    assert.deepStrictEqual(tags(el), ['P'], text);
    assert.strictEqual(el.textContent, text);
  }
}

// ---- Emoji ---------------------------------------------------------------

function testShortcodes() {
  const win = makePage();
  const tada = emojiSpan('🎉', ':tada:');
  assertRenders(win, [
    [
      'hi :tada: and :TADA:',
      `<p>hi ${tada} and ${emojiSpan('🎉', ':TADA:')}</p>`,
    ],
    [
      'an :unknown_one: and 10:30: and :tada',
      '<p>an :unknown_one: and 10:30: and :tada</p>',
    ],
    // With the skin tone that follows it; a tone there is none of is text.
    [
      ':wave::skin-tone-3: :wave::skin-tone-9:',
      `<p>${emojiSpan('👋🏼', ':wave::skin-tone-3:')} ` +
        `${emojiSpan('👋', ':wave:')}:skin-tone-9:</p>`,
    ],
    // The tone goes right after the hand it colours, in place of the
    // selector that says "as a picture"; the person of a joined emoji
    // takes it, not the thing joined to it.
    [
      'up :point_up::skin-tone-3: :astronaut::skin-tone-6:',
      `<p>up ${emojiSpan('\u261d\u{1f3fc}', ':point_up::skin-tone-3:')} ` +
        `${emojiSpan('\u{1f9d1}\u{1f3ff}\u200d\u{1f680}', ':astronaut::skin-tone-6:')}</p>`,
    ],
    // An emoji that takes no tone is followed by the tone's square,
    // and a flag stays whole.
    [
      'no :tada::skin-tone-3: :flag-fr::skin-tone-2:',
      `<p>no ${emojiSpan('🎉🏼', ':tada::skin-tone-3:')} ` +
        `${emojiSpan('🇫🇷🏻', ':flag-fr::skin-tone-2:')}</p>`,
    ],
    // A tone after a name that is no emoji is the tone's square alone.
    [
      ':no_such_one::skin-tone-3:',
      `<p>:no_such_one:${emojiSpan('🏼', ':skin-tone-3:')}</p>`,
    ],
    // One after the other, and inside a word.
    [
      ':smile::tada: a:+1:b',
      `<p>${emojiSpan('😄', ':smile:')}${tada} a${emojiSpan('👍', ':+1:')}b</p>`,
    ],
    ['_:tada:_', `<p><em>${tada}</em></p>`],
    // A shortcode that the end of a style cuts.
    ['_x :a_-b:', '<p><em>x :a</em>-b:</p>'],
  ]);
}

function testEmoticons() {
  const win = makePage();
  const smile = emojiSpan('🙂', ':)');
  assertRenders(win, [
    [
      'hi :) and :-) <3 :D',
      `<p>hi ${smile} and ${emojiSpan('🙂', ':-)')} ` +
        `${emojiSpan('\u2764\ufe0f', '<3')} ${emojiSpan('😄', ':D')}</p>`,
    ],
    // Only as a word of its own.
    ['foo:) :)bar :). (:) :-))', '<p>foo:) :)bar :). (:) :-))</p>'],
    // At the start and at the end of a line; the longest there is.
    ['ok :)\n>:-( no', `<p>ok ${smile}<br>${emojiSpan('😠', '>:-(')} no</p>`],
    // A word of a styled phrase is one; what touches a marker is not.
    [
      '*a :) b* and *:)*',
      `<p><strong>a ${smile} b</strong> and <strong>:)</strong></p>`,
    ],
  ]);
}

function testJumbo() {
  const win = makePage();
  assert.strictEqual(
    render(win, '🎉').outerHTML,
    '<div class="uc-text uc-jumbo"><p>🎉</p></div>',
  );
  assert.strictEqual(
    render(win, '/me :tada:').outerHTML,
    '<div class="uc-text uc-action uc-jumbo"><p>🎉</p></div>',
  );
  const family = '👨\u200d👩\u200d👧\u200d👦';
  const england = '🏴\u{e0067}\u{e0062}\u{e0065}\u{e006e}\u{e0067}\u{e007f}';
  const mixed = ['🇺🇸', '1\ufe0f\u20e3', '#\u20e3', family, england, '👋🏼'];
  const jumbo = [
    // Shortcodes and emoticons count; the white space between stays.
    [':tada: :) <3', '🎉 🙂 \u2764\ufe0f'],
    ['  :tada:\n\n:smile: 🎉  ', '🎉\n\n😄 🎉'],
    // A toned hand typed as two shortcodes is one emoji, toned as in
    // a sentence.
    [':point_up::skin-tone-3: :wave::skin-tone-5:', '\u261d\u{1f3fc} 👋🏾'],
    // A flag, a keycap, a joined family and a toned hand are one each:
    // six of them, and 23 in all.
    [mixed.join(' '), mixed.join(' ')],
    [mixed.join('').repeat(3) + '🇫🇷'.repeat(5), null],
    ['🎉'.repeat(23), null],
  ];
  for (const [text, shown] of jumbo) {
    const el = render(win, text);
    assert.strictEqual(el.className, 'uc-text uc-jumbo', JSON.stringify(text));
    assert.deepStrictEqual(tags(el), ['P']);
    assert.strictEqual(el.textContent, shown === null ? text : shown);
  }
  // One emoji too many, a word of text, or a shortcode that names none.
  for (const text of [
    '🎉'.repeat(24),
    mixed.join('').repeat(4),
    '🎉 party',
    'x',
    '1 2 3',
    ':tada: :nosuch:',
  ]) {
    assert.strictEqual(render(win, text).className, 'uc-text', text);
  }
  assert.strictEqual(
    render(win, '🎉 party').innerHTML,
    '<p>🎉 party</p>',
    'an emoji typed as itself is text of the message',
  );
}

// ---- Mentions ------------------------------------------------------------

function testMentions() {
  const win = makePage();
  const alice = mentionSpan('alice', 'alice@x.org');
  const bob = mentionSpan('bob', 'bob@y.org');
  const me = mentionSpan('me', 'me@x.org', true);
  const all = word => mentionSpan(word, 'Everyone in this conversation', true);
  assertRenders(win, [
    // By name and by address, typed in any case; the reader's own.
    ['hi @alice and @Alice@X.org', `<p>hi ${alice} and ${alice}</p>`],
    ['@me @me@x.org', `<p>${me} ${me}</p>`],
    [
      '@here @channel @everyone',
      `<p>${all('here')} ${all('channel')} ${all('everyone')}</p>`,
    ],
    // Not a member, part of an e-mail address, or the start of a longer
    // name.
    [
      '@nobody, bob@y.org, x@alice, a.@bob, -@bob',
      '<p>@nobody, bob@y.org, x@alice, a.@bob, -@bob</p>',
    ],
    [
      '@bobby @bob_x @bob-x @bob.x @bob@ @heretic @bob@y.orgs',
      '<p>@bobby @bob_x @bob-x @bob.x @bob@ @heretic @bob@y.orgs</p>',
    ],
    [
      '@bob.smith and @bob.smithy',
      `<p>${mentionSpan('bob.smith', 'bob.smith@y.org')} and @bob.smithy</p>`,
    ],
    // The punctuation after a name is not part of it.
    [
      "@bob. (@bob) @bob, @bob's @bob@y.org.",
      `<p>${bob}. (${bob}) ${bob}, ${bob}'s ${bob}.</p>`,
    ],
    // In a style, also right inside its markers; not in code.
    [
      '*@bob* _@bob_ _hi @bob_ `@bob`',
      `<p><strong>${bob}</strong> <em>${bob}</em> <em>hi ${bob}</em> ` +
        codeSpan('@bob') +
        '</p>',
    ],
  ]);

  // Two members with the same name before the "@": only the whole
  // address names one of them.
  assertRenders(
    win,
    [
      [
        '@sam @sam@a.org @sam@b.org @pat',
        `<p>@sam ${mentionSpan('sam', 'sam@a.org')} ` +
          `${mentionSpan('sam', 'sam@b.org', true)} ` +
          `${mentionSpan('pat', 'pat@a.org')}</p>`,
      ],
    ],
    {members: ['sam@a.org', 'sam@b.org', 'pat@a.org'], me: 'sam@b.org'},
  );
  // A member whose id is no address, and an address in another case.
  assertRenders(
    win,
    [
      [
        '@root @al',
        `<p>${mentionSpan('root', 'root', true)} ` +
          `${mentionSpan('al', 'Al@X.org')}</p>`,
      ],
    ],
    {members: ['root', 'Al@X.org'], me: 'ROOT'},
  );
  // A conversation without members still has its "everyone".
  assertRenders(win, [['@alice @here', `<p>@alice ${all('here')}</p>`]], {
    members: [],
    me: '',
  });
}

// ---- Safety --------------------------------------------------------------

function testHostileTextStaysText() {
  const win = makePage(true);
  const evil =
    '<script>alert(1)</script><img src=x onerror=alert(2)>&amp;<b>"\'</b>';
  const cases = [
    // [where, the message, the elements it may make, its text]
    ['plain text', evil, ['P'], evil],
    ['bold', '*' + evil + '*', ['P', 'STRONG'], evil],
    ['a link label', '[' + evil + '](https://x.org)', ['A', 'P'], evil],
    ['a code span', '`' + evil + '`', ['CODE', 'P'], evil],
    ['a code block', '```\n' + evil + '\n```', ['CODE', 'PRE'], evil],
    [
      'a coloured code block',
      '```html\n' + evil + '\n```',
      ['CODE', 'PRE', 'SPAN'],
      evil,
    ],
    [
      'after an @',
      '@' + evil + ' @bob' + evil,
      ['P', 'SPAN'],
      '@' + evil + ' @bob' + evil,
    ],
    ['a quote', '> ' + evil, ['BLOCKQUOTE', 'P'], evil],
    ['a list item', '- ' + evil, ['LI', 'UL'], evil],
  ];
  for (const [where, text, elements, shown] of cases) {
    const el = render(win, text);
    assert.deepStrictEqual(tags(el), elements, where);
    assert.strictEqual(el.textContent, shown, where);
    const attributes = Array.from(el.querySelectorAll('*')).flatMap(child =>
      child.getAttributeNames(),
    );
    assert.deepStrictEqual(
      attributes.filter(name => !/^(class|title|href|target|rel)$/.test(name)),
      [],
      where,
    );
  }
}

function testHighlight() {
  const win = makePage(true);
  const fill = (code, language) => {
    const el = win.document.createElement('code');
    win.UserChatFormat.highlight(el, code, language);
    return el;
  };
  // Spans by token; the five entities highlight.js writes come back as
  // the characters they stand for.
  const js = 'const a = "<b>&amp;</b>" + \'x\';';
  const coloured = fill(js, 'javascript');
  assert.strictEqual(
    coloured.innerHTML,
    '<span class="hljs-keyword">const</span> a = ' +
      '<span class="hljs-string">"&lt;b&gt;&amp;amp;&lt;/b&gt;"</span> + ' +
      '<span class="hljs-string">\'x\'</span>;',
  );
  assert.strictEqual(coloured.textContent, js);

  // Spans in spans: a page with a script in it.
  const page = '<p><script>let a = 1 < 2 && "x";</script></p>';
  const nested = fill(page, 'html');
  assert.strictEqual(nested.textContent, page);
  assert.deepStrictEqual(tags(nested), ['SPAN']);
  assert.strictEqual(
    nested.querySelector('.hljs-tag > .hljs-name').textContent,
    'p',
  );
  assert.strictEqual(
    nested.querySelector('.language-javascript > .hljs-keyword').textContent,
    'let',
  );

  // A language highlight.js does not know, and none: plain text.
  for (const language of ['nosuchlanguage', '']) {
    const el = fill(js, language);
    assert.strictEqual(el.childElementCount, 0, language);
    assert.strictEqual(el.textContent, js);
  }

  // A page that did not load highlight.js: plain text.
  const bare = makePage();
  const el = bare.document.createElement('code');
  bare.UserChatFormat.highlight(el, js, 'javascript');
  assert.strictEqual(el.childElementCount, 0);
  assert.strictEqual(el.textContent, js);
}

function testHighlightReadsHostileMarkupAsText() {
  const win = makePage(true);
  // highlight.js writes the name of a grammar's scope into its markup
  // as it is.  A grammar whose scopes are named like markup makes the
  // library itself answer what a highlighter gone wrong would: a
  // closing tag when no span is open, elements that are not spans, a
  // span written another way, stray "<" and "&", a span that never
  // closes.
  const first =
    'one"></span></span>a<img src=x onerror=alert(1)>' +
    '<script>alert(2)</script><span class="two';
  const second = 'q"> d < e & f &bogus; <span class=\'q\'>g<span class="open';
  win.hljs.registerLanguage('hostile', () => ({
    contains: [
      {scope: first, begin: /b/},
      {scope: second, begin: /h/},
    ],
  }));
  const code = 'b <&> h';
  // Taken as markup, the library's answer makes those elements.
  const naive = win.document.createElement('code');
  naive.innerHTML = win.hljs.highlight(code, {language: 'hostile'}).value;
  assert.deepStrictEqual(tags(naive), ['IMG', 'SCRIPT', 'SPAN']);

  const el = win.document.createElement('code');
  win.UserChatFormat.highlight(el, code, 'hostile');
  assert.deepStrictEqual(tags(el), ['SPAN']);
  assert.deepStrictEqual(
    Array.from(el.querySelectorAll('span'), span => span.className),
    ['hljs-one', 'two', 'hljs-q', 'open'],
  );
  assert.strictEqual(el.querySelector('.hljs-q > .open').textContent, 'h');
  assert.strictEqual(
    el.textContent,
    'a<img src=x onerror=alert(1)><script>alert(2)</script>b <&> ' +
      " d < e & f &bogus; <span class='q'>gh",
  );
}

function testHostileSizesRenderInLinearTime() {
  const win = makePage();
  const size = 40000;
  const fill = unit =>
    unit.repeat(Math.ceil(size / unit.length)).slice(0, size);
  const stairs = Array.from({length: 280}, (_, n) => ' '.repeat(n) + '- a');
  const inputs = [
    fill('*a '),
    fill('['),
    fill('[a](x'),
    fill(':a'),
    fill('`'),
    fill('>'),
    fill('> '),
    fill('_a*b~c '),
    'http://x' + ')'.repeat(size),
    fill('@bob@'),
    // List items, each indented further than the last, and one very far.
    stairs.join('\n'),
    ' '.repeat(size) + '- a',
    // Styles that would nest thousands deep, and overflow the stack,
    // if a style could nest in itself.
    '*_~'.repeat(size / 6) + 'x' + '~_*'.repeat(size / 6),
    fill('_'),
    '__a '.repeat(size / 8) + 'x' + '__'.repeat(size / 8),
  ];
  for (const text of inputs) {
    const started = Date.now();
    const el = render(win, text);
    const took = Date.now() - started;
    const what = JSON.stringify(text.slice(0, 12)) + ' x ' + text.length;
    assert.strictEqual(el.className, 'uc-text', what);
    assert.ok(took < 5000, what + ' took ' + took + ' ms');
    // Nothing nests deeper than six lists do, each a list in an item.
    const depth = deepest(el);
    assert.ok(depth <= 12, what + ' nests ' + depth + ' deep');
  }
  // A quote 40,000 deep is four quotes and the rest of its marks.
  const deep = render(win, '>'.repeat(size) + ' deep');
  assert.deepStrictEqual(tags(deep), ['BLOCKQUOTE', 'P']);
  assert.strictEqual(deep.querySelectorAll('blockquote').length, 4);
  assert.strictEqual(deep.textContent, '>'.repeat(size - 4) + ' deep');
}

// ---- The composer's edits ------------------------------------------------

function testWrap() {
  const {wrap} = makePage().UserChatFormat;
  assert.deepStrictEqual(
    plain(wrap({value: 'a b c', start: 2, end: 3}, '*', '*')),
    {value: 'a *b* c', start: 3, end: 4},
  );
  for (const [before, open, close, after] of [
    ['a {b c} d', '~', '~', 'a ~{b c}~ d'],
    // Pressed twice: the markers go again.
    ['a ~{b c}~ d', '~', '~', 'a {b c} d'],
    // Nothing selected: the caret ends between the two.
    ['a{}b', '_', '_', 'a_{}_b'],
    ['a_{}_b', '_', '_', 'a{}b'],
    // A code block opens and closes differently.
    ['{let a;}', '```\n', '\n```', '```\n{let a;}\n```'],
    ['```\n{let a;}\n```', '```\n', '\n```', '{let a;}'],
    // Only the opening marker is there: that is not a pair to take away.
    ['*{b} c', '*', '*', '**{b}* c'],
  ]) {
    assert.strictEqual(show(wrap(sel(before), open, close)), after, before);
  }
}

function testPrefixLines() {
  const {prefixLines} = makePage().UserChatFormat;
  assert.deepStrictEqual(
    plain(prefixLines({value: 'a\nb\nc', start: 3, end: 3}, 'quote')),
    {value: 'a\n> b\nc', start: 2, end: 5},
  );
  for (const [before, kind, after] of [
    // Quotes: every line the selection touches, the others untouched.
    ['a\n{b\nc}\nd', 'quote', 'a\n{> b\n> c}\nd'],
    // Every line has the mark, with or without its space: taken away.
    ['{> a\n>b}', 'quote', '{a\nb}'],
    // One line has none: every line gets one more.
    ['> a\n{> b\nc}', 'quote', '> a\n{> > b\n> c}'],
    // Bullets, of any of the three markers.
    ['{a\nb}', 'bullet', '{- a\n- b}'],
    ['{- a\n* b\n• c}', 'bullet', '{a\nb\nc}'],
    // Numbers count the lines of the selection.
    ['{a\nb\nc}', 'number', '{1. a\n2. b\n3. c}'],
    ['{1. a\n2) b}', 'number', '{a\nb}'],
    // From one kind of list to the other.
    ['{- a\n- b}', 'number', '{1. a\n2. b}'],
    ['{1. a\n2. b}', 'bullet', '{- a\n- b}'],
    // The indentation of a line stays before its marker.
    ['  {a}', 'bullet', '{  - a}'],
    ['  {- a}', 'number', '{  1. a}'],
    ['  - {a}', 'bullet', '{  a}'],
    // A caret alone: its line, also the last one and an empty first one.
    ['a{}\nb', 'number', '{1. a}\nb'],
    ['a\nb{}', 'bullet', 'a\n{- b}'],
    ['{}\nabc', 'bullet', '{- }\nabc'],
  ]) {
    assert.strictEqual(show(prefixLines(sel(before), kind)), after, before);
  }
}

function testLink() {
  const {link} = makePage().UserChatFormat;
  assert.deepStrictEqual(plain(link({value: 'docs', start: 0, end: 4})), {
    value: '[docs](https://)',
    start: 7,
    end: 15,
  });
  for (const [before, after] of [
    // Text selected: it is the label, the target is there to type over.
    ['see {the docs} here', 'see [the docs]({https://}) here'],
    // An address selected: it is the target, the caret is in the label.
    ['see {https://x.org/a} here', 'see [{}](https://x.org/a) here'],
    ['{mailto:a@b.org}', '[{}](mailto:a@b.org)'],
    // Nothing selected.
    ['see {} here', 'see []({https://}) here'],
  ]) {
    assert.strictEqual(show(link(sel(before))), after, before);
  }
}

function testNewline() {
  const {newline} = makePage().UserChatFormat;
  assert.deepStrictEqual(plain(newline({value: '- a', start: 3, end: 3})), {
    value: '- a\n- ',
    start: 6,
    end: 6,
  });
  for (const [before, after] of [
    // The next line starts with the marker of this one...
    ['* a{}', '* a\n* {}'],
    ['> a{}', '> a\n> {}'],
    // ...a numbered one with the next number, written the same way...
    ['1. a{}', '1. a\n2. {}'],
    ['9) a{}', '9) a\n10) {}'],
    // ...after the same indentation.
    ['  - a{}', '  - a\n  - {}'],
    ['\t3. a{}', '\t3. a\n\t4. {}'],
    // In the middle of an item and of a text; a selection is replaced.
    ['x\n- ab{}cd\ny', 'x\n- ab\n- {}cd\ny'],
    ['- abc {def} ghi', '- abc \n- {} ghi'],
    // On an item without text the list ends.
    ['- a\n- {}', '- a\n{}'],
    ['- a\n1. {}tail', '- a\n{}tail'],
    ['> {}', '{}'],
  ]) {
    assert.strictEqual(show(newline(sel(before))), after, before);
  }
  // Outside a list and a quote a line break is just that.
  for (const text of ['plain{}', '{}', '-a{}', '1.a{}', '- a\nb{}']) {
    assert.strictEqual(newline(sel(text)), null, text);
  }
}

function testQuoteAndOutgoing() {
  const {quote, outgoing} = makePage().UserChatFormat;
  assert.strictEqual(quote('a'), '> a\n');
  assert.strictEqual(quote('a\nb\n\nc'), '> a\n> b\n> \n> c\n');
  for (const [typed, sent] of [
    ['  hello there \n', 'hello there'],
    ['a\n  b', 'a\n  b'],
    ['', ''],
    ['  \n ', ''],
    ['/shrug', SHRUG],
    ['/shrug oh well', 'oh well ' + SHRUG],
    [' /shrug   two  words ', 'two  words ' + SHRUG],
    // Only as the command at the start of the message.
    ['/shrugging', '/shrugging'],
    ['a /shrug', 'a /shrug'],
  ]) {
    assert.strictEqual(outgoing(typed), sent, JSON.stringify(typed));
  }
}

// ---- Names, times and sizes ----------------------------------------------

function testNamesAndInitials() {
  const {name, initial} = makePage().UserChatFormat;
  assert.strictEqual(name('alice@x.org'), 'alice');
  assert.strictEqual(name('root'), 'root');
  assert.strictEqual(initial('alice@x.org'), 'A');
  assert.strictEqual(initial('éa@x.org'), 'É');
  assert.strictEqual(initial('😀@x.org'), '😀', 'a whole character');
  assert.strictEqual(initial('ßeta@x.org'), 'S', 'one letter');
  assert.strictEqual(initial(''), '?');
}

function testSizesAndDurations() {
  const {size, duration} = makePage().UserChatFormat;
  const mb = 1024 * 1024;
  for (const [bytes, shown] of [
    [0, '0 B'],
    [1023, '1023 B'],
    [1024, '1.0 KB'],
    [1536, '1.5 KB'],
    [10 * 1024, '10 KB'],
    // What rounds up to ten, or to the next unit, is written as that.
    [10199, '10 KB'],
    [mb - 1, '1.0 MB'],
    [1023.4 * 1024, '1023 KB'],
    [5 * mb, '5.0 MB'],
    [25.4 * mb, '25 MB'],
    [3 * 1024 * mb, '3.0 GB'],
    [5000 * 1024 * mb, '5000 GB'],
  ]) {
    assert.strictEqual(size(bytes), shown);
  }
  for (const [seconds, shown] of [
    [0, '0:00'],
    [5, '0:05'],
    [65, '1:05'],
    [59.4, '0:59'],
    [59.6, '1:00'],
    [3600, '60:00'],
    [-3, '0:00'],
  ]) {
    assert.strictEqual(duration(seconds), shown);
  }
}

function testDaysAndTimes() {
  const win = makePage();
  const {time, stamp, dayKey, day} = win.UserChatFormat;
  const at = (...parts) => Date.UTC(...parts);
  const now = at(2026, 11, 3, 21, 41, 53);
  // One part of a date in the digits and the calendar of the machine's
  // locale, which may write 2026 as ٢٠٢٦ or as 2569.
  const written = (ms, part) => {
    const text = new win.Date(ms).toLocaleString([], {[part]: 'numeric'});
    return /\p{Nd}+/u.exec(text)[0];
  };

  // The reader's locale writes the time: hours and minutes, no seconds.
  const clock = new win.Date(now).toLocaleTimeString([], {
    hour: 'numeric',
    minute: '2-digit',
  });
  assert.strictEqual(time(now), clock);
  assert.match(time(now), /\p{Nd}{1,2}\P{Nd}{1,3}\p{Nd}{2}/u);
  assert.ok(time(now).includes(written(now, 'minute')));
  assert.ok(!time(now).includes(written(now, 'second')));
  assert.strictEqual(time(now - 30 * 1000), time(now));
  assert.notStrictEqual(time(now + 60 * 1000), time(now));
  assert.strictEqual(stamp(now), new win.Date(now).toLocaleString());
  for (const part of ['year', 'day', 'minute', 'second']) {
    assert.ok(stamp(now).includes(written(now, part)), part);
  }

  // One key per calendar day.
  assert.strictEqual(dayKey(now), '2026-12-3');
  assert.strictEqual(dayKey(at(2026, 11, 3, 0, 0, 0)), '2026-12-3');
  assert.strictEqual(dayKey(at(2026, 11, 3, 23, 59, 59)), '2026-12-3');
  assert.strictEqual(dayKey(at(2026, 11, 4, 0, 0, 0)), '2026-12-4');
  assert.strictEqual(dayKey(at(2026, 0, 1)), '2026-1-1');

  assert.strictEqual(day(at(2026, 11, 3, 0, 0, 0), now), 'Today');
  assert.strictEqual(day(at(2026, 11, 2, 23, 59, 59), now), 'Yesterday');
  // The last day of a year is the yesterday of the first of the next.
  assert.strictEqual(day(at(2025, 11, 31, 23), at(2026, 0, 1, 1)), 'Yesterday');

  // Any other day by its weekday and date, with its year only when
  // that is not this one.
  const parts = {weekday: 'long', month: 'long', day: 'numeric'};
  const earlier = at(2026, 10, 30, 12);
  const thisYear = day(earlier, now);
  assert.strictEqual(
    thisYear,
    new win.Date(earlier).toLocaleDateString([], parts),
  );
  assert.ok(thisYear.includes(written(earlier, 'day')));
  assert.ok(!thisYear.includes(written(earlier, 'year')));
  const before = at(2025, 11, 30, 12);
  const lastYear = day(before, now);
  assert.strictEqual(
    lastYear,
    new win.Date(before).toLocaleDateString(
      [],
      Object.assign({year: 'numeric'}, parts),
    ),
  );
  assert.ok(lastYear.includes(written(before, 'day')));
  assert.ok(lastYear.includes(written(before, 'year')));
}

function testLanguages() {
  const win = makePage(true);
  const languages = plain(win.UserChatFormat.languages());
  assert.deepStrictEqual(languages[0], {
    id: 'plaintext',
    label: 'Plain text',
    ext: 'txt',
  });
  assert.deepStrictEqual(
    languages.find(language => language.id === 'javascript'),
    {id: 'javascript', label: 'JavaScript', ext: 'js'},
  );
  assert.ok(languages.length >= 20);
  assert.strictEqual(
    new Set(languages.map(language => language.id)).size,
    languages.length,
  );
  for (const language of languages) {
    const what = JSON.stringify(language);
    assert.deepStrictEqual(Object.keys(language), ['id', 'label', 'ext'], what);
    assert.ok(language.label, what);
    // highlight.js colours it, and a fence takes its id and its
    // extension for a language.
    assert.ok(win.hljs.getLanguage(language.id), what);
    for (const word of [language.id, language.ext]) {
      const code = render(win, '```' + word + '\nx = 1\n```');
      assert.strictEqual(code.textContent, 'x = 1', word);
    }
  }
}

(async () => {
  testStyles();
  testMarkersThatAreNotMarkup();
  testCodeSpans();
  testTheShrugStaysAsTyped();
  testActionMessage();
  testCodeBlocks();
  testCodeBlockLanguagesWithHighlightJs();
  testQuotes();
  testLists();
  testParagraphs();
  testBareLinks();
  testLabelledLinks();
  testOnlyHttpAndMailtoAddressesBecomeLinks();
  testShortcodes();
  testEmoticons();
  testJumbo();
  testMentions();
  testHostileTextStaysText();
  testHighlight();
  testHighlightReadsHostileMarkupAsText();
  testHostileSizesRenderInLinearTime();
  testWrap();
  testPrefixLines();
  testLink();
  testNewline();
  testQuoteAndOutgoing();
  testNamesAndInitials();
  testSizesAndDurations();
  testDaysAndTimes();
  testLanguages();
  console.log('userChatFormat.test.js passed');
})().catch(err => {
  console.error(err);
  process.exit(1);
});
