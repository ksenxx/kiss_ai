// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end tests of a message that is drawn as Markdown while it is
// written (media/main.js: addStreamedText, drawStreamedText,
// showStreamedText, endStreamedText), on the real page scripts with
// the real marked and highlight.js.  The browser tests of the same
// feature are in src/kiss/tests/webapp/test_streamed_markdown.py; this
// suite holds what a browser is slow or unable to show: which nodes a
// frame keeps, what a frame holds back, text marked cannot parse, a
// page without marked.
//
// jsdom lays nothing out and has no ResizeObserver, so the one test
// of the height a message keeps says itself what sizes the browser
// found (`page.sized`).

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  queueRaf,
  ofType,
  output,
  readyTabId,
  startRunningTask,
  twoTabs,
  clickTab,
} = require('./simplify2_harness');

/**
 * A chat page whose animation frames run when the test says so
 * (`page.raf.run()`), with marked and highlight.js as the browser page
 * has them, or without them (`plain`).  With *observed* the page has
 * a ResizeObserver: one that tells who observes an element the size
 * the test says the browser found (`page.sized`, which returns how
 * many were told), as a browser does once it has laid a frame out.
 */
function makePage(plain, observed) {
  const page = {};
  const observers = [];
  const made = makeChatPage({
    bodyClass: 'remote-chat',
    sourceUrl: 'streammd-main.js',
    extraScripts: plain ? [] : ['highlight.min.js', 'marked.min.js'],
    beforeScripts(win) {
      page.raf = queueRaf(win);
      if (!observed) return;
      win.ResizeObserver = class {
        constructor(callback) {
          this.callback = callback;
          this.targets = [];
          observers.push(this);
        }
        observe(el) {
          this.targets.push(el);
        }
        disconnect() {
          this.targets = [];
        }
      };
    },
  });
  page.sized = (el, width, height) => {
    const told = observers.filter(o => o.targets.includes(el));
    const size = {inlineSize: width, blockSize: height};
    for (const o of told) o.callback([{target: el, borderBoxSize: [size]}]);
    return told.length;
  };
  return Object.assign(page, made);
}

// The characters a message comes in per frame, and a paragraph of a
// long message: it uses a link that the message may define.
const PIECE = 40;
const paragraph = n =>
  `Paragraph ${n} of the message uses [the link][ref] and goes on a little.`;

/**
 * Write *text* in pieces of PIECE characters, a frame after each, and
 * return how many characters each frame handed marked's lexer.  The
 * lexer of the page is counted where it is called and reads as it
 * does.
 */
function lexedPerFrame(page, text) {
  const proto = page.win.marked.Lexer.prototype;
  const lex = proto.lex;
  let lexed = 0;
  proto.lex = function (src) {
    lexed += src.length;
    return lex.call(this, src);
  };
  const frames = [];
  for (let at = 0; at < text.length; at += PIECE) {
    lexed = 0;
    writeFrame(page, text.slice(at, at + PIECE));
    frames.push(lexed);
  }
  proto.lex = lex;
  return frames;
}

/** Write *text* into the chat on screen as one piece of a message. */
function write(page, text) {
  send(page.win, {type: 'text_delta', text});
}

/** Write *text* and let the frame that draws it run. */
function writeFrame(page, text) {
  write(page, text);
  page.raf.run();
}

/** The message written last. */
function message(page) {
  const all = output(page.win).querySelectorAll('.txt');
  return all[all.length - 1];
}

/**
 * Write *text* as a whole message that ends in the task it came in,
 * as a replay delivers one, and return its element: what the same
 * text looks like drawn in one go.
 */
function atOnce(page, text) {
  write(page, text);
  send(page.win, {type: 'text_end'});
  return message(page);
}

function testBlocksAreDrawnOnceAndTheTailAgain() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  const first = 'Intro **bold** text\n\n- one\n- two\n\n```js\nconst a = 1;\n';
  writeFrame(page, first);
  const el = message(page);
  assert.ok(el.classList.contains('md-body'), 'Markdown from the first frame');
  const para = el.querySelector('p');
  const list = el.querySelector('ul');
  assert.strictEqual(para.querySelector('strong').textContent, 'bold');
  assert.strictEqual(list.querySelectorAll('li').length, 2);
  const live = el.querySelector('pre code');
  assert.strictEqual(live.textContent, 'const a = 1;\n');
  assert.ok(
    !live.classList.contains('hljs'),
    'a code block that is still written is not highlighted',
  );
  assert.ok(!('rawText' in el.dataset), 'the message has not ended');

  const second = 'const b = 2;\n```\n\nAfter.\n';
  writeFrame(page, second);
  assert.strictEqual(el.querySelector('p'), para, 'a block is drawn once');
  assert.strictEqual(el.querySelector('ul'), list, 'a block is drawn once');
  const code = el.querySelector('pre code');
  assert.strictEqual(code, live, 'the last block is drawn again, in place');
  assert.strictEqual(code.textContent, 'const a = 1;\nconst b = 2;\n');
  assert.ok(code.classList.contains('hljs'), 'highlighted once it is whole');
  const sealed = el.querySelector('pre');

  send(page.win, {type: 'text_end'});
  assert.strictEqual(el.querySelector('p'), para, 'the end redraws nothing');
  assert.strictEqual(
    el.querySelector('pre'),
    sealed,
    'the end redraws nothing',
  );
  assert.strictEqual(el.dataset.rawText, first + second);
  assert.ok(el.isEqualNode(atOnce(page, first + second)), 'as drawn in one go');
  page.win.close();
  console.log('  ok - blocks are drawn once, the last block again');
}

function testABlockThatGoesOnKeepsItsNodes() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  writeFrame(page, 'A para');
  const el = message(page);
  const para = el.querySelector('p');
  const words = para.firstChild;
  // What a reader has selected in the block that is being written.
  const picked = page.win.document.createRange();
  picked.setStart(words, 2);
  picked.setEnd(words, 6);
  writeFrame(page, 'graph that goes');
  assert.strictEqual(el.querySelector('p'), para, 'the same paragraph');
  assert.strictEqual(para.firstChild, words, 'the same text, with more in it');
  assert.strictEqual(words.data, 'A paragraph that goes');
  assert.strictEqual(picked.startContainer, words, 'the selection is kept');
  assert.strictEqual(picked.toString(), 'para');
  // Blanks at the end of a line are not drawn: the frame changes nothing.
  writeFrame(page, '  ');
  assert.strictEqual(words.data, 'A paragraph that goes');
  // Marks that are open show as they are; closed, they change more
  // than text, and the block is drawn again: it stays the element it
  // is, and so does the text before the mark.
  writeFrame(page, ' on **and');
  assert.strictEqual(words.data, 'A paragraph that goes   on **and');
  writeFrame(page, '** on');
  assert.strictEqual(el.querySelector('p'), para, 'drawn again, in place');
  assert.strictEqual(para.firstChild, words);
  assert.strictEqual(words.data, 'A paragraph that goes   on ');
  assert.strictEqual(el.querySelector('p strong').textContent, 'and');

  // The paragraph is complete: it is on the page as it is in the
  // end, and stays the nodes it is, with what is selected in it.
  const whole = el.querySelector('p');
  picked.selectNodeContents(whole.querySelector('strong'));
  // A code block gets its text before the line end marked closes it with.
  writeFrame(page, '\n\n```js\nconst a = 1;\n');
  assert.strictEqual(el.querySelector('p'), whole, 'complete, the same nodes');
  assert.strictEqual(picked.toString(), 'and');
  const code = el.querySelector('pre code');
  writeFrame(page, 'const b');
  assert.strictEqual(el.querySelector('pre code'), code);
  assert.strictEqual(code.textContent, 'const a = 1;\nconst b\n');
  writeFrame(page, ' = 2;');
  assert.strictEqual(el.querySelector('pre code'), code);
  assert.strictEqual(code.childNodes.length, 1);
  assert.strictEqual(code.textContent, 'const a = 1;\nconst b = 2;\n');

  // Text whose tag was not let through stands among the blocks.
  writeFrame(page, '\n```\n\n<x-note>\nloose');
  const loose = el.lastChild;
  assert.strictEqual(loose.nodeType, 3);
  writeFrame(page, ' words');
  assert.strictEqual(el.lastChild, loose);
  assert.strictEqual(loose.data.trim(), 'loose words');

  // A paragraph that names a file is drawn again when it is
  // complete: the name is marked, to be a link once the daemon has
  // found the file.
  writeFrame(page, '\n\nSee /tmp/notes.txt for more');
  const named = el.querySelector('p:last-of-type');
  assert.ok(!named.querySelector('[data-path-candidate]'));

  // Something else rewrote the block on the page (a translator of
  // the browser does): it is no longer what the frame before drew,
  // and is drawn again.
  writeFrame(page, '\n\nLast paragraph');
  assert.ok(el.contains(named), 'drawn again, in place');
  assert.strictEqual(
    named.querySelector('[data-path-candidate]').textContent,
    '/tmp/notes.txt',
  );
  const last = el.querySelector('p:last-of-type');
  const font = page.win.document.createElement('font');
  font.textContent = 'Dernier paragraphe';
  last.firstChild.replaceWith(font);
  last.setAttribute('_msthash', '1');
  writeFrame(page, ' of all');
  assert.ok(!el.querySelector('font'));
  assert.strictEqual(el.querySelector('p:last-of-type'), last, 'in place');
  assert.strictEqual(last.textContent, 'Last paragraph of all');
  assert.strictEqual(last.attributes.length, 0, 'as it is drawn, no more');

  send(page.win, {type: 'text_end'});
  const text =
    'A paragraph that goes   on **and** on\n\n```js\nconst a = 1;\n' +
    'const b = 2;\n```\n\n<x-note>\nloose words\n\n' +
    'See /tmp/notes.txt for more\n\nLast paragraph of all';
  assert.strictEqual(el.dataset.rawText, text);
  assert.ok(el.isEqualNode(atOnce(page, text)), 'as drawn in one go');
  page.win.close();
  console.log('  ok - a block that goes on keeps its nodes');
}

function testAnUnfinishedLineOfMarksIsHeldBack() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  writeFrame(page, 'Title\n=');
  const el = message(page);
  assert.ok(!el.querySelector('h1'), 'one = makes no heading yet');
  assert.strictEqual(el.textContent.trim(), 'Title');
  writeFrame(page, '==\n');
  assert.strictEqual(el.querySelector('h1').textContent, 'Title');

  writeFrame(page, '\nsee [docs](http://exa');
  assert.ok(!el.querySelector('a'), 'the link has no address yet');
  assert.strictEqual(el.querySelector('p').textContent, 'see [docs]');
  writeFrame(page, 'mple.com) now   ');
  assert.strictEqual(
    el.querySelector('a').getAttribute('href'),
    'http://example.com',
  );

  writeFrame(page, '\n\n1');
  assert.ok(!el.querySelector('ol'));
  assert.ok(!el.textContent.includes('1'), 'a number may begin a list');
  writeFrame(page, '. first');
  assert.strictEqual(el.querySelector('ol li').textContent, 'first');

  send(page.win, {type: 'text_end'});
  const text =
    'Title\n===\n\nsee [docs](http://example.com) now   \n\n1. first';
  assert.strictEqual(el.dataset.rawText, text);
  assert.ok(el.isEqualNode(atOnce(page, text)), 'as drawn in one go');
  page.win.close();
  console.log('  ok - an unfinished line of marks is held back');
}

function testTabsAndCarriageReturnsAreReadAsMarkedReadsThem() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  writeFrame(page, '\tindented code\r');
  const el = message(page);
  assert.strictEqual(
    el.querySelector('pre code').textContent,
    'indented code\n',
  );
  const pre = el.querySelector('pre');
  writeFrame(page, '\n\tmore code\r\n\r\nA paragraph.\r\rAnother.');
  assert.strictEqual(el.querySelector('pre'), pre, 'drawn again, in place');
  assert.strictEqual(
    el.querySelector('pre code').textContent,
    'indented code\nmore code\n',
  );
  const sealed = el.querySelector('pre');
  writeFrame(page, ' More.');
  assert.strictEqual(el.querySelector('pre'), sealed, 'drawn once');
  assert.deepStrictEqual(
    Array.from(el.querySelectorAll('p')).map(p => p.textContent),
    ['A paragraph.', 'Another. More.'],
  );
  send(page.win, {type: 'text_end'});
  const text =
    '\tindented code\r\n\tmore code\r\n\r\nA paragraph.\r\rAnother. More.';
  assert.ok(el.isEqualNode(atOnce(page, text)), 'as drawn in one go');
  page.win.close();
  console.log('  ok - tabs and carriage returns are read as marked reads them');
}

function testALinkDefinitionIsABlockLikeAnyOther() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  const parts = [
    'A [link][r] here.\n\n[r]: http://r.example\n\n```\ncode\n```\n\nThird [one][r].',
    ' More.\n\nFourth [one][r].',
    '\n\n[t]: http://t.example\n"A ti',
    'tle"\n\nUses [it][t].',
    '\n\nSee [here][u].\n\n[u]: http://u.exam',
    'ple/full\n\nEnd.',
  ];
  writeFrame(page, parts[0]);
  const el = message(page);
  const links = () => Array.from(el.querySelectorAll('a'), a => a.href);
  assert.deepStrictEqual(links(), ['http://r.example/', 'http://r.example/']);
  assert.ok(
    el.querySelector('pre code.hljs'),
    'the blocks beside a definition are complete',
  );
  const para = el.querySelector('p');
  // The blocks of later frames know the link.
  writeFrame(page, parts[1]);
  assert.strictEqual(el.querySelector('p'), para, 'a block is drawn once');
  assert.strictEqual(links().length, 3);
  // The next line may be the title of a definition: the paragraph it
  // is until its quote closes is not taken for the next block.
  writeFrame(page, parts[2]);
  writeFrame(page, parts[3]);
  assert.strictEqual(el.querySelector('a[title]').title, 'A title');
  assert.ok(!el.textContent.includes('A title'), 'the title is no paragraph');
  // An address that is not written to its end is no link yet: the
  // block that uses it waits for the end of its line.
  writeFrame(page, parts[4]);
  assert.strictEqual(links().length, 4, 'no link to half an address');
  writeFrame(page, parts[5]);
  assert.strictEqual(links().pop(), 'http://u.example/full');
  send(page.win, {type: 'text_end'});
  assert.strictEqual(el.querySelector('p'), para, 'the end redraws nothing');
  assert.ok(el.isEqualNode(atOnce(page, parts.join(''))), 'as drawn in one go');

  // A definition that comes after the block that uses it was drawn
  // for good: the end of the message draws the whole text again, as
  // a message no frame has drawn is drawn.
  const used =
    'A [late][x] link.\n\n```\ncat /tmp/notes.txt\n```\n\nSecond.\n\n';
  writeFrame(page, used);
  const late = message(page);
  assert.notStrictEqual(late, el);
  assert.ok(!late.querySelector('a'));
  assert.ok(late.querySelector('pre code.hljs'), 'the code block is whole');
  write(page, '[x]: http://late.example\n');
  send(page.win, {type: 'text_end'});
  assert.strictEqual(
    late.querySelector('a').getAttribute('href'),
    'http://late.example',
  );
  assert.ok(
    late.isEqualNode(atOnce(page, used + '[x]: http://late.example\n')),
    'as drawn in one go',
  );

  // A paragraph may be followed by all the definitions it uses: it
  // is complete when the block after them begins, with every link.
  writeFrame(page, 'Both [one][a] and [two][b].\n\n[a]: http://a.example\n');
  const both = message(page);
  writeFrame(page, '[b]: http://b.exam');
  writeFrame(page, 'ple\n\nAfter them.');
  const sentence = both.querySelector('p');
  assert.deepStrictEqual(
    Array.from(sentence.querySelectorAll('a'), a => a.href),
    ['http://a.example/', 'http://b.example/'],
  );
  send(page.win, {type: 'text_end'});
  assert.strictEqual(both.querySelector('p'), sentence, 'drawn once');

  // The block right under a definition is read with it: marked takes
  // an indented line there for text, which would be code without the
  // definition above it.  The two stay together while the block is
  // open: as the last one, and as the one before a definition whose
  // title may still come.
  const under = [
    'Before.\n\n[i]: http://i.example\n    words under [it][i]\n',
    '\n[j]: http://j.example\n"half a ti',
    'tle"\n\nAfter.',
  ];
  writeFrame(page, under[0]);
  const indented = message(page);
  writeFrame(page, under[1]);
  writeFrame(page, under[2]);
  assert.ok(!indented.querySelector('pre'), 'text, not code');
  assert.strictEqual(indented.querySelector('a').textContent, 'it');
  const before = indented.firstElementChild;
  send(page.win, {type: 'text_end'});
  assert.strictEqual(indented.firstElementChild, before, 'drawn once');
  assert.ok(
    indented.isEqualNode(atOnce(page, under.join(''))),
    'as drawn in one go',
  );

  // A title may stand under its definition behind a tab, which marked
  // leaves in the text it reads: the paragraph that uses the link
  // waits for that title too, and the end of the message redraws
  // nothing.
  const tabbed = [
    'First.\n\nA [label][a].\n\n[a]: http://a.example\n\t"part',
    ' title"\n\nAfter.',
  ];
  writeFrame(page, tabbed[0]);
  const lead = message(page);
  const first = lead.firstElementChild;
  writeFrame(page, tabbed[1]);
  assert.strictEqual(lead.querySelector('a').title, 'part title');
  send(page.win, {type: 'text_end'});
  assert.strictEqual(lead.firstElementChild, first, 'drawn once');
  assert.ok(
    lead.isEqualNode(atOnce(page, tabbed.join(''))),
    'as drawn in one go',
  );

  // The line of a definition is a paragraph until its `]:` has come,
  // and draws nothing after that: the paragraph leaves the page.
  writeFrame(page, 'Text.\n\n[z');
  const open = message(page);
  assert.strictEqual(open.querySelectorAll('p').length, 2);
  writeFrame(page, ']: http://z.example\n');
  assert.strictEqual(open.textContent.trim(), 'Text.');
  assert.strictEqual(open.querySelectorAll('p').length, 1);
  page.win.close();
  console.log('  ok - a link definition is a block like any other');
}

function testAFrameReadsTheBlocksBeingWrittenAndNoMore() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  const code = Array.from(
    {length: 300},
    (_, n) => `const value${n} = compute(${n}, 'argument');`,
  );
  const paragraphs = (from, to) => {
    const all = [];
    for (let n = from; n < to; n++) all.push(paragraph(n));
    return all.join('\n\n');
  };
  // What each message begins with, before its last forty paragraphs.
  // The first is 20,000 characters long, 500 frames, with all of it.
  const cases = {
    'a definition, then a long code block':
      '[ref]: https://example.org\n\n```\n' +
      code.join('\n') +
      '\n```\n\n' +
      paragraphs(40, 100),
    'a definition in the middle':
      'It begins with words.\n\n[ref]: https://example.org/mid\n\nAnd goes on.',
    'two definitions, one of them twice':
      '[ref]: https://example.org/a\n[two]: <https://example.org/b> "Two"\n\n' +
      'See [two].\n\n[ref]: https://example.org/again',
    'a definition in a code block, which is none':
      '```\n[ref]: https://example.org\n```',
    'line ends of two characters':
      'One line\r\nand the next.\r\n\r\n- a\r\n- b',
    tabs: '\tcode by a tab\n\t \tand more\n\n- item\n\t- nested by a tab',
    'a blank line first': '\n\nWords after a blank line.',
    'blanks at the end of lines':
      'A line that ends in blanks   \nand a hard break  \nhere.   ',
    'blocks of HTML':
      '<div>\nHTML text\n</div>\n\n<?pi?> text after a tag on its line',
    'a table':
      '| File | Readers |\n|---|---|\n| settings.py | 14 |\n| schema.py | 6 |',
    'nested lists and a quote':
      '1. one\n   - nested\n     - deeper\n2. two\n\n' +
      '> [ref]: https://example.org/quote\n> quoted\n\n' +
      '- item\n  [in]: https://example.org/in',
    // Its first piece ends with the definition (PIECE characters).
    'a definition taken for more of a paragraph':
      '# Title of it\nName | Value\n[x]:\n---|---\nmore of it',
    // Each is as long as a piece: no frame ends where a line does.
    'definitions in a row':
      'Words before the definitions.\n\n' +
      Array.from(
        {length: 60},
        (_, n) => `[d${n + 10}]: https://example.org/page/of/d${n + 10}`,
      ).join('\n\n'),
    // And so with a line in quotes after each, which may be its title.
    'definitions with a line in quotes after each': Array.from(
      {length: 60},
      (_, n) => `[q${n + 10}]: https://example.org/\n"quoted ${n + 10}`,
    ).join('\n\n'),
  };
  // What a frame may hand the lexer once the message is at its
  // paragraphs: two of them and the piece that came.
  const bound = 2 * paragraph(100).length + PIECE;
  for (const [name, start] of Object.entries(cases)) {
    const eol = start.includes('\r') ? '\r\n' : '\n';
    const text = start + eol + eol + paragraphs(0, 40).replace(/\n/g, eol);
    const frames = lexedPerFrame(page, text);
    const el = message(page);
    const first = el.firstElementChild;
    const written = el.textContent;
    const late = Math.max(...frames.slice(-50));
    assert.ok(late <= bound, `${name}: a frame read ${late} characters`);
    // And never more than the two longest blocks and the piece.
    const most = Math.max(...frames);
    const blocks = text.split(eol + eol).map(block => block.length);
    const longest = Math.max(...blocks);
    assert.ok(
      most <= 2 * longest + PIECE,
      `${name}: a frame read ${most} characters`,
    );
    // The end draws nothing again and changes no text: the links
    // were links, and nothing stood twice, while it was written.
    send(page.win, {type: 'text_end'});
    assert.strictEqual(el.firstElementChild, first, `${name}: drawn once`);
    assert.strictEqual(el.textContent, written, name);
    assert.ok(el.isEqualNode(atOnce(page, text)), `${name}: as in one go`);
  }
  page.win.close();
  console.log('  ok - a frame reads the blocks being written and no more');
}

function testAPictureIsAskedForOnce() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  const asked = () => ofType(page.posted, 'openFile').filter(m => m.token);
  writeFrame(page, '![shot](/tmp/sh');
  const el = message(page);
  assert.strictEqual(el.textContent.trim(), '![shot]');
  writeFrame(page, 'ot.png)');
  assert.strictEqual(el.querySelector('img').getAttribute('alt'), 'shot');
  assert.ok(
    !el.querySelector('img').hasAttribute('src'),
    'a picture of the block being written has no address',
  );
  writeFrame(page, ' a caption');
  const picture = el.querySelector('img');
  writeFrame(page, ' that goes on');
  assert.strictEqual(el.querySelector('img'), picture, 'only text came');
  assert.strictEqual(el.textContent.trim(), 'a caption that goes on');
  assert.strictEqual(asked().length, 0, 'not asked for while it is written');
  writeFrame(page, '\n\nNext.');
  assert.strictEqual(asked().length, 1, 'asked for when its block is whole');
  assert.strictEqual(asked()[0].path, '/tmp/shot.png');
  writeFrame(page, ' More.');
  send(page.win, {type: 'text_end'});
  assert.strictEqual(asked().length, 1, 'and never again');
  page.win.close();
  console.log('  ok - a picture is asked for once');
}

function testMarkupThatIsTakenOutLeavesTheTextOfOneParse() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  const parts = [
    '<script>window.ran = 1</script>\n\n',
    '<script>window.ran = 2</script>\n\n',
    '<img src="x" onerror="window.ran = 3">\n\nlast\n',
  ];
  let el = null;
  for (const part of parts) {
    writeFrame(page, part);
    el = message(page);
    assert.ok(!el.querySelector('script'));
    assert.ok(!el.querySelector('[onerror]'));
  }
  send(page.win, {type: 'text_end'});
  assert.strictEqual(page.win.ran, undefined, 'nothing ran');
  const whole = atOnce(page, parts.join(''));
  assert.strictEqual(el.childNodes.length, whole.childNodes.length);
  assert.ok(el.isEqualNode(whole), 'as drawn in one go');
  page.win.close();
  console.log('  ok - markup that is taken out leaves the text of one parse');
}

function testAMessageKeepsTheHeightTheBrowserFound() {
  const page = makePage(false, true);
  startRunningTask(page.win, page.posted);
  // Which of the functions that draw a message ask the chat how far
  // it scrolls, as following its end does: in a browser that read
  // lays the page out.
  const real = Object.getOwnPropertyDescriptor(
    page.win.Element.prototype,
    'scrollHeight',
  );
  const asked = [];
  Object.defineProperty(output(page.win), 'scrollHeight', {
    get() {
      const by = /showStreamedText|onStreamedTextSized/.exec(new Error().stack);
      if (by) asked.push(by[0]);
      return real.get.call(this);
    },
  });
  const kept = () => message(page).getAttribute('style');
  writeFrame(page, 'a **bold');
  const el = message(page);
  assert.strictEqual(el.querySelector('p').textContent, 'a **bold');
  assert.deepStrictEqual(asked, [], 'the frame reads no layout');
  assert.strictEqual(kept(), null);
  // The browser has laid the frame out: the reader is kept at the
  // end there, and the next frame keeps the height before it draws.
  assert.strictEqual(page.sized(el, 400, 20.5), 1);
  assert.deepStrictEqual(asked, ['onStreamedTextSized'], 'the end is followed');
  writeFrame(page, '**');
  assert.strictEqual(el.querySelector('strong').textContent, 'bold');
  assert.strictEqual(kept(), 'min-height: 20.5px', 'the height is kept');
  page.sized(el, 400, 40);
  writeFrame(page, ' and more');
  assert.strictEqual(kept(), 'min-height: 40px', 'and the one it grew to');
  // Another width breaks the lines anew: a frame is asked for that
  // keeps no height, and the size found after it is kept again.
  page.sized(el, 300, 40);
  page.raf.run();
  assert.strictEqual(kept(), null, 'no height of another width is kept');
  page.sized(el, 300, 60);
  writeFrame(page, ' text');
  assert.strictEqual(kept(), 'min-height: 60px');
  assert.ok(!asked.includes('showStreamedText'), 'no frame read any layout');
  // In compact mode the frame follows the end, as without an
  // observer: the row of the message has a line to bring up to date.
  page.win.document.getElementById('compact-btn').click();
  writeFrame(page, ' on');
  assert.ok(asked.includes('showStreamedText'), 'the frame follows');
  const before = asked.length;
  page.sized(el, 300, 80);
  assert.strictEqual(asked.length, before, 'and the observer leaves it to it');
  send(page.win, {type: 'text_end'});
  assert.strictEqual(kept(), null, 'a message that ended keeps nothing');
  assert.strictEqual(page.sized(el, 300, 90), 0, 'and is observed no more');
  // A row that stands under the message (a warning that came while
  // it is written) is pushed down by every new line: there the frame
  // follows the end itself, before the browser scores how far the
  // row moved.
  page.win.document.getElementById('compact-btn').click();
  writeFrame(page, 'next');
  asked.length = 0;
  writeFrame(page, ' line');
  assert.deepStrictEqual(asked, [], 'nothing under it: no layout is read');
  send(page.win, {type: 'warning', message: 'Context usage is above 46%.'});
  writeFrame(page, ' above a warning');
  assert.ok(asked.includes('showStreamedText'), 'the frame follows the end');
  page.win.close();
  console.log('  ok - a message keeps the height the browser found');
}

function testAMessageThatEndsBeforeItsFrameIsDrawnInOneGo() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  const el = atOnce(page, '# Head\n\ntext *here*\n');
  assert.strictEqual(el.dataset.rawText, '# Head\n\ntext *here*\n');
  assert.strictEqual(el.querySelector('h1').textContent, 'Head');
  const html = el.innerHTML;
  page.raf.run();
  page.raf.run();
  assert.strictEqual(el.innerHTML, html, 'its frame was called off');

  // An end with no message to end changes nothing.
  const count = output(page.win).querySelectorAll('.txt').length;
  send(page.win, {type: 'text_end'});
  assert.strictEqual(output(page.win).querySelectorAll('.txt').length, count);

  // A message of which every character is held back has drawn nothing
  // when it ends.
  writeFrame(page, '# ');
  const held = message(page);
  assert.strictEqual(held.childNodes.length, 0);
  send(page.win, {type: 'text_end'});
  assert.ok(held.querySelector('h1'));
  page.win.close();
  console.log('  ok - a message that ends before its frame is drawn in one go');
}

function testAMessageOfAChatThatIsNotOnScreenIsDrawnToo() {
  const page = makePage();
  const first = startRunningTask(page.win, page.posted);
  twoTabs(page.win);
  // The first chat's task writes on while the second chat is on screen.
  const parts = ['Hidden **words**\n\n- a\n', '- b\n\nThe end'];
  for (const text of parts) {
    send(page.win, {type: 'text_delta', text, tabId: first});
    page.raf.run();
  }
  assert.ok(!output(page.win).querySelector('.txt'), 'not on this screen');
  clickTab(page.win, first);
  const el = message(page);
  assert.strictEqual(el.querySelector('strong').textContent, 'words');
  assert.strictEqual(el.querySelectorAll('ul li').length, 2);
  assert.ok(!el.hasAttribute('style'), 'no height is kept off screen');
  send(page.win, {type: 'text_end'});
  assert.ok(el.isEqualNode(atOnce(page, parts.join(''))), 'as drawn in one go');
  page.win.close();
  console.log('  ok - a message of a chat that is not on screen is drawn too');
}

function testAReplayedMessageThatBreaksOff() {
  const cut = [{type: 'text_delta', text: 'one\n\n- '}];

  // The task is over: the words get no more text and end as they are.
  const idle = makePage();
  const idleTab = readyTabId(idle.posted);
  send(idle.win, {type: 'task_events', tabId: idleTab, task: 't', events: cut});
  const ended = message(idle);
  assert.strictEqual(ended.dataset.rawText, 'one\n\n- ');
  // marked reads a bullet with nothing after it as an item without text.
  assert.deepStrictEqual(
    Array.from(ended.children, block => [block.nodeName, block.textContent]),
    [
      ['P', 'one'],
      ['UL', '\n\n'],
    ],
    'the mark that was held back shows',
  );
  assert.strictEqual(ended.querySelectorAll('ul li').length, 1);
  idle.win.close();

  // The task still runs: the words go on where the replay left them.
  const live = makePage();
  const liveTab = startRunningTask(live.win, live.posted);
  send(live.win, {type: 'task_events', tabId: liveTab, task: 't', events: cut});
  const el = message(live);
  assert.ok(!('rawText' in el.dataset), 'the message has not ended');
  assert.strictEqual(
    el.textContent.trim(),
    'one',
    'the mark waits for its text',
  );
  writeFrame(live, 'item');
  assert.strictEqual(message(live), el, 'the same message goes on');
  assert.strictEqual(el.querySelector('ul li').textContent, 'item');
  send(live.win, {type: 'text_end'});
  assert.strictEqual(el.dataset.rawText, 'one\n\n- item');
  live.win.close();
  console.log('  ok - a replayed message that breaks off ends, or goes on');
}

function testTextMarkedCannotParseIsShownAsItIs() {
  const page = makePage();
  startRunningTask(page.win, page.posted);
  // One word of sixteen megabytes overflows marked's stack.
  const big = 'q'.repeat(16 * 1024 * 1024);
  writeFrame(page, big);
  const el = message(page);
  assert.strictEqual(el.childNodes.length, 0, 'a frame marked cannot read');
  send(page.win, {type: 'text_end'});
  assert.ok(!el.classList.contains('md-body'), 'plain text');
  assert.strictEqual(el.textContent.length, big.length);
  assert.strictEqual(el.dataset.rawText.length, big.length);
  // The next message is none the worse for it.
  const next = atOnce(page, 'still **fine**');
  assert.notStrictEqual(next, el);
  assert.strictEqual(next.querySelector('strong').textContent, 'fine');
  page.win.close();
  console.log('  ok - text marked cannot parse is shown as it is');
}

function testAPageWithoutMarkedShowsPlainText() {
  const page = makePage(true);
  startRunningTask(page.win, page.posted);
  writeFrame(page, 'a\n\n\nb **c**');
  const el = message(page);
  assert.strictEqual(el.className, 'txt');
  assert.strictEqual(el.textContent, 'a\nb **c**', 'blank lines are closed up');
  const node = el.firstChild;
  writeFrame(page, ' d');
  assert.strictEqual(el.firstChild, node, 'one text node, appended to');
  write(page, ' e\n\nf');
  send(page.win, {type: 'text_end'});
  assert.strictEqual(el.textContent, 'a\nb **c** d e\nf');
  assert.ok(!('rawText' in el.dataset));
  page.raf.run();
  assert.strictEqual(
    el.textContent,
    'a\nb **c** d e\nf',
    'its frame was called off',
  );
  page.win.close();
  console.log('  ok - a page without marked shows plain text');
}

function main() {
  testBlocksAreDrawnOnceAndTheTailAgain();
  testABlockThatGoesOnKeepsItsNodes();
  testAnUnfinishedLineOfMarksIsHeldBack();
  testTabsAndCarriageReturnsAreReadAsMarkedReadsThem();
  testALinkDefinitionIsABlockLikeAnyOther();
  testAFrameReadsTheBlocksBeingWrittenAndNoMore();
  testAPictureIsAskedForOnce();
  testMarkupThatIsTakenOutLeavesTheTextOfOneParse();
  testAMessageKeepsTheHeightTheBrowserFound();
  testAMessageThatEndsBeforeItsFrameIsDrawnInOneGo();
  testAMessageOfAChatThatIsNotOnScreenIsDrawnToo();
  testAReplayedMessageThatBreaksOff();
  testTextMarkedCannotParseIsShownAsItIs();
  testAPageWithoutMarkedShowsPlainText();
  console.log('streamedMarkdown: all tests passed');
}

main();
