// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// End-to-end page tests: the Result panel renders the finish() summary
// as HTML (the wire format is now always HTML) — NOT as Markdown.
//
// Reproduces the issue where createResultPanel() piped the summary through
// marked.parse(), so an HTML summary was mangled by the Markdown parser and
// Markdown syntax was styled even though finish() now guarantees HTML.
// Also covers finalSessionSummary()'s new <h3> HTML session markers
// (with backward compatibility for old persisted Markdown markers).
//
// media/main.js is served to the remote webapp by
// src/kiss/server/web_server.py.

'use strict';

const assert = require('assert');
const {makePage, send} = require('./simplify2_harness');

function sendResult(win, summary) {
  send(win, {
    type: 'result',
    success: true,
    is_continue: false,
    summary,
    total_tokens: 20,
    cost: '$0.02',
  });
}

function resultBodies(win) {
  return Array.from(win.document.querySelectorAll('#output > .rc .rc-body'));
}

function testHtmlSummaryRendersAsHtml() {
  const {win} = makePage();
  sendResult(
    win,
    '<h2>Report</h2>\n<ul><li>alpha</li><li>beta</li></ul>\n' +
      '<pre><code>x = 1</code></pre>',
  );
  const bodies = resultBodies(win);
  assert.strictEqual(bodies.length, 1, 'expected one Result panel');
  const body = bodies[0];
  const h2 = body.querySelector('h2');
  assert.ok(h2, 'BUG: <h2> in the HTML summary must render as a heading');
  assert.strictEqual(h2.textContent, 'Report');
  const items = Array.from(body.querySelectorAll('li')).map(
    li => li.textContent,
  );
  assert.deepStrictEqual(items, ['alpha', 'beta']);
  assert.ok(body.querySelector('pre code'), 'code block must survive');
  assert.ok(
    !body.textContent.includes('<h2>'),
    'BUG: raw HTML tags must not appear as literal text',
  );
  win.close();
}

function testSummaryIsNotParsedAsMarkdown() {
  // marked is on the page, as on the served chat page, so a summary piped
  // through marked.parse() would really be styled.
  const {win} = makePage({extraScripts: ['marked.min.js']});
  // The wire format is HTML; Markdown syntax in its text must stay
  // literal, also outside an HTML block (which marked leaves untouched).
  sendResult(win, '<p>intro</p>\n\nkeep **stars** and _underscores_ literal');
  const body = resultBodies(win)[0];
  assert.ok(
    !body.querySelector('strong') && !body.querySelector('em'),
    'BUG: summary must not be run through a Markdown parser',
  );
  assert.ok(
    body.textContent.includes('**stars**'),
    'literal Markdown syntax must survive HTML rendering; got: ' +
      body.textContent,
  );
  assert.ok(body.textContent.includes('_underscores_'));
  win.close();
}

function testHtmlSummaryIsSanitized() {
  const {win} = makePage();
  sendResult(
    win,
    '<p>safe</p><script>window.__pwned = 1;</script>' +
      '<img src="x" onerror="window.__pwned = 2;">',
  );
  const body = resultBodies(win)[0];
  assert.ok(!body.querySelector('script'), 'script tags must be stripped');
  const img = body.querySelector('img');
  if (img) {
    assert.ok(!img.hasAttribute('onerror'), 'on* handlers must be stripped');
  }
  assert.ok(!win.__pwned, 'sanitizer must prevent script execution');
  assert.ok(body.textContent.includes('safe'));
  win.close();
}

function testMultiSessionSplitWithHtmlMarkers() {
  const {win} = makePage();
  sendResult(
    win,
    '<h3>Previous Session 1</h3>\n<p>did A</p>\n\n---\n\n' +
      '<h3>Final Session</h3>\n<p>finished B</p>',
  );
  const panels = Array.from(win.document.querySelectorAll('#output > .rc'));
  const headings = panels.map(p => p.querySelector('.rc-h h3').textContent);
  assert.deepStrictEqual(
    headings,
    ['Result'],
    'HTML <h3> session markers must leave the final session alone on screen; got ' +
      headings.join(' -> '),
  );
  assert.ok(!panels[0].textContent.includes('did A'));
  assert.ok(panels[0].textContent.includes('finished B'));
  assert.ok(
    panels[0].querySelector('.rc-body p'),
    'final session HTML must render as elements',
  );
  win.close();
}

function testMultiSessionSplitExhaustionBannerWithHtmlMarkers() {
  const {win} = makePage();
  sendResult(
    win,
    '<h3>Previous Session 1</h3>\n<p>did A</p>\n\n---\n\n' +
      'Task failed after 2 sub-sessions',
  );
  const panels = Array.from(win.document.querySelectorAll('#output > .rc'));
  const headings = panels.map(p => p.querySelector('.rc-h h3').textContent);
  assert.deepStrictEqual(headings, ['Result']);
  assert.ok(
    panels[0].textContent.includes('Task failed after 2 sub-sessions'),
  );
  assert.ok(!panels[0].textContent.includes('did A'));
  win.close();
}

function testMultiSessionSplitKeepsMarkdownBackCompat() {
  // Old persisted history events still carry Markdown '###' markers.
  const {win} = makePage();
  sendResult(
    win,
    '### Previous Session 1\ndid A\n\n---\n\n### Final Session\nfinished B',
  );
  const panels = Array.from(win.document.querySelectorAll('#output > .rc'));
  const headings = panels.map(p => p.querySelector('.rc-h h3').textContent);
  assert.deepStrictEqual(
    headings,
    ['Result'],
    'old Markdown session markers must still split; got ' +
      headings.join(' -> '),
  );
  assert.ok(!panels[0].textContent.includes('did A'));
  assert.ok(panels[0].textContent.includes('finished B'));
  win.close();
}

/**
 * The links of the newest Result panel's body, as [text, href] pairs.
 */
function resultLinks(win) {
  const bodies = resultBodies(win);
  return Array.from(bodies[bodies.length - 1].querySelectorAll('a')).map(a => [
    a.textContent,
    a.getAttribute('href'),
  ]);
}

// A web address the summary wrote as plain text (the pull request the
// task opened) is a link: a click opens it outside the chat, like a
// link the summary marked up itself.  It used to be inert text.
function testPlainUrlsInResultAreLinks() {
  const {win} = makePage({sourceUrl: 'weblink-main.js'});
  const opened = [];
  win.open = (url, target, features) => {
    opened.push({url, target, features});
    return {};
  };
  const pr = 'https://github.com/ksenxx/kiss_ai/pull/1234';
  sendResult(
    win,
    '<p>Opened the pull request ' +
      pr +
      '.</p>' +
      '<ul><li>(mirror: http://git.example.org/o/r/-/merge_requests/7), ' +
      'wiki https://en.wikipedia.org/wiki/Rust_(programming_language)!</li>' +
      '<li><code>https://host.example/a?b=1&amp;c=[2]</code>;</li></ul>' +
      '<p>Already a link: <a href="https://example.com/x">https://example.com/x</a>, ' +
      'no host: https://. and https://)</p>' +
      '<pre><code>curl https://example.com/in-a-code-block</code></pre>',
  );
  assert.deepStrictEqual(resultLinks(win), [
    [pr, pr],
    [
      'http://git.example.org/o/r/-/merge_requests/7',
      'http://git.example.org/o/r/-/merge_requests/7',
    ],
    [
      'https://en.wikipedia.org/wiki/Rust_(programming_language)',
      'https://en.wikipedia.org/wiki/Rust_(programming_language)',
    ],
    ['https://host.example/a?b=1&c=[2]', 'https://host.example/a?b=1&c=[2]'],
    ['https://example.com/x', 'https://example.com/x'],
  ]);
  const body = resultBodies(win)[0];
  assert.strictEqual(
    body.querySelector('p').textContent,
    'Opened the pull request ' + pr + '.',
    'the text reads as before: the full stop stays outside the link',
  );
  assert.ok(
    body.querySelector('li').textContent.startsWith('(mirror: http://git'),
    'text before a link is kept',
  );
  assert.strictEqual(
    body.querySelector('pre a'),
    null,
    'a code block is left to the highlighter',
  );
  const link = body.querySelector('a');
  assert.strictEqual(link.target, '_blank');
  assert.strictEqual(link.rel, 'noopener noreferrer');
  link.dispatchEvent(
    new win.MouseEvent('click', {bubbles: true, cancelable: true, button: 0}),
  );
  assert.deepStrictEqual(opened, [
    {url: pr, target: '_blank', features: 'noopener'},
  ]);

  // A summary without a web address gets no link, and a legacy
  // plain-text result (no summary) links its address too.
  send(win, {type: 'result', success: true, text: 'see ' + pr + ' and a://b'});
  assert.deepStrictEqual(resultLinks(win), [[pr, pr]]);
  sendResult(win, '<p>ftp://files.example/x is no web address</p>');
  assert.deepStrictEqual(resultLinks(win), []);
  // Typographic quotes end an address as the straight ones do, and an
  // ellipsis is cut off its end like the full stops it stands for.
  sendResult(
    win,
    `<p>\u201c${pr}\u201d. \u2018${pr}\u2019, \u00ab${pr}\u00bb and ${pr}\u2026</p>`,
  );
  assert.deepStrictEqual(resultLinks(win), [[pr, pr], [pr, pr], [pr, pr], [pr, pr]]);
  // A long run of unmatched closers is trimmed in one pass, not one
  // scan of the address per bracket (which froze the page).  The budget
  // is this process's CPU time, which a loaded host does not inflate as
  // it does wall time; the scan per bracket took billions of steps here.
  const began = process.cpuUsage();
  sendResult(win, `<p>${pr}(a)${')]}'.repeat(30000)}.</p>`);
  assert.deepStrictEqual(resultLinks(win), [[pr + '(a)', pr + '(a)']]);
  const used = process.cpuUsage(began);
  const cpuMs = (used.user + used.system) / 1000;
  assert.ok(cpuMs < 2000, `trimmed in linear time (${cpuMs} ms of CPU)`);
  win.close();
}

// The answer to an /ask question is rendered like a result: its plain
// web addresses are links too.
function testPlainUrlsInAskAnswerAreLinks() {
  const {win} = makePage({sourceUrl: 'weblink-main.js'});
  const pr = 'https://github.com/ksenxx/kiss_ai/pull/77';
  send(win, {
    type: 'ask_answer',
    question: 'where is the PR?',
    text: '<p>It is at ' + pr + '</p>',
    success: true,
  });
  const a = win.document.querySelector('#output .ask-answer .ask-answer-body a');
  assert.ok(a, 'the address in the answer must be a link');
  assert.strictEqual(a.getAttribute('href'), pr);
  win.close();
}

function main() {
  testPlainUrlsInResultAreLinks();
  console.log('  ok - plain web addresses in a result are links');
  testPlainUrlsInAskAnswerAreLinks();
  console.log('  ok - plain web addresses in an /ask answer are links');
  testHtmlSummaryRendersAsHtml();
  console.log('  ok - HTML summary renders as HTML elements');
  testSummaryIsNotParsedAsMarkdown();
  console.log('  ok - summary is not parsed as Markdown');
  testHtmlSummaryIsSanitized();
  console.log('  ok - HTML summary is sanitized');
  testMultiSessionSplitWithHtmlMarkers();
  console.log('  ok - multi-session split works with <h3> HTML markers');
  testMultiSessionSplitExhaustionBannerWithHtmlMarkers();
  console.log('  ok - exhaustion banner splits with <h3> HTML markers');
  testMultiSessionSplitKeepsMarkdownBackCompat();
  console.log('  ok - Markdown session markers remain back-compatible');
  console.log('resultPanelHtml.test.js: all tests passed');
}

main();
