// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// The one-line preview a folded panel's header shows after its title,
// read off the real page: a block element (a paragraph, a code block)
// reads as a space on either side of its text, an inline element
// (bold text, inline code, a link) continues the text it is in, the
// panel chrome (the Copy button, the timestamp) never reaches it, and
// an open panel shows no preview at all.  The body is hidden while the
// panel is folded, so the text must not come from innerText.  The
// Markdown is the answer to an /ask, which the page draws as Markdown;
// a prompt is plain text, shown as it was sent, and so is its preview.

const assert = require('assert');
const {
  makePage,
  loadMainCss,
  send,
  output,
  openRunningTask,
  click,
} = require('./simplify2_harness');

const MARKDOWN = [
  'First **bold**part and `inline` code.',
  '',
  'Second paragraph.',
  '',
  '```',
  'command1',
  '```',
  '',
  '```',
  'command2',
  '```',
].join('\n');

const EXPECTED =
  'First boldpart and inline code. Second paragraph. command1 command2';
const EXPECTED_AS_SENT =
  'First **bold**part and `inline` code. Second paragraph. ``` command1 ``` ``` command2 ```';

function testFoldedMarkdownPreview() {
  const {win, posted} = makePage({extraScripts: ['marked.min.js']});
  loadMainCss(win);
  openRunningTask(win, posted, 'Preview spacing');
  send(win, {type: 'ask_answer', text: MARKDOWN});
  const panel = output(win).querySelector('.ev.ask-answer');
  const header = panel.querySelector(':scope > .ask-answer-h');
  const body = panel.querySelector(':scope > .ask-answer-body');
  assert.ok(body.querySelector('pre') && body.querySelector('strong'), 'the body is rendered markdown');
  const preview = header.querySelector('.collapse-preview');
  assert.ok(!panel.classList.contains('collapsed'), 'the answer panel starts open');
  assert.strictEqual(preview.textContent, '', 'an open panel shows no preview');

  click(win, header);
  assert.ok(panel.classList.contains('collapsed'), 'a click folds the panel');
  assert.strictEqual(win.getComputedStyle(body).display, 'none', 'the folded body is hidden');
  assert.strictEqual(preview.textContent, EXPECTED);
  win.close();
  console.log('  ok - a folded Markdown panel previews its text on one line');
}

function testFoldedPromptPreview() {
  const {win, posted} = makePage({extraScripts: ['marked.min.js']});
  loadMainCss(win);
  openRunningTask(win, posted, 'Preview spacing');
  send(win, {type: 'prompt', text: MARKDOWN});
  const panel = output(win).querySelector('.ev.prompt');
  assert.ok(panel && panel.classList.contains('collapsed'), 'the prompt panel starts folded');
  const body = panel.querySelector(':scope > .prompt-body');
  assert.strictEqual(win.getComputedStyle(body).display, 'none', 'the folded body is hidden');
  assert.strictEqual(body.textContent, MARKDOWN, 'the body is the prompt as it was sent');
  const preview = panel.querySelector(':scope > .prompt-h .collapse-preview');
  assert.strictEqual(preview.textContent, EXPECTED_AS_SENT);
  win.close();
  console.log('  ok - a folded prompt panel previews its text on one line');
}

function testFoldedToolPanelPreview() {
  const {win, posted} = makePage();
  loadMainCss(win);
  openRunningTask(win, posted, 'Preview spacing');
  // Its arguments are adjacent <div>s with no white space between them.
  send(win, {type: 'tool_call', name: 'Grep', extras: {pattern: 'foo', glob: '*.py'}});
  const panel = output(win).querySelector('.ev.tc');
  assert.ok(panel.classList.contains('collapsed'), 'the tool panel is folded');
  assert.ok(panel.querySelector('.panel-time').textContent, 'the panel shows its time');
  const header = panel.querySelector(':scope > .tc-h');
  const preview = header.querySelector('.collapse-preview');
  assert.strictEqual(preview.textContent, 'pattern: foo glob: *.py');

  click(win, header);
  assert.ok(!panel.classList.contains('collapsed'), 'a click opens the panel');
  assert.strictEqual(preview.textContent, '', 'an open panel shows no preview');

  click(win, header);
  assert.ok(panel.classList.contains('collapsed'), 'a second click folds it again');
  assert.strictEqual(
    preview.textContent,
    'pattern: foo glob: *.py',
    'the preview is built afresh, without the time or the buttons',
  );
  win.close();
  console.log('  ok - a folded tool panel previews its arguments on one line');
}

testFoldedMarkdownPreview();
testFoldedPromptPreview();
testFoldedToolPanelPreview();
console.log('All collapsePreviewSpacing tests passed');
