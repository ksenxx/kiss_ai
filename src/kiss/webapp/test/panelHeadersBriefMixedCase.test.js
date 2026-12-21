// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// Chat page event panels (user requirements, 2026-10-07):
//   - a Thoughts panel is never collapsed or hidden by any automatic
//     pass (streaming sweep, replay, finished-task digest) except a
//     summary tool call, which adopts it with the steps it recounts;
//     otherwise only a click on its header folds it;
//   - a collapsed Bash panel's header reads "Bash <description>", with
//     no "description:" label;
//   - a collapsed Read or Write panel's header reads "<Tool> <path>",
//     with no "path:" label;
//   - no collapsible panel header is rendered in uppercase, nor is the
//     header of the Task Info line that stands in the transcript.
// The transcript is rendered by the real media/main.js with
// media/main.css injected; share.js's collapsePreview is checked on the
// serialized DOM the way a shared page toggles it.

const assert = require('assert');
const harness = require('./simplify2_harness');
const {
  readyTabId,
  output,
  headerText,
  collapsedHeaderText,
  shareTranscript,
  foldedShareHeaders,
} = harness;

/** The harness page with main.css applied; `win.__posted` is its ledger. */
function makePage() {
  const {win, posted} = harness.makePage();
  harness.loadMainCss(win);
  win.__posted = posted;
  return win;
}

const send = harness.send;

function topLevel(win) {
  return Array.from(output(win).children).filter(
    el => el.classList && el.classList.contains('collapsible'),
  );
}

function thoughtsPanels(win) {
  return Array.from(output(win).querySelectorAll('.llm-panel'));
}

/** One agent step: a thought, a tool call and its result. */
function sendStep(win, i) {
  send(win, {type: 'thinking_start'});
  send(win, {type: 'thinking_delta', text: 'thought number ' + i});
  send(win, {type: 'thinking_end'});
  send(win, {type: 'text_delta', text: 'words of step ' + i});
  send(win, {type: 'text_end'});
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'echo ' + i,
    description: 'echo step ' + i,
  });
  send(win, {
    type: 'tool_result',
    name: 'Bash',
    output: String(i),
    success: true,
  });
}

function startTask(win, task) {
  harness.startTask(win, win.__posted, task);
}

function assertThoughtsVisible(win, where) {
  const panels = thoughtsPanels(win);
  assert.ok(panels.length > 0, where + ': the transcript has Thoughts panels');
  for (const p of panels) {
    assert.ok(
      !p.classList.contains('collapsed'),
      where + ': a Thoughts panel is not collapsed',
    );
    assert.ok(
      !p.closest('.summary-sub'),
      where + ': a Thoughts panel is not adopted by a summary',
    );
    assert.strictEqual(
      win.getComputedStyle(p).display !== 'none',
      true,
      where + ': a Thoughts panel is displayed',
    );
  }
}

// Thoughts panels staying open while the task streams (the sweep folds
// the tool panels only) is pinned by streamKeepsTwoPanelsOpen.test.js.

function testSummaryFoldsThoughtsToo() {
  // The one automatic fold a Thoughts panel takes part in: a summary
  // tool call adopts the Thoughts panels of the steps it recounts
  // along with their tool panels (a steering Message, an answer or a
  // Question remain expanded after it).
  const win = makePage();
  startTask(win, 'Summarize around the thoughts');
  for (let i = 1; i <= 3; i++) sendStep(win, i);
  send(win, {type: 'prompt', text: 'steer', steer: true});
  send(win, {type: 'tool_call', name: 'summary', description: 'three steps'});
  const summary = output(win).querySelector('.tc-summary');
  assert.ok(summary.classList.contains('collapsed'), 'the summary panel folds');
  const adopted = Array.from(summary.querySelector('.summary-sub').children);
  const adoptedThoughts = adopted.filter(el =>
    el.classList.contains('llm-panel'),
  );
  assert.strictEqual(
    adoptedThoughts.length,
    3,
    'the summary adopts the three Thoughts panels',
  );
  assert.strictEqual(
    adopted.filter(el => el.classList.contains('tc-bash')).length,
    3,
    'the summary adopts the tool panels: ' +
      adopted.map(e => e.className).join(','),
  );
  const top = topLevel(win);
  assert.strictEqual(
    top[top.length - 2],
    summary,
    'the summary precedes the preserved message',
  );
  assert.ok(
    top[top.length - 1].classList.contains('user-msg'),
    'the preserved message follows the summary',
  );
  assert.strictEqual(
    top.filter(p => p.classList.contains('llm-panel')).length,
    0,
    'no Thoughts panel of the recounted steps stays top-level',
  );
  win.close();
  console.log(
    '  ok - a summary tool call folds the Thoughts panels of its steps',
  );
}

function testThoughtsNeverCollapsedOnReplayOrDigest() {
  const win = makePage();
  const events = [{type: 'prompt', text: 'replayed'}];
  for (let i = 1; i <= 3; i++) {
    events.push({type: 'thinking_start'});
    events.push({type: 'thinking_delta', text: 'replayed thought ' + i});
    events.push({type: 'thinking_end'});
    events.push({
      type: 'tool_call',
      name: 'Read',
      path: '/tmp/file' + i + '.txt',
    });
    events.push({
      type: 'tool_result',
      name: 'Read',
      output: 'x',
      success: true,
    });
  }
  events.push({type: 'result', text: 'done', success: true});
  send(win, {
    type: 'task_events',
    events,
    task: 'replayed',
    tabId: readyTabId(win.__posted),
    chat_id: 'chat-replayed',
  });
  send(win, {type: 'status', running: false});
  send(win, {type: 'usage_info', text: 'Steps: 3/10'});
  assertThoughtsVisible(win, 'replay');
  const reads = Array.from(output(win).querySelectorAll('.tc-path'));
  assert.ok(
    reads.length === 3 && reads.every(p => p.classList.contains('collapsed')),
    'the replay folds the Read panels',
  );
  win.close();
  console.log('  ok - a replayed finished task keeps its Thoughts panels open');
}

function testThoughtsFoldOnlyByClick() {
  const win = makePage();
  startTask(win, 'Fold by hand');
  sendStep(win, 1);
  const p = thoughtsPanels(win)[0];
  const hdr = p.querySelector('.collapse-header');
  hdr.click();
  assert.ok(
    p.classList.contains('collapsed'),
    'the header click folds the Thoughts panel',
  );
  assert.ok(
    /thought number 1|words of step 1/.test(
      hdr.querySelector('.collapse-preview').textContent,
    ),
  );
  hdr.click();
  assert.ok(!p.classList.contains('collapsed'), 'a second click unfolds it');
  win.close();
  console.log('  ok - only a header click folds a Thoughts panel');
}

function testBashCollapsedHeaderIsDescription() {
  const win = makePage();
  startTask(win, 'Bash header');
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls -la /tmp && echo done',
    description: 'List the temp dir',
  });
  const panel = output(win).querySelector('.tc-bash');
  // A tool call's panel starts folded; a header click unfolds it.
  assert.ok(panel.classList.contains('collapsed'), 'folded at birth');
  panel.querySelector('.tc-h').click();
  assert.ok(
    !panel.classList.contains('collapsed'),
    'a header click unfolds it',
  );
  const expanded = headerText(panel.querySelector('.tc-h'));
  assert.strictEqual(expanded, 'Bash', 'expanded: the header is the tool name');
  assert.ok(
    /description:\s*List the temp dir/.test(
      panel.querySelector('.tc-b').textContent,
    ),
    'expanded: the body still labels the description',
  );
  const txt = collapsedHeaderText(panel);
  assert.strictEqual(
    txt,
    'Bash List the temp dir',
    'collapsed: "Bash <description>"',
  );
  assert.ok(!/description/.test(txt), 'no "description:" label in the header');
  assert.ok(!/ls -la/.test(txt), 'the command is not in the header');
  win.close();
  console.log('  ok - a collapsed Bash panel reads "Bash <description>"');
}

function testBashWithoutDescriptionPreviewsBody() {
  const win = makePage();
  startTask(win, 'Bash no description');
  send(win, {type: 'tool_call', name: 'Bash', command: 'uptime'});
  const panel = output(win).querySelector('.tc-bash');
  const txt = collapsedHeaderText(panel);
  assert.strictEqual(
    txt,
    'Bash uptime',
    'without a description the body is the preview',
  );
  win.close();
  console.log('  ok - a Bash panel without description previews its command');
}

function testReadWriteCollapsedHeaderIsPath() {
  const win = makePage();
  startTask(win, 'Read Write headers');
  send(win, {type: 'tool_call', name: 'Read', path: '/home/u/proj/src/app.py'});
  send(win, {
    type: 'tool_call',
    name: 'Write',
    path: '/home/u/proj/src/new.py',
    content: 'print("hello")\n',
    lang: 'python',
  });
  send(win, {
    type: 'tool_call',
    name: 'Edit',
    path: '/home/u/proj/src/old.py',
    old_string: 'a',
    new_string: 'b',
  });
  const panels = Array.from(output(win).querySelectorAll('.tc'));
  assert.strictEqual(panels.length, 3);
  const [read, write, edit] = panels;
  assert.strictEqual(collapsedHeaderText(read), 'Read /home/u/proj/src/app.py');
  assert.strictEqual(
    collapsedHeaderText(write),
    'Write /home/u/proj/src/new.py',
  );
  // An Edit panel reads the same way: its path, not its diff.
  assert.strictEqual(collapsedHeaderText(edit), 'Edit /home/u/proj/src/old.py');
  assert.ok(edit.querySelector('.tc-b .diff-old'), 'the body keeps the diff');
  for (const p of [read, write, edit]) {
    const txt = p.querySelector('.collapse-header').textContent;
    assert.ok(!/path:/i.test(txt), 'no "path:" label in the header: ' + txt);
    assert.ok(
      /path:/.test(p.querySelector('.tc-b').textContent),
      'the expanded body still labels the path',
    );
    assert.ok(
      p.querySelector('.tc-arg-path .tp'),
      'the path stays a clickable .tp',
    );
  }
  // Any other tool keeps the whole-body preview, path label included.
  send(win, {
    type: 'tool_call',
    name: 'Patch',
    path: '/home/u/proj/src/old.py',
    old_string: 'a',
    new_string: 'b',
  });
  const other = output(win).querySelectorAll('.tc')[3];
  assert.strictEqual(
    collapsedHeaderText(other),
    'Patch path: /home/u/proj/src/old.py - a + b',
  );
  win.close();
  console.log('  ok - collapsed Read/Write/Edit panels read "<Tool> <path>"');
}

function testSharePagePreviewMatches() {
  const win = makePage();
  startTask(win, 'Share preview');
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'ls',
    description: 'list files',
  });
  send(win, {
    type: 'tool_call',
    name: 'Write',
    path: '/tmp/w.txt',
    content: 'x',
  });
  send(win, {
    type: 'tool_call',
    name: 'Edit',
    path: '/tmp/e.txt',
    old_string: 'a',
    new_string: 'b',
  });
  // A shared page is the serialized transcript, re-driven by share.js.
  const sw = shareTranscript(win);
  assert.deepStrictEqual(
    foldedShareHeaders(sw),
    ['Bash list files', 'Write /tmp/w.txt', 'Edit /tmp/e.txt'],
    'shared page headers',
  );
  sw.close();
  console.log('  ok - a shared page folds panels to the same headers');
}

// A folded panel's preview reads as its body does.  A block (an
// argument row, a diff line, a block of raw HTML) is on lines of its
// own: a space sets its text off from what is before and after it.  An
// inline element continues the text it is in: the changed part of a
// diff line, a code span in parentheses.  So it is on a shared page.
function testPreviewSpacesBlocksNotInlineElements() {
  const {win, posted} = harness.makePage({extraScripts: ['marked.min.js']});
  harness.loadMainCss(win);
  harness.startTask(win, posted, 'Inline preview');
  send(win, {
    type: 'text_delta',
    text: '<div>block</div>tail\n\nsee (`code`)x',
  });
  send(win, {type: 'text_end'});
  // A tool whose folded header is its whole body (an Edit panel's is
  // its path alone), so the diff's inline element is in the preview.
  send(win, {
    type: 'tool_call',
    name: 'Patch',
    path: '/tmp/e.py',
    old_string: 'x = foo(1)',
    new_string: 'x = foo(2)',
  });
  assert.strictEqual(
    collapsedHeaderText(thoughtsPanels(win)[0]),
    'Thinking block tail see (code)x',
  );
  const edit = 'Patch path: /tmp/e.py - x = foo(1) + x = foo(2)';
  assert.strictEqual(collapsedHeaderText(output(win).querySelector('.tc')), edit);
  const sw = shareTranscript(win);
  assert.deepStrictEqual(foldedShareHeaders(sw), [edit], 'shared page');
  sw.close();
  console.log('  ok - a folded preview spaces blocks, not inline elements');
}

function testHeadersAreMixedCase() {
  const win = makePage();
  startTask(win, 'Mixed case headers');
  send(win, {type: 'system_prompt', text: 'You are a test.'});
  send(win, {type: 'ask_answer', question: 'q?', answer: 'a.'});
  sendStep(win, 1);
  send(win, {
    type: 'tool_call',
    name: 'Bash',
    command: 'false',
    description: 'fail',
  });
  send(win, {
    type: 'tool_result',
    name: 'Bash',
    content: 'boom',
    is_error: true,
  });
  send(win, {
    type: 'tool_call',
    name: 'ask_user_question',
    extras: {question: 'why?'},
  });
  const sels = [
    '.tc-h',
    '.llm-panel-hdr',
    '.system-prompt-h',
    '.prompt-h',
    '.task-panel-h',
    '.ask-answer-label',
    '.tr .rl',
  ];
  for (const sel of sels) {
    const els = output(win).querySelectorAll(sel);
    assert.ok(els.length > 0, sel + ' rendered');
    for (const el of els) {
      const tt = win
        .getComputedStyle(el)
        .getPropertyValue('text-transform')
        .trim();
      assert.ok(
        tt === '' || tt === 'none',
        sel + ' is not transformed: ' + JSON.stringify(tt),
      );
    }
  }
  // The Task Info line of the running task stands after the task's
  // text, before its event panels, under a header set as a tool
  // call's is: the loop above checked it with theirs.
  const names = Array.from(output(win).querySelectorAll('.tc-h')).map(h =>
    h.firstChild.textContent.trim(),
  );
  assert.deepStrictEqual(
    names,
    ['Task Info', 'Bash', 'Bash', 'Question'],
    'the Task Info line and the tool names keep their own case',
  );
  assert.strictEqual(
    output(win).querySelector('.llm-panel-hdr').firstChild.textContent,
    'Thinking',
  );
  win.close();
  console.log('  ok - collapsible panel headers are mixed case');
}

function main() {
  testSummaryFoldsThoughtsToo();
  testThoughtsNeverCollapsedOnReplayOrDigest();
  testThoughtsFoldOnlyByClick();
  testBashCollapsedHeaderIsDescription();
  testBashWithoutDescriptionPreviewsBody();
  testReadWriteCollapsedHeaderIsPath();
  testSharePagePreviewMatches();
  testPreviewSpacesBlocksNotInlineElements();
  testHeadersAreMixedCase();
  console.log('panelHeadersBriefMixedCase: all tests passed');
}

main();
