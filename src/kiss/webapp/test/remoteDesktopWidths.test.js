// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

const assert = require('assert');
const {makePage: makeChatPage, stubDesktop, send, byId} = require('./simplify2_harness');
const {installTokenisedCss} = require('./designTokens');

// What the stylesheets give the desktop page's panes and the chat
// between them.  The widths the page itself works out for the panes,
// their order, their handles and their grips are covered by
// paneLayout.test.js.

// The CSS checks read the computed styles of live elements.  jsdom
// matches no width feature of an @media prelude, so each layout's width
// blocks are applied by name; it resolves no var(), min() or vw either,
// so such a value comes back as the cascade picked it (design tokens
// inlined).
const DESKTOP = {name: 'desktop', desktop: true, media: /\(width >= 900px\)/};
const PHONE = {
  name: 'phone',
  desktop: false,
  media: /\(width < 900px\)|\(width <= 600px\)/,
};
const WIDTH_FALLBACK = 'var(--sidebar-w, var(--sidebar-default-w))';
const MIN_W = 10;

// One of each kind of transcript panel the chat thread renders.
const TRANSCRIPT = [
  {type: 'prompt', text: 'go see src/a.py'},
  {type: 'tool_call', name: 'Read', path: '/tmp/a.txt'},
  {type: 'tool_result', name: 'Read', content: 'data'},
  {type: 'thinking_start'},
  {type: 'thinking_delta', text: 'hmm'},
  {type: 'thinking_end'},
  {type: 'text_delta', text: '# Title\n\nSome **bold** `code`'},
  {type: 'text_end'},
  {type: 'tool_call', name: 'Bash', command: 'ls', description: 'list'},
  {type: 'tool_result', name: 'Bash', content: 'a\nb', is_error: true},
  {type: 'tool_call', name: 'summary', description: '- one\n- two'},
  {type: 'result', text: 'done', success: true},
];

/**
 * A remote chat page in main.js's desktop mode (sidebar docked open) or
 * phone mode, styled by main.css plus remote-codex.css (main.css alone
 * with `mainCssOnly`) with the width blocks `media` matches applied
 * (none for a null `media`).
 */
function styledPage(desktop, media, mainCssOnly = false) {
  const {win} = makeChatPage({
    bodyClass: 'remote-chat',
    extraScripts: ['marked.min.js'],
    beforeScripts: w => stubDesktop(w, desktop),
  });
  const sheets = mainCssOnly ? ['main.css'] : ['main.css', 'remote-codex.css'];
  for (const name of sheets) installTokenisedCss(win, name, {applyMedia: media});
  return win;
}

function computed(win, id) {
  return win.getComputedStyle(byId(win, id));
}

/** Every property of *el*'s computed style, as `{property: value}`. */
function styleOf(win, el) {
  const cs = win.getComputedStyle(el);
  const style = {};
  for (let i = 0; i < cs.length; i++) {
    style[cs.item(i)] = cs.getPropertyValue(cs.item(i));
  }
  return style;
}

/** The computed style of #output and of every element inside it. */
function transcriptStyles(win) {
  const output = byId(win, 'output');
  return [output, ...output.querySelectorAll('*')].map(el => ({
    el: el.tagName.toLowerCase() + '.' + (el.getAttribute('class') || ''),
    style: styleOf(win, el),
  }));
}

function testCssSidePanelsArePanesOfTheGrid() {
  const win = styledPage(true, DESKTOP.media);
  const vars = win.getComputedStyle(win.document.body);
  assert.strictEqual(
    vars.getPropertyValue('--sidebar-min-w').trim(),
    `${MIN_W}px`,
    `the least width of a side panel must be the ${MIN_W}px sliver`,
  );
  assert.strictEqual(
    vars.getPropertyValue('--sidebar-default-w').trim(),
    '20vw',
    'until the page has laid the panes out a panel is a fifth of the window',
  );
  assert.ok(
    byId(win, 'sidebar').classList.contains('open'),
    'the desktop docks the panel open',
  );
  // Each panel is an item of #app's grid, in the flow: it is no
  // longer fixed over the page, so #app keeps no margin free for it.
  for (const [id, area, fallback] of [
    ['sidebar', 'sidebar', WIDTH_FALLBACK],
    ['meta-panel', 'meta', 'var(--meta-w, var(--meta-panel-w))'],
  ]) {
    const panel = computed(win, id);
    assert.strictEqual(panel.gridArea, area, id);
    assert.strictEqual(panel.position, 'relative', id);
    assert.strictEqual(panel.transform, 'none', id);
    for (const padding of [panel.paddingLeft, panel.paddingRight]) {
      assert.strictEqual(
        padding,
        `min(16px, calc(${fallback} / 4))`,
        `the horizontal padding of #${id} must collapse with the panel ` +
          'so a 10px drag really renders 10px (border-box padding ' +
          'would otherwise floor it at 32px)',
      );
    }
  }
  for (const side of ['marginLeft', 'marginRight']) {
    assert.strictEqual(computed(win, 'app')[side], '0px', side);
  }
  // The handles and the grips are columns and a row of the same grid.
  for (const [selector, area] of [
    ['#sidebar-resizer', 'hsidebar'],
    ['#pane-resizer', 'hcontent'],
    ['#meta-resizer', 'hmeta'],
    ['.pane-grip[data-pane="sidebar"]', 'gsidebar'],
    ['.pane-grip[data-pane="chat"]', 'gchat'],
    ['.pane-grip[data-pane="content"]', 'gcontent'],
    ['.pane-grip[data-pane="meta"]', 'gmeta'],
  ]) {
    const el = win.document.querySelector(selector);
    assert.strictEqual(win.getComputedStyle(el).gridArea, area, selector);
  }
  win.close();
  console.log('PASS CSS makes the side panels panes of the grid');
}

function testCssShowsHandlesAndGripsOnTheDesktopOnly() {
  const displays = win =>
    Array.from(
      win.document.querySelectorAll('.pane-handle, .pane-grip'),
      el => win.getComputedStyle(el).display,
    );
  // A phone, and the desktop page before a content tab is open.
  const phone = styledPage(false, PHONE.media);
  assert.deepStrictEqual(displays(phone), Array(7).fill('none'));
  phone.close();
  const desktop = styledPage(true, DESKTOP.media);
  const shown = () =>
    Array.from(
      desktop.document.querySelectorAll('.pane-handle, .pane-grip'),
      el => [
        el.id || 'grip-' + el.dataset.pane,
        desktop.getComputedStyle(el).display !== 'none',
      ],
    );
  const closed = Object.fromEntries(shown());
  assert.deepStrictEqual(
    Object.keys(closed).filter(name => !closed[name]),
    ['grip-content', 'pane-resizer'],
    'only the content pane, with no tab open, has neither grip nor handle',
  );
  send(desktop, {type: 'fileContent', path: '/ws/a.md', name: 'a.md', content: 'x'});
  assert.ok(shown().every(([, on]) => on), 'a tab open: all seven show');
  // A panel that fills the window hides them: there is one pane then.
  byId(desktop, 'app').classList.add('kiss-expanded');
  assert.deepStrictEqual(displays(desktop), Array(7).fill('none'));
  desktop.close();
  console.log('PASS CSS shows the handles and the grips on the desktop only');
}

function testCssDockedRulesRequireAnOpenSidebar() {
  // The burger button only toggles #sidebar.open, so every docked rule
  // must depend on that class — otherwise the panel stays glued to the
  // screen and the chat never reclaims its width.  The closed panel
  // computes exactly as it does with the desktop blocks left out.
  const docked = styledPage(true, DESKTOP.media);
  const undocked = styledPage(true, null);
  for (const win of [docked, undocked]) {
    byId(win, 'sidebar').classList.remove('open');
  }
  assert.deepStrictEqual(
    styleOf(docked, byId(docked, 'sidebar')),
    styleOf(undocked, byId(undocked, 'sidebar')),
    'docked #sidebar rules must be scoped to #sidebar.open',
  );
  docked.close();
  undocked.close();
  console.log('PASS CSS docks the sidebar only while it is open');
}

function testCssSettingsPanelStaysNarrow() {
  const win = styledPage(true, DESKTOP.media);
  // The panel is a row of the chat pane; its form stops at the bound.
  assert.strictEqual(
    win
      .getComputedStyle(
        win.document.querySelector('#settings-panel > .sidebar-section'),
      )
      .getPropertyValue('padding-right'),
    'max(16px, calc(100% + 16px - var(--settings-panel-w, 100%)))',
    'the settings form must stay a narrow fixed-width column',
  );
  assert.match(
    win.getComputedStyle(win.document.body).getPropertyValue('--settings-panel-w'),
    /^\s*\d+px\s*$/,
    'the narrow settings width must be a fixed pixel bound',
  );
  win.close();
  console.log('PASS CSS keeps the desktop settings panel narrow');
}

function testCssChatPanelsNotRestyled() {
  // The chat thread is styled by main.css alone: adding remote-codex.css
  // leaves every element of a rendered transcript computing the same
  // style, on either layout.
  for (const layout of [DESKTOP, PHONE]) {
    const plain = styledPage(layout.desktop, layout.media, true);
    const remote = styledPage(layout.desktop, layout.media);
    for (const win of [plain, remote]) {
      for (const ev of TRANSCRIPT) send(win, ev);
    }
    const expected = transcriptStyles(plain);
    assert.ok(
      plain.document.querySelector('#output .tc.tc-summary'),
      'the transcript must render its panels',
    );
    assert.deepStrictEqual(
      transcriptStyles(remote),
      expected,
      `remote-codex.css must not restyle the chat thread (${layout.name})`,
    );
    plain.close();
    remote.close();
  }
  console.log('PASS CSS chat panels keep the main.css look');
}

function testCssComposerFullWidth() {
  for (const layout of [DESKTOP, PHONE]) {
    const win = styledPage(layout.desktop, layout.media);
    const box = computed(win, 'input-container');
    assert.strictEqual(
      box.maxWidth,
      'none',
      'the composer must have NO width cap so it is as wide as the ' +
        `chat page (${layout.name})`,
    );
    assert.strictEqual(box.width, 'auto', 'the composer has no fixed width');
    assert.strictEqual(
      box.marginLeft + ' ' + box.marginRight,
      '0px 0px',
      `the composer must not be a centered narrow column (${layout.name})`,
    );
    win.close();
  }
  console.log('PASS CSS composer spans the full chat page width');
}

testCssSidePanelsArePanesOfTheGrid();
testCssShowsHandlesAndGripsOnTheDesktopOnly();
testCssDockedRulesRequireAnOpenSidebar();
testCssSettingsPanelStaysNarrow();
testCssChatPanelsNotRestyled();
testCssComposerFullWidth();
console.log('All remoteDesktopWidths tests passed.');
