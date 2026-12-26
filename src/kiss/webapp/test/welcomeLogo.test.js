// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Both welcome logos name the product. Check the outcome heading, the
// absence of the old suggestions and remote credentials, and live theme
// changes. The server-side tests in test_welcome_logo_html.py check the
// logo URLs, content hashes and the actual PNGs.

'use strict';

const assert = require('assert');
const {makePage, send, click} = require('./simplify2_harness.js');

function testMarkupHasLogosAndNoSuggestions() {
  const {win} = makePage({placeholders: {PRODUCT_NAME: 'KISS Sorcar'}});
  const doc = win.document;
  for (const id of ['welcome-logo', 'welcome-logo-dark']) {
    const logo = doc.querySelector(`#welcome img#${id}.welcome-logo`);
    assert.ok(logo, `the welcome page must show the ${id} image`);
    assert.strictEqual(
      logo.getAttribute('alt'),
      'KISS Sorcar',
      'the logo is the wordmark: it names the product',
    );
  }
  assert.strictEqual(
    doc.querySelector('#welcome h2').textContent,
    'What would you like to accomplish?',
    'the question stays under the logo',
  );
  assert.strictEqual(doc.getElementById('suggestions'), null);
  assert.strictEqual(
    doc.getElementById('welcome-config'),
    null,
    'the remote URL / password block is not on the welcome page',
  );
  win.close();
  console.log('  ok - the page renders both logos and no config block');
}

function testNewChatRequestsWelcomeInfoOnly() {
  const {win, posted} = makePage();
  const welcome = win.document.getElementById('welcome');
  assert.ok(welcome.querySelector('#welcome-logo'), 'logo is on the page');

  // "+" keeps a chat that is still new; the daemon's task-text echo
  // makes the boot chat "used" so "+" opens a new one.
  send(win, {type: 'setTaskText', text: 'first task'});
  posted.length = 0;
  click(win, win.document.getElementById('new-chat-btn'));
  const types = posted.map(m => m.type);
  assert.ok(types.includes('newChat'), `new chat posts newChat: ${types}`);
  // The welcome info (remote URL) is the only information a new chat asks
  // for: no config, model list or history fetch rides along.
  assert.deepStrictEqual(
    types.filter(t => t.startsWith('get')),
    ['getWelcomeInfo'],
    `new chat asks for the welcome info and nothing else: ${types}`,
  );
  assert.ok(
    welcome.querySelector('#welcome-logo'),
    'logo survives a new chat',
  );
  win.close();
  console.log('  ok - new chat requests getWelcomeInfo');
}

// The highlight sheet follows the page theme: the saved theme selects
// the sheet at start-up and the theme toggle swaps it live, both ways.
function testHighlightSheetFollowsTheTheme() {
  const hljs = {dark: '/m/dark.css', light: '/m/light.css'};
  const {win} = makePage({
    beforeScripts: w => {
      w.__HLJS_THEME_CSS__ = hljs;
      w.localStorage.setItem('kissRemoteTheme', 'light');
    },
  });
  const link = win.document.getElementById('hljs-theme');
  assert.ok(link, 'chat.html links the highlight sheet as #hljs-theme');
  assert.ok(
    win.document.body.classList.contains('light-theme'),
    'the saved light theme is applied at start',
  );
  assert.strictEqual(link.getAttribute('href'), '/m/light.css', 'light at start');
  const btn = win.document.getElementById('theme-btn');
  assert.ok(btn, 'the theme toggle exists');
  click(win, btn);
  assert.ok(!win.document.body.classList.contains('light-theme'));
  assert.strictEqual(link.getAttribute('href'), '/m/dark.css', 'dark after toggle');
  click(win, btn);
  assert.ok(win.document.body.classList.contains('light-theme'));
  assert.strictEqual(link.getAttribute('href'), '/m/light.css', 'light again');
  win.close();
  console.log('  ok - the highlight sheet follows the page theme');
}

testMarkupHasLogosAndNoSuggestions();
testNewChatRequestsWelcomeInfoOnly();
testHighlightSheetFollowsTheTheme();
