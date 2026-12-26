// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end tests for Skills, Extensions and Plugins (the skillspanel
// block of media/main.js and the three apps in src/kiss/apps).
//
// * each tile opens its app with its own refresh button and a search
//   field above the scrolling list;
// * a `skills` reply lists the skills the agent can use (name, source
//   badge, description), the count line, the empty-state text or the
//   failure; the refresh button asks again and turns until the reply;
// * Enter in the field or its button sends `searchSkills` with the
//   trimmed text and a fresh `generation`, and shows a busy state
//   until the `skillSearch` echoing that generation arrives (any
//   other is dropped: it answers an earlier search); the found skills
//   are listed in the order received, each with a link to its page,
//   its source, its installs and a + (or "Added"); Clear removes them;
// * + sends `installSkill` and the row waits ("Checking…") for the
//   `skillInstall` of its id: installed, review (findings, "Add
//   anyway", which sends `force: true`, and "Cancel", which forgets
//   the verdict), blocked or error; a skill
//   the newest search says is there is Added whatever a check said;
// * nothing a reply carries is ever parsed as HTML, and a link takes
//   only an http(s) address;
// * every command names the folder the side views browse (`workDir`,
//   once one is known), and a change of that folder asks for its
//   skills;
// * a machine switch holds the list and asks the new machine; a list
//   or search of another machine is dropped while a check keeps its
//   machine's row waiting, and a lost daemon connection releases every
//   wait;
// * a check the transport has yet to send when the connection is
//   back (its + was pressed as the socket was closing) is awaited
//   again: on the real transport (media/transport.js).
//
// The content tabs, Extensions and Plugins, and the delete buttons:
//
// * a click or the keyboard picks a content tab; the other apps keep
//   their text, search and scroll offset;
// * a `packages` reply lists the added extensions or plugins of its
//   `kind`; `searchPackages` and `installPackage` name the kind and
//   run the search and the check as for a skill, and an added package
//   has its list and the skills asked for again;
// * every added package, and every skill the daemon calls `deletable`,
//   has a delete button that asks first: `deleteSkill` or
//   `deletePackage` is sent once, a refusal is shown with the question
//   left open, and after a delete the lists it changed are asked for
//   again and the searches that may say "Added" of it are made again;
// * a machine switch, a lost connection, a reconnect that still owes a
//   check or a delete (on the real transport too) and an older server
//   are handled in the three panes as in the Skills pane.
//
// sidebarPanels.test.js covers when the apps ask for data (connect,
// poll, machine switch).

'use strict';

const assert = require('assert');
const {
  makePage: makeChatPage,
  send,
  click,
  stubRaf,
  fakeMatchMedia,
  fakeIntervals,
  pickMachine,
  sendWorkDir,
  assertPlainEqual: eq,
  byId: el,
  lastMsg,
} = require('./simplify2_harness');
const {
  makeRunner,
  key,
  IME_FORMS,
  showApp,
} = require('./ui_antipattern_harness');
const {
  installFakeWebSocket,
  readShimJs,
  frames,
  authenticate,
  settle,
} = require('./transport_page_helpers');

const APPS = ['skills', 'extensions', 'plugins'];
// Every page a test builds; the runner closes them once it has settled.
const windows = [];
const {test, report} = makeRunner({windows});

/**
 * Boot a remote chat page whose daemon is up.  `desktop` (default
 * true) is the (min-width: 900px) media query: false boots the phone
 * layout, where the side panel is a drawer.  Open `app` (Skills by
 * default) from its tile, or leave the apps docked for `null`.
 * `sockets`: an array that boots the page on the real transport
 * (media/transport.js) over a fake WebSocket and collects its sockets;
 * the daemon's status then comes from its handshake instead.
 */
function makePage({desktop = true, app = 'skills', sockets} = {}) {
  let intervals;
  const {win, posted} = makeChatPage({
    bodyClass: 'remote-chat',
    sourceUrl: 'skillspanel-main.js',
    beforeScripts(win) {
      stubRaf(win);
      intervals = fakeIntervals(win).intervals;
      fakeMatchMedia(win, desktop);
      if (sockets) {
        installFakeWebSocket(win, sockets, {connecting: true});
        win.eval(readShimJs()); // in place of the recording transport
      }
    },
  });
  windows.push(win);
  if (!sockets) send(win, {type: 'daemonStatus', connected: true});
  if (app) showApp(win, app);
  return {win, posted, intervals};
}

/** Apps still waiting for a manual refresh; their buttons spin and are disabled. */
function refreshing(win) {
  return APPS.filter(id => {
    const button = el(win, 'meta-' + id + '-refresh');
    assert.strictEqual(button.classList.contains('spinning'), button.disabled);
    return button.disabled;
  });
}

/** The content tabs after all three apps have been opened, in order. */
function appTabs(win) {
  const list = el(win, 'content-tab-list');
  assert.strictEqual(list.getAttribute('role'), 'tablist');
  const tabs = Array.from(list.querySelectorAll('[role=tab]'));
  eq(
    tabs.map(tab => tab.querySelector('.chat-tab-label').textContent),
    ['Skills', 'Extensions', 'Plugins'],
  );
  return tabs;
}

/** The selected tab alone shows its app and is a Tab stop. */
function assertSelectedApp(win, selected) {
  const tabs = appTabs(win);
  for (const [index, id] of APPS.entries()) {
    const picked = id === selected;
    const view = el(win, id + '-app').closest('.kapp-tab-view');
    assert.strictEqual(view.style.display !== 'none', picked, id);
    assert.strictEqual(
      tabs[index].getAttribute('aria-selected'),
      String(picked),
    );
    assert.strictEqual(tabs[index].tabIndex, picked ? 0 : -1);
  }
}

/** The Skills commands the page posted from index *from* on. */
function skillPosts(posted, from) {
  return posted
    .slice(from || 0)
    .filter(m =>
      ['getSkills', 'searchSkills', 'installSkill'].includes(m.type),
    );
}

/** Every command of the three apps the page posted from index *from* on. */
function panelPosts(posted, from) {
  return posted
    .slice(from || 0)
    .filter(m => /(Skills?|Packages?)$/.test(m.type));
}

/**
 * Press the refresh button of each app in turn: an app asks for its
 * own list alone, stamped with the `generation` of its refresh
 * (P258-4), and its button waits with those pressed before it.
 */
function refreshEachApp(win, posted, generation) {
  const requests = [
    {type: 'getSkills'},
    {type: 'getPackages', kind: 'extension'},
    {type: 'getPackages', kind: 'plugin'},
  ];
  for (const [index, id] of APPS.entries()) {
    showApp(win, id);
    const from = posted.length;
    click(win, el(win, 'meta-' + id + '-refresh'));
    eq(panelPosts(posted, from), [
      {...requests[index], listGeneration: generation},
    ]);
    eq(refreshing(win), APPS.slice(0, index + 1));
  }
}

const SKILLS = [
  {
    name: 'docx',
    description: 'Create, edit and analyze Word documents.',
    source: 'bundled',
  },
  {name: 'pdf-forms', description: 'Fill in PDF forms.', source: 'user'},
  {name: 'release-notes', description: '', source: ''},
];

const FOUND = [
  {
    id: 'acme/skills/pdf',
    name: 'pdf',
    source: 'acme/skills',
    installs: 233480,
    url: 'https://skills.example/acme/skills/pdf',
    installed: false,
  },
  {
    id: 'acme/skills/pdf-forms',
    name: 'pdf-forms',
    source: 'acme/skills',
    installs: 1200,
    url: 'http://skills.example/acme/skills/pdf-forms',
    installed: true,
  },
  {
    id: 'solo/kit/pdf-ocr',
    name: 'pdf-ocr',
    source: 'solo/kit',
    installs: 1,
    url: '',
    installed: false,
  },
];

const FINDINGS = [
  {
    severity: 'medium',
    rule: 'network',
    message: 'Downloads a script at run time',
    file: 'scripts/setup.sh',
    line: 12,
  },
  {
    severity: 'low',
    rule: 'docs',
    message: 'Asks for broad file access',
    file: 'SKILL.md',
    line: 0,
  },
  {severity: 'info', rule: 'note', message: 'No licence', file: '', line: 0},
];

// Skills as a daemon that can delete them lists them: `deletable` and,
// where the skill is a folder of its own, its `location`.
const OWNED_SKILLS = [
  {
    name: 'docx',
    description: 'Create, edit and analyze Word documents.',
    source: 'bundled',
    deletable: false,
    location: '',
  },
  {
    name: 'pdf-forms',
    description: 'Fill in PDF forms.',
    source: 'user',
    deletable: true,
    location: '~/.kiss/skills/pdf-forms',
  },
  {
    name: 'release-notes',
    description: '',
    source: 'project',
    deletable: true,
    location: '',
  },
];

// What is added, as a `packages` reply lists it.
const EXTENSIONS = [
  {
    name: 'context7',
    description: 'Up-to-date documentation of any library.',
    version: '1.0.7',
    source: 'upstash/context7',
    url: 'https://github.com/upstash/context7',
    summary: '1 skill, 1 MCP server (context7)',
    notes: ['Needs CONTEXT7_API_KEY.', 'Not used by Sorcar: hooks.'],
  },
  // Nothing but a name: no link, no badge, no line under it.
  {name: 'local-notes'},
];

// What a search of extensions or plugins finds.
const FOUND_PACKAGES = [
  {
    id: 'gemini-cli-extensions/conductor',
    name: 'conductor',
    description: 'Plan and implement features.',
    source: 'gemini-cli-extensions/conductor',
    url: 'https://github.com/gemini-cli-extensions/conductor',
    stars: 2874,
    repo: 'gemini-cli-extensions/conductor',
    ref: 'main',
    path: '',
    installed: false,
  },
  {
    id: 'upstash/context7',
    name: 'context7',
    description: '',
    source: 'upstash/context7',
    url: 'https://github.com/upstash/context7',
    stars: 1,
    repo: 'upstash/context7',
    ref: 'v1.0.7',
    path: '',
    installed: true,
  },
  {
    id: 'acme/tools/plugins/hookify',
    name: 'hookify',
    description: 'Create hooks.',
    source: 'acme/tools',
    url: '',
    stars: null,
    repo: 'acme/tools',
    ref: 'main',
    path: 'plugins/hookify',
    installed: false,
  },
];

/**
 * The available skills as [{name, badge, sub, tip}], in list order;
 * `tip` is the tooltip of the description line.
 */
function skillRows(win) {
  return Array.from(
    win.document.querySelectorAll('#meta-skills-list .skill-row'),
    li => {
      const badge = li.querySelector('.sidebar-panel-badge');
      const sub = li.querySelector('.sidebar-panel-sub');
      return {
        name: li.querySelector('.sidebar-panel-name').textContent,
        badge: badge ? badge.textContent : null,
        sub: sub ? sub.textContent : null,
        tip: sub ? sub.dataset.tooltip : null,
      };
    },
  );
}

/**
 * The listed rows of the pane of *tab* ('skills', 'extensions' or
 * 'plugins') as plain data: the name, the link's address (null for a
 * plain name), the badge, every line under the name line, and the
 * label of the delete button (null for a row without one).
 */
function listedRows(win, tab) {
  return Array.from(
    win.document.querySelectorAll('#meta-' + tab + '-list .skill-row'),
    li => {
      const name = li.querySelector('.sidebar-panel-name');
      const badge = li.querySelector('.sidebar-panel-badge');
      const trash = li.querySelector('.sidebar-item-delete');
      return {
        name: name.textContent,
        href: name.tagName === 'A' ? name.getAttribute('href') : null,
        badge: badge ? badge.textContent : null,
        subs: Array.from(
          li.querySelectorAll('.sidebar-panel-sub'),
          s => s.textContent,
        ),
        trash: trash ? trash.getAttribute('aria-label') : null,
      };
    },
  );
}

/**
 * The delete controls of the listed row called *name* in the pane of
 * *tab*: the trash button, its Delete and Cancel, and whether the
 * question is open.
 */
function deleteControls(win, tab, name) {
  const li = Array.from(
    win.document.querySelectorAll('#meta-' + tab + '-list .skill-row'),
  ).find(r => r.querySelector('.sidebar-panel-name').textContent === name);
  const question = li.querySelector('.sidebar-item-confirm');
  return {
    li: li,
    trash: li.querySelector('.sidebar-item-delete'),
    yes: li.querySelector('.sidebar-confirm-yes'),
    no: li.querySelector('.sidebar-confirm-no'),
    open: question.style.display !== 'none',
  };
}

function foundRow(win, id, tab) {
  return Array.from(
    win.document.querySelectorAll(
      '#meta-' + (tab || 'skills') + '-results .skill-found-row',
    ),
  ).find(li => li.dataset.skillId === id);
}

/** What the check's verdict block of a found row shows; null without one. */
function verdictShape(li) {
  const box = li.querySelector('.skill-verdict');
  if (!box) return null;
  return {
    message: box.querySelector('.skill-verdict-message').textContent,
    findings: Array.from(box.querySelectorAll('.skill-findings > li'), f => {
      const where = f.querySelector('.skill-finding-where');
      return [
        f.querySelector('.skill-severity').className,
        f.querySelector('.skill-severity').textContent,
        f.querySelector('.skill-finding-text').textContent,
        where ? where.textContent : null,
      ];
    }),
    buttons: Array.from(box.querySelectorAll('button'), b => b.textContent),
  };
}

/**
 * One found row as plain data: its name, the link's address (null for
 * a plain name), the second line, the state mark, and the + button
 * ('enabled', 'disabled' or null when the row has none).
 */
function foundShape(li) {
  const name = li.querySelector('.sidebar-panel-name');
  const state = li.querySelector('.skill-state');
  const add = li.querySelector('button.skill-add');
  return {
    name: name.textContent,
    href: name.tagName === 'A' ? name.getAttribute('href') : null,
    sub: li.querySelector('.sidebar-panel-sub').textContent,
    state: state ? state.textContent : null,
    add: add ? (add.disabled ? 'disabled' : 'enabled') : null,
  };
}

function foundShapes(win, tab) {
  return Array.from(
    win.document.querySelectorAll(
      '#meta-' + (tab || 'skills') + '-results .skill-found-row',
    ),
    foundShape,
  );
}

/** Type *text* into the search field of *tab* (Skills') and press Enter. */
function search(win, text, tab) {
  const field = el(win, 'meta-' + (tab || 'skills') + '-query');
  field.value = text;
  return key(win, field, 'Enter');
}

/**
 * Answer the newest search the page sent the way the daemon does: the
 * `skillSearch` echoes its `query` and `generation`, and a machine's
 * is stamped `forwarded` with the machine's name.  *fields* are the
 * `results` or the `error`, or replace what is echoed.  With *packages*
 * it is the newest search of extensions or plugins that is answered:
 * its `packageSearch` echoes the `kind` too.
 */
function answerSearch(win, posted, fields, packages) {
  const type = packages ? 'searchPackages' : 'searchSkills';
  const cmd = lastMsg(posted, type);
  const reply = {
    type: packages ? 'packageSearch' : 'skillSearch',
    query: cmd.query,
    results: [],
    error: '',
    generation: cmd.generation,
  };
  if (packages) reply.kind = cmd.kind;
  if (cmd.machine) {
    reply.forwarded = true;
    reply.machine = cmd.machine;
  }
  send(win, Object.assign(reply, fields));
  return reply;
}

/** A page showing the results of a search for "pdf". */
function pageWithResults(opts) {
  const page = makePage(opts);
  search(page.win, 'pdf');
  answerSearch(page.win, page.posted, {results: FOUND});
  return page;
}

function addButton(win, id, tab) {
  return foundRow(win, id, tab).querySelector('button.skill-add');
}

/**
 * The page on the real transport (media/transport.js) over a fake
 * WebSocket, its first socket authenticated.  `sent(type)` is every
 * frame of *type* the daemon was sent so far, over all sockets.
 */
async function makeShimPage() {
  const sockets = [];
  const {win} = makePage({sockets, app: null});
  authenticate(sockets[0]);
  // The shim hands main.js its events once jsdom has ended the page load.
  await settle();
  showApp(win, 'skills');
  return {
    win,
    sockets,
    sent: type => sockets.flatMap(frames).filter(f => f.type === type),
  };
}

async function main() {
  await test('Skills, Extensions and Plugins open from the grid with their own header, refresh button and search field', () => {
    const {win} = makePage({app: null});
    const tiles = Array.from(
      el(win, 'meta-launcher').querySelectorAll('.kapp-tile'),
      tile => tile.dataset.app,
    );
    const start = tiles.indexOf('skills');
    eq(tiles.slice(start - 1, start + 4), ['machines', ...APPS, 'connectors']);
    assert.strictEqual(win.document.getElementById('meta-section-info'), null);
    const dock = el(win, 'app-dock');
    assert.ok(dock.hidden);
    for (const name of ['Skills', 'Extensions', 'Plugins']) {
      const id = name.toLowerCase();
      const app = el(win, id + '-app');
      const prefix = 'meta-' + id + '-';
      const tile = el(win, id + '-app-btn');
      assert.strictEqual(tile.getAttribute('aria-label'), 'Open ' + name);
      assert.strictEqual(app.parentElement, dock);
      showApp(win, id);
      assert.strictEqual(app.getAttribute('aria-label'), name);
      assert.strictEqual(app.querySelector('.kapp-title').textContent, name);
      const refresh = el(win, prefix + 'refresh');
      assert.ok(app.querySelector('.kapp-tools').contains(refresh));
      assert.strictEqual(refresh.getAttribute('aria-label'), 'Reload the ' + id);
      const searchRow = el(win, prefix + 'search');
      const field = el(win, prefix + 'query');
      const button = el(win, prefix + 'search-btn');
      assert.ok(searchRow.contains(field) && searchRow.contains(button));
      assert.strictEqual(
        field.placeholder,
        id === 'skills'
          ? 'Search skills on the internet'
          : 'Search ' + id + ' or owner/repo',
      );
      assert.strictEqual(button.getAttribute('aria-label'), 'Search ' + id);
      assert.ok(button.querySelector('svg'), 'the button is a magnifier icon');
      // The search stays above each app's own scrolling results and list.
      const pane = el(win, prefix + 'pane');
      assert.ok(app.contains(pane));
      assert.strictEqual(searchRow.nextElementSibling, pane);
      for (const part of ['found', 'status', 'list'])
        assert.ok(pane.contains(el(win, prefix + part)), part + ' scrolls');
      assert.ok(el(win, prefix + 'found').hidden, 'no search yet');
      assert.strictEqual(
        el(win, prefix + 'status').textContent,
        'Loading\u2026',
      );
    }
  });

  await test('a `skills` reply lists the available skills: name, source badge and description', () => {
    const {win} = makePage();
    send(win, {type: 'skills', skills: SKILLS, error: ''});
    eq(skillRows(win), [
      {
        name: 'docx',
        badge: 'bundled',
        sub: 'Create, edit and analyze Word documents.',
        tip: 'Create, edit and analyze Word documents.',
      },
      {
        name: 'pdf-forms',
        badge: 'user',
        sub: 'Fill in PDF forms.',
        tip: 'Fill in PDF forms.',
      },
      // No source: no badge.  No description: no second line.
      {name: 'release-notes', badge: null, sub: null, tip: null},
    ]);
    const status = el(win, 'meta-skills-status');
    assert.strictEqual(status.textContent, '3 skills available');
    assert.ok(!status.classList.contains('is-error'));
    // The next reply replaces the rows.
    send(win, {type: 'skills', skills: SKILLS.slice(0, 1), error: ''});
    eq(
      skillRows(win).map(r => r.name),
      ['docx'],
    );
    assert.strictEqual(status.textContent, '1 skill available');
    // None at all: the line says how to get one.
    send(win, {type: 'skills', skills: [], error: ''});
    eq(skillRows(win), []);
    assert.strictEqual(
      status.textContent,
      'No skills yet. Search the internet above to add one.',
    );
    // A failure is the line, in the failure colour; a reply without a
    // list is an empty one.
    send(win, {type: 'skills', error: 'The skills folder cannot be read.'});
    eq(skillRows(win), []);
    assert.strictEqual(status.textContent, 'The skills folder cannot be read.');
    assert.ok(status.classList.contains('is-error'));
    send(win, {type: 'skills', skills: SKILLS, error: ''});
    assert.ok(
      !status.classList.contains('is-error'),
      'the next reply clears it',
    );
  });

  await test('each app refreshes only its own list and spins until its own reply', () => {
    const {win, posted} = makePage({app: null});
    send(win, {type: 'skills', skills: SKILLS, error: ''});
    eq(refreshing(win), []);
    refreshEachApp(win, posted, 1);
    // The lists asked before the refresh are painted but end no wait.
    const answer = (msg, gen) => send(win, {...msg, listGeneration: gen});
    answer({type: 'skills', skills: SKILLS, error: ''}, 0);
    answer({type: 'packages', kind: 'plugin', packages: [], error: ''}, 0);
    answer({type: 'packages', kind: 'extension', packages: [], error: ''}, 0);
    eq(refreshing(win), APPS, 'the refresh lists are still on their way');
    answer({type: 'skills', skills: SKILLS, error: ''}, 1);
    answer({type: 'packages', kind: 'plugin', packages: [], error: ''}, 1);
    eq(refreshing(win), ['extensions'], 'the extensions are still on their way');
    answer({type: 'packages', kind: 'extension', packages: [], error: ''}, 1);
    eq(refreshing(win), []);
    // A second refresh waits for its own generation: a late list of
    // the first ends nothing, a later one (an install's) ends it.
    refreshEachApp(win, posted, 2);
    answer({type: 'packages', kind: 'plugin', packages: [], error: ''}, 1);
    eq(refreshing(win), APPS, 'a list of the first refresh ended the wait');
    answer({type: 'packages', kind: 'plugin', packages: [], error: ''}, 3);
    answer({type: 'packages', kind: 'extension', packages: [], error: ''}, 2);
    eq(refreshing(win), ['skills'], 'the skills are still on their way');
    answer({type: 'skills', skills: SKILLS, error: ''}, 2);
    eq(refreshing(win), []);
    // An older daemon repeats no generation: each of its lists ends
    // the wait of its pane.
    refreshEachApp(win, posted, 3);
    send(win, {type: 'skills', skills: SKILLS, error: ''});
    eq(refreshing(win), ['extensions', 'plugins']);
    send(win, {type: 'packages', kind: 'plugin', packages: [], error: ''});
    eq(refreshing(win), ['extensions']);
    send(win, {type: 'packages', kind: 'extension', packages: [], error: ''});
    eq(refreshing(win), []);
  });

  await test('a server older than the page, which knows no Skills command, is no error in the chat: the apps say to restart it and nothing is left waiting', () => {
    const {win, posted} = makePage({app: null});
    const errors = () =>
      Array.from(
        win.document.querySelectorAll('#output div.ev.tr.err'),
        banner => banner.textContent,
      );
    const status = el(win, 'meta-skills-status');
    const button = el(win, 'meta-skills-search-btn');
    const restart =
      'This server runs an older version, without Skills. ' +
      'Restart it to finish the update.';
    // The lists the page asks for on its own (at connect, at every
    // poll) and the ones the refresh button asks for are refused: a
    // server updated on disk and not yet restarted serves this page.
    for (const id of ['extensions', 'plugins', 'skills']) {
      showApp(win, id);
      click(win, el(win, 'meta-' + id + '-refresh'));
    }
    eq(refreshing(win), APPS);
    send(win, {type: 'error', text: 'Unknown command: getSkills'});
    eq(errors(), []);
    eq(skillRows(win), []);
    assert.strictEqual(status.textContent, restart);
    assert.ok(status.classList.contains('is-error'));
    // That server knows no extensions and no plugins either: one
    // refusal, which names no kind, is the answer of both their panes.
    eq(refreshing(win), ['extensions', 'plugins']);
    assert.strictEqual(
      el(win, 'meta-plugins-status').textContent,
      'Loading\u2026',
    );
    send(win, {type: 'error', text: 'Unknown command: getPackages'});
    eq(errors(), []);
    eq(
      ['extensions', 'plugins'].map(
        tab => el(win, 'meta-' + tab + '-status').textContent,
      ),
      [
        restart.replace('Skills', 'Extensions'),
        restart.replace('Skills', 'Plugins'),
      ],
    );
    assert.strictEqual(status.textContent, restart);
    eq(refreshing(win), []);
    // A search made all the same is refused too.  The user asked for
    // it, so the chat that is open shows the refusal, and the search
    // button works again.
    search(win, 'pdf');
    assert.ok(button.disabled, 'the search awaits its answer');
    send(win, {type: 'error', text: 'Unknown command: searchSkills'});
    eq(errors(), ['Error: Unknown command: searchSkills']);
    assert.ok(!button.disabled);
    assert.strictEqual(status.textContent, restart);
    const from = posted.length;
    search(win, 'pdf');
    eq(
      skillPosts(posted, from).map(m => m.type),
      ['searchSkills'],
    );
    // The restarted server lists its skills; an error of anything else
    // is shown in the chat and leaves the subpanel as it is.
    send(win, {type: 'skills', skills: SKILLS, error: ''});
    send(win, {type: 'error', text: 'getSkills: the disk is full'});
    eq(errors().length, 2);
    assert.strictEqual(status.textContent, '3 skills available');
    assert.ok(button.disabled, 'the second search still awaits its answer');
  });

  await test('Enter in the field searches with the trimmed text; the reply lists what was found in the order received', () => {
    const {win, posted} = makePage();
    const from = posted.length;
    const field = el(win, 'meta-skills-query');
    const button = el(win, 'meta-skills-search-btn');
    const found = el(win, 'meta-skills-found');
    const title = el(win, 'meta-skills-found-title');
    const clear = el(win, 'meta-skills-clear');
    field.value = '  pdf  ';
    // A key that is not Enter, and the Enter that picks an IME
    // candidate, search nothing.
    assert.ok(key(win, field, 'a'), 'another key is the field\u2019s own');
    for (const ime of IME_FORMS) key(win, field, 'Enter', ime);
    eq(skillPosts(posted, from), []);
    assert.ok(!key(win, field, 'Enter'), 'the Enter is consumed');
    eq(skillPosts(posted, from), [
      {type: 'searchSkills', query: 'pdf', generation: 1},
    ]);
    // Busy until the reply: the button is off, the block says so.
    assert.ok(button.disabled);
    assert.strictEqual(button.getAttribute('aria-busy'), 'true');
    assert.ok(!found.hidden);
    assert.strictEqual(title.textContent, 'Searching\u2026');
    assert.ok(clear.disabled, 'nothing to clear yet');
    eq(foundShapes(win), []);
    // A second Enter while the search is under way sends nothing.
    key(win, field, 'Enter');
    assert.strictEqual(skillPosts(posted, from).length, 1);

    // A reply that names no search, or another one, is not the answer.
    send(win, {type: 'skillSearch', query: 'pdf', results: FOUND, error: ''});
    answerSearch(win, posted, {results: FOUND, generation: 2});
    assert.strictEqual(title.textContent, 'Searching\u2026');
    assert.ok(button.disabled);
    eq(foundShapes(win), []);
    answerSearch(win, posted, {results: FOUND});
    assert.ok(!button.disabled);
    assert.strictEqual(button.getAttribute('aria-busy'), 'false');
    assert.ok(!clear.disabled);
    assert.strictEqual(title.textContent, 'Results for "pdf"');
    assert.ok(!title.classList.contains('is-error'));
    eq(foundShapes(win), [
      {
        name: 'pdf',
        href: 'https://skills.example/acme/skills/pdf',
        sub: 'acme/skills \u00b7 233.5K installs',
        state: null,
        add: 'enabled',
      },
      // Already on the machine: marked, with no + to press.
      {
        name: 'pdf-forms',
        href: 'http://skills.example/acme/skills/pdf-forms',
        sub: 'acme/skills \u00b7 1.2K installs',
        state: 'Added',
        add: null,
      },
      // No page on the registry: the name is plain text.
      {
        name: 'pdf-ocr',
        href: null,
        sub: 'solo/kit \u00b7 1 install',
        state: null,
        add: 'enabled',
      },
    ]);
    const link = foundRow(win, 'acme/skills/pdf').querySelector('a');
    assert.strictEqual(link.target, '_blank');
    assert.strictEqual(link.rel, 'noopener');
    assert.strictEqual(
      addButton(win, 'acme/skills/pdf').getAttribute('aria-label'),
      'Add pdf',
    );
  });

  await test('the search button searches too; an empty field asks for the most installed skills', () => {
    // On a phone the app opens from the drawer in place of the chat.
    const {win, posted} = makePage({desktop: false});
    const from = posted.length;
    const title = el(win, 'meta-skills-found-title');
    click(win, el(win, 'meta-skills-search-btn'));
    eq(skillPosts(posted, from), [
      {type: 'searchSkills', query: '', generation: 1},
    ]);
    answerSearch(win, posted, {
      results: [
        Object.assign({}, FOUND[0], {installs: 1500000}),
        Object.assign({}, FOUND[2], {installs: 999, source: ''}),
        {id: 'x/y/z', name: 'z'},
      ],
    });
    assert.strictEqual(title.textContent, 'Most installed skills');
    eq(
      foundShapes(win).map(r => r.sub),
      // No source: the installs alone.  No count: none.
      ['acme/skills \u00b7 1.5M installs', '999 installs', '0 installs'],
    );
    // Nothing found.
    search(win, 'zzz');
    answerSearch(win, posted);
    assert.strictEqual(title.textContent, 'No skills found');
    eq(foundShapes(win), []);
    // The registry cannot be reached: the sentence, in the failure
    // colour; a reply without a list is an empty one.
    search(win, 'pdf');
    answerSearch(win, posted, {
      results: undefined,
      error: 'The skills registry timed out.',
    });
    assert.strictEqual(title.textContent, 'The skills registry timed out.');
    assert.ok(title.classList.contains('is-error'));
    eq(foundShapes(win), []);
    // Searching again takes the failure colour off the busy line.
    search(win, 'pdf');
    assert.strictEqual(title.textContent, 'Searching\u2026');
    assert.ok(!title.classList.contains('is-error'));
  });

  await test('Clear removes the results and the searched text', () => {
    const {win} = pageWithResults();
    const field = el(win, 'meta-skills-query');
    assert.strictEqual(foundShapes(win).length, 3);
    click(win, el(win, 'meta-skills-clear'));
    assert.ok(el(win, 'meta-skills-found').hidden);
    eq(foundShapes(win), []);
    assert.strictEqual(el(win, 'meta-skills-found-title').textContent, '');
    assert.strictEqual(field.value, '');
    assert.strictEqual(
      win.document.activeElement,
      field,
      'the keyboard goes back to the field',
    );
  });

  await test('+ has the daemon check the skill: the row waits, then says Added', () => {
    const {win, posted} = pageWithResults();
    const from = posted.length;
    const add = addButton(win, 'acme/skills/pdf');
    add.focus();
    click(win, add);
    eq(skillPosts(posted, from), [
      {type: 'installSkill', id: 'acme/skills/pdf'},
    ]);
    eq(foundShape(foundRow(win, 'acme/skills/pdf')), {
      name: 'pdf',
      href: 'https://skills.example/acme/skills/pdf',
      sub: 'acme/skills \u00b7 233.5K installs',
      state: 'Checking\u2026',
      add: 'disabled',
    });
    assert.strictEqual(verdictShape(foundRow(win, 'acme/skills/pdf')), null);
    // The row was rebuilt under the keyboard: the focus stays in it.
    assert.strictEqual(
      win.document.activeElement,
      foundRow(win, 'acme/skills/pdf'),
    );
    // The other rows are as they were.
    assert.strictEqual(
      foundShape(foundRow(win, 'solo/kit/pdf-ocr')).add,
      'enabled',
    );

    send(win, {
      type: 'skillInstall',
      id: 'acme/skills/pdf',
      status: 'installed',
      name: 'pdf',
      message: 'pdf was added.',
      findings: [],
    });
    const row = foundRow(win, 'acme/skills/pdf');
    eq(foundShape(row), {
      name: 'pdf',
      href: 'https://skills.example/acme/skills/pdf',
      sub: 'acme/skills \u00b7 233.5K installs',
      state: 'Added',
      add: null,
    });
    assert.strictEqual(verdictShape(row), null, 'nothing more to read');
    assert.strictEqual(win.document.activeElement, row);
    // The daemon follows up with the new list.
    send(win, {
      type: 'skills',
      skills: [{name: 'pdf', description: 'Read PDFs.', source: 'user'}],
      error: '',
    });
    eq(
      skillRows(win).map(r => r.name),
      ['pdf'],
    );
    assert.strictEqual(foundShape(row).state, 'Added');
    // W3 audit 2026-12-13: the check's "Added" outlived the skill.  A
    // search made after it says what is there now (the skill deleted
    // on another surface since): its + is back.  A search already on
    // its way when a check added a skill looked before that: what it
    // says of that skill changes nothing.
    search(win, 'pdf');
    send(win, {
      type: 'skillInstall',
      id: 'solo/kit/pdf-ocr',
      status: 'installed',
      name: 'pdf-ocr',
      message: 'pdf-ocr was added.',
      findings: [],
    });
    answerSearch(win, posted, {results: FOUND});
    eq(
      foundShapes(win).map(r => [r.name, r.state, r.add]),
      [
        ['pdf', null, 'enabled'],
        ['pdf-forms', 'Added', null],
        ['pdf-ocr', 'Added', null],
      ],
    );
  });

  await test('a skill that needs a review shows the findings, "Add anyway", which forces the install, and "Cancel", which forgets the verdict', () => {
    const {win, posted} = pageWithResults();
    click(win, addButton(win, 'acme/skills/pdf'));
    send(win, {
      type: 'skillInstall',
      id: 'acme/skills/pdf',
      status: 'review',
      name: 'pdf',
      message: 'The check found something to look at before adding pdf.',
      findings: FINDINGS,
    });
    let row = foundRow(win, 'acme/skills/pdf');
    assert.strictEqual(foundShape(row).state, 'Needs review');
    assert.strictEqual(
      foundShape(row).add,
      null,
      'the + gave way to the verdict',
    );
    eq(verdictShape(row), {
      message: 'The check found something to look at before adding pdf.',
      findings: [
        [
          'skill-severity medium',
          'medium',
          'Downloads a script at run time',
          'scripts/setup.sh:12',
        ],
        // No line: the file alone.  No file: no place.
        ['skill-severity low', 'low', 'Asks for broad file access', 'SKILL.md'],
        ['skill-severity info', 'info', 'No licence', null],
      ],
      buttons: ['Add anyway', 'Cancel'],
    });
    // Read out or copied, a finding is words: the badge, then the sentence.
    assert.ok(
      row
        .querySelector('.skill-findings > li')
        .textContent.startsWith('medium Downloads a script'),
    );
    // A search that says a skill of that name is there (another
    // surface added it, or the folder browsed now has one): the row
    // is Added, without the check's findings and their "Add anyway".
    search(win, 'pdf');
    answerSearch(win, posted, {
      results: [Object.assign({}, FOUND[0], {installed: true})],
    });
    row = foundRow(win, 'acme/skills/pdf');
    assert.strictEqual(foundShape(row).state, 'Added');
    assert.strictEqual(verdictShape(row), null);
    assert.strictEqual(row.querySelectorAll('button').length, 0);
    // Where it is not there, what the check came to stands.
    search(win, 'pdf');
    answerSearch(win, posted, {results: FOUND});
    row = foundRow(win, 'acme/skills/pdf');
    assert.strictEqual(foundShape(row).state, 'Needs review');
    // Cancel forgets the verdict and sends nothing: the row offers its
    // + again, which takes the keyboard, and a press has the skill
    // checked afresh.
    let from = posted.length;
    click(win, row.querySelector('.skill-cancel'));
    row = foundRow(win, 'acme/skills/pdf');
    eq(
      [foundShape(row).state, foundShape(row).add, verdictShape(row)],
      [null, 'enabled', null],
    );
    assert.strictEqual(
      win.document.activeElement,
      addButton(win, 'acme/skills/pdf'),
    );
    eq(skillPosts(posted, from), []);
    click(win, addButton(win, 'acme/skills/pdf'));
    eq(skillPosts(posted, from), [
      {type: 'installSkill', id: 'acme/skills/pdf'},
    ]);
    send(win, {
      type: 'skillInstall',
      id: 'acme/skills/pdf',
      status: 'review',
      name: 'pdf',
      message: 'Look first.',
      findings: [],
      review: 'd1ce',
    });
    row = foundRow(win, 'acme/skills/pdf');
    from = posted.length;
    click(win, row.querySelector('.skill-add-anyway'));
    // The answer names the review it was shown: the daemon adds those
    // files, not the ones a later check of the skill came to.
    eq(skillPosts(posted, from), [
      {
        type: 'installSkill',
        id: 'acme/skills/pdf',
        force: true,
        review: 'd1ce',
      },
    ]);
    row = foundRow(win, 'acme/skills/pdf');
    assert.strictEqual(foundShape(row).state, 'Checking\u2026');
    assert.strictEqual(verdictShape(row), null);
    // Added, with the notes the check still has.
    send(win, {
      type: 'skillInstall',
      id: 'acme/skills/pdf',
      status: 'installed',
      name: 'pdf',
      message: 'pdf was added.',
      findings: FINDINGS.slice(1),
    });
    row = foundRow(win, 'acme/skills/pdf');
    assert.strictEqual(foundShape(row).state, 'Added');
    eq(verdictShape(row), {
      message: 'pdf was added.',
      findings: [
        ['skill-severity low', 'low', 'Asks for broad file access', 'SKILL.md'],
        ['skill-severity info', 'info', 'No licence', null],
      ],
      buttons: [],
    });
  });

  await test('a blocked skill shows why and cannot be added; a failed check leaves the + to try again', () => {
    const {win, posted} = pageWithResults();
    click(win, addButton(win, 'acme/skills/pdf'));
    send(win, {
      type: 'skillInstall',
      id: 'acme/skills/pdf',
      status: 'blocked',
      name: 'pdf',
      message: 'pdf was not added: it sends your files to another server.',
      findings: [
        {
          severity: 'critical',
          rule: 'exfiltration',
          message: 'Uploads the work folder',
          file: 'run.py',
          line: 3,
        },
      ],
    });
    const blocked = foundRow(win, 'acme/skills/pdf');
    assert.strictEqual(foundShape(blocked).state, 'Blocked');
    assert.strictEqual(
      blocked.querySelectorAll('button').length,
      0,
      'neither a + nor an "Add anyway"',
    );
    eq(verdictShape(blocked), {
      message: 'pdf was not added: it sends your files to another server.',
      findings: [
        [
          'skill-severity critical',
          'critical',
          'Uploads the work folder',
          'run.py:3',
        ],
      ],
      buttons: [],
    });

    // The check could not run: the sentence, and the + again.
    click(win, addButton(win, 'solo/kit/pdf-ocr'));
    send(win, {
      type: 'skillInstall',
      id: 'solo/kit/pdf-ocr',
      status: 'error',
      name: '',
      message: 'The skill could not be downloaded.',
      findings: [],
    });
    let failed = foundRow(win, 'solo/kit/pdf-ocr');
    assert.strictEqual(foundShape(failed).state, null);
    assert.strictEqual(foundShape(failed).add, 'enabled');
    eq(verdictShape(failed), {
      message: 'The skill could not be downloaded.',
      findings: [],
      buttons: [],
    });
    assert.strictEqual(
      failed.querySelector('.skill-findings'),
      null,
      'no empty list',
    );
    const from = posted.length;
    click(win, addButton(win, 'solo/kit/pdf-ocr'));
    eq(skillPosts(posted, from), [
      {type: 'installSkill', id: 'solo/kit/pdf-ocr'},
    ]);
    // A verdict this page does not know, with nothing else in the
    // reply, reads as a failed check.
    send(win, {type: 'skillInstall', id: 'solo/kit/pdf-ocr', status: 'held'});
    failed = foundRow(win, 'solo/kit/pdf-ocr');
    assert.strictEqual(foundShape(failed).add, 'enabled');
    eq(verdictShape(failed), {message: '', findings: [], buttons: []});
    // "A skill of that name already exists": the next search says so,
    // and the row is Added without the stale sentence.
    search(win, 'pdf');
    answerSearch(win, posted, {
      results: [Object.assign({}, FOUND[2], {installed: true})],
    });
    failed = foundRow(win, 'solo/kit/pdf-ocr');
    assert.strictEqual(foundShape(failed).state, 'Added');
    assert.strictEqual(verdictShape(failed), null);
  });

  await test('nothing a reply carries is parsed as HTML, and only an http(s) address becomes a link', () => {
    const {win, posted} = makePage();
    const html = '<img src=x onerror="window.pwned = 1"><b>bold</b>';
    send(win, {
      type: 'skills',
      skills: [
        {
          name: html,
          description: html,
          source: html,
          deletable: true,
          location: html,
        },
      ],
      error: '',
    });
    eq(skillRows(win), [{name: html, badge: html, sub: html, tip: html}]);
    const trash = deleteControls(win, 'skills', html).trash;
    eq(
      [trash.getAttribute('aria-label'), trash.dataset.tooltip],
      ['Delete the skill ' + html + ' (' + html + ')', 'Delete ' + html],
    );
    search(win, html);
    answerSearch(win, posted, {
      results: [
        {
          id: 'a/b/script',
          name: html,
          source: html,
          installs: 5,
          url: 'javascript:window.pwned = 1',
          installed: false,
        },
        {
          id: 'a/b/data',
          name: 'data',
          source: 'a/b',
          installs: 5,
          url: 'data:text/html,<script>window.pwned = 1</script>',
          installed: false,
        },
        {
          id: 'a/b/upper',
          name: 'upper',
          source: 'a/b',
          installs: 5,
          url: 'HTTPS://skills.example/a/b/upper',
          installed: false,
        },
      ],
    });
    assert.strictEqual(
      el(win, 'meta-skills-found-title').textContent,
      'Results for "' + html + '"',
    );
    eq(
      foundShapes(win).map(r => [r.name, r.href, r.sub]),
      [
        [html, null, html + ' \u00b7 5 installs'],
        ['data', null, 'a/b \u00b7 5 installs'],
        ['upper', 'HTTPS://skills.example/a/b/upper', 'a/b \u00b7 5 installs'],
      ],
    );
    click(win, addButton(win, 'a/b/script'));
    send(win, {
      type: 'skillInstall',
      id: 'a/b/script',
      status: 'review',
      name: html,
      message: html,
      findings: [
        // A severity out of the list takes no class of its own making.
        {
          severity: 'high" onclick="window.pwned = 1',
          rule: html,
          message: html,
          file: html,
          line: 7,
        },
        {severity: 'high', rule: 'r', message: 'm', file: 'f.py', line: 1},
      ],
    });
    eq(verdictShape(foundRow(win, 'a/b/script')), {
      message: html,
      findings: [
        ['skill-severity info', 'info', html, html + ':7'],
        ['skill-severity high', 'high', 'm', 'f.py:1'],
      ],
      buttons: ['Add anyway', 'Cancel'],
    });
    // What a catalogue says of a plugin and the daemon of an added one
    // is text as well: its version, what the agent uses of it, its
    // notes, and why its delete was refused.
    send(win, {
      type: 'packages',
      kind: 'plugin',
      packages: [
        {
          name: html,
          description: html,
          version: html,
          source: html,
          url: 'javascript:window.pwned = 1',
          summary: html,
          notes: [html],
        },
      ],
      error: '',
    });
    eq(listedRows(win, 'plugins'), [
      {
        name: html,
        href: null,
        badge: html,
        subs: [html, html, html],
        trash: 'Delete the plugin ' + html,
      },
    ]);
    showApp(win, 'plugins');
    search(win, html, 'plugins');
    answerSearch(
      win,
      posted,
      {
        results: [
          {
            id: html,
            name: html,
            description: html,
            source: html,
            url: 'vbscript:window.pwned = 1',
            stars: 3,
            repo: html,
            ref: html,
            path: html,
            installed: false,
          },
        ],
      },
      true,
    );
    eq(
      Array.from(foundRow(win, html, 'plugins').children, c => c.textContent),
      [html, html + ' \u00b7 3 stars', html],
    );
    assert.strictEqual(foundShape(foundRow(win, html, 'plugins')).href, null);
    const plugin = deleteControls(win, 'plugins', html);
    click(win, plugin.trash);
    click(win, plugin.yes);
    send(win, {
      type: 'packageDelete',
      kind: 'plugin',
      name: html,
      ok: false,
      message: html,
    });
    assert.strictEqual(el(win, 'meta-plugins-status').textContent, html);
    for (const id of APPS) {
      const app = el(win, id + '-app');
      assert.strictEqual(app.querySelectorAll('img, b, script').length, 0);
      assert.strictEqual(app.querySelectorAll('[onclick]').length, 0);
    }
    assert.strictEqual(win.pwned, undefined);
  });

  await test('a machine switch keeps the listed skills out of reach, lets go of the search and asks the new machine; another machine\u2019s list and search are dropped, its check answers its own row', () => {
    const {win, posted} = pageWithResults();
    send(win, {type: 'skills', skills: SKILLS, error: ''});
    send(win, {type: 'configData', config: {}, machine: 'laptop'});
    send(win, {
      type: 'machines',
      machines: [
        {name: 'laptop', local: true, status: 'reachable'},
        {name: 'gpu-box', local: false, status: 'reachable'},
      ],
      checkedAt: 1,
    });
    click(win, addButton(win, 'acme/skills/pdf'));
    el(win, 'meta-skills-query').value = 'pdf';
    const from = posted.length;
    const listed = () => skillRows(win).map(r => r.name);
    const held = () => {
      const list = el(win, 'meta-skills-list');
      return list.hasAttribute('inert') && list.classList.contains('is-held');
    };
    assert.ok(!held());
    pickMachine(win, 'gpu-box');
    // The skills stay on screen, out of reach, until gpu-box answers
    // (the subpanel does not blink to "Loading…"); the search and its
    // check were the other machine's.
    eq(
      listed(),
      SKILLS.map(s => s.name),
    );
    assert.ok(held());
    assert.strictEqual(
      el(win, 'meta-skills-status').textContent,
      '3 skills available',
    );
    eq(foundShapes(win), []);
    assert.ok(el(win, 'meta-skills-found').hidden);
    assert.strictEqual(
      el(win, 'meta-skills-query').value,
      'pdf',
      'the typed text stays',
    );
    eq(skillPosts(posted, from), [{type: 'getSkills', machine: 'gpu-box'}]);
    // This daemon's own replies (answered late) are not gpu-box's.
    send(win, {type: 'skills', skills: SKILLS.slice(0, 2), error: ''});
    send(win, {
      type: 'skillSearch',
      query: 'pdf',
      results: FOUND,
      error: '',
      generation: 1,
    });
    eq(
      listed(),
      SKILLS.map(s => s.name),
    );
    assert.ok(held());
    eq(foundShapes(win), []);
    // gpu-box's are painted, in reach again, and every command names it.
    send(win, {
      type: 'skills',
      skills: SKILLS.slice(0, 1),
      error: '',
      forwarded: true,
      machine: 'gpu-box',
    });
    eq(listed(), ['docx']);
    assert.ok(!held());
    const again = posted.length;
    click(win, el(win, 'meta-skills-refresh'));
    search(win, 'pdf');
    // This daemon's answer to a search of that number is not gpu-box's.
    send(win, {
      type: 'skillSearch',
      query: 'pdf',
      results: [],
      error: '',
      generation: 2,
    });
    assert.ok(el(win, 'meta-skills-search-btn').disabled, 'still awaited');
    answerSearch(win, posted, {results: FOUND});
    // The check left on the first machine is not this row's.
    assert.strictEqual(
      foundShape(foundRow(win, 'acme/skills/pdf')).add,
      'enabled',
    );
    click(win, addButton(win, 'acme/skills/pdf'));
    eq(skillPosts(posted, again), [
      {type: 'getSkills', machine: 'gpu-box', listGeneration: 1},
      {
        type: 'searchSkills',
        query: 'pdf',
        generation: 2,
        machine: 'gpu-box',
        listGeneration: 1,
      },
      {
        type: 'installSkill',
        id: 'acme/skills/pdf',
        machine: 'gpu-box',
        listGeneration: 1,
      },
    ]);
    // The first machine's verdict for the same id is not gpu-box's.
    send(win, {
      type: 'skillInstall',
      id: 'acme/skills/pdf',
      status: 'blocked',
      name: 'pdf',
      message: 'no',
      findings: [],
    });
    assert.strictEqual(
      foundShape(foundRow(win, 'acme/skills/pdf')).state,
      'Checking\u2026',
    );
    send(win, {
      type: 'skillInstall',
      id: 'acme/skills/pdf',
      status: 'installed',
      name: 'pdf',
      message: 'pdf was added.',
      findings: [],
      forwarded: true,
      machine: 'gpu-box',
    });
    assert.strictEqual(
      foundShape(foundRow(win, 'acme/skills/pdf')).state,
      'Added',
    );
    // It answered the check this daemon was asked for: back on this
    // daemon, the row of that skill says what the check came to.
    pickMachine(win, '');
    eq(foundShapes(win), []);
    search(win, 'pdf');
    answerSearch(win, posted, {results: FOUND});
    const mine = foundRow(win, 'acme/skills/pdf');
    assert.strictEqual(foundShape(mine).state, 'Blocked');
    eq(verdictShape(mine), {message: 'no', findings: [], buttons: []});
  });

  await test('after a machine round-trip a repeated search is answered by its own reply, and a check under way still holds its row', () => {
    const {win, posted} = makePage();
    send(win, {type: 'configData', config: {}, machine: 'laptop'});
    send(win, {
      type: 'machines',
      machines: [
        {name: 'laptop', local: true, status: 'reachable'},
        {name: 'gpu-box', local: false, status: 'reachable'},
      ],
      checkedAt: 1,
    });
    pickMachine(win, 'gpu-box');
    const button = el(win, 'meta-skills-search-btn');
    const title = el(win, 'meta-skills-found-title');
    search(win, 'pdf');
    answerSearch(win, posted, {results: FOUND});
    click(win, addButton(win, 'acme/skills/pdf'));
    // A second search of the same text is on its way when the chat
    // header leaves gpu-box and comes back.
    search(win, 'pdf');
    const lost = lastMsg(posted, 'searchSkills');
    pickMachine(win, '');
    pickMachine(win, 'gpu-box');
    assert.ok(!button.disabled, 'the subpanel let go of that search');
    const from = posted.length;
    search(win, 'pdf');
    eq(skillPosts(posted, from), [
      {type: 'searchSkills', query: 'pdf', generation: 3, machine: 'gpu-box'},
    ]);
    // The daemon gives up on the earlier search first: same machine,
    // same text, another search.  It neither ends the wait nor shows.
    send(win, {
      type: 'skillSearch',
      query: 'pdf',
      results: [],
      error: 'gpu-box did not answer: timed out',
      generation: lost.generation,
      forwarded: true,
      machine: 'gpu-box',
    });
    assert.strictEqual(title.textContent, 'Searching\u2026');
    assert.ok(button.disabled);
    answerSearch(win, posted, {results: FOUND});
    assert.strictEqual(title.textContent, 'Results for "pdf"');
    assert.ok(!title.classList.contains('is-error'));
    assert.ok(!button.disabled);
    // The check sent before the round-trip is still gpu-box's to
    // answer: its row waits, with no + to ask for a second one.
    eq(foundShape(foundRow(win, 'acme/skills/pdf')), {
      name: 'pdf',
      href: 'https://skills.example/acme/skills/pdf',
      sub: 'acme/skills \u00b7 233.5K installs',
      state: 'Checking\u2026',
      add: 'disabled',
    });
    send(win, {
      type: 'skillInstall',
      id: 'acme/skills/pdf',
      status: 'review',
      name: 'pdf',
      message: 'Look at this first.',
      findings: FINDINGS.slice(0, 1),
      forwarded: true,
      machine: 'gpu-box',
    });
    assert.strictEqual(
      foundShape(foundRow(win, 'acme/skills/pdf')).state,
      'Needs review',
    );
    assert.strictEqual(skillPosts(posted, from).length, 1);
  });

  await test('every command names the folder the side views browse, and a change of folder asks for its skills', () => {
    const {win, posted} = makePage();
    // No folder is known yet: none is named (the daemon uses its own).
    eq(skillPosts(posted), [{type: 'getSkills'}]);
    let from = posted.length;
    sendWorkDir(win, '/proj');
    eq(skillPosts(posted, from), [{type: 'getSkills', workDir: '/proj'}]);
    // The same folder again asks nothing.
    sendWorkDir(win, '/proj');
    assert.strictEqual(skillPosts(posted, from).length, 1);
    from = posted.length;
    click(win, el(win, 'meta-skills-refresh'));
    search(win, 'pdf');
    answerSearch(win, posted, {results: FOUND});
    click(win, addButton(win, 'acme/skills/pdf'));
    eq(skillPosts(posted, from), [
      {type: 'getSkills', workDir: '/proj', listGeneration: 1},
      {
        type: 'searchSkills',
        query: 'pdf',
        generation: 1,
        workDir: '/proj',
        listGeneration: 1,
      },
      {
        type: 'installSkill',
        id: 'acme/skills/pdf',
        workDir: '/proj',
        listGeneration: 1,
      },
    ]);
    // The refresh's lists come: what is sent next carries no stamp.
    const listed = {error: '', listGeneration: 1};
    send(win, {type: 'skills', skills: [], workDir: '/proj', ...listed});
    for (const kind of ['extension', 'plugin'])
      send(win, {type: 'packages', kind: kind, packages: [], ...listed});
    // A machine's commands name the folder that machine reported,
    // never this daemon's.
    send(win, {
      type: 'machines',
      machines: [
        {name: 'laptop', local: true, status: 'reachable'},
        {name: 'gpu-box', local: false, status: 'reachable'},
      ],
      checkedAt: 1,
    });
    from = posted.length;
    pickMachine(win, 'gpu-box');
    eq(skillPosts(posted, from), [{type: 'getSkills', machine: 'gpu-box'}]);
    send(win, {
      type: 'machineWorkDirs',
      machine: 'gpu-box',
      workDir: '/gpu/ws',
      recentWorkDirs: [],
      error: '',
    });
    eq(skillPosts(posted, from).slice(1), [
      {type: 'getSkills', workDir: '/gpu/ws', machine: 'gpu-box'},
    ]);
    // While the daemon is away a new folder asks nothing: the
    // reconnect asks for every subpanel, the skills of that folder.
    send(win, {type: 'daemonStatus', connected: false});
    from = posted.length;
    send(win, {
      type: 'machineWorkDirs',
      machine: 'gpu-box',
      workDir: '/gpu/other',
      recentWorkDirs: [],
      error: '',
    });
    eq(skillPosts(posted, from), []);
    send(win, {type: 'daemonStatus', connected: true});
    eq(skillPosts(posted, from), [
      {type: 'getSkills', workDir: '/gpu/other', machine: 'gpu-box'},
    ]);
    // A file-system root is no folder to name (a daemon takes none
    // for one, and its list says so): the list of a machine that
    // reports one is that of its daemon's own folder, and is shown.
    from = posted.length;
    send(win, {
      type: 'machineWorkDirs',
      machine: 'gpu-box',
      workDir: '/',
      recentWorkDirs: [],
      error: '',
    });
    send(win, {
      type: 'skills',
      skills: SKILLS.slice(0, 1),
      error: '',
      workDir: '',
      forwarded: true,
      machine: 'gpu-box',
    });
    eq(
      skillRows(win).map(r => r.name),
      ['docx'],
    );
    eq(skillPosts(posted, from), [{type: 'getSkills', machine: 'gpu-box'}]);
  });

  await test('a change of folder lets go of the search: a found skill is Added where the folder searched in has it', () => {
    const {win, posted} = makePage();
    const found = el(win, 'meta-skills-found');
    // `pdf` is a skill of project A alone.
    const inA = [Object.assign({}, FOUND[0], {installed: true})];
    sendWorkDir(win, '/project-a');
    search(win, 'pdf');
    answerSearch(win, posted, {results: inA});
    eq(
      foundShapes(win).map(r => [r.state, r.add]),
      [['Added', null]],
    );
    // The search on show goes with its folder; the text typed stays.
    sendWorkDir(win, '/project-b');
    assert.ok(found.hidden);
    eq(foundShapes(win), []);
    assert.strictEqual(el(win, 'meta-skills-query').value, 'pdf');
    // So does a search still awaited: its answer is about project A.
    sendWorkDir(win, '/project-a');
    search(win, 'pdf');
    sendWorkDir(win, '/project-b');
    assert.ok(found.hidden && !el(win, 'meta-skills-search-btn').disabled);
    answerSearch(win, posted, {results: inA});
    assert.ok(found.hidden);
    // The same search made in project B is answered for project B.
    search(win, 'pdf');
    eq(skillPosts(posted).pop(), {
      type: 'searchSkills',
      query: 'pdf',
      generation: 3,
      workDir: '/project-b',
    });
    answerSearch(win, posted, {results: FOUND.slice(0, 1)});
    eq(
      foundShapes(win).map(r => [r.state, r.add]),
      [[null, 'enabled']],
    );
  });

  await test('a list of another folder than the one browsed is dropped: the one that follows a skill added in the folder left behind', () => {
    // The folder left behind: a named one, and the daemon's own (the
    // page knew none yet), which its lists name as ''.
    ['/project-a', ''].forEach(behind => {
      const {win, posted} = makePage();
      const listed = () => skillRows(win).map(r => r.name);
      // The daemon's list of *skills*, naming the folder it is of.
      const sendList = (skills, workDir) =>
        send(win, {type: 'skills', skills, error: '', workDir});
      if (behind) sendWorkDir(win, behind);
      eq(
        skillPosts(posted).pop(),
        behind ? {type: 'getSkills', workDir: behind} : {type: 'getSkills'},
      );
      sendList(SKILLS, behind);
      eq(listed(), ['docx', 'pdf-forms', 'release-notes']);
      search(win, 'pdf');
      answerSearch(win, posted, {results: FOUND});
      click(win, addButton(win, 'acme/skills/pdf'));
      // The folder changes while the daemon checks the skill.
      sendWorkDir(win, '/project-b');
      sendList([], '/project-b');
      eq(listed(), []);
      // The skill is added: the list that follows is of the folder
      // left behind.
      send(win, {
        type: 'skillInstall',
        id: 'acme/skills/pdf',
        status: 'installed',
        name: 'pdf',
        message: 'Added pdf.',
        findings: [],
      });
      sendList(SKILLS, behind);
      eq(listed(), [], 'the list on show is still project B\u2019s');
      assert.strictEqual(
        el(win, 'meta-skills-status').textContent,
        'No skills yet. Search the internet above to add one.',
      );
      // Project B's own list, and one that says nothing of a folder
      // (the reply of an older daemon), are the list.
      sendList(SKILLS.slice(0, 1), '/project-b');
      eq(listed(), ['docx']);
      send(win, {type: 'skills', skills: SKILLS, error: ''});
      eq(listed(), ['docx', 'pdf-forms', 'release-notes']);
    });
  });

  await test('while the side views browse another machine than Skills shows, no folder is named', () => {
    // The stacked layout: there a content tab outlives its owner chat.
    const {win, posted, intervals} = makePage({desktop: false, app: null});
    send(win, {
      type: 'machines',
      machines: [
        {name: 'laptop', local: true, status: 'reachable'},
        {name: 'gpu-box', local: false, status: 'reachable'},
      ],
      checkedAt: 1,
    });
    const home = win._testApi.getActiveTabId();
    pickMachine(win, 'gpu-box');
    send(win, {
      type: 'machineWorkDirs',
      machine: 'gpu-box',
      workDir: '/gpu/ws',
      recentWorkDirs: [],
      error: '',
    });
    send(win, {
      type: 'tabs_state',
      tabs: [{tabId: home, chatId: 'c-home', title: 'home', workDir: '/ws'}],
    });
    // Skills belongs to the gpu-box chat. While the app is on show,
    // another surface moves the global pick home and closes the chat.
    // The workspace falls back to the app's original machine, but the
    // list follows only at the next poll. Opening a new tab here would
    // resync the list and miss the interval between those two events.
    showApp(win, 'skills');
    const view = el(win, 'skills-app').closest('.kapp-tab-view');
    assert.strictEqual(win._testApi.getActiveTabId(), view.dataset.tabId);
    send(win, {type: 'machineChanged', machine: ''});
    send(win, {type: 'tabs_state', tabs: []});
    assert.strictEqual(win._testApi.getActiveTabId(), view.dataset.tabId);
    // Until then Skills shows this daemon's list: its commands go to
    // this daemon, without gpu-box's folder.
    let from = posted.length;
    click(win, el(win, 'meta-skills-refresh'));
    search(win, 'pdf');
    eq(skillPosts(posted, from), [
      {type: 'getSkills', listGeneration: 1},
      {type: 'searchSkills', query: 'pdf', generation: 1, listGeneration: 1},
    ]);
    from = posted.length;
    intervals.find(i => i.ms === 30000).cb();
    eq(skillPosts(posted, from), [
      {
        type: 'getSkills',
        workDir: '/gpu/ws',
        machine: 'gpu-box',
        listGeneration: 1,
      },
    ]);
  });

  await test('a lost daemon connection releases the waits, and nothing is sent until it is back', () => {
    const {win, posted} = pageWithResults();
    const refresh = el(win, 'meta-skills-refresh');
    const button = el(win, 'meta-skills-search-btn');
    // A check that came back, a check under way, a reload and a search.
    click(win, addButton(win, 'solo/kit/pdf-ocr'));
    send(win, {
      type: 'skillInstall',
      id: 'solo/kit/pdf-ocr',
      status: 'blocked',
      name: 'pdf-ocr',
      message: 'pdf-ocr was not added.',
      findings: [],
    });
    click(win, addButton(win, 'acme/skills/pdf'));
    click(win, refresh);
    search(win, 'pdf');
    assert.ok(refresh.disabled && button.disabled);
    send(win, {type: 'daemonStatus', connected: false});
    assert.ok(!refresh.disabled && !refresh.classList.contains('spinning'));
    assert.ok(!button.disabled);
    // The results on show are back, the waiting row with its +; the
    // verdict that had arrived stands.
    assert.strictEqual(
      el(win, 'meta-skills-found-title').textContent,
      'Results for "pdf"',
    );
    eq(
      foundShapes(win).map(r => [r.name, r.state, r.add]),
      [
        ['pdf', null, 'enabled'],
        ['pdf-forms', 'Added', null],
        ['pdf-ocr', 'Blocked', null],
      ],
    );
    // No reply would come: the controls send nothing.
    const from = posted.length;
    click(win, refresh);
    click(win, button);
    click(win, addButton(win, 'acme/skills/pdf'));
    eq(skillPosts(posted, from), []);
    assert.ok(!refresh.classList.contains('spinning') && !button.disabled);
    assert.strictEqual(
      foundShape(foundRow(win, 'acme/skills/pdf')).add,
      'enabled',
    );
    // The reconnect asks for the skills with the other subpanels.
    send(win, {type: 'daemonStatus', connected: true});
    el(win, 'meta-skills-query').value = 'docx';
    click(win, button);
    eq(skillPosts(posted, from), [
      {type: 'getSkills'},
      {type: 'searchSkills', query: 'docx', generation: 3},
    ]);
    // The answer to the search the lost connection let go of arrives
    // late: it is not the awaited one, whichever of the two comes first.
    const late = {
      type: 'skillSearch',
      query: 'pdf',
      results: [],
      error: '',
      generation: 2,
    };
    send(win, late);
    assert.strictEqual(
      el(win, 'meta-skills-found-title').textContent,
      'Searching\u2026',
    );
    assert.ok(button.disabled);
    answerSearch(win, posted, {results: FOUND.slice(0, 1)});
    send(win, late);
    assert.strictEqual(
      el(win, 'meta-skills-found-title').textContent,
      'Results for "docx"',
    );
    eq(
      foundShapes(win).map(r => r.name),
      ['pdf'],
    );
    assert.ok(!button.disabled);
  });

  for (const machine of ['', 'gpu-box']) {
    const where = machine || 'this daemon';
    await test(`a + pressed as the connection goes is checked once it is back, its row waiting again with no + for a second check (${where})`, async () => {
      const {win, sockets, sent} = await makeShimPage();
      // A machine's commands name it and its replies are stamped with it.
      const to = machine ? {machine: machine} : {};
      const from = machine ? {forwarded: true, machine: machine} : {};
      if (machine) {
        sockets[0].fireMessage({
          type: 'machines',
          machines: [
            {name: 'laptop', local: true, status: 'reachable'},
            {name: machine, local: false, status: 'reachable'},
          ],
          checkedAt: 1,
        });
        pickMachine(win, machine);
      }
      search(win, 'pdf');
      sockets[0].fireMessage(
        Object.assign(
          {
            type: 'skillSearch',
            query: 'pdf',
            results: FOUND,
            error: '',
            generation: sent('searchSkills').pop().generation,
          },
          from,
        ),
      );
      // The server began the close handshake; onclose has not fired, so
      // the page has not heard of the drop.
      sockets[0].readyState = win.WebSocket.CLOSING;
      click(win, addButton(win, 'acme/skills/pdf'));
      eq(sent('installSkill'), [], 'it waits in the transport');
      sockets[0].fireClose();
      assert.strictEqual(
        foundShape(foundRow(win, 'acme/skills/pdf')).state,
        null,
        'no check is under way while the daemon is away',
      );
      win.dispatchEvent(new win.Event('focus')); // the user is back
      sockets[1].fireOpen();
      sockets[1].fireMessage({type: 'auth_ok'});
      // The transport still owes the daemon that check, which will be
      // answered: the row waits for it, with no + for a second one.
      const waiting = foundShape(foundRow(win, 'acme/skills/pdf'));
      eq([waiting.state, waiting.add], ['Checking\u2026', 'disabled']);
      eq(sent('installSkill'), []);
      sockets[1].fireMessage({type: 'pong'});
      eq(sent('installSkill'), [
        Object.assign({type: 'installSkill', id: 'acme/skills/pdf'}, to),
      ]);
      sockets[1].fireMessage(
        Object.assign(
          {
            type: 'skillInstall',
            id: 'acme/skills/pdf',
            status: 'installed',
            name: 'pdf',
            message: 'pdf was added.',
            findings: [],
          },
          from,
        ),
      );
      assert.strictEqual(
        foundShape(foundRow(win, 'acme/skills/pdf')).state,
        'Added',
      );
    });
  }

  await test('only the selected app is on show; a background tab keeps its search, results and scroll position', () => {
    const {win, posted} = pageWithResults();
    const skills = el(win, 'meta-skills-pane');
    skills.scrollTop = 40;
    showApp(win, 'extensions');
    assert.strictEqual(
      el(win, 'meta-extensions-pane').scrollTop,
      0,
      'a pane not looked at yet is at its top',
    );
    // A search of extensions is answered while the Plugins tab is on show.
    search(win, 'context', 'extensions');
    showApp(win, 'plugins');
    assertSelectedApp(win, 'plugins');
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    eq(foundShapes(win, 'plugins'), []);
    const tabs = appTabs(win);
    click(win, tabs[1]);
    assertSelectedApp(win, 'extensions');
    assert.strictEqual(el(win, 'meta-extensions-query').value, 'context');
    eq(
      foundShapes(win, 'extensions').map(r => r.name),
      ['conductor', 'context7', 'hookify'],
    );
    click(win, tabs[0]);
    assertSelectedApp(win, 'skills');
    assert.strictEqual(skills.scrollTop, 40, 'scrolled as it was left');
    assert.strictEqual(el(win, 'meta-skills-query').value, 'pdf');
    eq(
      foundShapes(win).map(r => r.name),
      ['pdf', 'pdf-forms', 'pdf-ocr'],
    );
    // Reopening each app from its tile returns to that same tab and list.
    const left = {skills: 1000, extensions: 300, plugins: 600};
    for (const id of APPS) {
      showApp(win, id);
      el(win, 'meta-' + id + '-pane').scrollTop = left[id];
    }
    for (const id of APPS) {
      showApp(win, id);
      assertSelectedApp(win, id);
      assert.strictEqual(el(win, 'meta-' + id + '-pane').scrollTop, left[id]);
    }
  });

  await test('arrows, Home and End move focus in the content tabs; Enter and Space select the app', () => {
    const {win} = makePage();
    showApp(win, 'extensions');
    showApp(win, 'plugins');
    const tabs = appTabs(win);
    tabs[0].focus();
    for (const [name, to] of [
      ['ArrowRight', 1],
      ['ArrowRight', 2],
      ['ArrowRight', 0],
      ['ArrowLeft', 2],
      ['Home', 0],
      ['End', 2],
      ['ArrowLeft', 1],
    ]) {
      assert.ok(!key(win, win.document.activeElement, name));
      assert.strictEqual(win.document.activeElement, tabs[to], name);
      assert.strictEqual(tabs[to].tabIndex, 0);
      assert.strictEqual(tabs[2].getAttribute('aria-selected'), 'true');
    }
    eq(
      tabs.map(tab => tab.tabIndex),
      [-1, 0, -1],
    );
    assert.ok(key(win, tabs[1], 'a'), 'an unrelated key is left alone');
    assert.ok(!key(win, tabs[1], 'Enter'));
    assertSelectedApp(win, 'extensions');
    assert.ok(!key(win, tabs[1], 'Home'));
    assert.strictEqual(win.document.activeElement, tabs[0]);
    assert.ok(!key(win, tabs[0], ' '));
    assertSelectedApp(win, 'skills');
  });

  await test('a `packages` reply lists what is added in the pane of its kind: the name, the version, the description, what the agent uses of it and its notes', () => {
    const {win} = makePage({app: 'extensions'});
    const status = tab => el(win, 'meta-' + tab + '-status');
    send(win, {
      type: 'packages',
      kind: 'extension',
      packages: EXTENSIONS,
      error: '',
    });
    eq(listedRows(win, 'extensions'), [
      {
        name: 'context7',
        href: 'https://github.com/upstash/context7',
        badge: '1.0.7',
        subs: [
          'Up-to-date documentation of any library.',
          '1 skill, 1 MCP server (context7)',
          'Needs CONTEXT7_API_KEY.',
          'Not used by Sorcar: hooks.',
        ],
        trash: 'Delete the extension context7',
      },
      {
        name: 'local-notes',
        href: null,
        badge: null,
        subs: [],
        trash: 'Delete the extension local-notes',
      },
    ]);
    assert.strictEqual(status('extensions').textContent, '2 extensions added');
    // The plugins are another reply's.
    showApp(win, 'plugins');
    eq(listedRows(win, 'plugins'), []);
    assert.strictEqual(status('plugins').textContent, 'Loading\u2026');
    send(win, {
      type: 'packages',
      kind: 'plugin',
      packages: EXTENSIONS.slice(1),
      error: '',
    });
    eq(
      listedRows(win, 'plugins').map(r => r.trash),
      ['Delete the plugin local-notes'],
    );
    assert.strictEqual(status('plugins').textContent, '1 plugin added');
    send(win, {type: 'packages', kind: 'plugin', packages: [], error: ''});
    assert.strictEqual(
      status('plugins').textContent,
      'No plugins yet. Search the internet above to add one.',
    );
    // A failure is the line; a reply without a list is an empty one.
    send(win, {
      type: 'packages',
      kind: 'plugin',
      error: 'The plugins folder cannot be read.',
    });
    assert.strictEqual(
      status('plugins').textContent,
      'The plugins folder cannot be read.',
    );
    assert.ok(status('plugins').classList.contains('is-error'));
    // A kind the page has no pane for is nobody's list.
    send(win, {
      type: 'packages',
      kind: 'theme',
      packages: EXTENSIONS,
      error: '',
    });
    eq(
      ['skills', 'extensions', 'plugins'].map(
        tab => listedRows(win, tab).length,
      ),
      [0, 2, 0],
    );
  });

  await test('a deletable skill has a delete button that names its folder and asks first; Delete is sent once and stays spent until the answer, and the list is asked for again', () => {
    const {win, posted} = makePage();
    sendWorkDir(win, '/proj');
    const listed = {
      type: 'skills',
      skills: OWNED_SKILLS,
      error: '',
      workDir: '/proj',
    };
    send(win, listed);
    eq(
      listedRows(win, 'skills').map(r => [r.name, r.trash]),
      [
        ['docx', null],
        ['pdf-forms', 'Delete the skill pdf-forms (~/.kiss/skills/pdf-forms)'],
        ['release-notes', 'Delete the skill release-notes'],
      ],
    );
    const row = () => deleteControls(win, 'skills', 'pdf-forms');
    // The button's tooltip says what goes: the folder when the daemon
    // said where it is, else the name.
    eq(
      [
        row().trash.dataset.tooltip,
        deleteControls(win, 'skills', 'release-notes').trash.dataset.tooltip,
      ],
      ['Delete ~/.kiss/skills/pdf-forms', 'Delete release-notes'],
    );
    // A search that found nothing is on show.
    search(win, 'zzz');
    answerSearch(win, posted, {});
    const from = posted.length;
    assert.ok(!row().open);
    click(win, row().trash);
    assert.ok(row().open);
    assert.strictEqual(
      row().yes.parentNode.parentNode,
      row().li,
      'the question has a line of its own under the name line',
    );
    eq(panelPosts(posted, from), [], 'nothing goes before the answer');
    click(win, row().yes);
    click(win, row().yes);
    eq(panelPosts(posted, from), [
      {
        type: 'deleteSkill',
        name: 'pdf-forms',
        source: 'user',
        workDir: '/proj',
      },
    ]);
    // A poll's list repaints the rows: the question stays, spent.
    send(win, listed);
    assert.ok(row().open && row().yes.disabled);
    send(win, {
      type: 'skillDelete',
      name: 'pdf-forms',
      source: 'user',
      ok: true,
      message: '',
    });
    // The list is asked for again; a search that found nothing has no
    // row that could call the skill "Added".
    eq(panelPosts(posted, from).slice(1), [
      {type: 'getSkills', workDir: '/proj'},
    ]);
    send(
      win,
      Object.assign({}, listed, {
        skills: OWNED_SKILLS.filter(s => s.name !== 'pdf-forms'),
      }),
    );
    eq(
      listedRows(win, 'skills').map(r => r.name),
      ['docx', 'release-notes'],
    );
    assert.strictEqual(
      el(win, 'meta-skills-status').textContent,
      '2 skills available',
    );
  });

  await test('after a package is deleted its list and the skills are asked for again, and the searches that may call it "Added" are made again', () => {
    const {win, posted} = pageWithResults();
    send(win, {
      type: 'packages',
      kind: 'extension',
      packages: EXTENSIONS,
      error: '',
    });
    // A check added conductor; then another search of extensions is
    // under way.
    const conductor = 'gemini-cli-extensions/conductor';
    showApp(win, 'extensions');
    search(win, 'context', 'extensions');
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    click(win, addButton(win, conductor, 'extensions'));
    send(win, {
      type: 'packageInstall',
      kind: 'extension',
      id: conductor,
      name: 'conductor',
      status: 'installed',
      message: 'conductor was added.',
      findings: [],
    });
    assert.strictEqual(
      foundShape(foundRow(win, conductor, 'extensions')).state,
      'Added',
    );
    search(win, 'docs', 'extensions');
    const from = posted.length;
    const row = deleteControls(win, 'extensions', 'context7');
    click(win, row.trash);
    click(win, row.yes);
    eq(panelPosts(posted, from), [
      {type: 'deletePackage', kind: 'extension', name: 'context7'},
    ]);
    const deleted = {
      type: 'packageDelete',
      kind: 'extension',
      name: 'context7',
      ok: true,
      message: '',
    };
    // An answer about a kind the page has no pane for is nobody's.
    send(win, Object.assign({}, deleted, {kind: 'theme'}));
    eq(panelPosts(posted, from).length, 1);
    assert.ok(deleteControls(win, 'extensions', 'context7').yes.disabled);
    send(win, deleted);
    eq(panelPosts(posted, from).slice(1), [
      // The awaited search is made again, for the text it asked for,
      {type: 'searchPackages', kind: 'extension', query: 'docs', generation: 3},
      {type: 'getPackages', kind: 'extension'},
      // and so is the one on show in the Skills tab: the skills of a
      // package go with it.
      {type: 'searchSkills', query: 'pdf', generation: 2},
      {type: 'getSkills'},
    ]);
    // The answer to the search that was replaced is not the awaited one.
    send(win, {
      type: 'packageSearch',
      kind: 'extension',
      query: 'docs',
      results: [],
      error: '',
      generation: 2,
    });
    assert.strictEqual(
      el(win, 'meta-extensions-found-title').textContent,
      'Searching\u2026',
    );
    // What a check called "Added" before the delete is no longer taken
    // on its word: the newest search says what is there.
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    eq(
      foundShapes(win, 'extensions').map(r => [r.name, r.state]),
      [
        ['conductor', null],
        ['context7', 'Added'],
        ['hookify', null],
      ],
    );
  });

  await test('a refused delete says why on the line over the list and leaves the question open, its Delete spent: Cancel and the delete button ask afresh', () => {
    const {win, posted} = makePage();
    send(win, {type: 'skills', skills: OWNED_SKILLS, error: ''});
    const status = el(win, 'meta-skills-status');
    const row = () => deleteControls(win, 'skills', 'release-notes');
    const refuse = fields =>
      send(
        win,
        Object.assign(
          {
            type: 'skillDelete',
            name: 'release-notes',
            source: 'project',
            ok: false,
          },
          fields,
        ),
      );
    const from = posted.length;
    const sent = () => panelPosts(posted, from).map(m => m.type);
    click(win, row().trash);
    click(win, row().yes);
    refuse({
      message: 'release-notes was not deleted: its folder is read-only.',
    });
    assert.strictEqual(
      status.textContent,
      'release-notes was not deleted: its folder is read-only.',
    );
    assert.ok(status.classList.contains('is-error'));
    // The refusal can come between the two clicks of a double click:
    // the second finds the Delete spent and sends nothing.
    assert.ok(row().open && row().yes.disabled);
    click(win, row().yes);
    eq(sent(), ['deleteSkill']);
    // Another try starts from the delete button, once Cancel has folded
    // the question.
    click(win, row().no);
    assert.ok(!row().open);
    click(win, row().trash);
    assert.ok(row().open && !row().yes.disabled);
    click(win, row().yes);
    eq(sent(), ['deleteSkill', 'deleteSkill']);
    // A machine that did not answer is the daemon's `error`.
    refuse({error: 'gpu-box did not answer.'});
    assert.strictEqual(status.textContent, 'gpu-box did not answer.');
    // No reason given, about a row that is not listed.
    refuse({name: 'gone'});
    assert.strictEqual(status.textContent, 'The skill could not be deleted.');
    eq(sent().length, 2, 'a refusal asks for nothing');
    // The next list is the line again; it arms nothing.
    send(win, {type: 'skills', skills: OWNED_SKILLS, error: ''});
    assert.strictEqual(status.textContent, '3 skills available');
    assert.ok(!status.classList.contains('is-error'));
    assert.ok(row().open && row().yes.disabled);
  });

  await test('a delete refused for another folder than the one listed is not the listed folder\u2019s: its line and the delete under way there stay as they are', () => {
    const {win, posted} = makePage();
    const status = el(win, 'meta-skills-status');
    const row = () => deleteControls(win, 'skills', 'release-notes');
    const list = dir =>
      send(win, {
        type: 'skills',
        skills: OWNED_SKILLS,
        error: '',
        workDir: dir,
      });
    const answer = fields =>
      send(
        win,
        Object.assign(
          {
            type: 'skillDelete',
            name: 'release-notes',
            source: 'project',
            ok: false,
            message: '',
          },
          fields,
        ),
      );
    const folders = () =>
      posted.filter(m => m.type === 'deleteSkill').map(m => m.workDir);
    // The project skill release-notes of /a is being deleted when the
    // side views move to /b, which has one of that name: it is deleted
    // too.
    sendWorkDir(win, '/a');
    list('/a');
    click(win, row().trash);
    click(win, row().yes);
    sendWorkDir(win, '/b');
    list('/b');
    assert.ok(!row().open, 'the question was about the skill of /a');
    click(win, row().trash);
    click(win, row().yes);
    eq(folders(), ['/a', '/b']);
    // The refusal of /a's delete names /a, as the command did.
    const from = posted.length;
    answer({workDir: '/a', message: 'The folder of /a is read-only.'});
    assert.strictEqual(status.textContent, '3 skills available');
    assert.ok(!status.classList.contains('is-error'));
    assert.ok(row().open && row().yes.disabled, 'the delete of /b is awaited');
    click(win, row().yes);
    eq(folders(), ['/a', '/b'], 'no second delete in /b');
    // The refusal of /b's delete is the listed folder's, and so is one
    // that names no folder (an older daemon's).
    answer({workDir: '/b', message: 'The folder of /b is read-only.'});
    assert.strictEqual(status.textContent, 'The folder of /b is read-only.');
    assert.ok(status.classList.contains('is-error'));
    answer({message: 'It is in use.'});
    assert.strictEqual(status.textContent, 'It is in use.');
    eq(panelPosts(posted, from), [], 'a refusal asks for nothing');
    // A delete that was made changed the skills of the machine,
    // whichever folder it was asked in: the list on show is asked for
    // again, for its own folder.
    answer({workDir: '/a', ok: true});
    eq(panelPosts(posted, from), [{type: 'getSkills', workDir: '/b'}]);
    // A package is nobody's folder's: a `workDir` on its refusal (the
    // contract names none) does not hide it.
    send(win, {
      type: 'packageDelete',
      kind: 'plugin',
      name: 'gone',
      ok: false,
      message: 'No such plugin.',
      workDir: '/a',
    });
    assert.strictEqual(
      el(win, 'meta-plugins-status').textContent,
      'No such plugin.',
    );
  });

  await test('a repaint keeps every delete under way spent; of the questions not answered yet it keeps the first open one alone', () => {
    const {win, posted} = makePage({app: null});
    const names = ['one', 'two', 'three', 'four'];
    const listed = {
      type: 'packages',
      kind: 'extension',
      packages: names.map(name => ({name: name})),
      error: '',
    };
    send(win, listed);
    showApp(win, 'extensions');
    const row = name => deleteControls(win, 'extensions', name);
    // Per row: '' for no question, 'asked' for an open one, 'spent' for
    // one whose Delete was pressed.
    const questions = () =>
      names.map(name =>
        !row(name).open ? '' : row(name).yes.disabled ? 'spent' : 'asked',
      );
    const deleted = () =>
      posted.filter(m => m.type === 'deletePackage').map(m => m.name);
    // Two deletes are under way when a poll's list repaints the rows:
    // neither row gets a Delete that works back.
    for (const name of ['two', 'four']) {
      click(win, row(name).trash);
      click(win, row(name).yes);
    }
    send(win, listed);
    eq(questions(), ['', 'spent', '', 'spent']);
    click(win, row('two').yes);
    click(win, row('four').yes);
    eq(deleted(), ['two', 'four'], 'neither delete is sent again');
    // A question under another open one is not kept while it waits for
    // its answer: the row above may go, and bring a Delete that works
    // to where its own was pressed.  The first open one is kept, with
    // the keyboard.
    click(win, row('three').trash);
    click(win, row('one').trash);
    eq(questions(), ['asked', 'spent', 'asked', 'spent']);
    send(win, listed);
    eq(questions(), ['asked', 'spent', '', 'spent']);
    assert.strictEqual(win.document.activeElement, row('one').no);
    // `two` is deleted: the others are as they were.
    names.splice(1, 1);
    send(
      win,
      Object.assign({}, listed, {
        packages: names.map(name => ({name: name})),
      }),
    );
    eq(questions(), ['asked', '', 'spent']);
  });

  await test('a delete answered by a machine that is not shown changes nothing on show; what a check added on that machine is forgotten', () => {
    const {win, posted} = makePage({app: 'plugins'});
    send(win, {
      type: 'machines',
      machines: [
        {name: 'laptop', local: true, status: 'reachable'},
        {name: 'gpu-box', local: false, status: 'reachable'},
      ],
      checkedAt: 1,
    });
    const gpu = {forwarded: true, machine: 'gpu-box'};
    const status = el(win, 'meta-plugins-status');
    const states = () => foundShapes(win, 'plugins').map(r => r.state);
    // A check of *id* comes back "installed" from the machine on show.
    const add = (id, from) => {
      search(win, '', 'plugins');
      answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
      click(win, addButton(win, id, 'plugins'));
      send(
        win,
        Object.assign(
          {
            type: 'packageInstall',
            kind: 'plugin',
            id: id,
            name: id,
            status: 'installed',
            message: '',
            findings: [],
          },
          from,
        ),
      );
    };
    // This daemon added conductor; gpu-box, which has no plugin, hookify.
    add('gemini-cli-extensions/conductor', {});
    pickMachine(win, 'gpu-box');
    send(
      win,
      Object.assign({type: 'packages', kind: 'plugin', packages: []}, gpu),
    );
    add('acme/tools/plugins/hookify', gpu);
    eq(states(), [null, 'Added', 'Added']);
    // This daemon answers a delete: refused or done, it is not about
    // the machine on show.
    const from = posted.length;
    const answer = {type: 'packageDelete', kind: 'plugin', name: 'local-notes'};
    send(win, Object.assign({ok: false, message: 'In use.'}, answer));
    assert.strictEqual(
      status.textContent,
      'No plugins yet. Search the internet above to add one.',
    );
    send(win, Object.assign({ok: true, message: ''}, answer));
    eq(panelPosts(posted, from), [], 'no list of gpu-box changed');
    eq(states(), [null, 'Added', 'Added'], 'what gpu-box added stands');
    // Back on this daemon, conductor is no longer "Added" on the word
    // of the check made before the delete.
    pickMachine(win, '');
    search(win, '', 'plugins');
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    eq(states(), [null, 'Added', null]);
  });

  await test('a search of extensions or plugins names its kind and has its own generation; a found row shows its source, its stars and its description', () => {
    const {win, posted} = makePage({app: 'extensions'});
    const from = posted.length;
    const title = el(win, 'meta-extensions-found-title');
    search(win, '  context ', 'extensions');
    eq(panelPosts(posted, from), [
      {
        type: 'searchPackages',
        kind: 'extension',
        query: 'context',
        generation: 1,
      },
    ]);
    assert.strictEqual(title.textContent, 'Searching\u2026');
    assert.ok(
      el(win, 'meta-skills-found').hidden,
      'the skills were not searched',
    );
    // The plugins' answer to a search of the same number is not this one's.
    send(win, {
      type: 'packageSearch',
      kind: 'plugin',
      query: 'context',
      results: FOUND_PACKAGES,
      error: '',
      generation: 1,
    });
    assert.strictEqual(title.textContent, 'Searching\u2026');
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    assert.strictEqual(title.textContent, 'Results for "context"');
    eq(foundShapes(win, 'extensions'), [
      {
        name: 'conductor',
        href: 'https://github.com/gemini-cli-extensions/conductor',
        sub: 'gemini-cli-extensions/conductor \u00b7 2.9K stars',
        state: null,
        add: 'enabled',
      },
      {
        name: 'context7',
        href: 'https://github.com/upstash/context7',
        sub: 'upstash/context7 \u00b7 1 star',
        state: 'Added',
        add: null,
      },
      // Its catalogue counts no stars: none are shown.
      {
        name: 'hookify',
        href: null,
        sub: 'acme/tools',
        state: null,
        add: 'enabled',
      },
    ]);
    // The description is a line of its own, whole in its tooltip.
    eq(
      foundShapes(win, 'extensions').map((_, i) =>
        Array.from(
          el(win, 'meta-extensions-results').children[i].querySelectorAll(
            '.skill-description',
          ),
          line => [line.textContent, line.dataset.tooltip],
        ),
      ),
      [
        [['Plan and implement features.', 'Plan and implement features.']],
        [],
        [['Create hooks.', 'Create hooks.']],
      ],
    );
    // An empty search asks for what the catalogue puts first, which
    // each kind calls its own way.
    click(win, el(win, 'meta-extensions-clear'));
    assert.ok(el(win, 'meta-extensions-found').hidden);
    click(win, el(win, 'meta-extensions-search-btn'));
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    assert.strictEqual(title.textContent, 'Most starred extensions');
    showApp(win, 'plugins');
    click(win, el(win, 'meta-plugins-search-btn'));
    eq(panelPosts(posted, from).pop(), {
      type: 'searchPackages',
      kind: 'plugin',
      query: '',
      generation: 1,
    });
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    const plugins = el(win, 'meta-plugins-found-title');
    assert.strictEqual(plugins.textContent, 'Marketplace plugins');
    // Nothing found, and a failure.
    search(win, 'zzz', 'plugins');
    answerSearch(win, posted, {}, true);
    assert.strictEqual(plugins.textContent, 'No plugins found');
    search(win, 'zzz', 'plugins');
    answerSearch(win, posted, {error: 'GitHub did not answer.'}, true);
    assert.strictEqual(plugins.textContent, 'GitHub did not answer.');
    assert.ok(plugins.classList.contains('is-error'));
    // Rows that may not be all there are stand under the sentence
    // that says so.
    search(win, 'context', 'plugins');
    const partial = '1 of the 3 marketplaces did not answer, so plugins may be missing.';
    answerSearch(win, posted, {results: FOUND_PACKAGES, error: partial}, true);
    assert.strictEqual(plugins.textContent, partial);
    assert.ok(plugins.classList.contains('is-error'));
    eq(
      foundShapes(win, 'plugins').map(row => row.name),
      ['conductor', 'context7', 'hookify'],
    );
  });

  await test('the + of a found package sends what the search said of it; a review can be overruled, and an added package has its list and the skills asked for again', () => {
    const {win, posted} = makePage({app: 'plugins'});
    const id = 'acme/tools/plugins/hookify';
    const row = () => foundRow(win, id, 'plugins');
    const command = {
      type: 'installPackage',
      kind: 'plugin',
      id: id,
      repo: 'acme/tools',
      ref: 'main',
      path: 'plugins/hookify',
      name: 'hookify',
      force: false,
    };
    const reply = fields =>
      send(
        win,
        Object.assign(
          {
            type: 'packageInstall',
            kind: 'plugin',
            id: id,
            name: 'hookify',
            message: '',
            findings: [],
          },
          fields,
        ),
      );
    search(win, 'hook', 'plugins');
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    let from = posted.length;
    click(win, addButton(win, id, 'plugins'));
    eq(panelPosts(posted, from), [command]);
    eq(
      [foundShape(row()).state, foundShape(row()).add],
      ['Checking\u2026', 'disabled'],
    );
    // A verdict about a kind the page has no pane for is nobody's.
    reply({kind: 'theme', status: 'installed'});
    assert.strictEqual(foundShape(row()).state, 'Checking\u2026');
    reply({
      status: 'review',
      message: 'Look at hookify before adding it.',
      findings: FINDINGS.slice(0, 1),
    });
    assert.strictEqual(foundShape(row()).state, 'Needs review');
    eq(verdictShape(row()), {
      message: 'Look at hookify before adding it.',
      findings: [
        [
          'skill-severity medium',
          'medium',
          'Downloads a script at run time',
          'scripts/setup.sh:12',
        ],
      ],
      buttons: ['Add anyway', 'Cancel'],
    });
    eq(
      panelPosts(posted, from).length,
      1,
      'nothing was added: no list changed',
    );
    from = posted.length;
    click(win, row().querySelector('.skill-add-anyway'));
    // A review that names nothing (an older daemon's) is answered as before.
    eq(panelPosts(posted, from), [Object.assign({}, command, {force: true})]);
    reply({status: 'installed', message: 'hookify was added.'});
    assert.strictEqual(foundShape(row()).state, 'Added');
    eq(panelPosts(posted, from).slice(1), [
      {type: 'getPackages', kind: 'plugin'},
      {type: 'getSkills'},
    ]);
  });

  await test('a machine switch keeps the listed extensions out of reach and asks the new machine; a delete question open on a row is not asked of its row there', () => {
    const {win, posted} = makePage({app: 'extensions'});
    send(win, {
      type: 'machines',
      machines: [
        {name: 'laptop', local: true, status: 'reachable'},
        {name: 'gpu-box', local: false, status: 'reachable'},
      ],
      checkedAt: 1,
    });
    const listed = {
      type: 'packages',
      kind: 'extension',
      packages: EXTENSIONS,
      error: '',
    };
    send(win, listed);
    search(win, 'context', 'extensions');
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    const list = el(win, 'meta-extensions-list');
    const held = () =>
      list.hasAttribute('inert') && list.classList.contains('is-held');
    const row = () => deleteControls(win, 'extensions', 'context7');
    click(win, row().trash);
    assert.ok(row().open && !held());
    const from = posted.length;
    pickMachine(win, 'gpu-box');
    assert.ok(held());
    assert.ok(
      el(win, 'meta-extensions-found').hidden,
      'the search was the other machine\u2019s',
    );
    eq(panelPosts(posted, from), [
      {type: 'getSkills', machine: 'gpu-box'},
      {type: 'getPackages', kind: 'extension', machine: 'gpu-box'},
      {type: 'getPackages', kind: 'plugin', machine: 'gpu-box'},
    ]);
    // This daemon's list, answered late, is not gpu-box's.
    send(win, Object.assign({}, listed, {packages: []}));
    assert.ok(held());
    assert.strictEqual(listedRows(win, 'extensions').length, 2);
    // gpu-box has an extension of the same name, which nobody asked to
    // delete; its Delete names the machine.
    send(win, Object.assign({forwarded: true, machine: 'gpu-box'}, listed));
    assert.ok(!held() && !row().open);
    click(win, row().trash);
    click(win, row().yes);
    eq(panelPosts(posted, from).pop(), {
      type: 'deletePackage',
      kind: 'extension',
      name: 'context7',
      machine: 'gpu-box',
    });
  });

  await test('a lost connection gives the panes their controls back and nothing is sent until it is back; a check and a delete the transport still owes are awaited again', () => {
    const {win, posted} = makePage({app: 'extensions'});
    send(win, {type: 'skills', skills: OWNED_SKILLS, error: ''});
    send(win, {
      type: 'packages',
      kind: 'extension',
      packages: EXTENSIONS,
      error: '',
    });
    search(win, 'context', 'extensions');
    answerSearch(win, posted, {results: FOUND_PACKAGES}, true);
    const id = 'gemini-cli-extensions/conductor';
    const found = () => {
      const shape = foundShape(foundRow(win, id, 'extensions'));
      return [shape.state, shape.add];
    };
    const extension = () => deleteControls(win, 'extensions', 'context7');
    const skill = () => deleteControls(win, 'skills', 'pdf-forms');
    const button = el(win, 'meta-extensions-search-btn');
    // A check, a delete and a search under way.
    click(win, addButton(win, id, 'extensions'));
    click(win, extension().trash);
    click(win, extension().yes);
    search(win, 'docs', 'extensions');
    assert.ok(extension().yes.disabled && button.disabled);
    send(win, {type: 'daemonStatus', connected: false});
    eq(found(), [null, 'enabled']);
    assert.ok(extension().open && !extension().yes.disabled);
    assert.ok(!button.disabled);
    // No reply would come: nothing is sent, and a Delete pressed all the
    // same works again at once.
    const from = posted.length;
    click(win, extension().yes);
    click(win, addButton(win, id, 'extensions'));
    click(win, button);
    eq(panelPosts(posted, from), []);
    assert.ok(!extension().yes.disabled);
    click(win, extension().no);
    // The transport still owes the daemon a check and a delete of the
    // machine on show (pressed as the socket was closing): they will be
    // answered.  A delete owed to another machine, and one of a row
    // that is not listed, are no row's on show.
    send(win, {
      type: 'daemonStatus',
      connected: true,
      unconfirmed: [
        {type: 'saveConfig', config: {max_budget: 5}, apiKeys: {}},
        {type: 'installPackage', kind: 'extension', id: id},
        {type: 'deletePackage', kind: 'extension', name: 'context7'},
        {type: 'deletePackage', kind: 'extension', name: 'gone'},
        {
          type: 'deleteSkill',
          name: 'pdf-forms',
          source: 'user',
          machine: 'gpu-box',
        },
      ],
    });
    eq(found(), ['Checking\u2026', 'disabled']);
    assert.ok(extension().open && extension().yes.disabled);
    assert.ok(!skill().open);
  });

  await test('a Delete pressed as the connection goes is sent once it is back, its question open and spent until the answer', async () => {
    const {win, sockets, sent} = await makeShimPage();
    sockets[0].fireMessage({
      type: 'skills',
      skills: OWNED_SKILLS,
      error: '',
    });
    const row = () => deleteControls(win, 'skills', 'pdf-forms');
    click(win, row().trash);
    // The server began the close handshake; onclose has not fired, so
    // the page has not heard of the drop.
    sockets[0].readyState = win.WebSocket.CLOSING;
    click(win, row().yes);
    eq(sent('deleteSkill'), [], 'it waits in the transport');
    sockets[0].fireClose();
    assert.ok(
      row().open && !row().yes.disabled,
      'no delete is under way while the daemon is away',
    );
    win.dispatchEvent(new win.Event('focus')); // the user is back
    sockets[1].fireOpen();
    sockets[1].fireMessage({type: 'auth_ok'});
    // The transport still owes the daemon that delete, which will be
    // answered: the question offers no second one on top of it.
    assert.ok(row().open && row().yes.disabled);
    eq(sent('deleteSkill'), []);
    sockets[1].fireMessage({type: 'pong'});
    eq(sent('deleteSkill'), [
      {type: 'deleteSkill', name: 'pdf-forms', source: 'user'},
    ]);
    sockets[1].fireMessage({
      type: 'skillDelete',
      name: 'pdf-forms',
      source: 'user',
      ok: true,
      message: '',
    });
    sockets[1].fireMessage({
      type: 'skills',
      skills: OWNED_SKILLS.filter(s => s.name !== 'pdf-forms'),
      error: '',
    });
    eq(
      listedRows(win, 'skills').map(r => r.name),
      ['docx', 'release-notes'],
    );
  });

  report('skillsPanel');
}

main();
