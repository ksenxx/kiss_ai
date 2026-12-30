// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// End-to-end (jsdom) tests of Projects outside the Chats list
// (media/projects.js, media/main.js "Projects", media/chat.html):
//
// * Save sends what the user set, and what the project overrides
//   already; the daemon's answer closes the page, as Cancel does, and
//   takes the content window off the screen; the saved project is
//   listed under New project with its own settings over the product's;
// * a save that is out when the connection drops, or that an older
//   daemon does not know, is over, and the form of a new project takes
//   edits again;
// * a project's panel: its pin, its unsaved edits, Cancel, a refused
//   save, Delete;
// * an older daemon's refusal of the page's own getProjects is no error
//   to show;
// * "Default working directory" opens the folders under itself: the
//   panel's, the Settings sheet's and the ones selected so far, then
//   "Choose ..." and "New folder ...", which pick a folder through the
//   folder dialog, which can create one;
// * "Default model" opens the model list of the composer's picker under
//   itself; its pick travels with Save;
// * "Fallback model on a content-policy refusal" opens that list
//   without the routers; its pick travels with Save;
// * a panel that names no model, fallback model or folder of its own
//   shows the ones of the Settings sheet, written out, and follows
//   them: nothing on the page says "Same as";
// * a panel's "Sounds" (whether each chat sound plays, which sound,
//   how loud, and a button that plays it) and "Notifications" show the
//   project's own choices, else this browser's, which they follow; Save
//   stores what differs from the browser;
// * the project drop-down of the top strip puts a chat in a project,
//   and a chat in a project runs in the project's default working
//   directory, whatever folder was picked for it in the strip.
//
// chatFolderRule.test.js and chatModelRule.test.js cover what a
// project's default folder and default model mean for its chats.
//
// projectsPageNewProject.test.js covers the sidebar's Projects row and
// the panel "New project" shows; historyProjects.test.js covers the
// project panels of the Chats list.

'use strict';

const assert = require('assert');
const {
  makePage,
  send,
  click,
  byId,
  lastMsg,
  ofType,
  typeInto,
  sleep,
  pickMachine,
  stripButton,
  stripLabel,
  flushMicrotasks,
} = require('./simplify2_harness');
const {makeRunner, all, key} = require('./ui_antipattern_harness');
const {
  currentDir,
  pick: pickWorkDir,
  CHOOSE,
  workDirChecks,
  answerWorkDirCheck,
  submitPrompt: submit,
} = require('./workdir_helpers');
const {MACHINES} = require('./settings_helpers');
const {installAudio} = require('./speech_helpers');
const {
  windows,
  CONFIG,
  KEYS,
  UNCONFIRMED,
  MODELS,
  project,
  SOURCE_URLS,
  openPage,
  projectsTabs,
  openProjects,
  newPanel,
  panelOf,
  press,
  fill,
  pickOption,
  optionLabels,
  setBox,
  boxes,
  subpanel,
  soundList,
  volumeSlider,
  setVolume,
  plain,
  CHOOSE_ROW,
  NEW_FOLDER_ROW,
  modelButton,
  folderButton,
  fallbackButton,
  shown,
  modelListLines,
  listRows,
  rowName,
  pressRow,
  listOpenUnder,
  pickIn,
} = require('./projectsPage_helpers');

const {test, report} = makeRunner({windows});

test('Save sends what the user set with the pin and the daemon\u2019s answer closes the page; the saved project is listed under New project with its settings over the product\u2019s', () => {
  const {win, posted} = openPage();
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  const chatTabId = win._testApi.getActiveTabId();
  const host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);

  // A project needs a name: nothing is sent without one.
  press(win, panel, 'project-save');
  assert.strictEqual(lastMsg(posted, 'saveProject'), null);
  const error = panel.querySelector('.project-error');
  assert.strictEqual(error.textContent, 'A project needs a name.');
  assert.ok(!error.hidden);

  fill(win, panel, '.project-name', '  Paper ');
  fill(win, panel, '.project-description', ' The draft ');
  pickIn(win, folderButton(panel), '/work/other');
  assert.strictEqual(shown(folderButton(panel)), '/work/other');
  pickIn(win, modelButton(panel), 'steady');
  assert.strictEqual(shown(modelButton(panel)), 'steady');
  fill(win, panel, '.project-max-budget', '7');
  setBox(win, panel, 'use_web_browser', false);
  setBox(win, panel, 'finish_sound', false);
  fill(win, panel, 'input[data-key="GEMINI_API_KEY"]', ' g-proj ');
  press(win, panel, 'project-pin-btn');
  assert.strictEqual(
    panel.querySelector('.project-pin-btn').getAttribute('aria-pressed'),
    'true',
  );
  assert.strictEqual(lastMsg(posted, 'setProjectPinned'), null, 'not stored yet');
  // The product's settings change while the form is being filled: it
  // keeps what the user typed.
  send(win, {
    type: 'configData',
    config: Object.assign({}, CONFIG, {max_budget: 99}),
    apiKeys: KEYS,
  });
  assert.strictEqual(panel.querySelector('.project-max-budget').value, '7');

  press(win, panel, 'project-save');
  assert.ok(error.hidden);
  // What the user set is sent.  The check boxes and the eleven keys
  // left as they are, are not: they follow the product's settings,
  // and those of "Sounds" and "Notifications" this browser's.
  assert.deepStrictEqual(plain(lastMsg(posted, 'saveProject')), {
    type: 'saveProject',
    project: {
      name: 'Paper',
      description: 'The draft',
      settings: {
        default_work_dir: '/work/other',
        default_model: 'steady',
        max_budget: 7,
        use_web_browser: false,
        // Unlike this browser's own choice (on), so the project keeps
        // it; the other sound, left alone, is the browser's to decide.
        finish_sound: false,
        api_keys: {GEMINI_API_KEY: 'g-proj'},
      },
      isPinned: true,
    },
    requestId: 'project-save-1',
  });
  assert.strictEqual(lastMsg(posted, 'selectModel'), null, 'no chat was given a model');

  // A broadcast that comes before the daemon's answer leaves the form
  // as it was sent.
  send(win, {type: 'projects', projects: []});
  assert.strictEqual(panel.querySelector('.project-max-budget').value, '7');
  assert.strictEqual(projectsTabs(win).length, 1, 'open until the answer');
  // The daemon's answer closes the page: its tab goes and the chat is
  // back on screen.  Then comes its broadcast of the new list.
  send(win, {type: 'projectSaved', id: 'p1', requestId: 'project-save-1'});
  assert.strictEqual(projectsTabs(win).length, 0, 'the Projects tab closes');
  assert.strictEqual(win._testApi.getActiveTabId(), chatTabId);
  send(win, {
    type: 'projects',
    projects: [
      project('p1', 'Paper', {
        description: 'The draft',
        isPinned: true,
        settings: {
          default_work_dir: '/work/other',
          default_model: 'steady',
          max_budget: 7,
          use_web_browser: false,
          finish_sound: false,
          api_keys: {GEMINI_API_KEY: 'g-proj'},
        },
      }),
    ],
  });
  // The page, opened again, lists the project, and has its New
  // project button back: the panel that hid it went with the save.
  const reopened = openProjects(win);
  assert.ok(newPanel(reopened).hidden);
  assert.ok(!reopened.querySelector('.projects-new-btn').hidden);
  assert.ok(reopened.querySelector('.projects-empty').hidden);
  const saved = panelOf(reopened, 'p1');
  assert.ok(
    reopened.querySelector('.projects-new-slot').compareDocumentPosition(saved) &
      win.Node.DOCUMENT_POSITION_FOLLOWING,
    'the projects are listed after New project',
  );
  assert.strictEqual(saved.querySelector('.project-name').value, 'Paper');
  assert.strictEqual(
    saved.querySelector('.project-description').value,
    'The draft',
  );
  assert.strictEqual(shown(folderButton(saved)), '/work/other');
  assert.strictEqual(shown(modelButton(saved)), 'steady');
  assert.strictEqual(saved.querySelector('.project-max-budget').value, '7');
  assert.deepStrictEqual(boxes(saved), {
    use_web_browser: false,
    use_memory: false,
    compaction: true,
    summaries: true,
    chrome_bridge: false,
    send_sound: true,
    finish_sound: false,
    // What this browser is notified of: the project has no say.
    notify_finished: true,
    notify_question: true,
    notify_desktop: false,
    claude_code_use_subscription: true,
    codex_use_subscription: false,
  });
  assert.deepStrictEqual(
    ['GEMINI_API_KEY', 'ANTHROPIC_API_KEY'].map(
      k => saved.querySelector('input[data-key="' + k + '"]').value,
    ),
    ['g-proj', 'sk-product'],
    'its own key, and the product\u2019s for the one it leaves alone',
  );
  assert.strictEqual(
    saved.querySelector('.project-pin-btn').getAttribute('aria-pressed'),
    'true',
  );
  assert.ok(!saved.querySelector('.project-delete').hidden);
  // The new panel opens again pre-filled with the product's settings
  // (the newer ones), not with the last project's.
  const second = newPanel(reopened);
  click(win, reopened.querySelector('.projects-new-btn'));
  assert.strictEqual(second.querySelector('.project-name').value, '');
  assert.strictEqual(second.querySelector('.project-max-budget').value, '99');
  assert.strictEqual(shown(modelButton(second)), 'base');
  assert.strictEqual(shown(folderButton(second)), '/work/ws');
  const newPin = second.querySelector('.project-pin-btn');
  assert.strictEqual(newPin.getAttribute('aria-pressed'), 'false');

  // A pin and nothing else is a draft too: a broadcast leaves it, and
  // Cancel drops it with the page.
  press(win, second, 'project-pin-btn');
  send(win, {type: 'configData', config: CONFIG, apiKeys: KEYS});
  assert.strictEqual(newPin.getAttribute('aria-pressed'), 'true');
  assert.ok(reopened.querySelector('.projects-new-btn').hidden);
  press(win, second, 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0);
  const thirdHost = openProjects(win);
  const third = newPanel(thirdHost);
  assert.ok(third.hidden, 'the cancelled panel is closed');
  assert.ok(
    !thirdHost.querySelector('.projects-new-btn').hidden,
    'and the button that opens it is back',
  );
  assert.strictEqual(
    third.querySelector('.project-pin-btn').getAttribute('aria-pressed'),
    'false',
  );

  // Cancel does not wait for a save that is on its way, and lets go of
  // it: its answer, coming late, neither closes nor empties the draft
  // begun since.
  click(win, thirdHost.querySelector('.projects-new-btn'));
  fill(win, third, '.project-name', 'Thesis');
  press(win, third, 'project-save');
  const letGo = lastMsg(posted, 'saveProject').requestId;
  press(win, third, 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0);
  const last = openProjects(win);
  click(win, last.querySelector('.projects-new-btn'));
  fill(win, newPanel(last), '.project-name', 'Site');
  send(win, {type: 'projectSaved', id: 'p2', requestId: letGo});
  assert.strictEqual(projectsTabs(win).length, 1, 'the page stays open');
  assert.ok(!newPanel(last).hidden);
  assert.strictEqual(newPanel(last).querySelector('.project-name').value, 'Site');
});

test('in the split layout, a new project saved or cancelled closes the Projects tab: the content pane leaves with its last tab and stays for another', () => {
  const {win, posted} = openPage(['projects.js'], true);
  const body = win.document.body;
  assert.ok(body.classList.contains('remote-desktop'));

  // The page alone in the content pane: the pane goes with its tab.
  let host = openProjects(win);
  assert.ok(body.classList.contains('content-pane-open'));
  click(win, host.querySelector('.projects-new-btn'));
  press(win, newPanel(host), 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0);
  assert.ok(!body.classList.contains('content-pane-open'));

  // The same after the panel's model and folder were set, Cancel
  // pressed with the list of folders still open: the list does not go
  // with the page, and the composer's pill opens it again, on models.
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const draft = newPanel(host);
  pickIn(win, modelButton(draft), 'steady');
  pickIn(win, folderButton(draft), '/work/other');
  click(win, folderButton(draft));
  assert.ok(listOpenUnder(win, folderButton(draft)));
  press(win, draft, 'project-cancel');
  assert.strictEqual(projectsTabs(win).length, 0, 'the Projects tab closes');
  assert.ok(!body.classList.contains('content-pane-open'), 'the pane too');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  click(win, byId(win, 'model-btn'));
  assert.ok(listOpenUnder(win, byId(win, 'model-btn')));
  assert.deepStrictEqual(listRows(win).map(rowName), [
    'base',
    'steady',
    'other',
  ]);
  assert.strictEqual(byId(win, 'model-search').placeholder, 'Search models...');
  click(win, byId(win, 'model-btn'));
  // What was set went with the page.
  host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  assert.strictEqual(shown(modelButton(newPanel(host))), 'base');
  assert.strictEqual(shown(folderButton(newPanel(host))), '/work/ws');
  press(win, newPanel(host), 'project-cancel');

  // Beside a file: once the daemon has answered the save the page's
  // tab closes and the pane, still open, shows the file.
  send(win, {
    type: 'fileContent',
    tabId: win._testApi.getActiveTabId(),
    path: '/work/ws/notes.md',
    name: 'notes.md',
    content: '# Notes',
    version: 'v1',
  });
  host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  fill(win, newPanel(host), '.project-name', 'Paper');
  press(win, newPanel(host), 'project-save');
  assert.ok(body.classList.contains('content-pane-open'), 'until the answer');
  send(win, {
    type: 'projectSaved',
    id: 'p1',
    requestId: lastMsg(posted, 'saveProject').requestId,
  });
  assert.strictEqual(projectsTabs(win).length, 0);
  assert.ok(body.classList.contains('content-pane-open'), 'the pane stays');
  assert.deepStrictEqual(
    Array.from(
      win.document.querySelectorAll(
        '#content-tab-list .chat-tab.active .chat-tab-label',
      ),
      el => el.textContent,
    ),
    ['notes.md'],
    'the file is on show in it',
  );
});

test('a panel\u2019s "Default model" opens the model list of the composer\u2019s picker under itself; a panel that names no model shows the Settings sheet\u2019s, written out, and follows it; searching is no edit, a pick is sent with Save and dropped by Cancel, and the list stays with the page when its panel goes', () => {
  const {win, posted} = openPage();
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  const paper = project('p1', 'Paper', {settings: {default_model: 'steady'}});
  const site = project('p2', 'Site');
  send(win, {type: 'projects', projects: [paper, site]});
  // What the composer's picker lists: its groups, and a price a row.
  const pill = byId(win, 'model-btn');
  click(win, pill);
  const composerLines = modelListLines(win);
  click(win, pill);
  assert.deepStrictEqual(
    composerLines.filter(line => !/\$/.test(line)),
    ['Recently Used', 'Frequently Used', 'openai'],
  );
  assert.strictEqual(composerLines.length, 6);

  const host = openProjects(win);
  const paperBtn = modelButton(panelOf(host, 'p1'));
  const sitePanel = panelOf(host, 'p2');
  const siteBtn = modelButton(sitePanel);
  assert.strictEqual(shown(paperBtn), 'steady');
  // Site names no model: its button shows the Settings sheet's, and
  // follows it, as the sheet's own button does; Paper keeps its own.
  assert.strictEqual(shown(siteBtn), 'base');
  send(win, {type: 'models', models: MODELS, selected: 'other'});
  assert.strictEqual(shown(byId(win, 'cfg-default-model')), 'other');
  assert.strictEqual(shown(siteBtn), 'other');
  assert.strictEqual(shown(paperBtn), 'steady');
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  assert.strictEqual(shown(siteBtn), 'base');

  // The list opens under the button pressed and is the composer's, row
  // for row: no entry stands for "the model of the Settings sheet".
  // The row of the model the button shows is the one marked.
  click(win, siteBtn);
  assert.ok(listOpenUnder(win, siteBtn));
  assert.deepStrictEqual(modelListLines(win), composerLines);
  assert.strictEqual(byId(win, 'model-search').placeholder, 'Search models...');
  const marked = () =>
    listRows(win)
      .filter(r => r.classList.contains('active'))
      .map(rowName);
  assert.deepStrictEqual(marked(), ['base']);
  // Searching hides rows and is no edit of the panel: the name follows
  // another page's rename.
  typeInto(win, byId(win, 'model-search'), 'ste');
  assert.deepStrictEqual(listRows(win).map(rowName), ['steady']);
  typeInto(win, byId(win, 'model-search'), 'same');
  assert.deepStrictEqual(listRows(win).map(rowName), []);
  const renamed = Object.assign({}, site, {name: 'Site v2'});
  send(win, {type: 'projects', projects: [paper, renamed]});
  assert.strictEqual(sitePanel.querySelector('.project-name').value, 'Site v2');
  assert.ok(listOpenUnder(win, siteBtn), 'a repaint leaves the list open');
  // Escape closes the list and nothing else.
  key(win, byId(win, 'model-search'), 'Escape');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(win.document.activeElement, siteBtn);
  assert.strictEqual(projectsTabs(win).length, 1);

  // A pick closes the list, shows in the button and is sent with Save;
  // no chat is given a model.
  click(win, siteBtn);
  pressRow(win, 'other');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(shown(siteBtn), 'other');
  assert.strictEqual(win.document.activeElement, siteBtn);
  // The pick is the user's: the sheet's model no longer has a say.
  send(win, {type: 'models', models: MODELS, selected: 'steady'});
  assert.strictEqual(shown(siteBtn), 'other');
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  click(win, siteBtn);
  assert.deepStrictEqual(marked(), ['other']);
  // A press elsewhere in the panel closes the list first.
  press(win, sitePanel, 'project-save');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.deepStrictEqual(plain(lastMsg(posted, 'saveProject').project), {
    name: 'Site v2',
    description: '',
    settings: {api_keys: {}, default_model: 'other'},
    id: 'p2',
  });
  assert.strictEqual(lastMsg(posted, 'selectModel'), null);

  // Cancel drops a pick that was not saved.  The model of the Settings
  // sheet is picked and sent like any other; the daemon stores none
  // for it (settings_overrides drops a value equal to the product's),
  // and the panel, with no model of its own left, follows the sheet.
  click(win, paperBtn);
  assert.deepStrictEqual(marked(), ['steady']);
  pressRow(win, 'base');
  assert.strictEqual(shown(paperBtn), 'base');
  press(win, panelOf(host, 'p1'), 'project-cancel');
  assert.strictEqual(shown(paperBtn), 'steady');
  pickIn(win, paperBtn, 'base');
  press(win, panelOf(host, 'p1'), 'project-save');
  const paperSave = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(plain(paperSave.project.settings), {
    api_keys: {},
    default_model: 'base',
  });
  const paperNow = project('p1', 'Paper');
  send(win, {type: 'projectSaved', id: 'p1', requestId: paperSave.requestId});
  send(win, {type: 'projects', projects: [paperNow, renamed]});
  assert.strictEqual(shown(paperBtn), 'base');
  send(win, {type: 'models', models: MODELS, selected: 'other'});
  assert.strictEqual(shown(paperBtn), 'other');
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  assert.ok(!/same as/i.test(host.textContent));

  // The list is open under Site's button when another page deletes
  // Site: it closes and is the composer's again.
  click(win, siteBtn);
  assert.ok(listOpenUnder(win, siteBtn));
  send(win, {type: 'projects', projects: [paperNow]});
  assert.strictEqual(panelOf(host, 'p2'), null);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  click(win, pill);
  assert.ok(listOpenUnder(win, pill));
  assert.deepStrictEqual(modelListLines(win), composerLines);
});

test('a panel\u2019s fallback model of a refused request is the project\u2019s own or, written out, the Settings sheet\u2019s, which it follows; its list is the models without the routers, and a pick is sent with Save', () => {
  const {win, posted} = openPage();
  // A SEA the daemon offers as a model picks a model for each task.
  const router = {name: 'orbestrouter', inp: 0, out: 0, uses: 0, last: 0, vendor: 'Router'};
  send(win, {type: 'models', models: MODELS.concat([router]), selected: 'base'});
  /** The daemon's settings with `model` as their fallback model. */
  const sendFallback = model =>
    send(win, {
      type: 'configData',
      config: Object.assign({}, CONFIG, {refusal_fallback_model: model}),
      apiKeys: KEYS,
    });
  sendFallback('steady');
  const paper = project('p1', 'Paper', {
    settings: {refusal_fallback_model: 'other'},
  });
  send(win, {type: 'projects', projects: [paper, project('p2', 'Site')]});

  const host = openProjects(win);
  const sitePanel = panelOf(host, 'p2');
  const paperBtn = fallbackButton(panelOf(host, 'p1'));
  const siteBtn = fallbackButton(sitePanel);
  assert.strictEqual(shown(paperBtn), 'other');
  // Site names none: its button shows the Settings sheet's and follows
  // it, as the sheet's own button does; Paper keeps its own.
  assert.strictEqual(shown(siteBtn), 'steady');
  assert.strictEqual(shown(byId(win, 'cfg-refusal-fallback-model')), 'steady');
  sendFallback('base');
  assert.strictEqual(shown(byId(win, 'cfg-refusal-fallback-model')), 'base');
  assert.strictEqual(shown(siteBtn), 'base');
  assert.strictEqual(shown(paperBtn), 'other');

  // "Default model" offers the router; the fallback's list, open under
  // its own button, does not: a refused request needs a model.
  click(win, modelButton(sitePanel));
  assert.deepStrictEqual(listRows(win).map(rowName), [
    'base',
    'steady',
    'other',
    'orbestrouter',
  ]);
  click(win, siteBtn);
  assert.ok(listOpenUnder(win, siteBtn));
  assert.strictEqual(byId(win, 'model-search').placeholder, 'Search models...');
  assert.deepStrictEqual(listRows(win).map(rowName), ['base', 'steady', 'other']);
  assert.deepStrictEqual(
    listRows(win)
      .filter(r => r.classList.contains('active'))
      .map(rowName),
    ['base'],
  );

  // A pick closes the list, shows in the button and is the user's: the
  // sheet's fallback model no longer has a say.  Save sends it.
  pressRow(win, 'other');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(shown(siteBtn), 'other');
  sendFallback('steady');
  assert.strictEqual(shown(siteBtn), 'other');
  press(win, sitePanel, 'project-save');
  assert.deepStrictEqual(plain(lastMsg(posted, 'saveProject').project), {
    name: 'Site',
    description: '',
    settings: {api_keys: {}, refusal_fallback_model: 'other'},
    id: 'p2',
  });
});

test('a project\u2019s panel: the pin is stored at once, unsaved edits outlive a broadcast, Cancel drops them, a refused save says why and so does one the connection dropped under, Delete asks first', () => {
  const {win, posted} = openPage();
  const first = project('p1', 'Paper', {settings: {max_budget: 7}});
  const second = project('p2', 'Site');
  send(win, {type: 'projects', projects: [first, second]});
  const host = openProjects(win);
  assert.deepStrictEqual(
    all(win, '.projects-list > .project-panel').map(p => p.dataset.projectId),
    ['p1', 'p2'],
  );
  const panel = panelOf(host, 'p1');
  const pin = panel.querySelector('.project-pin-btn');
  // The pin is named as Claude Code Desktop names its own, and holds
  // the pushpin's two drawings: main.css shows the outline while the
  // project is not pinned and the solid one while it is.
  assert.deepStrictEqual(
    [pin.title, pin.getAttribute('aria-label')],
    ['Pin project', 'Pin project'],
  );
  assert.deepStrictEqual(
    Array.from(pin.querySelectorAll('svg > path'), p => p.getAttribute('class')),
    ['project-pin-outline', 'project-pin-solid'],
  );

  press(win, panel, 'project-pin-btn');
  assert.deepStrictEqual(plain(lastMsg(posted, 'setProjectPinned')), {
    type: 'setProjectPinned',
    projectId: 'p1',
    pinned: true,
  });
  assert.strictEqual(pin.getAttribute('aria-pressed'), 'false', 'the daemon\u2019s word');

  // "Choose ..." with its dialog cancelled is no edit: the panel still
  // shows what the daemon says, here the folder another page gave the
  // project.
  const folder = folderButton(panel);
  pickIn(win, folder, CHOOSE_ROW);
  click(win, byId(win, 'folder-picker').querySelector('.folder-picker-cancel'));
  const moved = Object.assign({}, first, {
    settings: {max_budget: 7, default_work_dir: '/work/other'},
  });
  send(win, {type: 'projects', projects: [moved, second]});
  assert.strictEqual(shown(folder), '/work/other');

  // An edit, then a broadcast (the pin's, and another page's rename):
  // the edit stays, the pin follows.
  fill(win, panel, '.project-description', 'typed here');
  const pinned = Object.assign({}, first, {isPinned: true, name: 'Paper v2'});
  send(win, {type: 'projects', projects: [second, pinned]});
  assert.strictEqual(pin.getAttribute('aria-pressed'), 'true');
  assert.deepStrictEqual(
    [pin.title, pin.getAttribute('aria-label')],
    ['Unpin project', 'Unpin project'],
  );
  assert.strictEqual(panel.querySelector('.project-description').value, 'typed here');
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper');
  assert.deepStrictEqual(
    all(win, '.projects-list > .project-panel').map(p => p.dataset.projectId),
    ['p2', 'p1'],
    'the panels follow the daemon\u2019s order',
  );
  press(win, panel, 'project-pin-btn');
  assert.strictEqual(lastMsg(posted, 'setProjectPinned').pinned, false);

  press(win, panel, 'project-cancel');
  assert.ok(!panel.hidden, 'a project\u2019s panel stays');
  assert.strictEqual(panel.querySelector('.project-description').value, '');
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v2');

  // A save the daemon refuses: its text is shown, the edit kept.
  fill(win, panel, '.project-name', 'Paper v3');
  press(win, panel, 'project-save');
  const save = lastMsg(posted, 'saveProject');
  assert.strictEqual(save.project.id, 'p1');
  assert.ok(!('isPinned' in save.project), 'the pin is not part of an update');
  assert.strictEqual(save.project.settings.max_budget, 7);
  const error = panel.querySelector('.project-error');
  for (const type of ['projectError', 'projectSaved']) {
    send(win, {type, requestId: 'not-a-request', text: 'someone else\u2019s'});
  }
  assert.ok(error.hidden, 'a reply to another request changes nothing');
  send(win, {
    type: 'projectError',
    requestId: save.requestId,
    projectId: 'p1',
    text: 'This project no longer exists.',
  });
  assert.strictEqual(error.textContent, 'This project no longer exists.');
  // What was not stored is an unsaved edit still: a broadcast keeps it.
  send(win, {type: 'projects', projects: [second, pinned]});
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v3');

  // A save that is out when the connection drops is never answered:
  // its panel says so and keeps the edit, through the list the page is
  // sent once it is connected again.  A panel with no save out says
  // nothing.
  press(win, panel, 'project-save');
  assert.ok(error.hidden);
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  assert.strictEqual(error.textContent, UNCONFIRMED);
  assert.ok(panelOf(host, 'p2').querySelector('.project-error').hidden);
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {type: 'projects', projects: [second, pinned]});
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v3');
  assert.ok(!error.hidden);

  // A save it takes.  A broadcast that comes before its answer (another
  // page's change) leaves the form as it was sent; the one that
  // follows the answer repaints the panel from what is stored.
  fill(win, panel, '.project-name', ' Paper v3 ');
  press(win, panel, 'project-save');
  assert.ok(error.hidden);
  send(win, {type: 'projects', projects: [second, pinned]});
  assert.strictEqual(panel.querySelector('.project-name').value, ' Paper v3 ');
  send(win, {
    type: 'projectSaved',
    id: 'p1',
    requestId: lastMsg(posted, 'saveProject').requestId,
  });
  const renamed = Object.assign({}, pinned, {name: 'Paper v3', isPinned: false});
  send(win, {type: 'projects', projects: [second, renamed]});
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v3');
  assert.strictEqual(pin.getAttribute('aria-pressed'), 'false');

  // What is typed while a save is on its way is an edit of its own:
  // the save's answer and broadcast leave it in the form.
  fill(win, panel, '.project-name', 'Paper v4');
  press(win, panel, 'project-save');
  fill(win, panel, '.project-description', 'typed after Save');
  send(win, {
    type: 'projectSaved',
    id: 'p1',
    requestId: lastMsg(posted, 'saveProject').requestId,
  });
  const again = Object.assign({}, renamed, {name: 'Paper v4'});
  send(win, {type: 'projects', projects: [second, again]});
  assert.strictEqual(
    panel.querySelector('.project-description').value,
    'typed after Save',
  );
  press(win, panel, 'project-cancel');
  assert.strictEqual(panel.querySelector('.project-description').value, '');
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper v4');

  // A key group unfolds and folds.
  const toggle = panel.querySelector('.config-subpanel-toggle');
  click(win, toggle.querySelector('span'));
  assert.ok(!toggle.nextElementSibling.hidden);
  assert.strictEqual(toggle.getAttribute('aria-expanded'), 'true');
  click(win, toggle);
  assert.ok(toggle.nextElementSibling.hidden);

  // Delete asks first.
  const confirm = panel.querySelector('.project-confirm');
  press(win, panel, 'project-delete');
  assert.ok(!confirm.hidden);
  press(win, panel, 'project-delete-no');
  assert.ok(confirm.hidden);
  assert.strictEqual(lastMsg(posted, 'deleteProject'), null);
  press(win, panel, 'project-delete');
  press(win, panel, 'project-delete-yes');
  assert.deepStrictEqual(plain(lastMsg(posted, 'deleteProject')), {
    type: 'deleteProject',
    projectId: 'p1',
  });
  send(win, {type: 'projects', projects: [second]});
  assert.strictEqual(panelOf(host, 'p1'), null);
  assert.ok(panelOf(host, 'p2'));
  // A click that is on no button does nothing.
  click(win, host.querySelector('.projects-title'));
  click(win, panelOf(host, 'p2').querySelector('.project-name'));

  // Closing the tab takes the page down with it: a later broadcast
  // finds no page, and the row opens a fresh one.
  click(win, win.document.querySelector('.chat-tab.content-tab .chat-tab-close'));
  assert.strictEqual(projectsTabs(win).length, 0);
  send(win, {type: 'projects', projects: [second]});
  send(win, {type: 'projectSaved', id: 'p2', requestId: 'project-save-9'});
  send(win, {type: 'projectError', requestId: 'project-save-9', text: 'late'});
  const reopened = openProjects(win);
  assert.ok(panelOf(reopened, 'p2'));
  // The fresh page numbers its saves on from the closed one's, so an
  // answer still on its way to that one is not taken for its own.
  click(win, reopened.querySelector('.projects-new-btn'));
  const draft = newPanel(reopened);
  fill(win, draft, '.project-name', 'Later');
  press(win, draft, 'project-save');
  send(win, {type: 'projectSaved', id: 'p1', requestId: save.requestId});
  assert.strictEqual(projectsTabs(win).length, 1, 'the page stays open');
  assert.ok(!draft.hidden);
});

/**
 * A project's panel with `p1` in it, and what its saves do: `saved()`
 * the project of the last save sent, `changed()` what that save says
 * it changes, `refuse()` the daemon's refusal of it, `answered()` the
 * daemon's answer to it, `accept(stored)` that answer followed by its
 * list, `p1` as *stored*.
 */
function savingPanel() {
  const {win, posted} = openPage();
  const first = project('p1', 'Paper', {settings: {max_budget: 7}});
  const list = stored => send(win, {type: 'projects', projects: [stored]});
  list(first);
  const panel = panelOf(openProjects(win), 'p1');
  const sent = () => lastMsg(posted, 'saveProject');
  const answer = type =>
    send(win, {type, id: 'p1', requestId: sent().requestId, text: 'No.'});
  const answered = () => answer('projectSaved');
  const accept = stored => {
    answered();
    list(stored);
  };
  return {
    win,
    panel,
    first,
    list,
    answered,
    accept,
    refuse: () => answer('projectError'),
    saved: () => plain(sent().project),
    changed: () => plain(sent().changed),
    saves: () => ofType(posted, 'saveProject'),
  };
}

test('a save sends the name and the description as the daemon last sent them unless the user edited them: the box of a form with unsaved edits is not repainted, and its old text undid another page\u2019s rename', () => {
  const {win, panel, first, list, accept, saved, saves} = savingPanel();
  const texts = () => [saved().name, saved().description];

  // A description typed, then another page's rename.
  fill(win, panel, '.project-description', 'typed here');
  const renamed = Object.assign({}, first, {name: 'Paper v2'});
  list(renamed);
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper');
  press(win, panel, 'project-save');
  assert.deepStrictEqual(texts(), ['Paper v2', 'typed here']);
  const described = Object.assign({}, renamed, {description: 'typed here'});
  accept(described);

  // A name typed, then another page's description.
  fill(win, panel, '.project-name', ' Paper v3 ');
  const theirs = Object.assign({}, described, {description: 'theirs'});
  list(theirs);
  press(win, panel, 'project-save');
  assert.deepStrictEqual(texts(), ['Paper v3', 'theirs']);
  // A second Save before the first is answered sends the typed name
  // again, not the one of the list that does not have it yet.
  const before = saves();
  press(win, panel, 'project-save');
  const after = saves();
  assert.strictEqual(after.length, before.length + 1, 'the second Save is sent');
  assert.notStrictEqual(
    after[after.length - 1].requestId,
    before[before.length - 1].requestId,
    'under a request id of its own',
  );
  assert.deepStrictEqual(texts(), ['Paper v3', 'theirs']);
  const third = Object.assign({}, theirs, {name: 'Paper v3'});
  accept(third);

  // A setting alone set: both texts are the daemon's.
  fill(win, panel, '.project-max-budget', '9');
  const fourth = Object.assign({}, third, {name: 'Paper v4', description: ''});
  list(fourth);
  press(win, panel, 'project-save');
  assert.deepStrictEqual(
    [texts(), saved().settings.max_budget],
    [['Paper v4', ''], 9],
  );
});

test('a field a save carried is no unsaved edit once the daemon took the save, whatever was typed while it was out: it follows the settings again and the next save does not send it; one edited again meanwhile, or of a save refused, stays an edit', () => {
  const {win, panel, first, list, accept, refuse, saved} = savingPanel();
  const budget = panel.querySelector('.project-max-budget');
  const product = max_budget =>
    send(win, {
      type: 'configData',
      config: Object.assign({}, CONFIG, {max_budget}),
      apiKeys: KEYS,
    });

  // The budget set to the product's 25, which the daemon keeps as no
  // override; a description typed while that save is out.  The
  // product's budget is raised: the project follows it, and its next
  // save does not pin it to the 25 the box showed.
  fill(win, panel, '.project-max-budget', '25');
  press(win, panel, 'project-save');
  fill(win, panel, '.project-description', 'typed after Save');
  const following = Object.assign({}, first, {settings: {}});
  accept(following);
  product(55);
  assert.strictEqual(budget.value, '55');
  press(win, panel, 'project-save');
  assert.deepStrictEqual(saved(), {
    name: 'Paper',
    description: 'typed after Save',
    settings: {api_keys: {}},
    id: 'p1',
  });
  const described = Object.assign({}, following, {
    description: 'typed after Save',
  });
  accept(described);

  // The budget set and saved, and set again while that save is out:
  // the second value is an edit still.
  fill(win, panel, '.project-max-budget', '30');
  press(win, panel, 'project-save');
  fill(win, panel, '.project-max-budget', '40');
  accept(Object.assign({}, described, {settings: {max_budget: 30}}));
  product(60);
  assert.strictEqual(budget.value, '40');
  press(win, panel, 'project-save');
  assert.strictEqual(saved().settings.max_budget, 40);
  const forty = Object.assign({}, described, {settings: {max_budget: 40}});
  accept(forty);

  // A save the daemon refuses: what it carried and what was typed
  // while it was out are both edits still.
  fill(win, panel, '.project-max-budget', '12');
  press(win, panel, 'project-save');
  fill(win, panel, '.project-description', 'second thoughts');
  refuse();
  product(70);
  list(forty);
  assert.strictEqual(budget.value, '12');
  press(win, panel, 'project-save');
  assert.deepStrictEqual(
    [saved().description, saved().settings.max_budget],
    ['second thoughts', 12],
  );
  // Cancel drops the edits of the save that is out with the rest.
  press(win, panel, 'project-cancel');
  assert.deepStrictEqual(
    [budget.value, panel.querySelector('.project-description').value],
    ['40', 'typed after Save'],
  );
  product(80);
  assert.strictEqual(budget.value, '40', 'the project\u2019s own budget');
  list(following);
  assert.strictEqual(budget.value, '80', 'no edit is left: the panel follows');
});

test('between the daemon\u2019s answer to a save and the list that has it, the panel\u2019s project is what that save sent: a Save sends it again with the new edits, not the old name and settings, a repaint for the settings keeps it, and Cancel drops only what was typed since', () => {
  const {win, panel, first, list, answered, accept, saved} = savingPanel();
  const budget = panel.querySelector('.project-max-budget');
  const shown = () =>
    ['.project-name', '.project-description', '.project-max-budget'].map(
      selector => panel.querySelector(selector).value,
    );
  fill(win, panel, '.project-name', 'Paper v2');
  fill(win, panel, '.project-max-budget', '42');
  press(win, panel, 'project-save');
  fill(win, panel, '.project-description', 'typed after Save');
  answered();
  send(win, {
    type: 'configData',
    config: Object.assign({}, CONFIG, {max_budget: 55}),
    apiKeys: KEYS,
  });
  assert.strictEqual(budget.value, '42');
  press(win, panel, 'project-save');
  assert.deepStrictEqual(saved(), {
    name: 'Paper v2',
    description: 'typed after Save',
    settings: {api_keys: {}, max_budget: 42},
    id: 'p1',
  });

  // The list of the first save comes while the second is out; a field
  // edited again after the second was sent is an edit when its answer
  // comes, and goes with a Save pressed before its list.
  const second = Object.assign({}, first, {
    name: 'Paper v2',
    settings: {max_budget: 42},
  });
  list(second);
  fill(win, panel, '.project-max-budget', '43');
  answered();
  press(win, panel, 'project-save');
  assert.deepStrictEqual(
    [saved().name, saved().settings.max_budget],
    ['Paper v2', 43],
  );

  // Once the list has a save, what the save carried is no edit: the
  // name follows another page\u2019s rename.
  const third = Object.assign({}, second, {
    description: 'typed after Save',
    settings: {max_budget: 43},
  });
  accept(third);
  fill(win, panel, '.project-description', 'last');
  list(Object.assign({}, third, {name: 'Theirs'}));
  press(win, panel, 'project-save');
  assert.deepStrictEqual(saved(), {
    name: 'Theirs',
    description: 'last',
    settings: {api_keys: {}, max_budget: 43},
    id: 'p1',
  });

  // Cancel pressed between the answer and its list drops what was
  // typed since the save was sent, and nothing the daemon took: the
  // panel shows the save, a repaint for the settings too, and the
  // next Save sends it, not the name and the budget from before.
  fill(win, panel, '.project-name', 'Paper v3');
  fill(win, panel, '.project-max-budget', '44');
  press(win, panel, 'project-save');
  fill(win, panel, '.project-description', 'draft');
  fill(win, panel, '.project-max-budget', '45');
  answered();
  press(win, panel, 'project-cancel');
  assert.deepStrictEqual(shown(), ['Paper v3', 'last', '44']);
  send(win, {
    type: 'configData',
    config: Object.assign({}, CONFIG, {max_budget: 56}),
    apiKeys: KEYS,
  });
  assert.deepStrictEqual(shown(), ['Paper v3', 'last', '44']);
  fill(win, panel, '.project-description', 'final');
  press(win, panel, 'project-save');
  assert.deepStrictEqual(saved(), {
    name: 'Paper v3',
    description: 'final',
    settings: {api_keys: {}, max_budget: 44},
    id: 'p1',
  });
});

test('the save of a project names what it changes, for the daemon to keep the rest as it has it stored: what the user left alone is sent as the page has it, which another page\u2019s save has made old; a save names what the saves before it changed as well, until the daemon confirms one', () => {
  const page = savingPanel();
  const {win, panel, first, list, answered, accept, refuse, saved, changed} = page;
  const budget = value => fill(win, panel, '.project-max-budget', value);
  const save = () => press(win, panel, 'project-save');
  const keyBox = name => 'input[data-key="' + name + '_API_KEY"]';

  // Another page renamed the project and the list that says so is on
  // its way: the budget set here goes with the old name, not named.
  budget('9');
  save();
  const request = page.saves().pop();
  assert.deepStrictEqual(plain(request), {
    type: 'saveProject',
    project: {
      name: 'Paper',
      description: '',
      settings: {max_budget: 9, api_keys: {}},
      id: 'p1',
    },
    requestId: request.requestId,
    changed: ['settings.max_budget'],
  });
  const theirs = Object.assign({}, first, {name: 'Theirs'});
  list(theirs);
  accept(Object.assign({}, theirs, {settings: {max_budget: 9}}));
  assert.strictEqual(panel.querySelector('.project-name').value, 'Theirs');

  // Each kind of change: a text, a setting dropped, one set, a key.  A
  // key box emptied changes nothing in a project that has no such key.
  fill(win, panel, '.project-name', ' Mine ');
  fill(win, panel, '.project-description', 'typed');
  budget('');
  setBox(win, panel, 'use_memory', true);
  fill(win, panel, keyBox('GEMINI'), ' g-proj ');
  fill(win, panel, keyBox('ANTHROPIC'), '');
  save();
  assert.deepStrictEqual(changed(), [
    'name',
    'description',
    'settings.max_budget',
    'settings.use_memory',
    'api_keys.GEMINI_API_KEY',
  ]);
  const settings = {use_memory: true, api_keys: {GEMINI_API_KEY: 'g-proj'}};
  const mine = project('p1', 'Mine', {description: 'typed', settings});
  accept(mine);
  // A text typed as it is names nothing; a key the project has, emptied, does.
  fill(win, panel, '.project-name', 'Mine');
  save();
  assert.deepStrictEqual(changed(), []);
  answered();
  fill(win, panel, keyBox('GEMINI'), '');
  save();
  assert.deepStrictEqual(changed(), ['api_keys.GEMINI_API_KEY']);
  accept(Object.assign({}, mine, {settings: {use_memory: true}}));

  // A field set back to what the panel\u2019s project has while its save is
  // out is named still (the daemon has the other value once it took
  // that save), and so is what a save changed that the daemon refused,
  // the connection dropped under, or Cancel let go of.
  budget('12');
  save();
  budget('');
  save();
  assert.deepStrictEqual(
    [saved().settings, changed()],
    [{use_memory: true, api_keys: {}}, ['settings.max_budget']],
  );
  refuse();
  fill(win, panel, '.project-description', 'again');
  save();
  assert.deepStrictEqual(changed(), ['settings.max_budget', 'description']);
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  send(win, {type: 'daemonStatus', connected: true});
  save();
  press(win, panel, 'project-cancel');
  fill(win, panel, '.project-name', 'Ours');
  save();
  assert.deepStrictEqual(
    [saved().description, changed()],
    ['typed', ['settings.max_budget', 'description', 'name']],
  );
  // The daemon\u2019s answer: the panel\u2019s project is as that save sent it.
  answered();
  fill(win, panel, '.project-description', 'last');
  save();
  assert.deepStrictEqual(changed(), ['description']);
});

test('a new project\u2019s form is locked while its create is on its way: a second Save sends nothing and no field takes an edit, Cancel stays; a refusal opens it for another try, and so do an older daemon\u2019s \u201cunknown command\u201d and a dropped connection', () => {
  const {win, posted} = openPage();
  const host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  const controls = Array.from(
    panel.querySelectorAll('input, textarea, select, button'),
  );
  /** The class of every control of the form the browser lets the user work. */
  const open = () => controls.filter(c => !c.disabled).map(c => c.className);
  fill(win, panel, '.project-name', 'Paper');
  assert.strictEqual(open().length, controls.length);

  // A double click on Save: one create, not two projects.
  press(win, panel, 'project-save');
  press(win, panel, 'project-save');
  assert.strictEqual(ofType(posted, 'saveProject').length, 1);
  // The answer closes the page with what the form shows, so nothing is
  // let into it meanwhile: every control but Cancel is disabled, and a
  // click that reaches a disabled button all the same runs nothing.
  assert.deepStrictEqual(open(), ['config-update-btn project-cancel']);
  const pin = panel.querySelector('.project-pin-btn');
  press(win, panel, 'project-pin-btn');
  assert.strictEqual(pin.getAttribute('aria-pressed'), 'false');

  // The daemon refuses the create: the form is open again, and Save
  // sends it once more.
  send(win, {
    type: 'projectError',
    requestId: lastMsg(posted, 'saveProject').requestId,
    text: 'The disk is full.',
  });
  assert.strictEqual(
    panel.querySelector('.project-error').textContent,
    'The disk is full.',
  );
  assert.strictEqual(open().length, controls.length);
  fill(win, panel, '.project-description', 'Second try');
  press(win, panel, 'project-save');
  const retry = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(
    [ofType(posted, 'saveProject').length, retry.project.description, 'id' in retry.project],
    [2, 'Second try', false],
  );
  assert.deepStrictEqual(open(), ['config-update-btn project-cancel']);

  // A daemon that predates projects (one updated on disk and not yet
  // restarted serves this page) does not know the command.  Its answer
  // names no panel: the one that awaits an answer gets it, and the form
  // is open again.
  send(win, {type: 'error', text: 'Unknown command: saveProject'});
  assert.strictEqual(
    panel.querySelector('.project-error').textContent,
    'Unknown command: saveProject',
  );
  assert.strictEqual(open().length, controls.length);
  press(win, panel, 'project-save');
  assert.strictEqual(ofType(posted, 'saveProject').length, 3);
  assert.deepStrictEqual(open(), ['config-update-btn project-cancel']);
  // Any other error leaves the create on its way.
  send(win, {type: 'error', text: 'The update failed.'});
  assert.deepStrictEqual(open(), ['config-update-btn project-cancel']);

  // The connection drops before the daemon's answer, which comes on no
  // other: the form says so and is open again, as it was sent.  The
  // daemon made the project all the same: the list the page is sent
  // once it is connected again has it, under the form.
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  assert.strictEqual(panel.querySelector('.project-error').textContent, UNCONFIRMED);
  assert.strictEqual(open().length, controls.length);
  send(win, {type: 'daemonStatus', connected: true});
  send(win, {
    type: 'projects',
    projects: [project('p1', 'Paper', {description: 'Second try'})],
  });
  assert.ok(panelOf(host, 'p1'));
  assert.ok(!panel.querySelector('.project-error').hidden);
  assert.strictEqual(panel.querySelector('.project-description').value, 'Second try');
  // The form makes another project when the user says so, and the
  // answer to that one create closes the page.
  fill(win, panel, '.project-name', 'Paper 2');
  press(win, panel, 'project-save');
  const last = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(
    [ofType(posted, 'saveProject').length, last.project.name],
    [4, 'Paper 2'],
  );
  send(win, {type: 'projectSaved', id: 'p2', requestId: last.requestId});
  assert.strictEqual(projectsTabs(win).length, 0);
});

test('a setting left as it is follows the product\u2019s settings while the panel has unsaved edits, and Save does not send it; one the user set is kept and sent', () => {
  // The page is opened, and a name typed, before the daemon has sent
  // its settings: the form is blank until they come.
  const {win, posted} = makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['projects.js'],
    sourceUrl: SOURCE_URLS,
  });
  windows.push(win);
  const host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  const budget = panel.querySelector('.project-max-budget');
  const anthropic = panel.querySelector('input[data-key="ANTHROPIC_API_KEY"]');
  fill(win, panel, '.project-name', 'Paper');
  const folder = folderButton(panel);
  assert.deepStrictEqual(
    [budget.value, boxes(panel).compaction, shown(folder)],
    ['', false, ''],
  );
  send(win, {type: 'configData', config: CONFIG, apiKeys: KEYS});
  assert.strictEqual(panel.querySelector('.project-name').value, 'Paper');
  assert.deepStrictEqual(
    [budget.value, boxes(panel).compaction, anthropic.value, shown(folder)],
    ['25', true, 'sk-product', '/work/ws'],
  );

  // The user sets the folder, the budget, a check box and a key, and
  // switches a sound off and on again; then the product's settings
  // change, a key rotated and the default folder moved among them:
  // what the user set stays and the rest follows.
  const changed = {
    type: 'configData',
    config: Object.assign({}, CONFIG, {max_budget: 99, compaction: false}),
    apiKeys: {ANTHROPIC_API_KEY: 'sk-rotated', GEMINI_API_KEY: 'g-product'},
  };
  const movedTo = {type: 'workDirChanged', workDir: '/work/moved'};
  pickIn(win, folder, '/work/other');
  fill(win, panel, '.project-max-budget', '7');
  setBox(win, panel, 'use_memory', true);
  setBox(win, panel, 'finish_sound', false);
  setBox(win, panel, 'finish_sound', true);
  fill(win, panel, 'input[data-key="GEMINI_API_KEY"]', 'g-proj');
  send(win, changed);
  send(win, movedTo);
  assert.deepStrictEqual(
    [
      budget.value,
      boxes(panel).use_memory,
      boxes(panel).compaction,
      anthropic.value,
      shown(folder),
    ],
    ['7', true, false, 'sk-rotated', '/work/other'],
  );
  // Save sends what the user set.  A setting left alone is not sent,
  // as the page has it or otherwise (the model the panel shows is the
  // Settings sheet's, and stays the sheet's): the page hears of no
  // change made elsewhere, and the daemon would keep the older value as
  // the project's own.  Nor is the sound, this browser's choice again.
  press(win, panel, 'project-save');
  const create = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(plain(create.project.settings), {
    default_work_dir: '/work/other',
    max_budget: 7,
    use_memory: true,
    api_keys: {GEMINI_API_KEY: 'g-proj'},
  });
  // The settings change while the save is out, and the daemon refuses
  // it: the form is an edit again, in which what was left alone
  // follows them.
  send(win, {type: 'configData', config: CONFIG, apiKeys: KEYS});
  assert.strictEqual(boxes(panel).compaction, false, 'as it was sent');
  send(win, {type: 'projectError', requestId: create.requestId, text: 'The disk is full.'});
  assert.deepStrictEqual(
    [budget.value, boxes(panel).use_memory, boxes(panel).compaction, anthropic.value],
    ['7', true, true, 'sk-product'],
  );

  // A project's panel: what the project overrides is sent as it is
  // stored, what it leaves to the product follows while its description
  // is edited and is not sent: the model and the folder it shows are
  // the Settings sheet's, written out, and no settings of the project.
  // A budget box the user empties gives the budget back to the product.
  const other = openPage();
  const settings = {max_budget: 7, api_keys: {GEMINI_API_KEY: 'g-own'}};
  send(other.win, {type: 'projects', projects: [project('p1', 'Paper', {settings})]});
  const own = panelOf(openProjects(other.win), 'p1');
  fill(other.win, own, '.project-description', 'typed here');
  send(other.win, changed);
  send(other.win, movedTo);
  send(other.win, {type: 'models', models: MODELS, selected: 'steady'});
  assert.deepStrictEqual(
    [
      boxes(own).compaction,
      own.querySelector('input[data-key="ANTHROPIC_API_KEY"]').value,
      shown(folderButton(own)),
      shown(modelButton(own)),
    ],
    [false, 'sk-rotated', '/work/moved', 'steady'],
  );
  press(other.win, own, 'project-save');
  assert.deepStrictEqual(plain(lastMsg(other.posted, 'saveProject').project), {
    id: 'p1',
    name: 'Paper',
    description: 'typed here',
    settings,
  });
  fill(other.win, own, '.project-max-budget', '');
  press(other.win, own, 'project-save');
  assert.deepStrictEqual(plain(lastMsg(other.posted, 'saveProject').project.settings), {
    api_keys: {GEMINI_API_KEY: 'g-own'},
  });
});

// The clips of the chat sounds, as the daemon's voice config names
// them: the two there were before there was a choice, and the others
// by their clip name.
const SEND_CLIP = '/media/chat-send.mp3?v=abc123';
const FINISH_CLIP = '/media/chat-receive.mp3?v=abc123';

/** The URL the voice config gives the clip `name`. */
function clipUrl(name) {
  return '/media/sound-' + name + '.mp3?v=abc123';
}

/**
 * A page that plays the chat sounds (kissSounds.js keeps this
 * browser's choice for each) on the recording players of
 * speech_helpers: `players` lists them as the page makes them.
 */
function openSoundPage() {
  let players;
  const page = openPage(['projects.js', 'kissSounds.js'], false, win => {
    const soundUrls = {};
    for (const name of ['send-pop', 'receive-bell', 'receive-chime', 'receive-marimba'])
      soundUrls[name] = clipUrl(name);
    win.__VOICE__ = {
      chatSendAudioUrl: SEND_CLIP,
      chatReceiveAudioUrl: FINISH_CLIP,
      soundUrls,
    };
    players = installAudio(win);
  });
  return Object.assign(page, {players});
}

/**
 * What the "Sounds" of `panel` shows: whether a message sent sounds
 * and which sound, the same for a chat finished, and the volume as
 * the slider and the text beside it have it.
 */
function soundsShown(panel) {
  return [
    boxes(panel).send_sound,
    soundList(panel, 'send_sound').value,
    boxes(panel).finish_sound,
    soundList(panel, 'finish_sound').value,
    volumeSlider(panel).value + ' ' + panel.querySelector('.project-volume-value').textContent,
  ];
}

/**
 * What a row of a "Sounds" group is made of: what its box says, the
 * name and the sounds of its list, and the name of its button.
 */
function soundRow(row) {
  const [box, list] = row.querySelectorAll('label');
  return [
    box.textContent.trim(),
    list.querySelector('.kiss-sr-only').textContent,
    Array.from(list.querySelector('select').options, o => o.value + ' ' + o.textContent),
    row.querySelector('button').getAttribute('aria-label'),
  ];
}

/** Untick the ticked box `id` of the Settings sheet, as the user does. */
function untickSheetBox(win, id) {
  const box = byId(win, id);
  assert.ok(box.checked, id + ' starts ticked');
  click(win, box);
  assert.ok(!box.checked, id + ' is unticked');
}

/** Press Save in the panel of project `id`; the settings it sends. */
function savedSettings(page, host, id) {
  press(page.win, panelOf(host, id), 'project-save');
  return plain(lastMsg(page.posted, 'saveProject').project.settings);
}

/** What the last save sent says it changes, by name. */
function savedChanges(page) {
  return plain(lastMsg(page.posted, 'saveProject').changed).sort();
}

test('a panel\u2019s "Sounds" and "Notifications" fold like the groups of the keys; "Sounds" shows for each chat sound the project\u2019s own choice (whether it plays, which sound) and the project\u2019s volume, else this browser\u2019s; a project saved with the one box there was shows that choice in both boxes; Save stores what differs from the browser, and names as changed what the user set, not what the page leaves out or renames on its own', () => {
  const page = openSoundPage();
  const {win} = page;
  send(win, {
    type: 'projects',
    projects: [
      project('plain', 'Plain'),
      project('own', 'Own', {
        settings: {
          send_sound: true,
          finish_sound: false,
          send_sound_choice: 'pop',
          finish_sound_choice: 'bell',
          sound_volume: 40,
        },
      }),
      // Saved when one box stood for both sounds; the last was given
      // a box of its own for one of them since.
      project('old-quiet', 'Old quiet', {settings: {victory_sound: false}}),
      project('old-loud', 'Old loud', {settings: {victory_sound: true}}),
      project('old-mixed', 'Old mixed', {
        settings: {victory_sound: true, finish_sound: false},
      }),
      // Saved by a page that has a sound this one has not got.
      project('newer', 'Newer', {settings: {finish_sound_choice: 'gong'}}),
    ],
  });
  const host = openProjects(win);
  const plainPanel = panelOf(host, 'plain');

  // The two groups are folded, and fold like the groups of the keys.
  for (const title of ['Sounds', 'Notifications']) {
    const {toggle, body} = subpanel(plainPanel, title);
    const state = () => [
      toggle.getAttribute('aria-expanded'),
      toggle.classList.contains('expanded'),
      body.hidden,
    ];
    assert.strictEqual(toggle.tagName, 'BUTTON');
    assert.ok(toggle.querySelector('svg.config-subpanel-chevron'));
    assert.deepStrictEqual(state(), ['false', false, true], title);
    click(win, toggle);
    assert.deepStrictEqual(state(), ['true', true, false], title);
    click(win, toggle);
    assert.deepStrictEqual(state(), ['false', false, true], title);
  }
  // "Sounds" has the volume, then the rows of the Settings sheet's for
  // the two chat sounds: a box, the sounds to choose from, and a
  // button that plays the one listed.
  const sounds = subpanel(plainPanel, 'Sounds').body;
  const slider = volumeSlider(plainPanel);
  assert.strictEqual(slider.closest('label').firstChild.textContent, 'Volume');
  assert.deepStrictEqual(
    [slider.type, slider.min, slider.max, slider.step],
    ['range', '0', '100', '5'],
  );
  const rows = Array.from(sounds.querySelectorAll('.config-sound-row'), soundRow);
  assert.deepStrictEqual(rows[0], [
    'Message sent',
    'Sound of a message sent',
    ['classic Classic', 'pop Pop', 'drop Drop', 'tap Tap', 'step Step'],
    'Play the sound of a message sent',
  ]);
  assert.deepStrictEqual(
    rows,
    all(win, '#sounds-body .config-sound-row').slice(0, 2).map(soundRow),
    'as the Settings sheet has them',
  );

  // This browser plays both sounds, the classic ones, as loud as the
  // clips are: what a project that has no say shows.
  const shownIn = id => soundsShown(panelOf(host, id));
  assert.deepStrictEqual(shownIn('plain'), [true, 'classic', true, 'classic', '100 100%']);
  assert.deepStrictEqual(shownIn('own'), [true, 'pop', false, 'bell', '40 40%']);
  assert.deepStrictEqual(
    ['old-quiet', 'old-loud', 'old-mixed'].map(id => shownIn(id).filter(on => on === !!on)),
    [
      [false, false],
      [true, true],
      [true, false],
    ],
  );
  // A sound this page has not got is not what the chats of the project
  // play: the list shows this browser's.
  assert.deepStrictEqual(shownIn('newer'), [true, 'classic', true, 'classic', '100 100%']);

  // Saved again, a project silenced with the one box stays silent for
  // both sounds, each under its own name.
  fill(win, panelOf(host, 'old-quiet'), '.project-description', 'No sounds');
  assert.deepStrictEqual(savedSettings(page, host, 'old-quiet'), {
    send_sound: false,
    finish_sound: false,
    api_keys: {},
  });
  // The user changed the description, and that is all the save names:
  // the daemon keeps the one box, which reads as the two sent.
  assert.deepStrictEqual(savedChanges(page), ['description']);
  // One given the sounds with the one box, and one sound taken from
  // it now: that is all it differs in from this browser.
  setBox(win, panelOf(host, 'old-loud'), 'send_sound', false);
  assert.deepStrictEqual(savedSettings(page, host, 'old-loud'), {
    send_sound: false,
    api_keys: {},
  });
  assert.deepStrictEqual(savedChanges(page), ['settings.send_sound']);
  assert.deepStrictEqual(savedSettings(page, host, 'old-mixed'), {
    finish_sound: false,
    api_keys: {},
  });
  assert.deepStrictEqual(savedChanges(page), []);
  // A sound picked and a volume set are the project's own; the text
  // beside the slider follows it as it moves.
  pickOption(win, soundList(plainPanel, 'finish_sound'), 'bell');
  setVolume(win, plainPanel, 55);
  assert.strictEqual(plainPanel.querySelector('.project-volume-value').textContent, '55%');
  assert.deepStrictEqual(savedSettings(page, host, 'plain'), {
    finish_sound_choice: 'bell',
    sound_volume: 55,
    api_keys: {},
  });
  const listAndVolume = ['settings.finish_sound_choice', 'settings.sound_volume'];
  assert.deepStrictEqual(savedChanges(page), listAndVolume);
  // Set to what this browser plays anyway, a choice is the project's
  // no more: Save leaves it out, as it does the box that says what the
  // browser's does.
  const own = panelOf(host, 'own');
  pickOption(win, soundList(own, 'finish_sound'), 'classic');
  setVolume(win, own, 100);
  assert.deepStrictEqual(savedSettings(page, host, 'own'), {
    send_sound_choice: 'pop',
    finish_sound: false,
    api_keys: {},
  });
  // The box left out was not touched, so the save does not name it:
  // what another page saved for it since stays (the list that says so
  // may still be on its way).
  assert.deepStrictEqual(savedChanges(page), listAndVolume);
  // A sound this page has not got is kept for the pages that have it.
  fill(win, panelOf(host, 'newer'), '.project-description', 'Kept');
  assert.deepStrictEqual(savedSettings(page, host, 'newer'), {
    finish_sound_choice: 'gong',
    api_keys: {},
  });
  assert.deepStrictEqual(savedChanges(page), ['description']);
});

test('the button of a row of "Sounds" plays the sound the row lists as loud as the panel\u2019s slider says; a panel follows the sounds of this browser as they change, in the Settings sheet or in another page; a page that plays no sounds lists none', () => {
  const page = openSoundPage();
  const {win, players} = page;
  send(win, {
    type: 'projects',
    projects: [
      project('plain', 'Plain'),
      project('own', 'Own', {settings: {finish_sound_choice: 'bell', sound_volume: 40}}),
      project('follower', 'Follower'),
    ],
  });
  const host = openProjects(win);
  const [plainPanel, own, follower] = ['plain', 'own', 'follower'].map(id => panelOf(host, id));
  const play = (panel, sound) =>
    click(win, panel.querySelector('.project-sound-preview[data-sound="' + sound + '"]'));
  // What the page played since the last look: [clip, volume, plays].
  const heard = () => players.splice(0).map(p => [p.src, p.volume, p.playCalls]);

  play(own, 'finish_sound');
  assert.deepStrictEqual(heard(), [[clipUrl('receive-bell'), 0.4, 1]]);
  // What the form shows is what is heard, saved or not.
  pickOption(win, soundList(own, 'finish_sound'), 'marimba');
  setVolume(win, own, 55);
  play(own, 'finish_sound');
  assert.deepStrictEqual(heard(), [[clipUrl('receive-marimba'), 0.55, 1]]);
  // A sound whose box is clear can be heard too.
  setBox(win, plainPanel, 'send_sound', false);
  play(plainPanel, 'send_sound');
  assert.deepStrictEqual(heard(), [[SEND_CLIP, 1, 1]]);
  assert.strictEqual(lastMsg(page.posted, 'saveProject'), null, 'a sound played saves nothing');

  // A box, a list and the slider of the Settings sheet's "Sounds": a
  // panel shows them at once for what its project has no say on.
  assert.deepStrictEqual(soundsShown(follower), [true, 'classic', true, 'classic', '100 100%']);
  untickSheetBox(win, 'cfg-send-sound');
  pickOption(win, byId(win, 'cfg-finish-sound-choice'), 'chime');
  byId(win, 'cfg-sounds-volume').value = '30';
  byId(win, 'cfg-sounds-volume').dispatchEvent(new win.Event('input', {bubbles: true}));
  assert.deepStrictEqual(soundsShown(follower), [false, 'classic', true, 'chime', '30 30%']);
  assert.deepStrictEqual(
    soundsShown(own),
    [false, 'classic', true, 'marimba', '55 55%'],
    'what the user set in a panel stays',
  );
  // Another page of the browser mutes "Chat finished".
  win.localStorage.setItem('kissFinishSound', 'off');
  win.dispatchEvent(
    new win.StorageEvent('storage', {key: 'kissFinishSound', storageArea: win.localStorage}),
  );
  assert.deepStrictEqual(soundsShown(follower), [false, 'classic', false, 'chime', '30 30%']);
  // A key of another page's that is no sound's paints nothing: the
  // question of a panel's Delete stays open.
  press(win, plainPanel, 'project-delete');
  win.localStorage.setItem('kissCompactMode', 'off');
  win.dispatchEvent(
    new win.StorageEvent('storage', {key: 'kissCompactMode', storageArea: win.localStorage}),
  );
  assert.ok(!plainPanel.querySelector('.project-confirm').hidden, 'BUG - the question went');
  press(win, plainPanel, 'project-delete-no');
  // A project that asks for the muted sound keeps that choice alone.
  setBox(win, follower, 'send_sound', true);
  assert.deepStrictEqual(savedSettings(page, host, 'follower'), {
    send_sound: true,
    api_keys: {},
  });

  // A browser that muted the one box there was shows both unticked.
  const muted = openSoundPage();
  muted.win.localStorage.setItem('kissVictorySound', 'off');
  muted.win.dispatchEvent(
    new muted.win.StorageEvent('storage', {
      key: 'kissVictorySound',
      storageArea: muted.win.localStorage,
    }),
  );
  const mutedHost = openProjects(muted.win);
  click(muted.win, mutedHost.querySelector('.projects-new-btn'));
  assert.deepStrictEqual(soundsShown(newPanel(mutedHost)), [
    false,
    'classic',
    false,
    'classic',
    '100 100%',
  ]);

  // A page without kissSounds.js makes no sound: its panels list none
  // and their buttons play nothing.
  const silent = openPage();
  const silentHost = openProjects(silent.win);
  click(silent.win, silentHost.querySelector('.projects-new-btn'));
  const bare = newPanel(silentHost);
  assert.deepStrictEqual(soundsShown(bare), [true, '', true, '', '100 100%']);
  assert.strictEqual(soundList(bare, 'send_sound').options.length, 0);
  click(silent.win, bare.querySelector('.project-sound-preview'));
});

// What the line under "Also notify on the desktop" says in a browser
// that has no notifications of the system, as jsdom.
const NO_SYSTEM_NOTICES = 'This browser has no notifications of the system.';

test('a panel\u2019s "Notifications" shows for each box the project\u2019s own choice, else this browser\u2019s, which it follows; Save stores what differs from the browser; the line under "Also notify on the desktop" says what the browser does about notifications of the system', () => {
  const page = openPage();
  const {win} = page;
  send(win, {
    type: 'projects',
    projects: [
      project('plain', 'Plain'),
      project('own', 'Own', {
        settings: {notify_finished: false, notify_question: false, notify_desktop: true},
      }),
      project('follower', 'Follower'),
    ],
  });
  const host = openProjects(win);
  const [plainPanel, own] = ['plain', 'own'].map(id => panelOf(host, id));
  const SETTINGS = ['notify_finished', 'notify_question', 'notify_desktop'];
  const notices = id => SETTINGS.map(setting => boxes(panelOf(host, id))[setting]);

  // The boxes of the Settings sheet's "Notifications" for the chats.
  const labels = Array.from(
    subpanel(plainPanel, 'Notifications').body.querySelectorAll('label'),
    label => label.textContent.trim(),
  );
  assert.deepStrictEqual(labels, [
    'Notify when a chat finishes',
    'Notify when a chat asks a question',
    'Also notify on the desktop',
  ]);
  assert.deepStrictEqual(
    labels,
    ['cfg-notify-finished', 'cfg-notify-question', 'cfg-notify-desktop'].map(id =>
      byId(win, id).closest('label').textContent.trim(),
    ),
  );
  // This browser is told of a chat that finished and of a question,
  // not on the desktop: what a project that has no say shows.
  assert.deepStrictEqual(notices('plain'), [true, true, false]);
  assert.deepStrictEqual(notices('own'), [false, false, true]);
  // The line under "Also notify on the desktop" is the box's
  // description, each panel's its own.  A project holds for every
  // browser that shows its chats, so the box can be ticked where this
  // browser has no such notifications.
  const describedBy = panel => {
    const box = panel.querySelector('input[data-setting="notify_desktop"]');
    assert.ok(!box.disabled);
    return win.document.getElementById(box.getAttribute('aria-describedby'));
  };
  for (const panel of [plainPanel, own]) {
    const note = describedBy(panel);
    assert.ok(panel.contains(note));
    assert.deepStrictEqual(
      [note.getAttribute('role'), note.hidden, note.textContent],
      ['status', false, NO_SYSTEM_NOTICES],
    );
  }
  assert.notStrictEqual(describedBy(plainPanel), describedBy(own));

  // What differs from this browser is the project's own.
  setBox(win, plainPanel, 'notify_finished', false);
  setBox(win, plainPanel, 'notify_desktop', true);
  assert.deepStrictEqual(savedSettings(page, host, 'plain'), {
    notify_finished: false,
    notify_desktop: true,
    api_keys: {},
  });
  // Set back to what this browser does anyway, a box is the project's
  // no more.
  setBox(win, plainPanel, 'notify_desktop', false);
  assert.deepStrictEqual(savedSettings(page, host, 'plain'), {
    notify_finished: false,
    api_keys: {},
  });
  setBox(win, own, 'notify_finished', true);
  assert.deepStrictEqual(savedSettings(page, host, 'own'), {
    notify_question: false,
    notify_desktop: true,
    api_keys: {},
  });

  // A box of the Settings sheet's "Notifications" unticked, here or in
  // another page of the browser: a panel shows it at once for what
  // its project has no say on.
  untickSheetBox(win, 'cfg-notify-question');
  assert.deepStrictEqual(notices('follower'), [true, false, false]);
  win.localStorage.setItem('kissNotifyFinished', 'off');
  win.dispatchEvent(
    new win.StorageEvent('storage', {key: 'kissNotifyFinished', storageArea: win.localStorage}),
  );
  assert.deepStrictEqual(notices('follower'), [false, false, false]);
  // A change of the page's session storage, which no other page
  // shares, is no change of the boxes (P261-5).
  win.localStorage.setItem('kissNotifyFinished', 'on');
  win.dispatchEvent(
    new win.StorageEvent('storage', {key: 'kissNotifyFinished', storageArea: win.sessionStorage}),
  );
  assert.deepStrictEqual(notices('follower'), [false, false, false]);
});

test('an older daemon\u2019s refusal of a read the page issues on its own is not shown as an error, nor taken for the answer to something else; the refusal of a read the user asked for is', () => {
  const {win, posted} = openPage([]);
  assert.strictEqual(ofType(posted, 'getProjects').length, 1, 'asked at start');
  const errors = () =>
    all(win, '#output div.ev.tr.err').map(banner => banner.textContent);
  // A promptlet add awaits the daemon's answer: an error that names no
  // command is taken for its refusal, by a daemon whose list (its
  // answer to `ready`) says nothing of a result for an add.
  send(win, {type: 'tricksData', tricks: [], userCount: 0});
  click(win, byId(win, 'tricks-btn'));
  typeInto(win, byId(win, 'tricks-add-input'), 'Be brief');
  click(win, byId(win, 'tricks-add-btn'));
  const addError = byId(win, 'tricks-add-error');

  // A daemon that predates Projects (one updated on disk and not yet
  // restarted serves this page) does not know the reads the page issues
  // on its own: the projects at start, the tags of the task on show.
  for (const read of ['getProjects', 'getTaskTags']) {
    send(win, {type: 'error', text: 'Unknown command: ' + read});
  }
  assert.deepStrictEqual(errors(), []);
  assert.ok(addError.hidden, 'the add is still awaiting its own answer');
  assert.ok(byId(win, 'chat-project-wrap').hidden, 'no project to offer');

  // The refusal of a read the user asked for (the task before the one
  // on show, by scrolling up) is shown in the chat that asked.
  send(win, {
    type: 'error',
    tabId: win._testApi.getActiveTabId(),
    text: 'Unknown command: getAdjacentTask',
  });
  assert.deepStrictEqual(errors(), ['Error: Unknown command: getAdjacentTask']);
  assert.ok(addError.hidden, 'an error of a chat answers no sheet');

  // The refusal of a command that is no read, and any other error, are
  // shown as before.
  send(win, {type: 'error', text: 'Unknown command: saveProject'});
  assert.strictEqual(errors()[1], 'Error: Unknown command: saveProject');
  assert.strictEqual(addError.textContent, 'Unknown command: saveProject');
  assert.ok(!addError.hidden);
  send(win, {type: 'error', text: 'getProjects: the disk is full'});
  assert.strictEqual(errors().length, 3);
});

test('a panel\u2019s "Default working directory" opens the folders under itself: the one it shows, the Settings sheet\u2019s and the ones selected so far, each once; a panel that names no folder shows the Settings sheet\u2019s, written out, and follows it; a pick is sent with Save and dropped by Cancel', () => {
  const {win, posted} = openPage();
  const paper = project('p1', 'Paper', {
    settings: {default_work_dir: '/work/paper'},
  });
  const site = project('p2', 'Site');
  send(win, {type: 'projects', projects: [paper, site]});
  const host = openProjects(win);
  const paperPanel = panelOf(host, 'p1');
  const paperBtn = folderButton(paperPanel);
  const siteBtn = folderButton(panelOf(host, 'p2'));
  const sheetBtn = byId(win, 'cfg-default-work-dir');
  const search = byId(win, 'model-search');
  const folders = () => listRows(win).map(rowName);
  const marked = () =>
    listRows(win)
      .filter(r => r.classList.contains('active'))
      .map(rowName);

  // Paper shows its own folder.  Site names none: its button shows the
  // Settings sheet's, as the sheet's own button does.
  assert.strictEqual(shown(paperBtn), '/work/paper');
  assert.strictEqual(shown(siteBtn), '/work/ws');
  assert.strictEqual(shown(sheetBtn), '/work/ws');

  // Paper's list, under its button: its folder first, marked, then the
  // sheet's and the ones selected so far, each once and whole in its
  // tooltip; then the two rows that open the folder dialog.
  click(win, paperBtn);
  assert.ok(listOpenUnder(win, paperBtn));
  assert.strictEqual(search.placeholder, 'Search folders...');
  assert.deepStrictEqual(folders(), [
    '/work/paper',
    '/work/ws',
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);
  assert.deepStrictEqual(marked(), ['/work/paper']);
  assert.deepStrictEqual(
    listRows(win).map(r => r.title),
    ['/work/paper', '/work/ws', '/work/other', '', ''],
  );
  // Searching narrows the folders, in any case of letters, and leaves
  // the two rows; Escape closes the list and nothing else.
  typeInto(win, search, 'OTH');
  assert.deepStrictEqual(folders(), [
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);
  typeInto(win, search, 'same');
  assert.deepStrictEqual(folders(), [CHOOSE_ROW, NEW_FOLDER_ROW]);
  key(win, search, 'Escape');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(win.document.activeElement, paperBtn);
  assert.strictEqual(projectsTabs(win).length, 1);
  // Site's list starts with the sheet's folder, the one it shows.
  click(win, siteBtn);
  assert.ok(listOpenUnder(win, siteBtn));
  assert.deepStrictEqual(folders(), [
    '/work/ws',
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);
  assert.deepStrictEqual(marked(), ['/work/ws']);
  click(win, siteBtn);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));

  // The sheet's folder moves (a Settings save, on any surface): Site
  // follows, Paper keeps its own and lists the sheet's after it.
  send(win, {type: 'workDirChanged', workDir: '/work/moved'});
  assert.strictEqual(shown(sheetBtn), '/work/moved');
  assert.strictEqual(shown(siteBtn), '/work/moved');
  assert.strictEqual(shown(paperBtn), '/work/paper');
  click(win, paperBtn);
  assert.deepStrictEqual(folders(), [
    '/work/paper',
    '/work/moved',
    '/work/ws',
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);

  // A pick closes the list, shows in the button and is the user's: the
  // sheet's folder has no say over it, and Cancel drops it.
  pressRow(win, '/work/other');
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(shown(paperBtn), '/work/other');
  assert.strictEqual(win.document.activeElement, paperBtn);
  send(win, {type: 'workDirChanged', workDir: '/work/ws'});
  assert.strictEqual(shown(paperBtn), '/work/other');
  assert.strictEqual(shown(siteBtn), '/work/ws');
  press(win, paperPanel, 'project-cancel');
  assert.strictEqual(shown(paperBtn), '/work/paper');

  // The folder of the Settings sheet is picked and sent like any
  // other; no chat and no default is given a folder.  The daemon
  // stores none for it (settings_overrides drops a value equal to the
  // product's), and the panel, with no folder of its own left, follows
  // the sheet.
  pickIn(win, paperBtn, '/work/ws');
  press(win, paperPanel, 'project-save');
  const save = lastMsg(posted, 'saveProject');
  assert.deepStrictEqual(plain(save.project.settings), {
    api_keys: {},
    default_work_dir: '/work/ws',
  });
  assert.strictEqual(lastMsg(posted, 'pickWorkDir'), null);
  assert.strictEqual(lastMsg(posted, 'setWorkDir'), null);
  send(win, {type: 'projectSaved', id: 'p1', requestId: save.requestId});
  send(win, {type: 'projects', projects: [project('p1', 'Paper'), site]});
  assert.strictEqual(shown(paperBtn), '/work/ws');
  send(win, {type: 'workDirChanged', workDir: '/work/moved'});
  assert.strictEqual(shown(paperBtn), '/work/moved');
  assert.ok(!/same as/i.test(host.textContent));
});

/** The folder dialog's last listing request. */
function dialogListing(posted) {
  const listings = ofType(posted, 'listDir').filter(m =>
    String(m.token).startsWith('picker:'),
  );
  return listings[listings.length - 1];
}

const folderDialogTest = test('the rows "New folder ..." and "Choose ..." of a panel\u2019s folder list pick its folder through the folder dialog, which can create one', async () => {
  const {win, posted} = openPage();
  const host = openProjects(win);
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  const folder = folderButton(panel);
  fill(win, panel, '.project-name', 'Paper');

  // "New folder ..." closes the list and opens the dialog.
  pickIn(win, folder, NEW_FOLDER_ROW);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  const dialog = byId(win, 'folder-picker');
  const newRow = dialog.querySelector('.folder-picker-new');
  const nameBox = dialog.querySelector('.folder-picker-new-name');
  const pathBox = dialog.querySelector('.folder-picker-input');
  const note = dialog.querySelector('.folder-picker-note');
  /** The daemon lists `path`, the folder the dialog asked for last. */
  const listed = path =>
    send(win, {
      type: 'dirListing',
      token: dialogListing(posted).token,
      path,
      entries: [],
    });
  assert.ok(!dialog.hidden);
  assert.strictEqual(
    byId(win, 'folder-picker-title').textContent,
    'Choose the Default Working Directory',
  );
  // It opens in the panel, right under the row of the button: a region
  // named by its title, with nothing modal about it.
  assert.deepStrictEqual(
    [
      dialog.getAttribute('role'),
      dialog.getAttribute('aria-labelledby'),
      dialog.previousElementSibling,
      panel.contains(dialog),
    ],
    ['region', 'folder-picker-title', folder.closest('.config-defaults-row'), true],
  );
  assert.strictEqual(win.document.querySelector('[aria-modal]'), null);
  assert.ok(!newRow.hidden, 'the New Folder row is open');
  await sleep(0);
  assert.strictEqual(win.document.activeElement, nameBox, 'and keeps the keyboard');
  // The dialog starts in the folder the button shows.
  assert.strictEqual(dialogListing(posted).path, '/work/ws');

  // Nothing is created before the folder is listed, or without a name.
  typeInto(win, nameBox, 'drafts');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  listed('/work/ws');
  typeInto(win, nameBox, '  ');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  assert.strictEqual(lastMsg(posted, 'fsAction'), null);

  typeInto(win, nameBox, 'drafts');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  const create = plain(lastMsg(posted, 'fsAction'));
  assert.deepStrictEqual(create, {
    type: 'fsAction',
    action: 'newFolder',
    path: '/work/ws',
    name: 'drafts',
    workDir: '/work/ws',
    tabId: win._testApi.getActiveTabId(),
    token: 'picker-new:2',
  });
  // A refusal is shown in the dialog, also when the folder was listed
  // again meanwhile; Enter in the box creates too.
  key(win, pathBox, 'Enter');
  send(win, {type: 'fsResult', token: create.token, error: 'drafts exists'});
  assert.strictEqual(note.textContent, 'drafts exists');
  assert.ok(!newRow.hidden);
  listed('/work/ws');
  typeInto(win, nameBox, 'drafts2');
  key(win, nameBox, 'a');
  key(win, nameBox, 'Enter');
  const retry = lastMsg(posted, 'fsAction');
  assert.deepStrictEqual([retry.name, retry.token], ['drafts2', 'picker-new:3']);
  // The answer to the earlier request is dropped; the one awaited steps
  // into the new folder, which Select Folder then picks.
  send(win, {type: 'fsResult', token: create.token, path: '/work/ws/drafts'});
  assert.strictEqual(dialogListing(posted).path, '/work/ws');
  send(win, {type: 'fsResult', token: retry.token, path: '/work/ws/drafts2'});
  assert.ok(newRow.hidden);
  assert.strictEqual(nameBox.value, '');
  assert.strictEqual(dialogListing(posted).path, '/work/ws/drafts2');
  // Nothing is created in the folder listed before while this one is
  // being listed, nor once its listing has failed.
  click(win, dialog.querySelector('.folder-picker-new-btn'));
  typeInto(win, nameBox, 'inside');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  send(win, {
    type: 'dirListing',
    token: dialogListing(posted).token,
    error: 'Permission denied',
  });
  click(win, dialog.querySelector('.folder-picker-new-create'));
  assert.strictEqual(lastMsg(posted, 'fsAction'), retry);
  key(win, pathBox, 'Enter');
  listed('/work/ws/drafts2');
  click(win, dialog.querySelector('.folder-picker-select'));
  assert.ok(dialog.hidden);
  assert.strictEqual(shown(folder), '/work/ws/drafts2');
  // The folder picked heads the button's list from now on.
  click(win, folder);
  assert.deepStrictEqual(listRows(win).map(rowName), [
    '/work/ws/drafts2',
    '/work/ws',
    '/work/other',
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);

  // "Choose ..." is no folder: the button shows what it showed, and
  // the dialog opens at that folder, its New Folder row folded.
  pressRow(win, CHOOSE_ROW);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.ok(!dialog.hidden);
  assert.strictEqual(shown(folder), '/work/ws/drafts2');
  assert.ok(newRow.hidden);
  assert.strictEqual(dialogListing(posted).path, '/work/ws/drafts2');
  await sleep(0);
  assert.strictEqual(
    win.document.activeElement,
    dialog.querySelector('.folder-picker-input'),
  );
  // The dialog's own New Folder button opens the row.  The user moves
  // on to another folder before the answer: neither a refusal nor the
  // folder made takes that folder's place.
  listed('/work/ws/drafts2');
  click(win, dialog.querySelector('.folder-picker-new-btn'));
  assert.ok(!newRow.hidden);
  typeInto(win, nameBox, 'late');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  const moved = lastMsg(posted, 'fsAction');
  click(win, dialog.querySelector('.folder-picker-up'));
  send(win, {type: 'fsResult', token: moved.token, error: 'late exists'});
  assert.strictEqual(note.textContent, '');
  const made = '/work/ws/drafts2/late';
  send(win, {type: 'fsResult', token: moved.token, path: made});
  assert.strictEqual(dialogListing(posted).path, '/work/ws');
  // Nor is a folder asked for and answered after the dialog closed
  // stepped into.
  listed('/work/ws');
  click(win, dialog.querySelector('.folder-picker-new-create'));
  const late = lastMsg(posted, 'fsAction');
  assert.strictEqual(late.path, '/work/ws');
  const listings = ofType(posted, 'listDir').length;
  click(win, dialog.querySelector('.folder-picker-cancel'));
  send(win, {type: 'fsResult', token: late.token, path: '/work/ws/late'});
  assert.ok(dialog.hidden);
  assert.strictEqual(ofType(posted, 'listDir').length, listings);
  assert.strictEqual(shown(folder), '/work/ws/drafts2', 'Cancel picks nothing');

  // The folder picked is an edit of the form: a broadcast keeps it, and
  // Save sends it.
  send(win, {type: 'projects', projects: []});
  press(win, panel, 'project-save');
  assert.strictEqual(
    lastMsg(posted, 'saveProject').project.settings.default_work_dir,
    '/work/ws/drafts2',
  );
});

test('the folder dialog open in a panel is no part of the panel\u2019s form: a path typed in it is no unsaved edit, an Escape in it closes it, the lock of a form being created leaves it in use, and it closes when its panel or its page goes', () => {
  const {win, posted} = openPage();
  send(win, {type: 'projects', projects: [project('p1', 'Paper')]});
  const host = openProjects(win);
  const paper = panelOf(host, 'p1');
  pickIn(win, folderButton(paper), CHOOSE_ROW);
  const dialog = byId(win, 'folder-picker');
  const pathBox = dialog.querySelector('.folder-picker-input');
  assert.ok(!dialog.hidden && paper.contains(dialog));
  // The panel still follows the daemon: nothing of it was edited.
  typeInto(win, pathBox, '/work/elsewhere');
  pathBox.dispatchEvent(new win.Event('change', {bubbles: true}));
  send(win, {type: 'projects', projects: [project('p1', 'Thesis')]});
  assert.strictEqual(paper.querySelector('.project-name').value, 'Thesis');
  assert.ok(!dialog.hidden, 'and the dialog stays open');
  // The page beside it stays in use: a press on the panel, or outside
  // the page, leaves it open.
  for (const el of [paper.querySelector('.project-name'), byId(win, 'output')]) {
    for (const type of ['pointerdown', 'mousedown', 'click'])
      el.dispatchEvent(new win.MouseEvent(type, {bubbles: true}));
  }
  assert.ok(!dialog.hidden, 'open after a press beside it');
  pathBox.focus();
  assert.strictEqual(key(win, pathBox, 'Escape'), false, 'the Escape is taken');
  assert.ok(dialog.hidden);
  assert.strictEqual(win.document.activeElement, folderButton(paper));
  // The project is deleted on another surface: the dialog closes with
  // its panel instead of staying open out of sight.
  pickIn(win, folderButton(paper), CHOOSE_ROW);
  send(win, {type: 'projects', projects: []});
  assert.deepStrictEqual([dialog.hidden, dialog.isConnected], [true, false]);

  // A form that is locked while its project is created locks its own
  // controls, not the dialog's.
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  fill(win, panel, '.project-name', 'Site');
  pickIn(win, folderButton(panel), CHOOSE_ROW);
  assert.ok(!dialog.hidden && panel.contains(dialog));
  // A Save pressed while a folder typed and selected is being checked
  // waits for it: the project is not created without that folder.
  const before = posted.length;
  typeInto(win, pathBox, '/work/site');
  click(win, dialog.querySelector('.folder-picker-select'));
  press(win, panel, 'project-save');
  assert.deepStrictEqual(ofType(posted.slice(before), 'saveProject'), []);
  assert.match(panel.querySelector('.project-error').textContent, /being checked/);
  // The connection drops and comes back meanwhile: the folder is asked
  // for again, still awaited.
  const asked = dialogListing(posted).token;
  send(win, {type: 'daemonStatus', connected: false, reconnecting: true});
  send(win, {type: 'daemonStatus', connected: true});
  assert.notStrictEqual(dialogListing(posted).token, asked);
  press(win, panel, 'project-save');
  assert.deepStrictEqual(ofType(posted.slice(before), 'saveProject'), []);
  send(win, {type: 'dirListing', token: dialogListing(posted).token, path: '/work/site', entries: []});
  assert.deepStrictEqual([shown(folderButton(panel)), dialog.hidden], ['/work/site', true]);
  pickIn(win, folderButton(panel), CHOOSE_ROW);
  press(win, panel, 'project-save');
  assert.strictEqual(lastMsg(posted, 'saveProject').project.settings.default_work_dir, '/work/site');
  assert.ok(panel.querySelector('.project-name').disabled, 'the form is locked');
  assert.strictEqual(dialog.querySelectorAll(':disabled').length, 0);
  // A folder selected meanwhile does not slip into the locked form:
  // the dialog stays open and says why, also when the folder was typed
  // and its listing comes after the lock.
  typeInto(win, pathBox, '/work/new');
  click(win, dialog.querySelector('.folder-picker-select'));
  send(win, {type: 'dirListing', token: dialogListing(posted).token, path: '/work/new', entries: []});
  assert.deepStrictEqual([shown(folderButton(panel)), dialog.hidden], ['/work/site', false]);
  assert.match(dialog.querySelector('.folder-picker-note').textContent, /being saved/);
  // The answer closes the page, and the dialog with it; the strip's
  // folder drop-down then opens it at the top of the chat, in use.
  const save = lastMsg(posted, 'saveProject');
  send(win, {type: 'projectSaved', id: 'p2', requestId: save.requestId});
  assert.deepStrictEqual([projectsTabs(win).length, dialog.hidden], [0, true]);
  pickWorkDir(win, CHOOSE);
  assert.deepStrictEqual(
    [dialog.hidden, dialog.parentNode.id, dialog.querySelectorAll(':disabled').length],
    [false, 'chat-panels', 0],
  );
});

test('the strip\u2019s project drop-down puts the chat in a project; the chat then runs in the project\u2019s default folder, on which the strip\u2019s folder drop-down is locked: a folder picked there has no say', () => {
  // No page script: the sidebar's row opens nothing, the rest works.
  const {win, posted, getState} = openPage([]);
  click(win, byId(win, 'projects-row'));
  assert.strictEqual(projectsTabs(win).length, 0);
  const wrap = byId(win, 'chat-project-wrap');
  const select = byId(win, 'chat-project');
  const folders = byId(win, 'chat-workdir');
  // What the strip shows of the folder drop-down is its button: the
  // tooltip is the button's.
  const foldersButton = stripButton(win, 'chat-workdir');
  /** The strip's folder drop-down shows `dir`, takes no pick and says why. */
  const locked = dir => {
    assert.strictEqual(currentDir(win), dir);
    assert.ok(folders.disabled);
    assert.strictEqual(
      foldersButton.title,
      'This chat runs in the default working directory of its project: ' + dir,
    );
  };
  assert.ok(wrap.hidden && byId(win, 'chat-project-sep').hidden, 'no project');
  assert.strictEqual(ofType(posted, 'getProjects').length, 1, 'asked at start');

  const paper = project('p1', 'Paper', {
    settings: {default_work_dir: '/work/paper', use_web_browser: false, max_budget: 7},
  });
  const site = project('p2', 'Site');
  send(win, {type: 'projects', projects: [paper, site], chatProjects: {}});
  assert.ok(!wrap.hidden && !byId(win, 'chat-project-sep').hidden);
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Paper', 'Site']);
  assert.strictEqual(select.value, '');
  assert.strictEqual(stripLabel(win, 'chat-project'), 'Default');
  // Task Info names the budget the chat's next task runs under: the
  // Settings sheet's for a chat in no project.
  const budget = byId(win, 'meta-max-budget');
  assert.strictEqual(budget.textContent, '$25.00');
  // In no project the chat runs in the folder picked in the strip.
  pickWorkDir(win, '/work/other');
  answerWorkDirCheck(win, posted, '/work/other');
  assert.strictEqual(lastMsg(posted, 'pickWorkDir').workDir, '/work/other');
  assert.strictEqual(currentDir(win), '/work/other');
  assert.ok(!folders.disabled);

  // A chat the daemon has not created yet: the page keeps the pick and
  // sends it with the chat's first task.
  pickOption(win, select, 'p1');
  assert.strictEqual(lastMsg(posted, 'setChatProject'), null);
  assert.strictEqual(stripLabel(win, 'chat-project'), 'Paper');
  const tabId = win._testApi.getActiveTabId();
  assert.deepStrictEqual(plain(getState().tabProjectPicks), {[tabId]: 'p1'});
  assert.strictEqual(budget.textContent, '$7.00', 'the budget of Paper');
  // The chat runs in the project's folder from now on, whatever was
  // picked for it in the strip, whose drop-down is locked on that
  // folder.  Nothing is asked of the daemon, whose default folder
  // stays as it is; a repaint of the projects changes nothing.
  locked('/work/paper');
  const checks = workDirChecks(posted).length;
  send(win, {type: 'projects', projects: [paper, site]});
  assert.strictEqual(workDirChecks(posted).length, checks);
  locked('/work/paper');
  assert.strictEqual(select.value, 'p1', 'the pick outlives a repaint');

  // The task is sent with the project's folder.  Paper has a "Use web
  // tools" of its own, which the daemon applies to the run: the
  // Settings sheet's is not sent over it.
  const first = submit(win, posted, 'write it');
  assert.strictEqual(first.projectId, 'p1');
  assert.strictEqual(first.workDir, '/work/paper');
  assert.ok(!('useWebTools' in first));
  send(win, {type: 'task_events', events: [], task: 'write it', tabId, chat_id: 'c9'});
  send(win, {type: 'chatProject', chatId: 'c9', projectId: 'p1'});
  assert.strictEqual(select.value, 'p1');
  assert.strictEqual(budget.textContent, '$7.00', 'the daemon\u2019s word for the chat');
  send(win, {type: 'task_done', tabId});
  locked('/work/paper');

  // A chat the daemon has: the pick is the daemon's to store, and the
  // chat runs in the new project's folder (Site has none: the default
  // folder of the Settings sheet).
  pickOption(win, select, 'p2');
  const move = plain(lastMsg(posted, 'setChatProject'));
  assert.deepStrictEqual(move, {
    type: 'setChatProject',
    chatId: 'c9',
    projectId: 'p2',
    moveId: move.moveId,
  });
  assert.ok(move.moveId, 'the move is named, for its answer to echo');
  assert.strictEqual(select.value, 'p2');
  locked('/work/ws');
  assert.strictEqual(budget.textContent, '$25.00', 'Site has no budget of its own');
  send(win, {type: 'chatProject', chatId: 'c9', projectId: 'p2', moveId: move.moveId});
  // Site leaves "Use web tools" to the product: the chat's next task
  // is sent with the Settings sheet's.
  const next = submit(win, posted, 'and publish it');
  assert.deepStrictEqual(
    [next.prompt, next.useWebTools, 'projectId' in next, next.workDir],
    ['and publish it', true, false, '/work/ws'],
  );
  // Another page puts the chat back in Paper, then takes it out of its
  // project: its folder follows.  In no project the chat is back in
  // the folder picked for it in the strip, which takes picks again.
  send(win, {type: 'chatProject', chatId: 'c9', projectId: 'p1'});
  locked('/work/paper');
  send(win, {type: 'chatProject', chatId: 'c9', projectId: ''});
  assert.strictEqual(select.value, '');
  assert.strictEqual(currentDir(win), '/work/other');
  assert.ok(!folders.disabled);
  assert.strictEqual(foldersButton.title, 'The next task runs in /work/other');
  assert.strictEqual(stripLabel(win, 'chat-project'), 'Default');
  assert.strictEqual(lastMsg(posted, 'setWorkDir'), null, 'no default was written');
  // A deleted project is no pick any more.
  send(win, {type: 'chatProject', chatId: 'c9', projectId: 'p2'});
  send(win, {type: 'projects', projects: [paper]});
  assert.deepStrictEqual(optionLabels(select), ['Default', 'Paper']);
  assert.strictEqual(select.value, '');
  send(win, {type: 'projects', projects: []});
  assert.ok(wrap.hidden);
});

// The page with media/searchSelect.js, as chat.html loads it: the
// select holds the projects and is never shown, its button opens the
// list.  A list follows its select through a MutationObserver, whose
// records a browser delivers once the code that changed the select has
// returned: `await flushMicrotasks()` is that moment here.
const projectListTest = test('the strip\u2019s project drop-down is its button: it reads the chat\u2019s project, a press opens the list of the projects, which a search narrows, and a pick there puts the chat in the project', async () => {
  const {win, posted, getState} = openPage(['searchSelect.js']);
  const paper = project('p1', 'Paper', {
    settings: {default_work_dir: '/work/paper'},
  });
  send(win, {
    type: 'projects',
    projects: [paper, project('p2', 'Site')],
    chatProjects: {},
  });
  await flushMicrotasks();
  const select = byId(win, 'chat-project');
  const button = stripButton(win, 'chat-project');
  const list = button.nextElementSibling;
  const entries = () =>
    all(win, '#chat-project-list > .search-select-item').map(e => [
      e.textContent,
      e.getAttribute('aria-selected'),
    ]);
  assert.ok(select.hidden, 'the select is never shown');
  assert.deepStrictEqual(
    [button.textContent, button.title, button.disabled, select.title],
    ['Project: Default', 'The project this chat is in', false, ''],
  );

  // The list: an entry for every project after "Default", the one the
  // chat is in marked as such.  The daemon sends the projects by
  // itself: nothing is asked of it as the list opens.
  posted.length = 0;
  click(win, button);
  assert.ok(!list.hidden, 'the list is open');
  assert.deepStrictEqual(plain(posted), []);
  assert.deepStrictEqual(entries(), [
    ['Default', 'true'],
    ['Paper', 'false'],
    ['Site', 'false'],
  ]);
  typeInto(win, list.querySelector('.search-select-search'), 'pa');
  assert.deepStrictEqual(entries(), [['Paper', 'false']]);

  // A pick in the list is a pick in the select: the chat is in Paper,
  // and runs in its folder, on which the folder drop-down is locked.
  click(win, list.querySelector('.search-select-item'));
  assert.ok(list.hidden, 'a pick closes the list');
  assert.deepStrictEqual(
    [select.value, stripLabel(win, 'chat-project')],
    ['p1', 'Paper'],
  );
  const tabId = win._testApi.getActiveTabId();
  assert.deepStrictEqual(plain(getState().tabProjectPicks), {[tabId]: 'p1'});
  await flushMicrotasks();
  assert.strictEqual(currentDir(win), '/work/paper');
  assert.ok(
    stripButton(win, 'chat-workdir').disabled,
    'the folder drop-down takes no pick',
  );
  // The list shows the pick the next time it opens.
  click(win, button);
  assert.deepStrictEqual(entries(), [
    ['Default', 'false'],
    ['Paper', 'true'],
    ['Site', 'false'],
  ]);
  click(win, button);
  assert.ok(list.hidden, 'a second press closes it');
});

test('a prompt sent right after a project is picked goes out at once, in the project\u2019s folder; a task for another machine names neither', () => {
  const {win, posted} = openPage([]);
  const select = byId(win, 'chat-project');
  const box = byId(win, 'task-input');
  const inFolder = dir => ({settings: {default_work_dir: dir}});
  const paper = project('p1', 'Paper', inFolder('/work/paper'));
  const blog = project('p3', 'Blog', inFolder('/work/other'));
  send(win, {type: 'projects', projects: [paper, blog], chatProjects: {}});
  send(win, {type: 'machines', machines: MACHINES});

  // Nothing is checked first: the daemon looks at the folder when the
  // task starts.
  pickOption(win, select, 'p1');
  const sent = submit(win, posted, 'write it');
  assert.deepStrictEqual(
    [sent.prompt, sent.projectId, sent.workDir],
    ['write it', 'p1', '/work/paper'],
  );
  assert.strictEqual(box.value, '');
  assert.deepStrictEqual(workDirChecks(posted), []);
  assert.strictEqual(lastMsg(posted, 'setWorkDir'), null);
  // Blog is this machine's project, and so is its folder: a task for
  // another machine runs in that machine's folder and in no project
  // of this one.
  click(win, byId(win, 'new-chat-btn'));
  pickOption(win, select, 'p3');
  assert.ok(byId(win, 'chat-workdir').disabled, 'locked on Blog\u2019s folder');
  pickMachine(win, 'gpu-box');
  assert.ok(!byId(win, 'chat-workdir').disabled, 'that machine\u2019s folders');
  const there = submit(win, posted, 'run there');
  assert.strictEqual(there.machine, 'gpu-box');
  assert.ok(!('workDir' in there) && !('projectId' in there));
});

test('a new chat\u2019s project pick outlives a reload and goes with its tab; a chat of another machine is offered no project of this one', () => {
  const paper = project('p1', 'Paper', {
    settings: {default_work_dir: '/work/paper'},
  });
  const before = openPage([]);
  send(before.win, {type: 'projects', projects: [paper], chatProjects: {}});
  pickOption(before.win, byId(before.win, 'chat-project'), 'p1');
  const tabId = before.win._testApi.getActiveTabId();
  const state = plain(before.getState());
  // What a page that had more tabs left behind, and a damaged entry.
  state.tabProjectPicks['closed-tab'] = 'p1';
  state.tabProjectPicks.damaged = 7;

  const {win, posted, getState} = makePage({
    bodyClass: 'remote-chat',
    initialState: state,
    sourceUrl: SOURCE_URLS,
  });
  windows.push(win);
  send(win, {type: 'configData', config: CONFIG, apiKeys: KEYS});
  send(win, {
    type: 'tabs_state',
    tabs: [{tabId, chatId: '', title: 'new chat', workDir: ''}],
  });
  send(win, {type: 'projects', projects: [paper], chatProjects: {c1: 'p1'}});
  const select = byId(win, 'chat-project');
  assert.strictEqual(select.value, 'p1', 'the pick is back');
  assert.strictEqual(currentDir(win), '/work/paper', 'and so is its folder');
  pickOption(win, select, '');
  assert.strictEqual(currentDir(win), '/work/ws');
  assert.deepStrictEqual(
    plain(getState().tabProjectPicks),
    {},
    'the picks of tabs that are gone went with them',
  );
  const unassigned = submit(win, posted, 'no project');
  assert.ok(!('projectId' in unassigned));
  assert.strictEqual(unassigned.workDir, '/work/ws');
  assert.strictEqual(unassigned.useWebTools, true, 'the Settings sheet\u2019s');

  // Nothing of it asked the daemon for a folder or moved its default.
  assert.deepStrictEqual(workDirChecks(posted), []);
  assert.strictEqual(lastMsg(posted, 'setWorkDir'), null);

  // A chat of a registered machine that has no project of its own:
  // this daemon's projects are not offered to it
  // (projectsPageMachine.test.js: a machine's own projects are).
  const remote = openPage([]);
  send(remote.win, {type: 'projects', projects: [paper], chatProjects: {}});
  send(remote.win, {type: 'machines', machines: MACHINES});
  pickOption(remote.win, byId(remote.win, 'chat-project'), 'p1');
  pickMachine(remote.win, 'gpu-box');
  assert.ok(byId(remote.win, 'chat-project-wrap').hidden);
  const sent = submit(remote.win, remote.posted, 'run there');
  assert.strictEqual(sent.machine, 'gpu-box');
  assert.ok(!('projectId' in sent), 'a task for another machine names none of this one');
});

test('the page names the product by its brand, and a panel is blank while the daemon has sent no settings: no folder and no model is shown, and the folder list offers the ways to pick one', () => {
  // The page is served without a model name ({{MODEL_NAME}} blank).
  const {win} = makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['projects.js'],
    sourceUrl: SOURCE_URLS,
    modelName: '',
    beforeScripts: w => {
      w.__BRAND__ = {productName: 'Acme Agent'};
    },
  });
  windows.push(win);
  send(win, {type: 'configData'});
  const host = openProjects(win);
  assert.ok(host.querySelector('.projects-intro').textContent.includes('Acme Agent'));
  click(win, host.querySelector('.projects-new-btn'));
  const panel = newPanel(host);
  const folder = folderButton(panel);
  assert.strictEqual(shown(folder), '');
  click(win, folder);
  assert.deepStrictEqual(listRows(win).map(rowName), [
    CHOOSE_ROW,
    NEW_FOLDER_ROW,
  ]);
  click(win, folder);
  assert.ok(!byId(win, 'model-dropdown').classList.contains('open'));
  assert.strictEqual(shown(modelButton(panel)), '');
  assert.ok(!/same as/i.test(host.textContent));
  assert.strictEqual(panel.querySelector('.project-max-budget').value, '');
  assert.ok(
    all(win, '.project-panel input[type="password"], .project-panel input[type="text"]').every(
      i => i.value === '',
    ),
    'no key and no name',
  );
  // The daemon names its default model: the button shows it.
  send(win, {type: 'models', models: MODELS, selected: 'base'});
  assert.strictEqual(shown(modelButton(panel)), 'base');
});

Promise.all([folderDialogTest, projectListTest]).then(() =>
  report('projectsPage'),
);
