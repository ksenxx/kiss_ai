// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The Projects page: a "New project" button and, under it, one settings
// panel per project.  A project is a named group of chats whose
// settings override the product's (the daemon half is
// kiss/agents/sorcar/projects.py).  A panel has the look of the
// Settings sheet: name, description, then one row with the max
// budget, the default model and the default working directory, a row
// with the fallback model of a request a model refuses, the check
// boxes two to a row, the groups that fold ("Sounds" and
// "Notifications" for the chats of the project, then the API keys),
// then Cancel and Save, and a pin button at its top right corner.
// @@singularity:sharing-note@@
//
//   const view = ProjectsView.create(host, {
//     api,                 // saveProject / deleteProject / setProjectPinned
//     wirePickField,       // (button, kind, value): show the model
//                          // ('model', 'fallback') or the folder
//                          // ('folder') in the button, which opens
//                          // the list to pick from
//     dressSecretInput,    // (input, noun): mask a key box, add its eye toggle
//     sounds,              // the sounds to choose from for each chat
//                          // sound, by the setting of its box:
//                          // [id, name] each
//     previewSound,        // (setting, id, percent): play one of them
//     desktopNoticeNote,   // (on): what the browser says about
//                          // notifications of the system, for the
//                          // line under "Also notify on the desktop"
//     askDesktopNotices,   // (): have the browser ask whether this
//                          // site may notify
// @@singularity:share-text-dep@@
//     close,               // (): close the page's tab, content window too
//   });
//   view.update({projects, config, apiKeys})  -> repaint
//   view.openNewProject()    -> show the New project panel
//   view.focusProject(id)    -> scroll to a project's panel
//   view.onSaved(ev)         -> a projectSaved reply
//   view.onError(ev)         -> a projectError reply
//   view.disconnected()      -> the daemon connection dropped
//   view.refuseSaves(text)   -> no answer comes to the saves that are out
//   view.destroy()           -> remove the listeners
//
// The New project panel ends the page's visit: once its project is
// saved, or its Cancel is pressed, the page asks to be closed (`close`).
// Its form is locked while its create is on its way (lockForm).  The
// New project button is hidden while that panel is open: the page
// opened next shows it again.
//
// A panel is pre-filled with the product's settings overlaid with what
// the project overrides; its default folder, default model and
// fallback model show the project's own or, written out, the ones of
// the Settings sheet: the chats of a project that names none run in
// that folder and on that model, and continue on that fallback model
// when theirs refuses a request.  Save sends what the project
// overrides and what the user edited (collectSettings); the daemon
// keeps of it only what differs from the product's settings, so a
// project follows the Settings sheet again once its folder, its model
// or its fallback model is set to the sheet's.  A field the user left
// alone is not sent, so it keeps following them: such a field is
// filled again whenever the settings change, unsaved edits elsewhere
// in the panel or not (paintSettings).
//
// "Sounds" and "Notifications" hold what the Settings sheet keeps in
// the browser, not on the daemon: whether each chat sound plays,
// which sound it is and how loud, and what the user is notified of.
// The page's `config` carries this browser's choices under the same
// names, a panel shows them where its project has none, and Save
// leaves out what is the browser's choice anyway (BROWSER_CHOICES):
// a project stores a choice of its own, which then holds in every
// browser that shows its chats.

(function (global) {
  'use strict';

  const PRODUCT =
    (global.__BRAND__ && global.__BRAND__.productName) || 'KISS Sorcar';

  // The check boxes of the Settings sheet's grid, by the settings key
  // each holds: two to a row (main.css .config-toggles).
  const CHECKBOXES = [
    ['use_web_browser', 'Use web tools'],
    ['use_memory', 'Use persistent memory'],
    ['compaction', 'Compaction'],
    ['summaries', 'Show/hide summaries'],
    ['chrome_bridge', 'Drive my Chrome'],
  ];

  // The rows of a panel's "Sounds", one per chat sound as in the
  // Settings sheet: the setting of the row's box, what the box says,
  // its tooltip, and what the row's list and button are named after.
  // The sound the list shows is the setting of the box + '_choice'.
  const SOUND_ROWS = [
    [
      'send_sound',
      'Message sent',
      'Ticked: a sound when you send a message in a chat of this project. Clear: its messages are sent in silence.',
      'a message sent',
    ],
    [
      'finish_sound',
      'Chat finished',
      'Ticked: a sound when a task of a chat of this project finishes, and when one asks you a question. Clear: neither sounds.',
      'a chat that finished',
    ],
  ];

  // The boxes of a panel's "Notifications", as the Settings sheet has
  // them: the setting, what the box says, and its tooltip.
  const NOTICE_BOXES = [
    [
      'notify_finished',
      'Notify when a chat finishes',
      'Ticked: a chat of this project that finishes or fails while you look at another one says so for a few seconds in a corner of the window. Clear: nothing shows.',
    ],
    [
      'notify_question',
      'Notify when a chat asks a question',
      'A chat of this project that asks you a question comes to the front of the window either way. Ticked: where &quot;Also notify on the desktop&quot; is ticked too, the question also shows as a notification of your system while you are away from the window.',
    ],
    [
      'notify_desktop',
      'Also notify on the desktop',
      'Ticked: while the window is hidden or another one has the focus, what the chats of this project notify you of also shows as a notification of your system. The browser asks you once whether this site may do that.',
    ],
  ];

  // The settings of "Sounds" and "Notifications": preferences of this
  // browser (`browserChatChoices` of main.js), which a project stores
  // only where its own choice differs (collectSettings).
  const BROWSER_CHOICES = [
    'send_sound',
    'send_sound_choice',
    'finish_sound',
    'finish_sound_choice',
    'sound_volume',
    'notify_finished',
    'notify_question',
    'notify_desktop',
  ];

  // The collapsible groups of the Settings sheet: [title, key fields,
  // check box].  A key field is [variable, label, placeholder]; the
  // check box, of the groups that have one, stands above the fields,
  // as in the sheet.
  const KEY_GROUPS = [
    [
      'API Keys',
      [
        ['ANTHROPIC_API_KEY', 'Anthropic API Key', 'Enter Anthropic API key'],
        ['OPENAI_API_KEY', 'OpenAI API Key', 'Enter OpenAI API key'],
        ['GEMINI_API_KEY', 'Gemini API Key', 'Enter Gemini API key'],
        [
          'OPENROUTER_API_KEY',
          'OpenRouter API Key',
          'Enter OpenRouter API key',
        ],
      ],
    ],
    [
      'Amazon Bedrock',
      [
        [
          'AWS_BEARER_TOKEN_BEDROCK',
          'Amazon Bedrock API Key (bearer token)',
          'Enter Bedrock API key',
        ],
        [
          'AWS_ACCESS_KEY_ID',
          'AWS Access Key ID (Bedrock, if no bearer token)',
          'AKIA...',
        ],
        [
          'AWS_SECRET_ACCESS_KEY',
          'AWS Secret Access Key (Bedrock)',
          'Enter AWS secret access key',
        ],
        [
          'AWS_SESSION_TOKEN',
          'AWS Session Token (Bedrock, temporary credentials only)',
          'Enter AWS session token',
        ],
        ['AWS_REGION', 'AWS Region (Bedrock)', 'us-east-1'],
      ],
    ],
    [
      'Claude Code',
      [
        [
          'CLAUDE_CODE_OAUTH_TOKEN',
          'Claude subscription token (optional)',
          'sk-ant-oat01-...',
        ],
      ],
      [
        'claude_code_use_subscription',
        'Bill my Claude subscription for cc/ models (hide ANTHROPIC_API_KEY from the claude CLI)',
      ],
    ],
    [
      'Codex',
      [
        [
          'CODEX_ACCESS_TOKEN',
          'Codex access token (optional)',
          'Codex access token',
        ],
      ],
      [
        'codex_use_subscription',
        'Bill my ChatGPT subscription for codex/ models (hide OPENAI_API_KEY and CODEX_API_KEY from the codex CLI)',
      ],
    ],
  ];

  // The pin of a project's page in Claude Code Desktop: a pushpin
  // tilted 45 degrees, an outline while the project is not pinned and
  // solid while it is (main.css shows one of the two paths).  Claude's
  // own glyph is not free to copy; these are the "push-pin" drawings
  // of Phosphor Icons, regular and fill (@phosphor-icons/core 2.1.1),
  // the free ones nearest to it.  The viewBox sets them in the middle
  // 70% of the icon's square and the outline's stroke brings its line
  // to 1.25px at 20px, as Claude draws its pin.
  //
  // Phosphor Icons: MIT License, Copyright (c) 2023 Phosphor Icons.
  // Permission is hereby granted, free of charge, to any person
  // obtaining a copy of this software and associated documentation
  // files (the "Software"), to deal in the Software without
  // restriction, including without limitation the rights to use, copy,
  // modify, merge, publish, distribute, sublicense, and/or sell copies
  // of the Software, and to permit persons to whom the Software is
  // furnished to do so, subject to the following conditions: The above
  // copyright notice and this permission notice shall be included in
  // all copies or substantial portions of the Software.  THE SOFTWARE
  // IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  // IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
  // MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
  // NONINFRINGEMENT.  IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
  // HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
  // WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  // OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
  // DEALINGS IN THE SOFTWARE.
  const PIN_SVG =
    '<svg width="20" height="20" viewBox="-12.57 -28.54 297.08 297.08" fill="currentColor" aria-hidden="true">' +
    '<path class="project-pin-outline" stroke="currentColor" stroke-width="2.6" stroke-linejoin="round" d="M235.32,81.37,174.63,20.69a16,16,0,0,0-22.63,0L98.37,74.49c-10.66-3.34-35-7.37-60.4,13.14a16,16,0,0,0-1.29,23.78L85,159.71,42.34,202.34a8,8,0,0,0,11.32,11.32L96.29,171l48.29,48.29A16,16,0,0,0,155.9,224c.38,0,.75,0,1.13,0a15.93,15.93,0,0,0,11.64-6.33c19.64-26.1,17.75-47.32,13.19-60L235.33,104A16,16,0,0,0,235.32,81.37ZM224,92.69h0l-57.27,57.46a8,8,0,0,0-1.49,9.22c9.46,18.93-1.8,38.59-9.34,48.62L48,100.08c12.08-9.74,23.64-12.31,32.48-12.31A40.13,40.13,0,0,1,96.81,91a8,8,0,0,0,9.25-1.51L163.32,32,224,92.68Z"/>' +
    '<path class="project-pin-solid" d="M235.33,104l-53.47,53.65c4.56,12.67,6.45,33.89-13.19,60A15.93,15.93,0,0,1,157,224c-.38,0-.75,0-1.13,0a16,16,0,0,1-11.32-4.69L96.29,171,53.66,213.66a8,8,0,0,1-11.32-11.32L85,159.71l-48.3-48.3A16,16,0,0,1,38,87.63c25.42-20.51,49.75-16.48,60.4-13.14L152,20.7a16,16,0,0,1,22.63,0l60.69,60.68A16,16,0,0,1,235.33,104Z"/></svg>';

  const CHEVRON_SVG =
    '<svg class="config-subpanel-chevron" width="1em" height="1em" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"/></svg>';

  // The triangle of a button that plays a sound, as in the Settings
  // sheet's "Sounds".
  const PLAY_SVG =
    '<svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20"/></svg>';

  /**
   * Markup of one check box of a panel: [setting, label, tooltip], the
   * tooltip for the boxes that have one (the texts are constants).
   */
  function checkboxMarkup(box) {
    return (
      '<label class="config-label config-checkbox"' +
      (box[2] ? ' title="' + box[2] + '"' : '') +
      '><input type="checkbox" data-setting="' +
      box[0] +
      '"> ' +
      box[1] +
      '</label>'
    );
  }

  /**
   * Markup of one row of "Sounds" (SOUND_ROWS): the sound's box, the
   * list of the sounds to choose from, which makePanel fills, and the
   * button that plays the one listed.
   */
  function soundRowMarkup(row) {
    return (
      '<div class="config-sound-row">' +
      checkboxMarkup(row) +
      '<label class="config-label"><span class="kiss-sr-only">Sound of ' +
      row[3] +
      '</span><select data-setting="' +
      row[0] +
      '_choice" data-sound="' +
      row[0] +
      '"></select></label>' +
      '<button type="button" class="config-update-btn project-sound-preview" data-sound="' +
      row[0] +
      '" title="Play it" aria-label="Play the sound of ' +
      row[3] +
      '">' +
      PLAY_SVG +
      '</button></div>'
    );
  }

  /** Markup of one key field: masked, but for the region. */
  function keyMarkup(key) {
    return (
      '<label class="config-label">' +
      key[1] +
      '<input type="' +
      (key[0] === 'AWS_REGION' ? 'text' : 'password') +
      '" autocomplete="off" data-key="' +
      key[0] +
      '" placeholder="' +
      key[2] +
      '"></label>'
    );
  }

  /** Markup of one collapsible group, folded: its title, what it holds. */
  function subpanelMarkup(title, body) {
    return (
      '<div class="config-subpanel"><button type="button" class="config-subpanel-toggle" aria-expanded="false">' +
      CHEVRON_SVG +
      '<span>' +
      title +
      '</span></button><div class="config-subpanel-body" hidden>' +
      body +
      '</div></div>'
    );
  }

  /** Markup of one group of keys (KEY_GROUPS): its check box, its key fields. */
  function keyGroupMarkup(group) {
    return subpanelMarkup(
      group[0],
      (group[2] ? checkboxMarkup(group[2]) : '') +
        group[1].map(keyMarkup).join(''),
    );
  }

  // "Sounds": how loud the chat sounds of the project are, then a row
  // per sound.
  const SOUNDS_MARKUP = subpanelMarkup(
    'Sounds',
    '<label class="config-label" title="How loud the two sounds below are in the chats of this project.">Volume' +
      '<div class="config-sensitivity-row">' +
      '<input type="range" data-setting="sound_volume" min="0" max="100" step="5">' +
      '<span class="config-sensitivity-value config-sounds-volume-value project-volume-value"></span>' +
      '</div></label>' +
      SOUND_ROWS.map(soundRowMarkup).join(''),
  );

  // "Notifications": the boxes, and under the last what the browser
  // says about notifications of the system (paintNotes).
  const NOTICES_MARKUP = subpanelMarkup(
    'Notifications',
    NOTICE_BOXES.map(checkboxMarkup).join('') +
      '<div class="config-field-note project-desktop-note" role="status" hidden></div>',
  );

  const PANEL_MARKUP =
    // @@singularity:sharing-line-markup@@
    '<button type="button" class="project-pin-btn" aria-pressed="false">' +
    PIN_SVG +
    '</button>' +
    '<label class="config-label">Project name' +
    '<input type="text" class="project-name" maxlength="200" autocomplete="off" placeholder="Name of the project"></label>' +
    '<label class="config-label">Description' +
    '<textarea class="project-description" rows="2" maxlength="2000" placeholder="What the project is about"></textarea></label>' +
    // The defaults of the project's tasks, in one row as in the
    // Settings sheet.  The model and the folder are one widget
    // (wirePickField of main.js), and neither is a <label>: a press on
    // a row of the list, which opens inside it, would press the button
    // again.
    '<div class="config-defaults-row">' +
    '<label class="config-label">Max budget per task ($)' +
    '<input type="number" class="project-max-budget" min="0" step="1"></label>' +
    '<div class="config-label">Default model' +
    '<div class="pick-field"><button type="button" class="pick-field-btn project-model" aria-haspopup="true" aria-label="Default model"></button></div></div>' +
    '<div class="config-label">Default working directory' +
    '<div class="pick-field"><button type="button" class="pick-field-btn project-workdir" aria-haspopup="true" aria-label="Default working directory"></button></div></div>' +
    '</div>' +
    // The model a task of the project continues on when its own
    // refuses a request on content policy: the same widget, in a row
    // of its own as in the Settings sheet.
    '<div class="config-defaults-row">' +
    '<div class="config-label config-label-wide">Fallback model on a content-policy refusal' +
    '<div class="pick-field"><button type="button" class="pick-field-btn project-fallback-model" aria-haspopup="true" aria-label="Fallback model on a content-policy refusal" title="The model a task of this project continues on when its own model refuses a request on content policy."></button></div></div>' +
    '</div>' +
    '<div class="config-toggles">' +
    CHECKBOXES.map(checkboxMarkup).join('') +
    '</div>' +
    '<div class="config-divider"></div>' +
    SOUNDS_MARKUP +
    NOTICES_MARKUP +
    KEY_GROUPS.map(keyGroupMarkup).join('') +
    '<div class="project-error" role="alert" hidden></div>' +
    '<div class="project-confirm" hidden><span>Delete this project? Its chats are kept.</span>' +
    '<button type="button" class="config-update-btn project-delete-yes">Delete</button>' +
    '<button type="button" class="config-update-btn project-delete-no">Keep</button></div>' +
    '<div class="project-actions">' +
    '<button type="button" class="config-update-btn project-delete">Delete</button>' +
    '<span class="project-actions-gap"></span>' +
    '<button type="button" class="config-update-btn project-cancel">Cancel</button>' +
    '<button type="button" class="config-update-btn project-save">Save</button></div>';

  const PAGE_MARKUP =
    '<div class="projects-page-inner"><div class="projects-header">' +
    '<h2 class="projects-title">Projects</h2>' +
    '<button type="button" class="config-update-btn projects-new-btn">New project</button></div>' +
    '<p class="projects-intro">A project groups chats and gives them settings of their own. ' +
    'A setting you leave as it is keeps following the settings of ' +
    PRODUCT +
    '.</p><div class="projects-new-slot"></div>' +
    '<p class="projects-empty">No projects yet.</p><div class="projects-list"></div></div>';

  // The buttons of a panel that open a list to pick from: the button,
  // the kind of its list (wirePickField of main.js) and its setting.
  const PICK_FIELDS = [
    ['.project-model', 'model', 'default_model'],
    ['.project-fallback-model', 'fallback', 'refusal_fallback_model'],
    ['.project-workdir', 'folder', 'default_work_dir'],
  ];

  // What the lock of the New project panel disables: all but Cancel.
  const LOCKED = 'input, textarea, select, button:not(.project-cancel)';

  // @@singularity:owners-selector@@

  // Shown in a panel whose save was out when the connection dropped.
  const UNCONFIRMED =
    'The server connection dropped before this save was confirmed. ' +
    'Once it is back, save again if the project is not listed as you saved it.';

  // The saves sent since the page loaded, by every Projects page it has
  // had: an answer still on its way to a page whose tab was closed
  // must not pass for the answer to a save of the page opened after it.
  let saves = 0;

  // The panels made since the page loaded: each has an id for the line
  // that describes its "Also notify on the desktop" box.
  let panelsMade = 0;

  /**
   * A settings panel: the New project panel (`project` null) or the
   * panel of an existing project, `project` as the daemon last listed
   * it (`listed`) or as the save the daemon took since left it
   * (onSaved).  `dirty`: the user edited a field since the last paint
   * or the last save; `edited`: the fields the user edited since the
   * panel was last painted whole or saved; `requestId`: the save that
   * is out; `sent`: the edited fields that save carries; `submitted`:
   * the project it sent.  Its masked key boxes get the eye toggle of
   * the Settings sheet's (`dressSecretInput` of *deps*, what the page
   * has from main.js), named as there, and the lists of its "Sounds"
   * the sounds there are to choose from (`sounds`).
   */
  function makePanel(project, deps) {
    const el = document.createElement('section');
    el.className = 'project-panel';
    el.innerHTML = PANEL_MARKUP;
    for (const input of el.querySelectorAll('input[type="password"]')) {
      deps.dressSecretInput(input, 'API key');
    }
    for (const list of el.querySelectorAll('select[data-sound]')) {
      list.replaceChildren(
        ...deps.sounds[list.dataset.sound].map(
          sound => new global.Option(sound[1], sound[0]),
        ),
      );
    }
    panelsMade += 1;
    const note = el.querySelector('.project-desktop-note');
    note.id = 'project-desktop-note-' + panelsMade;
    el.querySelector('[data-setting="notify_desktop"]').setAttribute(
      'aria-describedby',
      note.id,
    );
    return {
      el,
      project,
      listed: project,
      dirty: false,
      edited: new Set(),
      requestId: '',
      sent: new Set(),
      submitted: null,
    };
  }

  /**
   * The fields of the save *panel* has out are unsaved edits again: the
   * save was refused or lost, or another save takes them along.
   */
  function reclaimSent(panel) {
    for (const edit of panel.sent) panel.edited.add(edit);
    panel.sent.clear();
  }

  /**
   * The name or the description (*key*) *panel*'s save sends: the box's
   * text when the user edited it (since the last paint, a save still
   * out included) or the project is new, else the panel's project's
   * (as last listed, or as last saved).  The boxes of a form with
   * unsaved edits are not repainted (repaintPanel), so one the user
   * left alone may show a text another page has replaced since.
   */
  function textToSave(panel, selector, key) {
    const box = field(panel, selector);
    const typed = panel.edited.has(box) || panel.sent.has(box);
    return panel.project && !typed ? panel.project[key] : box.value.trim();
  }

  /** The one element of *panel* that matches *selector*. */
  function field(panel, selector) {
    return panel.el.querySelector(selector);
  }

  /** Whether *panel*'s pin button shows the project as pinned. */
  function pinShown(panel) {
    return (
      field(panel, '.project-pin-btn').getAttribute('aria-pressed') === 'true'
    );
  }

  /** Show *panel*'s pin button as pinned or not. */
  function paintPin(panel, pinned) {
    const button = field(panel, '.project-pin-btn');
    const label = pinned ? 'Unpin project' : 'Pin project';
    button.setAttribute('aria-pressed', String(pinned));
    button.setAttribute('aria-label', label);
    button.title = label;
  }

  /** Bring *panel* into view and put the keyboard in its name box. */
  function reveal(panel) {
    panel.el.scrollIntoView({block: 'nearest'});
    field(panel, '.project-name').focus();
  }

  /**
   * The controls of *panel*'s form that a lock disables (LOCKED).  The
   * folder dialog of main.js (#folder-picker) opens inside a panel,
   * under its "Default working directory", and stays open beside the
   * form: its boxes and buttons are none of the form's.
   */
  function formControls(panel) {
    return Array.from(panel.el.querySelectorAll(LOCKED)).filter(
      control => !control.closest('#folder-picker'),
    );
  }

  /** Show *text* as *panel*'s error line; '' hides the line. */
  function showError(panel, text) {
    const line = field(panel, '.project-error');
    line.textContent = text;
    line.hidden = !text;
  }

  /** Fold or unfold the key group headed by *button*. */
  function toggleSubpanel(button) {
    const body = button.nextElementSibling;
    body.hidden = !body.hidden;
    button.classList.toggle('expanded', !body.hidden);
    button.setAttribute('aria-expanded', String(!body.hidden));
  }

  /**
   * What *panel*'s project overrides: nothing, for a new project.  A
   * project saved when one box stood for both chat sounds stored that
   * box as `victory_sound`: it reads as the project's choice for each
   * of the two sounds it does not name, and Save stores those two in
   * its place (collectSettings).
   */
  function ownSettings(panel) {
    const own = Object.assign({}, panel.project && panel.project.settings);
    const both = own.victory_sound;
    delete own.victory_sound;
    return both === undefined
      ? own
      : Object.assign({send_sound: both, finish_sound: both}, own);
  }

  /**
   * Write out what *panel*'s form says of itself: beside the volume
   * slider where it stands, and under "Also notify on the desktop"
   * what the browser says about notifications of the system
   * (`desktopNoticeNote` of main.js); a line with nothing to say is
   * hidden.
   */
  function paintNotes(panel, page) {
    field(panel, '.project-volume-value').textContent =
      field(panel, '[data-setting="sound_volume"]').value + '%';
    const note = field(panel, '.project-desktop-note');
    note.textContent = page.deps.desktopNoticeNote(
      field(panel, '[data-setting="notify_desktop"]').checked,
    );
    note.hidden = !note.textContent;
  }

  /**
   * Fill *panel*'s settings fields (the budget, the models, the
   * folder, the check boxes, the sounds and the keys) with the
   * product's settings overlaid with what its project overrides; the
   * model, the fallback model and the folder show the project's own,
   * else the ones of the Settings sheet (the page's
   * `config.default_model`, `config.refusal_fallback_model` and
   * `config.default_work_dir`), written out either way.  A field the
   * user edited keeps the edit; the others follow the settings as the
   * page last heard of them.
   */
  function paintSettings(panel, page) {
    const own = ownSettings(panel);
    const settings = Object.assign({}, page.config, own);
    const keys = Object.assign({}, page.apiKeys, own.api_keys);
    for (const [selector, kind, setting] of PICK_FIELDS) {
      const button = field(panel, selector);
      if (!panel.edited.has(button)) {
        page.deps.wirePickField(button, kind, settings[setting] || '');
      }
    }
    const budget = field(panel, '.project-max-budget');
    if (!panel.edited.has(budget)) {
      budget.value =
        settings.max_budget === undefined ? '' : String(settings.max_budget);
    }
    for (const control of panel.el.querySelectorAll('[data-setting]')) {
      if (panel.edited.has(control)) continue;
      const setting = control.dataset.setting;
      if (control.type === 'checkbox') control.checked = !!settings[setting];
      else control.value = settings[setting];
      // A sound this page has not got is no choice of the project's
      // (KissSounds.play): its chats play the browser's, which the
      // list shows.
      if (control.selectedIndex === -1) control.value = page.config[setting];
    }
    for (const input of panel.el.querySelectorAll('input[data-key]')) {
      if (!panel.edited.has(input)) input.value = keys[input.dataset.key] || '';
    }
    paintNotes(panel, page);
  }

  /**
   * Fill *panel*'s fields with the product's settings overlaid with
   * what its project overrides, and drop the user's unsaved edits.
   */
  function paintPanel(panel, page) {
    const project = panel.project;
    panel.el.dataset.projectId = project ? project.id : '';
    field(panel, '.project-name').value = project ? project.name : '';
    field(panel, '.project-description').value = project
      ? project.description
      : '';
    panel.edited.clear();
    paintSettings(panel, page);
    paintPin(panel, !!project && project.isPinned);
    field(panel, '.project-delete').hidden = !project;
    field(panel, '.project-confirm').hidden = true;
    showError(panel, '');
    panel.dirty = false;
  }

  /**
   * Repaint *panel* now that the page's data changed.  One whose save
   * is out is left as it is (what it shows is on its way to the
   * daemon); one the user has unsaved edits in keeps them, and only the
   * settings fields the user did not edit follow; any other is painted
   * whole.
   */
  function repaintPanel(panel, page) {
    if (panel.requestId) return;
    if (panel.dirty) paintSettings(panel, page);
    else paintPanel(panel, page);
  }

  // @@singularity:paint-access@@

  /**
   * Lock or unlock the form of the New project panel.  It is locked
   * while its create is out: the answer closes the page, so an edit
   * made meanwhile would go with it, and a second Save would create a
   * second project.  Cancel stays.
   */
  function lockForm(panel, locked) {
    for (const control of formControls(panel)) {
      control.disabled = locked;
    }
  }

  /**
   * What a control of a panel's "Sounds" or "Notifications", or a
   * check box of its grid, holds: whether a box is ticked, where the
   * slider stands, in percent, or the sound a list shows.
   */
  function held(control) {
    if (control.type === 'checkbox') return control.checked;
    return control.type === 'range' ? Number(control.value) : control.value;
  }

  /**
   * The settings *panel*'s project is to have: what it overrides
   * already, with the fields the user edited as the form shows them.
   * A field the user left alone is not read.  It shows this page's
   * copy of the product's settings, which is older than the daemon's
   * once another page has changed them (or blank, before the daemon
   * has sent any), and the daemon keeps what differs from its own as
   * the project's.
   */
  function collectSettings(panel, page) {
    const own = ownSettings(panel);
    const settings = Object.assign({}, own, {
      api_keys: Object.assign({}, own.api_keys),
    });
    for (const [selector, , setting] of PICK_FIELDS) {
      const button = field(panel, selector);
      if (panel.edited.has(button)) settings[setting] = button.dataset.value;
    }
    // A number box holds a number or nothing, which follows the product.
    const budget = field(panel, '.project-max-budget');
    if (panel.edited.has(budget)) {
      delete settings.max_budget;
      if (budget.value !== '') settings.max_budget = Number(budget.value);
    }
    for (const control of panel.el.querySelectorAll('[data-setting]')) {
      if (panel.edited.has(control))
        settings[control.dataset.setting] = held(control);
    }
    // The chat sounds and the notices are preferences of this browser
    // (main.js browserChatChoices), not settings of the product: the
    // project keeps its choice for one only while it differs.
    for (const choice of BROWSER_CHOICES) {
      if (settings[choice] === page.config[choice]) delete settings[choice];
    }
    for (const input of panel.el.querySelectorAll('input[data-key]')) {
      if (panel.edited.has(input))
        settings.api_keys[input.dataset.key] = input.value.trim();
    }
    return settings;
  }

  /** The Projects page built in one host element. */
  class ProjectsPage {
    /**
     * @param {HTMLElement} host The empty element the page fills.
     * @param {{api: object, wirePickField: Function, dressSecretInput: Function, sounds: object, previewSound: Function, desktopNoticeNote: Function, askDesktopNotices: Function, shareText: Function, close: Function}} deps
     *   What the page needs from main.js (see the head of this file).
     */
    constructor(host, deps) {
      this.host = host;
      this.deps = deps;
      this.config = {};
      this.apiKeys = {};
      this.panels = new Map(); // project id -> its panel
      host.classList.add('projects-page');
      host.innerHTML = PAGE_MARKUP;
      this.newPanel = makePanel(null, deps);
      this.newPanel.el.hidden = true;
      host.querySelector('.projects-new-slot').appendChild(this.newPanel.el);
      for (const type of ['click', 'input', 'change'])
        host.addEventListener(type, this);
    }

    /**
     * Repaint the page.  A panel the user has unsaved edits in keeps
     * them, and so does one whose save is out (what it shows is on its
     * way to the daemon): its pin is repainted, and in the first the
     * settings fields the user left as they were (repaintPanel).
     *
     * @param {{projects: Array<object>, config: object, apiKeys: object}} data
     *   The daemon's projects (oldest first), the product's settings
     *   and its key values.
     */
    update(data) {
      this.config = data.config;
      this.apiKeys = data.apiKeys;
      const list = this.host.querySelector('.projects-list');
      const kept = new Map();
      for (const [index, project] of data.projects.entries()) {
        const panel =
          this.panels.get(project.id) || makePanel(project, this.deps);
        // A repaint for the settings lists the project the page had:
        // it is older than the one of a panel whose save the daemon
        // took since (onSaved).
        if (project !== panel.listed) {
          panel.listed = project;
          panel.project = project;
        }
        kept.set(project.id, panel);
        // Moved only when out of place: a move takes the focus away.
        const at = list.children[index] || null;
        if (at !== panel.el) list.insertBefore(panel.el, at);
        if (panel.dirty || panel.requestId) paintPin(panel, project.isPinned);
        repaintPanel(panel, this);
        // @@singularity:paint-access-call@@
      }
      for (const [id, panel] of this.panels) {
        if (!kept.has(id)) panel.el.remove();
      }
      this.panels = kept;
      this.host.querySelector('.projects-empty').hidden = kept.size > 0;
      repaintPanel(this.newPanel, this);
    }

    /**
     * Show the New project panel, filled with the product's settings,
     * in place of the New project button: the panel stays until the
     * page closes, so the button has nothing left to open.
     */
    openNewProject() {
      this.host.querySelector('.projects-new-btn').hidden = true;
      this.newPanel.el.hidden = false;
      reveal(this.newPanel);
    }

    /**
     * Bring the panel of a project into view.
     *
     * @param {string} id The project's id; an unknown one does nothing.
     */
    focusProject(id) {
      const panel = this.panels.get(id);
      if (panel) reveal(panel);
    }

    /**
     * The panel whose save is out under *requestId*, if any.
     *
     * @param {string} requestId The `requestId` of a reply.
     * @returns {object|undefined} The panel.
     */
    panelOfRequest(requestId) {
      for (const panel of [this.newPanel, ...this.panels.values()]) {
        if (panel.requestId && panel.requestId === requestId) return panel;
      }
      return undefined;
    }

    /**
     * A `projectSaved` reply: the save of the panel that asked is over,
     * and a new project's closes the page.  What the save sent is the
     * panel's project until the list the daemon sends next replaces it
     * (update), for Cancel and another Save to start from; what the
     * user typed since the save was sent stays an unsaved edit.
     *
     * @param {{requestId: string}} ev The reply.
     */
    onSaved(ev) {
      const panel = this.panelOfRequest(ev.requestId);
      if (!panel) return;
      panel.requestId = '';
      if (panel === this.newPanel) {
        this.deps.close();
        return;
      }
      panel.project = Object.assign({}, panel.project, panel.submitted);
      panel.sent.clear();
    }

    /**
     * A `projectError` reply: the save of the panel that asked is
     * over, and the reply's text says why (refuse).
     *
     * @param {{requestId: string, text: string}} ev The reply.
     */
    onError(ev) {
      const panel = this.panelOfRequest(ev.requestId);
      if (panel) this.refuse(panel, ev.text);
    }

    /**
     * The daemon connection dropped.  The answer to a save that is out
     * never comes: the daemon sends it on the connection the save came
     * in on, and a save the transport had yet to send is not sent (its
     * `_GIVEN_UP_AT_DROP`).  Every such save is over, stored or not:
     * the list the page is sent once it is connected again tells.
     */
    disconnected() {
      this.refuseSaves(UNCONFIRMED);
    }

    /**
     * Every save that is out is over (refuse): none gets an answer
     * that names its panel, and *text* says why.
     *
     * @param {string} text The reason, shown in each such panel.
     */
    refuseSaves(text) {
      for (const panel of [this.newPanel, ...this.panels.values()]) {
        if (panel.requestId) this.refuse(panel, text);
      }
    }

    /**
     * End the save *panel* has out without an answer that it was
     * stored: its form is an unsaved edit again, the New project
     * panel's unlocked for another try, and *text* says why.  The
     * settings fields the user left alone follow what the page was
     * sent while the save was out, which repaintPanel kept off the
     * panel.
     *
     * @param {object} panel The panel whose save is over.
     * @param {string} text The reason, shown in the panel.
     */
    refuse(panel, text) {
      panel.requestId = '';
      panel.dirty = true;
      reclaimSent(panel);
      if (!panel.project) lockForm(panel, false);
      paintSettings(panel, this);
      showError(panel, text);
    }

    /** Remove the page's listeners; the caller empties the host. */
    destroy() {
      for (const type of ['click', 'input', 'change'])
        this.host.removeEventListener(type, this);
    }

    /**
     * The page's one listener: an edit marks its field as edited and its
     * panel as having unsaved edits, a click runs its button, unless the
     * button is disabled (a locked form's).  What the form says of
     * itself follows the edit (paintNotes), and "Also notify on the
     * desktop", once ticked, has the browser ask whether this site may
     * notify (`askDesktopNotices` of main.js).
     *
     * @param {Event} ev A click, input or change event of the host.
     */
    handleEvent(ev) {
      const panelEl = ev.target.closest('.project-panel');
      const panel =
        panelEl === this.newPanel.el
          ? this.newPanel
          : this.panels.get(panelEl && panelEl.dataset.projectId);
      if (ev.type !== 'click') {
        if (panel) {
          panel.dirty = true;
          panel.edited.add(ev.target);
          paintNotes(panel, this);
          if (
            ev.type === 'change' &&
            ev.target.dataset.setting === 'notify_desktop' &&
            ev.target.checked
          )
            this.deps.askDesktopNotices();
        }
        return;
      }
      const button = ev.target.closest('button');
      if (!button || button.disabled) return;
      if (button.classList.contains('projects-new-btn')) this.openNewProject();
      else if (panel) this.pressed(panel, button);
    }

    /**
     * Run a button of a panel.
     *
     * @param {object} panel The panel the button is in.
     * @param {HTMLButtonElement} button The button pressed.
     */
    pressed(panel, button) {
      const kind = button.classList;
      if (kind.contains('config-subpanel-toggle')) toggleSubpanel(button);
      else if (kind.contains('project-sound-preview'))
        this.preview(panel, button.dataset.sound);
      else if (kind.contains('project-pin-btn')) this.togglePin(panel);
      else if (kind.contains('project-save')) this.save(panel);
      else if (kind.contains('project-cancel')) this.cancel(panel);
      else if (kind.contains('project-delete'))
        field(panel, '.project-confirm').hidden = false;
      else if (kind.contains('project-delete-no'))
        field(panel, '.project-confirm').hidden = true;
      else if (kind.contains('project-delete-yes')) {
        this.deps.api.deleteProject({projectId: panel.project.id});
      }
    }

    /**
     * The button of a row of "Sounds": play the sound the row's list
     * shows, as loud as the panel's slider says (`previewSound` of
     * main.js), ticked or not: what the chats of the project sound
     * like once the form is saved.
     *
     * @param {object} panel The panel the button is in.
     * @param {string} sound The row's chat sound: the setting of its box.
     */
    preview(panel, sound) {
      this.deps.previewSound(
        sound,
        field(panel, 'select[data-sound="' + sound + '"]').value,
        held(field(panel, '[data-setting="sound_volume"]')),
      );
    }

    /**
     * The pin button: a project's pin is stored at once; the New
     * project panel's is an edit of its form and travels with its save.
     *
     * @param {object} panel The panel whose pin was pressed.
     */
    togglePin(panel) {
      if (panel.project) {
        this.deps.api.setProjectPinned({
          projectId: panel.project.id,
          pinned: !panel.project.isPinned,
        });
      } else {
        paintPin(panel, !pinShown(panel));
        panel.dirty = true;
      }
    }

    /**
     * Send *panel*'s form to the daemon; a form without a name is not
     * sent.  What is sent is no unsaved edit: only what is typed from
     * now on is one.  The edits of a save still out go along: its
     * answer is no longer the panel's.  The New project panel's form
     * is locked until the daemon answers (lockForm).
     *
     * @param {object} panel The panel whose Save was pressed.
     */
    save(panel) {
      const name = textToSave(panel, '.project-name', 'name');
      if (!name) {
        showError(panel, 'A project needs a name.');
        field(panel, '.project-name').focus();
        return;
      }
      showError(panel, '');
      saves += 1;
      panel.requestId = 'project-save-' + saves;
      panel.dirty = false;
      reclaimSent(panel);
      const project = {
        name,
        description: textToSave(panel, '.project-description', 'description'),
        settings: collectSettings(panel, this),
      };
      if (panel.project) project.id = panel.project.id;
      else project.isPinned = pinShown(panel);
      this.deps.api.saveProject({project, requestId: panel.requestId});
      panel.sent = panel.edited;
      panel.edited = new Set();
      panel.submitted = project;
      if (!panel.project) lockForm(panel, true);
    }

    /**
     * Drop *panel*'s unsaved edits; the New project panel's Cancel
     * closes the page.  A save that is out is let go of: its answer is
     * no longer the panel's.
     *
     * @param {object} panel The panel whose Cancel was pressed.
     */
    cancel(panel) {
      panel.requestId = '';
      panel.sent.clear();
      if (panel.project) paintPanel(panel, this);
      else this.deps.close();
    }
  }

  /**
   * Build the Projects page inside *host*.
   *
   * @param {HTMLElement} host The empty element the page fills.
   * @param {object} deps What the page needs from main.js (see the head
   *   of this file).
   * @returns {ProjectsPage} The page.
   */
  function create(host, deps) {
    return new ProjectsPage(host, deps);
  }

  global.ProjectsView = {create};
})(window);
