// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The Projects page: a "New project" button and, under it, one settings
// panel per project.  A project is a named group of chats whose
// settings override the product's (the daemon half is
// kiss/agents/sorcar/projects.py).  It is on one machine, whose daemon
// stores it: this daemon's (`machine` '') or a registered machine's,
// by its name.  Its chats are chats of that machine, and its settings
// stand over the settings of that machine.  A panel has the look of the
// Settings sheet: name, description, then one row with the max
// budget, the default model and the default working directory, a row
// with the fallback model of a request a model refuses, the check
// boxes two to a row, the groups that fold ("Sounds" and
// "Notifications" for the chats of the project, then the API keys),
// then Cancel and Save, and a pin button at its top right corner.
// @@singularity:sharing-note@@
//
//   const view = ProjectsView.create(host, {
//     api,                 // saveProject / deleteProject / setProjectPinned,
//                          // each with the `machine` of its project
//                          // unless that is this daemon's
//     machine,             // (): the machine the top strip's drop-down
//                          // shows now: the one a new project is
//                          // created on
//     machineLabel,        // (machine): what a panel names its
//                          // machine as; '' where it names none (no
//                          // machine is registered)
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
//   view.update({projects, settings})  -> repaint: the projects, each
//                               with its `machine`, and the settings
//                               of each machine, {config, apiKeys} by
//                               its name; a machine that has not sent
//                               its settings yet is not in them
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
// opened next shows it again.  The project it creates is one of the
// machine the top strip's drop-down shows (`machine`): the panel names
// that machine, is filled with that machine's settings and saves
// there, and follows the drop-down until its create is on its way
// (followMachine).
//
// A panel names the machine of its project (`machineLabel`) and is
// pre-filled with that machine's settings overlaid with what the
// project overrides; its default folder, default model and fallback
// model show the project's own or, written out, the ones of that
// machine's Settings sheet: the chats of a project that names none run
// in that folder and on that model, and continue on that fallback
// model when theirs refuses a request.  Save sends what the project
// overrides and what the user edited (collectSettings); the machine's
// daemon keeps of it only what differs from its own settings, so a
// project follows the Settings sheet again once its folder, its model
// or its fallback model is set to the sheet's.  A field the user left
// alone is not sent, so it keeps following them: such a field is
// filled again whenever the settings change, unsaved edits elsewhere
// in the panel or not (paintSettings).
//
// "Sounds" and "Notifications" hold what the Settings sheet keeps in
// the browser, not on the daemon: whether each chat sound plays,
// which sound it is and how loud, and what the user is notified of.
// Every machine's `config` carries this browser's choices under the
// same names, a panel shows them where its project has none, and Save
// leaves out what is the browser's choice anyway (BROWSER_CHOICES):
// a project stores a choice of its own, which then holds in every
// browser that shows its chats.

// projects-coverage:start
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
    // The machine the project is on (paintMachine): no line where the
    // page names no machine.
    '<div class="project-machine" hidden></div>' +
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
    // Hidden until a list is known to be empty (update): a page that
    // has projects never draws it.
    '<p class="projects-empty" hidden>No projects yet. Press New project to make one.</p>' +
    '<div class="projects-list"></div></div>';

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

  // What a panel is filled with while the machine of its project has
  // not sent its settings: nothing, as before the daemon has sent its
  // own.
  const NO_SETTINGS = {config: {}, apiKeys: {}};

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
   * the project it sent; `changed`: what the saves the daemon has not
   * confirmed change in the project (changesOf), which the next save
   * names too.  Its masked key boxes get the eye toggle of
   * the Settings sheet's (`dressSecretInput` of *deps*, what the page
   * has from main.js), named as there, and the lists of its "Sounds"
   * the sounds there are to choose from (`sounds`).  `machine`: the
   * machine the New project panel creates its project on (machineOf);
   * the panel of a project goes by its project's.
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
      machine: '',
      dirty: false,
      edited: new Set(),
      requestId: '',
      sent: new Set(),
      submitted: null,
      changed: new Set(),
    };
  }

  /**
   * The machine *panel*'s project is on, '' for this daemon's: the
   * project's own, and for the New project panel the one its project
   * is created on (ProjectsPage.followMachine).
   */
  function machineOf(panel) {
    return panel.project ? panel.project.machine : panel.machine;
  }

  /**
   * *command*, sent to the machine *panel*'s project is on: it names
   * a registered machine, which this daemon forwards it to, and none
   * for a project of this daemon's own.
   */
  function onMachine(panel, command) {
    const machine = machineOf(panel);
    if (machine) command.machine = machine;
    return command;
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

  /**
   * Show *text* as *panel*'s error line; '' hides the line, which
   * keeps its words for as long as its picture fades (setShown).
   */
  function showError(panel, text) {
    const line = field(panel, '.project-error');
    if (text) line.textContent = text;
    setShown(line, !!text);
  }

  /** Hide *el*: how KissPresence.leave is told to hide it (setShown). */
  function hide(el) {
    el.hidden = true;
  }
  // projects-coverage:end

  // ---- How the page moves ----------------------------------------------
  // What comes to the page or leaves it changes the layout at once.
  // The blocks the change put elsewhere glide there from where they
  // stood (seen, settle), and what leaves fades out of the flow, where
  // it stood (park, leavePicture).  All of it takes a layout and Web
  // Animations, and jsdom has neither: what stands between the two
  // marks does not count for test/projects.coverage.js, and Chromium
  // runs it in tests/webapp/test_projects_page.py
  // (test_what_the_page_shows_and_hides_fades and
  // test_a_project_deleted_elsewhere_leaves_its_picture_and_frees_the_model_list).
  // Where nothing may move (KissPresence.atOnce of main.js, which
  // makes this page) each of these functions does nothing, and the
  // change is there at once.

  // A glide: as long and as eased as the stylesheet's changes of place
  // (--dur-base, --ease), and added to the glides under way, so that a
  // change during a glide goes on from where its blocks are drawn.
  // It fills backwards: a busy page draws a frame a hair before the
  // start the browser gave the glide, and a block is where it sets out
  // from in that frame, not where it ends.
  const GLIDE = {
    duration: 180,
    easing: 'cubic-bezier(.22, 1, .36, 1)',
    composite: 'add',
    fill: 'backwards',
  };

  /**
   * Note where the blocks stand that a change inside *block* can move:
   * the children of *block* and of every element around it up to the
   * page's column (.projects-page-inner), each by the top edge the
   * screen shows it at.  A page that scrolls with the change moves all
   * of them.
   *
   * @param {Element} block An element of the page's column.
   * @returns {Map<Element, number>|null} The top of each block that has
   *     a box; null where nothing may move.
   */
  function seen(block) {
    if (global.KissPresence.atOnce(block)) return null;
    const tops = new Map();
    for (let around = block; ; around = around.parentElement) {
      for (const child of around.children) {
        const [box] = child.getClientRects();
        if (box) tops.set(child, box.top);
      }
      if (around.classList.contains('projects-page-inner')) return tops;
    }
  }

  /**
   * Glide to its place every block that the page's change put
   * elsewhere since *tops* were noted (seen).  The layout is final:
   * the frame of the change draws a block where it stood, and from
   * there it comes to rest.  A block inside one that moved is carried
   * by it and glides by the rest of its own way.  A block that glides
   * takes no press: it passes over what the press is meant for.  What
   * a change within this one has glided already is counted once: such
   * a block is found where it is drawn.
   *
   * @param {Map<Element, number>|null} tops What seen returned.
   */
  function settle(tops) {
    if (!tops) return;
    const moves = new Map();
    for (const [block, top] of tops) {
      const [box] = block.getClientRects();
      if (box) moves.set(block, box.top - top);
    }
    for (const [block, move] of moves) {
      const own = move - (moves.get(block.parentElement) || 0);
      if (Math.abs(own) < 1) continue;
      block.animate(
        [
          {transform: `translateY(${-own}px)`, pointerEvents: 'none'},
          {transform: 'none', pointerEvents: 'none'},
        ],
        GLIDE,
      );
    }
  }

  /**
   * Take *el*, which is about to be hidden, out of the flow and keep
   * what it holds drawn where the screen shows it: its room closes at
   * once, and its picture fades there (KissPresence.leave).  It hangs
   * where the flow would have put it (no `top`, no `left`: no block
   * that glides around it changes what it is placed against), shifted
   * to where it stood; where the page came down with its room (a page
   * at its end), settle holds it there against the blocks that glide.
   * showOrHide takes these styles off again.
   *
   * @param {HTMLElement} el The element, shown and in the flow.
   */
  function park(el) {
    if (global.KissPresence.atOnce(el)) return;
    // What it holds, not its box: out of the flow, a box keeps the
    // margins of its children inside.
    const held = document.createRange();
    held.selectNodeContents(el);
    const stood = held.getBoundingClientRect();
    Object.assign(el.style, {
      position: 'absolute',
      width: el.getBoundingClientRect().width + 'px',
    });
    const hangs = held.getBoundingClientRect();
    el.style.translate = `${stood.left - hangs.left}px ${stood.top - hangs.top}px`;
  }

  /**
   * The panel *el* of a deleted project has left *list*: leave its
   * picture where it stood, a copy that fades out and is gone
   * (KissPresence.remove, which closes it off from the pointer, the
   * keyboard and a screen reader).  The copy shows what the fields
   * held (a copied list alone would show its first choice); it is no
   * panel of a project and has none of the ids, names and labels a
   * script or a form goes by, and the list or the folder dialog of
   * main.js that was open in the panel is not in it.  It hangs at the
   * end of the list, out of the flow, so that the panels keep their
   * places in the list, and is noted in *tops* where the panel stood:
   * settle holds it there while the list glides.
   *
   * @param {HTMLElement} el The panel, taken out of the list.
   * @param {HTMLElement} list The list it was in, as the change of the
   *     page has left it.
   * @param {Map<Element, number>|null} tops Where the panels stood
   *     (seen); null where nothing may move.
   */
  function leavePicture(el, list, tops) {
    if (!tops || !tops.has(el)) return;
    const picture = el.cloneNode(true);
    const lists = el.querySelectorAll('select');
    const copies = picture.querySelectorAll('select');
    for (let i = 0; i < lists.length; i++) copies[i].value = lists[i].value;
    for (const picker of picture.querySelectorAll(
      '#model-dropdown, #folder-picker',
    ))
      picker.remove();
    for (const part of [picture, ...picture.querySelectorAll('*')]) {
      for (const name of [
        'id',
        'name',
        'for',
        'data-project-id',
        'data-machine',
      ])
        part.removeAttribute(name);
    }
    picture.setAttribute('aria-hidden', 'true');
    Object.assign(picture.style, {
      position: 'absolute',
      width: list.getBoundingClientRect().width + 'px',
    });
    list.append(picture);
    const stood = tops.get(el);
    picture.style.translate = `0 ${stood - picture.getBoundingClientRect().top}px`;
    tops.set(picture, stood);
    global.KissPresence.remove(picture);
  }

  // projects-coverage:start
  /**
   * Show *el*, which is hidden, or hide it, which is shown: at once
   * for the page, while its picture fades in or out (KissPresence of
   * main.js, which makes this page).  One that leaves gives up its
   * room at once (park).  The caller glides the blocks that this
   * moves (seen, settle).
   */
  function showOrHide(el, shown) {
    if (shown) {
      Object.assign(el.style, {position: '', width: '', translate: ''});
      el.hidden = false;
      global.KissPresence.come(el);
    } else {
      park(el);
      global.KissPresence.leave(el, hide);
    }
  }

  /**
   * Show or hide *el*, which comes and goes by its `hidden`; one that
   * is as asked already is left alone.  Its picture fades in or out,
   * and the blocks its coming or going moved glide to their places
   * (showOrHide).
   */
  function setShown(el, shown) {
    if (el.hidden !== shown) return;
    const tops = seen(el.parentElement);
    showOrHide(el, shown);
    settle(tops);
  }

  /** Fold or unfold the key group headed by *button*. */
  function toggleSubpanel(button) {
    const body = button.nextElementSibling;
    setShown(body, body.hidden);
    button.classList.toggle('expanded', !body.hidden);
    button.setAttribute('aria-expanded', String(!body.hidden));
  }

  /**
   * What *panel*'s project overrides: nothing, for a new project.  A
   * project saved when one box stood for both chat sounds stored that
   * box as `victory_sound`: it reads as the project's choice for each
   * of the two sounds it does not name, and a save that changes one of
   * the two has the daemon store both in its place (changesOf).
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
   * Have *panel* say which machine its project is on: in its
   * `data-machine`, which the lists of its models and folders go by
   * (pickFieldMachine of main.js), and in the line over its name,
   * which is hidden where the page names no machine (`machineLabel`
   * of main.js).
   */
  function paintMachine(panel, page) {
    const machine = machineOf(panel);
    const line = field(panel, '.project-machine');
    panel.el.dataset.machine = machine;
    line.textContent = page.deps.machineLabel(machine);
    line.hidden = !line.textContent;
  }

  /**
   * Fill *panel*'s settings fields (the budget, the models, the
   * folder, the check boxes, the sounds and the keys) with the
   * settings of its project's machine (ProjectsPage.settingsOf)
   * overlaid with what its project overrides; the model, the fallback
   * model and the folder show the project's own, else the ones of that
   * machine's Settings sheet (its `config.default_model`,
   * `config.refusal_fallback_model` and `config.default_work_dir`),
   * written out either way.  A field the user edited keeps the edit;
   * the others follow the settings as the page last heard of them.
   * The panel names that machine (paintMachine).
   */
  function paintSettings(panel, page) {
    paintMachine(panel, page);
    const {config, apiKeys} = page.settingsOf(panel);
    const own = ownSettings(panel);
    const settings = Object.assign({}, config, own);
    const keys = Object.assign({}, apiKeys, own.api_keys);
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
      if (control.selectedIndex === -1) control.value = config[setting];
    }
    for (const input of panel.el.querySelectorAll('input[data-key]')) {
      if (!panel.edited.has(input)) input.value = keys[input.dataset.key] || '';
    }
    paintNotes(panel, page);
  }

  /**
   * Fill *panel*'s fields with the settings of its project's machine
   * overlaid with what its project overrides, and drop the user's
   * unsaved edits.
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
    setShown(field(panel, '.project-confirm'), false);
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
   * already, with the fields in *edited*, the ones the user edited, as
   * the form shows them.  A field the user left alone is not read.  It
   * shows this page's copy of the product's settings, which is older
   * than the daemon's once another page has changed them (or blank,
   * before the daemon has sent any), and the daemon keeps what differs
   * from its own as the project's.
   */
  function collectSettings(panel, page, edited) {
    const own = ownSettings(panel);
    const settings = Object.assign({}, own, {
      api_keys: Object.assign({}, own.api_keys),
    });
    for (const [selector, , setting] of PICK_FIELDS) {
      const button = field(panel, selector);
      if (edited.has(button)) settings[setting] = button.dataset.value;
    }
    // A number box holds a number or nothing, which follows the product.
    const budget = field(panel, '.project-max-budget');
    if (edited.has(budget)) {
      delete settings.max_budget;
      if (budget.value !== '') settings.max_budget = Number(budget.value);
    }
    for (const control of panel.el.querySelectorAll('[data-setting]')) {
      if (edited.has(control))
        settings[control.dataset.setting] = held(control);
    }
    // The chat sounds and the notices are preferences of this browser
    // (main.js browserChatChoices), not settings of the product: the
    // project keeps its choice for one only while it differs.
    const config = page.settingsOf(panel).config;
    for (const choice of BROWSER_CHOICES) {
      if (settings[choice] === config[choice]) delete settings[choice];
    }
    for (const input of panel.el.querySelectorAll('input[data-key]')) {
      if (edited.has(input))
        settings.api_keys[input.dataset.key] = input.value.trim();
    }
    return settings;
  }

  /**
   * What the user's edits change in a panel's project: *sent* is the
   * project its save sends, *untouched* the one it would send had the
   * user edited nothing.  'name', 'description', 'settings.<key>' for
   * a setting and 'api_keys.<NAME>' for an API key, each one set,
   * replaced or dropped.  The daemon writes those and keeps the rest
   * as it has the project stored: the fields the user left alone are
   * sent as the panel's project has them, which is older than the
   * daemon's once another page has saved the project and the list that
   * says so is still on its way.  What the page does to the settings on
   * its own is in both projects and so not named: a choice that is this
   * browser's too is left out, and the one box there was for both chat
   * sounds is sent as the two (ownSettings); the daemon stores the two
   * in its place once a save names one of them.  A save names what the
   * saves before it changed as well, until the daemon confirms one
   * (ProjectsPage.save): a field set back since is as the panel's
   * project has it, and not as the daemon does once it took the
   * earlier save.
   */
  function changesOf(untouched, sent) {
    const changed = ['name', 'description'].filter(
      key => sent[key] !== untouched[key],
    );
    const was = untouched.settings;
    const now = sent.settings;
    for (const key of Object.keys(Object.assign({}, was, now))) {
      if (key !== 'api_keys' && was[key] !== now[key])
        changed.push('settings.' + key);
    }
    // A key box emptied is no key: as before, for a project without it.
    for (const name of Object.keys(now.api_keys)) {
      if (now.api_keys[name] !== (was.api_keys[name] || ''))
        changed.push('api_keys.' + name);
    }
    return changed;
  }

  /** The Projects page built in one host element. */
  class ProjectsPage {
    /**
     * @param {HTMLElement} host The empty element the page fills.
     * @param {{api: object, machine: Function, machineLabel: Function, wirePickField: Function, dressSecretInput: Function, sounds: object, previewSound: Function, desktopNoticeNote: Function, askDesktopNotices: Function, shareText: Function, close: Function}} deps
     *   What the page needs from main.js (see the head of this file).
     */
    constructor(host, deps) {
      this.host = host;
      this.deps = deps;
      this.settings = new Map(); // machine -> its {config, apiKeys}
      this.panels = new Map(); // project id -> its panel
      this.painted = false; // whether update has painted the list once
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
     * @param {{projects: Array<object>, settings: Map<string, {config: object, apiKeys: object}>}} data
     *   The projects, this daemon's (oldest first) before those of the
     *   registered machines, each with its `machine`; and the settings
     *   and key values of each machine that has sent them, by its
     *   name ('' for this daemon's).
     */
    update(data) {
      this.settings = data.settings;
      const list = this.host.querySelector('.projects-list');
      const tops = seen(list);
      const kept = new Map();
      for (const [index, project] of data.projects.entries()) {
        const had = this.panels.get(project.id);
        const panel = had || makePanel(project, this.deps);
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
        // A project made in another window arrives on a page the user
        // looks at: its panel fades in.  The panels of the first paint
        // are there with the page.
        if (!had && this.painted) global.KissPresence.come(panel.el);
        if (panel.dirty || panel.requestId) paintPin(panel, project.isPinned);
        repaintPanel(panel, this);
        // @@singularity:paint-access-call@@
      }
      // The panel of a project that is gone leaves the page at once,
      // with all it holds; what fades is a picture of it, and the
      // panels under it glide up (leavePicture, settle).  The pictures
      // are hung once the list is where the repaint leaves it: every
      // such panel out, and the line of an empty page over it or gone.
      const gone = [];
      for (const [id, panel] of this.panels) {
        if (kept.has(id)) continue;
        panel.el.remove();
        gone.push(panel.el);
      }
      this.panels = kept;
      const empty = this.host.querySelector('.projects-empty');
      if (empty.hidden === !kept.size) showOrHide(empty, !kept.size);
      for (const el of gone) leavePicture(el, list, tops);
      settle(tops);
      this.followMachine();
      this.painted = true;
    }

    /**
     * The settings *panel* is filled with and compared against: those
     * of the machine its project is on.
     *
     * @param {object} panel A panel of the page.
     * @returns {{config: object, apiKeys: object}} That machine's
     *     settings and key values; none while it has sent none.
     */
    settingsOf(panel) {
      return this.settings.get(machineOf(panel)) || NO_SETTINGS;
    }

    /**
     * Point the New project panel at the machine the top strip's
     * drop-down shows (`machine` of main.js), where its project is
     * created, and repaint it: it names that machine and shows that
     * machine's settings in the fields the user left alone.  The user
     * may move the drop-down while the panel is open: a model or a
     * folder picked from the lists of the machine the panel leaves is
     * none of the new one's, and gives way to that machine's own.  A
     * create that is on its way stays with the machine it was sent to.
     */
    followMachine() {
      const panel = this.newPanel;
      const machine = panel.requestId ? panel.machine : this.deps.machine();
      if (machine !== panel.machine) {
        panel.machine = machine;
        for (const [selector] of PICK_FIELDS)
          panel.edited.delete(field(panel, selector));
      }
      repaintPanel(panel, this);
    }

    /**
     * Show the New project panel, filled with the settings of the
     * machine the top strip's drop-down shows (followMachine), in
     * place of the New project button: the panel stays until the page
     * closes, so the button has nothing left to open.  A page that
     * scrolls to bring the panel into view glides there as the blocks
     * under the panel do (settle): one glide for all of it, so that
     * the page scrolls to where the panel lies, not to where a glide
     * under way draws it.
     */
    openNewProject() {
      const button = this.host.querySelector('.projects-new-btn');
      const tops = seen(button.parentElement);
      this.followMachine();
      showOrHide(button, false);
      showOrHide(this.newPanel.el, true);
      reveal(this.newPanel);
      settle(tops);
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
      panel.changed.clear();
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
     * panel.  The New project panel is for the machine the top strip
     * shows again, which the user may have moved while the create was
     * out (followMachine).
     *
     * @param {object} panel The panel whose save is over.
     * @param {string} text The reason, shown in the panel.
     */
    refuse(panel, text) {
      panel.requestId = '';
      panel.dirty = true;
      reclaimSent(panel);
      if (panel.project) {
        paintSettings(panel, this);
      } else {
        lockForm(panel, false);
        this.followMachine();
      }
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
        setShown(field(panel, '.project-confirm'), true);
      else if (kind.contains('project-delete-no'))
        setShown(field(panel, '.project-confirm'), false);
      else if (kind.contains('project-delete-yes')) {
        this.deps.api.deleteProject(
          onMachine(panel, {projectId: panel.project.id}),
        );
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
     * The pin button: a project's pin is stored at once, on the
     * project's machine; the New project panel's is an edit of its
     * form and travels with its save.
     *
     * @param {object} panel The panel whose pin was pressed.
     */
    togglePin(panel) {
      if (panel.project) {
        this.deps.api.setProjectPinned(
          onMachine(panel, {
            projectId: panel.project.id,
            pinned: !panel.project.isPinned,
          }),
        );
      } else {
        paintPin(panel, !pinShown(panel));
        panel.dirty = true;
      }
    }

    /**
     * Send *panel*'s form to the daemon, for the machine its project
     * is on (onMachine); a form without a name is not sent, and a
     * page that scrolls to bring its name box into view glides there
     * (settle).  What is sent is no unsaved edit: only
     * what is typed from now on is one.  The edits of a save still out
     * go along: its answer is no longer the panel's.  The save of a
     * project the daemon has says what it changes (changesOf), and
     * what the saves before it did that the daemon has not confirmed:
     * one still out or let go of (cancel), one refused, one the
     * connection dropped under.  The New project panel's form is
     * locked until the daemon answers (lockForm).
     *
     * @param {object} panel The panel whose Save was pressed.
     */
    save(panel) {
      const name = textToSave(panel, '.project-name', 'name');
      if (!name) {
        const tops = seen(panel.el);
        showError(panel, 'A project needs a name.');
        field(panel, '.project-name').focus();
        settle(tops);
        return;
      }
      // A folder selected in the folder dialog is checked first
      // (main.js selectPickedFolder): the form waits for it.
      if (panel.el.querySelector('.project-workdir[aria-busy="true"]')) {
        showError(
          panel,
          'The folder is still being checked; save once it shows.',
        );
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
        settings: collectSettings(panel, this, panel.edited),
      };
      const request = {project, requestId: panel.requestId};
      if (panel.project) {
        project.id = panel.project.id;
        const untouched = Object.assign({}, panel.project, {
          settings: collectSettings(panel, this, new Set()),
        });
        for (const change of changesOf(untouched, project))
          panel.changed.add(change);
        request.changed = Array.from(panel.changed);
      } else project.isPinned = pinShown(panel);
      this.deps.api.saveProject(onMachine(panel, request));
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
// projects-coverage:end
