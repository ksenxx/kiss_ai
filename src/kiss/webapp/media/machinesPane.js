// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Machines pane (window.MachinesPane): every machine the daemon's
// `machines` events list, this machine first, each on one line: its
// name, its state, a fold button and, for a registered machine, its
// Delete button.  The fold button unfolds the rest under the line:
// the machine's address, why it is not reached, the fingerprint of
// its key behind a disclosure, its load (the processors, the memory
// and the busiest disk over the last minutes, asked of the machine's
// daemon with `getMachineLoad` every few seconds while it shows and
// answered with `machineLoad`), and the buttons that rename and
// reboot it.
// The owner renames a registered machine in place, restarts the
// operating system of a machine and deletes a registered machine,
// each asked for inline in the machine's row, and adds a machine with
// an inline form.  All of these are `machineAction` commands; the
// answer is a `machines` event that names the action, whose `error`
// is shown in the row (or the form) and whose `info` as a note.
// Under the list are the forms of the `/machine` command, each with a
// button that puts it into the chat's text box.
//
// A row is kept for as long as its machine is listed and is updated
// in place: a list that comes while a name is typed takes neither the
// name nor the keyboard away.  Another machine registered under the
// name gets a row of its own, and each command of a row carries the
// fingerprint and the address of the machine it was asked of, so that
// the daemon does to no other machine what was confirmed for that one.
(function () {
  'use strict';

  // What the row of this machine is filed under, and the `name` its
  // commands carry: the daemon reads '' as itself, whereas its host
  // name may be the name of a registered machine too.
  const LOCAL = '';

  // The forms of the /machine command (machine_sea.py's help text).
  const EXAMPLES = [
    '/machine add user@host',
    '/machine add <name> <https://url> <password>',
    '/machine rename <name> <new name>',
    '/machine remove <name>',
    '/machine list',
  ];

  const ABOUT =
    'The /machine command adds, renames, removes and lists the machines ' +
    'registered here; their tasks show next to the local ones, and a ' +
    'chat can run on any of them.';

  // What a row (or the form) says while its `machineAction` is awaited.
  const BUSY = {
    add: 'Adding\u2026',
    rename: 'Renaming\u2026',
    reboot: 'Asking for the reboot\u2026',
    remove: 'Deleting\u2026',
  };

  // The button and the question of what a row asks before it acts
  // (%s is the machine's name).  A rename asks nothing: its box is
  // the question.
  const QUESTIONS = {
    rename: ['Rename', ''],
    reboot: ['Reboot', 'Reboot %s? Tasks running there are interrupted.'],
    remove: [
      'Delete',
      'Delete %s? This machine forgets it and asks it to forget this machine.',
    ],
  };

  const STATES = {
    reachable: 'reachable',
    unreachable: 'not reachable',
    checking: 'checking\u2026',
  };

  const AWAY = 'Not sent: the daemon of this machine is away.';
  const LOST = 'The daemon of this machine went away before it answered.';

  // The chevron of a row's fold button and the bin of its Delete
  // button, as the Chats sidebar draws them (main.js
  // SIDEBAR_COLLAPSE_SVG and SIDEBAR_DELETE_SVG).  A button's label
  // says what it does: its picture is none to a screen reader.
  const STROKES =
    ' viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"' +
    ' stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">';
  const CHEVRON =
    '<svg width="12" height="12"' +
    STROKES +
    '<polyline points="6 9 12 15 18 9"/></svg>';
  const BIN =
    '<svg width="11" height="12"' +
    STROKES +
    '<path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>' +
    '<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>' +
    '<path d="M10 11v6"/><path d="M14 11v6"/></svg>';

  // The figures of a machine's load, in the order a sample of a
  // `machineLoad` has them after its time ([time, cpu, memory, io],
  // each in percent): what the graph's line and the legend's entry of
  // each are filed under, and what the figure is called.
  const SERIES = [
    ['cpu', 'CPU'],
    ['memory', 'Memory'],
    ['io', 'I/O'],
  ];

  // How often the load of an unfolded machine is asked, in
  // milliseconds: as often as its daemon takes a sample.
  const LOAD_POLL_MS = 3000;

  // The load of a machine: a line each for its processors, its memory
  // and its busiest disk over the last minutes (the graph is 100
  // percent high, the newest sample at its right edge), the latest
  // figure of each under them and, while there is no sample, why.
  // The picture is a little higher than the 100 percent, so a line at
  // 0 or at 100 is drawn whole.
  const LOAD =
    '<div class="machines-load" role="group" aria-label="Load">' +
    '<div class="machines-load-chart">' +
    '<svg class="machines-load-graph" viewBox="0 -4 100 108"' +
    ' preserveAspectRatio="none" aria-hidden="true">' +
    '<path d="M0 25H100M0 50H100M0 75H100"/>' +
    '<polyline data-series="cpu"/><polyline data-series="memory"/>' +
    '<polyline data-series="io"/></svg>' +
    '<div class="machines-load-legend">' +
    '<span data-series="cpu"></span><span data-series="memory"></span>' +
    '<span data-series="io"></span>' +
    '<span class="machines-load-span"></span></div></div>' +
    '<div class="machines-load-note sidebar-panel-sub"></div></div>';

  // A machine's row: its line, what the fold button unfolds under it
  // (.machines-details), and what the row asks and answers.  What is
  // the machine's own goes in as text.
  const ROW =
    '<div class="sidebar-panel-row-top">' +
    '<span class="machines-name sidebar-panel-name"></span>' +
    '<input class="machines-rename-input" type="text" maxlength="63"' +
    ' autocomplete="off" autocapitalize="off" spellcheck="false">' +
    '<span class="machines-state sidebar-panel-badge"></span>' +
    '<button type="button" class="sidebar-item-collapse" data-act="more"' +
    ' data-tooltip="Details">' +
    CHEVRON +
    '</button>' +
    '<button type="button" class="sidebar-item-delete" data-act="remove"' +
    ' data-tooltip="Delete">' +
    BIN +
    '</button></div>' +
    '<div class="machines-details">' +
    '<div class="machines-address sidebar-panel-sub"></div>' +
    '<div class="machines-reason sidebar-panel-sub"></div>' +
    '<details class="machines-key"><summary>Key</summary>' +
    '<code class="machines-fingerprint"></code></details>' +
    LOAD +
    '<div class="machines-actions">' +
    '<button type="button" class="sidebar-confirm-no" data-act="rename">Rename</button>' +
    '<button type="button" class="sidebar-confirm-no" data-act="reboot">Reboot</button>' +
    '</div></div>' +
    '<div class="machines-question">' +
    '<span class="machines-question-text"></span>' +
    '<button type="button" class="sidebar-confirm-yes" data-act="yes"></button>' +
    '<button type="button" class="sidebar-confirm-no" data-act="no">Cancel</button>' +
    '</div>' +
    '<p class="machines-error" role="alert"></p>' +
    '<p class="machines-note" role="status"></p>';

  // "Add a machine": the two ways `/machine add` has.  A field of one
  // way alone names it (data-way).
  const ADD =
    '<button type="button" class="machines-add-open sidebar-confirm-no">Add a machine</button>' +
    '<form class="machines-add-form sidebar-inline-form" novalidate>' +
    '<fieldset class="machines-add-ways">' +
    '<legend class="sidebar-inline-form-label">How this machine reaches it</legend>' +
    '<label><input type="radio" name="way" value="ssh" checked> An SSH login</label>' +
    '<label><input type="radio" name="way" value="url"> Its URL and password</label>' +
    '</fieldset>' +
    '<label data-way="ssh"><span class="sidebar-inline-form-label">SSH login</span>' +
    '<input name="login" type="text" placeholder="user@host" autocomplete="off"' +
    ' autocapitalize="off" spellcheck="false"></label>' +
    '<label data-way="url"><span class="sidebar-inline-form-label">URL</span>' +
    '<input name="url" type="url" placeholder="https://host:8787" autocomplete="off"></label>' +
    '<label data-way="url">' +
    '<span class="sidebar-inline-form-label">The machine\u2019s password</span>' +
    '<input name="password" type="password" autocomplete="new-password"></label>' +
    '<label><span class="sidebar-inline-form-label">Name (optional)</span>' +
    '<input name="name" type="text" maxlength="63" autocomplete="off"' +
    ' autocapitalize="off" spellcheck="false"></label>' +
    '<div class="sidebar-inline-form-buttons">' +
    '<button type="submit" class="sidebar-confirm-yes sidebar-inline-form-save">Add</button>' +
    '<button type="button" class="machines-add-cancel sidebar-confirm-no">Cancel</button>' +
    '</div></form>' +
    '<p class="machines-error machines-add-error" role="alert"></p>' +
    '<p class="machines-note machines-add-note" role="status"></p>';

  /**
   * Show `text` in `el`, which is hidden while it has nothing to say.
   *
   * @param {Element} el The element.
   * @param {string} text What it says.
   */
  function say(el, text) {
    el.textContent = text;
    el.hidden = !text;
  }

  /**
   * Whether the listed machines `a` and `b` are one machine: by the
   * fingerprint of its key, or by its address while either is listed
   * without a key (an entry of an older version, not reached since).
   *
   * @param {Object} a A row of a `machines` event.
   * @param {Object} b Another one.
   * @returns {boolean} True for one machine.
   */
  function sameMachine(a, b) {
    return a.fingerprint && b.fingerprint
      ? a.fingerprint === b.fingerprint
      : a.address === b.address;
  }

  /**
   * Whether the key `e` is the input method's: it composes a text (a
   * candidate is chosen with Enter, the composition left with Escape)
   * and is no key of the page.
   *
   * @param {KeyboardEvent} e The keydown.
   * @returns {boolean} True while a text is composed.
   */
  function composing(e) {
    return e.isComposing || e.keyCode === 229;
  }

  /**
   * Render the Machines pane into `opts.el`.
   *
   * @param {{el: Element, send: function(Object): void,
   *     canManage: function(): boolean,
   *     insertPrompt: function(string): void}} opts The pane's element;
   *     `send` posts a command to the daemon; `canManage` says whether
   *     the page's user is the machine's owner (anyone else sees the
   *     list and the examples, and no button that changes anything);
   *     `insertPrompt` puts a text into the chat's text box.
   * @returns {{machines: function(Object): void,
   *     load: function(Object): void,
   *     disconnected: function(): void}} `machines(ev)` takes every
   *     `machines` event of the daemon and `load(ev)` every
   *     `machineLoad` one; `disconnected()` says that the daemon is
   *     away: nothing is sent until its next `machines` event.
   */
  function create(opts) {
    const {el, send, canManage, insertPrompt} = opts;
    const doc = el.ownerDocument;
    // The row of each listed machine by its key (the machine's name,
    // LOCAL for this machine): {key, el, machine, open, load, editing,
    // busy, error, note, rebooted}.  `open` says whether the row is
    // unfolded, `load` is the machine's last `machineLoad`, `editing`
    // what the row asks ('rename', 'reboot', 'remove'), `busy` what it
    // says while its answer is awaited.
    let rows = new Map();
    // The timer that asks for the load of the unfolded machines.
    let loadTimer = 0;
    // Who awaits the answer to which command (a row, or the form), by
    // the number the command is sent with (`generation`), which the
    // daemon repeats in every answer to it; a row renamed meanwhile is
    // still that row.  An answered command is forgotten, but for the
    // last reboot a row was told has begun (its `rebooted`): that one
    // is answered a second time when its command failed.
    let asked = 0;
    const awaited = new Map();
    // "Add a machine": {open, busy, error, note}.
    const adder = {open: false, busy: '', error: '', note: ''};
    let away = false;

    el.classList.add('machines-pane');
    el.innerHTML =
      '<p class="machines-error machines-list-error" role="alert" hidden></p>' +
      '<ul class="machines-list sidebar-panel-list" aria-label="Machines"></ul>' +
      '<p class="machines-note machines-notice" role="status" hidden></p>' +
      '<div class="machines-add">' +
      ADD +
      '</div>' +
      '<section class="machines-usage" aria-label="Using /machine">' +
      '<div class="machines-usage-title">Using /machine</div>' +
      '<p class="machines-usage-about sidebar-panel-sub"></p>' +
      '<ul class="machines-examples"></ul></section>';
    const listError = el.querySelector('.machines-list-error');
    const list = el.querySelector('.machines-list');
    // What the daemon says of a machine that is not listed (any more).
    const notice = el.querySelector('.machines-notice');
    const form = el.querySelector('.machines-add-form');
    const addOpen = el.querySelector('.machines-add-open');
    const examples = el.querySelector('.machines-examples');
    el.querySelector('.machines-usage-about').textContent = ABOUT;
    for (const text of EXAMPLES) {
      const example = doc.createElement('li');
      example.className = 'machines-example';
      example.innerHTML =
        '<code></code>' +
        '<button type="button" class="sidebar-confirm-no">Use</button>';
      example.firstChild.textContent = text;
      example.lastChild.setAttribute(
        'aria-label',
        'Put ' + text + ' into the chat box',
      );
      examples.appendChild(example);
    }

    /**
     * Make the row of the machine filed under `key`.
     *
     * @param {string} key The machine's name, LOCAL for this machine.
     * @returns {Object} The row.
     */
    function makeRow(key) {
      const rowEl = doc.createElement('li');
      rowEl.className = 'machines-row';
      // What the keyboard goes to when the button it was on is gone.
      rowEl.tabIndex = -1;
      rowEl.dataset.machine = key;
      rowEl.innerHTML = ROW;
      return {
        key,
        el: rowEl,
        machine: null,
        open: false,
        load: {samples: [], error: ''},
        editing: '',
        busy: '',
        error: '',
        note: '',
        rebooted: null,
      };
    }

    /**
     * Whether `row` shows the load of its machine: it is unfolded, the
     * page's user is the machine's owner (the daemon tells no one
     * else) and the machine answers.
     *
     * @param {Object} row The row.
     * @returns {boolean} True while the load shows.
     */
    function loadShown(row) {
      return row.open && canManage() && row.machine.status === 'reachable';
    }

    /**
     * Paint the load of the machine of `row` from its last
     * `machineLoad`: a line per figure over the seconds the machine
     * keeps, the newest sample at the right edge and a figure the
     * machine does not have left out, and the latest figures under
     * them; without a sample, why there is none, or that the first is
     * awaited.
     *
     * @param {Object} row The row.
     */
    function paintLoad(row) {
      const part = selector =>
        row.el.querySelector('.machines-load ' + selector);
      const {samples, window: seconds, error} = row.load;
      const newest = samples[samples.length - 1];
      row.el.querySelector('.machines-load').hidden = !loadShown(row);
      part('.machines-load-chart').hidden = !newest;
      say(
        part('.machines-load-note'),
        error || (newest ? '' : 'Measuring\u2026'),
      );
      if (!newest) return;
      // Where a sample is across the graph, in percent of its width:
      // one that is `seconds` older than the newest is at the left edge.
      const at = sample => 100 - (100 * (newest[0] - sample[0])) / seconds;
      const drawn = samples.filter(sample => at(sample) >= 0);
      SERIES.forEach(([key, label], i) => {
        const figure = newest[i + 1];
        part('span[data-series="' + key + '"]').textContent =
          label + ' ' + (figure === null ? 'n/a' : Math.round(figure) + '%');
        part('polyline[data-series="' + key + '"]').setAttribute(
          'points',
          drawn
            .filter(sample => sample[i + 1] !== null)
            .map(
              sample =>
                at(sample).toFixed(1) + ',' + (100 - sample[i + 1]).toFixed(1),
            )
            .join(' '),
        );
      });
      part('.machines-load-span').textContent =
        'last ' + Math.round(seconds / 60) + ' min';
    }

    /**
     * Paint `row` from its machine and from what it asks and awaits.
     *
     * @param {Object} row The row.
     */
    function paintRow(row) {
      const m = row.machine;
      const part = selector => row.el.querySelector(selector);
      const renaming = row.editing === 'rename';
      const [yes, question] = QUESTIONS[row.editing] || ['', ''];
      // The row offers what is done to its machine, unless it is
      // asking for one of them.
      const offers = canManage() && !row.editing;
      row.el.classList.toggle('busy', !!row.busy);
      row.el.classList.toggle('down', m.status === 'unreachable');
      row.el.setAttribute('aria-busy', String(!!row.busy));
      part('.machines-name').textContent =
        m.label && m.label !== m.name ? m.name + ' (' + m.label + ')' : m.name;
      part('.machines-name').hidden = renaming;
      part('.machines-rename-input').hidden = !renaming;
      part('.machines-rename-input').setAttribute(
        'aria-label',
        'New name for ' + m.name,
      );
      part('.machines-state').textContent = m.local
        ? 'this machine'
        : STATES[m.status];
      part('[data-act="more"]').setAttribute('aria-expanded', String(row.open));
      part('[data-act="more"]').setAttribute(
        'aria-label',
        'Details of ' + m.name,
      );
      part('.machines-details').hidden = !row.open;
      part('.machines-address').textContent = m.address;
      say(part('.machines-reason'), m.error);
      part('.machines-fingerprint').textContent = m.fingerprint;
      part('.machines-key').hidden = !m.fingerprint;
      paintLoad(row);
      part('.machines-actions').hidden = !offers;
      for (const [act, [label]] of Object.entries(QUESTIONS)) {
        const btn = part('[data-act="' + act + '"]');
        // This machine has no name to change here and is not removed.
        // While the row asks, the Delete button keeps its place on
        // the line, off show (main.css): the fold buttons stay put.
        btn.hidden = !canManage() || (m.local && act !== 'reboot');
        btn.disabled = !!row.busy;
        btn.setAttribute('aria-label', label + ' ' + m.name);
      }
      part('.machines-question').hidden = !row.editing;
      say(
        part('.machines-question-text'),
        question.replace('%s', () => m.name),
      );
      part('[data-act="yes"]').textContent = yes;
      // A rename destroys nothing: its button is a form's Save (the
      // primary fill), not the red of a confirmation.
      part('[data-act="yes"]').classList.toggle(
        'sidebar-inline-form-save',
        renaming,
      );
      say(part('.machines-error'), row.error);
      say(part('.machines-note'), row.busy || row.note);
    }

    /** Paint the "Add a machine" button, form and answer. */
    function paintAdder() {
      const way = form.querySelector('[name="way"]:checked').value;
      el.querySelector('.machines-add').hidden = !canManage();
      addOpen.hidden = adder.open;
      form.hidden = !adder.open;
      for (const label of form.querySelectorAll('[data-way]')) {
        label.hidden = label.dataset.way !== way;
      }
      for (const control of form.elements) control.disabled = !!adder.busy;
      say(el.querySelector('.machines-add-error'), adder.error);
      say(el.querySelector('.machines-add-note'), adder.busy || adder.note);
    }

    /** Paint every row and the form. */
    function paint() {
      for (const row of rows.values()) paintRow(row);
      paintAdder();
    }

    /**
     * Send the `machineAction` `msg` for `asker` (a row, or the form),
     * which is busy until the answer; while the daemon is away nothing
     * is sent, and the asker says so.  The command is sent with a
     * number of its own (`generation`), by which its answers are told
     * from those of every other.  What the daemon said under the list
     * and of the last add is of the registry before this command: it
     * goes.
     *
     * @param {Object} asker The row or the form.
     * @param {Object} msg The command.
     */
    function ask(asker, msg) {
      say(notice, '');
      adder.note = '';
      asker.note = '';
      asker.error = away ? AWAY : '';
      if (away) return;
      asker.busy = BUSY[msg.action];
      asked += 1;
      awaited.set(asked, asker);
      send({...msg, generation: asked});
    }

    /**
     * Have `row` ask what `editing` names: the rename box in place of
     * the name, or the question of a reboot or a removal.
     *
     * @param {Object} row The row.
     * @param {string} editing 'rename', 'reboot' or 'remove'.
     */
    function openRow(row, editing) {
      const input = row.el.querySelector('.machines-rename-input');
      row.editing = editing;
      row.error = '';
      row.note = '';
      input.value = row.machine.name;
      paintRow(row);
      if (editing === 'rename') {
        input.select();
        input.focus();
      } else {
        row.el.querySelector('[data-act="no"]').focus();
      }
    }

    /**
     * Take back what `row` asks; the keyboard returns to the button
     * that asked, or to the fold button when that one was folded away
     * meanwhile.
     *
     * @param {Object} row The row.
     */
    function closeRow(row) {
      const opener = row.el.querySelector('[data-act="' + row.editing + '"]');
      row.editing = '';
      paintRow(row);
      (opener.closest('[hidden]')
        ? row.el.querySelector('[data-act="more"]')
        : opener
      ).focus();
    }

    /**
     * Ask the daemon for the load of every machine whose row shows
     * it: the daemon itself for this machine, and for a registered
     * one with its name, which the daemon passes on to the machine.
     * Nothing is asked while the daemon is away, the page is in the
     * background or the pane is out of sight: it has no box (another
     * tab of its section is picked, or its section or panel is
     * closed), or it is in a part of the page that is out of reach
     * (`inert`: the closed drawer of a narrow page keeps its box, off
     * screen).  Called every LOAD_POLL_MS while a row is unfolded;
     * once none is, the calls end.
     */
    function askLoads() {
      const open = Array.from(rows.values()).filter(row => row.open);
      if (!open.length) clearInterval(loadTimer);
      const unseen = !el.getClientRects().length || el.closest('[inert]');
      if (away || doc.hidden || unseen) return;
      for (const row of open.filter(loadShown)) {
        send(
          row.key === LOCAL
            ? {type: 'getMachineLoad'}
            : {type: 'getMachineLoad', machine: row.key},
        );
      }
    }

    /**
     * Unfold `row`, or fold it: the rest of what is known of its
     * machine and of what is done to it shows under its line.  The
     * load of the unfolded machines is asked now and every
     * LOAD_POLL_MS from now on.
     *
     * @param {Object} row The row.
     */
    function toggleRow(row) {
      row.open = !row.open;
      paintRow(row);
      clearInterval(loadTimer);
      loadTimer = setInterval(askLoads, LOAD_POLL_MS);
      askLoads();
    }

    /**
     * Do what `row` asks: send its command, which names the machine
     * the row lists by its fingerprint and its address too (the daemon
     * tells one machine from another as `sameMachine` does, and
     * refuses when another machine has the name by then).  A rename to
     * no name or to the name the machine has is none.
     *
     * @param {Object} row The row.
     */
    function confirmRow(row) {
      const msg = {
        type: 'machineAction',
        action: row.editing,
        name: row.key,
        fingerprint: row.machine.fingerprint,
        address: row.machine.address,
      };
      if (row.editing === 'rename') {
        msg.newName = row.el
          .querySelector('.machines-rename-input')
          .value.trim();
        if (!msg.newName || msg.newName === row.key) {
          closeRow(row);
          return;
        }
      }
      row.editing = '';
      ask(row, msg);
      paint();
      row.el.focus();
    }

    /**
     * A click in the list: a row's button.
     *
     * @param {Event} e The click.
     */
    function onListClick(e) {
      const btn = e.target.closest('button');
      if (!btn) return;
      const row = rows.get(btn.closest('.machines-row').dataset.machine);
      if (btn.dataset.act === 'yes') confirmRow(row);
      else if (btn.dataset.act === 'no') closeRow(row);
      else if (btn.dataset.act === 'more') toggleRow(row);
      else openRow(row, btn.dataset.act);
    }

    /**
     * A key in a row that asks something: Escape takes it back, Enter
     * in the rename box renames.
     *
     * @param {KeyboardEvent} e The key.
     */
    function onListKeydown(e) {
      const row = rows.get(e.target.closest('.machines-row').dataset.machine);
      if (!row.editing || composing(e)) return;
      if (e.key === 'Escape') {
        // The key is the row's: what else closes on Escape stays open.
        e.preventDefault();
        e.stopPropagation();
        closeRow(row);
      } else if (
        e.key === 'Enter' &&
        e.target.matches('.machines-rename-input')
      ) {
        e.preventDefault();
        confirmRow(row);
      }
    }

    /** Open the form of "Add a machine", the keyboard on its first choice. */
    function openAdder() {
      adder.open = true;
      adder.note = '';
      paintAdder();
      form.querySelector('[name="way"]:checked').focus();
    }

    /** Close the form; the keyboard returns to "Add a machine". */
    function closeAdder() {
      adder.open = false;
      adder.error = '';
      paintAdder();
      addOpen.focus();
    }

    /**
     * The form is submitted: an `add` of the SSH login, or of the URL
     * with the machine's password (as typed), under the name given.
     *
     * @param {Event} e The submit.
     */
    function onAddSubmit(e) {
      e.preventDefault();
      const field = name => form.querySelector('[name="' + name + '"]').value;
      const ssh = form.querySelector('[name="way"]:checked').value === 'ssh';
      const address = (ssh ? field('login') : field('url')).trim();
      if (address) {
        ask(adder, {
          type: 'machineAction',
          action: 'add',
          name: field('name').trim(),
          address,
          machinePassword: ssh ? '' : field('password'),
        });
      } else {
        adder.note = '';
        adder.error = ssh
          ? 'Type the SSH login of the machine (user@host).'
          : 'Type the URL of the machine (https://\u2026).';
      }
      paintAdder();
    }

    /**
     * Escape in the form closes it.
     *
     * @param {KeyboardEvent} e The key.
     */
    function onAddKeydown(e) {
      if (e.key !== 'Escape' || composing(e)) return;
      e.preventDefault();
      e.stopPropagation();
      closeAdder();
    }

    /**
     * A click on an example's button puts the example into the chat's
     * text box.
     *
     * @param {Event} e The click.
     */
    function onExampleClick(e) {
      const use = e.target.closest('button');
      if (use) insertPrompt(use.previousSibling.textContent);
    }

    /**
     * The machine `name` is called `newName` now: its row, with what
     * it asks and awaits, is that machine's still.
     *
     * @param {string} name The name it had.
     * @param {string} newName The name it has.
     */
    function rekey(name, newName) {
      const row = rows.get(name);
      if (!row) return;
      rows.delete(name);
      row.key = newName;
      row.el.dataset.machine = newName;
      rows.set(newName, row);
    }

    /**
     * List `machines` in their order: a machine listed before keeps
     * its row, one listed no more loses it.  So does one whose name
     * another machine has now (it was removed, and that one
     * registered under the name): what its row asked or awaited was of
     * the machine that is gone, and the new one gets a row that asks
     * nothing.  The list's elements are touched only when they or
     * their order changed, and the keyboard stays where it was.
     *
     * @param {Array<Object>} machines The rows of a `machines` event.
     */
    function listRows(machines) {
      const listed = new Map();
      for (const machine of machines) {
        const key = machine.local ? LOCAL : String(machine.name);
        const kept = rows.get(key);
        const row =
          kept && sameMachine(kept.machine, machine) ? kept : makeRow(key);
        row.machine = machine;
        listed.set(key, row);
      }
      rows = listed;
      const els = Array.from(rows.values(), row => row.el);
      const same =
        els.length === list.children.length &&
        els.every((rowEl, i) => rowEl === list.children[i]);
      if (same) return;
      const focused = doc.activeElement;
      list.replaceChildren(...els);
      if (list.contains(focused)) focused.focus();
    }

    /**
     * Note the answer to a `machineAction`: whoever asked (told by the
     * answer's `generation`, the number its command was sent with)
     * stops waiting and shows its `error`, or its `info` as a note.
     * The second answer of a reboot (the command failed) is shown in
     * the row that asked too, and ends no wait: the row may be busy
     * with something asked since the first, another reboot included.
     * What is said to a row that is listed no more (its machine was
     * removed just now), and an answer to no command this pane still
     * knows of, is said under the list.
     *
     * @param {Object} ev The `machines` event, which names an `action`.
     */
    function answer(ev) {
      const waiting = awaited.get(ev.generation);
      awaited.delete(ev.generation);
      const asker =
        waiting ||
        Array.from(rows.values()).find(row => row.rebooted === ev.generation);
      const note = (!ev.error && ev.info) || '';
      if (!asker || (asker !== adder && rows.get(asker.key) !== asker)) {
        say(notice, ev.error || note);
        return;
      }
      asker.error = ev.error;
      asker.note = note;
      if (!waiting) {
        // The second answer of the reboot: there is no third.
        asker.rebooted = null;
        return;
      }
      asker.busy = '';
      if (ev.action === 'reboot' && !ev.error) asker.rebooted = ev.generation;
      if (asker === adder && !ev.error) {
        form.reset();
        adder.open = false;
      }
    }

    /**
     * Take a `machines` event of the daemon: its list, the rename it
     * tells of, and the answer it is to a `machineAction` of this
     * pane.  A list the daemon refuses (a guest's) says why.
     *
     * @param {{machines?: Array<Object>, action?: string, name?: string,
     *     error?: string, info?: string,
     *     renamed?: {name: string, newName: string}}} ev The event.
     */
    function machines(ev) {
      away = false;
      if (ev.renamed)
        rekey(String(ev.renamed.name), String(ev.renamed.newName));
      listRows(Array.isArray(ev.machines) ? ev.machines : []);
      if (ev.action) answer(ev);
      else say(listError, ev.error || '');
      // A row that was asking when the page stopped being the owner's
      // asks no more: nothing is left to confirm.
      if (!canManage()) for (const row of rows.values()) row.editing = '';
      paint();
    }

    /**
     * Take a `machineLoad` event of the daemon: the load of the
     * machine it names, of this machine when it names none.  One for
     * a machine that is listed no more is dropped.
     *
     * @param {{machine?: string, samples: Array<Array<?number>>,
     *     window?: number, error: string}} ev The event: its samples
     *     ([time, cpu, memory, io] each, the oldest first, a figure the
     *     machine does not have null), the seconds they span at most,
     *     and why there is none.
     */
    function load(ev) {
      const row = rows.get(ev.machine || LOCAL);
      if (!row) return;
      row.load = ev;
      paintLoad(row);
    }

    /**
     * The daemon is away: whoever waits for an answer stops waiting
     * and says so, and nothing is sent until the next event.  No
     * answer comes over the connection that is gone, the second one
     * of a reboot included.
     */
    function disconnected() {
      away = true;
      for (const asker of awaited.values()) {
        asker.busy = '';
        asker.error = LOST;
      }
      awaited.clear();
      for (const row of rows.values()) row.rebooted = null;
      paint();
    }

    list.addEventListener('click', onListClick);
    list.addEventListener('keydown', onListKeydown);
    addOpen.addEventListener('click', openAdder);
    form.addEventListener('submit', onAddSubmit);
    form.addEventListener('change', paintAdder);
    form.addEventListener('keydown', onAddKeydown);
    form
      .querySelector('.machines-add-cancel')
      .addEventListener('click', closeAdder);
    examples.addEventListener('click', onExampleClick);
    paintAdder();
    return {machines, load, disconnected};
  }

  window.MachinesPane = {create};
})();
