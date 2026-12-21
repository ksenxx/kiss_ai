// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// No modal dialog in the web app, and none comes back: what came after
// the former dialogs (those are in noModalDialogs.test.js).
//
// The forms of the Machines section are driven open on the real page,
// each by the control that opens it.  Each is inline (assertInline): on
// show where it was asked for, with no dialog in the page, no layer
// over the window, the text box of the chat in reach, and Tab free to
// leave it at either end.  The page has no such layer, not even on a
// phone, whose chats are a card with no dimming behind it; one that a
// page does have is seen.
//
// The sources are then read, so that none can be built again: no script
// of the app calls alert, confirm, prompt or .showModal(, sets
// aria-modal or names a <dialog> or the role of one, and no stylesheet
// draws a backdrop.  The vendored libraries (the ones eslint.config.mjs
// leaves out) are not the app's.
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const h = require('./ui_antipattern_harness');
const s2 = require('./simplify2_harness');
const {
  MEDIA,
  scriptFindings,
  styleFindings,
  ownScripts,
  layersOver,
  assertInline,
} = require('./noModalDialogs_helpers');

// The pages of what came after the former dialogs: the runner closes
// them when a test has ended.
const windows = [];
const {test, report} = h.makeRunner({windows});

// The stylesheets chat.html links.
const SERVED_CSS = ['main.css', 'remote-codex.css', 'brand.css'];

/**
 * A connected page that has what came after the former dialogs (the
 * list of the machines, media/machinesPane.js), styled as it is served.
 * @param {boolean} [desktop] False for the layout of a phone.
 * @returns {{win: Window, posted: object[], wrong: string[]}} The page,
 *     what it sent, and what went wrong on it: the native dialogs it
 *     asked that the harness does not forbid, and the exceptions it
 *     left uncaught.
 */
function makeLaterPage(desktop = true) {
  const wrong = [];
  const {win, posted} = s2.makePage({
    bodyClass: 'remote-chat',
    extraScripts: ['machinesPane.js'],
    beforeScripts(w) {
      s2.stubRaf(w);
      s2.stubDesktop(w, desktop);
      h.forbidNativeDialogs(w);
      w.alert = () => wrong.push('alert');
      w.HTMLDialogElement.prototype.showModal = () => wrong.push('showModal');
      w.addEventListener('error', e => wrong.push(e.message));
    },
  });
  windows.push(win);
  for (const name of SERVED_CSS) {
    const style = win.document.createElement('style');
    style.textContent = fs.readFileSync(path.join(MEDIA, name), 'utf8');
    win.document.head.appendChild(style);
  }
  h.send(win, {type: 'daemonStatus', connected: true});
  return {win, posted, wrong};
}

async function main() {
  await test('the forms of the Machines section open in the section: the new name and the questions of a machine in its row, the form that adds one under the list', () => {
    const page = makeLaterPage();
    const {win} = page;
    const machine = (name, local) => ({
      name,
      label: name,
      address: `https://${name}:8787`,
      fingerprint: 'aaaa-bbbb',
      local,
      status: 'reachable',
      error: '',
    });
    h.send(win, {
      type: 'machines',
      machines: [machine('here', true), machine('vm', false)],
      action: '',
      name: '',
      error: '',
    });
    const pane = h.byId(win, 'meta-machines-pane');
    const row = pane.querySelector('.machines-row[data-machine="vm"]');
    const press = act => h.click(win, row.querySelector(`[data-act="${act}"]`));
    // Rename and Reboot are under the row's line: unfold it.
    press('more');
    press('rename');
    const name = row.querySelector('.machines-rename-input');
    assertInline(page, 'the new name of a machine', name, row);
    h.key(win, name, 'Escape');
    for (const act of ['reboot', 'remove']) {
      press(act);
      assertInline(page, `the question of "${act}"`, row.querySelector('.machines-question'), row);
      press('no');
    }
    h.click(win, pane.querySelector('.machines-add-open'));
    assertInline(
      page,
      'the form that adds a machine',
      pane.querySelector('.machines-add-form'),
      pane.querySelector('.machines-add'),
    );
  });

  await test('a layer over the window is seen where a page has one; the chats of a phone have no dimming behind them', () => {
    const {win} = makeLaterPage(false);
    h.click(win, h.byId(win, 'menu-btn'));
    assert.ok(h.byId(win, 'sidebar').classList.contains('open'));
    assert.deepStrictEqual(layersOver(win), []);
    const dimming = win.document.createElement('div');
    dimming.id = 'dimming';
    dimming.style.cssText = 'position: fixed; top: 0; right: 0; bottom: 0; left: 0';
    win.document.body.appendChild(dimming);
    assert.deepStrictEqual(layersOver(win), ['dimming']);
  });

  await test('no script of the app asks a native dialog or builds a modal one', () => {
    const scripts = ownScripts();
    assert.ok(scripts.includes('main.js') && scripts.includes('transport.js'));
    assert.deepStrictEqual(scripts.flatMap(scriptFindings), []);
  });

  await test('no stylesheet of the app draws the backdrop of a dialog', () => {
    const sheets = fs.readdirSync(MEDIA).filter(f => f.endsWith('.css'));
    assert.ok(SERVED_CSS.every(name => sheets.includes(name)));
    const read = name => fs.readFileSync(path.join(MEDIA, name), 'utf8');
    assert.deepStrictEqual(
      sheets.flatMap(name => styleFindings(name, read(name))),
      [],
    );
    const sample = [
      '/* A ::backdrop in a comment,',
      '   or a :modal, is none. */',
      '.sheet::backdrop { background: black; }',
      '.sheet:modal { margin: auto; }',
    ].join('\n');
    assert.deepStrictEqual(styleFindings('sample.css', sample), [
      'sample.css:3 ::backdrop',
      'sample.css:4 :modal',
    ]);
  });

  report('noModalDialogsLater');
}

main();
