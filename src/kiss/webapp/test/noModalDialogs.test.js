// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// No modal dialog in the web app, and none comes back.
//
// What used to open as a window over the page (the Settings and Inject
// sheets, the server-reset question, the help of a settings box, the
// folder picker, the tips, the sign-in window) opens in the flow of the
// page.  Here each of them is driven open on the real page, all on one
// page since none shuts the others out any more, and after each nothing
// in the document is a dialog: no open <dialog>, no aria-modal="true"
// and no element with the role of one, in the shadow roots either, and
// no native dialog was asked on the way.
//
// What came after them is driven open the same way, each piece by the
// control that opens it, in noModalDialogsLater.test.js, which reads
// the scripts and the stylesheets as well.
//
// The pages are then read, so that none can be built again: no page
// the app ships carries a dialog, in its markup or in a script written
// into it (a <script> block, an on* attribute, a javascript: URL), nor
// a control that says it opens one (aria-haspopup).
//
// What needs a layout (each sits in the flow next to its control, the
// page beside it still takes clicks, nothing covers the viewport) and
// the password view, which the server builds, are measured in a real
// browser: src/kiss/tests/webapp/test_inline_dialogs.py.
'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const h = require('./ui_antipattern_harness');
const {MEDIA, modalUnder, pageFindings} = require('./noModalDialogs_helpers');

const {test, report} = h.makeRunner();

async function main() {
  await test('every former dialog opens with nothing modal in the page', () => {
    const {win, posted} = h.makePage();
    const doc = win.document;
    // Native dialogs the harness does not forbid yet are recorded here.
    const asked = [];
    win.alert = () => asked.push('alert');
    win.HTMLDialogElement.prototype.showModal = () => asked.push('showModal');
    win.__TIPS__ = {tips: ['One', 'Two'], show: false};
    win.eval(fs.readFileSync(path.join(MEDIA, 'tips.js'), 'utf8'));
    /** Fail unless nothing is modal now that *what* is open. */
    const inline = what => {
      assert.deepStrictEqual(modalUnder(doc), [], `${what}: something is modal`);
      assert.deepStrictEqual(asked, [], `${what}: a native dialog was asked`);
    };
    inline('the page as it loads');

    h.click(win, h.byId(win, 'settings-btn'));
    assert.ok(h.byId(win, 'settings-panel').classList.contains('open'));
    inline('the Settings panel');

    h.click(win, doc.querySelector('.config-help-btn'));
    assert.ok(!h.byId(win, 'cfg-chrome-bridge-help').hidden);
    inline('the help of a settings box');

    const tabId = win._testApi.getActiveTabId();
    h.send(win, {type: 'status', running: true, tabId, startTs: Date.now()});
    h.click(win, h.byId(win, 'cfg-server-reset-btn'));
    assert.ok(!h.byId(win, 'server-reset-confirm-modal').hidden);
    inline('the server-reset question');

    h.click(win, h.byId(win, 'tips-btn'));
    assert.ok(doc.querySelector('kiss-tips-panel'), 'the tips are open');
    inline('the tips');

    h.click(win, h.byId(win, 'tricks-btn'));
    assert.ok(h.byId(win, 'tricks-panel').classList.contains('open'));
    inline('the Inject promptlet panel');

    h.openExplorer(win, posted, []);
    h.runMenuItem(win, h.explorerRow(win, h.WD), 'Add Folder to Explorer...');
    assert.ok(!h.byId(win, 'folder-picker').hidden, 'the picker is open');
    inline('the folder picker');

    h.send(win, {type: 'signin', providers: [{id: 'g', label: 'Google'}]});
    assert.strictEqual(h.byId(win, 'signin-modal').style.display, 'flex');
    inline('the sign-in panel');

    // None of them shut another out: all seven are still open.
    assert.ok(h.byId(win, 'settings-panel').classList.contains('open'));
    assert.ok(!h.byId(win, 'cfg-chrome-bridge-help').hidden);
    assert.ok(!h.byId(win, 'server-reset-confirm-modal').hidden);
    assert.ok(doc.querySelector('kiss-tips-panel'));
    assert.ok(h.byId(win, 'tricks-panel').classList.contains('open'));
    assert.ok(!h.byId(win, 'folder-picker').hidden);
    win.close();
  });

  await test('no page the app ships carries a modal dialog, in its markup or in a script written into it', () => {
    const pages = fs.readdirSync(MEDIA).filter(f => f.endsWith('.html'));
    assert.ok(pages.includes('chat.html') && pages.includes('appStart.html'));
    const read = page => fs.readFileSync(path.join(MEDIA, page), 'utf8');
    assert.deepStrictEqual(
      pages.flatMap(page => pageFindings(page, read(page))),
      [],
    );
    // The reading sees each place a page can carry one in, however the
    // attribute is written.
    const sample = [
      '<!-- <dialog> in a comment is none -->',
      '<div aria-modal="true"></div>',
      '<script src="alert.js"></script>',
      '<script>',
      '  window.__X__ = {{X_JSON}};',
      '  window.confirm("sure?");',
      '</script>',
      '<button onclick="if (!prompt(1)) return; go()">Go</button>',
      "<button onclick='confirm(1)'>Go</button>",
      '<button onclick=confirm(1)>Go</button>',
      '<button ONCLICK="alert(&quot;x&quot;)">Go</button>',
      '<a href="javascript:alert(1)">Go</a>',
      '<template><dialog></dialog></template>',
      '<div role="region AlertDialog"></div>',
      '<button aria-haspopup=dialog aria-label="dialog">Go</button>',
      '<script>',
      '  box.setAttribute("role", "dialog");',
      '  box.innerHTML = `<div role="alertdialog">${text}</div>`;',
      '  say("The file dialog of the browser is none.");',
      '</script>',
    ].join('\n');
    assert.deepStrictEqual(pageFindings('sample.html', sample), [
      'sample.html:2 aria-modal',
      'sample.html:6 window.confirm()',
      'sample.html:8 prompt()',
      'sample.html:9 confirm()',
      'sample.html:10 confirm()',
      'sample.html:11 alert()',
      'sample.html:12 alert()',
      'sample.html:13 <dialog>',
      'sample.html:14 role="region AlertDialog"',
      'sample.html:15 aria-haspopup="dialog"',
      'sample.html:17 "dialog"',
      'sample.html:18 `<div role="alertdialog">`',
    ]);
  });

  report('noModalDialogs');
}

main();
