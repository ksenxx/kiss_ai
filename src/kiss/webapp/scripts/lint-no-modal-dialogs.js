// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// The lint `npm run lint:dialogs`: no script of the app asks a native
// dialog (alert, confirm, prompt) or builds a modal one (.showModal(),
// aria-modal, a <dialog> or the role of one), no page of media/ carries
// one, in its markup or in a script written into it (a <script> block,
// an on* attribute, a javascript: URL), nor a control that says it
// opens one (aria-haspopup), and no stylesheet of media/ draws the
// backdrop of one (::backdrop, :modal).  The vendored libraries are not
// the app's.  Each finding is printed as `file:line what`, and the lint
// fails when there is one.
//
// What a page does instead of a dialog is driven on the real page by
// test/noModalDialogs.test.js and test/noModalDialogsLater.test.js.

/* global require, console, process */

'use strict';

const fs = require('fs');
const path = require('path');
const {
  MEDIA,
  scriptFindings,
  styleFindings,
  pageFindings,
  ownScripts,
} = require('../test/noModalDialogs_helpers');

/** The files of media/ whose name ends with `suffix`, by name. */
function mediaFiles(suffix) {
  return fs
    .readdirSync(MEDIA)
    .filter(f => f.endsWith(suffix))
    .sort();
}

/** The text of the file `name` of media/. */
function read(name) {
  return fs.readFileSync(path.join(MEDIA, name), 'utf8');
}

/** What the page `name` of media/ has of a modal dialog. */
function pageFileFindings(name) {
  return pageFindings(name, read(name));
}

/** What the stylesheet `name` of media/ has of a modal dialog. */
function sheetFindings(name) {
  return styleFindings(name, read(name));
}

const scripts = ownScripts();
const pages = mediaFiles('.html');
const sheets = mediaFiles('.css');
const findings = [
  ...scripts.flatMap(scriptFindings),
  ...pages.flatMap(pageFileFindings),
  ...sheets.flatMap(sheetFindings),
];
// A lint that reads nothing finds nothing.
const expected = [
  [scripts, 'main.js'],
  [pages, 'chat.html'],
  [pages, 'appStart.html'],
  [sheets, 'main.css'],
];
for (const [read, name] of expected) {
  if (!read.includes(name))
    findings.push(`${MEDIA}: ${name} is not among the files read`);
}
for (const finding of findings) console.error(finding);
process.exitCode = findings.length ? 1 : 0;
