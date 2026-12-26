// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The presence helper of the chat page (window.KissPresence: what
// comes fades in, what leaves fades out and is hidden or removed
// then) stands at the top of media/main.js, between the lines
// `// presence:start` and `// presence:end`, and needs nothing of the
// rest of that file.  A suite whose page runs one module alone
// (tips.js, searchSelect.js, ...) gives its window the helper with
// loadPresence() before it loads the module.  jsdom has no
// Element.animate: the helper makes every change at once there, as it
// does where motion is unwanted.

'use strict';

const assert = require('assert');
const fs = require('fs');
const path = require('path');

const MAIN = path.join(__dirname, '..', 'media', 'main.js');

/** The text of the presence helper: what media/main.js has between its two marks. */
function presenceSource() {
  const text = fs.readFileSync(MAIN, 'utf8');
  const start = text.indexOf('// presence:start');
  const end = text.indexOf('// presence:end');
  assert.ok(start >= 0 && end > start, 'media/main.js has no presence helper');
  return text.slice(start, end);
}

/** Define window.KissPresence in the jsdom window *win*, which runs scripts. */
function loadPresence(win) {
  win.eval(presenceSource() + '\n//# sourceURL=presence.js');
}

module.exports = {presenceSource, loadPresence};
