// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

/* global require, __dirname, module */

'use strict';

// media/api.js is a browser script: it defines `createSorcarApi` on
// the page's `window`.  The tests run it with a `window` of their own
// (an object of this realm, so that what the API posts compares equal
// to a literal) and read the catalog off the API it makes: every
// method but `send` is one command.

const fs = require('fs');
const path = require('path');

/**
 * Load media/api.js as a page does.
 *
 * @returns {{createSorcarApi: Function, SORCAR_API_COMMANDS: string[]}}
 *     The factory the script defines and the commands of its catalog,
 *     in the catalog's order.
 */
function loadSorcarApi() {
  const page = {};
  const source = fs.readFileSync(
    path.join(__dirname, '..', 'media', 'api.js'),
    'utf8',
  );
  new Function('window', source)(page);
  const commands = Object.keys(page.createSorcarApi(() => {})).filter(
    name => name !== 'send',
  );
  return {createSorcarApi: page.createSorcarApi, SORCAR_API_COMMANDS: commands};
}

module.exports = {loadSorcarApi};
