// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// What the suites that run on more than one build of the web app
// expect of the page where the builds differ.  These are the values of
// the released page; a build that adds to the page puts its own file
// of this name over this one in its copy of the tests.

'use strict';

/** The marks of a chat's header between its title and its fold button, hidden while they have nothing to show. */
const HEADER_MARKS = [];

/** The rows that lead the panel of a project, before its pin button, hidden for a new project. */
const LEADING_PROJECT_ROWS = [];

/** What ends the action strip of a chat's header, after the chat's machine, hidden for a chat of one user. */
const TRAILING_STRIP_CLASSES = [];

/** The body of the first section of the side panel. */
const FIRST_META_BODY = 'meta-machines-pane';

/** Who a question is put to: '' is the page's user, another value the one user who can answer. */
const ANSWERERS = [''];

/** Makes the page's user the one whose answer the answer box takes: on this page there is no other. */
function ownerSetUp() {}

module.exports = {
  HEADER_MARKS,
  LEADING_PROJECT_ROWS,
  TRAILING_STRIP_CLASSES,
  FIRST_META_BODY,
  ANSWERERS,
  ownerSetUp,
};
