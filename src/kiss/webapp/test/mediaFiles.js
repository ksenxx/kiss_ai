// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Where the files the page loads are: media/, and the folders of the
// apps of the side panel's Apps grid (src/kiss/apps), whose apps.json
// names the files the page loads, in its order.  The server serves
// every one of them by its bare name.
'use strict';

const fs = require('fs');
const path = require('path');

const MEDIA = path.join(__dirname, '..', 'media');
const APPS = path.join(__dirname, '..', '..', 'apps');
const APPS_MANIFEST = JSON.parse(
  fs.readFileSync(path.join(APPS, 'apps.json'), 'utf8'),
);
const APP_FILES = new Map(
  APPS_MANIFEST.styles
    .concat(APPS_MANIFEST.scripts)
    .map(file => [path.basename(file), path.join(APPS, file)]),
);
// The apps' scripts and style sheets, in the order the page loads them.
const APP_SCRIPTS = APPS_MANIFEST.scripts.map(file => path.basename(file));
const APP_STYLES = APPS_MANIFEST.styles.map(file => path.basename(file));

/**
 * Where a file the page loads is: in media/, or in an app's folder.
 *
 * @param {string} name The file's name, as the server serves it.
 * @returns {string} Its path.
 */
function mediaPath(name) {
  return APP_FILES.get(name) || path.join(MEDIA, name);
}

module.exports = {MEDIA, APP_SCRIPTS, APP_STYLES, mediaPath};
