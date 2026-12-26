// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Skills app, and the markup that it shares with the Extensions
// and Plugins apps (packageAppBody): a search row over the found
// rows and the list of what the agent can use, which main.js fills
// (makeSkillsPane) by the ids `meta-<kind>s-<part>`.

/**
 * The body of the Skills, Extensions or Plugins app.
 *
 * @param {string} kind `skill`, `extension` or `plugin`.
 * @param {string} placeholder The search box's placeholder.
 * @param {string} searchLabel The search box's accessible name.
 * @param {string} name The plural name of the kind, capitalised.
 * @param {string} listLabel The accessible name of the list.
 * @returns {string} The markup.
 */
function packageAppBody(kind, placeholder, searchLabel, name, listLabel) {
  const id = 'meta-' + kind + 's';
  return (
    '<div id="' +
    id +
    '-search" class="skills-search kapp-search" role="search">' +
    '<input type="text" id="' +
    id +
    '-query" placeholder="' +
    placeholder +
    '" aria-label="' +
    searchLabel +
    '" autocomplete="off" spellcheck="false" enterkeyhint="search">' +
    '<button type="button" id="' +
    id +
    '-search-btn" class="skills-search-btn" title="Search ' +
    name.toLowerCase() +
    '" aria-label="Search ' +
    name.toLowerCase() +
    '"><svg viewBox="0 0 24 24" width="1em" height="1em" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg></button>' +
    '</div>' +
    '<div id="' +
    id +
    '-pane" class="kapp-scroll">' +
    '<div id="' +
    id +
    '-found" class="skills-found" hidden>' +
    '<div class="skills-found-hdr"><span id="' +
    id +
    '-found-title" class="skills-found-title" aria-live="polite"></span>' +
    '<button type="button" id="' +
    id +
    '-clear" class="skills-clear" title="Clear the search results" ' +
    'aria-label="Clear the search results">Clear</button></div>' +
    '<ul id="' +
    id +
    '-results" class="sidebar-panel-list" aria-label="' +
    name +
    ' found"></ul>' +
    '</div>' +
    '<div id="' +
    id +
    '-status" class="meta-info-status skills-status" aria-live="polite">Loading&hellip;</div>' +
    '<ul id="' +
    id +
    '-list" class="sidebar-panel-list" aria-label="' +
    listLabel +
    '"></ul>' +
    '</div>'
  );
}

window.KissApps.define({
  id: 'skills',
  name: 'Skills',
  about: 'Skills: the skills the agent can use, and more to find and add',
  tint: 'purple',
  icon:
    '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/>' +
    '<path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
  tools: window.KissApps.refreshTool(
    'meta-skills-refresh',
    'Reload the skills',
  ),
  body: packageAppBody(
    'skill',
    'Search skills on the internet',
    'Search skills on the internet',
    'Skills',
    'Available skills',
  ),
});
