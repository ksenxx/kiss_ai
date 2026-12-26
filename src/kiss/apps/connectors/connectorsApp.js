// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Connectors app (legacy): the channel connectors of the agent
// (Slack, Gmail, ...) as a grid of tiles with their sign-in state,
// which main.js draws (renderApps) and whose tiles sign a connector
// in or out.  KISS Connect is the newer way to sign them in.
window.KissApps.define({
  id: 'connectors',
  name: 'Connectors',
  title: 'Connectors (legacy)',
  about: 'Connectors (legacy): the sign-in state of the channel connectors',
  tint: 'green',
  icon:
    '<path d="M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7"/>' +
    '<path d="M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7"/>',
  tools: window.KissApps.refreshTool(
    'meta-apps-refresh',
    "Check the connectors' sign-in state again",
  ),
  body:
    '<div id="meta-apps-search" class="skills-search kapp-search" role="search">' +
    '<input type="text" id="meta-apps-query" placeholder="Search connectors" ' +
    'aria-label="Search connectors" autocomplete="off" spellcheck="false" enterkeyhint="search">' +
    '<button type="button" id="meta-apps-query-clear" class="search-clear-btn" ' +
    'aria-label="Clear search" style="display:none;">&times;</button>' +
    '</div>' +
    '<div id="meta-apps-pane" class="kapp-pane">' +
    '<div id="meta-apps-status" class="meta-info-status skills-status" aria-live="polite">' +
    'Checking&hellip;</div>' +
    '<ul id="meta-apps-list" class="kapp-scroll app-grid"></ul>' +
    '</div>',
});
