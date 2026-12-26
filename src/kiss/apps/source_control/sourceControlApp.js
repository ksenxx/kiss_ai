// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Source Control app: the working tree's changes and its commit
// graph, which main.js draws and reloads while the app is on show.
// The number of changed files stands on the app's icon as a badge
// (KissApps.setBadge, main.js pollScmBadge).

/**
 * The markup of a foldable part of the app: a header button that
 * folds the list under it.
 *
 * @param {string} id The list's id (`scm-changes` or `scm-graph`).
 * @param {string} title The header's text.
 * @param {string} extra More markup of the header after the text.
 * @param {string} label The list's accessible name.
 * @param {string} empty What the list says while it is empty.
 * @returns {string} The markup.
 */
function scmSection(id, title, extra, label, empty) {
  return (
    '<div class="scm-section">' +
    '<button type="button" class="scm-section-hdr" aria-expanded="true" aria-controls="' +
    id +
    '"><svg class="scm-section-chevron" viewBox="0 0 24 24" width="1em" height="1em" ' +
    'fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" ' +
    'stroke-linejoin="round" aria-hidden="true"><polyline points="9 18 15 12 9 6"/></svg>' +
    '<span>' +
    title +
    '</span>' +
    extra +
    '</button>' +
    '<div id="' +
    id +
    '" role="tree" aria-label="' +
    label +
    '"><div class="sidebar-empty">' +
    empty +
    '</div></div>' +
    '</div>'
  );
}

window.KissApps.define({
  id: 'source-control',
  name: 'Source Control',
  about: 'Source Control: the changes and the commits of the working directory',
  tint: 'orange',
  icon:
    '<circle cx="6" cy="5" r="2.2"/><circle cx="6" cy="19" r="2.2"/>' +
    '<circle cx="18" cy="8" r="2.2"/><path d="M6 7.2v9.6"/>' +
    '<path d="M18 10.2c0 4-6 3.2-11 6.6"/>',
  tools: window.KissApps.refreshTool('scm-refresh', 'Refresh source control'),
  body:
    '<div id="meta-scm-pane" class="kapp-pane">' +
    '<div id="scm-body" class="scm-body kapp-scroll">' +
    scmSection(
      'scm-changes',
      'Changes',
      '<span id="scm-branch" class="scm-branch"></span>' +
        '<span id="scm-changes-count" class="scm-count"></span>',
      'Changes',
      'No changes',
    ) +
    scmSection(
      'scm-graph',
      'Graph',
      '<span id="scm-graph-count" class="scm-count"></span>',
      'Commit graph',
      'No commits',
    ) +
    '</div></div>',
});
