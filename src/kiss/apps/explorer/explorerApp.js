// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Explorer app: the files of the chat's working directory as a
// tree (#explorer-tree), which main.js draws and reloads while the
// app is on show.  A folder picked to add to the workspace opens at
// the top of the app (#folder-picker, main.js placeFolderPicker).
window.KissApps.define({
  id: 'explorer',
  name: 'Explorer',
  about: 'Explorer: the files of the working directory',
  tint: 'blue',
  icon: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  tools: window.KissApps.refreshTool('explorer-refresh', 'Refresh explorer'),
  body:
    '<div id="meta-explorer-pane" class="kapp-pane">' +
    '<div id="explorer-tree" class="explorer-tree kapp-scroll" role="tree" ' +
    'aria-multiselectable="true" aria-label="Workspace files">' +
    '<div class="sidebar-empty">No workspace folder</div>' +
    '</div></div>',
});
