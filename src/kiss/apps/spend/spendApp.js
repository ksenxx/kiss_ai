// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Spend app: what the tasks of the machine have cost, a graph of
// the days, which main.js draws (renderSpend) as wide as the app's
// window is.
window.KissApps.define({
  id: 'spend',
  name: 'Spend',
  about: 'Spend: what your tasks have cost, day by day',
  tint: 'yellow',
  icon: '<path d="M4 20V10"/><path d="M10 20V4"/><path d="M16 20v-7"/><path d="M21 20H3"/>',
  tools: window.KissApps.refreshTool(
    'meta-spend-refresh',
    'Reload the spend figures',
  ),
  body:
    '<div id="meta-spend-pane" class="kapp-pane">' +
    '<div id="meta-spend-status" class="meta-info-status" aria-live="polite">Loading&hellip;</div>' +
    '<div id="meta-spend-body" class="kapp-scroll"><div id="meta-spend-graph"></div></div>' +
    '</div>',
});
