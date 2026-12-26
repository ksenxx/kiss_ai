// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Plugins app: the Claude Code plugins the agent can use, a
// search for more on the internet or by GitHub repository, and the +
// that adds one.  Its markup is the one of the Skills app
// (packageAppBody of skills/skillsApp.js); main.js fills it.

/* global packageAppBody */
window.KissApps.define({
  id: 'plugins',
  name: 'Plugins',
  about: 'Plugins: the Claude Code plugins the agent can use',
  tint: 'pink',
  icon:
    '<path d="M9 3v5M15 3v5"/><path d="M6 8h12v3a6 6 0 0 1-12 0z"/>' +
    '<path d="M12 17v4"/>',
  tools: window.KissApps.refreshTool(
    'meta-plugins-refresh',
    'Reload the plugins',
  ),
  body: packageAppBody(
    'plugin',
    'Search plugins or owner/repo',
    'Search plugins on the internet, or name a GitHub repository',
    'Plugins',
    'Added plugins',
  ),
});
