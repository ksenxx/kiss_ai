// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Extensions app: the Gemini CLI extensions the agent can use, a
// search for more on the internet or by GitHub repository, and the +
// that adds one.  Its markup is the one of the Skills app
// (packageAppBody of skills/skillsApp.js); main.js fills it.

/* global packageAppBody */
window.KissApps.define({
  id: 'extensions',
  name: 'Extensions',
  about: 'Extensions: the Gemini CLI extensions the agent can use',
  tint: 'indigo',
  icon:
    '<path d="M9 4h3a2 2 0 1 1 4 0h1a2 2 0 0 1 2 2v3a2 2 0 1 1 0 4v4a2 2 0 0 1-2 2h-4' +
    'a2 2 0 1 0-4 0H6a2 2 0 0 1-2-2v-4a2 2 0 1 0 0-4V6a2 2 0 0 1 2-2z"/>',
  tools: window.KissApps.refreshTool(
    'meta-extensions-refresh',
    'Reload the extensions',
  ),
  body: packageAppBody(
    'extension',
    'Search extensions or owner/repo',
    'Search extensions on the internet, or name a GitHub repository',
    'Extensions',
    'Added extensions',
  ),
});
