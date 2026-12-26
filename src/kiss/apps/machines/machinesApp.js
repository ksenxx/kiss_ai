// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Machines app: the machines this one can run tasks on, which
// machinesPane.js (next to this file) draws into #meta-machines-pane
// once main.js creates the pane: a row a machine, with its state, its
// load and the commands that reboot or remove it, and the
// form that adds one.
window.KissApps.define({
  id: 'machines',
  name: 'Machines',
  about: 'Machines: the machines that run your tasks',
  tint: 'graphite',
  icon:
    '<rect x="3" y="4" width="18" height="12" rx="2"/>' +
    '<path d="M8 20h8"/><path d="M12 16v4"/>',
  body: '<div id="meta-machines-pane" class="kapp-scroll"></div>',
});
