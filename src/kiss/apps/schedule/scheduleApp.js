// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// The Schedule app: the scheduled (cron) jobs of the machine, which
// main.js lists (renderSchedule) with their next run and the buttons
// that pause, resume, run or remove each.  The example inserts a
// /cron command into the message box.
const SCHEDULE_EXAMPLE = '/cron every weekday at 9am summarize my unread email';

window.KissApps.define({
  id: 'schedule',
  name: 'Schedule',
  about: 'Schedule: the jobs that run on a schedule',
  tint: 'red',
  icon: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  tools: window.KissApps.refreshTool(
    'meta-schedule-refresh',
    'Reload the scheduled jobs',
  ),
  body:
    '<div id="meta-schedule-pane" class="kapp-pane">' +
    '<div id="meta-schedule-status" class="meta-info-status" aria-live="polite">Loading&hellip;</div>' +
    '<div id="meta-schedule-body" class="kapp-scroll">' +
    '<div class="meta-section-example">Example: <span class="meta-example-cmd" role="button" ' +
    'tabindex="0" data-insert-id="' +
    SCHEDULE_EXAMPLE +
    '" data-tooltip="Insert into the message box" aria-label="' +
    SCHEDULE_EXAMPLE +
    ': insert into the message box">' +
    SCHEDULE_EXAMPLE +
    '</span></div>' +
    '<ul id="meta-schedule-list" class="sidebar-panel-list"></ul>' +
    '</div></div>',
});
