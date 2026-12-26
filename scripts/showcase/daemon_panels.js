// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Fake-daemon answers of the showcase's panels area: the global
// sections of the right sidebar (Schedule, Skills · Extensions ·
// Plugins, Connectors, Spend, Recommendations) and the machines that
// the bottom strip's drop-down lists.
//
// The rows are data_panels.py's.  A reply repeats of its command what
// the real daemon repeats (src/kiss/server/sorcar.py).
//
// The sections show the machine the bottom strip names: Maya's laptop,
// which serves the page, and while the chat of a task she sent to a
// registered machine is open, that machine (daemon_run.js:
// bindMachine).  A command of the sections then carries `machine`, and
// its reply says where it is from (`from`); the rows are the laptop's
// either way, for the showcase has no others.
(function () {
  'use strict';
  const daemon = window.__daemon;
  const data = daemon.data.panels;

  /**
   * *event* as the reply to *command*: the reply to a command that
   * names a registered machine comes from that machine's daemon
   * through this one, which stamps it so (sidebar_panels.py:
   * _machine_reply; main.js: panelReplyShown).
   */
  function from(command, event) {
    if (command.machine) {
      Object.assign(event, {machine: command.machine, forwarded: true});
    }
    return event;
  }

  /** The generation a command carries, 0 when it carries none (commands.py: request_generation). */
  function generationOf(command) {
    return Number.isInteger(command.generation) ? command.generation : 0;
  }

  /** Order of a tab's list: by name. */
  function byName(a, b) {
    return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
  }

  // ---- Schedule ----

  /** Order of the jobs (sidebar_panels.py: cron_jobs_report): enabled first, soonest first. */
  function jobOrder(a, b) {
    return (
      Number(b.enabled) - Number(a.enabled) ||
      a.nextRunAt - b.nextRunAt ||
      byName(a, b)
    );
  }

  // getCronJobs -> cronJobs.  src/kiss/server/sorcar.py: get_cron_jobs,
  // rows of sidebar_panels.py: cron_jobs_report; main.js: renderCronJobs.
  function getCronJobs(command) {
    return from(command, {type: 'cronJobs', jobs: data.jobs.slice().sort(jobOrder)});
  }

  // cronAction -> cronJobs, naming the action, its job and the command's
  // generation.  src/kiss/server/sorcar.py: cron_action;
  // src/kiss/agents/sorcar/cron_agent.py: apply_job_action.  Only a row's
  // "Run the job now" is played: the job starts, and its row says so.
  function cronAction(command) {
    if (command.action === 'run_now') {
      data.jobs.find(job => job.id === command.jobId).running = true;
    }
    return Object.assign(getCronJobs(command), {
      action: command.action,
      jobId: command.jobId || '',
      error: '',
      generation: generationOf(command),
    });
  }

  // ---- Machines ----

  // getMachines -> machines.  src/kiss/server/sorcar.py: get_machines
  // (_machines_event: the generation is repeated only when the command
  // carried one), rows of sidebar_panels.py: machines_report; main.js:
  // noteMachines, which fills the bottom strip's drop-down.
  function getMachines(command) {
    const event = {
      type: 'machines',
      machines: data.machines,
      action: '',
      name: '',
      error: '',
    };
    const generation = generationOf(command);
    if (generation) event.generation = generation;
    return event;
  }

  // getMachineWorkDirs -> machineWorkDirs: the folder a registered
  // machine works in and the folders picked there, which the bottom
  // strip shows while a chat that ran on the machine is open.
  // src/kiss/server/sorcar.py: get_machine_work_dirs, fields of
  // sidebar_panels.py: machine_work_dirs; main.js: handleMachineWorkDirs.
  function getMachineWorkDirs(command) {
    return Object.assign(
      {type: 'machineWorkDirs', machine: command.machine, error: ''},
      data.machineWorkDirs[command.machine],
    );
  }

  // ---- Connectors, Spend, Recommendations ----

  // getAppsStatus -> appsStatus.  src/kiss/server/sorcar.py:
  // get_apps_status, rows of sidebar_panels.py: apps_status (each one
  // third_party_agents/auth_status.py: channel_status); main.js:
  // renderAppsStatus.
  function getAppsStatus(command) {
    return from(command, {type: 'appsStatus', apps: data.apps});
  }

  // getSpendReport -> spendReport.  src/kiss/server/sorcar.py:
  // get_spend_report, fields of sidebar_panels.py: spend_report;
  // main.js: renderSpendReport.
  function getSpendReport(command) {
    return from(command, Object.assign({type: 'spendReport'}, data.spend));
  }

  // getRecommendations -> recommendations.  src/kiss/server/sorcar.py:
  // get_recommendations, fields of sidebar_panels.py:
  // recommendations_report; main.js: renderRecommendations.
  function getRecommendations(command) {
    return from(command, Object.assign({type: 'recommendations'}, data.recommendations));
  }

  // ---- Skills · Extensions · Plugins ----

  /** The folder a skills command names, '' when it names none. */
  function workDirOf(command) {
    return typeof command.workDir === 'string' ? command.workDir : '';
  }

  /**
   * Every skill the agent can use in the folder *workDir*: the user's
   * own, the parts of the added extensions and plugins, and the
   * folder's.
   */
  function skillRows(workDir) {
    let rows = data.skills.concat(data.projectSkills[workDir] || []);
    for (const kind of ['extension', 'plugin'])
      for (const row of data[kind])
        rows = rows.concat(data.registry[kind][row.name]);
    return rows.sort(byName);
  }

  // getSkills -> skills, with the folder of the command.
  // src/kiss/server/sorcar.py: get_skills, rows of
  // src/kiss/agents/sorcar/skill_install.py: skills_reply; main.js:
  // renderPaneList.
  function getSkills(command) {
    const workDir = workDirOf(command);
    return from(command, {
      type: 'skills',
      skills: skillRows(workDir),
      error: '',
      workDir,
    });
  }

  // getPackages -> packages of the command's kind (extension, plugin).
  // src/kiss/server/sorcar.py: get_packages, rows of
  // src/kiss/agents/sorcar/package_install.py: packages_reply; main.js:
  // renderPaneList.
  function getPackages(command) {
    return from(command, {
      type: 'packages',
      kind: command.kind,
      packages: data[command.kind],
      error: '',
    });
  }

  // The commands of the sections, each answered by the function of its name.
  const HANDLERS = {
    getCronJobs,
    cronAction,
    getMachines,
    getMachineWorkDirs,
    getAppsStatus,
    getSpendReport,
    getRecommendations,
    getSkills,
    getPackages,
  };

  for (const type of Object.keys(HANDLERS)) daemon.on(type, HANDLERS[type]);
})();
