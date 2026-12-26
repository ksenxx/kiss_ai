// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

'use strict';

// The settings panel lies in the flow of the page, under the chat
// header, and is set off from the transcript below it by a 1px theme
// hairline in the base stylesheet (main.css); the remote page's palette
// (remote-codex.css) picks the hairline colour.  It floats over
// nothing, so it casts no elevation shadow.
// The hairline colour comes from a theme variable (never a hard-coded
// colour) so each palette picks its own shade.  Whether a later rule
// repaints it is measured in Chromium, on the computed border, by
// src/kiss/tests/webapp/test_remote_stylesheet_cascade_sweep1030.py.
//
// This suite is a deliberate cssRule exception to the rule that a test
// checks what the user sees: it reads the stylesheet text.  Every value
// it pins is built from custom properties, and jsdom's getComputedStyle
// does not resolve var(): `border: 1px solid var(--x)` computes to the
// initial `medium` black border and `box-shadow: var(--s)` comes back
// verbatim (measured with jsdom 29.1.1).  Only a real browser can
// measure the painted border, so this file pins the declarations the
// cascade applies instead.

const assert = require('assert');
const fs = require('fs');
const path = require('path');

// The last rule for a selector is the one the cascade applies, so a
// later same-selector override cannot hide behind an earlier match.
const {lastCssRule: cssRule} = require('./designTokens');

const MEDIA = path.join(__dirname, '..', 'media');
const MAIN_CSS = fs.readFileSync(path.join(MEDIA, 'main.css'), 'utf8');
const REMOTE_CSS = fs.readFileSync(
  path.join(MEDIA, 'remote-codex.css'),
  'utf8',
);

function testMainCssUsesHairlineAndNoElevation() {
  const rule = cssRule(MAIN_CSS, '#settings-panel');
  assert.ok(
    /border-bottom:\s*1px solid var\(--settings-border, var\(--border\)\)/.test(
      rule,
    ),
    `the settings panel needs the 1px theme hairline under it — ` +
      `got: ${rule.trim()}`,
  );
  assert.ok(
    !/box-shadow|position:\s*fixed/.test(rule),
    `the settings panel lies in the page: no shadow, not fixed over it — ` +
      `got: ${rule.trim()}`,
  );
  // The palette is the first :root block; a later one inside
  // @media (prefers-reduced-motion) only zeroes the motion tokens.
  const root = MAIN_CSS.match(/:root\s*\{([^}]*)\}/)[1];
  assert.ok(
    /--border:\s*var\(--theme-panel-border\b/.test(root),
    '--border must be a theme colour derived from the theme palette',
  );
  console.log('PASS main.css gives the settings panel a hairline and no elevation');
}

function testRemoteSurfaceUsesHairline() {
  // The remote page keeps main.css's hairline: its
  // palette, re-derived on body.remote-chat so the light theme's
  // variable overrides flow through, points the --settings-border alias
  // at the widget border (the computed border is measured in
  // src/kiss/tests/webapp/test_remote_stylesheet_cascade_sweep1030.py).
  const palette = cssRule(REMOTE_CSS, 'body.remote-chat');
  assert.ok(
    /--settings-border:\s*var\(--border-widget\)/.test(palette),
    'the remote palette must alias --settings-border to the widget border',
  );
  assert.ok(
    /--border-widget:\s*var\(--theme-widget-border\b/.test(palette),
    'the remote palette must derive --border-widget from --theme-widget-border',
  );
  console.log('PASS remote-codex.css keeps the hairline on remote');
}

testMainCssUsesHairlineAndNoElevation();
testRemoteSurfaceUsesHairline();
console.log('All settingsPanelBorder tests passed');
