// Author: Koushik Sen (ksen@berkeley.edu)
// Load in an app's <head>, before its styles. Mirror the chat's first paint
// (chat.html) and resolveRemoteTheme (main.js), including its local hours.
// The selected palette is available as :root[data-theme] and .high-contrast.
(function () {
  'use strict';

  const root = document.documentElement;
  const system = window.matchMedia('(prefers-color-scheme: dark)');
  const fragment = new window.URLSearchParams(location.hash.slice(1));
  const query = new window.URLSearchParams(location.search);
  const nonce = fragment.get('ai') || fragment.get('n');
  const themeKey = 'kissRemoteTheme';
  const contrastKey = 'kissRemoteContrast';
  let mode = fragment.get('theme') || query.get('theme');
  let high = (fragment.get('contrast') || query.get('contrast')) === 'high';
  let timer;

  /** In a sandbox or with browser storage disabled the system still works. */
  function saved(key) {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  /** Schedule the next boundary in local time, including a change of clocks. */
  function apply() {
    clearTimeout(timer);
    let theme = mode;
    if (mode === 'auto') {
      const now = new Date();
      const hour = now.getHours();
      theme = hour < 7 || hour >= 19 ? 'dark' : 'light';
      const next = new Date(now);
      next.setHours(hour < 7 ? 7 : hour < 19 ? 19 : 31, 0, 0, 0);
      timer = setTimeout(apply, next - now);
    } else if (mode !== 'light' && mode !== 'dark') {
      theme = system.matches ? 'dark' : 'light';
    }
    root.dataset.theme = theme;
    root.classList.toggle('high-contrast', high);
    window.dispatchEvent(new Event('kiss-theme'));
  }

  /** A change from a different window, including clearing the preferences. */
  function onStorage(event) {
    if (
      event.key !== null &&
      event.key !== themeKey &&
      event.key !== contrastKey
    )
      return;
    mode = saved(themeKey);
    high = saved(contrastKey) === 'high';
    apply();
  }

  /** SDLC and Baby TV share this origin; an Office or Connect tab knows its nonce. */
  function onMessage(event) {
    const data = event.data;
    if (event.source !== window.parent || !data) return;
    if (
      (data.type === 'sdlc-theme' || data.type === 'baby-tv-theme') &&
      event.origin === location.origin
    ) {
      mode = data.theme;
    } else if (data.type === 'kiss-theme' && nonce && data.nonce === nonce) {
      mode = data.mode;
    } else {
      return;
    }
    high = data.high === true;
    apply();
  }

  // A frame gets its first paint from the link and changes from its parent.
  // Storage is shared between windows whose launchers can look different.
  window.addEventListener('message', onMessage);
  if (window.parent === window) {
    mode ||= saved(themeKey);
    high ||= saved(contrastKey) === 'high';
    window.addEventListener('storage', onStorage);
    system.addEventListener('change', () => {
      if (mode !== 'light' && mode !== 'dark' && mode !== 'auto') apply();
    });
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden && mode === 'auto') apply();
    });
  }
  apply();
})();
