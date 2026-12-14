// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
'use strict';

// The card of a sign-in with Google or Okta that waits for its user
// (window.SignInCard): the page to open and the one-time code to enter
// there, each with a copy button, the notice that the approval is
// waited for, how long the code is still good when the sign-in says
// so, and Cancel.  Its page puts it where the sign-in button was
// pressed and keeps the sign-in buttons disabled while it is on show
// (Settings > "Access my machine from the Internet", main.js).  Loaded
// after panelCopy.js, whose copy button the card's two are, and before
// transport.js, for a password view that has sign-in buttons.
(function () {
  /**
   * `ms` as minutes and seconds (`9:05`); no time left is `0:00`.
   * @param {number} ms
   * @returns {string}
   */
  function minutesAndSeconds(ms) {
    const seconds = Math.max(0, Math.ceil(ms / 1000));
    const rest = String(seconds % 60).padStart(2, '0');
    return Math.floor(seconds / 60) + ':' + rest;
  }

  /**
   * How long the code is still good, for a card to say.
   * @param {number} expiresAt When it stops being good (epoch ms).
   * @returns {string}
   */
  function expiryText(expiresAt) {
    return 'The code expires in ' + minutesAndSeconds(expiresAt - Date.now());
  }

  /**
   * One second of a card's countdown.  The timer ends itself once its
   * card has left the page: whoever takes the card away has nothing
   * to stop.
   * @param {{node: HTMLElement, expiresAt: number, timer: number}} countdown
   */
  function tickExpiry(countdown) {
    if (countdown.node.isConnected) {
      countdown.node.textContent = expiryText(countdown.expiresAt);
    } else {
      clearInterval(countdown.timer);
    }
  }

  /**
   * The line that counts down to `expiresAt`.  A timer, which a screen
   * reader does not read out every second.
   * @param {number} expiresAt When the code stops being good (epoch ms).
   * @returns {HTMLElement}
   */
  function expiryLine(expiresAt) {
    const node = document.createElement('span');
    node.className = 'sign-in-card-expiry';
    node.setAttribute('role', 'timer');
    node.textContent = expiryText(expiresAt);
    const countdown = {node, expiresAt, timer: 0};
    countdown.timer = setInterval(tickExpiry, 1000, countdown);
    return node;
  }

  /**
   * One step of the card: what to do, the thing to do it with and the
   * button that copies it.
   * @param {string} step What the user does ("Open this page").
   * @param {HTMLElement} node The page's address or the code.
   * @param {string} text What the button copies.
   * @param {string} label What the button says it copies.
   * @returns {HTMLElement[]}
   */
  function stepRows(step, node, text, label) {
    const title = document.createElement('div');
    title.className = 'sign-in-card-step';
    title.textContent = step;
    const copy = document.createElement('button');
    copy.type = 'button';
    copy.className = 'sign-in-card-copy';
    copy.title = label;
    copy.setAttribute('aria-label', label);
    window.PanelCopy.wireCopyButton(copy, text);
    const row = document.createElement('div');
    row.className = 'sign-in-card-field';
    row.append(node, copy);
    return [title, row];
  }

  /**
   * Build the card of a sign-in that waits for its user.  What the
   * daemon sent (`url`, `completeUrl`, `code`) is set as text; the
   * page is a link only when its address is an https one, and the link
   * opens the page that already carries the code when the sign-in
   * names one (`completeUrl`).
   *
   * @param {{url: string, completeUrl?: string, code: string,
   *     expiresAt?: number}} prompt The page to open, the one-time code
   *     to enter there and, when the sign-in says so, the time the code
   *     stops being good (epoch ms), which the card then counts down
   *     to.
   * @param {function(): void} onCancel Called when Cancel is pressed:
   *     its page ends the sign-in and takes the card away.
   * @returns {HTMLElement} The card, for the page to put where the
   *     sign-in button was pressed.
   */
  function build(prompt, onCancel) {
    const url = String(prompt.url);
    const href = prompt.completeUrl || url;
    const linked = /^https:\/\//i.test(href);
    const page = document.createElement(linked ? 'a' : 'span');
    page.className = 'sign-in-card-url';
    page.textContent = url;
    if (linked) {
      page.href = href;
      page.target = '_blank';
      page.rel = 'noopener noreferrer';
    }
    const code = document.createElement('code');
    code.className = 'sign-in-card-code';
    code.textContent = prompt.code;
    const wait = document.createElement('span');
    wait.className = 'sign-in-card-wait';
    wait.textContent = 'Waiting for your approval\u2026';
    const cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.className = 'sign-in-card-cancel';
    cancel.textContent = 'Cancel';
    cancel.addEventListener('click', onCancel);
    const foot = document.createElement('div');
    foot.className = 'sign-in-card-foot';
    foot.append(wait);
    if (prompt.expiresAt) foot.append(expiryLine(prompt.expiresAt));
    foot.append(cancel);
    const card = document.createElement('div');
    card.className = 'sign-in-card';
    card.append(
      ...stepRows(
        '1. Open this page',
        page,
        linked ? href : url,
        'Copy the address of the sign-in page',
      ),
      ...stepRows(
        '2. Enter this code there',
        code,
        String(prompt.code),
        'Copy the code',
      ),
      foot,
    );
    return card;
  }

  window.SignInCard = {build: build};
})();
