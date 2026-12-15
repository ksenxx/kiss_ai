// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here
//
// Pointer helpers shared by the suites that drag a separator: the
// handles and grips of the desktop panes (paneLayout) and the
// separators between the sections of the task-info panel
// (metaPanelSections, metaPanelSectionsStack).
'use strict';

/** Dispatch a pointer-style MouseEvent of `type` on `el`; returns the event. */
function pointer(win, el, type, props) {
  const ev = new win.MouseEvent(type, {
    bubbles: true,
    cancelable: true,
    button: 0,
    ...props,
  });
  if (props && props.pointerId !== undefined) {
    Object.defineProperty(ev, 'pointerId', {value: props.pointerId});
  }
  el.dispatchEvent(ev);
  return ev;
}

/** Drag `resizer` from clientX x0 to x1 with pointer 1 and release it. */
function drag(win, resizer, x0, x1) {
  pointer(win, resizer, 'pointerdown', {clientX: x0, pointerId: 1});
  pointer(win, resizer, 'pointermove', {clientX: x1, pointerId: 1});
  pointer(win, resizer, 'pointerup', {clientX: x1, pointerId: 1});
}

module.exports = {pointer, drag};
