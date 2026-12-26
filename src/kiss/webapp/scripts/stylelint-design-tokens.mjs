// Author: Koushik Sen (ksen@berkeley.edu)
// Contributors:
// Koushik Sen (ksen@berkeley.edu)
// add your name here

// Stylelint rule `kiss/design-tokens`: raw design values may only be
// written as custom properties inside a token block (`:root` in
// main.css, `body.remote-chat` in remote-codex.css).  Everywhere else a
// declaration must go through a token, so the rule rejects:
//
//   - hex colours (`#1e1e1e`, including `var(--x, #fff)` fallbacks),
//   - px border radii (`border-radius: 6px`; unitless 0 is allowed),
//   - numeric z-index values (`z-index: 10`, `calc(var(--z-a) + 1)`),
//   - font sizes with a unit (`font-size: 12px`, `font: 12px/1.4 sans-serif`,
//     `1.15em`) instead of the `--fs-*` scale,
//   - redefinitions of the tokens themselves in component rules
//     (`.a { --radius-md: 6px }`).
//
// Secondary option `tokenSelectors` lists the selectors whose custom
// properties form the token block (default `[":root"]`).

import stylelint from 'stylelint';
import valueParser from 'postcss-value-parser';

const {createPlugin, utils} = stylelint;

const ruleName = 'kiss/design-tokens';

const messages = utils.ruleMessages(ruleName, {
  hex: value => `Hex colour "${value}" outside the token block; use a colour token`,
  radius: value => `Raw radius "${value}" outside the token block; use a --radius-* token`,
  zIndex: value => `Numeric z-index "${value}" outside the token block; use a --z-* token`,
  fontSize: value => `Raw font size "${value}" outside the token block; use a --fs-* token`,
});

// CSS hex colours have 3, 4, 6 or 8 digits (`#12345` is no colour).
const HEX = /^#([\da-f]{3,4}|[\da-f]{6}|[\da-f]{8})$/i;
const BORDER_RADIUS = /^border(-(top|bottom)-(left|right)|-(start|end)-(start|end))?-radius$/;
// Before the `/` of a font declaration every unit is a size (any CSS length
// or `%`) except the angle of `font: oblique 10deg ...`; a weight is unitless.
const ANGLE_UNIT = /^(deg|grad|rad|turn)$/i;

function isTokenDeclaration(decl, tokenSelectors) {
  const parent = decl.parent;
  return (
    decl.prop.startsWith('--') &&
    parent.type === 'rule' &&
    tokenSelectors.includes(parent.selector.trim())
  );
}

// Which token family a property belongs to: the longhand/shorthand
// properties and, outside the token block, a redefinition of the token
// itself (`.a { --radius-md: 6px }` is as raw as `border-radius: 6px`).
function family(prop) {
  if (BORDER_RADIUS.test(prop) || prop.startsWith('--radius-')) return 'radius';
  if (prop === 'z-index' || prop.startsWith('--z-')) return 'zIndex';
  if (prop === 'font-size' || prop === 'font' || prop.startsWith('--fs-')) return 'fontSize';
  return null;
}

// Returns the message key a word node violates, or null.  `kind` is the
// property's token family; `lineHeight` is true after the `/` of the
// `font` shorthand, where a unit is a line height, not a font size.
function violation(kind, word, lineHeight) {
  if (HEX.test(word)) return 'hex';
  const num = valueParser.unit(word);
  if (!num || !kind) return null;
  if (kind === 'zIndex') return 'zIndex';
  if (Number(num.number) === 0) return null;
  if (kind === 'radius') return num.unit.toLowerCase() === 'px' ? 'radius' : null;
  return num.unit && !ANGLE_UNIT.test(num.unit) && !lineHeight ? 'fontSize' : null;
}

// A product written without spaces (`2*6px`) is one word to the value
// parser, or the start of a function's name (`6px*var(--k)` is a function
// named `6px*var`): split at the unescaped `*`s.  A custom property's name
// (`--r\*6px`) is no product.
function factors(text) {
  return text.startsWith('--') ? [text] : text.split(/(?<!\\)\*/);
}

// Report each of `parts` (consecutive factors of a product written from
// `start` on, one `*` apart) that is a raw value.
function reportFactors(parts, start, kind, lineHeight, decl, result) {
  for (const factor of parts) {
    const key = violation(kind, factor, lineHeight);
    if (key) {
      utils.report({
        result,
        ruleName,
        message: messages[key](factor),
        node: decl,
        index: start,
        endIndex: start + factor.length,
      });
    }
    start += factor.length + 1;
  }
}

function checkDeclaration(decl, result) {
  // Custom property names are case-sensitive (`--FS-gap` is no `--fs-*`
  // token); ordinary property names are not.
  const prop = decl.prop.startsWith('--') ? decl.prop : decl.prop.toLowerCase();
  const kind = family(prop);
  // The raw value keeps the comments PostCSS strips from `decl.value`, so a
  // word's parser offsets, after the property and the `:`, locate it in the
  // source (two equal words get their own ranges; `--z-1: 1` points at the
  // value, not at the `1` of the name).
  const valueIndex = decl.prop.length + (decl.raws.between || ':').length;
  const parsed = valueParser(decl.raws.value ? decl.raws.value.raw : decl.value);
  let lineHeight = false;
  // Whether each node list is the `font` shorthand's own text, where a `/`
  // separates the size from the line height: the top level of a `font`
  // declaration and a var() fallback written there (a parent is walked
  // before its children).  Inside a math function
  // (`min(var(--fs-base) / 2, 12px)`), and in a var() fallback nested in
  // one, a `/` is a division; `font-size` has no line height at all.
  const shorthandText = new Map([[parsed.nodes, prop === 'font']]);
  parsed.walk((node, _index, siblings) => {
    const start = valueIndex + node.sourceIndex;
    if (node.type === 'function') {
      const parts = factors(node.value);
      const name = parts.pop().toLowerCase();
      reportFactors(parts, start, kind, lineHeight, decl, result);
      if (name === 'url') return false;
      shorthandText.set(node.nodes, name === 'var' && shorthandText.get(siblings));
    }
    if (node.type === 'div' && node.value === '/' && shorthandText.get(siblings)) {
      lineHeight = true;
    }
    if (node.type === 'word') {
      reportFactors(factors(node.value), start, kind, lineHeight, decl, result);
    }
    return undefined;
  });
}

/**
 * Stylelint rule function for `kiss/design-tokens`.
 *
 * @param {boolean} primary `true` enables the rule.
 * @param {{tokenSelectors?: string|string[]}} [secondary] Selectors whose
 *   custom properties are the token block and may hold raw values.
 * @returns {Function} PostCSS walker that reports each raw value.
 */
function rule(primary, secondary) {
  return (root, result) => {
    const valid = utils.validateOptions(
      result,
      ruleName,
      {actual: primary, possible: [true]},
      {
        actual: secondary,
        possible: {tokenSelectors: [value => typeof value === 'string']},
        optional: true,
      },
    );
    if (!valid) return;
    // The validator accepts one selector string as well as an array; a string
    // would otherwise match as a substring (`':root'.includes('root')`).
    const tokenSelectors = [].concat((secondary && secondary.tokenSelectors) || [':root']);
    root.walkDecls(decl => {
      if (!isTokenDeclaration(decl, tokenSelectors)) checkDeclaration(decl, result);
    });
  };
}

rule.ruleName = ruleName;
rule.messages = messages;

export default createPlugin(ruleName, rule);
