/**
 * ESLint flat config for the KISS Sorcar webapp (media/) and the apps
 * of its Apps panel (../apps/, linted from src/kiss with `-c`, which
 * makes that folder the base path): the recommended rules plus
 * prettier (gts's .prettierrc, given here so that a file outside this
 * folder is formatted as one in it is), with browser globals.
 * Formatting is prettier's alone; eslint-config-prettier turns the
 * overlapping stylistic rules off.
 */
import {createRequire} from "node:module";

import eslint from "@eslint/js";
import prettierConfig from "eslint-config-prettier";
import pluginPrettier from "eslint-plugin-prettier";

const gtsPrettier = createRequire(import.meta.url)("gts/.prettierrc.json");

export default [
  {
    ignores: [
      "node_modules/**",
      "media/marked.min.js",
      "media/highlight.min.js",
      "media/vosk.js",
    ],
  },
  eslint.configs.recommended,
  prettierConfig,
  {
    plugins: {
      prettier: pluginPrettier,
    },
    rules: {
      "prettier/prettier": ["error", gtsPrettier],
      "prefer-const": "error",
      "prefer-arrow-callback": "error",
    },
  },
  {
    files: ["media/**/*.js", "apps/**/*.js"],
    languageOptions: {
      globals: {
        document: "readonly",
        window: "readonly",
        setTimeout: "readonly",
        clearTimeout: "readonly",
        setInterval: "readonly",
        clearInterval: "readonly",
        requestAnimationFrame: "readonly",
        cancelAnimationFrame: "readonly",
        MutationObserver: "readonly",
        IntersectionObserver: "readonly",
        ResizeObserver: "readonly",
        HTMLElement: "readonly",
        Event: "readonly",
        FileReader: "readonly",
        URL: "readonly",
        Blob: "readonly",
        navigator: "readonly",
        localStorage: "readonly",
        CustomEvent: "readonly",
        MessageEvent: "readonly",
        location: "readonly",
        console: "readonly",
        fetch: "readonly",
        AbortSignal: "readonly",
        crypto: "readonly",
        acquireTransport: "readonly",
        createSorcarApi: "readonly",
        marked: "readonly",
        hljs: "readonly",
        NodeFilter: "readonly",
      },
    },
    rules: {
      "no-var": "warn",
      "block-scoped-var": "warn",
      "no-empty": ["error", {allowEmptyCatch: true}],
      "no-redeclare": "warn",
      eqeqeq: ["error", "always", {null: "ignore"}],
      "no-unused-vars": [
        "error",
        {
          argsIgnorePattern: "^_",
          varsIgnorePattern: "^_",
          caughtErrorsIgnorePattern: "^_",
        },
      ],
    },
  },
];
