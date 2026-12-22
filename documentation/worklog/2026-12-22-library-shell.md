---
title: "Library shell"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#13"]
related_mrs: ["!12"]
---

## What changed

- New content model: `library/wings.toml` (14 wings), `library/exhibits.toml` (the
  four GPT-2 small pages) and one TOML file per concept. No concepts yet; the table
  of contents is the next step of #12.
- `lens/library.py`: loader, structure check, reading order, index and cards.
- `lens/refcheck.py`: checker for paper references (heading at the anchor, or text
  on a PDF page) and code references (symbol at lines of a pinned commit), a page
  cache on disk, and the helpers `ref-toc`, `ref-text`, `ref-pdf`, `code-ls`,
  `code-grep`. New command `verify-library`.
- `lens/providers.py` and the settings endpoints: remote providers with an
  OpenAI-compatible API. A key is never sent to the browser and is dropped when the
  address of its provider changes.
- Front end: addresses after `#/`, library home, wing page with a prerequisite map,
  card page, search, exhibits list, settings page. The former single page is now
  `LensExhibit.svelte` under `#/x/lens/<page>`; its behaviour is unchanged. The model
  data is loaded when an exhibit is opened, not at the start of the app.
- The image copies `library/`. `pypdf` is a development dependency of the checker.

## Why

Step 1 of #12: the owner wants Lens to become a full library of LLM research in
which the logit-lens pages are one part.

## How

- The checker of the concept map (`lens/concepts.py`) stays as it is; the new
  checker reuses its heading lookup, so both accept the same links.
- The addresses of two router services for the settings page were read from their
  public pages; both answer `GET /models` in the OpenAI format.

## Checks

- `uv run pytest`: 97 passed (63 before; new tests for loader, structure check,
  reference checker, provider store and the endpoints).
- `npm run check`: 0 errors, 0 warnings.
- `verify-library` with the network on a sample library with one real card (a
  section of "Attention Is All You Need" and lines of nanoGPT): verified.
- Headless Firefox on a sample library: home, search, card with links, formula,
  references and exhibit button, stub card, unknown card, wing map with edges,
  empty wing, unknown address, exhibits list, the four exhibit pages with their
  cards, no second model run after leaving and returning, settings with add, test,
  key kept on a change, key dropped with a new address, duplicate name, bad address,
  two-step removal; no sideways scrolling at 420 px; no console messages.
- The browser checks of !8 and !9 pass at the new address of the exhibit; the 11
  filter reference rows are unchanged.
- Not checked: a request to a remote provider with a real key.
