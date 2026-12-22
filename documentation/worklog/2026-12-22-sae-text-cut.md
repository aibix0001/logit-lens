---
title: "Autoencoder exhibit: read the whole library text"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#25"]
related_mrs: ["!23"]
---

## What changed

- `sae.MAX_TOKENS` is 262,144 instead of 131,072.
- The state of a run holds `text_tokens` (the whole text) and `cut` (the text was
  longer than the limit). The page says how many tokens of the text a run used, and
  why, when that is not all of them.

## Why

With all 392 cards the library text has 139,513 tokens. The limit cut it at
131,072, while the page said that GPT-2 reads all cards. Found in the smoke test of
the image for `cd26878`.

## How

The limit was doubled, which leaves room for the cards of #24. A text beyond the
limit is still cut, and the page then says so.

## Checks

- `uv run pytest`: 144 passed (one new test for a cut text; one more assertion for
  an uncut one).
- `npm run check`: 0 errors, 0 warnings.
- Headless Firefox on the full text: the page reports "139,392 of the 139,513
  tokens" and names the left-out last piece; default run 17.9 s, 76.0% of the
  variation explained on held-out text, 97.6% of the loss recovered; no sideways
  scrolling at 420 px; no console messages. Largest setting: 80 s.
