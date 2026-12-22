---
title: "Exhibits: tokenizer, attention from scratch, KV cache"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#17"]
related_mrs: ["!15"]
---

## What changed

- Three exhibits with module, route, page and library entry: `tokenizer`,
  `attention`, `kvcache` (see `documentation/reference/exhibits.md`).
- Nine concepts point to the new exhibits (seven to the tokenizer, `kv-cache` and
  `prefill-and-decode` to the KV cache). The concepts for the attention exhibit get
  their link when the cards of their wing are merged, to avoid edits to the same
  files in two branches.
- Shared pieces for exhibit pages: `ExhibitFrame.svelte`, `LineChart.svelte`, form
  and table classes in `app.css`.

## Why

Step 4 of #12: concepts that can be run get a live experiment.

## How

- The tokenizer exhibit replays the merges itself to show the steps, and compares
  the result with the tokenizer.
- The attention exhibit uses the bridge hooks `hook_q`, `hook_k`, `hook_pattern`.
- The KV-cache exhibit uses the Hugging Face model under the bridge, because the
  cache is part of its interface (`past_key_values`, `use_cache`).

## Checks

- `uv run pytest`: 113 passed (16 new: byte table, merge order, agreement with the
  tokenizer for six texts incl. accents, emoji, Japanese and white space, half
  characters, attention weights equal to the model's for four heads, same greedy
  tokens as the engine with and without the cache, endpoints, refused input).
- `npm run check`: 0 errors, 0 warnings.
- Headless Firefox: the three pages show their numbers; tokenizer follows typing
  (bytes of multi-byte characters shown in hexadecimal); attention check line
  reports 5.8e-8 for layer 9 head 9; another looking token and another layer rerun;
  KV cache shows 48 steps, chart with two lines, table; no sideways scrolling at
  420 px; no console messages.
- Measured on this host for 48 new tokens: time ratio 1.15 to 1.41 between runs,
  work ratio 30.3.
