---
title: "Table of contents of the library"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#14"]
related_mrs: ["!13"]
---

## What changed

- 392 concept files under `library/<wing>/`, all stubs: title, other names,
  prerequisites, reading order. 25 of them point to one of the four GPT-2 small
  exhibits.
- Concepts per wing: text to numbers 31, transformer block 33, decoding 26,
  training 43, lineage 34, adaptation 24, prompting 19, retrieval 21, agents 17,
  inference 21, interpretability 47, evaluation 27, safety 33, multimodal 16.
- The scrollbar of the wing map uses the colours of the page.

## Why

Step 2 of #12. The table of contents fixes the place of every concept (its wing and
what to know first) before the cards are written, so that a card can link to
concepts whose cards do not exist yet.

## How

- The list was written as one table and turned into files by a script; from now on
  the files are the source.
- A prerequisite is listed only when the concept cannot be explained without it.
  Prerequisites may come from any wing; the map of a wing draws those from the same
  wing only.
- The list is not closed. A concept that turns out to be missing while the cards
  are written gets its file then.

## Checks

- `uv run python -m lens verify-library --offline`: "392 concepts, 0 cards:
  structure verified" (every prerequisite exists, no loop).
- `uv run pytest`: 97 passed.
- Headless Firefox: all 14 wing pages show every concept in the map and in the
  reading order (for example interpretability: 47 boxes, 46 lines), a stub card
  shows its prerequisites, what builds on it and its exhibit, the exhibits list
  shows the linked concepts, no sideways scrolling of the page at 1400 and 420 px,
  no console messages.
