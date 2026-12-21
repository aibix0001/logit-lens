---
title: "Counter and Generate hint while a field is invalid"
type: worklog
status: record
created: 2026-12-21
updated: 2026-12-21
related_issues: ["#9"]
related_mrs: ["!9"]
---

## What changed

- The token counter of the generation controls shows no limit while the Token
  limit field is invalid ("17 tokens used"). Before, it showed the last valid
  value, which could be a prefix of what the user typed (50 on the way to 500).
- The final-decode text of the Generation page and of the Visual view ends with
  "Press “Generate next token” to take one." only while the button can be used.
  While a field is invalid it gives the reason of the button's tooltip. While a
  request runs it gives neither.
- One function, `generateBlocked`, gives that reason to the button and to both
  pages. An invalid limit field now comes before a reached limit, because no limit
  is known then.

## Why

Two leftovers from the owner's test of build `index-D4T3fxlh.js`. The Visual view
had the same text rule as the Generation page; confirmed in the code.

## Checks

- `uv run pytest`: 63 passed. `npm run check`: 0 errors, 0 warnings.
- Headless Firefox through the LAN address, 17 tokens in the sequence, values
  typed key by key:
  - Limit 500: "17 tokens used". Limit 64: "17 of 64 tokens used". Limit 16:
    "17 tokens used, more than the token limit of 16: no more tokens can be
    generated", unchanged.
  - Top-k 60000 at temperature 1: no "Press" sentence on either page; both show
    "Top-k must be a whole number from 0 (off) to 50,257.", the text of the
    tooltip. Top-k 0: the sentence is back.
  - Limit 500: both pages show the tooltip's limit reason. Limit 17: "The sequence
    has reached the token limit of 17.", unchanged.
  - The check of !8 passes unchanged, including the 11 filter rows.
