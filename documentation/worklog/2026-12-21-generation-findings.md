---
title: "Fixes from the black-box test of the generation pages"
type: worklog
status: record
created: 2026-12-21
updated: 2026-12-21
related_issues: ["#8"]
related_mrs: ["!8"]
---

## What changed

Statements:

- A1: the Visual view names the three largest attention shares of the last
  column, its own included, the same entries as the list on the Generation page.
  Arrows stay for the other columns. The text says that a column reads the
  columns up to and including itself.
- A2: the "best guess" values (Visual view box and text, Generation page MLP
  sub-step) say that they are at temperature 1. The footnote of the Visual view
  claims the same top token as the Logit lens cells, and says that the Logit lens
  percentages can differ when the slider is not at 1.
- A3: next to the temperature on the generation controls and on the Logit lens
  page: one setting for all pages. Confirmed in code: both sliders set
  `app.temperature`, which the Logit lens cells and the next pick read.
- A4: the Filters line and the Papers entry say that each filter works on the
  tokens the one before left, rescaled to 100%. Confirmed in code: `keep_mask`
  rescales before top-p; min-p compares with the largest kept probability, which
  rescaling does not change.
- A5: at or past the token limit, both pages say so instead of asking for
  "Generate next token".

Controls:

- B1: Previous and Next cross from one token to the next (`prevSub`, `nextSub`).
- B2, B3: the token-limit field and the top-k field are checked in the browser
  against the ranges from `api/meta` (new field `min_tokens`). An invalid value
  stays in the field, marked, with the reason next to it; Run and Generate are off
  (Generate ignores a bad top-k at temperature 0, where filters are not used). The
  counter says in words when the limit is below the sequence length.
- B4: the error banner goes when an input it depended on gets a valid value.
- B5: "Back to the prompt" is now "Discard generated tokens"; Run has a tooltip
  with the number of generated tokens it discards.
- B6: no answer from the server gives "The server did not answer. Check that it
  is running, then try again." Confirmed in code that the browser text came from
  an uncaught `fetch` rejection.
- Server messages for bad filter values use the UI labels Top-k, Top-p, Min-p.

Visual view:

- C1: layer headings and the best-guess box carry the L-name, for example
  "Layer 10 of 12 (L9)".
- C2: arrow labels are placed on the top of their curve and moved in steps until
  they overlap neither each other nor the box and the tag; widths are measured
  with the page font. Tokens whose text occurs more than once carry their
  position, in the labels and in the text.
- C3: the scene has `role="img"`, named by the caption heading and described by
  the caption paragraph.

## Why

Owner's black-box test of build `index-D2uFzK_E.js`.

## Checks

- `uv run pytest`: 63 passed. `npm run check`: 0 errors, 0 warnings.
  `python -m lens verify-concepts`: all references verified.
- Headless Firefox through the LAN address, test prompt of the IOI paper:
  - All 11 filter rows of the reference table: same kept count and mass in the UI
    and in `api/step`. Temperature 0 takes " Mary".
  - A1: prompt pass L0 names its own column 23.8%, " to" at position 6 12.6%,
    start token 11.5%, as the Generation list. L9 as the reference (60.6%, 17.0%,
    6.1%). A generated column says "from itself and from the finished columns".
  - A2: slider 0.70, after L8: "them" 72.8% at temperature 1 on both pages, with
    the footnote naming the slider value.
  - B1: from sub-step 1 of token 1, Previous goes to Append of token 0, Next back.
  - B2: limit 500 is marked, Run and Generate off, counter keeps 64. Limit 16 at
    17 tokens: "17 tokens used, more than the token limit of 16".
  - B3: -1, 2.5, 60000 and an empty field are marked with the Top-k message.
  - B4: the banner of a limit below the prompt length goes when the limit is
    corrected, also seen from the Heads page.
  - B6: simulated by a failing `fetch` in the page.
  - C2: no overlap of labels, box and tag for any layer of the prompt pass.
  - No console message, no horizontal overflow at 420 px.

## Not done, for the owner

- A3: whether the Logit lens page and the generation pages should have two
  separate temperatures.
- B5: whether discarding generated tokens should be undoable.
- D (report only): a KV-cache help entry could cite "Efficient Memory Management
  for Large Language Model Serving with PagedAttention" (Kwon et al., 2023),
  section "2.2. LLM Service & Autoregressive Generation",
  `https://arxiv.org/html/2309.06180#S2.SS2`; the anchor and heading were seen in
  the page, but the entry is not written. No speed control for Play; blocks in
  the Visual view have no hover; `api/step` returns the whole payload per token.
