---
title: "Sampling filters: top-k, top-p, min-p"
type: worklog
status: record
created: 2026-12-21
updated: 2026-12-21
related_issues: ["#7"]
related_mrs: ["!7"]
---

## What changed

- `POST api/step` takes `top_k`, `top_p` and `min_p`. `keep_mask` in
  `lens/engine.py` applies them after the temperature, in this order; `Engine.pick`
  draws from what is left and reports `kept` and `kept_mass`. Greedy ignores them.
- The payload has `last_sorted`: the centred logits of the last position for the
  whole vocabulary, largest first.
- The generation controls have a line "Filters": a number field for top-k and
  sliders for top-p and min-p, switched off at temperature 0 with the reason. It
  states how many tokens the settings leave for the next pick.
- Generation page and Visual view: cut tokens are struck through and marked
  "cut", kept tokens are shown rescaled, with the probability before the filters
  on hover. A recorded step shows the settings it was generated with.
- Help topic "Top-k, top-p and min-p" with three verified references.

## Why

The owner asked which engine parameters change the logits or the generation, and
chose these three. They act on the "Pick" sub-step, which the pages already show.

## How

- All three filters keep the most probable tokens, so one count describes the
  result. The browser computes that count from `last_sorted` for any setting, so
  moving a control shows the cut at once, with no backend call. The other choice,
  an endpoint that answers per setting, would have added a call per slider move.
- The order (top-k, top-p, min-p) and the edge rules follow Hugging Face
  transformers 5.23.0, read from the installed source. A test compares
  `keep_mask` with its warpers on random distributions.
- `last_sorted` adds about 0.4 MB to a payload (2.0 MB before for the test
  prompt). It is turned into a `Float64Array` on arrival, so the reactive state
  does not wrap its 50,257 entries one by one.

## Checks

- `uv run pytest`: 63 passed (13 new: 10 cases against the transformers warpers,
  hand-made distribution, payload field, filtered step; more bad requests).
- `npm run check`: 0 errors, 0 warnings. `python -m lens verify-concepts`: all
  references verified.
- Headless Firefox through the LAN address:
  - Preview against the server for 12 sampled picks with different settings: the
    number of kept tokens was equal each time.
  - Top-k 3 at temperature 1.5 on the test prompt: three tokens stay, rescaled to
    66.7%, 22.0% and 11.4%; they held 32.7% before the cut.
  - Moving the controls causes no backend call. A recorded step keeps its
    settings when the controls change. "Back to the prompt" keeps the preview.
  - The earlier check of the generation pages passes unchanged. No console
    message, no horizontal overflow at 420 px.

## Not checked

- Chrome, and a second machine.
- The preview near exact ties: the browser works on values rounded to 4 digits,
  the server on the exact ones, so the counts can differ by a token there.
- One `pytest` run gave 46 set-up errors while the test server of the same
  checkout was running. It passed again after the server was stopped. The cause
  was not examined.
