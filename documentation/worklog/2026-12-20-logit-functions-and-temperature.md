---
title: "Lens view: function switch and temperature"
type: worklog
status: record
created: 2026-12-20
updated: 2026-12-20
related_issues: ["#4"]
related_mrs: ["!4"]
---

## What changed

- `lens/payload.py`: lens blocks and component blocks have one shape now. Each
  holds centred logits of the listed tokens (`up`, for layer outputs also `down`),
  the centred logit of the final answer, the mean logit, and `log_z` per
  temperature. `top_probs` and `answer_prob` are gone.
- `lens/lenses.py`: `lens_logits` added; `lens_probs` is its softmax.
- `config/thresholds.toml`: `[display] temperatures`.
- `frontend/src/lib/LensView.svelte`: a function switch (softmax, log-softmax,
  logits, centred logits) and a temperature slider over the configured values.
- Tests for the new payload fields.

## Why

Issue #4. The lens view showed probabilities for the residual stream and centred
logit pushes for layer outputs, with no way to see the same numbers before or
after softmax, or at another temperature.

## How

See [architecture](../reference/architecture.md), "The function applied to the
logits is chosen in the browser". The backend sends centred logits plus `mean` and
`log_z`; the browser computes the chosen function. No backend call when the
function or the temperature changes.

Listed values are rounded to 4 digits instead of 3: a temperature of 0.25
multiplies the rounding error of a logit by 4 before the exponential.

### Checks

- `uv run pytest`: 43 passed.
- `npm run check`: 0 errors, 0 warnings. `npm run build`: ok.
- Headless Firefox through the LAN address, default prompt, last layer, last
  position: softmax " Mary" 67.7 %, log-softmax -0.39, logit -74.75, centred logit
  +18.47. Temperature 0.25 to 5: 99.9 %, 95.9 %, 85.1 %, 67.7 %, 21.8 %, 4.5 %,
  0.5 %, 0.1 %. Zero backend calls during all clicks, no console errors, no
  overflow at 420 px.

### Found on the way

The GPU is shared. With the Lens server and the other GPU processes running, a
second Lens process sometimes fails at start with `CUDA_ERROR_OUT_OF_MEMORY`. A
full test run on CPU (`LENS_DEVICE=cpu`) takes about 8 minutes instead of 10
seconds.
