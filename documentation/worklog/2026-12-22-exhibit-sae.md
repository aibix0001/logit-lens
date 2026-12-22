---
title: "Exhibit: features of a sparse autoencoder"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#22"]
related_mrs: ["!20"]
---

## What changed

- New exhibit `sae` with module, routes, page and library entry (see
  `documentation/reference/exhibits.md`). It is the last exhibit of the list in #12.
- `LineChart.svelte` puts the unit of the y-axis at the left edge, so that a longer
  unit is not cut off. This moves the unit in the charts of the other exhibits too.

## Why

Step 4 of #12. Sparse autoencoders are the main tool behind the feature cards of
the interpretability wing; the exhibit lets a reader train one and look at what it
finds.

## How

- The dictionary is trained on this host, on the library text, in seconds. A
  published dictionary would be a download and was not used. The page says how small
  this one is and what follows from that.
- Settings were chosen by trial on layer 6 with 3,000 steps: 4,096 features with
  penalty 3 explained 66% of the variation on held-out text with 20 active features
  per token; penalty 6 only 24%, with 248 dead features; 2,048 features with penalty
  2 explained 76% with 35 active features and no dead feature. The last one is the
  default.
- With 4,096 features most features were active for 0.02% of the tokens and showed
  no pattern. 72,000 tokens are too few for that size; the page still offers it.
- A bug found in the browser: after a second run the page kept the feature number
  of the first run and showed no feature. The selection is now reset when a run has
  no result.

## Checks

- `uv run pytest`: 143 passed (6 new: the autoencoder at its start, the limits, one
  run with its measures, the unchanged loss against a plain forward pass, a stored
  activation against a fresh forward pass, the routes with one run at a time).
- `npm run check`: 0 errors, 0 warnings.
- Headless Firefox: a run started from the page goes through its three phases and
  shows both charts, the four results, the loss table and the feature list; order,
  search and the choice of a feature work; a second run can be stopped and a third
  one finishes; no sideways scrolling at 420 px; no console messages.

## Measured on this host

Default run (layer 6, 2,048 features, penalty 2, 3,000 steps) on 79,744 tokens of
231 cards: 13.6 s; 76.1% of the variation explained on held-out text (78.2% on
training text); 34.6 active features per token; loss of GPT-2 4.508 unchanged,
4.666 with the rebuilt vectors, 11.106 with zeros, so 97.6% recovered; no dead
feature; 365 features have the same token at all 20 strongest places. Example:
feature 1067 is strongest on " training" before a noun ("training set", "training
script") and pushes up "regimen", "sessions", "exercises" at the output.

Largest setting (layer 11, 8,192 features, penalty 0.5, 6,000 steps): 75 s; 86.0% explained with 361 active features per token; loss recovered 100.1% (the loss with the rebuilt vectors was a little below the unchanged loss).

## Open points

- The concepts `sparse-autoencoder`, `feature`, `superposition` and
  `polysemanticity` get their link to this exhibit with their cards (#21).
- No resampling of dead features, no comparison with other kinds of autoencoder
  (top-k, JumpReLU), no feature steering.
