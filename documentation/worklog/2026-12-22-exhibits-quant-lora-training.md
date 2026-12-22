---
title: "Exhibits: quantisation, LoRA, training a tiny model"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#18"]
related_mrs: ["!17"]
---

## What changed

- Three exhibits with module, route, page and library entry: `quant`, `lora`,
  `training` (see `documentation/reference/exhibits.md`).
- `lens/x/plain.py`: an unwrapped copy of the model for the exhibits that replace
  weights.
- Eight concepts point to the new exhibits (six of the training wing to `training`,
  `quantization` and `post-training-quantization` to `quant`). The concepts of the
  adaptation wing get their link to `lora` when their cards are merged (#19).
- `LineChart.svelte` shows no legend and no end label for a single line.

## Why

Step 4 of #12: concepts that can be run get a live experiment.

## How

- Quantisation and LoRA never write to the model. They pass a changed set of
  weights to one forward pass with `torch.func.functional_call`.
- The first try used the Hugging Face model inside the bridge. Its parameter list
  holds the attention weights twice (joint and split), and the forward pass reads
  the split copies for queries and values only, so replacing weights by name gave
  wrong results. Hence the plain copy.
- The training run is a thread with a snapshot that the page polls. Both losses are
  measured the same way (mean of 4 random batches without an update), so the two
  lines of the chart can be compared.

## Checks

- `uv run pytest`: 128 passed (14 new: grid of the rounding, plain copy against
  the bridge, order of the rows, adapter at zero, LoRA learns and leaves the base
  weights alone, learning-rate shape, training text, limits, a tiny model learns,
  the routes and their refusals, one run at a time).
- `npm run check`: 0 errors, 0 warnings.
- Headless Firefox: the three pages show their numbers; the quantisation page
  reruns with the other step size; LoRA shows loss 3.935 to 0.181 in 60 steps and
  the changed probe; a training run of 600 steps was started from the page, showed
  progress and a stop button, and finished with 61 points and 6 samples; no
  sideways scrolling at 420 px; no console messages.

## Measured on this host

- Round to nearest per row on GPT-2 small: the first choice for the default prompt
  holds at 16 and 8 bits (KL 0.006 at 8 bits) and changes at 6 bits (KL 0.95).
- LoRA rank 4: 147,456 trainable weights of 124,439,808 (0.12%); 60 steps in 1.1 s.
  The control prompt changes too.
- Tiny model with 3 layers of width 96 (351,264 weights) on 197,772 characters: loss
  4.57 to 1.35 in 600 steps and 4.3 s.
- Largest setting of the tiny model (6 layers of width 256, context 128, 3,000
  steps, 4,796,928 weights): 125 s. The held-out loss is lowest at 1.26 and ends at
  2.97 while the training loss falls to 0.10, and the last sample is a sentence of a
  card word for word: the run shows overfitting.
