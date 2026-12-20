---
title: "Lens view: decode attention-layer and MLP outputs"
type: worklog
status: record
created: 2026-12-20
updated: 2026-12-20
related_issues: ["#2"]
related_mrs: ["!2"]
---

## What changed

- `lens/payload.py`: the payload has a new `components` block with `attn` and
  `mlp`. Each holds the most pushed-up and most pushed-down tokens per layer and
  position, and the push on the model's final answer at that position.
- `frontend/src/lib/LensView.svelte`: a "decode" switch (residual stream, attention
  output, MLP output). In the two new modes the grid shows the most pushed-up
  token, the side panel lists pushed-up and pushed-down tokens, and the chart
  shows the push on the final answer across layers. A notice appears when no token
  moves by more than `display.small_direct_effect` logits.
- Two tests, see [architecture](../reference/architecture.md).

## Why

Issue #2. The lens view showed only the residual stream after each layer. To see
which layer writes a prediction, and whether attention or the MLP writes it, the
layer outputs must be readable on their own.

## How

A layer output is decoded as a direct logit effect, with the final norm's scale
taken from the real pass. This is the map the heads view already uses, so the
attention-output numbers are the sum of that layer's head numbers plus the layer
bias. The logit and tuned lens are not applied to a single component; the lens
switch is disabled in the new modes.

No new hook and no new forward pass: both vectors were already cached.

### Checks

- `uv run pytest`: 42 passed.
- `npm run check`: 0 errors, 0 warnings. `npm run build`: ok.
- Headless Firefox through the LAN address, default prompt: all three modes
  render, cell clicks update the side panel, the lens buttons are disabled in the
  new modes and work again for the residual stream, zero backend calls during
  clicks, no console errors, no horizontal overflow at 420 px.
- Default prompt, last position: the attention output of layer 9 pushes " Mary" by
  +6.88 logits, the largest push in the grid. Layer 9 holds two of the three name
  mover heads of the IOI paper.

### Not done

- The embedding is not offered as a third component.
- No automated front-end test.
