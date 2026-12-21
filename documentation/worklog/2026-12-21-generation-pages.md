---
title: "Generation pages, finer temperature, token limit"
type: worklog
status: record
created: 2026-12-21
updated: 2026-12-21
related_issues: ["#6"]
related_mrs: ["!6"]
---

## What changed

- New page **Generation**: one button generates the next token. The pass for the
  last column is recorded as sub-steps (input, attention and MLP of every layer,
  final decode, pick, append) with Play, Previous, Next and a slider. A grid shows
  the lens readouts, a panel explains the sub-step with its numbers, and a cost
  panel shows the size of a KV cache for the sequence and the columns to compute
  with and without one.
- New page **Visual view**: the same sub-steps as a 2.5D scene for a lay audience.
  One tower of layer blocks per token, each block with its lens readout, arrows for
  the three most-read earlier positions, the picked token moving to the next input
  place. In the pass for the prompt all towers rise together.
- All pages share one sequence and one step. Heads and Logit lens show the sequence
  of the step in view; generated tokens are marked in orange.
- Backend: `POST api/step` (pick a token, run the longer sequence), `Engine.pick`
  (greedy at temperature 0, else sampling), `n_prompt` in the payload, a token
  limit per request up to `max_tokens_cap`.
- Temperature: a grid from 0.05 to 5.0 in steps of 0.05 (100 values) replaces the
  list of 8. The slider is longer and starts at 0, the greedy limit. It is one
  component, shared by the Logit lens page and the generation controls.
- Layer outputs no longer carry `log_z` (softmax normalisers). The front end
  stopped using them in !5; with 100 temperatures they were half of the cost.
- New help topic "Generation, token by token" with two verified references to
  "Attention Is All You Need".

## Why

The app showed one pass over the prompt. The owner asked how to show what the
model does after that, for two audiences: people who know the model, and people
who do not. A mock-up of both pages was reviewed first.

## How

- A step is one full forward pass; the owner accepted this for a model of this
  size. The engine has no KV cache, and the pages say so.
- The browser keeps only the newest payload. An earlier step is a prefix of it,
  because a position reads only the positions up to itself. This keeps memory flat
  and makes moving between steps free of backend calls.
- Attention in the animation is the mean over the heads of a layer (owner's choice
  after an explanation of the alternative, the single strongest head).
- The visual view uses CSS boxes and one SVG overlay. No 3D library.
- The token-limit cap is 96, not the model's 1024: run time and payload size grow
  fast with the length (see the architecture reference).

## Checks

- `uv run pytest`: 50 passed (6 new: temperature grid, greedy step, sampled step,
  continued step, limit and cap, bad steps).
- `npm run check`: 0 errors, 0 warnings. `python -m lens verify-concepts`: all
  references verified.
- Headless Firefox through the LAN address, test prompt of the IOI paper:
  - Reference values unchanged: " Mary" 67.7%; `all other tokens` 7.4% (T=1),
    58.2% (T=1.5), 99.7% (T=5), `<0.1%` (T=0.25). At T=0: 100% and 0%.
  - Greedy generation gives " Mary", " and", " Mary", " said". Each "Generate next
    token" causes exactly one `api/step` call. Play, Previous, Next, the slider,
    the step buttons, both pages, Heads and Logit lens cause none.
  - A sampled step at temperature 1.5 reports the drawn token and its probability.
  - At the token limit the button is off and states the reason. A limit below the
    prompt length gives the server's message.
  - No console message. No horizontal overflow at 420 px on any of the four pages.

## Not checked

- Chrome, and a second machine.
- No automated front-end tests.
- Sequences near the cap of 96 tokens were measured on the server only, not viewed.
