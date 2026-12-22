---
title: "Exhibits beyond the Lens pages"
type: reference
status: active
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#17"]
related_mrs: ["!15"]
---

## Overview

An exhibit is a live experiment with its own page under `#/x/<id>`. The four pages
on GPT-2 small (`#/x/lens/...`) are described in [architecture.md](architecture.md).
This document covers the smaller exhibits. Each one has a module in `lens/x/`, one
route, one page in `frontend/src/lib/exhibits/` and an entry in
`library/exhibits.toml`. A concept points to its exhibit with `exhibit = "<id>"`.

Every exhibit contains a check against the model: the page states how far its own
computation is from what the model or the tokenizer produced.

| Id | Shows | Module | Route |
|---|---|---|---|
| `tokenizer` | A text as tokens, and the byte-pair merges of every word | `lens/x/tokenizer.py` | `POST api/x/tokenizer` |
| `attention` | The attention weights of one head from its queries and keys | `lens/x/attention.py` | `POST api/x/attention` |
| `kvcache` | Greedy generation with and without the key-value cache, timed | `lens/x/kvcache.py` | `POST api/x/kvcache` |

## Usage

### Tokenizer

`{text}` (at most 500 characters) returns the counts, and per word: the bytes it
starts from, every merge step with the number of the merge, and the final pieces
with their ids. The merges are replayed from the merge list of the tokenizer
(`backend_tokenizer` of the Hugging Face tokenizer), not taken from its output;
`agrees` says whether the replay gives the tokenizer's own ids. No model runs.

A symbol is sent as bytes. Its `text` is null when the bytes are not whole UTF-8
characters; the page then shows the bytes in hexadecimal.

### Attention from scratch

`{prompt, layer, head, position?}` runs one forward pass and reads `hook_q`,
`hook_k` and `hook_pattern` of that layer. For the token at `position` (the last
one when absent) it returns per token: the dot product of query and key, the score
after division by the root of the head size, whether the mask keeps it, the softmax
weight, the weight of the model, and the summands of the dot product. `max_diff` is
the largest difference between the recomputed weights and the model's.

### KV cache

`{prompt, new_tokens}` (1 to 128) generates greedily with the Hugging Face model
behind the bridge: once with `past_key_values`, once with a full forward pass per
step on the same tokens. Each timing is the median of 3 runs, with
`torch.cuda.synchronize()` before each clock read. Per step it returns both times,
the largest difference between the logits of the two runs and whether both choose
the same token. `cache_bytes` is computed from the shapes: keys and values, one
vector of the model width each, per layer and token, 4 bytes a number.

The time ratio on this host is small (about 1.1 to 1.5 for 48 tokens) because a
fixed cost per call dominates a model of this size on a GPU. The page therefore
also shows the token positions computed, which differ by a large factor.

## Configuration

The limits are constants of the modules (`tokenizer.MAX_CHARS`,
`kvcache.MAX_NEW_TOKENS`, `kvcache.REPEATS`) and are sent to the page in
`api/meta` under `exhibits`. Prompts follow the default token limit (`max_tokens`).

## Technical Details

- The routes that run the model take the same lock as `api/run`, so a timing is not
  disturbed by another request of this server. Other programs on the GPU can still
  disturb it.
- `LineChart.svelte` draws the line charts of the exhibits: one line per series,
  legend, names at the line ends, a crosshair with all series, arrow keys when it
  has the focus. The two series colours (`--series-1`, `--series-2`) were checked
  for separation under colour-vision deficiency and for contrast on the page
  surface.
