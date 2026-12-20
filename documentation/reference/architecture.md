---
title: "Lens architecture"
type: reference
status: active
created: 2026-12-20
updated: 2026-12-21
related_issues: ["#1", "#2", "#4", "#5"]
related_mrs: ["!1", "!2", "!4", "!5"]
---

## Overview

Lens shows what GPT-2 small does on one prompt. A Python backend runs the model on
the GPU and caches everything one forward pass produces. A browser front end reads
that cache and never causes a forward pass by itself, except when the prompt changes.

```text
browser (Svelte)  --POST api/run {prompt}-->  FastAPI  -->  Engine  -->  GPT-2 small (CUDA)
        ^                                        |
        +----------- one JSON payload -----------+
```

| Part | File | Job |
|---|---|---|
| Model wrapper | `lens/model.py` | Loads the model through TransformerLens, reads sizes from its config, owns the final norm and unembedding maths |
| Engine | `lens/engine.py` | One forward pass per prompt; caches attention patterns, per-head values and outputs, residual stream after every layer |
| Lenses | `lens/lenses.py` | Translators: identity (logit lens) or one affine map per layer (tuned lens) |
| Classifier | `lens/classify.py`, `lens/ioi.py` | Head scores on synthetic prompts, path patching, classes from thresholds |
| Payload | `lens/payload.py` | Turns one cached run into the JSON the front end reads |
| Server | `lens/server.py` | `api/meta`, `api/run`, `api/concepts`, static front end, prompt cache |
| Concept map | `data/concepts.json`, `lens/concepts.py` | Paper references as data, and their verifier |
| Front end | `frontend/src` | Two views and the papers sidebar |

## Usage

See the [README](../../README.md) for install, run and configuration.

## Technical Details

### One forward pass per prompt

`Engine.run` calls `run_with_cache` once with a fixed list of hooks: embeddings,
and per layer the attention pattern, per-head values (`hook_v`), per-head mixed
values (`hook_z`), attention output, MLP output and the residual stream after the
layer, plus the final norm's scale. `State.run` in `lens/server.py` keeps the last
`run_cache_size` prompts; a repeated prompt is served from memory.
`tests/test_server.py::test_one_forward_pass_per_prompt` checks the counter.

The payload holds everything both views need, so clicking tokens, heads, sources,
layers or the lens switch only reads it. The browser check in the
[worklog](../worklog/2026-12-20-lens-explorer.md) confirmed zero backend calls
during clicks and exactly one `api/run` call for a new prompt.

### The final norm is handled explicitly

GPT-2 ends with a layer norm: `logits = ((x - mean(x)) / s * g + b) @ W_U`, where
`s` depends on the whole residual stream `x`. With `s` taken from the real pass and
held fixed, the map is linear in `x`. The residual stream is a sum of components
(token and position embedding, every head's output, each layer's attention bias,
every MLP output), so every component gets an exact share of the final logits:

`direct effect of component c at position i = ((c - mean(c)) / s_i * g) @ W_U`

The shares plus the constant `b @ W_U` add up to the model's logits
(`test_component_logit_effects_sum_to_final_logits`). This is the "direct logit effect" in the
UI. It leaves out everything a component does through later layers.

Displayed push values use an unembedding with the vocabulary mean removed, so a
value says how far a token moves relative to the average token. A shift of all
logits by the same amount does not change the prediction.

### Per-source contribution of a head

A head's output at position `i` is `sum_j A[i, j] * (v[j] @ W_O)`: attention
weight times the OV output of each source token `j`. GPT-2's attention output bias
belongs to the layer, not to a head, and is a separate component. The backend sends
the per-source push at full attention and unit scale; the front end multiplies by
`A[i, j] / s_i`. Tests: per-source contributions sum to the head's output, and the
browser numbers match the engine (`test_payload_push_matches_the_engine`).

### Lenses are swappable

A translator maps the residual stream after layer `l` to a vector that the final
norm and unembedding can decode. `IdentityTranslator` is the logit lens.
`AffineTranslator` is the tuned lens: `h + (A_l h + b_l)`. The weights are the
pretrained GPT-2 lens from the Hugging Face space `AlignmentResearch/tuned-lens`
(`lens/gpt2/params.pt`), loaded directly, not through the `tuned-lens` package.
Translator `k` in that file belongs to hidden state `k` (0 = embeddings), so the
residual stream after layer `l` uses translator `l + 1`; the last layer has none.
`tests/test_lenses.py` checks that this indexing gives a lower KL divergence to the
model's output than the logit lens at every layer, and that the neighbouring
indexing is worse.


### Layer outputs are decoded as direct logit effects

The lens view has a second switch: decode the residual stream (the two lenses
above), or one layer's attention output or MLP output on its own. A layer output
is one component of the residual stream, not the whole stream, so the lenses do
not fit it: the final norm's scale belongs to the full stream, and the tuned lens
was trained on the full stream. `build_payload` sends these vectors through the
same map as the heads, `LensModel.direct_logits` with the scale of the real pass.
The values are logit changes relative to the average token, not probabilities, and
the lens switch is disabled in these modes.

The tabs stand in the order of the computation inside a block: `Attention adds`,
`MLP adds`, `Residual stream (running sum)`. The first two show what one layer
adds. The third shows the sum of the embeddings and of every layer output up to
that layer, so it is not that layer's attention plus MLP alone.

The two kinds of view are not on one scale. `LensModel.decode` runs the real
final norm, which divides each layer's state by that state's own scale. The layer
outputs use `final_scale`, the scale of the last layer in the real pass. A centred
logit that falls from one residual-stream row to the next therefore does not mean
that a layer pushed the token down. The view says so in the logit lens description.

Both vectors were already in the cache (`hook_attn_out`, `hook_mlp_out`), so the
switch needs no new forward pass.
`tests/test_engine.py::test_attention_output_push_is_the_sum_of_its_heads` checks
that the decoded attention output equals the sum of the layer's head pushes plus
the push of the layer bias, and
`tests/test_server.py::test_component_push_matches_the_engine` checks the payload
against the engine.


### The function applied to the logits is chosen in the browser

The lens view shows the residual stream under one of four functions: softmax
(probability), log-softmax, logits, or centred logits (logit minus the mean over
the vocabulary). Softmax and log-softmax take a temperature: `softmax(x / T)`.
The default is softmax.

A layer output is always shown as centred logits. The other three functions are
switched off there, each with its reason in a tooltip: a probability exists only
for the complete residual stream, and the raw logit of one part includes that
part's mean over the vocabulary, which moves every token by the same amount.

With softmax the side panel adds a row `all other tokens`: 1 minus the sum of the
listed probabilities, for the vocabulary size from the model config minus the
number of listed tokens. Raw logits of different layers have different means, so
with the logits function "Final answer across layers" shows numbers without bars.

All four functions keep the order of the tokens, so one list of token ids serves
all of them. Per cell, `_decoded` in `lens/payload.py` sends the centred logits `x`
of the listed tokens plus two things the browser cannot compute without the whole
vocabulary:

| Field | Meaning | Use |
|---|---|---|
| `mean` | mean logit over the vocabulary | `logit = x + mean` |
| `log_z[t]` | log of the sum of `exp(x / t)` over the vocabulary, one per temperature | `log-softmax = x / t - log_z[t]` |

The temperatures are a fixed list, `[display] temperatures` in
`config/thresholds.toml` (must contain 1.0), because each one needs its own
`log_z`. Changing function or temperature only reads the payload.

A lens block also carries `next`, `[layer][position]` without the last position:
the centred logit of the token that follows in the prompt. The side panel shows it
as "Actual next token in the prompt" under the chosen function.
`tests/test_server.py::test_lens_next_token_is_the_token_that_follows_in_the_prompt`
checks it against the model's own probabilities.

`tests/test_server.py::test_lens_values_give_back_logits_and_probabilities` checks
that the browser's formulas give the model's own logits and probabilities at the
last layer, for every temperature.

### Front end

Svelte 5 with Vite, built to `frontend/dist` and served by FastAPI. All backend
URLs are relative (`api/...`) and the build uses a relative base, so the page works
from any host and path. No fonts or scripts are loaded from other servers. State
lives in `frontend/src/lib/state.svelte.ts`; `run()` there is the only function
that can cause a forward pass.

### Paper references

`data/concepts.json` holds one entry per concept: a one-line summary (hover text),
a definition in our own words, and references with paper title, organisation, year,
exact section heading, one sentence on what the section covers, and a deep link.
Anthropic sources come first; others are flagged. `python -m lens verify-concepts`
fetches every link and checks that the anchor exists and that the heading at the
anchor equals the stored heading exactly. Run it after every edit of the file.

### API

| Route | Returns |
|---|---|
| `GET api/meta` | Model sizes from the config, lens names, classes, thresholds, score descriptions, per-head class and scores |
| `POST api/run` `{prompt}` | Tokens, attention `[layer][head][from][to]`, final scale, push tables, `temperatures`, both lenses (with `next`) and the decoded attention and MLP outputs `components.{attn,mlp}` as centred logits with `mean` and `log_z`, vocabulary for the ids used. 422 for an empty or too long prompt |
| `GET api/concepts` | The concept map |
