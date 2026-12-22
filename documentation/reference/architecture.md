---
title: "Lens architecture"
type: reference
status: active
created: 2026-12-20
updated: 2026-12-22
related_issues: ["#1", "#2", "#4", "#5", "#6", "#7", "#8", "#9", "#10", "#11", "#13"]
related_mrs: ["!1", "!2", "!4", "!5", "!6", "!7", "!8", "!9", "!10", "!11", "!12"]
---

## Overview

This document covers the GPT-2 small exhibits: the model code and the four pages
under `#/x/lens/`. The library around them (cards, checker, pages, settings) is
described in [library.md](library.md).

The exhibits show what GPT-2 small does on one prompt. A Python backend runs the model on
the GPU and caches everything one forward pass produces. A browser front end reads
that cache and never causes a forward pass by itself, except when the prompt changes
or when the user generates one more token.

```text
browser (Svelte)  --POST api/run {prompt}-->  FastAPI  -->  Engine  -->  GPT-2 small (CUDA)
                  --POST api/step {...}--->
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
| Server | `lens/server.py` | `api/meta`, `api/run`, `api/step`, `api/concepts`, static front end, cache of runs |
| Concept map | `data/concepts.json`, `lens/concepts.py` | Paper references as data, and their verifier |
| Front end | `frontend/src/lib/exhibits/LensExhibit.svelte` and the components beside it | Four pages and the papers sidebar |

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

The temperatures are a fixed grid, because each one needs its own `log_z`:
`temperature_step`, twice that, and so on up to `temperature_max`, both under
`[display]` in `config/thresholds.toml` (0.05 and 5.0; 1.0 must be on the grid).
Changing function or temperature only reads the payload. Layer outputs carry no
`log_z`: softmax is never applied to one part of the residual stream.

The slider starts at 0. Temperature 0 has no `log_z`; the browser shows the limit
of softmax there: probability 1 for the top token of a cell and 0 for all others.

A lens block also carries `next`, `[layer][position]` without the last position:
the centred logit of the token that follows in the prompt. The side panel shows it
as "Actual next token in the prompt" under the chosen function (or "Next token, as
generated" when that token was generated).
`tests/test_server.py::test_lens_next_token_is_the_token_that_follows_in_the_prompt`
checks it against the model's own probabilities.

`tests/test_server.py::test_lens_values_give_back_logits_and_probabilities` checks
that the browser's formulas give the model's own logits and probabilities at the
last layer, for every temperature.

### Generation, one token per step

`POST api/step` generates one token. `State.step` takes the logits of the last
position of the sequence so far (kept in the run cache next to the payload),
chooses a token with `Engine.pick`, and runs the longer sequence. Temperature 0 is
greedy (`argmax`); above 0 one token is drawn with `torch.multinomial` from
`softmax(logits / temperature)`. A step costs one forward pass. The engine has no
KV cache: it runs the whole sequence again. The pages say so, and show what a
system with a KV cache would keep and compute.

The browser keeps one payload, the newest (`app.full`), and one record per
generated token (`app.picks`: token, temperature, probability, drift). The sequence
of an earlier step is a prefix of the newest payload, cut by `slicePayload` in
`frontend/src/lib/gen.ts`. This is exact up to the stored digits, because a
position reads only the positions up to itself;
`tests/test_server.py::test_greedy_step_appends_the_most_probable_token` checks
that a later token leaves the earlier positions unchanged. `drift` is the largest
change the browser saw at the earlier positions between two passes.

Sampling can be cut by three filters, applied after the temperature in the order
top-k, top-p, min-p (`keep_mask` in `lens/engine.py`). Each filter sees what the
one before left, rescaled to sum 1. Order and edge rules are those of the Hugging
Face transformers warpers; `tests/test_sampling.py` compares the result with
`TopKLogitsWarper`, `TopPLogitsWarper` and `MinPLogitsWarper` of the installed
version. Other engines may apply the filters in another order. Greedy ignores the
filters: the most probable token survives every one of them. The pick reports
`kept`, the number of tokens left, and `kept_mass`, the probability they held
before the cut.

All three filters keep the most probable tokens, so the number of kept tokens
describes the result. The payload carries `last_sorted`: the centred logits of the
last position after the final layer for the whole vocabulary, largest first,
without ids (about 0.4 MB). From it `keptBy` in `gen.ts` computes what any setting
would leave, so the pages show the cut live, before a token is generated and
without a backend call. A recorded step shows the values the server reported for
its pick. The browser check compared the two for 12 picks; they agreed.
`slicePayload` drops `last_sorted`, because the last position of a cut sequence is
another one; `state.svelte.ts` keeps the prompt's own for "Discard generated tokens".

All four views show the sequence of the step in view (`app.payload`); generated
tokens are marked. Moving between recorded steps and sub-steps reads the payload
only.

One token has these sub-steps, for L layers (`beat` in `gen.ts`):

| Sub-step | What it shows |
|---|---|
| 0 | Input: token plus position embedding |
| 1 to 2L | For each layer: attention (what the last position reads, mean over the heads), then MLP |
| 2L + 1 | Final decode: the top tokens and the rest of the vocabulary |
| 2L + 2, 2L + 3 | Pick and append. Only when the next token has been generated |

In the pass for the prompt all columns are computed together; after that only the
last column is new. Both pages draw this difference.

| Page | File | For |
|---|---|---|
| Generation | `Generation.svelte` | Grid of lens readouts, detail of the sub-step, cost panel (size of a KV cache, columns to compute) |
| Visual view | `Visual.svelte` | The same sub-steps as towers of layer blocks in a 2.5D scene, with arrows for attention and for the picked token; plain-language captions |
| Controls | `GenBar.svelte`, `TempSlider.svelte` | Generate, back to the prompt, step and sub-step, play, temperature, filters |

### Token limit

`max_tokens` (64) is the default limit for prompt plus generated tokens. A request
may ask for another limit from `min_tokens` (2) up to `max_tokens_cap` (96); both are
in `api/meta`, and the field next to the prompt sends it. The front end checks the
field against that range before it sends anything: while the field holds no valid
limit, Run and Generate are off and the reason stands next to the field. The app
keeps working with the last valid limit (`app.limit`; the text of the field is
`app.limitText`). The top-k field works the same way, from 0 to the vocabulary
size. That last valid limit can be a value the user only passed through while
typing, so while the field is invalid the counter shows no limit at all.

`generateBlocked` in `state.svelte.ts` gives the one reason why "Generate next
token" cannot be used: an invalid limit field first, then a reached limit, then an
invalid top-k field (not at temperature 0, where filters are not used). The button's
tooltip and the final-decode texts of both pages use it; the pages invite to press
the button only when it returns nothing. The cap exists because run time and payload size grow fast with the
length: measured on the development machine, 65 tokens take about 3.7 s and 11 MB,
128 tokens about 9 s and 31 MB (the attention patterns grow with the square).

### Front end

An error banner records which inputs the failed request depended on (`fail` in
`state.svelte.ts`): the prompt and the limit for Run, the limit and the sampling
settings for Generate. It goes away when one of them is changed to a valid value,
or with the next successful request. When no answer arrives at all, `api.ts` throws
`Unreachable` with a plain sentence instead of the browser's text; that error is
not tied to an input.

Svelte 5 with Vite, built to `frontend/dist` and served by FastAPI. All backend
URLs are relative (`api/...`) and the build uses a relative base, so the page works
from any host and path. No fonts or scripts are loaded from other servers. State
lives in `frontend/src/lib/state.svelte.ts`; `run()` and `generate()` there are the
only functions that can cause a forward pass.

The app icon is one SVG, `frontend/public/favicon.svg`: a lens over three bars
that grow from bottom to top, in the colours of `app.css`. It is the tab icon and
the mark before the name in the header. `apple-touch-icon.png` is a 180 px render
of it without the rounded corners; render it again when the SVG changes.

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
| `GET api/meta` | Model sizes from the config, token limit and its cap, lens names, classes, thresholds (with the temperature grid), score descriptions, per-head class and scores |
| `POST api/run` `{prompt, limit?}` | Tokens, `n_prompt`, attention `[layer][head][from][to]`, final scale, push tables, `temperatures`, both lenses (centred logits with `mean`, `log_z` and `next`) and the decoded attention and MLP outputs `components.{attn,mlp}` (centred logits with `mean`), `last_sorted`, vocabulary for the ids used. 422 for an empty or too long prompt or a limit outside 2 to the cap |
| `POST api/step` `{prompt, generated, temperature, top_k?, top_p?, min_p?, limit?}` | `pick` (`token_id`, the settings, `probability` after the filters, `kept`, `kept_mass`) and `payload`, the same shape as `api/run`, for the sequence one token longer. `generated` holds the token ids generated so far. `top_k` 0, `top_p` 1 and `min_p` 0 are off. 422 when the limit is reached, the temperature is outside 0 to the largest on the grid, or a filter value is out of range |
| `GET api/concepts` | The concept map |

### Container image

`Dockerfile` builds one image in two stages. The first stage builds the front end
with Node 22. The second stage starts from the uv image for Python 3.12, installs
the locked dependencies without the development group, copies `lens/`, `config/`,
`data/` and the built front end, and then loads the model and the tuned lens once
on the CPU through `LensModel` and `load_tuned_translator`. That run puts exactly
the files a start reads into the Hugging Face cache of the image (`HF_HOME=/opt/hf`).
After it the image sets `HF_HUB_OFFLINE=1`, so the server never asks Hugging Face.
A model other than the default one is not in the image.

The head scores are not in the image: they are measured on the GPU at the first
start and written to `LENS_CACHE_DIR=/data`, which is a volume. The CUDA libraries
come with the PyTorch wheel; the NVIDIA Container Toolkit adds the driver of the
host. The process runs as user 1000 and is process 1, so a stop signal reaches
uvicorn directly.

`compose.yaml` describes one service with all GPUs, the port and the volume. It
holds no reverse-proxy settings: host name, certificates and access control belong
to the deployment.

Measured on the build machine: image 6.8 GB; the first start is healthy after about
a minute, a later start with the volume answers after 8 s; about 1.6 GB of memory and
3 GB of GPU memory when idle; a stop takes 2 s.
