---
title: "Exhibits beyond the Lens pages"
type: reference
status: active
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#17", "#18", "#20", "#22", "#24", "#25", "#27"]
related_mrs: ["!15", "!17", "!18", "!20", "!23", "!24", "!25"]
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
| `quant` | The prediction of the model with its weights rounded to 16 down to 2 bits | `lens/x/quant.py` | `POST api/x/quant` |
| `lora` | A low-rank adapter trained on a few lines, with the answers before and after | `lens/x/lora.py` | `POST api/x/lora` |
| `training` | A small character-level transformer trained from scratch on the library texts | `lens/x/tiny.py` | `GET`, `POST`, `DELETE api/x/training` |
| `steering` | A direction from two prompts added to the residual stream while the model writes | `lens/x/steering.py` | `POST api/x/steering` |
| `prompting` | One question in three prompt forms, answered by a model of a remote provider | `lens/x/prompting.py` | `POST api/x/prompting` |
| `sae` | A sparse autoencoder trained on residual vectors of the model while it reads the library | `lens/x/sae.py` | `GET`, `POST`, `DELETE api/x/sae`, `GET api/x/sae/features/<n>` |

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

### Quantisation

`{prompt, per_row}` rounds every weight matrix of the model to a symmetric grid of
2^b - 1 values (round to nearest; the step is the largest absolute weight of a row
or of the matrix, divided by the number of positive values) for each width in
`quant.BITS`, and runs the prompt through each rounded model. Per width it returns
the size, the relative error of the weights, the KL divergence from the original
next-token distribution, the probability that the original first choice keeps, and
the most probable tokens. Biases and normalisation weights are not rounded.

The rounded weights exist only for one forward pass
(`torch.func.functional_call`); the model keeps its weights.

### LoRA

`{lines, probe, control, rank, steps}` trains a low-rank addition to the matrix
that makes queries, keys and values (`attn.c_attn.weight`) in every layer, on the
given lines as one batch, with AdamW. The base weights get no gradient. It returns
the loss before every step and after the last, the number of trainable and of all
weights, and for the probe and the control prompt the most probable next tokens
and a greedy continuation before and after. The adapter is discarded after the
request.

The control prompt is there to show the side effect: an adapter trained on a few
lines also changes answers that the lines say nothing about.

### Training a tiny model

`POST` with `{layers, width, context, steps}` starts a run in a thread of the
server and returns at once; `GET` returns the state of the current or last run
(losses on training and held-out text at about 60 points, samples of generated text
at 6 points); `DELETE` stops a run. There is one run at a time for the whole
server: a second `POST` while one is in progress is refused with status 409.

The model is a decoder-only transformer with 4 heads, built new for every run. The
training text is the title, summary, text and reason of every written card
(`tiny.corpus`), so it grows with the library; the last tenth is held out.

### Steering

`{prompt, plus, minus, layer, strength}`. The direction is the mean residual vector
of `plus` minus that of `minus`, read at `blocks.<layer>.hook_resid_pre` over all
tokens after the start token. A hook adds `strength` times the direction at the
same place, to every token after the start token, in every forward pass of the
continuation. The answer holds the greedy continuation and the next-token
prediction for the strengths `-s`, 0 and `+s`; the KL divergence of the next-token
prediction from the unsteered one for nine strengths from `-2s` to `+2s`; the
length of the direction and the mean length of a residual vector of the prompt at
that layer; and the tokens that the direction pushes up and down most when it is
multiplied with the unembedding directly (a rough reading: the layers in between
and the final norm are left out).

### Prompting

`{provider, question, expected}` sends the question to the model of a stored
provider in three forms: the question alone, after three solved examples as
earlier turns, and with a request to reason step by step. The three calls run at
the same time. Per form the answer holds the messages as sent, the answer text,
the token counts and the model name that the provider reports, the time, and
whether `expected` stands in the final answer (the text after the last "Answer:",
or the whole text). This is the only exhibit that runs on a remote provider; the
page names the provider, its host and the model.

The call is `providers.chat`: `POST <base_url>/chat/completions` with `model`,
`messages`, `max_tokens` and `temperature` 0, and the key as bearer token. It reads
`choices[0].message.content`, `choices[0].finish_reason`, `usage.prompt_tokens`,
`usage.completion_tokens` and `model`. The field names were checked against the
OpenRouter API reference on 2026-12-22. That reference marks `max_tokens` as
deprecated in favour of `max_completion_tokens` but still accepts it; `max_tokens`
is sent because other OpenAI-compatible servers know only that name.

The page does not call the provider when it opens: a call can cost money.

### Features of a sparse autoencoder

`POST {layer, features, steps, penalty}` starts a run in its own thread; `GET`
returns its state, `DELETE` stops it. One run at a time for all visitors. A run has
three phases:

1. Reading. The text of all written cards (the same text as for the tiny model, at
   most `MAX_TOKENS` tokens) is cut into pieces of `CHUNK` tokens, each with the
   start token in front. The residual vector at `blocks.<layer>.hook_resid_pre` is
   kept for every token except the start token. Every tenth piece is held out.
2. Training. The autoencoder is `f = ReLU(W_enc (x - b_dec) + b_enc)`,
   `x_hat = W_dec f + b_dec`. The loss is the squared error per vector plus
   `penalty` times the sum of `f`. The columns of `W_dec` are set back to length 1
   after every step. All vectors are multiplied by one factor first, so that their
   mean length is the square root of the width; a penalty then means about the same
   at every layer. `b_dec` starts at the mean vector, `W_enc` as the transpose of
   `W_dec`. Adam, batches of 1,024 vectors, warm-up, and a learning rate that falls
   to zero over the last fifth. There is no resampling of dead features. The curve
   for the training text is measured on the first 8,192 training vectors, the curve
   for held-out text on all held-out vectors.
3. Measuring. On held-out text: the share of variation explained, the mean number of
   active features per token, and the loss of GPT-2 with the layer input unchanged,
   replaced by the rebuilt vectors, and replaced by zeros (the start token is never
   changed). "Loss recovered" is `(zero - rebuilt) / (zero - unchanged)`. For every
   feature: the share of tokens where it is active and its 20 strongest tokens. The
   label of a feature is the three tokens most frequent among those 20.

A stopped run is not measured. `GET api/x/sae/features/<n>` gives one feature of a
finished run: the strongest tokens with their context, and the tokens that its
decoder direction pushes up when it is multiplied with the unembedding directly (the
same rough reading as in the steering exhibit).

The page charts the two measures from the first tenth of the run on, because the
values of an untrained autoencoder are many times larger; the table below the
charts has every point.

### The plain copy of the model

Quantisation and LoRA replace weights by name. TransformerBridge rewires the model
it loads (its attention has separate query, key and value layers next to the
original joint one), so these two exhibits use a second, unwrapped copy of the same
weights (`lens/x/plain.py`). It is loaded when one of them runs for the first time
and takes about 500 MB of GPU memory. A test checks that it predicts what the
bridge predicts.

## Configuration

The limits are constants of the modules (`tokenizer.MAX_CHARS`,
`kvcache.MAX_NEW_TOKENS`, `kvcache.REPEATS`, `quant.BITS`, `lora.RANKS`,
`lora.MAX_STEPS`, `lora.MAX_LINES`, `lora.MAX_LINE_TOKENS`, `tiny.LIMITS`,
`steering.MAX_STRENGTH`, `prompting.MAX_QUESTION_CHARS`, `prompting.MAX_TOKENS`,
`sae.LIMITS`, `sae.PENALTY`) and are sent to the page in
`api/meta` under `exhibits`. Prompts follow the default token limit (`max_tokens`).

## Technical Details

- A training run does not take the lock: it has its own model and runs for up to
  about two minutes (125 s measured for the largest setting). While it runs, the timings of the KV-cache exhibit are disturbed.
- A run of the sparse autoencoder takes the lock only for single forward passes of
  GPT-2 (while it reads the text and while it measures the loss), not while it
  trains. While it runs it holds the vectors on the GPU, about 6 KB per token of
  the text (1.1 GB for the 174,100 tokens of all 483 cards; computed from the sizes, not
  measured). After the run only the autoencoder stays. The largest setting took
  84 s on that text, the default setting 21 s (measured in the image for `8907c49`).
- The routes that run the model take the same lock as `api/run`, so a timing is not
  disturbed by another request of this server. Other programs on the GPU can still
  disturb it.
- `LineChart.svelte` draws the line charts of the exhibits: one line per series,
  legend, names at the line ends, the unit at the top left, a crosshair with all series, arrow keys when it
  has the focus. The two series colours (`--series-1`, `--series-2`) were checked
  for separation under colour-vision deficiency and for contrast on the page
  surface.
