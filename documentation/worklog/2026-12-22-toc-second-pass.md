---
title: "Second pass over the table of contents"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#24", "#26"]
related_mrs: ["!24"]
---

## What changed

- 91 new concepts with cards, in 13 wings: transformer block 6, decoding 3,
  training 9, lineage 10, adaptation 5, prompting 3, retrieval 5, agents 4,
  inference 5, interpretability 13, evaluation 6, safety 13, multimodal 9. The
  library has 483 concepts, all with a card. The new cards hold 563 paper
  references (44 of them outside arXiv) and 34 code references.
- Aliases that name something else are gone: "FAISS" and "IVF-PQ"
  (`product-quantization`), "scratchpad" (`chain-of-thought`), "roles"
  (`system-prompt`), "model diffing" (`crosscoder`), "knowledge neurons"
  (`mlp-memory`), "eliciting latent knowledge" (`latent-knowledge`). Five aliases
  became cards: `scalable-oversight`, `query-rewriting`, `copy-suppression`,
  `memit`, `test-time-compute`; four older cards link to them. "Faiss" is now an
  alias of `approximate-nearest-neighbor`, which explains and cites the library.
- Prerequisites added on 18 cards where the text uses the concept. `pruning` no
  longer needs `lottery-ticket`; `lottery-ticket` needs `pruning`.
  `ai-safety-via-debate` needs `scalable-oversight` in place of
  `multi-agent-debate`. `benchmark-saturation` and `adversarial-benchmarks` swap
  their stored order.
- `documentation/reference/library.md` states the rules for `aka`, for `needs` and
  for the year of a web page.

## Why

#24: the writers of the card batches listed concepts that the table of contents
lacked, loose aliases and prerequisites that came after the card that uses them.

## How

The lists came from the "Open points" of the four card worklogs. Left without an
entry:

- Covered by a card that explains and cites them: frequency and presence penalty
  (`repetition-penalty`), gradient accumulation (`batch-size`), program-aided
  reasoning (`code-execution`), structured output (`constrained-decoding`),
  coverage penalty (`length-normalization`).
- Token pricing (no research source). Offloading is part of `local-inference`.
- Eliciting latent knowledge as the wider problem (its main source is a report
  that the checker cannot read).

Kept on purpose: "task vectors" on `function-vectors` (the card cites the paper
that uses the name for the same thing) and "abliteration" on `refusal-direction`
(the common name for removing this direction from the weights). Not changed:
`circuit` and `universality` link to `feature` for the word; as a prerequisite it
would move every circuit card behind the sparse-autoencoder cards.

The stubs were written first (commit `665a37e`), then four writers wrote the cards
in parallel under the rules of `library.md`, with three additions: a writer could
correct `title`, `aka` and `needs` of a new stub when a source showed it to be
wrong; a concept without a source that the checker can read would be removed
again; the two cards on attacks (`fine-tuning-attacks`, `prompt-leaking`) describe
mechanism, measured results and defences and hold no attack text and no code.
All 91 concepts found a source, so none was removed.

Aliases that the writers changed because no cited source uses the old one:
`supervised-fine-tuning` (no "behaviour cloning"), `answer-prefill` ("prefilling",
"priming attack"), `test-time-compute` ("test-time scaling", "repeated sampling"),
`orchestrator-workers` ("Magentic-One" for "hierarchical agents"),
`research-agents` ("STORM", "WebGPT" for "deep research"), `structured-pruning`
("layer pruning", "LayerDrop"), `difference-of-means` (adds
"difference-in-means"), `multiple-choice-evaluation` ("MCQA", "selection bias"),
`sigmoid-and-tanh` ("logistic sigmoid"), `model-collapse` ("model autophagy
disorder", "autophagous loop"), `multiplicative-attention` (no "Luong attention";
adds "input feeding"), `abstention` (no "selective prediction"). After the
writers: `chatgpt` lost "GPT-3.5" (the name of the base model series),
`memory-bound-inference` lost "memory bandwidth", `needle-in-a-haystack` got
"NIAH".

Corrections after the writers, each read against its source:

- `map-decoding`: "for many inputs the output of beam search did not occur among
  1,000 samples" now gives the figures of the paper (missing for 8% to 46% of
  held-out inputs, for over 90% in a low-resource setting).
- `model-collapse`: the perplexity figures are gone from the body. The paper gives
  "from 20 to 28" in one sentence and 34 for the model trained on real data in
  another; the reference says so.
- `cross-layer-transcoder`: the path lengths 2.3 and 3.7 are from one example
  prompt, not an average over prompts.
- `deepseek`: 8-bit floats are used in parts of the training, not everywhere.
- Three cards named "Guo et al." for DeepSeek-R1; the arXiv listing starts with
  "DeepSeek-AI".
- Reference fields from memory replaced by what the page prints: "Erik S. and
  Barry Zhang (Anthropic)" for "Building effective agents"; the year of the METR
  page is that of the version read (2025); the two Hugging Face documentation
  pages have no date and carry the year in which they were read (2026).

## Checks

- `python -m lens verify-library` with network: "483 concepts, 483 cards:
  structure and references verified".
- `scripts/check_arxiv_fields.py` over the 13 wings: 551 arXiv papers in 1,814
  references; one paper differed in three cards and was corrected, the rerun of
  the two wings shows 0 differences.
- `uv run pytest`: 144 passed.
- Headless Firefox: the home page shows 483 concepts and 483 cards; the wings
  interpretability, safety, training and lineage and five cards show no sideways
  scrolling at 1300 px and 420 px; the search finds "MEMIT", "copy suppression"
  and "scalable oversight" on their new cards; no console messages.
- Read in full: `fine-tuning-attacks`, `prompt-leaking`, `answer-prefill`,
  `scheming`, `claude-models`. The own arithmetic in `sampler-order` was
  recomputed (0.415, 0.322, 0.263).
- The library text has 174,148 GPT-2 tokens, below the limit of 262,144 of the
  autoencoder exhibit.

## Open points

The checks prove references, not sentences (#26). The writers listed:

- Sentences from general knowledge or their own conclusion, mostly `why` fields
  and closing sentences. To check first: `final-layer-norm` ("the unembedding has
  only ever seen normalised vectors"), `nesterov-momentum` (Adam's average as
  classical momentum), `highway-networks` (the framing LSTM to highway to skip
  connection), `role-prompting` (the conclusion that the effect must be measured
  per case), `memory-bound-inference` ("quantization speeds up decoding"),
  `padding-mask` (no paper describes padding masks; the card rests on code and two
  sections of the transformer paper).
- Own examples and arithmetic: `dot-product`, `batch-normalization`,
  `sampler-order`, `loss-function`, `epoch`, `grpo`, `logit-difference` (exp 3.56
  is about 35), `local-inference` (7 GB from 13 billion weights at 4.5 bits),
  `palm` ("three times the size").
- Sources with oddities: the two DeepSeek reports each say that they build on the
  other (the card states only one side); the transformer paper gives 41.0 and 41.8
  BLEU for the same result (the card leaves the figure out); `chatgpt` and
  `claude-models` rest on an announcement page and a model card, which can move.
  `claude-models` was written by a Claude model and is kept to what the model card
  and the paper on Constitutional AI say.
- References outside arXiv (44) are not covered by the field check. Authors and
  years of the Anthropic, METR and Hugging Face pages were read from the pages;
  the others were not checked by hand.
- Aliases that are methods the card explains, not other names: "Magentic-One",
  "STORM", "WebGPT", "LayerDrop", "roofline model", "selection bias".

Concepts that the writers missed in this round, not added: multi-head latent
attention and multi-token prediction; exploding gradients as a card of its own;
Fleiss' kappa and Krippendorff's alpha; test collections and relevance judgements;
integrated gradients as a card of its own; FID and the evaluation of generated
images; mel spectrogram and vocoder; latent diffusion and the image autoencoder;
flow matching; OCR; CTC; LLM.int8(); "deep research" products.

Prerequisites that could be added: `adam` on `adagrad-rmsprop`, `text-to-speech`
on `in-context-learning`, `fast-diffusion-sampling` on `knowledge-distillation`,
`video-generation` on `diffusion-transformer`.
