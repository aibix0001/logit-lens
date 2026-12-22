---
title: "Cards: agents, inference, interpretability"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#21"]
related_mrs: ["!21"]
---

## What changed

- 85 concepts got their card: agents (17), inference (21), interpretability (47).
  The library now has 316 cards of 392 concepts.
- The new cards hold 377 paper references and 61 code references, all opened by the
  checker.
- `scripts/check_arxiv_fields.py`: the cross-check of first author, year and title
  of arXiv references against the arXiv listing, first run by hand for the third
  batch, is now a script. The writers ran it themselves.
- `sparse-autoencoder`, `feature`, `superposition` and `polysemanticity` point to
  the exhibit of the sparse autoencoder.

## Why

Step 3 of #12: the cards wing by wing.

## How

Four writers in parallel (the interpretability wing in two halves), under the rules
in `documentation/reference/library.md`. No concept was left as a stub.

Source decisions of the writers:

- TransformerLens is cited at the commit of tag v2.18.0: at the current head the
  files that hold the hooks and the patching functions have moved.
- `model-context-protocol` cites a paper and the specification files in the public
  repository at one commit (specification version 2025-06-18). `computer-use` cites
  two benchmark papers and no vendor page.
- Orca (continuous batching) is not on arXiv and is cited by page of the conference
  PDF. Causal scrubbing is cited from its post, the crosscoder from its research
  update.
- The paper behind `steering-vector` lists its first author under a new name
  (Panickssery, formerly Rimsky); the card follows the listing.
- The paper on neuron explanations by Bills and colleagues has no headings that the
  checker can read and is not cited; `automated-interpretability` names it through
  two papers that describe it.

After the writers finished: the checker over the whole library with network, the
arXiv check over the three wings (96 papers in 310 references, no difference),
`uv run pytest`, and four cards read in full (`sparse-autoencoder`,
`activation-patching`, `kv-cache`, `model-context-protocol`).

## Checks

- `python -m lens verify-library`: "392 concepts, 316 cards: structure and
  references verified".
- `scripts/check_arxiv_fields.py agents inference interpretability`: "96 arXiv
  papers in 310 references checked, 0 with differences".
- `uv run pytest`: 143 passed.

## Open points

The checks prove references, not sentences. The writers listed, card by card:

- Sentences from general knowledge, mostly `why` fields and closing sentences. Two
  that a reader may want to check first: `continuous-batching` says that serving
  software uses this name, while the cited papers say iteration-level scheduling;
  `direct-logit-attribution` carries a name that neither cited paper section uses
  (they say direct effect and logit score).
- Examples and arithmetic of their own: the sizes in `memory-footprint`, the 3.6
  tokens per pass in `speculative-decoding`, 1.58 bits in `one-bit-models`, the 2.5
  billion entries in `qk-circuit`, the example traces in `react`, `tool-use`,
  `reflexion`, `factual-recall`, `function-vectors`.
- Claims read from a figure caption or from the first part of a long section:
  `tuned-lens`, `attention-as-explanation`, `reflexion`, `self-refine`.
- Headings stored as the page prints them, which look odd: two in `feature-steering`
  ("5.2 S Model steering").

Loose aliases: `function-vectors` has "task vectors" (also the name of a method of
model merging); `crosscoder` has "model diffing" (a use, not a name); `mlp-memory`
has "knowledge neurons" (a separate line of work).

Prerequisites and order: in the interpretability wing `patchscopes` and the IOI
cards come before `ablation`, `activation-patching` and `path-patching`, which their
texts use; `circuit` and `universality` use `feature`; `memory-footprint`,
`prompt-caching`, `early-exit` and `speculative-decoding` use `kv-cache` or
`prefill-and-decode` without naming them as prerequisites.

Concepts that the writers missed while writing:

- Agents: context management for long runs; sandboxing and permissions;
  orchestrator and helper agents; research agents.
- Inference: chunked prefill; compute-bound and memory-bound operations; activation
  quantization; structured sparsity; local runtimes and file formats; offloading;
  token pricing.
- Interpretability: self-repair and backup heads; logit difference as a measure;
  causal mediation analysis; copy suppression; privileged basis; feature splitting;
  difference-of-means directions; control tasks for probes; cross-layer transcoders;
  sparse feature circuits; concept erasure; causal abstraction; open dictionaries.
