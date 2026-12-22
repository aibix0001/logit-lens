---
title: "Cards: transformer block, decoding, training"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#16"]
related_mrs: ["!16"]
---

## What changed

- 102 concepts got their card: transformer block (33), decoding (26), training (43).
  The library now has 133 cards of 392 concepts.
- The cards hold 271 paper references and 102 code references. Every one was opened
  by the checker: the link resolves, the heading at the anchor or on the PDF page is
  the stored one, and the code lines at the pinned commit hold the stored symbol.
- `query-key-value`, `scaled-dot-product-attention` and `self-attention` point to the
  exhibit "Attention from scratch".
- The checker replaces PDF ligatures (for example the single character for "fi")
  before it compares a heading, so headings are stored in plain letters.

## Why

Step 3 of #12: the cards wing by wing.

## How

Four writers worked in parallel, one per wing (training in two halves), each under
the rules in `documentation/reference/library.md` ("Writing a card"): read the
section with the helper before citing it, pin code to a commit, leave a stub when a
source cannot be opened. No concept was left as a stub.

After the writers finished: the checker ran over the whole library with network
access, three cards were read in full, and the points the writers had marked as
unsure were checked. Two were changed: the description of the reference in `logits`
now says what the cited section says (it does not use the word "logits"), and the
approximation in `gelu` was compared with page 2 of the paper.

## Checks

- `python -m lens verify-library`: "392 concepts, 133 cards: structure and
  references verified".
- `uv run pytest`: 114 passed.

## Open points

The checker proves the references, not the sentences of a card. Sentences that rest
on general knowledge and not on a cited section were listed by the writers; they are
mostly in the `why` field ("most APIs offer this setting", "the standard optimizer
for transformers") and in worked examples with the writers' own arithmetic
(`parameter-count`, `softmax`, `kl-divergence`, `cross-entropy-loss`).

One reference has no section heading to compare: the note on the KL divergence
(arXiv 1404.2000) has none, so its title on page 1 is stored as the section.

Concepts that the writers missed while writing, for a later pass over the table of
contents:

- Transformer block: sigmoid, tanh and SiLU; batch normalization; dot product;
  final layer norm; neuron; attention masks other than the causal mask.
- Decoding: frequency and presence penalty; order of the sampler steps; decoding to
  the most probable output and why it is often poor; scheduled sampling; coverage
  penalty.
- Training: learning rate, loss function, epoch and regularization as terms;
  Adagrad, RMSProp and Nesterov momentum; next-sentence prediction; early stopping;
  model collapse; gradient accumulation.

Prerequisites that are thinner than the text of the card needs:
`layer-normalization` (needs `residual-stream`, which comes late), `kl-divergence`
and `cross-entropy-loss` (use `entropy` of the decoding wing), `contrastive-learning`
(uses `cosine-similarity` and `temperature`), `grouped-query-attention` and
`attention-complexity` (use `kv-cache`), `lottery-ticket` (uses `pruning`),
`knowledge-distillation` (uses `cross-entropy-loss` and `softmax`).
