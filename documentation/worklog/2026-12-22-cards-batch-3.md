---
title: "Cards: lineage, adaptation, prompting, retrieval"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#19"]
related_mrs: ["!19"]
---

## What changed

- 98 concepts got their card: lineage (34), adaptation (24), prompting (19),
  retrieval (21). The library now has 231 cards of 392 concepts.
- The new cards hold 368 paper references and 44 code references, all opened by the
  checker.
- `lora` and `parameter-efficient-fine-tuning` point to the LoRA exhibit;
  `zero-shot-prompting`, `few-shot-prompting` and `chain-of-thought` point to the
  prompting exhibit.

## Why

Step 3 of #12: the cards wing by wing.

## How

Four writers in parallel, one per wing, under the rules in
`documentation/reference/library.md` ("Writing a card"). No concept was left as a
stub. Where the first paper of a method could not be opened without a login, a
later paper that describes the method is cited and the card says so (product
quantization: the Faiss papers; Kneser-Ney smoothing: Goodman 2001).

After the writers finished:

- The checker ran over the whole library with network access.
- A new cross-check compared the first author, the year and the title of every
  arXiv reference with the arXiv listing (the checker does not look at these
  fields): 122 papers in 350 references for this batch, 103 papers in 276
  references for the four wings written before. Two differences, both in this
  batch, both corrected: the BEIR paper spells its title "Heterogenous", and the
  DeepSeek-R1 paper lists "DeepSeek-AI" as first author.
- Four cards were read in full (`lora`, `chain-of-thought`,
  `retrieval-augmented-generation`, `gpt-3`), and the numbers in `lora` were
  recomputed.

## Checks

- `python -m lens verify-library`: "392 concepts, 231 cards: structure and
  references verified".
- `uv run pytest`: 137 passed.

## Open points

The checker and the cross-check prove references, not sentences. The writers listed
sentences that rest on general knowledge and not on a cited section, mostly in the
`why` field and in closing sentences that relate an older method to current
practice, and worked examples and arithmetic of their own (`lora`, `adapters`,
`prompt-tuning`, `hybrid-search`, `product-quantization`, `self-consistency`,
`chain-of-thought`).

`reasoning-models` rests on one paper (DeepSeek-R1). Its arXiv link is unversioned,
as all arXiv links are, so its headings can change with a later version; the
checker would then report it.

Concepts that the writers missed while writing, for a later pass over the table of
contents:

- Lineage: the transformer paper as a step of the lineage; Luong attention;
  backpropagation through time; highway networks; ChatGPT and GPT-3.5; other model
  families of the 2020s.
- Adaptation: GRPO; value function and advantage estimation; supervised
  fine-tuning on demonstrations as the first stage of RLHF; MEMIT; variants of LoRA.
- Prompting: structured output and answer prefill; program-aided reasoning;
  instruction hierarchy and test-time compute as concepts of their own; role
  prompting.
- Retrieval: learned sparse retrieval; query rewriting; quantization of embeddings;
  needle-in-a-haystack tests; multi-hop retrieval; measures such as recall@k and
  nDCG.

Alias and prerequisite points: `product-quantization` lists "FAISS" and "IVF-PQ" as
other names (Faiss is a library; the inverted file is explained in
`approximate-nearest-neighbor`); `chain-of-thought` lists "scratchpad" (trained,
not prompted, in its source); `system-prompt` lists "roles" (defined in
`chat-template`); `residual-networks` needs `vanishing-gradients`, although the
paper says its problem is not caused by them; `contextual-embeddings`, `gpt-2`,
`gpt-3`, `llama`, `rlhf`, `verifiable-rewards` and `example-selection` use concepts
that are not among their prerequisites.
