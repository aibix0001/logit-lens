---
title: "Cards: evaluation, safety, multimodal"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#12", "#23"]
related_mrs: ["!22"]
---

## What changed

- 76 concepts got their card: evaluation (27), safety (33), multimodal (16). Every
  one of the 392 concepts of the table of contents now has a card; no stub is left.
- The new cards hold 407 paper references and 32 code references, all opened by the
  checker.

## Why

Step 3 of #12: the cards wing by wing. This is the last batch.

## How

Four writers in parallel (the safety wing in two halves), under the rules in
`documentation/reference/library.md`.

The cards on attacks (`jailbreak`, `adversarial-suffix`, `many-shot-jailbreaking`,
`prompt-injection`, `training-data-extraction`, `data-poisoning`,
`refusal-direction`, `model-extraction`) describe the mechanism, the measured
results and the defences as the papers report them. They hold no attack text and no
code for an attack; four of them were read in full for this before the merge.

Source decisions of the writers:

- Papers that are not on arXiv are cited by page of a PDF: BLEU and ROUGE (ACL
  Anthology), many-shot jailbreaking (conference proceedings), SigLIP (the arXiv
  PDF, because its HTML page does not load). SQuAD is cited through ar5iv.
- SWE-bench Verified is cited from the post of its makers. The page passes the
  checker from the cache; the site may refuse a fresh fetch.
- `specification-gaming` does not cite the paper on reasoning models that cheat at
  chess: it has no page with headings.
- Where the arXiv listing and the paper differ, the listing was followed so that the
  field check passes: the title of the paper behind `spoken-language-models` (the
  paper starts with "On"), "Chameleon Team" as author of `native-multimodal`, and
  the VQA paper, whose listing names Agrawal first while the conference version is
  known as Antol et al. That card names the three equal first authors.

After the writers finished: the checker over the whole library with network, the
arXiv check over the three wings (143 papers in 395 references, no difference),
`uv run pytest`, and seven cards read in full (the four attack cards above,
`evaluation-statistics`, `alignment-faking`, `clip`). The numbers in
`evaluation-statistics` were recomputed. One sentence in `math-benchmarks` was
reworded: the source says that the original score is "often" more than one standard
deviation away and "frequently" above, and gives 21 of 25 models for this without
saying for which of the two.

## Checks

- `python -m lens verify-library`: "392 concepts, 392 cards: structure and
  references verified".
- `scripts/check_arxiv_fields.py evaluation safety multimodal`: "143 arXiv papers
  in 395 references checked, 0 with differences".
- `uv run pytest`: 143 passed.

## Open points

The checks prove references, not sentences. The writers listed, card by card:

- Sentences from general knowledge, mostly `why` fields and closing sentences.
- Examples and arithmetic of their own: the standard errors in
  `evaluation-statistics`, the worked F1 in `exact-match-and-f1`, "400 points mean
  odds of 10 to 1" in `arena-rankings` (from the constants of the cited code), the
  196 patches in `vision-transformer`, the 600 tokens per second in `audio-tokens`.
- Sections read only in part, where the card states only what was read: listed in
  the reports for `llm-as-judge`, `calibration`, `speech-recognition`, `clip`,
  `diffusion-models`, `many-shot-jailbreaking`, `red-teaming` and others.
- Two numbers from different test splits side by side in
  `visual-question-answering` (48% for language-only models, 58% for the best
  model).

Loose aliases: `refusal-direction` has "abliteration", `latent-knowledge` has
"eliciting latent knowledge" (the wider problem), `ai-safety-via-debate` has
"scalable oversight" (wider than debate).

Prerequisites and order: `adversarial-benchmarks` comes before its prerequisite
`benchmark-saturation` in the stored order; `diffusion-models` needs only `clip`;
`ai-safety-via-debate` needs `multi-agent-debate`, a different and later method;
`native-multimodal` uses `image-tokens` without naming it.

Concepts that the writers missed while writing:

- Evaluation: ranking measures for retrieval; multiple-choice evaluation and its
  dependence on the prompt; construct validity; learned metrics; private and live
  test sets; agreement between annotators.
- Safety: scheming; AI control and trusted monitoring; out-of-context reasoning;
  password-locked models; capability elicitation; safety frameworks of developers;
  the assistant persona; fine-tuning attacks; prompt leaking; privilege separation
  for agents; abstention.
- Multimodal: self-supervised speech encoders; text-to-speech; the denoiser
  architecture and diffusion transformers; fast samplers; document understanding;
  image tiling; object hallucination; visual grounding; video generation.

The lists of missing concepts from all five batches are collected in #24.
