---
title: "The cards read sentence by sentence against their sources"
type: worklog
status: record
created: 2026-12-22
updated: 2026-12-22
related_issues: ["#26"]
related_mrs: ["!26"]
---

## What changed

All 483 cards were read against the sections that they cite. 252 card files
changed. The readers recorded 365 corrections in 223 cards; a last pass changed
the other 29 (bodies over the word limit, and sentences that the readers had left
for a decision).

| Wing | Cards | Cards changed | Numbers with a quote | Own arithmetic | General-knowledge sentences |
|---|---|---|---|---|---|
| Text to numbers | 31 | 14 | 27 | 1 | 51 |
| The transformer block | 39 | 21 | 34 | 27 | 111 |
| Decoding | 29 | 10 | 47 | 22 | 63 |
| Training | 52 | 24 | 96 | 14 | 129 |
| Lineage | 44 | 14 | 160 | 3 | 156 |
| Adaptation | 29 | 21 | 84 | 6 | 65 |
| Prompting and in-context learning | 22 | 10 | 70 | 3 | 74 |
| Retrieval and memory | 26 | 10 | 71 | 4 | 62 |
| Agents and tools | 21 | 9 | 45 | 1 | 69 |
| Inference engineering | 26 | 20 | 89 | 5 | 51 |
| Interpretability | 60 | 36 | 159 | 7 | 115 |
| Evaluation | 33 | 13 | 127 | 14 | 92 |
| Safety and alignment | 46 | 31 | 145 | 0 | 108 |
| Multimodal | 25 | 19 | 121 | 3 | 88 |
| All | 483 | 252 | 1275 | 110 | 1234 |

"Numbers with a quote": a number in `summary`, `body` or `why` for which the
reader recorded the words of the cited section that carry it. 143 more numbers are
part of a name ("T5", "word2vec"), a publication year or a pointer to another
card.

Corrections, by kind, with the ones that changed a statement:

- **Wrong numbers.** `speech-encoders`: word error rate 4.8%, not 5.2%.
  `refusal`: XSTest has 250 safe prompts, not 200, and the 38% holds only with the
  original system prompt. `t5`: the smallest model has 60 million parameters, not
  220 million. `local-inference`: "to under 2 bits" (the table gives 1.56 and
  1.75). `prompt-tuning`: a task takes a megabyte or two (409,600 values), not a
  few hundred kilobytes. `fine-tuning-attacks`: 9.8 points.
- **A number without its model or condition.** `dpo`: 61% and 57% are both win
  rates against the reference summaries; the old sentence read as DPO against
  PPO. `problem-decomposition`: the results are those of `code-davinci-002`; the
  other models of the paper reach 76.0% and 60.7%. `self-consistency`: only the
  length-normalized probability matches the majority vote (74.1 against 74.4; the
  plain probability gave 59.9). `steering-vector`: the MMLU result is the 13B
  model. `software-engineering-agents`: 64% belongs to the Lite subset.
  `graph-rag`: the 72–83% include the map-reduce baseline. `llm-as-judge`: 85%
  agreement counts non-tied votes only. `post-training-quantization`: the numbers
  are those of the 175-billion-parameter model. `visual-question-answering`: both
  numbers from the same test split. `ai-control`: usefulness is scaled between
  GPT-3.5 (0%) and GPT-4 (100%). `test-time-training`: 47.1% includes a changed
  inference step on an already fine-tuned model. `answer-prefill`: the 100% counts
  repeated tries. `multi-task-instruction-tuning`: 20 of 25 data sets against
  zero-shot GPT-3.
- **A statement the source does not make.** `tokenization-artifacts`: glitch
  tokens lie close together, not "close to their random start". `codex` did not
  introduce testing by execution. `lottery-ticket`: the hypothesis is stated as an
  untested conjecture. `sleeper-agents`: training "did not reliably remove" the
  behaviour. `transfer-learning`: two causes for the drop in higher layers.
  `lora`: the study is limited to attention weights, mostly query and value.
  `prefix-tuning`: the prefix is trained at every layer ("through its inputs
  alone" said the opposite). `knowledge-editing`: an interpretation removed.
  `scheming`: the goal nudge is stated. `glue`, `calibration`,
  `next-sentence-prediction`, `speech-recognition`, `out-of-context-reasoning`,
  `domain-adaptive-pretraining`: narrowed to what the section says.
- **Invented or remembered detail.** `path-patching`: the example "head 7.3 to the
  query of head 9.9" is gone. `orchestrator-workers`: a surname from memory in the
  body is gone ("Authors at Anthropic"). `long-context`: numbers on which the
  paper's text and table disagree are out of the body.
- **Claims without a source that were weakened**, 108 sentences, mostly in
  `why`. About 60 of them are rankings: "the
  standard", "most", "every", "the best-known", "the simplest" became "a common",
  "many", "a well-known", "a simple". `verifiable-rewards` and `reasoning-models`
  name DeepSeek-R1, the model that the sources describe.
- **Statements about newer models** that no cited section carries are gone from
  `lost-in-the-middle` and `software-engineering-agents`.

References: 49 references were added or moved to the section that carries the
sentence, in 58 cards. The library has 2,065 paper references (was 2,023) and 307
code references (was 294). No new page: every added reference points to a paper
that the library already cited, with the same `paper`, `authors` and `year`.

Fixed fields: two aliases that no cited source uses are gone, "direct logit
effect" (`direct-logit-attribution`) and "self-interpretation" (`patchscopes`).
No other `title`, `aka`, `needs`, `order` or `exhibit` changed.

Limits: all bodies have 120 to 220 words in two to four paragraphs, except three
short ones in "Text to numbers" (`token` 117, `character-and-word-tokenization`
116, `out-of-vocabulary` 118). More words there would need more sources.

`system-prompt` no longer quotes the attack phrase of its source; it describes
the instruction.

`documentation/reference/library.md`: three rules for card text (a number names
its model, data set and condition; a ranking needs a source; a concrete example
comes from the source or is the card's own arithmetic), and the alias rule allows
a tool that the card explains and cites ("Faiss").

The sentences that stay as general knowledge, 1,234 in all, are listed in
[2026-12-22-cards-against-sources-general.md](2026-12-22-cards-against-sources-general.md).

## Why

Issue #26, split from #24: the checker proves that a link resolves and that the
heading matches. It does not prove that a sentence of a card is in the section.
The writers had listed their own doubts in the worklogs of the card batches, and
173 references outside arXiv had never been compared with their pages.

## How

**Reading.** Thirteen readers, one list of 23 to 60 cards each, wings kept
together. A helper printed each card sentence by sentence with the full text of
every cited section and the cited code lines. Each reader classified every
sentence as supported, own example, general knowledge or not supported. An
unsupported sentence was corrected to the source, given a reference to another
section of a paper that the card already cites, or weakened. No reader could add
a new paper from memory.

**Records.** One record per card: every number with the reference and a quote
from the cited section, every change with before, after, reason and quote, and
every sentence left as general knowledge. A validator checked each record: the
quote occurs in the cited section (white space and case ignored), `before` is in
the committed card and `after` in the new one, every run of digits in the card is
covered, the fixed fields are unchanged, and the limits hold. All 483 records
passed when the readers finished. The records and the helpers were working files and are not in the
repository.

**Second read.** I read every recorded change and reverted none. Where a reader
left a point for a decision I settled it (see the last pass above). I read one
unchanged card (`s-inhibition-head`) in full against its three sections as a
sample of the cards without changes: no difference.

**The writers' own doubts** (open points of the card batches and of #24): the
arithmetic was redone and is correct in `parameter-count`, `softmax`,
`dot-product`, `batch-normalization`, `sampler-order`, `entropy`, `temperature`,
`top-p-sampling`, `top-k-sampling`, `min-p-sampling`, `kl-divergence`,
`cross-entropy-loss`, `loss-function`, `epoch`, `logit-difference`,
`memory-footprint`, `local-inference`, `evaluation-statistics`, `arena-rankings`,
`math-benchmarks`, `cross-layer-transcoder` and `map-decoding`.

**References outside arXiv.** 173 references on 42 pages (177 after this change,
same pages). For each page, `paper`, `authors` and `year` were compared with the
page itself: page 1 or the metadata of a PDF, the meta tags or the text of an
HTML page. Where a page prints its authors only in a citation line or a byline,
that line was read ("Please cite as: Chan, et al." for causal scrubbing, the
bylines of the Anthropic and Hugging Face posts). Result: 0 differences.

**Checks.**

- `uv run python -m lens verify-library`: "483 concepts, 483 cards: structure and
  references verified".
- `uv run python scripts/check_arxiv_fields.py` over all 14 wings: "562 arXiv
  papers in 1888 references checked, 0 with differences".
- `uv run pytest`: 144 passed.

**Left open.**

- The paper's text and its table disagree, the card follows the text:
  `model-cascades` (50–98% against 59.2%), `long-context` (`covers` of reference
  3), `model-collapse` (`covers`), `emergent-abilities` (100 billion against 68
  billion), `swe-bench` (1.96 against 1.97), `gru` (three gates against "four
  gating units" in a footnote).
- Sentences that rest on something outside the cited sections: `padding-mask`
  (the cited lines carry the last sentence only in part), `final-layer-norm`
  (follows from the code references), details in `neuron`,
  `pre-norm-and-post-norm` and `swiglu`, the formula of `superposition`, the
  frequency and presence penalties in `repetition-penalty`, half a sentence on
  letters and numbers in `tokenization-artifacts`. `sparse-autoencoder`: the
  formula leaves out the decoder-norm factor. `gradient-checkpointing`: the page
  text has lost the square-root signs. `zero-shot-prompting`: the example prompt
  is in a figure whose text the page does not hold.
- `reasoning-models`: both `why` sentences are about today's models; the one
  cited paper does not carry them. They are weakened to "many" and stay as
  general knowledge. The same holds for "no public model has resisted all of
  them" in `jailbreak`.
- Aliases that are not another name in a cited source and stay for search:
  "abliteration" (`refusal-direction`), "trusted monitoring" (`ai-control`, one
  protocol), "task vectors" (`function-vectors`, also the name of the weight
  differences in `model-merging`), "bits per token" (`perplexity`),
  "sentence-order prediction" (`next-sentence-prediction`), "automatic
  differentiation" (`backpropagation`), "minibatch"
  (`stochastic-gradient-descent`). GPTQ, AWQ, SparseGPT, Wanda, llama.cpp and
  GGUF are methods and tools that their cards explain and cite.
- `residual-networks` keeps the prerequisite `vanishing-gradients`, although the
  paper says its problem is a different one; the text uses the concept.
  `dangerous-capability-evaluations` needs `red-teaming` without naming it.
- Long sections that a reader did not read to the end: `long-context` reference 1
  (9,000 of 58,000 characters), `scheming` references 1 and 4, `attribution-patching`
  reference 6, `causal-tracing` reference 3, the evaluation part of `hnsw`. The
  sentences of these cards were found in the part that was read.
- One reader per card. A second, independent reader would find more; the sample
  above is one card.
