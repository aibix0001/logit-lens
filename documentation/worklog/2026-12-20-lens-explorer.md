---
title: "Build Lens: logit-lens and attention-head explorer for GPT-2 small"
type: worklog
status: record
created: 2026-12-20
updated: 2026-12-20
related_issues: ["#1"]
related_mrs: ["!1"]
---

## What changed

First version of the whole tool: Python backend (`lens/`), thresholds
(`config/thresholds.toml`), verified concept map (`data/concepts.json`), Svelte
front end (`frontend/`), tests (`tests/`), README and reference docs.

## Why

Issue #1: a local, interactive view of attention heads (QK and OV) and of the
logit and tuned lens on GPT-2 small, where every number comes from a real forward
pass and every concept links to the paper section that explains it.

## How

Design: [architecture](../reference/architecture.md),
[head classification](../reference/head-classification.md),
[decision record](../decisions/2026-12-20-hook-library-and-stack.md).

### Environment found

Ubuntu 24.04, aarch64, Nvidia GB10, driver 580.178.04, CUDA 13.0, Python 3.12,
uv 0.13, Node 22. Chosen: PyTorch 2.14.1+cu130, TransformerLens 4.5.0. Model id
`gpt2`; from its config: 12 layers, 12 heads, width 768, head width 64, vocabulary
50257, context 1024.

### Checks run

- `uv run pytest`: 40 passed. Among them: attention rows sum to 1; per-source
  contributions sum to the head's output; component contributions plus the norm
  bias sum to the final logits; the last lens layer equals the model output; the
  tuned lens is closer to the output than the logit lens at every layer; path
  patching with the clean run changes nothing; every IOI paper head gets the
  paper's class; a repeated prompt causes no second forward pass.
- `python -m lens verify-concepts`: all 32 references of 16 concepts resolve, and
  the section headings match the papers.
- `python -m lens ioi-report`: see the reference doc for the table and differences.
- Logit-lens probabilities at layers 7, 8 and 9 of the last position compared with
  Hugging Face hidden states: equal.
- Browser: headless Firefox 158 on the GPU machine, page loaded through the LAN
  address, driven over WebDriver BiDi. Checked both views, token, head, source and
  cell clicks, the push switch, hover definitions, the papers sidebar, a new prompt,
  a too long prompt and a 420 px wide window. No console errors. No backend call
  during clicks; one `api/run` call for the new prompt.

### Not verified

- The page was not opened in Chrome or on a second machine.
- The model revision is not pinned to the revision the tuned lens was trained on.
- The Induction Heads paper's own copying score is not implemented (see the
  reference doc).
