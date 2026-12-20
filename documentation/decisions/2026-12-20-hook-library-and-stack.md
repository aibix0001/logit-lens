---
title: "ADR: TransformerLens bridge, direct tuned-lens weights, Svelte front end"
type: decision
status: accepted
created: 2026-12-20
updated: 2026-12-20
related_issues: ["#1"]
related_mrs: ["!1"]
---

## Context

Lens needs per-head attention patterns, per-head outputs before they are summed,
the residual stream after every layer, and patching for the S-inhibition score. The
task allowed TransformerLens or nnsight. The machine is aarch64 with an Nvidia GB10
and CUDA 13.0. The browser runs on a different machine than the GPU.

## Decision

- **Hook library: TransformerLens 4.5.0** through `TransformerBridge.boot_transformers("gpt2")`.
  It names exactly the activations the tool shows (`hook_pattern`, `hook_v`,
  `hook_z`, `hook_q`, `hook_resid_post`, `ln_final.hook_scale`) and exposes the
  weights in the shapes of the Framework paper (`W_O`, `W_U`). nnsight would work on
  the raw Hugging Face modules, where per-head values are not separate tensors and
  must be reshaped by hand. The bridge runs the original Hugging Face weights
  without folding the layer norm, so the final norm stays explicit and the tuned
  lens, trained on the Hugging Face model, fits. `HookedTransformer` no longer
  exists in version 4.
- **PyTorch 2.14.1+cu130** from the PyTorch cu130 wheel index, pinned in
  `pyproject.toml`, because the driver provides CUDA 13.0 and the default PyPI
  wheel does not target it.
- **Tuned lens: pretrained weights loaded directly** from the Hugging Face space
  `AlignmentResearch/tuned-lens` instead of training one or depending on the
  `tuned-lens` package. The translator is a few lines; the package would pin old
  dependencies.
- **Front end: Svelte 5 + Vite**, built to static files and served by the FastAPI
  backend, with relative URLs only.
- **S-inhibition by path patching**, and **negative name mover as its own class**
  (decided by the user on 2026-12-20).

## Consequences

- Version pins matter: the bridge API is new in TransformerLens 4, and inside a
  hook `hook.name` is the canonical name, not the alias used to register it.
- The tuned lens was trained against one model revision; the model revision is not
  pinned here. `tests/test_lenses.py` fails if the lens stops fitting the model.
- Another model needs its own tuned-lens weights and new thresholds. Sizes come
  from the model config, but only GPT-2 small is supported and tested.
- A different GPU or CUDA version needs a different PyTorch index.
- The front end needs a Node.js build step; the built files are not committed.
