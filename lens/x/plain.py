"""An unwrapped copy of the model for the exhibits that change or train weights.

TransformerBridge rewires the Hugging Face model it loads (separate query, key and
value layers, hook points). Exhibits that replace weights need the plain parameter
names and one copy of every weight, so they use their own instance. It is loaded
when the first of these exhibits runs and stays in memory.
"""

from __future__ import annotations

import functools

import torch


@functools.cache
def plain_model(name: str, device: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def base_params(model) -> dict[str, torch.Tensor]:
    return dict(model.named_parameters())


@torch.no_grad()
def top_tokens(logits: torch.Tensor, tokenizer, k: int = 5) -> list[dict]:
    """The k most probable next tokens for the logits of one position."""
    probs = logits.double().softmax(dim=-1)
    best = probs.topk(k)
    return [
        {"token_id": int(i), "text": tokenizer.decode([int(i)]), "probability": float(p)}
        for p, i in zip(best.values, best.indices)
    ]
