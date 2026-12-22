"""Attention exhibit: the weights of one head at one position, recomputed step by step."""

from __future__ import annotations

import math

import torch

from lens.model import LensModel


@torch.no_grad()
def explain(model: LensModel, tokens: torch.Tensor, layer: int, head: int, position: int) -> dict:
    """Scaled dot-product attention of `head` in `layer`, for the token at `position`.

    Takes the query of that token and the keys of all tokens from the real forward
    pass, and repeats what the model does with them: dot product, division by the root
    of the head size, mask for later tokens, softmax. `max_diff` is the largest
    difference between these weights and the ones the model produced.
    """
    prefix = f"blocks.{layer}.attn."
    _, cache = model.bridge.run_with_cache(tokens[None], names_filter=[prefix + "hook_q", prefix + "hook_k", prefix + "hook_pattern"])
    q = cache[prefix + "hook_q"][0, position, head].double()  # (d_head,)
    k = cache[prefix + "hook_k"][0, :, head].double()  # (T, d_head)
    pattern = cache[prefix + "hook_pattern"][0, head, position].double()  # (T,)

    dots = k @ q
    scores = dots / math.sqrt(model.d_head)
    visible = torch.arange(len(tokens), device=tokens.device) <= position
    weights = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)

    rows = []
    for j in range(len(tokens)):
        seen = bool(visible[j])
        rows.append(
            {
                "position": j,
                "visible": seen,
                "dot": float(dots[j]),
                "score": float(scores[j]),
                "weight": float(weights[j]) if seen else 0.0,
                "model_weight": float(pattern[j]),
                # the summands of the dot product, one per dimension of the head
                "products": [round(float(x), 4) for x in (q * k[j])] if seen else [],
            }
        )
    return {
        "layer": layer,
        "head": head,
        "position": position,
        "d_head": model.d_head,
        "divisor": math.sqrt(model.d_head),
        "rows": rows,
        "max_diff": float((weights - pattern).abs().max()),
    }
