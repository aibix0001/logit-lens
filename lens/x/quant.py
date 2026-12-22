"""Quantisation exhibit: the weights rounded to a few bits, and what that does to one prediction."""

from __future__ import annotations

import torch

from lens.x.plain import base_params, top_tokens

BITS = (16, 8, 6, 5, 4, 3, 2)


def quantize(weight: torch.Tensor, bits: int, per_row: bool) -> torch.Tensor:
    """Round a weight matrix to a grid of 2^bits - 1 levels that is symmetric around zero.

    The step of the grid is the largest absolute value divided by the number of
    positive levels: taken over each row when `per_row`, otherwise over the whole
    matrix. This is round-to-nearest, the simplest method; it uses no data.
    """
    levels = 2 ** (bits - 1) - 1
    peak = weight.abs().amax(dim=1, keepdim=True) if per_row else weight.abs().max()
    step = (peak / levels).clamp_min(1e-12)
    return (weight / step).round().clamp(-levels, levels) * step


@torch.no_grad()
def compare(model, tokenizer, tokens: torch.Tensor, per_row: bool) -> dict:
    """The next-token prediction of the model with its weight matrices rounded to each width in BITS.

    Only the matrices are rounded (embeddings, attention and MLP weights); biases and
    the normalisation weights are a tiny part of the model and stay as they are.
    """
    params = base_params(model)
    matrices = {name for name, p in params.items() if p.dim() == 2}
    n_matrix = sum(params[name].numel() for name in matrices)
    n_other = sum(p.numel() for name, p in params.items() if name not in matrices)
    ids = tokens[None]

    logits = model(ids).logits[0, -1]
    logp = logits.double().log_softmax(dim=-1)
    top = int(logits.argmax())

    rows = []
    for bits in BITS:
        squared, rounded = 0.0, dict(params)
        for name in matrices:
            rounded[name] = quantize(params[name], bits, per_row)
            squared += float((rounded[name] - params[name]).double().pow(2).sum())
        q_logits = torch.func.functional_call(model, rounded, (ids,)).logits[0, -1]
        q_logp = q_logits.double().log_softmax(dim=-1)
        rows.append(
            {
                "bits": bits,
                "bytes": (n_matrix * bits + n_other * 32) // 8,
                # root mean square error of the rounded weights, relative to the root mean square of the weights
                "weight_error": (squared / sum(float(params[n].double().pow(2).sum()) for n in matrices)) ** 0.5,
                # how far the rounded model's distribution is from the original's, in nats
                "kl": float((logp.exp() * (logp - q_logp)).sum()),
                "p_top": float(q_logp[top].exp()),  # what the original's first choice gets now
                "same_top": int(q_logits.argmax()) == top,
                "top": top_tokens(q_logits, tokenizer),
            }
        )
    return {
        "per_row": per_row,
        "original": {"bits": 32, "bytes": (n_matrix + n_other) * 4, "top": top_tokens(logits, tokenizer)},
        "rows": rows,
        "matrix_share": n_matrix / (n_matrix + n_other),
        "parameters": n_matrix + n_other,
    }
