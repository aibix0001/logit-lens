"""Steering exhibit: a direction from two prompts, added to the residual stream while the model writes."""

from __future__ import annotations

import torch

from lens.x.plain import top_tokens

MAX_STRENGTH = 8.0
CONTINUATION = 24  # tokens written for every strength shown as text
SWEEP = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)  # multiples of the chosen strength
READ = 8  # tokens listed at each end of the reading of the direction


def hook_name(layer: int) -> str:
    return f"blocks.{layer}.hook_resid_pre"  # the residual stream as layer `layer` receives it


@torch.no_grad()
def stream(model, tokens: torch.Tensor, layer: int) -> torch.Tensor:
    """The residual stream at the layer for every position after the start token, shape (seq - 1, d_model)."""
    name = hook_name(layer)
    _, cache = model.bridge.run_with_cache(tokens[None], names_filter=[name])
    return cache[name][0, 1:]


def direction(model, plus: torch.Tensor, minus: torch.Tensor, layer: int) -> torch.Tensor:
    """The mean residual vector of one prompt minus that of the other."""
    return stream(model, plus, layer).mean(dim=0) - stream(model, minus, layer).mean(dim=0)


@torch.no_grad()
def steered_logits(model, ids: torch.Tensor, layer: int, vector: torch.Tensor, strength: float) -> torch.Tensor:
    """Next-token logits with strength * vector added at the layer, at every position after the start token."""

    def add(activation, hook=None):
        activation = activation.clone()
        activation[:, 1:] += strength * vector
        return activation

    return model.bridge.run_with_hooks(ids, fwd_hooks=[(hook_name(layer), add)])[0, -1]


@torch.no_grad()
def explain(model, plus: torch.Tensor, minus: torch.Tensor, tokens: torch.Tensor, layer: int, strength: float) -> dict:
    tokenizer = model.bridge.tokenizer
    vector = direction(model, plus, minus, layer)
    ids = tokens[None]

    rows = []
    for factor in (-1.0, 0.0, 1.0):
        first = steered_logits(model, ids, layer, vector, factor * strength)
        seq, logits, written = ids, first, []
        for _ in range(CONTINUATION):
            written.append(int(logits.argmax()))
            seq = torch.cat([seq, torch.tensor([[written[-1]]], device=ids.device)], dim=1)
            logits = steered_logits(model, seq, layer, vector, factor * strength)
        rows.append({"strength": factor * strength, "top": top_tokens(first, tokenizer), "text": tokenizer.decode(written)})

    # how far the next-token prediction moves, over a range of strengths
    plain = steered_logits(model, ids, layer, vector, 0.0).double().log_softmax(dim=-1)
    sweep = []
    for factor in SWEEP:
        logits = steered_logits(model, ids, layer, vector, factor * strength)
        moved = logits.double().log_softmax(dim=-1)
        sweep.append(
            {
                "strength": factor * strength,
                "kl": float((plain.exp() * (plain - moved)).sum()),
                "top": top_tokens(logits, tokenizer, 1)[0],
            }
        )

    # a rough reading of the direction: the tokens it pushes up and down when it is sent
    # straight to the unembedding, without the layers in between and without the final norm
    read = (vector - vector.mean()) @ model.unembed_centered
    order = read.argsort(descending=True)
    token = lambda i: {"token_id": int(i), "text": tokenizer.decode([int(i)]), "push": float(read[i])}  # noqa: E731

    return {
        "layer": layer,
        "strength": strength,
        "vector_norm": float(vector.norm()),
        # the usual length of a residual vector of the prompt at this layer, for scale
        "stream_norm": float(stream(model, tokens, layer).norm(dim=-1).mean()),
        "rows": rows,
        "sweep": sweep,
        "up": [token(i) for i in order[:READ]],
        "down": [token(i) for i in order[-READ:].flip(0)],
    }
