"""LoRA exhibit: a low-rank adapter trained on a few lines, with the base weights frozen."""

from __future__ import annotations

import time

import torch

from lens.x.plain import base_params, top_tokens

RANKS = (1, 2, 4, 8, 16)
MAX_STEPS = 300
MAX_LINES = 16
MAX_LINE_TOKENS = 48
ALPHA = 16.0  # the update is scaled by ALPHA / rank
LEARNING_RATE = 1e-3
CONTINUATION = 16  # tokens written for each prompt, before and after


def target_names(params: dict[str, torch.Tensor]) -> list[str]:
    """The adapted matrices: the layer that makes queries, keys and values, in every block."""
    return [name for name in params if name.endswith("attn.c_attn.weight")]


def adapted(params: dict, adapter: dict, rank: int) -> dict:
    """The base weights with the low-rank update added to each adapted matrix: W + (ALPHA / rank) * down @ up."""
    out = dict(params)
    for name, (down, up) in adapter.items():
        out[name] = params[name] + (ALPHA / rank) * (down @ up)
    return out


@torch.no_grad()
def answer(model, tokenizer, params: dict, tokens: torch.Tensor) -> dict:
    """The next-token distribution for a prompt and a greedy continuation, with the given weights."""
    ids = tokens[None]
    first = torch.func.functional_call(model, params, (ids,)).logits[0, -1]
    logits, written = first, []
    for _ in range(CONTINUATION):
        written.append(int(logits.argmax()))
        ids = torch.cat([ids, torch.tensor([[written[-1]]], device=ids.device)], dim=1)
        logits = torch.func.functional_call(model, params, (ids,)).logits[0, -1]
    return {"top": top_tokens(first, tokenizer), "continuation": tokenizer.decode(written)}


def train(model, tokenizer, lines: list[torch.Tensor], probe: torch.Tensor, control: torch.Tensor, rank: int, steps: int) -> dict:
    """Train an adapter of the given rank on the lines (token ids, start token included).

    Only the two small matrices per adapted layer get gradients. `up` starts at zero,
    so the adapted model starts as the base model.
    """
    params = base_params(model)
    device = probe.device
    seed = torch.Generator(device="cpu").manual_seed(0)
    adapter = {}
    for name in target_names(params):
        d_in, d_out = params[name].shape
        down = (torch.randn(d_in, rank, generator=seed) * 0.01).to(device).requires_grad_()
        up = torch.zeros(rank, d_out, device=device, requires_grad=True)
        adapter[name] = (down, up)
    trainable = [t for pair in adapter.values() for t in pair]

    # one batch: all lines, padded on the right; padding is neither attended to nor scored
    width = max(len(line) for line in lines)
    ids = torch.full((len(lines), width), tokenizer.eos_token_id, device=device)
    mask = torch.zeros((len(lines), width), dtype=torch.long, device=device)
    for i, line in enumerate(lines):
        ids[i, : len(line)] = line
        mask[i, : len(line)] = 1
    labels = ids.masked_fill(mask == 0, -100)

    before = {"probe": answer(model, tokenizer, params, probe), "control": answer(model, tokenizer, params, control)}

    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE, weight_decay=0.0)
    losses, start = [], time.perf_counter()
    with torch.enable_grad():
        for _ in range(steps):
            out = torch.func.functional_call(
                model, adapted(params, adapter, rank), (ids,), {"attention_mask": mask, "labels": labels}
            )
            optimizer.zero_grad()
            out.loss.backward()
            optimizer.step()
            losses.append(out.loss.item())
    seconds = time.perf_counter() - start

    with torch.no_grad():
        tuned = adapted(params, {name: (down.detach(), up.detach()) for name, (down, up) in adapter.items()}, rank)
        # the loss after the last update, on the same lines
        final = float(torch.func.functional_call(model, tuned, (ids,), {"attention_mask": mask, "labels": labels}).loss)
    after = {"probe": answer(model, tokenizer, tuned, probe), "control": answer(model, tokenizer, tuned, control)}

    n_trainable = sum(t.numel() for t in trainable)
    n_total = sum(p.numel() for p in params.values())
    return {
        "rank": rank,
        "steps": steps,
        "alpha": ALPHA,
        "learning_rate": LEARNING_RATE,
        "layers": len(adapter),
        "lines": len(lines),
        "tokens": int(mask.sum()),
        "losses": losses + [final],  # before each step, and after the last one
        "trainable": n_trainable,
        "total": n_total,
        "adapter_bytes": n_trainable * 4,
        "model_bytes": n_total * 4,
        "seconds": seconds,
        "before": before,
        "after": after,
    }
